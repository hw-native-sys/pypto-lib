# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""K3.1 NoPE DSA with BF16 projections, MXFP8 indexing and paged FP8 latent KV."""

import ctypes as ct
import os
from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn.functional as F

from models.Kimi.dsa.cache import INDEX_BATCH, SPLIT_PAGES, SPLIT_REQUESTS, Cache, Step, gather_pages, zigzag
from models.Kimi.dsa.config import (
    AUX, CACHE_BYTES, DIM, HEADS, INDEX, KV_RANK, LOCAL, MAX_PROMPT, MAX_REQUESTS, PAGE, Q_RANK, STEPS, TOP_K, TP, WIDTH,
)

BF = torch.bfloat16
FP8 = torch.float8_e4m3fn

# Decode rows per rank and output columns in the first TP16 reduction.
SPLIT_ROWS = 12 * STEPS
SPLIT_COLUMNS = 3072

# The two-stage CCE Indexer assigns two Cubes per request at this batch size.
PAIRED_REQUESTS = 16


class Weights(NamedTuple):
    """Output-major checkpoint weights. Only gate and out are TP16 shards."""

    qa: torch.Tensor
    q_gamma: torch.Tensor
    qb: torch.Tensor
    kva: torch.Tensor
    kv_gamma: torch.Tensor
    kvb: torch.Tensor
    index_q: torch.Tensor
    index_k: torch.Tensor
    score: torch.Tensor
    norm_weight: torch.Tensor
    norm_bias: torch.Tensor
    gate: torch.Tensor
    out: torch.Tensor


def _validate(t, shape, dtype):
    if tuple(t.shape) != shape or t.dtype != dtype or t.requires_grad or not t.is_contiguous():
        raise ValueError(f"Expected a contiguous inference tensor of shape {shape} and type {dtype}")


def _index_scores(x, scores):
    return F.linear(x.float(), scores) * (INDEX ** -0.5)


def _index(x, normalized, weights, rotate, packed=None):
    import torch_npu

    if packed is None:
        q = F.linear(normalized, weights.index_q)
        k = F.linear(x, weights.index_k)
    else:
        # Write the query projection directly into the leading rows of the rotation input.
        rows = len(x) * INDEX
        joined = x.new_empty((rows + len(x), DIM))
        query = joined[:rows].view(len(x), INDEX * DIM)
        torch.mm(normalized, packed[0], out=query)
        k = x @ packed[1]
    k = F.layer_norm(k, (DIM,), weights.norm_weight, weights.norm_bias, 1.0e-6)
    if packed is None:
        q = q.view(-1, INDEX, DIM)
        q, qs = torch_npu.npu_dynamic_mx_quant(q @ rotate, dst_type=FP8, block_size=32)
        k, ks = torch_npu.npu_dynamic_mx_quant(k[:, None] @ rotate, dst_type=FP8, block_size=32)
        k = k[:, 0]
    else:
        joined[rows:].copy_(k)
        data, scales = torch_npu.npu_dynamic_mx_quant(joined @ rotate, dst_type=FP8, block_size=32)
        q = data[:rows].view(-1, INDEX, DIM)
        qs = scales[:rows].view(-1, INDEX, DIM // 64, 2)
        k, ks = data[rows:], scales[rows:]
    return q.view(torch.uint8), qs.view(torch.uint8), k.view(torch.uint8), ks.view(-1, DIM // 32)


def _absorb(query, weight):
    import torch_npu

    content, extra = query.split([DIM, AUX], dim=-1)
    absorbed = torch_npu.npu_transpose_batchmatmul(
        content.contiguous(), weight, perm_x1=(1, 0, 2), perm_x2=(0, 1, 2), perm_y=(1, 0, 2),
    ).view(len(query), query.size(1), KV_RANK)
    return torch.cat((absorbed, extra), dim=-1)


def _latent(latent, aux):
    import torch_npu

    # Keep the recipe's BF16 input and per-row FP8 rounding for each 128-channel group.
    kv, scales = torch_npu.npu_dynamic_block_quant(latent, dst_type=FP8, row_block_size=1, col_block_size=128)
    fields = kv.view(torch.uint8), aux.contiguous().view(torch.uint8), scales.view(torch.uint8)
    return torch.cat(fields, dim=1)


def select(q, qs, scores, cache: Cache, step: Step, *, scaled=False):
    """Return logical key positions per query, applying the causal right alignment."""

    def run(rows, table, lengths, ends, metadata):
        query = q[rows].view(FP8).contiguous()
        scale = qs[rows].view(torch.float8_e8m0fnu)
        weights = scores[rows] if scaled else (scores[rows] * (DIM ** -0.5)).contiguous()
        if step.decode:
            # Verify always has STEPS queries per request, even when KV lengths differ.
            batch = len(lengths)
            query = query.view(batch, STEPS, INDEX, DIM)
            scale = scale.view(batch, STEPS, INDEX, DIM // 64, 2)
            weights = weights.view(batch, STEPS, INDEX)
        result, _ = torch.ops.cann_ops_transformer.quant_lightning_indexer(
            query=query, key=cache.keys.view(FP8), weights=weights, query_dequant_scale=scale,
            key_dequant_scale=cache.scales.unflatten(-1, (DIM // 64, 2)).view(torch.float8_e8m0fnu),
            topk=TOP_K, quant_mode=3, cu_seqlens_q=None if step.decode else ends, seqused_k=lengths,
            block_table=table, metadata=metadata, max_seqlen_q=STEPS if step.decode else -1,
            layout_q="BSND" if step.decode else "TND", layout_k="PA_BBND",
            mask_mode=3, cmp_ratio=1, return_value=0,
        )
        return result.view(-1, 1, TOP_K).int()

    if step.decode and step.metadata.ndim == 2:
        # Split on request boundaries. Each launch sees all eight queries and all its keys.
        outputs = []
        for i, meta in enumerate(step.metadata.unbind()):
            start = i * INDEX_BATCH
            batch = slice(start, start + INDEX_BATCH)
            rows = slice(start * STEPS, (start + INDEX_BATCH) * STEPS)
            outputs.append(run(rows, step.table[batch], step.lengths[batch], None, meta))
        return torch.cat(outputs)
    if not step.index_parts:
        return run(slice(None), step.table, step.lengths, step.indexer, step.metadata)
    half = step.tokens // 2
    first = run(slice(0, half), step.table[:1], step.lengths[:1], step.indexer[:2], step.index_parts[0])
    last = run(slice(half, None), step.table[1:], step.lengths[1:], step.indexer[:2], step.index_parts[1])
    return torch.cat((first, last))


def sparse_attention(query, cache: Cache, indices, step: Step):
    import torch_npu

    kv = cache.kv.view(FP8)
    return torch_npu.npu_kv_quant_sparse_flash_attention(
        query=query.contiguous(), key=kv, value=kv, sparse_indices=indices.contiguous(),
        scale_value=(DIM + AUX) ** -0.5, key_quant_mode=2, value_quant_mode=2,
        quant_scale_repo_mode=1, tile_size=128, rope_head_dim=AUX,
        actual_seq_lengths_query=step.cumulative, actual_seq_lengths_kv=step.lengths,
        block_table=step.table, sparse_block_size=1, layout_query="TND", layout_kv="PA_BSND",
        sparse_mode=3, attention_mode=2,
    )


class DSA:
    """Store one layer. A CP pair must load the same local head shard."""

    def __init__(self, pair, weights: Weights, *, shard=0, library=None):
        import torch_npu

        if not 0 <= shard < TP:
            raise ValueError("Invalid TP16 head shard")
        self.pair = pair
        self.projections = torch.npu.Stream(device=pair.device)
        shapes = (
            (Q_RANK, WIDTH), (Q_RANK,), (HEADS * (DIM + AUX), Q_RANK), (KV_RANK + AUX, WIDTH),
            (KV_RANK,), (HEADS * 2 * DIM, KV_RANK), (INDEX * DIM, Q_RANK), (DIM, WIDTH), (INDEX, WIDTH),
            (DIM,), (DIM,), (LOCAL * DIM, WIDTH), (WIDTH, LOCAL * DIM),
        )
        for x, shape in zip(weights, shapes, strict=True):
            _validate(x, shape, BF)
        w = Weights(*(t.to(pair.device) for t in weights))
        self.weights = w
        self.scores = w.score.float()
        self.lanes = slice(shard * LOCAL, (shard + 1) * LOCAL)
        k, v = w.kvb.view(HEADS, 2 * DIM, KV_RANK).split(DIM, dim=1)
        self.k = k.contiguous()
        self.v = v.transpose(1, 2).contiguous()
        h = torch.ones(1, 1)
        while h.size(0) < DIM:
            h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)))
        self.rotate = (h * DIM ** -0.5).bfloat16().to(pair.device)

        def nz(t):
            return torch_npu.npu_format_cast(t.t().contiguous(), 29)

        self.qa, self.qb, self.kva = nz(w.qa), nz(w.qb), nz(w.kva)
        self.local_qb = nz(w.qb.view(HEADS, DIM + AUX, Q_RANK)[self.lanes].flatten(0, 1))
        self.index_projections = w.index_q.t(), nz(w.index_k)
        self.gate, self.out = nz(w.gate), nz(w.out)
        self.out_parts = w.out[:SPLIT_COLUMNS].t(), w.out[SPLIT_COLUMNS:].t()
        if library is None:
            root = Path(__file__).resolve().parents[3]
            library = Path(os.getenv("PYPTO_PROG_BUILD_DIR", root / "build_output")) / "Kimi/dsa.so"
        self.lib = ct.CDLL(str(library))
        self.lib.run_gate.restype = None
        self.lib.run_pack_rms.restype = None
        self.lib.run_sfa.restype = None
        self.lib.run_decode_index.restype = None
        self.lib.run_decode_sfa.restype = None
        self.lib.run_front.restype = None
        if any(torch_npu.get_npu_format(t) != 29 for t in (self.qa, self.kva)):
            raise ValueError("Decode requires FRACTAL_NZ Q-A and KV-A weights")

    def _check(self, x, step, cache, prefill):
        if not prefill:
            requests = step.tokens // STEPS
            if not 1 <= requests <= MAX_REQUESTS or step.tokens != requests * STEPS:
                raise ValueError("Expected eight tokens per active Verify request")
            _validate(step.slots, (step.tokens,), torch.int64)
            _validate(step.lengths, (requests,), torch.int32)
            _validate(step.cumulative, (requests,), torch.int32)
            _validate(step.indexer, (requests + 1,), torch.int32)
            _validate(step.table, (requests, step.table.size(-1)), torch.int32)
        rows = step.tokens // TP if prefill else step.tokens
        _validate(x, (rows, WIDTH), BF)
        if prefill:
            if step.tokens % TP or not 0 < step.tokens <= MAX_PROMPT // 2:
                raise ValueError("CP2 Prefill requires complete TP16 blocks")
            blocks = (2 * step.tokens + PAGE - 1) // PAGE
            if step.pages != blocks + 1 or step.slots.numel() not in (0, 2 * step.tokens):
                raise ValueError("Expected a single CP2 prompt from prefill_step")
            _validate(step.table, (2, blocks), torch.int32)
            _validate(step.lengths, (2,), torch.int32)
            _validate(step.cumulative, (2,), torch.int32)
            _validate(step.indexer, (3,), torch.int32)
        for t in (*step[:6], *step.index_parts, x, *cache):
            if t.device != self.pair.device:
                raise ValueError("All inputs must be on the local 950")
        pages = cache.kv.size(0)
        if pages < step.pages and step.slots.numel():
            raise ValueError("Resident cache is too small")
        for t, cols, dtype in zip(cache, (CACHE_BYTES, DIM, DIM // 32), (FP8, torch.uint8, torch.uint8), strict=True):
            _validate(t, (pages, PAGE, 1, cols), dtype)

    def _prefill_sfa(self, query, pages, indices, step):
        # The temporary CP pages contain the full prompt in logical key order.
        # Persistent Decode pages can use an arbitrary block table.
        _validate(query, (step.tokens, LOCAL, KV_RANK + AUX), BF)
        _validate(indices, (step.tokens, 1, TOP_K), torch.int32)
        _validate(pages.kv.view(FP8), (step.pages, PAGE, 1, CACHE_BYTES), FP8)
        stream = torch.npu.current_stream(self.pair.device)
        if stream != self.pair.stream:
            raise ValueError("Prefill attention must run on the transport stream")
        out = query.new_empty((step.tokens, LOCAL, KV_RANK))
        tensors = (query, pages.kv, indices, step.table, step.cumulative, step.lengths, out)
        pointers = (ct.c_void_p(t.data_ptr()) for t in tensors)
        grid = min(self.pair.cubes, self.pair.vectors // 2, step.tokens)
        scale = ct.c_float((DIM + AUX) ** -0.5)
        self.lib.run_sfa(ct.c_void_p(stream.npu_stream), *pointers, step.tokens, scale, grid)
        return out

    def _decode_index(self, q, qs, scores, cache, step):
        requests, width = step.table.shape
        paired = requests == PAIRED_REQUESTS
        cubes = 2 * requests if paired else requests
        enough_cores = cubes <= min(self.pair.cubes, self.pair.vectors // 2)
        if width < SPLIT_PAGES or not enough_cores or (not paired and requests < SPLIT_REQUESTS):
            return select(q, qs, scores, cache, step, scaled=True)
        _validate(q, (step.tokens, INDEX, DIM), torch.uint8)
        _validate(qs, (step.tokens, INDEX, DIM // 64, 2), torch.uint8)
        _validate(scores, (step.tokens, INDEX), torch.float32)
        # Each Cube reserves eight rows of 16-bit scores and two SDK (score, index) buffers.
        scratch = q.new_empty((cubes * STEPS, width * PAGE * 2 + TOP_K * 12))
        ids = q.new_empty((step.tokens, 1, TOP_K), dtype=torch.int32)
        tensors = (q, cache.keys, scores, qs, cache.scales, step.lengths, step.table, ids, scratch)
        pointers = (ct.c_void_p(t.data_ptr()) for t in tensors)
        stream = torch.npu.current_stream(self.pair.device)
        self.lib.run_decode_index(ct.c_void_p(stream.npu_stream), *pointers, requests, width)
        return ids

    def _decode_sfa(self, query, cache, indices, step):
        _validate(query, (step.tokens, HEADS, KV_RANK + AUX), BF)
        _validate(indices, (step.tokens, 1, TOP_K), torch.int32)
        stream = torch.npu.current_stream(self.pair.device)
        if stream != self.pair.stream:
            raise ValueError("Decode attention must run on the transport stream")
        pairs = min(self.pair.cubes // 2, self.pair.vectors // 4, step.tokens)
        if not pairs:
            raise ValueError("Decode attention requires two Cube and four Vector cores")
        # Each Cube pair shares three dequantized KV tiles in the SDK pipeline.
        scratch = query.new_empty((pairs, 3, PAGE, KV_RANK + AUX))
        out = query.new_empty((step.tokens, HEADS, KV_RANK))
        tensors = (query, cache.kv, indices, step.table, step.cumulative, step.lengths, out, scratch)
        pointers = (ct.c_void_p(t.data_ptr()) for t in tensors)
        scale = ct.c_float((DIM + AUX) ** -0.5)
        self.lib.run_decode_sfa(ct.c_void_p(stream.npu_stream), *pointers, step.tokens, step.table.size(1),
                                scale, 2 * pairs)
        return out

    def _decode_front(self, x):
        # Keep the BF16 projection as the rounding boundary between Cube and Vector.
        stream = torch.npu.current_stream(self.pair.device)
        if stream != self.pair.stream or not 0 < len(x) <= MAX_REQUESTS * STEPS:
            raise ValueError("Expected one Verify batch on the transport stream")
        raw = x.new_empty((len(x), Q_RANK))
        norm = torch.empty_like(raw)
        kva = x.new_empty((len(x), KV_RANK + AUX))
        tensors = (x, self.qa, self.weights.q_gamma, raw, norm, self.kva, kva)
        grid = min(32, self.pair.cubes, self.pair.vectors // 2)
        pointers = (ct.c_void_p(t.data_ptr()) for t in tensors)
        self.lib.run_front(ct.c_void_p(stream.npu_stream), *pointers, len(x), grid)
        return raw, norm, kva

    def _write_decode(self, cache, slots, kva, keys, scales):
        stream = torch.npu.current_stream(self.pair.device)
        if stream != self.pair.stream:
            raise ValueError("Expected Decode on the transport stream")
        inputs = (kva.contiguous(), self.weights.kv_gamma, keys.contiguous(), scales.contiguous(), slots)
        pointers = (ct.c_void_p(t.data_ptr()) for t in (*inputs, *cache))
        grid = min(self.pair.vectors, len(slots))
        capacity = ct.c_uint64(cache.kv.size(0) * PAGE)
        self.lib.run_pack_rms(ct.c_void_p(stream.npu_stream), *pointers, len(slots), capacity, grid)

    def _project_output(self, gated):
        # Split output columns only. Each projection keeps the full reduction dimension.
        first, last = self.out_parts
        prefix = gated @ first
        self.projections.wait_stream(self.pair.stream)
        try:
            with torch.npu.stream(self.projections):
                suffix = gated @ last
            left = self.pair.scatter(prefix, TP)
        finally:
            self.pair.stream.wait_stream(self.projections)
        suffix.record_stream(self.pair.stream)
        right = self.pair.scatter(suffix, TP)
        return torch.cat((left, right), dim=1)

    def _output(self, full, values):
        split_output = values.ndim == 3 and values.size(1) >= SPLIT_ROWS
        if values.ndim == 3:
            # Decode packs one block per destination. Project the gate during the TP transpose.
            self.projections.wait_stream(self.pair.stream)
            try:
                with torch.npu.stream(self.projections):
                    gate = full @ self.gate
                values = self.pair.transpose(values, TP)
            finally:
                self.pair.stream.wait_stream(self.projections)
            gate.record_stream(self.pair.stream)
        else:
            gate = full @ self.gate
        gated = torch.empty_like(gate)
        size = gated.numel()
        grid = min(self.pair.vectors, (size + 8191) // 8192)
        stream = torch.npu.current_stream(self.pair.device)
        if stream != self.pair.stream or not values.is_contiguous() or values.shape != gate.shape:
            raise ValueError("DSA output must be contiguous and on the transport stream")
        args = (stream.npu_stream, values.data_ptr(), gate.data_ptr(), gated.data_ptr())
        self.lib.run_gate(*map(ct.c_void_p, args), size, grid)
        if split_output:
            return self._project_output(gated)
        return self.pair.scatter(gated @ self.out, TP)

    def prefill(self, x, step: Step, cache: Cache):
        """Local SP rows -> CP2 zigzag attention -> local SP output delta."""
        import torch_npu

        self._check(x, step, cache, True)
        p, w = self.pair, self.weights
        hidden = p.gather(x, TP)
        norm, _ = torch_npu.npu_rms_norm(hidden @ self.qa, w.q_gamma, 1.0e-6)
        # Both query projections consume the same zigzag rows. KV and scores
        # still use contiguous hidden rows in the original CP order.
        norm = zigzag(p, norm)
        query = (norm @ self.local_qb).view(-1, LOCAL, DIM + AUX)
        kv, aux = (hidden @ self.kva).split([KV_RANK, AUX], dim=1)
        kv, _ = torch_npu.npu_rms_norm(kv, w.kv_gamma, 1.0e-6)
        q, qs, keys, scales = _index(hidden, norm, w, self.rotate)
        scores = _index_scores(hidden, self.scores)
        pages = gather_pages(p, step, (_latent(kv, aux), keys, scales), cache)
        combined = _absorb(query, self.k[self.lanes])
        indices = select(q, qs, zigzag(p, scores), pages, step)
        latent = self._prefill_sfa(combined, pages, indices, step)
        value = torch_npu.npu_transpose_batchmatmul(
            latent, self.v[self.lanes], perm_x1=(1, 0, 2), perm_x2=(0, 1, 2), perm_y=(1, 0, 2),
        ).view(-1, LOCAL * DIM)
        return self._output(hidden, zigzag(p, value, inverse=True))

    def decode(self, x, step: Step, cache: Cache):
        """DSpark Verify processes 96 heads on the owner before the TP16 transpose."""
        import torch_npu

        self._check(x, step, cache, False)
        w = self.weights
        _, norm, kva = self._decode_front(x)
        # Join even on transport errors before x and the Q-A rows can be reused.
        self.projections.wait_stream(self.pair.stream)
        try:
            with torch.npu.stream(self.projections):
                query = (norm @ self.qb).view(-1, HEADS, DIM + AUX)
                combined = _absorb(query, self.k)
                q, qs, keys, scales = _index(x, norm, w, self.rotate, self.index_projections)
            full = self.pair.gather(x, TP)
            # Overlap the FP32 score projection and both scales with the Indexer transforms.
            scores = _index_scores(x, self.scores) * (DIM ** -0.5)
        finally:
            self.pair.stream.wait_stream(self.projections)
        # Keep the projection buffers live through their consumers on the transport stream.
        for tensor in (combined, q, qs, keys, scales):
            tensor.record_stream(self.pair.stream)
        self._write_decode(cache, step.slots, kva, keys, scales)
        indices = self._decode_index(q, qs, scores, cache, step)
        latent = self._decode_sfa(combined, cache, indices, step)
        packed = torch_npu.npu_transpose_batchmatmul(
            latent, self.v, bias=None, scale=None, perm_x1=(1, 0, 2), perm_x2=(0, 1, 2),
            perm_y=(1, 0, 2), batch_split_factor=TP,
        )
        return self._output(full, packed.view(TP, step.tokens, LOCAL * DIM))
