# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check paged DSA Prefill, Verify and truncation at 2048 visible positions."""
# ci: no-sim
# ci: devices=2

import argparse
from copy import copy

import torch
import torch.nn.functional as F

from golden import validate_golden
from models.Kimi.dsa.attention import (
    BF, DSA, FP8, PAIRED_REQUESTS, SPLIT_ROWS, Weights, _absorb, _index, _index_scores, _latent,
    select, sparse_attention,
)
from models.Kimi.dsa.cache import (
    SPLIT_PAGES, SPLIT_REQUESTS, _index_metadata, allocate, decode_step, prefill_step, write, zigzag,
)
from models.Kimi.dsa.config import (
    AUX, DIM, HEADS, INDEX, KV_RANK, LOCAL, MAX_PROMPT, MAX_REQUESTS, PAGE, Q_RANK, STEPS, TOP_K, TP, WIDTH,
)
from models.Kimi.tp.transport import run_pair


def example_weights(seed=402):
    gen = torch.Generator().manual_seed(seed)

    def matrix(n, k):
        return (torch.randn(n, k, generator=gen) * (0.65 / k**0.5)).bfloat16()

    return Weights(
        matrix(Q_RANK, WIDTH), torch.ones(Q_RANK, dtype=BF), matrix(HEADS * (DIM + AUX), Q_RANK),
        matrix(KV_RANK + AUX, WIDTH), torch.ones(KV_RANK, dtype=BF), matrix(HEADS * 2 * DIM, KV_RANK),
        matrix(INDEX * DIM, Q_RANK), matrix(DIM, WIDTH), matrix(INDEX, WIDTH), torch.ones(DIM, dtype=BF),
        torch.zeros(DIM, dtype=BF), matrix(LOCAL * DIM, WIDTH), matrix(WIDTH, LOCAL * DIM),
    )


def _index_projection_check(layer):
    # Compare each MX payload and its scales at the boundary consumed by paged selection.
    gen = torch.Generator().manual_seed(831)
    for requests in (1, MAX_REQUESTS // 2, MAX_REQUESTS):
        rows = requests * STEPS
        x = torch.randn(rows, WIDTH, generator=gen).bfloat16().to(layer.pair.device)
        norm = torch.randn(rows, Q_RANK, generator=gen).bfloat16().to(layer.pair.device)
        args = (x, norm, layer.weights, layer.rotate)
        expected = _index(*args)
        actual = _index(*args, layer.index_projections)
        scores = _index_scores(x, layer.scores) * (DIM ** -0.5)
        reference = F.linear(x.float(), layer.weights.score.float()) * (INDEX ** -0.5) * (DIM ** -0.5)
        if not torch.equal(scores.view(torch.uint8).cpu(), reference.view(torch.uint8).cpu()):
            raise AssertionError(f"Decode Indexer scores differ at {requests} requests")
        for name, a, b in zip(("q", "qs", "k", "ks"), actual, expected, strict=True):
            same = torch.equal(a.view(torch.uint8).cpu(), b.view(torch.uint8).cpu())
            if a.shape != b.shape or a.dtype != b.dtype or not same:
                raise AssertionError(f"Decode Indexer {name} differs at {requests} requests")


def _absorb_check(layer):
    # Compare the combined content and auxiliary channels before sparse attention.
    gen = torch.Generator().manual_seed(832)
    for requests in (1, MAX_REQUESTS // 2, MAX_REQUESTS):
        shape = (requests * STEPS, HEADS, DIM + AUX)
        query = torch.randn(shape, generator=gen).bfloat16().to(layer.pair.device)
        content, extra = query.split([DIM, AUX], dim=-1)
        absorbed = (content.transpose(0, 1) @ layer.k).transpose(0, 1)
        expected = torch.cat((absorbed, extra), dim=-1)
        actual = _absorb(query, layer.k)
        validate_golden({"absorbed": actual}, {"absorbed": expected}, atol=0, rtol=0)


def _index_check(p):
    # Exactly TOP_K of the visible positions have a positive dot product.
    # The expected set crosses page boundaries and excludes both ends.
    starts = (100, 3)
    step = decode_step(p.device, [TOP_K + 256, TOP_K + STEPS + 9])
    # The resident cache can outlive the page table for the current batch.
    cache = allocate(p.device, step.pages + 1)
    codes = torch.tensor([-1.0, 1.0]).to(FP8).view(torch.uint8).tolist()
    cache.keys.fill_(codes[0])
    for request, start in enumerate(starts):
        offset = (1 + request * step.table.size(1)) * PAGE + start
        cache.keys.flatten(0, 2)[offset:offset + TOP_K].fill_(codes[1])
    cache.scales.fill_(127)
    q = torch.full((step.tokens, INDEX, DIM), codes[1], device=p.device, dtype=torch.uint8)
    qs = torch.full((step.tokens, INDEX, DIM // 64, 2), 127, device=p.device, dtype=torch.uint8)
    scores = torch.ones(step.tokens, INDEX, device=p.device)
    result = select(q, qs, scores, cache, step).cpu().sort(-1).values
    offsets = torch.tensor(starts, dtype=torch.int32).repeat_interleave(STEPS)
    truth = offsets[:, None, None] + torch.arange(TOP_K, dtype=torch.int32)
    validate_golden({"topk": result}, {"topk": truth}, atol=0, rtol=0)


def _index_batch_check(layer):
    p = layer.pair
    # Reuse read-only prefix pages. Give every request its own final two pages across the boundary.
    gen = torch.Generator().manual_seed(557 + p.rank)
    full_width = (MAX_PROMPT + STEPS + PAGE - 1) // PAGE
    cases = (
        (PAIRED_REQUESTS, SPLIT_PAGES - 1), (PAIRED_REQUESTS, SPLIT_PAGES), (PAIRED_REQUESTS, full_width),
        (SPLIT_REQUESTS - 1, SPLIT_PAGES), (SPLIT_REQUESTS, SPLIT_PAGES - 1),
        (SPLIT_REQUESTS, SPLIT_PAGES), (MAX_REQUESTS, SPLIT_PAGES + 1), (MAX_REQUESTS, full_width),
    )
    for count, width in cases:
        table = torch.arange(width, 0, -1, dtype=torch.int32).repeat(count, 1)
        table[:, -2:] = torch.arange(width + 1, width + 2 * count + 1, dtype=torch.int32).view(count, 2)
        limit = min(width * PAGE, MAX_PROMPT + STEPS)
        lengths = [limit] * count
        padded = table.clone()
        padded[0, -1] = 0
        try:
            decode_step(p.device, lengths, padded)
        except ValueError as exc:
            if "Page zero" not in str(exc):
                raise
        else:
            raise AssertionError("Decode accepted a null page inside the live prefix")
        lengths[0] -= PAGE
        step = decode_step(p.device, lengths, padded)
        grouped = count >= SPLIT_REQUESTS and width >= SPLIT_PAGES
        if (step.metadata.ndim == 2) != grouped:
            raise AssertionError("Unexpected Decode Indexer grouping")
        cache = allocate(p.device, step.pages)
        # Repeated keys produce ties. Compare IDs in selection order before sparse attention.
        code = torch.tensor(1.).to(FP8).view(torch.uint8).item()
        cache.keys.fill_(code)
        cache.scales.fill_(127)
        q = torch.randn(step.tokens, INDEX, DIM, generator=gen).to(FP8).view(torch.uint8).to(p.device)
        qs = torch.full((step.tokens, INDEX, DIM // 64, 2), 127, device=p.device, dtype=torch.uint8)
        scores = torch.randn(step.tokens, INDEX, generator=gen).to(p.device)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=p.stream):
            actual = layer._decode_index(q, qs, scores, cache, step)
        for turn in range(3 if width == full_width else 2):
            if turn:
                lengths = [limit - (i * 17) % PAGE for i in range(count)]
                mapped = table.flip(0)
                mapped[:, :-2] = mapped[:, :-2].flip(1)
                if width == full_width:
                    # Move private Verify pages to the end of two short live prefixes.
                    lengths[:2] = [STEPS, TOP_K + 1]
                    mapped[0, 0] = mapped[0, -1]
                    boundary = TOP_K // PAGE
                    mapped[1, boundary - 1:boundary + 1] = mapped[1, -2:]
                if turn == 2:
                    # In paired mode every second Cube has an empty interval on this replay.
                    lengths = [STEPS] * count
                    mapped[:, 0] = table[:, -1]
                    mapped[:, 1:] = 0
                updated = decode_step(p.device, lengths, mapped)
                for dst, source in zip(step[:6], updated[:6], strict=True):
                    dst.copy_(source)
                keys = torch.randn(cache.keys.shape, generator=gen).to(FP8)
                cache.keys.copy_(keys.view(torch.uint8))
            # Check both BSND groups at full batch and a single reference call at the thresholds.
            reference = step
            if width != full_width:
                meta = _index_metadata(None, step.lengths, decode=True)
                reference = step._replace(metadata=meta)
            expected = select(q, qs, scores, cache, reference, scaled=True)
            graph.replay()
            p.check()
            validate_golden({"index_batch": actual}, {"index_batch": expected}, atol=0, rtol=0)

        if width == full_width:
            # Give every 14K chunk a distinct key. Every new score clears the
            # previous cutoff with positive weights and none do with negative weights.
            updated = decode_step(p.device, [limit] * count, table)
            for dst, source in zip(step[:6], updated[:6], strict=True):
                dst.copy_(source)
            q.fill_(code)
            page = torch.arange(width)
            chunk = page // 112
            # Three quarters of each chunk clear the cutoff. Two chunks overflow the pending buffer.
            dense = (chunk + 1) * (page % 4 != 0)
            # Eight pages per chunk pass. The fourth chunk needs a relative position above 32767.
            sparse = (chunk + 1) * (page % 112 < 8)
            levels = torch.zeros(len(cache.keys), dtype=torch.uint8)
            for pattern, sign in ((chunk + 1, 1.), (chunk + 1, -1.), (dense, 1.), (sparse, 1.)):
                values = pattern.float().to(FP8).view(torch.uint8)
                levels[table[0, :-2].long()] = values[:-2]
                levels[width + 1:] = values[-2:].repeat(count)
                cache.keys.copy_(levels[:, None, None, None].expand(cache.keys.shape).contiguous())
                scores.fill_(sign)
                expected = select(q, qs, scores, cache, step, scaled=True)
                graph.replay()
                p.check()
                validate_golden({"index_cutoff": actual}, {"index_cutoff": expected}, atol=0, rtol=0)


def _prefill_pack_check(device):
    # Exact BF16 inputs put 92 and 216 halfway between adjacent E4M3 codes.
    # Vary the scale across both rows and groups. A zero group has a zero descale.
    rows = TP
    scales = torch.tensor([7 / 1024, 1 / 128, 0, 1 / 256], dtype=torch.float32).repeat(rows, 1)
    scales[1::2] *= 2
    values = torch.zeros(rows, KV_RANK // 128, 128)
    values[:, :, :8] = torch.tensor([448, -448, 92, -92, 216, -216, 0.0, -0.0])
    values[:, 2].zero_()
    latent = (values * scales.unsqueeze(-1)).flatten(1).bfloat16()
    aux = torch.arange(rows * AUX).view(rows, AUX).bfloat16()
    fields = (values.to(FP8).flatten(1), aux, scales)
    expected = torch.cat([t.view(torch.uint8) for t in fields], dim=1)
    packed = _latent(latent.to(device), aux.to(device))
    validate_golden({"prefill_kv": packed.cpu()}, {"prefill_kv": expected}, atol=0, rtol=0)


def _prefill_check(layer):
    # Use distinct rows for both halves and exercise a partially filled last page.
    p = layer.pair
    rows = TOP_K // (2 * TP) + 1
    step = prefill_step(p.device, p.rank, rows)
    tokens = step.tokens
    order = torch.arange(2 * tokens, dtype=torch.int32).view(-1, 1).expand(-1, INDEX).contiguous()
    local = order.chunk(2)[p.rank].to(p.device)
    quarters = order.chunk(4)
    target = torch.cat((quarters[p.rank], quarters[3 - p.rank]))
    p.barrier()
    moved = zigzag(p, local)
    restored = zigzag(p, moved, inverse=True)
    p.check()
    validate_golden({"zigzag": moved.cpu()}, {"zigzag": target}, atol=0, rtol=0)
    validate_golden({"restored": restored}, {"restored": local}, atol=0, rtol=0)

    gen = torch.Generator().manual_seed(410)
    pages = allocate(p.device, step.pages)
    latent = torch.randn(2 * tokens, KV_RANK, generator=gen).bfloat16().to(p.device)
    aux = torch.randn(2 * tokens, AUX, generator=gen).bfloat16().to(p.device)
    pages.kv.view(torch.uint8).flatten(0, 2)[PAGE:PAGE + 2 * tokens].copy_(_latent(latent, aux))
    query = torch.randn(tokens, LOCAL, KV_RANK + AUX, generator=gen).bfloat16().to(p.device)
    # Randomize key order on both sides of the causal Top-K boundary.
    indices = torch.full((tokens, 1, TOP_K), -1, dtype=torch.int32)
    for i, pos in enumerate(target[:, 0].tolist()):
        n = min(pos + 1, TOP_K)
        indices[i, 0, :n] = torch.randperm(pos + 1, generator=gen)[:n]
    ids = indices.to(p.device)
    padded = F.pad(query, (0, 0, 0, 8 - LOCAL))
    expected = sparse_attention(padded, pages, ids, step)[:, :LOCAL].contiguous()
    actual = layer._prefill_sfa(query, pages, ids, step)
    validate_golden({"prefill_sfa": actual}, {"prefill_sfa": expected}, atol=0, rtol=0)


def _decode_kv(kva, gamma, rms=None):
    latent, aux = kva.float().split([KV_RANK, AUX], dim=1)
    if rms is None:
        rms = (latent.square().mean(-1, keepdim=True) + 1.0e-6).sqrt()
    groups = (latent / rms * gamma.float()).view(len(kva), -1, 128)
    scale = groups.abs().amax(-1, keepdim=True).clamp_min(1.0e-4) / 448
    data = (groups / scale).clamp(-448, 448).to(FP8)
    return data, aux.bfloat16().contiguous(), scale


def _decode_sfa_check(layer):
    # Exercise every tail length with physical pages in a different order on each rank.
    pair = layer.pair
    gen = torch.Generator().manual_seed(854 + pair.rank)
    lengths = [TOP_K - PAGE + n for n in range(STEPS, PAGE + 1, STEPS)]
    lengths.extend([STEPS, PAGE + 1, TOP_K + STEPS])
    stride = TOP_K // PAGE + 1
    blocks = len(lengths) * stride
    table = torch.randperm(blocks, generator=gen).int().view(len(lengths), stride) + 1
    step = decode_step(pair.device, lengths, table)
    pages = allocate(pair.device, step.pages)
    latent = torch.randn(blocks * PAGE, KV_RANK, generator=gen).bfloat16()
    aux = torch.randn(blocks * PAGE, AUX, generator=gen).bfloat16()
    fields = _latent(latent.to(pair.device), aux.to(pair.device))
    pages.kv.view(torch.uint8)[1:].flatten(0, 2).copy_(fields)
    query = torch.randn(step.tokens, HEADS, KV_RANK + AUX, generator=gen).bfloat16().to(pair.device)
    ids = torch.full((step.tokens, 1, TOP_K), -1, dtype=torch.int32)
    for row in range(step.tokens):
        visible = lengths[row // STEPS] - STEPS + row % STEPS + 1
        ids[row, 0, :min(visible, TOP_K)] = torch.randperm(visible, generator=gen)[:TOP_K]
    indices = ids.to(pair.device)
    expected = sparse_attention(query, pages, indices, step)
    actual = layer._decode_sfa(query, pages, indices, step)
    validate_golden({"decode_sfa": actual}, {"decode_sfa": expected}, atol=0, rtol=0)


def _front_check(layer, w):
    gen = torch.Generator().manual_seed(407)
    for rows in (STEPS, 17 * STEPS, MAX_REQUESTS * STEPS):
        x = torch.randn(rows, WIDTH, generator=gen).bfloat16()
        x[0].zero_()
        raw, norm, kva = layer._decode_front(x.to(layer.pair.device))
        expected = _linear(x, w.qa)
        for name, actual, target in (
            ("qa", raw, expected), ("query_norm", norm, _norm(expected, w.q_gamma)),
            ("kva", kva, _linear(x, w.kva)),
        ):
            validate_golden({name: actual}, {name: target}, rtol=0.01, atol=0.001)


def _pack_check(layer, unit_energy):
    # Cross reversed physical pages with more rows than vector workers.
    device = layer.pair.device
    requests = MAX_REQUESTS
    table = torch.arange(2 * requests, 0, -1, dtype=torch.int32).view(requests, 2)
    step = decode_step(device, [PAGE + 1 + i % STEPS for i in range(requests)], table)
    gen = torch.Generator().manual_seed(406)
    # Dyadic inputs keep the reduction exact across CPU and Vector summation orders.
    kva = torch.randint(-64, 65, (step.tokens, KV_RANK + AUX), generator=gen).bfloat16() / 32
    if unit_energy:
        kva[:, :KV_RANK] = torch.where(kva[:, :KV_RANK] > 0, 1., -1.)
    if layer.pair.rank:
        # Include negative gamma on all-zero rows without changing the layer used for Decode.
        layer = copy(layer)
        gamma = torch.linspace(-1.3, 1.3, KV_RANK).bfloat16().to(device)
        layer.weights = layer.weights._replace(kv_gamma=gamma)
    kva[0, :KV_RANK] = 0
    kva[1, :128] = 1.0e-32
    gamma = layer.weights.kv_gamma.cpu()
    root = (kva[:, :KV_RANK].float().square().mean(1, keepdim=True) + 1.e-6).sqrt()

    def pack(rms):
        fields = _decode_kv(kva, gamma, rms)
        return torch.cat([v.contiguous().view(torch.uint8).flatten(1) for v in fields], dim=1)

    packed = pack(root)
    keys = torch.randint(256, (step.tokens, DIM), dtype=torch.uint8, generator=gen).to(device)
    scales = torch.randint(256, (step.tokens, DIM // 32), dtype=torch.uint8, generator=gen).to(device)
    expected = allocate(device, step.pages)
    actual = allocate(device, step.pages)
    write(expected, step.slots, (packed.to(device), keys, scales))
    layer._write_decode(actual, step.slots, kva.to(device), keys, scales)

    def compare_kv(a, b, **kwargs):
        # For dyadic rows allow one FP32 ULP at the RMS root between CPU and Vector.
        # All 656 bytes must agree for the same root. Unused rows must stay untouched.
        correct = (a == b).flatten(0, 2).all(dim=1)
        slots = step.slots.cpu()
        live = a.flatten(0, 2)[slots]
        for bound in (torch.zeros_like(root), torch.full_like(root, torch.inf)):
            alternate = pack(torch.nextafter(root, bound))
            correct[slots] |= (live == alternate).all(dim=1)
        return bool(correct.all()), f"Invalid cache rows: {(~correct).sum().item()}"

    comparisons = {} if unit_energy else {"kv": compare_kv}
    for name, a, b in zip(actual._fields, actual, expected, strict=True):
        validate_golden({name: a.view(torch.uint8)}, {name: b.view(torch.uint8)},
                        compare_fn=comparisons, atol=0, rtol=0)


def _gather(shards, rank):
    return torch.cat([*shards, *([shards[1 - rank]] * (TP - 2))])


def _scatter(partials, rank):
    a, b = [v.view(TP, -1, WIDTH).float() for v in partials]
    result = a[rank] + b[rank]
    for i in range(2, TP):
        result.add_((a if rank else b)[i])
    return result.bfloat16()


def _linear(x, w):
    return F.linear(x.float(), w.float()).bfloat16()


def _norm(x, w):
    y = x.float()
    return (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1.0e-6) * w).bfloat16()


def _values(x, w, fields, heads, start):
    # The short correctness case sees fewer than 2048 tokens. The sparse
    # softmax then has precisely the dense causal support on the used pages.
    kv, aux = fields
    # The 950 SFA kernel casts descaled KV to the BF16 query dtype before QK and PV.
    kv = kv.bfloat16().float()
    query = _linear(_norm(_linear(x, w.qa), w.q_gamma), w.qb[:heads * (DIM + AUX)])
    no_rope, extra = query.view(len(x), heads, DIM + AUX).split([DIM, AUX], -1)
    k, v = w.kvb.view(HEADS, 2 * DIM, KV_RANK)[:heads].chunk(2, dim=1)
    absorbed = (no_rope.transpose(0, 1).float() @ k.float()).bfloat16().float()
    logits = (absorbed @ kv.t() + extra.transpose(0, 1).float() @ aux.t()) * (DIM + AUX) ** -0.5
    mask = torch.arange(len(kv))[None] > torch.arange(start, start + len(x))[:, None]
    logits.masked_fill_(mask, float("-inf"))
    latent = (logits.softmax(-1) @ kv).bfloat16()
    y = (latent.float() @ v.transpose(1, 2).float()).bfloat16()
    return y.transpose(0, 1).flatten(1)


def _cache_fields(buf, projected, start):
    packed = buf.kv.view(torch.uint8).cpu().flatten(0, 2)
    if packed[:PAGE].count_nonzero().item():
        raise AssertionError("Null page was overwritten")
    used = packed[PAGE:PAGE + start + len(projected)]
    kv = used[:, :KV_RANK].view(FP8).float().view(-1, KV_RANK // 128, 128)
    scale = used[:, KV_RANK + 2 * AUX:].view(torch.float32)
    kv = (kv * scale.unsqueeze(-1)).flatten(1)
    aux = used[:, KV_RANK:KV_RANK + 2 * AUX].view(BF).float()
    expected = _norm(projected[:, :KV_RANK], torch.ones(KV_RANK))
    if not (kv[start:] - expected).norm() < 0.04 * expected.norm():
        raise AssertionError("Invalid per-128 FP8 cache values or scales")
    validate_golden({"aux": aux[start:]}, {"aux": projected[:, KV_RANK:].float()}, rtol=0.01, atol=0.001)
    return kv, aux


def _out(value, x, w):
    return _linear(value * _linear(x, w.gate).float().sigmoid().bfloat16(), w.out)


def _output_check(layer):
    # Compare both TP16 reductions with the full-width projection, including signed zeros.
    pair = layer.pair
    gen = torch.Generator().manual_seed(211 + pair.rank)
    values = torch.randn(TP * SPLIT_ROWS, LOCAL * DIM, generator=gen).bfloat16().to(pair.device)
    expected = pair.scatter(values @ layer.out, TP)
    actual = layer._project_output(values)
    pair.check()
    if not torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)):
        raise AssertionError("Split Decode projection changed the reduced BF16 output")


def _decode_replay_check(layer, requests):
    # Change the gate and Indexer inputs after capture, then replay the original batch.
    p = layer.pair
    step = decode_step(p.device, [STEPS] * requests)
    cache = allocate(p.device, step.pages)
    gen = torch.Generator().manual_seed(209 + p.rank)
    a, b = torch.randn((2, step.tokens, WIDTH), generator=gen).bfloat16().to(p.device).unbind()
    x = a.clone()
    p.barrier()
    first = layer.decode(a, step, cache)
    second = layer.decode(b, step, cache)
    p.check()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=p.stream):
        result = layer.decode(x, step, cache)
    for signal, expected in ((b, second), (a, first)):
        x.copy_(signal)
        for field in cache:
            field.view(torch.uint8).zero_()
        graph.replay()
        p.check()
        validate_golden({"decode_replay": result}, {"decode_replay": expected}, atol=0, rtol=0)


def _run(p):
    w = example_weights()
    layer = DSA(p, w)
    _index_projection_check(layer)
    _absorb_check(layer)
    _index_check(p)
    _index_batch_check(layer)
    _prefill_pack_check(p.device)
    _prefill_check(layer)
    _decode_sfa_check(layer)
    _output_check(layer)
    _decode_replay_check(layer, SPLIT_ROWS // STEPS - 1)
    _decode_replay_check(layer, SPLIT_ROWS // STEPS)
    _front_check(layer, w)
    _pack_check(layer, unit_energy=True)
    _pack_check(layer, unit_energy=False)
    gen = torch.Generator().manual_seed(6891)
    prompt = torch.randn((2, 4, WIDTH), generator=gen).bfloat16()
    pref = prefill_step(p.device, p.rank, 4)
    table = torch.tensor([[1, 2]], dtype=torch.int32)
    cache = allocate(p.device, 1 + table.numel())
    p.barrier()
    y = layer.prefill(prompt[p.rank].to(p.device), pref, cache)
    p.check()
    full = [_gather(prompt, r) for r in range(2)]
    both = torch.cat(full)
    fields = _cache_fields(cache, _linear(both, w.kva), 0)
    partials = [_out(_values(a, w, fields, LOCAL, r * len(a)), a, w) for r, a in enumerate(full)]
    target = _scatter(partials, p.rank)
    _verify(y, target, "prefill")
    # Shrink the live prefix and then its page table without reallocating the cache.
    for start, label in ((PAGE, "verify"), (PAGE - STEPS // 2, "cross_page"), (0, "short")):
        tokens = torch.randn((2, STEPS, WIDTH), generator=gen).bfloat16()
        active = table[:, :1] if start == 0 else table
        step = decode_step(p.device, [start + STEPS], active)
        _verify_decode(p, layer, w, tokens, cache, step, start, label)


def _verify_decode(p, layer, w, tokens, cache, step, start, label):
    p.barrier()
    y = layer.decode(tokens[p.rank].to(p.device), step, cache)
    p.check()
    fields = _cache_fields(cache, _linear(tokens[p.rank], w.kva), start)
    values = []
    for rank in range(2):
        if rank != p.rank:
            # Reconstruct the other owner's eight new KV rows independently.
            raw = _linear(tokens[rank], w.kva)
            data, _, scale = _decode_kv(raw, w.kv_gamma)
            kv = (data.float() * scale).flatten(1)
            history = torch.cat((fields[0][:start], kv)), torch.cat((fields[1][:start], raw[:, KV_RANK:].float()))
        else:
            history = fields
        value = _values(tokens[rank], w, history, HEADS, start)
        values.append(value.view(STEPS, TP, -1).transpose(0, 1))
    partials = []
    for rank in range(2):
        recv = values[1 - rank].clone()
        recv[rank] = values[rank][rank]
        recv[1 - rank] = values[1 - rank][rank]
        partials.append(_out(recv.flatten(0, 1), _gather(tokens, rank), w))
    _verify(y, _scatter(partials, p.rank), label)


def _verify(actual, expected, label):
    ref = expected.float()
    relative = (actual.cpu().float() - ref).norm() / ref.norm()
    print(f"{label} relative L2 {relative.item():.7f}", flush=True)
    if not relative < 0.02:
        raise AssertionError(f"{label} relative L2 exceeds 2%")
    validate_golden({label: actual}, {label: expected}, atol=0.01, rtol=0.04)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", help="Two allocated device indices separated by a comma")
    run_pair(_run, devices=parser.parse_args().device)
