# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""Ascend 950 sparse prefill and decode with inverse RoPE and MXFP8 output."""
import os
from pathlib import Path

import torch

import pypto.language as pl
from pypto.runtime import pto_isa_include_dir

from config import (
    CMP_BLOCKS_DYN, COMPRESSED_CACHE_BYTES, FLASH, ORI_BLOCKS_DYN, T_DYN,
    WINDOW_CACHE_BYTES,
)
from o_proj import (
    HC_ROW_TILE, PREFILL_O_M_TILE, O_A_K_TILE, O_A_N_TILE, O_B_K_TILE, O_B_N_TILE, O_PROJ_MAX_WORKERS,
    _o_b_hc_prefill, o_proj_a_mxfp8,
)
from quant import MX_GROUP

LOCAL_H, HEAD_DIM = FLASH.num_attention_heads, FLASH.head_dim
WIDTH = LOCAL_H * HEAD_DIM
D = FLASH.hidden_size
WINDOW_KEYS, INDEX_TOPK = FLASH.sliding_window, FLASH.index_topk

MERGE_ROWS = 16
MERGE_MAP_ROWS = 32768
PADDED = pl.dynamic("flashmla_padded")
PREFILL_KV_ROWS = pl.dynamic("flashmla_kv_rows")
KERNEL_DIR = Path(__file__).parent / "kernels"
FUSED_SOURCE = KERNEL_DIR / "sparse_attention.cpp"
CANN = Path(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest"))
INCLUDES = (pto_isa_include_dir(), KERNEL_DIR, CANN / "asc", CANN / "asc/include",
            CANN / "asc/include/basic_api", CANN / "include")


@pl.jit.extern(core_type="mixed", aic_source=FUSED_SOURCE, aiv_source=FUSED_SOURCE,
               include_dirs=INCLUDES, dual_aiv_dispatch=True)
def decode_mla_kernel(
    q: pl.Tensor, sink: pl.Tensor, window: pl.Tensor, wi: pl.Tensor,
    cos: pl.Tensor, sin: pl.Tensor, extra: pl.Tensor, ci: pl.Tensor,
    payload: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor], scratch: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INT32], extra_keys: pl.Scalar[pl.INT32],
) -> None:
    ...


@pl.jit.extern(core_type="mixed", aic_source=FUSED_SOURCE, aiv_source=FUSED_SOURCE,
               include_dirs=INCLUDES, dual_aiv_dispatch=True)
def prefill_mla_kernel(
    q: pl.Tensor, sink: pl.Tensor, kv: pl.Tensor, indices: pl.Tensor,
    cos: pl.Tensor, sin: pl.Tensor,
    payload: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor], scratch: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INT32],
) -> None:
    ...


@pl.jit.inline(auto_scope=False)
def decode_mla(
    q: pl.Tensor, wi: pl.Tensor, window: pl.Tensor, ci: pl.Tensor, extra: pl.Tensor, sink: pl.Tensor,
    cos: pl.Tensor, sin: pl.Tensor, active: pl.Scalar[pl.INT32], extra_keys: pl.constexpr,
):
    """Run decode FlashMLA and return its MXFP8 activations and scale backing."""
    payload = pl.create_tensor([pl.max(1, active), WIDTH], dtype=pl.FP8E4M3FN)
    scale_rows = pl.max(16, (active + 15) // 16 * 16)
    scales = pl.create_tensor([WIDTH // (2 * MX_GROUP), scale_rows], dtype=pl.INT16)
    scratch = pl.create_tensor([pl.max(active, 1), WIDTH // MX_GROUP], dtype=pl.UINT8)
    with pl.spmd(pl.system.available_cluster_count(), sync_start=True, name_hint="flash_mla"):
        decode_mla_kernel(q, sink, window, wi, cos, sin, extra, ci, payload, scales, scratch, active, extra_keys)
    return payload, scales


@pl.jit.inline(auto_scope=False)
def prefill_mla(
    q: pl.Tensor, indices: pl.Tensor, kv: pl.Tensor, sink: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor,
    payload: pl.Tensor, scales: pl.Tensor, active: pl.Scalar[pl.INT32],
):
    """Consume DeepInfer's BF16 workspace and merged row indices; emit MXFP8 for O-A."""
    scratch = pl.create_tensor([pl.max(active, 1), WIDTH // MX_GROUP], dtype=pl.UINT8)
    with pl.spmd(pl.system.available_cluster_count(), sync_start=True, name_hint="flash_mla"):
        prefill_mla_kernel(q, sink, kv, indices, cos, sin, payload, scales, scratch, active)
    return payload, scales


@pl.jit.inline(auto_scope=False)
def merge_prefill_indices(merged: pl.Tensor, window: pl.Tensor, selected: pl.Tensor, main_map: pl.Tensor,
                          main_offset: pl.Scalar[pl.INDEX], active: pl.Scalar[pl.INT32]):
    """Join workspace SWA indices with the dynamically selected physical compressed slots."""
    # DeepInfer's Ascend kv_index_cat uses separate strided window and main
    # stores. Our indexer returns physical slots, so remap before adding the offset.
    map_size = pl.tensor.dim(main_map, 0)
    blocks = (active + MERGE_ROWS - 1) // MERGE_ROWS
    workers = pl.max(1, pl.min(blocks, 2 * pl.system.available_cluster_count()))
    if map_size <= MERGE_MAP_ROWS:
        with pl.spmd(workers, name_hint="prefill_merge_indices"):
            worker = pl.tile.get_block_idx()
            mapping = pl.load(main_map, [0], [MERGE_MAP_ROWS], valid_shape=[map_size], target_memory=pl.Mem.Vec)
            limit = pl.cast(map_size, pl.UINT32)
            offset = pl.cast(main_offset, pl.INT32)
            for block in pl.range(worker, blocks, workers):
                row = block * MERGE_ROWS
                count = pl.min(MERGE_ROWS, active - row)
                swa = pl.load(window, [row, 0], [MERGE_ROWS, 128], valid_shape=[count, 128], target_memory=pl.Mem.Vec)
                pl.store(swa, [row, 0], merged)
                src = pl.load(selected, [row, 0], [MERGE_ROWS, 512], valid_shape=[count, 512], target_memory=pl.Mem.Vec)
                slots = pl.tile.reshape(pl.set_validshape(src, MERGE_ROWS, 512), [MERGE_ROWS * 512])
                out = pl.tile.create([MERGE_ROWS * 512], dtype=pl.INT32, target_memory=pl.Mem.Vec)
                with pl.reg_scope():
                    full = pl.reg.full_mask(lanes=64)
                    missing = pl.reg.broadcast(-1, lanes=64, dtype=pl.INT32)
                    for step in pl.hardware_loop(count * 8):
                        slot = pl.reg.load(slots, step * 64, lanes=64)
                        idx = pl.reg.interpret_cast(slot, dtype=pl.UINT32)
                        live = pl.reg.compares(idx, limit, full, predicate="lt")
                        relative = pl.reg.gather(mapping, idx, live)
                        mapped = pl.reg.compares(relative, 0, live, predicate="ge")
                        absolute = pl.reg.adds(relative, offset, full)
                        _write = pl.reg.store(out, step * 64, pl.reg.select(mapped, absolute, missing))
                panel = pl.set_validshape(pl.tile.reshape(out, [MERGE_ROWS, 512]), count, 512)
                pl.store(panel, [row, 128], merged)
    else:
        # A large physical pool need not fit in UB even for a short query chunk.
        lanes = pl.max(1, pl.min(active, 2 * pl.system.available_cluster_count()))
        with pl.spmd(lanes, name_hint="prefill_merge_large_map"):
            worker = pl.tile.get_block_idx()
            for row in pl.range(worker, active, lanes):
                merged[row:row + 1, 0:128] = window[row:row + 1, :]
                scalar_slots = pl.load(selected, [row, 0], [1, 512], target_memory=pl.Mem.Vec)
                for col in pl.range(512):
                    scalar_slot = pl.tile.read(scalar_slots, [0, col])
                    scalar_index = pl.cast(-1, pl.INT32)
                    if scalar_slot >= 0 and scalar_slot < pl.tensor.dim(main_map, 0):
                        scalar_relative = pl.read(main_map, [scalar_slot])
                        if scalar_relative >= 0:
                            scalar_index = scalar_relative + pl.cast(main_offset, pl.INT32)
                    scalar_write = pl.tile.write(scalar_slots, [0, col], scalar_index)
                pl.store(scalar_slots, [row, 128], merged)
    return merged


@pl.jit.inline(auto_scope=False)
def prefill_attention_projection(
    q: pl.Tensor, indices: pl.Tensor, kv: pl.Tensor, sink: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor,
    wa: pl.Tensor, sa: pl.Tensor, wb: pl.Tensor, sb: pl.Tensor,
    output: pl.Tensor, active: pl.Scalar[pl.INT32],
):
    padded = (active + 31) // 32 * 32
    payload = pl.create_tensor([pl.max(1, active), WIDTH], dtype=pl.FP8E4M3FN)
    scale_rows = pl.max(16, (active + 15) // 16 * 16)
    scales = pl.create_tensor([WIDTH // (2 * MX_GROUP), scale_rows], dtype=pl.INT16)
    prefill_mla(q, indices, kv, sink, cos, sin, payload, scales, active)
    oa_payload, oa_scales = o_proj_a_mxfp8(
        payload, scales, wa, sa, active, active, padded,
        PREFILL_O_M_TILE, O_A_N_TILE, O_A_K_TILE, PREFILL_O_M_TILE, O_PROJ_MAX_WORKERS,
    )
    tasks = ((active + PREFILL_O_M_TILE - 1) // PREFILL_O_M_TILE) * (D // O_B_N_TILE)
    workers = pl.max(1, pl.min(tasks, pl.min(O_PROJ_MAX_WORKERS, pl.system.available_cluster_count())))
    return _o_b_hc_prefill(
        oa_payload, wb, oa_scales, sb, output, output, output, output,
        active, workers, PREFILL_O_M_TILE, O_B_N_TILE, O_B_K_TILE, HC_ROW_TILE, 2 * O_B_K_TILE,
        auto_vf_sync=False, l1_banks=2, weight_cache=pl.CachePolicy.DEFAULT,
        residual_cache=pl.CachePolicy.DEFAULT, fuse_hc=False, task_name="proj_o_b",
    )


@pl.jit(auto_scope=False)
def l2_decode_mla(
    q: pl.Tensor[[T_DYN, 32768], pl.BF16],
    wi: pl.Tensor[[T_DYN, 128], pl.INT32],
    window: pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8],
    ci: pl.Tensor[[T_DYN, 512], pl.INT32],
    extra: pl.Tensor[[CMP_BLOCKS_DYN, 128, 1, COMPRESSED_CACHE_BYTES], pl.UINT8],
    sink: pl.Tensor[[64], pl.FP32],
    cos: pl.Tensor[[T_DYN, 32], pl.FP32],
    sin: pl.Tensor[[T_DYN, 32], pl.FP32],
    payload: pl.Out[pl.Tensor[[PADDED, 32768], pl.FP8E4M3FN]],
    scales: pl.Out[pl.Tensor[[512, PADDED], pl.INT16]],
    active: pl.Scalar[pl.INT32], start: pl.Scalar[pl.INT32], compressed_keys: pl.Scalar[pl.INT32],
):
    # Slice the physical inputs to exercise nonzero offsets and poisoned padding.
    end = start + pl.max(1, active)
    query = q[start:end, :]
    window_indices = wi[start:end, :]
    compressed_indices = ci[start:end, :]
    cosine = cos[start:end, :]
    sine = sin[start:end, :]
    extra_keys = INDEX_TOPK
    if compressed_keys == 0:
        extra_keys = 0
    scratch = pl.create_tensor([pl.max(active, 1), WIDTH // MX_GROUP], dtype=pl.UINT8)
    with pl.spmd(pl.system.available_cluster_count(), sync_start=True, name_hint="flash_mla"):
        decode_mla_kernel(query, sink, window, window_indices, cosine, sine, extra,
                          compressed_indices, payload, scales, scratch, active, extra_keys)
    return payload, scales


@pl.jit(auto_scope=False)
def l2_prefill_mla(
    q: pl.Tensor[[T_DYN, 32768], pl.BF16],
    indices: pl.Tensor[[T_DYN, 640], pl.INT32],
    kv: pl.Tensor[[PREFILL_KV_ROWS, 512], pl.BF16],
    sink: pl.Tensor[[64], pl.FP32],
    cos: pl.Tensor[[T_DYN, 32], pl.FP32],
    sin: pl.Tensor[[T_DYN, 32], pl.FP32],
    payload: pl.Out[pl.Tensor[[PADDED, 32768], pl.FP8E4M3FN]],
    scales: pl.Out[pl.Tensor[[512, PADDED], pl.INT16]],
):
    return prefill_mla(q, indices, kv, sink, cos, sin, payload, scales, pl.tensor.dim(q, 0))


def _rope_inputs(rows, prefill):
    from quant import pack_quantized_cache, quantize_mxfp4_cache, quantize_mxfp8_cache

    # Two opposite keys: after Q RoPE, neighboring heads strongly prefer different pages.
    # Without Q RoPE the queries are orthogonal to both keys. Row zero is completely masked.
    h, d = LOCAL_H, HEAD_DIM
    row = torch.arange(rows)[:, None]
    sign = (1 - 2 * (torch.arange(h) % 2)).float()
    angle_sign = (1 - 2 * ((row + torch.arange(32)) % 2)).float()
    q = torch.zeros(rows, h, d, dtype=torch.bfloat16)
    q[:, :, -63::2] = -256 * sign[None, :, None] * angle_sign[:, None, :]
    key = (2.0 ** ((torch.arange(d) // 32) % 7 - 3)).bfloat16()
    # Cover the scale floor, an exact 448 boundary and a value above it.
    key[64:96], key[96:128], key[128:160] = 0, 1.875, 1.75
    key[-64::2], key[-63::2] = 1, 0
    # A 45-degree inverse rotation raises this pair's maximum past 1.75.
    key[-2:] = 1.5
    cos = torch.zeros(rows, 32)
    cos[:, -1] = 2 ** -0.5
    angle_sign[:, -1] *= 2 ** -0.5
    window = key.repeat(1, 128, 1, 1)
    extra = -2 * window
    wi = torch.full((rows, 128), -1, dtype=torch.int32)
    ci = torch.full((rows, 512), -1, dtype=torch.int32)
    wi[1::2, 0], ci[1::2, 0] = 17, 29
    # A masked pair must leave the following live pair in its original slot.
    wi[2::2, 2], ci[2::2, 3] = 17, 29
    values = dict(q=q.flatten(1))
    if prefill:
        values["indices"] = torch.cat((wi, torch.where(ci >= 0, ci + 128, -1)), dim=1)
        values["kv"] = torch.cat((window, extra), dim=1).reshape(-1, d)
    else:
        wp, ws = quantize_mxfp8_cache(window)
        ep, es = quantize_mxfp4_cache(extra, 16, "e4m3")
        values.update(wi=wi, window=pack_quantized_cache(wp, ws), ci=ci, extra=pack_quantized_cache(ep, es))
    values.update(sink=torch.full((h,), -100.0), cos=cos, sin=angle_sign)
    return values


def _packed_inputs(rows, active, start, compressed_keys, case):
    from quant import pack_quantized_cache, quantize_mxfp4_cache, quantize_mxfp8_cache

    window_pages = 1 if case == "codes" else 2
    compressed_pages = 1 if not compressed_keys or case in ("codes", "empty-compressed") else 4
    generator = torch.Generator().manual_seed(4102026 + active)
    query = torch.randn(rows, LOCAL_H * HEAD_DIM, generator=generator).mul_(0.35).bfloat16()
    window = torch.randn(window_pages, 128, 1, HEAD_DIM, generator=generator).mul_(0.6).bfloat16()
    wp, ws = quantize_mxfp8_cache(window)
    wi = torch.full((rows, WINDOW_KEYS), -1, dtype=torch.int32)
    for row in range(rows):
        kind = row % 6
        if kind == 1:
            wi[row, :13] = torch.arange(13, dtype=torch.int32) + 127
        elif kind == 2:
            wi[row] = (torch.arange(WINDOW_KEYS, dtype=torch.int32) + 221) % 256
        elif kind == 3:
            wi[row] = torch.arange(WINDOW_KEYS, dtype=torch.int32) + 96
        elif kind == 4:
            wi[row] = torch.randint(0, 256, (WINDOW_KEYS,), generator=generator, dtype=torch.int32)
            wi[row, ::7] = -1
            wi[row, 5:9] = 17
        elif kind == 5:
            wi[row, :65] = torch.arange(65, dtype=torch.int32) + 64
    compressed = torch.randn(compressed_pages, 128, 1, HEAD_DIM, generator=generator).mul_(0.6).bfloat16()
    cp, cs = quantize_mxfp4_cache(compressed, 16, "e4m3")
    ci = torch.randint(0, compressed_pages * 128, (rows, INDEX_TOPK), generator=generator, dtype=torch.int32)
    ci[:, ::19] = torch.iinfo(torch.int32).min
    ci[:, 5:9] = 17
    if case == "codes":
        wp = torch.linspace(-448, 448, 128 * HEAD_DIM).reshape(1, 128, 1, HEAD_DIM)
        wp = wp.to(torch.float8_e4m3fn)
        physical_rows = torch.arange(128).reshape(128, 1)
        packed = torch.arange(128 * (HEAD_DIM // 2)).reshape(128, HEAD_DIM // 2)
        cp = ((packed * 37 + physical_rows * 13) % 256).to(torch.uint8)
        cp = cp.reshape(1, 128, 1, HEAD_DIM // 2)
        scales = torch.tensor([0.125, 0.25, 1.0, 64.0], dtype=torch.bfloat16)
        row_scale = (2.0 ** (physical_rows.remainder(5) - 2)).bfloat16()
        ws = scales.repeat(128 * (HEAD_DIM // 32) // 4).reshape(128, HEAD_DIM // 32) * row_scale
        cs = scales.repeat(128 * (HEAD_DIM // 16) // 4).reshape(128, HEAD_DIM // 16) * row_scale
        ws = ws.reshape(1, 128, 1, HEAD_DIM // 32).to(torch.float8_e8m0fnu)
        cs = cs.reshape(1, 128, 1, HEAD_DIM // 16).to(torch.float8_e4m3fn)
        wi.fill_(-2)
        ci.fill_(torch.iinfo(torch.int32).min)
        for row in range(rows):
            if compressed_keys and row % 2:
                ci[row, 0] = row % 128
            else:
                wi[row, 0] = row % 128
        query.zero_()
    elif case == "empty-compressed":
        ci.fill_(-1)
    elif case == "tile-transitions":
        # Per worker: eight sparse queries, all four compressed parts
        # live on the ninth, then holes again in the suffix.
        ci.fill_(torch.iinfo(torch.int32).min)
        current = ci[start:start + active]
        batch_end = 8 * 32
        dense_end = batch_end + 32
        current[:batch_end, 130:133] = 17
        current[batch_end:dense_end, ::128] = torch.arange(INDEX_TOPK // 128, dtype=torch.int32)
        current[dense_end:, 400:403] = 29
    else:
        ci[(wi < 0).all(dim=-1)] = -1
    if active:
        wi[start] = -1
        ci[start] = -1
    query[:start] = float("nan")
    query[start + active:] = float("nan")
    values = dict(q=query, wi=wi, window=pack_quantized_cache(wp, ws))
    values.update(ci=ci, extra=pack_quantized_cache(cp, cs))
    if not compressed_keys:
        values["ci"].fill_(-1)
        values["extra"].zero_()
    values["sink"] = torch.full((LOCAL_H,), -100.0) if case == "codes" else torch.linspace(-6.0, -1.0, LOCAL_H)
    values["cos"] = torch.ones(rows, 32)
    values["sin"] = torch.zeros(rows, 32)
    return values


def build_specs(active, *, prefill=False, case="rope", start=0, compressed_keys=INDEX_TOPK):
    from golden import ScalarSpec, TensorSpec

    if case == "rope":
        values = _rope_inputs(active, prefill)
    else:
        values = _packed_inputs(start + active + 1, active, start, compressed_keys, case)
    padded = max(16, (active + 15) // 16 * 16)
    specs = [TensorSpec(k, v.shape, v.dtype, init_value=v) for k, v in values.items()]
    specs += [TensorSpec("payload", (padded, WIDTH), torch.float8_e4m3fn),
              TensorSpec("scales", (WIDTH // (2 * MX_GROUP), padded), torch.int16)]
    if not prefill:
        specs += [ScalarSpec("active", torch.int32, active, compile_runtime=True),
                  ScalarSpec("start", torch.int32, start, compile_runtime=True),
                  ScalarSpec("compressed_keys", torch.int32, compressed_keys)]
    return specs


def golden_gather_sparse_attention(
    query: torch.Tensor,
    window_indices: torch.Tensor,
    window: torch.Tensor,
    compressed_indices: torch.Tensor,
    compressed: torch.Tensor,
    sink: torch.Tensor,
    *,
    compressed_keys: int,
    num_tokens: int | None = None,
    key_tile: int = 64,
) -> torch.Tensor:
    """Attend packed FP8/FP4 cache rows with online BF16 PV and one final sink."""
    from quant import dequantize_mxfp4_cache, dequantize_mxfp8_cache, unpack_quantized_cache

    tokens = query.shape[0] if num_tokens is None else num_tokens
    heads = sink.numel()
    head_group = min(32, heads)
    head_dim = query.shape[-1] if query.ndim == 3 else query.shape[-1] // heads
    q = query[:tokens].reshape(tokens, heads, head_dim)
    output = torch.empty_like(q, dtype=torch.float32)
    sources = [(window, window_indices, False)]
    if compressed_keys:
        sources.append((compressed, compressed_indices[:, :compressed_keys], True))
    for token_begin in range(0, tokens, 128):
        token_end = min(token_begin + 128, tokens)
        chunk = q[token_begin:token_end].float()
        maximum = chunk.new_full(chunk.shape[:-1], -1e30)
        scale_max = maximum
        denominator = torch.zeros_like(maximum)
        numerator = torch.zeros_like(chunk)
        for cache, indices, fp4 in sources:
            flat_cache = cache.reshape(-1, cache.shape[-1])
            for begin in range(0, indices.shape[-1], key_tile):
                rows = indices[token_begin:token_end, begin:begin + key_tile].long()
                valid = rows >= 0
                if not valid.any():
                    continue
                packed = flat_cache[rows.clamp_min(0)]
                if packed.dtype == torch.bfloat16:
                    values = packed
                else:
                    payload, scales = unpack_quantized_cache(packed, fp4, head_dim=head_dim)
                    if fp4:
                        values = dequantize_mxfp4_cache(payload, scales, 16, "e4m3")
                    else:
                        values = dequantize_mxfp8_cache(payload, scales)
                values = values.bfloat16().float().masked_fill(~valid.unsqueeze(-1), 0)
                scores = torch.einsum("thd,tkd->thk", chunk, values) * head_dim**-0.5
                scores = scores.masked_fill(~valid.unsqueeze(1), -1e30)
                maximum = torch.maximum(maximum, scores.amax(dim=-1))
                # FlashMLA tracks the running maximum separately from the one used for PV.
                # Each AIV rescales its 32 heads together when any scaled logit rises by > 6.
                delta = (maximum - scale_max).unflatten(-1, (-1, head_group))
                rescale = (delta.amax(dim=-1, keepdim=True) > 6).expand_as(delta).flatten(-2)
                next_scale_max = torch.where(rescale, maximum, scale_max)
                correction = torch.exp(scale_max - next_scale_max)
                probabilities = torch.exp(scores - next_scale_max.unsqueeze(-1))
                probabilities = probabilities.masked_fill(~valid.unsqueeze(1), 0)
                denominator = denominator * correction + probabilities.sum(dim=-1)
                weighted = torch.einsum("thk,tkd->thd", probabilities.bfloat16().float(), values)
                numerator = numerator * correction.unsqueeze(-1) + weighted
                scale_max = next_scale_max
        final_maximum = torch.maximum(scale_max, sink.float())
        correction = torch.exp(scale_max - final_maximum)
        denominator = denominator * correction + torch.exp(sink.float() - final_maximum)
        output[token_begin:token_end] = numerator * (correction / denominator).unsqueeze(-1)
    return output.reshape(query[:tokens].shape)


def fused_checks(exact):
    # Apply attention tolerance in BF16 space, then round its
    # endpoints into the actual group's E4M3 scale. Padding and code fixtures are exact.
    reference = {}

    def golden(t):
        from qkv_proj_rope import golden_rope_tail
        from quant import quantize_mxfp8_upward_e8m0

        n = int(t.get("active", t["q"].shape[0]))
        start = int(t.get("start", 0))
        rows = slice(start, start + n)
        cos, sin = t["cos"][rows], t["sin"][rows]
        q = golden_rope_tail(t["q"][rows].reshape(n, LOCAL_H, HEAD_DIM), cos, sin)
        if "kv" in t:
            value = golden_gather_sparse_attention(q, t["indices"], t["kv"], t["indices"], t["kv"],
                                                   t["sink"], compressed_keys=0)
        else:
            value = golden_gather_sparse_attention(q, t["wi"][rows], t["window"], t["ci"][rows], t["extra"],
                                                   t["sink"], compressed_keys=int(t["compressed_keys"]), key_tile=64)
        value = golden_rope_tail(value, cos, sin, inverse=True)
        value = value.reshape(n, LOCAL_H * HEAD_DIM // 32, 32).float()
        reference["value"] = value
        t["payload"].view(torch.uint8).zero_()
        t["scales"].view(torch.uint8).zero_()
        if n:
            payload, codes = quantize_mxfp8_upward_e8m0(value.flatten(1))
            t["payload"][:n] = payload.reshape(n, -1)
            t["scales"][:, :n].copy_(codes.contiguous().view(torch.int16).T)

    def check(actual, expected, *, actual_outputs, **_):
        v = reference["value"]
        n = len(v)
        padding = actual[:, n:] if actual.dtype == torch.int16 else actual[n:].view(torch.uint8)
        if padding.count_nonzero():
            return False, "padded output is not zero"
        if exact or not n:
            a, b = actual.view(torch.uint8), expected.view(torch.uint8)
            eq = a == b
            if actual.dtype == torch.float8_e4m3fn:
                eq |= ((a | b) & 127) == 0
        else:
            from quant import mxfp8_upward_exponent

            def upward(amax):
                return (mxfp8_upward_exponent(amax) + 127).to(torch.uint8)

            err = 0.003 + 0.03 * v.abs()
            codes = actual_outputs["scales"][:, :n].T.contiguous().view(torch.uint8)
            if actual.dtype == torch.int16:
                lo = upward((v.abs() - err).clamp_min(0).amax(-1))
                hi = upward((v.abs() + err).amax(-1))
                eq = (codes >= lo) & (codes <= hi)
                eq &= (v.abs().amax(-1) != 0) | (codes == 105)
            else:
                inv = torch.exp2(127 - codes.float()).unsqueeze(-1)
                def rounded(x):
                    return (x * inv).clamp(-448, 448).to(torch.float8_e4m3fn).float()
                a = actual[:n].float().reshape_as(v)
                eq = (a >= rounded(v - err)) & (a <= rounded(v + err))
        return bool(eq.all()), f"{int((~eq).sum())} invalid MXFP8 output values"

    return golden, {"payload": check, "scales": check}


def _cases(phase, rows):
    if phase != "decode":
        yield True, "rope", rows or 33, 0, 0
    if phase == "prefill":
        return
    yield False, "rope", rows or 33, 0, INDEX_TOPK
    if rows is not None:
        return
    for keys in (0, INDEX_TOPK):
        for n in (0, 1, 3, 33, 64, 96, 128, 129):
            yield False, "normal", n, 0, keys
        yield False, "normal", 7, 3, keys
        yield False, "normal", 72, 1, keys
        yield False, "codes", 7, 3, keys
    yield False, "codes", 72, 1, INDEX_TOPK
    yield False, "tile-transitions", 320, 1, INDEX_TOPK
    yield False, "empty-compressed", 128, 1, INDEX_TOPK


if __name__ == "__main__":
    import argparse
    from golden import run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-p", "--platform", choices=["a5"], default="a5")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--phase", choices=["both", "decode", "prefill"], default="both")
    parser.add_argument("--rows", type=int, help="Run only the RoPE fixture with this many rows")
    parser.add_argument("--compile-only", action="store_true")
    args = parser.parse_args()
    if args.rows is not None and args.rows < 2:
        parser.error("at least two rows are needed for the masked and live cases")

    torch.set_num_threads(8)
    for prefill, case, n, start, keys in _cases(args.phase, args.rows):
        print(f"[FlashMLA] {prefill=} {case=} {n=} {start=} {keys=}", flush=True)
        golden, checks = fused_checks(case in ("rope", "codes") or n <= 1)
        result = run(
            l2_prefill_mla if prefill else l2_decode_mla,
            build_specs(n, prefill=prefill, case=case, start=start, compressed_keys=keys),
            golden_fn=golden, compare_fn=checks,
            config=dict(backend_type=args.platform, execution_mode=False, device_id=args.device),
            a5_default_runtime="host_build_graph", compile_only=args.compile_only,
        )
        if not result.passed:
            raise RuntimeError(result.error)
