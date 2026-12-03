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
    CMP_BLOCKS_DYN, COMPRESSED_CACHE_BYTES, O_SCALE_GROUP, FLASH, ORI_BLOCKS_DYN, T_DYN,
    WINDOW_CACHE_BYTES,
)
from o_proj import (
    DECODE_O_M_TILE, PREFILL_O_M_TILE, O_A_K_TILE, O_A_N_TILE, O_B_K_TILE, O_B_N_TILE, O_PROJ_MAX_WORKERS,
    o_proj_a_mxfp8, o_proj_b_mxfp8_hc_post,
)

WIDTH = FLASH.num_attention_heads * FLASH.head_dim

PADDED = pl.dynamic("flashmla_padded")
PREFILL_KV_ROWS = pl.dynamic("flashmla_kv_rows")
KERNEL_DIR = Path(__file__).parent / "kernels" / "flashmla"
FUSED_SOURCE = KERNEL_DIR / "sparse_attention.cpp"
CANN = Path(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest"))
INCLUDES = (pto_isa_include_dir(), KERNEL_DIR, CANN / "asc", CANN / "asc/include",
            CANN / "asc/include/basic_api", CANN / "include")


@pl.jit.extern(core_type="mixed", aic_source=FUSED_SOURCE, aiv_source=FUSED_SOURCE,
               include_dirs=INCLUDES, dual_aiv_dispatch=True)
def _packed_attention(
    payload: pl.Out[pl.Tensor], q: pl.Tensor, sink: pl.Tensor, window: pl.Tensor, wi: pl.Tensor,
    scales: pl.Out[pl.Tensor], cos: pl.Tensor, sin: pl.Tensor, extra: pl.Tensor, ci: pl.Tensor,
    active: pl.Scalar[pl.INT32], extra_keys: pl.Scalar[pl.INT32],
) -> pl.Tensor:
    ...


@pl.jit.extern(core_type="mixed", aic_source=FUSED_SOURCE, aiv_source=FUSED_SOURCE,
               include_dirs=INCLUDES, dual_aiv_dispatch=True)
def _bf16_attention(
    payload: pl.Out[pl.Tensor], q: pl.Tensor, sink: pl.Tensor, kv: pl.Tensor, indices: pl.Tensor,
    scales: pl.Out[pl.Tensor], cos: pl.Tensor, sin: pl.Tensor, active: pl.Scalar[pl.INT32],
) -> pl.Tensor:
    ...


@pl.jit.inline(auto_scope=False)
def attend_mxfp8(
    q: pl.Tensor, wi: pl.Tensor, window: pl.Tensor, ci: pl.Tensor, extra: pl.Tensor, sink: pl.Tensor,
    cos: pl.Tensor, sin: pl.Tensor, payload: pl.Tensor, scales: pl.Tensor, active: pl.Scalar[pl.INT32],
    extra_keys: pl.constexpr,
):
    workers = pl.max(1, pl.min(active, pl.system.available_cluster_count()))
    with pl.spmd(workers, name_hint="flashmla_decode_mxfp8"):
        _packed_attention(payload, q, sink, window, wi, scales, cos, sin, extra, ci, active, extra_keys)
    return payload, scales


@pl.jit.inline(auto_scope=False)
def attend_prefill_mxfp8(
    q: pl.Tensor, indices: pl.Tensor, kv: pl.Tensor, sink: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor,
    payload: pl.Tensor, scales: pl.Tensor, active: pl.Scalar[pl.INT32],
):
    """Consume DeepInfer's BF16 workspace and merged row indices; emit MXFP8 for O-A."""
    workers = pl.max(1, pl.min(active, pl.system.available_cluster_count()))
    with pl.spmd(workers, name_hint="flashmla_prefill_mxfp8"):
        _bf16_attention(payload, q, sink, kv, indices, scales, cos, sin, active)
    return payload, scales


@pl.jit.inline(auto_scope=False)
def prefill_attention_output(
    q: pl.Tensor, indices: pl.Tensor, kv: pl.Tensor, sink: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor,
    wa: pl.Tensor, sa: pl.Tensor, wb: pl.Tensor, sb: pl.Tensor,
    residual: pl.Tensor, post: pl.Tensor, mix: pl.Tensor, output: pl.Tensor, active: pl.Scalar[pl.INT32],
):
    padded = (active + 31) // 32 * 32
    payload = pl.create_tensor([padded, WIDTH], dtype=pl.FP8E4M3FN)
    scales = pl.create_tensor([padded, WIDTH // O_SCALE_GROUP], dtype=pl.FP8E8M0)
    attend_prefill_mxfp8(q, indices, kv, sink, cos, sin, payload, scales, active)
    oa_payload, oa_scales = o_proj_a_mxfp8(
        payload, scales, wa, sa, active, active, padded,
        PREFILL_O_M_TILE, O_A_N_TILE, O_A_K_TILE, PREFILL_O_M_TILE, O_PROJ_MAX_WORKERS,
    )
    return o_proj_b_mxfp8_hc_post(oa_payload, oa_scales, wb, sb, residual, post, mix, output,
                                  PREFILL_O_M_TILE, O_B_N_TILE, O_B_K_TILE, O_PROJ_MAX_WORKERS)


@pl.jit.inline(auto_scope=False)
def decode_attention_output(
    query: pl.Tensor, wi: pl.Tensor, window: pl.Tensor, ci: pl.Tensor, extra: pl.Tensor, sink: pl.Tensor,
    cos: pl.Tensor, sin: pl.Tensor, wa: pl.Tensor, sa: pl.Tensor, wb: pl.Tensor, sb: pl.Tensor,
    residual: pl.Tensor, post: pl.Tensor, mix: pl.Tensor, output: pl.Tensor,
    active: pl.Scalar[pl.INT32], extra_keys: pl.constexpr,
):
    rows = pl.tensor.dim(output, 0)
    padded = (rows + DECODE_O_M_TILE - 1) // DECODE_O_M_TILE * DECODE_O_M_TILE
    payload = pl.create_tensor([padded, WIDTH], dtype=pl.FP8E4M3FN)
    scales = pl.create_tensor([padded, WIDTH // O_SCALE_GROUP], dtype=pl.FP8E8M0)
    attend_mxfp8(query, wi, window, ci, extra, sink, cos, sin, payload, scales, active, extra_keys)
    oa_payload, oa_scales = o_proj_a_mxfp8(
        payload, scales, wa, sa, rows, active, padded,
        DECODE_O_M_TILE, O_A_N_TILE, O_A_K_TILE, DECODE_O_M_TILE, O_PROJ_MAX_WORKERS,
    )
    o_proj_b_mxfp8_hc_post(
        oa_payload, oa_scales, wb, sb, residual, post, mix, output,
        DECODE_O_M_TILE, O_B_N_TILE, O_B_K_TILE, O_PROJ_MAX_WORKERS,
    )
    return output


@pl.jit.inline(auto_scope=False)
def window_attention_output(
    q: pl.Tensor, wi: pl.Tensor, window: pl.Tensor, sink: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor,
    wa: pl.Tensor, sa: pl.Tensor, wb: pl.Tensor, sb: pl.Tensor,
    residual: pl.Tensor, post: pl.Tensor, mix: pl.Tensor, output: pl.Tensor,
    active: pl.Scalar[pl.INT32],
):
    """Window-only decode, including the draft window. No compressed rows are read."""
    return decode_attention_output(q, wi, window, wi, window, sink, cos, sin, wa, sa, wb, sb,
                                   residual, post, mix, output, active, 0)


@pl.jit(auto_scope=False)
def l2_flashmla_decode(
    q: pl.Tensor[[T_DYN, 32768], pl.BF16],
    wi: pl.Tensor[[T_DYN, 128], pl.INT32],
    window: pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8],
    ci: pl.Tensor[[T_DYN, 512], pl.INT32],
    extra: pl.Tensor[[CMP_BLOCKS_DYN, 128, 1, COMPRESSED_CACHE_BYTES], pl.UINT8],
    sink: pl.Tensor[[64], pl.FP32],
    cos: pl.Tensor[[T_DYN, 32], pl.FP32],
    sin: pl.Tensor[[T_DYN, 32], pl.FP32],
    payload: pl.Out[pl.Tensor[[PADDED, 32768], pl.FP8E4M3FN]],
    scales: pl.Out[pl.Tensor[[PADDED, 1024], pl.FP8E8M0]],
):
    return attend_mxfp8(q, wi, window, ci, extra, sink, cos, sin, payload, scales, pl.tensor.dim(q, 0), 512)


@pl.jit(auto_scope=False)
def l2_flashmla_prefill(
    q: pl.Tensor[[T_DYN, 32768], pl.BF16],
    indices: pl.Tensor[[T_DYN, 640], pl.INT32],
    kv: pl.Tensor[[PREFILL_KV_ROWS, 512], pl.BF16],
    sink: pl.Tensor[[64], pl.FP32],
    cos: pl.Tensor[[T_DYN, 32], pl.FP32],
    sin: pl.Tensor[[T_DYN, 32], pl.FP32],
    payload: pl.Out[pl.Tensor[[PADDED, 32768], pl.FP8E4M3FN]],
    scales: pl.Out[pl.Tensor[[PADDED, 1024], pl.FP8E8M0]],
):
    return attend_prefill_mxfp8(q, indices, kv, sink, cos, sin, payload, scales, pl.tensor.dim(q, 0))


def build_specs(rows, *, prefill=False):
    import torch
    from golden import TensorSpec
    from quant import pack_quantized_cache, quantize_mxfp4_cache, quantize_mxfp8_cache

    # Two opposite keys: after Q RoPE, neighboring heads strongly prefer different pages.
    # Without Q RoPE the queries are orthogonal to both keys. Row zero is completely masked.
    h, d = 64, 512
    row = torch.arange(rows)[:, None]
    sign = (1 - 2 * (torch.arange(h) % 2)).float()
    angle_sign = (1 - 2 * ((row + torch.arange(32)) % 2)).float()
    q = torch.zeros(rows, h, d, dtype=torch.bfloat16)
    q[:, :, -63::2] = -256 * sign[None, :, None] * angle_sign[:, None, :]
    key = (2.0 ** ((torch.arange(d) // 32) % 7 - 3)).bfloat16()
    # A zero group and a maximum between 448 and 512 after OCP scaling
    # distinguish the model's scale algorithm from ceil(log2(amax / 448)).
    key[64:96], key[96:128] = 0, 1.875
    key[-64::2], key[-63::2] = 1, 0
    window = key.repeat(1, 128, 1, 1)
    extra = -2 * window
    wi = torch.full((rows, 128), -1, dtype=torch.int32)
    ci = torch.full((rows, 512), -1, dtype=torch.int32)
    wi[1:, 0], ci[1:, 0] = 17, 29
    values = dict(q=q.flatten(1))
    if prefill:
        values["indices"] = torch.cat((wi, torch.where(ci >= 0, ci + 128, -1)), dim=1)
        values["kv"] = torch.cat((window, extra), dim=1).reshape(-1, d)
    else:
        wp, ws = quantize_mxfp8_cache(window)
        ep, es = quantize_mxfp4_cache(extra, 16, "e4m3")
        values.update(wi=wi, window=pack_quantized_cache(wp, ws), ci=ci, extra=pack_quantized_cache(ep, es))
    values.update(sink=torch.full((h,), -100.0), cos=torch.zeros(rows, 32), sin=angle_sign)
    padded = (rows + 15) // 16 * 16
    return [TensorSpec(k, v.shape, v.dtype, init_value=lambda v=v: v) for k, v in values.items()] + [
        TensorSpec("payload", (padded, h * d), torch.float8_e4m3fn),
        TensorSpec("scales", (padded, h * d // 32), torch.float8_e8m0fnu),
    ]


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
    key_tile: int = 128,
) -> torch.Tensor:
    """Attend packed FP8/FP4 cache rows with online BF16 PV and one final sink."""
    from quant import dequantize_mxfp4_cache, dequantize_mxfp8_cache, unpack_quantized_cache

    tokens = query.shape[0] if num_tokens is None else num_tokens
    heads = sink.numel()
    head_dim = query.shape[-1] if query.ndim == 3 else query.shape[-1] // heads
    q = query[:tokens].reshape(tokens, heads, head_dim)
    output = torch.empty_like(q, dtype=torch.bfloat16)
    sources = [(window, window_indices, False)]
    if compressed_keys:
        sources.append((compressed, compressed_indices[:, :compressed_keys], True))
    for token_begin in range(0, tokens, 128):
        token_end = min(token_begin + 128, tokens)
        chunk = q[token_begin:token_end].float()
        maximum = chunk.new_full(chunk.shape[:-1], -1e30)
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
                next_maximum = torch.maximum(maximum, scores.amax(dim=-1))
                correction = torch.exp(maximum - next_maximum)
                probabilities = torch.exp(scores - next_maximum.unsqueeze(-1))
                probabilities = probabilities.masked_fill(~valid.unsqueeze(1), 0)
                denominator = denominator * correction + probabilities.sum(dim=-1)
                weighted = torch.einsum("thk,tkd->thd", probabilities.bfloat16().float(), values)
                numerator = numerator * correction.unsqueeze(-1) + weighted
                maximum = next_maximum
        final_maximum = torch.maximum(maximum, sink.float())
        correction = torch.exp(maximum - final_maximum)
        denominator = denominator * correction + torch.exp(sink.float() - final_maximum)
        output[token_begin:token_end] = (numerator * (correction / denominator).unsqueeze(-1)).bfloat16()
    return output.reshape(query[:tokens].shape)


def golden_fused_attention(t):
    import torch
    from qkv_proj_rope import golden_rope_tail
    from quant import _quantize_mxfp8_activation, encode_e8m0

    rows = t["q"].shape[0]
    q = golden_rope_tail(t["q"].reshape(rows, 64, 512), t["cos"], t["sin"])
    if "kv" in t:
        o = golden_gather_sparse_attention(q, t["indices"], t["kv"], t["indices"], t["kv"], t["sink"], compressed_keys=0)
    else:
        o = golden_gather_sparse_attention(q, t["wi"], t["window"], t["ci"], t["extra"], t["sink"], compressed_keys=512)
    rotated = golden_rope_tail(o.reshape(rows, 64, 512), t["cos"], t["sin"], inverse=True)
    payload, scale = _quantize_mxfp8_activation(rotated, scale_alg=0)
    t["payload"].view(torch.uint8).zero_()
    t["scales"].view(torch.uint8).zero_()
    t["payload"][:rows] = payload.reshape(rows, -1)
    codes = encode_e8m0(scale).reshape(rows, 64, 4, 4).transpose(1, 2)
    t["scales"].view(torch.uint8)[:rows] = codes.reshape(rows, -1)


if __name__ == "__main__":
    import argparse
    import torch
    from golden import run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-p", "--platform", choices=["a5"], default="a5")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--phase", choices=["both", "decode", "prefill"], default="both")
    parser.add_argument("--rows", type=int, default=33)
    parser.add_argument("--compile-only", action="store_true")
    args = parser.parse_args()
    if args.rows < 2:
        parser.error("at least two rows are needed for the masked and live cases")

    def exact(actual, expected, **_):
        a, b = actual.view(torch.uint8), expected.view(torch.uint8)
        if actual.dtype == torch.float8_e4m3fn:
            equal = (a == b) | (((a | b) & 127) == 0)
        else:
            equal = a == b
        return bool(equal.all()), f"{int((~equal).sum())} incorrect bytes"

    for phase in (("decode", "prefill") if args.phase == "both" else (args.phase,)):
        print(f"[FlashMLA] {phase}", flush=True)
        result = run(
            l2_flashmla_prefill if phase == "prefill" else l2_flashmla_decode,
            build_specs(args.rows, prefill=phase == "prefill"), golden_fn=golden_fused_attention,
            compare_fn={"payload": exact, "scales": exact},
            config=dict(backend_type=args.platform, execution_mode=False, device_id=args.device),
            a5_default_runtime="host_build_graph", compile_only=args.compile_only,
        )
        if not result.passed:
            raise RuntimeError(result.error)
