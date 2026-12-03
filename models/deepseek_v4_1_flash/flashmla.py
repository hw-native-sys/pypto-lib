# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""Ascend 950 sparse decode with inverse RoPE and MXFP8 output."""
import os
from pathlib import Path

import pypto.language as pl
from pypto.runtime import pto_isa_include_dir

from config import (
    CMP_BLOCKS_DYN, FLASHMLA_COMPRESSED_BYTES, DECODE_O_SCALE_GROUP, FLASH, ORI_BLOCKS_DYN, T_DYN, USE_FLASHMLA,
    FLASHMLA_WINDOW_BYTES,
)
from o_proj import (
    DECODE_O_M_TILE, O_A_K_TILE, O_A_N_TILE, O_B_K_TILE, O_B_N_TILE, O_PROJ_MAX_WORKERS,
    o_proj_a_mxfp8_layout, o_proj_b_mxfp8_hc_post,
)
from sparse_attention import gather_sparse_attention_mxfp8

WIDTH = FLASH.num_attention_heads * FLASH.head_dim

PADDED = pl.dynamic("flashmla_padded")
KERNEL_DIR = Path(__file__).parent / "kernels" / "flashmla"
CANN = Path(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest"))
INCLUDES = (pto_isa_include_dir(), KERNEL_DIR, CANN / "asc", CANN / "asc/include",
            CANN / "asc/include/basic_api", CANN / "include")


@pl.jit.extern(core_type="mixed", aic_source=KERNEL_DIR / "decode.cpp", aiv_source=KERNEL_DIR / "decode.cpp",
               include_dirs=INCLUDES, dual_aiv_dispatch=True)
def _decode(
    payload: pl.Out[pl.Tensor], q: pl.Tensor, sink: pl.Tensor, window: pl.Tensor, extra: pl.Tensor,
    wi: pl.Tensor, ci: pl.Tensor, scales: pl.Out[pl.Tensor], cos: pl.Tensor, sin: pl.Tensor,
    active: pl.Scalar[pl.INT32], window_rows: pl.Scalar[pl.INT32], extra_rows: pl.Scalar[pl.INT32],
    window_keys: pl.Scalar[pl.INT32], extra_keys: pl.Scalar[pl.INT32], padded: pl.Scalar[pl.INT32],
) -> pl.Tensor:
    ...


@pl.jit.inline(auto_scope=False)
def attend_decode_mxfp8(
    q: pl.Tensor, wi: pl.Tensor, window: pl.Tensor, ci: pl.Tensor, extra: pl.Tensor, sink: pl.Tensor,
    cos: pl.Tensor, sin: pl.Tensor, payload: pl.Tensor, scales: pl.Tensor, active: pl.Scalar[pl.INT32],
    extra_keys: pl.constexpr,
):
    window_rows = pl.tensor.dim(window, 0) * pl.tensor.dim(window, 1)
    extra_rows = pl.tensor.dim(extra, 0) * pl.tensor.dim(extra, 1)
    padded = pl.tensor.dim(payload, 0)
    workers = pl.max(1, pl.min(active, pl.system.available_cluster_count()))
    with pl.spmd(workers, name_hint="flashmla_decode_mxfp8"):
        _decode(payload, q, sink, window, extra, wi, ci, scales, cos, sin,
                active, window_rows, extra_rows, pl.tensor.dim(wi, 1), extra_keys, padded)
    return payload, scales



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
    scales = pl.create_tensor([padded, WIDTH // DECODE_O_SCALE_GROUP], dtype=pl.FP8E8M0)
    if USE_FLASHMLA:
        attend_decode_mxfp8(query, wi, window, ci, extra, sink, cos, sin, payload, scales, active, extra_keys)
    else:
        gather_sparse_attention_mxfp8(
            query, wi, window, ci, extra, sink, payload, scales, cos, sin, padded, active, compressed_keys=extra_keys,
        )
    oa_payload, oa_scales = o_proj_a_mxfp8_layout(
        payload, scales, wa, sa, rows, active, padded,
        DECODE_O_M_TILE, O_A_N_TILE, O_A_K_TILE, DECODE_O_M_TILE, O_PROJ_MAX_WORKERS, scale_fragment=128 if USE_FLASHMLA else 256,
    )
    o_proj_b_mxfp8_hc_post(
        oa_payload, oa_scales, wb, sb, residual, post, mix, output,
        DECODE_O_M_TILE, O_B_N_TILE, O_B_K_TILE, O_PROJ_MAX_WORKERS,
    )
    return output


@pl.jit(auto_scope=False)
def l2_flashmla_decode(
    q: pl.Tensor[[T_DYN, 32768], pl.BF16],
    wi: pl.Tensor[[T_DYN, 128], pl.INT32],
    window: pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, FLASHMLA_WINDOW_BYTES], pl.UINT8],
    ci: pl.Tensor[[T_DYN, 512], pl.INT32],
    extra: pl.Tensor[[CMP_BLOCKS_DYN, 128, 1, FLASHMLA_COMPRESSED_BYTES], pl.UINT8],
    sink: pl.Tensor[[64], pl.FP32],
    cos: pl.Tensor[[T_DYN, 32], pl.FP32],
    sin: pl.Tensor[[T_DYN, 32], pl.FP32],
    payload: pl.Out[pl.Tensor[[PADDED, 32768], pl.FP8E4M3FN]],
    scales: pl.Out[pl.Tensor[[PADDED, 1024], pl.FP8E8M0]],
):
    return attend_decode_mxfp8(q, wi, window, ci, extra, sink, cos, sin, payload, scales, pl.tensor.dim(q, 0), 512)


def build_specs(rows):
    import torch
    from golden import TensorSpec
    from quant import pack_decode_cache, quantize_mxfp4_cache, quantize_mxfp8_cache

    # Two opposite keys: after Q RoPE, neighboring heads strongly prefer different pages.
    # Without Q RoPE the queries are orthogonal to both keys. Row zero is completely masked.
    h, d = 64, 512
    row = torch.arange(rows)[:, None]
    sign = (1 - 2 * (torch.arange(h) % 2)).float()
    angle_sign = (1 - 2 * ((row + torch.arange(32)) % 2)).float()
    q = torch.zeros(rows, h, d, dtype=torch.bfloat16)
    q[:, :, -63::2] = -256 * sign[None, :, None] * angle_sign[:, None, :]
    key = (2.0 ** ((torch.arange(d) // 32) % 7 - 3)).bfloat16()
    key[-64::2], key[-63::2] = 1, 0
    window = key.repeat(1, 128, 1, 1)
    extra = -2 * window
    wp, ws = quantize_mxfp8_cache(window)
    ep, es = quantize_mxfp4_cache(extra, 16, "e4m3")
    wi = torch.full((rows, 128), -1, dtype=torch.int32)
    ci = torch.full((rows, 512), -1, dtype=torch.int32)
    wi[1:, 0], ci[1:, 0] = 17, 29
    values = dict(q=q.flatten(1), wi=wi, window=pack_decode_cache(wp, ws, compact=True), ci=ci,
                  extra=pack_decode_cache(ep, es, compact=True), sink=torch.full((h,), -100.0),
                  cos=torch.zeros(rows, 32), sin=angle_sign)
    padded = (rows + 15) // 16 * 16
    return [TensorSpec(k, v.shape, v.dtype, init_value=lambda v=v: v) for k, v in values.items()] + [
        TensorSpec("payload", (padded, h * d), torch.float8_e4m3fn),
        TensorSpec("scales", (padded, h * d // 32), torch.float8_e8m0fnu),
    ]


def golden_decode(t):
    import torch
    from qkv_proj_rope import golden_rope_tail
    from quant import _quantize_mxfp8_activation, encode_e8m0
    from sparse_attention import golden_gather_sparse_attention

    rows = t["q"].shape[0]
    q = golden_rope_tail(t["q"].reshape(rows, 64, 512), t["cos"], t["sin"])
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

    result = run(
        l2_flashmla_decode, build_specs(args.rows), golden_fn=golden_decode,
        compare_fn={"payload": exact, "scales": exact},
        config=dict(backend_type=args.platform, execution_mode=False, device_id=args.device),
        a5_default_runtime="host_build_graph", compile_only=args.compile_only,
    )
    if not result.passed:
        raise RuntimeError(result.error)
