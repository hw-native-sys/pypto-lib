# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""DSpark sliding-window attention with HC pre/post processing."""

from __future__ import annotations

import pypto.language as pl

from quant import decode_window_cache_compare
from models.deepseek_v4_1_flash.dspark_attn import build_attention_specs, golden_dspark_attn

from config import (
    DECODE_BATCH, DSPARK_QUERY_WIDTH, DSPARK_SWA_INDEX_WIDTH, FLASH, ORI_BLOCKS_DYN, T_DYN,
    WINDOW_CACHE_BYTES,
)
from hc import (
    build_decode_attention_hc_specs, decode_attention_fixture_inputs, golden_decode_attention_hc, mega_mhc,
)
from qkv_proj_rope import (
    DECODE_ROPE_ROWS_DYN, NATIVE_WEIGHT_BYTES, decode_qkv_fixture_names, prepare_decode_qkv_specs,
)
from decode_swa import decode_swa as dspark_attn


# model config
HC_MULT = FLASH.hc_mult
HC_DIM = FLASH.hc_dim
MIX_HC = FLASH.mix_hc
D = FLASH.hidden_size
HEAD_DIM = FLASH.head_dim
LOCAL_H = FLASH.num_attention_heads
LOCAL_O_GROUPS = FLASH.o_groups
LOCAL_O_WIDTH = LOCAL_O_GROUPS * FLASH.o_lora_rank
O_GROUP_IN = FLASH.num_attention_heads * HEAD_DIM // FLASH.o_groups
O_LORA = FLASH.o_lora_rank
ROPE_DIM = FLASH.qk_rope_head_dim


@pl.jit(auto_scope=False)
def l2_dspark_attn(
    previous: pl.Tensor[[T_DYN, D], pl.BF16],
    residual: pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16],
    prev_post_mix: pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32],
    prev_residual_mix: pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32],
    pre_mix: pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32],
    hc_attn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[3], pl.FP32],
    hc_attn_base: pl.Tensor[[MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[D], pl.BF16],
    wqkv: pl.Tensor[[NATIVE_WEIGHT_BYTES], pl.UINT8],
    kv_norm_weight: pl.Tensor[[HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[LOCAL_O_GROUPS, O_GROUP_IN // 64, O_LORA], pl.INT16],
    wo_b: pl.Tensor[[D, LOCAL_O_WIDTH], pl.FP8E4M3FN],
    wo_b_scale: pl.Tensor[[LOCAL_O_WIDTH // 64, D], pl.INT16],
    rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    qkv_rope_table: pl.Tensor[[DECODE_ROPE_ROWS_DYN, ROPE_DIM], pl.FP32],
    qkv_positions: pl.Tensor[[T_DYN], pl.INT32],
    window_slots: pl.Tensor[[T_DYN], pl.INT32],
    window_indices: pl.Tensor[[T_DYN, DSPARK_SWA_INDEX_WIDTH], pl.INT32],
    window_cache: pl.InOut[pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    output: pl.Out[pl.Tensor[[T_DYN, D], pl.BF16]],
    next_residual: pl.Out[pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16]],
    next_post_mix: pl.Out[pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32]],
    next_residual_mix: pl.Out[pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32]],
    next_pre_mix: pl.Out[pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32]],
    num_tokens: pl.Scalar[pl.INT32],
):
    previous.bind_dynamic(0, T_DYN)
    qkv_rope_table.bind_dynamic(0, DECODE_ROPE_ROWS_DYN)
    window_cache.bind_dynamic(0, ORI_BLOCKS_DYN)
    mhc_rows = pl.tensor.dim(previous, 0)
    bucket = pl.cast(mhc_rows, pl.UINT64) * pl.cast(1315423911, pl.UINT64) + pl.cast(num_tokens, pl.UINT64)
    pl.system.set_outer_calendar_hash(bucket)
    normalized = pl.create_tensor([mhc_rows, D], dtype=pl.BF16)
    payload = pl.create_tensor([mhc_rows, D], dtype=pl.FP8E4M3FN)
    mhc_scale_pitch = (mhc_rows + 3) // 4 * 4
    scales = pl.create_tensor([D // 64, mhc_scale_pitch], dtype=pl.INT16)
    mega_mhc(
        previous, residual, pre_mix, prev_post_mix, prev_residual_mix,
        hc_attn_fn, hc_attn_scale, hc_attn_base, attn_norm_weight,
        next_residual, next_pre_mix, next_post_mix, next_residual_mix,
        normalized, payload, scales,
    )
    dspark_attn(
        payload, scales, wqkv, kv_norm_weight, attn_sink, wo_a, wo_a_scale, wo_b, wo_b_scale, rope_cos,
        rope_sin, qkv_rope_table, qkv_positions, window_slots, window_indices, window_cache, output,
        num_tokens,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="V4.1 DSpark non-causal SWA validation")
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a5"], default="a5")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--runtime-dir", type=str, default=None)
    args = parser.parse_args()
    if args.execution_mode:
        parser.error("DSpark native attention requires A5 device execution; simulator support is unavailable")
    from golden import ratio_allclose, run

    args.golden_data = None
    fixture_names = decode_qkv_fixture_names(l2_dspark_attn.param_names)
    original = build_attention_specs(param_names=decode_attention_fixture_inputs(fixture_names))
    original = build_decode_attention_hc_specs(original, fixture_names, 43, trim_rows=DECODE_BATCH * DSPARK_QUERY_WIDTH)

    def golden(tensors):
        golden_decode_attention_hc(tensors, golden_dspark_attn, swa_outputs=True)

    specs, _, _, reference = prepare_decode_qkv_specs(
        original, args, l2_dspark_attn.param_names, golden,
    )
    result = run(
        a5_default_runtime="host_build_graph",
        fn=l2_dspark_attn,
        specs=specs,
        golden_fn=reference,
        compare_fn={
            "output": ratio_allclose(atol=1e-2, rtol=1.0 / 128),
            "next_pre_mix": ratio_allclose(atol=2.5e-5, rtol=5e-3),
            "next_post_mix": ratio_allclose(atol=2.5e-5, rtol=5e-3),
            "next_residual_mix": ratio_allclose(atol=2.5e-5, rtol=5e-3),
            "next_residual": ratio_allclose(atol=5e-4, rtol=8e-3, max_error_ratio=1e-3),
            "window_cache": decode_window_cache_compare(DECODE_BATCH * DSPARK_QUERY_WIDTH),
        },
        config={"backend_type": args.backend_type, "device_id": args.device,
                "execution_mode": args.execution_mode},
        compile_only=args.compile_only,
        runtime_dir=args.runtime_dir,
    )
    print(result)
    if not result.passed:
        raise SystemExit(1)
