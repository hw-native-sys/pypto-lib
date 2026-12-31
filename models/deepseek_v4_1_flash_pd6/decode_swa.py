# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""SWA decode attention with HC."""


from quant import decode_window_cache_compare

import pypto.language as pl

from models.deepseek_v4_1_flash.decode_swa import build_swa_specs, golden_swa

from config import FLASH as M, T_DYN, ORI_BLOCKS_DYN, WINDOW_CACHE_BYTES, DECODE_BATCH
from qkv_proj_rope import (
    DECODE_ROPE_ROWS_DYN, NATIVE_WEIGHT_BYTES,
    decode_qkv_fixture_names, prepare_decode_qkv_specs, qkv_proj,
)
from flashmla import decode_mla
from o_proj import o_proj
from hc import (
    build_decode_attention_hc_specs, decode_attention_fixture_inputs, golden_decode_attention_hc, mega_mhc,
)


# model config
LOCAL_H = M.num_attention_heads
LOCAL_O_GROUPS = M.o_groups
LOCAL_O_WIDTH = M.o_groups * M.o_lora_rank
D = M.hidden_size
HEAD_DIM = M.head_dim
ROPE_DIM = M.qk_rope_head_dim
Q_LORA = M.q_lora_rank
O_LORA = M.o_lora_rank
O_GROUP_IN = M.num_attention_heads * M.head_dim // M.o_groups
HC_MULT = M.hc_mult
HC_DIM = M.hc_dim
MIX_HC = M.mix_hc
MX_GROUP = M.weight_block_size[0]


@pl.jit.inline(auto_scope=False)
def decode_swa(
    payload: pl.Tensor[[T_DYN, D], pl.FP8E4M3FN],
    scales: pl.Tensor,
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
    window_indices: pl.Tensor,
    window_cache: pl.InOut[pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    output: pl.Out[pl.Tensor[[T_DYN, D], pl.BF16]],
    num_tokens: pl.Scalar[pl.INT32],
):
    """Share the target and draft attention path. Each L2 entry defines its own window width."""
    tokens = pl.tensor.dim(payload, 0)
    q = pl.create_tensor([tokens, LOCAL_H * HEAD_DIM], dtype=pl.BF16)
    qkv_proj(
        payload, scales, kv_norm_weight, wqkv, qkv_rope_table, qkv_positions,
        window_slots, window_cache, tokens, q,
    )

    attn_payload, attn_scales = decode_mla(
        q, window_indices, window_cache, window_indices, window_cache,
        attn_sink, qkv_rope_table, qkv_positions, num_tokens, 0,
    )
    o_proj(
        attn_payload, attn_scales, wo_a, wo_a_scale, wo_b, wo_b_scale, output, num_tokens, prefill=False,
    )
    return output


@pl.jit
def l2_decode_swa(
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
    window_indices: pl.Tensor[[T_DYN, 128], pl.INT32],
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
    decode_swa(
        payload, scales, wqkv, kv_norm_weight, attn_sink, wo_a, wo_a_scale, wo_b, wo_b_scale, rope_cos,
        rope_sin, qkv_rope_table, qkv_positions, window_slots, window_indices, window_cache, output,
        num_tokens,
    )


@pl.jit.host
def l3_decode_swa(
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
    window_indices: pl.Tensor[[T_DYN, 128], pl.INT32],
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
    rope_cos.bind_dynamic(0, T_DYN)
    window_cache.bind_dynamic(0, ORI_BLOCKS_DYN)
    # MX_B_NN weight-scale views.
    l2_decode_swa(
        previous, residual, prev_post_mix, prev_residual_mix, pre_mix, hc_attn_fn, hc_attn_scale,
        hc_attn_base, attn_norm_weight, wqkv, kv_norm_weight, attn_sink, wo_a, wo_a_scale, wo_b,
        wo_b_scale, rope_cos, rope_sin, qkv_rope_table, qkv_positions, window_slots, window_indices,
        window_cache, output, next_residual, next_post_mix, next_residual_mix, next_pre_mix, num_tokens,
        device=0,
    )


if __name__ == "__main__":
    from functools import partial
    from golden import ratio_allclose

    from config import DECODE_SEQ
    from models.deepseek_v4_1_flash.utils import DECODE_FIXTURE_PREFIX

    import argparse

    from pypto.ir import DistributedConfig
    from golden import run

    parser = argparse.ArgumentParser(description="DeepSeek V4.1 SWA decode composition")
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a5"], default="a5")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument(
        "--start-pos", "--startpos", dest="startpos",
        type=lambda value: [int(part) for part in value.split(",")],
        default=[DECODE_FIXTURE_PREFIX] * DECODE_BATCH,
        help="comma-separated prefix lengths per request",
    )
    parser.add_argument(
        "--query-lens", type=lambda value: [int(part) for part in value.split(",")],
        help="comma-separated query lengths per request (default: config.DECODE_SEQ each)",
    )
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--case", choices=("mixed", "shuffle", "prefix"), default="mixed")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--save-data", action="store_true")
    parser.add_argument("--golden-data", help="Replay a bundle saved with --save-data after the lazy HC ABI change")
    parser.add_argument("--runtime-dir")
    parser.add_argument("--enable-chip-swimlane", type=int, nargs="?", const=1, default=0, choices=range(5))
    args = parser.parse_args()
    args.requests = len(args.startpos)
    if args.query_lens is None:
        args.query_lens = [DECODE_SEQ] * args.requests
    if len(args.query_lens) != args.requests:
        parser.error("--query-lens must contain one length per --start-pos value")
    if any(length <= 0 for length in args.query_lens):
        parser.error("--query-lens must contain positive lengths")
    ends = [pos + length for pos, length in zip(args.startpos, args.query_lens)]
    if min(args.startpos) < 0 or max(ends) > M.max_position_embeddings:
        parser.error("query blocks must fit the model position range")
    args.tokens = sum(args.query_lens)
    args.start_pos = args.startpos
    args.dp = 1
    args.active_tokens = args.tokens
    args.bench = False
    devices = [args.device]
    fixture_names = decode_qkv_fixture_names(l3_decode_swa.param_names)
    specs = None
    if not args.golden_data:
        original = build_swa_specs(args, decode_attention_fixture_inputs(fixture_names))
        specs = build_decode_attention_hc_specs(original, fixture_names, args.seed)

    def golden(tensors):
        golden_decode_attention_hc(tensors, partial(golden_swa, input_scale_alg=1), swa_outputs=True)

    specs, replay_path, replay_dir, golden_fn = prepare_decode_qkv_specs(
        specs, args, l3_decode_swa.param_names, golden,
    )
    result = run(
        a5_default_runtime="host_build_graph",
        fn=l3_decode_swa,
        specs=specs,
        golden_fn=golden_fn,
        compare_fn={
            "output": ratio_allclose(atol=1e-2, rtol=1.0 / 128, max_error_ratio=0.007),
            "next_pre_mix": ratio_allclose(atol=2.5e-5, rtol=5e-3),
            "next_post_mix": ratio_allclose(atol=2.5e-5, rtol=5e-3),
            "next_residual_mix": ratio_allclose(atol=2.5e-5, rtol=5e-3),
            "next_residual": ratio_allclose(atol=5e-4, rtol=8e-3, max_error_ratio=1e-3),
            "window_cache": decode_window_cache_compare(args.tokens),
        },
        config={
            "backend_type": args.backend_type, "execution_mode": args.execution_mode,
            "enable_chip_swimlane": args.enable_chip_swimlane,
            "distributed_config": DistributedConfig(device_ids=devices, num_sub_workers=0),
        },
        compile_only=args.compile_only,
        save_data=args.save_data,
        golden_data=replay_path,
        runtime_dir=args.runtime_dir,
    )
    if replay_dir is not None:
        replay_dir.cleanup()
    if not result.passed:
        raise SystemExit(result.error or 1)
