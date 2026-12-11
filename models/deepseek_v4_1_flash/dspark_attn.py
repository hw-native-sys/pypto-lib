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
import torch

from quant import decode_window_cache_compare, pack_quantized_cache, unpack_quantized_cache

from config import (
    BLOCK_SIZE, DECODE_BATCH, DSPARK_QUERY_WIDTH, DSPARK_SWA_INDEX_WIDTH, FLASH, MOE_TOKENS, ORI_BLOCKS_DYN, T_DYN,
    WINDOW_CACHE_BYTES,
)
from hc import (
    build_decode_attention_hc_specs, decode_attention_fixture_inputs, golden_decode_attention_hc, mega_mhc,
)
from qkv_proj_rope import (
    DECODE_ROPE_ROWS_DYN, NATIVE_WEIGHT_BYTES, decode_qkv_fixture_names, prepare_decode_qkv_specs, qkv_proj,
)
from flashmla import decode_mla
from o_proj import mx_o_projection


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
Q_LORA = FLASH.q_lora_rank
ROPE_DIM = FLASH.qk_rope_head_dim


@pl.jit.inline(auto_scope=False)
def dspark_attn(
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
    window_indices: pl.Tensor[[T_DYN, DSPARK_SWA_INDEX_WIDTH], pl.INT32],
    window_cache: pl.InOut[pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    output: pl.Out[pl.Tensor[[T_DYN, D], pl.BF16]],
    num_tokens: pl.Scalar[pl.INT32],
):
    """Run native QKV, sparse attention and O projection."""
    tokens = pl.tensor.dim(payload, 0)
    q = pl.create_tensor([tokens, LOCAL_H * HEAD_DIM], dtype=pl.BF16)
    qkv_proj(
        payload, scales, kv_norm_weight, wqkv, qkv_rope_table, qkv_positions,
        window_slots, window_cache, tokens, q, None, 0,
        query_width=LOCAL_H * HEAD_DIM,
    )
    attn_payload, attn_scales = decode_mla(
        q, window_indices, window_cache, window_indices, window_cache,
        attn_sink, rope_cos, rope_sin, num_tokens, 0,
    )

    mx_o_projection(
        attn_payload, attn_scales, wo_a, wo_a_scale, wo_b, wo_b_scale, output, num_tokens, prefill=False,
    )
    return output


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
) -> None:
    previous.bind_dynamic(0, T_DYN)
    qkv_rope_table.bind_dynamic(0, DECODE_ROPE_ROWS_DYN)
    window_cache.bind_dynamic(0, ORI_BLOCKS_DYN)
    mhc_rows = pl.tensor.dim(previous, 0)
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


def golden_dspark_attn(tensors):
    """Compose QKV, shared-history attention, output projection and HC references."""
    from hc import golden_hc_head_norm, golden_hc_mixes, golden_hc_post
    from o_proj import golden_o_proj
    from qkv_proj_rope import golden_qkv_proj_rope
    from quant import quantize_mxfp8_cache
    from flashmla import golden_gather_sparse_attention
    from quant import _publish_quantized_cache

    active = int(tensors["num_tokens"])
    pre, post, residual = golden_hc_mixes(
        tensors["x_hc"], tensors["hc_attn_fn"], tensors["hc_attn_scale"], tensors["hc_attn_base"],
    )
    tensors["attention_pre_mix"].copy_(pre)
    normalized = golden_hc_head_norm(tensors["x_hc"], tensors["incoming_pre_mix"], tensors["attn_norm_weight"])
    payload, factors = unpack_quantized_cache(tensors["window_cache"], False)
    inputs = dict(tensors, x=normalized, window_cache=payload, window_cache_scale=factors)
    for name in ("x", "rope_cos", "rope_sin", "window_slots", "window_indices"):
        inputs[name] = inputs[name][:active]
    projection = torch.zeros_like(tensors["x_hc"][:, 0], dtype=torch.bfloat16)
    packed_cache = tensors["window_cache"]
    if active:
        query, window_kv, _ = golden_qkv_proj_rope(
            inputs["x"], inputs["wq_a"], inputs["wq_a_scale"], inputs["q_norm_weight"],
            inputs["wq_b"], inputs["wq_b_scale"], inputs["wkv"], inputs["wkv_scale"], inputs["kv_norm_weight"],
            inputs["rope_cos"], inputs["rope_sin"], sequential_query=True, qa_scale_alg=1, input_scale_alg=1,
        )
        cache, scale = _publish_quantized_cache(
            inputs["window_cache"], inputs["window_cache_scale"],
            window_kv, inputs["window_slots"], quantize_mxfp8_cache,
        )
        packed_cache = pack_quantized_cache(cache, scale)
        indices = inputs["window_indices"]
        attention_output = golden_gather_sparse_attention(
            query, indices, packed_cache, indices, packed_cache, inputs["attn_sink"],
            compressed_keys=0, key_tile=64,
        )
        projected = golden_o_proj(
            attention_output, inputs["rope_cos"], inputs["rope_sin"], inputs["wo_a"], inputs["wo_b"], inputs["wo_b_scale"],
            wo_a_scale=inputs["wo_a_scale"], sequential_projection=True,
        )
        projection[:active].copy_(projected)
    tensors["attention_output"] = projection
    tensors["attention_hidden"].copy_(golden_hc_post(projection, tensors["x_hc"], post, residual))
    tensors["window_cache"].copy_(packed_cache)


def build_attention_specs(seed: int = 43, *, param_names=None):
    """Build shared-history queries, HC inputs and runtime specifications."""
    import torch
    from golden import ScalarSpec, TensorSpec
    from hc import make_hc_inputs
    import math
    from quant import pack_fp8_nz, pack_mx_b_scale
    from quant import quantize_mxfp8_upward_reference, quantize_o_projection_weight
    from quant import quantize_mxfp8_cache
    from rope_tables import precompute_rope_tables
    from utils import DECODE_FIXTURE_PREFIX, compact_window_table, paged_slots

    gen = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return torch.randn(*shape, generator=gen)

    def weight(k, n):
        payload, scales = quantize_mxfp8_upward_reference(rand(n, k) / math.sqrt(k))
        packed_scales = pack_mx_b_scale(scales.T.contiguous()).view(torch.float8_e8m0fnu)
        return payload.T.contiguous(), packed_scales

    qa, qas = weight(D, Q_LORA)
    qb, qbs = weight(Q_LORA, LOCAL_H * HEAD_DIM)
    kv, kvs = weight(D, HEAD_DIM)
    ob, obs = quantize_o_projection_weight(rand(D, LOCAL_O_WIDTH) / math.sqrt(LOCAL_O_WIDTH))
    qa = pack_fp8_nz(qa)
    qb = pack_fp8_nz(qb)
    kv = pack_fp8_nz(kv)
    prefix = DECODE_FIXTURE_PREFIX
    query_width = DSPARK_QUERY_WIDTH
    active = DECODE_BATCH * query_width
    table, pages = compact_window_table([prefix] * DECODE_BATCH, [query_width] * DECODE_BATCH)
    cache, cache_scale = quantize_mxfp8_cache(rand(pages, BLOCK_SIZE, 1, HEAD_DIM).to(torch.bfloat16))
    hc_inputs = make_hc_inputs(MOE_TOKENS, seed, "random")
    hc_inputs["x_hc"][active:] = 0
    values = dict(
        x_hc=hc_inputs["x_hc"], incoming_pre_mix=hc_inputs["pre_mix"],
        hc_attn_fn=hc_inputs["hc_attn_fn"], hc_attn_scale=hc_inputs["hc_attn_scale"],
        hc_attn_base=hc_inputs["hc_attn_base"], attn_norm_weight=hc_inputs["attn_norm_weight"],
        wq_a=qa, wq_a_scale=qas, q_norm_weight=(rand(Q_LORA) * 0.1 + 1).to(torch.bfloat16),
        wq_b=qb, wq_b_scale=qbs,
        wkv=kv, wkv_scale=kvs, kv_norm_weight=(rand(HEAD_DIM) * 0.1 + 1).to(torch.bfloat16),
        attn_sink=rand(LOCAL_H) * 2,
    )
    wo_a = (rand(LOCAL_O_GROUPS, O_LORA, O_GROUP_IN) / math.sqrt(O_GROUP_IN)).to(torch.bfloat16)
    values["wo_a"], values["wo_a_scale"] = quantize_o_projection_weight(wo_a)
    values.update(wo_b=ob, wo_b_scale=obs)
    end = prefix + query_width
    positions = torch.arange(prefix, end).repeat(DECODE_BATCH)
    requests = torch.arange(DECODE_BATCH).repeat_interleave(query_width)
    cos, sin = precompute_rope_tables(end, compressed_attention=False)
    values["rope_cos"] = cos[positions]
    values["rope_sin"] = sin[positions]
    values["window_slots"] = paged_slots(positions, requests, table)
    visible_start = max(0, prefix - FLASH.sliding_window)
    visible = torch.arange(visible_start, end).expand(DECODE_BATCH, -1)
    owners = torch.arange(DECODE_BATCH).unsqueeze(1).expand_as(visible)
    shared_slots = paged_slots(visible.flatten(), owners.flatten(), table)
    shared_indices = shared_slots.reshape_as(visible).to(torch.int32)
    indices = torch.full((active, DSPARK_SWA_INDEX_WIDTH), -1, dtype=torch.int32)
    indices[:, :visible.shape[1]] = shared_indices.repeat_interleave(query_width, dim=0)
    values["window_indices"] = indices
    for name in ("rope_cos", "rope_sin", "window_slots", "window_indices"):
        current = values[name]
        fill = -1 if name in ("window_slots", "window_indices") else 0
        padded = torch.full((MOE_TOKENS, *current.shape[1:]), fill, dtype=current.dtype)
        padded[:active] = current
        values[name] = padded
    values["window_cache"] = pack_quantized_cache(cache, cache_scale)
    specs = [TensorSpec(name, list(value.shape), value.dtype, init_value=value) for name, value in values.items()]
    specs.append(TensorSpec("attention_pre_mix", [MOE_TOKENS, HC_MULT], torch.float32))
    specs.append(TensorSpec("attention_hidden", [MOE_TOKENS, HC_MULT, D], torch.float32))
    specs.append(ScalarSpec("num_tokens", torch.int32, active, compile_runtime=True))
    by_name = {spec.name: spec for spec in specs}
    return [by_name[name] for name in param_names] if param_names is not None else specs


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(allow_abbrev=False, description="V4.1 DSpark non-causal SWA validation")
    parser.add_argument("--decode-batch", type=int, default=DECODE_BATCH)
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
