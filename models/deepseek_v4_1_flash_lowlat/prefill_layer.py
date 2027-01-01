# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: devices=2
# ci: no-sim
"""Validate one sequence-parallel C1A reuse attention and its grouped TP MoE."""

if __name__ == "__main__":
    import sys

    if not __package__:
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        __package__ = "models.deepseek_v4_1_flash_lowlat"

    # Match the standalone MoE smoke shape before config and the externs bind their expert counts.
    if not any(arg.partition("=")[0] in ("--tokens", "--num-routed-experts") for arg in sys.argv[1:]):
        sys.argv.extend(("--num-routed-experts", "12"))

import argparse

import pypto.language as pl
import pypto.language.distributed as pld
import torch
from pypto.ir import DistributedConfig
from golden import TensorSpec, run
from types import FunctionType
from . import prefill_moe as moe
from .config import (
    D,
    FLASH,
    LOCAL_H,
    LOCAL_O_WIDTH,
    MOE_INTER_LOCAL,
    N_EXPERTS,
    ROUTED_NZ,
    ROUTED_W13_PANELS,
    ROUTED_W2_PANEL_BYTES,
    ROUTED_W2_PANELS,
    W2_K,
)
from .prefill_swa import (
    A,
    C,
    HISTORY,
    H_LOCAL,
    LIMIT,
    P,
    R,
    S,
    TOKENS,
    WORK_ROWS,
    W_PAGES,
    build_attention_specs,
    golden_attention,
)
from .prefill_utils import FLASH_KERNELS_DIR, INCLUDES, materialize_kernel_source, prefill_ring_heap
from .prefill_cp_allgather import retire_prefill_signals
from .prefill_c1a_reuse import l3_prefill_c1a_reuse, prefill_c1a_reuse

HC_MULT = FLASH.hc_mult
MIX_HC = FLASH.mix_hc
HC_DIM = FLASH.hc_dim
GROUPS = D // 32
MR = max(S, 64 // P)
MC = MR * P


def _bind_moe():
    """Bind the shared MoE bodies to the caller's capacity and the variable-cluster HC entry."""
    source = materialize_kernel_source(
        '#define MEGA_MHC_GATE\n#include "mhc.cpp"\n',
        FLASH_KERNELS_DIR / "mhc.cpp",
        FLASH_KERNELS_DIR / "mega_gate.cpp",
    )
    gate = pl.jit.extern(
        core_type="mixed", aic_source=source, aiv_source=source, dual_aiv_dispatch=True, include_dirs=INCLUDES
    )(moe._mhc_gate._func)
    tile = max(row for row in range(16, min(1024, MR) + 1, 16) if MR % row == 0)
    # Use a private namespace so standalone MoE and other importers keep their original specialization.
    namespace = dict(
        vars(moe),
        _mhc_gate=gate,
        T_LOCAL=MR,
        C=MC,
        HC_TILE=tile,
        HC_SCRATCH=max((tile + 63) // 64 * 64 * 8 * (MIX_HC + 2), tile * 8 * moe.BINS),
        SHARED_M_TILE=64 if MC % 64 == 0 else 32,
        ROUTE_SHARDS=min(64, (MC + 31) // 32),
        MAX_TILES=(MC * moe.TOPK + 63) // 64 + N_EXPERTS,
    )
    for name in ("_shared_expert", "_gather", "prefill_moe_compute", "prefill_moe"):
        fn = namespace[name]._func
        specialized = FunctionType(fn.__code__, namespace, name, fn.__defaults__, fn.__closure__)
        specialized.__annotations__ = fn.__annotations__
        namespace[name] = pl.jit.inline(auto_scope=False)(specialized)
    return namespace["prefill_moe"]


prefill_moe = _bind_moe()


@pl.jit.inline(auto_scope=False)
def pad_attention(output: pl.Tensor, padded: pl.Tensor):
    """Copy the attention shard into the aligned MoE row extent."""
    with pl.spmd(pl.min(MR, pl.system.available_aiv_count()), name_hint="align_moe_rows"):
        for row in pl.range(pl.tile.get_block_idx(), MR, pl.tile.get_block_num()):
            if row < R:
                padded[row : row + 1, :] = output[row : row + 1, :]
            else:
                padded[row : row + 1, :] = pl.full([1, D], dtype=pl.BF16, value=0.0)
    return padded


@pl.jit(auto_scope=False)
def l2_prefill_layer(
    q_hidden: pl.Tensor[[R, D], pl.BF16],
    mhc_payload: pl.Tensor[[A, D], pl.FP8E4M3FN],
    mhc_scales: pl.Tensor[[80, A], pl.INT16],
    wq_a: pl.Tensor[[D, 1280], pl.FP8E4M3FN],
    wq_a_scale: pl.Tensor[[160, 1280], pl.FP8E8M0],
    wq_norm: pl.Tensor[[1280], pl.BF16],
    wq_b: pl.Tensor[[1280, H_LOCAL], pl.FP8E4M3FN],
    wq_b_scale: pl.Tensor[[40, H_LOCAL], pl.FP8E8M0],
    wkv: pl.Tensor[[D, 512], pl.FP8E4M3FN],
    wkv_scale: pl.Tensor[[160, 512], pl.FP8E8M0],
    wkv_norm: pl.Tensor[[512], pl.BF16],
    attn_sink: pl.Tensor[[LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[H_LOCAL, 1024], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[H_LOCAL // 32, 1024], pl.FP8E8M0],
    wo_b: pl.Tensor[[LOCAL_O_WIDTH, D], pl.FP8E4M3FN],
    wo_b_scale: pl.Tensor[[LOCAL_O_WIDTH // 32, D], pl.FP8E8M0],
    compressed_cos: pl.Tensor[[LIMIT, 32], pl.FP32],
    compressed_sin: pl.Tensor[[LIMIT, 32], pl.FP32],
    history_slots: pl.Tensor[[HISTORY], pl.INT32],
    merged_work: pl.Tensor[[R, 640], pl.INT32],
    q_positions: pl.Tensor[[R], pl.INT32],
    window_slots: pl.Tensor[[TOKENS], pl.INT64],
    kv_restore_indices: pl.Tensor[[TOKENS], pl.INT32],
    num_tokens: pl.Tensor[[1], pl.INT32],
    local_tokens: pl.Tensor[[1], pl.INT32],
    residual: pl.Tensor[[MR, HC_MULT, D], pl.BF16],
    prev_post_mix: pl.Tensor[[MR, HC_MULT, 1], pl.FP32],
    prev_residual_mix: pl.Tensor[[MR, HC_MULT, HC_MULT], pl.FP32],
    pre_mix: pl.Tensor[[MR, HC_MULT, 1], pl.FP32],
    hc_ffn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[3], pl.FP32],
    hc_ffn_base: pl.Tensor[[MIX_HC], pl.FP32],
    norm_weight: pl.Tensor[[D], pl.BF16],
    gate_weight: pl.Tensor[[N_EXPERTS, D], pl.BF16],
    correction_bias: pl.Tensor[[N_EXPERTS], pl.FP32],
    routed_w13: pl.Tensor[[N_EXPERTS, ROUTED_W13_PANELS, 2, D // 2, 64], pl.UINT8],
    routed_w13_scale: pl.Tensor[[N_EXPERTS, GROUPS * (2 * W2_K)], pl.FP8E8M0],
    routed_w2: pl.Tensor[[N_EXPERTS, ROUTED_W2_PANELS, W2_K, ROUTED_W2_PANEL_BYTES], pl.UINT8],
    routed_w2_scale: pl.Tensor[[N_EXPERTS, W2_K // 32 * D], pl.FP8E8M0],
    shared_w1: pl.Tensor[[D, MOE_INTER_LOCAL], pl.FP8E4M3FN],
    shared_w1_scale: pl.Tensor[[GROUPS, MOE_INTER_LOCAL], pl.FP8E8M0],
    shared_w2: pl.Tensor[[W2_K, D], pl.FP8E4M3FN],
    shared_w2_scale: pl.Tensor[[W2_K // 32, D], pl.FP8E8M0],
    shared_w3: pl.Tensor[[D, MOE_INTER_LOCAL], pl.FP8E4M3FN],
    shared_w3_scale: pl.Tensor[[GROUPS, MOE_INTER_LOCAL], pl.FP8E8M0],
    kv_window: pld.DistributedTensor,
    kv_arrived: pld.DistributedTensor,
    q_latent_window: pld.DistributedTensor,
    q_latent_scale_window: pld.DistributedTensor,
    q_latent_arrived: pld.DistributedTensor,
    q_window: pld.DistributedTensor,
    q_arrived: pld.DistributedTensor,
    sink_window: pld.DistributedTensor,
    sink_arrived: pld.DistributedTensor,
    o_window: pld.DistributedTensor,
    o_scale_window: pld.DistributedTensor,
    o_arrived: pld.DistributedTensor,
    reduce_window: pld.DistributedTensor,
    reduce_arrived: pld.DistributedTensor,
    moe_x: pld.DistributedTensor,
    moe_sx: pld.DistributedTensor,
    moe_ids: pld.DistributedTensor,
    moe_weights: pld.DistributedTensor,
    moe_arrived: pld.DistributedTensor,
    moe_scatter: pld.DistributedTensor,
    moe_scatter_arrived: pld.DistributedTensor,
    window_cache: pl.InOut[pl.Tensor[[W_PAGES, 128, 1, 544], pl.UINT8]],
    kv_work: pl.InOut[pl.Tensor[[WORK_ROWS, 512], pl.BF16]],
    attn_output: pl.Out[pl.Tensor[[R, D], pl.BF16]],
    output: pl.Out[pl.Tensor[[MR, D], pl.BF16]],
    next_residual: pl.Out[pl.Tensor[[MR, HC_MULT, D], pl.BF16]],
    next_post_mix: pl.Out[pl.Tensor[[MR, HC_MULT, 1], pl.FP32]],
    next_residual_mix: pl.Out[pl.Tensor[[MR, HC_MULT, HC_MULT], pl.FP32]],
    next_pre_mix: pl.Out[pl.Tensor[[MR, HC_MULT, 1], pl.FP32]],
    rank: pl.Scalar[pl.INT32],
):
    active = pl.read(num_tokens, [0])
    local = pl.read(local_tokens, [0])
    pl.system.set_outer_calendar_hash((pl.cast(active, pl.INT64) * 65537 + local) * P + rank)
    with pl.scope():
        prefill_c1a_reuse(
            q_hidden,
            mhc_payload,
            mhc_scales,
            wq_a,
            wq_a_scale,
            wq_norm,
            wq_b,
            wq_b_scale,
            wkv,
            wkv_scale,
            wkv_norm,
            attn_sink,
            wo_a,
            wo_a_scale,
            wo_b,
            wo_b_scale,
            compressed_cos,
            compressed_sin,
            history_slots,
            kv_work,
            merged_work,
            q_positions,
            window_slots,
            kv_restore_indices,
            window_cache,
            kv_window,
            kv_arrived,
            q_latent_window,
            q_latent_scale_window,
            q_latent_arrived,
            q_window,
            q_arrived,
            sink_window,
            sink_arrived,
            o_window,
            o_scale_window,
            o_arrived,
            reduce_window,
            reduce_arrived,
            attn_output,
            local,
            active,
            rank,
            1,
        )
    if MR == R:
        previous = attn_output
    else:
        buffer = pl.create_tensor([MR, D], dtype=pl.BF16)
        previous = pad_attention(attn_output, buffer)
    with pl.scope():
        prefill_moe(
            previous,
            residual,
            pre_mix,
            prev_post_mix,
            prev_residual_mix,
            hc_ffn_fn,
            hc_ffn_scale,
            hc_ffn_base,
            norm_weight,
            next_residual,
            next_pre_mix,
            next_post_mix,
            next_residual_mix,
            gate_weight,
            correction_bias,
            routed_w13,
            routed_w13_scale,
            routed_w2,
            routed_w2_scale,
            shared_w1,
            shared_w1_scale,
            shared_w2,
            shared_w2_scale,
            shared_w3,
            shared_w3_scale,
            output,
            moe_x,
            moe_sx,
            moe_ids,
            moe_weights,
            moe_arrived,
            moe_scatter,
            moe_scatter_arrived,
            active,
            rank,
            1,
        )
    retire_prefill_signals(output, kv_arrived, 0, rank, P, True)
    retire_prefill_signals(output, q_latent_arrived, 0, rank, P, True)
    retire_prefill_signals(output, q_arrived, 0, rank, P, True)
    retire_prefill_signals(output, sink_arrived, 0, rank, P, True)
    retire_prefill_signals(output, o_arrived, 0, rank, P, True)
    retire_prefill_signals(output, reduce_arrived, 0, rank, P, True)
    retire_prefill_signals(output, moe_arrived, 0, rank, P, True)
    retire_prefill_signals(output, moe_scatter_arrived, 0, rank, P, True)


@pl.jit.host
def l3_prefill_layer(
    q_hidden: pl.Array[P, pl.Tensor[[R, D], pl.BF16]],
    mhc_payload: pl.Array[P, pl.Tensor[[A, D], pl.FP8E4M3FN]],
    mhc_scales: pl.Array[P, pl.Tensor[[80, A], pl.INT16]],
    wq_a: pl.Array[P, pl.Tensor[[D, 1280], pl.FP8E4M3FN]],
    wq_a_scale: pl.Array[P, pl.Tensor[[160, 1280], pl.FP8E8M0]],
    wq_norm: pl.Array[P, pl.Tensor[[1280], pl.BF16]],
    wq_b: pl.Array[P, pl.Tensor[[1280, H_LOCAL], pl.FP8E4M3FN]],
    wq_b_scale: pl.Array[P, pl.Tensor[[40, H_LOCAL], pl.FP8E8M0]],
    wkv: pl.Array[P, pl.Tensor[[D, 512], pl.FP8E4M3FN]],
    wkv_scale: pl.Array[P, pl.Tensor[[160, 512], pl.FP8E8M0]],
    wkv_norm: pl.Array[P, pl.Tensor[[512], pl.BF16]],
    attn_sink: pl.Array[P, pl.Tensor[[LOCAL_H], pl.FP32]],
    wo_a: pl.Array[P, pl.Tensor[[H_LOCAL, 1024], pl.FP8E4M3FN]],
    wo_a_scale: pl.Array[P, pl.Tensor[[H_LOCAL // 32, 1024], pl.FP8E8M0]],
    wo_b: pl.Array[P, pl.Tensor[[LOCAL_O_WIDTH, D], pl.FP8E4M3FN]],
    wo_b_scale: pl.Array[P, pl.Tensor[[LOCAL_O_WIDTH // 32, D], pl.FP8E8M0]],
    compressed_cos: pl.Array[P, pl.Tensor[[LIMIT, 32], pl.FP32]],
    compressed_sin: pl.Array[P, pl.Tensor[[LIMIT, 32], pl.FP32]],
    history_slots: pl.Array[P, pl.Tensor[[HISTORY], pl.INT32]],
    merged_work: pl.Array[P, pl.Tensor[[R, 640], pl.INT32]],
    q_positions: pl.Array[P, pl.Tensor[[R], pl.INT32]],
    window_slots: pl.Array[P, pl.Tensor[[TOKENS], pl.INT64]],
    kv_restore_indices: pl.Array[P, pl.Tensor[[TOKENS], pl.INT32]],
    num_tokens: pl.Array[P, pl.Tensor[[1], pl.INT32]],
    local_tokens: pl.Array[P, pl.Tensor[[1], pl.INT32]],
    residual: pl.Array[P, pl.Tensor[[MR, HC_MULT, D], pl.BF16]],
    prev_post_mix: pl.Array[P, pl.Tensor[[MR, HC_MULT, 1], pl.FP32]],
    prev_residual_mix: pl.Array[P, pl.Tensor[[MR, HC_MULT, HC_MULT], pl.FP32]],
    pre_mix: pl.Array[P, pl.Tensor[[MR, HC_MULT, 1], pl.FP32]],
    hc_ffn_fn: pl.Array[P, pl.Tensor[[MIX_HC, HC_DIM], pl.FP32]],
    hc_ffn_scale: pl.Array[P, pl.Tensor[[3], pl.FP32]],
    hc_ffn_base: pl.Array[P, pl.Tensor[[MIX_HC], pl.FP32]],
    norm_weight: pl.Array[P, pl.Tensor[[D], pl.BF16]],
    gate_weight: pl.Array[P, pl.Tensor[[N_EXPERTS, D], pl.BF16]],
    correction_bias: pl.Array[P, pl.Tensor[[N_EXPERTS], pl.FP32]],
    routed_w13: pl.Array[P, pl.Tensor[[N_EXPERTS, ROUTED_W13_PANELS, 2, D // 2, 64], pl.UINT8]],
    routed_w13_scale: pl.Array[P, pl.Tensor[[N_EXPERTS, GROUPS * (2 * W2_K)], pl.FP8E8M0]],
    routed_w2: pl.Array[P, pl.Tensor[[N_EXPERTS, ROUTED_W2_PANELS, W2_K, ROUTED_W2_PANEL_BYTES], pl.UINT8]],
    routed_w2_scale: pl.Array[P, pl.Tensor[[N_EXPERTS, W2_K // 32 * D], pl.FP8E8M0]],
    shared_w1: pl.Array[P, pl.Tensor[[D, MOE_INTER_LOCAL], pl.FP8E4M3FN]],
    shared_w1_scale: pl.Array[P, pl.Tensor[[GROUPS, MOE_INTER_LOCAL], pl.FP8E8M0]],
    shared_w2: pl.Array[P, pl.Tensor[[W2_K, D], pl.FP8E4M3FN]],
    shared_w2_scale: pl.Array[P, pl.Tensor[[W2_K // 32, D], pl.FP8E8M0]],
    shared_w3: pl.Array[P, pl.Tensor[[D, MOE_INTER_LOCAL], pl.FP8E4M3FN]],
    shared_w3_scale: pl.Array[P, pl.Tensor[[GROUPS, MOE_INTER_LOCAL], pl.FP8E8M0]],
    window_cache: pl.InOut[pl.Array[P, pl.Tensor[[W_PAGES, 128, 1, 544], pl.UINT8]]],
    kv_work: pl.InOut[pl.Array[P, pl.Tensor[[WORK_ROWS, 512], pl.BF16]]],
    attn_output: pl.Out[pl.Array[P, pl.Tensor[[R, D], pl.BF16]]],
    output: pl.Out[pl.Array[P, pl.Tensor[[MR, D], pl.BF16]]],
    next_residual: pl.Out[pl.Array[P, pl.Tensor[[MR, HC_MULT, D], pl.BF16]]],
    next_post_mix: pl.Out[pl.Array[P, pl.Tensor[[MR, HC_MULT, 1], pl.FP32]]],
    next_residual_mix: pl.Out[pl.Array[P, pl.Tensor[[MR, HC_MULT, HC_MULT], pl.FP32]]],
    next_pre_mix: pl.Out[pl.Array[P, pl.Tensor[[MR, HC_MULT, 1], pl.FP32]]],
):
    kv_window_buf = pld.alloc_window_buffer([C, 544], dtype=pl.UINT8)
    kv_window = pld.window(kv_window_buf, [C, 544], dtype=pl.UINT8)
    kv_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    kv_arrived = pld.window(kv_arrived_buf, [P, 1], dtype=pl.INT32)
    q_latent_window_buf = pld.alloc_window_buffer([P * S, 1280], dtype=pl.UINT8)
    q_latent_window = pld.window(q_latent_window_buf, [P * S, 1280], dtype=pl.UINT8)
    q_latent_scale_window_buf = pld.alloc_window_buffer([P * S, 40], dtype=pl.UINT8)
    q_latent_scale_window = pld.window(q_latent_scale_window_buf, [P * S, 40], dtype=pl.UINT8)
    q_latent_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    q_latent_arrived = pld.window(q_latent_arrived_buf, [P, 1], dtype=pl.INT32)
    q_window_buf = pld.alloc_window_buffer([R, 32768], dtype=pl.BF16)
    q_window = pld.window(q_window_buf, [R, 32768], dtype=pl.BF16)
    q_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    q_arrived = pld.window(q_arrived_buf, [P, 1], dtype=pl.INT32)
    sink_window_buf = pld.alloc_window_buffer([P, LOCAL_H], dtype=pl.FP32)
    sink_window = pld.window(sink_window_buf, [P, LOCAL_H], dtype=pl.FP32)
    sink_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    sink_arrived = pld.window(sink_arrived_buf, [P, 1], dtype=pl.INT32)
    o_window_buf = pld.alloc_window_buffer([C, H_LOCAL], dtype=pl.INT8)
    o_window = pld.window(o_window_buf, [C, H_LOCAL], dtype=pl.INT8)
    o_scale_window_buf = pld.alloc_window_buffer([H_LOCAL // 64, P * S], dtype=pl.INT16)
    o_scale_window = pld.window(o_scale_window_buf, [H_LOCAL // 64, P * S], dtype=pl.INT16)
    o_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    o_arrived = pld.window(o_arrived_buf, [P, 1], dtype=pl.INT32)
    reduce_window_buf = pld.alloc_window_buffer([C, D], dtype=pl.BF16)
    reduce_window = pld.window(reduce_window_buf, [C, D], dtype=pl.BF16)
    reduce_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    reduce_arrived = pld.window(reduce_arrived_buf, [P, 1], dtype=pl.INT32)
    moe_x_buf = pld.alloc_window_buffer([MC, D], dtype=pl.UINT8)
    moe_x = pld.window(moe_x_buf, [MC, D], dtype=pl.UINT8)
    moe_sx_buf = pld.alloc_window_buffer([MC, D // 32], dtype=pl.UINT8)
    moe_sx = pld.window(moe_sx_buf, [MC, D // 32], dtype=pl.UINT8)
    moe_ids_buf = pld.alloc_window_buffer([MC, 6], dtype=pl.INT32)
    moe_ids = pld.window(moe_ids_buf, [MC, 6], dtype=pl.INT32)
    moe_weights_buf = pld.alloc_window_buffer([MC, 6], dtype=pl.FP32)
    moe_weights = pld.window(moe_weights_buf, [MC, 6], dtype=pl.FP32)
    moe_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    moe_arrived = pld.window(moe_arrived_buf, [P, 1], dtype=pl.INT32)
    moe_scatter_buf = pld.alloc_window_buffer([MC, D], dtype=pl.BF16)
    moe_scatter = pld.window(moe_scatter_buf, [MC, D], dtype=pl.BF16)
    moe_scatter_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    moe_scatter_arrived = pld.window(moe_scatter_arrived_buf, [P, 1], dtype=pl.INT32)
    with pld.spmd(P):
        rank = pld.rank_idx()
        l2_prefill_layer(
            q_hidden[rank],
            mhc_payload[rank],
            mhc_scales[rank],
            wq_a[rank],
            wq_a_scale[rank],
            wq_norm[rank],
            wq_b[rank],
            wq_b_scale[rank],
            wkv[rank],
            wkv_scale[rank],
            wkv_norm[rank],
            attn_sink[rank],
            wo_a[rank],
            wo_a_scale[rank],
            wo_b[rank],
            wo_b_scale[rank],
            compressed_cos[rank],
            compressed_sin[rank],
            history_slots[rank],
            merged_work[rank],
            q_positions[rank],
            window_slots[rank],
            kv_restore_indices[rank],
            num_tokens[rank],
            local_tokens[rank],
            residual[rank],
            prev_post_mix[rank],
            prev_residual_mix[rank],
            pre_mix[rank],
            hc_ffn_fn[rank],
            hc_ffn_scale[rank],
            hc_ffn_base[rank],
            norm_weight[rank],
            gate_weight[rank],
            correction_bias[rank],
            routed_w13[rank],
            routed_w13_scale[rank],
            routed_w2[rank],
            routed_w2_scale[rank],
            shared_w1[rank],
            shared_w1_scale[rank],
            shared_w2[rank],
            shared_w2_scale[rank],
            shared_w3[rank],
            shared_w3_scale[rank],
            kv_window,
            kv_arrived,
            q_latent_window,
            q_latent_scale_window,
            q_latent_arrived,
            q_window,
            q_arrived,
            sink_window,
            sink_arrived,
            o_window,
            o_scale_window,
            o_arrived,
            reduce_window,
            reduce_arrived,
            moe_x,
            moe_sx,
            moe_ids,
            moe_weights,
            moe_arrived,
            moe_scatter,
            moe_scatter_arrived,
            window_cache[rank],
            kv_work[rank],
            attn_output[rank],
            output[rank],
            next_residual[rank],
            next_post_mix[rank],
            next_residual_mix[rank],
            next_pre_mix[rank],
            rank,
        )


_REPLICATED_MOE_INPUTS = (
    "hc_ffn_fn",
    "hc_ffn_scale",
    "hc_ffn_base",
    "norm_weight",
    "gate_weight",
    "correction_bias",
)


def build_layer_specs(args=None, entry=l3_prefill_layer):
    """Combine the C1A reuse fixture with the native MoE rank shards."""
    args = args or argparse.Namespace()
    count = getattr(args, "num_tokens", None)
    active = TOKENS if count is None else count
    specs = build_attention_specs(args, l3_prefill_c1a_reuse, ratio=1, mode="reuse")
    attention = {s.name: s for s in specs}
    attention["attn_output"] = TensorSpec("attn_output", [P, R, D], torch.bfloat16, resident="stacked")
    for spec in moe.build_tensor_specs(active):
        name = spec.name
        if name in ("previous", "num_tokens"):
            continue
        if name in _REPLICATED_MOE_INPUTS:

            def replicated(spec=spec):
                return spec.create_tensor().unsqueeze(0).expand(P, *spec.shape).contiguous()

            spec = TensorSpec(name, [P, *spec.shape], spec.dtype, init_value=replicated)
        spec.resident = "stacked"
        attention[name] = spec
    return [attention[name] for name in entry.param_names]


def _layer_moe_tensors(tensors, attn_output):
    """Unpack replicated weights and align the attention rows to the MoE shard capacity."""
    data = dict(tensors)
    for key in _REPLICATED_MOE_INPUTS:
        data[key] = tensors[key][0]
    data["num_tokens"] = tensors["num_tokens"][0]
    data["previous"] = torch.nn.functional.pad(attn_output, (0, 0, 0, MR - R))
    return data


def golden_layer(tensors):
    """Validate the full HC transition and TP sum after the attention projection."""
    golden_attention(dict(tensors, output=tensors["attn_output"]), mode="reuse")
    moe.golden_prefill_moe(_layer_moe_tensors(tensors, tensors["attn_output"]))


class LayerMoeReference:
    """Reuse one HC and MoE reference computed from the device's attention output."""

    def __init__(self):
        self.source = None
        self.values = None

    def evaluate(self, inputs, actual_outputs):
        if self.source is not actual_outputs:
            data = _layer_moe_tensors(inputs, actual_outputs["attn_output"])
            names = ("output", "next_residual", "next_post_mix", "next_residual_mix", "next_pre_mix")
            values = {name: torch.zeros_like(actual_outputs[name]) for name in names}
            data.update(values)
            moe.golden_prefill_moe(data)
            self.source, self.values = actual_outputs, values
        return self.values

    def compare(self, name, check, *, end_to_end_bound=None):
        """Check stage accuracy and optionally bound the full layer's error on each rank."""

        def compare(actual, expected, *, inputs, actual_outputs, **kwargs):
            reference = self.evaluate(inputs, actual_outputs)[name]
            valid, message = check(actual, reference, inputs=inputs, actual_outputs=actual_outputs, **kwargs)
            if not valid or end_to_end_bound is None:
                return valid, message
            for rank in range(P):
                count = int(inputs["local_tokens"][rank, 0])
                if name == "output" and actual[rank, count:].count_nonzero():
                    return False, f"rank {rank} has nonzero inactive MoE output"
                value = actual[rank, :count].float()
                target = expected[rank, :count].float()
                difference = torch.linalg.vector_norm(value - target)
                relative = difference / torch.linalg.vector_norm(target).clamp_min(1e-12)
                if not torch.isfinite(relative) or relative > end_to_end_bound:
                    return (
                        False,
                        f"rank {rank} end-to-end relative L2 {float(relative):.6g} exceeds {end_to_end_bound}",
                    )
            return True, "stage and end-to-end precision checks passed"

        return compare


def main():
    from golden import ratio_allclose, ratio_reldiff

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-p", "--platform", choices=("a5",), default="a5")
    parser.add_argument("-d", "--device", default=",".join(map(str, range(P))))
    parser.add_argument("--tp", type=int, choices=(2, 4, 8), default=P)
    parser.add_argument("--routed-layout", choices=("native", "nz"), default="nz" if ROUTED_NZ else "native")
    parser.add_argument("--tokens", type=int, default=TOKENS)
    parser.add_argument("--num-tokens", type=int, default=TOKENS)
    parser.add_argument("--start-pos", type=int, default=0)
    parser.add_argument("--num-routed-experts", type=int, default=N_EXPERTS)
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--enable-chip-swimlane", type=int, choices=range(5), default=0)
    parser.add_argument("--runtime-dir")
    args = parser.parse_args()
    devices = [int(x) for x in args.device.split(",")]
    if len(set(devices)) != P or len(devices) != P or min(devices) < 0:
        parser.error("Expected one distinct nonnegative device per rank")
    torch.manual_seed(args.seed)
    moe_reference = LayerMoeReference()
    mix_check = ratio_allclose(atol=2.5e-5, rtol=5e-3)
    checks = dict(
        output=moe_reference.compare(
            "output", ratio_reldiff(diff_thd=3e-3, pct_thd=0.02), end_to_end_bound=0.15
        ),
        attn_output=ratio_reldiff(diff_thd=3e-3, pct_thd=0.02),
        next_residual=moe_reference.compare("next_residual", ratio_allclose(atol=5e-4, rtol=8e-3)),
        next_pre_mix=moe_reference.compare("next_pre_mix", mix_check),
        next_post_mix=moe_reference.compare("next_post_mix", mix_check),
        next_residual_mix=moe_reference.compare("next_residual_mix", mix_check),
    )
    config = dict(
        backend_type=args.platform,
        execution_mode=False,
        distributed_config=DistributedConfig(device_ids=devices, num_sub_workers=0),
        ring_heap=prefill_ring_heap(C * D * 32, minimum=2**31),
        enable_chip_swimlane=args.enable_chip_swimlane,
    )
    result = run(
        fn=l3_prefill_layer,
        specs=build_layer_specs(args),
        golden_fn=golden_layer,
        compare_fn=checks,
        config=config,
        compile_only=args.compile_only,
        runtime_dir=args.runtime_dir,
        a5_default_runtime="host_build_graph",
    )
    if not result.passed:
        raise SystemExit(result.error or 1)


if __name__ == "__main__":
    main()
