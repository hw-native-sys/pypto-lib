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
"""Sliding-window prefill and shared tensor-parallel attention exchanges."""

import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "models.deepseek_v4_1_flash_lowlat"

import argparse
import inspect

import pypto.language as pl
import pypto.language.distributed as pld
import torch
from pypto.ir import DistributedConfig
from pypto.ir.param_info import block_nz_shape

from golden import TensorSpec, ratio_allclose, run

from .config import FLASH, LOCAL_H, LOCAL_O_WIDTH, TP_SIZE, D
from .prefill_cp_allgather import (
    _acquire_after,
    _reduce_scatter_after,
    golden_tp_reduce_scatter,
    golden_ulysses_o_all2all,
    golden_ulysses_q_all2all,
    prefill_cp_ready,
    prefill_gather_attn_sink,
    prefill_ulysses_o_all2all,
    prefill_ulysses_q_all2all,
    retire_prefill_signals,
)
from .prefill_indexer import prefill_rows_cp
from .prefill_attention import (
    prefill_mla,
    prefill_q_norm,
    prefill_qa_kv_proj,
    prefill_tp_o_proj,
    prefill_tp_qb_proj,
    prefill_window_kv_lowlat,
)
from .prefill_utils import (
    PREFILL_MAX_TOKENS,
    compare_prefill_rows,
    make_prefill_plan,
    pack_fp4_cache,
    pack_prefill_cache,
    paged_slots,
    prefill_head_tail_rows,
    prefill_index_metadata,
    prefill_ring_heap,
    prefill_store_tail,
    prefill_window_pages,
    unpack_prefill_cache,
    window_metadata,
)
from .qkv_proj_rope import golden_rope_interleave
from .quant import (
    _ocp_e8m0_codes_from_amax,
    _quantize_mxfp8_activation,
    decode_e8m0,
    pack_bf16_nz,
    pack_fp8_nz,
    pack_mx_b_scale,
    quantize_mxfp8_upward_e8m0,
    unpack_fp8_nz,
    unpack_mx_b_scale,
)
from .rmsnorm import golden_rms_norm
from .rope_tables import precompute_rope_tables
from .validation import exact_fp8_bytes

# Model dimensions.
P = TP_SIZE
H_LOCAL = LOCAL_H * FLASH.head_dim
Q_WIDTH = FLASH.num_attention_heads * FLASH.head_dim
Q_LORA = FLASH.q_lora_rank
HISTORY = FLASH.sliding_window - 1
INDEX_TOPK = FLASH.index_topk
POOL = FLASH.candidate_topk_blocks

# Shared rank-major capacity for standalone and composed entry points.
_shape_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
_shape_parser.add_argument("--tokens", type=int, default=64)
_shape_parser.add_argument("--capacity", type=int)
_shape_parser.add_argument("--start-pos", type=int, default=0)
_shape = _shape_parser.parse_known_args()[0]
TOKENS = _shape.tokens if _shape.capacity is None else _shape.capacity
START = _shape.start_pos
if not 1 <= TOKENS <= PREFILL_MAX_TOKENS:
    _shape_parser.error("Expected a positive chunk within the model's capacity")
if not 0 <= START < FLASH.max_position_embeddings:
    _shape_parser.error("Start position outside the model's position range")
R = prefill_rows_cp(TOKENS, P)
C = P * R
S = (R + 15) // 16 * 16
A = (R + 255) // 256 * 256
LIMIT = min(START + TOKENS, FLASH.max_position_embeddings)
PAGES = (LIMIT + 127) // 128
W_PAGES = prefill_window_pages([TOKENS], [START])
WORK_ROWS = HISTORY + TOKENS + LIMIT

# Tiling.
LATENT_TILE = 16


@pl.jit.inline(auto_scope=False)
def project_window(
    mhc_payload: pl.Tensor,
    mhc_scales: pl.Tensor,
    wq_a: pl.Tensor,
    wq_a_scale: pl.Tensor,
    wq_norm: pl.Tensor,
    wkv: pl.Tensor,
    wkv_scale: pl.Tensor,
    wkv_norm: pl.Tensor,
    cos: pl.Tensor,
    sin: pl.Tensor,
    history_slots: pl.Tensor,
    kv_work: pl.Tensor,
    q_positions: pl.Tensor,
    window_slots: pl.Tensor,
    kv_restore_indices: pl.Tensor,
    window_cache: pl.Tensor,
    kv_window: pld.DistributedTensor,
    kv_arrived: pld.DistributedTensor,
    rows: pl.Scalar[pl.INDEX],
    local_tokens: pl.Scalar[pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
    rank: pl.Scalar[pl.INT32],
    attn_epoch: pl.Scalar[pl.INT32],
    after: pl.Scalar[pl.TASK_ID],
):
    """Share the local QA/KV projection between the two normalizations."""
    padded = (rows + 255) // 256 * 256
    projected = pl.create_tensor([padded, 1792], dtype=pl.BF16)
    prefill_qa_kv_proj(mhc_payload, mhc_scales, wq_a, wq_a_scale, wkv, wkv_scale, projected, local_tokens, 32)
    window_done = prefill_window_kv_lowlat(
        projected,
        local_tokens,
        rows,
        wkv_norm,
        cos,
        sin,
        window_slots,
        num_tokens,
        history_slots,
        window_cache,
        kv_work,
        kv_window,
        kv_arrived,
        kv_restore_indices,
        0,
        rank,
        attn_epoch,
        q_positions,
        after,
    )
    _latent, payload, scales = prefill_q_norm(projected, wq_norm, 0, local_tokens, False)
    return payload, scales, window_done


@pl.jit.inline(auto_scope=False)
def gather_q_latent(
    payload: pl.Tensor,
    scales: pl.Tensor,
    window: pld.DistributedTensor,
    scale_window: pld.DistributedTensor,
    arrived: pld.DistributedTensor,
    pitch: pl.Scalar[pl.INDEX],
    local_tokens: pl.Scalar[pl.INT32],
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    after: pl.Scalar[pl.TASK_ID],
):
    """Exchange entire M16 boxes of MX_A_ZZ bytes under one ready/consumed handshake."""
    free = _acquire_after(arrived, epoch, P, after)
    boxes = pitch // LATENT_TILE
    # Each 640-byte MX_A_ZZ box spans 16 logical rows. Only UB tiles pad the 40-byte stride.
    local_scales = pl.reshape(scales, [pl.tensor.dim(payload, 0), 40])
    workers = pl.min(boxes * P, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="prefill_send_q_latent", deps=[free]) as sent:
        for task in pl.range(pl.tile.get_block_idx(), boxes * P, workers):
            row = task // P * LATENT_TILE
            peer = (rank + 1 + task % P) % P
            dest = rank * pitch + row
            if row < local_tokens:
                values = pl.load(payload, [row, 0], [LATENT_TILE, Q_LORA])
                raw = pl.reinterpret_view(pl.reinterpret_view(values, pl.INT8), pl.UINT8)
                codes = pl.load(local_scales, [row, 0], [LATENT_TILE, 64], valid_shape=[LATENT_TILE, 40])
                sf = pl.reinterpret_view(codes, pl.UINT8)
                pld.tile.remote_store(raw, window, peer, [dest, 0])
                pld.tile.remote_store(pl.set_validshape(sf, LATENT_TILE, 40), scale_window, peer, [dest, 0])
            else:
                zeros = pl.tile.full([LATENT_TILE, Q_LORA], dtype=pl.UINT8, value=0)
                empty = pl.tile.full([LATENT_TILE, 64], dtype=pl.UINT8, value=0)
                pld.tile.remote_store(zeros, window, peer, [dest, 0])
                pld.tile.remote_store(
                    pl.set_validshape(empty, LATENT_TILE, 40), scale_window, peer, [dest, 0]
                )
        pl.system.fence()
    ready = prefill_cp_ready(arrived, 0, rank, sent, P, 2 * epoch - 1)
    gathered = pl.create_tensor([P * pitch, Q_LORA], dtype=pl.FP8E4M3FN)
    gathered_scales = pl.create_tensor([P * pitch, 40], dtype=pl.FP8E8M0)
    with pl.spmd(workers, name_hint="prefill_receive_q_latent", deps=[ready]) as copied:
        for start in pl.range(pl.tile.get_block_idx() * LATENT_TILE, P * pitch, workers * LATENT_TILE):
            data = pl.load(window, [start, 0], [LATENT_TILE, Q_LORA])
            data_fp8 = pl.reinterpret_view(pl.reinterpret_view(data, pl.INT8), pl.FP8E4M3FN)
            pairs = pl.load(scale_window, [start, 0], [LATENT_TILE, 64], valid_shape=[LATENT_TILE, 40])
            pl.store(data_fp8, [start, 0], gathered)
            pl.store(pl.reinterpret_view(pairs, pl.FP8E8M0), [start, 0], gathered_scales)
    done = prefill_cp_ready(arrived, 0, rank, copied, P, 2 * epoch)
    return gathered, gathered_scales, done


@pl.jit.inline(auto_scope=False)
def _project_queries(
    qb_payload: pl.Tensor,
    qb_scales: pl.Tensor,
    wq_b: pl.Tensor,
    wq_b_scale: pl.Tensor,
    q_latent_window: pld.DistributedTensor,
    q_latent_scale_window: pld.DistributedTensor,
    q_latent_arrived: pld.DistributedTensor,
    q_window: pld.DistributedTensor,
    q_arrived: pld.DistributedTensor,
    q_full: pl.Tensor,
    local_tokens: pl.Scalar[pl.INT32],
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    after: pl.Scalar[pl.TASK_ID],
):
    rows = pl.tensor.dim(q_full, 0)
    pitch = (rows + 15) // 16 * 16
    shard = pl.create_tensor([P * pitch, H_LOCAL], dtype=pl.BF16)
    latent_completion = pl.array.create(1, pl.TASK_ID)
    with pl.scope():
        x, scales, latent_done = gather_q_latent(
            qb_payload,
            qb_scales,
            q_latent_window,
            q_latent_scale_window,
            q_latent_arrived,
            pitch,
            local_tokens,
            rank,
            epoch,
            after,
        )
        latent_completion[0] = latent_done
        prefill_tp_qb_proj(x, scales, wq_b, wq_b_scale, shard, pl.cast(P * pitch, pl.INT32))
    return prefill_ulysses_q_all2all(shard, q_window, q_arrived, q_full, rank, epoch, latent_completion[0])


@pl.jit.inline(auto_scope=False)
def ulysses_attention(
    qb_payload: pl.Tensor,
    qb_scales: pl.Tensor,
    wq_b: pl.Tensor,
    wq_b_scale: pl.Tensor,
    attn_sink: pl.Tensor,
    wo_a: pl.Tensor,
    wo_a_scale: pl.Tensor,
    wo_b: pl.Tensor,
    wo_b_scale: pl.Tensor,
    cos: pl.Tensor,
    sin: pl.Tensor,
    kv_work: pl.Tensor,
    indices: pl.Tensor,
    positions: pl.Tensor,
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
    output: pl.Tensor,
    local_tokens: pl.Scalar[pl.INT32],
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    after: pl.Scalar[pl.TASK_ID],
):
    """Transpose sequence ownership to heads for Q-B and O-A/O-B, and back for MLA and the residual."""
    rows = pl.tensor.dim(output, 0)
    pitch = (rows + 15) // 16 * 16
    sink = pl.create_tensor([64], dtype=pl.FP32)
    # Chain the consumed waits, leaving restore_window and Q-B free to run concurrently.
    sink, sink_done = prefill_gather_attn_sink(attn_sink, sink_window, sink_arrived, sink, rank, epoch, after)
    partial = pl.create_tensor([C, D], dtype=pl.BF16)
    # Carry only the consumed TaskIds across the Q and O workspace scopes.
    completion = pl.array.create(2, pl.TASK_ID)
    with pl.scope():
        shard = pl.create_tensor([C, H_LOCAL], dtype=pl.FP8E4M3FN)
        pairs = pl.create_tensor([H_LOCAL // 64, P * pitch], dtype=pl.INT16)
        with pl.scope():
            mla_payload = pl.create_tensor([rows, Q_WIDTH], dtype=pl.FP8E4M3FN)
            mla_scales = pl.create_tensor([512, pitch], dtype=pl.INT16)
            with pl.scope():
                q_full = pl.create_tensor([rows, Q_WIDTH], dtype=pl.BF16)
                q_full, q_done = _project_queries(
                    qb_payload,
                    qb_scales,
                    wq_b,
                    wq_b_scale,
                    q_latent_window,
                    q_latent_scale_window,
                    q_latent_arrived,
                    q_window,
                    q_arrived,
                    q_full,
                    local_tokens,
                    rank,
                    epoch,
                    sink_done,
                )
                completion[0] = q_done
                prefill_mla(
                    q_full, indices, kv_work, sink, cos, sin, positions, mla_payload, mla_scales, local_tokens
                )
            shard, pairs, o_done = prefill_ulysses_o_all2all(
                mla_payload,
                mla_scales,
                o_window,
                o_scale_window,
                o_arrived,
                shard,
                pairs,
                rank,
                epoch,
                completion[0],
            )
            completion[1] = o_done
        prefill_tp_o_proj(shard, pairs, wo_a, wo_a_scale, wo_b, wo_b_scale, partial)
    reduced, done = _reduce_scatter_after(
        partial, reduce_window, reduce_arrived, output, rank, epoch, completion[1]
    )
    return reduced, done


@pl.jit.inline(auto_scope=False)
def prefill_swa(
    q_hidden: pl.Tensor,
    mhc_payload: pl.Tensor,
    mhc_scales: pl.Tensor,
    wq_a: pl.Tensor,
    wq_a_scale: pl.Tensor,
    wq_norm: pl.Tensor,
    wq_b: pl.Tensor,
    wq_b_scale: pl.Tensor,
    wkv: pl.Tensor,
    wkv_scale: pl.Tensor,
    wkv_norm: pl.Tensor,
    attn_sink: pl.Tensor,
    wo_a: pl.Tensor,
    wo_a_scale: pl.Tensor,
    wo_b: pl.Tensor,
    wo_b_scale: pl.Tensor,
    base_cos: pl.Tensor,
    base_sin: pl.Tensor,
    history_slots: pl.Tensor,
    kv_work: pl.Tensor,
    q_window_indices: pl.Tensor,
    q_positions: pl.Tensor,
    window_slots: pl.Tensor,
    kv_restore_indices: pl.Tensor,
    window_cache: pl.Tensor,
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
    output: pl.Tensor,
    local_tokens: pl.Scalar[pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
    rank: pl.Scalar[pl.INT32],
    attn_epoch: pl.Scalar[pl.INT32],
):
    """Attend only to the staged causal sliding window."""
    rows = pl.tensor.dim(output, 0)
    qb_payload, qb_scales, window_done = project_window(
        mhc_payload,
        mhc_scales,
        wq_a,
        wq_a_scale,
        wq_norm,
        wkv,
        wkv_scale,
        wkv_norm,
        base_cos,
        base_sin,
        history_slots,
        kv_work,
        q_positions,
        window_slots,
        kv_restore_indices,
        window_cache,
        kv_window,
        kv_arrived,
        rows,
        local_tokens,
        num_tokens,
        rank,
        attn_epoch,
        pl.system.task_invalid(),
    )
    ulysses_attention(
        qb_payload,
        qb_scales,
        wq_b,
        wq_b_scale,
        attn_sink,
        wo_a,
        wo_a_scale,
        wo_b,
        wo_b_scale,
        base_cos,
        base_sin,
        kv_work,
        q_window_indices,
        q_positions,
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
        output,
        local_tokens,
        rank,
        attn_epoch,
        window_done,
    )
    return output, attn_epoch


@pl.jit(auto_scope=False)
def l2_prefill_swa(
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
    base_cos: pl.Tensor[[LIMIT, 32], pl.FP32],
    base_sin: pl.Tensor[[LIMIT, 32], pl.FP32],
    history_slots: pl.Tensor[[HISTORY], pl.INT32],
    q_window_indices: pl.Tensor[[R, 128], pl.INT32],
    q_positions: pl.Tensor[[R], pl.INT32],
    window_slots: pl.Tensor[[TOKENS], pl.INT64],
    kv_restore_indices: pl.Tensor[[TOKENS], pl.INT32],
    num_tokens: pl.Tensor[[1], pl.INT32],
    local_tokens: pl.Tensor[[1], pl.INT32],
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
    window_cache: pl.InOut[pl.Tensor[[W_PAGES, 128, 1, 544], pl.UINT8]],
    output: pl.Out[pl.Tensor[[R, D], pl.BF16]],
    rank: pl.Scalar[pl.INT32],
):
    active = pl.read(num_tokens, [0])
    local = pl.read(local_tokens, [0])
    calendar = pl.cast(active, pl.INT64) * 65537 + local
    pl.system.set_outer_calendar_hash(calendar * P + rank)
    kv_work = pl.create_tensor([HISTORY + TOKENS, 512], dtype=pl.BF16)
    prefill_swa(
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
        base_cos,
        base_sin,
        history_slots,
        kv_work,
        q_window_indices,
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
        output,
        local,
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
    return window_cache, output


@pl.jit.host
def l3_prefill_swa(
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
    base_cos: pl.Array[P, pl.Tensor[[LIMIT, 32], pl.FP32]],
    base_sin: pl.Array[P, pl.Tensor[[LIMIT, 32], pl.FP32]],
    history_slots: pl.Array[P, pl.Tensor[[HISTORY], pl.INT32]],
    q_window_indices: pl.Array[P, pl.Tensor[[R, 128], pl.INT32]],
    q_positions: pl.Array[P, pl.Tensor[[R], pl.INT32]],
    window_slots: pl.Array[P, pl.Tensor[[TOKENS], pl.INT64]],
    kv_restore_indices: pl.Array[P, pl.Tensor[[TOKENS], pl.INT32]],
    num_tokens: pl.Array[P, pl.Tensor[[1], pl.INT32]],
    local_tokens: pl.Array[P, pl.Tensor[[1], pl.INT32]],
    window_cache: pl.InOut[pl.Array[P, pl.Tensor[[W_PAGES, 128, 1, 544], pl.UINT8]]],
    output: pl.Out[pl.Array[P, pl.Tensor[[R, D], pl.BF16]]],
):
    kv_window_buf = pld.alloc_window_buffer([C, 544], dtype=pl.UINT8)
    kv_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    q_latent_window_buf = pld.alloc_window_buffer([P * S, 1280], dtype=pl.UINT8)
    q_latent_scale_window_buf = pld.alloc_window_buffer([P * S, 40], dtype=pl.UINT8)
    q_latent_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    q_window_buf = pld.alloc_window_buffer([R, 32768], dtype=pl.BF16)
    q_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    sink_window_buf = pld.alloc_window_buffer([P, LOCAL_H], dtype=pl.FP32)
    sink_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    o_window_buf = pld.alloc_window_buffer([C, H_LOCAL], dtype=pl.INT8)
    o_scale_window_buf = pld.alloc_window_buffer([H_LOCAL // 64, P * S], dtype=pl.INT16)
    o_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    reduce_window_buf = pld.alloc_window_buffer([C, D], dtype=pl.BF16)
    reduce_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    for rank in pl.range(P):
        kv_window = pld.window(kv_window_buf, [C, 544], dtype=pl.UINT8)
        kv_arrived = pld.window(kv_arrived_buf, [P, 1], dtype=pl.INT32)
        q_latent_window = pld.window(q_latent_window_buf, [P * S, 1280], dtype=pl.UINT8)
        q_latent_scale_window = pld.window(q_latent_scale_window_buf, [P * S, 40], dtype=pl.UINT8)
        q_latent_arrived = pld.window(q_latent_arrived_buf, [P, 1], dtype=pl.INT32)
        q_window = pld.window(q_window_buf, [R, 32768], dtype=pl.BF16)
        q_arrived = pld.window(q_arrived_buf, [P, 1], dtype=pl.INT32)
        sink_window = pld.window(sink_window_buf, [P, LOCAL_H], dtype=pl.FP32)
        sink_arrived = pld.window(sink_arrived_buf, [P, 1], dtype=pl.INT32)
        o_window = pld.window(o_window_buf, [C, H_LOCAL], dtype=pl.INT8)
        o_scale_window = pld.window(o_scale_window_buf, [H_LOCAL // 64, P * S], dtype=pl.INT16)
        o_arrived = pld.window(o_arrived_buf, [P, 1], dtype=pl.INT32)
        reduce_window = pld.window(reduce_window_buf, [C, D], dtype=pl.BF16)
        reduce_arrived = pld.window(reduce_arrived_buf, [P, 1], dtype=pl.INT32)
        l2_prefill_swa(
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
            base_cos[rank],
            base_sin[rank],
            history_slots[rank],
            q_window_indices[rank],
            q_positions[rank],
            window_slots[rank],
            kv_restore_indices[rank],
            num_tokens[rank],
            local_tokens[rank],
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
            window_cache[rank],
            output[rank],
            rank,
            device=rank,
        )


def _scatter_rows(values, rows, fill=0):
    """Convert scheduled rows to compact head/tail shards with deterministic padding."""
    out = values.new_full((P, R, *values.shape[1:]), fill)
    for rank, ids in enumerate(rows):
        out[rank, : len(ids)] = values[ids.long()]
    return out


def _replicate(value):
    return value.unsqueeze(0).expand(P, *value.shape).contiguous()


def _fp4_keys(values):
    maxima = values.float().unflatten(-1, (-1, 32)).abs().amax(-1)
    exponent = torch.ceil(torch.log2((maxima / 6).clamp_min(2**-126)))
    data = pack_fp4_cache(values, torch.exp2(exponent))
    return data, (exponent + 127).byte()


def _fixture(args, ratio, mode, active):
    """Prepare one rolling prefix and the caller-owned resident buffers for reuse or reindex."""
    rng = torch.Generator().manual_seed(getattr(args, "seed", 71))
    rows = prefill_head_tail_rows([active], P)
    restore = torch.full((TOKENS,), -1, dtype=torch.int32)
    for rank, ids in enumerate(rows):
        restore[ids.long()] = rank * R + torch.arange(len(ids), dtype=torch.int32)
    positions = torch.arange(START, START + active, dtype=torch.int32)
    requests = torch.zeros_like(positions)
    table = torch.arange(W_PAGES, dtype=torch.int32)[None]
    slots, visible, _ = window_metadata(positions, requests, table, rolling=True)
    main_table = torch.arange(PAGES, dtype=torch.int32)[None]
    main_rows = max(1, LIMIT // max(1, ratio))
    wi, hist, main = make_prefill_plan(
        visible,
        [active],
        [START],
        HISTORY,
        main_table,
        ratio,
        main_rows,
        PAGES * (128 // max(1, ratio)),
    )
    window = pack_prefill_cache(torch.randn(W_PAGES, 128, 1, 512, generator=rng))
    hidden = _scatter_rows(torch.randn(active, D, generator=rng).bfloat16(), rows)
    payload, codes = quantize_mxfp8_upward_e8m0(hidden)
    padded = torch.zeros((P, A, D), dtype=torch.uint8)
    padded[:, :R] = payload.view(torch.uint8)
    factors = torch.zeros((P, 80, A), dtype=torch.int16)
    factors[:, :, :R] = codes.contiguous().view(torch.int16).transpose(1, 2)
    cos, sin = precompute_rope_tables(LIMIT, bool(ratio))
    prefix = "compressed" if ratio else "base"
    values = dict(
        q_hidden=hidden,
        mhc_payload=padded.view(torch.float8_e4m3fn),
        mhc_scales=factors,
        q_positions=_scatter_rows(positions, rows, -1),
        q_window_indices=_scatter_rows(wi, rows, -1),
        window_cache=_replicate(window),
        history_slots=_replicate(hist),
        kv_restore_indices=_replicate(restore),
        window_slots=_replicate(
            torch.nn.functional.pad(prefill_store_tail(slots, [active]), (0, TOKENS - active), value=-1)
        ),
        num_tokens=torch.full((P, 1), active, dtype=torch.int32),
        local_tokens=torch.tensor([[len(ids)] for ids in rows], dtype=torch.int32),
        attn_sink=torch.randn(64, generator=rng).reshape(P, LOCAL_H),
    )
    values[prefix + "_cos"] = _replicate(cos)
    values[prefix + "_sin"] = _replicate(sin)
    if not ratio:
        return values

    page = 128 // ratio
    cmp_slots = paged_slots(positions, requests, main_table, page, ratio, True)
    ks, ke, klen = prefill_index_metadata([active], [START], ratio, active)
    cache = pack_prefill_cache(torch.randn(PAGES, page, 1, 512, generator=rng), ratio)
    keys, scales = _fp4_keys(torch.randn(PAGES, page, 1, 128, generator=rng).bfloat16())
    values.update(
        global_positions=_replicate(torch.nn.functional.pad(positions, (0, TOKENS - active), value=-1)),
        compressed_slots=_replicate(torch.nn.functional.pad(cmp_slots, (0, TOKENS - active), value=-1)),
        main_slots=_replicate(main),
        index_block_table=_replicate(main_table),
        index_ks=_scatter_rows(ks, rows),
        index_ke=_scatter_rows(ke, rows),
        index_klen=_scatter_rows(klen, rows),
        state_block_table=torch.zeros(P, 1, 1, dtype=torch.int32),
        state_cache=_replicate(torch.randn(1, 8, 1024, generator=rng)),
        compressed_cache=_replicate(cache),
        index_cache=_replicate(keys),
        index_scales=_replicate(scales).view(torch.float8_e8m0fnu),
    )
    if mode != "full":
        offset = HISTORY + active
        resident = torch.zeros(WORK_ROWS, 512, dtype=torch.bfloat16)
        populated = main >= 0
        actual = main[populated].long()
        resident[offset : offset + main_rows][populated] = unpack_prefill_cache(
            cache.reshape(-1, 320)[actual]
        )
        values["kv_work"] = _replicate(resident)
        if mode == "reuse":
            columns = torch.arange(INDEX_TOPK, dtype=torch.int32)
            selected = (klen[:, None] - INDEX_TOPK).clamp_min(0) + columns
            merged = torch.cat((wi, torch.where(selected < klen[:, None], selected + offset, -1)), dim=1)
            values["merged_work"] = _scatter_rows(merged, rows, -1)
        else:
            gathered = torch.zeros(main_rows, 64, dtype=torch.uint8)
            sf = torch.zeros(main_rows, 4, dtype=torch.uint8)
            gathered[populated] = keys.reshape(-1, 64)[actual]
            sf[populated] = scales.reshape(-1, 4)[actual]
            blocks = (klen[:, None] + 7) // 8
            candidates = torch.arange(POOL, dtype=torch.int32)
            candidates = torch.where(candidates < blocks, candidates, -1)
            candidates[:, -1] = torch.where(blocks[:, 0] > POOL, blocks[:, 0] - 1, candidates[:, -1])
            values.update(
                c1a_keys=_replicate(gathered),
                c1a_key_scales_sparse=_replicate(sf),
                pool_block_ids=_scatter_rows(candidates, rows, -1),
            )
    return values


def _weight(name, shape, dtype, nz, seed):
    """Build deterministic per-layer decode weights with contiguous TP head and group ownership."""
    rng = torch.Generator().manual_seed(seed + sum((i + 1) * ord(c) for i, c in enumerate(name)))
    if nz:
        value = (torch.randn(shape, generator=rng) * (shape[0] ** -0.5)).bfloat16()
        return _replicate(pack_bf16_nz(value).reshape(block_nz_shape(shape, dtype)))
    if dtype == torch.bfloat16:
        return _replicate((1.0 + 0.05 * torch.randn(shape, generator=rng)).bfloat16())
    field = name.removesuffix("_scale")
    axis = {"wq_b": 1, "wo_a": 0, "wo_b": 0}.get(field)
    full = list(shape)
    if axis is not None:
        full[axis] *= P
    if dtype == torch.float8_e4m3fn:
        weight = torch.randint(-4, 5, full, generator=rng, dtype=torch.int8).to(dtype)
        pack = pack_fp8_nz
    else:
        weight = torch.randint(118, 122, full, generator=rng, dtype=torch.uint8)
        pack = pack_mx_b_scale
    if axis is None:
        return _replicate(pack(weight)).view(dtype)
    return torch.stack([pack(part).view(torch.uint8) for part in weight.chunk(P, dim=axis)]).view(dtype)


def build_attention_specs(args, entry, *, ratio, mode):
    """Bind the L3 tensor-array ABI, keeping compile-only weights lazy."""
    from functools import cache, partial

    count = getattr(args, "num_tokens", None)
    active = TOKENS if count is None else count
    if not 0 <= active <= TOKENS or START + active > FLASH.max_position_embeddings:
        raise ValueError("Active tokens must fit the compiled capacity and model position range")

    @cache
    def inputs():
        return _fixture(args, ratio, mode, active)

    types = {
        pl.BF16: torch.bfloat16,
        pl.INT16: torch.int16,
        pl.INT32: torch.int32,
        pl.INT64: torch.int64,
        pl.FP32: torch.float32,
        pl.UINT8: torch.uint8,
        pl.FP8E4M3FN: torch.float8_e4m3fn,
        pl.FP8E8M0: torch.float8_e8m0fnu,
    }
    specs = []
    for name, param in inspect.signature(entry._func).parameters.items():
        ann = param.annotation.dtype
        dtype = types[ann.dtype]
        shape = list(ann.shape)
        nz = ann.layout == pl.NZ
        physical = block_nz_shape(shape, dtype) if nz else shape
        if name in ("output", "topk_indices") or (name == "pool_block_ids" and mode == "full"):
            init = None
        elif name.startswith(("wq_", "wkv", "wo_", "compressor_", "index_w", "index_norm")):
            init = partial(_weight, name, shape, dtype, nz, getattr(args, "seed", 71))
        else:
            init = lambda field=name: inputs()[field]
        # Host orchestration reads both token counts before dispatch.
        resident = None if name in ("num_tokens", "local_tokens") else "stacked"
        specs.append(TensorSpec(name, [P, *physical], dtype, init_value=init, resident=resident))
    return specs


def build_swa_specs(args, entry=l3_prefill_swa):
    return build_attention_specs(args, entry, ratio=0, mode="swa")


def attention_peak_bytes(local, current, keys=0):
    """Bound the simultaneous query, MLA, workspace and TP projection allocations in bytes."""
    pitch = (local + 15) // 16 * 16
    qkv = ((local + 255) // 256 * 256) * (1792 * 2 + 1280 + 40)
    queries = P * pitch * (1320 + H_LOCAL * 2) + local * Q_WIDTH * 2
    if pitch != local:
        queries += P * local * H_LOCAL * 2
    output = local * Q_WIDTH * 2 + 2 * pitch * 1024 + P * local * (D * 2 + LOCAL_O_WIDTH * 4)
    cache = (current + HISTORY + keys) * 1024 + current * 544 + local * (544 + 640 * 4)
    return qkv + queries + output + cache


def prefill_swa_ring_heap(specs, args):
    return prefill_ring_heap(attention_peak_bytes(R, C))


def compare_attention_output(actual, expected, *, inputs, **kwargs):
    counts = inputs["local_tokens"][:, 0].tolist()
    compare = ratio_allclose(atol=1e-2, rtol=1.0 / 128)
    return compare_prefill_rows(actual, expected, counts, compare, inputs=inputs, **kwargs)


def run_attention(entry, build, golden, heap, *, mode):
    parser = argparse.ArgumentParser(description=entry._func.__name__, parents=[_shape_parser])
    parser.add_argument("-p", "--platform", choices=["a5"], default="a5")
    parser.add_argument("--tp", type=int, choices=[2, 4, 8], default=P)
    parser.add_argument("-d", "--device", default=",".join(map(str, range(P))))
    parser.add_argument("--num-tokens", type=int, default=TOKENS)
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--check-cpu", action="store_true")
    args = parser.parse_args()
    devices = [int(n) for n in args.device.split(",")]
    if len(devices) != P or len(set(devices)) != P or min(devices) < 0:
        parser.error("Specify one distinct nonnegative device ID per TP rank")
    try:
        specs = build(args, entry) if mode == "swa" else build(args, entry, mode=mode)
    except ValueError as error:
        parser.error(str(error))
    if args.check_cpu:
        check_cpu(specs, golden)
        if not args.compile_only:
            return
    comparisons = {"output": compare_attention_output}
    if mode == "full":
        comparisons["index_scales"] = exact_fp8_bytes
    result = run(
        fn=entry,
        specs=specs,
        golden_fn=golden,
        compare_fn=comparisons,
        config=dict(
            backend_type=args.platform,
            execution_mode=False,
            ring_heap=heap(specs, args),
            distributed_config=DistributedConfig(device_ids=devices, num_sub_workers=0),
        ),
        compile_only=args.compile_only,
        a5_default_runtime="host_build_graph",
    )
    if not result.passed:
        raise SystemExit(result.error or 1)


def _mx_weight(tensors, name, rank):
    raw = unpack_fp8_nz(tensors[name][rank]).float()
    scales = decode_e8m0(unpack_mx_b_scale(tensors[name + "_scale"][rank]))
    return raw * scales.repeat_interleave(32, 0)


def _ocp(values):
    payload, factors = _quantize_mxfp8_activation(values, scale_alg=0)
    return (payload.float() * factors.unsqueeze(-1)).flatten(-2)


def rotate_tail(value, cos, sin, *, inverse=False):
    tail = golden_rope_interleave(value[..., -64:], cos, sin, inverse=inverse)
    return torch.cat((value[..., :-64], tail), dim=-1)


def _attend(q, kv, indices, sink):
    """Online PV with BF16 probabilities, a 32-head rescale decision and one final sink."""
    result = torch.empty_like(q, dtype=torch.float32)
    for first in range(0, len(q), 64):
        batch = slice(first, first + 64)
        query = q[batch].float()
        maximum = query.new_full(query.shape[:2], -1e30)
        scale = maximum
        norm = torch.zeros_like(scale)
        acc = torch.zeros_like(query)
        for ids in indices[batch].split(64, dim=1):
            valid = ids >= 0
            if not valid.any():
                continue
            keys = kv[ids.clamp_min(0).long()].float().masked_fill(~valid[..., None], 0)
            scores = torch.bmm(query, keys.transpose(1, 2)) * (512**-0.5)
            scores.masked_fill_(~valid[:, None, :], -1e30)
            maximum = torch.maximum(maximum, scores.amax(-1))
            change = (maximum - scale).unflatten(1, (2, 32)).amax(-1) > 6
            new_scale = torch.where(change.repeat_interleave(32, 1), maximum, scale)
            correction = torch.exp(scale - new_scale)
            prob = torch.exp(scores - new_scale[..., None]).masked_fill(~valid[:, None, :], 0)
            norm = norm * correction + prob.sum(-1)
            acc = acc * correction[..., None] + torch.bmm(prob.bfloat16().float(), keys)
            scale = new_scale
        last = torch.maximum(scale, sink)
        weight = torch.exp(scale - last)
        result[batch] = acc * (weight / (norm * weight + torch.exp(sink - last)))[..., None]
    return result


def _project_output(tensors, values, rows, *, dense):
    """Compare a single global O-B product with the rank-local BF16 reduction boundary."""
    groups = values.float().reshape(len(values), -1, 32)
    codes = _ocp_e8m0_codes_from_amax(groups.abs().amax(-1))
    quantized, _ = _quantize_mxfp8_activation(values.flatten(1), scale_alg=0)
    payload = quantized.flatten(1)
    if dense:
        x = payload.float() * decode_e8m0(codes).repeat_interleave(32, -1)
        wa = torch.cat([_mx_weight(tensors, "wo_a", r) for r in range(P)])
        latent = torch.einsum("mgk,gkn->mgn", x.reshape(len(x), 8, 4096), wa.reshape(8, 4096, 1024))
        wb = torch.cat([_mx_weight(tensors, "wo_b", r) for r in range(P)])
        projected = _ocp(latent.flatten(1).bfloat16()) @ wb
        return _scatter_rows(projected.bfloat16(), rows)
    data = _scatter_rows(payload.view(torch.uint8), rows)
    pairs = torch.zeros(P, 512, S, dtype=torch.int16)
    pairs[:, :, :R] = _scatter_rows(codes.contiguous().view(torch.int16), rows).transpose(1, 2)
    shard, sf = golden_ulysses_o_all2all(data, pairs)
    partials = []
    for rank in range(P):
        raw = sf[rank].reshape(H_LOCAL // 64, P, S)[:, :, :R]
        factors = decode_e8m0(raw.permute(1, 2, 0).contiguous().view(torch.uint8)).reshape(C, H_LOCAL // 32)
        local = shard[rank].view(torch.float8_e4m3fn).float() * factors.repeat_interleave(32, -1)
        w = _mx_weight(tensors, "wo_a", rank).split(4096)
        latent = torch.cat(
            [v @ b for v, b in zip(local.split(4096, dim=1), w, strict=True)], dim=1
        ).bfloat16()
        partials.append((_ocp(latent) @ _mx_weight(tensors, "wo_b", rank)).bfloat16())
    return golden_tp_reduce_scatter(torch.stack(partials))


def golden_attention(tensors, *, mode, dense=False, select=None):
    """Evaluate the window, optional compressed selection, 64 heads and sharded projections."""
    t = tensors
    active = int(t["num_tokens"][0, 0])
    rows = prefill_head_tail_rows([active], P)
    order = t["kv_restore_indices"][0, :active].long()

    def scheduled(name):
        return t[name].flatten(0, 1)[order]

    t["output"].zero_()
    if "topk_indices" in t:
        t["topk_indices"].fill_(-1)
    if mode == "full" and "pool_block_ids" in t:
        t["pool_block_ids"].fill_(-1)
    if not active:
        return
    positions = scheduled("q_positions").long()
    profile = "base" if mode == "swa" else "compressed"
    cos = t[profile + "_cos"][0, positions]
    sin = t[profile + "_sin"][0, positions]
    hidden = scheduled("q_hidden")
    if dense:
        data, sf = quantize_mxfp8_upward_e8m0(hidden)
        x = data.float() * decode_e8m0(sf).repeat_interleave(32, -1)
    else:
        data = t["mhc_payload"][:, :R].float().flatten(0, 1)[order]
        sf = t["mhc_scales"][:, :, :R].transpose(1, 2).contiguous().view(torch.uint8)
        x = data * decode_e8m0(sf.flatten(0, 1)[order]).repeat_interleave(32, -1)
    qa = golden_rms_norm((x @ _mx_weight(t, "wq_a", 0)).bfloat16(), t["wq_norm"][0])
    kv = golden_rms_norm((x @ _mx_weight(t, "wkv", 0)).bfloat16(), t["wkv_norm"][0])
    records = pack_prefill_cache(rotate_tail(kv, cos, sin))
    history = t["history_slots"][0].long()
    cache = t["window_cache"][0].reshape(-1, 544)
    old = unpack_prefill_cache(cache[history.clamp_min(0)])
    old[history < 0] = 0
    work = torch.cat((old, unpack_prefill_cache(records)))
    slots = t["window_slots"][0, :active].long()
    live = slots >= 0
    cache[slots[live]] = records[live]
    t["window_cache"][1:].copy_(t["window_cache"][0:1])
    if mode == "reuse":
        indices = scheduled("merged_work")
    else:
        indices = scheduled("q_window_indices")
    if mode in ("full", "reindex"):
        topk, main = select(t, hidden, qa, positions, cos, sin, order, rows, mode)
        t["topk_indices"].copy_(_scatter_rows(topk, rows, -1))
        absolute = torch.where(topk >= 0, topk + len(work), -1)
        indices = torch.cat((indices, absolute), dim=1)
        if main is not None:
            work = torch.cat((work, main))
    if mode in ("reuse", "reindex"):
        t["kv_work"][:, : len(work)].copy_(work)
        work = t["kv_work"][0]
    if dense:
        q = _ocp(qa) @ torch.cat([_mx_weight(t, "wq_b", r) for r in range(P)], dim=1)
    else:
        latent = _ocp(_scatter_rows(qa, rows).flatten(0, 1))
        parts = [(latent @ _mx_weight(t, "wq_b", r)).bfloat16() for r in range(P)]
        q = golden_ulysses_q_all2all(torch.stack(parts)).flatten(0, 1)[order]
    query = rotate_tail(q.bfloat16().reshape(active, 64, 512), cos, sin)
    attended = _attend(query, work, indices, t["attn_sink"].flatten())
    rotated = rotate_tail(attended, cos, sin, inverse=True)
    t["output"].copy_(_project_output(t, rotated, rows, dense=dense))


def golden_swa(tensors, *, dense=False):
    golden_attention(tensors, mode="swa", dense=dense)


def check_cpu(specs, golden):
    """Compare the distributed fixture against a single unsharded projection path."""
    tensors = {spec.name: spec.create_tensor() for spec in specs}
    mutable = (
        "output",
        "window_cache",
        "compressed_cache",
        "index_cache",
        "index_scales",
        "state_cache",
        "topk_indices",
        "pool_block_ids",
        "kv_work",
    )
    other = {k: v.clone() if k in mutable else v for k, v in tensors.items()}
    golden(tensors)
    if "kv_work" in tensors:
        offset = HISTORY + int(tensors["num_tokens"][0, 0])
        torch.testing.assert_close(
            tensors["kv_work"][:, offset:], other["kv_work"][:, offset:], rtol=0, atol=0
        )
    for key in ("window_cache", "compressed_cache", "index_cache", "index_scales", "state_cache"):
        if key in tensors:
            raw = tensors[key].view(torch.uint8)
            torch.testing.assert_close(raw, raw[:1].expand_as(raw), rtol=0, atol=0)
    for rank, count in enumerate(tensors["local_tokens"].flatten().tolist()):
        if tensors["output"][rank, count:].count_nonzero():
            raise ValueError("Nonzero projection in a padded row")
        if "topk_indices" in tensors:
            topk = tensors["topk_indices"][rank]
            lengths = tensors["index_klen"][rank]
            valid = topk >= 0
            if not torch.equal(valid.sum(1), lengths.clamp_max(INDEX_TOPK).long()):
                raise ValueError("Incorrect compressed key count")
            if (topk[~valid] != -1).any() or (topk >= lengths[:, None]).any():
                raise ValueError("Invalid compressed key or padding")
            if (valid[:, 1:] & (~valid[:, :-1] | (topk[:, 1:] <= topk[:, :-1]))).any():
                raise ValueError("Unordered compressed keys")
    golden(other, dense=True)
    for key in mutable[1:]:
        if key in tensors:
            torch.testing.assert_close(
                tensors[key].view(torch.uint8), other[key].view(torch.uint8), rtol=0, atol=0
            )
    output = tensors["output"].float()
    reference = other["output"].float()
    err = (output - reference).norm() / reference.norm().clamp_min(1e-12)
    if not torch.isfinite(err) or err > 0.008:
        raise ValueError(f"TP{P} projection relative L2 error {float(err):.6g}")
    if tensors["num_tokens"][0, 0] and not reference.any():
        raise ValueError("Expected a nonzero attention result")
    print(f"[CPU] PASS TP{P} vs dense TP1, relative L2 {float(err):.6g}")


if __name__ == "__main__":
    run_attention(l3_prefill_swa, build_swa_specs, golden_swa, prefill_swa_ring_heap, mode="swa")
