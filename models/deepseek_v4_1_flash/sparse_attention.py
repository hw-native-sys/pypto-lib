# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""Gather sparse attention over packed FP8/FP4 caches with an attention sink."""

import pypto.language as pl
import torch

from config import (
    FLASH as M, CACHE_ROWS_DYN, CMP_BLOCKS_DYN, ORI_BLOCKS_DYN, T_DYN, WINDOW_CACHE_BYTES, COMPRESSED_CACHE_BYTES,
)
from quant import (
    dequantize_mxfp4_cache, dequantize_mxfp8_cache, quantize_mxfp4_cache, quantize_mxfp8_cache,
    pack_quantized_cache, unpack_quantized_cache,
)

# Dynamic shape variables.
SWA_HEAD_ROWS_DYN = pl.DynVar("swa_head_rows")
SWA_CACHE_ROWS_DYN = pl.DynVar("swa_cache_rows")
SWA_DECODE_ROWS_DYN = pl.DynVar("swa_decode_rows")
SPARSE_WINDOW_INDEX_ROWS_DYN = pl.DynVar("sparse_window_index_rows")
SPARSE_COMPRESSED_INDEX_ROWS_DYN = pl.DynVar("sparse_compressed_index_rows")
SPARSE_PLAN_ROWS_DYN = pl.DynVar("sparse_plan_rows")
SPARSE_WINDOW_ROWS_DYN = pl.DynVar("sparse_window_rows")
SPARSE_COMPRESSED_ROWS_DYN = pl.DynVar("sparse_compressed_rows")
SPARSE_QUERY_ROWS_DYN = pl.DynVar("sparse_query_rows")
SPARSE_PARTIAL_ROWS_DYN = pl.DynVar("sparse_partial_rows")
SPARSE_STATS_ROWS_DYN = pl.DynVar("sparse_stats_rows")
SPARSE_READY_ROWS_DYN = pl.DynVar("sparse_ready_rows")

SPARSE_OUTPUT_ROWS_DYN = pl.DynVar("sparse_mx_output_rows")
SPARSE_PADDED_ROWS_DYN = pl.DynVar("sparse_mx_padded_rows")
SPARSE_TRIG_ROWS_DYN = pl.DynVar("sparse_mx_trig_rows")

# model config
HEAD_DIM = M.head_dim
LOCAL_H = M.num_attention_heads
WINDOW_KEYS = M.sliding_window
INDEX_TOPK = M.index_topk
SCALE = HEAD_DIM ** -0.5

# tiling
SPARSE_VF_WORKER_TILE = 32
SPARSE_VF_KEY_TILE = 128
SPARSE_VF_REG_TILE = 128
SPARSE_VF_FUSED_HEAD_TILE = min(64, LOCAL_H)
SPARSE_VF_FUSED_CUBE_HEAD_TILE = max(16, SPARSE_VF_FUSED_HEAD_TILE)
SPARSE_VF_FUSED_AIV_HEAD_TILE = SPARSE_VF_FUSED_CUBE_HEAD_TILE // 2

SPARSE_VF_SWA_VALUE_TILE = 256
SPARSE_VF_SWA_KV_LANE_ROWS = WINDOW_KEYS // 2
SPARSE_VF_SWA_KV_SLOT_BYTES = WINDOW_KEYS * HEAD_DIM * 2
SPARSE_VF_SWA_KV_SLOTS = 3
SPARSE_VF_SWA_KV_BUFFER_BYTES = SPARSE_VF_SWA_KV_SLOT_BYTES * SPARSE_VF_SWA_KV_SLOTS
SPARSE_VF_SWA_WEIGHT_SLOT_BYTES = SPARSE_VF_FUSED_CUBE_HEAD_TILE * WINDOW_KEYS * 2
SPARSE_VF_SWA_SCORE_SLOT_BYTES = SPARSE_VF_FUSED_AIV_HEAD_TILE * WINDOW_KEYS * 4
SPARSE_VF_SWA_SCORE_SLOTS = 2
SPARSE_VF_SWA_SCORE_BUFFER_BYTES = SPARSE_VF_SWA_SCORE_SLOT_BYTES * SPARSE_VF_SWA_SCORE_SLOTS
SPARSE_VF_SWA_RESULT_SLOT_BYTES = SPARSE_VF_FUSED_AIV_HEAD_TILE * SPARSE_VF_SWA_VALUE_TILE * 4
SPARSE_SWA_CUBE_READY = 14

# Compressed attention tiling.
SPARSE_PART_TILE = 128
SPARSE_RAW_ROW_TILE = 16
SPARSE_GATHER_ROW_TILE = 32
SPARSE_RAW_SLOTS = 3
SPARSE_RAW_BUFFER_ROW_TILE = SPARSE_GATHER_ROW_TILE * SPARSE_RAW_SLOTS
SPARSE_LANE_HEAD_TILE = LOCAL_H // 2
SPARSE_PV_COL_TILE = 256
SPARSE_MX_HEAD_TILE = SPARSE_LANE_HEAD_TILE
SPARSE_KV_SLOTS = 3
SPARSE_PLAN_QUERY_TILE = 8
SPARSE_PLAN_PACKET_TILE = 16
SPARSE_PLAN_HEADER = SPARSE_PLAN_PACKET_TILE

# Mixed-core ready/free semaphores, with the second AIV bank at +16.
SPARSE_FLAG_KV_FREE = 0
SPARSE_FLAG_KV_READY = 4
SPARSE_FLAG_P_FREE = 3
SPARSE_FLAG_P_READY = 7
SPARSE_FLAG_PV_FREE = 8
SPARSE_FLAG_PV_READY = 10
SPARSE_FLAG_SCORE_FREE = 12
SPARSE_FLAG_SCORE_READY = 13
SPARSE_FLAG_FINISH_READY = 14
SPARSE_FLAG_FINISH_ACK = 15
SPARSE_AIV_BANK = 16

# AIV DMA and vector-pipe events.
SPARSE_EV_SOFTMAX_IDS = 0
SPARSE_EV_SINK = 1
SPARSE_EV_RAW_BASE = 2
SPARSE_EV_NZ_LO = 5
SPARSE_EV_NZ_HI = 6
SPARSE_EV_P = 7

# Packed cache layout.
SPARSE_VF_WINDOW_GROUP = 32
SPARSE_VF_WINDOW_HALFWORDS = WINDOW_CACHE_BYTES // 2
SPARSE_VF_WINDOW_SCALE_OFFSET = HEAD_DIM // 2
SPARSE_VF_WINDOW_SCALE_TILE = SPARSE_VF_REG_TILE // SPARSE_VF_WINDOW_GROUP


@pl.jit.inline(auto_scope=False)
def _swa_qk(
    q: pl.Tile[[LOCAL_H, HEAD_DIM], pl.BF16, pl.Mem.Mat],
    kv: pl.Tile[[WINDOW_KEYS, HEAD_DIM], pl.BF16, pl.Mem.Mat],
):
    """Publish the score panel and retain its KV slot until PV completes."""
    key = pl.tile.transpose_view(kv)
    # Expose all four K offsets and keep each pair of L0 panels live.
    q_part_0 = pl.tile.extract(q, 0, 0, [LOCAL_H, 128], target_memory=pl.Mem.Left)
    k_part_0 = pl.tile.extract(key, 0, 0, [128, WINDOW_KEYS], target_memory=pl.Mem.Right)
    q_part_1 = pl.tile.extract(q, 0, 128, [LOCAL_H, 128], target_memory=pl.Mem.Left)
    k_part_1 = pl.tile.extract(key, 128, 0, [128, WINDOW_KEYS], target_memory=pl.Mem.Right)
    score = pl.tile.matmul(q_part_0, k_part_0)
    score = pl.tile.matmul_acc(score, q_part_1, k_part_1)
    q_part_2 = pl.tile.extract(q, 0, 256, [LOCAL_H, 128], target_memory=pl.Mem.Left)
    k_part_2 = pl.tile.extract(key, 256, 0, [128, WINDOW_KEYS], target_memory=pl.Mem.Right)
    q_part_3 = pl.tile.extract(q, 0, 384, [LOCAL_H, 128], target_memory=pl.Mem.Left)
    k_part_3 = pl.tile.extract(key, 384, 0, [128, WINDOW_KEYS], target_memory=pl.Mem.Right)
    score = pl.tile.matmul_acc(score, q_part_2, k_part_2)
    score = pl.tile.matmul_acc(score, q_part_3, k_part_3)
    pl.system.tpush_to_aiv(score, split=1, id=2)
    return score


@pl.jit.inline(auto_scope=False)
def _swa_pv(kv: pl.Tile[[WINDOW_KEYS, HEAD_DIM], pl.BF16, pl.Mem.Mat]):
    """Consume the weights once and publish both PV panels."""
    weights = pl.system.tpop_from_aiv(shape=[LOCAL_H, WINDOW_KEYS], dtype=pl.BF16, split=1, id=1)
    weights_left = pl.tile.move(weights, pl.Mem.Left)
    # The weight FIFO is no longer needed after the L1-to-L0A move.
    pl.system.tfree_to_aiv(weights, id=1)
    # Each 256-column PV panel has an independent ready/free credit.
    value = pl.tile.extract(kv, 0, 0, [WINDOW_KEYS, SPARSE_VF_SWA_VALUE_TILE], target_memory=pl.Mem.Right)
    weighted = pl.tile.matmul(weights_left, value)
    pl.system.tpush_to_aiv(weighted, split=1, id=3)
    value = pl.tile.extract(kv, 0, SPARSE_VF_SWA_VALUE_TILE, [WINDOW_KEYS, SPARSE_VF_SWA_VALUE_TILE], target_memory=pl.Mem.Right)
    weighted = pl.tile.matmul(weights_left, value)
    pl.system.tpush_to_aiv(weighted, split=1, id=4)
    return kv


@pl.jit.inline(auto_scope=False)
def _swa_query_group(
    query: pl.Tensor[[SWA_HEAD_ROWS_DYN, HEAD_DIM], pl.BF16],
    start: pl.Scalar[pl.INDEX],
    count: pl.constexpr,
):
    """Keep one query ahead until its predecessor's PV is issued."""
    q0 = pl.tile.load(query, [start * LOCAL_H, 0], [LOCAL_H, HEAD_DIM], target_memory=pl.Mem.Mat)
    kv_even = pl.system.tpop_from_aiv(shape=[WINDOW_KEYS, HEAD_DIM], dtype=pl.BF16, split=1, id=0)
    _score0 = _swa_qk(q0, kv_even)
    # The first unrolled step replaces this alias with the next FIFO slot.
    kv_odd = kv_even
    for offset in pl.unroll(1, count):
        q = pl.tile.load(query, [(start + offset) * LOCAL_H, 0], [LOCAL_H, HEAD_DIM], target_memory=pl.Mem.Mat)
        if offset % 2 == 1:
            kv_odd = pl.system.tpop_from_aiv(shape=[WINDOW_KEYS, HEAD_DIM], dtype=pl.BF16, split=1, id=0)
            _score_odd = _swa_qk(q, kv_odd)
            _pv_even = _swa_pv(kv_even)
            pl.system.tfree_to_aiv(kv_even, id=0)
        else:
            kv_even = pl.system.tpop_from_aiv(shape=[WINDOW_KEYS, HEAD_DIM], dtype=pl.BF16, split=1, id=0)
            _score_even = _swa_qk(q, kv_even)
            _pv_odd = _swa_pv(kv_odd)
            pl.system.tfree_to_aiv(kv_odd, id=0)
    if count % 2 == 1:
        _last_even = _swa_pv(kv_even)
        pl.system.tfree_to_aiv(kv_even, id=0)
    else:
        _last_odd = _swa_pv(kv_odd)
        pl.system.tfree_to_aiv(kv_odd, id=0)
    return query


@pl.jit.incore(level=pl.Level.AIC)
def _sparse_swa_cube(
    query: pl.Tensor[[SWA_HEAD_ROWS_DYN, HEAD_DIM], pl.BF16],
    output: pl.Out[pl.Tensor[[SWA_HEAD_ROWS_DYN, HEAD_DIM], pl.BF16]],
    num_tokens: pl.Scalar[pl.INT32],
    workers: pl.Scalar[pl.INT32],
):
    """Multiply QK and PV using one L1 copy of the window KV tile."""
    pl.func_attr({"split_aiv": True})
    kv_buffer = pl.system.reserve_buffer(name="sparse_swa_kv", size=SPARSE_VF_SWA_KV_BUFFER_BYTES)
    weight_buffer = pl.system.reserve_buffer(name="sparse_swa_weights", size=SPARSE_VF_SWA_WEIGHT_SLOT_BYTES)
    score_peer = pl.system.import_peer_buffer(name="sparse_swa_scores", peer_func="_sparse_swa_vector")
    value_peer = pl.system.import_peer_buffer(name="sparse_swa_values", peer_func="_sparse_swa_vector")
    value_peer_hi = pl.system.import_peer_buffer(name="sparse_swa_values_hi", peer_func="_sparse_swa_vector")
    pl.system.aic_initialize_pipe(v2c_consumer_buf=kv_buffer, dir_mask=2, slot_size=SPARSE_VF_SWA_KV_SLOT_BYTES, slot_num=SPARSE_VF_SWA_KV_SLOTS, id=0)
    pl.system.aic_initialize_pipe(v2c_consumer_buf=weight_buffer, dir_mask=2, slot_size=SPARSE_VF_SWA_WEIGHT_SLOT_BYTES, slot_num=1, id=1)
    pl.system.aic_initialize_pipe(score_peer, dir_mask=1, slot_size=SPARSE_VF_SWA_SCORE_SLOT_BYTES, slot_num=SPARSE_VF_SWA_SCORE_SLOTS, id=2)
    pl.system.aic_initialize_pipe(value_peer, dir_mask=1, slot_size=SPARSE_VF_SWA_RESULT_SLOT_BYTES, slot_num=1, id=3)
    pl.system.aic_initialize_pipe(value_peer_hi, dir_mask=1, slot_size=SPARSE_VF_SWA_RESULT_SLOT_BYTES, slot_num=1, id=4)
    # Cube owns L1 now; grant both Vector lanes their initial V2C FIFO slots.
    pl.system.set_intra_block(SPARSE_SWA_CUBE_READY, pipe=pl.PipeType.MTE1, core_type=pl.KernelType.AIC)
    pl.system.set_intra_block(SPARSE_SWA_CUBE_READY + 16, pipe=pl.PipeType.MTE1, core_type=pl.KernelType.AIC)
    worker = pl.tile.get_block_idx()
    first_token = worker * num_tokens // workers
    last_token = (worker + 1) * num_tokens // workers
    # Static groups keep QK one token ahead of PV without carrying a popped
    # tile across a dynamic loop boundary. Cover 12-token workers in one group.
    group_end = first_token + (last_token - first_token) // 12 * 12
    for token in pl.range(first_token, group_end, 12):
        _group = _swa_query_group(query, token, 12)
    triplet_end = group_end + (last_token - group_end) // 3 * 3
    for token in pl.range(group_end, triplet_end, 3):
        _triplet = _swa_query_group(query, token, 3)
    if last_token - triplet_end == 2:
        _pair = _swa_query_group(query, triplet_end, 2)
    elif last_token - triplet_end == 1:
        _single = _swa_query_group(query, triplet_end, 1)
    return output


@pl.jit.inline(auto_scope=False)
def _store_swa_pv_lo(
    norm: pl.Tile[[SPARSE_VF_FUSED_AIV_HEAD_TILE, 1], pl.FP32, pl.Mem.Vec],
    output: pl.Tensor,
    row_start: pl.Scalar[pl.INDEX],
):
    weighted = pl.system.tpop_from_aic(
        shape=[SPARSE_VF_FUSED_AIV_HEAD_TILE, SPARSE_VF_SWA_VALUE_TILE], dtype=pl.FP32, split=1, id=3
    )
    normalized = pl.row_expand_mul(weighted, norm)
    # Release the FP32 panel before converting and storing the private result.
    pl.system.tfree_to_aic(weighted, id=3)
    result = pl.cast(normalized, pl.BF16, mode="rint")
    pl.tile.store(result, [row_start, 0], output)


@pl.jit.inline(auto_scope=False)
def _store_swa_pv_hi(
    norm: pl.Tile[[SPARSE_VF_FUSED_AIV_HEAD_TILE, 1], pl.FP32, pl.Mem.Vec],
    output: pl.Tensor,
    row_start: pl.Scalar[pl.INDEX],
):
    weighted = pl.system.tpop_from_aic(
        shape=[SPARSE_VF_FUSED_AIV_HEAD_TILE, SPARSE_VF_SWA_VALUE_TILE], dtype=pl.FP32, split=1, id=4
    )
    normalized = pl.row_expand_mul(weighted, norm)
    pl.system.tfree_to_aic(weighted, id=4)
    result = pl.cast(normalized, pl.BF16, mode="rint")
    pl.tile.store(result, [row_start, SPARSE_VF_SWA_VALUE_TILE], output)


@pl.jit.inline(auto_scope=False)
def _store_swa_pv(
    norm: pl.Tile[[SPARSE_VF_FUSED_AIV_HEAD_TILE, 1], pl.FP32, pl.Mem.Vec],
    output: pl.Tensor,
    row_start: pl.Scalar[pl.INDEX],
):
    """Drain and store both PV panels for one query."""
    _store_swa_pv_lo(norm, output, row_start)
    _store_swa_pv_hi(norm, output, row_start)


@pl.jit.inline(auto_scope=False)
def _decode_swa_rows(
    raw: pl.Tile[[SWA_DECODE_ROWS_DYN, WINDOW_CACHE_BYTES], pl.UINT8, pl.Mem.Vec],
    kv_flat: pl.Tile[[SPARSE_VF_SWA_KV_LANE_ROWS * HEAD_DIM], pl.BF16, pl.Mem.Vec],
    dst_row: pl.Scalar[pl.INDEX],
    rows: pl.constexpr,
):
    """Decode packed FP8 rows and store BF16 in the lane's NZ tile."""
    raw_flat = pl.tile.reshape(raw, [rows * WINDOW_CACHE_BYTES])
    scale_words = pl.reinterpret_view(raw, pl.UINT16)
    scale_flat = pl.tile.reshape(scale_words, [rows * SPARSE_VF_WINDOW_HALFWORDS])
    with pl.reg_scope():
        full = pl.reg.full_mask(lanes=SPARSE_VF_REG_TILE)
        # Map the 7-bit E4M3FN magnitude to its exact BF16 bits.
        magnitude = pl.reg.index_gen(0, lanes=SPARSE_VF_REG_TILE, dtype=pl.UINT16)
        # Compare the mantissa of 1.0 + magnitude / 1024 in 128 lanes.
        order_bits = pl.reg.adds(magnitude, 0x3C00, full)
        order = pl.reg.interpret_cast(order_bits, dtype=pl.FP16)
        mantissa = pl.reg.shift_lefts(magnitude, 4, full)
        normal_bits = pl.reg.adds(mantissa, 0x3C00, full)
        subnormal_high = pl.reg.shift_lefts(magnitude, 5, full)
        subnormal_high = pl.reg.adds(subnormal_high, 0x3B80, full)
        subnormal_low = pl.reg.shift_lefts(magnitude, 6, full)
        subnormal_low = pl.reg.adds(subnormal_low, 0x3B00, full)
        low_mask = pl.reg.compares(order, 1.00390625, full, predicate="lt")
        subnormal_bits = pl.reg.select(low_mask, subnormal_low, subnormal_high)
        single = pl.reg.broadcast(0x3B00, lanes=SPARSE_VF_REG_TILE, dtype=pl.UINT16)
        single_mask = pl.reg.compares(order, 1.0009765625, full, predicate="eq")
        subnormal_bits = pl.reg.select(single_mask, single, subnormal_bits)
        zero_bits = pl.reg.broadcast(0, lanes=SPARSE_VF_REG_TILE, dtype=pl.UINT16)
        zero_mask = pl.reg.compares(order, 1.0, full, predicate="eq")
        subnormal_bits = pl.reg.select(zero_mask, zero_bits, subnormal_bits)
        subnormal_mask = pl.reg.compares(order, 1.0078125, full, predicate="lt")
        finite_bits = pl.reg.select(subnormal_mask, subnormal_bits, normal_bits)
        nan = pl.reg.broadcast(0x7FC0, lanes=SPARSE_VF_REG_TILE, dtype=pl.UINT16)
        nan_mask = pl.reg.compares(order, 1.1240234375, full, predicate="eq")
        magnitude_bits = pl.reg.select(nan_mask, nan, finite_bits)
        magnitude_mask = pl.reg.broadcast(127, lanes=SPARSE_VF_REG_TILE, dtype=pl.UINT16)
        sign_mask = pl.reg.broadcast(128, lanes=SPARSE_VF_REG_TILE, dtype=pl.UINT16)
        for row in pl.hardware_loop(rows):
            for chunk in pl.hardware_loop(HEAD_DIM // SPARSE_VF_REG_TILE):
                column = chunk * SPARSE_VF_REG_TILE
                raw_offset = row * WINDOW_CACHE_BYTES + column
                raw_codes = pl.reg.load(raw_flat, raw_offset, lanes=SPARSE_VF_REG_TILE)
                codes = pl.reg.convert(raw_codes, dtype=pl.UINT16)
                code_magnitude = pl.reg.bitwise_and(codes, magnitude_mask, full)
                code_sign = pl.reg.bitwise_and(codes, sign_mask, full)
                bf16_sign = pl.reg.shift_lefts(code_sign, 8, full)
                bf16_magnitude = pl.reg.gather_lanes(magnitude_bits, code_magnitude)
                bf16_bits = pl.reg.bitwise_or(bf16_magnitude, bf16_sign, full)
                values = pl.reg.interpret_cast(bf16_bits, dtype=pl.BF16)
                scale_offset = row * SPARSE_VF_WINDOW_HALFWORDS + SPARSE_VF_WINDOW_SCALE_OFFSET
                scale_offset = scale_offset + chunk * SPARSE_VF_WINDOW_SCALE_TILE
                scale_groups = pl.reg.load(scale_flat, scale_offset, lanes=SPARSE_VF_WINDOW_SCALE_TILE)
                scale_bits = pl.reg.group_broadcast(scale_groups, lanes=SPARSE_VF_REG_TILE)
                factors = pl.reg.interpret_cast(scale_bits, dtype=pl.BF16)
                decoded = pl.reg.mul(values, factors, full)
                # NZ interleaves rows within each 16-element column block.
                destination = (dst_row + row) * 16 + column * SPARSE_VF_SWA_KV_LANE_ROWS
                _write_kv = pl.reg.store(
                    kv_flat, destination, decoded, full, block_stride=SPARSE_VF_SWA_KV_LANE_ROWS
                )
    return kv_flat


@pl.jit.inline(auto_scope=False)
def _swa_softmax(
    all_ids: pl.Tile[[1, WINDOW_KEYS], pl.INT32, pl.Mem.Vec],
    sink_tile: pl.Tile[[1, SPARSE_VF_FUSED_AIV_HEAD_TILE], pl.FP32, pl.Mem.Vec],
):
    """Receive QK scores, publish BF16 weights and return sink normalization."""
    scores_in = pl.system.tpop_from_aic(shape=[SPARSE_VF_FUSED_AIV_HEAD_TILE, WINDOW_KEYS], dtype=pl.FP32, split=1, id=2)
    scores = pl.mul(scores_in, SCALE)
    # The scaled scores are private to AIV; Cube can recycle the score slot.
    pl.system.tfree_to_aic(scores_in, id=2)
    weight_storage: pl.Tile[
        [SPARSE_VF_FUSED_AIV_HEAD_TILE, WINDOW_KEYS], pl.BF16, pl.MemRef("swa_weights_nz"), pl.Mem.Vec
    ] = pl.tile.create([SPARSE_VF_FUSED_AIV_HEAD_TILE, WINDOW_KEYS], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    maximum = pl.tile.create([1, SPARSE_VF_FUSED_AIV_HEAD_TILE], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    denominator = pl.tile.create([1, SPARSE_VF_FUSED_AIV_HEAD_TILE], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    ids_flat = pl.tile.reshape(all_ids, [WINDOW_KEYS])
    scores_flat = pl.tile.reshape(scores, [SPARSE_VF_FUSED_AIV_HEAD_TILE * WINDOW_KEYS])
    weights_flat = pl.tile.reshape(weight_storage, [SPARSE_VF_FUSED_AIV_HEAD_TILE * WINDOW_KEYS])
    max_flat = pl.tile.reshape(maximum, [SPARSE_VF_FUSED_AIV_HEAD_TILE])
    denominator_flat = pl.tile.reshape(denominator, [SPARSE_VF_FUSED_AIV_HEAD_TILE])
    with pl.reg_scope():
        full64 = pl.reg.full_mask(lanes=64)
        ids_lo = pl.reg.load(ids_flat, 0, lanes=64)
        ids_hi = pl.reg.load(ids_flat, 64, lanes=64)
        valid_lo = pl.reg.compares(ids_lo, 0, full64, predicate="ge")
        valid_hi = pl.reg.compares(ids_hi, 0, full64, predicate="ge")
        invalid = pl.reg.broadcast(-1e30, lanes=64, dtype=pl.FP32)
        for row in pl.hardware_loop(SPARSE_VF_FUSED_AIV_HEAD_TILE):
            offset = row * WINDOW_KEYS
            score_lo = pl.reg.load(scores_flat, offset, lanes=64)
            score_hi = pl.reg.load(scores_flat, offset + 64, lanes=64)
            score_lo = pl.reg.select(valid_lo, score_lo, invalid)
            score_hi = pl.reg.select(valid_hi, score_hi, invalid)
            maxima = pl.reg.maximum(score_lo, score_hi, full64)
            max_row = pl.reg.reduce_max(maxima, full64)
            reference = pl.reg.broadcast(max_row, lanes=64, dtype=pl.FP32)
            weights_lo = pl.reg.expdif(score_lo, reference, valid_lo)
            weights_hi = pl.reg.expdif(score_hi, reference, valid_hi)
            weight_pairs = pl.reg.add(weights_lo, weights_hi, full64)
            summed = pl.reg.reduce_sum(weight_pairs, full64, reassoc=True)
            bf16_lo = pl.reg.convert(weights_lo, dtype=pl.BF16, rounding="R", saturate=False)
            bf16_hi = pl.reg.convert(weights_hi, dtype=pl.BF16, rounding="R", saturate=False)
            nz_offset = row * 16
            nz_hi = nz_offset + 64 * SPARSE_VF_FUSED_AIV_HEAD_TILE
            _write_lo = pl.reg.store(
                weights_flat, nz_offset, bf16_lo, full64, block_stride=SPARSE_VF_FUSED_AIV_HEAD_TILE
            )
            _write_hi = pl.reg.store(
                weights_flat, nz_hi, bf16_hi, full64, block_stride=SPARSE_VF_FUSED_AIV_HEAD_TILE
            )
            _write_max = pl.reg.store(max_flat, row, max_row)
            _write_sum = pl.reg.store(denominator_flat, row, summed)
    weights_nz: pl.Tile[
        [SPARSE_VF_FUSED_AIV_HEAD_TILE, WINDOW_KEYS],
        pl.BF16,
        pl.MemRef("swa_weights_nz"),
        pl.Mem.Vec,
        pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512),
    ] = pl.tile.create([SPARSE_VF_FUSED_AIV_HEAD_TILE, WINDOW_KEYS], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    pl.system.tpush_to_aic(weights_nz, split=1, id=1)

    # Keep the stable sink normalization entirely in registers.
    norm = pl.tile.create([1, SPARSE_VF_FUSED_AIV_HEAD_TILE], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    norm_flat = pl.tile.reshape(norm, [SPARSE_VF_FUSED_AIV_HEAD_TILE])
    sink_flat = pl.tile.reshape(sink_tile, [SPARSE_VF_FUSED_AIV_HEAD_TILE])
    with pl.reg_scope():
        heads = pl.reg.full_mask(lanes=SPARSE_VF_FUSED_AIV_HEAD_TILE)
        m = pl.reg.load(max_flat, 0, lanes=SPARSE_VF_FUSED_AIV_HEAD_TILE)
        den = pl.reg.load(denominator_flat, 0, lanes=SPARSE_VF_FUSED_AIV_HEAD_TILE)
        sink = pl.reg.load(sink_flat, 0, lanes=SPARSE_VF_FUSED_AIV_HEAD_TILE)
        final_max = pl.reg.maximum(m, sink, heads)
        correction = pl.reg.expdif(m, final_max, heads)
        sink_weight = pl.reg.expdif(sink, final_max, heads)
        total = pl.reg.add(pl.reg.mul(den, correction, heads), sink_weight, heads)
        ratio = pl.reg.div(correction, total, heads)
        _write_norm = pl.reg.store(norm_flat, 0, ratio)
    return norm


@pl.jit.incore(level=pl.Level.AIV)
def _sparse_swa_vector(
    indices: pl.Tensor[[T_DYN, WINDOW_KEYS], pl.INT32],
    window: pl.Tensor[[SWA_CACHE_ROWS_DYN, WINDOW_CACHE_BYTES], pl.UINT8],
    sink: pl.Tensor[[1, LOCAL_H], pl.FP32],
    output: pl.Out[pl.Tensor[[SWA_HEAD_ROWS_DYN, HEAD_DIM], pl.BF16]],
    num_tokens: pl.Scalar[pl.INT32],
    workers: pl.Scalar[pl.INT32],
):
    """Decode FP8 KV directly into the Cube pipe and apply sink normalization."""
    pl.func_attr({"split_aiv": True, "dual_aiv_dispatch": True})
    kv_peer = pl.system.import_peer_buffer(name="sparse_swa_kv", peer_func="_sparse_swa_cube")
    weight_peer = pl.system.import_peer_buffer(name="sparse_swa_weights", peer_func="_sparse_swa_cube")
    score_buffer = pl.system.reserve_buffer(name="sparse_swa_scores", size=SPARSE_VF_SWA_SCORE_BUFFER_BYTES)
    value_buffer = pl.system.reserve_buffer(name="sparse_swa_values", size=SPARSE_VF_SWA_RESULT_SLOT_BYTES)
    value_buffer_hi = pl.system.reserve_buffer(name="sparse_swa_values_hi", size=SPARSE_VF_SWA_RESULT_SLOT_BYTES)
    pl.system.aiv_initialize_pipe(v2c_consumer_buf=kv_peer, dir_mask=2, slot_size=SPARSE_VF_SWA_KV_SLOT_BYTES, slot_num=SPARSE_VF_SWA_KV_SLOTS, id=0)
    pl.system.aiv_initialize_pipe(v2c_consumer_buf=weight_peer, dir_mask=2, slot_size=SPARSE_VF_SWA_WEIGHT_SLOT_BYTES, slot_num=1, id=1)
    pl.system.aiv_initialize_pipe(score_buffer, dir_mask=1, slot_size=SPARSE_VF_SWA_SCORE_SLOT_BYTES, slot_num=SPARSE_VF_SWA_SCORE_SLOTS, id=2)
    pl.system.aiv_initialize_pipe(value_buffer, dir_mask=1, slot_size=SPARSE_VF_SWA_RESULT_SLOT_BYTES, slot_num=1, id=3)
    pl.system.aiv_initialize_pipe(value_buffer_hi, dir_mask=1, slot_size=SPARSE_VF_SWA_RESULT_SLOT_BYTES, slot_num=1, id=4)
    # Gate only PIPE_MTE3 so Vector GM gather and FP8 decode overlap while Cube finishes prior work.
    pl.system.wait_intra_block(SPARSE_SWA_CUBE_READY, pipe=pl.PipeType.MTE3, core_type=pl.KernelType.AIV)
    worker = pl.tile.get_block_idx()
    lane = pl.tile.get_subblock_idx()
    lane32 = pl.cast(lane, pl.INT32)
    head = lane * SPARSE_VF_FUSED_AIV_HEAD_TILE
    sink_tile = pl.tile.load(sink, [0, head], [1, SPARSE_VF_FUSED_AIV_HEAD_TILE])
    first_token = worker * num_tokens // workers
    last_token = (worker + 1) * num_tokens // workers
    norm = pl.tile.full([1, SPARSE_VF_FUSED_AIV_HEAD_TILE], dtype=pl.FP32, value=0.0)
    kv_storage: pl.Tile[
        [SPARSE_VF_SWA_KV_LANE_ROWS, HEAD_DIM], pl.BF16, pl.MemRef("swa_kv_nz"), pl.Mem.Vec
    ] = pl.tile.create([SPARSE_VF_SWA_KV_LANE_ROWS, HEAD_DIM], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    kv_flat = pl.tile.reshape(kv_storage, [SPARSE_VF_SWA_KV_LANE_ROWS * HEAD_DIM])
    # The FIFO consumes the NZ view of the register store buffer.
    kv_nz: pl.Tile[
        [SPARSE_VF_SWA_KV_LANE_ROWS, HEAD_DIM],
        pl.BF16,
        pl.MemRef("swa_kv_nz"),
        pl.Mem.Vec,
        pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major, fractal=512),
    ] = pl.tile.create([SPARSE_VF_SWA_KV_LANE_ROWS, HEAD_DIM], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    previous_ids = pl.tile.full([1, SPARSE_VF_SWA_KV_LANE_ROWS], dtype=pl.INT32, value=-1)
    previous_flat = pl.tile.reshape(previous_ids, [SPARSE_VF_SWA_KV_LANE_ROWS])
    reuse_count = pl.tile.create([1, 8], dtype=pl.INT32, target_memory=pl.Mem.Vec)
    reuse_flat = pl.tile.reshape(reuse_count, [8])
    # Carry the full mask alongside the window pipeline, sharing one DMA with gather.
    previous_all_ids = pl.tile.full([1, WINDOW_KEYS], dtype=pl.INT32, value=-1)
    ring_slot = pl.cast(0, pl.INDEX)
    for token in pl.range(first_token, last_token):
        current_all_ids = pl.tile.load(indices, [token, 0], [1, WINDOW_KEYS], target_memory=pl.Mem.Vec)
        current_ids = pl.tile.create([1, SPARSE_VF_SWA_KV_LANE_ROWS], dtype=pl.INT32, target_memory=pl.Mem.Vec)
        all_current_flat = pl.tile.reshape(current_all_ids, [WINDOW_KEYS])
        current_flat = pl.tile.reshape(current_ids, [64])
        with pl.reg_scope():
            reuse_full = pl.reg.full_mask(lanes=64)
            reuse_prefix_mask = pl.reg.active_mask(63, lanes=64)
            actual_lo = pl.reg.load(all_current_flat, 0, lanes=64)
            actual_hi = pl.reg.load(all_current_flat, 64, lanes=64)
            lane_reg = pl.reg.broadcast(lane32, lanes=64, dtype=pl.INT32)
            lo_mask = pl.reg.compares(lane_reg, 0, reuse_full, predicate="eq")
            reuse_actual = pl.reg.select(lo_mask, actual_lo, actual_hi)
            _write_current_ids = pl.reg.store(current_flat, 0, reuse_actual)
            reuse_previous = pl.reg.load(previous_flat, 0, lanes=64)
            reuse_positions = pl.reg.index_gen(1, lanes=64, dtype=pl.INT32)
            reuse_wrap_mask = pl.reg.broadcast(63, lanes=64, dtype=pl.INT32)
            reuse_positions = pl.reg.bitwise_and(reuse_positions, reuse_wrap_mask, reuse_full)
            reuse_shifted = pl.reg.gather_lanes(reuse_previous, reuse_positions)
            reuse_expected = pl.reg.select(reuse_prefix_mask, reuse_shifted, reuse_actual)
            reuse_valid = pl.reg.compares(reuse_actual, 0, reuse_full, predicate="ge")
            reuse_matches = pl.reg.compare(reuse_actual, reuse_expected, reuse_valid, predicate="eq")
            reuse_zeros = pl.reg.broadcast(0, lanes=64, dtype=pl.INT32)
            reuse_ones = pl.reg.broadcast(1, lanes=64, dtype=pl.INT32)
            reuse_mismatches = pl.reg.select(reuse_matches, reuse_zeros, reuse_ones)
            reuse_total = pl.reg.reduce_sum(reuse_mismatches, reuse_full)
            _write_reuse = pl.reg.store(reuse_flat, 0, reuse_total)
            # Track rows newly published into an otherwise unchanged causal window.
            unchanged = pl.reg.compare(reuse_actual, reuse_previous, reuse_full, predicate="eq")
            previous_masked = pl.reg.compares(reuse_previous, 0, reuse_full, predicate="lt")
            newly_valid = pl.reg.mask_and(reuse_valid, previous_masked)
            reusable = pl.reg.mask_or(unchanged, newly_valid)
            other_changes = pl.reg.reduce_sum(pl.reg.select(reusable, reuse_zeros, reuse_ones), reuse_full)
            write_count = pl.reg.reduce_sum(pl.reg.select(newly_valid, reuse_ones, reuse_zeros), reuse_full)
            lane_positions = pl.reg.index_gen(0, lanes=64, dtype=pl.INT32)
            write_position = pl.reg.reduce_sum(pl.reg.select(newly_valid, lane_positions, reuse_zeros), reuse_full)
            _save_other = pl.reg.store(reuse_flat, 1, other_changes)
            _save_count = pl.reg.store(reuse_flat, 2, write_count)
            _save_position = pl.reg.store(reuse_flat, 3, write_position)
            _remember_ids = pl.reg.store(previous_flat, 0, reuse_actual, reuse_full)
        if pl.tile.read(reuse_count, [0, 0]) == 0:
            # All 64 indices are valid. Retain the 63 shared rows in ring order
            # and overwrite the dropped row. QK and PV use the same permuted order.
            physical = pl.tile.read(current_ids, [0, SPARSE_VF_SWA_KV_LANE_ROWS - 1])
            tail = pl.tile.load(window, [pl.cast(pl.cast(physical, pl.UINT32), pl.INDEX), 0], [1, WINDOW_CACHE_BYTES], target_memory=pl.Mem.Vec)
            kv_flat = _decode_swa_rows(tail, kv_flat, ring_slot, 1)
            # The ring has 64 slots; unsigned masking removes signed modulo correction.
            ring_slot = pl.cast((pl.cast(ring_slot, pl.UINT32) + pl.cast(1, pl.UINT32)) & pl.cast(SPARSE_VF_SWA_KV_LANE_ROWS - 1, pl.UINT32), pl.INDEX)
        elif token > first_token and ring_slot == 0 and pl.tile.read(reuse_count, [0, 1]) == 0 and pl.tile.read(reuse_count, [0, 2]) <= 1:
            if pl.tile.read(reuse_count, [0, 2]) == 1:
                incoming = pl.cast(pl.tile.read(reuse_count, [0, 3]), pl.INDEX)
                new_id = pl.tile.read(current_ids, [0, incoming])
                new_row = pl.tile.load(window, [pl.cast(new_id, pl.INDEX), 0], [1, WINDOW_CACHE_BYTES], target_memory=pl.Mem.Vec)
                kv_flat = _decode_swa_rows(new_row, kv_flat, incoming, 1)
        else:
            ring_slot = pl.cast(0, pl.INDEX)
            # Gather the complete lane with constant width.
            gather_ids = current_ids
            gather_ids_flat = current_flat
            first = pl.tile.read(gather_ids, [0, 0])
            # A power-of-two page offset is the low seven bits, even for masked IDs.
            page_offset = pl.cast(first, pl.UINT32) & pl.cast(WINDOW_KEYS - 1, pl.UINT32)
            page_remaining = WINDOW_KEYS - pl.cast(page_offset, pl.INDEX)
            first_rows = pl.cast(pl.min(SPARSE_VF_SWA_KV_LANE_ROWS, page_remaining), pl.INT32)
            second = first
            if first_rows < SPARSE_VF_SWA_KV_LANE_ROWS:
                second = pl.tile.read(gather_ids, [0, first_rows])
            mismatch_count = pl.tile.create([1, 8], dtype=pl.INT32, target_memory=pl.Mem.Vec)
            count_flat = pl.tile.reshape(mismatch_count, [8])
            with pl.reg_scope():
                lanes = pl.reg.full_mask(lanes=SPARSE_VF_SWA_KV_LANE_ROWS)
                actual = pl.reg.load(gather_ids_flat, 0, lanes=SPARSE_VF_SWA_KV_LANE_ROWS)
                positions = pl.reg.index_gen(0, lanes=SPARSE_VF_SWA_KV_LANE_ROWS, dtype=pl.INT32)
                first_run = pl.reg.compares(positions, first_rows, lanes, predicate="lt")
                expected_first = pl.reg.index_gen(first, lanes=SPARSE_VF_SWA_KV_LANE_ROWS, dtype=pl.INT32)
                expected_second = pl.reg.index_gen(second - first_rows, lanes=SPARSE_VF_SWA_KV_LANE_ROWS, dtype=pl.INT32)
                expected = pl.reg.select(first_run, expected_first, expected_second)
                valid = pl.reg.compares(actual, 0, lanes, predicate="ge")
                matches = pl.reg.compare(actual, expected, valid, predicate="eq")
                zeros = pl.reg.broadcast(0, lanes=SPARSE_VF_SWA_KV_LANE_ROWS, dtype=pl.INT32)
                ones = pl.reg.broadcast(1, lanes=SPARSE_VF_SWA_KV_LANE_ROWS, dtype=pl.INT32)
                mismatches = pl.reg.select(matches, zeros, ones)
                # Valid contiguous page runs score 0, other valid rows 1, and masked rows 2.
                twos = pl.reg.broadcast(2, lanes=SPARSE_VF_SWA_KV_LANE_ROWS, dtype=pl.INT32)
                gather_costs = pl.reg.select(valid, mismatches, twos)
                count = pl.reg.reduce_sum(gather_costs, lanes)
                _write_count = pl.reg.store(count_flat, 0, count)
            classification = pl.tile.read(mismatch_count, [0, 0])
            if classification == 2 * SPARSE_VF_SWA_KV_LANE_ROWS:
                with pl.reg_scope():
                    zero_kv = pl.reg.broadcast(0.0, lanes=SPARSE_VF_REG_TILE, dtype=pl.BF16)
                    for fractal in pl.hardware_loop(HEAD_DIM // 16):
                        panel_offset = fractal * SPARSE_VF_SWA_KV_LANE_ROWS * 16
                        for zero_chunk in pl.hardware_loop(SPARSE_VF_SWA_KV_LANE_ROWS * 16 // SPARSE_VF_REG_TILE):
                            zero_destination = panel_offset + zero_chunk * SPARSE_VF_REG_TILE
                            _write_zero = pl.reg.store(kv_flat, zero_destination, zero_kv)
            else:
                raw = pl.tile.create([SPARSE_VF_SWA_KV_LANE_ROWS, WINDOW_CACHE_BYTES], dtype=pl.UINT8, target_memory=pl.Mem.Vec)
                if classification == 0:
                    first_row = pl.cast(pl.cast(first, pl.UINT32), pl.INDEX)
                    # Use a constant DMA shape when the complete lane is physically contiguous.
                    if first_rows == SPARSE_VF_SWA_KV_LANE_ROWS or pl.cast(second, pl.INDEX) == pl.cast(first, pl.INDEX) + first_rows:
                        raw = pl.tile.gather_row(
                            raw, window, [0, 0], [first_row, 0], [SPARSE_VF_SWA_KV_LANE_ROWS, WINDOW_CACHE_BYTES]
                        )
                    else:
                        raw = pl.tile.gather_row(
                            raw, window, [0, 0], [first_row, 0], [SPARSE_VF_SWA_KV_LANE_ROWS, WINDOW_CACHE_BYTES],
                            valid_shape=[first_rows, WINDOW_CACHE_BYTES],
                        )
                        if first_rows < SPARSE_VF_SWA_KV_LANE_ROWS:
                            second_row = pl.cast(pl.cast(second, pl.UINT32), pl.INDEX)
                            second_rows = SPARSE_VF_SWA_KV_LANE_ROWS - first_rows
                            tail_offset = pl.cast(first_rows, pl.INDEX)
                            raw = pl.tile.gather_row(
                                raw, window, [tail_offset, 0], [second_row, 0], [SPARSE_VF_SWA_KV_LANE_ROWS, WINDOW_CACHE_BYTES],
                                valid_shape=[second_rows, WINDOW_CACHE_BYTES],
                            )
                else:
                    raw = pl.tile.full([SPARSE_VF_SWA_KV_LANE_ROWS, WINDOW_CACHE_BYTES], dtype=pl.UINT8, value=0)
                    for key in pl.range(0, SPARSE_VF_SWA_KV_LANE_ROWS, 2):
                        first_id = pl.tile.read(gather_ids, [0, key])
                        second_id = pl.tile.read(gather_ids, [0, key + 1])
                        first_valid = first_id >= 0
                        first_row = pl.cast(pl.cast(first_id, pl.UINT32), pl.INDEX)
                        second_row = pl.cast(pl.cast(second_id, pl.UINT32), pl.INDEX)
                        if first_valid and second_row == first_row + 1:
                            raw = pl.tile.gather_row(raw, window, [key, 0], [first_row, 0], [2, WINDOW_CACHE_BYTES])
                        else:
                            if first_valid:
                                raw = pl.tile.gather_row(raw, window, [key, 0], [first_row, 0], [1, WINDOW_CACHE_BYTES])
                            if second_id >= 0:
                                raw = pl.tile.gather_row(raw, window, [key + 1, 0], [second_row, 0], [1, WINDOW_CACHE_BYTES])
                kv_flat = _decode_swa_rows(raw, kv_flat, pl.cast(0, pl.INDEX), SPARSE_VF_SWA_KV_LANE_ROWS)
        pl.system.tpush_to_aic(kv_nz, split=1, id=0)
        # Send the next KV before consuming the previous score. Publish its
        # weights before draining the older PV, while retaining both norms.
        if token > first_token:
            next_norm = _swa_softmax(previous_all_ids, sink_tile)
            if token > first_token + 1:
                prior_norm = pl.reshape(norm, [SPARSE_VF_FUSED_AIV_HEAD_TILE, 1])
                prior_row = (token - 2) * LOCAL_H + head
                _store_swa_pv(prior_norm, output, prior_row)
            norm = next_norm
        previous_all_ids = current_all_ids
    if last_token > first_token:
        last_norm = _swa_softmax(previous_all_ids, sink_tile)
        if last_token > first_token + 1:
            prior_norm = pl.reshape(norm, [SPARSE_VF_FUSED_AIV_HEAD_TILE, 1])
            prior_row = (last_token - 2) * LOCAL_H + head
            _store_swa_pv(prior_norm, output, prior_row)
        norm = last_norm
        final_norm = pl.reshape(norm, [SPARSE_VF_FUSED_AIV_HEAD_TILE, 1])
        final_row = (last_token - 1) * LOCAL_H + head
        _store_swa_pv(final_norm, output, final_row)
    return output


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _sparse_swa_group(
    query: pl.Tensor[[SWA_HEAD_ROWS_DYN, HEAD_DIM], pl.BF16],
    indices: pl.Tensor[[T_DYN, WINDOW_KEYS], pl.INT32],
    window: pl.Tensor[[SWA_CACHE_ROWS_DYN, WINDOW_CACHE_BYTES], pl.UINT8],
    sink: pl.Tensor[[1, LOCAL_H], pl.FP32],
    output: pl.Out[pl.Tensor[[SWA_HEAD_ROWS_DYN, HEAD_DIM], pl.BF16]],
    num_tokens: pl.Scalar[pl.INT32],
    workers: pl.Scalar[pl.INT32],
):
    output = _sparse_swa_cube(query, output, num_tokens, workers)
    output = _sparse_swa_vector(indices, window, sink, output, num_tokens, workers)
    return output


@pl.jit.inline(auto_scope=False)
def attend_window(
    query: pl.Tensor,
    indices: pl.Tensor,
    window: pl.Tensor,
    sink: pl.Tensor,
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
):
    """Run one mixed-core SWA task over the active query rows."""
    rows = pl.tensor.dim(window, 0) * WINDOW_KEYS
    flat_window = pl.reshape(window, [rows, WINDOW_CACHE_BYTES])
    query = query[:num_tokens, :]
    indices = indices[:num_tokens, :]
    output = output[:num_tokens, :]
    tokens = pl.tensor.dim(query, 0)
    flat_query = pl.reshape(query, [tokens * LOCAL_H, HEAD_DIM])
    flat_output = pl.reshape(output, [tokens * LOCAL_H, HEAD_DIM])
    sink_row = pl.reshape(sink, [1, LOCAL_H])
    waves = pl.max(1, (num_tokens + SPARSE_VF_WORKER_TILE - 1) // SPARSE_VF_WORKER_TILE)
    workers = pl.max(1, (num_tokens + waves - 1) // waves)
    workers = pl.min(workers, pl.system.available_cluster_count())
    with pl.spmd(workers, name_hint="sparse_swa_fused") as attended:
        _sparse_swa_group(flat_query, indices, flat_window, sink_row, flat_output, num_tokens, workers)
    return attended


@pl.jit.inline(auto_scope=False)
def gather_sparse_attention(
    query: pl.Tensor,
    window_indices: pl.Tensor,
    window: pl.Tensor,
    compressed_indices: pl.Tensor,
    compressed: pl.Tensor,
    sink: pl.Tensor,
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    compressed_keys: pl.constexpr,
):
    """Select the window-only or compressed schedule using the caller's key count."""
    if compressed_keys == 0:
        attended = attend_window(query, window_indices, window, sink, output, num_tokens)
    else:
        attended = _attend_compressed(
            query, window_indices, window, compressed_indices, compressed, sink, output, num_tokens, compressed_keys,
        )
    return attended


# Compressed sparse attention.
@pl.jit.inline(auto_scope=False)
def _sparse_work_plan(
    num_tokens: pl.Scalar[pl.INT32],
    worker: pl.Scalar[pl.INDEX],
    workers: pl.Scalar[pl.INDEX],
    balanced: pl.Scalar[pl.INT32],
    parts: pl.constexpr,
):
    """Assign whole queries or balanced intervals of 128-key tiles."""
    tokens = pl.cast(num_tokens, pl.INDEX)
    begin = pl.cast(0, pl.INDEX)
    queries = (tokens - worker + workers - 1) // workers
    tiles = queries * parts
    token_base = worker
    stride = workers
    if balanced != 0:
        begin = tokens * parts * worker // workers
        end = tokens * parts * (worker + 1) // workers
        tiles = end - begin
        token_base = begin // parts
        queries = (end - 1) // parts - token_base + 1
        stride = pl.cast(1, pl.INDEX)
    return begin, tiles, token_base, stride, queries


@pl.jit.inline(auto_scope=False)
def _sparse_plan_store(
    packet: pl.Tile[[1, SPARSE_PLAN_PACKET_TILE], pl.INT32, pl.Mem.Vec],
    plan: pl.Tensor,
    plan_base: pl.Scalar[pl.INDEX],
    offset: pl.Scalar[pl.INDEX],
):
    pl.system.set_flag(pl.PipeType.S, pl.PipeType.MTE3, 0)
    pl.system.wait_flag(pl.PipeType.S, pl.PipeType.MTE3, 0)
    pl.tile.store(packet, [plan_base + offset // SPARSE_PLAN_PACKET_TILE, 0], plan)
    pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.S, 0)
    pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.S, 0)


@pl.jit.inline(auto_scope=False)
def _sparse_plan_build(
    compressed_indices: pl.Tensor,
    plan: pl.Tensor,
    worker: pl.Scalar[pl.INDEX],
    workers: pl.Scalar[pl.INDEX],
    plan_base: pl.Scalar[pl.INDEX],
    queries: pl.Scalar[pl.INDEX],
    code_base: pl.Scalar[pl.INDEX],
    parts: pl.constexpr,
):
    """Publish one compact prefix per worker; stop once a full query is found."""
    # A worker owns whole cache lines: header, per-query counts, then packed
    # (query, part, last) codes. Both AIV lanes and the Cube consume this list.
    ids = pl.tile.create([SPARSE_PLAN_QUERY_TILE, INDEX_TOPK], pl.INT32, target_memory=pl.Mem.Vec)
    maxima = pl.tile.create([1, SPARSE_PLAN_QUERY_TILE * (INDEX_TOPK // SPARSE_PART_TILE)], pl.INT32, target_memory=pl.Mem.Vec)
    ids_flat = pl.tile.reshape(ids, [SPARSE_PLAN_QUERY_TILE * INDEX_TOPK])
    max_flat = pl.tile.reshape(maxima, [SPARSE_PLAN_QUERY_TILE * (INDEX_TOPK // SPARSE_PART_TILE)])
    counts = pl.tile.full([1, SPARSE_PLAN_PACKET_TILE], pl.INT32, 0)
    codes = pl.tile.full([1, SPARSE_PLAN_PACKET_TILE], pl.INT32, 0)
    header = pl.tile.full([1, SPARSE_PLAN_PACKET_TILE], pl.INT32, 0)
    pl.system.set_flag(pl.PipeType.V, pl.PipeType.S, 0)
    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.S, 0)
    used = pl.cast(0, pl.INDEX)
    planned = pl.cast(0, pl.INDEX)
    dense = pl.cast(0, pl.INT32)
    while planned < queries and dense == 0:
        batch = pl.min(queries - planned, SPARSE_PLAN_QUERY_TILE)
        token = worker + planned * workers
        # Successive queries for this worker are workers rows apart in GM and contiguous in the UB tile.
        source = pl.tensor.view(
            compressed_indices, [batch, INDEX_TOPK], offsets=[token, 0], steps=[workers, 1]
        )
        _load = pl.tile.gather_row(
            ids, source, [0, 0], [0, 0], [SPARSE_PLAN_QUERY_TILE, INDEX_TOPK], valid_shape=[batch, INDEX_TOPK]
        )
        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
        with pl.reg_scope(auto_sync=False):
            full = pl.reg.full_mask(lanes=64)
            for row in pl.hardware_loop(batch):
                for group in pl.hardware_loop(parts - 1):
                    offset = row * INDEX_TOPK + group * SPARSE_PART_TILE
                    lower = pl.reg.load(ids_flat, offset, lanes=64)
                    upper = pl.reg.load(ids_flat, offset + 64, lanes=64)
                    peak = pl.reg.reduce_max(pl.reg.maximum(lower, upper, full), full)
                    _store = pl.reg.store(max_flat, row * (parts - 1) + group, peak)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.S, 0)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.S, 0)
        local = pl.cast(0, pl.INDEX)
        while local < batch and dense == 0:
            selected = pl.cast(1, pl.INDEX)
            count = pl.cast(1, pl.INDEX)
            for group in pl.unroll(parts - 1):
                if pl.tile.read(maxima, [0, local * (parts - 1) + group]) >= 0:
                    selected = selected + (1 << (group + 1))
                    count = count + 1
            if count == parts:
                dense = pl.cast(1, pl.INT32)
            else:
                pl.tile.write(counts, [0, planned % SPARSE_PLAN_PACKET_TILE], pl.cast(count, pl.INT32))
                if (planned + 1) % SPARSE_PLAN_PACKET_TILE == 0:
                    _sparse_plan_store(counts, plan, plan_base, SPARSE_PLAN_HEADER + planned + 1 - SPARSE_PLAN_PACKET_TILE)
                remaining = count
                for part in pl.unroll(parts):
                    if selected // (1 << part) % 2 != 0:
                        remaining = remaining - 1
                        code = planned * 16 + part
                        if remaining == 0:
                            code = code + 8
                        pl.tile.write(codes, [0, used % SPARSE_PLAN_PACKET_TILE], pl.cast(code, pl.INT32))
                        used = used + 1
                        if used % SPARSE_PLAN_PACKET_TILE == 0:
                            _sparse_plan_store(codes, plan, plan_base, code_base + used - SPARSE_PLAN_PACKET_TILE)
                planned = planned + 1
            local = local + 1
    if planned % SPARSE_PLAN_PACKET_TILE != 0:
        _sparse_plan_store(counts, plan, plan_base, SPARSE_PLAN_HEADER + planned // SPARSE_PLAN_PACKET_TILE * SPARSE_PLAN_PACKET_TILE)
    if used % SPARSE_PLAN_PACKET_TILE != 0:
        _sparse_plan_store(codes, plan, plan_base, code_base + used // SPARSE_PLAN_PACKET_TILE * SPARSE_PLAN_PACKET_TILE)
    pl.tile.write(header, [0, 0], pl.cast(used, pl.INT32))
    pl.tile.write(header, [0, 1], pl.cast(planned, pl.INT32))
    _sparse_plan_store(header, plan, plan_base, 0)
    pl.system.fence()


@pl.jit.inline(auto_scope=False)
def _sparse_task(
    plan: pl.Tensor,
    plan_base: pl.Scalar[pl.INDEX],
    begin: pl.Scalar[pl.INDEX],
    ordinal: pl.Scalar[pl.INDEX],
    tiles: pl.Scalar[pl.INDEX],
    code_base: pl.Scalar[pl.INDEX],
    planned_tiles: pl.Scalar[pl.INDEX],
    planned_queries: pl.Scalar[pl.INDEX],
    parts: pl.constexpr,
    compact: pl.constexpr,
):
    """Decode the same logical task on Cube and both Vector lanes."""
    qindex = (begin % parts + ordinal) // parts
    part = (begin + ordinal) % parts
    last = ordinal + 1 == tiles or part == parts - 1
    if compact:
        if ordinal < planned_tiles:
            packet = plan_base + (code_base + ordinal) // SPARSE_PLAN_PACKET_TILE
            code = pl.cast(pl.tensor.read(plan, [packet, ordinal % SPARSE_PLAN_PACKET_TILE]), pl.INDEX)
            qindex = code // 16
            part = code % 8
            last = code % 16 >= 8
        else:
            suffix = ordinal - planned_tiles
            qindex = planned_queries + suffix // parts
            part = suffix % parts
            last = part == parts - 1
    return qindex, part, last


@pl.jit.inline(auto_scope=False)
def _sparse_signal_both(event: pl.Scalar[pl.INDEX], pipe: pl.constexpr):
    pl.system.set_intra_block(pl.cast(event, pl.INT32), pipe=pipe)
    pl.system.set_intra_block(pl.cast(event + SPARSE_AIV_BANK, pl.INT32), pipe=pipe)


@pl.jit.inline(auto_scope=False)
def _sparse_wait_both(event: pl.Scalar[pl.INDEX], pipe: pl.constexpr):
    pl.system.wait_intra_block(pl.cast(event, pl.INT32), pipe=pipe)
    pl.system.wait_intra_block(pl.cast(event + SPARSE_AIV_BANK, pl.INT32), pipe=pipe)


@pl.jit.inline(auto_scope=False)
def _sparse_l0a_panels(q_stage: pl.Scalar[pl.INDEX], p_stage: pl.Scalar[pl.INDEX]):
    """Declare Q and P views of one four-slot L0A allocation."""
    q: pl.Tile[[LOCAL_H, 64], pl.BF16, pl.MemRef("qk_pv_left", slots=4)[q_stage], pl.Mem.Left] = pl.tile.create(
        [LOCAL_H, 64], pl.BF16, target_memory=pl.Mem.Left
    )
    p: pl.Tile[
        [LOCAL_H, SPARSE_PART_TILE], pl.BF16, pl.MemRef("qk_pv_left", slots=4)[p_stage], pl.Mem.Left
    ] = pl.tile.create([LOCAL_H, SPARSE_PART_TILE], pl.BF16, target_memory=pl.Mem.Left)
    return q, p


@pl.jit.inline(auto_scope=False)
def _sparse_qk_extract(
    q_wide: pl.Tile[[LOCAL_H, 384], pl.BF16, pl.Mem.Mat],
    q_tail: pl.Tile[[LOCAL_H, 128], pl.BF16, pl.Mem.Mat],
    key: pl.Tile[[HEAD_DIM, SPARSE_PART_TILE], pl.BF16, pl.Mem.Mat],
    chunk: pl.Scalar[pl.INDEX],
):
    stage = chunk % 4
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, stage)
    left, _p_unused = _sparse_l0a_panels(stage, (stage + 1) % 4)
    if chunk < 6:
        _left_wide = pl.tile.extract_into(left, q_wide, 0, pl.min(chunk, 5) * 64)
    else:
        _left_tail = pl.tile.extract_into(left, q_tail, 0, pl.max(chunk - 6, 0) * 64)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, stage)
    # Two Right slots per phase fit the 64 KiB L0B without allocation aliasing.
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, stage % 2 + 4)
    right: pl.Tile[
        [64, SPARSE_PART_TILE], pl.BF16, pl.MemRef("sparse_right", slots=2)[stage % 2], pl.Mem.Right
    ] = pl.tile.extract(key, chunk * 64, 0, [64, SPARSE_PART_TILE], target_memory=pl.Mem.Right)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, stage % 2 + 4)
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, stage)
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, stage % 2 + 4)
    return left, right


@pl.jit.inline(auto_scope=False)
def _sparse_qk_release(chunk: pl.Scalar[pl.INDEX]):
    stage = chunk % 4
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, stage)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, stage % 2 + 4)


@pl.jit.inline(auto_scope=False)
def _sparse_qk(
    q_wide: pl.Tile[[LOCAL_H, 384], pl.BF16, pl.Mem.Mat],
    q_tail: pl.Tile[[LOCAL_H, 128], pl.BF16, pl.Mem.Mat],
    kv: pl.Tile[[SPARSE_PART_TILE, HEAD_DIM], pl.BF16, pl.Mem.Mat],
    score: pl.Tile[[SPARSE_LANE_HEAD_TILE, SPARSE_PART_TILE], pl.FP32, pl.Mem.Vec],
    slot: pl.Scalar[pl.INDEX],
):
    """Issue QK with rotating L0 operand stages and one final FIX writeback."""
    _sparse_wait_both(slot + SPARSE_FLAG_KV_READY, pl.PipeType.MTE1)
    pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 0)
    key = pl.tile.transpose_view(kv)
    left, right = _sparse_qk_extract(q_wide, q_tail, key, 0)
    acc: pl.Tile[[LOCAL_H, SPARSE_PART_TILE], pl.FP32, pl.MemRef("qk_acc"), pl.Mem.Acc] = pl.tile.matmul(
        left, right, acc_phase=pl.AccPhase.Partial
    )
    _sparse_qk_release(0)
    for chunk in pl.range(1, 7):
        left, right = _sparse_qk_extract(q_wide, q_tail, key, chunk)
        acc = pl.tile.matmul_acc(acc, left, right, acc_phase=pl.AccPhase.Partial)
        _sparse_qk_release(chunk)
    left, right = _sparse_qk_extract(q_wide, q_tail, key, 7)
    acc = pl.tile.matmul_acc(acc, left, right, acc_phase=pl.AccPhase.Final)
    _sparse_qk_release(7)
    _sparse_wait_both(SPARSE_FLAG_SCORE_FREE, pl.PipeType.FIX)
    pl.system.tpush_to_aiv(acc, split=1, dst=score, st_phase=pl.STPhase.Final)
    _sparse_signal_both(SPARSE_FLAG_SCORE_READY, pl.PipeType.FIX)
    pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 0)


@pl.jit.inline(auto_scope=False)
def _sparse_pv(
    kv: pl.Tile[[SPARSE_PART_TILE, HEAD_DIM], pl.BF16, pl.Mem.Mat],
    p: pl.Tile[[LOCAL_H, SPARSE_PART_TILE], pl.BF16, pl.Mem.Mat],
    pv_lo: pl.Tile[[SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, pl.Mem.Vec],
    pv_hi: pl.Tile[[SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, pl.Mem.Vec],
    accum_lo: pl.Tile[[SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, pl.Mem.Vec],
    accum_hi: pl.Tile[[SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, pl.Mem.Vec],
    slot: pl.Scalar[pl.INDEX],
    p_stage: pl.Scalar[pl.INDEX],
    first: pl.Scalar[pl.BOOL],
):
    """Reuse one L0A P panel and issue one K=128 MMAD per 64-column PV panel."""
    _sparse_wait_both(SPARSE_FLAG_P_READY, pl.PipeType.MTE1)
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, p_stage)
    _q_unused, weights = _sparse_l0a_panels((p_stage + 1) % 4, p_stage)
    _p_read = pl.tile.extract_into(weights, p, 0, 0)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, p_stage)
    _sparse_signal_both(SPARSE_FLAG_P_FREE, pl.PipeType.MTE1)
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, p_stage)
    for chunk in pl.range(8):
        stage = chunk % 4
        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, stage % 2 + 6)
        value: pl.Tile[
            [SPARSE_PART_TILE, 64], pl.BF16, pl.MemRef("sparse_right", slots=2)[stage % 2], pl.Mem.Right
        ] = pl.tile.extract(kv, 0, chunk * 64, [SPARSE_PART_TILE, 64], target_memory=pl.Mem.Right)
        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, stage % 2 + 6)
        if chunk == 7:
            _sparse_signal_both(slot + SPARSE_FLAG_KV_FREE, pl.PipeType.MTE1)
        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, stage % 2 + 6)
        lock = 14 + chunk
        pl.system.get_buf(lock, pipe=pl.PipeType.M)
        acc: pl.Tile[[LOCAL_H, 64], pl.FP32, pl.MemRef("pv_acc", slots=8)[chunk], pl.Mem.Acc] = (
            pl.tile.matmul(weights, value)
        )
        pl.system.rls_buf(lock, pipe=pl.PipeType.M)
        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, stage % 2 + 6)
        if chunk == 0:
            _sparse_wait_both(SPARSE_FLAG_PV_FREE, pl.PipeType.FIX)
        elif chunk == 4:
            _sparse_wait_both(SPARSE_FLAG_PV_FREE + 1, pl.PipeType.FIX)
        pl.system.get_buf(lock, pipe=pl.PipeType.FIX)
        if chunk < 4:
            if first:
                pl.system.tpush_to_aiv(acc, split=1, dst=accum_lo, offset=[0, chunk * 64])
            else:
                pl.system.tpush_to_aiv(acc, split=1, dst=pv_lo, offset=[0, chunk * 64])
        else:
            if first:
                pl.system.tpush_to_aiv(acc, split=1, dst=accum_hi, offset=[0, (chunk - 4) * 64])
            else:
                pl.system.tpush_to_aiv(acc, split=1, dst=pv_hi, offset=[0, (chunk - 4) * 64])
        pl.system.rls_buf(lock, pipe=pl.PipeType.FIX)
        if chunk == 3:
            _sparse_signal_both(SPARSE_FLAG_PV_READY, pl.PipeType.FIX)
        elif chunk == 7:
            _sparse_signal_both(SPARSE_FLAG_PV_READY + 1, pl.PipeType.FIX)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, p_stage)


@pl.jit.inline(auto_scope=False)
def _sparse_prefetch_wide_query(
    next_wide: pl.Tile[[LOCAL_H, 384], pl.BF16, pl.Mem.Mat],
    query: pl.Tensor,
    token: pl.Scalar[pl.INDEX],
    next_slot: pl.Scalar[pl.INDEX],
):
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, next_slot)
    _prefetch = pl.tile.gather_row(next_wide, query, [0, 0], [token * LOCAL_H, 0], [LOCAL_H, 384])
    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, next_slot)


@pl.jit.inline(auto_scope=False)
def _sparse_cube_body(
    query: pl.Tensor[[SPARSE_QUERY_ROWS_DYN, HEAD_DIM], pl.BF16],
    compressed_indices: pl.Tensor[[SPARSE_COMPRESSED_INDEX_ROWS_DYN, INDEX_TOPK], pl.INT32],
    plan: pl.Tensor[[SPARSE_PLAN_ROWS_DYN, SPARSE_PLAN_PACKET_TILE], pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
    balanced: pl.Scalar[pl.INT32],
    parts: pl.constexpr,
    compact: pl.constexpr,
    late_wide_prefetch: pl.constexpr,
):
    p: pl.Tile[[LOCAL_H, SPARSE_PART_TILE], pl.BF16, pl.MemRef("compressed_p"), pl.Mem.Mat] = pl.tile.create(
        [LOCAL_H, SPARSE_PART_TILE], pl.BF16, target_memory=pl.Mem.Mat
    )
    score: pl.Tile[
        [SPARSE_LANE_HEAD_TILE, SPARSE_PART_TILE], pl.FP32, pl.MemRef("compressed_score"), pl.Mem.Vec
    ] = pl.tile.create([SPARSE_LANE_HEAD_TILE, SPARSE_PART_TILE], pl.FP32, target_memory=pl.Mem.Vec)
    pv_lo: pl.Tile[
        [SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, pl.MemRef("compressed_pv_lo"), pl.Mem.Vec
    ] = pl.tile.create([SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, target_memory=pl.Mem.Vec)
    pv_hi: pl.Tile[
        [SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, pl.MemRef("compressed_pv_hi"), pl.Mem.Vec
    ] = pl.tile.create([SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, target_memory=pl.Mem.Vec)
    accum_lo: pl.Tile[
        [SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, pl.MemRef("compressed_accum_lo"), pl.Mem.Vec
    ] = pl.tile.create([SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, target_memory=pl.Mem.Vec)
    accum_hi: pl.Tile[
        [SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, pl.MemRef("compressed_accum_hi"), pl.Mem.Vec
    ] = pl.tile.create([SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, target_memory=pl.Mem.Vec)
    worker = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    begin, tiles, token_base, stride, queries = _sparse_work_plan(
        num_tokens, worker, workers, balanced, parts
    )
    max_queries = (pl.cast(num_tokens, pl.INDEX) + workers - 1) // workers
    count_cols = (max_queries + SPARSE_PLAN_PACKET_TILE - 1) // SPARSE_PLAN_PACKET_TILE * SPARSE_PLAN_PACKET_TILE
    code_base = SPARSE_PLAN_HEADER + count_cols
    plan_base = worker * (pl.tensor.dim(plan, 0) // workers)
    planned_tiles = pl.cast(0, pl.INDEX)
    planned_queries = pl.cast(0, pl.INDEX)
    if compact:
        pl.system.cacheinvalid()
        pl.system.fence()
        if pl.tensor.read(compressed_indices, [worker, INDEX_TOPK - 1]) < 0:
            pl.system.wait_intra_block(SPARSE_FLAG_FINISH_ACK, pipe=pl.PipeType.S)
            pl.system.cacheinvalid()
            pl.system.fence()
            _sparse_signal_both(SPARSE_FLAG_FINISH_READY, pl.PipeType.S)
            planned_tiles = pl.cast(pl.tensor.read(plan, [plan_base, 0]), pl.INDEX)
            planned_queries = pl.cast(pl.tensor.read(plan, [plan_base, 1]), pl.INDEX)
            tiles = planned_tiles + (queries - planned_queries) * parts
    if queries > 0:
        cursor = pl.cast(0, pl.INDEX)
        previous_first = pl.cast(False, pl.BOOL)
        for event in pl.range(8):
            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, event)
        for ev in pl.range(3):
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, ev)
        pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 0)
        for i in pl.range(SPARSE_KV_SLOTS):
            _sparse_signal_both(i + SPARSE_FLAG_KV_FREE, pl.PipeType.MTE1)
        _sparse_signal_both(SPARSE_FLAG_P_FREE, pl.PipeType.MTE1)
        for qindex in pl.range(queries):
            token = token_base + qindex * stride
            first_part = pl.cast(0, pl.INDEX)
            last_part = pl.cast(parts, pl.INDEX)
            if qindex == 0:
                first_part = begin % parts
            if qindex + 1 == queries and (begin + tiles) % parts != 0:
                last_part = (begin + tiles) % parts
            if compact:
                if qindex < planned_queries:
                    packet = plan_base + (SPARSE_PLAN_HEADER + qindex) // SPARSE_PLAN_PACKET_TILE
                    last_part = pl.cast(pl.tensor.read(plan, [packet, qindex % SPARSE_PLAN_PACKET_TILE]), pl.INDEX)
                else:
                    last_part = pl.cast(parts, pl.INDEX)
            q_slot = qindex % 2
            q_wide: pl.Tile[[LOCAL_H, 384], pl.BF16, pl.MemRef("q_wide", slots=2)[q_slot], pl.Mem.Mat] = (
                pl.tile.create([LOCAL_H, 384], pl.BF16, target_memory=pl.Mem.Mat)
            )
            q_tail: pl.Tile[[LOCAL_H, 128], pl.BF16, pl.MemRef("q_tail"), pl.Mem.Mat] = pl.tile.create(
                [LOCAL_H, 128], pl.BF16, target_memory=pl.Mem.Mat
            )
            if qindex == 0:
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, q_slot)
                _load_wide = pl.tile.gather_row(q_wide, query, [0, 0], [token * LOCAL_H, 0], [LOCAL_H, 384])
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, q_slot)
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 2)
            _load_tail = pl.tile.gather_row(q_tail, query, [0, 0], [token * LOCAL_H, 384], [LOCAL_H, 128])
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 2)
            next_slot = (qindex + 1) % 2
            next_wide: pl.Tile[
                [LOCAL_H, 384], pl.BF16, pl.MemRef("q_wide", slots=2)[next_slot], pl.Mem.Mat
            ] = pl.tile.create([LOCAL_H, 384], pl.BF16, target_memory=pl.Mem.Mat)
            if not late_wide_prefetch:
                if qindex + 1 < queries:
                    _sparse_prefetch_wide_query(next_wide, query, token + stride, next_slot)
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, q_slot)
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 2)
            for part in pl.range(first_part, last_part):
                ordinal = qindex * parts + part - begin % parts
                if compact:
                    ordinal = cursor
                slot = ordinal % SPARSE_KV_SLOTS
                kv: pl.Tile[
                    [SPARSE_PART_TILE, HEAD_DIM],
                    pl.BF16,
                    pl.MemRef("compressed_kv", slots=SPARSE_KV_SLOTS)[slot],
                    pl.Mem.Mat,
                ] = pl.tile.create([SPARSE_PART_TILE, HEAD_DIM], pl.BF16, target_memory=pl.Mem.Mat)
                _sparse_qk(q_wide, q_tail, kv, score, slot)
                if ordinal > 0:
                    previous = (ordinal - 1) % SPARSE_KV_SLOTS
                    previous_kv: pl.Tile[
                        [SPARSE_PART_TILE, HEAD_DIM],
                        pl.BF16,
                        pl.MemRef("compressed_kv", slots=SPARSE_KV_SLOTS)[previous],
                        pl.Mem.Mat,
                    ] = pl.tile.create([SPARSE_PART_TILE, HEAD_DIM], pl.BF16, target_memory=pl.Mem.Mat)
                    is_first = ordinal == 1 or (begin + ordinal - 1) % parts == 0
                    if compact:
                        is_first = previous_first
                    _sparse_pv(
                        previous_kv,
                        p,
                        pv_lo,
                        pv_hi,
                        accum_lo,
                        accum_hi,
                        previous,
                        (ordinal - 1) % 4,
                        is_first,
                    )
                if compact:
                    previous_first = part == first_part
                    cursor = cursor + 1
            # On balanced full-cluster work, let the AIV gather its indices before the next wide query DMA.
            if late_wide_prefetch:
                if qindex + 1 < queries:
                    _sparse_prefetch_wide_query(next_wide, query, token + stride, next_slot)
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, q_slot)
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 2)
        last = (tiles - 1) % SPARSE_KV_SLOTS
        last_kv: pl.Tile[
            [SPARSE_PART_TILE, HEAD_DIM],
            pl.BF16,
            pl.MemRef("compressed_kv", slots=SPARSE_KV_SLOTS)[last],
            pl.Mem.Mat,
        ] = pl.tile.create([SPARSE_PART_TILE, HEAD_DIM], pl.BF16, target_memory=pl.Mem.Mat)
        drain_first = tiles == 1 or (begin + tiles - 1) % parts == 0
        if compact:
            drain_first = previous_first
        _sparse_pv(last_kv, p, pv_lo, pv_hi, accum_lo, accum_hi, last, (tiles - 1) % 4, drain_first)
        for event in pl.range(8):
            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, event)
        for ev in pl.range(3):
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, ev)
        pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 0)
        _sparse_wait_both(SPARSE_FLAG_SCORE_FREE, pl.PipeType.FIX)
        _sparse_wait_both(SPARSE_FLAG_PV_FREE, pl.PipeType.FIX)
        _sparse_wait_both(SPARSE_FLAG_PV_FREE + 1, pl.PipeType.FIX)
        _sparse_wait_both(SPARSE_FLAG_FINISH_ACK, pl.PipeType.MTE1)
        _sparse_signal_both(SPARSE_FLAG_FINISH_READY, pl.PipeType.FIX)
        pl.system.barrier(pipe=pl.PipeType.ALL, core_type=pl.KernelType.AIC)



@pl.jit.incore(level=pl.Level.AIC)
def _sparse_compressed_cube(
    query: pl.Tensor[[SPARSE_QUERY_ROWS_DYN, HEAD_DIM], pl.BF16],
    output: pl.Out[pl.Tensor[[SPARSE_QUERY_ROWS_DYN, HEAD_DIM], pl.BF16]],
    compressed_indices: pl.Tensor[[SPARSE_COMPRESSED_INDEX_ROWS_DYN, INDEX_TOPK], pl.INT32],
    plan: pl.Tensor[[SPARSE_PLAN_ROWS_DYN, SPARSE_PLAN_PACKET_TILE], pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
    balanced: pl.Scalar[pl.INT32],
    parts: pl.constexpr,
    compact: pl.constexpr,
    late_wide_prefetch: pl.constexpr,
):
    pl.func_attr({"split_aiv": True})
    _sparse_cube_body(query, compressed_indices, plan, num_tokens, balanced, parts, compact, late_wide_prefetch)
    return output


@pl.jit.incore(level=pl.Level.AIC)
def _sparse_mxfp8_cube(
    query: pl.Tensor[[SPARSE_QUERY_ROWS_DYN, HEAD_DIM], pl.BF16],
    output: pl.Out[pl.Tensor[[SPARSE_OUTPUT_ROWS_DYN, HEAD_DIM], pl.FP8E4M3FN]],
    compressed_indices: pl.Tensor[[SPARSE_COMPRESSED_INDEX_ROWS_DYN, INDEX_TOPK], pl.INT32],
    plan: pl.Tensor[[SPARSE_PLAN_ROWS_DYN, SPARSE_PLAN_PACKET_TILE], pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
    balanced: pl.Scalar[pl.INT32],
    parts: pl.constexpr,
    compact: pl.constexpr,
    late_wide_prefetch: pl.constexpr,
    whole_queries: pl.constexpr,
):
    pl.func_attr({"split_aiv": True})
    schedule = balanced
    if whole_queries:
        schedule = pl.cast(0, pl.INT32)
    _sparse_cube_body(query, compressed_indices, plan, num_tokens, schedule, parts, compact, late_wide_prefetch)
    return output


@pl.jit.inline(auto_scope=False)
def _sparse_gather_raw(
    cache: pl.Tensor,
    indices: pl.Tensor,
    raw: pl.Tile[[SPARSE_RAW_BUFFER_ROW_TILE, WINDOW_CACHE_BYTES], pl.UINT8, pl.Mem.Vec],
    token: pl.Scalar[pl.INDEX],
    key_offset: pl.Scalar[pl.INDEX],
    raw_offset: pl.Scalar[pl.INDEX],
    row_bytes: pl.constexpr,
):
    """Gather one 32-key half with the original strided DMA coalescing."""
    raw_half = pl.tile.slice(raw, [SPARSE_GATHER_ROW_TILE, WINDOW_CACHE_BYTES], [raw_offset, 0])
    first = pl.tensor.read(indices, [token, key_offset])
    second = pl.tensor.read(indices, [token, key_offset + 1])
    step = pl.cast(second, pl.INDEX) - pl.cast(first, pl.INDEX)
    strided = first >= 0 and step > 0
    i = pl.cast(2, pl.INDEX)
    while i < 32 and strided:
        index = pl.tensor.read(indices, [token, key_offset + i])
        strided = pl.cast(index, pl.INDEX) == pl.cast(first, pl.INDEX) + i * step
        i = i + 1
    if strided:
        source = pl.tensor.view(
            cache, [32, row_bytes], offsets=[pl.cast(first, pl.INDEX), 0], steps=[step, 1]
        )
        _run = pl.tile.gather_row(raw_half, source, [0, 0], [0, 0], [32, row_bytes])
    else:
        for row in pl.range(0, 32, 2):
            a = pl.tensor.read(indices, [token, key_offset + row])
            b = pl.tensor.read(indices, [token, key_offset + row + 1])
            lo = pl.min(a, b)
            hi = pl.max(a, b)
            if lo >= 0 and hi > lo:
                source_pair = pl.tensor.view(
                    cache,
                    [2, row_bytes],
                    offsets=[pl.cast(lo, pl.INDEX), 0],
                    steps=[pl.cast(hi - lo, pl.INDEX), 1],
                )
                raw_pair = pl.tile.slice(raw_half, [2, WINDOW_CACHE_BYTES], [row, 0])
                _pair = pl.tile.gather_row(raw_pair, source_pair, [0, 0], [0, 0], [2, row_bytes])
            else:
                if a >= 0:
                    raw_a = pl.tile.slice(raw_half, [1, WINDOW_CACHE_BYTES], [row, 0])
                    _a = pl.tile.gather_row(raw_a, cache, [0, 0], [pl.cast(a, pl.INDEX), 0], [1, row_bytes])
                if b >= 0:
                    raw_b = pl.tile.slice(raw_half, [1, WINDOW_CACHE_BYTES], [row + 1, 0])
                    _b = pl.tile.gather_row(raw_b, cache, [0, 0], [pl.cast(b, pl.INDEX), 0], [1, row_bytes])
    return raw


@pl.jit.inline(auto_scope=False)
def _sparse_decode_chunk(
    raw: pl.Tile[[SPARSE_RAW_BUFFER_ROW_TILE, WINDOW_CACHE_BYTES], pl.UINT8, pl.Mem.Vec],
    ids: pl.Tile[[SPARSE_RAW_SLOTS, SPARSE_GATHER_ROW_TILE], pl.INT32, pl.Mem.Vec],
    nz: pl.Tile[
        [SPARSE_RAW_ROW_TILE, HEAD_DIM],
        pl.BF16,
        pl.Mem.Vec,
        pl.TileView(
            blayout=pl.TileLayout.col_major,
            slayout=pl.TileLayout.row_major,
            fractal=512,
            compact=pl.CompactMode.row_plus_one,
        ),
    ],
    key_offset: pl.Scalar[pl.INDEX],
    raw_offset: pl.Scalar[pl.INDEX],
    fp4: pl.constexpr,
):
    """Native packed-cache conversion into the padded NZ transfer tile."""
    if fp4:
        payload = pl.tile.reinterpret_view(raw, pl.FP4E2M1X2)
        scale_base = HEAD_DIM // 4
    else:
        payload = pl.tile.reinterpret_view(pl.tile.reinterpret_view(raw, pl.INT8), pl.FP8E4M3FN)
        scale_base = HEAD_DIM // 2
    scale_flat = pl.tile.reshape(
        pl.tile.reinterpret_view(raw, pl.UINT16), [SPARSE_RAW_BUFFER_ROW_TILE * WINDOW_CACHE_BYTES // 2]
    )
    id_words = pl.tile.reshape(pl.tile.reinterpret_view(ids, pl.UINT16), [SPARSE_RAW_BUFFER_ROW_TILE * 2])
    with pl.reg_scope(auto_sync=False):
        full = pl.reg.full_mask(lanes=128)
        positions = pl.reg.index_gen(0, lanes=128, dtype=pl.UINT16)
        if fp4:
            group_indices = pl.reg.shift_rights(positions, 4, full)
        else:
            group_indices = pl.reg.shift_rights(positions, 5, full)
        for row in pl.hardware_loop(SPARSE_RAW_ROW_TILE):
            sign_word = pl.reg.load(id_words, (key_offset + row) * 2 + 1, lanes=1)
            sign_words = pl.reg.broadcast(sign_word, lanes=128, dtype=pl.UINT16)
            valid = pl.reg.compares(sign_words, 0x8000, full, predicate="lt")
            source = (raw_offset + row) * WINDOW_CACHE_BYTES
            scale = (raw_offset + row) * (WINDOW_CACHE_BYTES // 2) + scale_base
            if fp4:
                # One aligned load covers all 32 scale words; vselr expands
                # the four groups of eight scales entirely in registers.
                scale_codes = pl.reg.load(scale_flat, scale, lanes=128)
                for chunk in pl.unroll(4):
                    destination = row * 16 + chunk * (SPARSE_RAW_ROW_TILE + 1) * 128
                    packed = pl.reg.load(payload, source + chunk * 64, lanes=64)
                    values = pl.reg.convert(packed, dtype=pl.BF16)
                    scales = pl.reg.interpret_cast(
                        pl.reg.gather_lanes(
                            scale_codes, pl.reg.adds(group_indices, pl.cast(chunk * 8, pl.UINT16), full)
                        ),
                        dtype=pl.BF16,
                    )
                    scaled = pl.reg.mul(values, scales, valid)
                    _write = pl.reg.store(nz, destination, scaled, full, block_stride=SPARSE_RAW_ROW_TILE + 1)
            else:
                # The FP8 scales occupy the last 16 words of the raw row.
                # Load the aligned 128-word window ending at the row boundary.
                scale_codes_fp8 = pl.reg.load(scale_flat, scale - 112, lanes=128)
                for chunk in pl.hardware_loop(4):
                    destination = row * 16 + chunk * (SPARSE_RAW_ROW_TILE + 1) * 128
                    encoded = pl.reg.load(payload, source + chunk * 128, lanes=128)
                    widened = pl.reg.convert(encoded, dtype=pl.FP32)
                    # Keep both physical FP32 registers in one logical value so
                    # PTOAS can combine their BF16 conversions before the NZ store.
                    values = pl.reg.convert(widened, dtype=pl.BF16, rounding="R", saturate=False)
                    scales = pl.reg.interpret_cast(
                        pl.reg.gather_lanes(
                            scale_codes_fp8,
                            pl.reg.adds(group_indices, pl.cast(112 + chunk * 4, pl.UINT16), full),
                        ),
                        dtype=pl.BF16,
                    )
                    scaled = pl.reg.mul(values, scales, valid)
                    _write = pl.reg.store(nz, destination, scaled, full, block_stride=SPARSE_RAW_ROW_TILE + 1)
    return nz


@pl.jit.inline(auto_scope=False)
def _sparse_online_softmax(
    score: pl.Tile[[SPARSE_LANE_HEAD_TILE, SPARSE_PART_TILE], pl.FP32, pl.Mem.Vec],
    ids: pl.Tile[[1, SPARSE_PART_TILE], pl.INT32, pl.Mem.Vec],
    old_max: pl.Tile[[2, SPARSE_LANE_HEAD_TILE], pl.FP32, pl.Mem.Vec],
    old_den: pl.Tile[[2, SPARSE_LANE_HEAD_TILE], pl.FP32, pl.Mem.Vec],
    correction: pl.Tile[[2, SPARSE_LANE_HEAD_TILE], pl.FP32, pl.Mem.Vec],
    state_slot: pl.Scalar[pl.INDEX],
    alpha_slot: pl.Scalar[pl.INDEX],
):
    """Two register passes of the online softmax, with the original BF16 P boundary."""
    weights: pl.Tile[
        [SPARSE_LANE_HEAD_TILE, SPARSE_PART_TILE],
        pl.BF16,
        pl.Mem.Vec,
        pl.TileView(
            blayout=pl.TileLayout.col_major,
            slayout=pl.TileLayout.row_major,
            fractal=512,
            compact=pl.CompactMode.row_plus_one,
        ),
    ] = pl.tile.create([SPARSE_LANE_HEAD_TILE, SPARSE_PART_TILE], pl.BF16, target_memory=pl.Mem.Vec)
    maximum = old_max
    denominator = old_den
    ids_flat = pl.tile.reshape(ids, [SPARSE_PART_TILE])
    scores = pl.tile.reshape(score, [SPARSE_LANE_HEAD_TILE * SPARSE_PART_TILE])
    max_flat = pl.tile.reshape(maximum, [2 * SPARSE_LANE_HEAD_TILE])
    den_flat = pl.tile.reshape(denominator, [2 * SPARSE_LANE_HEAD_TILE])
    alpha_flat = pl.tile.reshape(correction, [2 * SPARSE_LANE_HEAD_TILE])
    prior_max = pl.tile.reshape(old_max, [2 * SPARSE_LANE_HEAD_TILE])
    prior_den = pl.tile.reshape(old_den, [2 * SPARSE_LANE_HEAD_TILE])
    with pl.reg_scope(auto_sync=False):
        # One selected state window; PTOAS folds this single-iteration loop.
        for state_window in pl.hardware_loop(1):
            state_offset = state_slot * SPARSE_LANE_HEAD_TILE
            full = pl.reg.full_mask(lanes=SPARSE_PART_TILE)
            heads = pl.reg.full_mask(lanes=SPARSE_LANE_HEAD_TILE)
            valid = pl.reg.compares(pl.reg.load(ids_flat, 0, lanes=SPARSE_PART_TILE), 0, full, predicate="ge")
            invalid = pl.reg.broadcast(-1e30, lanes=SPARSE_PART_TILE, dtype=pl.FP32)
            old_m = pl.reg.load(prior_max, state_offset, lanes=SPARSE_LANE_HEAD_TILE)
            old_l = pl.reg.load(prior_den, state_offset, lanes=SPARSE_LANE_HEAD_TILE)
            pl.reg.mem_bar("VLD_VST")
            for row in pl.hardware_loop(SPARSE_LANE_HEAD_TILE):
                value = pl.reg.muls(
                    pl.reg.load(scores, row * SPARSE_PART_TILE, lanes=SPARSE_PART_TILE), SCALE, full
                )
                value = pl.reg.select(valid, value, invalid)
                row_max = pl.reg.reduce_max(value, full)
                old = pl.reg.load(prior_max, state_offset + row, lanes=1)
                next_max = pl.reg.maximum(row_max, old, pl.reg.full_mask(lanes=1))
                _write_max = pl.reg.store(max_flat, state_offset + row, next_max)
            pl.reg.mem_bar("VST_VLD")
            next_m = pl.reg.load(max_flat, state_offset, lanes=SPARSE_LANE_HEAD_TILE)
            alpha = pl.reg.expdif(old_m, next_m, heads)
            _write_alpha = pl.reg.store(alpha_flat, alpha_slot * SPARSE_LANE_HEAD_TILE, alpha)
            for row in pl.hardware_loop(SPARSE_LANE_HEAD_TILE):
                value = pl.reg.muls(
                    pl.reg.load(scores, row * SPARSE_PART_TILE, lanes=SPARSE_PART_TILE), SCALE, full
                )
                mx = pl.reg.broadcast(
                    pl.reg.load(max_flat, state_offset + row, lanes=1), lanes=SPARSE_PART_TILE, dtype=pl.FP32
                )
                probability = pl.reg.expdif(value, mx, valid)
                tile_sum = pl.reg.reduce_sum(probability, full, reassoc=True)
                _write_den = pl.reg.store(den_flat, state_offset + row, tile_sum)
                bf = pl.reg.convert(probability, dtype=pl.BF16, rounding="R", saturate=False)
                _write_weight = pl.reg.store(weights, row * 16, bf, full, block_stride=SPARSE_LANE_HEAD_TILE + 1)
            pl.reg.mem_bar("VST_VLD")
            new_l = pl.reg.load(den_flat, state_offset, lanes=SPARSE_LANE_HEAD_TILE)
            total = pl.reg.add(pl.reg.mul(old_l, alpha, heads), new_l, heads)
            _total = pl.reg.store(den_flat, state_offset, total, heads)
            pl.reg.mem_bar("VST_VLD")
    return weights


@pl.jit.inline(auto_scope=False)
def _sparse_normalize(
    maximum: pl.Tile[[2, SPARSE_LANE_HEAD_TILE], pl.FP32, pl.Mem.Vec],
    denominator: pl.Tile[[2, SPARSE_LANE_HEAD_TILE], pl.FP32, pl.Mem.Vec],
    sink: pl.Tile[[1, SPARSE_LANE_HEAD_TILE], pl.FP32, pl.Mem.Vec],
    multiplier: pl.Tile[[1, SPARSE_LANE_HEAD_TILE], pl.FP32, pl.Mem.Vec],
    state_slot: pl.Scalar[pl.INDEX],
):
    mf = pl.tile.reshape(maximum, [2 * SPARSE_LANE_HEAD_TILE])
    df = pl.tile.reshape(denominator, [2 * SPARSE_LANE_HEAD_TILE])
    sf = pl.tile.reshape(sink, [SPARSE_LANE_HEAD_TILE])
    nf = pl.tile.reshape(multiplier, [SPARSE_LANE_HEAD_TILE])
    with pl.reg_scope(auto_sync=False):
        # One selected state window; PTOAS folds this single-iteration loop.
        for state_window in pl.hardware_loop(1):
            state_offset = state_slot * SPARSE_LANE_HEAD_TILE
            mask = pl.reg.full_mask(lanes=SPARSE_LANE_HEAD_TILE)
            m = pl.reg.load(mf, state_offset, lanes=SPARSE_LANE_HEAD_TILE)
            d = pl.reg.load(df, state_offset, lanes=SPARSE_LANE_HEAD_TILE)
            s = pl.reg.load(sf, 0, lanes=SPARSE_LANE_HEAD_TILE)
            highest = pl.reg.maximum(m, s, mask)
            corr = pl.reg.expdif(m, highest, mask)
            d = pl.reg.mul(d, corr, mask)
            s = pl.reg.expdif(s, highest, mask)
            denom = pl.reg.add(d, s, mask)
            norm = pl.reg.div(corr, denom, mask)
            _write = pl.reg.store(nf, 0, norm, mask)
            pl.reg.mem_bar("VST_VLD")
    return multiplier


@pl.jit.inline(auto_scope=False)
def _sparse_store_partial(
    value: pl.Tile[[SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, pl.Mem.Vec],
    partial: pl.Tensor,
    maximum: pl.Tile[[1, SPARSE_LANE_HEAD_TILE], pl.FP32, pl.Mem.Vec],
    denominator: pl.Tile[[1, SPARSE_LANE_HEAD_TILE], pl.FP32, pl.Mem.Vec],
    stats: pl.Tensor,
    partial_slot: pl.Scalar[pl.INDEX],
    lane: pl.Scalar[pl.INDEX],
    row: pl.Scalar[pl.INDEX],
    col: pl.constexpr,
    channel: pl.constexpr,
    whole_queries: pl.constexpr,
):
    if not whole_queries:
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, channel)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, channel)
        pl.tile.store(value, [row, col], partial)
        if channel == 0:
            pl.tile.store(maximum, [2 * partial_slot, lane * SPARSE_LANE_HEAD_TILE], stats)
            pl.tile.store(denominator, [2 * partial_slot + 1, lane * SPARSE_LANE_HEAD_TILE], stats)
        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, channel)
        pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, channel)


@pl.jit.inline(auto_scope=False)
def _sparse_prefetch_angles(
    angles: pl.Tile[[2, 64], pl.FP32, pl.Mem.Vec],
    rope_cos: pl.Tensor,
    rope_sin: pl.Tensor,
    token: pl.Scalar[pl.INDEX],
):
    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 7)
    pl.tile.gather_row(angles, rope_cos, [0, 0], [token, 0], [1, 32])
    pl.tile.gather_row(angles, rope_sin, [1, 0], [token, 0], [1, 32])
    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 7)


@pl.jit.inline(auto_scope=False)
def _sparse_emit_mxfp8(
    panel: pl.Tile[[SPARSE_MX_HEAD_TILE, SPARSE_PV_COL_TILE], pl.BF16, pl.Mem.Vec],
    result: pl.Tile[[2 * SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.BF16, pl.Mem.Vec],
    output: pl.Tensor,
    scales: pl.Tensor,
    angles: pl.Tile[[2, 64], pl.FP32, pl.Mem.Vec],
    row_start: pl.Scalar[pl.INDEX],
    col_start: pl.Scalar[pl.INDEX],
):
    """Store one normalized head half and its eight MX scale bytes per head."""
    token = row_start // LOCAL_H
    head = row_start % LOCAL_H
    src = pl.tile.reshape(panel, [SPARSE_MX_HEAD_TILE * SPARSE_PV_COL_TILE])
    if col_start != 0:
        cos_flat = pl.tile.reshape(pl.tile.slice(angles, [1, 64], [0, 0]), [64])
        sin_flat = pl.tile.reshape(pl.tile.slice(angles, [1, 64], [1, 0]), [64])
        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 7)
        with pl.reg_scope(auto_sync=False):
            lower = pl.reg.active_mask(32, lanes=64)
            c = pl.reg.load(cos_flat, 0, lanes=64)
            s = pl.reg.load(sin_flat, 0, lanes=64)
            for row in pl.hardware_loop(SPARSE_MX_HEAD_TILE):
                offset = row * SPARSE_PV_COL_TILE + SPARSE_PV_COL_TILE - 64
                value = pl.reg.convert(pl.reg.load(src, offset, lanes=64), dtype=pl.FP32)
                even, odd = pl.reg.dintlv(value, value)
                real = pl.reg.add(pl.reg.mul(even, c, lower), pl.reg.mul(odd, s, lower), lower)
                imag = pl.reg.sub(pl.reg.mul(odd, c, lower), pl.reg.mul(even, s, lower), lower)
                rotated, _unused = pl.reg.intlv(real, imag)
                _rotated = pl.reg.store(src, offset, pl.reg.convert(rotated, dtype=pl.BF16, rounding="R", saturate=False))
            pl.reg.mem_bar("VST_VLD")
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 7)
    maximum = pl.tile.slice(result, [1, SPARSE_MX_HEAD_TILE * 8], [SPARSE_LANE_HEAD_TILE, 0])
    reciprocal = pl.tile.slice(result, [1, SPARSE_MX_HEAD_TILE * 8], [SPARSE_LANE_HEAD_TILE + 1, 0])
    payload, exponents = pl.tile.quant_mx_raw(panel, maximum, reciprocal, group_axis=1)
    words = pl.reinterpret_view(payload, pl.UINT32, shape=[SPARSE_MX_HEAD_TILE * SPARSE_PV_COL_TILE // 4])
    code_words = pl.reinterpret_view(exponents, pl.UINT32, shape=[SPARSE_MX_HEAD_TILE * 2])
    with pl.reg_scope(auto_sync=False):
        pl.reg.mem_bar("VST_VLD")
        full = pl.reg.full_mask(lanes=64)
        lower_codes = pl.reg.active_mask(32, lanes=64)
        lanes = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
        index = pl.reg.bitwise_and(pl.reg.shift_rights(lanes, 3, full), pl.reg.broadcast(3, lanes=64, dtype=pl.UINT32), full)
        shifts = pl.reg.shift_lefts(index, 3, full)
        byte_mask = pl.reg.broadcast(0xff, lanes=64, dtype=pl.UINT32)
        keep = pl.reg.broadcast(0xffffffff, lanes=64, dtype=pl.UINT32)
        sign = pl.reg.broadcast(0x80808080, lanes=64, dtype=pl.UINT32)
        for code_row in pl.hardware_loop(SPARSE_MX_HEAD_TILE):
            low = pl.reg.broadcast(pl.reg.load(code_words, code_row * 2, lanes=1), lanes=64, dtype=pl.UINT32)
            high = pl.reg.broadcast(pl.reg.load(code_words, code_row * 2 + 1, lanes=1), lanes=64, dtype=pl.UINT32)
            code = pl.reg.bitwise_and(pl.reg.shift_right(pl.reg.select(lower_codes, low, high), shifts, full), byte_mask, full)
            nonzero = pl.reg.compares(code, 0, full, predicate="ne")
            values = pl.reg.load(words, code_row * 64, lanes=64)
            _cleared = pl.reg.store(words, code_row * 64, pl.reg.bitwise_and(values, pl.reg.select(nonzero, keep, sign), full))
    data = pl.tile.reinterpret_view(payload, pl.FP8E4M3FN)
    codes = pl.tile.reinterpret_view(exponents, pl.FP8E8M0)
    pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
    pl.tile.store(data, [row_start, col_start], output)
    pl.tile.store(codes, [token, (col_start // SPARSE_PV_COL_TILE * LOCAL_H + head) * 8], scales)
    pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
    pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)


@pl.jit.inline(auto_scope=False)
def _sparse_store_finished(
    result: pl.Tile[[2 * SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.BF16, pl.Mem.Vec],
    output: pl.Tensor,
    scales: pl.Tensor,
    angles: pl.Tile[[2, 64], pl.FP32, pl.Mem.Vec],
    row_start: pl.Scalar[pl.INDEX],
    col_start: pl.Scalar[pl.INDEX],
    fused: pl.constexpr,
):
    if fused:
        for half in pl.unroll(SPARSE_LANE_HEAD_TILE // SPARSE_MX_HEAD_TILE):
            row = half * SPARSE_MX_HEAD_TILE
            panel = pl.tile.slice(result, [SPARSE_MX_HEAD_TILE, SPARSE_PV_COL_TILE], [row, 0])
            _sparse_emit_mxfp8(panel, result, output, scales, angles, row_start + row, col_start)
    else:
        active = pl.tile.set_validshape(result, SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
        pl.tile.store(active, [row_start, col_start], output)
        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
        pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)


@pl.jit.inline(auto_scope=False)
def _sparse_finish_first(
    accumulator: pl.Tile[[SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, pl.Mem.Vec],
    norm: pl.Tile[[1, SPARSE_LANE_HEAD_TILE], pl.FP32, pl.Mem.Vec],
    result: pl.Tile[[2 * SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.BF16, pl.Mem.Vec],
    output: pl.Tensor,
    row_start: pl.Scalar[pl.INDEX],
    col_start: pl.constexpr,
    channel: pl.constexpr,
    scales: pl.Tensor,
    angles: pl.Tile[[2, 64], pl.FP32, pl.Mem.Vec],
    fused: pl.constexpr,
):
    """A window-only compact query has no previous PV to merge."""
    acc = pl.tile.reshape(accumulator, [SPARSE_LANE_HEAD_TILE * SPARSE_PV_COL_TILE])
    nf = pl.tile.reshape(norm, [SPARSE_LANE_HEAD_TILE])
    rf = pl.tile.reshape(result, [2 * SPARSE_LANE_HEAD_TILE * SPARSE_PV_COL_TILE])
    with pl.reg_scope(auto_sync=False):
        full = pl.reg.full_mask(lanes=128)
        for row in pl.hardware_loop(SPARSE_LANE_HEAD_TILE):
            weight = pl.reg.broadcast(pl.reg.load(nf, row, lanes=1), lanes=128, dtype=pl.FP32)
            for col in pl.hardware_loop(2):
                offset = row * SPARSE_PV_COL_TILE + col * 128
                value = pl.reg.mul(pl.reg.load(acc, offset, lanes=128), weight, full)
                converted = pl.reg.convert(value, dtype=pl.BF16, rounding="R", saturate=False)
                _write = pl.reg.store(rf, offset, converted)
        pl.reg.mem_bar("VST_VLD")
    _sparse_store_finished(result, output, scales, angles, row_start, col_start, fused)


@pl.jit.inline(auto_scope=False)
def _sparse_update_channel(
    current: pl.Tile[[SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, pl.Mem.Vec],
    previous: pl.Tile[[SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, pl.Mem.Vec],
    alpha: pl.Tile[[2, SPARSE_LANE_HEAD_TILE], pl.FP32, pl.Mem.Vec],
    alpha_slot: pl.Scalar[pl.INDEX],
    norm: pl.Tile[[1, SPARSE_LANE_HEAD_TILE], pl.FP32, pl.Mem.Vec],
    result: pl.Tile[[2 * SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.BF16, pl.Mem.Vec],
    output: pl.Tensor,
    partial: pl.Tensor,
    maximum: pl.Tile[[1, SPARSE_LANE_HEAD_TILE], pl.FP32, pl.Mem.Vec],
    denominator: pl.Tile[[1, SPARSE_LANE_HEAD_TILE], pl.FP32, pl.Mem.Vec],
    stats: pl.Tensor,
    partial_slot: pl.Scalar[pl.INDEX],
    lane: pl.Scalar[pl.INDEX],
    row_start: pl.Scalar[pl.INDEX],
    partial_row: pl.Scalar[pl.INDEX],
    col_start: pl.constexpr,
    last: pl.Scalar[pl.BOOL],
    channel: pl.constexpr,
    scales: pl.Tensor,
    angles: pl.Tile[[2, 64], pl.FP32, pl.Mem.Vec],
    fused: pl.constexpr,
    whole_queries: pl.constexpr,
):
    """Online PV accumulation and final sink normalization in a single VF."""
    pl.system.wait_intra_block(SPARSE_FLAG_PV_READY + channel, pipe=pl.PipeType.V)
    pl.tile.mark_remote_written(current)
    curr = pl.tile.reshape(current, [SPARSE_LANE_HEAD_TILE * SPARSE_PV_COL_TILE])
    prev = pl.tile.reshape(previous, [SPARSE_LANE_HEAD_TILE * SPARSE_PV_COL_TILE])
    af = pl.tile.reshape(alpha, [2 * SPARSE_LANE_HEAD_TILE])
    nf = pl.tile.reshape(norm, [SPARSE_LANE_HEAD_TILE])
    if last and (whole_queries or partial_row < 0):
        rf = pl.tile.reshape(result, [2 * SPARSE_LANE_HEAD_TILE * SPARSE_PV_COL_TILE])
        with pl.reg_scope(auto_sync=False):
            all32 = pl.reg.full_mask(lanes=128)
            for row in pl.hardware_loop(SPARSE_LANE_HEAD_TILE):
                norm_reg = pl.reg.broadcast(pl.reg.load(nf, row, lanes=1), lanes=128, dtype=pl.FP32)
                corr = pl.reg.broadcast(
                    pl.reg.load(af, alpha_slot * SPARSE_LANE_HEAD_TILE + row, lanes=1), lanes=128, dtype=pl.FP32
                )
                for col in pl.hardware_loop(2):
                    offset = row * SPARSE_PV_COL_TILE + col * 128
                    value = pl.reg.load(curr, offset, lanes=128)
                    old = pl.reg.load(prev, offset, lanes=128)
                    value = pl.reg.add(pl.reg.mul(old, corr, all32), value, all32)
                    value = pl.reg.mul(value, norm_reg, all32)
                    converted = pl.reg.convert(value, dtype=pl.BF16, rounding="R", saturate=False)
                    _write = pl.reg.store(rf, offset, converted)
            pl.reg.mem_bar("VST_VLD")
        _sparse_store_finished(result, output, scales, angles, row_start, col_start, fused)
    else:
        with pl.reg_scope(auto_sync=False):
            acc_all32 = pl.reg.full_mask(lanes=128)
            for acc_row in pl.hardware_loop(SPARSE_LANE_HEAD_TILE):
                acc_corr = pl.reg.broadcast(
                    pl.reg.load(af, alpha_slot * SPARSE_LANE_HEAD_TILE + acc_row, lanes=1),
                    lanes=128,
                    dtype=pl.FP32,
                )
                for acc_col in pl.hardware_loop(2):
                    acc_offset = acc_row * SPARSE_PV_COL_TILE + acc_col * 128
                    acc_value = pl.reg.load(curr, acc_offset, lanes=128)
                    acc_old = pl.reg.load(prev, acc_offset, lanes=128)
                    acc_value = pl.reg.add(pl.reg.mul(acc_old, acc_corr, acc_all32), acc_value, acc_all32)
                    _write_acc = pl.reg.store(prev, acc_offset, acc_value)
            pl.reg.mem_bar("VST_VLD")
        if last:
            _sparse_store_partial(
                previous,
                partial,
                maximum,
                denominator,
                stats,
                partial_slot,
                lane,
                partial_row,
                col_start,
                channel, whole_queries,
            )
    pl.system.set_intra_block(SPARSE_FLAG_PV_FREE + channel, pipe=pl.PipeType.V)
    return previous


@pl.jit.inline(auto_scope=False)
def _sparse_merge_panel(
    partial: pl.Tensor,
    output: pl.Tensor,
    left: pl.Tile[[SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, pl.Mem.Vec],
    right: pl.Tile[[SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, pl.Mem.Vec],
    accum_lo: pl.Tile[[SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, pl.Mem.Vec],
    accum_hi: pl.Tile[[SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, pl.Mem.Vec],
    result: pl.Tile[[2 * SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.BF16, pl.Mem.Vec],
    wlf: pl.Tile[[SPARSE_LANE_HEAD_TILE], pl.FP32, pl.Mem.Vec],
    wrf: pl.Tile[[SPARSE_LANE_HEAD_TILE], pl.FP32, pl.Mem.Vec],
    head: pl.Scalar[pl.INDEX],
    left_slot: pl.Scalar[pl.INDEX],
    right_slot: pl.Scalar[pl.INDEX],
    cut: pl.Scalar[pl.INDEX],
    parts: pl.constexpr,
    panel: pl.Scalar[pl.INDEX],
    scales: pl.Tensor,
    angles: pl.Tile[[2, 64], pl.FP32, pl.Mem.Vec],
    fused: pl.constexpr,
):
    col = panel * SPARSE_PV_COL_TILE
    if fused:
        # The final fragment in this interval remains in its accumulated PV mailbox.
        if panel == 0:
            lf = pl.tile.reshape(accum_lo, [SPARSE_LANE_HEAD_TILE * SPARSE_PV_COL_TILE])
        else:
            lf = pl.tile.reshape(accum_hi, [SPARSE_LANE_HEAD_TILE * SPARSE_PV_COL_TILE])
    else:
        loaded_left = pl.tile.gather_row(
            left, partial, [0, 0], [left_slot * LOCAL_H + head, col], [SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE]
        )
        lf = pl.tile.reshape(loaded_left, [SPARSE_LANE_HEAD_TILE * SPARSE_PV_COL_TILE])
    loaded_right = pl.tile.gather_row(
        right, partial, [0, 0], [right_slot * LOCAL_H + head, col], [SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE]
    )
    rf = pl.tile.reshape(loaded_right, [SPARSE_LANE_HEAD_TILE * SPARSE_PV_COL_TILE])
    res = pl.tile.reshape(result, [2 * SPARSE_LANE_HEAD_TILE * SPARSE_PV_COL_TILE])
    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
    with pl.reg_scope(auto_sync=False):
        full = pl.reg.full_mask(lanes=64)
        for row in pl.hardware_loop(SPARSE_LANE_HEAD_TILE):
            wa = pl.reg.broadcast(pl.reg.load(wlf, row, lanes=1), lanes=64, dtype=pl.FP32)
            wb = pl.reg.broadcast(pl.reg.load(wrf, row, lanes=1), lanes=64, dtype=pl.FP32)
            for chunk in pl.hardware_loop(SPARSE_PV_COL_TILE // 64):
                offset = row * SPARSE_PV_COL_TILE + chunk * 64
                va = pl.reg.mul(pl.reg.load(lf, offset, lanes=64), wa, full)
                vb = pl.reg.mul(pl.reg.load(rf, offset, lanes=64), wb, full)
                value = pl.reg.add(va, vb, full)
                _write = pl.reg.store(
                    res, offset, pl.reg.convert(value, dtype=pl.BF16, rounding="R", saturate=False)
                )
        pl.reg.mem_bar("VST_VLD")
    _sparse_store_finished(result, output, scales, angles, cut // parts * LOCAL_H + head, col, fused)
    pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 0)
    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 0)


@pl.jit.inline(auto_scope=False)
def _sparse_merge_boundary(
    partial: pl.Tensor[[SPARSE_PARTIAL_ROWS_DYN, HEAD_DIM], pl.FP32],
    stats: pl.Tensor[[SPARSE_STATS_ROWS_DYN, LOCAL_H], pl.FP32],
    sink: pl.Tensor[[1, LOCAL_H], pl.FP32],
    output: pl.Tensor,
    left: pl.Tile[[SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, pl.Mem.Vec],
    right: pl.Tile[[SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, pl.Mem.Vec],
    accum_lo: pl.Tile[[SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, pl.Mem.Vec],
    accum_hi: pl.Tile[[SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, pl.Mem.Vec],
    result: pl.Tile[[2 * SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.BF16, pl.Mem.Vec],
    boundary: pl.Scalar[pl.INDEX],
    head: pl.Scalar[pl.INDEX],
    cut: pl.Scalar[pl.INDEX],
    parts: pl.constexpr,
    scales: pl.Tensor,
    angles: pl.Tile[[2, 64], pl.FP32, pl.Mem.Vec],
    rope_cos: pl.Tensor,
    rope_sin: pl.Tensor,
    fused: pl.constexpr,
):
    """Merge adjacent balanced intervals and include the sink exactly once."""
    left_slot = 2 * boundary - 1
    right_slot = 2 * boundary
    if fused:
        _sparse_prefetch_angles(angles, rope_cos, rope_sin, cut // parts)
    ml = pl.tile.load(stats, [2 * left_slot, head], [1, SPARSE_LANE_HEAD_TILE], target_memory=pl.Mem.Vec)
    ll = pl.tile.load(stats, [2 * left_slot + 1, head], [1, SPARSE_LANE_HEAD_TILE], target_memory=pl.Mem.Vec)
    mr = pl.tile.load(stats, [2 * right_slot, head], [1, SPARSE_LANE_HEAD_TILE], target_memory=pl.Mem.Vec)
    lr = pl.tile.load(stats, [2 * right_slot + 1, head], [1, SPARSE_LANE_HEAD_TILE], target_memory=pl.Mem.Vec)
    sk = pl.tile.load(sink, [0, head], [1, SPARSE_LANE_HEAD_TILE], target_memory=pl.Mem.Vec)
    wl = pl.tile.create([1, SPARSE_LANE_HEAD_TILE], pl.FP32, target_memory=pl.Mem.Vec)
    wr = pl.tile.create([1, SPARSE_LANE_HEAD_TILE], pl.FP32, target_memory=pl.Mem.Vec)
    mlf = pl.tile.reshape(ml, [SPARSE_LANE_HEAD_TILE])
    llf = pl.tile.reshape(ll, [SPARSE_LANE_HEAD_TILE])
    mrf = pl.tile.reshape(mr, [SPARSE_LANE_HEAD_TILE])
    lrf = pl.tile.reshape(lr, [SPARSE_LANE_HEAD_TILE])
    skf = pl.tile.reshape(sk, [SPARSE_LANE_HEAD_TILE])
    wlf = pl.tile.reshape(wl, [SPARSE_LANE_HEAD_TILE])
    wrf = pl.tile.reshape(wr, [SPARSE_LANE_HEAD_TILE])
    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
    with pl.reg_scope(auto_sync=False):
        heads = pl.reg.full_mask(lanes=SPARSE_LANE_HEAD_TILE)
        m0 = pl.reg.load(mlf, 0, lanes=SPARSE_LANE_HEAD_TILE)
        m1 = pl.reg.load(mrf, 0, lanes=SPARSE_LANE_HEAD_TILE)
        l0 = pl.reg.load(llf, 0, lanes=SPARSE_LANE_HEAD_TILE)
        l1 = pl.reg.load(lrf, 0, lanes=SPARSE_LANE_HEAD_TILE)
        sink_reg = pl.reg.load(skf, 0, lanes=SPARSE_LANE_HEAD_TILE)
        maximum = pl.reg.maximum(pl.reg.maximum(m0, m1, heads), sink_reg, heads)
        a = pl.reg.expdif(m0, maximum, heads)
        b = pl.reg.expdif(m1, maximum, heads)
        den = pl.reg.add(pl.reg.mul(l0, a, heads), pl.reg.mul(l1, b, heads), heads)
        den = pl.reg.add(den, pl.reg.expdif(sink_reg, maximum, heads), heads)
        _left = pl.reg.store(wlf, 0, pl.reg.div(a, den, heads))
        _right = pl.reg.store(wrf, 0, pl.reg.div(b, den, heads))
        pl.reg.mem_bar("VST_VLD")
    if fused:
        for panel in pl.unroll(2):
            _sparse_merge_panel(
                partial, output, left, right, accum_lo, accum_hi, result, wlf, wrf,
                head, left_slot, right_slot, cut, parts, panel, scales, angles, fused,
            )
    else:
        for panel in pl.range(2):
            _sparse_merge_panel(
                partial, output, left, right, accum_lo, accum_hi, result, wlf, wrf,
                head, left_slot, right_slot, cut, parts, panel, scales, angles, fused,
            )
    return output


@pl.jit.inline(auto_scope=False)
def _sparse_gather_half(
    window: pl.Tensor,
    compressed: pl.Tensor,
    window_indices: pl.Tensor,
    compressed_indices: pl.Tensor,
    raw: pl.Tile[[SPARSE_RAW_BUFFER_ROW_TILE, WINDOW_CACHE_BYTES], pl.UINT8, pl.Mem.Vec],
    ids: pl.Tile[[SPARSE_RAW_SLOTS, SPARSE_GATHER_ROW_TILE], pl.INT32, pl.Mem.Vec],
    ordinal: pl.Scalar[pl.INDEX],
    token: pl.Scalar[pl.INDEX],
    part: pl.Scalar[pl.INDEX],
    half: pl.Scalar[pl.INDEX],
    lane: pl.Scalar[pl.INDEX],
):
    slot = (ordinal * 2 + half) % SPARSE_RAW_SLOTS
    event = SPARSE_EV_RAW_BASE + slot
    col = half * 64 + lane * SPARSE_GATHER_ROW_TILE
    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, event)
    if part == 0:
        _ids_w = pl.tile.gather_row(ids, window_indices, [slot, 0], [token, col], [1, SPARSE_GATHER_ROW_TILE])
        _raw_w = _sparse_gather_raw(
            window, window_indices, raw, token, col, slot * SPARSE_GATHER_ROW_TILE, WINDOW_CACHE_BYTES
        )
    else:
        ccol = (part - 1) * SPARSE_PART_TILE + col
        _ids_c = pl.tile.gather_row(
            ids, compressed_indices, [slot, 0], [token, ccol], [1, SPARSE_GATHER_ROW_TILE]
        )
        _raw_c = _sparse_gather_raw(
            compressed,
            compressed_indices,
            raw,
            token,
            ccol,
            slot * SPARSE_GATHER_ROW_TILE,
            COMPRESSED_CACHE_BYTES,
        )
    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, event)


@pl.jit.inline(auto_scope=False)
def _sparse_dequant_half(
    raw: pl.Tile[[SPARSE_RAW_BUFFER_ROW_TILE, WINDOW_CACHE_BYTES], pl.UINT8, pl.Mem.Vec],
    ids: pl.Tile[[SPARSE_RAW_SLOTS, SPARSE_GATHER_ROW_TILE], pl.INT32, pl.Mem.Vec],
    nz_lo: pl.Tile[
        [SPARSE_RAW_ROW_TILE, HEAD_DIM],
        pl.BF16,
        pl.Mem.Vec,
        pl.TileView(
            blayout=pl.TileLayout.col_major,
            slayout=pl.TileLayout.row_major,
            fractal=512,
            compact=pl.CompactMode.row_plus_one,
        ),
    ],
    nz_hi: pl.Tile[
        [SPARSE_RAW_ROW_TILE, HEAD_DIM],
        pl.BF16,
        pl.Mem.Vec,
        pl.TileView(
            blayout=pl.TileLayout.col_major,
            slayout=pl.TileLayout.row_major,
            fractal=512,
            compact=pl.CompactMode.row_plus_one,
        ),
    ],
    kv: pl.Tile[[SPARSE_PART_TILE, HEAD_DIM], pl.BF16, pl.Mem.Mat],
    ordinal: pl.Scalar[pl.INDEX],
    part: pl.Scalar[pl.INDEX],
    half: pl.Scalar[pl.INDEX],
    lane: pl.Scalar[pl.INDEX],
):
    slot = (ordinal * 2 + half) % SPARSE_RAW_SLOTS
    event = SPARSE_EV_RAW_BASE + slot
    raw_offset = slot * SPARSE_GATHER_ROW_TILE
    offset = half * 64 + lane * SPARSE_GATHER_ROW_TILE
    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, event)
    pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, SPARSE_EV_NZ_LO)
    if part == 0:
        _lo_w = _sparse_decode_chunk(raw, ids, nz_lo, raw_offset, raw_offset, False)
    else:
        _lo_c = _sparse_decode_chunk(raw, ids, nz_lo, raw_offset, raw_offset, True)
    pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, SPARSE_EV_NZ_LO)
    pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, SPARSE_EV_NZ_HI)
    if part == 0:
        _hi_w = _sparse_decode_chunk(raw, ids, nz_hi, raw_offset + 16, raw_offset + 16, False)
    else:
        _hi_c = _sparse_decode_chunk(raw, ids, nz_hi, raw_offset + 16, raw_offset + 16, True)
    pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, SPARSE_EV_NZ_HI)
    # Raw payload is retired once both register decodes have consumed it.
    pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, event)
    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, SPARSE_EV_NZ_LO)
    kv = pl.tile.assemble(kv, nz_lo, [offset, 0])
    pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, SPARSE_EV_NZ_LO)
    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, SPARSE_EV_NZ_HI)
    kv = pl.tile.assemble(kv, nz_hi, [offset + 16, 0])
    pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, SPARSE_EV_NZ_HI)
    return kv


@pl.jit.inline(auto_scope=False)
def _sparse_compressed_vector_body(
    window: pl.Tensor[[SPARSE_WINDOW_ROWS_DYN, WINDOW_CACHE_BYTES], pl.UINT8],
    compressed: pl.Tensor[[SPARSE_COMPRESSED_ROWS_DYN, COMPRESSED_CACHE_BYTES], pl.UINT8],
    window_indices: pl.Tensor[[SPARSE_WINDOW_INDEX_ROWS_DYN, WINDOW_KEYS], pl.INT32],
    compressed_indices: pl.Tensor[[SPARSE_COMPRESSED_INDEX_ROWS_DYN, INDEX_TOPK], pl.INT32],
    sink: pl.Tensor[[1, LOCAL_H], pl.FP32],
    output: pl.Tensor,
    partial: pl.InOut[pl.Tensor[[SPARSE_PARTIAL_ROWS_DYN, HEAD_DIM], pl.FP32]],
    stats: pl.InOut[pl.Tensor[[SPARSE_STATS_ROWS_DYN, LOCAL_H], pl.FP32]],
    flags: pl.InOut[pl.Tensor[[SPARSE_READY_ROWS_DYN, 16], pl.INT32]],
    plan: pl.InOut[pl.Tensor[[SPARSE_PLAN_ROWS_DYN, SPARSE_PLAN_PACKET_TILE], pl.INT32]],
    num_tokens: pl.Scalar[pl.INT32],
    balanced: pl.Scalar[pl.INT32],
    parts: pl.constexpr,
    syncall_merge: pl.constexpr,
    compact: pl.constexpr,
    scales: pl.Tensor,
    rope_cos: pl.Tensor,
    rope_sin: pl.Tensor,
    fused: pl.constexpr,
    padded_rows: pl.Scalar[pl.INDEX],
    whole_queries: pl.constexpr,
):
    p: pl.Tile[[LOCAL_H, SPARSE_PART_TILE], pl.BF16, pl.MemRef("compressed_p"), pl.Mem.Mat] = pl.tile.create(
        [LOCAL_H, SPARSE_PART_TILE], pl.BF16, target_memory=pl.Mem.Mat
    )
    score: pl.Tile[
        [SPARSE_LANE_HEAD_TILE, SPARSE_PART_TILE], pl.FP32, pl.MemRef("compressed_score"), pl.Mem.Vec
    ] = pl.tile.create([SPARSE_LANE_HEAD_TILE, SPARSE_PART_TILE], pl.FP32, target_memory=pl.Mem.Vec)
    pv_lo: pl.Tile[
        [SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, pl.MemRef("compressed_pv_lo"), pl.Mem.Vec
    ] = pl.tile.create([SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, target_memory=pl.Mem.Vec)
    pv_hi: pl.Tile[
        [SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, pl.MemRef("compressed_pv_hi"), pl.Mem.Vec
    ] = pl.tile.create([SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, target_memory=pl.Mem.Vec)
    accum_lo: pl.Tile[
        [SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, pl.MemRef("compressed_accum_lo"), pl.Mem.Vec
    ] = pl.tile.create([SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, target_memory=pl.Mem.Vec)
    accum_hi: pl.Tile[
        [SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, pl.MemRef("compressed_accum_hi"), pl.Mem.Vec
    ] = pl.tile.create([SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.FP32, target_memory=pl.Mem.Vec)
    # Narrowing writes behind unread FP32 values in the same peer mailbox.
    result_lo = pl.tile.reshape(
        pl.tile.reinterpret_view(pv_lo, pl.BF16), [2 * SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE]
    )
    result_hi = pl.tile.reshape(
        pl.tile.reinterpret_view(pv_hi, pl.BF16), [2 * SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE]
    )
    if fused:
        angles: pl.Tile[[2, 64], pl.FP32, pl.MemRef("sparse_mx_angles"), pl.Mem.Vec] = pl.tile.full(
            [2, 64], pl.FP32, 0.0
        )
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 7)
    else:
        angles = pl.tile.create([2, 64], pl.FP32, target_memory=pl.Mem.Vec)
    lane = pl.tile.get_subblock_idx()
    worker = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    begin, tiles, token_base, stride, queries = _sparse_work_plan(
        num_tokens, worker, workers, balanced, parts
    )
    max_queries = (pl.cast(num_tokens, pl.INDEX) + workers - 1) // workers
    count_cols = (max_queries + SPARSE_PLAN_PACKET_TILE - 1) // SPARSE_PLAN_PACKET_TILE * SPARSE_PLAN_PACKET_TILE
    code_base = SPARSE_PLAN_HEADER + count_cols
    plan_base = worker * (pl.tensor.dim(plan, 0) // workers)
    planned_tiles = pl.cast(0, pl.INDEX)
    planned_queries = pl.cast(0, pl.INDEX)
    if compact:
        pl.system.cacheinvalid()
        pl.system.fence()
        if pl.tensor.read(compressed_indices, [worker, INDEX_TOPK - 1]) < 0:
            if lane == 0:
                _sparse_plan_build(compressed_indices, plan, worker, workers, plan_base, queries, code_base, parts)
                pl.system.set_intra_block(SPARSE_FLAG_FINISH_ACK, pipe=pl.PipeType.S)
            pl.system.wait_intra_block(SPARSE_FLAG_FINISH_READY, pipe=pl.PipeType.S)
            pl.system.cacheinvalid()
            pl.system.fence()
            planned_tiles = pl.cast(pl.tensor.read(plan, [plan_base, 0]), pl.INDEX)
            planned_queries = pl.cast(pl.tensor.read(plan, [plan_base, 1]), pl.INDEX)
            tiles = planned_tiles + (queries - planned_queries) * parts
    if tiles > 0:
        # Both index tensors are read-only throughout this kernel. Refresh the
        # scalar GM cache once before starting the asynchronous DMA/VF pipeline.
        pl.system.cacheinvalid()
        pl.system.fence()
        pl.system.set_intra_block(SPARSE_FLAG_SCORE_FREE, pipe=pl.PipeType.V)
        pl.system.set_intra_block(SPARSE_FLAG_PV_FREE, pipe=pl.PipeType.V)
        pl.system.set_intra_block(SPARSE_FLAG_PV_FREE + 1, pipe=pl.PipeType.V)
        sink_tile = pl.tile.load(sink, [0, lane * SPARSE_LANE_HEAD_TILE], [1, SPARSE_LANE_HEAD_TILE])
        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, SPARSE_EV_SINK)
        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, SPARSE_EV_SINK)
        maximum = pl.tile.full([2, SPARSE_LANE_HEAD_TILE], pl.FP32, -1e30)
        denominator = pl.tile.full([2, SPARSE_LANE_HEAD_TILE], pl.FP32, 0.0)
        alpha = pl.tile.full([2, SPARSE_LANE_HEAD_TILE], pl.FP32, 0.0)
        norm = pl.tile.full([1, SPARSE_LANE_HEAD_TILE], pl.FP32, 0.0)
        nz_lo: pl.Tile[
            [SPARSE_RAW_ROW_TILE, HEAD_DIM],
            pl.BF16,
            pl.MemRef("sparse_nz_lo"),
            pl.Mem.Vec,
            pl.TileView(
                blayout=pl.TileLayout.col_major,
                slayout=pl.TileLayout.row_major,
                fractal=512,
                compact=pl.CompactMode.row_plus_one,
            ),
        ] = pl.tile.create([SPARSE_RAW_ROW_TILE, HEAD_DIM], pl.BF16, target_memory=pl.Mem.Vec)
        nz_hi: pl.Tile[
            [SPARSE_RAW_ROW_TILE, HEAD_DIM],
            pl.BF16,
            pl.MemRef("sparse_nz_hi"),
            pl.Mem.Vec,
            pl.TileView(
                blayout=pl.TileLayout.col_major,
                slayout=pl.TileLayout.row_major,
                fractal=512,
                compact=pl.CompactMode.row_plus_one,
            ),
        ] = pl.tile.create([SPARSE_RAW_ROW_TILE, HEAD_DIM], pl.BF16, target_memory=pl.Mem.Vec)
        raw = pl.tile.full([SPARSE_RAW_BUFFER_ROW_TILE, WINDOW_CACHE_BYTES], pl.UINT8, 0)
        ids = pl.tile.full([SPARSE_RAW_SLOTS, SPARSE_GATHER_ROW_TILE], pl.INT32, -1)
        sm_ids = pl.tile.full([1, SPARSE_PART_TILE], pl.INT32, -1)
        maximum_flat = pl.tile.reshape(maximum, [2 * SPARSE_LANE_HEAD_TILE])
        denominator_flat = pl.tile.reshape(denominator, [2 * SPARSE_LANE_HEAD_TILE])
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, SPARSE_EV_SOFTMAX_IDS)
        for ev in pl.range(SPARSE_EV_RAW_BASE, SPARSE_EV_RAW_BASE + SPARSE_RAW_SLOTS):
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, ev)
        for ev in pl.range(SPARSE_EV_NZ_LO, SPARSE_EV_P + 1):
            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, ev)
        # Gather t, dequant t-1, softmax t-3 and PV update t-4.
        # Double-buffer query statistics and correction factors, as in the C++ timeline.
        for tick in pl.range(tiles + 4):
            previous_ordinal = pl.max(0, tick - 1)
            _previous_query, previous_part, _previous_last = _sparse_task(
                plan, plan_base, begin, previous_ordinal, tiles, code_base, planned_tiles, planned_queries,
                parts, compact,
            )
            slot = previous_ordinal % SPARSE_KV_SLOTS
            if tick >= 1 and tick - 1 < tiles:
                pl.system.wait_intra_block(
                    pl.cast(slot + SPARSE_FLAG_KV_FREE, pl.INT32), pipe=pl.PipeType.MTE3
                )
            # Prioritize the score mailbox in whole-query workers. Split-query workers
            # first issue raw DMA so the other pipes can overlap its latency.
            for stage in pl.unroll(2):
                if (stage == 1 and whole_queries) or (stage == 0 and not whole_queries):
                    if tick < tiles:
                        gather_query, gather_part, _gather_last = _sparse_task(
                            plan, plan_base, begin, tick, tiles, code_base, planned_tiles, planned_queries, parts, compact,
                        )
                        gather_token = token_base + gather_query * stride
                        _sparse_gather_half(
                            window,
                            compressed,
                            window_indices,
                            compressed_indices,
                            raw,
                            ids,
                            tick,
                            gather_token,
                            gather_part,
                            0,
                            lane,
                        )
                    if tick >= 1 and tick - 1 < tiles:
                        kv_first: pl.Tile[
                            [SPARSE_PART_TILE, HEAD_DIM],
                            pl.BF16,
                            pl.MemRef("compressed_kv", slots=SPARSE_KV_SLOTS)[slot],
                            pl.Mem.Mat,
                        ] = pl.tile.create([SPARSE_PART_TILE, HEAD_DIM], pl.BF16, target_memory=pl.Mem.Mat)
                        _kv_first = _sparse_dequant_half(
                            raw,
                            ids,
                            nz_lo,
                            nz_hi,
                            kv_first,
                            previous_ordinal,
                            previous_part,
                            0,
                            lane,
                        )
                else:
                    if tick >= 3 and tick - 3 < tiles:
                        ordinal = tick - 3
                        softmax_query, softmax_part, _softmax_last = _sparse_task(
                            plan, plan_base, begin, ordinal, tiles, code_base, planned_tiles, planned_queries, parts, compact,
                        )
                        token = token_base + softmax_query * stride
                        state_slot = softmax_query % 2
                        alpha_slot = ordinal % 2
                        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, SPARSE_EV_SOFTMAX_IDS)
                        if softmax_part == 0:
                            _window_sm_ids = pl.tile.gather_row(
                                sm_ids, window_indices, [0, 0], [token, 0], [1, SPARSE_PART_TILE]
                            )
                        else:
                            _compressed_sm_ids = pl.tile.gather_row(
                                sm_ids,
                                compressed_indices,
                                [0, 0],
                                [token, (softmax_part - 1) * SPARSE_PART_TILE],
                                [1, SPARSE_PART_TILE],
                            )
                        if softmax_part == 0 or tick == 3:
                            with pl.reg_scope(auto_sync=False):
                                state_mask = pl.reg.full_mask(lanes=SPARSE_LANE_HEAD_TILE)
                                seed_m = pl.reg.broadcast(-1e30, lanes=SPARSE_LANE_HEAD_TILE, dtype=pl.FP32)
                                seed_l = pl.reg.broadcast(0.0, lanes=SPARSE_LANE_HEAD_TILE, dtype=pl.FP32)
                                for state_window in pl.hardware_loop(1):
                                    _seed_m = pl.reg.store(
                                        maximum_flat,
                                        (state_slot + state_window) * SPARSE_LANE_HEAD_TILE,
                                        seed_m,
                                        state_mask,
                                    )
                                    _seed_l = pl.reg.store(
                                        denominator_flat,
                                        (state_slot + state_window) * SPARSE_LANE_HEAD_TILE,
                                        seed_l,
                                        state_mask,
                                    )
                                pl.reg.mem_bar("VST_VLD")
                        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, SPARSE_EV_SOFTMAX_IDS)
                        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, SPARSE_EV_SOFTMAX_IDS)
                        pl.system.wait_intra_block(SPARSE_FLAG_SCORE_READY, pipe=pl.PipeType.V)
                        pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, SPARSE_EV_P)
                        pl.tile.mark_remote_written(score)
                        weights = _sparse_online_softmax(
                            score, sm_ids, maximum, denominator, alpha, state_slot, alpha_slot
                        )
                        pl.system.set_intra_block(SPARSE_FLAG_SCORE_FREE, pipe=pl.PipeType.V)
                        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, SPARSE_EV_SOFTMAX_IDS)
                        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, SPARSE_EV_P)
                        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, SPARSE_EV_P)
                        pl.system.wait_intra_block(SPARSE_FLAG_P_FREE, pipe=pl.PipeType.MTE3)
                        p = pl.tile.assemble(p, weights, [lane * SPARSE_LANE_HEAD_TILE, 0])
                        pl.system.set_intra_block(SPARSE_FLAG_P_READY, pipe=pl.PipeType.MTE3)
                        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, SPARSE_EV_P)
            if tick < tiles:
                gather_query, gather_part, _gather_last = _sparse_task(
                    plan, plan_base, begin, tick, tiles, code_base, planned_tiles, planned_queries, parts, compact,
                )
                gather_token = token_base + gather_query * stride
                _sparse_gather_half(
                    window,
                    compressed,
                    window_indices,
                    compressed_indices,
                    raw,
                    ids,
                    tick,
                    gather_token,
                    gather_part,
                    1,
                    lane,
                )
            if tick >= 1 and tick - 1 < tiles:
                kv_second: pl.Tile[
                    [SPARSE_PART_TILE, HEAD_DIM],
                    pl.BF16,
                    pl.MemRef("compressed_kv", slots=SPARSE_KV_SLOTS)[slot],
                    pl.Mem.Mat,
                ] = pl.tile.create([SPARSE_PART_TILE, HEAD_DIM], pl.BF16, target_memory=pl.Mem.Mat)
                _kv_second = _sparse_dequant_half(
                    raw,
                    ids,
                    nz_lo,
                    nz_hi,
                    kv_second,
                    previous_ordinal,
                    previous_part,
                    1,
                    lane,
                )
                pl.system.set_intra_block(
                    pl.cast(slot + SPARSE_FLAG_KV_READY, pl.INT32), pipe=pl.PipeType.MTE3
                )
            if tick >= 4 and tick - 4 < tiles:
                ordinal = tick - 4
                update_query, update_part, last = _sparse_task(
                    plan, plan_base, begin, ordinal, tiles, code_base, planned_tiles, planned_queries, parts, compact,
                )
                token = token_base + update_query * stride
                state_slot = update_query % 2
                alpha_slot = ordinal % 2
                first = ordinal == 0 or update_part == 0
                row_start = token * LOCAL_H + lane * SPARSE_LANE_HEAD_TILE
                partial_slot = pl.cast(-1, pl.INDEX)
                if balanced != 0 and last:
                    if begin % parts != 0 and token == token_base:
                        partial_slot = 2 * worker
                    elif (begin + tiles) % parts != 0 and ordinal + 1 == tiles:
                        partial_slot = 2 * worker + 1
                partial_row = partial_slot * LOCAL_H + lane * SPARSE_LANE_HEAD_TILE
                max_row = pl.tile.slice(maximum, [1, SPARSE_LANE_HEAD_TILE], [state_slot, 0])
                den_row = pl.tile.slice(denominator, [1, SPARSE_LANE_HEAD_TILE], [state_slot, 0])
                # TQUANT payload and ready_flag reuse the softmax weights UB slot; wait for
                # any in-flight P TINSERT to retire before overwriting that UB range.
                reuses_weights_ub = (
                    (fused and last and (whole_queries or partial_slot < 0))
                    or (not whole_queries and not syncall_merge and partial_slot >= 0 and partial_slot % 2 == 0)
                )
                if reuses_weights_ub:
                    pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, SPARSE_EV_P)
                if last and partial_slot < 0:
                    if fused:
                        _sparse_prefetch_angles(angles, rope_cos, rope_sin, token)
                    _norm = _sparse_normalize(maximum, denominator, sink_tile, norm, state_slot)
                if first:
                    pl.system.wait_intra_block(SPARSE_FLAG_PV_READY, pipe=pl.PipeType.V)
                    pl.tile.mark_remote_written(accum_lo)
                    if partial_slot >= 0:
                        _sparse_store_partial(
                            accum_lo, partial, max_row, den_row, stats, partial_slot, lane, partial_row, 0, 0, whole_queries
                        )
                    if compact or parts == 1:
                        if last and partial_slot < 0:
                            _sparse_finish_first(accum_lo, norm, result_lo, output, row_start, 0, 0, scales, angles, fused)
                    pl.system.set_intra_block(SPARSE_FLAG_PV_FREE, pipe=pl.PipeType.V)
                    pl.system.wait_intra_block(SPARSE_FLAG_PV_READY + 1, pipe=pl.PipeType.V)
                    pl.tile.mark_remote_written(accum_hi)
                    if partial_slot >= 0:
                        _sparse_store_partial(
                            accum_hi,
                            partial,
                            max_row,
                            den_row,
                            stats,
                            partial_slot,
                            lane,
                            partial_row,
                            SPARSE_PV_COL_TILE,
                            1, whole_queries,
                        )
                    if compact or parts == 1:
                        if last and partial_slot < 0:
                            _sparse_finish_first(
                                accum_hi, norm, result_hi, output, row_start, SPARSE_PV_COL_TILE, 1, scales, angles, fused,
                            )
                    pl.system.set_intra_block(SPARSE_FLAG_PV_FREE + 1, pipe=pl.PipeType.V)
                else:
                    # The first PV panel initialized both accumulators in an earlier tick.
                    pl.tile.mark_remote_written(accum_lo)
                    pl.tile.mark_remote_written(accum_hi)
                    _lo = _sparse_update_channel(
                        pv_lo,
                        accum_lo,
                        alpha,
                        alpha_slot,
                        norm,
                        result_lo,
                        output,
                        partial,
                        max_row,
                        den_row,
                        stats,
                        partial_slot,
                        lane,
                        row_start,
                        partial_row,
                        0,
                        last,
                        0,
                        scales, angles, fused, whole_queries,
                    )
                    _hi = _sparse_update_channel(
                        pv_hi,
                        accum_hi,
                        alpha,
                        alpha_slot,
                        norm,
                        result_hi,
                        output,
                        partial,
                        max_row,
                        den_row,
                        stats,
                        partial_slot,
                        lane,
                        row_start,
                        partial_row,
                        SPARSE_PV_COL_TILE,
                        last,
                        1,
                        scales, angles, fused, whole_queries,
                    )
                if not whole_queries:
                    if not syncall_merge and partial_slot >= 0 and partial_slot % 2 == 0:
                        # Publish the leading fragment as soon as both channels and
                        # statistics retire; fence prior MTE3 stores before writing the flag.
                        ready_flag = pl.tile.full([1, 16], pl.INT32, 1)
                        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.S, 0)
                        pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.S, 0)
                        pl.system.fence()
                        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
                        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
                        pl.tile.store(ready_flag, [2 * worker + lane, 0], flags)
                        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.S, 0)
                        pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.S, 0)
                        pl.system.fence()
                if reuses_weights_ub:
                    pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, SPARSE_EV_P)
                    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, SPARSE_EV_P)
                    pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, SPARSE_EV_P)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, SPARSE_EV_SOFTMAX_IDS)
        for ev in pl.range(SPARSE_EV_RAW_BASE, SPARSE_EV_RAW_BASE + SPARSE_RAW_SLOTS):
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, ev)
        for ev in pl.range(SPARSE_EV_NZ_LO, SPARSE_EV_P + 1):
            pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, ev)
        pl.system.wait_intra_block(SPARSE_FLAG_P_FREE, pipe=pl.PipeType.MTE3)
        for slot in pl.range(SPARSE_KV_SLOTS):
            pl.system.wait_intra_block(pl.cast(slot + SPARSE_FLAG_KV_FREE, pl.INT32), pipe=pl.PipeType.MTE3)
        pl.system.barrier(pipe=pl.PipeType.ALL)
        pl.system.set_intra_block(SPARSE_FLAG_FINISH_ACK, pipe=pl.PipeType.MTE3)
        pl.system.wait_intra_block(SPARSE_FLAG_FINISH_READY, pipe=pl.PipeType.V)
    if syncall_merge:
        # All AIVs must participate in the hard barrier. Publish the partial
        # numerators and statistics before merging adjacent worker intervals.
        pl.system.barrier(pipe=pl.PipeType.ALL)
        pl.system.cacheinvalid()
        pl.system.fence()
        pl.system.syncall(core_type=pl.KernelType.AIV)
        pl.system.cacheinvalid()
    if not whole_queries:
        if balanced != 0:
            boundary = worker + 1
            cut = pl.cast(num_tokens, pl.INDEX) * parts * boundary // workers
            if boundary < workers and cut % parts != 0:
                if not syncall_merge:
                    flag_row = 2 * boundary + lane
                    ready = pl.cast(0, pl.INT32)
                    while ready == 0:
                        pl.system.cacheinvalid(flags, [1, 1], [flag_row, 0])
                        pl.system.fence()
                        ready = pl.tensor.read(flags, [flag_row, 0])
                _merged = _sparse_merge_boundary(
                    partial,
                    stats,
                    sink,
                    output,
                    pv_lo,
                    pv_hi,
                    accum_lo,
                    accum_hi,
                    result_lo,
                    boundary,
                    lane * SPARSE_LANE_HEAD_TILE,
                    cut,
                    parts,
                    scales, angles, rope_cos, rope_sin, fused,
                )
    if fused:
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 7)
        for token in pl.range(num_tokens + worker, padded_rows, workers):
            pad_data = pl.tile.full([SPARSE_LANE_HEAD_TILE, SPARSE_PV_COL_TILE], pl.INT8, 0)
            pad_scale = pl.tile.full([1, SPARSE_LANE_HEAD_TILE * 8], pl.UINT8, 0)
            pad_output = pl.tile.reinterpret_view(pad_data, pl.FP8E4M3FN)
            pad_codes = pl.tile.reinterpret_view(pad_scale, pl.FP8E8M0)
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
            for channel in pl.range(2):
                pl.tile.store(pad_output, [token * LOCAL_H + lane * SPARSE_LANE_HEAD_TILE, channel * SPARSE_PV_COL_TILE], output)
                pl.tile.store(pad_codes, [token, (channel * LOCAL_H + lane * SPARSE_LANE_HEAD_TILE) * 8], scales)
            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
            pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
    pl.system.barrier(pipe=pl.PipeType.ALL, core_type=pl.KernelType.AIV)
    return output, partial, stats, flags, plan, scales



@pl.jit.incore(level=pl.Level.AIV)
def _sparse_compressed_vector(
    window: pl.Tensor[[SPARSE_WINDOW_ROWS_DYN, WINDOW_CACHE_BYTES], pl.UINT8],
    compressed: pl.Tensor[[SPARSE_COMPRESSED_ROWS_DYN, COMPRESSED_CACHE_BYTES], pl.UINT8],
    window_indices: pl.Tensor[[SPARSE_WINDOW_INDEX_ROWS_DYN, WINDOW_KEYS], pl.INT32],
    compressed_indices: pl.Tensor[[SPARSE_COMPRESSED_INDEX_ROWS_DYN, INDEX_TOPK], pl.INT32],
    sink: pl.Tensor[[1, LOCAL_H], pl.FP32],
    output: pl.Out[pl.Tensor[[SPARSE_QUERY_ROWS_DYN, HEAD_DIM], pl.BF16]],
    partial: pl.InOut[pl.Tensor[[SPARSE_PARTIAL_ROWS_DYN, HEAD_DIM], pl.FP32]],
    stats: pl.InOut[pl.Tensor[[SPARSE_STATS_ROWS_DYN, LOCAL_H], pl.FP32]],
    flags: pl.InOut[pl.Tensor[[SPARSE_READY_ROWS_DYN, 16], pl.INT32]],
    plan: pl.InOut[pl.Tensor[[SPARSE_PLAN_ROWS_DYN, SPARSE_PLAN_PACKET_TILE], pl.INT32]],
    num_tokens: pl.Scalar[pl.INT32],
    balanced: pl.Scalar[pl.INT32],
    parts: pl.constexpr,
    syncall_merge: pl.constexpr,
    compact: pl.constexpr,
):
    pl.func_attr({"split_aiv": True, "split": pl.SplitMode.NONE, "dual_aiv_dispatch": True})
    output, partial, stats, flags, plan, _unused = _sparse_compressed_vector_body(
        window, compressed, window_indices, compressed_indices, sink, output, partial, stats, flags, plan,
        num_tokens, balanced, parts, syncall_merge, compact, output, sink, sink, False, 0, False,
    )
    return output, partial, stats, flags, plan


@pl.jit.incore(level=pl.Level.AIV)
def _sparse_mxfp8_vector(
    window: pl.Tensor[[SPARSE_WINDOW_ROWS_DYN, WINDOW_CACHE_BYTES], pl.UINT8],
    compressed: pl.Tensor[[SPARSE_COMPRESSED_ROWS_DYN, COMPRESSED_CACHE_BYTES], pl.UINT8],
    window_indices: pl.Tensor[[SPARSE_WINDOW_INDEX_ROWS_DYN, WINDOW_KEYS], pl.INT32],
    compressed_indices: pl.Tensor[[SPARSE_COMPRESSED_INDEX_ROWS_DYN, INDEX_TOPK], pl.INT32],
    sink: pl.Tensor[[1, LOCAL_H], pl.FP32],
    output: pl.Out[pl.Tensor[[SPARSE_OUTPUT_ROWS_DYN, HEAD_DIM], pl.FP8E4M3FN]],
    partial: pl.InOut[pl.Tensor[[SPARSE_PARTIAL_ROWS_DYN, HEAD_DIM], pl.FP32]],
    stats: pl.InOut[pl.Tensor[[SPARSE_STATS_ROWS_DYN, LOCAL_H], pl.FP32]],
    flags: pl.InOut[pl.Tensor[[SPARSE_READY_ROWS_DYN, 16], pl.INT32]],
    plan: pl.InOut[pl.Tensor[[SPARSE_PLAN_ROWS_DYN, SPARSE_PLAN_PACKET_TILE], pl.INT32]],
    num_tokens: pl.Scalar[pl.INT32],
    balanced: pl.Scalar[pl.INT32],
    parts: pl.constexpr,
    syncall_merge: pl.constexpr,
    compact: pl.constexpr,
    scales: pl.Out[pl.Tensor[[SPARSE_PADDED_ROWS_DYN, LOCAL_H * (HEAD_DIM // 32)], pl.FP8E8M0]],
    rope_cos: pl.Tensor[[SPARSE_TRIG_ROWS_DYN, 32], pl.FP32],
    rope_sin: pl.Tensor[[SPARSE_TRIG_ROWS_DYN, 32], pl.FP32],
    padded_rows: pl.Scalar[pl.INDEX],
    whole_queries: pl.constexpr,
):
    pl.func_attr({"split_aiv": True, "split": pl.SplitMode.NONE, "dual_aiv_dispatch": True})
    schedule = balanced
    if whole_queries:
        schedule = pl.cast(0, pl.INT32)
    output, partial, stats, flags, plan, scales = _sparse_compressed_vector_body(
        window, compressed, window_indices, compressed_indices, sink, output, partial, stats, flags, plan,
        num_tokens, schedule, parts, syncall_merge, compact, scales, rope_cos, rope_sin, True, padded_rows, whole_queries,
    )
    return output, partial, stats, flags, plan, scales

@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _sparse_compressed_group(
    query: pl.Tensor[[SPARSE_QUERY_ROWS_DYN, HEAD_DIM], pl.BF16],
    window: pl.Tensor[[SPARSE_WINDOW_ROWS_DYN, WINDOW_CACHE_BYTES], pl.UINT8],
    compressed: pl.Tensor[[SPARSE_COMPRESSED_ROWS_DYN, COMPRESSED_CACHE_BYTES], pl.UINT8],
    window_indices: pl.Tensor[[SPARSE_WINDOW_INDEX_ROWS_DYN, WINDOW_KEYS], pl.INT32],
    compressed_indices: pl.Tensor[[SPARSE_COMPRESSED_INDEX_ROWS_DYN, INDEX_TOPK], pl.INT32],
    sink: pl.Tensor[[1, LOCAL_H], pl.FP32],
    output: pl.Out[pl.Tensor[[SPARSE_QUERY_ROWS_DYN, HEAD_DIM], pl.BF16]],
    partial: pl.InOut[pl.Tensor[[SPARSE_PARTIAL_ROWS_DYN, HEAD_DIM], pl.FP32]],
    stats: pl.InOut[pl.Tensor[[SPARSE_STATS_ROWS_DYN, LOCAL_H], pl.FP32]],
    flags: pl.InOut[pl.Tensor[[SPARSE_READY_ROWS_DYN, 16], pl.INT32]],
    plan: pl.InOut[pl.Tensor[[SPARSE_PLAN_ROWS_DYN, SPARSE_PLAN_PACKET_TILE], pl.INT32]],
    num_tokens: pl.Scalar[pl.INT32],
    balanced: pl.Scalar[pl.INT32],
    parts: pl.constexpr,
    syncall_merge: pl.constexpr,
    compact: pl.constexpr,
):
    output = _sparse_compressed_cube(
        query, output, compressed_indices, plan, num_tokens, balanced, parts, compact, syncall_merge,
    )
    output, partial, stats, flags, plan = _sparse_compressed_vector(
        window,
        compressed,
        window_indices,
        compressed_indices,
        sink,
        output,
        partial,
        stats,
        flags,
        plan,
        num_tokens,
        balanced,
        parts,
        syncall_merge,
        compact,
    )
    return output, partial, stats, flags, plan



@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _sparse_mxfp8_group(
    query: pl.Tensor[[SPARSE_QUERY_ROWS_DYN, HEAD_DIM], pl.BF16],
    window: pl.Tensor[[SPARSE_WINDOW_ROWS_DYN, WINDOW_CACHE_BYTES], pl.UINT8],
    compressed: pl.Tensor[[SPARSE_COMPRESSED_ROWS_DYN, COMPRESSED_CACHE_BYTES], pl.UINT8],
    window_indices: pl.Tensor[[SPARSE_WINDOW_INDEX_ROWS_DYN, WINDOW_KEYS], pl.INT32],
    compressed_indices: pl.Tensor[[SPARSE_COMPRESSED_INDEX_ROWS_DYN, INDEX_TOPK], pl.INT32],
    sink: pl.Tensor[[1, LOCAL_H], pl.FP32],
    output: pl.Out[pl.Tensor[[SPARSE_OUTPUT_ROWS_DYN, HEAD_DIM], pl.FP8E4M3FN]],
    partial: pl.InOut[pl.Tensor[[SPARSE_PARTIAL_ROWS_DYN, HEAD_DIM], pl.FP32]],
    stats: pl.InOut[pl.Tensor[[SPARSE_STATS_ROWS_DYN, LOCAL_H], pl.FP32]],
    flags: pl.InOut[pl.Tensor[[SPARSE_READY_ROWS_DYN, 16], pl.INT32]],
    plan: pl.InOut[pl.Tensor[[SPARSE_PLAN_ROWS_DYN, SPARSE_PLAN_PACKET_TILE], pl.INT32]],
    num_tokens: pl.Scalar[pl.INT32],
    balanced: pl.Scalar[pl.INT32],
    parts: pl.constexpr,
    syncall_merge: pl.constexpr,
    compact: pl.constexpr,
    scales: pl.Out[pl.Tensor[[SPARSE_PADDED_ROWS_DYN, LOCAL_H * (HEAD_DIM // 32)], pl.FP8E8M0]],
    rope_cos: pl.Tensor[[SPARSE_TRIG_ROWS_DYN, 32], pl.FP32],
    rope_sin: pl.Tensor[[SPARSE_TRIG_ROWS_DYN, 32], pl.FP32],
    padded_rows: pl.Scalar[pl.INDEX],
    whole_queries: pl.constexpr,
):
    output = _sparse_mxfp8_cube(
        query, output, compressed_indices, plan, num_tokens, balanced, parts, compact, syncall_merge, whole_queries,
    )
    output, partial, stats, flags, plan, scales = _sparse_mxfp8_vector(
        window,
        compressed,
        window_indices,
        compressed_indices,
        sink,
        output,
        partial,
        stats,
        flags,
        plan,
        num_tokens,
        balanced,
        parts,
        False,
        compact,
        scales, rope_cos, rope_sin, padded_rows, whole_queries,
    )
    return output, partial, stats, flags, plan, scales


@pl.jit.inline(auto_scope=False)
def _attend_compressed(
    query: pl.Tensor,
    window_indices: pl.Tensor,
    window: pl.Tensor,
    compressed_indices: pl.Tensor,
    compressed: pl.Tensor,
    sink: pl.Tensor,
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    compressed_keys: pl.constexpr,
):
    query = query[:num_tokens, :]
    output = output[:num_tokens, :]
    tokens = pl.tensor.dim(query, 0)
    flat_query = pl.reshape(query, [tokens * LOCAL_H, HEAD_DIM])
    flat_output = pl.reshape(output, [tokens * LOCAL_H, HEAD_DIM])
    window_indices = window_indices[:num_tokens, :]
    compressed_indices = compressed_indices[:num_tokens, :]
    window_rows = pl.tensor.dim(window, 0) * pl.tensor.dim(window, 1)
    compressed_pages = pl.tensor.dim(compressed, 0)
    page_rows = pl.max(1, pl.tensor.dim(compressed, 1))
    batch_pages = (num_tokens + page_rows - 1) // page_rows
    plan_pool = num_tokens >= INDEX_TOPK or compressed_pages <= batch_pages + 1
    compressed_rows = compressed_pages * pl.tensor.dim(compressed, 1)
    window = pl.reshape(window, [window_rows, WINDOW_CACHE_BYTES])
    compressed = pl.reshape(compressed, [compressed_rows, COMPRESSED_CACHE_BYTES])
    sink = pl.reshape(sink, [1, LOCAL_H])
    workers = pl.max(1, pl.min(num_tokens, SPARSE_VF_WORKER_TILE))
    workers = pl.min(workers, pl.system.available_cluster_count())
    whole_tiles = (
        (num_tokens + workers - 1) // workers * ((WINDOW_KEYS + compressed_keys) // SPARSE_PART_TILE)
    )
    balanced_tiles = (
        num_tokens * ((WINDOW_KEYS + compressed_keys) // SPARSE_PART_TILE) + workers - 1
    ) // workers
    balanced = pl.cast(0, pl.INT32)
    if num_tokens > workers and whole_tiles - balanced_tiles >= 3:
        balanced = pl.cast(1, pl.INT32)
    slots = pl.max(1, 2 * workers * balanced)
    partial = pl.create_tensor([slots * LOCAL_H, HEAD_DIM], dtype=pl.FP32)
    stats = pl.create_tensor([slots * 2, LOCAL_H], dtype=pl.FP32)
    flags = pl.create_tensor([slots, 16], dtype=pl.INT32)
    plan = pl.create_tensor([1, SPARSE_PLAN_PACKET_TILE], dtype=pl.INT32)
    if balanced != 0 and workers == pl.system.available_cluster_count():
        # Only full occupancy permits a hard all-AIV barrier. No reset task
        # or GM ready-line polling is needed in this specialization.
        with pl.spmd(
            pl.system.available_cluster_count(), name_hint="sparse_compressed_full", sync_start=True
        ) as attended:
            flat_output, partial, stats, flags, plan = _sparse_compressed_group(
                flat_query,
                window,
                compressed,
                window_indices,
                compressed_indices,
                sink,
                flat_output,
                partial,
                stats,
                flags,
                plan,
                num_tokens,
                balanced,
                (WINDOW_KEYS + compressed_keys) // SPARSE_PART_TILE,
                True,
                False,
            )
    elif balanced != 0:
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="sparse_ready_reset") as reset:
            zeros = pl.tile.full([2 * SPARSE_VF_WORKER_TILE, 16], pl.INT32, 0)
            zeros = pl.tile.set_validshape(zeros, 2 * workers, 16)
            pl.tile.store(zeros, [0, 0], flags)
        with pl.spmd(workers, name_hint="sparse_compressed", sync_start=True, deps=[reset]) as attended:
            flat_output, partial, stats, flags, plan = _sparse_compressed_group(
                flat_query,
                window,
                compressed,
                window_indices,
                compressed_indices,
                sink,
                flat_output,
                partial,
                stats,
                flags,
                plan,
                num_tokens,
                balanced,
                (WINDOW_KEYS + compressed_keys) // SPARSE_PART_TILE,
                False,
                False,
            )
    elif compressed_keys == INDEX_TOPK and num_tokens >= SPARSE_VF_WORKER_TILE and plan_pool:
        # Compact only whole-query schedules, as in the original C++ path.
        max_queries = (num_tokens + workers - 1) // workers
        count_cols = (max_queries + SPARSE_PLAN_PACKET_TILE - 1) // SPARSE_PLAN_PACKET_TILE * SPARSE_PLAN_PACKET_TILE
        max_tiles = max_queries * ((WINDOW_KEYS + compressed_keys) // SPARSE_PART_TILE)
        code_cols = (max_tiles + SPARSE_PLAN_PACKET_TILE - 1) // SPARSE_PLAN_PACKET_TILE * SPARSE_PLAN_PACKET_TILE
        cols = SPARSE_PLAN_HEADER + count_cols + code_cols
        # A fixed packet pitch lets all layer calls share one kernel specialization.
        packets_per_worker = cols // SPARSE_PLAN_PACKET_TILE
        compact_plan = pl.create_tensor([workers * packets_per_worker, SPARSE_PLAN_PACKET_TILE], dtype=pl.INT32)
        with pl.spmd(workers, name_hint="sparse_compressed_compact") as attended:
            flat_output, partial, stats, flags, compact_plan = _sparse_compressed_group(
                flat_query, window, compressed, window_indices, compressed_indices, sink,
                flat_output, partial, stats, flags, compact_plan,
                num_tokens, balanced, (WINDOW_KEYS + compressed_keys) // SPARSE_PART_TILE, False, True,
            )
    else:
        with pl.spmd(workers, name_hint="sparse_compressed") as attended:
            flat_output, partial, stats, flags, plan = _sparse_compressed_group(
                flat_query,
                window,
                compressed,
                window_indices,
                compressed_indices,
                sink,
                flat_output,
                partial,
                stats,
                flags,
                plan,
                num_tokens,
                balanced,
                (WINDOW_KEYS + compressed_keys) // SPARSE_PART_TILE,
                False,
                False,
            )
    return attended


@pl.jit.inline(auto_scope=False)
def _attend_sparse_mxfp8(
    query: pl.Tensor,
    window_indices: pl.Tensor,
    window: pl.Tensor,
    compressed_indices: pl.Tensor,
    compressed: pl.Tensor,
    sink: pl.Tensor,
    output: pl.Tensor,
    scales: pl.Tensor,
    rope_cos: pl.Tensor,
    rope_sin: pl.Tensor,
    padded_rows: pl.Scalar[pl.INDEX],
    num_tokens: pl.Scalar[pl.INT32],
    compressed_keys: pl.constexpr,
):
    """Fuse inverse RoPE and row-major MXFP8 quantization into sparse attention."""
    q = query[:num_tokens, :]
    flat_query = pl.reshape(q, [pl.tensor.dim(q, 0) * LOCAL_H, HEAD_DIM])
    flat_output = pl.reshape(output, [pl.tensor.dim(output, 0) * LOCAL_H, HEAD_DIM])
    sink_row = pl.reshape(sink, [1, LOCAL_H])
    wi = window_indices[:num_tokens, :]
    flat_window = pl.reshape(window, [pl.tensor.dim(window, 0) * pl.tensor.dim(window, 1), WINDOW_CACHE_BYTES])
    ci = compressed_indices[:num_tokens, :]
    flat_compressed = pl.reshape(compressed, [pl.tensor.dim(compressed, 0) * pl.tensor.dim(compressed, 1), COMPRESSED_CACHE_BYTES])
    if compressed_keys == 0:
        waves = pl.max(1, (num_tokens + SPARSE_VF_WORKER_TILE - 1) // SPARSE_VF_WORKER_TILE)
        workers = pl.max(1, (num_tokens + waves - 1) // waves)
    else:
        workers = pl.max(1, pl.min(num_tokens, SPARSE_VF_WORKER_TILE))
    workers = pl.min(workers, pl.system.available_cluster_count())
    parts = (WINDOW_KEYS + compressed_keys) // SPARSE_PART_TILE
    whole_tiles = (num_tokens + workers - 1) // workers * parts
    balanced_tiles = (num_tokens * parts + workers - 1) // workers
    balanced = pl.cast(0, pl.INT32)
    if num_tokens > workers and whole_tiles - balanced_tiles >= 3:
        balanced = pl.cast(1, pl.INT32)
    slots = pl.max(1, 2 * workers * balanced)
    partial = pl.create_tensor([slots * LOCAL_H, HEAD_DIM], dtype=pl.FP32)
    stats = pl.create_tensor([slots * 2, LOCAL_H], dtype=pl.FP32)
    flags = pl.create_tensor([slots, 16], dtype=pl.INT32)
    plan = pl.create_tensor([1, SPARSE_PLAN_PACKET_TILE], dtype=pl.INT32)
    if balanced != 0 and workers == pl.system.available_cluster_count():
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="sparse_mxfp8_full_reset") as reset:
            zeros = pl.tile.full([2 * SPARSE_VF_WORKER_TILE, 16], pl.INT32, 0)
            zeros = pl.tile.set_validshape(zeros, 2 * workers, 16)
            pl.tile.store(zeros, [0, 0], flags)
        with pl.spmd(pl.system.available_cluster_count(), name_hint="sparse_mxfp8_full", sync_start=True, deps=[reset]) as attended:
            flat_output, partial, stats, flags, plan, scales = _sparse_mxfp8_group(
                flat_query, flat_window, flat_compressed, wi, ci, sink_row, flat_output, partial, stats, flags, plan,
                num_tokens, balanced, (WINDOW_KEYS + compressed_keys) // SPARSE_PART_TILE, True, False, scales, rope_cos, rope_sin, padded_rows, False,
            )
    elif balanced != 0:
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="sparse_mxfp8_reset") as reset:
            zeros = pl.tile.full([2 * SPARSE_VF_WORKER_TILE, 16], pl.INT32, 0)
            zeros = pl.tile.set_validshape(zeros, 2 * workers, 16)
            pl.tile.store(zeros, [0, 0], flags)
        with pl.spmd(workers, name_hint="sparse_mxfp8", sync_start=True, deps=[reset]) as attended:
            flat_output, partial, stats, flags, plan, scales = _sparse_mxfp8_group(
                flat_query, flat_window, flat_compressed, wi, ci, sink_row, flat_output, partial, stats, flags, plan,
                num_tokens, balanced, (WINDOW_KEYS + compressed_keys) // SPARSE_PART_TILE, False, False, scales, rope_cos, rope_sin, padded_rows, False,
            )
    else:
        with pl.spmd(workers, name_hint="sparse_mxfp8") as attended:
            flat_output, partial, stats, flags, plan, scales = _sparse_mxfp8_group(
                flat_query, flat_window, flat_compressed, wi, ci, sink_row, flat_output, partial, stats, flags, plan,
                num_tokens, balanced, (WINDOW_KEYS + compressed_keys) // SPARSE_PART_TILE, False, False, scales, rope_cos, rope_sin, padded_rows, True,
            )
    return attended


@pl.jit.inline(auto_scope=False)
def attend_window_mxfp8(
    query: pl.Tensor,
    window_indices: pl.Tensor,
    window: pl.Tensor,
    sink: pl.Tensor,
    output: pl.Tensor,
    scales: pl.Tensor,
    rope_cos: pl.Tensor,
    rope_sin: pl.Tensor,
    padded_rows: pl.Scalar[pl.INDEX],
    num_tokens: pl.Scalar[pl.INT32],
):
    """Run fused window attention with unused compressed tensors of the shared kernel's declared layout."""
    unused_indices = pl.create_tensor([1, INDEX_TOPK], dtype=pl.INT32)
    unused_cache = pl.create_tensor([1, 1, 1, COMPRESSED_CACHE_BYTES], dtype=pl.UINT8)
    attended = _attend_sparse_mxfp8(
        query, window_indices, window, unused_indices, unused_cache, sink, output,
        scales, rope_cos, rope_sin, padded_rows, num_tokens, 0,
    )
    return attended


@pl.jit.inline(auto_scope=False)
def gather_sparse_attention_mxfp8(
    query: pl.Tensor,
    window_indices: pl.Tensor,
    window: pl.Tensor,
    compressed_indices: pl.Tensor,
    compressed: pl.Tensor,
    sink: pl.Tensor,
    output: pl.Tensor,
    scales: pl.Tensor,
    rope_cos: pl.Tensor,
    rope_sin: pl.Tensor,
    padded_rows: pl.Scalar[pl.INDEX],
    num_tokens: pl.Scalar[pl.INT32],
    compressed_keys: pl.constexpr,
):
    """Write fused inverse-RoPE MXFP8 payload and row-major scale codes."""
    if compressed_keys == 0:
        attended = attend_window_mxfp8(
            query, window_indices, window, sink, output, scales, rope_cos, rope_sin, padded_rows, num_tokens,
        )
    else:
        attended = _attend_sparse_mxfp8(query, window_indices, window, compressed_indices, compressed, sink,
                                         output, scales, rope_cos, rope_sin, padded_rows, num_tokens, compressed_keys)
    return attended


@pl.jit(auto_scope=False)
def l2_gather_sparse_attention(
    query: pl.Tensor[[T_DYN, LOCAL_H * HEAD_DIM], pl.BF16],
    window_indices: pl.Tensor[[T_DYN, WINDOW_KEYS], pl.INT32],
    window: pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8],
    compressed_indices: pl.Tensor[[T_DYN, INDEX_TOPK], pl.INT32],
    compressed: pl.Tensor[[CMP_BLOCKS_DYN, CACHE_ROWS_DYN, 1, COMPRESSED_CACHE_BYTES], pl.UINT8],
    sink: pl.Tensor[[LOCAL_H], pl.FP32],
    output: pl.InOut[pl.Tensor[[T_DYN, LOCAL_H * HEAD_DIM], pl.BF16]],
    num_tokens: pl.Scalar[pl.INT32],
    start: pl.Scalar[pl.INT32],
    compressed_keys: pl.Scalar[pl.INT32],
):
    compressed.bind_dynamic(1, CACHE_ROWS_DYN)
    if num_tokens > 0:
        q = query[start:start + num_tokens, :]
        wi = window_indices[start:start + num_tokens, :]
        ci = compressed_indices[start:start + num_tokens, :]
        if compressed_keys == 0:
            attend_window(q, wi, window, sink, output, num_tokens)
        else:
            gather_sparse_attention(q, wi, window, ci, compressed, sink, output, num_tokens, INDEX_TOPK)
    return output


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
                payload, scales = unpack_quantized_cache(packed, fp4, head_dim=head_dim)
                if fp4:
                    values = dequantize_mxfp4_cache(payload, scales, 16, "bf16")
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


def build_sparse_attention_specs(rows, active, *, compressed_keys, start=0, case="normal"):
    """Build packed caches, irregular indices, poisoned query padding and output sentinels."""
    from golden import ScalarSpec, TensorSpec

    if not 0 <= start <= rows or not 0 <= active <= rows - start:
        raise ValueError("active query range must fit in rows")
    if compressed_keys not in (0, INDEX_TOPK) or case not in ("normal", "codes", "tile-transitions", "empty-compressed"):
        raise ValueError("unsupported compressed key count or fixture case")
    window_pages = 1 if case == "codes" else 2
    compressed_pages = 1 if not compressed_keys or case in ("codes", "empty-compressed") else 4
    values = {}

    def initialize(name):
        if not values:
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
            cp, cs = quantize_mxfp4_cache(compressed, 16, "bf16")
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
                scales = torch.tensor([0.0, 0.125, 1.0, 131072.0], dtype=torch.bfloat16)
                row_scale = (2.0 ** (physical_rows.remainder(5) - 2)).bfloat16()
                ws = scales.repeat(128 * (HEAD_DIM // 32) // 4).reshape(128, HEAD_DIM // 32) * row_scale
                cs = scales.repeat(128 * (HEAD_DIM // 16) // 4).reshape(128, HEAD_DIM // 16) * row_scale
                ws = ws.reshape(1, 128, 1, HEAD_DIM // 32)
                cs = cs.reshape(1, 128, 1, HEAD_DIM // 16)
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
                batch_end = 8 * SPARSE_VF_WORKER_TILE
                dense_end = batch_end + SPARSE_VF_WORKER_TILE
                current[:batch_end, 130:133] = 17
                current[batch_end:dense_end, ::SPARSE_VF_KEY_TILE] = torch.arange(INDEX_TOPK // SPARSE_VF_KEY_TILE, dtype=torch.int32)
                current[dense_end:, 400:403] = 29
            else:
                ci[(wi < 0).all(dim=-1)] = -1
            if active:
                wi[start] = -1
                ci[start] = -1
            query[:start] = float("nan")
            query[start + active:] = float("nan")
            values.update(query=query, window_indices=wi, window=pack_quantized_cache(wp, ws))
            values.update(compressed_indices=ci, compressed=pack_quantized_cache(cp, cs))
            if not compressed_keys:
                values["compressed_indices"].fill_(-1)
                values["compressed"].zero_()
            values["sink"] = torch.full((LOCAL_H,), -100.0) if case == "codes" else torch.linspace(-6.0, -1.0, LOCAL_H)
            values["output"] = torch.full_like(query, 7.25)
        return values[name].clone()

    shapes = [
        ("query", [rows, LOCAL_H * HEAD_DIM], torch.bfloat16),
        ("window_indices", [rows, WINDOW_KEYS], torch.int32),
        ("window", [window_pages, 128, 1, WINDOW_CACHE_BYTES], torch.uint8),
        ("compressed_indices", [rows, INDEX_TOPK], torch.int32),
        ("compressed", [compressed_pages, 128, 1, COMPRESSED_CACHE_BYTES], torch.uint8),
    ]
    shapes += [("sink", [LOCAL_H], torch.float32), ("output", [rows, LOCAL_H * HEAD_DIM], torch.bfloat16)]
    specs = []
    for name, shape, dtype in shapes:
        specs.append(TensorSpec(name, shape, dtype, init_value=lambda name=name: initialize(name)))
    specs += [ScalarSpec("num_tokens", torch.int32, active, compile_runtime=True)]
    specs += [ScalarSpec("start", torch.int32, start, compile_runtime=True)]
    specs += [ScalarSpec("compressed_keys", torch.int32, compressed_keys)]
    return specs


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    from golden import ratio_allclose, run

    parser = argparse.ArgumentParser(description="Validate packed gather sparse attention on Ascend950")
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a5"], default="a5")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--rows", type=int, help="active row count; defaults to boundary cases")
    parser.add_argument("--compressed-keys", type=int, choices=[0, INDEX_TOPK], help="defaults to both key counts")
    parser.add_argument("--case", choices=["normal", "codes", "tile-transitions", "empty-compressed", "all"], default="all")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--save-data", action="store_true")
    parser.add_argument("--golden-data", type=str, help="replay saved inputs and golden outputs")
    parser.add_argument("--runtime-dir", type=str)
    args = parser.parse_args()
    if args.rows is not None and args.rows < 0:
        parser.error("--rows must be nonnegative")
    if args.case in ("tile-transitions", "empty-compressed") and args.compressed_keys == 0:
        parser.error(f"{args.case} requires compressed keys")
    if (args.runtime_dir or args.golden_data) and (
        args.rows is None or args.compressed_keys is None or args.case == "all"
    ):
        parser.error("--runtime-dir/--golden-data requires --rows, --compressed-keys and one --case")
    torch.set_num_threads(8)
    keys = (0, INDEX_TOPK) if args.compressed_keys is None else (args.compressed_keys,)
    cases = []
    if args.case in ("normal", "all"):
        cases = [(n + 1, n, 0, "normal") for n in (0, 1, 3, 33, 64, 96, 128, 129)]
        cases += [(13, 7, 3, "normal"), (73, 72, 1, "normal")]
    if args.case in ("codes", "all"):
        cases.append((13, 7, 3, "codes"))
    if args.case in ("tile-transitions", "all"):
        cases.append((322, 320, 1, "tile-transitions"))
    if args.case in ("empty-compressed", "all"):
        cases.append((129, 128, 1, "empty-compressed"))
    if args.rows is not None:
        cases = [(args.rows + 1, args.rows, 1, case)
                 for case in ("normal", "codes", "tile-transitions", "empty-compressed")
                 if args.case in (case, "all")]
    records = []
    for compressed_keys in keys:
        key_cases = list(cases)
        if args.rows is None and compressed_keys and args.case in ("codes", "all"):
            key_cases.append((73, 72, 1, "codes"))
        for rows, active, start, case in key_cases:
            if case in ("tile-transitions", "empty-compressed") and not compressed_keys:
                continue
            specs = build_sparse_attention_specs(rows, active, compressed_keys=compressed_keys, start=start, case=case)
            if args.golden_data:
                # Replay substitutes saved runtime scalars. Validate the requested
                # count, key mode and cache shapes before choosing tolerances.
                # The unrequested start offset remains the snapshot's value.
                input_dir = Path(args.golden_data) / "in"
                for name, expected in (("num_tokens", active), ("compressed_keys", compressed_keys)):
                    saved = torch.load(input_dir / f"{name}.pt", weights_only=True)
                    if not isinstance(saved, torch.Tensor) or saved.ndim != 0 or saved.item() != expected:
                        parser.error(f"replay {name}={saved} conflicts with requested {expected}")
                for spec in specs:
                    if spec.name in ("window", "compressed"):
                        saved_cache = torch.load(input_dir / f"{spec.name}.pt", weights_only=True)
                        if tuple(saved_cache.shape) != tuple(spec.shape):
                            parser.error(f"replay {spec.name} shape conflicts with --case")
            query_rows = slice(start, start + active)
            exact = case == "codes" or active <= 1
            compare = ratio_allclose(atol=0.0 if exact else 0.003, rtol=0.0 if exact else 0.03, max_error_ratio=0.0)
            result = run(
                l2_gather_sparse_attention,
                specs,
                a5_default_runtime="host_build_graph",
                golden_fn=lambda tensors: tensors["output"][:active].copy_(golden_gather_sparse_attention(
                    tensors["query"][query_rows], tensors["window_indices"][query_rows], tensors["window"],
                    tensors["compressed_indices"][query_rows], tensors["compressed"], tensors["sink"],
                    compressed_keys=compressed_keys,
                )),
                compare_fn={"output": compare},
                config=dict(backend_type=args.backend_type, execution_mode=args.execution_mode, device_id=args.device),
                compile_only=args.compile_only,
                save_data=args.save_data,
                golden_data=args.golden_data,
                runtime_dir=args.runtime_dir,
            )
            if not result.passed:
                raise RuntimeError(result.error)
            records.append(dict(compressed_keys=compressed_keys, active=active, start=start, case=case, passed=True))
            status = "SIM_VALIDATED" if args.execution_mode else "DEVICE_VALIDATED"
            if args.compile_only:
                status = "COMPILE_ONLY"
            detail = f"compressed_keys={compressed_keys} active={active} start={start} case={case}"
            print(status, detail, result.work_dir)
    _main_results = records
