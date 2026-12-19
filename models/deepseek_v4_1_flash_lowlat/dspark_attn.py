# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""DSpark context KV publication and sliding-window attention with HC pre/post processing."""

from __future__ import annotations

import pypto.language as pl
import pypto.language.distributed as pld

from .comm_mesh import all_reduce_mesh_hc_post_collapse
from .config import (
    DRAFT_T,
    DSPARK_SWA_INDEX_WIDTH,
    FLASH,
    LOCAL_H,
    LOCAL_O_GROUPS,
    LOCAL_O_WIDTH,
    MOE_TOKENS,
    ORI_BLOCKS_DYN,
    T_PAD,
    TP_SIZE,
    WINDOW_CACHE_BYTES,
)
from .hc import HF32_LINEAR_K_L0_TILE, HF32_LINEAR_T_TILE, hc_linear_after, hc_sinkhorn
from .o_proj_tp import O_OUT_TILE, draft_output_projection, o_proj_hc_post
from .qkv_proj_rope import attention_norm_quant, kv_proj, qkv_proj_rope_padded, window_publish

# model config
HC_MULT = FLASH.hc_mult
HC_DIM = FLASH.hc_dim
MIX_HC = FLASH.mix_hc
D = FLASH.hidden_size
HEAD_DIM = FLASH.head_dim
O_GROUP_IN = FLASH.num_attention_heads * HEAD_DIM // FLASH.o_groups
O_LORA = FLASH.o_lora_rank
Q_LORA = FLASH.q_lora_rank
ROPE_DIM = FLASH.qk_rope_head_dim

SOFTMAX_SCALE = HEAD_DIM**-0.5

# tiling
M16_DRAFT_ENABLED = LOCAL_H == 8
QUERY_HEAD_TILE = 16 if M16_DRAFT_ENABLED else 64
DSPARK_HEAD_SPLIT = 0 if M16_DRAFT_ENABLED else 1
DSPARK_SCORE_SLOT = 4096 if M16_DRAFT_ENABLED else 8192
DSPARK_SCORE_SLOTS = 3 if M16_DRAFT_ENABLED else 1
DSPARK_SCORE_BYTES = DSPARK_SCORE_SLOT * DSPARK_SCORE_SLOTS
DSPARK_PROB_BYTES = 6144 if M16_DRAFT_ENABLED else 24576
DSPARK_VALUE_SLOT = 32768 if M16_DRAFT_ENABLED else 65536
DSPARK_VALUE_SLOTS = 2 if M16_DRAFT_ENABLED else 1
DSPARK_VALUE_BYTES = DSPARK_VALUE_SLOT * DSPARK_VALUE_SLOTS
DSPARK_LANE_HEADS = 8 if M16_DRAFT_ENABLED else 32
DSPARK_SCORE_PANEL_ROWS = 16 if M16_DRAFT_ENABLED else 32
DSPARK_SCORE_PANEL_STRIDE = DSPARK_SCORE_PANEL_ROWS * 64
DSPARK_STATE_COLS = 16 if M16_DRAFT_ENABLED else 32


@pl.jit.incore(level=pl.Level.AIC)
def dspark_cube(
    q: pl.Tensor,
    cache: pl.Tensor,
    ids: pl.Tensor,
    sink: pl.Tensor,
    out: pl.Out[pl.Tensor],
    n: pl.Scalar[pl.INT32],
    heads: pl.Scalar[pl.INT32],
):
    pl.func_attr({"split_aiv": True})
    kv_buf = pl.system.reserve_buffer(name="kv", size=196608)
    p_buf = pl.system.reserve_buffer(name="prob", size=DSPARK_PROB_BYTES)
    s_peer = pl.system.import_peer_buffer(name="scores", peer_func="dspark_vector")
    v_peer = pl.system.import_peer_buffer(name="values", peer_func="dspark_vector")
    pl.system.aic_initialize_pipe(s_peer, dir_mask=1, slot_size=DSPARK_SCORE_SLOT, slot_num=DSPARK_SCORE_SLOTS, id=0)
    pl.system.aic_initialize_pipe(v2c_consumer_buf=kv_buf, dir_mask=2, slot_size=65536, slot_num=3, id=1)
    pl.system.aic_initialize_pipe(v2c_consumer_buf=p_buf, dir_mask=2, slot_size=DSPARK_PROB_BYTES, slot_num=1, id=2)
    pl.system.aic_initialize_pipe(v_peer, dir_mask=1, slot_size=DSPARK_VALUE_SLOT, slot_num=DSPARK_VALUE_SLOTS, id=3)
    # Each mixed worker owns a cyclic sequence of query tokens.
    worker = pl.tile.get_block_idx()
    stride = pl.max(1, pl.min(n, 32))
    for token in pl.range(worker, n, stride):
        query = pl.tile.load(q, [token * QUERY_HEAD_TILE, 0], [QUERY_HEAD_TILE, HEAD_DIM], target_memory=pl.Mem.Mat)
        # Keep all three K64 panels in L1 through their corresponding PV products.
        kv_0 = pl.system.tpop_from_aiv(shape=[64, 512], dtype=pl.BF16, split=1, id=1)
        kt_0 = pl.tile.transpose_view(kv_0)
        scores_0 = pl.tile.matmul(query, kt_0)
        pl.system.tpush_to_aiv(scores_0, split=DSPARK_HEAD_SPLIT, id=0)
        kv_1 = pl.system.tpop_from_aiv(shape=[64, 512], dtype=pl.BF16, split=1, id=1)
        kt_1 = pl.tile.transpose_view(kv_1)
        scores_1 = pl.tile.matmul(query, kt_1)
        pl.system.tpush_to_aiv(scores_1, split=DSPARK_HEAD_SPLIT, id=0)
        kv_2 = pl.system.tpop_from_aiv(shape=[64, 512], dtype=pl.BF16, split=1, id=1)
        kt_2 = pl.tile.transpose_view(kv_2)
        scores_2 = pl.tile.matmul(query, kt_2)
        pl.system.tpush_to_aiv(scores_2, split=DSPARK_HEAD_SPLIT, id=0)
        all_probs = pl.system.tpop_from_aiv(shape=[QUERY_HEAD_TILE, 192], dtype=pl.BF16, split=DSPARK_HEAD_SPLIT, id=2)
        prob_0 = pl.tile.slice(all_probs, [QUERY_HEAD_TILE, 64], [0, 0])
        pv_0 = pl.tile.matmul(prob_0, kv_0)
        # Return KV credit before sending PV so the vector lanes can publish the next token.
        pl.system.tfree_to_aiv(kv_0, id=1)
        pl.system.tpush_to_aiv(pv_0, split=DSPARK_HEAD_SPLIT, id=3)
        prob_1 = pl.tile.slice(all_probs, [QUERY_HEAD_TILE, 64], [0, 64])
        pv_1 = pl.tile.matmul(prob_1, kv_1)
        pl.system.tfree_to_aiv(kv_1, id=1)
        pl.system.tpush_to_aiv(pv_1, split=DSPARK_HEAD_SPLIT, id=3)
        prob_2 = pl.tile.slice(all_probs, [QUERY_HEAD_TILE, 64], [0, 128])
        pv_2 = pl.tile.matmul(prob_2, kv_2)
        pl.system.tfree_to_aiv(kv_2, id=1)
        pl.system.tpush_to_aiv(pv_2, split=DSPARK_HEAD_SPLIT, id=3)
        pl.system.tfree_to_aiv(all_probs, id=2)
    return out


@pl.jit.inline(auto_scope=False)
def _dspark_slot_panels(ids: pl.Tensor, token: pl.Scalar[pl.INDEX], width: pl.constexpr):
    """Classify 32 cache slots at a time by maximum index and contiguous run."""
    token_ids = pl.tile.load(ids, [token, 0], [1, width], target_memory=pl.Mem.Vec)
    all_slots = pl.reshape(token_ids, [width])
    summary = pl.tile.create([1, 16], dtype=pl.INT32, target_memory=pl.Mem.Vec)
    summary_flat = pl.reshape(summary, [16])
    with pl.reg_scope():
        # Repeat the same panel in both halves so reductions never cross a panel boundary.
        panel_mask = pl.reg.full_mask(lanes=64)
        lanes = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
        indices = pl.reg.bitwise_and(lanes, pl.reg.broadcast(31, lanes=64, dtype=pl.UINT32), panel_mask)
        offsets = pl.reg.interpret_cast(indices, dtype=pl.INT32)
        for panel in pl.hardware_loop(width // 32):
            physical = pl.reg.gather(all_slots, indices, panel_mask, base_offset=panel * 32)
            highest = pl.reg.reduce_max(physical, panel_mask)
            written_highest = pl.reg.store(summary_flat, panel * 2, highest)
            first_slot = pl.reg.load(all_slots, panel * 32, lanes=1)
            origin = pl.reg.broadcast(first_slot, lanes=64, dtype=pl.INT32)
            sequence = pl.reg.add(origin, offsets, panel_mask)
            unequal = pl.reg.bitwise_xor(physical, sequence, panel_mask)
            unsigned = pl.reg.interpret_cast(unequal, dtype=pl.UINT32)
            difference = pl.reg.reduce_max(unsigned, panel_mask)
            signed_diff = pl.reg.interpret_cast(difference, dtype=pl.INT32)
            written_diff = pl.reg.store(summary_flat, panel * 2 + 1, signed_diff)
    return token_ids, summary


@pl.jit.inline(auto_scope=False)
def _dspark_publish_kv(
    cache: pl.Tensor,
    token_ids: pl.Tile[[1, width], pl.INT32, pl.Mem.Vec],  # noqa: F821
    summary: pl.Tile[[1, 16], pl.INT32, pl.Mem.Vec],
    table_flat: pl.Tile[[128], pl.UINT16, pl.Mem.Vec],
    panel: pl.Scalar[pl.INDEX],
    width: pl.constexpr,
):
    """Gather 32 packed rows and expand E4M3FN magnitudes with their BF16 scales."""
    largest = pl.tile.read(summary, [0, panel * 2])
    if largest < 0:
        empty = pl.tile.full([32, 512], dtype=pl.BF16, value=0.0)
        pl.system.tpush_to_aic(empty, split=1, id=1)
    else:
        start = pl.tile.read(token_ids, [0, panel * 32])
        difference32 = pl.tile.read(summary, [0, panel * 2 + 1])
        raw = pl.tile.full([32, 544], dtype=pl.UINT8, value=0)
        if start >= 0 and start <= 2147483616 and difference32 == 0:
            raw = pl.tile.gather_row(
                raw, cache, [0, 0], [pl.cast(start, pl.INDEX), 0], [32, 544]
            )
        else:
            for row in pl.range(32):
                slot = pl.tile.read(token_ids, [0, panel * 32 + row])
                if slot >= 0:
                    raw = pl.tile.gather_row(
                        raw, cache, [row, 0], [pl.cast(slot, pl.INDEX), 0], [1, 544]
                    )
        bytes_flat = pl.reinterpret_view(raw, pl.INT8, shape=[17408])
        factors = pl.reinterpret_view(raw, pl.UINT16, shape=[8704])
        kv = pl.tile.create([32, 512], dtype=pl.BF16, target_memory=pl.Mem.Vec)
        kv_flat = pl.reshape(kv, [16384])
        with pl.reg_scope():
            scale_mask = pl.reg.full_mask(lanes=128)
            positive_codes = pl.reg.load(table_flat, 0, lanes=128)
            low_bits = pl.reg.broadcast(127, lanes=128, dtype=pl.UINT16)
            sign_bit = pl.reg.broadcast(32768, lanes=128, dtype=pl.UINT16)
            for cache_row in pl.hardware_loop(32):
                for channel_chunk in pl.hardware_loop(4):
                    payload_offset = cache_row * 544 + channel_chunk * 128
                    codes = pl.reg.load(bytes_flat, payload_offset, lanes=128)
                    signed_codes = pl.reg.convert(codes, dtype=pl.INT16)
                    table_indices = pl.reg.interpret_cast(signed_codes, dtype=pl.UINT16)
                    magnitude = pl.reg.bitwise_and(table_indices, low_bits, scale_mask)
                    sign16 = pl.reg.bitwise_and(table_indices, sign_bit, scale_mask)
                    magnitude16 = pl.reg.gather_lanes(positive_codes, magnitude)
                    result_bits = pl.reg.bitwise_or(magnitude16, sign16, scale_mask)
                    payload_values = pl.reg.interpret_cast(result_bits, dtype=pl.BF16)
                    scale_bits = pl.reg.load(
                        factors, cache_row * 272 + 256 + channel_chunk * 4, lanes=4
                    )
                    expanded_scale_bits = pl.reg.group_broadcast(scale_bits, lanes=128)
                    mx_scale = pl.reg.interpret_cast(expanded_scale_bits, dtype=pl.BF16)
                    decoded_values = pl.reg.mul(payload_values, mx_scale, scale_mask)
                    stored_kv = pl.reg.store(
                        kv_flat, cache_row * 512 + channel_chunk * 128, decoded_values
                    )
        pl.system.tpush_to_aic(kv, split=1, id=1)


@pl.jit.incore(level=pl.Level.AIV)
def dspark_vector(
    q: pl.Tensor,
    cache: pl.Tensor,
    ids: pl.Tensor,
    sink: pl.Tensor,
    out: pl.Out[pl.Tensor],
    n: pl.Scalar[pl.INT32],
    heads: pl.Scalar[pl.INT32],
):
    pl.func_attr({"split_aiv": True, "dual_aiv_dispatch": True})
    s_buf = pl.system.reserve_buffer(name="scores", size=DSPARK_SCORE_BYTES)
    v_buf = pl.system.reserve_buffer(name="values", size=DSPARK_VALUE_BYTES)
    kv_peer = pl.system.import_peer_buffer(name="kv", peer_func="dspark_cube")
    p_peer = pl.system.import_peer_buffer(name="prob", peer_func="dspark_cube")
    pl.system.aiv_initialize_pipe(s_buf, dir_mask=1, slot_size=DSPARK_SCORE_SLOT, slot_num=DSPARK_SCORE_SLOTS, id=0)
    pl.system.aiv_initialize_pipe(v2c_consumer_buf=kv_peer, dir_mask=2, slot_size=65536, slot_num=3, id=1)
    pl.system.aiv_initialize_pipe(v2c_consumer_buf=p_peer, dir_mask=2, slot_size=DSPARK_PROB_BYTES, slot_num=1, id=2)
    pl.system.aiv_initialize_pipe(v_buf, dir_mask=1, slot_size=DSPARK_VALUE_SLOT, slot_num=DSPARK_VALUE_SLOTS, id=3)
    worker = pl.tile.get_block_idx()
    lane = pl.tile.get_subblock_idx()
    stride = pl.max(1, pl.min(n, 32))
    # Convert the 128 nonnegative E4M3FN encodings once per worker.
    pairs = pl.tile.create([1, 64], dtype=pl.UINT16, target_memory=pl.Mem.Vec)
    code_pairs = pl.reshape(pairs, [64])
    with pl.reg_scope():
        lut_init_mask = pl.reg.full_mask(lanes=64)
        pair_number = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT16)
        even = pl.reg.shift_lefts(pair_number, 1, lut_init_mask)
        odd = pl.reg.adds(even, 1, lut_init_mask)
        high = pl.reg.shift_lefts(odd, 8, lut_init_mask)
        packed_pair = pl.reg.bitwise_or(even, high, lut_init_mask)
        written_codes = pl.reg.store(code_pairs, 0, packed_pair)
    table_bytes = pl.reinterpret_view(pairs, pl.INT8, shape=[1, 128])
    table_fp8 = pl.reinterpret_view(table_bytes, pl.FP8E4M3FN, shape=[1, 128])
    table_bf16 = pl.cast(table_fp8, pl.BF16, mode="rint")
    table_flat = pl.reinterpret_view(table_bf16, pl.UINT16, shape=[128])
    for token in pl.range(worker, n, stride):
        token_ids, summary = _dspark_slot_panels(ids, token, 192)
        all_slots = pl.reshape(token_ids, [192])
        for stage in pl.range(3):
            if token == worker or stage > 0:
                _dspark_publish_kv(cache, token_ids, summary, table_flat, stage * 2 + lane, 192)
        # Rows hold the final normalization and the two online-softmax numerator corrections.
        state = pl.tile.create([3, DSPARK_STATE_COLS], dtype=pl.FP32, target_memory=pl.Mem.Vec)
        state_flat = pl.reshape(state, [3 * DSPARK_STATE_COLS])
        if (not M16_DRAFT_ENABLED) or lane == 0:
            score_tile = pl.tile.create([3 * DSPARK_SCORE_PANEL_ROWS, 64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
            for panel in pl.range(3):
                score_in = pl.system.tpop_from_aic(
                    shape=[DSPARK_SCORE_PANEL_ROWS, 64], dtype=pl.FP32, split=DSPARK_HEAD_SPLIT, id=0,
                )
                score_tile[panel * DSPARK_SCORE_PANEL_ROWS : panel * DSPARK_SCORE_PANEL_ROWS + DSPARK_SCORE_PANEL_ROWS, :] = score_in
                pl.system.tfree_to_aic(score_in, id=0)
            scores_flat = pl.reshape(score_tile, [3 * DSPARK_SCORE_PANEL_STRIDE])
            probabilities = pl.tile.full([DSPARK_SCORE_PANEL_ROWS, 192], dtype=pl.BF16, value=0.0)
            probabilities = pl.tile.move(probabilities, target_memory=pl.Mem.Vec)
            probs_flat = pl.reshape(probabilities, [DSPARK_SCORE_PANEL_ROWS * 192])
            if M16_DRAFT_ENABLED:
                sinks = pl.tile.full([1, DSPARK_STATE_COLS], dtype=pl.FP32, value=0.0)
                for sink_head in pl.range(DSPARK_LANE_HEADS):
                    head_sink = pl.tensor.read(sink, [0, sink_head])
                    pl.tile.write(sinks, [0, sink_head], head_sink)
            elif LOCAL_H < QUERY_HEAD_TILE:
                sinks = pl.tile.full([1, DSPARK_STATE_COLS], dtype=pl.FP32, value=0.0)
                sink_count = pl.max(0, pl.min(DSPARK_LANE_HEADS, LOCAL_H - lane * DSPARK_LANE_HEADS))
                for sink_head in pl.range(sink_count):
                    head_sink = pl.tensor.read(sink, [0, lane * DSPARK_LANE_HEADS + sink_head])
                    pl.tile.write(sinks, [0, sink_head], head_sink)
            else:
                sinks = pl.tile.load(sink, [0, lane * DSPARK_LANE_HEADS], [1, DSPARK_STATE_COLS], target_memory=pl.Mem.Vec)
            sink_flat = pl.reshape(sinks, [DSPARK_STATE_COLS])
            with pl.reg_scope():
                cols = pl.reg.full_mask(lanes=64)
                one = pl.reg.full_mask(lanes=1)
                floor = pl.reg.broadcast(-1e30, lanes=64, dtype=pl.FP32)
                indices_0 = pl.reg.load(all_slots, 0, lanes=64)
                valid_0 = pl.reg.compares(indices_0, 0, cols, predicate="ge")
                indices_1 = pl.reg.load(all_slots, 64, lanes=64)
                valid_1 = pl.reg.compares(indices_1, 0, cols, predicate="ge")
                indices_2 = pl.reg.load(all_slots, 128, lanes=64)
                valid_2 = pl.reg.compares(indices_2, 0, cols, predicate="ge")
                for head in pl.hardware_loop(DSPARK_LANE_HEADS):
                    dots_0 = pl.reg.load(scores_flat, head * 64, lanes=64)
                    logits_0 = pl.reg.muls(dots_0, SOFTMAX_SCALE, cols)
                    masked_0 = pl.reg.select(valid_0, logits_0, floor)
                    peak_0 = pl.reg.reduce_max(masked_0, cols)
                    dots_1 = pl.reg.load(scores_flat, DSPARK_SCORE_PANEL_STRIDE + head * 64, lanes=64)
                    logits_1 = pl.reg.muls(dots_1, SOFTMAX_SCALE, cols)
                    masked_1 = pl.reg.select(valid_1, logits_1, floor)
                    peak_1 = pl.reg.reduce_max(masked_1, cols)
                    dots_2 = pl.reg.load(scores_flat, 2 * DSPARK_SCORE_PANEL_STRIDE + head * 64, lanes=64)
                    logits_2 = pl.reg.muls(dots_2, SOFTMAX_SCALE, cols)
                    masked_2 = pl.reg.select(valid_2, logits_2, floor)
                    peak_2 = pl.reg.reduce_max(masked_2, cols)
                    peak_floor = pl.reg.broadcast(-1e30, lanes=1, dtype=pl.FP32)
                    running_0 = pl.reg.maximum(peak_floor, peak_0, one)
                    max_0 = pl.reg.broadcast(running_0, lanes=64, dtype=pl.FP32)
                    weight_0 = pl.reg.expdif(logits_0, max_0, valid_0)
                    sum_0 = pl.reg.reduce_sum(weight_0, cols, reassoc=True)
                    prob_0 = pl.reg.convert(weight_0, dtype=pl.BF16, rounding="R", saturate=False)
                    write_p_0 = pl.reg.store(probs_flat, head * 192, prob_0)
                    running_1 = pl.reg.maximum(running_0, peak_1, one)
                    max_1 = pl.reg.broadcast(running_1, lanes=64, dtype=pl.FP32)
                    weight_1 = pl.reg.expdif(logits_1, max_1, valid_1)
                    sum_1 = pl.reg.reduce_sum(weight_1, cols, reassoc=True)
                    prob_1 = pl.reg.convert(weight_1, dtype=pl.BF16, rounding="R", saturate=False)
                    write_p_1 = pl.reg.store(probs_flat, head * 192 + 64, prob_1)
                    corr_1 = pl.reg.expdif(running_0, running_1, one)
                    write_c_1 = pl.reg.store(state_flat, DSPARK_STATE_COLS + head, corr_1)
                    scaled_1 = pl.reg.mul(sum_0, corr_1, one)
                    den_1 = pl.reg.add(scaled_1, sum_1, one)
                    running_2 = pl.reg.maximum(running_1, peak_2, one)
                    max_2 = pl.reg.broadcast(running_2, lanes=64, dtype=pl.FP32)
                    weight_2 = pl.reg.expdif(logits_2, max_2, valid_2)
                    sum_2 = pl.reg.reduce_sum(weight_2, cols, reassoc=True)
                    prob_2 = pl.reg.convert(weight_2, dtype=pl.BF16, rounding="R", saturate=False)
                    write_p_2 = pl.reg.store(probs_flat, head * 192 + 128, prob_2)
                    corr_2 = pl.reg.expdif(running_1, running_2, one)
                    write_c_2 = pl.reg.store(state_flat, 2 * DSPARK_STATE_COLS + head, corr_2)
                    scaled_2 = pl.reg.mul(den_1, corr_2, one)
                    den_2 = pl.reg.add(scaled_2, sum_2, one)
                    sink_value = pl.reg.load(sink_flat, head, lanes=1)
                    final_peak = pl.reg.maximum(running_2, sink_value, one)
                    weight_scale = pl.reg.expdif(running_2, final_peak, one)
                    sink_weight = pl.reg.expdif(sink_value, final_peak, one)
                    scaled_sum = pl.reg.mul(den_2, weight_scale, one)
                    final_sum = pl.reg.add(scaled_sum, sink_weight, one)
                    safe_sum = pl.reg.maximums(final_sum, 1.0, one)
                    ratio = pl.reg.div(weight_scale, safe_sum, one)
                    norm_written = pl.reg.store(state_flat, head, ratio)
            pl.system.tpush_to_aic(probabilities, split=DSPARK_HEAD_SPLIT, id=2)
        # Stage the next K64 while the cube computes the current PV products.
        if token + stride < n:
            next_ids, next_summary = _dspark_slot_panels(ids, token + stride, 64)
            _dspark_publish_kv(cache, next_ids, next_summary, table_flat, lane, 64)
        if (not M16_DRAFT_ENABLED) or lane == 0:
            first = pl.system.tpop_from_aic(
                shape=[DSPARK_SCORE_PANEL_ROWS, 512], dtype=pl.FP32, split=DSPARK_HEAD_SPLIT, id=3,
            )
            numerator = pl.tile.move(first, pl.Mem.Vec)
            pl.system.tfree_to_aic(first, id=3)
            numerator_flat = pl.reshape(numerator, [DSPARK_SCORE_PANEL_ROWS * 512])
            with pl.reg_scope():
                mask = pl.reg.full_mask(lanes=64)
                for head in pl.hardware_loop(DSPARK_LANE_HEADS):
                    correction = pl.reg.load(state_flat, DSPARK_STATE_COLS + head, lanes=1)
                    factor = pl.reg.broadcast(correction, lanes=64, dtype=pl.FP32)
                    for chunk in pl.hardware_loop(8):
                        offset = head * 512 + chunk * 64
                        initial = pl.reg.load(numerator_flat, offset, lanes=64)
                        weighted = pl.reg.mul(initial, factor, mask)
                        stored = pl.reg.store(numerator_flat, offset, weighted)
            second = pl.system.tpop_from_aic(
                shape=[DSPARK_SCORE_PANEL_ROWS, 512], dtype=pl.FP32, split=DSPARK_HEAD_SPLIT, id=3,
            )
            pair = pl.tile.add(numerator, second)
            pl.system.tfree_to_aic(second, id=3)
            pair_flat = pl.reshape(pair, [DSPARK_SCORE_PANEL_ROWS * 512])
            with pl.reg_scope():
                pair_mask = pl.reg.full_mask(lanes=64)
                for pair_head in pl.hardware_loop(DSPARK_LANE_HEADS):
                    pair_correction = pl.reg.load(state_flat, 2 * DSPARK_STATE_COLS + pair_head, lanes=1)
                    pair_factor = pl.reg.broadcast(pair_correction, lanes=64, dtype=pl.FP32)
                    for pair_chunk in pl.hardware_loop(8):
                        pair_offset = pair_head * 512 + pair_chunk * 64
                        pair_initial = pl.reg.load(pair_flat, pair_offset, lanes=64)
                        pair_weighted = pl.reg.mul(pair_initial, pair_factor, pair_mask)
                        pair_stored = pl.reg.store(pair_flat, pair_offset, pair_weighted)
            third = pl.system.tpop_from_aic(
                shape=[DSPARK_SCORE_PANEL_ROWS, 512], dtype=pl.FP32, split=DSPARK_HEAD_SPLIT, id=3,
            )
            total = pl.tile.add(pair, third)
            pl.system.tfree_to_aic(third, id=3)
            total_flat = pl.reshape(total, [DSPARK_SCORE_PANEL_ROWS * 512])
            res = pl.tile.create([DSPARK_LANE_HEADS, 512], dtype=pl.BF16, target_memory=pl.Mem.Vec)
            output_flat = pl.reshape(res, [DSPARK_LANE_HEADS * 512])
            with pl.reg_scope():
                final_mask = pl.reg.full_mask(lanes=64)
                for final_head in pl.hardware_loop(DSPARK_LANE_HEADS):
                    inv = pl.reg.load(state_flat, final_head, lanes=1)
                    norm = pl.reg.broadcast(inv, lanes=64, dtype=pl.FP32)
                    for final_chunk in pl.hardware_loop(8):
                        final_offset = final_head * 512 + final_chunk * 64
                        accumulated = pl.reg.load(total_flat, final_offset, lanes=64)
                        normalized = pl.reg.mul(accumulated, norm, final_mask)
                        rounded_out = pl.reg.convert(normalized, dtype=pl.BF16, rounding="R", saturate=False)
                        stored_out = pl.reg.store(output_flat, final_offset, rounded_out)
            if M16_DRAFT_ENABLED:
                pl.tile.store(res, [token * LOCAL_H, 0], out)
            elif heads == 64:
                pl.tile.store(res, [token * LOCAL_H + lane * 32, 0], out)
            elif heads > lane * 32:
                valid_heads = pl.min(pl.cast(heads, pl.INDEX) - lane * 32, 32)
                active_result = pl.tile.set_validshape(res, valid_heads, 512)
                pl.tile.store(active_result, [token * LOCAL_H + lane * 32, 0], out)
    return out


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def dspark_group(
    q: pl.Tensor,
    cache: pl.Tensor,
    ids: pl.Tensor,
    sink: pl.Tensor,
    out: pl.Out[pl.Tensor],
    n: pl.Scalar[pl.INT32],
    heads: pl.Scalar[pl.INT32],
):
    out = dspark_cube(q, cache, ids, sink, out, n, heads)
    out = dspark_vector(q, cache, ids, sink, out, n, heads)
    return out


@pl.jit.inline(auto_scope=False)
def dspark_attention(
    query: pl.Tensor[[MOE_TOKENS, LOCAL_H * HEAD_DIM], pl.BF16],
    cache: pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8],
    indices: pl.Tensor[[MOE_TOKENS, DSPARK_SWA_INDEX_WIDTH], pl.INT32],
    sink: pl.Tensor[[LOCAL_H], pl.FP32],
    output: pl.Tensor[[MOE_TOKENS, LOCAL_H * HEAD_DIM], pl.BF16],
    num_tokens: pl.Scalar[pl.INT32],
):
    if LOCAL_H < QUERY_HEAD_TILE:
        padded_query = pl.create_tensor([MOE_TOKENS, QUERY_HEAD_TILE * HEAD_DIM], dtype=pl.BF16)
        for row in pl.spmd(num_tokens, name_hint="dspark_pad_heads"):
            padded = pl.full([1, QUERY_HEAD_TILE * HEAD_DIM], dtype=pl.BF16, value=0.0)
            active_query = query[row : row + 1, :]
            padded[:, :LOCAL_H * HEAD_DIM] = active_query
            padded_query[row : row + 1, :] = padded
        dspark_attention_padded(padded_query, cache, indices, sink, output, num_tokens)
    else:
        dspark_attention_padded(query, cache, indices, sink, output, num_tokens)


@pl.jit.inline(auto_scope=False)
def dspark_attention_padded(
    padded_query: pl.Tensor[[MOE_TOKENS, QUERY_HEAD_TILE * HEAD_DIM], pl.BF16],
    cache: pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8],
    indices: pl.Tensor[[MOE_TOKENS, DSPARK_SWA_INDEX_WIDTH], pl.INT32],
    sink: pl.Tensor[[LOCAL_H], pl.FP32],
    output: pl.Tensor[[MOE_TOKENS, LOCAL_H * HEAD_DIM], pl.BF16],
    num_tokens: pl.Scalar[pl.INT32],
):
    query_heads = pl.reshape(padded_query, [MOE_TOKENS * QUERY_HEAD_TILE, HEAD_DIM])
    cache_row_count = pl.tensor.dim(cache, 0) * 128
    cache_rows = pl.reshape(cache, [cache_row_count, WINDOW_CACHE_BYTES])
    output_heads = pl.reshape(output, [MOE_TOKENS * LOCAL_H, HEAD_DIM])
    sink_heads = pl.reshape(sink, [1, LOCAL_H])
    workers = pl.max(1, pl.min(num_tokens, 32))
    with pl.spmd(workers, name_hint="dspark_attention"):
        dspark_group(query_heads, cache_rows, indices, sink_heads, output_heads, num_tokens, LOCAL_H)


@pl.jit.inline(auto_scope=False)
def dspark_context_kv(
    kv_input_payload: pl.Tensor,
    kv_input_scales: pl.Tensor,
    wkv: pl.Tensor[[D, HEAD_DIM], pl.FP8E4M3FN],
    wkv_scale: pl.Tensor[[D // 32, HEAD_DIM], pl.FP8E8M0],
    kv_norm_weight: pl.Tensor,
    rope_cos: pl.Tensor,
    rope_sin: pl.Tensor,
    context_slots: pl.Tensor,
    window_cache: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
):
    """Project shared quantized context inputs through one layer's own weights."""
    tokens = pl.tensor.dim(context_slots, 0)
    projected = pl.create_tensor([tokens, HEAD_DIM], dtype=pl.BF16)
    kv_proj(
        kv_input_payload, kv_input_scales,
        wkv, wkv_scale,
        projected, num_tokens,
    )
    window_publish(
        projected, kv_norm_weight, rope_cos, rope_sin,
        context_slots, window_cache,
        num_tokens,
    )
    return window_cache


@pl.jit.inline(auto_scope=False)
def dspark_attn(
    x_hc: pl.Tensor[[MOE_TOKENS, HC_MULT, D], pl.FP32],
    incoming_pre_mix: pl.Tensor[[MOE_TOKENS, HC_MULT], pl.FP32],
    hc_attn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[3], pl.FP32],
    hc_attn_base: pl.Tensor[[MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[D], pl.BF16],
    wq_a: pl.Tensor[[D, Q_LORA], pl.FP8E4M3FN],
    wq_a_scale: pl.Tensor[[D // 32, Q_LORA], pl.FP8E8M0],
    q_norm_weight: pl.Tensor[[Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN],
    wq_b_scale: pl.Tensor[[Q_LORA // 32, LOCAL_H * HEAD_DIM], pl.FP8E8M0],
    wkv: pl.Tensor[[D, HEAD_DIM], pl.FP8E4M3FN],
    wkv_scale: pl.Tensor[[D // 32, HEAD_DIM], pl.FP8E8M0],
    kv_norm_weight: pl.Tensor[[HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[LOCAL_O_GROUPS * O_GROUP_IN, O_LORA], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[LOCAL_O_GROUPS * O_GROUP_IN // 32, O_LORA], pl.FP8E8M0],
    wo_b: pl.Tensor[[LOCAL_O_WIDTH, D], pl.FP8E4M3FN],
    wo_b_scale: pl.Tensor[[LOCAL_O_WIDTH // 32, D], pl.FP8E8M0],
    rope_cos: pl.Tensor[[MOE_TOKENS, ROPE_DIM // 2], pl.FP32],
    rope_sin: pl.Tensor[[MOE_TOKENS, ROPE_DIM // 2], pl.FP32],
    window_slots: pl.Tensor[[MOE_TOKENS], pl.INT64],
    window_indices: pl.Tensor[[MOE_TOKENS, DSPARK_SWA_INDEX_WIDTH], pl.INT32],
    window_cache: pl.InOut[pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    attention_pre_mix: pl.Out[pl.Tensor[[MOE_TOKENS, HC_MULT], pl.FP32]],
    attention_hidden: pl.Out[pl.Tensor[[MOE_TOKENS, HC_MULT, D], pl.FP32]],
    num_tokens: pl.Scalar[pl.INT32],
    mesh_window: pld.DistributedTensor,
    mesh_signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32],
    collapsed: pl.Tensor, sq_partials: pl.Tensor, use_collapsed: pl.Scalar[pl.BOOL],
    moe_collapsed: pl.Tensor, moe_sq: pl.Tensor,
):
    """Run HC pre-mix, query attention, output projection, and HC post."""
    window_cache.bind_dynamic(0, ORI_BLOCKS_DYN)
    x_norm = pl.create_tensor([MOE_TOKENS, D], dtype=pl.BF16)
    proj_payload, proj_scales, inv_rms = attention_norm_quant(
        x_hc, incoming_pre_mix, attn_norm_weight, x_norm, num_tokens, collapsed, sq_partials, use_collapsed, False,
    )
    qr = pl.create_tensor([MOE_TOKENS, Q_LORA], dtype=pl.BF16)
    q = pl.create_tensor([MOE_TOKENS, QUERY_HEAD_TILE * HEAD_DIM], dtype=pl.BF16)
    _qb_p, _qb_s, q_b_ready = qkv_proj_rope_padded(
        proj_payload, proj_scales,
        wq_a, wq_a_scale, q_norm_weight, wq_b, wq_b_scale,
        wkv, wkv_scale, kv_norm_weight,
        rope_cos, rope_sin, window_slots, window_cache,
        qr, q, num_tokens,
    )
    attention_output = pl.create_tensor([MOE_TOKENS, LOCAL_H * HEAD_DIM], dtype=pl.BF16)
    dspark_attention_padded(q, window_cache, window_indices, attn_sink, attention_output, num_tokens)

    partials = hc_linear_after(x_hc, hc_attn_fn, HF32_LINEAR_T_TILE, HF32_LINEAR_K_L0_TILE, q_b_ready)

    post_mix = pl.create_tensor([MOE_TOKENS, HC_MULT], dtype=pl.FP32)
    residual_mix = pl.create_tensor([MOE_TOKENS, HC_MULT, HC_MULT], dtype=pl.FP32)
    hc_sinkhorn(inv_rms, partials, hc_attn_scale, hc_attn_base, attention_pre_mix, post_mix, residual_mix)
    if (
        TP_SIZE == 8
        and DRAFT_T == 5
        and pl.system.available_cluster_count() >= D // O_OUT_TILE
        and pl.system.available_aiv_count() >= 2 * pl.system.available_cluster_count()
    ):
        payload = pl.create_tensor([LOCAL_O_GROUPS * T_PAD, O_GROUP_IN], dtype=pl.FP8E4M3FN)
        scales = pl.create_tensor([LOCAL_O_GROUPS, T_PAD * (O_GROUP_IN // 32)], dtype=pl.FP8E8M0)
        latent = pl.create_tensor([T_PAD, LOCAL_O_WIDTH], dtype=pl.FP8E4M3FN)
        latent_scales = pl.create_tensor([1, T_PAD * (LOCAL_O_WIDTH // 32)], dtype=pl.FP8E8M0)
        partial = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
        partial = draft_output_projection(
            attention_output, wo_a, wo_a_scale, wo_b, wo_b_scale, rope_cos, rope_sin, num_tokens,
            payload, scales, latent, latent_scales, partial,
        )
        all_reduce_mesh_hc_post_collapse(
            partial, x_hc, post_mix, residual_mix, attention_hidden, mesh_window, mesh_signal, rank, epoch, DRAFT_T,
            attention_pre_mix, moe_collapsed, moe_sq, True, collapse=True,
            draft_hidden=moe_collapsed, draft_column=0, draft_rows=0, emit_draft=False,
        )
    else:
        o_proj_hc_post(
            attention_output, wo_a, wo_a_scale, wo_b, wo_b_scale, rope_cos, rope_sin,
            x_hc, post_mix, residual_mix, attention_hidden, num_tokens,
            mesh_window, mesh_signal, rank, epoch, DRAFT_T,
            attention_pre_mix, moe_collapsed, moe_sq, active_only=True,
        )

    return attention_hidden, attention_pre_mix, window_cache
