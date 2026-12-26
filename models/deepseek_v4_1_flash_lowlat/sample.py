# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""Greedy, stochastic, and rejection sampling for DeepSeek-V4.1 logits."""

from pathlib import Path

if __name__ == "__main__" and not __package__:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "models.deepseek_v4_1_flash_lowlat"

import pypto.language as pl
import pypto.language.distributed as pld
from pypto.runtime import pto_isa_include_dir

from .comm_mesh import mesh_local_buffers
from .config import DSPARK_INCLUDE_DIR, HAS_OUTER_CALENDAR_HASH
from .config import FLASH as M

# model config
VOCAB = M.vocab_size
SAMPLED_IDS_PAD = 8


# tiling
SAMPLE_WORKERS_TILE = 64
TEMPERATURE_WIDTH_TILE = 808
SAMPLE_BLOCK_ROWS_TILE = 8
ARGMAX_WIDTH_TILE = 808
ARGMAX_ROWS_TILE = 8
FILTER_WIDTH_TILE = 1280
TOPK_ROW_WIDTH_TILE = 640
PROBE_WIDTH_TILE = SAMPLE_BLOCK_ROWS_TILE * TOPK_ROW_WIDTH_TILE
FILTER_LANE_TILE = FILTER_WIDTH_TILE // SAMPLE_BLOCK_ROWS_TILE
CATEGORICAL_WIDTH_TILE = 256
# One aligned FP32 line stores five consecutive block masses; the rest is padding.
PROPOSAL_BLOCKS_PER_PANEL = 5
PROPOSAL_MASS_STRIDE = 8
PROPOSAL_PANEL_WIDTH = PROPOSAL_BLOCKS_PER_PANEL * CATEGORICAL_WIDTH_TILE
ARGMAX_BLOCK_TILE = ARGMAX_ROWS_TILE * ARGMAX_WIDTH_TILE

# Boundary searches over FP32 bit patterns.
TOPK_SEARCH_STEPS = 32
TOPP_SEARCH_STEPS = 30
TOPP_ABOVE_ONE_BITS = 0x3F800001

# sampling constants
FP32_NEG_INF = -3.4028234663852886e38
SAMPLING_EPS = 1e-5
HASH_MULTIPLIER = 0x045D9F3B
POSITION_MULTIPLIER = 65537
UINT23_SCALE = 1.0 / 8388608.0
GREEDY_INDEX_SENTINEL = 1073741824


@pl.jit.inline
def _greedy_sample_logits(
    logits_grid: pl.Tensor,
    row: pl.Scalar[pl.INDEX],
):
    """Select the first maximum token id from one full-vocabulary logits row."""
    row_base = row * (VOCAB // ARGMAX_WIDTH_TILE)
    running_max = pl.full([ARGMAX_ROWS_TILE, ARGMAX_WIDTH_TILE], dtype=pl.FP32, value=FP32_NEG_INF)
    running_base = pl.full([ARGMAX_ROWS_TILE, ARGMAX_WIDTH_TILE], dtype=pl.INT32, value=0)
    for block in pl.range(VOCAB // ARGMAX_WIDTH_TILE // ARGMAX_ROWS_TILE):
        block_row = row_base + block * ARGMAX_ROWS_TILE
        scores = logits_grid[block_row : block_row + ARGMAX_ROWS_TILE, 0:ARGMAX_WIDTH_TILE]
        is_newer = pl.cmp(scores, running_max, cmp_type=4)
        newer = pl.cast(is_newer, target_type=pl.INT32)
        running_max = pl.maximum(running_max, scores)
        block_base = pl.cast(block * ARGMAX_ROWS_TILE * ARGMAX_WIDTH_TILE, pl.INT32)
        to_new = pl.add(pl.neg(running_base), block_base)
        running_base = pl.add(running_base, pl.mul(newer, to_new))

    lane_maxima = pl.row_max(running_max)
    lane_zeros = pl.full([ARGMAX_ROWS_TILE, ARGMAX_WIDTH_TILE], dtype=pl.FP32, value=0.0)
    lane_broadcast = pl.row_expand_add(lane_zeros, lane_maxima)
    best_value = pl.read(pl.col_max(lane_broadcast), [0, 0])

    ramp_zeros = pl.full([ARGMAX_ROWS_TILE, ARGMAX_WIDTH_TILE], dtype=pl.INT32, value=0)
    column_ids = pl.arange(0, [1, ARGMAX_WIDTH_TILE], dtype=pl.INT32)
    column_ramp = pl.col_expand(ramp_zeros, column_ids)
    flat_index = pl.add(running_base, column_ramp)
    is_max = pl.cmp(running_max, best_value, cmp_type=0)
    hit = pl.cast(is_max, target_type=pl.INT32)
    index_sentinel = pl.cast(GREEDY_INDEX_SENTINEL, pl.INT32)
    negative_index_sentinel = pl.cast(-GREEDY_INDEX_SENTINEL, pl.INT32)
    offset_index = pl.add(flat_index, negative_index_sentinel)
    candidates = pl.add(pl.mul(hit, offset_index), index_sentinel)
    lane_indices = pl.row_min(candidates)
    best_index = pl.read(lane_indices, [0, 0])
    for lane in pl.range(1, ARGMAX_ROWS_TILE):
        lane_term = pl.cast(lane * ARGMAX_WIDTH_TILE, pl.INT32)
        lane_best = pl.read(lane_indices, [lane, 0]) + lane_term
        best_index = pl.min(best_index, lane_best)
    return best_index


@pl.jit.inline
def _row_max(
    logits: pl.Tensor,
    row: pl.Scalar[pl.INDEX],
):
    maxima = pl.full([SAMPLE_BLOCK_ROWS_TILE, TEMPERATURE_WIDTH_TILE], dtype=pl.FP32, value=FP32_NEG_INF)
    block_width = SAMPLE_BLOCK_ROWS_TILE * TEMPERATURE_WIDTH_TILE
    for vocab_tile in pl.pipeline(0, VOCAB // block_width, 1, stage=2):
        start = vocab_tile * block_width
        flat_scores = logits[row : row + 1, start : start + block_width]
        scores = pl.reshape(flat_scores, [SAMPLE_BLOCK_ROWS_TILE, TEMPERATURE_WIDTH_TILE])
        maxima = pl.maximum(maxima, scores)
    lane_maxima = pl.row_max(maxima)
    row_max = pl.cast(FP32_NEG_INF, pl.FP32)
    for lane in pl.range(SAMPLE_BLOCK_ROWS_TILE):
        row_max = pl.max(row_max, pl.read(lane_maxima, [lane, 0]))
    return row_max


@pl.jit.inline
def _scale_logits(
    logits: pl.Tensor,
    row: pl.Scalar[pl.INDEX],
    scaled_logits: pl.Tensor,
    scratch_row: pl.Scalar[pl.INDEX],
    row_max: pl.Scalar[pl.FP32],
    temperature: pl.Scalar[pl.FP32],
):
    block_width = SAMPLE_BLOCK_ROWS_TILE * TEMPERATURE_WIDTH_TILE
    for vocab_tile in pl.range(VOCAB // block_width):
        start = vocab_tile * block_width
        flat_scores = logits[row : row + 1, start : start + block_width]
        centered_scores = pl.sub(flat_scores, row_max)
        scaled_scores = pl.div(centered_scores, temperature)
        scaled_logits[scratch_row : scratch_row + 1, start : start + block_width] = scaled_scores
    return scaled_logits


@pl.jit.inline
def _apply_top_k_row(
    scaled_logits: pl.Tensor,
    top_k: pl.Scalar[pl.INT32],
    row: pl.Scalar[pl.INDEX],
    fast_verify: pl.constexpr = False,
):
    # Signed IEEE magnitude keys preserve finite FP32 order, including zero ties.
    search_lower = pl.cast(-2139095039, pl.INT64)
    search_upper = pl.cast(2139095039, pl.INT64)
    tail_rows = VOCAB // TOPK_ROW_WIDTH_TILE % SAMPLE_BLOCK_ROWS_TILE
    tail_start = VOCAB // PROBE_WIDTH_TILE * PROBE_WIDTH_TILE
    tail_flat = scaled_logits[row : row + 1, tail_start : VOCAB]
    tail_scores = pl.reshape(tail_flat, [tail_rows, TOPK_ROW_WIDTH_TILE])
    tail_padded = pl.full([SAMPLE_BLOCK_ROWS_TILE, TOPK_ROW_WIDTH_TILE], dtype=pl.FP32, value=FP32_NEG_INF)
    tail_padded[:tail_rows, :] = tail_scores
    cutoff_found = pl.cast(0, pl.INT32)
    for search_step in pl.range(TOPK_SEARCH_STEPS):
        if cutoff_found == 0:
            midpoint = search_lower + (search_upper - search_lower + pl.cast(1, pl.INT64)) // pl.cast(2, pl.INT64)
            pivot_bits_scalar = pl.cast(midpoint, pl.INT32)
            if midpoint < 0:
                pivot_bits_scalar = pl.cast(-midpoint - pl.cast(2147483648, pl.INT64), pl.INT32)
            pivot_bits = pl.full([8, 8], dtype=pl.INT32, value=0)
            pl.write(pivot_bits, [0, 0], pivot_bits_scalar)
            pivot_values = pl.reinterpret_view(pivot_bits, pl.FP32)
            pivot = pl.read(pivot_values, [0, 0])
            tail_mask = pl.cmp(tail_padded, pivot, cmp_type=5)
            tail_counts = pl.row_sum(tail_mask)
            counts = pl.mul(tail_counts, 0.0)
            for count_block in pl.range(VOCAB // PROBE_WIDTH_TILE):
                count_start = count_block * PROBE_WIDTH_TILE
                count_flat = scaled_logits[row : row + 1, count_start : count_start + PROBE_WIDTH_TILE]
                count_scores = pl.reshape(count_flat, [SAMPLE_BLOCK_ROWS_TILE, TOPK_ROW_WIDTH_TILE])
                count_mask = pl.cmp(count_scores, pivot, cmp_type=5)
                count_rows = pl.row_sum(count_mask)
                counts = pl.add(counts, count_rows)
            count = pl.cast(0, pl.INT32)
            for lane in pl.range(SAMPLE_BLOCK_ROWS_TILE):
                count = count + pl.cast(pl.read(counts, [lane, 0]), pl.INT32)
            for lane in pl.range(tail_rows):
                count = count + pl.cast(pl.read(tail_counts, [lane, 0]), pl.INT32)
            if count >= top_k:
                search_lower = midpoint
            else:
                search_upper = midpoint - pl.cast(1, pl.INT64)
            if fast_verify:
                if count == top_k:
                    cutoff_found = pl.cast(1, pl.INT32)

    boundary_bits_scalar = pl.cast(search_lower, pl.INT32)
    if search_lower < 0:
        boundary_bits_scalar = pl.cast(-search_lower - pl.cast(2147483648, pl.INT64), pl.INT32)
    boundary_bits = pl.full([8, 8], dtype=pl.INT32, value=0)
    pl.write(boundary_bits, [0, 0], boundary_bits_scalar)
    boundary_values = pl.reinterpret_view(boundary_bits, pl.FP32)
    boundary = pl.read(boundary_values, [0, 0])

    greater_boundary_count = pl.cast(0, pl.INT32)
    for greater_block in pl.range(VOCAB // PROBE_WIDTH_TILE):
        greater_start = greater_block * PROBE_WIDTH_TILE
        greater_flat = scaled_logits[row : row + 1, greater_start : greater_start + PROBE_WIDTH_TILE]
        greater_scores = pl.reshape(greater_flat, [SAMPLE_BLOCK_ROWS_TILE, TOPK_ROW_WIDTH_TILE])
        greater_boundary_mask = pl.cmp(greater_scores, boundary, cmp_type=4)
        greater_boundary_rows = pl.row_sum(greater_boundary_mask)
        for greater_lane in pl.range(SAMPLE_BLOCK_ROWS_TILE):
            greater_lane_fp32 = pl.read(greater_boundary_rows, [greater_lane, 0])
            greater_lane_count = pl.cast(greater_lane_fp32, pl.INT32)
            greater_boundary_count = greater_boundary_count + greater_lane_count

    greater_tail_mask = pl.cmp(tail_padded, boundary, cmp_type=4)
    greater_tail_rows = pl.row_sum(greater_tail_mask)
    for greater_tail_lane in pl.range(tail_rows):
        greater_tail_fp32 = pl.read(greater_tail_rows, [greater_tail_lane, 0])
        greater_tail_count = pl.cast(greater_tail_fp32, pl.INT32)
        greater_boundary_count = greater_boundary_count + greater_tail_count

    boundary_keep_count = top_k - greater_boundary_count
    boundary_kept = pl.cast(0, pl.INT32)
    for mask_tile in pl.range(VOCAB // FILTER_WIDTH_TILE):
        mask_start = mask_tile * FILTER_WIDTH_TILE
        mask_scores_flat = scaled_logits[row : row + 1, mask_start : mask_start + FILTER_WIDTH_TILE]
        mask_scores = pl.reshape(mask_scores_flat, [SAMPLE_BLOCK_ROWS_TILE, FILTER_LANE_TILE])
        boundary_mask = pl.cmp(mask_scores, boundary, cmp_type=0)
        boundary_rows = pl.row_sum(boundary_mask)
        tile_boundary_count = pl.cast(0, pl.INT32)
        for boundary_lane in pl.range(SAMPLE_BLOCK_ROWS_TILE):
            lane_count_fp32 = pl.read(boundary_rows, [boundary_lane, 0])
            tile_boundary_count = tile_boundary_count + pl.cast(lane_count_fp32, pl.INT32)

        if boundary_kept + tile_boundary_count <= boundary_keep_count:
            keep_mask = pl.cmp(mask_scores, boundary, cmp_type=5)
            reject_mask = pl.cmp(mask_scores, boundary, cmp_type=2)
            kept_scores = pl.mul(mask_scores, keep_mask)
            rejected_scores = pl.mul(reject_mask, FP32_NEG_INF)
            filtered_scores = pl.add(kept_scores, rejected_scores)
            filtered_flat = pl.reshape(filtered_scores, [1, FILTER_WIDTH_TILE])
            scaled_logits[row : row + 1, mask_start : mask_start + FILTER_WIDTH_TILE] = filtered_flat
            boundary_kept = boundary_kept + tile_boundary_count
        elif boundary_kept >= boundary_keep_count:
            keep_mask = pl.cmp(mask_scores, boundary, cmp_type=4)
            reject_mask = pl.cmp(mask_scores, boundary, cmp_type=3)
            kept_scores = pl.mul(mask_scores, keep_mask)
            rejected_scores = pl.mul(reject_mask, FP32_NEG_INF)
            filtered_scores = pl.add(kept_scores, rejected_scores)
            filtered_flat = pl.reshape(filtered_scores, [1, FILTER_WIDTH_TILE])
            scaled_logits[row : row + 1, mask_start : mask_start + FILTER_WIDTH_TILE] = filtered_flat
        else:
            for mask_lane in pl.range(FILTER_WIDTH_TILE):
                mask_row = mask_lane // FILTER_LANE_TILE
                mask_column = mask_lane % FILTER_LANE_TILE
                token_score = pl.read(mask_scores, [mask_row, mask_column])
                if token_score < boundary:
                    pl.write(mask_scores, [mask_row, mask_column], FP32_NEG_INF)
                elif token_score == boundary:
                    if boundary_kept < boundary_keep_count:
                        boundary_kept = boundary_kept + pl.cast(1, pl.INT32)
                    else:
                        pl.write(mask_scores, [mask_row, mask_column], FP32_NEG_INF)
            filtered_flat = pl.reshape(mask_scores, [1, FILTER_WIDTH_TILE])
            scaled_logits[row : row + 1, mask_start : mask_start + FILTER_WIDTH_TILE] = filtered_flat
    return scaled_logits


@pl.jit.inline
def _top_p_mass(
    probabilities: pl.Tensor,
    row: pl.Scalar[pl.INDEX],
    pivot: pl.Scalar[pl.FP32],
):
    """Sum one row's probabilities greater than or equal to the pivot."""
    tail_start = VOCAB // PROBE_WIDTH_TILE * PROBE_WIDTH_TILE
    tail_rows = VOCAB // TOPK_ROW_WIDTH_TILE % SAMPLE_BLOCK_ROWS_TILE
    tail_flat = probabilities[row : row + 1, tail_start : VOCAB]
    tail_scores = pl.reshape(tail_flat, [tail_rows, TOPK_ROW_WIDTH_TILE])
    tail_pad = pl.full([SAMPLE_BLOCK_ROWS_TILE, TOPK_ROW_WIDTH_TILE], dtype=pl.FP32, value=0.0)
    tail_pad[0:tail_rows, :] = tail_scores
    tail_mass_mask = pl.cmp(tail_pad, pivot, cmp_type=5)
    masked_tail = pl.mul(tail_pad, tail_mass_mask)
    masses = pl.row_sum(masked_tail)
    for mass_block in pl.range(VOCAB // PROBE_WIDTH_TILE):
        mass_start = mass_block * PROBE_WIDTH_TILE
        mass_flat = probabilities[row : row + 1, mass_start : mass_start + PROBE_WIDTH_TILE]
        mass_scores = pl.reshape(mass_flat, [SAMPLE_BLOCK_ROWS_TILE, TOPK_ROW_WIDTH_TILE])
        mass_mask = pl.cmp(mass_scores, pivot, cmp_type=5)
        masked_scores = pl.mul(mass_scores, mass_mask)
        mass_rows = pl.row_sum(masked_scores)
        masses = pl.add(masses, mass_rows)
    mass = pl.cast(0.0, pl.FP32)
    for lane in pl.range(SAMPLE_BLOCK_ROWS_TILE):
        mass = mass + pl.read(masses, [lane, 0])
    return mass


@pl.jit.inline
def _next_probability_below(probabilities: pl.Tensor, row: pl.Scalar[pl.INDEX], upper: pl.Scalar[pl.FP32]):
    maxima = pl.full([SAMPLE_BLOCK_ROWS_TILE, TEMPERATURE_WIDTH_TILE], dtype=pl.FP32, value=0.0)
    for start in pl.range(0, VOCAB, ARGMAX_BLOCK_TILE):
        flat = probabilities[row : row + 1, start : start + ARGMAX_BLOCK_TILE]
        scores = pl.reshape(flat, [SAMPLE_BLOCK_ROWS_TILE, TEMPERATURE_WIDTH_TILE])
        below = pl.mul(scores, pl.cmp(scores, upper, cmp_type=2))
        maxima = pl.maximum(maxima, below)
    peak_lanes = pl.row_max(maxima)
    peak = pl.cast(0.0, pl.FP32)
    for lane in pl.range(SAMPLE_BLOCK_ROWS_TILE):
        peak = pl.max(peak, pl.read(peak_lanes, [lane, 0]))
    return peak


@pl.jit.inline
def _apply_top_p_row(
    scaled_logits: pl.Tensor,
    top_p: pl.Scalar[pl.FP32],
    probabilities: pl.Tensor,
    row: pl.Scalar[pl.INDEX],
    fast_verify: pl.constexpr = False,
):
    row_max = pl.cast(FP32_NEG_INF, pl.FP32)
    for max_block in pl.range(VOCAB // PROBE_WIDTH_TILE):
        max_start = max_block * PROBE_WIDTH_TILE
        max_flat = scaled_logits[row : row + 1, max_start : max_start + PROBE_WIDTH_TILE]
        max_scores = pl.reshape(max_flat, [SAMPLE_BLOCK_ROWS_TILE, TOPK_ROW_WIDTH_TILE])
        block_maxima = pl.row_max(max_scores)
        for max_lane in pl.range(SAMPLE_BLOCK_ROWS_TILE):
            lane_maximum = pl.read(block_maxima, [max_lane, 0])
            if lane_maximum > row_max:
                row_max = lane_maximum
    tail_start = VOCAB // PROBE_WIDTH_TILE * PROBE_WIDTH_TILE
    tail_rows = VOCAB // TOPK_ROW_WIDTH_TILE % SAMPLE_BLOCK_ROWS_TILE
    tail_flat = scaled_logits[row : row + 1, tail_start : VOCAB]
    tail_scores = pl.reshape(tail_flat, [tail_rows, TOPK_ROW_WIDTH_TILE])
    tail_max_pad = pl.full([SAMPLE_BLOCK_ROWS_TILE, TOPK_ROW_WIDTH_TILE], dtype=pl.FP32, value=FP32_NEG_INF)
    tail_max_pad[0:tail_rows, :] = tail_scores
    tail_maxima = pl.row_max(tail_max_pad)
    for tail_max_lane in pl.range(tail_rows):
        tail_maximum = pl.read(tail_maxima, [tail_max_lane, 0])
        if tail_maximum > row_max:
            row_max = tail_maximum

    normalizer = pl.cast(0.0, pl.FP32)
    for exp_block in pl.range(VOCAB // PROBE_WIDTH_TILE):
        exp_start = exp_block * PROBE_WIDTH_TILE
        exp_flat = scaled_logits[row : row + 1, exp_start : exp_start + PROBE_WIDTH_TILE]
        exp_scores = pl.reshape(exp_flat, [SAMPLE_BLOCK_ROWS_TILE, TOPK_ROW_WIDTH_TILE])
        shifted_scores = pl.sub(exp_scores, row_max)
        exp_scores = pl.exp(shifted_scores)
        exp_written = pl.reshape(exp_scores, [1, PROBE_WIDTH_TILE])
        probabilities[row : row + 1, exp_start : exp_start + PROBE_WIDTH_TILE] = exp_written
        exp_rows = pl.row_sum(exp_scores)
        for exp_lane in pl.range(SAMPLE_BLOCK_ROWS_TILE):
            lane_exponential = pl.read(exp_rows, [exp_lane, 0])
            normalizer = normalizer + lane_exponential
    tail_shifted = pl.sub(tail_scores, row_max)
    tail_exp = pl.exp(tail_shifted)
    tail_exp_written = pl.reshape(tail_exp, [1, tail_rows * TOPK_ROW_WIDTH_TILE])
    probabilities[row : row + 1, tail_start : VOCAB] = tail_exp_written
    tail_exp_pad = pl.full([SAMPLE_BLOCK_ROWS_TILE, TOPK_ROW_WIDTH_TILE], dtype=pl.FP32, value=0.0)
    tail_exp_pad[0:tail_rows, :] = tail_exp
    tail_exp_rows = pl.row_sum(tail_exp_pad)
    for tail_exp_lane in pl.range(tail_rows):
        tail_lane_exponential = pl.read(tail_exp_rows, [tail_exp_lane, 0])
        normalizer = normalizer + tail_lane_exponential

    for div_block in pl.range(VOCAB // PROBE_WIDTH_TILE):
        div_start = div_block * PROBE_WIDTH_TILE
        div_flat = probabilities[row : row + 1, div_start : div_start + PROBE_WIDTH_TILE]
        div_scores = pl.reshape(div_flat, [SAMPLE_BLOCK_ROWS_TILE, TOPK_ROW_WIDTH_TILE])
        div_scores = pl.div(div_scores, normalizer)
        div_written = pl.reshape(div_scores, [1, PROBE_WIDTH_TILE])
        probabilities[row : row + 1, div_start : div_start + PROBE_WIDTH_TILE] = div_written
    tail_prob = pl.div(tail_exp, normalizer)
    tail_prob_written = pl.reshape(tail_prob, [1, tail_rows * TOPK_ROW_WIDTH_TILE])
    probabilities[row : row + 1, tail_start : VOCAB] = tail_prob_written

    zero_pivot = pl.cast(0.0, pl.FP32)
    total_mass = _top_p_mass(probabilities, row, zero_pivot)
    if total_mass >= top_p:
        # Nucleus boundary: largest probability value whose tail mass still reaches top_p.
        search_lower = pl.cast(0, pl.INT64)
        search_upper = pl.cast(TOPP_ABOVE_ONE_BITS, pl.INT64)
        boundary_found = pl.cast(0, pl.INT32)
        if fast_verify:
            # Start with the two greatest distinct FP32 probabilities. If the
            # crossing occurs there, the exact boundary is already known.
            peak = _row_max(probabilities, row)
            peak_mass = _top_p_mass(probabilities, row, peak)
            if peak_mass < top_p:
                peak = _next_probability_below(probabilities, row, peak)
                peak_mass = _top_p_mass(probabilities, row, peak)
            if peak > 0.0 and peak_mass >= top_p:
                known = pl.full([8, 8], dtype=pl.FP32, value=0.0)
                pl.write(known, [0, 0], peak)
                bits = pl.reinterpret_view(known, pl.INT32)
                search_lower = pl.cast(pl.read(bits, [0, 0]), pl.INT64)
                boundary_found = pl.cast(1, pl.INT32)
        if boundary_found == 0:
            for search_step in pl.range(TOPP_SEARCH_STEPS):
                midpoint = search_lower + (search_upper - search_lower + pl.cast(1, pl.INT64)) // pl.cast(2, pl.INT64)
                pivot_bits = pl.full([8, 8], dtype=pl.INT32, value=0)
                pl.write(pivot_bits, [0, 0], pl.cast(midpoint, pl.INT32))
                pivot_values = pl.reinterpret_view(pivot_bits, pl.FP32)
                pivot = pl.read(pivot_values, [0, 0])
                probe_mass = _top_p_mass(probabilities, row, pivot)
                if probe_mass >= top_p:
                    search_lower = midpoint
                else:
                    search_upper = midpoint - pl.cast(1, pl.INT64)

        if search_lower > 0:
            boundary_bits = pl.full([8, 8], dtype=pl.INT32, value=0)
            pl.write(boundary_bits, [0, 0], pl.cast(search_lower, pl.INT32))
            boundary_values = pl.reinterpret_view(boundary_bits, pl.FP32)
            boundary = pl.read(boundary_values, [0, 0])

            # p > boundary is p >= nextafter(boundary): positive-FP32 bit patterns are value-ordered.
            above_bits = pl.full([8, 8], dtype=pl.INT32, value=0)
            pl.write(above_bits, [0, 0], pl.cast(search_lower + pl.cast(1, pl.INT64), pl.INT32))
            above_values = pl.reinterpret_view(above_bits, pl.FP32)
            above_pivot = pl.read(above_values, [0, 0])
            above_mass = _top_p_mass(probabilities, row, above_pivot)
            cumulative_mass = above_mass
            for mask_tile in pl.range(VOCAB // FILTER_WIDTH_TILE):
                mask_start = mask_tile * FILTER_WIDTH_TILE
                prob_flat = probabilities[row : row + 1, mask_start : mask_start + FILTER_WIDTH_TILE]
                prob_scores = pl.reshape(prob_flat, [SAMPLE_BLOCK_ROWS_TILE, FILTER_LANE_TILE])
                logit_flat = scaled_logits[row : row + 1, mask_start : mask_start + FILTER_WIDTH_TILE]
                logit_scores = pl.reshape(logit_flat, [SAMPLE_BLOCK_ROWS_TILE, FILTER_LANE_TILE])
                tie_mask = pl.cmp(prob_scores, boundary, cmp_type=0)
                tie_mass_rows = pl.row_sum(pl.mul(prob_scores, tie_mask))
                tile_tie_mass = pl.cast(0.0, pl.FP32)
                for tie_lane in pl.range(SAMPLE_BLOCK_ROWS_TILE):
                    lane_tie_mass = pl.read(tie_mass_rows, [tie_lane, 0])
                    tile_tie_mass = tile_tie_mass + lane_tie_mass

                if cumulative_mass + tile_tie_mass <= top_p:
                    keep_mask = pl.cmp(prob_scores, boundary, cmp_type=5)
                    reject_mask = pl.cmp(prob_scores, boundary, cmp_type=2)
                    kept_scores = pl.mul(logit_scores, keep_mask)
                    rejected_scores = pl.mul(reject_mask, FP32_NEG_INF)
                    filtered_scores = pl.add(kept_scores, rejected_scores)
                    filtered_flat = pl.reshape(filtered_scores, [1, FILTER_WIDTH_TILE])
                    scaled_logits[row : row + 1, mask_start : mask_start + FILTER_WIDTH_TILE] = filtered_flat
                    cumulative_mass = cumulative_mass + tile_tie_mass
                elif cumulative_mass >= top_p:
                    keep_mask = pl.cmp(prob_scores, boundary, cmp_type=4)
                    reject_mask = pl.cmp(prob_scores, boundary, cmp_type=3)
                    kept_scores = pl.mul(logit_scores, keep_mask)
                    rejected_scores = pl.mul(reject_mask, FP32_NEG_INF)
                    filtered_scores = pl.add(kept_scores, rejected_scores)
                    filtered_flat = pl.reshape(filtered_scores, [1, FILTER_WIDTH_TILE])
                    scaled_logits[row : row + 1, mask_start : mask_start + FILTER_WIDTH_TILE] = filtered_flat
                else:
                    for mask_lane in pl.range(FILTER_WIDTH_TILE):
                        mask_row = mask_lane // FILTER_LANE_TILE
                        mask_column = mask_lane % FILTER_LANE_TILE
                        token_prob = pl.read(prob_scores, [mask_row, mask_column])
                        if token_prob < boundary:
                            pl.write(logit_scores, [mask_row, mask_column], FP32_NEG_INF)
                        elif token_prob == boundary:
                            if cumulative_mass < top_p:
                                cumulative_mass = cumulative_mass + token_prob
                            else:
                                pl.write(logit_scores, [mask_row, mask_column], FP32_NEG_INF)
                    filtered_flat = pl.reshape(logit_scores, [1, FILTER_WIDTH_TILE])
                    scaled_logits[row : row + 1, mask_start : mask_start + FILTER_WIDTH_TILE] = filtered_flat
    return scaled_logits


@pl.jit.inline
def _filter_logits(
    logits: pl.Tensor,
    row: pl.Scalar[pl.INDEX],
    filtered_logits: pl.Tensor,
    scratch_row: pl.Scalar[pl.INDEX],
    probabilities: pl.Tensor,
    row_max: pl.Scalar[pl.FP32],
    temperature: pl.Scalar[pl.FP32],
    top_k: pl.Scalar[pl.INT32],
    top_p: pl.Scalar[pl.FP32],
    nucleus_first: pl.constexpr,
    fast_verify: pl.constexpr = False,
):
    _scale_logits(logits, row, filtered_logits, scratch_row, row_max, temperature)
    if nucleus_first:
        if top_p > 0.0 and top_p < 1.0:
            _apply_top_p_row(filtered_logits, top_p, probabilities, scratch_row, fast_verify)
        if top_k > 0 and top_k < VOCAB:
            _apply_top_k_row(filtered_logits, top_k, scratch_row, fast_verify)
    else:
        if top_k > 0 and top_k < VOCAB:
            _apply_top_k_row(filtered_logits, top_k, scratch_row, fast_verify)
        if top_p > 0.0 and top_p < 1.0:
            _apply_top_p_row(filtered_logits, top_p, probabilities, scratch_row, fast_verify)
    return filtered_logits


@pl.jit.inline
def _store_exp_weights(
    filtered_logits: pl.Tensor,
    weights_out: pl.Tensor,
    worker: pl.Scalar[pl.INDEX],
):
    sums = pl.full([ARGMAX_ROWS_TILE, ARGMAX_WIDTH_TILE], dtype=pl.FP32, value=0.0)
    for start in pl.pipeline(0, VOCAB, ARGMAX_BLOCK_TILE, stage=2):
        score = filtered_logits[worker : worker + 1, start : start + ARGMAX_BLOCK_TILE]
        exp_score = pl.exp(score)
        weights_out[worker : worker + 1, start : start + ARGMAX_BLOCK_TILE] = exp_score
        weights = pl.reshape(exp_score, [ARGMAX_ROWS_TILE, ARGMAX_WIDTH_TILE])
        sums = pl.add(sums, weights)
    partial_sums = pl.row_sum(sums)
    normalizer = pl.cast(0.0, pl.FP32)
    for lane in pl.range(ARGMAX_ROWS_TILE):
        normalizer = normalizer + pl.read(partial_sums, [lane, 0])

    return normalizer


@pl.jit.inline
def _verify_unfiltered_weights(
    logits: pl.Tensor,
    weights_out: pl.Tensor,
    worker: pl.Scalar[pl.INDEX],
    src_row: pl.Scalar[pl.INDEX],
    row_max: pl.Scalar[pl.FP32],
    temperature: pl.Scalar[pl.FP32],
):
    sums = pl.full([ARGMAX_ROWS_TILE, ARGMAX_WIDTH_TILE], dtype=pl.FP32, value=0.0)
    for start in pl.pipeline(0, VOCAB, ARGMAX_BLOCK_TILE, stage=2):
        score = logits[src_row : src_row + 1, start : start + ARGMAX_BLOCK_TILE]
        scaled = pl.div(pl.sub(score, row_max), temperature)
        exp_score = pl.exp(scaled)
        weights_out[worker : worker + 1, start : start + ARGMAX_BLOCK_TILE] = exp_score
        weights = pl.reshape(exp_score, [ARGMAX_ROWS_TILE, ARGMAX_WIDTH_TILE])
        sums = pl.add(sums, weights)
    partial_sums = pl.row_sum(sums)
    normalizer = pl.cast(0.0, pl.FP32)
    for lane in pl.range(ARGMAX_ROWS_TILE):
        normalizer = normalizer + pl.read(partial_sums, [lane, 0])

    return normalizer


@pl.jit.inline
def _categorical_sample(
    weights: pl.Tensor,
    row: pl.Scalar[pl.INDEX],
    uniform: pl.Scalar[pl.FP32],
):
    # Eight 32-element reductions per tile, followed by ordered additions.
    # Each vector lane owns one tile. The final panel contains only 57 tiles.
    block_count = VOCAB // CATEGORICAL_WIDTH_TILE
    block_masses = pl.create_tile([((VOCAB // CATEGORICAL_WIDTH_TILE + 63) // 64) * 64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    for group in pl.pipeline(0, (VOCAB // CATEGORICAL_WIDTH_TILE + 63) // 64, 1, stage=2):
        first = group * 64
        count = pl.min(64, block_count - first)
        panel = pl.load(
            weights, [row, first * CATEGORICAL_WIDTH_TILE], [1, 64 * CATEGORICAL_WIDTH_TILE],
            valid_shape=[1, count * CATEGORICAL_WIDTH_TILE], target_memory=pl.Mem.Vec,
        )
        rows = pl.reshape(pl.set_validshape(panel, 1, 64 * CATEGORICAL_WIDTH_TILE), [512, 32])
        partials = pl.reshape(pl.tile.row_sum(rows, rows), [512])
        with pl.reg_scope():
            live = pl.reg.active_mask(count, lanes=64)
            indices = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
            offsets = pl.reg.muls(indices, 8, live)
            sums = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
            for j in pl.hardware_loop(8):
                part = pl.reg.gather(partials, offsets, live, j)
                sums = pl.reg.add(sums, part, live)
            _mass = pl.reg.store(block_masses, first, sums)
    total = pl.cast(0.0, pl.FP32)
    for block in pl.range(block_count):
        total = total + pl.read(block_masses, [block])

    threshold = uniform * total
    cumulative = pl.cast(0.0, pl.FP32)
    selected_tile = pl.cast(-1, pl.INDEX)
    last_tile = pl.cast(0, pl.INDEX)
    local_threshold = pl.cast(0.0, pl.FP32)
    for start in pl.range(0, VOCAB, CATEGORICAL_WIDTH_TILE):
        if selected_tile < 0:
            mass = pl.read(block_masses, [start // CATEGORICAL_WIDTH_TILE])
            if mass > 0.0:
                last_tile = start
                if threshold < cumulative + mass:
                    selected_tile = start
                    local_threshold = threshold - cumulative
            cumulative = cumulative + mass

    start = last_tile
    if selected_tile >= 0:
        start = selected_tile
    else:
        local_threshold = total
    tile = weights[row : row + 1, start : start + CATEGORICAL_WIDTH_TILE]
    cumulative = pl.cast(0.0, pl.FP32)
    selected = pl.cast(-1, pl.INT32)
    last = pl.cast(start, pl.INT32)
    for lane in pl.range(CATEGORICAL_WIDTH_TILE):
        if selected < 0:
            weight = pl.read(tile, [0, lane])
            cumulative = cumulative + weight
            if weight > 0.0:
                last = pl.cast(start + lane, pl.INT32)
                if local_threshold < cumulative:
                    selected = last
    return pl.max(selected, last)


@pl.jit.inline
def _verify_stochastic_row(
    normalizer: pl.Scalar[pl.FP32],
    correction_logits: pl.Tensor,
    worker: pl.Scalar[pl.INDEX],
    proposal: pl.Scalar[pl.INT32],
    uniform: pl.Scalar[pl.FP32],
    correction_uniform: pl.Scalar[pl.FP32],
    proposal_state: pl.Tensor,
    slot: pl.Scalar[pl.INDEX],
    proposal_start: pl.Scalar[pl.INDEX],
):
    selected = proposal
    accepted = pl.cast(0, pl.INT32)
    column = pl.cast(proposal, pl.INDEX)
    block_start = column // 8 * 8
    block_offset = column % 8
    # A negative offset represents a point mass at the stored proposal token.
    draft_scaled = normalizer
    if proposal_start >= 0:
        draft_word = pl.load(proposal_state, [slot, proposal_start + block_start], [1, 8])
        draft_tile = pl.reinterpret_view(draft_word, pl.FP32)
        draft_scaled = normalizer * pl.read(draft_tile, [0, block_offset])
    # Reload vector-written scratch through the tile pipeline.
    target_tile = pl.load(correction_logits, [worker, block_start], [1, 8])
    target_weight = pl.read(target_tile, [0, block_offset])
    if uniform * draft_scaled < target_weight:
        accepted = pl.cast(1, pl.INT32)
    else:
        for start in pl.pipeline(0, VOCAB, ARGMAX_BLOCK_TILE, stage=2):
            target_block = pl.load(
                correction_logits, [worker, start], [1, ARGMAX_BLOCK_TILE], target_memory=pl.Mem.Vec,
            )
            target = pl.reshape(target_block, [ARGMAX_BLOCK_TILE])
            draft_start = proposal_start + start
            if proposal_start >= 0:
                words = pl.load(
                    proposal_state, [slot, draft_start], [1, ARGMAX_BLOCK_TILE], target_memory=pl.Mem.Vec,
                )
                draft_block = pl.reinterpret_view(words, pl.FP32)
            else:
                draft_block = pl.tile.full([1, ARGMAX_BLOCK_TILE], dtype=pl.FP32, value=0.0)
                if column >= start and column < start + ARGMAX_BLOCK_TILE:
                    pl.write(draft_block, [0, column - start], 1.0)
            draft = pl.reshape(draft_block, [ARGMAX_BLOCK_TILE])
            out = pl.create_tile([ARGMAX_BLOCK_TILE], dtype=pl.FP32, target_memory=pl.Mem.Vec)
            with pl.reg_scope():
                full = pl.reg.full_mask(lanes=64)
                divisor = pl.reg.broadcast(normalizer, lanes=64, dtype=pl.FP32)
                for i in pl.hardware_loop(ARGMAX_BLOCK_TILE // 64):
                    p_weight = pl.reg.load(target, i * 64, lanes=64)
                    q = pl.reg.load(draft, i * 64, lanes=64)
                    q_weight = pl.reg.mul(q, divisor, full)
                    diff = pl.reg.sub(p_weight, q_weight, full)
                    pos = pl.reg.maximums(diff, 0.0, full)
                    _stored = pl.reg.store(out, i * 64, pos, full)
            pl.store(pl.reshape(out, [1, ARGMAX_BLOCK_TILE]), [worker, start], correction_logits)
        selected = _categorical_sample(correction_logits, worker, correction_uniform)
    return selected, accepted


# Counter domains for Markov proposals, acceptance, and residual sampling.
PROPOSAL_STREAM = 0x1D7EBC31
ACCEPT_STREAM = 0x3569B3A9
CORRECTION_STREAM = 0x7114A26D
TARGET_STREAM = 0x5823A79D


@pl.jit.inline
def dspark_random_key(
    seed: pl.Scalar[pl.INT32],
    position: pl.Scalar[pl.INT32],
    stream: pl.constexpr,
):
    mask = pl.cast(0xFFFFFFFF, pl.INT64)
    shift = pl.cast(16, pl.INT64)
    multiplier = pl.cast(HASH_MULTIPLIER, pl.INT64)
    stride = pl.cast(POSITION_MULTIPLIER, pl.INT64)
    seed_word = pl.cast(seed, pl.INT64)
    position_word = pl.cast(position, pl.INT64)
    stream_word = pl.cast(stream, pl.INT64)
    word = (seed_word + position_word * stride + stream_word) & mask
    word = ((word ^ (word >> shift)) * multiplier) & mask
    word = ((word ^ (word >> shift)) * multiplier) & mask
    positive_mask = pl.cast(0x7FFFFFFF, pl.INT64)
    return pl.cast((word ^ (word >> shift)) & positive_mask, pl.INT32)


@pl.jit.inline
def _dspark_uniform(
    seed: pl.Scalar[pl.INT32],
    position: pl.Scalar[pl.INT32],
    stream: pl.constexpr,
):
    key = dspark_random_key(seed, position, stream)
    bits = pl.cast(key >> pl.cast(8, pl.INT32), pl.INT32)
    return (pl.cast(bits, pl.FP32) + 0.5) * UINT23_SCALE


@pl.jit.inline
def sample_markov_proposal_row(
    logits_grid: pl.Tensor,
    masses: pl.Tensor,
    weights: pl.Tensor,
    temperatures: pl.Tensor,
    seeds: pl.Tensor,
    first_positions: pl.Tensor,
    request: pl.Scalar[pl.INDEX],
    step: pl.Scalar[pl.INDEX],
    rows_per_request: pl.constexpr,
):
    """Draw from the ordered masses and retain the weights for batched normalization."""
    weight_row = step * pl.tensor.dim(masses, 0) + request
    row = request * rows_per_request
    temperature = pl.read(temperatures, [row])
    position = pl.cast(pl.read(first_positions, [request]) + step, pl.INT32)
    if temperature >= SAMPLING_EPS:
        seed = pl.read(seeds, [row])
        uniform = _dspark_uniform(seed, position, PROPOSAL_STREAM)
        block_masses = masses[request : request + 1, 0 : VOCAB // PROPOSAL_PANEL_WIDTH * PROPOSAL_MASS_STRIDE]
        total = pl.cast(0.0, pl.FP32)
        for chunk in pl.range(VOCAB // PROPOSAL_PANEL_WIDTH):
            for block in pl.unroll(PROPOSAL_BLOCKS_PER_PANEL):
                total = total + pl.read(block_masses, [0, chunk * PROPOSAL_MASS_STRIDE + block])
        threshold = uniform * total
        cumulative = pl.cast(0.0, pl.FP32)
        selected_tile = pl.cast(-1, pl.INDEX)
        last_tile = pl.cast(0, pl.INDEX)
        local_threshold = pl.cast(0.0, pl.FP32)
        for chunk in pl.range(VOCAB // PROPOSAL_PANEL_WIDTH):
            for block in pl.unroll(PROPOSAL_BLOCKS_PER_PANEL):
                if selected_tile < 0:
                    mass = pl.read(block_masses, [0, chunk * PROPOSAL_MASS_STRIDE + block])
                    if mass > 0.0:
                        start = (chunk * PROPOSAL_BLOCKS_PER_PANEL + block) * CATEGORICAL_WIDTH_TILE
                        last_tile = start
                        if threshold < cumulative + mass:
                            selected_tile = start
                            local_threshold = threshold - cumulative
                    cumulative = cumulative + mass

        start = last_tile
        if selected_tile >= 0:
            start = selected_tile
        else:
            local_threshold = total
        tile = weights[weight_row : weight_row + 1, start : start + CATEGORICAL_WIDTH_TILE]
        cumulative = pl.cast(0.0, pl.FP32)
        selected = pl.cast(-1, pl.INT32)
        last = pl.cast(start, pl.INT32)
        for lane in pl.range(CATEGORICAL_WIDTH_TILE):
            if selected < 0:
                weight = pl.read(tile, [0, lane])
                cumulative = cumulative + weight
                if weight > 0.0:
                    last = pl.cast(start + lane, pl.INT32)
                    if local_threshold < cumulative:
                        selected = last
        token = pl.max(selected, last)

    else:
        token = _greedy_sample_logits(logits_grid, request)
    return token


@pl.jit.inline
def normalize_markov_row(
    weights: pl.Tensor,
    proposal_probs: pl.Tensor,
    temperatures: pl.Tensor,
    selected: pl.Tensor,
    request: pl.Scalar[pl.INDEX],
    step: pl.Scalar[pl.INDEX],
    rows_per_request: pl.constexpr,
):
    weight_row = step * pl.tensor.dim(proposal_probs, 0) + request
    temperature = pl.read(temperatures, [request * rows_per_request])
    if temperature >= SAMPLING_EPS:
        sums = pl.full([ARGMAX_ROWS_TILE, ARGMAX_WIDTH_TILE], dtype=pl.FP32, value=0.0)
        for start in pl.pipeline(0, VOCAB, ARGMAX_BLOCK_TILE, stage=2):
            raw = weights[weight_row : weight_row + 1, start : start + ARGMAX_BLOCK_TILE]
            sums = pl.add(sums, pl.reshape(raw, [ARGMAX_ROWS_TILE, ARGMAX_WIDTH_TILE]))
        partial_sums = pl.row_sum(sums)
        normalizer = pl.cast(0.0, pl.FP32)
        for lane in pl.range(ARGMAX_ROWS_TILE):
            normalizer = normalizer + pl.read(partial_sums, [lane, 0])
        for start in pl.pipeline(0, VOCAB, ARGMAX_BLOCK_TILE, stage=2):
            raw = weights[weight_row : weight_row + 1, start : start + ARGMAX_BLOCK_TILE]
            probs = pl.div(raw, normalizer)
            dest = step * VOCAB + start
            proposal_probs[request : request + 1, dest : dest + ARGMAX_BLOCK_TILE] = probs
    else:
        token = pl.read(selected, [request, step])
        # A5 lowers arange to scalar stores; a one-hot row only needs one nonzero write.
        for start in pl.range(0, VOCAB, ARGMAX_BLOCK_TILE):
            probs = pl.full([1, ARGMAX_BLOCK_TILE], dtype=pl.FP32, value=0.0)
            if token >= start and token < start + ARGMAX_BLOCK_TILE:
                pl.write(probs, [0, token - start], 1.0)
            dest = step * VOCAB + start
            proposal_probs[request : request + 1, dest : dest + ARGMAX_BLOCK_TILE] = probs
    return proposal_probs


@pl.jit.extern(core_type="aiv", source=Path(__file__).parent / "kernels" / "mega_lm_verify_tp8.cpp",
               include_dirs=(pto_isa_include_dir(), DSPARK_INCLUDE_DIR))
def mega_lm_verify_tp8(
    shard: pl.Tensor,
    active_widths: pl.Tensor,
    row_proposals: pl.Tensor,
    proposal_state: pl.Tensor,
    temperatures: pl.Tensor,
    top_ks: pl.Tensor,
    top_ps: pl.Tensor,
    seeds: pl.Tensor,
    positions: pl.Tensor,
    window: pl.InOut[pl.Tensor],
    signal: pl.InOut[pl.Tensor],
    logits_out: pl.Out[pl.Tensor],
    workspace: pl.Out[pl.Tensor],
    decisions: pl.Out[pl.Tensor],
    handled: pl.Out[pl.Tensor],
    win_ctx: pl.Scalar[pl.INT64],
    sig_ctx: pl.Scalar[pl.INT64],
    rank: pl.Scalar[pl.INT32],
):
    """Exchange TP8 shards and verify proposals or unpack filtered rows for sampling."""
    ...


@pl.jit.inline
def _dspark_verify_rows_body(
    logits: pl.Tensor,
    logits_grid: pl.Tensor,
    active_widths: pl.Tensor,
    row_proposals: pl.Tensor,
    proposal_state: pl.Tensor,
    temperatures: pl.Tensor,
    top_ks: pl.Tensor,
    top_ps: pl.Tensor,
    seeds: pl.Tensor,
    positions: pl.Tensor,
    filtered_logits: pl.Tensor,
    probabilities: pl.Tensor,
    residual_weights: pl.Tensor,
    decisions: pl.Tensor,
    worker: pl.Scalar[pl.INDEX],
    workers: pl.Scalar[pl.INDEX],
):
    live_rows = pl.max(1, pl.read(active_widths, [0]))
    for row in pl.range(worker, live_rows, workers):
        slot = pl.read(row_proposals, [row, 1])
        temperature = pl.read(temperatures, [row])
        decision_flag = pl.cast(0, pl.INT32)
        if temperature >= SAMPLING_EPS:
            row_max = _row_max(logits, row)
            top_k = pl.read(top_ks, [row])
            top_p = pl.read(top_ps, [row])
            if (top_k > 0 and top_k < VOCAB) or (top_p > 0.0 and top_p < 1.0):
                _filter_logits(
                    logits, row, filtered_logits, worker, probabilities,
                    row_max, temperature, top_k, top_p, True, True,
                )
                normalizer = _store_exp_weights(filtered_logits, residual_weights, worker)
            else:
                normalizer = _verify_unfiltered_weights(
                    logits, residual_weights, worker, row, row_max, temperature,
                )
            seed = pl.read(seeds, [row])
            position = pl.read(positions, [row])
            if slot >= 0:
                proposal = pl.read(row_proposals, [row, 0])
                uniform = _dspark_uniform(seed, position, ACCEPT_STREAM)
                correction_uniform = _dspark_uniform(seed, position, CORRECTION_STREAM)
                proposal_start = pl.cast(pl.read(row_proposals, [row, 2]), pl.INDEX)
                token, accepted = _verify_stochastic_row(
                    normalizer, residual_weights, worker, proposal, uniform,
                    correction_uniform, proposal_state, pl.cast(slot, pl.INDEX), proposal_start,
                )
                decision_flag = pl.cast(accepted * 2 - 1, pl.INT32)
            else:
                uniform = _dspark_uniform(seed, position, TARGET_STREAM)
                token = _categorical_sample(residual_weights, worker, uniform)
        else:
            token = _greedy_sample_logits(logits_grid, row)
            if slot >= 0:
                proposal = pl.read(row_proposals, [row, 0])
                decision_flag = pl.cast(-1, pl.INT32)
                if token == proposal:
                    decision_flag = pl.cast(1, pl.INT32)
        decision = pl.full([1, SAMPLED_IDS_PAD], dtype=pl.INT32, value=0)
        pl.write(decision, [0, 0], token)
        pl.write(decision, [0, 1], decision_flag)
        decisions[row : row + 1, :] = decision
    return decisions


@pl.jit.inline
def dspark_verify_greedy(
    winners: pl.Tensor, active_widths: pl.Tensor, row_proposals: pl.Tensor,
    decisions: pl.Tensor, rows: pl.constexpr,
):
    for row in pl.spmd(rows, name_hint="dspark_verify_greedy"):
        if row < pl.max(1, pl.read(active_widths, [0])):
            token = pl.read(winners, [row, 1])
            flag = pl.cast(0, pl.INT32)
            if pl.read(row_proposals, [row, 1]) >= 0:
                proposal = pl.read(row_proposals, [row, 0])
                flag = pl.cast(-1, pl.INT32)
                if token == proposal:
                    flag = pl.cast(1, pl.INT32)
            decision = pl.full([1, SAMPLED_IDS_PAD], dtype=pl.INT32, value=0)
            pl.write(decision, [0, 0], token)
            pl.write(decision, [0, 1], flag)
            decisions[row : row + 1, :] = decision
    return decisions


@pl.jit.inline
def dspark_rejection_sample(
    logits: pl.Tensor,
    active_widths: pl.Tensor,
    row_proposals: pl.Tensor,
    proposal_state: pl.Tensor,
    temperatures: pl.Tensor,
    top_ks: pl.Tensor,
    top_ps: pl.Tensor,
    seeds: pl.Tensor,
    positions: pl.Tensor,
    decisions: pl.Tensor,
):
    rows = pl.tensor.dim(logits, 0)
    worker_limit = pl.min(SAMPLE_WORKERS_TILE, pl.system.available_aiv_count())
    workers = pl.min(rows, worker_limit)
    logits_grid = pl.reshape(logits, [rows * (VOCAB // ARGMAX_WIDTH_TILE), ARGMAX_WIDTH_TILE])
    filtered_logits = pl.create_tensor([workers, VOCAB], dtype=pl.FP32)
    probabilities = pl.create_tensor([workers, VOCAB], dtype=pl.FP32)
    residual_weights = pl.create_tensor([workers, VOCAB], dtype=pl.FP32)
    for worker in pl.spmd(workers, name_hint="dspark_verify_rows"):
        _dspark_verify_rows_body(
            logits, logits_grid, active_widths, row_proposals, proposal_state,
            temperatures, top_ks, top_ps, seeds, positions,
            filtered_logits, probabilities, residual_weights, decisions, worker, workers,
        )
    return decisions


@pl.jit.inline(auto_scope=False)
def lm_verify_tp8(
    shard: pl.Tensor,
    active_widths: pl.Tensor,
    row_proposals: pl.Tensor,
    proposal_state: pl.Tensor,
    temperatures: pl.Tensor,
    top_ks: pl.Tensor,
    top_ps: pl.Tensor,
    seeds: pl.Tensor,
    positions: pl.Tensor,
    window: pld.DistributedTensor,
    signal: pld.DistributedTensor,
    decisions: pl.Tensor,
    rank: pl.Scalar[pl.INT32],
    rows: pl.constexpr,
):
    logits = pl.create_tensor([rows, VOCAB], dtype=pl.FP32)
    workspace = pl.create_tensor([262144], dtype=pl.UINT8)
    handled = pl.create_tensor([8], dtype=pl.INT32)
    win_buf, sig_buf = mesh_local_buffers(window, signal)
    win_ctx = pld.get_comm_ctx(window)
    sig_ctx = pld.get_comm_ctx(signal)
    with pl.spmd(64, name_hint="mega_lm_verify_tp8", sync_start=True, allow_early_resolve=True) as fast_verify:
        mega_lm_verify_tp8(
            shard, active_widths, row_proposals, proposal_state,
            temperatures, top_ks, top_ps, seeds, positions,
            win_buf, sig_buf, logits, workspace, decisions, handled,
            win_ctx, sig_ctx, rank,
        )

    logits_grid = pl.reshape(logits, [rows * (VOCAB // ARGMAX_WIDTH_TILE), ARGMAX_WIDTH_TILE])
    filtered_logits = pl.create_tensor([1, VOCAB], dtype=pl.FP32)
    probabilities = pl.create_tensor([1, VOCAB], dtype=pl.FP32)
    residual_weights = pl.create_tensor([1, VOCAB], dtype=pl.FP32)
    with pl.spmd(1, name_hint="dspark_verify_rows_fallback",
                 predicate=(handled[0] == 0), deps=[fast_verify]):
        worker = pl.tile.get_block_idx()
        _dspark_verify_rows_body(
            logits, logits_grid, active_widths, row_proposals, proposal_state,
            temperatures, top_ks, top_ps, seeds, positions,
            filtered_logits, probabilities, residual_weights, decisions,
            worker, pl.cast(1, pl.INDEX),
        )
    return decisions


def golden_uniform(seed, position, stream):
    """Compute a counter-based uniform draw using unsigned 32-bit arithmetic."""
    value = (seed + position * POSITION_MULTIPLIER + stream) & 0xFFFFFFFF
    for _ in range(2):
        value = ((value ^ (value >> 16)) * HASH_MULTIPLIER) & 0xFFFFFFFF
    bits = ((value ^ (value >> 16)) & 0x7FFFFFFF) >> 8
    return (bits + 0.5) * UINT23_SCALE


SAMPLING_TEST_ROWS = 4


@pl.jit
def sampling_test(
    logits: pl.Tensor[[SAMPLING_TEST_ROWS, VOCAB], pl.FP32],
    widths: pl.Tensor[[1], pl.INT32],
    proposals: pl.Tensor[[SAMPLING_TEST_ROWS, SAMPLED_IDS_PAD], pl.INT32],
    state: pl.Tensor[[1, 2 * VOCAB], pl.INT32],
    temperatures: pl.Tensor[[SAMPLING_TEST_ROWS], pl.FP32],
    top_ks: pl.Tensor[[SAMPLING_TEST_ROWS], pl.INT32],
    top_ps: pl.Tensor[[SAMPLING_TEST_ROWS], pl.FP32],
    seeds: pl.Tensor[[SAMPLING_TEST_ROWS], pl.INT32],
    positions: pl.Tensor[[SAMPLING_TEST_ROWS], pl.INT32],
    decisions: pl.Out[pl.Tensor[[SAMPLING_TEST_ROWS, SAMPLED_IDS_PAD], pl.INT32]],
    weights: pl.Out[pl.Tensor[[SAMPLING_TEST_ROWS, VOCAB], pl.FP32]],
    totals: pl.Out[pl.Tensor[[SAMPLING_TEST_ROWS, 8], pl.FP32]],
):
    if HAS_OUTER_CALENDAR_HASH:
        pl.system.set_outer_calendar_hash(0)
    dspark_rejection_sample(logits, widths, proposals, state, temperatures, top_ks, top_ps, seeds, positions, decisions)
    filtered = pl.create_tensor([SAMPLING_TEST_ROWS, VOCAB], dtype=pl.FP32)
    scratch = pl.create_tensor([SAMPLING_TEST_ROWS, VOCAB], dtype=pl.FP32)
    for row in pl.spmd(SAMPLING_TEST_ROWS, name_hint="inspect_filter"):
        maximum = _row_max(logits, row)
        temperature = pl.read(temperatures, [row])
        k = pl.read(top_ks, [row])
        p = pl.read(top_ps, [row])
        _filter_logits(logits, row, filtered, row, scratch, maximum, temperature, k, p, True, True)
        normalizer = _store_exp_weights(filtered, weights, row)
        total = pl.full([1, 8], dtype=pl.FP32, value=0.0)
        pl.write(total, [0, 0], normalizer)
        totals[row : row + 1, :] = total
    return decisions, weights, totals


def golden_sampling(tensors):
    import torch

    tensors["decisions"].zero_()
    tensors["totals"].zero_()
    for row, logits in enumerate(tensors["logits"]):
        scores = (logits - logits.max()) / tensors["temperatures"][row]
        values, ids = scores.sort(descending=True)
        probabilities = values.softmax(0)
        mass_before = probabilities.cumsum(0) - probabilities
        keep = mass_before < tensors["top_ps"][row]
        kept = ids[keep][:int(tensors["top_ks"][row])]
        weights = torch.zeros_like(scores)
        weights[kept] = scores[kept].exp()
        tensors["weights"][row] = weights
        tensors["totals"][row, 0] = weights.sum()
        probs = weights / weights.sum()
        seed = int(tensors["seeds"][row])
        position = int(tensors["positions"][row])
        proposal, slot, start = tensors["proposals"][row, :3].tolist()
        flag = 0
        stream = TARGET_STREAM
        if slot >= 0:
            if start < 0:
                draft = torch.zeros_like(probs)
                draft[proposal] = 1.0
            else:
                draft = tensors["state"][slot, start:start + VOCAB].view(torch.float32)
            draw = golden_uniform(seed, position, ACCEPT_STREAM)
            if draw * draft[proposal] < probs[proposal]:
                tensors["decisions"][row, :2] = torch.tensor([proposal, 1])
                continue
            probs = (probs - draft).clamp_min(0)
            stream = CORRECTION_STREAM
            flag = -1
        cdf = probs.cumsum(0)
        threshold = golden_uniform(seed, position, stream) * cdf[-1]
        tensors["decisions"][row, 0] = torch.searchsorted(cdf, threshold, right=True)
        tensors["decisions"][row, 1] = flag


if __name__ == "__main__":
    import argparse

    import torch
    from golden import run

    from .validation import operator_specs

    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--platform", choices=("a5",), default="a5")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--runtime-dir")
    args = parser.parse_args()
    logits = torch.full((SAMPLING_TEST_ROWS, VOCAB), -40.0)
    logits[:, [83, 1279, 1280, VOCAB - 1]] = torch.tensor([
        [0.5, 1.25, 0.75, 1.0], [0.5, 1.0, 0.75, 1.25], [0.5, 0.75, 1.25, 1.0], [0.5, 0.75, 1.25, 1.0],
    ])
    proposals = torch.zeros(SAMPLING_TEST_ROWS, SAMPLED_IDS_PAD, dtype=torch.int32)
    proposals[:, :3] = torch.tensor([[1279, 0, 0], [VOCAB - 1, 0, -1], [0, -1, 0], [1, 0, -1]])
    draft = torch.zeros(2, VOCAB)
    draft[0, 1279:1281] = torch.tensor([0.125, 0.875])
    draft[1, -1] = 1.0
    positions = torch.tensor([131072, 131076, 131074, 131075], dtype=torch.int32)
    initial = dict(logits=logits, widths=SAMPLING_TEST_ROWS, proposals=proposals, state=draft.view(torch.int32).reshape(1, -1),
                   temperatures=1.0, top_ks=3, top_ps=torch.tensor([0.95, 0.95, 0.6, 0.95]), seeds=71, positions=positions)
    result = run(fn=sampling_test, specs=operator_specs(sampling_test, initial), golden_fn=golden_sampling,
                 rtol=0, atol=1e-5,
                 config=dict(backend_type="a5", execution_mode=False, device_id=args.device),
                 compile_only=args.compile_only, runtime_dir=args.runtime_dir, a5_default_runtime="host_build_graph")
    if not result.passed:
        raise SystemExit(result.error or 1)
