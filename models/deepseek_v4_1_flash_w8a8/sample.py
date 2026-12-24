# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Fast Split-N Compact Top-1024 device sampling and DSpark rejection sampling for DeepSeek-V4.1 A3."""

import pypto.language as pl

from config import DSPARK, FLASH as M
import config as C


VOCAB = M.vocab_size
VOCAB_F = float(VOCAB)
SAMPLED_IDS_PAD = C.SAMPLED_IDS_PAD
DSPARK_VERIFY_ROWS = DSPARK.verify_rows
DSPARK_DRAFT_ROWS = DSPARK.query_rows

# Compact Top-1024 funnel aligned with A5's COMPACT_TOPK = 1024.
# VOCAB = 129280 = 15 * 8192 + 6400 -> 16 leaves grouped as 4 x 4 for 2-level 4-way merge.
COMPACT_TOPK = 1024
COMPACT_PAIR_WIDTH = 2 * COMPACT_TOPK
SAMPLE_LEAF_TILE = 8192
SAMPLE_NUM_LEAVES = (VOCAB + SAMPLE_LEAF_TILE - 1) // SAMPLE_LEAF_TILE
SAMPLE_GROUP_LEAVES = 4
SAMPLE_NUM_GROUPS = SAMPLE_NUM_LEAVES // SAMPLE_GROUP_LEAVES
SAMPLE_GROUP_WIDTH = SAMPLE_GROUP_LEAVES * COMPACT_PAIR_WIDTH

# Two-level 32 x 32 block layout for in-UB Top-1024 prefix sums and CDF sampling.
SAMPLE_TOPK_BLOCKS = 32
SAMPLE_TOPK_BLOCK_LEN = COMPACT_TOPK // SAMPLE_TOPK_BLOCKS

# Greedy fast-path chunking inside each 8192-wide leaf (6400 = 25 * 256 on the tail leaf).
SAMPLE_CHUNK = 256
SAMPLE_PANEL_CHUNKS = 8
SAMPLE_PANEL_WIDTH = SAMPLE_PANEL_CHUNKS * SAMPLE_CHUNK

SAMPLING_EPS = 1e-5
FP32_NEG_INF = -3.4028234663852886e38

# Counter-based PRNG stream tags (matching lowlat counter hashing, extended to 64-bit seeds).
HASH_MULTIPLIER = 0x045D9F3B
SEED_HI_MULTIPLIER = 0x9E3779B1
POSITION_MULTIPLIER = 65537
UINT23_SCALE = 1.0 / 8388608.0
TARGET_STREAM = 0x5823A79D
ACCEPT_STREAM = 0x3569B3A9
CORRECTION_STREAM = 0x7114A26D


@pl.jit.inline
def _counter_uniform(
    seed: pl.Scalar[pl.INT64],
    position: pl.Scalar[pl.INT32],
    stream: pl.constexpr,
):
    """Deterministic uniform draw in (0, 1) from 64-bit seed, position, and stream tag."""
    mask = pl.cast(0xFFFFFFFF, pl.INT64)
    shift = pl.cast(16, pl.INT64)
    multiplier = pl.cast(HASH_MULTIPLIER, pl.INT64)
    stride = pl.cast(POSITION_MULTIPLIER, pl.INT64)
    hi_mul = pl.cast(SEED_HI_MULTIPLIER, pl.INT64)
    seed_lo = seed & mask
    seed_hi = (seed >> pl.cast(32, pl.INT64)) & mask
    pos_word = pl.cast(position, pl.INT64) & mask
    stream_word = pl.cast(stream, pl.INT64)
    mixed_seed = (seed_lo ^ ((seed_hi * hi_mul) & mask)) & mask
    word = (mixed_seed + pos_word * stride + stream_word) & mask
    word = ((word ^ (word >> shift)) * multiplier) & mask
    word = ((word ^ (word >> shift)) * multiplier) & mask
    positive_mask = pl.cast(0x7FFFFFFF, pl.INT64)
    key = pl.cast((word ^ (word >> shift)) & positive_mask, pl.INT32)
    bits = pl.cast(key >> pl.cast(8, pl.INT32), pl.INT32)
    return (pl.cast(bits, pl.FP32) + 0.5) * UINT23_SCALE


@pl.jit.inline
def _chunk_max_256(
    tile_1x256: pl.Tile[[1, SAMPLE_CHUNK], pl.FP32],
    tmp_8x32: pl.Tile[[8, 32], pl.FP32],
):
    """Reduce a [1, 256] FP32 tile to a scalar max via 8x32 aligned row_max."""
    mat = pl.reshape(tile_1x256, [8, 32])
    part = pl.reshape(pl.row_max(mat, tmp_tile=tmp_8x32), [1, 8])
    best = pl.tile.read(part, [0, 0])
    for lane in pl.range(1, 8):
        v = pl.tile.read(part, [0, lane])
        if v > best:
            best = v
    return best


@pl.jit.inline
def _pack_greedy_pair(
    val: pl.Scalar[pl.FP32],
    tok: pl.Scalar[pl.INT32],
):
    """Pack (val, bitcast_fp32(tok)) into a 32B-aligned [1, 8] FP32 tile."""
    tok_box = pl.tile.full([1, 8], dtype=pl.INT32, value=0)
    pl.tile.write(tok_box, [0, 0], tok)
    tok_bits = pl.tile.read(pl.reinterpret_view(tok_box, pl.FP32), [0, 0])
    out = pl.tile.full([1, 8], dtype=pl.FP32, value=0.0)
    pl.tile.write(out, [0, 0], val)
    pl.tile.write(out, [0, 1], tok_bits)
    return out


@pl.jit.inline
def _greedy_leaf_argmax(
    logits: pl.Tensor,
    arena: pl.Tensor,
    row: pl.Scalar[pl.INDEX],
    leaf: pl.Scalar[pl.INDEX],
):
    """Compute (max_val, first_argmax_id) for one leaf and store into arena[row, g, s*2048]."""
    leaf_begin = leaf * SAMPLE_LEAF_TILE
    num_panels = pl.cast(4, pl.INDEX)
    has_tail = pl.cast(0, pl.INT32)
    if leaf == SAMPLE_NUM_LEAVES - 1:
        num_panels = pl.cast(3, pl.INDEX)
        has_tail = pl.cast(1, pl.INT32)
    tmp_panel = pl.create_tile([SAMPLE_PANEL_CHUNKS, SAMPLE_CHUNK], dtype=pl.FP32)
    best_val = pl.cast(FP32_NEG_INF, pl.FP32)
    best_chunk = pl.cast(0, pl.INT32)
    for panel in pl.range(num_panels):
        start = leaf_begin + panel * SAMPLE_PANEL_WIDTH
        scores = pl.tile.load(logits, [row, start], [1, SAMPLE_PANEL_WIDTH])
        mat = pl.reshape(scores, [SAMPLE_PANEL_CHUNKS, SAMPLE_CHUNK])
        maxima = pl.reshape(pl.row_max(mat, tmp_tile=tmp_panel), [1, SAMPLE_PANEL_CHUNKS])
        for lane in pl.range(SAMPLE_PANEL_CHUNKS):
            v = pl.tile.read(maxima, [0, lane])
            c_idx = pl.cast(panel * SAMPLE_PANEL_CHUNKS + lane, pl.INT32)
            if (panel == 0 and lane == 0) or v > best_val:
                best_val = v
                best_chunk = c_idx
    if has_tail > 0:
        tail_chunk = num_panels * SAMPLE_PANEL_CHUNKS
        tail_scores = pl.tile.load(logits, [row, leaf_begin + tail_chunk * SAMPLE_CHUNK], [1, SAMPLE_CHUNK])
        tmp_one = pl.create_tile([8, 32], dtype=pl.FP32)
        tail_max = _chunk_max_256(tail_scores, tmp_one)
        if tail_max > best_val:
            best_val = tail_max
            best_chunk = pl.cast(tail_chunk, pl.INT32)
    win_col = leaf_begin + pl.cast(best_chunk, pl.INDEX) * SAMPLE_CHUNK
    win_scores = pl.tile.load(logits, [row, win_col], [1, SAMPLE_CHUNK])
    win_off = pl.cast(0, pl.INT32)
    for off in pl.range(SAMPLE_CHUNK):
        scan = SAMPLE_CHUNK - 1 - off
        if pl.tile.read(win_scores, [0, scan]) == best_val:
            win_off = pl.cast(scan, pl.INT32)
    best_tok = pl.cast(win_col, pl.INT32) + win_off
    group = leaf // SAMPLE_GROUP_LEAVES
    slot = leaf % SAMPLE_GROUP_LEAVES
    pair_out = _pack_greedy_pair(best_val, best_tok)
    pl.store(pair_out, [row * SAMPLE_NUM_GROUPS + group, slot * COMPACT_PAIR_WIDTH], arena)


@pl.jit.inline
def _sort_leaf_topk(
    logits: pl.Tensor,
    arena: pl.Tensor,
    row: pl.Scalar[pl.INDEX],
    leaf: pl.Scalar[pl.INDEX],
):
    """Sort one 8192-wide leaf with hardware sort32+mrgsort and emit descending Top-1024 pairs.

    Ascend A3 sort32+mrgsort preserves ascending token-ID order for tied logits, matching
    lightning_indexer.py and torch.argsort(..., descending=True, stable=True).
    """
    leaf_begin = leaf * SAMPLE_LEAF_TILE
    valid_count = pl.min(SAMPLE_LEAF_TILE, VOCAB - leaf_begin)
    raw = pl.load(logits, [row, leaf_begin], [1, SAMPLE_LEAF_TILE], valid_shape=[1, valid_count])
    values = pl.tile.fillpad(raw, pad_value=pl.PadValue.min)
    indices = pl.add(pl.tile.arange(0, [1, SAMPLE_LEAF_TILE], dtype=pl.INT32), pl.cast(leaf_begin, pl.INT32))
    pairs = pl.tile.sort32(values, pl.reinterpret_view(indices, pl.UINT32))
    pairs = pl.tile.mrgsort(pairs, block_len=64)
    pairs = pl.tile.mrgsort(pairs, block_len=256)
    pairs = pl.tile.mrgsort(pairs, block_len=1024)
    pairs = pl.tile.mrgsort(pairs, block_len=4096)
    top_pairs = pl.tile.slice(pairs, [1, COMPACT_PAIR_WIDTH], [0, 0])
    group = leaf // SAMPLE_GROUP_LEAVES
    slot = leaf % SAMPLE_GROUP_LEAVES
    pl.store(top_pairs, [row * SAMPLE_NUM_GROUPS + group, slot * COMPACT_PAIR_WIDTH], arena)


@pl.jit.inline
def _merge_greedy_leaves(
    arena: pl.Tensor,
    row: pl.Scalar[pl.INDEX],
):
    """Reduce 16 leaf (max_val, token_id) pairs from arena into global lowest-index argmax."""
    best_val = pl.cast(FP32_NEG_INF, pl.FP32)
    best_tok = pl.cast(0, pl.INT32)
    row_base = row * SAMPLE_NUM_GROUPS
    for g in pl.range(SAMPLE_NUM_GROUPS):
        for s in pl.range(SAMPLE_GROUP_LEAVES):
            pair_in = pl.tile.load(arena, [row_base + g, s * COMPACT_PAIR_WIDTH], [1, 8])
            v = pl.tile.read(pair_in, [0, 0])
            idx = pl.tile.read(pl.reinterpret_view(pair_in, pl.INT32), [0, 1])
            if (g == 0 and s == 0) or v > best_val:
                best_val = v
                best_tok = idx
    return best_tok


@pl.jit.inline
def _merge_leaves_to_top1024(
    arena: pl.Tensor,
    row: pl.Scalar[pl.INDEX],
):
    """Merge 16 sorted leaf Top-1024 lists in UB via 4-way group + running 2-way mrgsort."""
    row_base = row * SAMPLE_NUM_GROUPS
    tmp_2way = pl.tile.create([1, 2 * COMPACT_PAIR_WIDTH], dtype=pl.FP32)

    grp0 = pl.tile.load(arena, [row_base + 0, 0], [1, SAMPLE_GROUP_WIDTH])
    top0 = pl.tile.slice(pl.tile.mrgsort(grp0, block_len=COMPACT_PAIR_WIDTH), [1, COMPACT_PAIR_WIDTH], [0, 0])

    grp1 = pl.tile.load(arena, [row_base + 1, 0], [1, SAMPLE_GROUP_WIDTH])
    top1 = pl.tile.slice(pl.tile.mrgsort(grp1, block_len=COMPACT_PAIR_WIDTH), [1, COMPACT_PAIR_WIDTH], [0, 0])
    acc = pl.tile.slice(pl.tile.mrgsort(top0, top1, tmp=tmp_2way), [1, COMPACT_PAIR_WIDTH], [0, 0])

    grp2 = pl.tile.load(arena, [row_base + 2, 0], [1, SAMPLE_GROUP_WIDTH])
    top2 = pl.tile.slice(pl.tile.mrgsort(grp2, block_len=COMPACT_PAIR_WIDTH), [1, COMPACT_PAIR_WIDTH], [0, 0])
    acc = pl.tile.slice(pl.tile.mrgsort(acc, top2, tmp=tmp_2way), [1, COMPACT_PAIR_WIDTH], [0, 0])

    grp3 = pl.tile.load(arena, [row_base + 3, 0], [1, SAMPLE_GROUP_WIDTH])
    top3 = pl.tile.slice(pl.tile.mrgsort(grp3, block_len=COMPACT_PAIR_WIDTH), [1, COMPACT_PAIR_WIDTH], [0, 0])
    top_pairs = pl.tile.slice(pl.tile.mrgsort(acc, top3, tmp=tmp_2way), [1, COMPACT_PAIR_WIDTH], [0, 0])

    top_vals = pl.tile.gather_mask(top_pairs, mask_pattern=pl.tile.MaskPattern.P0101)
    top_ids = pl.tile.gather_mask(top_pairs, mask_pattern=pl.tile.MaskPattern.P1010, output_dtype=pl.INT32)
    return top_vals, top_ids


@pl.jit.inline
def _sum_1024(
    weights: pl.Tile[[1, COMPACT_TOPK], pl.FP32],
    tmp_32x32: pl.Tile[[SAMPLE_TOPK_BLOCKS, SAMPLE_TOPK_BLOCK_LEN], pl.FP32],
):
    """Reduce a [1, 1024] FP32 weight tile to a scalar total via 32 x 32 aligned row_sum."""
    mat = pl.reshape(weights, [SAMPLE_TOPK_BLOCKS, SAMPLE_TOPK_BLOCK_LEN])
    block_sums = pl.reshape(pl.row_sum(mat, tmp_tile=tmp_32x32), [1, SAMPLE_TOPK_BLOCKS])
    total = pl.cast(0.0, pl.FP32)
    for b in pl.range(SAMPLE_TOPK_BLOCKS):
        total = total + pl.tile.read(block_sums, [0, b])
    return total


@pl.jit.inline
def _block_sums_1024(
    weights: pl.Tile[[1, COMPACT_TOPK], pl.FP32],
    tmp_32x32: pl.Tile[[SAMPLE_TOPK_BLOCKS, SAMPLE_TOPK_BLOCK_LEN], pl.FP32],
):
    """Compute 32 per-block sums and their scalar total over a [1, 1024] FP32 weight tile."""
    mat = pl.reshape(weights, [SAMPLE_TOPK_BLOCKS, SAMPLE_TOPK_BLOCK_LEN])
    block_sums = pl.reshape(pl.row_sum(mat, tmp_tile=tmp_32x32), [1, SAMPLE_TOPK_BLOCKS])
    total = pl.cast(0.0, pl.FP32)
    for b in pl.range(SAMPLE_TOPK_BLOCKS):
        total = total + pl.tile.read(block_sums, [0, b])
    return block_sums, total


@pl.jit.inline
def _prepare_top1024_weights(
    top_vals: pl.Tile[[1, COMPACT_TOPK], pl.FP32],
    ids_f: pl.Tile[[1, COMPACT_TOPK], pl.FP32],
    pos_f: pl.Tile[[1, COMPACT_TOPK], pl.FP32],
    tmp_32x32: pl.Tile[[SAMPLE_TOPK_BLOCKS, SAMPLE_TOPK_BLOCK_LEN], pl.FP32],
    temperature: pl.Scalar[pl.FP32],
    top_k: pl.Scalar[pl.INT32],
    top_p: pl.Scalar[pl.FP32],
):
    """Compute temperature/top-k/top-p filtered unnormalized weights in UB on sorted Top-1024."""
    row_max = pl.tile.read(top_vals, [0, 0])
    inv_temp = pl.cast(1.0, pl.FP32) / temperature
    weights = pl.exp(pl.mul(pl.sub(top_vals, row_max), inv_temp))

    # Exclude any out-of-vocab padding lanes (ids >= VOCAB).
    valid_id = pl.tile.cmps(ids_f, pl.const(VOCAB_F, pl.FP32), cmp_type=2)
    weights = pl.tile.select(valid_id, weights, 0.0)

    # Top-K truncation on descending sorted Top-1024 takes zero search rounds.
    k_limit = pl.cast(COMPACT_TOPK, pl.INT32)
    if top_k > 0 and top_k < COMPACT_TOPK:
        k_limit = top_k
        in_k = pl.tile.cmps(pos_f, pl.cast(k_limit, pl.FP32), cmp_type=2)
        weights = pl.tile.select(in_k, weights, 0.0)

    block_sums, total_w = _block_sums_1024(weights, tmp_32x32)

    # Nucleus Top-P cutoff via single two-level prefix scan (<= 64 UB scalar steps, 0 search rounds).
    if top_p > 0.0 and top_p < 1.0 and total_w > 0.0:
        target_mass = top_p * total_w
        cum = pl.cast(0.0, pl.FP32)
        cut_block = pl.cast(-1, pl.INT32)
        for b in pl.range(SAMPLE_TOPK_BLOCKS):
            if cut_block < 0:
                bs = pl.tile.read(block_sums, [0, b])
                if cum + bs >= target_mass:
                    cut_block = pl.cast(b, pl.INT32)
                else:
                    cum = cum + bs
        if cut_block >= 0:
            base = cut_block * pl.cast(SAMPLE_TOPK_BLOCK_LEN, pl.INT32)
            cut_idx = base + pl.cast(SAMPLE_TOPK_BLOCK_LEN - 1, pl.INT32)
            found = pl.cast(0, pl.INT32)
            for off in pl.range(SAMPLE_TOPK_BLOCK_LEN):
                if found == 0:
                    lane = base + pl.cast(off, pl.INT32)
                    cum = cum + pl.tile.read(weights, [0, pl.cast(lane, pl.INDEX)])
                    if cum >= target_mass:
                        cut_idx = lane
                        found = pl.cast(1, pl.INT32)
            p_limit = cut_idx + pl.cast(1, pl.INT32)
            if p_limit < k_limit:
                in_p = pl.tile.cmps(pos_f, pl.cast(p_limit, pl.FP32), cmp_type=2)
                weights = pl.tile.select(in_p, weights, 0.0)
                block_sums, total_w = _block_sums_1024(weights, tmp_32x32)
    return weights, block_sums, total_w


@pl.jit.inline
def _ub_cdf_sample_1024(
    weights: pl.Tile[[1, COMPACT_TOPK], pl.FP32],
    top_ids: pl.Tile[[1, COMPACT_TOPK], pl.INT32],
    block_sums: pl.Tile[[1, SAMPLE_TOPK_BLOCKS], pl.FP32],
    total_w: pl.Scalar[pl.FP32],
    uniform: pl.Scalar[pl.FP32],
    fallback_tok: pl.Scalar[pl.INT32],
):
    """Sample one token id in UB via two-level 32 x 32 CDF scan (<= 64 steps, zero GM loads)."""
    result = fallback_tok
    if total_w > 0.0:
        threshold = uniform * total_w
        cum = pl.cast(0.0, pl.FP32)
        sel_block = pl.cast(-1, pl.INT32)
        last_block = pl.cast(0, pl.INT32)
        local_thresh = pl.cast(0.0, pl.FP32)
        for b in pl.range(SAMPLE_TOPK_BLOCKS):
            if sel_block < 0:
                bs = pl.tile.read(block_sums, [0, b])
                if bs > 0.0:
                    last_block = pl.cast(b, pl.INT32)
                    if threshold < cum + bs:
                        sel_block = pl.cast(b, pl.INT32)
                        local_thresh = threshold - cum
                cum = cum + bs
        chosen_block = last_block
        if sel_block >= 0:
            chosen_block = sel_block
        else:
            local_thresh = total_w
        base = chosen_block * pl.cast(SAMPLE_TOPK_BLOCK_LEN, pl.INT32)
        local_cum = pl.cast(0.0, pl.FP32)
        sel_lane = pl.cast(-1, pl.INT32)
        last_lane = base
        for off in pl.range(SAMPLE_TOPK_BLOCK_LEN):
            if sel_lane < 0:
                lane = base + pl.cast(off, pl.INT32)
                w = pl.tile.read(weights, [0, pl.cast(lane, pl.INDEX)])
                local_cum = local_cum + w
                if w > 0.0:
                    last_lane = lane
                    if local_thresh < local_cum:
                        sel_lane = lane
        chosen_lane = last_lane
        if sel_lane >= 0:
            chosen_lane = sel_lane
        result = pl.tile.read(top_ids, [0, pl.cast(chosen_lane, pl.INDEX)])
    return result


@pl.jit.inline(auto_scope=False)
def sample_rows(
    logits: pl.Tensor,
    logit_row_indices: pl.Tensor,
    sampling_temperatures: pl.Tensor,
    sampling_top_ks: pl.Tensor,
    sampling_top_ps: pl.Tensor,
    sampling_seeds: pl.Tensor,
    sampling_positions: pl.Tensor,
    sampled_ids: pl.Tensor,
):
    """Sample fresh tokens from logits[0..rows) using Split-N Top-1024 + UB sorted sampling.

    Stochastic sampling operates on the descending COMPACT_TOPK (1024) candidate set even
    when top_k is unrestricted, aligning with A5's compact sampler. Slots whose
    logit_row_indices entry is negative are skipped without sorting and emit token ID 0.
    """
    rows = pl.tensor.dim(logits, 0)
    arena = pl.create_tensor([rows * SAMPLE_NUM_GROUPS, SAMPLE_GROUP_WIDTH], dtype=pl.FP32)

    # Stage 1: Split-N across all 16 leaves per active row to saturate available AIV cores.
    total_leaves = rows * SAMPLE_NUM_LEAVES
    leaf_workers = pl.max(1, pl.min(total_leaves, pl.system.available_aiv_count()))
    with pl.spmd(leaf_workers, name_hint="a3_sample_leaf_topk"):
        worker = pl.tile.get_block_idx()
        stride = pl.tile.get_block_num()
        for work in pl.range(worker, total_leaves, stride):
            row = work // SAMPLE_NUM_LEAVES
            leaf = work % SAMPLE_NUM_LEAVES
            row_idx = pl.read(logit_row_indices, [row])
            if row_idx >= 0:
                temperature = pl.read(sampling_temperatures, [row])
                if temperature < SAMPLING_EPS:
                    _greedy_leaf_argmax(logits, arena, row, leaf)
                else:
                    _sort_leaf_topk(logits, arena, row, leaf)

    # Stage 2: 4x4 in-UB merge + fused temperature/top-k/top-p/CDF sampling.
    merge_workers = pl.max(1, pl.min(rows, pl.system.available_aiv_count()))
    with pl.spmd(merge_workers, name_hint="a3_sample_merge_draw"):
        worker = pl.tile.get_block_idx()
        stride = pl.tile.get_block_num()
        pos_f = pl.tile.cast(pl.tile.arange(0, [1, COMPACT_TOPK], dtype=pl.INT32), pl.FP32)
        tmp_32x32 = pl.create_tile([SAMPLE_TOPK_BLOCKS, SAMPLE_TOPK_BLOCK_LEN], dtype=pl.FP32)
        for row in pl.range(worker, rows, stride):
            row_idx = pl.read(logit_row_indices, [row])
            token = pl.cast(0, pl.INT32)
            if row_idx >= 0:
                temperature = pl.read(sampling_temperatures, [row])
                if temperature < SAMPLING_EPS:
                    token = _merge_greedy_leaves(arena, row)
                else:
                    top_k = pl.read(sampling_top_ks, [row])
                    top_p = pl.read(sampling_top_ps, [row])
                    seed = pl.read(sampling_seeds, [row])
                    pos = pl.read(sampling_positions, [row])
                    top_vals, top_ids = _merge_leaves_to_top1024(arena, row)
                    ids_f = pl.tile.cast(top_ids, pl.FP32)
                    weights, block_sums, total_w = _prepare_top1024_weights(
                        top_vals, ids_f, pos_f, tmp_32x32, temperature, top_k, top_p
                    )
                    fallback_tok = pl.tile.read(top_ids, [0, 0])
                    u = _counter_uniform(seed, pos, TARGET_STREAM)
                    token = _ub_cdf_sample_1024(weights, top_ids, block_sums, total_w, u, fallback_tok)
            out_row = pl.tile.full([1, SAMPLED_IDS_PAD], dtype=pl.INT32, value=0)
            pl.tile.write(out_row, [0, 0], token)
            pl.store(out_row, [row, 0], sampled_ids)
    return sampled_ids


@pl.jit.inline(auto_scope=False)
def dspark_rejection_sample(
    logits: pl.Tensor,
    draft_ids: pl.Tensor,
    active_widths: pl.Tensor,
    sampling_temperatures: pl.Tensor,
    sampling_top_ks: pl.Tensor,
    sampling_top_ps: pl.Tensor,
    sampling_seeds: pl.Tensor,
    position_ids: pl.Tensor,
    sampled_ids: pl.Tensor,
    active_rows: pl.Scalar[pl.INT32],
):
    """Perform per-row greedy or lossless stochastic rejection sampling via Split-N Top-1024.

    Stochastic candidate support is capped at COMPACT_TOPK (1024) descending logits,
    matching A5's compact rejection sampler. Inactive verification rows (step >= width)
    are skipped and emit (0, 0).
    """
    if active_rows > 0:
        rows_cap = pl.tensor.dim(logits, 0)
        arena = pl.create_tensor([rows_cap * SAMPLE_NUM_GROUPS, SAMPLE_GROUP_WIDTH], dtype=pl.FP32)

        # Stage 1: Split-N across active_rows * 16 leaves, skipping inactive verification rows.
        total_leaves = active_rows * SAMPLE_NUM_LEAVES
        leaf_workers = pl.max(1, pl.min(total_leaves, pl.system.available_aiv_count()))
        with pl.spmd(leaf_workers, name_hint="a3_dspark_leaf_topk"):
            worker = pl.tile.get_block_idx()
            stride = pl.tile.get_block_num()
            for work in pl.range(worker, total_leaves, stride):
                row = work // SAMPLE_NUM_LEAVES
                leaf = work % SAMPLE_NUM_LEAVES
                req = row // DSPARK_VERIFY_ROWS
                step = row % DSPARK_VERIFY_ROWS
                width = pl.read(active_widths, [req])
                if step < width:
                    temperature = pl.read(sampling_temperatures, [req])
                    if temperature < SAMPLING_EPS:
                        _greedy_leaf_argmax(logits, arena, row, leaf)
                    else:
                        _sort_leaf_topk(logits, arena, row, leaf)

        # Stage 2: 4x4 in-UB merge + fused rejection and residual bonus sampling.
        merge_workers = pl.max(1, pl.min(active_rows, pl.system.available_aiv_count()))
        with pl.spmd(merge_workers, name_hint="a3_dspark_merge_reject"):
            worker = pl.tile.get_block_idx()
            stride = pl.tile.get_block_num()
            pos_f = pl.tile.cast(pl.tile.arange(0, [1, COMPACT_TOPK], dtype=pl.INT32), pl.FP32)
            tmp_32x32 = pl.create_tile([SAMPLE_TOPK_BLOCKS, SAMPLE_TOPK_BLOCK_LEN], dtype=pl.FP32)
            for row in pl.range(worker, active_rows, stride):
                req = row // DSPARK_VERIFY_ROWS
                step = row % DSPARK_VERIFY_ROWS
                width = pl.read(active_widths, [req])
                token = pl.cast(0, pl.INT32)
                decision = pl.cast(0, pl.INT32)
                if step < width:
                    temperature = pl.read(sampling_temperatures, [req])
                    if temperature < SAMPLING_EPS:
                        token = _merge_greedy_leaves(arena, row)
                        decision = pl.cast(0, pl.INT32)
                    else:
                        top_k = pl.read(sampling_top_ks, [req])
                        top_p = pl.read(sampling_top_ps, [req])
                        seed = pl.read(sampling_seeds, [req])
                        pos = pl.read(position_ids, [row])
                        top_vals, top_ids = _merge_leaves_to_top1024(arena, row)
                        ids_f = pl.tile.cast(top_ids, pl.FP32)
                        weights, block_sums, total_w = _prepare_top1024_weights(
                            top_vals, ids_f, pos_f, tmp_32x32, temperature, top_k, top_p
                        )
                        fallback_tok = pl.tile.read(top_ids, [0, 0])
                        if step < width - 1:
                            # Lossless rejection for deterministic Markov draft q(x) = 1_{x == draft_tok}.
                            draft_tok = pl.read(draft_ids, [req, step])
                            w_draft = pl.cast(0.0, pl.FP32)
                            if draft_tok >= 0 and draft_tok < VOCAB:
                                is_draft = pl.tile.cmps(ids_f, pl.cast(draft_tok, pl.FP32), cmp_type=0)
                                draft_tile = pl.tile.select(is_draft, weights, 0.0)
                                w_draft = _sum_1024(draft_tile, tmp_32x32)
                            u_acc = _counter_uniform(seed, pos, ACCEPT_STREAM)
                            if total_w > 0.0 and u_acc * total_w < w_draft:
                                token = draft_tok
                                decision = pl.cast(1, pl.INT32)
                            else:
                                if w_draft > 0.0:
                                    not_draft = pl.tile.cmps(ids_f, pl.cast(draft_tok, pl.FP32), cmp_type=1)
                                    weights = pl.tile.select(not_draft, weights, 0.0)
                                    block_sums, total_w = _block_sums_1024(weights, tmp_32x32)
                                if total_w > 0.0:
                                    u_corr = _counter_uniform(seed, pos, CORRECTION_STREAM)
                                    token = _ub_cdf_sample_1024(
                                        weights, top_ids, block_sums, total_w, u_corr, fallback_tok
                                    )
                                else:
                                    token = draft_tok
                                decision = pl.cast(-1, pl.INT32)
                        else:
                            u_bonus = _counter_uniform(seed, pos, TARGET_STREAM)
                            token = _ub_cdf_sample_1024(
                                weights, top_ids, block_sums, total_w, u_bonus, fallback_tok
                            )
                            decision = pl.cast(0, pl.INT32)
                out_row = pl.tile.full([1, SAMPLED_IDS_PAD], dtype=pl.INT32, value=0)
                pl.tile.write(out_row, [0, 0], token)
                pl.tile.write(out_row, [0, 1], decision)
                pl.store(out_row, [row, 0], sampled_ids)
    return sampled_ids


# ---------------------------------------------------------------------------
# Standalone NPU test entries and CPU golden reference
# ---------------------------------------------------------------------------
TEST_SAMPLE_ROWS = 16
TEST_DSPARK_REQS = 2
TEST_DSPARK_ROWS = TEST_DSPARK_REQS * DSPARK_VERIFY_ROWS


@pl.jit(auto_scope=False)
def sample_test(
    logits: pl.Tensor[[TEST_SAMPLE_ROWS, VOCAB], pl.FP32],
    logit_row_indices: pl.Tensor[[TEST_SAMPLE_ROWS], pl.INT32],
    sampling_temperatures: pl.Tensor[[TEST_SAMPLE_ROWS], pl.FP32],
    sampling_top_ks: pl.Tensor[[TEST_SAMPLE_ROWS], pl.INT32],
    sampling_top_ps: pl.Tensor[[TEST_SAMPLE_ROWS], pl.FP32],
    sampling_seeds: pl.Tensor[[TEST_SAMPLE_ROWS], pl.INT64],
    sampling_positions: pl.Tensor[[TEST_SAMPLE_ROWS], pl.INT32],
    sampled_ids: pl.Out[pl.Tensor[[TEST_SAMPLE_ROWS, SAMPLED_IDS_PAD], pl.INT32]],
):
    return sample_rows(
        logits, logit_row_indices, sampling_temperatures, sampling_top_ks, sampling_top_ps,
        sampling_seeds, sampling_positions, sampled_ids,
    )


@pl.jit(auto_scope=False)
def rejection_test(
    logits: pl.Tensor[[TEST_DSPARK_ROWS, VOCAB], pl.FP32],
    draft_ids: pl.Tensor[[TEST_DSPARK_REQS, DSPARK_DRAFT_ROWS], pl.INT32],
    active_widths: pl.Tensor[[TEST_DSPARK_REQS], pl.INT32],
    sampling_temperatures: pl.Tensor[[TEST_DSPARK_REQS], pl.FP32],
    sampling_top_ks: pl.Tensor[[TEST_DSPARK_REQS], pl.INT32],
    sampling_top_ps: pl.Tensor[[TEST_DSPARK_REQS], pl.FP32],
    sampling_seeds: pl.Tensor[[TEST_DSPARK_REQS], pl.INT64],
    position_ids: pl.Tensor[[TEST_DSPARK_ROWS], pl.INT32],
    sampled_ids: pl.Out[pl.Tensor[[TEST_DSPARK_ROWS, SAMPLED_IDS_PAD], pl.INT32]],
):
    return dspark_rejection_sample(
        logits, draft_ids, active_widths, sampling_temperatures, sampling_top_ks,
        sampling_top_ps, sampling_seeds, position_ids, sampled_ids,
        pl.cast(TEST_DSPARK_ROWS, pl.INT32),
    )


def golden_uniform(seed: int, position: int, stream: int) -> float:
    """Bit-exact Python mirror of _counter_uniform."""
    mask = 0xFFFFFFFF
    seed_lo = seed & mask
    seed_hi = (seed >> 32) & mask
    mixed_seed = (seed_lo ^ ((seed_hi * SEED_HI_MULTIPLIER) & mask)) & mask
    word = (mixed_seed + (position & mask) * POSITION_MULTIPLIER + stream) & mask
    word = ((word ^ (word >> 16)) * HASH_MULTIPLIER) & mask
    word = ((word ^ (word >> 16)) * HASH_MULTIPLIER) & mask
    key = (word ^ (word >> 16)) & 0x7FFFFFFF
    return ((key >> 8) + 0.5) * UINT23_SCALE


def _golden_compact_top1024(logits_row, temperature: float, top_k: int, top_p: float):
    """Mirror Compact Top-1024 descending sort and temperature/top-k/top-p filtering."""
    import torch

    row = logits_row.float()
    order = torch.argsort(row, descending=True, stable=True)[:COMPACT_TOPK]
    top_vals = row[order]
    row_max = float(top_vals[0].item())
    w = torch.exp((top_vals - row_max) / temperature)
    k_limit = min(top_k, COMPACT_TOPK) if top_k > 0 else COMPACT_TOPK
    if k_limit < COMPACT_TOPK:
        w[k_limit:] = 0.0
    block_sums = w.reshape(SAMPLE_TOPK_BLOCKS, SAMPLE_TOPK_BLOCK_LEN).sum(dim=1)
    total = float(block_sums.sum().item())
    if 0.0 < top_p < 1.0 and total > 0.0:
        target_mass = float(torch.tensor(top_p * total, dtype=torch.float32).item())
        cum = 0.0
        cut_block = -1
        for b in range(SAMPLE_TOPK_BLOCKS):
            bs = float(block_sums[b].item())
            if float(torch.tensor(cum + bs, dtype=torch.float32).item()) >= target_mass:
                cut_block = b
                break
            cum = float(torch.tensor(cum + bs, dtype=torch.float32).item())
        if cut_block >= 0:
            base = cut_block * SAMPLE_TOPK_BLOCK_LEN
            cut_idx = base + SAMPLE_TOPK_BLOCK_LEN - 1
            for off in range(SAMPLE_TOPK_BLOCK_LEN):
                cum = float(torch.tensor(cum + float(w[base + off].item()), dtype=torch.float32).item())
                if cum >= target_mass:
                    cut_idx = base + off
                    break
            p_limit = cut_idx + 1
            if p_limit < k_limit:
                w[p_limit:] = 0.0
    return order.to(torch.int32), w


def _golden_compact_cdf_sample(top_ids, weights, uniform: float, fallback_tok: int) -> int:
    import torch

    block_sums = weights.reshape(SAMPLE_TOPK_BLOCKS, SAMPLE_TOPK_BLOCK_LEN).sum(dim=1)
    total = float(block_sums.sum().item())
    if total <= 0.0:
        return fallback_tok
    thresh = float(torch.tensor(uniform * total, dtype=torch.float32).item())
    cum = 0.0
    sel_block = -1
    last_block = 0
    local_thresh = total
    for b in range(SAMPLE_TOPK_BLOCKS):
        bs = float(block_sums[b].item())
        if bs > 0.0:
            last_block = b
            if thresh < float(torch.tensor(cum + bs, dtype=torch.float32).item()):
                sel_block = b
                local_thresh = float(torch.tensor(thresh - cum, dtype=torch.float32).item())
                break
        cum = float(torch.tensor(cum + bs, dtype=torch.float32).item())
    chosen_block = sel_block if sel_block >= 0 else last_block
    base = chosen_block * SAMPLE_TOPK_BLOCK_LEN
    local_cum = 0.0
    sel_lane = -1
    last_lane = base
    for off in range(SAMPLE_TOPK_BLOCK_LEN):
        lane = base + off
        w = float(weights[lane].item())
        local_cum = float(torch.tensor(local_cum + w, dtype=torch.float32).item())
        if w > 0.0:
            last_lane = lane
            if local_thresh < local_cum:
                sel_lane = lane
                break
    chosen_lane = sel_lane if sel_lane >= 0 else last_lane
    return int(top_ids[chosen_lane].item())


def golden_sample(tensors):
    import torch

    tensors["sampled_ids"].zero_()
    for r in range(TEST_SAMPLE_ROWS):
        if int(tensors["logit_row_indices"][r]) < 0:
            tensors["sampled_ids"][r, 0] = 0
            continue
        row = tensors["logits"][r].float()
        temp = float(tensors["sampling_temperatures"][r])
        top_k = int(tensors["sampling_top_ks"][r])
        top_p = float(tensors["sampling_top_ps"][r])
        seed = int(tensors["sampling_seeds"][r])
        pos = int(tensors["sampling_positions"][r])
        if temp < SAMPLING_EPS:
            tok = int(torch.argmax(row).item())
        else:
            top_ids, w = _golden_compact_top1024(row, temp, top_k, top_p)
            u = golden_uniform(seed, pos, TARGET_STREAM)
            tok = _golden_compact_cdf_sample(top_ids, w, u, int(top_ids[0].item()))
        tensors["sampled_ids"][r, 0] = tok


def golden_rejection(tensors):
    import torch

    tensors["sampled_ids"].zero_()
    for req in range(TEST_DSPARK_REQS):
        width = int(tensors["active_widths"][req])
        temp = float(tensors["sampling_temperatures"][req])
        top_k = int(tensors["sampling_top_ks"][req])
        top_p = float(tensors["sampling_top_ps"][req])
        seed = int(tensors["sampling_seeds"][req])
        for step in range(width):
            row_idx = req * DSPARK_VERIFY_ROWS + step
            row = tensors["logits"][row_idx].float()
            pos = int(tensors["position_ids"][row_idx])
            if temp < SAMPLING_EPS:
                tensors["sampled_ids"][row_idx, 0] = int(torch.argmax(row).item())
                tensors["sampled_ids"][row_idx, 1] = 0
            else:
                top_ids, w = _golden_compact_top1024(row, temp, top_k, top_p)
                total = float(w.reshape(SAMPLE_TOPK_BLOCKS, SAMPLE_TOPK_BLOCK_LEN).sum(dim=1).sum().item())
                fallback = int(top_ids[0].item())
                if step < width - 1:
                    draft_tok = int(tensors["draft_ids"][req, step])
                    match = top_ids == draft_tok
                    w_draft = float(w[match].sum().item()) if bool(match.any()) else 0.0
                    u_acc = golden_uniform(seed, pos, ACCEPT_STREAM)
                    if total > 0.0 and float(torch.tensor(u_acc * total, dtype=torch.float32).item()) < w_draft:
                        tensors["sampled_ids"][row_idx, 0] = draft_tok
                        tensors["sampled_ids"][row_idx, 1] = 1
                    else:
                        w_rem = w.clone()
                        if bool(match.any()):
                            w_rem[match] = 0.0
                        rem_total = float(
                            w_rem.reshape(SAMPLE_TOPK_BLOCKS, SAMPLE_TOPK_BLOCK_LEN).sum(dim=1).sum().item()
                        )
                        if rem_total > 0.0:
                            u_corr = golden_uniform(seed, pos, CORRECTION_STREAM)
                            tok = _golden_compact_cdf_sample(top_ids, w_rem, u_corr, fallback)
                        else:
                            tok = draft_tok
                        tensors["sampled_ids"][row_idx, 0] = tok
                        tensors["sampled_ids"][row_idx, 1] = -1
                else:
                    u_bonus = golden_uniform(seed, pos, TARGET_STREAM)
                    tensors["sampled_ids"][row_idx, 0] = _golden_compact_cdf_sample(top_ids, w, u_bonus, fallback)
                    tensors["sampled_ids"][row_idx, 1] = 0


def build_sample_specs():
    import torch
    from golden import TensorSpec

    def init_logits():
        gen = torch.Generator().manual_seed(20260821)
        logits = torch.randn(TEST_SAMPLE_ROWS, VOCAB, generator=gen, dtype=torch.float32)
        logits[0, 7] = 20.0
        logits[1].zero_()
        logits[2].fill_(-1.0)
        logits[2, [17, 60000, VOCAB - 1]] = 1.0
        logits[3, 42] = 20.0
        logits[4, 0:1200] = 10.0
        logits[5] = torch.linspace(-1e-6, 1e-6, VOCAB)
        logits[5, 0] = 1.0
        logits[6:10].fill_(-40.0)
        logits[6:10, 17] = 0.0
        logits[6:10, 60000] = 1.0986122886681098
        # Row 13 is disabled (logit_row_indices[13] == -1) with zero logits and positive temperature;
        # device sampling must skip it and preserve sampled ID 0.
        logits[13].zero_()
        return logits

    row_indices = torch.arange(TEST_SAMPLE_ROWS, dtype=torch.int32)
    row_indices[13] = -1
    temps = torch.tensor(
        [0.0, 0.0, 0.7, 0.5, 0.8, 1.0, 0.7, 1.0, 0.5, 2.0, 0.6, 0.9, 1.2, 0.8, 0.4, 1.5],
        dtype=torch.float32,
    )
    top_ks = torch.tensor(
        [-1, -1, 2, 16, 100, -1, -1, 2, -1, 1, 50, 200, 1024, -1, 8, -1],
        dtype=torch.int32,
    )
    top_ps = torch.tensor(
        [1.0, 1.0, 0.9, 0.95, 0.8, 0.5, 0.95, 1.0, 0.6, 1.0, 0.9, 0.95, 0.85, 1.0, 0.7, 0.99],
        dtype=torch.float32,
    )
    seeds = torch.tensor(
        [0, 0, 19, 1234, 42, 99, 2026, (1 << 40) + 7, 65537, 999, 11, 22, 33, 44, 55, 66],
        dtype=torch.int64,
    )
    positions = torch.tensor(
        [0, 1, 17, 1024, 4, 55, 4096, 32767, 8, 9, 10, 11, 12, 13, 14, 15],
        dtype=torch.int32,
    )
    return [
        TensorSpec("logits", [TEST_SAMPLE_ROWS, VOCAB], torch.float32, init_value=init_logits),
        TensorSpec("logit_row_indices", [TEST_SAMPLE_ROWS], torch.int32, init_value=row_indices),
        TensorSpec("sampling_temperatures", [TEST_SAMPLE_ROWS], torch.float32, init_value=temps),
        TensorSpec("sampling_top_ks", [TEST_SAMPLE_ROWS], torch.int32, init_value=top_ks),
        TensorSpec("sampling_top_ps", [TEST_SAMPLE_ROWS], torch.float32, init_value=top_ps),
        TensorSpec("sampling_seeds", [TEST_SAMPLE_ROWS], torch.int64, init_value=seeds),
        TensorSpec("sampling_positions", [TEST_SAMPLE_ROWS], torch.int32, init_value=positions),
        TensorSpec("sampled_ids", [TEST_SAMPLE_ROWS, SAMPLED_IDS_PAD], torch.int32),
    ]


def build_greedy_specs():
    import torch
    from golden import TensorSpec

    specs = build_sample_specs()
    row_indices = torch.arange(TEST_SAMPLE_ROWS, dtype=torch.int32)
    temps = torch.zeros(TEST_SAMPLE_ROWS, dtype=torch.float32)
    return [
        specs[0],
        TensorSpec("logit_row_indices", [TEST_SAMPLE_ROWS], torch.int32, init_value=row_indices),
        TensorSpec("sampling_temperatures", [TEST_SAMPLE_ROWS], torch.float32, init_value=temps),
        specs[3],
        specs[4],
        specs[5],
        specs[6],
        specs[7],
    ]


def build_rejection_specs():
    import torch
    from golden import TensorSpec

    logits = torch.full((TEST_DSPARK_ROWS, VOCAB), -40.0, dtype=torch.float32)
    # Req 0: greedy (T=0.0).
    for step in range(DSPARK_VERIFY_ROWS):
        logits[step, 100 + step] = 10.0
    # Req 1: stochastic (T=0.8, top_p=0.95, top_k=32).
    # step 0: peaked at draft 500 -> accept; step 1: peaked at 601 (draft is 501) -> reject & emit 601;
    # step 2..4: mixed two-token distribution; step 5: bonus row.
    logits[DSPARK_VERIFY_ROWS + 0, 500] = 20.0
    logits[DSPARK_VERIFY_ROWS + 1, 601] = 20.0
    logits[DSPARK_VERIFY_ROWS + 2, [502, 700, 701]] = torch.tensor([1.0, 2.0, 1.5])
    logits[DSPARK_VERIFY_ROWS + 3, [503, 800]] = torch.tensor([0.5, 0.5])
    logits[DSPARK_VERIFY_ROWS + 4, [504, 900, 901]] = torch.tensor([2.5, 1.0, 0.5])
    logits[DSPARK_VERIFY_ROWS + 5, [1000, 1001, 1002]] = torch.tensor([1.0, 3.0, 2.0])

    draft_ids = torch.tensor(
        [[100, 101, 999, 103, 104], [500, 501, 502, 503, 504]],
        dtype=torch.int32,
    )
    active_widths = torch.tensor([DSPARK_VERIFY_ROWS, DSPARK_VERIFY_ROWS], dtype=torch.int32)
    temps = torch.tensor([0.0, 0.8], dtype=torch.float32)
    top_ks = torch.tensor([-1, 32], dtype=torch.int32)
    top_ps = torch.tensor([1.0, 0.95], dtype=torch.float32)
    seeds = torch.tensor([0, (3 << 35) + 71], dtype=torch.int64)
    positions = torch.arange(TEST_DSPARK_ROWS, dtype=torch.int32) + 128
    return [
        TensorSpec("logits", [TEST_DSPARK_ROWS, VOCAB], torch.float32, init_value=logits),
        TensorSpec("draft_ids", [TEST_DSPARK_REQS, DSPARK_DRAFT_ROWS], torch.int32, init_value=draft_ids),
        TensorSpec("active_widths", [TEST_DSPARK_REQS], torch.int32, init_value=active_widths),
        TensorSpec("sampling_temperatures", [TEST_DSPARK_REQS], torch.float32, init_value=temps),
        TensorSpec("sampling_top_ks", [TEST_DSPARK_REQS], torch.int32, init_value=top_ks),
        TensorSpec("sampling_top_ps", [TEST_DSPARK_REQS], torch.float32, init_value=top_ps),
        TensorSpec("sampling_seeds", [TEST_DSPARK_REQS], torch.int64, init_value=seeds),
        TensorSpec("position_ids", [TEST_DSPARK_ROWS], torch.int32, init_value=positions),
        TensorSpec("sampled_ids", [TEST_DSPARK_ROWS, SAMPLED_IDS_PAD], torch.int32),
    ]


if __name__ == "__main__":
    import argparse
    import sys
    from pathlib import Path

    lib_root = str(Path(__file__).resolve().parents[2])
    if lib_root not in sys.path:
        sys.path.insert(0, lib_root)

    from golden import run

    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("-p", "--platform", choices=("a2a3",), default="a2a3")
    parser.add_argument("--sim", action="store_true", default=False)
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--compile-only", action="store_true", default=False)
    parser.add_argument("--mode", choices=("all", "sample", "greedy", "rejection"), default="all")
    args = parser.parse_args()

    cases = []
    if args.mode in ("all", "sample"):
        cases.append(("sample", sample_test, build_sample_specs(), golden_sample))
    if args.mode in ("all", "greedy"):
        cases.append(("greedy", sample_test, build_greedy_specs(), golden_sample))
    if args.mode in ("all", "rejection"):
        cases.append(("rejection", rejection_test, build_rejection_specs(), golden_rejection))

    for name, fn, specs, golden_fn in cases:
        result = run(
            fn=fn,
            specs=specs,
            golden_fn=golden_fn,
            compile_only=args.compile_only,
            config=dict(backend_type=args.platform, execution_mode=args.sim, device_id=args.device),
            rtol=0,
            atol=0,
        )
        if not result.passed:
            print(f"[A3 SAMPLE:{name}] FAILED: {result.error}", flush=True)
            raise SystemExit(1)
        print(f"[A3 SAMPLE:{name}] PASSED.", flush=True)
