# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""V4.1 DSpark Markov sampling."""

import pypto.language as pl
import torch

from config import (
    B_DYN as B_DYN, DP_SIZE,
    DSPARK_MARKOV_RANK, DSPARK_QUERY_WIDTH,
    EP_SIZE, FLASH, DECODE_BATCH, MAX_DECODE_BATCH,
    SUPPORTED_EP_SIZES, SUPPORTED_LM_HEAD_TP_SIZES, LM_HEAD_TP_SIZE,
)
from sample import (
    COMPACT_MIN_PROB, COMPACT_NEG_INF, COMPACT_POOL_ROWS, COMPACT_POOL_SLOTS,
    COMPACT_SCALE, COMPACT_TOPK, merge_topk, topk_row,
)


# model config
D = FLASH.hidden_size
VOCAB = FLASH.vocab_size
MARKOV_RANK = DSPARK_MARKOV_RANK

# Top-p search bounds and sampling sequence offsets.
MIN_PROB_BITS = 0x2F800000  # 2**-32
MAX_PROB_BITS = 0x3F8020C5  # 1.001f
SEED_OFFSET = 1000000007
POSITION_STEP = 10000019

# Shared logit capacity.
LOGIT_ROWS = (DECODE_BATCH * DSPARK_QUERY_WIDTH + 15) // 16 * 16
GROUP_LOGIT_ROWS = LM_HEAD_TP_SIZE * LOGIT_ROWS

# Compact Markov recurrence geometry.
COMPACT_AIV_WORKERS = 64
COMPACT_AIC_WORKERS = 32
# Four resident BF16 K64 fragments and two FP32 N256 accumulators fit M128.
COMPACT_M_TILE = min(128, (DECODE_BATCH + 15) // 16 * 16)
COMPACT_W2_ROWS = min(COMPACT_M_TILE, DECODE_BATCH)
COMPACT_W2_ROW_TILES = (DECODE_BATCH + COMPACT_M_TILE - 1) // COMPACT_M_TILE
COMPACT_W2_N_TILE = 256
COMPACT_W2_K_TILE = MARKOV_RANK
COMPACT_MAD_K_TILE = 64
COMPACT_W2_STAGES = 3
COMPACT_W2_PREFETCH = 2
COMPACT_FEATURES = D + MARKOV_RANK
COMPACT_LANES_TILE = 64
COMPACT_ITEMS_TILE = 8

# Split-N TopK saturates all 64 AIVs at small DECODE_BATCH (strict net win for B <= 16).
if DECODE_BATCH <= 16:
    SPLIT_N_SHARDS = min(8, max(1, COMPACT_AIV_WORKERS // DECODE_BATCH))
    while 64 % SPLIT_N_SHARDS != 0:
        SPLIT_N_SHARDS -= 1
else:
    SPLIT_N_SHARDS = 1
SHARD_BUF_ROWS = DECODE_BATCH * SPLIT_N_SHARDS if SPLIT_N_SHARDS > 1 else 1

# L2 cache policy: pin W2 until the last projection, then demote, keep logits L2-warm for TopK.
W2_CACHE_EARLY = pl.CachePolicy.NORMAL_PERSISTENT
W2_CACHE_FINAL = pl.CachePolicy.NORMAL_FIRST_VICTIM
W2_OUT_CACHE = pl.CachePolicy.NORMAL_FIRST_VICTIM


@pl.jit.inline(auto_scope=False)
def markov_gather_step0(
    initial: pl.Tensor[[1, DECODE_BATCH], pl.INT32],
    embedding: pl.Tensor[[VOCAB, MARKOV_RANK], pl.BF16],
    output: pl.Tensor[[DECODE_BATCH, MARKOV_RANK], pl.BF16],
):
    """Gather the initial Markov embeddings for all requests."""
    workers = pl.min(DECODE_BATCH, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="markov_gather_vector"):
        for row in pl.range(pl.tile.get_block_idx(), DECODE_BATCH, pl.tile.get_block_num()):
            stage = pl.tile.full([1, MARKOV_RANK], pl.BF16, 0)
            idx = pl.read(initial, [0, row])
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 0)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 0)
            if idx >= 0 and idx < VOCAB:
                stage = pl.tile.gather_row(stage, embedding, [0, 0], [idx, 0], [1, MARKOV_RANK])
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE3, 0)
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE3, 0)
            output = pl.tile.store(stage, [row, 0], output, cache=pl.CachePolicy.NOT_ALLOC_CLEAN)
            pl.system.barrier(pipe=pl.PipeType.ALL)
    return output


@pl.jit.inline(auto_scope=False)
def markov_w2(
    activation: pl.Tensor[[DECODE_BATCH, MARKOV_RANK], pl.BF16],
    weights: pl.Tensor[[VOCAB, MARKOV_RANK], pl.BF16],
    logits: pl.Tensor[[DECODE_BATCH * DSPARK_QUERY_WIDTH, VOCAB], pl.FP32],
    step: pl.Scalar[pl.INT32],
    weight_cache: pl.constexpr,
    out_cache: pl.constexpr,
):
    """3-stage software-pipelined contiguous [256, 256] BF16 W2 projection with L0A-resident activation."""
    pl.static_assert(VOCAB % COMPACT_W2_N_TILE == 0, "VOCAB must be divisible by 256")
    pl.static_assert(MARKOV_RANK == 256, "MARKOV_RANK must be 256")
    total_panels = VOCAB // COMPACT_W2_N_TILE
    pl.static_assert(DECODE_BATCH % COMPACT_W2_ROWS == 0, "Markov W2 expects complete row tiles")
    workers = pl.min(COMPACT_AIC_WORKERS, pl.system.available_cluster_count())
    with pl.spmd(workers, name_hint="markov_w2_cube"):
        worker = pl.tile.get_block_idx()
        output = pl.tensor.view(logits, [DECODE_BATCH, VOCAB], offsets=[step, 0], steps=[DSPARK_QUERY_WIDTH, 1])
        # Interleave the row tiles across Cube workers in a single projection launch.
        cores = pl.tile.get_block_num()
        groups = pl.min(COMPACT_W2_ROW_TILES, cores)
        group = worker % groups
        lane = worker // groups
        panel_stride = (cores - 1 - group) // groups + 1
        for tile in pl.range(group, COMPACT_W2_ROW_TILES, groups):
            row = tile * COMPACT_M_TILE
            resident: pl.Tile[[COMPACT_M_TILE, MARKOV_RANK], pl.BF16, pl.MemRef("w2_a_l1"), pl.Mem.Mat] = pl.load(
                activation, [row, 0], [COMPACT_M_TILE, MARKOV_RANK],
                valid_shape=[COMPACT_W2_ROWS, MARKOV_RANK], target_memory=pl.Mem.Mat,
            )
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 7)
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 7)
            a_0: pl.Tile[[COMPACT_M_TILE, COMPACT_MAD_K_TILE], pl.BF16, pl.MemRef("w2_a_l0", slots=4)[0], pl.Mem.Left] = pl.tile.extract(
                resident, 0, 0, [COMPACT_M_TILE, COMPACT_MAD_K_TILE], target_memory=pl.Mem.Left,
            )
            a_1: pl.Tile[[COMPACT_M_TILE, COMPACT_MAD_K_TILE], pl.BF16, pl.MemRef("w2_a_l0", slots=4)[1], pl.Mem.Left] = pl.tile.extract(
                resident, 0, 64, [COMPACT_M_TILE, COMPACT_MAD_K_TILE], target_memory=pl.Mem.Left,
            )
            a_2: pl.Tile[[COMPACT_M_TILE, COMPACT_MAD_K_TILE], pl.BF16, pl.MemRef("w2_a_l0", slots=4)[2], pl.Mem.Left] = pl.tile.extract(
                resident, 0, 128, [COMPACT_M_TILE, COMPACT_MAD_K_TILE], target_memory=pl.Mem.Left,
            )
            a_3: pl.Tile[[COMPACT_M_TILE, COMPACT_MAD_K_TILE], pl.BF16, pl.MemRef("w2_a_l0", slots=4)[3], pl.Mem.Left] = pl.tile.extract(
                resident, 0, 192, [COMPACT_M_TILE, COMPACT_MAD_K_TILE], target_memory=pl.Mem.Left,
            )
            a_0_live = pl.set_validshape(a_0, COMPACT_W2_ROWS, COMPACT_MAD_K_TILE)
            a_1_live = pl.set_validshape(a_1, COMPACT_W2_ROWS, COMPACT_MAD_K_TILE)
            a_2_live = pl.set_validshape(a_2, COMPACT_W2_ROWS, COMPACT_MAD_K_TILE)
            a_3_live = pl.set_validshape(a_3, COMPACT_W2_ROWS, COMPACT_MAD_K_TILE)
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 7)
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 7)

            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
            pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 0)
            pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 1)

            n_panels = (total_panels - 1 - lane) // panel_stride + 1
            for tick in pl.range(n_panels + COMPACT_W2_PREFETCH):
                if tick < n_panels:
                    write_slot = tick % COMPACT_W2_STAGES
                    if tick >= COMPACT_W2_STAGES:
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, write_slot)
                    col_w = (lane + tick * panel_stride) * COMPACT_W2_N_TILE
                    b_in: pl.Tile[[COMPACT_W2_N_TILE, COMPACT_W2_K_TILE], pl.BF16, pl.MemRef("w2_b_l1", slots=COMPACT_W2_STAGES)[write_slot], pl.Mem.Mat] = pl.load(
                        weights, [col_w, 0], [COMPACT_W2_N_TILE, COMPACT_W2_K_TILE],
                        target_memory=pl.Mem.Mat, cache=weight_cache,
                    )
                    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, write_slot)

                if tick >= COMPACT_W2_PREFETCH:
                    p = tick - COMPACT_W2_PREFETCH
                    read_slot = p % COMPACT_W2_STAGES
                    acc_slot = p % 2
                    col_r = (lane + p * panel_stride) * COMPACT_W2_N_TILE
                    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, read_slot)
                    b_read: pl.Tile[[COMPACT_W2_N_TILE, COMPACT_W2_K_TILE], pl.BF16, pl.MemRef("w2_b_l1", slots=COMPACT_W2_STAGES)[read_slot], pl.Mem.Mat] = pl.tile.create(
                        [COMPACT_W2_N_TILE, COMPACT_W2_K_TILE], pl.BF16, target_memory=pl.Mem.Mat,
                    )
                    bt = pl.tile.transpose_view(b_read)

                    # Overlapped double-buffered L0B extracts, 2-bank L0C, and Cube MAD across K=0,64,128,192.
                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
                    b_0: pl.Tile[[COMPACT_MAD_K_TILE, COMPACT_W2_N_TILE], pl.BF16, pl.MemRef("w2_b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(
                        bt, 0, 0, [COMPACT_MAD_K_TILE, COMPACT_W2_N_TILE], target_memory=pl.Mem.Right,
                    )
                    b_0_live = pl.set_validshape(b_0, COMPACT_MAD_K_TILE, COMPACT_W2_N_TILE)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0)

                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
                    b_1: pl.Tile[[COMPACT_MAD_K_TILE, COMPACT_W2_N_TILE], pl.BF16, pl.MemRef("w2_b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(
                        bt, 64, 0, [COMPACT_MAD_K_TILE, COMPACT_W2_N_TILE], target_memory=pl.Mem.Right,
                    )
                    b_1_live = pl.set_validshape(b_1, COMPACT_MAD_K_TILE, COMPACT_W2_N_TILE)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1)

                    pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, acc_slot)
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0)
                    acc: pl.Tile[[COMPACT_M_TILE, COMPACT_W2_N_TILE], pl.FP32, pl.MemRef("w2_acc", slots=2)[acc_slot], pl.Mem.Acc] = pl.tile.matmul(
                        a_0_live, b_0_live, acc_phase=pl.AccPhase.Partial,
                    )
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)

                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
                    b_2: pl.Tile[[COMPACT_MAD_K_TILE, COMPACT_W2_N_TILE], pl.BF16, pl.MemRef("w2_b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(
                        bt, 128, 0, [COMPACT_MAD_K_TILE, COMPACT_W2_N_TILE], target_memory=pl.Mem.Right,
                    )
                    b_2_live = pl.set_validshape(b_2, COMPACT_MAD_K_TILE, COMPACT_W2_N_TILE)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0)

                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1)
                    acc = pl.tile.matmul_acc(acc, a_1_live, b_1_live, acc_phase=pl.AccPhase.Partial)
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)

                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
                    b_3: pl.Tile[[COMPACT_MAD_K_TILE, COMPACT_W2_N_TILE], pl.BF16, pl.MemRef("w2_b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(
                        bt, 192, 0, [COMPACT_MAD_K_TILE, COMPACT_W2_N_TILE], target_memory=pl.Mem.Right,
                    )
                    b_3_live = pl.set_validshape(b_3, COMPACT_MAD_K_TILE, COMPACT_W2_N_TILE)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1)

                    if p + COMPACT_W2_STAGES < n_panels:
                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, read_slot)

                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0)
                    acc = pl.tile.matmul_acc(acc, a_2_live, b_2_live, acc_phase=pl.AccPhase.Partial)
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)

                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1)
                    acc = pl.tile.matmul_acc(acc, a_3_live, b_3_live, acc_phase=pl.AccPhase.Final)
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)

                    output = pl.tile.store(
                        acc, [row, col_r], output,
                        atomic=pl.AtomicType.Add, st_phase=pl.STPhase.Final, cache=out_cache,
                    )
                    pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, acc_slot)

            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
            pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 0)
            pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 1)
            pl.system.barrier(pipe=pl.PipeType.ALL)
    return logits


@pl.jit.inline(auto_scope=False)
def markov_confidence_all(
    hidden: pl.Tensor[[DECODE_BATCH * DSPARK_QUERY_WIDTH, D], pl.BF16],
    emb0: pl.Tensor[[DECODE_BATCH, MARKOV_RANK], pl.BF16],
    emb1: pl.Tensor[[DECODE_BATCH, MARKOV_RANK], pl.BF16],
    emb2: pl.Tensor[[DECODE_BATCH, MARKOV_RANK], pl.BF16],
    emb3: pl.Tensor[[DECODE_BATCH, MARKOV_RANK], pl.BF16],
    emb4: pl.Tensor[[DECODE_BATCH, MARKOV_RANK], pl.BF16],
    weights: pl.Tensor[[1, COMPACT_FEATURES], pl.BF16],
    slots: pl.Tensor[[1, DECODE_BATCH], pl.INT32],
    stopped: pl.Tensor[[1, DECODE_BATCH], pl.INT8],
    out: pl.Tensor[[DECODE_BATCH, DSPARK_QUERY_WIDTH], pl.FP32],
    confidence_pool: pl.Tensor[[COMPACT_POOL_SLOTS, DSPARK_QUERY_WIDTH], pl.FP32],
    inv_temperature: pl.Scalar[pl.FP32],
):
    """Compute all proposal confidences alongside the final W2 projection."""
    workers = pl.min(DECODE_BATCH, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="markov_confidence_vector"):
        weight = pl.load(weights, [0, 0], [1, COMPACT_FEATURES], target_memory=pl.Mem.Vec)
        for row in pl.range(pl.tile.get_block_idx(), DECODE_BATCH, pl.tile.get_block_num()):
            stage = pl.tile.create([DSPARK_QUERY_WIDTH, COMPACT_FEATURES], dtype=pl.BF16, target_memory=pl.Mem.Vec)
            stage = pl.tile.gather_row(stage, hidden, [0, 0], [row * DSPARK_QUERY_WIDTH + 0, 0], [1, D])
            stage = pl.tile.gather_row(stage, emb0, [0, D], [row, 0], [1, MARKOV_RANK])
            stage = pl.tile.gather_row(stage, hidden, [1, 0], [row * DSPARK_QUERY_WIDTH + 1, 0], [1, D])
            stage = pl.tile.gather_row(stage, emb1, [1, D], [row, 0], [1, MARKOV_RANK])
            stage = pl.tile.gather_row(stage, hidden, [2, 0], [row * DSPARK_QUERY_WIDTH + 2, 0], [1, D])
            stage = pl.tile.gather_row(stage, emb2, [2, D], [row, 0], [1, MARKOV_RANK])
            if DSPARK_QUERY_WIDTH == 5:
                stage = pl.tile.gather_row(stage, hidden, [3, 0], [row * DSPARK_QUERY_WIDTH + 3, 0], [1, D])
                stage = pl.tile.gather_row(stage, emb3, [3, D], [row, 0], [1, MARKOV_RANK])
                stage = pl.tile.gather_row(stage, hidden, [4, 0], [row * DSPARK_QUERY_WIDTH + 4, 0], [1, D])
                stage = pl.tile.gather_row(stage, emb4, [4, D], [row, 0], [1, MARKOV_RANK])
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)

            scores = pl.tile.create([1, COMPACT_LANES_TILE], dtype=pl.FP32, target_memory=pl.Mem.Vec)
            weight_flat = pl.reshape(weight, [COMPACT_FEATURES])
            stage_flat = pl.reshape(stage, [DSPARK_QUERY_WIDTH * COMPACT_FEATURES])
            scores_flat = pl.reshape(scores, [COMPACT_LANES_TILE])

            with pl.reg_scope():
                full = pl.reg.full_mask(lanes=COMPACT_LANES_TILE)
                zeros = pl.reg.broadcast(0.0, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
                ones = pl.reg.broadcast(1.0, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
                low = pl.reg.broadcast(-60.0, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
                high = pl.reg.broadcast(60.0, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
                inverse = pl.reg.broadcast(inv_temperature, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
                if DSPARK_QUERY_WIDTH == 3:
                    for part, (a0, a1, a2) in pl.hardware_loop(COMPACT_FEATURES // COMPACT_LANES_TILE, init_values=(zeros, zeros, zeros)):
                        col = part * COMPACT_LANES_TILE
                        w = pl.reg.convert(pl.reg.load(weight_flat, col, lanes=COMPACT_LANES_TILE), dtype=pl.FP32)
                        x0 = pl.reg.convert(pl.reg.load(stage_flat, col, lanes=COMPACT_LANES_TILE), dtype=pl.FP32)
                        x1 = pl.reg.convert(pl.reg.load(stage_flat, COMPACT_FEATURES + col, lanes=COMPACT_LANES_TILE), dtype=pl.FP32)
                        x2 = pl.reg.convert(pl.reg.load(stage_flat, COMPACT_FEATURES * 2 + col, lanes=COMPACT_LANES_TILE), dtype=pl.FP32)
                        up0 = pl.reg.mula(a0, w, x0, full)
                        up1 = pl.reg.mula(a1, w, x1, full)
                        up2 = pl.reg.mula(a2, w, x2, full)
                        sum0, sum1, sum2 = pl.yield_(up0, up1, up2)
                    reduced0 = pl.reg.reduce_sum(sum0, full, reassoc=True)
                    reduced1 = pl.reg.reduce_sum(sum1, full, reassoc=True)
                    reduced2 = pl.reg.reduce_sum(sum2, full, reassoc=True)
                    proposal_lanes = pl.reg.active_mask(DSPARK_QUERY_WIDTH, lanes=COMPACT_LANES_TILE)
                    lane_idx = pl.reg.index_gen(0, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
                    is_lane0 = pl.reg.compares(lane_idx, pl.cast(0, pl.INT32), full, predicate="eq")
                    is_lane1 = pl.reg.compares(lane_idx, pl.cast(1, pl.INT32), full, predicate="eq")
                    total = pl.reg.group_broadcast(reduced2, lanes=COMPACT_LANES_TILE)
                    total = pl.reg.select(is_lane1, pl.reg.group_broadcast(reduced1, lanes=COMPACT_LANES_TILE), total)
                    total = pl.reg.select(is_lane0, pl.reg.group_broadcast(reduced0, lanes=COMPACT_LANES_TILE), total)
                else:
                    for part, (a0, a1, a2, a3, a4) in pl.hardware_loop(COMPACT_FEATURES // COMPACT_LANES_TILE, init_values=(zeros, zeros, zeros, zeros, zeros)):
                        col = part * COMPACT_LANES_TILE
                        w = pl.reg.convert(pl.reg.load(weight_flat, col, lanes=COMPACT_LANES_TILE), dtype=pl.FP32)
                        x0 = pl.reg.convert(pl.reg.load(stage_flat, col, lanes=COMPACT_LANES_TILE), dtype=pl.FP32)
                        x1 = pl.reg.convert(pl.reg.load(stage_flat, COMPACT_FEATURES + col, lanes=COMPACT_LANES_TILE), dtype=pl.FP32)
                        x2 = pl.reg.convert(pl.reg.load(stage_flat, COMPACT_FEATURES * 2 + col, lanes=COMPACT_LANES_TILE), dtype=pl.FP32)
                        x3 = pl.reg.convert(pl.reg.load(stage_flat, COMPACT_FEATURES * 3 + col, lanes=COMPACT_LANES_TILE), dtype=pl.FP32)
                        x4 = pl.reg.convert(pl.reg.load(stage_flat, COMPACT_FEATURES * 4 + col, lanes=COMPACT_LANES_TILE), dtype=pl.FP32)
                        up0 = pl.reg.mula(a0, w, x0, full)
                        up1 = pl.reg.mula(a1, w, x1, full)
                        up2 = pl.reg.mula(a2, w, x2, full)
                        up3 = pl.reg.mula(a3, w, x3, full)
                        up4 = pl.reg.mula(a4, w, x4, full)
                        sum0, sum1, sum2, sum3, sum4 = pl.yield_(up0, up1, up2, up3, up4)
                    reduced0 = pl.reg.reduce_sum(sum0, full, reassoc=True)
                    reduced1 = pl.reg.reduce_sum(sum1, full, reassoc=True)
                    reduced2 = pl.reg.reduce_sum(sum2, full, reassoc=True)
                    reduced3 = pl.reg.reduce_sum(sum3, full, reassoc=True)
                    reduced4 = pl.reg.reduce_sum(sum4, full, reassoc=True)
                    proposal_lanes = pl.reg.active_mask(DSPARK_QUERY_WIDTH, lanes=COMPACT_LANES_TILE)
                    lane_idx = pl.reg.index_gen(0, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
                    is_lane0 = pl.reg.compares(lane_idx, pl.cast(0, pl.INT32), full, predicate="eq")
                    is_lane1 = pl.reg.compares(lane_idx, pl.cast(1, pl.INT32), full, predicate="eq")
                    is_lane2 = pl.reg.compares(lane_idx, pl.cast(2, pl.INT32), full, predicate="eq")
                    is_lane3 = pl.reg.compares(lane_idx, pl.cast(3, pl.INT32), full, predicate="eq")
                    total = pl.reg.group_broadcast(reduced4, lanes=COMPACT_LANES_TILE)
                    total = pl.reg.select(is_lane3, pl.reg.group_broadcast(reduced3, lanes=COMPACT_LANES_TILE), total)
                    total = pl.reg.select(is_lane2, pl.reg.group_broadcast(reduced2, lanes=COMPACT_LANES_TILE), total)
                    total = pl.reg.select(is_lane1, pl.reg.group_broadcast(reduced1, lanes=COMPACT_LANES_TILE), total)
                    total = pl.reg.select(is_lane0, pl.reg.group_broadcast(reduced0, lanes=COMPACT_LANES_TILE), total)
                scaled = pl.reg.mul(total, inverse, proposal_lanes)
                clamped = pl.reg.minimum(pl.reg.maximum(scaled, low, proposal_lanes), high, proposal_lanes)
                exponential = pl.reg.exp(pl.reg.neg(clamped, proposal_lanes), proposal_lanes)
                denom = pl.reg.add(exponential, ones, proposal_lanes)
                reciprocal = pl.reg.div(ones, denom, proposal_lanes)
                residual = pl.reg.mula(ones, pl.reg.neg(denom, proposal_lanes), reciprocal, proposal_lanes)
                confidence = pl.reg.mula(reciprocal, reciprocal, residual, proposal_lanes)
                _stored = pl.reg.store(scores_flat, 0, confidence, proposal_lanes)

            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
            slot = pl.read(slots, [0, row])
            stop = pl.read(stopped, [0, row])
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
            live = pl.set_validshape(scores, 1, DSPARK_QUERY_WIDTH)
            if slot > 0 and slot < COMPACT_POOL_SLOTS:
                confidence_pool = pl.tile.store(live, [slot, 0], confidence_pool, cache=pl.CachePolicy.NOT_ALLOC_CLEAN)
            if stop != 0:
                pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 1)
                pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 1)
                cleared = pl.tile.full([1, COMPACT_ITEMS_TILE], pl.FP32, 0.0)
                live_zero = pl.set_validshape(cleared, 1, DSPARK_QUERY_WIDTH)
                pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 1)
                pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 1)
                out = pl.tile.store(live_zero, [row, 0], out, cache=pl.CachePolicy.NOT_ALLOC_CLEAN)
            else:
                out = pl.tile.store(live, [row, 0], out, cache=pl.CachePolicy.NOT_ALLOC_CLEAN)
            pl.system.barrier(pipe=pl.PipeType.ALL)
    return out, confidence_pool


@pl.jit.inline(auto_scope=False)
def _single_candidate(
    probs: pl.Tile[[COMPACT_TOPK], pl.FP32, pl.Mem.Vec],
    logs: pl.Tile[[COMPACT_TOPK], pl.FP32, pl.Mem.Vec],
    max_p: pl.Scalar[pl.FP32],
):
    """Keep the first maximum in candidate order and its renormalized log probability."""
    winner = pl.tile.create([COMPACT_LANES_TILE], pl.INT32, pl.Mem.Vec)
    with pl.reg_scope():
        full = pl.reg.full_mask(lanes=COMPACT_LANES_TILE)
        missing = pl.reg.broadcast(COMPACT_TOPK, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
        peak = pl.reg.broadcast(max_p, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
        best = missing
        for group in pl.hardware_loop(COMPACT_TOPK // COMPACT_LANES_TILE):
            off = group * COMPACT_LANES_TILE
            pos = pl.reg.index_gen(pl.cast(off, pl.INT32), lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
            prob = pl.reg.load(probs, off, lanes=COMPACT_LANES_TILE)
            match = pl.reg.compare(prob, peak, full, predicate="eq")
            best = pl.reg.minimum(best, pl.reg.select(match, pos, missing), full)
        first = pl.reg.reduce_min(best, full)
        winner = pl.reg.store(winner, 0, first)
        selected = pl.reg.group_broadcast(first, lanes=COMPACT_LANES_TILE)
        log_mass = pl.reg.log(peak, full)
        minus_inf = pl.reg.broadcast(COMPACT_NEG_INF, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
        for group in pl.hardware_loop(COMPACT_TOPK // COMPACT_LANES_TILE):
            off = group * COMPACT_LANES_TILE
            pos = pl.reg.index_gen(pl.cast(off, pl.INT32), lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
            keep = pl.reg.compare(pos, selected, full, predicate="eq")
            lp = pl.reg.load(logs, off, lanes=COMPACT_LANES_TILE)
            adjusted = pl.reg.select(keep, pl.reg.sub(lp, log_mass, full), minus_inf)
            _logs = pl.reg.store(logs, off, adjusted)
    return logs, pl.tile.read(winner, [0])


@pl.jit.inline(auto_scope=False)
def _markov_distribution(
    values: pl.Tile[[COMPACT_TOPK], pl.FP32, pl.Mem.Vec],
    temperature: pl.Scalar[pl.FP32],
    top_p: pl.Scalar[pl.FP32],
):
    """Normalize the compact row and return a unique choice or a quantized CDF."""
    inv_temp = pl.const(1.0, pl.FP32) / temperature
    probs = pl.tile.create([COMPACT_TOPK], pl.FP32, pl.Mem.Vec)
    logs = pl.tile.create([COMPACT_TOPK], pl.FP32, pl.Mem.Vec)
    scratch = pl.tile.create([8 * COMPACT_LANES_TILE], pl.FP32, pl.Mem.Vec)
    cdf = pl.tile.create([COMPACT_TOPK], pl.UINT32, pl.Mem.Vec)

    # Reduce over 16 vectors before the lane reduction in each softmax pass.
    with pl.reg_scope():
        full = pl.reg.full_mask(lanes=COMPACT_LANES_TILE)
        zero = pl.reg.broadcast(0.0, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
        inverse = pl.reg.broadcast(inv_temp, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
        maxima = pl.reg.broadcast(COMPACT_NEG_INF, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
        for group in pl.hardware_loop(COMPACT_TOPK // COMPACT_LANES_TILE):
            x = pl.reg.load(values, group * COMPACT_LANES_TILE, lanes=COMPACT_LANES_TILE)
            maxima = pl.reg.maximum(maxima, x, full)
        peak = pl.reg.group_broadcast(pl.reg.reduce_max(maxima, full), lanes=COMPACT_LANES_TILE)
        sums = zero
        for group in pl.hardware_loop(COMPACT_TOPK // COMPACT_LANES_TILE):
            x = pl.reg.load(values, group * COMPACT_LANES_TILE, lanes=COMPACT_LANES_TILE)
            diff = pl.reg.sub(x, peak, full)
            weight = pl.reg.exp(pl.reg.mul(diff, inverse, full), full)
            sums = pl.reg.add(sums, weight, full)
        total = pl.reg.reduce_sum(sums, full, reassoc=True)
        norm = pl.reg.neg(pl.reg.log(pl.reg.group_broadcast(total, lanes=COMPACT_LANES_TILE), full), full)
        max_probs = zero
        for group in pl.hardware_loop(COMPACT_TOPK // COMPACT_LANES_TILE):
            off = group * COMPACT_LANES_TILE
            x = pl.reg.load(values, off, lanes=COMPACT_LANES_TILE)
            diff = pl.reg.sub(x, peak, full)
            normalized = pl.reg.mula(norm, diff, inverse, full)
            logs_write = pl.reg.store(logs, off, normalized)
            prob = pl.reg.exp(normalized, full)
            eligible = pl.reg.compares(prob, COMPACT_MIN_PROB, full, predicate="ge")
            clean = pl.reg.select(eligible, prob, zero)
            max_probs = pl.reg.maximum(max_probs, clean, full)
            probs_write = pl.reg.store(probs, off, clean)
        max_prob = pl.reg.reduce_max(max_probs, full)
        scratch = pl.reg.store(scratch, 7 * COMPACT_LANES_TILE, max_prob)

    max_p = pl.tile.read(scratch, [7 * COMPACT_LANES_TILE])
    choice = pl.const(-1, pl.INT32)
    if top_p >= COMPACT_MIN_PROB and top_p < 1.0 and max_p >= top_p:
        logs, choice = _single_candidate(probs, logs, max_p)
    else:
        logs, cdf = _markov_cdf(probs, logs, scratch, cdf, max_p, top_p)
    return logs, cdf, choice


@pl.jit.inline(auto_scope=False)
def _runner_up(
    probs: pl.Tile[[COMPACT_TOPK], pl.FP32, pl.Mem.Vec],
    max_p: pl.Scalar[pl.FP32],
):
    """Find the second probability in descending order, including ties."""
    result = pl.tile.create([COMPACT_LANES_TILE], pl.FP32, pl.Mem.Vec)
    with pl.reg_scope():
        full = pl.reg.full_mask(lanes=COMPACT_LANES_TILE)
        peak = pl.reg.broadcast(max_p, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
        zero = pl.reg.broadcast(0.0, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
        next_best = zero
        peak_sums = zero
        for group in pl.hardware_loop(COMPACT_TOPK // COMPACT_LANES_TILE):
            prob = pl.reg.load(probs, group * COMPACT_LANES_TILE, lanes=COMPACT_LANES_TILE)
            match = pl.reg.compare(prob, peak, full, predicate="eq")
            peak_sums = pl.reg.add(peak_sums, pl.reg.select(match, prob, zero), full)
            next_best = pl.reg.maximum(next_best, pl.reg.select(match, zero, prob), full)
        mass = pl.reg.group_broadcast(pl.reg.reduce_sum(peak_sums, full, reassoc=True), lanes=COMPACT_LANES_TILE)
        second = pl.reg.group_broadcast(pl.reg.reduce_max(next_best, full), lanes=COMPACT_LANES_TILE)
        tied = pl.reg.compare(mass, peak, full, predicate="gt")
        result = pl.reg.store(result, 0, pl.reg.select(tied, peak, second))
    bits = pl.reinterpret_view(result, pl.INT32)
    return pl.tile.read(result, [0]), pl.tile.read(bits, [0])


@pl.jit.inline(auto_scope=False)
def _markov_cdf(
    probs: pl.Tile[[COMPACT_TOPK], pl.FP32, pl.Mem.Vec],
    logs: pl.Tile[[COMPACT_TOPK], pl.FP32, pl.Mem.Vec],
    scratch: pl.Tile[[8 * COMPACT_LANES_TILE], pl.FP32, pl.Mem.Vec],
    cdf: pl.Tile[[COMPACT_TOPK], pl.UINT32, pl.Mem.Vec],
    max_p: pl.Scalar[pl.FP32],
    top_p: pl.Scalar[pl.FP32],
):
    """Filter ties in candidate order and build the quantized CDF."""
    if top_p < 1.0:
        target = top_p
        if top_p <= 0.0:
            target = pl.const(0.0, pl.FP32)
        bits = pl.reinterpret_view(scratch, pl.INT32)
        max_bits = pl.tile.read(bits, [7 * COMPACT_LANES_TILE])
        low = max_bits
        above = pl.const(0.0, pl.FP32)
        # Two candidates can cover the target only if twice the peak reaches it.
        search = max_p < target
        if search and max_p + max_p >= target:
            second, second_bits = _runner_up(probs, max_p)
            search = max_p + second < target
            if max_p + second >= target:
                low = second_bits
                if second < max_p:
                    above = max_p
        if search:
            # Search the positive IEEE-754 bit interval with seven pivots per pass.
            low = pl.const(MIN_PROB_BITS, pl.INT32)
            high = pl.cast(pl.min(max_bits + 1, MAX_PROB_BITS), pl.INT32)
            if high <= low:
                high = pl.cast(low + 1, pl.INT32)
            for search_round in pl.range(10):
                width = high - low
                if width > 1:
                    if width <= 8:
                        q1 = pl.cast(pl.min(low + 1, high), pl.INT32)
                        q2 = pl.cast(pl.min(low + 2, high), pl.INT32)
                        q3 = pl.cast(pl.min(low + 3, high), pl.INT32)
                        q4 = pl.cast(pl.min(low + 4, high), pl.INT32)
                        q5 = pl.cast(pl.min(low + 5, high), pl.INT32)
                        q6 = pl.cast(pl.min(low + 6, high), pl.INT32)
                        q7 = pl.cast(pl.min(low + 7, high), pl.INT32)
                    else:
                        q1 = pl.cast(low + ((width * 1) >> 3), pl.INT32)
                        q2 = pl.cast(low + ((width * 2) >> 3), pl.INT32)
                        q3 = pl.cast(low + ((width * 3) >> 3), pl.INT32)
                        q4 = pl.cast(low + ((width * 4) >> 3), pl.INT32)
                        q5 = pl.cast(low + ((width * 5) >> 3), pl.INT32)
                        q6 = pl.cast(low + ((width * 6) >> 3), pl.INT32)
                        q7 = pl.cast(low + ((width * 7) >> 3), pl.INT32)
                    with pl.reg_scope():
                        active = pl.reg.full_mask(lanes=COMPACT_LANES_TILE)
                        blank = pl.reg.broadcast(0.0, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
                        b1 = pl.reg.broadcast(q1, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
                        pivot1 = pl.reg.interpret_cast(b1, dtype=pl.FP32)
                        s1 = blank
                        b2 = pl.reg.broadcast(q2, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
                        pivot2 = pl.reg.interpret_cast(b2, dtype=pl.FP32)
                        s2 = blank
                        b3 = pl.reg.broadcast(q3, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
                        pivot3 = pl.reg.interpret_cast(b3, dtype=pl.FP32)
                        s3 = blank
                        b4 = pl.reg.broadcast(q4, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
                        pivot4 = pl.reg.interpret_cast(b4, dtype=pl.FP32)
                        s4 = blank
                        b5 = pl.reg.broadcast(q5, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
                        pivot5 = pl.reg.interpret_cast(b5, dtype=pl.FP32)
                        s5 = blank
                        b6 = pl.reg.broadcast(q6, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
                        pivot6 = pl.reg.interpret_cast(b6, dtype=pl.FP32)
                        s6 = blank
                        b7 = pl.reg.broadcast(q7, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
                        pivot7 = pl.reg.interpret_cast(b7, dtype=pl.FP32)
                        s7 = blank
                        for group in pl.hardware_loop(COMPACT_TOPK // COMPACT_LANES_TILE):
                            p = pl.reg.load(probs, group * COMPACT_LANES_TILE, lanes=COMPACT_LANES_TILE)
                            hit1 = pl.reg.compare(p, pivot1, active, predicate="ge")
                            s1 = pl.reg.add(s1, pl.reg.select(hit1, p, blank), active)
                            hit2 = pl.reg.compare(p, pivot2, active, predicate="ge")
                            s2 = pl.reg.add(s2, pl.reg.select(hit2, p, blank), active)
                            hit3 = pl.reg.compare(p, pivot3, active, predicate="ge")
                            s3 = pl.reg.add(s3, pl.reg.select(hit3, p, blank), active)
                            hit4 = pl.reg.compare(p, pivot4, active, predicate="ge")
                            s4 = pl.reg.add(s4, pl.reg.select(hit4, p, blank), active)
                            hit5 = pl.reg.compare(p, pivot5, active, predicate="ge")
                            s5 = pl.reg.add(s5, pl.reg.select(hit5, p, blank), active)
                            hit6 = pl.reg.compare(p, pivot6, active, predicate="ge")
                            s6 = pl.reg.add(s6, pl.reg.select(hit6, p, blank), active)
                            hit7 = pl.reg.compare(p, pivot7, active, predicate="ge")
                            s7 = pl.reg.add(s7, pl.reg.select(hit7, p, blank), active)
                        sum1 = pl.reg.reduce_sum(s1, active, reassoc=True)
                        scratch = pl.reg.store(scratch, 0 * COMPACT_LANES_TILE, sum1)
                        sum2 = pl.reg.reduce_sum(s2, active, reassoc=True)
                        scratch = pl.reg.store(scratch, 1 * COMPACT_LANES_TILE, sum2)
                        sum3 = pl.reg.reduce_sum(s3, active, reassoc=True)
                        scratch = pl.reg.store(scratch, 2 * COMPACT_LANES_TILE, sum3)
                        sum4 = pl.reg.reduce_sum(s4, active, reassoc=True)
                        scratch = pl.reg.store(scratch, 3 * COMPACT_LANES_TILE, sum4)
                        sum5 = pl.reg.reduce_sum(s5, active, reassoc=True)
                        scratch = pl.reg.store(scratch, 4 * COMPACT_LANES_TILE, sum5)
                        sum6 = pl.reg.reduce_sum(s6, active, reassoc=True)
                        scratch = pl.reg.store(scratch, 5 * COMPACT_LANES_TILE, sum6)
                        sum7 = pl.reg.reduce_sum(s7, active, reassoc=True)
                        scratch = pl.reg.store(scratch, 6 * COMPACT_LANES_TILE, sum7)
                    m1 = pl.tile.read(scratch, [0 * COMPACT_LANES_TILE])
                    m2 = pl.tile.read(scratch, [1 * COMPACT_LANES_TILE])
                    m3 = pl.tile.read(scratch, [2 * COMPACT_LANES_TILE])
                    m4 = pl.tile.read(scratch, [3 * COMPACT_LANES_TILE])
                    m5 = pl.tile.read(scratch, [4 * COMPACT_LANES_TILE])
                    m6 = pl.tile.read(scratch, [5 * COMPACT_LANES_TILE])
                    m7 = pl.tile.read(scratch, [6 * COMPACT_LANES_TILE])
                    if m7 >= target:
                        low = q7
                    elif m6 >= target:
                        low = q6
                        high = q7
                        above = m7
                    elif m5 >= target:
                        low = q5
                        high = q6
                        above = m6
                    elif m4 >= target:
                        low = q4
                        high = q5
                        above = m5
                    elif m3 >= target:
                        low = q3
                        high = q4
                        above = m4
                    elif m2 >= target:
                        low = q2
                        high = q3
                        above = m3
                    elif m1 >= target:
                        low = q1
                        high = q2
                        above = m2
                    else:
                        high = q1
                        above = m1

        # Retain all probabilities above the pivot and exactly the required equal entries.
        keep = pl.tile.create([COMPACT_TOPK], pl.INT32, pl.Mem.Vec)
        with pl.reg_scope():
            filter_active = pl.reg.full_mask(lanes=COMPACT_LANES_TILE)
            floor_bits = pl.reg.broadcast(low, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
            boundary = pl.reg.interpret_cast(floor_bits, dtype=pl.FP32)
            target_v = pl.reg.broadcast(target, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
            above_v = pl.reg.broadcast(above, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
            need = pl.reg.div(pl.reg.sub(target_v, above_v, filter_active), boundary, filter_active)
            need = pl.reg.minimums(pl.reg.maximums(need, 0.0, filter_active), 1024.0, filter_active)
            quota = pl.reg.convert(need, dtype=pl.INT32, rounding="C", saturate=True)
            zeros = pl.reg.broadcast(0, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
            ones = pl.reg.broadcast(1, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
            empty = pl.reg.broadcast(0.0, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
            carry = zeros
            kept_sums = empty
            for filter_group in pl.hardware_loop(COMPACT_TOPK // COMPACT_LANES_TILE):
                filter_off = filter_group * COMPACT_LANES_TILE
                filter_p = pl.reg.load(probs, filter_off, lanes=COMPACT_LANES_TILE)
                equal = pl.reg.compare(filter_p, boundary, filter_active, predicate="eq")
                strict = pl.reg.compare(filter_p, boundary, filter_active, predicate="gt")
                prior = pl.reg.mask_prefix_sum(equal)
                inclusive = pl.reg.add(prior, pl.reg.select(equal, ones, zeros), filter_active)
                rank = pl.reg.add(inclusive, carry, filter_active)
                tie = pl.reg.compare(rank, quota, equal, predicate="le")
                selected = pl.reg.mask_or(strict, tie)
                kept_sums = pl.reg.add(kept_sums, pl.reg.select(selected, filter_p, empty), filter_active)
                mask_write = pl.reg.store(keep, filter_off, pl.reg.select(selected, ones, zeros))
                carry = pl.reg.duplicate_highest(rank)
            kept_mass = pl.reg.reduce_sum(kept_sums, filter_active, reassoc=True)
            log_mass = pl.reg.log(pl.reg.group_broadcast(kept_mass, lanes=COMPACT_LANES_TILE), filter_active)
            minus_inf = pl.reg.broadcast(COMPACT_NEG_INF, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
            for filter_group in pl.hardware_loop(COMPACT_TOPK // COMPACT_LANES_TILE):
                filter_off = filter_group * COMPACT_LANES_TILE
                lp = pl.reg.load(logs, filter_off, lanes=COMPACT_LANES_TILE)
                code = pl.reg.load(keep, filter_off, lanes=COMPACT_LANES_TILE)
                filter_valid = pl.reg.compare(code, ones, filter_active, predicate="eq")
                adjusted = pl.reg.select(filter_valid, pl.reg.sub(lp, log_mass, filter_active), minus_inf)
                adjusted_write = pl.reg.store(logs, filter_off, adjusted)
                prob_write = pl.reg.store(probs, filter_off, pl.reg.exp(adjusted, filter_active))

    # Inclusive CDF of individual probabilities truncated after scaling by 2**31.
    with pl.reg_scope():
        mask = pl.reg.full_mask(lanes=COMPACT_LANES_TILE)
        lane = pl.reg.index_gen(0, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
        int_zero = pl.reg.broadcast(0, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
        prefix_carry = int_zero
        for cdf_group in pl.hardware_loop(COMPACT_TOPK // COMPACT_LANES_TILE):
            cdf_off = cdf_group * COMPACT_LANES_TILE
            cdf_p = pl.reg.load(probs, cdf_off, lanes=COMPACT_LANES_TILE)
            scaled = pl.reg.muls(cdf_p, COMPACT_SCALE, mask)
            prefix = pl.reg.convert(scaled, dtype=pl.INT32, rounding="Z", saturate=True)
            for shift in pl.unroll(6):
                distance = pl.cast(1 << shift, pl.INT32)
                idx = pl.reg.adds(lane, -distance, mask)
                idx = pl.reg.maximum(idx, int_zero, mask)
                shifted = pl.reg.gather_lanes(prefix, idx)
                cdf_valid = pl.reg.compares(lane, distance, mask, predicate="ge")
                prefix = pl.reg.add(prefix, pl.reg.select(cdf_valid, shifted, int_zero), mask)
            cumulative = pl.reg.add(prefix, prefix_carry, mask)
            cdf_write = pl.reg.store(cdf, cdf_off, pl.reg.interpret_cast(cumulative, dtype=pl.UINT32))
            prefix_carry = pl.reg.duplicate_highest(cumulative)
    return logs, cdf


@pl.jit.inline(auto_scope=False)
def _markov_draw(
    seed: pl.Scalar[pl.UINT64],
    sequence: pl.Scalar[pl.UINT64],
    total: pl.Scalar[pl.UINT32],
):
    """Draw an unbiased CDF target from consecutive Philox4x32-10 blocks."""
    cutoff = pl.const(0xFFFFFFFF, pl.UINT32) // total * total
    draw = cutoff
    block = pl.const(0, pl.UINT64)
    while draw >= cutoff:
        c0 = pl.cast(block, pl.UINT32)
        c1 = pl.cast(block >> 32, pl.UINT32)
        c2 = pl.cast(sequence, pl.UINT32)
        c3 = pl.cast(sequence >> 32, pl.UINT32)
        key0 = pl.cast(seed, pl.UINT32)
        key1 = pl.cast(seed >> 32, pl.UINT32)
        for round_id in pl.range(10):
            a = pl.cast(c0, pl.UINT64) * pl.const(0xD2511F53, pl.UINT64)
            b = pl.cast(c2, pl.UINT64) * pl.const(0xCD9E8D57, pl.UINT64)
            c0 = pl.cast(b >> 32, pl.UINT32) ^ c1 ^ key0
            c1 = pl.cast(b, pl.UINT32)
            c2 = pl.cast(a >> 32, pl.UINT32) ^ c3 ^ key1
            c3 = pl.cast(a, pl.UINT32)
            key0 = key0 + pl.const(0x9E3779B9, pl.UINT32)
            key1 = key1 + pl.const(0xBB67AE85, pl.UINT32)
        draw = c0
        if draw >= cutoff:
            draw = c1
        if draw >= cutoff:
            draw = c2
        if draw >= cutoff:
            draw = c3
        block = block + pl.const(1, pl.UINT64)
    return draw % total


@pl.jit.aiv
def markov_topk_shard(
    logits: pl.Tensor,
    shard_vals: pl.Out[pl.Tensor],
    shard_ids: pl.Out[pl.Tensor],
    step: pl.Scalar[pl.INT64],
    shards: pl.constexpr,
):
    """Select candidates independently in each contiguous vocabulary partition."""
    worker = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    col = pl.cast(step, pl.INDEX)
    for item in pl.range(worker, DECODE_BATCH * shards, workers):
        row = item // shards
        start = (item % shards) * (VOCAB // shards)
        source = row * DSPARK_QUERY_WIDTH + col
        values, ids = topk_row(logits, source, start, VOCAB // shards)
        shard_vals = pl.tile.store(pl.reshape(values, [1, COMPACT_TOPK]), [item, 0], shard_vals)
        shard_ids = pl.tile.store(pl.reshape(ids, [1, COMPACT_TOPK]), [item, 0], shard_ids)
        pl.system.barrier(pipe=pl.PipeType.ALL)
    return shard_vals, shard_ids


@pl.jit.aiv
def markov_topk(
    logits: pl.Tensor,
    temperatures: pl.Tensor,
    top_ps: pl.Tensor,
    offsets: pl.Tensor,
    positions: pl.Tensor,
    seeds: pl.Tensor,
    slots: pl.Tensor,
    w1: pl.Tensor,
    confidence_dep: pl.Tensor,
    tokens: pl.InOut[pl.Tensor],
    token_pool: pl.InOut[pl.Tensor],
    index_pool: pl.InOut[pl.Tensor],
    prob_pool: pl.InOut[pl.Tensor],
    next_emb: pl.InOut[pl.Tensor],
    shard_vals: pl.InOut[pl.Tensor],
    shard_ids: pl.InOut[pl.Tensor],
    step: pl.Scalar[pl.INT64],
    shards: pl.constexpr,
):
    """Merge shard winners or scan the full vocabulary and sample in local memory."""
    # confidence_dep anchors the last proposal behind the confidence task.
    worker = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    col = pl.cast(step, pl.INDEX)
    for row in pl.range(worker, DECODE_BATCH, workers):
        if shards > 1:
            values, ids = merge_topk(shard_vals, shard_ids, row, shards)
        else:
            source = row * DSPARK_QUERY_WIDTH + col
            values, ids = topk_row(logits, source, pl.cast(0, pl.INDEX), VOCAB)

        # Publish the candidate pool for live request slots.
        slot = pl.tensor.read(slots, [row], cache=pl.CachePolicy.DCACHE_BYPASS)
        publish = slot > 0 and slot < COMPACT_POOL_SLOTS
        dest = pl.cast(slot, pl.INDEX) * DSPARK_QUERY_WIDTH + col
        if publish:
            id_row = pl.reshape(ids, [1, COMPACT_TOPK])
            index_pool = pl.tile.store(id_row, [dest, 0], index_pool, cache=pl.CachePolicy.NOT_ALLOC_CLEAN)
        temperature = pl.tensor.read(temperatures, [row])
        top_p = pl.tensor.read(top_ps, [row])
        logs, cdf, choice = _markov_distribution(values, temperature, top_p)
        if publish:
            log_row = pl.reshape(logs, [1, COMPACT_TOPK])
            prob_pool = pl.tile.store(log_row, [dest, 0], prob_pool, cache=pl.CachePolicy.NOT_ALLOC_CLEAN)

        # Locate the first CDF entry strictly greater than the draw.
        total = pl.const(0, pl.UINT32)
        if choice < 0:
            total = pl.tile.read(cdf, [COMPACT_TOPK - 1])
        if total > pl.const(0, pl.UINT32):
            base = pl.tensor.read(seeds, [row], cache=pl.CachePolicy.DCACHE_BYPASS)
            position = pl.tensor.read(positions, [row], cache=pl.CachePolicy.DCACHE_BYPASS)
            offset = pl.tensor.read(offsets, [row], cache=pl.CachePolicy.DCACHE_BYPASS)
            seed = pl.cast(base, pl.UINT64) + pl.const(SEED_OFFSET, pl.UINT64)
            pos = pl.cast(position, pl.INT64) + pl.cast(offset, pl.INT64)
            seq = pos + (step + pl.const(1, pl.INT64)) * pl.const(POSITION_STEP, pl.INT64)
            sequence = pl.cast(seq * pl.const(3, pl.INT64), pl.UINT64)
            draw = _markov_draw(seed, sequence, total)
            left = pl.cast(0, pl.INDEX)
            right = pl.cast(COMPACT_TOPK - 1, pl.INDEX)
            for level in pl.range(10):
                mid = (left + right) >> 1
                if pl.tile.read(cdf, [mid]) > draw:
                    right = mid
                else:
                    left = mid + 1
            choice = pl.cast(left, pl.INT32)
        if choice >= 0:
            token = pl.tile.read(ids, [pl.cast(choice, pl.INDEX)])
            pl.tensor.write(tokens, [row, col], token, cache=pl.CachePolicy.DCACHE_BYPASS)
        else:
            # A zero-mass row retains its existing proposal.
            token = pl.tensor.read(tokens, [row, col], cache=pl.CachePolicy.DCACHE_BYPASS)
        if publish:
            pl.tensor.write(token_pool, [dest], token, cache=pl.CachePolicy.DCACHE_BYPASS)

        # Gather the next W1 row only when another proposal step follows.
        if col + 1 < DSPARK_QUERY_WIDTH:
            if token >= 0 and token < VOCAB:
                idx = pl.cast(token, pl.INDEX)
                emb = pl.tile.load(w1, [idx, 0], [1, MARKOV_RANK], target_memory=pl.Mem.Vec)
                next_emb = pl.tile.store(emb, [row, 0], next_emb)
            else:
                empty = pl.tile.full([1, MARKOV_RANK], pl.BF16, 0)
                next_emb = pl.tile.store(empty, [row, 0], next_emb)
        pl.system.barrier(pipe=pl.PipeType.ALL)
    return tokens, token_pool, index_pool, prob_pool, next_emb, shard_vals, shard_ids


@pl.jit.inline(auto_scope=False)
def _markov_sample_step(
    logits: pl.Tensor[[DECODE_BATCH * DSPARK_QUERY_WIDTH, VOCAB], pl.FP32],
    temperatures: pl.Tensor[[DECODE_BATCH], pl.FP32],
    top_ps: pl.Tensor[[DECODE_BATCH], pl.FP32],
    offsets: pl.Tensor[[DECODE_BATCH], pl.INT32],
    positions: pl.Tensor[[DECODE_BATCH], pl.INT32],
    seeds: pl.Tensor[[DECODE_BATCH], pl.INT64],
    slots: pl.Tensor[[DECODE_BATCH], pl.INT32],
    w1: pl.Tensor[[VOCAB, MARKOV_RANK], pl.BF16],
    confidence: pl.Tensor[[DECODE_BATCH, DSPARK_QUERY_WIDTH], pl.FP32],
    draft_ids: pl.Tensor[[DECODE_BATCH, DSPARK_QUERY_WIDTH], pl.INT32],
    token_pool: pl.Tensor[[COMPACT_POOL_ROWS], pl.INT32],
    index_pool: pl.Tensor[[COMPACT_POOL_ROWS, COMPACT_TOPK], pl.INT32],
    prob_pool: pl.Tensor[[COMPACT_POOL_ROWS, COMPACT_TOPK], pl.FP32],
    next_emb: pl.Tensor[[DECODE_BATCH, MARKOV_RANK], pl.BF16],
    shard_vals: pl.Tensor[[SHARD_BUF_ROWS, COMPACT_TOPK], pl.FP32],
    shard_ids: pl.Tensor[[SHARD_BUF_ROWS, COMPACT_TOPK], pl.INT32],
    step: pl.constexpr,
):
    """Dispatch either 2-stage Split-N (B <= 16) or 1-stage fused sampling via markov_topk."""
    workers = pl.min(DECODE_BATCH, pl.system.available_aiv_count())
    if SPLIT_N_SHARDS > 1:
        shard_workers = pl.min(DECODE_BATCH * SPLIT_N_SHARDS, pl.system.available_aiv_count())
        with pl.spmd(shard_workers, name_hint="markov_topk_shard"):
            shard_vals, shard_ids = markov_topk_shard(
                logits, shard_vals, shard_ids, pl.cast(step, pl.INT64), SPLIT_N_SHARDS,
            )
    with pl.spmd(workers, name_hint="markov_topk_sample"):
        draft_ids, token_pool, index_pool, prob_pool, next_emb, shard_vals, shard_ids = markov_topk(
            logits, temperatures, top_ps, offsets, positions, seeds, slots, w1, confidence,
            draft_ids, token_pool, index_pool, prob_pool, next_emb, shard_vals, shard_ids,
            pl.cast(step, pl.INT64), SPLIT_N_SHARDS,
        )


@pl.jit.inline(auto_scope=False)
def markov_propose(
    logits: pl.InOut[pl.Tensor[[DECODE_BATCH * DSPARK_QUERY_WIDTH, VOCAB], pl.FP32]],
    hidden: pl.Tensor[[DECODE_BATCH * DSPARK_QUERY_WIDTH, D], pl.BF16],
    initial: pl.Tensor[[DECODE_BATCH], pl.INT32],
    positions: pl.Tensor[[DECODE_BATCH], pl.INT32],
    w1: pl.Tensor[[VOCAB, MARKOV_RANK], pl.BF16],
    w2: pl.Tensor[[VOCAB, MARKOV_RANK], pl.BF16],
    confidence_weight: pl.Tensor[[1, D + MARKOV_RANK], pl.BF16],
    temperatures: pl.Tensor[[DECODE_BATCH], pl.FP32],
    top_ps: pl.Tensor[[DECODE_BATCH], pl.FP32],
    seeds: pl.Tensor[[DECODE_BATCH], pl.INT64],
    offsets: pl.Tensor[[DECODE_BATCH], pl.INT32],
    slots: pl.Tensor[[DECODE_BATCH], pl.INT32],
    stopped: pl.Tensor[[DECODE_BATCH], pl.INT8],
    draft_ids: pl.InOut[pl.Tensor[[DECODE_BATCH, DSPARK_QUERY_WIDTH], pl.INT32]],
    confidence: pl.InOut[pl.Tensor[[DECODE_BATCH, DSPARK_QUERY_WIDTH], pl.FP32]],
    token_pool: pl.InOut[pl.Tensor[[COMPACT_POOL_ROWS], pl.INT32]],
    confidence_pool: pl.InOut[pl.Tensor[[COMPACT_POOL_ROWS], pl.FP32]],
    index_pool: pl.InOut[pl.Tensor[[COMPACT_POOL_ROWS, COMPACT_TOPK], pl.INT32]],
    prob_pool: pl.InOut[pl.Tensor[[COMPACT_POOL_ROWS, COMPACT_TOPK], pl.FP32]],
):
    """Run the Markov recurrence with fused TopK+Sample+Pool+Gather (and optional Split-N)."""
    pl.static_assert(VOCAB == 129280, "Markov TopK requires a vocabulary of 129280 tokens")
    pl.static_assert(MARKOV_RANK == 256, "Markov projection requires rank 256")
    pl.static_assert(COMPACT_TOPK == 1024, "Markov sampling requires 1024 candidates")
    pl.static_assert(COMPACT_POOL_SLOTS > DECODE_BATCH, "Markov needs one reserved slot and one per request")
    pl.static_assert(DSPARK_QUERY_WIDTH == 3 or DSPARK_QUERY_WIDTH == 5, "Expected three or five proposals")
    pl.static_assert(1 <= DECODE_BATCH <= MAX_DECODE_BATCH, "Invalid Markov decode batch")
    with pl.scope():
        initial_view = pl.reshape(initial, [1, DECODE_BATCH])
        slot_view = pl.reshape(slots, [1, DECODE_BATCH])
        stopped_view = pl.reshape(stopped, [1, DECODE_BATCH])
        emb0 = pl.create_tensor([DECODE_BATCH, MARKOV_RANK], dtype=pl.BF16)
        emb1 = pl.create_tensor([DECODE_BATCH, MARKOV_RANK], dtype=pl.BF16)
        emb2 = pl.create_tensor([DECODE_BATCH, MARKOV_RANK], dtype=pl.BF16)
        emb_unused = pl.create_tensor([DECODE_BATCH, MARKOV_RANK], dtype=pl.BF16)
        shard_vals = pl.create_tensor([SHARD_BUF_ROWS, COMPACT_TOPK], dtype=pl.FP32)
        shard_ids = pl.create_tensor([SHARD_BUF_ROWS, COMPACT_TOPK], dtype=pl.INT32)
        confidence_pool_view = pl.reshape(confidence_pool, [COMPACT_POOL_SLOTS, DSPARK_QUERY_WIDTH])

        emb0 = markov_gather_step0(initial_view, w1, emb0)

        # Step 0
        logits = markov_w2(emb0, w2, logits, 0, W2_CACHE_EARLY, W2_OUT_CACHE)
        _markov_sample_step(
            logits, temperatures, top_ps, offsets, positions, seeds, slots, w1, confidence,
            draft_ids, token_pool, index_pool, prob_pool, emb1, shard_vals, shard_ids, 0,
        )

        # Step 1
        logits = markov_w2(emb1, w2, logits, 1, W2_CACHE_EARLY, W2_OUT_CACHE)
        _markov_sample_step(
            logits, temperatures, top_ps, offsets, positions, seeds, slots, w1, confidence,
            draft_ids, token_pool, index_pool, prob_pool, emb2, shard_vals, shard_ids, 1,
        )

        if DSPARK_QUERY_WIDTH == 3:
            # Step 2: overlap all-3-steps confidence with step-2 W2 on AIC, anchored before final sample.
            logits = markov_w2(emb2, w2, logits, 2, W2_CACHE_FINAL, W2_OUT_CACHE)
            confidence, confidence_pool_view = markov_confidence_all(
                hidden, emb0, emb1, emb2, emb1, emb2, confidence_weight, slot_view, stopped_view,
                confidence, confidence_pool_view, 1.0,
            )
            _markov_sample_step(
                logits, temperatures, top_ps, offsets, positions, seeds, slots, w1, confidence,
                draft_ids, token_pool, index_pool, prob_pool, emb_unused, shard_vals, shard_ids, 2,
            )
        else:
            emb3 = pl.create_tensor([DECODE_BATCH, MARKOV_RANK], dtype=pl.BF16)
            emb4 = pl.create_tensor([DECODE_BATCH, MARKOV_RANK], dtype=pl.BF16)
            # Step 2
            logits = markov_w2(emb2, w2, logits, 2, W2_CACHE_EARLY, W2_OUT_CACHE)
            _markov_sample_step(
                logits, temperatures, top_ps, offsets, positions, seeds, slots, w1, confidence,
                draft_ids, token_pool, index_pool, prob_pool, emb3, shard_vals, shard_ids, 2,
            )

            # Step 3
            logits = markov_w2(emb3, w2, logits, 3, W2_CACHE_EARLY, W2_OUT_CACHE)
            _markov_sample_step(
                logits, temperatures, top_ps, offsets, positions, seeds, slots, w1, confidence,
                draft_ids, token_pool, index_pool, prob_pool, emb4, shard_vals, shard_ids, 3,
            )

            # Complete all five confidences before the last proposal.
            logits = markov_w2(emb4, w2, logits, 4, W2_CACHE_FINAL, W2_OUT_CACHE)
            confidence, confidence_pool_view = markov_confidence_all(
                hidden, emb0, emb1, emb2, emb3, emb4, confidence_weight, slot_view, stopped_view,
                confidence, confidence_pool_view, 1.0,
            )
            _markov_sample_step(
                logits, temperatures, top_ps, offsets, positions, seeds, slots, w1, confidence,
                draft_ids, token_pool, index_pool, prob_pool, emb_unused, shard_vals, shard_ids, 4,
            )
    return draft_ids, confidence, token_pool, confidence_pool, index_pool, prob_pool


@pl.jit.inline(auto_scope=False)
def pad_proposal_hidden(
    source: pl.Tensor,
    hidden: pl.Tensor[[DECODE_BATCH * DSPARK_QUERY_WIDTH, D], pl.BF16],
    live_rows: pl.Scalar[pl.INDEX],
    copy_live: pl.constexpr,
):
    """Copy live rows when needed and initialize the padded proposal rows."""
    workers = pl.min(DECODE_BATCH * DSPARK_QUERY_WIDTH, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="compact_pad_hidden"):
        worker = pl.tile.get_block_idx()
        if not copy_live and worker == 0 and live_rows > 0:
            anchor = pl.load(hidden, [0, 0], [1, 32], target_memory=pl.Mem.Vec)
            hidden = pl.store(anchor, [0, 0], hidden)
        for row in pl.range(worker, DECODE_BATCH * DSPARK_QUERY_WIDTH, pl.tile.get_block_num()):
            if row < live_rows:
                if copy_live:
                    source_row = pl.load(source, [row, 0], [1, D], target_memory=pl.Mem.Vec)
                    hidden = pl.store(source_row, [row, 0], hidden)
                    pl.system.barrier(pipe=pl.PipeType.ALL)
            else:
                zero_bits = pl.tile.full([1, D], pl.UINT16, 0)
                zeros = pl.reinterpret_view(zero_bits, pl.BF16)
                hidden = pl.store(zeros, [row, 0], hidden)
                pl.system.barrier(pipe=pl.PipeType.ALL)
    return hidden


@pl.jit(auto_scope=False)
def markov_proposal_test(
    hidden: pl.Tensor[[DECODE_BATCH * DSPARK_QUERY_WIDTH, D], pl.BF16],
    initial: pl.Tensor[[DECODE_BATCH], pl.INT32],
    positions: pl.Tensor[[DECODE_BATCH], pl.INT32],
    w1: pl.Tensor[[VOCAB, MARKOV_RANK], pl.BF16],
    w2: pl.Tensor[[VOCAB, MARKOV_RANK], pl.BF16],
    confidence_weight: pl.Tensor[[1, D + MARKOV_RANK], pl.BF16],
    temperatures: pl.Tensor[[DECODE_BATCH], pl.FP32],
    top_ps: pl.Tensor[[DECODE_BATCH], pl.FP32],
    seeds: pl.Tensor[[DECODE_BATCH], pl.INT64],
    offsets: pl.Tensor[[DECODE_BATCH], pl.INT32],
    slots: pl.Tensor[[DECODE_BATCH], pl.INT32],
    stopped: pl.Tensor[[DECODE_BATCH], pl.INT8],
    logits: pl.InOut[pl.Tensor[[DECODE_BATCH * DSPARK_QUERY_WIDTH, VOCAB], pl.FP32]],
    draft_ids: pl.InOut[pl.Tensor[[DECODE_BATCH, DSPARK_QUERY_WIDTH], pl.INT32]],
    confidence: pl.InOut[pl.Tensor[[DECODE_BATCH, DSPARK_QUERY_WIDTH], pl.FP32]],
    token_pool: pl.InOut[pl.Tensor[[COMPACT_POOL_ROWS], pl.INT32]],
    confidence_pool: pl.InOut[pl.Tensor[[COMPACT_POOL_ROWS], pl.FP32]],
    index_pool: pl.InOut[pl.Tensor[[COMPACT_POOL_ROWS, COMPACT_TOPK], pl.INT32]],
    prob_pool: pl.InOut[pl.Tensor[[COMPACT_POOL_ROWS, COMPACT_TOPK], pl.FP32]],
):
    markov_propose(logits, hidden, initial, positions, w1, w2, confidence_weight, temperatures,
                   top_ps, seeds, offsets, slots, stopped, draft_ids, confidence,
                   token_pool, confidence_pool, index_pool, prob_pool)


_TEST_NUCLEUS_TOKEN_B = VOCAB - 3
_TEST_NUCLEUS_TOKEN_C = VOCAB - 2
_TEST_NUCLEUS_WEIGHTS = (4.0, 3.984375, 3.875)


def build_proposal_specs():
    """Exercise recurrence, distinct per-step confidences, multi-candidate top-p, and permuted slots."""
    from golden import TensorSpec

    batch = DECODE_BATCH
    proposals = DSPARK_QUERY_WIDTH
    anchors = torch.arange(batch, dtype=torch.int32) * (proposals + 1)
    w1 = torch.zeros(VOCAB, MARKOV_RANK, dtype=torch.bfloat16)
    w2 = torch.zeros_like(w1)
    # Dominant successor per step, except (batch - 1, last step) exercises multi-candidate nucleus search.
    nucleus_req = batch - 1
    nucleus_step = proposals - 1
    for request in range(batch):
        for step in range(proposals):
            token = int(anchors[request]) + step
            # A pair of coordinates identifies each input even when there are more tokens than features.
            half = MARKOV_RANK // 2
            pair = [token % half, half + token // half]
            w1[token, pair] = 16
            if request == nucleus_req and step == nucleus_step:
                w2[token + 1, pair] = _TEST_NUCLEUS_WEIGHTS[0] / 2
                w2[_TEST_NUCLEUS_TOKEN_B, pair] = _TEST_NUCLEUS_WEIGHTS[1] / 2
                w2[_TEST_NUCLEUS_TOKEN_C, pair] = _TEST_NUCLEUS_WEIGHTS[2] / 2
            else:
                w2[token + 1, pair] = 2
    # Nonzero hidden and confidence weights produce distinct per-step sigmoid scores.
    hidden = torch.zeros(batch * proposals, D, dtype=torch.bfloat16)
    step_hidden = (-1.0, 0.5, 2.0, -2.25, 1.25)
    for step, value in enumerate(step_hidden[:proposals]):
        hidden[step::proposals, 0] = value
    confidence_weight = torch.zeros(1, D + MARKOV_RANK, dtype=torch.bfloat16)
    confidence_weight[0, 0] = 0.5
    step_emb_weights = (0.0625, 0.125, -0.125, 0.0, 0.0625, 0.0)
    for coord in range(MARKOV_RANK):
        confidence_weight[0, D + coord] = step_emb_weights[coord % (proposals + 1)]
    top_ps = torch.full((batch,), 0.95, dtype=torch.float32)
    top_ps[nucleus_req] = 0.9
    indices = torch.arange(COMPACT_TOPK, dtype=torch.int32).repeat(COMPACT_POOL_ROWS, 1)
    indices[:, 0] = VOCAB - 1
    probs = torch.full((COMPACT_POOL_ROWS, COMPACT_TOPK), -torch.inf)
    probs[:, 0] = 0
    return [
        TensorSpec("hidden", list(hidden.shape), torch.bfloat16, hidden),
        TensorSpec("initial", [batch], torch.int32, anchors),
        TensorSpec("positions", [batch], torch.int32, 2),
        TensorSpec("w1", list(w1.shape), torch.bfloat16, w1),
        TensorSpec("w2", list(w2.shape), torch.bfloat16, w2),
        TensorSpec("confidence_weight", list(confidence_weight.shape), torch.bfloat16, confidence_weight),
        TensorSpec("temperatures", [batch], torch.float32, 0.7),
        TensorSpec("top_ps", [batch], torch.float32, top_ps),
        TensorSpec("seeds", [batch], torch.int64, 71),
        TensorSpec("offsets", [batch], torch.int32, 0),
        TensorSpec("slots", [batch], torch.int32, torch.arange(batch, 0, -1, dtype=torch.int32)),
        TensorSpec("stopped", [batch], torch.int8, 0),
        TensorSpec("logits", [batch * proposals, VOCAB], torch.float32, -40),
        TensorSpec("draft_ids", [batch, proposals], torch.int32),
        TensorSpec("confidence", [batch, proposals], torch.float32),
        TensorSpec("token_pool", [COMPACT_POOL_ROWS], torch.int32, VOCAB - 1),
        TensorSpec("confidence_pool", [COMPACT_POOL_ROWS], torch.float32, 1.0),
        TensorSpec("index_pool", list(indices.shape), torch.int32, indices),
        TensorSpec("prob_pool", list(probs.shape), torch.float32, probs),
    ]


def validate_proposal_test(tensors):
    """Validate recurrence, distinct confidences, nucleus top-p probabilities, pool placement, and padding."""
    batch = DECODE_BATCH
    proposals = DSPARK_QUERY_WIDTH
    nucleus_req = batch - 1
    nucleus_step = proposals - 1
    nucleus_flat = nucleus_req * proposals + nucleus_step

    anchors = tensors["initial"]
    expected = (anchors[:, None] + torch.arange(1, proposals + 1)).int()
    tok_a = int(expected[nucleus_req, nucleus_step])
    tok_b = _TEST_NUCLEUS_TOKEN_B
    tok_c = _TEST_NUCLEUS_TOKEN_C

    draft_ids = tensors["draft_ids"]
    dom_mask = torch.ones((batch, proposals), dtype=torch.bool)
    dom_mask[nucleus_req, nucleus_step] = False
    torch.testing.assert_close(draft_ids[dom_mask], expected[dom_mask], rtol=0, atol=0)
    if int(draft_ids[nucleus_req, nucleus_step]) not in (tok_a, tok_b):
        raise AssertionError(
            f"Nucleus row sampled {int(draft_ids[nucleus_req, nucleus_step])}, expected one of {(tok_a, tok_b)}"
        )

    # Independently compute per-step confidence sigmoids and validate both public and pool outputs.
    step_tokens = torch.cat([anchors[:, None], draft_ids[:, :-1]], dim=1).long()
    emb = tensors["w1"][step_tokens].float()
    hid = tensors["hidden"].view(batch, proposals, D).float()
    features = torch.cat([hid, emb], dim=-1)
    cw = tensors["confidence_weight"].float().view(1, 1, D + MARKOV_RANK)
    expected_conf = torch.sigmoid((features * cw).sum(dim=-1))
    if any(row.unique().numel() != proposals for row in expected_conf):
        raise AssertionError("Fixture must exercise distinct confidence scores for every proposal")
    slots = tensors["slots"].long()
    rows = (slots[:, None] * proposals + torch.arange(proposals)).flatten()
    torch.testing.assert_close(tensors["confidence"], expected_conf, rtol=0, atol=1e-5)
    torch.testing.assert_close(tensors["confidence_pool"][rows], expected_conf.flatten(), rtol=0, atol=1e-5)
    torch.testing.assert_close(tensors["token_pool"][rows], draft_ids.flatten(), rtol=0, atol=0)

    indices = tensors["index_pool"][rows]
    logprobs = tensors["prob_pool"][rows]
    if not ((indices >= 0) & (indices < VOCAB)).all():
        raise AssertionError("Pool contains an invalid vocabulary ID")
    torch.testing.assert_close(logprobs.exp().sum(1), torch.ones(len(rows)), rtol=0, atol=1e-5)

    # Dominant rows: unique expected successor with logprob == 0.
    dom_flat = dom_mask.flatten()
    dom_matches = indices[dom_flat] == expected.flatten()[dom_flat, None]
    if not (dom_matches.sum(1) == 1).all():
        raise AssertionError("Every dominant successor must occur exactly once in its TopK")
    torch.testing.assert_close(logprobs[dom_flat][dom_matches], torch.zeros(int(dom_flat.sum())), rtol=0, atol=1e-5)

    # Multi-candidate nucleus row: verify kept and excluded candidates by token ID independent of order.
    nuc_idx = indices[nucleus_flat]
    nuc_lp = logprobs[nucleus_flat]
    temp = float(tensors["temperatures"][nucleus_req])
    top_p = float(tensors["top_ps"][nucleus_req])
    cand_logits = torch.tensor([-40.0 + 16.0 * w for w in _TEST_NUCLEUS_WEIGHTS], dtype=torch.float32)
    cand_probs = torch.softmax(cand_logits / temp, dim=0)
    if not (float(cand_probs[0]) < top_p and float(cand_probs[0] + cand_probs[1]) >= top_p):
        raise AssertionError("Nucleus fixture must bypass the single-token shortcut and keep exactly two tokens")
    expected_nuc_lp = torch.log_softmax(cand_logits[:2] / temp, dim=0)
    for tok, exp_lp in ((tok_a, float(expected_nuc_lp[0])), (tok_b, float(expected_nuc_lp[1]))):
        pos = torch.nonzero(nuc_idx == tok, as_tuple=False).flatten()
        if len(pos) != 1:
            raise AssertionError(f"Nucleus token {tok} must appear once in TopK, found {len(pos)}")
        actual_lp = float(nuc_lp[int(pos[0])])
        if not torch.isfinite(torch.tensor(actual_lp)):
            raise AssertionError(f"Nucleus token {tok} was unexpectedly dropped")
        torch.testing.assert_close(torch.tensor(actual_lp), torch.tensor(exp_lp), rtol=0, atol=1e-4)
    pos_c = torch.nonzero(nuc_idx == tok_c, as_tuple=False).flatten()
    if len(pos_c) != 1 or torch.isfinite(nuc_lp[int(pos_c[0])]):
        raise AssertionError(f"Out-of-nucleus token {tok_c} must appear in TopK with -inf logprob")

    if not (tensors["token_pool"][:proposals] == VOCAB - 1).all():
        raise AssertionError("Padding slot was modified")
    print("[MARKOV] Validated recurrence, distinct confidences, nucleus top-p, and compact proposal pool.")


if __name__ == "__main__":
    import argparse
    from golden import run

    parser = argparse.ArgumentParser(allow_abbrev=False, description="V4.1 DSpark Markov sampling validation")
    parser.add_argument("--lm-head-tp", type=int, default=LM_HEAD_TP_SIZE, choices=SUPPORTED_LM_HEAD_TP_SIZES)
    parser.add_argument("--dp", type=int, default=DP_SIZE)
    parser.add_argument("--ep", type=int, default=EP_SIZE, choices=SUPPORTED_EP_SIZES)
    parser.add_argument("-p", "--platform", choices=("a5",), default="a5")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--decode-batch", type=int, default=DECODE_BATCH)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--runtime-dir")
    args = parser.parse_args()
    if (args.lm_head_tp, args.dp, args.ep) != (LM_HEAD_TP_SIZE, DP_SIZE, EP_SIZE):
        parser.error("--lm-head-tp/--dp/--ep must match the import-time configuration")
    result = run(
        a5_default_runtime="host_build_graph",
        fn=markov_proposal_test,
        specs=build_proposal_specs(),
        golden_fn=None,
        compile_only=args.compile_only,
        runtime_dir=args.runtime_dir,
        config=dict(backend_type=args.platform, execution_mode=False, device_id=args.device),
        return_tensors=True,
    )
    if not result.passed:
        raise SystemExit(result.error or 1)
    if not args.compile_only:
        validate_proposal_test(result.tensors)
