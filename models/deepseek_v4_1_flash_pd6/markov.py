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
    EP_SIZE, FLASH, DECODE_BATCH,
    SUPPORTED_EP_SIZES, SUPPORTED_LM_HEAD_TP_SIZES, LM_HEAD_TP_SIZE,
)

from sample import COMPACT_TOPK, COMPACT_POOL_SLOTS, COMPACT_POOL_ROWS, SAMPLING_KERNEL_DIR, SAMPLING_INCLUDES


# model config
D = FLASH.hidden_size
VOCAB = FLASH.vocab_size
MARKOV_RANK = DSPARK_MARKOV_RANK

# Shared logit capacity.
LOGIT_ROWS = (DECODE_BATCH * DSPARK_QUERY_WIDTH + 15) // 16 * 16
GROUP_LOGIT_ROWS = LM_HEAD_TP_SIZE * LOGIT_ROWS

# Compact Markov recurrence geometry.
COMPACT_AIV_WORKERS = 64
COMPACT_AIC_WORKERS = 32
COMPACT_M_TILE = ((DECODE_BATCH + 15) // 16) * 16
COMPACT_W2_N_TILE = 256
COMPACT_W2_K_TILE = MARKOV_RANK
COMPACT_MAD_K_TILE = 64
COMPACT_W2_STAGES = 3
COMPACT_W2_PREFETCH = 2
COMPACT_FEATURES = D + MARKOV_RANK
COMPACT_LANES_TILE = 64
COMPACT_ITEMS_TILE = 8

# The Markov CDF consumes candidates in shard order. Keep the K5 graph
# profiles on the same vocabulary partitions for a fixed sampling draw.
if DECODE_BATCH <= 16:
    shard_limit = 4 if (EP_SIZE, LM_HEAD_TP_SIZE, DSPARK_QUERY_WIDTH) == (8, 1, 5) else 8
    SPLIT_N_SHARDS = min(shard_limit, max(1, COMPACT_AIV_WORKERS // DECODE_BATCH))
    while 64 % SPLIT_N_SHARDS != 0:
        SPLIT_N_SHARDS -= 1
else:
    SPLIT_N_SHARDS = 1
SHARD_BUF_ROWS = DECODE_BATCH * SPLIT_N_SHARDS if SPLIT_N_SHARDS > 1 else 1
_MARKOV_MODE_DIRECT = 0
_MARKOV_MODE_SHARD = 1
_MARKOV_MODE_MERGE = 2

# L2 cache policy: pin W2 across steps 0->1, hit L2 and demote on step 2, keep logits L2-warm for TopK.
W2_CACHE_EARLY = pl.CachePolicy.NORMAL_PERSISTENT
W2_CACHE_FINAL = pl.CachePolicy.NORMAL_FIRST_VICTIM
W2_OUT_CACHE = pl.CachePolicy.NORMAL_FIRST_VICTIM


@pl.jit.inline(auto_scope=False)
def markov_gather_step0(
    initial: pl.Tensor[[1, DECODE_BATCH], pl.INT32],
    embedding: pl.Tensor[[VOCAB, MARKOV_RANK], pl.BF16],
    output: pl.Tensor[[DECODE_BATCH, MARKOV_RANK], pl.BF16],
):
    """Gather the initial Markov embedding for each request."""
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
    workers = pl.min(COMPACT_AIC_WORKERS, pl.system.available_cluster_count())
    with pl.spmd(workers, name_hint="markov_w2_cube"):
        stride = pl.tile.get_block_num()
        worker = pl.tile.get_block_idx()
        output = pl.tensor.view(logits, [DECODE_BATCH, VOCAB], offsets=[step, 0], steps=[DSPARK_QUERY_WIDTH, 1])
        # Load activation once into L1 and pin all 4 K-chunks in L0A for the whole kernel.
        resident: pl.Tile[[COMPACT_M_TILE, MARKOV_RANK], pl.BF16, pl.MemRef("w2_a_l1"), pl.Mem.Mat] = pl.load(
            activation, [0, 0], [COMPACT_M_TILE, MARKOV_RANK],
            valid_shape=[DECODE_BATCH, MARKOV_RANK], target_memory=pl.Mem.Mat,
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
        a_0_live = pl.set_validshape(a_0, DECODE_BATCH, COMPACT_MAD_K_TILE)
        a_1_live = pl.set_validshape(a_1, DECODE_BATCH, COMPACT_MAD_K_TILE)
        a_2_live = pl.set_validshape(a_2, DECODE_BATCH, COMPACT_MAD_K_TILE)
        a_3_live = pl.set_validshape(a_3, DECODE_BATCH, COMPACT_MAD_K_TILE)
        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 7)
        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 7)

        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
        pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 0)
        pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 1)

        n_panels = (total_panels - 1 - worker) // stride + 1
        for tick in pl.range(n_panels + COMPACT_W2_PREFETCH):
            if tick < n_panels:
                write_slot = tick % COMPACT_W2_STAGES
                if tick >= COMPACT_W2_STAGES:
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, write_slot)
                col_w = (worker + tick * stride) * COMPACT_W2_N_TILE
                b_in: pl.Tile[[COMPACT_W2_N_TILE, COMPACT_W2_K_TILE], pl.BF16, pl.MemRef("w2_b_l1", slots=COMPACT_W2_STAGES)[write_slot], pl.Mem.Mat] = pl.load(
                    weights, [col_w, 0], [COMPACT_W2_N_TILE, COMPACT_W2_K_TILE],
                    target_memory=pl.Mem.Mat, cache=weight_cache,
                )
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, write_slot)

            if tick >= COMPACT_W2_PREFETCH:
                p = tick - COMPACT_W2_PREFETCH
                read_slot = p % COMPACT_W2_STAGES
                acc_slot = p % 2
                col_r = (worker + p * stride) * COMPACT_W2_N_TILE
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
                    acc, [0, col_r], output,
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
        for row in pl.range(pl.tile.get_block_idx(), DECODE_BATCH, pl.tile.get_block_num()):
            weight = pl.load(weights, [0, 0], [1, COMPACT_FEATURES], target_memory=pl.Mem.Vec)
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


@pl.jit.extern(core_type="aiv", source=SAMPLING_KERNEL_DIR / "markov_topk.cpp", include_dirs=SAMPLING_INCLUDES)
def markov_topk(
    logits: pl.Tensor[[DECODE_BATCH * DSPARK_QUERY_WIDTH, VOCAB], pl.FP32],
    temperatures: pl.Tensor[[DECODE_BATCH], pl.FP32],
    top_ps: pl.Tensor[[DECODE_BATCH], pl.FP32],
    offsets: pl.Tensor[[DECODE_BATCH], pl.INT32],
    positions: pl.Tensor[[DECODE_BATCH], pl.INT32],
    seeds: pl.Tensor[[DECODE_BATCH], pl.INT64],
    slots: pl.Tensor[[DECODE_BATCH], pl.INT32],
    w1: pl.Tensor[[VOCAB, MARKOV_RANK], pl.BF16],
    confidence_dep: pl.Tensor[[DECODE_BATCH, DSPARK_QUERY_WIDTH], pl.FP32],
    tokens: pl.InOut[pl.Tensor[[DECODE_BATCH, DSPARK_QUERY_WIDTH], pl.INT32]],
    token_pool: pl.InOut[pl.Tensor[[COMPACT_POOL_ROWS], pl.INT32]],
    index_pool: pl.InOut[pl.Tensor[[COMPACT_POOL_ROWS, COMPACT_TOPK], pl.INT32]],
    prob_pool: pl.InOut[pl.Tensor[[COMPACT_POOL_ROWS, COMPACT_TOPK], pl.FP32]],
    next_emb: pl.InOut[pl.Tensor[[DECODE_BATCH, MARKOV_RANK], pl.BF16]],
    shard_vals: pl.InOut[pl.Tensor[[SHARD_BUF_ROWS, COMPACT_TOPK], pl.FP32]],
    shard_ids: pl.InOut[pl.Tensor[[SHARD_BUF_ROWS, COMPACT_TOPK], pl.INT32]],
    step: pl.Scalar[pl.INT64],
    shards: pl.Scalar[pl.INT64],
    mode: pl.Scalar[pl.INT64],
    query_width: pl.Scalar[pl.INT64],
):
    ...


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
        shard_workers = pl.min(SHARD_BUF_ROWS, pl.system.available_aiv_count())
        with pl.spmd(shard_workers, name_hint="markov_topk_shard"):
            markov_topk(
                logits, temperatures, top_ps, offsets, positions, seeds, slots, w1, confidence,
                draft_ids, token_pool, index_pool, prob_pool, next_emb, shard_vals, shard_ids,
                pl.cast(step, pl.INT64), pl.cast(SPLIT_N_SHARDS, pl.INT64), pl.cast(_MARKOV_MODE_SHARD, pl.INT64),
                pl.cast(DSPARK_QUERY_WIDTH, pl.INT64),
            )
        with pl.spmd(workers, name_hint="markov_topk_merge_sample"):
            markov_topk(
                logits, temperatures, top_ps, offsets, positions, seeds, slots, w1, confidence,
                draft_ids, token_pool, index_pool, prob_pool, next_emb, shard_vals, shard_ids,
                pl.cast(step, pl.INT64), pl.cast(SPLIT_N_SHARDS, pl.INT64), pl.cast(_MARKOV_MODE_MERGE, pl.INT64),
                pl.cast(DSPARK_QUERY_WIDTH, pl.INT64),
            )
    else:
        with pl.spmd(workers, name_hint="markov_topk_sample"):
            markov_topk(
                logits, temperatures, top_ps, offsets, positions, seeds, slots, w1, confidence,
                draft_ids, token_pool, index_pool, prob_pool, next_emb, shard_vals, shard_ids,
                pl.cast(step, pl.INT64), pl.cast(SPLIT_N_SHARDS, pl.INT64), pl.cast(_MARKOV_MODE_DIRECT, pl.INT64),
                pl.cast(DSPARK_QUERY_WIDTH, pl.INT64),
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
    pl.static_assert(VOCAB == 129280, "VOCAB must match markov_topk.cpp")
    pl.static_assert(MARKOV_RANK == 256, "MARKOV_RANK must match markov_topk.cpp")
    pl.static_assert(COMPACT_TOPK == 1024, "COMPACT_TOPK must match markov_topk.cpp")
    pl.static_assert(COMPACT_POOL_SLOTS == 65, "COMPACT_POOL_SLOTS must match markov_topk.cpp")
    pl.static_assert(DSPARK_QUERY_WIDTH == 3 or DSPARK_QUERY_WIDTH == 5, "Expected K3 or K5")
    pl.static_assert(1 <= DECODE_BATCH <= 64, "DECODE_BATCH must be in [1, 64]")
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
    pl.system.set_outer_calendar_hash(0)
    markov_propose(logits, hidden, initial, positions, w1, w2, confidence_weight, temperatures,
                   top_ps, seeds, offsets, slots, stopped, draft_ids, confidence,
                   token_pool, confidence_pool, index_pool, prob_pool)


# This pair reverses its encounter order when K5 switches to eight shards.
_TEST_STABLE_TOPK = (EP_SIZE, LM_HEAD_TP_SIZE, DSPARK_QUERY_WIDTH) == (8, 1, 5) and DECODE_BATCH <= 16
_TEST_NUCLEUS_TOKEN_B = 16416 if _TEST_STABLE_TOPK else VOCAB - 3
_TEST_NUCLEUS_TOKEN_C = VOCAB - 2
_TEST_NUCLEUS_WEIGHTS = (4.0, 3.984375, 3.875)


def build_proposal_specs():
    """Exercise recurrence, distinct per-step confidences, multi-candidate top-p, and permuted slots."""
    from golden import TensorSpec

    batch = DECODE_BATCH
    proposals = DSPARK_QUERY_WIDTH
    # Reuse deterministic chains across slots, reserving a separate chain for nucleus sampling.
    stride = proposals + 1
    chains = min(batch, MARKOV_RANK // stride)
    anchors = torch.arange(batch, dtype=torch.int32) % max(1, chains - 1)
    anchors[-1] = chains - 1
    anchors *= stride
    w1 = torch.zeros(VOCAB, MARKOV_RANK, dtype=torch.bfloat16)
    w2 = torch.zeros_like(w1)
    # Dominant successor per step, except the last proposal of the last request exercises multi-candidate nucleus search.
    nucleus_req = batch - 1
    nucleus_step = proposals - 1
    for request in range(batch):
        for step in range(proposals):
            token = int(anchors[request]) + step
            w1[token, token] = 16
            if request == nucleus_req and step == nucleus_step:
                w2[10272 if _TEST_STABLE_TOPK else token + 1, token] = _TEST_NUCLEUS_WEIGHTS[0]
                w2[_TEST_NUCLEUS_TOKEN_B, token] = _TEST_NUCLEUS_WEIGHTS[1]
                w2[_TEST_NUCLEUS_TOKEN_C, token] = _TEST_NUCLEUS_WEIGHTS[2]
            else:
                w2[token + 1, token] = 16
    # Nonzero hidden and confidence weights produce distinct per-step sigmoid scores.
    hidden = torch.zeros(batch * proposals, D, dtype=torch.bfloat16)
    step_hidden = (-1.0, 0.5, 2.0, -3.0, 1.0)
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
        TensorSpec("seeds", [batch], torch.int64, 4 if _TEST_STABLE_TOPK else 71),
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
    tok_a = 10272 if _TEST_STABLE_TOPK else int(expected[nucleus_req, nucleus_step])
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
    if _TEST_STABLE_TOPK:
        order = nuc_idx[torch.isfinite(nuc_lp)].tolist()
        sampled = int(draft_ids[nucleus_req, nucleus_step])
        if order != [tok_b, tok_a] or sampled != tok_b:
            raise AssertionError(f"Expected {[tok_b, tok_a]} and token {tok_b}, got {order} and {sampled}")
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

    parser = argparse.ArgumentParser(description="V4.1 DSpark Markov sampling validation")
    parser.add_argument("--lm-head-tp", type=int, default=LM_HEAD_TP_SIZE, choices=SUPPORTED_LM_HEAD_TP_SIZES)
    parser.add_argument("--dp", type=int, default=DP_SIZE)
    parser.add_argument("--ep", type=int, default=EP_SIZE, choices=SUPPORTED_EP_SIZES)
    parser.add_argument("-p", "--platform", choices=("a5",), default="a5")
    parser.add_argument("-d", "--device", type=int, default=0)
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
