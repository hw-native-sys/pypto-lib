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

import struct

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
COMPACT_GATHER_TILE = 246
COMPACT_M_TILE = max(16, DECODE_BATCH)
COMPACT_N_TILE = 512
COMPACT_K_TILE = 128
COMPACT_MAD_N_TILE = 256
COMPACT_MAD_K_TILE = 64
COMPACT_FEATURES = D + MARKOV_RANK
COMPACT_ROWS_TILE = 4
COMPACT_LANES_TILE = 64
COMPACT_POSITION_STEP = 10000019
COMPACT_SEED_OFFSET = 1000000007
COMPACT_UINT32_MAX = 0xFFFFFFFF
COMPACT_SEARCH_ROUNDS = 16
COMPACT_MIN_PROBABILITY = 2.0**-32
COMPACT_MAX_PROBABILITY_BITS = struct.unpack("<I", struct.pack("<f", 1.001))[0]
COMPACT_NEG_INF = float("-inf")
COMPACT_CDF_SCALE = 2.0**31
COMPACT_CAPTURE_STATS = False
COMPACT_TOKEN_TILE = 8
COMPACT_REQUEST_WIDTH = DSPARK_QUERY_WIDTH * COMPACT_TOPK
COMPACT_ITEMS_TILE = 8
COMPACT_HOST_TILE = 128


@pl.jit.inline(auto_scope=False)
def markov_gather(
    initial: pl.Tensor[[1, DECODE_BATCH], pl.INT32],
    tokens: pl.Tensor[[DECODE_BATCH, 3], pl.INT32],
    embedding: pl.Tensor[[VOCAB, MARKOV_RANK], pl.BF16],
    output: pl.Out[pl.Tensor[[DECODE_BATCH, MARKOV_RANK], pl.BF16]],
    step: pl.Scalar[pl.INT32],
):
    with pl.spmd(COMPACT_AIV_WORKERS, name_hint="markov_gather_vector"):
        worker = pl.tile.get_block_idx()
        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 1)
        for group in pl.range(worker, (DECODE_BATCH + COMPACT_GATHER_TILE - 1) // COMPACT_GATHER_TILE, COMPACT_AIV_WORKERS):
            first = group * COMPACT_GATHER_TILE
            count = pl.min(COMPACT_GATHER_TILE, DECODE_BATCH - first)
            event = group // COMPACT_AIV_WORKERS % 2
            pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, event)
            stage = pl.tile.full([COMPACT_GATHER_TILE, MARKOV_RANK], pl.BF16, 0)
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, event)
            for offset in pl.range(count):
                idx = pl.cast(0, pl.INT32)
                if step == 0:
                    idx = pl.read(initial, [0, first + offset])
                else:
                    idx = pl.read(tokens, [first + offset, step - 1])
                if offset == 0:
                    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, event)
                if idx >= 0 and idx < VOCAB:
                    stage = pl.tile.gather_row(stage, embedding, [offset, 0], [idx, 0], [1, MARKOV_RANK])
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE3, event)
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE3, event)
            contiguous_stage = pl.reshape(stage, [1, COMPACT_GATHER_TILE * MARKOV_RANK])
            live_stage = pl.set_validshape(contiguous_stage, 1, count * MARKOV_RANK)
            output_flat = pl.tensor.view(output, [1, DECODE_BATCH * MARKOV_RANK])
            output_flat = pl.tile.store(live_stage, [0, first * MARKOV_RANK], output_flat, cache=pl.CachePolicy.NOT_ALLOC_CLEAN)
            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, event)
        pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
        pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 1)
        # Complete the embedding store before the W2 task reads it.
        pl.system.barrier(pipe=pl.PipeType.ALL)
    return output


@pl.jit.inline(auto_scope=False)
def markov_w2(
    activation: pl.Tensor[[DECODE_BATCH, MARKOV_RANK], pl.BF16],
    weights: pl.Tensor[[VOCAB, MARKOV_RANK], pl.BF16],
    logits: pl.InOut[pl.Tensor[[DECODE_BATCH * DSPARK_QUERY_WIDTH, VOCAB], pl.FP32]],
    step: pl.Scalar[pl.INT32],
):
    with pl.spmd(COMPACT_AIC_WORKERS, name_hint="markov_w2_cube"):
        worker = pl.tile.get_block_idx()
        output = pl.tensor.view(logits, [DECODE_BATCH, VOCAB], offsets=[step, 0], steps=[DSPARK_QUERY_WIDTH, 1])
        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0)
        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1)
        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 2)
        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
        resident = pl.load(activation, [0, 0], [COMPACT_M_TILE, MARKOV_RANK], valid_shape=[DECODE_BATCH, MARKOV_RANK], target_memory=pl.Mem.Mat)
        for panel in pl.range(worker, (VOCAB + COMPACT_N_TILE - 1) // COMPACT_N_TILE, COMPACT_AIC_WORKERS):
            col = panel * COMPACT_N_TILE
            if col + COMPACT_N_TILE <= VOCAB:
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0)
                b_l1_2_0: pl.Tile[[COMPACT_N_TILE, COMPACT_K_TILE], pl.BF16, pl.MemRef("b_l1", slots=3)[0], pl.Mem.Mat] = pl.load(
                    weights, [col, 0], [COMPACT_N_TILE, COMPACT_K_TILE],
                    target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP,
                )
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 0)
                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 0)
                b_transposed_2_0 = pl.tile.transpose_view(b_l1_2_0)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
                a_2_0_0: pl.Tile[[COMPACT_M_TILE, COMPACT_MAD_K_TILE], pl.BF16, pl.MemRef("a_l0", slots=2)[0], pl.Mem.Left] = pl.tile.extract(
                    resident, 0, 0, [COMPACT_M_TILE, COMPACT_MAD_K_TILE], target_memory=pl.Mem.Left,
                )
                a_2_0_0_live = pl.set_validshape(a_2_0_0, DECODE_BATCH, COMPACT_MAD_K_TILE)
                b_2_0_0_0: pl.Tile[[COMPACT_MAD_K_TILE, COMPACT_MAD_N_TILE], pl.BF16, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(
                    b_transposed_2_0, 0, 0, [COMPACT_MAD_K_TILE, COMPACT_MAD_N_TILE], target_memory=pl.Mem.Right,
                )
                b_2_0_0_0_live = pl.set_validshape(b_2_0_0_0, COMPACT_MAD_K_TILE, COMPACT_MAD_N_TILE)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0)
                acc_2_0 = pl.tile.matmul(a_2_0_0_live, b_2_0_0_0_live, acc_phase=pl.AccPhase.Partial)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
                a_2_0_1: pl.Tile[[COMPACT_M_TILE, COMPACT_MAD_K_TILE], pl.BF16, pl.MemRef("a_l0", slots=2)[1], pl.Mem.Left] = pl.tile.extract(
                    resident, 0, 0 + COMPACT_MAD_K_TILE, [COMPACT_M_TILE, COMPACT_MAD_K_TILE], target_memory=pl.Mem.Left,
                )
                a_2_0_1_live = pl.set_validshape(a_2_0_1, DECODE_BATCH, COMPACT_MAD_K_TILE)
                b_2_0_0_1: pl.Tile[[COMPACT_MAD_K_TILE, COMPACT_MAD_N_TILE], pl.BF16, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(
                    b_transposed_2_0, COMPACT_MAD_K_TILE, 0, [COMPACT_MAD_K_TILE, COMPACT_MAD_N_TILE], target_memory=pl.Mem.Right,
                )
                b_2_0_0_1_live = pl.set_validshape(b_2_0_0_1, COMPACT_MAD_K_TILE, COMPACT_MAD_N_TILE)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1)
                acc_2_0 = pl.tile.matmul_acc(acc_2_0, a_2_0_1_live, b_2_0_0_1_live, acc_phase=pl.AccPhase.Partial)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
                b_2_0_1_0: pl.Tile[[COMPACT_MAD_K_TILE, COMPACT_MAD_N_TILE], pl.BF16, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(
                    b_transposed_2_0, 0, COMPACT_MAD_N_TILE, [COMPACT_MAD_K_TILE, COMPACT_MAD_N_TILE], target_memory=pl.Mem.Right,
                )
                b_2_0_1_0_live = pl.set_validshape(b_2_0_1_0, COMPACT_MAD_K_TILE, COMPACT_MAD_N_TILE)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0)
                acc_2_1 = pl.tile.matmul(a_2_0_0_live, b_2_0_1_0_live, acc_phase=pl.AccPhase.Partial)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
                b_2_0_1_1: pl.Tile[[COMPACT_MAD_K_TILE, COMPACT_MAD_N_TILE], pl.BF16, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(
                    b_transposed_2_0, COMPACT_MAD_K_TILE, COMPACT_MAD_N_TILE, [COMPACT_MAD_K_TILE, COMPACT_MAD_N_TILE], target_memory=pl.Mem.Right,
                )
                b_2_0_1_1_live = pl.set_validshape(b_2_0_1_1, COMPACT_MAD_K_TILE, COMPACT_MAD_N_TILE)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1)
                acc_2_1 = pl.tile.matmul_acc(acc_2_1, a_2_0_1_live, b_2_0_1_1_live, acc_phase=pl.AccPhase.Partial)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1)
                b_l1_2_1: pl.Tile[[COMPACT_N_TILE, COMPACT_K_TILE], pl.BF16, pl.MemRef("b_l1", slots=3)[1], pl.Mem.Mat] = pl.load(
                    weights, [col, COMPACT_K_TILE], [COMPACT_N_TILE, COMPACT_K_TILE],
                    target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP,
                )
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 1)
                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 1)
                b_transposed_2_1 = pl.tile.transpose_view(b_l1_2_1)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
                a_2_1_0: pl.Tile[[COMPACT_M_TILE, COMPACT_MAD_K_TILE], pl.BF16, pl.MemRef("a_l0", slots=2)[0], pl.Mem.Left] = pl.tile.extract(
                    resident, 0, COMPACT_K_TILE, [COMPACT_M_TILE, COMPACT_MAD_K_TILE], target_memory=pl.Mem.Left,
                )
                a_2_1_0_live = pl.set_validshape(a_2_1_0, DECODE_BATCH, COMPACT_MAD_K_TILE)
                b_2_1_0_0: pl.Tile[[COMPACT_MAD_K_TILE, COMPACT_MAD_N_TILE], pl.BF16, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(
                    b_transposed_2_1, 0, 0, [COMPACT_MAD_K_TILE, COMPACT_MAD_N_TILE], target_memory=pl.Mem.Right,
                )
                b_2_1_0_0_live = pl.set_validshape(b_2_1_0_0, COMPACT_MAD_K_TILE, COMPACT_MAD_N_TILE)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0)
                acc_2_0 = pl.tile.matmul_acc(acc_2_0, a_2_1_0_live, b_2_1_0_0_live, acc_phase=pl.AccPhase.Partial)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
                a_2_1_1: pl.Tile[[COMPACT_M_TILE, COMPACT_MAD_K_TILE], pl.BF16, pl.MemRef("a_l0", slots=2)[1], pl.Mem.Left] = pl.tile.extract(
                    resident, 0, COMPACT_K_TILE + COMPACT_MAD_K_TILE, [COMPACT_M_TILE, COMPACT_MAD_K_TILE], target_memory=pl.Mem.Left,
                )
                a_2_1_1_live = pl.set_validshape(a_2_1_1, DECODE_BATCH, COMPACT_MAD_K_TILE)
                b_2_1_0_1: pl.Tile[[COMPACT_MAD_K_TILE, COMPACT_MAD_N_TILE], pl.BF16, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(
                    b_transposed_2_1, COMPACT_MAD_K_TILE, 0, [COMPACT_MAD_K_TILE, COMPACT_MAD_N_TILE], target_memory=pl.Mem.Right,
                )
                b_2_1_0_1_live = pl.set_validshape(b_2_1_0_1, COMPACT_MAD_K_TILE, COMPACT_MAD_N_TILE)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1)
                acc_2_0 = pl.tile.matmul_acc(acc_2_0, a_2_1_1_live, b_2_1_0_1_live, acc_phase=pl.AccPhase.Final)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
                output = pl.tile.store(
                    acc_2_0, [0, col + 0], output,
                    atomic=pl.AtomicType.Add, st_phase=pl.STPhase.Final, cache=pl.CachePolicy.NOT_ALLOC_CLEAN,
                )
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
                b_2_1_1_0: pl.Tile[[COMPACT_MAD_K_TILE, COMPACT_MAD_N_TILE], pl.BF16, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(
                    b_transposed_2_1, 0, COMPACT_MAD_N_TILE, [COMPACT_MAD_K_TILE, COMPACT_MAD_N_TILE], target_memory=pl.Mem.Right,
                )
                b_2_1_1_0_live = pl.set_validshape(b_2_1_1_0, COMPACT_MAD_K_TILE, COMPACT_MAD_N_TILE)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0)
                acc_2_1 = pl.tile.matmul_acc(acc_2_1, a_2_1_0_live, b_2_1_1_0_live, acc_phase=pl.AccPhase.Partial)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
                b_2_1_1_1: pl.Tile[[COMPACT_MAD_K_TILE, COMPACT_MAD_N_TILE], pl.BF16, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(
                    b_transposed_2_1, COMPACT_MAD_K_TILE, COMPACT_MAD_N_TILE, [COMPACT_MAD_K_TILE, COMPACT_MAD_N_TILE], target_memory=pl.Mem.Right,
                )
                b_2_1_1_1_live = pl.set_validshape(b_2_1_1_1, COMPACT_MAD_K_TILE, COMPACT_MAD_N_TILE)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1)
                acc_2_1 = pl.tile.matmul_acc(acc_2_1, a_2_1_1_live, b_2_1_1_1_live, acc_phase=pl.AccPhase.Final)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
                output = pl.tile.store(
                    acc_2_1, [0, col + COMPACT_MAD_N_TILE], output,
                    atomic=pl.AtomicType.Add, st_phase=pl.STPhase.Final, cache=pl.CachePolicy.NOT_ALLOC_CLEAN,
                )
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1)
            else:
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0)
                b_l1_1_0: pl.Tile[[COMPACT_N_TILE, COMPACT_K_TILE], pl.BF16, pl.MemRef("b_l1", slots=3)[0], pl.Mem.Mat] = pl.load(
                    weights, [col, 0], [COMPACT_N_TILE, COMPACT_K_TILE], valid_shape=[COMPACT_MAD_N_TILE, COMPACT_K_TILE],
                    target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP,
                )
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 0)
                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 0)
                b_transposed_1_0 = pl.tile.transpose_view(b_l1_1_0)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
                a_1_0_0: pl.Tile[[COMPACT_M_TILE, COMPACT_MAD_K_TILE], pl.BF16, pl.MemRef("a_l0", slots=2)[0], pl.Mem.Left] = pl.tile.extract(
                    resident, 0, 0, [COMPACT_M_TILE, COMPACT_MAD_K_TILE], target_memory=pl.Mem.Left,
                )
                a_1_0_0_live = pl.set_validshape(a_1_0_0, DECODE_BATCH, COMPACT_MAD_K_TILE)
                b_1_0_0_0: pl.Tile[[COMPACT_MAD_K_TILE, COMPACT_MAD_N_TILE], pl.BF16, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(
                    b_transposed_1_0, 0, 0, [COMPACT_MAD_K_TILE, COMPACT_MAD_N_TILE], target_memory=pl.Mem.Right,
                )
                b_1_0_0_0_live = pl.set_validshape(b_1_0_0_0, COMPACT_MAD_K_TILE, COMPACT_MAD_N_TILE)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0)
                acc_1_0 = pl.tile.matmul(a_1_0_0_live, b_1_0_0_0_live, acc_phase=pl.AccPhase.Partial)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
                a_1_0_1: pl.Tile[[COMPACT_M_TILE, COMPACT_MAD_K_TILE], pl.BF16, pl.MemRef("a_l0", slots=2)[1], pl.Mem.Left] = pl.tile.extract(
                    resident, 0, 0 + COMPACT_MAD_K_TILE, [COMPACT_M_TILE, COMPACT_MAD_K_TILE], target_memory=pl.Mem.Left,
                )
                a_1_0_1_live = pl.set_validshape(a_1_0_1, DECODE_BATCH, COMPACT_MAD_K_TILE)
                b_1_0_0_1: pl.Tile[[COMPACT_MAD_K_TILE, COMPACT_MAD_N_TILE], pl.BF16, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(
                    b_transposed_1_0, COMPACT_MAD_K_TILE, 0, [COMPACT_MAD_K_TILE, COMPACT_MAD_N_TILE], target_memory=pl.Mem.Right,
                )
                b_1_0_0_1_live = pl.set_validshape(b_1_0_0_1, COMPACT_MAD_K_TILE, COMPACT_MAD_N_TILE)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1)
                acc_1_0 = pl.tile.matmul_acc(acc_1_0, a_1_0_1_live, b_1_0_0_1_live, acc_phase=pl.AccPhase.Partial)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1)
                b_l1_1_1: pl.Tile[[COMPACT_N_TILE, COMPACT_K_TILE], pl.BF16, pl.MemRef("b_l1", slots=3)[1], pl.Mem.Mat] = pl.load(
                    weights, [col, COMPACT_K_TILE], [COMPACT_N_TILE, COMPACT_K_TILE], valid_shape=[COMPACT_MAD_N_TILE, COMPACT_K_TILE],
                    target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP,
                )
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 1)
                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 1)
                b_transposed_1_1 = pl.tile.transpose_view(b_l1_1_1)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
                a_1_1_0: pl.Tile[[COMPACT_M_TILE, COMPACT_MAD_K_TILE], pl.BF16, pl.MemRef("a_l0", slots=2)[0], pl.Mem.Left] = pl.tile.extract(
                    resident, 0, COMPACT_K_TILE, [COMPACT_M_TILE, COMPACT_MAD_K_TILE], target_memory=pl.Mem.Left,
                )
                a_1_1_0_live = pl.set_validshape(a_1_1_0, DECODE_BATCH, COMPACT_MAD_K_TILE)
                b_1_1_0_0: pl.Tile[[COMPACT_MAD_K_TILE, COMPACT_MAD_N_TILE], pl.BF16, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(
                    b_transposed_1_1, 0, 0, [COMPACT_MAD_K_TILE, COMPACT_MAD_N_TILE], target_memory=pl.Mem.Right,
                )
                b_1_1_0_0_live = pl.set_validshape(b_1_1_0_0, COMPACT_MAD_K_TILE, COMPACT_MAD_N_TILE)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0)
                acc_1_0 = pl.tile.matmul_acc(acc_1_0, a_1_1_0_live, b_1_1_0_0_live, acc_phase=pl.AccPhase.Partial)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
                a_1_1_1: pl.Tile[[COMPACT_M_TILE, COMPACT_MAD_K_TILE], pl.BF16, pl.MemRef("a_l0", slots=2)[1], pl.Mem.Left] = pl.tile.extract(
                    resident, 0, COMPACT_K_TILE + COMPACT_MAD_K_TILE, [COMPACT_M_TILE, COMPACT_MAD_K_TILE], target_memory=pl.Mem.Left,
                )
                a_1_1_1_live = pl.set_validshape(a_1_1_1, DECODE_BATCH, COMPACT_MAD_K_TILE)
                b_1_1_0_1: pl.Tile[[COMPACT_MAD_K_TILE, COMPACT_MAD_N_TILE], pl.BF16, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(
                    b_transposed_1_1, COMPACT_MAD_K_TILE, 0, [COMPACT_MAD_K_TILE, COMPACT_MAD_N_TILE], target_memory=pl.Mem.Right,
                )
                b_1_1_0_1_live = pl.set_validshape(b_1_1_0_1, COMPACT_MAD_K_TILE, COMPACT_MAD_N_TILE)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1)
                acc_1_0 = pl.tile.matmul_acc(acc_1_0, a_1_1_1_live, b_1_1_0_1_live, acc_phase=pl.AccPhase.Final)
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
                output = pl.tile.store(
                    acc_1_0, [0, col + 0], output,
                    atomic=pl.AtomicType.Add, st_phase=pl.STPhase.Final, cache=pl.CachePolicy.NOT_ALLOC_CLEAN,
                )
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1)
        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0)
        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1)
        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 2)
        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
        # Drain outstanding atomic stores before releasing the task.
        pl.system.barrier(pipe=pl.PipeType.ALL)
    return logits


@pl.jit.inline(auto_scope=False)
def markov_confidence(
    hidden: pl.Tensor[[DECODE_BATCH * DSPARK_QUERY_WIDTH, D], pl.BF16],
    embedding: pl.Tensor[[DECODE_BATCH, MARKOV_RANK], pl.BF16],
    weights: pl.Tensor[[1, COMPACT_FEATURES], pl.BF16],
    out: pl.InOut[pl.Tensor[[DECODE_BATCH, DSPARK_QUERY_WIDTH], pl.FP32]],
    step: pl.Scalar[pl.INT32],
    inv_temperature: pl.Scalar[pl.FP32],
):
    with pl.spmd(COMPACT_AIV_WORKERS, name_hint="markov_confidence_vector"):
        worker = pl.tile.get_block_idx()
        hidden_step = pl.tensor.view(hidden, [DECODE_BATCH, D], offsets=[step, 0], steps=[DSPARK_QUERY_WIDTH, 1])
        out_step = pl.tensor.view(out, [DECODE_BATCH, 1], offsets=[0, step], steps=[1, 1])
        weight = pl.load(weights, [0, 0], [1, COMPACT_FEATURES], target_memory=pl.Mem.Vec)
        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 4)
        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 4)
        for block in pl.range(worker, DECODE_BATCH // COMPACT_ROWS_TILE, COMPACT_AIV_WORKERS):
            row = block * COMPACT_ROWS_TILE
            stage = pl.tile.create([COMPACT_ROWS_TILE, COMPACT_FEATURES], dtype=pl.BF16, target_memory=pl.Mem.Vec)
            stage = pl.tile.gather_row(stage, hidden_step, [0, 0], [row, 0], [COMPACT_ROWS_TILE, D])
            stage = pl.tile.gather_row(stage, embedding, [0, D], [row, 0], [COMPACT_ROWS_TILE, MARKOV_RANK])
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
            scores = pl.tile.create([COMPACT_ROWS_TILE, COMPACT_LANES_TILE], dtype=pl.FP32, target_memory=pl.Mem.Vec)
            weight_flat = pl.reshape(weight, [COMPACT_FEATURES])
            stage_flat = pl.reshape(stage, [COMPACT_ROWS_TILE * COMPACT_FEATURES])
            scores_flat = pl.reshape(scores, [COMPACT_ROWS_TILE * COMPACT_LANES_TILE])
            with pl.reg_scope():
                full = pl.reg.full_mask(lanes=COMPACT_LANES_TILE)
                one_lane = pl.reg.active_mask(1, lanes=COMPACT_LANES_TILE)
                zeros = pl.reg.broadcast(0.0, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
                ones = pl.reg.broadcast(1.0, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
                low = pl.reg.broadcast(-60.0, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
                high = pl.reg.broadcast(60.0, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
                inverse = pl.reg.broadcast(inv_temperature, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
                for part, (a0, a1, a2, a3) in pl.hardware_loop(COMPACT_FEATURES // COMPACT_LANES_TILE, init_values=(zeros, zeros, zeros, zeros)):
                    col = part * COMPACT_LANES_TILE
                    w_bf16 = pl.reg.load(weight_flat, col, lanes=COMPACT_LANES_TILE)
                    w = pl.reg.convert(w_bf16, dtype=pl.FP32)
                    x0 = pl.reg.convert(pl.reg.load(stage_flat, col, lanes=COMPACT_LANES_TILE), dtype=pl.FP32)
                    x1 = pl.reg.convert(pl.reg.load(stage_flat, COMPACT_FEATURES + col, lanes=COMPACT_LANES_TILE), dtype=pl.FP32)
                    x2 = pl.reg.convert(pl.reg.load(stage_flat, COMPACT_FEATURES * 2 + col, lanes=COMPACT_LANES_TILE), dtype=pl.FP32)
                    x3 = pl.reg.convert(pl.reg.load(stage_flat, COMPACT_FEATURES * 3 + col, lanes=COMPACT_LANES_TILE), dtype=pl.FP32)
                    up0 = pl.reg.mula(a0, w, x0, full)
                    up1 = pl.reg.mula(a1, w, x1, full)
                    up2 = pl.reg.mula(a2, w, x2, full)
                    up3 = pl.reg.mula(a3, w, x3, full)
                    sum0, sum1, sum2, sum3 = pl.yield_(up0, up1, up2, up3)
                reduced0 = pl.reg.reduce_sum(sum0, full, reassoc=True)
                reduced1 = pl.reg.reduce_sum(sum1, full, reassoc=True)
                reduced2 = pl.reg.reduce_sum(sum2, full, reassoc=True)
                reduced3 = pl.reg.reduce_sum(sum3, full, reassoc=True)
                for lane in pl.unroll(COMPACT_ROWS_TILE):
                    if lane == 0:
                        total = pl.reg.group_broadcast(reduced0, lanes=COMPACT_LANES_TILE)
                    elif lane == 1:
                        total = pl.reg.group_broadcast(reduced1, lanes=COMPACT_LANES_TILE)
                    elif lane == 2:
                        total = pl.reg.group_broadcast(reduced2, lanes=COMPACT_LANES_TILE)
                    else:
                        total = pl.reg.group_broadcast(reduced3, lanes=COMPACT_LANES_TILE)
                    scaled = pl.reg.mul(total, inverse, one_lane)
                    clamped = pl.reg.minimum(pl.reg.maximum(scaled, low, one_lane), high, one_lane)
                    exponential = pl.reg.exp(pl.reg.neg(clamped, one_lane), one_lane)
                    denom = pl.reg.add(exponential, ones, one_lane)
                    reciprocal = pl.reg.div(ones, denom, one_lane)
                    residual = pl.reg.mula(ones, pl.reg.neg(denom, one_lane), reciprocal, one_lane)
                    confidence = pl.reg.mula(reciprocal, reciprocal, residual, one_lane)
                    _stored = pl.reg.store(scores_flat, lane * COMPACT_LANES_TILE, confidence, one_lane)
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
            live = pl.set_validshape(scores, COMPACT_ROWS_TILE, 1)
            _out_step = pl.tile.store(live, [row, 0], out_step, cache=pl.CachePolicy.NOT_ALLOC_CLEAN)
            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
            pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
    return out


@pl.jit.inline(auto_scope=False)
def philox_target(seed: pl.Scalar[pl.UINT64], sequence: pl.Scalar[pl.UINT64], total: pl.Scalar[pl.UINT32]):
    cutoff = pl.cast(COMPACT_UINT32_MAX, pl.UINT32) // total * total
    seq_low = pl.cast(sequence, pl.UINT32)
    seq_high = pl.cast(sequence >> 32, pl.UINT32)
    key_low = pl.cast(seed, pl.UINT32)
    key_high = pl.cast(seed >> 32, pl.UINT32)
    factor0 = pl.cast(0xD2511F53, pl.UINT64)
    factor1 = pl.cast(0xCD9E8D57, pl.UINT64)
    bump0 = pl.cast(0x9E3779B9, pl.UINT32)
    bump1 = pl.cast(0xBB67AE85, pl.UINT32)
    block = pl.cast(0, pl.UINT64)
    draw = cutoff
    while draw >= cutoff:
        c0 = pl.cast(block, pl.UINT32)
        c1 = pl.cast(block >> 32, pl.UINT32)
        c2 = seq_low
        c3 = seq_high
        k0 = key_low
        k1 = key_high
        for _round in pl.range(10):
            a = factor0 * pl.cast(c0, pl.UINT64)
            b = factor1 * pl.cast(c2, pl.UINT64)
            next0 = pl.cast(b >> 32, pl.UINT32) ^ c1 ^ k0
            next2 = pl.cast(a >> 32, pl.UINT32) ^ c3 ^ k1
            c1 = pl.cast(b, pl.UINT32)
            c3 = pl.cast(a, pl.UINT32)
            c0 = next0
            c2 = next2
            k0 = k0 + bump0
            k1 = k1 + bump1
        if c0 < cutoff:
            draw = c0
        elif c1 < cutoff:
            draw = c1
        elif c2 < cutoff:
            draw = c2
        else:
            draw = c3
        block = block + pl.cast(1, pl.UINT64)
    return pl.cast(draw % total, pl.UINT32)


@pl.jit.inline(auto_scope=False)
def sample_probability_tiles(
    logits: pl.Tensor[[DECODE_BATCH, COMPACT_TOPK], pl.FP32],
    temperatures: pl.Tensor[[1, DECODE_BATCH], pl.FP32],
    top_p: pl.Tensor[[1, DECODE_BATCH], pl.FP32],
    row: pl.Scalar[pl.INDEX],
):
    inverse = 1.0 / pl.read(temperatures, [0, row])
    target = pl.read(top_p, [0, row])
    x_tile = pl.load(logits, [row, 0], [1, COMPACT_TOPK], target_memory=pl.Mem.Vec)
    prob_tile = pl.tile.create([1, COMPACT_TOPK], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    log_tile = pl.tile.create([1, COMPACT_TOPK], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    normalizer = pl.tile.create([2 * COMPACT_LANES_TILE], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    search_mass = pl.tile.create([3 * COMPACT_LANES_TILE], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    cdf_tile = pl.tile.create([1, COMPACT_TOPK], dtype=pl.UINT32, target_memory=pl.Mem.Vec)
    x = pl.reshape(x_tile, [COMPACT_TOPK])
    probs = pl.reshape(prob_tile, [COMPACT_TOPK])
    logs = pl.reshape(log_tile, [COMPACT_TOPK])
    bins = pl.reshape(cdf_tile, [COMPACT_TOPK])
    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
    with pl.reg_scope():
        softmax_full = pl.reg.full_mask(lanes=COMPACT_LANES_TILE)
        softmax_minus_inf = pl.reg.broadcast(COMPACT_NEG_INF, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
        softmax_zero = pl.reg.broadcast(0.0, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
        softmax_inv = pl.reg.broadcast(inverse, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
        for softmax_group, (softmax_running,) in pl.hardware_loop(COMPACT_TOPK // COMPACT_LANES_TILE, init_values=(softmax_minus_inf,)):
            softmax_value = pl.reg.load(x, softmax_group * COMPACT_LANES_TILE, lanes=COMPACT_LANES_TILE)
            softmax_maximum = pl.reg.maximum(softmax_running, softmax_value, softmax_full)
            softmax_maxima = pl.yield_(softmax_maximum)
        softmax_max_logit = pl.reg.group_broadcast(pl.reg.reduce_max(softmax_maxima, softmax_full), lanes=COMPACT_LANES_TILE)
        for softmax_group, (softmax_running,) in pl.hardware_loop(COMPACT_TOPK // COMPACT_LANES_TILE, init_values=(softmax_zero,)):
            softmax_value = pl.reg.load(x, softmax_group * COMPACT_LANES_TILE, lanes=COMPACT_LANES_TILE)
            softmax_shifted = pl.reg.mul(pl.reg.sub(softmax_value, softmax_max_logit, softmax_full), softmax_inv, softmax_full)
            softmax_acc = pl.reg.add(softmax_running, pl.reg.exp(softmax_shifted, softmax_full), softmax_full)
            softmax_sums = pl.yield_(softmax_acc)
        softmax_lse = pl.reg.group_broadcast(pl.reg.reduce_sum(softmax_sums, softmax_full, reassoc=True), lanes=COMPACT_LANES_TILE)
        softmax_norm_offset = pl.reg.neg(pl.reg.log(softmax_lse, softmax_full), softmax_full)
        softmax_p_min = pl.reg.broadcast(COMPACT_MIN_PROBABILITY, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
        for softmax_group in pl.hardware_loop(COMPACT_TOPK // COMPACT_LANES_TILE):
            softmax_col = softmax_group * COMPACT_LANES_TILE
            softmax_value = pl.reg.load(x, softmax_col, lanes=COMPACT_LANES_TILE)
            softmax_normalized = pl.reg.mula(softmax_norm_offset, pl.reg.sub(softmax_value, softmax_max_logit, softmax_full), softmax_inv, softmax_full)
            softmax_p = pl.reg.exp(softmax_normalized, softmax_full)
            softmax_eligible = pl.reg.compare(softmax_p, softmax_p_min, softmax_full, predicate="ge")
            _written = pl.reg.store(probs, softmax_col, pl.reg.select(softmax_eligible, softmax_p, softmax_zero), softmax_full)
        _max = pl.reg.store(normalizer, 0, softmax_max_logit, softmax_full)
        _norm = pl.reg.store(normalizer, COMPACT_LANES_TILE, softmax_norm_offset, softmax_full)
    pl.system.barrier(pipe=pl.PipeType.V)
    low_bits = pl.cast(0x2F800000, pl.INT32)
    high_bits = pl.cast(COMPACT_MAX_PROBABILITY_BITS, pl.INT32)
    above_mass = pl.cast(0.0, pl.FP32)
    for _search in pl.range(COMPACT_SEARCH_ROUNDS):
        width = high_bits - low_bits
        q0_bits = pl.cast(low_bits + width // 4, pl.INT32)
        q1_bits = pl.cast(low_bits + width // 2, pl.INT32)
        q2_bits = pl.cast(high_bits - (width + 3) // 4, pl.INT32)
        with pl.reg_scope():
            search_full = pl.reg.full_mask(lanes=COMPACT_LANES_TILE)
            search_zero = pl.reg.broadcast(0.0, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
            q0 = pl.reg.interpret_cast(pl.reg.broadcast(q0_bits, lanes=COMPACT_LANES_TILE, dtype=pl.INT32), dtype=pl.FP32)
            q1 = pl.reg.interpret_cast(pl.reg.broadcast(q1_bits, lanes=COMPACT_LANES_TILE, dtype=pl.INT32), dtype=pl.FP32)
            q2 = pl.reg.interpret_cast(pl.reg.broadcast(q2_bits, lanes=COMPACT_LANES_TILE, dtype=pl.INT32), dtype=pl.FP32)
            for scan_group, (s0, s1, s2) in pl.hardware_loop(COMPACT_TOPK // COMPACT_LANES_TILE, init_values=(search_zero, search_zero, search_zero)):
                scan_p = pl.reg.load(probs, scan_group * COMPACT_LANES_TILE, lanes=COMPACT_LANES_TILE)
                keep0 = pl.reg.compare(scan_p, q0, search_full, predicate="ge")
                keep1 = pl.reg.compare(scan_p, q1, search_full, predicate="ge")
                keep2 = pl.reg.compare(scan_p, q2, search_full, predicate="ge")
                a0 = pl.reg.add(s0, pl.reg.select(keep0, scan_p, search_zero), search_full)
                a1 = pl.reg.add(s1, pl.reg.select(keep1, scan_p, search_zero), search_full)
                a2 = pl.reg.add(s2, pl.reg.select(keep2, scan_p, search_zero), search_full)
                sums0, sums1, sums2 = pl.yield_(a0, a1, a2)
            mass0 = pl.reg.group_broadcast(pl.reg.reduce_sum(sums0, search_full, reassoc=True), lanes=COMPACT_LANES_TILE)
            mass1 = pl.reg.group_broadcast(pl.reg.reduce_sum(sums1, search_full, reassoc=True), lanes=COMPACT_LANES_TILE)
            mass2 = pl.reg.group_broadcast(pl.reg.reduce_sum(sums2, search_full, reassoc=True), lanes=COMPACT_LANES_TILE)
            _mass0 = pl.reg.store(search_mass, 0, mass0, search_full)
            _mass1 = pl.reg.store(search_mass, COMPACT_LANES_TILE, mass1, search_full)
            _mass2 = pl.reg.store(search_mass, 2 * COMPACT_LANES_TILE, mass2, search_full)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.S, 1)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.S, 1)
        m0 = pl.tile.read(search_mass, [0])
        m1 = pl.tile.read(search_mass, [COMPACT_LANES_TILE])
        m2 = pl.tile.read(search_mass, [2 * COMPACT_LANES_TILE])
        if m2 >= target:
            low_bits = q2_bits
        elif m1 >= target:
            low_bits = q1_bits
            high_bits = q2_bits
            above_mass = m2
        elif m0 >= target:
            low_bits = q0_bits
            high_bits = q1_bits
            above_mass = m1
        else:
            high_bits = q0_bits
            above_mass = m0
    with pl.reg_scope():
        full = pl.reg.full_mask(lanes=COMPACT_LANES_TILE)
        minus_inf = pl.reg.broadcast(COMPACT_NEG_INF, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
        zero = pl.reg.broadcast(0.0, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
        inv = pl.reg.broadcast(inverse, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
        max_logit = pl.reg.load(normalizer, 0, lanes=COMPACT_LANES_TILE)
        norm_offset = pl.reg.load(normalizer, COMPACT_LANES_TILE, lanes=COMPACT_LANES_TILE)
        target_mass = pl.reg.broadcast(target, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
        mass_above = pl.reg.broadcast(above_mass, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
        boundary_bits = pl.reg.broadcast(low_bits, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
        boundary = pl.reg.interpret_cast(boundary_bits, dtype=pl.FP32)
        need_mass = pl.reg.sub(target_mass, mass_above, full)
        need_float = pl.reg.div(need_mass, boundary, full)
        need_cap = pl.reg.broadcast(COMPACT_TOPK, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
        quota = pl.reg.convert(pl.reg.minimum(pl.reg.maximum(need_float, zero, full), need_cap, full), dtype=pl.INT32, rounding="C", saturate=True)
        u_zero = pl.reg.broadcast(0, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
        u_one = pl.reg.broadcast(1, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
        lane = pl.reg.index_gen(0, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
        end_lane = pl.reg.broadcast(COMPACT_LANES_TILE - 1, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
        use_filter = pl.reg.compares(target_mass, 1.0, full, predicate="lt")
        no_filter = pl.reg.mask_not(use_filter)
        for group, (carry, kept) in pl.hardware_loop(COMPACT_TOPK // COMPACT_LANES_TILE, init_values=(u_zero, zero)):
            col = group * COMPACT_LANES_TILE
            p = pl.reg.load(probs, col, lanes=COMPACT_LANES_TILE)
            equal = pl.reg.compare(p, boundary, full, predicate="eq")
            strict = pl.reg.compare(p, boundary, full, predicate="gt")
            prefix = pl.reg.select(equal, u_one, u_zero)
            for power in pl.unroll(6):
                distance = 1 << power
                prev = pl.reg.maximum(pl.reg.adds(lane, pl.cast(-distance, pl.INT32), full), u_zero, full)
                shifted = pl.reg.gather_lanes(prefix, prev)
                active = pl.reg.compares(lane, pl.cast(distance, pl.INT32), full, predicate="ge")
                prefix = pl.reg.add(prefix, pl.reg.select(active, shifted, u_zero), full)
            rank = pl.reg.add(prefix, carry, full)
            tie = pl.reg.compare(rank, quota, equal, predicate="le")
            keep = pl.reg.mask_or(pl.reg.mask_or(strict, tie), no_filter)
            quantized_p = pl.reg.select(keep, p, zero)
            keep_code = pl.reg.select(keep, u_one, u_zero)
            _keep = pl.reg.store(bins, col, pl.reg.interpret_cast(keep_code, dtype=pl.UINT32), full)
            total = pl.reg.add(kept, quantized_p, full)
            next_carry = pl.reg.gather_lanes(rank, end_lane)
            _equal_count, kept_sums = pl.yield_(next_carry, total)
        kept_mass = pl.reg.group_broadcast(pl.reg.reduce_sum(kept_sums, full, reassoc=True), lanes=COMPACT_LANES_TILE)
        log_mass = pl.reg.select(use_filter, pl.reg.log(kept_mass, full), zero)
        pl.reg.mem_bar("VST_VLD")
        for group, (carry,) in pl.hardware_loop(COMPACT_TOPK // COMPACT_LANES_TILE, init_values=(u_zero,)):
            col = group * COMPACT_LANES_TILE
            value = pl.reg.load(x, col, lanes=COMPACT_LANES_TILE)
            normalized = pl.reg.mula(norm_offset, pl.reg.sub(value, max_logit, full), inv, full)
            keep_code_u = pl.reg.load(bins, col, lanes=COMPACT_LANES_TILE)
            keep_code = pl.reg.interpret_cast(keep_code_u, dtype=pl.INT32)
            keep = pl.reg.compare(keep_code, u_one, full, predicate="eq")
            log = pl.reg.select(keep, pl.reg.sub(normalized, log_mass, full), minus_inf)
            _log = pl.reg.store(logs, col, log, full)
            p = pl.reg.exp(log, full)
            scaled = pl.reg.muls(p, COMPACT_CDF_SCALE, full)
            prefix = pl.reg.convert(scaled, dtype=pl.INT32, rounding="Z", saturate=True)
            for power in pl.unroll(6):
                distance = 1 << power
                prev = pl.reg.maximum(pl.reg.adds(lane, pl.cast(-distance, pl.INT32), full), u_zero, full)
                shifted = pl.reg.gather_lanes(prefix, prev)
                active = pl.reg.compares(lane, pl.cast(distance, pl.INT32), full, predicate="ge")
                prefix = pl.reg.add(prefix, pl.reg.select(active, shifted, u_zero), full)
            cumulative = pl.reg.add(prefix, carry, full)
            _cdf = pl.reg.store(bins, col, pl.reg.interpret_cast(cumulative, dtype=pl.UINT32), full)
            _last = pl.yield_(pl.reg.gather_lanes(cumulative, end_lane))
        if COMPACT_CAPTURE_STATS:
            first_lane = pl.reg.active_mask(1, lanes=COMPACT_LANES_TILE)
            _stat_target = pl.reg.store(bins, 0, pl.reg.interpret_cast(target_mass, dtype=pl.UINT32), first_lane)
            _stat_cutoff = pl.reg.store(bins, 1 * COMPACT_LANES_TILE, pl.reg.interpret_cast(boundary, dtype=pl.UINT32), first_lane)
            _stat_mass = pl.reg.store(bins, 2 * COMPACT_LANES_TILE, pl.reg.interpret_cast(kept_mass, dtype=pl.UINT32), first_lane)
            _stat_above = pl.reg.store(bins, 3 * COMPACT_LANES_TILE, pl.reg.interpret_cast(mass_above, dtype=pl.UINT32), first_lane)
    return log_tile, cdf_tile


@pl.jit.aiv
def markov_sample_vector(
    logits: pl.Tensor[[DECODE_BATCH, COMPACT_TOPK], pl.FP32],
    temperatures: pl.Tensor[[1, DECODE_BATCH], pl.FP32],
    top_p: pl.Tensor[[1, DECODE_BATCH], pl.FP32],
    indices: pl.Tensor[[DECODE_BATCH * DSPARK_QUERY_WIDTH, COMPACT_TOPK], pl.INT32],
    offsets: pl.Tensor[[1, DECODE_BATCH], pl.INT32],
    positions: pl.Tensor[[1, DECODE_BATCH], pl.INT32],
    seeds: pl.Tensor[[1, DECODE_BATCH], pl.INT64],
    logprobs: pl.InOut[pl.Tensor[[DECODE_BATCH * DSPARK_QUERY_WIDTH, COMPACT_TOPK], pl.FP32]],
    tokens: pl.InOut[pl.Tensor[[DECODE_BATCH, DSPARK_QUERY_WIDTH], pl.INT32]],
    step: pl.Scalar[pl.INT32],
):
    row = pl.tile.get_block_idx()
    if row < DECODE_BATCH:
        log_tile, cdf_tile = sample_probability_tiles(logits, temperatures, top_p, row)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
        pl.system.set_flag(pl.PipeType.V, pl.PipeType.S, 2)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
        logprobs = pl.tile.store(log_tile, [row * DSPARK_QUERY_WIDTH + step, 0], logprobs)
        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.S, 2)
        total = pl.tile.read(cdf_tile, [0, COMPACT_TOPK - 1])
        if total > 0:
            seed = pl.cast(pl.read(seeds, [0, row]), pl.UINT64) + pl.cast(COMPACT_SEED_OFFSET, pl.UINT64)
            pos = pl.cast(pl.read(positions, [0, row]), pl.INT64)
            offset = pl.cast(pl.read(offsets, [0, row]), pl.INT64)
            sequence = pl.cast((pos + offset + (step + 1) * COMPACT_POSITION_STEP) * 3, pl.UINT64)
            target = philox_target(seed, sequence, total)
            left = 0
            right = COMPACT_TOPK - 1
            for _level in pl.range(10):
                middle = (left + right) // 2
                if pl.tile.read(cdf_tile, [0, pl.min(middle, COMPACT_TOPK - 1)]) > target:
                    right = middle
                else:
                    left = middle + 1
            token = pl.read(indices, [row * DSPARK_QUERY_WIDTH + step, left])
            value = pl.tile.create([1, COMPACT_TOKEN_TILE], dtype=pl.INT32, target_memory=pl.Mem.Vec)
            pl.tile.write(value, [0, 0], token)
            live = pl.set_validshape(value, 1, 1)
            pl.system.set_flag(pl.PipeType.S, pl.PipeType.MTE3, 0)
            pl.system.wait_flag(pl.PipeType.S, pl.PipeType.MTE3, 0)
            tokens = pl.tile.store(live, [row, step], tokens, cache=pl.CachePolicy.NOT_ALLOC_CLEAN)
    return logprobs, tokens


@pl.jit.aiv
def markov_publish_dma(
    tokens: pl.Tensor[[DECODE_BATCH, DSPARK_QUERY_WIDTH], pl.INT32],
    indices: pl.Tensor[[DECODE_BATCH, COMPACT_REQUEST_WIDTH], pl.INT32],
    logprobs: pl.Tensor[[DECODE_BATCH, COMPACT_REQUEST_WIDTH], pl.FP32],
    slots: pl.Tensor[[1, DECODE_BATCH], pl.INT32],
    stopped: pl.Tensor[[1, DECODE_BATCH], pl.INT8],
    confidence: pl.InOut[pl.Tensor[[DECODE_BATCH, DSPARK_QUERY_WIDTH], pl.FP32]],
    token_pool: pl.InOut[pl.Tensor[[COMPACT_POOL_SLOTS, DSPARK_QUERY_WIDTH], pl.INT32]],
    confidence_pool: pl.InOut[pl.Tensor[[COMPACT_POOL_SLOTS, DSPARK_QUERY_WIDTH], pl.FP32]],
    index_pool: pl.InOut[pl.Tensor[[COMPACT_POOL_SLOTS, COMPACT_REQUEST_WIDTH], pl.INT32]],
    prob_pool: pl.InOut[pl.Tensor[[COMPACT_POOL_SLOTS, COMPACT_REQUEST_WIDTH], pl.FP32]],
    host_tokens: pl.Out[pl.Tensor[[DECODE_BATCH, DSPARK_QUERY_WIDTH], pl.INT32]],
    host_confidence: pl.Out[pl.Tensor[[DECODE_BATCH, DSPARK_QUERY_WIDTH], pl.FP32]],
):
    # Acquire the producer's GM data before the scalar and DMA reads.
    pl.system.cacheinvalid()
    pl.system.fence()
    row = pl.tile.get_block_idx()
    if row < (DECODE_BATCH * DSPARK_QUERY_WIDTH + COMPACT_HOST_TILE - 1) // COMPACT_HOST_TILE:
        start = row * COMPACT_HOST_TILE
        count = pl.min(COMPACT_HOST_TILE, DECODE_BATCH * DSPARK_QUERY_WIDTH - start)
        token_flat = pl.tensor.view(tokens, [1, DECODE_BATCH * DSPARK_QUERY_WIDTH])
        score_flat = pl.tensor.view(confidence, [1, DECODE_BATCH * DSPARK_QUERY_WIDTH])
        host_token_flat = pl.tensor.view(host_tokens, [1, DECODE_BATCH * DSPARK_QUERY_WIDTH])
        host_score_flat = pl.tensor.view(host_confidence, [1, DECODE_BATCH * DSPARK_QUERY_WIDTH])
        tokens_for_host = pl.load(token_flat, [0, start], [1, COMPACT_HOST_TILE], [1, count], target_memory=pl.Mem.Vec)
        scores_for_host = pl.load(score_flat, [0, start], [1, COMPACT_HOST_TILE], [1, count], target_memory=pl.Mem.Vec)
        stops = pl.load(stopped, [0, 0], [1, 64], [1, DECODE_BATCH], target_memory=pl.Mem.Vec)
        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE3, 3)
        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.S, 1)
        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE3, 3)
        _host_tokens = pl.tile.store(tokens_for_host, [0, start], host_token_flat, cache=pl.CachePolicy.NOT_ALLOC_CLEAN)
        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.S, 1)
        for item in pl.range(count):
            req = (start + item) // DSPARK_QUERY_WIDTH
            if pl.tile.read(stops, [0, req]) != 0:
                pl.tile.write(scores_for_host, [0, item], pl.cast(0.0, pl.FP32))
        pl.system.set_flag(pl.PipeType.S, pl.PipeType.MTE3, 2)
        pl.system.wait_flag(pl.PipeType.S, pl.PipeType.MTE3, 2)
        _host_conf = pl.tile.store(scores_for_host, [0, start], host_score_flat, cache=pl.CachePolicy.NOT_ALLOC_CLEAN)
        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 4)
        pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 4)
    if row < DECODE_BATCH:
        slot = pl.read(slots, [0, row])
        stop = pl.read(stopped, [0, row])
        token_data = pl.load(tokens, [row, 0], [1, COMPACT_ITEMS_TILE], [1, DSPARK_QUERY_WIDTH], target_memory=pl.Mem.Vec)
        score_data = pl.load(confidence, [row, 0], [1, COMPACT_ITEMS_TILE], [1, DSPARK_QUERY_WIDTH], target_memory=pl.Mem.Vec)
        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE3, 0)
        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE3, 0)
        if slot > 0 and slot < COMPACT_POOL_SLOTS:
            token_pool = pl.tile.store(token_data, [slot, 0], token_pool, cache=pl.CachePolicy.NOT_ALLOC_CLEAN)
            confidence_pool = pl.tile.store(score_data, [slot, 0], confidence_pool, cache=pl.CachePolicy.NOT_ALLOC_CLEAN)
        if stop != 0:
            # The cleared tile reuses the token staging address.
            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 6)
            pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 6)
            cleared = pl.tile.full([1, COMPACT_ITEMS_TILE], pl.FP32, 0.0)
            live = pl.set_validshape(cleared, 1, DSPARK_QUERY_WIDTH)
            pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
            confidence = pl.tile.store(live, [row, 0], confidence, cache=pl.CachePolicy.NOT_ALLOC_CLEAN)
        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 5)
        pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 5)
        if slot > 0 and slot < COMPACT_POOL_SLOTS:
            row_indices = pl.load(indices, [row, 0], [1, COMPACT_REQUEST_WIDTH], target_memory=pl.Mem.Vec)
            row_logprobs = pl.load(logprobs, [row, 0], [1, COMPACT_REQUEST_WIDTH], target_memory=pl.Mem.Vec)
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE3, 1)
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE3, 1)
            prob_pool = pl.tile.store(row_logprobs, [slot, 0], prob_pool, cache=pl.CachePolicy.NOT_ALLOC_CLEAN)
            index_pool = pl.tile.store(row_indices, [slot, 0], index_pool, cache=pl.CachePolicy.NOT_ALLOC_CLEAN)
        pl.system.barrier(pipe=pl.PipeType.ALL)
    return confidence, token_pool, confidence_pool, index_pool, prob_pool, host_tokens, host_confidence


@pl.jit.extern(core_type="aiv", source=SAMPLING_KERNEL_DIR / "markov_topk.cpp", include_dirs=SAMPLING_INCLUDES)
def markov_topk(
    logits: pl.Tensor[[DECODE_BATCH * DSPARK_QUERY_WIDTH, VOCAB], pl.FP32],
    values: pl.InOut[pl.Tensor[[DECODE_BATCH, COMPACT_TOPK], pl.FP32]],
    indices: pl.InOut[pl.Tensor[[DECODE_BATCH * DSPARK_QUERY_WIDTH, COMPACT_TOPK], pl.INT32]],
    step: pl.Scalar[pl.INT64],
):
    ...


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
    """Run the Markov recurrence on the prepared per-request controls and pool slots."""
    logprobs = pl.create_tensor([DECODE_BATCH * DSPARK_QUERY_WIDTH, COMPACT_TOPK], dtype=pl.FP32)
    indices = pl.create_tensor([DECODE_BATCH * DSPARK_QUERY_WIDTH, COMPACT_TOPK], dtype=pl.INT32)
    # No mapped CPU outputs in the fused model; these are device mirrors.
    host_tokens = pl.create_tensor([DECODE_BATCH, DSPARK_QUERY_WIDTH], dtype=pl.INT32)
    host_confidence = pl.create_tensor([DECODE_BATCH, DSPARK_QUERY_WIDTH], dtype=pl.FP32)
    with pl.scope():
        initial_view = pl.reshape(initial, [1, DECODE_BATCH])
        temperature_view = pl.reshape(temperatures, [1, DECODE_BATCH])
        top_p_view = pl.reshape(top_ps, [1, DECODE_BATCH])
        seed_view = pl.reshape(seeds, [1, DECODE_BATCH])
        position_view = pl.reshape(positions, [1, DECODE_BATCH])
        offset_view = pl.reshape(offsets, [1, DECODE_BATCH])
        slot_view = pl.reshape(slots, [1, DECODE_BATCH])
        stopped_view = pl.reshape(stopped, [1, DECODE_BATCH])
        embedding = pl.create_tensor([DECODE_BATCH, MARKOV_RANK], dtype=pl.BF16)
        values = pl.create_tensor([DECODE_BATCH, COMPACT_TOPK], dtype=pl.FP32)
        for step in pl.range(DSPARK_QUERY_WIDTH):
            embedding = markov_gather(initial_view, draft_ids, w1, embedding, step)
            logits = markov_w2(embedding, w2, logits, step)
            confidence = markov_confidence(hidden, embedding, confidence_weight, confidence, step, 1.0)
            topk_step = pl.cast(step, pl.INT64)
            with pl.spmd(DECODE_BATCH, name_hint="markov_native_topk"):
                markov_topk(logits, values, indices, topk_step)
            with pl.spmd(COMPACT_AIV_WORKERS, name_hint="markov_sample"):
                logprobs, draft_ids = markov_sample_vector(
                    values, temperature_view, top_p_view, indices, offset_view, position_view, seed_view,
                    logprobs, draft_ids, step,
                )
        pool_indices = pl.reshape(indices, [DECODE_BATCH, DSPARK_QUERY_WIDTH * COMPACT_TOPK])
        pool_logprobs = pl.reshape(logprobs, [DECODE_BATCH, DSPARK_QUERY_WIDTH * COMPACT_TOPK])
        token_pool_view = pl.reshape(token_pool, [COMPACT_POOL_SLOTS, DSPARK_QUERY_WIDTH])
        confidence_pool_view = pl.reshape(confidence_pool, [COMPACT_POOL_SLOTS, DSPARK_QUERY_WIDTH])
        index_pool_view = pl.reshape(index_pool, [COMPACT_POOL_SLOTS, DSPARK_QUERY_WIDTH * COMPACT_TOPK])
        prob_pool_view = pl.reshape(prob_pool, [COMPACT_POOL_SLOTS, DSPARK_QUERY_WIDTH * COMPACT_TOPK])
        with pl.spmd(COMPACT_AIV_WORKERS, name_hint="markov_publish"):
            _conf, _token_pool, _confidence_pool, _index_pool, _prob_pool, _host_tokens, _host_confidence = markov_publish_dma(
                draft_ids, pool_indices, pool_logprobs, slot_view, stopped_view, confidence,
                token_pool_view, confidence_pool_view, index_pool_view, prob_pool_view,
                host_tokens, host_confidence,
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
    with pl.spmd(pl.min(DECODE_BATCH * DSPARK_QUERY_WIDTH, 64), name_hint="compact_pad_hidden"):
        worker = pl.tile.get_block_idx()
        if not copy_live and worker == 0 and live_rows > 0:
            anchor = pl.load(hidden, [0, 0], [1, 32], target_memory=pl.Mem.Vec)
            hidden = pl.store(anchor, [0, 0], hidden)
        for row in pl.range(worker, DECODE_BATCH * DSPARK_QUERY_WIDTH, pl.min(DECODE_BATCH * DSPARK_QUERY_WIDTH, 64)):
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


def build_proposal_specs():
    """Exercise the Markov recurrence with a dominant successor and permuted pool slots."""
    from golden import TensorSpec

    batch = DECODE_BATCH
    proposals = DSPARK_QUERY_WIDTH
    anchors = torch.arange(batch, dtype=torch.int32) * (proposals + 1)
    w1 = torch.zeros(VOCAB, MARKOV_RANK, dtype=torch.bfloat16)
    w2 = torch.zeros_like(w1)
    # Each previous token selects a different coordinate and a dominant successor.
    for request in range(batch):
        for step in range(proposals):
            token = int(anchors[request]) + step
            w1[token, token] = 16
            w2[token + 1, token] = 16
    indices = torch.arange(COMPACT_TOPK, dtype=torch.int32).repeat(COMPACT_POOL_ROWS, 1)
    indices[:, 0] = VOCAB - 1
    probs = torch.full((COMPACT_POOL_ROWS, COMPACT_TOPK), -torch.inf)
    probs[:, 0] = 0
    return [
        TensorSpec("hidden", [batch * proposals, D], torch.bfloat16),
        TensorSpec("initial", [batch], torch.int32, anchors),
        TensorSpec("positions", [batch], torch.int32, 2),
        TensorSpec("w1", list(w1.shape), torch.bfloat16, w1),
        TensorSpec("w2", list(w2.shape), torch.bfloat16, w2),
        TensorSpec("confidence_weight", [1, D + MARKOV_RANK], torch.bfloat16),
        TensorSpec("temperatures", [batch], torch.float32, 0.7),
        TensorSpec("top_ps", [batch], torch.float32, 0.95),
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
    """Validate recurrence, pool placement, selected-token probabilities and padding."""
    anchors = tensors["initial"]
    expected = (anchors[:, None] + torch.arange(1, DSPARK_QUERY_WIDTH + 1)).int()
    torch.testing.assert_close(tensors["draft_ids"], expected, rtol=0, atol=0)
    torch.testing.assert_close(tensors["confidence"], torch.full_like(tensors["confidence"], 0.5), rtol=0, atol=1e-6)
    slots = tensors["slots"].long()
    rows = (slots[:, None] * DSPARK_QUERY_WIDTH + torch.arange(DSPARK_QUERY_WIDTH)).flatten()
    torch.testing.assert_close(tensors["token_pool"][rows], expected.flatten(), rtol=0, atol=0)
    torch.testing.assert_close(tensors["confidence_pool"][rows], tensors["confidence"].flatten(), rtol=0, atol=0)
    indices = tensors["index_pool"][rows]
    logprobs = tensors["prob_pool"][rows]
    matches = indices == expected.flatten()[:, None]
    if not (matches.sum(1) == 1).all():
        raise AssertionError("Every successor must occur exactly once in its TopK")
    if not ((indices >= 0) & (indices < VOCAB)).all():
        raise AssertionError("Pool contains an invalid vocabulary ID")
    torch.testing.assert_close(logprobs.exp().sum(1), torch.ones(len(rows)), rtol=0, atol=1e-5)
    torch.testing.assert_close(logprobs[matches], torch.zeros(len(rows)), rtol=0, atol=1e-5)
    if not (tensors["token_pool"][:DSPARK_QUERY_WIDTH] == VOCAB - 1).all():
        raise AssertionError("Padding slot was modified")
    print("[MARKOV] Validated recurrence and compact proposal pool.")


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
