# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Token-embedding lookup, HC input packing and cache lengths for DeepSeek-V4.1 Flash."""

import pypto.language as pl

from config import FLASH as M, T_DYN


# model config
D = M.hidden_size
HC_MULT = M.hc_mult


TOKEN_DYN = T_DYN
VOCAB_DYN = pl.dynamic("PACK_X_HC_VOCAB_DYN")
SOURCE_ROWS = pl.dynamic("PACK_SOURCE_ROWS")
ROW_WIDTH = pl.dynamic("PACK_ROW_WIDTH")

HIDDEN_TILE = 512
LENGTH_TILE = 128
SPMD_BLOCKS = 48

assert D % HIDDEN_TILE == 0


@pl.jit.inline(auto_scope=False)
def prepare_compressed_lens(
    position_ids: pl.Tensor[[TOKEN_DYN], pl.INT32],
    lengths: pl.Tensor[[TOKEN_DYN], pl.INT32],
    compression_shift: pl.constexpr,
):
    """Derive visible C1A (shift 0) or C2A (shift 1) lengths; position -1 gives zero."""
    rows = pl.tensor.dim(position_ids, 0)
    positions_row = pl.reshape(position_ids, [1, rows])
    lengths_row = pl.reshape(lengths, [1, rows])
    for row in pl.parallel(0, rows, LENGTH_TILE):
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="prepare_compressed_lens"):
            active = pl.min(LENGTH_TILE, rows - row)
            positions = pl.load(positions_row, [0, row], [1, LENGTH_TILE], valid_shape=[1, active])
            visible = pl.add(positions, 1)
            compressed = pl.shrs(visible, compression_shift)
            pl.store(compressed, [0, row], lengths_row)
    return lengths


@pl.jit.inline
def gather_rows(
    source: pl.Tensor[[SOURCE_ROWS, ROW_WIDTH], pl.FP32],
    row_ids: pl.Tensor[[TOKEN_DYN], pl.INT32],
    output: pl.Tensor[[TOKEN_DYN, ROW_WIDTH], pl.FP32],
    source_ready: pl.Scalar[pl.TASK_ID],
    column_tile: pl.constexpr = HIDDEN_TILE,
    refresh_row_ids: pl.constexpr = False,
):
    """Gather rows after source_ready; negative IDs produce zero padding."""
    rows = pl.tensor.dim(output, 0)
    width = pl.tensor.dim(output, 1)
    with pl.spmd(SPMD_BLOCKS, name_hint="gather_rows", deps=[source_ready]):
        if refresh_row_ids:
            pl.system.cacheinvalid()
        worker = pl.tile.get_block_idx()
        for row in pl.range(worker, rows, SPMD_BLOCKS):
            source_row = pl.cast(pl.read(row_ids, [row]), pl.INDEX)
            for col in pl.range(0, width, column_tile):
                active = pl.min(column_tile, width - col)
                if source_row >= 0:
                    value = pl.load(source, [source_row, col], [1, column_tile], valid_shape=[1, active])
                    pl.store(value, [row, col], output)
                else:
                    empty = pl.tile.full([1, column_tile], dtype=pl.FP32, value=0.0)
                    pl.store(pl.set_validshape(empty, 1, active), [row, col], output)
    return output


@pl.jit.inline
def pack_x_hc(
    input_ids: pl.Tensor[[TOKEN_DYN], pl.INT64],
    embed_weight: pl.Tensor[[VOCAB_DYN, D], pl.BF16],
    x_hc: pl.Tensor[[TOKEN_DYN, HC_MULT, D], pl.FP32],
    hidden_tile: pl.constexpr = HIDDEN_TILE,
    full_grid: pl.constexpr = False,
) -> pl.Tensor[[TOKEN_DYN, HC_MULT, D], pl.FP32]:
    """Look up token embeddings and replicate them across the HC lanes."""
    token_count = pl.tensor.dim(input_ids, 0)
    vocab_rows = pl.tensor.dim(embed_weight, 0)
    x_hc_flat = pl.reshape(x_hc, [token_count * HC_MULT, D])
    work_items = token_count * (D // hidden_tile)
    workers = pl.system.available_aiv_count()
    if not full_grid:
        workers = pl.cast(pl.max(1, pl.min(work_items, workers)), pl.INT32)
    for block in pl.spmd(workers, name_hint="pack_x_hc"):
        for work_idx in pl.range(block, work_items, pl.tile.get_block_num()):
            token_idx = work_idx // (D // hidden_tile)
            hidden_offset = (work_idx % (D // hidden_tile)) * hidden_tile
            token_id = pl.tensor.read(input_ids, [token_idx])
            safe_token_id = pl.max(pl.min(token_id, vocab_rows - 1), 0)
            token_row = pl.cast(safe_token_id, target_type=pl.INDEX)
            hidden_chunk = pl.cast(
                embed_weight[
                    token_row : token_row + 1,
                    hidden_offset : hidden_offset + hidden_tile,
                ],
                target_type=pl.FP32,
            )
            for hc_idx in pl.range(HC_MULT):
                x_hc_row = token_idx * HC_MULT + hc_idx
                x_hc_flat[
                    x_hc_row : x_hc_row + 1,
                    hidden_offset : hidden_offset + hidden_tile,
                ] = hidden_chunk
    return x_hc
