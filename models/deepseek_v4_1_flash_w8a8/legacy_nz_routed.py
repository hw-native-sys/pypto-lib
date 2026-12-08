# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import pypto.language as pl

from config import FLASH as M, TP_SIZE
from gemm import EXPERT_K_TILE, EXPERT_N_TILE, gemm_int8_tiled_nz
from legacy_nz_gemm import expert_down, expert_swiglu
from legacy_nz_prefill import (
    PREFILL_FUSED_MAX_ROWS, PREFILL_WIDE_GATE_CHUNK, _prefill_expert_single_tile, prefill_expert_compute,
    prefill_expert_tile_dispatch, prefill_wide_routed_activation,
)


D = M.hidden_size
MOE_INTER = M.moe_intermediate_size
SWIGLU_LIMIT = M.swiglu_limit
EXPERT_ROWS_DYN = pl.dynamic("A3_EXPERT_ROWS_DYN")
# These tile choices describe the NZ fallback used by the TP2/TP4 packed graphs.
PREFILL_ROUTED_DOWN_ROW_TILE = 128
PREFILL_ROUTED_GATE_ROW_TILE = 128
PREFILL_ROUTED_GATE_N_TILE = 64
PREFILL_PAIRED_MAX_ROWS = 192
PREFILL_PAIRED_TAIL = PREFILL_PAIRED_MAX_ROWS - PREFILL_FUSED_MAX_ROWS
PREFILL_WIDE_GATE_MIN_ROWS = 4096


@pl.jit.inline(auto_scope=False)
def expert_routed_compute(
    source: pl.Tensor[[EXPERT_ROWS_DYN, D], pl.INT8],
    source_scale: pl.Tensor[[EXPERT_ROWS_DYN, 1], pl.FP32],
    route_weights: pl.Tensor[[1, EXPERT_ROWS_DYN], pl.FP32],
    w1: pl.Tensor,
    scale1: pl.Tensor[[1, MOE_INTER], pl.FP32],
    w3: pl.Tensor,
    scale3: pl.Tensor[[1, MOE_INTER], pl.FP32],
    w2: pl.Tensor,
    scale2: pl.Tensor[[1, D], pl.FP32],
    output: pl.Tensor[[EXPERT_ROWS_DYN, D], pl.BF16],
    count: pl.Scalar[pl.INT32],
    prefill: pl.constexpr,
):
    """Apply a routed W8A8 expert with route weighting before hidden quantization."""
    if prefill and count <= PREFILL_FUSED_MAX_ROWS:
        prefill_expert_compute(
            source, source_scale, route_weights, w1, scale1, w3, scale3, w2, scale2,
            output, count, True,
        )
    elif prefill and count <= PREFILL_PAIRED_MAX_ROWS:
        # Each tile owns whole rows through gate/up, quantization, and down.
        # Keep the smaller tail aligned for Cube and store only its live rows.
        for tile in pl.parallel((count + PREFILL_FUSED_MAX_ROWS - 1) // PREFILL_FUSED_MAX_ROWS):
            begin = tile * PREFILL_FUSED_MAX_ROWS
            live = pl.min(PREFILL_FUSED_MAX_ROWS, count - begin)
            padded = (live + 15) // 16 * 16
            prefill_expert_tile_dispatch(
                pl.slice(source, [padded, D], [begin, 0]),
                pl.slice(source_scale, [padded, 1], [begin, 0]),
                pl.slice(route_weights, [1, padded], [0, begin]),
                w1, scale1, w3, scale3, w2, scale2,
                pl.slice(output, [padded, D], [begin, 0]), live, True, PREFILL_PAIRED_TAIL,
            )
    elif prefill and count >= PREFILL_WIDE_GATE_MIN_ROWS:
        # Each parallel chunk owns its accumulator, quantized rows and scales
        # until its down projection finishes, including the partial last chunk.
        chunks = (count + PREFILL_WIDE_GATE_CHUNK - 1) // PREFILL_WIDE_GATE_CHUNK
        # Balance on Cube row-tile boundaries so a chunk boundary plus one row
        # does not issue a separate gate, quantization and down for just that row.
        tiles = (count + PREFILL_FUSED_MAX_ROWS - 1) // PREFILL_FUSED_MAX_ROWS
        for chunk in pl.parallel(chunks):
            begin = (chunk * tiles // chunks) * PREFILL_FUSED_MAX_ROWS
            end = pl.min(count, ((chunk + 1) * tiles // chunks) * PREFILL_FUSED_MAX_ROWS)
            active_rows = end - begin
            chunk_rows = (active_rows + 15) // 16 * 16
            chunk_x = pl.slice(source, [chunk_rows, D], [begin, 0])
            chunk_scale = pl.slice(source_scale, [chunk_rows, 1], [begin, 0])
            chunk_route = pl.slice(route_weights, [1, chunk_rows], [0, begin])
            chunk_dest = pl.slice(output, [chunk_rows, D], [begin, 0])
            # Retire each chunk's gate accumulators and quantized activation
            # after its consumers finish. A full EP wave can route many such
            # chunks to one receiver while the surrounding MoE scope is open.
            with pl.scope():
                payload, scale = prefill_wide_routed_activation(
                    chunk_x, chunk_scale, chunk_route, w1, scale1, w3, scale3, active_rows,
                )
                gemm_int8_tiled_nz(
                    payload, scale, w2, scale2, chunk_dest, active_rows, MOE_INTER, D,
                    "routed_down", 128, 256, PREFILL_ROUTED_DOWN_ROW_TILE,
                )
    elif not prefill and TP_SIZE == 4 and count > 1 and count <= 16:
        _prefill_expert_single_tile(
            source, source_scale, route_weights, w1, scale1, w3, scale3, w2, scale2,
            output, pl.cast(count, pl.INDEX), 16, True,
        )
    else:
        capacity = pl.max(16, (count + 15) // 16 * 16)
        hidden = pl.create_tensor([capacity, MOE_INTER], dtype=pl.BF16)
        expert_swiglu(
            source, source_scale, w1, scale1, w3, scale3, route_weights, hidden, count,
            D, MOE_INTER, EXPERT_N_TILE, EXPERT_K_TILE, SWIGLU_LIMIT, True, "routed_swiglu", False, prefill,
            PREFILL_ROUTED_GATE_ROW_TILE, PREFILL_ROUTED_GATE_N_TILE,
        )
        expert_down(
            hidden, w2, scale2, output, count, MOE_INTER, D, "routed_down", False, prefill, PREFILL_ROUTED_DOWN_ROW_TILE,
        )
    return output
