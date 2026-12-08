# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
import pypto.language as pl

ROW_TILE = 16
N_TILE = 512
K_TILE = 128
ROPE_DIM = 64
ROPE_OFFSET = 448
ROPE_ROWS = 2


@pl.jit.inline(auto_scope=False)
def project_qb_two_rows(
    payload: pl.Tensor, activation_scale: pl.Tensor, weight: pl.Tensor, weight_scale: pl.Tensor,
    output: pl.Tensor, rope_cos: pl.Tensor, rope_sin: pl.Tensor,
    width: pl.constexpr, heads: pl.constexpr,
):
    row = 0
    valid_rows = 2
    workers = pl.min(heads, pl.system.available_cluster_count())
    with pl.spmd(workers, name_hint="proj_q_b_decode_wide_two"):
        worker = pl.tile.get_block_idx()
        for head in pl.range(worker, heads, pl.tile.get_block_num()):
            col = head * N_TILE
            seed = pl.tile.create([ROW_TILE, N_TILE], dtype=pl.INT32,
                                  target_memory=pl.MemorySpace.Acc, compact=True)
            acc = pl.set_validshape(seed, valid_rows, N_TILE)
            for k0 in pl.pipeline(0, width, K_TILE, stage=2):
                x = pl.load(payload, [0, k0], [ROW_TILE, K_TILE], valid_shape=[valid_rows, K_TILE])
                w = pl.load(weight, [k0, col], [K_TILE, N_TILE], target_memory=pl.MemorySpace.Mat)
                acc = pl.matmul_acc(acc, x, w, init_cond=(k0 == 0))
            a_scale = pl.load(activation_scale, [0, 0], [ROW_TILE, 1], valid_shape=[valid_rows, 1])
            w_scale = pl.load(weight_scale, [0, col], [1, N_TILE])
            value = pl.row_expand_mul(pl.cast(acc, pl.FP32), a_scale)
            value = pl.col_expand_mul(value, w_scale)
            bf16 = pl.cast(value, pl.BF16, mode="rint")
            rope_value = pl.set_validshape(bf16, ROPE_ROWS, N_TILE)
            tail_bf16 = pl.tile.slice(
                rope_value, [ROPE_ROWS, ROPE_DIM], [0, ROPE_OFFSET],
            )
            tail = pl.cast(tail_bf16, pl.FP32)
            even = pl.tile.gather_mask(tail, mask_pattern=pl.tile.MaskPattern.P0101)
            odd = pl.tile.gather_mask(tail, mask_pattern=pl.tile.MaskPattern.P1010)
            cosine = pl.load(
                rope_cos, [row, 0], [ROPE_ROWS, ROPE_DIM // 2],
                valid_shape=[valid_rows, ROPE_DIM // 2],
            )
            sine = pl.load(
                rope_sin, [row, 0], [ROPE_ROWS, ROPE_DIM // 2],
                valid_shape=[valid_rows, ROPE_DIM // 2],
            )
            cosine = pl.set_validshape(
                pl.fillpad(cosine, pad_value=pl.PadValue.zero),
                ROPE_ROWS, ROPE_DIM // 2,
            )
            sine = pl.set_validshape(
                pl.fillpad(sine, pad_value=pl.PadValue.zero),
                ROPE_ROWS, ROPE_DIM // 2,
            )
            real = pl.sub(pl.mul(even, cosine), pl.mul(odd, sine))
            imag = pl.add(pl.mul(even, sine), pl.mul(odd, cosine))
            real_lanes = pl.tile.full([ROPE_ROWS, ROPE_DIM], dtype=pl.FP32, value=0.0)
            real_lanes = pl.tile.scatter_mask(
                real_lanes, real, mask_pattern=pl.tile.MaskPattern.P0101,
            )
            imag_lanes = pl.tile.full([ROPE_ROWS, ROPE_DIM], dtype=pl.FP32, value=0.0)
            imag_lanes = pl.tile.scatter_mask(
                imag_lanes, imag, mask_pattern=pl.tile.MaskPattern.P1010,
            )
            real_bits = pl.reinterpret_view(real_lanes, pl.INT16)
            imag_bits = pl.reinterpret_view(imag_lanes, pl.INT16)
            rotated = pl.reinterpret_view(pl.or_(real_bits, imag_bits), pl.FP32)
            rotated = pl.cast(rotated, pl.BF16, mode="rint")
            prefix = pl.tile.slice(
                rope_value, [ROPE_ROWS, ROPE_OFFSET], [0, 0],
                valid_shape=[valid_rows, ROPE_OFFSET],
            )
            rotated = pl.tile.slice(
                rotated, [ROPE_ROWS, ROPE_DIM], [0, 0],
                valid_shape=[valid_rows, ROPE_DIM],
            )
            output = pl.store(
                prefix, [row, col], output,
            )
            output = pl.store(
                rotated, [row, col + ROPE_OFFSET], output,
            )
    return output
