# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Compute the next pre-mix, the current post-mix and the residual transport matrix."""

import pypto.language as pl
import torch
from golden import TensorSpec

from models.deepseek_v4_1_flash_dsl.config import HC_EPS, HIDDEN, RMS_EPS, SINKHORN_STEPS, STREAMS

# Model constants.
WIDTH = STREAMS * HIDDEN
GATES = 2 * STREAMS + STREAMS * STREAMS

# Tiling.
WIDTH_TILE = 256
PAD_TILE = 8


@pl.jit
def hc_mix(
    residual: pl.Tensor[[STREAMS, HIDDEN], pl.BF16],
    projection: pl.Tensor[[GATES, WIDTH], pl.FP32],
    scale: pl.Tensor[[3], pl.FP32],
    bias: pl.Tensor[[1, GATES], pl.FP32],
    pre: pl.Out[pl.Tensor[[STREAMS], pl.FP32]],
    post: pl.Out[pl.Tensor[[STREAMS], pl.FP32]],
    mix: pl.Out[pl.Tensor[[STREAMS, STREAMS], pl.FP32]],
):
    flat = pl.reshape(residual, [1, WIDTH])
    raw = pl.create_tensor([1, GATES], dtype=pl.FP32)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="hc_project"):
        products = pl.full([GATES, WIDTH_TILE], dtype=pl.FP32, value=0.0)
        squares = pl.full([1, WIDTH_TILE], dtype=pl.FP32, value=0.0)
        for col in pl.range(0, WIDTH, WIDTH_TILE):
            x = pl.cast(flat[:, col : col + WIDTH_TILE], pl.FP32)
            w = projection[:, col : col + WIDTH_TILE]
            products = pl.add(products, pl.col_expand_mul(w, x))
            squares = pl.add(squares, pl.mul(x, x))
        repeated = pl.col_expand(products, squares)
        mean_square = pl.mul(pl.row_sum(repeated), 1.0 / WIDTH)
        inverse = pl.rsqrt(pl.add(mean_square, RMS_EPS), high_precision=True)
        logits = pl.mul(pl.row_sum(products), inverse)
        raw[:, :] = pl.reshape(logits, [1, GATES])

    with pl.at(level=pl.Level.CORE_GROUP, name_hint="hc_gates"):
        gates = pl.tile.create([1, PAD_TILE], dtype=pl.FP32, target_memory=pl.Mem.Vec)
        for group in pl.range(2):
            factor = pl.read(scale, [group])
            for stream in pl.range(STREAMS):
                index = group * STREAMS + stream
                logit = pl.read(raw, [0, index]) * factor + pl.read(bias, [0, index])
                pl.tile.write(gates, [0, index], logit)
        sigmoid = pl.recip(pl.add(pl.exp(pl.neg(gates)), 1.0))
        for stream in pl.range(STREAMS):
            pl.write(pre, [stream], pl.tile.read(sigmoid, [0, stream]) + HC_EPS)
            pl.write(post, [stream], pl.tile.read(sigmoid, [0, STREAMS + stream]) * 2.0)

    with pl.at(level=pl.Level.CORE_GROUP, name_hint="hc_sinkhorn"):
        # The A5 reduction tile has eight lanes. Exclude padding from both axes.
        matrix = pl.tile.full([PAD_TILE, PAD_TILE], dtype=pl.FP32, value=-1e30)
        mask = pl.tile.full([PAD_TILE, PAD_TILE], dtype=pl.FP32, value=0.0)
        factor = pl.read(scale, [2])
        for src in pl.range(STREAMS):
            for dst in pl.range(STREAMS):
                index = 2 * STREAMS + src * STREAMS + dst
                logit = pl.read(raw, [0, index]) * factor + pl.read(bias, [0, index])
                pl.tile.write(matrix, [src, dst], logit)
                pl.tile.write(mask, [src, dst], 1.0)
        scratch = pl.tile.create([PAD_TILE, PAD_TILE], dtype=pl.FP32, target_memory=pl.Mem.Vec)
        exp = pl.exp(pl.row_expand_sub(matrix, pl.row_max(matrix, scratch)))
        rows = pl.mul(pl.add(pl.row_expand_div(exp, pl.row_sum(exp, scratch)), HC_EPS), mask)
        state = pl.col_expand_div(rows, pl.add(pl.col_sum(rows), HC_EPS))
        for step in pl.range(1, SINKHORN_STEPS):
            balanced = pl.row_expand_div(state, pl.add(pl.row_sum(state, scratch), HC_EPS))
            state = pl.col_expand_div(balanced, pl.add(pl.col_sum(balanced), HC_EPS))
        for src in pl.range(STREAMS):
            for dst in pl.range(STREAMS):
                pl.write(mix, [src, dst], pl.tile.read(state, [src, dst]))
    return pre, post, mix


def golden_mix(tensors: dict[str, torch.Tensor]) -> None:
    flat = tensors["residual"].flatten().float()
    projected = torch.nn.functional.linear(flat, tensors["projection"])
    projected *= torch.rsqrt(flat.square().mean() + RMS_EPS)
    scale = tensors["scale"].repeat_interleave(torch.tensor([STREAMS, STREAMS, STREAMS**2]))
    gates = projected * scale + tensors["bias"][0]
    tensors["pre"].copy_(torch.sigmoid(gates[:STREAMS]) + HC_EPS)
    tensors["post"].copy_(2 * torch.sigmoid(gates[STREAMS : 2 * STREAMS]))
    logits = gates[2 * STREAMS :].reshape(STREAMS, STREAMS)
    state = torch.softmax(logits, dim=1) + HC_EPS
    for step in range(SINKHORN_STEPS):
        if step:
            state = state / (state.sum(1, keepdim=True) + HC_EPS)
        state = state / (state.sum(0, keepdim=True) + HC_EPS)
    tensors["mix"].copy_(state)


def build_specs() -> list[TensorSpec]:
    generator = torch.Generator().manual_seed(41)
    residual = torch.randn(STREAMS, HIDDEN, generator=generator)
    bias = torch.randn(1, GATES, generator=generator)

    def make_projection():
        return torch.randn(GATES, WIDTH, generator=generator) * WIDTH ** -0.5

    return [
        TensorSpec("residual", [STREAMS, HIDDEN], torch.bfloat16, init_value=residual),
        TensorSpec("projection", [GATES, WIDTH], torch.float32, init_value=make_projection),
        TensorSpec("scale", [3], torch.float32, init_value=torch.tensor([0.25, 0.75, 1.5])),
        TensorSpec("bias", [1, GATES], torch.float32, init_value=bias),
        TensorSpec("pre", [STREAMS], torch.float32),
        TensorSpec("post", [STREAMS], torch.float32),
        TensorSpec("mix", [STREAMS, STREAMS], torch.float32),
    ]


if __name__ == "__main__":
    from validation import operator_parser, run_operator

    args = operator_parser(__doc__).parse_args()
    run_operator(args, hc_mix, golden_mix, [("HC mixes", build_specs())], rtol=1e-4, atol=1e-5)
