# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Single-token sliding-window attention on post-RoPE queries and shared, decoded KV rows."""

import pypto.language as pl
import torch
from golden import ScalarSpec, TensorSpec, ratio_allclose

from models.deepseek_v4_1_flash_dsl.config import HEAD_DIM, HEADS, WINDOW

# Model constants.
SCALE = HEAD_DIM ** -0.5

# Tiling.
HEAD_TILE = 16
DIM_TILE = 128


@pl.jit
def decode_swa(
    query: pl.Tensor[[HEADS, HEAD_DIM], pl.BF16],
    current: pl.Tensor[[1, HEAD_DIM], pl.BF16],
    sink: pl.Tensor[[1, HEADS], pl.FP32],
    position: pl.Scalar[pl.INT32],
    cache: pl.InOut[pl.Tensor[[WINDOW, HEAD_DIM], pl.BF16]],
    context: pl.Out[pl.Tensor[[HEADS, HEAD_DIM], pl.FP32]],
):
    pos = pl.cast(position, pl.INDEX)
    slot = pos % WINDOW
    valid = pl.min(pos + 1, WINDOW)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="swa_write"):
        cache[slot : slot + 1, :] = current[:, :]

    logits = pl.create_tensor([HEADS, WINDOW], dtype=pl.FP32)
    for h in pl.parallel(0, HEADS, HEAD_TILE):
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="swa_qk"):
            q = query[h : h + HEAD_TILE, :DIM_TILE]
            k = cache[:, :DIM_TILE]
            dot = pl.matmul(q, k, b_trans=True, out_dtype=pl.FP32)
            for d in pl.range(DIM_TILE, HEAD_DIM, DIM_TILE):
                q_part = query[h : h + HEAD_TILE, d : d + DIM_TILE]
                k_part = cache[:, d : d + DIM_TILE]
                dot = pl.matmul_acc(dot, q_part, k_part, b_trans=True)
            logits[h : h + HEAD_TILE, :] = dot

    # Keep the sink out of the value product. It contributes only to the denominator.
    weights = pl.create_tensor([HEADS, WINDOW], dtype=pl.BF16)
    inverse = pl.create_tensor([1, HEADS], dtype=pl.FP32)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="swa_softmax"):
        scores = pl.mul(logits[:, :], SCALE)
        visible = pl.set_validshape(scores, HEADS, valid)
        masked = pl.fillpad(visible, pad_value=pl.PadValue.min)
        padded = pl.set_validshape(masked, HEADS, WINDOW)
        peak = pl.reshape(pl.row_max(padded), [1, HEADS])
        bias = sink[:, :]
        maximum = pl.maximum(peak, bias)
        shifted = pl.row_expand_sub(padded, pl.reshape(maximum, [HEADS, 1]))
        exp_scores = pl.exp(shifted)
        mass = pl.reshape(pl.row_sum(exp_scores), [1, HEADS])
        denominator = pl.add(mass, pl.exp(pl.sub(bias, maximum)))
        weights[:, :] = pl.cast(exp_scores, pl.BF16, mode="rint")
        inverse[:, :] = pl.recip(denominator, high_precision=True)

    numerator = pl.create_tensor([HEADS, HEAD_DIM], dtype=pl.FP32)
    for d in pl.parallel(0, HEAD_DIM, DIM_TILE):
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="swa_pv"):
            values = cache[:, d : d + DIM_TILE]
            numerator[:, d : d + DIM_TILE] = pl.matmul(weights[:, :], values, out_dtype=pl.FP32)
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="swa_normalize"):
            block = numerator[:, d : d + DIM_TILE]
            factor = pl.reshape(inverse[:, :], [HEADS, 1])
            context[:, d : d + DIM_TILE] = pl.row_expand_mul(block, factor)
    return cache, context


def golden_swa(tensors: dict[str, torch.Tensor]) -> None:
    position = int(tensors["position"])
    cache = tensors["cache"]
    cache[position % WINDOW].copy_(tensors["current"][0])
    kv = cache[: min(position + 1, WINDOW)].float()
    scores = tensors["query"].float() @ kv.T * SCALE
    logits = torch.cat((scores, tensors["sink"].T), dim=1)
    probabilities = torch.softmax(logits, dim=1)
    tensors["context"].copy_(probabilities[:, :-1] @ kv)


def build_specs(position: int, cache: torch.Tensor | None = None) -> list[TensorSpec | ScalarSpec]:
    generator = torch.Generator().manual_seed(41 + position)

    def random_rows(rows):
        return torch.randn(rows, HEAD_DIM, generator=generator, dtype=torch.bfloat16)

    if cache is None:
        cache = random_rows(WINDOW)
    current = random_rows(1)
    query = random_rows(HEADS)
    # Head zero attends to the new row. Stale or skipped writes change its context.
    query[0].copy_(current[0])
    if position == WINDOW:
        # Read the last slot across the wrap and challenge the evicted first slot.
        query[1].copy_(cache[-1])
        query[2].copy_(cache[0])
    sink = torch.linspace(-4, 8, HEADS).reshape(1, HEADS)
    sink[0, -1] = 1000
    return [
        TensorSpec("query", [HEADS, HEAD_DIM], torch.bfloat16, init_value=query),
        TensorSpec("current", [1, HEAD_DIM], torch.bfloat16, init_value=current),
        TensorSpec("sink", [1, HEADS], torch.float32, init_value=sink),
        ScalarSpec("position", torch.int32, position, compile_runtime=True),
        TensorSpec("cache", [WINDOW, HEAD_DIM], torch.bfloat16, init_value=cache),
        TensorSpec("context", [HEADS, HEAD_DIM], torch.float32),
    ]


if __name__ == "__main__":
    from validation import operator_parser, run_operator

    args = operator_parser(__doc__).parse_args()
    cases = ((f"position {p}", build_specs(p)) for p in (0, 63, WINDOW - 1))
    checks = {"context": ratio_allclose(rtol=0.008, atol=0.003, max_error_ratio=0)}
    last = run_operator(args, decode_swa, golden_swa, cases, compare_fn=checks, return_tensors=True)
    if not args.compile_only:
        if last is None:
            raise RuntimeError("Missing SWA cache for the wraparound step")
        wrap = build_specs(WINDOW, last["cache"])
        run_operator(args, decode_swa, golden_swa, [(f"position {WINDOW}", wrap)], compare_fn=checks)
