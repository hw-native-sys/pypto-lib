# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Apply the sublayer output and its mHC mixes, then normalize the next sublayer input."""

import pypto.language as pl
import torch
from golden import TensorSpec, ratio_allclose

from models.deepseek_v4_1_flash_dsl.config import HIDDEN, RMS_EPS, STREAMS
from models.deepseek_v4_1_flash_dsl.rmsnorm import rms_norm

HIDDEN_TILE = 1024


@pl.jit
def hc_transition(
    residual: pl.Tensor[[STREAMS, HIDDEN], pl.BF16],
    sublayer: pl.Tensor[[1, HIDDEN], pl.BF16],
    post: pl.Tensor[[STREAMS], pl.FP32],
    mix: pl.Tensor[[STREAMS, STREAMS], pl.FP32],
    pre: pl.Tensor[[STREAMS], pl.FP32],
    norm_weight: pl.Tensor[[1, HIDDEN], pl.BF16],
    updated: pl.Out[pl.Tensor[[STREAMS, HIDDEN], pl.BF16]],
    normalized: pl.Out[pl.Tensor[[1, HIDDEN], pl.BF16]],
):
    collapsed = pl.create_tensor([1, HIDDEN], dtype=pl.BF16)
    for d in pl.parallel(0, HIDDEN, HIDDEN_TILE):
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="hc_transition"):
            branch = pl.cast(sublayer[:, d : d + HIDDEN_TILE], pl.FP32)
            total = pl.full([1, HIDDEN_TILE], dtype=pl.FP32, value=0.0)
            for dst in pl.range(STREAMS):
                value = pl.mul(branch, pl.read(post, [dst]))
                for src in pl.range(STREAMS):
                    row = pl.cast(residual[src : src + 1, d : d + HIDDEN_TILE], pl.FP32)
                    value = pl.add(value, pl.mul(row, pl.read(mix, [src, dst])))
                state = pl.cast(value, pl.BF16, mode="rint")
                updated[dst : dst + 1, d : d + HIDDEN_TILE] = state
                weighted = pl.mul(pl.cast(state, pl.FP32), pl.read(pre, [dst]))
                total = pl.add(total, weighted)
            collapsed[:, d : d + HIDDEN_TILE] = pl.cast(total, pl.BF16, mode="rint")
    rms_norm(collapsed, norm_weight, normalized)
    return updated, normalized


def golden_transition(tensors: dict[str, torch.Tensor]) -> None:
    residual = tensors["residual"].float()
    branch = tensors["post"][:, None] * tensors["sublayer"].float()
    updated = branch + tensors["mix"].T @ residual
    tensors["updated"].copy_(updated)
    collapsed = tensors["pre"][None, :] @ tensors["updated"].float()
    unit = torch.nn.functional.rms_norm(collapsed.bfloat16().float(), (HIDDEN,), eps=RMS_EPS)
    tensors["normalized"].copy_(unit * tensors["norm_weight"].float())


def build_specs() -> list[TensorSpec]:
    generator = torch.Generator().manual_seed(41)
    residual = torch.randn(STREAMS, HIDDEN, generator=generator)
    branch = torch.randn(1, HIDDEN, generator=generator)
    # A non-symmetric, doubly stochastic matrix distinguishes source and destination.
    mix = torch.tensor([[4, 2, 1, 1], [1, 4, 2, 1], [1, 1, 4, 2], [2, 1, 1, 4]]) / 8
    return [
        TensorSpec("residual", [STREAMS, HIDDEN], torch.bfloat16, init_value=residual),
        TensorSpec("sublayer", [1, HIDDEN], torch.bfloat16, init_value=branch),
        TensorSpec("post", [STREAMS], torch.float32, init_value=torch.tensor([0.25, 0.75, 1.25, 1.5])),
        TensorSpec("mix", [STREAMS, STREAMS], torch.float32, init_value=mix),
        TensorSpec("pre", [STREAMS], torch.float32, init_value=torch.tensor([0.5, 0.125, 0.25, 0.75])),
        TensorSpec("norm_weight", [1, HIDDEN], torch.bfloat16, init_value=torch.linspace(1.5, 0.5, HIDDEN)[None]),
        TensorSpec("updated", [STREAMS, HIDDEN], torch.bfloat16),
        TensorSpec("normalized", [1, HIDDEN], torch.bfloat16),
    ]


if __name__ == "__main__":
    from validation import operator_parser, run_operator

    args = operator_parser(__doc__).parse_args()
    checks = {"normalized": ratio_allclose(rtol=0.008, atol=1e-6, max_error_ratio=0)}
    run_operator(args, hc_transition, golden_transition, [("HC transition", build_specs())], compare_fn=checks)
