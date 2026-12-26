# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""Prepare the per-slot history statistics for one Kimi K3.1 block on A5."""

from __future__ import annotations

import pypto.language as pl

if __package__:
    from .config import HIDDEN_SIZE as D, HISTORY_CAPACITY, RMS_NORM_EPS, SLOTS_PER_BLOCK
    from .utils import AIV_INCLUDES, KERNEL_DIR
else:
    from config import HIDDEN_SIZE as D, HISTORY_CAPACITY, RMS_NORM_EPS, SLOTS_PER_BLOCK
    from utils import AIV_INCLUDES, KERNEL_DIR

T = pl.dynamic("tokens")
S = pl.dynamic("slots")


@pl.jit.extern(core_type="aiv", aiv_source=KERNEL_DIR / "prepare.cpp", include_dirs=AIV_INCLUDES)
def _prepare_rows(
    history: pl.Tensor, queries: pl.Tensor,
    numerator: pl.Out[pl.Tensor], logit_max: pl.Out[pl.Tensor], exp_sum: pl.Out[pl.Tensor],
    valid_blocks: pl.Scalar[pl.INT32], score_eps: pl.Scalar[pl.FP32],
) -> None:
    ...


@pl.jit.inline(auto_scope=False)
def block_attn_res_prepare(
    history: pl.Tensor, queries: pl.Tensor,
    numerator: pl.Out[pl.Tensor], logit_max: pl.Out[pl.Tensor], exp_sum: pl.Out[pl.Tensor],
    valid_blocks: pl.Scalar[pl.INT32], score_eps: pl.Scalar[pl.FP32],
):
    """Score the valid history prefix against every folded query in the block.

    The caller writes the current block input before passing its one-based
    block count. The three FP32 outputs use contiguous slot-major storage.
    """
    pairs = history.shape[0] * queries.shape[0]
    workers = pl.min(pairs, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="attn_res_prepare"):
        _prepare_rows(history, queries, numerator, logit_max, exp_sum, valid_blocks, score_eps)
    return numerator, logit_max, exp_sum


@pl.jit
def attn_res_prepare(
    history: pl.Tensor[[T, HISTORY_CAPACITY, D], pl.FP32], queries: pl.Tensor[[S, D], pl.FP32],
    numerator: pl.Out[pl.Tensor[[S, T, D], pl.FP32]],
    logit_max: pl.Out[pl.Tensor[[S, T], pl.FP32]], exp_sum: pl.Out[pl.Tensor[[S, T], pl.FP32]],
    valid_blocks: pl.Scalar[pl.INT32], score_eps: pl.Scalar[pl.FP32],
):
    pl.system.set_outer_calendar_hash(history.shape[0] * SLOTS_PER_BLOCK + queries.shape[0])
    numerator, logit_max, exp_sum = block_attn_res_prepare(
        history, queries, numerator, logit_max, exp_sum, valid_blocks, score_eps,
    )
    return numerator, logit_max, exp_sum


def golden_prepare(values):
    """Reduce the entire valid prefix directly, independently of the streaming kernel."""
    import torch

    history = values["history"]
    count = min(values["valid_blocks"], history.shape[1])
    if count == 0:
        values["numerator"].zero_()
        values["logit_max"].fill_(torch.finfo(torch.float32).min)
        values["exp_sum"].fill_(1)
        return

    active = history[:, :count]
    rms = (active.square().mean(-1) + values["score_eps"]).sqrt()
    # Match Update's FP32 reduction over D without materializing [S, T, N, D].
    dots = torch.stack([(active * query).sum(-1) for query in values["queries"]])
    logits = dots / rms
    maximum = logits.amax(-1)
    weights = (logits - maximum.unsqueeze(-1)).exp()
    values["logit_max"].copy_(maximum)
    values["exp_sum"].copy_(weights.sum(-1))
    values["numerator"].copy_(torch.einsum("stn,tnd->std", weights, active))


def build_specs(tokens, slots=SLOTS_PER_BLOCK, valid_blocks=4, *, seed=31, score_eps=RMS_NORM_EPS):
    """Exercise a partially populated block with distinct queries and a nonzero stale suffix."""
    import torch
    from golden import ScalarSpec, TensorSpec

    if tokens < 1 or not 1 <= slots <= SLOTS_PER_BLOCK or not 0 <= valid_blocks <= HISTORY_CAPACITY:
        raise ValueError("Expected positive tokens, 1 to 24 slots and 0 to 8 valid blocks.")

    def history():
        generator = torch.Generator().manual_seed(seed)
        x = torch.randn(tokens, HISTORY_CAPACITY, D, generator=generator)
        x[:, valid_blocks:].mul_(16)
        return x.bfloat16().float()

    def queries():
        generator = torch.Generator().manual_seed(seed + 1)
        return torch.randn(slots, D, generator=generator) / D**0.5

    return [
        TensorSpec("history", [tokens, HISTORY_CAPACITY, D], torch.float32, init_value=history),
        TensorSpec("queries", [slots, D], torch.float32, init_value=queries),
        TensorSpec("numerator", [slots, tokens, D], torch.float32),
        TensorSpec("logit_max", [slots, tokens], torch.float32),
        TensorSpec("exp_sum", [slots, tokens], torch.float32),
        ScalarSpec("valid_blocks", torch.int32, valid_blocks, compile_runtime=True),
        ScalarSpec("score_eps", torch.float32, score_eps),
    ]


if __name__ == "__main__":
    import argparse

    from golden import run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-p", "--platform", choices=["a5"], default="a5")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--slots", type=int, default=SLOTS_PER_BLOCK)
    parser.add_argument("--valid-blocks", type=int, default=4)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--save-data", action="store_true")
    parser.add_argument("--golden-data")
    parser.add_argument("--runtime-dir")
    args = parser.parse_args()
    specs = build_specs(args.tokens, args.slots, args.valid_blocks)
    result = run(
        fn=attn_res_prepare, specs=specs, golden_fn=golden_prepare,
        config=dict(backend_type=args.platform, device_id=args.device, execution_mode=False),
        rtol=1e-5, atol=1e-5, compile_only=args.compile_only, save_data=args.save_data,
        golden_data=args.golden_data, runtime_dir=args.runtime_dir, a5_default_runtime="host_build_graph",
    )
    if not result.passed:
        raise SystemExit(result.error or "AttnRes Prepare validation failed")
