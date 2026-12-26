# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""Kimi output attention over the valid history and the last BF16 block exit on A5."""

from __future__ import annotations

import pypto.language as pl

if __package__:
    from .config import HIDDEN_SIZE as D, HISTORY_CAPACITY, RMS_NORM_EPS
    from .utils import AIV_INCLUDES, KERNEL_DIR
else:
    from config import HIDDEN_SIZE as D, HISTORY_CAPACITY, RMS_NORM_EPS
    from utils import AIV_INCLUDES, KERNEL_DIR

T = pl.dynamic("tokens")


@pl.jit.extern(core_type="aiv", aiv_source=KERNEL_DIR / "output.cpp", include_dirs=AIV_INCLUDES)
def _output_rows(
    history: pl.Tensor, carry: pl.Tensor, query: pl.Tensor, gamma: pl.Tensor,
    mixture: pl.Out[pl.Tensor], output: pl.Out[pl.Tensor], valid_blocks: pl.Scalar[pl.INT32],
    score_eps: pl.Scalar[pl.FP32], norm_eps: pl.Scalar[pl.FP32],
) -> None:
    ...


@pl.jit.inline(auto_scope=False)
def output_attn_res(
    history: pl.Tensor, carry: pl.Tensor, query: pl.Tensor, gamma: pl.Tensor,
    mixture: pl.Tensor, output: pl.Tensor, valid_blocks: pl.Scalar[pl.INT32],
    score_eps: pl.Scalar[pl.FP32], norm_eps: pl.Scalar[pl.FP32],
):
    """Use the output projection's folded query and the independent final RMSNorm weight."""
    rows = carry.shape[0]
    workers = pl.min(rows, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="attn_res_output"):
        _output_rows(history, carry, query, gamma, mixture, output, valid_blocks, score_eps, norm_eps)
    return mixture, output


@pl.jit
def attn_res_output(
    history: pl.Tensor[[T, HISTORY_CAPACITY, D], pl.FP32],
    carry: pl.Tensor[[T, D], pl.BF16],
    query: pl.Tensor[[D], pl.FP32],
    gamma: pl.Tensor[[D], pl.BF16],
    mixture: pl.Out[pl.Tensor[[T, D], pl.BF16]],
    output: pl.Out[pl.Tensor[[T, D], pl.BF16]],
    valid_blocks: pl.Scalar[pl.INT32],
    score_eps: pl.Scalar[pl.FP32],
    norm_eps: pl.Scalar[pl.FP32],
):
    pl.system.set_outer_calendar_hash(carry.shape[0])
    return output_attn_res(history, carry, query, gamma, mixture, output, valid_blocks, score_eps, norm_eps)


def golden_output(values):
    """Direct attention over active entries, followed by the model's final normalization."""
    import torch

    n = values["valid_blocks"]
    history = values["history"]
    if not 0 <= n <= history.shape[1]:
        raise ValueError("Invalid history prefix length")
    candidates = torch.cat((history[:, :n], values["carry"].float().unsqueeze(1)), dim=1)
    keys = torch.nn.functional.rms_norm(candidates, (D,), values["query"], values["score_eps"])
    weights = keys.sum(-1).softmax(-1)
    h = torch.bmm(weights.unsqueeze(1), candidates).squeeze(1).bfloat16()
    values["mixture"].copy_(h)
    y = torch.nn.functional.rms_norm(h.float(), (D,), values["gamma"].float(), values["norm_eps"])
    values["output"].copy_(y)


def build_specs(tokens, valid_blocks=HISTORY_CAPACITY, *, seed=51, score_eps=RMS_NORM_EPS, norm_eps=RMS_NORM_EPS):
    """Use independently generated output weights and a nonzero inactive history suffix."""
    import torch
    from golden import ScalarSpec, TensorSpec

    if tokens < 1 or not 0 <= valid_blocks <= HISTORY_CAPACITY:
        raise ValueError("Expected positive tokens and 0 to 8 valid blocks.")

    def history():
        h = torch.randn(tokens, HISTORY_CAPACITY, D, generator=torch.Generator().manual_seed(seed))
        h[:, valid_blocks:].mul_(16)
        return h.bfloat16().float()

    def carry():
        return torch.randn(tokens, D, generator=torch.Generator().manual_seed(seed + 1))

    def query():
        return torch.randn(D, generator=torch.Generator().manual_seed(seed + 2)) / D**0.5

    def gamma():
        return 1 + 0.1 * torch.randn(D, generator=torch.Generator().manual_seed(seed + 3))

    return [
        TensorSpec("history", [tokens, HISTORY_CAPACITY, D], torch.float32, init_value=history),
        TensorSpec("carry", [tokens, D], torch.bfloat16, init_value=carry),
        TensorSpec("query", [D], torch.float32, init_value=query),
        TensorSpec("gamma", [D], torch.bfloat16, init_value=gamma),
        TensorSpec("mixture", [tokens, D], torch.bfloat16),
        TensorSpec("output", [tokens, D], torch.bfloat16),
        ScalarSpec("valid_blocks", torch.int32, valid_blocks, compile_runtime=True),
        ScalarSpec("score_eps", torch.float32, score_eps),
        ScalarSpec("norm_eps", torch.float32, norm_eps),
    ]


if __name__ == "__main__":
    import argparse

    from golden import ratio_allclose, run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-p", "--platform", choices=["a5"], default="a5")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--valid-blocks", type=int, default=HISTORY_CAPACITY)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--save-data", action="store_true")
    parser.add_argument("--golden-data")
    parser.add_argument("--runtime-dir")
    args = parser.parse_args()
    compare = ratio_allclose(atol=0, rtol=1e-3, max_error_ratio=0.001)
    result = run(
        fn=attn_res_output, specs=build_specs(args.tokens, args.valid_blocks), golden_fn=golden_output,
        config=dict(backend_type=args.platform, device_id=args.device, execution_mode=False),
        rtol=0, atol=0, compare_fn={"mixture": compare, "output": compare},
        compile_only=args.compile_only, save_data=args.save_data, golden_data=args.golden_data,
        runtime_dir=args.runtime_dir, a5_default_runtime="host_build_graph",
    )
    if not result.passed:
        raise SystemExit(result.error or "Output AttnRes validation failed")
