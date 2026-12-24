# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""A5 Block Attention Residuals update and fused output RMSNorm for Kimi K3.1 Pro."""

from __future__ import annotations

import os
from functools import cache
from pathlib import Path

import pypto.language as pl

if __package__:
    from .config import HIDDEN_SIZE as D, RMS_NORM_EPS
else:
    from config import HIDDEN_SIZE as D, RMS_NORM_EPS

T = pl.dynamic("tokens")
_SOURCE = Path(__file__).with_name("update.cpp")
_CANN = Path(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest"))
_INCLUDES = (_CANN / "asc", _CANN / "asc/include", _CANN / "asc/include/basic_api", _CANN / "include")


@pl.jit.extern(core_type="aiv", aiv_source=_SOURCE, include_dirs=_INCLUDES)
def _update_rows(
    delta: pl.Tensor, query: pl.Tensor, numerator: pl.Tensor, logit_max: pl.Tensor, exp_sum: pl.Tensor,
    gamma: pl.Tensor, partial: pl.InOut[pl.Tensor], y: pl.Out[pl.Tensor],
    score_eps: pl.Scalar[pl.FP32], norm_eps: pl.Scalar[pl.FP32],
) -> None:
    ...


@pl.jit.inline(auto_scope=False)
def block_attn_res_update_rms_norm(
    delta: pl.Tensor, query: pl.Tensor, numerator: pl.Tensor, logit_max: pl.Tensor, exp_sum: pl.Tensor,
    gamma: pl.Tensor, partial: pl.InOut[pl.Tensor], y: pl.Out[pl.Tensor],
    score_eps: pl.Scalar[pl.FP32], norm_eps: pl.Scalar[pl.FP32],
):
    """Update one non-initial slot of a block with contiguous, full-width rows.

    The caller supplies the next slot's folded FP32 query and prepared history.
    numerator is the unnormalized, max-shifted sum, logit_max is the shift,
    and exp_sum is the positive sum of shifted weights. Only partial is updated
    in place. The next sublayer consumes y with its input RMSNorm already applied.
    """
    tokens = delta.shape[0]
    workers = pl.min(tokens, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="attn_res_update"):
        _update_rows(delta, query, numerator, logit_max, exp_sum, gamma, partial, y, score_eps, norm_eps)
    return partial, y


@pl.jit
def attn_res_update(
    delta: pl.Tensor[[T, D], pl.BF16], query: pl.Tensor[[D], pl.FP32],
    numerator: pl.Tensor[[T, D], pl.FP32], logit_max: pl.Tensor[[T], pl.FP32], exp_sum: pl.Tensor[[T], pl.FP32],
    gamma: pl.Tensor[[D], pl.BF16],
    partial: pl.InOut[pl.Tensor[[T, D], pl.FP32]], y: pl.Out[pl.Tensor[[T, D], pl.BF16]],
    score_eps: pl.Scalar[pl.FP32], norm_eps: pl.Scalar[pl.FP32],
):
    partial, y = block_attn_res_update_rms_norm(
        delta, query, numerator, logit_max, exp_sum, gamma, partial, y, score_eps, norm_eps,
    )
    return partial, y


def golden_update(values):
    """Compute scores in FP32 and normalize the rounded BF16 mixture."""
    import torch

    p = values["partial"]
    p.add_(values["delta"].float())
    rms = torch.sqrt(p.square().mean(-1) + values["score_eps"])
    score = (p * values["query"]).sum(-1) / rms
    maximum = values["logit_max"]
    shift = torch.maximum(maximum, score)
    hist = (maximum - shift).exp()
    current = (score - shift).exp()
    denom = hist * values["exp_sum"] + current
    mixture = (hist[:, None] * values["numerator"] + current[:, None] * p) / denom[:, None]
    h = mixture.bfloat16().float()
    inv_rms = torch.rsqrt(h.square().mean(-1, keepdim=True) + values["norm_eps"])
    values["y"].copy_(h * inv_rms * values["gamma"].float())


def build_specs(tokens, *, seed=31, score_eps=RMS_NORM_EPS, norm_eps=RMS_NORM_EPS):
    """Generate a consistent history for one query with four valid blocks."""
    import torch
    from golden import ScalarSpec, TensorSpec

    @cache
    def inputs():
        generator = torch.Generator().manual_seed(seed)

        def sample(*shape):
            return torch.randn(*shape, generator=generator)

        query = sample(D) / D**0.5
        history = sample(tokens, 4, D).bfloat16().float()
        logits = (history * query).sum(-1) / (history.square().mean(-1) + score_eps).sqrt()
        maximum = logits.amax(-1)
        weights = (logits - maximum[:, None]).exp()
        return dict(
            delta=sample(tokens, D), query=query, numerator=(history * weights.unsqueeze(-1)).sum(1),
            logit_max=maximum, exp_sum=weights.sum(-1), gamma=1 + 0.1 * sample(D), partial=sample(tokens, D),
        )

    return [
        TensorSpec("delta", [tokens, D], torch.bfloat16, init_value=lambda: inputs()["delta"]),
        TensorSpec("query", [D], torch.float32, init_value=lambda: inputs()["query"]),
        TensorSpec("numerator", [tokens, D], torch.float32, init_value=lambda: inputs()["numerator"]),
        TensorSpec("logit_max", [tokens], torch.float32, init_value=lambda: inputs()["logit_max"]),
        TensorSpec("exp_sum", [tokens], torch.float32, init_value=lambda: inputs()["exp_sum"]),
        TensorSpec("gamma", [D], torch.bfloat16, init_value=lambda: inputs()["gamma"]),
        TensorSpec("partial", [tokens, D], torch.float32, init_value=lambda: inputs()["partial"]),
        TensorSpec("y", [tokens, D], torch.bfloat16),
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
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--save-data", action="store_true")
    parser.add_argument("--golden-data")
    parser.add_argument("--runtime-dir")
    args = parser.parse_args()
    if args.tokens <= 0:
        parser.error("Use a positive token count for device validation.")
    compare_y = ratio_allclose(atol=0, rtol=1e-3, max_error_ratio=0.001)
    result = run(
        fn=attn_res_update, specs=build_specs(args.tokens), golden_fn=golden_update,
        config=dict(backend_type=args.platform, device_id=args.device, execution_mode=False),
        rtol=0, atol=0, compare_fn={"y": compare_y},
        compile_only=args.compile_only, save_data=args.save_data,
        golden_data=args.golden_data, runtime_dir=args.runtime_dir, a5_default_runtime="host_build_graph",
    )
    if not result.passed:
        raise SystemExit(result.error or "AttnRes validation failed")
