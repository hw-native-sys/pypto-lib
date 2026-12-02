# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exact dyadic regression for multi-token FP32 state updates and interleaved value addressing."""

import torch
import pypto.language as pl
from pypto.pypto_core import passes
from pypto.runtime import ExecutionMode, RunConfig

from models.qwen3_5_0_8b.capture import CaptureWorker, Resident
from models.qwen3_8_27b_2.recurrent import solve_delta_block


@pl.jit
def run(
    stacked: pl.Tensor[[4096, 128], pl.FP32],
    mixed: pl.Tensor[[128, 10240], pl.BF16],
    decay: pl.Tensor[[128, 48], pl.FP32],
    beta: pl.Tensor[[128, 48], pl.FP32],
    gates: pl.Tensor[[128, 16384], pl.BF16],
    weight: pl.Tensor[[1, 128], pl.BF16],
    state: pl.InOut[pl.Tensor[[6144, 128], pl.FP32]],
    out: pl.Out[pl.Tensor[[128, 6144], pl.BF16]],
    count: pl.Scalar[pl.INDEX],
):
    scratch = pl.create_tensor([48, 196736], dtype=pl.FP32)
    with pl.spmd(24, name_hint="delta_rule_test"):
        out = solve_delta_block(stacked, mixed, decay, beta, out, state, scratch, 0, count, gates, weight)
    return out, state


def main():
    torch.manual_seed(73)
    time = torch.arange(128)
    groups = torch.arange(16)
    key_rows = (time[:, None] + groups[None, :]) % 128
    # Every token updates a distinct row of state. All products and sums are exact in FP32.
    stacked = torch.zeros(16, 2, 128, 128)
    stacked[groups, 0, time[:, None], key_rows] = 1.0
    stacked[:, 1] = stacked[:, 0] * 0.125
    values = (2 * torch.randint(0, 2, (128, 48, 128)) - 1).float()
    mixed = torch.full((128, 80, 128), 7, dtype=torch.bfloat16)
    mixed[:, 32:] = values
    decay = torch.ones(128, 48)
    beta = torch.full_like(decay, 0.5)
    gates = torch.ones(128, 16384, dtype=torch.bfloat16)
    weights = torch.ones(1, 128, dtype=torch.bfloat16)
    heads = torch.arange(48)
    row = key_rows[:, heads // 3]
    with passes.PassContext([], runtime=passes.runtime_kind_from_name("host_build_graph")):
        compiled = run.compile(config=RunConfig(execution_mode=ExecutionMode.ONBOARD, device_id=0))
    worker = CaptureWorker(0)
    try:
        program = worker.register(compiled)
        inputs = [Resident(t.to(worker.device)) for t in
                  (stacked.reshape(4096, 128), mixed.reshape(128, 10240), decay, beta, gates, weights)]
        for count, prior in ((64, "zero"), (64, "sparse"), (127, "dense")):
            initial = torch.zeros(48, 128, 128)
            if prior == "dense":
                initial[heads, row] = 0.5 * values
            elif prior == "sparse":
                # This row is orthogonal to the first 64 keys. Preserve the final
                # element of the last head even when every other state bit is zero.
                initial[-1, -1, -1] = -0.5
            expected = initial.clone()
            expected[heads, row[:count]] = (0.75 if prior == "dense" else 0.5) * values[:count]
            state = initial.reshape(6144, 128).to(worker.device)
            output = torch.zeros(128, 6144, dtype=torch.bfloat16, device=worker.device)
            program(*inputs, Resident(state), Resident(output), count)
            torch.testing.assert_close(state.cpu().reshape_as(expected), expected, atol=0, rtol=0)
            # All channels have equal magnitude. RMSNorm rounds to signed one in BF16.
            gated = (torch.nn.functional.silu(torch.tensor(1.0)) * values[:count]).bfloat16()
            torch.testing.assert_close(output.cpu()[:count].reshape_as(gated), gated, atol=0, rtol=0)
            print(f"{count} tokens, initial state={prior}: state and gated output matched exactly.")
    finally:
        worker.close()


if __name__ == "__main__":
    main()
