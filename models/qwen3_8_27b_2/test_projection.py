# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exercise full-width row quantization, signed ties, scale order and INT8 CUBE accumulation on an NPU."""
import torch
import pypto.language as pl
from pypto.pypto_core import passes
from pypto.runtime import ExecutionMode, RunConfig

from models.qwen3_5_0_8b.capture import CaptureWorker, Resident
from models.qwen3_8_27b_2.model import panel_weight
from models.qwen3_8_27b_2.projection import HIDDEN, ROW_TILE, quantized_projection

COLUMNS = 128
project = quantized_projection(HIDDEN, COLUMNS)


@pl.jit
def run(
    x: pl.Tensor[[ROW_TILE, HIDDEN], pl.BF16],
    w: pl.Tensor[[COLUMNS, HIDDEN], pl.INT8],
    scales: pl.Tensor[[1, COLUMNS], pl.FP32],
    out: pl.Out[pl.Tensor[[ROW_TILE, COLUMNS], pl.BF16]],
):
    return project(x, w, scales, out)


def main():
    torch.manual_seed(42)
    # First half reads single coordinates, exposing signed nearest-even rounding.
    # The other half spans every reduction panel and uses distinct channel scales.
    weights = torch.randint(-127, 128, (COLUMNS, HIDDEN), dtype=torch.int8)
    weights[:64].zero_()
    weights[:64, :64] = torch.eye(64, dtype=torch.int8)
    channel = torch.linspace(0.125, 1.0, COLUMNS).reshape(1, -1)
    channel[:, :64] = 1
    x = torch.randn(ROW_TILE, HIDDEN).bfloat16()
    x[0].zero_()
    x[1] *= 1e-6
    x[2, :64] = 2 * torch.arange(64) - 63
    x[2, -1] = 254
    maximum = x.float().abs().amax(1, keepdim=True).clamp_min(1e-4)
    integer = (x.float() * 127 / maximum).round().int()
    accum = integer @ weights.int().T
    expected = (accum.float() * channel * (maximum * (1.0 / 127))).bfloat16()
    with passes.PassContext([], runtime=passes.runtime_kind_from_name("host_build_graph")):
        compiled = run.compile(config=RunConfig(execution_mode=ExecutionMode.ONBOARD, device_id=0))
    worker = CaptureWorker(0)
    try:
        tensors = [Resident(t.to(worker.device)) for t in (x, panel_weight(weights), channel)]
        observed = torch.empty(expected.shape, dtype=expected.dtype, device=worker.device)
        worker.register(compiled)(*tensors, Resident(observed))
        torch.testing.assert_close(observed.cpu(), expected, rtol=0, atol=0)
    finally:
        worker.close()
    print(f"All {expected.numel()} projection outputs matched exactly.")


if __name__ == "__main__":
    main()
