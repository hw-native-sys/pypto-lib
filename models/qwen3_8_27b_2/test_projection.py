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

def build_test_projection(rows, columns):
    project = quantized_projection(HIDDEN, columns, rows)

    @pl.jit
    def run(
        x: pl.Tensor[[rows, HIDDEN], pl.BF16],
        w: pl.Tensor[[columns, HIDDEN], pl.INT8],
        scales: pl.Tensor[[1, columns], pl.FP32],
        out: pl.Out[pl.Tensor[[rows, columns], pl.BF16]],
    ):
        return project(x, w, scales, out)

    with passes.PassContext([], runtime=passes.runtime_kind_from_name("host_build_graph")):
        return run.compile(config=RunConfig(execution_mode=ExecutionMode.ONBOARD, device_id=0))


def check_projection(worker, rows, columns):
    # The first half-panel exposes signed nearest-even rounding directly. The
    # remaining channels span every K panel and use distinct channel scales.
    weights = torch.randint(-127, 128, (columns, HIDDEN), dtype=torch.int8)
    weights[:64].zero_()
    weights[:64, :64] = torch.eye(64, dtype=torch.int8)
    channel = torch.linspace(0.125, 1.0, columns).reshape(1, -1)
    channel[:, :64] = 1
    x = torch.randn(rows, HIDDEN).bfloat16()
    if rows >= 3:
        x[0].zero_()
        x[1] *= 1e-6
    x[-1, :64] = 2 * torch.arange(64) - 63
    x[-1, -1] = 254
    maximum = x.float().abs().amax(1, keepdim=True).clamp_min(1e-4)
    integer = (x.float() * 127 / maximum).round().int()
    accum = integer @ weights.int().T
    expected = (accum.float() * channel * (maximum * (1.0 / 127))).bfloat16()
    tensors = [Resident(t.to(worker.device)) for t in (x, panel_weight(weights), channel)]
    observed = torch.empty(expected.shape, dtype=expected.dtype, device=worker.device)
    worker.register(build_test_projection(rows, columns))(*tensors, Resident(observed))
    torch.testing.assert_close(observed.cpu(), expected, rtol=0, atol=0)
    print(f"All {expected.numel()} projection outputs matched at {rows} rows and {columns} columns.")


def main():
    torch.manual_seed(42)
    # Check that gate and up share a physical panel while retaining their logical
    # channel order. The 32-element K fragments match one 32-byte transfer.
    weights = torch.randint(-127, 128, (512, 96), dtype=torch.int8)
    tiles = panel_weight(weights, paired=True).reshape(2, 3, 256, 32).transpose(1, 2).reshape(2, 256, 96)
    torch.testing.assert_close(tiles[:, :128].reshape(256, 96), weights[:256], rtol=0, atol=0)
    torch.testing.assert_close(tiles[:, 128:].reshape(256, 96), weights[256:], rtol=0, atol=0)

    worker = CaptureWorker(0)
    try:
        # Exercise the narrow fallback, mixed decode and the full 128 KiB L0C tile.
        for rows, columns in ((ROW_TILE, 128), (1, 256), (256, 512)):
            check_projection(worker, rows, columns)
    finally:
        worker.close()


if __name__ == "__main__":
    main()
