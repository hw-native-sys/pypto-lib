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
import pypto.torch
import torch_npu  # noqa: F401 - registers the NPU device.

from models.qwen3_8_27b_2.model import panel_weight
from models.qwen3_8_27b_2.projection import DECODE_TILE, HIDDEN, INTERMEDIATE, ROW_TILE, quantized_projection

def build_test_projection(rows, columns, width):
    project = quantized_projection(width, columns, rows)

    @pl.jit
    def run(
        x: pl.Tensor[[rows, width], pl.BF16],
        w: pl.Tensor[[columns, width], pl.INT8],
        scales: pl.Tensor[[1, columns], pl.FP32],
        out: pl.Out[pl.Tensor[[rows, columns], pl.BF16]],
    ):
        written = project(x, w, scales, out)
        return out

    return run


def check_projection(device, rows, columns, width=HIDDEN):
    # The first half-panel exposes signed nearest-even rounding directly. The
    # remaining channels span every K panel and use distinct channel scales.
    weights = torch.randint(-127, 128, (columns, width), dtype=torch.int8)
    weights[:64].zero_()
    weights[:64, :64] = torch.eye(64, dtype=torch.int8)
    channel = torch.linspace(0.125, 1.0, columns).reshape(1, -1)
    channel[:, :64] = 1
    x = torch.randn(rows, width).bfloat16()
    if rows >= 3:
        x[0].zero_()
        x[1] *= 1e-6
    x[-1, :64] = 2 * torch.arange(64) - 63
    x[-1, -1] = 254
    maximum = x.float().abs().amax(1, keepdim=True).clamp_min(1e-4)
    integer = (x.float() * 127 / maximum).round().int()
    accum = integer @ weights.int().T
    expected = (accum.float() * channel * (maximum * (1.0 / 127))).bfloat16()
    tensors = [t.to(device) for t in (x, panel_weight(weights), channel)]
    observed = torch.empty(expected.shape, dtype=expected.dtype, device=device)
    build_test_projection(rows, columns, width)(*tensors, observed)
    torch.testing.assert_close(observed.cpu(), expected, rtol=0, atol=0)
    print(f"All {expected.numel()} projection outputs matched for [{rows}, {width}] x [{columns}, {width}]^T.")


def main():
    torch.manual_seed(42)
    # Check that gate and up share a physical panel while retaining their logical
    # channel order. The 32-element K fragments match one 32-byte transfer.
    weights = torch.randint(-127, 128, (512, 96), dtype=torch.int8)
    tiles = panel_weight(weights, paired=True).reshape(2, 3, 256, 32).transpose(1, 2).reshape(2, 256, 96)
    torch.testing.assert_close(tiles[:, :128].reshape(256, 96), weights[:256], rtol=0, atol=0)
    torch.testing.assert_close(tiles[:, 128:].reshape(256, 96), weights[256:], rtol=0, atol=0)

    torch.npu.set_device(0)
    pypto.torch.init(device=0, runtime="host_build_graph")
    device = torch.device("npu", 0)
    # Exercise the narrow fallback, mixed decode and the full 128 KiB L0C tile.
    for rows, columns in ((ROW_TILE, 128), (1, 256), (8, 256), (DECODE_TILE, 49 * 256), (256, 512)):
        check_projection(device, rows, columns)
    # The final channel sets the scale for both panels, including ties in the first.
    check_projection(device, 8, 256, 6144)
    check_projection(device, 1, 256, INTERMEDIATE)


if __name__ == "__main__":
    main()
