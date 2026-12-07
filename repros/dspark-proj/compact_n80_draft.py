# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Compile-only probes for a logical N80 window at offset N80 in an N160 tile."""

import argparse

import pypto.language as pl
import torch

from golden import TensorSpec, run


@pl.jit
def extract_window(weight: pl.Tensor[[160, 256], pl.FP8E4M3FN]):
    with pl.spmd(1):
        worker = pl.tile.get_block_idx()
        panel = pl.load(weight, [worker * 160, 0], [160, 256], target_memory=pl.Mem.Mat)
        source = pl.tile.transpose_view(panel)
        _operand = pl.tile.extract(source, 0, 80, [128, 96], target_memory=pl.Mem.Right)


@pl.jit
def extract_into_window(weight: pl.Tensor[[160, 256], pl.FP8E4M3FN]):
    with pl.spmd(1):
        worker = pl.tile.get_block_idx()
        panel = pl.load(weight, [worker * 160, 0], [160, 256], target_memory=pl.Mem.Mat)
        source = pl.tile.transpose_view(panel)
        operand = pl.tile.create([128, 96], dtype=pl.FP8E4M3FN, target_memory=pl.Mem.Right)
        operand = pl.set_validshape(operand, 128, 80)
        _operand = pl.tile.extract_into(operand, source, 0, 80)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("api", choices=("extract", "extract_into"))
    args = parser.parse_args()
    fn = extract_window if args.api == "extract" else extract_into_window
    result = run(
        fn=fn,
        specs=[TensorSpec("weight", (160, 256), torch.float8_e4m3fn)],
        compile_only=True,
        config={"backend_type": "a5", "execution_mode": False},
        a5_default_runtime="host_build_graph",
    )
    if not result.passed:
        raise SystemExit(result.error)


if __name__ == "__main__":
    main()
