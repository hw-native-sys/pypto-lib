# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""Run the unmodified DeepInfer BF16 HC post device body in PyPTO."""
import argparse
import os
from pathlib import Path

import pypto.language as pl
import torch
from golden import TensorSpec, run
from hc import build_l2_hc_post_specs, golden_l2_hc_post

HERE = Path(__file__).resolve().parent
ASCEND_ROOT = Path(os.environ.get("CANN_ARCH_ROOT", "/usr/local/Ascend/cann-9.3.0/aarch64-linux"))
R = pl.dynamic("ROWS")
D = 5120
H = 4

@pl.jit.extern(
    core_type="aiv",
    source=HERE / "post.cpp",
    include_dirs=[ASCEND_ROOT / "asc/include", ASCEND_ROOT / "include", ASCEND_ROOT / "asc"],
)
def deepinfer_post(
    sublayer: pl.Tensor[[R, D], pl.BF16],
    residual: pl.Tensor[[R, H, D], pl.BF16],
    post_mix: pl.Tensor[[R, H], pl.FP32],
    residual_mix: pl.Tensor[[R, H, H], pl.FP32],
    output: pl.Out[pl.Tensor[[R, H, D], pl.BF16]],
    rows: pl.Scalar[pl.INT32],
):
    return output

@pl.jit
def post(
    sublayer: pl.Tensor[[R, D], pl.BF16],
    residual: pl.Tensor[[R, H, D], pl.BF16],
    post_mix: pl.Tensor[[R, H], pl.FP32],
    residual_mix: pl.Tensor[[R, H, H], pl.FP32],
    output: pl.Out[pl.Tensor[[R, H, D], pl.BF16]],
):
    sublayer.bind_dynamic(0, R)
    residual.bind_dynamic(0, R)
    post_mix.bind_dynamic(0, R)
    residual_mix.bind_dynamic(0, R)
    output.bind_dynamic(0, R)
    rows = pl.cast(pl.tensor.dim(sublayer, 0), pl.INT32)
    output, _done = pl.spmd_submit(deepinfer_post, sublayer, residual, post_mix, residual_mix, output, rows, core_num=64)
    return output

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rows", type=int, default=256)
    p.add_argument("-d", type=int, default=0)
    p.add_argument("--compile-only", action="store_true")
    p.add_argument("--artifact")
    p.add_argument("--golden-data")
    p.add_argument("--save-data", action="store_true")
    args = p.parse_args()
    specs = build_l2_hc_post_specs(args.rows, 1)
    generator = torch.Generator().manual_seed(7)
    specs[0] = TensorSpec("sublayer", [args.rows, D], torch.bfloat16,
                         init_value=lambda: torch.randn(args.rows, D, generator=generator).bfloat16())
    specs[1] = TensorSpec("residual", [args.rows, H, D], torch.bfloat16,
                         init_value=lambda: torch.randn(args.rows, H, D, generator=generator).bfloat16())
    specs[-1] = TensorSpec("output", [args.rows, H, D], torch.bfloat16)
    result = run(fn=post, specs=specs, golden_fn=golden_l2_hc_post, atol=1e-4, rtol=0.01,
                 a5_default_runtime="host_build_graph",
                 config=dict(device_id=args.d, backend_type="a5", execution_mode=False, enable_chip_swimlane=int(os.environ.get("HC_SWIMLANE", "0"))),
                 compile_only=args.compile_only, runtime_dir=args.artifact, golden_data=args.golden_data, save_data=args.save_data)
    if not result.passed:
        raise SystemExit(result.error or 1)
