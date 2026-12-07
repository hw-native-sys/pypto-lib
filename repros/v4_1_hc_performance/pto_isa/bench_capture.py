# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""Run the DeepInfer capture device body through PyPTO's external AIV entry."""
import argparse
import os
from pathlib import Path

import pypto.language as pl
import torch
from golden import TensorSpec, run

HERE = Path(__file__).resolve().parent
ASCEND_ROOT = Path(os.environ.get("CANN_ARCH_ROOT", "/usr/local/Ascend/cann-9.3.0/aarch64-linux"))
R = pl.dynamic("ROWS")
D = 5120
HC = 4

@pl.jit.extern(core_type="aiv", source=HERE / "capture.cpp", include_dirs=[ASCEND_ROOT / "asc/include", ASCEND_ROOT / "include", ASCEND_ROOT / "asc"])
def deepinfer_capture(
    x: pl.Tensor[[R, HC, D], pl.BF16],
    out: pl.InOut[pl.Tensor[[R, 3 * D], pl.BF16]],
    active: pl.Scalar[pl.INT32],
    column: pl.Scalar[pl.INT32],
):
    return out

@pl.jit
def entry(x: pl.Tensor[[R, HC, D], pl.BF16], out: pl.InOut[pl.Tensor[[R, 3 * D], pl.BF16]]):
    x.bind_dynamic(0, R)
    out.bind_dynamic(0, R)
    n = pl.tensor.dim(x, 0)
    out, _capture_tid = pl.spmd_submit(deepinfer_capture, x, out, pl.cast(n, pl.INT32), D, core_num=pl.min(n, 64))
    return out

def golden(ts):
    ts["out"][:, D:2*D] = ts["x"].float().mean(dim=1).bfloat16()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=256)
    parser.add_argument("--card", type=int, default=0)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--artifact")
    parser.add_argument("--golden-data")
    parser.add_argument("--save-data", action="store_true")
    args = parser.parse_args()
    rng = torch.Generator().manual_seed(7)
    specs = [
        TensorSpec("x", [args.rows, HC, D], torch.bfloat16,
                   init_value=lambda: torch.randn(args.rows, HC, D, generator=rng).bfloat16()),
        TensorSpec("out", [args.rows, 3 * D], torch.bfloat16, init_value=18),
    ]
    result = run(fn=entry, specs=specs, golden_fn=golden, atol=0, rtol=0,
                 a5_default_runtime="host_build_graph",
                 config=dict(device_id=args.card, backend_type="a5", execution_mode=False, enable_chip_swimlane=int(os.environ.get("HC_SWIMLANE", "0"))),
                 compile_only=args.compile_only, runtime_dir=args.artifact, golden_data=args.golden_data, save_data=args.save_data)
    if not result.passed:
        raise SystemExit(result.error or 1)
