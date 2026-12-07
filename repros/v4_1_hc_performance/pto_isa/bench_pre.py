# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""Run the original DeepInfer HC pre device bodies under PyPTO orchestration."""
import argparse
import os
from pathlib import Path

import pypto.language as pl
import torch
from golden import TensorSpec, ratio_allclose, run
from hc import golden_hc_head_norm, golden_hc_mixes
from quant import quantize_mxfp8_upward_reference

HERE = Path(__file__).resolve().parent
ASCEND = Path(os.environ.get("CANN_ARCH_ROOT", "/usr/local/Ascend/cann-9.3.0/aarch64-linux"))
INCLUDES = [ASCEND/"asc/include", ASCEND/"include", ASCEND/"asc"]
M = int(os.environ.get("DEEPINFER_PRE_ROWS", 256))
PROJECT = HERE / ("project32.cpp" if M <= 64 else f"project{M}.cpp")
D = 5120
H = 4
S = 16
W = 24
PITCH = (M + 3) // 4 * 4
CUBE_WORKERS = 16 if M <= 64 else 32
APPLY_WORKERS = min(M, 64)
REDUCE_WORKERS = min((M + 15) // 16, 64)
SPLIT_WORKERS = min((M + 63) // 64, 64)
SINK_WORKERS = min((M + 3) // 4, 64)
NORM_ROWS_PER_BLOCK = min(max((M + 127) // 128, 4), 8) * 2
NORM_WORKERS = min((M + NORM_ROWS_PER_BLOCK - 1) // NORM_ROWS_PER_BLOCK, 64)

@pl.jit.extern(core_type="aiv", source=HERE/"apply.cpp", include_dirs=INCLUDES)
def apply_mix(x: pl.Tensor[[M, H, D], pl.BF16], incoming: pl.Tensor[[M, H], pl.FP32], out: pl.Out[pl.Tensor[[M, D], pl.BF16]], count: pl.Scalar[pl.INT32]):
    return out

@pl.jit.extern(core_type="mixed", aic_source=PROJECT, aiv_source=PROJECT,
               dual_aiv_dispatch=True, include_dirs=INCLUDES)
def project(x: pl.Tensor[[M, H, D], pl.BF16], function: pl.Tensor[[W, H * D], pl.FP32], partials: pl.Out[pl.Tensor[[S, M, W], pl.FP32]], sums: pl.Out[pl.Tensor[[S, M], pl.FP32]], count: pl.Scalar[pl.INT32]):
    return partials, sums

@pl.jit.extern(core_type="aiv", source=HERE/"reduce.cpp", include_dirs=INCLUDES)
def reduce_gemm(partials: pl.Tensor[[S, M, W], pl.FP32], sums: pl.Tensor[[S, M], pl.FP32], logits: pl.Out[pl.Tensor[[M, W], pl.FP32]],
                reduced: pl.Out[pl.Tensor[[M, W], pl.FP32]], ssq: pl.Out[pl.Tensor[[M], pl.FP32]], count: pl.Scalar[pl.INT32]):
    return logits

@pl.jit.extern(core_type="aiv", source=HERE/"split.cpp", include_dirs=INCLUDES)
def split(logits: pl.Tensor[[M, W], pl.FP32], scale: pl.Tensor[[3], pl.FP32], base: pl.Tensor[[W], pl.FP32], pre: pl.Out[pl.Tensor[[M, H], pl.FP32]],
          post: pl.Out[pl.Tensor[[M, H], pl.FP32]], mix: pl.Out[pl.Tensor[[M, H, H], pl.FP32]], count: pl.Scalar[pl.INT32]):
    return pre, post, mix

@pl.jit.extern(core_type="aiv", source=HERE/"sinkhorn.cpp", include_dirs=INCLUDES)
def sinkhorn(mix: pl.Tensor[[M, H, H], pl.FP32], out: pl.Out[pl.Tensor[[M, H, H], pl.FP32]], count: pl.Scalar[pl.INT32]):
    return out

@pl.jit.extern(core_type="aiv", source=HERE/"norm.cpp", include_dirs=INCLUDES)
def normalize(x: pl.Tensor[[M, D], pl.BF16], weight: pl.Tensor[[D], pl.BF16], norm: pl.Out[pl.Tensor[[M, D], pl.BF16]],
              payload: pl.Out[pl.Tensor[[M, D], pl.FP8E4M3FN]], scales: pl.Out[pl.Tensor[[D // 64, PITCH], pl.INT16]], count: pl.Scalar[pl.INT32], pitch: pl.Scalar[pl.INT32]):
    return norm, payload, scales

@pl.jit
def pre_entry(
    x: pl.Tensor[[M, H, D], pl.BF16], incoming: pl.Tensor[[M, H], pl.FP32], function: pl.Tensor[[W, H * D], pl.FP32], scale: pl.Tensor[[3], pl.FP32], base: pl.Tensor[[W], pl.FP32], weight: pl.Tensor[[D], pl.BF16],
    pre: pl.Out[pl.Tensor[[M, H], pl.FP32]], post: pl.Out[pl.Tensor[[M, H], pl.FP32]], mix: pl.Out[pl.Tensor[[M, H, H], pl.FP32]], norm: pl.Out[pl.Tensor[[M, D], pl.BF16]],
    payload: pl.Out[pl.Tensor[[M, D], pl.FP8E4M3FN]], scales: pl.Out[pl.Tensor[[D // 64, PITCH], pl.INT16]],
):
    collapsed = pl.create_tensor([M, D], dtype=pl.BF16)
    partials = pl.create_tensor([S, M, W], dtype=pl.FP32)
    sums = pl.create_tensor([S, M], dtype=pl.FP32)
    logits = pl.create_tensor([M, W], dtype=pl.FP32)
    reduced = pl.create_tensor([M, W], dtype=pl.FP32)
    ssq = pl.create_tensor([M], dtype=pl.FP32)
    raw_mix = pl.create_tensor([M, H, H], dtype=pl.FP32)
    collapsed, _apply = pl.spmd_submit(apply_mix, x, incoming, collapsed, M, core_num=APPLY_WORKERS)
    with pl.spmd(CUBE_WORKERS, sync_start=True, name_hint="prenorm_gemm"):
        partials, sums = project(x, function, partials, sums, M)
    logits, _reduce = pl.spmd_submit(reduce_gemm, partials, sums, logits, reduced, ssq, M, core_num=REDUCE_WORKERS)
    (pre, post, raw_mix), _split = pl.spmd_submit(split, logits, scale, base, pre, post, raw_mix, M, core_num=SPLIT_WORKERS)
    mix, _sinkhorn = pl.spmd_submit(sinkhorn, raw_mix, mix, M, core_num=SINK_WORKERS)
    (norm, payload, scales), _normalize = pl.spmd_submit(normalize, collapsed, weight, norm, payload, scales, M, PITCH, core_num=NORM_WORKERS)
    return pre, post, mix, norm, payload, scales

def golden(tensors):
    args = [tensors[name] for name in ("x", "function", "scale", "base")]
    for output, expected in zip(("pre", "post", "mix"), golden_hc_mixes(*args), strict=True):
        tensors[output].copy_(expected)
    tensors["norm"].copy_(golden_hc_head_norm(tensors["x"], tensors["incoming"], tensors["weight"]))

def check_activation(actual, expected, *, actual_outputs, **kwargs):
    q, _ = quantize_mxfp8_upward_reference(actual_outputs["norm"])
    return torch.equal(actual.view(torch.uint8), q.view(torch.uint8)), "quantized payload mismatch"

def check_scales(actual, expected, *, actual_outputs, **kwargs):
    _, codes = quantize_mxfp8_upward_reference(actual_outputs["norm"])
    expected = codes.view(torch.int16).T
    return torch.equal(actual, expected), "quantized scale layout/value mismatch"

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("-d", type=int, default=0)
    p.add_argument("--compile-only", action="store_true")
    p.add_argument("--artifact")
    p.add_argument("--golden-data")
    p.add_argument("--save-data", action="store_true")
    args = p.parse_args()
    rng = torch.Generator().manual_seed(7)

    def data(name, shape, dtype, scale=1.0):
        return TensorSpec(name, list(shape), dtype,
                          init_value=lambda: (torch.randn(shape, generator=rng) * scale).to(dtype))

    specs = [
        data("x", (M, H, D), torch.bfloat16),
        TensorSpec("incoming", [M, H], torch.float32, 0.25),
        data("function", (W, H * D), torch.float32, 0.01),
        TensorSpec("scale", [3], torch.float32, 0.1),
        data("base", (W,), torch.float32, 0.1),
        data("weight", (D,), torch.bfloat16),
        TensorSpec("pre", [M, H], torch.float32),
        TensorSpec("post", [M, H], torch.float32),
        TensorSpec("mix", [M, H, H], torch.float32),
        TensorSpec("norm", [M, D], torch.bfloat16),
        TensorSpec("payload", [M, D], torch.float8_e4m3fn),
        TensorSpec("scales", [D//64, PITCH], torch.int16),
    ]
    compare = {name: ratio_allclose(atol=2.5e-5, rtol=5e-3) for name in ("pre", "post", "mix")}
    compare["norm"] = ratio_allclose(atol=1e-4, rtol=1.0/128)
    compare["payload"] = check_activation
    compare["scales"] = check_scales
    result = run(fn=pre_entry, specs=specs, golden_fn=golden, compare_fn=compare,
                 a5_default_runtime="host_build_graph",
                 config=dict(device_id=args.d, backend_type="a5", execution_mode=False, enable_chip_swimlane=int(os.environ.get("HC_SWIMLANE", "0"))),
                 compile_only=args.compile_only, runtime_dir=args.artifact, golden_data=args.golden_data, save_data=args.save_data)
    if not result.passed:
        raise SystemExit(result.error or 1)
