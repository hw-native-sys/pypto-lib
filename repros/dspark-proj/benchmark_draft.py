# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Compare dspark-proj in PyPTO against the DeepInfer C++ kernel schedule."""

import argparse
import os
import re
import sys
from pathlib import Path

import pypto.language as pl
import torch
from pypto.runtime.device_runner import _compile_and_assemble

from golden import TensorSpec, ratio_allclose, run

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "models/deepseek_v4_1_flash"))

from dspark_drafter import D, MAIN_IN, MX_GROUP, T_DYN, dspark_proj, dspark_proj_tiling  # noqa: E402
from gemm import golden_gemm_bf16_via_mxfp8_to_bf16_sequential  # noqa: E402
from quant import generate_mxfp8_weight_kn, quantize_mxfp8_upward_reference, unpack_mx_scale_codes  # noqa: E402

K_GROUPS = MAIN_IN // MX_GROUP
K_PAIRS = K_GROUPS // 2
CASES = (32, 64, 128, 256)


def pypto_projection(rows):
    m_tile, mad_n, n_pad, scale_k = dspark_proj_tiling(rows)

    @pl.jit(auto_scope=False)
    def projection(
        hidden: pl.Tensor[[T_DYN, MAIN_IN], pl.BF16],
        weight: pl.Tensor[[D, MAIN_IN], pl.FP8E4M3FN],
        scale: pl.Tensor[[K_GROUPS, D], pl.FP8E8M0],
        output: pl.Out[pl.Tensor[[T_DYN, D], pl.BF16]],
    ):
        hidden.bind_dynamic(0, T_DYN)
        output.bind_dynamic(0, T_DYN)
        tokens = pl.cast(pl.tensor.dim(hidden, 0), pl.INT32)
        dspark_proj(hidden, weight, scale, output, tokens, m_tile, mad_n, n_pad, scale_k, True)
        return output

    return projection


def deepinfer_projection(include_dirs):
    @pl.jit.extern(core_type="aiv", source=HERE / "deepinfer_quant.cpp", include_dirs=include_dirs)
    def quant(hidden: pl.Tensor, payload: pl.Out[pl.Tensor], activation_scale: pl.Out[pl.Tensor]):
        ...

    @pl.jit.extern(core_type="aic", source=HERE / "deepinfer_gemm.cpp", include_dirs=include_dirs)
    def gemm(
        payload: pl.Tensor, weight: pl.Tensor, activation_scale: pl.Tensor,
        scale: pl.Tensor, output: pl.Out[pl.Tensor],
    ):
        ...

    @pl.jit(auto_scope=False)
    def projection(
        hidden: pl.Tensor[[T_DYN, MAIN_IN], pl.BF16],
        weight: pl.Tensor[[D, MAIN_IN], pl.FP8E4M3FN],
        scale: pl.Tensor[[K_PAIRS, D], pl.INT16],
        payload: pl.Out[pl.Tensor[[T_DYN, MAIN_IN], pl.FP8E4M3FN]],
        activation_scale: pl.Out[pl.Tensor[[K_PAIRS, T_DYN], pl.INT16]],
        output: pl.Out[pl.Tensor[[T_DYN, D], pl.BF16]],
    ):
        hidden.bind_dynamic(0, T_DYN)
        payload.bind_dynamic(0, T_DYN)
        activation_scale.bind_dynamic(1, T_DYN)
        output.bind_dynamic(0, T_DYN)
        with pl.spmd(64, name_hint="deepinfer_quant"):
            quant(hidden, payload, activation_scale)
        with pl.spmd(32, name_hint="deepinfer_proj"):
            gemm(payload, weight, activation_scale, scale, output)
        return payload, activation_scale, output

    return projection


def deepgemm_adapter(checkout, output):
    """Prepare the upstream header with the PyPTO entry ABI and C++17 syntax."""
    include = checkout.resolve() / "deep_gemm/include"
    upstream = include / "deep_gemm"
    overlay = output / "include"
    header = (upstream / "fp8_gemm.hpp").read_text()
    entry = "__global__ __mix__(1, kDirectStore ? 0 : 2) void fp8_gemm_impl("
    assert header.count(entry) == 1, "Use the documented DeepGEMM-Ascend revision"
    header = header.replace(entry, "__aicore__ inline void fp8_gemm_impl(")
    header = header.replace("epilogue::Args epilogue_args\n", "epilogue::Args epilogue_args, uint32_t worker\n")
    header = header.replace("scheduler(block_idx,", "scheduler(worker,")
    operators = (upstream / "epilogue/operators.hpp").read_text()
    operators, count = re.subn(r"template <typename P>\nconcept ParamsType = requires \{[^}]+\};\n", "", operators)
    assert count == 1, "Use the documented DeepGEMM-Ascend revision"
    operators = operators.replace("template <ParamsType P", "template <typename P")
    (overlay / "deep_gemm/epilogue").mkdir(parents=True, exist_ok=True)
    (overlay / "deep_gemm/fp8_gemm.hpp").write_text(header)
    (overlay / "deep_gemm/epilogue/operators.hpp").write_text(operators)
    cann = Path(os.environ["ASCEND_HOME_PATH"])
    return (overlay, include, *(cann / path for path in ("asc", "asc/include", "asc/include/basic_api", "include")))


def specs(impl, rows):
    inputs = [
        TensorSpec("hidden", (rows, MAIN_IN), torch.bfloat16),
        TensorSpec("weight", (D, MAIN_IN), torch.float8_e4m3fn),
    ]
    if impl == "deepinfer":
        inputs.extend([
            TensorSpec("scale", (K_PAIRS, D), torch.int16),
            TensorSpec("payload", (rows, MAIN_IN), torch.float8_e4m3fn),
            TensorSpec("activation_scale", (K_PAIRS, rows), torch.int16),
        ])
    else:
        inputs.append(TensorSpec("scale", (K_GROUPS, D), torch.float8_e8m0fnu))
    return [*inputs, TensorSpec("output", (rows, D), torch.bfloat16)]


def save_fixture(folder, inputs, outputs):
    for direction, tensors in (("in", inputs), ("out", outputs)):
        dest = folder / direction
        dest.mkdir(parents=True, exist_ok=True)
        for name, tensor in tensors.items():
            torch.save(tensor, dest / f"{name}.pt")


def pair_major(codes):
    pairs = codes.reshape(K_PAIRS, 2, -1).transpose(1, 2).contiguous()
    return pairs.view(torch.int16).squeeze(-1)


def prepare(args):
    includes = deepgemm_adapter(args.deepgemm, args.artifacts)
    native = deepinfer_projection(includes)
    weight_kn, scale = generate_mxfp8_weight_kn(D, MAIN_IN, 0.01, seed=17)
    weight = weight_kn.T.contiguous()
    native_scale = pair_major(unpack_mx_scale_codes(scale, side="b"))
    for rows in args.rows:
        hidden = torch.randn(rows, MAIN_IN, generator=torch.Generator().manual_seed(21)).bfloat16()
        output = golden_gemm_bf16_via_mxfp8_to_bf16_sequential(hidden, weight_kn, scale, scale_alg=1)
        payload, codes = quantize_mxfp8_upward_reference(hidden)
        activation_scale = pair_major(codes.reshape(rows, K_GROUPS).T.contiguous())
        for impl, fn in (("pypto", pypto_projection(rows)), ("deepinfer", native)):
            case = args.artifacts / f"{impl}-m{rows}"
            inputs = {"hidden": hidden, "weight": weight, "scale": scale if impl == "pypto" else native_scale}
            outputs = {"output": output}
            if impl == "deepinfer":
                outputs.update(payload=payload, activation_scale=activation_scale)
            save_fixture(case / "data", inputs, outputs)
            result = run(
                fn=fn, specs=specs(impl, rows), config={"backend_type": "a5", "execution_mode": False},
                compile_only=True, a5_default_runtime="host_build_graph",
            )
            if not result.passed:
                raise SystemExit(result.error)
            artifact = result.work_dir.resolve()
            _compile_and_assemble(artifact, "a5")
            (case / "artifact").write_text(f"{artifact}\n")
            print(f"Prepared {impl} M={rows}", flush=True)


def equal_bytes(actual, expected, **_context):
    matches = torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))
    return matches, "" if matches else "Raw element bytes differ"


def benchmark(args):
    output_compare = ratio_allclose(atol=0.01, rtol=1 / 128)
    for rows in args.rows:
        for impl in ("pypto", "deepinfer"):
            case = args.artifacts / f"{impl}-m{rows}"
            fn = pypto_projection(rows) if impl == "pypto" else deepinfer_projection(())
            compares = {"output": output_compare}
            if impl == "deepinfer":
                compares.update(payload=equal_bytes, activation_scale=equal_bytes)
            print(f"Benchmark {impl} M={rows}", flush=True)
            result = run(
                fn=fn, specs=specs(impl, rows), golden_data=str(case / "data"),
                compare_fn=compares, runtime_dir=(case / "artifact").read_text().strip(),
                config={"backend_type": "a5", "execution_mode": False, "device_id": args.device},
                a5_default_runtime="host_build_graph",
            )
            if not result.passed:
                raise SystemExit(result.error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("--rows", type=int, nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--deepgemm", type=Path, help="Prepare with a DeepGEMM-Ascend checkout")
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    args.artifacts = args.artifacts.resolve()
    torch.set_num_threads(4)
    if args.deepgemm:
        prepare(args)
    else:
        benchmark(args)


if __name__ == "__main__":
    main()
