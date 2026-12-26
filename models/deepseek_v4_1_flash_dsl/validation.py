# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run bounded single-token cases on one A5 with the repository golden harness."""

import argparse
from collections.abc import Callable, Iterable

import torch
from golden import ScalarSpec, TensorSpec, run


def operator_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("-p", "--platform", choices=["a5"], default="a5")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--sim", action="store_true")
    parser.add_argument("--enable-chip-swimlane", type=int, nargs="?", const=1, default=0, choices=range(5))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compile-only", action="store_true")
    mode.add_argument("--runtime-dir", help="Replay a compiled artifact with fresh inputs and Golden checks")
    return parser


def run_operator(
    args: argparse.Namespace, kernel, golden_fn: Callable,
    cases: Iterable[tuple[str, list[TensorSpec | ScalarSpec]]],
    *, rtol: float = 0, atol: float = 0, compare_fn: dict[str, Callable] | None = None,
    return_tensors: bool = False,
) -> dict[str, torch.Tensor] | None:
    """Validate each case and optionally return the last case's host buffers."""
    outputs = None
    config = dict(
        backend_type=args.platform, device_id=args.device, execution_mode=args.sim,
        enable_chip_swimlane=args.enable_chip_swimlane,
    )
    for label, specs in cases:
        print(f"Running {label}", flush=True)
        result = run(
            fn=kernel, specs=specs, golden_fn=golden_fn, config=config,
            compile_only=args.compile_only, runtime_dir=args.runtime_dir,
            rtol=rtol, atol=atol, compare_fn=compare_fn, return_tensors=return_tensors,
        )
        if not result.passed:
            raise SystemExit(result.error or f"Validation failed for {label}")
        # All cases of an entry share the same signature and runtime parameters.
        if args.compile_only:
            print(result.work_dir)
            break
        outputs = result.tensors
    return outputs
