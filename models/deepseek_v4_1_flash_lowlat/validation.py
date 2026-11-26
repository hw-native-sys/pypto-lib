# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Shared CLI and offline compile validation for batch-one operators."""

import argparse
from pathlib import Path

import torch
from golden import ScalarSpec, normalize_config
from models.deepseek_v4_1_flash_lowlat.decode_shapes import DecodeShape, TP_CHOICES, VERIFY_ROWS
from pypto.ir import DistributedConfig
from pypto.pypto_core import passes
from pypto.runtime.device_runner import _compile_and_assemble


def validate(entry, build, check, *, distributed=False):
    """Run independent CPU checks, PyPTO codegen, or CCEC assembly."""
    parser = argparse.ArgumentParser(description=entry.__doc__)
    parser.add_argument("-p", "--platform", choices=["a5"], default="a5")
    parser.add_argument("--tp", type=int, choices=TP_CHOICES, default=8)
    parser.add_argument("--rows", type=int, choices=VERIFY_ROWS, default=6)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--runtime", choices=["percounter", "tmr"], default="percounter")
    parser.add_argument("--offline", action="store_true", help="Compile and link kernels with CCEC")
    args = parser.parse_args()
    geometry = DecodeShape(args.tp, args.rows)
    if not args.compile_only and not args.offline:
        check(geometry)
        print(f"CPU golden checks passed (TP{geometry.tp}, rows={geometry.rows})")
        return
    cfg = {"backend_type": args.platform}
    if distributed:
        cfg["distributed_config"] = DistributedConfig(device_ids=list(range(args.tp)))
    samples = [
        spec.to_python() if isinstance(spec, ScalarSpec) else torch.empty(spec.shape, dtype=spec.dtype)
        for spec in build(geometry)
    ]
    runtime = (passes.RuntimeKind.HOST_BUILD_GRAPH if args.runtime == "percounter"
               else passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER)
    with passes.PassContext([], runtime=runtime):
        artifact = entry.compile(*samples, config=normalize_config(cfg))
    print(f"PyPTO/PTOAS compilation passed: {artifact.output_dir}")
    if args.offline:
        units = sorted(Path(artifact.output_dir).rglob("kernel_config.py"))
        if not units:
            raise RuntimeError("no kernel_config.py found in the compiled graph")
        for unit in units:
            _compile_and_assemble(unit.parent, args.platform)
            print(f"CCEC compilation and linking passed: {unit.parent}")
