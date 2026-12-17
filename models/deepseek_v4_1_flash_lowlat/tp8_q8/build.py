# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""Build the TP8 rank graph and static layer chains without opening an NPU."""

import argparse
import inspect
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from pypto.ir import DistributedConfig
from pypto.ir.compiled_program import _to_torch_dtype
from pypto.runtime import device_runner
from pypto.runtime._prebuilt import BuildKind, prepare_prebuilt

from golden import TensorSpec, run

from ..config import RESIDENT_Q8
from . import decode_fwd_lowlat as decode
from .link import link
from .pack_weights import prepare_weights
from .toolchain import compile_host


def compile_graph(destination, function, specs, *, recurrent=False):
    config = dict(
        backend_type="a5",
        execution_mode=False,
        enable_chip_swimlane=0,
        distributed_config=DistributedConfig(device_ids=list(range(8)), num_sub_workers=0),
    )
    if recurrent:
        config.update(ring_heap=(2 << 30, 2 << 30, 1 << 30, 512 << 20), ring_dep_pool=131072)
    result = run(
        a5_default_runtime="host_build_graph",
        fn=function,
        specs=specs,
        golden_fn=None,
        config=config,
        compile_only=True,
        persistent=recurrent,
        reset_persistent_windows=False,
    )
    if not result.passed:
        raise RuntimeError(result.error)
    shutil.copytree(result.work_dir, destination)
    jobs = int(os.getenv("PYPTO_BUILD_JOBS", "2"))

    def worker_pool(max_workers, *args, **kwargs):
        return ThreadPoolExecutor(min(jobs, max_workers), *args, **kwargs)

    # One CCEC process per kernel can otherwise saturate the build host.
    with patch.object(device_runner, "ThreadPoolExecutor", worker_pool):
        prepare_prebuilt(destination, "a5", BuildKind.DISTRIBUTED)


def compile_decode(output):
    specs = decode.build_tensor_specs()
    compile_graph(output / "step", decode.decode_fwd_lowlat, specs, recurrent=True)
    pack_specs = [
        TensorSpec(name, list(p.annotation.shape), _to_torch_dtype(p.annotation.dtype))
        for name, p in inspect.signature(prepare_weights._func).parameters.items()
    ]
    compile_graph(output / "weights", prepare_weights, pack_specs)
    return specs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resident-q8", action="store_true", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not RESIDENT_Q8:
        parser.error("use a fresh interpreter for --resident-q8")
    output = args.output.resolve()
    output.mkdir(parents=True, mode=0o700)
    compile_host(output)
    specs = compile_decode(output)
    link(output, specs)


if __name__ == "__main__":
    main()
