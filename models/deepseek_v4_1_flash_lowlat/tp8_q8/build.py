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

import pypto.language as pl
from pypto.ir import DistributedConfig
from pypto.ir.compiled_program import _to_torch_dtype
from pypto.runtime import device_runner
from pypto.runtime._prebuilt import BuildKind, prepare_prebuilt

from golden import TensorSpec, run

from ..config import RESIDENT_Q8, TP_SIZE
from . import INCLUDES, KERNELS
from . import decode_fwd_lowlat as decode
from .layout import DEFAULT_CAPACITY, STEPS, VERIFY_ROWS
from .link import compile_host, link

TARGET_EXPERTS = 15360


@pl.jit.extern(core_type="aiv", source=KERNELS / "pack_weights.cpp", include_dirs=INCLUDES)
def repack(a: pl.InOut[pl.Tensor], b: pl.InOut[pl.Tensor], n: pl.Scalar[pl.INT32]): ...


@pl.jit(auto_scope=False)
def placement(
    u: pl.InOut[pl.Tensor[[TARGET_EXPERTS, 5, 2, 2560, 64], pl.UINT8]],
    d: pl.InOut[pl.Tensor[[TARGET_EXPERTS, 20, 320, 128], pl.UINT8]],
    p: pl.InOut[pl.Tensor[[384, 5, 2, 2560, 64], pl.UINT8]],
    q: pl.InOut[pl.Tensor[[3, 128, 20, 320, 128], pl.UINT8]],
):
    with pl.spmd(64, name_hint="init_main"):
        repack(u, d, pl.cast(TARGET_EXPERTS, pl.INT32))
    with pl.spmd(64, name_hint="init_probe"):
        repack(p, q, pl.cast(384, pl.INT32))
    return u, d, p, q


@pl.jit.host
def prepare_weights(
    u: pl.InOut[pl.Tensor[[TP_SIZE, TARGET_EXPERTS, 5, 2, 2560, 64], pl.UINT8]],
    d: pl.InOut[pl.Tensor[[TP_SIZE, TARGET_EXPERTS, 20, 320, 128], pl.UINT8]],
    p: pl.InOut[pl.Tensor[[TP_SIZE, 384, 5, 2, 2560, 64], pl.UINT8]],
    q: pl.InOut[pl.Tensor[[TP_SIZE, 3, 128, 20, 320, 128], pl.UINT8]],
):
    for r in pl.range(TP_SIZE):
        placement(u[r], d[r], p[r], q[r], device=r)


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


def compile_decode(output, capacity):
    specs = decode.build_tensor_specs(capacity)
    pack_specs = [
        TensorSpec(name, list(p.annotation.shape), _to_torch_dtype(p.annotation.dtype))
        for name, p in inspect.signature(prepare_weights._func).parameters.items()
    ]
    compile_graph(output / "weights", prepare_weights, pack_specs)
    for sampled in (False, True):
        profile = output
        if sampled:
            profile = output / "sampled"
            profile.mkdir()
            # Reuse the runtime and weight placement from the same build.
            # The two PyPTO graphs own separate schedules and argument views.
            for name in ("libinspect.so", "libhost_runtime.so", "resident"):
                (profile / name).symlink_to(Path("..") / name)
        program = decode.decode_fwd_lowlat.specialize(full_distributions=sampled)
        compile_graph(profile / "step", program, specs, recurrent=True)
        link(profile, specs, placement=output / "weights")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resident-q8", action="store_true", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--max-seq-len",
        type=int,
        default=DEFAULT_CAPACITY,
        help="physical RoPE and KV capacity shared by all requests, including decode headroom",
    )
    args = parser.parse_args()
    if not RESIDENT_Q8:
        parser.error("use a fresh interpreter for --resident-q8")
    if not (STEPS + 1) * VERIFY_ROWS <= args.max_seq_len <= decode.FLASH.max_position_embeddings:
        parser.error("capacity must cover one complete group and fit the model position range")
    output = args.output.resolve()
    output.mkdir(parents=True, mode=0o700)
    compile_host(output)
    compile_decode(output, args.max_seq_len)


if __name__ == "__main__":
    main()
