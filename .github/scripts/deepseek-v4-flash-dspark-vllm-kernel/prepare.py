# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Prepare the fixed-shape, native-prefill DSpark example on a CPU host."""

import argparse
import hashlib
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

import config
from config import FLASH, NATIVE_DECODE
from pypto import CacheConfig, configure_cache
from pypto._artifact_contract import ArtifactExecutionMode
from pypto.runtime import CompileOptions
from pypto.runtime.kernel.session import KernelConfig


def compile_kernel(directory: Path, phase: str, runtime: str) -> None:
    import decode_fwd_dspark as fused  # noqa: PLC0415
    from prefill_bootstrap_one_l2 import l2_bootstrap_one_l2  # noqa: PLC0415

    directory = directory.resolve()
    if (fused.EP_SIZE, fused.TP_SIZE, fused.LM_HEAD_TP_SIZE, fused.FWD_WEIGHT_BANK_SIZE,
        fused.decode.NATIVE_SINGLE_REQUEST_HBG, fused.dspark.NATIVE_SINGLE_REQUEST_HBG) != (
        NATIVE_DECODE.ranks, NATIVE_DECODE.tp_size, NATIVE_DECODE.lm_head_tp_size, FLASH.num_hidden_layers,
        runtime == "host_build_graph", runtime == "host_build_graph",
    ):
        raise ValueError("DSpark model imports have a different specialization; run prepare.py in a fresh process")
    entry = {"bootstrap": l2_bootstrap_one_l2, "decode": fused.l2_decode_fwd_dspark}[phase]
    configure_cache(CacheConfig(enabled=True, root=directory))
    artifact, _, _ = entry._resolve_compiled(
        (),
        {"config": CompileOptions()},
        allow_signature_mode=True,
        _contract=ArtifactExecutionMode.KERNEL,
        _kernel_config=KernelConfig("a2a3", runtime, 0),
    )
    artifact.load()
    built = artifact._artifact_runtime
    if built is None or artifact.platform != "a2a3" or artifact.runtime_name != runtime:
        raise RuntimeError("DSpark preparation requires a persistent kernel artifact")
    manifest = built.directory / "artifact_manifest.json"
    record = {
        "manifest": str(manifest.relative_to(directory)),
        "sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "phase": phase,
        "platform": artifact.platform,
        "runtime": runtime,
        "request": asdict(NATIVE_DECODE),
    }
    pointer = directory / f".kernel-{os.getpid()}.json"
    pointer.write_text(json.dumps(record))
    pointer.replace(directory / "kernel.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("bootstrap", "decode"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runtime", choices=("tmr", "hbg"), default="tmr")
    args = parser.parse_args()
    runtime = "host_build_graph" if args.runtime == "hbg" else "tensormap_and_ringbuffer"
    # The existing standalone kernels specialize topology at import using their CLI flags.
    topology = [
        "--tp", str(NATIVE_DECODE.tp_size),
        "--ep", str(NATIVE_DECODE.ranks),
        "--dp", str(NATIVE_DECODE.ranks // NATIVE_DECODE.tp_size),
        "--lm-head-tp", str(NATIVE_DECODE.lm_head_tp_size),
        "--weight-bank-size", str(FLASH.num_hidden_layers),
    ]
    original_argv, original_mode = sys.argv, config.NATIVE_SINGLE_REQUEST_HBG
    try:
        sys.argv = [sys.argv[0], *topology]
        config.NATIVE_SINGLE_REQUEST_HBG = args.runtime == "hbg"
        compile_kernel(args.output / args.phase, args.phase, runtime)
    finally:
        sys.argv, config.NATIVE_SINGLE_REQUEST_HBG = original_argv, original_mode


if __name__ == "__main__":
    main()
