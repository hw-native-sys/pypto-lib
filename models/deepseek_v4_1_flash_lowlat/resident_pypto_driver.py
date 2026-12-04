# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Manifest and preparation for the resident direct A5 image."""

import os
from pathlib import Path
from typing import TYPE_CHECKING

from .resident_native_abi import ABI_SCHEMA

if TYPE_CHECKING:
    from .pypto_direct_resident import DirectResidentArtifact, DirectResidentManifest

_MODEL = Path(__file__).resolve().parent
_GENERATED = (
    "draft", "engram", "hc_cached", "merge", "mesh_ub", "prepare", "source", "state",
)
_SYMBOLS = ("DsparkResidentSegment", "DsparkResidentDispatch", "launch_resident_cycle", "launch_resident_dispatch")


def manifest(
    generated: Path, bridge: Path, *, timing_mode: str = "production", extra_flags: tuple[str, ...] = (),
    output_dir: Path | None = None, pypto_leaves: bool = True,
) -> "DirectResidentManifest":
    """Bind the ordered champion build inputs and freeze its typed host ABI."""
    from simpler_setup.environment import PROJECT_ROOT

    from .pypto_direct_resident import DirectResidentManifest

    extra_flags = (*extra_flags, "-DDSPARK_RESIDENT_MERGE_ROW_HEAD")
    leaf_inputs = {}
    if pypto_leaves:
        from .resident_pypto_leaves import leaf_specs

        leaf_inputs["leaves"] = leaf_specs()
        extra_flags = (*extra_flags, "-DDSPARK_RESIDENT_PYPTO_LEAVES")

    return DirectResidentManifest(
        device_sources=(_MODEL / "resident_native_device.cpp",),
        host_sources=(_MODEL / "resident_native_host.cpp", PROJECT_ROOT / "src/common/task_interface/assert_compat.cpp"),
        include_dirs=(_MODEL / "kernels", bridge, generated),
        generated_headers=tuple(generated / f"resident_native_generated_{name}.hpp" for name in _GENERATED),
        abi_schema=ABI_SCHEMA,
        symbol_prefix="dspark",
        symbols=_SYMBOLS,
        extra_flags=extra_flags,
        timing_mode=timing_mode,
        output_dir=output_dir,
        build_jobs=int(os.environ.get("PYPTO_BUILD_JOBS", "16")),
        host_flags=("-DDSPARK_RESIDENT_PYPTO_BINDING",),
        device_abi_probe=_MODEL / "resident_native_abi_check.cpp",
        **leaf_inputs,
    )


def build_resident() -> "DirectResidentArtifact":
    """Resolve the prepared resident generated headers and launch barrier."""
    from .pypto_direct_resident import build_direct_resident

    generated = os.getenv("DSPARK_RESIDENT_GENERATED_DIR") or os.getenv("WAVE34F_GENERATED")
    bridge = os.getenv("DSPARK_RESIDENT_BRIDGE_DIR")
    if not bridge and (scratch := os.getenv("DSPARK_SCRATCH_DIR")):
        bridge = str(Path(scratch) / "cycle/bridge")
    if not generated or not bridge:
        raise ValueError("Set DSPARK_RESIDENT_GENERATED_DIR and DSPARK_RESIDENT_BRIDGE_DIR for resident")
    timing = os.getenv("DSPARK_RESIDENT_TIMING_MODE", "production")
    selection = os.getenv("DSPARK_STAGE2_PYPTO_LEAVES", "1")
    if selection not in ("0", "1"):
        raise ValueError(f"DSPARK_STAGE2_PYPTO_LEAVES must be 0 or 1, got {selection!r}")
    return build_direct_resident(manifest(Path(generated), Path(bridge), timing_mode=timing,
                                          pypto_leaves=selection == "1"))
