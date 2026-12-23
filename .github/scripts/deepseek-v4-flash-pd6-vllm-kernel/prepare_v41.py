# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Prepare the A5 V4.1 Flash DSpark rank kernel in a fresh CPU process."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parents[3] / "models" / "deepseek_v4_1_flash_pd6"
LAYOUTS = ("banked", "native_w13")


def specialize(layout: str):
    """Set import-time geometry for both the compiler and the vLLM rank."""
    if layout not in LAYOUTS:
        raise ValueError(f"Unknown routed W13 layout {layout!r}")
    from pd6_geometry import serving_geometry

    width, batch = serving_geometry()
    argv = sys.argv
    try:
        sys.argv = [argv[0], "--ep", "8", "--cp", "1", "--lm-head-tp", "1", "--decode-batch", str(batch)]
        import config as model

        if Path(model.__file__).resolve().parent != MODEL_DIR:
            raise ValueError("Expected the V4.1 model directory first on PYTHONPATH")
        sys.argv.extend([
            "--weight-bank-size", str(model.FLASH.num_hidden_layers),
            "--draft-weight-bank-size", str(model.DSPARK_DRAFT_LAYERS),
            "--experts-per-rank", str(model.FLASH.n_routed_experts // model.EP_SIZE),
            "--draft-experts-per-rank", str(model.DSPARK_N_ROUTED_EXPERTS // model.EP_SIZE),
            "--no-packed-routed-weights", "--routed-w13-layout", layout,
            "--engram-storage", "device", "--engram-table-rows", str(max(model.FLASH.engram_num_embeddings)),
        ])
        import decode_fwd_dspark as fused
        for module in (fused, fused.target_fwd, fused.draft):
            if Path(module.__file__).resolve().parent != MODEL_DIR:
                raise RuntimeError("Mixed upstream and PD6 model imports in the same interpreter")
        if fused.draft.STATE_DRAFT_WRITE_START != 9:
            raise ValueError("PD6 draft boundary column mismatch")
    finally:
        sys.argv = argv

    target = fused.target_fwd
    draft = fused.draft
    if (
        (model.EP_SIZE, model.CP_SIZE, model.LM_HEAD_TP_SIZE, model.DECODE_BATCH, model.DSPARK_SPEC_TOKENS)
        != (8, 1, 1, batch, width)
        or (target.WEIGHT_BANK_SIZE, target.N_LOCAL_EXPERTS) != (40, 48)
        or (draft.DRAFT_WEIGHT_BANK_SIZE, draft.N_LOCAL_EXPERTS) != (3, 16)
        or target.NATIVE_W13 != (layout == "native_w13")
        or target.PACK_ROUTED_WEIGHTS or draft.PACK_ROUTED_WEIGHTS
        or target.ENGRAM_ROWS < max(model.FLASH.engram_num_embeddings)
    ):
        raise ValueError("V4.1 was imported with incompatible geometry or weights. Use a fresh process.")
    return fused


def check_layout(artifact, fused, layout: str) -> None:
    """Check the restored signature before publishing the manifest pointer."""
    from golden.runner import _strip_ssa_suffix
    from pypto.pypto_core import DataType
    from pypto.pypto_core.ir import ParamDirection

    if layout not in LAYOUTS or artifact.metadata is None:
        raise ValueError("Expected V4.1 layout and compiled parameter metadata")
    params = {_strip_ssa_suffix(p.name): p for p in artifact.metadata.parameters}
    if len(params) != len(artifact.metadata.parameters):
        raise ValueError("Duplicate compiled parameter names after SSA normalization")
    target = fused.target_fwd
    native = layout == "native_w13"
    expected = {
        "routed_w1": (1920, 1 if native else target.MX_W1_PACKED_ROWS, 128),
        "routed_w3": (1920, 1 if native else target.MX_W3_PACKED_ROWS, 128),
        "routed_w2": (1920, 1 if native else target.MX_W2_PACKED_ROWS, 128),
        "draft_routed_w1": (3, 16, target.MX_W1_PACKED_ROWS, 128),
        "draft_routed_w3": (3, 16, target.MX_W3_PACKED_ROWS, 128),
    }
    if any(name.startswith("engram_") for name in params) or "forced_accept_counts" in params:
        raise ValueError("An Engram-off, real-rejection graph is required")
    for name, shape in expected.items():
        p = params.get(name)
        if (
            p is None or tuple(p.shape or ()) != shape or p.dtype != DataType.UINT8 or p.direction != ParamDirection.In
            or p.layout != "ND" or p.is_distributed
        ):
            raise ValueError(f"Expected a read-only local UINT8 {name} with shape {shape}")


def compile_kernel(directory: Path, layout: str) -> str:
    from pypto import CacheConfig, configure_cache
    from pypto._artifact_contract import ArtifactExecutionMode
    from pypto.runtime import CompileOptions
    from pypto.runtime.kernel.session import KernelConfig

    fused = specialize(layout)
    directory = directory.resolve()
    configure_cache(CacheConfig(enabled=True, root=directory))
    with fused.engram_projection_codegen():
        artifact, _, _ = fused.l2_decode_fwd_dspark_kernel._resolve_compiled(
            (), {"config": CompileOptions()}, allow_signature_mode=True,
            _contract=ArtifactExecutionMode.KERNEL,
            _kernel_config=KernelConfig("a5", "host_build_graph", 0),
        )
    if artifact._artifact_runtime is None:
        raise RuntimeError("No persistent generated graph. Check input paths before compiling kernels.")
    print("Persistent generated graph available", flush=True)
    artifact.load()
    built = artifact._artifact_runtime
    if built is None or (artifact.platform, artifact.runtime_name) != ("a5", "host_build_graph"):
        raise RuntimeError("Expected a persistent A5 HBG kernel artifact")
    check_layout(artifact, fused, layout)
    manifest = built.directory / "artifact_manifest.json"
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    record = {
        "manifest": str(manifest.relative_to(directory)), "sha256": digest,
        "phase": "decode", "platform": artifact.platform, "runtime": artifact.runtime_name,
        "routed_w13_layout": layout, "draft_write_start_column": fused.draft.STATE_DRAFT_WRITE_START,
        "request": {
            "model": "DeepseekV41ForCausalLM", "ranks": fused.EP_SIZE, "cp_size": 1,
            "lm_head_tp_size": fused.LM_HEAD_TP_SIZE, "decode_batch": fused.DECODE_BATCH,
            "draft_tokens": fused.ROWS - 1, "engram_table_rows": [],
            "packed_routed_weights": False,
        },
    }
    pointer = directory / f".kernel-{os.getpid()}.json"
    pointer.write_text(json.dumps(record))
    pointer.replace(directory / "kernel.json")
    return digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--routed-w13-layout", choices=LAYOUTS, default="banked")
    args = parser.parse_args()
    print(compile_kernel(args.output / "decode", args.routed_w13_layout))


if __name__ == "__main__":
    main()
