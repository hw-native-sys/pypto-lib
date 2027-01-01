# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Compile the original lowlat host entry and check its ABI before each replay."""

from __future__ import annotations

from copy import copy
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import tempfile

from .scenario import ACCEPT, DRAFT_TOKENS, HOST_FEEDBACK, TP, VALID_ACCEPTS, WIDTH

SIMPLER_COMMIT = Path(__file__).with_name("simpler.pin").read_text(encoding="ascii").strip()
MODEL = "deepseek_v4_1_flash_lowlat"
ROOT = Path(os.environ.get("V41_LOWLAT_LIB_ROOT", Path(__file__).resolve().parents[2])).resolve()


def check_simpler():
    """Bind compilation and dispatch to the selected native Simpler build."""
    from pypto.runtime.runtime_pin import check_runtime_pin, runtime_tree_is_dirty

    status = check_runtime_pin()
    if (status.installed != SIMPLER_COMMIT or status.expected not in (None, SIMPLER_COMMIT)
            or runtime_tree_is_dirty(status)):
        raise ValueError(
            f"Lowlat requires Simpler {SIMPLER_COMMIT}, found native {status.installed}, "
            f"checkout {status.expected}. Install the pinned A5 runtime from a clean checkout."
        )
    print(f"Lowlat Simpler {status.installed}", flush=True)


def _check_route_slots(target, draft):
    """Reject older graphs that can overflow when every verification row routes differently."""
    for rows, module, field in ((WIDTH, target, "TARGET_ROUTE_SLOTS"), (DRAFT_TOKENS, draft, "DRAFT_ROUTE_SLOTS")):
        slots = getattr(module, field, getattr(module, "ROUTE_SLOTS", 0))
        if slots < rows * module.TOPK or slots % 8:
            raise ValueError(f"Insufficient aligned MoE capacity for {rows} rows and Top{module.TOPK}")


def routed_layout(version_mode, requested):
    """Select the routed weight layout for the requested source lock.

    The feeef1fb fixed model uses the NZ pack as its low-latency weight
    contract. Older fixed locks may still select native weights explicitly.
    """
    layout = requested or ("nz" if version_mode == "latest" else "native")
    if layout not in ("native", "nz"):
        raise ValueError("Lowlat routed layout must be native or nz")
    return layout


def has_latency_replay(entry) -> bool:
    """Return True when the host entry accepts a compile-time latency_replay constexpr."""
    func = getattr(entry, "_func", None)
    return func is not None and "latency_replay" in inspect.signature(func).parameters


def replay_accept(model) -> int:
    """Resolve steady-step replay token count: 6 (5 drafts + target) on PR #2418+, 5 on legacy."""
    entry = getattr(model, "decode_fwd_lowlat", None)
    if entry is not None and has_latency_replay(entry):
        accept = getattr(model, "REPLAY_TOKENS", None)
        if type(accept) is not int or accept not in VALID_ACCEPTS:
            raise ValueError(f"Unsupported lowlat replay acceptance {accept!r}")
        return accept
    return ACCEPT


def load_entry(tp: int, mode: str, storage="host", *, layout="native"):
    """Set import-time dimensions without exposing the driver flags to the model parser."""
    if tp != TP or mode != "real" or storage not in ("device", "host") or layout not in ("native", "nz"):
        raise ValueError("Lowlat requires TP8 and real weights")
    banks = (40, 3, 384016682)
    if str(ROOT) not in sys.path[:1]:
        sys.path.insert(0, str(ROOT))
    before = sys.argv
    try:
        sys.argv = [
            before[0], "--lowlat-fixed-five", "--spec-tokens", str(DRAFT_TOKENS),
            "--tp", str(tp), "--weight-bank-size", str(banks[0]),
            "--draft-weight-bank-size", str(banks[1]), "--engram-table-rows", str(banks[2]),
            "--engram-storage", storage, *(["--routed-layout", "nz"] if layout == "nz" else []),
        ]
        from models.deepseek_v4_1_flash_lowlat import config, decode_fwd_lowlat as model, dspark_drafter, target_layers
    finally:
        sys.argv = before
    if Path(model.__file__).resolve().parent != ROOT / "models" / MODEL:
        raise ValueError(f"Loaded the wrong lowlat checkout. Expected {ROOT}")
    expected = (tp, 1, WIDTH, 384, 128, *banks[:2], (banks[2] + tp - 1) // tp, storage)
    actual = (
        config.TP_SIZE, config.DECODE_BATCH, config.DECODE_SEQ, config.N_EXPERTS, config.DRAFT_EXPERTS,
        config.WEIGHT_BANK_SIZE, config.DRAFT_WEIGHT_BANK_SIZE, model.ENGRAM_SHARD_ROWS, model.ENGRAM_STORAGE,
    )
    if has_latency_replay(model.decode_fwd_lowlat):
        replay_ok = (
            getattr(config, "REPLAY_DRAFTS", None) == ACCEPT
            and getattr(config, "REPLAY_TOKENS", None) == ACCEPT + 1
            and getattr(model, "REPLAY_TOKENS", None) == ACCEPT + 1
        )
    else:
        replay_ok = getattr(config, "FIXED_ACCEPT", None) == ACCEPT
    # PR2198's model keeps NZ packing in the weight adapter and does not
    # expose a ROUTED_NZ import-time flag.  Enforce it when a newer model
    # provides the flag, while allowing the PR2198 model to use the requested
    # NZ weight pack.
    routed_nz = getattr(config, "ROUTED_NZ", None)
    if (not replay_ok or actual != expected
            or (routed_nz is not None and routed_nz != (layout == "nz"))
            or getattr(config, "GREEDY_DECODE", False)):
        raise ValueError(f"Start a fresh process for the requested {layout} model dimensions {expected}, got {actual}")
    if layout == "nz":
        # The PR2198 model predates the optional fusion capability markers.
        # Newer model trees expose them and are checked when present.
        fusion_markers = (
            getattr(target_layers, "FUSE_ATTN_MESH_MOE", None),
            getattr(target_layers, "FUSE_MOE_MESH_REUSE_ATTN", None),
            getattr(dspark_drafter, "FUSE_DSPARK_TP8", None),
        )
        if all(marker is not None for marker in fusion_markers) and not all(fusion_markers):
            raise ValueError("TP8 NZ requires fused target MoE, reuse attention and DSpark")
    _check_route_slots(target_layers, dspark_drafter)
    return model


def rank_arrays(storage):
    return storage == "device" and os.environ.get("V41_EVAL_VERSION_MODE") == "latest"


def _rank_entry(entry):
    """Keep the native SPMD entry when the model already declares per-rank tensors."""
    from scripts.v41_dspark_eval.resident_abi import as_rank_arrays

    slots = inspect.signature(entry._func).parameters["slot_ids"].annotation
    if getattr(slots, "extent", None) is None:
        return as_rank_arrays(entry, frozenset(HOST_FEEDBACK))
    if slots.extent != TP:
        raise ValueError(f"Expected {TP} slot_id shards, got {slots.extent}")
    return entry


def build_key(tp: int, mode: str, storage="host", *, layout="native", fixed_accept=ACCEPT, natural=False) -> str:
    from pypto.jit._toolchain import capture_toolchain

    if natural:
        variant = "natural-k7"
    else:
        if type(fixed_accept) is not int or fixed_accept not in VALID_ACCEPTS:
            raise ValueError(f"Unsupported fixed acceptance {fixed_accept!r}")
        variant = f"fixed-k7-accept{fixed_accept}"
    tools = capture_toolchain("a5", "host_build_graph")
    if not tools.usable:
        raise RuntimeError(f"Cannot identify A5 toolchain: {tools.failures}")
    digest = hashlib.sha256(f"{MODEL}:{variant}:{SIMPLER_COMMIT}:{tp}:{mode}:{tools.digest}".encode())
    digest.update(f":routed={layout}".encode())
    if rank_arrays(storage):
        from scripts.v41_dspark_eval import resident_abi

        digest.update(inspect.getsource(_rank_entry).encode())
        digest.update(Path(resident_abi.__file__).read_bytes())
        digest.update(repr(HOST_FEEDBACK).encode())
    elif os.environ.get("V41_EVAL_VERSION_MODE") == "latest":
        from scripts.v41_dspark_eval.runtime import GROUP_REWRITE_VERSION

        digest.update(f":{GROUP_REWRITE_VERSION}".encode())
    if storage == "device":
        digest.update(Path(__file__).with_name("device_entry.py").read_bytes())
    for folder in (ROOT / "models" / MODEL, ROOT / "golden"):
        for path in sorted(folder.rglob("*")):
            if path.suffix in {".py", ".cpp", ".h", ".hpp", ".inc", ".cc"}:
                digest.update(str(path.relative_to(ROOT)).encode() + b"\0")
                digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def run_config(devices, **options):
    from pypto.ir import DistributedConfig
    from pypto.runtime import RunConfig

    return RunConfig(
        platform="a5", enable_chip_swimlane=0,
        distributed_config=DistributedConfig(device_ids=list(devices), runtime="host_build_graph", num_sub_workers=0),
        ring_heap=(2 * 1024**3, 2 * 1024**3, 1024**3, 512 * 1024**2), ring_dep_pool=131072, **options,
    )


def _fingerprint(directory):
    hashes = {}
    for filename in ("distributed_meta.json", "binary_manifest.json", "orchestration/host_orch.py"):
        hashes[filename] = hashlib.sha256((directory / filename).read_bytes()).hexdigest()
    return hashes


def _group_host_entry(program: Path) -> None:
    """Apply the same checked rank-loop rewrite as the throughput driver."""
    from scripts.v41_dspark_eval.runtime import optimize_host_orch_file

    stats = optimize_host_orch_file(program / "orchestration" / "host_orch.py")
    if not (stats["optimized"] or stats.get("native_batched")):
        print(f"Keeping original TP8 rank loop ({stats['reason']})", flush=True)


def compile_model(workdir: Path, model, key: str, tp: int, *, natural: bool = False) -> Path:
    """Compile once on CPU. Reuse one dynamic program across all context lengths."""
    from pypto.pypto_core import passes
    from pypto.runtime._prebuilt import BuildKind, prepare_prebuilt

    directory = workdir / "artifacts" / key
    if not directory.exists():
        directory.parent.mkdir(parents=True, exist_ok=True)
        mode_tag = "natural" if natural else "latency_replay"
        print(f"Compiling {MODEL} ({mode_tag}) for TP{tp} on A5 (host_build_graph)", flush=True)
        with tempfile.TemporaryDirectory(dir=directory.parent) as staging:
            program = Path(staging) / "compiled"
            program.mkdir()
            cfg = run_config(range(tp), codegen_only=True, save_kernels=True, save_kernels_dir=str(program))
            with passes.PassContext(
                [], runtime=passes.runtime_kind_from_name("host_build_graph"),
                verification_level=passes.get_default_verification_level(),
                diagnostic_phase=passes.get_default_diagnostic_phase(),
            ):
                entry = model.decode_fwd_lowlat
                if model.ENGRAM_STORAGE == "device" and "engram_scales" not in entry.param_names:
                    from .device_entry import get_entry

                    entry = get_entry(model)
                if rank_arrays(model.ENGRAM_STORAGE):
                    entry = _rank_entry(entry)
                if natural:
                    if not has_latency_replay(entry):
                        raise ValueError("Natural-accept accuracy requires a model revision exposing latency_replay")
                    compile_kwargs = {"latency_replay": False}
                else:
                    compile_kwargs = {"latency_replay": True} if has_latency_replay(entry) else {}
                compiled = entry.compile(config=cfg, **compile_kwargs)
            if Path(compiled.output_dir).resolve() != program.resolve():
                raise RuntimeError(f"Unexpected build location {compiled.output_dir}")
            if os.environ.get("V41_EVAL_VERSION_MODE") == "latest" and not rank_arrays(model.ENGRAM_STORAGE):
                _group_host_entry(program)
            print("Prebuilding distributed A5 binaries on CPU", flush=True)
            prepare_prebuilt(program, "a5", BuildKind.DISTRIBUTED)
            (program / "lowlat.json").write_text(json.dumps({"build_id": key, "files": _fingerprint(program)}))
            program.rename(directory)
    # from_dir alone may recompile internal-window entries at worker startup.
    # Publish the validated native binaries as a READY artifact on CPU.
    from pypto.jit._artifact_manifest import MANIFEST_NAME, encode_manifest, make_manifest

    handle = _ready_handle(directory, key)
    marker = directory / MANIFEST_NAME
    if not marker.exists():
        with tempfile.NamedTemporaryFile(dir=directory.parent, delete=False) as tmp:
            tmp.write(encode_manifest(make_manifest(directory, handle.key, handle.spec)))
        Path(tmp.name).replace(marker)
    return directory


def _ready_handle(directory, key):
    from pypto.ir import DistributedCompiledProgram
    from pypto.jit._artifact_manifest import ArtifactKey, ArtifactSpec, ArtifactState, BuildKind
    from pypto.jit._toolchain import capture_toolchain
    from pypto.jit.artifact_cache import ArtifactHandle

    metadata = DistributedCompiledProgram.from_dir(directory)
    tools = capture_toolchain("a5", "host_build_graph")
    program_key = ArtifactKey(tools, key, hashlib.sha256((directory / "distributed_meta.json").read_bytes()).hexdigest())
    files = tuple(_fingerprint(directory)) + ("next_levels/decode_fwd_rank/kernel_config.py",
                                              "next_levels/decode_fwd_rank/binary_manifest.json",
                                              "next_levels/decode_fwd_rank/prebuilt/orchestration.bin")
    spec = ArtifactSpec(ArtifactState.BINARY_READY, BuildKind.DISTRIBUTED, files, metadata.execution_capabilities)
    return ArtifactHandle(directory, program_key, spec, directory.parent)


def _element_specs(infos, specs):
    """Compare a resident parameter with one shard, preserving the upload shape for the pack."""
    result = []
    for info, spec in zip(infos, specs, strict=True):
        expected = None if spec.name in HOST_FEEDBACK else TP
        if info.array_extent != expected:
            raise ValueError(f"{spec.name}: expected array_extent={expected}, got {info.array_extent}")
        if expected is None:
            result.append(spec)
            continue
        if not spec.shape or spec.shape[0] != TP:
            raise ValueError(f"{spec.name}: expected {TP} resident shards")
        element = copy(spec)
        element.shape = spec.shape[1:]
        result.append(element)
    return result


def validate_abi(compiled, specs, storage):
    from golden.runner import _validate_compiled_spec_abi

    if not rank_arrays(storage):
        _validate_compiled_spec_abi(compiled, specs)
        return
    from golden.runner import _check_param_abi, _l3_pure_out_names, _stamp_directions

    infos = [info for info in compiled._get_metadata()[0] if not info.is_distributed]
    native = all(info.array_extent == TP for info in infos)
    if native:
        # Native array-aware Golden validates the rank count and the full stacked upload shape.
        _validate_compiled_spec_abi(compiled, specs)
    else:
        _check_param_abi(infos, _element_specs(infos, specs))
        _stamp_directions(specs, infos)
    # The native CHIP reads its own draft IDs and commit flag before returning.
    # These InOut arrays stay resident and are read back after each dispatch.
    resident = {s.name for s in specs if native and s.name in ("draft_ids", "committed") and s.direction == "inout"}
    if not set(HOST_FEEDBACK).issubset(_l3_pure_out_names(compiled) | resident):
        raise ValueError("Unexpected decode feedback directions")


def open_program(directory: Path, config, key: str, specs, storage="device"):
    from pypto.jit.artifact_cache import ArtifactStore
    from pypto.runtime._artifact_runtime import restore_artifact
    from pypto.runtime._prebuilt import BuildKind, read_prebuilt

    manifest = json.loads((directory / "lowlat.json").read_text())
    if manifest != {"build_id": key, "files": _fingerprint(directory)}:
        raise ValueError("Changed lowlat artifact or build identity. Prepare a fresh work directory")
    binaries = read_prebuilt(directory, "a5", BuildKind.DISTRIBUTED)
    if set(binaries) != {"decode_fwd_rank"} or binaries["decode_fwd_rank"]["runtime_name"] != "host_build_graph":
        raise ValueError("Expected a prebuilt A5 lowlat decode_fwd_rank under host_build_graph")
    handle = _ready_handle(directory, key)
    store = ArtifactStore(directory.parent, readonly=True)
    run_directory = directory.parent.parent / "runtime" / key
    try:
        compiled = restore_artifact(
            store, handle, run_directory, distributed_config=config.distributed_config,
        )
    except ValueError as error:
        if "Artifact manifest does not match" not in str(error):
            raise
        # PyPTO's toolchain identity can include transient diagnostics emitted
        # by PTOAS under an allocated NPU task. Keep the artifact immutable and
        # accept that identity drift only when every payload and execution
        # contract field still matches the current request.
        from pypto.jit._artifact_manifest import make_manifest

        actual = json.loads((directory / "artifact_manifest.json").read_text(encoding="utf-8"))
        expected = make_manifest(directory, handle.key, handle.spec)
        stable_fields = (
            "schema", "state", "build_kind", "supported_execution_modes", "required_files", "files",
        )
        if any(actual.get(field) != expected.get(field) for field in stable_fields):
            raise
        print(
            "Lowlat artifact toolchain identity differs from the prepared manifest. "
            "Payload and execution contract match, so reusing the immutable artifact.",
            flush=True,
        )
        compiled = restore_artifact(
            store, handle, run_directory, _validated_manifest=expected,
            distributed_config=config.distributed_config,
        )
    validate_abi(compiled, specs, storage)
    return compiled
