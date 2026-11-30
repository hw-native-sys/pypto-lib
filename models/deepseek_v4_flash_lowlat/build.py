# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Generate checkpoint-sized batch-one programs without allocating a device.

Run from the repository root as a module. Native compilation and request
execution are subsequent stages, not side effects of this command.
"""

import argparse
from contextlib import contextmanager
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time
from types import FunctionType, SimpleNamespace

from . import native_source

DEFAULT_MAX_SEQ_LEN = 1_048_576
_PROFILE_DEPTH = {
    "single": 0,
    "prefill": 0,
    "one": 1,
    "two": 2,
    "eight": 8,
    "eight-eos": 8,
    "rsag": 2,
}
PROFILE_CHOICES = tuple(_PROFILE_DEPTH)


@contextmanager
def ptoas_deadline(seconds):
    """Bound this build's PTOAS calls without changing the installed backend.

    The backend currently fixes each assembler subprocess to 60 seconds.
    Large compensated vector functions need a longer resource budget; keep
    its command construction, version checks and failure handling intact.
    Build profiles run in separate processes, as required by their frozen
    import-time shapes.
    """
    if type(seconds) is not int or not 1 <= seconds <= 600:
        raise ValueError("PTOAS timeout must be an integer in [1, 600] seconds")
    from pypto.backend import pto_backend

    original = pto_backend._run_ptoas
    original_subprocess = original.__globals__["subprocess"]

    def run(*args, **kwargs):
        if kwargs.get("timeout") != 60:
            raise RuntimeError("The backend PTOAS subprocess contract changed")
        kwargs["timeout"] = seconds
        return original_subprocess.run(*args, **kwargs)

    globals_ = dict(original.__globals__)
    globals_["subprocess"] = SimpleNamespace(run=run, TimeoutExpired=original_subprocess.TimeoutExpired)
    bounded = FunctionType(
        original.__code__, globals_, original.__name__, original.__defaults__, original.__closure__
    )
    bounded.__kwdefaults__ = original.__kwdefaults__
    bounded.__annotations__ = original.__annotations__
    pto_backend._run_ptoas = bounded
    try:
        yield
    finally:
        pto_backend._run_ptoas = original


def artifact_directory(compiled):
    """Return the directory owned by the public compiled-program result."""
    return Path(compiled.output_dir).resolve()


def source_manifest():
    root = Path(__file__).resolve().parent
    sources = {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.suffix in (".py", ".cpp", ".inc", ".hpp") or p.name == "profiles.json"
    }
    return sources


def _validate_target_capacity(metadata, profile, max_seq_len):
    """Reject generated verification ABIs that truncate decode cache metadata."""
    from .native_decode import (
        CSA_CMP_MAX_BLOCKS, CSA_IDX_CACHE_MAX_BLOCKS, CSA_INNER_STATE_MAX_BLOCKS,
        CSA_MAIN_STATE_MAX_BLOCKS, HCA_CMP_MAX_BLOCKS, HCA_COMPRESS_STATE_MAX_BLOCKS,
        MAX_SEQ_LEN, ORI_TABLE_MAX_BLOCKS, ROPE_HEAD_DIM,
    )

    if MAX_SEQ_LEN != max_seq_len:
        raise RuntimeError("Decode shapes are already frozen at another maximum sequence length")
    prefix = "" if profile == "single" else "s_"
    expected = {
        "freqs_cos": [8, 2, MAX_SEQ_LEN, ROPE_HEAD_DIM],
        "freqs_sin": [8, 2, MAX_SEQ_LEN, ROPE_HEAD_DIM],
        "block_table": [8, 1, ORI_TABLE_MAX_BLOCKS],
        "hca_cmp_block_table": [8, 1, HCA_CMP_MAX_BLOCKS],
        "csa_cmp_block_table": [8, 1, CSA_CMP_MAX_BLOCKS],
        "idx_block_table": [8, 1, CSA_IDX_CACHE_MAX_BLOCKS],
        "hca_compress_state_block_table": [8, 1, HCA_COMPRESS_STATE_MAX_BLOCKS],
        "csa_compress_state_block_table": [8, 1, CSA_MAIN_STATE_MAX_BLOCKS],
        "csa_inner_compress_state_block_table": [8, 1, CSA_INNER_STATE_MAX_BLOCKS],
    }
    actual = {row["name"].split("__ssa", 1)[0]: row.get("shape") for row in metadata["params"]}
    for name, shape in expected.items():
        if actual.get(prefix + name) != shape:
            raise RuntimeError(f"Generated target capacity differs for {prefix + name}: {actual.get(prefix + name)} != {shape}")


def compile_program(profile, *, cache_root, device_ids, ptoas_timeout_seconds=180, max_seq_len=DEFAULT_MAX_SEQ_LEN,
                    prefill_expert_layout="nd",
                    prefill_indexer_arenas=None, projection_degrees=None, prefill_moe_ready=None,
                    prefill_moe_wave_tokens=None, prefill_moe_owner_reduce=None, prefill_moe_expert_affinity=None, prefill_moe_batched_gather=None, prefill_moe_direct_post=None, prefill_moe_combine_rows=None, prefill_moe_fused_norm_quant=False, prefill_moe_gate_copy_rows=16, prefill_moe_parallel_route=None, prefill_moe_stage_view=None, prefill_moe_quant_grid=None, prefill_moe_owner_prepare=None, prefill_moe_share_gate=False, prefill_moe_local_route_state=None, prefill_oproj_b_batched=None, prefill_oproj_a_batched=None):
    """Compile one immutable source profile; device IDs describe topology only."""
    if profile not in PROFILE_CHOICES:
        raise ValueError("Unknown request-pipeline source profile")
    prefill = profile == "prefill"
    if prefill_expert_layout not in ("nd", "packed") or (not prefill and prefill_expert_layout != "nd"):
        raise ValueError("The packed prefill expert layout requires the prefill profile")

    def option(value, enabled=True):
        return prefill and enabled if value is None else value

    if prefill_indexer_arenas is None:
        prefill_indexer_arenas = 2 if prefill else 1
    if prefill_moe_combine_rows is None:
        prefill_moe_combine_rows = 8 if prefill else 1
    prefill_moe_owner_reduce = option(prefill_moe_owner_reduce)
    prefill_moe_expert_affinity = option(prefill_moe_expert_affinity)
    prefill_moe_batched_gather = option(prefill_moe_batched_gather)
    prefill_moe_direct_post = option(prefill_moe_direct_post, bool(prefill_moe_owner_reduce))
    prefill_moe_parallel_route = option(prefill_moe_parallel_route)
    prefill_moe_stage_view = option(prefill_moe_stage_view)
    prefill_moe_quant_grid = option(prefill_moe_quant_grid, not prefill_moe_fused_norm_quant)
    owner_wave_tokens = 2048 if prefill_moe_wave_tokens is None else prefill_moe_wave_tokens
    owner_prepare_compatible = (
        prefill_moe_quant_grid and not prefill_moe_share_gate and not prefill_moe_fused_norm_quant
        and type(owner_wave_tokens) is int and owner_wave_tokens >= 128 and owner_wave_tokens % 128 == 0
    )
    prefill_moe_owner_prepare = option(prefill_moe_owner_prepare, bool(owner_prepare_compatible))
    prefill_moe_local_route_state = option(prefill_moe_local_route_state)
    prefill_oproj_a_batched = option(prefill_oproj_a_batched)
    prefill_oproj_b_batched = option(prefill_oproj_b_batched)
    if type(max_seq_len) is not int or max_seq_len < 1:
        raise ValueError("Maximum sequence length must be a positive integer")
    if profile in ("one", "two", "eight", "eight-eos") and max_seq_len != DEFAULT_MAX_SEQ_LEN:
        raise ValueError(f"Native streaming profiles require max_seq_len={DEFAULT_MAX_SEQ_LEN}")
    if type(prefill_indexer_arenas) is not int or prefill_indexer_arenas not in (1, 2):
        raise ValueError("Prefill indexer arenas must be one or two")
    if profile != "prefill" and prefill_indexer_arenas != 1:
        raise ValueError("Indexer arena selection applies only to prefill")
    if type(prefill_moe_combine_rows) is not int or prefill_moe_combine_rows not in (1, 4, 8):
        raise ValueError("Prefill combine rows must be 1, 4 or 8")
    if profile != "prefill" and prefill_moe_combine_rows != 1:
        raise ValueError("Combine batching applies only to prefill")
    if type(prefill_moe_gate_copy_rows) is not int or prefill_moe_gate_copy_rows not in (16, 64, 128):
        raise ValueError("Gate copy rows must be16,64 or128")
    if prefill_moe_gate_copy_rows != 16 and (profile != "prefill" or not prefill_moe_share_gate):
        raise ValueError("Gate transfer tuning requires prefill shared gate")
    if type(prefill_moe_stage_view) is not bool or (prefill_moe_stage_view and profile != "prefill"):
        raise ValueError("MoE stage view requires prefill boolean selection")
    if type(prefill_moe_parallel_route) is not bool or (prefill_moe_parallel_route and profile != "prefill"):
        raise ValueError("Parallel routing is a prefill-only boolean option")
    if type(prefill_moe_quant_grid) is not bool or (prefill_moe_quant_grid and (profile != "prefill" or prefill_moe_fused_norm_quant)):
        raise ValueError("Quantization grid requires prefill and original separate quantization")
    if type(prefill_moe_owner_prepare) is not bool or (prefill_moe_owner_prepare and profile != "prefill"):
        raise ValueError("Owner preparation is a prefill-only boolean option")
    if prefill_moe_owner_prepare and not owner_prepare_compatible:
        raise ValueError("Owner preparation requires unshared gate, original quantization and waves divisible by128")
    if type(prefill_moe_share_gate) is not bool or (prefill_moe_share_gate and profile != "prefill"):
        raise ValueError("Gate sharing is a prefill-only boolean compile option")
    if type(prefill_moe_local_route_state) is not bool or (prefill_moe_local_route_state and profile != "prefill"):
        raise ValueError("Local route state requires boolean prefill selection")
    if type(prefill_moe_fused_norm_quant) is not bool or (profile != "prefill" and prefill_moe_fused_norm_quant):
        raise ValueError("Fused norm quant requires boolean prefill selection")
    if type(prefill_oproj_a_batched) is not bool or (prefill_oproj_a_batched and profile != "prefill"):
        raise ValueError("O-projection A batching requires boolean prefill selection")
    if type(prefill_oproj_b_batched) is not bool or (prefill_oproj_b_batched and profile != "prefill"):
        raise ValueError("O-projection B batching requires boolean prefill selection")
    if type(prefill_moe_direct_post) is not bool or (prefill_moe_direct_post and (profile != "prefill" or not prefill_moe_owner_reduce)):
        raise ValueError("Prefill direct post requires a boolean and prefill owner reduction")
    if type(prefill_moe_batched_gather) is not bool:
        raise ValueError("Prefill batched gather must be a boolean compile option")
    if profile != "prefill" and prefill_moe_batched_gather:
        raise ValueError("Batched gather applies only to prefill")
    if type(prefill_moe_expert_affinity) is not bool:
        raise ValueError("Prefill expert affinity must be a boolean compile option")
    if profile != "prefill" and prefill_moe_expert_affinity:
        raise ValueError("Expert affinity applies only to prefill")
    if type(prefill_moe_owner_reduce) is not bool:
        raise ValueError("Prefill owner reduction must be a boolean compile option")
    if profile != "prefill" and prefill_moe_owner_reduce:
        raise ValueError("Owner reduction applies only to prefill")
    if prefill_moe_ready is None:
        prefill_moe_ready = profile == "prefill"
    if type(prefill_moe_ready) is not bool:
        raise ValueError("Prefill MoE readiness must be a boolean compile option")
    if profile != "prefill" and prefill_moe_ready:
        raise ValueError("MoE readiness selection applies only to prefill")
    if prefill_moe_wave_tokens is not None:
        if type(prefill_moe_wave_tokens) is not int or prefill_moe_wave_tokens not in (8, 32, 64, 128, 1024, 2048, 8192):
            raise ValueError("Prefill MoE wave tokens must be 8, 32, 64, 128, 1024, 2048 or 8192")
        if profile != "prefill":
            raise ValueError("MoE wave geometry selection applies only to prefill")
    if profile == "prefill" and prefill_moe_wave_tokens is None:
        prefill_moe_wave_tokens = 2048
    degrees = {family: 8 for family in ("swa", "csa", "hca")}
    degrees.update(projection_degrees or {})
    if set(degrees) != {"swa", "csa", "hca"} or any(type(d) is not int or d not in (1, 2, 4, 8) for d in degrees.values()):
        raise ValueError("Projection degrees require swa/csa/hca and d=1/2/4/8")
    if profile != "prefill" and any(d != 8 for d in degrees.values()):
        raise ValueError("Projection degree selection applies only to prefill")
    projection_degrees = degrees
    if (
        len(device_ids) != 8
        or len(set(device_ids)) != 8
        or any(type(d) is not int or d < 0 for d in device_ids)
    ):
        raise ValueError("Eight distinct logical device IDs are required")
    from pypto.backend import BackendType
    from pypto.ir.distributed_compiled_program import DistributedConfig
    from pypto.jit import CacheConfig, configure_cache
    from pypto.runtime import ExecutionMode, RunConfig

    depth = _PROFILE_DEPTH[profile]
    before = source_manifest()
    source_fingerprint = native_source.fingerprint()
    source_cache = Path(cache_root) / source_fingerprint
    configure_cache(CacheConfig(enabled=True, root=source_cache, readonly=False,
                                extra_fingerprint=f"{source_fingerprint}:{profile}:{prefill_expert_layout}"))
    selected_source = source_fingerprint
    saved_argv = sys.argv
    try:
        # The single-query and verification profiles freeze the shared operators
        # in separate processes. Drafter/Markov retain their own TP4 profile.
        sys.argv = [
            "dspark-bs1-build",
            "--tp",
            "8",
            "--dp",
            "1",
            "--spec-tokens",
            "0" if profile == "single" else "5",
            "--max-seq-len",
            str(max_seq_len),
            "--moe-banks",
            "43",
            "--native-parent-depth",
            str(depth),
            "--native-static-launch",
            str(int(bool(depth) and profile != "rsag")),
        ]
        from . import multicycle_source

        if profile != "rsag" and (
            profile not in multicycle_source.PROFILES or multicycle_source.PROFILES[profile].depth != depth
        ):
            raise RuntimeError(f"Profile table mismatch for {profile}")
        if profile == "prefill":
            from .prefill_fwd import load_prefill_programs

            function = load_prefill_programs(
                indexer_arenas=prefill_indexer_arenas, projection_degrees=projection_degrees,
                moe_ready=prefill_moe_ready, moe_wave_tokens=prefill_moe_wave_tokens, moe_owner_reduce=prefill_moe_owner_reduce, moe_expert_affinity=prefill_moe_expert_affinity, moe_batched_gather=prefill_moe_batched_gather, moe_direct_post=prefill_moe_direct_post, moe_combine_rows=prefill_moe_combine_rows, moe_fused_norm_quant=prefill_moe_fused_norm_quant, moe_gate_copy_rows=prefill_moe_gate_copy_rows, moe_parallel_route=prefill_moe_parallel_route, moe_stage_view=prefill_moe_stage_view, moe_quant_grid=prefill_moe_quant_grid, moe_owner_prepare=prefill_moe_owner_prepare, moe_share_gate=prefill_moe_share_gate, moe_local_route_state=prefill_moe_local_route_state, oproj_b_batched=prefill_oproj_b_batched, oproj_a_batched=prefill_oproj_a_batched,
            )["chunk"]
            kwargs = {}
        elif profile == "single":
            module = importlib.import_module(".native_single", __package__)
            function = module.l3_decode_fwd
            kwargs = {}
        else:
            module = importlib.import_module(
                ".native_rsag_pipeline" if profile == "rsag" else ".native_pipeline", __package__
            )
            function = module.native_cycles
            kwargs = dict(cycle_count=depth, native_w2_fingerprint=selected_source)
    finally:
        sys.argv = saved_argv
    config = RunConfig(
        backend_type=BackendType.Ascend910,
        execution_mode=ExecutionMode.ONBOARD,
        device_id=device_ids[0],
        codegen_only=True,
        distributed_config=DistributedConfig(device_ids=device_ids, aicpu_thread_num=4),
    )
    if profile == "rsag":
        context = native_source.use_native_w2(selected_source)
    else:
        from .native_lowering import use_native_lowering
        context = use_native_lowering(profile, selected_source, prefill_expert_layout=prefill_expert_layout)
    with context, ptoas_deadline(ptoas_timeout_seconds):
        compiled = function.compile(config=config, **kwargs)
    directory = artifact_directory(compiled)
    metadata = json.loads((directory / "distributed_meta.json").read_text())
    if profile == "prefill":
        expected_parameters = len(function.param_names)
    else:
        expected_parameters = 81 if profile == "single" else 153
    if len(metadata["params"]) != expected_parameters:
        raise RuntimeError("The actual public parameter contract changed")
    if profile != "prefill":
        _validate_target_capacity(metadata, profile, max_seq_len)
    if profile != "rsag":
        selection_name = "native-cycle-source-selection.json" if depth else "native-expert-source-selection.json"
        selection = json.loads((directory / "report" / selection_name).read_text())
        if selection["source_sha256"] != selected_source or selection["profile"] != profile:
            raise RuntimeError("Cached program has a different native source selection")
        for name, digest in selection["outputs"].items():
            if hashlib.sha256((directory / name).read_bytes()).hexdigest() != digest:
                raise RuntimeError(f"Cached LowLat source differs for {name}")
    else:
        selection = None
        w2_selection = json.loads((directory / "report/native-w2-source-selection.json").read_text())
        selected = w2_selection["selected"]
        if w2_selection["source_sha256"] != selected_source or len(selected) not in (1, 2, 10):
            raise RuntimeError("Cached program has a different native W2 source selection")
        for item in selected:
            original = directory / "report/original-native-source" / item["source"]
            actual = (directory / item["source"]).read_text()
            expected = native_source.replace_cube_source(original.read_text(), selected_source)
            if actual != expected or hashlib.sha256(actual.encode()).hexdigest() != item["selected_source_sha256"]:
                raise RuntimeError(f"Cached native W2 source differs for {item['source']}")
    public_abi_audit = None
    if profile in multicycle_source.PROFILES and max_seq_len == multicycle_source.MAX_SEQ_LEN:
        try:
            multicycle_source.validate_signature(profile, metadata["params"], max_seq_len)
            public_abi_audit = "PASS"
        except ValueError as exc:
            public_abi_audit = str(exc)
    if before != source_manifest():
        raise RuntimeError("Pipeline sources changed during compilation")
    if public_abi_audit not in (None, "PASS"):
        status = "GENERATED_WITH_ABI_MISMATCH"
    elif selection and selection["unlowered"]:
        status = "GENERATED_WITH_PARTIAL_NATIVE_LOWERING"
    else:
        status = "GENERATED_NOT_NATIVE_OR_DEVICE_TESTED"
    report = dict(
        status=status,
        profile=profile,
        artifact_dir=str(directory),
        cache=str(source_cache.resolve()),
        source_fingerprint=source_fingerprint,
        metadata_sha256=hashlib.sha256((directory / "distributed_meta.json").read_bytes()).hexdigest(),
        public_parameters=len(metadata["params"]),
        public_abi_audit=public_abi_audit,
        native_selection=selection,
        sources=before,
        native_w2_source_sha256=selected_source,
        prefill_moe_ready=bool(prefill_moe_ready) if profile == "prefill" else False,
        old_binaries_loaded=False,
        ptoas_timeout_seconds=ptoas_timeout_seconds,
        max_seq_len=max_seq_len,
        model_weights_loaded=False,
        Worker=0,
        NPU=0,
        native=0,
        arithmetic_contract="historical_fast_approximation",
        reference_bitwise_guaranteed=False,
    )
    if profile == "prefill":
        report["prefill_plan"] = dict(
            chunk_tokens=8192, kv_tile_tokens=512, query_block_tokens=128,
            attention_cp=8, moe_tp=8, lm_head_tp=8,
            projection_replicas=projection_degrees, prefetch="exact", transfer_slots=2,
            indexer_arenas=prefill_indexer_arenas,
            moe_ready=prefill_moe_ready,
            moe_wave_tokens=prefill_moe_wave_tokens,
            moe_owner_reduce=prefill_moe_owner_reduce, moe_expert_affinity=prefill_moe_expert_affinity, moe_batched_gather=prefill_moe_batched_gather, moe_direct_post=prefill_moe_direct_post, moe_combine_rows=prefill_moe_combine_rows, moe_fused_norm_quant=prefill_moe_fused_norm_quant, moe_gate_copy_rows=prefill_moe_gate_copy_rows, moe_parallel_route=prefill_moe_parallel_route, moe_stage_view=prefill_moe_stage_view, moe_quant_grid=prefill_moe_quant_grid, moe_owner_prepare=prefill_moe_owner_prepare, moe_share_gate=prefill_moe_share_gate, moe_local_route_state=prefill_moe_local_route_state, oproj_b_batched=prefill_oproj_b_batched, oproj_a_batched=prefill_oproj_a_batched,
            moe_expert_tile_tokens=16,
            moe_copy_tile=[4, 2048], moe_reduce_tile=[8, 512],
            moe_waves_per_chunk=(8192 + prefill_moe_wave_tokens - 1) // prefill_moe_wave_tokens,
            resident_projection_layout="ND",
            dispatches_per_chunk=1, tp8_baseline_bitwise_verified=False,
        )
    return compiled, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILE_CHOICES, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--max-seq-len", type=int, default=DEFAULT_MAX_SEQ_LEN)
    parser.add_argument("--prefill-expert-layout", choices=("nd", "packed"), default="nd",
                        help="Routed-expert weight storage for the prefill profile (default: nd)")
    parser.add_argument("--prefill-indexer-arenas", type=int, choices=(1, 2), default=None)
    parser.add_argument("--devices", default="0,1,2,3,4,5,6,7")
    parser.add_argument(
        "--ptoas-timeout-seconds",
        type=int,
        default=180,
        help="Per-kernel assembler deadline, between 1 and 600 seconds",
    )
    for family in ("swa", "csa", "hca"):
        parser.add_argument("--projection-" + family + "-d", type=int, choices=(1, 2, 4, 8), default=8)
    parser.add_argument("--prefill-moe-ready", action=argparse.BooleanOptionalAction, default=None, help="Bounded prefill compute/publish overlap")
    parser.add_argument("--prefill-moe-wave-tokens", type=int, choices=(8, 32, 64, 128, 1024, 2048, 8192), default=None)
    parser.add_argument("--prefill-moe-combine-rows", type=int, choices=(1, 4, 8), default=None)
    parser.add_argument("--prefill-moe-gate-copy-rows", type=int, choices=(16, 64, 128), default=16)
    parser.add_argument("--prefill-moe-stage-view", action=argparse.BooleanOptionalAction, default=None, help="Borrow full prefill MoE slabs from the attention output")
    parser.add_argument("--prefill-moe-parallel-route", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--prefill-moe-quant-grid", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--prefill-moe-owner-prepare", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--prefill-moe-share-gate", action="store_true")
    parser.add_argument("--prefill-moe-local-route-state", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--prefill-moe-fused-norm-quant", action="store_true")
    parser.add_argument("--prefill-oproj-a-batched", action=argparse.BooleanOptionalAction, default=None, help="Batch prefill O-projection A N fragments per group")
    parser.add_argument("--prefill-oproj-b-batched", action=argparse.BooleanOptionalAction, default=None, help="Batch independent prefill O-projection B slabs")
    parser.add_argument("--prefill-moe-direct-post", action=argparse.BooleanOptionalAction, default=None, help="Write prefill HC post directly from completed owner results")
    parser.add_argument("--prefill-moe-batched-gather", action=argparse.BooleanOptionalAction, default=None, help="Batch prefill route copies without changing expert geometry")
    parser.add_argument("--prefill-moe-owner-reduce", action=argparse.BooleanOptionalAction, default=None, help="Experimental ordered owner reduction")
    parser.add_argument("--prefill-moe-expert-affinity", action=argparse.BooleanOptionalAction, default=None, help="Experimental expert work locality")
    args = parser.parse_args()
    if args.report.exists():
        parser.error("The report already exists; preserve it and choose a new run directory")
    devices = [int(v) for v in args.devices.split(",")]
    started = time.monotonic()
    _, report = compile_program(
        args.profile,
        cache_root=args.cache,
        device_ids=devices,
        ptoas_timeout_seconds=args.ptoas_timeout_seconds,
        max_seq_len=args.max_seq_len,
        prefill_expert_layout=args.prefill_expert_layout,
        prefill_indexer_arenas=args.prefill_indexer_arenas,
        prefill_moe_ready=args.prefill_moe_ready,
        prefill_moe_wave_tokens=args.prefill_moe_wave_tokens,
        prefill_moe_owner_reduce=args.prefill_moe_owner_reduce,
        prefill_moe_expert_affinity=args.prefill_moe_expert_affinity,
        prefill_moe_batched_gather=args.prefill_moe_batched_gather,
        prefill_moe_direct_post=args.prefill_moe_direct_post,
        prefill_oproj_b_batched=args.prefill_oproj_b_batched,
        prefill_oproj_a_batched=args.prefill_oproj_a_batched,
        prefill_moe_fused_norm_quant=args.prefill_moe_fused_norm_quant,
        prefill_moe_gate_copy_rows=args.prefill_moe_gate_copy_rows,
        prefill_moe_parallel_route=args.prefill_moe_parallel_route,
        prefill_moe_stage_view=args.prefill_moe_stage_view,
        prefill_moe_quant_grid=args.prefill_moe_quant_grid,
        prefill_moe_owner_prepare=args.prefill_moe_owner_prepare,
        prefill_moe_share_gate=args.prefill_moe_share_gate,
        prefill_moe_local_route_state=args.prefill_moe_local_route_state,
        prefill_moe_combine_rows=args.prefill_moe_combine_rows,
        projection_degrees={family: getattr(args, "projection_" + family + "_d") for family in ("swa", "csa", "hca")},
    )
    report["generation_seconds"] = time.monotonic() - started
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "sources"}), flush=True)
    if report["public_abi_audit"] not in (None, "PASS"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
