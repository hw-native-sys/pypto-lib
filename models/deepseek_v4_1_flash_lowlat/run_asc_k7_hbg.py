# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Offline preflight and eight-rank verification for the Ascend K=7 HBG graphs."""

import argparse
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager
import ctypes as c
from dataclasses import replace
import faulthandler
from importlib import import_module
import json
import os
from pathlib import Path
import re
import shutil
from statistics import mean, median
from struct import unpack_from
import sys
from threading import Barrier
from time import monotonic_ns

MODEL_DIR = Path(__file__).resolve().parent


def env_path(name):
    value = os.environ.get(name)
    return Path(value) if value else None


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Join requires a compatible Simpler launch extension. Weight paths can also be set with "
        "DSV41_PACKED_TP8, DSV41_ENGRAM_PREBOUND, DSV41_ENGRAM_SAFETENSORS_DIR, and DSV41_TARGET_MLA_L0B.",
    )
    parser.add_argument("--model-dir", type=Path, default=env_path("DSV41_MODEL_DIR"),
                        help="Model assets directory (or set the individual fixture and weight paths)")
    parser.add_argument("--graph", type=Path, default=env_path("ASC_K7_GRAPH"))
    parser.add_argument("--output-dir", "--results", dest="results", type=Path,
                        default=env_path("ASC_K7_OUTPUT_DIR"))
    parser.add_argument("--host-lib", "--binder", dest="binder", type=Path,
                        default=env_path("ASC_K7_HOST_LIB") or env_path("ASC_K7_OUT_SO") or
                        MODEL_DIR / "asc_k7_host" / "_build" / "libasc_k7_hbg_host.so")
    parser.add_argument("--agentx", type=Path, default=env_path("ASC_K7_AGENTX_DIR"))
    parser.add_argument("--lut", type=Path, default=env_path("ASC_K7_ACTIVATION_LUT"))
    parser.add_argument("--tokenizer-dir", type=Path, default=env_path("ASC_K7_TOKENIZER_DIR"))
    parser.add_argument("--tokenizer", type=Path, help="Explicit tokenizer.json file")
    parser.add_argument("--prompt-file", type=Path, default=env_path("ASC_K7_PROMPT_FILE"),
                        help="Q&A prefill as a 24-ID JSON array or formatted UTF-8 text")
    parser.add_argument("--simpler-overlay", type=Path, metavar="DIR",
                        help="Optional Simpler launch extension (under DIR or DIR/python) and/or aicore_kernel.o")
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--offline-preflight", action="store_true", help="Validate prebuilt graphs on the host")
    parser.add_argument("--assemble", action="store_true", help="Build prebuilt callables as part of --plan")
    parser.add_argument("--swimlane-only", action="store_true")
    parser.add_argument("--swimlane-level", type=int, choices=(1, 2), default=1,
                        help="Chip swimlane detail for --swimlane-only")
    parser.add_argument("--pmu", action="store_true", help="Collect A5 pipe utilization with --swimlane-only")
    parser.add_argument("--dump-carry", action="store_true", help="Save each rank's carry after AgentX drains")
    joined = parser.add_mutually_exclusive_group()
    joined.add_argument("--joined", action="store_true", default=None,
                        help="Require the two-slot joined launch bindings")
    joined.add_argument("--no-joined", action="store_false", dest="joined",
                        help="Use one rank-synchronized launch at a time")
    args = parser.parse_args()
    if args.graph is None:
        parser.error("set --graph or ASC_K7_GRAPH")
    if args.model_dir is not None:
        args.agentx = args.agentx or args.model_dir / "agentx-16k"
        args.lut = args.lut or args.model_dir / "activation-lut.bin"
        args.tokenizer_dir = args.tokenizer_dir or args.model_dir
    if args.tokenizer is None and args.tokenizer_dir is not None:
        args.tokenizer = args.tokenizer_dir / "tokenizer.json"
    if args.agentx is None or args.lut is None or args.tokenizer is None:
        parser.error("set --model-dir or supply the AgentX, LUT, and tokenizer paths")
    if args.assemble and not args.plan:
        parser.error("--assemble requires --plan")
    if not args.swimlane_only and (args.pmu or args.swimlane_level != 1):
        parser.error("--pmu and swimlane level 2 require --swimlane-only")
    if args.swimlane_only and args.joined is True:
        parser.error("--joined cannot be used with --swimlane-only")
    if not (args.plan or args.offline_preflight) and args.results is None:
        parser.error("device execution requires --output-dir or ASC_K7_OUTPUT_DIR")
    return args


def select_simpler_overlay(directory):
    if directory is None:
        return
    directory = directory.resolve()
    for python_dir in (directory / "python", directory):
        if any(python_dir.glob("_task_interface*.so")):
            sys.path.insert(0, str(python_dir))
            return
    if not (directory / "aicore_kernel.o").is_file():
        raise ValueError(f"No Simpler launch extension or AICore dispatcher found in {directory}")


# Load a requested extension before importing either consumer of Simpler.
if __name__ == "__main__":
    _args = parse_args()
    select_simpler_overlay(_args.simpler_overlay)

import _task_interface as _native  # noqa: E402
from pypto.ir import DistributedCompiledProgram, DistributedConfig  # noqa: E402
from pypto.runtime._device_image import _sections as elf_sections, _string as elf_string  # noqa: E402
from pypto.runtime._prebuilt import BuildKind, load_prebuilt, prepare_prebuilt  # noqa: E402
from pypto.runtime.bench import _benchmark_timing, _capture_fd_stderr  # noqa: E402
from simpler.task_interface import AddressSpace, CallConfig, ChipStorageTaskArgs, ChipTensor, ChipWorker, DataType  # noqa: E402
from simpler_setup.runtime_builder import RuntimeBuilder  # noqa: E402


WORLD = 8
LEGACY_CARRY_WORDS = 16
PMU_PIPE_UTILIZATION = 2
EOS = 1
CONTEXT = 16384
PREFIX = (284, 305, 5117, 277)
REFERENCE_WARMUP_PAIR_U = (938, 886, 974)
REFERENCE_U = (907, 895, 1051, 884, 836, 994)
ZH_CHECKPOINT_STEPS = 20
ZH_MAX_DECODE_STEPS = 96
ZH_PROMPT = (
    1, 128803, 28304, 103248, 303, 201, 2788, 642,
    19838, 21134, 29375, 1342, 42442, 107372, 1338, 525,
    11486, 3883, 1410, 1943, 22067, 320, 128804, 128822,
)
TASKS = {"step": "asc_k7_step_rank", "markov": "asc_k7_build_markov_rank"}


class RankHandles(c.Structure):
    _fields_ = [(name, c.c_uint64) for name in (
        "engine_pkt", "engine_run", "target_inputs", "markov_w1", "markov_w2", "markov_table",
    )]


class HostReceipt(c.Structure):
    _fields_ = [
        ("live", c.c_uint32), ("position", c.c_int32), ("accepted", c.c_int32), ("can_draft", c.c_int32),
        ("draft_tokens", c.c_int32 * 8), ("active_u_sum", c.c_uint32), ("active_rows", c.c_uint32),
        ("comm_fault_mask", c.c_uint32),
    ]

    def record(self):
        record = {name: getattr(self, name) for name, _ in self._fields_}
        record["draft_tokens"] = list(self.draft_tokens)
        return record


class ReceiptError(RuntimeError):
    def __init__(self, message, receipts):
        super().__init__(message)
        self.draft_hc_fault = any(row["comm_fault_mask"] & 0x40 for row in receipts)


assert c.sizeof(RankHandles) == 48 and c.sizeof(HostReceipt) == 60


def load_binder(path):
    lib = c.CDLL(str(path), mode=os.RTLD_LOCAL | os.RTLD_NOW)
    handle_ptr = c.POINTER(RankHandles)
    signatures = {
        "create": (c.c_void_p, c.POINTER(c.c_int32), c.c_char_p, c.c_char_p, c.c_int),
        "get_markov_handles": (c.c_int, c.c_void_p, handle_ptr),
        "restore_agentx": (c.c_int, c.c_void_p, c.c_uint32, c.c_int32, handle_ptr),
        "set_zh_ctrl": (c.c_int, c.c_void_p, c.c_int32),
        "set_zh_inputs": (c.c_int, c.c_void_p, c.c_int32, c.POINTER(c.c_int32), c.c_int),
        "read_receipt": (c.c_int, c.c_void_p, c.c_int, c.c_uint32, c.POINTER(HostReceipt)),
        "check_logits_finite": (c.c_int, c.c_void_p, c.c_int),
        "destroy": (None, c.c_void_p),
    }
    for name, (result, *args) in signatures.items():
        function = getattr(lib, f"asc_k7_host_{name}")
        function.argtypes = args
        function.restype = result
    return lib


def checked(result, operation):
    if result != 0:
        raise RuntimeError(f"{operation} failed with status {result}")


@contextmanager
def binder_context(lib, devices, agentx, lut):
    ctx = lib.asc_k7_host_create((c.c_int32 * WORLD)(*devices), os.fsencode(agentx), os.fsencode(lut), 1)
    if not ctx:
        raise RuntimeError("asc_k7_host_create failed")
    try:
        yield ctx
    finally:
        lib.asc_k7_host_destroy(ctx)


def verify_fixture(root, lut, tokenizer_path):
    from tokenizers import Tokenizer

    reference = json.loads((root / "reference.json").read_text())
    cache = json.loads((root / "cache/manifest.json").read_text())
    seed = reference["seed_verification_ids"]
    if (
        (reference["checkpoint"], reference["position"], reference["ranks_checked"])
        != ("DeepSeek-V4.1-Flash-1017", CONTEXT, WORLD)
        or cache["position"] != CONTEXT or cache["active_rows"] != WORLD
        or len(seed) != WORLD or seed != cache["verification_ids"]
        or seed != reference["ids"][:WORLD] or tuple(seed[:4]) != PREFIX
        or any(cache[key] != reference[key] for key in ("checkpoint_index", "prompt_sha256"))
    ):
        raise ValueError(f"Not the verified 16K AgentX fixture: {root}")
    if {record["rank"] for record in cache["ranks"]} != set(range(WORLD)) or len(cache["ranks"]) != WORLD:
        raise ValueError("Missing AgentX rank caches")
    for record in cache["ranks"]:
        rank_file = root / "cache" / record["file"]
        expected = max(part["offset"] + part["bytes"] for part in record["components"].values())
        if rank_file.stat().st_size != expected:
            raise ValueError(f"Cache extent mismatch: {rank_file}")
    if (root / "prepare/ids.bin").stat().st_size != WORLD * 4 or lut.stat().st_size != 1536:
        raise ValueError("Incorrect prepare input or activation LUT extent")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    vocab = tokenizer.get_vocab_size()
    if vocab != 129280 or any(not 0 <= token < vocab for token in seed):
        raise ValueError(f"Incorrect 1017 tokenizer or prompt: {tokenizer_path}")
    return seed, tokenizer


def prompt_ids(path, tokenizer):
    if path is None:
        ids = list(ZH_PROMPT)
    elif path.suffix.lower() == ".json":
        ids = json.loads(path.read_text(encoding="utf-8"))
    else:
        ids = tokenizer.encode(path.read_text(encoding="utf-8"), add_special_tokens=False).ids
    if not isinstance(ids, list) or len(ids) != 3 * WORLD or any(
        type(token) is not int or not 0 <= token < tokenizer.get_vocab_size() for token in ids
    ):
        raise ValueError("Q&A prefill requires exactly 24 valid tokenizer IDs")
    return ids


def select_weights(model_dir):
    if model_dir is not None:
        model_dir = model_dir.resolve()
        nz = model_dir / "lowlat-tp8-nz"
        packed = nz if (nz / "manifest.json").is_file() else model_dir / "packed-tp8"
        for name, path in {
            "DSV41_PACKED_TP8": packed,
            "DSV41_ENGRAM_PREBOUND": model_dir / "engram-prebound",
            "DSV41_ENGRAM_SAFETENSORS_DIR": model_dir / "engram-safetensors",
            "DSV41_TARGET_MLA_L0B": model_dir / "mla-l0b",
        }.items():
            if path.is_dir():
                os.environ.setdefault(name, str(path))
    os.environ.setdefault("DSV41_ALLOW_DISK_WEIGHTS", "1")


def load_graphs(path, devices):
    config = DistributedConfig(device_ids=devices, num_sub_workers=0, runtime="host_build_graph")
    graphs = {}
    for name, entry in TASKS.items():
        directory = path / name
        program = DistributedCompiledProgram.from_dir(directory, distributed_config=config)
        program._get_metadata()
        prebuilt = load_prebuilt(directory, "a5", BuildKind.DISTRIBUTED)
        if set(prebuilt) != {entry} or prebuilt[entry][1] != "host_build_graph":
            raise ValueError(f"Unexpected prebuilt program in {directory}")
        graphs[name] = prebuilt[entry][0]
    return graphs


def step_carry_words(graph):
    metadata = graph / "step/distributed_meta.json"
    params = json.loads(metadata.read_text())["params"]
    carries = [param for param in params if param["name"].split("__ssa", 1)[0] == "carry"]
    if len(carries) != 1:
        raise ValueError(f"Expected one step carry tensor in {metadata}")
    carry = carries[0]
    shape = carry["shape"]
    if (not isinstance(shape, list) or len(shape) != 1 or type(shape[0]) is not int or shape[0] < LEGACY_CARRY_WORDS
            or carry["dtype"] != "int64" or carry["direction"] != "InOut" or carry.get("array_extent") != WORLD):
        raise ValueError(f"Unsupported step carry ABI in {metadata}: {carry}")
    return shape[0]


def validate_graphs(graph, model):
    words = step_carry_words(graph)
    if words == getattr(model, "CARRY_WORDS", LEGACY_CARRY_WORDS):
        return words, model.validate_asc_k7_graphs(graph)
    # Keep the model's full launch-sequence checks even when the frozen graph
    # predates the active Python module's carry declaration or vice versa.
    return words, {
        "step": model._validate_program(graph / "step", TASKS["step"], ("handles", "carry"), words,
                                        model._expected_step()),
        "markov": model._validate_program(graph / "markov", TASKS["markov"], ("markov_ptrs", "done"), 8,
                                          [("asc_k7_build_markov_tp8", None)]),
    }


def preload_flag(path):
    data = path.read_bytes()
    _, sections, names = elf_sections(data)
    flags = set()
    for section in sections:
        if elf_string(names, section.name) != b".ascend.meta":
            continue
        payload = section.payload(data)
        offset = 0
        while offset < len(payload):
            if len(payload) - offset < 4:
                raise ValueError(f"Truncated binary metadata in {path}")
            tag, size = unpack_from("<HH", payload, offset)
            offset += 4
            if offset + size > len(payload) or (tag == 7 and size != 4):
                raise ValueError(f"Invalid binary metadata tag {tag} in {path}")
            if tag == 7:
                flags.add(unpack_from("<HH", payload, offset))
            offset += size
    if len(flags) > 1:
        raise ValueError(f"Conflicting binary preload flags in {path}: {flags}")
    return next(iter(flags), None)


def load_runtime(overlay):
    bins = RuntimeBuilder("a5").get_binaries("host_build_graph")
    if overlay is not None and (overlay / "aicore_kernel.o").is_file():
        bins = replace(bins, aicore_path=(overlay / "aicore_kernel.o").resolve())
    flag = preload_flag(bins.aicore_path)
    status = "absent" if flag is None else f"flag={flag[0]}, reserved={flag[1]}"
    print(f"AICore dispatcher {bins.aicore_path} | binary .ascend.meta tag 7: {status}", flush=True)
    return bins


def launch_cpus():
    """Choose eight allowed physical cores, preferably in one NUMA node."""
    groups = {}
    for cpu in sorted(os.sched_getaffinity(0), reverse=True):
        path = Path(f"/sys/devices/system/cpu/cpu{cpu}")
        siblings = path / "topology/core_cpus_list"
        core = siblings.read_text().strip() if siblings.is_file() else str(cpu)
        node = next(path.glob("node[0-9]*"), path.parent).name
        groups.setdefault(node, {}).setdefault(core, cpu)
    colocated = max(groups.values(), key=len)
    cpus = list(colocated.values())
    if len(cpus) < WORLD:
        allowed = {core: cpu for group in groups.values() for core, cpu in group.items()}
        cpus = list(allowed.values())
    if len(cpus) < WORLD:
        raise RuntimeError("Eight allowed physical CPU cores are required for concurrent rank launch")
    return cpus[:WORLD]


class RankWorker:
    """Own a Simpler L2 worker on one dedicated thread and primary ACL context."""

    def __init__(self, device, cpu, carry_words=LEGACY_CARRY_WORDS):
        self.device = device
        self.cpu = cpu
        self.carry_words = carry_words
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"asc-k7-{device}")
        self.worker = None
        self.allocations = []
        self.generation = 0
        self.joined_runs = {}

    def start(self, bins, callables):
        self.worker = ChipWorker()
        self.worker.init(self.device, bins, dfx_session=False)
        self.handles = {name: self.worker.register_callable(callable_) for name, callable_ in callables.items()}
        self.arguments = {}
        for name, extent, slots in (("step", self.carry_words, 2), ("markov", 8, 1)):
            state_ptr = self.worker.malloc(extent * 8)
            self.allocations.append(state_ptr)
            if not state_ptr or state_ptr % 64:
                raise RuntimeError(f"Invalid state allocation on device {self.device}")
            zero = (c.c_uint64 * extent)()
            self.worker.copy_to(state_ptr, c.addressof(zero), c.sizeof(zero))
            for slot in range(slots):
                words_ptr = self.worker.malloc(4 * 8)
                self.allocations.append(words_ptr)
                if not words_ptr:
                    raise RuntimeError(f"Invalid handles allocation on device {self.device}")
                args = ChipStorageTaskArgs()
                for pointer, size in ((words_ptr, 4), (state_ptr, extent)):
                    args.add_tensor(ChipTensor.make(pointer, (size,), DataType.INT64, address_space=AddressSpace.DEVICE))
                self.arguments[name, slot] = (words_ptr, args)
        os.sched_setaffinity(0, {self.cpu})

    def prepare(self, name, words, slot_id=0, capture=None, dep_gen=False, *, swimlane_level=1, pmu=False):
        pointer, args = self.arguments[name, slot_id]
        packed = (c.c_uint64 * 4)(*words)
        self.worker.copy_to(pointer, c.addressof(packed), c.sizeof(packed))
        config = CallConfig()
        # Disable Calendar training while keeping the per-callable cache.
        config.calendar_pgo_mode = "disabled"
        if capture is not None:
            config.enable_dep_gen = dep_gen
            config.enable_chip_swimlane = 0 if dep_gen else swimlane_level
            if pmu and not dep_gen:
                config.enable_pmu = PMU_PIPE_UTILIZATION
            config.output_prefix = str(capture)
        self.generation += 1
        slot = self.worker._resolve_handle(self.handles[name]).slot_id
        return self.worker._impl._prepare_native_run_materialized(
            slot, args, config, slot_id=slot_id, generation=self.generation,
            run_id=self.generation, dispatch_id=self.device + 1,
        )

    def launch(self, name, words, gate, capture=None, dep_gen=False, *, swimlane_level=1, pmu=False):
        run = None
        try:
            run = self.prepare(name, words, capture=capture, dep_gen=dep_gen, swimlane_level=swimlane_level, pmu=pmu)
            if native_gate_available():
                return self.worker._impl._asc_k7_launch_and_wait(run, gate)
            entered = monotonic_ns()
            gate.wait()
            self.worker._launch_native_run(run)
            launched = monotonic_ns()
            self.worker._wait_native_run(run)
            return entered, launched, monotonic_ns()
        except BaseException:
            gate.abort()
            raise
        finally:
            if run is not None:
                self.worker._finalize_native_run(run)

    def require_joined_launch(self):
        if not self.worker._impl._supports_joined_native_launch():
            raise RuntimeError(f"Device {self.device} refused two-slot joined launch. Use --no-joined for ablation.")

    def enqueue_step(self, index, words, gate):
        try:
            slot = index % 2
            if slot in self.joined_runs:
                raise RuntimeError(f"Device {self.device} still owns joined slot {slot} at step {index}")
            predecessor = self.joined_runs[1 - slot] if index else None
            run = self.prepare("step", words, slot_id=slot)
            self.joined_runs[slot] = run
            # Only the handles payload changes during host prepare. Both slots
            # share carry behind the predecessor's on-device whole-run event.
            if predecessor is not None:
                return self.worker._impl._launch_native_run_joined(run, predecessor, gate)
            return self.worker._impl._asc_k7_launch(run, gate)
        except BaseException:
            gate.abort()
            raise

    def retire_step(self, index):
        run = self.joined_runs.pop(index % 2)
        try:
            return self.worker._impl._asc_k7_wait(run)
        finally:
            self.worker._finalize_native_run(run)

    def drain_steps(self):
        # Simpler finalizes unlaunched preparations and drains submitted work.
        # Retire the predecessor first, including on a failed join.
        with ExitStack() as cleanup:
            for run in reversed(list(self.joined_runs.values())):
                cleanup.callback(self.worker._finalize_native_run, run)
            self.joined_runs.clear()

    def read_carry(self):
        if self.joined_runs:
            raise RuntimeError(f"Cannot read carry while device {self.device} has pending steps")
        # Both step slots share the same carry tensor. Read on the owning
        # worker thread so the rank's primary ACL context is current.
        _, args = self.arguments["step", 0]
        words = (c.c_uint64 * self.carry_words)()
        self.worker.copy_from(c.addressof(words), args.tensor(1).data, c.sizeof(words))
        return list(words)

    def draft_hc_snapshot(self, handles):
        """Read device GM after drain using the pinned native packet layouts."""
        def read(addr, scalar, count=1):
            if not addr:
                raise ValueError("Null device address in Draft HC snapshot")
            data = (scalar * count)()
            self.worker.copy_from(c.addressof(data), addr, c.sizeof(data))
            return list(data)

        # EnginePacket.draft_addr, DraftTailPacket.{draft_layers,commit,fault}.
        u64, u32 = c.c_uint64, c.c_uint32
        draft, = read(handles.engine_pkt + 32, u64)
        packet = read(draft + 16, u64, 10)
        layers, commit, fault = packet[4], packet[7], packet[9]
        layer_ptrs = read(layers, u64, 12)
        state = read(read(commit, u64)[0], u32, 6)
        attention = read(layer_ptrs[0], u64, 5)
        base_epoch, = read(attention[4], u32)
        phases = []
        for phase in range(6):
            # DraftLayerPacket members 1/3 are H0/H1. TargetMesh occupies
            # 64 bytes of DraftCollectiveBinding, followed by streamed.
            collective = layer_ptrs[(phase // 2) * 4 + (1 if phase % 2 == 0 else 3)]
            post, = read(collective + 8, u64)
            tags, = read(collective + 64, u64)
            epoch = base_epoch + phase
            if tags and epoch and read(post + 16 * 8, u64)[0] != 1:
                tags += ((epoch - 1) % 4) * WORLD * 64
            # generation_fault is the first word of each 64-byte tag.
            words = read(tags, u32, WORLD * 16)[::16] if tags else None
            phases.append({"phase": phase, "expected_epoch_from_snapshot": epoch, "peer_tags": words})
        return {"device": self.device, "position": state[2], "live": state[0], "draft_epoch": base_epoch,
                "draft_fault": read(fault, u32)[0], "phases": phases}

    def _close(self):
        if self.worker is not None and self.worker.initialized:
            try:
                self.drain_steps()
                for pointer in reversed(self.allocations):
                    if pointer:
                        self.worker.free(pointer)
            finally:
                self.worker.finalize()

    def close(self):
        try:
            self.pool.submit(self._close).result()
        finally:
            self.pool.shutdown(wait=True)


def native_gate_available():
    return hasattr(_native, "_AscK7LaunchGate") and hasattr(_native._ChipWorker, "_asc_k7_launch_and_wait")


def joined_launch_available():
    return native_gate_available() and all(
        hasattr(_native._ChipWorker, name)
        for name in ("_asc_k7_launch", "_asc_k7_wait", "_launch_native_run_joined", "_supports_joined_native_launch")
    )


def dispatch(workers, name, payloads, capture=None, dep_gen=False, *, swimlane_level=1, pmu=False):
    if len(workers) != WORLD or len(payloads) != WORLD:
        raise ValueError("Dispatch requires one payload for each of the eight ranks")
    gate = _native._AscK7LaunchGate(WORLD) if native_gate_available() else Barrier(WORLD)
    started = monotonic_ns()
    futures = []
    try:
        for rank, (worker, payload) in enumerate(zip(workers, payloads, strict=True)):
            dest = capture / f"rank{rank}" / ("d0" if dep_gen else "d1") if capture else None
            if dest is not None:
                dest.mkdir(parents=True, exist_ok=True)
            futures.append(worker.pool.submit(worker.launch, name, payload, gate, dest, dep_gen,
                                              swimlane_level=swimlane_level, pmu=pmu))
    except BaseException:
        gate.abort()
        wait(futures)
        raise
    wait(futures)
    spans = [future.result() for future in futures]
    return dispatch_timing(started, spans)


def dispatch_timing(started, spans):
    entries, launches, ends = zip(*spans, strict=True)
    first_entry = min(entries)
    return {
        "host_wall_us": (monotonic_ns() - started) / 1_000,
        "host_last_launch_us": (max(ends) - max(launches)) / 1_000,
        "host_gate_skew_us": (max(entries) - first_entry) / 1_000,
        "host_launch_return_skew_us": (max(launches) - min(launches)) / 1_000,
        "host_gate_offsets_us": [(entry - first_entry) / 1_000 for entry in entries],
    }


def rank_results(futures):
    wait(futures)
    return [future.result() for future in futures]


def enqueue_joined_step(workers, handles, index):
    started = monotonic_ns()
    gate = _native._AscK7LaunchGate(WORLD)
    futures = []
    try:
        for worker, payload in zip(workers, step_payload(handles, index), strict=True):
            futures.append(worker.pool.submit(worker.enqueue_step, index, payload, gate))
        return started, rank_results(futures)
    except BaseException:
        gate.abort()
        wait(futures)
        raise


@contextmanager
def agentx_step_timings(workers, handles, steps, capture, joined, *, swimlane_level=1, pmu=False):
    if not joined:
        def single_steps():
            for index in range(steps):
                sample_capture = capture if capture is not None and index in (0, 2) else None
                yield dispatch(workers, "step", step_payload(handles, index), sample_capture, dep_gen=index == 0,
                               swimlane_level=swimlane_level, pmu=pmu and index == 2)

        yield single_steps()
        return

    def joined_steps():
        pending = enqueue_joined_step(workers, handles, 0)
        for index in range(steps):
            started, launches = pending
            if index + 1 < steps:
                pending = enqueue_joined_step(workers, handles, index + 1)
            ends = rank_results([worker.pool.submit(worker.retire_step, index) for worker in workers])
            timing = dispatch_timing(started, [(*launch, end) for launch, end in zip(launches, ends, strict=True)])
            yield {**timing, "joined": index > 0}

    if len(workers) != WORLD:
        raise ValueError("Joined AgentX requires eight rank workers")
    rank_results([worker.pool.submit(worker.require_joined_launch) for worker in workers])
    draft_hc_fault = False
    try:
        yield joined_steps()
    except ReceiptError as error:
        draft_hc_fault = error.draft_hc_fault
        raise
    finally:
        rank_results([worker.pool.submit(worker.drain_steps) for worker in workers])
        if draft_hc_fault:
            futures = [worker.pool.submit(worker.draft_hc_snapshot, handle)
                       for worker, handle in zip(workers, handles, strict=True)]
            wait(futures)
            snapshots = []
            for rank, future in enumerate(futures):
                try:
                    snapshots.append({"rank": rank, **future.result()})
                except Exception as error:
                    snapshots.append({"rank": rank, "snapshot_error": str(error)})
            print("AgentX Draft HC after drain " + json.dumps(snapshots), flush=True)


def restore(lib, ctx, steps):
    handles = (RankHandles * WORLD)()
    checked(lib.asc_k7_host_restore_agentx(ctx, steps, CONTEXT + 1536, handles), "Restore AgentX")
    if any(not (rank.engine_pkt and rank.engine_run and rank.target_inputs) for rank in handles):
        raise RuntimeError("Binder returned a null step handle")
    return handles


def step_payload(handles, index):
    return [(h.engine_pkt, h.engine_run, h.target_inputs, index) for h in handles]


def verify_finite(lib, ctx, index, rank):
    if lib.asc_k7_host_check_logits_finite(ctx, rank) != 1:
        raise RuntimeError(f"Step {index} rank {rank} logits failed the finite check")


def read_receipts(lib, ctx, index, check_finite, *, receipt_slot=None):
    slot = index if receipt_slot is None else receipt_slot
    rows, statuses = [], []
    for rank in range(WORLD):
        receipt = HostReceipt()
        statuses.append(lib.asc_k7_host_read_receipt(ctx, rank, slot, c.byref(receipt)))
        rows.append(receipt.record())
    errors = []
    for rank, (row, status) in enumerate(zip(rows, statuses, strict=True)):
        if status:
            errors.append(f"Step {index} rank {rank} receipt read failed with status {status}")
        elif row["comm_fault_mask"]:
            errors.append(f"Step {index} rank {rank} communication fault {row['comm_fault_mask']:#x}")
        elif not 1 <= row["accepted"] <= WORLD or not 0 < row["active_rows"] <= WORLD:
            errors.append(f"Step {index} rank {rank} has an invalid receipt")
    if not errors and any(row != rows[0] for row in rows[1:]):
        errors.append(f"Step {index} rank receipt disagreement")
    if not errors and check_finite:
        for rank in range(WORLD):
            if lib.asc_k7_host_check_logits_finite(ctx, rank) != 1:
                errors.append(f"Step {index} rank {rank} logits failed the finite check")
    if errors:
        print(f"Step {index} receipts " + json.dumps([
            {"rank": rank, "read_status": statuses[rank], **row} for rank, row in enumerate(rows)
        ]), flush=True)
        raise ReceiptError("; ".join(errors), rows)
    return rows


def verify_advance(receipt, position):
    if receipt["position"] != position + receipt["accepted"]:
        raise RuntimeError(f"Position {position} and accepted count disagree with receipt: {receipt}")


def run_agentx(workers, lib, ctx, seed, tokenizer, capture=None, *, joined=False, swimlane_level=1, pmu=False):
    reference_u = REFERENCE_WARMUP_PAIR_U + REFERENCE_U
    steps = len(REFERENCE_WARMUP_PAIR_U) if capture is not None else len(reference_u)
    handles = restore(lib, ctx, 16)
    emitted, verification, samples = [], seed, []
    position = CONTEXT
    with agentx_step_timings(workers, handles, steps, capture, joined,
                             swimlane_level=swimlane_level, pmu=pmu) as timings:
        for index, timing in enumerate(timings):
            # Each step owns an independent receipt, but logits are shared
            # scratch. Inspect joined logits only after the final run retires.
            receipts = read_receipts(lib, ctx, index, check_finite=not joined)
            receipt = receipts[0]
            verify_advance(receipt, position)
            if not receipt["live"] or receipt["active_rows"] != WORLD:
                raise RuntimeError(f"Expected continuous K=7 decoding on AgentX step {index}: {receipt}")
            emitted.extend(verification[:receipt["accepted"]])
            verification = receipt["draft_tokens"]
            position = receipt["position"]
            expected_position = CONTEXT + 4 + index
            if position != expected_position:
                raise RuntimeError(f"AgentX step {index} reached position {position}, expected {expected_position}")
            expected_u = reference_u[index]
            delta = receipt["active_u_sum"] - expected_u
            phase = "warmup" if index < 2 else "pair" if index == 2 else "steady"
            sample = {"step": index, "phase": phase, "timed": index >= (2 if capture is not None else 3),
                      "reference_position": expected_position, "reference_active_u_sum": expected_u,
                      "active_u_delta": delta, **timing, "receipts": receipts}
            samples.append(sample)
            print(f"AgentX step {index} {phase} position {position} accepted {receipt['accepted']} "
                  f"sum(U) {receipt['active_u_sum']} ref {expected_u} delta {delta:+d}", flush=True)
            if index == 0 and delta:
                raise RuntimeError(f"AgentX {phase} step {index} sum(U) mismatch at position {position}")
    joined_hits = sum(sample.get("joined", False) for sample in samples)
    if joined:
        if joined_hits != 8:
            raise RuntimeError(f"Expected eight joined AgentX launches, got {joined_hits}")
        for rank in range(WORLD):
            verify_finite(lib, ctx, steps - 1, rank)
    if tuple(emitted[:4]) != PREFIX:
        raise RuntimeError(f"AgentX accepted prefix mismatch: {emitted[:4]}")
    text = tokenizer.decode(emitted, skip_special_tokens=False)
    print(f"AgentX decoded {text!r}", flush=True)
    return {"ids": emitted, "text": text, "ranks_agree": True, "finite": True,
            "finite_checked_steps": [steps - 1] if joined else list(range(steps)),
            "launch_mode": "joined_pipeline" if joined else "single_step", "joined_hits": joined_hits,
            "reference_u_matches": all(sample["active_u_delta"] == 0 for sample in samples), "steps": samples}


def run_zh(workers, lib, ctx, tokenizer, prompt):
    # The binder caps receipt allocation at 64. A synchronous dispatch uses
    # handles[3] only as the receipt slot, so consume slot 0 before reusing it.
    handles = restore(lib, ctx, 1)
    payload = step_payload(handles, 0)
    checked(lib.asc_k7_host_set_zh_ctrl(ctx, 1), "Enable Chinese prefill")
    position = CONTEXT
    for chunk in range(3):
        tokens = prompt[chunk * WORLD:(chunk + 1) * WORLD]
        checked(lib.asc_k7_host_set_zh_inputs(ctx, tokens[0], (c.c_int32 * 7)(*tokens[1:]), 1), "Stage prefill")
        dispatch(workers, "step", payload)
        receipt = read_receipts(lib, ctx, chunk, check_finite=False, receipt_slot=0)[0]
        verify_advance(receipt, position)
        if receipt["accepted"] != WORLD or not receipt["live"]:
            raise RuntimeError(f"Chinese prefill chunk {chunk} did not consume eight tokens: {receipt}")
        position = receipt["position"]
    checked(lib.asc_k7_host_set_zh_ctrl(ctx, 0), "Enable autonomous Chinese decode")
    anchor = receipt["draft_tokens"][0]
    drafts = [201] * 7
    checked(lib.asc_k7_host_set_zh_inputs(ctx, anchor, (c.c_int32 * 7)(*drafts), 0), "Seed Chinese proposals")
    verification, emitted, accepted = [anchor, *drafts], [], []
    tokens_at_20 = None
    for index in range(3, 3 + ZH_MAX_DECODE_STEPS):
        dispatch(workers, "step", payload)
        receipt = read_receipts(lib, ctx, index, check_finite=True, receipt_slot=0)[0]
        verify_advance(receipt, position)
        position = receipt["position"]
        accepted.append(receipt["accepted"])
        emitted.extend(verification[:receipt["accepted"]])
        stop = EOS in emitted or not receipt["live"]
        if stop and EOS not in emitted and receipt["draft_tokens"][0] == EOS:
            emitted.append(EOS)
        if len(accepted) == ZH_CHECKPOINT_STEPS:
            tokens_at_20 = len(emitted)
        if stop:
            break
        verification = receipt["draft_tokens"]
    text = tokenizer.decode(emitted, skip_special_tokens=False)
    hit_eos = bool(emitted) and emitted[-1] == EOS and emitted.count(EOS) == 1
    error = None
    if not hit_eos:
        error = "Chinese decode failed to reach exactly one terminal EOS"
    elif "\ufffd" in text or not re.search(r"[\u3400-\u9fff]", text):
        error = "Chinese decode produced no valid Chinese text"
    elif any(emitted[i:i + 4] * 4 == emitted[i:i + 16] for i in range(len(emitted) - 15)):
        error = "Chinese decode repeated the same four-token phrase"
    print(f"Chinese decoded {text!r}", flush=True)
    return {"ok": error is None, "error": error, "prompt_ids": prompt, "emitted_ids": emitted,
            "accepted": accepted, "step_accepted": accepted, "tokens_at_20": tokens_at_20,
            "text": text, "hit_eos": hit_eos, "ranks_agree": True}


def steady_aicore_span(samples):
    if [sample["step"] for sample in samples] != list(range(3, 9)):
        raise RuntimeError("Expected six steady samples at AgentX steps 3-8")
    per_rank = {}
    for rank in range(WORLD):
        rows = [sample["ranks"][rank] for sample in samples]
        hz = rows[0]["aicore_cnt_hz"]
        if any(row["aicore_cnt_hz"] != hz for row in rows) or any(
            left["aicore_end_cycle"] > right["aicore_start_cycle"] for left, right in zip(rows, rows[1:])
        ):
            raise RuntimeError(f"Invalid steady AICore cycle sequence for rank {rank}")
        cycles = rows[-1]["aicore_end_cycle"] - rows[0]["aicore_start_cycle"]
        per_rank[rank] = cycles * 1e6 / (len(rows) * hz)
    return {"min": min(per_rank.values()), "p50": median(per_rank.values()),
            "max": max(per_rank.values()), "ranks": per_rank}


def read_launch_trace(path, names):
    events = {name: {} for name in names}
    fields_pattern = re.compile(r"(\w+)=([^\s]+)")
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if "[HOSTLOG_DROPS]" in line and re.search(r"\btotal=[1-9]\d*\b", line):
                raise ValueError(f"Trace logger reported losses: {line.strip()}")
            _, marker, record = line.partition("[STRACE]")
            if not marker:
                continue
            fields = dict(fields_pattern.findall(record))
            name = fields.get("name")
            if name not in events:
                continue
            key = int(fields["pid"]), int(fields["inv"])
            if key in events[name]:
                raise ValueError(f"Duplicate trace event {name} for {key}")
            events[name][key] = fields
    return events


def trace_timing(log_path, devices, samples, launch_mode="single_step"):
    # Native L2 run IDs identify each collective without L3 facade events.
    aicore_span, device_span = "chip.run.runner_run.aicore_wall", "chip.run.runner_run.device_wall"
    run_span, bind_span, seed_span = "chip.run", "chip.run.bind", "chip.run.bind.calendar.outer_seed"
    enqueue_marker, joined_marker = "chip.run.runner_run.aicpu_launch", "chip.run.joined_launch"
    events = read_launch_trace(log_path, (aicore_span, device_span, run_span, bind_span, seed_span,
                                          enqueue_marker, joined_marker))
    by_run = {sample["step"] + 2: {} for sample in samples}
    enqueues = {run_id: {} for run_id in by_run}
    rank_by_device = {device: rank for rank, device in enumerate(devices)}
    if set(events[aicore_span]) != set(events[device_span]):
        raise RuntimeError("Unpaired AICore and device wall spans")
    for key, core in events[aicore_span].items():
        device = events[device_span][key]
        root = events[run_span][key]
        run_id = int(root["run_id"])
        if run_id not in by_run:
            continue
        device_id = int(device["dev_id"])
        rank = rank_by_device.get(device_id)
        if rank is None or int(root["dispatch_id"]) != device_id + 1 or rank in by_run[run_id]:
            raise RuntimeError(f"Unexpected rank dispatch in trace: {root}, {device}")
        core_ns, device_ns = int(core["dur"]), int(device["dur"])
        cycles = int(core["aicore_end_cycle"]) - int(core["aicore_start_cycle"])
        hz = int(core["aicore_cnt_hz"])
        if (
            core["clk"] != "dev" or core["clock_source"] != "aicore" or device["clk"] != "dev"
            or hz <= 0 or not 0 < core_ns <= device_ns or abs(cycles * 1e9 / hz - core_ns) > 2
        ):
            raise RuntimeError(f"Invalid device clock span on device {device_id}: {core}")
        if key not in events[enqueue_marker]:
            raise RuntimeError(f"Missing AICPU enqueue timestamp for run {run_id}, rank {rank}")
        enqueues[run_id][rank] = int(events[enqueue_marker][key]["ts"])
        by_run[run_id][rank] = {
            "device": device_id, "aicore_wall_us": core_ns / 1_000, "device_wall_us": device_ns / 1_000,
            "aicore_start_cycle": int(core["aicore_start_cycle"]),
            "aicore_end_cycle": int(core["aicore_end_cycle"]), "aicore_cnt_hz": hz,
            "bind_us": int(events[bind_span][key]["dur"]) / 1_000,
            "outer_seed_us": int(events[seed_span][key]["dur"]) / 1_000 if key in events[seed_span] else None,
            "pid": key[0], "invocation": key[1], "run_id": run_id,
        }
    for sample in samples:
        run_id = sample["step"] + 2
        ranks = by_run[run_id]
        if len(ranks) != WORLD:
            raise RuntimeError(f"Missing AgentX device spans for step {sample['step']}")
        first = min(enqueues[run_id].values())
        for rank, row in ranks.items():
            row["host_launch_offset_us"] = (enqueues[run_id][rank] - first) / 1_000
            join = events[joined_marker].get((row["pid"], row["invocation"]))
            if sample.get("joined", False):
                previous = by_run[run_id - 1][rank]
                if (join is None or int(join["p_inv"]) != previous["invocation"]
                        or int(join["s_slot"]) != sample["step"] % 2 or int(join["p_slot"]) != 1 - sample["step"] % 2
                        or int(join["s_disp"]) != row["device"] + 1 or int(join["p_disp"]) != row["device"] + 1
                        or previous["aicore_end_cycle"] > row["aicore_start_cycle"]):
                    raise RuntimeError(f"Missing or invalid joined dependency for run {run_id}, rank {rank}")
                row["joined_before_predecessor_completed"] = (
                    join["unfired"] == "1" if join["observed"] == "1" else None
                )
            elif join is not None:
                raise RuntimeError(f"Unexpected joined dependency for run {run_id}, rank {rank}")
        sample["host_launch_skew_us"] = (max(enqueues[run_id].values()) - first) / 1_000
        sample["step_aicore_wall_max_us"] = max(row["aicore_wall_us"] for row in ranks.values())
        # Joined enqueues happen before the predecessor completes. Their host
        # timestamps do not estimate the successor's start on the device.
        sample["true_post_last_launch_us"] = None
        if not sample.get("joined", False):
            sample["true_post_last_launch_us"] = max(
                row["host_launch_offset_us"] + row["aicore_wall_us"] for row in ranks.values()
            ) - sample["host_launch_skew_us"]
        sample["ranks"] = ranks
    timed = [sample for sample in samples if sample["timed"]]
    joined_hits = sum(sample.get("joined", False) for sample in samples)
    joined = launch_mode == "joined_pipeline"
    if joined_hits != (8 if joined else 0):
        raise RuntimeError(f"Unexpected {joined_hits} joined launches for {launch_mode}")
    result = {"samples": samples, "launch_mode": launch_mode, "joined_hits": joined_hits}
    for metric in ("aicore_wall_us", "device_wall_us", "bind_us"):
        for label, choose in (("slow", max), ("fast", min)):
            result[f"{label}_{metric}_p50"] = median(choose(row[metric] for row in s["ranks"].values()) for s in timed)
    result["host_wall_us_p50"] = median(sample["host_wall_us"] for sample in timed)
    result["host_last_launch_us_p50"] = median(sample["host_last_launch_us"] for sample in timed)
    result["host_launch_skew_us_p50"] = median(sample["host_launch_skew_us"] for sample in timed)
    result["host_launch_skew_us_max"] = max(sample["host_launch_skew_us"] for sample in timed)
    result["steady_aicore_spread_us_p50"] = median(
        sample["step_aicore_wall_max_us"] - min(row["aicore_wall_us"] for row in sample["ranks"].values())
        for sample in timed
    )
    result["steady_6step_span_aicore_us_per_step"] = steady_aicore_span(timed) if len(timed) == 6 else None
    post_launch = [sample["true_post_last_launch_us"] for sample in timed] if not joined else []
    result["true_post_last_launch_us"] = mean(post_launch) if post_launch else None
    result["true_post_last_launch_us_p50"] = median(post_launch) if post_launch else None
    result["true_post_last_launch_timebase"] = (
        "use_steady_6step_span_aicore_us_per_step_for_joined_pipeline" if joined
        else "host_aicpu_pre_enqueue_offset_plus_aicore_duration"
    )
    result["timed_outer_seed_count"] = sum(
        row["outer_seed_us"] is not None for sample in timed for row in sample["ranks"].values()
    )
    return result


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def publish_capture_names(capture, graph, *, swimlane_level=1, pmu=False):
    chip = graph / "step/next_levels/asc_k7_step_rank"
    manifest = json.loads((chip / "binary_manifest.json").read_text())
    names = {str(kernel["func_id"]): kernel["name"] for kernel in manifest["kernels"]}
    for rank in range(WORLD):
        directory = capture / f"rank{rank}"
        deps = list((directory / "d0").rglob("deps.json"))
        if len(deps) != 1 or len(json.loads(deps[0].read_text())["tasks"]) != 46:
            raise ValueError(f"Missing or incomplete dependency graph for rank {rank}")
        timed = directory / "d1"
        records = list(timed.rglob("chip_swimlane_records.json"))
        if len(records) != 1 or json.loads(records[0].read_text())["chip_swimlane_level"] != swimlane_level:
            raise ValueError(f"Missing or ambiguous rank {rank} level-{swimlane_level} capture")
        record = records[0]
        if pmu and not record.with_name("pmu.csv").is_file():
            raise ValueError(f"Missing rank {rank} PMU capture beside {record}")
        shutil.copyfile(deps[0], record.with_name("deps.json"))
        write_json(timed / "name_map.json", {"level": 2, "callable_id_to_name": names})


def run(args, lib, seed, tokenizer, prompt, devices, bins, carry_words):
    select_weights(args.model_dir)
    t0 = monotonic_ns()
    def mark(msg):
        print(f"[ASC_K7_PROGRESS +{(monotonic_ns() - t0) / 1e9:.2f}s] {msg}", flush=True)
    faulthandler.dump_traceback_later(142, file=sys.stdout, exit=True)
    callables = load_graphs(args.graph, devices)
    args.results.mkdir(parents=True, exist_ok=True)
    log = args.results / "strace.log"
    capture = args.results / "dfx_outputs" if args.swimlane_only else None
    zh_report = None
    mark("starting 8 ChipWorkers")
    with _benchmark_timing(), _capture_fd_stderr(log), ExitStack() as stack:
        stack.callback(faulthandler.cancel_dump_traceback_later)
        cpus = launch_cpus()
        mark(f"rank launch CPU affinity {cpus}")
        workers = [RankWorker(device, cpu, carry_words) for device, cpu in zip(devices, cpus, strict=True)]
        for worker in workers:
            stack.callback(worker.close)
        # Keep each worker and the binder in this process. The generated distributed
        # wrapper is validated above, but its default L3 endpoint forks per chip.
        starts = [worker.pool.submit(worker.start, bins, callables) for worker in workers]
        wait(starts)
        for future in starts:
            future.result()
        mark("8 ChipWorkers ready; entering binder_context")
        with binder_context(lib, devices, args.agentx, args.lut) as ctx:
            mark("binder_context ready; launching markov")
            handles = (RankHandles * WORLD)()
            checked(lib.asc_k7_host_get_markov_handles(ctx, handles), "Get Markov handles")
            if any(not (h.markov_w1 and h.markov_w2 and h.markov_table) for h in handles):
                raise RuntimeError("Binder returned a null Markov handle")
            dispatch(workers, "markov", [(h.markov_w1, h.markov_w2, h.markov_table, 0) for h in handles])
            mark("markov done; starting run_agentx")
            agentx = run_agentx(workers, lib, ctx, seed, tokenizer, capture,
                                joined=capture is None and args.joined,
                                swimlane_level=args.swimlane_level, pmu=args.pmu)
            mark("run_agentx done")
            write_json(args.results / "agentx-16k.json", agentx)
            if args.dump_carry:
                carry = rank_results([worker.pool.submit(worker.read_carry) for worker in workers])
                write_json(args.results / "carry_dump.json", carry)
            if capture is None:
                mark("starting run_zh")
                zh_report = run_zh(workers, lib, ctx, tokenizer, prompt)
                write_json(args.results / "zh-turn.json", zh_report)
                mark("run_zh done")
    if capture is not None:
        publish_capture_names(capture, args.graph, swimlane_level=args.swimlane_level, pmu=args.pmu)
    timing = trace_timing(log, devices, agentx["steps"], agentx["launch_mode"])
    write_json(args.results / "timing.json", timing)
    print(json.dumps({name: value for name, value in timing.items() if name != "samples"}, indent=2))
    if zh_report is not None and not zh_report["ok"]:
        raise RuntimeError(f"{zh_report['error']}: {zh_report['text']!r}")


def load_model():
    if __package__:
        return import_module(".asc_k7_hbg", __package__)
    sys.path.insert(0, str(MODEL_DIR.parents[1]))
    return import_module(f"models.{MODEL_DIR.name}.asc_k7_hbg")


def main(args):
    seed, tokenizer = verify_fixture(args.agentx, args.lut, args.tokenizer)
    prompt = prompt_ids(args.prompt_file, tokenizer)
    lib = load_binder(args.binder)
    asc_k7_hbg = load_model()

    args.graph = args.graph.resolve()
    if args.plan or args.offline_preflight:
        if args.plan and not all((args.graph / name / "distributed_meta.json").is_file() for name in TASKS):
            asc_k7_hbg.build_asc_k7_graphs(args.graph)
        carry_words, counts = validate_graphs(args.graph, asc_k7_hbg)
        if args.offline_preflight or args.simpler_overlay is not None:
            load_runtime(args.simpler_overlay)
        if args.assemble:
            for name in TASKS:
                prepare_prebuilt(args.graph / name, "a5", BuildKind.DISTRIBUTED)
        if args.assemble or args.offline_preflight:
            load_graphs(args.graph, list(range(WORLD)))
        print(f"Offline preflight passed. Step nodes {counts['step']}, startup nodes {counts['markov']}, "
              f"carry INT64[{carry_words}], all binder symbols, AgentX prefix {seed[:4]}, tokenizer {args.tokenizer}")
        return
    if args.joined and not joined_launch_available():
        raise RuntimeError("Joined dispatch requires a Simpler build with joined launch bindings or --simpler-overlay")
    if args.joined is None:
        args.joined = not args.swimlane_only and joined_launch_available()
        if not args.joined and not args.swimlane_only:
            print("Stock Simpler is using rank-synchronized single-step dispatch.", flush=True)
    devices = [int(value) for value in re.split(r"[,\s]+", os.environ.get("TASK_DEVICE", "").strip()) if value]
    if len(devices) != WORLD or len(set(devices)) != WORLD or any(device < 0 for device in devices):
        raise ValueError("Device execution requires eight distinct IDs in TASK_DEVICE")
    carry_words, _ = validate_graphs(args.graph, asc_k7_hbg)
    bins = load_runtime(args.simpler_overlay)
    if args.pmu:
        # Simpler otherwise gives this environment variable precedence over CallConfig.
        os.environ["SIMPLER_PMU_EVENT_TYPE"] = str(PMU_PIPE_UTILIZATION)
    run(args, lib, seed, tokenizer, prompt, devices, bins, carry_words)


if __name__ == "__main__":
    main(_args)
