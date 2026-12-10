# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Replay DeepInfer Prefill MegaMoE in PyPTO L3 on A5."""

import argparse
import hashlib
import json
import math
import os
import statistics
import sys
from pathlib import Path

import torch


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--ep", type=int, choices=(2, 8), default=8)
    parser.add_argument("--kernel-dir", type=Path)
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--packed", type=Path)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--device")
    parser.add_argument("--counts", help="comma-separated active prefixes, one per rank")
    parser.add_argument("--correctness-only", action="store_true")
    parser.add_argument("--runtime-dir", type=Path)
    parser.add_argument("--summary-path", type=Path)
    parser.add_argument("--swimlane", type=int, choices=range(1, 5), default=0)
    options = parser.parse_args()
    if options.prepare and not all((options.fixture, options.weights, options.packed)):
        parser.error("--prepare requires --fixture, --weights and --packed")
    if not options.prepare and not options.compile_only and not all((options.fixture, options.packed)):
        parser.error("board replay requires --fixture and --packed")
    return options


args = parse_args()
EP = args.ep
ROWS, HIDDEN, INTERMEDIATE, TOPK = 4096, 5120, 2304, 6
LOCAL_EXPERTS, CLUSTERS = 48, 32
# Vendor-aligned workspace followed by one INT64 peer offset per rank.
WORKSPACE_BYTES = {2: 610_271_248, 8: 700_448_832}[EP]
counts = [int(n) for n in args.counts.split(",")] if args.counts else [ROWS] * EP
if len(counts) != EP or any(n < 0 or n > ROWS for n in counts) or not any(counts):
    raise ValueError(f"counts requires {EP} active prefixes between 0 and 4096 and at least one valid token")
if counts != [ROWS] * EP and not args.correctness_only:
    raise ValueError("partial-row replay is available in correctness-only mode")
PAYLOAD_BYTES = ROWS * HIDDEN
SCALE_BYTES = PAYLOAD_BYTES // 32
L1 = 2 * INTERMEDIATE * HIDDEN
L2 = HIDDEN * INTERMEDIATE
ROUTED_L1_BYTES = LOCAL_EXPERTS * L1 // 2
ROUTED_L1_SCALE_BYTES = LOCAL_EXPERTS * L1 // 32
ROUTED_L2_BYTES = LOCAL_EXPERTS * L2 // 2
ROUTED_L2_SCALE_BYTES = LOCAL_EXPERTS * L2 // 32
SHARED_L1_BYTES = L1
SHARED_L1_SCALE_BYTES = L1 // 32
SHARED_L2_BYTES = L2
SHARED_L2_SCALE_BYTES = L2 // 32

WEIGHT_SIZES = {
    "routed_l1": ROUTED_L1_BYTES, "routed_l1_scale": ROUTED_L1_SCALE_BYTES,
    "routed_l2": ROUTED_L2_BYTES, "routed_l2_scale": ROUTED_L2_SCALE_BYTES,
    "shared_l1": SHARED_L1_BYTES, "shared_l1_scale": SHARED_L1_SCALE_BYTES,
    "shared_l2": SHARED_L2_BYTES, "shared_l2_scale": SHARED_L2_SCALE_BYTES,
}
TENSORS = {
    "payload": ((EP, PAYLOAD_BYTES), torch.uint8),
    "scales": ((EP, SCALE_BYTES), torch.uint8),
    "route_ids": ((EP, ROWS, TOPK), torch.int64),
    "route_weights": ((EP, ROWS, TOPK), torch.float32),
    **{name: ((EP, size), torch.uint8) for name, size in WEIGHT_SIZES.items()},
    "active_rows": ((EP,), torch.int32),
    "output": ((EP, ROWS, HIDDEN), torch.bfloat16),
}


def mapped(path, shape, dtype, *, create=False):
    nbytes = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
    if create:
        with path.open("xb") as file:
            file.truncate(nbytes)
    if path.stat().st_size != nbytes:
        raise ValueError(f"unexpected file size for {path}, expected {nbytes} bytes")
    return torch.from_file(str(path), shared=True, size=nbytes, dtype=torch.uint8).view(dtype).reshape(shape)


def prepare():
    provenance = json.loads((args.weights / "ready.json").read_text())
    if Path(provenance["fixture"]).resolve() != args.fixture.resolve():
        raise ValueError("loaded native weight provenance references another fixture")
    args.packed.mkdir(parents=True, exist_ok=False)
    weight_dest = {name: mapped(args.packed / f"{name}.bin", (EP, size), torch.uint8, create=True)
                   for name, size in WEIGHT_SIZES.items()}
    orig_ids = mapped(args.fixture / "indices.bin", (EP, ROWS, TOPK), torch.int32)
    route_ids = mapped(args.packed / "route_ids.bin", (EP, ROWS, TOPK), torch.int64, create=True)
    route_ids.copy_(orig_ids)
    if not torch.equal(route_ids, orig_ids):
        raise ValueError("int64 conversion changed expert IDs")
    shared = torch.load(args.weights / "shared.pt", weights_only=True, mmap=True, map_location="cpu")
    for rank in range(EP):
        routed = torch.load(args.weights / f"routed-{rank}.pt", weights_only=True, mmap=True, map_location="cpu")
        source = (*routed[0], *routed[1], *shared[0], *shared[1])
        for (name, dest), data in zip(weight_dest.items(), source, strict=True):
            if not data.is_contiguous():
                raise ValueError(f"rank {rank} noncontiguous native weight {name}")
            dest[rank].copy_(data.view(torch.uint8).flatten())
        print(f"packed rank {rank}", flush=True)
    (args.packed / "ready.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Prepared {args.packed}", flush=True)


if args.prepare:
    prepare()
    raise SystemExit(0)

sys.path.insert(0, str(args.repo.resolve()))
import pypto.language as pl
import pypto.language.distributed as pld
from pypto.ir import DistributedConfig
from pypto.runtime import pto_isa_include_dir
from golden import TensorSpec, run


def specialize_source(kernel, *, publish):
    defines = f"#define DEEPINFER_REFERENCE_RANKS {EP}\n"
    if publish:
        defines += "#define DEEPINFER_REFERENCE_PUBLISH 1\n"
    text = defines + f'#include "{kernel.name}"\n'
    digest = hashlib.sha256(text.encode() + kernel.read_bytes()).hexdigest()
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    directory = cache / "pypto-lib" / "prefill-megamoe-reference" / digest
    directory.mkdir(parents=True, exist_ok=True)
    wrapper = directory / ("publish.cpp" if publish else "megamoe.cpp")
    if not wrapper.exists():
        temporary = directory / f"entry.{os.getpid()}.tmp"
        temporary.write_text(text)
        temporary.replace(wrapper)
    elif wrapper.read_text() != text:
        raise RuntimeError("Prefill MegaMoE source cache mismatch")
    return wrapper


KERNEL_DIR = (args.kernel_dir.resolve() if args.kernel_dir
              else args.repo.resolve() / "models/deepseek_v4_1_flash/kernels")
kernel_file = KERNEL_DIR / "prefill_megamoe_reference.cpp"
publish_source = specialize_source(kernel_file, publish=True)
megamoe_source = specialize_source(kernel_file, publish=False)
cann = Path(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest"))
include_dirs = [KERNEL_DIR, pto_isa_include_dir()]
for base in (cann / "compiler", cann, cann / (os.uname().machine + "-linux")):
    for relative in ("asc", "asc/include", "asc/include/basic_api", "include"):
        path = (base / relative).resolve()
        if path.is_dir() and path not in include_dirs:
            include_dirs.append(path)
include_dirs = tuple(include_dirs)


@pl.jit.extern(core_type="aiv", aiv_source=publish_source, include_dirs=include_dirs)
def publish(
    payload: pl.Tensor, scales: pl.Tensor, route_ids: pl.Tensor, route_weights: pl.Tensor,
    window: pl.InOut[pld.DistributedTensor],
) -> None:
    ...


@pl.jit.extern(core_type="mixed", aic_source=megamoe_source,
               aiv_source=megamoe_source, dual_aiv_dispatch=True, include_dirs=include_dirs)
def native_megamoe(
    routed_l1: pl.Tensor, routed_l1_scale: pl.Tensor,
    routed_l2: pl.Tensor, routed_l2_scale: pl.Tensor,
    shared_l1: pl.Tensor, shared_l1_scale: pl.Tensor,
    shared_l2: pl.Tensor, shared_l2_scale: pl.Tensor,
    window: pl.InOut[pld.DistributedTensor], output: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INT32],
) -> None:
    ...


@pl.jit(auto_scope=False)
def per_rank(
    payload: pl.Tensor[[PAYLOAD_BYTES], pl.UINT8],
    scales: pl.Tensor[[SCALE_BYTES], pl.UINT8],
    route_ids: pl.Tensor[[ROWS, TOPK], pl.INT64],
    route_weights: pl.Tensor[[ROWS, TOPK], pl.FP32],
    routed_l1: pl.Tensor[[ROUTED_L1_BYTES], pl.UINT8],
    routed_l1_scale: pl.Tensor[[ROUTED_L1_SCALE_BYTES], pl.UINT8],
    routed_l2: pl.Tensor[[ROUTED_L2_BYTES], pl.UINT8],
    routed_l2_scale: pl.Tensor[[ROUTED_L2_SCALE_BYTES], pl.UINT8],
    shared_l1: pl.Tensor[[SHARED_L1_BYTES], pl.UINT8],
    shared_l1_scale: pl.Tensor[[SHARED_L1_SCALE_BYTES], pl.UINT8],
    shared_l2: pl.Tensor[[SHARED_L2_BYTES], pl.UINT8],
    shared_l2_scale: pl.Tensor[[SHARED_L2_SCALE_BYTES], pl.UINT8],
    active_rows: pl.Tensor[[EP], pl.INT32],
    output: pl.Out[pl.Tensor[[ROWS, HIDDEN], pl.BF16]],
    window: pld.DistributedTensor, ep_rank: pl.Scalar[pl.INT32],
):
    active = pl.read(active_rows, [ep_rank])
    with pl.spmd(CLUSTERS, name_hint="publish") as published:
        publish(payload, scales, route_ids, route_weights, window)
    with pl.spmd(CLUSTERS, sync_start=True, name_hint="native_megamoe", deps=[published]):
        native_megamoe(routed_l1, routed_l1_scale, routed_l2, routed_l2_scale,
                       shared_l1, shared_l1_scale, shared_l2, shared_l2_scale,
                       window, output, active)


@pl.jit.host
def native_prefill_megamoe(
    payload: pl.Tensor[[EP, PAYLOAD_BYTES], pl.UINT8],
    scales: pl.Tensor[[EP, SCALE_BYTES], pl.UINT8],
    route_ids: pl.Tensor[[EP, ROWS, TOPK], pl.INT64],
    route_weights: pl.Tensor[[EP, ROWS, TOPK], pl.FP32],
    routed_l1: pl.Tensor[[EP, ROUTED_L1_BYTES], pl.UINT8],
    routed_l1_scale: pl.Tensor[[EP, ROUTED_L1_SCALE_BYTES], pl.UINT8],
    routed_l2: pl.Tensor[[EP, ROUTED_L2_BYTES], pl.UINT8],
    routed_l2_scale: pl.Tensor[[EP, ROUTED_L2_SCALE_BYTES], pl.UINT8],
    shared_l1: pl.Tensor[[EP, SHARED_L1_BYTES], pl.UINT8],
    shared_l1_scale: pl.Tensor[[EP, SHARED_L1_SCALE_BYTES], pl.UINT8],
    shared_l2: pl.Tensor[[EP, SHARED_L2_BYTES], pl.UINT8],
    shared_l2_scale: pl.Tensor[[EP, SHARED_L2_SCALE_BYTES], pl.UINT8],
    active_rows: pl.Tensor[[EP], pl.INT32],
    output: pl.Out[pl.Tensor[[EP, ROWS, HIDDEN], pl.BF16]],
):
    storage = pld.alloc_window_buffer([WORKSPACE_BYTES], dtype=pl.UINT8)
    for rank in pl.range(pld.world_size()):
        window = pld.window(storage, [WORKSPACE_BYTES], dtype=pl.UINT8)
        per_rank(payload[rank], scales[rank], route_ids[rank], route_weights[rank],
                 routed_l1[rank], routed_l1_scale[rank], routed_l2[rank], routed_l2_scale[rank],
                 shared_l1[rank], shared_l1_scale[rank], shared_l2[rank], shared_l2_scale[rank],
                 active_rows, output[rank], window, rank, device=rank)


def tensor_specs():
    from_fixture = {"payload": "payload.bin", "scales": "scales.bin", "route_weights": "weights.bin"}
    specs = []
    for name, (shape, dtype) in TENSORS.items():
        init_value = None
        if name == "active_rows":
            init_value = torch.tensor(counts, dtype=dtype)
        elif not args.compile_only and name != "output":
            source = (args.fixture / from_fixture[name] if name in from_fixture
                      else args.packed / f"{name}.bin")
            init_value = mapped(source, shape, dtype)
        specs.append(TensorSpec(name, list(shape), dtype, init_value=init_value,
                                resident=None if name == "active_rows" else "stacked"))
    return specs


def verify_output(output):
    shape, dtype = TENSORS["output"]
    expected = mapped(args.fixture / "output.bin", shape, dtype)
    for rank, active in enumerate(counts):
        if active == 0:
            continue
        actual = output[rank, :active]
        golden = expected[rank, :active]
        if not torch.count_nonzero(golden):
            raise RuntimeError(f"fixture rank {rank} unexpectedly has no nonzero golden values")
        if not torch.equal(actual.view(torch.int16), golden.view(torch.int16)):
            mask = actual.view(torch.int16) != golden.view(torch.int16)
            row, column = mask.nonzero()[0].tolist()
            delta = (actual.float() - golden.float()).abs().max().item()
            raise RuntimeError(f"rank {rank} [{row}, {column}], observed {actual[row, column].item()}, "
                               f"golden {golden[row, column].item()}, max abs error {delta}")
    digest = hashlib.sha256()
    for rank, active in enumerate(counts):
        digest.update(memoryview(output[rank, :active].view(torch.uint8).numpy()))
    output_sha256 = digest.hexdigest()
    print(f"BF16 exact bitwise match for {sum(counts)} valid rows across {EP} ranks, SHA256 {output_sha256}",
          flush=True)
    return output_sha256


def bench_samples(bench):
    if bench is None or bench.rounds != 100 or bench.warmup != 5:
        raise RuntimeError("expected exactly 100 measured rounds and 5 warmups")
    by_rank = {}
    for row in bench.rounds_dispatches:
        for rank, invocations in row.items():
            if len(invocations) != 1:
                raise RuntimeError(f"rank {rank}: expected one L3 dispatch per round")
            spans = [span.dur_us for span in invocations[0].spans
                     if span.name == "chip.run.runner_run.aicore_wall"]
            if len(spans) != 1:
                raise RuntimeError(f"rank {rank}: expected one AICore wall span per dispatch")
            by_rank.setdefault(rank, []).append(spans[0])
    if len(by_rank) != EP or any(len(values) != bench.rounds for values in by_rank.values()):
        raise RuntimeError("incomplete AICore timing samples")
    medians = {rank: statistics.median(values) for rank, values in by_rank.items()}
    round_max = list(map(max, zip(*by_rank.values(), strict=True)))
    return {
        "rounds": bench.rounds, "warmup": bench.warmup,
        "device_wall_us": bench.device_wall_us, "host_wall_us": bench.host_wall_us,
        "by_rank_us": bench.per_rank("device"), "aicore_by_rank_us": by_rank,
        "aicore_wall_us": round_max, "aicore_rank_p50_us": medians,
        "fastest_rank": min(medians, key=medians.get),
        "fastest_rank_p50_us": min(medians.values()),
        "per_round_max_p50_us": statistics.median(round_max),
    }


def main():
    devices = list(range(EP))
    if not args.compile_only:
        if not args.device or not args.runtime_dir or not args.summary_path:
            raise ValueError("board runs require --device, --runtime-dir and --summary-path")
        devices = [int(device) for device in args.device.split(",")]
        if len(devices) != EP or len(set(devices)) != EP:
            raise ValueError(f"EP{EP} requires {EP} distinct A5 device IDs")
        if not (args.packed / "ready.json").is_file():
            raise ValueError("prepare rank-stacked native weights on CPU before submitting the board job")
    result = run(
        fn=native_prefill_megamoe, specs=tensor_specs(), a5_default_runtime="host_build_graph",
        config=dict(backend_type="a5", execution_mode=False, enable_chip_swimlane=args.swimlane,
                    distributed_config=DistributedConfig(device_ids=devices, num_sub_workers=0),
                    ring_heap=(4 * 1024 ** 3,) * 4),
        return_tensors=not args.compile_only, compile_only=args.compile_only,
        runtime_dir=str(args.runtime_dir.resolve()) if args.runtime_dir else None,
    )
    print(f"complete ok={result.passed} root={result.work_dir}", flush=True)
    if not result.passed:
        raise SystemExit(result.error or 1)
    if args.compile_only:
        return
    summary = {"output_sha256": verify_output(result.tensors["output"]), "output_bitwise_matches_fixture": True,
               "devices": devices, "active_rows": counts, "slab": ROWS,
               "swimlane": args.swimlane, "work_dir": str(result.work_dir)}
    if not args.swimlane and not args.correctness_only:
        summary.update(bench_samples(result.bench))
        print(f"Fastest rank AICore wall p50 {summary['fastest_rank_p50_us']:.3f} us, "
              f"per-round max p50 {summary['per_round_max_p50_us']:.3f} us", flush=True)
    args.summary_path.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
