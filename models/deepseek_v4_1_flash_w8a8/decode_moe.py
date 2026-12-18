# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: devices=16
# ci: no-sim
"""Single-layer EP16 A3 W8A8 Decode MoE validation and benchmark entry."""

import argparse
import ctypes
import math
import re
import shutil
import statistics
import subprocess
import time
from pathlib import Path

import torch
import pypto.language as pl
import pypto.language.distributed as pld
from pypto.ir import DistributedCompiledProgram, DistributedConfig

import config as C
from golden import ScalarSpec, TensorSpec, ratio_allclose, run, validate_golden
from golden.runner import _bench_enabled

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-p", "--platform", choices=["a2a3"], default="a2a3")
    parser.add_argument("-d", "--device", default=",".join(map(str, range(16))))
    parser.add_argument("--tp", type=int, choices=C.SUPPORTED_TP_SIZES, default=4,
                        help="tensor-parallel size (DP = EP16 // TP; default 4)")
    parser.add_argument("--rows", type=int, default=8,
                        help="live token rows per DP group (default 8; e.g. 6/12/24/48 for TP1 DSpark BS16/32/64/128)")
    parser.add_argument("--fused", action="store_true")
    parser.add_argument("--repeat-experts", action="store_true", help="check upper expert slots and varied scales")
    parser.add_argument("--wait", action="store_true", help="wait for an idle 16-device A3 host")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--runtime-dir", type=Path)
    mode.add_argument("--compile-only", action="store_true", help="generate the graph only")
    mode.add_argument("--prepare", action="store_true", help="also build chip binaries without dispatch")
    args = parser.parse_args()
    if args.runtime_dir:
        cfg_text = (args.runtime_dir / "next_levels/l2_decode_moe/kernel_config.py").read_text()
        if ("fusedmoe_aic" in cfg_text) != args.fused:
            parser.error("The selected artifact and --fused must match")
        if not args.fused and ("dispatch_pair" in cfg_text) != (args.rows == 2 * args.tp):
            parser.error("The selected artifact row mode and --rows must match")
    devices = [int(device) for device in args.device.split(",")]
    if len(devices) != 16 or len(set(devices)) != 16 or min(devices) < 0:
        parser.error("EP16 requires sixteen distinct nonnegative device IDs")
    if args.wait and devices != list(range(C.EP_SIZE)):
        parser.error("--wait requires the full physical device range 0-15")
    dp = C.EP_SIZE // args.tp
    if not 1 <= args.rows <= 64 or args.rows % args.tp != 0:
        parser.error(f"--rows ({args.rows}) must be in 1..64 and divisible by --tp ({args.tp})")
    if (args.rows * dp * C._DEFAULT_FLASH.num_experts_per_tok) % C.EP_SIZE != 0:
        parser.error(f"total routes ({args.rows * dp * C._DEFAULT_FLASH.num_experts_per_tok}) must divide EP16 evenly")
    capacity = next((cap for cap in C.DECODE_CAPACITIES if cap >= args.rows), None)
    if capacity is None:
        parser.error(f"no Decode capacity in {C.DECODE_CAPACITIES} covers --rows {args.rows}")
    req_slots = 8 if (args.tp == 4 and args.rows <= 8) else 1
    C.configure(tp=args.tp, dp=dp, ep=C.EP_SIZE, decode_capacity=capacity, request_slots=req_slots, fused_moe=args.fused)

from moe import (
    AUX_WIDTH, D, EP_SIZE, HC_DIM, HC_MULT, META_COLS, META_ROWS, MIX_HC, MOE_INTER, N_EXPERTS,
    N_LOCAL_EXPERTS, ROUTE_WIDTH, SIGNAL_PAD, TOPK, TP_SIZE, clear_moe_signals, decode_moe_sublayer,
)
from expert_routed import golden_expert_routed
from expert_shared import golden_expert_shared
from gate import golden_gate_reference
from gemm import golden_activation_int8
from quant import pack_projection_int8_nz, pack_shared_gate_up
from rmsnorm import golden_rms_norm_tiled

# model config
E, L, K, I = EP_SIZE, N_LOCAL_EXPERTS, TOPK, MOE_INTER
T = min(64, C.DECODE_CAPACITY)
ROWS = args.rows if __name__ == "__main__" else 8
BATCH = ROWS * C.DP_SIZE
OWNED = ROWS // TP_SIZE
RECEIVED = BATCH * K // E
SOURCE_MASK = (1 << E) - 1
RECV = E * T * K
ALL_TWO_ROWS = int(ROWS == 2 * TP_SIZE)

# host preflight thresholds
_HOST_MIN_RAM_BYTES = 48 << 30
_HOST_MIN_SHM_BYTES = 24 << 30
_CHIP_MIN_FREE_HBM_MIB = 4096


@pl.jit(auto_scope=False)
def l2_decode_moe(
    source: pl.Tensor[[T, D], pl.BF16],
    norm: pl.Tensor[[D], pl.BF16],
    gate_w: pl.Tensor[[N_EXPERTS, D], pl.FP32],
    bias: pl.Tensor[[N_EXPERTS], pl.FP32],
    w1: pl.Tensor[[L, C.ROUTED_UP_K, C.ROUTED_UP_N], pl.INT8, C.ROUTED_LAYOUT],
    w2: pl.Tensor[[L, C.ROUTED_DOWN_K, C.ROUTED_DOWN_N], pl.INT8, C.ROUTED_LAYOUT],
    w3: pl.Tensor[[L, C.ROUTED_UP_K, C.ROUTED_UP_N], pl.INT8, C.ROUTED_LAYOUT],
    s1: pl.Tensor[[L, I], pl.FP32],
    s2: pl.Tensor[[L, D], pl.FP32],
    s3: pl.Tensor[[L, I], pl.FP32],
    shared13: pl.Tensor[[1, D, 2 * I], pl.INT8, pl.NZ],
    shared2: pl.Tensor[[1, I, D], pl.INT8, pl.NZ],
    ss1: pl.Tensor[[1, I], pl.FP32],
    ss2: pl.Tensor[[1, D], pl.FP32],
    ss3: pl.Tensor[[1, I], pl.FP32],
    recv_meta: pld.DistributedTensor[[META_ROWS, META_COLS], pl.INT32],
    payload: pld.DistributedTensor[[RECV, D], pl.INT8],
    aux: pld.DistributedTensor[[RECV, AUX_WIDTH], pl.FP32],
    arrived: pld.DistributedTensor[[E, SIGNAL_PAD], pl.INT32],
    data_ready: pld.DistributedTensor[[E, L, SIGNAL_PAD], pl.INT32],
    routed: pld.DistributedTensor[[T * K, D], pl.BF16],
    combined: pld.DistributedTensor[[E, L, SIGNAL_PAD], pl.INT32],
    rank: pl.Scalar[pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
    ids: pl.Out[pl.Tensor[[T, ROUTE_WIDTH], pl.INT32]],
    output: pl.Out[pl.Tensor[[T, D], pl.BF16]],
):
    """Run one Decode MoE sublayer and clear EP arrival signals."""
    # source is already mHC-collapsed; mHC tensors are unused with hc_precomputed=True.
    hidden = pl.create_tensor([T, HC_MULT, D], dtype=pl.FP32)
    pre = pl.create_tensor([T, HC_MULT], dtype=pl.FP32)
    fn = pl.create_tensor([MIX_HC, HC_DIM], dtype=pl.FP32)
    beta = pl.create_tensor([3], dtype=pl.FP32)
    base = pl.create_tensor([MIX_HC], dtype=pl.FP32)
    post = pl.create_tensor([T, HC_MULT], dtype=pl.FP32)
    residual = pl.create_tensor([T, HC_MULT, HC_MULT], dtype=pl.FP32)
    normed = pl.create_tensor([T, D], dtype=pl.BF16)
    weights = pl.create_tensor([T, ROUTE_WIDTH], dtype=pl.FP32)
    codes = pl.create_tensor([T, D], dtype=pl.INT8)
    scales = pl.create_tensor([1, T], dtype=pl.FP32)
    deps = pl.array.create(1, pl.TASK_ID)
    up: pl.Tensor[[D, 2 * I], pl.INT8, pl.NZ] = shared13[0]
    down: pl.Tensor[[I, D], pl.INT8, pl.NZ] = shared2[0]
    decode_moe_sublayer(
        hidden, pre, fn, beta, base, norm, gate_w, bias,
        w1, s1, w2, s2, w3, s3, up, ss1, down, ss2, ss3,
        recv_meta, payload, aux, arrived, data_ready, routed, combined,
        source, output, pre, post, residual, normed, ids, weights,
        num_tokens, rank, rank % TP_SIZE, pl.const(1, pl.INT32), deps, deps,
        False, True, T, codes, scales, pl.const(SOURCE_MASK, pl.INDEX), False, False,
        all_two_rows=pl.const(ALL_TWO_ROWS, pl.INDEX), local_experts=L, top_k=K,
    )
    clear_moe_signals(output, arrived, data_ready, combined, (0, 0), False)
    return ids, output


@pl.jit.host
def l3_decode_moe(
    source: pl.Tensor[[E, T, D], pl.BF16],
    norm: pl.Tensor[[E, D], pl.BF16],
    gate_w: pl.Tensor[[E, N_EXPERTS, D], pl.FP32],
    bias: pl.Tensor[[E, N_EXPERTS], pl.FP32],
    # Routed weights upload as [K, N] when NZ-packed and [N, K] otherwise.
    w1: pl.Tensor[[E, L, C.ROUTED_UP_K, C.ROUTED_UP_N], pl.INT8],
    w2: pl.Tensor[[E, L, C.ROUTED_DOWN_K, C.ROUTED_DOWN_N], pl.INT8],
    w3: pl.Tensor[[E, L, C.ROUTED_UP_K, C.ROUTED_UP_N], pl.INT8],
    s1: pl.Tensor[[E, L, I], pl.FP32],
    s2: pl.Tensor[[E, L, D], pl.FP32],
    s3: pl.Tensor[[E, L, I], pl.FP32],
    shared13: pl.Tensor[[E, 1, D, 2 * I], pl.INT8, pl.NZ],
    shared2: pl.Tensor[[E, 1, I, D], pl.INT8, pl.NZ],
    ss1: pl.Tensor[[E, 1, I], pl.FP32],
    ss2: pl.Tensor[[E, 1, D], pl.FP32],
    ss3: pl.Tensor[[E, 1, I], pl.FP32],
    ids: pl.Out[pl.Tensor[[E, T, ROUTE_WIDTH], pl.INT32]],
    output: pl.Out[pl.Tensor[[E, T, D], pl.BF16]],
    num_tokens: pl.Scalar[pl.INT32],
):
    """Allocate EP16 symmetric windows and dispatch l2_decode_moe across 16 devices."""
    meta_buf = pld.alloc_window_buffer([META_ROWS, META_COLS], dtype=pl.INT32)
    payload_buf = pld.alloc_window_buffer([RECV, D], dtype=pl.INT8)
    aux_buf = pld.alloc_window_buffer([RECV, AUX_WIDTH], dtype=pl.FP32)
    arrived_buf = pld.alloc_window_buffer([E, SIGNAL_PAD], dtype=pl.INT32)
    data_buf = pld.alloc_window_buffer([E, L, SIGNAL_PAD], dtype=pl.INT32)
    routed_buf = pld.alloc_window_buffer([T * K, D], dtype=pl.BF16)
    combined_buf = pld.alloc_window_buffer([E, L, SIGNAL_PAD], dtype=pl.INT32)
    for rank in pl.range(pld.world_size()):
        recv_meta = pld.window(meta_buf, [META_ROWS, META_COLS], dtype=pl.INT32)
        payload = pld.window(payload_buf, [RECV, D], dtype=pl.INT8)
        aux = pld.window(aux_buf, [RECV, AUX_WIDTH], dtype=pl.FP32)
        arrived = pld.window(arrived_buf, [E, SIGNAL_PAD], dtype=pl.INT32)
        data_ready = pld.window(data_buf, [E, L, SIGNAL_PAD], dtype=pl.INT32)
        routed = pld.window(routed_buf, [T * K, D], dtype=pl.BF16)
        combined = pld.window(combined_buf, [E, L, SIGNAL_PAD], dtype=pl.INT32)
        l2_decode_moe(
            source[rank], norm[rank], gate_w[rank], bias[rank],
            w1[rank], w2[rank], w3[rank], s1[rank], s2[rank], s3[rank],
            shared13[rank], shared2[rank], ss1[rank], ss2[rank], ss3[rank],
            recv_meta, payload, aux, arrived, data_ready, routed, combined, rank, num_tokens,
            ids[rank], output[rank], device=rank,
        )
    return ids, output


def comparisons():
    """Return exact top-k ID and BF16 owned-row comparators."""
    close = ratio_allclose(atol=0.003, rtol=0.03, max_error_ratio=0.005)

    def compare_ids(actual, expected, **kwargs):
        return torch.equal(actual[:, :OWNED, :K], expected[:, :OWNED, :K]), f"all {E * OWNED * K} routed expert IDs"

    def compare_owned(actual, expected, **kwargs):
        # Each TP rank owns only its interleaved rows. Other rows are undefined.
        for rank in range(EP_SIZE):
            rows = slice(rank % TP_SIZE, ROWS, TP_SIZE)
            ok, detail = close(actual[rank, rows], expected[rank, rows], **kwargs)
            if not ok:
                return False, f"rank {rank}: {detail}"
        return True, f"{BATCH} owned FFN outputs"

    return {"ids": compare_ids, "output": compare_owned}


def wait_for_host():
    """Wait until all 16 physical A3 devices are healthy, idle, and have enough host/HBM headroom."""
    driver = Path("/usr/local/Ascend/driver/lib64/driver/libascend_hal.so")
    hal = ctypes.CDLL(str(driver) if driver.exists() else "libascend_hal.so")
    for rank in range(E):
        physical = ctypes.c_uint32(0xffffffff)
        if hal.drvDeviceGetPhyIdByIndex(rank, ctypes.byref(physical)) or physical.value != rank:
            raise RuntimeError(f"Expected physical device {rank} at logical index {rank}")
    available = int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1]) * 1024
    if available < _HOST_MIN_RAM_BYTES:
        raise RuntimeError("EP16 Golden requires 48 GiB of free host memory including headroom")
    if shutil.disk_usage("/dev/shm").free < _HOST_MIN_SHM_BYTES:
        raise RuntimeError("EP16 resident weights need 24 GiB of free shared memory including headroom")
    previous = None
    while True:
        report = subprocess.check_output(["npu-smi", "info"], text=True, timeout=15)
        cards, _, processes = report.partition("Process id")
        free = set(re.findall(r"No running processes found in NPU (\d+)", processes))
        healthy = re.findall(r"\|\s*(\d+)\s+Ascend910\s*\|\s*OK\s*\|[^\n]+\n"
                             r"\|\s*([01])\s+(\d+)\s*\|[^|]+\|\s*0\s+[^|]*?(\d+)\s*/\s*(\d+)\s*\|", cards)
        if not healthy and "Ascend910" not in cards:
            raise RuntimeError(f"Unable to parse Ascend910 chips from `npu-smi info` output:\n{report}")
        ready = {int(dev) for card, chip, dev, used, total in healthy
                 if card in free and int(dev) == 2 * int(card) + int(chip) and int(total) - int(used) >= _CHIP_MIN_FREE_HBM_MIB}
        missing = sorted(set(range(E)) - ready)
        if not missing:
            print(report, flush=True)
            return
        if missing != previous:
            print(report, flush=True)
            print("Waiting for healthy idle physical IDs:", missing, flush=True)
            previous = missing
        time.sleep(5)


def fixture(expected, repeat_experts=False, wait=False):
    """Build deterministic W8A8 inputs, balanced top-k routing, and the CPU reference closure."""
    rng = torch.Generator().manual_seed(1210)
    source = torch.randint(0, 2, (C.DP_SIZE, T, D), generator=rng).bfloat16() * 2 - 1
    # Use 0 when multiple tokens share an expert so cross-token gate terms do not cancel.
    source[:, :ROWS, :BATCH] = 0 if (repeat_experts or BATCH * TOPK > N_EXPERTS) else -1
    if repeat_experts:
        source[:, :ROWS, BATCH::2] *= torch.linspace(0.5, 1.5, ROWS).bfloat16()[:, None]
    gate = torch.zeros(N_EXPERTS, D)
    # Assign six distinct destinations per token with non-tied descending scores.
    for token in range(BATCH):
        source[token // ROWS, token % ROWS, token] = 1
        for k in range(TOPK):
            route = token * TOPK + k
            slot = (route // EP_SIZE) % N_LOCAL_EXPERTS
            if repeat_experts:
                slot = N_LOCAL_EXPERTS - 1 - (slot // 2)
            expert = (route % EP_SIZE) * N_LOCAL_EXPERTS + slot
            gate[expert, token] = 4.0 - k * 0.5

    def bank(rows, cols):
        return torch.randint(-2, 3, (rows, cols), dtype=torch.int8, generator=rng)

    def expert_bank(rows, cols):
        # Overlapping host views give each expert distinct weights before NZ packing.
        sequence = bank(rows + N_EXPERTS - 1, cols)
        return sequence.unfold(0, rows, 1).transpose(1, 2).unflatten(0, (EP_SIZE, N_LOCAL_EXPERTS))

    factor = torch.exp2(torch.randint(-1, 2, (EP_SIZE, N_LOCAL_EXPERTS, D), generator=rng).float())
    shared1, shared3, shared2 = bank(D, MOE_INTER), bank(D, MOE_INTER), bank(MOE_INTER, D)
    data = dict(
        source=source.repeat_interleave(TP_SIZE, 0), norm=torch.ones(EP_SIZE, D, dtype=torch.bfloat16),
        gate_w=gate.expand(EP_SIZE, -1, -1), bias=torch.zeros(EP_SIZE, N_EXPERTS),
        w1=expert_bank(MOE_INTER, D), w2=expert_bank(D, MOE_INTER), w3=expert_bank(MOE_INTER, D),
        s1=torch.full((EP_SIZE, N_LOCAL_EXPERTS, MOE_INTER), 1 / 128),
        s2=factor / 64, s3=torch.full((EP_SIZE, N_LOCAL_EXPERTS, MOE_INTER), 1 / 128),
        shared13=pack_shared_gate_up(shared1.t(), shared3.t()).expand(EP_SIZE, -1, -1, -1, -1),
        shared2=pack_projection_int8_nz(shared2).expand(EP_SIZE, -1, -1, -1, -1),
        ss1=torch.full((EP_SIZE, 1, MOE_INTER), 1 / 128), ss2=torch.full((EP_SIZE, 1, D), 1 / 64),
        ss3=torch.full((EP_SIZE, 1, MOE_INTER), 1 / 128),
    )

    if repeat_experts:
        data["s3"] *= 2
        data["ss3"] *= 2

    def golden(tensors):
        """Compute CPU reference RMSNorm, gate, and shared/routed W8A8 FFN."""
        x = tensors["source"][::TP_SIZE, :ROWS].reshape(BATCH, D)
        norm = golden_rms_norm_tiled(x, tensors["norm"][0])
        weights, ids = golden_gate_reference(norm.float(), tensors["gate_w"][0], tensors["bias"][0])
        destinations = ids.long() // N_LOCAL_EXPERTS
        if torch.bincount(destinations.flatten(), minlength=EP_SIZE).tolist() != [RECEIVED] * EP_SIZE:
            raise ValueError("Unbalanced reference dispatch")
        codes = golden_activation_int8(norm)
        scales = norm.float().abs().amax(-1, keepdim=True) / 127
        shared = golden_expert_shared(
            codes, scales, shared1, tensors["ss1"][0], shared3, tensors["ss3"][0], shared2, tensors["ss2"][0],
        )
        acc = shared.float()
        for token in range(BATCH):
            for k in range(TOPK):
                owner, slot = divmod(int(ids[token, k]), N_LOCAL_EXPERTS)
                routed = golden_expert_routed(
                    codes[token : token + 1], scales[token : token + 1], weights[token, k : k + 1],
                    tensors["w1"][owner, slot], tensors["s1"][owner, slot : slot + 1],
                    tensors["w3"][owner, slot], tensors["s3"][owner, slot : slot + 1],
                    tensors["w2"][owner, slot], tensors["s2"][owner, slot : slot + 1],
                )
                if not routed.any() or not shared[token].any():
                    raise ValueError("Degenerate expert output")
                acc[token] += routed[0].float()
        tensors["ids"].zero_()
        for token in range(BATCH):
            group, row = divmod(token, ROWS)
            rank = group * TP_SIZE + row % TP_SIZE
            tensors["ids"][rank, row // TP_SIZE, :K] = ids[token]
            tensors["output"][rank, row] = acc[token].bfloat16()
        expected.update(ids=tensors["ids"], output=tensors["output"])
        if wait:
            wait_for_host()

    return data, golden


def pack_routed(weight):
    """Pack [E, L, N, K] routed weights into Ascend INT8 NZ [E, L, K, N] buffers."""
    ranks, experts, n, k = weight.shape
    packed = weight.new_empty(ranks, experts, k, n).share_memory_()
    for rank in range(ranks):
        for expert in range(experts):
            packed[rank, expert] = pack_projection_int8_nz(weight[rank, expert].t()).view(k, n)
    return packed


def build_specs(data):
    """Build Golden TensorSpecs and ScalarSpecs for l3_decode_moe."""
    def resident(name, shape, dtype=torch.float32):
        return TensorSpec(name, shape, dtype, init_value=data.get(name), resident="stacked")

    def routed(name, k, n):
        if C.PACKED_ROUTED_WEIGHTS:
            return TensorSpec(
                name, [E, L, n, k], torch.int8, init_value=data.get(name), resident="stacked",
                pack_for_upload=lambda tensors: pack_routed(tensors[name]), upload_shape=[E, L, k, n],
            )
        return TensorSpec(name, [E, L, n, k], torch.int8, init_value=data.get(name), resident="stacked")

    return [
        resident("source", [E, T, D], torch.bfloat16),
        resident("norm", [E, D], torch.bfloat16),
        resident("gate_w", [E, N_EXPERTS, D]),
        resident("bias", [E, N_EXPERTS]),
        routed("w1", D, I), routed("w2", I, D), routed("w3", D, I),
        resident("s1", [E, L, I]), resident("s2", [E, L, D]), resident("s3", [E, L, I]),
        # Shared NZ weights use 16x32 INT8 fractal tiles: [E, N//32, K//16, 16, 32].
        resident("shared13", [E, 2 * I // 32, D // 16, 16, 32], torch.int8),
        resident("shared2", [E, D // 32, I // 16, 16, 32], torch.int8),
        resident("ss1", [E, 1, I]), resident("ss2", [E, 1, D]), resident("ss3", [E, 1, I]),
        TensorSpec("ids", [E, T, ROUTE_WIDTH], torch.int32),
        TensorSpec("output", [E, T, D], torch.bfloat16),
        ScalarSpec("num_tokens", torch.int32, ROWS, compile_runtime=True),
    ]


def max_rank_samples(bench):
    """Return per-round max-rank effective_us samples after validating all 16 ranks."""
    if bench is None or bench.fallback_flattened:
        raise ValueError("Missing grouped MoE measurements")
    ranks = bench.per_rank("effective")
    if len(ranks) != E or any(len(row) != bench.rounds or any(not math.isfinite(t) or t <= 0 for t in row)
                              for row in ranks.values()):
        raise ValueError("Missing or invalid EP16 effective_us samples")
    return bench.per_round("effective")


if __name__ == "__main__":
    compile_only = args.compile_only or args.prepare
    benchmark = not compile_only and _bench_enabled()
    if not compile_only and args.wait:
        wait_for_host()
    expected = {}
    data, golden = ({}, None) if compile_only else fixture(expected, args.repeat_experts, args.wait)
    compare = comparisons()
    dist = DistributedConfig(device_ids=devices, num_sub_workers=0)
    result = run(
        fn=l3_decode_moe,
        specs=build_specs(data),
        golden_fn=golden,
        compare_fn=compare,
        compile_only=compile_only,
        runtime_dir=args.runtime_dir,
        return_tensors=benchmark,
        config=dict(backend_type=args.platform, execution_mode=False, distributed_config=dist),
    )
    if not result.passed:
        raise RuntimeError(result.error or "MoE validation failed")
    if args.prepare:
        from pypto.runtime.distributed_runner import _assemble_chip_callables

        _assemble_chip_callables(DistributedCompiledProgram.from_dir(result.work_dir))
        print("BINARY READY", result.work_dir)
    elif compile_only:
        print("GRAPH READY", result.work_dir)
    elif benchmark:
        # Golden checks warmup[0]. Validate once more after communication window reuse.
        validate_golden({name: result.tensors[name] for name in expected}, expected, compare_fn=compare)
        samples = max_rank_samples(result.bench)
        fastest = min(statistics.median(row) for row in result.bench.per_rank("effective").values())
        print(
            f"MOE 1L | tp={TP_SIZE} dp={C.DP_SIZE} rows={ROWS} owned={OWNED} batch={BATCH} "
            f"cap={C.DECODE_CAPACITY} fused={int(args.fused)} | "
            f"max rank P50={statistics.median(samples):.3f} us | fastest rank median={fastest:.3f} us"
        )
        print("Per-round max rank effective_us", samples)
