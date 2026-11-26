# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


# ci: no-sim
"""Offline builds and device calibration of A5 communication, scheduling and memory paths."""

import argparse
import json
import math
import subprocess
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from fnmatch import fnmatchcase
from itertools import product
from pathlib import Path
from time import perf_counter_ns

import pypto.language as pl
import pypto.language.distributed as pld
import torch
from golden import normalize_config
from pypto.ir import DistributedConfig
from pypto.pypto_core import passes
from pypto.runtime import pto_isa_include_dir
from pypto.runtime.bench import _capture_fd_stderr, _parse_stats_from_strace, _replay_captured_stderr
from pypto.runtime.device_runner import _compile_and_assemble
from pypto.runtime.log_config import configure_log, current_level

from models.deepseek_v4_1_flash_lowlat.collectives import wait_band, wait_peers
from models.deepseek_v4_1_flash_lowlat.decode_shapes import SIGNAL_WORDS
from models.deepseek_v4_1_flash_lowlat.projection import KERNELS

SUITES = ("comm", "sched", "tcvt", "host_engram")
RUNTIMES = {
    "percounter": passes.RuntimeKind.HOST_BUILD_GRAPH,
    "hbg-experimental": passes.RuntimeKind.HOST_BUILD_GRAPH_EXPERIMENTAL,
    "tmr": passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER,
}
COMM_BYTES = (64, 2048, 7680, 15360, 24576, 61440, 98304, 122880)
COMM_PATTERNS = ("single", "ring", "fan_in")
SCHED_LENGTHS = (1, 8, 32, 128)
SCHED_ENGINES = ("aiv", "aic", "mix", "wait_4_3")
HOST_ROWS = 144
HOST_WIDTH = 256
TABLE_ROWS = 1024
N_CLUSTERS = 36
HOST_READERS = 24
SEED = 305


@pl.jit(auto_scope=False)
def comm_rank(
    source: pl.Tensor, out: pl.Out[pl.Tensor], inbox: pld.DistributedTensor, signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], epoch_state: pl.Tensor,
    tp: pl.constexpr, words: pl.constexpr, tile: pl.constexpr, pattern: pl.constexpr, burst: pl.constexpr,
):
    active = tp > 1
    peer = pl.cast((rank + 1) % tp, pl.INT32)
    if pattern == "single":
        active = tp > 1 and rank == 0
        peer = pl.cast(1, pl.INT32)
    if pattern == "fan_in":
        active = rank != 0
        peer = pl.cast(0, pl.INT32)
    if active:
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="comm_put_notify", allow_early_resolve=True,
                   no_dep_args=[inbox, signal]):
            epoch = pl.read(epoch_state, [0])
            for shot in pl.range(burst):
                pld.tensor.put(inbox, peer, source, [rank, 0], [0, 0], [1, words],
                               chunk_rows=1, chunk_cols=tile, pipeline=True)
            pld.system.notify(signal, peer, [rank, 0], epoch, op=pld.NotifyOp.Set)
    low = pl.system.task_invalid()
    high = pl.system.task_invalid()
    if tp > 1:
        if pattern == "fan_in":
            if rank == 0:
                low, high = wait_peers(signal, rank, epoch_state, tp, 0, 0, 0, 0)
        elif pattern == "ring":
            sender = (rank + tp - 1) % tp
            low = wait_band(signal, sender, epoch_state, 0, 0, 0)
        else:
            if rank == 1:
                low = wait_band(signal, 0, epoch_state, 0, 0, 0)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="comm_readback", deps=[low, high]):
        for sender in pl.range(tp):
            receives = False
            if tp > 1:
                if pattern == "ring":
                    receives = (sender + 1) % tp == rank
                elif pattern == "fan_in":
                    receives = rank == 0 and sender != 0
                else:
                    receives = rank == 1 and sender == 0
            for col in pl.range(0, words, tile):
                if receives:
                    data = pl.load(inbox, [sender, col], [1, tile])
                elif sender == rank:
                    data = pl.load(source, [0, col], [1, tile])
                else:
                    data = pl.tile.full([1, tile], pl.INT32, 0)
                pl.store(data, [sender, col], out)
    return out


@pl.jit.host
def comm_entry(
    source: pl.Tensor, out: pl.Out[pl.Tensor], epoch: pl.Tensor,
    tp: pl.constexpr, words: pl.constexpr, tile: pl.constexpr, pattern: pl.constexpr, burst: pl.constexpr,
):
    data = pld.alloc_window_buffer([tp, words], dtype=pl.INT32)
    signals = pld.alloc_window_buffer([tp, SIGNAL_WORDS], dtype=pl.INT32)
    for rank in pl.range(pld.world_size()):
        inbox = pld.window(data, [tp, words], dtype=pl.INT32)
        signal = pld.window(signals, [tp, SIGNAL_WORDS], dtype=pl.INT32)
        comm_rank(source[rank], out[rank], inbox, signal, rank, epoch[rank],
                  tp, words, tile, pattern, burst, device=rank)
    return out


@pl.jit.inline(auto_scope=False)
def sched_dag(
    marker: pl.Tensor, identity: pl.Tensor, bias: pl.Tensor, out: pl.Out[pl.Tensor],
    signal: pld.DistributedTensor, length: pl.constexpr,
    engine: pl.constexpr, early: pl.constexpr, fanout: pl.constexpr,
):
    if engine == "wait_4_3":
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="sched_seed_waits") as seeded:
            for row in pl.range(7):
                pl.write(signal, [row, 0], pl.cast(1, pl.INT32))
        previous = seeded
    else:
        previous = pl.system.task_invalid()
    first = previous
    for step in pl.range(length):
        inp = marker
        if not fanout:
            if step > 0:
                inp = out[step - 1]
        if engine == "wait_4_3":
            with pl.at(level=pl.Level.CORE_GROUP, name_hint="sched_wait4", deps=[previous],
                       no_dep_args=[signal]) as waiting_low:
                for row in pl.range(4):
                    pld.system.defer_wait(signal, [row, 0], 1, cmp=pld.WaitCmp.Ge)
            with pl.at(level=pl.Level.CORE_GROUP, name_hint="sched_wait3", deps=[previous],
                       no_dep_args=[signal]) as waiting_high:
                for row in pl.range(4, 7):
                    pld.system.defer_wait(signal, [row, 0], 1, cmp=pld.WaitCmp.Ge)
            low = waiting_low
            high = waiting_high
        else:
            low = previous
            high = pl.system.task_invalid()
        dest = out[step]
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="sched_marker", deps=[low, high],
                   allow_early_resolve=early) as next_marker:
            if engine == "aic":
                a = pl.load(inp, [0, 0], [16, 16])
                b = pl.load(identity, [0, 0], [16, 16])
                c = pl.load(bias, [0, 0], [1, 16])
                incremented = pl.tile.matmul_bias(a, b, c, tf32_mode="round_even")
                pl.store(incremented, [0, 0], dest)
            elif engine == "mix":
                acc = pl.matmul(inp[:, :], identity[:, :], tf32_mode="round_even")
                dest[:, :] = pl.add(acc, 1.0)
            else:
                dest[:, :] = pl.add(inp[:, :], 1.0)
        if not fanout:
            previous = next_marker
        else:
            previous = first
    return out


@pl.jit.graph
def sched_graph(
    marker: pl.Tensor, identity: pl.Tensor, bias: pl.Tensor, out: pl.InOut[pl.Tensor],
    signal: pl.InOut[pld.DistributedTensor], length: pl.constexpr,
    engine: pl.constexpr, early: pl.constexpr, fanout: pl.constexpr,
):
    out = sched_dag(marker, identity, bias, out, signal, length, engine, early, fanout)
    return out, signal


@pl.jit(auto_scope=False)
def sched_rank(
    marker: pl.Tensor, identity: pl.Tensor, bias: pl.Tensor, out: pl.Out[pl.Tensor],
    signal: pld.DistributedTensor, length: pl.constexpr,
    engine: pl.constexpr, early: pl.constexpr, fanout: pl.constexpr,
    replay: pl.constexpr, graph_launches: pl.constexpr,
):
    for repeat in pl.range(graph_launches):
        dst = out[repeat]
        if replay:
            dst, signal = sched_graph(marker, identity, bias, dst, signal, length, engine, early, fanout)
        else:
            sched_dag(marker, identity, bias, dst, signal, length, engine, early, fanout)
    return out


@pl.jit.host
def sched_replay_entry(
    marker: pl.Tensor, identity: pl.Tensor, bias: pl.Tensor, out: pl.Out[pl.Tensor],
    length: pl.constexpr, engine: pl.constexpr, early: pl.constexpr, fanout: pl.constexpr,
    replay: pl.constexpr, graph_launches: pl.constexpr,
):
    slots = pld.alloc_window_buffer([7, SIGNAL_WORDS], dtype=pl.INT32)
    for rank in pl.range(pld.world_size()):
        signal = pld.window(slots, [7, SIGNAL_WORDS], dtype=pl.INT32)
        sched_rank(marker[rank], identity[rank], bias[rank], out[rank], signal, length,
                   engine, early, fanout, replay, graph_launches, device=rank)
    return out


TCVT_SOURCE = KERNELS / "tier0_tcvt.cpp"


@pl.jit.extern(core_type="mixed", aic_source=TCVT_SOURCE, aiv_source=TCVT_SOURCE, dual_aiv_dispatch=True,
               include_dirs=(pto_isa_include_dir(),))
def _tcvt_cluster(
    packed: pl.Tensor, activation: pl.Tensor, a_scale: pl.Tensor, b_scale: pl.Tensor, out: pl.Out[pl.Tensor],
    n_panels: pl.Scalar[pl.INDEX], k_panels: pl.Scalar[pl.INDEX], aivs: pl.Scalar[pl.INDEX],
    slots: pl.Scalar[pl.INDEX], mode: pl.Scalar[pl.INDEX], repeats: pl.Scalar[pl.INDEX],
) -> pl.Tensor:
    return out


@pl.jit(auto_scope=False)
def tcvt_rank(
    packed: pl.Tensor, activation: pl.Tensor, a_scale: pl.Tensor, b_scale: pl.Tensor, out: pl.Out[pl.Tensor],
    knobs: pl.Tensor,
):
    n_panels = pl.read(knobs, [0])
    k_panels = pl.read(knobs, [1])
    aivs = pl.read(knobs, [2])
    slots = pl.read(knobs, [3])
    mode = pl.read(knobs, [4])
    repeats = pl.read(knobs, [6])
    clusters = 1
    if pl.read(knobs, [5]) != 0:
        clusters = pl.min(pl.system.available_cluster_count(), pl.cast(pl.read(knobs, [5]), pl.INDEX))
    with pl.spmd(clusters, name_hint="tcvt_cluster"):
        out = _tcvt_cluster(packed, activation, a_scale, b_scale, out, n_panels, k_panels, aivs, slots, mode, repeats)
    return out


@pl.jit.host
def tcvt_entry(
    packed: pl.Tensor, activation: pl.Tensor, a_scale: pl.Tensor, b_scale: pl.Tensor, out: pl.Out[pl.Tensor],
    knobs: pl.Tensor,
):
    for rank in pl.range(pld.world_size()):
        tcvt_rank(packed[rank], activation[rank], a_scale[rank], b_scale[rank], out[rank],
                  knobs[rank], device=rank)
    return out


@pl.jit(auto_scope=False)
def host_engram_rank(
    table: pld.DistributedTensor, indices: pl.Tensor, owners: pl.Tensor, scale: pl.Tensor, lut: pl.Tensor,
    raw: pl.Out[pl.Tensor], decoded: pl.Out[pl.Tensor], rank: pl.Scalar[pl.INT32],
    remote_urma: pl.constexpr, decode: pl.constexpr,
):
    with pl.spmd(HOST_READERS, name_hint="host_read_144") as mapped:
        for row in pl.range(pl.tile.get_block_idx(), HOST_ROWS, HOST_READERS):
            index = pl.read(indices, [0, row])
            owner = pl.read(owners, [0, row])
            if owner == rank:
                data = pl.load(table, [index, 0], [1, HOST_WIDTH])
                pl.store(data, [row, 0], raw)
            elif not remote_urma:
                data = pld.tile.remote_load(table, owner, [index, 0], [1, HOST_WIDTH])
                pl.store(data, [row, 0], raw)
    gathered = mapped
    if remote_urma:
        # Finish local Host MTE before URMA. One request per block keeps the
        # deferred registrations in each wave bounded.
        for wave in pl.range(HOST_ROWS // HOST_READERS):
            with pl.spmd(HOST_READERS, name_hint="host_urma_wave", deps=[gathered]) as fetched:
                row = wave * HOST_READERS + pl.tile.get_block_idx()
                owner = pl.read(owners, [0, row])
                if owner != rank:
                    index = pl.read(indices, [0, row])
                    pld.tensor.get_async(raw, owner, table, [row, 0], [index, 0], [1, HOST_WIDTH])
            gathered = fetched
    if decode:
        flat_scale = pl.reshape(scale, [1, HOST_ROWS * 4])
        with pl.spmd(HOST_READERS, deps=[gathered], name_hint="host_lut_scale_decode"):
            for chunk in pl.range(pl.tile.get_block_idx(), HOST_ROWS // 4, HOST_READERS):
                gains = pl.cast(flat_scale[0:1, chunk * 16 : (chunk + 1) * 16], pl.FP32)
                for token in pl.range(4):
                    row = chunk * 4 + token
                    for group in pl.range(4):
                        col = group * 64
                        code = raw[row : row + 1, col : col + 64]
                        lut_indices = pl.add(pl.cast(code, pl.INT32), 128)
                        value = pl.gather(lut, dim=-1, index=lut_indices)
                        gain = pl.read(gains, [0, token * 4 + group])
                        scaled = pl.cast(pl.mul(value, gain), pl.BF16, mode="rint")
                        decoded[row : row + 1, col : col + 64] = scaled
    return raw, decoded


@pl.jit.host
def host_engram_entry(
    indices: pl.Tensor, owners: pl.Tensor, scale: pl.Tensor, lut: pl.Tensor,
    raw: pl.Out[pl.Tensor], decoded: pl.Out[pl.Tensor], remote_urma: pl.constexpr, decode: pl.constexpr,
):
    host_table = pld.alloc_window_buffer([TABLE_ROWS, HOST_WIDTH], dtype=pl.INT8, memory_source="host", init="table")
    for rank in pl.range(pld.world_size()):
        table = pld.window(host_table, [TABLE_ROWS, HOST_WIDTH], dtype=pl.INT8)
        host_engram_rank(table, indices[rank], owners[rank], scale[rank], lut[rank],
                         raw[rank], decoded[rank], rank, remote_urma, decode, device=rank)
    return raw, decoded


@pl.jit(auto_scope=False)
def evict_rank(touch: pl.Tensor, result: pl.Out[pl.Tensor]):
    with pl.spmd(64, name_hint="tier0_l2_scrub"):
        block = pl.tile.get_block_idx()
        total = pl.full([1, 128], dtype=pl.FP32, value=0.0)
        for part in pl.range(16):
            offset = block * 16 + part
            tile = touch[offset * 128 : (offset + 1) * 128, :]
            total = pl.add(total, pl.col_sum(tile))
        result[block : block + 1, :] = total
    return result


@pl.jit.host
def evict_entry(touch: pl.Tensor, result: pl.Out[pl.Tensor]):
    for rank in pl.range(pld.world_size()):
        evict_rank(touch[rank], result[rank], device=rank)
    return result


@dataclass
class Case:
    name: str
    entry: object
    args: tuple
    expected: tuple
    meta: dict
    window_sources: dict | None = None


def comm_cases(args):
    for pattern, nbytes in product(COMM_PATTERNS, COMM_BYTES):
        words = nbytes // 4
        tile = math.gcd(words, 512)
        source = torch.arange(args.tp * words, dtype=torch.int32).reshape(args.tp, 1, words) + 1
        out = torch.empty(args.tp, args.tp, words, dtype=torch.int32)
        epoch = torch.full((args.tp, 1), args.epoch, dtype=torch.int32)
        want = torch.zeros_like(out)
        for rank in range(args.tp):
            want[rank, rank] = source[rank, 0]
        if args.tp > 1:
            if pattern == "single":
                want[1, 0] = source[0, 0]
            elif pattern == "ring":
                for rank in range(args.tp):
                    want[(rank + 1) % args.tp, rank] = source[rank, 0]
            else:
                want[0, 1:] = source[1:, 0]
        peers = (args.tp - 1 if pattern == "fan_in" else int(args.tp > 1))
        meta = {
            "pattern": pattern, "bytes_per_message": nbytes, "burst": args.burst,
            "critical_receiver_bytes": peers * nbytes * args.burst, "transport": "device-mte",
        }
        yield Case(f"comm/{pattern}/{nbytes}", comm_entry,
                   (source, out, epoch, args.tp, words, tile, pattern, args.burst), ((out, want),), meta)


def sched_cases(args):
    marker = torch.arange(16, dtype=torch.float32).repeat(args.tp, 16, 1)
    identity = torch.eye(16).expand(args.tp, -1, -1).contiguous()
    bias = torch.ones(args.tp, 1, 16)
    for engine, early, fanout, length in product(SCHED_ENGINES, (False, True), (False, True), SCHED_LENGTHS):
        graph = "fanout" if fanout else "chain"
        out = torch.empty(args.tp, args.graph_launches, max(SCHED_LENGTHS), 16, 16)
        increment = torch.ones(length) if fanout else torch.arange(1, length + 1)
        want = marker.unsqueeze(1) + increment.reshape(1, length, 1, 1)
        want = want.unsqueeze(1).expand(-1, args.graph_launches, -1, -1, -1)
        meta = {"engine": engine, "early_resolve": early, "graph": graph, "length": length,
                "graph_replay": args.graph_replay, "graph_launches": args.graph_launches}
        yield Case(f"sched/{engine}/{graph}/early{int(early)}/{length}", replay_entry if args.graph_replay else sched_entry,
                   (marker, identity, bias, out, length, engine, early, fanout, args.graph_replay, args.graph_launches),
                   ((out[:, :, :length], want),), meta)


def tcvt_cases(args):
    modes = ("tcvt", "insert", "load_ring", "cube")
    shapes = {"panel64": (1, 1), "n320": (5, 1), "k320": (1, 5), "expert_stream": (32, 5)}
    packed = torch.full((args.tp, 160, 64, 32), 0x22, dtype=torch.uint8)
    activation = torch.ones(args.tp, 16, 64).to(torch.float8_e4m3fn)
    a_scale = torch.full((args.tp, 16, 2), 0x7F, dtype=torch.uint8)
    b_scale = torch.full((args.tp, 2, 64), 0x7F, dtype=torch.uint8)
    for (mode, name), (shape, (n, k)), aivs, full, slots in product(
        enumerate(modes), shapes.items(), (1, 2), (False, True), (1, 4),
    ):
        clusters = args.cluster_count if full else 1
        active = clusters * aivs
        out = torch.empty(args.tp, 2 * N_CLUSTERS, 16, 64)
        if mode == 3:
            checked = out[:, :active]
            want = torch.full_like(checked, k * 64)
        else:
            checked = out[:, :active, 0, 0]
            want = torch.full_like(checked, 0x38)
        knobs = torch.tensor([n, k, aivs, slots, mode, clusters if full else 0, args.tcvt_inner], dtype=torch.int32)
        knobs = knobs.repeat(args.tp, 1)
        panels = n * k * args.tcvt_inner
        footprint = panels * 64 * 64
        meta = {
            "variant": name, "shape": shape, "aivs_per_cluster": aivs, "active_aivs": active,
            "clusters": clusters, "slots": slots, "cluster_dispatch": "dual-aiv-cohort", "panels_per_aiv": panels, "inner_repeats": args.tcvt_inner,
            "packed_input_bytes_per_aiv": footprint // 2, "fp8_output_bytes_per_aiv": footprint,
        }
        yield Case(f"tcvt/{name}/{shape}/aiv{aivs}/clusters{clusters}/slots{slots}", tcvt_entry,
                   (packed, activation, a_scale, b_scale, out, knobs), ((checked, want),), meta)

    n, k_stages, clusters = 32, 5, args.cluster_count
    width, depth = 256, k_stages * 256
    packed = torch.full((args.tp, n, depth, width // 2), 0x22, dtype=torch.uint8)
    activation = torch.ones(args.tp, 16, depth).to(torch.float8_e4m3fn)
    a_scale = torch.full((args.tp, 16, depth // 32), 0x7F, dtype=torch.uint8)
    b_scale = torch.full((args.tp, depth // 32, width), 0x7F, dtype=torch.uint8)
    out = torch.empty(args.tp, clusters, 16, width)
    knobs = torch.tensor([n, k_stages, 2, 4, 4, clusters, args.tcvt_inner], dtype=torch.int32).repeat(args.tp, 1)
    footprint = n * depth * width // 2 * args.tcvt_inner
    meta = {
        "variant": "packed_cube", "shape": "expert_stream", "aivs_per_cluster": 2, "active_aivs": 2 * clusters,
        "clusters": clusters, "slots": 4, "cluster_dispatch": "dual-aiv-cohort", "panels_per_aiv": n * k_stages * args.tcvt_inner,
        "inner_repeats": args.tcvt_inner, "packed_input_bytes_per_aiv": footprint // 2, "fp8_output_bytes_per_aiv": footprint,
    }
    yield Case("tcvt/packed_cube/expert_stream/aiv2/clusters" + str(clusters) + "/slots4", tcvt_entry,
               (packed, activation, a_scale, b_scale, out, knobs), ((out, torch.full_like(out, depth)),), meta)


def host_cases(args):
    rng = torch.Generator().manual_seed(SEED)
    table_fp8 = (torch.randn(args.tp, TABLE_ROWS, HOST_WIDTH, generator=rng) * 4).to(torch.float8_e4m3fn)
    table = table_fp8.view(torch.int8)
    fp8_bits = torch.arange(-128, 128, dtype=torch.int8)
    lut = fp8_bits.view(torch.float8_e4m3fn).float().repeat(args.tp, 1, 1)
    ranks = torch.arange(args.tp).reshape(-1, 1)
    for locality, reuse in product(("local", "peer", "owner_mix"), ("random", "duplicate", "hot_set")):
        shape = (args.tp, HOST_ROWS)
        indices = torch.randint(TABLE_ROWS, shape, generator=rng, dtype=torch.int32)
        if reuse == "hot_set":
            indices %= 16
        elif reuse == "duplicate":
            indices = indices[:, :1].repeat(1, HOST_ROWS)
        if locality == "local":
            owners = ranks.expand(shape).clone()
        elif locality == "peer":
            owners = ((ranks + 1) % args.tp).expand(shape).clone()
        else:
            owners = torch.randint(args.tp, shape, generator=rng)
        scales = (torch.rand(args.tp, HOST_ROWS, 4, generator=rng) + 0.25).bfloat16()
        wanted_raw = table[owners, indices]
        fp8_float = wanted_raw.contiguous().view(torch.float8_e4m3fn).float()
        wanted_value = (fp8_float * scales.float().repeat_interleave(64, -1)).bfloat16()
        # A local read uses MTE and needs no peer URMA workspace.
        remote_urma = args.transport == "host-urma" and args.tp > 1 and locality != "local"
        for decode in (False, True):
            raw = torch.empty_like(wanted_raw)
            output = torch.empty_like(wanted_value)
            expected = ((raw, wanted_raw),)
            if decode:
                expected += ((output, wanted_value),)
            meta = {
                "locality": locality, "row_reuse": reuse, "decode": decode, "rows": HOST_ROWS,
                "host_payload_bytes": HOST_ROWS * HOST_WIDTH, "device_scale_bytes": HOST_ROWS * 8,
                "remote_rows_per_rank": (owners != ranks).sum(-1).tolist(),
                "transport": "host-urma" if remote_urma else "mapped-mte",
            }
            mode = "decode" if decode else "payload"
            yield Case(f"host_engram/{locality}/{reuse}/{mode}", host_engram_entry,
                       (indices.unsqueeze(1), owners.int().unsqueeze(1), scales, lut, raw, output,
                        remote_urma, decode), expected, meta, {"table": tuple(table)})


def percentiles(samples):
    values = sorted(samples)
    return {f"p{percentile}_us": values[math.ceil(len(values) * percentile / 100) - 1]
            for percentile in (50, 95, 99)}


def fit(points):
    """Fit latency in microseconds against bytes or graph edges."""
    x, y = zip(*points, strict=True)
    x_mean = sum(x) / len(x)
    y_mean = sum(y) / len(y)
    variance = sum((value - x_mean) ** 2 for value in x)
    if not variance:
        return None
    slope = sum((a - x_mean) * (b - y_mean) for a, b in points) / variance
    return {"intercept_us": y_mean - slope * x_mean, "slope": slope}


def summarize(report):
    comm = defaultdict(list)
    sched = defaultdict(list)
    for row in report["cases"]:
        timing = row.get("steady_state")
        if not timing:
            continue
        time = timing["p50_us"]
        if row["profile"].startswith("comm/"):
            comm[row["pattern"]].append((row["critical_receiver_bytes"], time))
        elif row["profile"].startswith("sched/"):
            key = (row["engine"], row["early_resolve"], row["graph"])
            sched[key].append((row["length"], time / row["graph_launches"]))
        elif row["profile"].startswith("tcvt/"):
            for field in ("packed_input", "fp8_output"):
                per_aiv = row[f"{field}_bytes_per_aiv"] / (1000 * time)
                row[f"{field}_gbps_per_active_aiv"] = per_aiv
                row[f"{field}_gbps_per_chip"] = per_aiv * row["active_aivs"]
    host = {}
    for row in report["cases"]:
        if row["profile"].startswith("host_engram/") and row.get("steady_state"):
            key = (row["locality"], row["row_reuse"])
            host.setdefault(key, {})[row["decode"]] = row["steady_state"]["p50_us"]
    report["host_decode_deltas"] = [
        {"locality": locality, "row_reuse": reuse, "payload_p50_us": timings[False],
         "payload_and_decode_p50_us": timings[True], "decode_delta_us": timings[True] - timings[False]}
        for (locality, reuse), timings in host.items() if False in timings and True in timings
    ]
    comm_fit = []
    for mode, points in comm.items():
        results = fit(points)
        if results is not None:
            slope = results["slope"]
            pairs = zip(sorted(points), sorted(points)[1:], strict=False)
            deltas = [{"delta_bytes": b - a, "delta_us": y - x} for (a, x), (b, y) in pairs]
            comm_fit.append({"pattern": mode, "alpha_us": results["intercept_us"],
                             "bw_gbps": 1 / (slope * 1000) if slope > 0 else None, "deltas": deltas})
    sched_fit = []
    for (engine, early, graph), points in sched.items():
        base = next((latency for length, latency in points if length == 1), None)
        excess = [(length - 1, latency - base) for length, latency in points] if base is not None else []
        if len(excess) > 1:
            slope = sum(x * y for x, y in excess) / sum(x * x for x, _ in excess)
            sched_fit.append({"engine": engine, "early_resolve": early, "graph": graph, "chain1_us": base,
                              "us_per_extra_edge": slope, "tail_us_over_chain1": max(y for _, y in excess)})
    report["comm_fit"] = comm_fit
    report["sched_fit"] = sched_fit
    measured_prefixes = {row["profile"].split("/")[0] for row in report["cases"] if row.get("steady_state")}
    sources = {"D1": "comm", "D2": "sched", "D3": "tcvt", "D4": "host_engram", "D7": "comm"}
    report["decisions"] = {
        decision: "Tier-0 candidate data available; requires model trace"
        if suite in measured_prefixes else "Tier-0 device measurement pending"
        for decision, suite in sources.items()
    }
    report["decisions"].update(D5="Tier-1 pending", D6="Tier-1 pending")


def build_case(entry, args, cfg, runtime):
    with passes.PassContext([], runtime=RUNTIMES[runtime]):
        return entry.compile(*args, config=cfg)


def offline_link(artifact):
    output = Path(artifact.output_dir)
    units = sorted(output.rglob("kernel_config.py"))
    if not units:
        raise RuntimeError("no offline kernel configurations were emitted")
    for unit in units:
        _compile_and_assemble(unit.parent, "a5")
    return len(units)


def measure(artifact, case, args, evict):
    """Collect rank-max device spans and separate prepare and first-touch timings."""
    live = tuple(value.share_memory_() for value in case.args if isinstance(value, torch.Tensor))
    prepare_options = {
        "persistent": args.dispatch == "persistent" or case.window_sources is not None,
        "window_sources": case.window_sources,
    }
    if prepare_options["persistent"]:
        prepare_options["reset_persistent_windows"] = False
    if evict is not None:
        prepare_options["extra_compiled"] = (evict,)
    warmup = args.warmup
    prior_level = current_level()
    configure_log("timing")
    try:
        with tempfile.TemporaryDirectory(prefix="tier0-trace-") as tmp:
            log = Path(tmp) / "strace.log"
            try:
                with _capture_fd_stderr(log):
                    begin = perf_counter_ns()
                    with artifact.prepare(**prepare_options) as worker:
                        setup_us = (perf_counter_ns() - begin) / 1000
                        if evict is not None:
                            scratch = torch.ones((args.tp, 131072, 128), dtype=torch.float32)
                            evict_input = worker.alloc_stacked_tensor(scratch)
                            evict_out = torch.empty(args.tp, 64, 128).share_memory_()
                        launch = worker.register(artifact)
                        epoch_tensor = live[2] if case.name.startswith("comm/") else None
                        for run in range(1 + warmup + args.repeats):
                            if evict is not None:
                                worker.run(evict, evict_input, evict_out)
                            if epoch_tensor is not None:
                                epoch_tensor.fill_(args.epoch + run)
                            start = perf_counter_ns()
                            launch(*live)
                            if run == 0:
                                first_touch_wall_us = (perf_counter_ns() - start) / 1000
                            for actual, expected in case.expected:
                                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            except Exception:
                _replay_captured_stderr(log)
                raise
            launches = 1 + warmup + args.repeats
            multiplier = 2 if evict is not None else 1
            stats = _parse_stats_from_strace(log.read_text(), rounds=multiplier * launches, warmup=0,
                                             distributed=True)
    finally:
        configure_log(prior_level)
    if stats.fallback_flattened or len(stats.device_wall_us) != multiplier * launches:
        raise RuntimeError("missing or ambiguous rank-aligned device timing spans")
    device = stats.device_wall_us[multiplier - 1 :: multiplier]
    if not all(t > 0 for t in device):
        raise RuntimeError("device timing spans are unavailable")
    return {
        "registration_us": setup_us, "first_touch_wall_us": first_touch_wall_us,
        "first_touch_device_us": device[0], "steady_state": percentiles(device[1 + warmup :]),
        "slowest_rank_device_us": device[1 + warmup :], "checked_launches": launches,
    }


def cpu_sanity(case):
    if case.name.startswith("comm/"):
        source, _, _, tp, words, _, pattern, _ = case.args
        sender, receiver = torch.meshgrid(torch.arange(tp), torch.arange(tp), indexing="ij")
        membership = sender == receiver
        if tp > 1:
            if pattern == "ring":
                membership |= (sender + 1) % tp == receiver
            elif pattern == "single":
                membership |= (sender == 0) & (receiver == 1)
            else:
                membership |= receiver == 0
        routed = membership.T.unsqueeze(-1) * source.reshape(1, tp, words)
        torch.testing.assert_close(routed, case.expected[0][1])
    elif case.name.startswith("sched/"):
        marker, identity, bias, _, _, engine, _, fanout, _, launches = case.args
        value = marker
        result = []
        for _ in range(case.meta["length"]):
            before = marker if fanout else value
            value = before @ identity + bias if engine == "aic" else before + 1
            result.append(value)
        markers = torch.stack(result, 1).unsqueeze(1).expand(-1, launches, -1, -1, -1)
        torch.testing.assert_close(markers, case.expected[0][1])
    elif case.name.startswith("tcvt/"):
        packed, activation, _, _, _, _ = case.args
        codes = torch.stack((packed[0, 0] & 0xF, packed[0, 0] >> 4), dim=-1).flatten(-2)
        lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
        weights = lut[(codes & 7).long()] * torch.where(codes < 8, 1, -1)
        converted = weights.to(torch.float8_e4m3fn)
        expected = case.expected[0][1]
        if case.meta["variant"] == "packed_cube":
            result = activation[0].float() @ converted.float()
        elif case.meta["variant"] == "cube":
            k_panels = int(case.args[5][0, 1])
            result = (activation[0].float() @ converted.float()) * k_panels
        else:
            result = converted.view(torch.uint8)[0, 0].float()
        torch.testing.assert_close(result.expand_as(expected), expected)
    else:
        indices, owners, scales, _, _, _, _, decode = case.args
        table = case.window_sources["table"]
        selected = torch.stack([
            torch.stack([table[owner][index] for owner, index in zip(owned[0], ids[0], strict=True)])
            for owned, ids in zip(owners, indices, strict=True)
        ])
        torch.testing.assert_close(selected, case.expected[0][1])
        if decode:
            value = selected.view(torch.float8_e4m3fn).float().reshape(-1, HOST_ROWS, 4, 64)
            scaled = (value * scales.unsqueeze(-1).float()).flatten(2).bfloat16()
            torch.testing.assert_close(scaled, case.expected[1][1])


CASE_BUILDERS = {"comm": comm_cases, "sched": sched_cases, "tcvt": tcvt_cases, "host_engram": host_cases}


def command_info(*command):
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=10, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() or result.stderr.strip()


def write_report(report, args):
    if args.output_json is not None:
        args.output_json.write_text(json.dumps(report, indent=2) + "\n")
    if args.output_md is not None:
        rows = [
            "# A5 Tier-0 calibration", "",
            f"Status **{report['status']}**. Runtime **{args.runtime}**. TP{args.tp}.",
            f"Transport selection **{args.transport}**. Failures **{report['failure_count']}**.",
            f"SKU **{args.sku}**. Topology **{args.topology}**. Temperature **{args.temperature}**.",
            f"Epoch **{args.epoch}**. Repeats **{args.repeats}**. Warmup **{args.warmup}**.",
            f"Rank/device/die mapping `{json.dumps(report['rank_mapping'])}`.",
            f"Runtime and compiler pins `{json.dumps(report['compiler_pins'])}`.",
            "", "| Profile | Status | Rank-max p50 / p95 / p99 (us) |", "|---|---|---:|",
        ]
        for case in report["cases"]:
            timing = case.get("steady_state", {})
            latency = " / ".join(f"{timing[f'p{p}_us']:.3f}" for p in (50, 95, 99)) if timing else ""
            rows.append(f"| {case['profile']} | {case['status']} | {latency} |")
        rows.extend(("", "## Decision status", ""))
        rows.extend(f"- {decision} - {status}" for decision, status in report["decisions"].items())
        if report.get("reason"):
            rows.extend(("", report["reason"]))
        args.output_md.write_text("\n".join(rows) + "\n")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=(*SUITES, "all"), default="all")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compile-only", action="store_true", help="Generate and link offline A5 artifacts")
    mode.add_argument("--cpu-golden", action="store_true")
    parser.add_argument("--runtime", choices=RUNTIMES, default="percounter")
    parser.add_argument("--transport", choices=("mapped-mte", "host-urma"), default="mapped-mte")
    parser.add_argument("--tp", type=int, choices=(1, 2, 4, 8), default=8)
    parser.add_argument("--devices", type=int, nargs="+")
    parser.add_argument("--sku", default="unknown")
    parser.add_argument("--topology", default="unknown")
    parser.add_argument("--die-map", type=int, nargs="+")
    parser.add_argument("--cluster-count", choices=(32, 36), type=int, default=36)
    parser.add_argument("--epoch", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--burst", type=int, default=1)
    parser.add_argument("--tcvt-inner", type=int, default=32)
    parser.add_argument("--temperature", choices=("hot", "cold"), default="hot")
    parser.add_argument("--dispatch", choices=("standard", "persistent"), default="persistent")
    parser.add_argument("--graph-replay", action="store_true", help="Record and replay the scheduler graph within L2")
    parser.add_argument("--graph-launches", type=int, default=1)
    parser.add_argument("--variant", default="*", help="Shell-style case filter")
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-md", type=Path)
    args = parser.parse_args()
    args.devices = args.devices if args.devices is not None else list(range(args.tp))
    if len(args.devices) != args.tp or len(set(args.devices)) != args.tp:
        parser.error("device IDs must be distinct and match TP")
    if args.die_map is not None and len(args.die_map) != args.tp:
        parser.error("die mapping must have one entry per rank")
    if args.repeats < 1 or args.warmup < 0 or args.burst < 1 or args.tcvt_inner < 1:
        parser.error("require positive repeats, TCVT inner repeats and burst, and nonnegative warmup")
    if args.graph_launches < (2 if args.graph_replay else 1):
        parser.error("graph replay needs at least two graph launches")
    if args.epoch < 1 or args.epoch + args.repeats + args.warmup >= 2 ** 31:
        parser.error("epoch and all repeated launches must fit signed INT32")
    return args


def main():
    args = parse_args()
    report = {
        "sku": args.sku, "topology": args.topology, "runtime": args.runtime, "transport": args.transport,
        "rank_mapping": [{"rank": rank, "device": device, "die": args.die_map[rank] if args.die_map else None}
                         for rank, device in enumerate(args.devices)],
        "compiler_pins": {
            "pypto": "7f2a227e0", "simpler": "a5349f42c", "isa": "45435c06",
            "ptoas": command_info("ptoas", "--version"), "ccec": command_info("ccec", "--version"),
            "cann_target": "9.3.0 dav-c310",
        },
        "epoch": args.epoch, "repeats": args.repeats, "warmup": args.warmup, "seed": SEED,
        "temperature": args.temperature, "dispatch": args.dispatch, "failure_count": 0,
        "timing_definition": "Per-launch maximum rank device span from Simpler STRACE",
        "status": "passed", "cases": [],
    }
    if args.transport == "host-urma" and args.runtime != "tmr":
        report["status"] = "unsupported"
        report["reason"] = "Host-source URMA requires A5 TMR."
    elif args.graph_replay and args.runtime == "tmr":
        report["status"] = "unsupported"
        report["reason"] = "Graph replay requires a host-build-graph runtime."
    else:
        suites = SUITES if args.suite == "all" else (args.suite,)
        cfg = normalize_config({
            "backend_type": "a5", "execution_mode": False,
            "distributed_config": DistributedConfig(args.devices),
        })
        linked = {}
        evict = None
        if args.temperature == "cold" and not args.cpu_golden:
            scrub = torch.empty(args.tp, 131072, 128)
            marker = torch.empty(args.tp, 64, 128)
            evict = build_case(evict_entry, (scrub, marker), cfg, args.runtime)
            if args.compile_only:
                report["scrub_artifact"] = {"path": str(evict.output_dir), "linked_units": offline_link(evict)}
        for suite in suites:
            for case in CASE_BUILDERS[suite](args):
                if not fnmatchcase(case.name, args.variant):
                    continue
                row = {"profile": case.name, **case.meta}
                try:
                    if args.cpu_golden:
                        cpu_sanity(case)
                        row["status"] = "cpu_golden_passed"
                    else:
                        artifact = build_case(case.entry, case.args, cfg, args.runtime)
                        path = str(artifact.output_dir)
                        row["artifact"] = path
                        row["runtime_abi"] = artifact._distributed_config.runtime
                        if args.compile_only:
                            if path not in linked:
                                linked[path] = offline_link(artifact)
                            row.update(status="offline_link_passed", linked_units=linked[path])
                        else:
                            row.update(measure(artifact, case, args, evict), status="measured")
                except Exception as error:
                    detail = str(error) or type(error).__name__
                    row.update(status="failed", error=detail)
                    report["failure_count"] += 1
                    report["status"] = "failed"
                    print(f"{case.name}: {detail}", flush=True)
                report["cases"].append(row)
        if not report["cases"]:
            report.update(status="failed", reason="No profiles matched the selection.", failure_count=1)
    summarize(report)
    write_report(report, args)
    print(f"Tier-0 {report['status']} ({len(report['cases'])} profiles, {report['failure_count']} failures)")
    if report.get("reason"):
        print(report["reason"])
    return 0 if report["status"] == "passed" else 2 if report["status"] == "unsupported" else 1


replay_entry = sched_replay_entry


@pl.jit(auto_scope=False)
def sched_standard_rank(
    marker: pl.Tensor, identity: pl.Tensor, bias: pl.Tensor, out: pl.Out[pl.Tensor],
    signal: pld.DistributedTensor, length: pl.constexpr,
    engine: pl.constexpr, early: pl.constexpr, fanout: pl.constexpr, graph_launches: pl.constexpr,
):
    for repeat in pl.range(graph_launches):
        dst = out[repeat]
        sched_dag(marker, identity, bias, dst, signal, length, engine, early, fanout)
    return out


@pl.jit.host
def sched_entry(
    marker: pl.Tensor, identity: pl.Tensor, bias: pl.Tensor, out: pl.Out[pl.Tensor],
    length: pl.constexpr, engine: pl.constexpr, early: pl.constexpr, fanout: pl.constexpr,
    replay: pl.constexpr, graph_launches: pl.constexpr,
):
    slots = pld.alloc_window_buffer([7, SIGNAL_WORDS], dtype=pl.INT32)
    for rank in pl.range(pld.world_size()):
        signal = pld.window(slots, [7, SIGNAL_WORDS], dtype=pl.INT32)
        sched_standard_rank(marker[rank], identity[rank], bias[rank], out[rank], signal, length,
                            engine, early, fanout, graph_launches, device=rank)
    return out


if __name__ == "__main__":
    raise SystemExit(main())
