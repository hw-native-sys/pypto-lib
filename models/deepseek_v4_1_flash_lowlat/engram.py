# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# ci: no-sim
"""Asynchronous D-sharded Engram projection and residual application."""

import math

import pypto.language as pl
import pypto.language.distributed as pld
import torch
from golden import ScalarSpec, TensorSpec

from models.deepseek_v4_1_flash_lowlat.collectives import (
    LANES, AUX_MESH_POLL, allgather_publish, rank_sum, release_lane, wait_peers_after, wait_reuse_after,
)
from models.deepseek_v4_1_flash_lowlat.config import D, ENGRAM_CLAMP, ENGRAM_K, HC_MULT, RMS_EPS
from models.deepseek_v4_1_flash_lowlat.decode_shapes import M_TILE, SIGNAL_WORDS
from models.deepseek_v4_1_flash_lowlat.projection import project, quantize
from models.deepseek_v4_1_flash_lowlat.utils import FP8, activation_values, quantize_activation, weight_fixture, weight_values
from models.deepseek_v4_1_flash_lowlat.validation import validate

DOT_SCALE = 1.0 / math.sqrt(D)
D_INV = 1.0 / D
VALUE_TILE = 128
STATS_WIDTH = 16
ENGRAM_TABLE_ROWS = 128
ENGRAM_ROW_WIDTH = 256


@pl.jit.inline(auto_scope=False)
def engram_lookup_async(
    ids: pl.Tensor, device_table: pl.Tensor, host_table: pld.DistributedTensor, scales: pl.Tensor,
    output: pl.Tensor, rank: pl.Scalar[pl.INT32], slot: pl.constexpr, tp: pl.constexpr,
    rows: pl.constexpr, table_memory: pl.constexpr,
):
    table_rows = tp * ENGRAM_TABLE_ROWS
    features = ENGRAM_K // ENGRAM_ROW_WIDTH
    workers = pl.min(rows * features, 2 * pl.system.available_cluster_count())
    with pl.spmd(workers, name_hint="engram_cycle_lookup", allow_early_resolve=True) as ready:
        for item in pl.range(pl.tile.get_block_idx(), rows * features, workers):
            token = item // features
            feature = item % features
            key = pl.read(ids, [token, feature])
            result = pl.cast(pl.tile.full([1, ENGRAM_ROW_WIDTH], pl.FP32, 0.0), pl.BF16)
            if key >= 0 and key < table_rows:
                index = slot * table_rows + key
                if table_memory == "host":
                    owner = key // ENGRAM_TABLE_ROWS
                    host_row = slot * ENGRAM_TABLE_ROWS + key % ENGRAM_TABLE_ROWS
                    if owner == rank:
                        payload = pl.load(host_table, [host_row, 0], [1, ENGRAM_ROW_WIDTH])
                    else:
                        payload = pld.tile.remote_load(host_table, owner, [host_row, 0], [1, ENGRAM_ROW_WIDTH])
                else:
                    payload = pl.load(device_table, [index, 0], [1, ENGRAM_ROW_WIDTH])
                raw_scale = pl.load(scales, [index, 0], [1, 32])
                signed_codes = pl.cast(pl.reinterpret_view(raw_scale, pl.INT8), pl.INT32)
                codes = pl.ands(signed_codes, 255)
                bits = pl.shls(codes, 23)
                zero_code = pl.tile.cmps(codes, 0, cmp_type=0)
                bits = pl.tile.select(zero_code, 0x00400000, bits)
                nan_code = pl.tile.cmps(codes, 255, cmp_type=0)
                bits = pl.tile.select(nan_code, 0x7FC00000, bits)
                factors = pl.reinterpret_view(bits, pl.FP32)
                columns = pl.tile.arange(0, [1, ENGRAM_ROW_WIDTH], dtype=pl.INT32)
                groups = pl.shrs(columns, 5)
                temporary = pl.create_tile([1, ENGRAM_ROW_WIDTH], dtype=pl.FP32)
                expanded = pl.tile.gather(factors, groups, temporary)
                data = pl.cast(pl.reinterpret_view(pl.reinterpret_view(payload, pl.INT8), pl.FP8E4M3FN), pl.BF16)
                result = pl.cast(pl.mul(pl.cast(data, pl.FP32), expanded), pl.BF16, mode="rint")
            pl.store(result, [token, feature * ENGRAM_ROW_WIDTH], output)
    return output, ready


@pl.jit.inline(auto_scope=False)
def engram_project_async(
    lookup: pl.Tensor, wkv: pl.Tensor, codes: pl.Tensor, ones: pl.Tensor, counts: pl.Tensor,
    values: pld.DistributedTensor, value_signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], epoch_state: pl.Tensor,
    tp: pl.constexpr, rows: pl.constexpr, width: pl.constexpr, n: pl.constexpr,
    epoch_offset: pl.Scalar[pl.INDEX] = 0,
):
    """Project BF16 K/V, compute local key squares, and publish V independently."""
    start = pl.system.task_invalid()
    data, scales, quantized = quantize(lookup, ones, counts, ENGRAM_K, start)
    projected = pl.create_tensor([M_TILE, n], dtype=pl.BF16)
    projected, ready = project(data, scales, wkv, codes, projected, ENGRAM_K, n, 1, 0, 64, quantized)
    sent = ready
    if tp > 1:
        value = pl.create_tensor([rows, width], dtype=pl.BF16)
        with pl.spmd(rows, name_hint="engram_pack_value", deps=[ready], allow_early_resolve=True) as packed:
            row = pl.tile.get_block_idx()
            for col in pl.range(0, width, VALUE_TILE):
                source = pl.load(projected, [row, HC_MULT * width + col], [1, VALUE_TILE])
                pl.store(source, [row, col], value)
        reusable = wait_reuse_after(value_signal, rank, epoch_state, tp, tp, 2 * tp, epoch_offset, packed)
        sent = allgather_publish(value, values, value_signal, rank, epoch_state, tp, rows, width, VALUE_TILE,
                                 packed, 0, 0, tp, 2 * tp, reusable, epoch_offset)
    sq = pl.create_tensor([rows * HC_MULT, STATS_WIDTH], dtype=pl.FP32)
    with pl.spmd(rows * HC_MULT, name_hint="engram_key_squares", deps=[ready], allow_early_resolve=True) as squared:
        item = pl.tile.get_block_idx()
        token = item // HC_MULT
        channel = item % HC_MULT
        key = pl.cast(projected[token : token + 1, channel * width : (channel + 1) * width], pl.FP32)
        columns = pl.reshape(pl.mul(key, key), [width // 8, 8])
        sums = pl.col_sum(columns)
        sumsq = pl.cast(0.0, pl.FP32)
        for i in pl.unroll(8):
            sumsq = sumsq + pl.read(sums, [0, i])
        pl.write(sq, [item, 0], sumsq)
    return projected, sq, squared, sent


@pl.jit.inline(auto_scope=False)
def engram_gate_apply(
    projected: pl.Tensor, sq: pl.Tensor, x: pl.Tensor, weight: pl.Tensor, out: pl.Tensor,
    values: pld.DistributedTensor, value_signal: pld.DistributedTensor,
    stats: pld.DistributedTensor, stats_signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], epoch_state: pl.Tensor,
    tp: pl.constexpr, rows: pl.constexpr, width: pl.constexpr, stat_rows: pl.constexpr, wire_width: pl.constexpr,
    projected_ready: pl.Scalar[pl.TASK_ID], value_sent: pl.Scalar[pl.TASK_ID],
    epoch_offset: pl.Scalar[pl.INDEX] = 0,
):
    """Merge 192 logical bytes of statistics and apply the gate in feature tiles."""
    flat = pl.reshape(x, [M_TILE * HC_MULT, D])
    target = pl.reshape(out, [M_TILE * HC_MULT, D])
    local = pl.create_tensor([stat_rows, STATS_WIDTH], dtype=pl.FP32)
    xsq = pl.create_tensor([stat_rows, STATS_WIDTH], dtype=pl.FP32)
    with pl.spmd(stat_rows, name_hint="engram_dot", deps=[projected_ready], allow_early_resolve=True) as dot_ready:
        item = pl.tile.get_block_idx()
        token = item // HC_MULT
        lane = item % HC_MULT
        start = rank * width
        key = pl.cast(projected[token : token + 1, lane * width : (lane + 1) * width], pl.FP32)
        source = flat[item : item + 1, start : start + width]
        gain = weight[lane : lane + 1, start : start + width]
        dot_values = pl.mul(pl.mul(source, gain), key)
        dot_cols = pl.reshape(dot_values, [width // 8, 8])
        dot_partial = pl.col_sum(dot_cols)
        dot = pl.cast(0.0, pl.FP32)
        for i in pl.unroll(8):
            dot = dot + pl.read(dot_partial, [0, i])
        pair = pl.full([1, STATS_WIDTH], dtype=pl.FP32, value=0.0)
        pl.write(pair, [0, 0], pl.read(sq, [item, 0]))
        pl.write(pair, [0, 1], dot)
        local[item : item + 1, :] = pair
        acc = pl.full([1, VALUE_TILE], dtype=pl.FP32, value=0.0)
        for col in pl.range(0, D, VALUE_TILE):
            view = flat[item : item + 1, col : col + VALUE_TILE]
            acc = pl.add(acc, pl.mul(view, view))
        squares = pl.col_sum(pl.reshape(acc, [VALUE_TILE // 8, 8]))
        sq_x = pl.cast(0.0, pl.FP32)
        for i in pl.unroll(8):
            sq_x = sq_x + pl.read(squares, [0, i])
        pl.write(xsq, [item, 0], sq_x)
    stats_reusable = wait_reuse_after(value_signal, rank, epoch_state, tp, tp, 2 * tp, epoch_offset, dot_ready)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="engram_stats_publish", deps=[dot_ready, stats_reusable],
               no_dep_args=[stats, stats_signal]) as sent:
        epoch = pl.cast(pl.read(epoch_state, [0]) + epoch_offset, pl.INT32)
        slot = (epoch - 1) % LANES * tp + rank
        wire = pl.tile.full([1, wire_width], dtype=pl.FP32, value=0.0)
        for item in pl.range(stat_rows):
            pl.write(wire, [0, 2 * item], pl.read(local, [item, 0]))
            pl.write(wire, [0, 2 * item + 1], pl.read(local, [item, 1]))
        for peer in pl.range(tp):
            if not AUX_MESH_POLL or peer != rank:
                pld.tile.remote_store(wire, target=stats, peer=peer, offsets=[slot, 0])
                pld.system.notify(target=stats_signal, peer=peer, offsets=[slot, 0], value=epoch, op=pld.NotifyOp.Set)
    stats_ready = sent
    if AUX_MESH_POLL:
        stats_ready = dot_ready
    peers_low = pl.system.task_invalid()
    peers_high = pl.system.task_invalid()
    if not AUX_MESH_POLL:
        peers_low, peers_high = wait_peers_after(stats_signal, rank, epoch_state, tp, 0, tp, 0, epoch_offset, sent)
    gates = pl.create_tensor([stat_rows, STATS_WIDTH], dtype=pl.FP32)
    with pl.spmd(stat_rows, name_hint="engram_gate", deps=[stats_ready, peers_low, peers_high],
                 allow_early_resolve=True) as gate_ready:
        item = pl.tile.get_block_idx()
        epoch = pl.cast(pl.read(epoch_state, [0]) + epoch_offset, pl.INT32)
        lane_base = (epoch - 1) % LANES * tp
        x_square = pl.read(xsq, [item, 0])
        square_sum = pl.cast(0.0, pl.FP32)
        dot_value = pl.cast(0.0, pl.FP32)
        own_square = pl.read(local, [item, 0])
        own_dot = pl.read(local, [item, 1])
        for source in pl.range(tp):
            key_square = own_square
            dot = own_dot
            if not AUX_MESH_POLL or source != rank:
                if AUX_MESH_POLL and tp > 1:
                    pld.system.wait(stats_signal, [lane_base + source, 0], epoch, cmp=pld.WaitCmp.Ge)
                key_square = pl.read(stats, [lane_base + source, 2 * item])
                dot = pl.read(stats, [lane_base + source, 2 * item + 1])
            if source == 0:
                square_sum = key_square
                dot_value = dot
            else:
                square_sum = square_sum + key_square
                dot_value = dot_value + dot
        unit = pl.full([1, STATS_WIDTH], dtype=pl.FP32, value=0.0)
        k2 = pl.add(unit, square_sum * D_INV + RMS_EPS)
        x2 = pl.add(unit, x_square * D_INV + RMS_EPS)
        signal = pl.mul(pl.rsqrt(k2), pl.rsqrt(x2))
        signal = pl.mul(signal, dot_value * DOT_SCALE)
        magnitude = pl.sqrt(pl.maximum(pl.abs(signal), ENGRAM_CLAMP))
        signed = magnitude
        if dot_value < 0.0:
            signed = pl.neg(magnitude)
        gates[item : item + 1, :] = pl.recip(pl.add(pl.exp(pl.neg(signed)), 1.0))
    values_low = pl.system.task_invalid()
    values_high = pl.system.task_invalid()
    tiles = D // VALUE_TILE
    workers = pl.min(stat_rows * tiles, 2 * pl.system.available_cluster_count())
    applied_after = pl.system.task_invalid()
    if AUX_MESH_POLL and tp > 1:
        workers = pl.min(workers, 32)
        applied_after = value_sent
    else:
        values_low, values_high = wait_peers_after(value_signal, rank, epoch_state, tp, 0, 2 * tp, 0,
                                                   epoch_offset, value_sent)
    with pl.spmd(workers, name_hint="engram_apply",
                 deps=[gate_ready, projected_ready, applied_after, values_low, values_high],
                 allow_early_resolve=True) as consumed:
        epoch = pl.cast(pl.read(epoch_state, [0]) + epoch_offset, pl.INT32)
        lane_num = (epoch - 1) % LANES
        waited = pl.cast(0, pl.INT32)
        for item in pl.range(pl.tile.get_block_idx(), stat_rows * tiles, workers):
            row = item // tiles
            col = item % tiles * VALUE_TILE
            owner = col // width
            band_col = col % width
            token_row = row // HC_MULT
            old = pl.load(flat, [row, col], [1, VALUE_TILE])
            gate = pl.read(gates, [row, 0])
            if owner == rank:
                value_col = HC_MULT * width + band_col
                v = pl.cast(pl.load(projected, [token_row, value_col], [1, VALUE_TILE]), pl.FP32)
            else:
                if AUX_MESH_POLL and tp > 1:
                    bit = pl.cast(1, pl.INT32) << pl.cast(owner, pl.INT32)
                    if (waited & bit) == 0:
                        pld.system.wait(value_signal, [lane_num * 2 * tp + owner, 0], epoch, cmp=pld.WaitCmp.Ge)
                        waited = waited | bit
                start_row = (lane_num * tp + owner) * rows + token_row
                v = pl.cast(pl.load(values, [start_row, band_col], [1, VALUE_TILE]), pl.FP32)
            update = pl.add(old, pl.mul(v, gate))
            rounded = pl.cast(update, pl.BF16, mode="rint")
            pl.store(pl.cast(rounded, pl.FP32), [row, col], target)
    release_lane(value_signal, rank, epoch_state, tp, tp, 2 * tp, consumed, epoch_offset)
    return out


def golden_from_shards(x, weight, keys, values):
    width = keys[0].shape[-1]
    k_stats = [k.float().square().sum(-1) for k in keys]
    dot_stats = []
    for i, key in enumerate(keys):
        part = slice(i * width, (i + 1) * width)
        dot_stats.append((x[..., part].float() * weight[:, part].float() * key.float()).sum(-1))
    x_scale = torch.rsqrt(x.float().square().mean(-1) + RMS_EPS)
    k_scale = torch.rsqrt(rank_sum(k_stats) / x.shape[-1] + RMS_EPS)
    score = rank_sum(dot_stats) * x_scale * k_scale / math.sqrt(x.shape[-1])
    gate = torch.copysign(score.abs().clamp_min(ENGRAM_CLAMP).sqrt(), score).sigmoid()
    return (x.float() + gate.unsqueeze(-1) * torch.cat(values, -1).float().unsqueeze(1)).bfloat16().float()


@pl.jit(auto_scope=False)
def _engram_rank(
    lookup: pl.Tensor, wkv: pl.Tensor, codes: pl.Tensor, ones: pl.Tensor, counts: pl.Tensor,
    x: pl.Tensor, weight: pl.Tensor, out: pl.Out[pl.Tensor], epoch_state: pl.Tensor,
    values: pld.DistributedTensor, value_signal: pld.DistributedTensor,
    stats: pld.DistributedTensor, stats_signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], tp: pl.constexpr, rows: pl.constexpr,
    width: pl.constexpr, n: pl.constexpr, stat_rows: pl.constexpr, wire_width: pl.constexpr,
):
    projected, sq, ready, value_sent = engram_project_async(
        lookup, wkv, codes, ones, counts, values, value_signal, rank, epoch_state, tp, rows, width, n, 0)
    out = engram_gate_apply(projected, sq, x, weight, out, values, value_signal, stats, stats_signal,
                            rank, epoch_state, tp, rows, width, stat_rows, wire_width, ready, value_sent, 0)
    return out


@pl.jit.host
def engram_entry(
    lookup: pl.Tensor, wkv: pl.Tensor, codes: pl.Tensor, ones: pl.Tensor, counts: pl.Tensor,
    x: pl.Tensor, weight: pl.Tensor, out: pl.Out[pl.Tensor], epoch_state: pl.Tensor,
    tp: pl.constexpr, rows: pl.constexpr, width: pl.constexpr, n: pl.constexpr, stat_rows: pl.constexpr, wire_width: pl.constexpr,
):
    """Compile the early value publication and late distributed residual update."""
    value_handle = pld.alloc_window_buffer([LANES * tp * rows, width], dtype=pl.BF16)
    stats_handle = pld.alloc_window_buffer([LANES * tp, wire_width], dtype=pl.FP32)
    value_sig_handle = pld.alloc_window_buffer([LANES * 2 * tp, SIGNAL_WORDS], dtype=pl.INT32)
    stats_sig_handle = pld.alloc_window_buffer([LANES * tp, SIGNAL_WORDS], dtype=pl.INT32)
    for rank in pl.range(pld.world_size()):
        values = pld.window(value_handle, [LANES * tp * rows, width], dtype=pl.BF16)
        stats = pld.window(stats_handle, [LANES * tp, wire_width], dtype=pl.FP32)
        value_sig = pld.window(value_sig_handle, [LANES * 2 * tp, SIGNAL_WORDS], dtype=pl.INT32)
        stats_sig = pld.window(stats_sig_handle, [LANES * tp, SIGNAL_WORDS], dtype=pl.INT32)
        _engram_rank(lookup[rank], wkv[rank], codes[rank], ones[rank], counts[rank], x[rank], weight[rank],
                     out[rank], epoch_state[rank], values, value_sig, stats, stats_sig, rank, tp, rows, width, n, stat_rows, wire_width, device=rank)
    return out


def build(g):
    n = (HC_MULT + 1) * g.local_d
    return [
        TensorSpec("lookup", [g.tp, M_TILE, ENGRAM_K], torch.bfloat16),
        TensorSpec("wkv", [g.tp, ENGRAM_K, n], FP8),
        TensorSpec("codes", [g.tp, ENGRAM_K // 32, n], torch.uint8),
        TensorSpec("ones", [g.tp, 1, M_TILE], torch.float32),
        TensorSpec("counts", [g.tp, 1, 8], torch.int32),
        TensorSpec("x", [g.tp, M_TILE, HC_MULT, D], torch.float32),
        TensorSpec("weight", [g.tp, HC_MULT, D], torch.float32),
        TensorSpec("out", [g.tp, M_TILE, HC_MULT, D], torch.float32),
        TensorSpec("epoch_state", [g.tp, 1], torch.int32, init_value=torch.ones),
        ScalarSpec("tp", torch.int32, g.tp),
        ScalarSpec("rows", torch.int32, g.rows),
        ScalarSpec("width", torch.int32, g.local_d),
        ScalarSpec("n", torch.int32, n),
        ScalarSpec("stat_rows", torch.int32, g.rows * HC_MULT),
        ScalarSpec("wire_width", torch.int32, max(16, g.rows * HC_MULT * 2)),
    ]


def check(g):
    rng = torch.Generator().manual_seed(11)
    x = torch.randn(g.rows, HC_MULT, D, generator=rng)
    lookup, codes = quantize_activation(torch.randn(g.rows, 64, generator=rng).bfloat16())
    wkv = weight_values(weight_fixture(64, (HC_MULT + 1) * D, rng))
    kv = (activation_values(lookup, codes) @ wkv).bfloat16().reshape(g.rows, HC_MULT + 1, D)
    keys = kv[:, :HC_MULT]
    value = kv[:, HC_MULT]
    weights = torch.ones(HC_MULT, D)
    reference = golden_from_shards(x, weights, [keys], [value])
    result = golden_from_shards(x, weights, keys.chunk(g.tp, -1), value.chunk(g.tp, -1))
    torch.testing.assert_close(result, reference, rtol=1e-3, atol=1e-4)


if __name__ == "__main__":
    validate(engram_entry, build, check, distributed=True)
