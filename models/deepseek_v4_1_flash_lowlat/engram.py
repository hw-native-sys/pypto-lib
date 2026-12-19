# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: devices=2
# ci: no-sim
"""V4.1 Engram FP8 lookup, dequantization, projection and residual gating."""

if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "models.deepseek_v4_1_flash_lowlat"

import argparse
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryFile

import pypto.language as pl
import pypto.language.distributed as pld
import torch

from .comm_mesh import clear_counter_signals
from .config import FLASH as M
from .config import T_DYN, T_PAD, TP_SIZE
from .decode_metadata import sync_engram_prefetch_status
from .engram_sidecar import CONTROL_ROWS, LOOKUP_ROWS, STATUS_OFFSET, WINDOW_ROWS, sidecar_include_dirs
from .quant import pack_mx_b_scale, unpack_mx_b_scale

# Dynamic shape variables.
ENGRAM_LOOKUPS_DYN = pl.dynamic("ENGRAM_LOOKUPS_DYN")

# model config
D = M.hidden_size
HC_MULT = M.hc_mult
N_HASH_COLS = (M.engram_max_ngram_size - 1) * M.engram_n_heads  # 24
HEAD_DIM = M.engram_head_dim  # 256
ENGRAM_K = N_HASH_COLS * HEAD_DIM  # 6144 flattened lookup width
KV_OUT = (HC_MULT + 1) * D  # 5 * 5120 = 25600
KV_OUT_LOCAL = KV_OUT // TP_SIZE
ENGRAM_WINDOW_ROWS = 2 * TP_SIZE * T_PAD
CLAMP = 1e-6
NORM_EPS = M.rms_norm_eps
D_INV = 1.0 / D
DOT_SCALE = D**-0.5

# tiling
ENGRAM_QUANT_M_TILE = 16
ENGRAM_QUANT_K_TILE = 256
ENGRAM_QUANT_SCALE_TILE = 128
ENGRAM_QUANT_SCALE_ROW_TILE = 32
GATHER_ROW_TILE = 16
GATHER_N_TILE = KV_OUT // 8
PROJECTION_N_TILE = 128
PROJECTION_K_TILE = 256
SCALE_TILE = 32

# Host-window shape.
_shape_parser = argparse.ArgumentParser(add_help=False)
_shape_parser.add_argument("--engram-table-rows", type=int, default=4096)
_shape_parser.add_argument("--engram-storage", "--engram-lookup", choices=("host", "device"), default="host")
_shape_parser.add_argument("--engram-prefetch", action="store_true")
_shape_options = _shape_parser.parse_known_args()[0]
if _shape_options.engram_table_rows <= 0:
    _shape_parser.error("--engram-table-rows must be positive")
ENGRAM_STORAGE = _shape_options.engram_storage
if _shape_options.engram_prefetch and ENGRAM_STORAGE != "host":
    _shape_parser.error("--engram-prefetch requires --engram-storage host")
ENGRAM_PREFETCH = _shape_options.engram_prefetch
ENGRAM_BUFFER_DTYPE = pl.BF16 if ENGRAM_PREFETCH else pl.UINT8
ENGRAM_PAYLOAD_INIT = "engram_payload" if ENGRAM_STORAGE == "host" and not ENGRAM_PREFETCH else None
ENGRAM_SCALE_INIT = "engram_scale" if ENGRAM_STORAGE == "host" and not ENGRAM_PREFETCH else None
ENGRAM_ROWS = (_shape_options.engram_table_rows + TP_SIZE - 1) // TP_SIZE * TP_SIZE
ENGRAM_SHARD_ROWS = ENGRAM_ROWS // TP_SIZE


ENGRAM_PAYLOAD_ROWS = WINDOW_ROWS if ENGRAM_PREFETCH else 2 * ENGRAM_SHARD_ROWS
ENGRAM_SCALE_ROWS = 1 if ENGRAM_PREFETCH else 2 * ENGRAM_SHARD_ROWS
ENGRAM_SCALE_STORAGE = "device" if ENGRAM_PREFETCH else ENGRAM_STORAGE
_SIDECAR_SOURCE = Path(__file__).parent / "kernels" / "engram_sidecar.cpp"
_SIDECAR_INCLUDES = sidecar_include_dirs() if ENGRAM_PREFETCH else ()


@pl.jit.extern(core_type="aiv", aiv_source=_SIDECAR_SOURCE, include_dirs=_SIDECAR_INCLUDES)
def _engram_sidecar_control(
    ring: pld.DistributedTensor,
    state: pl.InOut[pl.Tensor[[32], pl.UINT64]],
    stage: pl.Scalar[pl.INT64],
):
    ...


@pl.jit.inline(auto_scope=False)
def submit_engram_prefetch(ring: pld.DistributedTensor):
    state = pl.create_tensor([32], dtype=pl.UINT64)
    with pl.spmd(1, name_hint="engram_prefetch_submit"):
        _engram_sidecar_control(ring, state, 2)
    return state


@pl.jit.inline(auto_scope=False)
def consume_engram_prefetch(
    ring: pld.DistributedTensor,
    state: pl.Tensor,
    bank: pl.Scalar[pl.INDEX],
    rows: pl.Tensor,
):
    with pl.spmd(1, name_hint="engram_prefetch_wait") as ready:
        _engram_sidecar_control(ring, state, pl.cast(bank, pl.INT64))
    count = pl.tensor.dim(rows, 0)
    with pl.spmd(pl.min((count + 15) // 16, pl.system.available_aiv_count()),
                 name_hint="engram_prefetch_read", deps=[ready]):
        row = pl.tile.get_block_idx() * 16
        for start in pl.range(row, count, pl.tile.get_block_num() * 16):
            valid = pl.min(16, count - start)
            if pl.read(state, [STATUS_OFFSET + bank]) != 0:
                gathered = pl.load(ring, [CONTROL_ROWS + bank * LOOKUP_ROWS + start, 0],
                                   [16, HEAD_DIM], valid_shape=[valid, HEAD_DIM])
                pl.store(gathered, [start, 0], rows)
            else:
                zeros = pl.tile.full([16, HEAD_DIM], dtype=pl.BF16, value=0.0)
                pl.store(pl.set_validshape(zeros, valid, HEAD_DIM), [start, 0], rows)
    return rows


@pl.jit.inline(auto_scope=False)
def engram_lookup(
    ids: pl.Tensor,
    table: pld.DistributedTensor,
    scales: pld.DistributedTensor,
    output: pl.Tensor,
    layer: pl.Scalar[pl.INDEX],
    shard_rows: pl.constexpr,
    ready: pl.Scalar[pl.TASK_ID],
):
    """Look up one layer's rows in a single AIV SPMD."""
    lookups = pl.tensor.dim(output, 0)
    if lookups > 0:
        workers = pl.min(lookups, pl.system.available_aiv_count())
        with pl.spmd(workers, name_hint="engram_lookup", deps=[ready]):
            worker = pl.tile.get_block_idx()
            rank = pld.rank(pld.get_comm_ctx(table))
            first_id = layer * lookups
            first_payload = layer * shard_rows
            zero = pl.tile.full([1, HEAD_DIM], dtype=pl.BF16, value=0.0)
            for (index,) in pl.while_(init_values=(worker,)):
                pl.cond(index < lookups)
                row = pl.read(ids, [first_id + index, 0])
                if row >= 0:
                    owner = row // shard_rows
                    source = first_payload + row % shard_rows
                    if owner == rank:
                        payload = pl.load(table, [source, 0], [1, HEAD_DIM], cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                        scale_codes = pl.load(scales, [source, 0], [1, SCALE_TILE], valid_shape=[1, HEAD_DIM // 32], cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                    else:
                        payload = pld.tile.remote_load(table, peer=owner, offsets=[source, 0], shape=[1, HEAD_DIM])
                        scale_codes = pld.tile.remote_load(
                            scales, peer=owner, offsets=[source, 0], shape=[1, SCALE_TILE],
                            valid_shape=[1, HEAD_DIM // 32],
                        )
                    # Decode group-32 E8M0 scales and apply them to the FP8 row.
                    padded = pl.fillpad(scale_codes, pad_value=pl.PadValue.zero)
                    all_codes = pl.set_validshape(padded, 1, SCALE_TILE)
                    code_fp16 = pl.cast(all_codes, pl.FP16)
                    codes = pl.cast(code_fp16, pl.INT32, mode="trunc")
                    bits = pl.shls(codes, 23)
                    is_subnormal = pl.tile.cmps(codes, 0, cmp_type=0)
                    bits = pl.tile.select(is_subnormal, 0x00400000, bits)
                    is_nan = pl.tile.cmps(codes, 255, cmp_type=0)
                    bits = pl.tile.select(is_nan, 0x7FC00000, bits)
                    row_scales = pl.reinterpret_view(bits, pl.FP32)
                    columns = pl.tile.arange(0, [1, HEAD_DIM], dtype=pl.INT32)
                    groups = pl.shrs(columns, 5)
                    temporary = pl.create_tile([1, HEAD_DIM], dtype=pl.FP32)
                    expanded = pl.tile.gather(row_scales, groups, temporary)
                    signed = pl.reinterpret_view(payload, pl.INT8)
                    fp8 = pl.reinterpret_view(signed, pl.FP8E4M3FN)
                    bf16 = pl.cast(fp8, pl.BF16)
                    values = pl.cast(bf16, pl.FP32)
                    dequantized = pl.mul(values, expanded)
                    decoded = pl.cast(dequantized, pl.BF16, mode="rint")
                    output = pl.store(decoded, [index, 0], output)
                else:
                    output = pl.store(zero, [index, 0], output)
                next_index = pl.yield_(index + pl.tile.get_block_num())
    return output


@pl.jit.inline(auto_scope=False)
def engram_proj(
    payload: pl.Tensor,
    weight: pl.Tensor,
    scales: pl.Tensor,
    weight_scale: pl.Tensor,
    kv: pl.Tensor,
    tokens: pl.Scalar[pl.INDEX],
    row_tile: pl.constexpr,
    n_tile: pl.constexpr,
    inner_k: pl.constexpr,
    scale_tile: pl.constexpr,
    four_l1_slots: pl.constexpr,
    l1_slots: pl.constexpr,
    a_slots: pl.constexpr,
    a_slot: pl.constexpr,
    sa_slots: pl.constexpr,
    sa_slot: pl.constexpr,
    k_tile: pl.constexpr,
):
    """Project L1 panels in pairs of inner_k Cube slices."""
    scale_groups = ENGRAM_K // 32
    row_tiles = (tokens + row_tile - 1) // row_tile
    col_tiles = KV_OUT_LOCAL // n_tile
    packed_weight_scale = pl.tensor.view(weight_scale, [scale_groups, KV_OUT_LOCAL], layout=pl.MX_B_NN)
    activation_scale = pl.tensor.view(scales, [row_tiles * row_tile, scale_groups], layout=pl.MX_A_ND)
    tiles = row_tiles * col_tiles
    workers = pl.min(tiles, pl.system.available_cluster_count())
    with pl.spmd(workers, name_hint="engram_proj"):
        worker = pl.tile.get_block_idx()
        block_num = pl.tile.get_block_num()
        for row in pl.range(row_tiles):
            m0 = row * row_tile
            for col in pl.range(col_tiles):
                if (row * col_tiles + col) % block_num == worker:
                    n0 = col * n_tile
                    sa_l1 = pl.load(activation_scale, [m0, 0], [row_tile, scale_groups], target_memory=pl.Mem.Mat)
                    sb_l1 = pl.load(packed_weight_scale, [0, n0], [scale_groups, n_tile], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                    acc = pl.create_tile([row_tile, n_tile], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                    # Load the initial activation panels into L1.
                    a_even = pl.load(payload, [m0, 0], [row_tile, k_tile], target_memory=pl.Mem.Mat)
                    a_odd = pl.load(
                        payload, [m0, k_tile], [row_tile, k_tile], target_memory=pl.Mem.Mat,
                    )
                    if four_l1_slots:
                        a_third = pl.load(
                            payload, [m0, 2 * k_tile], [row_tile, k_tile], target_memory=pl.Mem.Mat,
                        )
                        a_fourth = pl.load(
                            payload, [m0, 3 * k_tile], [row_tile, k_tile], target_memory=pl.Mem.Mat,
                        )
                    for k_base in pl.range(0, ENGRAM_K, l1_slots * k_tile):
                        for panel in pl.unroll(l1_slots):
                            if panel == 0:
                                a_l1 = a_even
                            elif panel == 1:
                                a_l1 = a_odd
                            else:
                                if four_l1_slots:
                                    if panel == 2:
                                        a_l1 = a_third
                                    else:
                                        a_l1 = a_fourth
                                else:
                                    a_l1 = a_odd
                            panel_k = k_base + panel * k_tile
                            b_l1 = pl.load(weight, [panel_k, n0], [k_tile, n_tile],
                                           target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                            # The A5 scale address is the payload byte address shifted right by four.
                            # Scale slots 0 and 2 match the two payload slots because each scale
                            # tile uses one thirty-second of the corresponding FP8 payload bytes.
                            for local_pair in pl.range(0, k_tile, 2 * inner_k):
                                local_k = local_pair
                                k = k_base + panel * k_tile + local_k
                                a: pl.Tile[[row_tile, inner_k], pl.FP8E4M3FN,
                                    pl.MemRef("engram_a_l0", slots=a_slots)[0], pl.Mem.Left] = pl.tile.extract(
                                    a_l1, 0, local_k, [row_tile, inner_k], target_memory=pl.Mem.Left,
                                )
                                b: pl.Tile[[inner_k, n_tile], pl.FP8E4M3FN,
                                    pl.MemRef("engram_b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(
                                    b_l1, local_k, 0, [inner_k, n_tile], target_memory=pl.Mem.Right,
                                )
                                sa: pl.Tile[[row_tile, scale_tile], pl.FP8E8M0,
                                    pl.MemRef("engram_sa_l0", slots=sa_slots)[0], pl.Mem.LeftScale] = pl.tile.extract(
                                    sa_l1, 0, k // 32, [row_tile, scale_tile], target_memory=pl.Mem.LeftScale,
                                )
                                sb: pl.Tile[[scale_tile, n_tile], pl.FP8E8M0,
                                    pl.MemRef("engram_sb_l0", slots=3)[0], pl.Mem.RightScale] = pl.tile.extract(
                                    sb_l1, k // 32, 0, [scale_tile, n_tile], target_memory=pl.Mem.RightScale,
                                )
                                if k == 0:
                                    acc = pl.matmul_mx(a, sa, b, sb)
                                else:
                                    acc = pl.matmul_mx_acc(acc, a, sa, b, sb)
                                local_k = local_pair + inner_k
                                k = k_base + panel * k_tile + local_k
                                a: pl.Tile[[row_tile, inner_k], pl.FP8E4M3FN,
                                    pl.MemRef("engram_a_l0", slots=a_slots)[a_slot], pl.Mem.Left] = pl.tile.extract(
                                    a_l1, 0, local_k, [row_tile, inner_k], target_memory=pl.Mem.Left,
                                )
                                b: pl.Tile[[inner_k, n_tile], pl.FP8E4M3FN,
                                    pl.MemRef("engram_b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(
                                    b_l1, local_k, 0, [inner_k, n_tile], target_memory=pl.Mem.Right,
                                )
                                sa: pl.Tile[[row_tile, scale_tile], pl.FP8E8M0,
                                    pl.MemRef("engram_sa_l0", slots=sa_slots)[sa_slot], pl.Mem.LeftScale] = pl.tile.extract(
                                    sa_l1, 0, k // 32, [row_tile, scale_tile], target_memory=pl.Mem.LeftScale,
                                )
                                sb: pl.Tile[[scale_tile, n_tile], pl.FP8E8M0,
                                    pl.MemRef("engram_sb_l0", slots=3)[2], pl.Mem.RightScale] = pl.tile.extract(
                                    sb_l1, k // 32, 0, [scale_tile, n_tile], target_memory=pl.Mem.RightScale,
                                )
                                acc = pl.matmul_mx_acc(acc, a, sa, b, sb)
                            # Refill the consumed L1 slot.
                            next_k = k_base + (panel + l1_slots) * k_tile
                            if next_k < ENGRAM_K:
                                if panel == 0:
                                    a_even = pl.tile.gather_row(
                                        a_even, payload, [0, 0], [m0, next_k], [row_tile, k_tile],
                                    )
                                elif panel == 1:
                                    a_odd = pl.tile.gather_row(
                                        a_odd, payload, [0, 0], [m0, next_k], [row_tile, k_tile],
                                    )
                                elif four_l1_slots:
                                    if panel == 2:
                                        a_third = pl.tile.gather_row(
                                            a_third, payload, [0, 0], [m0, next_k], [row_tile, k_tile],
                                        )
                                    else:
                                        a_fourth = pl.tile.gather_row(
                                            a_fourth, payload, [0, 0], [m0, next_k], [row_tile, k_tile],
                                        )
                    valid_acc = pl.set_validshape(acc, pl.min(row_tile, tokens - m0), n_tile)
                    kv = pl.store(valid_acc, [m0, n0], kv)
    return kv


@pl.jit.inline(auto_scope=False)
def _engram_gate_masked(
    kv: pl.Tensor,
    weight: pl.Tensor,
    x: pl.Tensor,
    out: pl.Tensor,
    lookup: pl.Tensor,
):
    """Run PyPTO gating and preserve zero-lookup FP32 residual rows."""
    tokens = pl.tensor.dim(x, 0)
    original = pl.create_tensor([tokens, HC_MULT * D], dtype=pl.FP32)
    hidden = pl.reshape(x, [tokens, HC_MULT * D])
    with pl.spmd(tokens, name_hint="engram_save_residual") as saved_ready:
        row = pl.tile.get_block_idx()
        for column in pl.range(0, HC_MULT * D, 512):
            value = pl.load(hidden, [row, column], [1, 512])
            pl.store(value, [row, column], original)
    output_rows = pl.reshape(out, [tokens * HC_MULT, D])
    if tokens >= 256:
        hidden_pairs = pl.reshape(x, [tokens * (HC_MULT // 2), 2 * D])
        weight_pairs = pl.reshape(weight, [HC_MULT // 2, 2 * D])
        with pl.spmd(pl.system.available_aiv_count(), name_hint="engram_gate_pairs", deps=[saved_ready]):
            engram_gate_pairs(kv, weight_pairs, hidden_pairs, output_rows, tokens)
    else:
        hidden_rows = pl.reshape(x, [tokens * HC_MULT, D])
        with pl.spmd(pl.system.available_aiv_count(), name_hint="engram_gate", deps=[saved_ready]):
            engram_gate(kv, weight, hidden_rows, output_rows, tokens)
    output = pl.reshape(out, [tokens, HC_MULT * D])
    with pl.spmd((tokens + 7) // 8, name_hint="engram_restore_masked") as completed:
        block = pl.tile.get_block_idx()
        row = block * 8
        valid_rows = pl.min(8, tokens - row)
        total = pl.tile.full([1, 8], dtype=pl.FP32, value=0.0)
        reduction_tmp = pl.create_tile([8, 256], dtype=pl.FP32)
        for column in pl.range(0, ENGRAM_K, 256):
            source = pl.load(lookup, [row, column], [8, 256], valid_shape=[valid_rows, 256])
            filled = pl.fillpad(source, pad_value=pl.PadValue.zero)
            padded = pl.set_validshape(filled, 8, 256)
            source_fp32 = pl.cast(padded, pl.FP32)
            part = pl.reshape(pl.row_sum(pl.abs(source_fp32), reduction_tmp), [1, 8])
            total = pl.add(total, part)
        ones = pl.tile.full([8, 512], dtype=pl.FP32, value=1.0)
        row_totals = pl.reshape(total, [8, 1])
        expanded_totals = pl.row_expand_mul(ones, row_totals)
        active = pl.cmps(expanded_totals, 0.0, cmp_type=4)
        for column in pl.range(0, HC_MULT * D, 512):
            saved = pl.load(original, [row, column], [8, 512], valid_shape=[valid_rows, 512])
            updated = pl.load(output, [row, column], [8, 512], valid_shape=[valid_rows, 512])
            updated_full = pl.set_validshape(updated, 8, 512)
            saved_full = pl.set_validshape(saved, 8, 512)
            restored = pl.tile.select(active, updated_full, saved_full)
            restored_rows = pl.set_validshape(restored, valid_rows, 512)
            pl.store(restored_rows, [row, column], output)
    return completed


@pl.jit.inline(auto_scope=False)
def _load_engram_quant_work(
    x: pl.Tensor,
    inputs: pl.Tile[[2 * ENGRAM_QUANT_M_TILE, ENGRAM_QUANT_K_TILE], pl.BF16, pl.Mem.Vec],
    work: pl.Scalar[pl.INDEX],
    slot: pl.Scalar[pl.INDEX],
    num_tokens: pl.Scalar[pl.INT32],
):
    t0 = work // (ENGRAM_K // ENGRAM_QUANT_K_TILE) * ENGRAM_QUANT_M_TILE
    k0 = work % (ENGRAM_K // ENGRAM_QUANT_K_TILE) * ENGRAM_QUANT_K_TILE
    rows = pl.max(0, pl.min(ENGRAM_QUANT_M_TILE, num_tokens - t0))
    if rows > 0:
        input_row = slot * ENGRAM_QUANT_M_TILE
        inputs = pl.tile.gather_row(
            inputs, x,
            [input_row, 0], [t0, k0],
            [ENGRAM_QUANT_M_TILE, ENGRAM_QUANT_K_TILE], valid_shape=[rows, ENGRAM_QUANT_K_TILE],
        )
    return inputs


@pl.jit.inline(auto_scope=False)
def engram_quant(
    x: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    row_tile: pl.constexpr,
) -> tuple[pl.Tensor, pl.Tensor]:
    """Quantize BF16 projection inputs with row-major E8M0 scales."""
    padded_rows = ((num_tokens + row_tile - 1) // row_tile) * row_tile
    payload = pl.create_tensor([padded_rows, ENGRAM_K], dtype=pl.FP8E4M3FN)
    scales = pl.create_tensor([padded_rows, ENGRAM_K // 32], dtype=pl.FP8E8M0)
    for first in pl.spmd(pl.system.available_aiv_count(), name_hint="engram_quant"):
        workers = pl.tile.get_block_num()
        column_tiles = ENGRAM_K // ENGRAM_QUANT_K_TILE
        total = padded_rows // ENGRAM_QUANT_M_TILE * column_tiles
        if first < total:
            inputs = pl.create_tile(
                [2 * ENGRAM_QUANT_M_TILE, ENGRAM_QUANT_K_TILE], dtype=pl.BF16, target_memory=pl.Mem.Vec,
            )
            output = pl.create_tile(
                [2 * ENGRAM_QUANT_M_TILE * ENGRAM_QUANT_K_TILE], dtype=pl.INT8, target_memory=pl.Mem.Vec,
            )
            # The row-major DMA needs 32-byte UB rows for the eight valid scales.
            codes = pl.create_tile(
                [2 * ENGRAM_QUANT_M_TILE * (ENGRAM_QUANT_SCALE_ROW_TILE // 4)], dtype=pl.UINT32, target_memory=pl.Mem.Vec,
            )
            inputs = _load_engram_quant_work(x, inputs, first, 0, num_tokens)
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 1)
            rounds = (total - first + workers - 1) // workers
            for iteration in pl.range(rounds):
                work = first + iteration * workers
                slot = iteration % 2
                next_slot = 1 - slot
                next_work = work + workers
                # Prefetch the next tile while the vector pipe consumes the current slot.
                if next_work < total:
                    if iteration > 0:
                        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, next_slot)
                    inputs = _load_engram_quant_work(x, inputs, next_work, next_slot, num_tokens)
                    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, next_slot)
                t0 = work // column_tiles * ENGRAM_QUANT_M_TILE
                k0 = work % column_tiles * ENGRAM_QUANT_K_TILE
                rows = pl.max(0, pl.min(ENGRAM_QUANT_M_TILE, num_tokens - t0))
                source = pl.reshape(inputs, [2 * ENGRAM_QUANT_M_TILE * ENGRAM_QUANT_K_TILE])
                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, slot)
                pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, slot)
                output_words = pl.reinterpret_view(output, pl.UINT32, shape=[2 * ENGRAM_QUANT_M_TILE * ENGRAM_QUANT_K_TILE // 4])
                with pl.reg_scope(auto_sync=False):
                    # Compute aligned row and slot offsets.
                    slot_row = slot * ENGRAM_QUANT_M_TILE
                    code_offset = slot * ENGRAM_QUANT_M_TILE * (ENGRAM_QUANT_SCALE_ROW_TILE // 4)
                    full = pl.reg.full_mask(lanes=ENGRAM_QUANT_K_TILE)
                    groups = pl.reg.full_mask(lanes=ENGRAM_QUANT_K_TILE // 32)
                    scale_mask = pl.reg.full_mask(lanes=64)
                    lane = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
                    pair_mask = pl.reg.broadcast(3, lanes=64, dtype=pl.UINT32)
                    pair_index = pl.reg.shift_rights(lane, 3, scale_mask)
                    pair_index = pl.reg.bitwise_and(pair_index, pair_mask, scale_mask)
                    # Each word holds two neighboring scales from two rows.
                    low_index = pl.reg.shift_lefts(pair_index, 4, scale_mask)
                    high_index = pl.reg.adds(low_index, 8, scale_mask)
                    row_mask = pl.reg.broadcast(7, lanes=64, dtype=pl.UINT32)
                    row_indices = pl.reg.bitwise_and(lane, row_mask, scale_mask)
                    # Unpack each word pair into two consecutive words per row.
                    one = pl.reg.broadcast(1, lanes=64, dtype=pl.UINT32)
                    group_half = pl.reg.bitwise_and(lane, one, scale_mask)
                    row_pair = pl.reg.shift_rights(lane, 2, scale_mask)
                    row_pair = pl.reg.bitwise_and(row_pair, row_mask, scale_mask)
                    first_pair = pl.reg.shift_lefts(group_half, 4, scale_mask)
                    low_packed_index = pl.reg.add(first_pair, row_pair, scale_mask)
                    high_packed_index = pl.reg.adds(low_packed_index, 8, scale_mask)
                    row_parity = pl.reg.shift_rights(lane, 1, scale_mask)
                    row_parity = pl.reg.bitwise_and(row_parity, one, scale_mask)
                    bit_shift = pl.reg.shift_lefts(row_parity, 4, scale_mask)
                    half_word = pl.reg.broadcast(65535, lanes=64, dtype=pl.UINT32)
                    scale_row = pl.reg.shift_rights(lane, 1, scale_mask)
                    scale_row = pl.reg.shift_lefts(scale_row, 3, scale_mask)
                    scale_index = pl.reg.add(scale_row, group_half, scale_mask)
                    scale_index = pl.reg.adds(scale_index, pl.cast(code_offset, pl.UINT32), scale_mask)
                    active_words = pl.reg.compares(lane, ENGRAM_QUANT_SCALE_TILE // 4, scale_mask, predicate="lt")
                    zero = pl.reg.broadcast(0, lanes=64, dtype=pl.UINT32)
                    for row, (packed_scales,) in pl.hardware_loop(rows, init_values=(zero,)):
                        tile_row = slot_row + row
                        offset = tile_row * ENGRAM_QUANT_K_TILE
                        raw = pl.reg.load(source, offset, lanes=ENGRAM_QUANT_K_TILE)
                        value = pl.reg.convert(raw, dtype=pl.FP32)
                        magnitude = pl.reg.abs(value, full)
                        maximum = pl.reg.reduce_max(magnitude, full, group_size=32)
                        maximum_bits = pl.reg.interpret_cast(maximum, dtype=pl.INT32)
                        exponent = pl.reg.shift_rights(maximum_bits, 23, groups)
                        exponent = pl.reg.adds(exponent, -8, groups)
                        exponent = pl.reg.maximums(exponent, 0, groups)
                        nonzero = pl.reg.minimums(exponent, 1, groups)
                        reciprocal_code = pl.reg.muls(exponent, -1, groups)
                        reciprocal_code = pl.reg.adds(reciprocal_code, 254, groups)
                        reciprocal_code = pl.reg.mul(reciprocal_code, nonzero, groups)
                        reciprocal_bits = pl.reg.shift_lefts(reciprocal_code, 23, groups)
                        reciprocal = pl.reg.interpret_cast(reciprocal_bits, dtype=pl.FP32)
                        reciprocal = pl.reg.group_broadcast(reciprocal, lanes=ENGRAM_QUANT_K_TILE)
                        value = pl.reg.mul(value, reciprocal, full)
                        value = pl.reg.maximums(value, -448.0, full)
                        value = pl.reg.minimums(value, 448.0, full)
                        fp8 = pl.reg.convert(value, dtype=pl.FP8E4M3FN, rounding="R", saturate=False)
                        words = pl.reg.interpret_cast(fp8, dtype=pl.UINT32)
                        word_offset = tile_row * (ENGRAM_QUANT_K_TILE // 4)
                        _payload = pl.reg.store(output_words, word_offset, words)

                        scale_words = pl.reg.interpret_cast(exponent, dtype=pl.UINT32)
                        scale_words = pl.reg.group_broadcast(scale_words, lanes=64)
                        low = pl.reg.gather_lanes(scale_words, low_index)
                        high = pl.reg.gather_lanes(scale_words, high_index)
                        high = pl.reg.shift_lefts(high, 8, scale_mask)
                        pair = pl.reg.bitwise_or(low, high, scale_mask)
                        bit = pl.cast((row % 2) * 16, pl.INT16)
                        pair = pl.reg.shift_lefts(pair, bit, scale_mask)
                        word = pl.cast(row // 2, pl.UINT32)
                        row_selected = pl.reg.compares(row_indices, word, scale_mask, predicate="eq")
                        pair = pl.reg.select(row_selected, pair, zero)
                        updated_scales = pl.reg.bitwise_or(packed_scales, pair, scale_mask)
                        packed_scales = pl.yield_(updated_scales)
                    low_word = pl.reg.gather_lanes(packed_scales, low_packed_index)
                    high_word = pl.reg.gather_lanes(packed_scales, high_packed_index)
                    low_scale = pl.reg.shift_right(low_word, bit_shift, scale_mask)
                    second = pl.reg.shift_right(high_word, bit_shift, scale_mask)
                    low_scale = pl.reg.bitwise_and(low_scale, half_word, scale_mask)
                    second = pl.reg.bitwise_and(second, half_word, scale_mask)
                    second = pl.reg.shift_lefts(second, 16, scale_mask)
                    packed_scales = pl.reg.bitwise_or(low_scale, second, scale_mask)
                    # Complete the active payload stores before the scale and padding stores.
                    pl.reg.mem_bar("VST_VST")
                    _scales = pl.reg.scatter(codes, scale_index, packed_scales, active_words)
                    padding = pl.reg.broadcast(0, lanes=ENGRAM_QUANT_K_TILE // 4, dtype=pl.UINT32)
                    for inactive in pl.hardware_loop(ENGRAM_QUANT_M_TILE - rows):
                        row = rows + inactive
                        tile_row = slot_row + row
                        word_offset = tile_row * (ENGRAM_QUANT_K_TILE // 4)
                        _payload_pad = pl.reg.store(output_words, word_offset, padding)
                pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, slot)
                pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, slot)
                pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, slot)
                output_rows = pl.reshape(output, [2 * ENGRAM_QUANT_M_TILE, ENGRAM_QUANT_K_TILE])
                output_tile = pl.tile.slice(
                    output_rows, [ENGRAM_QUANT_M_TILE, ENGRAM_QUANT_K_TILE], [slot * ENGRAM_QUANT_M_TILE, 0],
                )
                quantized = pl.reinterpret_view(output_tile, pl.FP8E4M3FN)
                payload = pl.store(quantized, [t0, k0], payload)
                scale_bytes = pl.reinterpret_view(codes, pl.UINT8, shape=[2 * ENGRAM_QUANT_M_TILE, 32])
                scale_tile = pl.tile.slice(scale_bytes, [ENGRAM_QUANT_M_TILE, 32], [slot * ENGRAM_QUANT_M_TILE, 0])
                scale_codes = pl.reinterpret_view(scale_tile, pl.FP8E8M0)
                scale_rows = pl.set_validshape(scale_codes, ENGRAM_QUANT_M_TILE, ENGRAM_QUANT_K_TILE // 32)
                scales = pl.store(scale_rows, [t0, k0 // 32], scales)
                pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, slot)
            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 0)
            if rounds > 1:
                pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 1)
            pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
            pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 1)
            pl.system.barrier(pipe=pl.PipeType.ALL)
    return payload, scales


@pl.jit.inline(auto_scope=False)
def _engram_gate_unmasked(
    kv: pl.Tensor,
    weight: pl.Tensor,
    x: pl.Tensor,
    out: pl.Tensor,
    tokens: pl.Scalar[pl.INDEX],
):
    output_rows = pl.reshape(out, [pl.tensor.dim(out, 0) * HC_MULT, D])
    if tokens >= 256:
        hidden_pairs = pl.reshape(x, [pl.tensor.dim(x, 0) * (HC_MULT // 2), 2 * D])
        weight_pairs = pl.reshape(weight, [HC_MULT // 2, 2 * D])
        with pl.spmd(pl.system.available_aiv_count(), name_hint="engram_gate_pairs") as completed:
            engram_gate_pairs(kv, weight_pairs, hidden_pairs, output_rows, tokens)
    else:
        hidden_rows = pl.reshape(x, [pl.tensor.dim(x, 0) * HC_MULT, D])
        with pl.spmd(pl.system.available_aiv_count(), name_hint="engram_gate") as completed:
            engram_gate(kv, weight, hidden_rows, output_rows, tokens)
    return completed


@pl.jit.inline(auto_scope=False)
def engram_allgather(
    local: pl.Tensor, window: pld.DistributedTensor, signal: pld.DistributedTensor, kv: pl.Tensor,
    rank: pl.Scalar[pl.INT32], slot: pl.Scalar[pl.INDEX], comm_ready: pl.Scalar[pl.TASK_ID],
):
    """Publish one BF16 column shard per peer and collect shards in logical rank order."""
    tokens = pl.tensor.dim(local, 0)
    lane = slot * TP_SIZE * T_PAD
    with pl.spmd(TP_SIZE - 1, name_hint="engram_publish") as published:
        worker = pl.tile.get_block_idx()
        peer = worker
        if worker >= rank:
            peer = worker + 1
        start = lane + pl.cast(rank, pl.INDEX) * T_PAD
        pld.tensor.put(dst=window, peer=peer, src=local, dst_offsets=[start, 0], src_offsets=[0, 0],
                       shape=[tokens, KV_OUT_LOCAL], chunk_rows=GATHER_ROW_TILE, chunk_cols=GATHER_N_TILE)
        pld.system.notify(signal, peer=peer, offsets=[rank, 0], value=1, op=pld.NotifyOp.AtomicAdd)
    with pl.spmd(TP_SIZE, name_hint="engram_allgather", deps=[published, comm_ready]):
        src = pl.tile.get_block_idx()
        if src != rank:
            pld.system.wait(signal, offsets=[src, 0], expected=pl.cast(slot + 1, pl.INT32), cmp=pld.WaitCmp.Ge)
        for row in pl.range(0, tokens, GATHER_ROW_TILE):
            rows = pl.min(GATHER_ROW_TILE, tokens - row)
            for col in pl.range(0, KV_OUT_LOCAL, GATHER_N_TILE):
                if src == rank:
                    shard = pl.load(local, [row, col], [GATHER_ROW_TILE, GATHER_N_TILE], valid_shape=[rows, GATHER_N_TILE])
                else:
                    start = lane + src * T_PAD + row
                    shard = pl.load(window, [start, col], [GATHER_ROW_TILE, GATHER_N_TILE], valid_shape=[rows, GATHER_N_TILE], cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                pl.store(shard, [row, src * KV_OUT_LOCAL + col], kv)
    return kv


@pl.jit.inline(auto_scope=False)
def engram(
    ids: pl.Tensor,
    table: pld.DistributedTensor,
    scales: pld.DistributedTensor,
    layer: pl.Scalar[pl.INDEX],
    shard_rows: pl.constexpr,
    wkv_weight: pl.Tensor[[ENGRAM_K, KV_OUT_LOCAL], pl.FP8E4M3FN],
    wkv_scale: pl.Tensor[[ENGRAM_K // 32, KV_OUT_LOCAL], pl.FP8E8M0],
    weight: pl.Tensor[[HC_MULT, D], pl.FP32],
    x: pl.Tensor,
    out: pl.Tensor,
    window: pld.DistributedTensor, signal: pld.DistributedTensor, rank: pl.Scalar[pl.INT32],
    ready: pl.Scalar[pl.TASK_ID], comm_ready: pl.Scalar[pl.TASK_ID], mask_zero_rows: pl.constexpr,
    sidecar_state: pl.Tensor,
):
    """Look up one layer's rows, gather the projected shards, and gate the residual."""
    lookup_count = pl.tensor.dim(ids, 0) // 2
    rows = pl.create_tensor([lookup_count, HEAD_DIM], dtype=pl.BF16)
    if ENGRAM_PREFETCH:
        rows = consume_engram_prefetch(table, sidecar_state, layer, rows)
    else:
        rows = engram_lookup(ids, table, scales, rows, layer, shard_rows, ready)
    lookup = pl.reshape(rows, [lookup_count // N_HASH_COLS, ENGRAM_K])
    tokens = pl.tensor.dim(x, 0)
    if tokens > 0:
        local = pl.create_tensor([tokens, KV_OUT_LOCAL], dtype=pl.BF16)
        if tokens <= 16:
            payload_m16, scales_m16 = engram_quant(lookup, tokens, 16)
            projected = engram_proj(
                payload_m16, wkv_weight, scales_m16, wkv_scale, local, tokens, 16, PROJECTION_N_TILE,
                256, 8, False, 2, 2, 1, 3, 2, k_tile=1024,
            )
        elif tokens <= 80:
            payload_m80, scales_m80 = engram_quant(lookup, tokens, 80)
            # Slot 7 puts the second K64 tile beyond 32 KiB. Scale slot 14 matches its address >> 4.
            projected = engram_proj(
                payload_m80, wkv_weight, scales_m80, wkv_scale, local, tokens, 80, PROJECTION_N_TILE,
                64, 2, False, 2, 8, 7, 15, 14, k_tile=PROJECTION_K_TILE,
            )
        elif tokens <= 128:
            payload_m128, scales_m128 = engram_quant(lookup, tokens, 128)
            projected = engram_proj(
                payload_m128, wkv_weight, scales_m128, wkv_scale, local, tokens, 128, PROJECTION_N_TILE,
                128, 4, True, 4, 2, 1, 3, 2, k_tile=PROJECTION_K_TILE,
            )
        else:
            payload_m256, scales_m256 = engram_quant(lookup, tokens, 256)
            projected = engram_proj(
                payload_m256, wkv_weight, scales_m256, wkv_scale, local, tokens, 256, PROJECTION_N_TILE,
                128, 4, False, 2, 2, 1, 3, 2, k_tile=PROJECTION_K_TILE,
            )

        kv = pl.create_tensor([tokens, KV_OUT], dtype=pl.BF16)
        kv = engram_allgather(projected, window, signal, kv, rank, layer, comm_ready)
        if mask_zero_rows:
            result = _engram_gate_masked(kv, weight, x, out, lookup)
        else:
            result = _engram_gate_unmasked(kv, weight, x, out, tokens)
    else:
        result = ready
    return result


@contextmanager
def zero_engram_window_sources(rank_count, shard_rows, *, compile_only=False):
    """Bind a sparse zero-filled payload and scale shard to each smoke rank."""
    if compile_only or ENGRAM_STORAGE == "device":
        yield None
        return
    rows = len(M.engram_layer_ids) * shard_rows
    with TemporaryFile() as payload, TemporaryFile() as scales:
        payload.truncate(rows * HEAD_DIM)
        scales.truncate(rows * (HEAD_DIM // 32))
        yield {"engram_payload": [payload] * rank_count, "engram_scale": [scales] * rank_count}


def build_random_engram_ids(ranks, capacity, active_tokens, table_rows):
    """Build reproducible layer-major lookup IDs with negative padding."""
    layers = len(M.engram_layer_ids)
    ids = torch.full((ranks, layers, capacity, N_HASH_COLS), -1, dtype=torch.int32)
    generator = torch.Generator().manual_seed(166)
    active_shape = (ranks, layers, active_tokens, N_HASH_COLS)
    active = torch.randint(table_rows, active_shape, generator=generator, dtype=torch.int32)
    ids[:, :, :active_tokens] = active
    return ids.reshape(ranks, layers * capacity * N_HASH_COLS, 1)

@pl.jit.inline(auto_scope=False)
def _engram_gate_row(
    hidden: pl.Tile[[D], pl.FP32, pl.Mem.Vec],
    key: pl.Tile[[D], pl.BF16, pl.Mem.Vec],
    value: pl.Tile[[D], pl.BF16, pl.Mem.Vec],
    weight: pl.Tile[[D], pl.FP32, pl.Mem.Vec],
    output: pl.Tile[[D], pl.FP32, pl.Mem.Vec],
):
    """Compute the gate and round the updated residual to BF16."""
    with pl.reg_scope(auto_sync=False):
        full = pl.reg.full_mask(lanes=64)
        sx = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
        sk = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
        dot = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
        for chunk in pl.hardware_loop(D // 64):
            xv = pl.reg.load(hidden, chunk * 64, lanes=64)
            kb = pl.reg.load(key, chunk * 64, lanes=64)
            kv = pl.reg.convert(kb, dtype=pl.FP32)
            wv = pl.reg.load(weight, chunk * 64, lanes=64)
            square_x = pl.reg.mul(xv, xv, full)
            sx = pl.reg.add(sx, square_x, full)
            square_k = pl.reg.mul(kv, kv, full)
            sk = pl.reg.add(sk, square_k, full)
            product = pl.reg.mul(xv, wv, full)
            product = pl.reg.mul(product, kv, full)
            dot = pl.reg.add(dot, product, full)
        sx = pl.reg.reduce_sum(sx, full, reassoc=True)
        sk = pl.reg.reduce_sum(sk, full, reassoc=True)
        dot = pl.reg.reduce_sum(dot, full, reassoc=True)
        sx = pl.reg.broadcast(sx, lanes=64, dtype=pl.FP32)
        sk = pl.reg.broadcast(sk, lanes=64, dtype=pl.FP32)
        dot = pl.reg.broadcast(dot, lanes=64, dtype=pl.FP32)
        sx = pl.reg.muls(sx, D_INV, full)
        sk = pl.reg.muls(sk, D_INV, full)
        x_variance = pl.reg.adds(sx, NORM_EPS, full)
        x_one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
        x_r = pl.reg.div(x_one, x_variance, full)
        x_root = pl.reg.sqrt(x_r, full)
        x_t = pl.reg.muls(x_variance, -0.5, full)
        x_t = pl.reg.mul(x_t, x_root, full)
        x_three_halves = pl.reg.broadcast(1.5, lanes=64, dtype=pl.FP32)
        x_factor = pl.reg.mula(x_three_halves, x_t, x_root, full)
        x_inverse = pl.reg.mul(x_root, x_factor, full)
        x_negative_variance = pl.reg.muls(x_variance, -1.0, full)
        x_correction = pl.reg.mula(x_one, x_negative_variance, x_r, full)
        x_negative_inverse = pl.reg.muls(x_inverse, -1.0, full)
        x_error = pl.reg.mula(x_r, x_negative_inverse, x_inverse, full)
        x_correction = pl.reg.mula(x_correction, x_variance, x_error, full)
        x_correction = pl.reg.mul(x_correction, x_inverse, full)
        x_half = pl.reg.broadcast(0.5, lanes=64, dtype=pl.FP32)
        x_inverse = pl.reg.mula(x_inverse, x_correction, x_half, full)
        x_bits = pl.reg.interpret_cast(x_variance, dtype=pl.UINT32)
        x_infinite = pl.reg.compares(x_bits, 2139095040, full, predicate="eq")
        x_zero = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
        x_inverse = pl.reg.select(x_infinite, x_zero, x_inverse)
        k_variance = pl.reg.adds(sk, NORM_EPS, full)
        k_one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
        k_r = pl.reg.div(k_one, k_variance, full)
        k_root = pl.reg.sqrt(k_r, full)
        k_t = pl.reg.muls(k_variance, -0.5, full)
        k_t = pl.reg.mul(k_t, k_root, full)
        k_three_halves = pl.reg.broadcast(1.5, lanes=64, dtype=pl.FP32)
        k_factor = pl.reg.mula(k_three_halves, k_t, k_root, full)
        k_inverse = pl.reg.mul(k_root, k_factor, full)
        k_negative_variance = pl.reg.muls(k_variance, -1.0, full)
        k_correction = pl.reg.mula(k_one, k_negative_variance, k_r, full)
        k_negative_inverse = pl.reg.muls(k_inverse, -1.0, full)
        k_error = pl.reg.mula(k_r, k_negative_inverse, k_inverse, full)
        k_correction = pl.reg.mula(k_correction, k_variance, k_error, full)
        k_correction = pl.reg.mul(k_correction, k_inverse, full)
        k_half = pl.reg.broadcast(0.5, lanes=64, dtype=pl.FP32)
        k_inverse = pl.reg.mula(k_inverse, k_correction, k_half, full)
        k_bits = pl.reg.interpret_cast(k_variance, dtype=pl.UINT32)
        k_infinite = pl.reg.compares(k_bits, 2139095040, full, predicate="eq")
        k_zero = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
        k_inverse = pl.reg.select(k_infinite, k_zero, k_inverse)
        dot = pl.reg.mul(dot, x_inverse, full)
        dot = pl.reg.mul(dot, k_inverse, full)
        dot = pl.reg.muls(dot, DOT_SCALE, full)
        root = pl.reg.abs(dot, full)
        root = pl.reg.maximums(root, CLAMP, full)
        root = pl.reg.sqrt(root, full)
        nonnegative = pl.reg.compares(dot, 0.0, full, predicate="ge")
        negative = pl.reg.muls(root, -1.0, full)
        root = pl.reg.select(nonnegative, root, negative)
        root = pl.reg.muls(root, -1.0, full)
        root = pl.reg.exp(root, full)
        root = pl.reg.adds(root, 1.0, full)
        gate = pl.reg.div(x_one, root, full)
        for chunk in pl.hardware_loop(D // 64):
            xv = pl.reg.load(hidden, chunk * 64, lanes=64)
            vb = pl.reg.load(value, chunk * 64, lanes=64)
            vv = pl.reg.convert(vb, dtype=pl.FP32)
            y = pl.reg.mul(vv, gate, full)
            y = pl.reg.add(xv, y, full)
            rounded = pl.reg.convert(y, dtype=pl.BF16, rounding="R", saturate=False)
            y = pl.reg.convert(rounded, dtype=pl.FP32)
            pl.reg.mem_bar("VLD_VST")
            _written = pl.reg.store(output, chunk * 64, y, full)
            pl.reg.mem_bar("VST_VLD")
    return output


@pl.jit.incore
def engram_gate(
    kv: pl.Tensor[[T_DYN, KV_OUT], pl.BF16],
    weight: pl.Tensor[[HC_MULT, D], pl.FP32],
    x: pl.Tensor[[T_DYN * HC_MULT, D], pl.FP32],
    out: pl.Out[pl.Tensor[[T_DYN * HC_MULT, D], pl.FP32]],
    tokens: pl.Scalar[pl.INDEX],
):
    """Apply the per-copy gate with cached weights."""
    first = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    if first < tokens * HC_MULT:
        weight_raw = pl.tile.load(weight, [first % HC_MULT, 0], [1, D], target_memory=pl.Mem.Vec)
        for work in pl.range(first, tokens * HC_MULT, workers):
            if work != first and workers % HC_MULT != 0:
                weight_raw = pl.tile.load(weight, [work % HC_MULT, 0], [1, D], target_memory=pl.Mem.Vec)
            gain = pl.reshape(weight_raw, [D])
            hidden_raw = pl.tile.load(x, [work, 0], [1, D], target_memory=pl.Mem.Vec)
            key_raw = pl.tile.load(kv, [work // HC_MULT, work % HC_MULT * D], [1, D], target_memory=pl.Mem.Vec)
            value_raw = pl.tile.load(kv, [work // HC_MULT, HC_MULT * D], [1, D], target_memory=pl.Mem.Vec)
            hidden = pl.reshape(hidden_raw, [D])
            key = pl.reshape(key_raw, [D])
            value = pl.reshape(value_raw, [D])
            output = pl.create_tile([D], dtype=pl.FP32, target_memory=pl.Mem.Vec)
            output = _engram_gate_row(hidden, key, value, gain, output)
            pl.store(pl.reshape(output, [1, D]), [work, 0], out)
    return out


@pl.jit.inline(auto_scope=False)
def _load_engram_gate_pair(
    kv: pl.Tensor[[T_DYN, KV_OUT], pl.BF16],
    x: pl.Tensor[[T_DYN * (HC_MULT // 2), 2 * D], pl.FP32],
    hidden: pl.Tile[[2, 2 * D], pl.FP32, pl.Mem.Vec],
    key: pl.Tile[[2, 2 * D], pl.BF16, pl.Mem.Vec],
    value: pl.Tile[[2, D], pl.BF16, pl.Mem.Vec],
    work: pl.Scalar[pl.INDEX], slot: pl.Scalar[pl.INDEX],
):
    hidden = pl.tile.gather_row(hidden, x, [slot, 0], [work, 0], [1, 2 * D])
    key = pl.tile.gather_row(key, kv, [slot, 0], [work // 2, work % 2 * 2 * D], [1, 2 * D])
    value = pl.tile.gather_row(value, kv, [slot, 0], [work // 2, HC_MULT * D], [1, D])
    return hidden, key, value


@pl.jit.incore
def engram_gate_pairs(
    kv: pl.Tensor[[T_DYN, KV_OUT], pl.BF16],
    weight: pl.Tensor[[HC_MULT // 2, 2 * D], pl.FP32],
    x: pl.Tensor[[T_DYN * (HC_MULT // 2), 2 * D], pl.FP32],
    out: pl.Out[pl.Tensor[[T_DYN * HC_MULT, D], pl.FP32]],
    tokens: pl.Scalar[pl.INDEX],
):
    """Prefetch the next pair into a separate UB slot while consuming the current pair."""
    first = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    total = tokens * 2
    if first < total:
        hidden = pl.create_tile([2, 2 * D], dtype=pl.FP32, target_memory=pl.Mem.Vec)
        key = pl.create_tile([2, 2 * D], dtype=pl.BF16, target_memory=pl.Mem.Vec)
        value = pl.create_tile([2, D], dtype=pl.BF16, target_memory=pl.Mem.Vec)
        gain = pl.tile.load(weight, [first % 2, 0], [1, 2 * D], target_memory=pl.Mem.Vec)
        output = pl.create_tile([2, D], dtype=pl.FP32, target_memory=pl.Mem.Vec)
        hidden, key, value = _load_engram_gate_pair(kv, x, hidden, key, value, first, 0)
        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 2)
        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 3)
        rounds = (total - first + workers - 1) // workers
        for group in pl.range((rounds + 1) // 2):
            for slot in pl.unroll(2):
                iteration = group * 2 + slot
                if iteration < rounds:
                    work = first + iteration * workers
                    next_slot = 1 - slot
                    if iteration > 0 and workers % 2 != 0:
                        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 4)
                        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 4)
                        gain = pl.tile.gather_row(gain, weight, [0, 0], [work % 2, 0], [1, 2 * D])
                        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 4)
                        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 4)
                    if iteration + 1 < rounds:
                        if iteration > 0:
                            pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, next_slot)
                        hidden, key, value = _load_engram_gate_pair(kv, x, hidden, key, value, work + workers, next_slot)
                        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, next_slot)
                    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, slot)
                    for copy in pl.unroll(2):
                        output_event = copy + 2
                        copy_offset = copy * D
                        pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, output_event)
                        hidden_row = pl.reshape(pl.tile.slice(hidden, [1, D], [slot, copy_offset]), [D])
                        key_row = pl.reshape(pl.tile.slice(key, [1, D], [slot, copy_offset]), [D])
                        value_row = pl.reshape(pl.tile.slice(value, [1, D], [slot, 0]), [D])
                        gain_row = pl.reshape(pl.tile.slice(gain, [1, D], [0, copy_offset]), [D])
                        output_row = pl.reshape(pl.tile.slice(output, [1, D], [copy, 0]), [D])
                        output_row = _engram_gate_row(hidden_row, key_row, value_row, gain_row, output_row)
                        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, output_event)
                        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, output_event)
                        pl.store(pl.reshape(output_row, [1, D]), [work * 2 + copy, 0], out)
                        pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, output_event)
                    if iteration + 2 < rounds:
                        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, slot)
        pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 2)
        pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 3)
        pl.system.barrier(pipe=pl.PipeType.ALL)
    return out


def golden_engram_projection(activation, weights, packed_scales):
    """Gather BF16 column projections from each rank's FP8 weights and MX_B_NN scale bank."""
    shards = []
    for weight, packed in zip(weights, packed_scales, strict=True):
        groups = weight.shape[-2] // 32
        codes = unpack_mx_b_scale(packed.view(torch.uint8).reshape(-1, groups, weight.shape[-1]))
        scales = (codes.float() - 127).exp2().repeat_interleave(32, dim=-2)
        shards.append((activation.float() @ (weight.float() * scales)).bfloat16())
    return torch.cat(shards, dim=-1)


@pl.jit
def engram_rank(
    ids: pl.Tensor[[2 * T_PAD * N_HASH_COLS, 1], pl.INT32],
    projection: pl.Tensor[[ENGRAM_K, KV_OUT_LOCAL], pl.FP8E4M3FN],
    projection_scale: pl.Tensor[[ENGRAM_K // 32, KV_OUT_LOCAL], pl.FP8E8M0],
    gain: pl.Tensor[[HC_MULT, D], pl.FP32],
    hidden: pl.Tensor[[T_PAD, HC_MULT, D], pl.FP32],
    table: pld.DistributedTensor, scales: pld.DistributedTensor,
    window: pld.DistributedTensor, signal: pld.DistributedTensor,
    output: pl.Out[pl.Tensor[[2, T_PAD, HC_MULT, D], pl.FP32]],
    rank: pl.Scalar[pl.INT32],
):
    ready = pl.system.task_invalid()
    if ENGRAM_PREFETCH:
        sidecar_state = submit_engram_prefetch(table)
    else:
        sidecar_state = ids
    for bank in pl.unroll(2):
        ready = engram(ids, table, scales, bank, 1, projection, projection_scale, gain, hidden, output[bank],
                       window, signal, rank, ready, pl.system.task_invalid(), mask_zero_rows=False, sidecar_state=sidecar_state)
    anchor = pl.reshape(output[1], [T_PAD * HC_MULT * D])
    clear_counter_signals(anchor, signal)
    return output


@pl.jit.host
def engram_test(
    ids: pl.Tensor[[2 * T_PAD * N_HASH_COLS, 1], pl.INT32],
    projection: pl.Tensor[[TP_SIZE, ENGRAM_K, KV_OUT_LOCAL], pl.FP8E4M3FN],
    projection_scale: pl.Tensor[[TP_SIZE, ENGRAM_K // 32, KV_OUT_LOCAL], pl.FP8E8M0],
    gain: pl.Tensor[[HC_MULT, D], pl.FP32],
    hidden: pl.Tensor[[T_PAD, HC_MULT, D], pl.FP32],
    output: pl.Out[pl.Tensor[[TP_SIZE, 2, T_PAD, HC_MULT, D], pl.FP32]],
):
    if ENGRAM_PREFETCH:
        table_buf = pld.alloc_window_buffer([WINDOW_ROWS, HEAD_DIM], dtype=pl.BF16, memory_source="host")
        scales_buf = pld.alloc_window_buffer([2, HEAD_DIM // 32], dtype=pl.UINT8)
    else:
        table_buf = pld.alloc_window_buffer([2, HEAD_DIM], dtype=pl.UINT8, memory_source="host", init="payload")
        scales_buf = pld.alloc_window_buffer([2, HEAD_DIM // 32], dtype=pl.UINT8, memory_source="host", init="scales")
    kv_buf = pld.alloc_window_buffer([ENGRAM_WINDOW_ROWS, KV_OUT_LOCAL], dtype=pl.BF16)
    signal_buf = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    for rank in pl.range(TP_SIZE):
        if ENGRAM_PREFETCH:
            table = pld.window(table_buf, [WINDOW_ROWS, HEAD_DIM], dtype=pl.BF16)
        else:
            table = pld.window(table_buf, [2, HEAD_DIM], dtype=pl.UINT8)
        scales = pld.window(scales_buf, [2, HEAD_DIM // 32], dtype=pl.UINT8)
        kv = pld.window(kv_buf, [ENGRAM_WINDOW_ROWS, KV_OUT_LOCAL], dtype=pl.BF16)
        signal = pld.window(signal_buf, [TP_SIZE, 1], dtype=pl.INT32)
        engram_rank(ids, projection[rank], projection_scale[rank], gain, hidden, table, scales,
                    kv, signal, output[rank], rank, device=rank)


def golden_engram_update(tensors, payload, scales):
    """Gather each lookup row and apply the sharded MX projection before residual gating."""
    ids = tensors["ids"].reshape(2, T_PAD, -1).long()
    banks = torch.arange(2)[:, None, None]
    values = payload[ids, banks].view(torch.float8_e4m3fn).float()
    codes = scales[ids, banks].int().repeat_interleave(32, dim=-1)
    lookup = torch.ldexp(values, codes - 127).flatten(-2)
    projected = golden_engram_projection(lookup, tensors["projection"], tensors["projection_scale"]).float()
    keys = projected[..., :HC_MULT * D].unflatten(-1, (HC_MULT, D))
    value = projected[..., None, HC_MULT * D:]
    x = tensors["hidden"]
    dot = (x * tensors["gain"] * keys).sum(-1) * DOT_SCALE
    dot *= torch.rsqrt(x.square().mean(-1) + NORM_EPS) * torch.rsqrt(keys.square().mean(-1) + NORM_EPS)
    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(CLAMP).sqrt(), dot))
    tensors["output"][:] = (x + value * gate[..., None]).bfloat16().float()


@pl.jit
def engram_prefetch_sync_rank(
    asym_in: pl.Tensor[[32], pl.INT64],
    ok_in: pl.Tensor[[32], pl.INT64],
    mesh_signal: pld.DistributedTensor,
    asym_out: pl.Out[pl.Tensor[[2], pl.INT64]],
    ok_out: pl.Out[pl.Tensor[[2], pl.INT64]],
    rank: pl.Scalar[pl.INT32],
):
    asym_state = pl.create_tensor([32], dtype=pl.UINT64)
    ok_state = pl.create_tensor([32], dtype=pl.UINT64)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="init_engram_sync_states"):
        for bank in pl.range(2):
            pl.write(asym_state, [STATUS_OFFSET + bank], pl.cast(pl.read(asym_in, [STATUS_OFFSET + bank]), pl.UINT64))
            pl.write(ok_state, [STATUS_OFFSET + bank], pl.cast(pl.read(ok_in, [STATUS_OFFSET + bank]), pl.UINT64))
    asym_state = sync_engram_prefetch_status(asym_state, mesh_signal, rank, signal_col=8)
    ok_state = sync_engram_prefetch_status(ok_state, mesh_signal, rank, signal_col=12)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="read_engram_sync_states"):
        for bank in pl.range(2):
            pl.write(asym_out, [bank], pl.cast(pl.read(asym_state, [STATUS_OFFSET + bank]), pl.INT64))
            pl.write(ok_out, [bank], pl.cast(pl.read(ok_state, [STATUS_OFFSET + bank]), pl.INT64))
        for peer in pl.range(TP_SIZE):
            pl.write(mesh_signal, [peer, 8], pl.cast(0, pl.INT32))
            pl.write(mesh_signal, [peer, 12], pl.cast(0, pl.INT32))
    return asym_out, ok_out


@pl.jit.host
def engram_prefetch_sync_test(
    asym_in: pl.Tensor[[TP_SIZE, 32], pl.INT64],
    ok_in: pl.Tensor[[TP_SIZE, 32], pl.INT64],
    asym_out: pl.Out[pl.Tensor[[TP_SIZE, 2], pl.INT64]],
    ok_out: pl.Out[pl.Tensor[[TP_SIZE, 2], pl.INT64]],
):
    signal_buf = pld.alloc_window_buffer([TP_SIZE, 32], dtype=pl.INT32)
    for rank in pl.range(TP_SIZE):
        mesh_signal = pld.window(signal_buf, [TP_SIZE, 32], dtype=pl.INT32)
        engram_prefetch_sync_rank(asym_in[rank], ok_in[rank], mesh_signal, asym_out[rank], ok_out[rank], rank, device=rank)


def build_prefetch_sync_specs():
    from .validation import operator_specs

    asym = torch.zeros((TP_SIZE, 32), dtype=torch.int64)
    asym[:, STATUS_OFFSET : STATUS_OFFSET + 2] = 1
    asym[TP_SIZE - 1, STATUS_OFFSET + 1] = 0
    ok = torch.zeros((TP_SIZE, 32), dtype=torch.int64)
    ok[:, STATUS_OFFSET : STATUS_OFFSET + 2] = 1
    return operator_specs(engram_prefetch_sync_test, dict(asym_in=asym, ok_in=ok))


def golden_prefetch_sync(tensors):
    # A missing bank on any single rank must clear readiness on every rank.
    tensors["asym_out"].zero_()
    tensors["ok_out"].fill_(1)


def _engram_parser(*, add_help: bool = True, include_prefetch: bool = False):
    import argparse

    parser = argparse.ArgumentParser(add_help=add_help)
    parser.add_argument("--case", choices=("all", "engram", "prefetch-sync"), default="all")
    if include_prefetch:
        parser.add_argument("--engram-prefetch", action="store_true")
        parser.add_argument("--enable-chip-swimlane", type=int, default=0, choices=range(5))
    return parser


def validate():
    from functools import partial

    from .validation import operator_specs, run_operator

    case_parser = _engram_parser(add_help=False)
    case_parser.add_argument("--runtime-dir", type=str, default=None)
    case_parser.add_argument("--golden-data")
    case_args, _ = case_parser.parse_known_args()
    if case_args.case == "all" and (case_args.runtime_dir is not None or case_args.golden_data is not None):
        case_parser.error("--runtime-dir and --golden-data require --case engram or --case prefetch-sync")

    # Each rank owns one row per bank. Alternating owners exercise remote reads on every rank.
    ids = (torch.arange(T_PAD) + torch.arange(2)[:, None]) % TP_SIZE
    ids = ((ids[..., None] + torch.arange(N_HASH_COLS)) % TP_SIZE).reshape(-1, 1)
    values = torch.arange(1, TP_SIZE + 1)[:, None] * torch.tensor([[1, -1]])
    payload = values[..., None].expand(-1, -1, HEAD_DIM).to(torch.float8_e4m3fn).contiguous().view(torch.uint8)
    scales = torch.tensor([127, 128], dtype=torch.uint8).reshape(1, 2, 1).expand(TP_SIZE, 2, HEAD_DIM // 32).contiguous()

    def projection():
        data = torch.zeros(TP_SIZE, ENGRAM_K, KV_OUT_LOCAL, dtype=torch.float8_e4m3fn)
        columns = torch.arange(KV_OUT).remainder(13).sub(6).reshape(TP_SIZE, KV_OUT_LOCAL)
        for index in range(N_HASH_COLS):
            channel = index * HEAD_DIM + index % (HEAD_DIM // 32) * 32
            data[:, channel] = columns.roll(index, dims=1)
        return data

    def specs():
        codes = 123 + torch.arange(ENGRAM_K // 32).remainder(5)
        codes = codes.view(1, -1, 1).expand(TP_SIZE, -1, KV_OUT_LOCAL).to(torch.uint8)
        packed = pack_mx_b_scale(codes).view(torch.float8_e8m0fnu)
        return operator_specs(engram_test, dict(ids=ids, projection=projection, projection_scale=packed,
                                                gain=torch.rand, hidden=torch.randn))

    if case_args.case in ("all", "engram"):
        run_operator(engram_test, specs, partial(golden_engram_update, payload=payload, scales=scales),
                     rtol=0.008, atol=0.001, window_sources={"payload": list(payload), "scales": list(scales)},
                     prefetch=(list(payload), list(scales)), parser=_engram_parser())
    if case_args.case in ("all", "prefetch-sync"):
        run_operator(engram_prefetch_sync_test, build_prefetch_sync_specs, golden_prefetch_sync,
                     rtol=0, atol=0, parser=_engram_parser(include_prefetch=True))


if __name__ == "__main__":
    validate()
