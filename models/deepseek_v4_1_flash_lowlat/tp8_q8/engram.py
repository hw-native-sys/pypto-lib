# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""V4.1 Engram FP8 lookup, dequantization, projection and residual gating."""

import pypto.language as pl
import pypto.language.distributed as pld

from ..engram import (
    ENGRAM_K,
    ENGRAM_QUANT_K_TILE,
    ENGRAM_QUANT_M_TILE,
    ENGRAM_QUANT_SCALE_ROW_TILE,
    ENGRAM_QUANT_SCALE_TILE,
    HC_MULT,
    KV_OUT,
    KV_OUT_LOCAL,
    PROJECTION_K_TILE,
    PROJECTION_N_TILE,
    D,
    _engram_gate_masked,
    _engram_gate_unmasked,
    _load_engram_quant_work,
    engram_allgather,
    engram_proj,
)
from . import INCLUDES, KERNELS

SHARDS = 8
COLUMNS = 768
N0 = 48006168
N1 = 48016682
MAP = 129408


@pl.jit.extern(core_type="aiv", source=KERNELS / "engram.cpp", include_dirs=INCLUDES)
def lookup_rows(
    ids: pl.Tensor,
    meta: pl.Tensor,
    hash_params: pl.Tensor,
    e0: pl.Tensor,
    s0: pl.Tensor,
    e1: pl.Tensor,
    s1: pl.Tensor,
    rows: pl.Out[pl.Tensor],
    rank: pl.Scalar[pl.INT32],
): ...


@pl.jit.inline(auto_scope=False)
def fetch_ngrams(
    ids: pl.Tensor,
    meta: pl.Tensor,
    hash_params: pl.Tensor,
    e0: pl.Tensor,
    s0: pl.Tensor,
    e1: pl.Tensor,
    s1: pl.Tensor,
    window: pld.DistributedTensor,
    signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32],
):
    # Each of 32 workers collects three contiguous hash columns. Transfer
    # the two layers in one collective, covering the first 8 active rows.
    local = pl.create_tensor([32, COLUMNS], dtype=pl.BF16)
    with pl.spmd(32, name_hint="lookup_ngrams", allow_early_resolve=True):
        lookup_rows(ids, meta, hash_params, e0, s0, e1, s1, local, rank)
    with pl.spmd(SHARDS, name_hint="lookup_send", allow_early_resolve=True) as published:
        peer = pl.tile.get_block_idx()
        pld.tensor.put(
            dst=window,
            peer=peer,
            src=local,
            dst_offsets=[rank * 32, 0],
            src_offsets=[0, 0],
            shape=[32, COLUMNS],
            chunk_rows=32,
            chunk_cols=COLUMNS,
        )
        pld.system.notify(target=signal, peer=peer, offsets=[rank, 0], value=1, op=pld.NotifyOp.AtomicAdd)
    merged = pl.create_tensor([32, SHARDS * COLUMNS], dtype=pl.BF16)
    banks = pl.tensor.view(window, [SHARDS, 32, COLUMNS])
    with pl.spmd(32, name_hint="lookup_collect", deps=[published]):
        row = pl.tile.get_block_idx()
        for r in pl.range(SHARDS):
            pld.system.wait(signal=signal, offsets=[r, 0], expected=1, cmp=pld.WaitCmp.Ge)
        pieces = pl.load(banks, [0, row, 0], [SHARDS, 1, COLUMNS], target_memory=pl.Mem.Vec)
        pl.store(pl.reshape(pieces, [1, SHARDS * COLUMNS]), [row, 0], merged)
    return merged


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
                [2 * ENGRAM_QUANT_M_TILE, ENGRAM_QUANT_K_TILE],
                dtype=pl.BF16,
                target_memory=pl.Mem.Vec,
            )
            output = pl.create_tile(
                [2 * ENGRAM_QUANT_M_TILE * ENGRAM_QUANT_K_TILE],
                dtype=pl.INT8,
                target_memory=pl.Mem.Vec,
            )
            # The row-major DMA needs 32-byte UB rows for the eight valid scales.
            codes = pl.create_tile(
                [2 * ENGRAM_QUANT_M_TILE * (ENGRAM_QUANT_SCALE_ROW_TILE // 4)],
                dtype=pl.UINT32,
                target_memory=pl.Mem.Vec,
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
                output_words = pl.reinterpret_view(
                    output, pl.UINT32, shape=[2 * ENGRAM_QUANT_M_TILE * ENGRAM_QUANT_K_TILE // 4]
                )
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
                    active_words = pl.reg.compares(
                        lane, ENGRAM_QUANT_SCALE_TILE // 4, scale_mask, predicate="lt"
                    )
                    zero = pl.reg.broadcast(0, lanes=64, dtype=pl.UINT32)
                    for row, (packed_scales,) in pl.hardware_loop(rows, init_values=(zero,)):
                        tile_row = slot_row + row
                        offset = tile_row * ENGRAM_QUANT_K_TILE
                        raw = pl.reg.load(source, offset, lanes=ENGRAM_QUANT_K_TILE)
                        value = pl.reg.convert(raw, dtype=pl.FP32)
                        magnitude = pl.reg.abs(value, full)
                        maximum = pl.reg.reduce_max(magnitude, full, group_size=32)
                        bounded = pl.reg.maximums(maximum, 1.0e-4, groups)
                        scaled_max = pl.reg.muls(bounded, 0.002232142857142857, groups)
                        bits = pl.reg.interpret_cast(scaled_max, dtype=pl.INT32)
                        up_bits = pl.reg.adds(bits, 8388607, groups)
                        exponent = pl.reg.shift_rights(up_bits, 23, groups)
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
                    output_rows,
                    [ENGRAM_QUANT_M_TILE, ENGRAM_QUANT_K_TILE],
                    [slot * ENGRAM_QUANT_M_TILE, 0],
                )
                quantized = pl.reinterpret_view(output_tile, pl.FP8E4M3FN)
                payload = pl.store(quantized, [t0, k0], payload)
                scale_bytes = pl.reinterpret_view(codes, pl.UINT8, shape=[2 * ENGRAM_QUANT_M_TILE, 32])
                scale_tile = pl.tile.slice(
                    scale_bytes, [ENGRAM_QUANT_M_TILE, 32], [slot * ENGRAM_QUANT_M_TILE, 0]
                )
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
def engram(
    source: pl.Tensor[[32, ENGRAM_K], pl.BF16],
    layer: pl.Scalar[pl.INDEX],
    wkv_weight: pl.Tensor[[ENGRAM_K, KV_OUT_LOCAL], pl.FP8E4M3FN],
    wkv_scale: pl.Tensor[[ENGRAM_K // 32, KV_OUT_LOCAL], pl.FP8E8M0],
    weight: pl.Tensor[[HC_MULT, D], pl.FP32],
    x: pl.Tensor,
    out: pl.Tensor,
    window: pld.DistributedTensor,
    signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32],
    ready: pl.Scalar[pl.TASK_ID],
    comm_ready: pl.Scalar[pl.TASK_ID],
    mask_zero_rows: pl.constexpr,
):
    """Look up one layer's rows, gather the projected shards, and gate the residual."""
    lookup = pl.slice(source, [16, ENGRAM_K], [layer * 16, 0])
    tokens = pl.tensor.dim(x, 0)
    if tokens > 0:
        local = pl.create_tensor([tokens, KV_OUT_LOCAL], dtype=pl.BF16)
        if tokens <= 16:
            payload_m16, scales_m16 = engram_quant(lookup, tokens, 16)
            projected = engram_proj(
                payload_m16,
                wkv_weight,
                scales_m16,
                wkv_scale,
                local,
                tokens,
                16,
                PROJECTION_N_TILE,
                256,
                8,
                False,
                2,
                2,
                1,
                3,
                2,
                k_tile=1024,
            )
        elif tokens <= 80:
            payload_m80, scales_m80 = engram_quant(lookup, tokens, 80)
            # Slot 7 puts the second K64 tile beyond 32 KiB. Scale slot 14 matches its address >> 4.
            projected = engram_proj(
                payload_m80,
                wkv_weight,
                scales_m80,
                wkv_scale,
                local,
                tokens,
                80,
                PROJECTION_N_TILE,
                64,
                2,
                False,
                2,
                8,
                7,
                15,
                14,
                k_tile=PROJECTION_K_TILE,
            )
        elif tokens <= 128:
            payload_m128, scales_m128 = engram_quant(lookup, tokens, 128)
            projected = engram_proj(
                payload_m128,
                wkv_weight,
                scales_m128,
                wkv_scale,
                local,
                tokens,
                128,
                PROJECTION_N_TILE,
                128,
                4,
                True,
                4,
                2,
                1,
                3,
                2,
                k_tile=PROJECTION_K_TILE,
            )
        else:
            payload_m256, scales_m256 = engram_quant(lookup, tokens, 256)
            projected = engram_proj(
                payload_m256,
                wkv_weight,
                scales_m256,
                wkv_scale,
                local,
                tokens,
                256,
                PROJECTION_N_TILE,
                128,
                4,
                False,
                2,
                2,
                1,
                3,
                2,
                k_tile=PROJECTION_K_TILE,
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
