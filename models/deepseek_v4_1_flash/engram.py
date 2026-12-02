# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
# ci: devices=2
"""V4.1 Engram Host FP8 lookup, dequantization, projection and residual gating."""

import argparse
from contextlib import contextmanager
from tempfile import TemporaryFile

import pypto.language as pl
import pypto.language.distributed as pld
import torch

from config import EP_SIZE, FLASH as M, RANKS_DYN, T_DYN


# Dynamic shape variables.
ENGRAM_LOOKUPS_DYN = pl.dynamic("ENGRAM_LOOKUPS_DYN")
TEST_LOOKUPS_DYN = pl.dynamic("engram_lookups")

# model config
D = M.hidden_size
HC_MULT = M.hc_mult
ENGRAM_HISTORY = M.engram_max_ngram_size - 1
ENGRAM_HEADS = M.engram_n_heads
ENGRAM_PAD_ID = M.engram_pad_token_id
N_HASH_COLS = ENGRAM_HISTORY * ENGRAM_HEADS  # 24
HEAD_DIM = M.engram_head_dim  # 256
ENGRAM_K = N_HASH_COLS * HEAD_DIM  # 6144 flattened lookup width
KV_OUT = (HC_MULT + 1) * D  # 5 * 5120 = 25600
CLAMP = 1e-6
NORM_EPS = M.rms_norm_eps
D_INV = 1.0 / D
DOT_SCALE = D**-0.5

# tiling
MX_GROUP = 32
HEADS_PER_TILE = 4
HEADS_PER_HALF = N_HASH_COLS // 2
LOOKUP_K_TILE = HEADS_PER_TILE * HEAD_DIM
GROUPS_PER_TILE = LOOKUP_K_TILE // MX_GROUP
HALF_K = ENGRAM_K // 2
HALF_GROUPS = HALF_K // MX_GROUP
PROJECTION_K_TILE = 256
PROJECTION_N_TILE = 256
PROJECTION_M80_N_TILE = 512

# Host-window shape.
_shape_parser = argparse.ArgumentParser(add_help=False)
_shape_parser.add_argument("--engram-table-rows", type=int, default=4096)
_shape_options = _shape_parser.parse_known_args()[0]
if _shape_options.engram_table_rows <= 0:
    _shape_parser.error("--engram-table-rows must be positive")
ENGRAM_ROWS = (_shape_options.engram_table_rows + EP_SIZE - 1) // EP_SIZE * EP_SIZE
ENGRAM_SHARD_ROWS = ENGRAM_ROWS // EP_SIZE

# Validation fixture.
TEST_SHARD_ROWS = 64


@pl.jit.inline(auto_scope=False)
def dspark_engram_hash(
    state_tokens: pl.Tensor,
    state_meta: pl.Tensor,
    slot_ids: pl.Tensor,
    active_widths: pl.Tensor,
    engram_token_map: pl.Tensor,
    engram_multipliers: pl.Tensor,
    engram_primes: pl.Tensor,
    engram_offsets: pl.Tensor,
    rows_per_request: pl.constexpr,
    target_rows: pl.constexpr,
    padded_rows: pl.constexpr,
    state_token_width: pl.constexpr,
    state_engram_history_start: pl.constexpr,
):
    """Compute both Engram layers' lookup IDs for target verification rows."""
    # History is newest first in state_meta[slot, state_engram_history_start:+ENGRAM_HISTORY].
    # Negative tokens mark sequence or modality boundaries.
    engram_ids = pl.create_tensor([2 * padded_rows * N_HASH_COLS, 1], dtype=pl.INT32)
    engram_hashes = pl.reshape(engram_ids, [2 * padded_rows, N_HASH_COLS])
    for core in pl.spmd(64, name_hint="dspark_engram_hash"):
        for work in pl.range(core, 2 * padded_rows, 64):
            layer = work // padded_rows
            row = work % padded_rows
            request = row // rows_per_request
            offset = row % rows_per_request
            result = pl.tile.full([1, N_HASH_COLS], dtype=pl.INT32, value=-1)
            if row < target_rows:
                width = pl.read(active_widths, [request])
                if offset < width:
                    slot = pl.read(slot_ids, [request])
                    pad = pl.read(engram_token_map, [ENGRAM_PAD_ID])
                    tokens = pl.load(state_tokens, [slot, 0], [1, 8], [1, state_token_width])
                    rolling = pl.cast(0, pl.INT64)
                    blocked = False
                    for shift in pl.unroll(ENGRAM_HISTORY + 1):
                        raw = pl.cast(-1, pl.INT64)
                        if offset >= shift:
                            raw = pl.tile.read(tokens, [0, offset - shift])
                        else:
                            raw = pl.cast(
                                pl.read(state_meta, [slot, state_engram_history_start + shift - offset - 1]),
                                pl.INT64,
                            )
                        blocked = blocked or raw < 0
                        compressed = pad
                        if not blocked:
                            compressed = pl.read(engram_token_map, [raw])
                        multiplier = pl.read(engram_multipliers, [layer, shift])
                        rolling = rolling ^ (pl.cast(compressed, pl.INT64) * multiplier)
                        if shift > 0:
                            for head in pl.range(ENGRAM_HEADS):
                                column = (shift - 1) * ENGRAM_HEADS + head
                                prime = pl.read(engram_primes, [layer, column])
                                hashed = rolling % pl.cast(prime, pl.INT64)
                                value = pl.cast(hashed, pl.INT32) + pl.read(engram_offsets, [layer, column])
                                pl.tile.write(result, [0, column], value)
            pl.store(result, [work, 0], engram_hashes)
    return engram_ids


@pl.jit.inline(auto_scope=False)
def _engram_gate_masked(
    kv: pl.Tensor,
    weight: pl.Tensor,
    x: pl.Tensor,
    out: pl.Tensor,
    lookup: pl.Tensor[[T_DYN, ENGRAM_K], pl.BF16],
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
    for block in pl.spmd((tokens + 7) // 8, name_hint="engram_restore_masked"):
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
    return out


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
        with pl.spmd(pl.system.available_aiv_count(), name_hint="engram_gate_pairs"):
            engram_gate_pairs(kv, weight_pairs, hidden_pairs, output_rows, tokens)
    else:
        hidden_rows = pl.reshape(x, [pl.tensor.dim(x, 0) * HC_MULT, D])
        with pl.spmd(pl.system.available_aiv_count(), name_hint="engram_gate"):
            engram_gate(kv, weight, hidden_rows, output_rows, tokens)
    return out


@pl.jit.inline(auto_scope=False)
def _encode_panel(
    raw: pl.Tile[[HEADS_PER_TILE, HEAD_DIM], pl.UINT8, pl.Mem.Vec],
    codes: pl.Tile[[HEADS_PER_TILE, MX_GROUP], pl.UINT8, pl.Mem.Vec],
):
    """Decode, round and requantize four table rows in vector registers."""
    signed = pl.reinterpret_view(raw, pl.INT8)
    fp8 = pl.reinterpret_view(signed, pl.FP8E4M3FN)
    values_tile = pl.cast(fp8, pl.BF16)
    inputs = pl.reshape(values_tile, [LOOKUP_K_TILE])
    source_codes = pl.reshape(codes, [HEADS_PER_TILE * MX_GROUP])
    output_words = pl.create_tile([LOOKUP_K_TILE // 4], dtype=pl.UINT32, target_memory=pl.Mem.Vec)
    codes32 = pl.create_tile([GROUPS_PER_TILE], dtype=pl.INT32, target_memory=pl.Mem.Vec)
    scale_words = pl.create_tile([GROUPS_PER_TILE // 4], dtype=pl.UINT32, target_memory=pl.Mem.Vec)
    decoded_tile = pl.create_tile([LOOKUP_K_TILE], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        full = pl.reg.full_mask(lanes=HEAD_DIM)
        groups = pl.reg.full_mask(lanes=HEAD_DIM // MX_GROUP)
        tiny_value = pl.reg.broadcast(0x00400000, lanes=HEAD_DIM // MX_GROUP, dtype=pl.UINT32)
        nan_value = pl.reg.broadcast(0x7FC00000, lanes=HEAD_DIM // MX_GROUP, dtype=pl.UINT32)
        for head in pl.hardware_loop(HEADS_PER_TILE):
            src = pl.reg.load(source_codes, head * MX_GROUP, lanes=HEAD_DIM // MX_GROUP)
            widened = pl.reg.convert(src, dtype=pl.UINT16)
            code = pl.reg.convert(widened, dtype=pl.UINT32)
            bits = pl.reg.shift_lefts(code, 23, groups)
            tiny = pl.reg.compares(code, 0, groups, predicate="eq")
            bits = pl.reg.select(tiny, tiny_value, bits)
            nan = pl.reg.compares(code, 255, groups, predicate="eq")
            bits = pl.reg.select(nan, nan_value, bits)
            factors = pl.reg.interpret_cast(bits, dtype=pl.FP32)
            scales = pl.reg.group_broadcast(factors, lanes=HEAD_DIM)
            loaded = pl.reg.load(inputs, head * HEAD_DIM, lanes=HEAD_DIM)
            values = pl.reg.convert(loaded, dtype=pl.FP32)
            scaled = pl.reg.mul(values, scales, full)
            rounded = pl.reg.convert(scaled, dtype=pl.BF16, rounding="R", saturate=False)
            _rounded = pl.reg.store(decoded_tile, head * HEAD_DIM, rounded)
    with pl.reg_scope():
        quant_full = pl.reg.full_mask(lanes=HEAD_DIM)
        quant_groups = pl.reg.full_mask(lanes=HEAD_DIM // MX_GROUP)
        for quant_head in pl.hardware_loop(HEADS_PER_TILE):
            quant_rounded = pl.reg.load(decoded_tile, quant_head * HEAD_DIM, lanes=HEAD_DIM)
            decoded = pl.reg.convert(quant_rounded, dtype=pl.FP32)
            magnitude = pl.reg.abs(decoded, quant_full)
            maximum = pl.reg.reduce_max(magnitude, quant_full, group_size=MX_GROUP)
            maximum_bits = pl.reg.interpret_cast(maximum, dtype=pl.INT32)
            biased = pl.reg.shift_rights(maximum_bits, 23, quant_groups)
            exponent = pl.reg.adds(biased, -8, quant_groups)
            exponent = pl.reg.maximums(exponent, 0, quant_groups)
            nonzero = pl.reg.minimums(exponent, 1, quant_groups)
            reciprocal = pl.reg.muls(exponent, -1, quant_groups)
            reciprocal = pl.reg.adds(reciprocal, 254, quant_groups)
            reciprocal = pl.reg.mul(reciprocal, nonzero, quant_groups)
            inv_bits = pl.reg.shift_lefts(reciprocal, 23, quant_groups)
            inv = pl.reg.interpret_cast(inv_bits, dtype=pl.FP32)
            expanded = pl.reg.group_broadcast(inv, lanes=HEAD_DIM)
            normalized = pl.reg.mul(decoded, expanded, quant_full)
            clipped = pl.reg.maximums(normalized, -448.0, quant_full)
            clipped = pl.reg.minimums(clipped, 448.0, quant_full)
            data = pl.reg.convert(clipped, dtype=pl.FP8E4M3FN, rounding="R", saturate=False)
            words = pl.reg.interpret_cast(data, dtype=pl.UINT32)
            _output = pl.reg.store(output_words, quant_head * (HEAD_DIM // 4), words)
            _codes = pl.reg.store(codes32, quant_head * (HEAD_DIM // MX_GROUP), exponent)
    with pl.reg_scope():
        code_mask = pl.reg.full_mask(lanes=GROUPS_PER_TILE)
        exponents = pl.reg.load(codes32, 0, lanes=GROUPS_PER_TILE)
        sign = pl.reg.shift_rights(exponents, 7, code_mask)
        offset = pl.reg.muls(sign, 256, code_mask)
        signed_codes = pl.reg.sub(exponents, offset, code_mask)
        narrowed = pl.reg.convert(signed_codes, dtype=pl.INT8, saturate=False)
        packed_codes = pl.reg.interpret_cast(narrowed, dtype=pl.UINT32)
        _scales = pl.reg.store(scale_words, 0, packed_codes)
    signed_out = pl.reinterpret_view(output_words, pl.INT8, shape=[1, LOOKUP_K_TILE])
    packed = pl.reinterpret_view(signed_out, pl.FP8E4M3FN)
    code_bytes = pl.reinterpret_view(scale_words, pl.UINT8, shape=[1, GROUPS_PER_TILE])
    scale_row = pl.reinterpret_view(code_bytes, pl.FP8E8M0)
    return packed, scale_row, decoded_tile


@pl.jit.inline(auto_scope=False)
def engram_vector_panels(
    ids: pl.Tensor,
    table: pld.DistributedTensor,
    table_scales: pld.DistributedTensor,
    payload: pl.Tensor,
    activation_scales: pl.Tensor,
    lookup: pl.Tensor[[T_DYN, ENGRAM_K], pl.BF16],
    save_lookup: pl.constexpr,
    layer: pl.Scalar[pl.INDEX],
    shard_rows: pl.constexpr,
    tokens: pl.Scalar[pl.INDEX],
    padded_rows: pl.Scalar[pl.INDEX],
    phase_heads: pl.constexpr,
    head_offset: pl.constexpr,
    input_row: pl.Scalar[pl.INDEX],
    payload_row: pl.Scalar[pl.INDEX],
    scale_row_offset: pl.Scalar[pl.INDEX],
    vector_worker: pl.Scalar[pl.INDEX],
    vector_workers: pl.Scalar[pl.INDEX],
):
    """Look up, quantize and write the activation panels for a range of rows and heads."""
    rank = pld.rank(pld.get_comm_ctx(table))
    ids_per_layer = pl.tensor.dim(ids, 0) // 2
    first_id = layer * ids_per_layer
    first_table_row = layer * shard_rows
    for work in pl.range(vector_worker, padded_rows * (phase_heads // HEADS_PER_TILE), vector_workers):
        row = work // (phase_heads // HEADS_PER_TILE)
        tile = work % (phase_heads // HEADS_PER_TILE)
        first_head = head_offset + tile * HEADS_PER_TILE
        raw_tile = pl.tile.full([HEADS_PER_TILE, HEAD_DIM], dtype=pl.UINT8, value=0)
        code_tile = pl.tile.full([HEADS_PER_TILE, MX_GROUP], dtype=pl.UINT8, value=0)
        if row < tokens:
            for head in pl.range(HEADS_PER_TILE):
                idx = pl.read(ids, [first_id + (input_row + row) * N_HASH_COLS + first_head + head, 0])
                if idx >= 0:
                    owner = idx // shard_rows
                    source = first_table_row + idx % shard_rows
                    if owner == rank:
                        raw = pl.load(table, [source, 0], [1, HEAD_DIM])
                        scale_bytes = pl.load(table_scales, [source, 0], [1, MX_GROUP], valid_shape=[1, HEAD_DIM // MX_GROUP])
                    else:
                        raw = pld.tile.remote_load(table, peer=owner, offsets=[source, 0], shape=[1, HEAD_DIM])
                        scale_bytes = pld.tile.remote_load(
                            table_scales, peer=owner, offsets=[source, 0], shape=[1, MX_GROUP], valid_shape=[1, HEAD_DIM // MX_GROUP],
                        )
                    raw_tile = pl.tile.assemble(raw_tile, raw, [head, 0])
                    code_tile = pl.tile.assemble(code_tile, scale_bytes, [head, 0])
            packed, scale_row, decoded = _encode_panel(raw_tile, code_tile)
            if save_lookup:
                decoded_row = pl.reshape(decoded, [1, LOOKUP_K_TILE])
                pl.store(decoded_row, [input_row + row, first_head * HEAD_DIM], lookup)
        else:
            zeros = pl.tile.full([1, LOOKUP_K_TILE], dtype=pl.INT8, value=0)
            empty_codes = pl.tile.full([1, GROUPS_PER_TILE], dtype=pl.UINT8, value=0)
            packed = pl.reinterpret_view(zeros, pl.FP8E4M3FN)
            scale_row = pl.reinterpret_view(empty_codes, pl.FP8E8M0)
        col = first_head * HEAD_DIM
        payload = pl.store(packed, [payload_row + row, col], payload)
        activation_scales = pl.store(scale_row, [scale_row_offset + row, tile * GROUPS_PER_TILE], activation_scales)
    return payload, activation_scales


@pl.jit.inline(auto_scope=False)
def engram_mix_cube(
    payload: pl.Tensor,
    scales: pl.Tensor,
    weight: pl.Tensor,
    weight_scale: pl.Tensor,
    kv: pl.Tensor,
    tokens: pl.Scalar[pl.INDEX],
    row_tile: pl.constexpr,
    n_tile: pl.constexpr,
    inner_k: pl.constexpr,
    scale_tile: pl.constexpr,
    a_slots: pl.constexpr,
    a_slot: pl.constexpr,
    sa_slots: pl.constexpr,
    sa_slot: pl.constexpr,
):
    """Consume both vector-published K halves into a single FP32 accumulator per output tile."""
    worker = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    row_tiles = (tokens + row_tile - 1) // row_tile
    col_tiles = KV_OUT // n_tile
    tiles = row_tiles * col_tiles
    activation_scale = pl.tensor.view(scales, [2 * row_tiles * row_tile, HALF_GROUPS], layout=pl.MX_A_ND)
    packed_weight_scale = pl.tensor.view(weight_scale, [ENGRAM_K // 32, KV_OUT], layout=pl.MX_B_NN)

    # Drain the two vector lane notifications before the first activation DMA.
    pl.system.wait_intra_block(10, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)
    pl.system.wait_intra_block(26, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)
    pl.system.barrier(pipe=pl.PipeType.ALL, core_type=pl.KernelType.AIC)
    pl.system.cacheinvalid()
    pl.system.fence()
    for tile in pl.range(worker, tiles, workers):
        m0 = tile // col_tiles * row_tile
        n0 = tile % col_tiles * n_tile
        acc = pl.create_tile([row_tile, n_tile], dtype=pl.FP32, target_memory=pl.Mem.Acc)
        for half in pl.unroll(2):
            if half == 1:
                if tile == worker:
                    pl.system.wait_intra_block(11, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)
                    pl.system.wait_intra_block(27, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)
                    pl.system.barrier(pipe=pl.PipeType.ALL, core_type=pl.KernelType.AIC)
                    pl.system.cacheinvalid()
                    pl.system.fence()
            phase_k = half * HALF_K
            phase_scale = half * HALF_GROUPS
            sa_l1 = pl.load(activation_scale, [half * row_tiles * row_tile + m0, 0], [row_tile, HALF_GROUPS], target_memory=pl.Mem.Mat)
            sb_l1 = pl.load(packed_weight_scale, [phase_scale, n0], [HALF_GROUPS, n_tile], target_memory=pl.Mem.Mat)
            a_even = pl.load(payload, [m0, phase_k], [row_tile, PROJECTION_K_TILE], target_memory=pl.Mem.Mat)
            a_odd = pl.load(payload, [m0, phase_k + PROJECTION_K_TILE], [row_tile, PROJECTION_K_TILE], target_memory=pl.Mem.Mat)
            for k_base in pl.range(0, HALF_K, 2 * PROJECTION_K_TILE):
                for panel in pl.unroll(2):
                    if panel == 0:
                        a_l1 = a_even
                    else:
                        a_l1 = a_odd
                    panel_k = phase_k + k_base + panel * PROJECTION_K_TILE
                    b_l1 = pl.load(weight, [panel_k, n0], [PROJECTION_K_TILE, n_tile], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                    # The A5 scale address is the payload byte address shifted right by four.
                    # Scale slots 0 and 2 match the two payload slots because each scale
                    # tile uses one thirty-second of the corresponding FP8 payload bytes.
                    for local_pair in pl.range(0, PROJECTION_K_TILE, 2 * inner_k):
                        local_k = local_pair
                        local_group_k = k_base + panel * PROJECTION_K_TILE + local_k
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
                            sa_l1, 0, local_group_k // 32, [row_tile, scale_tile], target_memory=pl.Mem.LeftScale,
                        )
                        sb: pl.Tile[[scale_tile, n_tile], pl.FP8E8M0,
                            pl.MemRef("engram_sb_l0", slots=3)[0], pl.Mem.RightScale] = pl.tile.extract(
                            sb_l1, local_group_k // 32, 0, [scale_tile, n_tile], target_memory=pl.Mem.RightScale,
                        )
                        if half == 0 and local_group_k == 0:
                            acc = pl.matmul_mx(a, sa, b, sb)
                        else:
                            acc = pl.matmul_mx_acc(acc, a, sa, b, sb)
                        local_k = local_pair + inner_k
                        local_group_k = k_base + panel * PROJECTION_K_TILE + local_k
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
                            sa_l1, 0, local_group_k // 32, [row_tile, scale_tile], target_memory=pl.Mem.LeftScale,
                        )
                        sb: pl.Tile[[scale_tile, n_tile], pl.FP8E8M0,
                            pl.MemRef("engram_sb_l0", slots=3)[2], pl.Mem.RightScale] = pl.tile.extract(
                            sb_l1, local_group_k // 32, 0, [scale_tile, n_tile], target_memory=pl.Mem.RightScale,
                        )
                        acc = pl.matmul_mx_acc(acc, a, sa, b, sb)
                    next_k = k_base + (panel + 2) * PROJECTION_K_TILE
                    if next_k < HALF_K:
                        if panel == 0:
                            a_even = pl.tile.gather_row(
                                a_even, payload, [0, 0], [m0, phase_k + next_k], [row_tile, PROJECTION_K_TILE],
                            )
                        else:
                            a_odd = pl.tile.gather_row(
                                a_odd, payload, [0, 0], [m0, phase_k + next_k], [row_tile, PROJECTION_K_TILE],
                            )
        valid_acc = pl.set_validshape(acc, pl.min(row_tile, tokens - m0), n_tile)
        kv = pl.store(valid_acc, [m0, n0], kv)
    if worker >= tiles:
        # Even an empty consumer drains its two stage-one mailbox entries.
        pl.system.wait_intra_block(11, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)
        pl.system.wait_intra_block(27, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)
    return kv


@pl.jit.inline(auto_scope=False)
def engram_project_rows(
    payload: pl.Tensor,
    weight: pl.Tensor,
    scales: pl.Tensor,
    weight_scale: pl.Tensor,
    kv: pl.Tensor,
    tokens: pl.Scalar[pl.INDEX],
    row_scratch: pl.Scalar[pl.INDEX],
    row_output: pl.Scalar[pl.INDEX],
    row_tile: pl.constexpr,
    n_tile: pl.constexpr,
    inner_k: pl.constexpr,
    scale_tile: pl.constexpr,
    a_slots: pl.constexpr,
    a_slot: pl.constexpr,
    sa_slots: pl.constexpr,
    sa_slot: pl.constexpr,
):
    """Project from K256 L1 tiles using K64 or K128 Cube slices."""
    scale_groups = ENGRAM_K // 32
    row_tiles = (tokens + row_tile - 1) // row_tile
    col_tiles = KV_OUT // n_tile
    packed_weight_scale = pl.tensor.view(weight_scale, [scale_groups, KV_OUT], layout=pl.MX_B_NN)
    activation_scale = pl.tensor.view(scales, [pl.tensor.dim(scales, 0), scale_groups], layout=pl.MX_A_ND)
    worker = pl.tile.get_block_idx()
    block_num = pl.tile.get_block_num()
    for row in pl.range(row_tiles):
        m0 = row_scratch + row * row_tile
        for col in pl.range(col_tiles):
            if (row * col_tiles + col) % block_num == worker:
                n0 = col * n_tile
                sa_l1 = pl.load(activation_scale, [m0, 0], [row_tile, scale_groups], target_memory=pl.Mem.Mat)
                sb_l1 = pl.load(packed_weight_scale, [0, n0], [scale_groups, n_tile], target_memory=pl.Mem.Mat)
                acc = pl.create_tile([row_tile, n_tile], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                # Load the initial activation panels into L1.
                a_even = pl.load(payload, [m0, 0], [row_tile, PROJECTION_K_TILE], target_memory=pl.Mem.Mat)
                a_odd = pl.load(
                    payload, [m0, PROJECTION_K_TILE], [row_tile, PROJECTION_K_TILE], target_memory=pl.Mem.Mat,
                )
                for k_base in pl.range(0, ENGRAM_K, 2 * PROJECTION_K_TILE):
                    for panel in pl.unroll(2):
                        if panel == 0:
                            a_l1 = a_even
                        else:
                            a_l1 = a_odd
                        panel_k = k_base + panel * PROJECTION_K_TILE
                        b_l1 = pl.load(weight, [panel_k, n0], [PROJECTION_K_TILE, n_tile],
                                       target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                        # The A5 scale address is the payload byte address shifted right by four.
                        # Scale slots 0 and 2 match the two payload slots because each scale
                        # tile uses one thirty-second of the corresponding FP8 payload bytes.
                        for local_pair in pl.range(0, PROJECTION_K_TILE, 2 * inner_k):
                            local_k = local_pair
                            k = k_base + panel * PROJECTION_K_TILE + local_k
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
                            k = k_base + panel * PROJECTION_K_TILE + local_k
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
                        next_k = k_base + (panel + 2) * PROJECTION_K_TILE
                        if next_k < ENGRAM_K:
                            if panel == 0:
                                a_even = pl.tile.gather_row(
                                    a_even, payload, [0, 0], [m0, next_k], [row_tile, PROJECTION_K_TILE],
                                )
                            else:
                                a_odd = pl.tile.gather_row(
                                    a_odd, payload, [0, 0], [m0, next_k], [row_tile, PROJECTION_K_TILE],
                                )
                valid_acc = pl.set_validshape(acc, pl.min(row_tile, tokens - row * row_tile), n_tile)
                kv = pl.store(valid_acc, [row_output + row * row_tile, n0], kv)
    return kv


@pl.jit.inline(auto_scope=False)
def engram_lookup_quant_proj(
    ids: pl.Tensor,
    table: pld.DistributedTensor,
    scales: pld.DistributedTensor,
    layer: pl.Scalar[pl.INDEX],
    shard_rows: pl.constexpr,
    wkv_weight: pl.Tensor,
    wkv_scale: pl.Tensor,
    kv: pl.Tensor,
    lookup: pl.Tensor[[T_DYN, ENGRAM_K], pl.BF16],
    save_lookup: pl.constexpr,
    tokens: pl.Scalar[pl.INDEX],
    row_tile: pl.constexpr,
    n_tile: pl.constexpr,
    inner_k: pl.constexpr,
    scale_tile: pl.constexpr,
    a_slots: pl.constexpr,
    a_slot: pl.constexpr,
    sa_slots: pl.constexpr,
    sa_slot: pl.constexpr,
):
    """Publish quantized lookup panels to the Cube half of the same MIX task."""
    padded_rows = (tokens + row_tile - 1) // row_tile * row_tile
    payload = pl.create_tensor([padded_rows, ENGRAM_K], dtype=pl.FP8E4M3FN)
    # Keep each K half contiguous for the Cube's MX_A_ND scale loads.
    activation_scales = pl.create_tensor([2 * padded_rows, ENGRAM_K // 64], dtype=pl.FP8E8M0)
    with pl.spmd(pl.system.available_cluster_count(), name_hint="engram_lookup_quant_proj", sync_start=True):
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="engram_lookup_quant_proj"):
            worker = pl.tile.get_block_idx()
            workers = pl.tile.get_block_num()
            for lane in pl.split_aiv(2, mode=pl.SplitMode.NONE):
                payload, activation_scales = engram_vector_panels(
                    ids, table, scales, payload, activation_scales, lookup, save_lookup, layer, shard_rows, tokens,
                    padded_rows, HEADS_PER_HALF, 0, 0, 0, 0, worker * 2 + lane, workers * 2,
                )
            # The Cube workers share the activation panels written by all Vector workers.
                pl.system.barrier(pipe=pl.PipeType.ALL, core_type=pl.KernelType.AIV)
                pl.system.cacheinvalid()
                pl.system.fence()
            pl.system.syncall(core_type=pl.KernelType.AIV)
            pl.system.set_intra_block(10, pipe=pl.PipeType.V, core_type=pl.KernelType.AIV)
            for lane in pl.split_aiv(2, mode=pl.SplitMode.NONE):
                payload, activation_scales = engram_vector_panels(
                    ids, table, scales, payload, activation_scales, lookup, save_lookup, layer, shard_rows, tokens,
                    padded_rows, HEADS_PER_HALF, HEADS_PER_HALF, 0, 0, padded_rows, worker * 2 + lane, workers * 2,
                )
                pl.system.barrier(pipe=pl.PipeType.ALL, core_type=pl.KernelType.AIV)
                pl.system.cacheinvalid()
                pl.system.fence()
            pl.system.syncall(core_type=pl.KernelType.AIV)
            pl.system.set_intra_block(11, pipe=pl.PipeType.V, core_type=pl.KernelType.AIV)
            kv = engram_mix_cube(
                payload, activation_scales, wkv_weight, wkv_scale, kv, tokens, row_tile, n_tile,
                inner_k, scale_tile, a_slots, a_slot, sa_slots, sa_slot,
            )
    return kv


@pl.jit.inline(auto_scope=False)
def engram_row_pipeline(
    ids: pl.Tensor,
    table: pld.DistributedTensor,
    scales: pld.DistributedTensor,
    layer: pl.Scalar[pl.INDEX],
    shard_rows: pl.constexpr,
    wkv_weight: pl.Tensor,
    wkv_scale: pl.Tensor,
    kv: pl.Tensor,
    lookup: pl.Tensor[[T_DYN, ENGRAM_K], pl.BF16],
    save_lookup: pl.constexpr,
    tokens: pl.Scalar[pl.INDEX],
    row_tile: pl.constexpr,
    n_tile: pl.constexpr,
    inner_k: pl.constexpr,
    scale_tile: pl.constexpr,
    a_slots: pl.constexpr,
    a_slot: pl.constexpr,
    sa_slots: pl.constexpr,
    sa_slot: pl.constexpr,
):
    """Pipeline token panels through the AIV lookup and AIC projection."""
    first_rows = (tokens + 1) // 2
    second_rows = tokens - first_rows
    padded_rows = (first_rows + row_tile - 1) // row_tile * row_tile
    payload = pl.create_tensor([2 * padded_rows, ENGRAM_K], dtype=pl.FP8E4M3FN)
    activation_scales = pl.create_tensor([2 * padded_rows, ENGRAM_K // 32], dtype=pl.FP8E8M0)
    with pl.spmd(pl.system.available_cluster_count(), name_hint="engram_lookup_quant_proj_rows", sync_start=True):
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="engram_lookup_quant_proj_rows"):
            worker = pl.tile.get_block_idx()
            workers = pl.tile.get_block_num()
            for lane in pl.split_aiv(2, mode=pl.SplitMode.NONE):
                payload, activation_scales = engram_vector_panels(
                    ids, table, scales, payload, activation_scales, lookup, save_lookup, layer, shard_rows, first_rows, padded_rows,
                    N_HASH_COLS, 0, 0, 0, 0, worker * 2 + lane, workers * 2,
                )
                pl.system.barrier(pipe=pl.PipeType.ALL, core_type=pl.KernelType.AIV)
                pl.system.cacheinvalid()
                pl.system.fence()
            pl.system.syncall(core_type=pl.KernelType.AIV)
            pl.system.set_intra_block(10, pipe=pl.PipeType.V, core_type=pl.KernelType.AIV)
            pl.system.wait_intra_block(10, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)
            pl.system.wait_intra_block(26, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)
            pl.system.barrier(pipe=pl.PipeType.ALL, core_type=pl.KernelType.AIC)
            pl.system.cacheinvalid()
            pl.system.fence()
            kv = engram_project_rows(
                payload, wkv_weight, activation_scales, wkv_scale, kv, first_rows, 0, 0,
                row_tile, n_tile, inner_k, scale_tile, a_slots, a_slot, sa_slots, sa_slot,
            )
            for lane in pl.split_aiv(2, mode=pl.SplitMode.NONE):
                payload, activation_scales = engram_vector_panels(
                    ids, table, scales, payload, activation_scales, lookup, save_lookup, layer, shard_rows, second_rows, padded_rows,
                    N_HASH_COLS, 0, first_rows, padded_rows, padded_rows, worker * 2 + lane, workers * 2,
                )
                pl.system.barrier(pipe=pl.PipeType.ALL, core_type=pl.KernelType.AIV)
                pl.system.cacheinvalid()
                pl.system.fence()
            pl.system.syncall(core_type=pl.KernelType.AIV)
            pl.system.set_intra_block(11, pipe=pl.PipeType.V, core_type=pl.KernelType.AIV)
            pl.system.wait_intra_block(11, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)
            pl.system.wait_intra_block(27, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)
            pl.system.barrier(pipe=pl.PipeType.ALL, core_type=pl.KernelType.AIC)
            pl.system.cacheinvalid()
            pl.system.fence()
            kv = engram_project_rows(
                payload, wkv_weight, activation_scales, wkv_scale, kv, second_rows, padded_rows, first_rows,
                row_tile, n_tile, inner_k, scale_tile, a_slots, a_slot, sa_slots, sa_slot,
            )
    return kv


@pl.jit.inline(auto_scope=False)
def engram(
    ids: pl.Tensor,
    table: pld.DistributedTensor,
    scales: pld.DistributedTensor,
    layer: pl.Scalar[pl.INDEX],
    shard_rows: pl.constexpr,
    wkv_weight: pl.Tensor[[ENGRAM_K, KV_OUT], pl.FP8E4M3FN],
    wkv_scale: pl.Tensor[[ENGRAM_K // 32, KV_OUT], pl.FP8E8M0],
    weight: pl.Tensor[[HC_MULT, D], pl.FP32],
    x: pl.Tensor,
    out: pl.Tensor,
    mask_zero_rows: pl.constexpr,
):
    """Look up one layer's host rows, project them, and gate the residual."""
    tokens = pl.tensor.dim(x, 0)
    if tokens > 0:
        kv = pl.create_tensor([tokens, KV_OUT], dtype=pl.BF16)
        if mask_zero_rows:
            # Prefill restores unrounded FP32 residuals for zero BF16 lookup rows.
            lookup = pl.create_tensor([tokens, ENGRAM_K], dtype=pl.BF16)
        else:
            lookup = pl.slice(kv, [tokens, ENGRAM_K], [0, 0])
        if tokens <= 80:
            projected = engram_lookup_quant_proj(
                ids, table, scales, layer, shard_rows, wkv_weight, wkv_scale, kv, lookup, mask_zero_rows, tokens,
                80, PROJECTION_M80_N_TILE, 64, 2, 8, 7, 15, 14,
            )
        elif tokens <= 128:
            projected = engram_lookup_quant_proj(
                ids, table, scales, layer, shard_rows, wkv_weight, wkv_scale, kv, lookup, mask_zero_rows, tokens,
                128, PROJECTION_N_TILE, 128, 4, 2, 1, 3, 2,
            )
        elif tokens <= 256:
            projected = engram_lookup_quant_proj(
                ids, table, scales, layer, shard_rows, wkv_weight, wkv_scale, kv, lookup, mask_zero_rows, tokens,
                256, PROJECTION_N_TILE, 128, 4, 2, 1, 3, 2,
            )
        else:
            projected = engram_row_pipeline(
                ids, table, scales, layer, shard_rows, wkv_weight, wkv_scale, kv, lookup, mask_zero_rows, tokens,
                256, PROJECTION_N_TILE, 128, 4, 2, 1, 3, 2,
            )
        if mask_zero_rows:
            result = _engram_gate_masked(projected, weight, x, out, lookup)
        else:
            result = _engram_gate_unmasked(projected, weight, x, out, tokens)
    else:
        result = out
    return result


@contextmanager
def zero_engram_window_sources(rank_count, shard_rows, *, compile_only=False, scale_key="engram_scales"):
    """Bind a sparse zero-filled payload and scale shard to each smoke rank."""
    if compile_only:
        yield None
        return
    rows = len(M.engram_layer_ids) * shard_rows
    with TemporaryFile() as payload, TemporaryFile() as scales:
        payload.truncate(rows * HEAD_DIM)
        scales.truncate(rows * (HEAD_DIM // 32))
        yield {"engram_payload": [payload] * rank_count, scale_key: [scales] * rank_count}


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


@pl.jit
def l2_engram(
    ids: pl.Tensor[[TEST_LOOKUPS_DYN, 1], pl.INT32],
    table: pld.DistributedTensor[[2 * TEST_SHARD_ROWS, HEAD_DIM], pl.UINT8],
    scales: pld.DistributedTensor[[2 * TEST_SHARD_ROWS, HEAD_DIM // 32], pl.UINT8],
    wkv: pl.Tensor[[ENGRAM_K, KV_OUT], pl.FP8E4M3FN],
    wkv_scale: pl.Tensor[[ENGRAM_K // 32, KV_OUT], pl.FP8E8M0],
    weight: pl.Tensor[[HC_MULT, D], pl.FP32],
    x: pl.Tensor[[2, T_DYN, HC_MULT, D], pl.FP32],
    out: pl.Out[pl.Tensor[[2, T_DYN, HC_MULT, D], pl.FP32]],
):
    """Run both Engram layers through the full device path."""
    for layer in pl.range(2):
        hidden = x[layer]
        output = out[layer]
        engram(ids, table, scales, layer, TEST_SHARD_ROWS, wkv, wkv_scale, weight, hidden, output, False)
    return out


@pl.jit.host
def l3_engram(
    ids: pl.Tensor[[RANKS_DYN, TEST_LOOKUPS_DYN, 1], pl.INT32],
    wkv: pl.Tensor[[ENGRAM_K, KV_OUT], pl.FP8E4M3FN],
    wkv_scale: pl.Tensor[[ENGRAM_K // 32, KV_OUT], pl.FP8E8M0],
    weight: pl.Tensor[[HC_MULT, D], pl.FP32],
    x: pl.Tensor[[RANKS_DYN, 2, T_DYN, HC_MULT, D], pl.FP32],
    out: pl.Out[pl.Tensor[[RANKS_DYN, 2, T_DYN, HC_MULT, D], pl.FP32]],
):
    """Dispatch the full Engram validation on each participating rank."""
    buffer = pld.alloc_window_buffer(
        [2 * TEST_SHARD_ROWS, HEAD_DIM], dtype=pl.UINT8, memory_source="host", init="payload",
    )
    scale_buffer = pld.alloc_window_buffer(
        [2 * TEST_SHARD_ROWS, HEAD_DIM // 32], dtype=pl.UINT8, memory_source="host", init="scales",
    )
    for rank in pl.range(pld.world_size()):
        table = pld.window(buffer, [2 * TEST_SHARD_ROWS, HEAD_DIM], dtype=pl.UINT8)
        scales = pld.window(scale_buffer, [2 * TEST_SHARD_ROWS, HEAD_DIM // 32], dtype=pl.UINT8)
        l2_engram(ids[rank], table, scales, wkv, wkv_scale, weight, x[rank], out[rank], device=rank)


def build_tensor_specs(ranks, tokens):
    """Build the validation tensors and their sharded Host-window payload."""
    from golden import TensorSpec
    from quant import pack_mx_b_scale

    generator = torch.Generator().manual_seed(17)
    ids = build_random_engram_ids(ranks, tokens, max(1, tokens - 1), ranks * TEST_SHARD_ROWS)
    payload_shape = (ranks, 2 * TEST_SHARD_ROWS, HEAD_DIM)
    payload = torch.randint(-16, 17, payload_shape, generator=generator).to(torch.float8_e4m3fn).view(torch.uint8)
    scale_shape = (ranks, 2 * TEST_SHARD_ROWS, HEAD_DIM // 32)
    scales = torch.randint(124, 131, scale_shape, generator=generator, dtype=torch.uint8)
    channels = torch.arange(0, ENGRAM_K, HEAD_DIM)
    # One nonzero weight channel per K panel.
    active_weights = torch.randint(1, 9, (N_HASH_COLS, KV_OUT), generator=generator).float() / 64
    weight_codes = torch.randint(124, 131, (ENGRAM_K // 32, KV_OUT), generator=generator, dtype=torch.uint8)
    packed_scales = pack_mx_b_scale(weight_codes).view(torch.float8_e8m0fnu)

    def init_wkv():
        weights = torch.zeros(ENGRAM_K, KV_OUT, dtype=torch.uint8)
        weights[channels] = active_weights.to(torch.float8_e4m3fn).view(torch.uint8)
        return weights.view(torch.float8_e4m3fn)

    def init_x():
        return torch.randn(ranks, 2, tokens, HC_MULT, D, generator=torch.Generator().manual_seed(9))

    specs = [
        TensorSpec("ids", list(ids.shape), ids.dtype, init_value=ids),
        TensorSpec("wkv", [ENGRAM_K, KV_OUT], torch.float8_e4m3fn, init_value=init_wkv),
        TensorSpec("wkv_scale", list(packed_scales.shape), packed_scales.dtype, init_value=packed_scales),
        TensorSpec("weight", [HC_MULT, D], torch.float32, init_value=1.0),
        TensorSpec("x", [ranks, 2, tokens, HC_MULT, D], torch.float32, init_value=init_x),
        TensorSpec("out", [ranks, 2, tokens, HC_MULT, D], torch.float32),
    ]
    return specs, payload, scales


def golden_engram(tensors, *, payload, scales):
    """Compute the full Engram residual from the same sharded Host table."""
    from gemm import _quantize_mxfp8_activation
    from quant import unpack_mx_b_scale

    hidden = tensors["x"]
    ranks, layers_count, tokens = hidden.shape[:3]
    row_ids = tensors["ids"].reshape(ranks, layers_count, tokens, N_HASH_COLS).long()
    valid = row_ids >= 0
    layers = torch.arange(layers_count).reshape(1, layers_count, 1, 1).expand_as(row_ids)[valid]
    selected = row_ids[valid]
    owner = selected // TEST_SHARD_ROWS
    address = layers * TEST_SHARD_ROWS + selected % TEST_SHARD_ROWS
    rows = payload[owner, address].view(torch.float8_e4m3fn).float()
    codes = scales[owner, address].int() - 127
    lookup = torch.zeros(*row_ids.shape, HEAD_DIM, dtype=torch.bfloat16)
    lookup[valid] = torch.ldexp(rows, codes.repeat_interleave(32, dim=-1)).bfloat16()

    activations, scale_a = _quantize_mxfp8_activation(lookup.flatten(-2), scale_alg=0)
    channels = torch.arange(0, ENGRAM_K, HEAD_DIM)
    groups = channels // 32
    left = activations.float().flatten(-2)[..., channels] * scale_a[..., groups]
    weights = tensors["wkv"].view(torch.uint8)[channels].view(torch.float8_e4m3fn).float()
    scales_b = unpack_mx_b_scale(tensors["wkv_scale"].view(torch.uint8))
    right = torch.ldexp(weights, scales_b[groups].int() - 127)
    kv = (left @ right).bfloat16().float()
    keys = kv[..., :HC_MULT * D].unflatten(-1, (HC_MULT, D))
    value = kv[..., HC_MULT * D:]
    inverse = torch.rsqrt(hidden.square().mean(-1) + NORM_EPS) * torch.rsqrt(keys.square().mean(-1) + NORM_EPS)
    dot = (hidden * tensors["weight"] * keys).sum(-1) * inverse * DOT_SCALE
    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(CLAMP).sqrt(), dot))
    tensors["out"].copy_((hidden + gate.unsqueeze(-1) * value.unsqueeze(-2)).bfloat16().float())


if __name__ == "__main__":
    from functools import partial

    from golden import ratio_allclose, run
    from pypto.ir import DistributedConfig

    parser = argparse.ArgumentParser(description="DeepSeek V4.1 full Engram validation")
    parser.add_argument("-p", "--platform", choices=["a5"], default="a5")
    parser.add_argument("-d", "--device", default="0,1", help="comma-separated IDs for 1, 2, 4, or 8 devices")
    parser.add_argument("--tokens", type=int, help="run one token count per layer and rank")
    parser.add_argument("--runtime-dir", help="reuse a CPU-prebuilt runtime")
    parser.add_argument("--golden-data", help="reuse frozen input/reference tensors")
    parser.add_argument("--save-data", action="store_true")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--enable-chip-swimlane", type=int, nargs="?", const=1, default=0, choices=range(5))
    args = parser.parse_args()

    device_ids = [int(d) for d in args.device.split(",")]
    if len(device_ids) not in (1, 2, 4, 8) or len(set(device_ids)) != len(device_ids):
        parser.error("provide 1, 2, 4, or 8 distinct device IDs")
    if min(device_ids) < 0:
        parser.error("device IDs must be nonnegative")
    if args.tokens is not None and args.tokens <= 0:
        parser.error("--tokens must be positive")

    if args.tokens is not None:
        token_counts = (args.tokens,)
    elif args.runtime_dir or args.golden_data:
        token_counts = (8,)
    else:
        token_counts = (8, 81, 129, 257)
    for tokens in token_counts:
        print(f"[ENGRAM] Validating {tokens} token rows per layer and rank", flush=True)
        specs, payload, scales = build_tensor_specs(len(device_ids), tokens)
        result = run(
            fn=l3_engram,
            specs=specs,
            golden_fn=partial(golden_engram, payload=payload, scales=scales),
            config={
                "backend_type": "a5",
                "execution_mode": False,
                "distributed_config": DistributedConfig(device_ids=device_ids, num_sub_workers=0),
                "enable_chip_swimlane": args.enable_chip_swimlane,
            },
            a5_default_runtime="host_build_graph",
            compile_only=args.compile_only,
            runtime_dir=args.runtime_dir,
            golden_data=args.golden_data,
            save_data=args.save_data,
            window_sources=None if args.compile_only else {
                "payload": list(payload.unbind(0)),
                "scales": list(scales.unbind(0)),
            },
            persistent=True,
            reset_persistent_windows=False,
            compare_fn={"out": ratio_allclose(atol=1e-3, rtol=1e-2)},
        )
        if not result.passed:
            raise SystemExit(result.error or 1)
