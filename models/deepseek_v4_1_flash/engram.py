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
"""V4.1 Engram MXFP8 lookup, projection and residual gating."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
from threading import RLock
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
GATE_STAGES = 3
MX_GROUP = 32
HEADS_PER_TILE = 4
LOOKUP_K_TILE = HEADS_PER_TILE * HEAD_DIM
GROUPS_PER_TILE = LOOKUP_K_TILE // MX_GROUP
MX_ZZ_ROWS = 16
PREFILL_PROJ_TILE = 2048
# Each four-head panel writes one aligned 32-byte block independently.
PANEL_SUMS = 8
ROW_SUMS = N_HASH_COLS // HEADS_PER_TILE * PANEL_SUMS
assert ROW_SUMS <= 64  # The gate reduces one FP32 register per row.
PROJECTION_K_TILE = 256
PIPELINED_N_L1_TILE = 416
PIPELINED_LARGE_N_L1_TILE = 224
PROJ_M_TILE = 256
PROJ_N_TILE = 256
PROJ_N_HALF_TILE = PROJ_N_TILE // 2
PROJ_SCALE_TILE = ENGRAM_K // (2 * MX_GROUP)
PIPELINED_LARGE_M_CUBE_TILE = 128
PIPELINED_K_CUBE_TILE = 128
PIPELINED_N_CUBE_TILE = 224
PIPELINED_N_SECOND_TILE = 192
PIPELINED_SCALE_L1_TILE = PROJECTION_K_TILE // MX_GROUP
PIPELINED_SCALE_CUBE_TILE = PIPELINED_K_CUBE_TILE // MX_GROUP
ENGRAM_WEIGHT_N = (KV_OUT + PIPELINED_N_L1_TILE - 1) // PIPELINED_N_L1_TILE * PIPELINED_N_L1_TILE


def add_engram_arguments(parser, *, table_rows=True):
    if table_rows:
        parser.add_argument("--engram-table-rows", type=int, default=4096, help="embedding rows per Engram group")
    parser.add_argument(
        "--engram-storage", "--engram-lookup", choices=("host", "device"), default="host",
        help="memory backing the Engram lookup windows",
    )
    parser.add_argument("--engram-parallel-size", type=int, default=0, help="Engram group size (0 uses all ranks)")


_shape_parser = argparse.ArgumentParser(add_help=False)
add_engram_arguments(_shape_parser)
_shape_options = _shape_parser.parse_known_args()[0]
if _shape_options.engram_table_rows <= 0:
    _shape_parser.error("--engram-table-rows must be positive")
if _shape_options.engram_parallel_size < 0:
    _shape_parser.error("--engram-parallel-size must be nonnegative")
ENGRAM_STORAGE = _shape_options.engram_storage
ENGRAM_PAYLOAD_INIT = "engram_payload" if ENGRAM_STORAGE == "host" else None
ENGRAM_SCALES_INIT = "engram_scales" if ENGRAM_STORAGE == "host" else None
_ENGRAM_COMPILE_LOCK = RLock()
ENGRAM_PARALLEL_SIZE = _shape_options.engram_parallel_size
ENGRAM_GROUP_SIZE = ENGRAM_PARALLEL_SIZE or EP_SIZE
# With a single remote peer, two-head DMA waves improve combined lookup and projection time.
LOOKUP_STAGES = 1 if ENGRAM_GROUP_SIZE == 2 else 2
ENGRAM_SHARD_ROWS = (_shape_options.engram_table_rows + ENGRAM_GROUP_SIZE - 1) // ENGRAM_GROUP_SIZE
ENGRAM_ROWS = ENGRAM_SHARD_ROWS * ENGRAM_GROUP_SIZE
ENGRAM_PREFILL_GATHERED = os.environ.get("PYPTO_V41_ENGRAM_PREFILL_GATHERED") == "1"
ENGRAM_PREFILL_SLOTS = 2
ENGRAM_PANELS = N_HASH_COLS // HEADS_PER_TILE
ENGRAM_ZZ_PANEL_ROWS = ENGRAM_PANELS * MX_ZZ_ROWS


def validate_engram_group(parser, ranks):
    if ENGRAM_PARALLEL_SIZE and ranks % ENGRAM_PARALLEL_SIZE:
        parser.error("--engram-parallel-size must divide the number of ranks")


@contextmanager
def engram_projection_codegen():
    """Compile the explicitly synchronized projection without PTOAS-inserted events."""
    from pypto.backend import pto_backend

    with _ENGRAM_COMPILE_LOCK:
        compile_pto = pto_backend._run_ptoas

        def compile_with_engram_events(source, output, ptoas_flags=None):
            if Path(source).stem.startswith("engram_mxfp8_project") and ptoas_flags is not None:
                ptoas_flags = [flag for flag in ptoas_flags if flag != "--enable-insert-sync"]
            return compile_pto(source, output, ptoas_flags=ptoas_flags)

        pto_backend._run_ptoas = compile_with_engram_events
        try:
            yield
        finally:
            pto_backend._run_ptoas = compile_pto


def pack_engram_projection(weight, scale):
    """Pack logical [..., K, N] weights and MX_B_NN scales for projection."""
    from quant import pack_mx_b_scale, unpack_mx_b_scale

    # A scale bank can concatenate independent Engram layers along its K-group axis.
    groups = ENGRAM_K // MX_GROUP
    scale_shape = scale.shape
    scale_bytes = scale.contiguous().view(torch.uint8).reshape(*scale_shape[:-2], -1, groups, KV_OUT)
    codes = unpack_mx_b_scale(scale_bytes)
    codes = torch.nn.functional.pad(codes, (0, ENGRAM_WEIGHT_N - KV_OUT), value=127)
    packed_scale = pack_mx_b_scale(codes).reshape(*scale_shape[:-1], ENGRAM_WEIGHT_N)
    rows = weight.contiguous().view(torch.uint8).transpose(-2, -1)
    rows = torch.nn.functional.pad(rows, (0, 0, 0, ENGRAM_WEIGHT_N - KV_OUT))
    packed_weight = rows.contiguous().reshape(*weight.shape[:-2], ENGRAM_K, ENGRAM_WEIGHT_N)
    return packed_weight.view(weight.dtype), packed_scale.view(scale.dtype)


# Validation fixture.
TEST_SHARD_ROWS = 64
TEST_CHANNEL_STEP = HEAD_DIM // 2
TEST_PREFILL_PAD = 7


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
    panel_sums: pl.Tensor[[T_DYN, ROW_SUMS], pl.FP32],
    start: pl.Scalar[pl.INDEX],
    rows: pl.Scalar[pl.INDEX],
):
    """Select the residual in the gate while the original BF16 row is still in UB."""
    tokens = pl.tensor.dim(x, 0)
    output_rows = pl.reshape(out, [tokens * (HC_MULT // 2), 2 * D])
    hidden_pairs = pl.reshape(x, [tokens * (HC_MULT // 2), 2 * D])
    weight_pairs = pl.reshape(weight, [HC_MULT // 2, 2 * D])
    workers = pl.min(rows * (HC_MULT // 2), pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="engram_gate_pairs"):
        output_rows = engram_gate_pairs(kv, weight_pairs, hidden_pairs, output_rows, rows, panel_sums, True, start)
    return out


@pl.jit.inline(auto_scope=False)
def _engram_gate_unmasked(
    kv: pl.Tensor,
    weight: pl.Tensor,
    x: pl.Tensor,
    out: pl.Tensor,
    tokens: pl.Scalar[pl.INDEX],
):
    if tokens >= 256:
        output_pairs = pl.reshape(out, [pl.tensor.dim(out, 0) * (HC_MULT // 2), 2 * D])
        hidden_pairs = pl.reshape(x, [pl.tensor.dim(x, 0) * (HC_MULT // 2), 2 * D])
        weight_pairs = pl.reshape(weight, [HC_MULT // 2, 2 * D])
        with pl.spmd(pl.system.available_aiv_count(), name_hint="engram_gate_pairs"):
            # The unmasked specialization drops the panel-sum argument during inlining.
            output_pairs = engram_gate_pairs(
                kv, weight_pairs, hidden_pairs, output_pairs, tokens, weight_pairs, False, 0,
            )
    else:
        output_rows = pl.reshape(out, [pl.tensor.dim(out, 0) * HC_MULT, D])
        hidden_rows = pl.reshape(x, [pl.tensor.dim(x, 0) * HC_MULT, D])
        with pl.spmd(pl.system.available_aiv_count(), name_hint="engram_gate"):
            engram_gate(kv, weight, hidden_rows, output_rows, tokens)
    return out


@pl.jit.inline(auto_scope=False)
def _panel_abs_sums(
    raw: pl.Tile[[HEADS_PER_TILE, HEAD_DIM], pl.UINT8, pl.Mem.Vec],
    codes: pl.Tile[[HEADS_PER_TILE, MX_GROUP], pl.UINT8, pl.Mem.Vec],
):
    """Reduce magnitudes after BF16 rounding to preserve zero rows even on underflow."""
    signed = pl.reinterpret_view(raw, pl.INT8)
    fp8 = pl.reinterpret_view(signed, pl.FP8E4M3FN)
    # E4M3 values widen exactly in registers. Round only after applying the scale.
    inputs = pl.reshape(fp8, [LOOKUP_K_TILE])
    source_codes = pl.reshape(codes, [HEADS_PER_TILE * MX_GROUP])
    sums = pl.create_tile([PANEL_SUMS], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        full = pl.reg.full_mask(lanes=HEAD_DIM)
        groups = pl.reg.full_mask(lanes=HEAD_DIM // MX_GROUP)
        tiny_value = pl.reg.broadcast(0x00400000, lanes=HEAD_DIM // MX_GROUP, dtype=pl.UINT32)
        nan_value = pl.reg.broadcast(0x7FC00000, lanes=HEAD_DIM // MX_GROUP, dtype=pl.UINT32)
        magnitude = pl.reg.broadcast(0.0, lanes=HEAD_DIM, dtype=pl.FP32)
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
            decoded = pl.reg.convert(rounded, dtype=pl.FP32)
            magnitude = pl.reg.add(magnitude, pl.reg.abs(decoded, full), full)
        partials = pl.reg.reduce_sum(magnitude, full, group_size=HEAD_DIM // PANEL_SUMS, reassoc=True)
        _written = pl.reg.store(sums, 0, partials)
    return sums


@pl.jit.inline(auto_scope=False)
def _pack_table_panel(
    raw: pl.Tile[[HEADS_PER_TILE, HEAD_DIM], pl.UINT8, pl.Mem.Vec],
    codes: pl.Tile[[HEADS_PER_TILE, MX_GROUP], pl.UINT8, pl.Mem.Vec],
):
    """Pack original FP8 table bytes and compact the eight scale bytes per head."""
    signed = pl.reinterpret_view(raw, pl.INT8, shape=[1, LOOKUP_K_TILE])
    payload = pl.reinterpret_view(signed, pl.FP8E4M3FN)
    scale_words = pl.create_tile([GROUPS_PER_TILE // 4], dtype=pl.UINT32, target_memory=pl.Mem.Vec)
    flat_codes = pl.reshape(codes, [HEADS_PER_TILE * MX_GROUP])
    with pl.reg_scope():
        for head in pl.hardware_loop(HEADS_PER_TILE):
            packed = pl.reg.load(flat_codes, head * MX_GROUP, lanes=HEAD_DIM // MX_GROUP)
            words = pl.reg.interpret_cast(packed, dtype=pl.UINT32)
            _scales = pl.reg.store(scale_words, head * (HEAD_DIM // MX_GROUP // 4), words)
    scale_bytes = pl.reinterpret_view(scale_words, pl.UINT8, shape=[1, GROUPS_PER_TILE])
    scale_row = pl.reinterpret_view(scale_bytes, pl.FP8E8M0)
    return payload, scale_row


@pl.jit.inline(auto_scope=False)
def _load_table_head(
    table: pld.DistributedTensor,
    table_scales: pld.DistributedTensor,
    idx: pl.Scalar[pl.INT32],
    rank: pl.Scalar[pl.INDEX],
    shard_rows: pl.constexpr,
    first_table_row: pl.Scalar[pl.INDEX],
):
    """Issue one head's payload and scale DMA reads via unified window addressing."""
    safe_idx = pl.max(idx, 0)
    owner = safe_idx // shard_rows
    if ENGRAM_PARALLEL_SIZE > 0:
        owner = owner + rank // ENGRAM_PARALLEL_SIZE * ENGRAM_PARALLEL_SIZE
    source = first_table_row + safe_idx % shard_rows
    raw = pld.tile.remote_load(table, peer=owner, offsets=[source, 0], shape=[1, HEAD_DIM])
    scale_bytes = pld.tile.remote_load(
        table_scales, peer=owner, offsets=[source, 0], shape=[1, MX_GROUP],
        valid_shape=[1, HEAD_DIM // MX_GROUP],
    )
    return raw, scale_bytes


@pl.jit.inline(auto_scope=False)
def _gather_active_4_heads(
    table: pld.DistributedTensor,
    table_scales: pld.DistributedTensor,
    idx0: pl.Scalar[pl.INT32],
    idx1: pl.Scalar[pl.INT32],
    idx2: pl.Scalar[pl.INT32],
    idx3: pl.Scalar[pl.INT32],
    rank: pl.Scalar[pl.INDEX],
    shard_rows: pl.constexpr,
    first_table_row: pl.Scalar[pl.INDEX],
):
    """Prefetch up to four payloads and their scales ahead of vector assembly."""
    raw_tile = pl.tile.full([HEADS_PER_TILE, HEAD_DIM], dtype=pl.UINT8, value=0)
    code_tile = pl.tile.full([HEADS_PER_TILE, MX_GROUP], dtype=pl.UINT8, value=0)
    r0, c0 = _load_table_head(table, table_scales, idx0, rank, shard_rows, first_table_row)
    r1, c1 = _load_table_head(table, table_scales, idx1, rank, shard_rows, first_table_row)
    if LOOKUP_STAGES == 2:
        r2, c2 = _load_table_head(table, table_scales, idx2, rank, shard_rows, first_table_row)
        r3, c3 = _load_table_head(table, table_scales, idx3, rank, shard_rows, first_table_row)
    if idx0 >= 0:
        raw_tile = pl.tile.assemble(raw_tile, r0, [0, 0])
        code_tile = pl.tile.assemble(code_tile, c0, [0, 0])
    if idx1 >= 0:
        raw_tile = pl.tile.assemble(raw_tile, r1, [1, 0])
        code_tile = pl.tile.assemble(code_tile, c1, [1, 0])
    if LOOKUP_STAGES == 1:
        r2, c2 = _load_table_head(table, table_scales, idx2, rank, shard_rows, first_table_row)
        r3, c3 = _load_table_head(table, table_scales, idx3, rank, shard_rows, first_table_row)
    if idx2 >= 0:
        raw_tile = pl.tile.assemble(raw_tile, r2, [2, 0])
        code_tile = pl.tile.assemble(code_tile, c2, [2, 0])
    if idx3 >= 0:
        raw_tile = pl.tile.assemble(raw_tile, r3, [3, 0])
        code_tile = pl.tile.assemble(code_tile, c3, [3, 0])
    return raw_tile, code_tile


@pl.jit.inline(auto_scope=False)
def engram_vector_panels(
    ids: pl.Tensor,
    table: pld.DistributedTensor,
    table_scales: pld.DistributedTensor,
    payload: pl.Tensor,
    activation_scales: pl.Tensor,
    panel_sums: pl.Tensor,
    mask_zero_rows: pl.constexpr,
    layer: pl.Scalar[pl.INDEX],
    shard_rows: pl.constexpr,
    input_row: pl.Scalar[pl.INDEX],
    tokens: pl.Scalar[pl.INDEX],
    padded_rows: pl.Scalar[pl.INDEX],
    vector_worker: pl.Scalar[pl.INDEX],
    vector_workers: pl.Scalar[pl.INDEX],
    scale_rows: pl.constexpr,
):
    """Gather and pack the MXFP8 panels with peer-aware prefetching."""
    rank = pld.rank(pld.get_comm_ctx(table))
    ids_per_layer = pl.tensor.dim(ids, 0) // 2
    first_id = layer * ids_per_layer
    first_table_row = layer * shard_rows
    tasks = padded_rows // scale_rows * (N_HASH_COLS // HEADS_PER_TILE)
    # Each worker covers every head panel in a full band. Rotate the first
    # panel across workers to distribute the simultaneous reads across ranks.
    panels = N_HASH_COLS // HEADS_PER_TILE
    band_size = vector_workers * panels
    for task in pl.range(vector_worker, tasks, vector_workers):
        band = task // band_size
        if (band + 1) * band_size <= tasks:
            group = band * vector_workers + vector_worker
            tile = (task // vector_workers + vector_worker) % panels
            work = group * panels + tile
        else:
            group = task // panels
            tile = task % panels
            work = task
        first_row = group * scale_rows
        first_head = tile * HEADS_PER_TILE
        col = first_head * HEAD_DIM
        if scale_rows == MX_ZZ_ROWS:
            codes = pl.create_tile([MX_ZZ_ROWS, GROUPS_PER_TILE], dtype=pl.UINT8, target_memory=pl.Mem.Vec)
        for lane in pl.pipeline(scale_rows, stage=LOOKUP_STAGES):
            row = first_row + lane
            if row < tokens:
                base = first_id + (input_row + row) * N_HASH_COLS + first_head
                idx0 = pl.read(ids, [base + 0, 0])
                idx1 = pl.read(ids, [base + 1, 0])
                idx2 = pl.read(ids, [base + 2, 0])
                idx3 = pl.read(ids, [base + 3, 0])
                if idx0 >= 0 or idx1 >= 0 or idx2 >= 0 or idx3 >= 0:
                    raw_tile, code_tile = _gather_active_4_heads(
                        table, table_scales, idx0, idx1, idx2, idx3, rank, shard_rows, first_table_row,
                    )
                    packed, scale_row = _pack_table_panel(raw_tile, code_tile)
                    if mask_zero_rows:
                        sums = pl.reshape(_panel_abs_sums(raw_tile, code_tile), [1, PANEL_SUMS])
                        pl.store(sums, [row, tile * PANEL_SUMS], panel_sums)
                else:
                    zeros_active = pl.tile.full([1, LOOKUP_K_TILE], dtype=pl.INT8, value=0)
                    empty_codes_active = pl.tile.full([1, GROUPS_PER_TILE], dtype=pl.UINT8, value=0)
                    packed = pl.reinterpret_view(zeros_active, pl.FP8E4M3FN)
                    scale_row = pl.reinterpret_view(empty_codes_active, pl.FP8E8M0)
                    if mask_zero_rows:
                        zero_sums = pl.tile.full([1, PANEL_SUMS], dtype=pl.FP32, value=0.0)
                        pl.store(zero_sums, [row, tile * PANEL_SUMS], panel_sums)
            else:
                zeros = pl.tile.full([1, LOOKUP_K_TILE], dtype=pl.INT8, value=0)
                empty_codes = pl.tile.full([1, GROUPS_PER_TILE], dtype=pl.UINT8, value=0)
                packed = pl.reinterpret_view(zeros, pl.FP8E4M3FN)
                scale_row = pl.reinterpret_view(empty_codes, pl.FP8E8M0)
            payload = pl.store(packed, [row, col], payload)
            if scale_rows == MX_ZZ_ROWS:
                raw = pl.reinterpret_view(scale_row, pl.UINT8)
                codes = pl.tile.assemble(codes, raw, [lane, 0])
            else:
                activation_scales = pl.store(scale_row, [work, 0], activation_scales)
        if scale_rows == MX_ZZ_ROWS:
            # Each 32-byte block contains one scale pair across 16 rows.
            pairs = pl.reinterpret_view(codes, pl.UINT16, shape=[MX_ZZ_ROWS, GROUPS_PER_TILE // 2])
            by_group = pl.tile.transpose(pairs, 0, 1)
            raw_zz = pl.reinterpret_view(by_group, pl.UINT8, shape=[GROUPS_PER_TILE // 2, 2 * MX_ZZ_ROWS])
            scale_zz = pl.reinterpret_view(raw_zz, pl.FP8E8M0)
            activation_scales = pl.store(scale_zz, [work * (GROUPS_PER_TILE // 2), 0], activation_scales)
    return payload, activation_scales


@pl.jit.inline(auto_scope=False)
def _gather_k_chunk_panels(
    ids: pl.Tensor,
    table: pld.DistributedTensor,
    table_scales: pld.DistributedTensor,
    payload: pl.Tensor,
    activation_scales: pl.Tensor,
    layer: pl.Scalar[pl.INDEX],
    shard_rows: pl.constexpr,
    tokens: pl.Scalar[pl.INDEX],
    padded_rows: pl.constexpr,
    input_row_offset: pl.Scalar[pl.INDEX],
    payload_row_offset: pl.Scalar[pl.INDEX],
    scale_row_offset: pl.Scalar[pl.INDEX],
    k_chunks: pl.constexpr,
    chunk_idx: pl.Scalar[pl.INDEX],
    vector_worker: pl.Scalar[pl.INDEX],
    vector_workers: pl.Scalar[pl.INDEX],
):
    """Gather one K-chunk (`N_HASH_COLS // k_chunks` heads) with up to four concurrent head reads."""
    rank = pld.rank(pld.get_comm_ctx(table))
    ids_per_layer = pl.tensor.dim(ids, 0) // 2
    first_id = layer * ids_per_layer
    first_table_row = layer * shard_rows
    chunk_heads = N_HASH_COLS // k_chunks
    head_offset = chunk_idx * chunk_heads
    tiles_per_row = chunk_heads // HEADS_PER_TILE
    for work in pl.range(vector_worker, padded_rows * tiles_per_row, vector_workers):
        row = work // tiles_per_row
        tile = work % tiles_per_row
        first_head = head_offset + tile * HEADS_PER_TILE
        col = first_head * HEAD_DIM
        if row < tokens:
            base = first_id + (input_row_offset + row) * N_HASH_COLS + first_head
            idx0 = pl.read(ids, [base + 0, 0])
            idx1 = pl.read(ids, [base + 1, 0])
            idx2 = pl.read(ids, [base + 2, 0])
            idx3 = pl.read(ids, [base + 3, 0])
            if idx0 >= 0 or idx1 >= 0 or idx2 >= 0 or idx3 >= 0:
                raw_tile, code_tile = _gather_active_4_heads(
                    table, table_scales, idx0, idx1, idx2, idx3, rank, shard_rows, first_table_row,
                )
                packed, scale_row = _pack_table_panel(raw_tile, code_tile)
            else:
                zeros_active = pl.tile.full([1, LOOKUP_K_TILE], dtype=pl.INT8, value=0)
                empty_codes_active = pl.tile.full([1, GROUPS_PER_TILE], dtype=pl.UINT8, value=0)
                packed = pl.reinterpret_view(zeros_active, pl.FP8E4M3FN)
                scale_row = pl.reinterpret_view(empty_codes_active, pl.FP8E8M0)
        else:
            zeros = pl.tile.full([1, LOOKUP_K_TILE], dtype=pl.INT8, value=0)
            empty_codes = pl.tile.full([1, GROUPS_PER_TILE], dtype=pl.UINT8, value=0)
            packed = pl.reinterpret_view(zeros, pl.FP8E4M3FN)
            scale_row = pl.reinterpret_view(empty_codes, pl.FP8E8M0)
        payload = pl.store(packed, [payload_row_offset + row, col], payload)
        activation_scales = pl.store(
            scale_row, [scale_row_offset + row, tile * GROUPS_PER_TILE], activation_scales,
        )
    return payload, activation_scales


@pl.jit.incore(level=pl.Level.AIV)
def engram_dual_lookup_aiv(
    ids: pl.Tensor,
    table: pld.DistributedTensor,
    table_scales: pld.DistributedTensor,
    payload_both: pl.InOut[pl.Tensor],
    scales_both: pl.InOut[pl.Tensor],
    tokens: pl.Scalar[pl.INDEX],
    row_offset: pl.Scalar[pl.INDEX],
    shard_rows: pl.constexpr,
    m: pl.constexpr,
    k_chunks: pl.constexpr,
):
    """Gather layer-0 and layer-1 K-chunks into contiguous dual activation buffers."""
    pl.func_attr({"split_aiv": True, "dual_aiv_dispatch": True})
    worker = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    lane = pl.tile.get_subblock_idx()
    vector_worker = worker * 2 + lane
    vector_workers = workers * 2
    for chunk in pl.unroll(k_chunks):
        payload_both, scales_both = _gather_k_chunk_panels(
            ids, table, table_scales, payload_both, scales_both,
            0, shard_rows, tokens, m, row_offset, 0, chunk * m,
            k_chunks, chunk, vector_worker, vector_workers,
        )
        pl.system.syncall(core_type=pl.KernelType.AIV)
        pl.system.set_intra_block(pl.cast(chunk, pl.INT32), pipe=pl.PipeType.MTE3)
    for chunk in pl.unroll(k_chunks):
        payload_both, scales_both = _gather_k_chunk_panels(
            ids, table, table_scales, payload_both, scales_both,
            1, shard_rows, tokens, m, row_offset, m, (k_chunks + chunk) * m,
            k_chunks, chunk, vector_worker, vector_workers,
        )
        pl.system.syncall(core_type=pl.KernelType.AIV)
        pl.system.set_intra_block(pl.cast(k_chunks + chunk, pl.INT32), pipe=pl.PipeType.MTE3)
    return payload_both, scales_both


@pl.jit.incore(level=pl.Level.AIC)
def engram_mxfp8_project_dual_aic(
    a_both: pl.Tensor,
    sa_both: pl.Tensor,
    b: pl.Tensor,
    sb: pl.Tensor,
    out0_t: pl.InOut[pl.Tensor],
    out1_t: pl.InOut[pl.Tensor],
    row_offset: pl.Scalar[pl.INDEX],
    rows: pl.Scalar[pl.INDEX],
    m: pl.constexpr,
    stages: pl.constexpr,
    k_chunks: pl.constexpr,
    weight_slots: pl.constexpr,
):
    """Project both Engram layers in one AIC peer, overlapping layer-1 lookup with layer-0 projection."""
    num_tiles = (KV_OUT + PIPELINED_N_L1_TILE - 1) // PIPELINED_N_L1_TILE
    chunk_k = ENGRAM_K // k_chunks
    chunk_groups = chunk_k // MX_GROUP
    rings_per_chunk = chunk_k // (stages * PROJECTION_K_TILE)
    b_dn = pl.tensor.view(b, [ENGRAM_K, weight_slots * ENGRAM_WEIGHT_N], layout=pl.DN)
    sa_nd = pl.tensor.view(sa_both, [2 * k_chunks * m, chunk_groups], layout=pl.MX_A_ND)
    sb_nn = pl.tensor.view(sb, [ENGRAM_K // 32, weight_slots * ENGRAM_WEIGHT_N], layout=pl.MX_B_NN)
    worker = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    if worker >= num_tiles:
        for flag in pl.unroll(2 * k_chunks):
            pl.system.wait_intra_block(pl.cast(flag, pl.INT32), pipe=pl.PipeType.MTE2)
            pl.system.wait_intra_block(pl.cast(flag + 16, pl.INT32), pipe=pl.PipeType.MTE2)
    for slot_id in pl.range(2):
        a_row_base = slot_id * m
        sa_chunk_base = slot_id * k_chunks
        weight_n_base = slot_id * (weight_slots - 1) * ENGRAM_WEIGHT_N
        for tile in pl.range(worker, num_tiles, workers):
            n0 = tile * PIPELINED_N_L1_TILE
            n_col = weight_n_base + n0
            acc0 = pl.create_tile([m, PIPELINED_N_CUBE_TILE], dtype=pl.FP32, target_memory=pl.Mem.Acc)
            acc1 = pl.create_tile([m, PIPELINED_N_CUBE_TILE], dtype=pl.FP32, target_memory=pl.Mem.Acc)
            for slot in pl.unroll(4):
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, slot)
            for stage in pl.unroll(stages):
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, stage)
            for chunk in pl.unroll(k_chunks):
                if tile == worker:
                    if slot_id == 0:
                        pl.system.wait_intra_block(pl.cast(chunk, pl.INT32), pipe=pl.PipeType.MTE2)
                        pl.system.wait_intra_block(pl.cast(chunk + 16, pl.INT32), pipe=pl.PipeType.MTE2)
                    else:
                        pl.system.wait_intra_block(pl.cast(k_chunks + chunk, pl.INT32), pipe=pl.PipeType.MTE2)
                        pl.system.wait_intra_block(pl.cast(k_chunks + chunk + 16, pl.INT32), pipe=pl.PipeType.MTE2)
                sa_v: pl.Tile[[m, chunk_groups], pl.FP8E8M0,
                    pl.MemRef("sa_l1", slots=k_chunks)[chunk], pl.Mem.Mat] = pl.load(
                    sa_nd, [(sa_chunk_base + chunk) * m, 0], [m, chunk_groups], target_memory=pl.Mem.Mat,
                )
                chunk_k0 = chunk * chunk_k
                for ring in pl.range(rings_per_chunk):
                    for stage in pl.unroll(stages):
                        local_k0 = (ring * stages + stage) * PROJECTION_K_TILE
                        k0 = chunk_k0 + local_k0
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, stage)
                        av: pl.Tile[[m, PROJECTION_K_TILE], pl.FP8E4M3FN,
                            pl.MemRef("a_l1", slots=stages)[stage], pl.Mem.Mat] = pl.load(
                            a_both, [a_row_base, k0], [m, PROJECTION_K_TILE], target_memory=pl.Mem.Mat,
                        )
                        bv: pl.Tile[[PROJECTION_K_TILE, PIPELINED_N_L1_TILE], pl.FP8E4M3FN,
                            pl.MemRef("b_l1", slots=stages)[stage], pl.Mem.Mat] = pl.load(
                            b_dn, [k0, n_col], [PROJECTION_K_TILE, PIPELINED_N_L1_TILE],
                            target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP,
                        )
                        sb_v: pl.Tile[[PIPELINED_SCALE_L1_TILE, PIPELINED_N_L1_TILE], pl.FP8E8M0,
                            pl.MemRef("sb_l1", slots=stages)[stage], pl.Mem.Mat] = pl.load(
                            sb_nn, [k0 // 32, n_col], [PIPELINED_SCALE_L1_TILE, PIPELINED_N_L1_TILE],
                            target_memory=pl.Mem.Mat,
                        )
                        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, stage)
                        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, stage)
                        for inner in pl.unroll(2):
                            k = inner * PIPELINED_K_CUBE_TILE
                            sg = inner * PIPELINED_SCALE_CUBE_TILE
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, inner)
                            ai: pl.Tile[[m, PIPELINED_K_CUBE_TILE], pl.FP8E4M3FN,
                                pl.MemRef("a_l0", slots=2)[inner], pl.Mem.Left] = pl.tile.extract(
                                av, 0, k, [m, PIPELINED_K_CUBE_TILE], target_memory=pl.Mem.Left,
                            )
                            si: pl.Tile[[m, PIPELINED_SCALE_CUBE_TILE], pl.FP8E8M0,
                                pl.MemRef("sa_l0", slots=3)[inner * 2], pl.Mem.LeftScale] = pl.tile.extract(
                                sa_v, 0, local_k0 // 32 + sg, [m, PIPELINED_SCALE_CUBE_TILE],
                                target_memory=pl.Mem.LeftScale,
                            )
                            for half in pl.unroll(2):
                                offset = half * PIPELINED_N_SECOND_TILE
                                event = half + 2
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, event)
                                bi: pl.Tile[[PIPELINED_K_CUBE_TILE, PIPELINED_N_CUBE_TILE], pl.FP8E4M3FN,
                                    pl.MemRef("b_l0", slots=2)[half], pl.Mem.Right] = pl.tile.extract(
                                    bv, k, offset, [PIPELINED_K_CUBE_TILE, PIPELINED_N_CUBE_TILE],
                                    target_memory=pl.Mem.Right,
                                )
                                sc: pl.Tile[[PIPELINED_SCALE_CUBE_TILE, PIPELINED_N_CUBE_TILE], pl.FP8E8M0,
                                    pl.MemRef("sb_l0", slots=3)[half * 2], pl.Mem.RightScale] = pl.tile.extract(
                                    sb_v, sg, offset, [PIPELINED_SCALE_CUBE_TILE, PIPELINED_N_CUBE_TILE],
                                    target_memory=pl.Mem.RightScale,
                                )
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, event)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, event)
                                if half == 0:
                                    if k0 == 0 and inner == 0:
                                        acc0 = pl.matmul_mx(ai, si, bi, sc)
                                    else:
                                        acc0 = pl.matmul_mx_acc(acc0, ai, si, bi, sc)
                                else:
                                    if k0 == 0 and inner == 0:
                                        acc1 = pl.matmul_mx(ai, si, bi, sc)
                                    else:
                                        acc1 = pl.matmul_mx_acc(acc1, ai, si, bi, sc)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, event)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, inner)
                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, stage)
            for stage in pl.unroll(stages):
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, stage)
            for slot in pl.unroll(4):
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, slot)
            pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 0)
            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 0)
            out0_tile = pl.set_validshape(acc0, rows, PIPELINED_N_SECOND_TILE)
            if slot_id == 0:
                out0_t = pl.store(out0_tile, [row_offset, n0], out0_t)
                if tile == num_tiles - 1:
                    tail = KV_OUT % PIPELINED_N_L1_TILE - PIPELINED_N_SECOND_TILE
                    out1_tile = pl.set_validshape(acc1, rows, tail)
                    out0_t = pl.store(out1_tile, [row_offset, KV_OUT - tail], out0_t)
                else:
                    full_out1 = pl.set_validshape(acc1, rows, PIPELINED_N_CUBE_TILE)
                    out0_t = pl.store(full_out1, [row_offset, n0 + PIPELINED_N_SECOND_TILE], out0_t)
            else:
                out1_t = pl.store(out0_tile, [row_offset, n0], out1_t)
                if tile == num_tiles - 1:
                    tail = KV_OUT % PIPELINED_N_L1_TILE - PIPELINED_N_SECOND_TILE
                    out1_tile = pl.set_validshape(acc1, rows, tail)
                    out1_t = pl.store(out1_tile, [row_offset, KV_OUT - tail], out1_t)
                else:
                    full_out1 = pl.set_validshape(acc1, rows, PIPELINED_N_CUBE_TILE)
                    out1_t = pl.store(full_out1, [row_offset, n0 + PIPELINED_N_SECOND_TILE], out1_t)
            pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 0)
            pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 0)
    pl.system.barrier(pipe=pl.PipeType.ALL)
    return out0_t, out1_t


@pl.jit.incore(level=pl.Level.AIC)
def engram_mxfp8_project_large_dual_aic(
    a_both: pl.Tensor,
    sa_both: pl.Tensor,
    b: pl.Tensor,
    sb: pl.Tensor,
    out0_t: pl.InOut[pl.Tensor],
    out1_t: pl.InOut[pl.Tensor],
    row_offset: pl.Scalar[pl.INDEX],
    rows: pl.Scalar[pl.INDEX],
    m: pl.constexpr,
    stages: pl.constexpr,
    k_chunks: pl.constexpr,
    weight_slots: pl.constexpr,
):
    """Project both Engram layers for large M (256) in one AIC peer."""
    num_tiles = (KV_OUT + PIPELINED_LARGE_N_L1_TILE - 1) // PIPELINED_LARGE_N_L1_TILE
    chunk_k = ENGRAM_K // k_chunks
    chunk_groups = chunk_k // MX_GROUP
    rings_per_chunk = chunk_k // (stages * PROJECTION_K_TILE)
    b_dn = pl.tensor.view(b, [ENGRAM_K, weight_slots * ENGRAM_WEIGHT_N], layout=pl.DN)
    sa_nd = pl.tensor.view(sa_both, [2 * k_chunks * m, chunk_groups], layout=pl.MX_A_ND)
    sb_nn = pl.tensor.view(sb, [ENGRAM_K // 32, weight_slots * ENGRAM_WEIGHT_N], layout=pl.MX_B_NN)
    worker = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    if worker >= num_tiles:
        for flag in pl.unroll(2 * k_chunks):
            pl.system.wait_intra_block(pl.cast(flag, pl.INT32), pipe=pl.PipeType.MTE2)
            pl.system.wait_intra_block(pl.cast(flag + 16, pl.INT32), pipe=pl.PipeType.MTE2)
    for slot_id in pl.range(2):
        a_row_base = slot_id * m
        sa_chunk_base = slot_id * k_chunks
        weight_n_base = slot_id * (weight_slots - 1) * ENGRAM_WEIGHT_N
        for tile in pl.range(worker, num_tiles, workers):
            n0 = tile * PIPELINED_LARGE_N_L1_TILE
            n_col = weight_n_base + n0
            acc0 = pl.create_tile([PIPELINED_LARGE_M_CUBE_TILE, PIPELINED_N_CUBE_TILE], dtype=pl.FP32, target_memory=pl.Mem.Acc)
            acc1 = pl.create_tile([PIPELINED_LARGE_M_CUBE_TILE, PIPELINED_N_CUBE_TILE], dtype=pl.FP32, target_memory=pl.Mem.Acc)
            for slot in pl.unroll(4):
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, slot)
            for stage in pl.unroll(stages):
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, stage)
            for chunk in pl.unroll(k_chunks):
                if tile == worker:
                    if slot_id == 0:
                        pl.system.wait_intra_block(pl.cast(chunk, pl.INT32), pipe=pl.PipeType.MTE2)
                        pl.system.wait_intra_block(pl.cast(chunk + 16, pl.INT32), pipe=pl.PipeType.MTE2)
                    else:
                        pl.system.wait_intra_block(pl.cast(k_chunks + chunk, pl.INT32), pipe=pl.PipeType.MTE2)
                        pl.system.wait_intra_block(pl.cast(k_chunks + chunk + 16, pl.INT32), pipe=pl.PipeType.MTE2)
                sa_v: pl.Tile[[m, chunk_groups], pl.FP8E8M0,
                    pl.MemRef("sa_l1", slots=k_chunks)[chunk], pl.Mem.Mat] = pl.load(
                    sa_nd, [(sa_chunk_base + chunk) * m, 0], [m, chunk_groups], target_memory=pl.Mem.Mat,
                )
                chunk_k0 = chunk * chunk_k
                for ring in pl.range(rings_per_chunk):
                    for stage in pl.unroll(stages):
                        local_k0 = (ring * stages + stage) * PROJECTION_K_TILE
                        k0 = chunk_k0 + local_k0
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, stage)
                        av: pl.Tile[[m, PROJECTION_K_TILE], pl.FP8E4M3FN,
                            pl.MemRef("a_l1", slots=stages)[stage], pl.Mem.Mat] = pl.load(
                            a_both, [a_row_base, k0], [m, PROJECTION_K_TILE], target_memory=pl.Mem.Mat,
                        )
                        bv: pl.Tile[[PROJECTION_K_TILE, PIPELINED_LARGE_N_L1_TILE], pl.FP8E4M3FN,
                            pl.MemRef("b_l1", slots=stages)[stage], pl.Mem.Mat] = pl.load(
                            b_dn, [k0, n_col], [PROJECTION_K_TILE, PIPELINED_LARGE_N_L1_TILE],
                            target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP,
                        )
                        sb_v: pl.Tile[[PIPELINED_SCALE_L1_TILE, PIPELINED_LARGE_N_L1_TILE], pl.FP8E8M0,
                            pl.MemRef("sb_l1", slots=stages)[stage], pl.Mem.Mat] = pl.load(
                            sb_nn, [k0 // 32, n_col], [PIPELINED_SCALE_L1_TILE, PIPELINED_LARGE_N_L1_TILE],
                            target_memory=pl.Mem.Mat,
                        )
                        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, stage)
                        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, stage)
                        for inner in pl.unroll(2):
                            k = inner * PIPELINED_K_CUBE_TILE
                            sg = inner * PIPELINED_SCALE_CUBE_TILE
                            weight_event = inner + 2
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, weight_event)
                            bi: pl.Tile[[PIPELINED_K_CUBE_TILE, PIPELINED_N_CUBE_TILE], pl.FP8E4M3FN,
                                pl.MemRef("b_l0", slots=2)[inner], pl.Mem.Right] = pl.tile.extract(
                                bv, k, 0, [PIPELINED_K_CUBE_TILE, PIPELINED_N_CUBE_TILE], target_memory=pl.Mem.Right,
                            )
                            sc: pl.Tile[[PIPELINED_SCALE_CUBE_TILE, PIPELINED_N_CUBE_TILE], pl.FP8E8M0,
                                pl.MemRef("sb_l0", slots=3)[inner * 2], pl.Mem.RightScale] = pl.tile.extract(
                                sb_v, sg, 0, [PIPELINED_SCALE_CUBE_TILE, PIPELINED_N_CUBE_TILE],
                                target_memory=pl.Mem.RightScale,
                            )
                            for half in pl.unroll(2):
                                row = half * PIPELINED_LARGE_M_CUBE_TILE
                                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, half)
                                ai: pl.Tile[[PIPELINED_LARGE_M_CUBE_TILE, PIPELINED_K_CUBE_TILE], pl.FP8E4M3FN,
                                    pl.MemRef("a_l0", slots=2)[half], pl.Mem.Left] = pl.tile.extract(
                                    av, row, k, [PIPELINED_LARGE_M_CUBE_TILE, PIPELINED_K_CUBE_TILE],
                                    target_memory=pl.Mem.Left,
                                )
                                si: pl.Tile[[PIPELINED_LARGE_M_CUBE_TILE, PIPELINED_SCALE_CUBE_TILE], pl.FP8E8M0,
                                    pl.MemRef("sa_l0", slots=3)[half * 2], pl.Mem.LeftScale] = pl.tile.extract(
                                    sa_v, row, local_k0 // 32 + sg,
                                    [PIPELINED_LARGE_M_CUBE_TILE, PIPELINED_SCALE_CUBE_TILE],
                                    target_memory=pl.Mem.LeftScale,
                                )
                                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, half)
                                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, half)
                                if half == 0:
                                    if k0 == 0 and inner == 0:
                                        acc0 = pl.matmul_mx(ai, si, bi, sc)
                                    else:
                                        acc0 = pl.matmul_mx_acc(acc0, ai, si, bi, sc)
                                else:
                                    if k0 == 0 and inner == 0:
                                        acc1 = pl.matmul_mx(ai, si, bi, sc)
                                    else:
                                        acc1 = pl.matmul_mx_acc(acc1, ai, si, bi, sc)
                                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, half)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, weight_event)
                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, stage)
            for stage in pl.unroll(stages):
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, stage)
            for slot in pl.unroll(4):
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, slot)
            pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 0)
            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 0)
            first_rows = pl.min(PIPELINED_LARGE_M_CUBE_TILE, rows)
            if slot_id == 0:
                if tile == num_tiles - 1:
                    tail = KV_OUT % PIPELINED_LARGE_N_L1_TILE
                    out0_tile = pl.set_validshape(acc0, first_rows, tail)
                    out0_t = pl.store(out0_tile, [row_offset, KV_OUT - tail], out0_t)
                    if rows > PIPELINED_LARGE_M_CUBE_TILE:
                        out1_tile = pl.set_validshape(acc1, rows - PIPELINED_LARGE_M_CUBE_TILE, tail)
                        out0_t = pl.store(out1_tile, [row_offset + PIPELINED_LARGE_M_CUBE_TILE, KV_OUT - tail], out0_t)
                else:
                    full_out0 = pl.set_validshape(acc0, first_rows, PIPELINED_N_CUBE_TILE)
                    out0_t = pl.store(full_out0, [row_offset, n0], out0_t)
                    if rows > PIPELINED_LARGE_M_CUBE_TILE:
                        full_out1 = pl.set_validshape(acc1, rows - PIPELINED_LARGE_M_CUBE_TILE, PIPELINED_N_CUBE_TILE)
                        out0_t = pl.store(full_out1, [row_offset + PIPELINED_LARGE_M_CUBE_TILE, n0], out0_t)
            else:
                if tile == num_tiles - 1:
                    tail = KV_OUT % PIPELINED_LARGE_N_L1_TILE
                    out0_tile = pl.set_validshape(acc0, first_rows, tail)
                    out1_t = pl.store(out0_tile, [row_offset, KV_OUT - tail], out1_t)
                    if rows > PIPELINED_LARGE_M_CUBE_TILE:
                        out1_tile = pl.set_validshape(acc1, rows - PIPELINED_LARGE_M_CUBE_TILE, tail)
                        out1_t = pl.store(out1_tile, [row_offset + PIPELINED_LARGE_M_CUBE_TILE, KV_OUT - tail], out1_t)
                else:
                    full_out0 = pl.set_validshape(acc0, first_rows, PIPELINED_N_CUBE_TILE)
                    out1_t = pl.store(full_out0, [row_offset, n0], out1_t)
                    if rows > PIPELINED_LARGE_M_CUBE_TILE:
                        full_out1 = pl.set_validshape(acc1, rows - PIPELINED_LARGE_M_CUBE_TILE, PIPELINED_N_CUBE_TILE)
                        out1_t = pl.store(full_out1, [row_offset + PIPELINED_LARGE_M_CUBE_TILE, n0], out1_t)
            pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 0)
            pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 0)
    pl.system.barrier(pipe=pl.PipeType.ALL)
    return out0_t, out1_t


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def engram_dual_mix_group(
    ids: pl.Tensor,
    table: pld.DistributedTensor,
    table_scales: pld.DistributedTensor,
    wkv: pl.Tensor,
    wkv_scale: pl.Tensor,
    payload_both: pl.InOut[pl.Tensor],
    scales_both: pl.InOut[pl.Tensor],
    kv0: pl.InOut[pl.Tensor],
    kv1: pl.InOut[pl.Tensor],
    row_offset: pl.Scalar[pl.INDEX],
    rows: pl.Scalar[pl.INDEX],
    shard_rows: pl.constexpr,
    m: pl.constexpr,
    stages: pl.constexpr,
    k_chunks: pl.constexpr,
    weight_slots: pl.constexpr,
):
    """Run both Engram layers' lookup and projection in one fused MIX core group."""
    payload_both, scales_both = engram_dual_lookup_aiv(
        ids, table, table_scales, payload_both, scales_both,
        rows, row_offset, shard_rows, m, k_chunks,
    )
    kv0, kv1 = engram_mxfp8_project_dual_aic(
        payload_both, scales_both, wkv, wkv_scale, kv0, kv1,
        row_offset, rows, m, stages, k_chunks, weight_slots,
    )
    return payload_both, scales_both, kv0, kv1


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def engram_dual_mix_large_group(
    ids: pl.Tensor,
    table: pld.DistributedTensor,
    table_scales: pld.DistributedTensor,
    wkv: pl.Tensor,
    wkv_scale: pl.Tensor,
    payload_both: pl.InOut[pl.Tensor],
    scales_both: pl.InOut[pl.Tensor],
    kv0: pl.InOut[pl.Tensor],
    kv1: pl.InOut[pl.Tensor],
    row_offset: pl.Scalar[pl.INDEX],
    rows: pl.Scalar[pl.INDEX],
    shard_rows: pl.constexpr,
    m: pl.constexpr,
    stages: pl.constexpr,
    k_chunks: pl.constexpr,
    weight_slots: pl.constexpr,
):
    """Run both Engram layers' lookup and large-M projection in one fused MIX core group."""
    payload_both, scales_both = engram_dual_lookup_aiv(
        ids, table, table_scales, payload_both, scales_both,
        rows, row_offset, shard_rows, m, k_chunks,
    )
    kv0, kv1 = engram_mxfp8_project_large_dual_aic(
        payload_both, scales_both, wkv, wkv_scale, kv0, kv1,
        row_offset, rows, m, stages, k_chunks, weight_slots,
    )
    return payload_both, scales_both, kv0, kv1


@pl.jit.incore(level=pl.Level.AIV)
def engram_dual_lookup_asym_aiv(
    ids: pl.Tensor,
    table: pld.DistributedTensor,
    table_scales: pld.DistributedTensor,
    payload_both: pl.InOut[pl.Tensor],
    scales_l0: pl.InOut[pl.Tensor],
    scales_l1: pl.InOut[pl.Tensor],
    tokens: pl.Scalar[pl.INDEX],
    row_offset: pl.Scalar[pl.INDEX],
    shard_rows: pl.constexpr,
    m: pl.constexpr,
    k_chunks_l0: pl.constexpr,
    k_chunks_l1: pl.constexpr,
):
    """Gather layer-0 (k_chunks_l0) and layer-1 (k_chunks_l1) K-chunks cleanly via syncall + set_intra_block."""
    pl.func_attr({"split_aiv": True, "dual_aiv_dispatch": True})
    worker = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    lane = pl.tile.get_subblock_idx()
    vector_worker = worker * 2 + lane
    vector_workers = workers * 2
    for chunk in pl.unroll(k_chunks_l0):
        payload_both, scales_l0 = _gather_k_chunk_panels(
            ids, table, table_scales, payload_both, scales_l0,
            0, shard_rows, tokens, m, row_offset, 0, chunk * m,
            k_chunks_l0, chunk, vector_worker, vector_workers,
        )
        pl.system.syncall(core_type=pl.KernelType.AIV)
        pl.system.set_intra_block(pl.cast(chunk, pl.INT32), pipe=pl.PipeType.MTE3)
    for chunk in pl.unroll(k_chunks_l1):
        payload_both, scales_l1 = _gather_k_chunk_panels(
            ids, table, table_scales, payload_both, scales_l1,
            1, shard_rows, tokens, m, row_offset, m, chunk * m,
            k_chunks_l1, chunk, vector_worker, vector_workers,
        )
        pl.system.syncall(core_type=pl.KernelType.AIV)
        pl.system.set_intra_block(pl.cast(k_chunks_l0 + chunk, pl.INT32), pipe=pl.PipeType.MTE3)
    return payload_both, scales_l0, scales_l1


@pl.jit.incore(level=pl.Level.AIC)
def engram_mxfp8_project_dual_chunk_outer_aic(
    a_both: pl.Tensor,
    sa_l0: pl.Tensor,
    sa_l1: pl.Tensor,
    b: pl.Tensor,
    sb: pl.Tensor,
    out0_t: pl.InOut[pl.Tensor],
    out1_t: pl.InOut[pl.Tensor],
    row_offset: pl.Scalar[pl.INDEX],
    rows: pl.Scalar[pl.INDEX],
    m: pl.constexpr,
    stages: pl.constexpr,
    k_chunks_l0: pl.constexpr,
    k_chunks_l1: pl.constexpr,
    weight_slots: pl.constexpr,
):
    """Chunk-outer dual-N-tile L0C projection for m <= 64 (holds 2 N-tiles in L0C across K-chunks, zero partials)."""
    num_tiles = (KV_OUT + PIPELINED_N_L1_TILE - 1) // PIPELINED_N_L1_TILE
    tail = KV_OUT % PIPELINED_N_L1_TILE - PIPELINED_N_SECOND_TILE
    chunk_k0 = ENGRAM_K // k_chunks_l0
    chunk_g0 = chunk_k0 // MX_GROUP
    rings_l0 = chunk_k0 // (stages * PROJECTION_K_TILE)
    chunk_k1 = ENGRAM_K // k_chunks_l1
    chunk_g1 = chunk_k1 // MX_GROUP
    rings_l1 = chunk_k1 // (stages * PROJECTION_K_TILE)
    b_dn = pl.tensor.view(b, [ENGRAM_K, weight_slots * ENGRAM_WEIGHT_N], layout=pl.DN)
    sa0_nd = pl.tensor.view(sa_l0, [k_chunks_l0 * m, chunk_g0], layout=pl.MX_A_ND)
    sa1_nd = pl.tensor.view(sa_l1, [k_chunks_l1 * m, chunk_g1], layout=pl.MX_A_ND)
    sb_nn = pl.tensor.view(sb, [ENGRAM_K // 32, weight_slots * ENGRAM_WEIGHT_N], layout=pl.MX_B_NN)
    worker = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    tile0 = worker
    tile1 = worker + workers
    n0_0 = tile0 * PIPELINED_N_L1_TILE
    n0_1 = tile1 * PIPELINED_N_L1_TILE

    acc0_0 = pl.create_tile([m, PIPELINED_N_CUBE_TILE], dtype=pl.FP32, target_memory=pl.Mem.Acc)
    acc0_1 = pl.create_tile([m, PIPELINED_N_CUBE_TILE], dtype=pl.FP32, target_memory=pl.Mem.Acc)
    acc1_0 = pl.create_tile([m, PIPELINED_N_CUBE_TILE], dtype=pl.FP32, target_memory=pl.Mem.Acc)
    acc1_1 = pl.create_tile([m, PIPELINED_N_CUBE_TILE], dtype=pl.FP32, target_memory=pl.Mem.Acc)
    for slot in pl.unroll(4):
        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, slot)
    for stage in pl.unroll(stages):
        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, stage)

    # Layer 0: chunk-outer dual-N-tile L0C
    for chunk in pl.unroll(k_chunks_l0):
        pl.system.wait_intra_block(pl.cast(chunk, pl.INT32), pipe=pl.PipeType.MTE2)
        pl.system.wait_intra_block(pl.cast(chunk + 16, pl.INT32), pipe=pl.PipeType.MTE2)
        sa_v: pl.Tile[[m, chunk_g0], pl.FP8E8M0,
            pl.MemRef("sa_l0_l1", slots=k_chunks_l0)[chunk], pl.Mem.Mat] = pl.load(
            sa0_nd, [chunk * m, 0], [m, chunk_g0], target_memory=pl.Mem.Mat,
        )
        base_k = chunk * chunk_k0
        if tile0 < num_tiles:
            for ring in pl.range(rings_l0):
                for stage in pl.unroll(stages):
                    local_k0 = (ring * stages + stage) * PROJECTION_K_TILE
                    k0 = base_k + local_k0
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, stage)
                    av: pl.Tile[[m, PROJECTION_K_TILE], pl.FP8E4M3FN,
                        pl.MemRef("a_l1", slots=stages)[stage], pl.Mem.Mat] = pl.load(
                        a_both, [0, k0], [m, PROJECTION_K_TILE], target_memory=pl.Mem.Mat,
                    )
                    bv: pl.Tile[[PROJECTION_K_TILE, PIPELINED_N_L1_TILE], pl.FP8E4M3FN,
                        pl.MemRef("b_l1", slots=stages)[stage], pl.Mem.Mat] = pl.load(
                        b_dn, [k0, n0_0], [PROJECTION_K_TILE, PIPELINED_N_L1_TILE],
                        target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP,
                    )
                    sb_v: pl.Tile[[PIPELINED_SCALE_L1_TILE, PIPELINED_N_L1_TILE], pl.FP8E8M0,
                        pl.MemRef("sb_l1", slots=stages)[stage], pl.Mem.Mat] = pl.load(
                        sb_nn, [k0 // 32, n0_0], [PIPELINED_SCALE_L1_TILE, PIPELINED_N_L1_TILE],
                        target_memory=pl.Mem.Mat,
                    )
                    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, stage)
                    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, stage)
                    for inner in pl.unroll(2):
                        k = inner * PIPELINED_K_CUBE_TILE
                        sg = inner * PIPELINED_SCALE_CUBE_TILE
                        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, inner)
                        ai: pl.Tile[[m, PIPELINED_K_CUBE_TILE], pl.FP8E4M3FN,
                            pl.MemRef("a_l0", slots=2)[inner], pl.Mem.Left] = pl.tile.extract(
                            av, 0, k, [m, PIPELINED_K_CUBE_TILE], target_memory=pl.Mem.Left,
                        )
                        si: pl.Tile[[m, PIPELINED_SCALE_CUBE_TILE], pl.FP8E8M0,
                            pl.MemRef("sa_l0", slots=3)[inner * 2], pl.Mem.LeftScale] = pl.tile.extract(
                            sa_v, 0, local_k0 // 32 + sg, [m, PIPELINED_SCALE_CUBE_TILE],
                            target_memory=pl.Mem.LeftScale,
                        )
                        for half in pl.unroll(2):
                            offset = half * PIPELINED_N_SECOND_TILE
                            event = half + 2
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, event)
                            bi: pl.Tile[[PIPELINED_K_CUBE_TILE, PIPELINED_N_CUBE_TILE], pl.FP8E4M3FN,
                                pl.MemRef("b_l0", slots=2)[half], pl.Mem.Right] = pl.tile.extract(
                                bv, k, offset, [PIPELINED_K_CUBE_TILE, PIPELINED_N_CUBE_TILE],
                                target_memory=pl.Mem.Right,
                            )
                            sc: pl.Tile[[PIPELINED_SCALE_CUBE_TILE, PIPELINED_N_CUBE_TILE], pl.FP8E8M0,
                                pl.MemRef("sb_l0", slots=3)[half * 2], pl.Mem.RightScale] = pl.tile.extract(
                                sb_v, sg, offset, [PIPELINED_SCALE_CUBE_TILE, PIPELINED_N_CUBE_TILE],
                                target_memory=pl.Mem.RightScale,
                            )
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, event)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, event)
                            if half == 0:
                                if k0 == 0 and inner == 0:
                                    acc0_0 = pl.matmul_mx(ai, si, bi, sc)
                                else:
                                    acc0_0 = pl.matmul_mx_acc(acc0_0, ai, si, bi, sc)
                            else:
                                if k0 == 0 and inner == 0:
                                    acc0_1 = pl.matmul_mx(ai, si, bi, sc)
                                else:
                                    acc0_1 = pl.matmul_mx_acc(acc0_1, ai, si, bi, sc)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, event)
                        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, inner)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, stage)
        if tile1 < num_tiles:
            for ring in pl.range(rings_l0):
                for stage in pl.unroll(stages):
                    local_k0 = (ring * stages + stage) * PROJECTION_K_TILE
                    k0 = base_k + local_k0
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, stage)
                    av2: pl.Tile[[m, PROJECTION_K_TILE], pl.FP8E4M3FN,
                        pl.MemRef("a_l1", slots=stages)[stage], pl.Mem.Mat] = pl.load(
                        a_both, [0, k0], [m, PROJECTION_K_TILE], target_memory=pl.Mem.Mat,
                    )
                    bv2: pl.Tile[[PROJECTION_K_TILE, PIPELINED_N_L1_TILE], pl.FP8E4M3FN,
                        pl.MemRef("b_l1", slots=stages)[stage], pl.Mem.Mat] = pl.load(
                        b_dn, [k0, n0_1], [PROJECTION_K_TILE, PIPELINED_N_L1_TILE],
                        target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP,
                    )
                    sb_v2: pl.Tile[[PIPELINED_SCALE_L1_TILE, PIPELINED_N_L1_TILE], pl.FP8E8M0,
                        pl.MemRef("sb_l1", slots=stages)[stage], pl.Mem.Mat] = pl.load(
                        sb_nn, [k0 // 32, n0_1], [PIPELINED_SCALE_L1_TILE, PIPELINED_N_L1_TILE],
                        target_memory=pl.Mem.Mat,
                    )
                    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, stage)
                    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, stage)
                    for inner in pl.unroll(2):
                        k = inner * PIPELINED_K_CUBE_TILE
                        sg = inner * PIPELINED_SCALE_CUBE_TILE
                        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, inner)
                        ai2: pl.Tile[[m, PIPELINED_K_CUBE_TILE], pl.FP8E4M3FN,
                            pl.MemRef("a_l0", slots=2)[inner], pl.Mem.Left] = pl.tile.extract(
                            av2, 0, k, [m, PIPELINED_K_CUBE_TILE], target_memory=pl.Mem.Left,
                        )
                        si2: pl.Tile[[m, PIPELINED_SCALE_CUBE_TILE], pl.FP8E8M0,
                            pl.MemRef("sa_l0", slots=3)[inner * 2], pl.Mem.LeftScale] = pl.tile.extract(
                            sa_v, 0, local_k0 // 32 + sg, [m, PIPELINED_SCALE_CUBE_TILE],
                            target_memory=pl.Mem.LeftScale,
                        )
                        for half in pl.unroll(2):
                            offset = half * PIPELINED_N_SECOND_TILE
                            event = half + 2
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, event)
                            bi2: pl.Tile[[PIPELINED_K_CUBE_TILE, PIPELINED_N_CUBE_TILE], pl.FP8E4M3FN,
                                pl.MemRef("b_l0", slots=2)[half], pl.Mem.Right] = pl.tile.extract(
                                bv2, k, offset, [PIPELINED_K_CUBE_TILE, PIPELINED_N_CUBE_TILE],
                                target_memory=pl.Mem.Right,
                            )
                            sc2: pl.Tile[[PIPELINED_SCALE_CUBE_TILE, PIPELINED_N_CUBE_TILE], pl.FP8E8M0,
                                pl.MemRef("sb_l0", slots=3)[half * 2], pl.Mem.RightScale] = pl.tile.extract(
                                sb_v2, sg, offset, [PIPELINED_SCALE_CUBE_TILE, PIPELINED_N_CUBE_TILE],
                                target_memory=pl.Mem.RightScale,
                            )
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, event)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, event)
                            if half == 0:
                                if k0 == 0 and inner == 0:
                                    acc1_0 = pl.matmul_mx(ai2, si2, bi2, sc2)
                                else:
                                    acc1_0 = pl.matmul_mx_acc(acc1_0, ai2, si2, bi2, sc2)
                            else:
                                if k0 == 0 and inner == 0:
                                    acc1_1 = pl.matmul_mx(ai2, si2, bi2, sc2)
                                else:
                                    acc1_1 = pl.matmul_mx_acc(acc1_1, ai2, si2, bi2, sc2)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, event)
                        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, inner)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, stage)

    for stage in pl.unroll(stages):
        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, stage)
    for slot in pl.unroll(4):
        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, slot)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 0)
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 0)
    if tile0 < num_tiles:
        out0_t = pl.store(pl.set_validshape(acc0_0, rows, PIPELINED_N_SECOND_TILE), [row_offset, n0_0], out0_t)
        if tile0 == num_tiles - 1:
            out0_t = pl.store(pl.set_validshape(acc0_1, rows, tail), [row_offset, KV_OUT - tail], out0_t)
        else:
            out0_t = pl.store(pl.set_validshape(acc0_1, rows, PIPELINED_N_CUBE_TILE), [row_offset, n0_0 + PIPELINED_N_SECOND_TILE], out0_t)
    if tile1 < num_tiles:
        out0_t = pl.store(pl.set_validshape(acc1_0, rows, PIPELINED_N_SECOND_TILE), [row_offset, n0_1], out0_t)
        if tile1 == num_tiles - 1:
            out0_t = pl.store(pl.set_validshape(acc1_1, rows, tail), [row_offset, KV_OUT - tail], out0_t)
        else:
            out0_t = pl.store(pl.set_validshape(acc1_1, rows, PIPELINED_N_CUBE_TILE), [row_offset, n0_1 + PIPELINED_N_SECOND_TILE], out0_t)
    pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 0)
    pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 0)

    # Extra L0 tiles if workers < 31
    for tile in pl.range(worker + 2 * workers, num_tiles, workers):
        n0 = tile * PIPELINED_N_L1_TILE
        for slot in pl.unroll(4):
            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, slot)
        for stage in pl.unroll(stages):
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, stage)
        for chunk in pl.unroll(k_chunks_l0):
            sa_ve: pl.Tile[[m, chunk_g0], pl.FP8E8M0,
                pl.MemRef("sa_l0_l1", slots=k_chunks_l0)[chunk], pl.Mem.Mat] = pl.load(
                sa0_nd, [chunk * m, 0], [m, chunk_g0], target_memory=pl.Mem.Mat,
            )
            base_k = chunk * chunk_k0
            for ring in pl.range(rings_l0):
                for stage in pl.unroll(stages):
                    local_k0 = (ring * stages + stage) * PROJECTION_K_TILE
                    k0 = base_k + local_k0
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, stage)
                    ave: pl.Tile[[m, PROJECTION_K_TILE], pl.FP8E4M3FN,
                        pl.MemRef("a_l1", slots=stages)[stage], pl.Mem.Mat] = pl.load(
                        a_both, [0, k0], [m, PROJECTION_K_TILE], target_memory=pl.Mem.Mat,
                    )
                    bve: pl.Tile[[PROJECTION_K_TILE, PIPELINED_N_L1_TILE], pl.FP8E4M3FN,
                        pl.MemRef("b_l1", slots=stages)[stage], pl.Mem.Mat] = pl.load(
                        b_dn, [k0, n0], [PROJECTION_K_TILE, PIPELINED_N_L1_TILE],
                        target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP,
                    )
                    sb_ve: pl.Tile[[PIPELINED_SCALE_L1_TILE, PIPELINED_N_L1_TILE], pl.FP8E8M0,
                        pl.MemRef("sb_l1", slots=stages)[stage], pl.Mem.Mat] = pl.load(
                        sb_nn, [k0 // 32, n0], [PIPELINED_SCALE_L1_TILE, PIPELINED_N_L1_TILE],
                        target_memory=pl.Mem.Mat,
                    )
                    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, stage)
                    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, stage)
                    for inner in pl.unroll(2):
                        k = inner * PIPELINED_K_CUBE_TILE
                        sg = inner * PIPELINED_SCALE_CUBE_TILE
                        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, inner)
                        aie: pl.Tile[[m, PIPELINED_K_CUBE_TILE], pl.FP8E4M3FN,
                            pl.MemRef("a_l0", slots=2)[inner], pl.Mem.Left] = pl.tile.extract(
                            ave, 0, k, [m, PIPELINED_K_CUBE_TILE], target_memory=pl.Mem.Left,
                        )
                        sie: pl.Tile[[m, PIPELINED_SCALE_CUBE_TILE], pl.FP8E8M0,
                            pl.MemRef("sa_l0", slots=3)[inner * 2], pl.Mem.LeftScale] = pl.tile.extract(
                            sa_ve, 0, local_k0 // 32 + sg, [m, PIPELINED_SCALE_CUBE_TILE],
                            target_memory=pl.Mem.LeftScale,
                        )
                        for half in pl.unroll(2):
                            offset = half * PIPELINED_N_SECOND_TILE
                            event = half + 2
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, event)
                            bie: pl.Tile[[PIPELINED_K_CUBE_TILE, PIPELINED_N_CUBE_TILE], pl.FP8E4M3FN,
                                pl.MemRef("b_l0", slots=2)[half], pl.Mem.Right] = pl.tile.extract(
                                bve, k, offset, [PIPELINED_K_CUBE_TILE, PIPELINED_N_CUBE_TILE],
                                target_memory=pl.Mem.Right,
                            )
                            sce: pl.Tile[[PIPELINED_SCALE_CUBE_TILE, PIPELINED_N_CUBE_TILE], pl.FP8E8M0,
                                pl.MemRef("sb_l0", slots=3)[half * 2], pl.Mem.RightScale] = pl.tile.extract(
                                sb_ve, sg, offset, [PIPELINED_SCALE_CUBE_TILE, PIPELINED_N_CUBE_TILE],
                                target_memory=pl.Mem.RightScale,
                            )
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, event)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, event)
                            if half == 0:
                                if k0 == 0 and inner == 0:
                                    acc0_0 = pl.matmul_mx(aie, sie, bie, sce)
                                else:
                                    acc0_0 = pl.matmul_mx_acc(acc0_0, aie, sie, bie, sce)
                            else:
                                if k0 == 0 and inner == 0:
                                    acc0_1 = pl.matmul_mx(aie, sie, bie, sce)
                                else:
                                    acc0_1 = pl.matmul_mx_acc(acc0_1, aie, sie, bie, sce)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, event)
                        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, inner)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, stage)
        for stage in pl.unroll(stages):
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, stage)
        for slot in pl.unroll(4):
            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, slot)
        pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 0)
        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 0)
        out0_t = pl.store(pl.set_validshape(acc0_0, rows, PIPELINED_N_SECOND_TILE), [row_offset, n0], out0_t)
        if tile == num_tiles - 1:
            out0_t = pl.store(pl.set_validshape(acc0_1, rows, tail), [row_offset, KV_OUT - tail], out0_t)
        else:
            out0_t = pl.store(pl.set_validshape(acc0_1, rows, PIPELINED_N_CUBE_TILE), [row_offset, n0 + PIPELINED_N_SECOND_TILE], out0_t)
        pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 0)
        pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 0)

    # Layer 1: chunk-outer dual-N-tile L0C with dedicated multi-slot sa_l1_l1 MemRef (fixes cross-chunk L1 overwrite!)
    weight_n_base = (weight_slots - 1) * ENGRAM_WEIGHT_N
    n_col_0 = weight_n_base + n0_0
    n_col_1 = weight_n_base + n0_1
    for slot in pl.unroll(4):
        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, slot)
    for stage in pl.unroll(stages):
        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, stage)
    for chunk in pl.unroll(k_chunks_l1):
        pl.system.wait_intra_block(pl.cast(k_chunks_l0 + chunk, pl.INT32), pipe=pl.PipeType.MTE2)
        pl.system.wait_intra_block(pl.cast(k_chunks_l0 + chunk + 16, pl.INT32), pipe=pl.PipeType.MTE2)
        if k_chunks_l1 > 1:
            sa_v1: pl.Tile[[m, chunk_g1], pl.FP8E8M0,
                pl.MemRef("sa_l0_l1", slots=k_chunks_l1)[chunk], pl.Mem.Mat] = pl.load(
                sa1_nd, [chunk * m, 0], [m, chunk_g1], target_memory=pl.Mem.Mat,
            )
        else:
            sa_v1 = pl.load(sa1_nd, [0, 0], [m, chunk_g1], target_memory=pl.Mem.Mat)
        base_k1 = chunk * chunk_k1
        if tile0 < num_tiles:
            for ring in pl.range(rings_l1):
                for stage in pl.unroll(stages):
                    local_k0 = (ring * stages + stage) * PROJECTION_K_TILE
                    k0 = base_k1 + local_k0
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, stage)
                    av1: pl.Tile[[m, PROJECTION_K_TILE], pl.FP8E4M3FN,
                        pl.MemRef("a_l1", slots=stages)[stage], pl.Mem.Mat] = pl.load(
                        a_both, [m, k0], [m, PROJECTION_K_TILE], target_memory=pl.Mem.Mat,
                    )
                    bv1: pl.Tile[[PROJECTION_K_TILE, PIPELINED_N_L1_TILE], pl.FP8E4M3FN,
                        pl.MemRef("b_l1", slots=stages)[stage], pl.Mem.Mat] = pl.load(
                        b_dn, [k0, n_col_0], [PROJECTION_K_TILE, PIPELINED_N_L1_TILE],
                        target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP,
                    )
                    sb_v1: pl.Tile[[PIPELINED_SCALE_L1_TILE, PIPELINED_N_L1_TILE], pl.FP8E8M0,
                        pl.MemRef("sb_l1", slots=stages)[stage], pl.Mem.Mat] = pl.load(
                        sb_nn, [k0 // 32, n_col_0], [PIPELINED_SCALE_L1_TILE, PIPELINED_N_L1_TILE],
                        target_memory=pl.Mem.Mat,
                    )
                    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, stage)
                    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, stage)
                    for inner in pl.unroll(2):
                        k = inner * PIPELINED_K_CUBE_TILE
                        sg = inner * PIPELINED_SCALE_CUBE_TILE
                        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, inner)
                        ai1: pl.Tile[[m, PIPELINED_K_CUBE_TILE], pl.FP8E4M3FN,
                            pl.MemRef("a_l0", slots=2)[inner], pl.Mem.Left] = pl.tile.extract(
                            av1, 0, k, [m, PIPELINED_K_CUBE_TILE], target_memory=pl.Mem.Left,
                        )
                        si1: pl.Tile[[m, PIPELINED_SCALE_CUBE_TILE], pl.FP8E8M0,
                            pl.MemRef("sa_l0", slots=3)[inner * 2], pl.Mem.LeftScale] = pl.tile.extract(
                            sa_v1, 0, local_k0 // 32 + sg, [m, PIPELINED_SCALE_CUBE_TILE],
                            target_memory=pl.Mem.LeftScale,
                        )
                        for half in pl.unroll(2):
                            offset = half * PIPELINED_N_SECOND_TILE
                            event = half + 2
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, event)
                            bi1: pl.Tile[[PIPELINED_K_CUBE_TILE, PIPELINED_N_CUBE_TILE], pl.FP8E4M3FN,
                                pl.MemRef("b_l0", slots=2)[half], pl.Mem.Right] = pl.tile.extract(
                                bv1, k, offset, [PIPELINED_K_CUBE_TILE, PIPELINED_N_CUBE_TILE],
                                target_memory=pl.Mem.Right,
                            )
                            sc1: pl.Tile[[PIPELINED_SCALE_CUBE_TILE, PIPELINED_N_CUBE_TILE], pl.FP8E8M0,
                                pl.MemRef("sb_l0", slots=3)[half * 2], pl.Mem.RightScale] = pl.tile.extract(
                                sb_v1, sg, offset, [PIPELINED_SCALE_CUBE_TILE, PIPELINED_N_CUBE_TILE],
                                target_memory=pl.Mem.RightScale,
                            )
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, event)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, event)
                            if half == 0:
                                if k0 == 0 and inner == 0:
                                    acc0_0 = pl.matmul_mx(ai1, si1, bi1, sc1)
                                else:
                                    acc0_0 = pl.matmul_mx_acc(acc0_0, ai1, si1, bi1, sc1)
                            else:
                                if k0 == 0 and inner == 0:
                                    acc0_1 = pl.matmul_mx(ai1, si1, bi1, sc1)
                                else:
                                    acc0_1 = pl.matmul_mx_acc(acc0_1, ai1, si1, bi1, sc1)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, event)
                        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, inner)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, stage)
        if tile1 < num_tiles:
            for ring in pl.range(rings_l1):
                for stage in pl.unroll(stages):
                    local_k0 = (ring * stages + stage) * PROJECTION_K_TILE
                    k0 = base_k1 + local_k0
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, stage)
                    av12: pl.Tile[[m, PROJECTION_K_TILE], pl.FP8E4M3FN,
                        pl.MemRef("a_l1", slots=stages)[stage], pl.Mem.Mat] = pl.load(
                        a_both, [m, k0], [m, PROJECTION_K_TILE], target_memory=pl.Mem.Mat,
                    )
                    bv12: pl.Tile[[PROJECTION_K_TILE, PIPELINED_N_L1_TILE], pl.FP8E4M3FN,
                        pl.MemRef("b_l1", slots=stages)[stage], pl.Mem.Mat] = pl.load(
                        b_dn, [k0, n_col_1], [PROJECTION_K_TILE, PIPELINED_N_L1_TILE],
                        target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP,
                    )
                    sb_v12: pl.Tile[[PIPELINED_SCALE_L1_TILE, PIPELINED_N_L1_TILE], pl.FP8E8M0,
                        pl.MemRef("sb_l1", slots=stages)[stage], pl.Mem.Mat] = pl.load(
                        sb_nn, [k0 // 32, n_col_1], [PIPELINED_SCALE_L1_TILE, PIPELINED_N_L1_TILE],
                        target_memory=pl.Mem.Mat,
                    )
                    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, stage)
                    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, stage)
                    for inner in pl.unroll(2):
                        k = inner * PIPELINED_K_CUBE_TILE
                        sg = inner * PIPELINED_SCALE_CUBE_TILE
                        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, inner)
                        ai12: pl.Tile[[m, PIPELINED_K_CUBE_TILE], pl.FP8E4M3FN,
                            pl.MemRef("a_l0", slots=2)[inner], pl.Mem.Left] = pl.tile.extract(
                            av12, 0, k, [m, PIPELINED_K_CUBE_TILE], target_memory=pl.Mem.Left,
                        )
                        si12: pl.Tile[[m, PIPELINED_SCALE_CUBE_TILE], pl.FP8E8M0,
                            pl.MemRef("sa_l0", slots=3)[inner * 2], pl.Mem.LeftScale] = pl.tile.extract(
                            sa_v1, 0, local_k0 // 32 + sg, [m, PIPELINED_SCALE_CUBE_TILE],
                            target_memory=pl.Mem.LeftScale,
                        )
                        for half in pl.unroll(2):
                            offset = half * PIPELINED_N_SECOND_TILE
                            event = half + 2
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, event)
                            bi12: pl.Tile[[PIPELINED_K_CUBE_TILE, PIPELINED_N_CUBE_TILE], pl.FP8E4M3FN,
                                pl.MemRef("b_l0", slots=2)[half], pl.Mem.Right] = pl.tile.extract(
                                bv12, k, offset, [PIPELINED_K_CUBE_TILE, PIPELINED_N_CUBE_TILE],
                                target_memory=pl.Mem.Right,
                            )
                            sc12: pl.Tile[[PIPELINED_SCALE_CUBE_TILE, PIPELINED_N_CUBE_TILE], pl.FP8E8M0,
                                pl.MemRef("sb_l0", slots=3)[half * 2], pl.Mem.RightScale] = pl.tile.extract(
                                sb_v12, sg, offset, [PIPELINED_SCALE_CUBE_TILE, PIPELINED_N_CUBE_TILE],
                                target_memory=pl.Mem.RightScale,
                            )
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, event)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, event)
                            if half == 0:
                                if k0 == 0 and inner == 0:
                                    acc1_0 = pl.matmul_mx(ai12, si12, bi12, sc12)
                                else:
                                    acc1_0 = pl.matmul_mx_acc(acc1_0, ai12, si12, bi12, sc12)
                            else:
                                if k0 == 0 and inner == 0:
                                    acc1_1 = pl.matmul_mx(ai12, si12, bi12, sc12)
                                else:
                                    acc1_1 = pl.matmul_mx_acc(acc1_1, ai12, si12, bi12, sc12)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, event)
                        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, inner)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, stage)
    for stage in pl.unroll(stages):
        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, stage)
    for slot in pl.unroll(4):
        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, slot)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 0)
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 0)
    if tile0 < num_tiles:
        out1_t = pl.store(pl.set_validshape(acc0_0, rows, PIPELINED_N_SECOND_TILE), [row_offset, n0_0], out1_t)
        if tile0 == num_tiles - 1:
            out1_t = pl.store(pl.set_validshape(acc0_1, rows, tail), [row_offset, KV_OUT - tail], out1_t)
        else:
            out1_t = pl.store(pl.set_validshape(acc0_1, rows, PIPELINED_N_CUBE_TILE), [row_offset, n0_0 + PIPELINED_N_SECOND_TILE], out1_t)
    if tile1 < num_tiles:
        out1_t = pl.store(pl.set_validshape(acc1_0, rows, PIPELINED_N_SECOND_TILE), [row_offset, n0_1], out1_t)
        if tile1 == num_tiles - 1:
            out1_t = pl.store(pl.set_validshape(acc1_1, rows, tail), [row_offset, KV_OUT - tail], out1_t)
        else:
            out1_t = pl.store(pl.set_validshape(acc1_1, rows, PIPELINED_N_CUBE_TILE), [row_offset, n0_1 + PIPELINED_N_SECOND_TILE], out1_t)
    pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 0)
    pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 0)

    # Extra L1 tiles if workers < 31
    for tile in pl.range(worker + 2 * workers, num_tiles, workers):
        n0 = tile * PIPELINED_N_L1_TILE
        n_col = weight_n_base + n0
        for slot in pl.unroll(4):
            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, slot)
        for stage in pl.unroll(stages):
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, stage)
        for chunk in pl.unroll(k_chunks_l1):
            if k_chunks_l1 > 1:
                sa_v1e: pl.Tile[[m, chunk_g1], pl.FP8E8M0,
                    pl.MemRef("sa_l0_l1", slots=k_chunks_l1)[chunk], pl.Mem.Mat] = pl.load(
                    sa1_nd, [chunk * m, 0], [m, chunk_g1], target_memory=pl.Mem.Mat,
                )
            else:
                sa_v1e = pl.load(sa1_nd, [0, 0], [m, chunk_g1], target_memory=pl.Mem.Mat)
            base_k1 = chunk * chunk_k1
            for ring in pl.range(rings_l1):
                for stage in pl.unroll(stages):
                    local_k0 = (ring * stages + stage) * PROJECTION_K_TILE
                    k0 = base_k1 + local_k0
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, stage)
                    av1e: pl.Tile[[m, PROJECTION_K_TILE], pl.FP8E4M3FN,
                        pl.MemRef("a_l1", slots=stages)[stage], pl.Mem.Mat] = pl.load(
                        a_both, [m, k0], [m, PROJECTION_K_TILE], target_memory=pl.Mem.Mat,
                    )
                    bv1e: pl.Tile[[PROJECTION_K_TILE, PIPELINED_N_L1_TILE], pl.FP8E4M3FN,
                        pl.MemRef("b_l1", slots=stages)[stage], pl.Mem.Mat] = pl.load(
                        b_dn, [k0, n_col], [PROJECTION_K_TILE, PIPELINED_N_L1_TILE],
                        target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP,
                    )
                    sb_v1e: pl.Tile[[PIPELINED_SCALE_L1_TILE, PIPELINED_N_L1_TILE], pl.FP8E8M0,
                        pl.MemRef("sb_l1", slots=stages)[stage], pl.Mem.Mat] = pl.load(
                        sb_nn, [k0 // 32, n_col], [PIPELINED_SCALE_L1_TILE, PIPELINED_N_L1_TILE],
                        target_memory=pl.Mem.Mat,
                    )
                    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, stage)
                    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, stage)
                    for inner in pl.unroll(2):
                        k = inner * PIPELINED_K_CUBE_TILE
                        sg = inner * PIPELINED_SCALE_CUBE_TILE
                        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, inner)
                        ai1e: pl.Tile[[m, PIPELINED_K_CUBE_TILE], pl.FP8E4M3FN,
                            pl.MemRef("a_l0", slots=2)[inner], pl.Mem.Left] = pl.tile.extract(
                            av1e, 0, k, [m, PIPELINED_K_CUBE_TILE], target_memory=pl.Mem.Left,
                        )
                        si1e: pl.Tile[[m, PIPELINED_SCALE_CUBE_TILE], pl.FP8E8M0,
                            pl.MemRef("sa_l0", slots=3)[inner * 2], pl.Mem.LeftScale] = pl.tile.extract(
                            sa_v1e, 0, local_k0 // 32 + sg, [m, PIPELINED_SCALE_CUBE_TILE],
                            target_memory=pl.Mem.LeftScale,
                        )
                        for half in pl.unroll(2):
                            offset = half * PIPELINED_N_SECOND_TILE
                            event = half + 2
                            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, event)
                            bi1e: pl.Tile[[PIPELINED_K_CUBE_TILE, PIPELINED_N_CUBE_TILE], pl.FP8E4M3FN,
                                pl.MemRef("b_l0", slots=2)[half], pl.Mem.Right] = pl.tile.extract(
                                bv1e, k, offset, [PIPELINED_K_CUBE_TILE, PIPELINED_N_CUBE_TILE],
                                target_memory=pl.Mem.Right,
                            )
                            sc1e: pl.Tile[[PIPELINED_SCALE_CUBE_TILE, PIPELINED_N_CUBE_TILE], pl.FP8E8M0,
                                pl.MemRef("sb_l0", slots=3)[half * 2], pl.Mem.RightScale] = pl.tile.extract(
                                sb_v1e, sg, offset, [PIPELINED_SCALE_CUBE_TILE, PIPELINED_N_CUBE_TILE],
                                target_memory=pl.Mem.RightScale,
                            )
                            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, event)
                            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, event)
                            if half == 0:
                                if k0 == 0 and inner == 0:
                                    acc0_0 = pl.matmul_mx(ai1e, si1e, bi1e, sc1e)
                                else:
                                    acc0_0 = pl.matmul_mx_acc(acc0_0, ai1e, si1e, bi1e, sc1e)
                            else:
                                if k0 == 0 and inner == 0:
                                    acc0_1 = pl.matmul_mx(ai1e, si1e, bi1e, sc1e)
                                else:
                                    acc0_1 = pl.matmul_mx_acc(acc0_1, ai1e, si1e, bi1e, sc1e)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, event)
                        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, inner)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, stage)
        for stage in pl.unroll(stages):
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, stage)
        for slot in pl.unroll(4):
            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, slot)
        pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 0)
        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 0)
        out1_t = pl.store(pl.set_validshape(acc0_0, rows, PIPELINED_N_SECOND_TILE), [row_offset, n0], out1_t)
        if tile == num_tiles - 1:
            out1_t = pl.store(pl.set_validshape(acc0_1, rows, tail), [row_offset, KV_OUT - tail], out1_t)
        else:
            out1_t = pl.store(pl.set_validshape(acc0_1, rows, PIPELINED_N_CUBE_TILE), [row_offset, n0 + PIPELINED_N_SECOND_TILE], out1_t)
        pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 0)
        pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 0)
    pl.system.barrier(pipe=pl.PipeType.ALL)
    return out0_t, out1_t


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def engram_dual_mix_small_group(
    ids: pl.Tensor,
    table: pld.DistributedTensor,
    table_scales: pld.DistributedTensor,
    wkv: pl.Tensor,
    wkv_scale: pl.Tensor,
    payload_both: pl.InOut[pl.Tensor],
    scales_l0: pl.InOut[pl.Tensor],
    scales_l1: pl.InOut[pl.Tensor],
    kv0: pl.InOut[pl.Tensor],
    kv1: pl.InOut[pl.Tensor],
    row_offset: pl.Scalar[pl.INDEX],
    rows: pl.Scalar[pl.INDEX],
    shard_rows: pl.constexpr,
    m: pl.constexpr,
    stages: pl.constexpr,
    k_chunks_l0: pl.constexpr,
    k_chunks_l1: pl.constexpr,
    weight_slots: pl.constexpr,
):
    payload_both, scales_l0, scales_l1 = engram_dual_lookup_asym_aiv(
        ids, table, table_scales, payload_both, scales_l0, scales_l1,
        rows, row_offset, shard_rows, m, k_chunks_l0, k_chunks_l1,
    )
    kv0, kv1 = engram_mxfp8_project_dual_chunk_outer_aic(
        payload_both, scales_l0, scales_l1, wkv, wkv_scale, kv0, kv1,
        row_offset, rows, m, stages, k_chunks_l0, k_chunks_l1, weight_slots,
    )
    return payload_both, scales_l0, scales_l1, kv0, kv1



@pl.jit.incore
def engram_mxfp8_project(
    a: pl.Tensor, b: pl.Tensor, sa: pl.Tensor, sb: pl.Tensor,
    out: pl.InOut[pl.Tensor], row_offset: pl.Scalar[pl.INDEX], rows: pl.Scalar[pl.INDEX],
    m: pl.constexpr, stages: pl.constexpr,
):
    """Project a padded token tile with explicit pipe events."""
    b_dn = pl.tensor.view(b, [ENGRAM_K, ENGRAM_WEIGHT_N], layout=pl.DN)
    sa_nd = pl.tensor.view(sa, [m, ENGRAM_K // 32], layout=pl.MX_A_ND)
    sb_nn = pl.tensor.view(sb, [ENGRAM_K // 32, ENGRAM_WEIGHT_N], layout=pl.MX_B_NN)
    worker = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    for tile in pl.range(worker, (KV_OUT + PIPELINED_N_L1_TILE - 1) // PIPELINED_N_L1_TILE, workers):
        n0 = tile * PIPELINED_N_L1_TILE
        sa_v = pl.load(sa_nd, [0, 0], [m, ENGRAM_K // 32], target_memory=pl.Mem.Mat)
        acc0 = pl.create_tile([m, PIPELINED_N_CUBE_TILE], dtype=pl.FP32, target_memory=pl.Mem.Acc)
        acc1 = pl.create_tile([m, PIPELINED_N_CUBE_TILE], dtype=pl.FP32, target_memory=pl.Mem.Acc)
        for slot in pl.unroll(4):
            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, slot)
        for stage in pl.unroll(stages):
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, stage)
        for ring in pl.range(ENGRAM_K // (stages * PROJECTION_K_TILE)):
            for stage in pl.unroll(stages):
                k0 = (ring * stages + stage) * PROJECTION_K_TILE
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, stage)
                av: pl.Tile[[m, PROJECTION_K_TILE], pl.FP8E4M3FN,
                    pl.MemRef("a_l1", slots=stages)[stage], pl.Mem.Mat] = pl.load(a, [0, k0], [m, PROJECTION_K_TILE], target_memory=pl.Mem.Mat)
                bv: pl.Tile[[PROJECTION_K_TILE, PIPELINED_N_L1_TILE], pl.FP8E4M3FN,
                    pl.MemRef("b_l1", slots=stages)[stage], pl.Mem.Mat] = pl.load(b_dn, [k0, n0], [PROJECTION_K_TILE, PIPELINED_N_L1_TILE], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                sb_v: pl.Tile[[PIPELINED_SCALE_L1_TILE, PIPELINED_N_L1_TILE], pl.FP8E8M0,
                    pl.MemRef("sb_l1", slots=stages)[stage], pl.Mem.Mat] = pl.load(sb_nn, [k0 // 32, n0], [PIPELINED_SCALE_L1_TILE, PIPELINED_N_L1_TILE], target_memory=pl.Mem.Mat)
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, stage)
                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, stage)
                for inner in pl.unroll(2):
                    k = inner * PIPELINED_K_CUBE_TILE
                    sg = inner * PIPELINED_SCALE_CUBE_TILE
                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, inner)
                    ai: pl.Tile[[m, PIPELINED_K_CUBE_TILE], pl.FP8E4M3FN,
                        pl.MemRef("a_l0", slots=2)[inner], pl.Mem.Left] = pl.tile.extract(av, 0, k, [m, PIPELINED_K_CUBE_TILE], target_memory=pl.Mem.Left)
                    si: pl.Tile[[m, PIPELINED_SCALE_CUBE_TILE], pl.FP8E8M0,
                        pl.MemRef("sa_l0", slots=3)[inner * 2], pl.Mem.LeftScale] = pl.tile.extract(sa_v, 0, k0 // 32 + sg, [m, PIPELINED_SCALE_CUBE_TILE], target_memory=pl.Mem.LeftScale)
                    for half in pl.unroll(2):
                        offset = half * PIPELINED_N_SECOND_TILE
                        event = half + 2
                        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, event)
                        bi: pl.Tile[[PIPELINED_K_CUBE_TILE, PIPELINED_N_CUBE_TILE], pl.FP8E4M3FN,
                            pl.MemRef("b_l0", slots=2)[half], pl.Mem.Right] = pl.tile.extract(bv, k, offset, [PIPELINED_K_CUBE_TILE, PIPELINED_N_CUBE_TILE], target_memory=pl.Mem.Right)
                        sc: pl.Tile[[PIPELINED_SCALE_CUBE_TILE, PIPELINED_N_CUBE_TILE], pl.FP8E8M0,
                            pl.MemRef("sb_l0", slots=3)[half * 2], pl.Mem.RightScale] = pl.tile.extract(sb_v, sg, offset, [PIPELINED_SCALE_CUBE_TILE, PIPELINED_N_CUBE_TILE], target_memory=pl.Mem.RightScale)
                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, event)
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, event)
                        if half == 0:
                            if k0 == 0 and inner == 0:
                                acc0 = pl.matmul_mx(ai, si, bi, sc)
                            else:
                                acc0 = pl.matmul_mx_acc(acc0, ai, si, bi, sc)
                        else:
                            if k0 == 0 and inner == 0:
                                acc1 = pl.matmul_mx(ai, si, bi, sc)
                            else:
                                acc1 = pl.matmul_mx_acc(acc1, ai, si, bi, sc)
                        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, event)
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, inner)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, stage)
        for stage in pl.unroll(stages):
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, stage)
        for slot in pl.unroll(4):
            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, slot)
        pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 0)
        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 0)
        out0 = pl.set_validshape(acc0, rows, PIPELINED_N_SECOND_TILE)
        out = pl.store(out0, [row_offset, n0], out)
        if tile == (KV_OUT + PIPELINED_N_L1_TILE - 1) // PIPELINED_N_L1_TILE - 1:
            tail = KV_OUT % PIPELINED_N_L1_TILE - PIPELINED_N_SECOND_TILE
            out1 = pl.set_validshape(acc1, rows, tail)
            out = pl.store(out1, [row_offset, KV_OUT - tail], out)
        else:
            full_out1 = pl.set_validshape(acc1, rows, PIPELINED_N_CUBE_TILE)
            out = pl.store(full_out1, [row_offset, n0 + PIPELINED_N_SECOND_TILE], out)
        pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 0)
        pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 0)
    pl.system.barrier(pipe=pl.PipeType.ALL)
    return out


@pl.jit.incore
def engram_mxfp8_project_large(
    a: pl.Tensor,
    b: pl.Tensor,
    sa: pl.Tensor,
    sb: pl.Tensor,
    out: pl.InOut[pl.Tensor],
    rows: pl.Scalar[pl.INDEX],
    m: pl.constexpr,
    stages: pl.constexpr,
):
    """Project all padded activation tiles with shared A fragments for both N halves."""
    b_dn = pl.tensor.view(b, [ENGRAM_K, ENGRAM_WEIGHT_N], layout=pl.DN)
    sb_nn = pl.tensor.view(sb, [ENGRAM_K // MX_GROUP, ENGRAM_WEIGHT_N], layout=pl.MX_B_NN)
    worker = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    for slot in pl.unroll(2):
        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, slot)
    for stage in pl.unroll(stages):
        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, stage)
    for panel in pl.unroll(2):
        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 4 + panel)
    # Swizzle complete groups of four M tiles across eight adjacent N tiles.
    m_tiles = (rows + m - 1) // m
    for tile in pl.range(worker, m_tiles * (KV_OUT // PROJ_N_TILE), workers):
        group = tile // (4 * (KV_OUT // PROJ_N_TILE))
        if (group + 1) * 4 <= m_tiles:
            local = tile % (4 * (KV_OUT // PROJ_N_TILE))
            m0 = (group * 4 + local % 4) * m
            if local < 4 * (KV_OUT // PROJ_N_TILE // 8 * 8):
                n_group = local // 32
                if group % 2 == 1:
                    n_group = KV_OUT // PROJ_N_TILE // 8 - 1 - local // 32
                ncol = n_group * 8 + ((local % 32 // 4) ^ (local % 4))
            else:
                ncol = local // 4
        else:
            # The final one to three M tiles use a row-major grid.
            m0 = tile // (KV_OUT // PROJ_N_TILE) * m
            ncol = tile % (KV_OUT // PROJ_N_TILE)
        n0 = pl.max(ncol, 0) * PROJ_N_TILE
        # A static 256-row view selects one MX_A_ZZ band within the dynamic sequence.
        scale_window = pl.tensor.view(
            sa, [m * (N_HASH_COLS // HEADS_PER_TILE), GROUPS_PER_TILE],
            offsets=[m0 * (N_HASH_COLS // HEADS_PER_TILE), 0],
        )
        sa_zz = pl.tensor.view(scale_window, [m, ENGRAM_K // MX_GROUP], layout=pl.MX_A_ZZ)
        acc0 = pl.create_tile([m, PROJ_N_HALF_TILE], dtype=pl.FP32, target_memory=pl.Mem.Acc)
        acc1 = pl.create_tile([m, PROJ_N_HALF_TILE], dtype=pl.FP32, target_memory=pl.Mem.Acc)
        for panel in pl.unroll(2):
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 4 + panel)
            sa_v: pl.Tile[[m, PROJ_SCALE_TILE], pl.FP8E8M0,
                pl.MemRef("sa", slots=2)[panel], pl.Mem.Mat] = pl.load(
                    sa_zz, [0, panel * PROJ_SCALE_TILE], [m, PROJ_SCALE_TILE], target_memory=pl.Mem.Mat,
                )
            sb_v: pl.Tile[[PROJ_SCALE_TILE, PROJ_N_TILE], pl.FP8E8M0,
                pl.MemRef("sb", slots=2)[panel], pl.Mem.Mat] = pl.load(
                    sb_nn, [panel * PROJ_SCALE_TILE, n0], [PROJ_SCALE_TILE, PROJ_N_TILE],
                    target_memory=pl.Mem.Mat,
                )
            for ring in pl.range(ENGRAM_K // (2 * stages * PROJECTION_K_TILE)):
                for stage in pl.unroll(stages):
                    k0 = (ring * stages + stage + panel * (ENGRAM_K // (2 * PROJECTION_K_TILE))) * PROJECTION_K_TILE
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, stage)
                    av: pl.Tile[[m, PROJECTION_K_TILE], pl.FP8E4M3FN,
                        pl.MemRef("a_l1", slots=stages)[stage], pl.Mem.Mat] = pl.load(
                            a, [m0, k0], [m, PROJECTION_K_TILE], target_memory=pl.Mem.Mat,
                        )
                    bv: pl.Tile[[PROJECTION_K_TILE, PROJ_N_TILE], pl.FP8E4M3FN,
                        pl.MemRef("b_l1", slots=stages)[stage], pl.Mem.Mat] = pl.load(
                            b_dn, [k0, n0], [PROJECTION_K_TILE, PROJ_N_TILE],
                            target_memory=pl.Mem.Mat,
                        )
                    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, stage)
                    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, stage)
                    # Retain both A fragments in L0A for the second N half.
                    k = 0
                    sg = 0
                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
                    ai0: pl.Tile[[m, PIPELINED_K_CUBE_TILE], pl.FP8E4M3FN,
                        pl.MemRef("a_l0", slots=2)[0], pl.Mem.Left] = pl.tile.extract(
                            av, 0, k, [m, PIPELINED_K_CUBE_TILE], target_memory=pl.Mem.Left,
                        )
                    si0: pl.Tile[[m, PIPELINED_SCALE_CUBE_TILE], pl.FP8E8M0,
                        pl.MemRef("sa_l0", slots=3)[0], pl.Mem.LeftScale] = pl.tile.extract(
                            sa_v, 0, k0 // MX_GROUP % PROJ_SCALE_TILE + sg, [m, PIPELINED_SCALE_CUBE_TILE], target_memory=pl.Mem.LeftScale,
                        )
                    bi: pl.Tile[[PIPELINED_K_CUBE_TILE, PROJ_N_HALF_TILE], pl.FP8E4M3FN,
                        pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(
                            bv, k, 0, [PIPELINED_K_CUBE_TILE, PROJ_N_HALF_TILE],
                            target_memory=pl.Mem.Right,
                        )
                    sc: pl.Tile[[PIPELINED_SCALE_CUBE_TILE, PROJ_N_HALF_TILE], pl.FP8E8M0,
                        pl.MemRef("sb_l0", slots=3)[0], pl.Mem.RightScale] = pl.tile.extract(
                            sb_v, k0 // MX_GROUP % PROJ_SCALE_TILE + sg, 0, [PIPELINED_SCALE_CUBE_TILE, PROJ_N_HALF_TILE],
                            target_memory=pl.Mem.RightScale,
                        )
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0)
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0)
                    if k0 == 0:
                        acc0 = pl.matmul_mx(ai0, si0, bi, sc, acc_phase=pl.AccPhase.Partial)
                    else:
                        acc0 = pl.matmul_mx_acc(acc0, ai0, si0, bi, sc, acc_phase=pl.AccPhase.Partial)
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
                    k = PIPELINED_K_CUBE_TILE
                    sg = PIPELINED_SCALE_CUBE_TILE
                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
                    ai1: pl.Tile[[m, PIPELINED_K_CUBE_TILE], pl.FP8E4M3FN,
                        pl.MemRef("a_l0", slots=2)[1], pl.Mem.Left] = pl.tile.extract(
                            av, 0, k, [m, PIPELINED_K_CUBE_TILE], target_memory=pl.Mem.Left,
                        )
                    si1: pl.Tile[[m, PIPELINED_SCALE_CUBE_TILE], pl.FP8E8M0,
                        pl.MemRef("sa_l0", slots=3)[2], pl.Mem.LeftScale] = pl.tile.extract(
                            sa_v, 0, k0 // MX_GROUP % PROJ_SCALE_TILE + sg, [m, PIPELINED_SCALE_CUBE_TILE], target_memory=pl.Mem.LeftScale,
                        )
                    bi: pl.Tile[[PIPELINED_K_CUBE_TILE, PROJ_N_HALF_TILE], pl.FP8E4M3FN,
                        pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(
                            bv, k, 0, [PIPELINED_K_CUBE_TILE, PROJ_N_HALF_TILE],
                            target_memory=pl.Mem.Right,
                        )
                    sc: pl.Tile[[PIPELINED_SCALE_CUBE_TILE, PROJ_N_HALF_TILE], pl.FP8E8M0,
                        pl.MemRef("sb_l0", slots=3)[2], pl.Mem.RightScale] = pl.tile.extract(
                            sb_v, k0 // MX_GROUP % PROJ_SCALE_TILE + sg, 0, [PIPELINED_SCALE_CUBE_TILE, PROJ_N_HALF_TILE],
                            target_memory=pl.Mem.RightScale,
                        )
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1)
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1)
                    if k0 == ENGRAM_K - PROJECTION_K_TILE and m0 + m <= rows:
                        acc0 = pl.matmul_mx_acc(acc0, ai1, si1, bi, sc, acc_phase=pl.AccPhase.Final)
                        out = pl.store(acc0, [m0, n0], out, st_phase=pl.STPhase.Final)
                    else:
                        acc0 = pl.matmul_mx_acc(acc0, ai1, si1, bi, sc, acc_phase=pl.AccPhase.Partial)
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
                    k = 0
                    sg = 0
                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
                    bi: pl.Tile[[PIPELINED_K_CUBE_TILE, PROJ_N_HALF_TILE], pl.FP8E4M3FN,
                        pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(
                            bv, k, PROJ_N_HALF_TILE, [PIPELINED_K_CUBE_TILE, PROJ_N_HALF_TILE],
                            target_memory=pl.Mem.Right,
                        )
                    sc: pl.Tile[[PIPELINED_SCALE_CUBE_TILE, PROJ_N_HALF_TILE], pl.FP8E8M0,
                        pl.MemRef("sb_l0", slots=3)[0], pl.Mem.RightScale] = pl.tile.extract(
                            sb_v, k0 // MX_GROUP % PROJ_SCALE_TILE + sg, PROJ_N_HALF_TILE,
                            [PIPELINED_SCALE_CUBE_TILE, PROJ_N_HALF_TILE],
                            target_memory=pl.Mem.RightScale,
                        )
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0)
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0)
                    if k0 == 0:
                        acc1 = pl.matmul_mx(ai0, si0, bi, sc, acc_phase=pl.AccPhase.Partial)
                    else:
                        acc1 = pl.matmul_mx_acc(acc1, ai0, si0, bi, sc, acc_phase=pl.AccPhase.Partial)
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
                    k = PIPELINED_K_CUBE_TILE
                    sg = PIPELINED_SCALE_CUBE_TILE
                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
                    bi: pl.Tile[[PIPELINED_K_CUBE_TILE, PROJ_N_HALF_TILE], pl.FP8E4M3FN,
                        pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(
                            bv, k, PROJ_N_HALF_TILE, [PIPELINED_K_CUBE_TILE, PROJ_N_HALF_TILE],
                            target_memory=pl.Mem.Right,
                        )
                    sc: pl.Tile[[PIPELINED_SCALE_CUBE_TILE, PROJ_N_HALF_TILE], pl.FP8E8M0,
                        pl.MemRef("sb_l0", slots=3)[2], pl.Mem.RightScale] = pl.tile.extract(
                            sb_v, k0 // MX_GROUP % PROJ_SCALE_TILE + sg, PROJ_N_HALF_TILE,
                            [PIPELINED_SCALE_CUBE_TILE, PROJ_N_HALF_TILE],
                            target_memory=pl.Mem.RightScale,
                        )
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1)
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1)
                    if k0 == ENGRAM_K - PROJECTION_K_TILE and m0 + m <= rows:
                        acc1 = pl.matmul_mx_acc(acc1, ai1, si1, bi, sc, acc_phase=pl.AccPhase.Final)
                        out = pl.store(acc1, [m0, n0 + PROJ_N_HALF_TILE], out, st_phase=pl.STPhase.Final)
                    else:
                        acc1 = pl.matmul_mx_acc(acc1, ai1, si1, bi, sc, acc_phase=pl.AccPhase.Partial)
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, stage)
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 4 + panel)
        # Drain the final partial M tile through FIX with an explicit row count.
        if m0 + m > rows:
            pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 0)
            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 0)
            valid0 = pl.set_validshape(acc0, rows - m0, PROJ_N_HALF_TILE)
            valid1 = pl.set_validshape(acc1, rows - m0, PROJ_N_HALF_TILE)
            out = pl.store(valid0, [m0, n0], out)
            out = pl.store(valid1, [m0, n0 + PROJ_N_HALF_TILE], out)
            pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 0)
            pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 0)
    for stage in pl.unroll(stages):
        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, stage)
    for slot in pl.unroll(2):
        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, slot)
    for panel in pl.unroll(2):
        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 4 + panel)
    pl.system.barrier(pipe=pl.PipeType.ALL)
    return out


@pl.jit.inline(auto_scope=False)
def engram_gather_activations(
    ids: pl.Tensor,
    table: pld.DistributedTensor,
    scales: pld.DistributedTensor,
    layer: pl.Scalar[pl.INDEX],
    shard_rows: pl.constexpr,
    panel_sums: pl.Tensor,
    mask_zero_rows: pl.constexpr,
    input_row: pl.Scalar[pl.INDEX],
    tokens: pl.Scalar[pl.INDEX],
    row_tile: pl.constexpr,
    scale_rows: pl.constexpr,
):
    """Gather a layer into the activation layout consumed by its projection."""
    padded_rows = (tokens + row_tile - 1) // row_tile * row_tile
    payload = pl.create_tensor([padded_rows, ENGRAM_K], dtype=pl.FP8E4M3FN)
    scale_blocks = padded_rows * (N_HASH_COLS // HEADS_PER_TILE)
    activation_scales = pl.create_tensor([scale_blocks, GROUPS_PER_TILE], dtype=pl.FP8E8M0)
    workers = pl.min(scale_blocks // scale_rows, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="engram_lookup_quant") as ready:
        worker = pl.tile.get_block_idx()
        worker_count = pl.tile.get_block_num()
        payload, activation_scales = engram_vector_panels(
            ids, table, scales, payload, activation_scales, panel_sums, mask_zero_rows,
            layer, shard_rows, input_row, tokens, padded_rows, worker, worker_count, scale_rows,
        )
    return payload, activation_scales, ready


@pl.jit.inline(auto_scope=False)
def engram_project_large(
    ids: pl.Tensor,
    table: pld.DistributedTensor,
    scales: pld.DistributedTensor,
    layer: pl.Scalar[pl.INDEX],
    shard_rows: pl.constexpr,
    wkv_weight: pl.Tensor,
    wkv_scale: pl.Tensor,
    kv: pl.Tensor,
    panel_sums: pl.Tensor,
    mask_zero_rows: pl.constexpr,
    input_row: pl.Scalar[pl.INDEX],
    tokens: pl.Scalar[pl.INDEX],
):
    """Project the gathered rows of a single Engram layer in one grid."""
    payload, activation_scales, ready = engram_gather_activations(
        ids, table, scales, layer, shard_rows, panel_sums, mask_zero_rows,
        input_row, tokens, PROJ_M_TILE, MX_ZZ_ROWS,
    )
    with pl.spmd(pl.system.available_cluster_count(), deps=[ready]) as done:
        kv = engram_mxfp8_project_large(
            payload, wkv_weight, activation_scales, wkv_scale, kv, tokens, PROJ_M_TILE, 3,
        )
    return kv, done


@pl.jit.inline(auto_scope=False)
def engram_project_small(
    ids: pl.Tensor,
    table: pld.DistributedTensor,
    scales: pld.DistributedTensor,
    layer: pl.Scalar[pl.INDEX],
    shard_rows: pl.constexpr,
    wkv_weight: pl.Tensor,
    wkv_scale: pl.Tensor,
    kv: pl.Tensor,
    panel_sums: pl.Tensor,
    input_row: pl.Scalar[pl.INDEX],
    tokens: pl.Scalar[pl.INDEX],
    row_tile: pl.constexpr,
    stages: pl.constexpr,
):
    """Use row-major scales for a short prefill fitting in one M tile."""
    payload, activation_scales, ready = engram_gather_activations(
        ids, table, scales, layer, shard_rows, panel_sums, True, input_row, tokens, row_tile, 1,
    )
    with pl.spmd(pl.system.available_cluster_count(), deps=[ready]):
        kv = engram_mxfp8_project(
            payload, wkv_weight, activation_scales, wkv_scale, kv, 0, tokens, row_tile, stages,
        )
    return kv


@pl.jit.inline(auto_scope=False)
def engram_dual_project(
    ids: pl.Tensor,
    table: pld.DistributedTensor,
    scales: pld.DistributedTensor,
    shard_rows: pl.constexpr,
    wkv: pl.Tensor,
    wkv_scale: pl.Tensor,
    kv0: pl.Tensor,
    kv1: pl.Tensor,
    tokens: pl.Scalar[pl.INDEX],
    weight_slots: pl.constexpr,
):
    """Use one mixed launch up to 256 rows and one grid per layer for longer sequences."""
    p0_done = pl.system.task_dummy(deps=[])
    p1_done = pl.system.task_dummy(deps=[])
    if tokens > 0:
        workers = pl.system.available_cluster_count()
        wkv_flat = pl.reshape(wkv, [ENGRAM_K, weight_slots * ENGRAM_WEIGHT_N])
        wkv_scale_flat = pl.reshape(wkv_scale, [ENGRAM_K // 32, weight_slots * ENGRAM_WEIGHT_N])
        if tokens <= 16:
            payload_16 = pl.create_tensor([2 * 16, ENGRAM_K], dtype=pl.FP8E4M3FN)
            scales0_16 = pl.create_tensor([2 * 16, ENGRAM_K // MX_GROUP // 2], dtype=pl.FP8E8M0)
            scales1_16 = pl.create_tensor([16, ENGRAM_K // MX_GROUP], dtype=pl.FP8E8M0)
            with pl.spmd(workers, sync_start=True, name_hint="engram_dual_m16") as tid_16:
                engram_dual_mix_small_group(
                    ids, table, scales, wkv_flat, wkv_scale_flat,
                    payload_16, scales0_16, scales1_16, kv0, kv1,
                    0, tokens, shard_rows, 16, 4, 2, 1, weight_slots,
                )
            p0_done = tid_16
            p1_done = tid_16
        elif tokens <= 32:
            payload_32 = pl.create_tensor([2 * 32, ENGRAM_K], dtype=pl.FP8E4M3FN)
            scales0_32 = pl.create_tensor([3 * 32, ENGRAM_K // MX_GROUP // 3], dtype=pl.FP8E8M0)
            scales1_32 = pl.create_tensor([3 * 32, ENGRAM_K // MX_GROUP // 3], dtype=pl.FP8E8M0)
            with pl.spmd(workers, sync_start=True, name_hint="engram_dual_m32") as tid_32:
                engram_dual_mix_small_group(
                    ids, table, scales, wkv_flat, wkv_scale_flat,
                    payload_32, scales0_32, scales1_32, kv0, kv1,
                    0, tokens, shard_rows, 32, 4, 3, 3, weight_slots,
                )
            p0_done = tid_32
            p1_done = tid_32
        elif tokens <= 64:
            payload_64 = pl.create_tensor([2 * 64, ENGRAM_K], dtype=pl.FP8E4M3FN)
            scales0_64 = pl.create_tensor([3 * 64, ENGRAM_K // MX_GROUP // 3], dtype=pl.FP8E8M0)
            scales1_64 = pl.create_tensor([3 * 64, ENGRAM_K // MX_GROUP // 3], dtype=pl.FP8E8M0)
            with pl.spmd(workers, sync_start=True, name_hint="engram_dual_m64") as tid_64:
                engram_dual_mix_small_group(
                    ids, table, scales, wkv_flat, wkv_scale_flat,
                    payload_64, scales0_64, scales1_64, kv0, kv1,
                    0, tokens, shard_rows, 64, 4, 3, 3, weight_slots,
                )
            p0_done = tid_64
            p1_done = tid_64
        elif tokens <= 128:
            payload_128 = pl.create_tensor([2 * 128, ENGRAM_K], dtype=pl.FP8E4M3FN)
            scales_128 = pl.create_tensor([4 * 128, ENGRAM_K // MX_GROUP // 2], dtype=pl.FP8E8M0)
            with pl.spmd(workers, sync_start=True, name_hint="engram_dual_m128") as tid_128:
                engram_dual_mix_group(
                    ids, table, scales, wkv_flat, wkv_scale_flat,
                    payload_128, scales_128, kv0, kv1, 0, tokens, shard_rows, 128, 3, 2, weight_slots,
                )
            p0_done = tid_128
            p1_done = tid_128
        elif tokens <= 256:
            payload_256 = pl.create_tensor([2 * 256, ENGRAM_K], dtype=pl.FP8E4M3FN)
            scales_256 = pl.create_tensor([4 * 256, ENGRAM_K // MX_GROUP // 2], dtype=pl.FP8E8M0)
            with pl.spmd(workers, sync_start=True, name_hint="engram_dual_m256") as tid_256:
                engram_dual_mix_large_group(
                    ids, table, scales, wkv_flat, wkv_scale_flat,
                    payload_256, scales_256, kv0, kv1, 0, tokens, shard_rows, 256, 3, 2, weight_slots,
                )
            p0_done = tid_256
            p1_done = tid_256
        else:
            wkv_3d = pl.reshape(wkv, [weight_slots, ENGRAM_K, ENGRAM_WEIGHT_N])
            wkv0 = wkv_3d[0]
            wkv1 = wkv_3d[weight_slots - 1]
            wkv_scale0 = pl.slice(wkv_scale, [ENGRAM_K // 32, ENGRAM_WEIGHT_N], [0, 0])
            wkv_scale1 = pl.slice(
                wkv_scale, [ENGRAM_K // 32, ENGRAM_WEIGHT_N], [(weight_slots - 1) * (ENGRAM_K // 32), 0],
            )
            # Unmasked gates omit panel sums. The unused argument aliases the KV output.
            _, p0_done = engram_project_large(
                ids, table, scales, 0, shard_rows, wkv0, wkv_scale0,
                kv0, kv0, False, 0, tokens,
            )
            _, p1_done = engram_project_large(
                ids, table, scales, 1, shard_rows, wkv1, wkv_scale1,
                kv1, kv1, False, 0, tokens,
            )
    return p0_done, p1_done


@pl.jit.inline(auto_scope=False)
def engram_gate_apply(
    kv: pl.Tensor,
    weight: pl.Tensor[[HC_MULT, D], pl.FP32],
    x: pl.Tensor,
    out: pl.Tensor,
    tokens: pl.Scalar[pl.INDEX],
):
    """Apply the Engram residual gate for a precomputed KV projection."""
    if tokens > 0:
        result = _engram_gate_unmasked(kv, weight, x, out, tokens)
    else:
        result = out
    return result


@pl.jit.inline(auto_scope=False)
def engram(
    ids: pl.Tensor,
    table: pld.DistributedTensor,
    scales: pld.DistributedTensor,
    layer: pl.Scalar[pl.INDEX],
    shard_rows: pl.constexpr,
    wkv_weight: pl.Tensor[[ENGRAM_K, ENGRAM_WEIGHT_N], pl.FP8E4M3FN],
    wkv_scale: pl.Tensor[[ENGRAM_K // 32, ENGRAM_WEIGHT_N], pl.FP8E8M0],
    weight: pl.Tensor[[HC_MULT, D], pl.FP32],
    x: pl.Tensor,
    out: pl.Tensor,
    pre_mix: pl.Tensor,
    active_rows: pl.Scalar[pl.INDEX],
):
    """Look up one layer's embeddings, project them, and gate the residual."""
    tokens = pl.tensor.dim(x, 0)
    # Overlap the next lookup and the previous gate with each projection grid.
    # A half-sized first block shortens the initial gather.
    blocks = (active_rows + PREFILL_PROJ_TILE // 2 - 1) // PREFILL_PROJ_TILE
    if active_rows > 0:
        blocks = blocks + 1
    for block in pl.range(blocks):
        start = pl.max(0, block * PREFILL_PROJ_TILE - PREFILL_PROJ_TILE // 2)
        stop = pl.min(active_rows, block * PREFILL_PROJ_TILE + PREFILL_PROJ_TILE // 2)
        rows = stop - start
        kv = pl.create_tensor([rows, KV_OUT], dtype=pl.BF16)
        panel_sums = pl.create_tensor([rows, ROW_SUMS], dtype=pl.FP32)
        if rows <= 32:
            projected = engram_project_small(
                ids, table, scales, layer, shard_rows, wkv_weight, wkv_scale,
                kv, panel_sums, start, rows, 32, 4,
            )
        elif rows <= 64:
            projected = engram_project_small(
                ids, table, scales, layer, shard_rows, wkv_weight, wkv_scale,
                kv, panel_sums, start, rows, 64, 4,
            )
        elif rows <= 128:
            projected = engram_project_small(
                ids, table, scales, layer, shard_rows, wkv_weight, wkv_scale,
                kv, panel_sums, start, rows, 128, 3,
            )
        else:
            projected, _ = engram_project_large(
                ids, table, scales, layer, shard_rows, wkv_weight, wkv_scale,
                kv, panel_sums, True, start, rows,
            )
        out = _engram_gate_masked(projected, weight, x, out, panel_sums, start, rows)
    if active_rows < tokens:
        output_rows = pl.reshape(out, [tokens * HC_MULT, D])
        pad_workers = pl.min(tokens - active_rows, pl.system.available_aiv_count())
        for worker in pl.spmd(pad_workers, name_hint="engram_zero_padding"):
            zero = pl.tile.full([1, D], dtype=pl.BF16, value=0.0)
            coeff_zero = pl.tile.full([1, 8], dtype=pl.FP32, value=0.0)
            for row in pl.range(active_rows + worker, tokens, pad_workers):
                for copy in pl.unroll(HC_MULT):
                    pl.store(zero, [row * HC_MULT + copy, 0], output_rows)
                pl.store(pl.set_validshape(coeff_zero, 1, HC_MULT), [row, 0], pre_mix)
    return out


@pl.jit.inline(auto_scope=False)
def _engram_stream_gathered_panels(
    ids: pl.Tensor,
    table: pld.DistributedTensor,
    scales: pld.DistributedTensor,
    payload: pl.Tensor,
    activation_scales: pl.Tensor,
    panel_sums: pl.Tensor,
    layer: pl.Scalar[pl.INDEX],
    gathered_capacity: pl.constexpr,
    input_row: pl.Scalar[pl.INDEX],
    tokens: pl.Scalar[pl.INDEX],
    padded_rows: pl.Scalar[pl.INDEX],
    vector_worker: pl.Scalar[pl.INDEX],
    vector_workers: pl.Scalar[pl.INDEX],
    scale_rows: pl.constexpr,
):
    """Stream host-gathered contiguous MXFP8 rows into the projection activation layout."""
    rank = pld.rank(pld.get_comm_ctx(table))
    slot = pl.cast(pl.read(ids, [0, 0]), pl.INDEX)
    src_base = (slot * 2 + layer) * gathered_capacity + input_row
    flag_layer_base = 1 + layer * gathered_capacity + input_row
    groups = padded_rows // scale_rows
    if scale_rows == 1:
        for row in pl.range(vector_worker, padded_rows, vector_workers):
            if row < tokens:
                raw_row = pld.tile.remote_load(
                    table, peer=rank, offsets=[src_base + row, 0], shape=[1, ENGRAM_K],
                )
                raw_scales = pld.tile.remote_load(
                    scales, peer=rank, offsets=[src_base + row, 0], shape=[1, ENGRAM_K // MX_GROUP],
                )
                signed = pl.reinterpret_view(raw_row, pl.INT8, shape=[1, ENGRAM_K])
                packed = pl.reinterpret_view(signed, pl.FP8E4M3FN)
                flag = pl.read(ids, [flag_layer_base + row, 0])
                if flag != 0:
                    sums = pl.tile.full([1, ROW_SUMS], dtype=pl.FP32, value=1.0)
                else:
                    sums = pl.tile.full([1, ROW_SUMS], dtype=pl.FP32, value=0.0)
                pl.store(sums, [row, 0], panel_sums)
            else:
                zeros = pl.tile.full([1, ENGRAM_K], dtype=pl.INT8, value=0)
                raw_scales = pl.tile.full([1, ENGRAM_K // MX_GROUP], dtype=pl.UINT8, value=0)
                packed = pl.reinterpret_view(zeros, pl.FP8E4M3FN)
            payload = pl.store(packed, [row, 0], payload)
            scale_panels = pl.reshape(raw_scales, [ENGRAM_PANELS, GROUPS_PER_TILE])
            for tile in pl.unroll(ENGRAM_PANELS):
                panel_row = pl.tile.slice(scale_panels, [1, GROUPS_PER_TILE], [tile, 0])
                scale_row = pl.reinterpret_view(panel_row, pl.FP8E8M0)
                activation_scales = pl.store(scale_row, [row * ENGRAM_PANELS + tile, 0], activation_scales)
    else:
        for group in pl.range(vector_worker, groups, vector_workers):
            first_row = group * scale_rows
            codes = pl.create_tile([ENGRAM_ZZ_PANEL_ROWS, GROUPS_PER_TILE], dtype=pl.UINT8, target_memory=pl.Mem.Vec)
            for lane in pl.range(MX_ZZ_ROWS):
                row = first_row + lane
                if row < tokens:
                    raw_row = pld.tile.remote_load(
                        table, peer=rank, offsets=[src_base + row, 0], shape=[1, ENGRAM_K],
                    )
                    raw_scales = pld.tile.remote_load(
                        scales, peer=rank, offsets=[src_base + row, 0], shape=[1, ENGRAM_K // MX_GROUP],
                    )
                    signed = pl.reinterpret_view(raw_row, pl.INT8, shape=[1, ENGRAM_K])
                    packed = pl.reinterpret_view(signed, pl.FP8E4M3FN)
                    flag = pl.read(ids, [flag_layer_base + row, 0])
                    if flag != 0:
                        sums = pl.tile.full([1, ROW_SUMS], dtype=pl.FP32, value=1.0)
                    else:
                        sums = pl.tile.full([1, ROW_SUMS], dtype=pl.FP32, value=0.0)
                    pl.store(sums, [row, 0], panel_sums)
                else:
                    zeros = pl.tile.full([1, ENGRAM_K], dtype=pl.INT8, value=0)
                    raw_scales = pl.tile.full([1, ENGRAM_K // MX_GROUP], dtype=pl.UINT8, value=0)
                    packed = pl.reinterpret_view(zeros, pl.FP8E4M3FN)
                payload = pl.store(packed, [row, 0], payload)
                scale_panels = pl.reshape(raw_scales, [ENGRAM_PANELS, GROUPS_PER_TILE])
                for tile in pl.unroll(ENGRAM_PANELS):
                    panel_row = pl.tile.slice(scale_panels, [1, GROUPS_PER_TILE], [tile, 0])
                    codes = pl.tile.assemble(codes, panel_row, [tile * MX_ZZ_ROWS + lane, 0])
            for tile in pl.unroll(ENGRAM_PANELS):
                panel_codes = pl.tile.slice(codes, [MX_ZZ_ROWS, GROUPS_PER_TILE], [tile * MX_ZZ_ROWS, 0])
                pairs = pl.reinterpret_view(panel_codes, pl.UINT16, shape=[MX_ZZ_ROWS, GROUPS_PER_TILE // 2])
                by_group = pl.tile.transpose(pairs, 0, 1)
                raw_zz = pl.reinterpret_view(by_group, pl.UINT8, shape=[GROUPS_PER_TILE // 2, 2 * MX_ZZ_ROWS])
                scale_zz = pl.reinterpret_view(raw_zz, pl.FP8E8M0)
                work = group * ENGRAM_PANELS + tile
                activation_scales = pl.store(scale_zz, [work * (GROUPS_PER_TILE // 2), 0], activation_scales)
    return payload, activation_scales


@pl.jit.inline(auto_scope=False)
def _engram_gather_gathered_activations(
    ids: pl.Tensor,
    table: pld.DistributedTensor,
    scales: pld.DistributedTensor,
    layer: pl.Scalar[pl.INDEX],
    gathered_capacity: pl.constexpr,
    panel_sums: pl.Tensor,
    input_row: pl.Scalar[pl.INDEX],
    tokens: pl.Scalar[pl.INDEX],
    row_tile: pl.constexpr,
    scale_rows: pl.constexpr,
):
    """Stream host-gathered activations for one block into the projection layout."""
    padded_rows = (tokens + row_tile - 1) // row_tile * row_tile
    payload = pl.create_tensor([padded_rows, ENGRAM_K], dtype=pl.FP8E4M3FN)
    scale_blocks = padded_rows * (N_HASH_COLS // HEADS_PER_TILE)
    activation_scales = pl.create_tensor([scale_blocks, GROUPS_PER_TILE], dtype=pl.FP8E8M0)
    workers = pl.min(padded_rows // scale_rows, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="engram_stream_gathered") as ready:
        worker = pl.tile.get_block_idx()
        worker_count = pl.tile.get_block_num()
        payload, activation_scales = _engram_stream_gathered_panels(
            ids, table, scales, payload, activation_scales, panel_sums,
            layer, gathered_capacity, input_row, tokens, padded_rows, worker, worker_count, scale_rows,
        )
    return payload, activation_scales, ready


@pl.jit.inline(auto_scope=False)
def _engram_gathered_project_small(
    ids: pl.Tensor,
    table: pld.DistributedTensor,
    scales: pld.DistributedTensor,
    layer: pl.Scalar[pl.INDEX],
    gathered_capacity: pl.constexpr,
    wkv_weight: pl.Tensor,
    wkv_scale: pl.Tensor,
    kv: pl.Tensor,
    panel_sums: pl.Tensor,
    input_row: pl.Scalar[pl.INDEX],
    tokens: pl.Scalar[pl.INDEX],
    row_tile: pl.constexpr,
    stages: pl.constexpr,
):
    """Stream and project a short prefill block with row-major scales."""
    payload, activation_scales, ready = _engram_gather_gathered_activations(
        ids, table, scales, layer, gathered_capacity, panel_sums, input_row, tokens, row_tile, 1,
    )
    with pl.spmd(pl.system.available_cluster_count(), deps=[ready]):
        kv = engram_mxfp8_project(
            payload, wkv_weight, activation_scales, wkv_scale, kv, 0, tokens, row_tile, stages,
        )
    return kv


@pl.jit.inline(auto_scope=False)
def _engram_gathered_project_large(
    ids: pl.Tensor,
    table: pld.DistributedTensor,
    scales: pld.DistributedTensor,
    layer: pl.Scalar[pl.INDEX],
    gathered_capacity: pl.constexpr,
    wkv_weight: pl.Tensor,
    wkv_scale: pl.Tensor,
    kv: pl.Tensor,
    panel_sums: pl.Tensor,
    input_row: pl.Scalar[pl.INDEX],
    tokens: pl.Scalar[pl.INDEX],
):
    """Stream and project a large prefill block with MX_ZZ_ROWS-packed scales."""
    payload, activation_scales, ready = _engram_gather_gathered_activations(
        ids, table, scales, layer, gathered_capacity, panel_sums, input_row, tokens, PROJ_M_TILE, MX_ZZ_ROWS,
    )
    with pl.spmd(pl.system.available_cluster_count(), deps=[ready]) as done:
        kv = engram_mxfp8_project_large(
            payload, wkv_weight, activation_scales, wkv_scale, kv, tokens, PROJ_M_TILE, 3,
        )
    return kv, done


@pl.jit.inline(auto_scope=False)
def engram_prefill_gathered(
    ids: pl.Tensor,
    table: pld.DistributedTensor,
    scales: pld.DistributedTensor,
    layer: pl.Scalar[pl.INDEX],
    gathered_capacity: pl.constexpr,
    wkv_weight: pl.Tensor[[ENGRAM_K, ENGRAM_WEIGHT_N], pl.FP8E4M3FN],
    wkv_scale: pl.Tensor[[ENGRAM_K // 32, ENGRAM_WEIGHT_N], pl.FP8E8M0],
    weight: pl.Tensor[[HC_MULT, D], pl.FP32],
    x: pl.Tensor,
    out: pl.Tensor,
    pre_mix: pl.Tensor,
    active_rows: pl.Scalar[pl.INDEX],
):
    """Project host-gathered contiguous MXFP8 Engram rows and gate the residual."""
    tokens = pl.tensor.dim(x, 0)
    blocks = (active_rows + PREFILL_PROJ_TILE // 2 - 1) // PREFILL_PROJ_TILE
    if active_rows > 0:
        blocks = blocks + 1
    for block in pl.range(blocks):
        start = pl.max(0, block * PREFILL_PROJ_TILE - PREFILL_PROJ_TILE // 2)
        stop = pl.min(active_rows, block * PREFILL_PROJ_TILE + PREFILL_PROJ_TILE // 2)
        rows = stop - start
        kv = pl.create_tensor([rows, KV_OUT], dtype=pl.BF16)
        panel_sums = pl.create_tensor([rows, ROW_SUMS], dtype=pl.FP32)
        if rows <= 32:
            projected = _engram_gathered_project_small(
                ids, table, scales, layer, gathered_capacity, wkv_weight, wkv_scale,
                kv, panel_sums, start, rows, 32, 4,
            )
        elif rows <= 64:
            projected = _engram_gathered_project_small(
                ids, table, scales, layer, gathered_capacity, wkv_weight, wkv_scale,
                kv, panel_sums, start, rows, 64, 4,
            )
        elif rows <= 128:
            projected = _engram_gathered_project_small(
                ids, table, scales, layer, gathered_capacity, wkv_weight, wkv_scale,
                kv, panel_sums, start, rows, 128, 3,
            )
        else:
            projected, _ = _engram_gathered_project_large(
                ids, table, scales, layer, gathered_capacity, wkv_weight, wkv_scale,
                kv, panel_sums, start, rows,
            )
        out = _engram_gate_masked(projected, weight, x, out, panel_sums, start, rows)
    if active_rows < tokens:
        output_rows = pl.reshape(out, [tokens * HC_MULT, D])
        pad_workers = pl.min(tokens - active_rows, pl.system.available_aiv_count())
        for worker in pl.spmd(pad_workers, name_hint="engram_zero_padding"):
            zero = pl.tile.full([1, D], dtype=pl.BF16, value=0.0)
            coeff_zero = pl.tile.full([1, 8], dtype=pl.FP32, value=0.0)
            for row in pl.range(active_rows + worker, tokens, pad_workers):
                for copy in pl.unroll(HC_MULT):
                    pl.store(zero, [row * HC_MULT + copy, 0], output_rows)
                pl.store(pl.set_validshape(coeff_zero, 1, HC_MULT), [row, 0], pre_mix)
    return out


@contextmanager
def zero_engram_window_sources(rank_count, shard_rows, *, compile_only=False, scale_key="engram_scales"):
    """Bind sparse zero-filled files for Host-backed fixture shards."""
    if compile_only or ENGRAM_STORAGE == "device":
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
def _engram_gate_rows(
    hidden: pl.Tile[[heads * D], pl.BF16, pl.Mem.Vec],  # noqa: F821 - inline constexpr
    key: pl.Tile[[heads * D], pl.BF16, pl.Mem.Vec],  # noqa: F821 - inline constexpr
    value: pl.Tile[[D], pl.BF16, pl.Mem.Vec],
    weight: pl.Tile[[heads * D], pl.FP32, pl.Mem.Vec],  # noqa: F821 - inline constexpr
    output: pl.Tile[[heads * D], pl.BF16, pl.Mem.Vec],  # noqa: F821 - inline constexpr
    sums: pl.Tile[[64], pl.FP32, pl.Mem.Vec],
    mask_zero_rows: pl.constexpr,
    heads: pl.constexpr,
):
    """Compute the gate and round the updated residual to BF16."""
    with pl.reg_scope():
        full = pl.reg.full_mask(lanes=64)
        gate0 = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
        gate1 = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
        for head in pl.unroll(heads):
            sx = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
            sk = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
            dot = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
            sx_odd = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
            sk_odd = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
            dot_odd = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
            for chunk in pl.hardware_loop(D // 128):
                even = head * D + chunk * 128
                odd = even + 64
                xv_even = pl.reg.convert(pl.reg.load(hidden, even, lanes=64), dtype=pl.FP32)
                xv_odd = pl.reg.convert(pl.reg.load(hidden, odd, lanes=64), dtype=pl.FP32)
                kb_even = pl.reg.load(key, even, lanes=64)
                kb_odd = pl.reg.load(key, odd, lanes=64)
                kv_even = pl.reg.convert(kb_even, dtype=pl.FP32)
                kv_odd = pl.reg.convert(kb_odd, dtype=pl.FP32)
                wv_even = pl.reg.load(weight, even, lanes=64)
                wv_odd = pl.reg.load(weight, odd, lanes=64)
                weighted_even = pl.reg.mul(xv_even, wv_even, full)
                weighted_odd = pl.reg.mul(xv_odd, wv_odd, full)
                sx = pl.reg.mula(sx, xv_even, xv_even, full)
                sx_odd = pl.reg.mula(sx_odd, xv_odd, xv_odd, full)
                sk = pl.reg.mula(sk, kv_even, kv_even, full)
                sk_odd = pl.reg.mula(sk_odd, kv_odd, kv_odd, full)
                dot = pl.reg.mula(dot, weighted_even, kv_even, full)
                dot_odd = pl.reg.mula(dot_odd, weighted_odd, kv_odd, full)
            sx = pl.reg.add(sx, sx_odd, full)
            sk = pl.reg.add(sk, sk_odd, full)
            dot = pl.reg.add(dot, dot_odd, full)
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
            if head == 0:
                gate0 = gate
            else:
                gate1 = gate
        if mask_zero_rows:
            partials = pl.reg.load(sums, 0, lanes=64)
            total = pl.reg.reduce_sum(partials, pl.reg.active_mask(ROW_SUMS, lanes=64), reassoc=True)
            magnitude = pl.reg.broadcast(total, lanes=64, dtype=pl.FP32)
            active = pl.reg.compares(magnitude, 0.0, full, predicate="gt")
        for chunk in pl.hardware_loop(D // 64):
            offset = chunk * 64
            vv = pl.reg.convert(pl.reg.load(value, offset, lanes=64), dtype=pl.FP32)
            xv0 = pl.reg.convert(pl.reg.load(hidden, offset, lanes=64), dtype=pl.FP32)
            y0 = pl.reg.add(xv0, pl.reg.mul(vv, gate0, full), full)
            if mask_zero_rows:
                y0 = pl.reg.select(active, y0, xv0)
            rounded0 = pl.reg.convert(y0, dtype=pl.BF16, rounding="R", saturate=False)
            _written0 = pl.reg.store(output, offset, rounded0, full)
            if heads == 2:
                xv1 = pl.reg.convert(pl.reg.load(hidden, D + offset, lanes=64), dtype=pl.FP32)
                y1 = pl.reg.add(xv1, pl.reg.mul(vv, gate1, full), full)
                if mask_zero_rows:
                    y1 = pl.reg.select(active, y1, xv1)
                rounded1 = pl.reg.convert(y1, dtype=pl.BF16, rounding="R", saturate=False)
                _written1 = pl.reg.store(output, D + offset, rounded1, full)
    return output


@pl.jit.incore
def engram_gate(
    kv: pl.Tensor[[T_DYN, KV_OUT], pl.BF16],
    weight: pl.Tensor[[HC_MULT, D], pl.FP32],
    x: pl.Tensor[[T_DYN * HC_MULT, D], pl.BF16],
    out: pl.Out[pl.Tensor[[T_DYN * HC_MULT, D], pl.BF16]],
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
            output = pl.create_tile([D], dtype=pl.BF16, target_memory=pl.Mem.Vec)
            unused = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
            output = _engram_gate_rows(hidden, key, value, gain, output, unused, False, 1)
            pl.store(pl.reshape(output, [1, D]), [work, 0], out)
    return out


@pl.jit.inline(auto_scope=False)
def engram_gate_pairs(
    kv: pl.Tensor[[T_DYN, KV_OUT], pl.BF16],
    weight: pl.Tensor[[HC_MULT // 2, 2 * D], pl.FP32],
    x: pl.Tensor[[T_DYN * (HC_MULT // 2), 2 * D], pl.BF16],
    out: pl.Tensor,
    tokens: pl.Scalar[pl.INDEX],
    panel_sums: pl.Tensor,
    mask_zero_rows: pl.constexpr,
    start: pl.Scalar[pl.INDEX],
):
    """Load two heads into each UB slot and reuse their storage for paired output."""
    first = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    total = tokens * 2
    if first < total:
        hidden = pl.create_tile([GATE_STAGES, 2 * D], dtype=pl.BF16, target_memory=pl.Mem.Vec)
        key = pl.create_tile([GATE_STAGES, 2 * D], dtype=pl.BF16, target_memory=pl.Mem.Vec)
        value = pl.create_tile([GATE_STAGES, D], dtype=pl.BF16, target_memory=pl.Mem.Vec)
        gain = pl.tile.load(weight, [first % 2, 0], [1, 2 * D], target_memory=pl.Mem.Vec)
        sums = pl.create_tile([GATE_STAGES, 64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
        for slot in pl.unroll(GATE_STAGES):
            pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, slot)
        rounds = (total - first + workers - 1) // workers
        for group in pl.range((rounds + GATE_STAGES - 1) // GATE_STAGES):
            for slot in pl.unroll(GATE_STAGES):
                iteration = group * GATE_STAGES + slot
                if iteration < rounds:
                    work = first + iteration * workers
                    if iteration > 0 and workers % 2 != 0:
                        pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 4)
                        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 4)
                        gain = pl.tile.gather_row(gain, weight, [0, 0], [work % 2, 0], [1, 2 * D])
                    pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, slot)
                    hidden = pl.tile.gather_row(
                        hidden, x, [slot, 0], [start * 2 + work, 0], [1, 2 * D],
                        cache=pl.CachePolicy.NOT_ALLOC_KEEP,
                    )
                    key = pl.tile.gather_row(
                        key, kv, [slot, 0], [work // 2, work % 2 * 2 * D], [1, 2 * D],
                        cache=pl.CachePolicy.NOT_ALLOC_KEEP,
                    )
                    value = pl.tile.gather_row(value, kv, [slot, 0], [work // 2, HC_MULT * D], [1, D])
                    if mask_zero_rows:
                        sums = pl.tile.gather_row(sums, panel_sums, [slot, 0], [work // 2, 0], [1, ROW_SUMS])
                    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, slot)
                    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, slot)
                    row_sums = pl.reshape(pl.tile.slice(sums, [1, 64], [slot, 0]), [64])
                    hidden_pair = pl.reshape(pl.tile.slice(hidden, [1, 2 * D], [slot, 0]), [2 * D])
                    key_pair = pl.reshape(pl.tile.slice(key, [1, 2 * D], [slot, 0]), [2 * D])
                    value_row = pl.reshape(pl.tile.slice(value, [1, D], [slot, 0]), [D])
                    gain_pair = pl.reshape(gain, [2 * D])
                    result = _engram_gate_rows(
                        hidden_pair, key_pair, value_row, gain_pair, hidden_pair, row_sums, mask_zero_rows, 2,
                    )
                    pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, slot)
                    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, slot)
                    pair = pl.reshape(result, [1, 2 * D])
                    if mask_zero_rows:
                        # Prefill streams consecutive projection tiles through the gate.
                        pl.store(pair, [start * 2 + work, 0], out, cache=pl.CachePolicy.NOT_ALLOC_CLEAN)
                    else:
                        pl.store(pair, [start * 2 + work, 0], out)
                    pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, slot)
        for slot in pl.unroll(GATE_STAGES):
            pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, slot)
        pl.system.barrier(pipe=pl.PipeType.ALL)
    return out


@pl.jit
def l2_engram(
    ids: pl.Tensor[[TEST_LOOKUPS_DYN, 1], pl.INT32],
    table: pld.DistributedTensor[[2 * TEST_SHARD_ROWS, HEAD_DIM], pl.UINT8],
    scales: pld.DistributedTensor[[2 * TEST_SHARD_ROWS, HEAD_DIM // 32], pl.UINT8],
    wkv: pl.Tensor[[ENGRAM_K, ENGRAM_WEIGHT_N], pl.FP8E4M3FN],
    wkv_scale: pl.Tensor[[ENGRAM_K // 32, ENGRAM_WEIGHT_N], pl.FP8E8M0],
    weight: pl.Tensor[[HC_MULT, D], pl.FP32],
    x: pl.Tensor[[2, T_DYN, HC_MULT, D], pl.BF16],
    out: pl.Out[pl.Tensor[[2, T_DYN, HC_MULT, D], pl.BF16]],
):
    """Run both Engram layers through the full device path."""
    tokens = pl.tensor.dim(x, 1)
    kv0 = pl.create_tensor([tokens, KV_OUT], dtype=pl.BF16)
    kv1 = pl.create_tensor([tokens, KV_OUT], dtype=pl.BF16)
    engram_dual_project(
        ids, table, scales, TEST_SHARD_ROWS, wkv, wkv_scale, kv0, kv1, tokens, 1,
    )
    engram_gate_apply(kv0, weight, x[0], out[0], tokens)
    engram_gate_apply(kv1, weight, x[1], out[1], tokens)
    return out


@pl.jit
def l2_engram_two_bank(
    ids: pl.Tensor[[TEST_LOOKUPS_DYN, 1], pl.INT32],
    table: pld.DistributedTensor[[2 * TEST_SHARD_ROWS, HEAD_DIM], pl.UINT8],
    scales: pld.DistributedTensor[[2 * TEST_SHARD_ROWS, HEAD_DIM // 32], pl.UINT8],
    wkv: pl.Tensor[[2, ENGRAM_K, ENGRAM_WEIGHT_N], pl.FP8E4M3FN],
    wkv_scale: pl.Tensor[[2 * (ENGRAM_K // 32), ENGRAM_WEIGHT_N], pl.FP8E8M0],
    weight: pl.Tensor[[2, HC_MULT, D], pl.FP32],
    x: pl.Tensor[[2, T_DYN, HC_MULT, D], pl.BF16],
    out: pl.Out[pl.Tensor[[2, T_DYN, HC_MULT, D], pl.BF16]],
):
    """Run both Engram layers with distinct two-bank weights and scales."""
    tokens = pl.tensor.dim(x, 1)
    kv0 = pl.create_tensor([tokens, KV_OUT], dtype=pl.BF16)
    kv1 = pl.create_tensor([tokens, KV_OUT], dtype=pl.BF16)
    engram_dual_project(
        ids, table, scales, TEST_SHARD_ROWS, wkv, wkv_scale, kv0, kv1, tokens, 2,
    )
    engram_gate_apply(kv0, weight[0], x[0], out[0], tokens)
    engram_gate_apply(kv1, weight[1], x[1], out[1], tokens)
    return out


@pl.jit.host
def l3_engram(
    ids: pl.Tensor[[RANKS_DYN, TEST_LOOKUPS_DYN, 1], pl.INT32],
    wkv: pl.Tensor[[ENGRAM_K, ENGRAM_WEIGHT_N], pl.FP8E4M3FN],
    wkv_scale: pl.Tensor[[ENGRAM_K // 32, ENGRAM_WEIGHT_N], pl.FP8E8M0],
    weight: pl.Tensor[[HC_MULT, D], pl.FP32],
    x: pl.Tensor[[RANKS_DYN, 2, T_DYN, HC_MULT, D], pl.BF16],
    out: pl.Out[pl.Tensor[[RANKS_DYN, 2, T_DYN, HC_MULT, D], pl.BF16]],
):
    """Dispatch the full Engram validation on each participating rank."""
    table_buffer = pld.alloc_window_buffer(
        [2 * TEST_SHARD_ROWS, HEAD_DIM], dtype=pl.UINT8, memory_source="host", init="table",
    )
    scale_buffer = pld.alloc_window_buffer(
        [2 * TEST_SHARD_ROWS, HEAD_DIM // MX_GROUP], dtype=pl.UINT8, memory_source="host", init="scales",
    )
    for rank in pl.range(pld.world_size()):
        table = pld.window(table_buffer, [2 * TEST_SHARD_ROWS, HEAD_DIM], dtype=pl.UINT8)
        scales = pld.window(scale_buffer, [2 * TEST_SHARD_ROWS, HEAD_DIM // MX_GROUP], dtype=pl.UINT8)
        l2_engram(ids[rank], table, scales, wkv, wkv_scale, weight, x[rank], out[rank], device=rank)


@pl.jit.host
def l3_engram_two_bank(
    ids: pl.Tensor[[RANKS_DYN, TEST_LOOKUPS_DYN, 1], pl.INT32],
    wkv: pl.Tensor[[2, ENGRAM_K, ENGRAM_WEIGHT_N], pl.FP8E4M3FN],
    wkv_scale: pl.Tensor[[2 * (ENGRAM_K // 32), ENGRAM_WEIGHT_N], pl.FP8E8M0],
    weight: pl.Tensor[[2, HC_MULT, D], pl.FP32],
    x: pl.Tensor[[RANKS_DYN, 2, T_DYN, HC_MULT, D], pl.BF16],
    out: pl.Out[pl.Tensor[[RANKS_DYN, 2, T_DYN, HC_MULT, D], pl.BF16]],
):
    """Dispatch the distinct two-bank Engram validation on each participating rank."""
    table_buffer = pld.alloc_window_buffer(
        [2 * TEST_SHARD_ROWS, HEAD_DIM], dtype=pl.UINT8, memory_source="host", init="table",
    )
    scale_buffer = pld.alloc_window_buffer(
        [2 * TEST_SHARD_ROWS, HEAD_DIM // MX_GROUP], dtype=pl.UINT8, memory_source="host", init="scales",
    )
    for rank in pl.range(pld.world_size()):
        table = pld.window(table_buffer, [2 * TEST_SHARD_ROWS, HEAD_DIM], dtype=pl.UINT8)
        scales = pld.window(scale_buffer, [2 * TEST_SHARD_ROWS, HEAD_DIM // MX_GROUP], dtype=pl.UINT8)
        l2_engram_two_bank(ids[rank], table, scales, wkv, wkv_scale, weight, x[rank], out[rank], device=rank)



@pl.jit
def l2_engram_prefill(
    ids: pl.Tensor[[TEST_LOOKUPS_DYN, 1], pl.INT32],
    table: pld.DistributedTensor[[2 * TEST_SHARD_ROWS, HEAD_DIM], pl.UINT8],
    scales: pld.DistributedTensor[[2 * TEST_SHARD_ROWS, HEAD_DIM // MX_GROUP], pl.UINT8],
    wkv: pl.Tensor[[ENGRAM_K, ENGRAM_WEIGHT_N], pl.FP8E4M3FN],
    wkv_scale: pl.Tensor[[ENGRAM_K // MX_GROUP, ENGRAM_WEIGHT_N], pl.FP8E8M0],
    weight: pl.Tensor[[HC_MULT, D], pl.FP32],
    x: pl.InOut[pl.Tensor[[2, T_DYN, HC_MULT, D], pl.BF16]],
    pre_mix: pl.InOut[pl.Tensor[[2, T_DYN, HC_MULT], pl.FP32]],
):
    """Exercise the in-place prefill path including the masked gate and padding."""
    active = pl.tensor.dim(x, 1) - TEST_PREFILL_PAD
    for layer in pl.range(2):
        residual = x[layer]
        engram(
            ids, table, scales, layer, TEST_SHARD_ROWS, wkv, wkv_scale, weight,
            residual, residual, pre_mix[layer], active,
        )
    return x, pre_mix


@pl.jit.host
def l3_engram_prefill(
    ids: pl.Tensor[[RANKS_DYN, TEST_LOOKUPS_DYN, 1], pl.INT32],
    wkv: pl.Tensor[[ENGRAM_K, ENGRAM_WEIGHT_N], pl.FP8E4M3FN],
    wkv_scale: pl.Tensor[[ENGRAM_K // MX_GROUP, ENGRAM_WEIGHT_N], pl.FP8E8M0],
    weight: pl.Tensor[[HC_MULT, D], pl.FP32],
    x: pl.InOut[pl.Tensor[[RANKS_DYN, 2, T_DYN, HC_MULT, D], pl.BF16]],
    pre_mix: pl.InOut[pl.Tensor[[RANKS_DYN, 2, T_DYN, HC_MULT], pl.FP32]],
):
    """Run prefill with the same nonzero sharded fixture as decode."""
    table_buffer = pld.alloc_window_buffer(
        [2 * TEST_SHARD_ROWS, HEAD_DIM], dtype=pl.UINT8, memory_source="host", init="table",
    )
    scale_buffer = pld.alloc_window_buffer(
        [2 * TEST_SHARD_ROWS, HEAD_DIM // MX_GROUP], dtype=pl.UINT8, memory_source="host", init="scales",
    )
    for rank in pl.range(pld.world_size()):
        table = pld.window(table_buffer, [2 * TEST_SHARD_ROWS, HEAD_DIM], dtype=pl.UINT8)
        scales = pld.window(scale_buffer, [2 * TEST_SHARD_ROWS, HEAD_DIM // MX_GROUP], dtype=pl.UINT8)
        l2_engram_prefill(
            ids[rank], table, scales, wkv, wkv_scale, weight, x[rank], pre_mix[rank], device=rank,
        )


@pl.jit
def l2_initialize_engram(
    payload: pl.Tensor[[2 * TEST_SHARD_ROWS, HEAD_DIM], pl.UINT8],
    scales: pl.Tensor[[2 * TEST_SHARD_ROWS, HEAD_DIM // MX_GROUP], pl.UINT8],
    signal: pld.DistributedTensor[[RANKS_DYN], pl.INT32],
    table: pl.InOut[pld.DistributedTensor[[2 * TEST_SHARD_ROWS, HEAD_DIM], pl.UINT8]],
    table_scales: pl.InOut[pld.DistributedTensor[[2 * TEST_SHARD_ROWS, HEAD_DIM // MX_GROUP], pl.UINT8]],
):
    """Populate the Device lookup fixture before any rank gathers from it."""
    with pl.spmd(pl.system.available_aiv_count()):
        worker = pl.tile.get_block_idx()
        workers = pl.tile.get_block_num()
        for row in pl.range(worker, 2 * TEST_SHARD_ROWS, workers):
            values = pl.load(payload, [row, 0], [1, HEAD_DIM])
            codes = pl.load(scales, [row, 0], [1, MX_GROUP], valid_shape=[1, HEAD_DIM // MX_GROUP])
            table = pl.store(values, [row, 0], table)
            table_scales = pl.store(codes, [row, 0], table_scales)
    return table, table_scales


@pl.jit.host
def l3_engram_device(
    ids: pl.Tensor[[RANKS_DYN, TEST_LOOKUPS_DYN, 1], pl.INT32],
    payload: pl.Tensor[[RANKS_DYN, 2 * TEST_SHARD_ROWS, HEAD_DIM], pl.UINT8],
    scales: pl.Tensor[[RANKS_DYN, 2 * TEST_SHARD_ROWS, HEAD_DIM // MX_GROUP], pl.UINT8],
    wkv: pl.Tensor[[ENGRAM_K, ENGRAM_WEIGHT_N], pl.FP8E4M3FN],
    wkv_scale: pl.Tensor[[ENGRAM_K // 32, ENGRAM_WEIGHT_N], pl.FP8E8M0],
    weight: pl.Tensor[[HC_MULT, D], pl.FP32],
    x: pl.Tensor[[RANKS_DYN, 2, T_DYN, HC_MULT, D], pl.BF16],
    out: pl.Out[pl.Tensor[[RANKS_DYN, 2, T_DYN, HC_MULT, D], pl.BF16]],
):
    """Validate Device-backed lookup with nonzero per-rank fixture data."""
    ranks = pld.world_size()
    signal_buffer = pld.alloc_window_buffer([ranks], dtype=pl.INT32)
    table_buffer = pld.alloc_window_buffer([2 * TEST_SHARD_ROWS, HEAD_DIM], dtype=pl.UINT8)
    scales_buffer = pld.alloc_window_buffer([2 * TEST_SHARD_ROWS, HEAD_DIM // MX_GROUP], dtype=pl.UINT8)
    signal = pld.window(signal_buffer, [ranks], dtype=pl.INT32)
    for rank in pl.range(ranks):
        table = pld.window(table_buffer, [2 * TEST_SHARD_ROWS, HEAD_DIM], dtype=pl.UINT8)
        table_scales = pld.window(scales_buffer, [2 * TEST_SHARD_ROWS, HEAD_DIM // MX_GROUP], dtype=pl.UINT8)
        l2_initialize_engram(
            payload[rank], scales[rank], signal, table, table_scales, device=rank,
        )
    pld.tensor.barrier(signal)
    for rank in pl.range(ranks):
        table = pld.window(table_buffer, [2 * TEST_SHARD_ROWS, HEAD_DIM], dtype=pl.UINT8)
        table_scales = pld.window(scales_buffer, [2 * TEST_SHARD_ROWS, HEAD_DIM // MX_GROUP], dtype=pl.UINT8)
        l2_engram(ids[rank], table, table_scales, wkv, wkv_scale, weight, x[rank], out[rank], device=rank)


def build_tensor_specs(ranks, tokens, *, weight_slots=1, prefill=False):
    """Build the validation tensors and their sharded window payload."""
    from golden import TensorSpec
    from quant import pack_mx_b_scale

    generator = torch.Generator().manual_seed(17)
    group_size = ENGRAM_PARALLEL_SIZE or ranks
    active = tokens - TEST_PREFILL_PAD if prefill else tokens
    ids = build_random_engram_ids(ranks, tokens, active, group_size * TEST_SHARD_ROWS)
    heads = ids.view(ranks, len(M.engram_layer_ids), tokens, N_HASH_COLS)
    if active > 1:
        heads[:, :, 0] = -1
    payload_shape = (ranks, 2 * TEST_SHARD_ROWS, HEAD_DIM)
    payload = torch.randint(-16, 17, payload_shape, generator=generator).to(torch.float8_e4m3fn).view(torch.uint8)
    if prefill and active > 2:
        # A valid lookup can also return all zeros. Mix missing and valid heads on the last row.
        payload[:, ::TEST_SHARD_ROWS] = 0
        heads[:, :, 1] = 0
        heads[:, :, active - 1, ::2] = -1
    scale_shape = (ranks, 2 * TEST_SHARD_ROWS, HEAD_DIM // 32)
    scales = torch.randint(124, 131, scale_shape, generator=generator, dtype=torch.uint8)
    channels = torch.arange(0, ENGRAM_K, TEST_CHANNEL_STEP)
    if weight_slots == 1:
        # Include one nonzero weight channel in each K128 slice.
        active_weights = torch.randint(1, 9, (channels.numel(), KV_OUT), generator=generator).float() / 64
        weight_codes = torch.randint(124, 131, (ENGRAM_K // 32, KV_OUT), generator=generator, dtype=torch.uint8)
        packed_scales = pack_mx_b_scale(weight_codes).view(torch.float8_e8m0fnu)

        weights = torch.zeros(ENGRAM_K, KV_OUT, dtype=torch.uint8)
        weights[channels] = active_weights.to(torch.float8_e4m3fn).view(torch.uint8)
        weights, packed_scales = pack_engram_projection(weights.view(torch.float8_e4m3fn), packed_scales)
        gate_spec = TensorSpec("weight", [HC_MULT, D], torch.float32, init_value=1.0)
    else:
        weights = torch.zeros(weight_slots, ENGRAM_K, KV_OUT, dtype=torch.uint8)
        weight_codes = torch.randint(
            124, 131, (weight_slots, ENGRAM_K // 32, KV_OUT), generator=generator, dtype=torch.uint8,
        )
        for slot in range(weight_slots):
            active_weights = torch.randint(1, 9, (channels.numel(), KV_OUT), generator=generator).float() / 64
            if slot == 1:
                active_weights = -active_weights
            weights[slot, channels] = active_weights.to(torch.float8_e4m3fn).view(torch.uint8)
        packed_scales = pack_mx_b_scale(weight_codes).reshape(weight_slots * (ENGRAM_K // 32), KV_OUT)
        weights, packed_scales = pack_engram_projection(
            weights.view(torch.float8_e4m3fn), packed_scales.view(torch.float8_e8m0fnu),
        )
        gate_weight = torch.empty((weight_slots, HC_MULT, D), dtype=torch.float32)
        gate_weight[0].fill_(1.0)
        gate_weight[1].fill_(0.75)
        gate_spec = TensorSpec("weight", list(gate_weight.shape), gate_weight.dtype, init_value=gate_weight)

    def init_x():
        return torch.randn(ranks, 2, tokens, HC_MULT, D, generator=torch.Generator().manual_seed(9), dtype=torch.bfloat16)

    specs = [
        TensorSpec("ids", list(ids.shape), ids.dtype, init_value=ids),
        TensorSpec("wkv", list(weights.shape), weights.dtype, init_value=weights),
        TensorSpec("wkv_scale", list(packed_scales.shape), packed_scales.dtype, init_value=packed_scales),
        gate_spec,
        TensorSpec("x", [ranks, 2, tokens, HC_MULT, D], torch.bfloat16, init_value=init_x),
    ]
    if prefill:
        specs.append(TensorSpec("pre_mix", [ranks, 2, tokens, HC_MULT], torch.float32, init_value=1.0))
    else:
        specs.append(TensorSpec("out", [ranks, 2, tokens, HC_MULT, D], torch.bfloat16))
    return specs, payload, scales


def golden_engram(tensors, *, payload, scales):
    """Compute the full Engram residual from the same sharded table."""
    from quant import unpack_mx_b_scale

    hidden = tensors["x"].float()
    ranks, layers_count, tokens = hidden.shape[:3]
    row_ids = tensors["ids"].reshape(ranks, layers_count, tokens, N_HASH_COLS).long()
    valid = row_ids >= 0
    layers = torch.arange(layers_count).reshape(1, layers_count, 1, 1).expand_as(row_ids)[valid]
    selected = row_ids[valid]
    group_size = ENGRAM_PARALLEL_SIZE or ranks
    group_base = torch.arange(ranks).reshape(ranks, 1, 1, 1) // group_size * group_size
    owner = selected // TEST_SHARD_ROWS + group_base.expand_as(row_ids)[valid]
    address = layers * TEST_SHARD_ROWS + selected % TEST_SHARD_ROWS
    rows = payload[owner, address].view(torch.float8_e4m3fn).float()
    codes = scales[owner, address].int() - 127
    values = rows[:, ::TEST_CHANNEL_STEP]
    exponents = codes[:, ::TEST_CHANNEL_STEP // MX_GROUP]
    active = torch.zeros((*row_ids.shape, HEAD_DIM // TEST_CHANNEL_STEP), dtype=torch.float32)
    active[valid] = torch.ldexp(values, exponents)
    left = active.flatten(-2)

    channels = torch.arange(0, ENGRAM_K, TEST_CHANNEL_STEP)
    groups = channels // MX_GROUP
    if tensors["wkv"].ndim == 3:
        raw_weight_banks = tensors["wkv"].view(torch.uint8).view(2, ENGRAM_WEIGHT_N, ENGRAM_K)
        raw_scale_banks = tensors["wkv_scale"].view(torch.uint8).view(2, ENGRAM_K // 32, ENGRAM_WEIGHT_N)
        out_all = torch.empty_like(hidden)
        for slot in range(2):
            raw_weight = raw_weight_banks[slot].transpose(0, 1)[:, :KV_OUT]
            weights = raw_weight[channels].view(torch.float8_e4m3fn).float()
            scales_b = unpack_mx_b_scale(raw_scale_banks[slot])[:, :KV_OUT]
            right = torch.ldexp(weights, scales_b[groups].int() - 127)
            kv = (left[:, slot] @ right).bfloat16().float()
            keys = kv[..., :HC_MULT * D].unflatten(-1, (HC_MULT, D))
            value = kv[..., HC_MULT * D:]
            slot_hidden = hidden[:, slot]
            inverse = (
                torch.rsqrt(slot_hidden.square().mean(-1) + NORM_EPS)
                * torch.rsqrt(keys.square().mean(-1) + NORM_EPS)
            )
            dot = (slot_hidden * tensors["weight"][slot] * keys).sum(-1) * inverse * DOT_SCALE
            gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(CLAMP).sqrt(), dot))
            out_all[:, slot] = (slot_hidden + gate.unsqueeze(-1) * value.unsqueeze(-2)).bfloat16().float()
        tensors["out"].copy_(out_all)
        return

    raw_weight = tensors["wkv"].view(torch.uint8)
    raw_weight = raw_weight.view(ENGRAM_WEIGHT_N, ENGRAM_K).transpose(0, 1)[:, :KV_OUT]
    weights = raw_weight[channels].view(torch.float8_e4m3fn).float()
    scales_b = unpack_mx_b_scale(tensors["wkv_scale"].view(torch.uint8))[:, :KV_OUT]
    right = torch.ldexp(weights, scales_b[groups].int() - 127)
    kv = (left @ right).bfloat16().float()
    keys = kv[..., :HC_MULT * D].unflatten(-1, (HC_MULT, D))
    value = kv[..., HC_MULT * D:]
    inverse = torch.rsqrt(hidden.square().mean(-1) + NORM_EPS) * torch.rsqrt(keys.square().mean(-1) + NORM_EPS)
    dot = (hidden * tensors["weight"] * keys).sum(-1) * inverse * DOT_SCALE
    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(CLAMP).sqrt(), dot))
    tensors["out"].copy_((hidden + gate.unsqueeze(-1) * value.unsqueeze(-2)).bfloat16().float())


def golden_engram_prefill(tensors, *, payload, scales):
    """Apply the same residual formula in place and clear both padded outputs."""
    golden_engram({**tensors, "out": tensors["x"]}, payload=payload, scales=scales)
    tensors["x"][:, :, -TEST_PREFILL_PAD:] = 0
    tensors["pre_mix"][:, :, -TEST_PREFILL_PAD:] = 0


def compare_engram_prefill(actual, expected, **kwargs):
    """Check bypass rows, the last active row and the padded tail independently."""
    active = actual.shape[2] - TEST_PREFILL_PAD
    bypass = min(2, active - 1)
    if not torch.equal(actual[:, :, :bypass], expected[:, :, :bypass]):
        return False, "Zero-lookup rows must preserve the residual"
    if torch.count_nonzero(actual[:, :, active:]):
        return False, "Padded residual rows must be zero"
    return compare_engram_output(actual[:, :, :active], expected[:, :, :active], **kwargs)


def compare_engram_output(actual, expected, **kwargs):
    """Check the final token separately from the full Engram output."""
    from golden import ratio_allclose

    compare = ratio_allclose(atol=1e-3, rtol=1e-2)
    passed, detail = compare(actual, expected, **kwargs)
    if not passed:
        return passed, detail
    passed, detail = compare(actual[:, :, -1:], expected[:, :, -1:], **kwargs)
    return passed, f"Final token row:\n{detail}" if not passed else detail


if __name__ == "__main__":
    from functools import partial
    import subprocess
    import sys

    from golden import TensorSpec, ratio_allclose, run
    from golden.runner import _bench_enabled
    from pypto.ir import DistributedConfig

    parser = argparse.ArgumentParser(description="DeepSeek V4.1 full Engram validation")
    parser.add_argument("-p", "--platform", choices=["a5"], default="a5")
    parser.add_argument("-d", "--device", default="0,1", help="comma-separated IDs for 1, 2, 4, or 8 devices")
    parser.add_argument("--tokens", type=int, help="run one token count per layer and rank")
    parser.add_argument("--runtime-dir", help="reuse a CPU-prebuilt runtime")
    parser.add_argument("--golden-data", help="reuse frozen input/reference tensors")
    parser.add_argument("--save-data", action="store_true")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--two-bank", action="store_true", help="validate distinct two-bank weights and scales")
    parser.add_argument("--prefill", action="store_true", help="validate masked prefill with seven padded rows")
    parser.add_argument("--enable-chip-swimlane", type=int, nargs="?", const=1, default=0, choices=range(5))
    add_engram_arguments(parser, table_rows=False)
    args = parser.parse_args()

    device_ids = [int(d) for d in args.device.split(",")]
    if len(device_ids) not in (1, 2, 4, 8) or len(set(device_ids)) != len(device_ids):
        parser.error("provide 1, 2, 4, or 8 distinct device IDs")
    if min(device_ids) < 0:
        parser.error("device IDs must be nonnegative")
    validate_engram_group(parser, len(device_ids))
    if args.tokens is not None and args.tokens <= 0:
        parser.error("--tokens must be positive")
    if args.two_bank and ENGRAM_STORAGE == "device":
        parser.error("--two-bank requires host lookup storage")
    if args.prefill and (args.two_bank or ENGRAM_STORAGE != "host"):
        parser.error("--prefill uses one weight bank and host lookup storage")

    weight_slots = 2 if args.two_bank else 1
    if args.tokens is not None:
        token_counts = (args.tokens,)
    elif args.prefill:
        # Cross the initial half-block and exercise an odd, short second block.
        token_counts = (PREFILL_PROJ_TILE // 2 + 17,)
    elif args.runtime_dir or args.golden_data:
        token_counts = (8,)
    elif args.two_bank:
        token_counts = (16, 64, 129, 257)
    else:
        token_counts = (8, 32, 64, 81, 129, 257)
    for tokens in token_counts:
        print(f"[ENGRAM] Validating {tokens} token rows per layer and rank (weight_slots={weight_slots})", flush=True)
        capacity = tokens + TEST_PREFILL_PAD if args.prefill else tokens
        specs, payload, scales = build_tensor_specs(
            len(device_ids), capacity, weight_slots=weight_slots, prefill=args.prefill,
        )
        entry = l3_engram_two_bank if args.two_bank else l3_engram
        golden = golden_engram
        compare = {"out": compare_engram_output}
        if args.prefill:
            entry = l3_engram_prefill
            golden = golden_engram_prefill
            compare = {"x": compare_engram_prefill, "pre_mix": ratio_allclose(atol=0, rtol=0, max_error_ratio=0)}
        sources = None
        if ENGRAM_STORAGE == "device":
            entry = l3_engram_device
            specs[1:1] = [
                TensorSpec("payload", list(payload.shape), payload.dtype, init_value=payload),
                TensorSpec("scales", list(scales.shape), scales.dtype, init_value=scales),
            ]
        elif not args.compile_only:
            sources = {"table": list(payload.unbind(0)), "scales": list(scales.unbind(0))}
        # Ring zero holds two BF16 projections and their padded MXFP8 payloads and scales.
        padded_rows = (capacity + 255) // 256 * 256
        graph_bytes = 2 * padded_rows * (2 * KV_OUT + ENGRAM_K + ENGRAM_K // MX_GROUP)
        ring0_bytes = 1 << (graph_bytes - 1).bit_length() if graph_bytes > 256 * 1024**2 else 0
        with engram_projection_codegen():
            result = run(
                fn=entry,
                specs=specs,
                golden_fn=partial(golden, payload=payload, scales=scales),
                config={
                    "backend_type": "a5",
                    "execution_mode": False,
                    "ring_heap": (ring0_bytes, 0, 0, 0),
                    "distributed_config": DistributedConfig(device_ids=device_ids, num_sub_workers=0),
                    "enable_chip_swimlane": args.enable_chip_swimlane,
                },
                a5_default_runtime="host_build_graph",
                compile_only=args.compile_only,
                runtime_dir=args.runtime_dir,
                golden_data=args.golden_data,
                save_data=args.save_data,
                window_sources=sources,
                persistent=True,
                reset_persistent_windows=False,
                compare_fn=compare,
            )
        if not result.passed:
            raise SystemExit(result.error or 1)


    if (
        args.tokens is None
        and args.runtime_dir is None
        and args.golden_data is None
        and not args.save_data
        and not args.two_bank
        and not args.prefill
        and not args.enable_chip_swimlane
        and not _bench_enabled()
        and ENGRAM_STORAGE == "host"
    ):
        # Validate additional caller paths in fresh processes.
        for extra_args in (
            ("--prefill",),
            ("--two-bank",),
            ("--tokens", "257", "--engram-lookup", "device"),
        ):
            command = [
                sys.executable, __file__, "-p", args.platform, "-d", args.device,
                *extra_args,
                "--engram-parallel-size", str(args.engram_parallel_size),
            ]
            if args.compile_only:
                command.append("--compile-only")
            subprocess.run(command, check=True)
