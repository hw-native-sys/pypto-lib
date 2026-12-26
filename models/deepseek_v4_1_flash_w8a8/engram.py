# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""V4.1 Engram projection, and residual gating."""

import math
from pathlib import Path

import pypto.language as pl
import torch

from config import T_DYN, FLASH as M
from gemm import PREFILL_BF16_K_SUBTILE
from quant import unpack_bf16_nz


# model config
D = M.hidden_size
HC_MULT = M.hc_mult
N_HASH_COLS = (M.engram_max_ngram_size - 1) * M.engram_n_heads  # 24
HEAD_DIM = M.engram_head_dim  # 256
DICT_ROWS_PER_TOKEN = 2
ENGRAM_LAYERS = len(M.engram_layer_ids)
ENGRAM_K = N_HASH_COLS * HEAD_DIM  # 6144 flattened lookup width
KV_OUT = (HC_MULT + 1) * D  # 5 * 5120 = 25600
CLAMP = 1e-6
NORM_EPS = M.rms_norm_eps
D_INV = 1.0 / D
DOT_SCALE = D**-0.5

# tiling
T_TILE = 16
K_TILE = 128
N_TILE = 64
WIDEN_N_TILE = 256
WIDEN_STRIPS = 16
DECODE_ENGRAM_K_TILE = 256
DECODE_ENGRAM_N_TILE = 128
PREFILL_M_TILE = 128
PREFILL_MIN_ROWS = 1024
D_TILE = 512
ROT_TILE = 32
ROT_M_TILE = 64
ROT_WORKER_TILE = 24


@pl.jit.inline(auto_scope=False)
def restore_wave(
    table: pl.Tensor,
    inverse: pl.Tensor,
    lookup: pl.Tensor,
):
    """Restore both Engram layers into the resident projection input, including zero padding."""
    encoded = pl.read(inverse, [0])
    if encoded > 0:
        count = encoded - 1
        capacity = pl.tensor.dim(lookup, 1)
        flat = pl.reshape(lookup, [ENGRAM_LAYERS * capacity * N_HASH_COLS, HEAD_DIM])
        workers = pl.min(ENGRAM_LAYERS * capacity, pl.system.available_aiv_count())
        with pl.spmd(workers, name_hint="prefill_engram_restore"):
            worker = pl.tile.get_block_idx()
            for block in pl.range(worker, ENGRAM_LAYERS * capacity, workers):
                token = block % capacity
                if token < count:
                    start = ((block // capacity) * count + token) * N_HASH_COLS + 1
                    for head in pl.range(N_HASH_COLS):
                        row = pl.read(inverse, [start + head])
                        value = pl.load(table, [row, 0], [1, HEAD_DIM])
                        pl.store(value, [block * N_HASH_COLS + head, 0], flat)
                else:
                    zeros = pl.tile.full([N_HASH_COLS, HEAD_DIM], dtype=pl.BF16, value=0.0)
                    pl.store(zeros, [block * N_HASH_COLS, 0], flat)
    return lookup


@pl.jit.inline
def engram_cast_to_fp32(source: pl.Tensor, output: pl.Tensor):
    """Widen contiguous strips of dense KV, allowing a tile to span tokens."""
    rows = pl.tensor.dim(source, 0)
    strips = rows * (KV_OUT // WIDEN_N_TILE)
    source_flat = pl.reshape(source, [strips, WIDEN_N_TILE])
    output_flat = pl.reshape(output, [strips, WIDEN_N_TILE])
    blocks = (strips + WIDEN_STRIPS - 1) // WIDEN_STRIPS
    workers = pl.max(1, pl.min(pl.min(blocks, 32), pl.system.available_aiv_count()))
    for worker in pl.spmd(workers, name_hint="engram_widen"):
        for block in pl.range(worker, blocks, workers):
            start = block * WIDEN_STRIPS
            valid_strips = pl.min(WIDEN_STRIPS, strips - start)
            value = pl.slice(
                source_flat, [WIDEN_STRIPS, WIDEN_N_TILE], [start, 0], valid_shape=[valid_strips, WIDEN_N_TILE]
            )
            widened = pl.cast(value, pl.FP32)
            output_flat[start:start + WIDEN_STRIPS, 0:WIDEN_N_TILE] = pl.set_validshape(
                widened, valid_strips, WIDEN_N_TILE
            )
    return output


@pl.jit.inline(auto_scope=False)
def engram_unrotate(
    source: pl.Tensor,
    rotation: pl.Tensor[[D // 32, 32, 32], pl.FP32],
    output: pl.Tensor,
):
    """Map rotated residual streams into the original Engram key and gate basis."""
    rows = pl.tensor.dim(source, 0) * HC_MULT
    source_flat = pl.reshape(source, [rows, D])
    output_flat = pl.reshape(output, [rows, D])
    rotation_flat = pl.reshape(rotation, [D, 32])
    workers = pl.max(1, pl.min(pl.min(D // 32, 32), pl.system.available_aiv_count()))
    for worker in pl.spmd(workers, name_hint="engram_unrotate"):
        for block in pl.range(worker, D // 32, workers):
            column = block * 32
            rot_block = pl.load(rotation_flat, [column, 0], [32, 32])
            replicas = pl.tile.full([32, 256], dtype=pl.FP32, value=0.0)
            for copy_id in pl.unroll(8):
                replicas = pl.tile.assemble(replicas, rot_block, [0, copy_id * 32])
            for row in pl.range(0, rows, 16):
                valid_rows = pl.min(16, rows - row)
                value = pl.load(source_flat, [row, column], [16, 32], valid_shape=[valid_rows, 32])
                padded = pl.set_validshape(pl.fillpad(value, pad_value=pl.PadValue.zero), 16, 32)
                result = pl.tile.full([32, 16], dtype=pl.FP32, value=0.0)
                temporary = pl.create_tile([256, 32], dtype=pl.FP32)
                for half in pl.unroll(2):
                    batch = pl.tile.slice(padded, [8, 32], [half * 8, 0])
                    product = pl.col_expand_mul(replicas, pl.reshape(batch, [1, 256]))
                    dots = pl.reshape(product, [256, 32])
                    summed = pl.reshape(pl.row_sum(dots, tmp_tile=temporary), [32, 8])
                    result = pl.tile.assemble(result, summed, [0, half * 8])
                row_major = pl.tile.transpose(result, 0, 1)
                output_flat = pl.store(pl.set_validshape(row_major, valid_rows, 32), [row, column], output_flat)
    return output


@pl.jit.inline(auto_scope=False)
def prefill_engram_unrotate(source: pl.Tensor, rotation: pl.Tensor, output: pl.Tensor):
    """Apply each FP32 rotation block to a panel of residual streams on Cube."""
    rows = pl.tensor.dim(source, 0) * HC_MULT
    source_flat = pl.reshape(source, [rows, D])
    output_flat = pl.reshape(output, [rows, D])
    rotation_flat = pl.reshape(rotation, [D, ROT_TILE])
    workers = pl.max(1, pl.min(pl.min(D // ROT_TILE, ROT_WORKER_TILE), pl.system.available_cluster_count()))
    for worker in pl.spmd(workers, name_hint="engram_unrotate_cube"):
        for block in pl.range(worker, D // ROT_TILE, workers):
            column = block * ROT_TILE
            weight = pl.load(rotation_flat, [column, 0], [ROT_TILE, ROT_TILE], target_memory=pl.MemorySpace.Mat)
            weight_t = pl.tile.transpose_view(weight)
            for row in pl.pipeline(0, rows, ROT_M_TILE, stage=2):
                valid_rows = pl.min(ROT_M_TILE, rows - row)
                value = pl.load(source_flat, [row, column], [ROT_M_TILE, ROT_TILE], valid_shape=[valid_rows, ROT_TILE])
                result = pl.tile.matmul(value, weight_t)
                result = pl.set_validshape(result, valid_rows, ROT_TILE)
                pl.store(result, [row, column], output_flat)
    return output


@pl.jit.inline
def engram_gate(
    kv: pl.Tensor,
    weight: pl.Tensor[[HC_MULT, D], pl.FP32],
    original_query: pl.Tensor,
    x: pl.Tensor,
    out: pl.Tensor,
    output_fp32: pl.constexpr,
    kv_bf16: pl.constexpr,
):
    """Gate projected keys and values into each residual stream copy."""
    t_dim = pl.tensor.dim(kv, 0)
    x_flat = pl.reshape(x, [t_dim, HC_MULT * D])
    query_flat = pl.reshape(original_query, [t_dim, HC_MULT * D])
    out_flat = pl.reshape(out, [t_dim, HC_MULT * D])
    t_blocks = (t_dim + T_TILE - 1) // T_TILE
    gate_tiles = t_blocks * HC_MULT
    gate_workers = pl.max(1, pl.min(gate_tiles, pl.system.available_aiv_count()))
    for gate_worker in pl.spmd(gate_workers, name_hint="engram_gate"):
        for block in pl.range(gate_worker, gate_tiles, gate_workers):
            t0 = (block // HC_MULT) * T_TILE
            c = block % HC_MULT
            valid_rows = pl.min(T_TILE, t_dim - t0)
            reduction_tmp = pl.create_tile([T_TILE, D_TILE], dtype=pl.FP32)
            # Reduction accumulators have 32-byte aligned rows.
            sq_x = pl.tile.full([1, T_TILE], dtype=pl.FP32, value=0.0)
            sq_k = pl.tile.full([1, T_TILE], dtype=pl.FP32, value=0.0)
            dot = pl.tile.full([1, T_TILE], dtype=pl.FP32, value=0.0)
            for d0 in pl.range(0, D, D_TILE):
                x_raw = pl.load(query_flat, [t0, c * D + d0], [T_TILE, D_TILE], valid_shape=[valid_rows, D_TILE])
                key_raw = pl.load(kv, [t0, c * D + d0], [T_TILE, D_TILE], valid_shape=[valid_rows, D_TILE])
                if kv_bf16:
                    key_raw = pl.cast(key_raw, pl.FP32)
                key_d = pl.set_validshape(pl.fillpad(key_raw, pad_value=pl.PadValue.zero), T_TILE, D_TILE)
                x_d = pl.set_validshape(pl.fillpad(x_raw, pad_value=pl.PadValue.zero), T_TILE, D_TILE)
                sq_x = pl.add(sq_x, pl.reshape(pl.row_sum(pl.mul(x_d, x_d), reduction_tmp), [1, T_TILE]))
                sq_k = pl.add(sq_k, pl.reshape(pl.row_sum(pl.mul(key_d, key_d), reduction_tmp), [1, T_TILE]))
                w_d = pl.load(weight, [c, d0], [1, D_TILE])
                xw_d = pl.col_expand_mul(x_d, w_d)
                dot = pl.add(dot, pl.reshape(pl.row_sum(pl.mul(xw_d, key_d), reduction_tmp), [1, T_TILE]))
            query_variance = pl.add(pl.mul(sq_x, D_INV), NORM_EPS)
            key_variance = pl.add(pl.mul(sq_k, D_INV), NORM_EPS)
            rsqrt_tmp = pl.create_tile([1, T_TILE], dtype=pl.FP32)
            inv_x = pl.tile.rsqrt(query_variance, rsqrt_tmp, high_precision=True)
            inv_k = pl.tile.rsqrt(key_variance, rsqrt_tmp, high_precision=True)
            dot = pl.mul(pl.mul(pl.mul(dot, inv_x), inv_k), DOT_SCALE)
            root = pl.sqrt(pl.maximum(pl.abs(dot), CLAMP))
            nonnegative = pl.cmps(dot, 0.0, cmp_type=5)
            signed = pl.tile.select(nonnegative, root, pl.neg(root))
            gate = pl.reshape(pl.recip(pl.add(pl.exp(pl.neg(signed)), 1.0)), [T_TILE, 1])
            for d0 in pl.range(0, D, D_TILE):
                output_source = pl.load(x_flat, [t0, c * D + d0], [T_TILE, D_TILE], valid_shape=[valid_rows, D_TILE])
                output_value = pl.load(kv, [t0, HC_MULT * D + d0], [T_TILE, D_TILE], valid_shape=[valid_rows, D_TILE])
                if kv_bf16:
                    output_value = pl.cast(output_value, pl.FP32)
                gated = pl.row_expand_mul(output_value, gate)
                y = pl.add(output_source, gated)
                y_bf16 = pl.cast(y, target_type=pl.BF16, mode="rint")
                if output_fp32:
                    y_rounded = pl.cast(y_bf16, pl.FP32)
                    pl.store(pl.set_validshape(y_rounded, valid_rows, D_TILE), [t0, c * D + d0], out_flat)
                else:
                    pl.store(pl.set_validshape(y_bf16, valid_rows, D_TILE), [t0, c * D + d0], out_flat)
    return out


@pl.jit.inline(auto_scope=False)
def engram_project_nz(
    lookup: pl.Tensor,
    weight: pl.Tensor[[ENGRAM_K, KV_OUT], pl.BF16, pl.NZ],
    output: pl.Tensor,
    tokens: pl.Scalar[pl.INT32],
    row_tile: pl.constexpr,
    n_tile: pl.constexpr,
    k_tile: pl.constexpr,
    columns_first: pl.constexpr,
    k_subtile: pl.constexpr,
):
    """Project token tiles from a resident BF16 NZ matrix."""
    row_blocks = (tokens + row_tile - 1) // row_tile
    projection_tasks = KV_OUT // n_tile
    if columns_first:
        projection_tasks = projection_tasks * row_blocks
    workers = pl.max(1, pl.min(projection_tasks, pl.system.available_cluster_count()))
    for worker in pl.spmd(workers, name_hint="engram_projection"):
        if not columns_first:
            # Decode and short-prefill stream the 314.6 MB NZ weight exactly once;
            # bypass the cache so it does not thrash the resident working set.
            pl.set_cache_policy(weight, pl.CachePolicy.BYPASS)
        if columns_first:
            panel_start = 0
            panel_step = 1
        else:
            panel_start = worker
            panel_step = workers
        for panel in pl.range(panel_start, KV_OUT // n_tile, panel_step):
            col = pl.max(0, panel) * n_tile
            if columns_first:
                # Distribute consecutive row tiles of the same weight panel across workers.
                first_row_tile = (worker + workers - (panel * row_blocks) % workers) % workers
                row_step = workers
            else:
                first_row_tile = 0
                row_step = 1
            for row_block in pl.range(first_row_tile, row_blocks, row_step):
                row = row_block * row_tile
                rows = pl.min(row_tile, tokens - row)
                seed = pl.tile.create([row_tile, n_tile], dtype=pl.FP32, target_memory=pl.MemorySpace.Acc, compact=True)
                acc = pl.set_validshape(seed, rows, n_tile)
                if k_subtile > 0:
                    for k in pl.pipeline(0, ENGRAM_K, k_tile, stage=2):
                        a_panel = pl.load(lookup, [row, k], [row_tile, k_tile], valid_shape=[rows, k_tile],
                                          target_memory=pl.MemorySpace.Mat)
                        b_panel = pl.load(weight, [k, col], [k_tile, n_tile], target_memory=pl.MemorySpace.Mat)
                        for inner_k in pl.pipeline(0, k_tile, k_subtile, stage=2):
                            a = pl.tile.slice(a_panel, [row_tile, k_subtile], [0, inner_k])
                            b = pl.tile.slice(b_panel, [k_subtile, n_tile], [inner_k, 0])
                            acc = pl.matmul_acc(acc, a, b, init_cond=(k + inner_k == 0))
                else:
                    for k in pl.pipeline(0, ENGRAM_K, k_tile, stage=4):
                        source = pl.load(lookup, [row, k], [row_tile, k_tile], valid_shape=[rows, k_tile])
                        weights = pl.load(weight, [k, col], [k_tile, n_tile], target_memory=pl.MemorySpace.Mat)
                        acc = pl.matmul_acc(acc, source, weights, init_cond=(k == 0))
                pl.store(pl.set_validshape(acc, rows, n_tile), [row, col], output)
    return output


def make_engram_from_rows(*, prefill):
    @pl.jit.inline(auto_scope=False)
    def engram_from_rows(
        lookup: pl.Tensor,
        wkv_weight: pl.Tensor[[ENGRAM_K, KV_OUT], pl.BF16, pl.NZ],
        weight: pl.Tensor[[HC_MULT, D], pl.FP32],
        rotation: pl.Tensor[[D // 32, 32, 32], pl.FP32],
        x: pl.Tensor,
        out: pl.Tensor,
    ):
        """Project host-gathered BF16 rows and gate the FP32 residual stream."""
        tokens = pl.tensor.dim(x, 0)
        kv = pl.create_tensor([tokens, KV_OUT], dtype=pl.BF16)
        if prefill and tokens >= PREFILL_MIN_ROWS:
            engram_project_nz(lookup, wkv_weight, kv, tokens, PREFILL_M_TILE, N_TILE, K_TILE, True, PREFILL_BF16_K_SUBTILE)
        elif not prefill and tokens == 1:
            engram_project_nz(lookup, wkv_weight, kv, tokens, T_TILE, DECODE_ENGRAM_N_TILE, DECODE_ENGRAM_K_TILE, False, 0)
        else:
            engram_project_nz(lookup, wkv_weight, kv, tokens, 64, N_TILE, K_TILE, False, 0)
        pl.dump_tag(kv)
        if prefill:
            original_query = pl.create_tensor([tokens, HC_MULT, D], dtype=pl.FP32)
            if tokens >= PREFILL_MIN_ROWS:
                prefill_engram_unrotate(x, rotation, original_query)
            else:
                engram_unrotate(x, rotation, original_query)
            pl.dump_tag(original_query)
            engram_gate(kv, weight, original_query, x, out, output_fp32=True, kv_bf16=True)
        else:
            original_query = pl.create_tensor([tokens, HC_MULT, D], dtype=pl.FP32)
            if tokens == 1:
                engram_unrotate(x, rotation, original_query)
                pl.dump_tag(original_query)
                engram_gate(kv, weight, original_query, x, out, output_fp32=True, kv_bf16=True)
            else:
                kv_fp32 = pl.create_tensor([tokens, KV_OUT], dtype=pl.FP32)
                engram_cast_to_fp32(kv, kv_fp32)
                engram_unrotate(x, rotation, original_query)
                pl.dump_tag(original_query)
                engram_gate(kv_fp32, weight, original_query, x, out, output_fp32=True, kv_bf16=False)
        return out

    return engram_from_rows


engram_from_rows = make_engram_from_rows(prefill=False)
prefill_engram_from_rows = make_engram_from_rows(prefill=True)


@pl.jit(auto_scope=False)
def l2_engram(
    lookup: pl.Tensor[[T_DYN, ENGRAM_K], pl.BF16],
    wkv_weight: pl.Tensor[[ENGRAM_K, KV_OUT], pl.BF16, pl.NZ],
    weight: pl.Tensor[[HC_MULT, D], pl.FP32],
    rotation: pl.Tensor[[D // 32, 32, 32], pl.FP32],
    source: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    output: pl.Out[pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32]],
):
    lookup.bind_dynamic(0, T_DYN)
    source.bind_dynamic(0, T_DYN)
    output.bind_dynamic(0, T_DYN)
    engram_from_rows(lookup, wkv_weight, weight, rotation, source, output)
    return output


@pl.jit(auto_scope=False)
def l2_prefill_engram(
    lookup: pl.Tensor[[T_DYN, ENGRAM_K], pl.BF16],
    wkv_weight: pl.Tensor[[ENGRAM_K, KV_OUT], pl.BF16, pl.NZ],
    weight: pl.Tensor[[HC_MULT, D], pl.FP32],
    rotation: pl.Tensor[[D // 32, 32, 32], pl.FP32],
    source: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    output: pl.Out[pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32]],
):
    lookup.bind_dynamic(0, T_DYN)
    source.bind_dynamic(0, T_DYN)
    output.bind_dynamic(0, T_DYN)
    prefill_engram_from_rows(lookup, wkv_weight, weight, rotation, source, output)
    return output


def engram_token_windows(tokens: torch.Tensor, preceding: torch.Tensor, pad_id: int) -> torch.Tensor:
    """Build current-token-first n-grams for one chunk from compressed token IDs."""
    if tokens.ndim != 1 or preceding.ndim != 1:
        raise ValueError("Engram inputs must be one-dimensional compressed token IDs")
    if tokens.dtype != torch.int64 or preceding.dtype != torch.int64:
        raise ValueError("Compressed token IDs must be int64")
    depth = M.engram_max_ngram_size
    if not tokens.numel():
        return tokens.new_empty((0, depth))
    tail = preceding[-(depth - 1):]
    padding = tokens.new_full((depth - 1 - tail.numel(),), pad_id)
    sequence = torch.cat((padding, tail, tokens))
    return sequence.unfold(0, depth, 1).flip((-1,))


def engram_hash_rows(recent: torch.Tensor, multipliers: torch.Tensor, primes: torch.Tensor) -> torch.Tensor:
    """Map current-first compressed n-grams to per-layer embedding row IDs."""
    depth, layers = M.engram_max_ngram_size, ENGRAM_LAYERS
    if recent.ndim != 2 or recent.shape[1] != depth:
        raise ValueError("Provide one complete n-gram window per token")
    if multipliers.shape != (layers, depth) or primes.shape != (layers, N_HASH_COLS):
        raise ValueError("Invalid per-layer Engram multiplier or prime dimensions")
    if any(t.dtype != torch.int64 for t in (recent, multipliers, primes)):
        raise ValueError("Engram hash arithmetic requires int64 inputs")
    products = recent[None, :, :] * multipliers[:, None, :]
    rolling = products[..., 0]
    parts = []
    for shift in range(1, depth):
        rolling = torch.bitwise_xor(rolling, products[..., shift])
        start = (shift - 1) * M.engram_n_heads
        parts.append(rolling[..., None] % primes[:, None, start:start + M.engram_n_heads])
    return torch.cat(parts, dim=-1) + (primes.cumsum(-1) - primes)[:, None, :]


def dequantize_engram_rows(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Decode selected INT8 table rows with one FP32 scale per group of 32."""
    if codes.ndim != 2 or codes.shape[1] != HEAD_DIM or codes.dtype != torch.int8:
        raise ValueError("Expected INT8 Engram rows with the configured head width")
    if scales.shape != (codes.shape[0], HEAD_DIM // 32) or scales.dtype != torch.float32:
        raise ValueError("Expected FP32 scales for every group of 32 Engram elements")
    return (codes.unflatten(-1, (-1, 32)) * scales.unsqueeze(-1)).bfloat16().flatten(1)


def prepare_engram_wave(hashes, capacity, read_rows):
    """Pack layer/token/head hashes. read_rows(layer_id, row_ids) supplies BF16 embeddings."""
    if capacity <= 0 or hashes.ndim != 3 or hashes.shape[0] != ENGRAM_LAYERS or hashes.shape[2] != N_HASH_COLS:
        raise ValueError("Expect Engram hashes with shape [layers, active tokens, hash heads]")
    count = hashes.shape[1]
    if count > capacity:
        raise ValueError("Active Engram rows exceed the Prefill capacity")
    if not count:
        return {"engram_inverse": torch.ones(1, dtype=torch.int32)}
    limit = capacity * DICT_ROWS_PER_TOKEN
    if hashes.numel() <= limit or torch.unique(hashes[0, :, 0]).numel() * 2 <= count:
        unique, inverse, size = [], [], 0
        for layer_ids in hashes:
            rows, indices = torch.unique(layer_ids.flatten(), sorted=True, return_inverse=True)
            if size + rows.numel() > limit:
                break
            unique.append(rows)
            inverse.append(indices.int() + size)
            size += rows.numel()
        else:
            table = torch.cat([read_rows(layer, rows) for layer, rows in zip(M.engram_layer_ids, unique, strict=True)])
            header = torch.tensor([count + 1], dtype=torch.int32)
            return {"engram_unique": table, "engram_inverse": torch.cat([header, *inverse])}
    lookup = torch.zeros((ENGRAM_LAYERS, capacity, ENGRAM_K), dtype=torch.bfloat16)
    for slot, layer in enumerate(M.engram_layer_ids):
        lookup[slot, :count] = read_rows(layer, hashes[slot].flatten()).reshape(count, ENGRAM_K)
    return {"engram_lookup": lookup, "engram_inverse": torch.zeros(1, dtype=torch.int32)}


def golden_engram(tensors, *, packed_weight=False):
    """Project real host rows, unrotate queries and gate the rotated value residual."""
    source = tensors["source"].float()
    tokens = source.shape[0]
    weight = tensors["wkv_weight"]
    if packed_weight:
        weight = unpack_bf16_nz(weight)
    projection = (tensors["lookup"].float() @ weight.float()).bfloat16().float()
    key = projection[:, :HC_MULT * D].reshape(tokens, HC_MULT, D)
    value = projection[:, HC_MULT * D:]
    original = torch.einsum("thbi,boi->thbo", source.reshape(tokens, HC_MULT, D // 32, 32),
                            tensors["rotation"]).reshape_as(source)
    inv_query = torch.rsqrt(original.square().mean(-1) + NORM_EPS)
    inv_key = torch.rsqrt(key.square().mean(-1) + NORM_EPS)
    dot = (original * tensors["weight"] * key).sum(-1) * inv_query * inv_key * DOT_SCALE
    signed = torch.copysign(dot.abs().clamp_min(CLAMP).sqrt(), dot)
    gate = signed.sigmoid().unsqueeze(-1)
    tensors["output"].copy_((source + gate * value.unsqueeze(1)).bfloat16().float())


@pl.jit
def validate_rotation(
    source: pl.Tensor[[16, HC_MULT, D], pl.FP32],
    rotation: pl.Tensor[[D // 32, 32, 32], pl.FP32],
    output: pl.Out[pl.Tensor[[16, HC_MULT, D], pl.FP32]],
):
    engram_unrotate(source, rotation, output)
    return output


WAVE_ROWS = 16


@pl.jit
def _validate_restore_wave(
    table: pl.Tensor[[WAVE_ROWS * DICT_ROWS_PER_TOKEN, HEAD_DIM], pl.BF16],
    inverse: pl.Tensor[[1 + ENGRAM_LAYERS * WAVE_ROWS * N_HASH_COLS], pl.INT32],
    lookup: pl.InOut[pl.Tensor[[ENGRAM_LAYERS, WAVE_ROWS, ENGRAM_K], pl.BF16]],
):
    return restore_wave(table, inverse, lookup)


def validate_restore_wave(config, compile_only):
    from golden import TensorSpec, run

    def read_rows(layer, ids):
        return (3 * ids[:, None] + layer + torch.arange(HEAD_DIM)).bfloat16()

    for mode, count in (("compact", 11), ("dense", 11), ("empty", 0)):
        hashes = torch.arange(ENGRAM_LAYERS * count * N_HASH_COLS).reshape(ENGRAM_LAYERS, count, N_HASH_COLS)
        if mode == "compact":
            hashes %= 4
        wave = prepare_engram_wave(hashes, WAVE_ROWS, read_rows)
        expected = torch.zeros(ENGRAM_LAYERS, WAVE_ROWS, ENGRAM_K, dtype=torch.bfloat16)
        for slot, layer in enumerate(M.engram_layer_ids):
            expected[slot, :count] = read_rows(layer, hashes[slot].flatten()).reshape(count, ENGRAM_K)
        table = torch.zeros(WAVE_ROWS * DICT_ROWS_PER_TOKEN, HEAD_DIM, dtype=torch.bfloat16)
        if "engram_unique" in wave:
            table[:len(wave["engram_unique"])] = wave["engram_unique"]
        inverse = torch.zeros(1 + ENGRAM_LAYERS * WAVE_ROWS * N_HASH_COLS, dtype=torch.int32)
        indices = wave["engram_inverse"]
        inverse[:len(indices)] = indices
        if indices[0].item() != (0 if mode == "dense" else count + 1):
            raise ValueError(f"Unexpected {mode} wave marker")
        lookup = wave.get("engram_lookup", torch.full_like(expected, -43))
        specs = [TensorSpec(name, list(value.shape), value.dtype, init_value=value)
                 for name, value in (("table", table), ("inverse", inverse), ("lookup", lookup))]

        def golden_wave(tensors):
            tensors["lookup"].copy_(expected)

        result = run(_validate_restore_wave, specs, golden_fn=golden_wave, config=config, compile_only=compile_only,
                     rtol=0, atol=0)
        if not result.passed:
            raise RuntimeError(result.error)
        yield dict(case=mode, passed=True, work_dir=str(result.work_dir))


if __name__ == "__main__":
    import argparse
    import json
    from functools import partial

    from golden import TensorSpec, ratio_allclose, run

    from quant import pack_bf16_nz

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-p", "--platform", choices=["a2a3"], default="a2a3")
    parser.add_argument("--sim", action="store_true")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--mode", choices=["wave", "rotation", "full", "all"], default="all")
    parser.add_argument("--tokens", type=int, choices=[1, 2, 33, 8192], default=33)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    generator = torch.Generator().manual_seed(4141)
    rotation_shape = [D // 32, 32, 32]
    blocks = torch.randn(*rotation_shape, generator=generator) / math.sqrt(32)
    rotation_spec = TensorSpec("rotation", rotation_shape, torch.float32, init_value=blocks)
    config = {"backend_type": args.platform, "execution_mode": args.sim, "device_id": args.device}

    def golden_rotation(tensors):
        value = tensors["source"].double().reshape(16, HC_MULT, D // 32, 32)
        reference = torch.einsum("thbi,boi->thbo", value, tensors["rotation"].double())
        tensors["output"].copy_(reference.reshape(16, HC_MULT, D))

    records = list(validate_restore_wave(config, args.compile_only)) if args.mode in ("wave", "all") else []
    if args.mode in ("rotation", "all"):
        source = torch.randn(16, HC_MULT, D, generator=generator)
        specs = [
            TensorSpec("source", [16, HC_MULT, D], torch.float32, init_value=source),
            rotation_spec,
            TensorSpec("output", [16, HC_MULT, D], torch.float32),
        ]
        result = run(
            fn=validate_rotation,
            specs=specs,
            golden_fn=golden_rotation,
            compare_fn={"output": ratio_allclose(atol=2e-6, rtol=2e-6, max_error_ratio=0.0)},
            config=config,
            compile_only=args.compile_only,
        )
        if not result.passed:
            raise SystemExit(result.error or 1)
        records.append(dict(case="rotation", passed=result.passed, work_dir=str(result.work_dir)))
    if args.mode in ("full", "all"):
        tokens = args.tokens
        source = torch.randn(tokens, HC_MULT, D, generator=generator)
        lookup = torch.randn(tokens, ENGRAM_K, dtype=torch.bfloat16, generator=generator)

        def synthetic_projection():
            projection = torch.empty(ENGRAM_K, KV_OUT, dtype=torch.bfloat16)
            projection.uniform_(-0.02, 0.02, generator=generator)
            return pack_bf16_nz(projection)

        weight = torch.rand(HC_MULT, D, generator=generator) + 0.5
        projection_spec = TensorSpec("wkv_weight", [ENGRAM_K, KV_OUT], torch.bfloat16, synthetic_projection)
        specs = [
            TensorSpec("lookup", [tokens, ENGRAM_K], torch.bfloat16, init_value=lookup),
            projection_spec,
            TensorSpec("weight", [HC_MULT, D], torch.float32, init_value=weight),
            rotation_spec,
            TensorSpec("source", [tokens, HC_MULT, D], torch.float32, init_value=source),
            TensorSpec("output", [tokens, HC_MULT, D], torch.float32),
        ]
        for phase, entry in (("decode", l2_engram), ("prefill", l2_prefill_engram)):
            result = run(
                fn=entry,
                specs=specs,
                golden_fn=partial(golden_engram, packed_weight=True),
                compare_fn={"output": ratio_allclose(atol=0.003, rtol=0.03, max_error_ratio=0.005)},
                config=config,
                compile_only=args.compile_only,
            )
            if not result.passed:
                raise RuntimeError(result.error)
            records.append(dict(phase=phase, tokens=tokens, passed=result.passed, work_dir=str(result.work_dir)))
    if args.report:
        args.report.write_text(json.dumps(dict(cases=records), indent=2) + "\n")
