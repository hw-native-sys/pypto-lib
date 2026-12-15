# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Shared V4.1 Q/KV projection, normalization, and RoPE stages."""

import pypto.language as pl
import torch

from config import BF16_QA_KV, T_DYN, TP_SIZE, FLASH as M
from gemm import (
    gemm_int8_pair_columns, gemm_int8_tiled_nz, golden_dynamic_int8, make_gemm_bf16_native,
    prefill_gemm_int8_reuse_weight,
)
from quant import (
    _quantize_prefill_rows, _tile_rsqrt_for_norm, normalize_quantize_prefill_projection,
    normalize_quantize_projection_activation, quantize_projection_activation_5120,
)
from rmsnorm import golden_rms_norm, rms_norm

# model config
ROPE_DIM = M.qk_rope_head_dim
NOPE_DIM = M.head_dim - ROPE_DIM

# tiling
QB_PAIR_ROW_TILE = 16
QB_PAIR_N_TILE = 512
QB_PAIR_K_TILE = 128
ROPE_WORKER_LIMIT = 48
TOKEN_ROPE_ROWS_TILE = 16


def make_pipelined_token_rope(capacity, head_dim, *, name_hint, inplace):
    """Rotate single-head rows in double-buffered token tiles."""
    nope = head_dim - 64
    load_start = nope if inplace else 0
    load_width = head_dim - load_start
    rows = TOKEN_ROPE_ROWS_TILE
    elements = rows * 64

    @pl.jit.inline
    def rope(
        source: pl.Tensor[[capacity, head_dim], pl.BF16],
        cosine: pl.Tensor[[capacity, 32], pl.FP32],
        sine: pl.Tensor[[capacity, 32], pl.FP32],
        output: pl.Tensor[[capacity, head_dim], pl.BF16],
        active: pl.Scalar[pl.INT32],
    ):
        blocks = (active + rows - 1) // rows
        workers = pl.min(pl.min(blocks, ROPE_WORKER_LIMIT), pl.system.available_aiv_count())
        for worker in pl.spmd(workers, name_hint=name_hint):
            lanes = pl.cast(pl.tile.arange(0, [1, elements], dtype=pl.INT32), pl.FP32)
            pairs = pl.cast(pl.mul(lanes, 0.5), pl.INT32, mode="trunc")
            parity = pl.sub(lanes, pl.mul(pl.cast(pairs, pl.FP32), 2.0))
            swap_idx = pl.cast(pl.sub(pl.add(lanes, 1.0), pl.mul(parity, 2.0)), pl.INT32)
            sign = pl.sub(pl.mul(parity, 2.0), 1.0)
            start = worker * blocks // workers
            end = (worker + 1) * blocks // workers
            for block in pl.pipeline(start, end, stage=2):
                row = block * rows
                valid = pl.min(rows, active - row)
                loaded = pl.load(source, [row, load_start], [rows, load_width], valid_shape=[valid, load_width])
                value = pl.set_validshape(loaded, rows, load_width)
                tail = pl.tile.slice(value, [rows, 64], [0, nope - load_start])
                flat = pl.reshape(pl.cast(tail, pl.FP32), [1, elements])
                scratch = pl.create_tile([1, elements], dtype=pl.INT32, target_memory=pl.Mem.Vec)
                swapped = pl.tile.gather(flat, swap_idx, scratch)
                c_tile = pl.load(cosine, [row, 0], [rows, 32], valid_shape=[valid, 32])
                s_tile = pl.load(sine, [row, 0], [rows, 32], valid_shape=[valid, 32])
                c_table = pl.reshape(pl.set_validshape(c_tile, rows, 32), [1, rows * 32])
                s_table = pl.reshape(pl.set_validshape(s_tile, rows, 32), [1, rows * 32])
                c = pl.tile.gather(c_table, pairs, scratch)
                s = pl.mul(pl.tile.gather(s_table, pairs, scratch), sign)
                direct = pl.mul(flat, c)
                cross = pl.mul(swapped, s)
                result = pl.reshape(pl.add(direct, cross), [rows, 64])
                rotated = pl.cast(result, pl.BF16, mode="rint")
                if inplace:
                    pl.store(pl.set_validshape(rotated, valid, 64), [row, nope], output)
                else:
                    prefix = pl.load(source, [row, 0], [rows, nope], valid_shape=[valid, nope])
                    pl.store(prefix, [row, 0], output)
                    pl.store(pl.set_validshape(rotated, valid, 64), [row, nope], output)
        return output

    return rope


ROPE_ROWS_DYN = pl.dynamic("V41_ROPE_ROWS_DYN")


@pl.jit.inline
def materialize_rope_rows(
    freqs_cos: pl.Tensor[[ROPE_ROWS_DYN, ROPE_DIM // 2], pl.FP32],
    freqs_sin: pl.Tensor[[ROPE_ROWS_DYN, ROPE_DIM // 2], pl.FP32],
    position_ids: pl.Tensor[[T_DYN], pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
    rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    pair_start: pl.constexpr,
) -> pl.Tensor:
    """Gather active RoPE rows, using identity rotation for unpublished positions."""
    workers = pl.max(1, pl.min(num_tokens, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="v41_rope_rows"):
        worker = pl.tile.get_block_idx()
        for token in pl.range(worker, num_tokens, workers):
            position = pl.cast(pl.read(position_ids, [token]), pl.INDEX)
            if pair_start:
                if position >= 0 and (position + 1) % 2 == 0:
                    position = position - 1
                else:
                    position = -1
            if position >= 0:
                rope_cos[token : token + 1, :] = freqs_cos[position : position + 1, :]
                rope_sin[token : token + 1, :] = freqs_sin[position : position + 1, :]
            else:
                rope_cos[token : token + 1, :] = pl.full([1, ROPE_DIM // 2], dtype=pl.FP32, value=1.0)
                rope_sin[token : token + 1, :] = pl.full([1, ROPE_DIM // 2], dtype=pl.FP32, value=0.0)
    return rope_cos


def make_prefill_kv_norm_rope(capacity, head_dim, eps):
    """Normalize KV rows and rotate their BF16 tails in double-buffered tiles."""
    nope = head_dim - 64
    rows = TOKEN_ROPE_ROWS_TILE
    elements = rows * 64
    coeffs = rows * 32

    @pl.jit.inline(auto_scope=False)
    def kv_norm_rope(
        source: pl.Tensor[[capacity, head_dim], pl.BF16],
        weight: pl.Tensor[[head_dim], pl.BF16],
        cosine: pl.Tensor[[capacity, 32], pl.FP32],
        sine: pl.Tensor[[capacity, 32], pl.FP32],
        output: pl.Tensor[[capacity, head_dim], pl.BF16],
        active: pl.Scalar[pl.INT32],
    ):
        blocks = (active + rows - 1) // rows
        workers = pl.min(pl.min(blocks, ROPE_WORKER_LIMIT), pl.system.available_aiv_count())
        for worker in pl.spmd(workers, name_hint="rope_kv"):
            gamma = pl.reshape(pl.cast(pl.load(weight, [0], [head_dim]), pl.FP32), [1, head_dim])
            lanes = pl.tile.arange(0, [1, elements], dtype=pl.INT32)
            pairs = pl.shrs(lanes, 1)
            odd = pl.sub(lanes, pl.shls(pairs, 1))
            parity = pl.sub(pl.shls(odd, 1), 1)
            swap_idx = pl.sub(lanes, parity)
            sign = pl.cast(parity, pl.FP32)
            begin = worker * blocks // workers
            end = (worker + 1) * blocks // workers
            for block in pl.pipeline(begin, end, stage=2):
                row = block * rows
                valid = pl.min(rows, active - row)
                raw = pl.load(source, [row, 0], [rows, head_dim], valid_shape=[valid, head_dim])
                padded = pl.fillpad(raw, pad_value=pl.PadValue.zero)
                value = pl.cast(pl.set_validshape(padded, rows, head_dim), pl.FP32)
                squared = pl.mul(value, value)
                sum_scratch = pl.create_tile([rows, head_dim], dtype=pl.FP32)
                sum_squares = pl.reshape(pl.row_sum(squared, tmp_tile=sum_scratch), [1, rows])
                mean = pl.add(pl.mul(sum_squares, 1.0 / head_dim), eps)
                rsqrt_scratch = pl.create_tile([1, rows], dtype=pl.FP32)
                inv_rms = pl.tile.rsqrt(mean, rsqrt_scratch, high_precision=True)
                normalized = pl.row_expand_mul(value, pl.reshape(inv_rms, [rows, 1]))
                weighted = pl.col_expand_mul(normalized, gamma)
                rounded = pl.cast(weighted, pl.BF16, mode="rint")
                prefix = pl.tile.slice(rounded, [rows, nope], [0, 0])
                pl.tile.store(prefix, [row, 0], output, shapes=[valid, nope])
                tail = pl.tile.slice(rounded, [rows, 64], [0, nope])
                flat = pl.reshape(pl.cast(tail, pl.FP32), [1, elements])
                scratch = pl.create_tile([1, elements], dtype=pl.INT32)
                swapped = pl.tile.gather(flat, swap_idx, scratch)
                c_tile = pl.load(cosine, [row, 0], [rows, 32], valid_shape=[valid, 32])
                s_tile = pl.load(sine, [row, 0], [rows, 32], valid_shape=[valid, 32])
                c_table = pl.reshape(pl.set_validshape(c_tile, rows, 32), [1, coeffs])
                s_table = pl.reshape(pl.set_validshape(s_tile, rows, 32), [1, coeffs])
                c = pl.tile.gather(c_table, pairs, scratch)
                s = pl.mul(pl.tile.gather(s_table, pairs, scratch), sign)
                direct = pl.mul(flat, c)
                cross = pl.mul(swapped, s)
                result = pl.reshape(pl.add(direct, cross), [rows, 64])
                rotated = pl.cast(result, pl.BF16, mode="rint")
                pl.store(pl.set_validshape(rotated, valid, 64), [row, nope], output)
        return output

    return kv_norm_rope


def make_pipelined_rope(capacity, heads, head_dim, *, inverse, name_hint, allow_early_resolve, inplace=False):
    """Rotate heads sharing a token's coefficients. In-place callers pass x as output."""
    width = heads * head_dim
    nope = head_dim - 64
    load_start = nope if inplace else 0
    load_width = head_dim - load_start
    tail_start = nope - load_start
    rows = min(heads, 32)
    elements = rows * 64
    direction = -1.0 if inverse else 1.0

    @pl.jit.inline
    def rope(
        x: pl.Tensor[[capacity, width], pl.BF16],
        cosine: pl.Tensor[[capacity, 32], pl.FP32],
        sine: pl.Tensor[[capacity, 32], pl.FP32],
        output: pl.Tensor[[capacity, width], pl.BF16],
        active: pl.Scalar[pl.INT32],
    ):
        tokens = pl.tensor.dim(x, 0)
        source = pl.reshape(x, [tokens * heads, head_dim])
        target = pl.reshape(output, [tokens * heads, head_dim])
        blocks = active * (heads // rows)
        workers = pl.min(pl.min(blocks, ROPE_WORKER_LIMIT), pl.system.available_aiv_count())
        for worker in pl.spmd(workers, name_hint=name_hint, allow_early_resolve=allow_early_resolve):
            lanes = pl.cast(pl.tile.arange(0, [1, elements], dtype=pl.INT32), pl.FP32)
            pairs = pl.cast(pl.mul(lanes, 0.5), pl.INT32, mode="trunc")
            parity = pl.sub(lanes, pl.mul(pl.cast(pairs, pl.FP32), 2.0))
            swap_idx = pl.cast(pl.sub(pl.add(lanes, 1.0), pl.mul(parity, 2.0)), pl.INT32)
            coeff_idx = pl.tile.slice(pairs, [1, 64], [0, 0])
            head_parity = pl.tile.slice(parity, [1, 64], [0, 0])
            sign = pl.mul(pl.sub(pl.mul(head_parity, 2.0), 1.0), direction)
            start = worker * blocks // workers
            end = (worker + 1) * blocks // workers
            # One token per tile: expand the 32 pairs once, then broadcast
            # over the heads. Smaller coefficient buffers fit both UB slots.
            for block in pl.pipeline(start, end, stage=2):
                row = block * rows
                token = row // heads
                block_value = pl.load(source, [row, load_start], [rows, load_width])
                value = pl.cast(pl.tile.slice(block_value, [rows, 64], [0, tail_start]), pl.FP32)
                swap_tmp = pl.create_tile([1, elements], dtype=pl.INT32, target_memory=pl.Mem.Vec)
                swapped = pl.tile.gather(pl.reshape(value, [1, elements]), swap_idx, swap_tmp)
                coeff_tmp = pl.create_tile([1, 64], dtype=pl.INT32, target_memory=pl.Mem.Vec)
                c = pl.tile.gather(pl.load(cosine, [token, 0], [1, 32]), coeff_idx, coeff_tmp)
                s = pl.mul(pl.tile.gather(pl.load(sine, [token, 0], [1, 32]), coeff_idx, coeff_tmp), sign)
                direct = pl.col_expand_mul(value, c)
                cross = pl.col_expand_mul(pl.reshape(swapped, [rows, 64]), s)
                rotated = pl.cast(pl.add(direct, cross), pl.BF16, mode="rint")
                if inplace:
                    pl.store(rotated, [row, nope], target)
                else:
                    prefix = pl.tile.slice(block_value, [rows, nope], [0, 0])
                    pl.store(prefix, [row, 0], target)
                    pl.store(rotated, [row, nope], target)
        return output

    return rope


# model config
LOCAL_H = M.num_attention_heads // TP_SIZE
D = M.hidden_size
HEAD_DIM = M.head_dim
Q_LORA = M.q_lora_rank
EPS = M.rms_norm_eps

# tiling
Q_A_N_TILE = 128
Q_B_N_TILE = 256
KV_N_TILE = 64
DECODE_QA_KV_N_TILE = 128
DECODE_QA_KV_K_TILE = 512
PREFILL_QKV_MIN_ROWS = 512
PREFILL_BF16_QKV_MIN_ROWS = 256
PREFILL_Q_B_MIN_ROWS = 1024
PREFILL_Q_A_M_TILE = 128
PREFILL_Q_A_K_TILE = 512
PREFILL_Q_B_KV_M_TILE = 64
PREFILL_Q_B_KV_N_TILE = 256
PREFILL_Q_B_K_TILE = 128
PREFILL_Q_B_KV_K_TILE = 256
ROPE_WORKER_TILE = 32

rotate_prefill_q = make_pipelined_rope(
    T_DYN, LOCAL_H, HEAD_DIM, inverse=False, name_hint="attention_q_rope", allow_early_resolve=False, inplace=True,
)
normalize_rotate_prefill_kv = make_prefill_kv_norm_rope(T_DYN, HEAD_DIM, EPS)


@pl.jit.inline(auto_scope=False)
def _normalize_rope_kv_single(
    source: pl.Tensor,
    norm_weight: pl.Tensor,
    rope_cos: pl.Tensor,
    rope_sin: pl.Tensor,
    output: pl.Tensor,
):
    """Keep the eight-row RMS reduction and rotate only the live KV row."""
    weight_row = pl.reshape(norm_weight, [1, HEAD_DIM])
    for _ in pl.spmd(1, name_hint="norm_rope_kv_single"):
        raw = pl.load(source, [0, 0], [8, HEAD_DIM], valid_shape=[1, HEAD_DIM])
        padded = pl.set_validshape(pl.fillpad(raw, pad_value=pl.PadValue.zero), 8, HEAD_DIM)
        value = pl.cast(padded, pl.FP32)
        square = pl.mul(value, value)
        norm_scratch = pl.create_tile([8, HEAD_DIM], dtype=pl.FP32)
        row_sum = pl.row_sum(square, tmp_tile=norm_scratch)
        rms_argument = pl.add(pl.mul(row_sum, 1.0 / HEAD_DIM), EPS)
        rsqrt_scratch = pl.create_tile([8, 1], dtype=pl.FP32)
        row_inverse = _tile_rsqrt_for_norm(rms_argument, rsqrt_scratch)
        scaled = pl.tile.slice(pl.row_expand_mul(value, row_inverse), [1, HEAD_DIM], [0, 0])
        gamma = pl.cast(pl.load(weight_row, [0, 0], [1, HEAD_DIM]), pl.FP32)
        normalized = pl.cast(pl.mul(scaled, gamma), pl.BF16, mode="rint")
        prefix = pl.tile.slice(normalized, [1, HEAD_DIM - ROPE_DIM], [0, 0])
        pl.store(prefix, [0, 0], output)
        tail_bf16 = pl.tile.slice(normalized, [1, ROPE_DIM], [0, HEAD_DIM - ROPE_DIM])
        tail = pl.cast(tail_bf16, pl.FP32)
        even = pl.tile.gather_mask(tail, mask_pattern=pl.tile.MaskPattern.P0101)
        odd = pl.tile.gather_mask(tail, mask_pattern=pl.tile.MaskPattern.P1010)
        cosine = pl.load(rope_cos, [0, 0], [1, ROPE_DIM // 2])
        sine = pl.load(rope_sin, [0, 0], [1, ROPE_DIM // 2])
        real = pl.sub(pl.mul(even, cosine), pl.mul(odd, sine))
        imag = pl.add(pl.mul(even, sine), pl.mul(odd, cosine))
        real_lanes = pl.tile.full([1, ROPE_DIM], dtype=pl.FP32, value=0.0)
        real_lanes = pl.tile.scatter_mask(real_lanes, real, mask_pattern=pl.tile.MaskPattern.P0101)
        imag_lanes = pl.tile.full([1, ROPE_DIM], dtype=pl.FP32, value=0.0)
        imag_lanes = pl.tile.scatter_mask(imag_lanes, imag, mask_pattern=pl.tile.MaskPattern.P1010)
        bits = pl.or_(pl.reinterpret_view(real_lanes, pl.INT16), pl.reinterpret_view(imag_lanes, pl.INT16))
        rounded = pl.cast(pl.reinterpret_view(bits, pl.FP32), pl.BF16, mode="rint")
        pl.store(rounded, [0, HEAD_DIM - ROPE_DIM], output)
    return output


@pl.jit.inline(auto_scope=False)
def _normalize_rope_kv_rows(
    source: pl.Tensor,
    norm_weight: pl.Tensor,
    rope_cos: pl.Tensor,
    rope_sin: pl.Tensor,
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
):
    """Apply BF16 RMSNorm and rotate the KV tail for Decode rows."""
    blocks = (num_tokens + 7) // 8
    workers = pl.min(blocks, pl.system.available_cluster_count())
    weight_row = pl.tensor.view(norm_weight, [1, HEAD_DIM])
    for worker in pl.spmd(workers, name_hint="norm_rope_kv"):
        for block in pl.range(worker, blocks, workers):
            row = block * 8
            rows = pl.max(0, pl.min(8, num_tokens - row))
            raw = pl.load(source, [row, 0], [8, HEAD_DIM], valid_shape=[rows, HEAD_DIM])
            padded = pl.set_validshape(pl.fillpad(raw, pad_value=pl.PadValue.zero), 8, HEAD_DIM)
            value = pl.cast(padded, pl.FP32)
            square = pl.mul(value, value)
            norm_scratch = pl.create_tile([8, HEAD_DIM], dtype=pl.FP32)
            row_sum = pl.row_sum(square, tmp_tile=norm_scratch)
            mean = pl.mul(row_sum, 1.0 / HEAD_DIM)
            rms_argument = pl.add(mean, EPS)
            rsqrt_scratch = pl.create_tile([8, 1], dtype=pl.FP32)
            row_inverse = _tile_rsqrt_for_norm(rms_argument, rsqrt_scratch)
            gamma = pl.cast(pl.load(weight_row, [0, 0], [1, HEAD_DIM]), pl.FP32)
            normalized = pl.col_expand_mul(pl.row_expand_mul(value, row_inverse), gamma)
            normalized_bf16 = pl.cast(normalized, pl.BF16, mode="rint")
            prefix = pl.tile.slice(
                normalized_bf16,
                [8, HEAD_DIM - ROPE_DIM],
                [0, 0],
                valid_shape=[rows, HEAD_DIM - ROPE_DIM],
            )
            pl.store(prefix, [row, 0], output)
            tail_bf16 = pl.tile.slice(normalized_bf16, [8, ROPE_DIM], [0, HEAD_DIM - ROPE_DIM])
            tail = pl.cast(tail_bf16, pl.FP32)
            even = pl.tile.gather_mask(tail, mask_pattern=pl.tile.MaskPattern.P0101)
            odd = pl.tile.gather_mask(tail, mask_pattern=pl.tile.MaskPattern.P1010)
            cosine = pl.load(rope_cos, [row, 0], [8, ROPE_DIM // 2], valid_shape=[rows, ROPE_DIM // 2])
            sine = pl.load(rope_sin, [row, 0], [8, ROPE_DIM // 2], valid_shape=[rows, ROPE_DIM // 2])
            cosine = pl.set_validshape(pl.fillpad(cosine, pad_value=pl.PadValue.zero), 8, ROPE_DIM // 2)
            sine = pl.set_validshape(pl.fillpad(sine, pad_value=pl.PadValue.zero), 8, ROPE_DIM // 2)
            rope_even_cos = pl.mul(even, cosine)
            rope_odd_sin = pl.mul(odd, sine)
            real = pl.sub(rope_even_cos, rope_odd_sin)
            rope_even_sin = pl.mul(even, sine)
            rope_odd_cos = pl.mul(odd, cosine)
            imag = pl.add(rope_even_sin, rope_odd_cos)
            real_lanes = pl.tile.full([8, ROPE_DIM], dtype=pl.FP32, value=0.0)
            real_lanes = pl.tile.scatter_mask(real_lanes, real, mask_pattern=pl.tile.MaskPattern.P0101)
            imag_lanes = pl.tile.full([8, ROPE_DIM], dtype=pl.FP32, value=0.0)
            imag_lanes = pl.tile.scatter_mask(imag_lanes, imag, mask_pattern=pl.tile.MaskPattern.P1010)
            real_bits = pl.reinterpret_view(real_lanes, pl.INT16)
            imag_bits = pl.reinterpret_view(imag_lanes, pl.INT16)
            rotated_bits = pl.or_(real_bits, imag_bits)
            rotated = pl.reinterpret_view(rotated_bits, pl.FP32)
            rounded = pl.cast(rotated, pl.BF16, mode="rint")
            pl.store(pl.set_validshape(rounded, rows, ROPE_DIM), [row, HEAD_DIM - ROPE_DIM], output)
    return output


@pl.jit.inline(auto_scope=False)
def normalize_rope_kv(
    source: pl.Tensor,
    norm_weight: pl.Tensor,
    rope_cos: pl.Tensor,
    rope_sin: pl.Tensor,
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
):
    if num_tokens == 1:
        output = _normalize_rope_kv_single(source, norm_weight, rope_cos, rope_sin, output)
    else:
        output = _normalize_rope_kv_rows(source, norm_weight, rope_cos, rope_sin, output, num_tokens)
    return output


@pl.jit.inline(auto_scope=False)
def _rotate_rope(
    query: pl.Tensor,
    output: pl.Tensor,
    rope_cos: pl.Tensor,
    rope_sin: pl.Tensor,
    row_start: pl.Scalar[pl.INDEX],
    num_tokens: pl.Scalar[pl.INT32],
    heads: pl.constexpr,
    head_dim: pl.constexpr,
    name_hint: pl.constexpr,
    inverse: pl.constexpr,
    copy_prefix: pl.constexpr,
):
    """Rotate adjacent-pair tails and copy the leading channels for out-of-place output."""
    rope_blocks = (num_tokens + 15) // 16 * heads
    rope_workers = pl.max(1, pl.min(pl.min(rope_blocks, ROPE_WORKER_TILE), pl.system.available_aiv_count()))
    for worker in pl.spmd(rope_workers, name_hint=name_hint):
        for block in pl.range(worker, rope_blocks, rope_workers):
            t0 = block // heads * 16
            output_t0 = row_start + t0
            n0 = block % heads * head_dim
            rows = pl.max(pl.min(16, num_tokens - t0), 0)
            if copy_prefix:
                prefix = pl.load(query, [output_t0, n0], [16, head_dim - ROPE_DIM], valid_shape=[rows, head_dim - ROPE_DIM])
                output = pl.store(prefix, [output_t0, n0], output)
            tail_bf16 = pl.load(query, [output_t0, n0 + head_dim - ROPE_DIM], [16, ROPE_DIM], valid_shape=[rows, ROPE_DIM])
            tail = pl.cast(tail_bf16, pl.FP32)
            even = pl.tile.gather_mask(tail, mask_pattern=pl.tile.MaskPattern.P0101)
            odd = pl.tile.gather_mask(tail, mask_pattern=pl.tile.MaskPattern.P1010)
            cosine = pl.load(rope_cos, [output_t0, 0], [16, ROPE_DIM // 2], valid_shape=[rows, ROPE_DIM // 2])
            sine = pl.load(rope_sin, [output_t0, 0], [16, ROPE_DIM // 2], valid_shape=[rows, ROPE_DIM // 2])
            cosine = pl.fillpad(cosine, pad_value=pl.PadValue.zero)
            cosine = pl.set_validshape(cosine, 16, ROPE_DIM // 2)
            sine = pl.fillpad(sine, pad_value=pl.PadValue.zero)
            sine = pl.set_validshape(sine, 16, ROPE_DIM // 2)
            if inverse:
                sine = pl.mul(sine, -1.0)
            rope_even_cos = pl.mul(even, cosine)
            rope_odd_sin = pl.mul(odd, sine)
            re = pl.sub(rope_even_cos, rope_odd_sin)
            rope_even_sin = pl.mul(even, sine)
            rope_odd_cos = pl.mul(odd, cosine)
            im = pl.add(rope_even_sin, rope_odd_cos)
            real_lanes = pl.tile.full([16, ROPE_DIM], dtype=pl.FP32, value=0.0)
            real_lanes = pl.tile.scatter_mask(real_lanes, re, mask_pattern=pl.tile.MaskPattern.P0101)
            imag_lanes = pl.tile.full([16, ROPE_DIM], dtype=pl.FP32, value=0.0)
            imag_lanes = pl.tile.scatter_mask(imag_lanes, im, mask_pattern=pl.tile.MaskPattern.P1010)
            real_bits = pl.reinterpret_view(real_lanes, pl.INT16)
            imag_bits = pl.reinterpret_view(imag_lanes, pl.INT16)
            rotated_bits = pl.or_(real_bits, imag_bits)
            rotated = pl.reinterpret_view(rotated_bits, pl.FP32)
            rounded = pl.cast(rotated, pl.BF16, mode="rint")
            valid = pl.set_validshape(rounded, rows, ROPE_DIM)
            output = pl.store(valid, [output_t0, n0 + head_dim - ROPE_DIM], output)
    return output


@pl.jit.inline(auto_scope=False)
def _finish_decode_q(
    projected: pl.Tensor,
    q_norm_weight: pl.Tensor,
    wq_b: pl.Tensor,
    wq_b_scale: pl.Tensor,
    rope_cos: pl.Tensor,
    rope_sin: pl.Tensor,
    query_latent: pl.Tensor,
    query: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
):
    payload_rows = pl.tensor.dim(projected, 0)
    padded_rows = (payload_rows + 15) // 16 * 16
    qb_payload = pl.create_tensor([padded_rows, Q_LORA], dtype=pl.INT8)
    qb_scales = pl.create_tensor([padded_rows, 1], dtype=pl.FP32)
    normalize_quantize_projection_activation(
        projected, q_norm_weight, query_latent, qb_payload, qb_scales,
        num_tokens, Q_LORA, EPS,
    )
    if num_tokens == 1:
        gemm_int8_pair_columns(
            qb_payload, qb_scales, wq_b, wq_b_scale, query, num_tokens,
            Q_LORA, LOCAL_H * HEAD_DIM, "proj_q_b_decode_pair_b1", Q_B_N_TILE,
            256, False, 16, rope_cos, rope_sin, True,
            ROPE_DIM, HEAD_DIM - ROPE_DIM - Q_B_N_TILE, 1,
        )
    elif TP_SIZE == 1 and num_tokens == 2 and HEAD_DIM == 512 and ROPE_DIM == 64:
        project_qb_two_rows(qb_payload, qb_scales, wq_b, wq_b_scale, query,
                            rope_cos, rope_sin, Q_LORA, LOCAL_H)
    elif num_tokens > 16:
        gemm_int8_tiled_nz(
            qb_payload, qb_scales, wq_b, wq_b_scale, query, num_tokens,
            Q_LORA, LOCAL_H * HEAD_DIM, "proj_q_b_decode_wide", 512, 128, 32,
        )
        rotate_prefill_q(query, rope_cos, rope_sin, query, num_tokens)
    else:
        gemm_int8_pair_columns(
            qb_payload, qb_scales, wq_b, wq_b_scale, query, num_tokens,
            Q_LORA, LOCAL_H * HEAD_DIM, "proj_q_b_decode_pair", Q_B_N_TILE,
            256, False, 16, rope_cos, rope_sin, True,
            ROPE_DIM, HEAD_DIM - ROPE_DIM - Q_B_N_TILE, 16,
        )
    return query_latent, query, qb_payload, qb_scales


@pl.jit.inline(auto_scope=False)
def _bf16_qkv_input(x: pl.Tensor, scale_slot: pl.Tensor, num_tokens: pl.Scalar[pl.INT32]):
    return x, scale_slot


@pl.jit.inline(auto_scope=False)
def _int8_qkv_input(x: pl.Tensor, scale_slot: pl.Tensor, num_tokens: pl.Scalar[pl.INT32]):
    return quantize_projection_activation_5120(x, num_tokens, True, True)


# Bind the native GEMM before tracing so the compiler only sees one operand dtype.
prepare_qkv_input = _bf16_qkv_input if BF16_QA_KV else _int8_qkv_input


def make_prefill_input_projection(columns, name, n_tile, k_tile, m_tile, small_n_tile):
    if BF16_QA_KV:
        gemm = make_gemm_bf16_native(k_subtile=0, weight_k=D, weight_n=columns)

        @pl.jit.inline(auto_scope=False)
        def project_bf16(
            source: pl.Tensor, scales: pl.Tensor, weight: pl.Tensor, weight_scale: pl.Tensor,
            output: pl.Tensor, num_tokens: pl.Scalar[pl.INT32], prefill: pl.constexpr,
        ):
            if prefill and num_tokens >= PREFILL_BF16_QKV_MIN_ROWS:
                gemm(source, weight, output, num_tokens, D, columns, 128, 256, 24, name, 0, 0, 128, 2, 0)
            else:
                gemm(source, weight, output, num_tokens, D, columns, 128, 256, 24, name, 0, 0, 16, 2, 0)
            return output

        return project_bf16

    @pl.jit.inline(auto_scope=False)
    def project_int8(
        payload: pl.Tensor, scales: pl.Tensor, weight: pl.Tensor, weight_scale: pl.Tensor,
        output: pl.Tensor, num_tokens: pl.Scalar[pl.INT32], prefill: pl.constexpr,
    ):
        if num_tokens >= PREFILL_QKV_MIN_ROWS:
            gemm_int8_tiled_nz(payload, scales, weight, weight_scale, output, num_tokens,
                               D, columns, name, n_tile, k_tile, m_tile)
        else:
            gemm_int8_tiled_nz(payload, scales, weight, weight_scale, output, num_tokens,
                               D, columns, name, small_n_tile, 256, 16)
        return output

    return project_int8


_project_qa = make_prefill_input_projection(
    Q_LORA, "proj_q_a", Q_A_N_TILE, PREFILL_Q_A_K_TILE, PREFILL_Q_A_M_TILE, Q_A_N_TILE,
)
_project_kv = make_prefill_input_projection(
    HEAD_DIM, "proj_kv", PREFILL_Q_B_KV_N_TILE, PREFILL_Q_B_KV_K_TILE, PREFILL_Q_B_KV_M_TILE, KV_N_TILE,
)


@pl.jit.inline(auto_scope=False)
def q_proj_rope(
    payload: pl.Tensor,
    scales: pl.Tensor,
    wq_a: pl.Tensor,
    wq_a_scale: pl.Tensor,
    q_norm_weight: pl.Tensor,
    wq_b: pl.Tensor,
    wq_b_scale: pl.Tensor,
    rope_cos: pl.Tensor,
    rope_sin: pl.Tensor,
    query_latent: pl.Tensor,
    query: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
):
    tokens = pl.tensor.dim(query_latent, 0)
    projected = pl.create_tensor([tokens, Q_LORA], dtype=pl.BF16)
    _project_qa(payload, scales, wq_a, wq_a_scale, projected, num_tokens, True)
    padded_rows = (tokens + 15) // 16 * 16
    qb_payload = pl.create_tensor([padded_rows, Q_LORA], dtype=pl.INT8)
    qb_scales = pl.create_tensor([padded_rows, 1], dtype=pl.FP32)
    if num_tokens >= 64:
        normalize_quantize_prefill_projection(
            projected, q_norm_weight, query_latent, qb_payload, qb_scales,
            num_tokens, padded_rows, Q_LORA, EPS,
        )
    else:
        norm_tiles = (num_tokens + 7) // 8
        norm_workers = pl.max(1, pl.min(norm_tiles, pl.system.available_aiv_count()))
        for norm_worker in pl.spmd(norm_workers, name_hint="norm_q_latent"):
            for worker in pl.range(norm_worker, norm_tiles, norm_workers):
                rms_norm(projected, q_norm_weight, query_latent, worker, num_tokens, width=Q_LORA)
        _quantize_prefill_rows(
            query_latent, qb_payload, qb_scales, num_tokens, padded_rows, Q_LORA, Q_LORA,
        )
    if num_tokens >= PREFILL_Q_B_MIN_ROWS:
        prefill_gemm_int8_reuse_weight(
            qb_payload, qb_scales, wq_b, wq_b_scale, query, num_tokens,
            Q_LORA, LOCAL_H * HEAD_DIM, "proj_q_b",
            PREFILL_Q_B_KV_N_TILE, PREFILL_Q_B_K_TILE, PREFILL_Q_B_KV_M_TILE,
        )
    elif num_tokens >= PREFILL_QKV_MIN_ROWS:
        gemm_int8_tiled_nz(
            qb_payload, qb_scales, wq_b, wq_b_scale, query, num_tokens,
            Q_LORA, LOCAL_H * HEAD_DIM, "proj_q_b",
            PREFILL_Q_B_KV_N_TILE, PREFILL_Q_B_KV_K_TILE, PREFILL_Q_B_KV_M_TILE,
        )
    elif num_tokens >= 64:
        gemm_int8_tiled_nz(
            qb_payload, qb_scales, wq_b, wq_b_scale, query, num_tokens,
            Q_LORA, LOCAL_H * HEAD_DIM, "proj_q_b", 512, 128, 32,
        )
    else:
        gemm_int8_tiled_nz(
            qb_payload, qb_scales, wq_b, wq_b_scale, query, num_tokens,
            Q_LORA, LOCAL_H * HEAD_DIM, "proj_q_b", Q_B_N_TILE, 256, 16,
        )
    if num_tokens >= 64:
        query = rotate_prefill_q(query, rope_cos, rope_sin, query, num_tokens)
    else:
        query = _rotate_rope(
            query, query, rope_cos, rope_sin, 0, num_tokens,
            LOCAL_H, HEAD_DIM, "attention_q_rope", False, False,
        )
    return query_latent, query, qb_payload, qb_scales


@pl.jit.inline(auto_scope=False)
def normalize_rotate_kv(
    kv_projection: pl.Tensor,
    kv_norm_weight: pl.Tensor,
    rope_cos: pl.Tensor,
    rope_sin: pl.Tensor,
    window_kv: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
):
    if num_tokens >= 64:
        window_kv = normalize_rotate_prefill_kv(
            kv_projection, kv_norm_weight,
            rope_cos, rope_sin, window_kv, num_tokens,
        )
    else:
        norm_tiles = (num_tokens + 7) // 8
        norm_workers = pl.max(1, pl.min(norm_tiles, pl.system.available_aiv_count()))
        for norm_worker in pl.spmd(norm_workers, name_hint="norm_kv"):
            for worker in pl.range(norm_worker, norm_tiles, norm_workers):
                rms_norm(kv_projection, kv_norm_weight, window_kv, worker, num_tokens, width=HEAD_DIM)
        window_kv = _rotate_rope(
            window_kv, window_kv, rope_cos, rope_sin, 0, num_tokens,
            1, HEAD_DIM, "rope_kv", False, False,
        )
    return window_kv


@pl.jit.inline(auto_scope=False)
def kv_proj_rope(
    payload: pl.Tensor,
    scales: pl.Tensor,
    wkv: pl.Tensor,
    wkv_scale: pl.Tensor,
    kv_norm_weight: pl.Tensor,
    rope_cos: pl.Tensor,
    rope_sin: pl.Tensor,
    kv_projection: pl.Tensor,
    window_kv: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
):
    _project_kv(payload, scales, wkv, wkv_scale, kv_projection, num_tokens, True)
    window_kv = normalize_rotate_kv(kv_projection, kv_norm_weight, rope_cos, rope_sin, window_kv, num_tokens)
    return kv_projection, window_kv


@pl.jit.inline(auto_scope=False)
def _project_decode_qa_kv_one_row(
    payload: pl.Tensor,
    scales: pl.Tensor,
    qw: pl.Tensor[[D, Q_LORA], pl.INT8, pl.NZ],
    kvw: pl.Tensor[[D, HEAD_DIM], pl.INT8, pl.NZ],
    qw_scale: pl.Tensor,
    kvw_scale: pl.Tensor,
    qo: pl.Tensor,
    kvo: pl.Tensor,
    n_tile: pl.constexpr,
    k_tile: pl.constexpr,
):
    """Run full K accumulation for each Q-A or KV panel within one Cube launch."""
    q_panels = Q_LORA // n_tile
    projection_tiles = (Q_LORA + HEAD_DIM) // n_tile
    projection_workers = pl.max(1, pl.min(projection_tiles, pl.system.available_cluster_count()))
    for projection_worker in pl.spmd(
        projection_workers, name_hint="proj_qa_kv_nz_b1", optimizations=[pl.cross_core_slot(slot_num=1)],
    ):
        for panel in pl.range(projection_worker, projection_tiles, pl.tile.get_block_num()):
            col = panel * n_tile
            seed = pl.tile.create([16, n_tile], dtype=pl.INT32, target_memory=pl.Mem.Acc, compact=True)
            acc = pl.set_validshape(seed, 1, n_tile)
            for k in pl.pipeline(0, D, k_tile, stage=2):
                a = pl.load(payload, [0, k], [16, k_tile], valid_shape=[1, k_tile])
                if panel < q_panels:
                    bq = pl.load(qw, [k, col], [k_tile, n_tile], target_memory=pl.Mem.Mat)
                    acc = pl.matmul_acc(acc, a, bq, init_cond=(k == 0))
                else:
                    bk = pl.load(kvw, [k, (panel % q_panels) * n_tile], [k_tile, n_tile], target_memory=pl.Mem.Mat)
                    acc = pl.matmul_acc(acc, a, bk, init_cond=(k == 0))
            value = pl.cast(acc, pl.FP32)
            active = pl.tile.slice(value, [1, n_tile], [0, 0], valid_shape=[1, n_tile])
            scaled = pl.mul(active, pl.read(scales, [0, 0]))
            if panel < q_panels:
                w_scale = pl.load(qw_scale, [0, col], [1, n_tile])
                pl.store(pl.cast(pl.mul(scaled, w_scale), pl.BF16, mode="rint"), [0, col], qo)
            else:
                kv_col = (panel % q_panels) * n_tile
                w_scale = pl.load(kvw_scale, [0, kv_col], [1, n_tile])
                pl.store(pl.cast(pl.mul(scaled, w_scale), pl.BF16, mode="rint"), [0, kv_col], kvo)
    return qo, kvo


@pl.jit.inline(auto_scope=False)
def _bf16_decode_inputs(
    payload: pl.Tensor, scales: pl.Tensor, wq_a: pl.Tensor, wq_a_scale: pl.Tensor,
    wkv: pl.Tensor, wkv_scale: pl.Tensor, projected_q: pl.Tensor, projected_kv: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
):
    _project_qa(payload, scales, wq_a, wq_a_scale, projected_q, num_tokens, False)
    _project_kv(payload, scales, wkv, wkv_scale, projected_kv, num_tokens, False)
    return projected_q, projected_kv


@pl.jit.inline(auto_scope=False)
def _int8_decode_inputs(
    payload: pl.Tensor, scales: pl.Tensor, wq_a: pl.Tensor, wq_a_scale: pl.Tensor,
    wkv: pl.Tensor, wkv_scale: pl.Tensor, projected_q: pl.Tensor, projected_kv: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
):
    if num_tokens == 1:
        _project_decode_qa_kv_one_row(
            payload, scales, wq_a, wkv, wq_a_scale, wkv_scale, projected_q, projected_kv,
            DECODE_QA_KV_N_TILE, DECODE_QA_KV_K_TILE,
        )
    else:
        gemm_int8_tiled_nz(
            payload, scales, wq_a, wq_a_scale, projected_q, num_tokens,
            D, Q_LORA, "proj_q_a_decode_k512_n128", 128, 512, 16,
        )
        gemm_int8_tiled_nz(
            payload, scales, wkv, wkv_scale, projected_kv, num_tokens,
            D, HEAD_DIM, "proj_kv_decode_k512_n128", 128, 512, 16,
        )
    return projected_q, projected_kv


_decode_input_projections = _bf16_decode_inputs if BF16_QA_KV else _int8_decode_inputs


@pl.jit.inline(auto_scope=False)
def project_qb_two_rows(
    payload: pl.Tensor,
    activation_scale: pl.Tensor,
    weight: pl.Tensor,
    weight_scale: pl.Tensor,
    output: pl.Tensor,
    rope_cos: pl.Tensor,
    rope_sin: pl.Tensor,
    width: pl.constexpr,
    heads: pl.constexpr,
):
    row = 0
    valid_rows = 2
    workers = pl.min(heads, pl.system.available_cluster_count())
    with pl.spmd(workers, name_hint="proj_q_b_decode_wide_two"):
        worker = pl.tile.get_block_idx()
        for head in pl.range(worker, heads, pl.tile.get_block_num()):
            col = head * QB_PAIR_N_TILE
            seed = pl.tile.create([QB_PAIR_ROW_TILE, QB_PAIR_N_TILE], dtype=pl.INT32,
                                  target_memory=pl.MemorySpace.Acc, compact=True)
            acc = pl.set_validshape(seed, valid_rows, QB_PAIR_N_TILE)
            for k0 in pl.pipeline(0, width, QB_PAIR_K_TILE, stage=2):
                x = pl.load(payload, [0, k0], [QB_PAIR_ROW_TILE, QB_PAIR_K_TILE], valid_shape=[valid_rows, QB_PAIR_K_TILE])
                w = pl.load(weight, [k0, col], [QB_PAIR_K_TILE, QB_PAIR_N_TILE], target_memory=pl.MemorySpace.Mat)
                acc = pl.matmul_acc(acc, x, w, init_cond=(k0 == 0))
            a_scale = pl.load(activation_scale, [0, 0], [QB_PAIR_ROW_TILE, 1], valid_shape=[valid_rows, 1])
            w_scale = pl.load(weight_scale, [0, col], [1, QB_PAIR_N_TILE])
            value = pl.row_expand_mul(pl.cast(acc, pl.FP32), a_scale)
            value = pl.col_expand_mul(value, w_scale)
            bf16 = pl.cast(value, pl.BF16, mode="rint")
            rope_value = pl.set_validshape(bf16, 2, QB_PAIR_N_TILE)
            tail_bf16 = pl.tile.slice(
                rope_value, [2, ROPE_DIM], [0, NOPE_DIM],
            )
            tail = pl.cast(tail_bf16, pl.FP32)
            even = pl.tile.gather_mask(tail, mask_pattern=pl.tile.MaskPattern.P0101)
            odd = pl.tile.gather_mask(tail, mask_pattern=pl.tile.MaskPattern.P1010)
            cosine = pl.load(
                rope_cos, [row, 0], [2, ROPE_DIM // 2],
                valid_shape=[valid_rows, ROPE_DIM // 2],
            )
            sine = pl.load(
                rope_sin, [row, 0], [2, ROPE_DIM // 2],
                valid_shape=[valid_rows, ROPE_DIM // 2],
            )
            cosine = pl.set_validshape(
                pl.fillpad(cosine, pad_value=pl.PadValue.zero),
                2, ROPE_DIM // 2,
            )
            sine = pl.set_validshape(
                pl.fillpad(sine, pad_value=pl.PadValue.zero),
                2, ROPE_DIM // 2,
            )
            real = pl.sub(pl.mul(even, cosine), pl.mul(odd, sine))
            imag = pl.add(pl.mul(even, sine), pl.mul(odd, cosine))
            real_lanes = pl.tile.full([2, ROPE_DIM], dtype=pl.FP32, value=0.0)
            real_lanes = pl.tile.scatter_mask(
                real_lanes, real, mask_pattern=pl.tile.MaskPattern.P0101,
            )
            imag_lanes = pl.tile.full([2, ROPE_DIM], dtype=pl.FP32, value=0.0)
            imag_lanes = pl.tile.scatter_mask(
                imag_lanes, imag, mask_pattern=pl.tile.MaskPattern.P1010,
            )
            real_bits = pl.reinterpret_view(real_lanes, pl.INT16)
            imag_bits = pl.reinterpret_view(imag_lanes, pl.INT16)
            rotated = pl.reinterpret_view(pl.or_(real_bits, imag_bits), pl.FP32)
            rotated = pl.cast(rotated, pl.BF16, mode="rint")
            prefix = pl.tile.slice(
                rope_value, [2, NOPE_DIM], [0, 0],
                valid_shape=[valid_rows, NOPE_DIM],
            )
            rotated = pl.tile.slice(
                rotated, [2, ROPE_DIM], [0, 0],
                valid_shape=[valid_rows, ROPE_DIM],
            )
            output = pl.store(
                prefix, [row, col], output,
            )
            output = pl.store(
                rotated, [row, col + NOPE_DIM], output,
            )
    return output


@pl.jit.inline(auto_scope=False)
def decode_qkv_proj_rope(
    payload: pl.Tensor,
    scales: pl.Tensor,
    wq_a: pl.Tensor,
    wq_a_scale: pl.Tensor,
    q_norm_weight: pl.Tensor,
    wq_b: pl.Tensor,
    wq_b_scale: pl.Tensor,
    wkv: pl.Tensor,
    wkv_scale: pl.Tensor,
    kv_norm_weight: pl.Tensor,
    rope_cos: pl.Tensor,
    rope_sin: pl.Tensor,
    query_latent: pl.Tensor,
    query: pl.Tensor,
    window_kv: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
):
    tokens = pl.tensor.dim(query_latent, 0)
    projected_q = pl.create_tensor([tokens, Q_LORA], dtype=pl.BF16)
    projected_kv = pl.create_tensor([tokens, HEAD_DIM], dtype=pl.BF16)
    _decode_input_projections(payload, scales, wq_a, wq_a_scale, wkv, wkv_scale,
                              projected_q, projected_kv, num_tokens)
    query_latent, query, qb_payload, qb_scales = _finish_decode_q(
        projected_q, q_norm_weight, wq_b, wq_b_scale, rope_cos, rope_sin,
        query_latent, query, num_tokens,
    )
    normalize_rope_kv(projected_kv, kv_norm_weight, rope_cos, rope_sin, window_kv, num_tokens)
    return query_latent, query, qb_payload, qb_scales


def golden_rope_interleave(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    inverse: bool = False,
) -> torch.Tensor:
    """Apply adjacent-pair rotary embedding to the final dimension."""
    value = x.float().unflatten(-1, (-1, 2))
    real, imag = value.unbind(dim=-1)
    if inverse:
        sin = -sin
    while cos.ndim < real.ndim:
        cos = cos.unsqueeze(-2)
        sin = sin.unsqueeze(-2)
    rotated = torch.stack((real * cos - imag * sin, imag * cos + real * sin), dim=-1)
    return rotated.flatten(-2).to(x.dtype)


def golden_rope_tail(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    inverse: bool = False,
) -> torch.Tensor:
    """Rotate the trailing 2*cos.shape[-1] lanes as adjacent (real, imag) pairs."""
    rope_dim = cos.shape[-1] * 2
    rotated = golden_rope_interleave(x[..., -rope_dim:], cos, sin, inverse)
    return torch.cat((x[..., :-rope_dim], rotated), dim=-1)


def golden_qkv_proj_rope(
    x: torch.Tensor,
    wq_a: torch.Tensor,
    wq_a_scale: torch.Tensor,
    q_norm_weight: torch.Tensor,
    wq_b: torch.Tensor,
    wq_b_scale: torch.Tensor,
    wkv: torch.Tensor,
    wkv_scale: torch.Tensor,
    kv_norm_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    sequential_query: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project normalized query latent and shared KV, then rotate their RoPE tails."""
    from quant import unpack_fp8_nz

    if wq_a.dtype == torch.float8_e4m3fn:
        wq_a = unpack_fp8_nz(wq_a)
    if wq_b.dtype == torch.float8_e4m3fn:
        wq_b = unpack_fp8_nz(wq_b)
    if wkv.dtype == torch.float8_e4m3fn:
        wkv = unpack_fp8_nz(wkv)

    def project(value, weight, scale):
        if weight.dtype == torch.bfloat16:
            return (value.float() @ weight.float()).bfloat16()
        return golden_dynamic_int8(value, weight, scale)

    projected = project(x, wq_a, wq_a_scale)
    qr = golden_rms_norm(projected, q_norm_weight)
    head_dim = wkv.shape[-1]
    num_heads = wq_b.shape[-1] // head_dim
    q = project(qr, wq_b, wq_b_scale).unflatten(-1, (num_heads, head_dim))
    kv = golden_rms_norm(project(x, wkv, wkv_scale), kv_norm_weight)
    q = golden_rope_tail(q, cos, sin)
    kv = golden_rope_tail(kv, cos, sin)
    return q, kv, qr
