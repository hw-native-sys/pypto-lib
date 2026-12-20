# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""Shared V4.1 Q/KV projection, normalization, RoPE, and window cache publication."""

from __future__ import annotations

if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "models.deepseek_v4_1_flash_lowlat"

from pathlib import Path
import pypto.language as pl
from pypto.runtime import pto_isa_include_dir
import torch

from .config import FLASH as M
from .config import HAS_CLUSTER_LEASE, LOCAL_H, T_PAD, WINDOW_CACHE_BYTES
from models.deepseek_v4_1_flash_lowlat.gemm import (
    MX_K_TILE,
    MX_M_TILE,
    mx_projection_tile,
)
from .hc import hc_head_norm, hc_norm_quant_from_collapsed, hc_rms
from .rmsnorm import EPS

# model config
D = M.hidden_size
HEAD_DIM = M.head_dim
ROPE_DIM = M.qk_rope_head_dim
Q_LORA = M.q_lora_rank

QKV_SCALE_TILE = MX_M_TILE * MX_K_TILE // 32
WINDOW_PUBLISH_WORKER_TILE = 12
Q_PROJ_TILE = 64
Q_ROPE_SLOT_BYTES = T_PAD * ROPE_DIM * 4
Q_ROPE_FIFO_SLOTS = 2
Q_ROPE_FIFO_BYTES = Q_ROPE_SLOT_BYTES * Q_ROPE_FIFO_SLOTS
KV_PROJ_N_TILE = 32
QKV_KV_N_TILE = 64
KV_PROJ_K_TILE = 640
Q_NORM_TILE = 128
WINDOW_HEAD_DIM = 512

# Window tiling.
WINDOW_ROW_TILE = 8
# Sixteen 544-byte rows span whole 512-byte cache lines. Assign every
# write to the same slot to one worker, even when the slot list repeats.
WINDOW_OWNER_ROWS = 16
WINDOW_PAGE_SIZE = 128
WINDOW_SLOT_TILE = 128


@pl.jit.inline(auto_scope=False)
def q_norm_quant_from_partials(
    projected: pl.Tensor, q_sq_partials: pl.Tensor, weight: pl.Tensor,
    latent: pl.Tensor, payload: pl.Tensor, scales: pl.Tensor,
    active: pl.Scalar[pl.INDEX],
):
    """Normalize and quantize one query strip per worker using row sum-of-squares partials."""
    for block in pl.spmd(Q_LORA // Q_NORM_TILE, name_hint="q_norm_quant", allow_early_resolve=True):
        col = block * Q_NORM_TILE
        source = pl.load(
            projected, [0, col], [T_PAD, Q_NORM_TILE], valid_shape=[active, Q_NORM_TILE], target_memory=pl.Mem.Vec,
        )
        source = pl.set_validshape(source, T_PAD, Q_NORM_TILE)
        source = pl.reshape(source, [T_PAD * Q_NORM_TILE])
        sums = pl.load(q_sq_partials, [0, 0], [Q_LORA // Q_PROJ_TILE, T_PAD], target_memory=pl.Mem.Vec)
        sums = pl.reshape(sums, [(Q_LORA // Q_PROJ_TILE) * T_PAD])
        gamma = pl.load(weight, [col], [Q_NORM_TILE], target_memory=pl.Mem.Vec)
        normalized = pl.tile.full([T_PAD * Q_NORM_TILE], dtype=pl.BF16, value=0.0)
        normalized = pl.tile.move(normalized, target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            mask = pl.reg.full_mask(lanes=Q_PROJ_TILE)
            used = pl.reg.active_mask(Q_LORA // Q_PROJ_TILE, lanes=Q_PROJ_TILE)
            lane = pl.reg.index_gen(0, lanes=Q_PROJ_TILE, dtype=pl.UINT32)
            offsets = pl.reg.muls(lane, T_PAD, used)
            one = pl.reg.broadcast(1.0, lanes=Q_PROJ_TILE, dtype=pl.FP32)
            for row in pl.hardware_loop(active):
                indices = pl.reg.adds(offsets, pl.cast(row, pl.UINT32), used)
                partials = pl.reg.gather(sums, indices, used)
                total = pl.reg.reduce_sum(partials, used, reassoc=True)
                total = pl.reg.broadcast(total, lanes=Q_PROJ_TILE, dtype=pl.FP32)
                mean_square = pl.reg.muls(total, 1.0 / Q_LORA, mask)
                variance = pl.reg.adds(mean_square, EPS, mask)
                inverse = pl.reg.sqrt(pl.reg.div(one, variance, mask), mask)
                for section in pl.unroll(Q_NORM_TILE // Q_PROJ_TILE):
                    gamma_offset = section * Q_PROJ_TILE
                    gain = pl.reg.convert(pl.reg.load(gamma, gamma_offset, lanes=Q_PROJ_TILE), dtype=pl.FP32)
                    offset = row * Q_NORM_TILE + gamma_offset
                    value = pl.reg.convert(pl.reg.load(source, offset, lanes=Q_PROJ_TILE), dtype=pl.FP32)
                    scaled = pl.reg.mul(pl.reg.mul(value, inverse, mask), gain, mask)
                    rounded = pl.reg.convert(scaled, dtype=pl.BF16, rounding="R", saturate=False)
                    _ = pl.reg.store(normalized, offset, rounded, mask)
        tile = pl.reshape(normalized, [T_PAD, Q_NORM_TILE])
        valid_latent = pl.tile.slice(tile, [T_PAD, Q_NORM_TILE], [0, 0], valid_shape=[active, Q_NORM_TILE])
        pl.store(valid_latent, [0, col], latent)
        data, scale = pl.quant_mx(tile, group_axis=1, quant_scale_alg="ocp")
        pl.store(data, [0, col], payload)
        pl.store(pl.reshape(scale, [1, Q_NORM_TILE // 2]), [0, col // 2], scales)


@pl.jit.inline(auto_scope=False)
def qkv_quant(
    x: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
):
    """Quantize shared Q/KV inputs with padded rows and M16-packed scales."""
    payload = pl.create_tensor([T_PAD, D], dtype=pl.FP8E4M3FN)
    scales = pl.create_tensor([1, T_PAD * (D // 32)], dtype=pl.FP8E8M0)
    return qkv_quant_into(x, num_tokens, payload, scales)


@pl.jit.inline(auto_scope=False)
def qkv_quant_into(x: pl.Tensor, num_tokens: pl.Scalar[pl.INT32], payload: pl.Tensor, scales: pl.Tensor):
    for block in pl.spmd(D // MX_K_TILE, name_hint="qkv_quant", allow_early_resolve=True):
        col = block * MX_K_TILE
        tile = pl.load(x, [0, col], [T_PAD, MX_K_TILE], valid_shape=[num_tokens, MX_K_TILE])
        padded = pl.set_validshape(pl.fillpad(tile, pad_value=pl.PadValue.zero), T_PAD, MX_K_TILE)
        data, codes = pl.quant_mx(padded, group_axis=1, quant_scale_alg="ocp")
        pl.store(data, [0, col], payload)
        pl.store(pl.reshape(codes, [1, QKV_SCALE_TILE]), [0, block * QKV_SCALE_TILE], scales)
    return payload, scales


@pl.jit.inline(auto_scope=False)
def attention_norm_quant(
    residual: pl.Tensor, pre: pl.Tensor, weight: pl.Tensor, normalized: pl.Tensor, num_tokens: pl.Scalar[pl.INT32],
    collapsed: pl.Tensor, sq_partials: pl.Tensor, use_collapsed: pl.Scalar[pl.BOOL], write_bf16: pl.constexpr,
):
    payload = pl.create_tensor([T_PAD, D], dtype=pl.FP8E4M3FN)
    scales = pl.create_tensor([1, T_PAD * (D // 32)], dtype=pl.FP8E8M0)
    inv_rms = pl.create_tensor([T_PAD, 1], dtype=pl.FP32)
    if use_collapsed:
        hc_norm_quant_from_collapsed(
            collapsed, sq_partials, weight, num_tokens, normalized, payload, scales, inv_rms,
            write_bf16, emit_hc_inv_rms=True,
        )
    else:
        hc_head_norm(residual, pre, weight, normalized, num_tokens, worker_limit=64)
        qkv_quant_into(normalized, num_tokens, payload, scales)
        hc_rms(residual, inv_rms, rms_worker_limit=64)
    return payload, scales, inv_rms


@pl.jit.inline(auto_scope=False)
def _project_q_a_kv_into(
    payload: pl.Tensor, scales: pl.Tensor, wq_a: pl.Tensor, wq_a_scale: pl.Tensor,
    wkv: pl.Tensor, wkv_scale: pl.Tensor, kv: pl.Tensor, active: pl.Scalar[pl.INDEX],
    projected: pl.Tensor, q_sq_partials: pl.Tensor,
):
    """Project Q-A and KV into pre-allocated output tensors."""
    wq_a_nz: pl.Tensor[[D, Q_LORA], pl.FP8E4M3FN, pl.NZ] = wq_a[:, :]
    wkv_nz: pl.Tensor[[D, HEAD_DIM], pl.FP8E4M3FN, pl.NZ] = wkv[:, :]
    jobs = Q_LORA // Q_PROJ_TILE + HEAD_DIM // QKV_KV_N_TILE
    workers = pl.min(jobs, pl.system.available_cluster_count())
    for worker in pl.spmd(workers, name_hint="proj_q_a_kv", allow_early_resolve=True):
        for block in pl.range(worker, jobs, pl.tile.get_block_num()):
            if block < Q_LORA // Q_PROJ_TILE:
                col = block * Q_PROJ_TILE
                acc = mx_projection_tile(
                    payload, scales, wq_a_nz, wq_a_scale,
                    0, 0, col, D, 512, Q_PROJ_TILE, banks=1, batched_nz=False, scale_slot=0,
                )
                acc_vec = pl.tile.move(
                    acc, target_memory=pl.Mem.Vec, blayout=pl.TileLayout.row_major, slayout=pl.TileLayout.none_box,
                )
                projected_bf16 = pl.cast(acc_vec, pl.BF16, mode="rint")
                pl.store(projected_bf16, [0, col], projected)
                rounded_rows = pl.reshape(projected_bf16, [T_PAD * Q_PROJ_TILE])
                row_squares = pl.tile.full([T_PAD], dtype=pl.FP32, value=0.0)
                row_squares = pl.tile.move(row_squares, target_memory=pl.Mem.Vec)
                with pl.reg_scope():
                    mask = pl.reg.full_mask(lanes=Q_PROJ_TILE)
                    for row in pl.hardware_loop(active):
                        values = pl.reg.load(rounded_rows, row * Q_PROJ_TILE, lanes=Q_PROJ_TILE)
                        values = pl.reg.convert(values, dtype=pl.FP32)
                        squares = pl.reg.mul(values, values, mask)
                        partial = pl.reg.reduce_sum(squares, mask, reassoc=True)
                        _ = pl.reg.store(row_squares, row, partial)
                pl.store(pl.reshape(row_squares, [1, T_PAD]), [block, 0], q_sq_partials)
            else:
                col = block % (Q_LORA // Q_PROJ_TILE) * QKV_KV_N_TILE
                _project_kv_tile(payload, scales, wkv_nz, wkv_scale, kv, active, col, QKV_KV_N_TILE)
    return projected, q_sq_partials


@pl.jit.inline(auto_scope=False)
def _project_q_a_kv(
    payload: pl.Tensor, scales: pl.Tensor, wq_a: pl.Tensor, wq_a_scale: pl.Tensor,
    wkv: pl.Tensor, wkv_scale: pl.Tensor, kv: pl.Tensor, active: pl.Scalar[pl.INDEX],
):
    projected = pl.create_tensor([T_PAD, Q_LORA], dtype=pl.BF16)
    q_sq_partials = pl.create_tensor([Q_LORA // Q_PROJ_TILE, T_PAD], dtype=pl.FP32)
    return _project_q_a_kv_into(payload, scales, wq_a, wq_a_scale, wkv, wkv_scale, kv, active, projected, q_sq_partials)


@pl.jit.inline(auto_scope=False)
def _normalize_project_q(
    projected: pl.Tensor, q_sq_partials: pl.Tensor, q_norm_weight: pl.Tensor,
    wq_b: pl.Tensor, wq_b_scale: pl.Tensor, rope_cos: pl.Tensor, rope_sin: pl.Tensor,
    kv: pl.Tensor, kv_norm_weight: pl.Tensor, slots: pl.Tensor, cache: pl.Tensor,
    query_latent: pl.Tensor, query: pl.Tensor, active: pl.Scalar[pl.INDEX], padded_query: pl.constexpr,
):
    qb_payload = pl.create_tensor([T_PAD, Q_LORA], dtype=pl.FP8E4M3FN)
    qb_scales = pl.create_tensor([1, T_PAD * (Q_LORA // 32)], dtype=pl.FP8E8M0)
    q_norm_quant_from_partials(projected, q_sq_partials, q_norm_weight, query_latent, qb_payload, qb_scales, active)
    wq_b_nz: pl.Tensor[[Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN, pl.NZ] = wq_b[:, :]
    flat_cache = pl.reshape(cache, [pl.tensor.dim(cache, 0) * WINDOW_PAGE_SIZE, WINDOW_CACHE_BYTES])
    workers = pl.min(LOCAL_H * HEAD_DIM // ROPE_DIM, pl.system.available_cluster_count())
    with pl.spmd(workers, name_hint="proj_q_b_publish_window", sync_start=True, allow_early_resolve=True) as q_b_ready:
        if padded_query:
            _project_q_b_publish_padded(
                qb_payload, qb_scales, wq_b_nz, wq_b_scale, rope_cos, rope_sin,
                kv, kv_norm_weight, slots, active, flat_cache, query,
            )
        else:
            _project_q_b_publish(
                qb_payload, qb_scales, wq_b_nz, wq_b_scale, rope_cos, rope_sin,
                kv, kv_norm_weight, slots, active, flat_cache, query,
            )
    return qb_payload, qb_scales, q_b_ready



_MK1_KDIR = Path(__file__).resolve().parent / "kernels"

@pl.jit.extern(
    core_type="aic",
    aic_source=_MK1_KDIR / "mk1_qakv_l1_prime.cpp",
    include_dirs=(pto_isa_include_dir(), str(_MK1_KDIR)),
)
def _mk1_qakv_l1_prime_ext(
    wq_a: pl.Tensor[None, pl.FP8E4M3FN, pl.NZ],
    wq_a_scale: pl.Tensor,
    wkv: pl.Tensor[None, pl.FP8E4M3FN, pl.NZ],
    wkv_scale: pl.Tensor,
):
    ...


@pl.jit.extern(
    core_type="mixed",
    aic_source=_MK1_KDIR / "mk1_qakv_l1_compute.cpp",
    aiv_source=_MK1_KDIR / "mk1_qakv_l1_compute.cpp",
    include_dirs=(pto_isa_include_dir(), str(_MK1_KDIR)),
    dual_aiv_dispatch=True,
)
def _mk1_qakv_l1_compute_ext(
    payload: pl.Tensor,
    scales: pl.Tensor,
    projected: pl.Out[pl.Tensor],
    q_sq_partials: pl.Out[pl.Tensor],
    kv: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INT32],
):
    ...


if HAS_CLUSTER_LEASE:
    @pl.jit.inline(auto_scope=False)
    def prime_next_mk1_qakv(
        wq_a: pl.Tensor, wq_a_scale: pl.Tensor, wkv: pl.Tensor, wkv_scale: pl.Tensor,
        wire_ready: pl.Scalar[pl.TASK_ID],
    ):
        prime_qakv_tid = pl.system.task_invalid()
        if pl.system.available_cluster_count() >= 32:
            wq_a_nz: pl.Tensor[[D, Q_LORA], pl.FP8E4M3FN, pl.NZ] = wq_a[:, :]
            wkv_nz: pl.Tensor[[D, HEAD_DIM], pl.FP8E4M3FN, pl.NZ] = wkv[:, :]
            with pl.spmd(28, name_hint="prime_mk1_qakv_l1", allow_early_resolve=True, deps=[wire_ready]) as prime_qakv_tid:
                _mk1_qakv_l1_prime_ext(wq_a_nz, wq_a_scale, wkv_nz, wkv_scale)
            pl.system.set_task_cluster_pin(prime_qakv_tid, 0)
        return prime_qakv_tid

    @pl.jit.inline(auto_scope=False)
    def qkv_proj_rope_l1(
        payload: pl.Tensor, scales: pl.Tensor, wq_a: pl.Tensor, wq_a_scale: pl.Tensor, q_norm_weight: pl.Tensor,
        wq_b: pl.Tensor, wq_b_scale: pl.Tensor, wkv: pl.Tensor, wkv_scale: pl.Tensor, kv_norm_weight: pl.Tensor,
        rope_cos: pl.Tensor, rope_sin: pl.Tensor, slots: pl.Tensor, cache: pl.Tensor,
        query_latent: pl.Tensor, query: pl.Tensor, num_tokens: pl.Scalar[pl.INT32],
        use_l1_prime: pl.Scalar[pl.BOOL], prime_qakv_tid: pl.Scalar[pl.TASK_ID],
    ):
        active = pl.max(0, pl.min(pl.cast(num_tokens, pl.INDEX), T_PAD))
        kv = pl.create_tensor([T_PAD, HEAD_DIM], dtype=pl.BF16)
        projected = pl.create_tensor([T_PAD, Q_LORA], dtype=pl.BF16)
        q_sq_partials = pl.create_tensor([Q_LORA // Q_PROJ_TILE, T_PAD], dtype=pl.FP32)
        if use_l1_prime and pl.system.available_cluster_count() >= 32:
            with pl.spmd(28, name_hint="proj_qakv_l1", allow_early_resolve=True, deps=[prime_qakv_tid]) as comp_tid:
                _mk1_qakv_l1_compute_ext(payload, scales, projected, q_sq_partials, kv, pl.cast(active, pl.INT32))
            pl.system.set_task_cluster_pin(comp_tid, 0)
            pl.system.set_task_cluster_lease(comp_tid, prime_qakv_tid, 5)
        else:
            _project_q_a_kv_into(payload, scales, wq_a, wq_a_scale, wkv, wkv_scale, kv, active, projected, q_sq_partials)
        qb_payload, qb_scales, _ = _normalize_project_q(
            projected, q_sq_partials, q_norm_weight,
            wq_b, wq_b_scale, rope_cos, rope_sin,
            kv, kv_norm_weight, slots, cache, query_latent, query, active, False,
        )
        return qb_payload, qb_scales
else:
    @pl.jit.inline(auto_scope=False)
    def prime_next_mk1_qakv(
        wq_a: pl.Tensor, wq_a_scale: pl.Tensor, wkv: pl.Tensor, wkv_scale: pl.Tensor,
        wire_ready: pl.Scalar[pl.TASK_ID],
    ):
        return pl.system.task_invalid()

    @pl.jit.inline(auto_scope=False)
    def qkv_proj_rope_l1(
        payload: pl.Tensor, scales: pl.Tensor, wq_a: pl.Tensor, wq_a_scale: pl.Tensor, q_norm_weight: pl.Tensor,
        wq_b: pl.Tensor, wq_b_scale: pl.Tensor, wkv: pl.Tensor, wkv_scale: pl.Tensor, kv_norm_weight: pl.Tensor,
        rope_cos: pl.Tensor, rope_sin: pl.Tensor, slots: pl.Tensor, cache: pl.Tensor,
        query_latent: pl.Tensor, query: pl.Tensor, num_tokens: pl.Scalar[pl.INT32],
        use_l1_prime: pl.Scalar[pl.BOOL], prime_qakv_tid: pl.Scalar[pl.TASK_ID],
    ):
        return qkv_proj_rope(
            payload, scales, wq_a, wq_a_scale, q_norm_weight, wq_b, wq_b_scale,
            wkv, wkv_scale, kv_norm_weight, rope_cos, rope_sin, slots, cache,
            query_latent, query, num_tokens,
        )


@pl.jit.inline(auto_scope=False)
def _qkv_proj_rope(
    payload: pl.Tensor, scales: pl.Tensor, wq_a: pl.Tensor, wq_a_scale: pl.Tensor, q_norm_weight: pl.Tensor,
    wq_b: pl.Tensor, wq_b_scale: pl.Tensor, wkv: pl.Tensor, wkv_scale: pl.Tensor, kv_norm_weight: pl.Tensor,
    rope_cos: pl.Tensor, rope_sin: pl.Tensor, slots: pl.Tensor, cache: pl.Tensor,
    query_latent: pl.Tensor, query: pl.Tensor, num_tokens: pl.Scalar[pl.INT32], padded_query: pl.constexpr,
):
    """Project local query heads and publish window rows."""
    active = pl.max(0, pl.min(pl.cast(num_tokens, pl.INDEX), T_PAD))
    kv = pl.create_tensor([T_PAD, HEAD_DIM], dtype=pl.BF16)
    projected, q_sq_partials = _project_q_a_kv(payload, scales, wq_a, wq_a_scale, wkv, wkv_scale, kv, active)
    return _normalize_project_q(
        projected, q_sq_partials, q_norm_weight,
        wq_b, wq_b_scale, rope_cos, rope_sin,
        kv, kv_norm_weight, slots, cache, query_latent, query, active, padded_query,
    )


@pl.jit.inline(auto_scope=False)
def qkv_proj_rope(
    payload: pl.Tensor, scales: pl.Tensor, wq_a: pl.Tensor, wq_a_scale: pl.Tensor, q_norm_weight: pl.Tensor,
    wq_b: pl.Tensor, wq_b_scale: pl.Tensor, wkv: pl.Tensor, wkv_scale: pl.Tensor, kv_norm_weight: pl.Tensor,
    rope_cos: pl.Tensor, rope_sin: pl.Tensor, slots: pl.Tensor, cache: pl.Tensor,
    query_latent: pl.Tensor, query: pl.Tensor, num_tokens: pl.Scalar[pl.INT32],
):
    qb_payload, qb_scales, _ = _qkv_proj_rope(
        payload, scales, wq_a, wq_a_scale, q_norm_weight, wq_b, wq_b_scale,
        wkv, wkv_scale, kv_norm_weight, rope_cos, rope_sin, slots, cache,
        query_latent, query, num_tokens, False,
    )
    return qb_payload, qb_scales


@pl.jit.inline(auto_scope=False)
def qkv_proj_rope_padded(
    payload: pl.Tensor, scales: pl.Tensor, wq_a: pl.Tensor, wq_a_scale: pl.Tensor, q_norm_weight: pl.Tensor,
    wq_b: pl.Tensor, wq_b_scale: pl.Tensor, wkv: pl.Tensor, wkv_scale: pl.Tensor, kv_norm_weight: pl.Tensor,
    rope_cos: pl.Tensor, rope_sin: pl.Tensor, slots: pl.Tensor, cache: pl.Tensor,
    query_latent: pl.Tensor, query: pl.Tensor, num_tokens: pl.Scalar[pl.INT32],
):
    return _qkv_proj_rope(
        payload, scales, wq_a, wq_a_scale, q_norm_weight, wq_b, wq_b_scale,
        wkv, wkv_scale, kv_norm_weight, rope_cos, rope_sin, slots, cache,
        query_latent, query, num_tokens, True,
    )


@pl.jit.inline(auto_scope=False)
def _window_postprocess(
    raw: pl.Tile[[WINDOW_ROW_TILE * WINDOW_HEAD_DIM], pl.BF16, pl.Mem.Vec],
    weight: pl.Tile[[WINDOW_HEAD_DIM], pl.BF16, pl.Mem.Vec],
    cosine: pl.Tile[[WINDOW_ROW_TILE * 32], pl.FP32, pl.Mem.Vec],
    sine: pl.Tile[[WINDOW_ROW_TILE * 32], pl.FP32, pl.Mem.Vec],
    rows: pl.Scalar[pl.INDEX],
):
    packed = pl.tile.create([WINDOW_ROW_TILE * WINDOW_HEAD_DIM], dtype=pl.UINT8, target_memory=pl.Mem.Vec)
    factors = pl.tile.create([WINDOW_ROW_TILE * 8], dtype=pl.UINT32, target_memory=pl.Mem.Vec)
    rounded_rows = pl.tile.create([WINDOW_ROW_TILE * WINDOW_HEAD_DIM], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    inverse_tiles = pl.tile.create([WINDOW_ROW_TILE * 64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    expanded = pl.tile.create([WINDOW_ROW_TILE * WINDOW_HEAD_DIM], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        for prepare_row in pl.hardware_loop(rows):
            for prepare_chunk in pl.hardware_loop(WINDOW_HEAD_DIM // 128):
                prepare_offset = prepare_row * WINDOW_HEAD_DIM + prepare_chunk * 128
                prepare_source = pl.reg.load(raw, prepare_offset, lanes=128)
                prepare_value = pl.reg.convert(prepare_source, dtype=pl.FP32)
                _expanded = pl.reg.store(expanded, prepare_offset, prepare_value)

    with pl.reg_scope():
        full = pl.reg.full_mask(lanes=64)
        for row in pl.hardware_loop(rows):
            partials = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
            lane = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
            for chunk in pl.hardware_loop(4):
                left = pl.reg.load(expanded, row * WINDOW_HEAD_DIM + chunk * 64, lanes=64)
                right = pl.reg.load(expanded, row * WINDOW_HEAD_DIM + 256 + chunk * 64, lanes=64)
                square = pl.reg.add(pl.reg.mul(left, left, full), pl.reg.mul(right, right, full), full)
                partial = pl.reg.reduce_sum(square, full, reassoc=True)
                partial = pl.reg.broadcast(partial, lanes=64, dtype=pl.FP32)
                slot_index = pl.cast(chunk, pl.UINT32)
                slot = pl.reg.compares(lane, slot_index, full, predicate="eq")
                partials = pl.reg.select(slot, partial, partials)
            partial_mask = pl.reg.active_mask(4, lanes=64)
            total = pl.reg.reduce_sum(partials, partial_mask, reassoc=True)
            total = pl.reg.broadcast(total, lanes=64, dtype=pl.FP32)
            variance = pl.reg.adds(pl.reg.muls(total, 1.0 / WINDOW_HEAD_DIM, full), EPS, full)
            _variance_written = pl.reg.store(inverse_tiles, row * 64, variance, full)

    with pl.reg_scope():
        correction_full = pl.reg.full_mask(lanes=64)
        correction_one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
        for correction_row in pl.hardware_loop(rows):
            correction_variance = pl.reg.load(inverse_tiles, correction_row * 64, lanes=64)
            reciprocal = pl.reg.div(correction_one, correction_variance, correction_full)
            root = pl.reg.sqrt(reciprocal, correction_full)
            product = pl.reg.mul(pl.reg.muls(correction_variance, -0.5, correction_full), root, correction_full)
            three_halves = pl.reg.broadcast(1.5, lanes=64, dtype=pl.FP32)
            factor = pl.reg.mula(three_halves, product, root, correction_full)
            inverse = pl.reg.mul(root, factor, correction_full)
            negative_variance = pl.reg.muls(correction_variance, -1.0, correction_full)
            correction = pl.reg.mula(correction_one, negative_variance, reciprocal, correction_full)
            negative_inverse = pl.reg.muls(inverse, -1.0, correction_full)
            error = pl.reg.mula(reciprocal, negative_inverse, inverse, correction_full)
            correction = pl.reg.mula(correction, correction_variance, error, correction_full)
            correction = pl.reg.mul(correction, inverse, correction_full)
            half = pl.reg.broadcast(0.5, lanes=64, dtype=pl.FP32)
            inverse = pl.reg.mula(inverse, correction, half, correction_full)
            variance_bits = pl.reg.interpret_cast(correction_variance, dtype=pl.UINT32)
            is_infinite = pl.reg.compares(variance_bits, 2139095040, correction_full, predicate="eq")
            is_zero = pl.reg.compares(variance_bits, 0, correction_full, predicate="eq")
            zero = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
            infinity_bits = pl.reg.broadcast(2139095040, lanes=64, dtype=pl.UINT32)
            infinity = pl.reg.interpret_cast(infinity_bits, dtype=pl.FP32)
            inverse = pl.reg.select(is_infinite, zero, inverse)
            inverse = pl.reg.select(is_zero, infinity, inverse)
            _inverses_written = pl.reg.store(inverse_tiles, correction_row * 64, inverse, correction_full)

    with pl.reg_scope():
        rope_full = pl.reg.full_mask(lanes=64)
        rope_lower = pl.reg.active_mask(32, lanes=64)
        for rope_row in pl.hardware_loop(rows):
            rope_inverse = pl.reg.load(inverse_tiles, rope_row * 64, lanes=64)
            cos = pl.reg.load(cosine, rope_row * 32, lanes=64)
            sin = pl.reg.load(sine, rope_row * 32, lanes=64)
            for segment in pl.hardware_loop(WINDOW_HEAD_DIM // 64 - 1):
                offset = rope_row * WINDOW_HEAD_DIM + segment * 64
                value = pl.reg.load(expanded, offset, lanes=64)
                gain = pl.reg.convert(pl.reg.load(weight, segment * 64, lanes=64), dtype=pl.FP32)
                normalized = pl.reg.mul(pl.reg.mul(value, rope_inverse, rope_full), gain, rope_full)
                bf = pl.reg.convert(normalized, dtype=pl.BF16, rounding="R", saturate=False)
                _stored_prefix = pl.reg.store(rounded_rows, offset, bf, rope_full)
            offset = rope_row * WINDOW_HEAD_DIM + (WINDOW_HEAD_DIM // 64 - 1) * 64
            value = pl.reg.load(expanded, offset, lanes=64)
            gain = pl.reg.convert(pl.reg.load(weight, (WINDOW_HEAD_DIM // 64 - 1) * 64, lanes=64), dtype=pl.FP32)
            normalized = pl.reg.mul(pl.reg.mul(value, rope_inverse, rope_full), gain, rope_full)
            bf = pl.reg.convert(normalized, dtype=pl.BF16, rounding="R", saturate=False)
            value = pl.reg.convert(bf, dtype=pl.FP32)
            even, odd = pl.reg.dintlv(value, value, rope_full)
            real = pl.reg.sub(pl.reg.mul(even, cos, rope_lower), pl.reg.mul(odd, sin, rope_lower), rope_lower)
            imag = pl.reg.add(pl.reg.mul(even, sin, rope_lower), pl.reg.mul(odd, cos, rope_lower), rope_lower)
            rotated, _unused = pl.reg.intlv(real, imag, rope_full)
            bf = pl.reg.convert(rotated, dtype=pl.BF16, rounding="R", saturate=False)
            _stored_tail = pl.reg.store(rounded_rows, offset, bf, rope_full)

    with pl.reg_scope():
        encode_mask = pl.reg.full_mask(lanes=64)
        group_mask = pl.reg.full_mask(lanes=2)
        first_index = pl.reg.broadcast(0, lanes=64, dtype=pl.UINT32)
        last_lane = pl.reg.broadcast(63, lanes=64, dtype=pl.UINT32)
        scale_words = pl.reg.broadcast(0, lanes=64, dtype=pl.UINT32)
        for encode_row in pl.hardware_loop(rows):
            for encode_segment in pl.hardware_loop(WINDOW_HEAD_DIM // 64):
                encode_offset = encode_row * WINDOW_HEAD_DIM + encode_segment * 64
                rounded_value = pl.reg.load(rounded_rows, encode_offset, lanes=64)
                encode_value = pl.reg.convert(rounded_value, dtype=pl.FP32)
                magnitude = pl.reg.abs(encode_value, encode_mask)
                # Compute one scale per 32 values before broadcasting it to the payload lanes.
                group_max = pl.reg.reduce_max(magnitude, encode_mask, group_size=32)
                group_scale = pl.reg.muls(pl.reg.maximums(group_max, 1.0e-4, group_mask), 1.0 / 448.0, group_mask)
                scale_exponent_bits = pl.reg.interpret_cast(group_scale, dtype=pl.INT32)
                rounded_bits = pl.reg.adds(scale_exponent_bits, 8388607, group_mask)
                exponent = pl.reg.shift_rights(rounded_bits, 23, group_mask)
                power_bits = pl.reg.shift_lefts(exponent, 23, group_mask)
                group_scale = pl.reg.interpret_cast(power_bits, dtype=pl.FP32)
                scale = pl.reg.group_broadcast(group_scale, lanes=64)
                quantized = pl.reg.div(encode_value, scale, encode_mask)
                fp8 = pl.reg.convert(quantized, dtype=pl.FP8E4M3FN, rounding="R", saturate=False)
                bytes8 = pl.reg.interpret_cast(fp8, dtype=pl.UINT8)
                _packed = pl.reg.store(packed, encode_offset, bytes8)
                # Pack two BF16 scale codes per segment.
                scale_bits = pl.reg.interpret_cast(scale, dtype=pl.UINT32)
                high_bits = pl.reg.gather_lanes(scale_bits, last_lane)
                low_bits = pl.reg.shift_rights(scale_bits, 16, encode_mask)
                codes = pl.reg.bitwise_or(low_bits, high_bits, encode_mask)
                code_index = encode_row * 8 + encode_segment
                before = pl.reg.active_mask(code_index, lanes=64)
                through = pl.reg.active_mask(code_index + 1, lanes=64)
                code_lane = pl.reg.mask_xor(before, through)
                code_word = pl.reg.gather_lanes(codes, first_index)
                scale_words = pl.reg.select(code_lane, code_word, scale_words)
        _factors = pl.reg.store(factors, 0, scale_words)
    return packed, factors


@pl.jit.inline(auto_scope=False)
def _flush_window(
    inputs: pl.Tile[[WINDOW_ROW_TILE, WINDOW_HEAD_DIM], pl.BF16, pl.Mem.Vec],
    weight: pl.Tile[[WINDOW_HEAD_DIM], pl.BF16, pl.Mem.Vec],
    cosine: pl.Tile[[WINDOW_ROW_TILE, 32], pl.FP32, pl.Mem.Vec],
    sine: pl.Tile[[WINDOW_ROW_TILE, 32], pl.FP32, pl.Mem.Vec],
    targets: pl.Tile[[WINDOW_ROW_TILE], pl.INT64, pl.Mem.Vec],
    rows: pl.Scalar[pl.INDEX],
    cache: pl.Tensor,
):
    raw = pl.reshape(inputs, [WINDOW_ROW_TILE * WINDOW_HEAD_DIM])
    cos = pl.reshape(cosine, [WINDOW_ROW_TILE * 32])
    sin = pl.reshape(sine, [WINDOW_ROW_TILE * 32])
    # Expose the populated prefix as valid columns for the specialized VF calls.
    raw = pl.reshape(raw, [1, WINDOW_ROW_TILE * WINDOW_HEAD_DIM])
    raw = pl.tile.slice(raw, [1, WINDOW_ROW_TILE * WINDOW_HEAD_DIM], [0, 0], valid_shape=[1, rows * WINDOW_HEAD_DIM])
    raw = pl.reshape(raw, [WINDOW_ROW_TILE * WINDOW_HEAD_DIM])
    cos = pl.reshape(cos, [1, WINDOW_ROW_TILE * 32])
    cos = pl.tile.slice(cos, [1, WINDOW_ROW_TILE * 32], [0, 0], valid_shape=[1, rows * 32])
    cos = pl.reshape(cos, [WINDOW_ROW_TILE * 32])
    sin = pl.reshape(sin, [1, WINDOW_ROW_TILE * 32])
    sin = pl.tile.slice(sin, [1, WINDOW_ROW_TILE * 32], [0, 0], valid_shape=[1, rows * 32])
    sin = pl.reshape(sin, [WINDOW_ROW_TILE * 32])
    # A constant row count lets PTOAS prove the VF buffers do not overlap.
    if rows == 2:
        payload, factors = _window_postprocess(raw, weight, cos, sin, 2)
    elif rows == 3:
        payload, factors = _window_postprocess(raw, weight, cos, sin, 3)
    elif rows == 4:
        payload, factors = _window_postprocess(raw, weight, cos, sin, 4)
    elif rows == 5:
        payload, factors = _window_postprocess(raw, weight, cos, sin, 5)
    elif rows == 6:
        payload, factors = _window_postprocess(raw, weight, cos, sin, 6)
    elif rows == 7:
        payload, factors = _window_postprocess(raw, weight, cos, sin, 7)
    else:
        # Keep the dynamic one-row tail: PTOAS 0.72 exhausts its layout search
        # when specializing it. A full batch reaches here with constant WINDOW_ROW_TILE.
        payload, factors = _window_postprocess(raw, weight, cos, sin, rows)
    payload_rows = pl.reshape(payload, [WINDOW_ROW_TILE, WINDOW_HEAD_DIM])
    factor_bytes = pl.reinterpret_view(factors, pl.UINT8)
    factor_rows = pl.reshape(factor_bytes, [WINDOW_ROW_TILE, WINDOW_HEAD_DIM // 16])
    end = pl.cast(0, pl.INDEX)
    for row in pl.range(rows):
        if row == end:
            slot = pl.tile.read(targets, [row])
            count = 1
            for next_row in pl.range(row + 1, rows):
                next_slot = pl.tile.read(targets, [next_row])
                if next_row == row + count and next_slot == slot + count:
                    count = count + 1
            if row == 0:
                value = pl.tile.slice(
                    payload_rows, [WINDOW_ROW_TILE, WINDOW_HEAD_DIM], [0, 0], valid_shape=[count, WINDOW_HEAD_DIM],
                )
                factor = pl.tile.slice(
                    factor_rows, [WINDOW_ROW_TILE, WINDOW_HEAD_DIM // 16], [0, 0], valid_shape=[count, WINDOW_HEAD_DIM // 16],
                )
                pl.store(value, [slot, 0], cache)
                pl.store(factor, [slot, WINDOW_HEAD_DIM], cache)
            else:
                for offset in pl.range(count):
                    row_value = pl.tile.slice(payload_rows, [1, WINDOW_HEAD_DIM], [row + offset, 0])
                    row_factor = pl.tile.slice(factor_rows, [1, WINDOW_HEAD_DIM // 16], [row + offset, 0])
                    pl.store(row_value, [slot + offset, 0], cache)
                    pl.store(row_factor, [slot + offset, WINDOW_HEAD_DIM], cache)
            end = row + count
    return cache


@pl.jit.inline(auto_scope=False)
def _window_slot_owner(slot: pl.Scalar[pl.INT64], workers: pl.Scalar[pl.UINT64]):
    # Space a page's stripes across the workers and rotate equal offsets by page.
    unsigned_slot = pl.cast(slot, pl.UINT64)
    page = unsigned_slot // WINDOW_PAGE_SIZE
    stripe = (unsigned_slot % WINDOW_PAGE_SIZE) // WINDOW_OWNER_ROWS
    stripes_per_page = WINDOW_PAGE_SIZE // WINDOW_OWNER_ROWS
    return (page + stripe * workers // stripes_per_page) % workers


@pl.jit.inline(auto_scope=False)
def _publish_window_rows(
    source: pl.Tensor,
    weight: pl.Tensor,
    cosine: pl.Tensor,
    sine: pl.Tensor,
    slots: pl.Tensor,
    cache: pl.Tensor,
    num_tokens: pl.Scalar[pl.INDEX],
    worker: pl.Scalar[pl.UINT64],
    workers: pl.Scalar[pl.UINT64],
):
    """Normalize, rotate, quantize, and publish rows owned by this worker."""
    gamma = pl.load(weight, [0], [WINDOW_HEAD_DIM], target_memory=pl.Mem.Vec)
    inputs = pl.tile.create([WINDOW_ROW_TILE, WINDOW_HEAD_DIM], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    cosv = pl.tile.create([WINDOW_ROW_TILE, 32], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    sinv = pl.tile.create([WINDOW_ROW_TILE, 32], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    targets = pl.tile.create([WINDOW_ROW_TILE], dtype=pl.INT64, target_memory=pl.Mem.Vec)
    pending = 0
    for base in pl.range(0, num_tokens, WINDOW_SLOT_TILE):
        count = pl.min(WINDOW_SLOT_TILE, num_tokens - base)
        slot_tile = pl.load(slots, [base], [WINDOW_SLOT_TILE], valid_shape=[count], target_memory=pl.Mem.Vec)
        for lane in pl.range(count):
            slot = pl.tile.read(slot_tile, [lane])
            accepted = False
            if slot >= 0:
                accepted = _window_slot_owner(slot, workers) == worker
            if accepted:
                pl.tile.write(targets, [pending], slot)
                token = base + lane
                inputs = pl.tile.gather_row(
                    inputs, source, [pending, 0], [token, 0], [WINDOW_ROW_TILE, WINDOW_HEAD_DIM], valid_shape=[1, WINDOW_HEAD_DIM],
                )
                cosv = pl.tile.gather_row(
                    cosv, cosine, [pending, 0], [token, 0], [WINDOW_ROW_TILE, 32], valid_shape=[1, 32],
                )
                sinv = pl.tile.gather_row(
                    sinv, sine, [pending, 0], [token, 0], [WINDOW_ROW_TILE, 32], valid_shape=[1, 32],
                )
                pending = pending + 1
                if pending == WINDOW_ROW_TILE:
                    cache = _flush_window(inputs, gamma, cosv, sinv, targets, WINDOW_ROW_TILE, cache)
                    pending = 0
    if pending > 0:
        cache = _flush_window(inputs, gamma, cosv, sinv, targets, pending, cache)
    return cache


@pl.jit.incore
def norm_rope_publish(
    source: pl.Tensor, weight: pl.Tensor, cosine: pl.Tensor, sine: pl.Tensor,
    slots: pl.Tensor, cache: pl.InOut[pl.Tensor], num_tokens: pl.Scalar[pl.INT32],
) -> pl.Tensor:
    worker = pl.cast(pl.tile.get_block_idx(), pl.UINT64)
    workers = pl.cast(pl.tile.get_block_num(), pl.UINT64)
    return _publish_window_rows(source, weight, cosine, sine, slots, cache, pl.cast(num_tokens, pl.INDEX), worker, workers)


@pl.jit.inline(auto_scope=False)
def window_publish(
    kv_projection: pl.Tensor,
    kv_norm_weight: pl.Tensor,
    rope_cos: pl.Tensor,
    rope_sin: pl.Tensor,
    slots: pl.Tensor,
    cache: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
):
    """Fuse RMSNorm, RoPE, group-32 FP8 quantization, and window cache publication."""
    workers = pl.max(1, pl.min(num_tokens, WINDOW_PUBLISH_WORKER_TILE))
    cache_rows = pl.tensor.dim(cache, 0) * WINDOW_PAGE_SIZE
    flat_cache = pl.reshape(cache, [cache_rows, 544])
    with pl.spmd(workers, name_hint="norm_rope_pub_win", allow_early_resolve=True):
        _published = norm_rope_publish(kv_projection, kv_norm_weight, rope_cos, rope_sin, slots, flat_cache, num_tokens)
    return cache


@pl.jit.inline(auto_scope=False)
def _store_q_b_rope_tail(
    tail: pl.Tile[[M_TILE, ROPE_DIM], pl.FP32, pl.Mem.Vec],  # noqa: F821 - inline constexpr
    cos_tile: pl.Tile[[M_TILE, 32], pl.FP32, pl.Mem.Vec],  # noqa: F821
    sin_tile: pl.Tile[[M_TILE, 32], pl.FP32, pl.Mem.Vec],  # noqa: F821
    output: pl.Tensor,
    row: pl.Scalar[pl.INDEX],
    col: pl.Scalar[pl.INDEX],
    valid_rows: pl.Scalar[pl.INDEX],
    M_TILE: pl.constexpr,
):
    """Round the full FIFO tile to BF16 and rotate each active row on AIV0."""
    cos_tile = pl.set_validshape(cos_tile, M_TILE, 32)
    sin_tile = pl.set_validshape(sin_tile, M_TILE, 32)
    cos_values = pl.reshape(cos_tile, [M_TILE * 32])
    sin_values = pl.reshape(sin_tile, [M_TILE * 32])
    rounded = pl.cast(tail, pl.BF16, mode="rint")
    source = pl.reshape(rounded, [M_TILE * ROPE_DIM])
    rotated = pl.tile.create([M_TILE * ROPE_DIM], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        full = pl.reg.full_mask(lanes=64)
        for pair_rows in pl.hardware_loop(M_TILE // 2):
            c = pl.reg.load(cos_values, offset=pair_rows * 64, lanes=64)
            s = pl.reg.load(sin_values, offset=pair_rows * 64, lanes=64)
            raw0 = pl.reg.load(source, offset=pair_rows * 128, lanes=64)
            raw1 = pl.reg.load(source, offset=pair_rows * 128 + 64, lanes=64)
            x0 = pl.reg.convert(raw0, dtype=pl.FP32)
            x1 = pl.reg.convert(raw1, dtype=pl.FP32)
            even, odd = pl.reg.dintlv(x0, x1, full)
            ec = pl.reg.mul(even, c, full)
            os = pl.reg.mul(odd, s, full)
            es = pl.reg.mul(even, s, full)
            oc = pl.reg.mul(odd, c, full)
            real = pl.reg.sub(ec, os, full)
            imag = pl.reg.add(es, oc, full)
            low, high = pl.reg.intlv(real, imag, full)
            bf0 = pl.reg.convert(low, dtype=pl.BF16, rounding="R", saturate=False)
            bf1 = pl.reg.convert(high, dtype=pl.BF16, rounding="R", saturate=False)
            _low = pl.reg.store(rotated, offset=pair_rows * 128, value=bf0)
            _high = pl.reg.store(rotated, offset=pair_rows * 128 + 64, value=bf1)
    result = pl.reshape(rotated, [M_TILE, ROPE_DIM])
    result = pl.set_validshape(result, valid_rows, ROPE_DIM)
    return pl.store(result, [row, col], output)


@pl.jit.inline(auto_scope=False)
def _project_q_b_tiles(
    payload: pl.Tensor, scales: pl.Tensor, weight: pl.Tensor[None, pl.FP8E4M3FN, pl.NZ], weight_scale: pl.Tensor,
    active: pl.Scalar[pl.INDEX], query: pl.Out[pl.Tensor],
):
    worker = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    for strip in pl.range(worker, LOCAL_H * HEAD_DIM // ROPE_DIM, workers):
        col = strip * ROPE_DIM
        acc = mx_projection_tile(
            payload, scales, weight, weight_scale, 0, 0, col, Q_LORA, 320, ROPE_DIM,
            banks=1, batched_nz=False, scale_slot=0,
        )
        if col % HEAD_DIM == HEAD_DIM - ROPE_DIM:
            pl.system.tpush_to_aiv(acc, split=0)
        else:
            query = pl.store(pl.set_validshape(acc, active, ROPE_DIM), [0, col], query)
    return query


@pl.jit.inline(auto_scope=False)
def _project_q_b_window_tiles(
    cosine: pl.Tensor, sine: pl.Tensor, kv: pl.Tensor, kv_norm_weight: pl.Tensor, slots: pl.Tensor,
    padded_query: pl.constexpr, active: pl.Scalar[pl.INDEX], cache: pl.InOut[pl.Tensor], query: pl.Out[pl.Tensor],
):
    worker = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    if pl.tile.get_subblock_idx() == 0:
        for strip in pl.range(worker, LOCAL_H * HEAD_DIM // ROPE_DIM, workers):
            col = strip * ROPE_DIM
            if col % HEAD_DIM == HEAD_DIM - ROPE_DIM:
                tail = pl.system.tpop_from_aic(shape=[T_PAD, ROPE_DIM], dtype=pl.FP32, split=0)
                cos_tile = pl.load(cosine, [0, 0], [T_PAD, ROPE_DIM // 2], valid_shape=[active, ROPE_DIM // 2])
                sin_tile = pl.load(sine, [0, 0], [T_PAD, ROPE_DIM // 2], valid_shape=[active, ROPE_DIM // 2])
                query = _store_q_b_rope_tail(tail, cos_tile, sin_tile, query, 0, col, active, T_PAD)
                pl.system.tfree_to_aic(tail)
    else:
        publish_workers = pl.min(workers, pl.max(1, pl.min(active, WINDOW_PUBLISH_WORKER_TILE)))
        if worker < publish_workers:
            lane = pl.cast(worker, pl.UINT64)
            lanes = pl.cast(publish_workers, pl.UINT64)
            cache = _publish_window_rows(kv, kv_norm_weight, cosine, sine, slots, cache, active, lane, lanes)
        elif padded_query:
            query_width = pl.tensor.dim(query, 1)
            for row in pl.range(worker - publish_workers, active, workers - publish_workers):
                zero = pl.tile.full([1, 8 * HEAD_DIM], dtype=pl.BF16, value=0.0)
                for col in pl.range(LOCAL_H * HEAD_DIM, query_width, 8 * HEAD_DIM):
                    pad_cols = pl.min(8 * HEAD_DIM, query_width - col)
                    query = pl.store(pl.set_validshape(zero, 1, pad_cols), [row, col], query)
    return cache, query


@pl.jit.incore(level=pl.Level.AIC)
def _project_q_b_cube(
    payload: pl.Tensor, scales: pl.Tensor, weight: pl.Tensor[None, pl.FP8E4M3FN, pl.NZ], weight_scale: pl.Tensor,
    active: pl.Scalar[pl.INDEX], query: pl.Out[pl.Tensor],
):
    pl.func_attr({"split_aiv": True})
    peer = pl.system.import_peer_buffer(name="q_rope", peer_func="_project_q_b_window_vector")
    pl.system.aic_initialize_pipe(peer, dir_mask=1, slot_size=Q_ROPE_SLOT_BYTES, slot_num=Q_ROPE_FIFO_SLOTS)
    return _project_q_b_tiles(payload, scales, weight, weight_scale, active, query)


@pl.jit.incore(level=pl.Level.AIV)
def _project_q_b_window_vector(
    cosine: pl.Tensor, sine: pl.Tensor, kv: pl.Tensor, kv_norm_weight: pl.Tensor, slots: pl.Tensor,
    active: pl.Scalar[pl.INDEX], cache: pl.InOut[pl.Tensor], query: pl.Out[pl.Tensor],
):
    pl.func_attr({"split_aiv": True, "dual_aiv_dispatch": True})
    fifo = pl.system.reserve_buffer(name="q_rope", size=Q_ROPE_FIFO_BYTES)
    pl.system.aiv_initialize_pipe(fifo, dir_mask=1, slot_size=Q_ROPE_SLOT_BYTES, slot_num=Q_ROPE_FIFO_SLOTS)
    return _project_q_b_window_tiles(cosine, sine, kv, kv_norm_weight, slots, False, active, cache, query)


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _project_q_b_publish(
    payload: pl.Tensor, scales: pl.Tensor, weight: pl.Tensor[None, pl.FP8E4M3FN, pl.NZ], weight_scale: pl.Tensor,
    cosine: pl.Tensor, sine: pl.Tensor, kv: pl.Tensor, kv_norm_weight: pl.Tensor, slots: pl.Tensor,
    active: pl.Scalar[pl.INDEX], cache: pl.InOut[pl.Tensor], query: pl.Out[pl.Tensor],
):
    query = _project_q_b_cube(payload, scales, weight, weight_scale, active, query)
    cache, query = _project_q_b_window_vector(cosine, sine, kv, kv_norm_weight, slots, active, cache, query)
    return cache, query


@pl.jit.incore(level=pl.Level.AIC)
def _project_q_b_padded_cube(
    payload: pl.Tensor, scales: pl.Tensor, weight: pl.Tensor[None, pl.FP8E4M3FN, pl.NZ], weight_scale: pl.Tensor,
    active: pl.Scalar[pl.INDEX], query: pl.Out[pl.Tensor],
):
    pl.func_attr({"split_aiv": True})
    peer = pl.system.import_peer_buffer(name="q_rope_padded", peer_func="_project_q_b_padded_window_vector")
    pl.system.aic_initialize_pipe(peer, dir_mask=1, slot_size=Q_ROPE_SLOT_BYTES, slot_num=Q_ROPE_FIFO_SLOTS)
    return _project_q_b_tiles(payload, scales, weight, weight_scale, active, query)


@pl.jit.incore(level=pl.Level.AIV)
def _project_q_b_padded_window_vector(
    cosine: pl.Tensor, sine: pl.Tensor, kv: pl.Tensor, kv_norm_weight: pl.Tensor, slots: pl.Tensor,
    active: pl.Scalar[pl.INDEX], cache: pl.InOut[pl.Tensor], query: pl.Out[pl.Tensor],
):
    pl.func_attr({"split_aiv": True, "dual_aiv_dispatch": True})
    fifo = pl.system.reserve_buffer(name="q_rope_padded", size=Q_ROPE_FIFO_BYTES)
    pl.system.aiv_initialize_pipe(fifo, dir_mask=1, slot_size=Q_ROPE_SLOT_BYTES, slot_num=Q_ROPE_FIFO_SLOTS)
    return _project_q_b_window_tiles(cosine, sine, kv, kv_norm_weight, slots, True, active, cache, query)


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _project_q_b_publish_padded(
    payload: pl.Tensor, scales: pl.Tensor, weight: pl.Tensor[None, pl.FP8E4M3FN, pl.NZ], weight_scale: pl.Tensor,
    cosine: pl.Tensor, sine: pl.Tensor, kv: pl.Tensor, kv_norm_weight: pl.Tensor, slots: pl.Tensor,
    active: pl.Scalar[pl.INDEX], cache: pl.InOut[pl.Tensor], query: pl.Out[pl.Tensor],
):
    query = _project_q_b_padded_cube(payload, scales, weight, weight_scale, active, query)
    cache, query = _project_q_b_padded_window_vector(cosine, sine, kv, kv_norm_weight, slots, active, cache, query)
    return cache, query


@pl.jit.inline(auto_scope=False)
def _project_kv_tile(
    payload: pl.Tensor, scales: pl.Tensor, weight: pl.Tensor[None, pl.FP8E4M3FN, pl.NZ], weight_scale: pl.Tensor,
    output: pl.Tensor, active: pl.Scalar[pl.INDEX], col: pl.Scalar[pl.INDEX], n_tile: pl.constexpr,
):
    acc = mx_projection_tile(
        payload, scales, weight, weight_scale, 0, 0, col, D, KV_PROJ_K_TILE, n_tile,
        banks=1, batched_nz=False, scale_slot=0,
    )
    rounded = pl.cast(acc, pl.BF16, mode="rint")
    return pl.store(pl.set_validshape(rounded, active, n_tile), [0, col], output)


@pl.jit.inline(auto_scope=False)
def kv_proj(payload: pl.Tensor, scales: pl.Tensor, weight: pl.Tensor, weight_scale: pl.Tensor,
            output: pl.Tensor, num_tokens: pl.Scalar[pl.INT32]):
    weight_nz: pl.Tensor[[D, HEAD_DIM], pl.FP8E4M3FN, pl.NZ] = weight[:, :]
    for block in pl.spmd(HEAD_DIM // KV_PROJ_N_TILE, name_hint="proj_kv", allow_early_resolve=True):
        col = block * KV_PROJ_N_TILE
        _project_kv_tile(payload, scales, weight_nz, weight_scale, output, pl.cast(num_tokens, pl.INDEX), col, KV_PROJ_N_TILE)
    return output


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


@pl.jit
def projection_window_test(
    hidden: pl.Tensor[[T_PAD, D], pl.BF16],
    wa: pl.Tensor[[D, Q_LORA], pl.FP8E4M3FN],
    sa: pl.Tensor[[D // 32, Q_LORA], pl.FP8E8M0],
    norm: pl.Tensor[[Q_LORA], pl.BF16],
    wb: pl.Tensor[[Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN],
    sb: pl.Tensor[[Q_LORA // 32, LOCAL_H * HEAD_DIM], pl.FP8E8M0],
    wkv: pl.Tensor[[D, HEAD_DIM], pl.FP8E4M3FN],
    skv: pl.Tensor[[D // 32, HEAD_DIM], pl.FP8E8M0],
    source: pl.Tensor[[T_PAD, HEAD_DIM], pl.BF16],
    gamma: pl.Tensor[[HEAD_DIM], pl.BF16],
    cos: pl.Tensor[[T_PAD, ROPE_DIM // 2], pl.FP32],
    sin: pl.Tensor[[T_PAD, ROPE_DIM // 2], pl.FP32],
    slots: pl.Tensor[[T_PAD], pl.INT64],
    cache: pl.InOut[pl.Tensor[[1, WINDOW_PAGE_SIZE, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    projected_cache: pl.InOut[pl.Tensor[[1, WINDOW_PAGE_SIZE, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    latent: pl.Out[pl.Tensor[[T_PAD, Q_LORA], pl.BF16]],
    packed_scales: pl.Out[pl.Tensor[[1, T_PAD * (Q_LORA // 32)], pl.FP8E8M0]],
    query: pl.Out[pl.Tensor[[T_PAD, LOCAL_H * HEAD_DIM], pl.BF16]],
    kv: pl.Out[pl.Tensor[[T_PAD, HEAD_DIM], pl.BF16]],
):
    payload, scales = qkv_quant(hidden, T_PAD)
    projected, squares = _project_q_a_kv(payload, scales, wa, sa, wkv, skv, kv, T_PAD)
    _qb_payload, codes, _q_b_ready = _normalize_project_q(
        projected, squares, norm, wb, sb, cos, sin, source, gamma, slots, cache, latent, query, T_PAD, False,
    )
    serving_latent = pl.create_tensor([T_PAD, Q_LORA], dtype=pl.BF16)
    serving_query = pl.create_tensor([T_PAD, LOCAL_H * HEAD_DIM], dtype=pl.BF16)
    qkv_proj_rope(
        payload, scales, wa, sa, norm, wb, sb, wkv, skv, gamma, cos, sin, slots,
        projected_cache, serving_latent, serving_query, T_PAD,
    )
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="inspect_query_scales"):
        packed_scales[:, :] = codes[:, :]
    return cache, projected_cache, latent, packed_scales, query, kv


def golden_window_publish(tensors):
    from .quant import _quantize_mxfp8_activation, unpack_quantized_cache
    from .rmsnorm import golden_rms_norm

    rows = golden_rms_norm(tensors["source"], tensors["gamma"])
    rows[:, -ROPE_DIM:] = golden_rope_interleave(rows[:, -ROPE_DIM:], tensors["cos"], tensors["sin"])
    quantized, scales = _quantize_mxfp8_activation(rows)
    values = quantized.flatten(-2)
    payload, factors = unpack_quantized_cache(tensors["cache"], False)
    for row, slot in enumerate(tensors["slots"].tolist()):
        if slot >= 0:
            payload[0, slot, 0] = values[row]
            factors[0, slot, 0] = scales[row]


def golden_projection_window(tensors):
    from .gemm import golden_mxfp8_linear_grouped_sum
    from .quant import golden_mx_a_codes, unpack_fp8_nz

    def project(x, name):
        weight = unpack_fp8_nz(tensors["w" + name])
        return golden_mxfp8_linear_grouped_sum(x, weight, tensors["s" + name], output_dtype=torch.bfloat16)

    projected = project(tensors["hidden"], "a")
    latent = torch.nn.functional.rms_norm(projected.float(), (Q_LORA,), tensors["norm"].float(), EPS).bfloat16()
    tensors["latent"][:] = latent
    tensors["packed_scales"].view(torch.uint8)[:] = golden_mx_a_codes(latent)
    query = project(latent, "b").unflatten(-1, (LOCAL_H, HEAD_DIM))
    query[..., -ROPE_DIM:] = golden_rope_interleave(query[..., -ROPE_DIM:], tensors["cos"], tensors["sin"])
    tensors["query"][:] = query.flatten(1)
    tensors["kv"][:] = project(tensors["hidden"], "kv")
    golden_window_publish(tensors)
    golden_window_publish({**tensors, "source": tensors["kv"], "cache": tensors["projected_cache"]})


def compare_projected_window_cache(actual, expected, *, actual_outputs, inputs, **kwargs):
    """Validate serving-path cache publication from projected KV with distinct-row checks."""
    from .quant import unpack_quantized_cache

    slots = inputs["slots"].tolist()
    written = [slot for slot in slots if slot >= 0]
    untouched = [idx for idx in range(actual.shape[1]) if idx not in written]
    if not (actual[0, untouched] == 165).all():
        return False, "untouched window cache slots were overwritten"
    # Verify projected rows are pairwise distinct and distinct from deterministic source rows.
    rows = actual[0, written, 0]
    for i in range(len(written)):
        for j in range(i + 1, len(written)):
            if torch.equal(rows[i], rows[j]):
                return False, f"projected cache slots {written[i]} and {written[j]} are identical"
    source_rows = actual_outputs["cache"][0, written, 0]
    if torch.equal(rows, source_rows):
        return False, "projected cache matches deterministic source instead of projected KV"
    # Verify agreement with publishing the device's projected KV rows (allowing rare 1-ULP rsqrt tie flips).
    from_actual_kv = torch.full_like(actual, 165)
    golden_window_publish({**inputs, "source": actual_outputs["kv"], "cache": from_actual_kv})
    written_actual = actual[0, written, 0]
    written_from_kv = from_actual_kv[0, written, 0]
    byte_mismatches = (written_actual != written_from_kv).sum().item()
    if byte_mismatches > written_actual.numel() // 100:
        return False, f"{byte_mismatches}/{written_actual.numel()} projected cache bytes differ from actual KV publication"
    # Verify dequantized rows match both the device KV publication and the golden projected KV cache.
    act_data, act_scale = unpack_quantized_cache(written_actual, False)
    kv_data, kv_scale = unpack_quantized_cache(written_from_kv, False)
    exp_data, exp_scale = unpack_quantized_cache(expected[0, written, 0], False)
    act_val = act_data.float() * act_scale.float().repeat_interleave(32, -1)
    kv_val = kv_data.float() * kv_scale.float().repeat_interleave(32, -1)
    exp_val = exp_data.float() * exp_scale.float().repeat_interleave(32, -1)
    if not torch.allclose(act_val, kv_val, rtol=0.015, atol=0.015):
        max_diff = (act_val - kv_val).abs().max().item()
        return False, f"dequantized projected cache differs from actual KV publication (max_diff={max_diff:.6f})"
    if not torch.allclose(act_val, exp_val, rtol=0.02, atol=0.02):
        max_diff = (act_val - exp_val).abs().max().item()
        return False, f"dequantized projected cache differs from golden (max_diff={max_diff:.6f})"
    return True, "ok"


if __name__ == "__main__":
    import argparse

    from golden import run

    from .validation import exact_fp8_bytes, operator_specs, small_fp8, small_scale

    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--platform", choices=("a5",), default="a5")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--runtime-dir", type=str, default=None)
    args = parser.parse_args()
    # Rotate the last 32 pairs by a quarter turn and publish across a worker boundary.
    slots = torch.full((T_PAD,), -1, dtype=torch.int64)
    slots[:3] = torch.tensor([15, 16, 17])
    source = torch.arange(T_PAD * HEAD_DIM).reshape(T_PAD, HEAD_DIM).remainder(7).sub(3)
    gamma = torch.arange(HEAD_DIM).div(32, rounding_mode="floor").remainder(4).exp2()
    torch.manual_seed(71)
    inputs = dict(source=source, gamma=gamma, cos=0, sin=1, slots=slots, cache=165, projected_cache=165,
                  hidden=torch.randn, norm=torch.linspace(0.5, 1.5, Q_LORA))
    for name, k, n in (("a", D, Q_LORA), ("b", Q_LORA, LOCAL_H * HEAD_DIM), ("kv", D, HEAD_DIM)):
        inputs["w" + name] = small_fp8((k, n))
        inputs["s" + name] = small_scale((k // 32, n))
    specs = operator_specs(projection_window_test, inputs)
    result = run(fn=projection_window_test, specs=specs, golden_fn=golden_projection_window, rtol=0.008, atol=0,
                 config=dict(backend_type="a5", execution_mode=False, device_id=args.device),
                 compile_only=args.compile_only, runtime_dir=args.runtime_dir,
                 a5_default_runtime="host_build_graph",
                 compare_fn={"cache": exact_fp8_bytes, "projected_cache": compare_projected_window_cache,
                             "packed_scales": exact_fp8_bytes})
    if not result.passed:
        raise SystemExit(result.error or 1)
