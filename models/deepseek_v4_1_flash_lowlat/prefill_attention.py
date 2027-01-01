# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Tensor-parallel prefill projections, sparse attention and paged KV publication."""

from __future__ import annotations

import pypto.language as pl
import pypto.language.distributed as pld

from .compressor import (
    _c1a_publish_normalize,
    _c1a_publish_quantize,
    _c1a_publish_rotate,
    _pool_normalize,
    _rotate_quantize,
    c1a_compressor_project,
)
from .config import (
    BLOCK_SIZE,
    COMPRESSED_CACHE_BYTES,
    FLASH as M,
    LOCAL_O_WIDTH,
    STATE_CAPACITY,
    TP_SIZE,
    WINDOW_CACHE_BYTES,
)
from .prefill_cp_allgather import _gather_rows_after
from .prefill_indexer import (
    index_projection,
    projection_source,
    publish_index_rows,
)
from .prefill_utils import FLASH_KERNELS_DIR, INCLUDES, materialize_kernel_source
from .qkv_proj_rope import _window_postprocess
from .rmsnorm import rms_norm

# Dynamic shape variables.
HIST_DYN = pl.dynamic("prefill_history_capacity")
MAIN_DYN = pl.dynamic("prefill_main_capacity")

# Model config.
HEAD_DIM = M.head_dim
Q_LORA = M.q_lora_rank
WIDTH = M.num_attention_heads * HEAD_DIM
MX_GROUP = M.weight_block_size[0]

# Tiling.
MERGE_ROWS = 16
PREFILL_QKV_M_TILE = 256
QUANT_TILE = 256
COMPRESSED_RECORD_BYTES = 416  # 320 + 64 + 4 rounded to one more 32-byte DMA block.
PREFILL_SOURCE = materialize_kernel_source(
    '#define MLA_PREFILL\n#define LOWLAT_MLA_OCP\n#include "sparse_attention.cpp"\n',
    FLASH_KERNELS_DIR / "sparse_attention.cpp",
)
QA_SOURCE = materialize_kernel_source(
    '#include "prefill_qa_kv_proj.cpp"\n',
    FLASH_KERNELS_DIR / "prefill_qa_kv_proj.cpp",
    FLASH_KERNELS_DIR / "prefill_qb.hpp",
)


@pl.jit.extern(core_type="aic", source=QA_SOURCE, include_dirs=INCLUDES)
def _qa_kv_proj(
    payload: pl.Tensor,
    scales: pl.Tensor,
    qa: pl.Tensor,
    qa_scale: pl.Tensor,
    kv: pl.Tensor,
    kv_scale: pl.Tensor,
    projected: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INT32],
    scale_pitch: pl.Scalar[pl.INT32],
) -> None: ...


@pl.jit.inline(auto_scope=False)
def prefill_qa_kv_proj(
    payload: pl.Tensor,
    scales: pl.Tensor,
    qa: pl.Tensor,
    qa_scale: pl.Tensor,
    kv: pl.Tensor,
    kv_scale: pl.Tensor,
    projected: pl.Tensor,
    active: pl.Scalar[pl.INT32],
    worker_limit: pl.Scalar[pl.INDEX] = 32,
):
    """Project M256-padded MegaMHC rows into a shared BF16 Q-A and KV workspace."""
    workers = pl.min(worker_limit, pl.system.available_cluster_count())
    pitch = pl.cast(pl.tensor.dim(scales, 1), pl.INT32)
    with pl.spmd(workers, name_hint="qa_kv_proj"):
        _qa_kv_proj(payload, scales, qa, qa_scale, kv, kv_scale, projected, active, pitch)
    return projected


@pl.jit.inline(auto_scope=False)
def _quantize_latent(values: pl.Tensor, active: pl.Scalar[pl.INDEX], width: pl.constexpr):
    """Round a BF16 latent to OCP MXFP8 and write M16 scale boxes in MX_A_ZZ order."""
    rows = (pl.tensor.dim(values, 0) + 15) // 16 * 16
    payload = pl.create_tensor([rows, width], dtype=pl.FP8E4M3FN)
    scales = pl.create_tensor([1, rows * (width // MX_GROUP)], dtype=pl.FP8E8M0)
    tasks = rows // 16 * (width // QUANT_TILE)
    workers = pl.max(1, pl.min(tasks, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="prefill_quantize_latent"):
        for task in pl.range(pl.tile.get_block_idx(), tasks, workers):
            row = task // (width // QUANT_TILE) * 16
            col = task % (width // QUANT_TILE) * QUANT_TILE
            count = pl.max(0, pl.min(active - row, 16))
            tile = pl.load(values, [row, col], [16, QUANT_TILE], valid_shape=[count, QUANT_TILE])
            padded = pl.set_validshape(pl.fillpad(tile, pad_value=pl.PadValue.zero), 16, QUANT_TILE)
            data, codes = pl.quant_mx(padded, group_axis=1, quant_scale_alg="ocp")
            pl.store(data, [row, col], payload)
            pl.store(pl.reshape(codes, [1, QUANT_TILE // 2]), [0, task * (QUANT_TILE // 2)], scales)
    return payload, scales


@pl.jit.inline(auto_scope=False)
def prefill_q_norm(
    projected: pl.Tensor,
    weight: pl.Tensor,
    start: pl.Scalar[pl.INDEX],
    active: pl.Scalar[pl.INT32],
    write_latent: pl.constexpr,
):
    """Normalize Q-A and pad both MXFP8 planes to the dense indexer tile boundary."""
    rows = pl.cast(active, pl.INDEX)
    padded = pl.max(1, (rows + PREFILL_QKV_M_TILE - 1) // PREFILL_QKV_M_TILE) * PREFILL_QKV_M_TILE
    latent = pl.create_tensor([padded, Q_LORA], dtype=pl.BF16)
    rms_norm(projected[start : start + rows, :Q_LORA], weight, latent, active, Q_LORA, write_latent)
    payload, scales = _quantize_latent(latent, rows, Q_LORA)
    return latent, payload, scales


@pl.jit.extern(core_type="aic", source=projection_source("QB", TP_SIZE), include_dirs=INCLUDES)
def _tp_qb(
    x: pl.Tensor,
    scales: pl.Tensor,
    weight: pl.Tensor,
    weight_scale: pl.Tensor,
    out: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INT32],
) -> None: ...


@pl.jit.inline(auto_scope=False)
def prefill_tp_qb_proj(
    payload: pl.Tensor,
    scales: pl.Tensor,
    wq_b: pl.Tensor,
    wq_b_scale: pl.Tensor,
    output: pl.Tensor,
    active: pl.Scalar[pl.INT32],
):
    """Project rank-major MXFP8 rows to the local contiguous head shard."""
    with pl.spmd(pl.system.available_cluster_count(), name_hint="prefill_tp_qb"):
        _tp_qb(payload, scales, wq_b, wq_b_scale, output, active)
    return output


@pl.jit.extern(core_type="aic", source=projection_source("OA", TP_SIZE), include_dirs=INCLUDES)
def _tp_oa(
    payload: pl.Tensor,
    scales: pl.Tensor,
    weight: pl.Tensor,
    weight_scale: pl.Tensor,
    out: pl.Out[pl.Tensor],
    rows: pl.Scalar[pl.INDEX],
    pitch: pl.Scalar[pl.INDEX],
) -> None: ...


@pl.jit.extern(core_type="aic", source=projection_source("OB", TP_SIZE), include_dirs=INCLUDES)
def _tp_ob(
    payload: pl.Tensor,
    scales: pl.Tensor,
    weight: pl.Tensor,
    weight_scale: pl.Tensor,
    out: pl.Out[pl.Tensor],
    rows: pl.Scalar[pl.INDEX],
    pitch: pl.Scalar[pl.INDEX],
) -> None: ...


@pl.jit.inline(auto_scope=False)
def prefill_tp_o_proj(
    payload: pl.Tensor,
    scales: pl.Tensor,
    wo_a: pl.Tensor,
    wo_a_scale: pl.Tensor,
    wo_b: pl.Tensor,
    wo_b_scale: pl.Tensor,
    partial: pl.Tensor,
):
    """Project each 4096-column group, round and requantize, then produce one BF16 partial."""
    rows = pl.tensor.dim(payload, 0)
    pitch = pl.tensor.dim(scales, 1)
    latent = pl.create_tensor([rows, LOCAL_O_WIDTH], dtype=pl.BF16)
    with pl.spmd(pl.system.available_cluster_count(), name_hint="prefill_tp_oa"):
        _tp_oa(payload, scales, wo_a, wo_a_scale, latent, rows, pitch)
    quant, codes = _quantize_latent(latent, rows, LOCAL_O_WIDTH)
    with pl.spmd(pl.system.available_cluster_count(), name_hint="prefill_tp_ob"):
        _tp_ob(quant, codes, wo_b, wo_b_scale, partial, rows, rows)
    return partial


@pl.jit.extern(
    core_type="mixed",
    aic_source=PREFILL_SOURCE,
    aiv_source=PREFILL_SOURCE,
    include_dirs=INCLUDES,
    dual_aiv_dispatch=True,
)
def prefill_mla_kernel(
    q: pl.Tensor,
    sink: pl.Tensor,
    kv: pl.Tensor,
    indices: pl.Tensor,
    cos: pl.Tensor,
    sin: pl.Tensor,
    positions: pl.Tensor,
    payload: pl.Out[pl.Tensor],
    scales: pl.Out[pl.Tensor],
    scratch: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INT32],
) -> None: ...


@pl.jit.inline(auto_scope=False)
def prefill_mla(
    q: pl.Tensor,
    indices: pl.Tensor,
    kv: pl.Tensor,
    sink: pl.Tensor,
    cos: pl.Tensor,
    sin: pl.Tensor,
    positions: pl.Tensor,
    payload: pl.Tensor,
    scales: pl.Tensor,
    active: pl.Scalar[pl.INT32],
):
    """Read the resident RoPE tables using the absolute position of each query."""
    scratch = pl.create_tensor([pl.max(active, 1), WIDTH // MX_GROUP], dtype=pl.UINT8)
    with pl.spmd(pl.system.available_cluster_count(), sync_start=True, name_hint="flash_mla"):
        prefill_mla_kernel(q, sink, kv, indices, cos, sin, positions, payload, scales, scratch, active)
    return payload, scales


@pl.jit.inline(auto_scope=False)
def merge_prefill_indices(
    merged: pl.Tensor,
    window: pl.Tensor,
    selected: pl.Tensor,
    main_offset: pl.Scalar[pl.INDEX],
    active: pl.Scalar[pl.INT32],
):
    """Join workspace SWA indices with the selected gathered compressed positions.

    The native DeepInfer TopK already returns positions in the gathered compressed KV (``ks + idx``) with -1
    for missing entries, so the main part is ``selected + main_offset`` without any physical remap.
    """
    blocks = (active + MERGE_ROWS - 1) // MERGE_ROWS
    workers = pl.max(1, pl.min(blocks, 2 * pl.system.available_cluster_count()))
    with pl.spmd(workers, name_hint="prefill_merge_indices"):
        worker = pl.tile.get_block_idx()
        offset = pl.cast(main_offset, pl.INT32)
        for block in pl.range(worker, blocks, workers):
            row = block * MERGE_ROWS
            count = pl.min(MERGE_ROWS, active - row)
            swa = pl.load(
                window, [row, 0], [MERGE_ROWS, 128], valid_shape=[count, 128], target_memory=pl.Mem.Vec
            )
            pl.store(swa, [row, 0], merged)
            src = pl.load(
                selected, [row, 0], [MERGE_ROWS, 512], valid_shape=[count, 512], target_memory=pl.Mem.Vec
            )
            slots = pl.tile.reshape(pl.set_validshape(src, MERGE_ROWS, 512), [MERGE_ROWS * 512])
            out = pl.tile.create([MERGE_ROWS * 512], dtype=pl.INT32, target_memory=pl.Mem.Vec)
            with pl.reg_scope():
                full = pl.reg.full_mask(lanes=64)
                missing = pl.reg.broadcast(-1, lanes=64, dtype=pl.INT32)
                for step in pl.hardware_loop(count * 8):
                    slot = pl.reg.load(slots, step * 64, lanes=64)
                    live = pl.reg.compares(slot, 0, full, predicate="ge")
                    absolute = pl.reg.adds(slot, offset, full)
                    _write = pl.reg.store(out, step * 64, pl.reg.select(live, absolute, missing))
            panel = pl.set_validshape(pl.tile.reshape(out, [MERGE_ROWS, 512]), count, 512)
            pl.store(panel, [row, 128], merged)
    return merged


@pl.jit.inline(auto_scope=False)
def _unpack_row(
    packed: pl.Tensor,
    src: pl.Scalar[pl.INDEX],
    kv: pl.Tensor,
    dst: pl.Scalar[pl.INDEX],
    fp4: pl.constexpr,
):
    """Decode a 320-byte or 544-byte record with its inline BF16 multipliers."""
    if fp4:
        raw = pl.load(packed, [src, 0], [1, COMPRESSED_CACHE_BYTES], target_memory=pl.Mem.Vec)
        values = pl.reinterpret_view(raw, pl.FP4E2M1X2)
        words = pl.reinterpret_view(raw, pl.UINT16, shape=[COMPRESSED_CACHE_BYTES // 2])
    else:
        raw = pl.load(packed, [src, 0], [1, WINDOW_CACHE_BYTES], target_memory=pl.Mem.Vec)
        values = pl.reinterpret_view(pl.reinterpret_view(raw, pl.INT8), pl.FP8E4M3FN)
        words = pl.reinterpret_view(raw, pl.UINT16, shape=[WINDOW_CACHE_BYTES // 2])
    result = pl.tile.create([HEAD_DIM], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        mask = pl.reg.full_mask(lanes=128)
        lane = pl.reg.index_gen(0, lanes=128, dtype=pl.UINT16)
        if fp4:
            factors = pl.reg.load(words, COMPRESSED_CACHE_BYTES // 2 - 128, lanes=128)
            groups = pl.reg.shift_rights(lane, 4, mask)
        else:
            factors = pl.reg.load(words, WINDOW_CACHE_BYTES // 2 - 128, lanes=128)
            groups = pl.reg.shift_rights(lane, 5, mask)
        for frag in pl.unroll(4):
            if fp4:
                data = pl.reg.load(values, frag * 64, lanes=64)
                value = pl.reg.convert(data, dtype=pl.BF16)
                index = pl.reg.adds(groups, pl.cast(96 + frag * 8, pl.UINT16), mask)
            else:
                data = pl.reg.load(values, frag * 128, lanes=128)
                expanded = pl.reg.convert(data, dtype=pl.FP32)
                value = pl.reg.convert(expanded, dtype=pl.BF16, rounding="R", saturate=False)
                index = pl.reg.adds(groups, pl.cast(112 + frag * 4, pl.UINT16), mask)
            scale = pl.reg.interpret_cast(pl.reg.gather_lanes(factors, index), dtype=pl.BF16)
            _stored = pl.reg.store(result, frag * 128, pl.reg.mul(value, scale, mask), mask)
    pl.store(pl.reshape(result, [1, HEAD_DIM]), [dst, 0], kv)


@pl.jit.inline(auto_scope=False)
def _load_paged(
    cache: pl.Tensor,
    slots: pl.Tensor,
    count: pl.Scalar[pl.INDEX],
    kv: pl.Tensor,
    offset: pl.Scalar[pl.INDEX],
    fp4: pl.constexpr,
):
    rows = pl.tensor.dim(cache, 0) * pl.tensor.dim(cache, 1)
    packed = pl.reshape(cache, [rows, pl.tensor.dim(cache, 3)])
    workers = pl.max(1, pl.min(count, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="prefill_load_paged") as ready:
        for row in pl.range(pl.tile.get_block_idx(), count, workers):
            slot = pl.read(slots, [row])
            if slot >= 0:
                _unpack_row(packed, pl.cast(slot, pl.INDEX), kv, offset + row, fp4)
            else:
                kv[offset + row : offset + row + 1, :] = pl.full([1, HEAD_DIM], dtype=pl.BF16, value=0.0)
    return ready


@pl.jit.inline(auto_scope=False)
def prepare_prefill_main_lowlat(
    compressed: pl.Tensor,
    slots: pl.Tensor,
    count: pl.Scalar[pl.INDEX],
    kv: pl.Tensor,
    main_offset: pl.Scalar[pl.INDEX],
):
    """Stage gathered C1A or C2A keys after the sliding-window workspace."""
    return _load_paged(compressed, slots, count, kv, main_offset, True)


@pl.jit.inline(auto_scope=False)
def prefill_window_kv_lowlat(
    projected: pl.Tensor,
    active: pl.Scalar[pl.INT32],
    capacity: pl.Scalar[pl.INDEX],
    wkv_norm: pl.Tensor,
    local_rope_cos: pl.Tensor,
    local_rope_sin: pl.Tensor,
    kv_write_slots: pl.Tensor,
    kv_active: pl.Scalar[pl.INT32],
    history_slots: pl.Tensor,
    window_cache: pl.Tensor,
    kv_work: pl.Tensor,
    cp_window: pld.DistributedTensor,
    cp_arrived: pld.DistributedTensor,
    restore: pl.Tensor,
    group_base: pl.Scalar[pl.INT32],
    cp_rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    rope_positions: pl.Tensor,
    after: pl.Scalar[pl.TASK_ID],
):
    """Snapshot history, gather packed local rows and publish only final SWA writers."""
    history = pl.tensor.dim(history_slots, 0)
    snapshot = _load_paged(window_cache, history_slots, history, kv_work, 0, False)
    local = pl.create_tensor([capacity, WINDOW_CACHE_BYTES], dtype=pl.UINT8)
    workers = pl.max(1, pl.min((capacity + 7) // 8, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="prefill_pack_window"):
        weight = pl.load(wkv_norm, [0], [HEAD_DIM], target_memory=pl.Mem.Vec)
        for row in pl.range(pl.tile.get_block_idx() * 8, capacity, workers * 8):
            live = pl.max(0, pl.min(8, active - row))
            if live > 0:
                keys = pl.load(
                    projected,
                    [row, Q_LORA],
                    [8, HEAD_DIM],
                    valid_shape=[live, HEAD_DIM],
                    target_memory=pl.Mem.Vec,
                )
                raw = pl.reshape(pl.set_validshape(keys, 8, HEAD_DIM), [8 * HEAD_DIM])
                cos = pl.tile.create([8, 32], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                sin = pl.tile.create([8, 32], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                for i in pl.range(live):
                    pos = pl.read(rope_positions, [row + i])
                    cos = pl.tile.gather_row(cos, local_rope_cos, [i, 0], [pos, 0], [1, 32])
                    sin = pl.tile.gather_row(sin, local_rope_sin, [i, 0], [pos, 0], [1, 32])
                data, scales = _window_postprocess(
                    raw, weight, pl.reshape(cos, [256]), pl.reshape(sin, [256]), live
                )
                factors = pl.reinterpret_view(scales, pl.UINT8, shape=[8, 32])
                pl.store(pl.set_validshape(pl.reshape(data, [8, HEAD_DIM]), live, HEAD_DIM), [row, 0], local)
                pl.store(pl.set_validshape(factors, live, 32), [row, HEAD_DIM], local)
            if live < 8 and row + live < capacity:
                zero = pl.tile.full([8, WINDOW_CACHE_BYTES], dtype=pl.UINT8, value=0)
                padding = pl.min(8, capacity - row) - live
                pl.store(pl.set_validshape(zero, padding, WINDOW_CACHE_BYTES), [row + live, 0], local)
    total = capacity * TP_SIZE
    storage = pl.create_tensor([total, WINDOW_CACHE_BYTES], dtype=pl.UINT8)
    packed, gathered = _gather_rows_after(
        local,
        cp_window,
        cp_arrived,
        storage,
        group_base,
        cp_rank,
        total,
        epoch,
        TP_SIZE,
        WINDOW_CACHE_BYTES,
        after,
    )
    flat = pl.reshape(window_cache, [pl.tensor.dim(window_cache, 0) * BLOCK_SIZE, WINDOW_CACHE_BYTES])
    writers = pl.max(1, pl.min(kv_active, pl.system.available_aiv_count()))
    with pl.spmd(writers, name_hint="prefill_restore_window", deps=[snapshot, gathered]) as _restored:
        for row in pl.range(pl.tile.get_block_idx(), kv_active, writers):
            source = pl.cast(pl.read(restore, [row]), pl.INDEX)
            if source >= 0:
                _unpack_row(packed, source, kv_work, history + row, False)
                slot = pl.read(kv_write_slots, [row])
                if slot >= 0:
                    record = pl.load(packed, [source, 0], [1, WINDOW_CACHE_BYTES])
                    pl.store(record, [slot, 0], flat)
            else:
                kv_work[history + row : history + row + 1, :] = pl.full(
                    [1, HEAD_DIM], dtype=pl.BF16, value=0.0
                )
    return gathered


@pl.jit.inline(auto_scope=False)
def _gather_compressed(
    latent: pl.Tensor,
    packed: pl.Tensor,
    positions: pl.Tensor,
    wk: pl.Tensor,
    index_norm: pl.Tensor,
    cos: pl.Tensor,
    sin: pl.Tensor,
    slots: pl.Tensor,
    cache: pl.Tensor,
    index: pl.Tensor,
    scales: pl.Tensor,
    window: pld.DistributedTensor,
    arrived: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    count: pl.Scalar[pl.INT32],
    ratio: pl.constexpr,
):
    """Coalesce a compressed row, its index key and four UE8M0 codes into a single exchange."""
    rows = pl.tensor.dim(latent, 0)
    active = pl.cast(rows, pl.INT32)
    projection = pl.create_tensor([rows, 128], dtype=pl.BF16)
    local_latent = pl.reshape(latent, [rows, HEAD_DIM])
    index_projection(local_latent, wk, projection, active)
    identity = pl.create_tensor([1, rows], dtype=pl.INT32)
    workers = pl.max(1, pl.min((rows + 63) // 64, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="prefill_local_index_slots"):
        for start in pl.range(pl.tile.get_block_idx() * 64, rows, workers * 64):
            ids = pl.add(pl.arange(0, [1, 64], dtype=pl.INT32), pl.cast(start, pl.INT32))
            identity[0:1, start : start + 64] = pl.set_validshape(ids, 1, pl.min(64, rows - start))
    keys = pl.create_tensor([rows, 64], dtype=pl.UINT8)
    codes = pl.create_tensor([rows, 4], dtype=pl.UINT8)
    writers = pl.max(1, pl.min(rows, pl.system.available_aiv_count()))
    with pl.spmd(writers, name_hint="prefill_local_index_pack") as ready:
        publish_index_rows(projection, index_norm, cos, sin, identity, positions, codes, keys, active, 64, 0)
    records = pl.create_tensor([rows, COMPRESSED_RECORD_BYTES], dtype=pl.UINT8)
    with pl.spmd(writers, name_hint="prefill_coalesce_kv", deps=[ready]) as coalesced:
        for row in pl.range(pl.tile.get_block_idx() * 16, rows, writers * 16):
            live = pl.min(16, rows - row)
            data = pl.load(packed, [row, 0], [16, 320], valid_shape=[live, 320])
            key = pl.load(keys, [row, 0], [16, 64], valid_shape=[live, 64])
            sf = pl.load(codes, [row, 0], [16, 32], valid_shape=[live, 4])
            sf_pad = pl.fillpad(sf, pad_value=pl.PadValue.zero)
            pl.store(data, [row, 0], records)
            pl.store(key, [row, 320], records)
            pl.store(pl.set_validshape(sf_pad, live, 32), [row, 384], records)
    storage = pl.create_tensor([TP_SIZE * rows, COMPRESSED_RECORD_BYTES], dtype=pl.UINT8)
    gathered, complete = _gather_rows_after(
        records,
        window,
        arrived,
        storage,
        0,
        rank,
        rows * TP_SIZE,
        epoch,
        TP_SIZE,
        COMPRESSED_RECORD_BYTES,
        coalesced,
    )
    cache_rows = pl.tensor.dim(cache, 0) * pl.tensor.dim(cache, 1)
    flat = pl.reshape(cache, [cache_rows, COMPRESSED_CACHE_BYTES])
    index_rows = pl.tensor.dim(index, 0) * pl.tensor.dim(index, 1)
    key_pool = pl.reshape(index, [index_rows, 64])
    sf_pool = pl.reshape(scales, [index_rows, 4])
    width = (count + 2 * TP_SIZE - 1) // (2 * TP_SIZE)
    with pl.spmd(writers, name_hint="prefill_publish_compressed", deps=[complete]) as published:
        for token in pl.range(pl.tile.get_block_idx(), count, writers):
            slot = pl.read(slots, [token])
            if slot >= 0:
                segment = token // width
                owner = pl.min(segment, 2 * TP_SIZE - 1 - segment)
                source = owner * rows + token % width // ratio
                if segment >= TP_SIZE:
                    if ratio == 2:
                        source = source + rows // 2
                    else:
                        source = source + width
                value = pl.load(gathered, [source, 0], [1, COMPRESSED_CACHE_BYTES])
                key_row = pl.load(gathered, [source, 320], [1, 64])
                sf_row = pl.load(gathered, [source, 384], [1, 32])
                factor = pl.reinterpret_view(sf_row, pl.FP8E8M0)
                pl.store(value, [slot, 0], flat)
                pl.store(key_row, [slot, 0], key_pool)
                pl.store(pl.set_validshape(factor, 1, 4), [slot, 0], sf_pool)
    return published


@pl.jit.inline(auto_scope=False)
def prefill_c1a_compressor_lowlat(
    hidden: pl.Tensor,
    wkv: pl.Tensor,
    gamma: pl.Tensor,
    positions: pl.Tensor,
    cos: pl.Tensor,
    sin: pl.Tensor,
    wk: pl.Tensor,
    index_norm: pl.Tensor,
    slots: pl.Tensor,
    cache: pl.Tensor,
    index: pl.Tensor,
    scales: pl.Tensor,
    window: pld.DistributedTensor,
    arrived: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    local_count: pl.Scalar[pl.INT32],
    count: pl.Scalar[pl.INT32],
):
    """Project local C1A rows using local absolute positions and global final-writer slots."""
    rows = pl.tensor.dim(hidden, 0)
    projected = pl.create_tensor([rows, HEAD_DIM], dtype=pl.BF16)
    c1a_compressor_project(hidden, wkv, projected, local_count, 32, 64, pl.CachePolicy.DEFAULT)
    latent = pl.create_tensor([rows, HEAD_DIM], dtype=pl.BF16)
    packed = pl.create_tensor([rows, COMPRESSED_CACHE_BYTES], dtype=pl.UINT8)
    workers = pl.max(1, pl.min((rows + 7) // 8, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="prefill_c1a_pack"):
        gain = pl.load(gamma, [0], [HEAD_DIM], target_memory=pl.Mem.Vec)
        for start in pl.range(pl.tile.get_block_idx() * 8, rows, workers * 8):
            live = pl.max(0, pl.min(8, local_count - start))
            if live > 0:
                x = pl.load(
                    projected,
                    [start, 0],
                    [8, HEAD_DIM],
                    valid_shape=[live, HEAD_DIM],
                    target_memory=pl.Mem.Vec,
                )
                values = pl.reshape(pl.set_validshape(x, 8, HEAD_DIM), [4096])
                c = pl.tile.create([8, 64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                s = pl.tile.create([8, 64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                for i in pl.range(live):
                    pos = pl.read(positions, [start + i])
                    c = pl.tile.gather_row(c, cos, [i, 0], [pos, 0], [1, 32])
                    s = pl.tile.gather_row(s, sin, [i, 0], [pos, 0], [1, 32])
                # Keep automatic pipe synchronization across the in-place vector calls and stores.
                norm = _c1a_publish_normalize(values, gain, live)
                pl.store(
                    pl.set_validshape(pl.reshape(norm, [8, HEAD_DIM]), live, HEAD_DIM), [start, 0], latent
                )
                rotated = _c1a_publish_rotate(norm, pl.reshape(c, [512]), pl.reshape(s, [512]), live)
                data, factors = _c1a_publish_quantize(rotated, live)
                pl.store(pl.set_validshape(pl.reshape(data, [8, 512]), live, 256), [start, 0], packed)
                scale_bytes = pl.reinterpret_view(factors, pl.UINT8, shape=[8, 128])
                pl.store(pl.set_validshape(scale_bytes, live, 64), [start, 256], packed)
            if start + live < rows and live < 8:
                padding = pl.min(8, rows - start) - live
                zeros = pl.tile.full([8, HEAD_DIM], dtype=pl.BF16, value=0.0)
                empty = pl.tile.full([8, COMPRESSED_CACHE_BYTES], dtype=pl.UINT8, value=0)
                pl.store(pl.set_validshape(zeros, padding, HEAD_DIM), [start + live, 0], latent)
                pl.store(pl.set_validshape(empty, padding, COMPRESSED_CACHE_BYTES), [start + live, 0], packed)
    local_positions = pl.reshape(positions, [rows])
    return _gather_compressed(
        latent,
        packed,
        local_positions,
        wk,
        index_norm,
        cos,
        sin,
        slots,
        cache,
        index,
        scales,
        window,
        arrived,
        rank,
        epoch,
        count,
        1,
    )


@pl.jit.inline(auto_scope=False)
def _c2a_tail_row(row: pl.Scalar[pl.INDEX], width: pl.Scalar[pl.INDEX], count: pl.Scalar[pl.INDEX]):
    segment = row // width
    owner = pl.min(segment, 2 * TP_SIZE - 1 - segment)
    tail_side = segment // TP_SIZE
    end = pl.min(count, (segment + 1) * width)
    return (owner * 2 + tail_side + 1) * STATE_CAPACITY - (end - row)


@pl.jit.inline(auto_scope=False)
def prefill_c2a_compressor_lowlat(
    hidden: pl.Tensor,
    wkv: pl.Tensor,
    wgate: pl.Tensor,
    gamma: pl.Tensor,
    positions: pl.Tensor,
    state_table: pl.Tensor,
    state: pl.Tensor,
    cos: pl.Tensor,
    sin: pl.Tensor,
    wk: pl.Tensor,
    index_norm: pl.Tensor,
    slots: pl.Tensor,
    cache: pl.Tensor,
    index: pl.Tensor,
    scales: pl.Tensor,
    tail_window: pld.DistributedTensor,
    tail_arrived: pld.DistributedTensor,
    window: pld.DistributedTensor,
    arrived: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    local_count: pl.Scalar[pl.INT32],
    count: pl.Scalar[pl.INT32],
):
    """Pool on the odd token owner using global absolute positions and the replicated eight-row ring."""
    local_rows = pl.tensor.dim(hidden, 0)
    width = pl.cast((count + 2 * TP_SIZE - 1) // (2 * TP_SIZE), pl.INDEX)
    half = (local_rows + 3) // 4
    head = pl.max(0, pl.min(width, count - rank * width))
    tail_count = local_count - head
    values = pl.create_tensor([local_rows, HEAD_DIM], dtype=pl.FP32)
    scores = pl.create_tensor([local_rows, HEAD_DIM], dtype=pl.FP32)
    c1a_compressor_project(hidden, wkv, values, local_count, 32, 64, pl.CachePolicy.DEFAULT)
    c1a_compressor_project(hidden, wgate, scores, local_count, 32, 64, pl.CachePolicy.DEFAULT)
    local_tails = pl.create_tensor([2 * STATE_CAPACITY, 4 * HEAD_DIM], dtype=pl.BF16)
    with pl.spmd(
        pl.min(2 * STATE_CAPACITY, pl.system.available_aiv_count()), name_hint="c2a_pack_cp_tails"
    ) as tails_packed:
        worker = pl.tile.get_block_idx()
        for slot in pl.range(worker, 2 * STATE_CAPACITY, pl.tile.get_block_num()):
            row = head - STATE_CAPACITY + slot
            valid = row >= 0
            if slot >= STATE_CAPACITY:
                row = head + tail_count - 2 * STATE_CAPACITY + slot
                valid = row >= head
            if valid:
                v = pl.load(values, [row, 0], [1, HEAD_DIM])
                s = pl.load(scores, [row, 0], [1, HEAD_DIM])
                pl.store(pl.reinterpret_view(v, pl.BF16), [slot, 0], local_tails)
                pl.store(pl.reinterpret_view(s, pl.BF16), [slot, 2 * HEAD_DIM], local_tails)
            else:
                local_tails[slot : slot + 1, :] = pl.full([1, 4 * HEAD_DIM], dtype=pl.BF16, value=0.0)
    tail_storage = pl.create_tensor([TP_SIZE * 2 * STATE_CAPACITY, 4 * HEAD_DIM], dtype=pl.BF16)
    tails, tails_ready = _gather_rows_after(
        local_tails,
        tail_window,
        tail_arrived,
        tail_storage,
        0,
        rank,
        TP_SIZE * 2 * STATE_CAPACITY,
        epoch,
        TP_SIZE,
        4 * HEAD_DIM,
        tails_packed,
    )
    local = pl.create_tensor([2 * half, HEAD_DIM], dtype=pl.BF16)
    packed = pl.create_tensor([2 * half, COMPRESSED_CACHE_BYTES], dtype=pl.UINT8)
    pair_positions = pl.create_tensor([2 * half], dtype=pl.INT32)
    position_view = pl.reshape(pair_positions, [1, 2 * half])
    sr = pl.reshape(state, [pl.tensor.dim(state, 0) * STATE_CAPACITY, 2 * HEAD_DIM])
    workers = pl.max(1, pl.min(2 * half, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="c2a_cp_local_pool", deps=[tails_ready]) as pooled:
        block = pl.read(state_table, [0, 0])
        worker = pl.tile.get_block_idx()
        weight = pl.reshape(pl.load(gamma, [0], [HEAD_DIM], target_memory=pl.Mem.Vec), [HEAD_DIM])
        for pair in pl.range(worker, 2 * half, workers):
            segment = pl.cast(rank, pl.INDEX)
            local_start = pl.cast(0, pl.INDEX)
            length = head
            if pair >= half:
                segment = 2 * TP_SIZE - 1 - rank
                local_start = head
                length = tail_count
            within = (pair % half) * 2
            local_row = local_start + within
            row = segment * width + within
            rope_row = pl.cast(0, pl.INT32)
            result = pl.tile.full([HEAD_DIM], dtype=pl.BF16, value=0.0)
            if within < length and block >= 0 and block < pl.tensor.dim(state, 0):
                position = pl.cast(pl.read(positions, [row]), pl.INDEX)
                if position % 2 == 0:
                    within = within + 1
                    row = row + 1
                    local_row = local_row + 1
                    position = position + 1
                if within < length and position >= 0:
                    ck = pl.reshape(
                        pl.load(values, [local_row, 0], [1, HEAD_DIM], target_memory=pl.Mem.Vec), [HEAD_DIM]
                    )
                    cs = pl.reshape(
                        pl.load(scores, [local_row, 0], [1, HEAD_DIM], target_memory=pl.Mem.Vec), [HEAD_DIM]
                    )
                    pk = pl.create_tile([1, HEAD_DIM], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                    ps = pl.create_tile([1, HEAD_DIM], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                    if within > 0:
                        pk = pl.load(values, [local_row - 1, 0], [1, HEAD_DIM], target_memory=pl.Mem.Vec)
                        ps = pl.load(scores, [local_row - 1, 0], [1, HEAD_DIM], target_memory=pl.Mem.Vec)
                    elif row > 0:
                        source = _c2a_tail_row(row - 1, width, count)
                        pkw = pl.load(tails, [source, 0], [1, 2 * HEAD_DIM], target_memory=pl.Mem.Vec)
                        psw = pl.load(
                            tails, [source, 2 * HEAD_DIM], [1, 2 * HEAD_DIM], target_memory=pl.Mem.Vec
                        )
                        pk = pl.reinterpret_view(pkw, pl.FP32)
                        ps = pl.reinterpret_view(psw, pl.FP32)
                    else:
                        source = block * STATE_CAPACITY + (position - 1) % STATE_CAPACITY
                        pk = pl.load(sr, [source, 0], [1, HEAD_DIM], target_memory=pl.Mem.Vec)
                        ps = pl.load(sr, [source, HEAD_DIM], [1, HEAD_DIM], target_memory=pl.Mem.Vec)
                    result, rotated = _pool_normalize(
                        ck, cs, pl.reshape(pk, [HEAD_DIM]), pl.reshape(ps, [HEAD_DIM]), weight
                    )
                    rope_row = pl.cast(position - 1, pl.INT32)
                    cosine_tile = pl.load(cos, [rope_row, 0], [1, 32], target_memory=pl.Mem.Vec)
                    sine_tile = pl.load(sin, [rope_row, 0], [1, 32], target_memory=pl.Mem.Vec)
                    data, factors = _rotate_quantize(
                        rotated, pl.reshape(cosine_tile, [32]), pl.reshape(sine_tile, [32])
                    )
                    pl.store(pl.reshape(data, [1, 256]), [pair, 0], packed)
                    scale_bytes = pl.reinterpret_view(factors, pl.UINT8, shape=[1, 128])
                    pl.store(pl.set_validshape(scale_bytes, 1, 64), [pair, 256], packed)
                else:
                    packed[pair : pair + 1, :] = pl.full([1, COMPRESSED_CACHE_BYTES], dtype=pl.UINT8, value=0)
            else:
                packed[pair : pair + 1, :] = pl.full([1, COMPRESSED_CACHE_BYTES], dtype=pl.UINT8, value=0)
            pl.store(pl.reshape(result, [1, HEAD_DIM]), [pair, 0], local)
            pos_tile = pl.tile.create([8], dtype=pl.INT32, target_memory=pl.Mem.Vec)
            pl.tile.write(pos_tile, [0], rope_row)
            pl.store(pl.set_validshape(pl.reshape(pos_tile, [1, 8]), 1, 1), [0, pair], position_view)
    published = _gather_compressed(
        local,
        packed,
        pair_positions,
        wk,
        index_norm,
        cos,
        sin,
        slots,
        cache,
        index,
        scales,
        window,
        arrived,
        rank,
        epoch,
        count,
        2,
    )
    tail_rows = pl.min(count, STATE_CAPACITY)
    tail_workers = pl.max(1, pl.min(tail_rows, pl.system.available_aiv_count()))
    with pl.spmd(tail_workers, name_hint="c2a_cp_commit_tail", deps=[pooled, published]) as committed:
        block = pl.read(state_table, [0, 0])
        worker = pl.tile.get_block_idx()
        for offset in pl.range(worker, tail_rows, pl.tile.get_block_num()):
            row = count - 1 - offset
            position = pl.cast(pl.read(positions, [row]), pl.INDEX)
            if position >= 0 and block >= 0 and block < pl.tensor.dim(state, 0):
                source = _c2a_tail_row(row, width, count)
                words = pl.load(tails, [source, 0], [1, 4 * HEAD_DIM])
                pl.store(
                    pl.reinterpret_view(words, pl.FP32),
                    [block * STATE_CAPACITY + position % STATE_CAPACITY, 0],
                    sr,
                )
    complete = pl.system.task_dummy(deps=[committed, published])
    return complete
