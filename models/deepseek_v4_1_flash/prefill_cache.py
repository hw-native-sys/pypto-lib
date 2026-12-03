# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Prepare the temporary BF16 KV table used by DeepInfer's V4.1 sparse prefill.

See DeepInfer v4_modules/attn.py at 700814822b63 (source/consumer ownership,
history-before-store ordering and workspace indexing). Persistent pages remain packed.
"""

import pypto.language as pl

from config import FLASH, WINDOW_CACHE_BYTES, COMPRESSED_CACHE_BYTES
from qkv_proj_rope import WINDOW_PUBLISH_WORKER_TILE, WINDOW_ROW_TILE, _window_transform, norm_rope_publish

HEAD_DIM = FLASH.head_dim


HIST_DYN = pl.dynamic("prefill_history_capacity")
MAIN_DYN = pl.dynamic("prefill_main_capacity")
MAP_DYN = pl.dynamic("prefill_physical_row_capacity")

MERGE_ROWS = 16
MERGE_MAP_ROWS = 32768


@pl.jit.inline(auto_scope=False)
def _materialize_row(cache: pl.Tensor, slot: pl.Scalar[pl.INDEX], kv: pl.Tensor,
                     dest: pl.Scalar[pl.INDEX], fp4: pl.constexpr):
    # Both formats fit one aligned UB row. Pad only the tile, never the GM record.
    if fp4:
        nbytes = COMPRESSED_CACHE_BYTES
    else:
        nbytes = WINDOW_CACHE_BYTES
    raw = pl.tile.create([1, 544], dtype=pl.UINT8, target_memory=pl.Mem.Vec)
    raw = pl.tile.gather_row(raw, cache, [0, 0], [slot, 0], [1, 544], valid_shape=[1, nbytes])
    flat = pl.tile.reshape(raw, [544])
    fp8 = pl.tile.reinterpret_view(pl.tile.reinterpret_view(flat, pl.INT8), pl.FP8E4M3FN)
    out = pl.tile.create([512], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    if fp4:
        packed = pl.tile.reinterpret_view(raw, pl.FP4E2M1X2)
    with pl.reg_scope():
        mask = pl.reg.full_mask(lanes=128)
        lanes = pl.reg.index_gen(0, lanes=128, dtype=pl.UINT16)
        if fp4:
            sf = pl.reg.load(fp8, 256, lanes=128)
            sf32 = pl.reg.convert(sf, dtype=pl.FP32)
            codes = pl.reg.interpret_cast(pl.reg.convert(sf32, dtype=pl.BF16, rounding="R", saturate=False), dtype=pl.UINT16)
            groups = pl.reg.shift_rights(lanes, 4, mask)
            for frag in pl.unroll(4):
                v = pl.reg.convert(pl.reg.load(packed, frag * 64, lanes=64), dtype=pl.BF16)
                g = pl.reg.adds(groups, pl.cast(frag * 8, pl.UINT16), mask)
                scales = pl.reg.interpret_cast(pl.reg.gather_lanes(codes, g), dtype=pl.BF16)
                _stored = pl.reg.store(out, frag * 128, pl.reg.mul(v, scales, mask), mask)
        else:
            raw_sf = pl.reg.load(flat, 416, lanes=128)
            codes = pl.reg.shift_lefts(pl.reg.convert(raw_sf, dtype=pl.UINT16), 7, mask)
            groups = pl.reg.shift_rights(lanes, 5, mask)
            for frag in pl.unroll(4):
                v32 = pl.reg.convert(pl.reg.load(fp8, frag * 128, lanes=128), dtype=pl.FP32)
                v = pl.reg.convert(v32, dtype=pl.BF16, rounding="R", saturate=False)
                g = pl.reg.adds(groups, pl.cast(96 + frag * 4, pl.UINT16), mask)
                scales = pl.reg.interpret_cast(pl.reg.gather_lanes(codes, g), dtype=pl.BF16)
                _stored = pl.reg.store(out, frag * 128, pl.reg.mul(v, scales, mask), mask)
    pl.store(pl.tile.reshape(out, [1, 512]), [dest, 0], kv)


@pl.jit.inline(auto_scope=False)
def load_prefill_pages(pool: pl.Tensor, slots: pl.Tensor, kv: pl.Tensor, offset: pl.Scalar[pl.INDEX],
                       count: pl.Scalar[pl.INDEX], fp4: pl.constexpr):
    """Slots are ordered physical source rows for this segment, not per-query top-k."""
    flat = pl.reshape(pool, [pl.tensor.dim(pool, 0) * pl.tensor.dim(pool, 1), pl.tensor.dim(pool, 3)])
    workers = pl.max(1, pl.min(count, 2 * pl.system.available_cluster_count()))
    with pl.spmd(workers, name_hint="prefill_load_pages") as loaded:
        lane = pl.tile.get_block_idx()
        for row in pl.range(lane, count, workers):
            slot = pl.read(slots, [row])
            if slot >= 0:
                _materialize_row(flat, pl.cast(slot, pl.INDEX), kv, offset + row, fp4)
            elif not fp4:
                # This SWA slice may still contain a previous layer's history.
                kv[offset + row:offset + row + 1, :] = pl.full([1, HEAD_DIM], dtype=pl.BF16, value=0.0)
    return loaded


@pl.jit.inline(auto_scope=False)
def stage_current_swa(projection: pl.Tensor, weight: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor,
                      kv: pl.Tensor, offset: pl.Scalar[pl.INDEX], count: pl.Scalar[pl.INDEX]):
    """Write transformed current SWA before lossy cache quantization, including non-retained rows."""
    tiles = (count + WINDOW_ROW_TILE - 1) // WINDOW_ROW_TILE
    workers = pl.max(1, pl.min(tiles, 2 * pl.system.available_cluster_count()))
    with pl.spmd(workers, name_hint="prefill_current_swa") as current_ready:
        worker = pl.tile.get_block_idx()
        gamma = pl.load(weight, [0], [HEAD_DIM], target_memory=pl.Mem.Vec)
        for block in pl.range(worker, tiles, workers):
            row = block * WINDOW_ROW_TILE
            n = pl.min(WINDOW_ROW_TILE, count - row)
            a = pl.load(projection, [row, 0], [WINDOW_ROW_TILE, HEAD_DIM], valid_shape=[n, HEAD_DIM], target_memory=pl.Mem.Vec)
            c = pl.load(cos, [row, 0], [WINDOW_ROW_TILE, 32], valid_shape=[n, 32], target_memory=pl.Mem.Vec)
            s = pl.load(sin, [row, 0], [WINDOW_ROW_TILE, 32], valid_shape=[n, 32], target_memory=pl.Mem.Vec)
            a = pl.set_validshape(a, WINDOW_ROW_TILE, HEAD_DIM)
            c = pl.set_validshape(c, WINDOW_ROW_TILE, 32)
            s = pl.set_validshape(s, WINDOW_ROW_TILE, 32)
            values = _window_transform(pl.tile.reshape(a, [WINDOW_ROW_TILE * HEAD_DIM]), gamma,
                                       pl.tile.reshape(c, [WINDOW_ROW_TILE * 32]),
                                       pl.tile.reshape(s, [WINDOW_ROW_TILE * 32]), n)
            valid = pl.set_validshape(pl.tile.reshape(values, [WINDOW_ROW_TILE, HEAD_DIM]), n, HEAD_DIM)
            pl.store(valid, [offset + row, 0], kv)
    return current_ready


@pl.jit.inline(auto_scope=False)
def prepare_prefill_swa(window: pl.Tensor, history_slots: pl.Tensor, history_count: pl.Scalar[pl.INDEX],
                        projection: pl.Tensor, weight: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor,
                        store_slots: pl.Tensor, current_count: pl.Scalar[pl.INDEX], kv: pl.Tensor):
    """Refresh SWA slices per layer; snapshot history before replacing overlapping ring slots."""
    history_loaded = load_prefill_pages(window, history_slots, kv, 0, history_count, False)
    current_ready = stage_current_swa(projection, weight, cos, sin, kv, history_count, current_count)
    flat = pl.reshape(window, [pl.tensor.dim(window, 0) * pl.tensor.dim(window, 1), WINDOW_CACHE_BYTES])
    workers = pl.max(1, pl.min(current_count, WINDOW_PUBLISH_WORKER_TILE))
    current = pl.slice(kv, [current_count, HEAD_DIM], [history_count, 0])
    with pl.spmd(workers, name_hint="prefill_publish_window", deps=[history_loaded, current_ready]):
        _norm_rope_publish = norm_rope_publish(current, weight, cos, sin, store_slots, flat, current_count, transformed=True)
    return kv


@pl.jit.inline(auto_scope=False)
def prepare_prefill_main(compressed: pl.Tensor, slots: pl.Tensor, count: pl.Scalar[pl.INDEX],
                         kv: pl.Tensor, main_offset: pl.Scalar[pl.INDEX]):
    """Called by a KV source after publication. Consumers keep this slice until the next source."""
    _load_prefill_pages = load_prefill_pages(compressed, slots, kv, main_offset, count, True)
    return kv


@pl.jit.inline(auto_scope=False)
def merge_prefill_indices(merged: pl.Tensor, window: pl.Tensor, selected: pl.Tensor, main_map: pl.Tensor,
                          main_offset: pl.Scalar[pl.INDEX], active: pl.Scalar[pl.INT32]):
    """Join workspace SWA indices with the dynamically selected physical compressed slots."""
    # DeepInfer's Ascend kv_index_cat uses separate strided window and main
    # stores. Our indexer returns physical slots, so remap before adding the offset.
    map_size = pl.tensor.dim(main_map, 0)
    blocks = (active + MERGE_ROWS - 1) // MERGE_ROWS
    workers = pl.max(1, pl.min(blocks, 2 * pl.system.available_cluster_count()))
    if map_size <= MERGE_MAP_ROWS:
        with pl.spmd(workers, name_hint="prefill_merge_indices"):
            worker = pl.tile.get_block_idx()
            mapping = pl.load(main_map, [0], [MERGE_MAP_ROWS], valid_shape=[map_size], target_memory=pl.Mem.Vec)
            limit = pl.cast(map_size, pl.UINT32)
            offset = pl.cast(main_offset, pl.INT32)
            for block in pl.range(worker, blocks, workers):
                row = block * MERGE_ROWS
                count = pl.min(MERGE_ROWS, active - row)
                swa = pl.load(window, [row, 0], [MERGE_ROWS, 128], valid_shape=[count, 128], target_memory=pl.Mem.Vec)
                pl.store(swa, [row, 0], merged)
                src = pl.load(selected, [row, 0], [MERGE_ROWS, 512], valid_shape=[count, 512], target_memory=pl.Mem.Vec)
                slots = pl.tile.reshape(pl.set_validshape(src, MERGE_ROWS, 512), [MERGE_ROWS * 512])
                out = pl.tile.create([MERGE_ROWS * 512], dtype=pl.INT32, target_memory=pl.Mem.Vec)
                with pl.reg_scope():
                    full = pl.reg.full_mask(lanes=64)
                    missing = pl.reg.broadcast(-1, lanes=64, dtype=pl.INT32)
                    for step in pl.hardware_loop(count * 8):
                        slot = pl.reg.load(slots, step * 64, lanes=64)
                        idx = pl.reg.interpret_cast(slot, dtype=pl.UINT32)
                        live = pl.reg.compares(idx, limit, full, predicate="lt")
                        relative = pl.reg.gather(mapping, idx, live)
                        mapped = pl.reg.compares(relative, 0, live, predicate="ge")
                        absolute = pl.reg.adds(relative, offset, full)
                        _write = pl.reg.store(out, step * 64, pl.reg.select(mapped, absolute, missing))
                panel = pl.set_validshape(pl.tile.reshape(out, [MERGE_ROWS, 512]), count, 512)
                pl.store(panel, [row, 128], merged)
    else:
        # A large physical pool need not fit in UB even for a short query chunk.
        lanes = pl.max(1, pl.min(active, 2 * pl.system.available_cluster_count()))
        with pl.spmd(lanes, name_hint="prefill_merge_large_map"):
            worker = pl.tile.get_block_idx()
            for row in pl.range(worker, active, lanes):
                merged[row:row + 1, 0:128] = window[row:row + 1, :]
                scalar_slots = pl.load(selected, [row, 0], [1, 512], target_memory=pl.Mem.Vec)
                for col in pl.range(512):
                    scalar_slot = pl.tile.read(scalar_slots, [0, col])
                    scalar_index = pl.cast(-1, pl.INT32)
                    if scalar_slot >= 0 and scalar_slot < pl.tensor.dim(main_map, 0):
                        scalar_relative = pl.read(main_map, [scalar_slot])
                        if scalar_relative >= 0:
                            scalar_index = scalar_relative + pl.cast(main_offset, pl.INT32)
                    scalar_write = pl.tile.write(scalar_slots, [0, col], scalar_index)
                pl.store(scalar_slots, [row, 128], merged)
    return merged


def golden_window_workspace(packed_history, history_slots, current):
    import torch
    from quant import dequantize_mxfp8_cache, unpack_quantized_cache

    packed = packed_history.reshape(-1, WINDOW_CACHE_BYTES)[history_slots.long().clamp_min(0)]
    payload, scale = unpack_quantized_cache(packed, False)
    history = dequantize_mxfp8_cache(payload, scale).bfloat16()
    history.masked_fill_(history_slots[:, None] < 0, 0)
    return torch.cat((history, current.reshape(-1, HEAD_DIM)))
