# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Build a compact directory from physical row IDs already selected by Prefill."""

import pypto.language as pl


PAGE_ROWS = 128
DIRECTORY_WIDTH = 2048
DIRECTORY_SHIFT = 11
MAP_WORKERS = 24
DIRECTORY_ALIGN = 16  # INT32 words in one scalar-write cache line on A3.
PLAN_WORDS = pl.dynamic("V41_PLAN_WORDS")


@pl.jit.inline(auto_scope=False)
def _mark_page_groups(ids: pl.Tensor, partial: pl.Tensor, active: pl.Scalar[pl.INT32],
                      banks: pl.Scalar[pl.INDEX], lanes: pl.Scalar[pl.INT32],
                      ready: pl.Scalar[pl.TASK_ID], columns: pl.constexpr,
                      group_banks: pl.constexpr, tile_rows: pl.constexpr):
    groups = (banks + group_banks - 1) // group_banks
    tiles = (active + tile_rows - 1) // tile_rows
    workers = pl.max(1, pl.min(groups * lanes, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="prefill_sparse_mark_pages", deps=[ready]) as marked:
        worker = pl.tile.get_block_idx()
        ones = pl.tile.full([1, tile_rows * columns], dtype=pl.INT32, value=1)
        for task in pl.range(worker, groups * lanes, workers):
            group = task // lanes
            lane = task % lanes
            initial = pl.tile.full([1, group_banks * DIRECTORY_WIDTH + 8], dtype=pl.INT32, value=0)
            # Invalid indices use a private guard that is never published.
            pl.tile.write(initial, [0, group_banks * DIRECTORY_WIDTH], pl.cast(1, pl.INT32))
            for tile, (flags,) in pl.range(lane, tiles, lanes, init_values=(initial,)):
                # The final tile may overlap its predecessor. OR-ing presence
                # flags is idempotent and this never reads past the active rows.
                row = pl.max(0, pl.min(tile * tile_rows, active - tile_rows))
                valid_rows = pl.min(active, tile_rows)
                batch = pl.tile.load(ids, [row, 0], [tile_rows, columns], valid_shape=[valid_rows, columns])
                batch = pl.set_validshape(pl.fillpad(batch, pad_value=pl.PadValue.min), tile_rows, columns)
                keys = pl.reshape(batch, [1, tile_rows * columns])
                relative = pl.sub(pl.shrs(keys, 7), pl.cast(group * (group_banks * DIRECTORY_WIDTH), pl.INT32))
                limit = pl.cast(group_banks * DIRECTORY_WIDTH, pl.INT32)
                negative_guard = pl.mul(pl.shrs(relative, 31), -limit)
                positions = pl.add(pl.maximum(pl.minimum(relative, limit), 0), negative_guard)
                if columns == PAGE_ROWS:
                    # Most windows touch only the pages containing their endpoints.
                    # The gather below still verifies *every* selected index.
                    first = pl.tile.read(positions, [0, 0])
                    last = pl.tile.read(positions, [0, tile_rows * columns - 1])
                    pl.tile.write(flags, [0, first], pl.cast(1, pl.INT32))
                    pl.tile.write(flags, [0, last], pl.cast(1, pl.INT32))
                scratch = pl.create_tile([1, tile_rows * columns], dtype=pl.INT32)
                seen = pl.tile.gather(flags, positions, scratch)
                samples = pl.reshape(pl.cast(seen, pl.FP32), [8, tile_rows * columns // 8])
                reduce_tmp = pl.create_tile([8, tile_rows * columns // 8], dtype=pl.FP32)
                minimum = pl.row_min(samples, tmp_tile=reduce_tmp)
                all_seen = pl.tile.read(minimum, [0, 0])
                for stripe in pl.unroll(1, 8):
                    all_seen = pl.min(all_seen, pl.tile.read(minimum, [stripe, 0]))
                updated = flags
                if all_seen < 1.0:
                    # A3 scatter walks keys on the scalar pipe. Only pay for a
                    # tile that actually adds at least one page to this lane.
                    present = pl.tile.full([1, group_banks * DIRECTORY_WIDTH + 8], dtype=pl.INT32, value=0)
                    present = pl.tile.scatter(present, ones, positions)
                    updated = pl.maximum(flags, present)
                accumulated = pl.yield_(updated)
            for sub in pl.unroll(group_banks):
                bank = group * group_banks + sub
                if bank < banks:
                    segment = pl.tile.slice(accumulated, [1, DIRECTORY_WIDTH], [0, sub * DIRECTORY_WIDTH])
                    pl.tile.store(segment, [bank * lanes + lane, 0], partial)
    return marked


@pl.jit.inline(auto_scope=False)
def _build_page_directory(
    ids: pl.Tensor, active: pl.Scalar[pl.INT32], physical_pages: pl.Scalar[pl.INDEX],
    forward: pl.Tensor, reverse: pl.Tensor, count: pl.Tensor, ready: pl.Scalar[pl.TASK_ID],
    columns: pl.constexpr,
):
    """Each worker first marks its own directory, so duplicate IDs need no atomics."""
    banks = (physical_pages + DIRECTORY_WIDTH - 1) // DIRECTORY_WIDTH
    lanes = pl.min(active, MAP_WORKERS)
    partial = pl.create_tensor([banks * lanes, DIRECTORY_WIDTH], dtype=pl.INT32)
    live = pl.create_tensor([banks, DIRECTORY_WIDTH], dtype=pl.INT32)
    marked = _mark_page_groups(ids, partial, active, banks, lanes, ready, columns, 8, 1024 // columns)
    workers_bank = pl.max(1, pl.min(banks, pl.system.available_aiv_count()))
    with pl.spmd(workers_bank, name_hint="prefill_sparse_merge_pages", deps=[marked]) as merged:
        worker = pl.tile.get_block_idx()
        for bank in pl.range(worker, banks, workers_bank):
            union = pl.tile.load(partial, [bank * lanes, 0], [1, DIRECTORY_WIDTH])
            for lane in pl.range(1, lanes):
                other = pl.tile.load(partial, [bank * lanes + lane, 0], [1, DIRECTORY_WIDTH])
                union = pl.maximum(union, other)
            pl.tile.store(union, [bank, 0], live)
    with pl.spmd(1, name_hint="prefill_sparse_number_pages", deps=[merged]) as planned:
        ordinal = pl.cast(0, pl.INT32)
        for bank in pl.range(pl.tile.get_block_idx(), banks):
            union = pl.tile.load(live, [bank, 0], [1, DIRECTORY_WIDTH])
            lookup = pl.tile.full([1, DIRECTORY_WIDTH], dtype=pl.INT32, value=0)
            limit = pl.min(DIRECTORY_WIDTH, physical_pages - bank * DIRECTORY_WIDTH)
            for slot in pl.range(limit):
                if pl.tile.read(union, [0, slot]) != 0:
                    physical = pl.cast(bank * DIRECTORY_WIDTH + slot, pl.INT32)
                    pl.write(forward, [0, ordinal], physical)
                    pl.tile.write(lookup, [0, slot], ordinal)
                    ordinal = pl.cast(ordinal + 1, pl.INT32)
            pl.tile.store(lookup, [bank, 0], reverse)
        # An empty selection still needs one addressable page for a tensor view.
        if ordinal == 0:
            pl.write(forward, [0, 0], pl.cast(0, pl.INT32))
        pl.write(count, [0], pl.cast(pl.max(ordinal, 1), pl.INT32))
    return planned


@pl.jit.inline(auto_scope=False)
def directory_words(pages: pl.Scalar[pl.INDEX]):
    banks = (pages + DIRECTORY_WIDTH - 1) // DIRECTORY_WIDTH
    # Window and compressed planners can publish in parallel. Keep counts and
    # both arrays on separate 64-byte lines, including across directories.
    aligned_pages = (pages + DIRECTORY_ALIGN - 1) // DIRECTORY_ALIGN * DIRECTORY_ALIGN
    return DIRECTORY_ALIGN + aligned_pages + banks * DIRECTORY_WIDTH


@pl.jit.inline(auto_scope=False)
def selected_page_directory(
    ids: pl.Tensor, active: pl.Scalar[pl.INT32], pages: pl.Scalar[pl.INDEX],
    ready: pl.Scalar[pl.TASK_ID], columns: pl.constexpr,
    storage: pl.Tensor, offset: pl.Scalar[pl.INDEX], rebuild: pl.Scalar[pl.INT32],
):
    """Return the published maps; ready orders readers of the preceding epoch before overwrite."""
    banks = (pages + DIRECTORY_WIDTH - 1) // DIRECTORY_WIDTH
    count: pl.Tensor[[1], pl.INT32] = pl.slice(storage, [1], [offset])
    fspan = pl.slice(storage, [pages], [offset + DIRECTORY_ALIGN])
    forward = pl.reshape(fspan, [1, pl.tensor.dim(fspan, 0)])
    start = offset + DIRECTORY_ALIGN + (pages + DIRECTORY_ALIGN - 1) // DIRECTORY_ALIGN * DIRECTORY_ALIGN
    rspan = pl.slice(storage, [banks * DIRECTORY_WIDTH], [start])
    reverse = pl.reshape(rspan, [pl.tensor.dim(rspan, 0) // DIRECTORY_WIDTH, DIRECTORY_WIDTH])
    planned = ready
    if rebuild != 0:
        planned = _build_page_directory(ids, active, pages, forward, reverse, count, ready, columns)
    return forward, reverse, count, planned


@pl.jit.inline(auto_scope=False)
def plan_selected_pages(
    ids: pl.Tensor, active: pl.Scalar[pl.INT32], physical_pages: pl.Scalar[pl.INDEX],
    ready: pl.Scalar[pl.TASK_ID], columns: pl.constexpr,
):
    words = directory_words(physical_pages)
    storage = pl.create_tensor([words], dtype=pl.INT32)
    forward, reverse, count, planned = selected_page_directory(ids, active, physical_pages, ready, columns, storage, 0, 1)
    return forward, reverse, count, planned


@pl.jit.inline(auto_scope=False)
def _rebase_large_directory(
    ids: pl.Tensor, reverse: pl.Tensor, result: pl.Tensor, active: pl.Scalar[pl.INT32],
    ready: pl.Scalar[pl.TASK_ID], columns: pl.constexpr,
):
    """Preserve lane order, duplicates and -1 while translating physical page IDs."""
    banks = pl.tensor.dim(reverse, 0)
    workers = pl.max(1, pl.min(active, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="prefill_sparse_rebase_pages", deps=[ready]) as remapped:
        worker = pl.tile.get_block_idx()
        for row in pl.range(worker, active, workers):
            source = pl.tile.load(ids, [row, 0], [1, columns])
            pages = pl.shrs(source, 7)
            bank_ids = pl.shrs(pages, DIRECTORY_SHIFT)
            offsets = pl.sub(source, pl.shls(pages, 7))
            slots = pl.sub(pages, pl.shls(bank_ids, DIRECTORY_SHIFT))
            output = pl.tile.full([1, columns], dtype=pl.INT32, value=-1)
            tmp = pl.create_tile([1, columns], dtype=pl.INT32)
            for bank in pl.range(banks):
                directory = pl.tile.load(reverse, [bank, 0], [1, DIRECTORY_WIDTH])
                local_pages = pl.tile.gather(directory, slots, tmp)
                local_rows = pl.add(pl.shls(local_pages, 7), offsets)
                belongs = pl.tile.cmps(bank_ids, pl.cast(bank, pl.INT32), cmp_type=0)
                output = pl.tile.select(belongs, local_rows, output)
            pl.tile.store(output, [row, 0], result)
    return remapped


@pl.jit.inline(auto_scope=False)
def _rebase_resident_directory(
    ids: pl.Tensor, reverse: pl.Tensor, result: pl.Tensor, active: pl.Scalar[pl.INT32],
    ready: pl.Scalar[pl.TASK_ID], columns: pl.constexpr, max_banks: pl.constexpr, tile_rows: pl.constexpr,
):
    banks = pl.tensor.dim(reverse, 0)
    extent = banks * DIRECTORY_WIDTH
    flat = pl.reshape(reverse, [1, extent])
    tiles = (active + tile_rows - 1) // tile_rows
    workers = pl.max(1, pl.min(tiles, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="prefill_sparse_rebase_resident", deps=[ready]) as remapped:
        worker = pl.tile.get_block_idx()
        # Load the active directory once per AIV, then translate whole query tiles.
        directory = pl.tile.load(flat, [0, 0], [1, max_banks * DIRECTORY_WIDTH], valid_shape=[1, extent])
        directory = pl.set_validshape(directory, 1, max_banks * DIRECTORY_WIDTH)
        scratch = pl.create_tile([1, tile_rows * columns], dtype=pl.INT32)
        for tile in pl.range(worker, tiles, workers):
            row = tile * tile_rows
            rows = pl.min(active - row, tile_rows)
            batch = pl.tile.load(ids, [row, 0], [tile_rows, columns], valid_shape=[rows, columns])
            source = pl.reshape(pl.set_validshape(batch, tile_rows, columns), [1, tile_rows * columns])
            pages = pl.shrs(source, 7)
            slots = pl.maximum(pl.minimum(pages, pl.cast(extent - 1, pl.INT32)), 0)
            ordinals = pl.tile.gather(directory, slots, scratch)
            offsets = pl.sub(source, pl.shls(pages, 7))
            mapped = pl.add(pl.shls(ordinals, 7), offsets)
            valid = pl.tile.cmp(pages, slots, cmp_type=0)
            missing = pl.tile.full([1, tile_rows * columns], dtype=pl.INT32, value=-1)
            output = pl.reshape(pl.tile.select(valid, mapped, missing), [tile_rows, columns])
            pl.tile.store(pl.set_validshape(output, rows, columns), [row, 0], result)
    return remapped


@pl.jit.inline(auto_scope=False)
def rebase_selected_pages(
    ids: pl.Tensor, reverse: pl.Tensor, result: pl.Tensor, active: pl.Scalar[pl.INT32],
    ready: pl.Scalar[pl.TASK_ID], columns: pl.constexpr,
):
    banks = pl.tensor.dim(reverse, 0)
    done = ready
    if banks == 1:
        done = _rebase_resident_directory(ids, reverse, result, active, ready, columns, 1, 1024 // columns)
    elif banks <= 8:
        done = _rebase_resident_directory(ids, reverse, result, active, ready, columns, 8, 1024 // columns)
    else:
        done = _rebase_large_directory(ids, reverse, result, active, ready, columns)
    return done


@pl.jit.inline(auto_scope=False)
def select_row_stripe(
    ids: pl.Tensor, output: pl.Tensor, rows: pl.Scalar[pl.INDEX], begin: pl.Scalar[pl.INDEX],
    extent: pl.Scalar[pl.INDEX], ready: pl.Scalar[pl.TASK_ID], columns: pl.constexpr,
):
    workers = pl.max(1, pl.min(rows, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="prefill_sparse_select_stripe", deps=[ready]) as selected:
        worker = pl.tile.get_block_idx()
        missing = pl.tile.full([1, columns], dtype=pl.INT32, value=-1)
        stop = pl.cast(pl.cast(extent, pl.INT32), pl.FP32)
        for row in pl.range(worker, rows, workers):
            physical = pl.tile.load(ids, [row, 0], [1, columns])
            relative = pl.sub(physical, pl.cast(begin, pl.INT32))
            inside_end = pl.tile.cmps(pl.cast(relative, pl.FP32), stop, cmp_type=2)
            # A negative original lane or a row preceding this stripe stays masked.
            selected_ids = pl.tile.select(inside_end, pl.maximum(relative, -1), missing)
            pl.tile.store(selected_ids, [row, 0], output)
    return selected
