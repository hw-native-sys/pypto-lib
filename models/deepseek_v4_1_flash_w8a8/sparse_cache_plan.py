"""Build a compact directory from physical row IDs already selected by Prefill."""

import pypto.language as pl


PAGE_ROWS = 128


DIRECTORY_WIDTH = 2048


DIRECTORY_SHIFT = 11


MAP_WORKERS = 24


@pl.jit.inline(auto_scope=False)
def plan_selected_pages(
    ids: pl.Tensor, active: pl.Scalar[pl.INT32], physical_pages: pl.Scalar[pl.INDEX],
    ready: pl.Scalar[pl.TASK_ID], columns: pl.constexpr,
):
    """Each worker first marks its own directory, so duplicate IDs need no atomics."""
    banks = (physical_pages + DIRECTORY_WIDTH - 1) // DIRECTORY_WIDTH
    lanes = pl.min(active, MAP_WORKERS)
    partial = pl.create_tensor([banks * lanes, DIRECTORY_WIDTH], dtype=pl.INT32)
    live = pl.create_tensor([banks, DIRECTORY_WIDTH], dtype=pl.INT32)
    forward = pl.create_tensor([1, physical_pages], dtype=pl.INT32)
    reverse = pl.create_tensor([banks, DIRECTORY_WIDTH], dtype=pl.INT32)
    count = pl.create_tensor([1], dtype=pl.INT32)
    workers = pl.max(1, pl.min(banks * lanes, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="prefill_sparse_mark_pages", deps=[ready]) as marked:
        worker = pl.tile.get_block_idx()
        ones = pl.tile.full([1, columns], dtype=pl.INT32, value=1)
        guard = pl.tile.full([1, columns], dtype=pl.INT32, value=DIRECTORY_WIDTH)
        for task in pl.range(worker, banks * lanes, workers):
            bank = task // lanes
            lane = task % lanes
            initial = pl.tile.full([1, DIRECTORY_WIDTH + 8], dtype=pl.INT32, value=0)
            for row, (flags,) in pl.range(lane, active, lanes, init_values=(initial,)):
                keys = pl.tile.load(ids, [row, 0], [1, columns])
                rel = pl.sub(pl.shrs(keys, 7), pl.cast(bank * DIRECTORY_WIDTH, pl.INT32))
                # All invalid / other-bank lanes target a guard outside the saved directory.
                before = pl.tile.cmps(pl.cast(rel, pl.FP32), 0.0, cmp_type=2)
                positions = pl.tile.select(before, guard, pl.minimum(rel, DIRECTORY_WIDTH))
                row_flags = pl.tile.full([1, DIRECTORY_WIDTH + 8], dtype=pl.INT32, value=0)
                row_flags = pl.tile.scatter(row_flags, ones, positions)
                merged_flags = pl.maximum(flags, row_flags)
                accumulated = pl.yield_(merged_flags)
            pl.tile.store(pl.tile.slice(accumulated, [1, DIRECTORY_WIDTH], [0, 0]), [task, 0], partial)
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
    return forward, reverse, count, planned


@pl.jit.inline(auto_scope=False)
def rebase_selected_pages(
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














