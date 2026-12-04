# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# ci: no-sim
"""Block-aligned FP4 scoring and independent attention and Reindex selection."""

import pypto.language as pl
import pypto.language.distributed as pld
import torch
from golden import ScalarSpec, TensorSpec
from pypto.runtime import pto_isa_include_dir

from models.deepseek_v4_1_flash_lowlat.collectives import (
    LANES, AUX_MESH_POLL, allgather_publish, release_lane, wait_peers_after, wait_reuse_after,
)
from models.deepseek_v4_1_flash_lowlat.compressor import FIXTURE_HISTORY, bf16_projection
from models.deepseek_v4_1_flash_lowlat.config import (
    C1A_STORAGE_ROWS, C2A_STORAGE_ROWS, CANDIDATE_BLOCK_SIZE, CANDIDATE_TOPK_BLOCKS,
    D, INDEX_HEAD_DIM, INDEX_HEADS, INDEX_ROW_BYTES, INDEX_TOPK, Q_LORA,
)
from models.deepseek_v4_1_flash_lowlat.decode_shapes import M_TILE, SIGNAL_WORDS
from models.deepseek_v4_1_flash_lowlat.projection import KERNELS, project_band, quantize
from models.deepseek_v4_1_flash_lowlat.utils import FP8
from models.deepseek_v4_1_flash_lowlat.validation import validate

POOL = CANDIDATE_TOPK_BLOCKS
TOP = INDEX_TOPK
WIDTH = INDEX_HEADS * INDEX_HEAD_DIM
INDEXER_MODES = ("local", "query_owner", "seq_shard")
INDEX_KINDS = ("c2a_full", "c1a_full", "c1a_reindex")
LOCAL, QUERY_OWNER, SEQ_SHARD = INDEXER_MODES
STAGE_WIDTH = 2 * 16 * INDEX_ROW_BYTES
WIRE_TILE = 128


@pl.jit.extern(core_type="aiv", source=KERNELS / "index_query.cpp", include_dirs=(pto_isa_include_dir(),))
def _query_pack(query: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor,
                data: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor],
                rows: pl.Scalar[pl.INDEX]) -> tuple[pl.Tensor, pl.Tensor]:
    return data, scales


@pl.jit.extern(core_type="mixed", aic_source=KERNELS / "index_scan.cpp", aiv_source=KERNELS / "index_scan.cpp",
               include_dirs=(pto_isa_include_dir(),))
def _scan(
    query: pl.Tensor, scales: pl.Tensor, weights: pl.Tensor, keys: pl.Tensor, pages: pl.Tensor,
    request: pl.Tensor, plan: pl.Tensor, scratch: pl.Out[pl.Tensor],
    local_top: pl.Out[pl.Tensor], local_pool: pl.Out[pl.Tensor],
    rank: pl.Scalar[pl.INDEX], page_rows: pl.Scalar[pl.INDEX], page_count: pl.Scalar[pl.INDEX],
    history: pl.Scalar[pl.INDEX], ratio: pl.Scalar[pl.INDEX], mode: pl.Scalar[pl.INDEX],
    reindex: pl.Scalar[pl.INDEX], coarse: pl.Scalar[pl.INDEX], rows: pl.Scalar[pl.INDEX], tp: pl.Scalar[pl.INDEX],
) -> tuple[pl.Tensor, pl.Tensor, pl.Tensor]:
    return scratch, local_top, local_pool


@pl.jit.extern(core_type="aiv", source=KERNELS / "index_plan.cpp", include_dirs=(pto_isa_include_dir(),))
def _plan(
    pool: pl.Tensor, request: pl.Tensor, pages: pl.Tensor, plan: pl.Out[pl.Tensor],
    page_rows: pl.Scalar[pl.INDEX], page_count: pl.Scalar[pl.INDEX], history: pl.Scalar[pl.INDEX],
) -> pl.Tensor:
    return plan


@pl.jit.extern(core_type="aiv", source=KERNELS / "index_merge.cpp", include_dirs=(pto_isa_include_dir(),))
def _merge(
    candidates: pl.Tensor, request: pl.Tensor, pages: pl.Tensor, ids: pl.Out[pl.Tensor],
    rows: pl.Scalar[pl.INDEX], keep: pl.Scalar[pl.INDEX], sources: pl.Scalar[pl.INDEX],
    page_rows: pl.Scalar[pl.INDEX], page_count: pl.Scalar[pl.INDEX], history: pl.Scalar[pl.INDEX],
    ratio: pl.Scalar[pl.INDEX], physical: pl.Scalar[pl.INDEX],
) -> pl.Tensor:
    return ids


@pl.jit.extern(core_type="aiv", source=KERNELS / "index_shard_merge.cpp", include_dirs=(pto_isa_include_dir(),))
def _shard_merge(
    local: pl.Tensor, request: pl.Tensor, pages: pl.Tensor, ids: pl.Out[pl.Tensor],
    window: pld.DistributedTensor, state: pl.Tensor,
    rows: pl.Scalar[pl.INDEX], keep: pl.Scalar[pl.INDEX], sources: pl.Scalar[pl.INDEX],
    page_rows: pl.Scalar[pl.INDEX], page_count: pl.Scalar[pl.INDEX], history: pl.Scalar[pl.INDEX],
    ratio: pl.Scalar[pl.INDEX], physical: pl.Scalar[pl.INDEX], rank: pl.Scalar[pl.INT32],
    offset: pl.Scalar[pl.INDEX], lanes: pl.Scalar[pl.INDEX],
) -> pl.Tensor:
    return ids


@pl.jit.extern(core_type="aiv", source=KERNELS / "index_shard_mesh_merge.cpp", include_dirs=(pto_isa_include_dir(),))
def _shard_mesh_merge(
    local: pl.Tensor, request: pl.Tensor, pages: pl.Tensor, ids: pl.Out[pl.Tensor],
    window: pld.DistributedTensor, state: pl.Tensor, signal: pld.DistributedTensor,
    rows: pl.Scalar[pl.INDEX], keep: pl.Scalar[pl.INDEX], sources: pl.Scalar[pl.INDEX],
    page_rows: pl.Scalar[pl.INDEX], page_count: pl.Scalar[pl.INDEX], history: pl.Scalar[pl.INDEX],
    ratio: pl.Scalar[pl.INDEX], physical: pl.Scalar[pl.INDEX], rank: pl.Scalar[pl.INT32],
    offset: pl.Scalar[pl.INDEX], lanes: pl.Scalar[pl.INDEX],
    section: pl.Scalar[pl.INDEX], poll: pl.Scalar[pl.INDEX],
) -> pl.Tensor:
    return ids


@pl.jit.extern(core_type="aiv", source=KERNELS / "index_remap.cpp", include_dirs=(pto_isa_include_dir(),))
def _remap(
    ids: pl.Tensor, request: pl.Tensor, pages: pl.Tensor, out: pl.Out[pl.Tensor],
    page_rows: pl.Scalar[pl.INDEX], page_count: pl.Scalar[pl.INDEX], history: pl.Scalar[pl.INDEX],
    ratio: pl.Scalar[pl.INDEX], rows: pl.Scalar[pl.INDEX],
) -> pl.Tensor:
    return out


@pl.jit.inline(auto_scope=False)
def project_index_query(
    x: pl.Tensor, latent: pl.Tensor, wq: pl.Tensor, wq_scale: pl.Tensor, ww: pl.Tensor, cos: pl.Tensor,
    sin: pl.Tensor, ones: pl.Tensor, counts: pl.Tensor, rows: pl.constexpr,
    x_ready: pl.Scalar[pl.TASK_ID], latent_ready: pl.Scalar[pl.TASK_ID],
):
    payload, scales, quantized = quantize(latent, ones, counts, Q_LORA, latent_ready)
    return project_packed_index_query(x, payload, scales, wq, wq_scale, ww, cos, sin, rows, x_ready, quantized)


@pl.jit.inline(auto_scope=False)
def project_packed_index_query(
    x: pl.Tensor, payload: pl.Tensor, codes: pl.Tensor, wq: pl.Tensor, wq_scale: pl.Tensor, ww: pl.Tensor,
    cos: pl.Tensor, sin: pl.Tensor, rows: pl.constexpr,
    x_ready: pl.Scalar[pl.TASK_ID], quantized: pl.Scalar[pl.TASK_ID],
):
    """Project directly from the normalized query's MXFP8 payload."""
    raw = pl.create_tensor([M_TILE, WIDTH], dtype=pl.FP32)
    raw, qr = project_band(payload, codes, wq, wq_scale, raw, Q_LORA, WIDTH, WIDTH, 128, 0, quantized)
    data = pl.create_tensor([rows, WIDTH // 2], dtype=pl.UINT8)
    scales = pl.create_tensor([rows, WIDTH // 32], dtype=pl.UINT8)
    workers = pl.min(rows, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="index_query_pack", deps=[qr], allow_early_resolve=True) as packed:
        data, scales = _query_pack(raw, cos, sin, data, scales, rows)
    weights = pl.create_tensor([M_TILE, INDEX_HEADS], dtype=pl.FP32)
    weights, weighted = bf16_projection(x, ww, weights, D, INDEX_HEADS, 16, x_ready)
    return data, scales, weights, packed, weighted


@pl.jit.inline(auto_scope=False)
def publish_query_owner(
    ids: pl.Tensor, window: pld.DistributedTensor, signal: pld.DistributedTensor, request: pl.Tensor,
    state: pl.Tensor, rank: pl.Scalar[pl.INT32], offset: pl.Scalar[pl.INDEX],
    tp: pl.constexpr, rows: pl.constexpr, keep: pl.constexpr, section: pl.Scalar[pl.INDEX],
    selected: pl.Scalar[pl.TASK_ID], reusable: pl.Scalar[pl.TASK_ID],
):
    sent = pl.system.task_invalid()
    if tp > 1:
        if rank < rows:
            with pl.spmd(pl.max(1, tp - 1), name_hint="index_query_owner_publish",
                         deps=[selected, reusable], allow_early_resolve=True) as published:
                active = pl.min(rows, pl.read(request, [1]))
                epoch = pl.cast(pl.read(state, [0]) + offset, pl.INT32)
                lane = (epoch - 1) % LANES
                link = pl.tile.get_block_idx()
                peer = link + pl.cast(link >= rank, pl.INT32)
                if rank < active:
                    for row in pl.range(rank, active, tp):
                        pld.tensor.put(window, peer, ids, [lane * rows + row, 0], [row, 0], [1, keep],
                                       chunk_rows=1, chunk_cols=WIRE_TILE, pipeline=True)
                    pld.system.notify(signal, peer, [lane * 3 * tp + section + rank, 0], epoch, op=pld.NotifyOp.Set)
            sent = published
    return sent


@pl.jit.inline(auto_scope=False)
def wait_query_group(
    signal: pld.DistributedTensor, request: pl.Tensor, state: pl.Tensor,
    rank: pl.Scalar[pl.INT32], offset: pl.Scalar[pl.INDEX], section: pl.Scalar[pl.INDEX],
    tp: pl.constexpr, rows: pl.constexpr, begin: pl.constexpr, end: pl.constexpr, sent: pl.Scalar[pl.TASK_ID],
):
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="index_query_owner_wait",
               deps=[sent], no_dep_args=[signal]) as ready:
        epoch = pl.cast(pl.read(state, [0]) + offset, pl.INT32)
        base = (epoch - 1) % LANES * 3 * tp + section
        active = pl.min(tp, pl.min(rows, pl.read(request, [1])))
        for link in pl.range(begin, end):
            peer = link + pl.cast(link >= rank, pl.INT32)
            if peer < active:
                pld.system.defer_wait(signal, [base + peer, 0], epoch, cmp=pld.WaitCmp.Ge)
    return ready


@pl.jit.inline(auto_scope=False)
def collect_query_ids(
    local: pl.Tensor, window: pld.DistributedTensor, signal: pld.DistributedTensor, request: pl.Tensor,
    out: pl.Tensor, state: pl.Tensor, rank: pl.Scalar[pl.INT32], offset: pl.Scalar[pl.INDEX],
    tp: pl.constexpr, rows: pl.constexpr, keep: pl.constexpr, section: pl.Scalar[pl.INDEX],
    selected: pl.Scalar[pl.TASK_ID], reusable: pl.Scalar[pl.TASK_ID],
):
    sent = publish_query_owner(local, window, signal, request, state, rank, offset, tp, rows, keep, section, selected, reusable)
    low = pl.system.task_invalid()
    high = pl.system.task_invalid()
    if tp > 1:
        low = wait_query_group(signal, request, state, rank, offset, section, tp, rows, 0, 4, sent)
    if tp > 5:
        high = wait_query_group(signal, request, state, rank, offset, section, tp, rows, 4, 7, sent)
    with pl.spmd(rows, name_hint="index_query_owner_read", deps=[low, high, selected],
                 allow_early_resolve=True) as ready:
        row = pl.tile.get_block_idx()
        epoch = pl.read(state, [0]) + offset
        lane = (epoch - 1) % LANES
        active = pl.min(rows, pl.read(request, [1]))
        for col in pl.range(0, keep, WIRE_TILE):
            if row >= active:
                ids = pl.tile.full([1, WIRE_TILE], pl.INT32, -1)
            elif tp == 1 or row % tp == rank:
                ids = pl.load(local, [row, col], [1, WIRE_TILE])
            else:
                ids = pl.load(window, [lane * rows + row, col], [1, WIRE_TILE])
            pl.store(ids, [row, col], out)
    return out, ready


@pl.jit.extern(core_type="aiv", source=KERNELS / "index_send_rows.cpp", include_dirs=(pto_isa_include_dir(),))
def _put_index_rows(
    local: pl.Tensor, window: pld.DistributedTensor, signal: pld.DistributedTensor, epoch: pl.Tensor,
    rank: pl.Scalar[pl.INT32], tp: pl.Scalar[pl.INDEX], rows: pl.Scalar[pl.INDEX],
    words: pl.Scalar[pl.INDEX], section: pl.Scalar[pl.INDEX], step: pl.Scalar[pl.INT32],
    window_ctx: pl.Scalar[pl.UINT64], signal_ctx: pl.Scalar[pl.UINT64],
):
    pass


@pl.jit.inline(auto_scope=False)
def merge_index_rows(
    local: pl.Tensor, window: pld.DistributedTensor, signal: pld.DistributedTensor, request: pl.Tensor,
    pages: pl.Tensor, out: pl.Tensor, state: pl.Tensor, rank: pl.Scalar[pl.INT32], offset: pl.Scalar[pl.INDEX],
    tp: pl.constexpr, rows: pl.constexpr, keep: pl.constexpr, page_rows: pl.constexpr, ratio: pl.constexpr,
    mode: pl.constexpr, physical: pl.constexpr, history: pl.Scalar[pl.INDEX], section: pl.Scalar[pl.INDEX],
    scanned: pl.Scalar[pl.TASK_ID], reusable: pl.Scalar[pl.TASK_ID],
):
    page_count = pl.tensor.dim(pages, 0)
    merged_task = pl.system.task_invalid()
    sharded = False
    if mode == "seq_shard":
        sharded = True
    if sharded and tp > 1:
        merge_offset = pl.cast(offset, pl.INT32)
        if AUX_MESH_POLL:
            window_ctx = pld.system.get_comm_ctx(window)
            signal_ctx = pld.system.get_comm_ctx(signal)
            workers = pl.min(tp - 1, pl.system.available_aiv_count())
            with pl.spmd(workers, name_hint="ag_put", deps=[scanned, reusable],
                         allow_early_resolve=True):
                _put_index_rows(local, window, signal, state, rank, tp, rows, 2 * keep,
                                section, merge_offset, window_ctx, signal_ctx)
            with pl.spmd(rows, name_hint="index_shard_merge", deps=[scanned],
                         allow_early_resolve=True) as polled:
                out = _shard_mesh_merge(local, request, pages, out, window, state, signal, rows, keep, tp,
                                        page_rows, page_count, history, ratio, physical, rank, merge_offset, LANES,
                                        section, 1)
            merged_task = polled
        else:
            sent = allgather_publish(local, window, signal, rank, state, tp, rows, 2 * keep, 2 * keep,
                                     scanned, 0, section, tp, 3 * tp, reusable, offset)
            low, high = wait_peers_after(signal, rank, state, tp, section, 3 * tp, 0, offset, sent)
            with pl.spmd(rows, name_hint="index_shard_merge", deps=[low, high, scanned],
                         allow_early_resolve=True) as selection:
                out = _shard_merge(local, request, pages, out, window, state, rows, keep, tp,
                                   page_rows, page_count, history, ratio, physical, rank, merge_offset, LANES)
            merged_task = selection
    else:
        with pl.spmd(rows, name_hint="index_local_merge", deps=[scanned], allow_early_resolve=True) as selection:
            out = _merge(local, request, pages, out, rows, keep, 1,
                                  page_rows, page_count, history, ratio, physical)
        merged_task = selection
    return out, merged_task


@pl.jit.inline(auto_scope=False)
def select_index(
    query: pl.Tensor, scales: pl.Tensor, weights: pl.Tensor, keys: pl.Tensor, pages: pl.Tensor, request: pl.Tensor,
    pool_input: pl.Tensor, top: pl.Tensor, pool: pl.Tensor,
    row_window: pld.DistributedTensor, pool_window: pld.DistributedTensor, signal: pld.DistributedTensor,
    state: pl.Tensor, rank: pl.Scalar[pl.INT32], offset: pl.Scalar[pl.INDEX],
    rows: pl.constexpr, tp: pl.constexpr, mode: pl.constexpr, page_rows: pl.constexpr, ratio: pl.constexpr,
    reindex: pl.constexpr, coarse: pl.constexpr, shared_page_table: pl.constexpr,
    qready: pl.Scalar[pl.TASK_ID], wready: pl.Scalar[pl.TASK_ID],
    key_ready: pl.Scalar[pl.TASK_ID], pool_ready: pl.Scalar[pl.TASK_ID],
):
    history = pl.tensor.dim(keys, 0) - M_TILE
    page_count = pl.tensor.dim(pages, 0)
    planned = pl.system.task_invalid()
    plan = pl.create_tensor([rows, POOL + 16], dtype=pl.INT32)
    if reindex:
        with pl.spmd(rows, name_hint="index_plan_reindex_pool", deps=[pool_ready],
                     allow_early_resolve=True) as ready:
            plan = _plan(pool_input, request, pages, plan, page_rows, page_count, history)
        planned = ready
    scratch = pl.create_tensor([rows, STAGE_WIDTH], dtype=pl.UINT8)
    local = pl.create_tensor([rows, 2 * TOP], dtype=pl.INT32)
    local_pool = pl.create_tensor([rows, 2 * POOL], dtype=pl.INT32)
    scan_mode = 0
    if mode == "query_owner":
        scan_mode = 1
    elif mode == "seq_shard":
        scan_mode = 2
    # The reuse fence protects the receive lane from the previous epoch.
    # Publishing waits for both this fence and the local scan.
    reusable = pl.system.task_invalid()
    if scan_mode != 0 and tp > 1:
        reusable = wait_reuse_after(signal, rank, state, tp, 2 * tp, 3 * tp, offset, qready)
    with pl.spmd(rows, name_hint="index_scan_once", deps=[qready, wready, key_ready, planned],
                 allow_early_resolve=True) as scanned:
        scratch, local, local_pool = _scan(
            query, scales, weights, keys, pages, request, plan, scratch, local, local_pool,
            rank, page_rows, page_count, history, ratio, scan_mode, reindex, coarse, rows, tp,
        )
    pool_tid = pl.system.task_invalid()
    if scan_mode == 1 and tp > 1:
        chosen = pl.create_tensor([rows, TOP], dtype=pl.INT32)
        chosen, selected = merge_index_rows(local, row_window, signal, request, pages, chosen, state, rank, offset,
                                            tp, rows, TOP, page_rows, ratio, LOCAL, shared_page_table,
                                            history, 0, scanned, reusable)
        if shared_page_table:
            top, top_tid = collect_query_ids(chosen, row_window, signal, request, top, state, rank, offset,
                                             tp, rows, TOP, 0, selected, reusable)
        else:
            logical = pl.create_tensor([rows, TOP], dtype=pl.INT32)
            logical, gathered = collect_query_ids(chosen, row_window, signal, request, logical, state, rank, offset,
                                                   tp, rows, TOP, 0, selected, reusable)
            remap_workers = pl.min(rows * (TOP // 64), pl.system.available_aiv_count())
            with pl.spmd(remap_workers, name_hint="index_remap_local_pages", deps=[gathered],
                         allow_early_resolve=True) as top_tid:
                top = _remap(logical, request, pages, top, page_rows, page_count, history, ratio, rows)
        if coarse:
            chosen_pool = pl.create_tensor([rows, POOL], dtype=pl.INT32)
            chosen_pool, selected_pool = merge_index_rows(
                local_pool, pool_window, signal, request, pages, chosen_pool, state, rank, offset,
                tp, rows, POOL, page_rows, ratio, LOCAL, False, history, tp, scanned, reusable,
            )
            pool, pool_tid = collect_query_ids(chosen_pool, pool_window, signal, request, pool, state, rank, offset,
                                               tp, rows, POOL, tp, selected_pool, reusable)
    else:
        top, top_tid = merge_index_rows(local, row_window, signal, request, pages, top, state, rank, offset,
                                        tp, rows, TOP, page_rows, ratio, mode, True, history, 0, scanned, reusable)
        if coarse:
            pool, pool_tid = merge_index_rows(local_pool, pool_window, signal, request, pages, pool, state, rank, offset,
                                              tp, rows, POOL, page_rows, ratio, mode, False, history, tp, scanned, reusable)
    if scan_mode != 0 and tp > 1:
        consumed = pl.system.task_dummy(deps=[top_tid, pool_tid])
        release_lane(signal, rank, state, tp, 2 * tp, 3 * tp, consumed, offset)
    return top, pool, top_tid, pool_tid


@pl.jit(auto_scope=False)
def index_rank(
    x: pl.Tensor, latent: pl.Tensor, wq: pl.Tensor, qs: pl.Tensor, ww: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor,
    ones: pl.Tensor, counts: pl.Tensor, keys: pl.Tensor, pages: pl.Tensor, request: pl.Tensor,
    pool_in: pl.Tensor, top: pl.Out[pl.Tensor], pool: pl.Out[pl.Tensor], state: pl.Tensor,
    row_window: pld.DistributedTensor, pool_window: pld.DistributedTensor, signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], tp: pl.constexpr, rows: pl.constexpr,
    indexer_mode: pl.constexpr, kind: pl.constexpr, shared_pages: pl.constexpr,
):
    start = pl.system.task_invalid()
    q, scale, w, qtid, wtid = project_index_query(x, latent, wq, qs, ww, cos, sin, ones, counts, rows, start, start)
    if kind == "c2a_full":
        top, pool, _, _ = select_index(
            q, scale, w, keys, pages, request, pool_in, top, pool,
            row_window, pool_window, signal, state, rank, 0, rows, tp,
            indexer_mode, C2A_STORAGE_ROWS, 2, 0, 0, shared_pages, qtid, wtid, start, start,
        )
    elif kind == "c1a_full":
        top, pool, _, _ = select_index(
            q, scale, w, keys, pages, request, pool_in, top, pool,
            row_window, pool_window, signal, state, rank, 0, rows, tp,
            indexer_mode, C1A_STORAGE_ROWS, 1, 0, 1, shared_pages, qtid, wtid, start, start,
        )
    else:
        top, pool, _, _ = select_index(
            q, scale, w, keys, pages, request, pool_in, top, pool,
            row_window, pool_window, signal, state, rank, 0, rows, tp,
            indexer_mode, C1A_STORAGE_ROWS, 1, 1, 0, shared_pages, qtid, wtid, start, start,
        )
    return top, pool


@pl.jit.host
def index_entry(
    x: pl.Tensor, latent: pl.Tensor, wq: pl.Tensor, qs: pl.Tensor, ww: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor,
    ones: pl.Tensor, counts: pl.Tensor, keys: pl.Tensor, pages: pl.Tensor, request: pl.Tensor,
    pool_in: pl.Tensor, top: pl.Out[pl.Tensor], pool: pl.Out[pl.Tensor], state: pl.Tensor,
    tp: pl.constexpr, rows: pl.constexpr, indexer_mode: pl.constexpr, kind: pl.constexpr, shared_pages: pl.constexpr,
):
    samples = pld.alloc_window_buffer([LANES * tp * rows, 2 * TOP], dtype=pl.INT32)
    candidates = pld.alloc_window_buffer([LANES * tp * rows, 2 * POOL], dtype=pl.INT32)
    signals = pld.alloc_window_buffer([LANES * 3 * tp, SIGNAL_WORDS], dtype=pl.INT32)
    for rank in pl.range(pld.world_size()):
        row_window = pld.window(samples, [LANES * tp * rows, 2 * TOP], dtype=pl.INT32)
        pool_window = pld.window(candidates, [LANES * tp * rows, 2 * POOL], dtype=pl.INT32)
        signal = pld.window(signals, [LANES * 3 * tp, SIGNAL_WORDS], dtype=pl.INT32)
        index_rank(x[rank], latent[rank], wq[rank], qs[rank], ww[rank], cos[rank], sin[rank], ones[rank],
                   counts[rank], keys[rank], pages[rank], request[rank], pool_in[rank], top[rank], pool[rank], state[rank],
                   row_window, pool_window, signal, rank, tp, rows, indexer_mode, kind, shared_pages, device=rank)
    return top, pool


def build(g):
    return [
        TensorSpec(name, [g.tp, *size], dtype) for name, size, dtype in (
            ("x", (M_TILE, D), torch.bfloat16), ("latent", (M_TILE, Q_LORA), torch.bfloat16),
            ("wq", (Q_LORA, WIDTH), FP8), ("qs", (Q_LORA // 32, WIDTH), torch.uint8),
            ("ww", (D, INDEX_HEADS), torch.bfloat16), ("cos", (M_TILE, 32), torch.float32),
            ("sin", (M_TILE, 32), torch.float32), ("ones", (1, M_TILE), torch.float32),
            ("counts", (1, 8), torch.int32), ("keys", (FIXTURE_HISTORY + M_TILE, INDEX_ROW_BYTES), torch.uint8),
            ("pages", (FIXTURE_HISTORY // C2A_STORAGE_ROWS,), torch.int32), ("request", (8,), torch.int32),
            ("pool_in", (g.rows, POOL), torch.int32), ("top", (g.rows, TOP), torch.int32),
            ("pool", (g.rows, POOL), torch.int32), ("state", (1,), torch.int32),
        )
    ] + [ScalarSpec("tp", torch.int32, g.tp), ScalarSpec("rows", torch.int32, g.rows)]


def golden_index_scores(query, keys, weights):
    dot = (query.float() @ keys.float().T).bfloat16().clamp_min(0).double()
    total = torch.zeros(dot.shape[::2], dtype=torch.bfloat16)
    for head in range(dot.shape[1]):
        total = (dot[:, head] * weights[:, head, None].double() + total.double()).bfloat16()
    return total


def golden_page_map(ids, pages, anchor, ratio, token, page_rows, history):
    raw_last = (ids + 1) * ratio - 1
    provisional = raw_last >= anchor
    offset = raw_last - anchor
    pages_at = ids.clamp_min(0) // page_rows
    block = pages[pages_at.clamp_max(len(pages) - 1)]
    physical = block * page_rows + ids.clamp_min(0) % page_rows
    valid = (pages_at < len(pages)) & (block >= 0) & (physical < history)
    out = torch.where(provisional, history + offset, physical)
    return out.masked_fill((ids < 0) | torch.where(provisional, offset > token, ~valid), -1)


def golden_plan(pool, visible, pages, page_rows, history):
    blocks = (visible + CANDIDATE_BLOCK_SIZE - 1) // CANDIDATE_BLOCK_SIZE
    plan = pool[(pool >= 0) & (pool < blocks)].int()
    used_pages = (visible + page_rows - 1) // page_rows
    mapped = pages[:used_pages]
    contiguous = bool(
        len(mapped) == used_pages
        and ((mapped >= 0) & (mapped < history // page_rows)).all()
        and (mapped[1:] == mapped[:-1] + 1).all()
    )
    identity = blocks <= POOL and contiguous and torch.equal(plan, torch.arange(blocks, dtype=torch.int32))
    return plan, identity


def golden_select_index(scores, visible, shards, *, coarse=False, planned=None):
    """Select padded logical IDs from per-shard candidates with global ties."""
    group = CANDIDATE_BLOCK_SIZE
    logical = torch.arange(visible, dtype=torch.int32)
    block = logical // group
    values = scores[:visible].bfloat16()
    if planned is not None:
        permitted = torch.isin(block, planned)
        logical, block, values = logical[permitted], block[permitted], values[permitted]
    valid = ~values.isnan() & (values != -torch.inf)

    def select(ids, vals, cap):
        order = ids.argsort(stable=True)
        order = order[vals[order].argsort(descending=True, stable=True)[:cap]]
        return ids[order], vals[order]

    rows, pools = [], []
    for rank in range(shards):
        keep = valid & (block % shards == rank)
        rows.append(select(logical[keep], values[keep], TOP))
        if coarse:
            count = (visible + group - 1) // group
            blocks = torch.arange(count, dtype=torch.int32)
            block_scores = torch.full((count,), -torch.inf, dtype=torch.bfloat16)
            block_scores.scatter_reduce_(0, block[valid].long(), values[valid], reduce="amax")
            block_scores.clamp_max_(torch.finfo(torch.bfloat16).max)
            if count:
                block_scores[-1] = torch.inf
            use = (blocks % shards == rank) & (block_scores != -torch.inf)
            pools.append(select(blocks[use], block_scores[use], POOL))

    def merge(parts, cap):
        if not parts:
            return torch.full((cap,), -1, dtype=torch.int32)
        ids, vals = zip(*parts, strict=True)
        ids, _ = select(torch.cat(ids), torch.cat(vals), cap)
        return torch.nn.functional.pad(ids.sort().values, (0, cap - len(ids)), value=-1)

    return merge(rows, TOP), merge(pools, POOL)


def check(g):
    rng = torch.Generator().manual_seed(66)
    for length in (1, 513, 16384, 16519):
        scores = torch.randint(-3, 5, (g.rows, length), generator=rng).float()
        scores[:, 1::139] = -torch.inf
        scores[:, 4::211] = torch.nan
        for row in range(g.rows):
            visible = length - (g.rows - row - 1) if length >= g.rows else length
            local = golden_select_index(scores[row], visible, 1, coarse=True)
            for mode in INDEXER_MODES:
                result = golden_select_index(scores[row], visible, g.tp if mode == "seq_shard" else 1, coarse=True)
                for actual, expected in zip(result, local, strict=True):
                    torch.testing.assert_close(actual, expected)
            assert (local[1] == (visible - 1) // 8).any()
            pages = torch.arange((length + 127) // 128, dtype=torch.int32)
            plan, identity = golden_plan(local[1], visible, pages, 128, len(pages) * 128)
            assert identity == (visible <= POOL * 8)
            plan_rows, _ = golden_select_index(scores[row], visible, g.tp, planned=plan)
            reference, _ = golden_select_index(scores[row], visible, 1, planned=plan)
            torch.testing.assert_close(plan_rows, reference)
            if len(pages) > 1:
                pages[0] = -1
            mapped = golden_page_map(plan_rows, pages, visible - 1 - row, 1, row, 128, len(pages) * 128)
            assert (mapped[plan_rows < 0] == -1).all()
            for rank in range(g.tp):
                local_pages = torch.roll(pages, rank)
                local_map = golden_page_map(plan_rows, local_pages, visible - 1 - row, 1, row,
                                           128, len(local_pages) * 128)
                if rank == 0:
                    torch.testing.assert_close(local_map, mapped)
                valid = plan_rows >= 0
                visible_mask = valid & (plan_rows < visible)
                assert (local_map[~visible_mask] == -1).all()


if __name__ == "__main__":
    validate(index_entry, build, check, distributed=True,
             variants={"indexer_mode": INDEXER_MODES, "kind": INDEX_KINDS, "shared_pages": (0, 1)})
