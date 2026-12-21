# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""A3 device-side Engram table lookup.

The W8A8 checkpoint stores INT8 rows with one E8M0 scale byte per group of 32
values. Host windows carry both tables as raw UINT8 bytes; the lookup kernel
reinterprets the payload and scale bytes on device and writes BF16 rows into
the resident lookup scratch consumed by the A3 forward kernels.
"""

import pypto.language as pl
import pypto.language.distributed as pld

from config import EP_SIZE, T_DYN, FLASH as M


N_HASH_COLS = (M.engram_max_ngram_size - 1) * M.engram_n_heads
ENGRAM_HISTORY = M.engram_max_ngram_size - 1
ENGRAM_HEADS = M.engram_n_heads
ENGRAM_PAD_ID = M.engram_pad_token_id
HEAD_DIM = M.engram_head_dim
ENGRAM_K = N_HASH_COLS * HEAD_DIM
ENGRAM_SHARD_ROWS = (max(M.engram_num_embeddings) + EP_SIZE - 1) // EP_SIZE
SCALE_TILE = 32
ENGRAM_LOOKUPS_DYN = pl.dynamic("V41_ENGRAM_LOOKUPS_DYN")
ENGRAM_HCCS_TILE = 64
ENGRAM_HCCS_CHUNK = ENGRAM_HCCS_TILE
ENGRAM_CHUNK_IDS = 2 * ENGRAM_HCCS_TILE * N_HASH_COLS
ENGRAM_SIGNAL_PAD = 128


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
    """Compute both Engram layers' lookup IDs for target verification rows on A3."""
    # History is stored newest-first in state_meta[slot, state_engram_history_start:+ENGRAM_HISTORY].
    # Negative tokens mark sequence or modality boundaries.
    engram_ids = pl.create_tensor([2 * padded_rows * N_HASH_COLS, 1], dtype=pl.INT32)
    engram_hashes = pl.reshape(engram_ids, [2 * padded_rows, N_HASH_COLS])
    workers = pl.max(1, pl.min(2 * padded_rows, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="dspark_engram_hash"):
        core = pl.tile.get_block_idx()
        for work in pl.range(core, 2 * padded_rows, workers):
            layer = work // padded_rows
            row = work % padded_rows
            request = row // rows_per_request
            offset = row % rows_per_request
            result = pl.tile.full([1, N_HASH_COLS], dtype=pl.INT32, value=-1)
            if row < target_rows:
                width = pl.read(active_widths, [request])
                if offset < width:
                    slot = pl.read(slot_ids, [request])
                    if slot >= 0:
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
                                    prime64 = pl.cast(prime, pl.INT64)
                                    hashed = rolling % prime64
                                    if hashed < 0:
                                        hashed = hashed + prime64
                                    value = pl.cast(hashed, pl.INT32) + pl.read(engram_offsets, [layer, column])
                                    pl.tile.write(result, [0, column], value)
            pl.store(result, [work, 0], engram_hashes)
    return engram_ids


@pl.jit.inline
def _decode_row(
    raw: pl.Tile[[1, HEAD_DIM], pl.UINT8],
    scales: pl.Tile[[1, SCALE_TILE], pl.UINT8],
):
    """Decode one 256-wide INT8/E8M0 table row into a BF16 lookup panel."""
    # A3 has no native E8M0 -> FP32 tile cast.  E8M0 stores one exponent
    # byte per 32 values, so construct the IEEE FP32 scale bits directly.
    padded = pl.fillpad(scales, pad_value=pl.PadValue.zero)
    all_codes = pl.set_validshape(padded, 1, HEAD_DIM // 32)
    code_fp16 = pl.cast(all_codes, pl.FP16)
    codes = pl.cast(code_fp16, pl.INT32, mode="trunc")
    bits = pl.shls(codes, 23)
    is_subnormal = pl.tile.cmps(codes, 0, cmp_type=0)
    bits = pl.tile.select(is_subnormal, 0x00400000, bits)
    is_nan = pl.tile.cmps(codes, 255, cmp_type=0)
    bits = pl.tile.select(is_nan, 0x7FC00000, bits)
    row_scales = pl.reinterpret_view(bits, pl.FP32)
    columns = pl.tile.arange(0, [1, HEAD_DIM], dtype=pl.INT32)
    groups = pl.shrs(columns, 5)
    temporary = pl.create_tile([1, HEAD_DIM], dtype=pl.INT32)
    factors = pl.tile.gather(row_scales, groups, temporary)

    # The checkpoint payload is numerically INT8 (not FP8 E4M3).
    int8_values = pl.reinterpret_view(raw, pl.INT8)
    values = pl.cast(pl.cast(int8_values, pl.FP16), pl.FP32)
    decoded = pl.mul(values, factors)
    return pl.reshape(pl.cast(decoded, pl.BF16, mode="rint"), [1, HEAD_DIM])


@pl.jit.inline
def _load_local_row(
    table: pld.DistributedTensor,
    scales: pld.DistributedTensor,
    row_id: pl.Scalar[pl.INT32],
    layer: pl.Scalar[pl.INDEX],
):
    """Read one row from this rank's local Host window shard and dequantize it to BF16."""
    safe_id = pl.max(row_id, 0)
    source = layer * ENGRAM_SHARD_ROWS + safe_id % ENGRAM_SHARD_ROWS
    raw = pl.load(table, [source, 0], [1, HEAD_DIM])
    scale = pl.load(scales, [source, 0], [1, SCALE_TILE], valid_shape=[1, HEAD_DIM // 32])
    return _decode_row(raw, scale)


@pl.jit.inline(auto_scope=False)
def _lookup_rows_hccs(
    ids: pl.Tensor,
    table: pld.DistributedTensor,
    scales: pld.DistributedTensor,
    engram_req_ids: pld.DistributedTensor[[EP_SIZE, ENGRAM_CHUNK_IDS], pl.INT32],
    engram_out_win: pld.DistributedTensor[[EP_SIZE * ENGRAM_CHUNK_IDS, HEAD_DIM], pl.BF16],
    engram_out_slots: pld.DistributedTensor[[EP_SIZE, ENGRAM_CHUNK_IDS], pl.INT32],
    engram_req_arrived: pld.DistributedTensor[[EP_SIZE, ENGRAM_SIGNAL_PAD], pl.INT32],
    engram_resp_arrived: pld.DistributedTensor[[EP_SIZE, ENGRAM_SIGNAL_PAD], pl.INT32],
    engram_done_arrived: pld.DistributedTensor[[EP_SIZE, ENGRAM_SIGNAL_PAD], pl.INT32],
    output: pl.Tensor,
    active_counts: pl.Tensor[[EP_SIZE], pl.INT32],
    previous_counts: pl.Tensor[[EP_SIZE], pl.INT32],
    rank: pl.Scalar[pl.INT32],
    released: pl.Array[1, pl.TASK_ID],
):
    """Gather BF16 Engram rows using local-only Host MTE reads + draining HCCS puts.

    Each A3 rank maps only its own 12.675 GiB local Host shard (workspace_engines=()),
    avoiding the 16x all-to-all aclrtHostRegister SMMU bloat (~21 GiB HBM/card loss).
    Cross-rank row lookups are packed per destination peer and delivered with draining
    ``pld.tensor.put`` followed by same-core ``pld.system.notify`` to guarantee visibility.
    """
    max_total = pl.cast(0, pl.INT32)
    for r in pl.range(EP_SIZE):
        ac = pl.read(active_counts, [r])
        pc = pl.read(previous_counts, [r])
        max_total = pl.max(max_total, pl.max(ac, pc))
    if max_total > 0:
        active_tokens = pl.read(active_counts, [rank])
        capacity = pl.tensor.dim(output, 1)
        id_capacity = pl.tensor.dim(ids, 0) // (2 * N_HASH_COLS)
        flat_output = pl.reshape(output, [2 * capacity, ENGRAM_K])
        local_req = pl.create_tensor([1, ENGRAM_CHUNK_IDS], dtype=pl.INT32)
        flat_local_req = pl.reshape(local_req, [1, ENGRAM_CHUNK_IDS])
        send_vals = pl.create_tensor([EP_SIZE * ENGRAM_CHUNK_IDS, HEAD_DIM], dtype=pl.BF16)
        send_slots = pl.create_tensor([EP_SIZE, ENGRAM_CHUNK_IDS], dtype=pl.INT32)
        send_counts = pl.create_tensor([EP_SIZE, 16], dtype=pl.INT32)
        prev_done = pl.array.create(1, pl.TASK_ID)
        for base in pl.range(0, max_total, ENGRAM_HCCS_TILE):
            chunk_tokens = pl.min(pl.cast(ENGRAM_HCCS_TILE, pl.INT32), max_total - base)
            chunk_work = chunk_tokens * 2 * N_HASH_COLS
            # Phase A1: stage this rank's chunk IDs and zero this chunk's output slice.
            stage_workers = pl.max(1, pl.min(chunk_work, pl.system.available_aiv_count()))
            with pl.spmd(
                stage_workers, name_hint="a3_engram_hccs_stage", deps=[prev_done], allow_early_resolve=False
            ) as staged:
                worker = pl.tile.get_block_idx()
                for work in pl.range(worker, ENGRAM_CHUNK_IDS, stage_workers):
                    val = pl.cast(-1, pl.INT32)
                    if work < chunk_work:
                        layer = work // (chunk_tokens * N_HASH_COLS)
                        local = work % (chunk_tokens * N_HASH_COLS)
                        tok = local // N_HASH_COLS
                        head = local % N_HASH_COLS
                        if base + tok < active_tokens:
                            val = pl.read(
                                ids, [layer * id_capacity * N_HASH_COLS + (base + tok) * N_HASH_COLS + head, 0]
                            )
                    v_tile = pl.tile.create([1, 8], pl.INT32)
                    pl.tile.write(v_tile, [0, 0], val)
                    pl.store(pl.set_validshape(v_tile, 1, 1), [0, work], flat_local_req)
                zero_row = pl.tile.full([1, HEAD_DIM], dtype=pl.BF16, value=0.0)
                for work in pl.range(worker, chunk_work, stage_workers):
                    layer = work // (chunk_tokens * N_HASH_COLS)
                    local = work % (chunk_tokens * N_HASH_COLS)
                    tok = local // N_HASH_COLS
                    head = local % N_HASH_COLS
                    if base + tok < capacity:
                        pl.store(zero_row, [layer * capacity + base + tok, head * HEAD_DIM], flat_output)
            # Phase A2: clear done signals, broadcast ID request vector to all peers, and notify.
            with pl.at(
                level=pl.Level.CORE_GROUP, name_hint="a3_engram_hccs_req_pub",
                deps=[staged], allow_early_resolve=False,
            ) as req_pub:
                zero_sig = pl.cast(0, pl.INT32)
                for peer in pl.range(EP_SIZE):
                    pl.write(engram_done_arrived, [peer, 0], zero_sig)
                for peer in pl.range(EP_SIZE):
                    pld.tensor.put(
                        dst=engram_req_ids, peer=peer, src=local_req,
                        dst_offsets=[rank, 0], src_offsets=[0, 0], shape=[1, ENGRAM_CHUNK_IDS],
                    )
                    if peer != rank:
                        pld.system.notify(
                            target=engram_req_arrived, peer=peer, offsets=[rank, 0],
                            value=pl.cast(1, pl.INT32), op=pld.NotifyOp.Set,
                        )
            # Phase A3: registration-only waiter for all peers' request IDs.
            with pl.at(
                level=pl.Level.CORE_GROUP, name_hint="a3_engram_hccs_req_wait",
                deps=[req_pub], allow_early_resolve=False,
            ) as req_synced:
                for src in pl.range(EP_SIZE):
                    if src != rank:
                        pld.system.defer_wait(
                            signal=engram_req_arrived, offsets=[src, 0],
                            expected=pl.cast(1, pl.INT32), cmp=pld.WaitCmp.Ge,
                        )
            # Phase B1: serve each peer's lookups owned by this rank via local Host MTE and pack
            # remote rows into contiguous per-peer buffers for draining pld.tensor.put delivery.
            serve_workers = pl.max(1, pl.min(EP_SIZE, pl.system.available_aiv_count()))
            with pl.spmd(
                serve_workers, name_hint="a3_engram_hccs_serve", deps=[req_synced], allow_early_resolve=False
            ) as served:
                worker = pl.tile.get_block_idx()
                for src_rank in pl.range(worker, EP_SIZE, serve_workers):
                    peer_base = src_rank * ENGRAM_CHUNK_IDS
                    for rem, (cnt,) in pl.range(0, chunk_work, 1, init_values=(pl.cast(0, pl.INT32),)):
                        row_id = pl.read(engram_req_ids, [src_rank, rem])
                        next_cnt = cnt
                        if row_id >= 0:
                            owner = row_id // ENGRAM_SHARD_ROWS
                            if owner == rank:
                                layer = rem // (chunk_tokens * N_HASH_COLS)
                                local = rem % (chunk_tokens * N_HASH_COLS)
                                tok = local // N_HASH_COLS
                                head = local % N_HASH_COLS
                                decoded = _load_local_row(table, scales, row_id, layer)
                                if src_rank == rank:
                                    if base + tok < capacity:
                                        pl.store(
                                            decoded,
                                            [layer * capacity + base + tok, head * HEAD_DIM],
                                            flat_output,
                                        )
                                else:
                                    pl.store(decoded, [peer_base + cnt, 0], send_vals)
                                    s_tile = pl.tile.create([1, 8], pl.INT32)
                                    pl.tile.write(s_tile, [0, 0], pl.cast(rem, pl.INT32))
                                    pl.store(pl.set_validshape(s_tile, 1, 1), [src_rank, cnt], send_slots)
                                    next_cnt = pl.cast(cnt + 1, pl.INT32)
                        total_cnt = pl.yield_(next_cnt)
                    c_tile = pl.tile.full([1, 16], dtype=pl.INT32, value=0)
                    pl.tile.write(c_tile, [0, 0], total_cnt)
                    pl.store(c_tile, [src_rank, 0], send_counts)
            # Phase B2: draining pld.tensor.put followed by same-core notify (value = cnt + 1).
            push_workers = pl.max(1, pl.min(EP_SIZE, pl.system.available_aiv_count()))
            with pl.spmd(
                push_workers, name_hint="a3_engram_hccs_resp_pub",
                deps=[served], allow_early_resolve=False,
            ) as resp_pub:
                worker = pl.tile.get_block_idx()
                for peer in pl.range(worker, EP_SIZE, push_workers):
                    if peer != rank:
                        cnt = pl.read(send_counts, [peer, 0])
                        if cnt > 0:
                            pld.tensor.put(
                                dst=engram_out_win, peer=peer, src=send_vals,
                                dst_offsets=[rank * ENGRAM_CHUNK_IDS, 0],
                                src_offsets=[peer * ENGRAM_CHUNK_IDS, 0],
                                shape=[pl.cast(cnt, pl.INDEX), HEAD_DIM], chunk_rows=16,
                            )
                            pld.tensor.put(
                                dst=engram_out_slots, peer=peer, src=send_slots,
                                dst_offsets=[rank, 0], src_offsets=[peer, 0],
                                shape=[1, ENGRAM_CHUNK_IDS], chunk_rows=1,
                            )
                        pld.system.notify(
                            target=engram_resp_arrived, peer=peer, offsets=[rank, 0],
                            value=pl.cast(cnt + 1, pl.INT32), op=pld.NotifyOp.Set,
                        )
            # Phase B3: registration-only waiter for all peers to finish delivering rows.
            with pl.at(
                level=pl.Level.CORE_GROUP, name_hint="a3_engram_hccs_resp_wait",
                deps=[resp_pub], allow_early_resolve=False,
            ) as resp_synced:
                for src in pl.range(EP_SIZE):
                    if src != rank:
                        pld.system.defer_wait(
                            signal=engram_resp_arrived, offsets=[src, 0],
                            expected=pl.cast(1, pl.INT32), cmp=pld.WaitCmp.Ge,
                        )
            # Phase C1: scatter received peer rows from engram_out_win into flat_output.
            copy_workers = pl.max(1, pl.min(EP_SIZE, pl.system.available_aiv_count()))
            with pl.spmd(
                copy_workers, name_hint="a3_engram_hccs_copy", deps=[resp_synced], allow_early_resolve=False
            ) as copied:
                worker = pl.tile.get_block_idx()
                for src_rank in pl.range(worker, EP_SIZE, copy_workers):
                    if src_rank != rank:
                        cnt = pl.read(engram_resp_arrived, [src_rank, 0]) - 1
                        src_base = src_rank * ENGRAM_CHUNK_IDS
                        for idx in pl.range(0, cnt):
                            rem = pl.read(engram_out_slots, [src_rank, idx])
                            layer = rem // (chunk_tokens * N_HASH_COLS)
                            local = rem % (chunk_tokens * N_HASH_COLS)
                            tok = local // N_HASH_COLS
                            head = local % N_HASH_COLS
                            if base + tok < capacity:
                                tile = pl.load(engram_out_win, [src_base + idx, 0], [1, HEAD_DIM])
                                pl.store(tile, [layer * capacity + base + tok, head * HEAD_DIM], flat_output)
            # Phase C2: clear req/resp signals and notify release barrier.
            with pl.at(
                level=pl.Level.CORE_GROUP, name_hint="a3_engram_hccs_done_pub",
                deps=[copied], allow_early_resolve=False,
            ) as done_pub:
                zero_sig = pl.cast(0, pl.INT32)
                for peer in pl.range(EP_SIZE):
                    pl.write(engram_req_arrived, [peer, 0], zero_sig)
                    pl.write(engram_resp_arrived, [peer, 0], zero_sig)
                for peer in pl.range(EP_SIZE):
                    if peer != rank:
                        pld.system.notify(
                            target=engram_done_arrived, peer=peer, offsets=[rank, 0],
                            value=pl.cast(1, pl.INT32), op=pld.NotifyOp.Set,
                        )
            # Phase C3: registration-only waiter before next chunk or next L3 invocation reuses windows.
            with pl.at(
                level=pl.Level.CORE_GROUP, name_hint="a3_engram_hccs_done_wait",
                deps=[done_pub], allow_early_resolve=False,
            ) as done_synced:
                for src in pl.range(EP_SIZE):
                    if src != rank:
                        pld.system.defer_wait(
                            signal=engram_done_arrived, offsets=[src, 0],
                            expected=pl.cast(1, pl.INT32), cmp=pld.WaitCmp.Ge,
                        )
            prev_done[0] = done_synced
        with pl.at(
            level=pl.Level.CORE_GROUP, name_hint="a3_engram_hccs_release_anchor",
            deps=[prev_done[0]], allow_early_resolve=False,
        ) as release:
            anchor = pl.read(flat_output, [0, 0])
            pl.write(flat_output, [0, 0], anchor)
        released[0] = release
    return output


@pl.jit(auto_scope=False)
def l2_device_lookup(
    ids: pl.Tensor[[ENGRAM_LOOKUPS_DYN, 1], pl.INT32],
    table: pld.DistributedTensor[[2 * ENGRAM_SHARD_ROWS, HEAD_DIM], pl.UINT8],
    scales: pld.DistributedTensor[[2 * ENGRAM_SHARD_ROWS, HEAD_DIM // 32], pl.UINT8],
    engram_req_ids: pld.DistributedTensor[[EP_SIZE, ENGRAM_CHUNK_IDS], pl.INT32],
    engram_out_win: pld.DistributedTensor[[EP_SIZE * ENGRAM_CHUNK_IDS, HEAD_DIM], pl.BF16],
    engram_out_slots: pld.DistributedTensor[[EP_SIZE, ENGRAM_CHUNK_IDS], pl.INT32],
    engram_req_arrived: pld.DistributedTensor[[EP_SIZE, ENGRAM_SIGNAL_PAD], pl.INT32],
    engram_resp_arrived: pld.DistributedTensor[[EP_SIZE, ENGRAM_SIGNAL_PAD], pl.INT32],
    engram_done_arrived: pld.DistributedTensor[[EP_SIZE, ENGRAM_SIGNAL_PAD], pl.INT32],
    active_counts: pl.Tensor[[EP_SIZE], pl.INT32],
    previous_counts: pl.Tensor[[EP_SIZE], pl.INT32],
    output: pl.Out[pl.Tensor[[2, T_DYN, ENGRAM_K], pl.BF16]],
    rank: pl.Scalar[pl.INT32],
):
    """Materialize one rank's two-layer BF16 Engram lookup wave via local Host MTE + draining HCCS puts."""
    output.bind_dynamic(1, T_DYN)
    released = pl.array.create(1, pl.TASK_ID)
    return _lookup_rows_hccs(
        ids, table, scales,
        engram_req_ids, engram_out_win, engram_out_slots,
        engram_req_arrived, engram_resp_arrived, engram_done_arrived,
        output, active_counts, previous_counts, rank, released,
    )


@pl.jit.host
def l3_device_lookup(
    ids: pl.Tensor[[EP_SIZE, ENGRAM_LOOKUPS_DYN, 1], pl.INT32],
    table: pld.DistributedTensor[[2 * ENGRAM_SHARD_ROWS, HEAD_DIM], pl.UINT8],
    scales: pld.DistributedTensor[[2 * ENGRAM_SHARD_ROWS, HEAD_DIM // 32], pl.UINT8],
    active_counts: pl.Tensor[[EP_SIZE], pl.INT32],
    previous_counts: pl.Tensor[[EP_SIZE], pl.INT32],
    output: pl.Out[pl.Tensor[[EP_SIZE, 2, T_DYN, ENGRAM_K], pl.BF16]],
):
    """Dispatch the device lookup on every participating EP rank."""
    output.bind_dynamic(2, T_DYN)
    req_ids_buf = pld.alloc_window_buffer([EP_SIZE, ENGRAM_CHUNK_IDS], dtype=pl.INT32)
    out_win_buf = pld.alloc_window_buffer([EP_SIZE * ENGRAM_CHUNK_IDS, HEAD_DIM], dtype=pl.BF16)
    out_slots_buf = pld.alloc_window_buffer([EP_SIZE, ENGRAM_CHUNK_IDS], dtype=pl.INT32)
    req_arr_buf = pld.alloc_window_buffer([EP_SIZE, ENGRAM_SIGNAL_PAD], dtype=pl.INT32)
    resp_arr_buf = pld.alloc_window_buffer([EP_SIZE, ENGRAM_SIGNAL_PAD], dtype=pl.INT32)
    done_arr_buf = pld.alloc_window_buffer([EP_SIZE, ENGRAM_SIGNAL_PAD], dtype=pl.INT32)
    for rank in pl.range(pld.world_size()):
        engram_req_ids = pld.window(req_ids_buf, [EP_SIZE, ENGRAM_CHUNK_IDS], dtype=pl.INT32)
        engram_out_win = pld.window(out_win_buf, [EP_SIZE * ENGRAM_CHUNK_IDS, HEAD_DIM], dtype=pl.BF16)
        engram_out_slots = pld.window(out_slots_buf, [EP_SIZE, ENGRAM_CHUNK_IDS], dtype=pl.INT32)
        engram_req_arrived = pld.window(req_arr_buf, [EP_SIZE, ENGRAM_SIGNAL_PAD], dtype=pl.INT32)
        engram_resp_arrived = pld.window(resp_arr_buf, [EP_SIZE, ENGRAM_SIGNAL_PAD], dtype=pl.INT32)
        engram_done_arrived = pld.window(done_arr_buf, [EP_SIZE, ENGRAM_SIGNAL_PAD], dtype=pl.INT32)
        l2_device_lookup(
            ids[rank], table, scales,
            engram_req_ids, engram_out_win, engram_out_slots,
            engram_req_arrived, engram_resp_arrived, engram_done_arrived,
            active_counts, previous_counts, output[rank], rank, device=rank,
        )


@pl.jit(auto_scope=False)
def l2_dspark_engram_hash(
    state_tokens: pl.Tensor[[4, 8], pl.INT64],
    state_meta: pl.Tensor[[4, 9], pl.INT32],
    slot_ids: pl.Tensor[[4], pl.INT32],
    active_widths: pl.Tensor[[4], pl.INT32],
    engram_token_map: pl.Tensor[[M.vocab_size], pl.INT32],
    engram_multipliers: pl.Tensor[[2, M.engram_max_ngram_size], pl.INT64],
    engram_primes: pl.Tensor[[2, N_HASH_COLS], pl.INT32],
    engram_offsets: pl.Tensor[[2, N_HASH_COLS], pl.INT32],
    out_ids: pl.Out[pl.Tensor[[2 * 32 * N_HASH_COLS, 1], pl.INT32]],
):
    """Standalone entry for compiling and validating A3 dspark_engram_hash."""
    ids = dspark_engram_hash(
        state_tokens,
        state_meta,
        slot_ids,
        active_widths,
        engram_token_map,
        engram_multipliers,
        engram_primes,
        engram_offsets,
        6,
        24,
        32,
        6,
        6,
    )
    ids_2d = pl.reshape(ids, [2 * 32, N_HASH_COLS])
    out_2d = pl.reshape(out_ids, [2 * 32, N_HASH_COLS])
    with pl.spmd(4, name_hint="copy_dspark_engram_hash"):
        core = pl.tile.get_block_idx()
        for row in pl.range(core, 2 * 32, 4):
            pl.store(pl.load(ids_2d, [row, 0], [1, N_HASH_COLS]), [row, 0], out_2d)
    return out_ids


def golden_dspark_engram_hash(tensors):
    """Reference non-negative Engram hash matching engram.engram_hash_rows."""
    import torch

    state_tokens = tensors["state_tokens"]
    state_meta = tensors["state_meta"]
    slot_ids = tensors["slot_ids"]
    active_widths = tensors["active_widths"]
    token_map = tensors["engram_token_map"]
    multipliers = tensors["engram_multipliers"]
    primes = tensors["engram_primes"]
    offsets = tensors["engram_offsets"]

    pad = int(token_map[ENGRAM_PAD_ID].item())
    out = torch.full((2, 32, N_HASH_COLS), -1, dtype=torch.int32)
    for layer in range(2):
        for req in range(4):
            width = int(active_widths[req].item())
            slot = int(slot_ids[req].item())
            if width <= 0 or slot < 0:
                continue
            for offset in range(min(width, 6)):
                row = req * 6 + offset
                rolling = 0
                blocked = False
                for shift in range(ENGRAM_HISTORY + 1):
                    if offset >= shift:
                        raw = int(state_tokens[slot, offset - shift].item())
                    else:
                        raw = int(state_meta[slot, 6 + shift - offset - 1].item())
                    blocked = blocked or raw < 0
                    compressed = pad if blocked else int(token_map[raw].item())
                    mult = int(multipliers[layer, shift].item())
                    prod = (compressed * mult) & ((1 << 64) - 1)
                    if prod >= (1 << 63):
                        prod -= 1 << 64
                    rolling ^= prod
                    if shift > 0:
                        for head in range(ENGRAM_HEADS):
                            col = (shift - 1) * ENGRAM_HEADS + head
                            prime = int(primes[layer, col].item())
                            hashed = rolling % prime
                            out[layer, row, col] = hashed + int(offsets[layer, col].item())
    tensors["out_ids"].copy_(out.reshape(-1, 1))


if __name__ == "__main__":
    import argparse

    import torch
    from golden import TensorSpec, ratio_allclose, run

    parser = argparse.ArgumentParser(description="Validate A3 device Engram hashing.")
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a2a3"], default="a2a3")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--compile-only", action="store_true")
    args = parser.parse_args()

    state_tokens = torch.tensor(
        [
            [11, 22, 33, 44, 55, 66, 0, 0],
            [101, 202, 303, 404, 505, 606, 0, 0],
            [7, 8, 9, 10, 11, 12, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0],
        ],
        dtype=torch.int64,
    )
    state_meta = torch.zeros((4, 9), dtype=torch.int32)
    state_meta[0, 6:9] = torch.tensor([99, 88, 77], dtype=torch.int32)
    state_meta[1, 6:9] = torch.tensor([55, -1, 44], dtype=torch.int32)
    slot_ids = torch.tensor([0, 1, 2, -1], dtype=torch.int32)
    active_widths = torch.tensor([3, 6, 0, 2], dtype=torch.int32)
    token_map = torch.arange(M.vocab_size, dtype=torch.int32) * 3 + 17
    # Include bit-63 / large negative INT64 multipliers so rolling < 0 is exercised.
    base_mults = [
        -7046029254386353131,
        5871781006564002453,
        -49064778989728563,
        2862933555777941757,
        -6364136223846793005,
        -2685821657736338717,
        1140071481932319848,
        -8121423175011466109,
    ]
    multipliers = torch.tensor(
        [
            [base_mults[(layer * M.engram_max_ngram_size + s) % len(base_mults)] for s in range(M.engram_max_ngram_size)]
            for layer in range(2)
        ],
        dtype=torch.int64,
    )
    primes = torch.tensor(
        [[100003 + layer * 100000 + col * 100 for col in range(N_HASH_COLS)] for layer in range(2)],
        dtype=torch.int32,
    )
    offsets = torch.zeros((2, N_HASH_COLS), dtype=torch.int32)
    for layer in range(2):
        running_off = 0
        for col in range(N_HASH_COLS):
            offsets[layer, col] = running_off
            running_off += int(primes[layer, col].item())
    specs = [
        TensorSpec("state_tokens", list(state_tokens.shape), state_tokens.dtype, init_value=state_tokens),
        TensorSpec("state_meta", list(state_meta.shape), state_meta.dtype, init_value=state_meta),
        TensorSpec("slot_ids", list(slot_ids.shape), slot_ids.dtype, init_value=slot_ids),
        TensorSpec("active_widths", list(active_widths.shape), active_widths.dtype, init_value=active_widths),
        TensorSpec("engram_token_map", list(token_map.shape), token_map.dtype, init_value=token_map),
        TensorSpec("engram_multipliers", list(multipliers.shape), multipliers.dtype, init_value=multipliers),
        TensorSpec("engram_primes", list(primes.shape), primes.dtype, init_value=primes),
        TensorSpec("engram_offsets", list(offsets.shape), offsets.dtype, init_value=offsets),
        TensorSpec("out_ids", [2 * 32 * N_HASH_COLS, 1], torch.int32),
    ]
    result = run(
        fn=l2_dspark_engram_hash,
        specs=specs,
        golden_fn=golden_dspark_engram_hash,
        config={"backend_type": args.backend_type, "execution_mode": args.execution_mode, "device_id": args.device},
        compare_fn={"out_ids": ratio_allclose(atol=0.0, rtol=0.0, max_error_ratio=0.0)},
        compile_only=args.compile_only,
    )
    if not result.passed:
        raise SystemExit(result.error or 1)

