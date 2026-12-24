# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: devices=2
"""DSpark Decode MoE with expert-parallel dispatch, expert compute, and combine."""

from math import gcd

from config import DECODE_SEQ, HBG_PROGRAM_CONTEXT_LIMIT, NATIVE_SINGLE_REQUEST_HBG
import pypto.language as pl
import pypto.language.distributed as pld
from pypto.ir import DistributedConfig

from moe_common import (
    D, EPLB_BANK_ROWS, EPLB_ENABLED, EPLB_LAYERS, EXPERTS_PER_RANK, HC_DIM, HC_MULT,
    META_SLOTS, MIX_HC, MOE_INTER, MOE_RING_HEAP, MOE_TOKEN_CAPACITY, N_EXPERTS_GLOBAL, N_LOCAL,
    N_RANKS, N_ROUTES, NUM_REDUNDANT_EXPERTS, RECV_MAX, ROUTING_CHOICES, T, TOPK, VOCAB,
    _EP_CHOICES, _EP_DEFAULT, _EXPERTS_PER_RANK_DEFAULT, _build_tensor_specs, _golden_moe_single,
)
from eplb import make_load_publisher, make_replica_lookup
from expert_routed import (
    D_OUT_TILE_ACT, MID_D_ACT_TILE, MID_TILE, MM_GATE_INNER, MM_INTER_TILE,
    QUANT_ROW_TILE, RECV_TILE, TAIL_D_OUT_TILE_ACT, TAIL_TILE, TILES_PER_EXPERT,
    W2_ACT_INNER, W2_INNER, make_expert_routed_tile,
)
from expert_shared import expert_shared, expert_shared_tile
from gate import GATE_M_TILE, N_HASH_LAYERS, gate
from hc_post import OUT_T_DYN, hc_post
from hc_pre import COMB_T_TILE, _hc_pre_impl, hc_pre

# Dynamic shape variables.
SCATTER_T_DYN = pl.dynamic("SCATTER_T_DYN")
SCATTER_META_COLS = pl.dynamic("SCATTER_META_COLS")
SCATTER_LOCAL_EXPERTS = pl.dynamic("SCATTER_LOCAL_EXPERTS")

# recv_x/recv_aux laid out [expert, source, slot], flattened to
# [N_LOCAL * RECV_MAX, D]. Lane (e, src, slot) flat row = e * RECV_MAX +
# src * MAX_PER_SRC + slot. One source sends <= T rows to a local expert.
MAX_PER_SRC = T
FP32_PER_CACHE_LINE = 16
AUX_PAD = 8  # FP32 pack tile width (32 B min tile); cols: 0=scale 1=weight
AUX_SCALE = 0
AUX_W = 1
IDX_PAD = 8  # INT32 route tile width; route rides a separate window from scale/w
             # (an FP32 tile can't hold it: INDEX->FP32 casts are unsupported).

# tiling
HC_PRE_GATE_ROWS = min(T, GATE_M_TILE)
SCATTER_ROW_TILE = 16
PUSH_ROW_TILE = 16
COMBINE_TOKEN_TILE = gcd(T, 4)

# Scalar stores into recv_* land a whole 64-byte line at a time, so an expert
# row and a token block must each own whole lines.
assert RECV_MAX % FP32_PER_CACHE_LINE == 0

@pl.jit.inline
def clear_moe_signals(
    completion_anchor: pl.Tensor[[OUT_T_DYN, HC_MULT, D], pl.FP32],
    arrived: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    data_arrived: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    combine_arrived: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
) -> pl.Scalar[pl.TASK_ID]:
    """Clear this rank's MoE signal windows after its final MoE completes."""
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="moe_signal_clear") as cleared_tid:
        # The final MoE output depends on this rank observing every peer's final
        # meta, payload, and combine notify. No peer can issue another MoE notify
        # to this rank in the current forward after this dependency is satisfied.
        _completion_anchor = pl.read(completion_anchor, [0, 0, 0])
        zero = pl.cast(0, pl.INT32)
        for src in pl.range(N_RANKS):
            pl.write(arrived, [src, 0], zero)
            pl.write(data_arrived, [src, 0], zero)
            pl.write(combine_arrived, [src, 0], zero)
    return cleared_tid

@pl.jit.inline(auto_scope=False)
def combine(
    sh: pl.Tensor[[T, D], pl.BF16],
    ffn_out: pl.Tensor[[T, D], pl.BF16],
    routed_y_buf: pld.DistributedTensor[[T * TOPK, D], pl.BF16],
    route_ids: pl.Tensor[[T, TOPK], pl.INT32],
    combine_arrived: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    scatter_done: pl.Scalar[pl.TASK_ID],
    num_tokens: pl.Scalar[pl.INT32],
    my_rank: pl.Scalar[pl.INT32],
    moe_epoch: pl.Scalar[pl.INT32],
) -> pl.Scalar[pl.TASK_ID]:
    with pl.spmd(N_RANKS, name_hint="combine_notify", deps=[scatter_done]) as notify_tid:
        peer = pl.tile.get_block_idx()
        if peer != my_rank:
            pld.system.notify(
                target=combine_arrived,
                peer=peer,
                offsets=[my_rank, 0],
                value=1,
                op=pld.NotifyOp.AtomicAdd,
            )

    with pl.at(level=pl.Level.CORE_GROUP, name_hint="combine_wait", deps=[notify_tid]) as _cwait_tid:
        for peer in pl.range(N_RANKS):
            if peer != my_rank:
                pld.system.defer_wait(
                    signal=combine_arrived,
                    offsets=[peer, 0],
                    expected=moe_epoch,
                    cmp=pld.WaitCmp.Ge,
                )

    # The notify task starts only after every local scatter. Waiting for every
    # peer therefore closes both the local and remote routed-output writes.
    active_tokens = pl.cast(num_tokens, pl.INDEX)
    if active_tokens < 0:
        active_tokens = pl.cast(0, pl.INDEX)
    if active_tokens > T:
        active_tokens = pl.cast(T, pl.INDEX)
    routes_flat = pl.reshape(route_ids, [1, T * TOPK])
    combine_tiles = T // COMBINE_TOKEN_TILE
    combine_workers = pl.min(combine_tiles, pl.system.available_aiv_count())
    with pl.spmd(combine_workers, name_hint="shared_routed", deps=[_cwait_tid]) as _reduce_tid:
        worker = pl.tile.get_block_idx()
        for token_tile in pl.range(worker, combine_tiles, pl.tile.get_block_num()):
            t0 = token_tile * COMBINE_TOKEN_TILE
            routes_tile = pl.tile.load(routes_flat, [0, t0 * TOPK], [1, COMBINE_TOKEN_TILE * TOPK])
            for t in pl.range(t0, t0 + COMBINE_TOKEN_TILE):
                if t < active_tokens:
                    acc = pl.cast(sh[t:t + 1, :], target_type=pl.FP32)
                    for k in pl.range(TOPK):
                        # Invalid rows keep their routes at -1 and never receive a
                        # routed output; summing one would add stale lane data.
                        if pl.tile.read(routes_tile, [0, (t - t0) * TOPK + k]) >= 0:
                            r = t * TOPK + k
                            acc = pl.add(acc, pl.cast(routed_y_buf[r:r + 1, :], target_type=pl.FP32))
                    ffn_out[t:t + 1, :] = pl.cast(acc, target_type=pl.BF16, mode="rint")
                else:
                    ffn_out[t:t + 1, :] = sh[t:t + 1, :]
    return _reduce_tid


def _expert_group_launch_counts(group_size, row_tile, output_tile, output_act_tile):
    gate = group_size * MOE_INTER // (MM_GATE_INNER * MM_INTER_TILE)
    quant = group_size * row_tile // QUANT_ROW_TILE
    down = group_size * D // (W2_INNER * output_tile)
    down_act = group_size * D // (W2_ACT_INNER * output_act_tile)
    return max(gate, down), max(quant, down_act)


@pl.jit.inline(auto_scope=False)
def _moe_hc_pre(
    x: pl.Tensor[[T, HC_MULT, D], pl.FP32],
    hc_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_scale: pl.Tensor[[3], pl.FP32],
    hc_base: pl.Tensor[[MIX_HC], pl.FP32],
    x_mixed: pl.Tensor[[T, D], pl.BF16],
    post: pl.Tensor[[T, HC_MULT], pl.FP32],
    comb: pl.Tensor[[T, HC_MULT * HC_MULT], pl.FP32],
    num_tokens: pl.Scalar[pl.INT32],
    output_tokens: pl.Scalar[pl.INT32],
    output_capacity: pl.Scalar[pl.INDEX],
):
    # Gate reads up to one full M tile even on an owner with no local rows.
    # HC post can separately request all rows by passing a negative count.
    hc_rows = output_capacity
    if output_tokens >= 0:
        hc_rows = pl.min(output_capacity, pl.cast(output_tokens, pl.INDEX))
    if T > GATE_M_TILE and num_tokens <= GATE_M_TILE and hc_rows <= GATE_M_TILE:
        x_rows = pl.slice(x, [HC_PRE_GATE_ROWS, HC_MULT, D], [0, 0, 0])
        mixed_rows = pl.slice(x_mixed, [HC_PRE_GATE_ROWS, D], [0, 0])
        post_rows = pl.slice(post, [HC_PRE_GATE_ROWS, HC_MULT], [0, 0])
        comb_rows = pl.slice(comb, [HC_PRE_GATE_ROWS, HC_MULT * HC_MULT], [0, 0])
        _hc_pre_impl(x_rows, hc_fn, hc_scale, hc_base, mixed_rows, post_rows, comb_rows,
                     LINEAR_T_TILE=16, COMB_T_TILE=COMB_T_TILE)
    else:
        hc_pre(x, hc_fn, hc_scale, hc_base, x_mixed, post, comb)


@pl.jit.inline(auto_scope=False)
def _shared_prefix_16(
    x_local_i8: pl.Tensor[[T, D], pl.INT8],
    x_local_scale_dq: pl.Tensor[[T, 1], pl.FP32],
    shared_w1: pl.Tensor[[MOE_INTER, D], pl.INT8, pl.NZ],
    shared_w1_scale: pl.Tensor[[MOE_INTER], pl.FP32],
    shared_w3: pl.Tensor[[MOE_INTER, D], pl.INT8, pl.NZ],
    shared_w3_scale: pl.Tensor[[MOE_INTER], pl.FP32],
    shared_w2: pl.Tensor[[D, MOE_INTER], pl.INT8, pl.NZ],
    shared_w2_scale: pl.Tensor[[D], pl.FP32],
    sh: pl.Out[pl.Tensor[[T, D], pl.BF16]],
):
    expert_shared_tile(
        x_local_i8, x_local_scale_dq, shared_w1, shared_w1_scale, shared_w3,
        shared_w3_scale, shared_w2, shared_w2_scale, sh, 16, 16, 1,
    )
    for block in pl.spmd((T - 16) // 8, name_hint="sh_clear_tail"):
        row = 16 + block * 8
        sh[row : row + 8, :] = pl.full([8, D], dtype=pl.BF16, value=0.0)


@pl.jit.incore
def expert_tile_scatter(
    recv_y: pl.Tensor[[SCATTER_T_DYN, D], pl.BF16],
    recv_meta_local: pl.Tensor[[N_RANKS, SCATTER_META_COLS], pl.INT32],
    recv_routes: pl.Tensor[[SCATTER_LOCAL_EXPERTS, RECV_MAX], pl.INT32],
    routed_y_buf: pl.InOut[pld.DistributedTensor[[N_ROUTES, D], pl.BF16]],
    local_e: pl.Scalar[pl.INDEX],
    tile_row: pl.Scalar[pl.INDEX],
    valid_rows: pl.Scalar[pl.INDEX],
):
    """Return one disjoint interval of compact rows to its source ranks."""
    # Target and drafter share this callable in one decode graph. Their padded
    # metadata row widths can differ when only the target has replica slots.
    row_begin = tile_row + pl.tile.get_block_idx() * SCATTER_ROW_TILE
    row_end = pl.min(row_begin + SCATTER_ROW_TILE, tile_row + valid_rows)
    source_begin = pl.cast(0, pl.INDEX)
    for src in pl.range(N_RANKS):
        source_rows = pl.cast(pl.read(recv_meta_local, [src, local_e]), pl.INDEX)
        source_end = source_begin + source_rows
        for compact_row in pl.range(pl.max(row_begin, source_begin), pl.min(row_end, source_end)):
            route = pl.cast(pl.read(recv_routes, [local_e, compact_row]), pl.INDEX)
            pld.tensor.put(
                dst=routed_y_buf, peer=src, src=recv_y,
                dst_offsets=[route, 0], src_offsets=[compact_row - tile_row, 0], shape=[1, D],
            )
        source_begin = source_end
    return routed_y_buf


def make_moe(local_experts: int, *, enable_eplb: bool = False):
    """Specialize decode dispatch and expert storage without changing logical gate width."""
    if not 0 < local_experts <= N_EXPERTS_GLOBAL:
        raise ValueError("Invalid physical expert capacity")
    LOCAL_EXPERTS = local_experts
    LOCAL_META_SLOTS = (LOCAL_EXPERTS + 15) // 16 * 16
    PUSH_GROUPS = max(1, LOCAL_EXPERTS // N_RANKS) if T <= 8 else LOCAL_EXPERTS
    short_shared = _shared_prefix_16 if N_RANKS == 8 and T == 128 else expert_shared
    geometry = make_expert_routed_tile(LOCAL_EXPERTS)
    expert_routed_tile = geometry.tile
    EXPERT_GROUP_TILE = geometry.expert_group_tile
    INTER_K = geometry.inter_k
    D_OUT_TILE = geometry.d_out_tile
    TAIL_INTER_K = geometry.tail_inter_k
    TAIL_D_OUT_TILE = geometry.tail_d_out_tile
    MID_K_TILE = geometry.mid_k_tile
    MID_D_TILE = geometry.mid_d_tile
    MID_AIC, MID_AIV = _expert_group_launch_counts(EXPERT_GROUP_TILE, MID_TILE, MID_D_TILE, MID_D_ACT_TILE)
    FULL_AIC, FULL_AIV = _expert_group_launch_counts(EXPERT_GROUP_TILE, RECV_TILE, D_OUT_TILE, D_OUT_TILE_ACT)
    TAIL_AIC, TAIL_AIV = _expert_group_launch_counts(EXPERT_GROUP_TILE, TAIL_TILE, TAIL_D_OUT_TILE, TAIL_D_OUT_TILE_ACT)
    lookup = make_replica_lookup(logical_experts=N_EXPERTS_GLOBAL, ranks=N_RANKS,
                                 bank_layers=EPLB_LAYERS, single_replica=LOCAL_EXPERTS * N_RANKS == N_EXPERTS_GLOBAL)
    publish_counts = make_load_publisher(local_slots=LOCAL_EXPERTS, bank_layers=EPLB_LAYERS)

    @pl.jit.inline
    def dispatch(
        indices: pl.Tensor[[T, TOPK], pl.INT32],
        x_norm_i8: pl.Tensor[[T, D], pl.INT8],
        x_norm_scale: pl.Tensor[[T, 1], pl.FP32],
        weights: pl.Tensor[[T, TOPK], pl.FP32],
        # compact per-expert outputs consumed by expert_routed_tile / combine
        recv_x_out: pl.Tensor[[LOCAL_EXPERTS, RECV_MAX, D], pl.INT8],
        recv_scale_out: pl.Tensor[[LOCAL_EXPERTS, RECV_MAX], pl.FP32],
        recv_w_out: pl.Tensor[[LOCAL_EXPERTS, RECV_MAX], pl.FP32],
        recv_r_route_out: pl.Tensor[[LOCAL_EXPERTS, RECV_MAX], pl.INT32],
        recv_count_out: pl.Tensor[[LOCAL_EXPERTS, 1], pl.INT32],
        recv_meta_local: pl.Tensor[[N_RANKS, LOCAL_META_SLOTS], pl.INT32],
        gather_ready: pl.Array[LOCAL_EXPERTS * TILES_PER_EXPERT, pl.TASK_ID],
        # windows
        recv_meta: pld.DistributedTensor[[N_RANKS, LOCAL_META_SLOTS], pl.INT32],
        recv_x: pld.DistributedTensor[[LOCAL_EXPERTS * RECV_MAX, D], pl.INT8],
        recv_aux: pld.DistributedTensor[[LOCAL_EXPERTS * RECV_MAX, AUX_PAD], pl.FP32],
        recv_route: pld.DistributedTensor[[LOCAL_EXPERTS * RECV_MAX, IDX_PAD], pl.INT32],
        arrived: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
        data_arrived: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
        num_tokens: pl.Scalar[pl.INT32],
        my_rank: pl.Scalar[pl.INT32],
        mapping: pl.Tensor[[EPLB_BANK_ROWS, N_RANKS], pl.INT32],
        replicas: pl.Tensor[[EPLB_BANK_ROWS], pl.INT32],
        source_rows: pl.Tensor[[T], pl.INT32],
        load: pl.Tensor[[EPLB_LAYERS, LOCAL_META_SLOTS], pl.INT32],
        control: pl.Tensor[[2], pl.INT32],
        layer_id: pl.Scalar[pl.INT32],
        # 1-based MoE call id; `arrived`/`data_arrived` are monotonic so waits use `>= moe_epoch`.
        moe_epoch: pl.Scalar[pl.INT32],
        output_tokens: pl.Scalar[pl.INT32],
        previous_epoch: pl.Array[1, pl.TASK_ID],
    ) -> pl.Scalar[pl.TASK_ID]:
        # Flat 2-D view kept outside the scope so it stays a tensor view, not a tile.
        recv_x_out_flat = pl.reshape(recv_x_out, [LOCAL_EXPERTS * RECV_MAX, D])
        indices_flat = pl.reshape(indices, [1, N_ROUTES])

        # Meta and payload arrivals ride two independent windows: `arrived` and
        # `data_arrived`.

        # Count routes and publish counts. The peer waits are registered separately
        # so they do not occupy a core while waiting for a remote rank.
        with pl.at(
            level=pl.Level.CORE_GROUP,
            name_hint="dispatch_meta_publish",
            deps=[previous_epoch[i] for i in range(1) if NATIVE_SINGLE_REQUEST_HBG or HBG_PROGRAM_CONTEXT_LIMIT > 0],
            allow_early_resolve=True,
        ) as _meta_push_tid:
            active_tokens = pl.cast(num_tokens, pl.INDEX)
            if active_tokens < 0:
                active_tokens = pl.cast(0, pl.INDEX)
            if active_tokens > T:
                active_tokens = pl.cast(T, pl.INDEX)

            # Count how many routes land in each (dst, loc_e) lane (no payload move).
            cursor = pl.array.create(N_RANKS * LOCAL_EXPERTS, pl.INT32)
            for d in pl.range(N_RANKS):
                for e in pl.range(LOCAL_EXPERTS):
                    cursor[d * LOCAL_EXPERTS + e] = 0
            # Route ids ride one UB tile; a per-element pl.read is a GM access.
            indices_tile = pl.tile.load(indices, [0, 0], [T, IDX_PAD], valid_shape=[T, TOPK])
            if enable_eplb:
                epoch = pl.read(control, [0])
                for t in pl.range(active_tokens):
                    valid = pl.read(source_rows, [t]) >= 0
                    for k in pl.range(TOPK):
                        eid = pl.cast(-1, pl.INT32)
                        if valid:
                            logical = pl.tile.read(indices_tile, [t, k])
                            eid = lookup(mapping, replicas, layer_id, logical, t + my_rank * T + k + epoch)
                            cursor[eid] = cursor[eid] + 1
                        pl.tile.write(indices_tile, [t, k], eid)
                for t in pl.range(active_tokens, T):
                    for k in pl.range(TOPK):
                        pl.tile.write(indices_tile, [t, k], pl.cast(-1, pl.INT32))
                pl.tile.store(indices_tile, [0, 0], indices)
            else:
                for t in pl.range(active_tokens):
                    for k in pl.range(TOPK):
                        eid = pl.tile.read(indices_tile, [t, k])
                        # An invalid token row keeps every route at -1; it neither
                        # lands in a receive lane nor may index the cursor.
                        if eid >= 0:
                            cursor[eid] = cursor[eid] + 1

            # One meta row per dst (all LOCAL_EXPERTS counts, zeros included), then bump the
            # per-source arrival counter. AtomicAdd on a monotonic window is
            # order-independent, so a late notify from an earlier epoch cannot clobber it.
            meta_tile = pl.tile.full([1, LOCAL_META_SLOTS], dtype=pl.INT32, value=0)
            for dst in pl.range(N_RANKS):
                for e in pl.range(LOCAL_EXPERTS):
                    pl.tile.write(meta_tile, [0, e], cursor[dst * LOCAL_EXPERTS + e])
                pld.tile.remote_store(meta_tile, target=recv_meta, peer=dst, offsets=[my_rank, 0])
                if dst != my_rank:
                    pld.system.notify(target=arrived, peer=dst, offsets=[my_rank, 0], value=1, op=pld.NotifyOp.AtomicAdd)

        # A deferred waiter must be a registration-only task. It cannot follow the
        # route counting and publication work in the producer task above.
        with pl.at(
            level=pl.Level.CORE_GROUP, name_hint="dispatch_meta_wait",
            deps=[_meta_push_tid for _ in range(1) if NATIVE_SINGLE_REQUEST_HBG or HBG_PROGRAM_CONTEXT_LIMIT > 0],
        ) as _meta_wait_tid:
            for src in pl.range(N_RANKS):
                if src != my_rank:
                    pld.system.defer_wait(signal=arrived, offsets=[src, 0], expected=moe_epoch, cmp=pld.WaitCmp.Ge)

        # Consume metadata only after both the local publish and every peer arrival
        # have completed. Keep _meta_tid as the downstream completion anchor.
        with pl.at(
            level=pl.Level.CORE_GROUP,
            name_hint="dispatch_meta_finalize",
            deps=[_meta_push_tid, _meta_wait_tid],
            allow_early_resolve=True,
        ) as _meta_tid:
            # Cumsum recv_meta over sources -> per-expert receive count, which sizes
            # the routed-expert tile loop.
            for e in pl.range(LOCAL_EXPERTS):
                acc = pl.const(0, pl.INT32)
                for src in pl.range(N_RANKS):
                    count = pl.read(recv_meta, [src, e])
                    pl.write(recv_meta_local, [src, e], count)
                    acc = acc + count
                pl.write(recv_count_out, [e, 0], acc)
            if enable_eplb:
                publish_counts(recv_count_out, load, control, layer_id, 0)

        # Each source contributes PUSH_GROUPS credits to every peer in every epoch.
        # Short decode batches can cover four expert lanes per block after their puts.
        push_groups = pl.const(PUSH_GROUPS, pl.INDEX)
        notify_credits = pl.const(1, pl.INT32)
        if T > 8 and N_RANKS == 8 and PUSH_GROUPS >= 4 and PUSH_GROUPS % 4 == 0:
            if output_tokens >= 0 and num_tokens >= 0 and num_tokens <= 16:
                push_groups = pl.const(PUSH_GROUPS // 4, pl.INDEX)
                notify_credits = pl.const(4, pl.INT32)

        logical_blocks = N_RANKS * push_groups
        push_workers = pl.min(logical_blocks, pl.cast(pl.system.available_aiv_count(), pl.INDEX))
        with pl.spmd(
            push_workers, name_hint="dispatch_push",
            deps=[previous_epoch[i] for i in range(1) if NATIVE_SINGLE_REQUEST_HBG or HBG_PROGRAM_CONTEXT_LIMIT > 0],
            allow_early_resolve=True,
        ) as push_tid:
            active_tokens = pl.cast(num_tokens, pl.INDEX)
            if active_tokens < 0:
                active_tokens = pl.cast(0, pl.INDEX)
            if active_tokens > T:
                active_tokens = pl.cast(T, pl.INDEX)

            # The expert id changes between lanes owned by one worker. The route ids
            # and mixing weights do not, so keep one copy of each tile across lanes.
            flat_ids = pl.tile.load(indices_flat, [0, 0], [1, N_ROUTES])
            weights_tile = pl.tile.load(weights, [0, 0], [T, AUX_PAD], valid_shape=[T, TOPK])
            for push_block in pl.range(pl.tile.get_block_idx(), logical_blocks, pl.tile.get_block_num()):
                dst = push_block // push_groups
                push_group = push_block - dst * push_groups
                for loc_e in pl.range(push_group, LOCAL_EXPERTS, push_groups):
                    e_lane_base = loc_e * RECV_MAX + my_rank * MAX_PER_SRC

                    target_eid = pl.cast(dst * LOCAL_EXPERTS + loc_e, pl.INT32)
                    matches = pl.tile.cmps(flat_ids, target_eid, cmp_type=0)
                    # Packed predicate bytes; only their low eight bits are consumed.
                    signed_matches = pl.tile.reinterpret_view(matches, pl.INT8)
                    routes_tile = pl.tile.full([1, MAX_PER_SRC], dtype=pl.INT32, value=0)
                    route_count = pl.const(0, pl.INDEX)
                    active_routes = active_tokens * TOPK
                    for byte_id in pl.range((active_routes + 7) // 8):
                        bits = pl.cast(pl.tile.read(signed_matches, [0, byte_id]), pl.INT32)
                        if bits != 0:
                            for bit in pl.unroll(8):
                                flat_route = byte_id * 8 + bit
                                if flat_route < active_routes:
                                    if (bits & (1 << bit)) != 0:
                                        pl.tile.write(routes_tile, [0, route_count], pl.cast(flat_route, pl.INT32))
                                        route_count = route_count + 1
                    for slot_base in pl.range(0, route_count, PUSH_ROW_TILE):
                        valid_rows = pl.min(route_count - slot_base, PUSH_ROW_TILE)
                        payload = pl.tile.create([PUSH_ROW_TILE, D], dtype=pl.INT8)
                        aux_lane = pl.tile.full([PUSH_ROW_TILE, AUX_PAD], dtype=pl.FP32, value=0.0)
                        route_lane = pl.tile.full([PUSH_ROW_TILE, IDX_PAD], dtype=pl.INT32, value=0)
                        for lane in pl.range(valid_rows):
                            route_id = pl.tile.read(routes_tile, [0, slot_base + lane])
                            t = route_id // TOPK
                            k = route_id - t * TOPK
                            payload = pl.tile.gather_row(payload, x_norm_i8, [lane, 0], [t, 0], [1, D])
                            scale = pl.read(x_norm_scale, [t, 0])
                            weight = pl.tile.read(weights_tile, [t, k])
                            pl.tile.write(aux_lane, [lane, AUX_SCALE], scale)
                            pl.tile.write(aux_lane, [lane, AUX_W], weight)
                            pl.tile.write(route_lane, [lane, 0], route_id)
                        payload = pl.set_validshape(payload, valid_rows, D)
                        aux_lane = pl.set_validshape(aux_lane, valid_rows, AUX_PAD)
                        route_lane = pl.set_validshape(route_lane, valid_rows, IDX_PAD)
                        row = e_lane_base + slot_base
                        pld.tile.remote_store(payload, target=recv_x, peer=dst, offsets=[row, 0])
                        pld.tile.remote_store(aux_lane, target=recv_aux, peer=dst, offsets=[row, 0])
                        pld.tile.remote_store(route_lane, target=recv_route, peer=dst, offsets=[row, 0])

                # Notify each remote destination only after this group's payload, aux and route puts.
                # The aux and route stores are non-draining; a local PIPE_ALL is not a remote fence (PTOAS#872).
                if dst != my_rank:
                    pld.system.notify(target=data_arrived, peer=dst, offsets=[my_rank, 0], value=notify_credits, op=pld.NotifyOp.AtomicAdd)

        with pl.at(level=pl.Level.CORE_GROUP, name_hint="dispatch_wait", deps=[push_tid]) as _wait_tid:
            for src in pl.range(N_RANKS):
                if src != my_rank:
                    pld.system.defer_wait(
                        signal=data_arrived,
                        offsets=[src, 0],
                        expected=pl.cast(moe_epoch * PUSH_GROUPS, pl.INT32),
                        cmp=pld.WaitCmp.Ge,
                    )

        if T <= 8 or NATIVE_SINGLE_REQUEST_HBG or HBG_PROGRAM_CONTEXT_LIMIT > 0:
            # Compact source-major payloads into disjoint expert slices.
            gather_workers = pl.min(LOCAL_EXPERTS, pl.system.available_aiv_count())
            with pl.spmd(
                gather_workers,
                name_hint="dispatch_gather",
                deps=[_wait_tid, _meta_tid],
                allow_early_resolve=False,
            ) as gather_tid:
                worker = pl.tile.get_block_idx()
                for e in pl.range(worker, LOCAL_EXPERTS, pl.tile.get_block_num()):
                    e_base_row = e * RECV_MAX
                    source_begin = pl.cast(0, pl.INDEX)
                    for src in pl.range(N_RANKS):
                        n = pl.cast(pl.read(recv_meta_local, [src, e]), pl.INDEX)
                        src_base_row = e_base_row + src * MAX_PER_SRC
                        for slot in pl.range(n):
                            in_row = src_base_row + slot
                            out_col = source_begin + slot
                            out_row = e_base_row + out_col
                            recv_x_out_flat[out_row : out_row + 1, :] = recv_x[in_row : in_row + 1, :]
                            pl.write(recv_scale_out, [e, out_col], pl.read(recv_aux, [in_row, AUX_SCALE]))
                            pl.write(recv_w_out, [e, out_col], pl.read(recv_aux, [in_row, AUX_W]))
                            pl.write(recv_r_route_out, [e, out_col], pl.read(recv_route, [in_row, 0]))
                        source_begin = source_begin + n
            gather_done = gather_tid
            for ready_slot in pl.range(LOCAL_EXPERTS * TILES_PER_EXPERT):
                gather_ready[ready_slot] = gather_tid

        else:
            # Gather lanes into the compact per-expert buffers: one task per expert
            # receive tile. deps on _wait_tid for the incoming payload; this rank's own
            # dst == my_rank puts are already ordered by the local RAW edges on
            # recv_x / recv_aux / recv_route. deps on _meta_tid for recv_meta_local, which is
            # manual_dep and so has no auto edge from the cumsum.
            # Scalar metadata stores need whole 64-byte lines per task: RECV_MAX and
            # RECV_TILE are both multiples of 16 FP32/INT32 elements, so an expert row
            # starts on a line and every tile boundary lands on one.
            gather_tids = pl.array.create(LOCAL_EXPERTS, pl.TASK_ID)
            for e in pl.parallel(LOCAL_EXPERTS):
                gather_tile_tids = pl.array.create(TILES_PER_EXPERT, pl.TASK_ID)
                expert_rows = pl.cast(pl.read(recv_count_out, [e, 0]), pl.INDEX)
                expert_tiles = (expert_rows + RECV_TILE - 1) // RECV_TILE
                for tile in pl.parallel(expert_tiles):
                    tile_row = tile * RECV_TILE
                    tile_end = pl.min(tile_row + RECV_TILE, expert_rows)
                    tile_base = e * RECV_MAX + tile_row
                    recv_x_tile = recv_x_out_flat[tile_base : tile_base + RECV_TILE, :]
                    recv_scale_tile = recv_scale_out[e : e + 1, tile_row : tile_row + RECV_TILE]
                    recv_w_tile = recv_w_out[e : e + 1, tile_row : tile_row + RECV_TILE]
                    recv_route_tile = recv_r_route_out[e : e + 1, tile_row : tile_row + RECV_TILE]
                    with pl.at(
                        level=pl.Level.CORE_GROUP,
                        name_hint="dispatch_gather",
                        deps=[_wait_tid, _meta_tid],
                        # Keep the routed expert tasks off the cores until this gather retires.
                        allow_early_resolve=False,
                    ) as gather_tile_tid:
                        e_base_row = e * RECV_MAX
                        source_begin = pl.cast(0, pl.INDEX)
                        for src in pl.range(N_RANKS):
                            n = pl.cast(pl.read(recv_meta_local, [src, e]), pl.INDEX)
                            source_end = source_begin + n
                            src_base_row = e_base_row + src * MAX_PER_SRC
                            gather_begin = pl.max(tile_row, source_begin)
                            gather_end = pl.min(tile_end, source_end)
                            for out_col in pl.range(gather_begin, gather_end):
                                in_row = src_base_row + (out_col - source_begin)
                                tile_col = out_col - tile_row
                                recv_x_tile[tile_col : tile_col + 1, :] = recv_x[in_row : in_row + 1, :]
                                pl.write(recv_scale_tile, [0, tile_col], pl.read(recv_aux, [in_row, AUX_SCALE]))
                                pl.write(recv_w_tile, [0, tile_col], pl.read(recv_aux, [in_row, AUX_W]))
                                pl.write(recv_route_tile, [0, tile_col], pl.read(recv_route, [in_row, 0]))
                            source_begin = source_end
                    gather_ready[e * TILES_PER_EXPERT + tile] = gather_tile_tid
                    gather_tile_tids[tile] = gather_tile_tid
                gather_tids[e] = pl.system.task_dummy(deps=[gather_tile_tids])

            _gather_tid = pl.system.task_dummy(deps=[gather_tids[e] for e in range(LOCAL_EXPERTS)])
            gather_done = _gather_tid

        return gather_done


    @pl.jit.inline(auto_scope=False)
    def scatter_expert_tile(
        recv_y: pl.Tensor,
        recv_meta_local: pl.Tensor[[N_RANKS, LOCAL_META_SLOTS], pl.INT32],
        recv_routes: pl.Tensor[[LOCAL_EXPERTS, RECV_MAX], pl.INT32],
        routed_y_buf: pld.DistributedTensor[[N_ROUTES, D], pl.BF16],
        local_e: pl.Scalar[pl.INDEX],
        tile_row: pl.Scalar[pl.INDEX],
        valid_rows: pl.Scalar[pl.INDEX],
        ready: pl.Scalar[pl.TASK_ID],
    ) -> pl.Scalar[pl.TASK_ID]:
        """Submit one scatter grid after the producer of this expert tile."""
        row_blocks = pl.max(1, (valid_rows + SCATTER_ROW_TILE - 1) // SCATTER_ROW_TILE)
        # Materialize the callee for explicit SPMD submission.
        if False:
            expert_tile_scatter(recv_y, recv_meta_local, recv_routes, routed_y_buf, local_e, tile_row, valid_rows)
        # Each route has a unique output row. Combine waits for every scatter grid.
        _, scatter_tid = pl.spmd_submit(
            self.expert_tile_scatter,  # noqa: F821 - materialized by @pl.jit
            recv_y, recv_meta_local, recv_routes, pl.no_dep(routed_y_buf), local_e, tile_row, valid_rows,
            core_num=row_blocks, deps=[ready],
        )
        return scatter_tid


    @pl.jit.inline(auto_scope=False)
    def _moe_tile(
        x_mixed: pl.Tensor[[T, D], pl.BF16],
        norm_w: pl.Tensor[[D], pl.BF16],
        gate_w: pl.Tensor[[N_EXPERTS_GLOBAL, D], pl.FP32],
        gate_bias: pl.Tensor[[N_EXPERTS_GLOBAL], pl.FP32],
        tid2eid: pl.Tensor[[VOCAB, TOPK], pl.INT32],
        input_ids: pl.Tensor[[T], pl.INT64],
        routed_w1: pl.Tensor[[LOCAL_EXPERTS, MOE_INTER, D], pl.INT8, pl.NZ],
        routed_w1_scale: pl.Tensor[[LOCAL_EXPERTS, MOE_INTER], pl.FP32],
        routed_w3: pl.Tensor[[LOCAL_EXPERTS, MOE_INTER, D], pl.INT8, pl.NZ],
        routed_w3_scale: pl.Tensor[[LOCAL_EXPERTS, MOE_INTER], pl.FP32],
        routed_w2: pl.Tensor[[LOCAL_EXPERTS, D, MOE_INTER], pl.INT8, pl.NZ],
        routed_w2_scale: pl.Tensor[[LOCAL_EXPERTS, D], pl.FP32],
        shared_w1: pl.Tensor[[MOE_INTER, D], pl.INT8, pl.NZ],
        shared_w1_scale: pl.Tensor[[MOE_INTER], pl.FP32],
        shared_w3: pl.Tensor[[MOE_INTER, D], pl.INT8, pl.NZ],
        shared_w3_scale: pl.Tensor[[MOE_INTER], pl.FP32],
        shared_w2: pl.Tensor[[D, MOE_INTER], pl.INT8, pl.NZ],
        shared_w2_scale: pl.Tensor[[D], pl.FP32],
        ffn_out: pl.Tensor[[T, D], pl.BF16],
        recv_meta: pld.DistributedTensor[[N_RANKS, LOCAL_META_SLOTS], pl.INT32],
        recv_x: pld.DistributedTensor[[LOCAL_EXPERTS * RECV_MAX, D], pl.INT8],
        recv_aux: pld.DistributedTensor[[LOCAL_EXPERTS * RECV_MAX, AUX_PAD], pl.FP32],
        recv_route: pld.DistributedTensor[[LOCAL_EXPERTS * RECV_MAX, IDX_PAD], pl.INT32],
        arrived: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
        data_arrived: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
        routed_y_buf: pld.DistributedTensor[[N_ROUTES, D], pl.BF16],
        combine_arrived: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
        eplb_mapping: pl.Tensor[[EPLB_BANK_ROWS, N_RANKS], pl.INT32],
        eplb_replicas: pl.Tensor[[EPLB_BANK_ROWS], pl.INT32],
        eplb_source_rows: pl.Tensor[[T], pl.INT32],
        eplb_load: pl.Tensor[[EPLB_LAYERS, LOCAL_META_SLOTS], pl.INT32],
        eplb_control: pl.Tensor[[2], pl.INT32],
        layer_id: pl.Scalar[pl.INT32],
        num_tokens: pl.Scalar[pl.INT32],
        my_rank: pl.Scalar[pl.INT32],
        moe_epoch: pl.Scalar[pl.INT32],
        output_tokens: pl.Scalar[pl.INT32],
        previous_epoch: pl.Array[1, pl.TASK_ID],
        global_token_bound: pl.Scalar[pl.INT32],
    ) -> pl.Scalar[pl.TASK_ID]:
        """Run one fixed-capacity gate, expert dispatch, and combine tile."""
        x_norm_i8 = pl.create_tensor([T, D], dtype=pl.INT8)
        x_norm_scale = pl.create_tensor([T, 1], dtype=pl.FP32, manual_dep=True)
        indices = pl.create_tensor([T, TOPK], dtype=pl.INT32)
        weights = pl.create_tensor([T, TOPK], dtype=pl.FP32)
        gate(
            x_mixed, norm_w, gate_w, gate_bias,
            layer_id, num_tokens, tid2eid, input_ids,
            x_norm_i8, x_norm_scale, indices, weights,
        )

        shared_out = pl.create_tensor([T, D], dtype=pl.BF16)
        # A small target batch uses one 16-row cube tile. The combine kernel
        # copies the inactive part of the shared output before HC post clears it.
        if N_RANKS == 8 and T == 128 and output_tokens == num_tokens and num_tokens >= 0 and num_tokens <= 16:
            short_shared(
                x_norm_i8, x_norm_scale, shared_w1, shared_w1_scale, shared_w3, shared_w3_scale,
                shared_w2, shared_w2_scale, shared_out,
            )
        else:
            expert_shared(
                x_norm_i8, x_norm_scale, shared_w1, shared_w1_scale, shared_w3, shared_w3_scale,
                shared_w2, shared_w2_scale, shared_out,
            )

        recv_x_out = pl.create_tensor([LOCAL_EXPERTS, RECV_MAX, D], dtype=pl.INT8)
        recv_scale_out = pl.create_tensor([LOCAL_EXPERTS, RECV_MAX], dtype=pl.FP32, manual_dep=True)
        recv_w_out = pl.create_tensor([LOCAL_EXPERTS, RECV_MAX], dtype=pl.FP32, manual_dep=True)
        recv_r_route_out = pl.create_tensor([LOCAL_EXPERTS, RECV_MAX], dtype=pl.INT32, manual_dep=True)
        recv_count_out = pl.create_tensor([LOCAL_EXPERTS, 1], dtype=pl.INT32)
        recv_meta_local = pl.create_tensor([N_RANKS, LOCAL_META_SLOTS], dtype=pl.INT32, manual_dep=True)
        gather_ready = pl.array.create(LOCAL_EXPERTS * TILES_PER_EXPERT, pl.TASK_ID)
        dispatch_done = dispatch(
            indices, x_norm_i8, x_norm_scale, weights,
            recv_x_out, recv_scale_out, recv_w_out, recv_r_route_out, recv_count_out, recv_meta_local,
            gather_ready,
            recv_meta, recv_x, recv_aux, recv_route, arrived, data_arrived,
            num_tokens, my_rank,
            eplb_mapping, eplb_replicas, eplb_source_rows, eplb_load, eplb_control, layer_id,
            moe_epoch, output_tokens, previous_epoch,
        )

        aic_count = pl.system.available_cluster_count()
        aiv_count = pl.system.available_aiv_count()
        expert_completion_tids = pl.array.create(LOCAL_EXPERTS, pl.TASK_ID)
        for group_start in pl.parallel(0, LOCAL_EXPERTS, EXPERT_GROUP_TILE):
            min_scheduled_rows = pl.cast(RECV_MAX, pl.INDEX)
            max_scheduled_rows = pl.cast(0, pl.INDEX)
            if NATIVE_SINGLE_REQUEST_HBG:
                min_scheduled_rows = pl.cast(0, pl.INDEX)
                if output_tokens >= 0:
                    # One live request contributes eight target rows. Score Top-K
                    # selects distinct experts; a hash table may repeat an expert.
                    max_scheduled_rows = pl.min(RECV_MAX, DECODE_SEQ * TOPK)
                    if layer_id >= N_HASH_LAYERS:
                        max_scheduled_rows = pl.min(RECV_MAX, DECODE_SEQ)
                    min_scheduled_rows = max_scheduled_rows
            elif HBG_PROGRAM_CONTEXT_LIMIT > 0:
                # Hash routing can repeat an expert. Score Top-K chooses distinct
                # experts per token when logical and physical expert IDs coincide.
                max_scheduled_rows = pl.min(RECV_MAX, pl.cast(global_token_bound, pl.INDEX) * TOPK)
                if not enable_eplb and layer_id >= N_HASH_LAYERS:
                    max_scheduled_rows = pl.min(RECV_MAX, pl.cast(global_token_bound, pl.INDEX))
                # All experts can use the same padded tile. Device-side counts
                # mask activation and scatter for sparse and empty experts.
                min_scheduled_rows = max_scheduled_rows
            else:
                for member in pl.range(EXPERT_GROUP_TILE):
                    count = pl.cast(pl.read(recv_count_out, [group_start + member, 0]), pl.INDEX)
                    min_scheduled_rows = pl.min(min_scheduled_rows, count)
                    max_scheduled_rows = pl.max(max_scheduled_rows, count)
            if (
                RECV_TILE == 64 and min_scheduled_rows > TAIL_TILE and max_scheduled_rows <= MID_TILE
                and MID_AIC <= aic_count and MID_AIV <= aiv_count
            ):
                group_inputs_ready = pl.system.task_dummy(
                    deps=[gather_ready[(group_start + g) * TILES_PER_EXPERT] for g in range(EXPERT_GROUP_TILE)],
                )
                grouped_y_mid = pl.create_tensor([EXPERT_GROUP_TILE * MID_TILE, D], dtype=pl.BF16)
                group_ready = expert_routed_tile(
                    recv_x_out, recv_scale_out, recv_w_out,
                    routed_w1, routed_w1_scale, routed_w3, routed_w3_scale, routed_w2, routed_w2_scale,
                    recv_count_out, grouped_y_mid,
                    group_start, 0, max_scheduled_rows, group_inputs_ready,
                    MID_TILE, MID_K_TILE, MID_D_TILE, MID_D_ACT_TILE, EXPERT_GROUP_TILE, MID_TILE,
                )
                for member in pl.parallel(EXPERT_GROUP_TILE):
                    group_expert = group_start + member
                    out_row = member * MID_TILE
                    recv_y_member_mid = grouped_y_mid[out_row : out_row + MID_TILE, :]
                    expert_completion_tids[group_expert] = scatter_expert_tile(
                        recv_y_member_mid, recv_meta_local, recv_r_route_out, routed_y_buf,
                        group_expert, 0, max_scheduled_rows, group_ready,
                    )
            elif min_scheduled_rows > MID_TILE and max_scheduled_rows <= RECV_TILE and FULL_AIC <= aic_count and FULL_AIV <= aiv_count:
                group_inputs_ready = pl.system.task_dummy(
                    deps=[gather_ready[(group_start + g) * TILES_PER_EXPERT] for g in range(EXPERT_GROUP_TILE)],
                )
                grouped_y = pl.create_tensor([EXPERT_GROUP_TILE * RECV_TILE, D], dtype=pl.BF16)
                group_ready = expert_routed_tile(
                    recv_x_out, recv_scale_out, recv_w_out,
                    routed_w1, routed_w1_scale, routed_w3, routed_w3_scale, routed_w2, routed_w2_scale,
                    recv_count_out, grouped_y,
                    group_start, 0, max_scheduled_rows, group_inputs_ready,
                    RECV_TILE, INTER_K, D_OUT_TILE, D_OUT_TILE_ACT, EXPERT_GROUP_TILE, RECV_TILE,
                )
                for member in pl.parallel(EXPERT_GROUP_TILE):
                    group_expert = group_start + member
                    out_row = member * RECV_TILE
                    recv_y_member = grouped_y[out_row : out_row + RECV_TILE, :]
                    expert_completion_tids[group_expert] = scatter_expert_tile(
                        recv_y_member, recv_meta_local, recv_r_route_out, routed_y_buf,
                        group_expert, 0, max_scheduled_rows, group_ready,
                    )
            elif min_scheduled_rows > 0 and max_scheduled_rows <= TAIL_TILE and TAIL_AIC <= aic_count and TAIL_AIV <= aiv_count:
                group_inputs_ready = pl.system.task_dummy(
                    deps=[gather_ready[(group_start + g) * TILES_PER_EXPERT] for g in range(EXPERT_GROUP_TILE)],
                )
                grouped_y_tail = pl.create_tensor([EXPERT_GROUP_TILE * TAIL_TILE, D], dtype=pl.BF16)
                group_ready = expert_routed_tile(
                    recv_x_out, recv_scale_out, recv_w_out,
                    routed_w1, routed_w1_scale, routed_w3, routed_w3_scale, routed_w2, routed_w2_scale,
                    recv_count_out, grouped_y_tail,
                    group_start, 0, max_scheduled_rows, group_inputs_ready,
                    TAIL_TILE, TAIL_INTER_K, TAIL_D_OUT_TILE, TAIL_D_OUT_TILE_ACT, EXPERT_GROUP_TILE, TAIL_TILE,
                )
                for member in pl.parallel(EXPERT_GROUP_TILE):
                    group_expert = group_start + member
                    out_row = member * TAIL_TILE
                    recv_y_member_tail = grouped_y_tail[out_row : out_row + TAIL_TILE, :]
                    expert_completion_tids[group_expert] = scatter_expert_tile(
                        recv_y_member_tail, recv_meta_local, recv_r_route_out, routed_y_buf,
                        group_expert, 0, max_scheduled_rows, group_ready,
                    )
            else:
                for local_e in pl.parallel(group_start, group_start + EXPERT_GROUP_TILE):
                    tile_completion_tids = pl.array.create(TILES_PER_EXPERT, pl.TASK_ID)
                    # The device masks scheduled rows against each expert's actual receive count.
                    expert_rows = pl.cast(RECV_MAX, pl.INDEX)
                    if (NATIVE_SINGLE_REQUEST_HBG and output_tokens >= 0) or HBG_PROGRAM_CONTEXT_LIMIT > 0:
                        expert_rows = max_scheduled_rows
                    if not NATIVE_SINGLE_REQUEST_HBG and HBG_PROGRAM_CONTEXT_LIMIT == 0:
                        expert_rows = pl.cast(pl.read(recv_count_out, [local_e, 0]), pl.INDEX)
                    expert_tiles = (expert_rows + RECV_TILE - 1) // RECV_TILE
                    for tile in pl.parallel(expert_tiles):
                        tile_row = tile * RECV_TILE
                        valid_rows = pl.min(RECV_TILE, expert_rows - tile_row)
                        tile_inputs_ready = gather_ready[local_e * TILES_PER_EXPERT + tile]
                        if N_RANKS == 8 and T == 128 and output_tokens >= 0 and valid_rows <= 16:
                            recv_y_small = pl.create_tensor([16, D], dtype=pl.BF16)
                            small_ready = expert_routed_tile(
                                recv_x_out, recv_scale_out, recv_w_out,
                                routed_w1, routed_w1_scale, routed_w3, routed_w3_scale, routed_w2, routed_w2_scale,
                                recv_count_out, recv_y_small,
                                local_e, tile_row, valid_rows, tile_inputs_ready,
                                16, TAIL_INTER_K, TAIL_D_OUT_TILE, TAIL_D_OUT_TILE_ACT, 1, 16,
                            )
                            tile_completion_tids[tile] = scatter_expert_tile(
                                recv_y_small, recv_meta_local, recv_r_route_out, routed_y_buf,
                                local_e, tile_row, valid_rows, small_ready,
                            )
                        elif RECV_TILE == 64 and valid_rows > TAIL_TILE and valid_rows <= MID_TILE:
                            recv_y_mid = pl.create_tensor([MID_TILE, D], dtype=pl.BF16)
                            mid_ready = expert_routed_tile(
                                recv_x_out, recv_scale_out, recv_w_out,
                                routed_w1, routed_w1_scale, routed_w3, routed_w3_scale, routed_w2, routed_w2_scale,
                                recv_count_out, recv_y_mid,
                                local_e, tile_row, valid_rows, tile_inputs_ready,
                                MID_TILE, MID_K_TILE, MID_D_TILE, MID_D_ACT_TILE, 1, MID_TILE,
                            )
                            tile_completion_tids[tile] = scatter_expert_tile(
                                recv_y_mid, recv_meta_local, recv_r_route_out, routed_y_buf,
                                local_e, tile_row, valid_rows, mid_ready,
                            )
                        elif valid_rows > TAIL_TILE or RECV_TILE <= TAIL_TILE:
                            recv_y_tile = pl.create_tensor([RECV_TILE, D], dtype=pl.BF16)
                            tile_ready = expert_routed_tile(
                                recv_x_out, recv_scale_out, recv_w_out,
                                routed_w1, routed_w1_scale, routed_w3, routed_w3_scale, routed_w2, routed_w2_scale,
                                recv_count_out, recv_y_tile,
                                local_e, tile_row, valid_rows, tile_inputs_ready,
                                RECV_TILE, INTER_K, D_OUT_TILE, D_OUT_TILE_ACT, 1, RECV_TILE,
                            )
                            tile_completion_tids[tile] = scatter_expert_tile(
                                recv_y_tile, recv_meta_local, recv_r_route_out, routed_y_buf,
                                local_e, tile_row, valid_rows, tile_ready,
                            )
                        else:
                            recv_y_tail = pl.create_tensor([TAIL_TILE, D], dtype=pl.BF16)
                            tail_ready = expert_routed_tile(
                                recv_x_out, recv_scale_out, recv_w_out,
                                routed_w1, routed_w1_scale, routed_w3, routed_w3_scale, routed_w2, routed_w2_scale,
                                recv_count_out, recv_y_tail,
                                local_e, tile_row, valid_rows, tile_inputs_ready,
                                TAIL_TILE, TAIL_INTER_K, TAIL_D_OUT_TILE, TAIL_D_OUT_TILE_ACT, 1, TAIL_TILE,
                            )
                            tile_completion_tids[tile] = scatter_expert_tile(
                                recv_y_tail, recv_meta_local, recv_r_route_out, routed_y_buf,
                                local_e, tile_row, valid_rows, tail_ready,
                            )
                    expert_tiles_done = pl.system.task_dummy(deps=[tile_completion_tids])
                    expert_completion_tids[local_e] = expert_tiles_done

        scatters_done = pl.system.task_dummy(deps=[expert_completion_tids[local_e] for local_e in range(LOCAL_EXPERTS)])
        scatter_done = pl.system.task_dummy(deps=[scatters_done, dispatch_done])

        completion_tid = combine(
            shared_out, ffn_out,
            routed_y_buf, indices, combine_arrived, scatter_done,
            num_tokens, my_rank, moe_epoch,
        )
        return completion_tid


    @pl.jit.inline(auto_scope=False)
    def moe(
        # model inputs
        x_hc: pl.Tensor[[T, HC_MULT, D], pl.FP32],
        hc_ffn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
        hc_ffn_scale: pl.Tensor[[3], pl.FP32],
        hc_ffn_base: pl.Tensor[[MIX_HC], pl.FP32],
        norm_w: pl.Tensor[[D], pl.BF16],
        gate_w: pl.Tensor[[N_EXPERTS_GLOBAL, D], pl.FP32],
        gate_bias: pl.Tensor[[N_EXPERTS_GLOBAL], pl.FP32],
        tid2eid: pl.Tensor[[VOCAB, TOPK], pl.INT32],
        input_ids: pl.Tensor[[T], pl.INT64],
        routed_w1: pl.Tensor[[LOCAL_EXPERTS, MOE_INTER, D], pl.INT8, pl.NZ],
        routed_w1_scale: pl.Tensor[[LOCAL_EXPERTS, MOE_INTER], pl.FP32],
        routed_w3: pl.Tensor[[LOCAL_EXPERTS, MOE_INTER, D], pl.INT8, pl.NZ],
        routed_w3_scale: pl.Tensor[[LOCAL_EXPERTS, MOE_INTER], pl.FP32],
        routed_w2: pl.Tensor[[LOCAL_EXPERTS, D, MOE_INTER], pl.INT8, pl.NZ],
        routed_w2_scale: pl.Tensor[[LOCAL_EXPERTS, D], pl.FP32],
        shared_w1: pl.Tensor[[MOE_INTER, D], pl.INT8, pl.NZ],
        shared_w1_scale: pl.Tensor[[MOE_INTER], pl.FP32],
        shared_w3: pl.Tensor[[MOE_INTER, D], pl.INT8, pl.NZ],
        shared_w3_scale: pl.Tensor[[MOE_INTER], pl.FP32],
        shared_w2: pl.Tensor[[D, MOE_INTER], pl.INT8, pl.NZ],
        shared_w2_scale: pl.Tensor[[D], pl.FP32],
        # final output
        x_next: pl.Tensor[[OUT_T_DYN, HC_MULT, D], pl.FP32],
        # windows
        recv_meta: pld.DistributedTensor[[N_RANKS, LOCAL_META_SLOTS], pl.INT32],
        recv_x: pld.DistributedTensor[[LOCAL_EXPERTS * RECV_MAX, D], pl.INT8],
        recv_aux: pld.DistributedTensor[[LOCAL_EXPERTS * RECV_MAX, AUX_PAD], pl.FP32],
        recv_route: pld.DistributedTensor[[LOCAL_EXPERTS * RECV_MAX, IDX_PAD], pl.INT32],
        arrived: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
        data_arrived: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
        routed_y_buf: pld.DistributedTensor[[N_ROUTES, D], pl.BF16],
        combine_arrived: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
        eplb_mapping: pl.Tensor[[EPLB_BANK_ROWS, N_RANKS], pl.INT32],
        eplb_replicas: pl.Tensor[[EPLB_BANK_ROWS], pl.INT32],
        eplb_source_rows: pl.Tensor[[T], pl.INT32],
        eplb_load: pl.Tensor[[EPLB_LAYERS, LOCAL_META_SLOTS], pl.INT32],
        eplb_control: pl.Tensor[[2], pl.INT32],
        # scalars last: runtime TaskArgs forbids a tensor arg after a scalar arg.
        layer_id: pl.Scalar[pl.INT32],
        num_tokens: pl.Scalar[pl.INT32],
        my_rank: pl.Scalar[pl.INT32],
        # 1-based MoE call id for the shared flag windows (distinct from layer_id).
        moe_epoch: pl.Scalar[pl.INT32],
        output_tokens: pl.Scalar[pl.INT32],
        previous_epoch: pl.Array[1, pl.TASK_ID],
        global_token_bound: pl.Scalar[pl.INT32],
    ):
        """Write a cropped HC output, zeroing inactive rows unless output_tokens is negative."""
        # Non-output intermediates allocate locally, in their producer's scope.
        x_mixed = pl.create_tensor([T, D], dtype=pl.BF16)
        post_ffn = pl.create_tensor([T, HC_MULT], dtype=pl.FP32, manual_dep=True)
        comb_ffn = pl.create_tensor([T, HC_MULT * HC_MULT], dtype=pl.FP32)
        _moe_hc_pre(x_hc, hc_ffn_fn, hc_ffn_scale, hc_ffn_base, x_mixed, post_ffn, comb_ffn,
                    num_tokens, output_tokens, pl.tensor.dim(x_next, 0))

        ffn_out = pl.create_tensor([T, D], dtype=pl.BF16)
        with pl.scope():
            completion = _moe_tile(
                x_mixed,
                norm_w, gate_w, gate_bias, tid2eid, input_ids,
                routed_w1, routed_w1_scale, routed_w3, routed_w3_scale,
                routed_w2, routed_w2_scale,
                shared_w1, shared_w1_scale, shared_w3, shared_w3_scale,
                shared_w2, shared_w2_scale,
                ffn_out,
                recv_meta, recv_x, recv_aux, recv_route,
                arrived, data_arrived, routed_y_buf, combine_arrived,
                eplb_mapping, eplb_replicas, eplb_source_rows, eplb_load, eplb_control,
                layer_id, num_tokens, my_rank, moe_epoch, output_tokens, previous_epoch, global_token_bound,
            )
            if NATIVE_SINGLE_REQUEST_HBG or HBG_PROGRAM_CONTEXT_LIMIT > 0:
                previous_epoch[0] = completion
            hc_post(ffn_out, x_hc, post_ffn, comb_ffn, x_next, output_tokens, T_TILE=8)



    return moe


moe = make_moe(N_LOCAL, enable_eplb=EPLB_ENABLED)

# Standalone fixture shape is fixed before the JIT signatures are defined.
MOE_ROUNDS = 2
if __name__ == "__main__":
    import argparse

    round_parser = argparse.ArgumentParser(add_help=False)
    round_parser.add_argument("--rounds", type=int, choices=(1, 2), default=MOE_ROUNDS,
                              help="MoE calls per dispatch (default: 2 with signal retirement validation). "
                                   "Use the same value for compilation and replay.")
    round_args, _ = round_parser.parse_known_args()
    MOE_ROUNDS = round_args.rounds
CHECK_MOE_RETIREMENT = MOE_ROUNDS == 2


@pl.jit
def moe_test(
    # model inputs
    x_hc: pl.Tensor[[T, HC_MULT, D], pl.FP32],
    hc_ffn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[3], pl.FP32],
    hc_ffn_base: pl.Tensor[[MIX_HC], pl.FP32],
    norm_w: pl.Tensor[[D], pl.BF16],
    gate_w: pl.Tensor[[N_EXPERTS_GLOBAL, D], pl.FP32],
    gate_bias: pl.Tensor[[N_EXPERTS_GLOBAL], pl.FP32],
    tid2eid: pl.Tensor[[VOCAB, TOPK], pl.INT32],
    input_ids: pl.Tensor[[T], pl.INT64],
    routed_w1: pl.Tensor[[N_LOCAL, MOE_INTER, D], pl.INT8, pl.NZ],
    routed_w1_scale: pl.Tensor[[N_LOCAL, MOE_INTER], pl.FP32],
    routed_w3: pl.Tensor[[N_LOCAL, MOE_INTER, D], pl.INT8, pl.NZ],
    routed_w3_scale: pl.Tensor[[N_LOCAL, MOE_INTER], pl.FP32],
    routed_w2: pl.Tensor[[N_LOCAL, D, MOE_INTER], pl.INT8, pl.NZ],
    routed_w2_scale: pl.Tensor[[N_LOCAL, D], pl.FP32],
    shared_w1: pl.Tensor[[MOE_INTER, D], pl.INT8, pl.NZ],
    shared_w1_scale: pl.Tensor[[MOE_INTER], pl.FP32],
    shared_w3: pl.Tensor[[MOE_INTER, D], pl.INT8, pl.NZ],
    shared_w3_scale: pl.Tensor[[MOE_INTER], pl.FP32],
    shared_w2: pl.Tensor[[D, MOE_INTER], pl.INT8, pl.NZ],
    shared_w2_scale: pl.Tensor[[D], pl.FP32],
    # EPLB placement: per-rank placement table, replica counts, load history,
    # and [route epoch, publish-enable] control.
    eplb_mapping: pl.Tensor[[EPLB_BANK_ROWS, N_RANKS], pl.INT32],
    eplb_replicas: pl.Tensor[[EPLB_BANK_ROWS], pl.INT32],
    eplb_load: pl.Tensor[[EPLB_LAYERS, META_SLOTS], pl.INT32],
    eplb_control: pl.Tensor[[2], pl.INT32],
    # windows
    recv_meta: pld.DistributedTensor[[N_RANKS, META_SLOTS], pl.INT32],
    recv_x: pld.DistributedTensor[[N_LOCAL * RECV_MAX, D], pl.INT8],
    recv_aux: pld.DistributedTensor[[N_LOCAL * RECV_MAX, AUX_PAD], pl.FP32],
    recv_route: pld.DistributedTensor[[N_LOCAL * RECV_MAX, IDX_PAD], pl.INT32],
    arrived: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    data_arrived: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    routed_y_buf: pld.DistributedTensor[[N_ROUTES, D], pl.BF16],
    combine_arrived: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    # final output
    x_next: pl.InOut[pl.Tensor[[T, HC_MULT, D], pl.FP32]],
    retired_signals: pl.InOut[pl.Tensor[[3, N_RANKS], pl.INT32]],
    # scalars last: runtime TaskArgs forbids a tensor arg after a scalar arg.
    layer_id: pl.Scalar[pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
    output_tokens: pl.Scalar[pl.INT32],
    my_rank: pl.Scalar[pl.INT32],
    # 1-based MoE call id; multi-layer callers increment it per reused window.
    moe_epoch: pl.Scalar[pl.INT32],
    finalize_moe: pl.Scalar[pl.INT32],
) -> tuple[pl.Tensor[[T, HC_MULT, D], pl.FP32], pl.Tensor[[3, N_RANKS], pl.INT32]]:
    # Routing takes an independent INT32 validity marker; the active prefix is
    # every row below num_tokens. Identity routing ignores it.
    eplb_source_rows = pl.create_tensor([T], dtype=pl.INT32)
    if EPLB_ENABLED:
        for block in pl.spmd((T + 15) // 16, name_hint="moe_test_valid_rows"):
            for offset in pl.range(16):
                row = block * 16 + offset
                if row < T:
                    marker = pl.cast(-1, pl.INT32)
                    if row < num_tokens:
                        marker = pl.cast(1, pl.INT32)
                    pl.write(eplb_source_rows, [row], marker)
    comm_epoch = pl.array.create(1, pl.TASK_ID)
    moe(
        x_hc, hc_ffn_fn, hc_ffn_scale, hc_ffn_base,
        norm_w, gate_w, gate_bias, tid2eid, input_ids,
        routed_w1, routed_w1_scale, routed_w3, routed_w3_scale,
        routed_w2, routed_w2_scale,
        shared_w1, shared_w1_scale, shared_w3, shared_w3_scale,
        shared_w2, shared_w2_scale,
        x_next,
        recv_meta, recv_x, recv_aux, recv_route, arrived, data_arrived,
        routed_y_buf, combine_arrived,
        eplb_mapping, eplb_replicas, eplb_source_rows, eplb_load, eplb_control,
        layer_id, num_tokens, my_rank, moe_epoch,
        output_tokens,
        comm_epoch, pl.const(N_RANKS * T, pl.INT32),
    )
    if finalize_moe == 1:
        cleared_tid = clear_moe_signals(x_next, arrived, data_arrived, combine_arrived)
        if CHECK_MOE_RETIREMENT:
            with pl.at(level=pl.Level.CORE_GROUP, name_hint="moe_signal_readback", deps=[cleared_tid]):
                for peer in pl.range(N_RANKS):
                    meta_signal = pl.read(arrived, [peer, 0])
                    payload_signal = pl.read(data_arrived, [peer, 0])
                    combine_signal = pl.read(combine_arrived, [peer, 0])
                    pl.write(retired_signals, [0, peer], meta_signal)
                    pl.write(retired_signals, [1, peer], payload_signal)
                    pl.write(retired_signals, [2, peer], combine_signal)
    return x_next, retired_signals


@pl.jit.host
def l3_moe(
    x_hc: pl.Tensor[[MOE_ROUNDS, N_RANKS, T, HC_MULT, D], pl.FP32],
    hc_ffn_fn: pl.Array[N_RANKS, pl.Tensor[[MIX_HC, HC_DIM], pl.FP32]],
    hc_ffn_scale: pl.Array[N_RANKS, pl.Tensor[[3], pl.FP32]],
    hc_ffn_base: pl.Array[N_RANKS, pl.Tensor[[MIX_HC], pl.FP32]],
    norm_w: pl.Array[N_RANKS, pl.Tensor[[D], pl.BF16]],
    gate_w: pl.Array[N_RANKS, pl.Tensor[[N_EXPERTS_GLOBAL, D], pl.FP32]],
    gate_bias: pl.Array[N_RANKS, pl.Tensor[[N_EXPERTS_GLOBAL], pl.FP32]],
    tid2eid: pl.Array[N_RANKS, pl.Tensor[[VOCAB, TOPK], pl.INT32]],
    input_ids: pl.Tensor[[MOE_ROUNDS, N_RANKS, T], pl.INT64],
    routed_w1: pl.Array[N_RANKS, pl.Tensor[[N_LOCAL, MOE_INTER, D], pl.INT8]],
    routed_w1_scale: pl.Array[N_RANKS, pl.Tensor[[N_LOCAL, MOE_INTER], pl.FP32]],
    routed_w3: pl.Array[N_RANKS, pl.Tensor[[N_LOCAL, MOE_INTER, D], pl.INT8]],
    routed_w3_scale: pl.Array[N_RANKS, pl.Tensor[[N_LOCAL, MOE_INTER], pl.FP32]],
    routed_w2: pl.Array[N_RANKS, pl.Tensor[[N_LOCAL, D, MOE_INTER], pl.INT8]],
    routed_w2_scale: pl.Array[N_RANKS, pl.Tensor[[N_LOCAL, D], pl.FP32]],
    shared_w1: pl.Array[N_RANKS, pl.Tensor[[MOE_INTER, D], pl.INT8]],
    shared_w1_scale: pl.Array[N_RANKS, pl.Tensor[[MOE_INTER], pl.FP32]],
    shared_w3: pl.Array[N_RANKS, pl.Tensor[[MOE_INTER, D], pl.INT8]],
    shared_w3_scale: pl.Array[N_RANKS, pl.Tensor[[MOE_INTER], pl.FP32]],
    shared_w2: pl.Array[N_RANKS, pl.Tensor[[D, MOE_INTER], pl.INT8]],
    shared_w2_scale: pl.Array[N_RANKS, pl.Tensor[[D], pl.FP32]],
    eplb_mapping: pl.Tensor[[N_RANKS, EPLB_BANK_ROWS, N_RANKS], pl.INT32],
    eplb_replicas: pl.Tensor[[N_RANKS, EPLB_BANK_ROWS], pl.INT32],
    eplb_control: pl.Tensor[[N_RANKS, 2], pl.INT32],
    x_next: pl.InOut[pl.Tensor[[MOE_ROUNDS, N_RANKS, T, HC_MULT, D], pl.FP32]],
    eplb_load: pl.InOut[pl.Array[N_RANKS, pl.Tensor[[EPLB_LAYERS, META_SLOTS], pl.INT32]]],
    retired_signals: pl.InOut[pl.Array[N_RANKS, pl.Tensor[[3, N_RANKS], pl.INT32]]],
    layer_id: pl.Scalar[pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
    output_tokens: pl.Scalar[pl.INT32],
) -> None:
    recv_meta_buf = pld.alloc_window_buffer([N_RANKS, META_SLOTS], dtype=pl.INT32)
    recv_x_buf = pld.alloc_window_buffer([N_LOCAL * RECV_MAX, D], dtype=pl.INT8)
    recv_aux_buf = pld.alloc_window_buffer([N_LOCAL * RECV_MAX, AUX_PAD], dtype=pl.FP32)
    recv_route_buf = pld.alloc_window_buffer([N_LOCAL * RECV_MAX, IDX_PAD], dtype=pl.INT32)
    arrived_buf = pld.alloc_window_buffer([N_RANKS, 1], dtype=pl.INT32)
    data_arrived_buf = pld.alloc_window_buffer([N_RANKS, 1], dtype=pl.INT32)
    routed_y_buf_buf = pld.alloc_window_buffer([N_ROUTES, D], dtype=pl.BF16)
    combine_arrived_buf = pld.alloc_window_buffer([N_RANKS, 1], dtype=pl.INT32)

    for round_id in pl.range(MOE_ROUNDS):
        moe_epoch = round_id + 1
        finalize_moe = pl.cast(round_id == MOE_ROUNDS - 1, pl.INT32)
        for r in pl.range(pld.world_size()):
            recv_meta = pld.window(recv_meta_buf, [N_RANKS, META_SLOTS], dtype=pl.INT32)
            recv_x = pld.window(recv_x_buf, [N_LOCAL * RECV_MAX, D], dtype=pl.INT8)
            recv_aux = pld.window(recv_aux_buf, [N_LOCAL * RECV_MAX, AUX_PAD], dtype=pl.FP32)
            recv_route = pld.window(recv_route_buf, [N_LOCAL * RECV_MAX, IDX_PAD], dtype=pl.INT32)
            arrived = pld.window(arrived_buf, [N_RANKS, 1], dtype=pl.INT32)
            data_arrived = pld.window(data_arrived_buf, [N_RANKS, 1], dtype=pl.INT32)
            routed_y_buf = pld.window(routed_y_buf_buf, [N_ROUTES, D], dtype=pl.BF16)
            combine_arrived = pld.window(combine_arrived_buf, [N_RANKS, 1], dtype=pl.INT32)
            moe_test(
                x_hc[round_id, r], hc_ffn_fn[r], hc_ffn_scale[r], hc_ffn_base[r],
                norm_w[r], gate_w[r], gate_bias[r], tid2eid[r], input_ids[round_id, r],
                routed_w1[r], routed_w1_scale[r], routed_w3[r], routed_w3_scale[r],
                routed_w2[r], routed_w2_scale[r],
                shared_w1[r], shared_w1_scale[r], shared_w3[r], shared_w3_scale[r],
                shared_w2[r], shared_w2_scale[r],
                eplb_mapping[r], eplb_replicas[r], eplb_load[r], eplb_control[r],
                recv_meta, recv_x, recv_aux, recv_route, arrived, data_arrived,
                routed_y_buf, combine_arrived,
                x_next[round_id, r],
                retired_signals[r],
                layer_id, num_tokens, output_tokens, r, moe_epoch, finalize_moe,
                device=r,
            )

def golden_moe_rounds(tensors):
    """Evaluate every MoE round."""
    for round_id in range(tensors["x_hc"].shape[0]):
        round_tensors = dict(tensors)
        round_tensors["x_hc"] = tensors["x_hc"][round_id]
        round_tensors["input_ids"] = tensors["input_ids"][round_id]
        round_tensors["x_next"] = tensors["x_next"][round_id]
        _golden_moe_single(round_tensors)
    if CHECK_MOE_RETIREMENT:
        tensors["retired_signals"].zero_()

def build_rounds_tensor_specs(layer_id=0, num_tokens=T, routing="uniform", output_tokens=-1, *, record_eplb=True):
    import torch
    from golden import ScalarSpec, TensorSpec

    specs = _build_tensor_specs(layer_id, num_tokens, routing, fixture_rounds=MOE_ROUNDS, record_eplb=record_eplb)
    specs.insert(-2, TensorSpec("retired_signals", [N_RANKS, 3, N_RANKS], torch.int32, init_value=-1, resident="stacked"))
    specs.append(ScalarSpec("output_tokens", torch.int32, output_tokens))
    return specs


def _compare_moe_output(actual, expected, **kwargs):
    from golden import ratio_reldiff

    rows = int(kwargs["inputs"]["output_tokens"])
    compare = ratio_reldiff(
        diff_thd=3e-3, pct_thd=0.05,
        valid_rows=rows if rows >= 0 else None, valid_axis=2, zero_tail=rows >= 0,
    )
    return compare(actual, expected, **kwargs)


if __name__ == "__main__":
    from golden import run

    parser = argparse.ArgumentParser(parents=[round_parser])
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a2a3", "a5"], default="a2a3")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("--ep", type=int, default=_EP_DEFAULT, choices=list(_EP_CHOICES),
                        help="EP world size / rank count")
    parser.add_argument("--experts-per-rank", type=int, default=EXPERTS_PER_RANK,
                        help=f"routed experts per rank (default {_EXPERTS_PER_RANK_DEFAULT})")
    parser.add_argument("-d", "--device", type=str, default=",".join(str(i) for i in range(N_RANKS)),
                        help=f"comma-separated device ids (need {N_RANKS})")
    parser.add_argument("--layer-id", type=int, default=0)
    parser.add_argument("--token-capacity", type=int, default=MOE_TOKEN_CAPACITY,
                        help="compiled token capacity per rank; active tokens may be smaller")
    parser.add_argument("--num-tokens", type=int,
                        help=f"active token count for MoE dispatch/combine (0..{T})")
    parser.add_argument("--output-tokens", type=int,
                        help="HC output rows; defaults to -1 to keep the full capacity")
    parser.add_argument("--enable-eplb", action="store_true", default=False,
                        help="route through the placement table and publish per-slot loads")
    parser.add_argument("--skip-eplb-record", action="store_true",
                        help="exercise the unsampled path with a prefilled statistics buffer")
    parser.add_argument("--num-redundant-experts", type=int, default=NUM_REDUNDANT_EXPERTS,
                        help="physical slots beyond the logical expert count (must divide by EP)")
    parser.add_argument("--weight-bank-size", type=int, default=EPLB_LAYERS,
                        help="distinct layers the placement table covers")
    parser.add_argument("--routing", type=str, default="uniform", choices=ROUTING_CHOICES,
                        help="expert load profile: uniform random hash ids, balanced round-robin "
                             "across every expert, or a captured production step")
    parser.add_argument("--enable-chip-swimlane", type=int, nargs="?", const=1, default=0, choices=range(5))
    parser.add_argument("--compile-only", action="store_true", default=False)
    parser.add_argument("--runtime-dir", type=str, default=None)
    parser.add_argument("--save-data", action="store_true", default=False)
    parser.add_argument("--golden-data", type=str, default=None,
                        help="dir with cached in/{name}.pt + out/{name}.pt; reuses them "
                             "instead of regenerating inputs + recomputing golden.")
    parser.add_argument("--log-level", type=str, default=None,
                        help="runtime log threshold: debug, v0..v9, info, warn, error, null")
    parser.add_argument("--dump-passes", action="store_true", default=False)
    args = parser.parse_args()

    if args.num_tokens is not None and not 0 <= args.num_tokens <= MOE_TOKEN_CAPACITY:
        parser.error("--num-tokens must be within --token-capacity")
    if args.output_tokens is not None and not -1 <= args.output_tokens <= T:
        parser.error("--output-tokens must be -1 or within --token-capacity")

    device_ids = [int(d) for d in args.device.split(",")]
    assert len(device_ids) == N_RANKS, f"need exactly {N_RANKS} devices, got {device_ids}"

    if args.num_tokens is None and args.output_tokens is None:
        cases = [(T, -1)]
        single_artifact = args.compile_only or args.runtime_dir or args.golden_data or args.save_data
        if not (single_artifact or args.enable_chip_swimlane):
            rows = min(T, 16)
            cases.append((rows, rows))
    else:
        rows = T if args.num_tokens is None else args.num_tokens
        cases = [(rows, -1 if args.output_tokens is None else args.output_tokens)]

    for num_tokens, output_tokens in cases:
        if args.golden_data:
            print(f"[moe] replaying token counts from {args.golden_data}", flush=True)
        else:
            print(f"[moe] num_tokens={num_tokens} output_tokens={output_tokens}", flush=True)
        result = run(
            fn=l3_moe,
            specs=build_rounds_tensor_specs(
                layer_id=args.layer_id,
                num_tokens=num_tokens,
                output_tokens=output_tokens,
                routing=args.routing,
                record_eplb=not args.skip_eplb_record,
            ),
            golden_fn=golden_moe_rounds,
            golden_data=args.golden_data,
            save_data=args.save_data,
            compile_only=args.compile_only,
            runtime_dir=args.runtime_dir,
            config=dict(
                dump_passes=args.dump_passes,
                distributed_config=DistributedConfig(
                    device_ids=device_ids,
                    num_sub_workers=0,
                ),
                backend_type=args.backend_type,
                execution_mode=args.execution_mode,
                enable_chip_swimlane=args.enable_chip_swimlane,
                log_level=args.log_level,
                ring_heap=MOE_RING_HEAP,
            ),
            rtol=1e-3,
            atol=1e-3,
            compare_fn={"x_next": _compare_moe_output},
        )
        if not result.passed:
            if result.error:
                print(result.error)
            raise SystemExit(1)
