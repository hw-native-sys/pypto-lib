# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: devices=2
"""DeepSeek-V4 FLASH MoE layer with DSpark expert-parallel dispatch and combine."""


# Sub-kernels freeze EP / n_routed_experts into their shapes at import
# time: read --ep / --experts-per-rank from argv and override config before
# importing them below.
from math import gcd

import dataclasses
import functools
import sys

import config

_EP_CHOICES = (2, 4, 8, 16)
_EP_DEFAULT = 2
# Fixed reference for the default density -- not config.EP, which a caller
# (e.g. dspark_drafter.py) may already have overwritten before importing this.
_CHECKPOINT_N_ROUTED_EXPERTS = config.FLASH.n_routed_experts


def _parse_int_argv(name, default):
    for i, tok in enumerate(sys.argv):
        if tok == name and i + 1 < len(sys.argv):
            return int(sys.argv[i + 1])
        if tok.startswith(name + "="):
            return int(tok.split("=", 1)[1])
    return default


EP = _parse_int_argv("--ep", _EP_DEFAULT)
# Capped by EP so the default density (32/rank) can't overflow the checkpoint's
# 256 experts past EP8 -- gate.py's score buffers are fixed at that width.
_EXPERTS_PER_RANK_DEFAULT = min(_CHECKPOINT_N_ROUTED_EXPERTS // 8, _CHECKPOINT_N_ROUTED_EXPERTS // EP)
EXPERTS_PER_RANK = _parse_int_argv("--experts-per-rank", _EXPERTS_PER_RANK_DEFAULT)
if EXPERTS_PER_RANK <= 0:
    raise ValueError(f"--experts-per-rank must be a positive integer (got {EXPERTS_PER_RANK})")
config.FLASH = dataclasses.replace(config.FLASH, n_routed_experts=EXPERTS_PER_RANK * EP)
config.EP = EP
MOE_TOKEN_CAPACITY = _parse_int_argv("--token-capacity", config.MOE_TOKENS)
TOKEN_CAPACITY_SPECIFIED = any(arg == "--token-capacity" or arg.startswith("--token-capacity=") for arg in sys.argv)
if TOKEN_CAPACITY_SPECIFIED and (MOE_TOKEN_CAPACITY <= 0 or (MOE_TOKEN_CAPACITY > 64 and MOE_TOKEN_CAPACITY % 64 != 0)):
    raise ValueError("--token-capacity must be positive and, above 64, a multiple of 64")
config.MOE_TOKENS = MOE_TOKEN_CAPACITY
_RECV_ALIGNMENT = 16 if MOE_TOKEN_CAPACITY <= 8 else 64
config.RECV_MAX = ((EP * config.MOE_TOKENS + _RECV_ALIGNMENT - 1) // _RECV_ALIGNMENT) * _RECV_ALIGNMENT

import pypto.language as pl
import pypto.language.distributed as pld
from pypto.ir import DistributedConfig

from config import FLASH as M, MOE_TOKENS, RECV_MAX, INT8_AMAX_EPS, INT8_SCALE_MAX
from expert_routed import (
    MID_TILE, MID_D_ACT_TILE, RECV_TILE, D_OUT_TILE_ACT, TILES_PER_EXPERT,
    TAIL_TILE, TAIL_D_OUT_TILE_ACT, make_expert_routed_tile,
)
from expert_shared import expert_shared, expert_shared_tile
from eplb import make_moe_eplb
from gate import GATE_M_TILE, gate
from hc_post import OUT_T_DYN, hc_post
from hc_pre import COMB_T_TILE, _hc_pre_impl, _hc_pre_prefill, hc_pre
from prefill_cp_token_allgather import (
    CP_KV_T_DYN as PREFILL_GROUP_T_DYN,
    CP_Q_T_DYN as PREFILL_LOCAL_T_DYN,
    PREFILL_GROUP_CAP,
    TP_SIZE,
    prefill_cp_token_allgather_into,
    prefill_cp_materialize_hc_full,
    prefill_cp_materialize_ffn_coeffs,
)


# model config
T = MOE_TOKENS
D = M.hidden_size
TOPK = M.num_experts_per_tok
VOCAB = M.vocab_size

HC_MULT = M.hc_mult
MIX_HC = M.mix_hc
HC_DIM = M.hc_dim
MOE_INTER = M.moe_intermediate_size
SWIGLU_LIMIT = M.swiglu_limit

N_RANKS = EP
N_EXPERTS_GLOBAL = M.n_routed_experts
NUM_REDUNDANT_EXPERTS = _parse_int_argv("--num-redundant-experts", 0)
N_PHYSICAL_EXPERTS = N_EXPERTS_GLOBAL + NUM_REDUNDANT_EXPERTS
if NUM_REDUNDANT_EXPERTS < 0 or N_PHYSICAL_EXPERTS % N_RANKS:
    raise ValueError("Physical expert capacity must be non-negative and divisible by EP")
EPLB_ENABLED = "--enable-eplb" in sys.argv
EPLB_ABI_VERSION = 1
EPLB_LAYERS = _parse_int_argv("--weight-bank-size", 1)
EPLB_BANK_ROWS = EPLB_LAYERS * N_EXPERTS_GLOBAL
N_LOCAL = N_PHYSICAL_EXPERTS // N_RANKS
META_SLOTS = (N_LOCAL + 15) // 16 * 16
if N_LOCAL > N_EXPERTS_GLOBAL:
    raise ValueError("Physical expert capacity exceeds unique experts per rank")
# TaskAllocator ring heap, scaled from the 256 MiB runtime default per 16 local experts.
MOE_RING_HEAP = (1 << 28) * max(1, N_LOCAL // 16)
N_ROUTES = T * TOPK
SCATTER_ROW_TILE = 16
SCATTER_T_DYN = pl.dynamic("SCATTER_T_DYN")

# recv_x/recv_aux laid out [expert, source, slot], flattened to
# [N_LOCAL * RECV_MAX, D]. Lane (e, src, slot) flat row = e * RECV_MAX +
# src * MAX_PER_SRC + slot. One source sends <= T rows to a local expert.
MAX_PER_SRC = T
FP32_PER_CACHE_LINE = 16
INT64_PER_CACHE_LINE = 8
AUX_PAD = 8  # FP32 pack tile width (32 B min tile); cols: 0=scale 1=weight
AUX_SCALE = 0
AUX_W = 1
IDX_PAD = 8  # INT32 route tile width; route rides a separate window from scale/w
             # (an FP32 tile can't hold it: INDEX->FP32 casts are unsupported).

# tiling
HC_PRE_GATE_ROWS = min(T, GATE_M_TILE)
PUSH_ROW_TILE = 16
PREFILL_MOE_T_TILE = ((1024 + T - 1) // T) * T if T % 16 == 0 else T
COMBINE_TOKEN_TILE = gcd(T, 4)

PREFILL_RECV_TILE = 16
PREFILL_K_TILE = 512
PREFILL_INTER_K_TILE = 512
PREFILL_MM_INTER_TILE = 256
PREFILL_ACT_INTER_TILE = 128
PREFILL_D_OUT_TILE = 256
PREFILL_QUANT_TILE = 512
PREFILL_W2_NZ_C0 = 32
PREFILL_MOE_SCALE_PAD = 16
PREFILL_MOE_FORWARD_SLOTS = 2
PREFILL_MOE_EXPERT_SCALE_PAD = 16
PREFILL_MOE_ROUTE_MAP_PAD = 16
PREFILL_MOE_FINALIZE_TOKEN_TILE = gcd(PREFILL_MOE_T_TILE, 16)
PREFILL_MOE_GROUPED_EXPERT_TILE = 32
PREFILL_MOE_ROUTES_PER_SRC = PREFILL_MOE_T_TILE * TOPK
PREFILL_MOE_PEER_CAP = PREFILL_MOE_ROUTES_PER_SRC
PREFILL_MOE_TOTAL_CAP = N_RANKS * PREFILL_MOE_PEER_CAP
PREFILL_MOE_GROUPED_ROWS = PREFILL_MOE_TOTAL_CAP + N_LOCAL * (PREFILL_MOE_GROUPED_EXPERT_TILE - 1)
PREFILL_MOE_GROUPED_TOTAL_CAP = (PREFILL_MOE_GROUPED_ROWS + PREFILL_RECV_TILE - 1) // PREFILL_RECV_TILE * PREFILL_RECV_TILE
PREFILL_MOE_SEND_SCALE_PAD = 16
PREFILL_SOURCE_PACK_BLOCKS = N_RANKS
PREFILL_RESORT_BLOCKS_PER_EXPERT = 1
PREFILL_COUNT_TOKEN_TILE = min(PREFILL_MOE_T_TILE, 128)
PREFILL_COUNT_SHARDS = (PREFILL_MOE_T_TILE + PREFILL_COUNT_TOKEN_TILE - 1) // PREFILL_COUNT_TOKEN_TILE
PREFILL_DISPATCH_ROW_TILE = 16
PREFILL_REVERSE_ROW_TILE = 4
PREFILL_REVERSE_EXPERT_TILE = gcd(N_LOCAL, 4)

# Scalar stores into recv_* land a whole 64-byte line at a time, so an expert
# row and a token block must each own whole lines.
assert RECV_MAX % FP32_PER_CACHE_LINE == 0
prefill_route_eplb, prefill_export_eplb = make_moe_eplb(
    enabled=EPLB_ENABLED, logical_experts=N_EXPERTS_GLOBAL, ranks=N_RANKS,
    tokens=PREFILL_MOE_T_TILE, top_k=TOPK, local_slots=N_LOCAL, bank_layers=EPLB_LAYERS,
)


@pl.jit.inline
def clear_moe_signals(
    completion_anchor: pl.Tensor[[OUT_T_DYN, HC_MULT, D], pl.FP32],
    arrived: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    data_arrived: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    combine_arrived: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
):
    """Clear this rank's MoE signal windows after its final MoE completes."""
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="moe_signal_clear"):
        # The final MoE output depends on this rank observing every peer's final
        # meta, payload, and combine notify. No peer can issue another MoE notify
        # to this rank in the current forward after this dependency is satisfied.
        _completion_anchor = pl.read(completion_anchor, [0, 0, 0])
        zero = pl.cast(0, pl.INT32)
        for src in pl.range(N_RANKS):
            pl.write(arrived, [src, 0], zero)
            pl.write(data_arrived, [src, 0], zero)
            pl.write(combine_arrived, [src, 0], zero)


@pl.jit.inline
def clear_prefill_moe_signals(
    stage_token: pl.Tensor[[1], pl.INT32],
    arrived: pld.DistributedTensor[[PREFILL_MOE_FORWARD_SLOTS * N_RANKS, 1], pl.INT32],
    data_arrived: pld.DistributedTensor[[PREFILL_MOE_FORWARD_SLOTS * N_RANKS, 1], pl.INT32],
    combine_arrived: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    stage_done: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
) -> pl.Scalar[pl.TASK_ID]:
    """Clear retained prefill-MoE epochs after the final wave completes."""
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_moe_signal_clear") as cleared_tid:
        # Read the wave-barrier epoch: orders the clear after the final wave.
        # The always-true guard keeps the read as a dependency edge.
        completed_epoch = pl.read(stage_token, [0])
        if completed_epoch >= 0:
            zero = pl.cast(0, pl.INT32)
            for slot_rank in pl.range(PREFILL_MOE_FORWARD_SLOTS * N_RANKS):
                pl.write(arrived, [slot_rank, 0], zero)
                pl.write(data_arrived, [slot_rank, 0], zero)
            for src in pl.range(N_RANKS):
                pl.write(combine_arrived, [src, 0], zero)
                pl.write(stage_done, [src, 0], zero)
    return cleared_tid


# === Dispatch ================================================================
# Exchange route counts, push payload lanes, defer payload waits, and compact rows by expert.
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
    with pl.spmd(T // COMBINE_TOKEN_TILE, name_hint="shared_routed", deps=[_cwait_tid]) as _reduce_tid:
        t0 = pl.tile.get_block_idx() * COMBINE_TOKEN_TILE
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
    route_eplb, export_eplb = make_moe_eplb(
        enabled=enable_eplb, logical_experts=N_EXPERTS_GLOBAL, ranks=N_RANKS,
        tokens=T, top_k=TOPK, local_slots=LOCAL_EXPERTS, bank_layers=EPLB_LAYERS,
    )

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
        # 1-based MoE call id; `arrived`/`data_arrived` are monotonic so waits use `>= moe_epoch`.
        moe_epoch: pl.Scalar[pl.INT32],
        output_tokens: pl.Scalar[pl.INT32],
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
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="dispatch_meta_wait") as _meta_wait_tid:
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
        with pl.spmd(push_workers, name_hint="dispatch_push", allow_early_resolve=True) as push_tid:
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

        if T <= 8:
            # Compact source-major payloads with one block per local expert.
            with pl.spmd(
                LOCAL_EXPERTS,
                name_hint="dispatch_gather",
                deps=[_wait_tid, _meta_tid],
                allow_early_resolve=False,
            ) as gather_tid:
                e = pl.tile.get_block_idx()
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


    @pl.jit.incore
    def expert_tile_scatter(
        recv_y: pl.Tensor[[SCATTER_T_DYN, D], pl.BF16],
        recv_meta_local: pl.Tensor[[N_RANKS, LOCAL_META_SLOTS], pl.INT32],
        recv_routes: pl.Tensor[[LOCAL_EXPERTS, RECV_MAX], pl.INT32],
        routed_y_buf: pl.InOut[pld.DistributedTensor[[N_ROUTES, D], pl.BF16]],
        local_e: pl.Scalar[pl.INDEX],
        tile_row: pl.Scalar[pl.INDEX],
        valid_rows: pl.Scalar[pl.INDEX],
    ):
        """Return one disjoint interval of compact rows to its source ranks."""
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
        eplb_load: pl.Tensor[[EPLB_LAYERS, META_SLOTS], pl.INT32],
        eplb_control: pl.Tensor[[2], pl.INT32],
        layer_id: pl.Scalar[pl.INT32],
        num_tokens: pl.Scalar[pl.INT32],
        my_rank: pl.Scalar[pl.INT32],
        moe_epoch: pl.Scalar[pl.INT32],
        output_tokens: pl.Scalar[pl.INT32],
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

        physical_indices = route_eplb(
            indices, eplb_mapping, eplb_replicas, eplb_source_rows, eplb_control,
            layer_id, num_tokens, my_rank,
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
            physical_indices, x_norm_i8, x_norm_scale, weights,
            recv_x_out, recv_scale_out, recv_w_out, recv_r_route_out, recv_count_out, recv_meta_local,
            gather_ready,
            recv_meta, recv_x, recv_aux, recv_route, arrived, data_arrived,
            num_tokens, my_rank, moe_epoch, output_tokens,
        )
        export_eplb(recv_count_out, eplb_load, eplb_control, layer_id, 0, dispatch_done)

        expert_completion_tids = pl.array.create(LOCAL_EXPERTS, pl.TASK_ID)
        for group_start in pl.parallel(0, LOCAL_EXPERTS, EXPERT_GROUP_TILE):
            group_min = pl.cast(RECV_MAX, pl.INDEX)
            group_max = pl.cast(0, pl.INDEX)
            for member in pl.range(EXPERT_GROUP_TILE):
                count = pl.cast(pl.read(recv_count_out, [group_start + member, 0]), pl.INDEX)
                group_min = pl.min(group_min, count)
                group_max = pl.max(group_max, count)
            if RECV_TILE == 64 and group_min > TAIL_TILE and group_max <= MID_TILE:
                group_inputs_ready = pl.system.task_dummy(
                    deps=[gather_ready[(group_start + g) * TILES_PER_EXPERT] for g in range(EXPERT_GROUP_TILE)],
                )
                grouped_y_mid = pl.create_tensor([EXPERT_GROUP_TILE * MID_TILE, D], dtype=pl.BF16)
                group_ready = expert_routed_tile(
                    recv_x_out, recv_scale_out, recv_w_out,
                    routed_w1, routed_w1_scale, routed_w3, routed_w3_scale, routed_w2, routed_w2_scale,
                    recv_count_out, grouped_y_mid,
                    group_start, 0, group_max, group_inputs_ready,
                    MID_TILE, MID_K_TILE, MID_D_TILE, MID_D_ACT_TILE, EXPERT_GROUP_TILE, MID_TILE,
                )
                for member in pl.parallel(EXPERT_GROUP_TILE):
                    group_expert = group_start + member
                    out_row = member * MID_TILE
                    recv_y_member_mid = grouped_y_mid[out_row : out_row + MID_TILE, :]
                    expert_completion_tids[group_expert] = scatter_expert_tile(
                        recv_y_member_mid, recv_meta_local, recv_r_route_out, routed_y_buf,
                        group_expert, 0, group_max, group_ready,
                    )
            elif group_min > MID_TILE and group_max <= RECV_TILE:
                group_inputs_ready = pl.system.task_dummy(
                    deps=[gather_ready[(group_start + g) * TILES_PER_EXPERT] for g in range(EXPERT_GROUP_TILE)],
                )
                grouped_y = pl.create_tensor([EXPERT_GROUP_TILE * RECV_TILE, D], dtype=pl.BF16)
                group_ready = expert_routed_tile(
                    recv_x_out, recv_scale_out, recv_w_out,
                    routed_w1, routed_w1_scale, routed_w3, routed_w3_scale, routed_w2, routed_w2_scale,
                    recv_count_out, grouped_y,
                    group_start, 0, group_max, group_inputs_ready,
                    RECV_TILE, INTER_K, D_OUT_TILE, D_OUT_TILE_ACT, EXPERT_GROUP_TILE, RECV_TILE,
                )
                for member in pl.parallel(EXPERT_GROUP_TILE):
                    group_expert = group_start + member
                    out_row = member * RECV_TILE
                    recv_y_member = grouped_y[out_row : out_row + RECV_TILE, :]
                    expert_completion_tids[group_expert] = scatter_expert_tile(
                        recv_y_member, recv_meta_local, recv_r_route_out, routed_y_buf,
                        group_expert, 0, group_max, group_ready,
                    )
            elif group_min > 0 and group_max <= TAIL_TILE:
                group_inputs_ready = pl.system.task_dummy(
                    deps=[gather_ready[(group_start + g) * TILES_PER_EXPERT] for g in range(EXPERT_GROUP_TILE)],
                )
                grouped_y_tail = pl.create_tensor([EXPERT_GROUP_TILE * TAIL_TILE, D], dtype=pl.BF16)
                group_ready = expert_routed_tile(
                    recv_x_out, recv_scale_out, recv_w_out,
                    routed_w1, routed_w1_scale, routed_w3, routed_w3_scale, routed_w2, routed_w2_scale,
                    recv_count_out, grouped_y_tail,
                    group_start, 0, group_max, group_inputs_ready,
                    TAIL_TILE, TAIL_INTER_K, TAIL_D_OUT_TILE, TAIL_D_OUT_TILE_ACT, EXPERT_GROUP_TILE, TAIL_TILE,
                )
                for member in pl.parallel(EXPERT_GROUP_TILE):
                    group_expert = group_start + member
                    out_row = member * TAIL_TILE
                    recv_y_member_tail = grouped_y_tail[out_row : out_row + TAIL_TILE, :]
                    expert_completion_tids[group_expert] = scatter_expert_tile(
                        recv_y_member_tail, recv_meta_local, recv_r_route_out, routed_y_buf,
                        group_expert, 0, group_max, group_ready,
                    )
            else:
                for local_e in pl.parallel(group_start, group_start + EXPERT_GROUP_TILE):
                    tile_completion_tids = pl.array.create(TILES_PER_EXPERT, pl.TASK_ID)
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
            routed_y_buf, physical_indices, combine_arrived, scatter_done,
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
        eplb_load: pl.Tensor[[EPLB_LAYERS, META_SLOTS], pl.INT32],
        eplb_control: pl.Tensor[[2], pl.INT32],
        # scalars last: runtime TaskArgs forbids a tensor arg after a scalar arg.
        layer_id: pl.Scalar[pl.INT32],
        num_tokens: pl.Scalar[pl.INT32],
        my_rank: pl.Scalar[pl.INT32],
        # 1-based MoE call id for the shared flag windows (distinct from layer_id).
        moe_epoch: pl.Scalar[pl.INT32],
        output_tokens: pl.Scalar[pl.INT32],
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
            _moe_tile(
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
                layer_id, num_tokens, my_rank, moe_epoch, output_tokens,
            )
            hc_post(ffn_out, x_hc, post_ffn, comb_ffn, x_next, output_tokens, T_TILE=8)



    return moe


moe = make_moe(N_LOCAL, enable_eplb=EPLB_ENABLED)


def _make_expert_gate_up_quant_tile(grouped_capacity: int, row_tile: int):
    """Build a gate/up projection, SwiGLU, and INT8 quantization tile function."""
    ROW_TILE = row_tile
    MM_COL_TILE = 128 if row_tile > 128 else PREFILL_MM_INTER_TILE
    VEC_ROW_TILE = PREFILL_RECV_TILE
    ACT_TILE = PREFILL_ACT_INTER_TILE
    H_QUANT_TILE = PREFILL_QUANT_TILE
    C0 = PREFILL_W2_NZ_C0
    WORD_BYTES = 4
    C0_WORDS = C0 // WORD_BYTES
    ND_ROW_WORDS = H_QUANT_TILE // WORD_BYTES
    NZ_STRIPE_WORDS = VEC_ROW_TILE * C0_WORDS
    PACK_WORDS = VEC_ROW_TILE * ND_ROW_WORDS
    C0_BLOCKS = H_QUANT_TILE // C0

    @pl.jit.inline(auto_scope=False)
    def expert_gate_up_quant_tile(
        expert_x: pl.Tensor[[grouped_capacity, D], pl.INT8],
        expert_scale: pl.Tensor[[grouped_capacity, PREFILL_MOE_EXPERT_SCALE_PAD], pl.FP32],
        h_route_scale: pl.Tensor[[grouped_capacity, 1], pl.FP32],
        tile_row_start: pl.Scalar[pl.INDEX],
        local_expert_id: pl.Scalar[pl.INDEX],
        valid_rows: pl.Scalar[pl.INDEX],
        layout_tid: pl.Scalar[pl.TASK_ID],
        routed_w1: pl.Tensor[[N_LOCAL, MOE_INTER, D], pl.INT8, pl.NZ],
        routed_w1_scale: pl.Tensor[[N_LOCAL, MOE_INTER], pl.FP32],
        routed_w3: pl.Tensor[[N_LOCAL, MOE_INTER, D], pl.INT8, pl.NZ],
        routed_w3_scale: pl.Tensor[[N_LOCAL, MOE_INTER], pl.FP32],
    ) -> tuple[pl.Tensor[[ROW_TILE, MOE_INTER], pl.INT8, pl.NZ], pl.Scalar[pl.TASK_ID]]:
        """Compute gate/up projections and pack quantized W2 activation rows."""
        h_tile_i8 = pl.create_tensor([ROW_TILE, MOE_INTER], dtype=pl.INT8, layout=pl.NZ)
        h_tile_raw = pl.reshape(h_tile_i8, [ROW_TILE * MOE_INTER])
        h_tile_packed = pl.reshape(h_tile_raw, [MOE_INTER // C0, ROW_TILE * C0])
        weight_e = local_expert_id
        w13_tile_i32 = pl.create_tensor([ROW_TILE, 2 * MOE_INTER], dtype=pl.INT32)

        with pl.spmd((2 * MOE_INTER) // MM_COL_TILE, name_hint="prefill_exp_w13_mm", deps=[layout_tid]) as w13_tid:
            block = pl.tile.get_block_idx()
            n0 = block * MM_COL_TILE
            if n0 < MOE_INTER:
                w13_acc = pl.create_tensor([1, ROW_TILE, MM_COL_TILE], dtype=pl.INT32)
                for k0 in pl.pipeline(0, D, PREFILL_K_TILE, stage=2):
                    x_chunk = expert_x[tile_row_start : tile_row_start + ROW_TILE, k0 : k0 + PREFILL_K_TILE]
                    w13_chunk = routed_w1[weight_e : weight_e + 1, n0 : n0 + MM_COL_TILE, k0 : k0 + PREFILL_K_TILE]
                    w13_acc = pl.matmul_acc(w13_acc, x_chunk, w13_chunk, b_trans=True, init_cond=k0 == 0)
                w13_tile_i32[:, n0 : n0 + MM_COL_TILE] = pl.reshape(w13_acc, [ROW_TILE, MM_COL_TILE])
            else:
                up_n0 = (block % (MOE_INTER // MM_COL_TILE)) * MM_COL_TILE
                w13_acc = pl.create_tensor([1, ROW_TILE, MM_COL_TILE], dtype=pl.INT32)
                for k0 in pl.pipeline(0, D, PREFILL_K_TILE, stage=2):
                    x_chunk = expert_x[tile_row_start : tile_row_start + ROW_TILE, k0 : k0 + PREFILL_K_TILE]
                    w13_chunk = routed_w3[weight_e : weight_e + 1, up_n0 : up_n0 + MM_COL_TILE, k0 : k0 + PREFILL_K_TILE]
                    w13_acc = pl.matmul_acc(w13_acc, x_chunk, w13_chunk, b_trans=True, init_cond=k0 == 0)
                w13_tile_i32[:, n0 : n0 + MM_COL_TILE] = pl.reshape(w13_acc, [ROW_TILE, MM_COL_TILE])

        h_tile_fp32 = pl.create_tensor([ROW_TILE, MOE_INTER], dtype=pl.FP32)
        h_tile_route_scale = h_route_scale[tile_row_start : tile_row_start + ROW_TILE]
        with pl.spmd((ROW_TILE // VEC_ROW_TILE), name_hint="prefill_exp_gate_up_quant", deps=[w13_tid]) as quant_tid:
            vector_row = pl.tile.get_block_idx() * VEC_ROW_TILE
            vector_flat_row = tile_row_start + vector_row
            vector_valid_rows = pl.min(VEC_ROW_TILE, pl.max(valid_rows - vector_row, 0))
            x_scale_padded = expert_scale[vector_flat_row : vector_flat_row + VEC_ROW_TILE, 0:PREFILL_MOE_EXPERT_SCALE_PAD]
            x_scale_transposed = pl.transpose(x_scale_padded, axis1=0, axis2=1)
            x_scale_tile = pl.reshape(x_scale_transposed[0:1, :], [VEC_ROW_TILE, 1])
            row_amax = pl.full([1, VEC_ROW_TILE], dtype=pl.FP32, value=INT8_AMAX_EPS)
            for inter0 in pl.pipeline(0, MOE_INTER, ACT_TILE, stage=2):
                gate_i32 = w13_tile_i32[vector_row : vector_row + VEC_ROW_TILE, inter0 : inter0 + ACT_TILE]
                up_i32 = w13_tile_i32[vector_row : vector_row + VEC_ROW_TILE, MOE_INTER + inter0 : MOE_INTER + inter0 + ACT_TILE]
                gate_fp32 = pl.cast(gate_i32, pl.FP32, mode="none")
                gate_scaled = pl.row_expand_mul(gate_fp32, x_scale_tile)
                gate_weight_scale = routed_w1_scale[local_expert_id : local_expert_id + 1, inter0 : inter0 + ACT_TILE]
                gate_fp32 = pl.col_expand_mul(gate_scaled, gate_weight_scale)
                up_fp32 = pl.cast(up_i32, pl.FP32, mode="none")
                up_scaled = pl.row_expand_mul(up_fp32, x_scale_tile)
                up_weight_scale = routed_w3_scale[local_expert_id : local_expert_id + 1, inter0 : inter0 + ACT_TILE]
                up_fp32 = pl.col_expand_mul(up_scaled, up_weight_scale)
                if SWIGLU_LIMIT > 0.0:
                    gate_fp32 = pl.minimum(gate_fp32, SWIGLU_LIMIT)
                    up_fp32 = pl.maximum(pl.minimum(up_fp32, SWIGLU_LIMIT), -SWIGLU_LIMIT)
                sigmoid = pl.recip(pl.add(pl.exp(pl.neg(gate_fp32)), 1.0))
                activated_chunk = pl.mul(pl.mul(gate_fp32, sigmoid), up_fp32)
                h_valid = pl.set_validshape(activated_chunk, vector_valid_rows, ACT_TILE)
                h_padded = pl.fillpad(h_valid, pad_value=pl.PadValue.zero)
                h_tile_fp32[vector_row : vector_row + VEC_ROW_TILE, inter0 : inter0 + ACT_TILE] = h_padded
                h_abs = pl.maximum(h_padded, pl.neg(h_padded))
                row_amax = pl.maximum(row_amax, pl.reshape(pl.row_max(h_abs), [1, VEC_ROW_TILE]))
            quant_scale = pl.div(pl.full([1, VEC_ROW_TILE], dtype=pl.FP32, value=INT8_SCALE_MAX), row_amax)
            dequant_scale = pl.reshape(pl.recip(quant_scale), [VEC_ROW_TILE, 1])
            route_weight = pl.reshape(x_scale_transposed[1:2, :], [VEC_ROW_TILE, 1])
            h_tile_route_scale[vector_row : vector_row + VEC_ROW_TILE, :] = pl.mul(dequant_scale, route_weight)
            quant_scale_col = pl.reshape(quant_scale, [VEC_ROW_TILE, 1])
            # Gather whole words from ND [row, c0, word] into NZ [c0, row, word].
            word_lanes = pl.arange(0, [1, C0_WORDS], dtype=pl.INT32)
            row_ids = pl.arange(0, [1, VEC_ROW_TILE], dtype=pl.INT32)
            row_offsets = pl.mul(row_ids, ND_ROW_WORDS)
            row_zeros = pl.full([VEC_ROW_TILE, C0_WORDS], dtype=pl.INT32, value=0)
            lane_grid = pl.col_expand_add(row_zeros, word_lanes)
            row_offset_col = pl.reshape(row_offsets, [VEC_ROW_TILE, 1])
            row_grid = pl.row_expand_add(lane_grid, row_offset_col)
            one_stripe = pl.reshape(row_grid, [1, NZ_STRIPE_WORDS])
            stripe_ids = pl.arange(0, [1, C0_BLOCKS], dtype=pl.INT32)
            stripe_offsets = pl.mul(stripe_ids, C0_WORDS)
            stripe_zeros = pl.full([C0_BLOCKS, NZ_STRIPE_WORDS], dtype=pl.INT32, value=0)
            repeated_rows = pl.col_expand_add(stripe_zeros, one_stripe)
            stripe_offset_col = pl.reshape(stripe_offsets, [C0_BLOCKS, 1])
            nd_index_grid = pl.row_expand_add(repeated_rows, stripe_offset_col)
            nd_indices = pl.reshape(nd_index_grid, [1, PACK_WORDS])
            nz_col = vector_row * C0
            for k0 in pl.pipeline(0, MOE_INTER, H_QUANT_TILE, stage=2):
                h_quant_chunk = h_tile_fp32[vector_row : vector_row + VEC_ROW_TILE, k0 : k0 + H_QUANT_TILE]
                h_scaled = pl.row_expand_mul(h_quant_chunk, quant_scale_col)
                h_i32 = pl.cast(h_scaled, target_type=pl.INT32, mode="rint")
                h_fp16 = pl.cast(h_i32, target_type=pl.FP16, mode="round")
                h_quantized = pl.cast(h_fp16, target_type=pl.INT8, mode="trunc")
                nd_words = pl.reinterpret_view(h_quantized, pl.INT32, shape=[1, PACK_WORDS])
                packed_words = pl.gather(nd_words, dim=-1, index=nd_indices)
                packed = pl.reinterpret_view(packed_words, pl.INT8, shape=[H_QUANT_TILE // C0, VEC_ROW_TILE * C0])
                nz_row = k0 // C0
                pl.assemble(h_tile_packed, packed, [nz_row, nz_col])
        return h_tile_i8, quant_tid

    return expert_gate_up_quant_tile


def _make_expert_down_proj_tile(grouped_capacity: int, row_tile: int):
    """Build an expert down-projection tile function with routing weights."""
    ROW_TILE = row_tile
    OUTPUT_MM_TILE = 128 if row_tile > 128 else PREFILL_D_OUT_TILE
    VEC_ROW_TILE = PREFILL_RECV_TILE
    LANE_ROW_TILE = ROW_TILE // 2

    @pl.jit.inline(auto_scope=False)
    def expert_down_proj_tile(
        h_tile_i8: pl.Tensor[[ROW_TILE, MOE_INTER], pl.INT8, pl.NZ],
        h_route_scale: pl.Tensor[[grouped_capacity, 1], pl.FP32],
        tile_row_start: pl.Scalar[pl.INDEX],
        quant_tid: pl.Scalar[pl.TASK_ID],
        local_expert_id: pl.Scalar[pl.INDEX],
        routed_w2: pl.Tensor[[N_LOCAL, D, MOE_INTER], pl.INT8, pl.NZ],
        routed_w2_scale: pl.Tensor[[N_LOCAL, D], pl.FP32],
        expert_y: pl.Tensor[[grouped_capacity, D], pl.BF16],
    ) -> pl.Scalar[pl.TASK_ID]:
        """Write routing-weighted BF16 down-projection output and return its TaskId."""
        h_tile_route_scale = h_route_scale[tile_row_start : tile_row_start + ROW_TILE]
        expert_y_tile = expert_y[tile_row_start : tile_row_start + ROW_TILE, :]
        with pl.spmd(
            D // OUTPUT_MM_TILE, name_hint="prefill_exp_w2", allow_early_resolve=True,
            deps=[quant_tid], optimizations=[pl.cross_core_slot(slot_num=1)],
        ) as w2_tid:
            d0 = pl.tile.get_block_idx() * OUTPUT_MM_TILE
            y_acc = pl.create_tensor([1, ROW_TILE, OUTPUT_MM_TILE], dtype=pl.INT32)
            for k0 in pl.pipeline(0, MOE_INTER, PREFILL_INTER_K_TILE, stage=2):
                activation = h_tile_i8[:, k0 : k0 + PREFILL_INTER_K_TILE]
                weight = routed_w2[local_expert_id : local_expert_id + 1, d0 : d0 + OUTPUT_MM_TILE, k0 : k0 + PREFILL_INTER_K_TILE]
                y_acc = pl.matmul_acc(y_acc, activation, weight, b_trans=True, init_cond=k0 == 0)

            y_matrix = pl.reshape(y_acc, [ROW_TILE, OUTPUT_MM_TILE])
            for lane in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
                y_shard = pl.aiv_shard(y_matrix)
                lane_row = lane * LANE_ROW_TILE
                weight_scale = routed_w2_scale[local_expert_id : local_expert_id + 1, d0 : d0 + OUTPUT_MM_TILE]
                for subrow in pl.range(0, LANE_ROW_TILE, VEC_ROW_TILE):
                    row = lane_row + subrow
                    row_scale = h_tile_route_scale[row : row + VEC_ROW_TILE, :]
                    y_i32 = y_shard[subrow : subrow + VEC_ROW_TILE, :]
                    y_fp32 = pl.cast(y_i32, pl.FP32, mode="none")
                    y_scaled = pl.row_expand_mul(y_fp32, row_scale)
                    y_fp32 = pl.col_expand_mul(y_scaled, weight_scale)
                    y_bf16 = pl.cast(y_fp32, pl.BF16, mode="rint")
                    expert_y_tile[row : row + VEC_ROW_TILE, d0 : d0 + OUTPUT_MM_TILE] = y_bf16
        return w2_tid

    return expert_down_proj_tile


def make_prefill_expert_grouped(grouped_capacity: int):
    """Specialize count-driven expert compute for an aligned scratch capacity."""
    if grouped_capacity <= 0 or grouped_capacity % PREFILL_RECV_TILE:
        raise ValueError("grouped expert capacity must be a positive multiple of RECV_TILE")
    grouped_tile_capacity = grouped_capacity // 128 + 3
    gate_up_quant_m32 = _make_expert_gate_up_quant_tile(grouped_capacity, 32)
    gate_up_quant_m64 = _make_expert_gate_up_quant_tile(grouped_capacity, 64)
    gate_up_quant_m96 = _make_expert_gate_up_quant_tile(grouped_capacity, 96)
    gate_up_quant_m128 = _make_expert_gate_up_quant_tile(grouped_capacity, 128)
    gate_up_quant_m160 = _make_expert_gate_up_quant_tile(grouped_capacity, 160)
    gate_up_quant_m192 = _make_expert_gate_up_quant_tile(grouped_capacity, 192)
    gate_up_quant_m224 = _make_expert_gate_up_quant_tile(grouped_capacity, 224)
    gate_up_quant_m256 = _make_expert_gate_up_quant_tile(grouped_capacity, 256)
    down_proj_m32 = _make_expert_down_proj_tile(grouped_capacity, 32)
    down_proj_m64 = _make_expert_down_proj_tile(grouped_capacity, 64)
    down_proj_m96 = _make_expert_down_proj_tile(grouped_capacity, 96)
    down_proj_m128 = _make_expert_down_proj_tile(grouped_capacity, 128)
    down_proj_m160 = _make_expert_down_proj_tile(grouped_capacity, 160)
    down_proj_m192 = _make_expert_down_proj_tile(grouped_capacity, 192)
    down_proj_m224 = _make_expert_down_proj_tile(grouped_capacity, 224)
    down_proj_m256 = _make_expert_down_proj_tile(grouped_capacity, 256)

    @pl.jit.inline(auto_scope=False)
    def prefill_expert_grouped(
        expert_x: pl.Tensor[[grouped_capacity, D], pl.INT8],
        expert_scale: pl.Tensor[[grouped_capacity, PREFILL_MOE_EXPERT_SCALE_PAD], pl.FP32],
        expert_counts: pl.Tensor[[N_LOCAL, 1], pl.INT32],
        routed_w1: pl.Tensor[[N_LOCAL, MOE_INTER, D], pl.INT8, pl.NZ],
        routed_w1_scale: pl.Tensor[[N_LOCAL, MOE_INTER], pl.FP32],
        routed_w3: pl.Tensor[[N_LOCAL, MOE_INTER, D], pl.INT8, pl.NZ],
        routed_w3_scale: pl.Tensor[[N_LOCAL, MOE_INTER], pl.FP32],
        routed_w2: pl.Tensor[[N_LOCAL, D, MOE_INTER], pl.INT8, pl.NZ],
        routed_w2_scale: pl.Tensor[[N_LOCAL, D], pl.FP32],
        expert_y: pl.Tensor[[grouped_capacity, D], pl.BF16],
        expert_completion_tids: pl.Array[N_LOCAL, pl.TASK_ID],
    ):
        """Compute aligned expert slabs with count-driven row tiles and weighted BF16 outputs."""
        expert_bases = pl.create_tensor([N_LOCAL, 1], dtype=pl.INT32)
        h_route_scale = pl.create_tensor([grouped_capacity, 1], dtype=pl.FP32, manual_dep=True)
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_exp_group_layout", allow_early_resolve=True) as layout_tid:
            grouped_base = pl.cast(0, pl.INDEX)
            for local_expert_id in pl.range(N_LOCAL):
                pl.write(expert_bases, [local_expert_id, 0], pl.cast(grouped_base, pl.INT32))
                rows = pl.cast(pl.read(expert_counts, [local_expert_id, 0]), pl.INDEX)
                aligned_rows = ((rows + PREFILL_MOE_GROUPED_EXPERT_TILE - 1) // PREFILL_MOE_GROUPED_EXPERT_TILE) * PREFILL_MOE_GROUPED_EXPERT_TILE
                grouped_base = grouped_base + aligned_rows

        with pl.scope():
            for local_expert_id in pl.parallel(N_LOCAL):
                w2_act_tids = pl.array.create(grouped_tile_capacity, pl.TASK_ID)
                flat_base = pl.cast(pl.read(expert_bases, [local_expert_id, 0]), pl.INDEX)
                n_rows = pl.read(expert_counts, [local_expert_id, 0])
                aligned_rows = ((n_rows + PREFILL_MOE_GROUPED_EXPERT_TILE - 1) // PREFILL_MOE_GROUPED_EXPERT_TILE) * PREFILL_MOE_GROUPED_EXPERT_TILE
                full_tiles = aligned_rows // 256
                tail_rows = aligned_rows % 256
                for tile in pl.parallel(full_tiles):
                    tile_row = tile * 256
                    tile_row_start = flat_base + tile_row
                    valid_rows = pl.cast(pl.min(256, n_rows - tile_row), pl.INDEX)
                    h_i8_m256, quant_tid_m256 = gate_up_quant_m256(
                        expert_x, expert_scale, h_route_scale,
                        tile_row_start, local_expert_id, valid_rows, layout_tid,
                        routed_w1, routed_w1_scale, routed_w3, routed_w3_scale,
                    )
                    w2_act_tid = down_proj_m256(
                        h_i8_m256, h_route_scale, tile_row_start, quant_tid_m256, local_expert_id,
                        routed_w2, routed_w2_scale, expert_y,
                    )
                    w2_act_tids[tile] = w2_act_tid
                for tile in pl.parallel(pl.cast(tail_rows == 32, pl.INDEX)):
                    tile_row = full_tiles * 256
                    tile_row_start = flat_base + tile_row
                    valid_rows = pl.cast(pl.min(32, n_rows - tile_row), pl.INDEX)
                    h_i8_m32, quant_tid_m32 = gate_up_quant_m32(
                        expert_x, expert_scale, h_route_scale,
                        tile_row_start, local_expert_id, valid_rows, layout_tid,
                        routed_w1, routed_w1_scale, routed_w3, routed_w3_scale,
                    )
                    w2_act_tid = down_proj_m32(
                        h_i8_m32, h_route_scale, tile_row_start, quant_tid_m32, local_expert_id,
                        routed_w2, routed_w2_scale, expert_y,
                    )
                    w2_act_tids[full_tiles] = w2_act_tid
                for tile in pl.parallel(pl.cast(tail_rows == 64, pl.INDEX)):
                    tile_row = full_tiles * 256
                    tile_row_start = flat_base + tile_row
                    valid_rows = pl.cast(pl.min(64, n_rows - tile_row), pl.INDEX)
                    h_i8_m64, quant_tid_m64 = gate_up_quant_m64(
                        expert_x, expert_scale, h_route_scale,
                        tile_row_start, local_expert_id, valid_rows, layout_tid,
                        routed_w1, routed_w1_scale, routed_w3, routed_w3_scale,
                    )
                    w2_act_tid = down_proj_m64(
                        h_i8_m64, h_route_scale, tile_row_start, quant_tid_m64, local_expert_id,
                        routed_w2, routed_w2_scale, expert_y,
                    )
                    w2_act_tids[full_tiles] = w2_act_tid
                for tile in pl.parallel(pl.cast(tail_rows == 96, pl.INDEX)):
                    tile_row = full_tiles * 256
                    tile_row_start = flat_base + tile_row
                    valid_rows = pl.cast(pl.min(96, n_rows - tile_row), pl.INDEX)
                    h_i8_m96, quant_tid_m96 = gate_up_quant_m96(
                        expert_x, expert_scale, h_route_scale,
                        tile_row_start, local_expert_id, valid_rows, layout_tid,
                        routed_w1, routed_w1_scale, routed_w3, routed_w3_scale,
                    )
                    w2_act_tid = down_proj_m96(
                        h_i8_m96, h_route_scale, tile_row_start, quant_tid_m96, local_expert_id,
                        routed_w2, routed_w2_scale, expert_y,
                    )
                    w2_act_tids[full_tiles] = w2_act_tid
                for tile in pl.parallel(pl.cast(tail_rows == 128, pl.INDEX)):
                    tile_row = full_tiles * 256
                    tile_row_start = flat_base + tile_row
                    valid_rows = pl.cast(pl.min(128, n_rows - tile_row), pl.INDEX)
                    h_i8_m128, quant_tid_m128 = gate_up_quant_m128(
                        expert_x, expert_scale, h_route_scale,
                        tile_row_start, local_expert_id, valid_rows, layout_tid,
                        routed_w1, routed_w1_scale, routed_w3, routed_w3_scale,
                    )
                    w2_act_tid = down_proj_m128(
                        h_i8_m128, h_route_scale, tile_row_start, quant_tid_m128, local_expert_id,
                        routed_w2, routed_w2_scale, expert_y,
                    )
                    w2_act_tids[full_tiles] = w2_act_tid
                for tile in pl.parallel(pl.cast(tail_rows == 160, pl.INDEX)):
                    tile_row = full_tiles * 256
                    tile_row_start = flat_base + tile_row
                    valid_rows = pl.cast(pl.min(160, n_rows - tile_row), pl.INDEX)
                    h_i8_m160, quant_tid_m160 = gate_up_quant_m160(
                        expert_x, expert_scale, h_route_scale,
                        tile_row_start, local_expert_id, valid_rows, layout_tid,
                        routed_w1, routed_w1_scale, routed_w3, routed_w3_scale,
                    )
                    w2_act_tid = down_proj_m160(
                        h_i8_m160, h_route_scale, tile_row_start, quant_tid_m160, local_expert_id,
                        routed_w2, routed_w2_scale, expert_y,
                    )
                    w2_act_tids[full_tiles] = w2_act_tid
                for tile in pl.parallel(pl.cast(tail_rows == 192, pl.INDEX)):
                    tile_row = full_tiles * 256
                    tile_row_start = flat_base + tile_row
                    valid_rows = pl.cast(pl.min(192, n_rows - tile_row), pl.INDEX)
                    h_i8_m192, quant_tid_m192 = gate_up_quant_m192(
                        expert_x, expert_scale, h_route_scale,
                        tile_row_start, local_expert_id, valid_rows, layout_tid,
                        routed_w1, routed_w1_scale, routed_w3, routed_w3_scale,
                    )
                    w2_act_tid = down_proj_m192(
                        h_i8_m192, h_route_scale, tile_row_start, quant_tid_m192, local_expert_id,
                        routed_w2, routed_w2_scale, expert_y,
                    )
                    w2_act_tids[full_tiles] = w2_act_tid
                for tile in pl.parallel(pl.cast(tail_rows == 224, pl.INDEX)):
                    tile_row = full_tiles * 256
                    tile_row_start = flat_base + tile_row
                    valid_rows = pl.cast(pl.min(224, n_rows - tile_row), pl.INDEX)
                    h_i8_m224, quant_tid_m224 = gate_up_quant_m224(
                        expert_x, expert_scale, h_route_scale,
                        tile_row_start, local_expert_id, valid_rows, layout_tid,
                        routed_w1, routed_w1_scale, routed_w3, routed_w3_scale,
                    )
                    w2_act_tid = down_proj_m224(
                        h_i8_m224, h_route_scale, tile_row_start, quant_tid_m224, local_expert_id,
                        routed_w2, routed_w2_scale, expert_y,
                    )
                    w2_act_tids[full_tiles] = w2_act_tid
                expert_completion_tid = pl.system.task_dummy(deps=[w2_act_tids])
                expert_completion_tids[local_expert_id] = expert_completion_tid

    return prefill_expert_grouped


prefill_expert_grouped = make_prefill_expert_grouped(PREFILL_MOE_GROUPED_TOTAL_CAP)


@pl.jit.inline
def prefill_moe_dispatch(
    indices: pl.Tensor[[PREFILL_MOE_T_TILE, TOPK], pl.INT32],
    x_norm_i8: pl.Tensor[[PREFILL_MOE_T_TILE, D], pl.INT8],
    x_norm_scale: pl.Tensor[[PREFILL_MOE_T_TILE, 1], pl.FP32],
    weights: pl.Tensor[[PREFILL_MOE_T_TILE, TOPK], pl.FP32],
    expert_x_out: pl.Tensor[[PREFILL_MOE_GROUPED_TOTAL_CAP, D], pl.INT8],
    expert_scale_out: pl.Tensor[[PREFILL_MOE_GROUPED_TOTAL_CAP, PREFILL_MOE_EXPERT_SCALE_PAD], pl.FP32],
    expert_counts_out: pl.Tensor[[N_LOCAL, 1], pl.INT32],
    recv_expert_counts_out: pl.Tensor[[N_RANKS, META_SLOTS], pl.INT32],
    send_counts_out: pl.Tensor[[N_RANKS, 1], pl.INT32],
    route_to_packed_out: pl.Tensor[[PREFILL_MOE_ROUTES_PER_SRC, PREFILL_MOE_ROUTE_MAP_PAD], pl.INT32],
    count_target: pld.DistributedTensor[[PREFILL_MOE_FORWARD_SLOTS * N_RANKS, META_SLOTS], pl.INT32],
    count_signal: pld.DistributedTensor[[PREFILL_MOE_FORWARD_SLOTS * N_RANKS, 1], pl.INT32],
    x_target: pld.DistributedTensor[[PREFILL_MOE_FORWARD_SLOTS * PREFILL_MOE_TOTAL_CAP, D], pl.INT8],
    x_signal: pld.DistributedTensor[[PREFILL_MOE_FORWARD_SLOTS * N_RANKS, 1], pl.INT32],
    scale_target: pld.DistributedTensor[[PREFILL_MOE_FORWARD_SLOTS * PREFILL_MOE_TOTAL_CAP, PREFILL_MOE_SCALE_PAD], pl.FP32],
    num_tokens: pl.Scalar[pl.INT32],
    my_rank: pl.Scalar[pl.INT32],
    forward_slot_tid: pl.Scalar[pl.TASK_ID],
    forward_slot: pl.Scalar[pl.INT32],
    forward_epoch: pl.Scalar[pl.INT32],
) -> pl.Scalar[pl.TASK_ID]:
    """Pack active routes, exchange counts and payloads, and form aligned expert slabs."""

    send_expert_counts = pl.create_tensor([N_RANKS, META_SLOTS], dtype=pl.INT32, manual_dep=True)

    x_send = pl.create_tensor([PREFILL_MOE_ROUTES_PER_SRC, D], dtype=pl.INT8, manual_dep=True)
    scale_send = pl.create_tensor([PREFILL_MOE_ROUTES_PER_SRC, PREFILL_MOE_SEND_SCALE_PAD], dtype=pl.FP32, manual_dep=True,)

    partial_counts = pl.create_tensor([PREFILL_COUNT_SHARDS, N_RANKS * N_LOCAL], dtype=pl.INT32)
    packed_offsets = pl.create_tensor([PREFILL_COUNT_SHARDS + 1, N_RANKS * N_LOCAL], dtype=pl.INT32)
    with pl.spmd(PREFILL_COUNT_SHARDS, name_hint="prefill_moe_route_count", allow_early_resolve=True) as partial_count_tid:
        shard = pl.tile.get_block_idx()
        token_begin = shard * PREFILL_COUNT_TOKEN_TILE
        active_tokens = pl.min(PREFILL_MOE_T_TILE, pl.max(pl.cast(num_tokens, pl.INDEX), 0))
        token_rows = pl.min(PREFILL_COUNT_TOKEN_TILE, pl.max(active_tokens - token_begin, 0))
        counts = pl.array.create(N_RANKS * N_LOCAL, pl.INT32)
        for expert_id in pl.range(N_RANKS * N_LOCAL):
            counts[expert_id] = 0
        if token_rows > 0:
            route_indices = pl.tile.load(indices, [token_begin, 0], [PREFILL_COUNT_TOKEN_TILE, 8], valid_shape=[token_rows, TOPK])
            for token in pl.range(token_rows):
                for topk in pl.range(TOPK):
                    route_expert_id = pl.tile.read(route_indices, [token, topk])
                    counts[route_expert_id] = counts[route_expert_id] + 1
        partial_count_row = pl.tile.full([1, N_RANKS * N_LOCAL], dtype=pl.INT32, value=0)
        for expert_id in pl.range(N_RANKS * N_LOCAL):
            pl.tile.write(partial_count_row, [0, expert_id], counts[expert_id])
        pl.tile.store(partial_count_row, [shard, 0], partial_counts)

    with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_moe_route_prefix",
               deps=[partial_count_tid], allow_early_resolve=True) as prefix_tid:
        counts_tile = pl.tile.load(partial_counts, [0, 0], [PREFILL_COUNT_SHARDS, N_RANKS * N_LOCAL])
        offsets_tile = pl.tile.full([PREFILL_COUNT_SHARDS + 1, N_RANKS * N_LOCAL], dtype=pl.INT32, value=0)
        packed_prefix = pl.const(0, pl.INT32)
        for dst in pl.range(N_RANKS):
            rank_total = pl.const(0, pl.INT32)
            for local_e in pl.range(N_LOCAL):
                expert_id = dst * N_LOCAL + local_e
                pl.tile.write(offsets_tile, [PREFILL_COUNT_SHARDS, expert_id], packed_prefix)
                expert_total = pl.const(0, pl.INT32)
                for shard in pl.range(PREFILL_COUNT_SHARDS):
                    pl.tile.write(offsets_tile, [shard, expert_id], packed_prefix)
                    count = pl.tile.read(counts_tile, [shard, expert_id])
                    packed_prefix = packed_prefix + count
                    expert_total = expert_total + count
                pl.write(send_expert_counts, [dst, local_e], expert_total)
                rank_total = rank_total + expert_total
            pl.write(send_counts_out, [dst, 0], rank_total)
        pl.tile.store(offsets_tile, [0, 0], packed_offsets)

    with pl.spmd(PREFILL_COUNT_SHARDS, name_hint="prefill_moe_route_positions", deps=[prefix_tid], allow_early_resolve=True) as count_tid:
        shard = pl.tile.get_block_idx()
        token_begin = shard * PREFILL_COUNT_TOKEN_TILE
        active_tokens = pl.min(PREFILL_MOE_T_TILE, pl.max(pl.cast(num_tokens, pl.INDEX), 0))
        token_rows = pl.min(PREFILL_COUNT_TOKEN_TILE, pl.max(active_tokens - token_begin, 0))
        if token_rows > 0:
            shard_offsets = pl.tile.load(packed_offsets, [shard, 0], [1, N_RANKS * N_LOCAL])
            expert_starts = pl.tile.load(packed_offsets, [PREFILL_COUNT_SHARDS, 0], [1, N_RANKS * N_LOCAL])
            packed_cursor = pl.array.create(N_RANKS * N_LOCAL, pl.INT32)
            destination_prefix = pl.array.create(N_RANKS, pl.INT32)
            for expert_id in pl.range(N_RANKS * N_LOCAL):
                packed_cursor[expert_id] = pl.tile.read(shard_offsets, [0, expert_id])
            for dst in pl.range(N_RANKS):
                destination_prefix[dst] = pl.tile.read(expert_starts, [0, dst * N_LOCAL])
            route_indices = pl.tile.load(indices, [token_begin, 0], [PREFILL_COUNT_TOKEN_TILE, 8], valid_shape=[token_rows, TOPK])
            route_positions = pl.tile.full([PREFILL_COUNT_TOKEN_TILE * TOPK, PREFILL_MOE_ROUTE_MAP_PAD], dtype=pl.INT32, value=0)
            for token in pl.range(token_rows):
                for topk in pl.range(TOPK):
                    route_expert_id = pl.tile.read(route_indices, [token, topk])
                    packed_slot = packed_cursor[route_expert_id]
                    destination = route_expert_id // N_LOCAL
                    return_row = destination * PREFILL_MOE_PEER_CAP + packed_slot - destination_prefix[destination]
                    pl.tile.write(route_positions, [token * TOPK + topk, 0], packed_slot)
                    pl.tile.write(route_positions, [token * TOPK + topk, 1], pl.cast(return_row, pl.INT32))
                    packed_cursor[route_expert_id] = packed_slot + 1
            valid_positions = pl.set_validshape(route_positions, token_rows * TOPK, PREFILL_MOE_ROUTE_MAP_PAD)
            pl.tile.store(valid_positions, [token_begin * TOPK, 0], route_to_packed_out)

    token_scales_row = pl.reshape(x_norm_scale, [1, PREFILL_MOE_T_TILE])
    with pl.spmd(PREFILL_SOURCE_PACK_BLOCKS, name_hint="prefill_moe_dispatch_pack", deps=[count_tid], allow_early_resolve=True,) as pack_tid:
        pack_block = pl.tile.get_block_idx()
        active_tokens = pl.cast(num_tokens, pl.INDEX)
        if active_tokens < 0:
            active_tokens = pl.cast(0, pl.INDEX)
        if active_tokens > PREFILL_MOE_T_TILE:
            active_tokens = pl.cast(PREFILL_MOE_T_TILE, pl.INDEX)
        scale_row = pl.tile.full([1, PREFILL_MOE_SEND_SCALE_PAD], dtype=pl.FP32, value=0.0)
        token_scales = pl.tile.load(token_scales_row, [0, 0], [1, PREFILL_MOE_T_TILE])
        route_weights = pl.tile.load(weights, [0, 0], [PREFILL_MOE_T_TILE, 8], valid_shape=[PREFILL_MOE_T_TILE, TOPK])
        for token in pl.range(pack_block, active_tokens, PREFILL_SOURCE_PACK_BLOCKS):
            route_map = pl.tile.load(route_to_packed_out, [token * TOPK, 0], [TOPK, PREFILL_MOE_ROUTE_MAP_PAD])
            hidden_row = x_norm_i8[token:token + 1, :]
            token_scale = pl.tile.read(token_scales, [0, token])
            for topk in pl.range(TOPK):
                packed_slot = pl.tile.read(route_map, [topk, 0])
                packed_row = pl.cast(packed_slot, pl.INDEX)
                x_send[packed_row:packed_row + 1, :] = hidden_row
                pl.tile.write(scale_row, [0, 0], token_scale)
                pl.tile.write(scale_row, [0, 1], pl.tile.read(route_weights, [token, topk]))
                pl.tile.store(scale_row, [packed_row, 0], scale_send)

    with pl.at(
        level=pl.Level.CORE_GROUP,
        name_hint="prefill_moe_dispatch_count_exchange",
        deps=[prefix_tid, forward_slot_tid],
    ) as count_publish_tid:
        forward_rank = forward_slot * N_RANKS + my_rank
        for dest in pl.range(N_RANKS):
            pld.tensor.put(
                dst=count_target, peer=dest, src=send_expert_counts,
                dst_offsets=[forward_rank, 0], src_offsets=[dest, 0], shape=[1, META_SLOTS],
            )
            if dest != my_rank:
                pld.system.notify(
                    target=count_signal, peer=dest, offsets=[forward_rank, 0],
                    value=1, op=pld.NotifyOp.AtomicAdd,
                )

    with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_moe_count_wait") as count_wait_tid:
        for src in pl.range(N_RANKS):
            if src != my_rank:
                source_slot = forward_slot * N_RANKS + src
                pld.system.defer_wait(signal=count_signal, offsets=[source_slot, 0], expected=forward_epoch, cmp=pld.WaitCmp.Ge)

    with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_moe_count_finalize", deps=[count_publish_tid, count_wait_tid]) as count_exchange_tid:
        for local_e in pl.range(N_LOCAL):
            expert_total = pl.const(0, pl.INT32)
            for src in pl.range(N_RANKS):
                count = pl.read(count_target, [forward_slot * N_RANKS + src, local_e])
                pl.write(recv_expert_counts_out, [src, local_e], count)
                expert_total = expert_total + count
            pl.write(expert_counts_out, [local_e, 0], expert_total)

    with pl.spmd(
        N_RANKS * 4,
        name_hint="prefill_moe_dispatch_payload_put",
        deps=[pack_tid, count_exchange_tid],
        allow_early_resolve=False,
    ) as payload_put_tid:
        transfer_block = pl.tile.get_block_idx()
        dest = transfer_block // 4
        row_group = transfer_block % 4
        n_rows = pl.cast(pl.read(send_counts_out, [dest, 0]), pl.INDEX)
        if n_rows < 0:
            n_rows = pl.cast(0, pl.INDEX)
        if n_rows > PREFILL_MOE_PEER_CAP:
            n_rows = pl.cast(PREFILL_MOE_PEER_CAP, pl.INDEX)
        src_base = pl.cast(0, pl.INDEX)
        for prior_dst in pl.range(dest):
            src_base = src_base + pl.cast(pl.read(send_counts_out, [prior_dst, 0]), pl.INDEX)
        slot_start = pl.cast(forward_slot, pl.INDEX) * PREFILL_MOE_TOTAL_CAP
        dst_base = slot_start + pl.cast(my_rank, pl.INDEX) * PREFILL_MOE_PEER_CAP
        full_rows = (n_rows // PREFILL_DISPATCH_ROW_TILE) * PREFILL_DISPATCH_ROW_TILE
        for row in pl.range(row_group * PREFILL_DISPATCH_ROW_TILE, full_rows, 4 * PREFILL_DISPATCH_ROW_TILE):
            pld.tensor.put(
                dst=x_target,
                peer=dest,
                src=x_send,
                dst_offsets=[dst_base + row, 0],
                src_offsets=[src_base + row, 0],
                shape=[PREFILL_DISPATCH_ROW_TILE, D],
            )
            pld.tensor.put(
                dst=scale_target,
                peer=dest,
                src=scale_send,
                dst_offsets=[dst_base + row, 0],
                src_offsets=[src_base + row, 0],
                shape=[PREFILL_DISPATCH_ROW_TILE, PREFILL_MOE_SCALE_PAD],
            )
        for row in pl.range(full_rows + row_group, n_rows, 4):
            pld.tensor.put(
                dst=x_target,
                peer=dest,
                src=x_send,
                dst_offsets=[dst_base + row, 0],
                src_offsets=[src_base + row, 0],
                shape=[1, D],
            )
            pld.tensor.put(
                dst=scale_target,
                peer=dest,
                src=scale_send,
                dst_offsets=[dst_base + row, 0],
                src_offsets=[src_base + row, 0],
                shape=[1, PREFILL_MOE_SCALE_PAD],
            )

    with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_moe_dispatch_payload_notify", deps=[payload_put_tid]) as payload_notify_tid:
        for peer in pl.range(N_RANKS):
            if peer != my_rank:
                forward_rank = forward_slot * N_RANKS + my_rank
                pld.system.notify(target=x_signal, peer=peer, offsets=[forward_rank, 0], value=1, op=pld.NotifyOp.AtomicAdd,)

    with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_moe_dispatch_payload_wait", deps=[payload_notify_tid]) as payload_exchange_tid:
        for src in pl.range(N_RANKS):
            if src != my_rank:
                source_slot = forward_slot * N_RANKS + src
                pld.system.defer_wait(signal=x_signal, offsets=[source_slot, 0], expected=forward_epoch, cmp=pld.WaitCmp.Ge)

    with pl.spmd(
        N_LOCAL * PREFILL_RESORT_BLOCKS_PER_EXPERT,
        name_hint="prefill_moe_dispatch_resort",
        deps=[count_exchange_tid, payload_exchange_tid],
        allow_early_resolve=False,
    ) as resort_tid:
        resort_block = pl.tile.get_block_idx()
        local_e = resort_block // PREFILL_RESORT_BLOCKS_PER_EXPERT
        row_group = resort_block % PREFILL_RESORT_BLOCKS_PER_EXPERT
        if pl.read(expert_counts_out, [local_e, 0]) > 0:
            expert_scale_row = pl.tile.full([1, PREFILL_MOE_EXPERT_SCALE_PAD], dtype=pl.FP32, value=0.0)

            expert_base = pl.cast(0, pl.INDEX)
            for prior_e in pl.range(local_e):
                prior_rows = pl.cast(pl.read(expert_counts_out, [prior_e, 0]), pl.INDEX)
                prior_tiles = (prior_rows + PREFILL_MOE_GROUPED_EXPERT_TILE - 1) // PREFILL_MOE_GROUPED_EXPERT_TILE
                expert_base = expert_base + prior_tiles * PREFILL_MOE_GROUPED_EXPERT_TILE

            source_prefix = pl.cast(0, pl.INDEX)
            for src in pl.range(N_RANKS):
                source_expert_base = pl.cast(0, pl.INDEX)
                for prior_e in pl.range(local_e):
                    prior_count = pl.cast(pl.read(recv_expert_counts_out, [src, prior_e]), pl.INDEX)
                    source_expert_base = source_expert_base + prior_count
                n_rows = pl.cast(pl.read(recv_expert_counts_out, [src, local_e]), pl.INDEX)
                slot_start = pl.cast(forward_slot, pl.INDEX) * PREFILL_MOE_TOTAL_CAP
                input_base = slot_start + src * PREFILL_MOE_PEER_CAP + source_expert_base
                output_base = expert_base + source_prefix
                full_rows = (n_rows // 16) * 16
                for row in pl.range(row_group * 16, full_rows, PREFILL_RESORT_BLOCKS_PER_EXPERT * 16):
                    input_row = input_base + row
                    output_row = output_base + row
                    expert_x_out[output_row : output_row + 16, :] = x_target[input_row : input_row + 16, :]
                    for inner in pl.range(16):
                        pl.tile.write(expert_scale_row, [0, 0], pl.read(scale_target, [input_row + inner, 0]))
                        pl.tile.write(expert_scale_row, [0, 1], pl.read(scale_target, [input_row + inner, 1]))
                        pl.tile.store(expert_scale_row, [output_row + inner, 0], expert_scale_out)
                for row in pl.range(full_rows + row_group, n_rows, PREFILL_RESORT_BLOCKS_PER_EXPERT):
                    input_row = input_base + row
                    output_row = output_base + row
                    expert_x_out[output_row : output_row + 1, :] = x_target[input_row : input_row + 1, :]
                    pl.tile.write(expert_scale_row, [0, 0], pl.read(scale_target, [input_row, 0]))
                    pl.tile.write(expert_scale_row, [0, 1], pl.read(scale_target, [input_row, 1]))
                    pl.tile.store(expert_scale_row, [output_row, 0], expert_scale_out)
                source_prefix = source_prefix + n_rows

            expert_rows = pl.cast(pl.read(expert_counts_out, [local_e, 0]), pl.INDEX)
            expert_tiles = (expert_rows + PREFILL_MOE_GROUPED_EXPERT_TILE - 1) // PREFILL_MOE_GROUPED_EXPERT_TILE
            aligned_rows = expert_tiles * PREFILL_MOE_GROUPED_EXPERT_TILE
            zero_x = pl.cast(pl.full([1, D], dtype=pl.FP16, value=0.0), pl.INT8, mode="trunc")
            zero_scale = pl.full([1, PREFILL_MOE_EXPERT_SCALE_PAD], dtype=pl.FP32, value=0.0)
            for row in pl.range(expert_rows + row_group, aligned_rows, PREFILL_RESORT_BLOCKS_PER_EXPERT):
                output_row = expert_base + row
                expert_x_out[output_row : output_row + 1, :] = zero_x
                expert_scale_out[output_row : output_row + 1, :] = zero_scale

    return resort_tid


@pl.jit.incore
def prefill_moe_combine_y_put(
    reverse_send_counts: pl.Tensor[[N_RANKS, 1], pl.INT32],
    recv_expert_counts: pl.Tensor[[N_RANKS, N_LOCAL], pl.INT32],
    expert_counts: pl.Tensor[[N_LOCAL, 1], pl.INT32],
    reverse_target: pl.InOut[pld.DistributedTensor[[PREFILL_MOE_TOTAL_CAP, D], pl.BF16]],
    expert_y: pl.Tensor[[PREFILL_MOE_GROUPED_TOTAL_CAP, D], pl.BF16],
    expert_group: pl.Scalar[pl.INDEX],
    my_rank: pl.Scalar[pl.INT32],
):
    """Return one expert group's disjoint compact row intervals to their source ranks."""
    worker = pl.tile.get_block_idx()
    dst_base = pl.cast(my_rank, pl.INDEX) * PREFILL_MOE_PEER_CAP
    for transfer_block in pl.range(worker, N_RANKS * PREFILL_REVERSE_EXPERT_TILE, pl.tile.get_block_num()):
        dest = transfer_block // PREFILL_REVERSE_EXPERT_TILE
        local_e = expert_group * PREFILL_REVERSE_EXPERT_TILE + transfer_block % PREFILL_REVERSE_EXPERT_TILE
        destination_rows = pl.cast(pl.read(reverse_send_counts, [dest, 0]), pl.INDEX)
        destination_rows = pl.min(PREFILL_MOE_PEER_CAP, pl.max(destination_rows, 0))
        send_prefix = pl.cast(0, pl.INDEX)
        expert_base = pl.cast(0, pl.INDEX)
        for prior_e in pl.range(local_e):
            send_prefix = send_prefix + pl.cast(pl.read(recv_expert_counts, [dest, prior_e]), pl.INDEX)
            expert_rows = pl.cast(pl.read(expert_counts, [prior_e, 0]), pl.INDEX)
            expert_tiles = (expert_rows + PREFILL_MOE_GROUPED_EXPERT_TILE - 1) // PREFILL_MOE_GROUPED_EXPERT_TILE
            expert_base = expert_base + expert_tiles * PREFILL_MOE_GROUPED_EXPERT_TILE
        source_prefix = pl.cast(0, pl.INDEX)
        for prior_src in pl.range(dest):
            source_prefix = source_prefix + pl.cast(pl.read(recv_expert_counts, [prior_src, local_e]), pl.INDEX)
        n_rows = pl.cast(pl.read(recv_expert_counts, [dest, local_e]), pl.INDEX)
        n_rows = pl.min(n_rows, pl.max(destination_rows - send_prefix, 0))
        input_base = expert_base + source_prefix
        output_base = dst_base + send_prefix
        if n_rows > 0:
            pld.tensor.put(
                dst=reverse_target, peer=dest, src=expert_y,
                dst_offsets=[output_base, 0], src_offsets=[input_base, 0], shape=[n_rows, D],
                chunk_rows=PREFILL_REVERSE_ROW_TILE, chunk_cols=D, pipeline=True,
            )
    return reverse_target


@pl.jit.inline
def _prefill_moe_reverse_exchange(
    expert_y: pl.Tensor[[PREFILL_MOE_GROUPED_TOTAL_CAP, D], pl.BF16],
    expert_counts: pl.Tensor[[N_LOCAL, 1], pl.INT32],
    recv_expert_counts: pl.Tensor[[N_RANKS, META_SLOTS], pl.INT32],
    reverse_target: pld.DistributedTensor[[PREFILL_MOE_TOTAL_CAP, D], pl.BF16],
    reverse_signal: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    reverse_send_counts: pl.Tensor[[N_RANKS, 1], pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    my_rank: pl.Scalar[pl.INT32],
    expert_tids: pl.Array[N_LOCAL, pl.TASK_ID],
    counts_tid: pl.Scalar[pl.TASK_ID],
) -> pl.Scalar[pl.TASK_ID]:
    reverse_put_tids = pl.array.create(N_LOCAL // PREFILL_REVERSE_EXPERT_TILE, pl.TASK_ID)
    workers = pl.min(N_RANKS * PREFILL_REVERSE_EXPERT_TILE, pl.system.available_aiv_count())
    for expert_group in pl.parallel(N_LOCAL // PREFILL_REVERSE_EXPERT_TILE):
        expert_group_tid = pl.system.task_dummy(deps=[expert_tids[expert_group * PREFILL_REVERSE_EXPERT_TILE + offset] for offset in range(PREFILL_REVERSE_EXPERT_TILE)])
        if False:
            prefill_moe_combine_y_put(
                reverse_send_counts, recv_expert_counts, expert_counts, reverse_target, expert_y, expert_group, my_rank,
            )
        # Groups write disjoint rows. Counts follow the previous wave, and notification joins every put.
        _, reverse_put_tid = pl.spmd_submit(
            self.prefill_moe_combine_y_put,  # noqa: F821 - materialized by @pl.jit
            reverse_send_counts, recv_expert_counts, expert_counts, pl.no_dep(reverse_target),
            expert_y, expert_group, my_rank,
            core_num=workers, deps=[expert_group_tid, counts_tid],
        )
        reverse_put_tids[expert_group] = reverse_put_tid

    with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_moe_combine_y_notify", deps=[reverse_put_tids]) as reverse_notify_tid:
        for peer in pl.range(N_RANKS):
            if peer != my_rank:
                pld.system.notify(target=reverse_signal, peer=peer, offsets=[my_rank, 0], value=1, op=pld.NotifyOp.AtomicAdd,)

    with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_moe_combine_y_wait", deps=[reverse_notify_tid]) as reverse_exchange_tid:
        for src in pl.range(N_RANKS):
            if src != my_rank:
                pld.system.defer_wait(signal=reverse_signal, offsets=[src, 0], expected=epoch, cmp=pld.WaitCmp.Ge)

    return reverse_exchange_tid


@pl.jit.inline
def prefill_moe_combine(
    expert_y: pl.Tensor[[PREFILL_MOE_GROUPED_TOTAL_CAP, D], pl.BF16],
    expert_counts: pl.Tensor[[N_LOCAL, 1], pl.INT32],
    recv_expert_counts: pl.Tensor[[N_RANKS, META_SLOTS], pl.INT32],
    route_to_packed: pl.Tensor[[PREFILL_MOE_ROUTES_PER_SRC, PREFILL_MOE_ROUTE_MAP_PAD], pl.INT32],
    shared_y: pl.Tensor[[PREFILL_MOE_T_TILE, D], pl.BF16],
    ffn_out: pl.Tensor[[PREFILL_MOE_T_TILE, D], pl.BF16],
    reverse_target: pld.DistributedTensor[[PREFILL_MOE_TOTAL_CAP, D], pl.BF16],
    reverse_signal: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
    my_rank: pl.Scalar[pl.INT32],
    dispatch_tid: pl.Scalar[pl.TASK_ID],
    expert_tids: pl.Array[N_LOCAL, pl.TASK_ID],
    stage_token: pl.Tensor[[1], pl.INT32],
    epoch: pl.Scalar[pl.INT32],
) -> pl.Scalar[pl.TASK_ID]:
    """Return weighted expert rows and combine shared output in top-k order."""

    reverse_send_counts = pl.create_tensor([N_RANKS, 1], dtype=pl.INT32, manual_dep=True)

    with pl.at(
        level=pl.Level.CORE_GROUP,
        name_hint="prefill_moe_combine_counts",
        deps=[dispatch_tid],
        allow_early_resolve=True,
    ) as reverse_counts_tid:
        completed_epoch = pl.read(stage_token, [0])
        if completed_epoch >= 0:
            for src in pl.range(N_RANKS):
                source_total = pl.const(0, pl.INT32)
                for local_e in pl.range(N_LOCAL):
                    source_total = source_total + pl.read(recv_expert_counts, [src, local_e])
                pl.write(reverse_send_counts, [src, 0], source_total)

    reverse_exchange_tid = _prefill_moe_reverse_exchange(
        expert_y, expert_counts, recv_expert_counts,
        reverse_target, reverse_signal, reverse_send_counts,
        epoch, my_rank, expert_tids, reverse_counts_tid,
    )

    active_tokens = pl.cast(num_tokens, pl.INDEX)
    if active_tokens < 0:
        active_tokens = pl.cast(0, pl.INDEX)
    if active_tokens > PREFILL_MOE_T_TILE:
        active_tokens = pl.cast(PREFILL_MOE_T_TILE, pl.INDEX)

    with pl.spmd(
        PREFILL_MOE_T_TILE // PREFILL_MOE_FINALIZE_TOKEN_TILE,
        name_hint="prefill_moe_combine_finalize",
        deps=[reverse_exchange_tid],
    ) as finalize_tid:
        token0 = pl.tile.get_block_idx() * PREFILL_MOE_FINALIZE_TOKEN_TILE
        for lane in pl.range(PREFILL_MOE_FINALIZE_TOKEN_TILE):
            token = token0 + lane
            if token < active_tokens:
                acc = pl.cast(shared_y[token : token + 1, :], pl.FP32)
                for topk in pl.range(TOPK):
                    route = token * TOPK + topk
                    return_row = pl.cast(pl.read(route_to_packed, [route, 1]), pl.INDEX)
                    route_y = pl.cast(reverse_target[return_row : return_row + 1, 0:D], pl.FP32)
                    acc = pl.add(acc, route_y)
                ffn_out[token : token + 1, :] = pl.cast(acc, pl.BF16, mode="rint")
            else:
                zero_row = pl.full([1, D], dtype=pl.BF16, value=0.0)
                ffn_out[token : token + 1, :] = zero_row

    return finalize_tid


@pl.jit.inline(auto_scope=False)
def prefill_moe_tile(
    x_mixed: pl.Tensor[[PREFILL_MOE_T_TILE, D], pl.BF16],
    norm_w: pl.Tensor[[D], pl.BF16],
    gate_w: pl.Tensor[[N_EXPERTS_GLOBAL, D], pl.FP32],
    gate_bias: pl.Tensor[[N_EXPERTS_GLOBAL], pl.FP32],
    tid2eid: pl.Tensor[[VOCAB, TOPK], pl.INT32],
    input_ids: pl.Tensor[[PREFILL_MOE_T_TILE], pl.INT64],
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
    ffn_out: pl.Tensor[[PREFILL_MOE_T_TILE, D], pl.BF16],
    recv_meta: pld.DistributedTensor[[PREFILL_MOE_FORWARD_SLOTS * N_RANKS, META_SLOTS], pl.INT32],
    recv_x: pld.DistributedTensor[[PREFILL_MOE_FORWARD_SLOTS * PREFILL_MOE_TOTAL_CAP, D], pl.INT8],
    recv_aux: pld.DistributedTensor[[PREFILL_MOE_FORWARD_SLOTS * PREFILL_MOE_TOTAL_CAP, PREFILL_MOE_SCALE_PAD], pl.FP32],
    arrived: pld.DistributedTensor[[PREFILL_MOE_FORWARD_SLOTS * N_RANKS, 1], pl.INT32],
    data_arrived: pld.DistributedTensor[[PREFILL_MOE_FORWARD_SLOTS * N_RANKS, 1], pl.INT32],
    routed_y_buf: pld.DistributedTensor[[PREFILL_MOE_TOTAL_CAP, D], pl.BF16],
    combine_arrived: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    eplb_mapping: pl.Tensor[[EPLB_BANK_ROWS, N_RANKS], pl.INT32],
    eplb_replicas: pl.Tensor[[EPLB_BANK_ROWS], pl.INT32],
    eplb_load: pl.Tensor[[EPLB_LAYERS, META_SLOTS], pl.INT32],
    eplb_control: pl.Tensor[[2], pl.INT32],
    forward_slot_tid: pl.Scalar[pl.TASK_ID],
    forward_slot: pl.Scalar[pl.INT32],
    forward_epoch: pl.Scalar[pl.INT32],
    stage_token: pl.Tensor[[1], pl.INT32],
    layer_id: pl.Scalar[pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
    my_rank: pl.Scalar[pl.INT32],
    moe_epoch: pl.Scalar[pl.INT32],
    eplb_wave: pl.Scalar[pl.INT32],
) -> pl.Scalar[pl.TASK_ID]:
    """Run one DSpark prefill wave with compact expert-major exchanges."""
    x_norm_i8 = pl.create_tensor([PREFILL_MOE_T_TILE, D], dtype=pl.INT8)
    x_norm_scale = pl.create_tensor([PREFILL_MOE_T_TILE, 1], dtype=pl.FP32, manual_dep=True)
    indices = pl.create_tensor([PREFILL_MOE_T_TILE, TOPK], dtype=pl.INT32)
    weights = pl.create_tensor([PREFILL_MOE_T_TILE, TOPK], dtype=pl.FP32)
    shared_out = pl.create_tensor([PREFILL_MOE_T_TILE, D], dtype=pl.BF16)
    for child in pl.range(PREFILL_MOE_T_TILE // T):
        child_base = child * T
        child_rows = pl.min(T, pl.max(pl.cast(num_tokens, pl.INDEX) - child_base, 0))
        child_tokens = pl.cast(child_rows, pl.INT32)
        child_x = pl.slice(x_mixed, [T, D], [child_base, 0])
        child_ids = pl.slice(input_ids, [T], [child_base])
        child_x_i8 = pl.slice(x_norm_i8, [T, D], [child_base, 0])
        child_scale = pl.slice(x_norm_scale, [T, 1], [child_base, 0])
        child_indices = pl.slice(indices, [T, TOPK], [child_base, 0])
        child_weights = pl.slice(weights, [T, TOPK], [child_base, 0])
        child_shared = pl.slice(shared_out, [T, D], [child_base, 0])
        gate(
            child_x, norm_w, gate_w, gate_bias, layer_id, child_tokens,
            tid2eid, child_ids, child_x_i8, child_scale, child_indices, child_weights,
        )
        if child_rows > 0:
            expert_shared(
                child_x_i8, child_scale,
                shared_w1, shared_w1_scale, shared_w3, shared_w3_scale,
                shared_w2, shared_w2_scale, child_shared,
            )

    expert_counts = pl.create_tensor([N_LOCAL, 1], dtype=pl.INT32)
    recv_expert_counts = pl.create_tensor([N_RANKS, META_SLOTS], dtype=pl.INT32, manual_dep=True)
    send_counts = pl.create_tensor([N_RANKS, 1], dtype=pl.INT32, manual_dep=True)
    route_to_packed = pl.create_tensor([PREFILL_MOE_ROUTES_PER_SRC, PREFILL_MOE_ROUTE_MAP_PAD], dtype=pl.INT32, manual_dep=True)
    grouped_y = pl.create_tensor([PREFILL_MOE_GROUPED_TOTAL_CAP, D], dtype=pl.BF16, manual_dep=True)
    dispatch_tids = pl.array.create(1, pl.TASK_ID)
    expert_tids = pl.array.create(N_LOCAL, pl.TASK_ID)
    # Routing takes an INT32 row marker, never the INT64 token IDs. The wave's
    # num_tokens already excludes CP padding, so every in-range row is valid.
    route_rows = pl.create_tensor([1, PREFILL_MOE_T_TILE], dtype=pl.INT32)
    if EPLB_ENABLED:
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_route_rows"):
            route_ones = pl.tile.full([1, PREFILL_MOE_T_TILE], dtype=pl.INT32, value=1)
            pl.tile.store(route_ones, [0, 0], route_rows)
    physical_indices = prefill_route_eplb(
        indices, eplb_mapping, eplb_replicas, pl.reshape(route_rows, [PREFILL_MOE_T_TILE]), eplb_control,
        layer_id, num_tokens, my_rank,
    )
    with pl.scope():
        grouped_x = pl.create_tensor([PREFILL_MOE_GROUPED_TOTAL_CAP, D], dtype=pl.INT8)
        grouped_scale = pl.create_tensor([PREFILL_MOE_GROUPED_TOTAL_CAP, PREFILL_MOE_EXPERT_SCALE_PAD], dtype=pl.FP32)
        dispatch_tids[0] = prefill_moe_dispatch(
            physical_indices, x_norm_i8, x_norm_scale, weights,
            grouped_x, grouped_scale, expert_counts, recv_expert_counts, send_counts, route_to_packed,
            recv_meta, arrived, recv_x, data_arrived, recv_aux,
            num_tokens, my_rank, forward_slot_tid, forward_slot, forward_epoch,
        )
        prefill_expert_grouped(
            grouped_x, grouped_scale, expert_counts,
            routed_w1, routed_w1_scale, routed_w3, routed_w3_scale, routed_w2, routed_w2_scale,
            grouped_y, expert_tids,
        )
    dispatch_tid = pl.system.task_dummy(deps=[dispatch_tids])
    prefill_export_eplb(expert_counts, eplb_load, eplb_control, layer_id, eplb_wave, dispatch_tid)
    completion_tid = prefill_moe_combine(
        grouped_y, expert_counts, recv_expert_counts, route_to_packed, shared_out, ffn_out,
        routed_y_buf, combine_arrived, num_tokens, my_rank, dispatch_tid, expert_tids, stage_token, moe_epoch,
    )
    return completion_tid


@pl.jit.inline(auto_scope=False)
def prefill_moe_local(
    attn_out_local: pl.Tensor[[PREFILL_LOCAL_T_DYN, HC_MULT, D], pl.FP32],
    hc_ffn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[3], pl.FP32],
    hc_ffn_base: pl.Tensor[[MIX_HC], pl.FP32],
    norm_w: pl.Tensor[[D], pl.BF16],
    gate_w: pl.Tensor[[N_EXPERTS_GLOBAL, D], pl.FP32],
    gate_bias: pl.Tensor[[N_EXPERTS_GLOBAL], pl.FP32],
    tid2eid: pl.Tensor[[VOCAB, TOPK], pl.INT32],
    input_ids_local: pl.Tensor[[PREFILL_LOCAL_T_DYN], pl.INT64],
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
    x_hc_local: pl.Tensor[[PREFILL_LOCAL_T_DYN, HC_MULT, D], pl.FP32],
    x_mixed_local: pl.Tensor[[PREFILL_LOCAL_T_DYN, D], pl.BF16],
    post_ffn_local: pl.Tensor[[PREFILL_LOCAL_T_DYN, HC_MULT], pl.FP32],
    comb_ffn_local: pl.Tensor[[PREFILL_LOCAL_T_DYN, HC_MULT * HC_MULT], pl.FP32],
    ffn_out_local: pl.Tensor[[PREFILL_LOCAL_T_DYN, D], pl.BF16],
    recv_meta: pld.DistributedTensor[[PREFILL_MOE_FORWARD_SLOTS * N_RANKS, META_SLOTS], pl.INT32],
    recv_x: pld.DistributedTensor[[PREFILL_MOE_FORWARD_SLOTS * PREFILL_MOE_TOTAL_CAP, D], pl.INT8],
    recv_aux: pld.DistributedTensor[[PREFILL_MOE_FORWARD_SLOTS * PREFILL_MOE_TOTAL_CAP, PREFILL_MOE_SCALE_PAD], pl.FP32],
    arrived: pld.DistributedTensor[[PREFILL_MOE_FORWARD_SLOTS * N_RANKS, 1], pl.INT32],
    data_arrived: pld.DistributedTensor[[PREFILL_MOE_FORWARD_SLOTS * N_RANKS, 1], pl.INT32],
    routed_y_buf: pld.DistributedTensor[[PREFILL_MOE_TOTAL_CAP, D], pl.BF16],
    combine_arrived: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    stage_done: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    stage_token: pl.Tensor[[1], pl.INT32],
    layer_completion: pl.Tensor[[1], pl.INT32],
    eplb_mapping: pl.Tensor[[EPLB_BANK_ROWS, N_RANKS], pl.INT32],
    eplb_replicas: pl.Tensor[[EPLB_BANK_ROWS], pl.INT32],
    eplb_load: pl.Tensor[[EPLB_LAYERS, META_SLOTS], pl.INT32],
    eplb_control: pl.Tensor[[2], pl.INT32],
    layer_id: pl.Scalar[pl.INT32],
    my_rank: pl.Scalar[pl.INT32],
    group_tokens: pl.Scalar[pl.INT32],
    local_base: pl.Scalar[pl.INT32],
) -> pl.Tensor[[PREFILL_LOCAL_T_DYN, HC_MULT, D], pl.FP32]:
    """Run one local prefill MoE layer."""
    with pl.scope():
        x_mixed_step = x_mixed_local
        post_ffn_step = post_ffn_local
        comb_ffn_step = comb_ffn_local
        if group_tokens > 0:
            _hc_pre_prefill(attn_out_local, hc_ffn_fn, hc_ffn_scale, hc_ffn_base, x_mixed_step, post_ffn_step, comb_ffn_step)

    local_rows = pl.tensor.dim(ffn_out_local, 0)
    # Real rows in this rank's slice of the CP group; the tail is padding.
    local_valid = pl.min(local_rows, pl.max(group_tokens - local_base, 0))
    # Every EP rank participates in every physical wave, including empty groups.
    num_waves = (local_rows + PREFILL_MOE_T_TILE - 1) // PREFILL_MOE_T_TILE
    num_waves_i32 = pl.cast(num_waves, pl.INT32)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_moe_forward_slots_ready") as slots_ready_tid:
        completed_epoch = pl.read(stage_token, [0])
        pl.write(stage_token, [0], completed_epoch)
    forward_retired = pl.array.create(PREFILL_MOE_FORWARD_SLOTS, pl.TASK_ID)
    for slot in pl.range(PREFILL_MOE_FORWARD_SLOTS):
        forward_retired[slot] = slots_ready_tid
    for wave in pl.range(num_waves):
        wave_i32 = pl.cast(wave, pl.INT32)
        wave_id = layer_id * num_waves_i32 + wave_i32
        forward_slot = pl.cast(wave_id % PREFILL_MOE_FORWARD_SLOTS, pl.INT32)
        forward_slot_ready_tid = forward_retired[forward_slot]
        forward_epoch = pl.cast(wave_id // PREFILL_MOE_FORWARD_SLOTS + 1, pl.INT32)
        moe_epoch = wave_id + pl.const(1, pl.INT32)
        with pl.scope():
            ffn_out_step = ffn_out_local
            local_wave_base = wave_i32 * PREFILL_MOE_T_TILE
            # Physical rows in the fixed-capacity wave.
            wave_rows = pl.min(PREFILL_MOE_T_TILE, local_rows - local_wave_base)
            if EPLB_ENABLED:
                # CP padding rows carry no real token; route only this rank's
                # slice of the group's real tokens so they never enter the
                # exchange or the exported expert load. num_waves stays based
                # on the fixed local capacity, so every rank keeps the same
                # wave and collective structure.
                rank_active = pl.max(group_tokens - local_base - local_wave_base, 0)
                wave_rows = pl.min(wave_rows, pl.cast(rank_active, pl.INDEX))
            if group_tokens <= 0:
                wave_rows = pl.cast(0, pl.INDEX)
            wave_rows_i32 = pl.cast(wave_rows, pl.INT32)

            if wave_rows == PREFILL_MOE_T_TILE:
                x_mixed_wave = pl.slice(x_mixed_local, [PREFILL_MOE_T_TILE, D], [local_wave_base, 0])
                input_ids_wave = pl.slice(input_ids_local, [PREFILL_MOE_T_TILE], [local_wave_base])
                ffn_wave = pl.slice(ffn_out_step, [PREFILL_MOE_T_TILE, D], [local_wave_base, 0])
            else:
                x_mixed_wave = pl.create_tensor([PREFILL_MOE_T_TILE, D], dtype=pl.BF16)
                for token in pl.spmd(PREFILL_MOE_T_TILE, name_hint="prefill_moe_hidden_stage"):
                    if token < wave_rows:
                        hidden_token = local_wave_base + token
                        x_mixed_row = x_mixed_local[hidden_token : hidden_token + 1, :]
                        x_mixed_wave[token : token + 1, :] = x_mixed_row
                    else:
                        x_mixed_zero = pl.full([1, D], dtype=pl.BF16, value=0.0)
                        x_mixed_wave[token : token + 1, :] = x_mixed_zero
                input_id_count = pl.tensor.dim(input_ids_local, 0)
                input_ids_rows = pl.reshape(input_ids_local, [input_id_count, 1])
                input_ids_wave_rows = pl.create_tensor([PREFILL_MOE_T_TILE, 1], dtype=pl.INT64)
                for token_block in pl.spmd((PREFILL_MOE_T_TILE + INT64_PER_CACHE_LINE - 1) // INT64_PER_CACHE_LINE, name_hint="prefill_moe_ids_stage_tail"):
                    token_begin = token_block * INT64_PER_CACHE_LINE
                    for token_offset in pl.range(INT64_PER_CACHE_LINE):
                        token = token_begin + token_offset
                        input_id = pl.cast(0, pl.INT64)
                        if token < wave_rows:
                            local_token = local_wave_base + token
                            input_id = pl.read(input_ids_rows, [local_token, 0])
                        if token < PREFILL_MOE_T_TILE:
                            pl.write(input_ids_wave_rows, [token, 0], input_id)
                input_ids_wave = pl.reshape(input_ids_wave_rows, [PREFILL_MOE_T_TILE])
                ffn_wave = pl.create_tensor([PREFILL_MOE_T_TILE, D], dtype=pl.BF16)
            # Local preparation can overlap the preceding EP exchange.
            completion_tid = prefill_moe_tile(
                x_mixed_wave,
                norm_w, gate_w, gate_bias, tid2eid, input_ids_wave,
                routed_w1, routed_w1_scale, routed_w3, routed_w3_scale,
                routed_w2, routed_w2_scale,
                shared_w1, shared_w1_scale, shared_w3, shared_w3_scale,
                shared_w2, shared_w2_scale,
                ffn_wave,
                recv_meta, recv_x, recv_aux,
                arrived, data_arrived, routed_y_buf, combine_arrived,
                eplb_mapping, eplb_replicas, eplb_load, eplb_control,
                forward_slot_ready_tid, forward_slot, forward_epoch,
                stage_token, layer_id, wave_rows_i32, my_rank, moe_epoch,
                wave_i32,
            )
            output_tids = pl.array.create(1, pl.TASK_ID)
            output_tids[0] = completion_tid
            if wave_rows < PREFILL_MOE_T_TILE:
                local_wave_rows = pl.min(PREFILL_MOE_T_TILE, local_rows - local_wave_base)
                with pl.spmd(PREFILL_MOE_T_TILE, name_hint="prefill_moe_output_store_tail", deps=[completion_tid]) as output_store_tail_tid:
                    token = pl.tile.get_block_idx()
                    if token < local_wave_rows:
                        local_token = local_wave_base + token
                        if token < wave_rows:
                            ffn_out_step[local_token : local_token + 1, :] = ffn_wave[token : token + 1, :]
                        else:
                            # Rows the routing clamp dropped still owe the HC
                            # pass and the full-group gather a defined value.
                            ffn_out_zero = pl.full([1, D], dtype=pl.BF16, value=0.0)
                            ffn_out_step[local_token : local_token + 1, :] = ffn_out_zero
                output_tids[0] = output_store_tail_tid
            output_store_tid = pl.system.task_dummy(deps=[output_tids])
            # Publish one globally complete wave before the windows are reused.
            with pl.at(
                level=pl.Level.CORE_GROUP,
                name_hint="prefill_moe_wave_notify",
                deps=[output_store_tid],
            ) as notify_tid:
                for peer in pl.range(N_RANKS):
                    if peer != my_rank:
                        pld.system.notify(
                            target=stage_done, peer=peer, offsets=[my_rank, 0],
                            value=1, op=pld.NotifyOp.AtomicAdd,
                        )

            with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_moe_wave_wait") as wait_tid:
                for peer in pl.range(N_RANKS):
                    if peer != my_rank:
                        pld.system.defer_wait(
                            signal=stage_done, offsets=[peer, 0],
                            expected=moe_epoch, cmp=pld.WaitCmp.Ge,
                        )

            with pl.at(
                level=pl.Level.CORE_GROUP,
                name_hint="prefill_moe_wave_publish",
                deps=[output_store_tid, notify_tid, wait_tid],
            ) as wave_retired_tid:
                pl.write(stage_token, [0], moe_epoch)
            forward_retired[forward_slot] = wave_retired_tid

    with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_moe_layer_complete"):
        completed_epoch = pl.read(stage_token, [0])
        if completed_epoch >= 0:
            pl.write(layer_completion, [0], layer_id + pl.const(1, pl.INT32))

    with pl.scope():
        if group_tokens > 0:
            # Only this rank's real rows are read; the padded tail is zeroed
            # without touching attention, HC-pre, or FFN padding rows.
            hc_post(ffn_out_local, attn_out_local, post_ffn_local, comb_ffn_local, x_hc_local,
                    pl.cast(local_valid, pl.INT32), T_TILE=16)
    return x_hc_local



@pl.jit.inline(auto_scope=False)
def prefill_moe(
    attn_out: pl.Tensor[[PREFILL_GROUP_T_DYN, HC_MULT, D], pl.FP32],
    hc_ffn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[3], pl.FP32],
    hc_ffn_base: pl.Tensor[[MIX_HC], pl.FP32],
    norm_w: pl.Tensor[[D], pl.BF16],
    gate_w: pl.Tensor[[N_EXPERTS_GLOBAL, D], pl.FP32],
    gate_bias: pl.Tensor[[N_EXPERTS_GLOBAL], pl.FP32],
    tid2eid: pl.Tensor[[VOCAB, TOPK], pl.INT32],
    input_ids: pl.Tensor[[PREFILL_LOCAL_T_DYN], pl.INT64],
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
    x_hc: pl.Tensor[[PREFILL_GROUP_T_DYN, HC_MULT, D], pl.FP32],
    x_mixed: pl.Tensor[[PREFILL_GROUP_T_DYN, D], pl.BF16],
    post_ffn: pl.Tensor[[PREFILL_GROUP_T_DYN, HC_MULT], pl.FP32],
    comb_ffn: pl.Tensor[[PREFILL_GROUP_T_DYN, HC_MULT * HC_MULT], pl.FP32],
    ffn_out: pl.Tensor[[PREFILL_LOCAL_T_DYN, D], pl.BF16],
    recv_meta: pld.DistributedTensor[[PREFILL_MOE_FORWARD_SLOTS * N_RANKS, META_SLOTS], pl.INT32],
    recv_x: pld.DistributedTensor[[PREFILL_MOE_FORWARD_SLOTS * PREFILL_MOE_TOTAL_CAP, D], pl.INT8],
    recv_aux: pld.DistributedTensor[[PREFILL_MOE_FORWARD_SLOTS * PREFILL_MOE_TOTAL_CAP, PREFILL_MOE_SCALE_PAD], pl.FP32],
    arrived: pld.DistributedTensor[[PREFILL_MOE_FORWARD_SLOTS * N_RANKS, 1], pl.INT32],
    data_arrived: pld.DistributedTensor[[PREFILL_MOE_FORWARD_SLOTS * N_RANKS, 1], pl.INT32],
    routed_y_buf: pld.DistributedTensor[[PREFILL_MOE_TOTAL_CAP, D], pl.BF16],
    combine_arrived: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    stage_done: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    stage_token: pl.Tensor[[1], pl.INT32],
    layer_completion: pl.Tensor[[1], pl.INT32],
    gather_window: pld.DistributedTensor[[PREFILL_GROUP_CAP, D], pl.BF16],
    gather_signal: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    eplb_mapping: pl.Tensor[[EPLB_BANK_ROWS, N_RANKS], pl.INT32],
    eplb_replicas: pl.Tensor[[EPLB_BANK_ROWS], pl.INT32],
    eplb_load: pl.Tensor[[EPLB_LAYERS, META_SLOTS], pl.INT32],
    eplb_control: pl.Tensor[[2], pl.INT32],
    group_base: pl.Scalar[pl.INT32],
    tp_rank: pl.Scalar[pl.INT32],
    layer_id: pl.Scalar[pl.INT32],
    my_rank: pl.Scalar[pl.INT32],
    group_tokens: pl.Scalar[pl.INT32],
) -> pl.Tensor[[PREFILL_GROUP_T_DYN, HC_MULT, D], pl.FP32]:
    """Materialize one CP-replicated prefill MoE layer."""
    local_rows = pl.tensor.dim(ffn_out, 0)
    local_base = tp_rank * local_rows
    local_end = local_base + local_rows
    attn_out_local = attn_out[local_base : local_end, :, :]
    x_hc_local = x_hc[local_base : local_end, :, :]
    x_mixed_local = x_mixed[local_base : local_end, :]
    post_ffn_local = post_ffn[local_base : local_end, :]
    comb_ffn_local = comb_ffn[local_base : local_end, :]
    prefill_moe_local(
        attn_out_local,
        hc_ffn_fn, hc_ffn_scale, hc_ffn_base,
        norm_w, gate_w, gate_bias, tid2eid, input_ids,
        routed_w1, routed_w1_scale, routed_w3, routed_w3_scale,
        routed_w2, routed_w2_scale,
        shared_w1, shared_w1_scale, shared_w3, shared_w3_scale,
        shared_w2, shared_w2_scale,
        x_hc_local, x_mixed_local, post_ffn_local, comb_ffn_local, ffn_out,
        recv_meta, recv_x, recv_aux, arrived, data_arrived,
        routed_y_buf, combine_arrived, stage_done, stage_token, layer_completion,
        eplb_mapping, eplb_replicas, eplb_load, eplb_control,
        layer_id, my_rank, group_tokens, local_base,
    )
    with pl.scope():
        if group_tokens > 0:
            materialize_ready_tid = pl.system.task_dummy(deps=[])
            hc_full_tid = prefill_cp_materialize_hc_full(
                x_hc_local, x_hc,
                gather_window, gather_signal, group_base, tp_rank, materialize_ready_tid,
            )
            mixed_full_tid = prefill_cp_token_allgather_into(
                x_mixed_local, x_mixed,
                gather_window, gather_signal, group_base, tp_rank, hc_full_tid,
            )
            prefill_cp_materialize_ffn_coeffs(
                post_ffn_local, comb_ffn_local, post_ffn, comb_ffn,
                gather_window, gather_signal, group_base, tp_rank, mixed_full_tid,
            )
    return x_hc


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
    # final output
    x_next: pl.InOut[pl.Tensor[[T, HC_MULT, D], pl.FP32]],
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
    # scalars last: runtime TaskArgs forbids a tensor arg after a scalar arg.
    layer_id: pl.Scalar[pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
    output_tokens: pl.Scalar[pl.INT32],
    my_rank: pl.Scalar[pl.INT32],
    # 1-based MoE call id; multi-layer callers increment it per reused window.
    moe_epoch: pl.Scalar[pl.INT32],
    finalize_moe: pl.Scalar[pl.INT32],
) -> pl.Tensor[[T, HC_MULT, D], pl.FP32]:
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
    )
    if finalize_moe == 1:
        clear_moe_signals(x_next, arrived, data_arrived, combine_arrived)
    return x_next


# Rounds sharing one window allocation. >1 exercises retained-window reuse
# across MoE epochs; the round axis is kept even at 1.
MOE_ROUNDS = 1


@pl.jit.host
def l3_moe(
    x_hc: pl.Tensor[[MOE_ROUNDS, N_RANKS, T, HC_MULT, D], pl.FP32],
    hc_ffn_fn: pl.Tensor[[N_RANKS, MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[N_RANKS, 3], pl.FP32],
    hc_ffn_base: pl.Tensor[[N_RANKS, MIX_HC], pl.FP32],
    norm_w: pl.Tensor[[N_RANKS, D], pl.BF16],
    gate_w: pl.Tensor[[N_RANKS, N_EXPERTS_GLOBAL, D], pl.FP32],
    gate_bias: pl.Tensor[[N_RANKS, N_EXPERTS_GLOBAL], pl.FP32],
    tid2eid: pl.Tensor[[N_RANKS, VOCAB, TOPK], pl.INT32],
    input_ids: pl.Tensor[[MOE_ROUNDS, N_RANKS, T], pl.INT64],
    routed_w1: pl.Tensor[[N_RANKS, N_LOCAL, MOE_INTER, D], pl.INT8],
    routed_w1_scale: pl.Tensor[[N_RANKS, N_LOCAL, MOE_INTER], pl.FP32],
    routed_w3: pl.Tensor[[N_RANKS, N_LOCAL, MOE_INTER, D], pl.INT8],
    routed_w3_scale: pl.Tensor[[N_RANKS, N_LOCAL, MOE_INTER], pl.FP32],
    routed_w2: pl.Tensor[[N_RANKS, N_LOCAL, D, MOE_INTER], pl.INT8],
    routed_w2_scale: pl.Tensor[[N_RANKS, N_LOCAL, D], pl.FP32],
    shared_w1: pl.Tensor[[N_RANKS, MOE_INTER, D], pl.INT8],
    shared_w1_scale: pl.Tensor[[N_RANKS, MOE_INTER], pl.FP32],
    shared_w3: pl.Tensor[[N_RANKS, MOE_INTER, D], pl.INT8],
    shared_w3_scale: pl.Tensor[[N_RANKS, MOE_INTER], pl.FP32],
    shared_w2: pl.Tensor[[N_RANKS, D, MOE_INTER], pl.INT8],
    shared_w2_scale: pl.Tensor[[N_RANKS, D], pl.FP32],
    x_next: pl.InOut[pl.Tensor[[MOE_ROUNDS, N_RANKS, T, HC_MULT, D], pl.FP32]],
    eplb_mapping: pl.Tensor[[N_RANKS, EPLB_BANK_ROWS, N_RANKS], pl.INT32],
    eplb_replicas: pl.Tensor[[N_RANKS, EPLB_BANK_ROWS], pl.INT32],
    eplb_load: pl.InOut[pl.Tensor[[N_RANKS, EPLB_LAYERS, META_SLOTS], pl.INT32]],
    eplb_control: pl.Tensor[[N_RANKS, 2], pl.INT32],
    layer_id: pl.Scalar[pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
    output_tokens: pl.Scalar[pl.INT32],
):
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
                x_next[round_id, r],
                eplb_mapping[r], eplb_replicas[r], eplb_load[r], eplb_control[r],
                recv_meta, recv_x, recv_aux, recv_route, arrived, data_arrived,
                routed_y_buf, combine_arrived,
                layer_id, num_tokens, output_tokens, r, moe_epoch, finalize_moe,
                device=r,
            )


# === Golden + test ==========================================================
def _golden_moe_single(tensors):
    """Per-rank torch reference. Replays the 4 stages on host. Each rank's
    output depends only on its own inputs because the dispatch+combine round-
    trip is r_route-keyed and shape-preserving (test_l3 pattern).

    The per-route result is invariant to the packing layout (each recv row's
    SwiGLU output depends only on that row's own input), so this src-major host
    packing matches the device's per-source-lane cumsum layout by construction."""
    import torch

    from hc_pre import golden_hc_pre
    from hc_post import golden_hc_post
    from gate import golden_gate_core
    from expert_shared import golden_expert_shared
    from expert_routed import golden_expert_routed

    x_next_out = torch.zeros(N_RANKS, T, HC_MULT, D, dtype=torch.float32)
    num_tokens = max(0, min(T, int(tensors.get("num_tokens", T))))

    # Stages 1-2: hc_pre + gate per rank. Rank-independent, so compute once and
    # reuse for both the dispatch replay and each rank's local stages.
    all_post = []
    all_comb = []
    all_indices = []
    all_x_i8 = []
    all_scale = []
    all_weights = []
    for src in range(N_RANKS):
        src_x_mixed = torch.zeros(T, D, dtype=torch.bfloat16)
        src_post = torch.zeros(T, HC_MULT, dtype=torch.float32)
        src_comb = torch.zeros(T, HC_MULT * HC_MULT, dtype=torch.float32)
        golden_hc_pre({
            "x":        tensors["x_hc"][src],
            "hc_fn":    tensors["hc_ffn_fn"][src],
            "hc_scale": tensors["hc_ffn_scale"][src],
            "hc_base":  tensors["hc_ffn_base"][src],
            "x_mixed":  src_x_mixed,
            "post":     src_post,
            "comb":     src_comb,
        })
        src_x_norm_i8 = torch.zeros(T, D, dtype=torch.int8)
        src_x_norm_scale = torch.zeros(T, 1, dtype=torch.float32)
        src_indices = torch.zeros(T, TOPK, dtype=torch.int32)
        src_weights = torch.zeros(T, TOPK, dtype=torch.float32)
        golden_gate_core({
            "x_mixed":      src_x_mixed,
            "norm_w":       tensors["norm_w"][src],
            "gate_w":       tensors["gate_w"][src],
            "gate_bias":    tensors["gate_bias"][src],
            "layer_id":     tensors["layer_id"],
            "num_tokens":   tensors["num_tokens"],
            "tid2eid":      tensors["tid2eid"][src],
            "input_ids":    tensors["input_ids"][src],
            "x_norm_i8":    src_x_norm_i8,
            "x_norm_scale": src_x_norm_scale,
            "indices":      src_indices,
            "weights":      src_weights,
        })
        all_post.append(src_post)
        all_comb.append(src_comb)
        all_indices.append(src_indices)
        all_x_i8.append(src_x_norm_i8)
        all_scale.append(src_x_norm_scale)
        all_weights.append(src_weights)

    # EPLB routing: a logical expert reaches a physical slot through the
    # placement table, with the same seed the device uses. The identity path
    # keeps the logical id as the physical slot.
    eplb_on = EPLB_ENABLED and "eplb_mapping" in tensors
    layer_bank = int(tensors["layer_id"]) % EPLB_LAYERS
    epoch = int(tensors["eplb_control"][0, 0].item()) if eplb_on else 0

    def physical_route(src, t, k, eid):
        if not eplb_on:
            return eid
        row = layer_bank * N_EXPERTS_GLOBAL + eid
        count = int(tensors["eplb_replicas"][src, row].item())
        replica = (t + src * T + k + epoch) % count
        return int(tensors["eplb_mapping"][src, row, replica].item())

    all_physical = []
    for src in range(N_RANKS):
        physical = torch.zeros(T, TOPK, dtype=torch.int32)
        for t in range(num_tokens):
            for k in range(TOPK):
                physical[t, k] = physical_route(src, t, k, int(all_indices[src][t, k].item()))
        all_physical.append(physical)

    # Route counts per (src, dst, physical slot); drives the per-source lane cumsum.
    send_counts = torch.zeros(N_RANKS, N_RANKS, N_LOCAL, dtype=torch.int32)
    for src in range(N_RANKS):
        for t in range(num_tokens):
            for k in range(TOPK):
                slot = int(all_physical[src][t, k].item())
                send_counts[src, slot // N_LOCAL, slot % N_LOCAL] += 1
    if eplb_on:
        load = torch.zeros(N_RANKS, EPLB_LAYERS, META_SLOTS, dtype=torch.int32)
        for dst in range(N_RANKS):
            for loc_e in range(N_LOCAL):
                load[dst, layer_bank, loc_e] = int(send_counts[:, dst, loc_e].sum().item())
        tensors["eplb_load"][:] = load

    # Stages 4-5: dispatch replay + routed expert per dst. Also rank-independent
    # (each recv row's SwiGLU output depends only on that row), so compute once.
    dst_recv_y = {}
    for dst in range(N_RANKS):
        # Pack onto rank dst in src-major order within each local expert — same
        # convention as dispatch's per-source lane cumsum.
        d_recv_x = torch.zeros(N_LOCAL, RECV_MAX, D, dtype=torch.int8)
        d_recv_scale = torch.zeros(N_LOCAL, RECV_MAX, dtype=torch.float32)
        d_recv_w = torch.zeros(N_LOCAL, RECV_MAX, dtype=torch.float32)
        d_recv_count = torch.zeros(N_LOCAL, 1, dtype=torch.int32)
        d_slot_offsets = torch.zeros(N_RANKS, N_LOCAL, dtype=torch.int32)
        d_running = torch.zeros(N_LOCAL, dtype=torch.int32)
        for src in range(N_RANKS):
            d_slot_offsets[src] = d_running.clone()
            d_running = d_running + send_counts[src, dst]
        for e in range(N_LOCAL):
            d_recv_count[e, 0] = int(d_running[e].item())
        for src in range(N_RANKS):
            cursor = torch.zeros(N_LOCAL, dtype=torch.int32)
            for t in range(num_tokens):
                for k in range(TOPK):
                    slot = int(all_physical[src][t, k].item())
                    if slot // N_LOCAL != dst:
                        continue
                    loc_e = slot % N_LOCAL
                    slot = int(d_slot_offsets[src, loc_e].item() + cursor[loc_e].item())
                    cursor[loc_e] += 1
                    d_recv_x[loc_e, slot, :] = all_x_i8[src][t, :]
                    d_recv_scale[loc_e, slot] = float(all_scale[src][t, 0].item())
                    d_recv_w[loc_e, slot] = float(all_weights[src][t, k].item())
        d_recv_y = torch.zeros(N_LOCAL, RECV_MAX, D, dtype=torch.bfloat16)
        golden_expert_routed({
            "recv_x":            d_recv_x,
            "recv_scale_dq":     d_recv_scale,
            "recv_weights":      d_recv_w,
            "recv_expert_count": d_recv_count,
            "routed_w1":         tensors["routed_w1"][dst],
            "routed_w1_scale":   tensors["routed_w1_scale"][dst],
            "routed_w3":         tensors["routed_w3"][dst],
            "routed_w3_scale":   tensors["routed_w3_scale"][dst],
            "routed_w2":         tensors["routed_w2"][dst],
            "routed_w2_scale":   tensors["routed_w2_scale"][dst],
            "recv_y":            d_recv_y,
        })
        dst_recv_y[dst] = d_recv_y

    for r in range(N_RANKS):
        x_norm_i8 = all_x_i8[r]
        x_norm_scale = all_scale[r]
        post_t = all_post[r]
        comb_t = all_comb[r]

        # Stage 3: expert_shared (local)
        sh = torch.zeros(T, D, dtype=torch.bfloat16)
        golden_expert_shared({
            "x_local_i8":       x_norm_i8,
            "x_local_scale_dq": x_norm_scale,
            "num_tokens":       tensors["num_tokens"],
            "shared_w1":        tensors["shared_w1"][r],
            "shared_w1_scale":  tensors["shared_w1_scale"][r],
            "shared_w3":        tensors["shared_w3"][r],
            "shared_w3_scale":  tensors["shared_w3_scale"][r],
            "shared_w2":        tensors["shared_w2"][r],
            "shared_w2_scale":  tensors["shared_w2_scale"][r],
            "sh":               sh,
        })

        # Stage 6: combine — for each (src, t, k) that originated on this
        # rank, find the (loc_e, slot) on rank dst where the SwiGLU result
        # landed, then accumulate by r_route = t*TOPK+k.
        my_routes = []
        for t in range(num_tokens):
            for k in range(TOPK):
                slot = int(all_physical[r][t, k].item())
                dst = slot // N_LOCAL
                loc_e = slot % N_LOCAL
                my_routes.append((t, k, dst, loc_e))

        # Rank r's contribution to dst sits at slot offset
        # Sigma_{s<r} send_counts[s, dst, loc_e] plus a running per-(dst, loc_e)
        # cursor over r's own routes in (t, k) order.
        routed_y_buf_r = torch.zeros(N_ROUTES, D, dtype=torch.bfloat16)
        cursors = {}
        for (t, k, dst, loc_e) in my_routes:
            src_off = int(send_counts[:r, dst, loc_e].sum().item())
            cursor = cursors.get((dst, loc_e), 0)
            cursors[(dst, loc_e)] = cursor + 1
            r_route = t * TOPK + k
            routed_y_buf_r[r_route, :] = dst_recv_y[dst][loc_e, src_off + cursor, :]

        # Stage 7: reduce + sh + hc_post
        acc = sh.float().clone()
        for k in range(TOPK):
            for t in range(num_tokens):
                acc[t, :] += routed_y_buf_r[t * TOPK + k, :].float()
        ffn_out = acc.to(torch.bfloat16)
        if "ffn_out" in tensors:
            tensors["ffn_out"][r].copy_(ffn_out)
        x_next_r = torch.zeros(T, HC_MULT, D, dtype=torch.float32)
        golden_hc_post({
            "x":        ffn_out,
            "residual": tensors["x_hc"][r],
            "post":     post_t,
            "comb":     comb_t,
            "y":        x_next_r,
            "num_tokens": tensors.get("output_tokens", -1),
        })
        x_next_out[r] = x_next_r

    tensors["x_next"][:] = x_next_out


def golden_moe(tensors):
    """Evaluate one MoE layer."""
    _golden_moe_single(tensors)


def golden_moe_rounds(tensors):
    """Evaluate every MoE round."""
    for round_id in range(tensors["x_hc"].shape[0]):
        round_tensors = dict(tensors)
        round_tensors["x_hc"] = tensors["x_hc"][round_id]
        round_tensors["input_ids"] = tensors["input_ids"][round_id]
        round_tensors["x_next"] = tensors["x_next"][round_id]
        _golden_moe_single(round_tensors)


# === Routing profile =========================================================
# Balanced routing hands every expert the same row count, so the per-expert
# receive-tile loop never runs a second tile and neither card carries more rows
# than the other. Production routing is uneven on both axes. The table below is
# one captured decode step's route counts over 256 global experts, inlined so
# this file needs nothing on disk. Of 6321 captured decode steps it is the one
# whose EP2 receive-tile count, over-tile expert count, peak rows and busier-card
# rows all sit at the median.
#   EP2 rows per local expert, sorted, one line per card:
#     card 0: 196 184  88  76  64  52  40  24  24  24  24  24  16  12   4   4  sum 856, 23 tiles
#     card 1: 200 108 108  56  40  32  28  24  20  20  16  12   8   8   0   0  sum 680, 19 tiles
REAL_PROFILE = (
    0, 8, 0, 4, 9, 1, 0, 0, 0, 2, 6, 1, 0, 0, 1, 0,
    0, 0, 0, 1, 0, 0, 0, 0, 6, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 43, 6, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0,
    0, 4, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0,
    0, 6, 1, 0, 0, 5, 0, 1, 4, 0, 0, 0, 0, 0, 2, 0,
    0, 14, 0, 0, 4, 0, 1, 0, 0, 2, 0, 0, 0, 0, 0, 2,
    0, 1, 1, 0, 0, 0, 4, 0, 1, 0, 0, 5, 0, 0, 0, 0,
    1, 0, 9, 0, 3, 0, 3, 0, 2, 40, 0, 0, 0, 1, 3, 0,
    0, 0, 11, 1, 0, 0, 0, 2, 1, 0, 0, 0, 0, 0, 2, 0,
    0, 1, 0, 0, 2, 0, 2, 1, 0, 0, 1, 16, 1, 0, 9, 0,
    0, 0, 3, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 8,
    0, 0, 27, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 3, 1, 1,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 1, 0, 0, 5, 0,
    0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 1, 0, 1,
    48, 0, 0, 1, 0, 0, 0, 1, 0, 2, 0, 0, 3, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0,
)
ROUTING_CHOICES = ("uniform", "balanced", "real")


def _profile_routes(active_tokens):
    """Per-token expert picks reproducing the captured expert-load shape."""
    fold = len(REAL_PROFILE) // N_EXPERTS_GLOBAL
    folded = [sum(REAL_PROFILE[e * fold:(e + 1) * fold]) for e in range(N_EXPERTS_GLOBAL)]
    # Rescale to one rank's route budget. Every rank replays the same shape, so
    # each expert's global row count keeps the captured spread.
    budget = active_tokens * TOPK
    scale = budget / sum(folded)
    exact = [c * scale for c in folded]
    demand = [int(v) for v in exact]
    order = sorted(range(N_EXPERTS_GLOBAL), key=lambda e: exact[e] - demand[e], reverse=True)
    for e in order[: budget - sum(demand)]:
        demand[e] += 1
    assert max(demand) <= active_tokens, "profile routes one token to an expert twice"

    counts = [d * N_RANKS for d in demand]
    tiles = sum((c + RECV_TILE - 1) // RECV_TILE for c in counts)
    over_tile = sum(1 for c in counts if c > RECV_TILE)
    print(f"[moe] routing 'real': {N_EXPERTS_GLOBAL} experts, {N_RANKS * budget} routes, "
          f"rows min={min(counts)} max={max(counts)} "
          f"over_tile={over_tile}/{N_EXPERTS_GLOBAL} recv_tiles={tiles}")
    print(f"[moe] per-expert rows: {counts}")

    # Each token takes the TOPK experts with the most demand left, so they stay
    # distinct and every expert lands on exactly its count.
    routes = []
    for _ in range(active_tokens):
        picked = sorted(range(N_EXPERTS_GLOBAL), key=lambda e: demand[e], reverse=True)[:TOPK]
        for e in picked:
            demand[e] -= 1
        routes.append(picked)
    return routes


# Routed = MXFP4 (gen_routed_weight), shared = MXFP8 (gen_shared_weight). This
# is an integration test whose x_next-equivalent output is dominated by near-zero
# residual+FFN cancellations, so it keeps the smaller *behaviorally-calibrated* magnitude
# (random fixtures blow up the relative metric at the real ~2.5e-2 magnitude); only the
# grid SHAPE (FP4/FP8 discreteness, scale CV) matches the real distribution.
ROUTED_DEQUANT_STD = {"w1": 1.08e-2, "w2": 2.54e-2, "w3": 1.10e-2}
SHARED_DEQUANT_STD = {"w1": 7.65e-3, "w2": 2.39e-2, "w3": 7.39e-3}


@functools.cache
def _routed_weights():
    """Per-rank routed expert weights (different shards), generated once per process."""
    import torch
    from expert_routed import gen_routed_weight

    shapes = {
        "w1": (N_LOCAL, MOE_INTER, D),
        "w3": (N_LOCAL, MOE_INTER, D),
        "w2": (N_LOCAL, D, MOE_INTER),
    }
    weights = {}
    for key, shape in shapes.items():
        per_rank = [gen_routed_weight(shape, ROUTED_DEQUANT_STD[key]) for _ in range(N_RANKS)]
        weights[f"routed_{key}"] = torch.stack([w_i8 for w_i8, _ in per_rank])
        weights[f"routed_{key}_scale"] = torch.stack([w_s for _, w_s in per_rank])
    return weights


@functools.cache
def _shared_weights():
    """Shared expert weights replicated across ranks, generated once per process."""
    from expert_shared import gen_shared_weight

    shapes = {
        "w1": ((MOE_INTER, D), 0.50),
        "w3": ((MOE_INTER, D), 0.50),
        "w2": ((D, MOE_INTER), 0.33),
    }
    weights = {}
    for key, (shape, chan_cv) in shapes.items():
        w_i8, w_s = gen_shared_weight(shape, SHARED_DEQUANT_STD[key], chan_cv=chan_cv)
        weights[f"shared_{key}"] = w_i8.unsqueeze(0).expand(N_RANKS, -1, -1).contiguous()
        weights[f"shared_{key}_scale"] = w_s.unsqueeze(0).expand(N_RANKS, -1).contiguous()
    return weights


def _build_tensor_specs(layer_id, num_tokens, routing, fixture_rounds):
    import torch
    from golden import ScalarSpec, TensorSpec

    retain_round_axis = fixture_rounds is not None
    rounds = fixture_rounds if retain_round_axis else 1

    assert routing in ROUTING_CHOICES, f"--routing must be one of {ROUTING_CHOICES}"
    balanced_routing = routing == "balanced"
    real_routes = None
    if routing == "real":
        assert layer_id < M.num_hash_layers, "the routing profile requires a hash-routing layer"
        real_routes = _profile_routes(max(0, min(T, num_tokens)))

    # Shared (replicated) weights are broadcast across ranks; the routed
    # weights are per-rank shards.
    def init_x_hc():
        value = torch.randn(rounds, N_RANKS, T, HC_MULT, D)
        return value if retain_round_axis else value[0]

    # Real layer-0 hc_ffn scale/base (fn synthetic at real magnitude). A synthetic
    # scale=0.5/base=0 leaves hc_pre post~=1 + near-uniform comb, cancelling the FFN output and
    # hc residual to near-zero in x_next where W8A8 noise blows up the relative tail.
    def init_hc_ffn_fn():
        x = torch.randn(MIX_HC, HC_DIM) * 0.0635
        return x.unsqueeze(0).expand(N_RANKS, -1, -1).contiguous()

    def init_hc_ffn_scale():
        x = torch.tensor([0.11334, 0.035901, 0.058183])
        return x.unsqueeze(0).expand(N_RANKS, -1).contiguous()

    def init_hc_ffn_base():
        x = torch.tensor([
            2.4153, -2.0252, -2.0019, -2.1947,
            -1.5430, -3.0228, -6.8248, 0.5894,
            2.1916, -7.2132, -3.0938, -2.1119,
            -3.0161, 3.3293, -3.2224, -4.0226,
            -2.0428, -3.3478, 3.0893, -3.4166,
            -1.8144, -3.8147, -3.1307, 1.7862,
        ])
        return x.unsqueeze(0).expand(N_RANKS, -1).contiguous()

    def init_norm_w():
        x = torch.ones(D)
        return x.unsqueeze(0).expand(N_RANKS, -1).contiguous()

    def init_gate_w():
        x = torch.randn(N_EXPERTS_GLOBAL, D) / D ** 0.5
        return x.unsqueeze(0).expand(N_RANKS, -1, -1).contiguous()

    def init_gate_bias():
        x = torch.zeros(N_EXPERTS_GLOBAL)
        return x.unsqueeze(0).expand(N_RANKS, -1).contiguous()

    def init_tid2eid():
        if balanced_routing:
            token_ids = torch.arange(VOCAB, dtype=torch.int64).unsqueeze(1)
            topk_slots = torch.arange(TOPK, dtype=torch.int64).unsqueeze(0)
            x = (token_ids * TOPK + topk_slots) % N_EXPERTS_GLOBAL
            return x.to(torch.int32).unsqueeze(0).expand(N_RANKS, -1, -1).contiguous()
        # Distinct experts per token (sample without replacement) like real top-k,
        # so the route-keyed distributed combine stays unambiguous.
        x = torch.argsort(torch.rand(VOCAB, N_EXPERTS_GLOBAL), dim=1)[:, :TOPK].to(torch.int32)
        if real_routes is not None:
            x[:len(real_routes)] = torch.tensor(real_routes, dtype=torch.int32)
        return x.unsqueeze(0).expand(N_RANKS, -1, -1).contiguous()

    def init_input_ids():
        if balanced_routing:
            # Active tokens across ranks consume consecutive tid2eid rows, making
            # their route ids one contiguous round-robin sequence over experts.
            round_starts = torch.arange(rounds, dtype=torch.int64).view(rounds, 1, 1)
            rank_starts = torch.arange(N_RANKS, dtype=torch.int64).view(1, N_RANKS, 1)
            token_offsets = torch.arange(T, dtype=torch.int64).view(1, 1, T)
            round_offsets = round_starts * N_RANKS
            stream_indices = round_offsets + rank_starts
            stream_starts = stream_indices * num_tokens
            value = stream_starts + token_offsets
            return value if retain_round_axis else value[0]
        if real_routes is not None:
            # Every rank replays the same profile, so they share one id block.
            value = torch.arange(T, dtype=torch.int64).view(1, 1, T).expand(rounds, N_RANKS, T)
            value = value.contiguous()
            return value if retain_round_axis else value[0]
        # Distinct per-rank token streams.
        value = torch.randint(0, VOCAB, (rounds, N_RANKS, T), dtype=torch.int64)
        return value if retain_round_axis else value[0]

    if balanced_routing:
        assert layer_id < M.num_hash_layers, "balanced routing requires a hash-routing layer"

    x_hc_shape = [N_RANKS, T, HC_MULT, D]
    input_ids_shape = [N_RANKS, T]
    if retain_round_axis:
        x_hc_shape = [rounds, *x_hc_shape]
        input_ids_shape = [rounds, *input_ids_shape]

    # EPLB fixtures: a non-identity placement with redundant slots, distinct per
    # bank, plus the per-call route epoch that feeds replica selection. The
    # identity path ignores them.
    physical_slots = N_LOCAL * N_RANKS
    if physical_slots < N_EXPERTS_GLOBAL:
        raise ValueError("EPLB routing validation needs at least one slot per logical expert")
    placement = torch.zeros(EPLB_LAYERS, N_EXPERTS_GLOBAL, N_RANKS, dtype=torch.int32)
    replica_counts = torch.zeros(EPLB_LAYERS, N_EXPERTS_GLOBAL, dtype=torch.int32)
    for bank in range(EPLB_LAYERS):
        face = (torch.arange(physical_slots) + bank) % N_EXPERTS_GLOBAL
        for expert in range(N_EXPERTS_GLOBAL):
            slots = torch.nonzero(face == expert).flatten()
            placement[bank, expert, :slots.numel()] = slots
            replica_counts[bank, expert] = slots.numel()
    placement = placement.reshape(EPLB_LAYERS * N_EXPERTS_GLOBAL, N_RANKS)
    replica_counts = replica_counts.reshape(-1)
    if int(replica_counts.max()) > N_RANKS:
        raise ValueError("A bank row cannot host more replicas than the placement table's rank axis")

    def init_eplb_mapping():
        return placement.unsqueeze(0).expand(N_RANKS, -1, -1).contiguous()

    def init_eplb_replicas():
        return replica_counts.unsqueeze(0).expand(N_RANKS, -1).contiguous()

    def init_eplb_control():
        control = torch.zeros(N_RANKS, 2, dtype=torch.int32)
        control[:, 0] = 1  # route epoch
        control[:, 1] = 1  # publish per-slot loads
        return control

    specs = [
        TensorSpec("x_hc", x_hc_shape, torch.float32, init_value=init_x_hc),
        TensorSpec("hc_ffn_fn",     [N_RANKS, MIX_HC, HC_DIM],       torch.float32,  init_value=init_hc_ffn_fn),
        TensorSpec("hc_ffn_scale",  [N_RANKS, 3],                    torch.float32,  init_value=init_hc_ffn_scale),
        TensorSpec("hc_ffn_base",   [N_RANKS, MIX_HC],               torch.float32,  init_value=init_hc_ffn_base),
        TensorSpec("norm_w",        [N_RANKS, D],                    torch.bfloat16,  init_value=init_norm_w),
        TensorSpec("gate_w",        [N_RANKS, N_EXPERTS_GLOBAL, D],  torch.float32,  init_value=init_gate_w),
        TensorSpec("gate_bias",     [N_RANKS, N_EXPERTS_GLOBAL],     torch.float32,  init_value=init_gate_bias),
        TensorSpec("tid2eid",       [N_RANKS, VOCAB, TOPK],          torch.int32,    init_value=init_tid2eid),
        TensorSpec("input_ids", input_ids_shape, torch.int64, init_value=init_input_ids),
        TensorSpec("routed_w1",        [N_RANKS, N_LOCAL, MOE_INTER, D], torch.int8,    init_value=lambda: _routed_weights()["routed_w1"]),
        TensorSpec("routed_w1_scale",  [N_RANKS, N_LOCAL, MOE_INTER],    torch.float32, init_value=lambda: _routed_weights()["routed_w1_scale"]),
        TensorSpec("routed_w3",        [N_RANKS, N_LOCAL, MOE_INTER, D], torch.int8,    init_value=lambda: _routed_weights()["routed_w3"]),
        TensorSpec("routed_w3_scale",  [N_RANKS, N_LOCAL, MOE_INTER],    torch.float32, init_value=lambda: _routed_weights()["routed_w3_scale"]),
        TensorSpec("routed_w2",        [N_RANKS, N_LOCAL, D, MOE_INTER], torch.int8,    init_value=lambda: _routed_weights()["routed_w2"]),
        TensorSpec("routed_w2_scale",  [N_RANKS, N_LOCAL, D],            torch.float32, init_value=lambda: _routed_weights()["routed_w2_scale"]),
        TensorSpec("shared_w1",        [N_RANKS, MOE_INTER, D],          torch.int8,    init_value=lambda: _shared_weights()["shared_w1"]),
        TensorSpec("shared_w1_scale",  [N_RANKS, MOE_INTER],             torch.float32, init_value=lambda: _shared_weights()["shared_w1_scale"]),
        TensorSpec("shared_w3",        [N_RANKS, MOE_INTER, D],          torch.int8,    init_value=lambda: _shared_weights()["shared_w3"]),
        TensorSpec("shared_w3_scale",  [N_RANKS, MOE_INTER],             torch.float32, init_value=lambda: _shared_weights()["shared_w3_scale"]),
        TensorSpec("shared_w2",        [N_RANKS, D, MOE_INTER],          torch.int8,    init_value=lambda: _shared_weights()["shared_w2"]),
        TensorSpec("shared_w2_scale",  [N_RANKS, D],                     torch.float32, init_value=lambda: _shared_weights()["shared_w2_scale"]),
        # The standalone InOut fixture must expose unwritten rows in the device result.
        TensorSpec("x_next", x_hc_shape, torch.float32,
                   init_value=float("nan") if retain_round_axis else None),
        TensorSpec("eplb_mapping", [N_RANKS, EPLB_BANK_ROWS, N_RANKS], torch.int32, init_value=init_eplb_mapping),
        TensorSpec("eplb_replicas", [N_RANKS, EPLB_BANK_ROWS], torch.int32, init_value=init_eplb_replicas),
        TensorSpec("eplb_load", [N_RANKS, EPLB_LAYERS, META_SLOTS], torch.int32,
                   init_value=lambda: torch.zeros(N_RANKS, EPLB_LAYERS, META_SLOTS, dtype=torch.int32)),
        TensorSpec("eplb_control", [N_RANKS, 2], torch.int32, init_value=init_eplb_control),
        ScalarSpec("layer_id",         torch.int32,                      layer_id),
        ScalarSpec("num_tokens",       torch.int32,                      num_tokens),
    ]

    # Keep the static weight parameters device-resident (child_memory), sharded
    # per rank: each shard is a leading-dim-stacked [N_RANKS, *tail] tensor sliced
    # as weight[r] and dispatched to device=r; resident="stacked" uploads shard r
    # to card r once and reuses it across dispatches, skipping the per-dispatch
    # H2D/D2H. Covers the routed/shared expert weights and their scales, the gate,
    # the HC-FFN constants, the RMSNorm gamma, and the static tid2eid route table —
    # but NOT the per-step activation (x_hc), per-step input_ids, or the output.
    # All resident names are pure inputs, so the flag is always valid.
    RESIDENT_WEIGHT_NAMES = frozenset([
        "hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base", "norm_w",
        "gate_w", "gate_bias", "tid2eid",
        "routed_w1", "routed_w1_scale", "routed_w3", "routed_w3_scale",
        "routed_w2", "routed_w2_scale",
        "shared_w1", "shared_w1_scale", "shared_w3", "shared_w3_scale",
        "shared_w2", "shared_w2_scale",
    ])
    for spec in specs:
        if spec.name in RESIDENT_WEIGHT_NAMES:
            spec.resident = "stacked"

    return specs


def build_tensor_specs(layer_id=0, num_tokens=T, routing="uniform"):
    return _build_tensor_specs(layer_id, num_tokens, routing, fixture_rounds=None)


def build_rounds_tensor_specs(layer_id=0, num_tokens=T, routing="uniform", output_tokens=-1):
    import torch
    from golden import ScalarSpec

    specs = _build_tensor_specs(layer_id, num_tokens, routing, fixture_rounds=MOE_ROUNDS)
    specs.append(ScalarSpec("output_tokens", torch.int32, output_tokens))
    return specs


def _compare_moe_output(actual, expected, **kwargs):
    from golden import ratio_reldiff

    rows = int(kwargs["inputs"]["output_tokens"])
    # x_next has leading round and rank axes. Exclude padded rows from the error ratio.
    compare = ratio_reldiff(
        diff_thd=3e-3, pct_thd=0.05,
        valid_rows=rows if rows >= 0 else None, valid_axis=2, zero_tail=rows >= 0,
    )
    return compare(actual, expected, **kwargs)


if __name__ == "__main__":
    import argparse

    from golden import run

    parser = argparse.ArgumentParser()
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
