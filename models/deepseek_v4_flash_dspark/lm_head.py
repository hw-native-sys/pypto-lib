# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: devices=2
"""DeepSeek-V4 Flash DSpark LM head: fused matmul+push projection with DP-owned hidden and TP vocab shards."""

from math import gcd
import sys

import pypto.language as pl
import pypto.language.distributed as pld
from pypto.ir import DistributedConfig

from bf16_nz_pack import NZ_C0, NZ_PACK_COLS, NZ_PACK_ROWS, NZ_PACK_WORDS, bf16_nz_pack_indices, pack_bf16_nz_chunk
from config import FLASH as M, FP32_NEG_INF, MOE_TOKENS


T_DYN = pl.dynamic("LM_HEAD_T_DYN")

# model config
D = M.hidden_size
# Rows one owner projects: the TP group splits the step across its ranks, so a
# rank carries exactly the tokens it owns through MoE and the group window holds
# exactly one step. Taken from config rather than derived from TP, which the
# forward entries rewrite at import before this module loads.
MAX_LOGIT_ROWS, VOCAB = globals().get("_projection_fixture_shape", (MOE_TOKENS, M.vocab_size))

# parallelism
_TP_CHOICES = (1, 2, 4, 8, 16)
_DP_CHOICES = (1, 2, 4, 8, 16)
_TP_DEFAULT = 2


def _parse_int_argv(name, default=None):
    for i, tok in enumerate(sys.argv):
        if tok == name and i + 1 < len(sys.argv):
            return int(sys.argv[i + 1])
        if tok.startswith(f"{name}="):
            return int(tok.split("=", 1)[1])
    return default


# Vocabulary sharding and owner groups use an independent head TP.
TP_SIZE: int = _parse_int_argv("--lm-head-tp", _parse_int_argv("--tp", _TP_DEFAULT))
DP_SIZE: int = _parse_int_argv("--dp", 1)
# --dp describes the standalone head fixture; --ep is the composed model world.
WORLD_SIZE = _parse_int_argv("--ep", TP_SIZE * DP_SIZE)
if TP_SIZE not in _TP_CHOICES:
    raise ValueError(f"LM-head TP must be one of {_TP_CHOICES}, got {TP_SIZE}")
if WORLD_SIZE <= 0 or WORLD_SIZE % TP_SIZE:
    raise ValueError(f"world size {WORLD_SIZE} must be a positive multiple of LM-head TP={TP_SIZE}")
if VOCAB % TP_SIZE:
    raise ValueError(f"vocab size {VOCAB} must be divisible by LM-head TP={TP_SIZE}")
VOCAB_PER_TP = VOCAB // TP_SIZE

GROUP_LOGIT_ROWS = TP_SIZE * MAX_LOGIT_ROWS
TEST_TOKENS = 2 * MAX_LOGIT_ROWS  # standalone fixture: hidden rows per card

# tiling
FUSED_K_TILE = 256
FUSED_VOCAB_TILE = 128
AIV_LANES = 2
C2V_SLOTS = 2
# Pair two owners so both AIV lanes can reuse the same Cube weight panel.
# Each C->V slot reserves the full FP32 output tile in the 192 KiB vector UB.
PAIRED_ROWS = AIV_LANES * MAX_LOGIT_ROWS
SINGLE_OWNER_ROW_TILE = 128
MM_ROW_TILE = gcd(MAX_LOGIT_ROWS, SINGLE_OWNER_ROW_TILE)
if (
    TP_SIZE % AIV_LANES == 0
    and MAX_LOGIT_ROWS % 32 == 0
    and C2V_SLOTS * PAIRED_ROWS * FUSED_VOCAB_TILE * 4 <= 192 * 1024
):
    MM_ROW_TILE = PAIRED_ROWS
HIDDEN_GATHER_TILE = 1024
HIDDEN_GATHER_ROW_TILE = gcd(GROUP_LOGIT_ROWS, min(GROUP_LOGIT_ROWS, 64))
PUSH_ROW_TILE = gcd(MAX_LOGIT_ROWS, 16)  # rows pushed per dispatch_push block (fewer, larger ring puts)
LOGITS_GATHER_ROW_TILE = gcd(MAX_LOGIT_ROWS, 8)
LOGITS_COMM_TILE = 2048
# Greedy sampling scans each row as a [GREEDY_BLOCK_ROWS, GREEDY_ROW_WIDTH] grid.
# 8 rows keeps a reduction result at 32 B; alloc_tile rejects the 4 B a [1, 1] gives.
GREEDY_ROW_WIDTH = 808
GREEDY_BLOCK_ROWS = 8
SAMPLED_IDS_PAD = 8
FUSED_LM_HEAD_CORES = 24
NZ_GATHER_WORKERS = FUSED_LM_HEAD_CORES * AIV_LANES
VOCAB_TAIL = VOCAB_PER_TP % FUSED_VOCAB_TILE
VOCAB_FULL_TILES = VOCAB_PER_TP // FUSED_VOCAB_TILE
LOGITS_COMM_TAIL = VOCAB_PER_TP % LOGITS_COMM_TILE
N_LOGITS_COMM_TILES = VOCAB_PER_TP // LOGITS_COMM_TILE
LOGITS_COMM_BLOCKS = min(FUSED_LM_HEAD_CORES * AIV_LANES, N_LOGITS_COMM_TILES + (1 if LOGITS_COMM_TAIL != 0 else 0))
LOGITS_TAIL_BLOCK = N_LOGITS_COMM_TILES % LOGITS_COMM_BLOCKS
GREEDY_GRID_ROWS = VOCAB // GREEDY_ROW_WIDTH
GREEDY_BLOCK_SPAN = GREEDY_BLOCK_ROWS * GREEDY_ROW_WIDTH
GRAMMAR_LOOKUP_WIDTH = 816  # 808 logits plus the 32-byte int16 tile alignment.
GRAMMAR_SEGMENT_WORDS = 64  # 808 bits plus aligned padding per scan lane.
# 2^30: above every vocab id, clear of int32 overflow once a block base is added.
GREEDY_INDEX_SENTINEL = 1073741824
DONE_VALUE = 1
LM_HEAD_RING_HEAP = 1 << 30

assert GROUP_LOGIT_ROWS % MM_ROW_TILE == 0, "row blocks must cover the group exactly"
assert MAX_LOGIT_ROWS % PUSH_ROW_TILE == 0, "row block must cover whole rows"
assert MAX_LOGIT_ROWS % LOGITS_GATHER_ROW_TILE == 0, "logits row blocks must cover whole rows"
# TP1 notifies nobody, so its empty peer loop needs no lane pairing.
assert TP_SIZE == 1 or TP_SIZE % AIV_LANES == 0, "peer owners must pair across the AIV lanes"
assert GREEDY_BLOCK_ROWS * 4 % 32 == 0, "reduction result must clear the 32 B column floor"
assert GREEDY_ROW_WIDTH * 4 % 32 == 0, "block row must clear the 32 B row floor"
assert VOCAB < GREEDY_INDEX_SENTINEL, "sentinel must lose every row_min against a real id"


@pl.jit.inline(auto_scope=False)
def _gather_hidden_nd(
    hidden_window: pld.DistributedTensor[[GROUP_LOGIT_ROWS, D], pl.BF16],
    wait_tid: pl.Scalar[pl.TASK_ID],
    push_tid: pl.Scalar[pl.TASK_ID],
    OUTPUT_ROWS: pl.constexpr,
    GATHER_ROWS: pl.constexpr,
):
    owner_hiddens = pl.create_tensor([TP_SIZE * OUTPUT_ROWS, D], dtype=pl.BF16)
    with pl.spmd(
        ((TP_SIZE * OUTPUT_ROWS) // GATHER_ROWS) * (D // HIDDEN_GATHER_TILE),
        name_hint="lm_head_dispatch_gather",
        deps=[wait_tid, push_tid],
    ) as _dgather_tid:
        gblock = pl.tile.get_block_idx()
        gk0 = (gblock % (D // HIDDEN_GATHER_TILE)) * HIDDEN_GATHER_TILE
        gr0 = (gblock // (D // HIDDEN_GATHER_TILE)) * GATHER_ROWS
        owner_hiddens[gr0 : gr0 + GATHER_ROWS, gk0 : gk0 + HIDDEN_GATHER_TILE] = hidden_window[
            gr0 : gr0 + GATHER_ROWS, gk0 : gk0 + HIDDEN_GATHER_TILE
        ]

    return owner_hiddens, _dgather_tid


@pl.jit.inline
def _pack_hidden_block(
    hidden_window: pld.DistributedTensor[[GROUP_LOGIT_ROWS, D], pl.BF16],
    packed: pl.Tensor,
    block: pl.Scalar[pl.INDEX],
    indices: pl.Tile[[1, NZ_PACK_WORDS], pl.INT32],
    tmp: pl.Tile[[1, NZ_PACK_WORDS], pl.INT32],
):
    row = (block // (D // NZ_PACK_COLS)) * NZ_PACK_ROWS
    k0 = (block % (D // NZ_PACK_COLS)) * NZ_PACK_COLS
    nd = pl.load(hidden_window, [row, k0], [NZ_PACK_ROWS, NZ_PACK_COLS], target_memory=pl.Mem.Vec)
    nz = pack_bf16_nz_chunk(nd, indices, tmp)
    pl.store(nz, [k0 // NZ_C0, row * NZ_C0], packed)


@pl.jit.inline(auto_scope=False)
def _gather_hidden_nz(
    hidden_window: pld.DistributedTensor[[GROUP_LOGIT_ROWS, D], pl.BF16],
    wait_tid: pl.Scalar[pl.TASK_ID],
    push_tid: pl.Scalar[pl.TASK_ID],
    OUTPUT_ROWS: pl.constexpr,
    GATHER_ROWS: pl.constexpr,
):
    owner_hiddens = pl.create_tensor([TP_SIZE * OUTPUT_ROWS, D], dtype=pl.BF16, layout=pl.NZ)
    raw = pl.reshape(owner_hiddens, [TP_SIZE * OUTPUT_ROWS * D])
    packed = pl.reshape(raw, [D // NZ_C0, TP_SIZE * OUTPUT_ROWS * NZ_C0])
    blocks = (TP_SIZE * OUTPUT_ROWS // NZ_PACK_ROWS) * (D // NZ_PACK_COLS)
    with pl.spmd(
        pl.min(blocks, NZ_GATHER_WORKERS),
        name_hint="lm_head_dispatch_gather",
        deps=[wait_tid, push_tid],
    ) as _dgather_tid:
        block = pl.tile.get_block_idx()
        indices = bf16_nz_pack_indices()
        tmp = pl.tile.create([1, NZ_PACK_WORDS], dtype=pl.INT32, target_memory=pl.Mem.Vec)
        _pack_hidden_block(hidden_window, packed, block, indices, tmp)
        if blocks > NZ_GATHER_WORKERS:
            for extra in pl.range(block + NZ_GATHER_WORKERS, blocks, NZ_GATHER_WORKERS):
                _pack_hidden_block(hidden_window, packed, extra, indices, tmp)

    return owner_hiddens, _dgather_tid


# Packing pays off when the projection pairs two owners or processes at least
# four full row tiles per owner. Compact draft prefixes are also NZ-row aligned.
_USE_NZ_GATHER = (
    TP_SIZE == 2
    and MAX_LOGIT_ROWS % NZ_PACK_ROWS == 0
    and D % NZ_PACK_COLS == 0
    and (
        MM_ROW_TILE == PAIRED_ROWS
        or (MM_ROW_TILE == SINGLE_OWNER_ROW_TILE and MAX_LOGIT_ROWS >= 4 * SINGLE_OWNER_ROW_TILE)
    )
)
gather_head_hidden = _gather_hidden_nz if _USE_NZ_GATHER else _gather_hidden_nd


@pl.jit.inline(auto_scope=False)
def project_lm_head_rows(
    hidden_states: pl.Tensor,
    lm_head_weight: pl.Tensor[[VOCAB_PER_TP, D], pl.BF16, pl.NZ],
    logit_row_indices: pl.Tensor[[MAX_LOGIT_ROWS], pl.INT32],
    logits: pl.Tensor[[MAX_LOGIT_ROWS, VOCAB], pl.FP32],
    hidden_window: pld.DistributedTensor[[GROUP_LOGIT_ROWS, D], pl.BF16],
    hidden_done: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    logits_window: pld.DistributedTensor[[MAX_LOGIT_ROWS, VOCAB], pl.FP32],
    logits_done: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    group_base: pl.Scalar[pl.INT32],
    tp_rank: pl.Scalar[pl.INT32],
    done_epoch: pl.Scalar[pl.INT32],
    hidden_ready_tid: pl.Scalar[pl.TASK_ID],
    OUTPUT_ROWS: pl.constexpr,
    ROW_TILE: pl.constexpr,
    GATHER_ROWS: pl.constexpr,
    SKIP_EMPTY_OWNERS: pl.constexpr,
) -> tuple[
    pl.Tensor[[MAX_LOGIT_ROWS, VOCAB], pl.FP32],
    pl.Scalar[pl.TASK_ID],
]:
    """Project each owner's output prefix and zero the remaining public logit rows."""
    # Scratch is allocated just outside the scope that first writes it: a
    # create_tensor inside a pl.at yields a tile, not a GM tensor view.
    selected_hidden = pl.create_tensor([OUTPUT_ROWS, D], dtype=pl.BF16)
    if SKIP_EMPTY_OWNERS:
        owner_header = pl.create_tensor([1, 16], dtype=pl.BF16)
        owner_flags = pl.create_tensor([TP_SIZE], dtype=pl.INT32)

    # Publish this card's logit rows into every group member's window slot: the
    # window holds one slot per group member and each card writes only its own,
    # `tp_rank * OUTPUT_ROWS`. One block per logit row, one [1, D] put per peer.
    # One block per PUSH_ROW_TILE rows: PUSH_ROW_TILE-row ring puts instead
    # of one [1, D] put per row. This cuts the per-dispatch put and notify
    # counts (512 -> 32 per card) to the MTP fixture's scale; the earlier
    # per-row form stalled lm_head_dispatch_gather on persistent re-dispatch
    # (SCHEDULER_TIMEOUT S1 with the gather task's core never exiting).
    with pl.spmd(
        OUTPUT_ROWS // PUSH_ROW_TILE,
        name_hint="lm_head_dispatch_push",
        deps=[hidden_ready_tid],
    ) as _dispatch_push_tid:
        blk = pl.tile.get_block_idx()
        r0 = blk * PUSH_ROW_TILE
        hidden_rows = pl.tensor.dim(hidden_states, 0)
        for i in pl.range(PUSH_ROW_TILE):
            row = r0 + i
            source_row_raw = pl.read(logit_row_indices, [row])
            # Clamp so the load address is always inside hidden_states even if a
            # caller hands over a stale index; the -1 guard below decides whether
            # the row is actually used.
            safe_raw = pl.max(pl.min(source_row_raw, hidden_rows - 1), 0)
            selected_hidden[row : row + 1, :] = pl.full([1, D], dtype=pl.BF16, value=0.0)
            if source_row_raw >= 0:
                source_row = pl.cast(safe_raw, target_type=pl.INDEX)
                selected_hidden[row : row + 1, :] = hidden_states[source_row : source_row + 1, :]

        if SKIP_EMPTY_OWNERS:
            if blk == OUTPUT_ROWS // PUSH_ROW_TILE - 1:
                has_logit = pl.cast(0, pl.INT32)
                for header_i in pl.range(OUTPUT_ROWS):
                    if pl.read(logit_row_indices, [header_i]) >= 0:
                        has_logit = pl.cast(1, pl.INT32)
                header = pl.full([1, 16], dtype=pl.FP32, value=0.0)
                pl.write(header, [0, 0], pl.cast(has_logit, pl.FP32))
                owner_header[0:1, :] = pl.cast(header, pl.BF16)

        # Self-target rides the same put; put drains before the notify issues.
        for peer_tp in pl.range(TP_SIZE):
            if SKIP_EMPTY_OWNERS:
                if blk == OUTPUT_ROWS // PUSH_ROW_TILE - 1:
                    header_row = TP_SIZE * OUTPUT_ROWS + tp_rank
                    pld.tensor.put(
                        dst=hidden_window, peer=group_base + peer_tp, src=owner_header,
                        dst_offsets=[header_row, 0], src_offsets=[0, 0], shape=[1, 16],
                    )
            pld.tensor.put(
                dst=hidden_window,
                peer=group_base + peer_tp,
                src=selected_hidden,
                dst_offsets=[tp_rank * OUTPUT_ROWS + r0, 0],
                src_offsets=[r0, 0],
                shape=[PUSH_ROW_TILE, D],
            )

        # Notify folded into the push: one notify per block per source per epoch.
        for peer_tp in pl.range(TP_SIZE):
            if peer_tp != tp_rank:
                pld.system.notify(
                    target=hidden_done,
                    peer=group_base + peer_tp,
                    offsets=[tp_rank, 0],
                    value=1,
                    op=pld.NotifyOp.AtomicAdd,
                )

    # Start the wait after this rank has published. Signal credits persist until
    # the final clear, so peer notifies may safely arrive before this task starts;
    # anchoring avoids an idle wait occupying a core group while the push is pending.
    with pl.at(
        level=pl.Level.CORE_GROUP, name_hint="lm_head_dispatch_wait", deps=[_dispatch_push_tid]
    ) as _dwait_tid:
        for owner_tp in pl.range(TP_SIZE):
            if owner_tp != tp_rank:
                pld.system.wait(
                    signal=hidden_done,
                    offsets=[owner_tp, 0],
                    expected=pl.cast(done_epoch * (OUTPUT_ROWS // PUSH_ROW_TILE), pl.INT32),
                    cmp=pld.WaitCmp.Ge,
                )

        if SKIP_EMPTY_OWNERS:
            for flag_owner in pl.range(TP_SIZE):
                flag_row = TP_SIZE * OUTPUT_ROWS + flag_owner
                flag_bits = pl.load(hidden_window, [flag_row, 0], [1, 16])
                flag_words = pl.reinterpret_view(flag_bits, pl.INT32)
                flag = pl.read(flag_words, [0, 0])
                pl.write(owner_flags, [flag_owner], flag)

    # Window -> matmul operand: a local copy split over k-tiles. Keeps the matmul's
    # auto-dep on owner_hiddens.
    owner_hiddens, _dgather_tid = gather_head_hidden(
        hidden_window, _dwait_tid, _dispatch_push_tid, OUTPUT_ROWS, GATHER_ROWS,
    )

    # Fused cube+comm kernel: matmul one [ROW_TILE, FUSED_VOCAB_TILE] tile,
    # carry the accumulator across the C->V edge with pl.aiv_shard, and
    # remote_store each lane's row half to its owner's window while the cube
    # projects the next tile. Each lane owns a contiguous range of one owner's rows.
    with pl.spmd(
        FUSED_LM_HEAD_CORES,
        name_hint="lm_head_matmul_push",
        deps=[_dgather_tid],
        optimizations=[pl.cross_core_slot(slot_num=C2V_SLOTS)],
    ) as _push_tid:
        # Weight reads bypass L2.
        pl.set_cache_policy(lm_head_weight, pl.CachePolicy.BYPASS)
        lane_rows = (ROW_TILE + AIV_LANES - 1) // AIV_LANES
        lm_core = pl.tile.get_block_idx()
        vocab_base = tp_rank * VOCAB_PER_TP
        for mm_ob in pl.range(lm_core, VOCAB_FULL_TILES, FUSED_LM_HEAD_CORES):
            mm_o0 = mm_ob * FUSED_VOCAB_TILE
            for mm_rb in pl.range((TP_SIZE * OUTPUT_ROWS) // ROW_TILE):
                mm_r0 = mm_rb * ROW_TILE
                mm_owner = mm_r0 // OUTPUT_ROWS
                mm_active = pl.cast(1, pl.INT32)
                if SKIP_EMPTY_OWNERS:
                    mm_active = pl.read(owner_flags, [mm_owner])
                if mm_active != 0:
                    mm_acc = pl.create_tensor([ROW_TILE, FUSED_VOCAB_TILE], dtype=pl.FP32)
                    for mm_kb in pl.pipeline(0, D // FUSED_K_TILE, stage=2):
                        mm_k0 = mm_kb * FUSED_K_TILE
                        mm_hidden_tile = owner_hiddens[mm_r0 : mm_r0 + ROW_TILE, mm_k0 : mm_k0 + FUSED_K_TILE]
                        mm_weight_tile = lm_head_weight[mm_o0 : mm_o0 + FUSED_VOCAB_TILE, mm_k0 : mm_k0 + FUSED_K_TILE]
                        mm_acc = pl.matmul_acc(mm_acc, mm_hidden_tile, mm_weight_tile, b_trans=True, init_cond=(mm_kb == 0))

                    # Map the lane's first row to its owner and local row offset.
                    for aiv_id in pl.split_aiv(AIV_LANES, mode=pl.SplitMode.UP_DOWN):
                        mm_shard = pl.aiv_shard(mm_acc)
                        group_row = mm_r0 + aiv_id * lane_rows
                        owner_tp = group_row // OUTPUT_ROWS
                        owner_r0 = group_row % OUTPUT_ROWS
                        if aiv_id * lane_rows < ROW_TILE:
                            pld.tensor.remote_store(
                                mm_shard, logits_window, group_base + owner_tp,
                                [owner_r0, vocab_base + mm_o0],
                            )
                else:
                    for empty_lane in pl.split_aiv(AIV_LANES, mode=pl.SplitMode.NONE):
                        empty_logits = pl.full([lane_rows, FUSED_VOCAB_TILE], dtype=pl.FP32, value=0.0)
                        empty_row = mm_r0 % OUTPUT_ROWS + empty_lane * lane_rows
                        pld.tensor.remote_store(
                            empty_logits, logits_window, group_base + mm_owner,
                            [empty_row, vocab_base + mm_o0],
                        )

        # Ragged tail: its own matmul on one block; the accumulator is already
        # VOCAB_TAIL wide. Hoisted out of the strided loop: a dynamic branch would
        # give the accumulator two static shapes across the C->V edge.
        if VOCAB_TAIL != 0:
            if lm_core == VOCAB_FULL_TILES % FUSED_LM_HEAD_CORES:
                mm_tail_o0 = VOCAB_FULL_TILES * FUSED_VOCAB_TILE
                for tail_rb in pl.range((TP_SIZE * OUTPUT_ROWS) // ROW_TILE):
                    tail_r0 = tail_rb * ROW_TILE
                    tail_owner = tail_r0 // OUTPUT_ROWS
                    tail_active = pl.cast(1, pl.INT32)
                    if SKIP_EMPTY_OWNERS:
                        tail_active = pl.read(owner_flags, [tail_owner])
                    if tail_active != 0:
                        tail_acc = pl.create_tensor([ROW_TILE, VOCAB_TAIL], dtype=pl.FP32)
                        for tail_kb in pl.pipeline(0, D // FUSED_K_TILE, stage=2):
                            tail_k0 = tail_kb * FUSED_K_TILE
                            tail_hidden_tile = owner_hiddens[
                                tail_r0 : tail_r0 + ROW_TILE, tail_k0 : tail_k0 + FUSED_K_TILE
                            ]
                            tail_weight_tile = lm_head_weight[
                                mm_tail_o0 : mm_tail_o0 + VOCAB_TAIL,
                                tail_k0 : tail_k0 + FUSED_K_TILE,
                            ]
                            tail_acc = pl.matmul_acc(tail_acc, tail_hidden_tile, tail_weight_tile, b_trans=True, init_cond=(tail_kb == 0))

                        for aiv_id in pl.split_aiv(AIV_LANES, mode=pl.SplitMode.UP_DOWN):
                            tail_shard = pl.aiv_shard(tail_acc)
                            group_row = tail_r0 + aiv_id * lane_rows
                            owner_tp = group_row // OUTPUT_ROWS
                            owner_r0 = group_row % OUTPUT_ROWS
                            if aiv_id * lane_rows < ROW_TILE:
                                pld.tensor.remote_store(
                                    tail_shard, logits_window, group_base + owner_tp,
                                    [owner_r0, vocab_base + mm_tail_o0],
                                )
                    else:
                        for empty_lane in pl.split_aiv(AIV_LANES, mode=pl.SplitMode.NONE):
                            empty_tail_logits = pl.full([lane_rows, VOCAB_TAIL], dtype=pl.FP32, value=0.0)
                            empty_tail_row = tail_r0 % OUTPUT_ROWS + empty_lane * lane_rows
                            pld.tensor.remote_store(
                                empty_tail_logits, logits_window, group_base + tail_owner,
                                [empty_tail_row, vocab_base + mm_tail_o0],
                            )

        # Notify folded into the push: each block signals every peer after its own
        # stores, so a peer sees FUSED_LM_HEAD_CORES notifies per source per epoch.
        for aiv_id in pl.split_aiv(AIV_LANES, mode=pl.SplitMode.NONE):
            for notify_pair in pl.range(TP_SIZE // AIV_LANES):
                owner_tp = notify_pair * AIV_LANES + aiv_id
                if owner_tp != tp_rank:
                    pld.system.notify(
                        target=logits_done,
                        peer=group_base + owner_tp,
                        offsets=[tp_rank, 0],
                        value=1,
                        op=pld.NotifyOp.AtomicAdd,
                    )

    # Wait only (the notify rides inside the push). deps on the push scope so the
    # wait runs alongside our own push; an unanchored wait dispatches immediately
    # and spins holding a core group.
    with pl.at(
        level=pl.Level.CORE_GROUP, name_hint="lm_head_combine_wait", deps=[_push_tid]
    ) as _cwait_tid:
        for src_tp in pl.range(TP_SIZE):
            if src_tp != tp_rank:
                pld.system.wait(
                    signal=logits_done,
                    offsets=[src_tp, 0],
                    expected=pl.cast(done_epoch * FUSED_LM_HEAD_CORES, pl.INT32),
                    cmp=pld.WaitCmp.Ge,
                )

    # Assemble full-vocabulary logits, same vocab-tile split. deps on _cwait_tid for
    # the peers' stores; our own tiles ride the local RAW edge on logits_window.
    with pl.spmd(
        LOGITS_COMM_BLOCKS, name_hint="lm_head_combine_gather", deps=[_cwait_tid]
    ) as _gather_tid:
        gblk = pl.tile.get_block_idx()
        for src_tp in pl.range(TP_SIZE):
            src_vocab_base = src_tp * VOCAB_PER_TP
            for ob in pl.range(gblk, N_LOGITS_COMM_TILES, LOGITS_COMM_BLOCKS):
                o0 = ob * LOGITS_COMM_TILE
                lo = src_vocab_base + o0
                for gr in pl.range(0, OUTPUT_ROWS, LOGITS_GATHER_ROW_TILE):
                    logits[gr : gr + LOGITS_GATHER_ROW_TILE, lo : lo + LOGITS_COMM_TILE] = logits_window[
                        gr : gr + LOGITS_GATHER_ROW_TILE, lo : lo + LOGITS_COMM_TILE
                    ]

                if OUTPUT_ROWS < MAX_LOGIT_ROWS:
                    for gr in pl.range(OUTPUT_ROWS, MAX_LOGIT_ROWS, LOGITS_GATHER_ROW_TILE):
                        logits[gr : gr + LOGITS_GATHER_ROW_TILE, lo : lo + LOGITS_COMM_TILE] = pl.full(
                            [LOGITS_GATHER_ROW_TILE, LOGITS_COMM_TILE], dtype=pl.FP32, value=0.0
                        )

            if LOGITS_COMM_TAIL != 0:
                if gblk == LOGITS_TAIL_BLOCK:
                    tail_o0 = N_LOGITS_COMM_TILES * LOGITS_COMM_TILE
                    tl = src_vocab_base + tail_o0
                    for tr in pl.range(0, OUTPUT_ROWS, LOGITS_GATHER_ROW_TILE):
                        logits[tr : tr + LOGITS_GATHER_ROW_TILE, tl : tl + LOGITS_COMM_TAIL] = logits_window[
                            tr : tr + LOGITS_GATHER_ROW_TILE, tl : tl + LOGITS_COMM_TAIL
                        ]

                    if OUTPUT_ROWS < MAX_LOGIT_ROWS:
                        for tr in pl.range(OUTPUT_ROWS, MAX_LOGIT_ROWS, LOGITS_GATHER_ROW_TILE):
                            logits[tr : tr + LOGITS_GATHER_ROW_TILE, tl : tl + LOGITS_COMM_TAIL] = pl.full(
                                [LOGITS_GATHER_ROW_TILE, LOGITS_COMM_TAIL], dtype=pl.FP32, value=0.0
                            )

    # Every local wait has observed all current-round peer notifies before the
    # logits gather can complete. Clear only this rank's counters so a retained
    # CommDomain can safely reuse the fixed done_epoch on the next forward.
    with pl.at(
        level=pl.Level.CORE_GROUP,
        name_hint="lm_head_signal_clear",
        deps=[_gather_tid],
    ) as _clear_tid:
        zero = pl.cast(0, pl.INT32)
        for src_tp in pl.range(TP_SIZE):
            pl.write(hidden_done, [src_tp, 0], zero)
            pl.write(logits_done, [src_tp, 0], zero)
    return logits, _clear_tid


@pl.jit.inline(auto_scope=False)
def lm_head(
    hidden_states: pl.Tensor,
    lm_head_weight: pl.Tensor[[VOCAB_PER_TP, D], pl.BF16, pl.NZ],
    logit_row_indices: pl.Tensor[[MAX_LOGIT_ROWS], pl.INT32],
    logits: pl.Tensor[[MAX_LOGIT_ROWS, VOCAB], pl.FP32],
    hidden_window: pld.DistributedTensor[[GROUP_LOGIT_ROWS, D], pl.BF16],
    hidden_done: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    logits_window: pld.DistributedTensor[[MAX_LOGIT_ROWS, VOCAB], pl.FP32],
    logits_done: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    group_base: pl.Scalar[pl.INT32],
    tp_rank: pl.Scalar[pl.INT32],
    done_epoch: pl.Scalar[pl.INT32],
    hidden_ready_tid: pl.Scalar[pl.TASK_ID],
) -> tuple[
    pl.Tensor[[MAX_LOGIT_ROWS, VOCAB], pl.FP32],
    pl.Scalar[pl.TASK_ID],
]:
    return project_lm_head_rows(
        hidden_states, lm_head_weight, logit_row_indices, logits,
        hidden_window, hidden_done, logits_window, logits_done,
        group_base, tp_rank, done_epoch, hidden_ready_tid,
        MAX_LOGIT_ROWS, MM_ROW_TILE, HIDDEN_GATHER_ROW_TILE, False,
    )


@pl.jit
def l2_lm_head(
    hidden_states: pl.Tensor[[T_DYN, D], pl.BF16],
    lm_head_weight: pl.Tensor[[VOCAB_PER_TP, D], pl.BF16, pl.NZ],
    logit_row_indices: pl.Tensor[[MAX_LOGIT_ROWS], pl.INT32],
    hidden_window: pld.DistributedTensor[[GROUP_LOGIT_ROWS, D], pl.BF16],
    hidden_done: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    logits_window: pld.DistributedTensor[[MAX_LOGIT_ROWS, VOCAB], pl.FP32],
    logits_done: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    logits: pl.Out[pl.Tensor[[MAX_LOGIT_ROWS, VOCAB], pl.FP32]],
    group_base: pl.Scalar[pl.INT32],
    tp_rank: pl.Scalar[pl.INT32],
    done_epoch: pl.Scalar[pl.INT32],
) -> pl.Tensor[[MAX_LOGIT_ROWS, VOCAB], pl.FP32]:
    with pl.at(
        level=pl.Level.CORE_GROUP,
        name_hint="lm_head_input_ready",
    ) as hidden_ready_tid:
        _input_anchor = pl.read(hidden_states, [0, 0])
    lm_head(
        hidden_states, lm_head_weight, logit_row_indices, logits,
        hidden_window, hidden_done, logits_window, logits_done,
        group_base, tp_rank, done_epoch, hidden_ready_tid,
    )
    return logits


@pl.jit.inline
def greedy_sample(
    logits: pl.Tensor[[MAX_LOGIT_ROWS, VOCAB], pl.FP32],
    logit_row_indices: pl.Tensor[[MAX_LOGIT_ROWS], pl.INT32],
    grammar_mask: pl.Tensor[[MAX_LOGIT_ROWS, GREEDY_GRID_ROWS, GRAMMAR_SEGMENT_WORDS], pl.INT16],
    sampled_ids: pl.Tensor[[MAX_LOGIT_ROWS, SAMPLED_IDS_PAD], pl.INT32],
):
    """Select the first maximum allowed token id per active row; inactive rows read -1.

    The mask uses 16 bits per word for each greedy scan segment. The final
    padding word of segment zero is -1 for an unconstrained row and 0 for a
    constrained row; it never overlaps vocabulary bits. An all--1 mask takes
    the native argmax fast path without expanding the bitset.
    """
    # Unconstrained rows reduce contiguous vocabulary segments independently.
    # The inactive-row mask rides the same block: a dead row skips the scan
    # instead of being overwritten by a second pass over sampled_ids.
    logits_grid = pl.reshape(logits, [MAX_LOGIT_ROWS * GREEDY_GRID_ROWS, GREEDY_ROW_WIDTH])
    for row in pl.spmd(MAX_LOGIT_ROWS, name_hint="lm_head_greedy_sample"):
        if pl.read(logit_row_indices, [row]) < 0:
            sampled_ids[row : row + 1, :] = pl.full([1, SAMPLED_IDS_PAD], dtype=pl.INT32, value=-1)
        else:
            # The last padding word of segment zero is a row-mode header.
            # -1 selects the native argmax without reading or expanding mask bits.
            if pl.read(grammar_mask, [row, 0, GRAMMAR_SEGMENT_WORDS - 1]) == -1:
                row_base = row * GREEDY_GRID_ROWS
                segment_maxima = pl.full([GREEDY_BLOCK_ROWS, GREEDY_GRID_ROWS], dtype=pl.FP32, value=0.0)
                segment_indices = pl.full([1, GREEDY_GRID_ROWS], dtype=pl.INT32, value=0)
                for block in pl.range(GREEDY_GRID_ROWS // GREEDY_BLOCK_ROWS):
                    segment = block * GREEDY_BLOCK_ROWS
                    block_row = row_base + segment
                    scores = logits_grid[block_row : block_row + GREEDY_BLOCK_ROWS, 0:GREEDY_ROW_WIDTH]
                    segment_maxima[0:1, segment : segment + GREEDY_BLOCK_ROWS] = pl.reshape(
                        pl.row_max(scores), [1, GREEDY_BLOCK_ROWS]
                    )
                    segment_indices[0:1, segment : segment + GREEDY_BLOCK_ROWS] = pl.reshape(
                        pl.row_argmax(scores), [1, GREEDY_BLOCK_ROWS]
                    )
                best_segment = pl.read(pl.row_argmax(segment_maxima), [0, 0])
                index = pl.read(segment_indices, [0, pl.cast(best_segment, pl.INDEX)])
                best_index = pl.cast(best_segment * GREEDY_ROW_WIDTH, pl.INT32) + index

            else:
                row_base = row * GREEDY_GRID_ROWS
                token_ids = pl.col_expand(
                    pl.full([GREEDY_BLOCK_ROWS, GRAMMAR_LOOKUP_WIDTH], dtype=pl.INT32, value=0),
                    pl.arange(0, [1, GRAMMAR_LOOKUP_WIDTH], dtype=pl.INT32),
                )
                word_indices = pl.shr(token_ids, 4)
                bit_indices = pl.sub(token_ids, pl.mul(word_indices, 16))
                # Build the 16 bit selectors once, including signed INT16 bit 15.
                bit_basis = pl.shr(
                    pl.full([1, 16], dtype=pl.INT32, value=32768),
                    pl.sub(
                        pl.full([1, 16], dtype=pl.INT32, value=15),
                        pl.arange(0, [1, 16], dtype=pl.INT32),
                    ),
                )
                pl.write(bit_basis, [0, 15], pl.cast(-32768, pl.INT32))
                bit_basis_rows = pl.col_expand(
                    pl.full([GREEDY_BLOCK_ROWS, 16], dtype=pl.INT16, value=0),
                    pl.cast(bit_basis, pl.INT16),
                )
                bit_selectors = pl.gather(bit_basis_rows, dim=-1, index=bit_indices)
                running_max = pl.full([GREEDY_BLOCK_ROWS, GREEDY_ROW_WIDTH], dtype=pl.FP32, value=FP32_NEG_INF)
                running_base = pl.full([GREEDY_BLOCK_ROWS, GREEDY_ROW_WIDTH], dtype=pl.INT32, value=0)
                for block in pl.range(GREEDY_GRID_ROWS // GREEDY_BLOCK_ROWS):
                    block_row = row_base + block * GREEDY_BLOCK_ROWS
                    scores = logits_grid[block_row : block_row + GREEDY_BLOCK_ROWS, 0:GREEDY_ROW_WIDTH]
                    mask_words = pl.gather(
                        grammar_mask[row, block * GREEDY_BLOCK_ROWS : (block + 1) * GREEDY_BLOCK_ROWS, :],
                        dim=-1,
                        index=word_indices,
                    )
                    bits = pl.and_(mask_words, bit_selectors)
                    # Compare signed bit values numerically, including INT16 bit 15.
                    forbidden = pl.cmp(pl.cast(bits, pl.FP32), 0.0, cmp_type=0)
                    masked_scores = pl.create_tensor([GREEDY_BLOCK_ROWS, GREEDY_ROW_WIDTH], dtype=pl.FP32)
                    masked_scores[:, :] = pl.add(
                        scores, pl.mul(forbidden[:, 0:GREEDY_ROW_WIDTH], -1.0e30)
                    )
                    newer = pl.cast(pl.cmp(masked_scores, running_max, cmp_type=4), target_type=pl.INT32)
                    running_max = pl.maximum(running_max, masked_scores)
                    block_base = pl.cast(block * GREEDY_BLOCK_SPAN, pl.INT32)
                    to_new = pl.neg(pl.sub(running_base, block_base))
                    running_base = pl.add(running_base, pl.mul(newer, to_new))

                lane_maxima = pl.row_max(running_max)
                lane_broadcast = pl.row_expand_add(
                    pl.full([GREEDY_BLOCK_ROWS, GREEDY_ROW_WIDTH], dtype=pl.FP32, value=0.0),
                    lane_maxima,
                )
                best_value = pl.read(pl.col_max(lane_broadcast), [0, 0])
                column_ramp = pl.col_expand(
                    pl.full([GREEDY_BLOCK_ROWS, GREEDY_ROW_WIDTH], dtype=pl.INT32, value=0),
                    pl.arange(0, [1, GREEDY_ROW_WIDTH], dtype=pl.INT32),
                )
                flat_index = pl.add(running_base, column_ramp)
                hit = pl.cast(pl.cmp(running_max, best_value, cmp_type=0), target_type=pl.INT32)
                candidates = pl.add(
                    pl.mul(hit, pl.sub(flat_index, GREEDY_INDEX_SENTINEL)),
                    GREEDY_INDEX_SENTINEL,
                )
                lane_indices = pl.row_min(candidates)
                best_index = pl.read(lane_indices, [0, 0])
                for lane in pl.range(1, GREEDY_BLOCK_ROWS):
                    lane_term = pl.cast(lane * GREEDY_ROW_WIDTH, pl.INT32)
                    lane_best = pl.read(lane_indices, [lane, 0]) + lane_term
                    best_index = pl.min(best_index, lane_best)

            sampled_row = pl.create_tensor([1, SAMPLED_IDS_PAD], dtype=pl.INT32)
            sampled_row[:, :] = pl.full([1, SAMPLED_IDS_PAD], dtype=pl.INT32, value=0)
            pl.write(sampled_row, [0, 0], best_index)
            sampled_ids[row : row + 1, :] = sampled_row

    return sampled_ids


@pl.jit
def l2_lm_head_sample(
    hidden_states: pl.Tensor[[T_DYN, D], pl.BF16],
    lm_head_weight: pl.Tensor[[VOCAB_PER_TP, D], pl.BF16, pl.NZ],
    logit_row_indices: pl.Tensor[[MAX_LOGIT_ROWS], pl.INT32],
    grammar_mask: pl.Tensor[[MAX_LOGIT_ROWS, GREEDY_GRID_ROWS, GRAMMAR_SEGMENT_WORDS], pl.INT16],
    hidden_window: pld.DistributedTensor[[GROUP_LOGIT_ROWS, D], pl.BF16],
    hidden_done: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    logits_window: pld.DistributedTensor[[MAX_LOGIT_ROWS, VOCAB], pl.FP32],
    logits_done: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    logits: pl.Out[pl.Tensor[[MAX_LOGIT_ROWS, VOCAB], pl.FP32]],
    sampled_ids: pl.Out[pl.Tensor[[MAX_LOGIT_ROWS, SAMPLED_IDS_PAD], pl.INT32]],
    group_base: pl.Scalar[pl.INT32],
    tp_rank: pl.Scalar[pl.INT32],
    done_epoch: pl.Scalar[pl.INT32],
):
    """Projection plus greedy sampling: the decode-forward tail in one entry."""
    with pl.at(
        level=pl.Level.CORE_GROUP,
        name_hint="lm_head_input_ready",
    ) as hidden_ready_tid:
        _input_anchor = pl.read(hidden_states, [0, 0])
    lm_head(
        hidden_states, lm_head_weight, logit_row_indices, logits,
        hidden_window, hidden_done, logits_window, logits_done,
        group_base, tp_rank, done_epoch, hidden_ready_tid,
    )
    greedy_sample(logits, logit_row_indices, grammar_mask, sampled_ids)
    return logits, sampled_ids


@pl.jit.host
def l3_lm_head_sample(
    hidden_states: pl.Tensor[[WORLD_SIZE, TEST_TOKENS, D], pl.BF16],
    lm_head_weight: pl.Array[WORLD_SIZE, pl.Tensor[[VOCAB_PER_TP, D], pl.BF16]],
    logit_row_indices: pl.Tensor[[WORLD_SIZE, MAX_LOGIT_ROWS], pl.INT32],
    grammar_mask: pl.Tensor[[WORLD_SIZE, MAX_LOGIT_ROWS, GREEDY_GRID_ROWS, GRAMMAR_SEGMENT_WORDS], pl.INT16],
    logits: pl.Out[pl.Tensor[[WORLD_SIZE, MAX_LOGIT_ROWS, VOCAB], pl.FP32]],
    sampled_ids: pl.Out[pl.Tensor[[WORLD_SIZE, MAX_LOGIT_ROWS, SAMPLED_IDS_PAD], pl.INT32]],
) -> None:
    hidden_window_buf = pld.alloc_window_buffer(GROUP_LOGIT_ROWS * D * 2)
    logits_window_buf = pld.alloc_window_buffer(MAX_LOGIT_ROWS * VOCAB * 4)
    hidden_done_buf = pld.alloc_window_buffer(TP_SIZE * 4)
    logits_done_buf = pld.alloc_window_buffer(TP_SIZE * 4)

    for r in pl.range(pld.world_size()):
        hidden_window = pld.window(hidden_window_buf, [GROUP_LOGIT_ROWS, D], dtype=pl.BF16)
        hidden_done = pld.window(hidden_done_buf, [TP_SIZE, 1], dtype=pl.INT32)
        logits_window = pld.window(logits_window_buf, [MAX_LOGIT_ROWS, VOCAB], dtype=pl.FP32)
        logits_done = pld.window(logits_done_buf, [TP_SIZE, 1], dtype=pl.INT32)
        l2_lm_head_sample(
            hidden_states[r], lm_head_weight[r], logit_row_indices[r], grammar_mask[r],
            hidden_window, hidden_done, logits_window, logits_done,
            logits[r], sampled_ids[r],
            r // TP_SIZE * TP_SIZE, r % TP_SIZE, DONE_VALUE, device=r,
        )


def golden_lm_head_sample(tensors):
    import torch

    golden_lm_head(tensors)
    logits = tensors["logits"]
    indices = tensors["logit_row_indices"]
    sampled = torch.full(
        (WORLD_SIZE, MAX_LOGIT_ROWS, SAMPLED_IDS_PAD), -1, dtype=torch.int32,
    )
    for rank in range(WORLD_SIZE):
        for row in range(MAX_LOGIT_ROWS):
            if int(indices[rank, row]) < 0:
                continue
            sampled[rank, row, :] = 0
            sampled[rank, row, 0] = expected_sampled_id(logits[rank, row], tensors["grammar_mask"][rank, row])
    tensors["sampled_ids"][:] = sampled


def expected_sampled_id(logits, grammar_mask):
    """Compute the masked argmax for a golden or device-output comparison."""
    import torch

    if int(grammar_mask[0, GRAMMAR_SEGMENT_WORDS - 1]) == -1:
        return int(torch.argmax(logits))
    token_ids = torch.arange(VOCAB, device=logits.device)
    segment = token_ids // GREEDY_ROW_WIDTH
    offset = token_ids % GREEDY_ROW_WIDTH
    words = grammar_mask[segment, offset // 16].to(torch.int32)
    allowed = (words & (1 << (offset % 16))) != 0
    return int(torch.argmax(logits + (~allowed).to(logits.dtype) * -1.0e30))


@pl.jit.host
def l3_lm_head(
    hidden_states: pl.Tensor[[WORLD_SIZE, TEST_TOKENS, D], pl.BF16],
    lm_head_weight: pl.Array[WORLD_SIZE, pl.Tensor[[VOCAB_PER_TP, D], pl.BF16]],
    logit_row_indices: pl.Tensor[[WORLD_SIZE, MAX_LOGIT_ROWS], pl.INT32],
    logits: pl.Out[pl.Tensor[[WORLD_SIZE, MAX_LOGIT_ROWS, VOCAB], pl.FP32]],
) -> None:
    # Windows are group-local: hidden_window holds one row slot per group member,
    # and every card receives only its own full-vocabulary logits.
    hidden_window_buf = pld.alloc_window_buffer(GROUP_LOGIT_ROWS * D * 2)
    logits_window_buf = pld.alloc_window_buffer(MAX_LOGIT_ROWS * VOCAB * 4)
    hidden_done_buf = pld.alloc_window_buffer(TP_SIZE * 4)
    logits_done_buf = pld.alloc_window_buffer(TP_SIZE * 4)

    for r in pl.range(pld.world_size()):
        hidden_window = pld.window(hidden_window_buf, [GROUP_LOGIT_ROWS, D], dtype=pl.BF16)
        hidden_done = pld.window(hidden_done_buf, [TP_SIZE, 1], dtype=pl.INT32)
        logits_window = pld.window(logits_window_buf, [MAX_LOGIT_ROWS, VOCAB], dtype=pl.FP32)
        logits_done = pld.window(logits_done_buf, [TP_SIZE, 1], dtype=pl.INT32)
        l2_lm_head(
            hidden_states[r], lm_head_weight[r], logit_row_indices[r],
            hidden_window, hidden_done, logits_window, logits_done,
            logits[r],
            r // TP_SIZE * TP_SIZE, r % TP_SIZE, DONE_VALUE, device=r,
        )


def golden_lm_head(tensors):
    import torch

    from utils import unpack_nz

    hidden = tensors["hidden_states"].float()
    # Card r holds shard r % TP_SIZE; concatenating shards in index order
    # reproduces the global vocabulary order.
    weight = unpack_nz(tensors["lm_head_weight"]).float()
    full_weight = torch.cat([weight[tp] for tp in range(TP_SIZE)], dim=0)
    full_logits = []
    for owner_rank in range(WORLD_SIZE):
        selected = torch.zeros((MAX_LOGIT_ROWS, D), dtype=torch.float32)
        for row in range(MAX_LOGIT_ROWS):
            source_row = int(tensors["logit_row_indices"][owner_rank, row])
            if source_row >= 0:
                source_row = min(source_row, hidden.shape[1] - 1)
                selected[row].copy_(hidden[owner_rank, source_row])
        full_logits.append(torch.matmul(selected, full_weight.t()))
    tensors["logits"][:] = torch.stack(full_logits, dim=0)


def build_tensor_specs(num_tokens=TEST_TOKENS):
    import torch
    from golden import TensorSpec
    from utils import pack_nz

    active = max(min(num_tokens, MAX_LOGIT_ROWS), 0)

    def init_hidden_states():
        hidden = (torch.randn(WORLD_SIZE, TEST_TOKENS, D) * 0.1).to(torch.bfloat16)
        # Distinct row and owner markers make transposed stripes and swapped ranks visible.
        hidden[:, :, 0] = torch.arange(1, TEST_TOKENS + 1, dtype=torch.float32) / TEST_TOKENS
        hidden[:, :, 1] = torch.arange(1, WORLD_SIZE + 1, dtype=torch.float32)[:, None] / WORLD_SIZE
        return hidden

    def init_lm_head_weight():
        shards = (torch.randn(TP_SIZE, VOCAB_PER_TP, D) / D ** 0.5).to(torch.bfloat16)
        return pack_nz(torch.stack([shards[r % TP_SIZE] for r in range(WORLD_SIZE)], dim=0))

    def init_logit_row_indices():
        indices = torch.full((WORLD_SIZE, MAX_LOGIT_ROWS), -1, dtype=torch.int32)
        indices[:, :active] = torch.arange(active, dtype=torch.int32)
        return indices

    return [
        TensorSpec("hidden_states", [WORLD_SIZE, TEST_TOKENS, D], torch.bfloat16, init_value=init_hidden_states),
        # One vocab shard per DP rank: card r carries a copy of shard
        # r % TP_SIZE, matching how resident args are handed out per rank. Keep
        # each rank-local shard on its consuming card across dispatches.
        TensorSpec(
            "lm_head_weight", [WORLD_SIZE, VOCAB_PER_TP, D], torch.bfloat16,
            init_value=init_lm_head_weight, resident="stacked",
        ),
        TensorSpec("logit_row_indices", [WORLD_SIZE, MAX_LOGIT_ROWS], torch.int32, init_value=init_logit_row_indices),
        TensorSpec("logits", [WORLD_SIZE, MAX_LOGIT_ROWS, VOCAB], torch.float32),
    ]


def _run_case(args):
    from golden import run

    if args.case == "nz96" and gather_head_hidden is not _gather_hidden_nz:
        raise RuntimeError("the 96-row TP2 golden requires the NZ gather")
    if args.case == "nd-control" and gather_head_hidden is not _gather_hidden_nd:
        raise RuntimeError("the 128-row TP2 golden requires the ND gather")
    if args.num_tokens is None:
        args.num_tokens = TEST_TOKENS
    device_ids = [int(d) for d in args.device.split(",")]
    required_devices = WORLD_SIZE
    assert len(device_ids) >= required_devices, f"need at least {required_devices} devices, got {device_ids}"
    assert args.tp == TP_SIZE and args.dp == DP_SIZE
    assert 1 <= args.num_tokens <= TEST_TOKENS

    fn = l3_lm_head
    specs = build_tensor_specs(args.num_tokens)
    golden_fn = golden_lm_head
    if args.entry == "sample":
        import torch

        from golden import TensorSpec

        fn = l3_lm_head_sample
        golden_fn = golden_lm_head_sample

        def init_grammar_mask():
            mask = torch.full(
                (WORLD_SIZE, MAX_LOGIT_ROWS, GREEDY_GRID_ROWS, GRAMMAR_SEGMENT_WORDS),
                -1, dtype=torch.int16,
            )
            mask[0, 0] = 0
            mask[0, 0, 0] = -32768  # Only token 15 is allowed in this row.
            return mask

        specs.insert(
            -1, TensorSpec(
                "grammar_mask", [WORLD_SIZE, MAX_LOGIT_ROWS, GREEDY_GRID_ROWS, GRAMMAR_SEGMENT_WORDS], torch.int16,
                init_value=init_grammar_mask,
            ),
        )
        specs.append(
            TensorSpec(
                "sampled_ids", [WORLD_SIZE, MAX_LOGIT_ROWS, SAMPLED_IDS_PAD], torch.int32,
            ),
        )

    result = run(
        fn=fn,
        specs=specs,
        golden_fn=golden_fn,
        compile_only=args.compile_only,
        runtime_dir=args.runtime_dir,
        config=dict(
            dump_passes=args.dump_passes,
            distributed_config=DistributedConfig(
                device_ids=device_ids[:required_devices],
                num_sub_workers=0,
            ),
            backend_type=args.backend_type,
            execution_mode=args.execution_mode,
            enable_chip_swimlane=args.enable_chip_swimlane,
            enable_scope_stats=args.enable_scope_stats,
            ring_heap=LM_HEAD_RING_HEAP,
        ),
        rtol=1e-3,
        atol=1e-3,
    )
    if not result.passed:
        if result.error:
            print(result.error)
        raise SystemExit(1)


def main():
    import argparse
    import subprocess
    from runpy import run_path

    # A reduced vocabulary in the NZ case covers both full and tail projection tiles.
    fixture_shapes = {"nd-control": (128, M.vocab_size), "nz96": (96, 6464)}
    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a2a3", "a5"], default="a2a3")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("--tp", type=int, default=TP_SIZE, choices=list(_TP_CHOICES), help="LM-head tensor-parallel world size")
    parser.add_argument("--dp", type=int, default=DP_SIZE, choices=list(_DP_CHOICES), help="DP groups (world size = tp * dp)")
    parser.add_argument("--num-tokens", type=int, default=None, help="Active hidden rows each owner projects")
    parser.add_argument("--entry", type=str, default="projection", choices=("projection", "sample"))
    parser.add_argument(
        "--case", choices=("configured", *fixture_shapes),
        help="Projection fixture (default on two ranks: ND control and 96-row NZ golden)",
    )
    device_default = ",".join(str(i) for i in range(WORLD_SIZE))
    parser.add_argument("-d", "--device", type=str, default=device_default, help=f"comma-separated device ids; need at least {WORLD_SIZE}")
    parser.add_argument("--enable-chip-swimlane", type=int, nargs="?", const=1, default=0, choices=range(5))
    parser.add_argument("--enable-scope-stats", action="store_true", default=False)
    parser.add_argument("--compile-only", action="store_true", default=False)
    parser.add_argument("--runtime-dir", type=str, default=None)
    parser.add_argument("--dump-passes", action="store_true", default=False)
    args = parser.parse_args()

    if args.case in fixture_shapes and (args.entry != "projection" or TP_SIZE != 2 or WORLD_SIZE != 2):
        parser.error("nz96 and nd-control require two ranks and the TP2 projection entry")

    if (
        args.case is None and args.entry == "projection" and TP_SIZE == 2 and WORLD_SIZE == 2
        and args.num_tokens is None and not args.compile_only and args.runtime_dir is None
        and not args.enable_chip_swimlane and not args.enable_scope_stats and not args.dump_passes
    ):
        # Shapes bind at import. Run each golden before the parent opens any device.
        for case in fixture_shapes:
            subprocess.run([sys.executable, __file__, *sys.argv[1:], "--case", case], check=True)
        return
    shape = fixture_shapes.get(args.case, (MAX_LOGIT_ROWS, VOCAB))
    if shape != (MAX_LOGIT_ROWS, VOCAB):
        # JIT shapes bind at definition time. Load the fixture into its own namespace.
        fixture = run_path(__file__, init_globals={"_projection_fixture_shape": shape})
        fixture["_run_case"](args)
    else:
        _run_case(args)


if __name__ == "__main__":
    main()
