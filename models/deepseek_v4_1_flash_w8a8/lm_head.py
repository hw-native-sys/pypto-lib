# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""DeepSeek-V4.1 Flash LM head projection with DP-owned hidden and TP vocab shards.

Hidden states must already have passed the final RMSNorm.

``--dp`` is the number of DP groups (attention-DP owners per TP group), matching
MTP/dspark. Total cards are ``WORLD_SIZE = TP_SIZE * DP_SIZE``. Every card is
both an owner and a TP rank: it holds vocab shard ``rank % TP_SIZE`` and serves
only its own group, so every ``peer`` is ``group_base + tp_rank``.

Dispatch all-gathers the hidden rows, the matmul projects every group row against
this card's vocab shard, and combine all-to-alls the logits so each owner ends up
with its own rows over the full vocabulary. Both collectives are a push (peer
``pld.tensor.put``) plus a folded notify, a wait-only scope, and a parallel
gather; the barrier's ``expected`` therefore scales with the pushing scope's
block count.

Per-card cost tracks ``VOCAB_PER_TP``, not the DP world size: the matmul M extent
is always ``TP_SIZE * MAX_LOGIT_ROWS``.

Each dispatch clears its signal windows after all TP ranks finish reading
the communication windows. Complete a dispatch on all ranks before replacing
its inputs or launching another host dispatch with the same resident buffers.

The A3 head uses TP4 within each of four DP groups.
"""

from pathlib import Path
import sys

from pypto.ir import DistributedConfig
import pypto.language as pl
import pypto.language.distributed as pld

from config import EP_SIZE, SUPPORTED_TP_SIZES, FLASH as M, TP_SIZE as CONFIG_TP_SIZE
import config as C
from hc import golden_hc_collapse, hc_head, hc_head_at_rows
from rmsnorm import golden_rms_norm_tiled, rms_norm_tiled
from sample import sample_rows


# model config
D = M.hidden_size
VOCAB = M.vocab_size
T_DYN = pl.dynamic("LM_HEAD_T_DYN")
HC_MULT = M.hc_mult

# Parallelism. Static in the frontend, so both worlds are parsed off argv here.
# Imported kernels inherit TP from the composing program.
_TP_CHOICES = SUPPORTED_TP_SIZES
_DP_CHOICES = tuple(EP_SIZE // tp for tp in SUPPORTED_TP_SIZES)
_TP_DEFAULT = CONFIG_TP_SIZE


def _parse_int_argv(name, default=None):
    if __name__ != "__main__":
        return default
    for i, tok in enumerate(sys.argv):
        if tok == name and i + 1 < len(sys.argv):
            return int(sys.argv[i + 1])
        if tok.startswith(f"{name}="):
            return int(tok.split("=", 1)[1])
    return default


TP_SIZE: int = _parse_int_argv("--tp", _TP_DEFAULT)
if TP_SIZE not in _TP_CHOICES:
    raise ValueError(f"Unsupported TP size {TP_SIZE}")
# DP groups built by the l3_lm_head fixture; the kernel carries no DP extent.
DP_SIZE: int = _parse_int_argv("--dp", EP_SIZE // TP_SIZE)
if DP_SIZE != EP_SIZE // TP_SIZE:
    raise ValueError(f"DP_SIZE must equal EP_SIZE // TP_SIZE ({EP_SIZE // TP_SIZE}), got {DP_SIZE}")
WORLD_SIZE = TP_SIZE * DP_SIZE
VOCAB_PER_TP = VOCAB // TP_SIZE

# Each TP group projects 4 owners x 16 output rows.
MAX_LOGIT_ROWS = C.LOGIT_ROWS_PER_RANK
TEST_TOKENS = 16  # standalone fixture: hidden rows per card
GROUP_LOGIT_ROWS = TP_SIZE * MAX_LOGIT_ROWS

# Tiling
FUSED_K_TILE = 256
FUSED_VOCAB_TILE = 128
HIDDEN_GATHER_TILE = 512
LOGITS_COMM_TILE = 2048
VOCAB_TAIL = VOCAB_PER_TP % FUSED_VOCAB_TILE
LOGITS_COMM_TAIL = VOCAB_PER_TP % LOGITS_COMM_TILE
FUSED_LM_HEAD_CORES = 24
# Repeated projections advance epochs and clear signals after the final projection.
_REPEAT_CHOICES = (1, 2, 4)
REPEAT: int = _parse_int_argv("--repeat") or 1

# Greedy sampling uses exact 256-token chunks so the real vocabulary has no
# padded tail. The 505 chunk maxima are padded to 512 for the final merge sort.
GREEDY_VOCAB_CHUNK = 256
GREEDY_NUM_VOCAB_CHUNKS = VOCAB // GREEDY_VOCAB_CHUNK
GREEDY_CHUNK_PAD = 512
GREEDY_TOPK = 16
SAMPLED_IDS_PAD = C.SAMPLED_IDS_PAD

# Combine blocks: one per vocabulary tile, including the tail. Workers can process
# multiple blocks when the available AIV count is below the logical block count.
N_LOGITS_COMM_TILES = VOCAB_PER_TP // LOGITS_COMM_TILE
LOGITS_COMM_BLOCKS = N_LOGITS_COMM_TILES + int(LOGITS_COMM_TAIL != 0)

if TP_SIZE not in _TP_CHOICES or DP_SIZE not in _DP_CHOICES or REPEAT not in _REPEAT_CHOICES:
    raise ValueError("unsupported LM head TP, DP or repeat configuration")


@pl.jit.inline(auto_scope=False)
def _project_vocab(owner_hiddens: pl.Tensor, lm_head_weight: pl.Tensor, logits_shards: pl.Tensor):
    # Project all owner rows together, preserving the FP32 accumulator order.
    matmul_workers = pl.max(1, pl.min(pl.min((VOCAB_PER_TP + FUSED_VOCAB_TILE - 1) // FUSED_VOCAB_TILE, FUSED_LM_HEAD_CORES), pl.system.available_cluster_count()))
    for lm_core in pl.spmd(matmul_workers, name_hint="lm_head_matmul"):
        for mm_ob in pl.range(lm_core, VOCAB_PER_TP // FUSED_VOCAB_TILE, matmul_workers):
            mm_o0 = mm_ob * FUSED_VOCAB_TILE
            mm_hidden0 = owner_hiddens[:, 0:FUSED_K_TILE]
            mm_weight0 = lm_head_weight[mm_o0 : mm_o0 + FUSED_VOCAB_TILE, 0:FUSED_K_TILE]
            mm_acc = pl.matmul(mm_hidden0, mm_weight0, b_trans=True, out_dtype=pl.FP32)
            for mm_kb in pl.pipeline(1, D // FUSED_K_TILE, stage=2):
                mm_k0 = mm_kb * FUSED_K_TILE
                mm_hidden_tile = owner_hiddens[:, mm_k0 : mm_k0 + FUSED_K_TILE]
                mm_weight_tile = lm_head_weight[mm_o0 : mm_o0 + FUSED_VOCAB_TILE, mm_k0 : mm_k0 + FUSED_K_TILE]
                mm_acc = pl.matmul_acc(mm_acc, mm_hidden_tile, mm_weight_tile, b_trans=True)
            logits_shards[:, mm_o0 : mm_o0 + FUSED_VOCAB_TILE] = mm_acc

        if VOCAB_TAIL != 0:
            if lm_core == (VOCAB_PER_TP // FUSED_VOCAB_TILE) % matmul_workers:
                mm_tail_o0 = VOCAB_PER_TP // FUSED_VOCAB_TILE * FUSED_VOCAB_TILE
                mm_hidden_t0 = owner_hiddens[:, 0:FUSED_K_TILE]
                mm_weight_t0 = lm_head_weight[mm_tail_o0 : mm_tail_o0 + VOCAB_TAIL, 0:FUSED_K_TILE]
                mm_acc_tail = pl.matmul(mm_hidden_t0, mm_weight_t0, b_trans=True, out_dtype=pl.FP32)
                for mm_tail_kb in pl.pipeline(1, D // FUSED_K_TILE, stage=2):
                    mm_tail_k0 = mm_tail_kb * FUSED_K_TILE
                    mm_hidden_tk = owner_hiddens[:, mm_tail_k0 : mm_tail_k0 + FUSED_K_TILE]
                    mm_weight_tk = lm_head_weight[
                        mm_tail_o0 : mm_tail_o0 + VOCAB_TAIL, mm_tail_k0 : mm_tail_k0 + FUSED_K_TILE
                    ]
                    mm_acc_tail = pl.matmul_acc(mm_acc_tail, mm_hidden_tk, mm_weight_tk, b_trans=True)
                logits_shards[:, mm_tail_o0 : mm_tail_o0 + VOCAB_TAIL] = mm_acc_tail
    return logits_shards


@pl.jit.inline(auto_scope=False)
def _project_local_vocab(local_hiddens: pl.Tensor, lm_head_weight: pl.Tensor, logits: pl.Tensor):
    """Project the TP=1 path without sharing the grouped row specialization.

    PyPTO specializes inline functions by the first static row extent it sees.
    The distributed path uses ``GROUP_LOGIT_ROWS`` while the local fallback uses
    ``MAX_LOGIT_ROWS``; keeping separate entry points prevents the parser from
    conflating those two legal shapes.
    """
    matmul_workers = pl.max(1, pl.min(pl.min((VOCAB_PER_TP + FUSED_VOCAB_TILE - 1) // FUSED_VOCAB_TILE, FUSED_LM_HEAD_CORES), pl.system.available_cluster_count()))
    for lm_core in pl.spmd(matmul_workers, name_hint="lm_head_local_matmul"):
        for mm_ob in pl.range(lm_core, VOCAB_PER_TP // FUSED_VOCAB_TILE, matmul_workers):
            mm_o0 = mm_ob * FUSED_VOCAB_TILE
            mm_hidden0 = local_hiddens[:, 0:FUSED_K_TILE]
            mm_weight0 = lm_head_weight[mm_o0 : mm_o0 + FUSED_VOCAB_TILE, 0:FUSED_K_TILE]
            mm_acc = pl.matmul(mm_hidden0, mm_weight0, b_trans=True, out_dtype=pl.FP32)
            for mm_kb in pl.pipeline(1, D // FUSED_K_TILE, stage=2):
                mm_k0 = mm_kb * FUSED_K_TILE
                mm_hidden_tile = local_hiddens[:, mm_k0 : mm_k0 + FUSED_K_TILE]
                mm_weight_tile = lm_head_weight[mm_o0 : mm_o0 + FUSED_VOCAB_TILE, mm_k0 : mm_k0 + FUSED_K_TILE]
                mm_acc = pl.matmul_acc(mm_acc, mm_hidden_tile, mm_weight_tile, b_trans=True)
            logits[:, mm_o0 : mm_o0 + FUSED_VOCAB_TILE] = mm_acc

        if VOCAB_TAIL != 0:
            if lm_core == (VOCAB_PER_TP // FUSED_VOCAB_TILE) % matmul_workers:
                mm_tail_o0 = VOCAB_PER_TP // FUSED_VOCAB_TILE * FUSED_VOCAB_TILE
                mm_hidden_t0 = local_hiddens[:, 0:FUSED_K_TILE]
                mm_weight_t0 = lm_head_weight[mm_tail_o0 : mm_tail_o0 + VOCAB_TAIL, 0:FUSED_K_TILE]
                mm_acc_tail = pl.matmul(mm_hidden_t0, mm_weight_t0, b_trans=True, out_dtype=pl.FP32)
                for mm_tail_kb in pl.pipeline(1, D // FUSED_K_TILE, stage=2):
                    mm_tail_k0 = mm_tail_kb * FUSED_K_TILE
                    mm_hidden_tk = local_hiddens[:, mm_tail_k0 : mm_tail_k0 + FUSED_K_TILE]
                    mm_weight_tk = lm_head_weight[
                        mm_tail_o0 : mm_tail_o0 + VOCAB_TAIL, mm_tail_k0 : mm_tail_k0 + FUSED_K_TILE
                    ]
                    mm_acc_tail = pl.matmul_acc(mm_acc_tail, mm_hidden_tk, mm_weight_tk, b_trans=True)
                logits[:, mm_tail_o0 : mm_tail_o0 + VOCAB_TAIL] = mm_acc_tail
    return logits


@pl.jit.inline(auto_scope=False)
def lm_head(
    hidden_states: pl.Tensor,
    lm_head_weight: pl.Tensor[[VOCAB_PER_TP, D], pl.BF16],
    logit_row_indices: pl.Tensor[[MAX_LOGIT_ROWS], pl.INT32],
    logits: pl.Tensor[[MAX_LOGIT_ROWS, VOCAB], pl.FP32],
    hidden_window: pld.DistributedTensor[[GROUP_LOGIT_ROWS, D], pl.BF16],
    hidden_done: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    logits_window: pld.DistributedTensor[[MAX_LOGIT_ROWS, VOCAB], pl.FP32],
    logits_done: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    group_base: pl.Scalar[pl.INT32],
    tp_rank: pl.Scalar[pl.INT32],
    done_epoch: pl.Scalar[pl.INT32],
    completed_epochs: pl.Scalar[pl.INT32],
) -> pl.Tensor[[MAX_LOGIT_ROWS, VOCAB], pl.FP32]:
    # Scratch is allocated just outside the scope that first writes it: a
    # create_tensor inside a pl.at yields a tile, not a GM tensor view.
    selected_hidden = pl.create_tensor([MAX_LOGIT_ROWS, D], dtype=pl.BF16)
    owner_hiddens = pl.create_tensor([GROUP_LOGIT_ROWS, D], dtype=pl.BF16)

    # Publish this card's logit rows into every group member's window slot: the
    # window holds one slot per group member and each card writes only its own,
    # `tp_rank * MAX_LOGIT_ROWS`. One block per logit row, one [1, D] put per peer.
    dispatch_tiles = MAX_LOGIT_ROWS
    dispatch_workers = pl.max(1, pl.min(dispatch_tiles, pl.system.available_aiv_count()))
    with pl.spmd(dispatch_workers, name_hint="lm_head_dispatch_push") as _dispatch_push_tid:
        dispatch_worker = pl.tile.get_block_idx()
        for row in pl.range(dispatch_worker, dispatch_tiles, dispatch_workers):
            hidden_rows = pl.tensor.dim(hidden_states, 0)
            source_row_raw = pl.read(logit_row_indices, [row])
            # Clamp so the load address is always inside hidden_states even if a
            # caller hands over a stale index; the -1 guard below decides whether
            # the row is actually used.
            safe_raw = pl.max(pl.min(source_row_raw, hidden_rows - 1), 0)
            # Full-width [1, D] tile: the block owns the whole row.
            selected_hidden[row : row + 1, :] = pl.full([1, D], dtype=pl.BF16, value=0.0)
            if source_row_raw >= 0:
                source_row = pl.cast(safe_raw, target_type=pl.INDEX)
                selected_hidden[row : row + 1, :] = hidden_states[source_row : source_row + 1, :]

            # Self-target rides the same put; put drains before the notify issues.
            for peer_tp in pl.range(TP_SIZE):
                pld.tensor.put(
                    dst=hidden_window,
                    peer=group_base + peer_tp,
                    src=selected_hidden,
                    dst_offsets=[tp_rank * MAX_LOGIT_ROWS + row, 0],
                    src_offsets=[row, 0],
                    shape=[1, D],
                )

            # Notify folded into the push: MAX_LOGIT_ROWS notifies per source per epoch.
            for peer_tp in pl.range(TP_SIZE):
                if peer_tp != tp_rank:
                    pld.system.notify(
                        target=hidden_done,
                        peer=group_base + peer_tp,
                        offsets=[tp_rank, 0],
                        value=1,
                        op=pld.NotifyOp.AtomicAdd,
                    )

    # Wait after all local hidden-row publishes complete.
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="lm_head_dispatch_wait", deps=[_dispatch_push_tid],
               allow_early_resolve=False) as _dwait_tid:
        for owner_tp in pl.range(TP_SIZE):
            if owner_tp != tp_rank:
                pld.system.wait(
                    signal=hidden_done,
                    offsets=[owner_tp, 0],
                    expected=pl.cast(done_epoch * MAX_LOGIT_ROWS, pl.INT32),
                    cmp=pld.WaitCmp.Ge,
                )

    # Window -> matmul operand: a local copy split over k-tiles. Keeps the matmul's
    # auto-dep on owner_hiddens.
    gather_tiles = D // HIDDEN_GATHER_TILE
    gather_workers = pl.max(1, pl.min(gather_tiles, pl.system.available_aiv_count()))
    with pl.spmd(
        gather_workers, name_hint="lm_head_dispatch_gather", deps=[_dwait_tid]
    ) as _dgather_tid:
        gather_worker = pl.tile.get_block_idx()
        for gkb in pl.range(gather_worker, gather_tiles, gather_workers):
            gk0 = gkb * HIDDEN_GATHER_TILE
            owner_hiddens[:, gk0 : gk0 + HIDDEN_GATHER_TILE] = hidden_window[:, gk0 : gk0 + HIDDEN_GATHER_TILE]

    logits_shards = pl.create_tensor([GROUP_LOGIT_ROWS, VOCAB_PER_TP], dtype=pl.FP32)
    _project_vocab(owner_hiddens, lm_head_weight, logits_shards)

    # Send each owner its slice of this card's vocab shard, split over vocab comm
    # tiles: block blk pushes its tiles to every owner.
    push_workers = pl.min(LOGITS_COMM_BLOCKS, pl.system.available_aiv_count())
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="lm_head_acquire_logits") as acquired:
        for peer in pl.range(TP_SIZE):
            if peer != tp_rank:
                pld.system.defer_wait(
                    logits_done, offsets=[peer, 0], expected=(done_epoch - 1) * (LOGITS_COMM_BLOCKS + 1),
                    cmp=pld.WaitCmp.Ge,
                )
    with pl.spmd(push_workers, name_hint="lm_head_combine_push", deps=[acquired]) as _push_tid:
        push_worker = pl.tile.get_block_idx()
        for blk in pl.range(push_worker, LOGITS_COMM_BLOCKS, push_workers):
            vocab_base = tp_rank * VOCAB_PER_TP
            for owner_tp in pl.range(TP_SIZE):
                source_row_base = owner_tp * MAX_LOGIT_ROWS

                # put, not tile.remote_store: remote_store does not drain before the
                # notify issues (PTOAS#872), so the peer's gather reads tiles still in
                # flight. Self-target rides the same put -- a local pl.store makes a new
                # SSA version of logits_window that the gather cannot read across scopes
                # without a comm ctx.
                if blk < N_LOGITS_COMM_TILES:
                    o0 = blk * LOGITS_COMM_TILE
                    pld.tensor.put(
                        dst=logits_window,
                        peer=group_base + owner_tp,
                        src=logits_shards,
                        dst_offsets=[0, vocab_base + o0],
                        src_offsets=[source_row_base, o0],
                        shape=[MAX_LOGIT_ROWS, LOGITS_COMM_TILE],
                    )

                elif LOGITS_COMM_TAIL != 0:
                    tail_o0 = N_LOGITS_COMM_TILES * LOGITS_COMM_TILE
                    pld.tensor.put(
                        dst=logits_window,
                        peer=group_base + owner_tp,
                        src=logits_shards,
                        dst_offsets=[0, vocab_base + tail_o0],
                        src_offsets=[source_row_base, tail_o0],
                        shape=[MAX_LOGIT_ROWS, LOGITS_COMM_TAIL],
                    )

            # Notify folded into the push: each block signals every peer after its own
            # stores, so a peer sees LOGITS_COMM_BLOCKS notifies per source per epoch.
            for owner_tp in pl.range(TP_SIZE):
                if owner_tp != tp_rank:
                    pld.system.notify(
                        target=logits_done,
                        peer=group_base + owner_tp,
                        offsets=[tp_rank, 0],
                        value=1,
                        op=pld.NotifyOp.AtomicAdd,
                    )

    # Wait after all local vocab-shard publishes complete.
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="lm_head_combine_wait", deps=[_push_tid],
               allow_early_resolve=False) as _cwait_tid:
        for src_tp in pl.range(TP_SIZE):
            if src_tp != tp_rank:
                pld.system.wait(
                    signal=logits_done,
                    offsets=[src_tp, 0],
                    expected=pl.cast((done_epoch - 1) * (LOGITS_COMM_BLOCKS + 1) + LOGITS_COMM_BLOCKS, pl.INT32),
                    cmp=pld.WaitCmp.Ge,
                )

    # Assemble full-vocabulary logits, same vocab-tile split. deps on _cwait_tid for
    # the peers' stores; our own tiles ride the local RAW edge on logits_window.
    gather_workers = pl.min(LOGITS_COMM_BLOCKS, pl.system.available_aiv_count())
    with pl.spmd(
        gather_workers, name_hint="lm_head_combine_gather", deps=[_cwait_tid]
    ) as _gather_tid:
        gather_worker = pl.tile.get_block_idx()
        for gblk in pl.range(gather_worker, LOGITS_COMM_BLOCKS, gather_workers):
            for src_tp in pl.range(TP_SIZE):
                src_vocab_base = src_tp * VOCAB_PER_TP
                if gblk < N_LOGITS_COMM_TILES:
                    o0 = gblk * LOGITS_COMM_TILE
                    lo = src_vocab_base + o0
                    logits[:, lo : lo + LOGITS_COMM_TILE] = logits_window[:, lo : lo + LOGITS_COMM_TILE]

                elif LOGITS_COMM_TAIL != 0:
                    tl = src_vocab_base + N_LOGITS_COMM_TILES * LOGITS_COMM_TILE
                    logits[:, tl : tl + LOGITS_COMM_TAIL] = logits_window[:, tl : tl + LOGITS_COMM_TAIL]

    # Publish completion of every local logits-window reader.
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="lm_head_readback_notify", deps=[_gather_tid]) as _readback_notify_tid:
        for peer in pl.range(TP_SIZE):
            if peer != tp_rank:
                pld.system.notify(
                    logits_done, peer=group_base + peer, offsets=[tp_rank, 0],
                    value=1, op=pld.NotifyOp.AtomicAdd,
                )
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="lm_head_readback_wait") as _readback_wait_tid:
        for peer in pl.range(TP_SIZE):
            if peer != tp_rank:
                pld.system.defer_wait(
                    logits_done, offsets=[peer, 0], expected=done_epoch * (LOGITS_COMM_BLOCKS + 1), cmp=pld.WaitCmp.Ge,
                )
    with pl.at(
        level=pl.Level.CORE_GROUP, name_hint="lm_head_signal_retire",
        deps=[_readback_notify_tid, _readback_wait_tid], allow_early_resolve=False,
    ):
        anchor = pl.read(logits, [0, 0])
        if done_epoch == completed_epochs:
            for peer in pl.range(TP_SIZE):
                if peer != tp_rank:
                    pld.system.notify(
                        hidden_done, peer=group_base + tp_rank, offsets=[peer, 0],
                        value=0, op=pld.NotifyOp.Set,
                    )
                    pld.system.notify(
                        logits_done, peer=group_base + tp_rank, offsets=[peer, 0],
                        value=0, op=pld.NotifyOp.Set,
                    )
        pl.write(logits, [0, 0], anchor)
    return logits


@pl.jit.inline
def greedy_sample(
    logits: pl.Tensor[[MAX_LOGIT_ROWS, VOCAB], pl.FP32],
    sampled_ids: pl.Tensor[[MAX_LOGIT_ROWS, SAMPLED_IDS_PAD], pl.INT32],
):
    """Select the first maximum token id from each full-vocabulary logits row."""
    sample_tiles = MAX_LOGIT_ROWS
    sample_workers = pl.max(1, pl.min(sample_tiles, pl.system.available_aiv_count()))
    for sample_worker in pl.spmd(sample_workers, name_hint="lm_head_greedy_sample"):
        for row in pl.range(sample_worker, sample_tiles, sample_workers):
            chunk_idx_init = pl.arange(0, [1, GREEDY_VOCAB_CHUNK], dtype=pl.UINT32)
            chunk_maxima = pl.create_tensor([1, GREEDY_CHUNK_PAD], dtype=pl.FP32)
            chunk_maxima[:, :] = pl.full(
                [1, GREEDY_CHUNK_PAD],
                dtype=pl.FP32,
                value=-3.402823e38,
            )
            # Each vector reduction produces eight neighboring chunk maxima.
            for panel in pl.range(GREEDY_NUM_VOCAB_CHUNKS // 8):
                start = panel * 8 * GREEDY_VOCAB_CHUNK
                panel_scores = pl.tile.load(logits, [row, start], [1, 8 * GREEDY_VOCAB_CHUNK])
                matrix = pl.reshape(panel_scores, [8, GREEDY_VOCAB_CHUNK])
                scratch = pl.create_tile([8, GREEDY_VOCAB_CHUNK], dtype=pl.FP32)
                maxima = pl.reshape(pl.row_max(matrix, tmp_tile=scratch), [1, 8])
                for lane in pl.range(8):
                    pl.write(chunk_maxima, [0, panel * 8 + lane], pl.tile.read(maxima, [0, lane]))
            for chunk in pl.range(GREEDY_NUM_VOCAB_CHUNKS // 8 * 8, GREEDY_NUM_VOCAB_CHUNKS):
                chunk_start = chunk * GREEDY_VOCAB_CHUNK
                scores = logits[
                    row : row + 1,
                    chunk_start : chunk_start + GREEDY_VOCAB_CHUNK,
                ]
                sorted_pairs = pl.sort32(scores, chunk_idx_init)
                sorted_pairs = pl.mrgsort(sorted_pairs, block_len=64)
                sorted_pairs = pl.mrgsort(
                    sorted_pairs[:, 0:GREEDY_VOCAB_CHUNK],
                    sorted_pairs[:, GREEDY_VOCAB_CHUNK : 2 * GREEDY_VOCAB_CHUNK],
                )
                top_pair = sorted_pairs[:, 0 : 2 * GREEDY_TOPK]
                top_values = pl.gather(top_pair, mask_pattern=pl.tile.MaskPattern.P0101)
                pl.write(chunk_maxima, [0, chunk], pl.read(top_values, [0, 0]))

            maxima_idx_init = pl.arange(0, [1, GREEDY_CHUNK_PAD], dtype=pl.UINT32)
            sorted_maxima = pl.sort32(chunk_maxima, maxima_idx_init)
            sorted_maxima = pl.mrgsort(sorted_maxima, block_len=64)
            sorted_maxima = pl.mrgsort(sorted_maxima, block_len=256)
            top_maximum_pair = sorted_maxima[:, 0 : 2 * GREEDY_TOPK]
            top_maximum_values = pl.gather(
                top_maximum_pair,
                mask_pattern=pl.tile.MaskPattern.P0101,
            )
            best_value = pl.read(top_maximum_values, [0, 0])

            # Reverse scans leave the lowest matching index selected, matching
            # torch.argmax's first-occurrence tie behavior.
            winning_chunk = pl.cast(0, pl.INT32)
            for chunk in pl.range(GREEDY_NUM_VOCAB_CHUNKS):
                scan_chunk = GREEDY_NUM_VOCAB_CHUNKS - 1 - chunk
                if pl.read(chunk_maxima, [0, scan_chunk]) == best_value:
                    winning_chunk = pl.cast(scan_chunk, pl.INT32)

            chunk_base = winning_chunk * pl.cast(GREEDY_VOCAB_CHUNK, pl.INT32)
            winning_scores = pl.slice(
                logits,
                [1, GREEDY_VOCAB_CHUNK],
                [pl.cast(row, pl.INDEX), pl.cast(chunk_base, pl.INDEX)],
            )
            winning_offset = pl.cast(0, pl.INT32)
            for offset in pl.range(GREEDY_VOCAB_CHUNK):
                scan_offset = GREEDY_VOCAB_CHUNK - 1 - offset
                if pl.read(winning_scores, [0, scan_offset]) == best_value:
                    winning_offset = pl.cast(scan_offset, pl.INT32)
            sampled_row = pl.create_tensor([1, SAMPLED_IDS_PAD], dtype=pl.INT32)
            sampled_row[:, :] = pl.full(
                [1, SAMPLED_IDS_PAD],
                dtype=pl.INT32,
                value=0,
            )
            pl.write(sampled_row, [0, 0], chunk_base + winning_offset)
            sampled_ids[row : row + 1, :] = sampled_row

    return sampled_ids


@pl.jit.inline(auto_scope=False)
def lm_head_with_sampling(
    hidden_states: pl.Tensor[[T_DYN, D], pl.BF16],
    lm_head_weight: pl.Tensor[[VOCAB_PER_TP, D], pl.BF16],
    logit_row_indices: pl.Tensor[[MAX_LOGIT_ROWS], pl.INT32],
    logits: pl.Tensor[[MAX_LOGIT_ROWS, VOCAB], pl.FP32],
    sampled_ids: pl.Tensor[[MAX_LOGIT_ROWS, SAMPLED_IDS_PAD], pl.INT32],
    hidden_window: pld.DistributedTensor[[GROUP_LOGIT_ROWS, D], pl.BF16],
    hidden_done: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    logits_window: pld.DistributedTensor[[MAX_LOGIT_ROWS, VOCAB], pl.FP32],
    logits_done: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    group_base: pl.Scalar[pl.INT32],
    tp_rank: pl.Scalar[pl.INT32],
    done_epoch: pl.Scalar[pl.INT32],
    completed_epochs: pl.Scalar[pl.INT32],
):
    """Project logits and sample top-1 tokens in one opaque L2 entry."""
    lm_head(
        hidden_states,
        lm_head_weight,
        logit_row_indices,
        logits,
        hidden_window,
        hidden_done,
        logits_window,
        logits_done,
        group_base,
        tp_rank,
        done_epoch,
        completed_epochs,
    )
    greedy_sample(logits, sampled_ids)
    return logits, sampled_ids


@pl.jit.inline(auto_scope=False)
def lm_head_with_device_sampling(
    hidden_states: pl.Tensor[[T_DYN, D], pl.BF16],
    lm_head_weight: pl.Tensor[[VOCAB_PER_TP, D], pl.BF16],
    logit_row_indices: pl.Tensor[[MAX_LOGIT_ROWS], pl.INT32],
    sampling_temperatures: pl.Tensor[[MAX_LOGIT_ROWS], pl.FP32],
    sampling_top_ks: pl.Tensor[[MAX_LOGIT_ROWS], pl.INT32],
    sampling_top_ps: pl.Tensor[[MAX_LOGIT_ROWS], pl.FP32],
    sampling_seeds: pl.Tensor[[MAX_LOGIT_ROWS], pl.INT64],
    sampling_positions: pl.Tensor[[MAX_LOGIT_ROWS], pl.INT32],
    logits: pl.Tensor[[MAX_LOGIT_ROWS, VOCAB], pl.FP32],
    sampled_ids: pl.Tensor[[MAX_LOGIT_ROWS, SAMPLED_IDS_PAD], pl.INT32],
    hidden_window: pld.DistributedTensor[[GROUP_LOGIT_ROWS, D], pl.BF16],
    hidden_done: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    logits_window: pld.DistributedTensor[[MAX_LOGIT_ROWS, VOCAB], pl.FP32],
    logits_done: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    group_base: pl.Scalar[pl.INT32],
    tp_rank: pl.Scalar[pl.INT32],
    done_epoch: pl.Scalar[pl.INT32],
    completed_epochs: pl.Scalar[pl.INT32],
):
    """Project logits and run per-row greedy/stochastic device sampling."""
    lm_head(
        hidden_states,
        lm_head_weight,
        logit_row_indices,
        logits,
        hidden_window,
        hidden_done,
        logits_window,
        logits_done,
        group_base,
        tp_rank,
        done_epoch,
        completed_epochs,
    )
    sample_rows(
        logits,
        logit_row_indices,
        sampling_temperatures,
        sampling_top_ks,
        sampling_top_ps,
        sampling_seeds,
        sampling_positions,
        sampled_ids,
    )
    return logits, sampled_ids


@pl.jit
def l2_lm_head(
    hidden_states: pl.Tensor[[T_DYN, D], pl.BF16],
    lm_head_weight: pl.Tensor[[VOCAB_PER_TP, D], pl.BF16],
    logit_row_indices: pl.Tensor[[MAX_LOGIT_ROWS], pl.INT32],
    logits: pl.Out[pl.Tensor[[MAX_LOGIT_ROWS, VOCAB], pl.FP32]],
    sampled_ids: pl.Out[pl.Tensor[[MAX_LOGIT_ROWS, SAMPLED_IDS_PAD], pl.INT32]],
    hidden_window: pld.DistributedTensor[[GROUP_LOGIT_ROWS, D], pl.BF16],
    hidden_done: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    logits_window: pld.DistributedTensor[[MAX_LOGIT_ROWS, VOCAB], pl.FP32],
    logits_done: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    group_base: pl.Scalar[pl.INT32],
    tp_rank: pl.Scalar[pl.INT32],
    done_epoch: pl.Scalar[pl.INT32],
    completed_epochs: pl.Scalar[pl.INT32],
):
    """Standalone opaque entry for projection plus greedy sampling tests."""
    return lm_head_with_sampling(
        hidden_states,
        lm_head_weight,
        logit_row_indices,
        logits,
        sampled_ids,
        hidden_window,
        hidden_done,
        logits_window,
        logits_done,
        group_base,
        tp_rank,
        done_epoch,
        completed_epochs,
    )


@pl.jit.host
def l3_final_output(
    x_hc: pl.Tensor[[WORLD_SIZE, T_DYN, HC_MULT, D], pl.FP32],
    pre_mix: pl.Tensor[[WORLD_SIZE, T_DYN, HC_MULT], pl.FP32],
    final_norm_weight: pl.Tensor[[WORLD_SIZE, D], pl.BF16],
    lm_head_weight: pl.Array[WORLD_SIZE, pl.Tensor[[VOCAB_PER_TP, D], pl.BF16]],
    logit_row_indices: pl.Tensor[[WORLD_SIZE, MAX_LOGIT_ROWS], pl.INT32],
    logits: pl.Out[pl.Tensor[[WORLD_SIZE, MAX_LOGIT_ROWS, VOCAB], pl.FP32]],
    sampled_ids: pl.Out[pl.Tensor[[WORLD_SIZE, MAX_LOGIT_ROWS, SAMPLED_IDS_PAD], pl.INT32]],
):
    """Collapse final-layer residual/pre-mix, normalize, project and sample.

    Consume the native FP32 state returned by prefill or decode without
    reinitializing it from embeddings. Each row index is rank-local; -1
    produces zero logits and is ignored by the caller, including idle ranks.
    This entry only reads layer state and never mutates caches. Wait for the
    backbone to complete before dispatch and for this call before reading
    logits or reusing state. Use persistent=True with reset_persistent_windows=False for repeated calls.
    Wait for each dispatch to complete on all ranks before the next call.
    """
    x_hc.bind_dynamic(1, T_DYN)
    hidden_buffer = pld.alloc_window_buffer([GROUP_LOGIT_ROWS, D], dtype=pl.BF16)
    hidden_done_buffer = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    logits_buffer = pld.alloc_window_buffer([MAX_LOGIT_ROWS, VOCAB], dtype=pl.FP32)
    logits_done_buffer = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    for epoch_idx in pl.range(REPEAT):
        for rank in pl.range(pld.world_size()):
            hidden_window = pld.window(hidden_buffer, [GROUP_LOGIT_ROWS, D], dtype=pl.BF16)
            hidden_done = pld.window(hidden_done_buffer, [TP_SIZE, 1], dtype=pl.INT32)
            logits_window = pld.window(logits_buffer, [MAX_LOGIT_ROWS, VOCAB], dtype=pl.FP32)
            logits_done = pld.window(logits_done_buffer, [TP_SIZE, 1], dtype=pl.INT32)
            l2_final_output(
                x_hc[rank], pre_mix[rank], final_norm_weight[rank], lm_head_weight[rank],
                logit_row_indices[rank], logits[rank], sampled_ids[rank],
                hidden_window, hidden_done, logits_window, logits_done,
                rank // TP_SIZE * TP_SIZE, rank % TP_SIZE, epoch_idx + 1, REPEAT, device=rank,
            )


@pl.jit.inline(auto_scope=False)
def _final_norm(collapsed: pl.Tensor, final_norm_weight: pl.Tensor, normalized: pl.Tensor):
    rows = pl.tensor.dim(collapsed, 0)
    norm_tiles = (rows + 7) // 8
    norm_workers = pl.max(1, pl.min(norm_tiles, pl.system.available_aiv_count()))
    for norm_worker in pl.spmd(norm_workers, name_hint="final_rms_norm"):
        for norm_block in pl.range(norm_worker, norm_tiles, norm_workers):
            rms_norm_tiled(collapsed, final_norm_weight, normalized, norm_block, rows, output_fp32=False, compensated=True)


def _final_output(
    x_hc: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    pre_mix: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
    final_norm_weight: pl.Tensor[[D], pl.BF16],
    lm_head_weight: pl.Tensor[[VOCAB_PER_TP, D], pl.BF16],
    logit_row_indices: pl.Tensor[[MAX_LOGIT_ROWS], pl.INT32],
    logits: pl.Out[pl.Tensor[[MAX_LOGIT_ROWS, VOCAB], pl.FP32]],
    sampled_ids: pl.Out[pl.Tensor[[MAX_LOGIT_ROWS, SAMPLED_IDS_PAD], pl.INT32]],
    hidden_window: pld.DistributedTensor[[GROUP_LOGIT_ROWS, D], pl.BF16],
    hidden_done: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    logits_window: pld.DistributedTensor[[MAX_LOGIT_ROWS, VOCAB], pl.FP32],
    logits_done: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    group_base: pl.Scalar[pl.INT32],
    tp_rank: pl.Scalar[pl.INT32],
    done_epoch: pl.Scalar[pl.INT32],
    completed_epochs: pl.Scalar[pl.INT32],
):
    """Compose final HC, Norm and LM head from the current layer state."""
    x_hc.bind_dynamic(0, T_DYN)
    rows = pl.tensor.dim(x_hc, 0)
    collapsed = pl.create_tensor([rows, D], dtype=pl.BF16)
    hc_head(x_hc, pre_mix, collapsed)
    normalized = pl.create_tensor([rows, D], dtype=pl.BF16)
    _final_norm(collapsed, final_norm_weight, normalized)
    lm_head_with_sampling(
        normalized, lm_head_weight, logit_row_indices, logits, sampled_ids,
        hidden_window, hidden_done, logits_window, logits_done, group_base, tp_rank, done_epoch, completed_epochs,
    )
    return logits, sampled_ids


final_output = pl.jit.inline(_final_output)
l2_final_output = pl.jit(_final_output)


@pl.jit.inline(auto_scope=False)
def final_output_with_sampling(
    x_hc: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    pre_mix: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
    final_norm_weight: pl.Tensor[[D], pl.BF16],
    lm_head_weight: pl.Tensor[[VOCAB_PER_TP, D], pl.BF16],
    logit_row_indices: pl.Tensor[[MAX_LOGIT_ROWS], pl.INT32],
    sampling_temperatures: pl.Tensor[[MAX_LOGIT_ROWS], pl.FP32],
    sampling_top_ks: pl.Tensor[[MAX_LOGIT_ROWS], pl.INT32],
    sampling_top_ps: pl.Tensor[[MAX_LOGIT_ROWS], pl.FP32],
    sampling_seeds: pl.Tensor[[MAX_LOGIT_ROWS], pl.INT64],
    sampling_positions: pl.Tensor[[MAX_LOGIT_ROWS], pl.INT32],
    logits: pl.Out[pl.Tensor[[MAX_LOGIT_ROWS, VOCAB], pl.FP32]],
    sampled_ids: pl.Out[pl.Tensor[[MAX_LOGIT_ROWS, SAMPLED_IDS_PAD], pl.INT32]],
    hidden_window: pld.DistributedTensor[[GROUP_LOGIT_ROWS, D], pl.BF16],
    hidden_done: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    logits_window: pld.DistributedTensor[[MAX_LOGIT_ROWS, VOCAB], pl.FP32],
    logits_done: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    group_base: pl.Scalar[pl.INT32],
    tp_rank: pl.Scalar[pl.INT32],
    done_epoch: pl.Scalar[pl.INT32],
    completed_epochs: pl.Scalar[pl.INT32],
):
    """Compose final HC, Norm, LM head, and per-row device sampling."""
    x_hc.bind_dynamic(0, T_DYN)
    rows = pl.tensor.dim(x_hc, 0)
    collapsed = pl.create_tensor([rows, D], dtype=pl.BF16)
    hc_head(x_hc, pre_mix, collapsed)
    normalized = pl.create_tensor([rows, D], dtype=pl.BF16)
    _final_norm(collapsed, final_norm_weight, normalized)
    lm_head_with_device_sampling(
        normalized, lm_head_weight, logit_row_indices,
        sampling_temperatures, sampling_top_ks, sampling_top_ps, sampling_seeds, sampling_positions,
        logits, sampled_ids,
        hidden_window, hidden_done, logits_window, logits_done, group_base, tp_rank, done_epoch, completed_epochs,
    )
    return logits, sampled_ids


@pl.jit.inline(auto_scope=False)
def _prepare_output_rows(
    x_hc: pl.Tensor, pre_mix: pl.Tensor, final_norm_weight: pl.Tensor, logit_rows: pl.Tensor,
    normalized: pl.Tensor,
):
    collapsed = pl.create_tensor([MAX_LOGIT_ROWS, D], dtype=pl.BF16)
    hc_head_at_rows(x_hc, pre_mix, logit_rows, collapsed)
    _final_norm(collapsed, final_norm_weight, normalized)
    return normalized


@pl.jit.inline(auto_scope=False)
def local_final_output(
    x_hc: pl.Tensor, pre_mix: pl.Tensor, final_norm_weight: pl.Tensor, lm_head_weight: pl.Tensor,
    logit_rows: pl.Tensor, logits: pl.Tensor, sampled_ids: pl.Tensor,
):
    # The only vocabulary shard is local. Project directly into the caller's logits.
    normalized = pl.create_tensor([MAX_LOGIT_ROWS, D], dtype=pl.BF16)
    _prepare_output_rows(x_hc, pre_mix, final_norm_weight, logit_rows, normalized)
    _project_local_vocab(normalized, lm_head_weight, logits)
    greedy_sample(logits, sampled_ids)
    return logits, sampled_ids


@pl.jit.inline(auto_scope=False)
def local_final_output_with_sampling(
    x_hc: pl.Tensor, pre_mix: pl.Tensor, final_norm_weight: pl.Tensor, lm_head_weight: pl.Tensor,
    logit_rows: pl.Tensor,
    sampling_temperatures: pl.Tensor, sampling_top_ks: pl.Tensor, sampling_top_ps: pl.Tensor,
    sampling_seeds: pl.Tensor, sampling_positions: pl.Tensor,
    logits: pl.Tensor, sampled_ids: pl.Tensor,
):
    # The only vocabulary shard is local. Project directly into the caller's logits.
    normalized = pl.create_tensor([MAX_LOGIT_ROWS, D], dtype=pl.BF16)
    _prepare_output_rows(x_hc, pre_mix, final_norm_weight, logit_rows, normalized)
    _project_local_vocab(normalized, lm_head_weight, logits)
    sample_rows(
        logits,
        logit_rows,
        sampling_temperatures, sampling_top_ks, sampling_top_ps, sampling_seeds, sampling_positions,
        sampled_ids,
    )
    return logits, sampled_ids


@pl.jit.inline(auto_scope=False)
def _clear_output(logits: pl.Tensor, sampled_ids: pl.Tensor):
    # Disabled rows have zero logits and greedy ID 0, including after a live dispatch.
    tiles = MAX_LOGIT_ROWS * VOCAB // LOGITS_COMM_TILE
    flat = pl.reshape(logits, [tiles, LOGITS_COMM_TILE])
    workers = pl.min(tiles, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="prefill_empty_logits"):
        worker = pl.tile.get_block_idx()
        zeros = pl.tile.full([1, LOGITS_COMM_TILE], dtype=pl.FP32, value=0.0)
        for tile in pl.range(worker, tiles, workers):
            pl.store(zeros, [tile, 0], flat)
        if worker == 0:
            pl.store(pl.tile.full([MAX_LOGIT_ROWS, SAMPLED_IDS_PAD], dtype=pl.INT32, value=0),
                     [0, 0], sampled_ids)
    return logits, sampled_ids


@pl.jit.inline(auto_scope=False)
def prefill_final_output(
    x_hc: pl.Tensor, pre_mix: pl.Tensor, final_norm_weight: pl.Tensor, lm_head_weight: pl.Tensor,
    logit_rows: pl.Tensor,
    sampling_temperatures: pl.Tensor, sampling_top_ks: pl.Tensor, sampling_top_ps: pl.Tensor,
    sampling_seeds: pl.Tensor, sampling_positions: pl.Tensor,
    logits: pl.Tensor, sampled_ids: pl.Tensor,
    hidden_window: pld.DistributedTensor, hidden_done: pld.DistributedTensor,
    logits_window: pld.DistributedTensor, logits_done: pld.DistributedTensor,
    group_base: pl.Scalar[pl.INT32], tp_rank: pl.Scalar[pl.INT32], sample_dp_mask: pl.Scalar[pl.INT32],
):
    """All vocab shards of a TP group take the same branch for this one-epoch dispatch."""
    group_bits = pl.cast(sample_dp_mask, pl.INDEX)
    for dp in pl.range(group_base // TP_SIZE):
        group_bits = group_bits // 2
    if group_bits % 2 != 0:
        if TP_SIZE == 1:
            local_final_output_with_sampling(
                x_hc, pre_mix, final_norm_weight, lm_head_weight, logit_rows,
                sampling_temperatures, sampling_top_ks, sampling_top_ps, sampling_seeds, sampling_positions,
                logits, sampled_ids,
            )
        elif pl.tensor.dim(x_hc, 0) > MAX_LOGIT_ROWS:
            normalized = pl.create_tensor([MAX_LOGIT_ROWS, D], dtype=pl.BF16)
            _prepare_output_rows(x_hc, pre_mix, final_norm_weight, logit_rows, normalized)
            compact_ids = pl.create_tensor([MAX_LOGIT_ROWS], dtype=pl.INT32)
            for worker in pl.spmd(1, name_hint="prefill_compact_row_ids"):
                for slot in pl.range(worker, MAX_LOGIT_ROWS):
                    if pl.read(logit_rows, [slot]) >= 0:
                        pl.write(compact_ids, [slot], pl.cast(slot, pl.INT32))
                    else:
                        pl.write(compact_ids, [slot], pl.cast(-1, pl.INT32))
            lm_head_with_device_sampling(
                normalized, lm_head_weight, compact_ids,
                sampling_temperatures, sampling_top_ks, sampling_top_ps, sampling_seeds, sampling_positions,
                logits, sampled_ids,
                hidden_window, hidden_done, logits_window, logits_done, group_base, tp_rank, 1, 1,
            )
        else:
            final_output_with_sampling(
                x_hc, pre_mix, final_norm_weight, lm_head_weight, logit_rows,
                sampling_temperatures, sampling_top_ks, sampling_top_ps, sampling_seeds, sampling_positions,
                logits, sampled_ids,
                hidden_window, hidden_done, logits_window, logits_done, group_base, tp_rank, 1, 1,
            )
    else:
        _clear_output(logits, sampled_ids)
    return logits, sampled_ids


@pl.jit.host
def l3_lm_head(
    hidden_states: pl.Tensor[[WORLD_SIZE, TEST_TOKENS, D], pl.BF16],
    lm_head_weight: pl.Array[WORLD_SIZE, pl.Tensor[[VOCAB_PER_TP, D], pl.BF16]],
    logits: pl.Out[pl.Tensor[[WORLD_SIZE, MAX_LOGIT_ROWS, VOCAB], pl.FP32]],
    sampled_ids: pl.Out[
        pl.Tensor[[WORLD_SIZE, MAX_LOGIT_ROWS, SAMPLED_IDS_PAD], pl.INT32]
    ],
    logit_row_indices: pl.Tensor[[WORLD_SIZE, MAX_LOGIT_ROWS], pl.INT32],
):
    # Windows are group-local: hidden_window holds one row slot per group member,
    # and every card receives only its own full-vocabulary logits.
    hidden_window_buf = pld.alloc_window_buffer(GROUP_LOGIT_ROWS * D * 2)
    logits_window_buf = pld.alloc_window_buffer(MAX_LOGIT_ROWS * VOCAB * 4)
    hidden_done_buf = pld.alloc_window_buffer(TP_SIZE * 4)
    logits_done_buf = pld.alloc_window_buffer(TP_SIZE * 4)

    # Epochs advance inside a dispatch; the final projection clears its signals.
    for epoch_idx in pl.range(REPEAT):
        for r in pl.range(pld.world_size()):
            hidden_window = pld.window(hidden_window_buf, [GROUP_LOGIT_ROWS, D], dtype=pl.BF16)
            hidden_done = pld.window(hidden_done_buf, [TP_SIZE, 1], dtype=pl.INT32)
            logits_window = pld.window(logits_window_buf, [MAX_LOGIT_ROWS, VOCAB], dtype=pl.FP32)
            logits_done = pld.window(logits_done_buf, [TP_SIZE, 1], dtype=pl.INT32)
            l2_lm_head(
                hidden_states[r], lm_head_weight[r], logit_row_indices[r], logits[r],
                sampled_ids[r],
                hidden_window, hidden_done, logits_window, logits_done,
                r // TP_SIZE * TP_SIZE, r % TP_SIZE, epoch_idx + 1, REPEAT, device=r,
            )


def golden_lm_head(tensors):
    import torch

    hidden = tensors["hidden_states"].float()
    # Card r holds shard r % TP_SIZE, so concatenating shards in index order
    # reproduces the global vocabulary order every owner assembles.
    weight = tensors["lm_head_weight"].float()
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
    if "sampled_ids" in tensors:
        tensors["sampled_ids"].zero_()
        tensors["sampled_ids"][:, :, 0] = torch.argmax(
            tensors["logits"],
            dim=-1,
        ).to(torch.int32)


def golden_final_output(tensors):
    """Evaluate HC collapse, BF16 Norm and head projection independently on CPU."""
    import torch

    hidden = []
    for rank in range(WORLD_SIZE):
        collapsed = golden_hc_collapse(tensors["x_hc"][rank], tensors["pre_mix"][rank]).to(torch.bfloat16)
        normalized = golden_rms_norm_tiled(collapsed, tensors["final_norm_weight"][rank])
        hidden.append(normalized.to(torch.bfloat16))
    golden_lm_head({**tensors, "hidden_states": torch.stack(hidden)})


def build_tensor_specs(num_tokens=TEST_TOKENS, *, final=False, request_dp=None):
    import torch
    from golden import TensorSpec

    active = max(min(num_tokens, MAX_LOGIT_ROWS), 0)

    def init_hidden_states():
        generator = torch.Generator().manual_seed(41061)
        return (torch.randn(WORLD_SIZE, TEST_TOKENS, D, generator=generator) * 0.1).to(torch.bfloat16)

    def init_lm_head_weight():
        generator = torch.Generator().manual_seed(41062)
        shards = torch.randn(TP_SIZE, VOCAB_PER_TP, D, generator=generator) / D ** 0.5
        shards = shards.to(torch.bfloat16)
        return torch.stack([shards[r % TP_SIZE] for r in range(WORLD_SIZE)], dim=0)

    def init_logit_row_indices():
        indices = torch.full((WORLD_SIZE, MAX_LOGIT_ROWS), -1, dtype=torch.int32)
        indices[:, :active] = torch.arange(active, dtype=torch.int32)
        if request_dp is not None:
            indices.fill_(-1)
            if active:
                indices[request_dp * TP_SIZE, 0] = min(num_tokens, TEST_TOKENS) - 1
        elif final and DP_SIZE > 1:
            indices[-TP_SIZE:] = -1
        return indices

    specs = [
        TensorSpec(
            "hidden_states",
            [WORLD_SIZE, TEST_TOKENS, D],
            torch.bfloat16,
            init_value=init_hidden_states,
        ),
        # One vocab shard per world rank: card r carries a copy of shard
        # r % TP_SIZE, matching how resident args are handed out per rank. Keep
        # each rank-local shard on its consuming card across dispatches.
        TensorSpec(
            "lm_head_weight",
            [WORLD_SIZE, VOCAB_PER_TP, D],
            torch.bfloat16,
            init_value=init_lm_head_weight,
            resident="stacked",
        ),
        TensorSpec(
            "logits",
            [WORLD_SIZE, MAX_LOGIT_ROWS, VOCAB],
            torch.float32,
        ),
        TensorSpec(
            "sampled_ids",
            [WORLD_SIZE, MAX_LOGIT_ROWS, SAMPLED_IDS_PAD],
            torch.int32,
        ),
        TensorSpec(
            "logit_row_indices",
            [WORLD_SIZE, MAX_LOGIT_ROWS],
            torch.int32,
            init_value=init_logit_row_indices,
        ),
    ]
    if final:
        specs = [
            TensorSpec("x_hc", [WORLD_SIZE, TEST_TOKENS, HC_MULT, D], torch.float32, init_value=torch.randn),
            TensorSpec("pre_mix", [WORLD_SIZE, TEST_TOKENS, HC_MULT], torch.float32, init_value=torch.rand),
            TensorSpec("final_norm_weight", [WORLD_SIZE, D], torch.bfloat16,
                       init_value=torch.ones),
            specs[1], specs[4], specs[2], specs[3],
        ]
    return specs


def compare_sampled_ids(actual, _expected, *, actual_outputs, **_):
    import torch

    expected = torch.zeros_like(actual)
    expected[:, :, 0] = torch.argmax(
        actual_outputs["logits"].cpu(),
        dim=-1,
    ).to(torch.int32)
    if torch.equal(actual, expected):
        return True, ""
    mismatch = actual != expected
    return False, (
        f"sampled_ids mismatch: bad={int(mismatch.sum())}/{actual.numel()} "
        f"actual={actual.tolist()} expected={expected.tolist()}"
    )


@pl.jit
def _sample_logits(
    logits: pl.Tensor[[MAX_LOGIT_ROWS, VOCAB], pl.FP32],
    sampled_ids: pl.Out[pl.Tensor[[MAX_LOGIT_ROWS, SAMPLED_IDS_PAD], pl.INT32]],
):
    return greedy_sample(logits, sampled_ids)


def validate_sampling(args, device):
    import torch
    from golden import TensorSpec, run

    def init_logits():
        logits = torch.randn(MAX_LOGIT_ROWS, VOCAB, generator=torch.Generator().manual_seed(41063))
        logits[0].zero_()
        logits[1, [255, 256]] = 10
        logits[2, -1] = 10
        return logits

    def golden_sample(tensors):
        tensors["sampled_ids"].zero_()
        tensors["sampled_ids"][:, 0] = tensors["logits"].argmax(dim=-1).int()

    result = run(
        fn=_sample_logits,
        specs=[TensorSpec("logits", [MAX_LOGIT_ROWS, VOCAB], torch.float32, init_value=init_logits),
               TensorSpec("sampled_ids", [MAX_LOGIT_ROWS, SAMPLED_IDS_PAD], torch.int32)],
        golden_fn=golden_sample,
        config=dict(backend_type=args.backend_type, execution_mode=args.execution_mode, device_id=device),
        compile_only=args.compile_only,
        rtol=0, atol=0,
    )
    if not result.passed:
        raise SystemExit(result.error or 1)


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    from golden import ratio_allclose, run

    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a2a3"], default="a2a3")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("--tp", type=int, default=TP_SIZE, choices=list(_TP_CHOICES),
                        help="LM-head tensor-parallel world size")
    parser.add_argument("--dp", type=int, default=DP_SIZE, choices=list(_DP_CHOICES),
                        help="DP groups (world size = tp * dp)")
    parser.add_argument("--repeat", type=int, default=REPEAT, choices=list(_REPEAT_CHOICES),
                        help="projections sharing windows, cleared after the final projection")
    parser.add_argument("--num-tokens", type=int, default=TEST_TOKENS,
                        help="Active hidden rows each owner projects (0 = empty shard)")
    parser.add_argument("-d", "--device", type=str,
                        default="0",
                        help="one device for greedy sampling or sixteen for distributed projection")
    parser.add_argument("--enable-chip-swimlane", type=int, nargs="?", const=1, default=0, choices=range(5))
    parser.add_argument("--compile-only", action="store_true", default=False)
    parser.add_argument("--final-output", action="store_true", help="include final HC collapse and Norm")
    parser.add_argument("--runtime-dir", type=str, default=None)
    parser.add_argument("--dump-passes", action="store_true", default=False)
    parser.add_argument("--request-dp", type=int, choices=range(DP_SIZE), default=None)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    device_ids = [int(d) for d in args.device.split(",")]
    if len(device_ids) == 1:
        if args.final_output or args.request_dp is not None or args.runtime_dir or args.report:
            parser.error("distributed projection options require sixteen devices")
        validate_sampling(args, device_ids[0])
        raise SystemExit(0)
    required_devices = WORLD_SIZE
    if len(device_ids) != required_devices or len(set(device_ids)) != required_devices:
        parser.error("exactly sixteen distinct allocated devices are required")
    if (args.tp, args.dp, args.repeat) != (TP_SIZE, DP_SIZE, REPEAT):
        parser.error("parallel sizes and repeat must match import-time specialization")
    if not 0 <= args.num_tokens <= TEST_TOKENS:
        parser.error("num-tokens must fit the standalone input capacity")

    result = run(
        fn=l3_final_output if args.final_output else l3_lm_head,
        specs=build_tensor_specs(args.num_tokens, final=args.final_output,
                                 request_dp=args.request_dp),
        golden_fn=golden_final_output if args.final_output else golden_lm_head,
        compare_fn={
            "logits": ratio_allclose(atol=1e-3, rtol=1e-3, max_error_ratio=0.0),
            "sampled_ids": compare_sampled_ids,
        },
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
        ),
        rtol=1e-3,
        atol=1e-3,
    )
    if args.report:
        report = dict(passed=result.passed, compile_only=args.compile_only, request_dp=args.request_dp,
                      final_output=args.final_output, repeat=REPEAT, work_dir=str(result.work_dir))
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    if not result.passed:
        if result.error:
            print(result.error)
        raise SystemExit(1)
