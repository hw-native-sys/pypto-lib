# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: devices=2
# ci: no-sim
"""Fused single-graph A3 W8A8 DSpark K=5 speculative decode (TP1/DP16 and TP2/DP8 on EP16).

Executes the full proposal-first speculative loop in one L3 dispatch per step:
  1. Device metadata + draft embedding gather (`dspark_prepare_propose`)
  2. 3-layer Drafter backbone + TP1/TP2 LM head (`_dspark_drafter_stage`)
  3. Batched 5-step Markov recurrence (`_batched_markov_stage`)
  4. Target verify metadata + target embedding gather (`decode_prepare_verify`)
  5. On-device Engram n-gram hashing + Host-window table lookup (`dspark_engram_hash` + `_lookup_rows`)
  6. 40-layer Target verify forward (`decode_encoder` + `decode_decoder`, capturing L37-39 taps)
  7. Target TP1/TP2 LM head + TP0-authoritative rejection sampling (`dspark_rejection_sample`)
  8. On-device greedy acceptance + state/Engram-history advance (`decode_accept_greedy`)
  9. Batched 3-layer accepted-context KV projection & publish (`_batched_context_stage`)
"""

import pypto.language as pl
import pypto.language.distributed as pld

import config as C

if __name__ == "__main__":
    import sys as _sys

    _compile_case = None
    for _idx, _arg in enumerate(_sys.argv[1:]):
        if _arg == "--compile-case" and _idx + 2 < len(_sys.argv):
            _compile_case = _sys.argv[_idx + 2]
            break
        if _arg.startswith("--compile-case="):
            _compile_case = _arg.partition("=")[2]
            break
    if _compile_case is not None:
        _tp_s, _cap_s, _fused_s = _compile_case.split(",")
        _tp, _cap, _fused = int(_tp_s), int(_cap_s), bool(int(_fused_s))
        C.configure(
            input_dtype="BF16",
            tp=_tp,
            dp=16 // _tp,
            ep=16,
            decode_capacity=_cap,
            capture_decode_taps=True,
            engram_storage="device",
            fused_moe=_fused,
        )
    else:
        C.configure(
            input_dtype="BF16",
            tp=2,
            dp=8,
            ep=16,
            decode_capacity=16,
            capture_decode_taps=True,
            engram_storage="device",
            fused_moe=False,
        )

from compressor import STATE_WIDTH
from config import (
    BLOCK_SIZE,
    CAPTURE_DECODE_TAPS,
    COMPRESSED_CACHE_GROUP,
    EP_SIZE,
    INDEX_CACHE_GROUP,
    LOCAL_T_DYN,
    QA_KV_DTYPE,
    ROUTED_DOWN_K,
    ROUTED_DOWN_N,
    ROUTED_LAYOUT,
    ROUTED_UP_K,
    ROUTED_UP_N,
    STATE_BLOCKS_DYN,
    STATE_CAPACITY,
    SWA_LAYER_COUNT,
    TP_SIZE,
    WINDOW_CACHE_GROUP,
    DSPARK as S,
    FLASH as M,
)
from decode_fwd import (
    C2A_SOURCE_COUNT,
    DECODE_CAPACITY,
    FWD_CMP_BLOCKS_DYN,
    FWD_INDEX_BLOCKS_DYN,
    FWD_ORI_BLOCKS_DYN,
    FWD_STATE_BLOCKS_DYN,
    INDEX_SOURCE_COUNT,
    KV_SOURCE_COUNT,
    MOE_TOKENS as TARGET_MOE_TOKENS,
    ROUTED_RECV_ROWS as TARGET_ROUTED_RECV_ROWS,
    _idle_round_entry,
    decode_decoder,
    decode_encoder,
)
from decode_metadata import (
    C1A_TABLE_DYN,
    C2A_TABLE_DYN,
    DRAFT_ATTENTION_INDICES,
    DRAFT_CACHE_ROWS_DYN,
    DRAFT_CAPACITY,
    DRAFT_LAYERS,
    DRAFT_LAYER_STRIDE,
    DRAFT_QUERY_ROWS,
    DSPARK_MAX_REQS,
    DSPARK_NOISE_TOKEN_ID,
    SEED_PAYLOAD_WIDTH,
    STATE_ENGRAM_HISTORY_START,
    STATE_META_STORAGE,
    STATE_TOKEN_STORAGE,
    STATE_TOKEN_WIDTH,
    TARGET_ACTIVE_MAX,
    TARGET_CAPACITY,
    VERIFY_ROWS,
    WINDOW_TABLE_DYN,
    decode_accept_greedy,
    decode_prepare_verify,
    draft_attention_layered,
    dspark_apply_seeds,
    dspark_prepare_propose,
    publish_context_layered,
)
from dspark_context import TAP_ROWS_DYN, TAP_WIDTH, kv_projection_gemm, main_projection
from dspark_markov import R as MARKOV_RANK, markov_projection
from engram import ENGRAM_K, KV_OUT
from engram_device import (
    ENGRAM_CHUNK_IDS,
    ENGRAM_SHARD_ROWS,
    ENGRAM_SIGNAL_PAD,
    HEAD_DIM as ENGRAM_HEAD_DIM,
    N_HASH_COLS,
    _lookup_rows_hccs,
    dspark_engram_hash,
)
from hc import hc_decode_mixes, hc_head, hc_head_norm_qkv_decode
from input_pack import VOCAB_DYN
from lm_head import (
    GREEDY_VOCAB_CHUNK,
    LOGITS_COMM_BLOCKS,
    LOGITS_COMM_TAIL,
    LOGITS_COMM_TILE,
    N_LOGITS_COMM_TILES,
    SAMPLED_IDS_PAD,
    VOCAB,
    _final_norm,
)
from sample import dspark_rejection_sample
from decode_moe import META_COLS, META_ROWS
from moe import AUX_WIDTH, N_LOCAL_EXPERTS, SIGNAL_PAD, clear_moe_signals, moe_sublayer, prefill_ffn_restore
from o_proj import (
    ATTN_PARTIAL_WIDTH,
    decode_local_tp_post,
    decode_o_proj_nz,
    decode_tp_output_post,
    retire_prefill_signals,
)
from qkv_proj_rope import ROPE_ROWS_DYN, decode_qkv_proj_rope, normalize_rotate_kv
from rmsnorm import rms_norm_tiled


# Model dimensions (TP1/DP16 and TP2/DP8 on EP16 for A3 fused DSpark decode).
if TP_SIZE not in (1, 2):
    raise ValueError(f"decode_fwd_dspark requires TP_SIZE in (1, 2), got {TP_SIZE}")
if not CAPTURE_DECODE_TAPS:
    raise ValueError("decode_fwd_dspark requires CAPTURE_DECODE_TAPS == True")
allowed_capacities = (16, 32) if TP_SIZE == 1 else (16, 32, 80)
if DECODE_CAPACITY not in allowed_capacities:
    raise ValueError(
        f"decode_fwd_dspark with TP_SIZE={TP_SIZE} requires DECODE_CAPACITY in {allowed_capacities}, "
        f"got {DECODE_CAPACITY}"
    )

D = M.hidden_size
HC_MULT = M.hc_mult
HC_DIM = M.hc_dim
MIX_HC = M.mix_hc
HEAD_DIM = M.head_dim
ROPE_DIM = M.qk_rope_head_dim
ROPE_HALF = ROPE_DIM // 2
Q_LORA = M.q_lora_rank
O_LORA = M.o_lora_rank
LOCAL_H = M.num_attention_heads // TP_SIZE
LOCAL_O_GROUPS = M.o_groups // TP_SIZE
LOCAL_O_WIDTH = LOCAL_O_GROUPS * O_LORA
O_GROUP_IN = M.num_attention_heads * HEAD_DIM // M.o_groups
MOE_INTER = M.moe_intermediate_size
INDEX_H = M.index_n_heads
INDEX_DIM = M.index_head_dim
N_LAYERS = M.num_hidden_layers
N_EXPERTS = EP_SIZE * N_LOCAL_EXPERTS
TARGET_TOPK = M.num_experts_per_tok
VOCAB_PER_TP = VOCAB // TP_SIZE
WINDOW = M.sliding_window
ENGRAM_MAX_NGRAM = M.engram_max_ngram_size

# Drafter dimensions.
DRAFT_EXPERTS = S.experts
DRAFT_LOCAL_EXPERTS = S.local_experts
DRAFT_TOPK = S.top_k
DRAFT_GATE_TOPK = 8
DRAFT_MOE_TOKENS = TARGET_MOE_TOKENS
MARKOV_GEMM_CAPACITY = 16
GREEDY_ROWS_DYN = pl.dynamic("A3_DSPARK_GREEDY_ROWS_DYN")
LM_HEAD_M_TILE = 16
LM_HEAD_K_TILE = 256
LM_HEAD_VOCAB_TILE = 256
LM_HEAD_VOCAB_TAIL = VOCAB_PER_TP % LM_HEAD_VOCAB_TILE
LM_HEAD_CORES = 24
SPLIT_INDEX = TP_SIZE == 2 and VERIFY_ROWS == 6
INDEX_WIN_ROWS = DECODE_CAPACITY if TP_SIZE == 2 else 1
INDEX_WIN_COLS = M.index_topk
TP_LOGITS_WIN_ROWS = DECODE_CAPACITY if TP_SIZE > 1 else 1
TP_LOGITS_WIN_COLS = VOCAB if TP_SIZE > 1 else 16
TP_SAMPLED_WIN_ROWS = DECODE_CAPACITY if TP_SIZE > 1 else 1
ARGMAX_PANELS = 32
ARGMAX_PANEL_CHUNKS = 16
ARGMAX_PANEL_PAD = 16


@pl.jit.inline(auto_scope=False)
def _project_local_vocab_active(
    local_hiddens: pl.Tensor,
    lm_head_weight: pl.Tensor,
    logits: pl.Tensor,
    active_rows: pl.Scalar[pl.INT32],
):
    """Project only ceil(active_rows / 16) M-tiles of local_hiddens against full TP1 vocab."""
    if active_rows > 0:
        m_tiles = (active_rows + LM_HEAD_M_TILE - 1) // LM_HEAD_M_TILE
        vocab_tiles = VOCAB // LM_HEAD_VOCAB_TILE
        matmul_workers = pl.max(
            1, pl.min(pl.min(vocab_tiles, LM_HEAD_CORES), pl.system.available_cluster_count())
        )
        for lm_core in pl.spmd(matmul_workers, name_hint="a3_dspark_lm_head_active"):
            for mm_ob in pl.range(lm_core, vocab_tiles, matmul_workers):
                mm_o0 = mm_ob * LM_HEAD_VOCAB_TILE
                for m_tile in pl.range(m_tiles):
                    m0 = m_tile * LM_HEAD_M_TILE
                    mm_hidden0 = pl.slice(local_hiddens, [LM_HEAD_M_TILE, LM_HEAD_K_TILE], [m0, 0])
                    mm_weight0 = lm_head_weight[mm_o0 : mm_o0 + LM_HEAD_VOCAB_TILE, 0:LM_HEAD_K_TILE]
                    mm_acc = pl.matmul(mm_hidden0, mm_weight0, b_trans=True, out_dtype=pl.FP32)
                    for mm_kb in pl.pipeline(1, D // LM_HEAD_K_TILE, stage=2):
                        mm_k0 = mm_kb * LM_HEAD_K_TILE
                        mm_hidden_tile = pl.slice(
                            local_hiddens, [LM_HEAD_M_TILE, LM_HEAD_K_TILE], [m0, mm_k0]
                        )
                        mm_weight_tile = lm_head_weight[
                            mm_o0 : mm_o0 + LM_HEAD_VOCAB_TILE, mm_k0 : mm_k0 + LM_HEAD_K_TILE
                        ]
                        mm_acc = pl.matmul_acc(mm_acc, mm_hidden_tile, mm_weight_tile, b_trans=True)
                    logits[m0 : m0 + LM_HEAD_M_TILE, mm_o0 : mm_o0 + LM_HEAD_VOCAB_TILE] = mm_acc
    return logits


@pl.jit.inline(auto_scope=False)
def _project_tp_vocab_active(
    local_hiddens: pl.Tensor,
    lm_head_weight: pl.Tensor,
    logits: pl.Tensor,
    logits_window: pld.DistributedTensor,
    logits_done: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    active_rows: pl.Scalar[pl.INT32],
    group_base: pl.Scalar[pl.INT32],
    tp_rank: pl.Scalar[pl.INT32],
):
    """Project replicated active hidden rows against TP vocab shard and all-gather full logits across TP peers."""
    if active_rows > 0:
        rows_cap = pl.tensor.dim(logits, 0)
        logits_shard = pl.create_tensor([rows_cap, VOCAB_PER_TP], dtype=pl.FP32)
        m_tiles = (active_rows + LM_HEAD_M_TILE - 1) // LM_HEAD_M_TILE
        m_rows = m_tiles * LM_HEAD_M_TILE
        vocab_tiles = VOCAB_PER_TP // LM_HEAD_VOCAB_TILE
        total_tiles = (VOCAB_PER_TP + LM_HEAD_VOCAB_TILE - 1) // LM_HEAD_VOCAB_TILE
        matmul_workers = pl.max(
            1, pl.min(pl.min(total_tiles, LM_HEAD_CORES), pl.system.available_cluster_count())
        )
        for lm_core in pl.spmd(matmul_workers, name_hint="a3_dspark_tp_lm_head_matmul"):
            for mm_ob in pl.range(lm_core, vocab_tiles, matmul_workers):
                mm_o0 = mm_ob * LM_HEAD_VOCAB_TILE
                for m_tile in pl.range(m_tiles):
                    m0 = m_tile * LM_HEAD_M_TILE
                    mm_hidden0 = pl.slice(local_hiddens, [LM_HEAD_M_TILE, LM_HEAD_K_TILE], [m0, 0])
                    mm_weight0 = lm_head_weight[mm_o0 : mm_o0 + LM_HEAD_VOCAB_TILE, 0:LM_HEAD_K_TILE]
                    mm_acc = pl.matmul(mm_hidden0, mm_weight0, b_trans=True, out_dtype=pl.FP32)
                    for mm_kb in pl.pipeline(1, D // LM_HEAD_K_TILE, stage=2):
                        mm_k0 = mm_kb * LM_HEAD_K_TILE
                        mm_hidden_tile = pl.slice(
                            local_hiddens, [LM_HEAD_M_TILE, LM_HEAD_K_TILE], [m0, mm_k0]
                        )
                        mm_weight_tile = lm_head_weight[
                            mm_o0 : mm_o0 + LM_HEAD_VOCAB_TILE, mm_k0 : mm_k0 + LM_HEAD_K_TILE
                        ]
                        mm_acc = pl.matmul_acc(mm_acc, mm_hidden_tile, mm_weight_tile, b_trans=True)
                    logits_shard[m0 : m0 + LM_HEAD_M_TILE, mm_o0 : mm_o0 + LM_HEAD_VOCAB_TILE] = mm_acc
            if LM_HEAD_VOCAB_TAIL != 0:
                if lm_core == vocab_tiles % matmul_workers:
                    tail_o0 = vocab_tiles * LM_HEAD_VOCAB_TILE
                    for m_tile in pl.range(m_tiles):
                        m0 = m_tile * LM_HEAD_M_TILE
                        mm_hidden_t0 = pl.slice(local_hiddens, [LM_HEAD_M_TILE, LM_HEAD_K_TILE], [m0, 0])
                        mm_weight_t0 = lm_head_weight[tail_o0 : tail_o0 + LM_HEAD_VOCAB_TAIL, 0:LM_HEAD_K_TILE]
                        mm_acc_tail = pl.matmul(mm_hidden_t0, mm_weight_t0, b_trans=True, out_dtype=pl.FP32)
                        for mm_tail_kb in pl.pipeline(1, D // LM_HEAD_K_TILE, stage=2):
                            mm_tail_k0 = mm_tail_kb * LM_HEAD_K_TILE
                            mm_hidden_tk = pl.slice(
                                local_hiddens, [LM_HEAD_M_TILE, LM_HEAD_K_TILE], [m0, mm_tail_k0]
                            )
                            mm_weight_tk = lm_head_weight[
                                tail_o0 : tail_o0 + LM_HEAD_VOCAB_TAIL,
                                mm_tail_k0 : mm_tail_k0 + LM_HEAD_K_TILE,
                            ]
                            mm_acc_tail = pl.matmul_acc(mm_acc_tail, mm_hidden_tk, mm_weight_tk, b_trans=True)
                        logits_shard[m0 : m0 + LM_HEAD_M_TILE, tail_o0 : tail_o0 + LM_HEAD_VOCAB_TAIL] = mm_acc_tail

        push_workers = pl.min(LOGITS_COMM_BLOCKS, pl.system.available_aiv_count())
        with pl.spmd(push_workers, name_hint="a3_dspark_tp_logits_push") as _push_tid:
            push_worker = pl.tile.get_block_idx()
            for blk in pl.range(push_worker, LOGITS_COMM_BLOCKS, push_workers):
                vocab_base = tp_rank * VOCAB_PER_TP
                for owner_tp in pl.range(TP_SIZE):
                    if blk < N_LOGITS_COMM_TILES:
                        o0 = blk * LOGITS_COMM_TILE
                        pld.tensor.put(
                            dst=logits_window,
                            peer=group_base + owner_tp,
                            src=logits_shard,
                            dst_offsets=[0, vocab_base + o0],
                            src_offsets=[0, o0],
                            shape=[pl.cast(m_rows, pl.INDEX), LOGITS_COMM_TILE],
                            chunk_rows=LM_HEAD_M_TILE,
                        )
                    elif LOGITS_COMM_TAIL != 0:
                        tail_o0 = N_LOGITS_COMM_TILES * LOGITS_COMM_TILE
                        pld.tensor.put(
                            dst=logits_window,
                            peer=group_base + owner_tp,
                            src=logits_shard,
                            dst_offsets=[0, vocab_base + tail_o0],
                            src_offsets=[0, tail_o0],
                            shape=[pl.cast(m_rows, pl.INDEX), LOGITS_COMM_TAIL],
                            chunk_rows=LM_HEAD_M_TILE,
                        )
                for owner_tp in pl.range(TP_SIZE):
                    if owner_tp != tp_rank:
                        pld.system.notify(
                            target=logits_done,
                            peer=group_base + owner_tp,
                            offsets=[tp_rank, 0],
                            value=1,
                            op=pld.NotifyOp.AtomicAdd,
                        )

        with pl.at(
            level=pl.Level.CORE_GROUP,
            name_hint="a3_dspark_tp_logits_wait",
            deps=[_push_tid],
            allow_early_resolve=False,
        ) as _cwait_tid:
            for src_tp in pl.range(TP_SIZE):
                if src_tp != tp_rank:
                    pld.system.wait(
                        signal=logits_done,
                        offsets=[src_tp, 0],
                        expected=pl.cast(LOGITS_COMM_BLOCKS, pl.INT32),
                        cmp=pld.WaitCmp.Ge,
                    )

        gather_workers = pl.min(LOGITS_COMM_BLOCKS, pl.system.available_aiv_count())
        with pl.spmd(
            gather_workers, name_hint="a3_dspark_tp_logits_gather", deps=[_cwait_tid]
        ) as _gather_tid:
            gather_worker = pl.tile.get_block_idx()
            for gblk in pl.range(gather_worker, LOGITS_COMM_BLOCKS, gather_workers):
                for src_tp in pl.range(TP_SIZE):
                    src_vocab_base = src_tp * VOCAB_PER_TP
                    if gblk < N_LOGITS_COMM_TILES:
                        lo = src_vocab_base + gblk * LOGITS_COMM_TILE
                        for m_tile in pl.range(m_tiles):
                            r0 = m_tile * LM_HEAD_M_TILE
                            logits[r0 : r0 + LM_HEAD_M_TILE, lo : lo + LOGITS_COMM_TILE] = logits_window[
                                r0 : r0 + LM_HEAD_M_TILE, lo : lo + LOGITS_COMM_TILE
                            ]
                    elif LOGITS_COMM_TAIL != 0:
                        tl = src_vocab_base + N_LOGITS_COMM_TILES * LOGITS_COMM_TILE
                        for m_tile in pl.range(m_tiles):
                            r0 = m_tile * LM_HEAD_M_TILE
                            logits[r0 : r0 + LM_HEAD_M_TILE, tl : tl + LOGITS_COMM_TAIL] = logits_window[
                                r0 : r0 + LM_HEAD_M_TILE, tl : tl + LOGITS_COMM_TAIL
                            ]

        with pl.at(
            level=pl.Level.CORE_GROUP, name_hint="a3_dspark_tp_logits_readback_notify", deps=[_gather_tid]
        ) as _readback_notify_tid:
            for peer in pl.range(TP_SIZE):
                if peer != tp_rank:
                    pld.system.notify(
                        logits_done,
                        peer=group_base + peer,
                        offsets=[tp_rank, 0],
                        value=1,
                        op=pld.NotifyOp.AtomicAdd,
                    )
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="a3_dspark_tp_logits_readback_wait") as _readback_wait_tid:
            for peer in pl.range(TP_SIZE):
                if peer != tp_rank:
                    pld.system.defer_wait(
                        logits_done,
                        offsets=[peer, 0],
                        expected=LOGITS_COMM_BLOCKS + 1,
                        cmp=pld.WaitCmp.Ge,
                    )
        with pl.at(
            level=pl.Level.CORE_GROUP,
            name_hint="a3_dspark_tp_logits_retire",
            deps=[_readback_notify_tid, _readback_wait_tid],
            allow_early_resolve=False,
        ):
            anchor = pl.read(logits, [0, 0])
            for peer in pl.range(TP_SIZE):
                if peer != tp_rank:
                    pld.system.notify(
                        logits_done,
                        peer=group_base + tp_rank,
                        offsets=[peer, 0],
                        value=0,
                        op=pld.NotifyOp.Set,
                    )
            pl.write(logits, [0, 0], anchor)
    return logits


@pl.jit.inline(auto_scope=False)
def _broadcast_tp_sampled_ids(
    sampled_ids: pl.Tensor,
    sampled_window: pld.DistributedTensor,
    sampled_done: pld.DistributedTensor,
    active_rows: pl.Scalar[pl.INT32],
    group_base: pl.Scalar[pl.INT32],
    tp_rank: pl.Scalar[pl.INT32],
):
    """Broadcast TP0's sampled token decisions across the TP group and retire signals."""
    if active_rows > 0:
        m_tiles = (active_rows + LM_HEAD_M_TILE - 1) // LM_HEAD_M_TILE
        m_rows = m_tiles * LM_HEAD_M_TILE
        with pl.spmd(1, name_hint="a3_dspark_tp_sampled_push") as _spush_tid:
            push_worker = pl.tile.get_block_idx()
            if push_worker == 0 and tp_rank == 0:
                for peer in pl.range(1, TP_SIZE):
                    pld.tensor.put(
                        dst=sampled_window,
                        peer=group_base + peer,
                        src=sampled_ids,
                        dst_offsets=[0, 0],
                        src_offsets=[0, 0],
                        shape=[pl.cast(m_rows, pl.INDEX), SAMPLED_IDS_PAD],
                        chunk_rows=LM_HEAD_M_TILE,
                    )
                    pld.system.notify(
                        target=sampled_done,
                        peer=group_base + peer,
                        offsets=[0, 0],
                        value=1,
                        op=pld.NotifyOp.AtomicAdd,
                    )
        with pl.at(
            level=pl.Level.CORE_GROUP,
            name_hint="a3_dspark_tp_sampled_wait",
            deps=[_spush_tid],
            allow_early_resolve=False,
        ) as _swait_tid:
            if tp_rank != 0:
                pld.system.defer_wait(
                    signal=sampled_done,
                    offsets=[0, 0],
                    expected=pl.cast(1, pl.INT32),
                    cmp=pld.WaitCmp.Ge,
                )
        gather_workers = pl.max(1, pl.min(m_tiles, pl.system.available_aiv_count()))
        with pl.spmd(
            gather_workers, name_hint="a3_dspark_tp_sampled_gather", deps=[_swait_tid]
        ) as _sgather_tid:
            gather_worker = pl.tile.get_block_idx()
            if tp_rank != 0:
                for m_tile in pl.range(gather_worker, m_tiles, gather_workers):
                    r0 = m_tile * LM_HEAD_M_TILE
                    sampled_ids[r0 : r0 + LM_HEAD_M_TILE, 0:SAMPLED_IDS_PAD] = sampled_window[
                        r0 : r0 + LM_HEAD_M_TILE, 0:SAMPLED_IDS_PAD
                    ]
        with pl.at(
            level=pl.Level.CORE_GROUP,
            name_hint="a3_dspark_tp_sampled_readback_notify",
            deps=[_sgather_tid],
        ) as _sread_notify_tid:
            if tp_rank != 0:
                pld.system.notify(
                    sampled_done,
                    peer=group_base + tp_rank,
                    offsets=[0, 0],
                    value=0,
                    op=pld.NotifyOp.Set,
                )
                pld.system.notify(
                    sampled_done,
                    peer=group_base,
                    offsets=[tp_rank, 0],
                    value=1,
                    op=pld.NotifyOp.AtomicAdd,
                )
        with pl.at(
            level=pl.Level.CORE_GROUP,
            name_hint="a3_dspark_tp_sampled_readback_wait",
        ) as _sread_wait_tid:
            if tp_rank == 0:
                for peer in pl.range(1, TP_SIZE):
                    pld.system.defer_wait(
                        sampled_done,
                        offsets=[peer, 0],
                        expected=1,
                        cmp=pld.WaitCmp.Ge,
                    )
        with pl.at(
            level=pl.Level.CORE_GROUP,
            name_hint="a3_dspark_tp_sampled_retire",
            deps=[_sread_notify_tid, _sread_wait_tid],
            allow_early_resolve=False,
        ):
            anchor = pl.read(sampled_ids, [0, 0])
            if tp_rank == 0:
                for peer in pl.range(1, TP_SIZE):
                    pld.system.notify(
                        sampled_done,
                        peer=group_base,
                        offsets=[peer, 0],
                        value=0,
                        op=pld.NotifyOp.Set,
                    )
            pl.write(sampled_ids, [0, 0], anchor)
    return sampled_ids


@pl.jit.inline(auto_scope=False)
def _greedy_sample_active(
    logits: pl.Tensor[[GREEDY_ROWS_DYN, VOCAB], pl.FP32],
    sampled_ids: pl.Tensor[[GREEDY_ROWS_DYN, SAMPLED_IDS_PAD], pl.INT32],
    active_rows: pl.Scalar[pl.INT32],
):
    """Select the first argmax token ID for rows [0, active_rows) in parallel across 32 vocab panels."""
    if active_rows > 0:
        rows_cap = pl.tensor.dim(logits, 0)
        panel_vals = pl.create_tensor([rows_cap, ARGMAX_PANELS, ARGMAX_PANEL_PAD], dtype=pl.FP32)
        panel_cols = pl.create_tensor([rows_cap, ARGMAX_PANELS, ARGMAX_PANEL_PAD], dtype=pl.INT32)
        total_panels = active_rows * ARGMAX_PANELS
        workers = pl.max(1, pl.min(total_panels, pl.system.available_aiv_count()))
        with pl.spmd(workers, name_hint="a3_dspark_greedy_panels"):
            worker = pl.tile.get_block_idx()
            for work in pl.range(worker, total_panels, workers):
                row = work // ARGMAX_PANELS
                panel = work % ARGMAX_PANELS
                chunk_base = panel * ARGMAX_PANEL_CHUNKS
                scores0 = pl.tile.load(logits, [row, chunk_base * GREEDY_VOCAB_CHUNK], [1, 8 * GREEDY_VOCAB_CHUNK])
                mat0 = pl.reshape(scores0, [8, GREEDY_VOCAB_CHUNK])
                tmp0 = pl.create_tile([8, GREEDY_VOCAB_CHUNK], dtype=pl.FP32)
                max0 = pl.reshape(pl.row_max(mat0, tmp_tile=tmp0), [1, 8])
                best_val = pl.tile.read(max0, [0, 0])
                best_chunk = chunk_base
                for lane in pl.range(1, 8):
                    v = pl.tile.read(max0, [0, lane])
                    if v > best_val:
                        best_val = v
                        best_chunk = chunk_base + lane
                if panel < ARGMAX_PANELS - 1:
                    scores1 = pl.tile.load(
                        logits, [row, (chunk_base + 8) * GREEDY_VOCAB_CHUNK], [1, 8 * GREEDY_VOCAB_CHUNK]
                    )
                    mat1 = pl.reshape(scores1, [8, GREEDY_VOCAB_CHUNK])
                    tmp1 = pl.create_tile([8, GREEDY_VOCAB_CHUNK], dtype=pl.FP32)
                    max1 = pl.reshape(pl.row_max(mat1, tmp_tile=tmp1), [1, 8])
                    for lane in pl.range(8):
                        v = pl.tile.read(max1, [0, lane])
                        if v > best_val:
                            best_val = v
                            best_chunk = chunk_base + 8 + lane
                else:
                    scores_last = pl.tile.load(
                        logits, [row, (chunk_base + 8) * GREEDY_VOCAB_CHUNK], [1, GREEDY_VOCAB_CHUNK]
                    )
                    for off in pl.range(GREEDY_VOCAB_CHUNK):
                        v_last = pl.tile.read(scores_last, [0, off])
                        if v_last > best_val:
                            best_val = v_last
                            best_chunk = chunk_base + 8
                win_tile = pl.tile.load(logits, [row, best_chunk * GREEDY_VOCAB_CHUNK], [1, GREEDY_VOCAB_CHUNK])
                win_off = pl.cast(0, pl.INT32)
                for off in pl.range(GREEDY_VOCAB_CHUNK):
                    scan_off = GREEDY_VOCAB_CHUNK - 1 - off
                    if pl.tile.read(win_tile, [0, scan_off]) == best_val:
                        win_off = pl.cast(scan_off, pl.INT32)
                val_row = pl.tile.full([1, ARGMAX_PANEL_PAD], dtype=pl.FP32, value=-3.402823e38)
                col_row = pl.tile.full([1, ARGMAX_PANEL_PAD], dtype=pl.INT32, value=0)
                pl.tile.write(val_row, [0, 0], best_val)
                pl.tile.write(col_row, [0, 0], pl.cast(best_chunk * GREEDY_VOCAB_CHUNK, pl.INT32) + win_off)
                pl.store(val_row, [row, panel, 0], panel_vals)
                pl.store(col_row, [row, panel, 0], panel_cols)
        merge_workers = pl.max(1, pl.min(active_rows, pl.system.available_aiv_count()))
        with pl.spmd(merge_workers, name_hint="a3_dspark_greedy_merge"):
            worker = pl.tile.get_block_idx()
            for row in pl.range(worker, active_rows, merge_workers):
                best_val = pl.read(panel_vals, [row, 0, 0])
                best_col = pl.read(panel_cols, [row, 0, 0])
                for panel in pl.range(1, ARGMAX_PANELS):
                    v = pl.read(panel_vals, [row, panel, 0])
                    if v > best_val:
                        best_val = v
                        best_col = pl.read(panel_cols, [row, panel, 0])
                sampled_row = pl.tile.full([1, SAMPLED_IDS_PAD], dtype=pl.INT32, value=0)
                pl.tile.write(sampled_row, [0, 0], best_col)
                pl.store(sampled_row, [row, 0], sampled_ids)
    return sampled_ids


@pl.jit.inline(auto_scope=False)
def _draft_sublayer_layered(
    x_hc: pl.Tensor,
    incoming_pre_mix: pl.Tensor,
    hc_attn_fn: pl.Tensor,
    hc_attn_scale: pl.Tensor,
    hc_attn_base: pl.Tensor,
    attn_norm_weight: pl.Tensor,
    wq_a: pl.Tensor,
    wq_a_scale: pl.Tensor,
    q_norm_weight: pl.Tensor,
    wq_b: pl.Tensor,
    wq_b_scale: pl.Tensor,
    wkv: pl.Tensor,
    wkv_scale: pl.Tensor,
    kv_norm_weight: pl.Tensor,
    attn_sink: pl.Tensor,
    wo_a: pl.Tensor,
    wo_b: pl.Tensor,
    rope_cos: pl.Tensor,
    rope_sin: pl.Tensor,
    window_slots: pl.Tensor,
    window_indices: pl.Tensor,
    draft_cache_flat: pl.Tensor,
    layer_offset: pl.Scalar[pl.INDEX],
    attention_output: pl.Tensor,
    attention_hidden: pl.Tensor,
    attention_pre_mix: pl.Tensor,
    ffn_input: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    output_window: pld.DistributedTensor,
    output_arrived: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    group_base: pl.Scalar[pl.INT32],
    tp_rank: pl.Scalar[pl.INT32],
    attention_epoch: pl.Scalar[pl.INT32],
):
    """Run one multi-request drafter SWA attention sublayer over flat slot-major draft_cache."""
    tokens = pl.tensor.dim(x_hc, 0)
    post_mix = pl.create_tensor([tokens, HC_MULT], dtype=pl.FP32)
    residual_mix = pl.create_tensor([tokens, HC_MULT, HC_MULT], dtype=pl.FP32)
    x_norm = pl.create_tensor([tokens, D], dtype=pl.BF16)
    proj_payload, proj_scales, _ = hc_head_norm_qkv_decode(
        x_hc, incoming_pre_mix, attn_norm_weight, x_norm, wq_a_scale, num_tokens, zero_padding=True,
    )
    qr = pl.create_tensor([tokens, Q_LORA], dtype=pl.BF16)
    q = pl.create_tensor([tokens, LOCAL_H * HEAD_DIM], dtype=pl.BF16)
    kv = pl.create_tensor([tokens, HEAD_DIM], dtype=pl.BF16)
    decode_qkv_proj_rope(
        proj_payload, proj_scales,
        wq_a, wq_a_scale, q_norm_weight, wq_b, wq_b_scale,
        wkv, wkv_scale, kv_norm_weight,
        rope_cos, rope_sin, qr, q, kv, num_tokens,
    )
    attended = pl.create_tensor([tokens, LOCAL_H * HEAD_DIM], dtype=pl.BF16)
    draft_attention_layered(
        q, kv, window_slots, window_indices, attn_sink, draft_cache_flat, attended, layer_offset, num_tokens,
    )
    hc_decode_mixes(
        x_hc, hc_attn_fn, hc_attn_scale, hc_attn_base,
        attention_pre_mix, post_mix, residual_mix,
        num_tokens,
    )
    if num_tokens > 0:
        decode_o_proj_nz(attended, wo_a, wo_b, rope_cos, rope_sin, attention_output, num_tokens)
    if TP_SIZE == 1:
        decode_local_tp_post(
            attention_output, x_hc, post_mix, residual_mix, attention_pre_mix,
            attention_hidden, ffn_input, num_tokens, False,
        )
    else:
        decode_tp_output_post(
            attention_output, output_window, output_arrived, group_base, tp_rank, num_tokens, attention_epoch,
            x_hc, post_mix, residual_mix, attention_pre_mix, attention_hidden, ffn_input, False,
        )
    return attention_hidden, attention_pre_mix


@pl.jit.inline(auto_scope=False)
def _dspark_drafter_stage(
    draft_x_hc: pl.Tensor,
    draft_pre_mix: pl.Tensor,
    draft_rope_cos: pl.Tensor,
    draft_rope_sin: pl.Tensor,
    draft_slots: pl.Tensor,
    draft_indices: pl.Tensor,
    draft_cache_flat: pl.Tensor,
    draft_hc_attn_fn: pl.Tensor,
    draft_hc_attn_scale: pl.Tensor,
    draft_hc_attn_base: pl.Tensor,
    draft_attn_norm_weight: pl.Tensor,
    draft_wq_a: pl.Tensor,
    draft_wq_a_scale: pl.Tensor,
    draft_q_norm_weight: pl.Tensor,
    draft_wq_b: pl.Tensor,
    draft_wq_b_scale: pl.Tensor,
    draft_wkv: pl.Tensor,
    draft_wkv_scale: pl.Tensor,
    draft_kv_norm_weight: pl.Tensor,
    draft_attn_sink: pl.Tensor,
    draft_wo_a: pl.Tensor,
    draft_wo_b: pl.Tensor,
    draft_hc_ffn_fn: pl.Tensor,
    draft_hc_ffn_scale: pl.Tensor,
    draft_hc_ffn_base: pl.Tensor,
    draft_ffn_norm_weight: pl.Tensor,
    draft_gate_weight: pl.Tensor,
    draft_correction_bias: pl.Tensor,
    draft_routed_w1: pl.Tensor,
    draft_routed_w1_scale: pl.Tensor,
    draft_routed_w2: pl.Tensor,
    draft_routed_w2_scale: pl.Tensor,
    draft_routed_w3: pl.Tensor,
    draft_routed_w3_scale: pl.Tensor,
    draft_shared_w13: pl.Tensor,
    draft_shared_w1_scale: pl.Tensor,
    draft_shared_w2: pl.Tensor,
    draft_shared_w2_scale: pl.Tensor,
    draft_shared_w3_scale: pl.Tensor,
    draft_final_norm_weight: pl.Tensor,
    draft_lm_head_weight: pl.Tensor,
    draft_recv_meta: pld.DistributedTensor,
    draft_recv_x: pld.DistributedTensor,
    draft_recv_weights: pld.DistributedTensor,
    draft_arrived: pld.DistributedTensor,
    draft_data_arrived: pld.DistributedTensor,
    draft_routed_output: pld.DistributedTensor,
    draft_combine_arrived: pld.DistributedTensor,
    draft_output_window: pld.DistributedTensor,
    draft_output_arrived: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    draft_ffn_window: pld.DistributedTensor,
    draft_ffn_arrived: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    draft_logits_window: pld.DistributedTensor,
    draft_logits_done: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    propose_num_tokens: pl.Tensor,
    rank: pl.Scalar[pl.INT32],
    draft_hidden_out: pl.Tensor,
    draft_logits_out: pl.Tensor,
):
    """Run the 3-layer Drafter backbone across EP16 and compute full draft base logits."""
    local_tokens = pl.read(propose_num_tokens, [rank])
    group_base = rank // TP_SIZE * TP_SIZE
    tp_rank = rank % TP_SIZE
    source_mask = pl.cast(0, pl.INDEX)
    any_propose = pl.cast(0, pl.INT32)
    for peer in pl.range(EP_SIZE):
        source = EP_SIZE - 1 - peer
        peer_toks = pl.read(propose_num_tokens, [source])
        active_source = pl.cast(peer_toks > source % TP_SIZE, pl.INDEX)
        source_mask = source_mask * 2 + active_source
        if peer_toks > 0:
            any_propose = pl.cast(1, pl.INT32)

    if any_propose > 0:
        tokens = pl.tensor.dim(draft_x_hc, 0)
        local_gate_inputs = pl.create_tensor([DRAFT_MOE_TOKENS, D], dtype=pl.BF16)
        local_gate_indices = pl.create_tensor([DRAFT_MOE_TOKENS, DRAFT_GATE_TOPK], dtype=pl.INT32)
        local_gate_weights = pl.create_tensor([DRAFT_MOE_TOKENS, DRAFT_GATE_TOPK], dtype=pl.FP32)
        attention_hidden = pl.create_tensor([tokens, HC_MULT, D], dtype=pl.FP32)
        attention_pre_mix = pl.create_tensor([tokens, HC_MULT], dtype=pl.FP32)
        attention_output = pl.create_tensor([tokens, ATTN_PARTIAL_WIDTH], dtype=pl.BF16)
        ffn_input = pl.create_tensor([tokens, D], dtype=pl.BF16)
        ffn_owned = pl.create_tensor([tokens, D], dtype=pl.BF16)
        ffn_post = pl.create_tensor([tokens, HC_MULT], dtype=pl.FP32)
        ffn_residual = pl.create_tensor([tokens, HC_MULT, HC_MULT], dtype=pl.FP32)
        x_mixed = pl.create_tensor([tokens, D], dtype=pl.BF16)
        idle = (TP_SIZE == 1 or TP_SIZE == 2) and local_tokens == 0
        use_overlap = TP_SIZE == 1
        idle_reuse = pl.array.create(1, pl.TASK_ID)
        prior_round = pl.array.create(1, pl.TASK_ID)
        if idle:
            idle_reuse[0] = _idle_round_entry(draft_x_hc)
        for layer in pl.range(DRAFT_LAYERS):
            with pl.scope():
                layer_hc_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32] = pl.slice(
                    draft_hc_attn_fn, [MIX_HC, HC_DIM], [layer * MIX_HC, 0]
                )
                layer_hc_scale: pl.Tensor[[3], pl.FP32] = pl.slice(draft_hc_attn_scale, [3], [layer * 3])
                layer_hc_base: pl.Tensor[[MIX_HC], pl.FP32] = pl.slice(draft_hc_attn_base, [MIX_HC], [layer * MIX_HC])
                layer_norm_weight: pl.Tensor[[D], pl.BF16] = pl.slice(draft_attn_norm_weight, [D], [layer * D])
                layer_wq_a: pl.Tensor[[D, Q_LORA], QA_KV_DTYPE, pl.NZ] = draft_wq_a[layer]
                layer_wq_a_scale: pl.Tensor[[1, Q_LORA], pl.FP32, pl.ND] = pl.slice(
                    draft_wq_a_scale, [1, Q_LORA], [layer, 0]
                )
                layer_q_norm: pl.Tensor[[Q_LORA], pl.BF16] = pl.slice(draft_q_norm_weight, [Q_LORA], [layer * Q_LORA])
                layer_wq_b: pl.Tensor[[Q_LORA, LOCAL_H * HEAD_DIM], pl.INT8, pl.NZ] = draft_wq_b[layer]
                layer_wq_b_scale: pl.Tensor[[1, LOCAL_H * HEAD_DIM], pl.FP32, pl.ND] = pl.slice(
                    draft_wq_b_scale, [1, LOCAL_H * HEAD_DIM], [layer, 0]
                )
                layer_wkv: pl.Tensor[[D, HEAD_DIM], QA_KV_DTYPE, pl.NZ] = draft_wkv[layer]
                layer_wkv_scale: pl.Tensor[[1, HEAD_DIM], pl.FP32, pl.ND] = pl.slice(
                    draft_wkv_scale, [1, HEAD_DIM], [layer, 0]
                )
                layer_kv_norm: pl.Tensor[[HEAD_DIM], pl.BF16] = pl.slice(
                    draft_kv_norm_weight, [HEAD_DIM], [layer * HEAD_DIM]
                )
                layer_sink: pl.Tensor[[LOCAL_H], pl.FP32] = pl.slice(draft_attn_sink, [LOCAL_H], [layer * LOCAL_H])
                layer_wo_a: pl.Tensor[[LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], pl.BF16, pl.NZ] = pl.slice(
                    draft_wo_a, [LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], [layer * LOCAL_O_GROUPS, 0, 0]
                )
                layer_wo_b: pl.Tensor[[LOCAL_O_WIDTH, D], pl.BF16, pl.NZ] = draft_wo_b[layer]
                if not idle:
                    _draft_sublayer_layered(
                        draft_x_hc, draft_pre_mix, layer_hc_fn, layer_hc_scale, layer_hc_base, layer_norm_weight,
                        layer_wq_a, layer_wq_a_scale, layer_q_norm, layer_wq_b, layer_wq_b_scale,
                        layer_wkv, layer_wkv_scale, layer_kv_norm, layer_sink, layer_wo_a, layer_wo_b,
                        draft_rope_cos, draft_rope_sin, draft_slots, draft_indices, draft_cache_flat,
                        pl.cast(layer * DRAFT_LAYER_STRIDE, pl.INDEX),
                        attention_output, attention_hidden, attention_pre_mix, ffn_input, local_tokens,
                        draft_output_window, draft_output_arrived, group_base, tp_rank, layer + 1,
                    )
                ffn_routed_base = layer * DRAFT_LOCAL_EXPERTS
                ffn_hc_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32] = pl.slice(
                    draft_hc_ffn_fn, [MIX_HC, HC_DIM], [layer * MIX_HC, 0]
                )
                ffn_hc_scale: pl.Tensor[[3], pl.FP32] = pl.slice(draft_hc_ffn_scale, [3], [layer * 3])
                ffn_hc_base: pl.Tensor[[MIX_HC], pl.FP32] = pl.slice(draft_hc_ffn_base, [MIX_HC], [layer * MIX_HC])
                layer_ffn_norm: pl.Tensor[[D], pl.BF16] = pl.slice(draft_ffn_norm_weight, [D], [layer * D])
                ffn_gate_weight: pl.Tensor[[DRAFT_EXPERTS, D], pl.FP32] = pl.slice(
                    draft_gate_weight, [DRAFT_EXPERTS, D], [layer * DRAFT_EXPERTS, 0]
                )
                ffn_correction_bias: pl.Tensor[[DRAFT_EXPERTS], pl.FP32] = pl.slice(
                    draft_correction_bias, [DRAFT_EXPERTS], [layer * DRAFT_EXPERTS]
                )
                ffn_routed_w1: pl.Tensor[[DRAFT_LOCAL_EXPERTS, MOE_INTER, D], pl.INT8] = pl.slice(
                    draft_routed_w1, [DRAFT_LOCAL_EXPERTS, MOE_INTER, D], [ffn_routed_base, 0, 0]
                )
                ffn_routed_w1_scale: pl.Tensor[[DRAFT_LOCAL_EXPERTS, MOE_INTER], pl.FP32, pl.ND] = pl.slice(
                    draft_routed_w1_scale, [DRAFT_LOCAL_EXPERTS, MOE_INTER], [ffn_routed_base, 0]
                )
                ffn_routed_w2: pl.Tensor[[DRAFT_LOCAL_EXPERTS, D, MOE_INTER], pl.INT8] = pl.slice(
                    draft_routed_w2, [DRAFT_LOCAL_EXPERTS, D, MOE_INTER], [ffn_routed_base, 0, 0]
                )
                ffn_routed_w2_scale: pl.Tensor[[DRAFT_LOCAL_EXPERTS, D], pl.FP32, pl.ND] = pl.slice(
                    draft_routed_w2_scale, [DRAFT_LOCAL_EXPERTS, D], [ffn_routed_base, 0]
                )
                ffn_routed_w3: pl.Tensor[[DRAFT_LOCAL_EXPERTS, MOE_INTER, D], pl.INT8] = pl.slice(
                    draft_routed_w3, [DRAFT_LOCAL_EXPERTS, MOE_INTER, D], [ffn_routed_base, 0, 0]
                )
                ffn_routed_w3_scale: pl.Tensor[[DRAFT_LOCAL_EXPERTS, MOE_INTER], pl.FP32, pl.ND] = pl.slice(
                    draft_routed_w3_scale, [DRAFT_LOCAL_EXPERTS, MOE_INTER], [ffn_routed_base, 0]
                )
                ffn_shared_w13: pl.Tensor[[D, 2 * MOE_INTER], pl.INT8, pl.NZ] = draft_shared_w13[layer]
                ffn_shared_w1_scale: pl.Tensor[[1, MOE_INTER], pl.FP32, pl.ND] = pl.slice(
                    draft_shared_w1_scale, [1, MOE_INTER], [layer, 0]
                )
                ffn_shared_w2: pl.Tensor[[MOE_INTER, D], pl.INT8, pl.NZ] = draft_shared_w2[layer]
                ffn_shared_w2_scale: pl.Tensor[[1, D], pl.FP32, pl.ND] = pl.slice(
                    draft_shared_w2_scale, [1, D], [layer, 0]
                )
                ffn_shared_w3_scale: pl.Tensor[[1, MOE_INTER], pl.FP32, pl.ND] = pl.slice(
                    draft_shared_w3_scale, [1, MOE_INTER], [layer, 0]
                )
                ffn_reuse_deps = pl.array.create(1, pl.TASK_ID)
                if use_overlap or idle:
                    if idle and layer == 0:
                        ffn_reuse_deps[0] = idle_reuse[0]
                    elif layer > 0:
                        ffn_reuse_deps[0] = prior_round[0]
                route_payload = pl.create_tensor([DRAFT_MOE_TOKENS, D], dtype=pl.INT8)
                route_scales = pl.create_tensor([1, DRAFT_MOE_TOKENS], dtype=pl.FP32)
                ffn_owned, _ = moe_sublayer(
                    attention_hidden, attention_pre_mix, ffn_hc_fn, ffn_hc_scale, ffn_hc_base,
                    layer_ffn_norm, ffn_gate_weight, ffn_correction_bias,
                    ffn_routed_w1, ffn_routed_w1_scale, ffn_routed_w2, ffn_routed_w2_scale,
                    ffn_routed_w3, ffn_routed_w3_scale,
                    ffn_shared_w13, ffn_shared_w1_scale, ffn_shared_w2, ffn_shared_w2_scale,
                    ffn_shared_w3_scale,
                    draft_recv_meta, draft_recv_x, draft_recv_weights, draft_arrived, draft_data_arrived,
                    draft_routed_output, draft_combine_arrived, ffn_input, ffn_owned, draft_pre_mix, ffn_post,
                    ffn_residual,
                    local_gate_inputs, local_gate_indices, local_gate_weights,
                    local_tokens, rank, tp_rank, layer + 1, ffn_reuse_deps, prior_round,
                    False, False, DRAFT_MOE_TOKENS, route_payload, route_scales, source_mask,
                    False, use_overlap and not idle and layer + 1 < DRAFT_LAYERS, pl.const(0, pl.INDEX),
                    local_experts=DRAFT_LOCAL_EXPERTS, top_k=DRAFT_TOPK,
                )
                if not idle:
                    if TP_SIZE == 1:
                        decode_local_tp_post(
                            ffn_owned, attention_hidden, ffn_post, ffn_residual, ffn_post,
                            draft_x_hc, x_mixed, local_tokens, True,
                        )
                    else:
                        prefill_ffn_restore(
                            attention_hidden, ffn_owned, ffn_post, ffn_residual,
                            draft_ffn_window, draft_ffn_arrived, x_mixed, draft_x_hc,
                            group_base, tp_rank, local_tokens, layer + 1,
                            prefill=False, local_b4=False,
                        )
        if (use_overlap or TP_SIZE == 2) and idle:
            with pl.at(
                level=pl.Level.CORE_GROUP, name_hint="draft_idle_round_anchor",
                deps=[prior_round[0]], allow_early_resolve=False,
            ):
                _anchor = pl.read(draft_x_hc, [0, 0, 0])
                pl.write(draft_x_hc, [0, 0, 0], _anchor)
        clear_moe_signals(
            draft_x_hc, draft_arrived, draft_data_arrived, draft_combine_arrived, (0, 0, 0), False,
        )
        if TP_SIZE > 1 and not idle:
            retire_prefill_signals(draft_x_hc, draft_output_arrived, group_base, tp_rank)
            retire_prefill_signals(draft_x_hc, draft_ffn_arrived, group_base, tp_rank)
        if local_tokens > 0:
            hc_head(draft_x_hc, draft_pre_mix, draft_hidden_out)
            normalized = pl.create_tensor([DRAFT_CAPACITY, D], dtype=pl.BF16)
            _final_norm(draft_hidden_out, draft_final_norm_weight, normalized)
            if TP_SIZE == 1:
                _project_local_vocab_active(normalized, draft_lm_head_weight, draft_logits_out, local_tokens)
            else:
                _project_tp_vocab_active(
                    normalized, draft_lm_head_weight, draft_logits_out,
                    draft_logits_window, draft_logits_done, local_tokens, group_base, tp_rank,
                )


@pl.jit.inline(auto_scope=False)
def _batched_markov_stage(
    base_logits: pl.Tensor,
    embedding: pl.Tensor,
    head: pl.Tensor,
    anchor_tokens: pl.Tensor,
    proposal_active: pl.Tensor,
    draft_ids: pl.Tensor,
    draft_active_tokens: pl.Scalar[pl.INT32],
):
    """Run five batched greedy Markov steps with fused add + 32-panel parallel argmax."""
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="a3_markov_init_draft_ids"):
        zero = pl.cast(0, pl.INT32)
        for req in pl.range(DSPARK_MAX_REQS):
            for step in pl.range(DRAFT_QUERY_ROWS):
                pl.write(draft_ids, [req, step], zero)
    active_reqs = pl.min(
        pl.cast(DSPARK_MAX_REQS, pl.INT32),
        (draft_active_tokens + DRAFT_QUERY_ROWS - 1) // DRAFT_QUERY_ROWS,
    )
    if active_reqs > 0:
        for step in pl.range(DRAFT_QUERY_ROWS):
            with pl.scope():
                previous_embedding = pl.create_tensor([MARKOV_GEMM_CAPACITY, MARKOV_RANK], dtype=pl.BF16)
                with pl.at(level=pl.Level.CORE_GROUP, name_hint="a3_markov_batched_lookup"):
                    previous_embedding[:, :] = pl.full([MARKOV_GEMM_CAPACITY, MARKOV_RANK], dtype=pl.BF16, value=0.0)
                    for req in pl.range(DSPARK_MAX_REQS):
                        if req < active_reqs and pl.read(proposal_active, [req]) == 1:
                            previous = pl.read(anchor_tokens, [req])
                            if step > 0:
                                previous = pl.read(draft_ids, [req, step - 1])
                            safe_prev = pl.max(0, pl.min(previous, VOCAB - 1))
                            previous_embedding[req : req + 1, :] = embedding[safe_prev : safe_prev + 1, :]
                correction = pl.create_tensor([MARKOV_GEMM_CAPACITY, VOCAB], dtype=pl.FP32)
                markov_projection(
                    previous_embedding, head, correction, active_reqs, MARKOV_RANK, VOCAB,
                    128, 128, 24, "a3_dspark_markov_projection", 0, 0, 16, 1, 0,
                )
                panel_vals = pl.create_tensor([MARKOV_GEMM_CAPACITY, ARGMAX_PANELS, ARGMAX_PANEL_PAD], dtype=pl.FP32)
                panel_cols = pl.create_tensor([MARKOV_GEMM_CAPACITY, ARGMAX_PANELS, ARGMAX_PANEL_PAD], dtype=pl.INT32)
                total_panels = active_reqs * ARGMAX_PANELS
                workers = pl.max(1, pl.min(total_panels, pl.system.available_aiv_count()))
                with pl.spmd(workers, name_hint="a3_markov_fused_add_argmax"):
                    worker = pl.tile.get_block_idx()
                    for work in pl.range(worker, total_panels, workers):
                        req = work // ARGMAX_PANELS
                        panel = work % ARGMAX_PANELS
                        if pl.read(proposal_active, [req]) == 1:
                            base_row = req * DRAFT_QUERY_ROWS + step
                            chunk_base = panel * ARGMAX_PANEL_CHUNKS
                            b0 = pl.tile.load(
                                base_logits, [base_row, chunk_base * GREEDY_VOCAB_CHUNK], [1, 8 * GREEDY_VOCAB_CHUNK]
                            )
                            d0 = pl.tile.load(
                                correction, [req, chunk_base * GREEDY_VOCAB_CHUNK], [1, 8 * GREEDY_VOCAB_CHUNK]
                            )
                            mat0 = pl.reshape(pl.add(b0, d0), [8, GREEDY_VOCAB_CHUNK])
                            tmp0 = pl.create_tile([8, GREEDY_VOCAB_CHUNK], dtype=pl.FP32)
                            max0 = pl.reshape(pl.row_max(mat0, tmp_tile=tmp0), [1, 8])
                            best_val = pl.tile.read(max0, [0, 0])
                            best_chunk = chunk_base
                            for lane in pl.range(1, 8):
                                v = pl.tile.read(max0, [0, lane])
                                if v > best_val:
                                    best_val = v
                                    best_chunk = chunk_base + lane
                            if panel < ARGMAX_PANELS - 1:
                                b1 = pl.tile.load(
                                    base_logits,
                                    [base_row, (chunk_base + 8) * GREEDY_VOCAB_CHUNK],
                                    [1, 8 * GREEDY_VOCAB_CHUNK],
                                )
                                d1 = pl.tile.load(
                                    correction,
                                    [req, (chunk_base + 8) * GREEDY_VOCAB_CHUNK],
                                    [1, 8 * GREEDY_VOCAB_CHUNK],
                                )
                                mat1 = pl.reshape(pl.add(b1, d1), [8, GREEDY_VOCAB_CHUNK])
                                tmp1 = pl.create_tile([8, GREEDY_VOCAB_CHUNK], dtype=pl.FP32)
                                max1 = pl.reshape(pl.row_max(mat1, tmp_tile=tmp1), [1, 8])
                                for lane in pl.range(8):
                                    v = pl.tile.read(max1, [0, lane])
                                    if v > best_val:
                                        best_val = v
                                        best_chunk = chunk_base + 8 + lane
                            else:
                                bl = pl.tile.load(
                                    base_logits,
                                    [base_row, (chunk_base + 8) * GREEDY_VOCAB_CHUNK],
                                    [1, GREEDY_VOCAB_CHUNK],
                                )
                                dl = pl.tile.load(
                                    correction,
                                    [req, (chunk_base + 8) * GREEDY_VOCAB_CHUNK],
                                    [1, GREEDY_VOCAB_CHUNK],
                                )
                                sum_l = pl.add(bl, dl)
                                for off in pl.range(GREEDY_VOCAB_CHUNK):
                                    v_l = pl.tile.read(sum_l, [0, off])
                                    if v_l > best_val:
                                        best_val = v_l
                                        best_chunk = chunk_base + 8
                            wb = pl.tile.load(
                                base_logits, [base_row, best_chunk * GREEDY_VOCAB_CHUNK], [1, GREEDY_VOCAB_CHUNK]
                            )
                            wd = pl.tile.load(
                                correction, [req, best_chunk * GREEDY_VOCAB_CHUNK], [1, GREEDY_VOCAB_CHUNK]
                            )
                            win_tile = pl.add(wb, wd)
                            win_off = pl.cast(0, pl.INT32)
                            for off in pl.range(GREEDY_VOCAB_CHUNK):
                                scan_off = GREEDY_VOCAB_CHUNK - 1 - off
                                if pl.tile.read(win_tile, [0, scan_off]) == best_val:
                                    win_off = pl.cast(scan_off, pl.INT32)
                            val_row = pl.tile.full([1, ARGMAX_PANEL_PAD], dtype=pl.FP32, value=-3.402823e38)
                            col_row = pl.tile.full([1, ARGMAX_PANEL_PAD], dtype=pl.INT32, value=0)
                            pl.tile.write(val_row, [0, 0], best_val)
                            pl.tile.write(col_row, [0, 0], pl.cast(best_chunk * GREEDY_VOCAB_CHUNK, pl.INT32) + win_off)
                            pl.store(val_row, [req, panel, 0], panel_vals)
                            pl.store(col_row, [req, panel, 0], panel_cols)
                with pl.at(level=pl.Level.CORE_GROUP, name_hint="a3_markov_store_drafts"):
                    for req in pl.range(DSPARK_MAX_REQS):
                        if req < active_reqs and pl.read(proposal_active, [req]) == 1:
                            best_val = pl.read(panel_vals, [req, 0, 0])
                            best_col = pl.read(panel_cols, [req, 0, 0])
                            for panel in pl.range(1, ARGMAX_PANELS):
                                v = pl.read(panel_vals, [req, panel, 0])
                                if v > best_val:
                                    best_val = v
                                    best_col = pl.read(panel_cols, [req, panel, 0])
                            pl.write(draft_ids, [req, step], best_col)
    return draft_ids


@pl.jit.inline(auto_scope=False)
def _batched_context_stage(
    taps: pl.Tensor,
    main_proj: pl.Tensor,
    main_norm: pl.Tensor,
    wkv: pl.Tensor,
    kv_norm_weight: pl.Tensor,
    rope_cos: pl.Tensor,
    rope_sin: pl.Tensor,
    slots: pl.Tensor,
    draft_cache_flat: pl.Tensor,
    active_rows: pl.Scalar[pl.INT32],
):
    """Project captured L37-39 target taps and publish accepted rows into flat draft_cache."""
    if active_rows > 0:
        rows = pl.tensor.dim(taps, 0)
        projected = pl.create_tensor([rows, D], dtype=pl.FP32)
        main_projection(
            taps, main_proj, projected, active_rows, TAP_WIDTH, D,
            128, 256, 24, "a3_dspark_ctx_proj", 0, 0, 16, 2, 0,
        )
        rounded = pl.create_tensor([rows, D], dtype=pl.BF16)
        workers = pl.max(1, pl.min((active_rows + 3) // 4, pl.system.available_aiv_count()))
        with pl.spmd(workers, name_hint="a3_dspark_ctx_round"):
            worker = pl.tile.get_block_idx()
            for row in pl.range(worker * 4, active_rows, workers * 4):
                values = pl.slice(projected, [4, D], [row, 0], valid_shape=[pl.min(4, active_rows - row), D])
                rounded[row : row + 4, :] = pl.cast(values, pl.BF16, mode="rint")
        context = pl.create_tensor([rows, D], dtype=pl.BF16)
        norm_workers = pl.max(1, pl.min((active_rows + 7) // 8, pl.system.available_aiv_count()))
        with pl.spmd(norm_workers, name_hint="a3_dspark_ctx_norm"):
            worker = pl.tile.get_block_idx()
            for tile in pl.range(worker, (active_rows + 7) // 8, norm_workers):
                rms_norm_tiled(rounded, main_norm, context, tile, active_rows, False, False)
        for layer in pl.range(DRAFT_LAYERS):
            with pl.scope():
                kv_proj = pl.create_tensor([rows, HEAD_DIM], dtype=pl.BF16)
                kv = pl.create_tensor([rows, HEAD_DIM], dtype=pl.BF16)
                gamma = kv_norm_weight[layer * HEAD_DIM : (layer + 1) * HEAD_DIM]
                kv_projection_gemm(
                    context, wkv[layer], kv_proj, active_rows, D, HEAD_DIM,
                    128, 256, 24, "a3_dspark_ctx_kv", 0, 0, 16, 2, 0,
                )
                kv = normalize_rotate_kv(kv_proj, gamma, rope_cos, rope_sin, kv, active_rows)
                publish_context_layered(
                    kv, slots, draft_cache_flat, pl.cast(layer * DRAFT_LAYER_STRIDE, pl.INDEX), active_rows,
                )


@pl.jit(auto_scope=False)
def l2_decode_fwd_dspark(
    # Per-step host inputs (strictly In first).
    slot_ids: pl.Tensor[[DSPARK_MAX_REQS], pl.INT32],
    generations: pl.Tensor[[DSPARK_MAX_REQS], pl.INT32],
    can_speculate: pl.Tensor[[DSPARK_MAX_REQS], pl.INT32],
    seed_payload: pl.Tensor[[DSPARK_MAX_REQS, SEED_PAYLOAD_WIDTH], pl.INT64],
    window_table: pl.Tensor[[DSPARK_MAX_REQS, WINDOW_TABLE_DYN], pl.INT32],
    window_ring_lens: pl.Tensor[[DSPARK_MAX_REQS], pl.INT32],
    c2a_index_block_table: pl.Tensor[[DSPARK_MAX_REQS, C2A_TABLE_DYN], pl.INT32],
    c1a_index_block_table: pl.Tensor[[DSPARK_MAX_REQS, C1A_TABLE_DYN], pl.INT32],
    propose_num_tokens: pl.Tensor[[EP_SIZE], pl.INT32],
    moe_num_tokens: pl.Tensor[[EP_SIZE], pl.INT32],
    attention_num_tokens: pl.Tensor[[EP_SIZE], pl.INT32],
    sampling_temperatures: pl.Tensor[[DSPARK_MAX_REQS], pl.FP32],
    sampling_top_ks: pl.Tensor[[DSPARK_MAX_REQS], pl.INT32],
    sampling_top_ps: pl.Tensor[[DSPARK_MAX_REQS], pl.FP32],
    sampling_seeds: pl.Tensor[[DSPARK_MAX_REQS], pl.INT64],
    # Resident embeddings and Engram tables.
    target_embedding_weight: pl.Tensor[[VOCAB_DYN, D], pl.BF16],
    draft_embedding_weight: pl.Tensor[[VOCAB_DYN, D], pl.BF16],
    engram_token_map: pl.Tensor[[VOCAB], pl.INT32],
    engram_multipliers: pl.Tensor[[2, ENGRAM_MAX_NGRAM], pl.INT64],
    engram_primes: pl.Tensor[[2, N_HASH_COLS], pl.INT32],
    engram_offsets: pl.Tensor[[2, N_HASH_COLS], pl.INT32],
    engram_payload: pld.DistributedTensor[[2 * ENGRAM_SHARD_ROWS, ENGRAM_HEAD_DIM], pl.UINT8],
    engram_scales: pld.DistributedTensor[[2 * ENGRAM_SHARD_ROWS, ENGRAM_HEAD_DIM // 32], pl.UINT8],
    engram_wkv: pl.Tensor[[2, ENGRAM_K, KV_OUT], pl.BF16, pl.NZ],
    engram_weight: pl.Tensor[[2, HC_MULT, D], pl.FP32],
    engram_rotation: pl.Tensor[[D // 32, 32, 32], pl.FP32],
    # Target model weights.
    hc_attn_fn: pl.Tensor[[N_LAYERS * MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[N_LAYERS * 3], pl.FP32],
    hc_attn_base: pl.Tensor[[N_LAYERS * MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[N_LAYERS * D], pl.BF16],
    wq_a: pl.Tensor[[N_LAYERS, D, Q_LORA], QA_KV_DTYPE, pl.NZ],
    wq_a_scale: pl.Tensor[[N_LAYERS, Q_LORA], pl.FP32],
    q_norm_weight: pl.Tensor[[N_LAYERS * Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[N_LAYERS, Q_LORA, LOCAL_H * HEAD_DIM], pl.INT8, pl.NZ],
    wq_b_scale: pl.Tensor[[N_LAYERS, LOCAL_H * HEAD_DIM], pl.FP32],
    wkv: pl.Tensor[[N_LAYERS, D, HEAD_DIM], QA_KV_DTYPE, pl.NZ],
    wkv_scale: pl.Tensor[[N_LAYERS, HEAD_DIM], pl.FP32],
    kv_norm_weight: pl.Tensor[[N_LAYERS * HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[N_LAYERS * LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[N_LAYERS * LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], pl.BF16, pl.NZ],
    wo_b: pl.Tensor[[N_LAYERS, LOCAL_O_WIDTH, D], pl.BF16, pl.NZ],
    # Keep the ND inputs in the public ABI for existing Serving weight bindings.
    swa_wo_a: pl.Tensor[[SWA_LAYER_COUNT * LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], pl.BF16],
    swa_wo_b: pl.Tensor[[SWA_LAYER_COUNT, LOCAL_O_WIDTH, D], pl.BF16],
    freqs_cos: pl.Tensor[[2, ROPE_ROWS_DYN, ROPE_HALF], pl.FP32],
    freqs_sin: pl.Tensor[[2, ROPE_ROWS_DYN, ROPE_HALF], pl.FP32],
    c2a_compressor_wkv: pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16, pl.ND],
    c2a_compressor_wgate: pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16, pl.ND],
    c1a_compressor_wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.ND],
    compressor_norm_weight: pl.Tensor[[KV_SOURCE_COUNT * HEAD_DIM], pl.BF16],
    index_wk: pl.Tensor[[INDEX_SOURCE_COUNT, HEAD_DIM, INDEX_DIM], pl.BF16, pl.ND],
    index_norm_weight: pl.Tensor[[INDEX_SOURCE_COUNT * INDEX_DIM], pl.BF16],
    index_wq_b: pl.Tensor[[INDEX_SOURCE_COUNT, Q_LORA, INDEX_H * INDEX_DIM], pl.INT8],
    index_wq_b_scale: pl.Tensor[[INDEX_SOURCE_COUNT, INDEX_H * INDEX_DIM], pl.FP32],
    index_weights_proj: pl.Tensor[[INDEX_SOURCE_COUNT, D, INDEX_H], pl.BF16, pl.ND],
    hc_ffn_fn: pl.Tensor[[N_LAYERS * MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[N_LAYERS * 3], pl.FP32],
    hc_ffn_base: pl.Tensor[[N_LAYERS * MIX_HC], pl.FP32],
    ffn_norm_weight: pl.Tensor[[N_LAYERS * D], pl.BF16],
    gate_weight: pl.Tensor[[N_LAYERS * N_EXPERTS, D], pl.FP32],
    correction_bias: pl.Tensor[[N_LAYERS * N_EXPERTS], pl.FP32],
    routed_w1: pl.Tensor[[N_LAYERS * N_LOCAL_EXPERTS, ROUTED_UP_K, ROUTED_UP_N], pl.INT8, ROUTED_LAYOUT],
    routed_w1_scale: pl.Tensor[[N_LAYERS * N_LOCAL_EXPERTS, MOE_INTER], pl.FP32],
    routed_w2: pl.Tensor[[N_LAYERS * N_LOCAL_EXPERTS, ROUTED_DOWN_K, ROUTED_DOWN_N], pl.INT8, ROUTED_LAYOUT],
    routed_w2_scale: pl.Tensor[[N_LAYERS * N_LOCAL_EXPERTS, D], pl.FP32],
    routed_w3: pl.Tensor[[N_LAYERS * N_LOCAL_EXPERTS, ROUTED_UP_K, ROUTED_UP_N], pl.INT8, ROUTED_LAYOUT],
    routed_w3_scale: pl.Tensor[[N_LAYERS * N_LOCAL_EXPERTS, MOE_INTER], pl.FP32],
    shared_w13: pl.Tensor[[N_LAYERS, D, 2 * MOE_INTER], pl.INT8, pl.NZ],
    shared_w1_scale: pl.Tensor[[N_LAYERS, MOE_INTER], pl.FP32],
    shared_w2: pl.Tensor[[N_LAYERS, MOE_INTER, D], pl.INT8, pl.NZ],
    shared_w2_scale: pl.Tensor[[N_LAYERS, D], pl.FP32],
    shared_w3_scale: pl.Tensor[[N_LAYERS, MOE_INTER], pl.FP32],
    final_norm_weight: pl.Tensor[[D], pl.BF16],
    lm_head_weight: pl.Tensor[[VOCAB_PER_TP, D], pl.BF16],
    # Drafter, Markov, and Context weights.
    draft_hc_attn_fn: pl.Tensor[[DRAFT_LAYERS * MIX_HC, HC_DIM], pl.FP32],
    draft_hc_attn_scale: pl.Tensor[[DRAFT_LAYERS * 3], pl.FP32],
    draft_hc_attn_base: pl.Tensor[[DRAFT_LAYERS * MIX_HC], pl.FP32],
    draft_attn_norm_weight: pl.Tensor[[DRAFT_LAYERS * D], pl.BF16],
    draft_wq_a: pl.Tensor[[DRAFT_LAYERS, D, Q_LORA], QA_KV_DTYPE, pl.NZ],
    draft_wq_a_scale: pl.Tensor[[DRAFT_LAYERS, Q_LORA], pl.FP32],
    draft_q_norm_weight: pl.Tensor[[DRAFT_LAYERS * Q_LORA], pl.BF16],
    draft_wq_b: pl.Tensor[[DRAFT_LAYERS, Q_LORA, LOCAL_H * HEAD_DIM], pl.INT8, pl.NZ],
    draft_wq_b_scale: pl.Tensor[[DRAFT_LAYERS, LOCAL_H * HEAD_DIM], pl.FP32],
    draft_wkv: pl.Tensor[[DRAFT_LAYERS, D, HEAD_DIM], QA_KV_DTYPE, pl.NZ],
    draft_wkv_scale: pl.Tensor[[DRAFT_LAYERS, HEAD_DIM], pl.FP32],
    draft_kv_norm_weight: pl.Tensor[[DRAFT_LAYERS * HEAD_DIM], pl.BF16],
    draft_attn_sink: pl.Tensor[[DRAFT_LAYERS * LOCAL_H], pl.FP32],
    draft_wo_a: pl.Tensor[[DRAFT_LAYERS * LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], pl.BF16, pl.NZ],
    draft_wo_b: pl.Tensor[[DRAFT_LAYERS, LOCAL_O_WIDTH, D], pl.BF16, pl.NZ],
    draft_hc_ffn_fn: pl.Tensor[[DRAFT_LAYERS * MIX_HC, HC_DIM], pl.FP32],
    draft_hc_ffn_scale: pl.Tensor[[DRAFT_LAYERS * 3], pl.FP32],
    draft_hc_ffn_base: pl.Tensor[[DRAFT_LAYERS * MIX_HC], pl.FP32],
    draft_ffn_norm_weight: pl.Tensor[[DRAFT_LAYERS * D], pl.BF16],
    draft_gate_weight: pl.Tensor[[DRAFT_LAYERS * DRAFT_EXPERTS, D], pl.FP32],
    draft_correction_bias: pl.Tensor[[DRAFT_LAYERS * DRAFT_EXPERTS], pl.FP32],
    draft_routed_w1: pl.Tensor[[DRAFT_LAYERS * DRAFT_LOCAL_EXPERTS, MOE_INTER, D], pl.INT8],
    draft_routed_w1_scale: pl.Tensor[[DRAFT_LAYERS * DRAFT_LOCAL_EXPERTS, MOE_INTER], pl.FP32],
    draft_routed_w2: pl.Tensor[[DRAFT_LAYERS * DRAFT_LOCAL_EXPERTS, D, MOE_INTER], pl.INT8],
    draft_routed_w2_scale: pl.Tensor[[DRAFT_LAYERS * DRAFT_LOCAL_EXPERTS, D], pl.FP32],
    draft_routed_w3: pl.Tensor[[DRAFT_LAYERS * DRAFT_LOCAL_EXPERTS, MOE_INTER, D], pl.INT8],
    draft_routed_w3_scale: pl.Tensor[[DRAFT_LAYERS * DRAFT_LOCAL_EXPERTS, MOE_INTER], pl.FP32],
    draft_shared_w13: pl.Tensor[[DRAFT_LAYERS, D, 2 * MOE_INTER], pl.INT8, pl.NZ],
    draft_shared_w1_scale: pl.Tensor[[DRAFT_LAYERS, MOE_INTER], pl.FP32],
    draft_shared_w2: pl.Tensor[[DRAFT_LAYERS, MOE_INTER, D], pl.INT8, pl.NZ],
    draft_shared_w2_scale: pl.Tensor[[DRAFT_LAYERS, D], pl.FP32],
    draft_shared_w3_scale: pl.Tensor[[DRAFT_LAYERS, MOE_INTER], pl.FP32],
    draft_final_norm_weight: pl.Tensor[[D], pl.BF16],
    draft_lm_head_weight: pl.Tensor[[VOCAB_PER_TP, D], pl.BF16],
    markov_embedding: pl.Tensor[[VOCAB, MARKOV_RANK], pl.BF16],
    markov_head: pl.Tensor[[MARKOV_RANK, VOCAB], pl.BF16, pl.NZ],
    ctx_main_proj: pl.Tensor[[TAP_WIDTH, D], pl.BF16, pl.NZ],
    ctx_main_norm: pl.Tensor[[D], pl.BF16],
    ctx_wkv: pl.Tensor[[DRAFT_LAYERS, D, HEAD_DIM], pl.BF16, pl.NZ],
    ctx_kv_norm_weight: pl.Tensor[[DRAFT_LAYERS * HEAD_DIM], pl.BF16],
    # Distributed MoE & TP workspaces (In).
    recv_meta: pld.DistributedTensor[[META_ROWS, META_COLS], pl.INT32],
    recv_x: pld.DistributedTensor[[TARGET_ROUTED_RECV_ROWS, D], pl.INT8],
    recv_weights: pld.DistributedTensor[[TARGET_ROUTED_RECV_ROWS, AUX_WIDTH], pl.FP32],
    arrived: pld.DistributedTensor[[EP_SIZE, SIGNAL_PAD], pl.INT32],
    data_arrived: pld.DistributedTensor[[EP_SIZE, N_LOCAL_EXPERTS, SIGNAL_PAD], pl.INT32],
    routed_output: pld.DistributedTensor[[TARGET_MOE_TOKENS * TARGET_TOPK, D], pl.BF16],
    combine_arrived: pld.DistributedTensor[[EP_SIZE, N_LOCAL_EXPERTS, SIGNAL_PAD], pl.INT32],
    output_window: pld.DistributedTensor[[DECODE_CAPACITY, ATTN_PARTIAL_WIDTH], pl.BF16],
    output_arrived: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    ffn_window: pld.DistributedTensor[[DECODE_CAPACITY, D], pl.BF16],
    ffn_arrived: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    index_window: pld.DistributedTensor[[INDEX_WIN_ROWS, INDEX_WIN_COLS], pl.INT32],
    index_ready: pld.DistributedTensor[[1, 1], pl.INT32],
    draft_recv_meta: pld.DistributedTensor[[EP_SIZE, N_LOCAL_EXPERTS], pl.INT32],
    draft_recv_x: pld.DistributedTensor[[TARGET_ROUTED_RECV_ROWS, D], pl.INT8],
    draft_recv_weights: pld.DistributedTensor[[TARGET_ROUTED_RECV_ROWS, AUX_WIDTH], pl.FP32],
    draft_arrived: pld.DistributedTensor[[EP_SIZE, SIGNAL_PAD], pl.INT32],
    draft_data_arrived: pld.DistributedTensor[[EP_SIZE, N_LOCAL_EXPERTS, SIGNAL_PAD], pl.INT32],
    draft_routed_output: pld.DistributedTensor[[TARGET_MOE_TOKENS * TARGET_TOPK, D], pl.BF16],
    draft_combine_arrived: pld.DistributedTensor[[EP_SIZE, N_LOCAL_EXPERTS, SIGNAL_PAD], pl.INT32],
    # Drafter TP reduction & TP2 vocab all-gather windows.
    draft_output_window: pld.DistributedTensor[[DRAFT_CAPACITY, ATTN_PARTIAL_WIDTH], pl.BF16],
    draft_output_arrived: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    draft_ffn_window: pld.DistributedTensor[[DRAFT_CAPACITY, D], pl.BF16],
    draft_ffn_arrived: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    draft_logits_window: pld.DistributedTensor[[TP_LOGITS_WIN_ROWS, TP_LOGITS_WIN_COLS], pl.FP32],
    draft_logits_done: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    target_logits_window: pld.DistributedTensor[[TP_LOGITS_WIN_ROWS, TP_LOGITS_WIN_COLS], pl.FP32],
    target_logits_done: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    target_sampled_window: pld.DistributedTensor[[TP_SAMPLED_WIN_ROWS, SAMPLED_IDS_PAD], pl.INT32],
    target_sampled_done: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    engram_req_ids: pld.DistributedTensor[[EP_SIZE, ENGRAM_CHUNK_IDS], pl.INT32],
    engram_out_win: pld.DistributedTensor[[EP_SIZE * ENGRAM_CHUNK_IDS, ENGRAM_HEAD_DIM], pl.BF16],
    engram_out_slots: pld.DistributedTensor[[EP_SIZE, ENGRAM_CHUNK_IDS], pl.INT32],
    engram_req_arrived: pld.DistributedTensor[[EP_SIZE, ENGRAM_SIGNAL_PAD], pl.INT32],
    engram_resp_arrived: pld.DistributedTensor[[EP_SIZE, ENGRAM_SIGNAL_PAD], pl.INT32],
    engram_done_arrived: pld.DistributedTensor[[EP_SIZE, ENGRAM_SIGNAL_PAD], pl.INT32],
    # Persistent device caches, scratch & slot state (InOut).
    state_tokens: pl.InOut[pl.Tensor[[STATE_BLOCKS_DYN, STATE_TOKEN_STORAGE], pl.INT64]],
    state_meta: pl.InOut[pl.Tensor[[STATE_BLOCKS_DYN, STATE_META_STORAGE], pl.INT32]],
    target_x_hc: pl.InOut[pl.Tensor[[LOCAL_T_DYN, HC_MULT, D], pl.FP32]],
    target_pre_mix: pl.InOut[pl.Tensor[[LOCAL_T_DYN, HC_MULT], pl.FP32]],
    engram_lookup: pl.InOut[pl.Tensor[[2, LOCAL_T_DYN, ENGRAM_K], pl.BF16]],
    target_hidden: pl.InOut[pl.Tensor[[TAP_ROWS_DYN, TAP_WIDTH], pl.BF16]],
    window_cache_pool: pl.InOut[pl.Tensor[[FWD_ORI_BLOCKS_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.UINT8]],
    window_cache_scale_pool: pl.InOut[
        pl.Tensor[[FWD_ORI_BLOCKS_DYN, BLOCK_SIZE, 1, HEAD_DIM // WINDOW_CACHE_GROUP], pl.BF16]
    ],
    compressed_cache_pool: pl.InOut[pl.Tensor[[FWD_CMP_BLOCKS_DYN, BLOCK_SIZE, 1, HEAD_DIM // 2], pl.UINT8]],
    compressed_cache_scale_pool: pl.InOut[
        pl.Tensor[[FWD_CMP_BLOCKS_DYN, BLOCK_SIZE, 1, HEAD_DIM // COMPRESSED_CACHE_GROUP], pl.BF16]
    ],
    index_cache_pool: pl.InOut[pl.Tensor[[FWD_INDEX_BLOCKS_DYN, BLOCK_SIZE, 1, INDEX_DIM // 2], pl.UINT8]],
    index_cache_scale_pool: pl.InOut[
        pl.Tensor[[FWD_INDEX_BLOCKS_DYN, BLOCK_SIZE, 1, INDEX_DIM // INDEX_CACHE_GROUP], pl.UINT8]
    ],
    state_cache_pool: pl.InOut[pl.Tensor[[FWD_STATE_BLOCKS_DYN, STATE_CAPACITY, STATE_WIDTH], pl.FP32]],
    draft_cache_flat: pl.InOut[pl.Tensor[[DRAFT_CACHE_ROWS_DYN, HEAD_DIM], pl.BF16]],
    # Compact host outputs (Out).
    active_widths: pl.Out[pl.Tensor[[DSPARK_MAX_REQS], pl.INT32]],
    draft_ids: pl.Out[pl.Tensor[[DSPARK_MAX_REQS, DRAFT_QUERY_ROWS], pl.INT32]],
    accepted_ids: pl.Out[pl.Tensor[[DSPARK_MAX_REQS, VERIFY_ROWS], pl.INT32]],
    accepted_counts: pl.Out[pl.Tensor[[DSPARK_MAX_REQS], pl.INT32]],
    last_sampled: pl.Out[pl.Tensor[[DSPARK_MAX_REQS], pl.INT64]],
    rank: pl.Scalar[pl.INT32],
):
    """Execute one full proposal-first greedy/stochastic DSpark K=5 decode step on one TP1/TP2 rank."""
    window_table.bind_dynamic(1, WINDOW_TABLE_DYN)
    c2a_index_block_table.bind_dynamic(1, C2A_TABLE_DYN)
    c1a_index_block_table.bind_dynamic(1, C1A_TABLE_DYN)
    target_embedding_weight.bind_dynamic(0, VOCAB_DYN)
    draft_embedding_weight.bind_dynamic(0, VOCAB_DYN)
    freqs_cos.bind_dynamic(1, ROPE_ROWS_DYN)
    freqs_sin.bind_dynamic(1, ROPE_ROWS_DYN)
    state_tokens.bind_dynamic(0, STATE_BLOCKS_DYN)
    state_meta.bind_dynamic(0, STATE_BLOCKS_DYN)
    target_x_hc.bind_dynamic(0, LOCAL_T_DYN)
    target_pre_mix.bind_dynamic(0, LOCAL_T_DYN)
    engram_lookup.bind_dynamic(1, LOCAL_T_DYN)
    target_hidden.bind_dynamic(0, TAP_ROWS_DYN)
    window_cache_pool.bind_dynamic(0, FWD_ORI_BLOCKS_DYN)
    window_cache_scale_pool.bind_dynamic(0, FWD_ORI_BLOCKS_DYN)
    compressed_cache_pool.bind_dynamic(0, FWD_CMP_BLOCKS_DYN)
    compressed_cache_scale_pool.bind_dynamic(0, FWD_CMP_BLOCKS_DYN)
    index_cache_pool.bind_dynamic(0, FWD_INDEX_BLOCKS_DYN)
    index_cache_scale_pool.bind_dynamic(0, FWD_INDEX_BLOCKS_DYN)
    state_cache_pool.bind_dynamic(0, FWD_STATE_BLOCKS_DYN)
    draft_cache_flat.bind_dynamic(0, DRAFT_CACHE_ROWS_DYN)

    draft_active_tokens = pl.read(propose_num_tokens, [rank])
    verify_active_tokens = pl.read(attention_num_tokens, [rank])
    # Slot-end span contract: request req occupies fixed slices
    # [req*5, req*5+5) in propose and [req*6, req*6+6) in verify, so callers must
    # pass (last_active_req + 1) * 5 in propose_num_tokens[rank] and
    # (last_active_req + 1) * 6 in attention_num_tokens[rank] (0 when idle).

    # 0. Apply any in-graph slot seeding and partial-page trailing resets for newly handed-off requests.
    dspark_apply_seeds(
        slot_ids, seed_payload, state_tokens, state_meta,
        window_cache_pool, window_cache_scale_pool,
        compressed_cache_pool, compressed_cache_scale_pool,
        index_cache_pool, index_cache_scale_pool,
    )

    # 1. Propose prepare + Drafter 3 layers + Batched Markov (5 steps).
    local_tokens_dim = pl.tensor.dim(target_x_hc, 0)
    draft_x_hc = pl.create_tensor([local_tokens_dim, HC_MULT, D], dtype=pl.FP32)
    draft_pre_mix = pl.create_tensor([local_tokens_dim, HC_MULT], dtype=pl.FP32)
    draft_rope_cos = pl.create_tensor([DRAFT_CAPACITY, ROPE_HALF], dtype=pl.FP32)
    draft_rope_sin = pl.create_tensor([DRAFT_CAPACITY, ROPE_HALF], dtype=pl.FP32)
    draft_slots = pl.create_tensor([DRAFT_CAPACITY], dtype=pl.INT64)
    draft_indices = pl.create_tensor([DRAFT_CAPACITY, DRAFT_ATTENTION_INDICES], dtype=pl.INT32)
    proposal_active = pl.create_tensor([DSPARK_MAX_REQS], dtype=pl.INT32)
    anchor_tokens = pl.create_tensor([DSPARK_MAX_REQS], dtype=pl.INT32)
    dspark_prepare_propose(
        slot_ids, generations, can_speculate, state_tokens, state_meta,
        freqs_cos, freqs_sin, draft_embedding_weight,
        draft_x_hc, draft_pre_mix, draft_rope_cos, draft_rope_sin,
        draft_slots, draft_indices, proposal_active, anchor_tokens, draft_active_tokens,
        DSPARK_NOISE_TOKEN_ID,
    )

    draft_hidden = pl.create_tensor([DRAFT_CAPACITY, D], dtype=pl.BF16)
    draft_logits = pl.create_tensor([DRAFT_CAPACITY, VOCAB], dtype=pl.FP32)
    _dspark_drafter_stage(
        draft_x_hc, draft_pre_mix, draft_rope_cos, draft_rope_sin, draft_slots, draft_indices, draft_cache_flat,
        draft_hc_attn_fn, draft_hc_attn_scale, draft_hc_attn_base, draft_attn_norm_weight,
        draft_wq_a, draft_wq_a_scale, draft_q_norm_weight, draft_wq_b, draft_wq_b_scale,
        draft_wkv, draft_wkv_scale, draft_kv_norm_weight, draft_attn_sink, draft_wo_a, draft_wo_b,
        draft_hc_ffn_fn, draft_hc_ffn_scale, draft_hc_ffn_base, draft_ffn_norm_weight,
        draft_gate_weight, draft_correction_bias,
        draft_routed_w1, draft_routed_w1_scale, draft_routed_w2, draft_routed_w2_scale,
        draft_routed_w3, draft_routed_w3_scale,
        draft_shared_w13, draft_shared_w1_scale, draft_shared_w2, draft_shared_w2_scale, draft_shared_w3_scale,
        draft_final_norm_weight, draft_lm_head_weight,
        draft_recv_meta, draft_recv_x, draft_recv_weights, draft_arrived, draft_data_arrived,
        draft_routed_output, draft_combine_arrived,
        draft_output_window, draft_output_arrived, draft_ffn_window, draft_ffn_arrived,
        draft_logits_window, draft_logits_done,
        propose_num_tokens, rank, draft_hidden, draft_logits,
    )
    _batched_markov_stage(
        draft_logits, markov_embedding, markov_head, anchor_tokens, proposal_active, draft_ids, draft_active_tokens,
    )

    # 2. Target verify prepare + device embedding + device Engram hash + Host-window lookup.
    position_ids = pl.create_tensor([TARGET_CAPACITY], dtype=pl.INT32)
    token_to_req_indices = pl.create_tensor([TARGET_CAPACITY], dtype=pl.INT32)
    window_slots = pl.create_tensor([TARGET_CAPACITY], dtype=pl.INT64)
    window_indices = pl.create_tensor([TARGET_CAPACITY, WINDOW], dtype=pl.INT32)
    c2a_compressed_slots = pl.create_tensor([TARGET_CAPACITY], dtype=pl.INT64)
    c1a_compressed_slots = pl.create_tensor([TARGET_CAPACITY], dtype=pl.INT64)
    query_start_loc = pl.create_tensor([DSPARK_MAX_REQS + 1], dtype=pl.INT32)
    state_block_table = pl.create_tensor([DSPARK_MAX_REQS, 1], dtype=pl.INT32)
    tap_row_indices = pl.create_tensor([TARGET_CAPACITY], dtype=pl.INT32)
    decode_prepare_verify(
        slot_ids, generations, proposal_active, draft_ids, state_tokens, state_meta,
        target_embedding_weight, window_table, window_ring_lens, c2a_index_block_table, c1a_index_block_table,
        active_widths, state_block_table, target_x_hc, target_pre_mix,
        position_ids, token_to_req_indices, window_slots, window_indices,
        c2a_compressed_slots, c1a_compressed_slots, query_start_loc, tap_row_indices,
        verify_active_tokens,
    )

    engram_ids = dspark_engram_hash(
        state_tokens, state_meta, slot_ids, active_widths,
        engram_token_map, engram_multipliers, engram_primes, engram_offsets,
        VERIFY_ROWS, TARGET_ACTIVE_MAX, TARGET_CAPACITY, STATE_TOKEN_WIDTH, STATE_ENGRAM_HISTORY_START,
    )
    # Clear the full active verify span [0, TARGET_ACTIVE_MAX) on every call so
    # shrinking request spans never leave stale tail rows in persistent engram_lookup.
    engram_clear_counts = pl.create_tensor([EP_SIZE], dtype=pl.INT32)
    engram_clear_counts_2d = pl.reshape(engram_clear_counts, [1, EP_SIZE])
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="a3_engram_clear_counts"):
        if TP_SIZE > 1:
            _draft_fence = pl.read(draft_x_hc, [0, 0, 0])
            pl.write(draft_x_hc, [0, 0, 0], _draft_fence)
        pl.store(
            pl.tile.full([1, EP_SIZE], dtype=pl.INT32, value=TARGET_ACTIVE_MAX),
            [0, 0],
            engram_clear_counts_2d,
        )
    engram_released = pl.array.create(1, pl.TASK_ID)
    _lookup_rows_hccs(
        engram_ids, engram_payload, engram_scales,
        engram_req_ids, engram_out_win, engram_out_slots,
        engram_req_arrived, engram_resp_arrived, engram_done_arrived,
        engram_lookup, attention_num_tokens, engram_clear_counts, rank, engram_released,
    )

    # 3. 40-layer Target verify forward (capturing L37-39 taps into target_hidden).
    compressed_token_rope_cos = pl.create_tensor([DECODE_CAPACITY, ROPE_HALF], dtype=pl.FP32)
    compressed_token_rope_sin = pl.create_tensor([DECODE_CAPACITY, ROPE_HALF], dtype=pl.FP32)
    encoder_hidden, encoder_pre_mix, token_cos, token_sin = decode_encoder(
        engram_released,
        engram_lookup, engram_wkv, engram_weight, engram_rotation,
        target_x_hc, target_pre_mix,
        hc_attn_fn, hc_attn_scale, hc_attn_base, attn_norm_weight,
        wq_a, q_norm_weight, wq_b, wkv, kv_norm_weight, attn_sink, wo_a, wo_b,
        freqs_cos, freqs_sin, compressed_token_rope_cos, compressed_token_rope_sin,
        window_slots, window_indices, window_cache_pool, window_cache_scale_pool,
        compressed_cache_pool, compressed_cache_scale_pool,
        token_to_req_indices, position_ids, index_cache_pool, index_cache_scale_pool,
        c2a_index_block_table, c2a_compressor_wkv, c2a_compressor_wgate, c1a_compressor_wkv,
        query_start_loc, state_block_table, state_cache_pool, compressor_norm_weight,
        c2a_compressed_slots, index_wk, index_norm_weight, index_wq_b, index_weights_proj,
        hc_ffn_fn, hc_ffn_scale, hc_ffn_base, ffn_norm_weight, gate_weight, correction_bias,
        routed_w1, routed_w2, routed_w3, shared_w13, shared_w2,
        recv_meta, recv_x, recv_weights, arrived, data_arrived, routed_output, combine_arrived,
        moe_num_tokens, attention_num_tokens, rank,
        wq_a_scale, wq_b_scale, wkv_scale, index_wq_b_scale,
        routed_w1_scale, routed_w2_scale, routed_w3_scale,
        shared_w1_scale, shared_w2_scale, shared_w3_scale,
        output_window, output_arrived, ffn_window, ffn_arrived, index_window, index_ready, SPLIT_INDEX,
    )
    target_result = decode_decoder(
        encoder_hidden, encoder_pre_mix,
        hc_attn_fn, hc_attn_scale, hc_attn_base, attn_norm_weight,
        wq_a, q_norm_weight, wq_b, wkv, kv_norm_weight, attn_sink, wo_a, wo_b,
        token_cos, token_sin, window_slots, window_indices,
        window_cache_pool, window_cache_scale_pool, compressed_cache_pool, compressed_cache_scale_pool,
        token_to_req_indices, position_ids, index_cache_pool, index_cache_scale_pool,
        c1a_index_block_table, c2a_compressor_wkv, c2a_compressor_wgate, c1a_compressor_wkv,
        query_start_loc, state_block_table, state_cache_pool, compressor_norm_weight,
        c1a_compressed_slots, index_wk, index_norm_weight, index_wq_b, index_weights_proj,
        hc_ffn_fn, hc_ffn_scale, hc_ffn_base, ffn_norm_weight, gate_weight, correction_bias,
        routed_w1, routed_w2, routed_w3, shared_w13, shared_w2,
        recv_meta, recv_x, recv_weights, arrived, data_arrived, routed_output, combine_arrived,
        moe_num_tokens, attention_num_tokens, rank,
        wq_a_scale, wq_b_scale, wkv_scale, index_wq_b_scale,
        routed_w1_scale, routed_w2_scale, routed_w3_scale,
        shared_w1_scale, shared_w2_scale, shared_w3_scale,
        output_window, output_arrived, ffn_window, ffn_arrived,
        tap_row_indices, target_hidden, index_window, index_ready, SPLIT_INDEX,
    )
    group_base = rank // TP_SIZE * TP_SIZE
    tp_rank = rank % TP_SIZE
    if TP_SIZE > 1 and verify_active_tokens > 0:
        retire_prefill_signals(target_result, output_arrived, group_base, tp_rank)
        retire_prefill_signals(target_result, ffn_arrived, group_base, tp_rank)

    # 4. Target TP1/TP2 LM head + active-row greedy/stochastic rejection sampling.
    target_sampled_ids = pl.create_tensor([TARGET_CAPACITY, SAMPLED_IDS_PAD], dtype=pl.INT32)
    if verify_active_tokens > 0:
        target_collapsed = pl.create_tensor([TARGET_CAPACITY, D], dtype=pl.BF16)
        target_normalized = pl.create_tensor([TARGET_CAPACITY, D], dtype=pl.BF16)
        target_logits = pl.create_tensor([TARGET_CAPACITY, VOCAB], dtype=pl.FP32)
        hc_head(target_result, encoder_pre_mix, target_collapsed)
        _final_norm(target_collapsed, final_norm_weight, target_normalized)
        if TP_SIZE == 1:
            _project_local_vocab_active(
                target_normalized, lm_head_weight, target_logits, verify_active_tokens
            )
            dspark_rejection_sample(
                target_logits, draft_ids, active_widths,
                sampling_temperatures, sampling_top_ks, sampling_top_ps, sampling_seeds,
                position_ids, target_sampled_ids, verify_active_tokens,
            )
        else:
            _project_tp_vocab_active(
                target_normalized, lm_head_weight, target_logits,
                target_logits_window, target_logits_done, verify_active_tokens, group_base, tp_rank,
            )
            if tp_rank == 0:
                dspark_rejection_sample(
                    target_logits, draft_ids, active_widths,
                    sampling_temperatures, sampling_top_ks, sampling_top_ps, sampling_seeds,
                    position_ids, target_sampled_ids, verify_active_tokens,
                )
            _broadcast_tp_sampled_ids(
                target_sampled_ids, target_sampled_window, target_sampled_done,
                verify_active_tokens, group_base, tp_rank,
            )

    # 5. On-device greedy accept + state/Engram-history advance + batched draft KV context publish.
    ctx_slots = pl.create_tensor([TARGET_CAPACITY], dtype=pl.INT64)
    ctx_rope_cos = pl.create_tensor([TARGET_CAPACITY, ROPE_HALF], dtype=pl.FP32)
    ctx_rope_sin = pl.create_tensor([TARGET_CAPACITY, ROPE_HALF], dtype=pl.FP32)
    decode_accept_greedy(
        slot_ids, generations, active_widths, target_sampled_ids,
        state_tokens, state_meta, freqs_cos, freqs_sin,
        accepted_ids, accepted_counts, last_sampled,
        ctx_slots, ctx_rope_cos, ctx_rope_sin,
    )
    _batched_context_stage(
        target_hidden, ctx_main_proj, ctx_main_norm, ctx_wkv, ctx_kv_norm_weight,
        ctx_rope_cos, ctx_rope_sin, ctx_slots, draft_cache_flat, verify_active_tokens,
    )
    return None


@pl.jit.host
def l3_decode_fwd_dspark(
    # Per-step host inputs (In).
    slot_ids: pl.Tensor[[EP_SIZE, DSPARK_MAX_REQS], pl.INT32],
    generations: pl.Tensor[[EP_SIZE, DSPARK_MAX_REQS], pl.INT32],
    can_speculate: pl.Tensor[[EP_SIZE, DSPARK_MAX_REQS], pl.INT32],
    seed_payload: pl.Tensor[[EP_SIZE, DSPARK_MAX_REQS, SEED_PAYLOAD_WIDTH], pl.INT64],
    window_table: pl.Tensor[[EP_SIZE, DSPARK_MAX_REQS, WINDOW_TABLE_DYN], pl.INT32],
    window_ring_lens: pl.Tensor[[EP_SIZE, DSPARK_MAX_REQS], pl.INT32],
    c2a_index_block_table: pl.Tensor[[EP_SIZE, DSPARK_MAX_REQS, C2A_TABLE_DYN], pl.INT32],
    c1a_index_block_table: pl.Tensor[[EP_SIZE, DSPARK_MAX_REQS, C1A_TABLE_DYN], pl.INT32],
    propose_num_tokens: pl.Tensor[[EP_SIZE], pl.INT32],
    moe_num_tokens: pl.Tensor[[EP_SIZE], pl.INT32],
    attention_num_tokens: pl.Tensor[[EP_SIZE], pl.INT32],
    sampling_temperatures: pl.Tensor[[EP_SIZE, DSPARK_MAX_REQS], pl.FP32],
    sampling_top_ks: pl.Tensor[[EP_SIZE, DSPARK_MAX_REQS], pl.INT32],
    sampling_top_ps: pl.Tensor[[EP_SIZE, DSPARK_MAX_REQS], pl.FP32],
    sampling_seeds: pl.Tensor[[EP_SIZE, DSPARK_MAX_REQS], pl.INT64],
    # Resident embeddings and Engram tables (In).
    target_embedding_weight: pl.Array[EP_SIZE, pl.Tensor[[VOCAB_DYN, D], pl.BF16]],
    draft_embedding_weight: pl.Array[EP_SIZE, pl.Tensor[[VOCAB_DYN, D], pl.BF16]],
    engram_token_map: pl.Array[EP_SIZE, pl.Tensor[[VOCAB], pl.INT32]],
    engram_multipliers: pl.Array[EP_SIZE, pl.Tensor[[2, ENGRAM_MAX_NGRAM], pl.INT64]],
    engram_primes: pl.Array[EP_SIZE, pl.Tensor[[2, N_HASH_COLS], pl.INT32]],
    engram_offsets: pl.Array[EP_SIZE, pl.Tensor[[2, N_HASH_COLS], pl.INT32]],
    engram_payload: pld.DistributedTensor[[2 * ENGRAM_SHARD_ROWS, ENGRAM_HEAD_DIM], pl.UINT8],
    engram_scales: pld.DistributedTensor[[2 * ENGRAM_SHARD_ROWS, ENGRAM_HEAD_DIM // 32], pl.UINT8],
    engram_wkv: pl.Array[EP_SIZE, pl.Tensor[[2, ENGRAM_K, KV_OUT], pl.BF16, pl.NZ]],
    engram_weight: pl.Array[EP_SIZE, pl.Tensor[[2, HC_MULT, D], pl.FP32]],
    engram_rotation: pl.Array[EP_SIZE, pl.Tensor[[D // 32, 32, 32], pl.FP32]],
    # Target model weights (In).
    hc_attn_fn: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS * MIX_HC, HC_DIM], pl.FP32]],
    hc_attn_scale: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS * 3], pl.FP32]],
    hc_attn_base: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS * MIX_HC], pl.FP32]],
    attn_norm_weight: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS * D], pl.BF16]],
    wq_a: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS, D, Q_LORA], QA_KV_DTYPE, pl.NZ]],
    wq_a_scale: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS, Q_LORA], pl.FP32]],
    q_norm_weight: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS * Q_LORA], pl.BF16]],
    wq_b: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS, Q_LORA, LOCAL_H * HEAD_DIM], pl.INT8, pl.NZ]],
    wq_b_scale: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS, LOCAL_H * HEAD_DIM], pl.FP32]],
    wkv: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS, D, HEAD_DIM], QA_KV_DTYPE, pl.NZ]],
    wkv_scale: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS, HEAD_DIM], pl.FP32]],
    kv_norm_weight: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS * HEAD_DIM], pl.BF16]],
    attn_sink: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS * LOCAL_H], pl.FP32]],
    wo_a: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS * LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], pl.BF16, pl.NZ]],
    wo_b: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS, LOCAL_O_WIDTH, D], pl.BF16, pl.NZ]],
    swa_wo_a: pl.Array[EP_SIZE, pl.Tensor[[SWA_LAYER_COUNT * LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], pl.BF16]],
    swa_wo_b: pl.Array[EP_SIZE, pl.Tensor[[SWA_LAYER_COUNT, LOCAL_O_WIDTH, D], pl.BF16]],
    freqs_cos: pl.Array[EP_SIZE, pl.Tensor[[2, ROPE_ROWS_DYN, ROPE_HALF], pl.FP32]],
    freqs_sin: pl.Array[EP_SIZE, pl.Tensor[[2, ROPE_ROWS_DYN, ROPE_HALF], pl.FP32]],
    c2a_compressor_wkv: pl.Array[EP_SIZE, pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16]],
    c2a_compressor_wgate: pl.Array[EP_SIZE, pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16]],
    c1a_compressor_wkv: pl.Array[EP_SIZE, pl.Tensor[[D, HEAD_DIM], pl.BF16]],
    compressor_norm_weight: pl.Array[EP_SIZE, pl.Tensor[[KV_SOURCE_COUNT * HEAD_DIM], pl.BF16]],
    index_wk: pl.Array[EP_SIZE, pl.Tensor[[INDEX_SOURCE_COUNT, HEAD_DIM, INDEX_DIM], pl.BF16]],
    index_norm_weight: pl.Array[EP_SIZE, pl.Tensor[[INDEX_SOURCE_COUNT * INDEX_DIM], pl.BF16]],
    index_wq_b: pl.Array[EP_SIZE, pl.Tensor[[INDEX_SOURCE_COUNT, Q_LORA, INDEX_H * INDEX_DIM], pl.INT8]],
    index_wq_b_scale: pl.Array[EP_SIZE, pl.Tensor[[INDEX_SOURCE_COUNT, INDEX_H * INDEX_DIM], pl.FP32]],
    index_weights_proj: pl.Array[EP_SIZE, pl.Tensor[[INDEX_SOURCE_COUNT, D, INDEX_H], pl.BF16]],
    hc_ffn_fn: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS * MIX_HC, HC_DIM], pl.FP32]],
    hc_ffn_scale: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS * 3], pl.FP32]],
    hc_ffn_base: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS * MIX_HC], pl.FP32]],
    ffn_norm_weight: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS * D], pl.BF16]],
    gate_weight: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS * N_EXPERTS, D], pl.FP32]],
    correction_bias: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS * N_EXPERTS], pl.FP32]],
    routed_w1: pl.Array[EP_SIZE,
        pl.Tensor[[N_LAYERS * N_LOCAL_EXPERTS, ROUTED_UP_K, ROUTED_UP_N], pl.INT8, ROUTED_LAYOUT]],
    routed_w1_scale: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS * N_LOCAL_EXPERTS, MOE_INTER], pl.FP32]],
    routed_w2: pl.Array[EP_SIZE,
        pl.Tensor[[N_LAYERS * N_LOCAL_EXPERTS, ROUTED_DOWN_K, ROUTED_DOWN_N], pl.INT8, ROUTED_LAYOUT]],
    routed_w2_scale: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS * N_LOCAL_EXPERTS, D], pl.FP32]],
    routed_w3: pl.Array[EP_SIZE,
        pl.Tensor[[N_LAYERS * N_LOCAL_EXPERTS, ROUTED_UP_K, ROUTED_UP_N], pl.INT8, ROUTED_LAYOUT]],
    routed_w3_scale: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS * N_LOCAL_EXPERTS, MOE_INTER], pl.FP32]],
    shared_w13: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS, D, 2 * MOE_INTER], pl.INT8, pl.NZ]],
    shared_w1_scale: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS, MOE_INTER], pl.FP32]],
    shared_w2: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS, MOE_INTER, D], pl.INT8, pl.NZ]],
    shared_w2_scale: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS, D], pl.FP32]],
    shared_w3_scale: pl.Array[EP_SIZE, pl.Tensor[[N_LAYERS, MOE_INTER], pl.FP32]],
    final_norm_weight: pl.Array[EP_SIZE, pl.Tensor[[D], pl.BF16]],
    lm_head_weight: pl.Array[EP_SIZE, pl.Tensor[[VOCAB_PER_TP, D], pl.BF16]],
    # Drafter, Markov, and Context weights (In).
    draft_hc_attn_fn: pl.Array[EP_SIZE, pl.Tensor[[DRAFT_LAYERS * MIX_HC, HC_DIM], pl.FP32]],
    draft_hc_attn_scale: pl.Array[EP_SIZE, pl.Tensor[[DRAFT_LAYERS * 3], pl.FP32]],
    draft_hc_attn_base: pl.Array[EP_SIZE, pl.Tensor[[DRAFT_LAYERS * MIX_HC], pl.FP32]],
    draft_attn_norm_weight: pl.Array[EP_SIZE, pl.Tensor[[DRAFT_LAYERS * D], pl.BF16]],
    draft_wq_a: pl.Array[EP_SIZE, pl.Tensor[[DRAFT_LAYERS, D, Q_LORA], QA_KV_DTYPE, pl.NZ]],
    draft_wq_a_scale: pl.Array[EP_SIZE, pl.Tensor[[DRAFT_LAYERS, Q_LORA], pl.FP32]],
    draft_q_norm_weight: pl.Array[EP_SIZE, pl.Tensor[[DRAFT_LAYERS * Q_LORA], pl.BF16]],
    draft_wq_b: pl.Array[EP_SIZE, pl.Tensor[[DRAFT_LAYERS, Q_LORA, LOCAL_H * HEAD_DIM], pl.INT8, pl.NZ]],
    draft_wq_b_scale: pl.Array[EP_SIZE, pl.Tensor[[DRAFT_LAYERS, LOCAL_H * HEAD_DIM], pl.FP32]],
    draft_wkv: pl.Array[EP_SIZE, pl.Tensor[[DRAFT_LAYERS, D, HEAD_DIM], QA_KV_DTYPE, pl.NZ]],
    draft_wkv_scale: pl.Array[EP_SIZE, pl.Tensor[[DRAFT_LAYERS, HEAD_DIM], pl.FP32]],
    draft_kv_norm_weight: pl.Array[EP_SIZE, pl.Tensor[[DRAFT_LAYERS * HEAD_DIM], pl.BF16]],
    draft_attn_sink: pl.Array[EP_SIZE, pl.Tensor[[DRAFT_LAYERS * LOCAL_H], pl.FP32]],
    draft_wo_a: pl.Array[EP_SIZE, pl.Tensor[[DRAFT_LAYERS * LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], pl.BF16, pl.NZ]],
    draft_wo_b: pl.Array[EP_SIZE, pl.Tensor[[DRAFT_LAYERS, LOCAL_O_WIDTH, D], pl.BF16, pl.NZ]],
    draft_hc_ffn_fn: pl.Array[EP_SIZE, pl.Tensor[[DRAFT_LAYERS * MIX_HC, HC_DIM], pl.FP32]],
    draft_hc_ffn_scale: pl.Array[EP_SIZE, pl.Tensor[[DRAFT_LAYERS * 3], pl.FP32]],
    draft_hc_ffn_base: pl.Array[EP_SIZE, pl.Tensor[[DRAFT_LAYERS * MIX_HC], pl.FP32]],
    draft_ffn_norm_weight: pl.Array[EP_SIZE, pl.Tensor[[DRAFT_LAYERS * D], pl.BF16]],
    draft_gate_weight: pl.Array[EP_SIZE, pl.Tensor[[DRAFT_LAYERS * DRAFT_EXPERTS, D], pl.FP32]],
    draft_correction_bias: pl.Array[EP_SIZE, pl.Tensor[[DRAFT_LAYERS * DRAFT_EXPERTS], pl.FP32]],
    draft_routed_w1: pl.Array[EP_SIZE, pl.Tensor[[DRAFT_LAYERS * DRAFT_LOCAL_EXPERTS, MOE_INTER, D], pl.INT8]],
    draft_routed_w1_scale: pl.Array[EP_SIZE, pl.Tensor[[DRAFT_LAYERS * DRAFT_LOCAL_EXPERTS, MOE_INTER], pl.FP32]],
    draft_routed_w2: pl.Array[EP_SIZE, pl.Tensor[[DRAFT_LAYERS * DRAFT_LOCAL_EXPERTS, D, MOE_INTER], pl.INT8]],
    draft_routed_w2_scale: pl.Array[EP_SIZE, pl.Tensor[[DRAFT_LAYERS * DRAFT_LOCAL_EXPERTS, D], pl.FP32]],
    draft_routed_w3: pl.Array[EP_SIZE, pl.Tensor[[DRAFT_LAYERS * DRAFT_LOCAL_EXPERTS, MOE_INTER, D], pl.INT8]],
    draft_routed_w3_scale: pl.Array[EP_SIZE, pl.Tensor[[DRAFT_LAYERS * DRAFT_LOCAL_EXPERTS, MOE_INTER], pl.FP32]],
    draft_shared_w13: pl.Array[EP_SIZE, pl.Tensor[[DRAFT_LAYERS, D, 2 * MOE_INTER], pl.INT8, pl.NZ]],
    draft_shared_w1_scale: pl.Array[EP_SIZE, pl.Tensor[[DRAFT_LAYERS, MOE_INTER], pl.FP32]],
    draft_shared_w2: pl.Array[EP_SIZE, pl.Tensor[[DRAFT_LAYERS, MOE_INTER, D], pl.INT8, pl.NZ]],
    draft_shared_w2_scale: pl.Array[EP_SIZE, pl.Tensor[[DRAFT_LAYERS, D], pl.FP32]],
    draft_shared_w3_scale: pl.Array[EP_SIZE, pl.Tensor[[DRAFT_LAYERS, MOE_INTER], pl.FP32]],
    draft_final_norm_weight: pl.Array[EP_SIZE, pl.Tensor[[D], pl.BF16]],
    draft_lm_head_weight: pl.Array[EP_SIZE, pl.Tensor[[VOCAB_PER_TP, D], pl.BF16]],
    markov_embedding: pl.Array[EP_SIZE, pl.Tensor[[VOCAB, MARKOV_RANK], pl.BF16]],
    markov_head: pl.Array[EP_SIZE, pl.Tensor[[MARKOV_RANK, VOCAB], pl.BF16, pl.NZ]],
    ctx_main_proj: pl.Array[EP_SIZE, pl.Tensor[[TAP_WIDTH, D], pl.BF16, pl.NZ]],
    ctx_main_norm: pl.Array[EP_SIZE, pl.Tensor[[D], pl.BF16]],
    ctx_wkv: pl.Array[EP_SIZE, pl.Tensor[[DRAFT_LAYERS, D, HEAD_DIM], pl.BF16, pl.NZ]],
    ctx_kv_norm_weight: pl.Array[EP_SIZE, pl.Tensor[[DRAFT_LAYERS * HEAD_DIM], pl.BF16]],
    # Persistent device caches, scratch & slot state (InOut).
    state_tokens: pl.InOut[pl.Array[EP_SIZE, pl.Tensor[[STATE_BLOCKS_DYN, STATE_TOKEN_STORAGE], pl.INT64]]],
    state_meta: pl.InOut[pl.Array[EP_SIZE, pl.Tensor[[STATE_BLOCKS_DYN, STATE_META_STORAGE], pl.INT32]]],
    target_x_hc: pl.InOut[pl.Array[EP_SIZE, pl.Tensor[[LOCAL_T_DYN, HC_MULT, D], pl.FP32]]],
    target_pre_mix: pl.InOut[pl.Array[EP_SIZE, pl.Tensor[[LOCAL_T_DYN, HC_MULT], pl.FP32]]],
    engram_lookup: pl.InOut[pl.Array[EP_SIZE, pl.Tensor[[2, LOCAL_T_DYN, ENGRAM_K], pl.BF16]]],
    target_hidden: pl.InOut[pl.Array[EP_SIZE, pl.Tensor[[TAP_ROWS_DYN, TAP_WIDTH], pl.BF16]]],
    window_cache_pool: pl.InOut[pl.Array[EP_SIZE, pl.Tensor[[FWD_ORI_BLOCKS_DYN, BLOCK_SIZE, 1, HEAD_DIM], pl.UINT8]]],
    window_cache_scale_pool: pl.InOut[pl.Array[EP_SIZE,
        pl.Tensor[[FWD_ORI_BLOCKS_DYN, BLOCK_SIZE, 1, HEAD_DIM // WINDOW_CACHE_GROUP], pl.BF16]]],
    compressed_cache_pool: pl.InOut[pl.Array[EP_SIZE,
        pl.Tensor[[FWD_CMP_BLOCKS_DYN, BLOCK_SIZE, 1, HEAD_DIM // 2], pl.UINT8]]],
    compressed_cache_scale_pool: pl.InOut[pl.Array[EP_SIZE,
        pl.Tensor[[FWD_CMP_BLOCKS_DYN, BLOCK_SIZE, 1, HEAD_DIM // COMPRESSED_CACHE_GROUP], pl.BF16]]],
    index_cache_pool: pl.InOut[pl.Array[EP_SIZE,
        pl.Tensor[[FWD_INDEX_BLOCKS_DYN, BLOCK_SIZE, 1, INDEX_DIM // 2], pl.UINT8]]],
    index_cache_scale_pool: pl.InOut[pl.Array[EP_SIZE,
        pl.Tensor[[FWD_INDEX_BLOCKS_DYN, BLOCK_SIZE, 1, INDEX_DIM // INDEX_CACHE_GROUP], pl.UINT8]]],
    state_cache_pool: pl.InOut[pl.Array[EP_SIZE,
        pl.Tensor[[FWD_STATE_BLOCKS_DYN, STATE_CAPACITY, STATE_WIDTH], pl.FP32]]],
    draft_cache_flat: pl.InOut[pl.Array[EP_SIZE, pl.Tensor[[DRAFT_CACHE_ROWS_DYN, HEAD_DIM], pl.BF16]]],
    # Compact host outputs (Out).
    active_widths: pl.Out[pl.Tensor[[EP_SIZE, DSPARK_MAX_REQS], pl.INT32]],
    draft_ids: pl.Out[pl.Tensor[[EP_SIZE, DSPARK_MAX_REQS, DRAFT_QUERY_ROWS], pl.INT32]],
    accepted_ids: pl.Out[pl.Tensor[[EP_SIZE, DSPARK_MAX_REQS, VERIFY_ROWS], pl.INT32]],
    accepted_counts: pl.Out[pl.Tensor[[EP_SIZE, DSPARK_MAX_REQS], pl.INT32]],
    last_sampled: pl.Out[pl.Tensor[[EP_SIZE, DSPARK_MAX_REQS], pl.INT64]],
):
    """Dispatch fused DSpark K=5 decode across all 16 TP1/DP16 or TP2/DP8 (EP16) ranks in one L3 launch.

    Supports ``TP_SIZE == 1`` with ``DECODE_CAPACITY in (16, 32)`` (2 or 5 requests per DP step) and
    ``TP_SIZE == 2`` with ``DECODE_CAPACITY in (16, 32, 80)`` (2, 4, or 12 requests per DP step).
    For ``TP_SIZE == 2``, both peers in a TP2 group must receive identical request slot mappings,
    ``propose_num_tokens``, ``moe_num_tokens``, and ``attention_num_tokens`` so every TP collective
    is entered or skipped symmetrically; ``tp_rank == 0`` executes target rejection sampling and
    broadcasts ``target_sampled_ids`` to ``tp_rank == 1`` before ``decode_accept_greedy``.
    """
    window_table.bind_dynamic(2, WINDOW_TABLE_DYN)
    c2a_index_block_table.bind_dynamic(2, C2A_TABLE_DYN)
    c1a_index_block_table.bind_dynamic(2, C1A_TABLE_DYN)

    # Target MoE + TP1/TP2 comm buffers.
    recv_meta_buf = pld.alloc_window_buffer([META_ROWS, META_COLS], dtype=pl.INT32)
    recv_x_buf = pld.alloc_window_buffer([TARGET_ROUTED_RECV_ROWS, D], dtype=pl.INT8)
    recv_weights_buf = pld.alloc_window_buffer([TARGET_ROUTED_RECV_ROWS, AUX_WIDTH], dtype=pl.FP32)
    arrived_buf = pld.alloc_window_buffer([EP_SIZE, SIGNAL_PAD], dtype=pl.INT32)
    data_arrived_buf = pld.alloc_window_buffer([EP_SIZE, N_LOCAL_EXPERTS, SIGNAL_PAD], dtype=pl.INT32)
    routed_output_buf = pld.alloc_window_buffer([TARGET_MOE_TOKENS * TARGET_TOPK, D], dtype=pl.BF16)
    combine_arrived_buf = pld.alloc_window_buffer([EP_SIZE, N_LOCAL_EXPERTS, SIGNAL_PAD], dtype=pl.INT32)
    output_window_buf = pld.alloc_window_buffer([DECODE_CAPACITY, ATTN_PARTIAL_WIDTH], dtype=pl.BF16)
    output_arrived_buf = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    ffn_window_buf = pld.alloc_window_buffer([DECODE_CAPACITY, D], dtype=pl.BF16)
    ffn_arrived_buf = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)

    index_window_buf = pld.alloc_window_buffer([INDEX_WIN_ROWS, INDEX_WIN_COLS], dtype=pl.INT32)
    index_ready_buf = pld.alloc_window_buffer([1, 1], dtype=pl.INT32)

    # Drafter MoE + TP1/TP2 comm buffers (match target DistributedTensor shapes so moe.py shares one specialization).
    draft_recv_meta_buf = pld.alloc_window_buffer([EP_SIZE, N_LOCAL_EXPERTS], dtype=pl.INT32)
    draft_recv_x_buf = pld.alloc_window_buffer([TARGET_ROUTED_RECV_ROWS, D], dtype=pl.INT8)
    draft_recv_weights_buf = pld.alloc_window_buffer([TARGET_ROUTED_RECV_ROWS, AUX_WIDTH], dtype=pl.FP32)
    draft_arrived_buf = pld.alloc_window_buffer([EP_SIZE, SIGNAL_PAD], dtype=pl.INT32)
    draft_data_arrived_buf = pld.alloc_window_buffer([EP_SIZE, N_LOCAL_EXPERTS, SIGNAL_PAD], dtype=pl.INT32)
    draft_routed_output_buf = pld.alloc_window_buffer([TARGET_MOE_TOKENS * TARGET_TOPK, D], dtype=pl.BF16)
    draft_combine_arrived_buf = pld.alloc_window_buffer([EP_SIZE, N_LOCAL_EXPERTS, SIGNAL_PAD], dtype=pl.INT32)
    draft_output_window_buf = pld.alloc_window_buffer([DRAFT_CAPACITY, ATTN_PARTIAL_WIDTH], dtype=pl.BF16)
    draft_output_arrived_buf = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    draft_ffn_window_buf = pld.alloc_window_buffer([DRAFT_CAPACITY, D], dtype=pl.BF16)
    draft_ffn_arrived_buf = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    draft_logits_window_buf = pld.alloc_window_buffer([TP_LOGITS_WIN_ROWS, TP_LOGITS_WIN_COLS], dtype=pl.FP32)
    draft_logits_done_buf = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    target_logits_window_buf = pld.alloc_window_buffer([TP_LOGITS_WIN_ROWS, TP_LOGITS_WIN_COLS], dtype=pl.FP32)
    target_logits_done_buf = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    target_sampled_window_buf = pld.alloc_window_buffer([TP_SAMPLED_WIN_ROWS, SAMPLED_IDS_PAD], dtype=pl.INT32)
    target_sampled_done_buf = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    engram_req_ids_buf = pld.alloc_window_buffer([EP_SIZE, ENGRAM_CHUNK_IDS], dtype=pl.INT32)
    engram_out_win_buf = pld.alloc_window_buffer([EP_SIZE * ENGRAM_CHUNK_IDS, ENGRAM_HEAD_DIM], dtype=pl.BF16)
    engram_out_slots_buf = pld.alloc_window_buffer([EP_SIZE, ENGRAM_CHUNK_IDS], dtype=pl.INT32)
    engram_req_arr_buf = pld.alloc_window_buffer([EP_SIZE, ENGRAM_SIGNAL_PAD], dtype=pl.INT32)
    engram_resp_arr_buf = pld.alloc_window_buffer([EP_SIZE, ENGRAM_SIGNAL_PAD], dtype=pl.INT32)
    engram_done_arr_buf = pld.alloc_window_buffer([EP_SIZE, ENGRAM_SIGNAL_PAD], dtype=pl.INT32)

    for rank in pl.range(pld.world_size()):
        recv_meta = pld.window(recv_meta_buf, [META_ROWS, META_COLS], dtype=pl.INT32)
        recv_x = pld.window(recv_x_buf, [TARGET_ROUTED_RECV_ROWS, D], dtype=pl.INT8)
        recv_weights = pld.window(recv_weights_buf, [TARGET_ROUTED_RECV_ROWS, AUX_WIDTH], dtype=pl.FP32)
        arrived = pld.window(arrived_buf, [EP_SIZE, SIGNAL_PAD], dtype=pl.INT32)
        data_arrived = pld.window(data_arrived_buf, [EP_SIZE, N_LOCAL_EXPERTS, SIGNAL_PAD], dtype=pl.INT32)
        routed_output = pld.window(routed_output_buf, [TARGET_MOE_TOKENS * TARGET_TOPK, D], dtype=pl.BF16)
        combine_arrived = pld.window(combine_arrived_buf, [EP_SIZE, N_LOCAL_EXPERTS, SIGNAL_PAD], dtype=pl.INT32)
        output_window = pld.window(output_window_buf, [DECODE_CAPACITY, ATTN_PARTIAL_WIDTH], dtype=pl.BF16)
        output_arrived = pld.window(output_arrived_buf, [TP_SIZE, 1], dtype=pl.INT32)
        ffn_window = pld.window(ffn_window_buf, [DECODE_CAPACITY, D], dtype=pl.BF16)
        ffn_arrived = pld.window(ffn_arrived_buf, [TP_SIZE, 1], dtype=pl.INT32)

        index_window = pld.window(index_window_buf, [INDEX_WIN_ROWS, INDEX_WIN_COLS], dtype=pl.INT32)
        index_ready = pld.window(index_ready_buf, [1, 1], dtype=pl.INT32)
        draft_recv_meta = pld.window(draft_recv_meta_buf, [EP_SIZE, N_LOCAL_EXPERTS], dtype=pl.INT32)
        draft_recv_x = pld.window(draft_recv_x_buf, [TARGET_ROUTED_RECV_ROWS, D], dtype=pl.INT8)
        draft_recv_weights = pld.window(draft_recv_weights_buf, [TARGET_ROUTED_RECV_ROWS, AUX_WIDTH], dtype=pl.FP32)
        draft_arrived = pld.window(draft_arrived_buf, [EP_SIZE, SIGNAL_PAD], dtype=pl.INT32)
        draft_data_arrived = pld.window(
            draft_data_arrived_buf, [EP_SIZE, N_LOCAL_EXPERTS, SIGNAL_PAD], dtype=pl.INT32
        )
        draft_routed_output = pld.window(draft_routed_output_buf, [TARGET_MOE_TOKENS * TARGET_TOPK, D], dtype=pl.BF16)
        draft_combine_arrived = pld.window(
            draft_combine_arrived_buf, [EP_SIZE, N_LOCAL_EXPERTS, SIGNAL_PAD], dtype=pl.INT32
        )
        draft_output_window = pld.window(draft_output_window_buf, [DRAFT_CAPACITY, ATTN_PARTIAL_WIDTH], dtype=pl.BF16)
        draft_output_arrived = pld.window(draft_output_arrived_buf, [TP_SIZE, 1], dtype=pl.INT32)
        draft_ffn_window = pld.window(draft_ffn_window_buf, [DRAFT_CAPACITY, D], dtype=pl.BF16)
        draft_ffn_arrived = pld.window(draft_ffn_arrived_buf, [TP_SIZE, 1], dtype=pl.INT32)
        draft_logits_window = pld.window(
            draft_logits_window_buf, [TP_LOGITS_WIN_ROWS, TP_LOGITS_WIN_COLS], dtype=pl.FP32
        )
        draft_logits_done = pld.window(draft_logits_done_buf, [TP_SIZE, 1], dtype=pl.INT32)
        target_logits_window = pld.window(
            target_logits_window_buf, [TP_LOGITS_WIN_ROWS, TP_LOGITS_WIN_COLS], dtype=pl.FP32
        )
        target_logits_done = pld.window(target_logits_done_buf, [TP_SIZE, 1], dtype=pl.INT32)
        target_sampled_window = pld.window(
            target_sampled_window_buf, [TP_SAMPLED_WIN_ROWS, SAMPLED_IDS_PAD], dtype=pl.INT32
        )
        target_sampled_done = pld.window(target_sampled_done_buf, [TP_SIZE, 1], dtype=pl.INT32)
        engram_req_ids = pld.window(engram_req_ids_buf, [EP_SIZE, ENGRAM_CHUNK_IDS], dtype=pl.INT32)
        engram_out_win = pld.window(engram_out_win_buf, [EP_SIZE * ENGRAM_CHUNK_IDS, ENGRAM_HEAD_DIM], dtype=pl.BF16)
        engram_out_slots = pld.window(engram_out_slots_buf, [EP_SIZE, ENGRAM_CHUNK_IDS], dtype=pl.INT32)
        engram_req_arrived = pld.window(engram_req_arr_buf, [EP_SIZE, ENGRAM_SIGNAL_PAD], dtype=pl.INT32)
        engram_resp_arrived = pld.window(engram_resp_arr_buf, [EP_SIZE, ENGRAM_SIGNAL_PAD], dtype=pl.INT32)
        engram_done_arrived = pld.window(engram_done_arr_buf, [EP_SIZE, ENGRAM_SIGNAL_PAD], dtype=pl.INT32)

        l2_decode_fwd_dspark(
            slot_ids[rank], generations[rank], can_speculate[rank], seed_payload[rank],
            window_table[rank], window_ring_lens[rank],
            c2a_index_block_table[rank], c1a_index_block_table[rank],
            propose_num_tokens, moe_num_tokens, attention_num_tokens,
            sampling_temperatures[rank], sampling_top_ks[rank], sampling_top_ps[rank], sampling_seeds[rank],
            target_embedding_weight[rank], draft_embedding_weight[rank],
            engram_token_map[rank], engram_multipliers[rank], engram_primes[rank], engram_offsets[rank],
            engram_payload, engram_scales,
            engram_wkv[rank], engram_weight[rank], engram_rotation[rank],
            hc_attn_fn[rank], hc_attn_scale[rank], hc_attn_base[rank], attn_norm_weight[rank],
            wq_a[rank], wq_a_scale[rank], q_norm_weight[rank], wq_b[rank], wq_b_scale[rank],
            wkv[rank], wkv_scale[rank], kv_norm_weight[rank], attn_sink[rank],
            wo_a[rank], wo_b[rank], swa_wo_a[rank], swa_wo_b[rank],
            freqs_cos[rank], freqs_sin[rank],
            c2a_compressor_wkv[rank], c2a_compressor_wgate[rank], c1a_compressor_wkv[rank],
            compressor_norm_weight[rank],
            index_wk[rank], index_norm_weight[rank], index_wq_b[rank], index_wq_b_scale[rank],
            index_weights_proj[rank],
            hc_ffn_fn[rank], hc_ffn_scale[rank], hc_ffn_base[rank], ffn_norm_weight[rank],
            gate_weight[rank], correction_bias[rank],
            routed_w1[rank], routed_w1_scale[rank], routed_w2[rank], routed_w2_scale[rank],
            routed_w3[rank], routed_w3_scale[rank],
            shared_w13[rank], shared_w1_scale[rank], shared_w2[rank], shared_w2_scale[rank],
            shared_w3_scale[rank],
            final_norm_weight[rank], lm_head_weight[rank],
            draft_hc_attn_fn[rank], draft_hc_attn_scale[rank], draft_hc_attn_base[rank],
            draft_attn_norm_weight[rank],
            draft_wq_a[rank], draft_wq_a_scale[rank], draft_q_norm_weight[rank],
            draft_wq_b[rank], draft_wq_b_scale[rank],
            draft_wkv[rank], draft_wkv_scale[rank], draft_kv_norm_weight[rank], draft_attn_sink[rank],
            draft_wo_a[rank], draft_wo_b[rank],
            draft_hc_ffn_fn[rank], draft_hc_ffn_scale[rank], draft_hc_ffn_base[rank],
            draft_ffn_norm_weight[rank], draft_gate_weight[rank], draft_correction_bias[rank],
            draft_routed_w1[rank], draft_routed_w1_scale[rank],
            draft_routed_w2[rank], draft_routed_w2_scale[rank],
            draft_routed_w3[rank], draft_routed_w3_scale[rank],
            draft_shared_w13[rank], draft_shared_w1_scale[rank],
            draft_shared_w2[rank], draft_shared_w2_scale[rank], draft_shared_w3_scale[rank],
            draft_final_norm_weight[rank], draft_lm_head_weight[rank],
            markov_embedding[rank], markov_head[rank],
            ctx_main_proj[rank], ctx_main_norm[rank], ctx_wkv[rank], ctx_kv_norm_weight[rank],
            recv_meta, recv_x, recv_weights, arrived, data_arrived, routed_output, combine_arrived,
            output_window, output_arrived, ffn_window, ffn_arrived, index_window, index_ready,
            draft_recv_meta, draft_recv_x, draft_recv_weights, draft_arrived, draft_data_arrived,
            draft_routed_output, draft_combine_arrived,
            draft_output_window, draft_output_arrived, draft_ffn_window, draft_ffn_arrived,
            draft_logits_window, draft_logits_done, target_logits_window, target_logits_done,
            target_sampled_window, target_sampled_done,
            engram_req_ids, engram_out_win, engram_out_slots,
            engram_req_arrived, engram_resp_arrived, engram_done_arrived,
            state_tokens[rank], state_meta[rank],
            target_x_hc[rank], target_pre_mix[rank], engram_lookup[rank], target_hidden[rank],
            window_cache_pool[rank], window_cache_scale_pool[rank],
            compressed_cache_pool[rank], compressed_cache_scale_pool[rank],
            index_cache_pool[rank], index_cache_scale_pool[rank],
            state_cache_pool[rank], draft_cache_flat[rank],
            active_widths[rank], draft_ids[rank], accepted_ids[rank], accepted_counts[rank], last_sampled[rank],
            rank,
            device=rank,
        )


@pl.jit(auto_scope=False)
def l2_validate_tp2_peer_accept(
    slot_ids: pl.Tensor[[DSPARK_MAX_REQS], pl.INT32],
    generations: pl.Tensor[[DSPARK_MAX_REQS], pl.INT32],
    proposal_active: pl.Tensor[[DSPARK_MAX_REQS], pl.INT32],
    draft_ids_step1: pl.Tensor[[DSPARK_MAX_REQS, DRAFT_QUERY_ROWS], pl.INT32],
    logits_step1: pl.Tensor[[TARGET_CAPACITY, VOCAB], pl.FP32],
    draft_ids_step2: pl.Tensor[[DSPARK_MAX_REQS, DRAFT_QUERY_ROWS], pl.INT32],
    logits_step2: pl.Tensor[[TARGET_CAPACITY, VOCAB], pl.FP32],
    sampling_temperatures: pl.Tensor[[DSPARK_MAX_REQS], pl.FP32],
    sampling_top_ks: pl.Tensor[[DSPARK_MAX_REQS], pl.INT32],
    sampling_top_ps: pl.Tensor[[DSPARK_MAX_REQS], pl.FP32],
    sampling_seeds: pl.Tensor[[DSPARK_MAX_REQS], pl.INT64],
    embedding: pl.Tensor[[16, D], pl.BF16],
    freqs_cos: pl.Tensor[[2, 256, ROPE_HALF], pl.FP32],
    freqs_sin: pl.Tensor[[2, 256, ROPE_HALF], pl.FP32],
    window_table: pl.Tensor[[DSPARK_MAX_REQS, 2], pl.INT32],
    window_ring_lens: pl.Tensor[[DSPARK_MAX_REQS], pl.INT32],
    c2a_table: pl.Tensor[[DSPARK_MAX_REQS, 2], pl.INT32],
    c1a_table: pl.Tensor[[DSPARK_MAX_REQS, 2], pl.INT32],
    sampled_window: pld.DistributedTensor[[TP_SAMPLED_WIN_ROWS, SAMPLED_IDS_PAD], pl.INT32],
    sampled_done: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    state_tokens: pl.InOut[pl.Tensor[[4, STATE_TOKEN_STORAGE], pl.INT64]],
    state_meta: pl.InOut[pl.Tensor[[4, STATE_META_STORAGE], pl.INT32]],
    accepted_ids_step1: pl.Out[pl.Tensor[[DSPARK_MAX_REQS, VERIFY_ROWS], pl.INT32]],
    accepted_counts_step1: pl.Out[pl.Tensor[[DSPARK_MAX_REQS], pl.INT32]],
    last_sampled_step1: pl.Out[pl.Tensor[[DSPARK_MAX_REQS], pl.INT64]],
    ctx_slots_step1: pl.Out[pl.Tensor[[TARGET_CAPACITY], pl.INT64]],
    accepted_ids: pl.Out[pl.Tensor[[DSPARK_MAX_REQS, VERIFY_ROWS], pl.INT32]],
    accepted_counts: pl.Out[pl.Tensor[[DSPARK_MAX_REQS], pl.INT32]],
    last_sampled: pl.Out[pl.Tensor[[DSPARK_MAX_REQS], pl.INT64]],
    ctx_slots: pl.Out[pl.Tensor[[TARGET_CAPACITY], pl.INT64]],
    rank: pl.Scalar[pl.INT32],
):
    """Two-step TP2 peer rejection-sampling broadcast and persistent slot-state validation."""
    group_base = rank // TP_SIZE * TP_SIZE
    tp_rank = rank % TP_SIZE
    verify_active = pl.const(VERIFY_ROWS, pl.INT32)

    active_widths = pl.create_tensor([DSPARK_MAX_REQS], dtype=pl.INT32)
    state_block_table = pl.create_tensor([DSPARK_MAX_REQS, 1], dtype=pl.INT32)
    target_x_hc = pl.create_tensor([TARGET_CAPACITY, HC_MULT, D], dtype=pl.FP32)
    target_pre_mix = pl.create_tensor([TARGET_CAPACITY, HC_MULT], dtype=pl.FP32)
    position_ids = pl.create_tensor([TARGET_CAPACITY], dtype=pl.INT32)
    token_to_req = pl.create_tensor([TARGET_CAPACITY], dtype=pl.INT32)
    window_slots = pl.create_tensor([TARGET_CAPACITY], dtype=pl.INT64)
    window_indices = pl.create_tensor([TARGET_CAPACITY, WINDOW], dtype=pl.INT32)
    c2a_slots = pl.create_tensor([TARGET_CAPACITY], dtype=pl.INT64)
    c1a_slots = pl.create_tensor([TARGET_CAPACITY], dtype=pl.INT64)
    query_start_loc = pl.create_tensor([DSPARK_MAX_REQS + 1], dtype=pl.INT32)
    tap_rows = pl.create_tensor([TARGET_CAPACITY], dtype=pl.INT32)
    sampled_ids = pl.create_tensor([TARGET_CAPACITY, SAMPLED_IDS_PAD], dtype=pl.INT32)
    ctx_cos = pl.create_tensor([TARGET_CAPACITY, ROPE_HALF], dtype=pl.FP32)
    ctx_sin = pl.create_tensor([TARGET_CAPACITY, ROPE_HALF], dtype=pl.FP32)

    # Step 1: TP0 samples and broadcasts decisions over sampled_window; both peers advance slot state.
    decode_prepare_verify(
        slot_ids, generations, proposal_active, draft_ids_step1, state_tokens, state_meta,
        embedding, window_table, window_ring_lens, c2a_table, c1a_table,
        active_widths, state_block_table, target_x_hc, target_pre_mix,
        position_ids, token_to_req, window_slots, window_indices,
        c2a_slots, c1a_slots, query_start_loc, tap_rows,
        verify_active,
    )
    if tp_rank == 0:
        dspark_rejection_sample(
            logits_step1, draft_ids_step1, active_widths,
            sampling_temperatures, sampling_top_ks, sampling_top_ps, sampling_seeds,
            position_ids, sampled_ids, verify_active,
        )
    _broadcast_tp_sampled_ids(
        sampled_ids, sampled_window, sampled_done, verify_active, group_base, tp_rank,
    )
    decode_accept_greedy(
        slot_ids, generations, active_widths, sampled_ids,
        state_tokens, state_meta, freqs_cos, freqs_sin,
        accepted_ids_step1, accepted_counts_step1, last_sampled_step1,
        ctx_slots_step1, ctx_cos, ctx_sin,
    )

    # Step 2: Reuse the same persistent sampled_window/sampled_done and committed slot state.
    active_widths_step2 = pl.create_tensor([DSPARK_MAX_REQS], dtype=pl.INT32)
    position_ids_step2 = pl.create_tensor([TARGET_CAPACITY], dtype=pl.INT32)
    sampled_ids_step2 = pl.create_tensor([TARGET_CAPACITY, SAMPLED_IDS_PAD], dtype=pl.INT32)
    decode_prepare_verify(
        slot_ids, generations, proposal_active, draft_ids_step2, state_tokens, state_meta,
        embedding, window_table, window_ring_lens, c2a_table, c1a_table,
        active_widths_step2, state_block_table, target_x_hc, target_pre_mix,
        position_ids_step2, token_to_req, window_slots, window_indices,
        c2a_slots, c1a_slots, query_start_loc, tap_rows,
        verify_active,
    )
    if tp_rank == 0:
        dspark_rejection_sample(
            logits_step2, draft_ids_step2, active_widths_step2,
            sampling_temperatures, sampling_top_ks, sampling_top_ps, sampling_seeds,
            position_ids_step2, sampled_ids_step2, verify_active,
        )
    _broadcast_tp_sampled_ids(
        sampled_ids_step2, sampled_window, sampled_done, verify_active, group_base, tp_rank,
    )
    decode_accept_greedy(
        slot_ids, generations, active_widths_step2, sampled_ids_step2,
        state_tokens, state_meta, freqs_cos, freqs_sin,
        accepted_ids, accepted_counts, last_sampled,
        ctx_slots, ctx_cos, ctx_sin,
    )
    return None


@pl.jit.host
def l3_validate_tp2_peer_accept(
    slot_ids: pl.Tensor[[TP_SIZE, DSPARK_MAX_REQS], pl.INT32],
    generations: pl.Tensor[[TP_SIZE, DSPARK_MAX_REQS], pl.INT32],
    proposal_active: pl.Tensor[[TP_SIZE, DSPARK_MAX_REQS], pl.INT32],
    draft_ids_step1: pl.Tensor[[TP_SIZE, DSPARK_MAX_REQS, DRAFT_QUERY_ROWS], pl.INT32],
    logits_step1: pl.Tensor[[TP_SIZE, TARGET_CAPACITY, VOCAB], pl.FP32],
    draft_ids_step2: pl.Tensor[[TP_SIZE, DSPARK_MAX_REQS, DRAFT_QUERY_ROWS], pl.INT32],
    logits_step2: pl.Tensor[[TP_SIZE, TARGET_CAPACITY, VOCAB], pl.FP32],
    sampling_temperatures: pl.Tensor[[TP_SIZE, DSPARK_MAX_REQS], pl.FP32],
    sampling_top_ks: pl.Tensor[[TP_SIZE, DSPARK_MAX_REQS], pl.INT32],
    sampling_top_ps: pl.Tensor[[TP_SIZE, DSPARK_MAX_REQS], pl.FP32],
    sampling_seeds: pl.Tensor[[TP_SIZE, DSPARK_MAX_REQS], pl.INT64],
    embedding: pl.Tensor[[TP_SIZE, 16, D], pl.BF16],
    freqs_cos: pl.Tensor[[TP_SIZE, 2, 256, ROPE_HALF], pl.FP32],
    freqs_sin: pl.Tensor[[TP_SIZE, 2, 256, ROPE_HALF], pl.FP32],
    window_table: pl.Tensor[[TP_SIZE, DSPARK_MAX_REQS, 2], pl.INT32],
    window_ring_lens: pl.Tensor[[TP_SIZE, DSPARK_MAX_REQS], pl.INT32],
    c2a_table: pl.Tensor[[TP_SIZE, DSPARK_MAX_REQS, 2], pl.INT32],
    c1a_table: pl.Tensor[[TP_SIZE, DSPARK_MAX_REQS, 2], pl.INT32],
    state_tokens: pl.InOut[pl.Tensor[[TP_SIZE, 4, STATE_TOKEN_STORAGE], pl.INT64]],
    state_meta: pl.InOut[pl.Tensor[[TP_SIZE, 4, STATE_META_STORAGE], pl.INT32]],
    accepted_ids_step1: pl.Out[pl.Tensor[[TP_SIZE, DSPARK_MAX_REQS, VERIFY_ROWS], pl.INT32]],
    accepted_counts_step1: pl.Out[pl.Tensor[[TP_SIZE, DSPARK_MAX_REQS], pl.INT32]],
    last_sampled_step1: pl.Out[pl.Tensor[[TP_SIZE, DSPARK_MAX_REQS], pl.INT64]],
    ctx_slots_step1: pl.Out[pl.Tensor[[TP_SIZE, TARGET_CAPACITY], pl.INT64]],
    accepted_ids: pl.Out[pl.Tensor[[TP_SIZE, DSPARK_MAX_REQS, VERIFY_ROWS], pl.INT32]],
    accepted_counts: pl.Out[pl.Tensor[[TP_SIZE, DSPARK_MAX_REQS], pl.INT32]],
    last_sampled: pl.Out[pl.Tensor[[TP_SIZE, DSPARK_MAX_REQS], pl.INT64]],
    ctx_slots: pl.Out[pl.Tensor[[TP_SIZE, TARGET_CAPACITY], pl.INT64]],
):
    """Run two-step TP2 peer rejection-sampling and slot-state check across 2 ranks."""
    sampled_window_buf = pld.alloc_window_buffer([TP_SAMPLED_WIN_ROWS, SAMPLED_IDS_PAD], dtype=pl.INT32)
    sampled_done_buf = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    for rank in pl.range(pld.world_size()):
        sampled_window = pld.window(sampled_window_buf, [TP_SAMPLED_WIN_ROWS, SAMPLED_IDS_PAD], dtype=pl.INT32)
        sampled_done = pld.window(sampled_done_buf, [TP_SIZE, 1], dtype=pl.INT32)
        l2_validate_tp2_peer_accept(
            slot_ids[rank], generations[rank], proposal_active[rank],
            draft_ids_step1[rank], logits_step1[rank],
            draft_ids_step2[rank], logits_step2[rank],
            sampling_temperatures[rank], sampling_top_ks[rank], sampling_top_ps[rank], sampling_seeds[rank],
            embedding[rank], freqs_cos[rank], freqs_sin[rank],
            window_table[rank], window_ring_lens[rank], c2a_table[rank], c1a_table[rank],
            sampled_window, sampled_done,
            state_tokens[rank], state_meta[rank],
            accepted_ids_step1[rank], accepted_counts_step1[rank],
            last_sampled_step1[rank], ctx_slots_step1[rank],
            accepted_ids[rank], accepted_counts[rank], last_sampled[rank], ctx_slots[rank],
            rank,
            device=rank,
        )


def _run_compile_case(platform: str) -> None:
    del platform
    from contextlib import nullcontext
    import json
    import os
    from pathlib import Path
    import shutil
    import tempfile

    from pypto import CacheConfig
    from pypto.ir.distributed_compiled_program import DistributedConfig
    from pypto.pypto_core import passes
    from pypto.runtime import RunConfig

    slots_env = os.environ.get("PYPTO_CI_PREPARE_SLOTS")
    if slots_env:
        from ci_device import _slot

        compile_gate = _slot(Path(slots_env) / "compile")
    else:
        compile_gate = nullcontext()

    build_dir = Path(tempfile.mkdtemp(prefix="dspark_tp2_codegen_"))
    prev_cwd = Path.cwd()
    prev_build_env = os.environ.get("PYPTO_PROG_BUILD_DIR")
    try:
        os.environ["PYPTO_PROG_BUILD_DIR"] = str(build_dir)
        os.chdir(build_dir)
        runtime = "tensormap_and_ringbuffer"
        run_cfg = RunConfig(
            codegen_only=True,
            cache_config=CacheConfig(enabled=False),
            distributed_config=DistributedConfig(
                runtime=runtime,
                device_ids=list(range(EP_SIZE)),
                num_sub_workers=0,
            ),
        )
        with compile_gate, passes.PassContext([], runtime=passes.runtime_kind_from_name(runtime)):
            compiled = l3_decode_fwd_dspark.compile(config=run_cfg)
        meta = json.loads((Path(compiled.output_dir) / "distributed_meta.json").read_text())
        if meta["distributed_config"]["device_ids"] != list(range(EP_SIZE)):
            raise AssertionError(f"unexpected compiled device_ids: {meta}")
    finally:
        os.chdir(prev_cwd)
        if prev_build_env is None:
            os.environ.pop("PYPTO_PROG_BUILD_DIR", None)
        else:
            os.environ["PYPTO_PROG_BUILD_DIR"] = prev_build_env
        shutil.rmtree(build_dir, ignore_errors=True)


if __name__ == "__main__":
    import argparse
    from concurrent.futures import ThreadPoolExecutor
    import subprocess
    import sys

    import torch
    from golden import TensorSpec, ratio_allclose, run

    parser = argparse.ArgumentParser(description="Compile TP2 fused DSpark capacities and validate peer state.")
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a2a3"], default="a2a3")
    parser.add_argument("-d", "--device", default="0,1", help="two allocated devices for TP2 peer check")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--skip-matrix", action="store_true", help="skip subprocess codegen matrix")
    parser.add_argument("--compile-case", default=None, help="internal: TP,CAPACITY,FUSED_MOE")
    args = parser.parse_args()

    if args.compile_case is not None:
        _run_compile_case(args.backend_type)
        raise SystemExit(0)

    if not args.skip_matrix:
        cases = (
            (2, 16, 0),
            (2, 32, 0),
            (2, 80, 0),
            (2, 80, 1),
            (1, 32, 0),
        )

        def _spawn_case(case: tuple[int, int, int]) -> tuple[tuple[int, int, int], int, str]:
            tp_v, cap_v, fused_v = case
            tag = f"{tp_v},{cap_v},{fused_v}"
            proc = subprocess.run(
                [sys.executable, __file__, "-p", args.backend_type, "--compile-case", tag],
                capture_output=True,
                text=True,
            )
            return case, proc.returncode, (proc.stdout + proc.stderr).strip()

        with ThreadPoolExecutor(max_workers=3) as pool:
            for case, rc, output in pool.map(_spawn_case, cases):
                print(f"[DSPARK-CODEGEN] tp={case[0]} cap={case[1]} fused_moe={bool(case[2])} rc={rc}", flush=True)
                if rc != 0:
                    raise SystemExit(f"compile failed for {case}:\n{output}")

    devices = [int(d) for d in args.device.split(",") if d.strip()]
    if not args.compile_only and (len(devices) != TP_SIZE or len(set(devices)) != TP_SIZE):
        parser.error("TP2 peer validation requires two distinct devices (-d d0,d1) or --compile-only")

    from decode_metadata import DRAFT_CONTEXT_PAGES, DRAFT_SLOT_STRIDE, STATE_META_WIDTH
    from pypto.ir.distributed_compiled_program import DistributedConfig
    from sample import ACCEPT_STREAM, CORRECTION_STREAM, TARGET_STREAM, _golden_compact_cdf_sample, _golden_compact_top1024, golden_uniform

    def _sample_step_reference(logits_1d: torch.Tensor, drafts_1d: torch.Tensor, start_pos: int, seed: int):
        sampled = torch.zeros((VERIFY_ROWS, SAMPLED_IDS_PAD), dtype=torch.int32)
        for step in range(VERIFY_ROWS):
            top_ids, w = _golden_compact_top1024(logits_1d[step], 1.0, 2, 1.0)
            total = float(w.sum().item())
            fallback = int(top_ids[0].item())
            pos = start_pos + step
            if step < DRAFT_QUERY_ROWS:
                draft_tok = int(drafts_1d[step].item())
                match = top_ids == draft_tok
                w_draft = float(w[match].sum().item()) if bool(match.any()) else 0.0
                u_acc = golden_uniform(seed, pos, ACCEPT_STREAM)
                if total > 0.0 and float(torch.tensor(u_acc * total, dtype=torch.float32).item()) < w_draft:
                    sampled[step, 0] = draft_tok
                    sampled[step, 1] = 1
                else:
                    w_rem = w.clone()
                    if bool(match.any()):
                        w_rem[match] = 0.0
                    if float(w_rem.sum().item()) > 0.0:
                        tok = _golden_compact_cdf_sample(
                            top_ids, w_rem, golden_uniform(seed, pos, CORRECTION_STREAM), fallback
                        )
                    else:
                        tok = draft_tok
                    sampled[step, 0] = tok
                    sampled[step, 1] = -1
            else:
                sampled[step, 0] = _golden_compact_cdf_sample(
                    top_ids, w, golden_uniform(seed, pos, TARGET_STREAM), fallback
                )
                sampled[step, 1] = 0
        matched = 0
        for step in range(DRAFT_QUERY_ROWS):
            flag = int(sampled[step, 1].item())
            tok = int(sampled[step, 0].item())
            if flag > 0 or (flag == 0 and tok == int(drafts_1d[step].item())):
                matched = step + 1
            else:
                break
        accepted = matched + 1
        next_tok = int(sampled[matched, 0].item())
        acc_ids = torch.full((VERIFY_ROWS,), -1, dtype=torch.int32)
        for idx in range(matched):
            acc_ids[idx] = int(drafts_1d[idx].item())
        acc_ids[matched] = next_tok
        return matched, accepted, next_tok, acc_ids

    # Counterexample fixture: identical logits on both TP2 peers, but seed=0 on TP0 vs seed=2 on TP1.
    logits_base = torch.full((TARGET_CAPACITY, VOCAB), -1e4, dtype=torch.float32)
    logits_base[:VERIFY_ROWS, 3] = 1.0
    logits_base[:VERIFY_ROWS, 4] = 0.99
    draft_step1 = torch.zeros((DSPARK_MAX_REQS, DRAFT_QUERY_ROWS), dtype=torch.int32)
    draft_step1[0] = torch.tensor([3, 3, 3, 3, 3], dtype=torch.int32)
    draft_step2 = torch.zeros((DSPARK_MAX_REQS, DRAFT_QUERY_ROWS), dtype=torch.int32)
    draft_step2[0] = torch.tensor([4, 3, 4, 3, 4], dtype=torch.int32)

    # Confirm the fixture truly diverges if peers sampled independently with seed=0 vs seed=2.
    _, acc_seed0, _, _ = _sample_step_reference(logits_base[:VERIFY_ROWS], draft_step1[0], 20, 0)
    _, acc_seed2, _, _ = _sample_step_reference(logits_base[:VERIFY_ROWS], draft_step1[0], 20, 2)
    assert acc_seed0 != acc_seed2, f"expected divergent local counts for seeds 0 vs 2, got {acc_seed0}"

    slot_ids = torch.tensor([[0, -1], [0, -1]], dtype=torch.int32)
    generations = torch.tensor([[1, 0], [1, 0]], dtype=torch.int32)
    proposal_active = torch.tensor([[1, 0], [1, 0]], dtype=torch.int32)
    temps = torch.tensor([[1.0, 1.0], [1.0, 1.0]], dtype=torch.float32)
    top_ks = torch.tensor([[2, 2], [2, 2]], dtype=torch.int32)
    top_ps = torch.tensor([[1.0, 1.0], [1.0, 1.0]], dtype=torch.float32)
    seeds = torch.tensor([[0, 0], [2, 0]], dtype=torch.int64)

    state_tokens_init = torch.zeros((TP_SIZE, 4, STATE_TOKEN_STORAGE), dtype=torch.int64)
    state_tokens_init[:, 0, 0] = 5
    state_meta_init = torch.zeros((TP_SIZE, 4, STATE_META_STORAGE), dtype=torch.int32)
    state_meta_init[:, 0, :STATE_META_WIDTH] = torch.tensor(
        [1, 1, 20, 20, 0, 256, 9, 8, 7], dtype=torch.int32
    )

    def _golden_tp2_peer_accept(tensors):
        def _ring_row(slot_id: int, pos: int) -> int:
            return (
                slot_id * DRAFT_SLOT_STRIDE
                + ((pos // BLOCK_SIZE) % DRAFT_CONTEXT_PAGES) * BLOCK_SIZE
                + pos % BLOCK_SIZE
            )

        m1, acc1, next1, ids1 = _sample_step_reference(logits_base[:VERIFY_ROWS], draft_step1[0], 20, 0)
        old_toks1 = [5, 3, 3, 3, 3, 3]
        old_hist1 = [9, 8, 7]
        hist1 = [old_toks1[m1 - h] if m1 >= h else old_hist1[h - m1 - 1] for h in range(3)]
        anchor2 = 20 + acc1

        m2, acc2, next2, ids2 = _sample_step_reference(
            logits_base[:VERIFY_ROWS], draft_step2[0], anchor2, 0
        )
        old_toks2 = [next1, *draft_step2[0].tolist()]
        hist2 = [old_toks2[m2 - h] if m2 >= h else hist1[h - m2 - 1] for h in range(3)]
        anchor3 = anchor2 + acc2

        tensors["accepted_ids_step1"].fill_(-1)
        tensors["accepted_counts_step1"].zero_()
        tensors["last_sampled_step1"].zero_()
        tensors["ctx_slots_step1"].fill_(-1)
        tensors["accepted_ids"].fill_(-1)
        tensors["accepted_counts"].zero_()
        tensors["last_sampled"].zero_()
        tensors["ctx_slots"].fill_(-1)
        for peer in range(TP_SIZE):
            tensors["accepted_ids_step1"][peer, 0] = ids1
            tensors["accepted_counts_step1"][peer, 0] = acc1
            tensors["last_sampled_step1"][peer, 0] = next1
            for off in range(acc1):
                tensors["ctx_slots_step1"][peer, off] = _ring_row(0, 20 + off)
            tensors["accepted_ids"][peer, 0] = ids2
            tensors["accepted_counts"][peer, 0] = acc2
            tensors["last_sampled"][peer, 0] = next2
            for off in range(acc2):
                tensors["ctx_slots"][peer, off] = _ring_row(0, anchor2 + off)
            tensors["state_tokens"][peer, 0, 0] = next2
            tensors["state_tokens"][peer, 0, 1:6] = draft_step2[0].to(torch.int64)
            tensors["state_meta"][peer, 0, :STATE_META_WIDTH] = torch.tensor(
                [1, 1, anchor3, anchor3, 0, 256, *hist2], dtype=torch.int32
            )

    specs = [
        TensorSpec("slot_ids", list(slot_ids.shape), slot_ids.dtype, init_value=slot_ids),
        TensorSpec("generations", list(generations.shape), generations.dtype, init_value=generations),
        TensorSpec("proposal_active", list(proposal_active.shape), proposal_active.dtype, init_value=proposal_active),
        TensorSpec(
            "draft_ids_step1",
            [TP_SIZE, DSPARK_MAX_REQS, DRAFT_QUERY_ROWS],
            torch.int32,
            init_value=draft_step1.unsqueeze(0).expand(TP_SIZE, -1, -1).clone(),
        ),
        TensorSpec(
            "logits_step1",
            [TP_SIZE, TARGET_CAPACITY, VOCAB],
            torch.float32,
            init_value=logits_base.unsqueeze(0).expand(TP_SIZE, -1, -1).clone(),
        ),
        TensorSpec(
            "draft_ids_step2",
            [TP_SIZE, DSPARK_MAX_REQS, DRAFT_QUERY_ROWS],
            torch.int32,
            init_value=draft_step2.unsqueeze(0).expand(TP_SIZE, -1, -1).clone(),
        ),
        TensorSpec(
            "logits_step2",
            [TP_SIZE, TARGET_CAPACITY, VOCAB],
            torch.float32,
            init_value=logits_base.unsqueeze(0).expand(TP_SIZE, -1, -1).clone(),
        ),
        TensorSpec("sampling_temperatures", list(temps.shape), temps.dtype, init_value=temps),
        TensorSpec("sampling_top_ks", list(top_ks.shape), top_ks.dtype, init_value=top_ks),
        TensorSpec("sampling_top_ps", list(top_ps.shape), top_ps.dtype, init_value=top_ps),
        TensorSpec("sampling_seeds", list(seeds.shape), seeds.dtype, init_value=seeds),
        TensorSpec("embedding", [TP_SIZE, 16, D], torch.bfloat16, init_value=1.0),
        TensorSpec("freqs_cos", [TP_SIZE, 2, 256, ROPE_HALF], torch.float32, init_value=0.5),
        TensorSpec("freqs_sin", [TP_SIZE, 2, 256, ROPE_HALF], torch.float32, init_value=-0.5),
        TensorSpec("window_table", [TP_SIZE, DSPARK_MAX_REQS, 2], torch.int32, init_value=0),
        TensorSpec("window_ring_lens", [TP_SIZE, DSPARK_MAX_REQS], torch.int32, init_value=2),
        TensorSpec("c2a_table", [TP_SIZE, DSPARK_MAX_REQS, 2], torch.int32, init_value=0),
        TensorSpec("c1a_table", [TP_SIZE, DSPARK_MAX_REQS, 2], torch.int32, init_value=0),
        TensorSpec("state_tokens", list(state_tokens_init.shape), state_tokens_init.dtype, init_value=state_tokens_init),
        TensorSpec("state_meta", list(state_meta_init.shape), state_meta_init.dtype, init_value=state_meta_init),
        TensorSpec("accepted_ids_step1", [TP_SIZE, DSPARK_MAX_REQS, VERIFY_ROWS], torch.int32),
        TensorSpec("accepted_counts_step1", [TP_SIZE, DSPARK_MAX_REQS], torch.int32),
        TensorSpec("last_sampled_step1", [TP_SIZE, DSPARK_MAX_REQS], torch.int64),
        TensorSpec("ctx_slots_step1", [TP_SIZE, TARGET_CAPACITY], torch.int64),
        TensorSpec("accepted_ids", [TP_SIZE, DSPARK_MAX_REQS, VERIFY_ROWS], torch.int32),
        TensorSpec("accepted_counts", [TP_SIZE, DSPARK_MAX_REQS], torch.int32),
        TensorSpec("last_sampled", [TP_SIZE, DSPARK_MAX_REQS], torch.int64),
        TensorSpec("ctx_slots", [TP_SIZE, TARGET_CAPACITY], torch.int64),
    ]
    exact = ratio_allclose(atol=0.0, rtol=0.0, max_error_ratio=0.0)
    compare = {
        name: exact
        for name in (
            "state_tokens", "state_meta",
            "accepted_ids_step1", "accepted_counts_step1", "last_sampled_step1", "ctx_slots_step1",
            "accepted_ids", "accepted_counts", "last_sampled", "ctx_slots",
        )
    }
    run_cfg = {
        "backend_type": args.backend_type,
        "execution_mode": args.execution_mode,
        "distributed_config": DistributedConfig(
            runtime="tensormap_and_ringbuffer",
            device_ids=devices[:TP_SIZE] if len(devices) >= TP_SIZE else [0, 1],
            num_sub_workers=0,
        ),
    }
    result = run(
        fn=l3_validate_tp2_peer_accept,
        specs=specs,
        golden_fn=_golden_tp2_peer_accept,
        config=run_cfg,
        compare_fn=compare,
        compile_only=args.compile_only,
        persistent=True,
        reset_persistent_windows=False,
    )
    if not result.passed:
        raise SystemExit(result.error or 1)
