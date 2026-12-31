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
"""Project vocabulary-sharded logits and exchange dense logits or greedy winners."""

from pathlib import Path

if __name__ == "__main__" and not __package__:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "models.deepseek_v4_1_flash_lowlat"

import pypto.language as pl
import pypto.language.distributed as pld
from pypto.runtime import pto_isa_include_dir

from .comm_mesh import MESH_SIGNAL_ROWS, clear_mesh_signals, mesh_local_buffers
from .config import (
    D,
    DSPARK_INCLUDE_DIR,
    DSPARK_QUERY_WIDTH,
    FLASH,
    HAS_OUTER_CALENDAR_HASH,
    T_PAD,
    TP_SIZE,
    VOCAB_PER_TP,
)
from .markov import MARKOV_RANK, _markov_scores
from .vocab_argmax import WINNER_WORDS, exchange_winners, fold_winner_records, vocab_panel_winner

VOCAB = FLASH.vocab_size
EOS_TOKEN_ID = FLASH.eos_token_id
MEGA_LM_HEAD_TP8 = TP_SIZE == 8 and T_PAD == 16 and D == 5120 and VOCAB_PER_TP == 16160
VOCAB_TILE = 160
# A 16-row BF16 publish tile occupies 101 KiB and covers 1/5 of a TP8 shard.
PUBLISH_TILE = 3232
K_TILE = 256
# Gather and project the vocabulary with independent column widths.
PROJECT_TILE = 128
# Both arms of the device-dependent exchange are lowered. Keep the TP8
# tail independent of the wider TP2 and TP4 shards.
TP8_EXCHANGE_TAIL = VOCAB // 8 - 7 * 2048
# Leave a full last tile when the shard divides evenly, so its static width is always positive.
LAST_TILE = (VOCAB_PER_TP - 1) // PROJECT_TILE
LAST_WIDTH = VOCAB_PER_TP - LAST_TILE * PROJECT_TILE
VALIDATION_ROWS = TP_SIZE
ARGMAX_SHARDS = 8
ARGMAX_PANEL = (VOCAB_PER_TP + ARGMAX_SHARDS * 64 - 1) // (ARGMAX_SHARDS * 64) * 64


_LM_HEAD_KERNELS_DIR = Path(__file__).resolve().parent / "kernels"
_LM_HEAD_SOURCE = _LM_HEAD_KERNELS_DIR / "mega_lm_head_project_tp8.cpp"
_LM_MARKOV_FUSED_SOURCE = _LM_HEAD_KERNELS_DIR / "mega_lm_markov_fused_tp8.cpp"
LM_HEAD_WORKSPACE_BYTES = 360448


@pl.jit.inline(auto_scope=False)
def _lm_local_buffer(buf: pl.Tensor):
    return buf


@pl.jit.extern(
    core_type="mixed",
    aic_source=_LM_MARKOV_FUSED_SOURCE,
    aiv_source=_LM_MARKOV_FUSED_SOURCE,
    include_dirs=(pto_isa_include_dir(), _LM_HEAD_KERNELS_DIR, DSPARK_INCLUDE_DIR),
    dual_aiv_dispatch=True,
)
def _mega_lm_markov_fused_tp8(
    draft_x_hc: pl.Tensor,
    draft_pre_mix: pl.Tensor,
    final_norm_weight: pl.Tensor,
    lm_head_weight: pl.Tensor,
    anchor_ids: pl.Tensor,
    markov_w1: pl.Tensor,
    markov_w2: pl.Tensor,
    confidence_weight: pl.Tensor,
    temperatures: pl.Tensor,
    top_ks: pl.Tensor,
    top_ps: pl.Tensor,
    slot_ids: pl.Tensor,
    generations: pl.Tensor,
    mesh_residual: pl.Tensor,
    mesh_partial: pl.Tensor,
    mesh_hc_mix: pl.Tensor,
    head_hidden: pl.InOut[pl.Tensor],
    markov_logits_window: pl.InOut[pl.Tensor],
    markov_logits_done: pl.InOut[pl.Tensor],
    state_tokens: pl.InOut[pl.Tensor],
    state_meta: pl.InOut[pl.Tensor],
    mesh_signal: pl.InOut[pl.Tensor],
    engram_signal: pl.InOut[pl.Tensor],
    target_signal: pl.InOut[pl.Tensor],
    mesh_window: pl.InOut[pl.Tensor],
    workspace: pl.Out[pl.Tensor],
    base_shard: pl.Out[pl.Tensor],
    draft_ids: pl.Out[pl.Tensor],
    confidences: pl.Out[pl.Tensor],
    committed: pl.Out[pl.Tensor],
    handled: pl.Out[pl.Tensor],
    rank: pl.Scalar[pl.INT32],
    mesh_win_ctx: pl.Scalar[pl.INT64],
    mesh_sig_ctx: pl.Scalar[pl.INT64],
    markov_win_ctx: pl.Scalar[pl.INT64],
    markov_sig_ctx: pl.Scalar[pl.INT64],
    direct_final: pl.Scalar[pl.INT32],
):
    """Run Draft LM Head mode 4 followed by greedy K=7 Markov proposals."""
    ...


_TAP_SOURCE = _LM_HEAD_KERNELS_DIR / "mega_lm_head_target_tap_tp8.cpp"


@pl.jit.extern(
    core_type="mixed",
    aic_source=_TAP_SOURCE,
    aiv_source=_TAP_SOURCE,
    include_dirs=(pto_isa_include_dir(), _LM_HEAD_KERNELS_DIR, DSPARK_INCLUDE_DIR),
    dual_aiv_dispatch=True,
)
def _mega_lm_head_project_tp8(
    weight: pl.Tensor, norm: pl.Tensor, widths: pl.Tensor, slots: pl.Tensor, generations: pl.Tensor,
    residual: pl.Tensor, partial: pl.Tensor, hc_mix: pl.Tensor,
    taps: pl.Tensor, main_w: pl.Tensor, main_s: pl.Tensor, main_norm: pl.Tensor, wkv: pl.Tensor, skv: pl.Tensor,
    embedding: pl.Tensor, mesh_window: pl.InOut[pl.Tensor], mesh_signal: pl.InOut[pl.Tensor],
    tokens: pl.InOut[pl.Tensor], meta: pl.InOut[pl.Tensor], x_hc: pl.InOut[pl.Tensor],
    winners: pl.InOut[pl.Tensor], logits: pl.InOut[pl.Tensor], signal: pl.InOut[pl.Tensor],
    decisions: pl.Out[pl.Tensor], workspace: pl.Out[pl.Tensor], context: pl.Out[pl.Tensor],
    accepted_ids: pl.Out[pl.Tensor], accepted_counts: pl.Out[pl.Tensor], sampled: pl.Out[pl.Tensor],
    last: pl.Out[pl.Tensor], anchors: pl.Out[pl.Tensor], positions: pl.Out[pl.Tensor],
    win_ctx: pl.Scalar[pl.INT64], logits_ctx: pl.Scalar[pl.INT64], sig_ctx: pl.Scalar[pl.INT64],
    mesh_win_ctx: pl.Scalar[pl.INT64], mesh_sig_ctx: pl.Scalar[pl.INT64],
    rank: pl.Scalar[pl.INT32], replay_drafts: pl.Scalar[pl.INT32], banks: pl.Scalar[pl.INT32],
    table_pages: pl.Scalar[pl.INT32], eos_token_id: pl.Scalar[pl.INT32],
):
    """Project the target, gather tapped rows, prepare context KV and commit accepted tokens."""
    ...


@pl.jit.inline(auto_scope=False)
def lm_head_target_tap_tp8(
    weight: pl.Tensor, norm: pl.Tensor, widths: pl.Tensor, slots: pl.Tensor, generations: pl.Tensor,
    residual: pl.Tensor, partial: pl.Tensor, hc_mix: pl.Tensor,
    mesh_window: pld.DistributedTensor, mesh_signal: pld.DistributedTensor,
    taps: pl.Tensor, main_w: pl.Tensor, main_s: pl.Tensor, main_norm: pl.Tensor, wkv: pl.Tensor, skv: pl.Tensor,
    tokens: pl.Tensor, meta: pl.Tensor, x_hc: pl.Tensor, winners: pld.DistributedTensor,
    logits: pld.DistributedTensor, signal: pld.DistributedTensor,
    decisions: pl.Tensor, context: pl.Tensor, accepted_ids: pl.Tensor, accepted_counts: pl.Tensor,
    sampled: pl.Tensor, last: pl.Tensor, anchors: pl.Tensor, positions: pl.Tensor,
    embedding: pl.Tensor, table_pages: pl.Scalar[pl.INT32], rank: pl.Scalar[pl.INT32], replay_drafts: pl.Scalar[pl.INT32], banks: pl.Scalar[pl.INT32],
):
    """Use ten short vocabulary owners for one TP8 slice of the replicated context projection."""
    workspace = pl.create_tensor([LM_HEAD_WORKSPACE_BYTES], dtype=pl.UINT8)
    win, sig = mesh_local_buffers(winners, signal)
    log = _lm_local_buffer(logits)
    mw, ms = mesh_local_buffers(mesh_window, mesh_signal)
    wc = pld.get_comm_ctx(winners)
    lc = pld.get_comm_ctx(logits)
    sc = pld.get_comm_ctx(signal)
    mwc = pld.get_comm_ctx(mesh_window)
    msc = pld.get_comm_ctx(mesh_signal)
    with pl.spmd(32, name_hint="target_with_tap", sync_start=True, allow_early_resolve=True) as done:
        _mega_lm_head_project_tp8(
            weight, norm, widths, slots, generations, residual, partial, hc_mix,
            taps, main_w, main_s, main_norm, wkv, skv, embedding, mw, ms, tokens, meta, x_hc, win, log, sig,
            decisions, workspace, context, accepted_ids, accepted_counts, sampled, last, anchors, positions,
            wc, lc, sc, mwc, msc, rank, replay_drafts, banks, table_pages, pl.cast(EOS_TOKEN_ID, pl.INT32),
        )
    return done


@pl.jit.extern(
    core_type="mixed",
    aic_source=_LM_HEAD_SOURCE,
    aiv_source=_LM_HEAD_SOURCE,
    include_dirs=(pto_isa_include_dir(), _LM_HEAD_KERNELS_DIR, DSPARK_INCLUDE_DIR),
    dual_aiv_dispatch=True,
)
def _mega_lm_head_project_basic_tp8(
    selected: pl.Tensor,
    weight: pl.Tensor,
    pre_mix: pl.Tensor,
    norm_weight: pl.Tensor,
    active_widths: pl.Tensor,
    slot_ids: pl.Tensor,
    generations: pl.Tensor,
    state_tokens: pl.Tensor,
    state_meta: pl.Tensor,
    mesh_residual: pl.Tensor,
    mesh_partial: pl.Tensor,
    mesh_hc_mix: pl.Tensor,
    mesh_window: pl.Tensor,
    mesh_signal: pl.Tensor,
    x_hc: pl.InOut[pl.Tensor],
    winners_window: pl.InOut[pl.Tensor],
    logits_window: pl.InOut[pl.Tensor],
    signal: pl.InOut[pl.Tensor],
    shard: pl.Out[pl.Tensor],
    collapsed_out: pl.Out[pl.Tensor],
    decisions: pl.Out[pl.Tensor],
    workspace: pl.Out[pl.Tensor],
    win_ctx: pl.Scalar[pl.INT64],
    logits_ctx: pl.Scalar[pl.INT64],
    sig_ctx: pl.Scalar[pl.INT64],
    mesh_win_ctx: pl.Scalar[pl.INT64],
    mesh_sig_ctx: pl.Scalar[pl.INT64],
    rank: pl.Scalar[pl.INT32],
    mesh_epoch: pl.Scalar[pl.INT32],
    mode: pl.Scalar[pl.INT32],
):
    """Project TP8 vocabulary shard with optional fused mesh, HC head norm, argmax, exchange, and verify."""
    ...


@pl.jit.inline
def _lm_project_tile(
    selected: pl.Tensor, weight: pl.Tensor[[D, VOCAB_PER_TP], pl.BF16, pl.NZ],
    col: pl.Scalar[pl.INDEX], width: pl.constexpr,
):
    """Project one contiguous panel of the local NZ weight shard."""
    acc = pl.create_tile([T_PAD, width], dtype=pl.FP32, target_memory=pl.Mem.Acc)
    for k in pl.pipeline(0, D, K_TILE, stage=2):
        a = pl.load(selected, [0, k], [T_PAD, K_TILE], target_memory=pl.Mem.Mat)
        b = pl.load(weight, [k, col], [K_TILE, width], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
        acc = pl.tile.matmul_acc(acc, a, b, init_cond=k == 0)
    return acc


@pl.jit.inline(auto_scope=False)
def _lm_head_project_into(
    selected: pl.Tensor,
    weight: pl.Tensor[[D, VOCAB_PER_TP], pl.BF16, pl.NZ],
    shard: pl.Tensor,
    offset: pl.Scalar[pl.INDEX],
):
    project_workers = pl.min(32, pl.system.available_cluster_count())
    with pl.spmd(project_workers, name_hint="lm_head_project", allow_early_resolve=True) as proj_done:
        worker = pl.tile.get_block_idx()
        for tile in pl.range(worker, LAST_TILE, pl.tile.get_block_num()):
            col = tile * PROJECT_TILE
            acc = _lm_project_tile(selected, weight, col, PROJECT_TILE)
            pl.store(acc, [0, offset + col], shard)
        if worker == LAST_TILE % pl.tile.get_block_num():
            start = LAST_TILE * PROJECT_TILE
            tail = _lm_project_tile(selected, weight, start, LAST_WIDTH)
            pl.store(tail, [0, offset + start], shard)
    return shard, proj_done


@pl.jit.inline
def lm_head_project(hidden: pl.Tensor, weight: pl.Tensor[[D, VOCAB_PER_TP], pl.BF16, pl.NZ],
                    indices: pl.Tensor, shard: pl.Tensor, offset: pl.Scalar[pl.INDEX]):
    selected = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
    for row in pl.spmd(T_PAD, name_hint="lm_head_select"):
        source = pl.read(indices, [row])
        value = pl.tile.full([1, D], dtype=pl.BF16, value=0.0)
        if source >= 0 and source < pl.tensor.dim(hidden, 0):
            value = pl.load(hidden, [source, 0], [1, D])
        pl.store(value, [row, 0], selected)
    shard, _ = _lm_head_project_into(selected, weight, shard, offset)
    return shard


@pl.jit.inline(auto_scope=False)
def lm_head_project_direct(
    selected: pl.Tensor,
    weight: pl.Tensor[[D, VOCAB_PER_TP], pl.BF16, pl.NZ],
):
    """Project normalized rows already padded to T_PAD and return the completion task."""
    shard = pl.create_tensor([T_PAD, VOCAB_PER_TP], dtype=pl.BF16)
    if MEGA_LM_HEAD_TP8:
        project_workers = pl.min(32, pl.system.available_cluster_count())
        dummy_bf = pl.create_tensor([1], dtype=pl.BF16)
        dummy_f32 = pl.create_tensor([1], dtype=pl.FP32)
        dummy_i32 = pl.create_tensor([1], dtype=pl.INT32)
        dummy_xhc = pl.create_tensor([1], dtype=pl.FP32)
        dummy_win = pl.create_tensor([1], dtype=pl.INT32)
        dummy_logits = pl.create_tensor([1], dtype=pl.BF16)
        dummy_sig = pl.create_tensor([1], dtype=pl.INT32)
        dummy_col = pl.create_tensor([1], dtype=pl.BF16)
        dummy_dec = pl.create_tensor([1], dtype=pl.INT32)
        dummy_ws = pl.create_tensor([1], dtype=pl.UINT8)
        zero64 = pl.cast(0, pl.INT64)
        zero32 = pl.cast(0, pl.INT32)
        with pl.spmd(project_workers, name_hint="lm_head_project", allow_early_resolve=True) as proj_done:
            _mega_lm_head_project_basic_tp8(
                selected, weight,
                dummy_f32, dummy_bf,
                dummy_i32, dummy_i32, dummy_i32, dummy_i32, dummy_i32,
                dummy_f32, dummy_bf, dummy_f32, dummy_bf, dummy_i32,
                dummy_xhc, dummy_win, dummy_logits, dummy_sig,
                shard, dummy_col, dummy_dec, dummy_ws,
                zero64, zero64, zero64, zero64, zero64, zero32, zero32, zero32,
            )
    else:
        shard, proj_done = _lm_head_project_into(selected, weight, shard, pl.cast(0, pl.INDEX))
    return shard, proj_done


@pl.jit.inline(auto_scope=False)
def _launch_lm_head_tp8(
    name_hint: pl.constexpr,
    selected: pl.Tensor, weight: pl.Tensor, pre_mix: pl.Tensor, norm_weight: pl.Tensor,
    active_widths: pl.Tensor, slot_ids: pl.Tensor, generations: pl.Tensor,
    state_tokens: pl.Tensor, state_meta: pl.Tensor,
    x_hc: pl.Tensor, win_buf: pl.Tensor, logits_buf: pl.Tensor, sig_buf: pl.Tensor,
    shard: pl.Tensor, collapsed_out: pl.Tensor, decisions: pl.Tensor, workspace: pl.Tensor,
    winners_window: pld.DistributedTensor, logits_window: pld.DistributedTensor, signal: pld.DistributedTensor,
    has_target_comm: pl.constexpr,
    rank: pl.Scalar[pl.INT32], base_mode: pl.constexpr,
    fuse_mesh: pl.constexpr,
    mesh_residual: pl.Tensor, mesh_partial: pl.Tensor, mesh_hc_mix: pl.Tensor,
    mesh_window: pld.DistributedTensor, mesh_signal: pld.DistributedTensor,
    mesh_epoch: pl.Scalar[pl.INT32] = 0,
):
    mw_buf, ms_buf = mesh_local_buffers(mesh_window, mesh_signal)
    if has_target_comm:
        win_ctx = pld.get_comm_ctx(winners_window)
        logits_ctx = pld.get_comm_ctx(logits_window)
        sig_ctx = pld.get_comm_ctx(signal)
    else:
        win_ctx = pl.cast(0, pl.INT64)
        logits_ctx = pl.cast(0, pl.INT64)
        sig_ctx = pl.cast(0, pl.INT64)
    if fuse_mesh:
        mw_ctx = pld.get_comm_ctx(mesh_window)
        ms_ctx = pld.get_comm_ctx(mesh_signal)
        with pl.spmd(32, name_hint=name_hint, sync_start=True, allow_early_resolve=True) as done:
            _mega_lm_head_project_basic_tp8(
                selected, weight, pre_mix, norm_weight,
                active_widths, slot_ids, generations, state_tokens, state_meta,
                mesh_residual, mesh_partial, mesh_hc_mix, mw_buf, ms_buf,
                x_hc, win_buf, logits_buf, sig_buf, shard, collapsed_out, decisions, workspace,
                win_ctx, logits_ctx, sig_ctx, mw_ctx, ms_ctx,
                rank, pl.cast(mesh_epoch, pl.INT32), pl.cast(base_mode + 2, pl.INT32),
            )
    else:
        d_f32 = pl.create_tensor([1], dtype=pl.FP32)
        d_bf = pl.create_tensor([1], dtype=pl.BF16)
        d_i32 = pl.create_tensor([1], dtype=pl.INT32)
        z64 = pl.cast(0, pl.INT64)
        with pl.spmd(32, name_hint=name_hint, sync_start=True, allow_early_resolve=True) as done:
            _mega_lm_head_project_basic_tp8(
                selected, weight, pre_mix, norm_weight,
                active_widths, slot_ids, generations, state_tokens, state_meta,
                d_f32, d_bf, d_f32, d_bf, d_i32,
                x_hc, win_buf, logits_buf, sig_buf, shard, collapsed_out, decisions, workspace,
                win_ctx, logits_ctx, sig_ctx, z64, z64,
                rank, pl.cast(0, pl.INT32), pl.cast(base_mode, pl.INT32),
            )
    return done


@pl.jit.inline(auto_scope=False)
def lm_head_target_greedy_tp8(
    x_hc: pl.Tensor, pre_mix: pl.Tensor, norm_weight: pl.Tensor,
    weight: pl.Tensor[[D, VOCAB_PER_TP], pl.BF16, pl.NZ],
    active_widths: pl.Tensor, slot_ids: pl.Tensor, generations: pl.Tensor,
    state_tokens: pl.Tensor, state_meta: pl.Tensor,
    winners_window: pld.DistributedTensor, logits_window: pld.DistributedTensor,
    signal: pld.DistributedTensor, decisions: pl.Tensor, rank: pl.Scalar[pl.INT32],
    fuse_mesh: pl.constexpr = False,
    mesh_residual: pl.Tensor = None, mesh_partial: pl.Tensor = None, mesh_hc_mix: pl.Tensor = None,
    mesh_window: pld.DistributedTensor = None, mesh_signal: pld.DistributedTensor = None,
    mesh_epoch: pl.Scalar[pl.INT32] = 0,
):
    """Fuse optional L39 mesh, target hc_head_norm, LM head projection, argmax, exchange, and greedy verify."""
    shard = pl.create_tensor([T_PAD, VOCAB_PER_TP], dtype=pl.BF16)
    workspace = pl.create_tensor([LM_HEAD_WORKSPACE_BYTES], dtype=pl.UINT8)
    dummy_sel = pl.create_tensor([1], dtype=pl.BF16)
    dummy_col = pl.create_tensor([1], dtype=pl.BF16)
    win_buf, sig_buf = mesh_local_buffers(winners_window, signal)
    logits_buf = _lm_local_buffer(logits_window)
    return _launch_lm_head_tp8(
        "mega_lm_head_target_greedy",
        dummy_sel, weight, pre_mix, norm_weight,
        active_widths, slot_ids, generations, state_tokens, state_meta,
        x_hc, win_buf, logits_buf, sig_buf, shard, dummy_col, decisions, workspace,
        winners_window, logits_window, signal, True,
        rank, 1, fuse_mesh, mesh_residual, mesh_partial, mesh_hc_mix, mesh_window, mesh_signal, mesh_epoch,
    )


@pl.jit.inline(auto_scope=False)
def lm_head_draft_fused_tp8(
    x_hc: pl.Tensor, pre_mix: pl.Tensor, norm_weight: pl.Tensor,
    weight: pl.Tensor[[D, VOCAB_PER_TP], pl.BF16, pl.NZ],
    collapsed_out: pl.Tensor,
    fuse_mesh: pl.constexpr = False,
    mesh_residual: pl.Tensor = None, mesh_partial: pl.Tensor = None, mesh_hc_mix: pl.Tensor = None,
    mesh_window: pld.DistributedTensor = None, mesh_signal: pld.DistributedTensor = None,
    rank: pl.Scalar[pl.INT32] = 0, mesh_epoch: pl.Scalar[pl.INT32] = 0,
):
    """Fuse optional Draft-L2 mesh, draft hc_head_norm_store, and LM head projection."""
    shard = pl.create_tensor([T_PAD, VOCAB_PER_TP], dtype=pl.BF16)
    workspace = pl.create_tensor([LM_HEAD_WORKSPACE_BYTES], dtype=pl.UINT8)
    d_sel = pl.create_tensor([1], dtype=pl.BF16)
    d_i32 = pl.create_tensor([1], dtype=pl.INT32)
    d_win = pl.create_tensor([1], dtype=pl.INT32)
    d_log = pl.create_tensor([1], dtype=pl.BF16)
    d_sig = pl.create_tensor([1], dtype=pl.INT32)
    d_dec = pl.create_tensor([1], dtype=pl.INT32)
    if fuse_mesh:
        d_xhc = pl.create_tensor([1], dtype=pl.FP32)
        done = _launch_lm_head_tp8(
            "mega_lm_head_draft_fused",
            d_sel, weight, pre_mix, norm_weight, d_i32, d_i32, d_i32, d_i32, d_i32,
            d_xhc, d_win, d_log, d_sig, shard, collapsed_out, d_dec, workspace,
            mesh_window, mesh_window, mesh_signal, False, rank, 2, True,
            mesh_residual, mesh_partial, mesh_hc_mix, mesh_window, mesh_signal, mesh_epoch,
        )
    else:
        done = _launch_lm_head_tp8(
            "mega_lm_head_draft_fused",
            d_sel, weight, pre_mix, norm_weight, d_i32, d_i32, d_i32, d_i32, d_i32,
            x_hc, d_win, d_log, d_sig, shard, collapsed_out, d_dec, workspace,
            mesh_window, mesh_window, mesh_signal, False, pl.cast(0, pl.INT32), 2, False,
            mesh_residual, mesh_partial, mesh_hc_mix, mesh_window, mesh_signal, mesh_epoch,
        )
    return shard, done


@pl.jit.inline(auto_scope=False)
def lm_head_markov_fused_tp8(
    x_hc: pl.Tensor,
    pre_mix: pl.Tensor,
    norm_weight: pl.Tensor,
    weight: pl.Tensor[[D, VOCAB_PER_TP], pl.BF16, pl.NZ],
    anchor_ids: pl.Tensor,
    markov_w1: pl.Tensor,
    markov_w2: pl.Tensor,
    confidence_weight: pl.Tensor,
    temperatures: pl.Tensor,
    top_ks: pl.Tensor,
    top_ps: pl.Tensor,
    slot_ids: pl.Tensor,
    generations: pl.Tensor,
    mesh_residual: pl.Tensor,
    mesh_partial: pl.Tensor,
    mesh_hc_mix: pl.Tensor,
    head_hidden: pl.Tensor,
    markov_logits_window: pld.DistributedTensor,
    markov_logits_done: pld.DistributedTensor,
    state_tokens: pl.Tensor,
    state_meta: pl.Tensor,
    mesh_signal: pld.DistributedTensor,
    engram_signal: pld.DistributedTensor,
    target_signal: pld.DistributedTensor,
    mesh_window: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32],
    draft_ids_out: pl.Tensor,
    confidences_out: pl.Tensor,
    committed_out: pl.Tensor,
    direct_final: pl.constexpr = 0,
):
    """Fuse Draft LM Head mode 4 with greedy Markov publication."""
    mesh_window_buf, mesh_signal_buf = mesh_local_buffers(mesh_window, mesh_signal)
    markov_window_buf, markov_done_buf = mesh_local_buffers(markov_logits_window, markov_logits_done)
    engram_signal_buf = _lm_local_buffer(engram_signal)
    target_signal_buf = _lm_local_buffer(target_signal)
    markov_window_ctx = pld.get_comm_ctx(markov_logits_window)
    markov_done_ctx = pld.get_comm_ctx(markov_logits_done)
    mesh_window_ctx = pld.get_comm_ctx(mesh_window)
    mesh_signal_ctx = pld.get_comm_ctx(mesh_signal)
    base_shard = pl.create_tensor([T_PAD, VOCAB_PER_TP], dtype=pl.BF16)
    workspace = pl.create_tensor([LM_HEAD_WORKSPACE_BYTES], dtype=pl.UINT8)
    draft_ids = draft_ids_out
    confidences = confidences_out
    committed = committed_out
    handled = pl.create_tensor([8], dtype=pl.INT32)
    with pl.spmd(32, name_hint="mega_lm_markov_fused_tp8", sync_start=True, allow_early_resolve=True):
        _mega_lm_markov_fused_tp8(
            x_hc, pre_mix, norm_weight, weight, anchor_ids,
            markov_w1, markov_w2, confidence_weight, temperatures, top_ks, top_ps,
            slot_ids, generations, mesh_residual, mesh_partial, mesh_hc_mix, head_hidden,
            markov_window_buf, markov_done_buf, state_tokens, state_meta,
            mesh_signal_buf, engram_signal_buf, target_signal_buf, mesh_window_buf,
            workspace, base_shard, draft_ids, confidences, committed, handled,
            rank, mesh_window_ctx, mesh_signal_ctx, markov_window_ctx, markov_done_ctx, pl.cast(direct_final, pl.INT32),
        )
    return base_shard, draft_ids, confidences, committed


@pl.jit.inline
def _lm_exchange_tp8_body(
    shard: pl.Tensor,
    logits: pl.Tensor,
    window: pld.DistributedTensor,
    signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32],
    rows: pl.constexpr,
):
    # Publish one BF16 row per sender and gather eight strips per rank.
    worker = pl.tile.get_block_idx()
    if worker < TP_SIZE * rows:
        target = worker // rows
        row = worker % rows
        pld.tensor.put(dst=window, peer=target, src=shard, dst_offsets=[row, rank * VOCAB_PER_TP],
                       src_offsets=[row, 0], shape=[1, VOCAB_PER_TP], chunk_rows=1, chunk_cols=VOCAB_PER_TP)
        pld.system.notify(target=signal, peer=target, offsets=[rank, 0], value=1, op=pld.NotifyOp.AtomicAdd)
    owner = worker // 8
    strip = worker % 8
    pld.system.wait(signal=signal, offsets=[owner, 0], expected=rows, cmp=pld.WaitCmp.Ge)
    col = owner * VOCAB_PER_TP + strip * 2048
    if strip < 7:
        data = pl.load(window, [0, col], [rows, 2048])
        pl.store(pl.cast(data, pl.FP32), [0, col], logits)
    else:
        tail_data = pl.load(window, [0, col], [rows, TP8_EXCHANGE_TAIL])
        pl.store(pl.cast(tail_data, pl.FP32), [0, col], logits)
    return logits


@pl.jit.inline
def lm_head(
    hidden: pl.Tensor,
    weight: pl.Tensor[[D, VOCAB_PER_TP], pl.BF16, pl.NZ],
    indices: pl.Tensor,
    logits: pl.Tensor,
    window: pld.DistributedTensor,
    signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32],
    rows: pl.constexpr,
):
    shard = pl.create_tensor([T_PAD, VOCAB_PER_TP], dtype=pl.BF16)
    lm_head_project(hidden, weight, indices, shard, pl.cast(0, pl.INDEX))
    return gather_logits(shard, logits, window, signal, rank, rows)


@pl.jit.inline
def gather_logits(
    shard: pl.Tensor, logits: pl.Tensor, window: pld.DistributedTensor,
    signal: pld.DistributedTensor, rank: pl.Scalar[pl.INT32], rows: pl.constexpr,
):
    gather_workers = pl.min(64, pl.system.available_aiv_count())
    if rows < T_PAD and TP_SIZE == 8 and pl.system.available_aiv_count() >= 64:
        with pl.spmd(64, name_hint="lm_exchange", sync_start=True):
            _lm_exchange_tp8_body(shard, logits, window, signal, rank, rows)
    else:
        with pl.spmd(TP_SIZE, name_hint="lm_head_publish") as published:
            peer = pl.tile.get_block_idx()
            pld.tensor.put(dst=window, peer=peer, src=shard, dst_offsets=[0, rank * VOCAB_PER_TP],
                           src_offsets=[0, 0], shape=[T_PAD, VOCAB_PER_TP], chunk_rows=T_PAD, chunk_cols=PUBLISH_TILE)
            pld.system.notify(target=signal, peer=peer, offsets=[rank, 0], value=1, op=pld.NotifyOp.AtomicAdd)
        for worker in pl.spmd(gather_workers, name_hint="lm_head_gather", deps=[published]):
            for owner in pl.range(TP_SIZE):
                pld.system.wait(signal=signal, offsets=[owner, 0], expected=1, cmp=pld.WaitCmp.Ge)
                for tile in pl.range(worker, VOCAB_PER_TP // VOCAB_TILE, gather_workers):
                    col = owner * VOCAB_PER_TP + tile * VOCAB_TILE
                    gathered = pl.load(window, [0, col], [T_PAD, VOCAB_TILE])
                    pl.store(pl.cast(gathered, pl.FP32), [0, col], logits)
    return logits


@pl.jit.incore(level=pl.Level.AIV)
def _lm_head_panel_winners(shard: pl.Tensor, rank: pl.Scalar[pl.INT32], panels: pl.Out[pl.Tensor]):
    worker = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    count = pl.tensor.dim(panels, 0)
    for panel in pl.range(worker, count, workers):
        row = panel // ARGMAX_SHARDS
        col = panel % ARGMAX_SHARDS * ARGMAX_PANEL
        valid = pl.min(ARGMAX_PANEL, VOCAB_PER_TP - col)
        bf16 = pl.load(shard, [row, col], [1, ARGMAX_PANEL], valid_shape=[1, valid])
        logits = pl.tile.cast(pl.tile.set_validshape(bf16, 1, ARGMAX_PANEL), pl.FP32)
        first = rank * VOCAB_PER_TP
        winner = vocab_panel_winner(logits, ARGMAX_PANEL, first + col, first, first + VOCAB_PER_TP)
        pl.store(winner, [panel, 0], panels)
    return panels


@pl.jit.inline(auto_scope=False)
def lm_head_greedy(
    shard: pl.Tensor, window: pld.DistributedTensor, signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], rows: pl.constexpr, winners: pl.Tensor,
):
    panels = pl.create_tensor([rows * ARGMAX_SHARDS, WINNER_WORDS], dtype=pl.INT32)
    workers = pl.min(rows * ARGMAX_SHARDS, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="lm_head_vocab_argmax"):
        panels = _lm_head_panel_winners(shard, rank, panels)
    local = pl.create_tensor([rows, WINNER_WORDS], dtype=pl.INT32)
    for row in pl.spmd(rows, name_hint="lm_head_rank_argmax"):
        records = pl.load(panels, [row * ARGMAX_SHARDS, 0], [ARGMAX_SHARDS, WINNER_WORDS])
        best = fold_winner_records(records, ARGMAX_SHARDS, ARGMAX_SHARDS)
        pl.store(best, [row, 0], local)
    return exchange_winners(local, window, signal, rank, 0, rows, winners)


@pl.jit.inline
def publish_first_logit(shard: pl.Tensor, window: pld.DistributedTensor, rank: pl.Scalar[pl.INT32]):
    # The replay reader retains the first target row in the BF16 logits window.
    for peer in pl.spmd(TP_SIZE, name_hint="lm_head_publish_first_logit"):
        pld.tensor.put(dst=window, peer=peer, src=shard, dst_offsets=[0, rank * VOCAB_PER_TP],
                       src_offsets=[0, 0], shape=[1, VOCAB_PER_TP], chunk_rows=1, chunk_cols=PUBLISH_TILE)
    return window


@pl.jit.inline
def _clear_decode_signals_body(
    committed: pl.Tensor,
    mesh_signal: pld.DistributedTensor,
    engram_signal: pld.DistributedTensor,
    target: pld.DistributedTensor,
    draft: pld.DistributedTensor,
):
    anchor = pl.read(committed, [0])
    for counter in pl.range(MESH_SIGNAL_ROWS):
        pl.write(mesh_signal, [counter, 0], pl.cast(0, pl.INT32))
    for peer in pl.range(TP_SIZE):
        pl.write(engram_signal, [peer, 0], pl.cast(0, pl.INT32))
        pl.write(target, [peer, 0], pl.cast(0, pl.INT32))
    for slot in pl.range(DSPARK_QUERY_WIDTH * TP_SIZE):
        pl.write(draft, [slot, 0], pl.cast(0, pl.INT32))
    pl.write(committed, [0], anchor)


@pl.jit.inline
def clear_decode_signals(
    committed: pl.Tensor,
    mesh_signal: pld.DistributedTensor,
    engram_signal: pld.DistributedTensor,
    target: pld.DistributedTensor,
    draft: pld.DistributedTensor,
):
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="clear_decode_signals"):
        _clear_decode_signals_body(committed, mesh_signal, engram_signal, target, draft)
    return committed


@pl.jit.inline(auto_scope=False)
def clear_decode_signals_guarded(
    committed: pl.Tensor,
    mesh_signal: pld.DistributedTensor,
    engram_signal: pld.DistributedTensor,
    target: pld.DistributedTensor,
    draft: pld.DistributedTensor,
    handled: pl.Tensor[[8], pl.INT32],
    guard_task: pl.Scalar[pl.TASK_ID],
):
    with pl.spmd(1, name_hint="clear_decode_signals", predicate=(handled[0] == 0), deps=[guard_task]):
        _core = pl.tile.get_block_idx()
        _clear_decode_signals_body(committed, mesh_signal, engram_signal, target, draft)
    return committed


@pl.jit
def logits_rank(
    hidden: pl.Tensor[[T_PAD, D], pl.BF16],
    weight: pl.Tensor[[D, VOCAB_PER_TP], pl.BF16],
    indices: pl.Tensor[[T_PAD], pl.INT32],
    embedding: pl.Tensor[[T_PAD, MARKOV_RANK], pl.BF16],
    w2: pl.Tensor[[VOCAB, MARKOV_RANK], pl.BF16],
    window: pld.DistributedTensor,
    signal: pld.DistributedTensor,
    target_window: pld.DistributedTensor,
    target_signal: pld.DistributedTensor,
    draft_window: pld.DistributedTensor,
    draft_signal: pld.DistributedTensor,
    winner_window: pld.DistributedTensor,
    winner_signal: pld.DistributedTensor,
    target: pl.Out[pl.Tensor[[T_PAD, VOCAB], pl.FP32]],
    draft: pl.Out[pl.Tensor[[T_PAD, VOCAB], pl.FP32]],
    logits: pl.Out[pl.Tensor[[T_PAD, VOCAB], pl.FP32]],
    scores: pl.Out[pl.Tensor[[T_PAD, VOCAB], pl.FP32]],
    winners: pl.Out[pl.Tensor[[VALIDATION_ROWS, WINNER_WORDS], pl.INT32]],
    rank: pl.Scalar[pl.INT32],
):
    if HAS_OUTER_CALENDAR_HASH:
        pl.system.set_outer_calendar_hash(0)
    local: pl.Tensor[[D, VOCAB_PER_TP], pl.BF16, pl.NZ] = weight[:, :]
    lm_head(hidden, local, indices, target, target_window, target_signal, rank, 6)
    lm_head(hidden, local, indices, draft, draft_window, draft_signal, rank, 5)
    shard = pl.create_tensor([T_PAD, VOCAB_PER_TP], dtype=pl.BF16)
    lm_head_project(hidden, local, indices, shard, pl.cast(0, pl.INDEX))
    gather_logits(shard, logits, window, signal, rank, T_PAD)
    lm_head_greedy(shard, winner_window, winner_signal, rank, VALIDATION_ROWS, winners)
    with pl.spmd(pl.system.available_cluster_count(), name_hint="markov_proposal_scores", sync_start=True):
        scores = _markov_scores(logits, embedding, w2, scores, pl.cast(0, pl.INDEX))
    anchor = pl.reshape(scores, [T_PAD * VOCAB])
    clear_mesh_signals(anchor, signal, TP_SIZE)
    clear_mesh_signals(pl.reshape(target, [T_PAD * VOCAB]), target_signal, TP_SIZE)
    clear_mesh_signals(pl.reshape(draft, [T_PAD * VOCAB]), draft_signal, TP_SIZE)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="clear_winner_signals"):
        winner = pl.read(winners, [0, 1])
        for peer in pl.range(TP_SIZE):
            pl.write(winner_signal, [peer, 0], pl.cast(0, pl.INT32))
        pl.write(winners, [0, 1], winner)
    return target, draft, logits, scores, winners


@pl.jit.host
def logits_test(
    hidden: pl.Tensor[[T_PAD, D], pl.BF16],
    weight: pl.Tensor[[TP_SIZE, D, VOCAB_PER_TP], pl.BF16],
    indices: pl.Tensor[[T_PAD], pl.INT32],
    embedding: pl.Tensor[[T_PAD, MARKOV_RANK], pl.BF16],
    w2: pl.Tensor[[VOCAB, MARKOV_RANK], pl.BF16],
    target: pl.Out[pl.Tensor[[TP_SIZE, T_PAD, VOCAB], pl.FP32]],
    draft: pl.Out[pl.Tensor[[TP_SIZE, T_PAD, VOCAB], pl.FP32]],
    logits: pl.Out[pl.Tensor[[TP_SIZE, T_PAD, VOCAB], pl.FP32]],
    scores: pl.Out[pl.Tensor[[TP_SIZE, T_PAD, VOCAB], pl.FP32]],
    winners: pl.Out[pl.Tensor[[TP_SIZE, VALIDATION_ROWS, WINNER_WORDS], pl.INT32]],
):
    target_buf = pld.alloc_window_buffer([T_PAD, VOCAB], dtype=pl.BF16)
    target_done = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    draft_buf = pld.alloc_window_buffer([T_PAD, VOCAB], dtype=pl.BF16)
    draft_done = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    buffer = pld.alloc_window_buffer([T_PAD, VOCAB], dtype=pl.BF16)
    done = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    compact = pld.alloc_window_buffer([TP_SIZE * VALIDATION_ROWS, WINNER_WORDS], dtype=pl.INT32)
    compact_done = pld.alloc_window_buffer([TP_SIZE, 1], dtype=pl.INT32)
    for rank in pl.range(TP_SIZE):
        window = pld.window(buffer, [T_PAD, VOCAB], dtype=pl.BF16)
        signal = pld.window(done, [TP_SIZE, 1], dtype=pl.INT32)
        target_window = pld.window(target_buf, [T_PAD, VOCAB], dtype=pl.BF16)
        target_signal = pld.window(target_done, [TP_SIZE, 1], dtype=pl.INT32)
        draft_window = pld.window(draft_buf, [T_PAD, VOCAB], dtype=pl.BF16)
        draft_signal = pld.window(draft_done, [TP_SIZE, 1], dtype=pl.INT32)
        winner_window = pld.window(compact, [TP_SIZE * VALIDATION_ROWS, WINNER_WORDS], dtype=pl.INT32)
        winner_signal = pld.window(compact_done, [TP_SIZE, 1], dtype=pl.INT32)
        logits_rank(
            hidden, weight[rank], indices, embedding, w2,
            window, signal, target_window, target_signal, draft_window, draft_signal, winner_window, winner_signal,
            target[rank], draft[rank], logits[rank], scores[rank], winners[rank], rank, device=rank,
        )


def golden_logits(tensors):
    import torch

    ids = tensors["indices"].long()
    selected = tensors["hidden"][ids.clamp_min(0)].float()
    selected[ids < 0] = 0
    shards = []
    for packed in tensors["weight"]:
        nz = packed.view(VOCAB_PER_TP // 16, D // 16, 16, 16)
        weight = nz.movedim(0, 2).reshape(D, VOCAB_PER_TP)
        shards.append((selected @ weight.float()).bfloat16().float())
    logits = torch.cat(shards, dim=1)
    tensors["target"][:, :6] = logits[:6]
    tensors["draft"][:, :5] = logits[:5]
    tensors["logits"][:] = logits
    tensors["scores"][:] = logits + tensors["embedding"].float() @ tensors["w2"].float().T
    values, ids = logits[:VALIDATION_ROWS].max(dim=-1)
    tensors["winners"].zero_()
    tensors["winners"][..., 0] = values.contiguous().view(torch.int32)
    tensors["winners"][..., 1] = ids.to(torch.int32)


def logits_specs():
    import torch

    from .quant import pack_bf16_nz
    from .validation import operator_specs

    def values(*shape):
        return torch.randint(-3, 4, shape, dtype=torch.int8).bfloat16() / 8

    indices = torch.arange(T_PAD, dtype=torch.int32)
    indices[-1] = -1
    hidden = values(T_PAD, D)
    hidden[:VALIDATION_ROWS].zero_()
    hidden[torch.arange(VALIDATION_ROWS), torch.arange(VALIDATION_ROWS)] = 1

    def weights():
        shards = values(TP_SIZE, D, VOCAB_PER_TP)
        for owner in range(1, TP_SIZE):
            shards[owner - 1, owner - 1, -1] = 1
            shards[owner, owner - 1, 0] = 1
        shards[-1, VALIDATION_ROWS - 1, -1] = 1
        return pack_bf16_nz(shards)

    initial = dict(hidden=hidden, indices=indices, embedding=values(T_PAD, MARKOV_RANK),
                   w2=values(VOCAB, MARKOV_RANK), weight=weights)
    return operator_specs(logits_test, initial)


def validate():
    from .validation import run_operator

    def live_rows(rows):
        def compare(actual, expected, **kwargs):
            mismatches = (actual[..., :rows, :] != expected[..., :rows, :]).sum().item()
            return mismatches == 0, f"{mismatches} live logits differ"

        return compare

    run_operator(logits_test, logits_specs, golden_logits, rtol=0, atol=0,
                 compare_fn={"target": live_rows(6), "draft": live_rows(5)})


if __name__ == "__main__":
    validate()
