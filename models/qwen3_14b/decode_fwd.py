# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""Qwen3-14B decode with FP32 inter-layer carry and native PyPTO paged attention.

The projection, output projection, MLP, and dependency topology follow the main
implementation. The attention stage uses native PyPTO Phase 0 plus paged
attention. Its public ABI matches vLLM: Q/O are active TND and the flat paged
K/V buffers contain BSND bytes ordered as
``[page, token, kv_head, dim]``.

``decode_fwd`` accepts ANY public batch >= 1 while keeping the model pipeline
internally padded to 16 rows: a batch above that width runs as
ceil(batch / BATCH_PAD) consecutive row windows, each executing the full layer
stack and the LM head for its rows, with the token embedding and the sampling
shared across the whole batch. Windows are serialized while reusing the native
paged-attention scratch buffers, and weights are re-read per window, so throughput is flat
past 16 rows -- correctness scales, cost does not amortize. The inter-layer
residual remains FP32; BF16 conversion occurs only at the external chunk
boundaries and model-defined compute boundaries.
"""

import argparse
import os
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import NoReturn

import pypto.language as pl
import torch
from pypto import passes
from pypto.backend import BackendType, set_backend_type

from config import (
    QWEN3_14B_DIMS as D,
    QWEN3_14B_TILING as T,
    QWEN3_14B as M,
)  # vocab size for the fused decode_fwd LM head / logits
from paged_attention_pypto import (
    FFTS_WORKSPACE_ELEMENTS as PA_FFTS_WORKSPACE_ELEMENTS,
    STACK_TOKENS as PA_STACK_TOKENS,
    TRANSFER_ROWS as PA_TRANSFER_ROWS,
    paged_attention_pypto_swpipe,
)
from token_feedback import mirror_sampled_ids, mirror_sampled_ids_inline
from rms_lm_head import rms_lm_head_fp32  # LM head for the fused multi-layer decode_fwd

PA_SUPPORTED_PLATFORMS = ("a2a3", "a2a3sim")

KV_CACHE_ROWS_DYN = D.kv_cache_rows

BATCH_PAD = M.batch_pad  # padded pipeline width (M of every matmul)
BATCH_DYN = D.batch  # public batch; any batch >= 1 is processed in BATCH_PAD windows
NUM_HEADS = M.num_heads
NUM_KV_HEADS = M.num_kv_heads
HEAD_DIM = M.head_dim
HIDDEN = M.hidden
INTERMEDIATE = M.intermediate
KV_HIDDEN = M.kv_hidden
VOCAB = M.vocab
REAL_VOCAB = M.real_vocab
NUM_LAYERS = M.num_layers
SAMPLED_IDS_PAD = M.sampled_ids_pad
EPS = M.eps
HIDDEN_INV = M.hidden_inv
HEAD_DIM_INV = M.head_dim_inv
ATTN_SCALE = M.attn_scale
HALF_DIM = M.half_dim
Q_PER_KV = M.q_per_kv
Q_HEAD_BATCH = M.q_head_batch
Q_HEAD_PAD = M.q_head_pad

# ══════════════════════════════════════════════════════════════════════════════
# Functional config — model architecture + workload.
# ══════════════════════════════════════════════════════════════════════════════

# MAX_SEQ is env-overridable for the e2e generate harness: it sizes the standalone
# paged KV pool (CACHE_ROWS) and the RoPE tables, so a 512-token run can use a much
# smaller pool than the 4096 micro-benchmark default (less KV memory).
MAX_SEQ = int(os.environ.get("PTO2_MANUAL_MAX_SEQ", str(M.max_seq)))
USE_LAYER_GRAPH = False  # Set through configure_layer_graph before compilation.

# ── Derived shapes — recomputed from the above, don't edit ──

EMBED_HIDDEN_CHUNK = 256
SAMPLE_VOCAB_CHUNK = T.vocab_chunk
SAMPLE_CHUNK_PAD = T.vocab_chunk
SAMPLE_REDUCE_ROWS = 8  # Align FP32 column reductions to the A2/A3 32-byte requirement.
SAMPLE_NUM_VOCAB_CHUNKS = VOCAB // SAMPLE_VOCAB_CHUNK
SAMPLE_REAL_NUM_FULL_VOCAB_CHUNKS = REAL_VOCAB // SAMPLE_VOCAB_CHUNK
SAMPLE_REAL_VOCAB_TAIL = REAL_VOCAB % SAMPLE_VOCAB_CHUNK
SAMPLE_REAL_NUM_VOCAB_CHUNKS = SAMPLE_REAL_NUM_FULL_VOCAB_CHUNKS + (1 if SAMPLE_REAL_VOCAB_TAIL != 0 else 0)

assert HIDDEN % EMBED_HIDDEN_CHUNK == 0
assert VOCAB % SAMPLE_VOCAB_CHUNK == 0
assert SAMPLE_NUM_VOCAB_CHUNKS <= SAMPLE_CHUNK_PAD
assert REAL_VOCAB <= VOCAB

# Q_HEAD_PAD keeps the QK-norm reduction column 32-byte aligned. Only the
# Q_HEAD_BATCH real rows are stored into the compact TND query buffer.


# ══════════════════════════════════════════════════════════════════════════════
# Optimization config — per-stage tile sizes, K/N splits, inner-pipe widths.
# ══════════════════════════════════════════════════════════════════════════════

# ── Scope 1a · input RMSNorm ──
RMSNORM_K_CHUNK = 256
# x*gamma is pure elementwise along HIDDEN — split it across XG_BLOCKS SPMD
# vector blocks (grid-stride over the HIDDEN//RMSNORM_K_CHUNK = 20 chunks; each
# block writes disjoint columns, so no atomic). On the QKV critical path.
# 5 divides 20 evenly → 4 chunks/block (same as residual_rms_cast), which
# amortizes the stage=2 pipeline fill better than 8 blocks (only 2-3 chunks each).
XG_BLOCKS = 5

# Q/K/V split-K blocks atomically accumulate five FP32 contributions after seed.
TM = 16  # M tile = BATCH_PAD (OM = 1; M is not split)
TN = 256  # inner N sub-tile
TK = 256  # inner K chunk
QKV_N_TILE = 512  # outer N-tile width (one ON unit) = N_SUB inner TN subtiles
N_SUB = QKV_N_TILE // TN  # 2 inner N-subtiles per outer N-tile
Q_ON = HIDDEN // QKV_N_TILE  # 10 outer N-tiles (Q)
KV_ON = KV_HIDDEN // QKV_N_TILE  # 2 outer N-tiles (K, V)
QKV_OK = 5  # split-K slices  # 5 -> QKV_K_SLICE=1024 = normed slab (1:1 partial-Q)
QKV_K_SLICE = HIDDEN // QKV_OK  # 1280 K per split
QKV_K_CHUNKS = QKV_K_SLICE // TK  # 5 inner TK chunks per split

# ── Scope 2 · native PyPTO paged attention ──
SEQ_TILE = T.seq_tile
BLOCK_SIZE = T.block_size
assert SEQ_TILE == BLOCK_SIZE
DECODE_MAX_BLOCKS_PER_SEQ = (MAX_SEQ + BLOCK_SIZE - 1) // BLOCK_SIZE
NUM_PAGES = BATCH_PAD * DECODE_MAX_BLOCKS_PER_SEQ
CACHE_ROWS = NUM_PAGES * NUM_KV_HEADS * BLOCK_SIZE

ROPE_CORES = 32
ROPE_ITEMS_PER_CORE = (NUM_KV_HEADS * BATCH_PAD) // ROPE_CORES
assert (NUM_KV_HEADS * BATCH_PAD) % ROPE_CORES == 0

# Q/K/V are SPMD dispatches, so each has one TASK_ID.  Rope depends on
# those scalar ids directly; per-tile copies would create duplicate edges.

# Fused QK-norm reduction alignment. The per-(KV head, batch) sum-of-squares emits a
# col-major [rows, 1] tile; ptoas requires its column byte size (rows * sizeof(FP32))
# to be 32B-aligned, i.e. rows a multiple of 8. Q already pads to Q_HEAD_PAD (16) rows;
# K's single real row is zero-padded to K_RED_ROWS for the reduction (then row 0 kept).
K_RED_ROWS = 8
assert (Q_HEAD_PAD * 4) % 32 == 0, "Q QK-norm reduction rows (Q_HEAD_PAD) must be 32B-aligned"
assert (K_RED_ROWS * 4) % 32 == 0, "K QK-norm reduction rows (K_RED_ROWS) must be 32B-aligned"

# ── Scope 3a · out_proj (FP32 split-K atomic accumulation) ──
K_SPLITS_OUT = 5
N_SPLITS_OUT = 10
OUT_INNER_TK = 64
OUT_TN = HIDDEN // N_SPLITS_OUT  # 512 output N per task
OUT_FULL_N_TILE = 256
OUT_TK = HIDDEN // K_SPLITS_OUT

# ── Scope 3b · residual + BF16 cast + RMS reduce ──
K_CHUNK = 256  # inner pipe width for residual_rms_cast and post_rms_reduce

# ── Scope 3b · MLP gate / up (split-K, atomic-add into per-batch FP32) ──
MLP_TN = 1024  # output N-tile per task (= silu task N-width = DOWN_TN)
GATE_N_TILE = 1024
K_SPLITS_MLP = 5
GATE_UP_K_TILE = 128
MLP_K_SLICE = HIDDEN // K_SPLITS_MLP  # 1024 K per task
MLP_ON = INTERMEDIATE // MLP_TN  # 17 output N-blocks (= silu task count)

# ── Scope 3b · silu (MLP_TN-wide tasks, inner pipe over MLP_OUT_CHUNK sub-tiles) ──
MLP_OUT_CHUNK = 256  # silu inner-pipe sub-tile width
SILU_INNER_CHUNKS = MLP_TN // MLP_OUT_CHUNK  # 4 sub-tiles per silu task

# ── Scope 3b · down (one FP32 contribution per SiLU tile) ──
DOWN_TN = 1024  # output N-tile per task (must equal MLP_TN, see assert)
DOWN_ON = HIDDEN // DOWN_TN  # 5 output N-blocks
K_SPLITS = INTERMEDIATE // DOWN_TN
DOWN_PROJ_N_TILE = 512
DOWN_PROJ_K_TILE = 128

# Geometry assertions — keep at the bottom so all constants are defined first.
assert QKV_N_TILE % TN == 0, "TN must divide the outer N-tile"
assert HIDDEN % QKV_N_TILE == 0 and KV_HIDDEN % QKV_N_TILE == 0, "QKV_N_TILE must divide Q and KV widths"
assert HIDDEN % QKV_OK == 0, "OK must divide HIDDEN (K dim)"
assert QKV_K_SLICE % TK == 0, "TK must divide the split-K slice"
assert Q_ON == 10 and KV_ON == 2, "expected ON = 10 (Q) + 2 (K) + 2 (V)"
assert TM == BATCH_PAD and N_SUB == 2 and QKV_K_CHUNKS == 4
assert DOWN_TN % MLP_OUT_CHUNK == 0, "DOWN_TN must be a multiple of MLP_OUT_CHUNK"
assert DOWN_ON * DOWN_TN == HIDDEN
assert MLP_ON * MLP_TN == INTERMEDIATE
assert K_SPLITS_MLP * MLP_K_SLICE == HIDDEN
assert MLP_TN % MLP_OUT_CHUNK == 0
assert MLP_TN == DOWN_TN, "silu/down K-slice alignment requires MLP_TN == DOWN_TN"
assert N_SPLITS_OUT * OUT_TN == HIDDEN


@pl.jit.inline(auto_scope=False)
def _run_paged_attention(  # noqa: PLR0913 -- paged-attention adapter ABI
    q_tnd_flat: pl.Tensor,
    attn_out: pl.Tensor,
    key_cache: pl.Tensor[[KV_CACHE_ROWS_DYN, HEAD_DIM], pl.BF16],
    value_cache: pl.Tensor[[KV_CACHE_ROWS_DYN, HEAD_DIM], pl.BF16],
    block_table: pl.Tensor,
    seq_lens: pl.Tensor,
    slot_mapping: pl.Tensor,
    rope_cos: pl.Tensor,
    rope_sin: pl.Tensor,
    q_proj: pl.Tensor,
    k_proj: pl.Tensor,
    v_proj: pl.Tensor,
    q_norm_w: pl.Tensor,
    k_norm_w: pl.Tensor,
    inv_rms_states: pl.Tensor,
    layer_cache_base_token_rows: pl.Scalar[pl.INDEX],
    score_transfer: pl.Tensor[[PA_TRANSFER_ROWS, PA_STACK_TOKENS], pl.FP32],
    probability_transfer: pl.Tensor[[PA_TRANSFER_ROWS, PA_STACK_TOKENS], pl.BF16],
    pv_transfer: pl.Tensor[[PA_TRANSFER_ROWS, HEAD_DIM], pl.FP32],
    ffts_workspace: pl.Tensor[[PA_FFTS_WORKSPACE_ELEMENTS], pl.INT64],
    q_proj_tid: pl.Scalar[pl.TASK_ID],
    k_proj_tid: pl.Scalar[pl.TASK_ID],
    v_proj_tid: pl.Scalar[pl.TASK_ID],
    rms_tid: pl.Scalar[pl.TASK_ID],
    mlp_out_seed_tid: pl.Scalar[pl.TASK_ID],
    scratch_ready_tid: pl.Scalar[pl.TASK_ID],
):
    """Run fused native Q/K norm, RoPE, cache append, and paged attention."""
    attn_out_tnd = pl.reshape(attn_out, [BATCH_PAD, NUM_HEADS, HEAD_DIM])
    attn_done_tid = paged_attention_pypto_swpipe(
        q_tnd_flat,
        key_cache,
        value_cache,
        block_table,
        seq_lens,
        inv_rms_states,
        slot_mapping,
        rope_cos,
        rope_sin,
        q_proj,
        k_proj,
        v_proj,
        q_norm_w,
        k_norm_w,
        layer_cache_base_token_rows,
        attn_out_tnd,
        score_transfer,
        probability_transfer,
        pv_transfer,
        ffts_workspace,
        q_proj_tid,
        k_proj_tid,
        v_proj_tid,
        rms_tid,
        mlp_out_seed_tid,
        scratch_ready_tid,
    )
    return attn_out, attn_done_tid


# ──────────────────────────────────────────────────────────────────────────────
# Monolithic JIT entry.
# ──────────────────────────────────────────────────────────────────────────────


@pl.jit.inline
def _full_output_projection(
    lhs: pl.Tensor[[BATCH_PAD, HIDDEN], pl.BF16],
    weight: pl.Tensor,
    layer_base: pl.Scalar[pl.INDEX],
    result: pl.InOut[pl.Tensor[[BATCH_PAD, HIDDEN], pl.FP32]],
    ready: pl.Scalar[pl.TASK_ID],
    done: pl.Array[K_SPLITS_MLP, pl.TASK_ID],
) -> pl.Tensor[[BATCH_PAD, HIDDEN], pl.FP32]:
    for group in pl.parallel(K_SPLITS_MLP):
        with pl.spmd((MLP_K_SLICE // OUT_FULL_N_TILE) * K_SPLITS_OUT, name_hint="out_proj", deps=[ready]) as tid:
            block = pl.get_block_idx()
            col = group * MLP_K_SLICE + (block // K_SPLITS_OUT) * OUT_FULL_N_TILE
            k_base = (block % K_SPLITS_OUT) * OUT_TK
            a0 = lhs[:, k_base:k_base + OUT_INNER_TK]
            b0 = weight[layer_base + k_base:layer_base + k_base + OUT_INNER_TK, col:col + OUT_FULL_N_TILE]
            acc = pl.matmul(a0, b0, out_dtype=pl.FP32)
            for step in pl.pipeline(1, OUT_TK // OUT_INNER_TK, stage=2):
                offset = k_base + step * OUT_INNER_TK
                a = lhs[:, offset:offset + OUT_INNER_TK]
                b = weight[layer_base + offset:layer_base + offset + OUT_INNER_TK, col:col + OUT_FULL_N_TILE]
                acc = pl.matmul_acc(acc, a, b)
            result = pl.assemble(result, acc, [0, col], atomic=pl.AtomicType.Add)
        done[group] = tid
    return result

@pl.jit.inline
def _mlp_projection_part(
    lhs: pl.Tensor[[BATCH_PAD, HIDDEN], pl.BF16],
    weight: pl.Tensor,
    layer_base: pl.Scalar[pl.INDEX],
    result: pl.InOut[pl.Tensor[[BATCH_PAD, INTERMEDIATE], pl.FP32]],
    group: pl.Scalar[pl.INDEX],
    k_base: pl.Scalar[pl.INDEX],
    k_length: pl.Scalar[pl.INDEX],
    ready: pl.Scalar[pl.TASK_ID],
):
    with pl.spmd(MLP_TN // GATE_N_TILE, name_hint="gate_proj", deps=[ready]) as tid:
        pl.set_cache_policy(weight, pl.CachePolicy.BYPASS)
        col = group * MLP_TN + pl.get_block_idx() * GATE_N_TILE
        acc = pl.create_tensor([BATCH_PAD, GATE_N_TILE], dtype=pl.FP32)
        for step in pl.pipeline(0, k_length // GATE_UP_K_TILE, stage=2):
            offset = k_base + step * GATE_UP_K_TILE
            a = lhs[:, offset:offset + GATE_UP_K_TILE]
            b = weight[layer_base + offset:layer_base + offset + GATE_UP_K_TILE, col:col + GATE_N_TILE]
            acc = pl.matmul_acc(acc, a, b, init_cond=(step == 0))
        result = pl.assemble(result, acc, [0, col], atomic=pl.AtomicType.Add)
    return result, tid

@pl.jit.inline
def _full_gate_up_projection(
    lhs: pl.Tensor[[BATCH_PAD, HIDDEN], pl.BF16],
    gate_weight: pl.Tensor,
    up_weight: pl.Tensor,
    layer_base: pl.Scalar[pl.INDEX],
    gate: pl.InOut[pl.Tensor[[BATCH_PAD, INTERMEDIATE], pl.FP32]],
    up: pl.InOut[pl.Tensor[[BATCH_PAD, INTERMEDIATE], pl.FP32]],
    ready: pl.Array[K_SPLITS_MLP, pl.TASK_ID],
    gate_done: pl.Array[K_SPLITS_MLP * MLP_ON, pl.TASK_ID],
    up_done: pl.Array[K_SPLITS_MLP * MLP_ON, pl.TASK_ID],
) -> tuple[pl.Tensor, pl.Tensor]:
    for group in pl.parallel(MLP_ON):
        for split in pl.unroll(K_SPLITS_MLP):
            part_ready = ready[split]
            k_base = pl.cast(split * MLP_K_SLICE, pl.INDEX)
            k_length = pl.cast(MLP_K_SLICE, pl.INDEX)
            gate, gate_tid = _mlp_projection_part(
                lhs, gate_weight, layer_base, gate, group, k_base, k_length, part_ready,
            )
            up, up_tid = _mlp_projection_part(
                lhs, up_weight, layer_base, up, group, k_base, k_length, part_ready,
            )
            gate_done[K_SPLITS_MLP * group + split] = gate_tid
            up_done[K_SPLITS_MLP * group + split] = up_tid
    return gate, up

@pl.jit.inline
def _down_projection_part(
    lhs: pl.Tensor[[BATCH_PAD, INTERMEDIATE], pl.BF16],
    weight: pl.Tensor,
    layer_base: pl.Scalar[pl.INDEX],
    result: pl.InOut[pl.Tensor[[BATCH_PAD, HIDDEN], pl.FP32]],
    k_base: pl.Scalar[pl.INDEX],
    ready: pl.Scalar[pl.TASK_ID],
):
    with pl.spmd(HIDDEN // DOWN_PROJ_N_TILE, name_hint="down_proj", allow_early_resolve=True, deps=[ready]) as tid:
        pl.set_cache_policy(weight, pl.CachePolicy.BYPASS)
        col = pl.get_block_idx() * DOWN_PROJ_N_TILE
        acc = pl.create_tensor([BATCH_PAD, DOWN_PROJ_N_TILE], dtype=pl.FP32)
        for step in pl.pipeline(0, DOWN_TN // DOWN_PROJ_K_TILE, stage=2):
            offset = k_base + step * DOWN_PROJ_K_TILE
            a = lhs[:, offset:offset + DOWN_PROJ_K_TILE]
            b = weight[layer_base + offset:layer_base + offset + DOWN_PROJ_K_TILE, col:col + DOWN_PROJ_N_TILE]
            acc = pl.matmul_acc(acc, a, b, init_cond=(step == 0))
        result = pl.assemble(result, acc, [0, col], atomic=pl.AtomicType.Add)
    return result, tid

@pl.jit.inline
def _full_down_projection(
    lhs: pl.Tensor[[BATCH_PAD, INTERMEDIATE], pl.BF16],
    weight: pl.Tensor,
    layer_base: pl.Scalar[pl.INDEX],
    result: pl.InOut[pl.Tensor[[BATCH_PAD, HIDDEN], pl.FP32]],
    ready: pl.Array[MLP_ON, pl.TASK_ID],
    done: pl.Array[K_SPLITS, pl.TASK_ID],
) -> pl.Tensor:
    for split in pl.unroll(K_SPLITS):
        k_base = pl.cast(split * DOWN_TN, pl.INDEX)
        part_ready = ready[split]
        result, tid = _down_projection_part(lhs, weight, layer_base, result, k_base, part_ready)
        done[split] = tid
    return result


@pl.jit.inline
def _clear_q_accumulator(q_proj: pl.Tensor):
    """Clear one padded layer's FP32 Q accumulator."""
    for seed_nb in pl.pipeline(Q_ON, stage=2):
        seed_col = seed_nb * QKV_N_TILE
        seed_zero = pl.full([BATCH_PAD, QKV_N_TILE], value=0.0, dtype=pl.FP32)
        q_proj = pl.assemble(q_proj, seed_zero, [0, seed_col])
    return q_proj


@pl.jit.inline
def _decode_layer(  # noqa: PLR0913 — model signature is intrinsic
    hidden_states: pl.Tensor[[BATCH_PAD, HIDDEN], pl.FP32],  # FP32: inter-layer carry (was BF16)
    input_rms_weight: pl.Tensor,
    wq: pl.Tensor,
    wk: pl.Tensor,
    wv: pl.Tensor,
    q_norm_w: pl.Tensor,
    k_norm_w: pl.Tensor,
    window_seq_lens: pl.Tensor[[BATCH_DYN], pl.INT32],
    window_block_table: pl.Tensor[[D.block_table_flat], pl.INT32],
    window_slot_mapping: pl.Tensor[[BATCH_DYN], pl.INT32],
    rope_cos: pl.Tensor,
    rope_sin: pl.Tensor,
    k_cache: pl.InOut[pl.Tensor[[KV_CACHE_ROWS_DYN, HEAD_DIM], pl.BF16]],
    v_cache: pl.InOut[pl.Tensor[[KV_CACHE_ROWS_DYN, HEAD_DIM], pl.BF16]],
    score_transfer: pl.Tensor[[PA_TRANSFER_ROWS, PA_STACK_TOKENS], pl.FP32],
    probability_transfer: pl.Tensor[[PA_TRANSFER_ROWS, PA_STACK_TOKENS], pl.BF16],
    pv_transfer: pl.Tensor[[PA_TRANSFER_ROWS, HEAD_DIM], pl.FP32],
    ffts_workspace: pl.Tensor[[PA_FFTS_WORKSPACE_ELEMENTS], pl.INT64],
    scratch_ready: pl.Array[1, pl.TASK_ID],
    wo: pl.Tensor,
    w_gate: pl.Tensor,
    w_up: pl.Tensor,
    w_down: pl.Tensor,
    post_rms_weight: pl.Tensor,
    out: pl.Tensor[[BATCH_PAD, HIDDEN], pl.FP32],
    # normed_in: THIS layer's x*gamma (BF16), produced by the previous layer's fused
    # dcr_xgamma (x_gamma_0 for layer 0). Consumed by QKV — replaces the local x_gamma.
    normed_in: pl.Tensor[[BATCH_PAD, HIDDEN], pl.BF16],
    # normed_out: NEXT layer's x*gamma, written by THIS layer's dcr_xgamma. Escapes via
    # the inline alias (verified: inline out-param tensor writes are visible to caller).
    normed_out: pl.Tensor[[BATCH_PAD, HIDDEN], pl.BF16],
    layer_idx: pl.Scalar[pl.INT32],
    next_gamma_idx: pl.Scalar[pl.INT32],  # clamped min(layer_idx+1, N-1) for dcr_xgamma's gamma
    layer_cache_base_token_rows: pl.Scalar[pl.INDEX],
    prev_out_tid: pl.Array[1, pl.TASK_ID],
    prev_normed_tid: pl.Array[1, pl.TASK_ID],
    # Row metadata and hidden/normed tensors already describe this batch window.
    batch_count: pl.Scalar[pl.INT32],
    q_proj: pl.Tensor[[BATCH_PAD, HIDDEN], pl.FP32],
    next_q_proj: pl.Tensor[[BATCH_PAD, HIDDEN], pl.FP32],
    q_seed_ready: pl.Array[1, pl.TASK_ID],
    q_layer_limit: pl.Scalar[pl.INT32],
) -> pl.Tensor[[BATCH_PAD, HIDDEN], pl.FP32]:
    # Per-layer offsets into the STACKED weights / PAGED KV cache. decode_fwd passes
    # the running loop index 0.._FWD_NLAYERS-1; decode_fwd_layers passes
    # 0.._CHUNK_NLAYERS-1 (per-chunk weight slices).
    layer_hidden_base = layer_idx * HIDDEN
    layer_inter_base = layer_idx * INTERMEDIATE
    # The caller supplies the layer's paged-KV base in BSND token rows.
    batch = batch_count  # live rows in THIS window; pipeline rows above it are masked

    # Scope 1
    # All Down completion ids remain visible to the residual writer.
    down_tids = pl.array.create(K_SPLITS, pl.TASK_ID)
    inv_rms_states = pl.create_tensor([BATCH_PAD, 1], dtype=pl.FP32)  # deferred 1/rms denominator
    k_proj = pl.create_tensor([BATCH_PAD, KV_HIDDEN], dtype=pl.FP32)
    v_proj = pl.create_tensor([BATCH_PAD, KV_HIDDEN], dtype=pl.FP32)

    # ── Scope 1: input RMSNorm, SPLIT into two INDEPENDENT steps. ──
    # RMSNorm(x) = (x * inv_rms) * gamma, where inv_rms[b] = 1/sqrt(mean_k x^2 +
    # eps) is a per-row SCALAR. Q/K/V proj and RoPE are linear, so the 1/rms factor
    # commutes through them: q = inv_rms * ((x*gamma) @ Wq). We therefore DEFER the
    # 1/rms division past the projections and fold it into rope_qkv (one scalar mul
    # per batch row). This decouples the sum-of-squares reduction from the gamma
    # scaling: `x_gamma` (which feeds QKV) no longer waits on the reduction, and
    # `rms_recip` overlaps the QKV proj. normed_in is consumed ONLY by QKV; the
    # residual / post_rms path reads raw hidden_states, so it is unaffected.
    #
    # WHOLE-LAYER manual scope (x_gamma .. rope): tensormap registration is
    # suppressed; every cross-task edge below is explicit.  normed_in is
    # produced by the previous dcr_xgamma (or x_gamma0 for layer 0).

    # ── Scope 2 allocations (hoisted before the manual scope). ──
    q_tnd_flat = pl.create_tensor([BATCH_PAD * NUM_HEADS, HEAD_DIM], dtype=pl.BF16)
    attn_out = pl.create_tensor([BATCH_PAD, HIDDEN], dtype=pl.BF16)

    with pl.manual_scope():
        # Unflagged barrier from c61f710: prevent RMS/KV setup from taking
        # the Q projection's early-dispatch window.
        seed_dummy = pl.system.task_dummy(deps=[])
        prev_normed_seed_deps = pl.array.create(2, pl.TASK_ID)
        prev_normed_seed_deps[0] = prev_normed_tid[0]
        prev_normed_seed_deps[1] = seed_dummy

        with pl.at(
            level=pl.Level.CORE_GROUP,
            name_hint="rms_recip",
            allow_early_resolve=True,
            deps=[prev_normed_seed_deps[i] for i in range(2)],
        ) as rms_tid:
            partial_sq = pl.full([1, BATCH_PAD], dtype=pl.FP32, value=0.0)
            for kb in pl.pipeline(HIDDEN // RMSNORM_K_CHUNK, stage=4):
                k0 = kb * RMSNORM_K_CHUNK
                x_chunk = hidden_states[:, k0 : k0 + RMSNORM_K_CHUNK]  # FP32 already (was cast from BF16)
                partial_sq = pl.add(
                    partial_sq,
                    pl.reshape(pl.row_sum(pl.mul(x_chunk, x_chunk)), [1, BATCH_PAD]),
                )
            variance = pl.reshape(pl.add(pl.mul(partial_sq, HIDDEN_INV), EPS), [BATCH_PAD, 1])
            inv_rms = pl.recip(pl.sqrt(variance))
            inv_rms_states = pl.assemble(inv_rms_states, inv_rms, [0, 0])

        # ── Scope 1: Q projection — SPLIT-K + inner N/K tiling, SPMD private partials. ──
        # Q is cleared by the preceding layer (or the window's prime task).
        # Its values and the current layer's normalized input become ready independently.
        with pl.spmd(
            Q_ON * QKV_OK,
            name_hint="q_proj",
            allow_early_resolve=True,
            deps=[prev_normed_tid[0], q_seed_ready[0]],
        ) as q_proj_tid:
            pl.set_cache_policy(wq, pl.CachePolicy.BYPASS)
            q_blk = pl.get_block_idx()
            q_nt = q_blk // QKV_OK
            q_ks = q_blk % QKV_OK
            q_n_region = q_nt * QKV_N_TILE
            q_k_base = q_ks * QKV_K_SLICE
            for n_sub in pl.range(N_SUB):
                n0 = q_n_region + n_sub * TN
                q_acc = pl.create_tensor([BATCH_PAD, TN], dtype=pl.FP32)
                for kc in pl.pipeline(0, QKV_K_CHUNKS, stage=2):
                    kk = q_k_base + kc * TK
                    q_acc = pl.matmul_acc(
                        q_acc,
                        normed_in[:, kk : kk + TK],
                        wq[layer_hidden_base + kk : layer_hidden_base + kk + TK, n0 : n0 + TN],
                        init_cond=(kc == 0),
                    )
                q_proj = pl.assemble(q_proj, q_acc, [0, n0], atomic=pl.AtomicType.Add)


        # ── Scope 1: K projection — seeded FP32 atomic split-K. ──
        with pl.spmd(KV_ON, name_hint="kv_atomic_seed", deps=[prev_normed_seed_deps[i] for i in range(2)]) as kv_seed_tid:
            seed_col = pl.get_block_idx() * QKV_N_TILE
            kv_seed_zero = pl.full([BATCH_PAD, QKV_N_TILE], value=0.0, dtype=pl.FP32)
            k_proj = pl.assemble(k_proj, kv_seed_zero, [0, seed_col])
            v_proj = pl.assemble(v_proj, kv_seed_zero, [0, seed_col])

        # Down must be zero-initialized before either atomic-add producer runs.
        down_acc_all = pl.create_tensor([BATCH_PAD, HIDDEN], dtype=pl.FP32)
        gate_acc_all = pl.create_tensor([BATCH_PAD, INTERMEDIATE], dtype=pl.FP32)
        up_acc_all = pl.create_tensor([BATCH_PAD, INTERMEDIATE], dtype=pl.FP32)
        attn_proj_fp32 = pl.create_tensor([BATCH_PAD, HIDDEN], dtype=pl.FP32)
        with pl.at(
            level=pl.Level.CORE_GROUP,
            name_hint="mlp_out_seed",
            allow_early_resolve=True,
            deps=[prev_normed_seed_deps[i] for i in range(2)],
        ) as mlp_out_seed_tid:
            for nb in pl.pipeline(MLP_ON, stage=2):
                n0 = nb * MLP_TN
                zero = pl.full([BATCH_PAD, MLP_TN], dtype=pl.FP32, value=0.0)
                gate_acc_all = pl.assemble(gate_acc_all, zero, [0, n0])
            for nb in pl.pipeline(MLP_ON, stage=2):
                n0 = nb * MLP_TN
                zero = pl.full([BATCH_PAD, MLP_TN], dtype=pl.FP32, value=0.0)
                up_acc_all = pl.assemble(up_acc_all, zero, [0, n0])

            for out_seed_n in pl.pipeline(N_SPLITS_OUT, stage=2):
                out_seed_n0 = out_seed_n * OUT_TN
                out_zero = pl.full([BATCH_PAD, OUT_TN], dtype=pl.FP32, value=0.0)
                attn_proj_fp32 = pl.assemble(attn_proj_fp32, out_zero, [0, out_seed_n0])
                down_acc_all = pl.assemble(down_acc_all, out_zero, [0, out_seed_n0])

            # Initialize inactive rows of the Attention output.
            for b in pl.range(BATCH_PAD):
                if b >= batch:
                    attn_out = pl.assemble(
                        attn_out,
                        pl.full([1, HIDDEN], dtype=pl.BF16, value=0.0),
                        [b, 0],
                    )

        with pl.spmd(
            KV_ON * QKV_OK,
            name_hint="k_proj",
            allow_early_resolve=True,
            deps=[kv_seed_tid],
        ) as k_proj_tid:
            pl.set_cache_policy(wk, pl.CachePolicy.BYPASS)
            k_blk = pl.get_block_idx()
            k_nt = k_blk // QKV_OK
            k_ks = k_blk % QKV_OK
            k_n_region = k_nt * QKV_N_TILE
            k_k_base = k_ks * QKV_K_SLICE
            for n_sub in pl.range(N_SUB):
                n0 = k_n_region + n_sub * TN
                k_acc = pl.create_tensor([BATCH_PAD, TN], dtype=pl.FP32)
                for kc in pl.pipeline(0, QKV_K_CHUNKS, stage=2):
                    kk = k_k_base + kc * TK
                    k_acc = pl.matmul_acc(
                        k_acc,
                        normed_in[:, kk : kk + TK],
                        wk[layer_hidden_base + kk : layer_hidden_base + kk + TK, n0 : n0 + TN],
                        init_cond=(kc == 0),
                    )
                k_proj = pl.assemble(k_proj, k_acc, [0, n0], atomic=pl.AtomicType.Add)



        with pl.spmd(
            KV_ON * QKV_OK,
            name_hint="v_proj",
            allow_early_resolve=True,
            deps=[kv_seed_tid],
        ) as v_proj_tid:
            pl.set_cache_policy(wv, pl.CachePolicy.BYPASS)
            v_blk = pl.get_block_idx()
            v_nt = v_blk // QKV_OK
            v_ks = v_blk % QKV_OK
            v_n_region = v_nt * QKV_N_TILE
            v_k_base = v_ks * QKV_K_SLICE
            for n_sub in pl.range(N_SUB):
                n0 = v_n_region + n_sub * TN
                v_acc = pl.create_tensor([BATCH_PAD, TN], dtype=pl.FP32)
                for kc in pl.pipeline(0, QKV_K_CHUNKS, stage=2):
                    kk = v_k_base + kc * TK
                    v_acc = pl.matmul_acc(
                        v_acc,
                        normed_in[:, kk : kk + TK],
                        wv[layer_hidden_base + kk : layer_hidden_base + kk + TK, n0 : n0 + TN],
                        init_cond=(kc == 0),
                    )
                v_proj = pl.assemble(v_proj, v_acc, [0, n0], atomic=pl.AtomicType.Add)



        # PyPTO emits one fused Q/K/V/RMS -> Phase-0 -> syncall -> PA task over
        # the shared BSND cache root. The row-window views keep its local batch
        # indexing 0-based while their page and slot values remain globally addressed.
        # Materialize the loop-carried array element as a named scalar so the
        # nested JIT dependency binder does not leave a free subscript value.
        scratch_ready_tid = scratch_ready[0]
        attn_out, attn_done_tid = _run_paged_attention(
            q_tnd_flat,
            attn_out,
            k_cache,
            v_cache,
            window_block_table,
            window_seq_lens,
            window_slot_mapping,
            rope_cos,
            rope_sin,
            q_proj,
            k_proj,
            v_proj,
            q_norm_w,
            k_norm_w,
            inv_rms_states,
            layer_cache_base_token_rows,
            score_transfer,
            probability_transfer,
            pv_transfer,
            ffts_workspace,
            q_proj_tid,
            k_proj_tid,
            v_proj_tid,
            rms_tid,
            mlp_out_seed_tid,
            scratch_ready_tid,
        )
        # Explicit caller-owned carry serializes reuse of the single scratch set.
        scratch_ready[0] = attn_done_tid
        # Raw residual and normalized MLP input are shared by the following consumers.
        post_norm_partial = pl.create_tensor(
            [BATCH_PAD, HIDDEN], dtype=pl.FP32
        )  # raw residual h1 (add-back); FP32 (was BF16)
        mlp_norm_in = pl.create_tensor([BATCH_PAD, HIDDEN], dtype=pl.BF16)  # h1 * post_gamma (gate/up input)
        inv_rms_tile = pl.create_tensor([BATCH_PAD, 1], dtype=pl.FP32)
        mlp_tile = pl.create_tensor([BATCH_PAD, INTERMEDIATE], dtype=pl.BF16)

        # ── Scope 3b: manual_scope MLP block. ──
        silu_tids = pl.array.create(MLP_ON, pl.TASK_ID)
        # down_tids is hoisted to orchestration scope (declared before this
        # manual_scope) so the post-scope consolidated writer can gate on it;
        # it is FILLED here in the down_proj loop below.
        cast_tids = pl.array.create(K_SPLITS_MLP, pl.TASK_ID)
        out_tids = pl.array.create(K_SPLITS_MLP, pl.TASK_ID)

        attn_proj_fp32 = _full_output_projection(
            attn_out, wo, layer_hidden_base, attn_proj_fp32, attn_done_tid, out_tids,
        )

        # Tiled residual + BF16 cast.
        for k_slice in pl.unroll(K_SPLITS_MLP):
            k_base = k_slice * MLP_K_SLICE
            with pl.at(
                level=pl.Level.CORE_GROUP,
                name_hint="residual_rms_cast",
                allow_early_resolve=True,
                deps=[out_tids[k_slice]],
            ) as cast_tid_k:
                for kb in pl.pipeline(MLP_K_SLICE // K_CHUNK, stage=2):
                    k0 = k_base + kb * K_CHUNK
                    attn_chunk = attn_proj_fp32[:, k0:k0 + K_CHUNK]
                    hidden_chunk = hidden_states[:, k0 : k0 + K_CHUNK]  # FP32 already
                    resid_fp32 = pl.add(attn_chunk, hidden_chunk)
                    # Raw residual h1 — added back after down_proj (must NOT be gamma-scaled).
                    post_norm_partial = pl.assemble(
                        post_norm_partial, resid_fp32, [0, k0]
                    )  # FP32 (no BF16 cast)
                    # Explicit post-RMS gamma: gate/up input = h1 * post_gamma. gamma is
                    # per-K (the matmul contraction dim) so it canNOT defer past the matmul
                    # like inv_rms does — it scales the input here (with raw w_gate/w_up).
                    post_gamma = pl.slice(post_rms_weight, [1, K_CHUNK], [layer_idx, k0])
                    mlp_norm_in = pl.assemble(
                        mlp_norm_in,
                        pl.cast(pl.col_expand_mul(resid_fp32, post_gamma), target_type=pl.BF16),
                        [0, k0],
                    )
            cast_tids[k_slice] = cast_tid_k

        # Reduce the raw residual produced by the casts, preserving the FP32 order.
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="post_rms_reduce", deps=[cast_tids]) as reduce_tid:
            sq_sum = pl.full([1, BATCH_PAD], dtype=pl.FP32, value=0.0)
            for kb in pl.pipeline(HIDDEN // K_CHUNK, stage=2):
                k0 = kb * K_CHUNK
                resid_chunk = post_norm_partial[:, k0:k0 + K_CHUNK]
                sq_sum = pl.add(
                    sq_sum,
                    pl.reshape(pl.row_sum(pl.mul(resid_chunk, resid_chunk)), [1, BATCH_PAD]),
                )
            post_inv_rms = pl.recip(pl.sqrt(pl.add(pl.mul(sq_sum, HIDDEN_INV), EPS)))
            post_inv_rms_col = pl.reshape(post_inv_rms, [BATCH_PAD, 1])
            inv_rms_tile = pl.assemble(inv_rms_tile, post_inv_rms_col, [0, 0])

        # A single Vector block prepares only the next layer during this MLP.
        # The final layer has no successor; keep its uniform task free of stores.
        with pl.at(
            level=pl.Level.CORE_GROUP, name_hint="q_next_seed",
            allow_early_resolve=True, deps=[reduce_tid],
        ) as next_seed_tid:
            if layer_idx + 1 < q_layer_limit:
                next_q_proj = _clear_q_accumulator(next_q_proj)
        q_seed_ready[0] = next_seed_tid

        gate_done = pl.array.create(K_SPLITS_MLP * MLP_ON, pl.TASK_ID)
        up_done = pl.array.create(K_SPLITS_MLP * MLP_ON, pl.TASK_ID)
        gate_acc_all, up_acc_all = _full_gate_up_projection(
            mlp_norm_in, w_gate, w_up, layer_hidden_base, gate_acc_all, up_acc_all,
            cast_tids, gate_done, up_done,
        )

        # silu.
        for n_out in pl.parallel(MLP_ON):
            n0 = n_out * MLP_TN
            with pl.at(
                level=pl.Level.CORE_GROUP,
                name_hint="silu",
                deps=[
                    reduce_tid,
                    gate_done[K_SPLITS_MLP * n_out + 0],
                    gate_done[K_SPLITS_MLP * n_out + 1],
                    gate_done[K_SPLITS_MLP * n_out + 2],
                    gate_done[K_SPLITS_MLP * n_out + 3],
                    gate_done[K_SPLITS_MLP * n_out + 4],
                    up_done[K_SPLITS_MLP * n_out + 0],
                    up_done[K_SPLITS_MLP * n_out + 1],
                    up_done[K_SPLITS_MLP * n_out + 2],
                    up_done[K_SPLITS_MLP * n_out + 3],
                    up_done[K_SPLITS_MLP * n_out + 4],
                ],
            ) as silu_tid:
                inv_rms_chunk = inv_rms_tile[:, 0:1]
                for sub in pl.pipeline(SILU_INNER_CHUNKS, stage=2):
                    silu_off = n0 + sub * MLP_OUT_CHUNK
                    gate_chunk = gate_acc_all[:, silu_off:silu_off + MLP_OUT_CHUNK]
                    up_chunk = up_acc_all[:, silu_off:silu_off + MLP_OUT_CHUNK]
                    scaled_gate = pl.row_expand_mul(gate_chunk, inv_rms_chunk)
                    scaled_up = pl.row_expand_mul(up_chunk, inv_rms_chunk)
                    sigmoid = pl.recip(pl.add(pl.exp(pl.neg(scaled_gate)), 1.0))
                    mlp_chunk = pl.mul(pl.mul(scaled_gate, sigmoid), scaled_up)
                    mlp_tile = pl.assemble(mlp_tile, pl.cast(mlp_chunk, target_type=pl.BF16), [0, silu_off])
            silu_tids[n_out] = silu_tid

        down_acc_all = _full_down_projection(
            mlp_tile, w_down, layer_inter_base, down_acc_all, silu_tids, down_tids,
        )

    # Add the residual and publish the next normalized input after both Down contributions.
    with pl.spmd(
        DOWN_ON,
        name_hint="dcr_xgamma",
        allow_early_resolve=True,
        deps=[down_tids[i] for i in range(K_SPLITS)],
    ) as dcr_tid:
        n_out = pl.tile.get_block_idx()
        n0 = n_out * DOWN_TN
        out_chunk = pl.add(down_acc_all[:, n0:n0 + DOWN_TN], post_norm_partial[:, n0:n0 + DOWN_TN])
        out = pl.assemble(out, out_chunk, [0, n0])
        gamma_next = pl.slice(input_rms_weight, [1, DOWN_TN], [next_gamma_idx, n0])
        xg = pl.col_expand_mul(out_chunk, gamma_next)
        normed_out = pl.assemble(normed_out, pl.cast(xg, target_type=pl.BF16), [0, n0])
    # Mutate the length-one carry arrays in place.  dcr_xgamma produces both
    # `out` and `normed_out`, so its one SPMD dispatch id is the carry for both.
    prev_out_tid[0] = dcr_tid
    prev_normed_tid[0] = dcr_tid
    return out


@pl.jit.inline
def _token_embed_inline(
    sampled_ids: pl.Tensor[[BATCH_DYN, SAMPLED_IDS_PAD], pl.INT32],
    embed_weight: pl.Tensor[[VOCAB, HIDDEN], pl.BF16],
    next_hidden: pl.Tensor[[BATCH_DYN, HIDDEN], pl.BF16],
) -> pl.Tensor[[BATCH_DYN, HIDDEN], pl.BF16]:
    batch = pl.tensor.dim(sampled_ids, 0)
    for b in pl.parallel(batch):
        sampled_row = sampled_ids[b : b + 1, 0:SAMPLED_IDS_PAD]
        hidden_row = next_hidden[b : b + 1, 0:HIDDEN]
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="token_embed"):
            token_id = pl.read(sampled_row, [0, 0])
            token_row = pl.cast(token_id, target_type=pl.INDEX)
            for k0 in pl.range(0, HIDDEN, EMBED_HIDDEN_CHUNK):
                hidden_chunk = embed_weight[token_row : token_row + 1, k0 : k0 + EMBED_HIDDEN_CHUNK]
                hidden_row[0:1, k0 : k0 + EMBED_HIDDEN_CHUNK] = hidden_chunk
    return next_hidden


@pl.jit.inline
def _greedy_sample_inline(
    logits: pl.Tensor[[BATCH_DYN, VOCAB], pl.FP32],
    sampled_ids: pl.Tensor[[BATCH_DYN, SAMPLED_IDS_PAD], pl.INT32],
) -> pl.Tensor[[BATCH_DYN, SAMPLED_IDS_PAD], pl.INT32]:
    batch = pl.tensor.dim(logits, 0)
    for b in pl.parallel(batch):
        logits_row = logits[b : b + 1, 0:VOCAB]
        sampled_row = sampled_ids[b : b + 1, 0:SAMPLED_IDS_PAD]
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="greedy_sample"):
            # Page Attention uses explicit scratch MemRefs, which intentionally
            # skips module-wide PlanMemory.  Use the tile reduction form with
            # explicit scratch so greedy top-1 remains planner-independent.
            reduce_tmp = pl.create_tile(
                [SAMPLE_REDUCE_ROWS, SAMPLE_VOCAB_CHUNK],
                dtype=pl.FP32,
                target_memory=pl.MemorySpace.Vec,
            )
            chunk_vals = pl.tile.full(
                [SAMPLE_REDUCE_ROWS, SAMPLE_CHUNK_PAD],
                dtype=pl.FP32,
                value=-3.402823e38,
            )
            for c in pl.range(SAMPLE_REAL_NUM_VOCAB_CHUNKS):
                c0 = c * SAMPLE_VOCAB_CHUNK
                local_scores = pl.load(
                    logits_row,
                    [0, c0],
                    [1, SAMPLE_VOCAB_CHUNK],
                    target_memory=pl.MemorySpace.Vec,
                )
                local_valid_cols = pl.cast(SAMPLE_VOCAB_CHUNK, pl.INDEX)
                if c == SAMPLE_REAL_NUM_FULL_VOCAB_CHUNKS:
                    local_valid_cols = pl.cast(SAMPLE_REAL_VOCAB_TAIL, pl.INDEX)
                local_scores_valid = pl.tile.set_validshape(local_scores, 1, local_valid_cols)
                local_scores_rows = pl.tile.full(
                    [SAMPLE_REDUCE_ROWS, SAMPLE_VOCAB_CHUNK],
                    dtype=pl.FP32,
                    value=-3.402823e38,
                )
                local_scores_rows = pl.tile.assemble(local_scores_rows, local_scores_valid, [0, 0])
                local_max = pl.tile.row_max(local_scores_rows, reduce_tmp)
                best_val = pl.tile.read(local_max, [0, 0])
                pl.tile.write(chunk_vals, [0, c], best_val)

            chunk_max = pl.tile.row_max(chunk_vals, reduce_tmp)
            best_val = pl.tile.read(chunk_max, [0, 0])
            chunk_i32 = pl.cast(0, pl.INT32)
            for c in pl.range(SAMPLE_REAL_NUM_VOCAB_CHUNKS):
                scan_c = (SAMPLE_REAL_NUM_VOCAB_CHUNKS - 1) - c
                val = pl.tile.read(chunk_vals, [0, scan_c])
                if val == best_val:
                    chunk_i32 = pl.cast(scan_c, pl.INT32)

            local_token = pl.cast(0, pl.INT32)
            chunk_base = chunk_i32 * pl.cast(SAMPLE_VOCAB_CHUNK, target_type=pl.INT32)
            chunk_base_idx = pl.cast(chunk_base, target_type=pl.INDEX)
            winning_logits = pl.load(
                logits_row,
                [0, chunk_base_idx],
                [1, SAMPLE_VOCAB_CHUNK],
                target_memory=pl.MemorySpace.Vec,
            )
            if SAMPLE_REAL_VOCAB_TAIL != 0:
                if chunk_i32 == pl.cast(SAMPLE_REAL_NUM_FULL_VOCAB_CHUNKS, target_type=pl.INT32):
                    winning_logits_valid = pl.tile.set_validshape(winning_logits, 1, SAMPLE_REAL_VOCAB_TAIL)
                    winning_logits_padded = pl.tile.fillpad(winning_logits_valid, pad_value=pl.PadValue.min)
                    for t in pl.range(SAMPLE_VOCAB_CHUNK):
                        scan_t = (SAMPLE_VOCAB_CHUNK - 1) - t
                        val = pl.tile.read(winning_logits_padded, [0, pl.cast(scan_t, pl.INDEX)])
                        if val == best_val:
                            local_token = pl.cast(scan_t, pl.INT32)
                else:
                    for t in pl.range(SAMPLE_VOCAB_CHUNK):
                        scan_t = (SAMPLE_VOCAB_CHUNK - 1) - t
                        val = pl.tile.read(winning_logits, [0, pl.cast(scan_t, pl.INDEX)])
                        if val == best_val:
                            local_token = pl.cast(scan_t, pl.INT32)
            else:
                for t in pl.range(SAMPLE_VOCAB_CHUNK):
                    scan_t = (SAMPLE_VOCAB_CHUNK - 1) - t
                    val = pl.tile.read(winning_logits, [0, pl.cast(scan_t, pl.INDEX)])
                    if val == best_val:
                        local_token = pl.cast(scan_t, pl.INT32)
            token_id = chunk_base + local_token
            if token_id >= pl.cast(REAL_VOCAB, target_type=pl.INT32):
                token_id = pl.cast(0, pl.INT32)
            token_out = pl.tile.full([1, SAMPLED_IDS_PAD], dtype=pl.INT32, value=0)
            pl.tile.write(token_out, [0, 0], token_id)
            pl.store(token_out, [0, 0], sampled_row)
    return sampled_ids


@pl.jit.inline(auto_scope=False)
def _decode_layer_graph(
    hidden_states: pl.Tensor, input_rms_weight: pl.Tensor,
    wq: pl.Tensor, wk: pl.Tensor, wv: pl.Tensor, q_norm_w: pl.Tensor, k_norm_w: pl.Tensor,
    window_seq_lens: pl.Tensor, window_block_table: pl.Tensor, window_slot_mapping: pl.Tensor,
    rope_cos: pl.Tensor, rope_sin: pl.Tensor, k_cache: pl.Tensor, v_cache: pl.Tensor,
    score_transfer: pl.Tensor, probability_transfer: pl.Tensor, pv_transfer: pl.Tensor,
    ffts_workspace: pl.Tensor, scratch_ready: pl.Array[1, pl.TASK_ID],
    wo: pl.Tensor, w_gate: pl.Tensor, w_up: pl.Tensor, w_down: pl.Tensor, post_rms_weight: pl.Tensor,
    out: pl.Tensor, normed_in: pl.Tensor, normed_out: pl.Tensor,
    layer_idx: pl.Scalar[pl.INT32], next_gamma_idx: pl.Scalar[pl.INT32],
    layer_cache_base_token_rows: pl.Scalar[pl.INDEX],
    prev_out_tid: pl.Array[1, pl.TASK_ID], prev_normed_tid: pl.Array[1, pl.TASK_ID],
    batch_count: pl.Scalar[pl.INT32],
    q_proj: pl.Tensor[[BATCH_PAD, HIDDEN], pl.FP32],
    next_q_proj: pl.Tensor[[BATCH_PAD, HIDDEN], pl.FP32],
    q_seed_ready: pl.Array[1, pl.TASK_ID],
    q_layer_limit: pl.Scalar[pl.INT32],
):
    """Record one layer with external completion edges and Graph-local task IDs."""
    with pl.graph(
        "qwen_decoder_layer", prestage_roots=True,
        deps=[prev_out_tid[0], prev_normed_tid[0], scratch_ready[0], q_seed_ready[0]],
    ) as layer_done:
        layer_scratch_ready = pl.array.create(1, pl.TASK_ID)
        layer_prev_out_tid = pl.array.create(1, pl.TASK_ID)
        layer_prev_normed_tid = pl.array.create(1, pl.TASK_ID)
        layer_q_seed_ready = pl.array.create(1, pl.TASK_ID)
        out = _decode_layer(
            hidden_states, input_rms_weight, wq, wk, wv, q_norm_w, k_norm_w,
            window_seq_lens, window_block_table, window_slot_mapping,
            rope_cos, rope_sin, k_cache, v_cache,
            score_transfer, probability_transfer, pv_transfer, ffts_workspace,
            layer_scratch_ready, wo, w_gate, w_up, w_down, post_rms_weight,
            out, normed_in, normed_out, layer_idx, next_gamma_idx, layer_cache_base_token_rows,
            layer_prev_out_tid, layer_prev_normed_tid, batch_count,
            q_proj, next_q_proj, layer_q_seed_ready, q_layer_limit,
        )
    q_seed_ready[0] = layer_done
    prev_out_tid[0] = layer_done
    prev_normed_tid[0] = layer_done
    scratch_ready[0] = layer_done
    return out


_decode_layer_dispatch = _decode_layer


def configure_layer_graph(enabled: bool) -> None:
    """Select layer scheduling before JIT discovery; Graph scheduling requires HBG."""
    global USE_LAYER_GRAPH, _decode_layer_dispatch
    USE_LAYER_GRAPH = enabled
    _decode_layer_dispatch = _decode_layer_graph if enabled else _decode_layer


_FWD_NLAYERS = NUM_LAYERS  # decode_fwd loop bound; overridable for layer-count tests


@pl.jit.inline(auto_scope=False)
def _decode_fwd_body(  # noqa: PLR0913 — PyPTO-state fused decode body
    input_rms_weight: pl.Tensor,
    wq: pl.Tensor,
    wk: pl.Tensor,
    wv: pl.Tensor,
    q_norm_weight: pl.Tensor,
    k_norm_weight: pl.Tensor,
    seq_lens: pl.Tensor[[BATCH_DYN], pl.INT32],
    block_table: pl.Tensor[[D.block_table_flat], pl.INT32],
    slot_mapping: pl.Tensor[[BATCH_DYN], pl.INT32],
    rope_cos: pl.Tensor,
    rope_sin: pl.Tensor,
    wo: pl.Tensor,
    w_gate: pl.Tensor,
    w_up: pl.Tensor,
    w_down: pl.Tensor,
    post_rms_weight: pl.Tensor,
    final_norm_weight: pl.Tensor,
    lm_head_weight: pl.Tensor,
    embed_weight: pl.Tensor,
    sampled_ids_in: pl.Tensor[[BATCH_DYN, SAMPLED_IDS_PAD], pl.INT32],
    k_cache: pl.InOut[pl.Tensor[[KV_CACHE_ROWS_DYN, HEAD_DIM], pl.BF16]],
    v_cache: pl.InOut[pl.Tensor[[KV_CACHE_ROWS_DYN, HEAD_DIM], pl.BF16]],
    out: pl.Tensor[[BATCH_DYN, VOCAB], pl.FP32],
    next_hidden: pl.Tensor[[BATCH_DYN, HIDDEN], pl.BF16],
):
    score_transfer = pl.create_tensor([PA_TRANSFER_ROWS, PA_STACK_TOKENS], dtype=pl.FP32)
    probability_transfer = pl.create_tensor([PA_TRANSFER_ROWS, PA_STACK_TOKENS], dtype=pl.BF16)
    pv_transfer = pl.create_tensor([PA_TRANSFER_ROWS, HEAD_DIM], dtype=pl.FP32)
    ffts_workspace = pl.create_tensor([PA_FFTS_WORKSPACE_ELEMENTS], dtype=pl.INT64)
    # TASK_ID arrays start invalid.  Leave the initial scratch carry invalid so
    # the first PA has no artificial, unflagged dummy predecessor; every later
    # carry is a real allow_early_resolve producer.
    scratch_ready = pl.array.create(1, pl.TASK_ID)
    # Device-side fused decode: embed the previous sampled token id, loop the inline
    # body over all _FWD_NLAYERS layers and run the LM head.
    # Weights are STACKED [_FWD_NLAYERS*HIDDEN, ...] /
    # [_FWD_NLAYERS*INTERMEDIATE, ...]; k_cache / v_cache cover the public-batch
    # paged pool, and out holds public-batch logits [BATCH_DYN, VOCAB].
    # _FWD_NLAYERS defaults to NUM_LAYERS (40) and is settable for layer-count tests.
    #
    # The loop-carried `cur` is seeded from next_hidden after embedding the previous
    # sampled token id. Each layer's output is made
    # visible to the next layer / the LM head by _decode_layer's CONSOLIDATED
    # `down_cast_residual` writer (a single full-tensor writer in the auto-dep region,
    # placed after the MLP manual_scope and gated on the down_proj TaskIds) — without it,
    # the inline body's manual_scope partial writes do not register a tensormap edge to
    # the downstream reader and the fused output is garbage. See decode-fwd-dep-fix notes.
    #
    # The paged KV pool (k_cache / v_cache) is runtime-dynamic — its row count is the
    # actual num_pages * layers * kv_heads * page_size, which varies with the device-side
    # KV cache size (and the 1-page warm-up scratch). Bind dim-0 dynamic (mirroring
    # prefill_fwd) so the compiled program does not bake a fixed shape and reject any
    # non-batching-shaped pool.
    block_table.bind_dynamic(0, D.block_table_flat)
    k_cache.bind_dynamic(0, KV_CACHE_ROWS_DYN)
    v_cache.bind_dynamic(0, KV_CACHE_ROWS_DYN)
    seq_lens.bind_dynamic(0, BATCH_DYN)
    slot_mapping.bind_dynamic(0, BATCH_DYN)
    out.bind_dynamic(0, BATCH_DYN)
    sampled_ids_in.bind_dynamic(0, BATCH_DYN)
    next_hidden.bind_dynamic(0, BATCH_DYN)
    batch = pl.tensor.dim(seq_lens, 0)
    max_blocks_per_seq = pl.tensor.dim(block_table, 0) // batch

    next_hidden = _token_embed_inline(sampled_ids_in, embed_weight, next_hidden)

    # ── Batch CHUNKING: the pipeline is padded to BATCH_PAD rows and the attention
    # kernel handles at most BATCH_PAD sequences per call, so a larger public batch
    # runs as consecutive row windows. Embed and sampling stay outside because both
    # already walk the whole public batch.
    #
    # The invocation-owned scratch_ready TaskId serializes each native PA invocation,
    # including reuse of the transfer and FFTS workspaces across row windows.
    # Reuse the stack's Q storage after the preceding window's final DCR.
    q_storage_rows = (_FWD_NLAYERS + 1) * BATCH_PAD
    q_storage = pl.create_tensor([q_storage_rows, HIDDEN], dtype=pl.FP32)
    num_chunks = (batch + BATCH_PAD - 1) // BATCH_PAD
    for chunk_idx in pl.range(num_chunks):
        chunk_row0 = pl.cast(chunk_idx * BATCH_PAD, pl.INDEX)
        chunk_rows = pl.min(BATCH_PAD, batch - chunk_row0)  # < BATCH_PAD on the tail window
        chunk_batch_rows = pl.cast(chunk_rows, pl.INDEX)
        chunk_rows_i32 = pl.cast(chunk_rows, pl.INT32)
        window_seq_lens = pl.slice(seq_lens, [chunk_batch_rows], [chunk_row0])
        window_slot_mapping = pl.slice(slot_mapping, [chunk_batch_rows], [chunk_row0])
        window_block_table = pl.slice(
            block_table, [chunk_batch_rows * max_blocks_per_seq], [chunk_row0 * max_blocks_per_seq],
        )

        cur = pl.create_tensor([BATCH_PAD, HIDDEN], dtype=pl.FP32)  # FP32 inter-layer carry (was BF16)
        prev_out_tid = pl.array.create(1, pl.TASK_ID)
        prev_out_tid[0] = pl.system.task_dummy(deps=[])
        for cb0 in pl.parallel(0, BATCH_PAD, BATCH_PAD):
            with pl.at(
                level=pl.Level.CORE_GROUP, name_hint="copy_hidden", allow_early_resolve=True
            ) as ch_tid:
                for ckb in pl.range(HIDDEN // RMSNORM_K_CHUNK):
                    ck0 = ckb * RMSNORM_K_CHUNK
                    # FIRST-layer boundary: cast the external BF16 embed input -> FP32 once,
                    # so every layer consumes FP32 hidden with no per-boundary round-trip.
                    # The read starts at this window's first public row; the pipeline row
                    # stays 0-based, and chunk_rows zero-fills the tail window's pad rows.
                    cur = pl.assemble(
                        cur,
                        pl.cast(
                            pl.fillpad(
                                pl.slice(
                                    next_hidden,
                                    [BATCH_PAD, RMSNORM_K_CHUNK],
                                    [chunk_row0 + cb0, ck0],
                                    valid_shape=[chunk_rows, RMSNORM_K_CHUNK],
                                ),
                                pad_value=pl.PadValue.zero,
                            ),
                            target_type=pl.FP32,
                        ),
                        [cb0, ck0],
                    )
            prev_out_tid[0] = ch_tid

        # ── Pre-loop x_gamma_0: layer 0's normed = cur_0 * gamma_0 (BF16). For layers 1+,
        # the per-layer normed is produced by the PREVIOUS layer's fused dcr_xgamma; only
        # layer 0 (whose cur comes from copy_hidden, not a dcr) needs this standalone task.
        normed = pl.create_tensor([BATCH_PAD, HIDDEN], dtype=pl.BF16)
        prev_normed_tid = pl.array.create(1, pl.TASK_ID)
        with pl.manual_scope():
            with pl.spmd(
                XG_BLOCKS,
                name_hint="x_gamma0",
                allow_early_resolve=True,
                deps=[prev_out_tid[0]],
            ) as xgamma_tid:
                xg_k0 = pl.tile.get_block_idx() * (HIDDEN // XG_BLOCKS)
                for kb in pl.pipeline(HIDDEN // RMSNORM_K_CHUNK // XG_BLOCKS, stage=2):
                    k0 = xg_k0 + kb * RMSNORM_K_CHUNK
                    x_chunk = cur[:, k0 : k0 + RMSNORM_K_CHUNK]
                    gamma = pl.slice(input_rms_weight, [1, RMSNORM_K_CHUNK], [0, k0])
                    xg = pl.col_expand_mul(x_chunk, gamma)
                    normed = pl.assemble(normed, pl.cast(xg, target_type=pl.BF16), [0, k0])
            prev_normed_tid[0] = xgamma_tid

        q_prime = pl.slice(q_storage, [BATCH_PAD, HIDDEN], [0, 0])
        q_seed_ready = pl.array.create(1, pl.TASK_ID)
        with pl.manual_scope():
            with pl.at(
                level=pl.Level.CORE_GROUP, name_hint="q_prime_seed", allow_early_resolve=True,
                deps=[scratch_ready[0]],
            ) as prime_tid:
                q_prime = _clear_q_accumulator(q_prime)
            q_seed_ready[0] = prime_tid

        for layer_idx in pl.range(_FWD_NLAYERS):
            q_current = pl.slice(q_storage, [BATCH_PAD, HIDDEN], [layer_idx * BATCH_PAD, 0])
            q_next = pl.slice(q_storage, [BATCH_PAD, HIDDEN], [(layer_idx + 1) * BATCH_PAD, 0])
            layer_next_hidden = pl.create_tensor([BATCH_PAD, HIDDEN], dtype=pl.FP32)  # FP32 layer output
            next_normed = pl.create_tensor([BATCH_PAD, HIDDEN], dtype=pl.BF16)  # next layer's x*gamma
            next_gamma_idx = pl.min(layer_idx + 1, _FWD_NLAYERS - 1)  # clamp: last layer's normed unused
            num_layers_actual = pl.tensor.dim(input_rms_weight, 0)
            layer_cache_rows = pl.tensor.dim(k_cache, 0) // NUM_KV_HEADS // num_layers_actual
            layer_cache_base_token_rows = layer_idx * layer_cache_rows
            q_norm_w = pl.slice(q_norm_weight, [1, HEAD_DIM], [layer_idx, 0])
            k_norm_w = pl.slice(k_norm_weight, [1, HEAD_DIM], [layer_idx, 0])
            cur = _decode_layer_dispatch(
                cur, input_rms_weight, wq, wk, wv, q_norm_w, k_norm_w,
                window_seq_lens, window_block_table, window_slot_mapping,
                rope_cos, rope_sin, k_cache, v_cache,
                score_transfer, probability_transfer, pv_transfer, ffts_workspace,
                scratch_ready, wo, w_gate, w_up, w_down, post_rms_weight,
                layer_next_hidden, normed, next_normed,
                layer_idx, next_gamma_idx, layer_cache_base_token_rows,
                prev_out_tid, prev_normed_tid, chunk_rows_i32,
                q_current, q_next, q_seed_ready, _FWD_NLAYERS,
            )
            normed = next_normed
        out = rms_lm_head_fp32(cur, final_norm_weight, lm_head_weight, out, chunk_row0, chunk_rows)
        # Gate the next window's first PA on this window's consolidated final
        # layer writer, matching the upstream window-serialization contract.
        scratch_ready[0] = prev_out_tid[0]
    return out, next_hidden


@pl.jit
def decode_fwd(  # noqa: PLR0913 -- public model ABI
    input_rms_weight: pl.Tensor,
    wq: pl.Tensor,
    wk: pl.Tensor,
    wv: pl.Tensor,
    q_norm_weight: pl.Tensor,
    k_norm_weight: pl.Tensor,
    seq_lens: pl.Tensor[[BATCH_DYN], pl.INT32],
    block_table: pl.Tensor[[D.block_table_flat], pl.INT32],
    slot_mapping: pl.Tensor[[BATCH_DYN], pl.INT32],
    rope_cos: pl.Tensor,
    rope_sin: pl.Tensor,
    wo: pl.Tensor,
    w_gate: pl.Tensor,
    w_up: pl.Tensor,
    w_down: pl.Tensor,
    post_rms_weight: pl.Tensor,
    final_norm_weight: pl.Tensor,
    lm_head_weight: pl.Tensor,
    embed_weight: pl.Tensor,
    sampled_ids_in: pl.Tensor[[BATCH_DYN, SAMPLED_IDS_PAD], pl.INT32],
    k_cache: pl.InOut[pl.Tensor[[KV_CACHE_ROWS_DYN, HEAD_DIM], pl.BF16]],
    v_cache: pl.InOut[pl.Tensor[[KV_CACHE_ROWS_DYN, HEAD_DIM], pl.BF16]],
    out: pl.Out[pl.Tensor[[BATCH_DYN, VOCAB], pl.FP32]],
    sampled_ids_out: pl.Out[pl.Tensor[[BATCH_DYN, SAMPLED_IDS_PAD], pl.INT32]],
    next_hidden: pl.Out[pl.Tensor[[BATCH_DYN, HIDDEN], pl.BF16]],
) -> None:
    out, next_hidden = _decode_fwd_body(
        input_rms_weight, wq, wk, wv,
        q_norm_weight, k_norm_weight,
        seq_lens, block_table, slot_mapping,
        rope_cos, rope_sin,
        wo, w_gate, w_up, w_down,
        post_rms_weight, final_norm_weight, lm_head_weight,
        embed_weight, sampled_ids_in,
        k_cache, v_cache,
        out, next_hidden,
    )
    sampled_ids_out.bind_dynamic(0, BATCH_DYN)
    sampled_ids_out = _greedy_sample_inline(out, sampled_ids_out)


@pl.jit
def decode_logits(
    input_rms_weight: pl.Tensor,
    wq: pl.Tensor,
    wk: pl.Tensor,
    wv: pl.Tensor,
    q_norm_weight: pl.Tensor,
    k_norm_weight: pl.Tensor,
    seq_lens: pl.Tensor[[BATCH_DYN], pl.INT32],
    block_table: pl.Tensor[[D.block_table_flat], pl.INT32],
    slot_mapping: pl.Tensor[[BATCH_DYN], pl.INT32],
    rope_cos: pl.Tensor,
    rope_sin: pl.Tensor,
    wo: pl.Tensor,
    w_gate: pl.Tensor,
    w_up: pl.Tensor,
    w_down: pl.Tensor,
    post_rms_weight: pl.Tensor,
    final_norm_weight: pl.Tensor,
    lm_head_weight: pl.Tensor,
    embed_weight: pl.Tensor,
    sampled_ids_in: pl.Tensor[[BATCH_DYN, SAMPLED_IDS_PAD], pl.INT32],
    k_cache: pl.InOut[pl.Tensor[[KV_CACHE_ROWS_DYN, HEAD_DIM], pl.BF16]],
    v_cache: pl.InOut[pl.Tensor[[KV_CACHE_ROWS_DYN, HEAD_DIM], pl.BF16]],
    out: pl.Out[pl.Tensor[[BATCH_DYN, VOCAB], pl.FP32]],
    next_hidden: pl.Out[pl.Tensor[[BATCH_DYN, HIDDEN], pl.BF16]],
) -> None:
    out, next_hidden = _decode_fwd_body(
        input_rms_weight, wq, wk, wv,
        q_norm_weight, k_norm_weight,
        seq_lens, block_table, slot_mapping,
        rope_cos, rope_sin,
        wo, w_gate, w_up, w_down,
        post_rms_weight, final_norm_weight, lm_head_weight,
        embed_weight, sampled_ids_in,
        k_cache, v_cache,
        out, next_hidden,
    )


@pl.jit
def decode_feedback_fwd(
    input_rms_weight: pl.Tensor,
    wq: pl.Tensor,
    wk: pl.Tensor,
    wv: pl.Tensor,
    q_norm_weight: pl.Tensor,
    k_norm_weight: pl.Tensor,
    seq_lens: pl.Tensor[[BATCH_DYN], pl.INT32],
    block_table: pl.Tensor[[D.block_table_flat], pl.INT32],
    slot_mapping: pl.Tensor[[BATCH_DYN], pl.INT32],
    rope_cos: pl.Tensor,
    rope_sin: pl.Tensor,
    wo: pl.Tensor,
    w_gate: pl.Tensor,
    w_up: pl.Tensor,
    w_down: pl.Tensor,
    post_rms_weight: pl.Tensor,
    final_norm_weight: pl.Tensor,
    lm_head_weight: pl.Tensor,
    embed_weight: pl.Tensor,
    sampled_ids_in: pl.Tensor[[BATCH_DYN, SAMPLED_IDS_PAD], pl.INT32],
    k_cache: pl.InOut[pl.Tensor[[KV_CACHE_ROWS_DYN, HEAD_DIM], pl.BF16]],
    v_cache: pl.InOut[pl.Tensor[[KV_CACHE_ROWS_DYN, HEAD_DIM], pl.BF16]],
    out: pl.Out[pl.Tensor[[BATCH_DYN, VOCAB], pl.FP32]],
    sampled_ids_out: pl.Out[pl.Tensor[[BATCH_DYN, SAMPLED_IDS_PAD], pl.INT32]],
    next_hidden: pl.Out[pl.Tensor[[BATCH_DYN, HIDDEN], pl.BF16]],
    host_ids: pl.Out[pl.Tensor[[BATCH_DYN, SAMPLED_IDS_PAD], pl.INT32]],
) -> None:
    out, next_hidden = _decode_fwd_body(
        input_rms_weight, wq, wk, wv,
        q_norm_weight, k_norm_weight,
        seq_lens, block_table, slot_mapping,
        rope_cos, rope_sin,
        wo, w_gate, w_up, w_down,
        post_rms_weight, final_norm_weight, lm_head_weight,
        embed_weight, sampled_ids_in,
        k_cache, v_cache,
        out, next_hidden,
    )
    sampled_ids_out.bind_dynamic(0, BATCH_DYN)
    sampled_ids_out = _greedy_sample_inline(out, sampled_ids_out)
    host_ids.bind_dynamic(0, BATCH_DYN)
    host_ids = mirror_sampled_ids_inline(sampled_ids_out, host_ids)


_CHUNK_NLAYERS = 8  # layers per decode_fwd_layers dispatch (chunked fused decode)


@pl.jit.inline(auto_scope=False)
def _decode_fwd_layers_body(  # noqa: PLR0913 — PyPTO-state chunk body
    hidden_states: pl.Tensor,
    input_rms_weight: pl.Tensor,
    wq: pl.Tensor,
    wk: pl.Tensor,
    wv: pl.Tensor,
    q_norm_weight: pl.Tensor,
    k_norm_weight: pl.Tensor,
    seq_lens: pl.Tensor,
    block_table: pl.Tensor,
    slot_mapping: pl.Tensor,
    rope_cos: pl.Tensor,
    rope_sin: pl.Tensor,
    k_cache: pl.InOut[pl.Tensor[[KV_CACHE_ROWS_DYN, HEAD_DIM], pl.BF16]],
    v_cache: pl.InOut[pl.Tensor[[KV_CACHE_ROWS_DYN, HEAD_DIM], pl.BF16]],
    wo: pl.Tensor,
    w_gate: pl.Tensor,
    w_up: pl.Tensor,
    w_down: pl.Tensor,
    post_rms_weight: pl.Tensor,
    out: pl.Tensor,
    score_transfer: pl.Tensor[[PA_TRANSFER_ROWS, PA_STACK_TOKENS], pl.FP32],
    probability_transfer: pl.Tensor[[PA_TRANSFER_ROWS, PA_STACK_TOKENS], pl.BF16],
    pv_transfer: pl.Tensor[[PA_TRANSFER_ROWS, HEAD_DIM], pl.FP32],
    ffts_workspace: pl.Tensor[[PA_FFTS_WORKSPACE_ELEMENTS], pl.INT64],
    scratch_ready: pl.Array[1, pl.TASK_ID],
):
    # Fused B16 decode of _CHUNK_NLAYERS consecutive layers, output = hidden
    # (NO LM head). Dynamic public batching is provided by decode_fwd.
    # Used to run all 40 layers in a few dispatches instead of one — a single 40-layer
    # dispatch exceeds the device AICPU stream-sync timeout (PLATFORM_STREAM_SYNC_TIMEOUT
    # _MS=2000ms). Each layer's output is made visible to the next by _decode_layer's
    # out_consolidate (the fused-decode dependency fix). The caller passes the weight /
    # KV-cache SLICES for the chunk's layers (stacked [_CHUNK_NLAYERS*dim, ...]); the body
    # indexes them with layer_idx 0.._CHUNK_NLAYERS-1.
    # FP32 inter-layer carry (matches _decode_layer's FP32-carry signature). The
    # chunk input/output hidden are BF16 (host passes BF16 between chunks), so cast
    # BF16->FP32 at the chunk head (copy_hidden) and FP32->BF16 at the tail (copy_out),
    # mirroring decode_fwd's embed-in / lm-head-in casts. (Without these the BF16 cur
    # hits _decode_layer's FP32 x_gamma/rms_recip -> ptoas bfloat16 type error.)
    batch = pl.tensor.dim(seq_lens, 0)
    # Layer-chunk entry: STATIC BATCH_PAD-row hidden in/out, so it serves one
    # window (rows 0..batch). Public batches above BATCH_PAD are decode_fwd's job.
    batch_i32 = pl.cast(batch, pl.INT32)
    batch_rows = pl.cast(batch, pl.INDEX)
    max_blocks_per_seq = pl.tensor.dim(block_table, 0) // batch
    window_seq_lens = pl.slice(seq_lens, [batch_rows], [0])
    window_slot_mapping = pl.slice(slot_mapping, [batch_rows], [0])
    window_block_table = pl.slice(block_table, [batch_rows * max_blocks_per_seq], [0])
    cur = pl.create_tensor([BATCH_PAD, HIDDEN], dtype=pl.FP32)
    prev_out_tid = pl.array.create(1, pl.TASK_ID)
    prev_out_tid[0] = pl.system.task_dummy(deps=[])
    for cb0 in pl.parallel(0, BATCH_PAD, BATCH_PAD):
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="copy_hidden") as ch_tid:
            for ckb in pl.range(HIDDEN // RMSNORM_K_CHUNK):
                ck0 = ckb * RMSNORM_K_CHUNK
                cur = pl.assemble(
                    cur,
                    pl.cast(
                        pl.slice(hidden_states, [BATCH_PAD, RMSNORM_K_CHUNK], [cb0, ck0]),
                        target_type=pl.FP32,
                    ),
                    [cb0, ck0],
                )
        prev_out_tid[0] = ch_tid

    # Pre-loop x_gamma_0: chunk layer 0's normed = cur * gamma_0 (mirrors decode_fwd).
    normed = pl.create_tensor([BATCH_PAD, HIDDEN], dtype=pl.BF16)
    prev_normed_tid = pl.array.create(1, pl.TASK_ID)
    with pl.manual_scope():
        with pl.spmd(
            XG_BLOCKS,
            name_hint="x_gamma0",
            allow_early_resolve=True,
            deps=[prev_out_tid[0]],
        ) as xgamma_tid:
            xg_k0 = pl.tile.get_block_idx() * (HIDDEN // XG_BLOCKS)
            for kb in pl.pipeline(HIDDEN // RMSNORM_K_CHUNK // XG_BLOCKS, stage=2):
                k0 = xg_k0 + kb * RMSNORM_K_CHUNK
                x_chunk = cur[:, k0 : k0 + RMSNORM_K_CHUNK]
                gamma = pl.slice(input_rms_weight, [1, RMSNORM_K_CHUNK], [0, k0])
                xg = pl.col_expand_mul(x_chunk, gamma)
                normed = pl.assemble(normed, pl.cast(xg, target_type=pl.BF16), [0, k0])
        prev_normed_tid[0] = xgamma_tid

    # Keep all Q views owned by this row window until the stack is complete.
    q_storage_rows = (_CHUNK_NLAYERS + 1) * BATCH_PAD
    q_storage = pl.create_tensor([q_storage_rows, HIDDEN], dtype=pl.FP32)
    q_prime = pl.slice(q_storage, [BATCH_PAD, HIDDEN], [0, 0])
    q_seed_ready = pl.array.create(1, pl.TASK_ID)
    with pl.manual_scope():
        with pl.at(
            level=pl.Level.CORE_GROUP, name_hint="q_prime_seed", allow_early_resolve=True,
        ) as prime_tid:
            q_prime = _clear_q_accumulator(q_prime)
        q_seed_ready[0] = prime_tid

    for i in pl.range(_CHUNK_NLAYERS):
        q_current = pl.slice(q_storage, [BATCH_PAD, HIDDEN], [i * BATCH_PAD, 0])
        q_next = pl.slice(q_storage, [BATCH_PAD, HIDDEN], [(i + 1) * BATCH_PAD, 0])
        next_hidden = pl.create_tensor([BATCH_PAD, HIDDEN], dtype=pl.FP32)
        next_normed = pl.create_tensor([BATCH_PAD, HIDDEN], dtype=pl.BF16)
        next_gamma_idx = pl.min(i + 1, _CHUNK_NLAYERS - 1)
        layer_cache_rows = pl.tensor.dim(k_cache, 0) // NUM_KV_HEADS // pl.tensor.dim(input_rms_weight, 0)
        layer_cache_base_token_rows = i * layer_cache_rows
        q_norm_w = pl.slice(q_norm_weight, [1, HEAD_DIM], [i, 0])
        k_norm_w = pl.slice(k_norm_weight, [1, HEAD_DIM], [i, 0])
        cur = _decode_layer_dispatch(
            cur,
            input_rms_weight,
            wq,
            wk,
            wv,
            q_norm_w,
            k_norm_w,
            window_seq_lens,
            window_block_table,
            window_slot_mapping,
            rope_cos,
            rope_sin,
            k_cache,
            v_cache,
            score_transfer,
            probability_transfer,
            pv_transfer,
            ffts_workspace,
            scratch_ready,
            wo,
            w_gate,
            w_up,
            w_down,
            post_rms_weight,
            next_hidden,
            normed,
            next_normed,
            i,
            next_gamma_idx,
            layer_cache_base_token_rows,
            prev_out_tid,
            prev_normed_tid,
            batch_i32,
            q_current, q_next, q_seed_ready, _CHUNK_NLAYERS,
        )
        normed = next_normed
    for ob0 in pl.parallel(0, BATCH_PAD, BATCH_PAD):
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="copy_out"):
            for okb in pl.range(HIDDEN // RMSNORM_K_CHUNK):
                ok0 = okb * RMSNORM_K_CHUNK
                out = pl.assemble(
                    out,
                    pl.cast(pl.slice(cur, [BATCH_PAD, RMSNORM_K_CHUNK], [ob0, ok0]), target_type=pl.BF16),
                    [ob0, ok0],
                )
    return out


@pl.jit
def decode_fwd_layers(  # noqa: PLR0913 -- public model ABI
    hidden_states: pl.Tensor,
    input_rms_weight: pl.Tensor,
    wq: pl.Tensor,
    wk: pl.Tensor,
    wv: pl.Tensor,
    q_norm_weight: pl.Tensor,
    k_norm_weight: pl.Tensor,
    seq_lens: pl.Tensor,
    block_table: pl.Tensor,
    slot_mapping: pl.Tensor,
    rope_cos: pl.Tensor,
    rope_sin: pl.Tensor,
    wo: pl.Tensor,
    w_gate: pl.Tensor,
    w_up: pl.Tensor,
    w_down: pl.Tensor,
    post_rms_weight: pl.Tensor,
    k_cache: pl.InOut[pl.Tensor[[KV_CACHE_ROWS_DYN, HEAD_DIM], pl.BF16]],
    v_cache: pl.InOut[pl.Tensor[[KV_CACHE_ROWS_DYN, HEAD_DIM], pl.BF16]],
    out: pl.Out[pl.Tensor],
) -> None:
    score_transfer = pl.create_tensor([PA_TRANSFER_ROWS, PA_STACK_TOKENS], dtype=pl.FP32)
    probability_transfer = pl.create_tensor([PA_TRANSFER_ROWS, PA_STACK_TOKENS], dtype=pl.BF16)
    pv_transfer = pl.create_tensor([PA_TRANSFER_ROWS, HEAD_DIM], dtype=pl.FP32)
    ffts_workspace = pl.create_tensor([PA_FFTS_WORKSPACE_ELEMENTS], dtype=pl.INT64)
    # The first PA does not reuse scratch; its invalid carry is omitted from the
    # generated dependency list.  Subsequent carries come from flagged PA tasks.
    scratch_ready = pl.array.create(1, pl.TASK_ID)
    _decode_fwd_layers_body(
        hidden_states,
        input_rms_weight,
        wq,
        wk,
        wv,
        q_norm_weight,
        k_norm_weight,
        seq_lens,
        block_table,
        slot_mapping,
        rope_cos,
        rope_sin,
        k_cache,
        v_cache,
        wo,
        w_gate,
        w_up,
        w_down,
        post_rms_weight,
        out,
        score_transfer,
        probability_transfer,
        pv_transfer,
        ffts_workspace,
        scratch_ready,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Inputs / golden / driver — same data dir layout as qwen3_v4.py.
# ──────────────────────────────────────────────────────────────────────────────

INPUT_NAMES = (
    "hidden_states",
    "input_rms_weight",
    "wq",
    "wk",
    "wv",
    "q_norm_weight",
    "k_norm_weight",
    "seq_lens",
    "block_table",
    "slot_mapping",
    "rope_cos",
    "rope_sin",
    "wo",
    "w_gate",
    "w_up",
    "w_down",
    "post_rms_weight",
    "k_cache",
    "v_cache",
)


def load_inputs(data_in_dir: Path) -> list[torch.Tensor]:
    return [torch.load(data_in_dir / f"{name}.pt", weights_only=True) for name in INPUT_NAMES]


def _paged_block_table_slot_mapping(seq_lens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Identity paging for the standalone harness: batch b's logical blocks map to
    physical pages [b*DECODE_MAX_BLOCKS_PER_SEQ .. ]; slot_mapping[b] is the current
    token's (pos=seq_len-1) physical row. Mirrors the serving runner's layout."""
    rows = seq_lens.shape[0]
    block_table = torch.arange(rows * DECODE_MAX_BLOCKS_PER_SEQ, dtype=torch.int32)
    slot_mapping = torch.empty(rows, dtype=torch.int32)
    for b in range(rows):
        pos = int(seq_lens[b].item()) - 1
        logical_block = pos // BLOCK_SIZE
        phys_page = b * DECODE_MAX_BLOCKS_PER_SEQ + logical_block
        slot_mapping[b] = phys_page * BLOCK_SIZE + (pos % BLOCK_SIZE)
    return block_table, slot_mapping


def _decode_smoke_inputs(batch: int = BATCH_PAD + 1, layers: int = 1) -> list[torch.Tensor]:
    """Production-decode shapes with a non-empty tail window and the selected layer stack.

    Only shapes and dtypes are consumed by compile-only smoke.  ``batch=17`` is
    deliberate: it traces ``decode_fwd``'s dynamic public-batch path as one full
    16-row window plus a one-row tail, matching the entry delegated to by the
    serving HOST wrapper.
    """
    cache_rows = layers * batch * DECODE_MAX_BLOCKS_PER_SEQ * NUM_KV_HEADS * BLOCK_SIZE
    return [
        torch.empty([layers, HIDDEN], dtype=torch.float32),
        torch.empty([layers * HIDDEN, HIDDEN], dtype=torch.bfloat16),
        torch.empty([layers * HIDDEN, KV_HIDDEN], dtype=torch.bfloat16),
        torch.empty([layers * HIDDEN, KV_HIDDEN], dtype=torch.bfloat16),
        torch.empty([layers, HEAD_DIM], dtype=torch.float32),
        torch.empty([layers, HEAD_DIM], dtype=torch.float32),
        torch.empty([batch], dtype=torch.int32),
        torch.empty([batch * DECODE_MAX_BLOCKS_PER_SEQ], dtype=torch.int32),
        torch.empty([batch], dtype=torch.int32),
        torch.empty([MAX_SEQ, HEAD_DIM], dtype=torch.float32),
        torch.empty([MAX_SEQ, HEAD_DIM], dtype=torch.float32),
        torch.empty([layers * HIDDEN, HIDDEN], dtype=torch.bfloat16),
        torch.empty([layers * HIDDEN, INTERMEDIATE], dtype=torch.bfloat16),
        torch.empty([layers * HIDDEN, INTERMEDIATE], dtype=torch.bfloat16),
        torch.empty([layers * INTERMEDIATE, HIDDEN], dtype=torch.bfloat16),
        torch.empty([layers, HIDDEN], dtype=torch.float32),
        torch.empty([1, HIDDEN], dtype=torch.float32),
        torch.empty([VOCAB, HIDDEN], dtype=torch.bfloat16),
        torch.empty([VOCAB, HIDDEN], dtype=torch.bfloat16),
        torch.empty([batch, SAMPLED_IDS_PAD], dtype=torch.int32),
        torch.empty([cache_rows, HEAD_DIM], dtype=torch.bfloat16),
        torch.empty([cache_rows, HEAD_DIM], dtype=torch.bfloat16),
        torch.empty([batch, VOCAB], dtype=torch.float32),
        torch.empty([batch, SAMPLED_IDS_PAD], dtype=torch.int32),
        torch.empty([batch, HIDDEN], dtype=torch.bfloat16),
    ]


def _backend_type(platform: str) -> BackendType:
    if platform not in PA_SUPPORTED_PLATFORMS:
        raise ValueError(f"Qwen decode attention does not support platform {platform!r}")
    return BackendType.Ascend910


def _layer_graph_context():
    """Select the runtime ABI for standalone layer-Graph validation."""
    if USE_LAYER_GRAPH:
        return passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH)
    return nullcontext()


# ──────────────────────────────────────────────────────────────────────────────
# Random fixtures for one/two-layer goldens and one-layer full-decode validation.
#
# Fixture scales are chosen so the (unnormalized) residual-stream output stays
# O(1) and attention is well conditioned: large output magnitudes make the bf16
# output fail rtol=3e-3 (one bf16 ULP then exceeds the relative tolerance), and a
# zero-mean / near-uniform attention drives the kernel's bf16-exp / bf16-matmul
# attention away from an fp32 reference. So past KV is small (current qk-normed
# token dominates the softmax) and V carries a nonzero mean (stable attention
# average), while wo / w_down are extra-small (modest residual perturbations).
# ──────────────────────────────────────────────────────────────────────────────

_REF_ATTN_SCALE = 1.0 / (HEAD_DIM**0.5)


def _bf16(t: torch.Tensor) -> torch.Tensor:
    """Round through bf16 then back to fp32 — emulates a kernel ``pl.cast(BF16)``."""
    return t.to(torch.bfloat16).to(torch.float32)


def _rmsnorm_inv(x: torch.Tensor) -> torch.Tensor:
    """1/sqrt(mean(x^2, last) + eps), keepdim — the kernel's deferred denominator."""
    return torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + EPS)


def _rope_half(vec: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Kernel RoPE (NeoX half-split): rot_lo = lo*cos_lo - hi*sin_lo ; rot_hi = hi*cos_hi + lo*sin_hi."""
    lo, hi = vec[..., :HALF_DIM], vec[..., HALF_DIM:]
    cos_lo, cos_hi = cos[..., :HALF_DIM], cos[..., HALF_DIM:]
    sin_lo, sin_hi = sin[..., :HALF_DIM], sin[..., HALF_DIM:]
    return torch.cat([lo * cos_lo - hi * sin_lo, hi * cos_hi + lo * sin_hi], dim=-1)


def random_inputs(
    full_seq: bool = False,
    seed: int = 1234,
    batch: int = BATCH_PAD,
    seq_lens_values: list[int] | None = None,
) -> dict[str, torch.Tensor]:
    """Deterministic random fixture (name -> tensor) for decode_fwd_layers (N==1).

    full_seq: set every sequence length to MAX_SEQ (full KV cache) for a stable,
    maximum-load performance run; otherwise sample varied lengths in [1, MAX_SEQ].
    batch: public batch — sizes the per-row tensors and the paged pool. Above
    BATCH_PAD it is only meaningful for decode_fwd, which chunks internally.
    """
    g = torch.Generator().manual_seed(seed)

    def rn(shape, std=1.0, bias=0.0):
        return torch.empty(shape).normal_(0.0, std, generator=g) + bias

    if full_seq and seq_lens_values is not None:
        raise ValueError("full_seq and seq_lens_values are mutually exclusive")
    if seq_lens_values is not None:
        if len(seq_lens_values) != batch or any(not 1 <= value <= MAX_SEQ for value in seq_lens_values):
            raise ValueError(f"seq_lens_values must contain {batch} integers in [1, {MAX_SEQ}]")
        seq_lens = torch.tensor(seq_lens_values, dtype=torch.int32)
    elif full_seq:
        seq_lens = torch.full([batch], MAX_SEQ, dtype=torch.int32)
    else:
        seq_lens = torch.randint(1, MAX_SEQ + 1, (batch,), generator=g, dtype=torch.int32)
    cache_rows = batch * DECODE_MAX_BLOCKS_PER_SEQ * NUM_KV_HEADS * BLOCK_SIZE

    # Paged block_table / slot_mapping (identity paging) for the PAGED KV pool the
    # kernel reads — k_cache/v_cache below are sized as the paged pool (CACHE_ROWS).
    block_table, slot_mapping = _paged_block_table_slot_mapping(seq_lens)

    # Proper NeoX half-split RoPE tables (cols [0:64] and [64:128] duplicated).
    posv = torch.arange(MAX_SEQ).float().unsqueeze(1)
    inv_freq = 1.0 / (1.0e4 ** (torch.arange(0, HALF_DIM).float() / HALF_DIM))
    ang = posv * inv_freq.unsqueeze(0)
    rope_cos = torch.cat([ang.cos(), ang.cos()], dim=1).float()
    rope_sin = torch.cat([ang.sin(), ang.sin()], dim=1).float()

    # The flat cache buffers represent BSND bytes: [page, token, kv_head, dim].
    return {
        "hidden_states": rn([batch, HIDDEN], 1.0).to(torch.bfloat16),
        "input_rms_weight": rn([1, HIDDEN], 0.1, 1.0).float(),
        "wq": rn([HIDDEN, HIDDEN], 0.02).to(torch.bfloat16),
        "wk": rn([HIDDEN, KV_HIDDEN], 0.02).to(torch.bfloat16),
        "wv": rn([HIDDEN, KV_HIDDEN], 0.02).to(torch.bfloat16),
        "q_norm_weight": rn([1, HEAD_DIM], 0.1, 1.0).float(),
        "k_norm_weight": rn([1, HEAD_DIM], 0.1, 1.0).float(),
        "seq_lens": seq_lens,
        "block_table": block_table,
        "slot_mapping": slot_mapping,
        "rope_cos": rope_cos,
        "rope_sin": rope_sin,
        "k_cache": rn([cache_rows, HEAD_DIM], 0.01).to(torch.bfloat16),
        "v_cache": rn([cache_rows, HEAD_DIM], 0.02, 0.3).to(torch.bfloat16),
        "wo": rn([HIDDEN, HIDDEN], 0.0006).to(torch.bfloat16),
        "w_gate": rn([HIDDEN, INTERMEDIATE], 0.02).to(torch.bfloat16),
        "w_up": rn([HIDDEN, INTERMEDIATE], 0.02).to(torch.bfloat16),
        "w_down": rn([INTERMEDIATE, HIDDEN], 0.0004).to(torch.bfloat16),
        "post_rms_weight": rn([1, HIDDEN], 0.1, 1.0).float(),
    }


def _golden_decode_layer_fp32(values: dict) -> torch.Tensor:
    """Return one Qwen3 decode layer's FP32 residual and update its KV cache.

    Mirrors decode_fwd_layers (N==1) / _decode_layer at layer_idx 0: RMSNorm ->
    Q/K/V proj -> per-head QK-norm -> RoPE -> KV-cache write at pos=seq_len-1 -> GQA
    flash attention over [0, seq_len) -> out_proj -> residual -> post-RMSNorm ->
    SwiGLU MLP -> residual. The deferred input-RMSNorm inv_rms and the QK-norm
    control scale cancel to the standard math (QK-norm is scale-invariant).

    The inter-layer hidden is carried in FP32 now: the residual stream (h1, out)
    stays FP32 with NO intermediate bf16 rounding; only the chunk boundary casts
    (BF16 embed-in at copy_hidden, FP32->BF16 hidden-out at copy_out) round. So the
    only bf16 cast points are normed, the QKV inputs, q/k/v cache, attn_out, the
    gate/up input, the SwiGLU output, and the final copy_out — NOT the residual add.
    """
    batch = values["hidden_states"].shape[0]
    x = values["hidden_states"].float()  # [B,H], residual source
    gamma_in = values["input_rms_weight"].float()[0]  # [H]
    partial_sq = torch.zeros([batch, 1], dtype=torch.float32)
    for k0 in range(0, HIDDEN, RMSNORM_K_CHUNK):
        partial_sq += x[:, k0:k0 + RMSNORM_K_CHUNK].square().sum(dim=-1, keepdim=True)
    inv_rms = torch.reciprocal(torch.sqrt(partial_sq * HIDDEN_INV + EPS))

    normed = _bf16(x * gamma_in)  # bf16 normed (no inv_rms yet)

    def project(weight: torch.Tensor) -> torch.Tensor:
        # Match the FP32 chunk accumulation and ordered split-K reduction
        # before the cache's BF16 rounding boundary.
        parts = []
        for base in range(0, HIDDEN, QKV_K_SLICE):
            partial = torch.zeros([batch, weight.shape[1]], dtype=torch.float32)
            for k0 in range(base, base + QKV_K_SLICE, TK):
                partial += normed[:, k0:k0 + TK] @ weight[k0:k0 + TK].float()
            parts.append(partial)
        result = parts[0]
        for partial in parts[1:]:
            result = result + partial
        return result

    q_proj = project(values["wq"])
    k_proj = project(values["wk"])
    v_proj = project(values["wv"])

    qn = values["q_norm_weight"].float()[0]
    kn = values["k_norm_weight"].float()[0]
    qh = (q_proj * inv_rms).reshape(batch, NUM_HEADS, HEAD_DIM)
    qh = qh * _rmsnorm_inv(qh) * qn  # per-head QK-norm
    kh = (k_proj * inv_rms).reshape(batch, NUM_KV_HEADS, HEAD_DIM)
    kh = kh * _rmsnorm_inv(kh) * kn
    v_heads = (v_proj * inv_rms).reshape(batch, NUM_KV_HEADS, HEAD_DIM)

    seq_lens = values["seq_lens"]
    block_table = values["block_table"]
    rope_cos = values["rope_cos"].float()
    rope_sin = values["rope_sin"].float()
    k_cache = values["k_cache"].view(-1, KV_HIDDEN).float()
    v_cache = values["v_cache"].view(-1, KV_HIDDEN).float()

    attn_out = torch.zeros(batch, HIDDEN)
    for b in range(batch):
        slen = int(seq_lens[b].item())
        p = slen - 1
        cos_p, sin_p = rope_cos[p], rope_sin[p]
        q_b = _bf16(_rope_half(qh[b], cos_p, sin_p))  # [40,128] current Q (bf16)
        k_cur = _bf16(_rope_half(kh[b], cos_p, sin_p))  # [8,128] current K (bf16)
        v_cur = _bf16(v_heads[b])  # [8,128]
        # BSND slot mapping addresses a token row containing every KV head.
        slot = int(values["slot_mapping"][b].item())
        values["k_cache"].view(-1, NUM_KV_HEADS, HEAD_DIM)[slot].copy_(k_cur)
        values["v_cache"].view(-1, NUM_KV_HEADS, HEAD_DIM)[slot].copy_(v_cur)
        n_blocks = (slen + BLOCK_SIZE - 1) // BLOCK_SIZE
        for kvh in range(NUM_KV_HEADS):
            # Each physical page is [BLOCK_SIZE, KV_HIDDEN] in BSND order.
            k_lane = torch.empty(slen, HEAD_DIM)
            v_lane = torch.empty(slen, HEAD_DIM)
            for sb in range(n_blocks):
                pbid = int(block_table[b * DECODE_MAX_BLOCKS_PER_SEQ + sb].item())
                row = pbid * BLOCK_SIZE
                col = kvh * HEAD_DIM
                lo = sb * BLOCK_SIZE
                blk = min(BLOCK_SIZE, slen - lo)
                k_lane[lo : lo + blk] = k_cache[row : row + blk, col : col + HEAD_DIM]
                v_lane[lo : lo + blk] = v_cache[row : row + blk, col : col + HEAD_DIM]
            k_lane[p] = k_cur[kvh]  # current token (kernel writes it first)
            v_lane[p] = v_cur[kvh]
            for j in range(Q_PER_KV):
                hq = kvh * Q_PER_KV + j
                scores = (q_b[hq].unsqueeze(0) * k_lane).sum(-1) * _REF_ATTN_SCALE
                w = torch.softmax(scores, dim=-1)
                attn_out[b, hq * HEAD_DIM : (hq + 1) * HEAD_DIM] = (w.unsqueeze(-1) * v_lane).sum(0)
    attn_out = _bf16(attn_out)

    attn_proj = attn_out @ values["wo"].float()  # out_proj (FP32)
    h1 = x + attn_proj  # raw residual (FP32, NOT bf16-rounded)
    post_gamma = values["post_rms_weight"].float()[0]
    post_inv = _rmsnorm_inv(h1)  # deferred into silu (FP32 h1)
    mlp_in = _bf16(h1 * post_gamma)  # gamma before inv_rms
    gate = mlp_in @ values["w_gate"].float()
    up = mlp_in @ values["w_up"].float()
    sg = gate * post_inv
    su = up * post_inv
    mlp = _bf16(sg * torch.sigmoid(sg) * su)  # SwiGLU
    down = mlp @ values["w_down"].float()
    # FP32-carry residual: out = down + h1 in FP32 (no per-layer bf16(h1) rounding);
    # the single FP32->BF16 round is decode_fwd_layers' copy_out at the chunk tail.
    return down + h1


def golden_decode_layer(values: dict) -> None:
    """Reference a layer stack with FP32 residual carry and a BF16 chunk output."""
    layers = values["input_rms_weight"].shape[0]
    hidden = values["hidden_states"]
    shared = {"hidden_states", "seq_lens", "block_table", "slot_mapping", "rope_cos", "rope_sin"}
    for layer in range(layers):
        inputs = {name: values[name] for name in INPUT_NAMES}
        for name in INPUT_NAMES:
            if name not in shared:
                rows = values[name].shape[0] // layers
                inputs[name] = values[name][layer * rows:(layer + 1) * rows]
        inputs["hidden_states"] = hidden
        hidden = _golden_decode_layer_fp32(inputs)
    values["out"] = hidden.to(torch.bfloat16)


def _build_specs(inputs: dict) -> list:
    """TensorSpec list in decode_fwd_layers parameter order, from a fixture dict."""
    from golden import TensorSpec  # repo root added to sys.path in __main__

    specs = [
        TensorSpec(name, list(inputs[name].shape), inputs[name].dtype, init_value=inputs[name])
        for name in INPUT_NAMES
    ]
    specs.append(TensorSpec("out", [BATCH_PAD, HIDDEN], torch.bfloat16))
    return specs


def _compare_decode_cache(actual, expected, *, inputs, **kwargs):
    """Check appended BF16 tokens numerically and untouched cache bytes exactly."""
    from golden import ratio_allclose

    slots = inputs["slot_mapping"].to(torch.int64).clamp_min(0)
    active_rows = (slots[:, None] * NUM_KV_HEADS + torch.arange(NUM_KV_HEADS)).flatten().unique()
    layers = inputs["input_rms_weight"].shape[0]
    layer_rows = actual.shape[0] // layers
    active_rows = (active_rows[None, :] + torch.arange(layers)[:, None] * layer_rows).flatten().unique()
    # CPU and Cube FP32 reductions can straddle a BF16 midpoint. One BF16
    # relative ULP covers that rounding boundary for appended tokens only.
    compare = ratio_allclose(atol=0.0, rtol=1.0 / 128, max_error_ratio=0.0)
    ok, detail = compare(actual[active_rows], expected[active_rows], inputs=inputs, **kwargs)
    if not ok:
        return False, detail
    untouched = torch.ones(actual.shape[0], dtype=torch.bool)
    untouched[active_rows] = False
    if not torch.equal(actual[untouched].view(torch.uint8), expected[untouched].view(torch.uint8)):
        return False, "    cache bytes outside slot_mapping were modified"
    return True, ""


def _validate_decode_observation(logits, sampled_ids, reference_logits, label: str) -> None:
    """Check every logit and permit greedy variation only within the reference rounding margin."""
    from golden import ratio_allclose

    if logits.dtype != torch.float32 or not torch.isfinite(logits).all():
        raise AssertionError(f"{label}: logits must be finite FP32")
    compare = ratio_allclose(atol=5e-2, rtol=5e-2, max_error_ratio=0.0)
    ok, detail = compare(
        logits, reference_logits, actual_outputs={}, expected_outputs={}, inputs={}, rtol=5e-2, atol=5e-2,
    )
    if not ok:
        raise AssertionError(f"{label}: logits exceed forward reference tolerance: {detail}")
    greedy = logits.argmax(-1)
    if not torch.equal(sampled_ids[:, 0].to(torch.int64), greedy):
        raise AssertionError(f"{label}: sampled IDs do not match logits argmax")
    reference_max = reference_logits.max(-1).values
    selected = reference_logits.gather(-1, greedy[:, None]).squeeze(-1)
    if not torch.isclose(selected, reference_max, rtol=5e-2, atol=5e-2).all():
        raise AssertionError(f"{label}: greedy IDs exceed reference rounding margin")


@pl.jit.host
def _feedback_validation_host(
    input_rms_weight: pl.Tensor,
    wq: pl.Tensor,
    wk: pl.Tensor,
    wv: pl.Tensor,
    q_norm_weight: pl.Tensor,
    k_norm_weight: pl.Tensor,
    seq_lens: pl.Tensor,
    block_table: pl.Tensor,
    slot_mapping: pl.Tensor,
    rope_cos: pl.Tensor,
    rope_sin: pl.Tensor,
    wo: pl.Tensor,
    w_gate: pl.Tensor,
    w_up: pl.Tensor,
    w_down: pl.Tensor,
    post_rms_weight: pl.Tensor,
    final_norm_weight: pl.Tensor,
    lm_head_weight: pl.Tensor,
    embed_weight: pl.Tensor,
    sampled_ids_in: pl.Tensor,
    k_cache: pl.InOut[pl.Tensor],
    v_cache: pl.InOut[pl.Tensor],
    sampled_ids_out: pl.InOut[pl.Tensor],
    host_ids: pl.InOut[pl.Tensor],
    out: pl.Out[pl.Tensor],
    next_hidden: pl.Out[pl.Tensor],
) -> None:
    # InOut uploads distinct device sentinels; the production Out ABI does not upload host initializers.
    decode_feedback_fwd(
        input_rms_weight, wq, wk, wv,
        q_norm_weight, k_norm_weight,
        seq_lens, block_table, slot_mapping,
        rope_cos, rope_sin,
        wo, w_gate, w_up, w_down,
        post_rms_weight, final_norm_weight, lm_head_weight,
        embed_weight, sampled_ids_in,
        k_cache, v_cache,
        out, sampled_ids_out, next_hidden, host_ids,
        worker=0,
    )


def _golden_decode_logits(values: dict) -> None:
    """Reference embedding, one decode layer and final logits."""
    hidden = values["embed_weight"][values["sampled_ids_in"][:, 0].long()]
    reference = dict(values, hidden_states=hidden)
    hidden = _golden_decode_layer_fp32(reference)
    normed = hidden * _rmsnorm_inv(hidden) * values["final_norm_weight"].float()
    values["out"] = normed @ values["lm_head_weight"].float().t()
    values["next_hidden"] = reference["hidden_states"].clone()


def _golden_decode_sampling(values: dict) -> None:
    """Reference one decode layer and greedy sampling."""
    _golden_decode_logits(values)
    values["sampled_ids_out"] = torch.zeros_like(values["sampled_ids_out"])
    values["sampled_ids_out"][:, 0] = values["out"].argmax(-1).to(torch.int32)


def _golden_decode_feedback(values: dict) -> None:
    """Reference one decode layer, sampling and its complete token mirror."""
    _golden_decode_sampling(values)
    values["host_ids"] = values["sampled_ids_out"].clone()


def _compare_feedback_ids(actual, expected, *, actual_outputs, expected_outputs, **kwargs):
    """Validate sampling and padding, including the full Host mirror for feedback."""
    _validate_decode_observation(
        actual_outputs["out"], actual_outputs["sampled_ids_out"], expected_outputs["out"], "feedback",
    )
    if "host_ids" in expected_outputs and not torch.equal(actual_outputs["host_ids"], actual_outputs["sampled_ids_out"]):
        return False, "Host token mirror differs from sampled IDs"
    if not torch.equal(actual_outputs["sampled_ids_out"][:, 1:], expected_outputs["sampled_ids_out"][:, 1:]):
        return False, "Sampled token padding differs from the reference"
    return True, ""


def _composed_decode_inputs(seed: int, batch: int, *, layer_inputs: dict | None = None) -> dict:
    """Build distinct token rows and private KV for composed decode validation."""
    inputs = (random_inputs(seed=seed, batch=batch, seq_lens_values=[1] * batch)
              if layer_inputs is None else dict(layer_inputs))
    hidden = inputs.pop("hidden_states")
    generator = torch.Generator().manual_seed(seed)
    inputs["final_norm_weight"] = torch.ones((1, HIDDEN), dtype=torch.float32)
    inputs["lm_head_weight"] = torch.randn((VOCAB, HIDDEN), generator=generator).to(torch.bfloat16) * 0.02
    inputs["out"] = torch.full((batch, VOCAB), float("nan"), dtype=torch.float32)
    inputs["embed_weight"] = torch.zeros((VOCAB, HIDDEN), dtype=torch.bfloat16)
    token_count = min(batch, REAL_VOCAB)
    if layer_inputs is None:
        hidden = torch.randn((token_count, HIDDEN), generator=generator).to(torch.bfloat16)
    inputs["embed_weight"][:token_count] = hidden[:token_count]
    inputs["sampled_ids_in"] = torch.zeros((batch, SAMPLED_IDS_PAD), dtype=torch.int32)
    inputs["sampled_ids_in"][:, 0] = torch.arange(batch, dtype=torch.int32) % REAL_VOCAB
    inputs["sampled_ids_out"] = torch.full((batch, SAMPLED_IDS_PAD), -1, dtype=torch.int32)
    inputs["next_hidden"] = torch.zeros((batch, HIDDEN), dtype=torch.bfloat16)
    inputs["host_ids"] = torch.full((batch, SAMPLED_IDS_PAD), -2, dtype=torch.int32)
    return inputs


def _compare_decode_logits(actual, expected, **kwargs):
    """Require finite FP32 logits and the existing forward tolerance."""
    from golden import ratio_allclose

    if actual.dtype != torch.float32 or not torch.isfinite(actual).all():
        return False, "Logits must be finite FP32"
    return ratio_allclose(atol=5e-2, rtol=5e-2, max_error_ratio=0.0)(actual, expected, **kwargs)


def _validate_logits_codegen(compiled) -> None:
    """Check the logits-only ABI and selected layer scheduling in compile smoke."""
    import json

    from golden.runner import _strip_ssa_suffix

    root = Path(compiled.output_dir)
    params = json.loads((root / "compiled_meta.json").read_text())["params"]
    names = [_strip_ssa_suffix(param["name"]) for param in params]
    if names != list(decode_logits.param_names):
        raise RuntimeError("Logits-only compiled parameters differ from the 24-argument entry")
    directions = {name: param["direction"] for name, param in zip(names, params, strict=True)}
    if directions["k_cache"] != "InOut" or directions["v_cache"] != "InOut":
        raise RuntimeError("Logits-only K/V parameters must remain InOut")
    if directions["out"] != "Out" or directions["next_hidden"] != "Out":
        raise RuntimeError("Logits-only outputs must remain Out")
    sources = [path.read_text() for path in (root / "orchestration").glob("*.cpp")]
    if not sources:
        raise RuntimeError("Logits-only orchestration sources are missing")
    has_graph = any("rt_submit_graph(" in source for source in sources)
    has_prestage = any(".set_prestage_roots(true);" in source for source in sources)
    if has_graph != USE_LAYER_GRAPH or has_prestage != USE_LAYER_GRAPH:
        raise RuntimeError("Logits-only orchestration differs from the selected layer scheduling")


def _validate_composed_decode(config, inputs: dict, *, sample: bool) -> None:
    """Run the logits or sampling entry with the same independent Torch and KV checks."""
    from golden import TensorSpec, ratio_allclose, run

    entry = decode_fwd if sample else decode_logits
    specs = []
    for name in entry.param_names:
        value = inputs[name]
        specs.append(TensorSpec(name, list(value.shape), value.dtype, init_value=lambda value=value: value.clone()))
    comparisons = {
        "out": _compare_decode_logits,
        "next_hidden": ratio_allclose(atol=0.0, rtol=0.0, max_error_ratio=0.0),
        "k_cache": _compare_decode_cache, "v_cache": _compare_decode_cache,
    }
    if sample:
        comparisons["sampled_ids_out"] = _compare_feedback_ids
    with _layer_graph_context():
        result = run(
            fn=entry,
            specs=specs,
            golden_fn=_golden_decode_sampling if sample else _golden_decode_logits,
            config=config,
            rtol=5e-2,
            atol=5e-2,
            compare_fn=comparisons,
        )
    if not result.passed:
        raise RuntimeError(result.error or "Composed decode validation failed")
    print(f"[decode] PASS: one layer, B{inputs['seq_lens'].numel()}, sampling={sample}")


def _validate_composed_feedback(config, seed: int, batch: int) -> None:
    """Run the production sampling-to-mirror path through the device-aware harness."""
    from pypto.ir import DistributedConfig

    from golden import TensorSpec, ratio_allclose, run

    run_config = dict(config)
    if run_config.get("distributed_config") is None:
        device_id = 0 if run_config.get("device_id") is None else run_config["device_id"]
        run_config["distributed_config"] = DistributedConfig(
            device_ids=[device_id],
            num_sub_workers=0,
        )

    inputs = _composed_decode_inputs(seed, batch)
    specs = []
    for name in _feedback_validation_host.param_names:
        value = inputs[name]
        specs.append(TensorSpec(name, list(value.shape), value.dtype, init_value=lambda value=value: value.clone()))
    # Reuse the compiled program; each harness call restores the same fixture and owns its device lease.
    work_dir = None
    for replay in range(2):
        with _layer_graph_context():
            result = run(
                fn=_feedback_validation_host, specs=specs, golden_fn=_golden_decode_feedback, config=run_config,
                runtime_dir=work_dir, rtol=5e-2, atol=5e-2,
                compare_fn={
                    "out": ratio_allclose(atol=5e-2, rtol=5e-2, max_error_ratio=0.0),
                    "sampled_ids_out": _compare_feedback_ids, "host_ids": _compare_feedback_ids,
                    "k_cache": _compare_decode_cache, "v_cache": _compare_decode_cache,
                },
            )
        if not result.passed:
            raise RuntimeError(result.error or "Composed feedback validation failed")
        work_dir = str(result.work_dir)
        print(f"[decode-feedback] PASS replay {replay + 1}/2: one layer, B{batch}, exact sampling-to-Host mirror")


def _run_decode_replays(compiled, call_args: list[torch.Tensor], config, repetitions: int, strict: bool,
                        feedback: bool = False):
    """Restore KV, validate each replay and retain observations for independent reference checks."""
    decode_args = call_args[:-1] if feedback else call_args
    k_cache, v_cache, logits, sampled_ids, next_hidden = decode_args[-5:]
    caches = (k_cache, v_cache)
    snapshots = [cache.clone() for cache in caches]
    embed_weight, sampled_ids_in = decode_args[-7:-5]
    expected_hidden = embed_weight[sampled_ids_in[:, 0].long()].detach().cpu()
    host_ids = call_args[-1] if feedback else None
    observations = []
    changed_logits = 0
    changed_ids = 0
    try:
        for replay in range(repetitions):
            for cache, snapshot in zip(caches, snapshots):
                cache.copy_(snapshot)
            logits.fill_(float("nan"))
            sampled_ids.fill_(-1)
            next_hidden.fill_(float("nan"))
            if host_ids is not None:
                host_ids.fill_(-2)
            compiled(*call_args, config=config)
            if not torch.equal(next_hidden.detach().cpu(), expected_hidden):
                raise AssertionError(f"decode replay {replay + 1}: token embedding differs from input IDs")
            if torch.count_nonzero(sampled_ids[:, 1:]).item():
                raise AssertionError(f"decode replay {replay + 1}: sampled-ID padding is not zero")
            if host_ids is not None and not torch.equal(host_ids, sampled_ids):
                raise AssertionError(f"decode replay {replay + 1}: Host token mirror differs from sampled IDs")
            current_logits = logits.detach().cpu().contiguous().clone()
            current_ids = sampled_ids.detach().cpu().contiguous().clone()
            expected_logits, expected_ids = observations[0] if observations else (current_logits, current_ids)
            _validate_decode_observation(current_logits, current_ids, expected_logits, f"decode replay {replay + 1}")
            logits_differ = not torch.equal(current_logits.view(torch.uint8), expected_logits.view(torch.uint8))
            ids_differ = not torch.equal(current_ids, expected_ids)
            changed_logits += int(logits_differ)
            changed_ids += int(ids_differ)
            if strict and (logits_differ or ids_differ):
                raise AssertionError(f"decode replay {replay + 1}: logits bytes or greedy token IDs differ")
            observations.append((current_logits, current_ids))
    finally:
        for cache, snapshot in zip(caches, snapshots):
            cache.copy_(snapshot)
    print(
        f"[decode-replays] {repetitions} validated dispatches: "
        f"{changed_logits} logits-byte changes, {changed_ids} greedy-ID changes relative to replay 1; strict={strict}; feedback={feedback}",
        flush=True,
    )
    return observations


def _exec_clean(command: list[str]) -> NoReturn:
    sys.stdout.flush()
    sys.stderr.flush()

    try:
        fd_names = os.listdir("/proc/self/fd")
    except OSError:
        fd_names = []
    for fd_name in fd_names:
        try:
            fd = int(fd_name)
            if fd > 2:
                os.set_inheritable(fd, False)
        except (OSError, ValueError):
            continue

    os.execv(sys.executable, command)


if __name__ == "__main__":
    # The `golden/` harness lives at the repo root, which is not on sys.path when
    # this script is launched directly (only its own dir is). CI sets PYTHONPATH to
    # the repo root, so this insert is the standalone-run fallback.
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

    from golden import normalize_config

    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a2a3"], default="a2a3")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument(
        "--enable-chip-swimlane",
        nargs="?",
        const=4,
        default=0,
        type=int,
        metavar="PERF_LEVEL",
        help="Enable chip swimlane perf capture at the given granularity level. Bare flag "
        "= level 4 (full). Levels: 1=AICore timing, 2=+dispatch/fanout, 3=+sched "
        "phases, 4=+orch phases; 0 (default) disables.",
    )
    parser.add_argument(
        "--max-seq",
        action="store_true",
        default=False,
        help="set EVERY sequence length to MAX_SEQ (full KV cache) for a stable, "
        "maximum-load performance run; default samples varied random lengths.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1234,
        help="RNG seed for the random fixture (reproducible inputs + golden).",
    )
    parser.add_argument(
        "--seq-lens",
        help=f"exact comma-separated sequence lengths for the single-layer fixture; must contain "
        f"{BATCH_PAD} values in [1, MAX_SEQ] and is mutually exclusive with --max-seq",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).parent / "build_output" / "data",
        help="only used by --validate-fwd (pre-generated stacked-fwd inputs).",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        default=False,
        help="compile-only (no device); also the implicit behavior on *sim platforms.",
    )
    parser.add_argument(
        "--enable-dep-gen",
        action="store_true",
        default=False,
        help="capture the task dependency graph to dfx_outputs/deps.json "
        "(render with simpler_setup.tools.deps_viewer). Opt-in AICPU-side "
        "DFX, off by default. Keep --fwd-layers small when capturing: the "
        "per-run SHM record buffer can overflow ('records dropped') on the "
        "full 40-layer graph.",
    )
    parser.add_argument(
        "--dep-output-dir",
        type=Path,
        help="save the selected invocation's kernels and dependency capture under this directory; "
        "requires --enable-dep-gen",
    )
    parser.add_argument(
        "--skip-reference",
        action="store_true",
        default=False,
        help="under --validate-fwd, stop after the selected production decode invocation so its "
        "dependency capture cannot be overwritten by the reference invocation",
    )
    parser.add_argument(
        "--validate-fwd",
        action="store_true",
        default=False,
        help="validate decode_fwd (N stacked layers + on-device LM head "
        "-> logits) against a host chain reference, instead of the default "
        "layer goldens and one-layer full-decode validation.",
    )
    parser.add_argument("--validate-logits", action="store_true",
                        help="validate the logits-only entry against one-layer output and KV goldens")
    parser.add_argument(
        "--validate-feedback", action="store_true", default=False,
        help="run only the composed sampling-to-Host feedback validation in this process",
    )
    parser.add_argument("--feedback", action="store_true",
                        help="select composed sampling-to-Host feedback for forward validation or compile-only smoke")
    parser.add_argument("--fwd-layers", type=int, default=4, help="layer count N for --validate-fwd")
    parser.add_argument(
        "-b",
        "--batch",
        type=int,
        default=None,
        help="PUBLIC batch for --validate-fwd or --validate-feedback (>= 1). decode_fwd's\n"
        "batch axes are pl.dynamic, so one compiled program serves any value; the\n"
        "pipeline stays internally padded to BATCH_PAD rows and a larger batch runs as\n"
        "ceil(batch / BATCH_PAD) row windows. Ignored by the default single-layer test,\n"
        "which drives the static decode_fwd_layers.",
    )
    parser.add_argument(
        "--decode-steps",
        type=int,
        default=1,
        help="under --validate-fwd, run this many decode steps for a device-cost "
        "timing sweep at growing context: each step feeds the previous step's "
        "sampled token back as input and grows the context by one (seq_lens += 1, "
        "slot_mapping advanced to the new token's KV slot). The context starts at "
        "MAX_SEQ (PTO2_MANUAL_MAX_SEQ) and grows to MAX_SEQ + decode_steps - 1; the "
        "paged KV pool (block_table / slot_mapping / kc / vc) is enlarged by "
        "decode_steps tokens up front so the growing seq_lens never overflow it. "
        "Read the device `Effective` span. KV buffers are re-uploaded per step. "
        "Ordinary decode is timed by default; --feedback also includes the token mirror. "
        "This timing sweep is not a correct generation. The "
        "host-ref argmax check is skipped for N > 1.",
    )
    parser.add_argument(
        "--save-data",
        action="store_true",
        default=False,
        help="persist inputs + golden for replay (off: large fixtures)",
    )
    parser.add_argument("--layer-graph", action="store_true", help="compile the decode stack as HBG layer Graphs")
    parser.add_argument(
        "--layer-golden", action="store_true",
        help="run independent one/two-layer output and KV goldens; combine with --layer-graph for HBG",
    )
    parser.add_argument("--repeat-runs", type=int, default=3, help="same-KV observations for single-step forward validation")
    parser.add_argument(
        "--strict-repeatability", action="store_true",
        help="fail same-KV replay on any logits-byte or greedy-ID change; split-K atomic execution is not bitwise deterministic",
    )
    args = parser.parse_args()
    if args.batch is None:
        args.batch = 1 if (args.validate_feedback or args.validate_logits) else BATCH_PAD
    configure_layer_graph(args.layer_graph)
    if args.layer_golden and (args.validate_fwd or args.smoke or args.execution_mode or args.validate_feedback):
        parser.error("--layer-golden cannot be combined with --validate-fwd, --smoke, --sim, or --validate-feedback")
    if args.layer_graph and not (args.layer_golden or args.validate_logits):
        args.validate_fwd = True
    if args.validate_logits:
        if args.validate_fwd or args.validate_feedback or args.feedback or args.layer_golden or args.smoke or args.execution_mode:
            parser.error("--validate-logits accepts --layer-graph but requires standalone device validation")
        if args.max_seq or args.seq_lens is not None or args.batch < 1:
            parser.error("--validate-logits requires --batch >= 1 and its fixed sequence fixture")
        if args.enable_chip_swimlane or args.enable_dep_gen or args.dep_output_dir is not None or args.save_data:
            parser.error("--validate-logits uses the composed golden validation configuration")
    if args.validate_feedback:
        if args.validate_fwd or args.feedback or args.smoke or args.execution_mode:
            parser.error(
                "--validate-feedback cannot be combined with --validate-fwd, --layer-graph, --feedback, --smoke, or --sim"
            )
        if args.max_seq or args.seq_lens is not None:
            parser.error("--validate-feedback uses a fixed sequence length. Omit --max-seq and --seq-lens.")
        if args.enable_chip_swimlane or args.enable_dep_gen or args.dep_output_dir is not None or args.save_data:
            parser.error(
                "--validate-feedback cannot be combined with --enable-chip-swimlane, "
                "--enable-dep-gen, --dep-output-dir, or --save-data"
            )
    if args.feedback and not (args.validate_fwd or args.smoke or args.execution_mode):
        parser.error("--feedback requires --validate-fwd, --layer-graph, --smoke, or --sim")
    if args.strict_repeatability and (not args.validate_fwd or args.decode_steps != 1):
        parser.error("--strict-repeatability requires single-step --validate-fwd or --layer-graph")
    if args.repeat_runs < 1:
        parser.error("--repeat-runs must be >= 1")
    if args.fwd_layers < 1:
        parser.error("--fwd-layers must be >= 1")

    if args.dep_output_dir is not None and not args.enable_dep_gen:
        parser.error("--dep-output-dir requires --enable-dep-gen")
    if args.skip_reference and not args.validate_fwd:
        parser.error("--skip-reference requires --validate-fwd")
    if args.validate_fwd and args.dep_output_dir is not None and not args.skip_reference:
        parser.error("--validate-fwd with --dep-output-dir also requires --skip-reference")
    requested_seq_lens: list[int] | None = None
    if args.seq_lens is not None:
        if args.max_seq:
            parser.error("--seq-lens and --max-seq are mutually exclusive")
        try:
            requested_seq_lens = [int(value) for value in args.seq_lens.split(",")]
        except ValueError:
            parser.error("--seq-lens must be a comma-separated list of integers")
        expected_seq_lens = args.batch if args.validate_fwd else BATCH_PAD
        if len(requested_seq_lens) != expected_seq_lens or any(
            not 1 <= value <= MAX_SEQ for value in requested_seq_lens
        ):
            parser.error(f"--seq-lens must contain {expected_seq_lens} values in [1, {MAX_SEQ}]")

    set_backend_type(_backend_type(args.backend_type))

    # Initial layer bounds for the default goldens and production-entry smoke.
    # Both loop bounds are Python globals read at trace time, so bind them before
    # either entry can compile.
    _CHUNK_NLAYERS = 1
    _FWD_NLAYERS = 1

    if args.validate_logits:
        _validate_composed_decode(
            dict(backend_type=args.backend_type, device_id=args.device),
            _composed_decode_inputs(args.seed, args.batch), sample=False,
        )
        raise SystemExit(0)

    if args.validate_feedback:
        if args.batch < 1:
            parser.error("--validate-feedback requires --batch >= 1")
        _validate_composed_feedback(
            dict(backend_type=args.backend_type, execution_mode=args.execution_mode, device_id=args.device),
            args.seed, batch=args.batch,
        )
        raise SystemExit(0)

    # Full-codegen smoke: explicit --smoke, or any *sim platform.  Compile the
    # production dynamic entry at B17, not the static B16 layer harness: the
    # second one-row window exercises the same sliced block-table shapes used by
    # serving.  `.lower()` alone does not exercise kernel-wrapper extraction.
    if args.smoke or args.execution_mode:
        if args.layer_graph:
            _FWD_NLAYERS = args.fwd_layers
        smoke_inputs = _decode_smoke_inputs(layers=_FWD_NLAYERS)
        logits_inputs = smoke_inputs[:-2] + smoke_inputs[-1:]
        smoke_entry = decode_fwd
        if args.feedback:
            smoke_inputs.append(torch.empty_like(smoke_inputs[-2]))
            smoke_entry = decode_feedback_fwd
        with _layer_graph_context():
            compiled = smoke_entry.compile(
                *smoke_inputs,
                config=normalize_config(dict(
                    backend_type=args.backend_type,
                    execution_mode=args.execution_mode,
                )),
            )
        with _layer_graph_context():
            compiled_logits = decode_logits.compile(
                *logits_inputs,
                config=normalize_config(dict(
                    backend_type=args.backend_type, execution_mode=args.execution_mode,
                )),
            )
        _validate_logits_codegen(compiled_logits)
        print(f"Compiled dynamic B{BATCH_PAD + 1} logits-only smoke: {compiled_logits.output_dir}")
        entry_name = "feedback" if args.feedback else "decode"
        print(f"Compiled dynamic B{BATCH_PAD + 1} {entry_name} smoke: {compiled.output_dir}")
        raise SystemExit(0)

    # ── Default single-layer unit test: RANDOM inputs, on-the-fly torch golden,
    # on-device run + compare, all through the golden/ harness. ──
    if not args.validate_fwd:
        from golden import ratio_allclose, run

        from golden import TensorSpec

        for token_batch in (1, BATCH_PAD, BATCH_PAD + 1):
            token_values = torch.arange(token_batch * SAMPLED_IDS_PAD, dtype=torch.int32)
            token_values = token_values.reshape(token_batch, SAMPLED_IDS_PAD)
            mirror_result = run(
                fn=mirror_sampled_ids,
                specs=[
                    TensorSpec("sampled_ids", list(token_values.shape), torch.int32, init_value=token_values),
                    TensorSpec("host_ids", list(token_values.shape), torch.int32),
                ],
                golden_fn=lambda values: values.update(host_ids=values["sampled_ids"].clone()),
                config=dict(backend_type=args.backend_type, execution_mode=args.execution_mode, device_id=args.device),
                rtol=0.0,
                atol=0.0,
            )
            if not mirror_result.passed:
                raise RuntimeError(mirror_result.error or "Token mirror differs from device sampling output")

        _validate_composed_decode(
            dict(backend_type=args.backend_type, execution_mode=args.execution_mode, device_id=args.device),
            _composed_decode_inputs(args.seed, BATCH_PAD + 1), sample=False,
        )

        inputs = random_inputs(
            full_seq=args.max_seq,
            seed=args.seed,
            seq_lens_values=requested_seq_lens,
        )
        print(
            f"[decode_fwd] one/two-layer golden validation | platform={args.backend_type} "
            f"device={args.device} seq={'MAX' if args.max_seq else 'varied'} seed={args.seed} "
            f"seq_lens={inputs['seq_lens'].tolist()}"
        )
        # Ratio tolerance: bf16 outputs cannot satisfy a strict 100% allclose at
        # rtol/atol=3e-3 (one bf16 ULP at value 1 is 2**-8 ≈ 0.0039 > 3e-3), so allow
        # up to 2% outliers — the codebase's ratio_allclose convention. Remaining
        # mismatches are 1-2 ULP bf16 quantization, not errors.
        shared = {"hidden_states", "seq_lens", "block_table", "slot_mapping", "rope_cos", "rope_sin"}
        for layer_count, identity_residual in ((1, False), (2, True), (2, False)):
            _CHUNK_NLAYERS = layer_count
            layer_inputs = {
                name: value if name in shared else value.repeat(layer_count, *([1] * (value.ndim - 1)))
                for name, value in inputs.items()
            }
            if layer_count == 2:
                layer_inputs["wq"][HIDDEN:] = torch.roll(inputs["wq"], shifts=HEAD_DIM, dims=1)
                first_pages = inputs["block_table"].view(BATCH_PAD, -1)[:, 0].long()
                first_slots = first_pages * BLOCK_SIZE
                for name, scale in (("k_cache", 1000.0), ("v_cache", 20.0)):
                    cache = layer_inputs[name].view(layer_count, -1, KV_HIDDEN)
                    cache[:, first_slots, :] *= scale
                if identity_residual:
                    # Identity residual isolates successor Q seeding.
                    layer_inputs["wo"][:HIDDEN].zero_()
                    layer_inputs["w_down"][:INTERMEDIATE].zero_()
                else:
                    # Zero second-layer K/V isolates nonzero FP32 residual carry.
                    layer_inputs["wk"][HIDDEN:].zero_()
                    layer_inputs["wv"][HIDDEN:].zero_()
            print(f"[decode_fwd] golden layers={layer_count} identity_residual={identity_residual}")
            specs = _build_specs(layer_inputs)
            with _layer_graph_context():
                result = run(
                    fn=decode_fwd_layers,
                    specs=specs,
                    golden_fn=golden_decode_layer,
                    config=dict(
                        dump_passes=False,
                        save_kernels=args.dep_output_dir is not None,
                        save_kernels_dir=str(args.dep_output_dir.resolve()) if args.dep_output_dir is not None else None,
                        backend_type=args.backend_type,
                        execution_mode=args.execution_mode,
                        device_id=args.device,
                        enable_chip_swimlane=args.enable_chip_swimlane,
                        enable_dep_gen=args.enable_dep_gen,
                    ),
                    rtol=3e-3,
                    atol=3e-3,
                    compare_fn={
                        "out": ratio_allclose(atol=3e-3, rtol=3e-3, max_error_ratio=0.02),
                        "k_cache": _compare_decode_cache,
                        "v_cache": _compare_decode_cache,
                    },
                    save_data=args.save_data,
                )
            if not result.passed:
                if result.error:
                    print(result.error)
                raise SystemExit(1)
        # The harness acquires the device for each dispatch, including full decode.
        del layer_inputs, specs
        _validate_composed_decode(
            dict(backend_type=args.backend_type, execution_mode=args.execution_mode, device_id=args.device),
            _composed_decode_inputs(args.seed, BATCH_PAD, layer_inputs=inputs), sample=True,
        )
        # Replace the L2 process and release its CANN state before L3 opens the same device.
        # This avoids forking the L3 worker with live L2 CANN state on a2a3 (hw-native-sys/simpler#3434).
        command = [
            sys.executable, "-u", str(Path(__file__).resolve()), "--validate-feedback",
            "-p", args.backend_type, "-d", str(args.device), "--seed", str(args.seed),
        ]
        _exec_clean(command)

    # ── --validate-fwd: pre-generated stacked-fwd inputs from --data-dir. ──
    data_input_dir = args.data_dir / "in"
    if data_input_dir.is_dir():
        inputs = load_inputs(data_input_dir)
    else:
        # Generate the fixture at the requested public batch: above BATCH_PAD the
        # per-row tensors and the paged pool must cover every row decode_fwd will
        # chunk over, not just one pipeline width.
        random_values = random_inputs(
            full_seq=args.max_seq,
            seed=args.seed,
            batch=args.batch,
            seq_lens_values=requested_seq_lens,
        )
        inputs = [random_values[name] for name in INPUT_NAMES]
    # dep_gen (--enable-dep-gen) is an AICPU-side DFX collector for the producer->
    # consumer task graph; it does not reduce the AICore cohort, so it coexists with
    # the full-occupancy attention op. --validate-fwd runs two on-device programs
    # (decode_fwd, then the host-ref decode_fwd_layers), and each writes its own
    # dfx_outputs/deps.json. The per-run SHM record buffer can overflow ("records
    # dropped") on the full 40-layer --max-seq graph, so capture with a small
    # --fwd-layers.
    run_cfg = normalize_config(dict(
        backend_type=args.backend_type,
        execution_mode=args.execution_mode,
        device_id=args.device,
        enable_chip_swimlane=args.enable_chip_swimlane,
        enable_dep_gen=args.enable_dep_gen,
        save_kernels=args.dep_output_dir is not None,
        save_kernels_dir=(str(args.dep_output_dir.resolve()) if args.dep_output_dir is not None else None),
        dump_passes=False,
    ))

    # Full fused decode_fwd validation: N stacked layers + on-device LM head -> logits,
    # vs host (chain N hidden -> final RMSNorm + lm_head matmul). Builds N-layer stacks by
    # replicating the single-layer weights (every layer computes layer 0) and exercises the
    # runtime layer_idx slicing, the layer->layer out_consolidate dependency, and the LM
    # head reading the final layer's consolidated output. The host chain feeds each output
    # as the next hidden (KV past[0:pos] untouched, current pos overwritten each layer, so
    # it reproduces the in-kernel const-layer-0 chain).
    if args.validate_fwd:
        N = args.fwd_layers
        _FWD_NLAYERS = N

        def stack0(t, reps):  # replicate along dim 0
            return torch.cat([t] * reps, dim=0).contiguous()

        hs, irw, wq_, wk_, wv_, qn, kn, sl, bt, sm, rc, rs, wo_, wg, wu, wd, prw, kc, vc = inputs
        UB = args.batch
        if UB < 1:
            parser.error(f"--batch must be >= 1, got {UB}")
        if UB != hs.shape[0]:
            # Public batch axes are dynamic, so the HOST tensors track UB rows.
            # block_table in particular MUST be UB * DECODE_MAX_BLOCKS_PER_SEQ: the
            # kernel derives the paged row stride as len(block_table) // batch, so a
            # table sized for a different row count would hand the FAI tiler a wrong
            # stride and misaddress every b > 0.
            sl = sl[:UB].contiguous()
            bt = torch.arange(UB * DECODE_MAX_BLOCKS_PER_SEQ, dtype=torch.int32)
            sm = torch.empty(UB, dtype=torch.int32)
            for _b in range(UB):
                _pos = int(sl[_b].item()) - 1
                sm[_b] = (_b * DECODE_MAX_BLOCKS_PER_SEQ + _pos // BLOCK_SIZE) * BLOCK_SIZE + (
                    _pos % BLOCK_SIZE
                )
        torch.manual_seed(1234)
        final_norm_w = torch.empty([1, HIDDEN], dtype=torch.float32).normal_() * 0.1 + 1.0
        lm_head_w = torch.empty([VOCAB, HIDDEN], dtype=torch.bfloat16).normal_() * 0.02
        # seq_lens / block_table / slot_mapping / rope tables are shared across layers
        # (NOT per-layer stacked); the PAGED KV pool kc/vc IS stacked N times (one
        # paged pool per layer, indexed by layer_cache_base).
        _n_steps = args.decode_steps
        if _n_steps < 1:
            parser.error(f"--decode-steps must be >= 1, got {_n_steps}")
        # Multi-step decode-timing sweep: grow the context from MAX_SEQ to
        # MAX_SEQ + decode_steps - 1, one token per step. The paged KV pool
        # (block_table / slot_mapping and the kc/vc pools, all runtime-dynamic in
        # the kernel) is enlarged by decode_steps tokens up front so the growing
        # seq_lens never overflow it, regardless of MAX_SEQ.
        #
        # Each dispatch updates the stacked K/V pool for the next step.
        if _n_steps > 1:
            _grow_blocks = (MAX_SEQ + _n_steps + BLOCK_SIZE - 1) // BLOCK_SIZE
            _grow_pages = UB * _grow_blocks
            _grow_rows = _grow_pages * NUM_KV_HEADS * BLOCK_SIZE
            bt = torch.arange(_grow_pages, dtype=torch.int32)
            _pad_rows = _grow_rows - kc.shape[0]
            if _pad_rows > 0:
                kc = torch.cat(
                    [kc, torch.empty([_pad_rows, HEAD_DIM], dtype=kc.dtype).normal_() * 0.01],
                    dim=0,
                ).contiguous()
                vc = torch.cat(
                    [vc, torch.empty([_pad_rows, HEAD_DIM], dtype=vc.dtype).normal_() * 0.02],
                    dim=0,
                ).contiguous()

            def _grow_slot_mapping(seq_lens: torch.Tensor) -> torch.Tensor:
                """slot_mapping over the enlarged pool (_grow_blocks pages per seq)."""
                sm_ = torch.empty(UB, dtype=torch.int32)
                for _b in range(UB):
                    pos = int(seq_lens[_b].item()) - 1
                    sm_[_b] = (_b * _grow_blocks + pos // BLOCK_SIZE) * BLOCK_SIZE + (pos % BLOCK_SIZE)
                return sm_

            sl = torch.full([UB], MAX_SEQ, dtype=torch.int32)
            sm = _grow_slot_mapping(sl)
            print(
                f"[stacked-fwd {N}L+LMhead] autoregressive decode: seq_lens {MAX_SEQ} -> "
                f"{MAX_SEQ + _n_steps - 1} over {_n_steps} steps "
                f"(KV pool enlarged to {_grow_blocks} pages/seq for {MAX_SEQ + _n_steps} tokens)"
            )
        stacked = [
            stack0(irw, N),
            stack0(wq_, N),
            stack0(wk_, N),
            stack0(wv_, N),
            stack0(qn, N),
            stack0(kn, N),
            sl,
            bt,
            sm,
            rc,
            rs,
            stack0(wo_, N),
            stack0(wg, N),
            stack0(wu, N),
            stack0(wd, N),
            stack0(prw, N),
        ]
        k_cache = stack0(kc, N)
        v_cache = stack0(vc, N)
        logits = torch.zeros(UB, VOCAB, dtype=torch.float32)
        embed_weight = torch.zeros(VOCAB, HIDDEN, dtype=torch.bfloat16)
        sampled_ids_in = torch.zeros(UB, SAMPLED_IDS_PAD, dtype=torch.int32)
        for b in range(UB):
            embed_weight[b] = hs[b]
        for b in range(UB):
            sampled_ids_in[b, 0] = b
        sampled_ids_out = torch.zeros(UB, SAMPLED_IDS_PAD, dtype=torch.int32)
        next_hidden = torch.zeros(UB, HIDDEN, dtype=torch.bfloat16)
        host_ids = torch.full_like(sampled_ids_out, -1)
        call_args = [
            *stacked, final_norm_w, lm_head_w, embed_weight, sampled_ids_in,
            k_cache, v_cache, logits, sampled_ids_out, next_hidden,
        ]
        entry = decode_fwd
        if args.feedback:
            call_args.append(host_ids)
            entry = decode_feedback_fwd
        with _layer_graph_context():
            compiled_decode = entry.compile(*call_args, config=run_cfg)
        if _n_steps == 1:
            observations = _run_decode_replays(
                compiled_decode, call_args, run_cfg, args.repeat_runs, args.strict_repeatability, args.feedback,
            )
        for _step in range(_n_steps):
            if _n_steps > 1:
                sampled_ids_out.fill_(-1)
                host_ids.fill_(-2)
                compiled_decode(*call_args, config=run_cfg)
                if args.feedback and not torch.equal(host_ids, sampled_ids_out):
                    raise AssertionError("Host token mirror differs from sampled IDs")
            if _step + 1 < _n_steps:
                # Feed the sampled token back and grow the context by one token:
                # seq_lens += 1 and re-point slot_mapping to the new token's KV slot
                # in the enlarged pool.
                sampled_ids_in.copy_(sampled_ids_out)
                sl.add_(1)
                sm.copy_(_grow_slot_mapping(sl))
        if _n_steps > 1:
            print(
                f"[stacked-fwd {N}L+LMhead] {_n_steps}-step autoregressive decode complete "
                f"(host-ref argmax check skipped for --decode-steps > 1)"
            )
            raise SystemExit(0)
        # Perf-only mode: the chip swimlane collector cannot register host buffers for a
        # second on-device program in the same process (the host-ref call below would
        # `init_chip_swimlane failed: 8`). decode_fwd already emitted the swimlane table,
        # so skip the reference comparison and exit cleanly.
        if args.enable_chip_swimlane:
            print(
                f"[stacked-fwd {N}L+LMhead] swimlane perf run complete "
                f"(host-ref argmax check skipped under --enable-chip-swimlane)"
            )
            raise SystemExit(0)
        if args.skip_reference:
            print(
                f"[stacked-fwd {N}L+LMhead] selected production invocation complete "
                "(host reference skipped by --skip-reference)"
            )
            raise SystemExit(0)
        # host ref: run one N-layer decode_fwd_layers chunk -> final RMSNorm -> lm_head.
        # _CHUNK_NLAYERS = N keeps the inter-layer residual FP32 (chunk casts BF16 only at
        # its boundaries), matching decode_fwd's FP32-carry-until-LM-head path. A per-layer
        # chain (N single-layer dispatches) would re-enter each layer from BF16, diverging
        # from decode_fwd and making the argmax check pass/fail for the wrong reason.
        # decode_fwd_layers is the BATCH_PAD-wide layer stack, so a public batch above
        # it is referenced one window at a time -- the same rows decode_fwd chunks
        # over, but as independent dispatches. The KV pool and the weights are passed
        # whole; only the per-row inputs (hidden, seq_lens, block_table, slot_mapping)
        # are windowed, and the block-table slice keeps its ABSOLUTE page ids so each
        # window addresses the same pages the fused run did.
        _CHUNK_NLAYERS = N
        _BPS = DECODE_MAX_BLOCKS_PER_SEQ

        # `stacked` drops hidden_states, so a windowed input sits one slot before
        # its INPUT_NAMES position. Derive the slots instead of writing them out:
        # reordering INPUT_NAMES would otherwise silently window the wrong tensor.
        def _slot(name: str) -> int:
            return INPUT_NAMES.index(name) - 1

        ref_rows = []
        for _w0 in range(0, UB, BATCH_PAD):
            _n = min(BATCH_PAD, UB - _w0)
            _hs_w = torch.zeros(BATCH_PAD, HIDDEN, dtype=hs.dtype)
            _hs_w[:_n] = hs[_w0 : _w0 + _n]
            _win = [*stacked, k_cache, v_cache]
            _win[_slot("seq_lens")] = sl[_w0 : _w0 + _n].contiguous()
            _win[_slot("block_table")] = bt[_w0 * _BPS : (_w0 + _n) * _BPS].contiguous()
            _win[_slot("slot_mapping")] = sm[_w0 : _w0 + _n].contiguous()
            _ref_w = torch.zeros(BATCH_PAD, HIDDEN, dtype=torch.bfloat16)
            with _layer_graph_context():
                compiled_reference = decode_fwd_layers.compile(_hs_w, *_win, _ref_w, config=run_cfg)
            compiled_reference(_hs_w, *_win, _ref_w, config=run_cfg)
            ref_rows.append(_ref_w[:_n])
        ref_out = torch.cat(ref_rows, dim=0)
        hn = ref_out.float()
        inv = torch.rsqrt(hn.pow(2).mean(-1, keepdim=True) + EPS)
        ref_normed = (hn * inv) * final_norm_w.float()
        ref_logits = ref_normed @ lm_head_w.float().t()  # [BATCH_PAD, VOCAB]
        for replay, (replay_logits, replay_ids) in enumerate(observations, 1):
            _validate_decode_observation(replay_logits[:UB], replay_ids[:UB], ref_logits.cpu()[:UB],
                                         f"decode replay {replay} independent reference")
        # Only rows [0, UB) carry real sequences. The reference shares the UB-row
        # seq_lens, so decode_fwd_layers computes the same UB rows; rows past UB
        # are padding on both sides and are deliberately not compared.
        a = logits.cpu()[:UB]
        e = ref_logits.cpu()[:UB]
        # compare argmax (the actual generation signal) + value closeness
        amax_k = a.argmax(-1)
        amax_r = e.argmax(-1)
        sample_k = sampled_ids_out[:UB, 0].cpu()
        argmax_match = int((amax_k == amax_r).sum())
        sample_match = int((sample_k == amax_k).sum())
        close = torch.isclose(a, e, rtol=5e-2, atol=5e-2)
        _windows = (UB + BATCH_PAD - 1) // BATCH_PAD
        print(
            f"[stacked-fwd {N}L+LMhead] batch={UB} "
            f"({_windows}x{BATCH_PAD}-row window(s)) | "
            f"argmax match {argmax_match}/{UB} | "
            f"sample match {sample_match}/{UB} | "
            f"logits {int(close.sum()) / a.numel():.4%} within 5e-2 | "
            f"max_abs_err={(a - e).abs().max():.4f} | kernel_argmax={amax_k.tolist()} "
            f"sampled={sample_k.tolist()} ref_argmax={amax_r.tolist()}"
        )
        raise SystemExit(0)


@pl.jit.host
def qwen3_decode_host(  # noqa: PLR0913 — HOST entry over decode_fwd for serving signature-mode compile
    input_rms_weight: pl.Tensor[[NUM_LAYERS, HIDDEN], pl.FP32],
    wq: pl.Tensor[[NUM_LAYERS * HIDDEN, HIDDEN], pl.BF16],
    wk: pl.Tensor[[NUM_LAYERS * HIDDEN, KV_HIDDEN], pl.BF16],
    wv: pl.Tensor[[NUM_LAYERS * HIDDEN, KV_HIDDEN], pl.BF16],
    q_norm_weight: pl.Tensor[[NUM_LAYERS, HEAD_DIM], pl.FP32],
    k_norm_weight: pl.Tensor[[NUM_LAYERS, HEAD_DIM], pl.FP32],
    seq_lens: pl.Tensor[[BATCH_DYN], pl.INT32],
    block_table: pl.Tensor[[D.block_table_flat], pl.INT32],
    slot_mapping: pl.Tensor[[BATCH_DYN], pl.INT32],
    rope_cos: pl.Tensor[[D.rope_seq, HEAD_DIM], pl.FP32],
    rope_sin: pl.Tensor[[D.rope_seq, HEAD_DIM], pl.FP32],
    wo: pl.Tensor[[NUM_LAYERS * HIDDEN, HIDDEN], pl.BF16],
    w_gate: pl.Tensor[[NUM_LAYERS * HIDDEN, INTERMEDIATE], pl.BF16],
    w_up: pl.Tensor[[NUM_LAYERS * HIDDEN, INTERMEDIATE], pl.BF16],
    w_down: pl.Tensor[[NUM_LAYERS * INTERMEDIATE, HIDDEN], pl.BF16],
    post_rms_weight: pl.Tensor[[NUM_LAYERS, HIDDEN], pl.FP32],
    final_norm_weight: pl.Tensor[[1, HIDDEN], pl.FP32],
    lm_head_weight: pl.Tensor[[VOCAB, HIDDEN], pl.BF16],
    embed_weight: pl.Tensor[[VOCAB, HIDDEN], pl.BF16],
    sampled_ids_in: pl.Tensor[[BATCH_DYN, SAMPLED_IDS_PAD], pl.INT32],
    k_cache: pl.InOut[pl.Tensor[[KV_CACHE_ROWS_DYN, HEAD_DIM], pl.BF16]],
    v_cache: pl.InOut[pl.Tensor[[KV_CACHE_ROWS_DYN, HEAD_DIM], pl.BF16]],
    out: pl.Out[pl.Tensor[[BATCH_DYN, VOCAB], pl.FP32]],
    sampled_ids: pl.Out[pl.Tensor[[BATCH_DYN, SAMPLED_IDS_PAD], pl.INT32]],
    next_hidden: pl.Out[pl.Tensor[[BATCH_DYN, HIDDEN], pl.BF16]],
) -> None:
    decode_fwd(
        input_rms_weight,
        wq,
        wk,
        wv,
        q_norm_weight,
        k_norm_weight,
        seq_lens,
        block_table,
        slot_mapping,
        rope_cos,
        rope_sin,
        wo,
        w_gate,
        w_up,
        w_down,
        post_rms_weight,
        final_norm_weight,
        lm_head_weight,
        embed_weight,
        sampled_ids_in,
        k_cache,
        v_cache,
        out,
        sampled_ids,
        next_hidden,
        worker=0,
    )



@pl.jit.host
def qwen3_decode_feedback_host(
    input_rms_weight: pl.Tensor[[NUM_LAYERS, HIDDEN], pl.FP32],
    wq: pl.Tensor[[NUM_LAYERS * HIDDEN, HIDDEN], pl.BF16],
    wk: pl.Tensor[[NUM_LAYERS * HIDDEN, KV_HIDDEN], pl.BF16],
    wv: pl.Tensor[[NUM_LAYERS * HIDDEN, KV_HIDDEN], pl.BF16],
    q_norm_weight: pl.Tensor[[NUM_LAYERS, HEAD_DIM], pl.FP32],
    k_norm_weight: pl.Tensor[[NUM_LAYERS, HEAD_DIM], pl.FP32],
    seq_lens: pl.Tensor[[BATCH_DYN], pl.INT32],
    block_table: pl.Tensor[[D.block_table_flat], pl.INT32],
    slot_mapping: pl.Tensor[[BATCH_DYN], pl.INT32],
    rope_cos: pl.Tensor[[D.rope_seq, HEAD_DIM], pl.FP32],
    rope_sin: pl.Tensor[[D.rope_seq, HEAD_DIM], pl.FP32],
    wo: pl.Tensor[[NUM_LAYERS * HIDDEN, HIDDEN], pl.BF16],
    w_gate: pl.Tensor[[NUM_LAYERS * HIDDEN, INTERMEDIATE], pl.BF16],
    w_up: pl.Tensor[[NUM_LAYERS * HIDDEN, INTERMEDIATE], pl.BF16],
    w_down: pl.Tensor[[NUM_LAYERS * INTERMEDIATE, HIDDEN], pl.BF16],
    post_rms_weight: pl.Tensor[[NUM_LAYERS, HIDDEN], pl.FP32],
    final_norm_weight: pl.Tensor[[1, HIDDEN], pl.FP32],
    lm_head_weight: pl.Tensor[[VOCAB, HIDDEN], pl.BF16],
    embed_weight: pl.Tensor[[VOCAB, HIDDEN], pl.BF16],
    sampled_ids_in: pl.Tensor[[BATCH_DYN, SAMPLED_IDS_PAD], pl.INT32],
    k_cache: pl.InOut[pl.Tensor[[KV_CACHE_ROWS_DYN, HEAD_DIM], pl.BF16]],
    v_cache: pl.InOut[pl.Tensor[[KV_CACHE_ROWS_DYN, HEAD_DIM], pl.BF16]],
    out: pl.Out[pl.Tensor[[BATCH_DYN, VOCAB], pl.FP32]],
    sampled_ids: pl.Out[pl.Tensor[[BATCH_DYN, SAMPLED_IDS_PAD], pl.INT32]],
    next_hidden: pl.Out[pl.Tensor[[BATCH_DYN, HIDDEN], pl.BF16]],
    host_ids: pl.Out[pl.Tensor[[BATCH_DYN, SAMPLED_IDS_PAD], pl.INT32]],
) -> None:
    decode_feedback_fwd(
        input_rms_weight, wq, wk, wv,
        q_norm_weight, k_norm_weight,
        seq_lens, block_table, slot_mapping,
        rope_cos, rope_sin,
        wo, w_gate, w_up, w_down,
        post_rms_weight, final_norm_weight, lm_head_weight,
        embed_weight, sampled_ids_in,
        k_cache, v_cache,
        out, sampled_ids, next_hidden, host_ids,
        worker=0,
    )
