# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""DeepSeek-V4.1-Flash 40-layer decode backbone with retained HC state."""

import os
from pathlib import Path

from pypto.runtime import pto_isa_include_dir

import pypto.language as pl
import pypto.language.distributed as pld

from .compressor import STATE_WIDTH
from .comm_mesh import MESH_DIRECT, all_reduce_mesh_hc_post_collapse, mesh_local_buffers
from .config import (
    DSPARK_INCLUDE_DIR,
    B_DYN,
    BLOCK_SIZE,
    C1A_STORAGE_ROWS,
    C2A_STORAGE_ROWS,
    COMPRESSED_CACHE_BYTES,
    COMPRESSED_POOL_UNIT_ROWS,
    DECODE_BATCH,
    DECODE_INPUT_MAX_TOKENS,
    DRAFT_EXPERTS,
    DSPARK_DRAFT_LAYERS,
    DSPARK_SPEC_TOKENS,
    GREEDY_DECODE,
    DSPARK_LAST_TARGET_LAYER,
    DSPARK_TARGET_LAYER_IDS,
    INDEX_CACHE_GROUP,
    LOCAL_H,
    LOCAL_O_GROUPS,
    LOCAL_O_WIDTH,
    MOE_TOKENS,
    N_EXPERTS,
    Q_START_DYN,
    ROUTED_NZ,
    STATE_CAPACITY,
    T_DYN,
    T_PAD,
    TP_SIZE,
    VOCAB_PER_TP,
    ROUTED_W13_PANELS,
    ROUTED_W13_PANEL_BYTES,
    ROUTED_W2_PANELS,
    ROUTED_W2_PANEL_BYTES,
    W2_K,
    WEIGHT_BANK_SIZE,
    WINDOW_CACHE_BYTES,
    T,
    TARGET_ROUTE_SLOTS,
)
from .config import (
    FLASH as M,
)
from .config import MOE_INTER_LOCAL as MOE_INTER
from models.deepseek_v4_1_flash_lowlat.decode_attn_tp import (
    decode_c1a_full,
    decode_c1a_reindex,
    decode_c1a_reuse,
    decode_c2a_full,
    decode_c2a_reuse,
    decode_swa,
)
from .decode_indexer import (
    SOURCE_BANK_BYTES, SOURCE_WORKSPACE_BYTES, _source_c1a, _source_c2a, _source_reindex,
    bind_source_weights, plan_reindex_pool,
)
from .engram import (
    ENGRAM_K,
    ENGRAM_LOOKUPS_DYN,
    ENGRAM_PREP_WS_BYTES,
    ENGRAM_SHARD_ROWS,
    ENGRAM_WINDOW_ROWS,
    FUSE_ENGRAM_TP8,
    KV_OUT_LOCAL,
    N_HASH_COLS,
    engram,
    engram_apply_mesh_gate,
    engram_fused_tp8,
    engram_prefetch_lookup,
    engram_prefetch_proj_pub_into,
    mega_engram_proj_aic_tp8,
)
from .input_pack import prepare_compressed_lens
from .hc import HC_COL_TILE, HC_PARTIAL_STRIDE, clear_hc_padding
from .lightning_indexer import LI_INCLUDES, prepare_score_metadata
from .lm_head import MEGA_LM_HEAD_TP8, VOCAB
from .mla_reuse_weights import GAIN_ROWS, carrier_rows
from .moe_tp import TARGET_WORKSPACE_BYTES, moe_tp
from .o_proj_tp import MEGA_ATTN_TP8
from .rope_tables import ROPE_ROWS_DYN, materialize_rope_rows

# model config
D = M.hidden_size
DSPARK_MAIN_IN = DSPARK_DRAFT_LAYERS * D
HEAD_DIM = M.head_dim
ROPE_DIM = M.qk_rope_head_dim
Q_LORA = M.q_lora_rank
O_LORA = M.o_lora_rank
O_GROUP_IN = M.num_attention_heads * M.head_dim // M.o_groups
HC_MULT = M.hc_mult
HC_DIM = M.hc_dim
MIX_HC = M.mix_hc
INDEX_H = M.index_n_heads
INDEX_DIM = M.index_head_dim
INDEX_TOPK = M.index_topk
CANDIDATE_BLOCK_SIZE = M.candidate_block_size
CANDIDATE_TOPK_BLOCKS = M.candidate_topk_blocks
TOPK = M.num_experts_per_tok
FUSE_ATTN_MESH_MOE = (
    ROUTED_NZ and TP_SIZE == 8 and T in (6, 8) and T_PAD == 16 and D == 5120 and N_EXPERTS == 384 and TOPK == 6
)
MOE_HC_MIX_ROWS = 6 * T_PAD if FUSE_ATTN_MESH_MOE else T_DYN

FUSE_MOE_MESH_REUSE_ATTN = FUSE_ATTN_MESH_MOE and MEGA_ATTN_TP8
FUSE_SOURCE_FULL = FUSE_MOE_MESH_REUSE_ATTN and DECODE_BATCH == 1 and STATE_CAPACITY == 8
FUSE_ENGRAM_MESH_TP8 = FUSE_ENGRAM_TP8 and FUSE_ATTN_MESH_MOE and T == 8
HOIST_ENGRAM_TP8 = FUSE_ENGRAM_TP8 and FUSE_ENGRAM_MESH_TP8
FUSE_TARGET_ENTRY = MESH_DIRECT and HOIST_ENGRAM_TP8
ENCODER_BEGIN = 2 if FUSE_TARGET_ENTRY else 0
TARGET_PER_LAYER = FUSE_TARGET_ENTRY and FUSE_SOURCE_FULL
FUSE_LM_VERIFY_TP8 = DECODE_BATCH == 1 and TP_SIZE == 8 and T in (6, 8) and VOCAB == 129280
FUSE_FINAL_TARGET_MESH_TP8 = (
    GREEDY_DECODE and FUSE_LM_VERIFY_TP8 and MEGA_LM_HEAD_TP8
    and FUSE_MOE_MESH_REUSE_ATTN and T == 8 and DSPARK_SPEC_TOKENS == 7
)
# Select the Source and Reuse kernels, scratch size and packed weight ABI together.
# The fused graph already requires TP8, NZ and 384 Target experts.
PACKED_REUSE = (
    TARGET_PER_LAYER and FUSE_FINAL_TARGET_MESH_TP8 and DRAFT_EXPERTS == 128
    and WEIGHT_BANK_SIZE in (1, 40) and os.environ.get("DSV41_MLA_REUSE_V2") != "0"
)
LAYER_SCRATCH_BYTES = (2000 if PACKED_REUSE else 720) * 1024 + 64 * 64
# Entry exports three 32-row profiles, lengths and private packet storage.
PROFILE_ROWS = 128 if FUSE_TARGET_ENTRY else 2 * DECODE_INPUT_MAX_TOKENS
FIRST_REUSE_OFFSET = 1 if TARGET_PER_LAYER else 0
REUSE_ROPE_OFFSET = 2 * T_PAD if TARGET_PER_LAYER else 0

MX_GROUP = M.weight_block_size[0]


N_LAYERS = M.num_hidden_layers
ENGRAM_LAYERS = M.engram_layer_ids
C2A_SOURCE_COUNT = 3
# Physical rows of the target compressor weight input. The four gains
# remain at the front, followed by the optional contiguous Reuse banks.
KV_SOURCE_COUNT = GAIN_ROWS
COMPRESSOR_NORM_ROWS = carrier_rows(WEIGHT_BANK_SIZE) if PACKED_REUSE else GAIN_ROWS
COMPRESSED_SOURCE_UNITS = 5
INDEX_SOURCE_COUNT = 8


FWD_ORI_BLOCKS_DYN = pl.dynamic("FWD_ORI_BLOCKS_DYN")
FWD_CMP_BLOCKS_DYN = pl.dynamic("FWD_CMP_BLOCKS_DYN")
FWD_INDEX_BLOCKS_DYN = pl.dynamic("FWD_INDEX_BLOCKS_DYN")
FWD_STATE_BLOCKS_DYN = pl.dynamic("FWD_STATE_BLOCKS_DYN")
FWD_C2A_TABLE_DYN = pl.dynamic("FWD_C2A_TABLE_DYN")
FWD_C1A_TABLE_DYN = pl.dynamic("FWD_C1A_TABLE_DYN")


_KERNELS = Path(__file__).parent / "kernels"
_MLA = _KERNELS / "mla"
if PACKED_REUSE:
    _MLA = _MLA / "packed"
_MLA_INCLUDES = (*LI_INCLUDES, DSPARK_INCLUDE_DIR)


@pl.jit.extern(
    core_type="mixed", aic_source=_MLA / "source_c2a.cpp", aiv_source=_MLA / "source_c2a.cpp",
    dual_aiv_dispatch=True, include_dirs=_MLA_INCLUDES,
)
def source_c2a(
    bindings: pl.Tensor,
    profiles: pl.Tensor,
    window_slots: pl.Tensor,
    requests: pl.Tensor,
    table: pl.Tensor,
    window_ids: pl.Tensor,
    slots: pl.Tensor,
    starts: pl.Tensor,
    positions: pl.Tensor,
    state_table: pl.Tensor,
    gain: pl.Tensor,
    next_kv: pl.Tensor,
    kv_window: pl.InOut[pl.Tensor],
    kv_signal: pl.InOut[pl.Tensor],
    state: pl.InOut[pl.Tensor],
    hidden: pl.InOut[pl.Tensor],
    window: pl.InOut[pl.Tensor],
    mesh: pl.InOut[pl.Tensor],
    signal: pl.InOut[pl.Tensor],
    partial: pl.InOut[pl.Tensor],
    residual: pl.InOut[pl.Tensor],
    mix: pl.InOut[pl.Tensor],
    pre: pl.InOut[pl.Tensor],
    workspace: pl.InOut[pl.Tensor],
    compressed: pl.InOut[pl.Tensor],
    keys: pl.InOut[pl.Tensor],
    scales: pl.InOut[pl.Tensor],
    selected: pl.InOut[pl.Tensor],
    scratch: pl.InOut[pl.Tensor],
    scores: pl.Out[pl.Tensor],
    win_ctx: pl.Scalar[pl.INT64],
    sig_ctx: pl.Scalar[pl.INT64],
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    source: pl.Scalar[pl.INT32],
    active: pl.Scalar[pl.INT32],
    banks: pl.Scalar[pl.INT32],
    kv_ctx: pl.Scalar[pl.INT64],
    kv_sig_ctx: pl.Scalar[pl.INT64],
):
    ...


@pl.jit.extern(
    core_type="mixed", aic_source=_MLA / "source_c1a.cpp", aiv_source=_MLA / "source_c1a.cpp",
    dual_aiv_dispatch=True, include_dirs=_MLA_INCLUDES,
)
def source_c1a(
    bindings: pl.Tensor,
    profiles: pl.Tensor,
    window_slots: pl.Tensor,
    requests: pl.Tensor,
    table: pl.Tensor,
    window_ids: pl.Tensor,
    slots: pl.Tensor,
    hidden: pl.InOut[pl.Tensor],
    window: pl.InOut[pl.Tensor],
    mesh: pl.InOut[pl.Tensor],
    signal: pl.InOut[pl.Tensor],
    partial: pl.InOut[pl.Tensor],
    residual: pl.InOut[pl.Tensor],
    mix: pl.InOut[pl.Tensor],
    pre: pl.InOut[pl.Tensor],
    workspace: pl.InOut[pl.Tensor],
    compressed: pl.InOut[pl.Tensor],
    keys: pl.InOut[pl.Tensor],
    scales: pl.InOut[pl.Tensor],
    selected: pl.Out[pl.Tensor],
    scratch: pl.Out[pl.Tensor],
    scores: pl.Out[pl.Tensor],
    blocks: pl.Out[pl.Tensor],
    pool: pl.Out[pl.Tensor],
    win_ctx: pl.Scalar[pl.INT64],
    sig_ctx: pl.Scalar[pl.INT64],
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    source: pl.Scalar[pl.INT32],
    active: pl.Scalar[pl.INT32],
    banks: pl.Scalar[pl.INT32],
):
    ...


@pl.jit.extern(
    core_type="mixed", aic_source=_MLA / "source_reindex.cpp", aiv_source=_MLA / "source_reindex.cpp",
    dual_aiv_dispatch=True, include_dirs=_MLA_INCLUDES,
)
def source_reindex(
    bindings: pl.Tensor,
    profiles: pl.Tensor,
    window_slots: pl.Tensor,
    requests: pl.Tensor,
    table: pl.Tensor,
    window_ids: pl.Tensor,
    pool: pl.Tensor,
    hidden: pl.InOut[pl.Tensor],
    window: pl.InOut[pl.Tensor],
    mesh: pl.InOut[pl.Tensor],
    signal: pl.InOut[pl.Tensor],
    partial: pl.InOut[pl.Tensor],
    residual: pl.InOut[pl.Tensor],
    mix: pl.InOut[pl.Tensor],
    pre: pl.InOut[pl.Tensor],
    workspace: pl.InOut[pl.Tensor],
    compressed: pl.InOut[pl.Tensor],
    keys: pl.InOut[pl.Tensor],
    scales: pl.InOut[pl.Tensor],
    selected: pl.Out[pl.Tensor],
    scratch: pl.Out[pl.Tensor],
    scores: pl.Out[pl.Tensor],
    win_ctx: pl.Scalar[pl.INT64],
    sig_ctx: pl.Scalar[pl.INT64],
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    source: pl.Scalar[pl.INT32],
    active: pl.Scalar[pl.INT32],
    banks: pl.Scalar[pl.INT32],
):
    ...


_ENTRY_SOURCE = _KERNELS / "mega_target_entry_tp8.cpp"


@pl.jit.extern(
    core_type="mixed", aic_source=_ENTRY_SOURCE, aiv_source=_ENTRY_SOURCE,
    include_dirs=(pto_isa_include_dir(), DSPARK_INCLUDE_DIR), dual_aiv_dispatch=True,
)
def mega_target_entry_tp8(
    ids: pl.Tensor,
    table: pl.Tensor,
    scales: pl.Tensor,
    wkv: pl.Tensor,
    swkv: pl.Tensor,
    token_ids: pl.Tensor,
    embedding: pl.Tensor,
    second_wkv: pl.Tensor,
    second_scale: pl.Tensor,
    gain: pl.Tensor,
    weights: pl.Tensor,
    positions: pl.Tensor,
    freqs_cos: pl.Tensor,
    freqs_sin: pl.Tensor,
    slots: pl.Tensor,
    indices: pl.Tensor,
    kv_window: pl.InOut[pl.Tensor],
    kv_signal: pl.InOut[pl.Tensor],
    mesh_window: pl.InOut[pl.Tensor],
    mesh_signal: pl.InOut[pl.Tensor],
    x_hc: pl.InOut[pl.Tensor],
    pre_mix: pl.InOut[pl.Tensor],
    attention_hidden: pl.InOut[pl.Tensor],
    first_prep: pl.InOut[pl.Tensor],
    second_prep: pl.InOut[pl.Tensor],
    local_kv: pl.InOut[pl.Tensor],
    windows: pl.InOut[pl.Tensor],
    partial: pl.InOut[pl.Tensor],
    mix: pl.InOut[pl.Tensor],
    workspace: pl.InOut[pl.Tensor],
    second_kv: pl.InOut[pl.Tensor],
    angles: pl.InOut[pl.Tensor[[PROFILE_ROWS, ROPE_DIM // 2], pl.FP32]],
    table_ctx: pl.Scalar[pl.INT64],
    scales_ctx: pl.Scalar[pl.INT64],
    kv_ctx: pl.Scalar[pl.INT64],
    kv_sig_ctx: pl.Scalar[pl.INT64],
    mesh_ctx: pl.Scalar[pl.INT64],
    mesh_sig_ctx: pl.Scalar[pl.INT64],
    rank: pl.Scalar[pl.INT32],
    shard_rows: pl.Scalar[pl.INT64],
    tokens: pl.Scalar[pl.INT32],
    vocab_per_rank: pl.Scalar[pl.INT32],
    half_capacity: pl.Scalar[pl.INDEX],
    full_capacity: pl.Scalar[pl.INDEX],
    layer_id: pl.Scalar[pl.INT32],
):
    """Run one fresh Target layer and its Engram work."""
    ...


_PAIR_BIND_SOURCE = _KERNELS / "moe" / "bind_weights.cpp"
_DRAFT_BIND_SOURCE = _KERNELS / "draft" / "bind_weights.cpp"
PAIR_BYTES = TARGET_WORKSPACE_BYTES if MESH_DIRECT else 1
PAIR_WEIGHTS_OFFSET = 1251328


@pl.jit.extern(core_type="aiv", source=_DRAFT_BIND_SOURCE, include_dirs=(pto_isa_include_dir(), DSPARK_INCLUDE_DIR))
def bind_reuse_weights(
    norm: pl.Tensor,
    function: pl.Tensor,
    scale: pl.Tensor,
    base: pl.Tensor,
    gate: pl.Tensor,
    bias: pl.Tensor,
    w13: pl.Tensor,
    s13: pl.Tensor,
    w2: pl.Tensor,
    s2: pl.Tensor,
    shared_w1: pl.Tensor,
    shared_s1: pl.Tensor,
    shared_w2: pl.Tensor,
    shared_s2: pl.Tensor,
    shared_w3: pl.Tensor,
    shared_s3: pl.Tensor,
    workspace: pl.Out[pl.Tensor],
    banks: pl.Scalar[pl.INT32],
    offset: pl.Scalar[pl.INT32],
):
    """Bind the three draft weight rows independently of the Target schedule."""
    ...


@pl.jit.extern(core_type="aiv", source=_PAIR_BIND_SOURCE, include_dirs=(pto_isa_include_dir(), DSPARK_INCLUDE_DIR))
def _bind_target_weights(
    norm: pl.Tensor,
    function: pl.Tensor,
    scale: pl.Tensor,
    base: pl.Tensor,
    gate: pl.Tensor,
    bias: pl.Tensor,
    w13: pl.Tensor,
    s13: pl.Tensor,
    w2: pl.Tensor,
    s2: pl.Tensor,
    shared_w1: pl.Tensor,
    shared_s1: pl.Tensor,
    shared_w2: pl.Tensor,
    shared_s2: pl.Tensor,
    shared_w3: pl.Tensor,
    shared_s3: pl.Tensor,
    workspace: pl.Out[pl.Tensor],
    banks: pl.Scalar[pl.INT32],
    offset: pl.Scalar[pl.INT32],
):
    """Build all Target FFN weight rows, static packets, schedules and lookup tables."""
    ...


@pl.jit.inline(auto_scope=False)
def _alloc_hc_mix_views(tokens: pl.Scalar[pl.INDEX], attn_sq: pl.Tensor):
    if FUSE_ATTN_MESH_MOE:
        attn_hc_mix = pl.create_tensor([6 * T_PAD, HC_MULT], dtype=pl.FP32)
        attention_pre_mix = pl.slice(attn_hc_mix, [tokens, HC_MULT], [0, 0])
        attn_post_mix = attn_hc_mix[T_PAD : 2 * T_PAD, :]
        attn_residual_mix = pl.reshape(attn_hc_mix[2 * T_PAD : 6 * T_PAD, :], [T_PAD, HC_MULT, HC_MULT])
        moe_sq = attn_sq
    else:
        attention_pre_mix = pl.create_tensor([tokens, HC_MULT], dtype=pl.FP32)
        attn_hc_mix = attention_pre_mix
        moe_sq = pl.create_tensor([T_PAD, D // HC_COL_TILE, HC_PARTIAL_STRIDE], dtype=pl.FP32)
        attn_post_mix = attention_pre_mix
        attn_residual_mix = moe_sq
    return attn_hc_mix, attention_pre_mix, attn_post_mix, attn_residual_mix, moe_sq


@pl.jit.inline(auto_scope=False)
def _slice_attn_weights(
    wl: pl.Scalar[pl.INDEX],
    hc_attn_fn: pl.Tensor, hc_attn_scale: pl.Tensor, hc_attn_base: pl.Tensor, attn_norm_weight: pl.Tensor,
    wq_a: pl.Tensor, wq_a_scale: pl.Tensor, q_norm_weight: pl.Tensor, wq_b: pl.Tensor, wq_b_scale: pl.Tensor,
    wkv: pl.Tensor, wkv_scale: pl.Tensor, kv_norm_weight: pl.Tensor, attn_sink: pl.Tensor,
    wo_a: pl.Tensor, wo_a_scale: pl.Tensor, wo_b: pl.Tensor, wo_b_scale: pl.Tensor,
):
    l_hc_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32] = pl.slice(hc_attn_fn, [MIX_HC, HC_DIM], [wl * MIX_HC, 0])
    l_hc_sc: pl.Tensor[[3], pl.FP32] = pl.slice(hc_attn_scale, [3], [wl * 3])
    l_hc_bs: pl.Tensor[[MIX_HC], pl.FP32] = pl.slice(hc_attn_base, [MIX_HC], [wl * MIX_HC])
    l_norm: pl.Tensor[[D], pl.BF16] = pl.slice(attn_norm_weight, [D], [wl * D])
    l_wqa: pl.Tensor[[D, Q_LORA], pl.FP8E4M3FN] = wq_a[wl]
    l_sqa: pl.Tensor[[D // MX_GROUP, Q_LORA], pl.FP8E8M0] = pl.slice(wq_a_scale, [D // MX_GROUP, Q_LORA], [wl * (D // MX_GROUP), 0])
    l_qn: pl.Tensor[[Q_LORA], pl.BF16] = pl.slice(q_norm_weight, [Q_LORA], [wl * Q_LORA])
    l_wqb: pl.Tensor[[Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN] = wq_b[wl]
    l_sqb: pl.Tensor[[Q_LORA // MX_GROUP, LOCAL_H * HEAD_DIM], pl.FP8E8M0] = pl.slice(wq_b_scale, [Q_LORA // MX_GROUP, LOCAL_H * HEAD_DIM], [wl * (Q_LORA // MX_GROUP), 0])
    l_wkv: pl.Tensor[[D, HEAD_DIM], pl.FP8E4M3FN] = wkv[wl]
    l_skv: pl.Tensor[[D // MX_GROUP, HEAD_DIM], pl.FP8E8M0] = pl.slice(wkv_scale, [D // MX_GROUP, HEAD_DIM], [wl * (D // MX_GROUP), 0])
    l_kvn: pl.Tensor[[HEAD_DIM], pl.BF16] = pl.slice(kv_norm_weight, [HEAD_DIM], [wl * HEAD_DIM])
    l_sink: pl.Tensor[[LOCAL_H], pl.FP32] = pl.slice(attn_sink, [LOCAL_H], [wl * LOCAL_H])
    l_woa: pl.Tensor[[LOCAL_O_GROUPS * O_GROUP_IN, O_LORA], pl.FP8E4M3FN] = wo_a[wl]
    l_soa: pl.Tensor[[LOCAL_O_GROUPS * O_GROUP_IN // 32, O_LORA], pl.FP8E8M0] = wo_a_scale[wl]
    l_wob: pl.Tensor[[LOCAL_O_WIDTH, D], pl.FP8E4M3FN] = wo_b[wl]
    l_sob: pl.Tensor[[LOCAL_O_WIDTH // MX_GROUP, D], pl.FP8E8M0] = pl.slice(wo_b_scale, [LOCAL_O_WIDTH // MX_GROUP, D], [wl * (LOCAL_O_WIDTH // MX_GROUP), 0])
    return (
        l_hc_fn, l_hc_sc, l_hc_bs, l_norm, l_wqa, l_sqa, l_qn, l_wqb, l_sqb,
        l_wkv, l_skv, l_kvn, l_sink, l_woa, l_soa, l_wob, l_sob,
    )


@pl.jit.inline(auto_scope=False)
def _slice_ffn_weights(
    wl: pl.Scalar[pl.INDEX],
    hc_ffn_fn: pl.Tensor, hc_ffn_scale: pl.Tensor, hc_ffn_base: pl.Tensor, ffn_norm_weight: pl.Tensor,
    gate_weight: pl.Tensor, correction_bias: pl.Tensor,
    routed_w13: pl.Tensor, routed_w13_scale: pl.Tensor, routed_w2: pl.Tensor, routed_w2_scale: pl.Tensor,
    shared_w1: pl.Tensor, shared_w1_scale: pl.Tensor, shared_w2: pl.Tensor, shared_w2_scale: pl.Tensor,
    shared_w3: pl.Tensor, shared_w3_scale: pl.Tensor,
):
    base = wl * N_EXPERTS
    f_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32] = pl.slice(hc_ffn_fn, [MIX_HC, HC_DIM], [wl * MIX_HC, 0])
    f_sc: pl.Tensor[[3], pl.FP32] = pl.slice(hc_ffn_scale, [3], [wl * 3])
    f_bs: pl.Tensor[[MIX_HC], pl.FP32] = pl.slice(hc_ffn_base, [MIX_HC], [wl * MIX_HC])
    f_norm: pl.Tensor[[D], pl.BF16] = pl.slice(ffn_norm_weight, [D], [wl * D])
    f_gate: pl.Tensor[[N_EXPERTS, D], pl.BF16] = pl.slice(gate_weight, [N_EXPERTS, D], [base, 0])
    f_bias: pl.Tensor[[N_EXPERTS], pl.FP32] = pl.slice(correction_bias, [N_EXPERTS], [base])
    f_w13: pl.Tensor[[N_EXPERTS, ROUTED_W13_PANELS, 2, D // 2, ROUTED_W13_PANEL_BYTES], pl.UINT8] = pl.slice(routed_w13, [N_EXPERTS, ROUTED_W13_PANELS, 2, D // 2, ROUTED_W13_PANEL_BYTES], [base, 0, 0, 0, 0])
    f_s13: pl.Tensor[[N_EXPERTS, (D // MX_GROUP) * (2 * W2_K)], pl.FP8E8M0] = pl.slice(routed_w13_scale, [N_EXPERTS, (D // MX_GROUP) * (2 * W2_K)], [base, 0])
    f_w2: pl.Tensor[[N_EXPERTS, ROUTED_W2_PANELS, W2_K, ROUTED_W2_PANEL_BYTES], pl.UINT8] = pl.slice(routed_w2, [N_EXPERTS, ROUTED_W2_PANELS, W2_K, ROUTED_W2_PANEL_BYTES], [base, 0, 0, 0])
    f_s2: pl.Tensor[[N_EXPERTS, (W2_K // MX_GROUP) * D], pl.FP8E8M0] = pl.slice(routed_w2_scale, [N_EXPERTS, (W2_K // MX_GROUP) * D], [base, 0])
    f_sw1: pl.Tensor[[D, MOE_INTER], pl.FP8E4M3FN] = shared_w1[wl]
    f_ss1: pl.Tensor[[D // MX_GROUP, MOE_INTER], pl.FP8E8M0] = pl.slice(shared_w1_scale, [D // MX_GROUP, MOE_INTER], [wl * (D // MX_GROUP), 0])
    f_sw2: pl.Tensor[[W2_K, D], pl.FP8E4M3FN] = shared_w2[wl]
    f_ss2: pl.Tensor[[W2_K // MX_GROUP, D], pl.FP8E8M0] = pl.slice(shared_w2_scale, [W2_K // MX_GROUP, D], [wl * (W2_K // MX_GROUP), 0])
    f_sw3: pl.Tensor[[D, MOE_INTER], pl.FP8E4M3FN] = shared_w3[wl]
    f_ss3: pl.Tensor[[D // MX_GROUP, MOE_INTER], pl.FP8E8M0] = pl.slice(shared_w3_scale, [D // MX_GROUP, MOE_INTER], [wl * (D // MX_GROUP), 0])
    return (
        f_fn, f_sc, f_bs, f_norm, f_gate, f_bias, f_w13, f_s13, f_w2, f_s2,
        f_sw1, f_ss1, f_sw2, f_ss2, f_sw3, f_ss3,
    )


if PACKED_REUSE:
    _REUSE_LAYER = _MLA / "reuse_layer.cpp"
elif TARGET_PER_LAYER:
    _REUSE_LAYER = _KERNELS / "mega_reuse_layer_tp8.cpp"
else:
    _REUSE_LAYER = _MLA / "reuse_host_engram.cpp"


@pl.jit.extern(
    core_type="mixed", aic_source=_REUSE_LAYER, aiv_source=_REUSE_LAYER,
    dual_aiv_dispatch=True, include_dirs=_MLA_INCLUDES,
)
def mega_reuse_layer_tp8(
    norm: pl.Tensor,
    function: pl.Tensor,
    scale: pl.Tensor,
    base: pl.Tensor,
    projections: pl.Tensor,
    q_norm: pl.Tensor,
    kv_norm: pl.Tensor,
    sink: pl.Tensor,
    rope_pair: pl.Tensor,
    window_slots: pl.Tensor,
    window_ids: pl.Tensor,
    selected: pl.Tensor,
    compressed: pl.Tensor,
    capture: pl.InOut[pl.Tensor],
    hidden: pl.InOut[pl.Tensor],
    mix: pl.InOut[pl.Tensor],
    window: pl.InOut[pl.Tensor],
    mesh: pl.InOut[pl.Tensor],
    signal: pl.InOut[pl.Tensor],
    residual: pl.InOut[pl.Tensor],
    partial: pl.InOut[pl.Tensor],
    pre: pl.InOut[pl.Tensor],
    workspace: pl.InOut[pl.Tensor],
    scratch: pl.InOut[pl.Tensor],
    win_ctx: pl.Scalar[pl.INT64],
    sig_ctx: pl.Scalar[pl.INT64],
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    banks: pl.Scalar[pl.INT32],
):
    """Run attention and MoE for a single Target Reuse layer."""
    ...


@pl.jit.inline(auto_scope=False)
def _schedule_reuse_layers(
    layer: pl.Scalar[pl.INDEX], group_size: pl.constexpr,
    bindings: pl.Tensor, norm: pl.Tensor, function: pl.Tensor, scale: pl.Tensor, base: pl.Tensor,
    carrier: pl.Tensor, q_norm: pl.Tensor, kv_norm: pl.Tensor, sink: pl.Tensor,
    profiles: pl.Tensor, slots: pl.Tensor, window_ids: pl.Tensor, selected: pl.Tensor,
    compressed: pl.Tensor, capture: pl.Tensor, hidden: pl.Tensor, mix: pl.Tensor, windows: pl.Tensor,
    mesh: pld.DistributedTensor, signal: pld.DistributedTensor, residual: pl.Tensor, partial: pl.Tensor, pre: pl.Tensor,
    workspace: pl.Tensor, scratch: pl.Tensor, win_ctx: pl.Scalar[pl.INT64], sig_ctx: pl.Scalar[pl.INT64],
    rank: pl.Scalar[pl.INT32],
):
    rope_pair = pl.slice(profiles, [2 * T_PAD, ROPE_DIM // 2], [REUSE_ROPE_OFFSET, 0])
    if PACKED_REUSE:
        projections = carrier
    else:
        projections = bindings
    blocks = pl.tensor.dim(windows, 0) // group_size
    for offset in pl.unroll(FIRST_REUSE_OFFSET, group_size):
        local_mesh, local_signal = mesh_local_buffers(mesh, signal)
        layer_id = layer + offset
        epoch = pl.cast(2 * layer_id + 1, pl.INT32)
        tap_column = pl.max(0, layer_id - DSPARK_TARGET_LAYER_IDS[0]) * D
        tap = pl.slice(capture, [T, D], [0, tap_column])
        window = pl.slice(windows, [blocks, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], [offset * blocks, 0, 0, 0])
        with pl.spmd(32, name_hint="mega_reuse_layer_tp8", sync_start=True, allow_early_resolve=True):
            mega_reuse_layer_tp8(
                norm, function, scale, base, projections, q_norm, kv_norm, sink,
                rope_pair, slots, window_ids, selected, compressed, tap,
                hidden, mix, window, local_mesh, local_signal, residual, partial, pre, workspace, scratch,
                win_ctx, sig_ctx, rank, epoch, WEIGHT_BANK_SIZE,
            )


@pl.jit.incore
def capture_dspark_target_hidden(
    x_hc: pl.InOut[pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32]],
    target_hidden: pl.InOut[pl.Tensor[[T_DYN, DSPARK_MAIN_IN], pl.BF16]],
    active_rows: pl.Scalar[pl.INT32],
    target_column: pl.Scalar[pl.INDEX],
):
    """Register the residual as InOut so the next layer waits for this snapshot."""
    block = pl.tile.get_block_idx()
    for token in pl.range(block, pl.min(active_rows, MOE_TOKENS), 64):
        hc_row = x_hc[token : token + 1, 0:HC_MULT, 0:D]
        hc_mean = pl.mul(pl.col_sum(pl.reshape(hc_row, [HC_MULT, D])), 1.0 / HC_MULT)
        target_hidden[token : token + 1, target_column : target_column + D] = pl.cast(hc_mean, pl.BF16, mode="rint")
    return x_hc, target_hidden


@pl.jit.incore
def capture_dspark_target_hidden_3(
    x_hc_0: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    x_hc_1: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    x_hc_2: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    target_hidden: pl.InOut[pl.Tensor[[T_DYN, DSPARK_MAIN_IN], pl.BF16]],
    active_rows: pl.Scalar[pl.INT32],
):
    """Capture all three L37-L39 target hidden taps in one 24-AIV task overlapped with L39 mesh."""
    block = pl.tile.get_block_idx()
    tap = block // 8
    lane = block % 8
    target_column = tap * D
    for token in pl.range(lane, pl.min(active_rows, MOE_TOKENS), 8):
        if tap == 0:
            hc_row = x_hc_0[token : token + 1, 0:HC_MULT, 0:D]
        elif tap == 1:
            hc_row = x_hc_1[token : token + 1, 0:HC_MULT, 0:D]
        else:
            hc_row = x_hc_2[token : token + 1, 0:HC_MULT, 0:D]
        hc_mean = pl.mul(pl.col_sum(pl.reshape(hc_row, [HC_MULT, D])), 1.0 / HC_MULT)
        target_hidden[token : token + 1, target_column : target_column + D] = pl.cast(hc_mean, pl.BF16, mode="rint")
    return target_hidden


@pl.jit.inline(auto_scope=False)
def _materialize_rope_and_lens(
    freqs_cos: pl.Tensor[[2, ROPE_ROWS_DYN, ROPE_DIM // 2], pl.FP32],
    freqs_sin: pl.Tensor[[2, ROPE_ROWS_DYN, ROPE_DIM // 2], pl.FP32],
    position_ids: pl.Tensor[[T_DYN], pl.INT32],
    active_tokens: pl.Scalar[pl.INT32],
    base_rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    base_rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    compressed_token_rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    compressed_token_rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    c2a_rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    c2a_rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    c2a_compressed_lens: pl.Tensor[[T_DYN], pl.INT32],
    c2a_capacity: pl.Scalar[pl.INDEX],
    c1a_compressed_lens: pl.Tensor[[T_DYN], pl.INT32],
    c1a_capacity: pl.Scalar[pl.INDEX],
):
    """Materialize all three RoPE profiles and both compressed-length vectors in one 8-AIV task."""
    rows = pl.tensor.dim(position_ids, 0)
    freqs_cos_0 = freqs_cos[0]
    freqs_sin_0 = freqs_sin[0]
    freqs_cos_1 = freqs_cos[1]
    freqs_sin_1 = freqs_sin[1]
    positions_row = pl.reshape(position_ids, [1, rows])
    c2a_row = pl.reshape(c2a_compressed_lens, [1, rows])
    c1a_row = pl.reshape(c1a_compressed_lens, [1, rows])
    with pl.spmd(8, name_hint="v41_rope_and_lens"):
        worker = pl.tile.get_block_idx()
        ones = pl.full([1, ROPE_DIM // 2], dtype=pl.FP32, value=1.0)
        zeros = pl.full([1, ROPE_DIM // 2], dtype=pl.FP32, value=0.0)
        for token in pl.range(worker, active_tokens, 8):
            pos = pl.cast(pl.read(position_ids, [token]), pl.INDEX)
            if pos >= 0:
                base_rope_cos[token : token + 1, :] = freqs_cos_0[pos : pos + 1, :]
                base_rope_sin[token : token + 1, :] = freqs_sin_0[pos : pos + 1, :]
                compressed_token_rope_cos[token : token + 1, :] = freqs_cos_1[pos : pos + 1, :]
                compressed_token_rope_sin[token : token + 1, :] = freqs_sin_1[pos : pos + 1, :]
            else:
                base_rope_cos[token : token + 1, :] = ones
                base_rope_sin[token : token + 1, :] = zeros
                compressed_token_rope_cos[token : token + 1, :] = ones
                compressed_token_rope_sin[token : token + 1, :] = zeros
            if pos >= 0 and (pos + 1) % 2 == 0:
                pair_pos = pos - 1
                c2a_rope_cos[token : token + 1, :] = freqs_cos_1[pair_pos : pair_pos + 1, :]
                c2a_rope_sin[token : token + 1, :] = freqs_sin_1[pair_pos : pair_pos + 1, :]
            else:
                c2a_rope_cos[token : token + 1, :] = ones
                c2a_rope_sin[token : token + 1, :] = zeros
        if worker == 0:
            for row in pl.range(0, rows, 16):
                active = pl.min(16, rows - row)
                positions = pl.load(positions_row, [0, row], [1, 16], valid_shape=[1, active])
                visible = pl.add(positions, 1)
                lower = pl.tile.full([1, 16], dtype=pl.INT32, value=0)
                c2a_bounded = pl.minimum(pl.maximum(pl.shrs(visible, 1), lower), pl.add(lower, pl.cast(c2a_capacity, pl.INT32)))
                pl.store(c2a_bounded, [0, row], c2a_row)
                c1a_bounded = pl.minimum(pl.maximum(visible, lower), pl.add(lower, pl.cast(c1a_capacity, pl.INT32)))
                pl.store(c1a_bounded, [0, row], c1a_row)


@pl.jit.inline(auto_scope=False)
def decode_encoder(
    attn_collapsed: pl.Tensor, attn_sq: pl.Tensor,
    engram_ids: pl.Tensor[[2 * T_DYN * N_HASH_COLS, 1], pl.INT32],
    engram_scales: pld.DistributedTensor[[2 * ENGRAM_SHARD_ROWS, 8], pl.UINT8],
    engram_payload: pld.DistributedTensor[[2 * ENGRAM_SHARD_ROWS, 256], pl.UINT8],
    engram_wkv: pl.Tensor[[2, ENGRAM_K, KV_OUT_LOCAL], pl.FP8E4M3FN],
    engram_wkv_scale: pl.Tensor[[2 * (ENGRAM_K // 32), KV_OUT_LOCAL], pl.FP8E8M0],
    engram_weight: pl.Tensor[[2, HC_MULT, D], pl.FP32],
    engram_kv_window: pl.InOut[pld.DistributedTensor[[ENGRAM_WINDOW_ROWS, KV_OUT_LOCAL], pl.BF16]],
    engram_signal: pl.InOut[pld.DistributedTensor[[TP_SIZE, 1], pl.INT32]],
    x_hc: pl.InOut[pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32]],
    pre_mix: pl.InOut[pl.Tensor[[T_DYN, HC_MULT], pl.FP32]],
    hc_attn_fn: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[WEIGHT_BANK_SIZE * 3], pl.FP32],
    hc_attn_base: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * D], pl.BF16],
    wq_a: pl.Tensor[[WEIGHT_BANK_SIZE, D, Q_LORA], pl.FP8E4M3FN],
    q_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[WEIGHT_BANK_SIZE, Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN],
    wkv: pl.Tensor[[WEIGHT_BANK_SIZE, D, HEAD_DIM], pl.FP8E4M3FN],
    kv_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[WEIGHT_BANK_SIZE, LOCAL_O_GROUPS * O_GROUP_IN, O_LORA], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[WEIGHT_BANK_SIZE, LOCAL_O_GROUPS * O_GROUP_IN // 32, O_LORA], pl.FP8E8M0],
    wo_b: pl.Tensor[[WEIGHT_BANK_SIZE, LOCAL_O_WIDTH, D], pl.FP8E4M3FN],
    freqs_cos: pl.Tensor[[2, ROPE_ROWS_DYN, ROPE_DIM // 2], pl.FP32],
    freqs_sin: pl.Tensor[[2, ROPE_ROWS_DYN, ROPE_DIM // 2], pl.FP32],
    token_rope_cos: pl.Out[pl.Tensor[[DECODE_INPUT_MAX_TOKENS, ROPE_DIM // 2], pl.FP32]],
    token_rope_sin: pl.Out[pl.Tensor[[DECODE_INPUT_MAX_TOKENS, ROPE_DIM // 2], pl.FP32]],
    window_slots: pl.Tensor[[T_DYN], pl.INT64],
    window_indices: pl.Tensor[[T_DYN, BLOCK_SIZE], pl.INT32],
    window_cache_pool: pl.InOut[pl.Tensor[[FWD_ORI_BLOCKS_DYN, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    compressed_cache_pool: pl.InOut[pl.Tensor[[FWD_CMP_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, COMPRESSED_CACHE_BYTES], pl.UINT8]],
    token_to_req_indices: pl.Tensor[[T_DYN], pl.INT32],
    position_ids: pl.Tensor[[T_DYN], pl.INT32],
    index_cache_pool: pl.InOut[pl.Tensor[[FWD_INDEX_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // 2], pl.UINT8]],
    index_cache_scale_pool: pl.InOut[
        pl.Tensor[[FWD_INDEX_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // INDEX_CACHE_GROUP], pl.FP8E8M0]
    ],
    c2a_index_block_table: pl.Tensor[[B_DYN, FWD_C2A_TABLE_DYN], pl.INT32],
    c2a_compressor_wkv: pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16, pl.NZ],
    c2a_compressor_wgate: pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16, pl.NZ],
    c1a_compressor_wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    query_start_loc: pl.Tensor[[Q_START_DYN], pl.INT32],
    state_block_table: pl.Tensor[[B_DYN, 1], pl.INT32],
    state_cache_pool: pl.InOut[pl.Tensor[[FWD_STATE_BLOCKS_DYN, STATE_CAPACITY, STATE_WIDTH], pl.FP32]],
    compressor_norm_weight: pl.Tensor[[COMPRESSOR_NORM_ROWS * HEAD_DIM], pl.BF16],
    c2a_compressed_slots: pl.Tensor[[T_DYN], pl.INT64],
    index_wk: pl.Tensor[[INDEX_SOURCE_COUNT, HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ],
    index_norm_weight: pl.Tensor[[INDEX_SOURCE_COUNT * INDEX_DIM], pl.BF16],
    index_wq_b: pl.Tensor[[INDEX_SOURCE_COUNT, Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN],
    index_weights_proj: pl.Tensor[[INDEX_SOURCE_COUNT, D, INDEX_H], pl.BF16, pl.NZ],
    hc_ffn_fn: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[WEIGHT_BANK_SIZE * 3], pl.FP32],
    hc_ffn_base: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC], pl.FP32],
    ffn_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * D], pl.BF16],
    gate_weight: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, D], pl.BF16],
    correction_bias: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS], pl.FP32],
    routed_w13: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, ROUTED_W13_PANELS, 2, D // 2, ROUTED_W13_PANEL_BYTES], pl.UINT8],
    routed_w2: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, ROUTED_W2_PANELS, W2_K, ROUTED_W2_PANEL_BYTES], pl.UINT8],
    shared_w1: pl.Tensor[[WEIGHT_BANK_SIZE, D, MOE_INTER], pl.FP8E4M3FN],
    shared_w2: pl.Tensor[[WEIGHT_BANK_SIZE, W2_K, D], pl.FP8E4M3FN],
    shared_w3: pl.Tensor[[WEIGHT_BANK_SIZE, D, MOE_INTER], pl.FP8E4M3FN],
    mesh_window: pld.DistributedTensor,
    mesh_signal: pld.DistributedTensor,
    active_tokens: pl.Scalar[pl.INT32],
    rank: pl.Scalar[pl.INT32],
    wq_a_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), Q_LORA], pl.FP8E8M0],
    wq_b_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (Q_LORA // MX_GROUP), LOCAL_H * HEAD_DIM], pl.FP8E8M0],
    wkv_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), HEAD_DIM], pl.FP8E8M0],
    wo_b_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (LOCAL_O_WIDTH // MX_GROUP), D], pl.FP8E8M0],
    index_wq_b_scale: pl.Tensor[[INDEX_SOURCE_COUNT * (Q_LORA // MX_GROUP), INDEX_H * INDEX_DIM], pl.FP8E8M0],
    routed_w13_scale: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, (D // MX_GROUP) * (2 * W2_K)], pl.FP8E8M0],
    routed_w2_scale: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, (W2_K // MX_GROUP) * D], pl.FP8E8M0],
    shared_w1_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0],
    shared_w2_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (W2_K // MX_GROUP), D], pl.FP8E8M0],
    shared_w3_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0],
    c1a_compressed_lens: pl.Tensor[[T_DYN], pl.INT32] = None,
    c1a_capacity: pl.Scalar[pl.INDEX] = 0,
    fuse_c1a_lens: pl.constexpr = False,
    token_rope_cs: pl.Tensor[[PROFILE_ROWS, ROPE_DIM // 2], pl.FP32] = None,
    pair_workspace: pl.Tensor = None,
    source_banks: pl.Tensor = None,
    target_hidden: pl.Tensor = None,
    target_ids: pl.Tensor[[T_PAD], pl.INT64] = None,
    embedding_weight: pl.Tensor = None,
    draft_ready: pl.Scalar[pl.TASK_ID] = None,
) -> tuple[
    pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
    pl.Tensor[[DECODE_INPUT_MAX_TOKENS, ROPE_DIM // 2], pl.FP32],
    pl.Tensor[[DECODE_INPUT_MAX_TOKENS, ROPE_DIM // 2], pl.FP32],
    pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    pl.Tensor[[T_PAD, D], pl.BF16],
    pl.Tensor[[MOE_HC_MIX_ROWS, HC_MULT], pl.FP32],
    pl.Tensor[[33, 2], pl.INT32],
]:
    x_hc.bind_dynamic(0, T_DYN)
    pre_mix.bind_dynamic(0, T_DYN)
    window_cache_pool.bind_dynamic(0, FWD_ORI_BLOCKS_DYN)
    compressed_cache_pool.bind_dynamic(0, FWD_CMP_BLOCKS_DYN)
    index_cache_pool.bind_dynamic(0, FWD_INDEX_BLOCKS_DYN)
    index_cache_scale_pool.bind_dynamic(0, FWD_INDEX_BLOCKS_DYN)
    c2a_compressed_slots.bind_dynamic(0, T_DYN)
    c2a_index_block_table.bind_dynamic(0, B_DYN)
    c2a_index_block_table.bind_dynamic(1, FWD_C2A_TABLE_DYN)
    state_cache_pool.bind_dynamic(0, FWD_STATE_BLOCKS_DYN)
    tokens = pl.tensor.dim(x_hc, 0)
    position_ids.bind_dynamic(0, T_DYN)
    freqs_cos.bind_dynamic(1, ROPE_ROWS_DYN)
    freqs_sin.bind_dynamic(1, ROPE_ROWS_DYN)
    compressed_token_rope_cos = pl.slice(token_rope_cos, [tokens, ROPE_DIM // 2], [0, 0])
    compressed_token_rope_sin = pl.slice(token_rope_sin, [tokens, ROPE_DIM // 2], [0, 0])
    if TARGET_PER_LAYER:
        base_rope_cs = token_rope_cs
    else:
        base_rope_cs = pl.create_tensor([PROFILE_ROWS, ROPE_DIM // 2], dtype=pl.FP32)
    if FUSE_TARGET_ENTRY:
        base_rope_cos = pl.slice(base_rope_cs, [tokens, ROPE_DIM // 2], [0, 0])
        base_rope_sin = pl.slice(base_rope_cs, [tokens, ROPE_DIM // 2], [T_PAD, 0])
    else:
        base_rope_cos = pl.create_tensor([tokens, ROPE_DIM // 2], dtype=pl.FP32)
        base_rope_sin = pl.create_tensor([tokens, ROPE_DIM // 2], dtype=pl.FP32)
    c2a_rope_cos = pl.create_tensor([tokens, ROPE_DIM // 2], dtype=pl.FP32)
    c2a_rope_sin = pl.create_tensor([tokens, ROPE_DIM // 2], dtype=pl.FP32)
    c2a_compressed_lens = pl.create_tensor([tokens], dtype=pl.INT32)
    capacity = pl.tensor.dim(c2a_index_block_table, 1) * C2A_STORAGE_ROWS
    if fuse_c1a_lens:
        if not TARGET_PER_LAYER:
            _materialize_rope_and_lens(
                freqs_cos, freqs_sin, position_ids, active_tokens,
                base_rope_cos, base_rope_sin,
                compressed_token_rope_cos, compressed_token_rope_sin,
                c2a_rope_cos, c2a_rope_sin,
                c2a_compressed_lens, capacity,
                c1a_compressed_lens, c1a_capacity,
            )
        if MESH_DIRECT:
            # Unused compatibility views for the non-S8 decoder signature.
            c2a_metadata = pl.create_tensor([33, 2], dtype=pl.INT32)
            c1a_metadata = pl.create_tensor([33, 2], dtype=pl.INT32)
        else:
            c2a_metadata = prepare_score_metadata(token_to_req_indices, c2a_compressed_lens, active_tokens)
            c1a_metadata = prepare_score_metadata(token_to_req_indices, c1a_compressed_lens, active_tokens)
    else:
        materialize_rope_rows(
            freqs_cos[0], freqs_sin[0], position_ids, active_tokens, base_rope_cos, base_rope_sin, False,
            worker_limit=8,
        )
        materialize_rope_rows(
            freqs_cos[1], freqs_sin[1], position_ids, active_tokens,
            compressed_token_rope_cos, compressed_token_rope_sin, False,
            worker_limit=8,
        )
        materialize_rope_rows(
            freqs_cos[1], freqs_sin[1], position_ids, active_tokens, c2a_rope_cos, c2a_rope_sin, True,
            worker_limit=8,
        )
        prepare_compressed_lens(position_ids, c2a_compressed_lens, 1, capacity)
        c2a_metadata = prepare_score_metadata(token_to_req_indices, c2a_compressed_lens, active_tokens)
        c1a_metadata = c2a_metadata
    window_blocks_per_layer = pl.tensor.dim(window_cache_pool, 0) // N_LAYERS
    compressed_blocks_per_source = pl.tensor.dim(compressed_cache_pool, 0) // COMPRESSED_SOURCE_UNITS
    index_blocks_per_source = pl.tensor.dim(index_cache_pool, 0) // COMPRESSED_SOURCE_UNITS
    state_blocks_per_source = pl.tensor.dim(state_cache_pool, 0) // C2A_SOURCE_COUNT
    attention_hidden = pl.create_tensor([tokens, HC_MULT, D], dtype=pl.FP32)
    if not FUSE_TARGET_ENTRY:
        clear_hc_padding(attention_hidden, T)
    attn_partial = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
    moe_hc_mix = pl.create_tensor([6 * T_PAD, HC_MULT], dtype=pl.FP32)
    attn_hc_mix, attention_pre_mix, attn_post_mix, attn_residual_mix, moe_sq = _alloc_hc_mix_views(tokens, attn_sq)
    moe_collapsed = attn_partial
    topk_indices = pl.create_tensor([tokens, INDEX_TOPK], dtype=pl.INT32)
    previous_engram_gate = pl.system.task_invalid()
    previous_mesh_done = pl.system.task_invalid()
    engram_l0_ws = pl.create_tensor([ENGRAM_PREP_WS_BYTES], dtype=pl.UINT8)
    engram_l1_ws = pl.create_tensor([ENGRAM_PREP_WS_BYTES], dtype=pl.UINT8)
    engram_l0_kv = pl.create_tensor([T_PAD, KV_OUT_LOCAL], dtype=pl.BF16)
    engram_l1_kv = pl.create_tensor([T_PAD, KV_OUT_LOCAL], dtype=pl.BF16)
    engram_l0_pub = pl.system.task_invalid()
    engram_l0_scale = pl.slice(engram_wkv_scale, [ENGRAM_K // 32, KV_OUT_LOCAL], [0, 0])
    engram_l1_scale = pl.slice(engram_wkv_scale, [ENGRAM_K // 32, KV_OUT_LOCAL], [ENGRAM_K // 32, 0])
    if FUSE_TARGET_ENTRY:
        payload_buf, scales_buf = mesh_local_buffers(engram_payload, engram_scales)
        kv_buf, kv_sig = mesh_local_buffers(engram_kv_window, engram_signal)
        mesh_buf, mesh_sig = mesh_local_buffers(mesh_window, mesh_signal)
        table_ctx = pld.get_comm_ctx(engram_payload)
        scales_ctx = pld.get_comm_ctx(engram_scales)
        kv_ctx = pld.get_comm_ctx(engram_kv_window)
        kv_sig_ctx = pld.get_comm_ctx(engram_signal)
        mesh_ctx = pld.get_comm_ctx(mesh_window)
        mesh_sig_ctx = pld.get_comm_ctx(mesh_signal)
        fresh_windows = pl.slice(
            window_cache_pool, [window_blocks_per_layer, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES],
            [0, 0, 0, 0],
        )
        # L0 refreshes the scalar cache for all step-entry bindings on all 96 cores.
        with pl.spmd(
            32, name_hint="mega_target_entry_tp8", deps=[draft_ready], sync_start=True, allow_early_resolve=True,
        ):
            mega_target_entry_tp8(
                engram_ids, payload_buf, scales_buf, engram_wkv[0], engram_l0_scale, target_ids, embedding_weight,
                engram_wkv[1], engram_l1_scale, engram_weight[0], source_banks, position_ids, freqs_cos, freqs_sin,
                window_slots, window_indices, kv_buf, kv_sig, mesh_buf, mesh_sig, x_hc, pre_mix, attention_hidden,
                engram_l0_ws, engram_l1_ws, engram_l0_kv, fresh_windows, attn_partial, moe_hc_mix, pair_workspace,
                engram_l1_kv, base_rope_cs,
                table_ctx, scales_ctx, kv_ctx, kv_sig_ctx, mesh_ctx, mesh_sig_ctx, rank,
                pl.cast(ENGRAM_SHARD_ROWS, pl.INT64), active_tokens, pl.cast(VOCAB_PER_TP, pl.INT32),
                capacity, c1a_capacity, pl.cast(0, pl.INT32),
            )
        kv_buf, kv_sig = mesh_local_buffers(engram_kv_window, engram_signal)
        mesh_buf, mesh_sig = mesh_local_buffers(mesh_window, mesh_signal)
        fresh_windows = pl.slice(
            window_cache_pool, [window_blocks_per_layer, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES],
            [window_blocks_per_layer, 0, 0, 0],
        )
        with pl.spmd(32, name_hint="mega_target_entry_tp8", sync_start=True, allow_early_resolve=True):
            mega_target_entry_tp8(
                engram_ids, payload_buf, scales_buf, engram_wkv[0], engram_l0_scale, target_ids, embedding_weight,
                engram_wkv[1], engram_l1_scale, engram_weight[0], source_banks, position_ids, freqs_cos, freqs_sin,
                window_slots, window_indices, kv_buf, kv_sig, mesh_buf, mesh_sig, x_hc, pre_mix, attention_hidden,
                engram_l0_ws, engram_l1_ws, engram_l0_kv, fresh_windows, attn_partial, moe_hc_mix, pair_workspace,
                engram_l1_kv, base_rope_cs,
                table_ctx, scales_ctx, kv_ctx, kv_sig_ctx, mesh_ctx, mesh_sig_ctx, rank,
                pl.cast(ENGRAM_SHARD_ROWS, pl.INT64), active_tokens, pl.cast(VOCAB_PER_TP, pl.INT32),
                capacity, c1a_capacity, pl.cast(1, pl.INT32),
            )
    elif HOIST_ENGRAM_TP8:
        # Hoist L1 lookup+proj+publish into Pre-L0 (overlapped with idle Pre-L0 AICs and AIV embedding/metadata),
        # and hoist L14 lookup right after L1 lookup (overlapped with L1 engram_proj_aic).
        engram_l0_lookup = engram_prefetch_lookup(
            engram_ids, engram_payload, engram_scales, engram_kv_window, engram_signal,
            engram_l0_ws, 0, ENGRAM_SHARD_ROWS, tokens, rank, pl.system.task_invalid(),
        )
        engram_l0_pub = engram_prefetch_proj_pub_into(
            engram_l0_ws, attn_partial, engram_payload, engram_scales,
            engram_wkv[0], engram_l0_scale, engram_kv_window, engram_signal,
            engram_l0_kv, 0, ENGRAM_SHARD_ROWS, tokens, rank, pl.system.task_invalid(),
        )
        _engram_l1_lookup = engram_prefetch_lookup(
            engram_ids, engram_payload, engram_scales, engram_kv_window, engram_signal,
            engram_l1_ws, 1, ENGRAM_SHARD_ROWS, tokens, rank, engram_l0_lookup,
        )
    if MESH_DIRECT:
        layer_scratch = pl.create_tensor([LAYER_SCRATCH_BYTES], dtype=pl.UINT8)
    if TARGET_PER_LAYER:
        for layer in pl.unroll(2, 20, 6):
            with pl.scope():
                full_source_id = (layer - 2) // 6
                full_compressed_cache = pl.slice(compressed_cache_pool, [compressed_blocks_per_source, C2A_STORAGE_ROWS, 1, COMPRESSED_CACHE_BYTES], [full_source_id * compressed_blocks_per_source, 0, 0, 0])
                full_index_cache = pl.slice(index_cache_pool, [index_blocks_per_source, C2A_STORAGE_ROWS, 1, INDEX_DIM // 2], [full_source_id * index_blocks_per_source, 0, 0, 0])
                full_index_cache_scale = pl.slice(index_cache_scale_pool, [index_blocks_per_source, C2A_STORAGE_ROWS, 1, INDEX_DIM // INDEX_CACHE_GROUP], [full_source_id * index_blocks_per_source, 0, 0, 0])
                full_state_cache = pl.slice(state_cache_pool, [state_blocks_per_source, STATE_CAPACITY, STATE_WIDTH], [full_source_id * state_blocks_per_source, 0, 0])
                c2a_windows = pl.slice(
                    window_cache_pool, [window_blocks_per_layer * 6, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES],
                    [layer * window_blocks_per_layer, 0, 0, 0],
                )
                c2a_win_ctx = pld.get_comm_ctx(mesh_window)
                c2a_sig_ctx = pld.get_comm_ctx(mesh_signal)
                c2a_window, c2a_signal = mesh_local_buffers(mesh_window, mesh_signal)
                c2a_epoch = pl.cast(2 * layer + 1, pl.INT32)
                block_kv, block_kv_sig = mesh_local_buffers(engram_kv_window, engram_signal)
                block_kv_ctx = pld.get_comm_ctx(engram_kv_window)
                block_sig_ctx = pld.get_comm_ctx(engram_signal)
                c2a_source_id = pl.cast(full_source_id, pl.INT32)
                c2a_capacity = pl.tensor.dim(c2a_index_block_table, 1) * pl.tensor.dim(full_index_cache, 1)
                c2a_score_width = (c2a_capacity + 255) // 256 * 256
                c2a_scores = pl.create_tensor([tokens, c2a_score_width], dtype=pl.UINT16)
                with pl.spmd(32, name_hint="source_c2a", sync_start=True, allow_early_resolve=True):
                    source_c2a(
                        source_banks, token_rope_cs, window_slots, token_to_req_indices,
                        c2a_index_block_table, window_indices,
                        c2a_compressed_slots, query_start_loc, position_ids, state_block_table,
                        engram_weight[1], engram_l1_kv, block_kv, block_kv_sig, full_state_cache,
                        attention_hidden, c2a_windows, c2a_window, c2a_signal, attn_partial,
                        x_hc, moe_hc_mix, pre_mix, pair_workspace, full_compressed_cache,
                        full_index_cache, full_index_cache_scale,
                        topk_indices, layer_scratch, c2a_scores,
                        c2a_win_ctx, c2a_sig_ctx, rank, c2a_epoch, c2a_source_id, active_tokens,
                        WEIGHT_BANK_SIZE, block_kv_ctx, block_sig_ctx,
                    )
                _schedule_reuse_layers(
                    layer, 6, source_banks, attn_norm_weight, hc_attn_fn, hc_attn_scale, hc_attn_base,
                    compressor_norm_weight, q_norm_weight, kv_norm_weight, attn_sink,
                    token_rope_cs, window_slots, window_indices, topk_indices, compressed_cache_pool,
                    target_hidden, attention_hidden, moe_hc_mix,
                    c2a_windows, mesh_window, mesh_signal, x_hc, attn_partial, pre_mix,
                    pair_workspace, layer_scratch, c2a_win_ctx, c2a_sig_ctx, rank,
                )
        return x_hc, pre_mix, token_rope_cos, token_rope_sin, attention_hidden, attn_partial, moe_hc_mix, c1a_metadata

    for layer in pl.range(ENCODER_BEGIN, 20):
        if layer == ENGRAM_LAYERS[0] or layer == ENGRAM_LAYERS[1]:
            with pl.scope():
                if HOIST_ENGRAM_TP8:
                    if layer == ENGRAM_LAYERS[0] and not FUSE_TARGET_ENTRY:
                        # Keep the L14 projection independent of the L1 gate. Its own
                        # gate publishes the result after the previous mesh has arrived.
                        mega_engram_proj_aic_tp8(
                            engram_l1_ws, engram_wkv[1], engram_l1_scale, attn_partial, engram_l1_kv,
                        )
                        previous_engram_gate = engram_apply_mesh_gate(
                            engram_payload, engram_scales, engram_weight[0], engram_l0_kv,
                            engram_kv_window, engram_signal, x_hc, 0, ENGRAM_SHARD_ROWS, tokens, rank,
                            engram_l0_pub, attention_hidden, attn_partial, moe_hc_mix,
                            mesh_window, mesh_signal, pl.cast(3 + 2 * (layer - 1), pl.INT32),
                            fuse_publish=True,
                        )
                    else:
                        previous_engram_gate = engram_apply_mesh_gate(
                            engram_payload, engram_scales, engram_weight[1], engram_l1_kv,
                            engram_kv_window, engram_signal, x_hc, 1, ENGRAM_SHARD_ROWS, tokens, rank,
                            engram_l0_pub, attention_hidden, attn_partial, moe_hc_mix,
                            mesh_window, mesh_signal, pl.cast(3 + 2 * (layer - 1), pl.INT32),
                            fuse_publish=True,
                        )
                elif FUSE_ENGRAM_TP8:
                    engram_slot = layer // 14
                    layer_engram_scale = pl.slice(engram_wkv_scale, [ENGRAM_K // 32, KV_OUT_LOCAL], [engram_slot * (ENGRAM_K // 32), 0])
                    previous_engram_gate = engram_fused_tp8(
                        engram_ids, engram_payload, engram_scales, engram_slot, ENGRAM_SHARD_ROWS,
                        engram_wkv[engram_slot], layer_engram_scale, engram_weight[engram_slot],
                        x_hc, x_hc, engram_kv_window, engram_signal, rank,
                        previous_engram_gate, previous_mesh_done,
                    )
                else:
                    engram_slot = layer // 14
                    layer_engram_scale = pl.slice(engram_wkv_scale, [ENGRAM_K // 32, KV_OUT_LOCAL], [engram_slot * (ENGRAM_K // 32), 0])
                    previous_engram_gate = engram(
                        engram_ids, engram_payload, engram_scales, engram_slot, ENGRAM_SHARD_ROWS,
                        engram_wkv[engram_slot], layer_engram_scale, engram_weight[engram_slot],
                        x_hc, x_hc, engram_kv_window, engram_signal, rank,
                        previous_engram_gate, previous_mesh_done, mask_zero_rows=False,
                    )
        with pl.scope():
            weight_layer = layer % WEIGHT_BANK_SIZE
            layer_window_cache = pl.slice(window_cache_pool, [window_blocks_per_layer, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], [layer * window_blocks_per_layer, 0, 0, 0])
            (
                layer_hc_fn, layer_hc_scale, layer_hc_base, layer_norm_weight,
                layer_wq_a, layer_wq_a_scale, layer_q_norm, layer_wq_b, layer_wq_b_scale,
                layer_wkv, layer_wkv_scale, layer_kv_norm, layer_sink,
                layer_wo_a, layer_wo_a_scale, layer_wo_b, layer_wo_b_scale,
            ) = _slice_attn_weights(
                weight_layer, hc_attn_fn, hc_attn_scale, hc_attn_base, attn_norm_weight,
                wq_a, wq_a_scale, q_norm_weight, wq_b, wq_b_scale, wkv, wkv_scale, kv_norm_weight, attn_sink,
                wo_a, wo_a_scale, wo_b, wo_b_scale,
            )
            if not FUSE_TARGET_ENTRY and layer < 2:
                decode_swa(
                    x_hc, pre_mix,
                    layer_hc_fn, layer_hc_scale, layer_hc_base,
                    layer_norm_weight,
                    layer_wq_a, layer_wq_a_scale,
                    layer_q_norm,
                    layer_wq_b, layer_wq_b_scale,
                    layer_wkv, layer_wkv_scale,
                    layer_kv_norm,
                    layer_sink,
                    layer_wo_a, layer_wo_a_scale,
                    layer_wo_b, layer_wo_b_scale,
                    base_rope_cos, base_rope_sin,
                    window_slots, window_indices,
                    layer_window_cache,
                    attention_hidden, attention_pre_mix, active_tokens,
                    mesh_window, mesh_signal, rank, 2 + 2 * layer,
                    attn_collapsed, attn_sq, False, moe_collapsed, moe_sq,
                    skip_mesh=FUSE_ATTN_MESH_MOE, out_partial=attn_partial,
                    out_post_mix=attn_post_mix, out_residual_mix=attn_residual_mix,
                    fuse_swa=FUSE_MOE_MESH_REUSE_ATTN, attn_hc_mix=attn_hc_mix,
                )
            elif (layer - 2) % 6 == 0:
                full_source_id = (layer - 2) // 6
                full_compressed_cache = pl.slice(compressed_cache_pool, [compressed_blocks_per_source, C2A_STORAGE_ROWS, 1, COMPRESSED_CACHE_BYTES], [full_source_id * compressed_blocks_per_source, 0, 0, 0])
                full_index_cache = pl.slice(index_cache_pool, [index_blocks_per_source, C2A_STORAGE_ROWS, 1, INDEX_DIM // 2], [full_source_id * index_blocks_per_source, 0, 0, 0])
                full_index_cache_scale = pl.slice(index_cache_scale_pool, [index_blocks_per_source, C2A_STORAGE_ROWS, 1, INDEX_DIM // INDEX_CACHE_GROUP], [full_source_id * index_blocks_per_source, 0, 0, 0])
                full_state_cache = pl.slice(state_cache_pool, [state_blocks_per_source, STATE_CAPACITY, STATE_WIDTH], [full_source_id * state_blocks_per_source, 0, 0])
                c2a_windows = pl.slice(
                    window_cache_pool, [window_blocks_per_layer * 6, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES],
                    [layer * window_blocks_per_layer, 0, 0, 0],
                )
                if MESH_DIRECT:
                    c2a_win_ctx = pld.get_comm_ctx(mesh_window)
                    c2a_sig_ctx = pld.get_comm_ctx(mesh_signal)
                    c2a_window, c2a_signal = mesh_local_buffers(mesh_window, mesh_signal)
                    c2a_epoch = pl.cast(2 * layer + 1, pl.INT32)
                if MESH_DIRECT:
                    c2a_source_id = pl.cast(full_source_id, pl.INT32)
                    c2a_do_mesh = pl.cast(layer != ENGRAM_LAYERS[1], pl.INT32)
                    c2a_sine_row = pl.cast(DECODE_INPUT_MAX_TOKENS, pl.INT32)
                    c2a_iq = pl.create_tensor([tokens, INDEX_H * INDEX_DIM // 2], dtype=pl.UINT8)
                    c2a_iscale = pl.create_tensor([tokens, INDEX_H * (INDEX_DIM // INDEX_CACHE_GROUP)], dtype=pl.FP8E8M0)
                    c2a_iw = pl.create_tensor([tokens, INDEX_H], dtype=pl.BF16)
                    c2a_scratch = pl.create_tensor([SOURCE_WORKSPACE_BYTES], dtype=pl.UINT8)
                    c2a_capacity = pl.tensor.dim(c2a_index_block_table, 1) * pl.tensor.dim(full_index_cache, 1)
                    c2a_score_width = (c2a_capacity + 255) // 256 * 256
                    c2a_scores = pl.create_tensor([tokens, c2a_score_width], dtype=pl.UINT16)
                    with pl.spmd(32, name_hint="source_c2a", sync_start=True, allow_early_resolve=True):
                        _source_c2a(
                            source_banks, token_rope_cs, window_slots,
                            token_to_req_indices, c2a_compressed_lens, c2a_index_block_table, attention_hidden,
                            pre_mix, c2a_rope_cos, c2a_rope_sin, c2a_compressed_slots,
                            query_start_loc, position_ids, state_block_table,
                            layer_window_cache, c2a_window, c2a_signal, attn_partial, x_hc, moe_hc_mix,
                            full_compressed_cache, full_state_cache, full_index_cache, full_index_cache_scale,
                            topk_indices, c2a_iq, c2a_iscale, c2a_iw, c2a_scratch, c2a_scores,
                            c2a_win_ctx, c2a_sig_ctx, rank, c2a_epoch, c2a_source_id, active_tokens,
                            c2a_do_mesh, c2a_sine_row,
                        )
                else:
                    full_index_wq_b_scale: pl.Tensor[[Q_LORA // MX_GROUP, INDEX_H * INDEX_DIM], pl.FP8E8M0, pl.MX_B_NN] = pl.slice(index_wq_b_scale, [Q_LORA // MX_GROUP, INDEX_H * INDEX_DIM], [(layer - 2) // 6 * (Q_LORA // MX_GROUP), 0])
                    full_c2a_compressor_wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ] = c2a_compressor_wkv[full_source_id]
                    full_c2a_compressor_wgate: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ] = c2a_compressor_wgate[full_source_id]
                    full_compressor_norm: pl.Tensor[[HEAD_DIM], pl.BF16] = pl.slice(compressor_norm_weight, [HEAD_DIM], [full_source_id * HEAD_DIM])
                    full_index_wk: pl.Tensor[[HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ] = index_wk[full_source_id]
                    full_index_norm: pl.Tensor[[INDEX_DIM], pl.BF16] = pl.slice(index_norm_weight, [INDEX_DIM], [full_source_id * INDEX_DIM])
                    full_index_wq_b: pl.Tensor[[Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN] = index_wq_b[full_source_id]
                    full_index_weights_proj: pl.Tensor[[D, INDEX_H], pl.BF16, pl.NZ] = index_weights_proj[full_source_id]
                    if layer == ENGRAM_LAYERS[1]:
                        decode_c2a_full(
                            x_hc, pre_mix, layer_hc_fn, layer_hc_scale, layer_hc_base, layer_norm_weight,
                            layer_wq_a, layer_wq_a_scale, layer_q_norm, layer_wq_b, layer_wq_b_scale,
                            layer_wkv, layer_wkv_scale, layer_kv_norm, layer_sink,
                            layer_wo_a, layer_wo_a_scale, layer_wo_b, layer_wo_b_scale,
                            compressed_token_rope_cos, compressed_token_rope_sin, window_slots, window_indices,
                            layer_window_cache, full_compressed_cache, token_to_req_indices, c2a_compressed_lens,
                            full_index_cache, full_index_cache_scale, c2a_index_block_table, position_ids,
                            c2a_rope_cos, c2a_rope_sin, full_c2a_compressor_wkv, full_c2a_compressor_wgate,
                            query_start_loc, state_block_table, full_state_cache, full_compressor_norm,
                            c2a_compressed_slots, full_index_wk, full_index_norm,
                            full_index_wq_b, full_index_wq_b_scale, full_index_weights_proj, topk_indices,
                            attention_hidden, attention_pre_mix, active_tokens, mesh_window, mesh_signal, rank,
                            2 + 2 * layer, attn_collapsed, attn_sq, False, moe_collapsed, moe_sq,
                            skip_mesh=FUSE_ATTN_MESH_MOE, out_partial=attn_partial,
                            out_post_mix=attn_post_mix, out_residual_mix=attn_residual_mix,
                            fuse_source=FUSE_SOURCE_FULL, fuse_moe_mesh=False,
                            moe_hc_mix=moe_hc_mix, attn_hc_mix=attn_hc_mix,
                            precomputed_metadata=c2a_metadata, has_precomputed_metadata=True, rope_cs=token_rope_cs,
                        )
                    else:
                        decode_c2a_full(
                            x_hc, pre_mix, layer_hc_fn, layer_hc_scale, layer_hc_base, layer_norm_weight,
                            layer_wq_a, layer_wq_a_scale, layer_q_norm, layer_wq_b, layer_wq_b_scale,
                            layer_wkv, layer_wkv_scale, layer_kv_norm, layer_sink,
                            layer_wo_a, layer_wo_a_scale, layer_wo_b, layer_wo_b_scale,
                            compressed_token_rope_cos, compressed_token_rope_sin, window_slots, window_indices,
                            layer_window_cache, full_compressed_cache, token_to_req_indices, c2a_compressed_lens,
                            full_index_cache, full_index_cache_scale, c2a_index_block_table, position_ids,
                            c2a_rope_cos, c2a_rope_sin, full_c2a_compressor_wkv, full_c2a_compressor_wgate,
                            query_start_loc, state_block_table, full_state_cache, full_compressor_norm,
                            c2a_compressed_slots, full_index_wk, full_index_norm,
                            full_index_wq_b, full_index_wq_b_scale, full_index_weights_proj, topk_indices,
                            attention_hidden, attention_pre_mix, active_tokens, mesh_window, mesh_signal, rank,
                            2 + 2 * layer, attn_collapsed, attn_sq, True, moe_collapsed, moe_sq,
                            skip_mesh=FUSE_ATTN_MESH_MOE, out_partial=attn_partial,
                            out_post_mix=attn_post_mix, out_residual_mix=attn_residual_mix,
                            fuse_source=FUSE_SOURCE_FULL, fuse_moe_mesh=FUSE_SOURCE_FULL,
                            moe_hc_mix=moe_hc_mix, attn_hc_mix=attn_hc_mix,
                            precomputed_metadata=c2a_metadata, has_precomputed_metadata=True, rope_cs=token_rope_cs,
                        )
                if MESH_DIRECT:
                    _schedule_reuse_layers(
                        layer, 6, source_banks, attn_norm_weight, hc_attn_fn, hc_attn_scale, hc_attn_base,
                        compressor_norm_weight, q_norm_weight, kv_norm_weight, attn_sink,
                        token_rope_cs, window_slots, window_indices, topk_indices, compressed_cache_pool,
                        target_hidden, attention_hidden, moe_hc_mix,
                        c2a_windows, mesh_window, mesh_signal, x_hc, attn_partial, pre_mix,
                        pair_workspace, layer_scratch, c2a_win_ctx, c2a_sig_ctx, rank,
                    )
            elif not MESH_DIRECT:
                reuse_source_id = (layer - 2) // 6
                reuse_compressed_cache = pl.slice(compressed_cache_pool, [compressed_blocks_per_source, C2A_STORAGE_ROWS, 1, COMPRESSED_CACHE_BYTES], [reuse_source_id * compressed_blocks_per_source, 0, 0, 0])
                decode_c2a_reuse(
                    x_hc, pre_mix,
                    layer_hc_fn, layer_hc_scale, layer_hc_base,
                    layer_norm_weight,
                    layer_wq_a, layer_wq_a_scale,
                    layer_q_norm,
                    layer_wq_b, layer_wq_b_scale,
                    layer_wkv, layer_wkv_scale,
                    layer_kv_norm,
                    layer_sink,
                    layer_wo_a, layer_wo_a_scale,
                    layer_wo_b, layer_wo_b_scale,
                    compressed_token_rope_cos, compressed_token_rope_sin,
                    window_slots, window_indices,
                    layer_window_cache,
                    reuse_compressed_cache,
                    topk_indices,
                    attention_hidden, attention_pre_mix, active_tokens,
                    mesh_window, mesh_signal, rank, 2 + 2 * layer,
                    attn_collapsed, attn_sq, True, moe_collapsed, moe_sq,
                    skip_mesh=FUSE_ATTN_MESH_MOE, out_partial=attn_partial,
                    out_post_mix=attn_post_mix, out_residual_mix=attn_residual_mix,
                    fuse_moe_mesh=FUSE_MOE_MESH_REUSE_ATTN, moe_hc_mix=moe_hc_mix, attn_hc_mix=attn_hc_mix,
                )
            (
                ffn_hc_fn, ffn_hc_scale, ffn_hc_base, layer_ffn_norm, ffn_gate_weight, ffn_correction_bias,
                ffn_routed_w13, ffn_routed_w13_scale, ffn_routed_w2, ffn_routed_w2_scale,
                ffn_shared_w1, ffn_shared_w1_scale, ffn_shared_w2, ffn_shared_w2_scale,
                ffn_shared_w3, ffn_shared_w3_scale,
            ) = _slice_ffn_weights(
                weight_layer, hc_ffn_fn, hc_ffn_scale, hc_ffn_base, ffn_norm_weight,
                gate_weight, correction_bias, routed_w13, routed_w13_scale, routed_w2, routed_w2_scale,
                shared_w1, shared_w1_scale, shared_w2, shared_w2_scale, shared_w3, shared_w3_scale,
            )
            next_is_fused_reuse = FUSE_MOE_MESH_REUSE_ATTN and 2 <= layer and layer < 19 and (layer - 2) % 6 < 5
            next_is_fused_source = FUSE_SOURCE_FULL and (layer == 1 or layer == 7 or layer == 19)
            next_is_fused_engram = FUSE_ENGRAM_MESH_TP8 and (layer == 0 or layer == 13)
            next_owns_mesh = next_is_fused_reuse or next_is_fused_source or next_is_fused_engram
            previous_mesh_done = moe_tp(
                attention_hidden, attention_pre_mix,
                ffn_hc_fn, ffn_hc_scale, ffn_hc_base,
                layer_ffn_norm,
                ffn_gate_weight, ffn_correction_bias,
                ffn_routed_w13, ffn_routed_w13_scale,
                ffn_routed_w2, ffn_routed_w2_scale,
                ffn_shared_w1, ffn_shared_w1_scale,
                ffn_shared_w2, ffn_shared_w2_scale,
                ffn_shared_w3, ffn_shared_w3_scale,
                pre_mix, x_hc,
                mesh_window, mesh_signal,
                rank, 3 + 2 * layer, active_tokens, N_EXPERTS, TOPK, T, TARGET_ROUTE_SLOTS,
                moe_collapsed, moe_sq, attn_collapsed, attn_sq,
                layer + 1 != ENGRAM_LAYERS[0] and layer + 1 != ENGRAM_LAYERS[1], active_only=True,
                fuse_attn_mesh=FUSE_ATTN_MESH_MOE, x_hc_in=x_hc, attn_partial=attn_partial,
                attn_post_mix=attn_post_mix, attn_residual_mix=attn_residual_mix,
                moe_hc_mix=moe_hc_mix, skip_moe_mesh=next_owns_mesh,
                projected=FUSE_TARGET_ENTRY or (MESH_DIRECT and layer >= 2), pair_workspace=pair_workspace,
            )
    return x_hc, pre_mix, token_rope_cos, token_rope_sin, attention_hidden, attn_partial, moe_hc_mix, c1a_metadata


@pl.jit.inline(auto_scope=False)
def decode_decoder(
    attn_collapsed: pl.Tensor, attn_sq: pl.Tensor,
    x_hc: pl.InOut[pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32]],
    pre_mix: pl.InOut[pl.Tensor[[T_DYN, HC_MULT], pl.FP32]],
    dspark_target_hidden: pl.Out[pl.Tensor[[T_DYN, DSPARK_MAIN_IN], pl.BF16]],
    hc_attn_fn: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[WEIGHT_BANK_SIZE * 3], pl.FP32],
    hc_attn_base: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * D], pl.BF16],
    wq_a: pl.Tensor[[WEIGHT_BANK_SIZE, D, Q_LORA], pl.FP8E4M3FN],
    q_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[WEIGHT_BANK_SIZE, Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN],
    wkv: pl.Tensor[[WEIGHT_BANK_SIZE, D, HEAD_DIM], pl.FP8E4M3FN],
    kv_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[WEIGHT_BANK_SIZE, LOCAL_O_GROUPS * O_GROUP_IN, O_LORA], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[WEIGHT_BANK_SIZE, LOCAL_O_GROUPS * O_GROUP_IN // 32, O_LORA], pl.FP8E8M0],
    wo_b: pl.Tensor[[WEIGHT_BANK_SIZE, LOCAL_O_WIDTH, D], pl.FP8E4M3FN],
    token_rope_cos: pl.Tensor[[DECODE_INPUT_MAX_TOKENS, ROPE_DIM // 2], pl.FP32],
    token_rope_sin: pl.Tensor[[DECODE_INPUT_MAX_TOKENS, ROPE_DIM // 2], pl.FP32],
    window_slots: pl.Tensor[[T_DYN], pl.INT64],
    window_indices: pl.Tensor[[T_DYN, BLOCK_SIZE], pl.INT32],
    window_cache_pool: pl.InOut[pl.Tensor[[FWD_ORI_BLOCKS_DYN, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    compressed_cache_pool: pl.InOut[pl.Tensor[[FWD_CMP_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, COMPRESSED_CACHE_BYTES], pl.UINT8]],
    token_to_req_indices: pl.Tensor[[T_DYN], pl.INT32],
    position_ids: pl.Tensor[[T_DYN], pl.INT32],
    index_cache_pool: pl.InOut[pl.Tensor[[FWD_INDEX_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // 2], pl.UINT8]],
    index_cache_scale_pool: pl.InOut[
        pl.Tensor[[FWD_INDEX_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // INDEX_CACHE_GROUP], pl.FP8E8M0]
    ],
    c1a_index_block_table: pl.Tensor[[B_DYN, FWD_C1A_TABLE_DYN], pl.INT32],
    c2a_compressor_wkv: pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16, pl.NZ],
    c2a_compressor_wgate: pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16, pl.NZ],
    c1a_compressor_wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    query_start_loc: pl.Tensor[[Q_START_DYN], pl.INT32],
    state_block_table: pl.Tensor[[B_DYN, 1], pl.INT32],
    state_cache_pool: pl.InOut[pl.Tensor[[FWD_STATE_BLOCKS_DYN, STATE_CAPACITY, STATE_WIDTH], pl.FP32]],
    compressor_norm_weight: pl.Tensor[[COMPRESSOR_NORM_ROWS * HEAD_DIM], pl.BF16],
    c1a_compressed_slots: pl.Tensor[[T_DYN], pl.INT64],
    index_wk: pl.Tensor[[INDEX_SOURCE_COUNT, HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ],
    index_norm_weight: pl.Tensor[[INDEX_SOURCE_COUNT * INDEX_DIM], pl.BF16],
    index_wq_b: pl.Tensor[[INDEX_SOURCE_COUNT, Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN],
    index_weights_proj: pl.Tensor[[INDEX_SOURCE_COUNT, D, INDEX_H], pl.BF16, pl.NZ],
    hc_ffn_fn: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[WEIGHT_BANK_SIZE * 3], pl.FP32],
    hc_ffn_base: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC], pl.FP32],
    ffn_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * D], pl.BF16],
    gate_weight: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, D], pl.BF16],
    correction_bias: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS], pl.FP32],
    routed_w13: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, ROUTED_W13_PANELS, 2, D // 2, ROUTED_W13_PANEL_BYTES], pl.UINT8],
    routed_w2: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, ROUTED_W2_PANELS, W2_K, ROUTED_W2_PANEL_BYTES], pl.UINT8],
    shared_w1: pl.Tensor[[WEIGHT_BANK_SIZE, D, MOE_INTER], pl.FP8E4M3FN],
    shared_w2: pl.Tensor[[WEIGHT_BANK_SIZE, W2_K, D], pl.FP8E4M3FN],
    shared_w3: pl.Tensor[[WEIGHT_BANK_SIZE, D, MOE_INTER], pl.FP8E4M3FN],
    mesh_window: pld.DistributedTensor,
    mesh_signal: pld.DistributedTensor,
    active_tokens: pl.Scalar[pl.INT32],
    rank: pl.Scalar[pl.INT32],
    wq_a_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), Q_LORA], pl.FP8E8M0],
    wq_b_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (Q_LORA // MX_GROUP), LOCAL_H * HEAD_DIM], pl.FP8E8M0],
    wkv_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), HEAD_DIM], pl.FP8E8M0],
    wo_b_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (LOCAL_O_WIDTH // MX_GROUP), D], pl.FP8E8M0],
    index_wq_b_scale: pl.Tensor[[INDEX_SOURCE_COUNT * (Q_LORA // MX_GROUP), INDEX_H * INDEX_DIM], pl.FP8E8M0],
    routed_w13_scale: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, (D // MX_GROUP) * (2 * W2_K)], pl.FP8E8M0],
    routed_w2_scale: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, (W2_K // MX_GROUP) * D], pl.FP8E8M0],
    shared_w1_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0],
    shared_w2_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (W2_K // MX_GROUP), D], pl.FP8E8M0],
    shared_w3_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0],
    prev_attention_hidden: pl.Tensor = None,
    prev_attn_partial: pl.Tensor = None,
    prev_moe_hc_mix: pl.Tensor = None,
    precomputed_c1a_lens: pl.Tensor = None,
    has_precomputed_c1a_lens: pl.constexpr = False,
    precomputed_c1a_metadata: pl.Tensor = None,
    has_precomputed_c1a_metadata: pl.constexpr = False,
    defer_final_mesh: pl.constexpr = False,
    token_rope_cs: pl.Tensor[[PROFILE_ROWS, ROPE_DIM // 2], pl.FP32] = None,
    pair_workspace: pl.Tensor = None,
    source_banks: pl.Tensor = None,
):
    x_hc.bind_dynamic(0, T_DYN)
    pre_mix.bind_dynamic(0, T_DYN)
    dspark_target_hidden.bind_dynamic(0, T_DYN)
    window_cache_pool.bind_dynamic(0, FWD_ORI_BLOCKS_DYN)
    compressed_cache_pool.bind_dynamic(0, FWD_CMP_BLOCKS_DYN)
    index_cache_pool.bind_dynamic(0, FWD_INDEX_BLOCKS_DYN)
    index_cache_scale_pool.bind_dynamic(0, FWD_INDEX_BLOCKS_DYN)
    c1a_compressed_slots.bind_dynamic(0, T_DYN)
    c1a_index_block_table.bind_dynamic(0, B_DYN)
    c1a_index_block_table.bind_dynamic(1, FWD_C1A_TABLE_DYN)
    state_cache_pool.bind_dynamic(0, FWD_STATE_BLOCKS_DYN)
    tokens = pl.tensor.dim(x_hc, 0)
    position_ids.bind_dynamic(0, T_DYN)
    compressed_token_rope_cos = pl.slice(token_rope_cos, [tokens, ROPE_DIM // 2], [0, 0])
    compressed_token_rope_sin = pl.slice(token_rope_sin, [tokens, ROPE_DIM // 2], [0, 0])
    if has_precomputed_c1a_lens:
        c1a_compressed_lens = precomputed_c1a_lens
    else:
        c1a_compressed_lens = pl.create_tensor([tokens], dtype=pl.INT32)
        capacity = pl.tensor.dim(c1a_index_block_table, 1) * C1A_STORAGE_ROWS
        prepare_compressed_lens(position_ids, c1a_compressed_lens, 0, capacity)
    window_blocks_per_layer = pl.tensor.dim(window_cache_pool, 0) // N_LAYERS
    compressed_blocks_per_source = pl.tensor.dim(compressed_cache_pool, 0) // COMPRESSED_SOURCE_UNITS
    index_blocks_per_source = pl.tensor.dim(index_cache_pool, 0) // COMPRESSED_SOURCE_UNITS
    if FUSE_SOURCE_FULL:
        attention_hidden = prev_attention_hidden
        attn_partial = prev_attn_partial
    else:
        attention_hidden = pl.create_tensor([tokens, HC_MULT, D], dtype=pl.FP32)
        clear_hc_padding(attention_hidden, T)
        attn_partial = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
    if FUSE_ATTN_MESH_MOE and FUSE_SOURCE_FULL:
        moe_hc_mix = prev_moe_hc_mix
    else:
        moe_hc_mix = pl.create_tensor([6 * T_PAD, HC_MULT], dtype=pl.FP32)
    attn_hc_mix, attention_pre_mix, attn_post_mix, attn_residual_mix, moe_sq = _alloc_hc_mix_views(tokens, attn_sq)
    moe_collapsed = attn_partial
    topk_indices = pl.create_tensor([tokens, INDEX_TOPK], dtype=pl.INT32)
    pool_blocks_raw = pl.tensor.dim(c1a_index_block_table, 1) * (BLOCK_SIZE // CANDIDATE_BLOCK_SIZE)
    pool_block_capacity = pl.min(CANDIDATE_TOPK_BLOCKS, pl.max(32, (pool_blocks_raw + 31) // 32 * 32))
    if MESH_DIRECT:
        # One bit of membership per eight keys, stored as an aligned word.
        # Scanning the mask in increasing order yields the sorted L20 pool.
        score_width = (pl.tensor.dim(c1a_index_block_table, 1) * 128 + 255) // 256 * 256
        pool_mask = pl.create_tensor([tokens, score_width // CANDIDATE_BLOCK_SIZE], dtype=pl.INT32)
    else:
        pool_block_ids = pl.create_tensor([tokens, pool_block_capacity], dtype=pl.INT32)
        pool_block_counts = pl.create_tensor([tokens], dtype=pl.INT32)
        pool_runs = pl.create_tensor([5, tokens + 1], dtype=pl.INT32)
    pool_width = pool_block_capacity * CANDIDATE_BLOCK_SIZE
    pool_dense_width = pl.min(pool_width, pl.tensor.dim(c1a_index_block_table, 1) * 128)
    x_hc_view = pl.slice(x_hc, [tokens, HC_MULT, D], [0, 0, 0])
    if FUSE_MOE_MESH_REUSE_ATTN and not MESH_DIRECT:
        x_hc_cap0 = pl.create_tensor([tokens, HC_MULT, D], dtype=pl.FP32)
        x_hc_cap1 = pl.create_tensor([tokens, HC_MULT, D], dtype=pl.FP32)
        x_hc_cap2 = pl.create_tensor([tokens, HC_MULT, D], dtype=pl.FP32)
    else:
        x_hc_cap0 = x_hc_view
        x_hc_cap1 = x_hc_view
        x_hc_cap2 = x_hc_view
    if MESH_DIRECT:
        layer_scratch = pl.create_tensor([LAYER_SCRATCH_BYTES], dtype=pl.UINT8)
    if TARGET_PER_LAYER:
        for layer in pl.unroll(20, 40, 4):
            with pl.scope():
                layer_source_id = 3
                layer_compressed_cache_units = pl.slice(compressed_cache_pool, [2 * compressed_blocks_per_source, COMPRESSED_POOL_UNIT_ROWS, 1, COMPRESSED_CACHE_BYTES], [layer_source_id * compressed_blocks_per_source, 0, 0, 0])
                layer_compressed_cache = pl.reshape(layer_compressed_cache_units, [compressed_blocks_per_source, C1A_STORAGE_ROWS, 1, COMPRESSED_CACHE_BYTES])
                if layer == 20:
                    full_index_source_id = 3
                    full_index_cache_units = pl.slice(index_cache_pool, [2 * index_blocks_per_source, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // 2], [full_index_source_id * index_blocks_per_source, 0, 0, 0])
                    full_index_cache = pl.reshape(full_index_cache_units, [index_blocks_per_source, C1A_STORAGE_ROWS, 1, INDEX_DIM // 2])
                    full_index_cache_scale_units = pl.slice(index_cache_scale_pool, [2 * index_blocks_per_source, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // INDEX_CACHE_GROUP], [full_index_source_id * index_blocks_per_source, 0, 0, 0])
                    full_index_cache_scale = pl.reshape(full_index_cache_scale_units, [index_blocks_per_source, C1A_STORAGE_ROWS, 1, INDEX_DIM // INDEX_CACHE_GROUP])
                    c1a_windows = pl.slice(
                        window_cache_pool, [window_blocks_per_layer * 4, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES],
                        [layer * window_blocks_per_layer, 0, 0, 0],
                    )
                    c1a_win_ctx = pld.get_comm_ctx(mesh_window)
                    c1a_sig_ctx = pld.get_comm_ctx(mesh_signal)
                    c1a_window, c1a_signal = mesh_local_buffers(mesh_window, mesh_signal)
                    c1a_epoch = pl.cast(2 * layer + 1, pl.INT32)
                    c1a_source_id = pl.cast(full_index_source_id, pl.INT32)
                    c1a_capacity = pl.tensor.dim(c1a_index_block_table, 1) * pl.tensor.dim(full_index_cache, 1)
                    c1a_score_width = (c1a_capacity + 255) // 256 * 256
                    c1a_scores = pl.create_tensor([tokens, c1a_score_width], dtype=pl.UINT16)
                    c1a_block_width = c1a_score_width // CANDIDATE_BLOCK_SIZE
                    c1a_block_scores = pl.create_tensor([tokens, c1a_block_width], dtype=pl.UINT16)
                    with pl.spmd(32, name_hint="source_c1a", sync_start=True, allow_early_resolve=True):
                        source_c1a(
                            source_banks, token_rope_cs, window_slots, token_to_req_indices,
                            c1a_index_block_table, window_indices,
                            c1a_compressed_slots,
                            attention_hidden, c1a_windows, c1a_window, c1a_signal, attn_partial,
                            x_hc_view, moe_hc_mix, pre_mix, pair_workspace, layer_compressed_cache,
                            full_index_cache, full_index_cache_scale,
                            topk_indices, layer_scratch, c1a_scores, c1a_block_scores, pool_mask,
                            c1a_win_ctx, c1a_sig_ctx, rank, c1a_epoch, c1a_source_id, active_tokens,
                            WEIGHT_BANK_SIZE,
                        )
                    _schedule_reuse_layers(
                        layer, 4, source_banks, attn_norm_weight, hc_attn_fn, hc_attn_scale, hc_attn_base,
                        compressor_norm_weight, q_norm_weight, kv_norm_weight, attn_sink,
                        token_rope_cs, window_slots, window_indices, topk_indices, compressed_cache_pool,
                        dspark_target_hidden, attention_hidden, moe_hc_mix,
                        c1a_windows, mesh_window, mesh_signal, x_hc_view, attn_partial, pre_mix,
                        pair_workspace, layer_scratch, c1a_win_ctx, c1a_sig_ctx, rank,
                    )
                else:
                    reindex_index_source_id = (layer - 24) // 4 + 4
                    reindex_index_cache_units = pl.slice(index_cache_pool, [2 * index_blocks_per_source, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // 2], [layer_source_id * index_blocks_per_source, 0, 0, 0])
                    reindex_index_cache = pl.reshape(reindex_index_cache_units, [index_blocks_per_source, C1A_STORAGE_ROWS, 1, INDEX_DIM // 2])
                    reindex_index_cache_scale_units = pl.slice(index_cache_scale_pool, [2 * index_blocks_per_source, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // INDEX_CACHE_GROUP], [layer_source_id * index_blocks_per_source, 0, 0, 0])
                    reindex_index_cache_scale = pl.reshape(reindex_index_cache_scale_units, [index_blocks_per_source, C1A_STORAGE_ROWS, 1, INDEX_DIM // INDEX_CACHE_GROUP])
                    reindex_windows = pl.slice(
                        window_cache_pool, [window_blocks_per_layer * 4, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES],
                        [layer * window_blocks_per_layer, 0, 0, 0],
                    )
                    reindex_win_ctx = pld.get_comm_ctx(mesh_window)
                    reindex_sig_ctx = pld.get_comm_ctx(mesh_signal)
                    reindex_window, reindex_signal = mesh_local_buffers(mesh_window, mesh_signal)
                    reindex_epoch = pl.cast(2 * layer + 1, pl.INT32)
                    reindex_source_id = pl.cast(reindex_index_source_id, pl.INT32)
                    reindex_scores = pl.create_tensor([tokens, score_width], dtype=pl.UINT16)
                    with pl.spmd(32, name_hint="source_reindex", sync_start=True, allow_early_resolve=True):
                        source_reindex(
                            source_banks, token_rope_cs, window_slots, token_to_req_indices,
                            c1a_index_block_table, window_indices,
                            pool_mask,
                            attention_hidden, reindex_windows, reindex_window, reindex_signal, attn_partial,
                            x_hc_view, moe_hc_mix, pre_mix, pair_workspace, layer_compressed_cache,
                            reindex_index_cache, reindex_index_cache_scale,
                            topk_indices, layer_scratch, reindex_scores,
                            reindex_win_ctx, reindex_sig_ctx, rank, reindex_epoch, reindex_source_id, active_tokens,
                            WEIGHT_BANK_SIZE,
                        )
                    _schedule_reuse_layers(
                        layer, 4, source_banks, attn_norm_weight, hc_attn_fn, hc_attn_scale, hc_attn_base,
                        compressor_norm_weight, q_norm_weight, kv_norm_weight, attn_sink,
                        token_rope_cs, window_slots, window_indices, topk_indices, compressed_cache_pool,
                        dspark_target_hidden, attention_hidden, moe_hc_mix,
                        reindex_windows, mesh_window, mesh_signal, x_hc_view, attn_partial, pre_mix,
                        pair_workspace, layer_scratch, reindex_win_ctx, reindex_sig_ctx, rank,
                    )
        if not defer_final_mesh:
            post = moe_hc_mix[T_PAD : 2 * T_PAD, :]
            comb = pl.reshape(moe_hc_mix[2 * T_PAD : 6 * T_PAD, :], [T_PAD, HC_MULT, HC_MULT])
            all_reduce_mesh_hc_post_collapse(
                attn_partial, attention_hidden, post, comb, x_hc,
                mesh_window, mesh_signal, rank, 2 * N_LAYERS + 1, T,
                pre_mix, attn_collapsed, attn_sq, True, collapse=False,
            )
        return x_hc, attention_hidden, attn_partial, moe_hc_mix

    for layer in pl.range(20, 40):
        next_is_fused_reuse = FUSE_MOE_MESH_REUSE_ATTN and layer + 1 < 40 and (layer + 1 - 20) % 4 != 0
        next_is_fused_reindex = FUSE_MOE_MESH_REUSE_ATTN and layer + 1 < 40 and (layer + 1 - 20) % 4 == 0
        next_is_final_lm = defer_final_mesh and layer == 39
        next_owns_mesh = next_is_fused_reuse or next_is_fused_reindex or next_is_final_lm
        with pl.scope():
            weight_layer = layer % WEIGHT_BANK_SIZE
            layer_window_cache = pl.slice(window_cache_pool, [window_blocks_per_layer, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], [layer * window_blocks_per_layer, 0, 0, 0])
            layer_source_id = 3
            layer_compressed_cache_units = pl.slice(compressed_cache_pool, [2 * compressed_blocks_per_source, COMPRESSED_POOL_UNIT_ROWS, 1, COMPRESSED_CACHE_BYTES], [layer_source_id * compressed_blocks_per_source, 0, 0, 0])
            layer_compressed_cache = pl.reshape(layer_compressed_cache_units, [compressed_blocks_per_source, C1A_STORAGE_ROWS, 1, COMPRESSED_CACHE_BYTES])
            (
                layer_hc_fn, layer_hc_scale, layer_hc_base, layer_norm_weight,
                layer_wq_a, layer_wq_a_scale, layer_q_norm, layer_wq_b, layer_wq_b_scale,
                layer_wkv, layer_wkv_scale, layer_kv_norm, layer_sink,
                layer_wo_a, layer_wo_a_scale, layer_wo_b, layer_wo_b_scale,
            ) = _slice_attn_weights(
                weight_layer, hc_attn_fn, hc_attn_scale, hc_attn_base, attn_norm_weight,
                wq_a, wq_a_scale, q_norm_weight, wq_b, wq_b_scale, wkv, wkv_scale, kv_norm_weight, attn_sink,
                wo_a, wo_a_scale, wo_b, wo_b_scale,
            )
            if layer == 20:
                full_index_source_id = 3
                full_index_cache_units = pl.slice(index_cache_pool, [2 * index_blocks_per_source, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // 2], [full_index_source_id * index_blocks_per_source, 0, 0, 0])
                full_index_cache = pl.reshape(full_index_cache_units, [index_blocks_per_source, C1A_STORAGE_ROWS, 1, INDEX_DIM // 2])
                full_index_cache_scale_units = pl.slice(index_cache_scale_pool, [2 * index_blocks_per_source, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // INDEX_CACHE_GROUP], [full_index_source_id * index_blocks_per_source, 0, 0, 0])
                full_index_cache_scale = pl.reshape(full_index_cache_scale_units, [index_blocks_per_source, C1A_STORAGE_ROWS, 1, INDEX_DIM // INDEX_CACHE_GROUP])
                c1a_windows = pl.slice(
                    window_cache_pool, [window_blocks_per_layer * 4, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES],
                    [layer * window_blocks_per_layer, 0, 0, 0],
                )
                if MESH_DIRECT:
                    c1a_win_ctx = pld.get_comm_ctx(mesh_window)
                    c1a_sig_ctx = pld.get_comm_ctx(mesh_signal)
                    c1a_window, c1a_signal = mesh_local_buffers(mesh_window, mesh_signal)
                    c1a_epoch = pl.cast(2 * layer + 1, pl.INT32)
                if MESH_DIRECT:
                    c1a_source_id = pl.cast(full_index_source_id, pl.INT32)
                    c1a_do_mesh = pl.cast(1, pl.INT32)
                    c1a_sine_row = pl.cast(DECODE_INPUT_MAX_TOKENS, pl.INT32)
                    c1a_iq = pl.create_tensor([tokens, INDEX_H * INDEX_DIM // 2], dtype=pl.UINT8)
                    c1a_iscale = pl.create_tensor([tokens, INDEX_H * (INDEX_DIM // INDEX_CACHE_GROUP)], dtype=pl.FP8E8M0)
                    c1a_iw = pl.create_tensor([tokens, INDEX_H], dtype=pl.BF16)
                    c1a_scratch = pl.create_tensor([SOURCE_WORKSPACE_BYTES], dtype=pl.UINT8)
                    c1a_capacity = pl.tensor.dim(c1a_index_block_table, 1) * pl.tensor.dim(full_index_cache, 1)
                    c1a_score_width = (c1a_capacity + 255) // 256 * 256
                    c1a_scores = pl.create_tensor([tokens, c1a_score_width], dtype=pl.UINT16)
                    c1a_block_width = c1a_score_width // CANDIDATE_BLOCK_SIZE
                    c1a_block_scores = pl.create_tensor([tokens, c1a_block_width], dtype=pl.UINT16)
                    with pl.spmd(32, name_hint="source_c1a", sync_start=True, allow_early_resolve=True):
                        _source_c1a(
                            source_banks, token_rope_cs, window_slots,
                            token_to_req_indices, c1a_compressed_lens, c1a_index_block_table,
                            attention_hidden, c1a_compressed_slots,
                            layer_window_cache, c1a_window, c1a_signal, attn_partial, x_hc, moe_hc_mix,
                            layer_compressed_cache, full_index_cache, full_index_cache_scale,
                            topk_indices, c1a_iq, c1a_iscale, c1a_iw, c1a_scratch, c1a_scores,
                            c1a_block_scores, pool_mask,
                            c1a_win_ctx, c1a_sig_ctx, rank, c1a_epoch, c1a_source_id, active_tokens,
                            c1a_do_mesh, c1a_sine_row,
                        )
                else:
                    full_index_wq_b_scale: pl.Tensor[[Q_LORA // MX_GROUP, INDEX_H * INDEX_DIM], pl.FP8E8M0, pl.MX_B_NN] = pl.slice(index_wq_b_scale, [Q_LORA // MX_GROUP, INDEX_H * INDEX_DIM], [3 * (Q_LORA // MX_GROUP), 0])
                    full_compressor_norm: pl.Tensor[[HEAD_DIM], pl.BF16] = pl.slice(compressor_norm_weight, [HEAD_DIM], [layer_source_id * HEAD_DIM])
                    full_index_wk: pl.Tensor[[HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ] = index_wk[full_index_source_id]
                    full_index_norm: pl.Tensor[[INDEX_DIM], pl.BF16] = pl.slice(index_norm_weight, [INDEX_DIM], [full_index_source_id * INDEX_DIM])
                    full_index_wq_b: pl.Tensor[[Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN] = index_wq_b[full_index_source_id]
                    full_index_weights_proj: pl.Tensor[[D, INDEX_H], pl.BF16, pl.NZ] = index_weights_proj[full_index_source_id]
                    decode_c1a_full(
                        x_hc, pre_mix,
                        layer_hc_fn, layer_hc_scale, layer_hc_base,
                        layer_norm_weight,
                        layer_wq_a, layer_wq_a_scale,
                        layer_q_norm,
                        layer_wq_b, layer_wq_b_scale,
                        layer_wkv, layer_wkv_scale,
                        layer_kv_norm,
                        layer_sink,
                        layer_wo_a, layer_wo_a_scale,
                        layer_wo_b, layer_wo_b_scale,
                        compressed_token_rope_cos, compressed_token_rope_sin,
                        window_slots, window_indices,
                        layer_window_cache,
                        layer_compressed_cache,
                        token_to_req_indices, c1a_compressed_lens,
                        full_index_cache, full_index_cache_scale,
                        c1a_index_block_table,
                        compressed_token_rope_cos, compressed_token_rope_sin,
                        c1a_compressor_wkv, full_compressor_norm,
                        c1a_compressed_slots,
                        full_index_wk, full_index_norm,
                        full_index_wq_b, full_index_wq_b_scale, full_index_weights_proj,
                        topk_indices, pool_block_ids, pool_block_counts,
                        attention_hidden, attention_pre_mix, active_tokens,
                        mesh_window, mesh_signal, rank, 2 + 2 * layer,
                        attn_collapsed, attn_sq, True, moe_collapsed, moe_sq,
                        skip_mesh=FUSE_ATTN_MESH_MOE, out_partial=attn_partial,
                        out_post_mix=attn_post_mix, out_residual_mix=attn_residual_mix,
                        fuse_source=FUSE_SOURCE_FULL, fuse_moe_mesh=FUSE_SOURCE_FULL,
                        moe_hc_mix=moe_hc_mix, attn_hc_mix=attn_hc_mix,
                        precomputed_metadata=precomputed_c1a_metadata,
                        has_precomputed_metadata=has_precomputed_c1a_metadata,
                        rope_cs=token_rope_cs,
                    )
                    plan_reindex_pool(
                        full_index_cache, c1a_index_block_table, token_to_req_indices, c1a_compressed_lens,
                        pool_block_ids, pool_block_counts, pool_runs, pool_width, active_tokens,
                    )
                if MESH_DIRECT:
                    _schedule_reuse_layers(
                        layer, 4, source_banks, attn_norm_weight, hc_attn_fn, hc_attn_scale, hc_attn_base,
                        compressor_norm_weight, q_norm_weight, kv_norm_weight, attn_sink,
                        token_rope_cs, window_slots, window_indices, topk_indices, compressed_cache_pool,
                        dspark_target_hidden, attention_hidden, moe_hc_mix,
                        c1a_windows, mesh_window, mesh_signal, x_hc_view, attn_partial, pre_mix,
                        pair_workspace, layer_scratch, c1a_win_ctx, c1a_sig_ctx, rank,
                    )
            elif (layer - 20) % 4 == 0:
                reindex_index_source_id = (layer - 24) // 4 + 4
                reindex_index_cache_units = pl.slice(index_cache_pool, [2 * index_blocks_per_source, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // 2], [layer_source_id * index_blocks_per_source, 0, 0, 0])
                reindex_index_cache = pl.reshape(reindex_index_cache_units, [index_blocks_per_source, C1A_STORAGE_ROWS, 1, INDEX_DIM // 2])
                reindex_index_cache_scale_units = pl.slice(index_cache_scale_pool, [2 * index_blocks_per_source, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // INDEX_CACHE_GROUP], [layer_source_id * index_blocks_per_source, 0, 0, 0])
                reindex_index_cache_scale = pl.reshape(reindex_index_cache_scale_units, [index_blocks_per_source, C1A_STORAGE_ROWS, 1, INDEX_DIM // INDEX_CACHE_GROUP])
                reindex_windows = pl.slice(
                    window_cache_pool, [window_blocks_per_layer * 4, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES],
                    [layer * window_blocks_per_layer, 0, 0, 0],
                )
                if MESH_DIRECT:
                    reindex_win_ctx = pld.get_comm_ctx(mesh_window)
                    reindex_sig_ctx = pld.get_comm_ctx(mesh_signal)
                    reindex_window, reindex_signal = mesh_local_buffers(mesh_window, mesh_signal)
                    reindex_epoch = pl.cast(2 * layer + 1, pl.INT32)
                if MESH_DIRECT:
                    reindex_source_id = pl.cast(reindex_index_source_id, pl.INT32)
                    reindex_do_mesh = pl.cast(1, pl.INT32)
                    reindex_sine_row = pl.cast(DECODE_INPUT_MAX_TOKENS, pl.INT32)
                    reindex_iq = pl.create_tensor([tokens, INDEX_H * INDEX_DIM // 2], dtype=pl.UINT8)
                    reindex_iscale = pl.create_tensor([tokens, INDEX_H * (INDEX_DIM // INDEX_CACHE_GROUP)], dtype=pl.FP8E8M0)
                    reindex_iw = pl.create_tensor([tokens, INDEX_H], dtype=pl.BF16)
                    reindex_scratch = pl.create_tensor([SOURCE_WORKSPACE_BYTES], dtype=pl.UINT8)
                    reindex_scores = pl.create_tensor([tokens, score_width], dtype=pl.UINT16)
                    with pl.spmd(32, name_hint="source_reindex", sync_start=True, allow_early_resolve=True):
                        _source_reindex(
                            source_banks, token_rope_cs, window_slots,
                            token_to_req_indices, c1a_compressed_lens, c1a_index_block_table, attention_hidden,
                            pool_mask, reindex_index_cache, reindex_index_cache_scale,
                            layer_window_cache, reindex_window, reindex_signal, attn_partial, x_hc_view, moe_hc_mix,
                            topk_indices, reindex_iq, reindex_iscale, reindex_iw, reindex_scratch,
                            reindex_scores,
                            reindex_win_ctx, reindex_sig_ctx, rank, reindex_epoch, reindex_source_id, active_tokens,
                            reindex_do_mesh, reindex_sine_row,
                        )
                else:
                    reindex_index_wq_b_scale: pl.Tensor[[Q_LORA // MX_GROUP, INDEX_H * INDEX_DIM], pl.FP8E8M0, pl.MX_B_NN] = pl.slice(index_wq_b_scale, [Q_LORA // MX_GROUP, INDEX_H * INDEX_DIM], [((layer - 24) // 4 + 4) * (Q_LORA // MX_GROUP), 0])
                    reindex_index_wq_b: pl.Tensor[[Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN] = index_wq_b[reindex_index_source_id]
                    reindex_index_weights_proj: pl.Tensor[[D, INDEX_H], pl.BF16, pl.NZ] = index_weights_proj[reindex_index_source_id]
                    decode_c1a_reindex(
                        x_hc_view, pre_mix,
                        layer_hc_fn, layer_hc_scale, layer_hc_base,
                        layer_norm_weight,
                        layer_wq_a, layer_wq_a_scale,
                        layer_q_norm,
                        layer_wq_b, layer_wq_b_scale,
                        layer_wkv, layer_wkv_scale,
                        layer_kv_norm,
                        layer_sink,
                        layer_wo_a, layer_wo_a_scale,
                        layer_wo_b, layer_wo_b_scale,
                        compressed_token_rope_cos, compressed_token_rope_sin,
                        window_slots, window_indices,
                        layer_window_cache,
                        layer_compressed_cache,
                        token_to_req_indices, c1a_compressed_lens,
                        reindex_index_cache, reindex_index_cache_scale,
                        c1a_index_block_table,
                        pool_block_ids, pool_block_counts, pool_runs, pool_dense_width,
                        reindex_index_wq_b, reindex_index_wq_b_scale, reindex_index_weights_proj,
                        topk_indices,
                        attention_hidden, attention_pre_mix, active_tokens,
                        mesh_window, mesh_signal, rank, 2 + 2 * layer,
                        attn_collapsed, attn_sq, True, moe_collapsed, moe_sq,
                        skip_mesh=FUSE_ATTN_MESH_MOE, out_partial=attn_partial,
                        out_post_mix=attn_post_mix, out_residual_mix=attn_residual_mix,
                        fuse_moe_mesh=FUSE_MOE_MESH_REUSE_ATTN, moe_hc_mix=moe_hc_mix, attn_hc_mix=attn_hc_mix,
                        rope_cs=token_rope_cs,
                    )
                if MESH_DIRECT:
                    _schedule_reuse_layers(
                        layer, 4, source_banks, attn_norm_weight, hc_attn_fn, hc_attn_scale, hc_attn_base,
                        compressor_norm_weight, q_norm_weight, kv_norm_weight, attn_sink,
                        token_rope_cs, window_slots, window_indices, topk_indices, compressed_cache_pool,
                        dspark_target_hidden, attention_hidden, moe_hc_mix,
                        reindex_windows, mesh_window, mesh_signal, x_hc_view, attn_partial, pre_mix,
                        pair_workspace, layer_scratch, reindex_win_ctx, reindex_sig_ctx, rank,
                    )
            elif not MESH_DIRECT:
                if FUSE_MOE_MESH_REUSE_ATTN and layer == DSPARK_TARGET_LAYER_IDS[0]:
                    layer_x_hc = x_hc_cap0
                elif FUSE_MOE_MESH_REUSE_ATTN and layer == DSPARK_TARGET_LAYER_IDS[1]:
                    layer_x_hc = x_hc_cap1
                elif FUSE_MOE_MESH_REUSE_ATTN and layer == DSPARK_TARGET_LAYER_IDS[2]:
                    layer_x_hc = x_hc_cap2
                else:
                    layer_x_hc = x_hc_view
                decode_c1a_reuse(
                    layer_x_hc, pre_mix,
                    layer_hc_fn, layer_hc_scale, layer_hc_base,
                    layer_norm_weight,
                    layer_wq_a, layer_wq_a_scale,
                    layer_q_norm,
                    layer_wq_b, layer_wq_b_scale,
                    layer_wkv, layer_wkv_scale,
                    layer_kv_norm,
                    layer_sink,
                    layer_wo_a, layer_wo_a_scale,
                    layer_wo_b, layer_wo_b_scale,
                    compressed_token_rope_cos, compressed_token_rope_sin,
                    window_slots, window_indices,
                    layer_window_cache,
                    layer_compressed_cache,
                    topk_indices,
                    attention_hidden, attention_pre_mix, active_tokens,
                    mesh_window, mesh_signal, rank, 2 + 2 * layer,
                    attn_collapsed, attn_sq, True, moe_collapsed, moe_sq,
                    skip_mesh=FUSE_ATTN_MESH_MOE, out_partial=attn_partial,
                    out_post_mix=attn_post_mix, out_residual_mix=attn_residual_mix,
                    fuse_moe_mesh=FUSE_MOE_MESH_REUSE_ATTN, moe_hc_mix=moe_hc_mix, attn_hc_mix=attn_hc_mix,
                )
            (
                ffn_hc_fn, ffn_hc_scale, ffn_hc_base, layer_ffn_norm, ffn_gate_weight, ffn_correction_bias,
                ffn_routed_w13, ffn_routed_w13_scale, ffn_routed_w2, ffn_routed_w2_scale,
                ffn_shared_w1, ffn_shared_w1_scale, ffn_shared_w2, ffn_shared_w2_scale,
                ffn_shared_w3, ffn_shared_w3_scale,
            ) = _slice_ffn_weights(
                weight_layer, hc_ffn_fn, hc_ffn_scale, hc_ffn_base, ffn_norm_weight,
                gate_weight, correction_bias, routed_w13, routed_w13_scale, routed_w2, routed_w2_scale,
                shared_w1, shared_w1_scale, shared_w2, shared_w2_scale, shared_w3, shared_w3_scale,
            )
            if FUSE_MOE_MESH_REUSE_ATTN and layer == DSPARK_TARGET_LAYER_IDS[0]:
                moe_x_hc_in = x_hc_cap0
            elif FUSE_MOE_MESH_REUSE_ATTN and layer == DSPARK_TARGET_LAYER_IDS[1]:
                moe_x_hc_in = x_hc_cap1
            elif FUSE_MOE_MESH_REUSE_ATTN and layer == DSPARK_TARGET_LAYER_IDS[2]:
                moe_x_hc_in = x_hc_cap2
            else:
                moe_x_hc_in = x_hc_view
            moe_tp(
                attention_hidden, attention_pre_mix,
                ffn_hc_fn, ffn_hc_scale, ffn_hc_base,
                layer_ffn_norm,
                ffn_gate_weight, ffn_correction_bias,
                ffn_routed_w13, ffn_routed_w13_scale,
                ffn_routed_w2, ffn_routed_w2_scale,
                ffn_shared_w1, ffn_shared_w1_scale,
                ffn_shared_w2, ffn_shared_w2_scale,
                ffn_shared_w3, ffn_shared_w3_scale,
                pre_mix, x_hc,
                mesh_window, mesh_signal,
                rank, 3 + 2 * layer, active_tokens, N_EXPERTS, TOPK, T, TARGET_ROUTE_SLOTS,
                moe_collapsed, moe_sq, attn_collapsed, attn_sq,
                layer + 1 < N_LAYERS, active_only=True,
                fuse_attn_mesh=FUSE_ATTN_MESH_MOE, x_hc_in=moe_x_hc_in, attn_partial=attn_partial,
                attn_post_mix=attn_post_mix, attn_residual_mix=attn_residual_mix,
                moe_hc_mix=moe_hc_mix, skip_moe_mesh=next_owns_mesh,
                projected=MESH_DIRECT, pair_workspace=pair_workspace,
            )
        # This residual enters the next layer's attention.
        target_layer = layer + 1
        if not MESH_DIRECT and not next_owns_mesh and target_layer >= DSPARK_TARGET_LAYER_IDS[0] and target_layer <= DSPARK_LAST_TARGET_LAYER:
            target_column = (target_layer - DSPARK_TARGET_LAYER_IDS[0]) * D
            (x_hc, dspark_target_hidden), _capture_tid = pl.spmd_submit(
                capture_dspark_target_hidden, x_hc, dspark_target_hidden, active_tokens,
                target_column, core_num=pl.min(MOE_TOKENS, 64),
            )
    if FUSE_MOE_MESH_REUSE_ATTN and not MESH_DIRECT:
        _cap3_out, _cap3_tid = pl.spmd_submit(
            capture_dspark_target_hidden_3, x_hc_cap0, x_hc_cap1, x_hc_cap2,
            dspark_target_hidden, active_tokens, core_num=24,
        )
    return x_hc, attention_hidden, attn_partial, moe_hc_mix


@pl.jit.inline(auto_scope=False)
def decode_fwd(
    engram_ids: pl.Tensor[[2 * T_DYN * N_HASH_COLS, 1], pl.INT32],
    engram_scales: pld.DistributedTensor[[2 * ENGRAM_SHARD_ROWS, 8], pl.UINT8],
    engram_payload: pld.DistributedTensor[[2 * ENGRAM_SHARD_ROWS, 256], pl.UINT8],
    engram_wkv: pl.Tensor[[2, ENGRAM_K, KV_OUT_LOCAL], pl.FP8E4M3FN],
    engram_wkv_scale: pl.Tensor[[2 * (ENGRAM_K // 32), KV_OUT_LOCAL], pl.FP8E8M0],
    engram_weight: pl.Tensor[[2, HC_MULT, D], pl.FP32],
    engram_kv_window: pl.InOut[pld.DistributedTensor[[ENGRAM_WINDOW_ROWS, KV_OUT_LOCAL], pl.BF16]],
    engram_signal: pl.InOut[pld.DistributedTensor[[TP_SIZE, 1], pl.INT32]],
    x_hc: pl.InOut[pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32]],
    pre_mix: pl.InOut[pl.Tensor[[T_DYN, HC_MULT], pl.FP32]],
    dspark_target_hidden: pl.Out[pl.Tensor[[T_DYN, DSPARK_MAIN_IN], pl.BF16]],
    hc_attn_fn: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[WEIGHT_BANK_SIZE * 3], pl.FP32],
    hc_attn_base: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * D], pl.BF16],
    wq_a: pl.Tensor[[WEIGHT_BANK_SIZE, D, Q_LORA], pl.FP8E4M3FN],
    q_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[WEIGHT_BANK_SIZE, Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN],
    wkv: pl.Tensor[[WEIGHT_BANK_SIZE, D, HEAD_DIM], pl.FP8E4M3FN],
    kv_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[WEIGHT_BANK_SIZE, LOCAL_O_GROUPS * O_GROUP_IN, O_LORA], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[WEIGHT_BANK_SIZE, LOCAL_O_GROUPS * O_GROUP_IN // 32, O_LORA], pl.FP8E8M0],
    wo_b: pl.Tensor[[WEIGHT_BANK_SIZE, LOCAL_O_WIDTH, D], pl.FP8E4M3FN],
    freqs_cos: pl.Tensor[[2, ROPE_ROWS_DYN, ROPE_DIM // 2], pl.FP32],
    freqs_sin: pl.Tensor[[2, ROPE_ROWS_DYN, ROPE_DIM // 2], pl.FP32],
    window_slots: pl.Tensor[[T_DYN], pl.INT64],
    window_indices: pl.Tensor[[T_DYN, BLOCK_SIZE], pl.INT32],
    window_cache_pool: pl.InOut[pl.Tensor[[FWD_ORI_BLOCKS_DYN, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    compressed_cache_pool: pl.InOut[pl.Tensor[[FWD_CMP_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, COMPRESSED_CACHE_BYTES], pl.UINT8]],
    token_to_req_indices: pl.Tensor[[T_DYN], pl.INT32],
    position_ids: pl.Tensor[[T_DYN], pl.INT32],
    index_cache_pool: pl.InOut[pl.Tensor[[FWD_INDEX_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // 2], pl.UINT8]],
    index_cache_scale_pool: pl.InOut[
        pl.Tensor[[FWD_INDEX_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // INDEX_CACHE_GROUP], pl.FP8E8M0]
    ],
    c2a_index_block_table: pl.Tensor[[B_DYN, FWD_C2A_TABLE_DYN], pl.INT32],
    c1a_index_block_table: pl.Tensor[[B_DYN, FWD_C1A_TABLE_DYN], pl.INT32],
    c2a_compressor_wkv: pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16, pl.NZ],
    c2a_compressor_wgate: pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16, pl.NZ],
    c1a_compressor_wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    query_start_loc: pl.Tensor[[Q_START_DYN], pl.INT32],
    state_block_table: pl.Tensor[[B_DYN, 1], pl.INT32],
    state_cache_pool: pl.InOut[pl.Tensor[[FWD_STATE_BLOCKS_DYN, STATE_CAPACITY, STATE_WIDTH], pl.FP32]],
    compressor_norm_weight: pl.Tensor[[COMPRESSOR_NORM_ROWS * HEAD_DIM], pl.BF16],
    c2a_compressed_slots: pl.Tensor[[T_DYN], pl.INT64],
    c1a_compressed_slots: pl.Tensor[[T_DYN], pl.INT64],
    index_wk: pl.Tensor[[INDEX_SOURCE_COUNT, HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ],
    index_norm_weight: pl.Tensor[[INDEX_SOURCE_COUNT * INDEX_DIM], pl.BF16],
    index_wq_b: pl.Tensor[[INDEX_SOURCE_COUNT, Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN],
    index_weights_proj: pl.Tensor[[INDEX_SOURCE_COUNT, D, INDEX_H], pl.BF16, pl.NZ],
    hc_ffn_fn: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[WEIGHT_BANK_SIZE * 3], pl.FP32],
    hc_ffn_base: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC], pl.FP32],
    ffn_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * D], pl.BF16],
    gate_weight: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, D], pl.BF16],
    correction_bias: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS], pl.FP32],
    routed_w13: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, ROUTED_W13_PANELS, 2, D // 2, ROUTED_W13_PANEL_BYTES], pl.UINT8],
    routed_w2: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, ROUTED_W2_PANELS, W2_K, ROUTED_W2_PANEL_BYTES], pl.UINT8],
    shared_w1: pl.Tensor[[WEIGHT_BANK_SIZE, D, MOE_INTER], pl.FP8E4M3FN],
    shared_w2: pl.Tensor[[WEIGHT_BANK_SIZE, W2_K, D], pl.FP8E4M3FN],
    shared_w3: pl.Tensor[[WEIGHT_BANK_SIZE, D, MOE_INTER], pl.FP8E4M3FN],
    mesh_window: pld.DistributedTensor,
    mesh_signal: pld.DistributedTensor,
    active_tokens: pl.Scalar[pl.INT32],
    rank: pl.Scalar[pl.INT32],
    wq_a_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), Q_LORA], pl.FP8E8M0],
    wq_b_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (Q_LORA // MX_GROUP), LOCAL_H * HEAD_DIM], pl.FP8E8M0],
    wkv_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), HEAD_DIM], pl.FP8E8M0],
    wo_b_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (LOCAL_O_WIDTH // MX_GROUP), D], pl.FP8E8M0],
    index_wq_b_scale: pl.Tensor[[INDEX_SOURCE_COUNT * (Q_LORA // MX_GROUP), INDEX_H * INDEX_DIM], pl.FP8E8M0],
    routed_w13_scale: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, (D // MX_GROUP) * (2 * W2_K)], pl.FP8E8M0],
    routed_w2_scale: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, (W2_K // MX_GROUP) * D], pl.FP8E8M0],
    shared_w1_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0],
    shared_w2_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (W2_K // MX_GROUP), D], pl.FP8E8M0],
    shared_w3_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0],
    defer_final_mesh: pl.constexpr = False,
    target_ids: pl.Tensor[[T_PAD], pl.INT64] = None,
    embedding_weight: pl.Tensor = None,
    draft_ready: pl.Scalar[pl.TASK_ID] = None,
):
    """Run the decode backbone and retain final HC state in the input buffers."""
    engram_ids.bind_dynamic(0, ENGRAM_LOOKUPS_DYN)
    c1a_index_block_table.bind_dynamic(1, FWD_C1A_TABLE_DYN)
    tokens_fwd = pl.tensor.dim(x_hc, 0)
    c1a_compressed_lens = pl.create_tensor([tokens_fwd], dtype=pl.INT32)
    c1a_capacity = pl.tensor.dim(c1a_index_block_table, 1) * C1A_STORAGE_ROWS
    compressed_token_rope_cs = pl.create_tensor([PROFILE_ROWS, ROPE_DIM // 2], dtype=pl.FP32)
    if TARGET_PER_LAYER:
        profile_offset = 2 * DECODE_INPUT_MAX_TOKENS
    else:
        profile_offset = 0
    compressed_token_rope_cos = pl.slice(
        compressed_token_rope_cs, [DECODE_INPUT_MAX_TOKENS, ROPE_DIM // 2], [profile_offset, 0],
    )
    compressed_token_rope_sin = pl.slice(
        compressed_token_rope_cs, [DECODE_INPUT_MAX_TOKENS, ROPE_DIM // 2], [profile_offset + DECODE_INPUT_MAX_TOKENS, 0],
    )
    attn_collapsed = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
    attn_sq = pl.create_tensor([T_PAD, D // HC_COL_TILE, HC_PARTIAL_STRIDE], dtype=pl.FP32)
    pair_workspace = pl.create_tensor([PAIR_BYTES], dtype=pl.UINT8)
    source_banks = pl.create_tensor([SOURCE_BANK_BYTES], dtype=pl.UINT8)
    if MESH_DIRECT:
        # Host Engram acquires the step tables on the first Source task.
        if FUSE_TARGET_ENTRY:
            source_after = pl.system.task_invalid()
        else:
            source_after = draft_ready
        with pl.spmd(INDEX_SOURCE_COUNT + 2, name_hint="bind_source_weights", deps=[source_after]):
            bind_source_weights(
                attn_norm_weight, hc_attn_fn, hc_attn_scale, hc_attn_base,
                wq_a, wq_a_scale, q_norm_weight, wq_b, wq_b_scale, wkv, wkv_scale, kv_norm_weight,
                index_wq_b, index_wq_b_scale, index_weights_proj, c2a_compressor_wkv, c2a_compressor_wgate,
                compressor_norm_weight, index_wk, index_norm_weight, c1a_compressor_wkv,
                attn_sink, wo_a, wo_a_scale, wo_b, wo_b_scale, source_banks, WEIGHT_BANK_SIZE,
            )
        # Keep all four entry AIV tasks within one 64-AIV wave (7 + 32 + 10 + 15 = 64).
        with pl.spmd(15, name_hint="bind_target_weights"):
            _bind_target_weights(
                ffn_norm_weight, hc_ffn_fn, hc_ffn_scale, hc_ffn_base, gate_weight, correction_bias,
                routed_w13, routed_w13_scale, routed_w2, routed_w2_scale,
                shared_w1, shared_w1_scale, shared_w2, shared_w2_scale, shared_w3, shared_w3_scale,
                pair_workspace, WEIGHT_BANK_SIZE, PAIR_WEIGHTS_OFFSET,
            )
    encoder_hidden, encoder_pre_mix, token_cos, token_sin, enc_attn_hidden, enc_attn_partial, enc_moe_hc_mix, c1a_metadata = decode_encoder(
        attn_collapsed, attn_sq,
        engram_ids, engram_scales, engram_payload,
        engram_wkv, engram_wkv_scale, engram_weight, engram_kv_window, engram_signal,
        x_hc, pre_mix,
        hc_attn_fn, hc_attn_scale, hc_attn_base,
        attn_norm_weight,
        wq_a, q_norm_weight, wq_b,
        wkv, kv_norm_weight,
        attn_sink,
        wo_a, wo_a_scale, wo_b,
        freqs_cos, freqs_sin,
        compressed_token_rope_cos, compressed_token_rope_sin,
        window_slots, window_indices,
        window_cache_pool,
        compressed_cache_pool,
        token_to_req_indices, position_ids,
        index_cache_pool, index_cache_scale_pool,
        c2a_index_block_table,
        c2a_compressor_wkv, c2a_compressor_wgate, c1a_compressor_wkv,
        query_start_loc, state_block_table, state_cache_pool,
        compressor_norm_weight,
        c2a_compressed_slots,
        index_wk, index_norm_weight, index_wq_b, index_weights_proj,
        hc_ffn_fn, hc_ffn_scale, hc_ffn_base,
        ffn_norm_weight,
        gate_weight, correction_bias,
        routed_w13, routed_w2,
        shared_w1, shared_w2, shared_w3,
        mesh_window, mesh_signal, active_tokens, rank,
        wq_a_scale, wq_b_scale, wkv_scale, wo_b_scale,
        index_wq_b_scale,
        routed_w13_scale, routed_w2_scale,
        shared_w1_scale, shared_w2_scale, shared_w3_scale,
        c1a_compressed_lens=c1a_compressed_lens,
        c1a_capacity=c1a_capacity,
        fuse_c1a_lens=True, target_ids=target_ids, embedding_weight=embedding_weight, draft_ready=draft_ready,
        token_rope_cs=compressed_token_rope_cs,
        pair_workspace=pair_workspace, source_banks=source_banks,
        target_hidden=dspark_target_hidden,
    )
    result, final_res, final_partial, final_hc_mix = decode_decoder(
        attn_collapsed, attn_sq,
        encoder_hidden, encoder_pre_mix, dspark_target_hidden,
        hc_attn_fn, hc_attn_scale, hc_attn_base,
        attn_norm_weight,
        wq_a, q_norm_weight, wq_b,
        wkv, kv_norm_weight,
        attn_sink,
        wo_a, wo_a_scale, wo_b,
        token_cos, token_sin,
        window_slots, window_indices,
        window_cache_pool,
        compressed_cache_pool,
        token_to_req_indices, position_ids,
        index_cache_pool, index_cache_scale_pool,
        c1a_index_block_table,
        c2a_compressor_wkv, c2a_compressor_wgate, c1a_compressor_wkv,
        query_start_loc, state_block_table, state_cache_pool,
        compressor_norm_weight,
        c1a_compressed_slots,
        index_wk, index_norm_weight, index_wq_b, index_weights_proj,
        hc_ffn_fn, hc_ffn_scale, hc_ffn_base,
        ffn_norm_weight,
        gate_weight, correction_bias,
        routed_w13, routed_w2,
        shared_w1, shared_w2, shared_w3,
        mesh_window, mesh_signal, active_tokens, rank,
        wq_a_scale, wq_b_scale, wkv_scale, wo_b_scale,
        index_wq_b_scale,
        routed_w13_scale, routed_w2_scale,
        shared_w1_scale, shared_w2_scale, shared_w3_scale,
        prev_attention_hidden=enc_attn_hidden,
        prev_attn_partial=enc_attn_partial,
        prev_moe_hc_mix=enc_moe_hc_mix,
        precomputed_c1a_lens=c1a_compressed_lens,
        has_precomputed_c1a_lens=True,
        precomputed_c1a_metadata=c1a_metadata,
        has_precomputed_c1a_metadata=True,
        defer_final_mesh=defer_final_mesh,
        token_rope_cs=compressed_token_rope_cs,
        pair_workspace=pair_workspace, source_banks=source_banks,
    )
    return result, encoder_pre_mix, final_res, final_partial, final_hc_mix
