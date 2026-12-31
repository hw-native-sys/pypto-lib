# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""DeepSeek V4.1 DSpark projection, metadata, and three-layer drafter."""

from pathlib import Path

import pypto.language as pl
import pypto.language.distributed as pld
from pypto.runtime import pto_isa_include_dir

from . import config as C
from .comm_mesh import (
    MESH_DIRECT, MESH_REDUCE_TILE, MESH_ROW_GROUPS, all_reduce_mesh_hc_post_collapse, mesh_local_buffers,
)
from .config import (
    B_DYN,
    BLOCK_SIZE,
    DRAFT_ROUTE_SLOTS,
    DRAFT_T,
    DRAFT_WEIGHT_BANK_SIZE,
    DSPARK_DRAFT_LAYERS,
    DSPARK_NOISE_TOKEN_ID,
    DSPARK_NUM_EXPERTS_PER_TOK,
    DSPARK_QUERY_WIDTH,
    MIN_DRAFT_TABLE_PAGES,
    DSPARK_SWA_INDEX_WIDTH,
    FLASH,
    LOCAL_H,
    LOCAL_O_GROUPS,
    LOCAL_O_WIDTH,
    MOE_TOKENS,
    TABLE_DYN,
    T_PAD,
    VOCAB_PER_TP,
    ROUTED_W13_PANELS,
    ROUTED_W13_PANEL_BYTES,
    ROUTED_W2_PANELS,
    ROUTED_W2_PANEL_BYTES,
    W2_K,
    WINDOW_CACHE_BYTES,
)
from .config import DRAFT_EXPERTS as N_EXPERTS
from .config import MOE_INTER_LOCAL as MOE_INTER
from .decode_metadata import ROPE_ROWS_DYN as DRAFT_ROPE_ROWS_DYN
from .dspark_attn import DSPARK_ATTN_WORKSPACE_BYTES, dspark_attn, dspark_context_kv, mega_dspark_attn_tp8
from .gemm import mx_projection_tile
from .hc import HC_COL_TILE, HC_PARTIAL_STRIDE, clear_hc_padding
from .moe_tp import moe_tp
from .qkv_proj_rope import qkv_quant
from .rmsnorm import rms_norm
from .routed_expert import DSPARK_MOE_WORKSPACE_BYTES, mega_dspark_moe_tp8
from .target_layers import bind_reuse_weights
from .tp_embedding import tp_embedding


# Dynamic shape variables.
T_DYN = pl.dynamic("DSPARK_CONTEXT_T_DYN")
DSPARK_QUERY_T_DYN = pl.dynamic("DSPARK_QUERY_T_DYN")

# model config
D = FLASH.hidden_size
HC_MULT = FLASH.hc_mult
HC_DIM = FLASH.hc_dim
MIX_HC = FLASH.mix_hc
HEAD_DIM = FLASH.head_dim
ROPE_DIM = FLASH.qk_rope_head_dim
Q_LORA = FLASH.q_lora_rank
O_LORA = FLASH.o_lora_rank
O_GROUP_IN = FLASH.num_attention_heads * HEAD_DIM // FLASH.o_groups
MX_GROUP = FLASH.weight_block_size[0]
TOPK = DSPARK_NUM_EXPERTS_PER_TOK
TP_SIZE = C.TP_SIZE
DECODE_BATCH = C.DECODE_BATCH
VOCAB = FLASH.vocab_size

MAIN_IN = DSPARK_DRAFT_LAYERS * D
DSPARK_WINDOW = FLASH.sliding_window

# tiling
FUSE_DSPARK_TP8 = (
    C.ROUTED_NZ and C.TP_SIZE == 8 and DRAFT_T in (5, 7) and T_PAD == 16 and C.MOE_TOKENS == T_PAD
    and D == 5120 and N_EXPERTS == 128 and TOPK == 3 and DSPARK_DRAFT_LAYERS == 3
    and C.LOCAL_H == 8 and C.LOCAL_O_GROUPS == 1 and C.LOCAL_O_WIDTH == 1024
    and C.MOE_INTER_LOCAL == 288 and C.W2_K == 320 and C.DSPARK_SWA_INDEX_WIDTH == 192
)
_DSPARK_KERNELS_DIR = Path(__file__).resolve().parent / "kernels"
GROUP_DRAFT = FUSE_DSPARK_TP8 and MESH_DIRECT
EMBED_WORKERS = 32 if GROUP_DRAFT else 36
_DSPARK_GROUP = _DSPARK_KERNELS_DIR / "mega_dspark_group_tp8.cpp"
DRAFT_BOUND_BYTES = DSPARK_ATTN_WORKSPACE_BYTES + 3 * 16 * 8 + 8 * 128
DRAFT_GROUP_BYTES = DSPARK_ATTN_WORKSPACE_BYTES + DSPARK_DRAFT_LAYERS * 16 * 8 if GROUP_DRAFT else 1


@pl.jit.extern(
    core_type="mixed", aic_source=_DSPARK_GROUP, aiv_source=_DSPARK_GROUP,
    include_dirs=(pto_isa_include_dir(), C.DSPARK_INCLUDE_DIR), dual_aiv_dispatch=True,
)
def mega_dspark_group_tp8(
    norm: pl.Tensor,
    function: pl.Tensor,
    scale: pl.Tensor,
    base: pl.Tensor,
    wqa: pl.Tensor,
    sqa: pl.Tensor,
    q_norm: pl.Tensor,
    wqb: pl.Tensor,
    sqb: pl.Tensor,
    wkv: pl.Tensor,
    skv: pl.Tensor,
    kv_norm: pl.Tensor,
    sink: pl.Tensor,
    woa: pl.Tensor,
    soa: pl.Tensor,
    wob: pl.Tensor,
    sob: pl.Tensor,
    cosine: pl.Tensor,
    sine: pl.Tensor,
    slots: pl.Tensor,
    indices: pl.Tensor,
    window_cache: pl.InOut[pl.Tensor],
    mesh_window: pl.InOut[pl.Tensor],
    mesh_signal: pl.InOut[pl.Tensor],
    partial: pl.InOut[pl.Tensor],
    x_hc: pl.InOut[pl.Tensor],
    pre_mix: pl.InOut[pl.Tensor],
    attn_hc_mix: pl.InOut[pl.Tensor],
    attn_workspace: pl.InOut[pl.Tensor],
    moe_workspace: pl.InOut[pl.Tensor],
    attention_hidden: pl.InOut[pl.Tensor],
    moe_hc_mix: pl.InOut[pl.Tensor],
    win_ctx: pl.Scalar[pl.INT64],
    sig_ctx: pl.Scalar[pl.INT64],
    rank: pl.Scalar[pl.INT32],
    banks: pl.Scalar[pl.INT32],
    layer_id: pl.Scalar[pl.INT32],
):
    """Run one draft attention and expert pair."""
    ...


_DSPARK_BOUND_GROUP = _DSPARK_KERNELS_DIR / "mega_dspark_group_embed_tp8.cpp"


@pl.jit.extern(
    core_type="aiv", source=_DSPARK_KERNELS_DIR / "moe" / "bind_weights.cpp",
    include_dirs=(pto_isa_include_dir(), C.DSPARK_INCLUDE_DIR),
)
def bind_draft_weights(
    norm: pl.Tensor, function: pl.Tensor, scale: pl.Tensor, base: pl.Tensor,
    gate: pl.Tensor, bias: pl.Tensor, w13: pl.Tensor, s13: pl.Tensor, w2: pl.Tensor, s2: pl.Tensor,
    w1_shared: pl.Tensor, s1_shared: pl.Tensor, w2_shared: pl.Tensor, s2_shared: pl.Tensor,
    w3_shared: pl.Tensor, s3_shared: pl.Tensor,
    wkv: pl.Tensor, skv: pl.Tensor, kv_norm: pl.Tensor, sink: pl.Tensor,
    woa: pl.Tensor, soa: pl.Tensor, wob: pl.Tensor, sob: pl.Tensor,
    workspace: pl.Out[pl.Tensor], banks: pl.Scalar[pl.INT32],
):
    """Bind graph-lifetime weights before the target stack starts."""
    ...


@pl.jit.extern(
    core_type="mixed", aic_source=_DSPARK_BOUND_GROUP, aiv_source=_DSPARK_BOUND_GROUP,
    include_dirs=(pto_isa_include_dir(), C.DSPARK_INCLUDE_DIR), dual_aiv_dispatch=True,
)
def mega_dspark_group_embed_tp8(
    norm: pl.Tensor, function: pl.Tensor, scale: pl.Tensor, base: pl.Tensor,
    wqa: pl.Tensor, sqa: pl.Tensor, q_norm: pl.Tensor,
    tables: pl.Tensor, tap_cos: pl.Tensor, tap_sin: pl.Tensor, wqb: pl.Tensor, sqb: pl.Tensor,
    context_slots: pl.InOut[pl.Tensor], context_cos: pl.InOut[pl.Tensor], context_sin: pl.InOut[pl.Tensor],
    query_cos: pl.InOut[pl.Tensor], query_sin: pl.InOut[pl.Tensor],
    cosine: pl.InOut[pl.Tensor], sine: pl.InOut[pl.Tensor],
    slots: pl.InOut[pl.Tensor], indices: pl.InOut[pl.Tensor],
    window_cache: pl.InOut[pl.Tensor], mesh_window: pl.InOut[pl.Tensor], mesh_signal: pl.InOut[pl.Tensor],
    partial: pl.InOut[pl.Tensor], x_hc: pl.InOut[pl.Tensor], pre_mix: pl.InOut[pl.Tensor],
    attn_hc_mix: pl.InOut[pl.Tensor], attn_workspace: pl.InOut[pl.Tensor], moe_workspace: pl.InOut[pl.Tensor],
    attention_hidden: pl.InOut[pl.Tensor], moe_hc_mix: pl.InOut[pl.Tensor],
    win_ctx: pl.Scalar[pl.INT64], sig_ctx: pl.Scalar[pl.INT64], rank: pl.Scalar[pl.INT32], banks: pl.Scalar[pl.INT32],
    layer_id: pl.Scalar[pl.INT32],
):
    """Run one draft layer with the accepted-window prolog on layer zero."""
    ...


_DSPARK_CTX_SOURCE = _DSPARK_KERNELS_DIR / "mega_dspark_context_kv_tp8.cpp"
# After the first window publication, the MoE reuses the context allocation.
DSPARK_CTX_WS_BYTES = DSPARK_MOE_WORKSPACE_BYTES if GROUP_DRAFT else 551424


@pl.jit.extern(
    core_type="mixed", aic_source=_DSPARK_CTX_SOURCE, aiv_source=_DSPARK_CTX_SOURCE,
    include_dirs=(pto_isa_include_dir(), C.DSPARK_INCLUDE_DIR),
)
def mega_dspark_ctx_group_tp8(
    main_proj_weight: pl.Tensor,
    main_proj_scale: pl.Tensor,
    wkv: pl.Tensor,
    wkv_scale: pl.Tensor,
    main_norm_weight: pl.Tensor,
    unused_in5: pl.Tensor,
    unused_in6: pl.Tensor,
    ws: pl.InOut[pl.Tensor],
    tokens: pl.Scalar[pl.INT32],
    bank_size: pl.Scalar[pl.INT32],
    mode: pl.Scalar[pl.INT32],
):
    """Project the three captured taps, normalize them and prepare all three layers' KV rows."""
    ...


@pl.jit.extern(
    core_type="aic",
    source=_DSPARK_CTX_SOURCE,
    include_dirs=(pto_isa_include_dir(), _DSPARK_KERNELS_DIR),
)
def mega_dspark_ctx_aic_tp8(
    main_proj_weight: pl.Tensor,
    main_proj_scale: pl.Tensor,
    wkv: pl.Tensor,
    wkv_scale: pl.Tensor,
    unused_in4: pl.Tensor,
    unused_in5: pl.Tensor,
    unused_in6: pl.Tensor,
    ws: pl.InOut[pl.Tensor],
    tokens: pl.Scalar[pl.INT32],
    bank_size: pl.Scalar[pl.INT32],
    mode: pl.Scalar[pl.INT32],
):
    pass


@pl.jit.extern(
    core_type="aiv",
    source=_DSPARK_CTX_SOURCE,
    include_dirs=(pto_isa_include_dir(), _DSPARK_KERNELS_DIR),
)
def mega_dspark_ctx_aiv_tp8(
    target_hidden: pl.Tensor,
    main_norm_weight: pl.Tensor,
    kv_norm_weight: pl.Tensor,
    context_rope_cos: pl.Tensor,
    context_rope_sin: pl.Tensor,
    context_slots: pl.Tensor,
    window_cache: pl.InOut[pl.Tensor],
    ws: pl.InOut[pl.Tensor],
    tokens: pl.Scalar[pl.INT32],
    bank_size: pl.Scalar[pl.INT32],
    mode: pl.Scalar[pl.INT32],
):
    pass


@pl.jit.inline(auto_scope=False)
def dspark_context_precompute(
    target_hidden: pl.Tensor,
    context_workspace: pl.Tensor,
    main_proj_weight: pl.Tensor,
    main_proj_scale: pl.Tensor,
    wkv: pl.Tensor,
    wkv_scale: pl.Tensor,
    main_norm_weight: pl.Tensor,
    kv_norm_weight: pl.Tensor,
    tokens: pl.Scalar[pl.INT32],
    proj_after: pl.Scalar[pl.TASK_ID],
):
    """Prepare the context projection workspace from all target rows."""
    dummy_window = pl.create_tensor([1], dtype=pl.UINT8)
    bank_size = pl.cast(DRAFT_WEIGHT_BANK_SIZE, pl.INT32)
    with pl.spmd(40, name_hint="dspark_ctx_quant_early", sync_start=True) as quant_done:
        mega_dspark_ctx_aiv_tp8(
            target_hidden, main_norm_weight, kv_norm_weight,
            main_norm_weight, main_norm_weight, dummy_window,
            dummy_window, context_workspace, tokens, bank_size, 0,
        )
    with pl.spmd(32, name_hint="dspark_ctx_project_early", deps=[quant_done, proj_after], sync_start=True) as project_done:
        mega_dspark_ctx_group_tp8(
            main_proj_weight, main_proj_scale, wkv, wkv_scale,
            main_norm_weight, main_norm_weight, main_norm_weight,
            context_workspace, tokens, bank_size, 2,
        )
    return project_done


_DSPARK_CONTEXT_TAIL_SOURCE = _DSPARK_KERNELS_DIR / "mega_dspark_context_tail_tp8.cpp"
_DSPARK_CTX_QUANT_BIND_SOURCE = _DSPARK_KERNELS_DIR / "mega_dspark_ctx_quant_bind_tp8.cpp"


@pl.jit.extern(
    core_type="mixed",
    aic_source=_DSPARK_CONTEXT_TAIL_SOURCE,
    aiv_source=_DSPARK_CONTEXT_TAIL_SOURCE,
    include_dirs=(pto_isa_include_dir(), _DSPARK_KERNELS_DIR, C.DSPARK_INCLUDE_DIR),
)
def mega_dspark_context_tail_tp8(
    target_hidden: pl.Tensor,
    main_proj_weight: pl.Tensor,
    main_proj_scale: pl.Tensor,
    wkv: pl.Tensor,
    wkv_scale: pl.Tensor,
    main_norm_weight: pl.Tensor,
    kv_norm_weight: pl.Tensor,
    context_rope_cos: pl.Tensor,
    context_rope_sin: pl.Tensor,
    context_slots: pl.Tensor,
    window_cache: pl.InOut[pl.Tensor],
    ws: pl.InOut[pl.Tensor],
    arg_table: pl.InOut[pl.Tensor],
    tokens: pl.Scalar[pl.INT32],
    bank_size: pl.Scalar[pl.INT32],
):
    """Run grouped context projection and three-layer window publication."""
    ...


@pl.jit.extern(
    core_type="aiv",
    source=_DSPARK_CTX_QUANT_BIND_SOURCE,
    include_dirs=(pto_isa_include_dir(), _DSPARK_KERNELS_DIR, C.DSPARK_INCLUDE_DIR),
)
def mega_dspark_ctx_quant_bind_tp8(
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
    target_hidden: pl.Tensor,
    main_norm_weight: pl.Tensor,
    kv_norm_weight: pl.Tensor,
    context_workspace: pl.InOut[pl.Tensor],
    arg_table: pl.InOut[pl.Tensor],
    draft_workspace: pl.Out[pl.Tensor],
    tokens: pl.Scalar[pl.INT32],
    bank_size: pl.Scalar[pl.INT32],
):
    """Bind Draft weights and quantize captured context rows."""
    ...


@pl.jit.inline(auto_scope=False)
def dspark_proj(
    target_hidden: pl.Tensor[[T_DYN, MAIN_IN], pl.BF16],
    main_proj_weight: pl.Tensor[[MAIN_IN, D], pl.FP8E4M3FN],
    main_proj_scale: pl.Tensor[[MAIN_IN // MX_GROUP, D], pl.FP8E8M0],
    projected: pl.Tensor[[T_PAD, D], pl.BF16],
    num_tokens: pl.Scalar[pl.INT32],
    proj_after: pl.Scalar[pl.TASK_ID],
):
    payload = pl.create_tensor([16, MAIN_IN], dtype=pl.FP8E4M3FN)
    scales = pl.create_tensor([1, 16 * (MAIN_IN // 32)], dtype=pl.FP8E8M0)
    for block in pl.spmd(MAIN_IN // 256, name_hint="dspark_quant", deps=[proj_after]):
        column = block * 256
        tile = pl.load(target_hidden, [0, column], [16, 256], valid_shape=[num_tokens, 256])
        padded = pl.set_validshape(pl.fillpad(tile, pad_value=pl.PadValue.zero), 16, 256)
        data, scale = pl.quant_mx(padded, group_axis=1, quant_scale_alg="ocp")
        pl.store(data, [0, column], payload)
        pl.store(pl.reshape(scale, [1, 128]), [0, block * 128], scales)
    weight_nz: pl.Tensor[[MAIN_IN, D], pl.FP8E4M3FN, pl.NZ] = main_proj_weight[:, :]
    for block in pl.spmd(D // 160, name_hint="dspark_proj", deps=[proj_after]):
        acc = mx_projection_tile(
            payload, scales, weight_nz, main_proj_scale, 0, 0, block * 160,
            MAIN_IN, 384, 160, banks=1, batched_nz=False, scale_slot=0,
        )
        pl.store(acc, [0, block * 160], projected)
    return projected


@pl.jit.inline(auto_scope=False)
def _build_draft_row_meta(
    row_valid: pl.Scalar[pl.BOOL],
    first: pl.Scalar[pl.INT32],
    table_blocks: pl.Scalar[pl.INDEX],
    layer: pl.Scalar[pl.INDEX],
    request: pl.Scalar[pl.INDEX],
    row: pl.Scalar[pl.INDEX],
    block_tables: pl.Tensor[[DSPARK_DRAFT_LAYERS, B_DYN, TABLE_DYN], pl.INT32],
    padded_slots: pl.Tensor[[DSPARK_DRAFT_LAYERS, MOE_TOKENS], pl.INT64],
    flat_indices: pl.Tensor,
    query_rope_cos: pl.Tensor[[DSPARK_QUERY_T_DYN, ROPE_DIM // 2], pl.FP32],
    query_rope_sin: pl.Tensor[[DSPARK_QUERY_T_DYN, ROPE_DIM // 2], pl.FP32],
    rope_cos: pl.Tensor[[MOE_TOKENS, ROPE_DIM // 2], pl.FP32],
    rope_sin: pl.Tensor[[MOE_TOKENS, ROPE_DIM // 2], pl.FP32],
    rope_limit: pl.Scalar[pl.INDEX],
):
    buffer = pl.tile.full([1, DSPARK_SWA_INDEX_WIDTH], dtype=pl.INT32, value=-1)
    buffer = pl.tile.move(buffer, target_memory=pl.Mem.Vec)
    indices = pl.reshape(buffer, [DSPARK_SWA_INDEX_WIDTH])
    if row_valid:
        prefix = pl.max(first - DSPARK_WINDOW, 0)
        visible = first - prefix + DSPARK_QUERY_WIDTH
        first_page = prefix // BLOCK_SIZE
        page_count = (first + DSPARK_QUERY_WIDTH - 1) // BLOCK_SIZE - first_page + 1
        pages = pl.create_tile([1, 8], dtype=pl.INT32, target_memory=pl.Mem.Vec)
        for offset in pl.range(page_count):
            page = (first_page + offset) % table_blocks
            physical = pl.read(block_tables, [layer, request, page])
            pl.tile.write(pages, [0, offset], physical)
        page_table = pl.reshape(pages, [8])
        prefix_u = pl.cast(prefix, pl.UINT32)
        visible_u = pl.cast(visible, pl.UINT32)
        first_page_u = pl.cast(first_page, pl.UINT32)
        with pl.reg_scope():
            r_full = pl.reg.full_mask(lanes=64)
            r_lane = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
            r_low = pl.reg.broadcast(BLOCK_SIZE - 1, lanes=64, dtype=pl.UINT32)
            r_first_page = pl.reg.broadcast(first_page_u, lanes=64, dtype=pl.UINT32)
            r_empty = pl.reg.broadcast(-1, lanes=64, dtype=pl.INT32)
            for segment in pl.hardware_loop(DSPARK_SWA_INDEX_WIDTH // 64):
                r_column = pl.reg.adds(r_lane, pl.cast(segment * 64, pl.UINT32), r_full)
                r_position = pl.reg.adds(r_column, prefix_u, r_full)
                r_page = pl.reg.shift_rights(r_position, 7, r_full)
                r_page = pl.reg.sub(r_page, r_first_page, r_full)
                r_valid = pl.reg.compares(r_column, visible_u, r_full, predicate="lt")
                r_physical = pl.reg.gather(page_table, r_page, r_valid)
                r_base = pl.reg.muls(r_physical, BLOCK_SIZE, r_full)
                r_offset_u = pl.reg.bitwise_and(r_position, r_low, r_full)
                r_offset_i = pl.reg.interpret_cast(r_offset_u, dtype=pl.INT32)
                r_slot = pl.reg.add(r_base, r_offset_i, r_full)
                r_result = pl.reg.select(r_valid, r_slot, r_empty)
                _written = pl.reg.store(indices, segment * 64, r_result)
    slot = pl.cast(-1, pl.INT64)
    if row_valid:
        position = first + row % DSPARK_QUERY_WIDTH
        page = position // BLOCK_SIZE % table_blocks
        physical = pl.read(block_tables, [layer, request, page])
        slot = pl.cast(physical * BLOCK_SIZE + position % BLOCK_SIZE, pl.INT64)
    slot_tile = pl.tile.create([1, 4], pl.INT64)
    pl.tile.write(slot_tile, [0, 0], slot)
    pl.store(pl.set_validshape(slot_tile, 1, 1), [layer, row], padded_slots)
    pl.store(pl.reshape(indices, [1, DSPARK_SWA_INDEX_WIDTH]), [layer * MOE_TOKENS + row, 0], flat_indices)
    if layer == 0:
        cos = pl.full([1, ROPE_DIM // 2], dtype=pl.FP32, value=0.0)
        sin = pl.full([1, ROPE_DIM // 2], dtype=pl.FP32, value=0.0)
        if row < rope_limit:
            cos = query_rope_cos[row : row + 1, :]
            sin = query_rope_sin[row : row + 1, :]
        rope_cos[row : row + 1, :] = cos
        rope_sin[row : row + 1, :] = sin


@pl.jit.inline(auto_scope=False)
def dspark_metadata(
    anchor_ids: pl.Tensor[[B_DYN], pl.INT64],
    first_query_positions: pl.Tensor[[B_DYN], pl.INT32],
    block_tables: pl.Tensor[[DSPARK_DRAFT_LAYERS, B_DYN, TABLE_DYN], pl.INT32],
    query_rope_cos: pl.Tensor[[DSPARK_QUERY_T_DYN, ROPE_DIM // 2], pl.FP32],
    query_rope_sin: pl.Tensor[[DSPARK_QUERY_T_DYN, ROPE_DIM // 2], pl.FP32],
    padded_ids: pl.Out[pl.Tensor[[MOE_TOKENS], pl.INT64]],
    padded_slots: pl.Out[pl.Tensor[[DSPARK_DRAFT_LAYERS, MOE_TOKENS], pl.INT64]],
    padded_indices: pl.Out[pl.Tensor[[DSPARK_DRAFT_LAYERS, MOE_TOKENS, DSPARK_SWA_INDEX_WIDTH], pl.INT32]],
    rope_cos: pl.Out[pl.Tensor[[MOE_TOKENS, ROPE_DIM // 2], pl.FP32]],
    rope_sin: pl.Out[pl.Tensor[[MOE_TOKENS, ROPE_DIM // 2], pl.FP32]],
):
    """Build query metadata and gather the local page numbers for each draft row."""
    batch = pl.tensor.dim(anchor_ids, 0)
    table_blocks = pl.tensor.dim(block_tables, 2)
    flat_padded_ids = pl.reshape(padded_ids, [1, MOE_TOKENS])
    flat_indices = pl.reshape(padded_indices, [DSPARK_DRAFT_LAYERS * MOE_TOKENS, DSPARK_SWA_INDEX_WIDTH])
    for work in pl.spmd(MOE_TOKENS * DSPARK_DRAFT_LAYERS, name_hint="dspark_metadata"):
        layer = work % DSPARK_DRAFT_LAYERS
        row = work // DSPARK_DRAFT_LAYERS
        request = row // DSPARK_QUERY_WIDTH
        first = pl.cast(0, pl.INT32)
        if request < batch:
            first = pl.read(first_query_positions, [request])
        row_valid = first > 0 and table_blocks >= MIN_DRAFT_TABLE_PAGES
        _build_draft_row_meta(
            row_valid, first, table_blocks, layer, request, row,
            block_tables, padded_slots, flat_indices,
            query_rope_cos, query_rope_sin, rope_cos, rope_sin, batch * DSPARK_QUERY_WIDTH,
        )
        if layer == 0:
            token = pl.cast(0, pl.INT64)
            if row_valid:
                token = pl.cast(DSPARK_NOISE_TOKEN_ID, pl.INT64)
                if row % DSPARK_QUERY_WIDTH == 0:
                    token = pl.read(anchor_ids, [request])
            token_tile = pl.tile.create([1, 4], pl.INT64)
            pl.tile.write(token_tile, [0, 0], token)
            pl.store(pl.set_validshape(token_tile, 1, 1), [0, row], flat_padded_ids)
    return padded_ids, padded_slots, padded_indices, rope_cos, rope_sin


@pl.jit.inline(auto_scope=False)
def dspark_metadata_and_embed_tp8(
    anchor_ids: pl.Tensor[[B_DYN], pl.INT64],
    first_query_positions: pl.Tensor[[B_DYN], pl.INT32],
    block_tables: pl.Tensor[[DSPARK_DRAFT_LAYERS, B_DYN, TABLE_DYN], pl.INT32],
    query_rope_cos: pl.Tensor[[DSPARK_QUERY_T_DYN, ROPE_DIM // 2], pl.FP32],
    query_rope_sin: pl.Tensor[[DSPARK_QUERY_T_DYN, ROPE_DIM // 2], pl.FP32],
    context_slots: pl.Tensor[[DSPARK_DRAFT_LAYERS, T_DYN], pl.INT64],
    context_rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    context_rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    embed_weight: pl.Tensor[[VOCAB_PER_TP, D], pl.BF16],
    padded_slots: pl.Tensor[[DSPARK_DRAFT_LAYERS, MOE_TOKENS], pl.INT64],
    padded_indices: pl.Tensor[[DSPARK_DRAFT_LAYERS, MOE_TOKENS, DSPARK_SWA_INDEX_WIDTH], pl.INT32],
    rope_cos: pl.Tensor[[MOE_TOKENS, ROPE_DIM // 2], pl.FP32],
    rope_sin: pl.Tensor[[MOE_TOKENS, ROPE_DIM // 2], pl.FP32],
    x_hc: pl.Tensor[[MOE_TOKENS, HC_MULT, D], pl.FP32],
    pre_mix: pl.Tensor[[MOE_TOKENS, HC_MULT], pl.FP32],
    attention_hidden: pl.Tensor[[MOE_TOKENS, HC_MULT, D], pl.FP32],
    mesh_window: pld.DistributedTensor,
    mesh_signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    pack_context: pl.constexpr = False,
):
    """Publish draft metadata, embeddings and padded HC rows in one TP8 task."""
    table_blocks = pl.tensor.dim(block_tables, 2)
    flat_indices = pl.reshape(padded_indices, [DSPARK_DRAFT_LAYERS * MOE_TOKENS, DSPARK_SWA_INDEX_WIDTH])
    flat_x = pl.reshape(x_hc, [MOE_TOKENS * HC_MULT, D])
    flat_hidden = pl.reshape(attention_hidden, [MOE_TOKENS * HC_MULT, D])
    bank = pl.cast((epoch - 1) % 2, pl.INDEX)
    lane = bank * (TP_SIZE * T_PAD)
    expected = pl.cast(((epoch + 1) // 2) * (TP_SIZE - 1), pl.INT32)
    # The context slots and both public rotary tables share the metadata owners.
    with pl.spmd(EMBED_WORKERS, name_hint="dspark_prolog_embed"):
        v = pl.tile.get_block_idx()
        first = pl.read(first_query_positions, [0])
        valid = first > 0 and table_blocks >= MIN_DRAFT_TABLE_PAGES
        if v < TP_SIZE - 1:
            peer = v
            if v >= rank:
                peer = v + 1
            id0 = pl.cast(0, pl.INT64)
            id1 = pl.cast(0, pl.INT64)
            if valid:
                id0 = pl.read(anchor_ids, [0])
                id1 = pl.cast(DSPARK_NOISE_TOKEN_ID, pl.INT64)
            my_row = lane + pl.cast(rank, pl.INDEX) * T_PAD
            local0 = id0 - pl.cast(rank, pl.INT64) * VOCAB_PER_TP
            if id0 >= 0 and local0 >= 0 and local0 < VOCAB_PER_TP:
                pld.tensor.put(
                    dst=mesh_window, peer=peer, src=embed_weight,
                    dst_offsets=[my_row, 0], src_offsets=[pl.cast(local0, pl.INDEX), 0],
                    shape=[1, D], chunk_rows=1, chunk_cols=2560,
                )
            local1 = id1 - pl.cast(rank, pl.INT64) * VOCAB_PER_TP
            if id1 >= 0 and local1 >= 0 and local1 < VOCAB_PER_TP:
                pld.tensor.put(
                    dst=mesh_window, peer=peer, src=embed_weight,
                    dst_offsets=[my_row + 1, 0], src_offsets=[pl.cast(local1, pl.INDEX), 0],
                    shape=[1, D], chunk_rows=1, chunk_cols=2560,
                )
            for idx_g in pl.unroll(MESH_ROW_GROUPS):
                pld.system.notify(
                    target=mesh_signal, peer=peer, offsets=[bank * MESH_ROW_GROUPS + idx_g, 0],
                    value=1, op=pld.NotifyOp.AtomicAdd,
                )
        elif v < 16:
            for work in pl.range(v - (TP_SIZE - 1), MOE_TOKENS * DSPARK_DRAFT_LAYERS, 16 - (TP_SIZE - 1)):
                layer = work % DSPARK_DRAFT_LAYERS
                row = work // DSPARK_DRAFT_LAYERS
                request = row // DSPARK_QUERY_WIDTH
                # Rows 0..7 carry queries and padding. In the grouped path
                # rows 8..15 carry the target rows into the layer-zero join.
                if pack_context and row >= 8:
                    ctx = row - 8
                    slot_tile = pl.tile.create([1, 4], pl.INT64)
                    pl.tile.write(slot_tile, [0, 0], pl.read(context_slots, [layer, ctx]))
                    pl.store(pl.set_validshape(slot_tile, 1, 1), [layer, row], padded_slots)
                    if layer == 0:
                        rope_cos[row : row + 1, :] = context_rope_cos[ctx : ctx + 1, :]
                        rope_sin[row : row + 1, :] = context_rope_sin[ctx : ctx + 1, :]
                else:
                    _build_draft_row_meta(
                        request == 0 and valid, first, table_blocks, layer, pl.cast(0, pl.INDEX), row,
                        block_tables, padded_slots, flat_indices,
                        query_rope_cos, query_rope_sin, rope_cos, rope_sin, DSPARK_QUERY_WIDTH,
                    )
        else:
            packer = v - 16
            id0 = pl.cast(0, pl.INT64)
            id1 = pl.cast(0, pl.INT64)
            if valid:
                id0 = pl.read(anchor_ids, [0])
                id1 = pl.cast(DSPARK_NOISE_TOKEN_ID, pl.INT64)
            owner0 = pl.cast(-1, pl.INT32)
            if id0 >= 0 and id0 < VOCAB:
                owner0 = pl.cast(id0 // VOCAB_PER_TP, pl.INT32)
            owner1 = pl.cast(-1, pl.INT32)
            if id1 >= 0 and id1 < VOCAB:
                owner1 = pl.cast(id1 // VOCAB_PER_TP, pl.INT32)
            pld.system.wait(
                signal=mesh_signal, offsets=[bank * MESH_ROW_GROUPS + MESH_ROW_GROUPS - 1, 0],
                expected=expected, cmp=pld.WaitCmp.Ge,
            )
            zero_pad = pl.tile.full([(MOE_TOKENS - DRAFT_T) * HC_MULT, MESH_REDUCE_TILE], dtype=pl.FP32, value=0.0)
            for strip in pl.range(packer, D // MESH_REDUCE_TILE, EMBED_WORKERS - 16):
                d0 = strip * MESH_REDUCE_TILE
                row0_bf = pl.tile.full([1, MESH_REDUCE_TILE], dtype=pl.BF16, value=0.0)
                if owner0 == rank:
                    local0_idx = pl.cast(id0 - pl.cast(rank, pl.INT64) * VOCAB_PER_TP, pl.INDEX)
                    row0_bf = pl.load(embed_weight, [local0_idx, d0], [1, MESH_REDUCE_TILE])
                elif owner0 >= 0:
                    row0_bf = pl.load(mesh_window, [lane + pl.cast(owner0, pl.INDEX) * T_PAD, d0], [1, MESH_REDUCE_TILE])
                row1_bf = pl.tile.full([1, MESH_REDUCE_TILE], dtype=pl.BF16, value=0.0)
                if owner1 == rank:
                    local1_idx = pl.cast(id1 - pl.cast(rank, pl.INT64) * VOCAB_PER_TP, pl.INDEX)
                    row1_bf = pl.load(embed_weight, [local1_idx, d0], [1, MESH_REDUCE_TILE])
                elif owner1 >= 0:
                    row1_bf = pl.load(mesh_window, [lane + pl.cast(owner1, pl.INDEX) * T_PAD + 1, d0], [1, MESH_REDUCE_TILE])
                row0_f32 = pl.cast(row0_bf, pl.FP32)
                row1_f32 = pl.cast(row1_bf, pl.FP32)
                anchor_rows = pl.tile.full([HC_MULT, MESH_REDUCE_TILE], dtype=pl.FP32, value=0.0)
                noise_rows = pl.tile.full([(DRAFT_T - 1) * HC_MULT, MESH_REDUCE_TILE], dtype=pl.FP32, value=0.0)
                anchor_rows = pl.tile.col_expand(anchor_rows, row0_f32)
                noise_rows = pl.tile.col_expand(noise_rows, row1_f32)
                pl.store(anchor_rows, [0, d0], flat_x)
                pl.store(noise_rows, [HC_MULT, d0], flat_x)
                pl.store(zero_pad, [DRAFT_T * HC_MULT, d0], flat_x)
                pl.store(zero_pad, [DRAFT_T * HC_MULT, d0], flat_hidden)
            if packer == 0:
                mix = pl.tile.full([1, 8], dtype=pl.FP32, value=0.0)
                pl.write(mix, [0, 0], pl.cast(1.0, pl.FP32))
                row_mix = pl.set_validshape(mix, 1, HC_MULT)
                for r in pl.range(MOE_TOKENS):
                    pl.store(row_mix, [r, 0], pre_mix)


@pl.jit.inline(auto_scope=False)
def dspark_drafter(
    target_hidden: pl.Tensor[[T_DYN, MAIN_IN], pl.BF16],
    main_proj_weight: pl.Tensor[[MAIN_IN, D], pl.FP8E4M3FN],
    main_proj_scale: pl.Tensor[[MAIN_IN // MX_GROUP, D], pl.FP8E8M0],
    main_norm_weight: pl.Tensor[[D], pl.BF16],
    num_sampled: pl.Tensor[[B_DYN], pl.INT32],
    last_sampled: pl.Tensor[[B_DYN], pl.INT64],
    next_prefill_tokens: pl.Tensor[[B_DYN], pl.INT64],
    anchor_ids: pl.Tensor[[B_DYN], pl.INT64],
    first_query_positions: pl.Tensor[[B_DYN], pl.INT32],
    block_tables: pl.Tensor[[DSPARK_DRAFT_LAYERS, B_DYN, TABLE_DYN], pl.INT32],
    context_slots: pl.Tensor[[DSPARK_DRAFT_LAYERS, T_DYN], pl.INT64],
    context_rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    context_rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    query_rope_cos: pl.Tensor[[DSPARK_QUERY_T_DYN, ROPE_DIM // 2], pl.FP32],
    query_rope_sin: pl.Tensor[[DSPARK_QUERY_T_DYN, ROPE_DIM // 2], pl.FP32],
    embedding_weight: pl.Tensor[[VOCAB_PER_TP, D], pl.BF16],
    hc_attn_fn: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, 3], pl.FP32],
    hc_attn_base: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D], pl.BF16],
    wq_a: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D, Q_LORA], pl.FP8E4M3FN],
    wq_a_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D // MX_GROUP, Q_LORA], pl.FP8E8M0],
    q_norm_weight: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN],
    wq_b_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, Q_LORA // MX_GROUP, LOCAL_H * HEAD_DIM], pl.FP8E8M0],
    wkv: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D, HEAD_DIM], pl.FP8E4M3FN],
    wkv_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D // MX_GROUP, HEAD_DIM], pl.FP8E8M0],
    kv_norm_weight: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, LOCAL_O_GROUPS * O_GROUP_IN, O_LORA], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, LOCAL_O_GROUPS * O_GROUP_IN // MX_GROUP, O_LORA], pl.FP8E8M0],
    wo_b: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, LOCAL_O_WIDTH, D], pl.FP8E4M3FN],
    wo_b_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, LOCAL_O_WIDTH // MX_GROUP, D], pl.FP8E8M0],
    window_cache: pl.InOut[pl.Tensor[[DSPARK_DRAFT_LAYERS, C.ORI_BLOCKS_DYN, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    hc_ffn_fn: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, 3], pl.FP32],
    hc_ffn_base: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, MIX_HC], pl.FP32],
    ffn_norm_weight: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D], pl.BF16],
    gate_weight: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, N_EXPERTS, D], pl.BF16],
    correction_bias: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, N_EXPERTS], pl.FP32],
    routed_w13: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE * N_EXPERTS, ROUTED_W13_PANELS, 2, D // 2, ROUTED_W13_PANEL_BYTES], pl.UINT8],
    routed_w13_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE * N_EXPERTS, (D // MX_GROUP) * (2 * W2_K)], pl.FP8E8M0],
    routed_w2: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, N_EXPERTS, ROUTED_W2_PANELS, W2_K, ROUTED_W2_PANEL_BYTES], pl.UINT8],
    routed_w2_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE * N_EXPERTS, (W2_K // MX_GROUP) * D], pl.FP8E8M0],
    shared_w1: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D, MOE_INTER], pl.FP8E4M3FN],
    shared_w1_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D // MX_GROUP, MOE_INTER], pl.FP8E8M0],
    shared_w2: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, W2_K, D], pl.FP8E4M3FN],
    shared_w2_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, W2_K // MX_GROUP, D], pl.FP8E8M0],
    shared_w3: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D, MOE_INTER], pl.FP8E4M3FN],
    shared_w3_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D // MX_GROUP, MOE_INTER], pl.FP8E8M0],
    draft_x_hc: pl.Out[pl.Tensor[[MOE_TOKENS, HC_MULT, D], pl.FP32]],
    draft_pre_mix: pl.Out[pl.Tensor[[MOE_TOKENS, HC_MULT], pl.FP32]],
    mesh_window: pld.DistributedTensor,
    mesh_signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32],
    proj_after: pl.Scalar[pl.TASK_ID],
    defer_final_mesh: pl.constexpr = False,
    context_workspace: pl.Tensor[[DSPARK_CTX_WS_BYTES], pl.UINT8] = None,
    context_ready: pl.Scalar[pl.TASK_ID] = None,
    precomputed_context: pl.constexpr = False,
    tap_accept: pl.constexpr = False,
    bound_workspace: pl.Tensor[[DRAFT_BOUND_BYTES], pl.UINT8] = None,
    tap_cos: pl.Tensor[[DRAFT_ROPE_ROWS_DYN, ROPE_DIM // 2], pl.FP32] = None,
    tap_sin: pl.Tensor[[DRAFT_ROPE_ROWS_DYN, ROPE_DIM // 2], pl.FP32] = None,
):
    """Compose three draft layers and publish their final HC state and coefficients."""
    if tap_accept:
        tap_cos.bind_dynamic(0, DRAFT_ROPE_ROWS_DYN)
        tap_sin.bind_dynamic(0, DRAFT_ROPE_ROWS_DYN)
    target_hidden.bind_dynamic(0, T_DYN)
    context_slots.bind_dynamic(1, T_DYN)
    context_rope_cos.bind_dynamic(0, T_DYN)
    context_rope_sin.bind_dynamic(0, T_DYN)
    query_rope_cos.bind_dynamic(0, DSPARK_QUERY_T_DYN)
    query_rope_sin.bind_dynamic(0, DSPARK_QUERY_T_DYN)
    num_sampled.bind_dynamic(0, B_DYN)
    last_sampled.bind_dynamic(0, B_DYN)
    next_prefill_tokens.bind_dynamic(0, B_DYN)
    anchor_ids.bind_dynamic(0, B_DYN)
    first_query_positions.bind_dynamic(0, B_DYN)
    block_tables.bind_dynamic(1, B_DYN)
    block_tables.bind_dynamic(2, TABLE_DYN)
    window_cache.bind_dynamic(1, C.ORI_BLOCKS_DYN)
    context_tokens = pl.tensor.dim(target_hidden, 0)
    if precomputed_context:
        ctx_ws = context_workspace
        group_ready = context_ready
    else:
        ctx_ws = pl.create_tensor([DSPARK_CTX_WS_BYTES], dtype=pl.UINT8)
        group_ready = pl.system.task_invalid()
    if tap_accept:
        draft_workspace = bound_workspace
    else:
        draft_workspace = pl.create_tensor([DRAFT_GROUP_BYTES], dtype=pl.UINT8)
    if FUSE_DSPARK_TP8 and DECODE_BATCH == 1:
        # Without an inline tap, context projections are independent of acceptance.
        # Only publication consumes the final context slots and rotary tables.
        ctx_tail_args = pl.create_tensor([96 * 32 * 8], dtype=pl.UINT8)
        ctx_quant_args = pl.create_tensor([96 * 32 * 8], dtype=pl.UINT8)
        dummy_win = pl.create_tensor([1], dtype=pl.UINT8)
        ctx_tokens_i32 = pl.cast(context_tokens, pl.INT32)
        bank_i32 = pl.cast(DRAFT_WEIGHT_BANK_SIZE, pl.INT32)
        if precomputed_context and GROUP_DRAFT and defer_final_mesh and not tap_accept:
            with pl.spmd(DSPARK_DRAFT_LAYERS, name_hint="bind_draft_weights"):
                bind_reuse_weights(
                    ffn_norm_weight, hc_ffn_fn, hc_ffn_scale, hc_ffn_base,
                    gate_weight, correction_bias, routed_w13, routed_w13_scale,
                    routed_w2, routed_w2_scale,
                    shared_w1, shared_w1_scale, shared_w2, shared_w2_scale,
                    shared_w3, shared_w3_scale,
                    draft_workspace, DRAFT_WEIGHT_BANK_SIZE, DSPARK_ATTN_WORKSPACE_BYTES,
                )
        # Quantize target_hidden as soon as L37-L39 capture finishes (no HBM contention with LM head);
        # keep main_proj gated on proj_after so it never competes with Target LM head's HBM-bound Cubes.
        if not precomputed_context:
            if GROUP_DRAFT and defer_final_mesh:
                with pl.spmd(40, name_hint="mega_dspark_ctx_quant_bind"):
                    mega_dspark_ctx_quant_bind_tp8(
                        ffn_norm_weight, hc_ffn_fn, hc_ffn_scale, hc_ffn_base,
                        gate_weight, correction_bias, routed_w13, routed_w13_scale,
                        routed_w2, routed_w2_scale, shared_w1, shared_w1_scale,
                        shared_w2, shared_w2_scale, shared_w3, shared_w3_scale,
                        target_hidden, main_norm_weight, kv_norm_weight,
                        ctx_ws, ctx_quant_args, draft_workspace, ctx_tokens_i32, bank_i32,
                    )
            else:
                with pl.spmd(40, name_hint="dspark_ctx_quant"):
                    mega_dspark_ctx_aiv_tp8(
                        target_hidden, main_norm_weight, kv_norm_weight,
                        main_norm_weight, main_norm_weight, main_norm_weight,
                        dummy_win, ctx_ws, ctx_tokens_i32, bank_i32, 0,
                    )
        if GROUP_DRAFT and precomputed_context and not defer_final_mesh:
            with pl.spmd(24, name_hint="dspark_ctx_window_publish", deps=[context_ready], sync_start=True):
                mega_dspark_ctx_aiv_tp8(
                    target_hidden, main_norm_weight, kv_norm_weight,
                    context_rope_cos, context_rope_sin, context_slots,
                    window_cache, ctx_ws, ctx_tokens_i32, bank_i32, 3,
                )
        elif GROUP_DRAFT and not precomputed_context:
            with pl.spmd(32, name_hint="mega_dspark_ctx_group", deps=[proj_after], sync_start=True) as ctx_done:
                mega_dspark_ctx_group_tp8(
                    main_proj_weight, main_proj_scale, wkv, wkv_scale,
                    main_norm_weight, main_norm_weight, main_norm_weight,
                    ctx_ws, ctx_tokens_i32, bank_i32, 2,
                )
            group_ready = ctx_done
            if not defer_final_mesh:
                with pl.spmd(24, name_hint="dspark_ctx_window_publish", deps=[proj_after], sync_start=True):
                    mega_dspark_ctx_aiv_tp8(
                        target_hidden, main_norm_weight, kv_norm_weight,
                        context_rope_cos, context_rope_sin, context_slots,
                        window_cache, ctx_ws, ctx_tokens_i32, bank_i32, 3,
                    )
        elif not GROUP_DRAFT:
            with pl.spmd(32, name_hint="dspark_ctx_main_proj", deps=[proj_after]):
                mega_dspark_ctx_aic_tp8(
                    main_proj_weight, main_proj_scale, wkv, wkv_scale,
                    main_norm_weight, main_norm_weight, main_norm_weight,
                    ctx_ws, ctx_tokens_i32, bank_i32, 0,
                )
            with pl.spmd(8, name_hint="dspark_ctx_rms_norm"):
                mega_dspark_ctx_aiv_tp8(
                    target_hidden, main_norm_weight, kv_norm_weight,
                    main_norm_weight, main_norm_weight, main_norm_weight,
                    dummy_win, ctx_ws, ctx_tokens_i32, bank_i32, 1,
                )
            with pl.spmd(24, name_hint="dspark_ctx_kv_proj3"):
                mega_dspark_ctx_aic_tp8(
                    main_proj_weight, main_proj_scale, wkv, wkv_scale,
                    main_norm_weight, main_norm_weight, main_norm_weight,
                    ctx_ws, ctx_tokens_i32, bank_i32, 1,
                )
        if not GROUP_DRAFT:
            with pl.spmd(24, name_hint="dspark_ctx_win_pub3"):
                mega_dspark_ctx_aiv_tp8(
                    target_hidden, main_norm_weight, kv_norm_weight,
                    context_rope_cos, context_rope_sin, context_slots,
                    window_cache, ctx_ws, ctx_tokens_i32, bank_i32, 3,
                )
    else:
        main_x = pl.create_tensor([context_tokens, D], dtype=pl.BF16)
        projected = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
        dspark_proj(target_hidden, main_proj_weight, main_proj_scale, projected, context_tokens, proj_after)
        rms_norm(projected, main_norm_weight, main_x, context_tokens, width=D, zero_tail=False)

        context_payload, context_scales = qkv_quant(main_x, context_tokens)
        for layer in pl.range(DSPARK_DRAFT_LAYERS):
            weight_layer = layer % DRAFT_WEIGHT_BANK_SIZE
            layer_wkv_scale: pl.Tensor[[D // MX_GROUP, HEAD_DIM], pl.FP8E8M0] = wkv_scale[weight_layer]
            dspark_context_kv(
                context_payload, context_scales,
                wkv[weight_layer], layer_wkv_scale, kv_norm_weight[weight_layer],
                context_rope_cos, context_rope_sin,
                context_slots[layer], window_cache[layer],
                context_tokens,
            )

    # MOE_TOKENS must cover batch * DSPARK_QUERY_WIDTH query rows.
    padded_slots = pl.create_tensor([DSPARK_DRAFT_LAYERS, MOE_TOKENS], dtype=pl.INT64)
    padded_indices = pl.create_tensor([DSPARK_DRAFT_LAYERS, MOE_TOKENS, DSPARK_SWA_INDEX_WIDTH], dtype=pl.INT32)
    rope_cos = pl.create_tensor([MOE_TOKENS, ROPE_DIM // 2], dtype=pl.FP32)
    rope_sin = pl.create_tensor([MOE_TOKENS, ROPE_DIM // 2], dtype=pl.FP32)
    pre_mix = pl.reshape(draft_pre_mix, [MOE_TOKENS, HC_MULT])
    x_hc = pl.reshape(draft_x_hc, [MOE_TOKENS, HC_MULT, D])
    attention_hidden = pl.create_tensor([MOE_TOKENS, HC_MULT, D], dtype=pl.FP32)
    if FUSE_DSPARK_TP8 and DECODE_BATCH == 1:
        if not tap_accept:
            dspark_metadata_and_embed_tp8(
                anchor_ids, first_query_positions, block_tables, query_rope_cos, query_rope_sin,
                context_slots, context_rope_cos, context_rope_sin,
                embedding_weight, padded_slots, padded_indices, rope_cos, rope_sin,
                x_hc, pre_mix, attention_hidden, mesh_window, mesh_signal, rank, 82,
                pack_context=GROUP_DRAFT and defer_final_mesh,
            )
    else:
        padded_ids = pl.create_tensor([MOE_TOKENS], dtype=pl.INT64)
        dspark_metadata(
            anchor_ids, first_query_positions, block_tables, query_rope_cos, query_rope_sin,
            padded_ids, padded_slots, padded_indices, rope_cos, rope_sin,
        )
        tp_embedding(padded_ids, embedding_weight, x_hc, pre_mix,
                     mesh_window, mesh_signal, rank, 82, DRAFT_T)

    batch = pl.tensor.dim(num_sampled, 0)
    if FUSE_DSPARK_TP8:
        if DECODE_BATCH != 1:
            clear_hc_padding(attention_hidden, DRAFT_T)
        win_ctx = pld.get_comm_ctx(mesh_window)
        sig_ctx = pld.get_comm_ctx(mesh_signal)
        partial_bf16 = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
        attn_hc_mix = pl.create_tensor([6 * T_PAD, HC_MULT], dtype=pl.FP32)
        moe_hc_mix = pl.create_tensor([6 * T_PAD, HC_MULT], dtype=pl.FP32)
        if GROUP_DRAFT and defer_final_mesh:
            if tap_accept:
                # The head publishes D0's accepted window in ctx_ws. The shared
                # InOut views then order D1 and D2 through the preceding layer.
                for layer in pl.unroll(DSPARK_DRAFT_LAYERS):
                    layer_id = pl.cast(layer, pl.INT32)
                    attn_window, attn_signal = mesh_local_buffers(mesh_window, mesh_signal)
                    with pl.spmd(
                        32, name_hint="mega_dspark_group_embed_tp8", sync_start=True, allow_early_resolve=True,
                    ):
                        mega_dspark_group_embed_tp8(
                            attn_norm_weight, hc_attn_fn, hc_attn_scale, hc_attn_base,
                            wq_a, wq_a_scale, q_norm_weight, block_tables, tap_cos, tap_sin,
                            wq_b, wq_b_scale, context_slots, context_rope_cos, context_rope_sin,
                            query_rope_cos, query_rope_sin, rope_cos, rope_sin,
                            padded_slots, padded_indices, window_cache, attn_window, attn_signal,
                            partial_bf16, x_hc, pre_mix, attn_hc_mix, draft_workspace, ctx_ws,
                            attention_hidden, moe_hc_mix, win_ctx, sig_ctx, rank, DRAFT_WEIGHT_BANK_SIZE, layer_id,
                        )
            else:
                for layer in pl.unroll(DSPARK_DRAFT_LAYERS):
                    layer_id = pl.cast(layer, pl.INT32)
                    attn_window, attn_signal = mesh_local_buffers(mesh_window, mesh_signal)
                    with pl.spmd(
                        32, name_hint="mega_dspark_group_tp8", deps=[group_ready],
                        sync_start=True, allow_early_resolve=True,
                    ):
                        mega_dspark_group_tp8(
                            attn_norm_weight, hc_attn_fn, hc_attn_scale, hc_attn_base,
                            wq_a, wq_a_scale, q_norm_weight, wq_b, wq_b_scale, wkv, wkv_scale, kv_norm_weight,
                            attn_sink, wo_a, wo_a_scale, wo_b, wo_b_scale, rope_cos, rope_sin,
                            padded_slots, padded_indices, window_cache, attn_window, attn_signal,
                            partial_bf16, x_hc, pre_mix, attn_hc_mix, draft_workspace, ctx_ws,
                            attention_hidden, moe_hc_mix, win_ctx, sig_ctx, rank, DRAFT_WEIGHT_BANK_SIZE, layer_id,
                        )
        else:
            moe_workspace = pl.create_tensor([DSPARK_MOE_WORKSPACE_BYTES], dtype=pl.UINT8)
            layer0_x_hc = pl.create_tensor([MOE_TOKENS, HC_MULT, D], dtype=pl.FP32)
            attn_workspace = pl.create_tensor([DSPARK_ATTN_WORKSPACE_BYTES], dtype=pl.UINT8)
            attn_pre = attn_hc_mix[0:T_PAD, :]
            attn_post = attn_hc_mix[T_PAD : 2 * T_PAD, :]
            attn_comb = pl.reshape(attn_hc_mix[2 * T_PAD : 6 * T_PAD, :], [T_PAD, HC_MULT, HC_MULT])

            for layer in pl.unroll(DSPARK_DRAFT_LAYERS):
                wl = layer % DRAFT_WEIGHT_BANK_SIZE
                # Layer 0 reads only the embedding pre-mix. Later layers consume all six blocks of MoE coefficients.
                attn_window, attn_signal = mesh_local_buffers(mesh_window, mesh_signal)
                if layer == 0:
                    with pl.spmd(32, name_hint="mega_dspark_attn_tp8", sync_start=True, allow_early_resolve=True):
                        mega_dspark_attn_tp8(
                            x_hc, pre_mix, attn_norm_weight[wl], hc_attn_fn[wl], hc_attn_scale[wl], hc_attn_base[wl],
                            wq_a[wl], wq_a_scale[wl], q_norm_weight[wl], wq_b[wl], wq_b_scale[wl],
                            wkv[wl], wkv_scale[wl], kv_norm_weight[wl], attn_sink[wl],
                            wo_a[wl], wo_a_scale[wl], wo_b[wl], wo_b_scale[wl],
                            rope_cos, rope_sin, padded_slots[layer], padded_indices[layer], window_cache[layer],
                            attn_window, attn_signal, partial_bf16, layer0_x_hc, attn_hc_mix, attn_workspace,
                            win_ctx, sig_ctx, rank, 82, DRAFT_T, 0,
                        )
                else:
                    with pl.spmd(32, name_hint="mega_dspark_attn_tp8", sync_start=True, allow_early_resolve=True):
                        mega_dspark_attn_tp8(
                            attention_hidden, moe_hc_mix, attn_norm_weight[wl], hc_attn_fn[wl], hc_attn_scale[wl],
                            hc_attn_base[wl], wq_a[wl], wq_a_scale[wl], q_norm_weight[wl], wq_b[wl], wq_b_scale[wl],
                            wkv[wl], wkv_scale[wl], kv_norm_weight[wl], attn_sink[wl],
                            wo_a[wl], wo_a_scale[wl], wo_b[wl], wo_b_scale[wl],
                            rope_cos, rope_sin, padded_slots[layer], padded_indices[layer], window_cache[layer],
                            attn_window, attn_signal, partial_bf16, x_hc, attn_hc_mix, attn_workspace,
                            win_ctx, sig_ctx, rank, pl.cast(82 + 2 * layer, pl.INT32), DRAFT_T, 1,
                        )

                expert_base = wl * N_EXPERTS
                moe_window, moe_signal = mesh_local_buffers(mesh_window, mesh_signal)
                with pl.spmd(32, name_hint="mega_dspark_moe_tp8", sync_start=True, allow_early_resolve=True):
                    mega_dspark_moe_tp8(
                        x_hc, attn_pre, attn_post, attn_comb,
                        ffn_norm_weight[wl], hc_ffn_fn[wl], hc_ffn_scale[wl], hc_ffn_base[wl],
                        gate_weight[wl], correction_bias[wl],
                        routed_w13[expert_base : expert_base + N_EXPERTS, :, :, :, :],
                        routed_w13_scale[expert_base : expert_base + N_EXPERTS, :],
                        routed_w2[wl], routed_w2_scale[expert_base : expert_base + N_EXPERTS, :],
                        shared_w1[wl], shared_w1_scale[wl], shared_w2[wl], shared_w2_scale[wl],
                        shared_w3[wl], shared_w3_scale[wl],
                        moe_window, moe_signal, attention_hidden, partial_bf16,
                        pre_mix, moe_hc_mix, moe_workspace,
                        win_ctx, sig_ctx, rank, pl.cast(83 + 2 * layer, pl.INT32), DRAFT_T, DRAFT_ROUTE_SLOTS,
                    )

        if not defer_final_mesh:
            moe_post = moe_hc_mix[T_PAD : 2 * T_PAD, :]
            moe_comb = pl.reshape(moe_hc_mix[2 * T_PAD : 6 * T_PAD, :], [T_PAD, HC_MULT, HC_MULT])
            dummy_collapsed = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
            dummy_sq = pl.create_tensor([T_PAD, D // HC_COL_TILE, HC_PARTIAL_STRIDE], dtype=pl.FP32)
            all_reduce_mesh_hc_post_collapse(
                partial_bf16, attention_hidden, moe_post, moe_comb, x_hc,
                mesh_window, mesh_signal, rank, 88, DRAFT_T,
                pre_mix, dummy_collapsed, dummy_sq, active_only=True, collapse=False,
            )
        return attention_hidden, partial_bf16, moe_hc_mix
    else:
        clear_hc_padding(attention_hidden, DRAFT_T)
        attn_collapsed = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
        attn_sq = pl.create_tensor([T_PAD, D // HC_COL_TILE, HC_PARTIAL_STRIDE], dtype=pl.FP32)
        moe_collapsed = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
        moe_sq = pl.create_tensor([T_PAD, D // HC_COL_TILE, HC_PARTIAL_STRIDE], dtype=pl.FP32)
        query_tokens = batch * DSPARK_QUERY_WIDTH
        for layer in pl.range(DSPARK_DRAFT_LAYERS):
            weight_layer = layer % DRAFT_WEIGHT_BANK_SIZE
            layer_wq_a_scale: pl.Tensor[[D // MX_GROUP, Q_LORA], pl.FP8E8M0] = wq_a_scale[weight_layer]
            layer_wq_b_scale: pl.Tensor[[Q_LORA // MX_GROUP, LOCAL_H * HEAD_DIM], pl.FP8E8M0] = wq_b_scale[weight_layer]
            layer_wkv_scale: pl.Tensor[[D // MX_GROUP, HEAD_DIM], pl.FP8E8M0] = wkv_scale[weight_layer]
            layer_wo_b_scale: pl.Tensor[[LOCAL_O_WIDTH // MX_GROUP, D], pl.FP8E8M0] = wo_b_scale[weight_layer]
            expert_base = weight_layer * N_EXPERTS
            layer_routed_w13 = pl.slice(routed_w13, [N_EXPERTS, ROUTED_W13_PANELS, 2, D // 2, ROUTED_W13_PANEL_BYTES], [expert_base, 0, 0, 0, 0])
            layer_routed_w13_scale: pl.Tensor[[N_EXPERTS, (D // MX_GROUP) * (2 * W2_K)], pl.FP8E8M0] = routed_w13_scale[expert_base : expert_base + N_EXPERTS, :]
            layer_routed_w2_scale: pl.Tensor[[N_EXPERTS, (W2_K // MX_GROUP) * D], pl.FP8E8M0] = routed_w2_scale[expert_base : expert_base + N_EXPERTS, :]
            layer_shared_w1_scale: pl.Tensor[[D // MX_GROUP, MOE_INTER], pl.FP8E8M0] = shared_w1_scale[weight_layer]
            layer_shared_w2_scale: pl.Tensor[[W2_K // MX_GROUP, D], pl.FP8E8M0] = shared_w2_scale[weight_layer]
            layer_shared_w3_scale: pl.Tensor[[D // MX_GROUP, MOE_INTER], pl.FP8E8M0] = shared_w3_scale[weight_layer]
            attention_pre_mix = pl.create_tensor([MOE_TOKENS, HC_MULT], dtype=pl.FP32)
            dspark_attn(
                x_hc, pre_mix,
                hc_attn_fn[weight_layer], hc_attn_scale[weight_layer], hc_attn_base[weight_layer], attn_norm_weight[weight_layer],
                wq_a[weight_layer], layer_wq_a_scale, q_norm_weight[weight_layer], wq_b[weight_layer], layer_wq_b_scale,
                wkv[weight_layer], layer_wkv_scale, kv_norm_weight[weight_layer], attn_sink[weight_layer],
                wo_a[weight_layer], wo_a_scale[weight_layer], wo_b[weight_layer], layer_wo_b_scale,
                rope_cos, rope_sin, padded_slots[layer], padded_indices[layer], window_cache[layer],
                attention_pre_mix, attention_hidden,
                query_tokens, mesh_window, mesh_signal, rank, 83 + 2 * layer,
                attn_collapsed, attn_sq, layer > 0, moe_collapsed, moe_sq,
            )

            moe_tp(
                attention_hidden, attention_pre_mix,
                hc_ffn_fn[weight_layer], hc_ffn_scale[weight_layer], hc_ffn_base[weight_layer],
                ffn_norm_weight[weight_layer],
                gate_weight[weight_layer], correction_bias[weight_layer],
                layer_routed_w13, layer_routed_w13_scale,
                routed_w2[weight_layer], layer_routed_w2_scale,
                shared_w1[weight_layer], layer_shared_w1_scale,
                shared_w2[weight_layer], layer_shared_w2_scale,
                shared_w3[weight_layer], layer_shared_w3_scale,
                pre_mix, x_hc,
                mesh_window, mesh_signal,
                rank, 84 + 2 * layer, query_tokens, N_EXPERTS, TOPK, DRAFT_T, DRAFT_ROUTE_SLOTS,
                moe_collapsed, moe_sq, attn_collapsed, attn_sq, layer + 1 < DSPARK_DRAFT_LAYERS, active_only=True,
                fuse_attn_mesh=False,
                x_hc_in=x_hc, attn_partial=moe_collapsed, attn_post_mix=attention_pre_mix, attn_residual_mix=moe_sq,
                moe_hc_mix=attention_pre_mix, skip_moe_mesh=False, projected=False, pair_workspace=draft_workspace,
            )
        return attention_hidden, moe_collapsed, pre_mix
