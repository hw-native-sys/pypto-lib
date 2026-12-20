# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""DeepSeek V4.1 DSpark projection, metadata, and three-layer drafter."""

import pypto.language as pl
import pypto.language.distributed as pld

from . import config as C
from .config import (
    B_DYN,
    BLOCK_SIZE,
    DRAFT_T,
    DRAFT_LOCAL_EXPERTS,
    DRAFT_MOE_PLACEMENT,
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
    SHARED_W2_K,
    W2_K,
    WINDOW_CACHE_BYTES,
)
from .config import DRAFT_EXPERTS as N_EXPERTS
from .config import MOE_INTER_LOCAL as MOE_INTER
from .dspark_attn import dspark_attn, dspark_context_kv
from .gemm import mx_projection_tile
from .hc import HC_COL_TILE, HC_PARTIAL_STRIDE, clear_hc_padding
from .moe_tp import moe_tp
from .qkv_proj_rope import qkv_quant
from .rmsnorm import rms_norm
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

MAIN_IN = DSPARK_DRAFT_LAYERS * D
DSPARK_WINDOW = FLASH.sliding_window


@pl.jit.inline(auto_scope=False)
def dspark_proj(
    target_hidden: pl.Tensor[[T_DYN, MAIN_IN], pl.BF16],
    main_proj_weight: pl.Tensor[[MAIN_IN, D], pl.FP8E4M3FN],
    main_proj_scale: pl.Tensor[[MAIN_IN // MX_GROUP, D], pl.FP8E8M0],
    projected: pl.Tensor[[T_PAD, D], pl.BF16],
    num_tokens: pl.Scalar[pl.INT32],
):
    payload = pl.create_tensor([16, MAIN_IN], dtype=pl.FP8E4M3FN)
    scales = pl.create_tensor([1, 16 * (MAIN_IN // 32)], dtype=pl.FP8E8M0)
    for block in pl.spmd(MAIN_IN // 256, name_hint="dspark_quant"):
        column = block * 256
        tile = pl.load(target_hidden, [0, column], [16, 256], valid_shape=[num_tokens, 256])
        padded = pl.set_validshape(pl.fillpad(tile, pad_value=pl.PadValue.zero), 16, 256)
        data, scale = pl.quant_mx(padded, group_axis=1, quant_scale_alg="ocp")
        pl.store(data, [0, column], payload)
        pl.store(pl.reshape(scale, [1, 128]), [0, block * 128], scales)
    weight_nz: pl.Tensor[[MAIN_IN, D], pl.FP8E4M3FN, pl.NZ] = main_proj_weight[:, :]
    for block in pl.spmd(D // 160, name_hint="dspark_proj"):
        acc = mx_projection_tile(
            payload, scales, weight_nz, main_proj_scale, 0, 0, block * 160,
            MAIN_IN, 384, 160, banks=1, batched_nz=False, scale_slot=0,
        )
        pl.store(acc, [0, block * 160], projected)
    return projected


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
        buffer = pl.tile.full([1, DSPARK_SWA_INDEX_WIDTH], dtype=pl.INT32, value=-1)
        buffer = pl.tile.move(buffer, target_memory=pl.Mem.Vec)
        indices = pl.reshape(buffer, [DSPARK_SWA_INDEX_WIDTH])
        if first > 0 and table_blocks >= MIN_DRAFT_TABLE_PAGES:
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
        if first > 0 and table_blocks >= MIN_DRAFT_TABLE_PAGES:
            position = first + row % DSPARK_QUERY_WIDTH
            page = position // BLOCK_SIZE % table_blocks
            physical = pl.read(block_tables, [layer, request, page])
            slot = pl.cast(physical * BLOCK_SIZE + position % BLOCK_SIZE, pl.INT64)
        slot_tile = pl.tile.create([1, 4], pl.INT64)
        pl.tile.write(slot_tile, [0, 0], slot)
        pl.store(pl.set_validshape(slot_tile, 1, 1), [layer, row], padded_slots)
        index_row = pl.reshape(indices, [1, DSPARK_SWA_INDEX_WIDTH])
        pl.store(index_row, [layer * MOE_TOKENS + row, 0], flat_indices)
        if layer == 0:
            token = pl.cast(0, pl.INT64)
            if first > 0 and table_blocks >= MIN_DRAFT_TABLE_PAGES:
                token = pl.cast(DSPARK_NOISE_TOKEN_ID, pl.INT64)
                if row % DSPARK_QUERY_WIDTH == 0:
                    token = pl.read(anchor_ids, [request])
            token_tile = pl.tile.create([1, 4], pl.INT64)
            pl.tile.write(token_tile, [0, 0], token)
            pl.store(pl.set_validshape(token_tile, 1, 1), [0, row], flat_padded_ids)
            cos = pl.full([1, ROPE_DIM // 2], dtype=pl.FP32, value=0.0)
            sin = pl.full([1, ROPE_DIM // 2], dtype=pl.FP32, value=0.0)
            if row < batch * DSPARK_QUERY_WIDTH:
                cos = query_rope_cos[row : row + 1, :]
                sin = query_rope_sin[row : row + 1, :]
            rope_cos[row : row + 1, :] = cos
            rope_sin[row : row + 1, :] = sin
    return padded_ids, padded_slots, padded_indices, rope_cos, rope_sin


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
    routed_w13: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE * DRAFT_LOCAL_EXPERTS, ROUTED_W13_PANELS, 2, D // 2, ROUTED_W13_PANEL_BYTES], pl.UINT8],
    routed_w13_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE * DRAFT_LOCAL_EXPERTS, (D // MX_GROUP) * (2 * W2_K)], pl.FP8E8M0],
    routed_w2: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, DRAFT_LOCAL_EXPERTS, ROUTED_W2_PANELS, W2_K, ROUTED_W2_PANEL_BYTES], pl.UINT8],
    routed_w2_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE * DRAFT_LOCAL_EXPERTS, (W2_K // MX_GROUP) * D], pl.FP8E8M0],
    shared_w1: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D, MOE_INTER], pl.FP8E4M3FN],
    shared_w1_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D // MX_GROUP, MOE_INTER], pl.FP8E8M0],
    shared_w2: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, SHARED_W2_K, D], pl.FP8E4M3FN],
    shared_w2_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, SHARED_W2_K // MX_GROUP, D], pl.FP8E8M0],
    shared_w3: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D, MOE_INTER], pl.FP8E4M3FN],
    shared_w3_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D // MX_GROUP, MOE_INTER], pl.FP8E8M0],
    draft_x_hc: pl.Out[pl.Tensor[[MOE_TOKENS, HC_MULT, D], pl.FP32]],
    draft_pre_mix: pl.Out[pl.Tensor[[MOE_TOKENS, HC_MULT], pl.FP32]],
    mesh_window: pld.DistributedTensor,
    mesh_signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32],
):
    """Compose three draft layers and publish their final HC state and coefficients."""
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
    main_x = pl.create_tensor([context_tokens, D], dtype=pl.BF16)
    projected = pl.create_tensor([T_PAD, D], dtype=pl.BF16)
    dspark_proj(target_hidden, main_proj_weight, main_proj_scale, projected, context_tokens)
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
    padded_ids = pl.create_tensor([MOE_TOKENS], dtype=pl.INT64)
    padded_slots = pl.create_tensor([DSPARK_DRAFT_LAYERS, MOE_TOKENS], dtype=pl.INT64)
    padded_indices = pl.create_tensor([DSPARK_DRAFT_LAYERS, MOE_TOKENS, DSPARK_SWA_INDEX_WIDTH], dtype=pl.INT32)
    rope_cos = pl.create_tensor([MOE_TOKENS, ROPE_DIM // 2], dtype=pl.FP32)
    rope_sin = pl.create_tensor([MOE_TOKENS, ROPE_DIM // 2], dtype=pl.FP32)
    pre_mix = pl.reshape(draft_pre_mix, [MOE_TOKENS, HC_MULT])
    dspark_metadata(
        anchor_ids, first_query_positions, block_tables, query_rope_cos, query_rope_sin,
        padded_ids, padded_slots, padded_indices, rope_cos, rope_sin,
    )
    x_hc = pl.reshape(draft_x_hc, [MOE_TOKENS, HC_MULT, D])
    tp_embedding(padded_ids, embedding_weight, x_hc, pre_mix,
                 mesh_window, mesh_signal, rank, 82, DRAFT_T)

    batch = pl.tensor.dim(num_sampled, 0)
    attention_hidden = pl.create_tensor([MOE_TOKENS, HC_MULT, D], dtype=pl.FP32)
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
        expert_base = weight_layer * DRAFT_LOCAL_EXPERTS
        layer_routed_w13 = pl.slice(routed_w13, [DRAFT_LOCAL_EXPERTS, ROUTED_W13_PANELS, 2, D // 2, ROUTED_W13_PANEL_BYTES], [expert_base, 0, 0, 0, 0])
        layer_routed_w13_scale: pl.Tensor[[DRAFT_LOCAL_EXPERTS, (D // MX_GROUP) * (2 * W2_K)], pl.FP8E8M0] = routed_w13_scale[expert_base : expert_base + DRAFT_LOCAL_EXPERTS, :]
        layer_routed_w2_scale: pl.Tensor[[DRAFT_LOCAL_EXPERTS, (W2_K // MX_GROUP) * D], pl.FP8E8M0] = routed_w2_scale[expert_base : expert_base + DRAFT_LOCAL_EXPERTS, :]
        layer_shared_w1_scale: pl.Tensor[[D // MX_GROUP, MOE_INTER], pl.FP8E8M0] = shared_w1_scale[weight_layer]
        layer_shared_w2_scale: pl.Tensor[[SHARED_W2_K // MX_GROUP, D], pl.FP8E8M0] = shared_w2_scale[weight_layer]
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
            rank, 84 + 2 * layer, query_tokens, N_EXPERTS, TOPK, DRAFT_T, 16,
            moe_collapsed, moe_sq, attn_collapsed, attn_sq, layer + 1 < DSPARK_DRAFT_LAYERS, active_only=True,
            placement=DRAFT_MOE_PLACEMENT,
            draft_hidden=moe_collapsed, draft_column=0, capture_draft=False,
        )
