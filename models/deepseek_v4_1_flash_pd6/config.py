# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Specialize the shared V4.1 configuration for native-page decode."""

from pd6_geometry import draft_width
from models.deepseek_v4_1_flash.config import (
    B_DYN as B_DYN, BLOCK_SIZE as BLOCK_SIZE, CACHE_ROWS_DYN as CACHE_ROWS_DYN,
    C1A_STORAGE_ROWS as C1A_STORAGE_ROWS, C2A_STORAGE_ROWS as C2A_STORAGE_ROWS,
    CMP_BLOCKS_DYN as CMP_BLOCKS_DYN, CMP_POSITIONS_DYN as CMP_POSITIONS_DYN,
    COMPRESSED_CACHE_BYTES as COMPRESSED_CACHE_BYTES, COMPRESSED_CACHE_GROUP as COMPRESSED_CACHE_GROUP,
    COMPRESSED_POOL_UNIT_ROWS as COMPRESSED_POOL_UNIT_ROWS, CP_SIZE as CP_SIZE,
    DECODE_BATCH as DECODE_BATCH, DP_SIZE as DP_SIZE, DSPARK_DRAFT_LAYERS as DSPARK_DRAFT_LAYERS,
    DSPARK_LAST_TARGET_LAYER as DSPARK_LAST_TARGET_LAYER, DSPARK_MARKOV_RANK as DSPARK_MARKOV_RANK,
    DSPARK_N_ROUTED_EXPERTS as DSPARK_N_ROUTED_EXPERTS, DSPARK_NOISE_TOKEN_ID as DSPARK_NOISE_TOKEN_ID,
    DSPARK_NUM_EXPERTS_PER_TOK as DSPARK_NUM_EXPERTS_PER_TOK, DSPARK_TARGET_LAYER_IDS as DSPARK_TARGET_LAYER_IDS,
    DeepSeekV41Config as DeepSeekV41Config, DeepSeekV41LayerConfig as DeepSeekV41LayerConfig,
    EP_SIZE as EP_SIZE, FLASH as FLASH, HIST_DYN as HIST_DYN, INDEX_BLOCKS_DYN as INDEX_BLOCKS_DYN,
    INDEX_CACHE_GROUP as INDEX_CACHE_GROUP, INDEX_POOL_BLOCKS_DYN as INDEX_POOL_BLOCKS_DYN,
    INDEX_POOL_POSITIONS_DYN as INDEX_POOL_POSITIONS_DYN, LM_HEAD_TP_SIZE as LM_HEAD_TP_SIZE,
    LOCAL_T_DYN as LOCAL_T_DYN, MAIN_DYN as MAIN_DYN, MAP_DYN as MAP_DYN,
    MAX_DECODE_BATCH as MAX_DECODE_BATCH, N_LOCAL_EXPERTS as N_LOCAL_EXPERTS,
    ORI_BLOCKS_DYN as ORI_BLOCKS_DYN, Q_START_DYN as Q_START_DYN, RANKS_DYN as RANKS_DYN,
    ROUTE_T_DYN as ROUTE_T_DYN, STATE_BLOCKS_DYN as STATE_BLOCKS_DYN,
    SUPPORTED_CP_SIZES as SUPPORTED_CP_SIZES, SUPPORTED_EP_SIZES as SUPPORTED_EP_SIZES,
    SUPPORTED_LM_HEAD_TP_SIZES as SUPPORTED_LM_HEAD_TP_SIZES, TABLE_DYN as TABLE_DYN, T_DYN as T_DYN,
    WINDOW_CACHE_BYTES as WINDOW_CACHE_BYTES, WINDOW_CACHE_GROUP as WINDOW_CACHE_GROUP,
)


if DECODE_BATCH > 64:
    raise ValueError("PD6 sampling supports at most 64 requests")

# The native graph defaults to five proposals. Derive all dependent sizes
# here, without mutating the standard model's three-proposal default.
DSPARK_SPEC_TOKENS = draft_width()
DECODE_SEQ = DSPARK_SPEC_TOKENS + 1
DSPARK_QUERY_WIDTH = DSPARK_SPEC_TOKENS
DSPARK_SWA_INDEX_WIDTH = (FLASH.sliding_window + DSPARK_QUERY_WIDTH + 63) // 64 * 64
STATE_CAPACITY = (DECODE_SEQ + 7) // 8 * 8
DECODE_MAX_TOKENS = DECODE_BATCH * DECODE_SEQ
PREFILL_MAX_TOKENS = 8192
MOE_TOKENS = (DECODE_MAX_TOKENS + 15) // 16 * 16
MOE_RECV_MAX = EP_SIZE * MOE_TOKENS
DECODE_INPUT_MAX_TOKENS = max(DECODE_MAX_TOKENS, MOE_TOKENS)


def set_moe_tokens(tokens: int) -> None:
    """Set the composed entry token extent before importing MoE kernels."""
    if tokens <= 0 or tokens % 16:
        raise ValueError(f"MoE tokens must be positive and divisible by 16, got {tokens}")
    global MOE_TOKENS, MOE_RECV_MAX
    MOE_TOKENS = tokens
    MOE_RECV_MAX = EP_SIZE * tokens
