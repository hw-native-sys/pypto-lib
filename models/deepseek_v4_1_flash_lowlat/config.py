# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""DeepSeek V4.1 Flash model dimensions and numerical constants."""

D = 5120
HEADS = 64
HEAD_DIM = 512
ROPE_DIM = 64
Q_LORA = 1280
O_LORA = 1024
O_GROUPS = 8
VOCAB = 129280
LAYERS = 40
WINDOW = 128
HC_MULT = 4
HC_MIX = HC_MULT * (HC_MULT + 2)
HC_ITERS = 20
HC_EPS = 1e-6
RMS_EPS = 1e-6
EXPERTS = 384
ROUTE_TOPK = 6
ROUTE_SCALE = 1.5
INTER = 2304
SWIGLU_LIMIT = 10.0
ENGRAM_K = 6144
ENGRAM_LAYERS = (1, 14)
ENGRAM_CLAMP = 1e-6

COMPRESS_RATIOS = (0, 0) + (2,) * 18 + (1,) * 20
KV_SOURCE_LAYERS = (2, 8, 14, 20)
INDEX_SOURCE_LAYERS = (2, 8, 14, 20, 24, 28, 32, 36)
INDEX_HEADS = 32
INDEX_HEAD_DIM = 128
INDEX_TOPK = 512
CANDIDATE_SOURCE_LAYER = 20
CANDIDATE_TOPK_BLOCKS = 2048
CANDIDATE_BLOCK_SIZE = 8
BLOCK_SIZE = 128
C2A_STORAGE_ROWS = 64
C1A_STORAGE_ROWS = 128
WINDOW_CACHE_BYTES = 544
COMPRESSED_CACHE_BYTES = 320
INDEX_ROW_BYTES = 68
COMPRESS_ROPE_THETA = 160000.0
DSPARK_TARGET_LAYER_IDS = (37, 38, 39)
