# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Qwen3.8-27B TP2 BF16 model dimensions, dynamic symbols, and tiling constants."""

import pypto.language as pl

HIDDEN = 5120
VOCAB = 248320
TP_VOCAB = 124160
DRAFT_TOP1_PANELS = TP_VOCAB // 128
CHUNK = 16
GDN_PREFILL_CHUNK = 128
GDN_PREFILL_WINDOW = 4096
GDN_PREFILL_MAX_CHUNKS = GDN_PREFILL_WINDOW // GDN_PREFILL_CHUNK
GDN_PREFILL_GROUP_SIZE = 4
GDN_PREFILL_SHORT_GROUP_SIZE = 8
GDN_PREFILL_HEADS = 24
GDN_HEAD_DIM = 128
GDN_PREFILL_WORKERS = 48
GDN_PREFILL_VALUE_TILE = 64
GDN_SNAP_ROWS = 3504  # 3072 rows for pre-step S_{-1} + 48*3*3=432 rows for 3 tokens of (decay, key, delta)
GQA_PREFILL_QUERY_ROWS = 96
GQA_PREFILL_AIV_ROWS = GQA_PREFILL_QUERY_ROWS // 2
GQA_SCORE_READY = 0
GQA_PROBABILITY_READY = 1
GQA_PV_READY = 2
BLOCK_SIZE = 128
SLOTS = 32
DECISION_ROWS = 4 * SLOTS
FUSED_TEACHER_ROWS = 1 + DECISION_ROWS + SLOTS
MAX_LAUNCH_BLOCKS = 32767
MAX_MIXED_LAUNCH_BLOCKS = 64
MIXED_ROW_BAND_MIN_ROWS = 2048
MIXED_WIDE_RMS_MIN_ROWS = 12288
MIXED_MLP_DOWN_PIPELINE_MIN_ROWS = 12288
PROJECTION_WINDOW_ROWS = 16384
B = pl.dynamic('QWEN_BATCH')
R = pl.dynamic('QWEN_ROWS')
L = pl.dynamic('QWEN_LOGIT_ROWS')
PROJECTION_ROWS = pl.dynamic('QWEN_LM_PROJECTION_ROWS')
TEACHER_RETURN_R = pl.dynamic('QWEN_TEACHER_RETURN_ROWS')
SOURCE_ROWS = pl.dynamic('QWEN_RESIDENT_SOURCE_ROWS')
POOL = pl.dynamic('QWEN_POOL_BLOCKS')
TABLE = pl.dynamic('QWEN_TABLE_BLOCKS')
N_COPY = pl.dynamic('QWEN_COPY_PAGES')
SIG_ROWS = pl.dynamic('QWEN_SIG_ROWS')
SIG_COLS = pl.dynamic('QWEN_SIG_COLS')
STATE_SLOTS = pl.dynamic('QWEN_STATE_SLOTS')
GQA_STREAM_QK_READY = 0
GQA_STREAM_PROBABILITY_READY = 1
GQA_STREAM_PV_READY = 2
GQA_STREAM_SLOT_RELEASED = 3
GQA_STREAM_RING_SIZE = 2
GQA_STREAM_STACK_PAGES = 2
GQA_STREAM_STACK_TOKENS = 256
GQA_STREAM_SPLITS = 12

LAYERS = 64
GDN_LAYERS = 48
FULL_LAYERS = 16
INTERMEDIATE = 17408
TP_INTERMEDIATE = INTERMEDIATE // 2
FULL_HEAD_DIM = 256
CONV_SHAPE = (GDN_LAYERS, 4, HIDDEN)
RECURRENT_SHAPE = (GDN_LAYERS, GDN_PREFILL_HEADS, GDN_HEAD_DIM, GDN_HEAD_DIM)

TP_BANK_SPECS = (
    ("embedding", (VOCAB, HIDDEN), "bfloat16"),
    ("final_gamma", (1, HIDDEN), "float32"),
    ("lm_head", (TP_VOCAB, HIDDEN), "bfloat16"),
    ("input_gamma", (LAYERS, HIDDEN), "float32"),
    ("post_gamma", (LAYERS, HIDDEN), "float32"),
    ("mlp_gate_up", (LAYERS, INTERMEDIATE, HIDDEN), "bfloat16"),
    ("mlp_down", (LAYERS * HIDDEN, TP_INTERMEDIATE), "bfloat16"),
    ("delta_qkv", (GDN_LAYERS * HIDDEN, HIDDEN), "bfloat16"),
    ("delta_z", (GDN_LAYERS * 3072, HIDDEN), "bfloat16"),
    ("delta_a", (GDN_LAYERS * 128, HIDDEN), "bfloat16"),
    ("delta_b", (GDN_LAYERS * 128, HIDDEN), "bfloat16"),
    ("delta_conv", (GDN_LAYERS * 4, HIDDEN), "bfloat16"),
    ("delta_a_log", (GDN_LAYERS, 32), "bfloat16"),
    ("delta_dt_bias", (GDN_LAYERS, 32), "bfloat16"),
    ("delta_norm", (GDN_LAYERS, 128), "bfloat16"),
    ("delta_out", (GDN_LAYERS * HIDDEN, 3072), "bfloat16"),
    ("full_qkv", (FULL_LAYERS * 7168, HIDDEN), "bfloat16"),
    ("full_q_gamma", (FULL_LAYERS, FULL_HEAD_DIM), "float32"),
    ("full_k_gamma", (FULL_LAYERS, FULL_HEAD_DIM), "float32"),
    ("full_out", (FULL_LAYERS * HIDDEN, 3072), "bfloat16"),
    ("mtp_fc", (HIDDEN, HIDDEN), "bfloat16"),
    ("mtp_embedding_gamma", (1, HIDDEN), "float32"),
    ("mtp_hidden_gamma", (1, HIDDEN), "float32"),
    ("mtp_final_gamma", (1, HIDDEN), "float32"),
    ("mtp_input_gamma", (1, HIDDEN), "float32"),
    ("mtp_post_gamma", (1, HIDDEN), "float32"),
    ("mtp_q_gamma", (1, FULL_HEAD_DIM), "float32"),
    ("mtp_k_gamma", (1, FULL_HEAD_DIM), "float32"),
    ("mtp_q", (6144, HIDDEN), "bfloat16"),
    ("mtp_k", (512, HIDDEN), "bfloat16"),
    ("mtp_v", (512, HIDDEN), "bfloat16"),
    ("mtp_out", (HIDDEN, 3072), "bfloat16"),
    ("mtp_mlp_gate", (TP_INTERMEDIATE, HIDDEN), "bfloat16"),
    ("mtp_mlp_up", (TP_INTERMEDIATE, HIDDEN), "bfloat16"),
    ("mtp_mlp_down", (HIDDEN, TP_INTERMEDIATE), "bfloat16"),
)
