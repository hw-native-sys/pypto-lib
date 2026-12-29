# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""DeepSeek-V4.1-Flash model, deployment, parallel, and shared shape configuration."""

import os
import sys
from dataclasses import dataclass
from typing import Literal, Optional, Tuple

import pypto.language as pl

CACHE_ROWS_DYN = pl.dynamic("CACHE_ROWS_DYN")


@dataclass(frozen=True)
class DeepSeekV41LayerConfig:
    """Resolved ownership and attention mode for one text-backbone layer."""

    layer_id: int
    compression_ratio: int
    kv_source_layer_id: Optional[int]
    index_source_layer_id: Optional[int]
    is_kv_source: bool
    mode: str


@dataclass(frozen=True)
class DeepSeekV41Config:
    """Text-backbone configuration mirrored from the released checkpoint."""

    name: str
    vocab_size: int
    hidden_size: int
    moe_intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    head_dim: int
    qk_rope_head_dim: int
    q_lora_rank: int
    o_lora_rank: int
    o_groups: int
    sliding_window: int
    rms_norm_eps: float
    max_position_embeddings: int
    rope_theta: float
    compress_rope_theta: float
    rope_factor: float
    beta_fast: int
    beta_slow: int
    original_max_position_embeddings: int
    n_routed_experts: int
    n_shared_experts: int
    num_experts_per_tok: int
    scoring_func: Literal["softmax", "sigmoid", "sqrtsoftplus"]
    gate_temperature: float
    norm_topk_prob: bool
    routed_scaling_factor: float
    swiglu_limit: float
    compress_ratios: Tuple[int, ...]
    kv_source_layer_ids: Tuple[int, ...]
    index_source_layer_ids: Tuple[int, ...]
    index_n_heads: int
    index_head_dim: int
    index_topk: int
    candidate_source_layer_id: int
    candidate_topk_blocks: int
    candidate_block_size: int
    hc_mult: int
    hc_sinkhorn_iters: int
    hc_eps: float
    engram_layer_ids: Tuple[int, ...]
    engram_num_embeddings: Tuple[int, ...]
    engram_max_ngram_size: int
    engram_vocab_size: int
    engram_n_heads: int
    engram_head_dim: int
    engram_pad_token_id: int
    engram_compressed_vocab_size: int
    dtype: Literal["bfloat16"]
    quant_method: Literal["fp8"]
    activation_scheme: Literal["dynamic"]
    weight_block_size: Tuple[int, int]
    expert_dtype: Optional[Literal["fp4"]]
    scale_fmt: Optional[Literal["ue8m0"]]

    def __post_init__(self) -> None:
        self._validate_dimensions()
        self._validate_layer_schedule()

    @property
    def nope_head_dim(self) -> int:
        return self.head_dim - self.qk_rope_head_dim

    @property
    def hc_dim(self) -> int:
        return self.hc_mult * self.hidden_size

    @property
    def mix_hc(self) -> int:
        return (2 + self.hc_mult) * self.hc_mult

    def layer_config(self, layer_id: int) -> DeepSeekV41LayerConfig:
        """Resolve the cache owners and attention family visible to one layer."""
        if not 0 <= layer_id < self.num_hidden_layers:
            raise ValueError(f"layer_id must be in [0, {self.num_hidden_layers - 1}], got {layer_id}")

        ratio = self.compress_ratios[layer_id]
        kv_source = self._active_source(layer_id, ratio, self.kv_source_layer_ids)
        index_source = self._active_source(layer_id, ratio, self.index_source_layer_ids)
        if ratio == 0:
            mode = "swa"
        elif layer_id in self.kv_source_layer_ids:
            mode = "full"
        elif layer_id in self.index_source_layer_ids:
            mode = "reindex"
        else:
            mode = "reuse"
        return DeepSeekV41LayerConfig(
            layer_id=layer_id,
            compression_ratio=ratio,
            kv_source_layer_id=kv_source,
            index_source_layer_id=index_source,
            is_kv_source=layer_id in self.kv_source_layer_ids,
            mode=mode,
        )

    def _active_source(self, layer_id: int, ratio: int, sources: Tuple[int, ...]) -> Optional[int]:
        if ratio == 0:
            return None
        matching = [
            source for source in sources if source <= layer_id and self.compress_ratios[source] == ratio
        ]
        return matching[-1] if matching else None

    def _validate_dimensions(self) -> None:
        if self.hidden_size <= 0 or self.vocab_size <= 0:
            raise ValueError("hidden_size and vocab_size must be positive")
        if self.num_attention_heads % self.o_groups:
            raise ValueError("num_attention_heads must be divisible by o_groups")
        if self.head_dim <= self.qk_rope_head_dim:
            raise ValueError("head_dim must be larger than qk_rope_head_dim")
        if self.index_head_dim < self.qk_rope_head_dim:
            raise ValueError("index_head_dim must be at least qk_rope_head_dim")
        if self.n_routed_experts < self.num_experts_per_tok:
            raise ValueError("n_routed_experts must cover num_experts_per_tok")
        if len(self.engram_layer_ids) != len(self.engram_num_embeddings):
            raise ValueError("engram layers and embedding tables must have the same length")
        if any(not 0 <= layer_id < self.num_hidden_layers for layer_id in self.engram_layer_ids):
            raise ValueError("engram layer ids must refer to backbone layers")

    def _validate_layer_schedule(self) -> None:
        if len(self.compress_ratios) != self.num_hidden_layers:
            raise ValueError("compress_ratios must contain every backbone layer")
        if set(self.compress_ratios) - {0, 1, 2}:
            raise ValueError("DeepSeek-V4.1-Flash supports compression ratios 0, 1, and 2")

        for source in self.kv_source_layer_ids + self.index_source_layer_ids:
            if not 0 <= source < self.num_hidden_layers:
                raise ValueError(f"cache source layer {source} is outside the backbone")
            if self.compress_ratios[source] == 0:
                raise ValueError(f"cache source layer {source} has no compressed attention")

        for layer_id in range(self.num_hidden_layers):
            ratio = self.compress_ratios[layer_id]
            if ratio == 0:
                continue
            if self._active_source(layer_id, ratio, self.kv_source_layer_ids) is None:
                raise ValueError(f"compressed layer {layer_id} has no matching KV source")
            if self._active_source(layer_id, ratio, self.index_source_layer_ids) is None:
                raise ValueError(f"compressed layer {layer_id} has no matching index source")

        if self.candidate_source_layer_id not in self.index_source_layer_ids:
            raise ValueError("candidate_source_layer_id must also be an index source")
        if self.candidate_source_layer_id not in self.kv_source_layer_ids:
            raise ValueError("candidate_source_layer_id must share the compressed cache it filters")


FLASH = DeepSeekV41Config(
    name="deepseek_v4_1_flash",
    vocab_size=129280,
    hidden_size=5120,
    moe_intermediate_size=2304,
    num_hidden_layers=40,
    num_attention_heads=64,
    head_dim=512,
    qk_rope_head_dim=64,
    q_lora_rank=1280,
    o_lora_rank=1024,
    o_groups=8,
    sliding_window=128,
    rms_norm_eps=1e-6,
    max_position_embeddings=1048576,
    rope_theta=10000.0,
    compress_rope_theta=160000.0,
    rope_factor=16.0,
    beta_fast=32,
    beta_slow=1,
    original_max_position_embeddings=65536,
    n_routed_experts=384,
    n_shared_experts=1,
    num_experts_per_tok=6,
    scoring_func="sqrtsoftplus",
    gate_temperature=1.0,
    norm_topk_prob=True,
    routed_scaling_factor=1.5,
    swiglu_limit=10.0,
    compress_ratios=(0, 0) + (2,) * 18 + (1,) * 20,
    kv_source_layer_ids=(2, 8, 14, 20),
    index_source_layer_ids=(2, 8, 14, 20, 24, 28, 32, 36),
    index_n_heads=32,
    index_head_dim=128,
    index_topk=512,
    candidate_source_layer_id=20,
    candidate_topk_blocks=2048,
    candidate_block_size=8,
    hc_mult=4,
    hc_sinkhorn_iters=20,
    hc_eps=1e-6,
    engram_layer_ids=(1, 14),
    engram_num_embeddings=(384006168, 384016682),
    engram_max_ngram_size=4,
    engram_vocab_size=16000000,
    engram_n_heads=8,
    engram_head_dim=256,
    engram_pad_token_id=2,
    engram_compressed_vocab_size=99092,
    dtype="bfloat16",
    quant_method="fp8",
    activation_scheme="dynamic",
    weight_block_size=(32, 32),
    expert_dtype="fp4",
    scale_fmt="ue8m0",
)


DECODE_BATCH = 16
MAX_DECODE_BATCH = 256
# Keep the default ABI visible to serving clients that inspect literal assignments.
DECODE_SEQ = 4
DSPARK_SUPPORTED_K = (1, 2, 3, 4, 5, 6, 7)


def _decode_seq_override() -> Optional[int]:
    """Resolve draft count K and verification length K+1 before deriving tensor shapes."""
    requested = []
    width = os.environ.get("PYPTO_V41_DSPARK_K")
    if width:
        if width not in tuple(map(str, DSPARK_SUPPORTED_K)):
            raise ValueError("PYPTO_V41_DSPARK_K must be an integer from 1 to 7")
        requested.append(int(width) + 1)
    seq = os.environ.get("PYPTO_V41_DECODE_SEQ")
    lengths = [seq] if seq else []
    for index, arg in enumerate(sys.argv):
        if arg == "--decode-seq":
            if index + 1 == len(sys.argv):
                raise ValueError("--decode-seq requires an integer")
            lengths.append(sys.argv[index + 1])
        elif arg.startswith("--decode-seq="):
            lengths.append(arg.split("=", 1)[1])
    for length in lengths:
        if length not in tuple(str(k + 1) for k in DSPARK_SUPPORTED_K):
            raise ValueError("PYPTO_V41_DECODE_SEQ or --decode-seq must be an integer from 2 to 8")
        requested.append(int(length))
    if len(set(requested)) > 1:
        raise ValueError("Conflicting DSpark settings: decode sequence length must equal K + 1")
    return requested[0] if requested else None


_requested_seq = _decode_seq_override()
if _requested_seq is not None:
    DECODE_SEQ = _requested_seq
DSPARK_SPEC_TOKENS = DECODE_SEQ - 1
# Opt in only when compiling a separate performance graph.
_benchmark_al = os.environ.get("PYPTO_V41_BENCHMARK_ACCEPTANCE_LENGTH")
if _benchmark_al is not None and (_benchmark_al != "3.51" or DSPARK_SPEC_TOKENS != 5):
    raise ValueError("PYPTO_V41_BENCHMARK_ACCEPTANCE_LENGTH requires 3.51 and K=5")
DSPARK_SYNTHETIC_K5 = _benchmark_al is not None
BLOCK_SIZE = 128
C2A_STORAGE_ROWS = 64
C1A_STORAGE_ROWS = 128
COMPRESSED_POOL_UNIT_ROWS = 64
DSPARK_DRAFT_LAYERS = 3
DSPARK_N_ROUTED_EXPERTS = 128
DSPARK_NUM_EXPERTS_PER_TOK = 3
DSPARK_TARGET_LAYER_IDS = (37, 38, 39)
DSPARK_LAST_TARGET_LAYER = DSPARK_TARGET_LAYER_IDS[-1]
DSPARK_QUERY_WIDTH = DSPARK_SPEC_TOKENS
DSPARK_SWA_INDEX_WIDTH = (FLASH.sliding_window + DSPARK_QUERY_WIDTH + 63) // 64 * 64
DSPARK_MARKOV_RANK = 256
DSPARK_NOISE_TOKEN_ID = 128799
# Retain every verified row until acceptance selects the next decode position.
STATE_CAPACITY = (DECODE_SEQ + 7) // 8 * 8
DECODE_MAX_TOKENS = DECODE_BATCH * DECODE_SEQ
PREFILL_MAX_TOKENS = 32768
WINDOW_CACHE_GROUP = 32
COMPRESSED_CACHE_GROUP = 16
INDEX_CACHE_GROUP = 32
# Shared prefill/decode cache: E4M3 + UE8M0 and E2M1 + E4M3 respectively.
WINDOW_CACHE_BYTES = FLASH.head_dim + FLASH.head_dim // WINDOW_CACHE_GROUP
COMPRESSED_CACHE_BYTES = FLASH.head_dim // 2 + FLASH.head_dim // COMPRESSED_CACHE_GROUP


# Shared symbolic dimensions
RANKS_DYN = pl.dynamic("RANKS_DYN")
T_DYN = pl.dynamic("T_DYN")
LOCAL_T_DYN = pl.dynamic("LOCAL_T_DYN")
ROUTE_T_DYN = pl.dynamic("ROUTE_T_DYN")
B_DYN = pl.dynamic("B_DYN")
STATE_BLOCKS_DYN = pl.dynamic("STATE_BLOCKS_DYN")
Q_START_DYN = pl.dynamic("Q_START_DYN")
TABLE_DYN = pl.dynamic("TABLE_DYN")
HIST_DYN = pl.dynamic("prefill_history_capacity")
MAIN_DYN = pl.dynamic("prefill_main_capacity")
MAP_DYN = pl.dynamic("prefill_physical_row_capacity")
ORI_BLOCKS_DYN = pl.dynamic("ORI_BLOCKS_DYN")
CMP_BLOCKS_DYN = pl.dynamic("CMP_BLOCKS_DYN")
INDEX_BLOCKS_DYN = pl.dynamic("INDEX_BLOCKS_DYN")
CMP_POSITIONS_DYN = pl.dynamic("CMP_POSITIONS_DYN")
INDEX_POOL_BLOCKS_DYN = pl.dynamic("INDEX_POOL_BLOCKS_DYN")
INDEX_POOL_POSITIONS_DYN = pl.dynamic("INDEX_POOL_POSITIONS_DYN")


# Parallel configuration
SUPPORTED_LM_HEAD_TP_SIZES = (1, 2, 4, 8)
SUPPORTED_CP_SIZES = (1, 2, 4, 8)
SUPPORTED_EP_SIZES = (2, 4, 8)


def _parse_parallel_size(name: str, default: int, choices: Tuple[int, ...] = ()) -> int:
    flag = f"--{name}"
    size = default
    for index, argument in enumerate(sys.argv):
        if argument == flag:
            if index + 1 == len(sys.argv):
                raise ValueError(f"{flag} requires an integer")
            size = int(sys.argv[index + 1])
        elif argument.startswith(f"{flag}="):
            size = int(argument.split("=", 1)[1])
    if choices and size not in choices:
        raise ValueError(f"{flag} must be one of {choices}, got {size}")
    return size


LM_HEAD_TP_SIZE = _parse_parallel_size("lm-head-tp", 1, SUPPORTED_LM_HEAD_TP_SIZES)
CP_SIZE = _parse_parallel_size("cp", 1, SUPPORTED_CP_SIZES)
# Standalone attention validates its own DP choices and uses one tensor per CP and DP rank.
PREFILL_ATTN_RANKS = CP_SIZE * _parse_parallel_size("dp", 1)
EP_SIZE = _parse_parallel_size("ep", 2, SUPPORTED_EP_SIZES)
DP_SIZE = EP_SIZE // CP_SIZE


def set_moe_tokens(tokens: int) -> None:
    """Set the composed entry token extent before importing MoE kernels."""
    if tokens <= 0 or tokens % 16:
        raise ValueError(f"MoE tokens must be positive and divisible by 16, got {tokens}")
    global MOE_TOKENS, MOE_RECV_MAX
    MOE_TOKENS = tokens
    MOE_RECV_MAX = EP_SIZE * tokens


# Shared MoE deployment dimensions
N_LOCAL_EXPERTS = FLASH.n_routed_experts // EP_SIZE
MOE_TOKENS = (DECODE_MAX_TOKENS + 15) // 16 * 16
MOE_RECV_MAX = EP_SIZE * MOE_TOKENS
# Input gather publishes each rank's complete padded physical slab.
DECODE_INPUT_MAX_TOKENS = max(DECODE_MAX_TOKENS, MOE_TOKENS)


def _apply_runtime_decode_batch() -> None:
    """Allow CLI/env override of per-rank DECODE_BATCH without altering AST defaults."""
    requested = None
    for index, argument in enumerate(sys.argv):
        if argument == "--decode-batch":
            if index + 1 == len(sys.argv):
                raise ValueError("--decode-batch requires an integer")
            requested = int(sys.argv[index + 1])
        elif argument.startswith("--decode-batch="):
            requested = int(argument.split("=", 1)[1])
    if requested is None:
        env_batch = os.environ.get("PYPTO_V41_DECODE_BATCH")
        if env_batch not in (None, ""):
            requested = int(env_batch)
    if requested is None or requested == DECODE_BATCH:
        return
    if not 1 <= requested <= 64 and requested not in (128, MAX_DECODE_BATCH):
        raise ValueError(f"--decode-batch must be in [1, 64] or one of 128, {MAX_DECODE_BATCH}, got {requested}")
    max_tokens = requested * DECODE_SEQ
    moe_tokens = (max_tokens + 15) // 16 * 16
    globals()["DECODE_BATCH"] = requested
    globals()["DECODE_MAX_TOKENS"] = max_tokens
    globals()["MOE_TOKENS"] = moe_tokens
    globals()["MOE_RECV_MAX"] = EP_SIZE * moe_tokens
    globals()["DECODE_INPUT_MAX_TOKENS"] = max(max_tokens, moe_tokens)


_apply_runtime_decode_batch()
