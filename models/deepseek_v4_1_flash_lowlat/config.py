# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""DeepSeek-V4.1-Flash model, deployment, parallel, and shared shape configuration."""

import argparse
from dataclasses import dataclass
from pathlib import Path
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
    eos_token_id: int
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
    eos_token_id=1,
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


DSPARK_DRAFT_LAYERS = 3
DSPARK_N_ROUTED_EXPERTS = 128
DSPARK_NUM_EXPERTS_PER_TOK = 3

_parser = argparse.ArgumentParser(add_help=False)
_parser.add_argument("--tp", type=int, choices=(2, 4, 8))
_parser.add_argument("--num-routed-experts", type=int, default=FLASH.n_routed_experts)
_parser.add_argument("--draft-routed-experts", type=int, default=DSPARK_N_ROUTED_EXPERTS)
_parser.add_argument("--weight-bank-size", type=int, choices=(1, FLASH.num_hidden_layers), default=1)
_parser.add_argument("--draft-weight-bank-size", type=int, choices=(1, DSPARK_DRAFT_LAYERS), default=1)
_parser.add_argument("--greedy", action="store_true")
_parser.add_argument("--compact-greedy-proposals", action="store_true")
_parser.add_argument("--routed-layout", choices=("native", "nz"), default="native")
_parser.add_argument(
    "--fuse-qb-topk", action="store_true", help="Run Q-B and full attention TopK in one mixed kernel"
)
_parser.add_argument("--spec-tokens", type=int, choices=(5, 7))
_parser.add_argument("--lowlat-fixed-five", action="store_true")
_options = _parser.parse_known_args()[0]

DECODE_BATCH = 1
# The CLI replay flag selects a width. Only the benchmark entry opts into forced acceptance.
REPLAY_DRAFTS = 5
REPLAY_TOKENS = REPLAY_DRAFTS + 1
if _options.lowlat_fixed_five and _options.spec_tokens == 5:
    _parser.error("--lowlat-fixed-five requires seven proposals")
DSPARK_SPEC_TOKENS = 7 if _options.lowlat_fixed_five else (_options.spec_tokens or 5)
# Include the selected width in the external kernel fingerprint.
DSPARK_INCLUDE_DIR = Path(__file__).parent / "kernels" / f"k{DSPARK_SPEC_TOKENS}"
DECODE_SEQ = DSPARK_SPEC_TOKENS + 1
BLOCK_SIZE = 128
C2A_STORAGE_ROWS = 64
C1A_STORAGE_ROWS = 128
COMPRESSED_POOL_UNIT_ROWS = 64
C2A_SOURCE_COUNT = 3
KV_SOURCE_COUNT = 4
COMPRESSED_SOURCE_UNITS = 5
INDEX_SOURCE_COUNT = 8
DSPARK_TARGET_LAYER_IDS = (37, 38, 39)
DSPARK_LAST_TARGET_LAYER = DSPARK_TARGET_LAYER_IDS[-1]
DSPARK_QUERY_WIDTH = DSPARK_SPEC_TOKENS
MIN_WINDOW_TABLE_PAGES = (FLASH.sliding_window + DECODE_SEQ + BLOCK_SIZE - 1) // BLOCK_SIZE
MIN_DRAFT_TABLE_PAGES = (FLASH.sliding_window + DSPARK_QUERY_WIDTH + BLOCK_SIZE - 1) // BLOCK_SIZE
DSPARK_SWA_INDEX_WIDTH = (FLASH.sliding_window + DSPARK_QUERY_WIDTH + 63) // 64 * 64
DSPARK_MARKOV_RANK = 256
DSPARK_NOISE_TOKEN_ID = 128799
# Retain every verified row until acceptance selects the next decode position.
STATE_CAPACITY = (DECODE_SEQ + 7) // 8 * 8
DECODE_MAX_TOKENS = DECODE_BATCH * DECODE_SEQ
WINDOW_CACHE_GROUP = 32
COMPRESSED_CACHE_GROUP = 16
INDEX_CACHE_GROUP = 32
WINDOW_CACHE_BYTES = FLASH.head_dim + 2 * (FLASH.head_dim // WINDOW_CACHE_GROUP)
COMPRESSED_CACHE_BYTES = FLASH.head_dim // 2 + 2 * (FLASH.head_dim // COMPRESSED_CACHE_GROUP)


# Shared symbolic dimensions
T_DYN = pl.dynamic("T_DYN")
B_DYN = pl.dynamic("B_DYN")
STATE_BLOCKS_DYN = pl.dynamic("STATE_BLOCKS_DYN")
Q_START_DYN = pl.dynamic("Q_START_DYN")
TABLE_DYN = pl.dynamic("TABLE_DYN")
ORI_BLOCKS_DYN = pl.dynamic("ORI_BLOCKS_DYN")
CMP_BLOCKS_DYN = pl.dynamic("CMP_BLOCKS_DYN")
INDEX_BLOCKS_DYN = pl.dynamic("INDEX_BLOCKS_DYN")
INDEX_POOL_BLOCKS_DYN = pl.dynamic("INDEX_POOL_BLOCKS_DYN")
FWD_ORI_BLOCKS_DYN = pl.dynamic("FWD_ORI_BLOCKS_DYN")
FWD_CMP_BLOCKS_DYN = pl.dynamic("FWD_CMP_BLOCKS_DYN")
FWD_INDEX_BLOCKS_DYN = pl.dynamic("FWD_INDEX_BLOCKS_DYN")
FWD_STATE_BLOCKS_DYN = pl.dynamic("FWD_STATE_BLOCKS_DYN")
FWD_C2A_TABLE_DYN = pl.dynamic("FWD_C2A_TABLE_DYN")
FWD_C1A_TABLE_DYN = pl.dynamic("FWD_C1A_TABLE_DYN")


# Deployment dimensions.

GREEDY_DECODE = _options.greedy
COMPACT_GREEDY_PROPOSALS = _options.compact_greedy_proposals
WEIGHT_BANK_SIZE = _options.weight_bank_size
DRAFT_WEIGHT_BANK_SIZE = _options.draft_weight_bank_size
ROUTED_NZ = _options.routed_layout == "nz"
TP_SIZE = _options.tp if _options.tp is not None else (8 if ROUTED_NZ else 2)
FUSE_QB_TOPK = _options.fuse_qb_topk
if DSPARK_SPEC_TOKENS == 7 and TP_SIZE != 8:
    _parser.error("--spec-tokens 7 requires --tp 8")
if ROUTED_NZ and TP_SIZE != 8:
    _parser.error("--routed-layout nz requires --tp 8")
WORLD_SIZE = TP_SIZE
LM_HEAD_TP_SIZE = TP_SIZE
N_EXPERTS = _options.num_routed_experts
DRAFT_EXPERTS = _options.draft_routed_experts
if not FLASH.num_experts_per_tok <= N_EXPERTS <= FLASH.n_routed_experts:
    _parser.error("--num-routed-experts must be in [6, 384]")
if not DSPARK_NUM_EXPERTS_PER_TOK <= DRAFT_EXPERTS <= DSPARK_N_ROUTED_EXPERTS:
    _parser.error("--draft-routed-experts must be in [3, 128]")

D = FLASH.hidden_size
HEAD_DIM = FLASH.head_dim
Q_LORA = FLASH.q_lora_rank
O_LORA = FLASH.o_lora_rank
O_GROUP_IN = FLASH.num_attention_heads * HEAD_DIM // FLASH.o_groups
HC_DIM = FLASH.hc_dim
MIX_HC = FLASH.mix_hc
MX_GROUP = FLASH.weight_block_size[0]
T = DECODE_MAX_TOKENS
T_PAD = (T + 15) // 16 * 16
DRAFT_T = DSPARK_QUERY_WIDTH
TARGET_ROUTE_SLOTS = (T * FLASH.num_experts_per_tok + 7) // 8 * 8
DRAFT_ROUTE_SLOTS = (DRAFT_T * DSPARK_NUM_EXPERTS_PER_TOK + 7) // 8 * 8
DRAFT_T_PAD = (DRAFT_T + 15) // 16 * 16
LOCAL_H = FLASH.num_attention_heads // TP_SIZE
LOCAL_O_GROUPS = FLASH.o_groups // TP_SIZE
LOCAL_O_WIDTH = LOCAL_O_GROUPS * FLASH.o_lora_rank
MOE_INTER_LOCAL = FLASH.moe_intermediate_size // TP_SIZE
ROUTED_INTER_TILE = 64
ROUTED_W13_N_TILE = 2 * ROUTED_INTER_TILE
ROUTED_W13_K_TILE = 256
ROUTED_W2_N_TILE = 160 if ROUTED_NZ else 256
W2_K = (MOE_INTER_LOCAL + ROUTED_INTER_TILE - 1) // ROUTED_INTER_TILE * ROUTED_INTER_TILE
ROUTED_W13_PANELS = W2_K // ROUTED_INTER_TILE
ROUTED_W2_PANELS = D // ROUTED_W2_N_TILE
ROUTED_W13_PANEL_BYTES = ROUTED_W13_N_TILE // 2
ROUTED_W2_PANEL_BYTES = ROUTED_W2_N_TILE // 2
VOCAB_PER_TP = FLASH.vocab_size // TP_SIZE
HAS_OUTER_CALENDAR_HASH = hasattr(pl.system, "set_outer_calendar_hash")
MOE_TOKENS = DECODE_INPUT_MAX_TOKENS = T_PAD
