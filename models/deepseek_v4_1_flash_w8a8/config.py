# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""DeepSeek-V4.1-Flash model, deployment, parallel, and shared shape configuration."""

from dataclasses import dataclass, replace
import math
from typing import Literal, Optional, Tuple


@dataclass(frozen=True)
class AttentionFormat:
    input_dtype: str = "I8"
    rms_norm_eps: float = 1e-6


_attention = AttentionFormat()
_bound = False


def configure(*, input_dtype="I8", rms_norm_eps=1e-6, tp=4, dp=None, ep=16, request_slots=1,
              decode_capacity=None, capture_decode_taps=False, engram_storage="host", fused_moe=False,
              enable_eplb=False, num_redundant_experts=0):
    """Select the graph topology, attention format, Decode tap mode, and EPLB capacity before importing operators.

    Enabling fused_moe also sets PACKED_ROUTED_WEIGHTS=True (Ascend INT8 NZ) for shared routed
    weights across both Decode and Prefill; Prefill callers in the same process must supply
    NZ-packed routed weights matching ROUTED_LAYOUT.
    """
    global _attention, FUSED_MOE, TP_SIZE, DP_SIZE, PACKED_ROUTED_WEIGHTS, DECODE_CAPACITY, CAPTURE_DECODE_TAPS
    global ENGRAM_STORAGE, EPLB_ENABLED, NUM_REDUNDANT_EXPERTS, N_LOCAL_EXPERTS, META_SLOTS
    if not isinstance(capture_decode_taps, bool):
        raise ValueError("capture_decode_taps must be a boolean")
    if not isinstance(fused_moe, bool):
        raise ValueError("fused_moe must be a boolean")
    if not isinstance(enable_eplb, bool):
        raise ValueError("enable_eplb must be a boolean")
    if isinstance(num_redundant_experts, bool) or not isinstance(num_redundant_experts, int) or num_redundant_experts < 0:
        raise ValueError("num_redundant_experts must be a non-negative integer")
    if num_redundant_experts > 0 and not enable_eplb:
        raise ValueError("num_redundant_experts requires enable_eplb=True")
    if fused_moe and enable_eplb:
        raise ValueError("fused_moe=True is not compatible with enable_eplb=True")
    if tp not in SUPPORTED_TP_SIZES or ep != EP_SIZE or dp not in (None, EP_SIZE // tp):
        raise ValueError("A3 requires TP1/2/4 and DP * TP = EP = 16")
    physical_experts = _DEFAULT_FLASH.n_routed_experts + num_redundant_experts
    if physical_experts % ep or physical_experts // ep > _DEFAULT_FLASH.n_routed_experts:
        raise ValueError("Invalid EPLB physical expert capacity for EP16")
    local_experts = physical_experts // ep
    if not 1 <= request_slots <= MAX_PACKED_REQUESTS_PER_DP:
        raise ValueError("request_slots must be between 1 and 32")
    capacity = DECODE_INPUT_MAX_TOKENS if decode_capacity is None else decode_capacity
    if capacity not in DECODE_CAPACITIES or request_slots > capacity:
        raise ValueError("decode_capacity must cover the request slots and be one of " + str(DECODE_CAPACITIES))
    # FusedDeepMoE requires native Ascend INT8 NZ routed weights (shared with Prefill in the same process).
    packed = fused_moe or (tp, request_slots) in ((2, 4), (4, 8))
    if _bound and (
        fused_moe != FUSED_MOE
        or (tp, packed, capacity) != (TP_SIZE, PACKED_ROUTED_WEIGHTS, DECODE_CAPACITY)
        or capture_decode_taps != CAPTURE_DECODE_TAPS
        or engram_storage != ENGRAM_STORAGE
        or enable_eplb != EPLB_ENABLED
        or num_redundant_experts != NUM_REDUNDANT_EXPERTS
    ):
        raise ValueError("Configure the graph before importing the model operators")
    if input_dtype not in ("I8", "BF16"):
        raise ValueError("input_dtype must be I8 or BF16")
    if engram_storage not in ("host", "device"):
        raise ValueError("engram_storage must be 'host' or 'device'")
    if not math.isfinite(rms_norm_eps) or rms_norm_eps <= 0:
        raise ValueError("rms_norm_eps must be finite and positive")
    requested = AttentionFormat(input_dtype, rms_norm_eps)
    if _bound and requested != _attention:
        raise ValueError("Configure attention precision before importing the model operators")
    FUSED_MOE = fused_moe
    CAPTURE_DECODE_TAPS = capture_decode_taps
    ENGRAM_STORAGE = engram_storage
    EPLB_ENABLED = enable_eplb
    NUM_REDUNDANT_EXPERTS = num_redundant_experts
    N_LOCAL_EXPERTS = local_experts
    META_SLOTS = (local_experts + 15) // 16 * 16
    _attention = requested
    TP_SIZE, DP_SIZE = tp, EP_SIZE // tp
    PACKED_ROUTED_WEIGHTS, DECODE_CAPACITY = packed, capacity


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
    quant_method: Literal["ascend"]
    activation_scheme: Literal["dynamic"]
    weight_block_size: Tuple[int, int]
    expert_dtype: Optional[Literal["int8"]]
    scale_fmt: Optional[Literal["float32"]]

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


_DEFAULT_FLASH = DeepSeekV41Config(
    name="deepseek_v4_1_flash_w8a8",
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
    quant_method="ascend",
    activation_scheme="dynamic",
    weight_block_size=(32, 32),
    expert_dtype="int8",
    scale_fmt="float32",
)
BLOCK_SIZE = 128
STATE_CAPACITY = 8
MAX_PACKED_REQUESTS_PER_DP = 32
LOGIT_ROWS_PER_RANK = 16
SAMPLED_IDS_PAD = 8
TP1_COMPACT_RECV_MIN_ROWS = 1024
MAX_BATCH_PER_DP = 12
DSPARK_SPEC_TOKENS = 5
DSPARK_DRAFT_LAYERS = 3
DSPARK_QUERY_WIDTH = DSPARK_SPEC_TOKENS
DSPARK_SWA_INDEX_WIDTH = (_DEFAULT_FLASH.sliding_window + DSPARK_QUERY_WIDTH + 63) // 64 * 64
DSPARK_MARKOV_RANK = 256
DSPARK_NOISE_TOKEN_ID = 128799
DECODE_ROWS_PER_REQUEST = DSPARK_SPEC_TOKENS + 1
DECODE_MAX_TOKENS = MAX_BATCH_PER_DP * DECODE_ROWS_PER_REQUEST
PREFILL_MAX_TOKENS = 8192
WINDOW_CACHE_GROUP = 32
COMPRESSED_CACHE_GROUP = 16
INDEX_CACHE_GROUP = 32


# Checkpoint and cache layouts.
SWA_LAYER_COUNT = 2
SHARED_NZ_PANEL = 64

# Parallel configuration.
SUPPORTED_TP_SIZES = (1, 2, 4)
FUSED_MOE = False
PACKED_ROUTED_WEIGHTS = False
CAPTURE_DECODE_TAPS = False
ENGRAM_STORAGE = "host"
TP_SIZE = 4
DP_SIZE = 4
EP_SIZE = DP_SIZE * TP_SIZE
EPLB_ENABLED = False
NUM_REDUNDANT_EXPERTS = 0
N_EXPERTS_GLOBAL = _DEFAULT_FLASH.n_routed_experts
N_LOCAL_EXPERTS = _DEFAULT_FLASH.n_routed_experts // EP_SIZE
EPLB_LAYERS = _DEFAULT_FLASH.num_hidden_layers
EPLB_BANK_ROWS = EPLB_LAYERS * N_EXPERTS_GLOBAL
META_SLOTS = (N_LOCAL_EXPERTS + 15) // 16 * 16
DECODE_INPUT_MAX_TOKENS = (DECODE_MAX_TOKENS + 15) // 16 * 16
DECODE_CAPACITIES = (16, MAX_PACKED_REQUESTS_PER_DP, DECODE_INPUT_MAX_TOKENS)
DECODE_CAPACITY = DECODE_INPUT_MAX_TOKENS


@dataclass(frozen=True)
class DSparkConfig:
    """1017 drafter dimensions independent of the target's expert topology."""

    layers: int = 3
    experts: int = 128
    top_k: int = 3
    local_experts: int = 8
    query_rows: int = 5
    verify_rows: int = 6
    noise_token: int = 128799
    markov_rank: int = 256
    tap_layers: Tuple[int, ...] = (37, 38, 39)
    tap_width: int = 15360
    context_rows: int = 128
    context_pages: int = 3
    attention_indices: int = 192
    weight_layout: str = "v41-a3-dspark-1017-bf16-head-v1"


DSPARK = DSparkConfig()


# Symbolic extents and kernel types are shared across model operators.
_DYNAMIC_EXTENTS = {
    "T_DYN", "LOCAL_T_DYN", "SP_T_DYN", "ROUTE_T_DYN", "SLAB_T_DYN", "B_DYN",
    "STATE_BLOCKS_DYN", "Q_START_DYN", "TABLE_DYN", "ORI_BLOCKS_DYN", "CMP_BLOCKS_DYN",
    "INDEX_BLOCKS_DYN", "CMP_POSITIONS_DYN", "INDEX_POOL_BLOCKS_DYN", "INDEX_POOL_POSITIONS_DYN",
}
_KERNEL_TYPES = {
    "FP8_DTYPE": "UINT8", "SCALE_DTYPE": "UINT8",
    "MX_A_LAYOUT": "ND", "MX_B_LAYOUT": "ND", "PROJECTION_LAYOUT": "ND",
}


def __getattr__(name):
    """Load kernel types on first use and share each symbolic extent across kernels."""
    global _bound
    if name in {"ROUTED_LAYOUT", "ROUTED_UP_K", "ROUTED_UP_N", "ROUTED_DOWN_K", "ROUTED_DOWN_N"}:
        _bound = True
        if name == "ROUTED_LAYOUT":
            _KERNEL_TYPES[name] = "NZ" if PACKED_ROUTED_WEIGHTS else "ND"
        else:
            up_k = _DEFAULT_FLASH.hidden_size if PACKED_ROUTED_WEIGHTS else _DEFAULT_FLASH.moe_intermediate_size
            up_n = _DEFAULT_FLASH.moe_intermediate_size if PACKED_ROUTED_WEIGHTS else _DEFAULT_FLASH.hidden_size
            return up_k if name in {"ROUTED_UP_K", "ROUTED_DOWN_N"} else up_n
    if name in {"ATTENTION_FORMAT", "BF16_QA_KV", "FLASH", "QA_KV_DTYPE"}:
        _bound = True
        if name == "ATTENTION_FORMAT":
            return _attention
        if name == "BF16_QA_KV":
            return _attention.input_dtype == "BF16"
        if name == "FLASH":
            globals()[name] = replace(_DEFAULT_FLASH, rms_norm_eps=_attention.rms_norm_eps)
            return globals()[name]
        _KERNEL_TYPES[name] = "BF16" if _attention.input_dtype == "BF16" else "INT8"
    if name not in _DYNAMIC_EXTENTS and name not in _KERNEL_TYPES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import pypto.language as pl

    value = pl.dynamic("V41_" + name) if name in _DYNAMIC_EXTENTS else getattr(pl, _KERNEL_TYPES[name])
    globals()[name] = value
    return value
