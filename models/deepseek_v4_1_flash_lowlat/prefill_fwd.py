# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: devices=2
# ci: no-sim
"""Chunked single-request CED prefill with tensor-parallel weights and retained decode caches."""

if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "models.deepseek_v4_1_flash_lowlat"

import argparse
import inspect

import pypto.language as pl
import pypto.language.distributed as pld
import torch
from pypto.ir import DistributedConfig
from golden import TensorSpec, run
from golden.spec import SparseZero

from .config import (
    BLOCK_SIZE,
    COMPRESSED_CACHE_BYTES,
    COMPRESSED_POOL_UNIT_ROWS,
    D,
    DECODE_SEQ,
    DSPARK_DRAFT_LAYERS,
    FLASH,
    INDEX_CACHE_GROUP,
    LOCAL_H,
    LOCAL_O_GROUPS,
    LOCAL_O_WIDTH,
    MIN_WINDOW_TABLE_PAGES,
    MOE_INTER_LOCAL,
    MX_GROUP,
    N_EXPERTS,
    ROUTED_NZ,
    ROUTED_W13_PANEL_BYTES,
    ROUTED_W13_PANELS,
    ROUTED_W2_PANEL_BYTES,
    ROUTED_W2_PANELS,
    STATE_CAPACITY,
    TP_SIZE,
    VOCAB_PER_TP,
    W2_K,
    WEIGHT_BANK_SIZE,
    WINDOW_CACHE_BYTES,
)
from .engram import (
    ENGRAM_STORAGE,
    ENGRAM_K,
    ENGRAM_PAD_ID,
    ENGRAM_ROWS,
    ENGRAM_SHARD_ROWS,
    KV_OUT,
    KV_OUT_LOCAL,
    NGRAM_SIZE,
    N_HASH_COLS,
    N_HASH_HEADS,
    engram_lookup,
    engram_quant,
    engram_proj,
    _engram_gate_row,
    golden_engram_projection,
    zero_engram_window_sources,
)
from .gemm import mx_projection_tile, golden_mxfp8_linear_grouped_sum
from .lm_head import lm_head
from .prefill_cp_allgather import (
    REPLAY_ROW_BYTES,
    _engram_all2all_after,
    _gather_rows_after,
    prefill_cp_gather_rows,
    prefill_cp_ready,
    prefill_cp_redistribute_replay,
    prefill_tp_embed_scatter,
    retire_prefill_signals,
)
from .prefill_indexer import prefill_rows_cp
from .prefill_moe import local_active_rows
from .prefill_attention import HIST_DYN, MAIN_DYN, _quantize_latent
from .prefill_hc import (
    prefill_hc_capture_indexed,
    prefill_hc_head_norm,
    prefill_hc_post,
    prefill_hc_pre,
    prefill_mega_mhc,
)
from .prefill_utils import (
    PREFILL_MAX_TOKENS,
    make_prefill_plan,
    pack_prefill_cache,
    paged_slots,
    prefill_head_tail_rows,
    prefill_index_metadata,
    prefill_page_tables,
    prefill_ring_heap,
    prefill_store_tail,
    prefill_window_pages,
    window_metadata,
)
from .qkv_proj_rope import _window_postprocess, golden_rope_interleave
from .quant import _quantize_mxfp8_activation, unpack_fp8_nz
from .rmsnorm import golden_rms_norm, rms_norm
from .rope_tables import ROPE_ROWS_DYN, prepare_forward_rope_tables
from .prefill_swa import _fp4_keys, prefill_swa, rotate_tail
from .prefill_c2a_full import c2a_full_workspace, prefill_c2a_full
from .prefill_c1a_full import c1a_full_workspace, prefill_c1a_full, prefill_publish_decoder
from .prefill_c1a_reindex import c1a_reindex_workspace, allocate_reindex_metadata, prefill_c1a_reindex
from .prefill_c1a_reuse import prefill_c1a_reuse
from .prefill_layer import MR, MC, pad_attention, prefill_moe
from .sample import ARGMAX_WIDTH_TILE, _greedy_sample_logits
from .target_layers import (
    C2A_SOURCE_COUNT,
    FWD_C1A_TABLE_DYN,
    FWD_C2A_TABLE_DYN,
    FWD_CMP_BLOCKS_DYN,
    FWD_INDEX_BLOCKS_DYN,
    FWD_ORI_BLOCKS_DYN,
    FWD_STATE_BLOCKS_DYN,
    INDEX_SOURCE_COUNT,
    KV_SOURCE_COUNT,
    STATE_WIDTH,
    _slice_attn_weights,
    _slice_ffn_weights,
)

HC_MULT = FLASH.hc_mult
HC_DIM = FLASH.hc_dim
MIX_HC = FLASH.mix_hc
Q_LORA = FLASH.q_lora_rank
HEAD_DIM = FLASH.head_dim
ROPE_DIM = FLASH.qk_rope_head_dim
O_LORA = FLASH.o_lora_rank
O_GROUP_IN = FLASH.num_attention_heads * HEAD_DIM // FLASH.o_groups
INDEX_H = FLASH.index_n_heads
INDEX_DIM = FLASH.index_head_dim
INDEX_TOPK = FLASH.index_topk
CANDIDATES = FLASH.candidate_topk_blocks
N_LAYERS = FLASH.num_hidden_layers
VOCAB = FLASH.vocab_size
MAIN_IN = DSPARK_DRAFT_LAYERS * D
WINDOW = FLASH.sliding_window
PREFILL_LOGIT_ROWS = 16
DRAFT_ORI_BLOCKS_DYN = pl.dynamic("DRAFT_ORI_BLOCKS_DYN")

_shape = argparse.ArgumentParser(add_help=False)
_shape.add_argument("--capacity", type=int, default=64)
CAPACITY = _shape.parse_known_args()[0].capacity
if not 1 <= CAPACITY <= PREFILL_MAX_TOKENS:
    raise ValueError("Prefill capacity must be between 1 and 32768")
P = TP_SIZE
R = prefill_rows_cp(CAPACITY, P)
C = P * R
CMP_ROWS = P * max(R, 4)
S = (R + 15) // 16 * 16
H_LOCAL = LOCAL_H * HEAD_DIM
Q_ROWS = (R + 255) // 256 * 256
DRAFT_ROWS = min(S, WINDOW)
DRAFT_ROWS_ALL = P * DRAFT_ROWS
HC_TILE = 64 if R <= 128 else 128
ENGRAM_M_TILE = 128 if C >= 128 else 16
ENGRAM_M = (C + ENGRAM_M_TILE - 1) // ENGRAM_M_TILE * ENGRAM_M_TILE


def compute_prefill_engram_ids(
    prompt_ids,
    history_tail,
    engram_token_map,
    engram_multipliers,
    engram_primes,
    engram_offsets,
    *,
    capacity=None,
):
    """Hash raw tokens with newest-first committed history, including the decode mask boundary."""
    tokens = torch.as_tensor(prompt_ids, dtype=torch.long)
    history = torch.as_tensor(history_tail, dtype=torch.long)
    size = len(tokens) if capacity is None else capacity
    if tokens.ndim != 1 or history.ndim != 1 or size < len(tokens):
        raise ValueError("Expected a token vector and newest-first history within the chunk capacity")
    if (tokens < 0).any() or (tokens >= VOCAB).any():
        raise ValueError("Prompt IDs must be in the raw vocabulary")
    if engram_token_map.shape != (VOCAB,) or engram_multipliers.shape != (2, NGRAM_SIZE):
        raise ValueError("Invalid Engram token map or multiplier shape")
    if engram_primes.shape != (2, N_HASH_COLS) or engram_offsets.shape != (2, N_HASH_COLS):
        raise ValueError("Invalid Engram modulus or offset shape")
    if (engram_primes <= 0).any():
        raise ValueError("Engram moduli must be positive")
    prefix = torch.full((NGRAM_SIZE - 1,), -1, dtype=torch.long)
    keep = min(len(prefix), len(history))
    prefix[:keep] = history[:keep]
    result = torch.full((2, size, N_HASH_COLS), -1, dtype=torch.int32)
    if len(tokens):
        stream = torch.cat((prefix.flip(0), tokens))
        windows = stream.unfold(0, NGRAM_SIZE, 1).flip(1)
        masked = ((windows < 0) | (windows >= VOCAB)).cumsum(-1) > 0
        normalized = engram_token_map[windows.masked_fill(masked, ENGRAM_PAD_ID)].long()
        products = normalized[None, :, :] * engram_multipliers.long()[:, None, :]
        hashes = products[..., 0]
        for i in range(1, NGRAM_SIZE):
            hashes = hashes ^ products[..., i]
            sl = slice((i - 1) * N_HASH_HEADS, i * N_HASH_HEADS)
            physical = hashes[..., None] % engram_primes[:, None, sl] + engram_offsets[:, None, sl]
            if (physical < 0).any() or (physical > torch.iinfo(torch.int32).max).any():
                raise ValueError("Hash outside INT32 physical ID range")
            result[:, : len(tokens), sl] = physical.int()
    return result.reshape(-1, 1)


def _cache_layout(pages, window_pages, draft_pages):
    layout = {
        "window_cache_pool": ((N_LAYERS * window_pages, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES), torch.uint8),
        "compressed_cache_pool": ((5 * pages, 64, 1, COMPRESSED_CACHE_BYTES), torch.uint8),
        "index_cache_pool": ((5 * pages, 64, 1, INDEX_DIM // 2), torch.uint8),
        "index_cache_scale_pool": ((5 * pages, 64, 1, 4), torch.float8_e8m0fnu),
        "state_cache_pool": ((C2A_SOURCE_COUNT, STATE_CAPACITY, STATE_WIDTH), torch.float32),
    }
    if draft_pages is not None:
        layout["draft_window_cache"] = (
            (DSPARK_DRAFT_LAYERS, draft_pages, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES),
            torch.uint8,
        )
    return layout


def validate_prefill_caches(caches, *, max_seq_len=None, window_pages=None, dspark=False, tp_size=TP_SIZE):
    """Check native per-rank or rank-stacked decode pools and the physical page spans."""
    window = caches["window_cache_pool"]
    stacked = len(window.shape) == 5
    offset = int(stacked)
    pages = caches["compressed_cache_pool"].shape[offset] // 5
    if window_pages is None:
        window_pages = window.shape[offset] // N_LAYERS
    if max_seq_len is not None and pages * BLOCK_SIZE < max_seq_len:
        raise ValueError("Compressed cache capacity is shorter than the decode position limit")
    if pages < 1 or window_pages < MIN_WINDOW_TABLE_PAGES:
        raise ValueError("Insufficient physical cache pages")
    draft_pages = None
    if dspark or "draft_window_cache" in caches:
        if "draft_window_cache" not in caches:
            raise ValueError("Missing draft_window_cache")
        draft_pages = caches["draft_window_cache"].shape[offset + 1]
        if draft_pages < MIN_WINDOW_TABLE_PAGES:
            raise ValueError("Insufficient draft window pages")
    for name, (shape, dtype) in _cache_layout(pages, window_pages, draft_pages).items():
        expected = (tp_size, *shape) if stacked else shape
        value = caches.get(name)
        if value is None or tuple(value.shape) != expected or value.dtype != dtype:
            raise ValueError(f"{name} must have shape {expected} and dtype {dtype}")
        if isinstance(value, torch.Tensor) and not value.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    for name, limit in (
        ("target_window_table", window_pages),
        ("target_c2a_table", pages),
        ("target_c1a_table", pages),
        ("c2a_index_block_table", pages),
        ("c1a_index_block_table", pages),
        ("state_block_table", 1),
        ("draft_table", draft_pages),
    ):
        table = caches.get(name)
        if isinstance(table, torch.Tensor) and limit is not None:
            if table.dtype != torch.int32 or table.numel() == 0 or table.min() < 0 or table.max() >= limit:
                raise ValueError(f"Invalid page in {name}")


def _new_cache(name, shape, dtype):
    if dtype == torch.float32:
        return torch.zeros(shape)
    value = torch.full(shape, 127 if dtype == torch.float8_e8m0fnu else 0, dtype=torch.uint8)
    if name in ("window_cache_pool", "draft_window_cache", "compressed_cache_pool"):
        data = 256 if shape[-1] == COMPRESSED_CACHE_BYTES else 512
        value[..., data:].view(torch.bfloat16).fill_(1)
    return value.view(dtype)


def _single(value, default):
    if value is None:
        return default
    while isinstance(value, (tuple, list)):
        if len(value) != 1:
            raise ValueError("One request per pure TP group is required")
        value = value[0]
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError("Counts and positions must be integers")
    return value


def prepare_prefill_inputs(
    embedding_weight=None,
    embedding_ids=None,
    capacity=CAPACITY,
    *,
    prompt_ids=None,
    start_pos=0,
    query_lens=None,
    replay_lens=None,
    max_seq_len=None,
    cache_state=None,
    window_block_table=None,
    swa_valid_start=None,
    history_tail=None,
    dspark=False,
    tp_size=TP_SIZE,
    engram_token_map=None,
    engram_multipliers=None,
    engram_primes=None,
    engram_offsets=None,
):
    """Plan one chunk, retaining the previous plan's storage and window coverage.

    Reuse a prior plan at its committed end or restart at position zero.
    For external caches without coverage metadata, swa_valid_start declares
    the first readable position in the contiguous prefix ending at start_pos.
    """
    if embedding_ids is None and prompt_ids is None:
        prompt_ids, embedding_weight = embedding_weight, None
    if prompt_ids is not None and embedding_ids is not None:
        raise ValueError("Pass a single raw prompt vector")
    raw = torch.as_tensor(embedding_ids if prompt_ids is None else prompt_ids)
    if raw.ndim != 1 or raw.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected a one-dimensional integer prompt")
    raw = raw.long()
    count = _single(query_lens, len(raw))
    replay = _single(replay_lens, count)
    start = _single(start_pos, 0)
    valid_from = _single(swa_valid_start, 0)
    if tp_size not in (2, 4, 8) or not 0 < replay <= count == len(raw) <= capacity <= PREFILL_MAX_TOKENS:
        raise ValueError("Invalid query, replay or capacity for single-request prefill")
    end = start + count
    limit = _single(max_seq_len, min(FLASH.max_position_embeddings, max(capacity, end + DECODE_SEQ)))
    if not 0 <= valid_from <= start or not end <= limit <= FLASH.max_position_embeddings:
        raise ValueError("Prompt chunk outside the retained sequence range")
    if cache_state is not None and "window_valid_end" in cache_state:
        committed = cache_state["window_valid_end"]
        if start not in (0, committed):
            raise ValueError(f"Prior prefill plan requires start_pos=0 or the committed end {committed}")
    if history_tail is None:
        if start and cache_state is not None:
            history_tail = cache_state.get("history_tail")
        if start and history_tail is None:
            raise ValueError("A continued prompt requires newest-first raw history_tail")
        if history_tail is None:
            history_tail = []
    history = torch.as_tensor(history_tail, dtype=torch.long)
    if history.ndim != 1 or history.numel() < min(start, NGRAM_SIZE - 1):
        raise ValueError("Insufficient Engram history")
    history = history[: min(start, NGRAM_SIZE - 1)]
    pages = (limit + BLOCK_SIZE - 1) // BLOCK_SIZE
    window_pages = prefill_window_pages([limit - DECODE_SEQ], [0])
    if cache_state is not None:
        validate_prefill_caches(cache_state, max_seq_len=limit, dspark=dspark, tp_size=tp_size)
        if cache_state["window_cache_pool"].ndim != 4:
            raise ValueError("Pass one rank's retained caches to the host planner")
        pages = cache_state["compressed_cache_pool"].shape[0] // 5
        window_pages = cache_state["window_cache_pool"].shape[0] // N_LAYERS
    if window_block_table is not None:
        if window_block_table.ndim != 2 or window_block_table.dtype != torch.int32:
            raise ValueError("Expected an INT32 window page table")
        if cache_state is None:
            window_pages = window_block_table.shape[-1]
    draft_pages = None
    if dspark:
        draft_pages = window_pages if cache_state is None else cache_state["draft_window_cache"].shape[1]
    values = prefill_page_tables(
        pages, window_pages, draft_pages, cache_state=cache_state, window_block_table=window_block_table
    )
    for name, (shape, dtype) in _cache_layout(pages, window_pages, draft_pages).items():
        values[name] = _new_cache(name, shape, dtype) if cache_state is None else cache_state[name]
    validate_prefill_caches(values, max_seq_len=limit, dspark=dspark, tp_size=tp_size)
    if embedding_weight is not None:
        if tuple(embedding_weight.shape) not in ((tp_size, VOCAB // tp_size, D), (VOCAB // tp_size, D)):
            raise ValueError("Expected the decode embedding shard or a stack of TP shards")
        values["target_embedding_weight"] = embedding_weight
    defaults = (
        torch.arange(VOCAB, dtype=torch.int32),
        torch.arange(1, 2 * NGRAM_SIZE + 1).reshape(2, -1),
        torch.full((2, N_HASH_COLS), ENGRAM_ROWS, dtype=torch.int32),
        torch.zeros(2, N_HASH_COLS, dtype=torch.int32),
    )
    supplied = (engram_token_map, engram_multipliers, engram_primes, engram_offsets)
    if any(x is None for x in supplied) and not all(x is None for x in supplied):
        raise ValueError("Provide all four Engram hash tables together")
    values["engram_ids"] = compute_prefill_engram_ids(
        raw, history, *(defaults if engram_token_map is None else supplied), capacity=capacity
    )
    if (values["engram_ids"] >= ENGRAM_ROWS).any():
        raise ValueError("Hash outside configured Engram tables")
    values["history_tail"] = torch.cat((raw.flip(0), history))[: NGRAM_SIZE - 1].clone()
    values["freqs_cos"], values["freqs_sin"] = prepare_forward_rope_tables(limit)
    local = prefill_rows_cp(capacity, tp_size)
    total = local * tp_size
    draft_rows = min((local + 15) // 16 * 16, WINDOW)

    def covered_start(field, published):
        """Extend the new suffix only across contiguous retained rows."""
        if cache_state is None:
            return published
        if "window_valid_end" not in cache_state:
            return valid_from if swa_valid_start is not None and published == start else published
        first = cache_state.get(field, published)
        if first <= published <= cache_state["window_valid_end"]:
            return max(first, valid_from)
        return published

    encoder_start = covered_start("encoder_window_valid_start", start)
    decoder_start = covered_start("window_valid_start", end - replay)
    values["encoder_window_valid_start"] = max(encoder_start, end - WINDOW)
    values["window_valid_start"] = max(encoder_start, decoder_start, end - WINDOW)
    if dspark:
        draft_start = covered_start("draft_window_valid_start", end - replay)
        values["draft_window_valid_start"] = max(draft_start, end - WINDOW)
    values["window_valid_end"] = end
    hist = max(1, min(end - replay, WINDOW - 1))
    values.update(
        counts=torch.zeros(2 + tp_size, dtype=torch.int32),
        embedding_ids=torch.full((total,), -1, dtype=torch.int32),
        replay_rows=torch.full((capacity,), -1, dtype=torch.int32),
        position_ids=torch.full((2, capacity), -1, dtype=torch.int32),
        window_slots=torch.full((2, capacity), -1, dtype=torch.int64),
        window_indices=torch.full((2, capacity, WINDOW), -1, dtype=torch.int32),
        history_slots=torch.full((2, hist), -1, dtype=torch.int32),
        main_slots=torch.full((2, end), -1, dtype=torch.int32),
        restore_indices=torch.full((2, capacity), -1, dtype=torch.int32),
        q_rows=torch.full((tp_size, 2, local), -1, dtype=torch.int32),
        q_positions=torch.zeros((tp_size, 2, local), dtype=torch.int32),
        q_window_indices=torch.full((tp_size, 2, local, WINDOW), -1, dtype=torch.int32),
        index_ranges=torch.zeros((tp_size, 2, 3, local), dtype=torch.int32),
        draft_context_slots=torch.full((capacity,), -1, dtype=torch.int64),
        draft_source_rows=torch.zeros((tp_size, draft_rows), dtype=torch.int32),
        draft_positions=torch.zeros((tp_size, draft_rows), dtype=torch.int32),
        draft_slots=torch.full((tp_size * draft_rows,), -1, dtype=torch.int64),
        logit_rows=torch.full((tp_size, PREFILL_LOGIT_ROWS), -1, dtype=torch.int32),
    )
    values["counts"][:2] = torch.tensor([count, replay])
    values["replay_rows"][:replay] = torch.arange(count - replay, count)
    for stage, n in enumerate((count, replay)):
        positions = torch.arange(end - n, end, dtype=torch.int32)
        requests = torch.zeros_like(positions)
        lower = decoder_start if stage else encoder_start
        slots, window, _ = window_metadata(
            positions,
            requests,
            values["target_window_table"],
            rolling=True,
            swa_valid_starts=torch.tensor([lower]),
        )
        slots = prefill_store_tail(slots, [n])
        ratio = 2 - stage
        prefix = values["target_c1a_table" if stage else "target_c2a_table"]
        planned, history_slots, main = make_prefill_plan(
            window, [n], [end - n], hist, prefix, ratio, end, pages * (BLOCK_SIZE // ratio)
        )
        values["position_ids"][stage, :n] = positions
        values["window_slots"][stage, :n] = slots
        values["window_indices"][stage, :n] = planned
        values["history_slots"][stage] = history_slots
        values["main_slots"][stage] = main
        if not stage:
            for family, divisor in (("c2a", 2), ("c1a", 1)):
                target = torch.full((capacity,), -1, dtype=torch.int64)
                table = values[f"target_{family}_table"]
                target[:n] = paged_slots(positions, requests, table, BLOCK_SIZE // divisor, divisor, True)
                values[f"{family}_compressed_slots"] = target
        else:
            draft_table = values["draft_table"][0] if dspark else values["target_window_table"]
            draft = prefill_store_tail(paged_slots(positions, requests, draft_table, rolling=True), [n])
            values["draft_context_slots"][:n] = draft
        ranges = torch.stack(prefill_index_metadata([n], [end - n], ratio, n))
        for rank, rows in enumerate(prefill_head_tail_rows([n], tp_size)):
            k = len(rows)
            values["q_rows"][rank, stage, :k] = rows
            values["q_positions"][rank, stage, :k] = positions[rows]
            values["q_window_indices"][rank, stage, :k] = planned[rows]
            values["index_ranges"][rank, stage, :, :k] = ranges[:, rows]
            values["restore_indices"][stage, rows] = rank * local + torch.arange(k, dtype=torch.int32)
            if not stage:
                values["embedding_ids"][rank * local : rank * local + k] = raw[rows].int()
            else:
                kept = (draft[rows] >= 0).nonzero().flatten()
                vals = rows[kept]
                length = len(kept)
                values["counts"][rank + 2] = length
                values["draft_source_rows"][rank, :length] = kept.int()
                values["draft_positions"][rank, :length] = positions[vals]
                values["draft_slots"][rank * draft_rows : rank * draft_rows + length] = draft[vals]
                if k and int(rows[-1]) == n - 1:
                    values["logit_rows"][rank, 0] = k - 1
    values["head_owner"] = torch.tensor(
        [int(values["restore_indices"][1, replay - 1]) // local], dtype=torch.int32
    )
    return values


def golden_prefill_engram(hidden, ids, payload, scales, wkv, wkv_scale, gain):
    """Evaluate one Engram bank from split TP lookup tables and ND projection shards."""
    rows = payload.shape[1]
    indices = ids.reshape(len(hidden), -1).long()
    if (indices >= len(payload) * rows).any():
        raise ValueError("Invalid lookup ID")
    owner, token = indices.clamp_min(0) // rows, indices.clamp_min(0) % rows
    data = payload[owner, token].view(torch.float8_e4m3fn).float()
    codes = scales[owner, token].int().repeat_interleave(32, -1)
    lookup = torch.ldexp(data, codes - 127).masked_fill((indices < 0)[..., None], 0).flatten(1).bfloat16()
    q, scale = _quantize_mxfp8_activation(lookup, scale_alg=0)
    activation = (q.float() * scale.unsqueeze(-1)).flatten(1)
    kv = golden_engram_projection(activation, wkv, wkv_scale).reshape(len(hidden), HC_MULT + 1, -1).float()
    x, keys = hidden.float(), kv[:, :HC_MULT]
    dot = (x * gain * keys).sum(-1) * x.shape[-1] ** -0.5
    dot *= torch.rsqrt(x.square().mean(-1) + FLASH.rms_norm_eps) * torch.rsqrt(
        keys.square().mean(-1) + FLASH.rms_norm_eps
    )
    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
    return (x + gate[..., None] * kv[:, HC_MULT:]).bfloat16()


def golden_publish_draft_kv(
    hidden, main_weight, main_scale, main_norm, wkv, wkv_scale, kv_norm, cosine, sine, positions, slots, cache
):
    """Publish the retained draft suffix using the native lowlat 544-byte record."""
    active = slots >= 0
    if not active.any():
        return cache
    pos = positions[active].long()
    projected = golden_mxfp8_linear_grouped_sum(
        hidden[active], unpack_fp8_nz(main_weight), main_scale, output_dtype=torch.bfloat16
    )
    normalized = golden_rms_norm(projected, main_norm)
    for layer in range(DSPARK_DRAFT_LAYERS):
        keys = golden_mxfp8_linear_grouped_sum(
            normalized, unpack_fp8_nz(wkv[layer]), wkv_scale[layer], output_dtype=torch.bfloat16
        )
        keys = golden_rms_norm(keys, kv_norm[layer])
        keys[:, -ROPE_DIM:] = golden_rope_interleave(keys[:, -ROPE_DIM:], cosine[pos], sine[pos])
        flat = cache[layer].view(-1, WINDOW_CACHE_BYTES)
        flat[slots[active].long()] = pack_prefill_cache(keys)
    return cache


@pl.jit.inline(auto_scope=False)
def prefill_engram(
    residual: pl.Tensor,
    ids: pl.Tensor,
    local_rows: pl.Tensor,
    engram_scales: pld.DistributedTensor,
    engram_payload: pld.DistributedTensor,
    wkv: pl.Tensor,
    wkv_scale: pl.Tensor,
    gain: pl.Tensor,
    x_window: pld.DistributedTensor,
    sx_window: pld.DistributedTensor,
    x_arrived: pld.DistributedTensor,
    kv_window: pld.DistributedTensor,
    kv_arrived: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32],
    bank: pl.Scalar[pl.INDEX],
    ready: pl.Scalar[pl.TASK_ID],
):
    """Look up local rows, gather OCP bytes and route projected TP columns back to sequence owners."""
    epoch = pl.cast(bank + 1, pl.INT32)
    all_ids = pl.create_tensor([2 * R * N_HASH_COLS, 1], dtype=pl.INT32)
    dst_ids = pl.reshape(all_ids, [2 * R, N_HASH_COLS])
    source = pl.reshape(ids, [2 * CAPACITY, N_HASH_COLS])
    workers = pl.min(R, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="prefill_engram_ids"):
        for row in pl.range(pl.tile.get_block_idx(), R, workers):
            token = pl.read(local_rows, [row])
            dest = bank * R + row
            if token >= 0:
                offset = bank * CAPACITY + token
                dst_ids[dest : dest + 1, :] = source[offset : offset + 1, :]
            else:
                dst_ids[dest : dest + 1, :] = pl.full([1, N_HASH_COLS], dtype=pl.INT32, value=-1)
    lookup = pl.create_tensor([R * N_HASH_COLS, 256], dtype=pl.BF16)
    lookup = engram_lookup(all_ids, engram_payload, engram_scales, lookup, bank, ENGRAM_SHARD_ROWS, ready)
    activation = pl.reshape(lookup, [R, ENGRAM_K])
    quantized, codes = engram_quant(activation, R, 16)
    # Transfer the raw bytes through the distributed integer windows.
    with pl.at(
        level=pl.Level.CORE_GROUP, name_hint="engram_reuse", deps=[ready], allow_early_resolve=False
    ) as free:
        for peer in pl.range(P):
            pld.system.wait(x_arrived, [peer, 0], 2 * (epoch - 1), cmp=pld.WaitCmp.Ge)
    send_workers = pl.min(C // 2, pl.system.available_aiv_count())
    with pl.spmd(send_workers, name_hint="engram_input_allgather", deps=[free]) as sent:
        for work in pl.range(pl.tile.get_block_idx(), C // 2, send_workers):
            peer = work % P
            first = work // P * 2
            dst = rank * R + first
            q = pl.load(quantized, [first, 0], [2, ENGRAM_K])
            sf = pl.load(codes, [first, 0], [2, 192])
            pld.tile.remote_store(pl.reinterpret_view(q, pl.INT8), x_window, peer, [dst, 0])
            pld.tile.remote_store(pl.reinterpret_view(sf, pl.UINT8), sx_window, peer, [dst, 0])
        pl.system.fence()
    gathered = prefill_cp_ready(x_arrived, 0, rank, sent, P, 2 * epoch - 1)
    x = pl.create_tensor([ENGRAM_M, ENGRAM_K], dtype=pl.FP8E4M3FN)
    sx = pl.create_tensor([ENGRAM_M, ENGRAM_K // 32], dtype=pl.FP8E8M0)
    with pl.spmd(
        pl.min(C, pl.system.available_aiv_count()), name_hint="engram_input_rows", deps=[gathered]
    ) as copied:
        for row in pl.range(pl.tile.get_block_idx(), ENGRAM_M, pl.tile.get_block_num()):
            if row < C:
                bits = pl.load(x_window, [row, 0], [1, ENGRAM_K])
                exponents = pl.load(sx_window, [row, 0], [1, 192])
            else:
                bits = pl.tile.full([1, ENGRAM_K], dtype=pl.INT8, value=0)
                exponents = pl.tile.full([1, 192], dtype=pl.UINT8, value=0)
            pl.store(pl.reinterpret_view(bits, pl.FP8E4M3FN), [row, 0], x)
            pl.store(pl.reinterpret_view(exponents, pl.FP8E8M0), [row, 0], sx)
    x_done = prefill_cp_ready(x_arrived, 0, rank, copied, P, 2 * epoch)
    projected = pl.create_tensor([C, KV_OUT_LOCAL], dtype=pl.BF16)
    projected = engram_proj(
        x, wkv, sx, wkv_scale, projected, C, ENGRAM_M_TILE, 128, 128, 4, False, 2, 2, 1, 3, 2, 256
    )
    kv = pl.create_tensor([R, KV_OUT], dtype=pl.BF16)
    kv, received = _engram_all2all_after(projected, kv_window, kv_arrived, kv, rank, epoch, x_done)
    streams = pl.reshape(residual, [R * HC_MULT, D])
    with pl.spmd(
        pl.min(R * HC_MULT, pl.system.available_aiv_count()), name_hint="prefill_engram_gate", deps=[received]
    ):
        for work in pl.range(pl.tile.get_block_idx(), R * HC_MULT, pl.tile.get_block_num()):
            stream = work % HC_MULT
            hidden = pl.cast(pl.load(streams, [work, 0], [1, D], target_memory=pl.Mem.Vec), pl.FP32)
            key = pl.load(kv, [work // HC_MULT, stream * D], [1, D], target_memory=pl.Mem.Vec)
            value = pl.load(kv, [work // HC_MULT, HC_MULT * D], [1, D], target_memory=pl.Mem.Vec)
            weight = pl.load(gain, [stream, 0], [1, D], target_memory=pl.Mem.Vec)
            updated = pl.create_tile([D], dtype=pl.FP32, target_memory=pl.Mem.Vec)
            updated = _engram_gate_row(
                pl.reshape(hidden, [D]),
                pl.reshape(key, [D]),
                pl.reshape(value, [D]),
                pl.reshape(weight, [D]),
                updated,
            )
            rounded = pl.cast(updated, pl.BF16, mode="rint")
            pl.store(pl.reshape(rounded, [1, D]), [work, 0], streams)
    return residual


@pl.jit.inline(auto_scope=False)
def _draft_project(
    data: pl.Tensor,
    scale: pl.Tensor,
    weight: pl.Tensor,
    factors: pl.Tensor,
    projected: pl.Tensor,
    width: pl.constexpr,
    cols: pl.constexpr,
    n_tile: pl.constexpr,
    k_tile: pl.constexpr,
    active: pl.Scalar[pl.INT32],
):
    nz: pl.Tensor[weight.shape, pl.FP8E4M3FN, pl.NZ] = weight[:]
    jobs = (active + 15) // 16 * (cols // n_tile)
    workers = pl.max(1, pl.min(jobs, pl.system.available_cluster_count()))
    with pl.spmd(workers, name_hint="draft_context_projection"):
        for job in pl.range(pl.tile.get_block_idx(), jobs, workers):
            row = job // (cols // n_tile) * 16
            col = job % (cols // n_tile) * n_tile
            acc = mx_projection_tile(
                data,
                scale,
                nz,
                factors,
                row,
                0,
                col,
                width,
                k_tile,
                n_tile,
                banks=1,
                batched_nz=False,
                scale_slot=0,
            )
            pl.store(acc, [row, col], projected)
    return projected


@pl.jit.inline(auto_scope=False)
def prefill_publish_draft_kv(
    hidden: pl.Tensor,
    draft_main_proj_weight: pl.Tensor,
    draft_main_proj_scale: pl.Tensor,
    draft_main_norm_weight: pl.Tensor,
    draft_wkv: pl.Tensor,
    draft_wkv_scale: pl.Tensor,
    draft_kv_norm_weight: pl.Tensor,
    cosine: pl.Tensor,
    sine: pl.Tensor,
    positions: pl.Tensor,
    slots: pl.Tensor,
    cache: pl.Tensor,
    window: pld.DistributedTensor,
    arrived: pld.DistributedTensor,
    active: pl.Scalar[pl.INT32],
    rank: pl.Scalar[pl.INT32],
    sampled_done: pl.Scalar[pl.TASK_ID],
):
    """Project captured rows locally, then publish the three packed context banks to all TP ranks."""
    payload, codes = _quantize_latent(hidden, active, MAIN_IN)
    projected = pl.create_tensor([DRAFT_ROWS, D], dtype=pl.BF16)
    projected = _draft_project(
        payload, codes, draft_main_proj_weight, draft_main_proj_scale, projected, MAIN_IN, D, 160, 384, active
    )
    norm = pl.create_tensor([DRAFT_ROWS, D], dtype=pl.BF16)
    rms_norm(projected, draft_main_norm_weight, norm, active, D, True)
    x, sx = _quantize_latent(norm, active, D)
    pages = pl.tensor.dim(cache, 1)
    # Order the exchanges after greedy sampling while local projections can overlap the target head.
    draft_done = sampled_done
    for layer in pl.range(DSPARK_DRAFT_LAYERS):
        kv = pl.create_tensor([DRAFT_ROWS, HEAD_DIM], dtype=pl.BF16)
        kv = _draft_project(
            x, sx, draft_wkv[layer], draft_wkv_scale[layer], kv, D, HEAD_DIM, 128, 256, active
        )
        local = pl.create_tensor([DRAFT_ROWS, WINDOW_CACHE_BYTES], dtype=pl.UINT8)
        workers = pl.min(DRAFT_ROWS // 8, pl.system.available_aiv_count())
        with pl.spmd(workers, name_hint="prefill_draft_pack"):
            gamma = pl.load(draft_kv_norm_weight, [layer, 0], [1, HEAD_DIM], target_memory=pl.Mem.Vec)
            for row in pl.range(pl.tile.get_block_idx() * 8, DRAFT_ROWS, workers * 8):
                live = pl.max(0, pl.min(8, active - row))
                if live > 0:
                    values = pl.load(kv, [row, 0], [8, HEAD_DIM], target_memory=pl.Mem.Vec)
                    cos = pl.tile.create([8, 32], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                    sin = pl.tile.create([8, 32], dtype=pl.FP32, target_memory=pl.Mem.Vec)
                    for i in pl.range(live):
                        pos = pl.read(positions, [row + i])
                        cos = pl.tile.gather_row(cos, cosine, [i, 0], [pos, 0], [1, 32])
                        sin = pl.tile.gather_row(sin, sine, [i, 0], [pos, 0], [1, 32])
                    data, scales = _window_postprocess(
                        pl.reshape(values, [4096]),
                        pl.reshape(gamma, [HEAD_DIM]),
                        pl.reshape(cos, [256]),
                        pl.reshape(sin, [256]),
                        live,
                    )
                    factors = pl.reinterpret_view(scales, pl.UINT8, shape=[8, 32])
                    pl.store(
                        pl.set_validshape(pl.reshape(data, [8, HEAD_DIM]), live, HEAD_DIM), [row, 0], local
                    )
                    pl.store(pl.set_validshape(factors, live, 32), [row, HEAD_DIM], local)
                if live < 8:
                    zero = pl.tile.full([8, WINDOW_CACHE_BYTES], dtype=pl.UINT8, value=0)
                    pl.store(pl.set_validshape(zero, 8 - live, WINDOW_CACHE_BYTES), [row + live, 0], local)
        storage = pl.create_tensor([DRAFT_ROWS_ALL, WINDOW_CACHE_BYTES], dtype=pl.UINT8)
        records, draft_done = _gather_rows_after(
            local,
            window,
            arrived,
            storage,
            0,
            rank,
            DRAFT_ROWS_ALL,
            pl.cast(layer + 1, pl.INT32),
            P,
            WINDOW_CACHE_BYTES,
            draft_done,
        )
        flat = pl.reshape(cache[layer], [pages * BLOCK_SIZE, WINDOW_CACHE_BYTES])
        with pl.spmd(
            pl.min(DRAFT_ROWS_ALL, pl.system.available_aiv_count()),
            name_hint="prefill_draft_publish",
            deps=[draft_done],
        ) as written:
            for idx in pl.range(pl.tile.get_block_idx(), DRAFT_ROWS_ALL, pl.tile.get_block_num()):
                slot = pl.read(slots, [idx])
                if slot >= 0:
                    flat[slot : slot + 1, :] = records[idx : idx + 1, :]
    return cache


@pl.jit.inline(auto_scope=False)
def prefill_head_rows(
    previous: pl.Tensor,
    residual: pl.Tensor,
    pre: pl.Tensor,
    post: pl.Tensor,
    mix: pl.Tensor,
    norm_weight: pl.Tensor,
    logit_rows: pl.Tensor,
    head_owner: pl.Tensor,
    window: pld.DistributedTensor,
    arrived: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32],
    ready: pl.Scalar[pl.TASK_ID],
    hidden_states: pl.Tensor,
):
    """Resolve the final lazy HC state for the last prompt token on its sequence owner."""
    selected = pl.create_tensor([PREFILL_LOGIT_ROWS, D], dtype=pl.BF16)
    streams = pl.create_tensor([PREFILL_LOGIT_ROWS, HC_MULT, D], dtype=pl.BF16)
    sel_pre = pl.create_tensor([PREFILL_LOGIT_ROWS, HC_MULT], dtype=pl.FP32)
    sel_post = pl.create_tensor([PREFILL_LOGIT_ROWS, HC_MULT, 1], dtype=pl.FP32)
    sel_mix = pl.create_tensor([PREFILL_LOGIT_ROWS, HC_MULT, HC_MULT], dtype=pl.FP32)
    with pl.spmd(
        1,
        name_hint="prefill_select_hc",
        deps=[ready],
    ):
        for row in pl.range(pl.tile.get_block_idx(), PREFILL_LOGIT_ROWS, pl.tile.get_block_num()):
            src = pl.read(logit_rows, [row])
            if src >= 0:
                selected[row : row + 1, :] = previous[src : src + 1, :]
                for i in pl.range(HC_MULT):
                    streams[row : row + 1, i : i + 1, :] = residual[src : src + 1, i : i + 1, :]
                    pl.write(sel_pre, [row, i], pl.read(pre, [src, i, 0]))
                    pl.write(sel_post, [row, i, 0], pl.read(post, [src, i, 0]))
                    for j in pl.range(HC_MULT):
                        pl.write(sel_mix, [row, i, j], pl.read(mix, [src, i, j]))
            else:
                selected[row : row + 1, :] = pl.full([1, D], dtype=pl.BF16, value=0.0)
                for i in pl.range(HC_MULT):
                    streams[row : row + 1, i : i + 1, :] = pl.full([1, 1, D], dtype=pl.BF16, value=0.0)
                    pl.write(sel_pre, [row, i], 0.0)
                    pl.write(sel_post, [row, i, 0], 0.0)
                    for j in pl.range(HC_MULT):
                        pl.write(sel_mix, [row, i, j], 0.0)
    final = pl.create_tensor([PREFILL_LOGIT_ROWS, HC_MULT, D], dtype=pl.BF16)
    deps = pl.array.create(2, pl.TASK_ID)
    deps[0] = ready
    prefill_hc_post(selected, streams, sel_post, sel_mix, final, D // 2, deps, 1)
    normalized = pl.create_tensor([PREFILL_LOGIT_ROWS, D], dtype=pl.BF16)
    with pl.scope():
        prefill_hc_head_norm(final, sel_pre, norm_weight, normalized, 64)
    storage = pl.create_tensor([P, D], dtype=pl.BF16)
    gathered, received = prefill_cp_gather_rows(
        normalized[0:1, :], window, arrived, storage, 0, rank, P, 1, P, D
    )
    lm_rows = pl.create_tensor([PREFILL_LOGIT_ROWS], dtype=pl.INT32)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_head_rows", deps=[received]):
        owner = pl.read(head_owner, [0])
        hidden_states[0:1, :] = gathered[owner : owner + 1, :]
        pl.write(lm_rows, [0], pl.cast(0, pl.INT32))
        for i in pl.range(1, PREFILL_LOGIT_ROWS):
            hidden_states[i : i + 1, :] = pl.full([1, D], dtype=pl.BF16, value=0.0)
            pl.write(lm_rows, [i], pl.cast(-1, pl.INT32))
    return lm_rows


@pl.jit.inline(auto_scope=False)
def _quantize_attention_input(
    normalized: pl.Tensor,
    payload: pl.Tensor,
    scales: pl.Tensor,
    active: pl.Scalar[pl.INT32],
):
    """Use decode's OCP quantizer with the prefill QA/KV projector's pair-major scale layout."""
    tasks = ((active + 15) // 16) * (D // 1024)
    workers = pl.max(1, pl.min(tasks, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="prefill_ocp_qa_kv"):
        for task in pl.range(pl.tile.get_block_idx(), tasks, workers):
            row = task // (D // 1024) * 16
            col = task % (D // 1024) * 1024
            live = pl.min(16, active - row)
            x = pl.load(normalized, [row, col], [16, 1024], valid_shape=[live, 1024])
            padded = pl.set_validshape(pl.fillpad(x, pad_value=pl.PadValue.zero), 16, 1024)
            q, sf = pl.quant_mx(padded, group_axis=1, quant_scale_alg="ocp")
            pl.store(pl.set_validshape(q, live, 1024), [row, col], payload)
            # Each MX_A_ZZ box stores one adjacent E8M0 pair for each of 16 rows.
            codes = pl.reinterpret_view(pl.reshape(sf, [512]), pl.UINT8)
            pairs = pl.reinterpret_view(codes, pl.INT16, shape=[16, 16])
            pl.store(pl.set_validshape(pairs, 16, live), [col // 64, row], scales)
    return payload, scales


@pl.jit.inline(auto_scope=False)
def prefill_fwd(
    embedding_ids: pl.Tensor[[C], pl.INT32],
    engram_ids: pl.Tensor[[2 * CAPACITY * N_HASH_COLS, 1], pl.INT32],
    counts: pl.Tensor[[2 + P], pl.INT32],
    replay_rows: pl.Tensor[[CAPACITY], pl.INT32],
    position_ids: pl.Tensor[[2, CAPACITY], pl.INT32],
    q_rows: pl.Tensor[[2, R], pl.INT32],
    q_positions: pl.Tensor[[2, R], pl.INT32],
    q_window_indices: pl.Tensor[[2, R, WINDOW], pl.INT32],
    index_ranges: pl.Tensor[[2, 3, R], pl.INT32],
    restore_indices: pl.Tensor[[2, CAPACITY], pl.INT32],
    window_slots: pl.Tensor[[2, CAPACITY], pl.INT64],
    history_slots: pl.Tensor[[2, HIST_DYN], pl.INT32],
    main_slots: pl.Tensor[[2, MAIN_DYN], pl.INT32],
    c2a_compressed_slots: pl.Tensor[[CAPACITY], pl.INT64],
    c1a_compressed_slots: pl.Tensor[[CAPACITY], pl.INT64],
    head_owner: pl.Tensor[[1], pl.INT32],
    logit_rows: pl.Tensor[[PREFILL_LOGIT_ROWS], pl.INT32],
    target_embedding_weight: pl.Tensor[[VOCAB_PER_TP, D], pl.BF16],
    engram_scales: pld.DistributedTensor[[2 * ENGRAM_SHARD_ROWS, 8], pl.UINT8],
    engram_payload: pld.DistributedTensor[[2 * ENGRAM_SHARD_ROWS, 256], pl.UINT8],
    engram_wkv: pl.Tensor[[2, ENGRAM_K, KV_OUT_LOCAL], pl.FP8E4M3FN],
    engram_wkv_scale: pl.Tensor[[2 * (ENGRAM_K // 32), KV_OUT_LOCAL], pl.FP8E8M0],
    engram_weight: pl.Tensor[[2, HC_MULT, D], pl.FP32],
    hc_attn_fn: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[WEIGHT_BANK_SIZE * 3], pl.FP32],
    hc_attn_base: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * D], pl.BF16],
    wq_a: pl.Tensor[[WEIGHT_BANK_SIZE, D, Q_LORA], pl.FP8E4M3FN],
    wq_a_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), Q_LORA], pl.FP8E8M0],
    q_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[WEIGHT_BANK_SIZE, Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN],
    wq_b_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (Q_LORA // MX_GROUP), LOCAL_H * HEAD_DIM], pl.FP8E8M0],
    wkv: pl.Tensor[[WEIGHT_BANK_SIZE, D, HEAD_DIM], pl.FP8E4M3FN],
    wkv_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), HEAD_DIM], pl.FP8E8M0],
    kv_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[WEIGHT_BANK_SIZE, LOCAL_O_GROUPS * O_GROUP_IN, O_LORA], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[WEIGHT_BANK_SIZE, LOCAL_O_GROUPS * O_GROUP_IN // 32, O_LORA], pl.FP8E8M0],
    wo_b: pl.Tensor[[WEIGHT_BANK_SIZE, LOCAL_O_WIDTH, D], pl.FP8E4M3FN],
    wo_b_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (LOCAL_O_WIDTH // MX_GROUP), D], pl.FP8E8M0],
    freqs_cos: pl.Tensor[[2, ROPE_ROWS_DYN, ROPE_DIM // 2], pl.FP32],
    freqs_sin: pl.Tensor[[2, ROPE_ROWS_DYN, ROPE_DIM // 2], pl.FP32],
    c2a_index_block_table: pl.Tensor[[1, FWD_C2A_TABLE_DYN], pl.INT32],
    c1a_index_block_table: pl.Tensor[[1, FWD_C1A_TABLE_DYN], pl.INT32],
    c2a_compressor_wkv: pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16, pl.NZ],
    c2a_compressor_wgate: pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16, pl.NZ],
    c1a_compressor_wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    state_block_table: pl.Tensor[[1, 1], pl.INT32],
    compressor_norm_weight: pl.Tensor[[KV_SOURCE_COUNT * HEAD_DIM], pl.BF16],
    index_wk: pl.Tensor[[INDEX_SOURCE_COUNT, HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ],
    index_norm_weight: pl.Tensor[[INDEX_SOURCE_COUNT * INDEX_DIM], pl.BF16],
    index_wq_b: pl.Tensor[[INDEX_SOURCE_COUNT, Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN],
    index_wq_b_scale: pl.Tensor[[INDEX_SOURCE_COUNT * (Q_LORA // MX_GROUP), INDEX_H * INDEX_DIM], pl.FP8E8M0],
    index_weights_proj: pl.Tensor[[INDEX_SOURCE_COUNT, D, INDEX_H], pl.BF16, pl.NZ],
    hc_ffn_fn: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[WEIGHT_BANK_SIZE * 3], pl.FP32],
    hc_ffn_base: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC], pl.FP32],
    ffn_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * D], pl.BF16],
    gate_weight: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, D], pl.BF16],
    correction_bias: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS], pl.FP32],
    routed_w13: pl.Tensor[
        [WEIGHT_BANK_SIZE * N_EXPERTS, ROUTED_W13_PANELS, 2, D // 2, ROUTED_W13_PANEL_BYTES], pl.UINT8
    ],
    routed_w13_scale: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, D // MX_GROUP * (2 * W2_K)], pl.FP8E8M0],
    routed_w2: pl.Tensor[
        [WEIGHT_BANK_SIZE * N_EXPERTS, ROUTED_W2_PANELS, W2_K, ROUTED_W2_PANEL_BYTES], pl.UINT8
    ],
    routed_w2_scale: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, W2_K // MX_GROUP * D], pl.FP8E8M0],
    shared_w1: pl.Tensor[[WEIGHT_BANK_SIZE, D, MOE_INTER_LOCAL], pl.FP8E4M3FN],
    shared_w1_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER_LOCAL], pl.FP8E8M0],
    shared_w2: pl.Tensor[[WEIGHT_BANK_SIZE, W2_K, D], pl.FP8E4M3FN],
    shared_w2_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (W2_K // MX_GROUP), D], pl.FP8E8M0],
    shared_w3: pl.Tensor[[WEIGHT_BANK_SIZE, D, MOE_INTER_LOCAL], pl.FP8E4M3FN],
    shared_w3_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER_LOCAL], pl.FP8E8M0],
    final_norm_weight: pl.Tensor[[D], pl.BF16],
    lm_head_weight: pl.Tensor[[D, VOCAB_PER_TP], pl.BF16, pl.NZ],
    kv_window: pld.DistributedTensor,
    kv_arrived: pld.DistributedTensor,
    q_latent_window: pld.DistributedTensor,
    q_latent_scale_window: pld.DistributedTensor,
    q_latent_arrived: pld.DistributedTensor,
    q_window: pld.DistributedTensor,
    q_arrived: pld.DistributedTensor,
    sink_window: pld.DistributedTensor,
    sink_arrived: pld.DistributedTensor,
    o_window: pld.DistributedTensor,
    o_scale_window: pld.DistributedTensor,
    o_arrived: pld.DistributedTensor,
    reduce_window: pld.DistributedTensor,
    reduce_arrived: pld.DistributedTensor,
    moe_x: pld.DistributedTensor,
    moe_sx: pld.DistributedTensor,
    moe_ids: pld.DistributedTensor,
    moe_weights: pld.DistributedTensor,
    moe_arrived: pld.DistributedTensor,
    moe_scatter: pld.DistributedTensor,
    moe_scatter_arrived: pld.DistributedTensor,
    cmp_window: pld.DistributedTensor,
    cmp_arrived: pld.DistributedTensor,
    c2a_tail_window: pld.DistributedTensor,
    c2a_tail_arrived: pld.DistributedTensor,
    embed_window: pld.DistributedTensor,
    embed_arrived: pld.DistributedTensor,
    engram_x: pld.DistributedTensor,
    engram_sx: pld.DistributedTensor,
    engram_arrived: pld.DistributedTensor,
    engram_kv: pld.DistributedTensor,
    engram_kv_arrived: pld.DistributedTensor,
    replay_window: pld.DistributedTensor,
    replay_arrived: pld.DistributedTensor,
    head_window: pld.DistributedTensor,
    head_arrived: pld.DistributedTensor,
    lm_window: pld.DistributedTensor,
    lm_arrived: pld.DistributedTensor,
    window_cache_pool: pl.InOut[pl.Tensor[[FWD_ORI_BLOCKS_DYN, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    compressed_cache_pool: pl.InOut[
        pl.Tensor[[FWD_CMP_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, COMPRESSED_CACHE_BYTES], pl.UINT8]
    ],
    index_cache_pool: pl.InOut[
        pl.Tensor[[FWD_INDEX_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // 2], pl.UINT8]
    ],
    index_cache_scale_pool: pl.InOut[
        pl.Tensor[
            [FWD_INDEX_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // INDEX_CACHE_GROUP], pl.FP8E8M0
        ]
    ],
    state_cache_pool: pl.InOut[pl.Tensor[[FWD_STATE_BLOCKS_DYN, STATE_CAPACITY, STATE_WIDTH], pl.FP32]],
    hidden_states: pl.Out[pl.Tensor[[PREFILL_LOGIT_ROWS, D], pl.BF16]],
    logits: pl.Out[pl.Tensor[[PREFILL_LOGIT_ROWS, VOCAB], pl.FP32]],
    sampled_ids: pl.Out[pl.Tensor[[1], pl.INT32]],
    draft_hidden: pl.Tensor,
    draft_source_rows: pl.Tensor,
    rank: pl.Scalar[pl.INT32],
    draft_pages: pl.Scalar[pl.INDEX],
    capture_draft: pl.constexpr,
):
    """Run the encoder and replay suffix using persistent per-rank windows."""
    encoder_count = pl.read(counts, [0])
    decoder_count = pl.read(counts, [1])
    draft_count = pl.read(counts, [rank + 2])
    enc_local = local_active_rows(encoder_count, rank)
    dec_local = local_active_rows(decoder_count, rank)
    window_pages = pl.tensor.dim(window_cache_pool, 0) // N_LAYERS
    pages = pl.tensor.dim(compressed_cache_pool, 0) // 5
    idx_pages = pl.tensor.dim(index_cache_pool, 0) // 5
    states = pl.tensor.dim(state_cache_pool, 0) // C2A_SOURCE_COUNT
    hist = pl.tensor.dim(history_slots, 1)
    main = pl.tensor.dim(main_slots, 1)
    bucket = pl.cast(rank, pl.UINT64)
    bucket = bucket * pl.cast(1315423911, pl.UINT64) + pl.cast(encoder_count, pl.UINT64)
    bucket = bucket * pl.cast(1315423911, pl.UINT64) + pl.cast(decoder_count, pl.UINT64)
    bucket = bucket * pl.cast(1315423911, pl.UINT64) + pl.cast(enc_local, pl.UINT64)
    bucket = bucket * pl.cast(1315423911, pl.UINT64) + pl.cast(dec_local, pl.UINT64)
    bucket = bucket * pl.cast(1315423911, pl.UINT64) + pl.cast(draft_count, pl.UINT64)
    bucket = bucket * pl.cast(1315423911, pl.UINT64) + pl.cast(hist, pl.UINT64)
    bucket = bucket * pl.cast(1315423911, pl.UINT64) + pl.cast(main, pl.UINT64)
    bucket = bucket * pl.cast(1315423911, pl.UINT64) + pl.cast(window_pages, pl.UINT64)
    bucket = bucket * pl.cast(1315423911, pl.UINT64) + pl.cast(pages, pl.UINT64)
    bucket = bucket * pl.cast(1315423911, pl.UINT64) + pl.cast(idx_pages, pl.UINT64)
    bucket = bucket * pl.cast(1315423911, pl.UINT64) + pl.cast(states, pl.UINT64)
    bucket = bucket * pl.cast(1315423911, pl.UINT64) + pl.cast(pl.tensor.dim(freqs_cos, 1), pl.UINT64)
    bucket = bucket * pl.cast(1315423911, pl.UINT64) + pl.cast(
        pl.tensor.dim(c1a_index_block_table, 1), pl.UINT64
    )
    bucket = bucket * pl.cast(1315423911, pl.UINT64) + pl.cast(
        pl.tensor.dim(c2a_index_block_table, 1), pl.UINT64
    )
    bucket = bucket * pl.cast(1315423911, pl.UINT64) + pl.cast(draft_pages, pl.UINT64)
    pl.system.set_outer_calendar_hash(bucket)
    embedding = pl.create_tensor([R, D], dtype=pl.BF16)
    embedding, embedded = prefill_tp_embed_scatter(
        embedding_ids, target_embedding_weight, embed_window, embed_arrived, embedding, rank, 1
    )
    residual = pl.create_tensor([MR, HC_MULT, D], dtype=pl.BF16)
    initial = pl.create_tensor([R, HC_MULT], dtype=pl.FP32)
    with pl.spmd(pl.min(MR, pl.system.available_aiv_count()), name_hint="prefill_embed_hc", deps=[embedded]):
        identity = pl.tile.full([1, 8], dtype=pl.FP32, value=0.0)
        pl.tile.write(identity, [0, 0], 1.0)
        for row in pl.range(pl.tile.get_block_idx(), MR, pl.tile.get_block_num()):
            if row < R:
                value = pl.load(embedding, [row, 0], [1, D])
                pl.store(pl.set_validshape(identity, 1, HC_MULT), [row, 0], initial)
            else:
                value = pl.tile.full([1, D], dtype=pl.BF16, value=0.0)
            for i in pl.range(HC_MULT):
                pl.store(pl.reshape(value, [1, 1, D]), [row, i, 0], residual)

    q_hidden = pl.create_tensor([R, D], dtype=pl.BF16)
    payload = pl.create_tensor([Q_ROWS, D], dtype=pl.FP8E4M3FN)
    scales = pl.create_tensor([D // 64, Q_ROWS], dtype=pl.INT16)
    pre = pl.create_tensor([MR, HC_MULT, 1], dtype=pl.FP32)
    post = pl.create_tensor([MR, HC_MULT, 1], dtype=pl.FP32)
    mix = pl.create_tensor([MR, HC_MULT, HC_MULT], dtype=pl.FP32)
    attn_output = pl.create_tensor([R, D], dtype=pl.BF16)
    moe_out = pl.create_tensor([MR, D], dtype=pl.BF16)
    moe_residual = pl.create_tensor([MR, HC_MULT, D], dtype=pl.BF16)
    moe_pre = pl.create_tensor([MR, HC_MULT, 1], dtype=pl.FP32)
    moe_post = pl.create_tensor([MR, HC_MULT, 1], dtype=pl.FP32)
    moe_mix = pl.create_tensor([MR, HC_MULT, HC_MULT], dtype=pl.FP32)
    moe_ready = pl.system.task_dummy(deps=[])

    c1a_cache = pl.reshape(compressed_cache_pool[3 * pages : 5 * pages, :, :, :], [pages, 128, 1, 320])
    c1a_index = pl.reshape(index_cache_pool[3 * idx_pages : 5 * idx_pages, :, :, :], [idx_pages, 128, 1, 64])
    c1a_scales = pl.reshape(
        index_cache_scale_pool[3 * idx_pages : 5 * idx_pages, :, :, :], [idx_pages, 128, 1, 4]
    )
    keys = pl.create_tensor([main, 64], dtype=pl.UINT8)
    key_scales = pl.create_tensor([4 * main, 2], dtype=pl.UINT8)
    sparse_metadata, compact_lens = allocate_reindex_metadata(dec_local)
    kv_rows = hist + CAPACITY + main
    kv_work = pl.create_tensor([kv_rows, HEAD_DIM], dtype=pl.BF16)
    merged_work = pl.create_tensor([R, 640], dtype=pl.INT32)
    topk = pl.create_tensor([R, INDEX_TOPK], dtype=pl.INT32)
    pool = pl.create_tensor([R, CANDIDATES], dtype=pl.INT32)
    cos = freqs_cos[1]
    sin = freqs_sin[1]
    for layer in pl.range(N_LAYERS):
        wl = layer % WEIGHT_BANK_SIZE
        stage = layer // 20
        active = encoder_count
        local_active = enc_local
        if stage == 1:
            active = decoder_count
            local_active = dec_local
        epoch = pl.cast(layer + 1, pl.INT32)
        source = pl.min(pl.max(0, (layer - 2) // 6), 3)
        index_source = source
        if layer >= 24:
            index_source = (layer - 24) // 4 + 4
        (
            attn_fn,
            attn_sc,
            attn_base,
            attn_norm,
            wqa,
            sqa,
            qn,
            wqb,
            sqb,
            kvw,
            skv,
            kvn,
            sink,
            woa,
            soa,
            wob,
            sob,
        ) = _slice_attn_weights(
            wl,
            hc_attn_fn,
            hc_attn_scale,
            hc_attn_base,
            attn_norm_weight,
            wq_a,
            wq_a_scale,
            q_norm_weight,
            wq_b,
            wq_b_scale,
            wkv,
            wkv_scale,
            kv_norm_weight,
            attn_sink,
            wo_a,
            wo_a_scale,
            wo_b,
            wo_b_scale,
        )
        cmp_norm = pl.slice(compressor_norm_weight, [HEAD_DIM], [source * HEAD_DIM])
        idx_wk: pl.Tensor[[HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ] = index_wk[index_source]
        idx_norm = pl.slice(index_norm_weight, [INDEX_DIM], [index_source * INDEX_DIM])
        idx_q = index_wq_b[index_source]
        idx_s = pl.slice(index_wq_b_scale, [40, INDEX_H * INDEX_DIM], [index_source * 40, 0])
        idx_w: pl.Tensor[[D, INDEX_H], pl.BF16, pl.NZ] = index_weights_proj[index_source]
        if layer == 0 or layer == 1 or layer == 14:
            if layer == 0:
                incoming = initial
            else:
                deps = pl.array.create(2, pl.TASK_ID)
                deps[0] = moe_ready
                prefill_hc_post(moe_out, moe_residual, moe_post, moe_mix, residual, D // 2, deps, 1)
                incoming = pl.reshape(moe_pre[:R, :, :], [R, HC_MULT])
                bank = layer // 14
                bank_scales = pl.slice(engram_wkv_scale, [192, KV_OUT_LOCAL], [bank * 192, 0])
                with pl.scope():
                    prefill_engram(
                        residual[:R, :, :],
                        engram_ids,
                        q_rows[0],
                        engram_scales,
                        engram_payload,
                        engram_wkv[bank],
                        bank_scales,
                        engram_weight[bank],
                        engram_x,
                        engram_sx,
                        engram_arrived,
                        engram_kv,
                        engram_kv_arrived,
                        rank,
                        bank,
                        moe_ready,
                    )
            with pl.scope():
                prefill_hc_pre(
                    residual[:R, :, :],
                    incoming,
                    attn_fn,
                    attn_sc,
                    attn_base,
                    attn_norm,
                    pre[:R, :, :],
                    post[:R, :, :],
                    mix[:R, :, :],
                    q_hidden,
                    payload,
                    scales,
                    HC_TILE,
                    False,
                )
        elif layer == 20:
            # Publish the complete encoder context before redistributing just the replay suffix.
            with pl.scope():
                enc_hidden = pl.create_tensor([R, D], dtype=pl.BF16)
                enc_res = pl.create_tensor([R, HC_MULT, D], dtype=pl.BF16)
                enc_pre = pl.create_tensor([R, HC_MULT, 1], dtype=pl.FP32)
                enc_post = pl.create_tensor([R, HC_MULT, 1], dtype=pl.FP32)
                enc_mix = pl.create_tensor([R, HC_MULT, HC_MULT], dtype=pl.FP32)
                enc_payload = pl.create_tensor([Q_ROWS, D], dtype=pl.FP8E4M3FN)
                enc_scales = pl.create_tensor([D // 64, Q_ROWS], dtype=pl.INT16)
                with pl.graph("prefill_encoder_mhc"):
                    prefill_mega_mhc(
                        moe_out[:R, :],
                        moe_residual,
                        moe_pre,
                        moe_post,
                        moe_mix,
                        attn_fn,
                        attn_sc,
                        attn_base,
                        attn_norm,
                        enc_res,
                        enc_pre,
                        enc_post,
                        enc_mix,
                        enc_hidden,
                        enc_payload,
                        enc_scales,
                    )
                decoder_published = prefill_publish_decoder(
                    enc_hidden,
                    c1a_compressor_wkv,
                    cmp_norm,
                    idx_wk,
                    idx_norm,
                    cos,
                    sin,
                    q_positions[0],
                    c1a_compressed_slots,
                    c1a_cache,
                    c1a_index,
                    c1a_scales,
                    cmp_window,
                    cmp_arrived,
                    enc_local,
                    encoder_count,
                    rank,
                    4,
                )
                replay_ready = pl.system.task_dummy(deps=[moe_ready, decoder_published])
                prefill_cp_redistribute_replay(
                    enc_hidden,
                    enc_res,
                    enc_pre,
                    enc_post,
                    enc_mix,
                    enc_payload,
                    enc_scales,
                    q_hidden,
                    residual[:R, :, :],
                    pre[:R, :, :],
                    post[:R, :, :],
                    mix[:R, :, :],
                    payload,
                    scales,
                    replay_rows,
                    restore_indices[0],
                    restore_indices[1],
                    q_rows[1],
                    encoder_count,
                    decoder_count,
                    dec_local,
                    replay_window,
                    replay_arrived,
                    0,
                    rank,
                    replay_ready,
                )
        else:
            with pl.graph("prefill_mega_mhc"):
                prefill_mega_mhc(
                    moe_out[:R, :],
                    moe_residual,
                    moe_pre,
                    moe_post,
                    moe_mix,
                    attn_fn,
                    attn_sc,
                    attn_base,
                    attn_norm,
                    residual,
                    pre,
                    post,
                    mix,
                    q_hidden,
                    payload,
                    scales,
                )
        # Both Flash HC producers use upward scaling. Requantize their BF16 output
        # after replay redistribution so every rank uses its own live rows.
        payload, scales = _quantize_attention_input(q_hidden, payload, scales, local_active)
        if capture_draft:
            if layer >= 37:
                flat = pl.reshape(residual, [MR, HC_DIM])
                column = pl.cast((layer - 37) * D, pl.INT32)
                prefill_hc_capture_indexed(flat, draft_hidden, draft_source_rows, draft_count, column)

        with pl.scope():
            window_cache = window_cache_pool[layer * window_pages : (layer + 1) * window_pages, :, :, :]
            slots = window_slots[stage]
            restore = restore_indices[stage]
            ks = index_ranges[stage, 0]
            ke = index_ranges[stage, 1]
            klen = index_ranges[stage, 2]
            if layer < 2:
                prefill_swa(
                    q_hidden,
                    payload,
                    scales,
                    wqa,
                    sqa,
                    qn,
                    wqb,
                    sqb,
                    kvw,
                    skv,
                    kvn,
                    sink,
                    woa,
                    soa,
                    wob,
                    sob,
                    freqs_cos[0],
                    freqs_sin[0],
                    history_slots[0],
                    kv_work,
                    q_window_indices[0],
                    q_positions[0],
                    slots,
                    restore,
                    window_cache,
                    kv_window,
                    kv_arrived,
                    q_latent_window,
                    q_latent_scale_window,
                    q_latent_arrived,
                    q_window,
                    q_arrived,
                    sink_window,
                    sink_arrived,
                    o_window,
                    o_scale_window,
                    o_arrived,
                    reduce_window,
                    reduce_arrived,
                    attn_output,
                    local_active,
                    active,
                    rank,
                    epoch,
                )
            elif layer < 20 and (layer - 2) % 6 == 0:
                cmp_kv = compressed_cache_pool[source * pages : (source + 1) * pages, :, :, :]
                cmp_keys = index_cache_pool[source * idx_pages : (source + 1) * idx_pages, :, :, :]
                cmp_sf = index_cache_scale_pool[source * idx_pages : (source + 1) * idx_pages, :, :, :]
                state = state_cache_pool[source * states : (source + 1) * states, :, :]
                wc: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ] = c2a_compressor_wkv[source]
                wg: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ] = c2a_compressor_wgate[source]
                cmp_epoch = pl.cast(source + 1, pl.INT32)
                prefill_c2a_full(
                    q_hidden,
                    payload,
                    scales,
                    wqa,
                    sqa,
                    qn,
                    wqb,
                    sqb,
                    kvw,
                    skv,
                    kvn,
                    sink,
                    woa,
                    soa,
                    wob,
                    sob,
                    wc,
                    wg,
                    cmp_norm,
                    idx_wk,
                    idx_norm,
                    idx_q,
                    idx_s,
                    idx_w,
                    cos,
                    sin,
                    history_slots[stage],
                    main_slots[stage],
                    kv_work,
                    merged_work,
                    q_window_indices[stage],
                    q_positions[stage],
                    ks,
                    ke,
                    klen,
                    slots,
                    restore,
                    window_cache,
                    position_ids[0],
                    c2a_compressed_slots,
                    state_block_table,
                    state,
                    cmp_kv,
                    cmp_keys,
                    cmp_sf,
                    c2a_index_block_table,
                    kv_window,
                    kv_arrived,
                    q_latent_window,
                    q_latent_scale_window,
                    q_latent_arrived,
                    q_window,
                    q_arrived,
                    sink_window,
                    sink_arrived,
                    o_window,
                    o_scale_window,
                    o_arrived,
                    reduce_window,
                    reduce_arrived,
                    cmp_window,
                    cmp_arrived,
                    c2a_tail_window,
                    c2a_tail_arrived,
                    attn_output,
                    topk,
                    local_active,
                    active,
                    rank,
                    epoch,
                    cmp_epoch,
                    cmp_epoch,
                )
            elif layer == 20:
                prefill_c1a_full(
                    q_hidden,
                    payload,
                    scales,
                    wqa,
                    sqa,
                    qn,
                    wqb,
                    sqb,
                    kvw,
                    skv,
                    kvn,
                    sink,
                    woa,
                    soa,
                    wob,
                    sob,
                    c1a_compressor_wkv,
                    cmp_norm,
                    idx_wk,
                    idx_norm,
                    idx_q,
                    idx_s,
                    idx_w,
                    cos,
                    sin,
                    history_slots[stage],
                    main_slots[stage],
                    kv_work,
                    merged_work,
                    q_window_indices[stage],
                    q_positions[stage],
                    ks,
                    ke,
                    klen,
                    slots,
                    restore,
                    window_cache,
                    c1a_compressed_slots,
                    c1a_cache,
                    c1a_index,
                    c1a_scales,
                    c1a_index_block_table,
                    keys,
                    key_scales,
                    kv_window,
                    kv_arrived,
                    q_latent_window,
                    q_latent_scale_window,
                    q_latent_arrived,
                    q_window,
                    q_arrived,
                    sink_window,
                    sink_arrived,
                    o_window,
                    o_scale_window,
                    o_arrived,
                    reduce_window,
                    reduce_arrived,
                    cmp_window,
                    cmp_arrived,
                    attn_output,
                    topk,
                    pool,
                    local_active,
                    active,
                    rank,
                    epoch,
                    4,
                    publish_compressed=False,
                )
            elif layer > 20 and layer % 4 == 0:
                sf_rows = pl.reshape(key_scales, [2 * main, 4])
                sparse_sf = pl.slice(sf_rows, [main, 4], [main, 0])
                prefill_c1a_reindex(
                    q_hidden,
                    payload,
                    scales,
                    wqa,
                    sqa,
                    qn,
                    wqb,
                    sqb,
                    kvw,
                    skv,
                    kvn,
                    sink,
                    woa,
                    soa,
                    wob,
                    sob,
                    idx_q,
                    idx_s,
                    idx_w,
                    cos,
                    sin,
                    history_slots[stage],
                    kv_work,
                    merged_work,
                    q_window_indices[stage],
                    q_positions[stage],
                    ks,
                    ke,
                    klen,
                    pool,
                    slots,
                    restore,
                    window_cache,
                    keys,
                    sparse_sf,
                    sparse_metadata,
                    compact_lens,
                    pl.cast(layer == 24, pl.INT32),
                    kv_window,
                    kv_arrived,
                    q_latent_window,
                    q_latent_scale_window,
                    q_latent_arrived,
                    q_window,
                    q_arrived,
                    sink_window,
                    sink_arrived,
                    o_window,
                    o_scale_window,
                    o_arrived,
                    reduce_window,
                    reduce_arrived,
                    attn_output,
                    topk,
                    local_active,
                    active,
                    rank,
                    epoch,
                )
            else:
                prefill_c1a_reuse(
                    q_hidden,
                    payload,
                    scales,
                    wqa,
                    sqa,
                    qn,
                    wqb,
                    sqb,
                    kvw,
                    skv,
                    kvn,
                    sink,
                    woa,
                    soa,
                    wob,
                    sob,
                    cos,
                    sin,
                    history_slots[stage],
                    kv_work,
                    merged_work,
                    q_positions[stage],
                    slots,
                    restore,
                    window_cache,
                    kv_window,
                    kv_arrived,
                    q_latent_window,
                    q_latent_scale_window,
                    q_latent_arrived,
                    q_window,
                    q_arrived,
                    sink_window,
                    sink_arrived,
                    o_window,
                    o_scale_window,
                    o_arrived,
                    reduce_window,
                    reduce_arrived,
                    attn_output,
                    local_active,
                    active,
                    rank,
                    epoch,
                )

        f_fn, f_sc, f_bs, f_norm, gate, bias, w13, s13, w2, s2, sw1, ss1, sw2, ss2, sw3, ss3 = (
            _slice_ffn_weights(
                wl,
                hc_ffn_fn,
                hc_ffn_scale,
                hc_ffn_base,
                ffn_norm_weight,
                gate_weight,
                correction_bias,
                routed_w13,
                routed_w13_scale,
                routed_w2,
                routed_w2_scale,
                shared_w1,
                shared_w1_scale,
                shared_w2,
                shared_w2_scale,
                shared_w3,
                shared_w3_scale,
            )
        )
        with pl.scope():
            if MR == R:
                previous = attn_output
            else:
                buffer = pl.create_tensor([MR, D], dtype=pl.BF16)
                previous = pad_attention(attn_output, buffer)
            moe_ready = prefill_moe(
                previous,
                residual,
                pre,
                post,
                mix,
                f_fn,
                f_sc,
                f_bs,
                f_norm,
                moe_residual,
                moe_pre,
                moe_post,
                moe_mix,
                gate,
                bias,
                w13,
                s13,
                w2,
                s2,
                sw1,
                ss1,
                sw2,
                ss2,
                sw3,
                ss3,
                moe_out,
                moe_x,
                moe_sx,
                moe_ids,
                moe_weights,
                moe_arrived,
                moe_scatter,
                moe_scatter_arrived,
                active,
                rank,
                epoch,
            )
    lm_rows = prefill_head_rows(
        moe_out,
        moe_residual,
        moe_pre,
        moe_post,
        moe_mix,
        final_norm_weight,
        logit_rows,
        head_owner,
        head_window,
        head_arrived,
        rank,
        moe_ready,
        hidden_states,
    )
    lm_head(hidden_states, lm_head_weight, lm_rows, logits, lm_window, lm_arrived, rank, PREFILL_LOGIT_ROWS)
    grid = pl.reshape(logits, [PREFILL_LOGIT_ROWS * (VOCAB // ARGMAX_WIDTH_TILE), ARGMAX_WIDTH_TILE])
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_greedy") as sampled_done:
        token_id = _greedy_sample_logits(grid, 0)
        pl.write(sampled_ids, [0], token_id)
    retire_prefill_signals(logits, kv_arrived, 0, rank, P, True)
    retire_prefill_signals(logits, q_latent_arrived, 0, rank, P, True)
    retire_prefill_signals(logits, q_arrived, 0, rank, P, True)
    retire_prefill_signals(logits, sink_arrived, 0, rank, P, True)
    retire_prefill_signals(logits, o_arrived, 0, rank, P, True)
    retire_prefill_signals(logits, reduce_arrived, 0, rank, P, True)
    retire_prefill_signals(logits, moe_arrived, 0, rank, P, True)
    retire_prefill_signals(logits, moe_scatter_arrived, 0, rank, P, True)
    retire_prefill_signals(logits, cmp_arrived, 0, rank, P, True)
    retire_prefill_signals(logits, c2a_tail_arrived, 0, rank, P, True)
    retire_prefill_signals(logits, embed_arrived, 0, rank, P, True)
    retire_prefill_signals(logits, engram_arrived, 0, rank, P, True)
    retire_prefill_signals(logits, engram_kv_arrived, 0, rank, P, True)
    retire_prefill_signals(logits, replay_arrived, 0, rank, P, True)
    retire_prefill_signals(logits, head_arrived, 0, rank, P, True)
    retire_prefill_signals(logits, lm_arrived, 0, rank, P, True)
    return sampled_done


@pl.jit(auto_scope=False)
def l2_prefill_fwd(
    embedding_ids: pl.Tensor[[C], pl.INT32],
    engram_ids: pl.Tensor[[2 * CAPACITY * N_HASH_COLS, 1], pl.INT32],
    counts: pl.Tensor[[2 + P], pl.INT32],
    replay_rows: pl.Tensor[[CAPACITY], pl.INT32],
    position_ids: pl.Tensor[[2, CAPACITY], pl.INT32],
    q_rows: pl.Tensor[[2, R], pl.INT32],
    q_positions: pl.Tensor[[2, R], pl.INT32],
    q_window_indices: pl.Tensor[[2, R, WINDOW], pl.INT32],
    index_ranges: pl.Tensor[[2, 3, R], pl.INT32],
    restore_indices: pl.Tensor[[2, CAPACITY], pl.INT32],
    window_slots: pl.Tensor[[2, CAPACITY], pl.INT64],
    history_slots: pl.Tensor[[2, HIST_DYN], pl.INT32],
    main_slots: pl.Tensor[[2, MAIN_DYN], pl.INT32],
    c2a_compressed_slots: pl.Tensor[[CAPACITY], pl.INT64],
    c1a_compressed_slots: pl.Tensor[[CAPACITY], pl.INT64],
    head_owner: pl.Tensor[[1], pl.INT32],
    logit_rows: pl.Tensor[[PREFILL_LOGIT_ROWS], pl.INT32],
    target_embedding_weight: pl.Tensor[[VOCAB_PER_TP, D], pl.BF16],
    engram_scales: pld.DistributedTensor[[2 * ENGRAM_SHARD_ROWS, 8], pl.UINT8],
    engram_payload: pld.DistributedTensor[[2 * ENGRAM_SHARD_ROWS, 256], pl.UINT8],
    engram_wkv: pl.Tensor[[2, ENGRAM_K, KV_OUT_LOCAL], pl.FP8E4M3FN],
    engram_wkv_scale: pl.Tensor[[2 * (ENGRAM_K // 32), KV_OUT_LOCAL], pl.FP8E8M0],
    engram_weight: pl.Tensor[[2, HC_MULT, D], pl.FP32],
    hc_attn_fn: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[WEIGHT_BANK_SIZE * 3], pl.FP32],
    hc_attn_base: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * D], pl.BF16],
    wq_a: pl.Tensor[[WEIGHT_BANK_SIZE, D, Q_LORA], pl.FP8E4M3FN],
    wq_a_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), Q_LORA], pl.FP8E8M0],
    q_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[WEIGHT_BANK_SIZE, Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN],
    wq_b_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (Q_LORA // MX_GROUP), LOCAL_H * HEAD_DIM], pl.FP8E8M0],
    wkv: pl.Tensor[[WEIGHT_BANK_SIZE, D, HEAD_DIM], pl.FP8E4M3FN],
    wkv_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), HEAD_DIM], pl.FP8E8M0],
    kv_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[WEIGHT_BANK_SIZE, LOCAL_O_GROUPS * O_GROUP_IN, O_LORA], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[WEIGHT_BANK_SIZE, LOCAL_O_GROUPS * O_GROUP_IN // 32, O_LORA], pl.FP8E8M0],
    wo_b: pl.Tensor[[WEIGHT_BANK_SIZE, LOCAL_O_WIDTH, D], pl.FP8E4M3FN],
    wo_b_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (LOCAL_O_WIDTH // MX_GROUP), D], pl.FP8E8M0],
    freqs_cos: pl.Tensor[[2, ROPE_ROWS_DYN, ROPE_DIM // 2], pl.FP32],
    freqs_sin: pl.Tensor[[2, ROPE_ROWS_DYN, ROPE_DIM // 2], pl.FP32],
    c2a_index_block_table: pl.Tensor[[1, FWD_C2A_TABLE_DYN], pl.INT32],
    c1a_index_block_table: pl.Tensor[[1, FWD_C1A_TABLE_DYN], pl.INT32],
    c2a_compressor_wkv: pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16, pl.NZ],
    c2a_compressor_wgate: pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16, pl.NZ],
    c1a_compressor_wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    state_block_table: pl.Tensor[[1, 1], pl.INT32],
    compressor_norm_weight: pl.Tensor[[KV_SOURCE_COUNT * HEAD_DIM], pl.BF16],
    index_wk: pl.Tensor[[INDEX_SOURCE_COUNT, HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ],
    index_norm_weight: pl.Tensor[[INDEX_SOURCE_COUNT * INDEX_DIM], pl.BF16],
    index_wq_b: pl.Tensor[[INDEX_SOURCE_COUNT, Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN],
    index_wq_b_scale: pl.Tensor[[INDEX_SOURCE_COUNT * (Q_LORA // MX_GROUP), INDEX_H * INDEX_DIM], pl.FP8E8M0],
    index_weights_proj: pl.Tensor[[INDEX_SOURCE_COUNT, D, INDEX_H], pl.BF16, pl.NZ],
    hc_ffn_fn: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[WEIGHT_BANK_SIZE * 3], pl.FP32],
    hc_ffn_base: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC], pl.FP32],
    ffn_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * D], pl.BF16],
    gate_weight: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, D], pl.BF16],
    correction_bias: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS], pl.FP32],
    routed_w13: pl.Tensor[
        [WEIGHT_BANK_SIZE * N_EXPERTS, ROUTED_W13_PANELS, 2, D // 2, ROUTED_W13_PANEL_BYTES], pl.UINT8
    ],
    routed_w13_scale: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, D // MX_GROUP * (2 * W2_K)], pl.FP8E8M0],
    routed_w2: pl.Tensor[
        [WEIGHT_BANK_SIZE * N_EXPERTS, ROUTED_W2_PANELS, W2_K, ROUTED_W2_PANEL_BYTES], pl.UINT8
    ],
    routed_w2_scale: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, W2_K // MX_GROUP * D], pl.FP8E8M0],
    shared_w1: pl.Tensor[[WEIGHT_BANK_SIZE, D, MOE_INTER_LOCAL], pl.FP8E4M3FN],
    shared_w1_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER_LOCAL], pl.FP8E8M0],
    shared_w2: pl.Tensor[[WEIGHT_BANK_SIZE, W2_K, D], pl.FP8E4M3FN],
    shared_w2_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (W2_K // MX_GROUP), D], pl.FP8E8M0],
    shared_w3: pl.Tensor[[WEIGHT_BANK_SIZE, D, MOE_INTER_LOCAL], pl.FP8E4M3FN],
    shared_w3_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER_LOCAL], pl.FP8E8M0],
    final_norm_weight: pl.Tensor[[D], pl.BF16],
    lm_head_weight: pl.Tensor[[D, VOCAB_PER_TP], pl.BF16, pl.NZ],
    kv_window: pld.DistributedTensor,
    kv_arrived: pld.DistributedTensor,
    q_latent_window: pld.DistributedTensor,
    q_latent_scale_window: pld.DistributedTensor,
    q_latent_arrived: pld.DistributedTensor,
    q_window: pld.DistributedTensor,
    q_arrived: pld.DistributedTensor,
    sink_window: pld.DistributedTensor,
    sink_arrived: pld.DistributedTensor,
    o_window: pld.DistributedTensor,
    o_scale_window: pld.DistributedTensor,
    o_arrived: pld.DistributedTensor,
    reduce_window: pld.DistributedTensor,
    reduce_arrived: pld.DistributedTensor,
    moe_x: pld.DistributedTensor,
    moe_sx: pld.DistributedTensor,
    moe_ids: pld.DistributedTensor,
    moe_weights: pld.DistributedTensor,
    moe_arrived: pld.DistributedTensor,
    moe_scatter: pld.DistributedTensor,
    moe_scatter_arrived: pld.DistributedTensor,
    cmp_window: pld.DistributedTensor,
    cmp_arrived: pld.DistributedTensor,
    c2a_tail_window: pld.DistributedTensor,
    c2a_tail_arrived: pld.DistributedTensor,
    embed_window: pld.DistributedTensor,
    embed_arrived: pld.DistributedTensor,
    engram_x: pld.DistributedTensor,
    engram_sx: pld.DistributedTensor,
    engram_arrived: pld.DistributedTensor,
    engram_kv: pld.DistributedTensor,
    engram_kv_arrived: pld.DistributedTensor,
    replay_window: pld.DistributedTensor,
    replay_arrived: pld.DistributedTensor,
    head_window: pld.DistributedTensor,
    head_arrived: pld.DistributedTensor,
    lm_window: pld.DistributedTensor,
    lm_arrived: pld.DistributedTensor,
    window_cache_pool: pl.InOut[pl.Tensor[[FWD_ORI_BLOCKS_DYN, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    compressed_cache_pool: pl.InOut[
        pl.Tensor[[FWD_CMP_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, COMPRESSED_CACHE_BYTES], pl.UINT8]
    ],
    index_cache_pool: pl.InOut[
        pl.Tensor[[FWD_INDEX_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // 2], pl.UINT8]
    ],
    index_cache_scale_pool: pl.InOut[
        pl.Tensor[
            [FWD_INDEX_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // INDEX_CACHE_GROUP], pl.FP8E8M0
        ]
    ],
    state_cache_pool: pl.InOut[pl.Tensor[[FWD_STATE_BLOCKS_DYN, STATE_CAPACITY, STATE_WIDTH], pl.FP32]],
    hidden_states: pl.Out[pl.Tensor[[PREFILL_LOGIT_ROWS, D], pl.BF16]],
    logits: pl.Out[pl.Tensor[[PREFILL_LOGIT_ROWS, VOCAB], pl.FP32]],
    sampled_ids: pl.Out[pl.Tensor[[1], pl.INT32]],
    rank: pl.Scalar[pl.INT32],
):
    history_slots.bind_dynamic(1, HIST_DYN)
    main_slots.bind_dynamic(1, MAIN_DYN)
    freqs_cos.bind_dynamic(1, ROPE_ROWS_DYN)
    freqs_sin.bind_dynamic(1, ROPE_ROWS_DYN)
    c2a_index_block_table.bind_dynamic(1, FWD_C2A_TABLE_DYN)
    c1a_index_block_table.bind_dynamic(1, FWD_C1A_TABLE_DYN)
    window_cache_pool.bind_dynamic(0, FWD_ORI_BLOCKS_DYN)
    compressed_cache_pool.bind_dynamic(0, FWD_CMP_BLOCKS_DYN)
    index_cache_pool.bind_dynamic(0, FWD_INDEX_BLOCKS_DYN)
    index_cache_scale_pool.bind_dynamic(0, FWD_INDEX_BLOCKS_DYN)
    state_cache_pool.bind_dynamic(0, FWD_STATE_BLOCKS_DYN)
    captured = pl.create_tensor([MR, MAIN_IN], dtype=pl.BF16)
    prefill_fwd(
        embedding_ids,
        engram_ids,
        counts,
        replay_rows,
        position_ids,
        q_rows,
        q_positions,
        q_window_indices,
        index_ranges,
        restore_indices,
        window_slots,
        history_slots,
        main_slots,
        c2a_compressed_slots,
        c1a_compressed_slots,
        head_owner,
        logit_rows,
        target_embedding_weight,
        engram_scales,
        engram_payload,
        engram_wkv,
        engram_wkv_scale,
        engram_weight,
        hc_attn_fn,
        hc_attn_scale,
        hc_attn_base,
        attn_norm_weight,
        wq_a,
        wq_a_scale,
        q_norm_weight,
        wq_b,
        wq_b_scale,
        wkv,
        wkv_scale,
        kv_norm_weight,
        attn_sink,
        wo_a,
        wo_a_scale,
        wo_b,
        wo_b_scale,
        freqs_cos,
        freqs_sin,
        c2a_index_block_table,
        c1a_index_block_table,
        c2a_compressor_wkv,
        c2a_compressor_wgate,
        c1a_compressor_wkv,
        state_block_table,
        compressor_norm_weight,
        index_wk,
        index_norm_weight,
        index_wq_b,
        index_wq_b_scale,
        index_weights_proj,
        hc_ffn_fn,
        hc_ffn_scale,
        hc_ffn_base,
        ffn_norm_weight,
        gate_weight,
        correction_bias,
        routed_w13,
        routed_w13_scale,
        routed_w2,
        routed_w2_scale,
        shared_w1,
        shared_w1_scale,
        shared_w2,
        shared_w2_scale,
        shared_w3,
        shared_w3_scale,
        final_norm_weight,
        lm_head_weight,
        kv_window,
        kv_arrived,
        q_latent_window,
        q_latent_scale_window,
        q_latent_arrived,
        q_window,
        q_arrived,
        sink_window,
        sink_arrived,
        o_window,
        o_scale_window,
        o_arrived,
        reduce_window,
        reduce_arrived,
        moe_x,
        moe_sx,
        moe_ids,
        moe_weights,
        moe_arrived,
        moe_scatter,
        moe_scatter_arrived,
        cmp_window,
        cmp_arrived,
        c2a_tail_window,
        c2a_tail_arrived,
        embed_window,
        embed_arrived,
        engram_x,
        engram_sx,
        engram_arrived,
        engram_kv,
        engram_kv_arrived,
        replay_window,
        replay_arrived,
        head_window,
        head_arrived,
        lm_window,
        lm_arrived,
        window_cache_pool,
        compressed_cache_pool,
        index_cache_pool,
        index_cache_scale_pool,
        state_cache_pool,
        hidden_states,
        logits,
        sampled_ids,
        captured,
        logit_rows,
        rank,
        0,
        False,
    )


@pl.jit.host
def l3_prefill_fwd(
    engram_scales: pld.DistributedTensor[[2 * ENGRAM_SHARD_ROWS, 8], pl.UINT8],
    engram_payload: pld.DistributedTensor[[2 * ENGRAM_SHARD_ROWS, 256], pl.UINT8],
    embedding_ids: pl.Array[P, pl.Tensor[[C], pl.INT32]],
    engram_ids: pl.Array[P, pl.Tensor[[2 * CAPACITY * N_HASH_COLS, 1], pl.INT32]],
    counts: pl.Array[P, pl.Tensor[[2 + P], pl.INT32]],
    replay_rows: pl.Array[P, pl.Tensor[[CAPACITY], pl.INT32]],
    position_ids: pl.Array[P, pl.Tensor[[2, CAPACITY], pl.INT32]],
    q_rows: pl.Array[P, pl.Tensor[[2, R], pl.INT32]],
    q_positions: pl.Array[P, pl.Tensor[[2, R], pl.INT32]],
    q_window_indices: pl.Array[P, pl.Tensor[[2, R, WINDOW], pl.INT32]],
    index_ranges: pl.Array[P, pl.Tensor[[2, 3, R], pl.INT32]],
    restore_indices: pl.Array[P, pl.Tensor[[2, CAPACITY], pl.INT32]],
    window_slots: pl.Array[P, pl.Tensor[[2, CAPACITY], pl.INT64]],
    history_slots: pl.Array[P, pl.Tensor[[2, HIST_DYN], pl.INT32]],
    main_slots: pl.Array[P, pl.Tensor[[2, MAIN_DYN], pl.INT32]],
    c2a_compressed_slots: pl.Array[P, pl.Tensor[[CAPACITY], pl.INT64]],
    c1a_compressed_slots: pl.Array[P, pl.Tensor[[CAPACITY], pl.INT64]],
    head_owner: pl.Array[P, pl.Tensor[[1], pl.INT32]],
    logit_rows: pl.Array[P, pl.Tensor[[PREFILL_LOGIT_ROWS], pl.INT32]],
    target_embedding_weight: pl.Array[P, pl.Tensor[[VOCAB_PER_TP, D], pl.BF16]],
    engram_wkv: pl.Array[P, pl.Tensor[[2, ENGRAM_K, KV_OUT_LOCAL], pl.FP8E4M3FN]],
    engram_wkv_scale: pl.Array[P, pl.Tensor[[2 * (ENGRAM_K // 32), KV_OUT_LOCAL], pl.FP8E8M0]],
    engram_weight: pl.Array[P, pl.Tensor[[2, HC_MULT, D], pl.FP32]],
    hc_attn_fn: pl.Array[P, pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32]],
    hc_attn_scale: pl.Array[P, pl.Tensor[[WEIGHT_BANK_SIZE * 3], pl.FP32]],
    hc_attn_base: pl.Array[P, pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC], pl.FP32]],
    attn_norm_weight: pl.Array[P, pl.Tensor[[WEIGHT_BANK_SIZE * D], pl.BF16]],
    wq_a: pl.Array[P, pl.Tensor[[WEIGHT_BANK_SIZE, D, Q_LORA], pl.FP8E4M3FN]],
    wq_a_scale: pl.Array[P, pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), Q_LORA], pl.FP8E8M0]],
    q_norm_weight: pl.Array[P, pl.Tensor[[WEIGHT_BANK_SIZE * Q_LORA], pl.BF16]],
    wq_b: pl.Array[P, pl.Tensor[[WEIGHT_BANK_SIZE, Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN]],
    wq_b_scale: pl.Array[
        P, pl.Tensor[[WEIGHT_BANK_SIZE * (Q_LORA // MX_GROUP), LOCAL_H * HEAD_DIM], pl.FP8E8M0]
    ],
    wkv: pl.Array[P, pl.Tensor[[WEIGHT_BANK_SIZE, D, HEAD_DIM], pl.FP8E4M3FN]],
    wkv_scale: pl.Array[P, pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), HEAD_DIM], pl.FP8E8M0]],
    kv_norm_weight: pl.Array[P, pl.Tensor[[WEIGHT_BANK_SIZE * HEAD_DIM], pl.BF16]],
    attn_sink: pl.Array[P, pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_H], pl.FP32]],
    wo_a: pl.Array[P, pl.Tensor[[WEIGHT_BANK_SIZE, LOCAL_O_GROUPS * O_GROUP_IN, O_LORA], pl.FP8E4M3FN]],
    wo_a_scale: pl.Array[
        P, pl.Tensor[[WEIGHT_BANK_SIZE, LOCAL_O_GROUPS * O_GROUP_IN // 32, O_LORA], pl.FP8E8M0]
    ],
    wo_b: pl.Array[P, pl.Tensor[[WEIGHT_BANK_SIZE, LOCAL_O_WIDTH, D], pl.FP8E4M3FN]],
    wo_b_scale: pl.Array[P, pl.Tensor[[WEIGHT_BANK_SIZE * (LOCAL_O_WIDTH // MX_GROUP), D], pl.FP8E8M0]],
    freqs_cos: pl.Array[P, pl.Tensor[[2, ROPE_ROWS_DYN, ROPE_DIM // 2], pl.FP32]],
    freqs_sin: pl.Array[P, pl.Tensor[[2, ROPE_ROWS_DYN, ROPE_DIM // 2], pl.FP32]],
    c2a_index_block_table: pl.Array[P, pl.Tensor[[1, FWD_C2A_TABLE_DYN], pl.INT32]],
    c1a_index_block_table: pl.Array[P, pl.Tensor[[1, FWD_C1A_TABLE_DYN], pl.INT32]],
    c2a_compressor_wkv: pl.Array[P, pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16]],
    c2a_compressor_wgate: pl.Array[P, pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16]],
    c1a_compressor_wkv: pl.Array[P, pl.Tensor[[D, HEAD_DIM], pl.BF16]],
    state_block_table: pl.Array[P, pl.Tensor[[1, 1], pl.INT32]],
    compressor_norm_weight: pl.Array[P, pl.Tensor[[KV_SOURCE_COUNT * HEAD_DIM], pl.BF16]],
    index_wk: pl.Array[P, pl.Tensor[[INDEX_SOURCE_COUNT, HEAD_DIM, INDEX_DIM], pl.BF16]],
    index_norm_weight: pl.Array[P, pl.Tensor[[INDEX_SOURCE_COUNT * INDEX_DIM], pl.BF16]],
    index_wq_b: pl.Array[P, pl.Tensor[[INDEX_SOURCE_COUNT, Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN]],
    index_wq_b_scale: pl.Array[
        P, pl.Tensor[[INDEX_SOURCE_COUNT * (Q_LORA // MX_GROUP), INDEX_H * INDEX_DIM], pl.FP8E8M0]
    ],
    index_weights_proj: pl.Array[P, pl.Tensor[[INDEX_SOURCE_COUNT, D, INDEX_H], pl.BF16]],
    hc_ffn_fn: pl.Array[P, pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32]],
    hc_ffn_scale: pl.Array[P, pl.Tensor[[WEIGHT_BANK_SIZE * 3], pl.FP32]],
    hc_ffn_base: pl.Array[P, pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC], pl.FP32]],
    ffn_norm_weight: pl.Array[P, pl.Tensor[[WEIGHT_BANK_SIZE * D], pl.BF16]],
    gate_weight: pl.Array[P, pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, D], pl.BF16]],
    correction_bias: pl.Array[P, pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS], pl.FP32]],
    routed_w13: pl.Array[
        P,
        pl.Tensor[
            [WEIGHT_BANK_SIZE * N_EXPERTS, ROUTED_W13_PANELS, 2, D // 2, ROUTED_W13_PANEL_BYTES], pl.UINT8
        ],
    ],
    routed_w13_scale: pl.Array[
        P, pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, D // MX_GROUP * (2 * W2_K)], pl.FP8E8M0]
    ],
    routed_w2: pl.Array[
        P, pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, ROUTED_W2_PANELS, W2_K, ROUTED_W2_PANEL_BYTES], pl.UINT8]
    ],
    routed_w2_scale: pl.Array[P, pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, W2_K // MX_GROUP * D], pl.FP8E8M0]],
    shared_w1: pl.Array[P, pl.Tensor[[WEIGHT_BANK_SIZE, D, MOE_INTER_LOCAL], pl.FP8E4M3FN]],
    shared_w1_scale: pl.Array[
        P, pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER_LOCAL], pl.FP8E8M0]
    ],
    shared_w2: pl.Array[P, pl.Tensor[[WEIGHT_BANK_SIZE, W2_K, D], pl.FP8E4M3FN]],
    shared_w2_scale: pl.Array[P, pl.Tensor[[WEIGHT_BANK_SIZE * (W2_K // MX_GROUP), D], pl.FP8E8M0]],
    shared_w3: pl.Array[P, pl.Tensor[[WEIGHT_BANK_SIZE, D, MOE_INTER_LOCAL], pl.FP8E4M3FN]],
    shared_w3_scale: pl.Array[
        P, pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER_LOCAL], pl.FP8E8M0]
    ],
    final_norm_weight: pl.Array[P, pl.Tensor[[D], pl.BF16]],
    lm_head_weight: pl.Array[P, pl.Tensor[[D, VOCAB_PER_TP], pl.BF16]],
    window_cache_pool: pl.InOut[
        pl.Array[P, pl.Tensor[[FWD_ORI_BLOCKS_DYN, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], pl.UINT8]]
    ],
    compressed_cache_pool: pl.InOut[
        pl.Array[
            P, pl.Tensor[[FWD_CMP_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, COMPRESSED_CACHE_BYTES], pl.UINT8]
        ]
    ],
    index_cache_pool: pl.InOut[
        pl.Array[P, pl.Tensor[[FWD_INDEX_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // 2], pl.UINT8]]
    ],
    index_cache_scale_pool: pl.InOut[
        pl.Array[
            P,
            pl.Tensor[
                [FWD_INDEX_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // INDEX_CACHE_GROUP],
                pl.FP8E8M0,
            ],
        ]
    ],
    state_cache_pool: pl.InOut[
        pl.Array[P, pl.Tensor[[FWD_STATE_BLOCKS_DYN, STATE_CAPACITY, STATE_WIDTH], pl.FP32]]
    ],
    hidden_states: pl.Out[pl.Array[P, pl.Tensor[[PREFILL_LOGIT_ROWS, D], pl.BF16]]],
    logits: pl.Out[pl.Array[P, pl.Tensor[[PREFILL_LOGIT_ROWS, VOCAB], pl.FP32]]],
    sampled_ids: pl.Out[pl.Array[P, pl.Tensor[[1], pl.INT32]]],
):
    kv_window_buf = pld.alloc_window_buffer([C, 544], dtype=pl.UINT8)
    kv_window = pld.window(kv_window_buf, [C, 544], dtype=pl.UINT8)
    kv_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    kv_arrived = pld.window(kv_arrived_buf, [P, 1], dtype=pl.INT32)
    q_latent_window_buf = pld.alloc_window_buffer([P * S, 1280], dtype=pl.UINT8)
    q_latent_window = pld.window(q_latent_window_buf, [P * S, 1280], dtype=pl.UINT8)
    q_latent_scale_window_buf = pld.alloc_window_buffer([P * S, 40], dtype=pl.UINT8)
    q_latent_scale_window = pld.window(q_latent_scale_window_buf, [P * S, 40], dtype=pl.UINT8)
    q_latent_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    q_latent_arrived = pld.window(q_latent_arrived_buf, [P, 1], dtype=pl.INT32)
    q_window_buf = pld.alloc_window_buffer([R, 32768], dtype=pl.BF16)
    q_window = pld.window(q_window_buf, [R, 32768], dtype=pl.BF16)
    q_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    q_arrived = pld.window(q_arrived_buf, [P, 1], dtype=pl.INT32)
    sink_window_buf = pld.alloc_window_buffer([P, LOCAL_H], dtype=pl.FP32)
    sink_window = pld.window(sink_window_buf, [P, LOCAL_H], dtype=pl.FP32)
    sink_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    sink_arrived = pld.window(sink_arrived_buf, [P, 1], dtype=pl.INT32)
    o_window_buf = pld.alloc_window_buffer([C, H_LOCAL], dtype=pl.INT8)
    o_window = pld.window(o_window_buf, [C, H_LOCAL], dtype=pl.INT8)
    o_scale_window_buf = pld.alloc_window_buffer([H_LOCAL // 64, P * S], dtype=pl.INT16)
    o_scale_window = pld.window(o_scale_window_buf, [H_LOCAL // 64, P * S], dtype=pl.INT16)
    o_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    o_arrived = pld.window(o_arrived_buf, [P, 1], dtype=pl.INT32)
    reduce_window_buf = pld.alloc_window_buffer([C, D], dtype=pl.BF16)
    reduce_window = pld.window(reduce_window_buf, [C, D], dtype=pl.BF16)
    reduce_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    reduce_arrived = pld.window(reduce_arrived_buf, [P, 1], dtype=pl.INT32)
    moe_x_buf = pld.alloc_window_buffer([MC, D], dtype=pl.UINT8)
    moe_x = pld.window(moe_x_buf, [MC, D], dtype=pl.UINT8)
    moe_sx_buf = pld.alloc_window_buffer([MC, D // 32], dtype=pl.UINT8)
    moe_sx = pld.window(moe_sx_buf, [MC, D // 32], dtype=pl.UINT8)
    moe_ids_buf = pld.alloc_window_buffer([MC, 6], dtype=pl.INT32)
    moe_ids = pld.window(moe_ids_buf, [MC, 6], dtype=pl.INT32)
    moe_weights_buf = pld.alloc_window_buffer([MC, 6], dtype=pl.FP32)
    moe_weights = pld.window(moe_weights_buf, [MC, 6], dtype=pl.FP32)
    moe_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    moe_arrived = pld.window(moe_arrived_buf, [P, 1], dtype=pl.INT32)
    moe_scatter_buf = pld.alloc_window_buffer([MC, D], dtype=pl.BF16)
    moe_scatter = pld.window(moe_scatter_buf, [MC, D], dtype=pl.BF16)
    moe_scatter_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    moe_scatter_arrived = pld.window(moe_scatter_arrived_buf, [P, 1], dtype=pl.INT32)
    cmp_window_buf = pld.alloc_window_buffer([CMP_ROWS, 416], dtype=pl.UINT8)
    cmp_window = pld.window(cmp_window_buf, [CMP_ROWS, 416], dtype=pl.UINT8)
    cmp_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    cmp_arrived = pld.window(cmp_arrived_buf, [P, 1], dtype=pl.INT32)
    c2a_tail_window_buf = pld.alloc_window_buffer([P * 16, 2048], dtype=pl.BF16)
    c2a_tail_window = pld.window(c2a_tail_window_buf, [P * 16, 2048], dtype=pl.BF16)
    c2a_tail_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    c2a_tail_arrived = pld.window(c2a_tail_arrived_buf, [P, 1], dtype=pl.INT32)
    embed_window_buf = pld.alloc_window_buffer([R, D], dtype=pl.BF16)
    embed_window = pld.window(embed_window_buf, [R, D], dtype=pl.BF16)
    embed_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    embed_arrived = pld.window(embed_arrived_buf, [P, 1], dtype=pl.INT32)
    engram_x_buf = pld.alloc_window_buffer([C, ENGRAM_K], dtype=pl.INT8)
    engram_x = pld.window(engram_x_buf, [C, ENGRAM_K], dtype=pl.INT8)
    engram_sx_buf = pld.alloc_window_buffer([C, 192], dtype=pl.UINT8)
    engram_sx = pld.window(engram_sx_buf, [C, 192], dtype=pl.UINT8)
    engram_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    engram_arrived = pld.window(engram_arrived_buf, [P, 1], dtype=pl.INT32)
    engram_kv_buf = pld.alloc_window_buffer([R, KV_OUT], dtype=pl.BF16)
    engram_kv = pld.window(engram_kv_buf, [R, KV_OUT], dtype=pl.BF16)
    engram_kv_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    engram_kv_arrived = pld.window(engram_kv_arrived_buf, [P, 1], dtype=pl.INT32)
    replay_window_buf = pld.alloc_window_buffer([R, REPLAY_ROW_BYTES], dtype=pl.INT8)
    replay_window = pld.window(replay_window_buf, [R, REPLAY_ROW_BYTES], dtype=pl.INT8)
    replay_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    replay_arrived = pld.window(replay_arrived_buf, [P, 1], dtype=pl.INT32)
    head_window_buf = pld.alloc_window_buffer([P, D], dtype=pl.BF16)
    head_window = pld.window(head_window_buf, [P, D], dtype=pl.BF16)
    head_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    head_arrived = pld.window(head_arrived_buf, [P, 1], dtype=pl.INT32)
    lm_window_buf = pld.alloc_window_buffer([PREFILL_LOGIT_ROWS, VOCAB], dtype=pl.BF16)
    lm_window = pld.window(lm_window_buf, [PREFILL_LOGIT_ROWS, VOCAB], dtype=pl.BF16)
    lm_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    lm_arrived = pld.window(lm_arrived_buf, [P, 1], dtype=pl.INT32)
    with pld.spmd(P):
        rank = pld.rank_idx()
        l2_prefill_fwd(
            embedding_ids[rank],
            engram_ids[rank],
            counts[rank],
            replay_rows[rank],
            position_ids[rank],
            q_rows[rank],
            q_positions[rank],
            q_window_indices[rank],
            index_ranges[rank],
            restore_indices[rank],
            window_slots[rank],
            history_slots[rank],
            main_slots[rank],
            c2a_compressed_slots[rank],
            c1a_compressed_slots[rank],
            head_owner[rank],
            logit_rows[rank],
            target_embedding_weight[rank],
            engram_scales,
            engram_payload,
            engram_wkv[rank],
            engram_wkv_scale[rank],
            engram_weight[rank],
            hc_attn_fn[rank],
            hc_attn_scale[rank],
            hc_attn_base[rank],
            attn_norm_weight[rank],
            wq_a[rank],
            wq_a_scale[rank],
            q_norm_weight[rank],
            wq_b[rank],
            wq_b_scale[rank],
            wkv[rank],
            wkv_scale[rank],
            kv_norm_weight[rank],
            attn_sink[rank],
            wo_a[rank],
            wo_a_scale[rank],
            wo_b[rank],
            wo_b_scale[rank],
            freqs_cos[rank],
            freqs_sin[rank],
            c2a_index_block_table[rank],
            c1a_index_block_table[rank],
            c2a_compressor_wkv[rank],
            c2a_compressor_wgate[rank],
            c1a_compressor_wkv[rank],
            state_block_table[rank],
            compressor_norm_weight[rank],
            index_wk[rank],
            index_norm_weight[rank],
            index_wq_b[rank],
            index_wq_b_scale[rank],
            index_weights_proj[rank],
            hc_ffn_fn[rank],
            hc_ffn_scale[rank],
            hc_ffn_base[rank],
            ffn_norm_weight[rank],
            gate_weight[rank],
            correction_bias[rank],
            routed_w13[rank],
            routed_w13_scale[rank],
            routed_w2[rank],
            routed_w2_scale[rank],
            shared_w1[rank],
            shared_w1_scale[rank],
            shared_w2[rank],
            shared_w2_scale[rank],
            shared_w3[rank],
            shared_w3_scale[rank],
            final_norm_weight[rank],
            lm_head_weight[rank],
            kv_window,
            kv_arrived,
            q_latent_window,
            q_latent_scale_window,
            q_latent_arrived,
            q_window,
            q_arrived,
            sink_window,
            sink_arrived,
            o_window,
            o_scale_window,
            o_arrived,
            reduce_window,
            reduce_arrived,
            moe_x,
            moe_sx,
            moe_ids,
            moe_weights,
            moe_arrived,
            moe_scatter,
            moe_scatter_arrived,
            cmp_window,
            cmp_arrived,
            c2a_tail_window,
            c2a_tail_arrived,
            embed_window,
            embed_arrived,
            engram_x,
            engram_sx,
            engram_arrived,
            engram_kv,
            engram_kv_arrived,
            replay_window,
            replay_arrived,
            head_window,
            head_arrived,
            lm_window,
            lm_arrived,
            window_cache_pool[rank],
            compressed_cache_pool[rank],
            index_cache_pool[rank],
            index_cache_scale_pool[rank],
            state_cache_pool[rank],
            hidden_states[rank],
            logits[rank],
            sampled_ids[rank],
            rank,
        )


@pl.jit(auto_scope=False)
def l2_prefill_fwd_dspark(
    embedding_ids: pl.Tensor[[C], pl.INT32],
    engram_ids: pl.Tensor[[2 * CAPACITY * N_HASH_COLS, 1], pl.INT32],
    counts: pl.Tensor[[2 + P], pl.INT32],
    replay_rows: pl.Tensor[[CAPACITY], pl.INT32],
    position_ids: pl.Tensor[[2, CAPACITY], pl.INT32],
    q_rows: pl.Tensor[[2, R], pl.INT32],
    q_positions: pl.Tensor[[2, R], pl.INT32],
    q_window_indices: pl.Tensor[[2, R, WINDOW], pl.INT32],
    index_ranges: pl.Tensor[[2, 3, R], pl.INT32],
    restore_indices: pl.Tensor[[2, CAPACITY], pl.INT32],
    window_slots: pl.Tensor[[2, CAPACITY], pl.INT64],
    history_slots: pl.Tensor[[2, HIST_DYN], pl.INT32],
    main_slots: pl.Tensor[[2, MAIN_DYN], pl.INT32],
    c2a_compressed_slots: pl.Tensor[[CAPACITY], pl.INT64],
    c1a_compressed_slots: pl.Tensor[[CAPACITY], pl.INT64],
    head_owner: pl.Tensor[[1], pl.INT32],
    logit_rows: pl.Tensor[[PREFILL_LOGIT_ROWS], pl.INT32],
    target_embedding_weight: pl.Tensor[[VOCAB_PER_TP, D], pl.BF16],
    engram_scales: pld.DistributedTensor[[2 * ENGRAM_SHARD_ROWS, 8], pl.UINT8],
    engram_payload: pld.DistributedTensor[[2 * ENGRAM_SHARD_ROWS, 256], pl.UINT8],
    engram_wkv: pl.Tensor[[2, ENGRAM_K, KV_OUT_LOCAL], pl.FP8E4M3FN],
    engram_wkv_scale: pl.Tensor[[2 * (ENGRAM_K // 32), KV_OUT_LOCAL], pl.FP8E8M0],
    engram_weight: pl.Tensor[[2, HC_MULT, D], pl.FP32],
    hc_attn_fn: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[WEIGHT_BANK_SIZE * 3], pl.FP32],
    hc_attn_base: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * D], pl.BF16],
    wq_a: pl.Tensor[[WEIGHT_BANK_SIZE, D, Q_LORA], pl.FP8E4M3FN],
    wq_a_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), Q_LORA], pl.FP8E8M0],
    q_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[WEIGHT_BANK_SIZE, Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN],
    wq_b_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (Q_LORA // MX_GROUP), LOCAL_H * HEAD_DIM], pl.FP8E8M0],
    wkv: pl.Tensor[[WEIGHT_BANK_SIZE, D, HEAD_DIM], pl.FP8E4M3FN],
    wkv_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), HEAD_DIM], pl.FP8E8M0],
    kv_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[WEIGHT_BANK_SIZE, LOCAL_O_GROUPS * O_GROUP_IN, O_LORA], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[WEIGHT_BANK_SIZE, LOCAL_O_GROUPS * O_GROUP_IN // 32, O_LORA], pl.FP8E8M0],
    wo_b: pl.Tensor[[WEIGHT_BANK_SIZE, LOCAL_O_WIDTH, D], pl.FP8E4M3FN],
    wo_b_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (LOCAL_O_WIDTH // MX_GROUP), D], pl.FP8E8M0],
    freqs_cos: pl.Tensor[[2, ROPE_ROWS_DYN, ROPE_DIM // 2], pl.FP32],
    freqs_sin: pl.Tensor[[2, ROPE_ROWS_DYN, ROPE_DIM // 2], pl.FP32],
    c2a_index_block_table: pl.Tensor[[1, FWD_C2A_TABLE_DYN], pl.INT32],
    c1a_index_block_table: pl.Tensor[[1, FWD_C1A_TABLE_DYN], pl.INT32],
    c2a_compressor_wkv: pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16, pl.NZ],
    c2a_compressor_wgate: pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16, pl.NZ],
    c1a_compressor_wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    state_block_table: pl.Tensor[[1, 1], pl.INT32],
    compressor_norm_weight: pl.Tensor[[KV_SOURCE_COUNT * HEAD_DIM], pl.BF16],
    index_wk: pl.Tensor[[INDEX_SOURCE_COUNT, HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ],
    index_norm_weight: pl.Tensor[[INDEX_SOURCE_COUNT * INDEX_DIM], pl.BF16],
    index_wq_b: pl.Tensor[[INDEX_SOURCE_COUNT, Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN],
    index_wq_b_scale: pl.Tensor[[INDEX_SOURCE_COUNT * (Q_LORA // MX_GROUP), INDEX_H * INDEX_DIM], pl.FP8E8M0],
    index_weights_proj: pl.Tensor[[INDEX_SOURCE_COUNT, D, INDEX_H], pl.BF16, pl.NZ],
    hc_ffn_fn: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[WEIGHT_BANK_SIZE * 3], pl.FP32],
    hc_ffn_base: pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC], pl.FP32],
    ffn_norm_weight: pl.Tensor[[WEIGHT_BANK_SIZE * D], pl.BF16],
    gate_weight: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, D], pl.BF16],
    correction_bias: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS], pl.FP32],
    routed_w13: pl.Tensor[
        [WEIGHT_BANK_SIZE * N_EXPERTS, ROUTED_W13_PANELS, 2, D // 2, ROUTED_W13_PANEL_BYTES], pl.UINT8
    ],
    routed_w13_scale: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, D // MX_GROUP * (2 * W2_K)], pl.FP8E8M0],
    routed_w2: pl.Tensor[
        [WEIGHT_BANK_SIZE * N_EXPERTS, ROUTED_W2_PANELS, W2_K, ROUTED_W2_PANEL_BYTES], pl.UINT8
    ],
    routed_w2_scale: pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, W2_K // MX_GROUP * D], pl.FP8E8M0],
    shared_w1: pl.Tensor[[WEIGHT_BANK_SIZE, D, MOE_INTER_LOCAL], pl.FP8E4M3FN],
    shared_w1_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER_LOCAL], pl.FP8E8M0],
    shared_w2: pl.Tensor[[WEIGHT_BANK_SIZE, W2_K, D], pl.FP8E4M3FN],
    shared_w2_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (W2_K // MX_GROUP), D], pl.FP8E8M0],
    shared_w3: pl.Tensor[[WEIGHT_BANK_SIZE, D, MOE_INTER_LOCAL], pl.FP8E4M3FN],
    shared_w3_scale: pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER_LOCAL], pl.FP8E8M0],
    final_norm_weight: pl.Tensor[[D], pl.BF16],
    lm_head_weight: pl.Tensor[[D, VOCAB_PER_TP], pl.BF16, pl.NZ],
    draft_source_rows: pl.Tensor[[DRAFT_ROWS], pl.INT32],
    draft_positions: pl.Tensor[[DRAFT_ROWS], pl.INT32],
    draft_slots: pl.Tensor[[DRAFT_ROWS_ALL], pl.INT64],
    draft_main_proj_weight: pl.Tensor[[MAIN_IN, D], pl.FP8E4M3FN],
    draft_main_proj_scale: pl.Tensor[[MAIN_IN // MX_GROUP, D], pl.FP8E8M0],
    draft_main_norm_weight: pl.Tensor[[D], pl.BF16],
    draft_wkv: pl.Tensor[[DSPARK_DRAFT_LAYERS, D, HEAD_DIM], pl.FP8E4M3FN],
    draft_wkv_scale: pl.Tensor[[DSPARK_DRAFT_LAYERS, D // MX_GROUP, HEAD_DIM], pl.FP8E8M0],
    draft_kv_norm_weight: pl.Tensor[[DSPARK_DRAFT_LAYERS, HEAD_DIM], pl.BF16],
    kv_window: pld.DistributedTensor,
    kv_arrived: pld.DistributedTensor,
    q_latent_window: pld.DistributedTensor,
    q_latent_scale_window: pld.DistributedTensor,
    q_latent_arrived: pld.DistributedTensor,
    q_window: pld.DistributedTensor,
    q_arrived: pld.DistributedTensor,
    sink_window: pld.DistributedTensor,
    sink_arrived: pld.DistributedTensor,
    o_window: pld.DistributedTensor,
    o_scale_window: pld.DistributedTensor,
    o_arrived: pld.DistributedTensor,
    reduce_window: pld.DistributedTensor,
    reduce_arrived: pld.DistributedTensor,
    moe_x: pld.DistributedTensor,
    moe_sx: pld.DistributedTensor,
    moe_ids: pld.DistributedTensor,
    moe_weights: pld.DistributedTensor,
    moe_arrived: pld.DistributedTensor,
    moe_scatter: pld.DistributedTensor,
    moe_scatter_arrived: pld.DistributedTensor,
    cmp_window: pld.DistributedTensor,
    cmp_arrived: pld.DistributedTensor,
    c2a_tail_window: pld.DistributedTensor,
    c2a_tail_arrived: pld.DistributedTensor,
    embed_window: pld.DistributedTensor,
    embed_arrived: pld.DistributedTensor,
    engram_x: pld.DistributedTensor,
    engram_sx: pld.DistributedTensor,
    engram_arrived: pld.DistributedTensor,
    engram_kv: pld.DistributedTensor,
    engram_kv_arrived: pld.DistributedTensor,
    replay_window: pld.DistributedTensor,
    replay_arrived: pld.DistributedTensor,
    head_window: pld.DistributedTensor,
    head_arrived: pld.DistributedTensor,
    lm_window: pld.DistributedTensor,
    lm_arrived: pld.DistributedTensor,
    draft_window: pld.DistributedTensor,
    draft_arrived: pld.DistributedTensor,
    window_cache_pool: pl.InOut[pl.Tensor[[FWD_ORI_BLOCKS_DYN, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    compressed_cache_pool: pl.InOut[
        pl.Tensor[[FWD_CMP_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, COMPRESSED_CACHE_BYTES], pl.UINT8]
    ],
    index_cache_pool: pl.InOut[
        pl.Tensor[[FWD_INDEX_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // 2], pl.UINT8]
    ],
    index_cache_scale_pool: pl.InOut[
        pl.Tensor[
            [FWD_INDEX_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // INDEX_CACHE_GROUP], pl.FP8E8M0
        ]
    ],
    state_cache_pool: pl.InOut[pl.Tensor[[FWD_STATE_BLOCKS_DYN, STATE_CAPACITY, STATE_WIDTH], pl.FP32]],
    draft_window_cache: pl.InOut[
        pl.Tensor[[DSPARK_DRAFT_LAYERS, DRAFT_ORI_BLOCKS_DYN, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], pl.UINT8]
    ],
    hidden_states: pl.Out[pl.Tensor[[PREFILL_LOGIT_ROWS, D], pl.BF16]],
    logits: pl.Out[pl.Tensor[[PREFILL_LOGIT_ROWS, VOCAB], pl.FP32]],
    sampled_ids: pl.Out[pl.Tensor[[1], pl.INT32]],
    rank: pl.Scalar[pl.INT32],
):
    history_slots.bind_dynamic(1, HIST_DYN)
    main_slots.bind_dynamic(1, MAIN_DYN)
    freqs_cos.bind_dynamic(1, ROPE_ROWS_DYN)
    freqs_sin.bind_dynamic(1, ROPE_ROWS_DYN)
    c2a_index_block_table.bind_dynamic(1, FWD_C2A_TABLE_DYN)
    c1a_index_block_table.bind_dynamic(1, FWD_C1A_TABLE_DYN)
    window_cache_pool.bind_dynamic(0, FWD_ORI_BLOCKS_DYN)
    compressed_cache_pool.bind_dynamic(0, FWD_CMP_BLOCKS_DYN)
    index_cache_pool.bind_dynamic(0, FWD_INDEX_BLOCKS_DYN)
    index_cache_scale_pool.bind_dynamic(0, FWD_INDEX_BLOCKS_DYN)
    state_cache_pool.bind_dynamic(0, FWD_STATE_BLOCKS_DYN)
    draft_window_cache.bind_dynamic(1, DRAFT_ORI_BLOCKS_DYN)
    captured = pl.create_tensor([MR, MAIN_IN], dtype=pl.BF16)
    sampled_done = prefill_fwd(
        embedding_ids,
        engram_ids,
        counts,
        replay_rows,
        position_ids,
        q_rows,
        q_positions,
        q_window_indices,
        index_ranges,
        restore_indices,
        window_slots,
        history_slots,
        main_slots,
        c2a_compressed_slots,
        c1a_compressed_slots,
        head_owner,
        logit_rows,
        target_embedding_weight,
        engram_scales,
        engram_payload,
        engram_wkv,
        engram_wkv_scale,
        engram_weight,
        hc_attn_fn,
        hc_attn_scale,
        hc_attn_base,
        attn_norm_weight,
        wq_a,
        wq_a_scale,
        q_norm_weight,
        wq_b,
        wq_b_scale,
        wkv,
        wkv_scale,
        kv_norm_weight,
        attn_sink,
        wo_a,
        wo_a_scale,
        wo_b,
        wo_b_scale,
        freqs_cos,
        freqs_sin,
        c2a_index_block_table,
        c1a_index_block_table,
        c2a_compressor_wkv,
        c2a_compressor_wgate,
        c1a_compressor_wkv,
        state_block_table,
        compressor_norm_weight,
        index_wk,
        index_norm_weight,
        index_wq_b,
        index_wq_b_scale,
        index_weights_proj,
        hc_ffn_fn,
        hc_ffn_scale,
        hc_ffn_base,
        ffn_norm_weight,
        gate_weight,
        correction_bias,
        routed_w13,
        routed_w13_scale,
        routed_w2,
        routed_w2_scale,
        shared_w1,
        shared_w1_scale,
        shared_w2,
        shared_w2_scale,
        shared_w3,
        shared_w3_scale,
        final_norm_weight,
        lm_head_weight,
        kv_window,
        kv_arrived,
        q_latent_window,
        q_latent_scale_window,
        q_latent_arrived,
        q_window,
        q_arrived,
        sink_window,
        sink_arrived,
        o_window,
        o_scale_window,
        o_arrived,
        reduce_window,
        reduce_arrived,
        moe_x,
        moe_sx,
        moe_ids,
        moe_weights,
        moe_arrived,
        moe_scatter,
        moe_scatter_arrived,
        cmp_window,
        cmp_arrived,
        c2a_tail_window,
        c2a_tail_arrived,
        embed_window,
        embed_arrived,
        engram_x,
        engram_sx,
        engram_arrived,
        engram_kv,
        engram_kv_arrived,
        replay_window,
        replay_arrived,
        head_window,
        head_arrived,
        lm_window,
        lm_arrived,
        window_cache_pool,
        compressed_cache_pool,
        index_cache_pool,
        index_cache_scale_pool,
        state_cache_pool,
        hidden_states,
        logits,
        sampled_ids,
        captured,
        draft_source_rows,
        rank,
        pl.tensor.dim(draft_window_cache, 1),
        True,
    )
    active = pl.read(counts, [rank + 2])
    with pl.scope():
        prefill_publish_draft_kv(
            captured[:DRAFT_ROWS, :],
            draft_main_proj_weight,
            draft_main_proj_scale,
            draft_main_norm_weight,
            draft_wkv,
            draft_wkv_scale,
            draft_kv_norm_weight,
            freqs_cos[0],
            freqs_sin[0],
            draft_positions,
            draft_slots,
            draft_window_cache,
            draft_window,
            draft_arrived,
            active,
            rank,
            sampled_done,
        )
    draft_rows = DSPARK_DRAFT_LAYERS * pl.tensor.dim(draft_window_cache, 1) * BLOCK_SIZE
    draft_records = pl.reshape(draft_window_cache, [draft_rows, WINDOW_CACHE_BYTES])
    retire_prefill_signals(draft_records, draft_arrived, 0, rank, P, True)


@pl.jit.host
def l3_prefill_fwd_dspark(
    engram_scales: pld.DistributedTensor[[2 * ENGRAM_SHARD_ROWS, 8], pl.UINT8],
    engram_payload: pld.DistributedTensor[[2 * ENGRAM_SHARD_ROWS, 256], pl.UINT8],
    embedding_ids: pl.Array[P, pl.Tensor[[C], pl.INT32]],
    engram_ids: pl.Array[P, pl.Tensor[[2 * CAPACITY * N_HASH_COLS, 1], pl.INT32]],
    counts: pl.Array[P, pl.Tensor[[2 + P], pl.INT32]],
    replay_rows: pl.Array[P, pl.Tensor[[CAPACITY], pl.INT32]],
    position_ids: pl.Array[P, pl.Tensor[[2, CAPACITY], pl.INT32]],
    q_rows: pl.Array[P, pl.Tensor[[2, R], pl.INT32]],
    q_positions: pl.Array[P, pl.Tensor[[2, R], pl.INT32]],
    q_window_indices: pl.Array[P, pl.Tensor[[2, R, WINDOW], pl.INT32]],
    index_ranges: pl.Array[P, pl.Tensor[[2, 3, R], pl.INT32]],
    restore_indices: pl.Array[P, pl.Tensor[[2, CAPACITY], pl.INT32]],
    window_slots: pl.Array[P, pl.Tensor[[2, CAPACITY], pl.INT64]],
    history_slots: pl.Array[P, pl.Tensor[[2, HIST_DYN], pl.INT32]],
    main_slots: pl.Array[P, pl.Tensor[[2, MAIN_DYN], pl.INT32]],
    c2a_compressed_slots: pl.Array[P, pl.Tensor[[CAPACITY], pl.INT64]],
    c1a_compressed_slots: pl.Array[P, pl.Tensor[[CAPACITY], pl.INT64]],
    head_owner: pl.Array[P, pl.Tensor[[1], pl.INT32]],
    logit_rows: pl.Array[P, pl.Tensor[[PREFILL_LOGIT_ROWS], pl.INT32]],
    target_embedding_weight: pl.Array[P, pl.Tensor[[VOCAB_PER_TP, D], pl.BF16]],
    engram_wkv: pl.Array[P, pl.Tensor[[2, ENGRAM_K, KV_OUT_LOCAL], pl.FP8E4M3FN]],
    engram_wkv_scale: pl.Array[P, pl.Tensor[[2 * (ENGRAM_K // 32), KV_OUT_LOCAL], pl.FP8E8M0]],
    engram_weight: pl.Array[P, pl.Tensor[[2, HC_MULT, D], pl.FP32]],
    hc_attn_fn: pl.Array[P, pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32]],
    hc_attn_scale: pl.Array[P, pl.Tensor[[WEIGHT_BANK_SIZE * 3], pl.FP32]],
    hc_attn_base: pl.Array[P, pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC], pl.FP32]],
    attn_norm_weight: pl.Array[P, pl.Tensor[[WEIGHT_BANK_SIZE * D], pl.BF16]],
    wq_a: pl.Array[P, pl.Tensor[[WEIGHT_BANK_SIZE, D, Q_LORA], pl.FP8E4M3FN]],
    wq_a_scale: pl.Array[P, pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), Q_LORA], pl.FP8E8M0]],
    q_norm_weight: pl.Array[P, pl.Tensor[[WEIGHT_BANK_SIZE * Q_LORA], pl.BF16]],
    wq_b: pl.Array[P, pl.Tensor[[WEIGHT_BANK_SIZE, Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN]],
    wq_b_scale: pl.Array[
        P, pl.Tensor[[WEIGHT_BANK_SIZE * (Q_LORA // MX_GROUP), LOCAL_H * HEAD_DIM], pl.FP8E8M0]
    ],
    wkv: pl.Array[P, pl.Tensor[[WEIGHT_BANK_SIZE, D, HEAD_DIM], pl.FP8E4M3FN]],
    wkv_scale: pl.Array[P, pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), HEAD_DIM], pl.FP8E8M0]],
    kv_norm_weight: pl.Array[P, pl.Tensor[[WEIGHT_BANK_SIZE * HEAD_DIM], pl.BF16]],
    attn_sink: pl.Array[P, pl.Tensor[[WEIGHT_BANK_SIZE * LOCAL_H], pl.FP32]],
    wo_a: pl.Array[P, pl.Tensor[[WEIGHT_BANK_SIZE, LOCAL_O_GROUPS * O_GROUP_IN, O_LORA], pl.FP8E4M3FN]],
    wo_a_scale: pl.Array[
        P, pl.Tensor[[WEIGHT_BANK_SIZE, LOCAL_O_GROUPS * O_GROUP_IN // 32, O_LORA], pl.FP8E8M0]
    ],
    wo_b: pl.Array[P, pl.Tensor[[WEIGHT_BANK_SIZE, LOCAL_O_WIDTH, D], pl.FP8E4M3FN]],
    wo_b_scale: pl.Array[P, pl.Tensor[[WEIGHT_BANK_SIZE * (LOCAL_O_WIDTH // MX_GROUP), D], pl.FP8E8M0]],
    freqs_cos: pl.Array[P, pl.Tensor[[2, ROPE_ROWS_DYN, ROPE_DIM // 2], pl.FP32]],
    freqs_sin: pl.Array[P, pl.Tensor[[2, ROPE_ROWS_DYN, ROPE_DIM // 2], pl.FP32]],
    c2a_index_block_table: pl.Array[P, pl.Tensor[[1, FWD_C2A_TABLE_DYN], pl.INT32]],
    c1a_index_block_table: pl.Array[P, pl.Tensor[[1, FWD_C1A_TABLE_DYN], pl.INT32]],
    c2a_compressor_wkv: pl.Array[P, pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16]],
    c2a_compressor_wgate: pl.Array[P, pl.Tensor[[C2A_SOURCE_COUNT, D, HEAD_DIM], pl.BF16]],
    c1a_compressor_wkv: pl.Array[P, pl.Tensor[[D, HEAD_DIM], pl.BF16]],
    state_block_table: pl.Array[P, pl.Tensor[[1, 1], pl.INT32]],
    compressor_norm_weight: pl.Array[P, pl.Tensor[[KV_SOURCE_COUNT * HEAD_DIM], pl.BF16]],
    index_wk: pl.Array[P, pl.Tensor[[INDEX_SOURCE_COUNT, HEAD_DIM, INDEX_DIM], pl.BF16]],
    index_norm_weight: pl.Array[P, pl.Tensor[[INDEX_SOURCE_COUNT * INDEX_DIM], pl.BF16]],
    index_wq_b: pl.Array[P, pl.Tensor[[INDEX_SOURCE_COUNT, Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN]],
    index_wq_b_scale: pl.Array[
        P, pl.Tensor[[INDEX_SOURCE_COUNT * (Q_LORA // MX_GROUP), INDEX_H * INDEX_DIM], pl.FP8E8M0]
    ],
    index_weights_proj: pl.Array[P, pl.Tensor[[INDEX_SOURCE_COUNT, D, INDEX_H], pl.BF16]],
    hc_ffn_fn: pl.Array[P, pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC, HC_DIM], pl.FP32]],
    hc_ffn_scale: pl.Array[P, pl.Tensor[[WEIGHT_BANK_SIZE * 3], pl.FP32]],
    hc_ffn_base: pl.Array[P, pl.Tensor[[WEIGHT_BANK_SIZE * MIX_HC], pl.FP32]],
    ffn_norm_weight: pl.Array[P, pl.Tensor[[WEIGHT_BANK_SIZE * D], pl.BF16]],
    gate_weight: pl.Array[P, pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, D], pl.BF16]],
    correction_bias: pl.Array[P, pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS], pl.FP32]],
    routed_w13: pl.Array[
        P,
        pl.Tensor[
            [WEIGHT_BANK_SIZE * N_EXPERTS, ROUTED_W13_PANELS, 2, D // 2, ROUTED_W13_PANEL_BYTES], pl.UINT8
        ],
    ],
    routed_w13_scale: pl.Array[
        P, pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, D // MX_GROUP * (2 * W2_K)], pl.FP8E8M0]
    ],
    routed_w2: pl.Array[
        P, pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, ROUTED_W2_PANELS, W2_K, ROUTED_W2_PANEL_BYTES], pl.UINT8]
    ],
    routed_w2_scale: pl.Array[P, pl.Tensor[[WEIGHT_BANK_SIZE * N_EXPERTS, W2_K // MX_GROUP * D], pl.FP8E8M0]],
    shared_w1: pl.Array[P, pl.Tensor[[WEIGHT_BANK_SIZE, D, MOE_INTER_LOCAL], pl.FP8E4M3FN]],
    shared_w1_scale: pl.Array[
        P, pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER_LOCAL], pl.FP8E8M0]
    ],
    shared_w2: pl.Array[P, pl.Tensor[[WEIGHT_BANK_SIZE, W2_K, D], pl.FP8E4M3FN]],
    shared_w2_scale: pl.Array[P, pl.Tensor[[WEIGHT_BANK_SIZE * (W2_K // MX_GROUP), D], pl.FP8E8M0]],
    shared_w3: pl.Array[P, pl.Tensor[[WEIGHT_BANK_SIZE, D, MOE_INTER_LOCAL], pl.FP8E4M3FN]],
    shared_w3_scale: pl.Array[
        P, pl.Tensor[[WEIGHT_BANK_SIZE * (D // MX_GROUP), MOE_INTER_LOCAL], pl.FP8E8M0]
    ],
    final_norm_weight: pl.Array[P, pl.Tensor[[D], pl.BF16]],
    lm_head_weight: pl.Array[P, pl.Tensor[[D, VOCAB_PER_TP], pl.BF16]],
    draft_source_rows: pl.Array[P, pl.Tensor[[DRAFT_ROWS], pl.INT32]],
    draft_positions: pl.Array[P, pl.Tensor[[DRAFT_ROWS], pl.INT32]],
    draft_slots: pl.Array[P, pl.Tensor[[DRAFT_ROWS_ALL], pl.INT64]],
    draft_main_proj_weight: pl.Array[P, pl.Tensor[[MAIN_IN, D], pl.FP8E4M3FN]],
    draft_main_proj_scale: pl.Array[P, pl.Tensor[[MAIN_IN // MX_GROUP, D], pl.FP8E8M0]],
    draft_main_norm_weight: pl.Array[P, pl.Tensor[[D], pl.BF16]],
    draft_wkv: pl.Array[P, pl.Tensor[[DSPARK_DRAFT_LAYERS, D, HEAD_DIM], pl.FP8E4M3FN]],
    draft_wkv_scale: pl.Array[P, pl.Tensor[[DSPARK_DRAFT_LAYERS, D // MX_GROUP, HEAD_DIM], pl.FP8E8M0]],
    draft_kv_norm_weight: pl.Array[P, pl.Tensor[[DSPARK_DRAFT_LAYERS, HEAD_DIM], pl.BF16]],
    window_cache_pool: pl.InOut[
        pl.Array[P, pl.Tensor[[FWD_ORI_BLOCKS_DYN, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], pl.UINT8]]
    ],
    compressed_cache_pool: pl.InOut[
        pl.Array[
            P, pl.Tensor[[FWD_CMP_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, COMPRESSED_CACHE_BYTES], pl.UINT8]
        ]
    ],
    index_cache_pool: pl.InOut[
        pl.Array[P, pl.Tensor[[FWD_INDEX_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // 2], pl.UINT8]]
    ],
    index_cache_scale_pool: pl.InOut[
        pl.Array[
            P,
            pl.Tensor[
                [FWD_INDEX_BLOCKS_DYN, COMPRESSED_POOL_UNIT_ROWS, 1, INDEX_DIM // INDEX_CACHE_GROUP],
                pl.FP8E8M0,
            ],
        ]
    ],
    state_cache_pool: pl.InOut[
        pl.Array[P, pl.Tensor[[FWD_STATE_BLOCKS_DYN, STATE_CAPACITY, STATE_WIDTH], pl.FP32]]
    ],
    draft_window_cache: pl.InOut[
        pl.Array[
            P,
            pl.Tensor[
                [DSPARK_DRAFT_LAYERS, DRAFT_ORI_BLOCKS_DYN, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], pl.UINT8
            ],
        ]
    ],
    hidden_states: pl.Out[pl.Array[P, pl.Tensor[[PREFILL_LOGIT_ROWS, D], pl.BF16]]],
    logits: pl.Out[pl.Array[P, pl.Tensor[[PREFILL_LOGIT_ROWS, VOCAB], pl.FP32]]],
    sampled_ids: pl.Out[pl.Array[P, pl.Tensor[[1], pl.INT32]]],
):
    kv_window_buf = pld.alloc_window_buffer([C, 544], dtype=pl.UINT8)
    kv_window = pld.window(kv_window_buf, [C, 544], dtype=pl.UINT8)
    kv_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    kv_arrived = pld.window(kv_arrived_buf, [P, 1], dtype=pl.INT32)
    q_latent_window_buf = pld.alloc_window_buffer([P * S, 1280], dtype=pl.UINT8)
    q_latent_window = pld.window(q_latent_window_buf, [P * S, 1280], dtype=pl.UINT8)
    q_latent_scale_window_buf = pld.alloc_window_buffer([P * S, 40], dtype=pl.UINT8)
    q_latent_scale_window = pld.window(q_latent_scale_window_buf, [P * S, 40], dtype=pl.UINT8)
    q_latent_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    q_latent_arrived = pld.window(q_latent_arrived_buf, [P, 1], dtype=pl.INT32)
    q_window_buf = pld.alloc_window_buffer([R, 32768], dtype=pl.BF16)
    q_window = pld.window(q_window_buf, [R, 32768], dtype=pl.BF16)
    q_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    q_arrived = pld.window(q_arrived_buf, [P, 1], dtype=pl.INT32)
    sink_window_buf = pld.alloc_window_buffer([P, LOCAL_H], dtype=pl.FP32)
    sink_window = pld.window(sink_window_buf, [P, LOCAL_H], dtype=pl.FP32)
    sink_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    sink_arrived = pld.window(sink_arrived_buf, [P, 1], dtype=pl.INT32)
    o_window_buf = pld.alloc_window_buffer([C, H_LOCAL], dtype=pl.INT8)
    o_window = pld.window(o_window_buf, [C, H_LOCAL], dtype=pl.INT8)
    o_scale_window_buf = pld.alloc_window_buffer([H_LOCAL // 64, P * S], dtype=pl.INT16)
    o_scale_window = pld.window(o_scale_window_buf, [H_LOCAL // 64, P * S], dtype=pl.INT16)
    o_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    o_arrived = pld.window(o_arrived_buf, [P, 1], dtype=pl.INT32)
    reduce_window_buf = pld.alloc_window_buffer([C, D], dtype=pl.BF16)
    reduce_window = pld.window(reduce_window_buf, [C, D], dtype=pl.BF16)
    reduce_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    reduce_arrived = pld.window(reduce_arrived_buf, [P, 1], dtype=pl.INT32)
    moe_x_buf = pld.alloc_window_buffer([MC, D], dtype=pl.UINT8)
    moe_x = pld.window(moe_x_buf, [MC, D], dtype=pl.UINT8)
    moe_sx_buf = pld.alloc_window_buffer([MC, D // 32], dtype=pl.UINT8)
    moe_sx = pld.window(moe_sx_buf, [MC, D // 32], dtype=pl.UINT8)
    moe_ids_buf = pld.alloc_window_buffer([MC, 6], dtype=pl.INT32)
    moe_ids = pld.window(moe_ids_buf, [MC, 6], dtype=pl.INT32)
    moe_weights_buf = pld.alloc_window_buffer([MC, 6], dtype=pl.FP32)
    moe_weights = pld.window(moe_weights_buf, [MC, 6], dtype=pl.FP32)
    moe_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    moe_arrived = pld.window(moe_arrived_buf, [P, 1], dtype=pl.INT32)
    moe_scatter_buf = pld.alloc_window_buffer([MC, D], dtype=pl.BF16)
    moe_scatter = pld.window(moe_scatter_buf, [MC, D], dtype=pl.BF16)
    moe_scatter_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    moe_scatter_arrived = pld.window(moe_scatter_arrived_buf, [P, 1], dtype=pl.INT32)
    cmp_window_buf = pld.alloc_window_buffer([CMP_ROWS, 416], dtype=pl.UINT8)
    cmp_window = pld.window(cmp_window_buf, [CMP_ROWS, 416], dtype=pl.UINT8)
    cmp_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    cmp_arrived = pld.window(cmp_arrived_buf, [P, 1], dtype=pl.INT32)
    c2a_tail_window_buf = pld.alloc_window_buffer([P * 16, 2048], dtype=pl.BF16)
    c2a_tail_window = pld.window(c2a_tail_window_buf, [P * 16, 2048], dtype=pl.BF16)
    c2a_tail_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    c2a_tail_arrived = pld.window(c2a_tail_arrived_buf, [P, 1], dtype=pl.INT32)
    embed_window_buf = pld.alloc_window_buffer([R, D], dtype=pl.BF16)
    embed_window = pld.window(embed_window_buf, [R, D], dtype=pl.BF16)
    embed_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    embed_arrived = pld.window(embed_arrived_buf, [P, 1], dtype=pl.INT32)
    engram_x_buf = pld.alloc_window_buffer([C, ENGRAM_K], dtype=pl.INT8)
    engram_x = pld.window(engram_x_buf, [C, ENGRAM_K], dtype=pl.INT8)
    engram_sx_buf = pld.alloc_window_buffer([C, 192], dtype=pl.UINT8)
    engram_sx = pld.window(engram_sx_buf, [C, 192], dtype=pl.UINT8)
    engram_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    engram_arrived = pld.window(engram_arrived_buf, [P, 1], dtype=pl.INT32)
    engram_kv_buf = pld.alloc_window_buffer([R, KV_OUT], dtype=pl.BF16)
    engram_kv = pld.window(engram_kv_buf, [R, KV_OUT], dtype=pl.BF16)
    engram_kv_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    engram_kv_arrived = pld.window(engram_kv_arrived_buf, [P, 1], dtype=pl.INT32)
    replay_window_buf = pld.alloc_window_buffer([R, REPLAY_ROW_BYTES], dtype=pl.INT8)
    replay_window = pld.window(replay_window_buf, [R, REPLAY_ROW_BYTES], dtype=pl.INT8)
    replay_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    replay_arrived = pld.window(replay_arrived_buf, [P, 1], dtype=pl.INT32)
    head_window_buf = pld.alloc_window_buffer([P, D], dtype=pl.BF16)
    head_window = pld.window(head_window_buf, [P, D], dtype=pl.BF16)
    head_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    head_arrived = pld.window(head_arrived_buf, [P, 1], dtype=pl.INT32)
    lm_window_buf = pld.alloc_window_buffer([PREFILL_LOGIT_ROWS, VOCAB], dtype=pl.BF16)
    lm_window = pld.window(lm_window_buf, [PREFILL_LOGIT_ROWS, VOCAB], dtype=pl.BF16)
    lm_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    lm_arrived = pld.window(lm_arrived_buf, [P, 1], dtype=pl.INT32)
    draft_window_buf = pld.alloc_window_buffer([DRAFT_ROWS_ALL, 544], dtype=pl.UINT8)
    draft_window = pld.window(draft_window_buf, [DRAFT_ROWS_ALL, 544], dtype=pl.UINT8)
    draft_arrived_buf = pld.alloc_window_buffer([P, 1], dtype=pl.INT32)
    draft_arrived = pld.window(draft_arrived_buf, [P, 1], dtype=pl.INT32)
    with pld.spmd(P):
        rank = pld.rank_idx()
        l2_prefill_fwd_dspark(
            embedding_ids[rank],
            engram_ids[rank],
            counts[rank],
            replay_rows[rank],
            position_ids[rank],
            q_rows[rank],
            q_positions[rank],
            q_window_indices[rank],
            index_ranges[rank],
            restore_indices[rank],
            window_slots[rank],
            history_slots[rank],
            main_slots[rank],
            c2a_compressed_slots[rank],
            c1a_compressed_slots[rank],
            head_owner[rank],
            logit_rows[rank],
            target_embedding_weight[rank],
            engram_scales,
            engram_payload,
            engram_wkv[rank],
            engram_wkv_scale[rank],
            engram_weight[rank],
            hc_attn_fn[rank],
            hc_attn_scale[rank],
            hc_attn_base[rank],
            attn_norm_weight[rank],
            wq_a[rank],
            wq_a_scale[rank],
            q_norm_weight[rank],
            wq_b[rank],
            wq_b_scale[rank],
            wkv[rank],
            wkv_scale[rank],
            kv_norm_weight[rank],
            attn_sink[rank],
            wo_a[rank],
            wo_a_scale[rank],
            wo_b[rank],
            wo_b_scale[rank],
            freqs_cos[rank],
            freqs_sin[rank],
            c2a_index_block_table[rank],
            c1a_index_block_table[rank],
            c2a_compressor_wkv[rank],
            c2a_compressor_wgate[rank],
            c1a_compressor_wkv[rank],
            state_block_table[rank],
            compressor_norm_weight[rank],
            index_wk[rank],
            index_norm_weight[rank],
            index_wq_b[rank],
            index_wq_b_scale[rank],
            index_weights_proj[rank],
            hc_ffn_fn[rank],
            hc_ffn_scale[rank],
            hc_ffn_base[rank],
            ffn_norm_weight[rank],
            gate_weight[rank],
            correction_bias[rank],
            routed_w13[rank],
            routed_w13_scale[rank],
            routed_w2[rank],
            routed_w2_scale[rank],
            shared_w1[rank],
            shared_w1_scale[rank],
            shared_w2[rank],
            shared_w2_scale[rank],
            shared_w3[rank],
            shared_w3_scale[rank],
            final_norm_weight[rank],
            lm_head_weight[rank],
            draft_source_rows[rank],
            draft_positions[rank],
            draft_slots[rank],
            draft_main_proj_weight[rank],
            draft_main_proj_scale[rank],
            draft_main_norm_weight[rank],
            draft_wkv[rank],
            draft_wkv_scale[rank],
            draft_kv_norm_weight[rank],
            kv_window,
            kv_arrived,
            q_latent_window,
            q_latent_scale_window,
            q_latent_arrived,
            q_window,
            q_arrived,
            sink_window,
            sink_arrived,
            o_window,
            o_scale_window,
            o_arrived,
            reduce_window,
            reduce_arrived,
            moe_x,
            moe_sx,
            moe_ids,
            moe_weights,
            moe_arrived,
            moe_scatter,
            moe_scatter_arrived,
            cmp_window,
            cmp_arrived,
            c2a_tail_window,
            c2a_tail_arrived,
            embed_window,
            embed_arrived,
            engram_x,
            engram_sx,
            engram_arrived,
            engram_kv,
            engram_kv_arrived,
            replay_window,
            replay_arrived,
            head_window,
            head_arrived,
            lm_window,
            lm_arrived,
            draft_window,
            draft_arrived,
            window_cache_pool[rank],
            compressed_cache_pool[rank],
            index_cache_pool[rank],
            index_cache_scale_pool[rank],
            state_cache_pool[rank],
            draft_window_cache[rank],
            hidden_states[rank],
            logits[rank],
            sampled_ids[rank],
            rank,
        )


SMOKE_PROJECTION_WEIGHT = 1 / 128


def _smoke_weight(name, shape, dtype):
    """Use a nonzero embedding and an NZ vocabulary column with a unique greedy winner."""
    if name == "lm_head_weight":

        def head():
            values = torch.zeros(shape, dtype=dtype)
            values[0].view(VOCAB_PER_TP // 16, D, 16)[0, :, 1] = 1.0
            return values

        return head
    if name == "target_embedding_weight":
        return 0.25
    if dtype == torch.float8_e8m0fnu:
        return lambda: torch.full(shape, 127, dtype=torch.uint8).view(dtype)
    if name.endswith("norm_weight") or name == "engram_weight":
        return 1.0
    if name in (
        "wkv",
        "draft_wkv",
        "draft_main_proj_weight",
        "c1a_compressor_wkv",
        "c2a_compressor_wkv",
        "index_wk",
    ):
        return lambda: torch.full(shape, SMOKE_PROJECTION_WEIGHT, dtype=torch.float32).to(dtype)
    return SparseZero(shape, dtype) if name.startswith("routed_w") else 0


def check_smoke_caches(tensors, *, dspark):
    """Check every rank's published records and the untouched rows of each rolling window."""

    # Constant positive embeddings and zero sublayer outputs leave equal HC streams.
    # Unit-gain RMSNorm rounds each constant projection to BF16 ones before RoPE.
    def rotated(positions, profile, width):
        unit = torch.ones(len(positions), width, dtype=torch.bfloat16)
        cos = tensors["freqs_cos"][0, profile, positions]
        sin = tensors["freqs_sin"][0, profile, positions]
        return rotate_tail(unit, cos, sin)

    def check(name, actual, expected):
        if not torch.equal(actual, expected.expand_as(actual)):
            raise RuntimeError(f"Incorrect prefill smoke records in {name}")

    def window(name, banks, positions, slots, profile):
        live = slots >= 0
        records = pack_prefill_cache(rotated(positions[live], profile, HEAD_DIM))
        # Empty windows have zero payload bytes and unit BF16 scales.
        expected = _new_cache(name, banks.shape[-2:], torch.uint8)
        expected[slots[live]] = records
        check(name, banks, expected)

    positions = tensors["position_ids"][0].long()
    slots = tensors["window_slots"][0]
    target = tensors["window_cache_pool"].view(P, N_LAYERS, -1, WINDOW_CACHE_BYTES)
    window("window_cache_pool", target[:, :2], positions[0], slots[0], 0)
    window("window_cache_pool", target[:, 2:20], positions[0], slots[0], 1)
    window("window_cache_pool", target[:, 20:], positions[1], slots[1], 1)
    if dspark:
        draft = tensors["draft_window_cache"].view(P, DSPARK_DRAFT_LAYERS, -1, WINDOW_CACHE_BYTES)
        draft_positions = tensors["draft_positions"].flatten().long()
        window("draft_window_cache", draft, draft_positions, tensors["draft_slots"][0], 0)

    pages = tensors["compressed_cache_pool"].shape[1] // 5
    for family, ratio in (("c2a", 2), ("c1a", 1)):
        mapping = tensors[f"{family}_compressed_slots"][0]
        live = mapping >= 0
        if not live.any():
            continue
        # C2A publishes completed pairs with the even token's rotary position.
        pos = positions[0, live] - (ratio - 1)
        records = pack_prefill_cache(rotated(pos, 1, HEAD_DIM), ratio)
        keys, scales = _fp4_keys(rotated(pos, 1, INDEX_DIM))
        for name, expected in (
            ("compressed_cache_pool", records),
            ("index_cache_pool", keys),
            ("index_cache_scale_pool", scales),
        ):
            pool = tensors[name].view(torch.uint8)
            if ratio == 2:
                banks = pool[:, : 3 * pages].view(P, C2A_SOURCE_COUNT, -1, expected.shape[-1])
            else:
                banks = pool[:, 3 * pages :].view(P, 1, -1, expected.shape[-1])
            check(f"{family} {name}", banks.index_select(2, mapping[live]), expected)

    # The state ring holds raw KV and gate projections before pair pooling.
    tail = positions[0, positions[0] >= 0][-STATE_CAPACITY:]
    state = torch.zeros(STATE_CAPACITY, STATE_WIDTH)
    state[tail % STATE_CAPACITY, :HEAD_DIM] = D * SMOKE_PROJECTION_WEIGHT
    check("state_cache_pool", tensors["state_cache_pool"], state)


def build_tensor_specs(args=None, *, dspark=False, retain_caches=True, max_seq_len=None, inputs=None):
    """Bind decode-compatible rank shards, lazy smoke weights and retained cache storage."""
    args = args or argparse.Namespace()
    if inputs is None:
        count = _single(getattr(args, "query_lens", None), CAPACITY)
        start = _single(getattr(args, "start_pos", None), 0)
        if not 0 < count <= CAPACITY or start < 0:
            raise ValueError("Invalid single-request prefill extent")
        limit = max_seq_len if max_seq_len is not None else getattr(args, "max_seq_len", None)
        prompt = torch.arange(start, start + count) % VOCAB
        tail = torch.arange(max(0, start - 3), start).flip(0) % VOCAB
        inputs = prepare_prefill_inputs(
            prompt_ids=prompt,
            capacity=CAPACITY,
            history_tail=tail,
            start_pos=start,
            replay_lens=getattr(args, "replay_lens", None),
            max_seq_len=limit,
            dspark=dspark,
        )
    validate_prefill_caches(inputs, dspark=dspark)
    types = {
        pl.INT32: torch.int32,
        pl.INT64: torch.int64,
        pl.UINT8: torch.uint8,
        pl.BF16: torch.bfloat16,
        pl.FP32: torch.float32,
        pl.FP8E4M3FN: torch.float8_e4m3fn,
        pl.FP8E8M0: torch.float8_e8m0fnu,
    }
    entry = l3_prefill_fwd_dspark if dspark else l3_prefill_fwd
    outputs = {"sampled_ids", "logits", "hidden_states"}
    caches = set(_cache_layout(1, 1, 1))
    local = {
        "q_rows",
        "q_positions",
        "q_window_indices",
        "index_ranges",
        "draft_source_rows",
        "draft_positions",
        "logit_rows",
    }
    specs = []
    for name, param in inspect.signature(entry._func).parameters.items():
        if name in ("engram_payload", "engram_scales"):
            continue
        ann = param.annotation.dtype
        dtype = types[ann.dtype]
        resident = "stacked"
        if name in inputs:
            value = inputs[name]
            if name not in local and value.ndim == len(ann.shape):
                value = value.unsqueeze(0).expand(P, *value.shape)
            shape = list(value.shape)
            if len(shape) != len(ann.shape) + 1 or shape[0] != P or value.dtype != dtype:
                raise ValueError(f"Invalid TP view for {name}")
            if any(isinstance(d, int) and d != actual for d, actual in zip(ann.shape, shape[1:])):
                raise ValueError(f"Invalid static extent for {name}")
            if name in caches:
                init = lambda value=value: value.contiguous()
                if not retain_caches:
                    resident = None
            else:
                init = value.contiguous()
                if name not in ("freqs_cos", "freqs_sin", "target_embedding_weight"):
                    resident = None
        else:
            shape = [P, *ann.shape]
            if name in outputs:
                init = None
                resident = None
            else:
                init = _smoke_weight(name, shape, dtype)
        specs.append(TensorSpec(name, shape, dtype, init_value=init, resident=resident))
    return specs


def prefill_forward_ring_heap(specs):
    """Size the persistent layer state and the largest nested attention, Engram or MoE scope."""
    by_name = {spec.name: spec for spec in specs}
    main = by_name["main_slots"].shape[-1]
    hist = by_name["history_slots"].shape[-1]
    c2 = by_name["c2a_index_block_table"].shape[-1] * 64
    c1 = by_name["c1a_index_block_table"].shape[-1] * 128
    shared = (
        (main + hist + CAPACITY) * HEAD_DIM * 2
        + main * 72
        + MR * (D * 28 + 4 * (640 + INDEX_TOPK + CANDIDATES))
    )
    attention = max(
        c2a_full_workspace(R, C, C, R, main, c2),
        c1a_full_workspace(R, C, C, R, main, c1),
        c1a_reindex_workspace(R, C, R, main),
    )
    moe = MC * (6 * D + 7 * W2_K + 128) + MR * D * 4
    engram = R * (3 * ENGRAM_K + 2 * KV_OUT) + ENGRAM_M * (ENGRAM_K + 192) + C * KV_OUT_LOCAL * 2
    draft = DRAFT_ROWS * (MAIN_IN * 3 + D * 8) if "draft_window_cache" in by_name else 0
    peak = shared + draft + max(attention, moe, engram) + (256 << 20)
    return prefill_ring_heap(peak, minimum=2**31)


def main():
    parser = argparse.ArgumentParser(description=__doc__, parents=[_shape])
    parser.add_argument("-p", "--platform", choices=("a5",), default="a5")
    parser.add_argument("-d", "--device", default=",".join(map(str, range(P))))
    parser.add_argument("--tp", type=int, choices=(2, 4, 8), default=P)
    parser.add_argument("--routed-layout", choices=("native", "nz"), default="nz" if ROUTED_NZ else "native")
    parser.add_argument("--weight-bank-size", type=int, choices=(1, 40), default=WEIGHT_BANK_SIZE)
    parser.add_argument("--num-routed-experts", type=int, default=N_EXPERTS)
    parser.add_argument("--query-lens", type=int, default=CAPACITY)
    parser.add_argument("--replay-lens", type=int)
    parser.add_argument("--start-pos", type=int, default=0)
    parser.add_argument("--max-seq-len", type=int)
    parser.add_argument("--engram-table-rows", type=int, default=ENGRAM_ROWS)
    parser.add_argument("--engram-storage", choices=("host", "device"), default=ENGRAM_STORAGE)
    parser.add_argument("--dspark", action="store_true")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--enable-chip-swimlane", type=int, choices=range(5), default=0)
    parser.add_argument("--runtime-dir")
    args = parser.parse_args()
    devices = [int(i) for i in args.device.split(",")]
    if len(devices) != P or len(set(devices)) != P or min(devices) < 0:
        parser.error("Specify one distinct nonnegative device ID per rank")
    try:
        specs = build_tensor_specs(args, dspark=args.dspark)
    except ValueError as error:
        parser.error(str(error))
    config = dict(
        backend_type=args.platform,
        execution_mode=False,
        distributed_config=DistributedConfig(device_ids=devices, num_sub_workers=0),
        ring_heap=prefill_forward_ring_heap(specs),
        enable_chip_swimlane=args.enable_chip_swimlane,
    )
    entry = l3_prefill_fwd_dspark if args.dspark else l3_prefill_fwd
    with zero_engram_window_sources(P, ENGRAM_SHARD_ROWS, compile_only=args.compile_only) as sources:
        result = run(
            fn=entry,
            specs=specs,
            config=config,
            compile_only=args.compile_only,
            golden_fn=None,
            return_tensors=not args.compile_only,
            persistent=True,
            runtime_dir=args.runtime_dir,
            window_sources=sources,
            window_memory_source=ENGRAM_STORAGE,
            a5_default_runtime="host_build_graph",
        )
    if not result.passed:
        raise SystemExit(result.error or 1)
    if not args.compile_only:
        outputs = result.tensors
        check_smoke_caches(outputs, dspark=args.dspark)
        if not (outputs["sampled_ids"] == 1).all():
            raise RuntimeError("Prefill smoke case missed the expected greedy token")
        for key in ("hidden_states", "logits"):
            value = outputs[key]
            if (
                not value[:, 0].count_nonzero()
                or not torch.isfinite(value).all()
                or value[:, 1:].count_nonzero()
            ):
                raise RuntimeError(f"Invalid active or padded {key}")
            torch.testing.assert_close(value, value[:1].expand_as(value), rtol=0, atol=0)


if __name__ == "__main__":
    main()
