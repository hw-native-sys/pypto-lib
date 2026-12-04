# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# ci: no-sim
"""Device metadata, generation guards and accepted-prefix cache publication."""

from dataclasses import dataclass

import pypto.language as pl
import torch
from golden import ScalarSpec, TensorSpec
from pypto.runtime import pto_isa_include_dir

from models.deepseek_v4_1_flash_lowlat.compressor import FIXTURE_HISTORY, STATE_RING
from models.deepseek_v4_1_flash_lowlat.config import (
    COMPRESSED_CACHE_BYTES, DSPARK_DRAFT_LAYERS, DSPARK_NOISE_TOKEN_ID, DSPARK_SPEC_TOKENS, DSPARK_SWA_INDEX_WIDTH, HEAD_DIM,
    INDEX_ROW_BYTES, KV_SOURCE_LAYERS, LAYERS, VOCAB, WINDOW, WINDOW_CACHE_BYTES,
)
from models.deepseek_v4_1_flash_lowlat.decode_shapes import M_TILE
from models.deepseek_v4_1_flash_lowlat.lm_head import PAIR_WORDS
from models.deepseek_v4_1_flash_lowlat.projection import KERNELS
from models.deepseek_v4_1_flash_lowlat.swa import UNION_TILE
from models.deepseek_v4_1_flash_lowlat.validation import validate

STATE_WORDS = 8
EPOCH_STEPS = (40, 8, 2, 1, 1, 3, 5)
EPOCH_DOMAINS = len(EPOCH_STEPS)
KV_SOURCES = len(KV_SOURCE_LAYERS)
ROPE_CAPACITY = 256


@pl.jit.extern(core_type="aiv", source=KERNELS / "dspark_prepare.cpp", include_dirs=(pto_isa_include_dir(),))
def _prepare(
    state: pl.Tensor, control: pl.Tensor, pending: pl.Tensor, token_map: pl.Tensor, multipliers: pl.Tensor,
    buckets: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor,
    request: pl.Out[pl.Tensor], ids: pl.Out[pl.Tensor], positions: pl.Out[pl.Tensor], active: pl.Out[pl.Tensor],
    slots: pl.Out[pl.Tensor], window: pl.Out[pl.Tensor], key_positions: pl.Out[pl.Tensor],
    target_cos: pl.Out[pl.Tensor], target_sin: pl.Out[pl.Tensor], cmp_cos: pl.Out[pl.Tensor],
    cmp_sin: pl.Out[pl.Tensor], hashes: pl.Out[pl.Tensor], rows: pl.Scalar[pl.INDEX], capacity: pl.Scalar[pl.INDEX],
) -> tuple[pl.Tensor, pl.Tensor, pl.Tensor, pl.Tensor, pl.Tensor, pl.Tensor, pl.Tensor, pl.Tensor, pl.Tensor,
           pl.Tensor, pl.Tensor, pl.Tensor]:
    return request, ids, positions, active, slots, window, key_positions, target_cos, target_sin, cmp_cos, cmp_sin, hashes


@pl.jit.extern(core_type="aiv", source=KERNELS / "dspark_accept.cpp", include_dirs=(pto_isa_include_dir(),))
def _accept(
    state: pl.InOut[pl.Tensor], control: pl.Tensor, ids: pl.Tensor, sampled: pl.Tensor,
    request: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor, acceptance: pl.Out[pl.Tensor],
    anchor: pl.Out[pl.Tensor], enabled: pl.Out[pl.Tensor], context_active: pl.Out[pl.Tensor],
    query_active: pl.Out[pl.Tensor], context_slots: pl.Out[pl.Tensor], query_slots: pl.Out[pl.Tensor],
    query_ids: pl.Out[pl.Tensor], window: pl.Out[pl.Tensor], context_cos: pl.Out[pl.Tensor],
    context_sin: pl.Out[pl.Tensor], query_cos: pl.Out[pl.Tensor], query_sin: pl.Out[pl.Tensor],
    capacity: pl.Scalar[pl.INDEX], draft_enabled: pl.Scalar[pl.INDEX],
) -> tuple[pl.Tensor, pl.Tensor, pl.Tensor, pl.Tensor, pl.Tensor, pl.Tensor, pl.Tensor, pl.Tensor, pl.Tensor,
           pl.Tensor, pl.Tensor, pl.Tensor, pl.Tensor, pl.Tensor]:
    return (state, acceptance, anchor, enabled, context_active, query_active, context_slots, query_slots, query_ids,
            window, context_cos, context_sin, query_cos, query_sin)


@pl.jit.extern(core_type="aiv", source=KERNELS / "dspark_promote.cpp", include_dirs=(pto_isa_include_dir(),))
def _promote(
    cache: pl.InOut[pl.Tensor], cmp: pl.InOut[pl.Tensor], idx: pl.InOut[pl.Tensor], ring: pl.InOut[pl.Tensor],
    journal: pl.Tensor, pages: pl.Tensor, request: pl.Tensor, acceptance: pl.Tensor,
    history: pl.Scalar[pl.INDEX], page_count: pl.Scalar[pl.INDEX],
) -> tuple[pl.Tensor, pl.Tensor, pl.Tensor, pl.Tensor]:
    return cache, cmp, idx, ring


@pl.jit.inline(auto_scope=False)
def prepare_cycle(
    state: pl.Tensor, control: pl.Tensor, pending: pl.Tensor, token_map: pl.Tensor, multipliers: pl.Tensor,
    buckets: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor, rows: pl.constexpr, capacity: pl.constexpr,
):
    """Materialize the live verification envelope and isolate SWA journal slots."""
    request = pl.create_tensor([8], dtype=pl.INT32)
    ids = pl.create_tensor([M_TILE], dtype=pl.INT32)
    positions = pl.create_tensor([1, M_TILE], dtype=pl.INT32)
    active = pl.create_tensor([1, 8], dtype=pl.INT32)
    slots = pl.create_tensor([LAYERS, M_TILE], dtype=pl.INT32)
    window = pl.create_tensor([LAYERS, 1, UNION_TILE], dtype=pl.INT32)
    key_positions = pl.create_tensor([1, UNION_TILE], dtype=pl.INT32)
    target_cos = pl.create_tensor([2, M_TILE, 32], dtype=pl.FP32)
    target_sin = pl.create_tensor([2, M_TILE, 32], dtype=pl.FP32)
    cmp_cos = pl.create_tensor([4, M_TILE, 32], dtype=pl.FP32)
    cmp_sin = pl.create_tensor([4, M_TILE, 32], dtype=pl.FP32)
    hashes = pl.create_tensor([2, rows, 24], dtype=pl.INT32)
    workers = pl.min(LAYERS, 2 * pl.system.available_cluster_count())
    with pl.spmd(workers, name_hint="dspark_prepare", allow_early_resolve=True):
        (request, ids, positions, active, slots, window, key_positions, target_cos, target_sin,
         cmp_cos, cmp_sin, hashes) = _prepare(
            state, control, pending, token_map, multipliers, buckets, cos, sin, request, ids, positions,
            active, slots, window, key_positions, target_cos, target_sin, cmp_cos, cmp_sin, hashes, rows, capacity)
    return request, ids, positions, active, slots, window, key_positions, target_cos, target_sin, cmp_cos, cmp_sin, hashes


@pl.jit.inline(auto_scope=False)
def accept_and_commit(
    state: pl.Tensor, control: pl.Tensor, ids: pl.Tensor, sampled: pl.Tensor, request: pl.Tensor,
    cos: pl.Tensor, sin: pl.Tensor, cache: pl.Tensor, cmp: pl.Tensor, idx: pl.Tensor, ring: pl.Tensor,
    journal: pl.Tensor, pages: pl.Tensor, acceptance: pl.Tensor,
    capacity: pl.constexpr, draft_enabled: pl.Scalar[pl.INDEX],
):
    """Promote the accepted target-input rows and form the incremental draft envelope."""
    anchor = pl.create_tensor([1, PAIR_WORDS], dtype=pl.INT32)
    enabled = pl.create_tensor([1], dtype=pl.INT32)
    context_active = pl.create_tensor([1, 8], dtype=pl.INT32)
    query_active = pl.create_tensor([1, 8], dtype=pl.INT32)
    context_slots = pl.create_tensor([DSPARK_DRAFT_LAYERS, M_TILE], dtype=pl.INT32)
    query_slots = pl.create_tensor([M_TILE], dtype=pl.INT32)
    query_ids = pl.create_tensor([M_TILE], dtype=pl.INT32)
    window = pl.create_tensor([1, DSPARK_SWA_INDEX_WIDTH], dtype=pl.INT32)
    context_cos = pl.create_tensor([M_TILE, 32], dtype=pl.FP32)
    context_sin = pl.create_tensor([M_TILE, 32], dtype=pl.FP32)
    query_cos = pl.create_tensor([M_TILE, 32], dtype=pl.FP32)
    query_sin = pl.create_tensor([M_TILE, 32], dtype=pl.FP32)
    (state, acceptance, anchor, enabled, context_active, query_active, context_slots, query_slots, query_ids,
     window, context_cos, context_sin, query_cos, query_sin) = _accept(
        state, control, ids, sampled, request, cos, sin, acceptance, anchor, enabled, context_active, query_active,
        context_slots, query_slots, query_ids, window, context_cos, context_sin, query_cos, query_sin,
        capacity, draft_enabled,
    )
    history = pl.tensor.dim(cmp, 1) - M_TILE
    page_count = pl.tensor.dim(pages, 1)
    workers = pl.min(LAYERS + KV_SOURCES * 2, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="dspark_promote_prefix", allow_early_resolve=True) as promoted:
        cache, cmp, idx, ring = _promote(cache, cmp, idx, ring, journal, pages, request, acceptance, history, page_count)
    return (state, cache, cmp, idx, ring, acceptance, anchor, enabled, context_active, query_active, context_slots,
            query_slots, query_ids, window, context_cos, context_sin, query_cos, query_sin, promoted)


@pl.jit.inline(auto_scope=False)
def commit_drafts(
    state: pl.Tensor, control: pl.Tensor, acceptance: pl.Tensor, enabled: pl.Tensor, pending: pl.Tensor,
    pending_confidence: pl.Tensor, drafts: pl.Tensor, confidence: pl.Tensor, promoted: pl.Scalar[pl.TASK_ID],
):
    """Publish pending guesses only into the active generation."""
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="dspark_commit_drafts", deps=[promoted],
               allow_early_resolve=True) as committed:
        if pl.read(acceptance, [0]) > 0 and pl.read(state, [1]) == pl.read(control, [0]):
            proposed = pl.read(enabled, [0]) == 1
            if proposed:
                pl.write(state, [4], pl.cast(DSPARK_SPEC_TOKENS, pl.INT32))
            else:
                pl.write(state, [4], pl.cast(0, pl.INT32))
            for row in pl.range(DSPARK_SPEC_TOKENS):
                if proposed:
                    pl.write(pending, [row, 0], pl.read(drafts, [row, 0]))
                    pl.write(pending_confidence, [row, 0], pl.read(confidence, [row, 0]))
                else:
                    pl.write(pending, [row, 0], pl.cast(-1, pl.INT32))
                    pl.write(pending_confidence, [row, 0], 0.0)
    return state, pending, pending_confidence, committed


@pl.jit(auto_scope=False)
def state_entry(
    state: pl.InOut[pl.Tensor], control: pl.Tensor, pending: pl.InOut[pl.Tensor],
    pending_confidence: pl.InOut[pl.Tensor], token_map: pl.Tensor, multipliers: pl.Tensor, buckets: pl.Tensor,
    cos: pl.Tensor, sin: pl.Tensor, sampled: pl.Tensor, cache: pl.InOut[pl.Tensor], cmp: pl.InOut[pl.Tensor],
    idx: pl.InOut[pl.Tensor], ring: pl.InOut[pl.Tensor], journal: pl.Tensor, pages: pl.Tensor,
    acceptance: pl.Out[pl.Tensor], drafts: pl.Tensor, confidence: pl.Tensor, rows: pl.constexpr,
    capacity: pl.constexpr,
):
    """Compile the prepare, prefix promotion and draft commit kernels."""
    (request, ids, _positions, _active, _slots, _window, _key_positions, _target_cos, _target_sin,
     _cmp_cos, _cmp_sin, _hashes) = prepare_cycle(state, control, pending, token_map, multipliers, buckets,
                                                 cos, sin, rows, capacity)
    (state_out, cache_out, cmp_out, idx_out, ring_out, acceptance_out, _anchor, enabled, _ctx_active, _q_active,
     _ctx_slots, _q_slots, _q_ids, _draft_window, _ctx_cos, _ctx_sin, _q_cos, _q_sin, promoted) = accept_and_commit(
        state, control, ids, sampled, request, cos, sin, cache, cmp, idx, ring, journal, pages, acceptance, capacity, 1,
    )
    state_out, pending, pending_confidence, _committed = commit_drafts(
        state_out, control, acceptance_out, enabled, pending, pending_confidence, drafts, confidence, promoted,
    )
    return state_out, pending, pending_confidence, cache_out, cmp_out, idx_out, ring_out, acceptance_out


def state_specs(rope_capacity=ROPE_CAPACITY):
    if rope_capacity < 1:
        raise ValueError("RoPE capacity must be positive")
    i32, f32, byte = torch.int32, torch.float32, torch.uint8
    return (
        ("state", (STATE_WORDS,), i32), ("control", (8,), i32),
        ("pending_ids", (DSPARK_SPEC_TOKENS, PAIR_WORDS), i32),
        ("pending_confidence", (DSPARK_SPEC_TOKENS, 8), f32),
        ("token_map", (VOCAB,), i32), ("multipliers", (2, 3), torch.int64), ("buckets", (2, 24, 2), i32),
        ("rope_cos", (2, rope_capacity, 32), f32), ("rope_sin", (2, rope_capacity, 32), f32),
    )


def build(g):
    i32, f32, byte = torch.int32, torch.float32, torch.uint8
    tensors = (
        *state_specs(), ("sampled", (g.rows, PAIR_WORDS), i32),
        ("cache", (LAYERS, 2, WINDOW, WINDOW_CACHE_BYTES), byte),
        ("cmp", (4, FIXTURE_HISTORY + M_TILE, COMPRESSED_CACHE_BYTES), byte),
        ("idx", (4, FIXTURE_HISTORY + M_TILE, INDEX_ROW_BYTES), byte),
        ("ring", (4, STATE_RING, 2 * HEAD_DIM), f32), ("journal", (4, M_TILE, 2 * HEAD_DIM), f32),
        ("pages", (4, 4), i32), ("acceptance", (8,), i32),
        ("drafts", (DSPARK_SPEC_TOKENS, PAIR_WORDS), i32), ("confidence", (DSPARK_SPEC_TOKENS, 8), f32),
    )
    return [*(TensorSpec(name, dims, dtype) for name, dims, dtype in tensors),
            ScalarSpec("rows", i32, g.rows), ScalarSpec("capacity", i32, ROPE_CAPACITY)]


@dataclass
class CycleState:
    generation: int
    position: int
    limit: int
    anchor: int
    pending: tuple = ()
    history: tuple = ()
    valid: bool = True


def golden_prepare(state, expected, rows, anchor_only=False):
    if not state.valid or state.generation != expected or not 0 <= state.position < state.limit:
        return ()
    width = 1 if anchor_only else min(rows, 1 + len(state.pending), state.limit - state.position)
    return (state.anchor, *state.pending[:width - 1])


def golden_accept(state, expected, tokens, sampled, eos, anchor_only=False, draft_enabled=True):
    if not tokens or state.generation != expected or not state.valid:
        return 0, False
    matched = 0
    while tokens[matched] != eos and matched + 1 < len(tokens) and sampled[matched] == tokens[matched + 1]:
        matched += 1
    accepted = matched + 1
    state.history = (*state.history, *tokens[:accepted])
    state.position += accepted
    state.anchor = int(sampled[matched])
    state.pending = ()
    state.valid = tokens[matched] != eos and state.anchor != eos and state.position < state.limit
    can_draft = state.valid and not anchor_only and draft_enabled and state.position + DSPARK_SPEC_TOKENS < state.limit
    return accepted, can_draft


def golden_promote(position, accepted, cache, cmp, idx, ring, journal, pages):
    """Apply the same layouts to a shape-reduced cache fixture."""
    history = cmp.shape[1] - M_TILE
    for row in range(accepted):
        absolute = position + row
        cache[:, absolute % WINDOW] = cache[:, WINDOW + row]
        for source in range(4):
            ratio, page_size = (1, 128) if source == 3 else (2, 64)
            if ratio == 2:
                ring[source, absolute % STATE_RING] = journal[source, row]
            if (absolute + 1) % ratio:
                continue
            logical = absolute // ratio
            page = pages[source, logical // page_size].item()
            if 0 <= page < history // page_size:
                target = page * page_size + logical % page_size
                cmp[source, target] = cmp[source, history + row]
                idx[source, target] = idx[source, history + row]


def check(g):
    for matched in range(6):
        state = CycleState(7, 127, 256, 10, tuple(range(11, 16)), (8, 9))
        tokens = golden_prepare(state, 7, g.rows)
        live_match = min(matched, len(tokens) - 1)
        sampled = (*tokens[1:live_match + 1], 21, 99, 98, 97, 96, 95)
        accepted, can_draft = golden_accept(state, 7, tokens, sampled, 0)
        assert (accepted, can_draft, state.anchor) == (live_match + 1, True, 21)
        assert state.position == 127 + accepted and state.history == (8, 9, *tokens[:accepted])

    cache = torch.zeros(3, 2 * WINDOW, 4, dtype=torch.int32)
    cmp = torch.zeros(4, FIXTURE_HISTORY + M_TILE, 3, dtype=torch.int32)
    idx = torch.zeros(4, FIXTURE_HISTORY + M_TILE, 2, dtype=torch.int32)
    ring = torch.zeros(4, STATE_RING, 2, dtype=torch.int32)
    journal = torch.arange(1, 1 + 4 * M_TILE * 2).reshape(4, M_TILE, 2).int()
    cache[:, WINDOW:WINDOW + 6] = torch.arange(1, 7).view(1, 6, 1)
    cmp[:, FIXTURE_HISTORY:FIXTURE_HISTORY + 6] = torch.arange(11, 17).view(1, 6, 1)
    idx[:, FIXTURE_HISTORY:FIXTURE_HISTORY + 6] = torch.arange(21, 27).view(1, 6, 1)
    pages = torch.tensor([[1, 0, 3, 2]] * 3 + [[1, 0, -1, -1]])
    golden_promote(127, 3, cache, cmp, idx, ring, journal, pages)
    assert cache[0, [127, 0, 1, 2], 0].tolist() == [1, 2, 3, 0]
    assert cmp[0, [127, 0, 1], 0].tolist() == [11, 13, 0]
    assert idx[3, [255, 0, 1, 2], 0].tolist() == [21, 22, 23, 0]
    torch.testing.assert_close(ring[:3, [7, 0, 1]], journal[:3, :3])
    assert not ring[:, 2].any() and not ring[3].any()
    before = ring.clone()
    golden_promote(130, 0, cache, cmp, idx, ring, journal, pages)
    torch.testing.assert_close(ring, before, atol=0, rtol=0)

    state = CycleState(9, 1, 7, 10, (11, 12, 13, 14, 15), (9,))
    assert not golden_prepare(state, 8, 6)
    assert golden_accept(state, 8, (10,), (11,), 0) == (0, False)
    assert state.pending == (11, 12, 13, 14, 15) and state.history == (9,)
    assert golden_accept(state, 9, golden_prepare(state, 9, 6, True), (0,), 0, True) == (1, False)
    assert not state.valid and state.history == (9, 10)
    assert DSPARK_NOISE_TOKEN_ID < VOCAB


if __name__ == "__main__":
    validate(state_entry, build, check)
