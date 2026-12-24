# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""Greedy, stochastic, and rejection sampling for DeepSeek-V4.1 logits."""

import os
import sys
from pathlib import Path

import pypto.language as pl
from pypto.runtime import pto_isa_include_dir

from config import DECODE_BATCH, DECODE_MAX_TOKENS, DECODE_SEQ, DSPARK_QUERY_WIDTH
from config import FLASH as M


def _parse_int_argv(name, default=None):
    for i, tok in enumerate(sys.argv):
        if tok == name and i + 1 < len(sys.argv):
            return int(sys.argv[i + 1])
        if tok.startswith(f"{name}="):
            return int(tok.split("=", 1)[1])
    return default


# model config
VOCAB = M.vocab_size
SAMPLED_IDS_PAD = 8

# Standalone validation shape.
if __name__ == "__main__":
    SAMPLE_ROWS = _parse_int_argv("--rows", DECODE_MAX_TOKENS)
    if SAMPLE_ROWS <= 0:
        raise SystemExit(f"--rows must be positive, got {SAMPLE_ROWS}")
else:
    SAMPLE_ROWS = DECODE_MAX_TOKENS

# Sampling parameter normalization on the host.
SAMPLING_EPS = 1e-5

# Compact MTP pool; slot 0 is reserved for bonus and padding rows.
COMPACT_TOPK = 1024
COMPACT_POOL_SLOTS = 65
COMPACT_POOL_ROWS = COMPACT_POOL_SLOTS * DSPARK_QUERY_WIDTH

# Compact target sampling geometry.
COMPACT_REQUEST_TILE = 8
COMPACT_ROW_TILE = ((COMPACT_REQUEST_TILE * DECODE_SEQ + 31) // 32) * 32
COMPACT_ROWS = DECODE_BATCH * DECODE_SEQ
COMPACT_WORKERS = 64
COMPACT_ROW_WORKERS = min(COMPACT_WORKERS, COMPACT_ROWS)
COMPACT_SLOTS = (COMPACT_ROWS + COMPACT_ROW_WORKERS - 1) // COMPACT_ROW_WORKERS
COMPACT_LANES_TILE = 64
COMPACT_SEARCH_ROUNDS = 16
COMPACT_MIN_PROB = 2.0**-32
COMPACT_NEG_INF = float("-inf")
COMPACT_SCALE = 2147483648.0
COMPACT_LOOKUP_THREADS = 64

SAMPLING_KERNEL_DIR = Path(__file__).parent / "kernels"
SAMPLING_CANN = Path(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest"))
SAMPLING_ASC = SAMPLING_CANN / "asc/include"
SAMPLING_CANN_INCLUDES = (
    SAMPLING_ASC, SAMPLING_ASC.parent, SAMPLING_ASC / "basic_api",
    SAMPLING_ASC / "interface", SAMPLING_CANN / "include",
)
SAMPLING_INCLUDES = (SAMPLING_KERNEL_DIR, pto_isa_include_dir(),
                     *(path for path in SAMPLING_CANN_INCLUDES if path.is_dir()))


@pl.jit.inline(auto_scope=False)
def prepare_read_rows(
    # decode_prepare produces [token, logical_slot, physical_pool_row, ...].
    proposals: pl.Tensor,
    active_widths: pl.Tensor[[DECODE_BATCH], pl.INT32],
    read_rows: pl.Out[pl.Tensor[[DECODE_BATCH * DECODE_SEQ], pl.INT32]],
    is_verify: pl.Out[pl.Tensor[[DECODE_BATCH * DECODE_SEQ], pl.INT8]],
    row_to_req: pl.Out[pl.Tensor[[DECODE_BATCH * DECODE_SEQ], pl.INT32]],
):
    """Map verify rows to physical compact pool rows and bonus rows to padding."""
    read_view = pl.reshape(read_rows, [1, DECODE_BATCH * DECODE_SEQ])
    verify_view = pl.reshape(is_verify, [1, DECODE_BATCH * DECODE_SEQ])
    request_view = pl.reshape(row_to_req, [1, DECODE_BATCH * DECODE_SEQ])
    with pl.spmd((DECODE_BATCH + COMPACT_REQUEST_TILE - 1) // COMPACT_REQUEST_TILE, name_hint="compact_prepare_read_rows"):
        worker = pl.tile.get_block_idx()
        start_request = worker * COMPACT_REQUEST_TILE
        base = start_request * DECODE_SEQ
        reads = pl.tile.full([1, COMPACT_ROW_TILE], pl.INT32, 0)
        verify = pl.tile.full([1, COMPACT_ROW_TILE], pl.INT8, 0)
        requests = pl.tile.full([1, COMPACT_ROW_TILE], pl.INT32, -1)
        for i in pl.range(COMPACT_REQUEST_TILE):
            req = start_request + i
            if req < DECODE_BATCH:
                width = pl.read(active_widths, [req])
                for j in pl.unroll(DECODE_SEQ):
                    row = req * DECODE_SEQ + j
                    lane = i * DECODE_SEQ + j
                    if j < width:
                        pl.tile.write(requests, [0, lane], pl.cast(req, pl.INT32))
                        if j < width - 1:
                            slot = pl.read(proposals, [row, 1])
                            pool_row = pl.read(proposals, [row, 2])
                            step = pool_row - (slot + 1) * DSPARK_QUERY_WIDTH
                            if slot >= 0 and slot < DECODE_BATCH and step >= 0 and step < DSPARK_QUERY_WIDTH:
                                pl.tile.write(reads, [0, lane], pl.cast((slot + 1) * DSPARK_QUERY_WIDTH + step, pl.INT32))
                                pl.tile.write(verify, [0, lane], pl.cast(1, pl.INT8))
        count = pl.min(COMPACT_REQUEST_TILE, DECODE_BATCH - start_request)
        pl.store(pl.set_validshape(reads, 1, count * DECODE_SEQ), [0, base], read_view)
        pl.store(pl.set_validshape(verify, 1, count * DECODE_SEQ), [0, base], verify_view)
        pl.store(pl.set_validshape(requests, 1, count * DECODE_SEQ), [0, base], request_view)
    return read_rows, is_verify, row_to_req


@pl.jit.extern(
    source=SAMPLING_KERNEL_DIR / 'sample_topk.cpp', core_type='aiv',
    include_dirs=SAMPLING_INCLUDES,
)
def sample_topk(
    logits: pl.Tensor,
    values: pl.Out[pl.Tensor],
    ids: pl.Out[pl.Tensor],
):
    return values, ids


@pl.jit.extern(
    source=SAMPLING_KERNEL_DIR / 'sample_remap.cpp', core_type='aiv',
    include_dirs=SAMPLING_INCLUDES,
)
def sample_remap(
    draft_ids: pl.Tensor[[COMPACT_POOL_ROWS, COMPACT_TOPK], pl.INT32],
    draft_lp: pl.Tensor[[COMPACT_POOL_ROWS, COMPACT_TOPK], pl.FP32],
    draft_tokens: pl.Tensor[[COMPACT_POOL_ROWS], pl.INT32],
    read_rows: pl.Tensor[[COMPACT_ROWS], pl.INT32],
    target_ids: pl.Tensor[[COMPACT_ROWS, COMPACT_TOPK], pl.INT32],
    aligned: pl.Out[pl.Tensor[[COMPACT_ROWS, COMPACT_TOPK], pl.FP32]],
    local_ids: pl.Out[pl.Tensor[[COMPACT_ROWS], pl.INT32]],
    identity: pl.Out[pl.Tensor[[COMPACT_ROWS], pl.INT32]],
    outside: pl.Out[pl.Tensor[[COMPACT_ROWS], pl.INT32]],
):
    return aligned, local_ids, identity, outside


@pl.jit.aiv
def fused_sampling_aiv(
    logits: pl.Tensor,
    temperatures: pl.Tensor,
    top_ps: pl.Tensor,
    top_ks: pl.Tensor,
    aligned: pl.Tensor,
    identity: pl.Tensor,
    local_ids: pl.Tensor,
    outside: pl.Tensor,
    seeds: pl.Tensor,
    positions: pl.Tensor,
    is_verify: pl.Tensor,
    p_out: pl.InOut[pl.Tensor],
    q_out: pl.InOut[pl.Tensor],
    logprobs: pl.InOut[pl.Tensor],
    selected: pl.InOut[pl.Tensor],
    accepted: pl.InOut[pl.Tensor],
    selected_draft_lp: pl.InOut[pl.Tensor],
    verify_enabled: pl.constexpr,
    control_stride: pl.constexpr,
):
    block = pl.tile.get_block_idx()
    if verify_enabled:
        rows = COMPACT_ROWS
        slots = COMPACT_SLOTS
        first_row = block * COMPACT_SLOTS
        if COMPACT_ROWS % COMPACT_ROW_WORKERS != 0:
            slots = pl.max(pl.min(COMPACT_SLOTS, COMPACT_ROWS - first_row), 0)
    else:
        rows = pl.tensor.dim(logits, 0)
        workers = pl.min(COMPACT_WORKERS, rows)
        slots = (rows + workers - 1) // workers
        first_row = block * slots
        slots = pl.max(pl.min(slots, rows - first_row), 0)
    lse_state = pl.tile.create([3 * COMPACT_LANES_TILE], pl.FP32, pl.Mem.Vec)
    search_state = pl.tile.create([3 * COMPACT_LANES_TILE], pl.FP32, pl.Mem.Vec)
    if not verify_enabled:
        count_state = pl.tile.create([COMPACT_LANES_TILE], pl.INT32, pl.Mem.Vec)
    quota_state: pl.Tile[[COMPACT_LANES_TILE], pl.INT32, pl.Mem.Vec] = pl.tile.full([COMPACT_LANES_TILE], pl.INT32, 0)
    mask_tile = pl.tile.create([COMPACT_TOPK], pl.INT32, pl.Mem.Vec)
    p_cdf: pl.Tile[[COMPACT_TOPK], pl.UINT32, pl.Mem.Vec] = pl.tile.full([COMPACT_TOPK], pl.UINT32, 0)
    q_cdf: pl.Tile[[COMPACT_TOPK], pl.UINT32, pl.Mem.Vec] = pl.tile.full([COMPACT_TOPK], pl.UINT32, 0)
    for wave in pl.range(slots):
        row = first_row + wave
        request = row // control_stride
        temperature = pl.tensor.read(temperatures, [request])
        top_p = pl.tensor.read(top_ps, [request])
        row_k = pl.cast(COMPACT_TOPK, pl.INT32)
        if not verify_enabled:
            requested_k = pl.tensor.read(top_ks, [request])
            if requested_k > 0 and requested_k < COMPACT_TOPK:
                row_k = requested_k
        inv_temp = pl.cast(1.0, pl.FP32) / temperature
        raw = pl.tile.load(logits, [row, 0], [1, COMPACT_TOPK], target_memory=pl.Mem.Vec)
        raw = pl.reshape(raw, [COMPACT_TOPK])

        with pl.reg_scope():
            lse_mask = pl.reg.full_mask(lanes=COMPACT_LANES_TILE)
            lse_one = pl.reg.active_mask(1, lanes=COMPACT_LANES_TILE)
            lse_max = pl.reg.broadcast(COMPACT_NEG_INF, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
            for a in pl.hardware_loop(COMPACT_TOPK // COMPACT_LANES_TILE):
                lse_values = pl.reg.load(raw, a * COMPACT_LANES_TILE, lanes=COMPACT_LANES_TILE)
                lse_max = pl.reg.maximum(lse_max, lse_values, lse_mask)
            lse_peak = pl.reg.reduce_max(lse_max, lse_mask)
            lse_peak_vec = pl.reg.group_broadcast(lse_peak, lanes=COMPACT_LANES_TILE)
            lse_sum = pl.reg.broadcast(0.0, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
            for b in pl.hardware_loop(COMPACT_TOPK // COMPACT_LANES_TILE):
                lse_input = pl.reg.load(raw, b * COMPACT_LANES_TILE, lanes=COMPACT_LANES_TILE)
                lse_shift = pl.reg.sub(lse_input, lse_peak_vec, lse_mask)
                lse_scaled = pl.reg.muls(lse_shift, inv_temp, lse_mask)
                lse_weight = pl.reg.exp(lse_scaled, lse_mask)
                lse_sum = pl.reg.add(lse_sum, lse_weight, lse_mask)
            lse_total = pl.reg.reduce_sum(lse_sum, lse_mask, reassoc=True)
            lse_total_vec = pl.reg.group_broadcast(lse_total, lanes=COMPACT_LANES_TILE)
            lse_log = pl.reg.log(lse_total_vec, lse_one)
            lse_l0 = pl.reg.neg(lse_log, lse_one)
            lse_l1 = pl.reg.neg(lse_peak_vec, lse_one)
            lse_state = pl.reg.store(lse_state, 0, lse_l0, lse_one)
            lse_state = pl.reg.store(lse_state, COMPACT_LANES_TILE, lse_l1, lse_one)
        lse0 = pl.tile.read(lse_state, [0])
        lse1 = pl.tile.read(lse_state, [COMPACT_LANES_TILE])

        filter_active = True
        if not verify_enabled:
            filter_active = top_p < 1.0 or row_k < COMPACT_TOPK
        if filter_active:
            probs = pl.tile.create([COMPACT_TOPK], dtype=pl.FP32, target_memory=pl.Mem.Vec)
            with pl.reg_scope():
                prob_mask = pl.reg.full_mask(lanes=COMPACT_LANES_TILE)
                prob_inv = pl.reg.broadcast(inv_temp, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
                prob_lse0 = pl.reg.broadcast(lse0, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
                prob_zero = pl.reg.broadcast(0.0, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
                prob_sum = prob_zero
                for c in pl.hardware_loop(COMPACT_TOPK // COMPACT_LANES_TILE):
                    prob_off = c * COMPACT_LANES_TILE
                    prob_input = pl.reg.load(raw, prob_off, lanes=COMPACT_LANES_TILE)
                    prob_shift = pl.reg.adds(prob_input, lse1, prob_mask)
                    prob_norm = pl.reg.mula(prob_lse0, prob_shift, prob_inv, prob_mask)
                    prob_exp = pl.reg.exp(prob_norm, prob_mask)
                    prob_keep = pl.reg.compares(prob_exp, COMPACT_MIN_PROB, prob_mask, predicate='ge')
                    prob_weight = pl.reg.select(prob_keep, prob_exp, prob_zero)
                    probs_write = pl.reg.store(probs, prob_off, prob_weight)
                    prob_sum = pl.reg.add(prob_sum, prob_weight, prob_mask)
                prob_mass = pl.reg.reduce_sum(prob_sum, prob_mask, reassoc=True)
                lse_state = pl.reg.store(lse_state, 2 * COMPACT_LANES_TILE, prob_mass)
            lo = pl.cast(COMPACT_MIN_PROB, pl.FP32)
            hi = pl.cast(1.001, pl.FP32)
            hi_mass = pl.cast(0.0, pl.FP32)
            hi_count = pl.cast(0, pl.INT32)
            target_mass = top_p
            if top_p < COMPACT_MIN_PROB:
                target_mass = pl.cast(COMPACT_MIN_PROB, pl.FP32)
            for step in pl.range(COMPACT_SEARCH_ROUNDS):
                with pl.reg_scope():
                    search_mask = pl.reg.full_mask(lanes=COMPACT_LANES_TILE)
                    search_one = pl.reg.active_mask(1, lanes=COMPACT_LANES_TILE)
                    search_lo = pl.reg.broadcast(lo, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
                    search_hi = pl.reg.broadcast(hi, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
                    search_left = pl.reg.interpret_cast(search_lo, dtype=pl.INT32)
                    search_right = pl.reg.interpret_cast(search_hi, dtype=pl.INT32)
                    search_width = pl.reg.sub(search_right, search_left, search_mask)
                    search_q0_delta = pl.reg.shift_rights(search_width, 2, search_mask)
                    search_q1_delta = pl.reg.shift_rights(search_width, 1, search_mask)
                    search_width3 = pl.reg.adds(search_width, 3, search_mask)
                    search_q2_delta = pl.reg.shift_rights(search_width3, 2, search_mask)
                    search_q0_i = pl.reg.add(search_left, search_q0_delta, search_mask)
                    search_q1_i = pl.reg.add(search_left, search_q1_delta, search_mask)
                    search_q2_i = pl.reg.sub(search_right, search_q2_delta, search_mask)
                    search_q0 = pl.reg.interpret_cast(search_q0_i, dtype=pl.FP32)
                    search_q1 = pl.reg.interpret_cast(search_q1_i, dtype=pl.FP32)
                    search_q2 = pl.reg.interpret_cast(search_q2_i, dtype=pl.FP32)
                    search_zero = pl.reg.broadcast(0.0, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
                    search_sum0 = search_zero
                    search_sum1 = search_zero
                    search_sum2 = search_zero
                    if not verify_enabled:
                        count_zero = pl.reg.broadcast(0, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
                        count_one = pl.reg.broadcast(1, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
                        search_count0 = count_zero
                        search_count1 = count_zero
                        search_count2 = count_zero
                    for d in pl.hardware_loop(COMPACT_TOPK // COMPACT_LANES_TILE):
                        search_p = pl.reg.load(probs, d * COMPACT_LANES_TILE, lanes=COMPACT_LANES_TILE)
                        search_keep0 = pl.reg.compare(search_p, search_q0, search_mask, predicate='ge')
                        search_keep1 = pl.reg.compare(search_p, search_q1, search_mask, predicate='ge')
                        search_keep2 = pl.reg.compare(search_p, search_q2, search_mask, predicate='ge')
                        search_next0 = pl.reg.add(search_sum0, search_p, search_mask)
                        search_next1 = pl.reg.add(search_sum1, search_p, search_mask)
                        search_next2 = pl.reg.add(search_sum2, search_p, search_mask)
                        search_sum0 = pl.reg.select(search_keep0, search_next0, search_sum0)
                        search_sum1 = pl.reg.select(search_keep1, search_next1, search_sum1)
                        search_sum2 = pl.reg.select(search_keep2, search_next2, search_sum2)
                        if not verify_enabled:
                            search_count0 = pl.reg.add(search_count0, pl.reg.select(search_keep0, count_one, count_zero), search_mask)
                            search_count1 = pl.reg.add(search_count1, pl.reg.select(search_keep1, count_one, count_zero), search_mask)
                            search_count2 = pl.reg.add(search_count2, pl.reg.select(search_keep2, count_one, count_zero), search_mask)
                    search_m0 = pl.reg.reduce_sum(search_sum0, search_mask, reassoc=True)
                    search_m1 = pl.reg.reduce_sum(search_sum1, search_mask, reassoc=True)
                    search_m2 = pl.reg.reduce_sum(search_sum2, search_mask, reassoc=True)
                    search_m0 = pl.reg.group_broadcast(search_m0, lanes=COMPACT_LANES_TILE)
                    search_m1 = pl.reg.group_broadcast(search_m1, lanes=COMPACT_LANES_TILE)
                    search_m2 = pl.reg.group_broadcast(search_m2, lanes=COMPACT_LANES_TILE)
                    search_hit0 = pl.reg.compares(search_m0, target_mass, search_mask, predicate='ge')
                    search_hit1 = pl.reg.compares(search_m1, target_mass, search_mask, predicate='ge')
                    search_hit2 = pl.reg.compares(search_m2, target_mass, search_mask, predicate='ge')
                    if not verify_enabled:
                        search_c0 = pl.reg.group_broadcast(pl.reg.reduce_sum(search_count0, search_mask, reassoc=True), lanes=COMPACT_LANES_TILE)
                        search_c1 = pl.reg.group_broadcast(pl.reg.reduce_sum(search_count1, search_mask, reassoc=True), lanes=COMPACT_LANES_TILE)
                        search_c2 = pl.reg.group_broadcast(pl.reg.reduce_sum(search_count2, search_mask, reassoc=True), lanes=COMPACT_LANES_TILE)
                        search_top_p = pl.reg.broadcast(top_p, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
                        search_p_active = pl.reg.compares(search_top_p, 1.0, search_mask, predicate='lt')
                        search_k = pl.reg.broadcast(row_k, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
                        search_k_active = pl.reg.compares(search_k, COMPACT_TOPK, search_mask, predicate='lt')
                        search_hit0 = pl.reg.mask_and(search_hit0, search_p_active)
                        search_hit1 = pl.reg.mask_and(search_hit1, search_p_active)
                        search_hit2 = pl.reg.mask_and(search_hit2, search_p_active)
                        search_hit0 = pl.reg.mask_or(search_hit0, pl.reg.mask_and(search_k_active, pl.reg.compare(search_c0, search_k, search_mask, predicate='ge')))
                        search_hit1 = pl.reg.mask_or(search_hit1, pl.reg.mask_and(search_k_active, pl.reg.compare(search_c1, search_k, search_mask, predicate='ge')))
                        search_hit2 = pl.reg.mask_or(search_hit2, pl.reg.mask_and(search_k_active, pl.reg.compare(search_c2, search_k, search_mask, predicate='ge')))
                    search_new_lo = pl.reg.select(search_hit0, search_q0, search_lo)
                    search_new_lo = pl.reg.select(search_hit1, search_q1, search_new_lo)
                    search_new_lo = pl.reg.select(search_hit2, search_q2, search_new_lo)
                    search_new_hi = pl.reg.select(search_hit0, search_q1, search_q0)
                    search_new_hi = pl.reg.select(search_hit1, search_q2, search_new_hi)
                    search_new_hi = pl.reg.select(search_hit2, search_hi, search_new_hi)
                    search_prev_hi_mass = pl.reg.broadcast(hi_mass, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
                    search_hi_mass = pl.reg.select(search_hit0, search_m1, search_m0)
                    search_hi_mass = pl.reg.select(search_hit1, search_m2, search_hi_mass)
                    search_hi_mass = pl.reg.select(search_hit2, search_prev_hi_mass, search_hi_mass)
                    search_state = pl.reg.store(search_state, 0, search_new_lo, search_one)
                    search_state = pl.reg.store(search_state, COMPACT_LANES_TILE, search_new_hi, search_one)
                    search_state = pl.reg.store(search_state, 2 * COMPACT_LANES_TILE, search_hi_mass, search_one)
                    if not verify_enabled:
                        prev_count = pl.reg.broadcast(hi_count, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
                        next_count = pl.reg.select(search_hit0, search_c1, search_c0)
                        next_count = pl.reg.select(search_hit1, search_c2, next_count)
                        next_count = pl.reg.select(search_hit2, prev_count, next_count)
                        count_state = pl.reg.store(count_state, 0, next_count, search_one)
                lo = pl.tile.read(search_state, [0])
                hi = pl.tile.read(search_state, [COMPACT_LANES_TILE])
                hi_mass = pl.tile.read(search_state, [2 * COMPACT_LANES_TILE])
                if not verify_enabled:
                    hi_count = pl.tile.read(count_state, [0])

            with pl.reg_scope():
                tie_div_one = pl.reg.active_mask(1, lanes=COMPACT_LANES_TILE)
                tie_div_target = pl.reg.broadcast(target_mass, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
                tie_div_mass = pl.reg.broadcast(hi_mass, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
                tie_div_divisor = pl.reg.broadcast(lo, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
                tie_div_need = pl.reg.sub(tie_div_target, tie_div_mass, tie_div_one)
                tie_div_amount = pl.reg.div(tie_div_need, tie_div_divisor, tie_div_one)
                tie_div_bits = pl.reg.interpret_cast(tie_div_amount, dtype=pl.INT32)
                tie_div_prev_bits = pl.reg.adds(tie_div_bits, -1, tie_div_one)
                tie_div_next_bits = pl.reg.adds(tie_div_bits, 1, tie_div_one)
                tie_div_prev = pl.reg.interpret_cast(tie_div_prev_bits, dtype=pl.FP32)
                tie_div_next_amount = pl.reg.interpret_cast(tie_div_next_bits, dtype=pl.FP32)
                tie_div_negative_divisor = pl.reg.neg(tie_div_divisor, tie_div_one)
                tie_div_error = pl.reg.mula(tie_div_need, tie_div_amount, tie_div_negative_divisor, tie_div_one)
                tie_div_prev_error = pl.reg.mula(tie_div_need, tie_div_prev, tie_div_negative_divisor, tie_div_one)
                tie_div_next_error = pl.reg.mula(tie_div_need, tie_div_next_amount, tie_div_negative_divisor, tie_div_one)
                tie_div_error = pl.reg.abs(tie_div_error, tie_div_one)
                tie_div_prev_error = pl.reg.abs(tie_div_prev_error, tie_div_one)
                tie_div_next_error = pl.reg.abs(tie_div_next_error, tie_div_one)
                tie_div_keep = pl.reg.compare(tie_div_error, tie_div_prev_error, tie_div_one, predicate='lt')
                tie_div_nearest = pl.reg.select(tie_div_keep, tie_div_amount, tie_div_prev)
                tie_div_min_error = pl.reg.select(tie_div_keep, tie_div_error, tie_div_prev_error)
                tie_div_choose_next = pl.reg.compare(tie_div_next_error, tie_div_min_error, tie_div_one, predicate='lt')
                tie_div_nearest = pl.reg.select(tie_div_choose_next, tie_div_next_amount, tie_div_nearest)
                tie_div_magnitude = pl.reg.abs(tie_div_amount, tie_div_one)
                tie_div_zero = pl.reg.compares(tie_div_amount, 0.0, tie_div_one, predicate='eq')
                tie_div_nonfinite = pl.reg.compares(tie_div_magnitude, 3.4028234663852886e38, tie_div_one, predicate='gt')
                tie_div_nan = pl.reg.compare(tie_div_amount, tie_div_amount, tie_div_one, predicate='ne')
                tie_div_special = pl.reg.mask_or(tie_div_zero, tie_div_nonfinite)
                tie_div_special = pl.reg.mask_or(tie_div_special, tie_div_nan)
                tie_div_nearest = pl.reg.select(tie_div_special, tie_div_amount, tie_div_nearest)
                tie_div_quota = pl.reg.minimums(tie_div_nearest, 1024.0, tie_div_one)
                tie_div_quota = pl.reg.maximums(tie_div_quota, 0.0, tie_div_one)
                tie_div_quota = pl.reg.convert(tie_div_quota, dtype=pl.INT32, rounding='C', saturate=False)
                quota_state = pl.reg.store(quota_state, 0, tie_div_quota, tie_div_one)
            quota_count = pl.tile.read(quota_state, [0])
            if not verify_enabled:
                if top_p >= 1.0:
                    quota_count = pl.cast(COMPACT_TOPK, pl.INT32)
                if row_k < COMPACT_TOPK:
                    quota_count = pl.cast(pl.min(quota_count, pl.max(row_k - hi_count, 0)), pl.INT32)
            with pl.reg_scope():
                filter_mask = pl.reg.full_mask(lanes=COMPACT_LANES_TILE)
                filter_ones = pl.reg.broadcast(1, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
                filter_zeros = pl.reg.broadcast(0, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
                filter_lane = pl.reg.index_gen(0, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
                filter_last = pl.reg.broadcast(COMPACT_LANES_TILE - 1, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
                filter_carry = filter_zeros
                filter_sum = pl.reg.broadcast(0.0, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
                for e in pl.hardware_loop(COMPACT_TOPK // COMPACT_LANES_TILE):
                    filter_off = e * COMPACT_LANES_TILE
                    filter_prob = pl.reg.load(probs, filter_off, lanes=COMPACT_LANES_TILE)
                    filter_equal = pl.reg.compares(filter_prob, lo, filter_mask, predicate='eq')
                    filter_prefix = pl.reg.select(filter_equal, filter_ones, filter_zeros)
                    # Keep the tie scan in one counted loop to limit VF register pressure.
                    for shift in pl.hardware_loop(6):
                        distance = pl.cast(1, pl.INT32) << pl.cast(shift, pl.INT32)
                        filter_indices = pl.reg.adds(filter_lane, -distance, filter_mask)
                        filter_indices = pl.reg.bitwise_and(filter_indices, filter_last, filter_mask)
                        filter_shuffled = pl.reg.gather_lanes(filter_prefix, filter_indices)
                        filter_valid = pl.reg.compares(filter_lane, distance, filter_mask, predicate='ge')
                        filter_delta = pl.reg.select(filter_valid, filter_shuffled, filter_zeros)
                        filter_prefix = pl.reg.add(filter_prefix, filter_delta, filter_mask)
                    filter_prefix = pl.reg.add(filter_prefix, filter_carry, filter_mask)
                    filter_carry = pl.reg.gather_lanes(filter_prefix, filter_last)
                    filter_high = pl.reg.compares(filter_prob, lo, filter_mask, predicate='gt')
                    filter_quota = pl.reg.compares(filter_prefix, quota_count, filter_mask, predicate='le')
                    filter_tie = pl.reg.mask_and(filter_equal, filter_quota)
                    filter_keep = pl.reg.mask_or(filter_tie, filter_high)
                    filter_bits = pl.reg.select(filter_keep, filter_ones, filter_zeros)
                    filter_mask_write = pl.reg.store(mask_tile, filter_off, filter_bits)
                    filter_next = pl.reg.add(filter_sum, filter_prob, filter_mask)
                    filter_sum = pl.reg.select(filter_keep, filter_next, filter_sum)
                filter_total = pl.reg.reduce_sum(filter_sum, filter_mask, reassoc=True)
                filter_total_vec = pl.reg.group_broadcast(filter_total, lanes=COMPACT_LANES_TILE)
                filter_log = pl.reg.log(filter_total_vec, filter_mask)
                filter_one = pl.reg.active_mask(1, lanes=COMPACT_LANES_TILE)
                lse_state = pl.reg.store(lse_state, 2 * COMPACT_LANES_TILE, filter_log, filter_one)
            log_mass = pl.tile.read(lse_state, [2 * COMPACT_LANES_TILE])
        else:
            mask_tile = pl.tile.full([COMPACT_TOPK], pl.INT32, 1)
            log_mass = pl.cast(0.0, pl.FP32)
        final = raw
        with pl.reg_scope():
            final_mask = pl.reg.full_mask(lanes=COMPACT_LANES_TILE)
            final_inv = pl.reg.broadcast(inv_temp, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
            final_lse0 = pl.reg.broadcast(lse0, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
            final_mass = pl.reg.broadcast(log_mass, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
            final_inf = pl.reg.broadcast(COMPACT_NEG_INF, lanes=COMPACT_LANES_TILE, dtype=pl.FP32)
            for g in pl.hardware_loop(COMPACT_TOPK // COMPACT_LANES_TILE):
                final_off = g * COMPACT_LANES_TILE
                final_input = pl.reg.load(final, final_off, lanes=COMPACT_LANES_TILE)
                final_shift = pl.reg.adds(final_input, lse1, final_mask)
                final_norm = pl.reg.mula(final_lse0, final_shift, final_inv, final_mask)
                final_lp = pl.reg.sub(final_norm, final_mass, final_mask)
                final_saved = pl.reg.load(mask_tile, final_off, lanes=COMPACT_LANES_TILE)
                final_keep = pl.reg.compares(final_saved, 0, final_mask, predicate='gt')
                final_lp = pl.reg.select(final_keep, final_lp, final_inf)
                final_write = pl.reg.store(final, final_off, final_lp)
        final = pl.reshape(final, [1, COMPACT_TOPK])
        logprobs = pl.tile.store(final, [row, 0], logprobs, cache=pl.CachePolicy.NOT_ALLOC_CLEAN)
        verify = False
        draft_row = pl.cast(0, pl.INDEX)
        if verify_enabled:
            verify = pl.tensor.read(is_verify, [row]) != 0
            draft_row = pl.cast(pl.tensor.read(identity, [row]), pl.INDEX)
        target = pl.reshape(final, [COMPACT_TOPK])
        with pl.reg_scope():
            p_mask = pl.reg.full_mask(lanes=COMPACT_LANES_TILE)
            p_lane = pl.reg.index_gen(0, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
            p_last = pl.reg.broadcast(COMPACT_LANES_TILE - 1, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
            p_zero = pl.reg.broadcast(0, lanes=COMPACT_LANES_TILE, dtype=pl.UINT32)
            p_carry = p_zero
            for p_i in pl.hardware_loop(COMPACT_TOPK // COMPACT_LANES_TILE):
                p_offset = p_i * COMPACT_LANES_TILE
                p_value = pl.reg.load(target, p_offset, lanes=COMPACT_LANES_TILE)
                p_prob = pl.reg.exp(p_value, p_mask)
                p_scaled = pl.reg.muls(p_prob, COMPACT_SCALE, p_mask)
                p_fixed = pl.reg.convert(p_scaled, dtype=pl.INT32, rounding='Z', saturate=True)
                p_prefix = pl.reg.interpret_cast(p_fixed, dtype=pl.UINT32)
                for p_s in pl.unroll(6):
                    p_distance = pl.cast(1 << p_s, pl.INT32)
                    p_idx = pl.reg.adds(p_lane, -p_distance, p_mask)
                    p_idx = pl.reg.bitwise_and(p_idx, p_last, p_mask)
                    p_shifted = pl.reg.gather_lanes(p_prefix, p_idx)
                    p_valid = pl.reg.compares(p_lane, p_distance, p_mask, predicate='ge')
                    p_delta = pl.reg.select(p_valid, p_shifted, p_zero)
                    p_prefix = pl.reg.add(p_prefix, p_delta, p_mask)
                p_prefix = pl.reg.add(p_prefix, p_carry, p_mask)
                p_carry = pl.reg.gather_lanes(p_prefix, p_last)
                p_write = pl.reg.store(p_cdf, p_offset, p_prefix)
        if verify:
            draft = pl.tile.load(aligned, [draft_row, 0], [1, COMPACT_TOPK], target_memory=pl.Mem.Vec)
            draft = pl.reshape(draft, [COMPACT_TOPK])
            with pl.reg_scope():
                q_mask = pl.reg.full_mask(lanes=COMPACT_LANES_TILE)
                q_lane = pl.reg.index_gen(0, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
                q_last = pl.reg.broadcast(COMPACT_LANES_TILE - 1, lanes=COMPACT_LANES_TILE, dtype=pl.INT32)
                q_zero = pl.reg.broadcast(0, lanes=COMPACT_LANES_TILE, dtype=pl.UINT32)
                q_carry = q_zero
                for q_i in pl.hardware_loop(COMPACT_TOPK // COMPACT_LANES_TILE):
                    q_offset = q_i * COMPACT_LANES_TILE
                    q_value = pl.reg.load(draft, q_offset, lanes=COMPACT_LANES_TILE)
                    q_prob = pl.reg.exp(q_value, q_mask)
                    q_scaled = pl.reg.muls(q_prob, COMPACT_SCALE, q_mask)
                    q_fixed = pl.reg.convert(q_scaled, dtype=pl.INT32, rounding='Z', saturate=True)
                    q_prefix = pl.reg.interpret_cast(q_fixed, dtype=pl.UINT32)
                    for q_s in pl.unroll(6):
                        q_distance = pl.cast(1 << q_s, pl.INT32)
                        q_idx = pl.reg.adds(q_lane, -q_distance, q_mask)
                        q_idx = pl.reg.bitwise_and(q_idx, q_last, q_mask)
                        q_shifted = pl.reg.gather_lanes(q_prefix, q_idx)
                        q_valid = pl.reg.compares(q_lane, q_distance, q_mask, predicate='ge')
                        q_delta = pl.reg.select(q_valid, q_shifted, q_zero)
                        q_prefix = pl.reg.add(q_prefix, q_delta, q_mask)
                    q_prefix = pl.reg.add(q_prefix, q_carry, q_mask)
                    q_carry = pl.reg.gather_lanes(q_prefix, q_last)
                    q_write = pl.reg.store(q_cdf, q_offset, q_prefix)
        p_bits = pl.reshape(pl.reinterpret_view(p_cdf, pl.INT32), [1, COMPACT_TOPK])
        p_out = pl.tile.store(p_bits, [row, 0], p_out)
        if verify:
            q_bits = pl.reshape(pl.reinterpret_view(q_cdf, pl.INT32), [1, COMPACT_TOPK])
            q_out = pl.tile.store(q_bits, [row, 0], q_out)
    pl.system.barrier(pipe=pl.PipeType.ALL)
    with pl.simt_scope(dims=(1, 1, 1)):
        for slot in pl.range(slots):
            row = first_row + slot
            row_verify = False
            sample_draft_row = pl.cast(0, pl.INT32)
            if verify_enabled:
                row_verify = pl.simt.load(is_verify, (row,), l1cache="uncache") != 0
                sample_draft_row = pl.simt.load(identity, (row,), l1cache="uncache")
            seed_bits = pl.simt.load(seeds, (row // control_stride,), l1cache="uncache")
            seed = pl.simt.bitcast(seed_bits, pl.UINT64)
            position = pl.simt.load(positions, (row,), l1cache="uncache")
            sequence = pl.cast(position, pl.UINT64) * 3
            resid = pl.cast(-1, pl.INT32)
            if verify_enabled:
                resid = pl.simt.load(local_ids, (sample_draft_row,), l1cache="uncache")
                draft_lp = pl.const(COMPACT_NEG_INF, pl.FP32)
                if resid >= 0:
                    draft_lp = pl.simt.load(aligned, (sample_draft_row, resid), l1cache="uncache")
                pl.simt.store(selected_draft_lp, (row,), draft_lp, l1cache="uncache")
            accept = True
            sample_id = pl.cast(-1, pl.INT32)
            total = pl.simt.bitcast(pl.simt.load(p_out, (row, COMPACT_TOPK - 1), l1cache="uncache"), pl.UINT32)
            if row_verify:
                zp = pl.cast(total, pl.INT64)
                outside_bits = pl.simt.load(outside, (row,), l1cache="uncache")
                outside_mass = pl.cast(pl.simt.bitcast(outside_bits, pl.UINT32), pl.INT64)
                q_total = pl.simt.bitcast(pl.simt.load(q_out, (row, COMPACT_TOPK - 1), l1cache="uncache"), pl.UINT32)
                zq = pl.cast(q_total, pl.INT64) + outside_mass
                px = pl.const(0, pl.INT64)
                qx = zp * outside_mass
                pp = pl.const(0, pl.INT64)
                qp = pl.const(0, pl.INT64)
                qx_end = pl.const(0, pl.INT64)
                if resid >= 0:
                    if resid > 0:
                        pp = pl.cast(pl.simt.bitcast(pl.simt.load(p_out, (row, resid - 1), l1cache="uncache"), pl.UINT32), pl.INT64)
                        qp = pl.cast(pl.simt.bitcast(pl.simt.load(q_out, (row, resid - 1), l1cache="uncache"), pl.UINT32), pl.INT64)
                    px_end = pl.cast(pl.simt.bitcast(pl.simt.load(p_out, (row, resid), l1cache="uncache"), pl.UINT32), pl.INT64)
                    qx_end = pl.cast(pl.simt.bitcast(pl.simt.load(q_out, (row, resid), l1cache="uncache"), pl.UINT32), pl.INT64)
                    px = zq * (px_end - pp)
                    qx = zp * (qx_end - qp)
                random_value = pl.const(0, pl.INT64)
                if px < qx:
                    r64_sequence = sequence + pl.const(2, pl.UINT64)
                    r64_limit = pl.cast(qx, pl.UINT64)
                    r64_cutoff = (~pl.const(0, pl.UINT64)) // r64_limit * r64_limit
                    r64_sample = r64_cutoff
                    r64_counter = pl.const(0, pl.UINT64)
                    while r64_sample >= r64_cutoff:
                        r64_key0 = pl.cast(seed, pl.UINT32)
                        r64_key1 = pl.cast(seed >> 32, pl.UINT32)
                        r64_c0 = pl.cast(r64_counter, pl.UINT32)
                        r64_c1 = pl.cast(r64_counter >> 32, pl.UINT32)
                        r64_c2 = pl.cast(r64_sequence, pl.UINT32)
                        r64_c3 = pl.cast(r64_sequence >> 32, pl.UINT32)
                        for r64_round in pl.unroll(10):
                            r64_m0 = pl.cast(r64_c0, pl.UINT64) * pl.const(0xD2511F53, pl.UINT64)
                            r64_m1 = pl.cast(r64_c2, pl.UINT64) * pl.const(0xCD9E8D57, pl.UINT64)
                            r64_c0 = pl.cast(r64_m1 >> 32, pl.UINT32) ^ r64_c1 ^ r64_key0
                            r64_c1 = pl.cast(r64_m1, pl.UINT32)
                            r64_c2 = pl.cast(r64_m0 >> 32, pl.UINT32) ^ r64_c3 ^ r64_key1
                            r64_c3 = pl.cast(r64_m0, pl.UINT32)
                            if r64_round < 9:
                                r64_key0 = r64_key0 + pl.const(0x9E3779B9, pl.UINT32)
                                r64_key1 = r64_key1 + pl.const(0xBB67AE85, pl.UINT32)
                        r64_sample = (pl.cast(r64_c0, pl.UINT64) << 32) | pl.cast(r64_c1, pl.UINT64)
                        if r64_sample >= r64_cutoff:
                            r64_sample = (pl.cast(r64_c2, pl.UINT64) << 32) | pl.cast(r64_c3, pl.UINT64)
                        r64_counter = r64_counter + pl.const(1, pl.UINT64)
                    random_u64 = r64_sample % r64_limit
                    random_value = pl.cast(random_u64, pl.INT64)
                if random_value < px:
                    sample_id = resid
                else:
                    h = random_value
                    group_lo = pl.cast(0, pl.INT32)
                    group_hi = pl.cast(COMPACT_TOPK, pl.INT32)
                    if resid >= 0:
                        h = zq * pp - (zp * qx_end - random_value)
                        group_lo = pl.cast(-1, pl.INT32)
                        for level in pl.unroll(10):
                            if group_lo < 0:
                                width = pl.cast(1 << level, pl.INT32)
                                twice_width = pl.cast(2 * width, pl.INT32)
                                left = pl.cast(resid // twice_width * twice_width, pl.INT32)
                                if resid & width == 0:
                                    endpoint_hi_bound = left + twice_width
                                    endpoint_hi = pl.const(0, pl.INT64)
                                    if endpoint_hi_bound > 0:
                                        endpoint_hi_p = pl.simt.bitcast(pl.simt.load(p_out, (row, endpoint_hi_bound - 1), l1cache="uncache"), pl.UINT32)
                                        endpoint_hi_q = pl.simt.bitcast(pl.simt.load(q_out, (row, endpoint_hi_bound - 1), l1cache="uncache"), pl.UINT32)
                                        endpoint_hi = zq * pl.cast(endpoint_hi_p, pl.INT64) - zp * pl.cast(endpoint_hi_q, pl.INT64)
                                    if endpoint_hi > h:
                                        group_lo = left + width
                                        group_hi = left + twice_width
                                else:
                                    endpoint_lo_bound = left
                                    endpoint_lo = pl.const(0, pl.INT64)
                                    if endpoint_lo_bound > 0:
                                        endpoint_lo_p = pl.simt.bitcast(pl.simt.load(p_out, (row, endpoint_lo_bound - 1), l1cache="uncache"), pl.UINT32)
                                        endpoint_lo_q = pl.simt.bitcast(pl.simt.load(q_out, (row, endpoint_lo_bound - 1), l1cache="uncache"), pl.UINT32)
                                        endpoint_lo = zq * pl.cast(endpoint_lo_p, pl.INT64) - zp * pl.cast(endpoint_lo_q, pl.INT64)
                                    if endpoint_lo <= h:
                                        group_lo = left
                                        group_hi = left + width
                    while group_hi - group_lo > 1:
                        mid = pl.cast((group_lo + group_hi) // 2, pl.INT32)
                        mid_height_bound = mid
                        mid_height = pl.const(0, pl.INT64)
                        if mid_height_bound > 0:
                            mid_height_p = pl.simt.bitcast(pl.simt.load(p_out, (row, mid_height_bound - 1), l1cache="uncache"), pl.UINT32)
                            mid_height_q = pl.simt.bitcast(pl.simt.load(q_out, (row, mid_height_bound - 1), l1cache="uncache"), pl.UINT32)
                            mid_height = zq * pl.cast(mid_height_p, pl.INT64) - zp * pl.cast(mid_height_q, pl.INT64)
                        if mid_height > h:
                            group_hi = mid
                        else:
                            group_lo = mid
                    sample_id = group_lo
                    accept = False
            else:
                r32_sequence = sequence
                r32_limit = total
                r32_cutoff = (~pl.const(0, pl.UINT32)) // r32_limit * r32_limit
                r32_sample = r32_cutoff
                r32_counter = pl.const(0, pl.UINT64)
                while r32_sample >= r32_cutoff:
                    r32_key0 = pl.cast(seed, pl.UINT32)
                    r32_key1 = pl.cast(seed >> 32, pl.UINT32)
                    r32_c0 = pl.cast(r32_counter, pl.UINT32)
                    r32_c1 = pl.cast(r32_counter >> 32, pl.UINT32)
                    r32_c2 = pl.cast(r32_sequence, pl.UINT32)
                    r32_c3 = pl.cast(r32_sequence >> 32, pl.UINT32)
                    for r32_round in pl.unroll(10):
                        r32_m0 = pl.cast(r32_c0, pl.UINT64) * pl.const(0xD2511F53, pl.UINT64)
                        r32_m1 = pl.cast(r32_c2, pl.UINT64) * pl.const(0xCD9E8D57, pl.UINT64)
                        r32_c0 = pl.cast(r32_m1 >> 32, pl.UINT32) ^ r32_c1 ^ r32_key0
                        r32_c1 = pl.cast(r32_m1, pl.UINT32)
                        r32_c2 = pl.cast(r32_m0 >> 32, pl.UINT32) ^ r32_c3 ^ r32_key1
                        r32_c3 = pl.cast(r32_m0, pl.UINT32)
                        if r32_round < 9:
                            r32_key0 = r32_key0 + pl.const(0x9E3779B9, pl.UINT32)
                            r32_key1 = r32_key1 + pl.const(0xBB67AE85, pl.UINT32)
                    r32_sample = r32_c0
                    if r32_sample >= r32_cutoff:
                        r32_sample = r32_c1
                    if r32_sample >= r32_cutoff:
                        r32_sample = r32_c2
                    if r32_sample >= r32_cutoff:
                        r32_sample = r32_c3
                    r32_counter = r32_counter + pl.const(1, pl.UINT64)
                target_u32 = r32_sample % r32_limit
                fresh_lo = pl.const(0, pl.INT32)
                fresh_hi = pl.const(COMPACT_TOPK, pl.INT32)
                for fresh_step in pl.range(11):
                    if fresh_lo < fresh_hi:
                        fresh_mid = (fresh_lo + fresh_hi) // 2
                        fresh_value = pl.simt.bitcast(pl.simt.load(p_out, (row, fresh_mid), l1cache="uncache"), pl.UINT32)
                        if fresh_value <= target_u32:
                            fresh_lo = pl.cast(fresh_mid + 1, pl.INT32)
                        else:
                            fresh_hi = pl.cast(fresh_mid, pl.INT32)
                sample_id = fresh_lo
            pl.simt.store(selected, (row,), sample_id, l1cache="uncache")
            if verify_enabled:
                pl.simt.store(accepted, (row,), pl.cast(accept, pl.INT8), l1cache="uncache")
        # Fence SIMT GM stores and drain all pipes before kernel exit
        # (see hw-native-sys/pypto#3815).
        pl.simt.threadfence()
    pl.system.barrier(pipe=pl.PipeType.ALL)
    return p_out, q_out, logprobs, selected, accepted, selected_draft_lp


@pl.jit.aiv
def lookup_aiv(
    indices: pl.Tensor,
    selected: pl.Tensor,
    tokens: pl.InOut[pl.Tensor],
    packed_output: pl.constexpr,
):
    block = pl.tile.get_block_idx()
    rows = pl.tensor.dim(indices, 0)
    with pl.simt_scope(dims=(COMPACT_LOOKUP_THREADS, 1, 1)):
        thread = pl.simt.thread_idx(pl.simt.Axis.X)
        row = block * COMPACT_LOOKUP_THREADS + thread
        if packed_output:
            live_row = row < rows
        else:
            live_row = row < COMPACT_ROWS
        if live_row:
            candidate = pl.simt.load(selected, (row,), l1cache="uncache")
            token = pl.cast(-1, pl.INT32)
            if candidate >= 0 and candidate < COMPACT_TOPK:
                token = pl.simt.load(indices, (row, candidate), l1cache="uncache")
            if packed_output:
                pl.simt.store(tokens, (row, 0), token, l1cache="uncache")
                for col in pl.unroll(SAMPLED_IDS_PAD - 1):
                    pl.simt.store(tokens, (row, col + 1), pl.cast(0, pl.INT32), l1cache="uncache")
            else:
                pl.simt.store(tokens, (row,), token, l1cache="uncache")
        # Pure-SIMT AIV kernels omit ptoas_auto_sync_tail(PIPE_ALL); drain SIMT
        # GM stores before exit so downstream tasks do not read stale heap data
        # (see hw-native-sys/pypto#3815).
        pl.simt.threadfence()
    pl.system.barrier(pipe=pl.PipeType.ALL)
    return tokens


@pl.jit.inline(auto_scope=False)
def sample(
    logits: pl.Tensor,
    temperatures: pl.Tensor,
    top_ks: pl.Tensor,
    top_ps: pl.Tensor,
    seeds: pl.Tensor,
    positions: pl.Tensor,
    sampled_ids: pl.Tensor,
):
    """Sample fresh tokens using the shared compact sampling kernels."""
    rows = pl.tensor.dim(logits, 0)
    values = pl.create_tensor([rows, COMPACT_TOPK], dtype=pl.FP32)
    indices = pl.create_tensor([rows, COMPACT_TOPK], dtype=pl.INT32)
    with pl.spmd(pl.min(rows, pl.system.available_aiv_count()), name_hint="sample_topk"):
        values, indices = sample_topk(logits, values, indices)
    p_cdf = pl.create_tensor([rows, COMPACT_TOPK], dtype=pl.INT32)
    q_cdf = pl.create_tensor([1, COMPACT_TOPK], dtype=pl.INT32)
    logprobs = pl.create_tensor([rows, COMPACT_TOPK], dtype=pl.FP32)
    selected = pl.create_tensor([rows], dtype=pl.INT32)
    accepted = pl.create_tensor([1], dtype=pl.INT8)
    no_verify = pl.create_tensor([1], dtype=pl.INT8)
    selected_draft_lp = pl.create_tensor([1], dtype=pl.FP32)
    with pl.spmd(pl.min(rows, COMPACT_WORKERS), name_hint="fused_sampling"):
        p_cdf, q_cdf, logprobs, selected, accepted, selected_draft_lp = fused_sampling_aiv(
            values, temperatures, top_ps, top_ks, values, positions, positions, positions,
            seeds, positions, no_verify, p_cdf, q_cdf, logprobs, selected, accepted, selected_draft_lp, False, 1,
        )
    with pl.spmd((rows + COMPACT_LOOKUP_THREADS - 1) // COMPACT_LOOKUP_THREADS, name_hint="sample_lookup"):
        sampled_ids = lookup_aiv(indices, selected, sampled_ids, True)
    return sampled_ids


@pl.jit.inline(auto_scope=False)
def dspark_rejection_sample(
    logits: pl.Tensor[[COMPACT_ROWS, VOCAB], pl.FP32],
    proposals: pl.Tensor,
    active_widths: pl.Tensor[[DECODE_BATCH], pl.INT32],
    temperatures: pl.Tensor[[DECODE_BATCH], pl.FP32],
    top_ps: pl.Tensor[[DECODE_BATCH], pl.FP32],
    seeds: pl.Tensor[[DECODE_BATCH], pl.INT64],
    positions: pl.Tensor[[COMPACT_ROWS], pl.INT32],
    token_pool: pl.Tensor[[COMPACT_POOL_ROWS], pl.INT32],
    index_pool: pl.Tensor[[COMPACT_POOL_ROWS, COMPACT_TOPK], pl.INT32],
    prob_pool: pl.Tensor[[COMPACT_POOL_ROWS, COMPACT_TOPK], pl.FP32],
    sampled_ids: pl.Out[pl.Tensor[[COMPACT_ROWS, SAMPLED_IDS_PAD], pl.INT32]],
    submitted_rows: pl.Scalar[pl.INDEX],
):
    """Produce raw target decisions; decode_accept owns prefix and cache commit."""
    read_rows = pl.create_tensor([COMPACT_ROWS], dtype=pl.INT32)
    is_verify = pl.create_tensor([COMPACT_ROWS], dtype=pl.INT8)
    row_to_req = pl.create_tensor([COMPACT_ROWS], dtype=pl.INT32)
    prepare_read_rows(proposals, active_widths, read_rows, is_verify, row_to_req)
    candidate = pl.create_tensor([COMPACT_ROWS], dtype=pl.INT32)
    accepted = pl.create_tensor([COMPACT_ROWS], dtype=pl.INT8)
    logprobs = pl.create_tensor([COMPACT_ROWS, COMPACT_TOPK], dtype=pl.FP32)
    selected = pl.create_tensor([COMPACT_ROWS], dtype=pl.INT32)
    selected_draft_lp = pl.create_tensor([COMPACT_ROWS], dtype=pl.FP32)
    topk_values = pl.create_tensor([COMPACT_ROWS, COMPACT_TOPK], dtype=pl.FP32)
    target_ids = pl.create_tensor([COMPACT_ROWS, COMPACT_TOPK], dtype=pl.INT32)
    aligned = pl.create_tensor([COMPACT_ROWS, COMPACT_TOPK], dtype=pl.FP32)
    local = pl.create_tensor([COMPACT_ROWS], dtype=pl.INT32)
    identity = pl.create_tensor([COMPACT_ROWS], dtype=pl.INT32)
    outside = pl.create_tensor([COMPACT_ROWS], dtype=pl.INT32)
    # The external kernel iterates over the row extent of its first output.
    # Restrict that extent as well as the worker count to the local prefix.
    if submitted_rows > 0:
        with pl.spmd(pl.min(submitted_rows, pl.system.available_aiv_count()), name_hint="sample_topk"):
            sample_topk(logits[:submitted_rows, :], topk_values[:submitted_rows, :], target_ids[:submitted_rows, :])
    # Remap and rejection sampling still consume fixed-size compact buffers.
    if submitted_rows < COMPACT_ROWS:
        tail_rows = COMPACT_ROWS - submitted_rows
        with pl.spmd(pl.min(tail_rows, pl.system.available_aiv_count()), name_hint="clear_inactive_topk"):
            first = submitted_rows + pl.tile.get_block_idx()
            for row in pl.range(first, COMPACT_ROWS, pl.tile.get_block_num()):
                no_value = pl.tile.full([1, COMPACT_TOPK], pl.FP32, 0.0)
                no_id = pl.tile.full([1, COMPACT_TOPK], pl.INT32, 0)
                topk_values = pl.store(no_value, [row, 0], topk_values)
                target_ids = pl.store(no_id, [row, 0], target_ids)
    with pl.spmd(COMPACT_WORKERS, name_hint="sample_remap"):
        aligned, local, identity, outside = sample_remap(index_pool, prob_pool, token_pool, read_rows,
                                                        target_ids, aligned, local, identity, outside)
    p_cdf = pl.create_tensor([COMPACT_ROWS, COMPACT_TOPK], dtype=pl.INT32)
    q_cdf = pl.create_tensor([COMPACT_ROWS, COMPACT_TOPK], dtype=pl.INT32)
    with pl.spmd(COMPACT_ROW_WORKERS, name_hint="fused_sampling"):
        p_cdf, q_cdf, logprobs, selected, accepted, selected_draft_lp = fused_sampling_aiv(
            topk_values, temperatures, top_ps, local, aligned, identity, local, outside,
            seeds, positions, is_verify, p_cdf, q_cdf, logprobs, selected, accepted, selected_draft_lp, True, DECODE_SEQ,
        )
    with pl.spmd(COMPACT_WORKERS, name_hint="sample_lookup"):
        candidate = lookup_aiv(target_ids, selected, candidate, False)
    with pl.spmd(pl.min(64, COMPACT_ROWS), name_hint="compact_pack_decisions"):
        worker = pl.tile.get_block_idx()
        for row in pl.range(worker, COMPACT_ROWS, 64):
            out = pl.tile.full([1, SAMPLED_IDS_PAD], pl.INT32, 0)
            request = pl.read(row_to_req, [row])
            if request >= 0:
                pl.tile.write(out, [0, 0], pl.read(candidate, [row]))
                if pl.read(is_verify, [row]) != 0:
                    decision = pl.cast(-1, pl.INT32)
                    if pl.read(accepted, [row]) != 0:
                        decision = pl.cast(1, pl.INT32)
                    pl.tile.write(out, [0, 1], decision)
            pl.store(out, [row, 0], sampled_ids)
    return sampled_ids


@pl.jit.inline(auto_scope=False)
def pad_logits(
    logits: pl.Tensor,
    start_row: pl.Scalar[pl.INDEX],
    end_row: pl.Scalar[pl.INDEX],
    *,
    ordered: pl.constexpr = True,
):
    """Initialize padded rows [start_row, end_row) of an FP32 logit buffer."""
    workers = pl.min(64, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="compact_pad_logits"):
        worker = pl.tile.get_block_idx()
        # Touch an untouched live tile via MTE2/MTE3 so the graph builder
        # orders overlapping padding writes after the upstream LM head gather.
        if ordered and worker == 0 and start_row > 0:
            anchor = pl.load(logits, [0, 0], [1, 16])
            logits = pl.store(anchor, [0, 0], logits)
        row_count = pl.max(0, end_row - start_row)
        tiles_per_row = (VOCAB + 4095) // 4096
        total_tiles = row_count * tiles_per_row
        zeros = pl.tile.full([1, 4096], pl.FP32, 0.0)
        for work in pl.range(worker, total_tiles, workers):
            row = start_row + work // tiles_per_row
            col = (work % tiles_per_row) * 4096
            count = pl.min(4096, VOCAB - col)
            logits = pl.store(pl.set_validshape(zeros, 1, count), [row, col], logits)
        pl.system.barrier(pipe=pl.PipeType.ALL)
    return logits


def build_tensor_specs(temperature=None, top_k=None, top_p=None, *, dspark_fixture=False):
    import torch

    from golden import TensorSpec

    rng_fixture = (
        SAMPLE_ROWS >= 16 and not dspark_fixture
        and temperature is None and top_k is None and top_p is None
    )

    def init_logits():
        generator = torch.Generator().manual_seed(20260821)
        logits = torch.randn(SAMPLE_ROWS, VOCAB, generator=generator, dtype=torch.float32)
        logits[0, 7] = 20.0
        if SAMPLE_ROWS > 2:
            logits[2].zero_()
        if SAMPLE_ROWS > 3:
            logits[3].fill_(-1.0)
            logits[3, [17, 60000, VOCAB - 1]] = 1.0
        if SAMPLE_ROWS > 4:
            logits[4, 42] = 20.0
        if SAMPLE_ROWS > 5:
            logits[5, 0:1200] = 10.0
        if SAMPLE_ROWS > 6:
            logits[6] = torch.linspace(-1e-10, 1e-10, VOCAB)
            logits[6, 0] = 1.0
        if rng_fixture:
            logits[8:16].fill_(-100.0)
            logits[8:16, 17] = 0.0
            logits[8:16, 60000] = 1.0986122886681098
        return logits

    def repeat_rows(values, dtype):
        repeats = (SAMPLE_ROWS + len(values) - 1) // len(values)
        return torch.tensor(values, dtype=dtype).repeat(repeats)[:SAMPLE_ROWS]

    temperatures = temperature
    top_ks = top_k
    top_ps = top_p
    seeds = repeat_rows([1, 7, 19, 1234, 42, 99, 2026, 65537], torch.int64)
    positions = repeat_rows([0, 1, 17, 1024, 4, 55, 4096, 32767], torch.int32)
    if temperatures is None:
        temperatures = repeat_rows([0.0, 0.3, 0.7, 1.0, 0.0, 0.5, 1.3, 2.0], torch.float32)
    if top_ks is None:
        top_ks = repeat_rows([VOCAB, 1, 8, 32, 128, 1000, 4096, VOCAB], torch.int32)
    if top_ps is None:
        top_ps = repeat_rows([1.0, 0.9, 0.95, 0.5, 1.0, 0.99, 0.8, 0.999], torch.float32)
    if dspark_fixture:
        batch = SAMPLE_ROWS // DECODE_SEQ
        seeds = torch.arange(batch, dtype=torch.int64).repeat_interleave(DECODE_SEQ)
        temperatures = torch.where(seeds % 2 == 0, 0.7, 0.0)
        positions = torch.arange(DECODE_SEQ, dtype=torch.int32).repeat(batch)
        top_ks = -1
        top_ps = 1.0

    temperatures = torch.as_tensor(temperatures, dtype=torch.float32).expand(SAMPLE_ROWS).clone()
    top_ks = torch.as_tensor(top_ks, dtype=torch.int32).expand(SAMPLE_ROWS).clone()
    top_ps = torch.as_tensor(top_ps, dtype=torch.float32).expand(SAMPLE_ROWS).clone()
    if rng_fixture:
        # Keep the candidate order constant while varying the seed,
        # position, and probability of the two nonzero fixed-point masses.
        seeds[8:16] = torch.tensor([2, 3, 1, 2, 1, 9, 2, 5], dtype=torch.int64)
        temperatures[8:16] = torch.tensor([2.0, 1.0, 2.0, 1.0, 2.0, 0.5, 1.0, 2.0])
        top_ks[8:16] = -1
        top_ps[8:16] = 1.0
    low_temperature = temperatures < SAMPLING_EPS
    temperatures[low_temperature] = SAMPLING_EPS
    top_ks[low_temperature] = -1
    top_ps[low_temperature] = 1.0

    return [
        TensorSpec("logits", [SAMPLE_ROWS, VOCAB], torch.float32, init_value=init_logits),
        TensorSpec("temperatures", [SAMPLE_ROWS], torch.float32, init_value=temperatures),
        TensorSpec("top_ks", [SAMPLE_ROWS], torch.int32, init_value=top_ks),
        TensorSpec("top_ps", [SAMPLE_ROWS], torch.float32, init_value=top_ps),
        TensorSpec("seeds", [SAMPLE_ROWS], torch.int64, init_value=seeds),
        TensorSpec("positions", [SAMPLE_ROWS], torch.int32, init_value=positions),
        TensorSpec("sampled_ids", [SAMPLE_ROWS, SAMPLED_IDS_PAD], torch.int32),
    ]


def validate_sample(tensors):
    """Check fresh samples against the compact top-p/top-k support."""
    import torch

    logits = tensors["logits"]
    sampled = tensors["sampled_ids"]
    if bool(sampled[:, 1:].any()):
        raise ValueError("Fresh sampling must zero the decision padding")
    for row in range(logits.shape[0]):
        token = int(sampled[row, 0])
        temperature = float(tensors["temperatures"][row])
        top_k = int(tensors["top_ks"][row])
        top_p = float(tensors["top_ps"][row])
        if token < 0 or token >= VOCAB:
            raise ValueError(f"Invalid sampled token {token} at row {row}")
        candidates = torch.topk(logits[row], COMPACT_TOPK, sorted=True).values
        probabilities = torch.softmax((candidates - candidates[0]) / temperature, dim=0)
        p_limit = int((probabilities.cumsum(0) - probabilities <= top_p).sum())
        k_limit = min(top_k, COMPACT_TOPK) if top_k > 0 else COMPACT_TOPK
        limit = max(1, min(k_limit, p_limit))
        if logits[row, token] < candidates[limit - 1]:
            raise ValueError(f"Sampled token {token} outside top-p/top-k support at row {row}")
    print("[SAMPLE] Fresh sampling support passed.", flush=True)


def validate_seeded_sample(tensors):
    """Check Philox decisions on identical logits with two nonzero masses."""
    import torch

    def philox_first_word(seed, position):
        mask = (1 << 32) - 1
        sequence = (position * 3) & ((1 << 64) - 1)
        counter = (0, 0, sequence & mask, sequence >> 32)
        key = (seed & mask, (seed >> 32) & mask)
        for _ in range(10):
            a, b, c, d = counter
            m0 = a * 0xD2511F53
            m1 = c * 0xCD9E8D57
            counter = (m1 >> 32 ^ b ^ key[0], m1 & mask,
                       m0 >> 32 ^ d ^ key[1], m0 & mask)
            key = ((key[0] + 0x9E3779B9) & mask, (key[1] + 0xBB67AE85) & mask)
        return counter[0]

    candidates = torch.tensor([17, 60000])
    expected = [[], []]
    for row in range(8, 16):
        logits = tensors["logits"][row, candidates].double()
        temperature = float(tensors["temperatures"][row])
        probability = torch.softmax(logits / temperature, dim=0)
        word = philox_first_word(int(tensors["seeds"][row]), int(tensors["positions"][row]))
        # Fixture words lie below the quantized CDF total and away from
        # the two-candidate probability boundary.
        draw = word / COMPACT_SCALE
        for order in range(2):
            first = order
            second = 1 - order
            expected[order].append(int(candidates[first if draw < probability[first] else second]))
    actual = tensors["sampled_ids"][8:16, 0].tolist()
    # Equal input rows have the same native TopK order, which need not be
    # sorted. Accept either consistent candidate ordering.
    if actual not in expected:
        raise ValueError(f"Seeded fresh sampling mismatch: got {actual}, expected one of {expected}")
    print("[SAMPLE] Seeded stochastic decisions passed.", flush=True)


@pl.jit(auto_scope=False)
def sample_test(
    logits: pl.Tensor[[SAMPLE_ROWS, VOCAB], pl.FP32],
    temperatures: pl.Tensor[[SAMPLE_ROWS], pl.FP32],
    top_ks: pl.Tensor[[SAMPLE_ROWS], pl.INT32],
    top_ps: pl.Tensor[[SAMPLE_ROWS], pl.FP32],
    seeds: pl.Tensor[[SAMPLE_ROWS], pl.INT64],
    positions: pl.Tensor[[SAMPLE_ROWS], pl.INT32],
    sampled_ids: pl.Out[pl.Tensor[[SAMPLE_ROWS, SAMPLED_IDS_PAD], pl.INT32]],
):
    return sample(logits, temperatures, top_ks, top_ps, seeds, positions, sampled_ids)


@pl.jit(auto_scope=False)
def rejection_sample_test(
    logits: pl.Tensor[[COMPACT_ROWS, VOCAB], pl.FP32],
    proposals: pl.Tensor[[COMPACT_ROWS, SAMPLED_IDS_PAD], pl.INT32],
    active_widths: pl.Tensor[[DECODE_BATCH], pl.INT32],
    temperatures: pl.Tensor[[DECODE_BATCH], pl.FP32],
    top_ps: pl.Tensor[[DECODE_BATCH], pl.FP32],
    seeds: pl.Tensor[[DECODE_BATCH], pl.INT64],
    positions: pl.Tensor[[COMPACT_ROWS], pl.INT32],
    token_pool: pl.Tensor[[COMPACT_POOL_ROWS], pl.INT32],
    index_pool: pl.Tensor[[COMPACT_POOL_ROWS, COMPACT_TOPK], pl.INT32],
    prob_pool: pl.Tensor[[COMPACT_POOL_ROWS, COMPACT_TOPK], pl.FP32],
    sampled_ids: pl.Out[pl.Tensor[[COMPACT_ROWS, SAMPLED_IDS_PAD], pl.INT32]],
    submitted_rows: pl.Scalar[pl.INT32],
):
    return dspark_rejection_sample(logits, proposals, active_widths, temperatures, top_ps, seeds,
                                   positions, token_pool, index_pool, prob_pool, sampled_ids, pl.cast(submitted_rows, pl.INDEX))


def build_rejection_specs(submitted_requests=DECODE_BATCH):
    """Cover accepted, corrected, bonus and inactive rows with deterministic candidate distributions."""
    import torch
    from golden import ScalarSpec, TensorSpec

    rows = COMPACT_ROWS
    logits = torch.full((rows, VOCAB), -40.0)
    winners = torch.arange(rows) + 10000
    logits[torch.arange(rows), winners] = 10.0
    proposals = torch.full((rows, SAMPLED_IDS_PAD), -1, dtype=torch.int32)
    widths = torch.arange(DECODE_BATCH, dtype=torch.int32) % (DECODE_SEQ + 1)
    widths[submitted_requests:] = 0
    token_pool = torch.full((COMPACT_POOL_ROWS,), VOCAB - 1, dtype=torch.int32)
    index_pool = torch.arange(COMPACT_TOPK, dtype=torch.int32).repeat(COMPACT_POOL_ROWS, 1)
    index_pool[:, 0] = VOCAB - 1
    prob_pool = torch.full((COMPACT_POOL_ROWS, COMPACT_TOPK), -torch.inf)
    prob_pool[:, 0] = 0
    for req in range(DECODE_BATCH):
        slot = DECODE_BATCH - 1 - req
        for step in range(max(int(widths[req]) - 1, 0)):
            row = req * DECODE_SEQ + step
            physical = (slot + 1) * DSPARK_QUERY_WIDTH + step
            draft = int(winners[row]) + (row % 2) * 1000
            proposals[row, :3] = torch.tensor([draft, slot, physical], dtype=torch.int32)
            token_pool[physical] = draft
            index_pool[physical, 0] = draft
    return [
        TensorSpec("logits", [rows, VOCAB], torch.float32, logits),
        TensorSpec("proposals", list(proposals.shape), torch.int32, proposals),
        TensorSpec("active_widths", [DECODE_BATCH], torch.int32, widths),
        TensorSpec("temperatures", [DECODE_BATCH], torch.float32, 0.7),
        TensorSpec("top_ps", [DECODE_BATCH], torch.float32, 0.95),
        TensorSpec("seeds", [DECODE_BATCH], torch.int64, 71),
        TensorSpec("positions", [rows], torch.int32, torch.arange(rows, dtype=torch.int32)),
        TensorSpec("token_pool", [COMPACT_POOL_ROWS], torch.int32, token_pool),
        TensorSpec("index_pool", list(index_pool.shape), torch.int32, index_pool),
        TensorSpec("prob_pool", list(prob_pool.shape), torch.float32, prob_pool),
        TensorSpec("sampled_ids", [rows, SAMPLED_IDS_PAD], torch.int32),
        ScalarSpec("submitted_rows", torch.int32, submitted_requests * DECODE_SEQ, compile_runtime=True),
    ]


def golden_rejection_sample(tensors):
    """Expected raw decisions for single-token target and draft distributions."""
    decisions = tensors["sampled_ids"]
    decisions.zero_()
    winners = tensors["logits"].argmax(dim=1)
    for req, width in enumerate(tensors["active_widths"].tolist()):
        for step in range(width):
            row = req * DECODE_SEQ + step
            token = winners[row]
            decisions[row, 0] = token
            if step < width - 1:
                pool_row = tensors["proposals"][row, 2]
                decisions[row, 1] = 1 if tensors["token_pool"][pool_row] == token else -1


if __name__ == "__main__":
    import argparse
    import math

    from golden import run

    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--platform", choices=("a5",), default="a5")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--rows", type=int, default=SAMPLE_ROWS)
    parser.add_argument("--compile-only", action="store_true", default=False)
    parser.add_argument("--runtime-dir", type=str, default=None)
    parser.add_argument("--enable-chip-swimlane", nargs="?", const=1, type=int, choices=(1, 2, 3, 4), default=0)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--dspark-fixture", action="store_true", help="Use the DSpark decode smoke sampling parameters")
    parser.add_argument("--submitted-requests", type=int, choices=range(DECODE_BATCH + 1))
    parser.add_argument("--rejection", action="store_true", help="Validate DSpark rejection sampling")
    parser.add_argument("--save-data", action="store_true", default=False)
    parser.add_argument("--golden-data", type=str, default=None)
    args = parser.parse_args()

    if args.submitted_requests is not None and not args.rejection:
        parser.error("--submitted-requests requires --rejection")
    if args.rows != SAMPLE_ROWS:
        parser.error(f"--rows has conflicting values; the entry compiled {SAMPLE_ROWS} rows")
    overrides = (args.temperature, args.top_k, args.top_p)
    if args.dspark_fixture and (SAMPLE_ROWS % DECODE_SEQ != 0 or any(value is not None for value in overrides)):
        parser.error("--dspark-fixture requires complete decode requests and default sampling parameters")
    if args.temperature is not None and not math.isfinite(args.temperature):
        parser.error(f"--temperature must be finite, got {args.temperature}")
    if args.temperature is not None and args.temperature < 0.0:
        parser.error(f"--temperature must be non-negative, got {args.temperature}")
    if args.top_p is not None and not 0.0 < args.top_p <= 1.0:
        parser.error(f"--top-p must be in (0, 1], got {args.top_p}; 1.0 disables nucleus filtering")
    cases = []
    if not args.rejection:
        specs = build_tensor_specs(args.temperature, args.top_k, args.top_p, dspark_fixture=args.dspark_fixture)
        cases.append((sample_test, specs, None))
    elif args.dspark_fixture or any(value is not None for value in overrides):
        parser.error("--rejection uses its own sampling fixture")

    uses_custom_inputs = args.dspark_fixture or any(value is not None for value in overrides)
    uses_artifact = args.runtime_dir or args.golden_data or args.save_data
    if args.rejection or not (uses_custom_inputs or uses_artifact):
        count = DECODE_BATCH if args.submitted_requests is None else args.submitted_requests
        cases.append((rejection_sample_test, build_rejection_specs(count), golden_rejection_sample))

    for fn, specs, golden_fn in cases:
        result = run(
            a5_default_runtime="host_build_graph",
            fn=fn,
            specs=specs,
            golden_fn=golden_fn,
            golden_data=args.golden_data,
            save_data=args.save_data,
            compile_only=args.compile_only,
            runtime_dir=args.runtime_dir,
            config=dict(
                backend_type=args.platform,
                execution_mode=False,
                device_id=args.device,
                enable_chip_swimlane=args.enable_chip_swimlane,
            ),
            rtol=0,
            atol=0,
            return_tensors=fn is sample_test,
        )
        if not result.passed:
            if result.error:
                print(result.error)
            raise SystemExit(1)
        if fn is sample_test and not args.compile_only:
            validate_sample(result.tensors)
            if SAMPLE_ROWS >= 16 and not uses_custom_inputs and args.golden_data is None:
                validate_seeded_sample(result.tensors)
