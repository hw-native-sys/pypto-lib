# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Decode indexer query preparation, key publication, scoring, and TopK."""

from pathlib import Path

import pypto.language as pl
from pypto.runtime import pto_isa_include_dir

from .config import (
    B_DYN,
    CACHE_ROWS_DYN,
    DSPARK_INCLUDE_DIR,
    FLASH,
    FUSE_QB_TOPK,
    INDEX_BLOCKS_DYN,
    INDEX_CACHE_GROUP,
    INDEX_POOL_BLOCKS_DYN,
    T_DYN,
    TABLE_DYN,
    TP_SIZE,
)
from .gemm import gemm_bf16_to_bf16
from .lightning_indexer import ATTENTION, LI_INCLUDES, LI_SOURCE, POOL, idx_q_pypto, score_paged

_KERNELS = Path(__file__).parent / "kernels"
SCORE_SELECT_FUSED_SOURCE = _KERNELS / "mega_score_select_fused_tp8.cpp"

# model config
D = FLASH.hidden_size
HEAD_DIM = FLASH.head_dim
INDEX_H = FLASH.index_n_heads
INDEX_DIM = FLASH.index_head_dim
INDEX_TOPK = FLASH.index_topk
Q_LORA = FLASH.q_lora_rank
ROPE_DIM = FLASH.qk_rope_head_dim

INDEX_KEY_EPS = FLASH.rms_norm_eps
_SCALE_COUNT = INDEX_DIM // INDEX_CACHE_GROUP

# tiling
INDEX_PROJ_N_TILE = 32
INDEX_WEIGHT_K_SPLIT_TILE = 4
INDEX_WEIGHT_M_TILE = 16
INDEX_WEIGHT_K_TILE = 640
INDEX_PROJ_K_TILE = 512
INDEX_KEY_BYTE_TILE = 256
INDEX_KEY_ROW_TILE = 8
INDEX_KEY_SLOT_TILE = 32
SCORE_TILE = 256
SCORE_SHARD_CACHE = 25600


_SOURCE = _KERNELS / "source"
_SOURCE_INCLUDES = (*LI_INCLUDES, DSPARK_INCLUDE_DIR)
# Match block_layout.hpp and the per-block scratch layout in arguments.hpp.
SOURCE_BANK_BYTES = 10 * 24 * 8 + 17 * 256
SOURCE_WORKSPACE_BYTES = 587776 + 87040


@pl.jit.extern(
    core_type="aiv", source=_KERNELS / "moe" / "bind_weights.cpp",
    include_dirs=(pto_isa_include_dir(), DSPARK_INCLUDE_DIR),
)
def bind_source_weights(
    norm: pl.Tensor,
    function: pl.Tensor,
    scale: pl.Tensor,
    base: pl.Tensor,
    wqa: pl.Tensor,
    sqa: pl.Tensor,
    qnorm: pl.Tensor,
    wqb: pl.Tensor,
    sqb: pl.Tensor,
    wkv: pl.Tensor,
    skv: pl.Tensor,
    kvnorm: pl.Tensor,
    index_wqb: pl.Tensor,
    index_sqb: pl.Tensor,
    index_weight: pl.Tensor,
    c2a_kv: pl.Tensor,
    c2a_gate: pl.Tensor,
    cmp_norm: pl.Tensor,
    index_wk: pl.Tensor,
    index_norm: pl.Tensor,
    c1a_kv: pl.Tensor,
    sink: pl.Tensor,
    woa: pl.Tensor,
    soa: pl.Tensor,
    wob: pl.Tensor,
    sob: pl.Tensor,
    bindings: pl.Out[pl.Tensor],
    banks: pl.Scalar[pl.INT32],
):
    ...


@pl.jit.extern(
    core_type="mixed", aic_source=_SOURCE / "c2a.cpp", aiv_source=_SOURCE / "c2a.cpp",
    dual_aiv_dispatch=True, include_dirs=_SOURCE_INCLUDES,
)
def _source_c2a(
    bindings: pl.Tensor,
    rope_cs: pl.Tensor,
    window_slots: pl.Tensor,
    requests: pl.Tensor,
    lengths: pl.Tensor,
    table: pl.Tensor,
    attention_hidden: pl.Tensor,
    pre_mix: pl.Tensor,
    cmp_cos: pl.Tensor,
    cmp_sin: pl.Tensor,
    slots: pl.Tensor,
    starts: pl.Tensor,
    positions: pl.Tensor,
    state_table: pl.Tensor,
    window: pl.InOut[pl.Tensor],
    mesh: pl.InOut[pl.Tensor],
    signal: pl.InOut[pl.Tensor],
    partial: pl.InOut[pl.Tensor],
    residual: pl.InOut[pl.Tensor],
    mix: pl.InOut[pl.Tensor],
    compressed: pl.InOut[pl.Tensor],
    state: pl.InOut[pl.Tensor],
    keys: pl.InOut[pl.Tensor],
    scales: pl.InOut[pl.Tensor],
    selected: pl.Out[pl.Tensor],
    query: pl.Out[pl.Tensor],
    query_scale: pl.Out[pl.Tensor],
    weights: pl.Out[pl.Tensor],
    scratch: pl.Out[pl.Tensor],
    scores: pl.Out[pl.Tensor],
    win_ctx: pl.Scalar[pl.INT64],
    sig_ctx: pl.Scalar[pl.INT64],
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    source: pl.Scalar[pl.INT32],
    active: pl.Scalar[pl.INT32],
    do_mesh: pl.Scalar[pl.INT32],
    sine_row: pl.Scalar[pl.INT32],
):
    ...


@pl.jit.extern(
    core_type="mixed", aic_source=_SOURCE / "c1a.cpp", aiv_source=_SOURCE / "c1a.cpp",
    dual_aiv_dispatch=True, include_dirs=_SOURCE_INCLUDES,
)
def _source_c1a(
    bindings: pl.Tensor,
    rope_cs: pl.Tensor,
    window_slots: pl.Tensor,
    requests: pl.Tensor,
    lengths: pl.Tensor,
    table: pl.Tensor,
    attention_hidden: pl.Tensor,
    slots: pl.Tensor,
    window: pl.InOut[pl.Tensor],
    mesh: pl.InOut[pl.Tensor],
    signal: pl.InOut[pl.Tensor],
    partial: pl.InOut[pl.Tensor],
    residual: pl.InOut[pl.Tensor],
    mix: pl.InOut[pl.Tensor],
    compressed: pl.InOut[pl.Tensor],
    keys: pl.InOut[pl.Tensor],
    scales: pl.InOut[pl.Tensor],
    selected: pl.Out[pl.Tensor],
    query: pl.Out[pl.Tensor],
    query_scale: pl.Out[pl.Tensor],
    weights: pl.Out[pl.Tensor],
    scratch: pl.Out[pl.Tensor],
    scores: pl.Out[pl.Tensor],
    block_scores: pl.Out[pl.Tensor],
    pool_mask: pl.Out[pl.Tensor],
    win_ctx: pl.Scalar[pl.INT64],
    sig_ctx: pl.Scalar[pl.INT64],
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    source: pl.Scalar[pl.INT32],
    active: pl.Scalar[pl.INT32],
    do_mesh: pl.Scalar[pl.INT32],
    sine_row: pl.Scalar[pl.INT32],
):
    ...


@pl.jit.extern(
    core_type="mixed", aic_source=_SOURCE / "reindex.cpp", aiv_source=_SOURCE / "reindex.cpp",
    dual_aiv_dispatch=True, include_dirs=_SOURCE_INCLUDES,
)
def _source_reindex(
    bindings: pl.Tensor,
    rope_cs: pl.Tensor,
    window_slots: pl.Tensor,
    requests: pl.Tensor,
    lengths: pl.Tensor,
    table: pl.Tensor,
    attention_hidden: pl.Tensor,
    pool_mask: pl.Tensor,
    keys: pl.Tensor,
    scales: pl.Tensor,
    window: pl.InOut[pl.Tensor],
    mesh: pl.InOut[pl.Tensor],
    signal: pl.InOut[pl.Tensor],
    partial: pl.InOut[pl.Tensor],
    residual: pl.InOut[pl.Tensor],
    mix: pl.InOut[pl.Tensor],
    selected: pl.Out[pl.Tensor],
    query: pl.Out[pl.Tensor],
    query_scale: pl.Out[pl.Tensor],
    weights: pl.Out[pl.Tensor],
    scratch: pl.Out[pl.Tensor],
    scores: pl.Out[pl.Tensor],
    win_ctx: pl.Scalar[pl.INT64],
    sig_ctx: pl.Scalar[pl.INT64],
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    source: pl.Scalar[pl.INT32],
    active: pl.Scalar[pl.INT32],
    do_mesh: pl.Scalar[pl.INT32],
    sine_row: pl.Scalar[pl.INT32],
):
    ...


@pl.jit.extern(core_type="mixed", aic_source=_KERNELS / "index_score_topk.cpp",
               aiv_source=_KERNELS / "index_score_topk.cpp", dual_aiv_dispatch=True,
               include_dirs=(pto_isa_include_dir(),))
def _idx_score_topk(
    query: pl.Tensor,
    query_scale: pl.Tensor,
    weights: pl.Tensor,
    index_cache: pl.Tensor,
    index_cache_scale: pl.Tensor,
    block_table: pl.Tensor,
    request_ids: pl.Tensor,
    lengths: pl.Tensor,
    runs: pl.Tensor,
    valid: pl.Tensor,
    physical: pl.Tensor,
    output: pl.Out[pl.Tensor],
    candidate_keys: pl.Out[pl.Tensor],
    candidate_indices: pl.Out[pl.Tensor],
    scores: pl.Out[pl.Tensor],
    width: pl.Scalar[pl.INDEX],
    run_stride: pl.Scalar[pl.INDEX],
    table_width: pl.Scalar[pl.INDEX],
    num_tokens: pl.Scalar[pl.INT32],
    gathered_rows: pl.Scalar[pl.INDEX],
    emit_scores: pl.Scalar[pl.INT32],
    shards: pl.Scalar[pl.INDEX],
    short_history_limit: pl.Scalar[pl.INT32],
):
    """Score history shards and merge local TopK candidates within one MIX."""
    ...


@pl.jit.extern(core_type="mixed", aic_source=SCORE_SELECT_FUSED_SOURCE,
               aiv_source=SCORE_SELECT_FUSED_SOURCE, dual_aiv_dispatch=True,
               include_dirs=LI_INCLUDES)
def _mega_score_select_fused_tp8(
    query: pl.Tensor,
    query_scale: pl.Tensor,
    weights: pl.Tensor,
    key: pl.Tensor,
    key_scale: pl.Tensor,
    table: pl.Tensor,
    request_ids: pl.Tensor,
    lengths: pl.Tensor,
    metadata: pl.Tensor,
    scores: pl.InOut[pl.Tensor],
    arg_table: pl.InOut[pl.Tensor],
    indices: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INT64],
    sorted_index: pl.Scalar[pl.INT64],
    page_rows: pl.Scalar[pl.INT64],
):
    """Run paged score and its dependent attention select in one mixed task."""
    ...


@pl.jit.inline(auto_scope=False)
def publish_index_rows(
    source: pl.Tensor[[T_DYN, INDEX_DIM], pl.BF16],
    weight: pl.Tensor[[INDEX_DIM], pl.BF16],
    cosine: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    sine: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    slots: pl.Tensor[[T_DYN], pl.INT64],
    cache: pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_DIM // 2], pl.UINT8],
    scales: pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, _SCALE_COUNT], pl.FP8E8M0],
    num_tokens: pl.Scalar[pl.INT32],
):
    """Publish normalized and rotated MXFP4 index keys with one writer per page."""
    slot_capacity = pl.tensor.dim(slots, 0)
    slots_matrix = pl.reshape(slots, [1, slot_capacity])
    row_groups = (num_tokens + 95) // 96
    workers = pl.max(1, pl.min(pl.min(num_tokens, row_groups * 4), pl.system.available_cluster_count()))
    cache_rows = pl.tensor.dim(cache, 0) * pl.tensor.dim(cache, 1)
    cache_flat = pl.reshape(cache, [cache_rows, INDEX_DIM // 2])
    scale_flat = pl.reshape(scales, [cache_rows, _SCALE_COUNT])
    with pl.spmd(workers, name_hint="idx_k_norm_rope_publish"):
        worker = pl.tile.get_block_idx()
        gamma_tile = pl.load(weight, [0], [INDEX_DIM], target_memory=pl.MemorySpace.Vec)
        source_batch = pl.tile.create(
            [INDEX_KEY_ROW_TILE, INDEX_DIM], pl.BF16,
            target_memory=pl.MemorySpace.Vec,
        )
        cosine_batch = pl.tile.create(
            [INDEX_KEY_ROW_TILE, ROPE_DIM // 2], pl.FP32,
            target_memory=pl.MemorySpace.Vec,
        )
        sine_batch = pl.tile.create(
            [INDEX_KEY_ROW_TILE, ROPE_DIM // 2], pl.FP32,
            target_memory=pl.MemorySpace.Vec,
        )
        payload_batch = pl.tile.full([INDEX_KEY_ROW_TILE, INDEX_KEY_BYTE_TILE], dtype=pl.UINT8, value=0)
        scale_batch = pl.tile.full([INDEX_KEY_ROW_TILE, INDEX_KEY_BYTE_TILE], dtype=pl.UINT8, value=0)
        slots_buffer = pl.tile.create([1, INDEX_KEY_SLOT_TILE], pl.INT64, target_memory=pl.MemorySpace.Vec)
        targets = pl.array.create(INDEX_KEY_ROW_TILE, pl.INT64)
        for (batch_cursor,) in pl.while_(init_values=(pl.cast(0, pl.INDEX),)):
            pl.cond(batch_cursor < num_tokens)
            for (scan_cursor, pending) in pl.while_(init_values=(batch_cursor, pl.cast(0, pl.INDEX))):
                pl.cond(scan_cursor < num_tokens and pending < INDEX_KEY_ROW_TILE)
                next_pending = pending
                slot_lane = scan_cursor % INDEX_KEY_SLOT_TILE
                if slot_lane == 0:
                    slot_count = pl.min(INDEX_KEY_SLOT_TILE, num_tokens - scan_cursor)
                    loaded_slots = pl.tile.gather_row(
                        slots_buffer, slots_matrix,
                        [0, 0], [0, scan_cursor], [1, INDEX_KEY_SLOT_TILE],
                        valid_shape=[1, slot_count],
                    )
                    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.S, 7)
                    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.S, 7)
                slot_i64 = pl.tile.read(slots_buffer, [0, slot_lane])
                if slot_i64 >= 0:
                    slot = pl.cast(slot_i64, pl.INDEX)
                    if (slot // 128) % workers == worker:
                        targets[pending] = slot_i64
                        loaded_source = pl.tile.gather_row(
                            source_batch, source,
                            [pending, 0], [scan_cursor, 0], [1, INDEX_DIM],
                        )
                        loaded_cosine = pl.tile.gather_row(
                            cosine_batch, cosine,
                            [pending, 0], [scan_cursor, 0], [1, ROPE_DIM // 2],
                        )
                        loaded_sine = pl.tile.gather_row(
                            sine_batch, sine,
                            [pending, 0], [scan_cursor, 0], [1, ROPE_DIM // 2],
                        )
                        next_pending = pending + 1
                next_scan = scan_cursor + 1
                final_scan, final_pending = pl.yield_(next_scan, next_pending)
            if final_pending > 0:
                source_values = pl.reshape(source_batch, [INDEX_KEY_ROW_TILE * INDEX_DIM])
                cosine_values = pl.reshape(cosine_batch, [INDEX_KEY_ROW_TILE * (ROPE_DIM // 2)])
                sine_values = pl.reshape(sine_batch, [INDEX_KEY_ROW_TILE * (ROPE_DIM // 2)])
                payload_values = pl.reshape(payload_batch, [INDEX_KEY_ROW_TILE * INDEX_KEY_BYTE_TILE])
                scale_values = pl.reshape(scale_batch, [INDEX_KEY_ROW_TILE * INDEX_KEY_BYTE_TILE])
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, 0)
                pl.system.set_flag(pl.PipeType.V, pl.PipeType.S, 1)
                pl.system.wait_flag(pl.PipeType.V, pl.PipeType.S, 1)
                with pl.reg_scope():
                    full = pl.reg.full_mask(lanes=64)
                    lower = pl.reg.active_mask(32, lanes=64)
                    one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
                    cos_index = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
                    cos_mask = pl.reg.broadcast(31, lanes=64, dtype=pl.UINT32)
                    cos_index = pl.reg.bitwise_and(cos_index, cos_mask)
                    gamma0_bf = pl.reg.load(gamma_tile, offset=0, lanes=64)
                    gamma0 = pl.reg.convert(gamma0_bf, dtype=pl.FP32)
                    gamma1_bf = pl.reg.load(gamma_tile, offset=64, lanes=64)
                    gamma1 = pl.reg.convert(gamma1_bf, dtype=pl.FP32)
                    first_index = pl.reg.broadcast(0, lanes=64, dtype=pl.INT32)
                    second_index = pl.reg.broadcast(32, lanes=64, dtype=pl.INT32)
                    for row in pl.hardware_loop(final_pending):
                        cos_offset = pl.cast(row * (ROPE_DIM // 2), pl.UINT32)
                        row_cos_index = pl.reg.adds(cos_index, cos_offset, full)
                        cosv = pl.reg.gather(cosine_values, row_cos_index, full)
                        sinv = pl.reg.gather(sine_values, row_cos_index, full)

                        # Convert BF16 source values to FP32.
                        source0_bf = pl.reg.load(source_values, offset=row * INDEX_DIM, lanes=64)
                        source0 = pl.reg.convert(source0_bf, dtype=pl.FP32)
                        square0 = pl.reg.mul(source0, source0)
                        source1_bf = pl.reg.load(source_values, offset=row * INDEX_DIM + 64, lanes=64)
                        source1 = pl.reg.convert(source1_bf, dtype=pl.FP32)
                        square1 = pl.reg.mul(source1, source1)

                        # Reduce each 64-lane half before combining the two sums.
                        sum0 = pl.reg.reduce_sum(square0, full, reassoc=True)
                        sum1 = pl.reg.reduce_sum(square1, full, reassoc=True)
                        sum0_full = pl.reg.broadcast(sum0, lanes=64, dtype=pl.FP32)
                        sum1_full = pl.reg.broadcast(sum1, lanes=64, dtype=pl.FP32)
                        square_sum = pl.reg.add(sum0_full, sum1_full)
                        mean = pl.reg.muls(square_sum, 0.0078125, full)
                        shifted = pl.reg.adds(mean, INDEX_KEY_EPS, full)
                        denominator = pl.reg.sqrt(shifted)
                        inverse = pl.reg.div(one, denominator)

                        # Normalize segment 0 and round through BF16.
                        values0 = pl.reg.mul(source0, inverse)
                        values0 = pl.reg.mul(values0, gamma0)
                        values0_bf = pl.reg.convert(values0, dtype=pl.BF16, rounding="R", saturate=False)
                        values0 = pl.reg.convert(values0_bf, dtype=pl.FP32)
                        maximum0 = pl.reg.abs(values0)
                        group_max0 = pl.reg.reduce_max(maximum0, full, group_size=32)
                        maximum0 = pl.reg.group_broadcast(group_max0, lanes=64)
                        maximum0 = pl.reg.maximums(maximum0, 7.052966104933725e-38, full)
                        raw_scale0 = pl.reg.muls(maximum0, 0.16666666666666666, full)
                        scale_bits0 = pl.reg.interpret_cast(raw_scale0, dtype=pl.INT32)
                        scale_bits0 = pl.reg.adds(scale_bits0, 8388607, full)
                        exponent0 = pl.reg.shift_rights(scale_bits0, 23, full)
                        factor_bits0 = pl.reg.shift_lefts(exponent0, 23, full)
                        factor0 = pl.reg.interpret_cast(factor_bits0, dtype=pl.FP32)
                        normalized0 = pl.reg.div(values0, factor0)
                        magnitude0 = pl.reg.abs(normalized0)
                        codes0 = pl.reg.broadcast(0, lanes=64, dtype=pl.INT32)
                        selected0_1 = pl.reg.compares(magnitude0, 0.25, full, predicate="gt")
                        level0_1 = pl.reg.broadcast(1, lanes=64, dtype=pl.INT32)
                        codes0 = pl.reg.select(selected0_1, level0_1, codes0)
                        selected0_2 = pl.reg.compares(magnitude0, 0.75, full, predicate="ge")
                        level0_2 = pl.reg.broadcast(2, lanes=64, dtype=pl.INT32)
                        codes0 = pl.reg.select(selected0_2, level0_2, codes0)
                        selected0_3 = pl.reg.compares(magnitude0, 1.25, full, predicate="gt")
                        level0_3 = pl.reg.broadcast(3, lanes=64, dtype=pl.INT32)
                        codes0 = pl.reg.select(selected0_3, level0_3, codes0)
                        selected0_4 = pl.reg.compares(magnitude0, 1.75, full, predicate="ge")
                        level0_4 = pl.reg.broadcast(4, lanes=64, dtype=pl.INT32)
                        codes0 = pl.reg.select(selected0_4, level0_4, codes0)
                        selected0_5 = pl.reg.compares(magnitude0, 2.5, full, predicate="gt")
                        level0_5 = pl.reg.broadcast(5, lanes=64, dtype=pl.INT32)
                        codes0 = pl.reg.select(selected0_5, level0_5, codes0)
                        selected0_6 = pl.reg.compares(magnitude0, 3.5, full, predicate="ge")
                        level0_6 = pl.reg.broadcast(6, lanes=64, dtype=pl.INT32)
                        codes0 = pl.reg.select(selected0_6, level0_6, codes0)
                        selected0_7 = pl.reg.compares(magnitude0, 5.0, full, predicate="gt")
                        level0_7 = pl.reg.broadcast(7, lanes=64, dtype=pl.INT32)
                        codes0 = pl.reg.select(selected0_7, level0_7, codes0)
                        sign0 = pl.reg.interpret_cast(normalized0, dtype=pl.INT32)
                        sign0 = pl.reg.shift_rights(sign0, 28, full)
                        sign_mask0 = pl.reg.broadcast(8, lanes=64, dtype=pl.INT32)
                        sign0 = pl.reg.bitwise_and(sign0, sign_mask0)
                        codes0 = pl.reg.bitwise_or(codes0, sign0)
                        low0, high0 = pl.reg.dintlv(codes0, codes0, full)
                        high0 = pl.reg.shift_lefts(high0, 4, lower)
                        packed0 = pl.reg.bitwise_or(low0, high0)
                        packed0 = pl.reg.convert(packed0, dtype=pl.INT8, saturate=False)
                        packed0 = pl.reg.interpret_cast(packed0, dtype=pl.UINT8)
                        stored_payload0 = pl.reg.store(payload_values, offset=row * INDEX_KEY_BYTE_TILE, value=packed0, mask=lower)

                        # Normalize segment 1 and round through BF16.
                        values1 = pl.reg.mul(source1, inverse)
                        values1 = pl.reg.mul(values1, gamma1)
                        values1_bf = pl.reg.convert(values1, dtype=pl.BF16, rounding="R", saturate=False)
                        values1 = pl.reg.convert(values1_bf, dtype=pl.FP32)
                        # Rotate adjacent pairs in the trailing 64 lanes without FMA contraction.
                        even, odd = pl.reg.dintlv(values1, values1, full)
                        real_a = pl.reg.mul(even, cosv)
                        real_b = pl.reg.mul(odd, sinv)
                        imag_a = pl.reg.mul(even, sinv)
                        imag_b = pl.reg.mul(odd, cosv)
                        real = pl.reg.sub(real_a, real_b)
                        imag = pl.reg.add(imag_a, imag_b)
                        rotated, unused = pl.reg.intlv(real, imag, full)
                        rotated_bf = pl.reg.convert(rotated, dtype=pl.BF16, rounding="R", saturate=False)
                        rotated = pl.reg.convert(rotated_bf, dtype=pl.FP32)
                        maximum1 = pl.reg.abs(rotated)
                        group_max1 = pl.reg.reduce_max(maximum1, full, group_size=32)
                        maximum1 = pl.reg.group_broadcast(group_max1, lanes=64)
                        maximum1 = pl.reg.maximums(maximum1, 7.052966104933725e-38, full)
                        raw_scale1 = pl.reg.muls(maximum1, 0.16666666666666666, full)
                        scale_bits1 = pl.reg.interpret_cast(raw_scale1, dtype=pl.INT32)
                        scale_bits1 = pl.reg.adds(scale_bits1, 8388607, full)
                        exponent1 = pl.reg.shift_rights(scale_bits1, 23, full)
                        factor_bits1 = pl.reg.shift_lefts(exponent1, 23, full)
                        factor1 = pl.reg.interpret_cast(factor_bits1, dtype=pl.FP32)
                        normalized1 = pl.reg.div(rotated, factor1)
                        magnitude1 = pl.reg.abs(normalized1)
                        codes1 = pl.reg.broadcast(0, lanes=64, dtype=pl.INT32)
                        selected1_1 = pl.reg.compares(magnitude1, 0.25, full, predicate="gt")
                        level1_1 = pl.reg.broadcast(1, lanes=64, dtype=pl.INT32)
                        codes1 = pl.reg.select(selected1_1, level1_1, codes1)
                        selected1_2 = pl.reg.compares(magnitude1, 0.75, full, predicate="ge")
                        level1_2 = pl.reg.broadcast(2, lanes=64, dtype=pl.INT32)
                        codes1 = pl.reg.select(selected1_2, level1_2, codes1)
                        selected1_3 = pl.reg.compares(magnitude1, 1.25, full, predicate="gt")
                        level1_3 = pl.reg.broadcast(3, lanes=64, dtype=pl.INT32)
                        codes1 = pl.reg.select(selected1_3, level1_3, codes1)
                        selected1_4 = pl.reg.compares(magnitude1, 1.75, full, predicate="ge")
                        level1_4 = pl.reg.broadcast(4, lanes=64, dtype=pl.INT32)
                        codes1 = pl.reg.select(selected1_4, level1_4, codes1)
                        selected1_5 = pl.reg.compares(magnitude1, 2.5, full, predicate="gt")
                        level1_5 = pl.reg.broadcast(5, lanes=64, dtype=pl.INT32)
                        codes1 = pl.reg.select(selected1_5, level1_5, codes1)
                        selected1_6 = pl.reg.compares(magnitude1, 3.5, full, predicate="ge")
                        level1_6 = pl.reg.broadcast(6, lanes=64, dtype=pl.INT32)
                        codes1 = pl.reg.select(selected1_6, level1_6, codes1)
                        selected1_7 = pl.reg.compares(magnitude1, 5.0, full, predicate="gt")
                        level1_7 = pl.reg.broadcast(7, lanes=64, dtype=pl.INT32)
                        codes1 = pl.reg.select(selected1_7, level1_7, codes1)
                        sign1 = pl.reg.interpret_cast(normalized1, dtype=pl.INT32)
                        sign1 = pl.reg.shift_rights(sign1, 28, full)
                        sign_mask1 = pl.reg.broadcast(8, lanes=64, dtype=pl.INT32)
                        sign1 = pl.reg.bitwise_and(sign1, sign_mask1)
                        codes1 = pl.reg.bitwise_or(codes1, sign1)
                        low1, high1 = pl.reg.dintlv(codes1, codes1, full)
                        high1 = pl.reg.shift_lefts(high1, 4, lower)
                        packed1 = pl.reg.bitwise_or(low1, high1)
                        packed1 = pl.reg.convert(packed1, dtype=pl.INT8, saturate=False)
                        packed1 = pl.reg.interpret_cast(packed1, dtype=pl.UINT8)
                        stored_payload1 = pl.reg.store(stored_payload0, offset=row * INDEX_KEY_BYTE_TILE + 32, value=packed1, mask=lower)

                        # Pack four scale codes into one aligned 32-bit word.
                        exp0 = pl.reg.gather_lanes(exponent0, first_index)
                        exp1 = pl.reg.gather_lanes(exponent0, second_index)
                        exp2 = pl.reg.gather_lanes(exponent1, first_index)
                        exp3 = pl.reg.gather_lanes(exponent1, second_index)
                        exp1 = pl.reg.shift_lefts(exp1, 8, full)
                        exp2 = pl.reg.shift_lefts(exp2, 16, full)
                        exp3 = pl.reg.shift_lefts(exp3, 24, full)
                        lower_word = pl.reg.bitwise_or(exp0, exp1)
                        upper_word = pl.reg.bitwise_or(exp2, exp3)
                        scale_word = pl.reg.bitwise_or(lower_word, upper_word)
                        scale_value = pl.reg.interpret_cast(scale_word, dtype=pl.UINT8)
                        scale_mask = pl.reg.active_mask(4, lanes=256)
                        stored_scales = pl.reg.store(scale_values, offset=row * INDEX_KEY_BYTE_TILE, value=scale_value, mask=scale_mask)
                pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
                pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)
                for write_row in pl.range(final_pending):
                    target = pl.cast(targets[write_row], pl.INDEX)
                    payload_row = pl.tile.slice(payload_batch, [1, INDEX_KEY_BYTE_TILE], [write_row, 0], valid_shape=[1, INDEX_DIM // 2])
                    scale_row = pl.tile.slice(scale_batch, [1, INDEX_KEY_BYTE_TILE], [write_row, 0], valid_shape=[1, _SCALE_COUNT])
                    encoded = pl.reinterpret_view(scale_row, pl.FP8E8M0)
                    pl.store(payload_row, [target, 0], cache_flat)
                    pl.store(encoded, [target, 0], scale_flat)
                    # Serialize repeated slots and adjacent four-byte scale writes.
                    pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.S, 7)
                    pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.S, 7)
                pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 0)
                pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 0)
            next_batch_cursor = pl.yield_(final_scan)
        pl.system.barrier(pipe=pl.PipeType.ALL)
    return cache, scales


@pl.jit.inline(auto_scope=False)
def _plan_index_runs(
    request_ids: pl.Tensor,
    lengths: pl.Tensor,
    runs: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    width: pl.Scalar[pl.INDEX],
    short_history_policy: pl.constexpr,
    score_layout: pl.constexpr,
):
    """Write groups of up to six consecutive queries from the same request."""
    run_count = pl.cast(0, pl.INT32)
    run_start = pl.cast(0, pl.INT32)
    previous_request = pl.cast(-1, pl.INT32)
    maximum_visible = pl.cast(0, pl.INT32)
    for token in pl.range(num_tokens):
        request = pl.read(request_ids, [token])
        if token > 0:
            if request != previous_request or token - run_start == 6:
                pl.write(runs, [0, run_count], run_start)
                pl.write(runs, [1, run_count], pl.cast(token, pl.INT32))
                pl.write(runs, [2, run_count], maximum_visible)
                run_count = run_count + pl.cast(1, pl.INT32)
                run_start = pl.cast(token, pl.INT32)
                maximum_visible = pl.cast(0, pl.INT32)
        visible = pl.cast(pl.max(0, pl.min(pl.read(lengths, [token]), width)), pl.INT32)
        if short_history_policy == "all_if_fits":
            if score_layout == "none":
                if visible <= INDEX_TOPK:
                    visible = pl.cast(0, pl.INT32)
        maximum_visible = pl.max(maximum_visible, visible)
        pl.write(runs, [3, token + 1], run_count)
        previous_request = request
    if num_tokens > 0:
        pl.write(runs, [0, run_count], run_start)
        pl.write(runs, [1, run_count], num_tokens)
        pl.write(runs, [2, run_count], maximum_visible)
        run_count = run_count + pl.cast(1, pl.INT32)
    pl.write(runs, [3, 0], run_count)
    return run_count


@pl.jit.inline(auto_scope=False)
def plan_reindex_pool(
    index_cache: pl.Tensor,
    block_table: pl.Tensor,
    request_ids: pl.Tensor,
    lengths: pl.Tensor,
    pool_block_ids: pl.Tensor,
    pool_block_counts: pl.Tensor,
    runs: pl.Tensor,
    width: pl.Scalar[pl.INDEX],
    num_tokens: pl.Scalar[pl.INT32],
):
    """Check pool coverage and publish the paged run plan for identity pools."""
    capacity = pl.tensor.dim(pool_block_ids, 1)
    table_width = pl.tensor.dim(block_table, 1)
    request_count = pl.tensor.dim(block_table, 0)
    cache_pages = pl.tensor.dim(index_cache, 0)
    flags = pl.create_tensor([32, 32], dtype=pl.INT32)
    with pl.spmd(32, name_hint="idx_plan_pool"):
        worker = pl.tile.get_block_idx()
        dense = pl.cast(1, pl.INT32)
        mismatch = pl.tile.full([1, 64], dtype=pl.FP32, value=0.0)
        for token in pl.range(worker, num_tokens, 32):
            if dense == 1:
                count = pl.max(0, pl.min(pl.read(pool_block_counts, [token]), capacity))
                visible = pl.max(0, pl.read(lengths, [token]))
                request = pl.read(request_ids, [token])
                complete = count == (visible + 7) // 8 and visible <= width and visible <= table_width * 128
                if not complete or request < 0 or request >= request_count:
                    dense = pl.cast(0, pl.INT32)
                else:
                    for start in pl.range(0, count, 1024):
                        active = pl.min(1024, count - start)
                        raw = pl.load(pool_block_ids, [token, start], [1, 1024], valid_shape=[1, active])
                        ids = pl.tile.fillpad(raw, pad_value=pl.PadValue.zero)
                        lanes = pl.tile.arange(0, [1, 1024], dtype=pl.INT32)
                        expected = pl.add(lanes, pl.cast(start, pl.INT32))
                        error = pl.abs(pl.cast(pl.sub(ids, expected), pl.FP32))
                        valid = pl.tile.cmps(lanes, pl.cast(active, pl.INT32), cmp_type=2)
                        error = pl.tile.select(valid, error, 0.0)
                        mismatch = pl.add(mismatch, pl.col_sum(pl.reshape(error, [16, 64])))
                    page_count = (visible + 127) // 128
                    for start in pl.range(0, page_count, 128):
                        active = pl.min(128, page_count - start)
                        raw_pages = pl.load(block_table, [request, start], [1, 128], valid_shape=[1, active])
                        pages = pl.tile.fillpad(raw_pages, pad_value=pl.PadValue.zero)
                        bad = pl.tile.cmps(pages, pl.cast(cache_pages, pl.INT32), cmp_type=5)
                        page_errors = pl.tile.select(bad, pl.tile.full([1, 128], dtype=pl.FP32, value=1.0), 0.0)
                        mismatch = pl.add(mismatch, pl.col_sum(pl.reshape(page_errors, [2, 64])))
        sums = pl.col_sum(pl.reshape(mismatch, [8, 8]))
        for lane in pl.unroll(8):
            if pl.tile.read(sums, [0, lane]) != 0.0:
                dense = pl.cast(0, pl.INT32)
        pl.write(flags, [worker, 0], dense)
    dense_width = pl.min(width, table_width * 128)
    # Rows 0-3 describe dense runs. Row 4 selects the path for every MIX core.
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="idx_plan_reindex"):
        dense = pl.read(flags, [0, 0])
        if dense != 0:
            for worker in pl.range(1, 32):
                dense = dense * pl.read(flags, [worker, 0])
        pl.write(runs, [4, 0], dense)
        if dense != 0:
            _plan_index_runs(request_ids, lengths, runs, num_tokens, dense_width, "score", "dense")
    return runs, dense_width


@pl.jit.inline(auto_scope=False)
def score_reindex_pool(
    query: pl.Tensor[[T_DYN, INDEX_H * INDEX_DIM // 2], pl.UINT8],
    query_scale: pl.Tensor[[T_DYN, INDEX_H * _SCALE_COUNT], pl.FP8E8M0],
    weights: pl.Tensor[[T_DYN, INDEX_H], pl.BF16],
    index_cache: pl.Tensor,
    index_cache_scale: pl.Tensor,
    block_table: pl.Tensor,
    request_ids: pl.Tensor,
    lengths: pl.Tensor,
    pool_block_ids: pl.Tensor[[T_DYN, INDEX_POOL_BLOCKS_DYN], pl.INT32],
    pool_block_counts: pl.Tensor[[T_DYN], pl.INT32],
    runs: pl.Tensor,
    dense_width: pl.Scalar[pl.INDEX],
    output: pl.Tensor[[T_DYN, INDEX_TOPK], pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
):
    """Score the planned pool using a single mixed-core dispatch."""
    tokens = pl.tensor.dim(output, 0)
    stride = pl.tensor.dim(runs, 1)
    table_width = pl.tensor.dim(block_table, 1)
    workers = pl.max(1, pl.min(32, pl.system.available_cluster_count()))
    shards = workers
    if dense_width > SCORE_SHARD_CACHE:
        # Bound the scratch by one request run per active query for oversized input pools.
        panels = (dense_width + SCORE_TILE - 1) // SCORE_TILE
        wave_panels = workers * (SCORE_SHARD_CACHE // SCORE_TILE)
        waves = (num_tokens * panels + wave_panels - 1) // wave_panels
        shards = workers * pl.max(1, waves)
    ring = pl.create_tensor([workers, 20480], dtype=pl.FP32)
    candidate_keys = pl.create_tensor([tokens, shards * INDEX_TOPK], dtype=pl.UINT16)
    candidate_indices = pl.create_tensor([tokens, shards * INDEX_TOPK], dtype=pl.INT32)
    with pl.spmd(workers, name_hint="idx_reindex_score_topk", sync_start=True):
        _idx_score_topk(
            query, query_scale, weights, index_cache, index_cache_scale,
            block_table, request_ids, lengths, runs, pool_block_ids, pool_block_counts, output,
            candidate_keys, candidate_indices, ring, dense_width, stride, table_width, num_tokens, -1,
            pl.cast(0, pl.INT32), shards, pl.cast(0, pl.INT32),
        )
    return output


@pl.jit.inline(auto_scope=False)
def project_index_weights(
    source: pl.Tensor,
    weight: pl.Tensor[[D, INDEX_H], pl.BF16, pl.NZ],
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    proj_after: pl.Scalar[pl.TASK_ID],
):
    tokens = pl.tensor.dim(source, 0)
    partials = pl.create_tensor([INDEX_WEIGHT_K_SPLIT_TILE * tokens, INDEX_H], dtype=pl.FP32)
    blocks = (num_tokens + INDEX_WEIGHT_M_TILE - 1) // INDEX_WEIGHT_M_TILE
    with pl.spmd(INDEX_WEIGHT_K_SPLIT_TILE, name_hint="proj_idx_w", allow_early_resolve=True, deps=[proj_after]):
        split = pl.tile.get_block_idx()
        begin = split * (D // INDEX_WEIGHT_K_SPLIT_TILE)
        for block in pl.range(blocks):
            row = block * INDEX_WEIGHT_M_TILE
            rows = pl.min(INDEX_WEIGHT_M_TILE, num_tokens - row)
            a = pl.load(source, [row, begin], [INDEX_WEIGHT_M_TILE, INDEX_WEIGHT_K_TILE], valid_shape=[rows, INDEX_WEIGHT_K_TILE], target_memory=pl.MemorySpace.Mat)
            w = pl.load(weight, [begin, 0], [INDEX_WEIGHT_K_TILE, INDEX_H], target_memory=pl.MemorySpace.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
            full_a = pl.set_validshape(a, INDEX_WEIGHT_M_TILE, INDEX_WEIGHT_K_TILE)
            acc = pl.matmul(full_a, w)
            k_begin = begin + INDEX_WEIGHT_K_TILE
            k_end = begin + D // INDEX_WEIGHT_K_SPLIT_TILE
            for k in pl.pipeline(k_begin, k_end, INDEX_WEIGHT_K_TILE, stage=2):
                a = pl.load(source, [row, k], [INDEX_WEIGHT_M_TILE, INDEX_WEIGHT_K_TILE], valid_shape=[rows, INDEX_WEIGHT_K_TILE], target_memory=pl.MemorySpace.Mat)
                w = pl.load(weight, [k, 0], [INDEX_WEIGHT_K_TILE, INDEX_H], target_memory=pl.MemorySpace.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP)
                full_a = pl.set_validshape(a, INDEX_WEIGHT_M_TILE, INDEX_WEIGHT_K_TILE)
                acc = pl.matmul_acc(acc, full_a, w)
            value = pl.set_validshape(acc, rows, INDEX_H)
            partials = pl.store(value, [split * tokens + row, 0], partials)
    with pl.spmd(pl.max(pl.min((num_tokens + INDEX_WEIGHT_M_TILE - 1) // INDEX_WEIGHT_M_TILE, 8), 1), name_hint="reduce_idx_w"):
        worker = pl.tile.get_block_idx()
        workers = pl.tile.get_block_num()
        for row in pl.range(worker * INDEX_WEIGHT_M_TILE, num_tokens, workers * INDEX_WEIGHT_M_TILE):
            rows = pl.min(INDEX_WEIGHT_M_TILE, num_tokens - row)
            reduced = pl.load(partials, [row, 0], [INDEX_WEIGHT_M_TILE, INDEX_H], valid_shape=[rows, INDEX_H])
            for split in pl.range(1, INDEX_WEIGHT_K_SPLIT_TILE):
                partial_value = pl.load(partials, [split * tokens + row, 0], [INDEX_WEIGHT_M_TILE, INDEX_H], valid_shape=[rows, INDEX_H])
                reduced = pl.add(reduced, partial_value)
            rounded = pl.cast(reduced, pl.BF16, mode="rint")
            output = pl.store(rounded, [row, 0], output)
    return output


@pl.jit.inline(auto_scope=False)
def c1a_index(
    x: pl.Tensor[[T_DYN, D], pl.BF16],
    index_wq_b: pl.Tensor[[Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN],
    index_wq_b_scale: pl.Tensor[
        [Q_LORA // 32, INDEX_H * INDEX_DIM], pl.FP8E8M0, pl.MX_B_NN
    ],
    index_weights_proj: pl.Tensor[[D, INDEX_H], pl.BF16, pl.NZ],
    cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    num_tokens: pl.Scalar[pl.INT32],
    projection_payload: pl.Tensor,
    projection_scale_backing: pl.Tensor,
    proj_after: pl.Scalar[pl.TASK_ID],
) -> tuple[
    pl.Tensor[[T_DYN, INDEX_H * INDEX_DIM // 2], pl.UINT8],
    pl.Tensor[[T_DYN, INDEX_H * (INDEX_DIM // INDEX_CACHE_GROUP)], pl.FP8E8M0],
    pl.Tensor[[T_DYN, INDEX_H], pl.BF16],
]:
    tokens = pl.tensor.dim(x, 0)
    query = pl.create_tensor([tokens, INDEX_H * INDEX_DIM // 2], dtype=pl.UINT8)
    query_scale = pl.create_tensor([tokens, INDEX_H * (INDEX_DIM // INDEX_CACHE_GROUP)], dtype=pl.FP8E8M0)
    # Leave AIVs available for compression and index key publication.
    idx_q_pypto(
        projection_payload, index_wq_b, projection_scale_backing, index_wq_b_scale,
        cos, sin, query, query_scale,
        num_tokens, pl.system.task_invalid(),
        worker_limit=16, route=projection_payload, guarded=False,
    )
    weights = pl.create_tensor([tokens, INDEX_H], dtype=pl.BF16)
    project_index_weights(x, index_weights_proj, weights, num_tokens, proj_after=proj_after)
    return query, query_scale, weights


@pl.jit.inline(auto_scope=False)
def project_index_key(
    source: pl.Tensor,
    weight: pl.Tensor[[HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ],
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    max_workers: pl.constexpr,
):
    return gemm_bf16_to_bf16(
        source, weight, output, num_tokens,
        width=HEAD_DIM, output_width=INDEX_DIM, n_tile=INDEX_PROJ_N_TILE, k_tile=INDEX_PROJ_K_TILE,
        workers=max_workers, name_hint='proj_idx_k',
    )


@pl.jit.extern(core_type="aiv", source=LI_SOURCE, include_dirs=LI_INCLUDES)
def _deepseek_select(
    scores: pl.Tensor,
    lengths: pl.Tensor,
    table: pl.Tensor,
    request_ids: pl.Tensor,
    pool_counts: pl.Tensor,
    indices: pl.Out[pl.Tensor],
    mode: pl.Scalar[pl.INT64],
    active: pl.Scalar[pl.INT64],
    sorted_index: pl.Scalar[pl.INT64],
    page_rows: pl.Scalar[pl.INT64],
) -> pl.Tensor:
    ...


@pl.jit.extern(core_type="aiv", source=LI_SOURCE, include_dirs=LI_INCLUDES)
def _deepseek_select_pool(
    scores: pl.Tensor,
    lengths: pl.Tensor,
    table: pl.Tensor,
    request_ids: pl.Tensor,
    pool_counts: pl.Out[pl.Tensor],
    indices: pl.Out[pl.Tensor],
    mode: pl.Scalar[pl.INT64],
    active: pl.Scalar[pl.INT64],
    sorted_index: pl.Scalar[pl.INT64],
    page_rows: pl.Scalar[pl.INT64],
):
    ...


@pl.jit.inline(auto_scope=False)
def deepseek_select_attention(
    scores: pl.Tensor,
    lengths: pl.Tensor,
    table: pl.Tensor,
    request_ids: pl.Tensor,
    physical: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    page_rows: pl.Scalar[pl.INT64],
    sorted_index: pl.constexpr = False,
):
    active = pl.cast(num_tokens, pl.INT64)
    native_sorted = pl.cast(sorted_index, pl.INT64)
    with pl.spmd(pl.min(pl.tensor.dim(scores, 0), 64), name_hint="qli_deepseek_attention_select") as completed:
        _deepseek_select(
            scores, lengths, table, request_ids, lengths, physical,
            ATTENTION, active, native_sorted, page_rows,
        )
    return completed


@pl.jit.inline(auto_scope=False)
def deepseek_select_pool(
    block_scores: pl.Tensor,
    token_lengths: pl.Tensor,
    pool_ids: pl.Tensor,
    pool_counts: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    ready: pl.Scalar[pl.TASK_ID],
):
    active = pl.cast(num_tokens, pl.INT64)
    with pl.spmd(64, name_hint="qli_deepseek_pool_select", deps=[ready]):
        _deepseek_select_pool(
            block_scores, token_lengths, block_scores, token_lengths, pool_counts, pool_ids,
            POOL, active, 1, 128,
        )


@pl.jit.inline(auto_scope=False)
def score_select_attention_fused(
    query: pl.Tensor,
    query_scale: pl.Tensor,
    raw_weights: pl.Tensor,
    key: pl.Tensor,
    key_scale: pl.Tensor,
    table: pl.Tensor,
    request_ids: pl.Tensor,
    lengths: pl.Tensor,
    metadata: pl.Tensor,
    scores: pl.Tensor,
    output: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    sorted_index: pl.constexpr,
):
    arg_table = pl.create_tensor([96 * 32 * 8], dtype=pl.UINT8)
    active = pl.cast(num_tokens, pl.INT64)
    page_rows = pl.cast(pl.tensor.dim(key, 1), pl.INT64)
    native_sorted = pl.cast(sorted_index, pl.INT64)
    with pl.spmd(32, name_hint="mega_score_select_fused_tp8", sync_start=True, allow_early_resolve=True) as done:
        _mega_score_select_fused_tp8(
            query, query_scale, raw_weights, key, key_scale, table,
            request_ids, lengths, metadata, scores, arg_table, output,
            active, native_sorted, page_rows,
        )
    return done


@pl.jit.inline(auto_scope=False)
def select_qli(
    query: pl.Tensor,
    query_scale: pl.Tensor,
    raw_weights: pl.Tensor,
    key: pl.Tensor,
    key_scale: pl.Tensor,
    table: pl.Tensor,
    request_ids: pl.Tensor,
    lengths: pl.Tensor,
    metadata: pl.Tensor,
    output: pl.Tensor,
    pool_ids: pl.Tensor,
    pool_counts: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    candidates: pl.constexpr = False,
    sorted_index: pl.constexpr = False,
    force_select: pl.constexpr = False,
):
    tokens = pl.tensor.dim(query, 0)
    active = pl.cast(num_tokens, pl.INT32)
    page_rows = pl.tensor.dim(key, 1)
    capacity = pl.tensor.dim(table, 1) * page_rows
    width = (capacity + 255) // 256 * 256
    scores = pl.create_tensor([tokens, width], dtype=pl.BF16)
    # The fused TP8 kernel needs all 32 score partitions resident at its cross-core barrier.
    fused_score_select = TP_SIZE == 8 and not candidates and (force_select or not FUSE_QB_TOPK)
    if fused_score_select:
        score_done = score_select_attention_fused(
            query, query_scale, raw_weights, key, key_scale, table,
            request_ids, lengths, metadata, scores, output, num_tokens, sorted_index,
        )
    elif candidates:
        block_width = pl.max(2048, ((capacity + 7) // 8 + 511) // 512 * 512)
        block_scores = pl.create_tensor([tokens, block_width], dtype=pl.BF16)
        score_done = score_paged(
            query, query_scale, raw_weights, key, key_scale, table,
            request_ids, lengths, metadata, scores, active, block_scores, True,
        )
        if force_select or not FUSE_QB_TOPK:
            select_done = deepseek_select_attention(
                scores, lengths, table, request_ids, output, active, page_rows, sorted_index,
            )
            deepseek_select_pool(block_scores, lengths, pool_ids, pool_counts, active, select_done)
        else:
            deepseek_select_pool(block_scores, lengths, pool_ids, pool_counts, active, score_done)
    else:
        score_done = score_paged(
            query, query_scale, raw_weights, key, key_scale, table,
            request_ids, lengths, metadata, scores, active, scores, False,
        )
        if force_select or not FUSE_QB_TOPK:
            deepseek_select_attention(
                scores, lengths, table, request_ids, output, active, page_rows, sorted_index,
            )
    return scores, score_done


@pl.jit.inline(auto_scope=False)
def decode_c2a_indexer(
    x: pl.Tensor[[T_DYN, D], pl.BF16],
    projection_payload: pl.Tensor,
    projection_scales: pl.Tensor,
    latent: pl.Tensor[[T_DYN, HEAD_DIM], pl.BF16],
    index_wk: pl.Tensor[[HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ],
    index_norm_weight: pl.Tensor[[INDEX_DIM], pl.BF16],
    index_wq_b: pl.Tensor[[Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN],
    index_wq_b_scale: pl.Tensor[[Q_LORA // 32, INDEX_H * INDEX_DIM], pl.FP8E8M0, pl.MX_B_NN],
    index_weights_proj: pl.Tensor[[D, INDEX_H], pl.BF16, pl.NZ],
    rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    compressed_rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    compressed_rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    compressed_slots: pl.Tensor[[T_DYN], pl.INT64],
    index_cache: pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, (INDEX_DIM // 2)], pl.UINT8],
    index_cache_scale: pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, (INDEX_DIM // INDEX_CACHE_GROUP)], pl.FP8E8M0],
    index_block_table: pl.Tensor[[B_DYN, TABLE_DYN], pl.INT32],
    token_to_req_indices: pl.Tensor[[T_DYN], pl.INT32],
    compressed_lens: pl.Tensor[[T_DYN], pl.INT32],
    metadata: pl.Tensor,
    topk_indices: pl.Tensor[[T_DYN, INDEX_TOPK], pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
    proj_after: pl.Scalar[pl.TASK_ID],
):
    """Publish C2A keys and return the scores and scoring task ID."""
    tokens = pl.tensor.dim(latent, 0)
    projected_key = pl.create_tensor([tokens, INDEX_DIM], dtype=pl.BF16)
    project_index_key(latent, index_wk, projected_key, num_tokens, max_workers=32)
    publish_index_rows(
        projected_key, index_norm_weight, compressed_rope_cos, compressed_rope_sin, compressed_slots,
        index_cache, index_cache_scale, num_tokens,
    )
    query, query_scale, raw_weights = c1a_index(
        x,
        index_wq_b, index_wq_b_scale, index_weights_proj,
        rope_cos, rope_sin,
        num_tokens,
        projection_payload, projection_scales, proj_after=proj_after,
    )
    scores, score_done = select_qli(
        query, query_scale, raw_weights, index_cache, index_cache_scale,
        index_block_table, token_to_req_indices, compressed_lens, metadata,
        topk_indices, compressed_lens, compressed_lens,
        num_tokens, False, False, force_select=False,
    )
    return scores, score_done
