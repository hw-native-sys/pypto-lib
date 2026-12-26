# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: devices=2
"""DeepSeek-V4-Flash prefill MoE layer with resident or slot-backed routed experts."""


# Sub-kernels freeze EP_WORLD_SIZE / n_routed_experts into their shapes at import
# time, so read --ep from argv and override config before importing them below.
# --tokens is read the same way: it sizes this module's own tensors.
import dataclasses
import functools
import sys

import config

_EP_CHOICES = (2, 4, 8, 16)
_EP_DEFAULT = 2
_TOKENS_DEFAULT = config.PREFILL_TOKENS
_EXPERTS_PER_RANK_DEFAULT = config.FLASH.n_routed_experts // config.EP_WORLD_SIZE


def _parse_argv_int(flag: str, default: int) -> int:
    for i, tok in enumerate(sys.argv):
        if tok == flag and i + 1 < len(sys.argv):
            return int(sys.argv[i + 1])
        if tok.startswith(f"{flag}="):
            return int(tok.split("=", 1)[1])
    return default


EP = _parse_argv_int("--ep", _EP_DEFAULT)
EXPERTS_PER_RANK = _parse_argv_int("--experts-per-rank", _EXPERTS_PER_RANK_DEFAULT)
config.FLASH = dataclasses.replace(config.FLASH, n_routed_experts=EXPERTS_PER_RANK * EP)
config.EP_WORLD_SIZE = EP

import pypto.language as pl
import pypto.language.distributed as pld
from pypto.ir import DistributedConfig

from config import FLASH as M, EP_WORLD_SIZE, INT8_AMAX_EPS, INT8_SCALE_MAX
from prefill_cp_zigzag import PREFILL_HOST_PLAN
from hc_pre import hc_pre
from hc_post import hc_post_prefill
from gate import make_gate
from expert_cache import (
    EXPERT_SLOT_COUNT, EXPERT_STATE_ROWS,
    build_expert_cache_compare_fns,
    build_expert_cache_specs,
    finish_slots,
    supply_experts,
)
from expert_shared import prefill_expert_shared
from expert_routed import (
    ACT_INTER_TILE, D_OUT_TILE, D_OUT_ACT_TILE, INTER_K_TILE, K_TILE,
    MM_INTER_TILE, QUANT_TILE, RECV_TILE, W2_ACT_INNER, W2_INNER,
)


# Prefill router projection tiles.
prefill_gate = pl.jit.inline(make_gate(token_tile_rows=128, hidden_tile_cols=256, norm_rows_per_block=4))

# Per-rank capacity. --tokens picks a serving layout's share: a single 8192-token
# batch over EP16 is 512 rows per rank.
T = _parse_argv_int("--tokens", _TOKENS_DEFAULT)
D = M.hidden_size
TOPK = M.num_experts_per_tok
VOCAB = M.vocab_size

HC_MULT = M.hc_mult
MIX_HC = M.mix_hc
HC_DIM = M.hc_dim
MOE_INTER = M.moe_intermediate_size
SWIGLU_LIMIT = M.swiglu_limit

N_RANKS = EP_WORLD_SIZE
N_EXPERTS_GLOBAL = M.n_routed_experts
N_LOCAL = N_EXPERTS_GLOBAL // N_RANKS
EXPERT_CACHE_LAYERS = M.num_hidden_layers + M.num_nextn_predict_layers

# Recipes-style prefill transport.  One source may legally send all of its
# routes to one destination, so each destination lane has T * TOPK rows.  The
# receiver owns one such lane per source.  Only live rows cross the wire via
# all_to_all_v; the static capacity is the dropless upper bound, not padding
# that should be computed over.
PREFILL_MOE_SCALE_PAD = 8  # one 32-byte FP32 row; cols 0/1 are dequant scale/routing weight
PREFILL_MOE_EXPERT_SCALE_PAD = 16  # one 64-byte line per receiver expert row
PREFILL_MOE_ROUTE_MAP_PAD = 16  # one 64-byte INT32 line per source-side route
PREFILL_MOE_FINALIZE_TOKEN_TILE = 16
PREFILL_MOE_GATE_ZERO_TILE = 16
PREFILL_MOE_GROUPED_EXPERT_TILE = 16

assert N_RANKS in _EP_CHOICES, f"--ep must be one of {_EP_CHOICES} (got {N_RANKS})"
assert N_EXPERTS_GLOBAL == N_RANKS * N_LOCAL


@dataclasses.dataclass(frozen=True)
class PrefillMoELayout:
    """Per-rank token capacity and the corresponding dropless EP storage."""

    tokens: int
    max_request_tokens: int | None = None

    @property
    def routes_per_source(self) -> int:
        tokens = self.tokens if self.max_request_tokens is None else min(self.tokens, self.max_request_tokens)
        return tokens * TOPK

    @property
    def total_capacity(self) -> int:
        return N_RANKS * self.routes_per_source

    @property
    def grouped_capacity(self) -> int:
        # CP partitions one request; all sources together cannot route more
        # than request_tokens * TOPK rows. Preserve the padded peer lanes for
        # transport, but compact expert storage only needs this global bound.
        routes = self.total_capacity
        if self.max_request_tokens is not None:
            routes = min(routes, self.max_request_tokens * TOPK)
        tile = PREFILL_MOE_GROUPED_EXPERT_TILE
        padded_bound = routes + N_LOCAL * (tile - 1)
        return (padded_bound + tile - 1) // tile * tile


def check_prefill_moe_slab(token_capacity: int) -> None:
    """Validate a prefill layout without changing the decode module's shape."""
    layout = PrefillMoELayout(token_capacity)
    assert token_capacity > 0
    assert TOPK == 6
    assert N_LOCAL > 0
    # Align count_row to the expert tile width and keep grouped_capacity a multiple of 16.
    assert N_LOCAL % PREFILL_MOE_GROUPED_EXPERT_TILE == 0
    assert N_EXPERTS_GLOBAL <= 512
    assert token_capacity % PREFILL_MOE_FINALIZE_TOKEN_TILE == 0
    assert token_capacity % PREFILL_MOE_GATE_ZERO_TILE == 0
    assert layout.grouped_capacity % PREFILL_MOE_GROUPED_EXPERT_TILE == 0


@pl.jit.inline
def clear_prefill_moe_signals(
    completion_anchor: pl.Tensor[[1, 1, 8], pl.FP32],
    count_signal: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    x_signal: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    reverse_signal: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
):
    """clear_moe_signals for the prefill MoE transport's three credit banks.

    Same contract and the same three roles -- counts, payload, combine -- over
    the prefill MoE windows and that path's small completion anchor.
    """
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="moe_signal_clear"):
        _completion_anchor = pl.read(completion_anchor, [0, 0, 0])
        zero = pl.cast(0, pl.INT32)
        for src in pl.range(N_RANKS):
            pl.write(count_signal, [src, 0], zero)
            pl.write(x_signal, [src, 0], zero)
            pl.write(reverse_signal, [src, 0], zero)


# === Prefill routed experts =================================================
def _make_project_gate_up(grouped_capacity: int, row_tile: int):
    ROW_TILE = row_tile
    MM_COL_TILE = 128 if row_tile == 192 else MM_INTER_TILE

    @pl.jit.inline(auto_scope=False)
    def project_gate_up(
        expert_x: pl.Tensor[[grouped_capacity, D], pl.INT8],
        routed_w1: pl.Tensor,
        routed_w3: pl.Tensor,
        w13_tile_i32: pl.Tensor[[ROW_TILE, 2 * MOE_INTER], pl.INT32],
        tile_row_start: pl.Scalar[pl.INDEX],
        local_expert_id: pl.Scalar[pl.INDEX],
    ):
        block = pl.tile.get_block_idx()
        n0 = block * MM_COL_TILE
        if n0 < MOE_INTER:
            w13_acc = pl.create_tensor([1, ROW_TILE, MM_COL_TILE], dtype=pl.INT32)
            for k0 in pl.pipeline(0, D, K_TILE, stage=2):
                x_chunk = expert_x[tile_row_start : tile_row_start + ROW_TILE, k0 : k0 + K_TILE]
                w13_chunk = routed_w1[local_expert_id : local_expert_id + 1, n0 : n0 + MM_COL_TILE, k0 : k0 + K_TILE]
                w13_acc = pl.matmul_acc(w13_acc, x_chunk, w13_chunk, b_trans=True, init_cond=k0 == 0)
            w13_tile_i32[:, n0 : n0 + MM_COL_TILE] = pl.reshape(w13_acc, [ROW_TILE, MM_COL_TILE])
        else:
            # The up half's own row offset. Written as a remainder rather
            # than ``n0 - MOE_INTER``: an NZ row offset must be provably
            # non-negative, and a difference proves nothing.
            up_n0 = (block % (MOE_INTER // MM_COL_TILE)) * MM_COL_TILE
            w13_acc = pl.create_tensor([1, ROW_TILE, MM_COL_TILE], dtype=pl.INT32)
            for k0 in pl.pipeline(0, D, K_TILE, stage=2):
                x_chunk = expert_x[tile_row_start : tile_row_start + ROW_TILE, k0 : k0 + K_TILE]
                w13_chunk = routed_w3[local_expert_id : local_expert_id + 1, up_n0 : up_n0 + MM_COL_TILE, k0 : k0 + K_TILE]
                w13_acc = pl.matmul_acc(w13_acc, x_chunk, w13_chunk, b_trans=True, init_cond=k0 == 0)
            w13_tile_i32[:, n0 : n0 + MM_COL_TILE] = pl.reshape(w13_acc, [ROW_TILE, MM_COL_TILE])

    return project_gate_up


def _make_quantize_gate_up(grouped_capacity: int, row_tile: int):
    ROW_TILE = row_tile
    VEC_ROW_TILE = RECV_TILE
    ACT_TILE = ACT_INTER_TILE
    H_QUANT_TILE = QUANT_TILE

    @pl.jit.inline(auto_scope=False)
    def quantize_gate_up(
        expert_scale: pl.Tensor[[grouped_capacity, PREFILL_MOE_EXPERT_SCALE_PAD], pl.FP32],
        routed_w1_scale: pl.Tensor,
        routed_w3_scale: pl.Tensor,
        w13_tile_i32: pl.Tensor[[ROW_TILE, 2 * MOE_INTER], pl.INT32],
        h_tile_fp32: pl.Tensor[[ROW_TILE, MOE_INTER], pl.FP32],
        h_tile_i8: pl.Tensor[[ROW_TILE, MOE_INTER], pl.INT8],
        h_tile_scale_dq: pl.Tensor[[ROW_TILE, 1], pl.FP32],
        tile_row_start: pl.Scalar[pl.INDEX],
        local_expert_id: pl.Scalar[pl.INDEX],
        valid_rows: pl.Scalar[pl.INDEX],
    ):
        vector_row = pl.tile.get_block_idx() * VEC_ROW_TILE
        vector_flat_row = tile_row_start + vector_row
        vector_valid_rows = pl.min(VEC_ROW_TILE, pl.max(valid_rows - vector_row, 0))
        x_scale_padded = expert_scale[vector_flat_row : vector_flat_row + VEC_ROW_TILE, 0:PREFILL_MOE_EXPERT_SCALE_PAD]
        x_scale_transposed = pl.transpose(x_scale_padded, axis1=0, axis2=1)
        x_scale_tile = pl.reshape(x_scale_transposed[0:1, :], [VEC_ROW_TILE, 1])
        row_amax = pl.full([1, VEC_ROW_TILE], dtype=pl.FP32, value=INT8_AMAX_EPS)
        for inter0 in pl.pipeline(0, MOE_INTER, ACT_TILE, stage=2):
            gate_i32 = w13_tile_i32[vector_row : vector_row + VEC_ROW_TILE, inter0 : inter0 + ACT_TILE]
            up_i32 = w13_tile_i32[vector_row : vector_row + VEC_ROW_TILE, MOE_INTER + inter0 : MOE_INTER + inter0 + ACT_TILE]
            gate_fp32 = pl.col_expand_mul(
                pl.row_expand_mul(pl.cast(gate_i32, target_type=pl.FP32, mode="none"), x_scale_tile,),
                routed_w1_scale[local_expert_id : local_expert_id + 1, inter0 : inter0 + ACT_TILE],
            )
            up_fp32 = pl.col_expand_mul(
                pl.row_expand_mul(pl.cast(up_i32, target_type=pl.FP32, mode="none"), x_scale_tile),
                routed_w3_scale[local_expert_id : local_expert_id + 1, inter0 : inter0 + ACT_TILE],
            )
            if SWIGLU_LIMIT > 0.0:
                gate_fp32 = pl.minimum(gate_fp32, SWIGLU_LIMIT)
                up_fp32 = pl.maximum(pl.minimum(up_fp32, SWIGLU_LIMIT), -SWIGLU_LIMIT)
            sigmoid = pl.recip(pl.add(pl.exp(pl.neg(gate_fp32)), 1.0))
            activated_chunk = pl.mul(pl.mul(gate_fp32, sigmoid), up_fp32)
            h_valid = pl.set_validshape(activated_chunk, vector_valid_rows, ACT_TILE)
            h_padded = pl.fillpad(h_valid, pad_value=pl.PadValue.zero)
            h_tile_fp32[vector_row : vector_row + VEC_ROW_TILE, inter0 : inter0 + ACT_TILE] = h_padded
            h_abs = pl.maximum(h_padded, pl.neg(h_padded))
            row_amax = pl.maximum(row_amax, pl.reshape(pl.row_max(h_abs), [1, VEC_ROW_TILE]))
        quant_scale = pl.div(pl.full([1, VEC_ROW_TILE], dtype=pl.FP32, value=INT8_SCALE_MAX), row_amax)
        h_tile_scale_dq[vector_row : vector_row + VEC_ROW_TILE, :] = pl.reshape(pl.recip(quant_scale), [VEC_ROW_TILE, 1])
        quant_scale_col = pl.reshape(quant_scale, [VEC_ROW_TILE, 1])
        for k0 in pl.pipeline(0, MOE_INTER, H_QUANT_TILE, stage=2):
            h_quant_chunk = h_tile_fp32[vector_row : vector_row + VEC_ROW_TILE, k0 : k0 + H_QUANT_TILE]
            h_scaled = pl.row_expand_mul(h_quant_chunk, quant_scale_col)
            h_i32 = pl.cast(h_scaled, target_type=pl.INT32, mode="rint")
            h_fp16 = pl.cast(h_i32, target_type=pl.FP16, mode="round")
            h_tile_i8[vector_row : vector_row + VEC_ROW_TILE, k0 : k0 + H_QUANT_TILE] = pl.cast(h_fp16, target_type=pl.INT8, mode="trunc")

    return quantize_gate_up


def _make_project_down(row_tile: int):
    ROW_TILE = row_tile
    OUTPUT_MM_TILE = 128 if row_tile == 192 else D_OUT_TILE

    @pl.jit.inline(auto_scope=False)
    def project_down(
        h_tile_i8: pl.Tensor[[ROW_TILE, MOE_INTER], pl.INT8],
        routed_w2: pl.Tensor,
        y_i32: pl.Tensor[[ROW_TILE, D], pl.INT32],
        local_expert_id: pl.Scalar[pl.INDEX],
    ):
        block = pl.tile.get_block_idx()
        d_base = block * (W2_INNER * OUTPUT_MM_TILE)
        for inner in pl.range(W2_INNER):
            d0 = d_base + inner * OUTPUT_MM_TILE
            y_acc = pl.create_tensor([1, ROW_TILE, OUTPUT_MM_TILE], dtype=pl.INT32)
            for k0 in pl.pipeline(0, MOE_INTER, INTER_K_TILE, stage=2):
                h_w2_chunk = h_tile_i8[:, k0 : k0 + INTER_K_TILE]
                w2_chunk = routed_w2[local_expert_id : local_expert_id + 1, d0 : d0 + OUTPUT_MM_TILE, k0 : k0 + INTER_K_TILE]
                y_acc = pl.matmul_acc(y_acc, h_w2_chunk, w2_chunk, b_trans=True, init_cond=k0 == 0)
            y_i32[:, d0 : d0 + OUTPUT_MM_TILE] = pl.reshape(y_acc, [ROW_TILE, OUTPUT_MM_TILE])

    return project_down


def _make_store_down(grouped_capacity: int, row_tile: int, output_rows: int):
    ROW_TILE = row_tile
    VEC_ROW_TILE = RECV_TILE
    OUTPUT_ACT_TILE = D_OUT_ACT_TILE

    @pl.jit.inline(auto_scope=False)
    def store_down(
        expert_scale: pl.Tensor[[grouped_capacity, PREFILL_MOE_EXPERT_SCALE_PAD], pl.FP32],
        h_tile_scale_dq: pl.Tensor[[ROW_TILE, 1], pl.FP32],
        y_i32: pl.Tensor[[ROW_TILE, D], pl.INT32],
        routed_w2_scale: pl.Tensor,
        expert_y: pl.Tensor[[output_rows, D], pl.BF16],
        output_start: pl.Scalar[pl.INDEX],
        tile_row_start: pl.Scalar[pl.INDEX],
        local_expert_id: pl.Scalar[pl.INDEX],
    ):
        grid_block = pl.tile.get_block_idx()
        vector_row = (grid_block // (D // (W2_ACT_INNER * OUTPUT_ACT_TILE))) * VEC_ROW_TILE
        block = grid_block % (D // (W2_ACT_INNER * OUTPUT_ACT_TILE))
        vector_flat_row = tile_row_start + vector_row
        d_base = block * (W2_ACT_INNER * OUTPUT_ACT_TILE)
        # Load an aligned tile before extracting the weight column;
        # a direct narrow column view would retain the row pitch.
        scale_padded = expert_scale[vector_flat_row : vector_flat_row + VEC_ROW_TILE, 0:PREFILL_MOE_EXPERT_SCALE_PAD]
        scale_transposed = pl.transpose(scale_padded, axis1=0, axis2=1)
        weight_col = pl.reshape(scale_transposed[1:2, :], [VEC_ROW_TILE, 1])
        row_scale = pl.mul(h_tile_scale_dq[vector_row : vector_row + VEC_ROW_TILE, :], weight_col)
        for inner in pl.pipeline(W2_ACT_INNER, stage=2):
            d0 = d_base + inner * OUTPUT_ACT_TILE
            y_fp32 = pl.cast(y_i32[vector_row : vector_row + VEC_ROW_TILE, d0 : d0 + OUTPUT_ACT_TILE], target_type=pl.FP32, mode="none")
            y_fp32 = pl.col_expand_mul(
                pl.row_expand_mul(y_fp32, row_scale),
                routed_w2_scale[local_expert_id : local_expert_id + 1, d0 : d0 + OUTPUT_ACT_TILE],
            )
            expert_y[output_start + vector_row : output_start + vector_row + VEC_ROW_TILE, d0 : d0 + OUTPUT_ACT_TILE] = pl.cast(
                y_fp32,
                target_type=pl.BF16,
                mode="rint",
            )

    return store_down


def _make_expert_gate_up_quant_tile(grouped_capacity: int, row_tile: int):
    """Build a gate/up projection, SwiGLU, and INT8 quantization tile function."""
    ROW_TILE = row_tile
    # M192 uses N128 to keep the INT32 accumulator within L0C capacity.
    MM_COL_TILE = 128 if row_tile == 192 else MM_INTER_TILE
    VEC_ROW_TILE = RECV_TILE
    project_gate_up = _make_project_gate_up(grouped_capacity, ROW_TILE)
    quantize_gate_up = _make_quantize_gate_up(grouped_capacity, ROW_TILE)

    @pl.jit.inline(auto_scope=False)
    def expert_gate_up_quant_tile(
        expert_x: pl.Tensor[[grouped_capacity, D], pl.INT8],
        expert_scale: pl.Tensor[[grouped_capacity, PREFILL_MOE_EXPERT_SCALE_PAD], pl.FP32],
        h_i8: pl.Tensor[[grouped_capacity, MOE_INTER], pl.INT8],
        h_scale_dq: pl.Tensor[[grouped_capacity, 1], pl.FP32],
        tile_row_start: pl.Scalar[pl.INDEX],
        local_expert_id: pl.Scalar[pl.INDEX],
        valid_rows: pl.Scalar[pl.INDEX],
        layout_tid: pl.Scalar[pl.TASK_ID],
        # Resident [N_LOCAL, ...] or offload [expert_slots, ...] weight/scale banks.
        routed_w1: pl.Tensor,
        routed_w1_scale: pl.Tensor,
        routed_w3: pl.Tensor,
        routed_w3_scale: pl.Tensor,
    ):
        """Compute gate/up projections, apply SwiGLU, and quantize a token tile."""
        with pl.scope():
            w13_tile_i32 = pl.create_tensor([ROW_TILE, 2 * MOE_INTER], dtype=pl.INT32)

            # Each block computes one gate or up output tile.
            with pl.spmd((2 * MOE_INTER) // MM_COL_TILE, name_hint="prefill_exp_w13_mm", deps=[layout_tid],) as w13_tid:
                project_gate_up(
                    expert_x, routed_w1, routed_w3, w13_tile_i32,
                    tile_row_start, local_expert_id,
                )

            h_tile_fp32 = pl.create_tensor([ROW_TILE, MOE_INTER], dtype=pl.FP32)
            h_tile_i8 = h_i8[tile_row_start : tile_row_start + ROW_TILE]
            h_tile_scale_dq = h_scale_dq[tile_row_start : tile_row_start + ROW_TILE]
            # Compute activation, row maxima, and INT8 quantization.
            with pl.spmd((ROW_TILE // VEC_ROW_TILE), name_hint="prefill_exp_gate_up_quant", deps=[w13_tid]):
                quantize_gate_up(
                    expert_scale, routed_w1_scale, routed_w3_scale, w13_tile_i32,
                    h_tile_fp32, h_tile_i8, h_tile_scale_dq, tile_row_start,
                    local_expert_id, valid_rows,
                )

    return expert_gate_up_quant_tile


def _make_expert_down_proj_tile(grouped_capacity: int, row_tile: int):
    """Build an expert down-projection tile function with routing weights."""
    ROW_TILE = row_tile
    OUTPUT_MM_TILE = 128 if row_tile == 192 else D_OUT_TILE
    VEC_ROW_TILE = RECV_TILE
    OUTPUT_ACT_TILE = D_OUT_ACT_TILE
    project_down = _make_project_down(ROW_TILE)
    store_down = _make_store_down(grouped_capacity, ROW_TILE, ROW_TILE)

    @pl.jit.inline(auto_scope=False)
    def expert_down_proj_tile(
        expert_scale: pl.Tensor[[grouped_capacity, PREFILL_MOE_EXPERT_SCALE_PAD], pl.FP32],
        h_i8: pl.Tensor[[grouped_capacity, MOE_INTER], pl.INT8],
        h_scale_dq: pl.Tensor[[grouped_capacity, 1], pl.FP32],
        tile_row_start: pl.Scalar[pl.INDEX],
        local_expert_id: pl.Scalar[pl.INDEX],
        # Resident [N_LOCAL, ...] or offload [expert_slots, ...] weight/scale banks.
        routed_w2: pl.Tensor,
        routed_w2_scale: pl.Tensor,
        expert_y: pl.Tensor[[grouped_capacity, D], pl.BF16],
        resident: pl.constexpr = True,
    ) -> pl.Scalar[pl.TASK_ID]:
        """Write routing-weighted BF16 down-projection output and return its TaskId."""
        h_tile_i8 = h_i8[tile_row_start : tile_row_start + ROW_TILE]
        h_tile_scale_dq = h_scale_dq[tile_row_start : tile_row_start + ROW_TILE]

        y_i32 = pl.create_tensor([ROW_TILE, D], dtype=pl.INT32)
        with pl.spmd(D // (W2_INNER * OUTPUT_MM_TILE), name_hint="prefill_exp_w2_mm", allow_early_resolve=resident) as w2_tid:
            project_down(
                h_tile_i8, routed_w2, y_i32, local_expert_id,
            )

        # Expose the disjoint row tile to dependency tracking.
        expert_y_tile = expert_y[tile_row_start : tile_row_start + ROW_TILE, :]
        with pl.spmd(
            (ROW_TILE // VEC_ROW_TILE) * (D // (W2_ACT_INNER * OUTPUT_ACT_TILE)),
            name_hint="prefill_exp_w2_act",
            deps=[w2_tid],
            allow_early_resolve=False,
        ) as w2_act_tid:
            store_down(
                expert_scale, h_tile_scale_dq, y_i32, routed_w2_scale,
                expert_y_tile, pl.cast(0, pl.INDEX), tile_row_start, local_expert_id,
            )
        return w2_act_tid

    return expert_down_proj_tile


def make_prefill_expert_grouped(grouped_capacity: int):
    """Specialize scratch and TaskId-array capacity without module-global overrides.

    The input/output layout is caller-owned; each local expert still occupies
    a 16-row-aligned slab. TaskId arrays require a compile-time extent, so only
    storage capacity is specialized while computation remains count-driven.
    A 192-row-aligned expert uses one M192 tile. Other counts use complete
    M128 groups and M96/M64/M32/M16 tails.
    """
    if grouped_capacity <= 0 or grouped_capacity % RECV_TILE:
        raise ValueError("grouped expert capacity must be a positive multiple of RECV_TILE")
    grouped_tile_capacity = grouped_capacity // RECV_TILE
    gate_up_quant_m192 = _make_expert_gate_up_quant_tile(grouped_capacity, 192)
    gate_up_quant_m128 = _make_expert_gate_up_quant_tile(grouped_capacity, 128)
    gate_up_quant_m96 = _make_expert_gate_up_quant_tile(grouped_capacity, 96)
    gate_up_quant_m64 = _make_expert_gate_up_quant_tile(grouped_capacity, 64)
    gate_up_quant_m32 = _make_expert_gate_up_quant_tile(grouped_capacity, 32)
    gate_up_quant_m16 = _make_expert_gate_up_quant_tile(grouped_capacity, RECV_TILE)
    down_proj_m192 = _make_expert_down_proj_tile(grouped_capacity, 192)
    down_proj_m128 = _make_expert_down_proj_tile(grouped_capacity, 128)
    down_proj_m96 = _make_expert_down_proj_tile(grouped_capacity, 96)
    down_proj_m64 = _make_expert_down_proj_tile(grouped_capacity, 64)
    down_proj_m32 = _make_expert_down_proj_tile(grouped_capacity, 32)
    down_proj_m16 = _make_expert_down_proj_tile(grouped_capacity, RECV_TILE)

    @pl.jit.inline(auto_scope=False)
    def prefill_expert_grouped(
        expert_x: pl.Tensor[[grouped_capacity, D], pl.INT8],
        expert_scale: pl.Tensor[[grouped_capacity, PREFILL_MOE_EXPERT_SCALE_PAD], pl.FP32],
        expert_counts: pl.Tensor[[N_LOCAL, 1], pl.INT32],
        routed_w1: pl.Tensor,
        routed_w1_scale: pl.Tensor,
        routed_w3: pl.Tensor,
        routed_w3_scale: pl.Tensor,
        routed_w2: pl.Tensor,
        routed_w2_scale: pl.Tensor,
        expert_y: pl.Tensor[[grouped_capacity, D], pl.BF16],
        slot_map: pl.Tensor[[N_LOCAL, 1], pl.INT32],
        resident: pl.constexpr = True,
    ) -> pl.Scalar[pl.TASK_ID]:
        """Count-driven grouped routed-expert compute with MTP quantization.

        ``expert_x`` and ``expert_y`` are expert-major. Each expert starts at the
        sum of the preceding expert counts rounded up to ``RECV_TILE`` rows. Only
        columns zero and one of ``expert_scale`` hold the FP32 input dequant scale
        and routing weight. As in ordinary MTP, W2 dequantization applies the
        routing weight before the expert output is rounded to BF16.

        The dispatch contract guarantees non-negative counts whose sum is at most
        the live-route capacity of the EP transport. Extra grouped capacity is
        padding that keeps every final 16-row tile inside its owning expert.
        """
        # Host orchestration reads these bases immediately after the layout task.
        # Keep automatic dependency tracking so that read waits for this writer.
        expert_bases = pl.create_tensor([N_LOCAL, 1], dtype=pl.INT32)
        # Keep the aligned A8 workspace in the caller's MoE stage scope.
        h_i8 = pl.create_tensor([grouped_capacity, MOE_INTER], dtype=pl.INT8)
        h_scale_dq = pl.create_tensor([grouped_capacity, 1], dtype=pl.FP32, manual_dep=True)
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_exp_group_layout", allow_early_resolve=True) as layout_tid:
            grouped_base = pl.cast(0, pl.INDEX)
            for local_expert_id in pl.range(N_LOCAL):
                pl.write(expert_bases, [local_expert_id, 0], pl.cast(grouped_base, pl.INT32))
                rows = pl.cast(pl.read(expert_counts, [local_expert_id, 0]), pl.INDEX)
                aligned_rows = ((rows + RECV_TILE - 1) // RECV_TILE) * RECV_TILE
                grouped_base = grouped_base + aligned_rows

        # Hoisted so the scope-external terminal fence can consume every expert's
        # completion TaskId after the compute scratch lifetime closes.
        expert_completion_tids = pl.array.create(N_LOCAL, pl.TASK_ID)

        with pl.scope():
            # Compute the gate and up projections for each expert.
            for local_expert_id in pl.parallel(N_LOCAL):
                flat_base = pl.cast(pl.read(expert_bases, [local_expert_id, 0]), pl.INDEX)
                n_rows = pl.read(expert_counts, [local_expert_id, 0])
                weight_e = local_expert_id
                if not resident:
                    if n_rows > 0:
                        weight_e = pl.cast(pl.read(slot_map, [local_expert_id, 0]), pl.INDEX)
                tile192 = pl.cast(((n_rows + RECV_TILE - 1) // RECV_TILE) * RECV_TILE == 192, pl.INDEX)
                main_tiles = (n_rows // 128) * (1 - tile192)
                aligned_tail = (((n_rows % 128) + RECV_TILE - 1) // RECV_TILE) * RECV_TILE * (1 - tile192)
                tail96 = pl.cast(aligned_tail == 96, pl.INDEX)
                remaining_tail = aligned_tail - tail96 * 96
                tail64 = remaining_tail // 64
                tail32 = (remaining_tail % 64) // 32
                tail16 = (remaining_tail % 32) // RECV_TILE
                for tile in pl.parallel(tile192):
                    gate_up_quant_m192(
                        expert_x, expert_scale, h_i8, h_scale_dq,
                        flat_base, weight_e, pl.cast(n_rows, pl.INDEX), layout_tid,
                        routed_w1, routed_w1_scale, routed_w3, routed_w3_scale,
                    )
                for tile in pl.parallel(main_tiles):
                    tile_row_start = flat_base + tile * 128
                    gate_up_quant_m128(
                        expert_x, expert_scale, h_i8, h_scale_dq,
                        tile_row_start, weight_e, pl.cast(128, pl.INDEX), layout_tid,
                        routed_w1, routed_w1_scale, routed_w3, routed_w3_scale,
                    )
                for tile in pl.parallel(tail96):
                    tile_row = main_tiles * 128 + tile * 96
                    tile_row_start = flat_base + tile_row
                    valid_rows = pl.cast(pl.min(96, n_rows - tile_row), pl.INDEX)
                    gate_up_quant_m96(
                        expert_x, expert_scale, h_i8, h_scale_dq,
                        tile_row_start, weight_e, valid_rows, layout_tid,
                        routed_w1, routed_w1_scale, routed_w3, routed_w3_scale,
                    )
                for tile in pl.parallel(tail64):
                    tile_row = main_tiles * 128 + tail96 * 96 + tile * 64
                    tile_row_start = flat_base + tile_row
                    valid_rows = pl.cast(pl.min(64, n_rows - tile_row), pl.INDEX)
                    gate_up_quant_m64(
                        expert_x, expert_scale, h_i8, h_scale_dq,
                        tile_row_start, weight_e, valid_rows, layout_tid,
                        routed_w1, routed_w1_scale, routed_w3, routed_w3_scale,
                    )
                for tile in pl.parallel(tail32):
                    tile_row = main_tiles * 128 + tail96 * 96 + tail64 * 64 + tile * 32
                    tile_row_start = flat_base + tile_row
                    valid_rows = pl.cast(pl.min(32, n_rows - tile_row), pl.INDEX)
                    gate_up_quant_m32(
                        expert_x, expert_scale, h_i8, h_scale_dq,
                        tile_row_start, weight_e, valid_rows, layout_tid,
                        routed_w1, routed_w1_scale, routed_w3, routed_w3_scale,
                    )
                for tile in pl.parallel(tail16):
                    tile_row = main_tiles * 128 + tail96 * 96 + tail64 * 64 + tail32 * 32 + tile * 16
                    tile_row_start = flat_base + tile_row
                    valid_rows = pl.cast(pl.min(16, n_rows - tile_row), pl.INDEX)
                    gate_up_quant_m16(
                        expert_x, expert_scale, h_i8, h_scale_dq,
                        tile_row_start, weight_e, valid_rows, layout_tid,
                        routed_w1, routed_w1_scale, routed_w3, routed_w3_scale,
                    )

            # W2 produces weighted BF16 expert output. Each expert accumulates the
            # TaskId of every live output tile, then one dummy task fences those
            # producers. The scope-external dummy below fans the per-expert fences
            # into the single completion TaskId that prefill_moe_combine consumes.
            for local_expert_id in pl.parallel(N_LOCAL):
                w2_act_tids = pl.array.create(grouped_tile_capacity, pl.TASK_ID)
                flat_base = pl.cast(pl.read(expert_bases, [local_expert_id, 0]), pl.INDEX)
                n_rows = pl.read(expert_counts, [local_expert_id, 0])
                weight_e = local_expert_id
                if not resident:
                    if n_rows > 0:
                        weight_e = pl.cast(pl.read(slot_map, [local_expert_id, 0]), pl.INDEX)
                tile192 = pl.cast(((n_rows + RECV_TILE - 1) // RECV_TILE) * RECV_TILE == 192, pl.INDEX)
                main_tiles = (n_rows // 128) * (1 - tile192)
                aligned_tail = (((n_rows % 128) + RECV_TILE - 1) // RECV_TILE) * RECV_TILE * (1 - tile192)
                tail96 = pl.cast(aligned_tail == 96, pl.INDEX)
                remaining_tail = aligned_tail - tail96 * 96
                tail64 = remaining_tail // 64
                tail32 = (remaining_tail % 64) // 32
                tail16 = (remaining_tail % 32) // RECV_TILE
                for tile in pl.parallel(tile192):
                    w2_act_tid = down_proj_m192(
                        expert_scale, h_i8, h_scale_dq, flat_base, weight_e,
                        routed_w2, routed_w2_scale, expert_y, resident,
                    )
                    w2_act_tids[tile] = w2_act_tid
                for tile in pl.parallel(main_tiles):
                    tile_row_start = flat_base + tile * 128
                    w2_act_tid = down_proj_m128(
                        expert_scale, h_i8, h_scale_dq, tile_row_start, weight_e,
                        routed_w2, routed_w2_scale, expert_y, resident,
                    )
                    w2_act_tids[tile192 + tile] = w2_act_tid
                for tile in pl.parallel(tail96):
                    tile_row_start = flat_base + main_tiles * 128 + tile * 96
                    w2_act_tid = down_proj_m96(
                        expert_scale, h_i8, h_scale_dq, tile_row_start, weight_e,
                        routed_w2, routed_w2_scale, expert_y, resident,
                    )
                    w2_act_tids[tile192 + main_tiles + tile] = w2_act_tid
                for tile in pl.parallel(tail64):
                    tile_row_start = flat_base + main_tiles * 128 + tail96 * 96 + tile * 64
                    w2_act_tid = down_proj_m64(
                        expert_scale, h_i8, h_scale_dq, tile_row_start, weight_e,
                        routed_w2, routed_w2_scale, expert_y, resident,
                    )
                    w2_act_tids[tile192 + main_tiles + tail96 + tile] = w2_act_tid
                for tile in pl.parallel(tail32):
                    tile_row_start = flat_base + main_tiles * 128 + tail96 * 96 + tail64 * 64 + tile * 32
                    w2_act_tid = down_proj_m32(
                        expert_scale, h_i8, h_scale_dq, tile_row_start, weight_e,
                        routed_w2, routed_w2_scale, expert_y, resident,
                    )
                    w2_act_tids[tile192 + main_tiles + tail96 + tail64 + tile] = w2_act_tid
                for tile in pl.parallel(tail16):
                    tile_row_start = flat_base + main_tiles * 128 + tail96 * 96 + tail64 * 64 + tail32 * 32 + tile * 16
                    w2_act_tid = down_proj_m16(
                        expert_scale, h_i8, h_scale_dq, tile_row_start, weight_e,
                        routed_w2, routed_w2_scale, expert_y, resident,
                    )
                    w2_act_tids[tile192 + main_tiles + tail96 + tail64 + tail32 + tile] = w2_act_tid

                expert_completion_tid = pl.system.task_dummy(deps=[w2_act_tids])
                expert_completion_tids[local_expert_id] = expert_completion_tid

        completion_tid = pl.system.task_dummy(
            deps=[expert_completion_tids[local_expert_id] for local_expert_id in range(N_LOCAL)]
        )

        return completion_tid

    return prefill_expert_grouped




def make_prefill_expert_grouped_hbg(grouped_capacity: int):
    """Bounded M16 tasks selected by device-generated, compact expert metadata.

    The host knows only an upper bound on total routes. Expert identities,
    counts, row offsets and empty-task predicates remain on device.
    """
    ROW_TILE = RECV_TILE
    VEC_ROW_TILE = RECV_TILE
    OUTPUT_ACT_TILE = D_OUT_ACT_TILE
    PLAN_ROWS = grouped_capacity // ROW_TILE
    project_gate_up = _make_project_gate_up(grouped_capacity, ROW_TILE)
    quantize_gate_up = _make_quantize_gate_up(grouped_capacity, ROW_TILE)
    project_down = _make_project_down(ROW_TILE)
    store_down = _make_store_down(grouped_capacity, ROW_TILE, grouped_capacity)

    @pl.jit.inline(auto_scope=False)
    def expert_tile(
        expert_x: pl.Tensor[[grouped_capacity, D], pl.INT8],
        expert_scale: pl.Tensor[[grouped_capacity, PREFILL_MOE_EXPERT_SCALE_PAD], pl.FP32],
        routed_w1: pl.Tensor[[N_LOCAL, MOE_INTER, D], pl.INT8, pl.NZ],
        routed_w1_scale: pl.Tensor[[N_LOCAL, MOE_INTER], pl.FP32],
        routed_w3: pl.Tensor[[N_LOCAL, MOE_INTER, D], pl.INT8, pl.NZ],
        routed_w3_scale: pl.Tensor[[N_LOCAL, MOE_INTER], pl.FP32],
        routed_w2: pl.Tensor[[N_LOCAL, D, MOE_INTER], pl.INT8, pl.NZ],
        routed_w2_scale: pl.Tensor[[N_LOCAL, D], pl.FP32],
        expert_y: pl.Tensor[[grouped_capacity, D], pl.BF16],
        tile_plan: pl.Tensor[[PLAN_ROWS, 4], pl.INT32],
        w13_tile_i32: pl.Tensor[[ROW_TILE, 2 * MOE_INTER], pl.INT32],
        h_tile_fp32: pl.Tensor[[ROW_TILE, MOE_INTER], pl.FP32],
        h_tile_i8: pl.Tensor[[ROW_TILE, MOE_INTER], pl.INT8],
        h_tile_scale_dq: pl.Tensor[[ROW_TILE, 1], pl.FP32],
        y_i32: pl.Tensor[[ROW_TILE, D], pl.INT32],
        tile: pl.Scalar[pl.INDEX],
        previous_tile_tid: pl.Scalar[pl.TASK_ID],
    ) -> pl.Scalar[pl.TASK_ID]:
        with pl.spmd((2 * MOE_INTER) // MM_INTER_TILE, name_hint="prefill_hbg_w13", deps=[previous_tile_tid], predicate=(tile_plan[tile, 2] > 0)):
            tile_row_start = pl.cast(pl.read(tile_plan, [tile, 1]), pl.INDEX)
            local_expert_id = pl.cast(pl.read(tile_plan, [tile, 0]), pl.INDEX)
            project_gate_up(
                expert_x, routed_w1, routed_w3, w13_tile_i32,
                tile_row_start, local_expert_id,
            )

        with pl.spmd(ROW_TILE // VEC_ROW_TILE, name_hint="prefill_hbg_quant", predicate=(tile_plan[tile, 2] > 0)):
            tile_row_start = pl.cast(pl.read(tile_plan, [tile, 1]), pl.INDEX)
            local_expert_id = pl.cast(pl.read(tile_plan, [tile, 0]), pl.INDEX)
            valid_rows = pl.cast(pl.read(tile_plan, [tile, 2]), pl.INDEX)
            quantize_gate_up(
                expert_scale, routed_w1_scale, routed_w3_scale, w13_tile_i32,
                h_tile_fp32, h_tile_i8, h_tile_scale_dq, tile_row_start,
                local_expert_id, valid_rows,
            )

        with pl.spmd(D // (W2_INNER * D_OUT_TILE), name_hint="prefill_hbg_w2", predicate=(tile_plan[tile, 2] > 0)):
            local_expert_id = pl.cast(pl.read(tile_plan, [tile, 0]), pl.INDEX)
            project_down(
                h_tile_i8, routed_w2, y_i32, local_expert_id,
            )

        with pl.spmd((ROW_TILE // VEC_ROW_TILE) * (D // (W2_ACT_INNER * OUTPUT_ACT_TILE)), name_hint="prefill_hbg_w2_act", predicate=(tile_plan[tile, 2] > 0), allow_early_resolve=False) as done_tid:
            tile_row_start = pl.cast(pl.read(tile_plan, [tile, 1]), pl.INDEX)
            local_expert_id = pl.cast(pl.read(tile_plan, [tile, 0]), pl.INDEX)
            store_down(
                expert_scale, h_tile_scale_dq, y_i32, routed_w2_scale,
                expert_y, tile_row_start, tile_row_start, local_expert_id,
            )

        return done_tid

    @pl.jit.inline(auto_scope=False)
    def grouped_hbg(
        expert_x: pl.Tensor[[grouped_capacity, D], pl.INT8],
        expert_scale: pl.Tensor[[grouped_capacity, PREFILL_MOE_EXPERT_SCALE_PAD], pl.FP32],
        expert_counts: pl.Tensor[[N_LOCAL, 1], pl.INT32],
        routed_w1: pl.Tensor[[N_LOCAL, MOE_INTER, D], pl.INT8, pl.NZ],
        routed_w1_scale: pl.Tensor[[N_LOCAL, MOE_INTER], pl.FP32],
        routed_w3: pl.Tensor[[N_LOCAL, MOE_INTER, D], pl.INT8, pl.NZ],
        routed_w3_scale: pl.Tensor[[N_LOCAL, MOE_INTER], pl.FP32],
        routed_w2: pl.Tensor[[N_LOCAL, D, MOE_INTER], pl.INT8, pl.NZ],
        routed_w2_scale: pl.Tensor[[N_LOCAL, D], pl.FP32],
        expert_y: pl.Tensor[[grouped_capacity, D], pl.BF16],
        max_routes: pl.Scalar[pl.INT32],
        packed_tid: pl.Scalar[pl.TASK_ID],
    ) -> pl.Scalar[pl.TASK_ID]:
        max_tiles = pl.min(PLAN_ROWS, (max_routes + N_LOCAL * (ROW_TILE - 1) + ROW_TILE - 1) // ROW_TILE)
        tile_plan = pl.create_tensor([PLAN_ROWS, 4], dtype=pl.INT32)
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_hbg_expert_plan", deps=[packed_tid]) as layout_tid:
            for tile in pl.range(max_tiles):
                for field in pl.range(4):
                    pl.write(tile_plan, [tile, field], pl.cast(0, pl.INT32))
            plan_row = pl.cast(0, pl.INDEX)
            grouped_base = pl.cast(0, pl.INDEX)
            for expert in pl.range(N_LOCAL):
                rows = pl.cast(pl.read(expert_counts, [expert, 0]), pl.INDEX)
                for row in pl.range(0, rows, ROW_TILE):
                    pl.write(tile_plan, [plan_row, 0], pl.cast(expert, pl.INT32))
                    pl.write(tile_plan, [plan_row, 1], pl.cast(grouped_base + row, pl.INT32))
                    pl.write(tile_plan, [plan_row, 2], pl.cast(pl.min(ROW_TILE, rows - row), pl.INT32))
                    plan_row = plan_row + 1
                grouped_base = grouped_base + ((rows + ROW_TILE - 1) // ROW_TILE) * ROW_TILE
        # Two independent staging slots keep adjacent M16 tiles in flight.
        # A slot cannot be overwritten until its previous weighted store is
        # complete, including predicated-off tiles. HBG otherwise retains one
        # full staging set per candidate tile until the forward ends.
        w13_tile_i32_workspace = pl.create_tensor([2, ROW_TILE, 2 * MOE_INTER], dtype=pl.INT32)
        h_tile_fp32_workspace = pl.create_tensor([2, ROW_TILE, MOE_INTER], dtype=pl.FP32)
        h_tile_i8_workspace = pl.create_tensor([2, ROW_TILE, MOE_INTER], dtype=pl.INT8)
        h_tile_scale_dq_workspace = pl.create_tensor([2, ROW_TILE, 1], dtype=pl.FP32)
        y_i32_workspace = pl.create_tensor([2, ROW_TILE, D], dtype=pl.INT32)
        slot_tids = pl.array.create(2, pl.TASK_ID)
        slot_tids[0] = layout_tid
        slot_tids[1] = layout_tid
        for tile in pl.range(max_tiles):
            slot = tile % 2
            previous_tile_tid = slot_tids[slot]
            with pl.scope():
                tile_tid = expert_tile(
                    expert_x, expert_scale, routed_w1, routed_w1_scale,
                    routed_w3, routed_w3_scale, routed_w2, routed_w2_scale,
                    expert_y, tile_plan,
                    w13_tile_i32_workspace[slot],
                    h_tile_fp32_workspace[slot],
                    h_tile_i8_workspace[slot],
                    h_tile_scale_dq_workspace[slot],
                    y_i32_workspace[slot],
                    tile, previous_tile_tid,
                )
                slot_tids[slot] = tile_tid
        # Each slot depends on its previous tile, so its tail covers the whole chain.
        return pl.system.task_dummy(deps=[slot_tids])

    return grouped_hbg


# === Prefill MoE dispatch ===================================================
def make_prefill_moe(layout: PrefillMoELayout, *, offload: bool = False):
    """Build prefill MoE for the caller's transport capacity and weight storage."""
    check_prefill_moe_slab(layout.tokens)
    T = layout.tokens
    SOURCE_PACK_BLOCKS = 48 if layout.tokens >= 1024 else N_RANKS
    RESORT_BLOCKS_PER_EXPERT = 8 if layout.tokens >= 1024 else 1
    COUNT_TOKEN_TILE = min(layout.tokens, 128)
    COUNT_SHARDS = (layout.tokens + COUNT_TOKEN_TILE - 1) // COUNT_TOKEN_TILE
    DISPATCH_ROW_TILE = 16 if layout.tokens >= 512 else 1
    REVERSE_ROW_TILE = 16 if layout.tokens >= 512 else 1
    PREFILL_MOE_ROUTES_PER_SRC = layout.routes_per_source
    PREFILL_MOE_PEER_CAP = layout.routes_per_source
    PREFILL_MOE_TOTAL_CAP = layout.total_capacity
    PREFILL_MOE_GROUPED_TOTAL_CAP = layout.grouped_capacity
    GROUP_WORKSPACE_ROWS = PREFILL_MOE_GROUPED_TOTAL_CAP if PREFILL_HOST_PLAN else 1
    PREFILL_MOE_SEND_SCALE_PAD = 16  # one 64-byte line per independently packed row
    prefill_expert_grouped = make_prefill_expert_grouped(layout.grouped_capacity)
    prefill_expert_grouped_hbg = make_prefill_expert_grouped_hbg(layout.grouped_capacity)

    @pl.jit.inline
    def prefill_moe_dispatch(
        indices: pl.Tensor[[T, TOPK], pl.INT32],
        x_norm_i8: pl.Tensor[[T, D], pl.INT8],
        x_norm_scale: pl.Tensor[[T, 1], pl.FP32],
        weights: pl.Tensor[[T, TOPK], pl.FP32],
        # Receiver-side expert-major slabs start on private 16-row boundaries.
        expert_x_out: pl.Tensor[[PREFILL_MOE_GROUPED_TOTAL_CAP, D], pl.INT8],
        expert_scale_out: pl.Tensor[[PREFILL_MOE_GROUPED_TOTAL_CAP, PREFILL_MOE_EXPERT_SCALE_PAD], pl.FP32],
        expert_counts_out: pl.Tensor[[N_LOCAL, 1], pl.INT32],
        recv_expert_counts_out: pl.Tensor[[N_RANKS, N_LOCAL], pl.INT32],
        # Source-side state retained for the reverse exchange/combine. Routing
        # weights travel in the existing padded FP32 scale payload's column one.
        send_counts_out: pl.Tensor[[N_RANKS, 1], pl.INT32],
        route_to_packed_out: pl.Tensor[[PREFILL_MOE_ROUTES_PER_SRC, PREFILL_MOE_ROUTE_MAP_PAD], pl.INT32],
        # Counts and the INT8/FP32 payload rails use independent transport windows.
        # The scale rail shares the payload's credit bank, so it needs no signal of
        # its own.
        count_target: pld.DistributedTensor[[N_RANKS, N_LOCAL], pl.INT32],
        count_signal: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
        x_target: pld.DistributedTensor[[PREFILL_MOE_TOTAL_CAP, D], pl.INT8],
        x_signal: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
        scale_target: pld.DistributedTensor[[PREFILL_MOE_TOTAL_CAP, PREFILL_MOE_SCALE_PAD], pl.FP32],
        num_tokens: pl.Scalar[pl.INT32],
        prior_dep: pl.Scalar[pl.TASK_ID],
        # Monotonic per-forward epoch for the manual transport's barriers, shared
        # with the reverse exchange's convention.
        epoch: pl.Scalar[pl.INT32],
    ) -> pl.Scalar[pl.TASK_ID]:
        """Count/payload dispatch with MTP FP32 routing weights and expert re-sort.

        Stable destination/expert packing plus the exchanged ``[source, expert]``
        count matrix makes expert-id and route-id payload rails unnecessary.  The
        payload carries INT8 hidden rows, FP32 dequant scales, and routing weights.
        ``route_to_packed_out`` stays on the source for the reverse combine.
        """

        send_expert_counts = pl.create_tensor([N_RANKS, N_LOCAL], dtype=pl.INT32, manual_dep=True)

        # Source routes are packed contiguously across destinations. Receive
        # windows retain one worst-case lane per source for dropless routing.
        x_send = pl.create_tensor([PREFILL_MOE_ROUTES_PER_SRC, D], dtype=pl.INT8, manual_dep=True)
        scale_send = pl.create_tensor(
            [PREFILL_MOE_ROUTES_PER_SRC, PREFILL_MOE_SEND_SCALE_PAD],
            dtype=pl.FP32,
            manual_dep=True,
        )

        # Each shard owns a consecutive token range and a disjoint count row.
        partial_counts = pl.create_tensor([COUNT_SHARDS, N_RANKS * N_LOCAL], dtype=pl.INT32)
        packed_offsets = pl.create_tensor([COUNT_SHARDS + 1, N_RANKS * N_LOCAL], dtype=pl.INT32)
        count_workers = pl.min(pl.cast(COUNT_SHARDS, pl.INT32), pl.system.available_aiv_count())
        with pl.spmd(count_workers, name_hint="prefill_moe_route_count", allow_early_resolve=True) as partial_count_tid:
            count_worker = pl.tile.get_block_idx()
            count_stride = pl.tile.get_block_num()
            active_tokens = pl.min(T, pl.max(pl.cast(num_tokens, pl.INDEX), 0))
            counts = pl.array.create(N_RANKS * N_LOCAL, pl.INT32)
            partial_count_row = pl.tile.full([1, N_RANKS * N_LOCAL], dtype=pl.INT32, value=0)
            for shard in pl.range(count_worker, COUNT_SHARDS, count_stride):
                token_begin = shard * COUNT_TOKEN_TILE
                token_rows = pl.min(COUNT_TOKEN_TILE, pl.max(active_tokens - token_begin, 0))
                for expert_id in pl.range(N_RANKS * N_LOCAL):
                    counts[expert_id] = 0
                if token_rows > 0:
                    route_indices = pl.tile.load(indices, [token_begin, 0], [COUNT_TOKEN_TILE, 8],
                                                 valid_shape=[token_rows, TOPK])
                    for token in pl.range(token_rows):
                        for topk in pl.range(TOPK):
                            route_expert_id = pl.tile.read(route_indices, [token, topk])
                            counts[route_expert_id] = counts[route_expert_id] + 1
                for expert_id in pl.range(N_RANKS * N_LOCAL):
                    pl.tile.write(partial_count_row, [0, expert_id], counts[expert_id])
                pl.tile.store(partial_count_row, [shard, 0], partial_counts)

        # Exclusive prefixes preserve expert-major order and original route order
        # within each expert. The final row records global expert starts.
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_moe_route_prefix",
                   deps=[partial_count_tid], allow_early_resolve=True) as prefix_tid:
            counts_tile = pl.tile.load(partial_counts, [0, 0], [COUNT_SHARDS, N_RANKS * N_LOCAL])
            offsets_tile = pl.tile.full([COUNT_SHARDS + 1, N_RANKS * N_LOCAL], dtype=pl.INT32, value=0)
            packed_prefix = pl.const(0, pl.INT32)
            for dst in pl.range(N_RANKS):
                rank_total = pl.const(0, pl.INT32)
                for local_e in pl.range(N_LOCAL):
                    expert_id = dst * N_LOCAL + local_e
                    pl.tile.write(offsets_tile, [COUNT_SHARDS, expert_id], packed_prefix)
                    expert_total = pl.const(0, pl.INT32)
                    for shard in pl.range(COUNT_SHARDS):
                        pl.tile.write(offsets_tile, [shard, expert_id], packed_prefix)
                        count = pl.tile.read(counts_tile, [shard, expert_id])
                        packed_prefix = packed_prefix + count
                        expert_total = expert_total + count
                    pl.write(send_expert_counts, [dst, local_e], expert_total)
                    rank_total = rank_total + expert_total
                pl.write(send_counts_out, [dst, 0], rank_total)
            pl.tile.store(offsets_tile, [0, 0], packed_offsets)

        with pl.spmd(count_workers, name_hint="prefill_moe_route_positions", deps=[prefix_tid], allow_early_resolve=True) as count_tid:
            pos_worker = pl.tile.get_block_idx()
            pos_stride = pl.tile.get_block_num()
            active_tokens = pl.min(T, pl.max(pl.cast(num_tokens, pl.INDEX), 0))
            expert_starts = pl.tile.load(packed_offsets, [COUNT_SHARDS, 0], [1, N_RANKS * N_LOCAL])
            packed_cursor = pl.array.create(N_RANKS * N_LOCAL, pl.INT32)
            destination_prefix = pl.array.create(N_RANKS, pl.INT32)
            for dst in pl.range(N_RANKS):
                destination_prefix[dst] = pl.tile.read(expert_starts, [0, dst * N_LOCAL])
            for shard in pl.range(pos_worker, COUNT_SHARDS, pos_stride):
                token_begin = shard * COUNT_TOKEN_TILE
                token_rows = pl.min(COUNT_TOKEN_TILE, pl.max(active_tokens - token_begin, 0))
                if token_rows > 0:
                    shard_offsets = pl.tile.load(packed_offsets, [shard, 0], [1, N_RANKS * N_LOCAL])
                    for expert_id in pl.range(N_RANKS * N_LOCAL):
                        packed_cursor[expert_id] = pl.tile.read(shard_offsets, [0, expert_id])
                    route_indices = pl.tile.load(indices, [token_begin, 0], [COUNT_TOKEN_TILE, 8],
                                                 valid_shape=[token_rows, TOPK])
                    route_positions = pl.tile.full([COUNT_TOKEN_TILE * TOPK, PREFILL_MOE_ROUTE_MAP_PAD], dtype=pl.INT32, value=0)
                    for token in pl.range(token_rows):
                        for topk in pl.range(TOPK):
                            route_expert_id = pl.tile.read(route_indices, [token, topk])
                            packed_slot = packed_cursor[route_expert_id]
                            destination = route_expert_id // N_LOCAL
                            return_row = destination * PREFILL_MOE_PEER_CAP + packed_slot - destination_prefix[destination]
                            pl.tile.write(route_positions, [token * TOPK + topk, 0], packed_slot)
                            pl.tile.write(route_positions, [token * TOPK + topk, 1], pl.cast(return_row, pl.INT32))
                            packed_cursor[route_expert_id] = packed_slot + 1
                    valid_positions = pl.set_validshape(route_positions, token_rows * TOPK, PREFILL_MOE_ROUTE_MAP_PAD)
                    pl.tile.store(valid_positions, [token_begin * TOPK, 0], route_to_packed_out)

        # Pack complete tokens into padded expert-major route rows.
        pack_workers = pl.min(pl.cast(SOURCE_PACK_BLOCKS, pl.INT32), pl.system.available_aiv_count())
        with pl.spmd(
            pack_workers,
            name_hint="prefill_moe_dispatch_pack",
            deps=[count_tid],
            allow_early_resolve=True,
        ) as pack_tid:
            pack_block = pl.tile.get_block_idx()
            pack_stride = pl.tile.get_block_num()
            active_tokens = pl.cast(num_tokens, pl.INDEX)
            if active_tokens < 0:
                active_tokens = pl.cast(0, pl.INDEX)
            if active_tokens > T:
                active_tokens = pl.cast(T, pl.INDEX)
            scale_row = pl.tile.full([1, PREFILL_MOE_SEND_SCALE_PAD], dtype=pl.FP32, value=0.0)
            route_map_row = pl.tile.full([1, PREFILL_MOE_ROUTE_MAP_PAD], dtype=pl.INT32, value=0)
            for token in pl.range(pack_block, active_tokens, pack_stride):
                hidden_row = x_norm_i8[token:token + 1, :]
                token_scale = pl.read(x_norm_scale, [token, 0])
                for topk in pl.range(TOPK):
                    route = token * TOPK + topk
                    packed_slot = pl.read(route_to_packed_out, [route, 0])
                    packed_row = pl.cast(packed_slot, pl.INDEX)
                    x_send[packed_row:packed_row + 1, :] = hidden_row
                    pl.tile.write(scale_row, [0, 0], token_scale)
                    pl.tile.write(scale_row, [0, 1], pl.read(weights, [token, topk]))
                    pl.tile.store(scale_row, [packed_row, 0], scale_send)
                    pl.tile.write(route_map_row, [0, 0], packed_slot)
                    pl.tile.write(route_map_row, [0, 1], pl.read(route_to_packed_out, [route, 1]))
                    pl.tile.store(route_map_row, [route, 0], route_to_packed_out)

        # Counts and both payload rails ride the same hand-written transport the
        # reverse exchange uses: per-destination puts into the peer's own lane,
        # then a monotonic-epoch notify/wait. Serialize count -> payload like
        # Recipes: besides providing the authoritative receive splits, completing
        # the small count exchange before the payload prevents its scalar consumer
        # from racing a capacity-sized payload rail on CP8.
        with pl.at(
            level=pl.Level.CORE_GROUP,
            name_hint="prefill_moe_dispatch_count_exchange",
            # prior_dep (the caller's attention-done anchor) transitively
            # post-dominates the PREVIOUS layer's combine on this rank. Without it
            # the scheduler may start this layer's exchange on the shared
            # count/payload signal banks while the previous layer's credit barrier
            # is still in flight on a peer — a cross-rank deadlock invisible to
            # local dataflow (cf. #1076).
            deps=[count_tid, prior_dep],
        ) as count_exchange_tid:
            my_rank = pld.system.rank(pld.system.get_comm_ctx(count_target))
            count_row = pl.tile.full([1, N_LOCAL], dtype=pl.INT32, value=0)
            for dest in pl.range(N_RANKS):
                for local_e in pl.range(N_LOCAL):
                    pl.tile.write(count_row, [0, local_e], pl.read(send_expert_counts, [dest, local_e]))
                pld.tile.remote_store(count_row, target=count_target, peer=dest, offsets=[my_rank, 0])
                if dest != my_rank:
                    pld.system.notify(
                        target=count_signal,
                        peer=dest,
                        offsets=[my_rank, 0],
                        value=1,
                        op=pld.NotifyOp.AtomicAdd,
                    )
            for src in pl.range(N_RANKS):
                if src != my_rank:
                    pld.system.wait(signal=count_signal, offsets=[src, 0], expected=epoch, cmp=pld.WaitCmp.Ge)

            for local_e in pl.range(N_LOCAL):
                expert_total = pl.const(0, pl.INT32)
                for src in pl.range(N_RANKS):
                    count = pl.read(count_target, [src, local_e])
                    pl.write(recv_expert_counts_out, [src, local_e], count)
                    expert_total = expert_total + count
                pl.write(expert_counts_out, [local_e, 0], expert_total)

        # Four disjoint row streams per destination push payload and scale.
        # All streams finish before the shared notify. The scale rail rides the
        # same credit as the payload: it is stored before the notify in program
        # order, exactly as dispatch()'s aux/route rails ride data_arrived.
        payload_total_blocks = N_RANKS * 4
        payload_workers = pl.min(pl.cast(payload_total_blocks, pl.INT32), pl.system.available_aiv_count())
        with pl.spmd(
            payload_workers,
            name_hint="prefill_moe_dispatch_payload_put",
            deps=[pack_tid, count_exchange_tid],
            allow_early_resolve=False,
        ) as payload_put_tid:
            payload_worker = pl.tile.get_block_idx()
            payload_stride = pl.tile.get_block_num()
            my_rank = pld.system.rank(pld.system.get_comm_ctx(x_target))
            dst_base = pl.cast(my_rank, pl.INDEX) * PREFILL_MOE_PEER_CAP
            for transfer_block in pl.range(payload_worker, payload_total_blocks, payload_stride):
                dest = transfer_block // 4
                row_group = transfer_block % 4
                n_rows = pl.cast(pl.read(send_counts_out, [dest, 0]), pl.INDEX)
                if n_rows < 0:
                    n_rows = pl.cast(0, pl.INDEX)
                if n_rows > PREFILL_MOE_PEER_CAP:
                    n_rows = pl.cast(PREFILL_MOE_PEER_CAP, pl.INDEX)
                src_base = pl.cast(0, pl.INDEX)
                for prior_dst in pl.range(dest):
                    src_base = src_base + pl.cast(pl.read(send_counts_out, [prior_dst, 0]), pl.INDEX)
                full_rows = (n_rows // DISPATCH_ROW_TILE) * DISPATCH_ROW_TILE
                for row in pl.range(row_group * DISPATCH_ROW_TILE, full_rows, 4 * DISPATCH_ROW_TILE):
                    pld.tensor.put(
                        dst=x_target,
                        peer=dest,
                        src=x_send,
                        dst_offsets=[dst_base + row, 0],
                        src_offsets=[src_base + row, 0],
                        shape=[DISPATCH_ROW_TILE, D],
                    )
                    pld.tensor.put(
                        dst=scale_target,
                        peer=dest,
                        src=scale_send,
                        dst_offsets=[dst_base + row, 0],
                        src_offsets=[src_base + row, 0],
                        shape=[DISPATCH_ROW_TILE, PREFILL_MOE_SCALE_PAD],
                    )
                for row in pl.range(full_rows + row_group, n_rows, 4):
                    pld.tensor.put(
                        dst=x_target,
                        peer=dest,
                        src=x_send,
                        dst_offsets=[dst_base + row, 0],
                        src_offsets=[src_base + row, 0],
                        shape=[1, D],
                    )
                    pld.tensor.put(
                        dst=scale_target,
                        peer=dest,
                        src=scale_send,
                        dst_offsets=[dst_base + row, 0],
                        src_offsets=[src_base + row, 0],
                        shape=[1, PREFILL_MOE_SCALE_PAD],
                    )

        with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_moe_dispatch_payload_wait", deps=[payload_put_tid]) as payload_exchange_tid:
            my_rank = pld.system.rank(pld.system.get_comm_ctx(x_target))
            for peer in pl.range(N_RANKS):
                if peer != my_rank:
                    pld.system.notify(
                        target=x_signal,
                        peer=peer,
                        offsets=[my_rank, 0],
                        value=1,
                        op=pld.NotifyOp.AtomicAdd,
                    )
            for src in pl.range(N_RANKS):
                if src != my_rank:
                    pld.system.wait(signal=x_signal, offsets=[src, 0], expected=epoch, cmp=pld.WaitCmp.Ge)

        # Count-driven copies trim every source block before reading the transport
        # windows. Output order is expert-major, then source-major, preserving the
        # source's token/topk order inside each expert.
        resort_total_blocks = N_LOCAL * RESORT_BLOCKS_PER_EXPERT
        resort_workers = pl.min(pl.cast(resort_total_blocks, pl.INT32), pl.system.available_aiv_count())
        with pl.spmd(
            resort_workers,
            name_hint="prefill_moe_dispatch_resort",
            deps=[count_exchange_tid, payload_exchange_tid],
            allow_early_resolve=False,
        ) as resort_tid:
            worker = pl.tile.get_block_idx()
            resort_stride = pl.tile.get_block_num()
            expert_scale_row = pl.tile.full([1, PREFILL_MOE_EXPERT_SCALE_PAD], dtype=pl.FP32, value=0.0)
            for resort_block in pl.range(worker, resort_total_blocks, resort_stride):
                resort_local_e = resort_block // RESORT_BLOCKS_PER_EXPERT
                resort_row_group = resort_block % RESORT_BLOCKS_PER_EXPERT
                if pl.read(expert_counts_out, [resort_local_e, 0]) > 0:
                    expert_base = pl.cast(0, pl.INDEX)
                    for prior_e in pl.range(resort_local_e):
                        prior_rows = pl.cast(pl.read(expert_counts_out, [prior_e, 0]), pl.INDEX)
                        prior_tiles = (prior_rows + PREFILL_MOE_GROUPED_EXPERT_TILE - 1) // PREFILL_MOE_GROUPED_EXPERT_TILE
                        expert_base = expert_base + prior_tiles * PREFILL_MOE_GROUPED_EXPERT_TILE

                    source_prefix = pl.cast(0, pl.INDEX)
                    for resort_src in pl.range(N_RANKS):
                        source_expert_base = pl.cast(0, pl.INDEX)
                        for prior_e in pl.range(resort_local_e):
                            source_expert_base = source_expert_base + pl.cast(
                                pl.read(recv_expert_counts_out, [resort_src, prior_e]),
                                pl.INDEX,
                            )
                        resort_n_rows = pl.cast(pl.read(recv_expert_counts_out, [resort_src, resort_local_e]), pl.INDEX)
                        input_base = resort_src * PREFILL_MOE_PEER_CAP + source_expert_base
                        output_base = expert_base + source_prefix
                        resort_full_rows = (resort_n_rows // 16) * 16
                        for resort_row in pl.range(resort_row_group * 16, resort_full_rows, RESORT_BLOCKS_PER_EXPERT * 16):
                            input_row = input_base + resort_row
                            output_row = output_base + resort_row
                            expert_x_out[output_row : output_row + 16, :] = x_target[input_row : input_row + 16, :]
                            for inner in pl.range(16):
                                pl.tile.write(expert_scale_row, [0, 0], pl.read(scale_target, [input_row + inner, 0]))
                                pl.tile.write(expert_scale_row, [0, 1], pl.read(scale_target, [input_row + inner, 1]))
                                pl.tile.store(expert_scale_row, [output_row + inner, 0], expert_scale_out)
                        for resort_row in pl.range(resort_full_rows + resort_row_group, resort_n_rows, RESORT_BLOCKS_PER_EXPERT):
                            input_row = input_base + resort_row
                            output_row = output_base + resort_row
                            expert_x_out[output_row : output_row + 1, :] = x_target[input_row : input_row + 1, :]
                            pl.tile.write(expert_scale_row, [0, 0], pl.read(scale_target, [input_row, 0]))
                            pl.tile.write(expert_scale_row, [0, 1], pl.read(scale_target, [input_row, 1]))
                            pl.tile.store(expert_scale_row, [output_row, 0], expert_scale_out)
                        source_prefix = source_prefix + resort_n_rows

                    expert_rows = pl.cast(pl.read(expert_counts_out, [resort_local_e, 0]), pl.INDEX)
                    expert_tiles = (expert_rows + PREFILL_MOE_GROUPED_EXPERT_TILE - 1) // PREFILL_MOE_GROUPED_EXPERT_TILE
                    aligned_rows = expert_tiles * PREFILL_MOE_GROUPED_EXPERT_TILE
                    zero_x = pl.cast(pl.full([1, D], dtype=pl.FP16, value=0.0), pl.INT8, mode="trunc")
                    zero_scale = pl.full([1, PREFILL_MOE_EXPERT_SCALE_PAD], dtype=pl.FP32, value=0.0)
                    for resort_row in pl.range(expert_rows + resort_row_group, aligned_rows, RESORT_BLOCKS_PER_EXPERT):
                        output_row = expert_base + resort_row
                        expert_x_out[output_row : output_row + 1, :] = zero_x
                        expert_scale_out[output_row : output_row + 1, :] = zero_scale

        return resort_tid


    @pl.jit.inline
    def _prefill_moe_reverse_exchange(
        expert_y: pl.Tensor[[PREFILL_MOE_GROUPED_TOTAL_CAP, D], pl.BF16],
        expert_counts: pl.Tensor[[N_LOCAL, 1], pl.INT32],
        recv_expert_counts: pl.Tensor[[N_RANKS, N_LOCAL], pl.INT32],
        reverse_target: pld.DistributedTensor[[PREFILL_MOE_TOTAL_CAP, D], pl.BF16],
        reverse_signal: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
        reverse_send_counts: pl.Tensor[[N_RANKS, 1], pl.INT32],
        epoch: pl.Scalar[pl.INT32],
        expert_tid: pl.Scalar[pl.TASK_ID],
        counts_tid: pl.Scalar[pl.TASK_ID],
    ) -> pl.Scalar[pl.TASK_ID]:
        # Disjoint source/expert spans share one completion TaskId.
        # The existing notify/wait runs only after all payload blocks finish.
        # pypto all_to_all_v sizes its transfer by the runtime row count, and a
        # partial extent deadlocks 8 ranks under skewed counts (pypto#2536).
        reverse_total_blocks = N_RANKS * N_LOCAL
        reverse_workers = pl.min(pl.cast(reverse_total_blocks, pl.INT32), pl.system.available_aiv_count())
        with pl.spmd(
            reverse_workers,
            name_hint="prefill_moe_combine_y_put",
            deps=[expert_tid, counts_tid],
            allow_early_resolve=False,
        ) as reverse_put_tid:
            worker = pl.tile.get_block_idx()
            reverse_stride = pl.tile.get_block_num()
            my_rank = pld.system.rank(pld.system.get_comm_ctx(reverse_target))
            dst_base = pl.cast(my_rank, pl.INDEX) * PREFILL_MOE_PEER_CAP
            for transfer_block in pl.range(worker, reverse_total_blocks, reverse_stride):
                dest = transfer_block // N_LOCAL
                local_e = transfer_block % N_LOCAL
                destination_rows = pl.cast(pl.read(reverse_send_counts, [dest, 0]), pl.INDEX)
                destination_rows = pl.min(PREFILL_MOE_PEER_CAP, pl.max(destination_rows, 0))
                send_prefix = pl.cast(0, pl.INDEX)
                expert_base = pl.cast(0, pl.INDEX)
                for prior_e in pl.range(local_e):
                    send_prefix = send_prefix + pl.cast(pl.read(recv_expert_counts, [dest, prior_e]), pl.INDEX)
                    expert_rows = pl.cast(pl.read(expert_counts, [prior_e, 0]), pl.INDEX)
                    expert_tiles = (expert_rows + PREFILL_MOE_GROUPED_EXPERT_TILE - 1) // PREFILL_MOE_GROUPED_EXPERT_TILE
                    expert_base = expert_base + expert_tiles * PREFILL_MOE_GROUPED_EXPERT_TILE
                source_prefix = pl.cast(0, pl.INDEX)
                for prior_src in pl.range(dest):
                    source_prefix = source_prefix + pl.cast(pl.read(recv_expert_counts, [prior_src, local_e]), pl.INDEX)
                n_rows = pl.cast(pl.read(recv_expert_counts, [dest, local_e]), pl.INDEX)
                n_rows = pl.min(n_rows, pl.max(destination_rows - send_prefix, 0))
                input_base = expert_base + source_prefix
                output_base = dst_base + send_prefix
                bulk_rows = (n_rows // REVERSE_ROW_TILE) * REVERSE_ROW_TILE
                for row in pl.range(0, bulk_rows, REVERSE_ROW_TILE):
                    pld.tensor.put(
                        dst=reverse_target,
                        peer=dest,
                        src=expert_y,
                        dst_offsets=[output_base + row, 0],
                        src_offsets=[input_base + row, 0],
                        shape=[REVERSE_ROW_TILE, D],
                    )
                for row in pl.range(bulk_rows, n_rows):
                    pld.tensor.put(
                        dst=reverse_target,
                        peer=dest,
                        src=expert_y,
                        dst_offsets=[output_base + row, 0],
                        src_offsets=[input_base + row, 0],
                        shape=[1, D],
                    )

        with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_moe_combine_y_wait", deps=[reverse_put_tid]) as reverse_exchange_tid:
            my_rank = pld.system.rank(pld.system.get_comm_ctx(reverse_target))
            for peer in pl.range(N_RANKS):
                if peer != my_rank:
                    pld.system.notify(
                        target=reverse_signal,
                        peer=peer,
                        offsets=[my_rank, 0],
                        value=1,
                        op=pld.NotifyOp.AtomicAdd,
                    )
            for src in pl.range(N_RANKS):
                if src != my_rank:
                    pld.system.wait(signal=reverse_signal, offsets=[src, 0], expected=epoch, cmp=pld.WaitCmp.Ge)
        return reverse_exchange_tid


    @pl.jit.inline
    def prefill_moe_combine(
        expert_y: pl.Tensor[[PREFILL_MOE_GROUPED_TOTAL_CAP, D], pl.BF16],
        expert_counts: pl.Tensor[[N_LOCAL, 1], pl.INT32],
        recv_expert_counts: pl.Tensor[[N_RANKS, N_LOCAL], pl.INT32],
        route_to_packed: pl.Tensor[[PREFILL_MOE_ROUTES_PER_SRC, PREFILL_MOE_ROUTE_MAP_PAD], pl.INT32],
        shared_y: pl.Tensor[[T, D], pl.BF16],
        ffn_out: pl.Tensor[[T, D], pl.BF16],
        reverse_target: pld.DistributedTensor[[PREFILL_MOE_TOTAL_CAP, D], pl.BF16],
        reverse_signal: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
        num_tokens: pl.Scalar[pl.INT32],
        dispatch_tid: pl.Scalar[pl.TASK_ID],
        expert_tid: pl.Scalar[pl.TASK_ID],
        # Monotonic per-forward epoch for the manual transport's barrier (the
        # collective's own barrier is self-clearing and ignores it).
        epoch: pl.Scalar[pl.INT32],
    ) -> pl.Scalar[pl.TASK_ID]:
        """Reverse exchange and MTP combine directly from aligned expert outputs.

        ``expert_y`` has 16-row-aligned expert slabs, source-major within each slab. It is
        sent directly to the rank that routed it, preserving source-major order
        within each destination's fixed peer lane. The source-local route map
        selects already weighted BF16 rows directly from those lanes for the
        final top-k sum. No route or expert metadata crosses EP.
        """

        reverse_send_counts = pl.create_tensor([N_RANKS, 1], dtype=pl.INT32, manual_dep=True)

        # Row count per reverse destination: on an expert rank each destination is
        # one original source, so it receives the sum across this rank's local
        # experts.  The exchange below walks exactly these counts.
        with pl.at(
            level=pl.Level.CORE_GROUP,
            name_hint="prefill_moe_combine_counts",
            deps=[dispatch_tid],
            allow_early_resolve=True,
        ) as reverse_counts_tid:
            for src in pl.range(N_RANKS):
                source_total = pl.const(0, pl.INT32)
                for local_e in pl.range(N_LOCAL):
                    source_total = source_total + pl.read(recv_expert_counts, [src, local_e])
                pl.write(reverse_send_counts, [src, 0], source_total)

        reverse_exchange_tid = _prefill_moe_reverse_exchange(
            expert_y, expert_counts, recv_expert_counts,
            reverse_target, reverse_signal, reverse_send_counts,
            epoch, expert_tid, reverse_counts_tid,
        )

        active_tokens = pl.cast(num_tokens, pl.INDEX)
        if active_tokens < 0:
            active_tokens = pl.cast(0, pl.INDEX)
        if active_tokens > T:
            active_tokens = pl.cast(T, pl.INDEX)

        # Match ordinary MTP combine: add shared and already weighted BF16 expert
        # rows in FP32 in top-k order, then round the final sum to BF16.
        finalize_blocks = T // PREFILL_MOE_FINALIZE_TOKEN_TILE
        finalize_workers = pl.min(pl.cast(finalize_blocks, pl.INT32), pl.system.available_aiv_count())
        with pl.spmd(
            finalize_workers,
            name_hint="prefill_moe_combine_finalize",
            deps=[reverse_exchange_tid],
        ) as finalize_tid:
            finalize_worker = pl.tile.get_block_idx()
            finalize_stride = pl.tile.get_block_num()
            for block in pl.range(finalize_worker, finalize_blocks, finalize_stride):
                token0 = block * PREFILL_MOE_FINALIZE_TOKEN_TILE
                for lane in pl.range(PREFILL_MOE_FINALIZE_TOKEN_TILE):
                    token = token0 + lane
                    if token < active_tokens:
                        acc = pl.cast(shared_y[token : token + 1, :], pl.FP32)
                        for topk in pl.range(TOPK):
                            route = token * TOPK + topk
                            return_row = pl.cast(pl.read(route_to_packed, [route, 1]), pl.INDEX)
                            route_y = pl.cast(reverse_target[return_row : return_row + 1, 0:D], pl.FP32)
                            acc = pl.add(acc, route_y)
                        ffn_out[token : token + 1, :] = pl.cast(acc, pl.BF16, mode="rint")
                    else:
                        ffn_out[token : token + 1, :] = shared_y[token : token + 1, :]

        return finalize_tid

    @pl.jit.inline(auto_scope=False)
    def prefill_moe_offload(
        x_hc: pl.Tensor[[T, HC_MULT, D], pl.FP32],
        hc_ffn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
        hc_ffn_scale: pl.Tensor[[3], pl.FP32],
        hc_ffn_base: pl.Tensor[[MIX_HC], pl.FP32],
        norm_w: pl.Tensor[[D], pl.BF16],
        gate_w: pl.Tensor[[N_EXPERTS_GLOBAL, D], pl.FP32],
        gate_bias: pl.Tensor[[N_EXPERTS_GLOBAL], pl.FP32],
        tid2eid: pl.Tensor[[VOCAB, TOPK], pl.INT32],
        input_ids: pl.Tensor[[T], pl.INT64],
        routed_w1: pl.Tensor[[N_LOCAL, MOE_INTER, D], pl.INT8, pl.NZ],
        routed_w1_scale: pl.Tensor[[N_LOCAL, MOE_INTER], pl.FP32],
        routed_w3: pl.Tensor[[N_LOCAL, MOE_INTER, D], pl.INT8, pl.NZ],
        routed_w3_scale: pl.Tensor[[N_LOCAL, MOE_INTER], pl.FP32],
        routed_w2: pl.Tensor[[N_LOCAL, D, MOE_INTER], pl.INT8, pl.NZ],
        routed_w2_scale: pl.Tensor[[N_LOCAL, D], pl.FP32],
        shared_w1: pl.Tensor[[MOE_INTER, D], pl.INT8, pl.NZ],
        shared_w1_scale: pl.Tensor[[MOE_INTER], pl.FP32],
        shared_w3: pl.Tensor[[MOE_INTER, D], pl.INT8, pl.NZ],
        shared_w3_scale: pl.Tensor[[MOE_INTER], pl.FP32],
        shared_w2: pl.Tensor[[D, MOE_INTER], pl.INT8, pl.NZ],
        shared_w2_scale: pl.Tensor[[D], pl.FP32],
        x_next: pl.Tensor[[T, HC_MULT, D], pl.FP32],
        x_mixed: pl.InOut[pl.Tensor[[T, D], pl.BF16]],
        post_ffn: pl.InOut[pl.Tensor[[T, HC_MULT], pl.FP32]],
        comb_ffn: pl.InOut[pl.Tensor[[T, HC_MULT * HC_MULT], pl.FP32]],
        ffn_out: pl.InOut[pl.Tensor[[T, D], pl.BF16]],
        grouped_x_workspace: pl.Tensor[[GROUP_WORKSPACE_ROWS, D], pl.INT8],
        grouped_scale_workspace: pl.Tensor[[GROUP_WORKSPACE_ROWS, PREFILL_MOE_EXPERT_SCALE_PAD], pl.FP32],
        grouped_y_workspace: pl.Tensor[[GROUP_WORKSPACE_ROWS, D], pl.BF16],
        count_target: pld.DistributedTensor[[N_RANKS, N_LOCAL], pl.INT32],
        count_signal: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
        x_target: pld.DistributedTensor[[PREFILL_MOE_TOTAL_CAP, D], pl.INT8],
        x_signal: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
        scale_target: pld.DistributedTensor[[PREFILL_MOE_TOTAL_CAP, PREFILL_MOE_SCALE_PAD], pl.FP32],
        reverse_target: pld.DistributedTensor[[PREFILL_MOE_TOTAL_CAP, D], pl.BF16],
        reverse_signal: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
        # Caller-owned persistent expert slots and LRU state initialized by initial_expert_cache.
        slot_w1: pl.Tensor[None, pl.INT8, pl.NZ],
        slot_w1_scale: pl.Tensor,
        slot_w3: pl.Tensor[None, pl.INT8, pl.NZ],
        slot_w3_scale: pl.Tensor,
        slot_w2: pl.Tensor[None, pl.INT8, pl.NZ],
        slot_w2_scale: pl.Tensor,
        slot_state: pl.Tensor,
        prior_dep: pl.Scalar[pl.TASK_ID],
        layer_id: pl.Scalar[pl.INT32],
        moe_epoch: pl.Scalar[pl.INT32],
        num_tokens: pl.Scalar[pl.INT32],
        total_request_tokens: pl.Scalar[pl.INT32] = 0,
    ) -> pl.Scalar[pl.TASK_ID]:
        """Run one prefill MoE slab with resident or slot-backed expert weights."""
        hc_pre(x_hc, hc_ffn_fn, hc_ffn_scale, hc_ffn_base, x_mixed, post_ffn, comb_ffn)

        x_norm_i8 = pl.create_tensor([T, D], dtype=pl.INT8)
        x_norm_scale = pl.create_tensor([T, 1], dtype=pl.FP32)
        indices = pl.create_tensor([T, TOPK], dtype=pl.INT32)
        weights = pl.create_tensor([T, TOPK], dtype=pl.FP32)
        if num_tokens > 0:
            prefill_gate(
                x_mixed, norm_w, gate_w, gate_bias, layer_id, num_tokens,
                tid2eid, input_ids, x_norm_i8, x_norm_scale, indices, weights,
            )
        else:
            gate_blocks = T // PREFILL_MOE_GATE_ZERO_TILE
            gate_workers = pl.min(pl.cast(gate_blocks, pl.INT32), pl.system.available_aiv_count())
            with pl.spmd(gate_workers, name_hint="prefill_moe_empty_gate"):
                _x_anchor = pl.read(x_mixed, [0, 0])
                worker = pl.tile.get_block_idx()
                gate_stride = pl.tile.get_block_num()
                zero_x = pl.cast(pl.full([1, D], dtype=pl.FP16, value=0.0), pl.INT8, mode="trunc")
                for block in pl.range(worker, gate_blocks, gate_stride):
                    for lane in pl.range(PREFILL_MOE_GATE_ZERO_TILE):
                        token = block * PREFILL_MOE_GATE_ZERO_TILE + lane
                        x_norm_i8[token : token + 1, 0:D] = zero_x
                        pl.write(x_norm_scale, [token, 0], pl.cast(0.0, pl.FP32))
                        for topk in pl.range(TOPK):
                            pl.write(indices, [token, topk], pl.cast(0, pl.INT32))
                            pl.write(weights, [token, topk], pl.cast(0.0, pl.FP32))

        shared_y = pl.create_tensor([T, D], dtype=pl.BF16)
        prefill_expert_shared(
            x_norm_i8, x_norm_scale, shared_w1, shared_w1_scale, shared_w3, shared_w3_scale,
            shared_w2, shared_w2_scale, shared_y,
        )

        expert_counts = pl.create_tensor([N_LOCAL, 1], dtype=pl.INT32)
        recv_expert_counts = pl.create_tensor([N_RANKS, N_LOCAL], dtype=pl.INT32, manual_dep=True)
        send_counts = pl.create_tensor([N_RANKS, 1], dtype=pl.INT32, manual_dep=True)
        route_to_packed = pl.create_tensor(
            [PREFILL_MOE_ROUTES_PER_SRC, PREFILL_MOE_ROUTE_MAP_PAD], dtype=pl.INT32, manual_dep=True,
        )
        dispatch_completion = pl.create_tensor([1, 8], dtype=pl.INT32)
        if PREFILL_HOST_PLAN:
            grouped_y = pl.reshape(grouped_y_workspace, [PREFILL_MOE_GROUPED_TOTAL_CAP, D])
        else:
            grouped_y = pl.create_tensor([PREFILL_MOE_GROUPED_TOTAL_CAP, D], dtype=pl.BF16)
        dispatch_tids = pl.array.create(1, pl.TASK_ID)
        grouped_expert_tids = pl.array.create(1, pl.TASK_ID)
        with pl.scope():
            if PREFILL_HOST_PLAN:
                grouped_x = pl.reshape(grouped_x_workspace, [PREFILL_MOE_GROUPED_TOTAL_CAP, D])
                grouped_scale = pl.reshape(grouped_scale_workspace, [PREFILL_MOE_GROUPED_TOTAL_CAP, PREFILL_MOE_EXPERT_SCALE_PAD])
            else:
                grouped_x = pl.create_tensor([PREFILL_MOE_GROUPED_TOTAL_CAP, D], dtype=pl.INT8)
                grouped_scale = pl.create_tensor([PREFILL_MOE_GROUPED_TOTAL_CAP, PREFILL_MOE_EXPERT_SCALE_PAD], dtype=pl.FP32)
            with pl.scope():
                dispatch_inner_tid = prefill_moe_dispatch(
                    indices, x_norm_i8, x_norm_scale, weights, grouped_x, grouped_scale,
                    expert_counts, recv_expert_counts, send_counts, route_to_packed,
                    count_target, count_signal, x_target, x_signal, scale_target,
                    num_tokens, prior_dep, moe_epoch,
                )
                with pl.at(
                    level=pl.Level.CORE_GROUP, name_hint="prefill_dispatch_completion",
                    deps=[dispatch_inner_tid], allow_early_resolve=False,
                ):
                    dispatch_completion[0:1, :] = pl.full([1, 8], dtype=pl.INT32, value=1)
            with pl.at(
                level=pl.Level.CORE_GROUP, name_hint="prefill_dispatch_ready", allow_early_resolve=False,
            ) as dispatch_ready_tid:
                _completed = pl.read(dispatch_completion, [0, 0])
            dispatch_tids[0] = dispatch_ready_tid
            if offload:
                slot_map = pl.create_tensor([N_LOCAL, 1], dtype=pl.INT32)
                supply_experts(
                    expert_counts, layer_id, dispatch_ready_tid,
                    routed_w1, routed_w1_scale, routed_w3, routed_w3_scale, routed_w2, routed_w2_scale,
                    slot_w1, slot_w1_scale, slot_w3, slot_w3_scale, slot_w2, slot_w2_scale,
                    slot_state, slot_map, N_LOCAL, D, MOE_INTER,
                )
                compute_finished = prefill_expert_grouped(
                    grouped_x, grouped_scale, expert_counts,
                    slot_w1, slot_w1_scale, slot_w3, slot_w3_scale, slot_w2, slot_w2_scale,
                    grouped_y, slot_map, False,
                )
                grouped_expert_tids[0] = finish_slots(slot_state, compute_finished)
            elif PREFILL_HOST_PLAN:
                grouped_expert_tids[0] = prefill_expert_grouped_hbg(
                    grouped_x, grouped_scale, expert_counts,
                    routed_w1, routed_w1_scale, routed_w3, routed_w3_scale,
                    routed_w2, routed_w2_scale, grouped_y,
                    total_request_tokens * TOPK, dispatch_ready_tid,
                )
            else:
                grouped_expert_tids[0] = prefill_expert_grouped(
                    grouped_x, grouped_scale, expert_counts,
                    routed_w1, routed_w1_scale, routed_w3, routed_w3_scale,
                    routed_w2, routed_w2_scale, grouped_y, expert_counts, True,
                )

        dispatch_tid = pl.system.task_dummy(deps=[dispatch_tids])
        grouped_expert_tid = pl.system.task_dummy(deps=[grouped_expert_tids])

        # Reverse exchange consumes the live rows of the aligned expert output.
        with pl.scope():
            prefill_moe_combine(
                grouped_y, expert_counts, recv_expert_counts, route_to_packed, shared_y, ffn_out,
                reverse_target, reverse_signal, num_tokens, dispatch_tid, grouped_expert_tid, moe_epoch,
            )

        hc_post_prefill(ffn_out, x_hc, post_ffn, comb_ffn, x_next, pl.const(T, pl.INT32))
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_moe_grouped_complete", allow_early_resolve=False) as completion_tid:
            # The RAW edge on x_next joins the HC-post SPMD before exposing a
            # reusable completion token to the enclosing production forward.
            _completion_anchor = pl.read(x_next, [0, 0, 0])
        return completion_tid

    if not offload:
        @pl.jit.inline(auto_scope=False)
        def prefill_moe(
            x_hc: pl.Tensor[[T, HC_MULT, D], pl.FP32],
            hc_ffn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
            hc_ffn_scale: pl.Tensor[[3], pl.FP32],
            hc_ffn_base: pl.Tensor[[MIX_HC], pl.FP32],
            norm_w: pl.Tensor[[D], pl.BF16],
            gate_w: pl.Tensor[[N_EXPERTS_GLOBAL, D], pl.FP32],
            gate_bias: pl.Tensor[[N_EXPERTS_GLOBAL], pl.FP32],
            tid2eid: pl.Tensor[[VOCAB, TOPK], pl.INT32],
            input_ids: pl.Tensor[[T], pl.INT64],
            routed_w1: pl.Tensor[[N_LOCAL, MOE_INTER, D], pl.INT8, pl.NZ],
            routed_w1_scale: pl.Tensor[[N_LOCAL, MOE_INTER], pl.FP32],
            routed_w3: pl.Tensor[[N_LOCAL, MOE_INTER, D], pl.INT8, pl.NZ],
            routed_w3_scale: pl.Tensor[[N_LOCAL, MOE_INTER], pl.FP32],
            routed_w2: pl.Tensor[[N_LOCAL, D, MOE_INTER], pl.INT8, pl.NZ],
            routed_w2_scale: pl.Tensor[[N_LOCAL, D], pl.FP32],
            shared_w1: pl.Tensor[[MOE_INTER, D], pl.INT8, pl.NZ],
            shared_w1_scale: pl.Tensor[[MOE_INTER], pl.FP32],
            shared_w3: pl.Tensor[[MOE_INTER, D], pl.INT8, pl.NZ],
            shared_w3_scale: pl.Tensor[[MOE_INTER], pl.FP32],
            shared_w2: pl.Tensor[[D, MOE_INTER], pl.INT8, pl.NZ],
            shared_w2_scale: pl.Tensor[[D], pl.FP32],
            x_next: pl.Tensor[[T, HC_MULT, D], pl.FP32],
            # Caller-owned, layer-reused workspaces.  The multi-layer forward keeps
            # these resident, matching the DSpark prefill ownership contract instead
            # of allocating capacity-sized tensors in every per-layer scope.
            x_mixed: pl.InOut[pl.Tensor[[T, D], pl.BF16]],
            post_ffn: pl.InOut[pl.Tensor[[T, HC_MULT], pl.FP32]],
            comb_ffn: pl.InOut[pl.Tensor[[T, HC_MULT * HC_MULT], pl.FP32]],
            ffn_out: pl.InOut[pl.Tensor[[T, D], pl.BF16]],
            grouped_x_workspace: pl.Tensor[[GROUP_WORKSPACE_ROWS, D], pl.INT8],
            grouped_scale_workspace: pl.Tensor[[GROUP_WORKSPACE_ROWS, PREFILL_MOE_EXPERT_SCALE_PAD], pl.FP32],
            grouped_y_workspace: pl.Tensor[[GROUP_WORKSPACE_ROWS, D], pl.BF16],
            count_target: pld.DistributedTensor[[N_RANKS, N_LOCAL], pl.INT32],
            count_signal: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
            x_target: pld.DistributedTensor[[PREFILL_MOE_TOTAL_CAP, D], pl.INT8],
            x_signal: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
            scale_target: pld.DistributedTensor[[PREFILL_MOE_TOTAL_CAP, PREFILL_MOE_SCALE_PAD], pl.FP32],
            reverse_target: pld.DistributedTensor[[PREFILL_MOE_TOTAL_CAP, D], pl.BF16],
            reverse_signal: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
            prior_dep: pl.Scalar[pl.TASK_ID],
            layer_id: pl.Scalar[pl.INT32],
            # 1-based MoE call id within this forward, like the decode path's moe_epoch:
            # the reverse exchange waits for `>= moe_epoch` credits on a window shared
            # by every call, so it counts calls, not layers.
            moe_epoch: pl.Scalar[pl.INT32],
            num_tokens: pl.Scalar[pl.INT32],
            total_request_tokens: pl.Scalar[pl.INT32],
        ) -> pl.Scalar[pl.TASK_ID]:
            """Run one production prefill MoE slab."""
            return prefill_moe_offload(
                x_hc, hc_ffn_fn, hc_ffn_scale, hc_ffn_base,
                norm_w, gate_w, gate_bias, tid2eid, input_ids,
                routed_w1, routed_w1_scale, routed_w3, routed_w3_scale,
                routed_w2, routed_w2_scale,
                shared_w1, shared_w1_scale, shared_w3, shared_w3_scale,
                shared_w2, shared_w2_scale, x_next,
                x_mixed, post_ffn, comb_ffn, ffn_out,
                grouped_x_workspace, grouped_scale_workspace, grouped_y_workspace,
                count_target, count_signal, x_target, x_signal,
                scale_target, reverse_target, reverse_signal,
                # Reuse resident tensors for the unused slot parameters.
                routed_w1, routed_w1_scale, routed_w3, routed_w3_scale,
                routed_w2, routed_w2_scale, tid2eid,
                prior_dep, layer_id, moe_epoch, num_tokens, total_request_tokens,
            )

        return prefill_moe

    return prefill_moe_offload


# === Standalone test =========================================================
MOE_EPOCH = 1
PREFILL_MOE_LAYOUT = PrefillMoELayout(T)
PREFILL_MOE_ROUTES_PER_SRC = PREFILL_MOE_LAYOUT.routes_per_source
PREFILL_MOE_TOTAL_CAP = PREFILL_MOE_LAYOUT.total_capacity
PREFILL_MOE_GROUPED_TOTAL_CAP = PREFILL_MOE_LAYOUT.grouped_capacity
PREFILL_MOE_GROUP_WORK_ROWS = PREFILL_MOE_GROUPED_TOTAL_CAP if PREFILL_HOST_PLAN else 1
prefill_moe = make_prefill_moe(PREFILL_MOE_LAYOUT)
prefill_moe_offload = make_prefill_moe(PREFILL_MOE_LAYOUT, offload=True)


@pl.jit(auto_scope=False)
def prefill_moe_test(
    # model inputs
    x_hc: pl.Tensor[[T, HC_MULT, D], pl.FP32],
    hc_ffn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[3], pl.FP32],
    hc_ffn_base: pl.Tensor[[MIX_HC], pl.FP32],
    norm_w: pl.Tensor[[D], pl.BF16],
    gate_w: pl.Tensor[[N_EXPERTS_GLOBAL, D], pl.FP32],
    gate_bias: pl.Tensor[[N_EXPERTS_GLOBAL], pl.FP32],
    tid2eid: pl.Tensor[[VOCAB, TOPK], pl.INT32],
    input_ids: pl.Tensor[[T], pl.INT64],
    routed_w1: pl.Tensor[[N_LOCAL, MOE_INTER, D], pl.INT8, pl.NZ],
    routed_w1_scale: pl.Tensor[[N_LOCAL, MOE_INTER], pl.FP32],
    routed_w3: pl.Tensor[[N_LOCAL, MOE_INTER, D], pl.INT8, pl.NZ],
    routed_w3_scale: pl.Tensor[[N_LOCAL, MOE_INTER], pl.FP32],
    routed_w2: pl.Tensor[[N_LOCAL, D, MOE_INTER], pl.INT8, pl.NZ],
    routed_w2_scale: pl.Tensor[[N_LOCAL, D], pl.FP32],
    shared_w1: pl.Tensor[[MOE_INTER, D], pl.INT8, pl.NZ],
    shared_w1_scale: pl.Tensor[[MOE_INTER], pl.FP32],
    shared_w3: pl.Tensor[[MOE_INTER, D], pl.INT8, pl.NZ],
    shared_w3_scale: pl.Tensor[[MOE_INTER], pl.FP32],
    shared_w2: pl.Tensor[[D, MOE_INTER], pl.INT8, pl.NZ],
    shared_w2_scale: pl.Tensor[[D], pl.FP32],
    # windows
    count_target: pld.DistributedTensor[[N_RANKS, N_LOCAL], pl.INT32],
    count_signal: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    x_target: pld.DistributedTensor[[PREFILL_MOE_TOTAL_CAP, D], pl.INT8],
    x_signal: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    scale_target: pld.DistributedTensor[[PREFILL_MOE_TOTAL_CAP, PREFILL_MOE_SCALE_PAD], pl.FP32],
    reverse_target: pld.DistributedTensor[[PREFILL_MOE_TOTAL_CAP, D], pl.BF16],
    reverse_signal: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    # final output
    x_next: pl.Out[pl.Tensor[[T, HC_MULT, D], pl.FP32]],
    # scalars last: runtime TaskArgs forbids a tensor arg after a scalar arg.
    layer_id: pl.Scalar[pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
) -> pl.Tensor[[T, HC_MULT, D], pl.FP32]:
    x_mixed = pl.create_tensor([T, D], dtype=pl.BF16)
    post_ffn = pl.create_tensor([T, HC_MULT], dtype=pl.FP32)
    comb_ffn = pl.create_tensor([T, HC_MULT * HC_MULT], dtype=pl.FP32)
    ffn_out = pl.create_tensor([T, D], dtype=pl.BF16)
    grouped_x = pl.create_tensor([PREFILL_MOE_GROUP_WORK_ROWS, D], dtype=pl.INT8)
    grouped_scale = pl.create_tensor([PREFILL_MOE_GROUP_WORK_ROWS, PREFILL_MOE_EXPERT_SCALE_PAD], dtype=pl.FP32)
    grouped_y = pl.create_tensor([PREFILL_MOE_GROUP_WORK_ROWS, D], dtype=pl.BF16)
    completion = pl.create_tensor([1, 1, 8], dtype=pl.FP32)
    with pl.scope():
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_moe_input_ready", allow_early_resolve=False) as input_ready:
            _input_ready = pl.read(x_hc, [0, 0, 0])
        moe_tid = prefill_moe(
            x_hc, hc_ffn_fn, hc_ffn_scale, hc_ffn_base,
            norm_w, gate_w, gate_bias, tid2eid, input_ids,
            routed_w1, routed_w1_scale, routed_w3, routed_w3_scale,
            routed_w2, routed_w2_scale,
            shared_w1, shared_w1_scale, shared_w3, shared_w3_scale,
            shared_w2, shared_w2_scale, x_next,
            x_mixed, post_ffn, comb_ffn, ffn_out,
            grouped_x, grouped_scale, grouped_y,
            count_target, count_signal, x_target, x_signal,
            scale_target, reverse_target, reverse_signal,
            input_ready, layer_id,
            pl.cast(MOE_EPOCH, pl.INT32), num_tokens, num_tokens * N_RANKS,
        )
        with pl.at(
            level=pl.Level.CORE_GROUP, name_hint="prefill_moe_complete",
            deps=[moe_tid], allow_early_resolve=False,
        ):
            completion[0:1, 0:1, 0:8] = pl.slice(x_next, [1, 1, 8], [0, 0, 0])
    clear_prefill_moe_signals(completion, count_signal, x_signal, reverse_signal)
    return x_next


@pl.jit.host
def l3_prefill_moe(
    x_hc: pl.Tensor[[N_RANKS, T, HC_MULT, D], pl.FP32],
    hc_ffn_fn: pl.Array[N_RANKS, pl.Tensor[[MIX_HC, HC_DIM], pl.FP32]],
    hc_ffn_scale: pl.Array[N_RANKS, pl.Tensor[[3], pl.FP32]],
    hc_ffn_base: pl.Array[N_RANKS, pl.Tensor[[MIX_HC], pl.FP32]],
    norm_w: pl.Array[N_RANKS, pl.Tensor[[D], pl.BF16]],
    gate_w: pl.Array[N_RANKS, pl.Tensor[[N_EXPERTS_GLOBAL, D], pl.FP32]],
    gate_bias: pl.Array[N_RANKS, pl.Tensor[[N_EXPERTS_GLOBAL], pl.FP32]],
    tid2eid: pl.Array[N_RANKS, pl.Tensor[[VOCAB, TOPK], pl.INT32]],
    input_ids: pl.Tensor[[N_RANKS, T], pl.INT64],
    routed_w1: pl.Array[N_RANKS, pl.Tensor[[N_LOCAL, MOE_INTER, D], pl.INT8]],
    routed_w1_scale: pl.Array[N_RANKS, pl.Tensor[[N_LOCAL, MOE_INTER], pl.FP32]],
    routed_w3: pl.Array[N_RANKS, pl.Tensor[[N_LOCAL, MOE_INTER, D], pl.INT8]],
    routed_w3_scale: pl.Array[N_RANKS, pl.Tensor[[N_LOCAL, MOE_INTER], pl.FP32]],
    routed_w2: pl.Array[N_RANKS, pl.Tensor[[N_LOCAL, D, MOE_INTER], pl.INT8]],
    routed_w2_scale: pl.Array[N_RANKS, pl.Tensor[[N_LOCAL, D], pl.FP32]],
    shared_w1: pl.Array[N_RANKS, pl.Tensor[[MOE_INTER, D], pl.INT8]],
    shared_w1_scale: pl.Array[N_RANKS, pl.Tensor[[MOE_INTER], pl.FP32]],
    shared_w3: pl.Array[N_RANKS, pl.Tensor[[MOE_INTER, D], pl.INT8]],
    shared_w3_scale: pl.Array[N_RANKS, pl.Tensor[[MOE_INTER], pl.FP32]],
    shared_w2: pl.Array[N_RANKS, pl.Tensor[[D, MOE_INTER], pl.INT8]],
    shared_w2_scale: pl.Array[N_RANKS, pl.Tensor[[D], pl.FP32]],
    x_next: pl.Out[pl.Tensor[[N_RANKS, T, HC_MULT, D], pl.FP32]],
    layer_id: pl.Scalar[pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
):
    count_target_buf = pld.alloc_window_buffer([N_RANKS, N_LOCAL], dtype=pl.INT32)
    count_signal_buf = pld.alloc_window_buffer([N_RANKS, 1], dtype=pl.INT32)
    x_target_buf = pld.alloc_window_buffer([PREFILL_MOE_TOTAL_CAP, D], dtype=pl.INT8)
    x_signal_buf = pld.alloc_window_buffer([N_RANKS, 1], dtype=pl.INT32)
    scale_target_buf = pld.alloc_window_buffer([PREFILL_MOE_TOTAL_CAP, PREFILL_MOE_SCALE_PAD], dtype=pl.FP32)
    reverse_target_buf = pld.alloc_window_buffer([PREFILL_MOE_TOTAL_CAP, D], dtype=pl.BF16)
    reverse_signal_buf = pld.alloc_window_buffer([N_RANKS, 1], dtype=pl.INT32)

    for r in pl.range(pld.world_size()):
        count_target = pld.window(count_target_buf, [N_RANKS, N_LOCAL], dtype=pl.INT32)
        count_signal = pld.window(count_signal_buf, [N_RANKS, 1], dtype=pl.INT32)
        x_target = pld.window(x_target_buf, [PREFILL_MOE_TOTAL_CAP, D], dtype=pl.INT8)
        x_signal = pld.window(x_signal_buf, [N_RANKS, 1], dtype=pl.INT32)
        scale_target = pld.window(scale_target_buf, [PREFILL_MOE_TOTAL_CAP, PREFILL_MOE_SCALE_PAD], dtype=pl.FP32)
        reverse_target = pld.window(reverse_target_buf, [PREFILL_MOE_TOTAL_CAP, D], dtype=pl.BF16)
        reverse_signal = pld.window(reverse_signal_buf, [N_RANKS, 1], dtype=pl.INT32)
        prefill_moe_test(
            x_hc[r], hc_ffn_fn[r], hc_ffn_scale[r], hc_ffn_base[r],
            norm_w[r], gate_w[r], gate_bias[r], tid2eid[r], input_ids[r],
            routed_w1[r], routed_w1_scale[r], routed_w3[r], routed_w3_scale[r],
            routed_w2[r], routed_w2_scale[r],
            shared_w1[r], shared_w1_scale[r], shared_w3[r], shared_w3_scale[r],
            shared_w2[r], shared_w2_scale[r],
            count_target, count_signal, x_target, x_signal, scale_target,
            reverse_target, reverse_signal,
            x_next[r],
            layer_id, num_tokens,
            device=r,
        )


@pl.jit(auto_scope=False)
def prefill_moe_offload_test(
    x_hc: pl.Tensor[[T, HC_MULT, D], pl.FP32],
    hc_ffn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[3], pl.FP32],
    hc_ffn_base: pl.Tensor[[MIX_HC], pl.FP32],
    norm_w: pl.Tensor[[D], pl.BF16],
    gate_w: pl.Tensor[[N_EXPERTS_GLOBAL, D], pl.FP32],
    gate_bias: pl.Tensor[[N_EXPERTS_GLOBAL], pl.FP32],
    tid2eid: pl.Tensor[[VOCAB, TOPK], pl.INT32],
    input_ids: pl.Tensor[[T], pl.INT64],
    routed_w1: pl.Tensor[[N_LOCAL, MOE_INTER, D], pl.INT8, pl.NZ],
    routed_w1_scale: pl.Tensor[[N_LOCAL, MOE_INTER], pl.FP32],
    routed_w3: pl.Tensor[[N_LOCAL, MOE_INTER, D], pl.INT8, pl.NZ],
    routed_w3_scale: pl.Tensor[[N_LOCAL, MOE_INTER], pl.FP32],
    routed_w2: pl.Tensor[[N_LOCAL, D, MOE_INTER], pl.INT8, pl.NZ],
    routed_w2_scale: pl.Tensor[[N_LOCAL, D], pl.FP32],
    shared_w1: pl.Tensor[[MOE_INTER, D], pl.INT8, pl.NZ],
    shared_w1_scale: pl.Tensor[[MOE_INTER], pl.FP32],
    shared_w3: pl.Tensor[[MOE_INTER, D], pl.INT8, pl.NZ],
    shared_w3_scale: pl.Tensor[[MOE_INTER], pl.FP32],
    shared_w2: pl.Tensor[[D, MOE_INTER], pl.INT8, pl.NZ],
    shared_w2_scale: pl.Tensor[[D], pl.FP32],
    count_target: pld.DistributedTensor[[N_RANKS, N_LOCAL], pl.INT32],
    count_signal: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    x_target: pld.DistributedTensor[[PREFILL_MOE_TOTAL_CAP, D], pl.INT8],
    x_signal: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    scale_target: pld.DistributedTensor[[PREFILL_MOE_TOTAL_CAP, PREFILL_MOE_SCALE_PAD], pl.FP32],
    reverse_target: pld.DistributedTensor[[PREFILL_MOE_TOTAL_CAP, D], pl.BF16],
    reverse_signal: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    slot_state: pl.InOut[pl.Tensor],
    x_next: pl.Out[pl.Tensor[[T, HC_MULT, D], pl.FP32]],
    x_next_hit: pl.Out[pl.Tensor[[T, HC_MULT, D], pl.FP32]],
    slot_w1: pl.Out[pl.Tensor[None, pl.INT8, pl.NZ]],
    slot_w1_scale: pl.Out[pl.Tensor],
    slot_w3: pl.Out[pl.Tensor[None, pl.INT8, pl.NZ]],
    slot_w3_scale: pl.Out[pl.Tensor],
    slot_w2: pl.Out[pl.Tensor[None, pl.INT8, pl.NZ]],
    slot_w2_scale: pl.Out[pl.Tensor],
    layer_id: pl.Scalar[pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
):
    x_mixed = pl.create_tensor([T, D], dtype=pl.BF16)
    post_ffn = pl.create_tensor([T, HC_MULT], pl.FP32)
    comb_ffn = pl.create_tensor([T, HC_MULT * HC_MULT], pl.FP32)
    ffn_out = pl.create_tensor([T, D], pl.BF16)
    grouped_x = pl.create_tensor([PREFILL_MOE_GROUP_WORK_ROWS, D], dtype=pl.INT8)
    grouped_scale = pl.create_tensor([PREFILL_MOE_GROUP_WORK_ROWS, PREFILL_MOE_EXPERT_SCALE_PAD], dtype=pl.FP32)
    grouped_y = pl.create_tensor([PREFILL_MOE_GROUP_WORK_ROWS, D], dtype=pl.BF16)
    epoch1_completion = pl.create_tensor([1, 1, 8], dtype=pl.FP32)
    completion = pl.create_tensor([1, 1, 8], dtype=pl.FP32)
    # Epoch 1 fills the cold expert slots; epoch 2 reuses the warm slots.
    with pl.scope():
        with pl.at(
            level=pl.Level.CORE_GROUP, name_hint="prefill_moe_epoch_ready",
            allow_early_resolve=False,
        ) as epoch1_ready:
            _anchor = pl.read(x_hc, [0, 0, 0])
        moe_tid = prefill_moe_offload(
            x_hc, hc_ffn_fn, hc_ffn_scale, hc_ffn_base,
            norm_w, gate_w, gate_bias, tid2eid, input_ids,
            routed_w1, routed_w1_scale, routed_w3, routed_w3_scale,
            routed_w2, routed_w2_scale,
            shared_w1, shared_w1_scale, shared_w3, shared_w3_scale,
            shared_w2, shared_w2_scale, x_next,
            x_mixed, post_ffn, comb_ffn, ffn_out,
            grouped_x, grouped_scale, grouped_y,
            count_target, count_signal, x_target, x_signal,
            scale_target, reverse_target, reverse_signal,
            slot_w1, slot_w1_scale, slot_w3, slot_w3_scale,
            slot_w2, slot_w2_scale, slot_state,
            epoch1_ready, layer_id, pl.cast(1, pl.INT32), num_tokens, num_tokens * N_RANKS,
        )
        with pl.at(
            level=pl.Level.CORE_GROUP, name_hint="prefill_moe_complete",
            deps=[moe_tid], allow_early_resolve=False,
        ):
            epoch1_completion[0:1, 0:1, 0:8] = pl.slice(x_next, [1, 1, 8], [0, 0, 0])

    with pl.scope():
        with pl.at(
            level=pl.Level.CORE_GROUP, name_hint="prefill_moe_epoch_ready",
            allow_early_resolve=False,
        ) as epoch2_ready:
            _anchor = pl.read(epoch1_completion, [0, 0, 0])
        moe_tid = prefill_moe_offload(
            x_hc, hc_ffn_fn, hc_ffn_scale, hc_ffn_base,
            norm_w, gate_w, gate_bias, tid2eid, input_ids,
            routed_w1, routed_w1_scale, routed_w3, routed_w3_scale,
            routed_w2, routed_w2_scale,
            shared_w1, shared_w1_scale, shared_w3, shared_w3_scale,
            shared_w2, shared_w2_scale, x_next_hit,
            x_mixed, post_ffn, comb_ffn, ffn_out,
            grouped_x, grouped_scale, grouped_y,
            count_target, count_signal, x_target, x_signal,
            scale_target, reverse_target, reverse_signal,
            slot_w1, slot_w1_scale, slot_w3, slot_w3_scale,
            slot_w2, slot_w2_scale, slot_state,
            epoch2_ready, layer_id, pl.cast(2, pl.INT32), num_tokens, num_tokens * N_RANKS,
        )
        with pl.at(
            level=pl.Level.CORE_GROUP, name_hint="prefill_moe_complete",
            deps=[moe_tid], allow_early_resolve=False,
        ):
            completion[0:1, 0:1, 0:8] = pl.slice(x_next_hit, [1, 1, 8], [0, 0, 0])
    clear_prefill_moe_signals(completion, count_signal, x_signal, reverse_signal)


@pl.jit.host
def l3_prefill_moe_offload(
    x_hc: pl.Tensor[[N_RANKS, T, HC_MULT, D], pl.FP32],
    hc_ffn_fn: pl.Array[N_RANKS, pl.Tensor[[MIX_HC, HC_DIM], pl.FP32]],
    hc_ffn_scale: pl.Array[N_RANKS, pl.Tensor[[3], pl.FP32]],
    hc_ffn_base: pl.Array[N_RANKS, pl.Tensor[[MIX_HC], pl.FP32]],
    norm_w: pl.Array[N_RANKS, pl.Tensor[[D], pl.BF16]],
    gate_w: pl.Array[N_RANKS, pl.Tensor[[N_EXPERTS_GLOBAL, D], pl.FP32]],
    gate_bias: pl.Array[N_RANKS, pl.Tensor[[N_EXPERTS_GLOBAL], pl.FP32]],
    tid2eid: pl.Array[N_RANKS, pl.Tensor[[VOCAB, TOPK], pl.INT32]],
    input_ids: pl.Tensor[[N_RANKS, T], pl.INT64],
    routed_w1: pl.Array[N_RANKS, pl.Tensor[[N_LOCAL, MOE_INTER, D], pl.INT8]],
    routed_w1_scale: pl.Array[N_RANKS, pl.Tensor[[N_LOCAL, MOE_INTER], pl.FP32]],
    routed_w3: pl.Array[N_RANKS, pl.Tensor[[N_LOCAL, MOE_INTER, D], pl.INT8]],
    routed_w3_scale: pl.Array[N_RANKS, pl.Tensor[[N_LOCAL, MOE_INTER], pl.FP32]],
    routed_w2: pl.Array[N_RANKS, pl.Tensor[[N_LOCAL, D, MOE_INTER], pl.INT8]],
    routed_w2_scale: pl.Array[N_RANKS, pl.Tensor[[N_LOCAL, D], pl.FP32]],
    shared_w1: pl.Array[N_RANKS, pl.Tensor[[MOE_INTER, D], pl.INT8]],
    shared_w1_scale: pl.Array[N_RANKS, pl.Tensor[[MOE_INTER], pl.FP32]],
    shared_w3: pl.Array[N_RANKS, pl.Tensor[[MOE_INTER, D], pl.INT8]],
    shared_w3_scale: pl.Array[N_RANKS, pl.Tensor[[MOE_INTER], pl.FP32]],
    shared_w2: pl.Array[N_RANKS, pl.Tensor[[D, MOE_INTER], pl.INT8]],
    shared_w2_scale: pl.Array[N_RANKS, pl.Tensor[[D], pl.FP32]],
    x_next: pl.Out[pl.Tensor[[N_RANKS, T, HC_MULT, D], pl.FP32]],
    x_next_hit: pl.Out[pl.Tensor[[N_RANKS, T, HC_MULT, D], pl.FP32]],
    slot_w1: pl.Out[pl.Array[N_RANKS, pl.Tensor[[EXPERT_SLOT_COUNT, MOE_INTER, D], pl.INT8]]],
    slot_w1_scale: pl.Out[pl.Array[N_RANKS, pl.Tensor[[EXPERT_SLOT_COUNT, MOE_INTER], pl.FP32]]],
    slot_w3: pl.Out[pl.Array[N_RANKS, pl.Tensor[[EXPERT_SLOT_COUNT, MOE_INTER, D], pl.INT8]]],
    slot_w3_scale: pl.Out[pl.Array[N_RANKS, pl.Tensor[[EXPERT_SLOT_COUNT, MOE_INTER], pl.FP32]]],
    slot_w2: pl.Out[pl.Array[N_RANKS, pl.Tensor[[EXPERT_SLOT_COUNT, D, MOE_INTER], pl.INT8]]],
    slot_w2_scale: pl.Out[pl.Array[N_RANKS, pl.Tensor[[EXPERT_SLOT_COUNT, D], pl.FP32]]],
    slot_state: pl.InOut[pl.Array[N_RANKS, pl.Tensor[[EXPERT_STATE_ROWS, 6], pl.INT32]]],
    layer_id: pl.Scalar[pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
):
    count_target_buf = pld.alloc_window_buffer([N_RANKS, N_LOCAL], dtype=pl.INT32)
    count_signal_buf = pld.alloc_window_buffer([N_RANKS, 1], dtype=pl.INT32)
    x_target_buf = pld.alloc_window_buffer([PREFILL_MOE_TOTAL_CAP, D], dtype=pl.INT8)
    x_signal_buf = pld.alloc_window_buffer([N_RANKS, 1], dtype=pl.INT32)
    scale_target_buf = pld.alloc_window_buffer([PREFILL_MOE_TOTAL_CAP, PREFILL_MOE_SCALE_PAD], dtype=pl.FP32)
    reverse_target_buf = pld.alloc_window_buffer([PREFILL_MOE_TOTAL_CAP, D], dtype=pl.BF16)
    reverse_signal_buf = pld.alloc_window_buffer([N_RANKS, 1], dtype=pl.INT32)

    for r in pl.range(pld.world_size()):
        count_target = pld.window(count_target_buf, [N_RANKS, N_LOCAL], dtype=pl.INT32)
        count_signal = pld.window(count_signal_buf, [N_RANKS, 1], dtype=pl.INT32)
        x_target = pld.window(x_target_buf, [PREFILL_MOE_TOTAL_CAP, D], dtype=pl.INT8)
        x_signal = pld.window(x_signal_buf, [N_RANKS, 1], dtype=pl.INT32)
        scale_target = pld.window(scale_target_buf, [PREFILL_MOE_TOTAL_CAP, PREFILL_MOE_SCALE_PAD], dtype=pl.FP32)
        reverse_target = pld.window(reverse_target_buf, [PREFILL_MOE_TOTAL_CAP, D], dtype=pl.BF16)
        reverse_signal = pld.window(reverse_signal_buf, [N_RANKS, 1], dtype=pl.INT32)
        prefill_moe_offload_test(
            x_hc[r], hc_ffn_fn[r], hc_ffn_scale[r], hc_ffn_base[r],
            norm_w[r], gate_w[r], gate_bias[r], tid2eid[r], input_ids[r],
            routed_w1[r], routed_w1_scale[r], routed_w3[r], routed_w3_scale[r],
            routed_w2[r], routed_w2_scale[r],
            shared_w1[r], shared_w1_scale[r], shared_w3[r], shared_w3_scale[r],
            shared_w2[r], shared_w2_scale[r],
            count_target, count_signal, x_target, x_signal, scale_target,
            reverse_target, reverse_signal,
            slot_state[r], x_next[r], x_next_hit[r],
            slot_w1[r], slot_w1_scale[r], slot_w3[r], slot_w3_scale[r],
            slot_w2[r], slot_w2_scale[r],
            layer_id, num_tokens,
            device=r,
        )


# === Golden + test ==========================================================
def golden_prefill_moe(tensors):
    """Per-rank torch reference: hc_pre, gate, and the shared expert run on each
    source rank; every live route runs its routed expert on the owning rank; the
    top-k rows are summed back onto the source token before hc_post.

    Each routed row's SwiGLU output depends only on that row, so the result is
    invariant to the device's expert-major packing. Rows are packed per
    destination expert in source-major, token/top-k order."""
    import torch

    from hc_pre import golden_hc_pre
    from hc_post import golden_hc_post
    from gate import golden_gate_core
    from expert_shared import golden_expert_shared
    from expert_routed import golden_expert_routed

    T = tensors["x_hc"].shape[1]
    num_tokens = max(0, min(T, int(tensors.get("num_tokens", T))))

    # hc_pre + gate + shared expert on every source rank.
    ranks = []
    for r in range(N_RANKS):
        x_mixed = torch.zeros(T, D, dtype=torch.bfloat16)
        post = torch.zeros(T, HC_MULT, dtype=torch.float32)
        comb = torch.zeros(T, HC_MULT * HC_MULT, dtype=torch.float32)
        golden_hc_pre({
            "x":        tensors["x_hc"][r],
            "hc_fn":    tensors["hc_ffn_fn"][r],
            "hc_scale": tensors["hc_ffn_scale"][r],
            "hc_base":  tensors["hc_ffn_base"][r],
            "x_mixed":  x_mixed,
            "post":     post,
            "comb":     comb,
        })
        x_norm_i8 = torch.zeros(T, D, dtype=torch.int8)
        x_norm_scale = torch.zeros(T, 1, dtype=torch.float32)
        indices = torch.zeros(T, TOPK, dtype=torch.int32)
        weights = torch.zeros(T, TOPK, dtype=torch.float32)
        golden_gate_core({
            "x_mixed":      x_mixed,
            "norm_w":       tensors["norm_w"][r],
            "gate_w":       tensors["gate_w"][r],
            "gate_bias":    tensors["gate_bias"][r],
            "layer_id":     tensors["layer_id"],
            "num_tokens":   tensors["num_tokens"],
            "tid2eid":      tensors["tid2eid"][r],
            "input_ids":    tensors["input_ids"][r],
            "x_norm_i8":    x_norm_i8,
            "x_norm_scale": x_norm_scale,
            "indices":      indices,
            "weights":      weights,
        })
        sh = torch.zeros(T, D, dtype=torch.bfloat16)
        golden_expert_shared({
            "x_local_i8":       x_norm_i8,
            "x_local_scale_dq": x_norm_scale,
            "num_tokens":       tensors["num_tokens"],
            "shared_w1":        tensors["shared_w1"][r],
            "shared_w1_scale":  tensors["shared_w1_scale"][r],
            "shared_w3":        tensors["shared_w3"][r],
            "shared_w3_scale":  tensors["shared_w3_scale"][r],
            "shared_w2":        tensors["shared_w2"][r],
            "shared_w2_scale":  tensors["shared_w2_scale"][r],
            "sh":               sh,
        })
        ranks.append((post, comb, x_norm_i8, x_norm_scale, indices, weights, sh))

    # lanes[dst][local_e] = live (src, token, topk) routes in source-major order.
    lanes = [[[] for _ in range(N_LOCAL)] for _ in range(N_RANKS)]
    for src in range(N_RANKS):
        indices = ranks[src][4]
        for t in range(num_tokens):
            for k in range(TOPK):
                eid = int(indices[t, k].item())
                lanes[eid // N_LOCAL][eid % N_LOCAL].append((src, t, k))

    routed_y = torch.zeros(N_RANKS, T, TOPK, D, dtype=torch.bfloat16)
    recv_rows = N_RANKS * T
    for dst in range(N_RANKS):
        recv_x = torch.zeros(N_LOCAL, recv_rows, D, dtype=torch.int8)
        recv_scale = torch.zeros(N_LOCAL, recv_rows, dtype=torch.float32)
        recv_w = torch.zeros(N_LOCAL, recv_rows, dtype=torch.float32)
        recv_count = torch.zeros(N_LOCAL, 1, dtype=torch.int32)
        for e, lane in enumerate(lanes[dst]):
            recv_count[e, 0] = len(lane)
            for slot, (src, t, k) in enumerate(lane):
                recv_x[e, slot, :] = ranks[src][2][t, :]
                recv_scale[e, slot] = float(ranks[src][3][t, 0].item())
                recv_w[e, slot] = float(ranks[src][5][t, k].item())
        recv_y = torch.zeros(N_LOCAL, recv_rows, D, dtype=torch.bfloat16)
        golden_expert_routed({
            "recv_x":            recv_x,
            "recv_scale_dq":     recv_scale,
            "recv_weights":      recv_w,
            "recv_expert_count": recv_count,
            "routed_w1":         tensors["routed_w1"][dst],
            "routed_w1_scale":   tensors["routed_w1_scale"][dst],
            "routed_w3":         tensors["routed_w3"][dst],
            "routed_w3_scale":   tensors["routed_w3_scale"][dst],
            "routed_w2":         tensors["routed_w2"][dst],
            "routed_w2_scale":   tensors["routed_w2_scale"][dst],
            "recv_y":            recv_y,
        })
        for e, lane in enumerate(lanes[dst]):
            for slot, (src, t, k) in enumerate(lane):
                routed_y[src, t, k, :] = recv_y[e, slot, :]

    # Combine: shared + top-k routed rows in FP32, rounded to BF16, then hc_post.
    x_next_out = torch.zeros(N_RANKS, T, HC_MULT, D, dtype=torch.float32)
    for r in range(N_RANKS):
        post, comb, _, _, _, _, sh = ranks[r]
        acc = sh.float().clone()
        for k in range(TOPK):
            acc[:num_tokens, :] += routed_y[r, :num_tokens, k, :].float()
        x_next_r = torch.zeros(T, HC_MULT, D, dtype=torch.float32)
        golden_hc_post({
            "x":        acc.to(torch.bfloat16),
            "residual": tensors["x_hc"][r],
            "post":     post,
            "comb":     comb,
            "y":        x_next_r,
        })
        x_next_out[r] = x_next_r

    tensors["x_next"][:] = x_next_out
    if "x_next_hit" in tensors:
        tensors["x_next_hit"][:] = x_next_out


# Routed = MXFP4 (gen_routed_weight), shared = MXFP8 (gen_shared_weight). This
# is an integration test whose x_next-equivalent output is dominated by near-zero
# residual+FFN cancellations, so it keeps the smaller *behaviorally-calibrated* magnitude
# (random fixtures blow up the relative metric at the real ~2.5e-2 magnitude); only the
# grid SHAPE (FP4/FP8 discreteness, scale CV) matches the real distribution.
ROUTED_DEQUANT_STD = {"w1": 1.08e-2, "w2": 2.54e-2, "w3": 1.10e-2}
SHARED_DEQUANT_STD = {"w1": 7.65e-3, "w2": 2.39e-2, "w3": 7.39e-3}


@functools.cache
def _routed_weights():
    """Per-rank routed expert weights (different shards), generated once per process."""
    import torch
    from expert_routed import gen_routed_weight

    shapes = {
        "w1": (N_LOCAL, MOE_INTER, D),
        "w3": (N_LOCAL, MOE_INTER, D),
        "w2": (N_LOCAL, D, MOE_INTER),
    }
    weights = {}
    for key, shape in shapes.items():
        per_rank = [gen_routed_weight(shape, ROUTED_DEQUANT_STD[key]) for _ in range(N_RANKS)]
        weights[f"routed_{key}"] = torch.stack([w_i8 for w_i8, _ in per_rank])
        weights[f"routed_{key}_scale"] = torch.stack([w_s for _, w_s in per_rank])
    return weights


@functools.cache
def _shared_weights():
    """Shared expert weights replicated across ranks, generated once per process."""
    from expert_shared import gen_shared_weight
    from utils import pack_nz

    shapes = {
        "w1": ((MOE_INTER, D), 0.50),
        "w3": ((MOE_INTER, D), 0.50),
        "w2": ((D, MOE_INTER), 0.33),
    }
    weights = {}
    for key, (shape, chan_cv) in shapes.items():
        w_i8, w_s = gen_shared_weight(shape, SHARED_DEQUANT_STD[key], chan_cv=chan_cv)
        # The shared expert reads its weights NZ; the golden unpacks them.
        weights[f"shared_{key}"] = pack_nz(w_i8).unsqueeze(0).expand(N_RANKS, -1, -1).contiguous()
        weights[f"shared_{key}_scale"] = w_s.unsqueeze(0).expand(N_RANKS, -1).contiguous()
    return weights


def build_tensor_specs(layer_id=0, num_tokens=None, *, token_capacity=T, expert_slots=0):
    T = token_capacity
    if num_tokens is None:
        num_tokens = T
    import torch
    from golden import ScalarSpec, TensorSpec

    # Shared (replicated) weights are broadcast across ranks; the routed
    # weights are per-rank shards.
    def init_x_hc():
        return torch.randn(N_RANKS, T, HC_MULT, D)

    # Real layer-0 hc_ffn scale/base (fn synthetic at real magnitude). A synthetic
    # scale=0.5/base=0 leaves hc_pre post~=1 + near-uniform comb, cancelling the FFN output and
    # hc residual to near-zero in x_next where W8A8 noise blows up the relative tail.
    def init_hc_ffn_fn():
        x = torch.randn(MIX_HC, HC_DIM) * 0.0635
        return x.unsqueeze(0).expand(N_RANKS, -1, -1).contiguous()

    def init_hc_ffn_scale():
        x = torch.tensor([0.11334, 0.035901, 0.058183])
        return x.unsqueeze(0).expand(N_RANKS, -1).contiguous()

    def init_hc_ffn_base():
        x = torch.tensor([
            2.4153, -2.0252, -2.0019, -2.1947,
            -1.5430, -3.0228, -6.8248, 0.5894,
            2.1916, -7.2132, -3.0938, -2.1119,
            -3.0161, 3.3293, -3.2224, -4.0226,
            -2.0428, -3.3478, 3.0893, -3.4166,
            -1.8144, -3.8147, -3.1307, 1.7862,
        ])
        return x.unsqueeze(0).expand(N_RANKS, -1).contiguous()

    def init_norm_w():
        x = torch.ones(D)
        return x.unsqueeze(0).expand(N_RANKS, -1).contiguous()

    def init_gate_w():
        x = torch.randn(N_EXPERTS_GLOBAL, D) / D ** 0.5
        return x.unsqueeze(0).expand(N_RANKS, -1, -1).contiguous()

    def init_gate_bias():
        x = torch.zeros(N_EXPERTS_GLOBAL)
        return x.unsqueeze(0).expand(N_RANKS, -1).contiguous()

    def init_tid2eid():
        # Distinct experts per token (sample without replacement) like real top-k,
        # so the route-keyed distributed combine stays unambiguous.
        x = torch.argsort(torch.rand(VOCAB, N_EXPERTS_GLOBAL), dim=1)[:, :TOPK].to(torch.int32)
        return x.unsqueeze(0).expand(N_RANKS, -1, -1).contiguous()

    def init_input_ids():
        # Distinct per-rank token streams.
        return torch.randint(0, VOCAB, (N_RANKS, T), dtype=torch.int64)

    specs = [
        TensorSpec("x_hc",          [N_RANKS, T, HC_MULT, D],     torch.float32, init_value=init_x_hc),
        TensorSpec("hc_ffn_fn",     [N_RANKS, MIX_HC, HC_DIM],       torch.float32,  init_value=init_hc_ffn_fn),
        TensorSpec("hc_ffn_scale",  [N_RANKS, 3],                    torch.float32,  init_value=init_hc_ffn_scale),
        TensorSpec("hc_ffn_base",   [N_RANKS, MIX_HC],               torch.float32,  init_value=init_hc_ffn_base),
        TensorSpec("norm_w",        [N_RANKS, D],                    torch.bfloat16,  init_value=init_norm_w),
        TensorSpec("gate_w",        [N_RANKS, N_EXPERTS_GLOBAL, D],  torch.float32,  init_value=init_gate_w),
        TensorSpec("gate_bias",     [N_RANKS, N_EXPERTS_GLOBAL],     torch.float32,  init_value=init_gate_bias),
        TensorSpec("tid2eid",       [N_RANKS, VOCAB, TOPK],          torch.int32,    init_value=init_tid2eid),
        TensorSpec("input_ids",     [N_RANKS, T],                 torch.int64,    init_value=init_input_ids),
        TensorSpec("routed_w1",        [N_RANKS, N_LOCAL, MOE_INTER, D], torch.int8,    init_value=lambda: _routed_weights()["routed_w1"]),
        TensorSpec("routed_w1_scale",  [N_RANKS, N_LOCAL, MOE_INTER],    torch.float32, init_value=lambda: _routed_weights()["routed_w1_scale"]),
        TensorSpec("routed_w3",        [N_RANKS, N_LOCAL, MOE_INTER, D], torch.int8,    init_value=lambda: _routed_weights()["routed_w3"]),
        TensorSpec("routed_w3_scale",  [N_RANKS, N_LOCAL, MOE_INTER],    torch.float32, init_value=lambda: _routed_weights()["routed_w3_scale"]),
        TensorSpec("routed_w2",        [N_RANKS, N_LOCAL, D, MOE_INTER], torch.int8,    init_value=lambda: _routed_weights()["routed_w2"]),
        TensorSpec("routed_w2_scale",  [N_RANKS, N_LOCAL, D],            torch.float32, init_value=lambda: _routed_weights()["routed_w2_scale"]),
        TensorSpec("shared_w1",        [N_RANKS, MOE_INTER, D],          torch.int8,    init_value=lambda: _shared_weights()["shared_w1"]),
        TensorSpec("shared_w1_scale",  [N_RANKS, MOE_INTER],             torch.float32, init_value=lambda: _shared_weights()["shared_w1_scale"]),
        TensorSpec("shared_w3",        [N_RANKS, MOE_INTER, D],          torch.int8,    init_value=lambda: _shared_weights()["shared_w3"]),
        TensorSpec("shared_w3_scale",  [N_RANKS, MOE_INTER],             torch.float32, init_value=lambda: _shared_weights()["shared_w3_scale"]),
        TensorSpec("shared_w2",        [N_RANKS, D, MOE_INTER],          torch.int8,    init_value=lambda: _shared_weights()["shared_w2"]),
        TensorSpec("shared_w2_scale",  [N_RANKS, D],                     torch.float32, init_value=lambda: _shared_weights()["shared_w2_scale"]),
        TensorSpec("x_next",           [N_RANKS, T, HC_MULT, D],      torch.float32),
    ]

    # Keep the static weight parameters device-resident (child_memory), sharded
    # per rank: each shard is a leading-dim-stacked [N_RANKS, *tail] tensor sliced
    # as weight[r] and dispatched to device=r; resident="stacked" uploads shard r
    # to card r once and reuses it across dispatches, skipping the per-dispatch
    # H2D/D2H. Covers the routed/shared expert weights and their scales, the gate,
    # the HC-FFN constants, the RMSNorm gamma, and the static tid2eid route table —
    # but NOT the per-step activation (x_hc), per-step input_ids, or the output.
    # All resident names are pure inputs, so the flag is always valid.
    RESIDENT_WEIGHT_NAMES = frozenset([
        "hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base", "norm_w",
        "gate_w", "gate_bias", "tid2eid",
        "routed_w1", "routed_w1_scale", "routed_w3", "routed_w3_scale",
        "routed_w2", "routed_w2_scale",
        "shared_w1", "shared_w1_scale", "shared_w3", "shared_w3_scale",
        "shared_w2", "shared_w2_scale",
    ])
    for spec in specs:
        if spec.name in RESIDENT_WEIGHT_NAMES:
            spec.resident = "stacked"

    if expert_slots < 0:
        raise ValueError("expert_slots must be non-negative")
    if expert_slots > 0:
        specs.append(TensorSpec("x_next_hit", [N_RANKS, T, HC_MULT, D], torch.float32))
        specs.extend(
            build_expert_cache_specs(
                N_RANKS, expert_slots, EXPERT_CACHE_LAYERS, N_LOCAL, D, MOE_INTER, layer_id=layer_id,
            )
        )

    specs.extend([ScalarSpec("layer_id", torch.int32, layer_id), ScalarSpec("num_tokens", torch.int32, num_tokens)])
    return specs


if __name__ == "__main__":
    import argparse

    from golden import ratio_reldiff, run

    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a2a3", "a5"], default="a2a3")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("--ep", type=int, default=_EP_DEFAULT, choices=list(_EP_CHOICES),
                        help="EP world size / rank count")
    parser.add_argument("--experts-per-rank", type=int, default=EXPERTS_PER_RANK,
                        help=f"routed experts per rank (default {_EXPERTS_PER_RANK_DEFAULT})")
    parser.add_argument("-d", "--device", type=str, default=",".join(str(i) for i in range(N_RANKS)),
                        help=f"comma-separated device ids (need {N_RANKS})")
    parser.add_argument("--layer-id", type=int, default=0)
    parser.add_argument("--tokens", type=int, default=T,
                        help=f"per-rank token capacity, read at import time (default {T})")
    parser.add_argument("--expert-slots", type=int, default=0,
                        help="enable rank-local LRU expert offload with this slot capacity (0 disables offload)")
    parser.add_argument("--num-tokens", type=int, default=T,
                        help=f"active token count for MoE dispatch/combine (0..{T})")
    parser.add_argument("--enable-chip-swimlane", type=int, nargs="?", const=1, default=0, choices=range(5))
    parser.add_argument("--compile-only", action="store_true", default=False)
    parser.add_argument("--runtime-dir", type=str, default=None)
    parser.add_argument("--save-data", action="store_true", default=False)
    parser.add_argument("--golden-data", type=str, default=None,
                        help="dir with cached in/{name}.pt + out/{name}.pt; reuses them "
                             "instead of regenerating inputs + recomputing golden.")
    parser.add_argument("--log-level", type=str, default=None,
                        help="runtime log threshold: debug, v0..v9, info, warn, error, null")
    parser.add_argument("--dump-passes", action="store_true", default=False)
    args = parser.parse_args()

    device_ids = [int(d) for d in args.device.split(",")]
    assert len(device_ids) == N_RANKS, f"need exactly {N_RANKS} devices, got {device_ids}"
    compare_fn = {"x_next": ratio_reldiff(diff_thd=3e-3, pct_thd=0.05)}
    run_cfg = dict(
        dump_passes=args.dump_passes,
        distributed_config=DistributedConfig(device_ids=device_ids, num_sub_workers=0),
        backend_type=args.backend_type,
        execution_mode=args.execution_mode,
        enable_chip_swimlane=args.enable_chip_swimlane,
        log_level=args.log_level,
    )
    try:
        specs = build_tensor_specs(
            layer_id=args.layer_id,
            num_tokens=args.num_tokens,
            token_capacity=T,
            expert_slots=args.expert_slots,
        )
    except ValueError as e:
        parser.error(str(e))
    if args.expert_slots > 0:
        host_fn = l3_prefill_moe_offload
        compare_fn["x_next_hit"] = compare_fn["x_next"]
        compare_fn.update(build_expert_cache_compare_fns())

        def _pow2_ring_heap(min_bytes: int, default_bytes: int) -> int:
            size = default_bytes
            while size < min_bytes:
                size *= 2
            return size

        grouped_y_bytes = PREFILL_MOE_LAYOUT.grouped_capacity * D * 2
        default_ring_heap = 256 * 1024**2
        ring1_heap = _pow2_ring_heap(2 * grouped_y_bytes + 128 * 1024**2, default_ring_heap)
        ring2_heap = _pow2_ring_heap(grouped_y_bytes + 128 * 1024**2, default_ring_heap)
        if ring1_heap > default_ring_heap or ring2_heap > default_ring_heap:
            run_cfg["ring_heap"] = (default_ring_heap, ring1_heap, ring2_heap, ring1_heap)
    else:
        host_fn = l3_prefill_moe

    result = run(
        fn=host_fn,
        specs=specs,
        golden_fn=golden_prefill_moe,
        golden_data=args.golden_data,
        save_data=args.save_data,
        compile_only=args.compile_only,
        runtime_dir=args.runtime_dir,
        config=run_cfg,
        rtol=1e-3,
        atol=1e-3,
        compare_fn=compare_fn,
    )
    if not result.passed:
        if result.error:
            print(result.error)
        raise SystemExit(1)
