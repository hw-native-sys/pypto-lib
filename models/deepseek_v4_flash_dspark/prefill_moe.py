# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""DSpark Prefill MoE with grouped experts and retained-window waves."""

import inspect
from math import gcd

import pypto.language as pl
import pypto.language.distributed as pld

from moe_common import (
    D, EPLB_BANK_ROWS, EPLB_ENABLED, EPLB_LAYERS, HC_DIM, HC_MULT, META_SLOTS, MIX_HC,
    MOE_INTER, N_EXPERTS_GLOBAL, N_LOCAL, N_RANKS, SWIGLU_LIMIT, T, TOPK, VOCAB,
)
from config import (
    INT8_AMAX_EPS, INT8_SCALE_MAX, PREFILL_MOE_SCALE_PAD,
    MOONEP_AUX_BYTES as PACKED_AUX_BYTES, MOONEP_PACKED_WIDTH as PACKED_WIDTH,
)
from eplb import make_load_publisher, make_replica_lookup
from expert_shared import expert_shared
from gate import gate
from hc_post import hc_post
from hc_pre import _hc_pre_prefill
from prefill_cp_token_allgather import (
    CP_KV_T_DYN as PREFILL_GROUP_T_DYN,
    CP_Q_T_DYN as PREFILL_LOCAL_T_DYN,
    PREFILL_GROUP_CAP,
    TP_SIZE,
    prefill_cp_materialize_ffn_coeffs,
    prefill_cp_materialize_hc_full,
    prefill_cp_token_allgather_into,
)

# tiling
INT64_PER_CACHE_LINE = 8
PREFILL_MOE_T_TILE = ((1024 + T - 1) // T) * T if T % 16 == 0 else T
PREFILL_RECV_TILE = 16
PREFILL_K_TILE = 512
PREFILL_INTER_K_TILE = 512
PREFILL_MM_INTER_TILE = 256
PREFILL_ACT_INTER_TILE = 128
PREFILL_D_OUT_TILE = 256
PREFILL_QUANT_TILE = 512
PREFILL_W2_NZ_C0 = 32
PREFILL_W2_VEC_ELEMS = 8192
PREFILL_MOE_FORWARD_SLOTS = 2
PREFILL_MOE_EXPERT_SCALE_PAD = PREFILL_MOE_SCALE_PAD
PREFILL_MOE_ROUTE_MAP_PAD = 16
PREFILL_MOE_FINALIZE_TOKEN_TILE = gcd(PREFILL_MOE_T_TILE, 16)
PREFILL_MOE_GROUPED_EXPERT_TILE = 32
PREFILL_MOE_ROUTES_PER_SRC = PREFILL_MOE_T_TILE * TOPK
PREFILL_MOE_PEER_CAP = PREFILL_MOE_ROUTES_PER_SRC
PREFILL_MOE_TOTAL_CAP = N_RANKS * PREFILL_MOE_PEER_CAP
PREFILL_MOE_GROUPED_ROWS = PREFILL_MOE_TOTAL_CAP + N_LOCAL * (PREFILL_MOE_GROUPED_EXPERT_TILE - 1)
PREFILL_MOE_GROUPED_TOTAL_CAP = (PREFILL_MOE_GROUPED_ROWS + PREFILL_RECV_TILE - 1) // PREFILL_RECV_TILE * PREFILL_RECV_TILE
PREFILL_MOE_SEND_SCALE_PAD = PREFILL_MOE_SCALE_PAD
PREFILL_SOURCE_PACK_BLOCKS = N_RANKS
PREFILL_RESORT_BLOCKS_PER_EXPERT = 3
PREFILL_COUNT_TOKEN_TILE = min(PREFILL_MOE_T_TILE, 128)
PREFILL_COUNT_SHARDS = (PREFILL_MOE_T_TILE + PREFILL_COUNT_TOKEN_TILE - 1) // PREFILL_COUNT_TOKEN_TILE
PREFILL_DISPATCH_ROW_TILE = 16
PREFILL_DISPATCH_PARTS = 4
PREFILL_REVERSE_ROW_TILE = 4
PREFILL_REVERSE_EXPERT_TILE = gcd(N_LOCAL, 4)
PREFILL_RECV_PEER_PREFIX_BASE = N_RANKS
PREFILL_RECV_PEER_TOTAL_BASE = 2 * N_RANKS
PREFILL_RECV_EXPERT_BASE_ROW = 3 * N_RANKS
PREFILL_RECV_LAYOUT_ROWS = PREFILL_RECV_EXPERT_BASE_ROW + 1

prefill_lookup = make_replica_lookup(logical_experts=N_EXPERTS_GLOBAL, ranks=N_RANKS,
                                    bank_layers=EPLB_LAYERS, single_replica=N_LOCAL * N_RANKS == N_EXPERTS_GLOBAL)
prefill_publish_counts = make_load_publisher(local_slots=N_LOCAL, bank_layers=EPLB_LAYERS)

@pl.jit.inline
def clear_prefill_moe_signals(
    stage_token: pl.Tensor[[1], pl.INT32],
    arrived: pld.DistributedTensor[[PREFILL_MOE_FORWARD_SLOTS * N_RANKS, 1], pl.INT32],
    data_arrived: pld.DistributedTensor[[PREFILL_MOE_FORWARD_SLOTS * N_RANKS, 1], pl.INT32],
    combine_arrived: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    stage_done: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
) -> pl.Scalar[pl.TASK_ID]:
    """Clear retained prefill-MoE epochs after the final wave completes."""
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_moe_signal_clear") as cleared_tid:
        # Read the wave-barrier epoch: orders the clear after the final wave.
        # The always-true guard keeps the read as a dependency edge.
        completed_epoch = pl.read(stage_token, [0])
        if completed_epoch >= 0:
            zero = pl.cast(0, pl.INT32)
            for slot_rank in pl.range(PREFILL_MOE_FORWARD_SLOTS * N_RANKS):
                pl.write(arrived, [slot_rank, 0], zero)
                pl.write(data_arrived, [slot_rank, 0], zero)
            for src in pl.range(N_RANKS):
                pl.write(combine_arrived, [src, 0], zero)
                pl.write(stage_done, [src, 0], zero)
    return cleared_tid


def _argument_indices(kernel, **expected: int) -> list[int]:
    """Validate NoDep argument names and positions against the kernel signature."""
    parameters = tuple(inspect.signature(getattr(kernel, "_func", kernel)).parameters)
    for name, index in expected.items():
        if parameters[index] != name:
            raise ValueError(f"{kernel.__name__} expected {name} at {index}, got {parameters[index]}")
    return list(expected.values())


def _make_expert_gate_up_quant_tile(grouped_capacity: int, row_tile: int, *, moonep: bool = False):
    """Specialize W1/W3 and the on-chip SwiGLU and NZ quantization for one slab."""
    ROW_TILE = row_tile
    MM_COL_TILE = 128 if ROW_TILE > 128 else PREFILL_MM_INTER_TILE
    VEC_ROW_TILE = 16
    ACT_TILE = PREFILL_ACT_INTER_TILE
    H_QUANT_TILE = PREFILL_QUANT_TILE
    C0 = PREFILL_W2_NZ_C0
    W13_SHAPE = [MOE_INTER, D] if moonep else [N_LOCAL, MOE_INTER, D]
    acc_shape = [ROW_TILE, MM_COL_TILE] if moonep else [1, ROW_TILE, MM_COL_TILE]

    @pl.jit.inline(auto_scope=False)
    def project_columns(
        x: pl.Tensor,
        weight: pl.Tensor[W13_SHAPE, pl.INT8, pl.NZ],
        row: pl.Scalar[pl.INDEX],
        weight_row: pl.Scalar[pl.INDEX],
        col: pl.Scalar[pl.INDEX],
    ):
        acc = pl.create_tensor(acc_shape, dtype=pl.INT32)
        for k in pl.pipeline(0, D, PREFILL_K_TILE, stage=2):
            activation = x[row : row + ROW_TILE, k : k + PREFILL_K_TILE]
            if moonep:
                panel = weight[col : col + MM_COL_TILE, k : k + PREFILL_K_TILE]
            else:
                panel = weight[weight_row : weight_row + 1, col : col + MM_COL_TILE, k : k + PREFILL_K_TILE]
            acc = pl.matmul_acc(acc, activation, panel, b_trans=True, init_cond=k == 0)
        if moonep:
            return acc
        else:
            return pl.reshape(acc, [ROW_TILE, MM_COL_TILE])

    @pl.jit.incore
    def prefill_exp_w13_mm(
        x: pl.Tensor,
        w1: pl.Tensor[W13_SHAPE, pl.INT8, pl.NZ],
        w3: pl.Tensor[W13_SHAPE, pl.INT8, pl.NZ],
        w13_tile_i32: pl.InOut[pl.Tensor],
        tile_row_start: pl.Scalar[pl.INDEX],
        weight_row: pl.Scalar[pl.INDEX],
    ):
        worker = pl.tile.get_block_idx()
        for block in pl.range(worker, 2 * MOE_INTER // MM_COL_TILE, pl.tile.get_block_num()):
            n0 = block * MM_COL_TILE
            if n0 < MOE_INTER:
                gate_cols = project_columns(x, w1, tile_row_start, weight_row, n0)
                w13_tile_i32[:, n0 : n0 + MM_COL_TILE] = gate_cols
            else:
                up_n0 = (block % (MOE_INTER // MM_COL_TILE)) * MM_COL_TILE
                up_cols = project_columns(x, w3, tile_row_start, weight_row, up_n0)
                w13_tile_i32[:, n0 : n0 + MM_COL_TILE] = up_cols
        return w13_tile_i32

    @pl.jit.incore
    def prefill_exp_gate_up_quant(
        aux: pl.Tensor,
        s1: pl.Tensor,
        s3: pl.Tensor,
        w13_tile_i32: pl.Tensor,
        h_tile_packed: pl.InOut[pl.Tensor],
        h_tile_route_scale: pl.InOut[pl.Tensor],
        tile_row_start: pl.Scalar[pl.INDEX],
        weight_row: pl.Scalar[pl.INDEX],
        valid_rows: pl.Scalar[pl.INDEX],
    ):
        worker = pl.tile.get_block_idx()
        for quant_block in pl.range(worker, ROW_TILE // VEC_ROW_TILE, pl.tile.get_block_num()):
            vector_row = quant_block * VEC_ROW_TILE
            vector_flat_row = tile_row_start + vector_row
            vector_valid_rows = pl.min(VEC_ROW_TILE, pl.max(valid_rows - vector_row, 0))
            if moonep:
                aux_bytes = pl.load(aux, [vector_flat_row, D], [VEC_ROW_TILE, PACKED_AUX_BYTES])
                x_scale_padded = pl.reinterpret_view(aux_bytes, pl.FP32, shape=[VEC_ROW_TILE, PREFILL_MOE_SCALE_PAD])
            else:
                x_scale_padded = pl.load(aux, [vector_flat_row, 0], [VEC_ROW_TILE, PREFILL_MOE_EXPERT_SCALE_PAD])
            x_scale_transposed = pl.transpose(x_scale_padded, axis1=0, axis2=1)
            x_scale_tile = pl.reshape(x_scale_transposed[0:1, :], [VEC_ROW_TILE, 1])
            row_amax = pl.tile.full([1, VEC_ROW_TILE], dtype=pl.FP32, value=INT8_AMAX_EPS)
            activated = pl.tile.create([VEC_ROW_TILE, MOE_INTER], dtype=pl.FP32, target_memory=pl.Mem.Vec)
            row_ids = pl.tile.arange(0, [1, VEC_ROW_TILE], dtype=pl.INT32)
            row_id_column = pl.reshape(row_ids, [VEC_ROW_TILE, 1])
            activation_zero = pl.tile.full([VEC_ROW_TILE, ACT_TILE], dtype=pl.INT32, value=0)
            activation_row_ids = pl.row_expand_add(activation_zero, row_id_column)
            activation_row_f32 = pl.cast(activation_row_ids, pl.FP32, mode="none")
            valid_row_limit = pl.cast(vector_valid_rows, pl.INT32)
            valid_row_f32 = pl.cast(valid_row_limit, pl.FP32)
            active_mask = pl.tile.cmps(activation_row_f32, valid_row_f32, cmp_type=2)
            for inter0 in pl.pipeline(0, MOE_INTER, ACT_TILE, stage=2):
                gate_i32 = pl.load(w13_tile_i32, [vector_row, inter0], [VEC_ROW_TILE, ACT_TILE])
                up_i32 = pl.load(w13_tile_i32, [vector_row, MOE_INTER + inter0], [VEC_ROW_TILE, ACT_TILE])
                gate_fp32 = pl.cast(gate_i32, pl.FP32, mode="none")
                gate_scaled = pl.row_expand_mul(gate_fp32, x_scale_tile)
                gate_weight_scale = pl.load(s1, [weight_row, inter0], [1, ACT_TILE])
                gate_fp32 = pl.col_expand_mul(gate_scaled, gate_weight_scale)
                up_fp32 = pl.cast(up_i32, pl.FP32, mode="none")
                up_scaled = pl.row_expand_mul(up_fp32, x_scale_tile)
                up_weight_scale = pl.load(s3, [weight_row, inter0], [1, ACT_TILE])
                up_fp32 = pl.col_expand_mul(up_scaled, up_weight_scale)
                if SWIGLU_LIMIT > 0.0:
                    gate_fp32 = pl.minimum(gate_fp32, SWIGLU_LIMIT)
                    up_fp32 = pl.maximum(pl.minimum(up_fp32, SWIGLU_LIMIT), -SWIGLU_LIMIT)
                sigmoid = pl.recip(pl.add(pl.exp(pl.neg(gate_fp32)), 1.0))
                activated_chunk = pl.mul(pl.mul(gate_fp32, sigmoid), up_fp32)
                h_padded = pl.tile.select(active_mask, activated_chunk, 0.0)
                activated = pl.tile.assemble(activated, h_padded, [0, inter0])
                h_abs = pl.maximum(h_padded, pl.neg(h_padded))
                row_max_tmp = pl.tile.create([VEC_ROW_TILE, ACT_TILE], pl.FP32)
                row_max = pl.row_max(h_abs, tmp_tile=row_max_tmp)
                row_amax = pl.maximum(row_amax, pl.reshape(row_max, [1, VEC_ROW_TILE]))
            quant_scale = pl.div(pl.tile.full([1, VEC_ROW_TILE], dtype=pl.FP32, value=INT8_SCALE_MAX), row_amax)
            dequant_scale = pl.reshape(pl.recip(quant_scale), [VEC_ROW_TILE, 1])
            route_weight = pl.reshape(x_scale_transposed[1:2, :], [VEC_ROW_TILE, 1])
            route_scale = pl.mul(dequant_scale, route_weight)
            h_tile_route_scale = pl.store(route_scale, [vector_row, 0], h_tile_route_scale)
            quant_scale_col = pl.reshape(quant_scale, [VEC_ROW_TILE, 1])
            # Gather each 32-byte ND row segment in NZ stripe order.
            row_offsets = pl.mul(row_ids, H_QUANT_TILE)
            stripe_ids = pl.tile.arange(0, [1, H_QUANT_TILE // C0], dtype=pl.INT32)
            stripe_offsets = pl.reshape(pl.mul(stripe_ids, C0), [H_QUANT_TILE // C0, 1])
            zeros = pl.tile.full([H_QUANT_TILE // C0, VEC_ROW_TILE], dtype=pl.INT32, value=0)
            offsets_by_row = pl.col_expand_add(zeros, row_offsets)
            block_offsets = pl.row_expand_add(offsets_by_row, stripe_offsets)
            flat_offsets = pl.reshape(block_offsets, [1, (H_QUANT_TILE // C0) * VEC_ROW_TILE])
            byte_offsets = pl.reinterpret_view(flat_offsets, pl.UINT32)
            nz_col = vector_row * C0
            for k0 in pl.pipeline(0, MOE_INTER, H_QUANT_TILE, stage=2):
                h_quant_chunk = pl.tile.slice(activated, [VEC_ROW_TILE, H_QUANT_TILE], [0, k0])
                h_scaled = pl.row_expand_mul(h_quant_chunk, quant_scale_col)
                h_i32 = pl.cast(h_scaled, target_type=pl.INT32, mode="rint")
                h_fp16 = pl.cast(h_i32, target_type=pl.FP16, mode="round")
                h_quantized = pl.cast(h_fp16, target_type=pl.INT8, mode="trunc")
                packed_flat = pl.tile.gatherb(h_quantized, byte_offsets)
                packed = pl.reshape(packed_flat, [H_QUANT_TILE // C0, VEC_ROW_TILE * C0])
                nz_row = k0 // C0
                h_tile_packed = pl.store(packed, [nz_row, nz_col], h_tile_packed)
        return h_tile_packed, h_tile_route_scale

    if moonep:
        w13_args = _argument_indices(prefill_exp_w13_mm, w1=1, w3=2)
        scale_args = _argument_indices(prefill_exp_gate_up_quant, s1=1, s3=2)
    weight_width = 1 if moonep else N_LOCAL
    x_width = PACKED_WIDTH if moonep else D
    aux_width = PACKED_WIDTH if moonep else PREFILL_MOE_EXPERT_SCALE_PAD
    aux_dtype = pl.INT8 if moonep else pl.FP32

    @pl.jit.inline(auto_scope=False)
    def expert_gate_up_quant_tile(
        expert_x: pl.Tensor[[grouped_capacity, x_width], pl.INT8],
        expert_scale: pl.Tensor[[grouped_capacity, aux_width], aux_dtype],
        h_route_scale: pl.Tensor[[grouped_capacity, 1], pl.FP32],
        tile_row_start: pl.Scalar[pl.INDEX],
        local_expert_id: pl.Scalar[pl.INDEX],
        valid_rows: pl.Scalar[pl.INDEX],
        layout_tid: pl.Scalar[pl.TASK_ID],
        routed_w1: pl.Tensor[W13_SHAPE, pl.INT8, pl.NZ],
        routed_w1_scale: pl.Tensor[[weight_width, MOE_INTER], pl.FP32],
        routed_w3: pl.Tensor[W13_SHAPE, pl.INT8, pl.NZ],
        routed_w3_scale: pl.Tensor[[weight_width, MOE_INTER], pl.FP32],
    ) -> tuple[pl.Tensor[[ROW_TILE, MOE_INTER], pl.INT8, pl.NZ], pl.Scalar[pl.TASK_ID]]:
        """Compute gate/up projections and pack quantized W2 activation rows."""
        h_tile_i8 = pl.create_tensor([ROW_TILE, MOE_INTER], dtype=pl.INT8, layout=pl.NZ)
        h_tile_raw = pl.reshape(h_tile_i8, [ROW_TILE * MOE_INTER])
        h_tile_packed = pl.reshape(h_tile_raw, [MOE_INTER // C0, ROW_TILE * C0])
        w13_tile_i32 = pl.create_tensor([ROW_TILE, 2 * MOE_INTER], dtype=pl.INT32)
        w13_workers = pl.min(2 * MOE_INTER // MM_COL_TILE, pl.system.available_cluster_count())
        if moonep:
            w13_tile_i32, w13_tid = pl.spmd_submit(
                prefill_exp_w13_mm, expert_x, routed_w1, routed_w3, w13_tile_i32,
                tile_row_start, local_expert_id,
                core_num=w13_workers, deps=[layout_tid], attrs={"arg_direction_overrides": w13_args},
            )
        else:
            w13_tile_i32, w13_tid = pl.spmd_submit(
                prefill_exp_w13_mm, expert_x, routed_w1, routed_w3, w13_tile_i32,
                tile_row_start, local_expert_id,
                core_num=w13_workers, deps=[layout_tid],
            )

        h_tile_route_scale = h_route_scale[tile_row_start : tile_row_start + ROW_TILE]
        quant_workers = pl.min(ROW_TILE // VEC_ROW_TILE, pl.system.available_aiv_count())
        if moonep:
            (h_tile_packed, h_tile_route_scale), quant_tid = pl.spmd_submit(
                prefill_exp_gate_up_quant, expert_scale, routed_w1_scale, routed_w3_scale, w13_tile_i32,
                h_tile_packed, h_tile_route_scale, tile_row_start, local_expert_id, valid_rows,
                core_num=quant_workers, deps=[w13_tid], attrs={"arg_direction_overrides": scale_args},
            )
        else:
            (h_tile_packed, h_tile_route_scale), quant_tid = pl.spmd_submit(
                prefill_exp_gate_up_quant, expert_scale, routed_w1_scale, routed_w3_scale, w13_tile_i32,
                h_tile_packed, h_tile_route_scale, tile_row_start, local_expert_id, valid_rows,
                core_num=quant_workers, deps=[w13_tid],
            )
        return h_tile_i8, quant_tid

    return expert_gate_up_quant_tile


def _make_expert_down_proj_tile(grouped_capacity: int, row_tile: int, *, gate_up, moonep: bool = False):
    """Project one NZ activation slab and apply per-row and per-channel scales."""
    ROW_TILE = row_tile
    OUTPUT_MM_TILE = 128 if ROW_TILE > 128 else PREFILL_D_OUT_TILE
    AIV_LANES = 2
    LANE_ROW_TILE = ROW_TILE // AIV_LANES
    VEC_ROW_TILE = gcd(LANE_ROW_TILE, PREFILL_W2_VEC_ELEMS // OUTPUT_MM_TILE)
    W2_SHAPE = [D, MOE_INTER] if moonep else [N_LOCAL, D, MOE_INTER]
    acc_shape = [ROW_TILE, OUTPUT_MM_TILE] if moonep else [1, ROW_TILE, OUTPUT_MM_TILE]
    slot_num = pl.cross_core_slot(slot_num=1).slot_num

    # With 2D weights, weight_row carries the Y window base and s2 has a single row.
    @pl.jit.incore
    def prefill_exp_w2(
        h_tile_i8: pl.Tensor[[ROW_TILE, MOE_INTER], pl.INT8, pl.NZ],
        w2: pl.Tensor[W2_SHAPE, pl.INT8, pl.NZ],
        s2: pl.Tensor,
        h_tile_route_scale: pl.Tensor,
        expert_y_tile: pl.InOut[pl.Tensor],
        weight_row: pl.Scalar[pl.INDEX],
    ):
        pl.func_attr({"slot_num": slot_num, "split_aiv": True, "split": pl.SplitMode.UP_DOWN})
        worker = pl.tile.get_block_idx()
        for output_tile in pl.range(worker, D // OUTPUT_MM_TILE, pl.tile.get_block_num()):
            d0 = output_tile * OUTPUT_MM_TILE
            y_acc = pl.create_tensor(acc_shape, dtype=pl.INT32)
            for k0 in pl.pipeline(0, MOE_INTER, PREFILL_INTER_K_TILE, stage=2):
                activation = h_tile_i8[:, k0 : k0 + PREFILL_INTER_K_TILE]
                if moonep:
                    weight = w2[d0 : d0 + OUTPUT_MM_TILE, k0 : k0 + PREFILL_INTER_K_TILE]
                else:
                    weight = w2[weight_row : weight_row + 1, d0 : d0 + OUTPUT_MM_TILE, k0 : k0 + PREFILL_INTER_K_TILE]
                y_acc = pl.matmul_acc(y_acc, activation, weight, b_trans=True, init_cond=k0 == 0)

            y_matrix = pl.reshape(y_acc, [ROW_TILE, OUTPUT_MM_TILE])
            for lane in pl.split_aiv(AIV_LANES, mode=pl.SplitMode.UP_DOWN):
                y_shard = pl.aiv_shard(y_matrix)
                lane_row = lane * LANE_ROW_TILE
                if moonep:
                    weight_scale = s2[0:1, d0 : d0 + OUTPUT_MM_TILE]
                else:
                    weight_scale = s2[weight_row : weight_row + 1, d0 : d0 + OUTPUT_MM_TILE]
                for subrow in pl.range(0, LANE_ROW_TILE, VEC_ROW_TILE):
                    row = lane_row + subrow
                    row_scale = h_tile_route_scale[row : row + VEC_ROW_TILE, :]
                    y_i32 = y_shard[subrow : subrow + VEC_ROW_TILE, :]
                    y_fp32 = pl.cast(y_i32, pl.FP32, mode="none")
                    y_scaled = pl.row_expand_mul(y_fp32, row_scale)
                    y_fp32 = pl.col_expand_mul(y_scaled, weight_scale)
                    y_bf16 = pl.cast(y_fp32, pl.BF16, mode="rint")
                    if moonep:
                        y_row = weight_row + row
                        expert_y_tile[y_row : y_row + VEC_ROW_TILE, d0 : d0 + OUTPUT_MM_TILE] = y_bf16
                    else:
                        expert_y_tile[row : row + VEC_ROW_TILE, d0 : d0 + OUTPUT_MM_TILE] = y_bf16
        return expert_y_tile

    if moonep:
        w2_args = _argument_indices(prefill_exp_w2, w2=1, s2=2, expert_y_tile=4)

    @pl.jit.inline(auto_scope=False)
    def expert_down_proj_tile(
        x: pl.Tensor,
        aux: pl.Tensor,
        y: pl.Tensor[[grouped_capacity, D], pl.BF16],
        h_route_scale: pl.Tensor[[grouped_capacity, 1], pl.FP32],
        w1: pl.Tensor,
        s1: pl.Tensor,
        w3: pl.Tensor,
        s3: pl.Tensor,
        w2: pl.Tensor,
        s2: pl.Tensor,
        base: pl.Scalar[pl.INDEX],
        valid_rows: pl.Scalar[pl.INDEX],
        weight_row: pl.Scalar[pl.INDEX],
        input_ready: pl.Scalar[pl.TASK_ID],
        w2_gate: pl.Scalar[pl.TASK_ID],
    ) -> pl.Scalar[pl.TASK_ID]:
        scale_tile = h_route_scale[base : base + ROW_TILE, :]
        if moonep:
            clusters = pl.min(pl.system.available_cluster_count(), pl.system.available_aiv_count() // AIV_LANES)
            workers = pl.min(D // OUTPUT_MM_TILE, clusters)
            completion = pl.array.create(1, pl.TASK_ID)
            with pl.scope():
                h0, quant0 = gate_up(
                    x, aux, h_route_scale, base, weight_row, valid_rows, input_ready,
                    w1, s1, w3, s3,
                )
                _y_out, done = pl.spmd_submit(
                    prefill_exp_w2, h0, w2, s2, scale_tile, y, base,
                    core_num=workers, deps=[quant0, w2_gate],
                    allow_early_resolve=True, attrs={"arg_direction_overrides": w2_args},
                )
                completion[0] = done
            return completion[0]
        else:
            y_tile = y[base : base + ROW_TILE, :]
            clusters = pl.min(pl.system.available_cluster_count(), pl.system.available_aiv_count() // AIV_LANES)
            workers = pl.min(D // OUTPUT_MM_TILE, clusters)
            h0, quant0 = gate_up(
                x, aux, h_route_scale, base, weight_row, valid_rows, input_ready,
                w1, s1, w3, s3,
            )
            y_tile, done = pl.spmd_submit(
                prefill_exp_w2, h0, w2, s2, scale_tile, y_tile, weight_row,
                core_num=workers, deps=[quant0], allow_early_resolve=True,
            )
            return done

    return expert_down_proj_tile


def _make_expert_down_proj_pair(grouped_capacity: int, *, gate_up, moonep: bool = False):
    """Reuse one 128-column W2 panel in L1 across two 256-row slabs."""
    ROW_TILE = 256
    OUTPUT_MM_TILE = 128
    K_TILE = PREFILL_INTER_K_TILE
    FRAGMENT_TILE = 128
    rhs_shape = [FRAGMENT_TILE, OUTPUT_MM_TILE]
    AIV_LANES = 2
    LANE_ROW_TILE = ROW_TILE // AIV_LANES
    VEC_ROW_TILE = gcd(LANE_ROW_TILE, PREFILL_W2_VEC_ELEMS // OUTPUT_MM_TILE)
    W2_SHAPE = [D, MOE_INTER] if moonep else [N_LOCAL, D, MOE_INTER]
    slot_num = pl.cross_core_slot(slot_num=1).slot_num

    # With 2D weights, weight_row carries the Y window base and s2 has a single row.
    @pl.jit.incore
    def prefill_exp_w2_pair(
        h0: pl.Tensor[[ROW_TILE, MOE_INTER], pl.INT8, pl.NZ],
        h1: pl.Tensor[[ROW_TILE, MOE_INTER], pl.INT8, pl.NZ],
        w2: pl.Tensor[W2_SHAPE, pl.INT8, pl.NZ],
        s2: pl.Tensor,
        pair_scale: pl.Tensor,
        out_pair: pl.InOut[pl.Tensor],
        weight_row: pl.Scalar[pl.INDEX],
    ):
        pl.func_attr({"slot_num": slot_num, "split_aiv": True, "split": pl.SplitMode.UP_DOWN})
        block = pl.tile.get_block_idx()
        for panel in pl.range(block, D // OUTPUT_MM_TILE, pl.tile.get_block_num()):
            col = panel * OUTPUT_MM_TILE
            if moonep:
                wmat = pl.tile.load(w2, [col, 0], [OUTPUT_MM_TILE, MOE_INTER], target_memory=pl.Mem.Mat)
            else:
                w = pl.tile.load(w2, [weight_row, col, 0], [1, OUTPUT_MM_TILE, MOE_INTER], target_memory=pl.Mem.Mat)
                wmat = pl.reshape(w, [OUTPUT_MM_TILE, MOE_INTER])
            wt = pl.tile.transpose_view(wmat)
            for slab in pl.range(2):
                acc = pl.tile.create([ROW_TILE, OUTPUT_MM_TILE], dtype=pl.INT32, target_memory=pl.Mem.Acc)
                for k in pl.pipeline(0, MOE_INTER, K_TILE, stage=2):
                    if slab == 0:
                        a = pl.tile.load(h0, [0, k], [ROW_TILE, K_TILE], target_memory=pl.Mem.Mat)
                    else:
                        a = pl.tile.load(h1, [0, k], [ROW_TILE, K_TILE], target_memory=pl.Mem.Mat)
                    for frag in pl.pipeline(0, K_TILE, FRAGMENT_TILE, stage=2):
                        lhs = pl.tile.extract(a, 0, frag, [ROW_TILE, FRAGMENT_TILE], target_memory=pl.Mem.Left)
                        rhs = pl.tile.extract(wt, k + frag, 0, rhs_shape, target_memory=pl.Mem.Right)
                        acc = pl.tile.matmul_acc(acc, lhs, rhs, init_cond=(k == 0 and frag == 0))
                for lane in pl.split_aiv(AIV_LANES, mode=pl.SplitMode.UP_DOWN):
                    sh = pl.aiv_shard(acc)
                    lane_row = slab * ROW_TILE + lane * LANE_ROW_TILE
                    if moonep:
                        scale = pl.load(s2, [0, col], [1, OUTPUT_MM_TILE])
                    else:
                        scale = pl.load(s2, [weight_row, col], [1, OUTPUT_MM_TILE])
                    for sub in pl.unroll(0, LANE_ROW_TILE, VEC_ROW_TILE):
                        row = lane_row + sub
                        route_scale = pl.load(pair_scale, [row, 0], [VEC_ROW_TILE, 1])
                        sh_i32 = pl.tile.slice(sh, [VEC_ROW_TILE, OUTPUT_MM_TILE], [sub, 0])
                        sh_f32 = pl.cast(sh_i32, pl.FP32, mode="none")
                        row_scaled = pl.row_expand_mul(sh_f32, route_scale)
                        result = pl.col_expand_mul(row_scaled, scale)
                        y_bf16 = pl.cast(result, pl.BF16, mode="rint")
                        if moonep:
                            pl.store(y_bf16, [weight_row + row, col], out_pair)
                        else:
                            pl.store(y_bf16, [row, col], out_pair)
        return out_pair

    if moonep:
        w2_args = _argument_indices(prefill_exp_w2_pair, w2=2, s2=3, out_pair=5)

    @pl.jit.inline(auto_scope=False)
    def expert_down_proj_pair(
        x: pl.Tensor,
        aux: pl.Tensor,
        y: pl.Tensor[[grouped_capacity, D], pl.BF16],
        h_route_scale: pl.Tensor[[grouped_capacity, 1], pl.FP32],
        w1: pl.Tensor,
        s1: pl.Tensor,
        w3: pl.Tensor,
        s3: pl.Tensor,
        w2: pl.Tensor,
        s2: pl.Tensor,
        first_base: pl.Scalar[pl.INDEX],
        second_base: pl.Scalar[pl.INDEX],
        first_valid: pl.Scalar[pl.INDEX],
        second_valid: pl.Scalar[pl.INDEX],
        weight_row: pl.Scalar[pl.INDEX],
        input_ready: pl.Scalar[pl.TASK_ID],
        w2_gate: pl.Scalar[pl.TASK_ID],
    ) -> pl.Scalar[pl.TASK_ID]:
        scale_tile = h_route_scale[first_base : first_base + 2 * ROW_TILE, :]
        if moonep:
            clusters = pl.min(pl.system.available_cluster_count(), pl.system.available_aiv_count() // AIV_LANES)
            workers = pl.min(D // OUTPUT_MM_TILE, clusters)
            completion = pl.array.create(1, pl.TASK_ID)
            with pl.scope():
                h0, quant0 = gate_up(
                    x, aux, h_route_scale, first_base, weight_row, first_valid, input_ready,
                    w1, s1, w3, s3,
                )
                h1, quant1 = gate_up(
                    x, aux, h_route_scale, second_base, weight_row, second_valid, input_ready,
                    w1, s1, w3, s3,
                )
                _y_out, done = pl.spmd_submit(
                    prefill_exp_w2_pair, h0, h1, w2, s2, scale_tile, y, first_base,
                    core_num=workers, deps=[quant0, quant1, w2_gate],
                    allow_early_resolve=True, attrs={"arg_direction_overrides": w2_args},
                )
                completion[0] = done
            return completion[0]
        else:
            y_tile = y[first_base : first_base + 2 * ROW_TILE, :]
            clusters = pl.min(pl.system.available_cluster_count(), pl.system.available_aiv_count() // AIV_LANES)
            workers = pl.min(D // OUTPUT_MM_TILE, clusters)
            h0, quant0 = gate_up(
                x, aux, h_route_scale, first_base, weight_row, first_valid, input_ready,
                w1, s1, w3, s3,
            )
            h1, quant1 = gate_up(
                x, aux, h_route_scale, second_base, weight_row, second_valid, input_ready,
                w1, s1, w3, s3,
            )
            y_tile, done = pl.spmd_submit(
                prefill_exp_w2_pair, h0, h1, w2, s2, scale_tile, y_tile, weight_row,
                core_num=workers, deps=[quant0, quant1], allow_early_resolve=True,
            )
            return done

    return expert_down_proj_pair


def make_grouped_expert(grouped_capacity: int, *, tile_capacity: int, moonep: bool = False):
    """Schedule disjoint 512-row pairs, one optional 256-row slab and an aligned tail."""
    alignment = PREFILL_MOE_GROUPED_EXPERT_TILE
    has_pairs = grouped_capacity >= 512
    W13_SHAPE = [MOE_INTER, D] if moonep else [N_LOCAL, MOE_INTER, D]
    W2_SHAPE = [D, MOE_INTER] if moonep else [N_LOCAL, D, MOE_INTER]

    # Unreachable large tiles must still specialize to views that fit small windows.
    sizes = range(alignment, 257, alignment)
    tiles = []
    for rows in sizes:
        if rows > grouped_capacity and tiles:
            tiles.append(tiles[0])
            continue
        row_tile = min(rows, grouped_capacity)
        gate_up = _make_expert_gate_up_quant_tile(grouped_capacity, row_tile, moonep=moonep)
        tiles.append(_make_expert_down_proj_tile(grouped_capacity, row_tile, gate_up=gate_up, moonep=moonep))
        if rows == 256 and has_pairs:
            m512 = _make_expert_down_proj_pair(grouped_capacity, gate_up=gate_up, moonep=moonep)
    m32, m64, m96, m128, m160, m192, m224, m256 = tiles

    @pl.jit.inline(auto_scope=False)
    def run_expert(
        x: pl.Tensor,
        aux: pl.Tensor,
        y: pl.Tensor,
        h_route_scale: pl.Tensor,
        w1: pl.Tensor[W13_SHAPE, pl.INT8, pl.NZ],
        s1: pl.Tensor,
        w3: pl.Tensor[W13_SHAPE, pl.INT8, pl.NZ],
        s3: pl.Tensor,
        w2: pl.Tensor[W2_SHAPE, pl.INT8, pl.NZ],
        s2: pl.Tensor,
        flat_base: pl.Scalar[pl.INDEX],
        n_rows: pl.Scalar[pl.INT32],
        weight_row: pl.Scalar[pl.INDEX],
        input_ready: pl.Scalar[pl.TASK_ID],
        w2_gate: pl.Scalar[pl.TASK_ID],
    ) -> pl.Scalar[pl.TASK_ID]:
        tile_done = pl.array.create(tile_capacity, pl.TASK_ID)
        aligned_rows = (n_rows + alignment - 1) // alignment * alignment
        full_tiles = aligned_rows // 256
        tail_rows = aligned_rows % 256
        pair_count = full_tiles // 2
        single_count = full_tiles % 2
        if has_pairs:
            for pair in pl.parallel(pair_count):
                first_row = pair * 512
                second_row = first_row + 256
                first_base = flat_base + first_row
                second_base = flat_base + second_row
                first_valid = pl.cast(pl.min(256, n_rows - first_row), pl.INDEX)
                second_valid = pl.cast(pl.min(256, n_rows - second_row), pl.INDEX)
                tile_done[pair] = m512(
                    x, aux, y, h_route_scale, w1, s1, w3, s3, w2, s2,
                    first_base, second_base, first_valid, second_valid,
                    weight_row, input_ready, w2_gate,
                )
        for tile in pl.parallel(single_count):
            tile_row = pair_count * 512
            tile_row_start = flat_base + tile_row
            valid_rows = pl.cast(pl.min(256, n_rows - tile_row), pl.INDEX)
            tile_done[pair_count + tile] = m256(
                x, aux, y, h_route_scale, w1, s1, w3, s3, w2, s2,
                tile_row_start, valid_rows, weight_row, input_ready, w2_gate,
            )

        tail_index = pair_count + single_count
        for tile in pl.parallel(pl.cast(tail_rows == 32, pl.INDEX)):
            tile_row = full_tiles * 256
            tile_row_start = flat_base + tile_row
            valid_rows = pl.cast(pl.min(32, n_rows - tile_row), pl.INDEX)
            tile_done[tail_index] = m32(
                x, aux, y, h_route_scale, w1, s1, w3, s3, w2, s2,
                tile_row_start, valid_rows, weight_row, input_ready, w2_gate,
            )
        for tile in pl.parallel(pl.cast(tail_rows == 64, pl.INDEX)):
            tile_row = full_tiles * 256
            tile_row_start = flat_base + tile_row
            valid_rows = pl.cast(pl.min(64, n_rows - tile_row), pl.INDEX)
            tile_done[tail_index] = m64(
                x, aux, y, h_route_scale, w1, s1, w3, s3, w2, s2,
                tile_row_start, valid_rows, weight_row, input_ready, w2_gate,
            )
        for tile in pl.parallel(pl.cast(tail_rows == 96, pl.INDEX)):
            tile_row = full_tiles * 256
            tile_row_start = flat_base + tile_row
            valid_rows = pl.cast(pl.min(96, n_rows - tile_row), pl.INDEX)
            tile_done[tail_index] = m96(
                x, aux, y, h_route_scale, w1, s1, w3, s3, w2, s2,
                tile_row_start, valid_rows, weight_row, input_ready, w2_gate,
            )
        for tile in pl.parallel(pl.cast(tail_rows == 128, pl.INDEX)):
            tile_row = full_tiles * 256
            tile_row_start = flat_base + tile_row
            valid_rows = pl.cast(pl.min(128, n_rows - tile_row), pl.INDEX)
            tile_done[tail_index] = m128(
                x, aux, y, h_route_scale, w1, s1, w3, s3, w2, s2,
                tile_row_start, valid_rows, weight_row, input_ready, w2_gate,
            )
        for tile in pl.parallel(pl.cast(tail_rows == 160, pl.INDEX)):
            tile_row = full_tiles * 256
            tile_row_start = flat_base + tile_row
            valid_rows = pl.cast(pl.min(160, n_rows - tile_row), pl.INDEX)
            tile_done[tail_index] = m160(
                x, aux, y, h_route_scale, w1, s1, w3, s3, w2, s2,
                tile_row_start, valid_rows, weight_row, input_ready, w2_gate,
            )
        for tile in pl.parallel(pl.cast(tail_rows == 192, pl.INDEX)):
            tile_row = full_tiles * 256
            tile_row_start = flat_base + tile_row
            valid_rows = pl.cast(pl.min(192, n_rows - tile_row), pl.INDEX)
            tile_done[tail_index] = m192(
                x, aux, y, h_route_scale, w1, s1, w3, s3, w2, s2,
                tile_row_start, valid_rows, weight_row, input_ready, w2_gate,
            )
        for tile in pl.parallel(pl.cast(tail_rows == 224, pl.INDEX)):
            tile_row = full_tiles * 256
            tile_row_start = flat_base + tile_row
            valid_rows = pl.cast(pl.min(224, n_rows - tile_row), pl.INDEX)
            tile_done[tail_index] = m224(
                x, aux, y, h_route_scale, w1, s1, w3, s3, w2, s2,
                tile_row_start, valid_rows, weight_row, input_ready, w2_gate,
            )
        return pl.system.task_dummy(deps=[tile_done])

    return run_expert


def make_prefill_expert_grouped(grouped_capacity: int):
    """Specialize count-driven expert compute for an aligned scratch capacity."""
    if grouped_capacity <= 0 or grouped_capacity % PREFILL_RECV_TILE:
        raise ValueError("grouped expert capacity must be a positive multiple of RECV_TILE")
    run_expert = make_grouped_expert(grouped_capacity, tile_capacity=grouped_capacity // 128 + 3)

    @pl.jit.inline(auto_scope=False)
    def prefill_expert_grouped(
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
        expert_completion_tids: pl.Array[N_LOCAL, pl.TASK_ID],
    ):
        """Compute aligned expert slabs with count-driven row tiles and weighted BF16 outputs."""
        expert_bases = pl.create_tensor([N_LOCAL, 1], dtype=pl.INT32)
        h_route_scale = pl.create_tensor([grouped_capacity, 1], dtype=pl.FP32, manual_dep=True)
        with pl.at(
            level=pl.Level.CORE_GROUP, name_hint="prefill_exp_group_layout", allow_early_resolve=True,
        ) as layout_tid:
            grouped_base = pl.cast(0, pl.INDEX)
            for local_expert_id in pl.range(N_LOCAL):
                pl.write(expert_bases, [local_expert_id, 0], pl.cast(grouped_base, pl.INT32))
                rows = pl.cast(pl.read(expert_counts, [local_expert_id, 0]), pl.INDEX)
                tiles = (rows + PREFILL_MOE_GROUPED_EXPERT_TILE - 1) // PREFILL_MOE_GROUPED_EXPERT_TILE
                aligned_rows = tiles * PREFILL_MOE_GROUPED_EXPERT_TILE
                grouped_base = grouped_base + aligned_rows

        with pl.scope():
            for local_expert_id in pl.parallel(N_LOCAL):
                flat_base = pl.cast(pl.read(expert_bases, [local_expert_id, 0]), pl.INDEX)
                n_rows = pl.read(expert_counts, [local_expert_id, 0])
                # Native weights are resident. Only input_ready contributes a layout dependency.
                expert_completion_tids[local_expert_id] = run_expert(
                    expert_x, expert_scale, expert_y, h_route_scale,
                    routed_w1, routed_w1_scale, routed_w3, routed_w3_scale, routed_w2, routed_w2_scale,
                    flat_base, n_rows, local_expert_id, layout_tid, layout_tid,
                )

    return prefill_expert_grouped


prefill_expert_grouped = make_prefill_expert_grouped(PREFILL_MOE_GROUPED_TOTAL_CAP)


@pl.jit.inline
def prefill_moe_dispatch(
    indices: pl.Tensor[[PREFILL_MOE_T_TILE, TOPK], pl.INT32],
    x_norm_i8: pl.Tensor[[PREFILL_MOE_T_TILE, D], pl.INT8],
    x_norm_scale: pl.Tensor[[PREFILL_MOE_T_TILE, 1], pl.FP32],
    weights: pl.Tensor[[PREFILL_MOE_T_TILE, TOPK], pl.FP32],
    expert_x_out: pl.Tensor[[PREFILL_MOE_GROUPED_TOTAL_CAP, D], pl.INT8],
    expert_scale_out: pl.Tensor[[PREFILL_MOE_GROUPED_TOTAL_CAP, PREFILL_MOE_EXPERT_SCALE_PAD], pl.FP32],
    expert_counts_out: pl.Tensor[[N_LOCAL, 1], pl.INT32],
    recv_expert_counts_out: pl.Tensor[[N_RANKS, META_SLOTS], pl.INT32],
    recv_layout: pl.Tensor[[PREFILL_RECV_LAYOUT_ROWS, META_SLOTS], pl.INT32],
    send_counts_out: pl.Tensor[[N_RANKS, 1], pl.INT32],
    route_to_packed_out: pl.Tensor[[PREFILL_MOE_ROUTES_PER_SRC, PREFILL_MOE_ROUTE_MAP_PAD], pl.INT32],
    count_target: pld.DistributedTensor[[PREFILL_MOE_FORWARD_SLOTS * N_RANKS, META_SLOTS], pl.INT32],
    count_signal: pld.DistributedTensor[[PREFILL_MOE_FORWARD_SLOTS * N_RANKS, 1], pl.INT32],
    x_target: pld.DistributedTensor[[PREFILL_MOE_FORWARD_SLOTS * PREFILL_MOE_TOTAL_CAP, D], pl.INT8],
    x_signal: pld.DistributedTensor[[PREFILL_MOE_FORWARD_SLOTS * N_RANKS, 1], pl.INT32],
    scale_target: pld.DistributedTensor[[PREFILL_MOE_FORWARD_SLOTS * PREFILL_MOE_TOTAL_CAP, PREFILL_MOE_SCALE_PAD], pl.FP32],
    mapping: pl.Tensor[[EPLB_BANK_ROWS, N_RANKS], pl.INT32],
    replicas: pl.Tensor[[EPLB_BANK_ROWS], pl.INT32],
    load: pl.Tensor[[EPLB_LAYERS, META_SLOTS], pl.INT32],
    control: pl.Tensor[[2], pl.INT32],
    layer_id: pl.Scalar[pl.INT32],
    wave: pl.Scalar[pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
    my_rank: pl.Scalar[pl.INT32],
    forward_slot_tid: pl.Scalar[pl.TASK_ID],
    forward_slot: pl.Scalar[pl.INT32],
    forward_epoch: pl.Scalar[pl.INT32],
) -> pl.Scalar[pl.TASK_ID]:
    """Pack active routes, exchange counts and payloads, and form aligned expert slabs."""

    send_expert_counts = pl.create_tensor([N_RANKS, META_SLOTS], dtype=pl.INT32, manual_dep=True)

    x_send = pl.create_tensor([PREFILL_MOE_ROUTES_PER_SRC, D], dtype=pl.INT8, manual_dep=True)
    scale_send = pl.create_tensor([PREFILL_MOE_ROUTES_PER_SRC, PREFILL_MOE_SEND_SCALE_PAD], dtype=pl.FP32, manual_dep=True,)

    partial_counts = pl.create_tensor([PREFILL_COUNT_SHARDS, N_RANKS * N_LOCAL], dtype=pl.INT32)
    packed_offsets = pl.create_tensor([PREFILL_COUNT_SHARDS + 1, N_RANKS * N_LOCAL], dtype=pl.INT32)
    with pl.spmd(PREFILL_COUNT_SHARDS, name_hint="prefill_moe_route_count", allow_early_resolve=True) as partial_count_tid:
        shard = pl.tile.get_block_idx()
        token_begin = shard * PREFILL_COUNT_TOKEN_TILE
        active_tokens = pl.min(PREFILL_MOE_T_TILE, pl.max(pl.cast(num_tokens, pl.INDEX), 0))
        token_rows = pl.min(PREFILL_COUNT_TOKEN_TILE, pl.max(active_tokens - token_begin, 0))
        counts = pl.array.create(N_RANKS * N_LOCAL, pl.INT32)
        for expert_id in pl.range(N_RANKS * N_LOCAL):
            counts[expert_id] = 0
        if token_rows > 0:
            route_indices = pl.tile.load(indices, [token_begin, 0], [PREFILL_COUNT_TOKEN_TILE, 8], valid_shape=[token_rows, TOPK])
            if EPLB_ENABLED:
                epoch = pl.read(control, [0])
            for token in pl.range(token_rows):
                for topk in pl.range(TOPK):
                    route_expert_id = pl.tile.read(route_indices, [token, topk])
                    if EPLB_ENABLED:
                        seed = token_begin + token + my_rank * PREFILL_MOE_T_TILE + topk + epoch
                        route_expert_id = prefill_lookup(mapping, replicas, layer_id, route_expert_id, seed)
                        pl.tile.write(route_indices, [token, topk], route_expert_id)
                    counts[route_expert_id] = counts[route_expert_id] + 1
            if EPLB_ENABLED:
                pl.tile.store(route_indices, [token_begin, 0], indices)
        partial_count_row = pl.tile.full([1, N_RANKS * N_LOCAL], dtype=pl.INT32, value=0)
        for expert_id in pl.range(N_RANKS * N_LOCAL):
            pl.tile.write(partial_count_row, [0, expert_id], counts[expert_id])
        pl.tile.store(partial_count_row, [shard, 0], partial_counts)

    with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_moe_route_prefix",
               deps=[partial_count_tid], allow_early_resolve=True) as prefix_tid:
        counts_tile = pl.tile.load(partial_counts, [0, 0], [PREFILL_COUNT_SHARDS, N_RANKS * N_LOCAL])
        offsets_tile = pl.tile.full([PREFILL_COUNT_SHARDS + 1, N_RANKS * N_LOCAL], dtype=pl.INT32, value=0)
        packed_prefix = pl.const(0, pl.INT32)
        for dst in pl.range(N_RANKS):
            rank_total = pl.const(0, pl.INT32)
            for local_e in pl.range(N_LOCAL):
                expert_id = dst * N_LOCAL + local_e
                pl.tile.write(offsets_tile, [PREFILL_COUNT_SHARDS, expert_id], packed_prefix)
                expert_total = pl.const(0, pl.INT32)
                for shard in pl.range(PREFILL_COUNT_SHARDS):
                    pl.tile.write(offsets_tile, [shard, expert_id], packed_prefix)
                    count = pl.tile.read(counts_tile, [shard, expert_id])
                    packed_prefix = packed_prefix + count
                    expert_total = expert_total + count
                pl.write(send_expert_counts, [dst, local_e], expert_total)
                rank_total = rank_total + expert_total
            pl.write(send_counts_out, [dst, 0], rank_total)
        pl.tile.store(offsets_tile, [0, 0], packed_offsets)

    with pl.spmd(PREFILL_COUNT_SHARDS, name_hint="prefill_moe_route_positions", deps=[prefix_tid], allow_early_resolve=True) as count_tid:
        shard = pl.tile.get_block_idx()
        token_begin = shard * PREFILL_COUNT_TOKEN_TILE
        active_tokens = pl.min(PREFILL_MOE_T_TILE, pl.max(pl.cast(num_tokens, pl.INDEX), 0))
        token_rows = pl.min(PREFILL_COUNT_TOKEN_TILE, pl.max(active_tokens - token_begin, 0))
        if token_rows > 0:
            shard_offsets = pl.tile.load(packed_offsets, [shard, 0], [1, N_RANKS * N_LOCAL])
            expert_starts = pl.tile.load(packed_offsets, [PREFILL_COUNT_SHARDS, 0], [1, N_RANKS * N_LOCAL])
            packed_cursor = pl.array.create(N_RANKS * N_LOCAL, pl.INT32)
            destination_prefix = pl.array.create(N_RANKS, pl.INT32)
            for expert_id in pl.range(N_RANKS * N_LOCAL):
                packed_cursor[expert_id] = pl.tile.read(shard_offsets, [0, expert_id])
            for dst in pl.range(N_RANKS):
                destination_prefix[dst] = pl.tile.read(expert_starts, [0, dst * N_LOCAL])
            route_indices = pl.tile.load(indices, [token_begin, 0], [PREFILL_COUNT_TOKEN_TILE, 8], valid_shape=[token_rows, TOPK])
            route_positions = pl.tile.full([PREFILL_COUNT_TOKEN_TILE * TOPK, PREFILL_MOE_ROUTE_MAP_PAD], dtype=pl.INT32, value=0)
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

    token_scales_row = pl.reshape(x_norm_scale, [1, PREFILL_MOE_T_TILE])
    with pl.spmd(PREFILL_SOURCE_PACK_BLOCKS, name_hint="prefill_moe_dispatch_pack", deps=[count_tid], allow_early_resolve=True,) as pack_tid:
        pack_block = pl.tile.get_block_idx()
        active_tokens = pl.cast(num_tokens, pl.INDEX)
        if active_tokens < 0:
            active_tokens = pl.cast(0, pl.INDEX)
        if active_tokens > PREFILL_MOE_T_TILE:
            active_tokens = pl.cast(PREFILL_MOE_T_TILE, pl.INDEX)
        scale_row = pl.tile.full([1, PREFILL_MOE_SEND_SCALE_PAD], dtype=pl.FP32, value=0.0)
        token_scales = pl.tile.load(token_scales_row, [0, 0], [1, PREFILL_MOE_T_TILE])
        route_weights = pl.tile.load(weights, [0, 0], [PREFILL_MOE_T_TILE, 8], valid_shape=[PREFILL_MOE_T_TILE, TOPK])
        for token in pl.range(pack_block, active_tokens, PREFILL_SOURCE_PACK_BLOCKS):
            route_map = pl.tile.load(route_to_packed_out, [token * TOPK, 0], [TOPK, PREFILL_MOE_ROUTE_MAP_PAD])
            hidden_row = x_norm_i8[token:token + 1, :]
            token_scale = pl.tile.read(token_scales, [0, token])
            for topk in pl.range(TOPK):
                packed_slot = pl.tile.read(route_map, [topk, 0])
                packed_row = pl.cast(packed_slot, pl.INDEX)
                x_send[packed_row:packed_row + 1, :] = hidden_row
                pl.tile.write(scale_row, [0, 0], token_scale)
                pl.tile.write(scale_row, [0, 1], pl.tile.read(route_weights, [token, topk]))
                pl.tile.store(scale_row, [packed_row, 0], scale_send)

    with pl.at(
        level=pl.Level.CORE_GROUP,
        name_hint="prefill_moe_dispatch_count_exchange",
        deps=[prefix_tid, forward_slot_tid],
    ) as count_publish_tid:
        forward_rank = forward_slot * N_RANKS + my_rank
        for dest in pl.range(N_RANKS):
            pld.tensor.put(
                dst=count_target, peer=dest, src=send_expert_counts,
                dst_offsets=[forward_rank, 0], src_offsets=[dest, 0], shape=[1, META_SLOTS],
            )
            if dest != my_rank:
                pld.system.notify(
                    target=count_signal, peer=dest, offsets=[forward_rank, 0],
                    value=1, op=pld.NotifyOp.AtomicAdd,
                )

    with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_moe_count_wait") as count_wait_tid:
        for src in pl.range(N_RANKS):
            if src != my_rank:
                source_slot = forward_slot * N_RANKS + src
                pld.system.defer_wait(signal=count_signal, offsets=[source_slot, 0], expected=forward_epoch, cmp=pld.WaitCmp.Ge)

    with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_moe_count_finalize", deps=[count_publish_tid, count_wait_tid]) as count_exchange_tid:
        plan_source_offset = forward_slot * N_RANKS
        plan_counts = pl.load(count_target, [plan_source_offset, 0], [N_RANKS, META_SLOTS], valid_shape=[N_RANKS, N_LOCAL])
        plan_counts = pl.fillpad(plan_counts, pad_value=pl.PadValue.zero)
        plan_counts = pl.set_validshape(plan_counts, N_RANKS, META_SLOTS)
        pl.store(plan_counts, [0, 0], recv_expert_counts_out)
        plan_running = pl.tile.full([1, META_SLOTS], dtype=pl.INT32, value=0)
        for plan_src, (plan_prior,) in pl.range(N_RANKS, init_values=(plan_running,)):
            plan_src_counts = pl.tile.slice(plan_counts, [1, META_SLOTS], [plan_src, 0])
            pl.store(plan_prior, [plan_src, 0], recv_layout)
            plan_peer_prefix = pl.tile.full([1, META_SLOTS], dtype=pl.INT32, value=0)
            plan_peer_offset = pl.const(0, pl.INT32)
            for plan_local_e in pl.range(N_LOCAL):
                pl.tile.write(plan_peer_prefix, [0, plan_local_e], plan_peer_offset)
                plan_peer_offset = plan_peer_offset + pl.tile.read(plan_src_counts, [0, plan_local_e])
            pl.store(plan_peer_prefix, [PREFILL_RECV_PEER_PREFIX_BASE + plan_src, 0], recv_layout)
            pl.tile.write(plan_peer_prefix, [0, 0], plan_peer_offset)
            pl.store(plan_peer_prefix, [PREFILL_RECV_PEER_TOTAL_BASE + plan_src, 0], recv_layout)
            plan_running = pl.yield_(pl.add(plan_prior, plan_src_counts))
        plan_padded_prefix = pl.tile.full([1, META_SLOTS], dtype=pl.INT32, value=0)
        plan_expert_offset = pl.const(0, pl.INT32)
        for plan_local_e in pl.range(N_LOCAL):
            plan_expert_rows = pl.tile.read(plan_running, [0, plan_local_e])
            pl.write(expert_counts_out, [plan_local_e, 0], plan_expert_rows)
            pl.tile.write(plan_padded_prefix, [0, plan_local_e], plan_expert_offset)
            plan_aligned_rows = (plan_expert_rows + PREFILL_MOE_GROUPED_EXPERT_TILE - 1) // PREFILL_MOE_GROUPED_EXPERT_TILE
            plan_aligned_extent = pl.cast(plan_aligned_rows * PREFILL_MOE_GROUPED_EXPERT_TILE, pl.INT32)
            plan_expert_offset = plan_expert_offset + plan_aligned_extent
        pl.store(plan_padded_prefix, [PREFILL_RECV_EXPERT_BASE_ROW, 0], recv_layout)
        if EPLB_ENABLED:
            prefill_publish_counts(expert_counts_out, load, control, layer_id, wave)

    payload_work = N_RANKS * PREFILL_DISPATCH_PARTS
    payload_workers = pl.min(payload_work, pl.system.available_aiv_count())
    # Outgoing rows use local counts. Resort joins both incoming exchanges.
    with pl.spmd(
        payload_workers,
        name_hint="prefill_moe_dispatch_payload_put",
        deps=[pack_tid, count_publish_tid],
        allow_early_resolve=False,
    ) as payload_put_tid:
        worker = pl.tile.get_block_idx()
        for transfer_block in pl.range(worker, payload_work, pl.tile.get_block_num()):
            dest = transfer_block // PREFILL_DISPATCH_PARTS
            row_group = transfer_block % PREFILL_DISPATCH_PARTS
            n_rows = pl.cast(pl.read(send_counts_out, [dest, 0]), pl.INDEX)
            if n_rows < 0:
                n_rows = pl.cast(0, pl.INDEX)
            if n_rows > PREFILL_MOE_PEER_CAP:
                n_rows = pl.cast(PREFILL_MOE_PEER_CAP, pl.INDEX)
            start = pl.read(packed_offsets, [PREFILL_COUNT_SHARDS, dest * N_LOCAL])
            src_base = pl.cast(start, pl.INDEX)
            slot_start = pl.cast(forward_slot, pl.INDEX) * PREFILL_MOE_TOTAL_CAP
            dst_base = slot_start + pl.cast(my_rank, pl.INDEX) * PREFILL_MOE_PEER_CAP
            # Each worker sends a disjoint contiguous span of this peer's packed rows.
            stripe_base = n_rows // PREFILL_DISPATCH_PARTS
            extra_rows = n_rows % PREFILL_DISPATCH_PARTS
            stripe_start = row_group * stripe_base + pl.min(row_group, extra_rows)
            stripe_end = (row_group + 1) * stripe_base + pl.min(row_group + 1, extra_rows)
            stripe_rows = stripe_end - stripe_start
            if stripe_rows > 0:
                pld.tensor.put(
                    dst=x_target, peer=dest, src=x_send,
                    dst_offsets=[dst_base + stripe_start, 0], src_offsets=[src_base + stripe_start, 0],
                    shape=[stripe_rows, D], chunk_rows=PREFILL_DISPATCH_ROW_TILE, chunk_cols=D, pipeline=True,
                )
                pld.tensor.put(
                    dst=scale_target, peer=dest, src=scale_send,
                    dst_offsets=[dst_base + stripe_start, 0], src_offsets=[src_base + stripe_start, 0],
                    shape=[stripe_rows, PREFILL_MOE_SCALE_PAD], chunk_rows=PREFILL_DISPATCH_ROW_TILE,
                    chunk_cols=PREFILL_MOE_SCALE_PAD, pipeline=True,
                )

    with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_moe_dispatch_payload_notify", deps=[payload_put_tid]) as payload_notify_tid:
        for peer in pl.range(N_RANKS):
            if peer != my_rank:
                forward_rank = forward_slot * N_RANKS + my_rank
                pld.system.notify(target=x_signal, peer=peer, offsets=[forward_rank, 0], value=1, op=pld.NotifyOp.AtomicAdd,)

    with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_moe_dispatch_payload_wait", deps=[payload_notify_tid]) as payload_exchange_tid:
        for src in pl.range(N_RANKS):
            if src != my_rank:
                source_slot = forward_slot * N_RANKS + src
                pld.system.defer_wait(signal=x_signal, offsets=[source_slot, 0], expected=forward_epoch, cmp=pld.WaitCmp.Ge)

    resort_work = N_LOCAL * PREFILL_RESORT_BLOCKS_PER_EXPERT
    resort_workers = pl.min(resort_work, pl.system.available_aiv_count())
    with pl.spmd(
        resort_workers,
        name_hint="prefill_moe_dispatch_resort",
        deps=[count_exchange_tid, payload_exchange_tid],
        allow_early_resolve=False,
    ) as resort_tid:
        worker = pl.tile.get_block_idx()
        for resort_block in pl.range(worker, resort_work, pl.tile.get_block_num()):
            local_e = resort_block // PREFILL_RESORT_BLOCKS_PER_EXPERT
            row_group = resort_block % PREFILL_RESORT_BLOCKS_PER_EXPERT
            if pl.read(expert_counts_out, [local_e, 0]) > 0:
                expert_start = pl.read(recv_layout, [PREFILL_RECV_EXPERT_BASE_ROW, local_e])
                expert_base = pl.cast(expert_start, pl.INDEX)
                for src in pl.range(N_RANKS):
                    n_rows = pl.cast(pl.read(recv_expert_counts_out, [src, local_e]), pl.INDEX)
                    if src % PREFILL_RESORT_BLOCKS_PER_EXPERT == row_group and n_rows > 0:
                        source_expert_start = pl.read(recv_layout, [PREFILL_RECV_PEER_PREFIX_BASE + src, local_e])
                        source_expert_base = pl.cast(source_expert_start, pl.INDEX)
                        source_prefix = pl.cast(pl.read(recv_layout, [src, local_e]), pl.INDEX)
                        slot_start = pl.cast(forward_slot, pl.INDEX) * PREFILL_MOE_TOTAL_CAP
                        input_base = slot_start + src * PREFILL_MOE_PEER_CAP + source_expert_base
                        output_base = expert_base + source_prefix
                        for row in pl.range(0, n_rows, 16):
                            input_row = input_base + row
                            output_row = output_base + row
                            valid_rows = pl.min(16, n_rows - row)
                            x_tile = pl.load(x_target, [input_row, 0], [16, D], valid_shape=[valid_rows, D])
                            pl.store(x_tile, [output_row, 0], expert_x_out)
                            scale_cols = PREFILL_MOE_SCALE_PAD
                            scale_tile = pl.load(scale_target, [input_row, 0], [16, PREFILL_MOE_SCALE_PAD], valid_shape=[valid_rows, scale_cols])
                            pl.store(scale_tile, [output_row, 0], expert_scale_out)

                expert_rows = pl.cast(pl.read(expert_counts_out, [local_e, 0]), pl.INDEX)
                expert_tiles = (expert_rows + PREFILL_MOE_GROUPED_EXPERT_TILE - 1) // PREFILL_MOE_GROUPED_EXPERT_TILE
                aligned_rows = expert_tiles * PREFILL_MOE_GROUPED_EXPERT_TILE
                zero_x = pl.cast(pl.full([1, D], dtype=pl.FP16, value=0.0), pl.INT8, mode="trunc")
                zero_scale = pl.full([1, PREFILL_MOE_EXPERT_SCALE_PAD], dtype=pl.FP32, value=0.0)
                for row in pl.range(expert_rows + row_group, aligned_rows, PREFILL_RESORT_BLOCKS_PER_EXPERT):
                    output_row = expert_base + row
                    expert_x_out[output_row : output_row + 1, :] = zero_x
                    expert_scale_out[output_row : output_row + 1, :] = zero_scale

    return resort_tid


@pl.jit.incore
def prefill_moe_combine_y_put(
    reverse_send_counts: pl.Tensor[[N_RANKS, 1], pl.INT32],
    recv_expert_counts: pl.Tensor[[N_RANKS, N_LOCAL], pl.INT32],
    recv_layout: pl.Tensor[[PREFILL_RECV_LAYOUT_ROWS, META_SLOTS], pl.INT32],
    expert_y: pl.Tensor[[PREFILL_MOE_GROUPED_TOTAL_CAP, D], pl.BF16],
    reverse_target: pl.InOut[pld.DistributedTensor[[PREFILL_MOE_TOTAL_CAP, D], pl.BF16]],
    expert_group: pl.Scalar[pl.INDEX],
    my_rank: pl.Scalar[pl.INT32],
):
    """Return one expert group's disjoint compact row intervals to their source ranks."""
    worker = pl.tile.get_block_idx()
    dst_base = pl.cast(my_rank, pl.INDEX) * PREFILL_MOE_PEER_CAP
    for transfer_block in pl.range(worker, N_RANKS * PREFILL_REVERSE_EXPERT_TILE, pl.tile.get_block_num()):
        dest = transfer_block // PREFILL_REVERSE_EXPERT_TILE
        local_e = expert_group * PREFILL_REVERSE_EXPERT_TILE + transfer_block % PREFILL_REVERSE_EXPERT_TILE
        destination_rows = pl.cast(pl.read(reverse_send_counts, [dest, 0]), pl.INDEX)
        destination_rows = pl.min(PREFILL_MOE_PEER_CAP, pl.max(destination_rows, 0))
        send_start = pl.read(recv_layout, [PREFILL_RECV_PEER_PREFIX_BASE + dest, local_e])
        send_prefix = pl.cast(send_start, pl.INDEX)
        expert_start = pl.read(recv_layout, [PREFILL_RECV_EXPERT_BASE_ROW, local_e])
        expert_base = pl.cast(expert_start, pl.INDEX)
        source_prefix = pl.cast(pl.read(recv_layout, [dest, local_e]), pl.INDEX)
        n_rows = pl.cast(pl.read(recv_expert_counts, [dest, local_e]), pl.INDEX)
        n_rows = pl.min(n_rows, pl.max(destination_rows - send_prefix, 0))
        input_base = expert_base + source_prefix
        output_base = dst_base + send_prefix
        if n_rows > 0:
            pld.tensor.put(
                dst=reverse_target, peer=dest, src=expert_y,
                dst_offsets=[output_base, 0], src_offsets=[input_base, 0], shape=[n_rows, D],
                chunk_rows=PREFILL_REVERSE_ROW_TILE, chunk_cols=D, pipeline=True,
            )
    return reverse_target


@pl.jit.inline
def _prefill_moe_reverse_exchange(
    expert_y: pl.Tensor[[PREFILL_MOE_GROUPED_TOTAL_CAP, D], pl.BF16],
    recv_layout: pl.Tensor[[PREFILL_RECV_LAYOUT_ROWS, META_SLOTS], pl.INT32],
    recv_expert_counts: pl.Tensor[[N_RANKS, META_SLOTS], pl.INT32],
    reverse_target: pld.DistributedTensor[[PREFILL_MOE_TOTAL_CAP, D], pl.BF16],
    reverse_signal: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    reverse_send_counts: pl.Tensor[[N_RANKS, 1], pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    my_rank: pl.Scalar[pl.INT32],
    expert_tids: pl.Array[N_LOCAL, pl.TASK_ID],
    counts_tid: pl.Scalar[pl.TASK_ID],
) -> pl.Scalar[pl.TASK_ID]:
    reverse_put_tids = pl.array.create(N_LOCAL // PREFILL_REVERSE_EXPERT_TILE, pl.TASK_ID)
    workers = pl.min(N_RANKS * PREFILL_REVERSE_EXPERT_TILE, pl.system.available_aiv_count())
    for expert_group in pl.parallel(N_LOCAL // PREFILL_REVERSE_EXPERT_TILE):
        expert_group_tid = pl.system.task_dummy(deps=[expert_tids[expert_group * PREFILL_REVERSE_EXPERT_TILE + offset] for offset in range(PREFILL_REVERSE_EXPERT_TILE)])
        if False:
            prefill_moe_combine_y_put(
                reverse_send_counts, recv_expert_counts, recv_layout,
                expert_y, reverse_target, expert_group, my_rank,
            )
        # Groups write disjoint rows. Counts follow the previous wave, and notification joins every put.
        _, reverse_put_tid = pl.spmd_submit(
            self.prefill_moe_combine_y_put,  # noqa: F821 - materialized by @pl.jit
            reverse_send_counts, recv_expert_counts, recv_layout,
            expert_y, pl.no_dep(reverse_target),
            expert_group, my_rank,
            core_num=workers, deps=[expert_group_tid, counts_tid],
        )
        reverse_put_tids[expert_group] = reverse_put_tid

    with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_moe_combine_y_notify", deps=[reverse_put_tids]) as reverse_notify_tid:
        for peer in pl.range(N_RANKS):
            if peer != my_rank:
                pld.system.notify(target=reverse_signal, peer=peer, offsets=[my_rank, 0], value=1, op=pld.NotifyOp.AtomicAdd,)

    with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_moe_combine_y_wait", deps=[reverse_notify_tid]) as reverse_exchange_tid:
        for src in pl.range(N_RANKS):
            if src != my_rank:
                pld.system.defer_wait(signal=reverse_signal, offsets=[src, 0], expected=epoch, cmp=pld.WaitCmp.Ge)

    return reverse_exchange_tid


@pl.jit.inline
def prefill_moe_combine(
    expert_y: pl.Tensor[[PREFILL_MOE_GROUPED_TOTAL_CAP, D], pl.BF16],
    recv_layout: pl.Tensor[[PREFILL_RECV_LAYOUT_ROWS, META_SLOTS], pl.INT32],
    recv_expert_counts: pl.Tensor[[N_RANKS, META_SLOTS], pl.INT32],
    route_to_packed: pl.Tensor[[PREFILL_MOE_ROUTES_PER_SRC, PREFILL_MOE_ROUTE_MAP_PAD], pl.INT32],
    shared_y: pl.Tensor[[PREFILL_MOE_T_TILE, D], pl.BF16],
    ffn_out: pl.Tensor[[PREFILL_MOE_T_TILE, D], pl.BF16],
    reverse_target: pld.DistributedTensor[[PREFILL_MOE_TOTAL_CAP, D], pl.BF16],
    reverse_signal: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
    my_rank: pl.Scalar[pl.INT32],
    dispatch_tid: pl.Scalar[pl.TASK_ID],
    expert_tids: pl.Array[N_LOCAL, pl.TASK_ID],
    stage_token: pl.Tensor[[1], pl.INT32],
    epoch: pl.Scalar[pl.INT32],
) -> pl.Scalar[pl.TASK_ID]:
    """Return weighted expert rows and combine shared output in top-k order."""

    reverse_send_counts = pl.create_tensor([N_RANKS, 1], dtype=pl.INT32, manual_dep=True)

    with pl.at(
        level=pl.Level.CORE_GROUP,
        name_hint="prefill_moe_combine_counts",
        deps=[dispatch_tid],
        allow_early_resolve=True,
    ) as reverse_counts_tid:
        completed_epoch = pl.read(stage_token, [0])
        if completed_epoch >= 0:
            for src in pl.range(N_RANKS):
                source_total = pl.read(recv_layout, [PREFILL_RECV_PEER_TOTAL_BASE + src, 0])
                pl.write(reverse_send_counts, [src, 0], source_total)

    reverse_exchange_tid = _prefill_moe_reverse_exchange(
        expert_y, recv_layout, recv_expert_counts,
        reverse_target, reverse_signal, reverse_send_counts,
        epoch, my_rank, expert_tids, reverse_counts_tid,
    )

    active_tokens = pl.cast(num_tokens, pl.INDEX)
    if active_tokens < 0:
        active_tokens = pl.cast(0, pl.INDEX)
    if active_tokens > PREFILL_MOE_T_TILE:
        active_tokens = pl.cast(PREFILL_MOE_T_TILE, pl.INDEX)

    finalize_tiles = PREFILL_MOE_T_TILE // PREFILL_MOE_FINALIZE_TOKEN_TILE
    finalize_workers = pl.min(finalize_tiles, pl.system.available_aiv_count())
    with pl.spmd(
        finalize_workers,
        name_hint="prefill_moe_combine_finalize",
        deps=[reverse_exchange_tid],
    ) as finalize_tid:
        worker = pl.tile.get_block_idx()
        for token_tile in pl.range(worker, finalize_tiles, pl.tile.get_block_num()):
            token0 = token_tile * PREFILL_MOE_FINALIZE_TOKEN_TILE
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
                    zero_row = pl.full([1, D], dtype=pl.BF16, value=0.0)
                    ffn_out[token : token + 1, :] = zero_row

    return finalize_tid


@pl.jit.inline(auto_scope=False)
def prefill_moe_tile(
    x_mixed: pl.Tensor[[PREFILL_MOE_T_TILE, D], pl.BF16],
    norm_w: pl.Tensor[[D], pl.BF16],
    gate_w: pl.Tensor[[N_EXPERTS_GLOBAL, D], pl.FP32],
    gate_bias: pl.Tensor[[N_EXPERTS_GLOBAL], pl.FP32],
    tid2eid: pl.Tensor[[VOCAB, TOPK], pl.INT32],
    input_ids: pl.Tensor[[PREFILL_MOE_T_TILE], pl.INT64],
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
    ffn_out: pl.Tensor[[PREFILL_MOE_T_TILE, D], pl.BF16],
    recv_meta: pld.DistributedTensor[[PREFILL_MOE_FORWARD_SLOTS * N_RANKS, META_SLOTS], pl.INT32],
    recv_x: pld.DistributedTensor[[PREFILL_MOE_FORWARD_SLOTS * PREFILL_MOE_TOTAL_CAP, D], pl.INT8],
    recv_aux: pld.DistributedTensor[[PREFILL_MOE_FORWARD_SLOTS * PREFILL_MOE_TOTAL_CAP, PREFILL_MOE_SCALE_PAD], pl.FP32],
    arrived: pld.DistributedTensor[[PREFILL_MOE_FORWARD_SLOTS * N_RANKS, 1], pl.INT32],
    data_arrived: pld.DistributedTensor[[PREFILL_MOE_FORWARD_SLOTS * N_RANKS, 1], pl.INT32],
    routed_y_buf: pld.DistributedTensor[[PREFILL_MOE_TOTAL_CAP, D], pl.BF16],
    combine_arrived: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    eplb_mapping: pl.Tensor[[EPLB_BANK_ROWS, N_RANKS], pl.INT32],
    eplb_replicas: pl.Tensor[[EPLB_BANK_ROWS], pl.INT32],
    eplb_load: pl.Tensor[[EPLB_LAYERS, META_SLOTS], pl.INT32],
    eplb_control: pl.Tensor[[2], pl.INT32],
    forward_slot_tid: pl.Scalar[pl.TASK_ID],
    forward_slot: pl.Scalar[pl.INT32],
    forward_epoch: pl.Scalar[pl.INT32],
    stage_token: pl.Tensor[[1], pl.INT32],
    layer_id: pl.Scalar[pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
    my_rank: pl.Scalar[pl.INT32],
    moe_epoch: pl.Scalar[pl.INT32],
    eplb_wave: pl.Scalar[pl.INT32],
) -> pl.Scalar[pl.TASK_ID]:
    """Run one DSpark prefill wave with compact expert-major exchanges."""
    x_norm_i8 = pl.create_tensor([PREFILL_MOE_T_TILE, D], dtype=pl.INT8)
    x_norm_scale = pl.create_tensor([PREFILL_MOE_T_TILE, 1], dtype=pl.FP32, manual_dep=True)
    indices = pl.create_tensor([PREFILL_MOE_T_TILE, TOPK], dtype=pl.INT32)
    weights = pl.create_tensor([PREFILL_MOE_T_TILE, TOPK], dtype=pl.FP32)
    shared_out = pl.create_tensor([PREFILL_MOE_T_TILE, D], dtype=pl.BF16)
    for child in pl.range(PREFILL_MOE_T_TILE // T):
        child_base = child * T
        child_rows = pl.min(T, pl.max(pl.cast(num_tokens, pl.INDEX) - child_base, 0))
        child_tokens = pl.cast(child_rows, pl.INT32)
        child_x = pl.slice(x_mixed, [T, D], [child_base, 0])
        child_ids = pl.slice(input_ids, [T], [child_base])
        child_x_i8 = pl.slice(x_norm_i8, [T, D], [child_base, 0])
        child_scale = pl.slice(x_norm_scale, [T, 1], [child_base, 0])
        child_indices = pl.slice(indices, [T, TOPK], [child_base, 0])
        child_weights = pl.slice(weights, [T, TOPK], [child_base, 0])
        child_shared = pl.slice(shared_out, [T, D], [child_base, 0])
        gate(
            child_x, norm_w, gate_w, gate_bias, layer_id, child_tokens,
            tid2eid, child_ids, child_x_i8, child_scale, child_indices, child_weights,
        )
        if child_rows > 0:
            expert_shared(
                child_x_i8, child_scale,
                shared_w1, shared_w1_scale, shared_w3, shared_w3_scale,
                shared_w2, shared_w2_scale, child_shared,
            )

    expert_counts = pl.create_tensor([N_LOCAL, 1], dtype=pl.INT32)
    recv_expert_counts = pl.create_tensor([N_RANKS, META_SLOTS], dtype=pl.INT32, manual_dep=True)
    recv_layout = pl.create_tensor([PREFILL_RECV_LAYOUT_ROWS, META_SLOTS], dtype=pl.INT32, manual_dep=True)
    send_counts = pl.create_tensor([N_RANKS, 1], dtype=pl.INT32, manual_dep=True)
    route_to_packed = pl.create_tensor([PREFILL_MOE_ROUTES_PER_SRC, PREFILL_MOE_ROUTE_MAP_PAD], dtype=pl.INT32, manual_dep=True)
    grouped_y = pl.create_tensor([PREFILL_MOE_GROUPED_TOTAL_CAP, D], dtype=pl.BF16, manual_dep=True)
    dispatch_tids = pl.array.create(1, pl.TASK_ID)
    expert_tids = pl.array.create(N_LOCAL, pl.TASK_ID)
    with pl.scope():
        grouped_x = pl.create_tensor([PREFILL_MOE_GROUPED_TOTAL_CAP, D], dtype=pl.INT8)
        grouped_scale = pl.create_tensor([PREFILL_MOE_GROUPED_TOTAL_CAP, PREFILL_MOE_EXPERT_SCALE_PAD], dtype=pl.FP32)
        dispatch_tids[0] = prefill_moe_dispatch(
            indices, x_norm_i8, x_norm_scale, weights,
            grouped_x, grouped_scale, expert_counts, recv_expert_counts, recv_layout, send_counts, route_to_packed,
            recv_meta, arrived, recv_x, data_arrived, recv_aux,
            eplb_mapping, eplb_replicas, eplb_load, eplb_control, layer_id, eplb_wave,
            num_tokens, my_rank, forward_slot_tid, forward_slot, forward_epoch,
        )
        prefill_expert_grouped(
            grouped_x, grouped_scale, expert_counts,
            routed_w1, routed_w1_scale, routed_w3, routed_w3_scale, routed_w2, routed_w2_scale,
            grouped_y, expert_tids,
        )
    dispatch_tid = pl.system.task_dummy(deps=[dispatch_tids])
    completion_tid = prefill_moe_combine(
        grouped_y, recv_layout, recv_expert_counts, route_to_packed, shared_out, ffn_out,
        routed_y_buf, combine_arrived, num_tokens, my_rank, dispatch_tid, expert_tids, stage_token, moe_epoch,
    )
    return completion_tid


@pl.jit.inline(auto_scope=False)
def prefill_hc_pre(
    attn_out_local: pl.Tensor,
    hc_ffn_fn: pl.Tensor,
    hc_ffn_scale: pl.Tensor,
    hc_ffn_base: pl.Tensor,
    x_mixed_local: pl.Tensor,
    post_ffn_local: pl.Tensor,
    comb_ffn_local: pl.Tensor,
    ffn_out_local: pl.Tensor,
    group_tokens: pl.Scalar[pl.INT32],
    local_base: pl.Scalar[pl.INT32],
) -> tuple[pl.Scalar[pl.INDEX], pl.Scalar[pl.INDEX]]:
    """Mix the local HC rows and count the live rows in this CP slice."""
    with pl.scope():
        x_mixed_step = x_mixed_local
        post_ffn_step = post_ffn_local
        comb_ffn_step = comb_ffn_local
        if group_tokens > 0:
            _hc_pre_prefill(
                attn_out_local, hc_ffn_fn, hc_ffn_scale, hc_ffn_base,
                x_mixed_step, post_ffn_step, comb_ffn_step,
            )
    local_rows = pl.tensor.dim(ffn_out_local, 0)
    local_valid = pl.min(local_rows, pl.max(group_tokens - local_base, 0))
    return local_rows, local_valid


@pl.jit.inline(auto_scope=False)
def prefill_wave_stage_inputs(
    x_mixed_local: pl.Tensor,
    input_ids_local: pl.Tensor,
    ffn_out_step: pl.Tensor,
    local_wave_base: pl.Scalar[pl.INDEX],
    wave_rows: pl.Scalar[pl.INDEX],
    tail_workers: pl.Scalar[pl.INDEX],
    capacity: pl.constexpr,
):
    """Slice a full wave or stage a padded tail with one ID cache line per work item."""
    if wave_rows == capacity:
        x_mixed_wave = pl.slice(x_mixed_local, [capacity, D], [local_wave_base, 0])
        input_ids_wave = pl.slice(input_ids_local, [capacity], [local_wave_base])
        ffn_wave = pl.slice(ffn_out_step, [capacity, D], [local_wave_base, 0])
    else:
        x_mixed_wave = pl.create_tensor([capacity, D], dtype=pl.BF16)
        for worker in pl.spmd(tail_workers, name_hint="prefill_moe_hidden_stage"):
            for token in pl.range(worker, capacity, pl.tile.get_block_num()):
                if token < wave_rows:
                    hidden_token = local_wave_base + token
                    x_mixed_row = x_mixed_local[hidden_token : hidden_token + 1, :]
                    x_mixed_wave[token : token + 1, :] = x_mixed_row
                else:
                    x_mixed_zero = pl.full([1, D], dtype=pl.BF16, value=0.0)
                    x_mixed_wave[token : token + 1, :] = x_mixed_zero

        input_id_count = pl.tensor.dim(input_ids_local, 0)
        input_ids_rows = pl.reshape(input_ids_local, [input_id_count, 1])
        input_ids_wave_rows = pl.create_tensor([capacity, 1], dtype=pl.INT64)
        # Each work item owns one complete cache line of IDs.
        id_tiles = (capacity + INT64_PER_CACHE_LINE - 1) // INT64_PER_CACHE_LINE
        id_workers = pl.min(id_tiles, tail_workers)
        for worker in pl.spmd(id_workers, name_hint="prefill_moe_ids_stage_tail"):
            for token_block in pl.range(worker, id_tiles, pl.tile.get_block_num()):
                token_begin = token_block * INT64_PER_CACHE_LINE
                for token_offset in pl.range(INT64_PER_CACHE_LINE):
                    token = token_begin + token_offset
                    input_id = pl.cast(0, pl.INT64)
                    if token < wave_rows:
                        local_token = local_wave_base + token
                        input_id = pl.read(input_ids_rows, [local_token, 0])
                    if token < capacity:
                        pl.write(input_ids_wave_rows, [token, 0], input_id)
        input_ids_wave = pl.reshape(input_ids_wave_rows, [capacity])
        ffn_wave = pl.create_tensor([capacity, D], dtype=pl.BF16)
    return x_mixed_wave, input_ids_wave, ffn_wave


@pl.jit.inline(auto_scope=False)
def prefill_wave_store_tail(
    ffn_out_step: pl.Tensor,
    ffn_wave: pl.Tensor,
    local_wave_base: pl.Scalar[pl.INDEX],
    wave_rows: pl.Scalar[pl.INDEX],
    ready: pl.Scalar[pl.TASK_ID],
    tail_workers: pl.Scalar[pl.INDEX],
    capacity: pl.constexpr,
) -> pl.Scalar[pl.TASK_ID]:
    """Store the live tail and zero the remaining physical FFN rows."""
    local_rows = pl.tensor.dim(ffn_out_step, 0)
    physical_rows = pl.min(capacity, local_rows - local_wave_base)
    workers = pl.min(physical_rows, tail_workers)
    with pl.spmd(workers, name_hint="prefill_moe_output_store_tail", deps=[ready]) as stored:
        worker = pl.tile.get_block_idx()
        for token in pl.range(worker, physical_rows, pl.tile.get_block_num()):
            local_token = local_wave_base + token
            if token < wave_rows:
                ffn_out_step[local_token : local_token + 1, :] = ffn_wave[token : token + 1, :]
            else:
                ffn_out_zero = pl.full([1, D], dtype=pl.BF16, value=0.0)
                ffn_out_step[local_token : local_token + 1, :] = ffn_out_zero
    return stored


@pl.jit.inline(auto_scope=False)
def prefill_hc_post(
    ffn_out_local: pl.Tensor,
    attn_out_local: pl.Tensor,
    post_ffn_local: pl.Tensor,
    comb_ffn_local: pl.Tensor,
    x_hc_local: pl.Tensor,
    group_tokens: pl.Scalar[pl.INT32],
    local_valid: pl.Scalar[pl.INDEX],
):
    """Apply HC only to live CP rows and zero the padded tail."""
    with pl.scope():
        if group_tokens > 0:
            hc_post(
                ffn_out_local, attn_out_local, post_ffn_local, comb_ffn_local,
                x_hc_local, pl.cast(local_valid, pl.INT32), T_TILE=16,
            )
    return x_hc_local


@pl.jit.inline(auto_scope=False)
def prefill_moe_local(
    attn_out_local: pl.Tensor[[PREFILL_LOCAL_T_DYN, HC_MULT, D], pl.FP32],
    hc_ffn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[3], pl.FP32],
    hc_ffn_base: pl.Tensor[[MIX_HC], pl.FP32],
    norm_w: pl.Tensor[[D], pl.BF16],
    gate_w: pl.Tensor[[N_EXPERTS_GLOBAL, D], pl.FP32],
    gate_bias: pl.Tensor[[N_EXPERTS_GLOBAL], pl.FP32],
    tid2eid: pl.Tensor[[VOCAB, TOPK], pl.INT32],
    input_ids_local: pl.Tensor[[PREFILL_LOCAL_T_DYN], pl.INT64],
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
    x_hc_local: pl.Tensor[[PREFILL_LOCAL_T_DYN, HC_MULT, D], pl.FP32],
    x_mixed_local: pl.Tensor[[PREFILL_LOCAL_T_DYN, D], pl.BF16],
    post_ffn_local: pl.Tensor[[PREFILL_LOCAL_T_DYN, HC_MULT], pl.FP32],
    comb_ffn_local: pl.Tensor[[PREFILL_LOCAL_T_DYN, HC_MULT * HC_MULT], pl.FP32],
    ffn_out_local: pl.Tensor[[PREFILL_LOCAL_T_DYN, D], pl.BF16],
    recv_meta: pld.DistributedTensor[[PREFILL_MOE_FORWARD_SLOTS * N_RANKS, META_SLOTS], pl.INT32],
    recv_x: pld.DistributedTensor[[PREFILL_MOE_FORWARD_SLOTS * PREFILL_MOE_TOTAL_CAP, D], pl.INT8],
    recv_aux: pld.DistributedTensor[[PREFILL_MOE_FORWARD_SLOTS * PREFILL_MOE_TOTAL_CAP, PREFILL_MOE_SCALE_PAD], pl.FP32],
    arrived: pld.DistributedTensor[[PREFILL_MOE_FORWARD_SLOTS * N_RANKS, 1], pl.INT32],
    data_arrived: pld.DistributedTensor[[PREFILL_MOE_FORWARD_SLOTS * N_RANKS, 1], pl.INT32],
    routed_y_buf: pld.DistributedTensor[[PREFILL_MOE_TOTAL_CAP, D], pl.BF16],
    combine_arrived: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    stage_done: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    stage_token: pl.Tensor[[1], pl.INT32],
    layer_completion: pl.Tensor[[1], pl.INT32],
    eplb_mapping: pl.Tensor[[EPLB_BANK_ROWS, N_RANKS], pl.INT32],
    eplb_replicas: pl.Tensor[[EPLB_BANK_ROWS], pl.INT32],
    eplb_load: pl.Tensor[[EPLB_LAYERS, META_SLOTS], pl.INT32],
    eplb_control: pl.Tensor[[2], pl.INT32],
    layer_id: pl.Scalar[pl.INT32],
    my_rank: pl.Scalar[pl.INT32],
    group_tokens: pl.Scalar[pl.INT32],
    local_base: pl.Scalar[pl.INT32],
) -> pl.Tensor[[PREFILL_LOCAL_T_DYN, HC_MULT, D], pl.FP32]:
    """Run one local prefill MoE layer."""
    local_rows, local_valid = prefill_hc_pre(
        attn_out_local, hc_ffn_fn, hc_ffn_scale, hc_ffn_base,
        x_mixed_local, post_ffn_local, comb_ffn_local, ffn_out_local, group_tokens, local_base,
    )
    # Every EP rank participates in every physical wave, including empty groups.
    num_waves = (local_rows + PREFILL_MOE_T_TILE - 1) // PREFILL_MOE_T_TILE
    num_waves_i32 = pl.cast(num_waves, pl.INT32)
    tail_workers = pl.min(PREFILL_MOE_T_TILE, pl.system.available_aiv_count())
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_moe_forward_slots_ready") as slots_ready_tid:
        completed_epoch = pl.read(stage_token, [0])
        pl.write(stage_token, [0], completed_epoch)
    forward_retired = pl.array.create(PREFILL_MOE_FORWARD_SLOTS, pl.TASK_ID)
    for slot in pl.range(PREFILL_MOE_FORWARD_SLOTS):
        forward_retired[slot] = slots_ready_tid
    for wave in pl.range(num_waves):
        wave_i32 = pl.cast(wave, pl.INT32)
        wave_id = layer_id * num_waves_i32 + wave_i32
        forward_slot = pl.cast(wave_id % PREFILL_MOE_FORWARD_SLOTS, pl.INT32)
        forward_slot_ready_tid = forward_retired[forward_slot]
        forward_epoch = pl.cast(wave_id // PREFILL_MOE_FORWARD_SLOTS + 1, pl.INT32)
        moe_epoch = wave_id + pl.const(1, pl.INT32)
        with pl.scope():
            ffn_out_step = ffn_out_local
            local_wave_base = wave_i32 * PREFILL_MOE_T_TILE
            # Physical rows in the fixed-capacity wave.
            wave_rows = pl.min(PREFILL_MOE_T_TILE, local_rows - local_wave_base)
            if EPLB_ENABLED:
                # CP padding rows carry no real token; route only this rank's
                # slice of the group's real tokens so they never enter the
                # exchange or the exported expert load. num_waves stays based
                # on the fixed local capacity, so every rank keeps the same
                # wave and collective structure.
                rank_active = pl.max(group_tokens - local_base - local_wave_base, 0)
                wave_rows = pl.min(wave_rows, pl.cast(rank_active, pl.INDEX))
            if group_tokens <= 0:
                wave_rows = pl.cast(0, pl.INDEX)
            wave_rows_i32 = pl.cast(wave_rows, pl.INT32)

            x_mixed_wave, input_ids_wave, ffn_wave = prefill_wave_stage_inputs(
                x_mixed_local, input_ids_local, ffn_out_step,
                local_wave_base, wave_rows, tail_workers, PREFILL_MOE_T_TILE,
            )
            # Local preparation can overlap the preceding EP exchange.
            completion_tid = prefill_moe_tile(
                x_mixed_wave,
                norm_w, gate_w, gate_bias, tid2eid, input_ids_wave,
                routed_w1, routed_w1_scale, routed_w3, routed_w3_scale,
                routed_w2, routed_w2_scale,
                shared_w1, shared_w1_scale, shared_w3, shared_w3_scale,
                shared_w2, shared_w2_scale,
                ffn_wave,
                recv_meta, recv_x, recv_aux,
                arrived, data_arrived, routed_y_buf, combine_arrived,
                eplb_mapping, eplb_replicas, eplb_load, eplb_control,
                forward_slot_ready_tid, forward_slot, forward_epoch,
                stage_token, layer_id, wave_rows_i32, my_rank, moe_epoch,
                wave_i32,
            )
            output_tids = pl.array.create(1, pl.TASK_ID)
            output_tids[0] = completion_tid
            if wave_rows < PREFILL_MOE_T_TILE:
                output_tids[0] = prefill_wave_store_tail(
                    ffn_out_step, ffn_wave, local_wave_base, wave_rows,
                    completion_tid, tail_workers, PREFILL_MOE_T_TILE,
                )
            output_store_tid = pl.system.task_dummy(deps=[output_tids])
            # Publish one globally complete wave before the windows are reused.
            with pl.at(
                level=pl.Level.CORE_GROUP,
                name_hint="prefill_moe_wave_notify",
                deps=[output_store_tid],
            ) as notify_tid:
                for peer in pl.range(N_RANKS):
                    if peer != my_rank:
                        pld.system.notify(
                            target=stage_done, peer=peer, offsets=[my_rank, 0],
                            value=1, op=pld.NotifyOp.AtomicAdd,
                        )

            with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_moe_wave_wait") as wait_tid:
                for peer in pl.range(N_RANKS):
                    if peer != my_rank:
                        pld.system.defer_wait(
                            signal=stage_done, offsets=[peer, 0],
                            expected=moe_epoch, cmp=pld.WaitCmp.Ge,
                        )

            with pl.at(
                level=pl.Level.CORE_GROUP,
                name_hint="prefill_moe_wave_publish",
                deps=[output_store_tid, notify_tid, wait_tid],
            ) as wave_retired_tid:
                pl.write(stage_token, [0], moe_epoch)
            forward_retired[forward_slot] = wave_retired_tid

    with pl.at(level=pl.Level.CORE_GROUP, name_hint="prefill_moe_layer_complete"):
        completed_epoch = pl.read(stage_token, [0])
        if completed_epoch >= 0:
            pl.write(layer_completion, [0], layer_id + pl.const(1, pl.INT32))

    return prefill_hc_post(
        ffn_out_local, attn_out_local, post_ffn_local, comb_ffn_local,
        x_hc_local, group_tokens, local_valid,
    )


@pl.jit.inline(auto_scope=False)
def prefill_moe(
    attn_out: pl.Tensor[[PREFILL_GROUP_T_DYN, HC_MULT, D], pl.FP32],
    hc_ffn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[3], pl.FP32],
    hc_ffn_base: pl.Tensor[[MIX_HC], pl.FP32],
    norm_w: pl.Tensor[[D], pl.BF16],
    gate_w: pl.Tensor[[N_EXPERTS_GLOBAL, D], pl.FP32],
    gate_bias: pl.Tensor[[N_EXPERTS_GLOBAL], pl.FP32],
    tid2eid: pl.Tensor[[VOCAB, TOPK], pl.INT32],
    input_ids: pl.Tensor[[PREFILL_LOCAL_T_DYN], pl.INT64],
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
    x_hc: pl.Tensor[[PREFILL_GROUP_T_DYN, HC_MULT, D], pl.FP32],
    x_mixed: pl.Tensor[[PREFILL_GROUP_T_DYN, D], pl.BF16],
    post_ffn: pl.Tensor[[PREFILL_GROUP_T_DYN, HC_MULT], pl.FP32],
    comb_ffn: pl.Tensor[[PREFILL_GROUP_T_DYN, HC_MULT * HC_MULT], pl.FP32],
    ffn_out: pl.Tensor[[PREFILL_LOCAL_T_DYN, D], pl.BF16],
    recv_meta: pld.DistributedTensor[[PREFILL_MOE_FORWARD_SLOTS * N_RANKS, META_SLOTS], pl.INT32],
    recv_x: pld.DistributedTensor[[PREFILL_MOE_FORWARD_SLOTS * PREFILL_MOE_TOTAL_CAP, D], pl.INT8],
    recv_aux: pld.DistributedTensor[[PREFILL_MOE_FORWARD_SLOTS * PREFILL_MOE_TOTAL_CAP, PREFILL_MOE_SCALE_PAD], pl.FP32],
    arrived: pld.DistributedTensor[[PREFILL_MOE_FORWARD_SLOTS * N_RANKS, 1], pl.INT32],
    data_arrived: pld.DistributedTensor[[PREFILL_MOE_FORWARD_SLOTS * N_RANKS, 1], pl.INT32],
    routed_y_buf: pld.DistributedTensor[[PREFILL_MOE_TOTAL_CAP, D], pl.BF16],
    combine_arrived: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    stage_done: pld.DistributedTensor[[N_RANKS, 1], pl.INT32],
    stage_token: pl.Tensor[[1], pl.INT32],
    layer_completion: pl.Tensor[[1], pl.INT32],
    gather_window: pld.DistributedTensor[[PREFILL_GROUP_CAP, D], pl.BF16],
    gather_signal: pld.DistributedTensor[[TP_SIZE, 1], pl.INT32],
    eplb_mapping: pl.Tensor[[EPLB_BANK_ROWS, N_RANKS], pl.INT32],
    eplb_replicas: pl.Tensor[[EPLB_BANK_ROWS], pl.INT32],
    eplb_load: pl.Tensor[[EPLB_LAYERS, META_SLOTS], pl.INT32],
    eplb_control: pl.Tensor[[2], pl.INT32],
    group_base: pl.Scalar[pl.INT32],
    tp_rank: pl.Scalar[pl.INT32],
    layer_id: pl.Scalar[pl.INT32],
    my_rank: pl.Scalar[pl.INT32],
    group_tokens: pl.Scalar[pl.INT32],
) -> pl.Scalar[pl.TASK_ID]:
    """Materialize one CP-replicated prefill MoE layer."""
    local_rows = pl.tensor.dim(ffn_out, 0)
    local_base = tp_rank * local_rows
    local_end = local_base + local_rows
    attn_out_local = attn_out[local_base : local_end, :, :]
    x_hc_local = x_hc[local_base : local_end, :, :]
    x_mixed_local = x_mixed[local_base : local_end, :]
    post_ffn_local = post_ffn[local_base : local_end, :]
    comb_ffn_local = comb_ffn[local_base : local_end, :]
    prefill_moe_local(
        attn_out_local,
        hc_ffn_fn, hc_ffn_scale, hc_ffn_base,
        norm_w, gate_w, gate_bias, tid2eid, input_ids,
        routed_w1, routed_w1_scale, routed_w3, routed_w3_scale,
        routed_w2, routed_w2_scale,
        shared_w1, shared_w1_scale, shared_w3, shared_w3_scale,
        shared_w2, shared_w2_scale,
        x_hc_local, x_mixed_local, post_ffn_local, comb_ffn_local, ffn_out,
        recv_meta, recv_x, recv_aux, arrived, data_arrived,
        routed_y_buf, combine_arrived, stage_done, stage_token, layer_completion,
        eplb_mapping, eplb_replicas, eplb_load, eplb_control,
        layer_id, my_rank, group_tokens, local_base,
    )
    materialize_tids = pl.array.create(1, pl.TASK_ID)
    with pl.scope():
        if group_tokens > 0:
            materialize_ready_tid = pl.system.task_dummy(deps=[])
            hc_full_tid = prefill_cp_materialize_hc_full(
                x_hc_local, x_hc,
                gather_window, gather_signal, group_base, tp_rank, materialize_ready_tid,
            )
            mixed_full_tid = prefill_cp_token_allgather_into(
                x_mixed_local, x_mixed,
                gather_window, gather_signal, group_base, tp_rank, hc_full_tid,
            )
            materialize_tids[0] = prefill_cp_materialize_ffn_coeffs(
                post_ffn_local, comb_ffn_local, post_ffn, comb_ffn,
                gather_window, gather_signal, group_base, tp_rank, mixed_full_tid,
            )
    return pl.system.task_dummy(deps=[materialize_tids])
