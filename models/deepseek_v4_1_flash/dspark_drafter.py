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
"""Build V4.1 DSpark context KV and run draft queries."""

import argparse
import inspect

import pypto.language as pl
import pypto.language.distributed as pld
import torch

import config as C
from config import (
    BLOCK_SIZE, B_DYN, DECODE_BATCH, EP_SIZE, FLASH, MOE_TOKENS, TABLE_DYN, WINDOW_CACHE_BYTES,
    DSPARK_DRAFT_LAYERS, DSPARK_N_ROUTED_EXPERTS, DSPARK_NUM_EXPERTS_PER_TOK,
    DSPARK_NOISE_TOKEN_ID, DSPARK_QUERY_WIDTH, DSPARK_SWA_INDEX_WIDTH,
)
from decode_metadata import (
    REJECTION_STATE_META_WIDTH, ROPE_ROWS_DYN, STATE_ANCHOR, STATE_DRAFT_COUNT, STATE_GENERATION, STATE_LIMIT,
    STATE_TOKEN_WIDTH, STATE_VALID,
)
from rmsnorm import _rms_norm_rows, rms_norm
from mega_moe import (
    FP4_PANEL_ROWS, MX_PACKED_LANE_COLS, MX_W1_PACKED_ROWS, MX_W2_PACKED_ROWS, MX_W3_PACKED_ROWS,
    megamoe, use_packed_decode_weights, workspace_layout,
)
from input_pack import pack_x_hc
from decode_moe import (
    BALANCED_ROUTING, NATIVE_EPLB_DECODE, REQUESTED_DRAFT_LOGICAL_EXPERTS, decode_ffn_kernel,
    initialize_balanced_routes, resolve_logical_experts,
    route_decode_megamoe, route_decode_megamoe_eplb,
)

from gate import MEGA_GATE_MAX_SPLITS
from hc import FIXED_HC_ROW_LIMIT, hc_post, mega_mhc, hc_pre, mega_mhc_moe
from qkv_proj_rope import NATIVE_WEIGHT_BYTES
from dspark_attn import dspark_attn
from qkv_proj_rope import PROJ_M_TILE as KV_M_TILE
from qkv_proj_rope import WINDOW_ROW_TILE, _window_postprocess, qkv_quant
from utils import forward_replay_weight_shapes


# Dynamic shape variables.
T_DYN = pl.dynamic("DSPARK_CONTEXT_T_DYN")
PROJ_ROWS_DYN = pl.dynamic("DSPARK_PROJ_ROWS_DYN")
PROJ_SCALE_ROWS_DYN = pl.dynamic("DSPARK_PROJ_SCALE_ROWS_DYN")

_shape_parser = argparse.ArgumentParser(add_help=False)
_shape_parser.add_argument("--draft-weight-bank-size", type=int, choices=(1, DSPARK_DRAFT_LAYERS))
_shape_parser.add_argument("--draft-experts-per-rank", type=int, default=DSPARK_N_ROUTED_EXPERTS // EP_SIZE)
_shape_parser.add_argument("--packed-routed-weights", action=argparse.BooleanOptionalAction)
_shape_parser.add_argument("--runtime-dir", default=None)
_shape_options = _shape_parser.parse_known_args()[0]
_default_bank_size = DSPARK_DRAFT_LAYERS
_default_packed = False
if _shape_options.runtime_dir and (
    _shape_options.draft_weight_bank_size is None or _shape_options.packed_routed_weights is None
):
    _replay_shapes = forward_replay_weight_shapes(_shape_options.runtime_dir)
    _draft_prefix = "draft_" if "draft_main_proj_weight" in _replay_shapes else ""
    _replay_qkv = _replay_shapes.get(_draft_prefix + "wqkv")
    _replay_routed_w1 = _replay_shapes.get(_draft_prefix + "routed_w1")
    if _replay_qkv is not None:
        _default_bank_size = _replay_qkv[1]
    if _replay_routed_w1 is not None:
        _default_packed = _replay_routed_w1[-1] == FP4_PANEL_ROWS * MX_PACKED_LANE_COLS
if (
    _shape_options.draft_experts_per_rank <= 0
    or not DSPARK_NUM_EXPERTS_PER_TOK <= EP_SIZE * _shape_options.draft_experts_per_rank <= 1024
):
    _shape_parser.error("--draft-experts-per-rank must give between draft TopK and 1024 routed physical slots")


# model config
D = FLASH.hidden_size
HC_MULT = FLASH.hc_mult
HC_DIM = FLASH.hc_dim
MIX_HC = FLASH.mix_hc
HEAD_DIM = FLASH.head_dim
ROPE_DIM = FLASH.qk_rope_head_dim
Q_LORA = FLASH.q_lora_rank
LOCAL_H = FLASH.num_attention_heads
LOCAL_O_GROUPS = FLASH.o_groups
O_LORA = FLASH.o_lora_rank
O_GROUP_IN = FLASH.num_attention_heads * HEAD_DIM // FLASH.o_groups
LOCAL_O_WIDTH = LOCAL_O_GROUPS * O_LORA
VOCAB = FLASH.vocab_size
DRAFT_WEIGHT_BANK_SIZE = _shape_options.draft_weight_bank_size or _default_bank_size
if DRAFT_WEIGHT_BANK_SIZE not in (1, DSPARK_DRAFT_LAYERS):
    _shape_parser.error(f"draft weight bank size must be 1 or {DSPARK_DRAFT_LAYERS}")
N_LOCAL_EXPERTS = _shape_options.draft_experts_per_rank
TOPK = DSPARK_NUM_EXPERTS_PER_TOK
N_EXPERTS = resolve_logical_experts(REQUESTED_DRAFT_LOGICAL_EXPERTS, EP_SIZE * N_LOCAL_EXPERTS, TOPK)
MOE_INTER = FLASH.moe_intermediate_size
MX_GROUP = FLASH.weight_block_size[0]

MAIN_IN = DSPARK_DRAFT_LAYERS * D
DSPARK_WINDOW = FLASH.sliding_window


# Input packing tile.
PACK_X_HC_TILE = D if MOE_TOKENS >= 64 else D // 2 if MOE_TOKENS >= 32 else D // 4
MARKOV_REQUEST_TILE = (DECODE_BATCH + 63) // 64 * 64

# Context KV tiles.
CONTEXT_KV_WIDTH = DSPARK_DRAFT_LAYERS * HEAD_DIM
CONTEXT_DECODE_ROWS = DECODE_BATCH * C.DECODE_SEQ
# The draft KV projection needs only one 16-row Cube panel for up
# to four requests. Each active request contributes at most four rows.
CONTEXT_DECODE_M_TILE = 16 if CONTEXT_DECODE_ROWS <= 16 else (
    32 if CONTEXT_DECODE_ROWS <= 32 else 64 if CONTEXT_DECODE_ROWS <= 128 else 128
)
CONTEXT_DECODE_N_TILE = 64 if CONTEXT_DECODE_ROWS <= 64 else 128
WINDOW_CONTEXT_SMALL_ROW_TILE = 2
WINDOW_CONTEXT_ROW_TILE = 4
CONTEXT_DECODE_PUBLISH_ROW_TILE = WINDOW_CONTEXT_SMALL_ROW_TILE if CONTEXT_DECODE_ROWS <= 128 else WINDOW_CONTEXT_ROW_TILE

# Projection tiles.
PROJ_MAX_M_TILE = 256
PROJ_N_TILE = 160
QUANT_M_TILE = 32
QUANT_K_TILE = 1024


MOE_WORKSPACE_BYTES, MOE_INPUT_PAYLOAD_OFFSET, MOE_INPUT_SCALE_OFFSET = workspace_layout(EP_SIZE, N_LOCAL_EXPERTS, MOE_TOKENS, TOPK, D, MOE_INTER)
DRAFT_FFN_ROWS = DECODE_BATCH * DSPARK_QUERY_WIDTH
FUSE_DRAFT_FFN = (
    NATIVE_EPLB_DECODE and N_EXPERTS <= 384 and DRAFT_FFN_ROWS <= MOE_TOKENS <= FIXED_HC_ROW_LIMIT
    and MOE_TOKENS % 16 == 0 and TOPK == 3
)
BALANCED_SLOTS = N_LOCAL_EXPERTS if BALANCED_ROUTING else 0
_decode_draft_ffn = decode_ffn_kernel(
    "_decode_draft_ffn", MOE_TOKENS, N_EXPERTS, N_LOCAL_EXPERTS, TOPK, fixed_rows=DRAFT_FFN_ROWS,
)

PACK_ROUTED_WEIGHTS = _default_packed
if _shape_options.packed_routed_weights is not None:
    PACK_ROUTED_WEIGHTS = _shape_options.packed_routed_weights and use_packed_decode_weights(MOE_TOKENS, N_LOCAL_EXPERTS, TOPK)
PANEL_ROWS = FP4_PANEL_ROWS if PACK_ROUTED_WEIGHTS else 1
WEIGHT_PANEL_BYTES = PANEL_ROWS * MX_PACKED_LANE_COLS
W1_DEVICE_ROWS = MX_W1_PACKED_ROWS // PANEL_ROWS
W2_DEVICE_ROWS = MX_W2_PACKED_ROWS // PANEL_ROWS
W3_DEVICE_ROWS = MX_W3_PACKED_ROWS // PANEL_ROWS


@pl.jit.inline
def _quantize_payload(
    source: pl.Tile[[QUANT_M_TILE, QUANT_K_TILE], pl.BF16, pl.Mem.Vec],
    quant_bytes: pl.Tile[[QUANT_M_TILE * QUANT_K_TILE], pl.INT8, pl.Mem.Vec],
    row_pairs: pl.Tile[[QUANT_M_TILE * QUANT_K_TILE // 64], pl.UINT16, pl.Mem.Vec],
    maxima_buf: pl.Tile[[QUANT_M_TILE * QUANT_K_TILE // MX_GROUP], pl.FP32, pl.Mem.Vec],
    inv_buf: pl.Tile[[QUANT_M_TILE * QUANT_K_TILE // MX_GROUP], pl.BF16, pl.Mem.Vec],
):
    flat = pl.reshape(source, [QUANT_M_TILE * QUANT_K_TILE])
    payload_bytes = pl.reinterpret_view(quant_bytes, pl.UINT8)
    scale_bytes = pl.reinterpret_view(row_pairs, pl.UINT8, shape=[QUANT_M_TILE * QUANT_K_TILE // 32])
    with pl.reg_scope(auto_sync=False):
        mask128 = pl.reg.full_mask(lanes=128)
        abs_mask = pl.reg.broadcast(32767, lanes=128, dtype=pl.UINT16)
        for j in pl.hardware_loop(128):
            lo = pl.reg.load(flat, offset=j * 256, lanes=128)
            hi = pl.reg.load(flat, offset=j * 256 + 128, lanes=128)
            even, odd = pl.reg.dintlv(lo, hi)
            even_bits = pl.reg.interpret_cast(even, dtype=pl.UINT16)
            odd_bits = pl.reg.interpret_cast(odd, dtype=pl.UINT16)
            abs_even = pl.reg.bitwise_and(even_bits, abs_mask)
            abs_odd = pl.reg.bitwise_and(odd_bits, abs_mask)
            maximum = pl.reg.maximum(abs_even, abs_odd, mask128)
            maxima = pl.reg.reduce_max(maximum, mask128, group_size=16)
            amax_bf16 = pl.reg.interpret_cast(maxima, dtype=pl.BF16)
            amax = pl.reg.convert(amax_bf16, dtype=pl.FP32)
            _max = pl.reg.store(maxima_buf, offset=j * 8, value=amax)
        pl.reg.mem_bar("VST_VLD")
        mask64 = pl.reg.full_mask(lanes=64)
        exp_offset = pl.reg.broadcast(4229955583, lanes=64, dtype=pl.UINT32)
        exp_mask = pl.reg.broadcast(2139095040, lanes=64, dtype=pl.UINT32)
        inverse_base = pl.reg.broadcast(2130706432, lanes=64, dtype=pl.UINT32)
        for pair in pl.hardware_loop(16):
            maxima_pair = pl.reg.load(maxima_buf, offset=pair * 64, lanes=64)
            bounded = pl.reg.maximums(maxima_pair, 1e-4, mask64)
            bounded_bits = pl.reg.interpret_cast(bounded, dtype=pl.UINT32)
            exponent = pl.reg.add(bounded_bits, exp_offset)
            shared = pl.reg.bitwise_and(exponent, exp_mask)
            inverse_bits = pl.reg.sub(inverse_base, shared)
            inverse = pl.reg.interpret_cast(inverse_bits, dtype=pl.FP32)
            inverse_bf16 = pl.reg.convert(inverse, dtype=pl.BF16, rounding="R", saturate=True)
            _inv = pl.reg.store(inv_buf, offset=pair * 64, value=inverse_bf16)
            codes = pl.reg.shift_rights(shared, 23, mask64)
            packed = pl.reg.convert(codes, dtype=pl.UINT8, saturate=False)
            _s = pl.reg.store(scale_bytes, offset=pair * 64, value=packed)
        pl.reg.mem_bar("VST_VLD")
        for j in pl.hardware_loop(128):
            lo = pl.reg.load(flat, offset=j * 256, lanes=128)
            hi = pl.reg.load(flat, offset=j * 256 + 128, lanes=128)
            even, odd = pl.reg.dintlv(lo, hi)
            inv = pl.reg.load(inv_buf, offset=j * 8, lanes=8)
            inv_bits = pl.reg.interpret_cast(inv, dtype=pl.UINT16)
            inv_wide = pl.reg.group_broadcast(inv_bits, lanes=128)
            reciprocal = pl.reg.interpret_cast(inv_wide, dtype=pl.BF16)
            qe = pl.reg.mul(even, reciprocal)
            qo = pl.reg.mul(odd, reciprocal)
            qlo, qhi = pl.reg.intlv(qe, qo)
            lo_f32 = pl.reg.convert(qlo, dtype=pl.FP32)
            hi_f32 = pl.reg.convert(qhi, dtype=pl.FP32)
            lo_fp8 = pl.reg.convert(lo_f32, dtype=pl.FP8E4M3FN, rounding="R", saturate=True)
            hi_fp8 = pl.reg.convert(hi_f32, dtype=pl.FP8E4M3FN, rounding="R", saturate=True)
            lo_bytes = pl.reg.interpret_cast(lo_fp8, dtype=pl.UINT8)
            hi_bytes = pl.reg.interpret_cast(hi_fp8, dtype=pl.UINT8)
            _q0 = pl.reg.store(payload_bytes, offset=j * 256, value=lo_bytes)
            _q1 = pl.reg.store(payload_bytes, offset=j * 256 + 128, value=hi_bytes)
    payload = pl.reinterpret_view(pl.reshape(quant_bytes, [QUANT_M_TILE, QUANT_K_TILE]), pl.FP8E4M3FN)
    return payload


@pl.jit.inline
def _pack_projection_scale(
    row_pairs: pl.Tile[[QUANT_M_TILE * QUANT_K_TILE // 64], pl.UINT16, pl.Mem.Vec],
    pairs: pl.Tile[[QUANT_M_TILE * QUANT_K_TILE // 64], pl.UINT16, pl.Mem.Vec],
):
    with pl.reg_scope(auto_sync=False):
        lane = pl.reg.index_gen(0, lanes=128, dtype=pl.UINT16)
        full = pl.reg.full_mask(lanes=128)
        row_id_zz = pl.reg.bitwise_and(lane, pl.reg.broadcast(15, lanes=128, dtype=pl.UINT16))
        row_offset_zz = pl.reg.shift_lefts(row_id_zz, 4, full)
        pair_zz = pl.reg.shift_rights(lane, 4, full)
        gather_idx_zz = pl.reg.bitwise_or(row_offset_zz, pair_zz)
        for panel in pl.unroll(2):
            for group in pl.unroll(2):
                gathered_zz = pl.reg.gather(row_pairs, gather_idx_zz, full, base_offset=panel * 256 + group * 8)
                _out_zz = pl.reg.store(pairs, offset=panel * 256 + group * 128, value=gathered_zz)
    # The returned byte vector is reshaped by the caller for its GM layout.
    scale_bytes = pl.reinterpret_view(pairs, pl.UINT8, shape=[QUANT_M_TILE * QUANT_K_TILE // MX_GROUP])
    return pl.reinterpret_view(scale_bytes, pl.FP8E8M0)


def dspark_proj_tiling(rows: int) -> tuple[int, int, int, int]:
    m_tile = min(PROJ_MAX_M_TILE, max(QUANT_M_TILE, 1 << (rows - 1).bit_length()))
    mad_n_tile = 80 if m_tile == 256 else 160
    n_pad_tile = (mad_n_tile + 31) // 32 * 32
    scale_k_tile = 64 if m_tile == 256 else 392 if m_tile == 128 else 480
    return m_tile, mad_n_tile, n_pad_tile, scale_k_tile


@pl.jit.inline(auto_scope=False)
def _quantize_context(
    target_hidden: pl.Tensor,
    payload: pl.Tensor[[PROJ_ROWS_DYN, MAIN_IN], pl.FP8E4M3FN],
    scales: pl.Tensor[[PROJ_SCALE_ROWS_DYN, 16 * (MAIN_IN // MX_GROUP)], pl.FP8E8M0],
    num_tokens: pl.Scalar[pl.INDEX],
    tasks: pl.Scalar[pl.INDEX],
    worker: pl.Scalar[pl.INDEX],
):
    workers = pl.tile.get_block_num()
    pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 0)
    pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 1)
    pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
    for base in pl.range(worker, tasks, 2 * workers):
        for bank in pl.unroll(2):
            work = base + bank * workers
            if work < tasks:
                row = work // (MAIN_IN // QUANT_K_TILE) * QUANT_M_TILE
                k = work % (MAIN_IN // QUANT_K_TILE) * QUANT_K_TILE
                live = pl.max(1, pl.min(QUANT_M_TILE, num_tokens - row))
                pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, bank)
                source: pl.Tile[[QUANT_M_TILE, QUANT_K_TILE], pl.BF16, pl.MemRef("native_quant_input", slots=2)[bank], pl.Mem.Vec] = pl.load(
                    target_hidden, [pl.min(row, num_tokens - 1), k], [QUANT_M_TILE, QUANT_K_TILE], valid_shape=[live, QUANT_K_TILE],
                )
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, bank)
                pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, bank)
                full = pl.set_validshape(pl.tile.fillpad_inplace(source, pad_value=pl.PadValue.zero), QUANT_M_TILE, QUANT_K_TILE)
                quant_bytes: pl.Tile[[QUANT_M_TILE*QUANT_K_TILE], pl.INT8, pl.MemRef("native_quant_payload", slots=2)[bank], pl.Mem.Vec] = pl.create_tile(
                    [QUANT_M_TILE * QUANT_K_TILE], dtype=pl.INT8, target_memory=pl.Mem.Vec,
                )
                row_pairs: pl.Tile[[QUANT_M_TILE*QUANT_K_TILE//64], pl.UINT16, pl.MemRef("native_row_pairs", slots=2)[bank], pl.Mem.Vec] = pl.create_tile(
                    [QUANT_M_TILE * QUANT_K_TILE // 64], dtype=pl.UINT16, target_memory=pl.Mem.Vec,
                )
                maxima_buf: pl.Tile[[QUANT_M_TILE*QUANT_K_TILE//32], pl.FP32, pl.MemRef("native_amax", slots=2)[bank], pl.Mem.Vec] = pl.create_tile(
                    [QUANT_M_TILE * QUANT_K_TILE // 32], dtype=pl.FP32, target_memory=pl.Mem.Vec,
                )
                inv_buf: pl.Tile[[QUANT_M_TILE*QUANT_K_TILE//32], pl.BF16, pl.MemRef("native_inverse", slots=2)[bank], pl.Mem.Vec] = pl.create_tile(
                    [QUANT_M_TILE * QUANT_K_TILE // 32], dtype=pl.BF16, target_memory=pl.Mem.Vec,
                )
                q = _quantize_payload(full, quant_bytes, row_pairs, maxima_buf, inv_buf)
                pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, bank)
                pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, bank)
                pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, bank)
                payload = pl.store(q, [row, k], payload, cache=pl.CachePolicy.NOT_ALLOC_CLEAN)
                pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
                pairs: pl.Tile[[QUANT_M_TILE*QUANT_K_TILE//64], pl.UINT16, pl.MemRef("native_gather_pairs"), pl.Mem.Vec] = pl.create_tile(
                    [QUANT_M_TILE * QUANT_K_TILE // 64], dtype=pl.UINT16, target_memory=pl.Mem.Vec,
                )
                sc = _pack_projection_scale(row_pairs, pairs)
                pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 2)
                pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 2)
                packed_zz = pl.reshape(sc, [2, QUANT_M_TILE * QUANT_K_TILE // 64])
                scales = pl.store(packed_zz, [row // 16, k // MX_GROUP * 16], scales, cache=pl.CachePolicy.NOT_ALLOC_CLEAN)
                pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 0)
    pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 1)
    pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.V, 0)
    return payload, scales


@pl.jit.inline(auto_scope=False)
def _project(
    M_TILE: pl.constexpr,
    MAD_N: pl.constexpr,
    N_PAD: pl.constexpr,
    SCALE_K: pl.constexpr,
    SINGLE_M: pl.constexpr,
    payload: pl.Tensor,
    scales: pl.Tensor,
    main_proj_weight: pl.Tensor[[D, MAIN_IN], pl.FP8E4M3FN],
    main_proj_scale: pl.Tensor,
    projected: pl.Tensor,
    padded_rows: pl.Scalar[pl.INDEX],
    worker: pl.Scalar[pl.INDEX],
):
    weight_scale = pl.tensor.view(main_proj_scale, [MAIN_IN // MX_GROUP, D], layout=pl.MX_B_NN)
    workers = pl.tile.get_block_num()
    for column_tile in pl.range(worker, D // PROJ_N_TILE, workers):
        col = column_tile * PROJ_N_TILE
        row_extent = M_TILE
        if not SINGLE_M:
            row_extent = padded_rows
        for row in pl.range(0, row_extent, M_TILE):
            # Reinterpret a static M tile within the dynamic packed scale backing.
            scale_window = pl.tensor.view(scales, [M_TILE // 16, 16 * (MAIN_IN // MX_GROUP)], offsets=[row // 16, 0])
            activation_scale = pl.tensor.view(scale_window, [M_TILE, MAIN_IN // MX_GROUP], layout=pl.MX_A_ZZ)
            acc0 = pl.set_validshape(pl.tile.create([M_TILE, N_PAD], dtype=pl.FP32, target_memory=pl.Mem.Acc), M_TILE, MAD_N)
            if MAD_N == 80:
                acc1 = pl.set_validshape(pl.tile.create([M_TILE, N_PAD], dtype=pl.FP32, target_memory=pl.Mem.Acc), M_TILE, MAD_N)
            for e in pl.unroll(4):
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, e)
            for e in pl.unroll(2):
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, e + 4)
            for e in pl.unroll(2):
                pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, e)
            for chunk in pl.range((MAIN_IN // MX_GROUP + SCALE_K - 1) // SCALE_K):
                sfslot = chunk % 2
                sg = chunk * SCALE_K
                live = pl.min(SCALE_K, MAIN_IN // MX_GROUP - sg)
                group = chunk * (SCALE_K // 8)
                slot = group % 4
                k = group * 256
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, slot)
                a_l1_first_write: pl.Tile[[M_TILE, 256], pl.FP8E4M3FN, pl.MemRef("a_l1", slots=4)[slot], pl.Mem.Mat] = pl.load(
                    payload, [row, k], [M_TILE, 256], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NORMAL_FIRST_VICTIM
                )
                b_panel0_first_write: pl.Tile[[N_PAD, 256], pl.FP8E4M3FN, pl.MemRef("b_l1_0", slots=4)[slot], pl.Mem.Mat] = pl.load(
                    main_proj_weight,
                    [col, k],
                    [N_PAD, 256],
                    valid_shape=[MAD_N, 256],
                    target_memory=pl.Mem.Mat,
                    cache=pl.CachePolicy.NOT_ALLOC_KEEP,
                )
                if MAD_N == 80:
                    b_panel1_first_write: pl.Tile[[N_PAD, 256], pl.FP8E4M3FN, pl.MemRef("b_l1_1", slots=4)[slot], pl.Mem.Mat] = pl.load(
                        main_proj_weight,
                        [col + 80, k],
                        [N_PAD, 256],
                        valid_shape=[MAD_N, 256],
                        target_memory=pl.Mem.Mat,
                        cache=pl.CachePolicy.NOT_ALLOC_KEEP,
                    )
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, slot)
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, sfslot + 4)
                sa_l1: pl.Tile[[M_TILE, SCALE_K], pl.FP8E8M0, pl.MemRef("a_s", slots=2)[sfslot], pl.Mem.Mat] = pl.load(
                    activation_scale, [0, sg], [M_TILE, SCALE_K], valid_shape=[M_TILE, live], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NORMAL_FIRST_VICTIM
                )
                sb_panel0: pl.Tile[[SCALE_K, N_PAD], pl.FP8E8M0, pl.MemRef("b_s0", slots=2)[sfslot], pl.Mem.Mat] = pl.load(
                    weight_scale, [sg, col], [SCALE_K, N_PAD], valid_shape=[live, MAD_N], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP
                )
                if MAD_N == 80:
                    sb_panel1: pl.Tile[[SCALE_K, N_PAD], pl.FP8E8M0, pl.MemRef("b_s1", slots=2)[sfslot], pl.Mem.Mat] = pl.load(
                        weight_scale, [sg, col + 80], [SCALE_K, N_PAD], valid_shape=[live, MAD_N], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP
                    )
                pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, sfslot + 4)
                for sub in pl.range(pl.min(SCALE_K // 8, MAIN_IN // 256 - chunk * (SCALE_K // 8))):
                    group = chunk * (SCALE_K // 8) + sub
                    slot = group % 4
                    k = group * 256
                    if sub > 0:
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, slot)
                        a_l1_write: pl.Tile[[M_TILE, 256], pl.FP8E4M3FN, pl.MemRef("a_l1", slots=4)[slot], pl.Mem.Mat] = pl.load(
                            payload, [row, k], [M_TILE, 256], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NORMAL_FIRST_VICTIM
                        )
                        b_panel0_write: pl.Tile[[N_PAD, 256], pl.FP8E4M3FN, pl.MemRef("b_l1_0", slots=4)[slot], pl.Mem.Mat] = pl.load(
                            main_proj_weight,
                            [col, k],
                            [N_PAD, 256],
                            valid_shape=[MAD_N, 256],
                            target_memory=pl.Mem.Mat,
                            cache=pl.CachePolicy.NOT_ALLOC_KEEP,
                        )
                        if MAD_N == 80:
                            b_panel1_write: pl.Tile[[N_PAD, 256], pl.FP8E4M3FN, pl.MemRef("b_l1_1", slots=4)[slot], pl.Mem.Mat] = pl.load(
                                main_proj_weight,
                                [col + 80, k],
                                [N_PAD, 256],
                                valid_shape=[MAD_N, 256],
                                target_memory=pl.Mem.Mat,
                                cache=pl.CachePolicy.NOT_ALLOC_KEEP,
                            )
                        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, slot)
                    a_l1: pl.Tile[[M_TILE, 256], pl.FP8E4M3FN, pl.MemRef("a_l1", slots=4)[slot], pl.Mem.Mat] = pl.tile.create(
                        [M_TILE, 256], dtype=pl.FP8E4M3FN, target_memory=pl.Mem.Mat,
                    )
                    b_panel0: pl.Tile[[N_PAD, 256], pl.FP8E4M3FN, pl.MemRef("b_l1_0", slots=4)[slot], pl.Mem.Mat] = pl.tile.create(
                        [N_PAD, 256], dtype=pl.FP8E4M3FN, target_memory=pl.Mem.Mat,
                    )
                    b_panel0_read = pl.set_validshape(b_panel0, MAD_N, 256)
                    if MAD_N == 80:
                        b_panel1: pl.Tile[[N_PAD, 256], pl.FP8E4M3FN, pl.MemRef("b_l1_1", slots=4)[slot], pl.Mem.Mat] = pl.tile.create(
                            [N_PAD, 256], dtype=pl.FP8E4M3FN, target_memory=pl.Mem.Mat,
                        )
                        b_panel1_read = pl.set_validshape(b_panel1, MAD_N, 256)
                    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, slot)
                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
                    a0: pl.Tile[[M_TILE, 128], pl.FP8E4M3FN, pl.MemRef("a_l0_0"), pl.Mem.Left] = pl.tile.extract(
                        a_l1, 0, 0, [M_TILE, 128], target_memory=pl.Mem.Left
                    )
                    b00: pl.Tile[[128, N_PAD], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(
                        pl.tile.transpose_view(b_panel0_read), 0, 0, [128, N_PAD], target_memory=pl.Mem.Right
                    )
                    if sub == 0:
                        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, sfslot + 4)
                    sa0: pl.Tile[[M_TILE, 4], pl.FP8E8M0, pl.MemRef("a_s_l0", slots=2)[0], pl.Mem.LeftScale] = pl.tile.extract(sa_l1, 0, sub * 8 + 0, [M_TILE, 4], target_memory=pl.Mem.LeftScale)
                    sb00: pl.Tile[[4, N_PAD], pl.FP8E8M0, pl.MemRef("b_s_l0", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(
                        sb_panel0, sub * 8 + 0, 0, [4, N_PAD], target_memory=pl.Mem.RightScale
                    )
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0)
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0)
                    if group == 0:
                        acc0 = pl.matmul_mx(a0, sa0, b00, sb00, acc_phase=pl.AccPhase.Partial)
                    else:
                        acc0 = pl.matmul_mx_acc(acc0, a0, sa0, b00, sb00, acc_phase=pl.AccPhase.Partial)
                    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
                    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
                    a1: pl.Tile[[M_TILE, 128], pl.FP8E4M3FN, pl.MemRef("a_l0_1"), pl.Mem.Left] = pl.tile.extract(
                        a_l1, 0, 128, [M_TILE, 128], target_memory=pl.Mem.Left
                    )
                    b01: pl.Tile[[128, N_PAD], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(
                        pl.tile.transpose_view(b_panel0_read), 128, 0, [128, N_PAD], target_memory=pl.Mem.Right
                    )
                    sa1: pl.Tile[[M_TILE, 4], pl.FP8E8M0, pl.MemRef("a_s_l0", slots=2)[1], pl.Mem.LeftScale] = pl.tile.extract(sa_l1, 0, sub * 8 + 4, [M_TILE, 4], target_memory=pl.Mem.LeftScale)
                    sb01: pl.Tile[[4, N_PAD], pl.FP8E8M0, pl.MemRef("b_s_l0", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(
                        sb_panel0, sub * 8 + 4, 0, [4, N_PAD], target_memory=pl.Mem.RightScale
                    )
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1)
                    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1)
                    if group == MAIN_IN // 256 - 1:
                        acc0 = pl.matmul_mx_acc(acc0, a1, sa1, b01, sb01, acc_phase=pl.AccPhase.Final)
                        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
                        projected = pl.store(acc0, [row, col], projected, st_phase=pl.STPhase.Final, cache=pl.CachePolicy.NOT_ALLOC_CLEAN)
                    else:
                        acc0 = pl.matmul_mx_acc(acc0, a1, sa1, b01, sb01, acc_phase=pl.AccPhase.Partial)
                        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
                    if MAD_N == 80:
                        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
                        b10: pl.Tile[[128, N_PAD], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[0], pl.Mem.Right] = pl.tile.extract(
                            pl.tile.transpose_view(b_panel1_read), 0, 0, [128, N_PAD], target_memory=pl.Mem.Right
                        )
                        sb10: pl.Tile[[4, N_PAD], pl.FP8E8M0, pl.MemRef("b_s_l0", slots=2)[0], pl.Mem.RightScale] = pl.tile.extract(
                            sb_panel1, sub * 8 + 0, 0, [4, N_PAD], target_memory=pl.Mem.RightScale
                        )
                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0)
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0)
                        if group == 0:
                            acc1 = pl.matmul_mx(a0, sa0, b10, sb10, acc_phase=pl.AccPhase.Partial)
                        else:
                            acc1 = pl.matmul_mx_acc(acc1, a0, sa0, b10, sb10, acc_phase=pl.AccPhase.Partial)
                        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0)
                        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
                        b11: pl.Tile[[128, N_PAD], pl.FP8E4M3FN, pl.MemRef("b_l0", slots=2)[1], pl.Mem.Right] = pl.tile.extract(
                            pl.tile.transpose_view(b_panel1_read), 128, 0, [128, N_PAD], target_memory=pl.Mem.Right
                        )
                        sb11: pl.Tile[[4, N_PAD], pl.FP8E8M0, pl.MemRef("b_s_l0", slots=2)[1], pl.Mem.RightScale] = pl.tile.extract(
                            sb_panel1, sub * 8 + 4, 0, [4, N_PAD], target_memory=pl.Mem.RightScale
                        )
                        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 1)
                        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 1)
                        if group == MAIN_IN // 256 - 1:
                            acc1 = pl.matmul_mx_acc(acc1, a1, sa1, b11, sb11, acc_phase=pl.AccPhase.Final)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
                            projected = pl.store(acc1, [row, col + 80], projected, st_phase=pl.STPhase.Final, cache=pl.CachePolicy.NOT_ALLOC_CLEAN)
                        else:
                            acc1 = pl.matmul_mx_acc(acc1, a1, sa1, b11, sb11, acc_phase=pl.AccPhase.Partial)
                            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1)
                    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, slot)
                pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, sfslot + 4)
            for e in pl.unroll(4):
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, e)
            for e in pl.unroll(2):
                pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, e + 4)
            for e in pl.unroll(2):
                pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, e)
            pl.system.barrier(pipe=pl.PipeType.ALL)
    return projected


@pl.jit.inline(auto_scope=False)
def dspark_proj(
    target_hidden: pl.Tensor[[T_DYN, MAIN_IN], pl.BF16],
    main_proj_weight: pl.Tensor[[D, MAIN_IN], pl.FP8E4M3FN],
    main_proj_scale: pl.Tensor[[MAIN_IN // MX_GROUP, D], pl.FP8E8M0],
    projected: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    m_tile: pl.constexpr,
    mad_n_tile: pl.constexpr,
    n_pad_tile: pl.constexpr,
    scale_k_tile: pl.constexpr,
    single_m_block: pl.constexpr,
):
    """Project with PyPTO and packed MX_B_NN weight scales."""
    padded_rows = m_tile
    if not single_m_block:
        padded_rows = (num_tokens + m_tile - 1) // m_tile * m_tile
    payload = pl.create_tensor([padded_rows, MAIN_IN], dtype=pl.FP8E4M3FN)
    scales = pl.create_tensor([padded_rows // 16, 16 * (MAIN_IN // MX_GROUP)], dtype=pl.FP8E8M0)
    quant_tasks = padded_rows // QUANT_M_TILE * (MAIN_IN // QUANT_K_TILE)
    quant_workers = pl.min(pl.min(quant_tasks, 64), pl.system.available_aiv_count())
    with pl.spmd(quant_workers, name_hint="dspark_quant"):
        worker = pl.tile.get_block_idx()
        _quantize_context(target_hidden, payload, scales, num_tokens, quant_tasks, worker)
    with pl.spmd(pl.min(pl.system.available_cluster_count(), D // PROJ_N_TILE), name_hint="dspark_proj"):
        worker = pl.tile.get_block_idx()
        _project(m_tile, mad_n_tile, n_pad_tile, scale_k_tile, single_m_block,
                 payload, scales, main_proj_weight, main_proj_scale, projected, padded_rows, worker)
    return projected


@pl.jit.inline(auto_scope=False)
def dspark_metadata(
    slot_ids: pl.Tensor[[DECODE_BATCH], pl.INT32],
    generations: pl.Tensor[[DECODE_BATCH], pl.INT32],
    state_tokens: pl.Tensor[[DECODE_BATCH, STATE_TOKEN_WIDTH], pl.INT64],
    state_meta: pl.Tensor[[DECODE_BATCH, REJECTION_STATE_META_WIDTH], pl.INT32],
    block_tables: pl.Tensor[[DSPARK_DRAFT_LAYERS, B_DYN, TABLE_DYN], pl.INT32],
    draft_rope_table: pl.Tensor[[ROPE_ROWS_DYN, ROPE_DIM], pl.FP32],
    anchor_ids: pl.Out[pl.Tensor[[B_DYN], pl.INT64]],
    first_query_positions: pl.Out[pl.Tensor[[B_DYN], pl.INT32]],
    proposal_row_indices: pl.Out[pl.Tensor],
    markov_initial: pl.Out[pl.Tensor[[DECODE_BATCH], pl.INT32]],
    markov_offsets: pl.Out[pl.Tensor[[DECODE_BATCH], pl.INT32]],
    markov_slots: pl.Out[pl.Tensor[[DECODE_BATCH], pl.INT32]],
    markov_stopped: pl.Out[pl.Tensor[[DECODE_BATCH], pl.INT8]],
    proposal_owner: pl.Out[pl.Tensor[[DECODE_BATCH], pl.INT32]],
    padded_ids: pl.Out[pl.Tensor[[MOE_TOKENS], pl.INT64]],
    padded_slots: pl.Out[pl.Tensor[[DSPARK_DRAFT_LAYERS, MOE_TOKENS], pl.INT32]],
    padded_indices: pl.Out[pl.Tensor[[DSPARK_DRAFT_LAYERS, MOE_TOKENS, DSPARK_SWA_INDEX_WIDTH], pl.INT32]],
    qkv_positions: pl.Out[pl.Tensor[[MOE_TOKENS], pl.INT32]],
    rope_cos: pl.Out[pl.Tensor[[MOE_TOKENS, ROPE_DIM // 2], pl.FP32]],
    rope_sin: pl.Out[pl.Tensor[[MOE_TOKENS, ROPE_DIM // 2], pl.FP32]],
    pre_mix: pl.Out[pl.Tensor[[MOE_TOKENS, HC_MULT], pl.FP32]],
    submitted_requests: pl.Scalar[pl.INDEX],
):
    """Prepare proposal rows, Markov controls, sliding-window indices, RoPE, and LM-head row IDs."""
    batch = pl.tensor.dim(anchor_ids, 0)
    table_blocks = pl.tensor.dim(block_tables, 2)
    rope_rows = pl.tensor.dim(draft_rope_table, 0)
    flat_qkv_positions = pl.reshape(qkv_positions, [1, MOE_TOKENS])
    proposal_rows = pl.tensor.dim(proposal_row_indices, 0)
    query_rows = submitted_requests * DSPARK_QUERY_WIDTH
    request_groups = (MOE_TOKENS + DSPARK_QUERY_WIDTH - 1) // DSPARK_QUERY_WIDTH
    flat_anchor_ids = pl.reshape(anchor_ids, [1, batch])
    flat_first_positions = pl.reshape(first_query_positions, [1, batch])
    flat_proposal_rows = pl.reshape(proposal_row_indices, [1, proposal_rows])
    flat_initial = pl.reshape(markov_initial, [1, DECODE_BATCH])
    flat_offsets = pl.reshape(markov_offsets, [1, DECODE_BATCH])
    flat_write_slots = pl.reshape(markov_slots, [1, DECODE_BATCH])
    flat_stopped = pl.reshape(markov_stopped, [1, DECODE_BATCH])
    flat_owners = pl.reshape(proposal_owner, [1, DECODE_BATCH])
    flat_request_slots = pl.reshape(slot_ids, [1, DECODE_BATCH])
    flat_generations = pl.reshape(generations, [1, DECODE_BATCH])
    flat_padded_ids = pl.reshape(padded_ids, [1, MOE_TOKENS])
    flat_indices = pl.reshape(padded_indices, [DSPARK_DRAFT_LAYERS * MOE_TOKENS, DSPARK_SWA_INDEX_WIDTH])
    layer_requests = request_groups * DSPARK_DRAFT_LAYERS
    workers = pl.min(pl.min(layer_requests, 64), pl.system.available_aiv_count())
    for core in pl.spmd(workers, name_hint="dspark_metadata"):
        stride = pl.tile.get_block_num()
        for start in pl.range(core * 64, proposal_rows, stride * 64):
            columns = pl.tile.arange(pl.cast(start, pl.INT32), [1, 64], dtype=pl.INT32)
            mask = pl.tile.cmps(columns, pl.cast(query_rows, pl.INT32), cmp_type=2)
            row_ids = pl.tile.select(mask, columns, -1)
            valid = pl.min(64, proposal_rows - start)
            pl.store(pl.set_validshape(row_ids, 1, valid), [0, start], flat_proposal_rows)

        if core == 0:
            offsets = pl.tile.full([1, (DECODE_BATCH + 7) // 8 * 8], pl.INT32, 0)
            stopped = pl.tile.full([1, (DECODE_BATCH + 31) // 32 * 32], pl.INT8, 0)
            pl.store(pl.set_validshape(offsets, 1, DECODE_BATCH), [0, 0], flat_offsets)
            pl.store(pl.set_validshape(stopped, 1, DECODE_BATCH), [0, 0], flat_stopped)

        # Reuse the same request tables for ownership and all draft layers.
        request_slots = pl.load(flat_request_slots, [0, 0], [1, MARKOV_REQUEST_TILE], [1, DECODE_BATCH], target_memory=pl.Mem.Vec)
        request_generations = pl.load(flat_generations, [0, 0], [1, MARKOV_REQUEST_TILE], [1, DECODE_BATCH], target_memory=pl.Mem.Vec)
        request_slots_full = pl.tile.fillpad(request_slots, 0)
        request_generations_full = pl.tile.fillpad(request_generations, 0)
        request_slots_vec = pl.reshape(pl.set_validshape(request_slots_full, 1, MARKOV_REQUEST_TILE), [MARKOV_REQUEST_TILE])
        request_generations_vec = pl.reshape(pl.set_validshape(request_generations_full, 1, MARKOV_REQUEST_TILE), [MARKOV_REQUEST_TILE])

        # Per-request anchor and unique physical pool write slot.
        for req in pl.range(core, DECODE_BATCH, stride):
            mk_request_slot = pl.tile.read(request_slots, [0, req])
            mk_anchor = pl.cast(0, pl.INT64)
            mk_position = pl.cast(0, pl.INT32)
            mk_write_slot = pl.cast(0, pl.INT32)

            # Both slot-indexed ownership and request-indexed write admission.
            for kind in pl.range(2):
                mk_slot = pl.cast(req, pl.INT32)
                if kind == 1:
                    mk_slot = mk_request_slot
                mk_owner = pl.cast(-1, pl.INT32)
                if mk_slot >= 0 and mk_slot < DECODE_BATCH:
                    mk_header = pl.load(state_meta, [mk_slot, 0], [1, 8])
                    mk_valid = pl.tile.read(mk_header, [0, STATE_VALID])
                    mk_generation = pl.tile.read(mk_header, [0, STATE_GENERATION])
                    mk_pos = pl.tile.read(mk_header, [0, STATE_ANCHOR])
                    mk_limit = pl.tile.read(mk_header, [0, STATE_LIMIT])
                    mk_count = pl.tile.read(mk_header, [0, STATE_DRAFT_COUNT])
                    if mk_valid == 1 and mk_pos > 0 and mk_pos + DSPARK_QUERY_WIDTH < mk_limit and mk_pos + DSPARK_QUERY_WIDTH <= rope_rows:
                        if mk_count == 0:
                            owner_tile = pl.tile.create([64], pl.INT32, pl.Mem.Vec)
                            with pl.reg_scope():
                                owner_full = pl.reg.full_mask(lanes=64)
                                owner_one = pl.reg.active_mask(1, lanes=64)
                                # The earliest live request with the current generation owns the slot.
                                owner_missing = pl.reg.broadcast(DECODE_BATCH, lanes=64, dtype=pl.INT32)
                                owner_count = pl.cast(submitted_requests, pl.INT32)
                                for part, (best,) in pl.hardware_loop(MARKOV_REQUEST_TILE // 64, init_values=(owner_missing,)):
                                    base = part * 64
                                    owner_lanes = pl.reg.index_gen(pl.cast(base, pl.INT32), lanes=64, dtype=pl.INT32)
                                    owner_slots = pl.reg.load(request_slots_vec, base, lanes=64)
                                    owner_gens = pl.reg.load(request_generations_vec, base, lanes=64)
                                    owner_live = pl.reg.compares(owner_lanes, owner_count, owner_full, predicate="lt")
                                    same_slot = pl.reg.compares(owner_slots, mk_slot, owner_full, predicate="eq")
                                    same_gen = pl.reg.compares(owner_gens, mk_generation, owner_full, predicate="eq")
                                    owner_match = pl.reg.mask_and(owner_live, pl.reg.mask_and(same_slot, same_gen))
                                    candidates = pl.reg.select(owner_match, owner_lanes, owner_missing)
                                    owner_candidates = pl.yield_(pl.reg.minimum(best, candidates, owner_full))
                                owner_min = pl.reg.reduce_min(owner_candidates, owner_full)
                                owner_min_vec = pl.reg.group_broadcast(owner_min, lanes=64)
                                owner_tile = pl.reg.store(owner_tile, 0, owner_min_vec, owner_one)
                            owner_index = pl.tile.read(owner_tile, [0])
                            if owner_index < DECODE_BATCH:
                                mk_owner = owner_index
                        if kind == 1 and req < submitted_requests:
                            mk_expected = pl.tile.read(request_generations, [0, req])
                            if mk_generation == mk_expected:
                                if mk_owner == req:
                                    mk_write_slot = pl.cast(mk_slot + 1, pl.INT32)
                                if mk_pos > 0 and mk_pos + DSPARK_QUERY_WIDTH <= rope_rows:
                                    mk_anchor = pl.read(state_tokens, [mk_slot, 0])
                                    mk_position = mk_pos
                if kind == 0:
                    owner_element = pl.tile.create([1, 8], pl.INT32)
                    pl.tile.write(owner_element, [0, 0], mk_owner)
                    pl.store(pl.set_validshape(owner_element, 1, 1), [0, req], flat_owners)

            if req < batch:
                anchor_element = pl.tile.create([1, 4], pl.INT64)
                pl.tile.write(anchor_element, [0, 0], mk_anchor)
                pl.store(pl.set_validshape(anchor_element, 1, 1), [0, req], flat_anchor_ids)
                position_element = pl.tile.create([1, 8], pl.INT32)
                pl.tile.write(position_element, [0, 0], mk_position)
                pl.store(pl.set_validshape(position_element, 1, 1), [0, req], flat_first_positions)
            initial_element = pl.tile.create([1, 8], pl.INT32)
            pl.tile.write(initial_element, [0, 0], pl.cast(mk_anchor, pl.INT32))
            pl.store(pl.set_validshape(initial_element, 1, 1), [0, req], flat_initial)
            slot_element = pl.tile.create([1, 8], pl.INT32)
            pl.tile.write(slot_element, [0, 0], mk_write_slot)
            pl.store(pl.set_validshape(slot_element, 1, 1), [0, req], flat_write_slots)
        for work in pl.range(core, layer_requests, stride):
            layer = work % DSPARK_DRAFT_LAYERS
            request = work // DSPARK_DRAFT_LAYERS
            first = pl.cast(0, pl.INT32)
            anchor_token = pl.cast(0, pl.INT64)
            if request < batch:
                request_slot = pl.tile.read(request_slots, [0, request])
                if request < submitted_requests and request_slot >= 0 and request_slot < DECODE_BATCH:
                    state = pl.load(state_meta, [request_slot, 0], [1, 8])
                    valid_slot = pl.read(state, [0, STATE_VALID]) == 1
                    generation = pl.read(state, [0, STATE_GENERATION])
                    if valid_slot and generation == pl.tile.read(request_generations, [0, request]):
                        pos = pl.read(state, [0, STATE_ANCHOR])
                        limit = pl.read(state, [0, STATE_LIMIT])
                        if pos > 0 and pos + DSPARK_QUERY_WIDTH < limit and pos + DSPARK_QUERY_WIDTH <= rope_rows:
                            first = pos
                            if layer == 0:
                                anchor_token = pl.read(state_tokens, [request_slot, 0])
            buffer = pl.tile.full([1, DSPARK_SWA_INDEX_WIDTH], dtype=pl.INT32, value=-1)
            buffer = pl.tile.move(buffer, target_memory=pl.Mem.Vec)
            indices = pl.reshape(buffer, [DSPARK_SWA_INDEX_WIDTH])
            if first > 0 and table_blocks > 0:
                prefix = pl.max(first - DSPARK_WINDOW, 0)
                visible = first - prefix + DSPARK_QUERY_WIDTH
                first_page = prefix // BLOCK_SIZE
                page_count = (first + DSPARK_QUERY_WIDTH - 1) // BLOCK_SIZE - first_page + 1
                pages = pl.create_tile([1, 8], dtype=pl.INT32, target_memory=pl.Mem.Vec)
                for offset in pl.range(page_count):
                    page = (first_page + offset) % table_blocks
                    physical = pl.read(block_tables, [layer, request, page])
                    pl.tile.write(pages, [0, offset], physical)
                page_table = pl.reshape(pages, [8])
                prefix_u = pl.cast(prefix, pl.UINT32)
                visible_u = pl.cast(visible, pl.UINT32)
                first_page_u = pl.cast(first_page, pl.UINT32)
                with pl.reg_scope():
                    r_full = pl.reg.full_mask(lanes=64)
                    r_lane = pl.reg.index_gen(0, lanes=64, dtype=pl.UINT32)
                    r_low = pl.reg.broadcast(BLOCK_SIZE - 1, lanes=64, dtype=pl.UINT32)
                    r_first_page = pl.reg.broadcast(first_page_u, lanes=64, dtype=pl.UINT32)
                    r_empty = pl.reg.broadcast(-1, lanes=64, dtype=pl.INT32)
                    for segment in pl.hardware_loop(DSPARK_SWA_INDEX_WIDTH // 64):
                        r_column = pl.reg.adds(r_lane, pl.cast(segment * 64, pl.UINT32), r_full)
                        r_position = pl.reg.adds(r_column, prefix_u, r_full)
                        r_page = pl.reg.shift_rights(r_position, 7, r_full)
                        r_page = pl.reg.sub(r_page, r_first_page, r_full)
                        r_valid = pl.reg.compares(r_column, visible_u, r_full, predicate="lt")
                        r_physical = pl.reg.gather(page_table, r_page, r_valid)
                        r_base = pl.reg.muls(r_physical, BLOCK_SIZE, r_full)
                        r_offset_u = pl.reg.bitwise_and(r_position, r_low, r_full)
                        r_offset_i = pl.reg.interpret_cast(r_offset_u, dtype=pl.INT32)
                        r_slot = pl.reg.add(r_base, r_offset_i, r_full)
                        r_result = pl.reg.select(r_valid, r_slot, r_empty)
                        _written = pl.reg.store(indices, segment * 64, r_result)
            index_row = pl.reshape(indices, [1, DSPARK_SWA_INDEX_WIDTH])
            first_row = request * DSPARK_QUERY_WIDTH
            for offset in pl.range(pl.min(DSPARK_QUERY_WIDTH, MOE_TOKENS - first_row)):
                row = first_row + offset
                position = first + offset
                slot = pl.cast(-1, pl.INT32)
                if first > 0 and position < rope_rows and table_blocks > 0:
                    page = position // BLOCK_SIZE % table_blocks
                    physical = pl.read(block_tables, [layer, request, page])
                    if physical >= 0:
                        slot = pl.cast(physical * BLOCK_SIZE + position % BLOCK_SIZE, pl.INT32)
                slot_tile = pl.tile.create([1, 8], pl.INT32)
                pl.tile.write(slot_tile, [0, 0], slot)
                pl.store(pl.set_validshape(slot_tile, 1, 1), [layer, row], padded_slots)
                pl.store(index_row, [layer * MOE_TOKENS + row, 0], flat_indices)
                if layer == 0:
                    token = pl.cast(0, pl.INT64)
                    if first > 0 and table_blocks > 0:
                        token = pl.cast(DSPARK_NOISE_TOKEN_ID, pl.INT64)
                        if offset == 0:
                            token = anchor_token
                    token_tile = pl.tile.create([1, 4], pl.INT64)
                    pl.tile.write(token_tile, [0, 0], token)
                    pl.store(pl.set_validshape(token_tile, 1, 1), [0, row], flat_padded_ids)
                    cos = pl.full([1, ROPE_DIM // 2], dtype=pl.FP32, value=0.0)
                    sin = pl.full([1, ROPE_DIM // 2], dtype=pl.FP32, value=0.0)
                    qkv_position = pl.cast(0, pl.INT32)
                    if first > 0 and position < rope_rows:
                        cos = draft_rope_table[position : position + 1, :ROPE_DIM // 2]
                        sin = draft_rope_table[position : position + 1, ROPE_DIM // 2:]
                        qkv_position = pl.cast(position, pl.INT32)
                    position_tile = pl.tile.create([1, 8], pl.INT32)
                    pl.tile.write(position_tile, [0, 0], qkv_position)
                    pl.store(pl.set_validshape(position_tile, 1, 1), [0, row], flat_qkv_positions)
                    rope_cos[row : row + 1, :] = cos
                    rope_sin[row : row + 1, :] = sin
                    mix = pl.tile.full([1, 8], dtype=pl.FP32, value=0.0)
                    pl.tile.write(mix, [0, 0], pl.cast(1.0, pl.FP32))
                    pl.store(pl.set_validshape(mix, 1, HC_MULT), [row, 0], pre_mix)
    return padded_ids, padded_slots, padded_indices, qkv_positions, rope_cos, rope_sin, pre_mix


@pl.jit.inline(auto_scope=False)
def dspark_query(
    slot_ids: pl.Tensor[[DECODE_BATCH], pl.INT32],
    generations: pl.Tensor[[DECODE_BATCH], pl.INT32],
    state_tokens: pl.Tensor[[DECODE_BATCH, STATE_TOKEN_WIDTH], pl.INT64],
    state_meta: pl.Tensor[[DECODE_BATCH, REJECTION_STATE_META_WIDTH], pl.INT32],
    block_tables: pl.Tensor[[DSPARK_DRAFT_LAYERS, B_DYN, TABLE_DYN], pl.INT32],
    draft_rope_table: pl.Tensor[[ROPE_ROWS_DYN, ROPE_DIM], pl.FP32],
    anchor_ids: pl.Out[pl.Tensor[[B_DYN], pl.INT64]],
    first_query_positions: pl.Out[pl.Tensor[[B_DYN], pl.INT32]],
    proposal_row_indices: pl.Out[pl.Tensor],
    markov_initial: pl.Out[pl.Tensor[[DECODE_BATCH], pl.INT32]],
    markov_offsets: pl.Out[pl.Tensor[[DECODE_BATCH], pl.INT32]],
    markov_slots: pl.Out[pl.Tensor[[DECODE_BATCH], pl.INT32]],
    markov_stopped: pl.Out[pl.Tensor[[DECODE_BATCH], pl.INT8]],
    proposal_owner: pl.Out[pl.Tensor[[DECODE_BATCH], pl.INT32]],
    embedding_weight: pl.Tensor[[VOCAB, D], pl.BF16],
    hc_attn_fn: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, 3], pl.FP32],
    hc_attn_base: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D], pl.BF16],
    wqkv: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, NATIVE_WEIGHT_BYTES], pl.UINT8],
    kv_norm_weight: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, LOCAL_O_GROUPS, O_GROUP_IN // 64, O_LORA], pl.INT16],
    wo_b: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D, LOCAL_O_WIDTH], pl.FP8E4M3FN],
    wo_b_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, LOCAL_O_WIDTH // 64, D], pl.INT16],
    window_cache: pl.InOut[pl.Tensor[[DSPARK_DRAFT_LAYERS, C.ORI_BLOCKS_DYN, BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    hc_ffn_fn: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, 3], pl.FP32],
    hc_ffn_base: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, MIX_HC], pl.FP32],
    ffn_norm_weight: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D], pl.BF16],
    gate_weight: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, N_EXPERTS, D], pl.BF16],
    correction_bias: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, N_EXPERTS], pl.FP32],
    routed_w1: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, N_LOCAL_EXPERTS, W1_DEVICE_ROWS, WEIGHT_PANEL_BYTES], pl.UINT8],
    routed_w1_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, N_LOCAL_EXPERTS * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0],
    routed_w2: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, N_LOCAL_EXPERTS, W2_DEVICE_ROWS, WEIGHT_PANEL_BYTES], pl.UINT8],
    routed_w2_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, N_LOCAL_EXPERTS * (MOE_INTER // MX_GROUP), D], pl.FP8E8M0],
    routed_w3: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, N_LOCAL_EXPERTS, W3_DEVICE_ROWS, WEIGHT_PANEL_BYTES], pl.UINT8],
    routed_w3_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, N_LOCAL_EXPERTS * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0],
    shared_w1: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D, MOE_INTER], pl.FP8E4M3FN],
    shared_w1_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D // MX_GROUP, MOE_INTER], pl.FP8E8M0],
    shared_w2: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, MOE_INTER, D], pl.FP8E4M3FN],
    shared_w2_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, MOE_INTER // MX_GROUP, D], pl.FP8E8M0],
    shared_w3: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D, MOE_INTER], pl.FP8E4M3FN],
    shared_w3_scale: pl.Tensor[[DRAFT_WEIGHT_BANK_SIZE, D // MX_GROUP, MOE_INTER], pl.FP8E8M0],
    draft_x_hc: pl.Out[pl.Tensor[[MOE_TOKENS, HC_MULT, D], pl.BF16]],
    draft_pre_mix: pl.Out[pl.Tensor[[MOE_TOKENS, HC_MULT], pl.FP32]],
    moe_workspace: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32],
    submitted_requests: pl.Scalar[pl.INDEX],
    draft_eplb_l2p: pl.Tensor,
    draft_eplb_rc: pl.Tensor,
    use_eplb: pl.constexpr = False,
):
    # MOE_TOKENS must cover batch * DSPARK_QUERY_WIDTH query rows.
    padded_ids = pl.create_tensor([MOE_TOKENS], dtype=pl.INT64)
    padded_slots = pl.create_tensor([DSPARK_DRAFT_LAYERS, MOE_TOKENS], dtype=pl.INT32)
    qkv_positions = pl.create_tensor([MOE_TOKENS], dtype=pl.INT32)
    padded_indices = pl.create_tensor([DSPARK_DRAFT_LAYERS, MOE_TOKENS, DSPARK_SWA_INDEX_WIDTH], dtype=pl.INT32)
    rope_cos = pl.create_tensor([MOE_TOKENS, ROPE_DIM // 2], dtype=pl.FP32)
    rope_sin = pl.create_tensor([MOE_TOKENS, ROPE_DIM // 2], dtype=pl.FP32)
    pre_mix = pl.reshape(draft_pre_mix, [MOE_TOKENS, HC_MULT])
    x_hc = pl.reshape(draft_x_hc, [MOE_TOKENS, HC_MULT, D])
    with pl.graph("dspark_query_inputs"):
        dspark_metadata(
            slot_ids, generations, state_tokens, state_meta, block_tables, draft_rope_table,
            anchor_ids, first_query_positions, proposal_row_indices,
            markov_initial,
            markov_offsets, markov_slots, markov_stopped, proposal_owner,
            padded_ids, padded_slots, padded_indices, qkv_positions, rope_cos, rope_sin, pre_mix,
            submitted_requests,
        )
        pack_rows = pl.tensor.dim(padded_ids, 0)
        pack_x_hc(padded_ids, embedding_weight, x_hc, pack_rows, hidden_tile=PACK_X_HC_TILE)

    batch = pl.tensor.dim(anchor_ids, 0)
    query_tokens = batch * DSPARK_QUERY_WIDTH
    force_topk = pl.create_tensor([MOE_TOKENS, TOPK], dtype=pl.INT32)
    if BALANCED_ROUTING and not use_eplb:
        initialize_balanced_routes(force_topk, query_tokens, rank, N_LOCAL_EXPERTS, TOPK)
    attention_output = pl.create_tensor([MOE_TOKENS, D], dtype=pl.BF16)
    attn_norm = pl.create_tensor([MOE_TOKENS, D], dtype=pl.BF16)
    payload = pl.create_tensor([MOE_TOKENS, D], dtype=pl.FP8E4M3FN)
    scales = pl.create_tensor([D // 64, (MOE_TOKENS + 3) // 4 * 4], dtype=pl.INT16)
    attn_residual = pl.create_tensor([MOE_TOKENS, HC_MULT, D], dtype=pl.BF16)
    attn_pre = pl.create_tensor([MOE_TOKENS, HC_MULT, 1], dtype=pl.FP32)
    attn_post = pl.create_tensor([MOE_TOKENS, HC_MULT, 1], dtype=pl.FP32)
    attn_mix = pl.create_tensor([MOE_TOKENS, HC_MULT, HC_MULT], dtype=pl.FP32)
    ffn_input = pl.create_tensor([MOE_TOKENS, D], dtype=pl.BF16)
    moe_output = pl.create_tensor([MOE_TOKENS, D], dtype=pl.BF16)
    moe_residual = pl.create_tensor([MOE_TOKENS, HC_MULT, D], dtype=pl.BF16)
    moe_pre = pl.create_tensor([MOE_TOKENS, HC_MULT, 1], dtype=pl.FP32)
    moe_post = pl.create_tensor([MOE_TOKENS, HC_MULT, 1], dtype=pl.FP32)
    moe_mix = pl.create_tensor([MOE_TOKENS, HC_MULT, HC_MULT], dtype=pl.FP32)
    for layer in pl.range(DSPARK_DRAFT_LAYERS):
        weight_layer = layer % DRAFT_WEIGHT_BANK_SIZE
        layer_routed_w1_scale: pl.Tensor[[N_LOCAL_EXPERTS * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0, pl.MX_B_NN] = routed_w1_scale[weight_layer]
        layer_routed_w2_scale: pl.Tensor[[N_LOCAL_EXPERTS * (MOE_INTER // MX_GROUP), D], pl.FP8E8M0, pl.MX_B_NN] = routed_w2_scale[weight_layer]
        layer_routed_w3_scale: pl.Tensor[[N_LOCAL_EXPERTS * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0, pl.MX_B_NN] = routed_w3_scale[weight_layer]
        layer_shared_w1_scale: pl.Tensor[[D // MX_GROUP, MOE_INTER], pl.FP8E8M0, pl.MX_B_NN] = shared_w1_scale[weight_layer]
        layer_shared_w2_scale: pl.Tensor[[MOE_INTER // MX_GROUP, D], pl.FP8E8M0, pl.MX_B_NN] = shared_w2_scale[weight_layer]
        layer_shared_w3_scale: pl.Tensor[[D // MX_GROUP, MOE_INTER], pl.FP8E8M0, pl.MX_B_NN] = shared_w3_scale[weight_layer]
        layer_residual = attn_residual
        if layer == 0:
            layer_residual = x_hc
        if query_tokens > 0:
            if layer == 0:
                hc_pre(
                    layer_residual, pre_mix, hc_attn_fn[weight_layer], hc_attn_scale[weight_layer], hc_attn_base[weight_layer],
                    attn_norm_weight[weight_layer], attn_pre, attn_post, attn_mix, attn_norm, payload, scales,
                    64 if MOE_TOKENS <= 128 else 128, True,
                )
            else:
                mega_mhc(
                    moe_output[:query_tokens, :], moe_residual, moe_pre, moe_post, moe_mix,
                    hc_attn_fn[weight_layer], hc_attn_scale[weight_layer], hc_attn_base[weight_layer],
                    attn_norm_weight[weight_layer], attn_residual, attn_pre, attn_post, attn_mix, attn_norm, payload, scales,
                )
            layer_wqkv = wqkv[weight_layer]
            layer_kv_norm_weight = kv_norm_weight[weight_layer]
            layer_attn_sink = attn_sink[weight_layer]
            layer_wo_a = wo_a[weight_layer]
            layer_wo_a_scale = wo_a_scale[weight_layer]
            layer_wo_b = wo_b[weight_layer]
            layer_padded_slots = padded_slots[layer]
            layer_padded_indices = padded_indices[layer]
            layer_window_cache = window_cache[layer]
            with pl.graph("draft_attention"):
                dspark_attn(
                    payload, scales, layer_wqkv,
                    layer_kv_norm_weight, layer_attn_sink,
                    layer_wo_a, layer_wo_a_scale, layer_wo_b, wo_b_scale[weight_layer],
                    rope_cos, rope_sin, draft_rope_table, qkv_positions, layer_padded_slots,
                    layer_padded_indices, layer_window_cache,
                    attention_output, query_tokens,
                )

        next_pre = moe_pre
        if layer == DSPARK_DRAFT_LAYERS - 1:
            next_pre = pl.reshape(pre_mix, [MOE_TOKENS, HC_MULT, 1])
        layer_gate_weight = gate_weight[weight_layer]
        layer_correction_bias = correction_bias[weight_layer]
        layer_routed_w1 = routed_w1[weight_layer]
        layer_routed_w2 = routed_w2[weight_layer]
        layer_routed_w3 = routed_w3[weight_layer]
        layer_shared_w1 = shared_w1[weight_layer]
        layer_shared_w2 = shared_w2[weight_layer]
        layer_shared_w3 = shared_w3[weight_layer]

        # The draft produces three rows per request. Keep HC and the gate
        # on the live prefix and let the expert kernel clear the output tail.
        with pl.graph("draft_megamoe"):
            if (use_eplb and FUSE_DRAFT_FFN and query_tokens == DRAFT_FFN_ROWS
                    and pl.system.available_cluster_count() == 32):
                hc_size = (query_tokens + 63) // 64 * 64 * 8 * (MIX_HC + 2)
                gate_size = MOE_TOKENS * MEGA_GATE_MAX_SPLITS * ((N_EXPERTS + 15) // 16 * 16)
                scratch_size = pl.max(hc_size, gate_size) + 2 * MOE_TOKENS * TOPK
                scratch = pl.create_tensor([scratch_size], dtype=pl.FP32)
                gate_bias = pl.reshape(layer_correction_bias, [1, N_EXPERTS])
                offset = pl.cast(weight_layer * N_EXPERTS, pl.INT32)
                route_seed = pl.cast(rank * 7 + layer * 11, pl.INT32)
                live = attention_output[:query_tokens, :]
                active = pl.cast(query_tokens, pl.INT32)
                layer_function = hc_ffn_fn[weight_layer]
                layer_scale = hc_ffn_scale[weight_layer]
                layer_base = hc_ffn_base[weight_layer]
                layer_norm = ffn_norm_weight[weight_layer]
                with pl.spmd(pl.system.available_cluster_count(), sync_start=True, name_hint="decode_draft_ffn"):
                    _decode_draft_ffn(
                        live, layer_residual, attn_pre, attn_post, attn_mix,
                        layer_function, layer_scale, layer_base, layer_norm, layer_gate_weight, gate_bias, draft_eplb_l2p, draft_eplb_rc,
                        layer_routed_w1, layer_routed_w1_scale, layer_routed_w3, layer_routed_w3_scale,
                        layer_routed_w2, layer_routed_w2_scale, layer_shared_w1, layer_shared_w1_scale,
                        layer_shared_w3, layer_shared_w3_scale, layer_shared_w2, layer_shared_w2_scale,
                        moe_workspace, moe_residual, next_pre, moe_post, moe_mix, moe_output, scratch,
                        MOE_INPUT_PAYLOAD_OFFSET, MOE_INPUT_SCALE_OFFSET, 1, active,
                        offset, route_seed, rank, EP_SIZE, BALANCED_SLOTS,
                    )
            else:
                if query_tokens > 0:
                    mega_mhc_moe(
                        attention_output[:query_tokens, :], layer_residual, attn_pre, attn_post, attn_mix,
                        hc_ffn_fn[weight_layer], hc_ffn_scale[weight_layer], hc_ffn_base[weight_layer], ffn_norm_weight[weight_layer],
                        moe_residual, next_pre, moe_post, moe_mix,
                        ffn_input, moe_workspace, MOE_INPUT_PAYLOAD_OFFSET, MOE_INPUT_SCALE_OFFSET,
                    )
                if use_eplb:
                    moe_indices, moe_weights = route_decode_megamoe_eplb(
                        ffn_input, layer_gate_weight, layer_correction_bias, query_tokens,
                        draft_eplb_l2p, draft_eplb_rc, rank, layer,
                        N_LOCAL_EXPERTS, TOPK, N_EXPERTS, DRAFT_WEIGHT_BANK_SIZE,
                    )
                else:
                    moe_indices, moe_weights = route_decode_megamoe(
                        ffn_input, layer_gate_weight, layer_correction_bias, query_tokens, force_topk,
                        N_LOCAL_EXPERTS, TOPK, N_EXPERTS,
                    )
                megamoe(
                    moe_indices, ffn_input, moe_weights, moe_output,
                    layer_routed_w1, layer_routed_w1_scale, layer_routed_w3, layer_routed_w3_scale, layer_routed_w2, layer_routed_w2_scale,
                    layer_shared_w1, layer_shared_w1_scale, layer_shared_w3, layer_shared_w3_scale, layer_shared_w2, layer_shared_w2_scale,
                    moe_workspace, query_tokens, prepared_input=True,
                )
    if query_tokens > 0:
        hc_post(
            pl.slice(moe_output, [query_tokens, D], [0, 0]),
            pl.slice(moe_residual, [query_tokens, HC_MULT, D], [0, 0, 0]),
            pl.slice(moe_post, [query_tokens, HC_MULT, 1], [0, 0, 0]),
            pl.slice(moe_mix, [query_tokens, HC_MULT, HC_MULT], [0, 0, 0]),
            pl.slice(x_hc, [query_tokens, HC_MULT, D], [0, 0, 0]),
            D // 2, None, 0,
        )


@pl.jit.inline(auto_scope=False)
def dspark_context_kv_proj(
    payload: pl.Tensor,
    scales: pl.Tensor,
    wkv: pl.Tensor,
    wkv_scale: pl.Tensor,
    kv_projection: pl.Tensor,
    tokens: pl.Scalar[pl.INT32],
    m_tile: pl.constexpr,
    n_tile: pl.constexpr,
    k_tile: pl.constexpr,
    weight_width: pl.constexpr,
):
    """Project all draft KV heads into contiguous layer-major rows in one AIC launch."""
    groups = k_tile // 32
    scale_width = D // 32
    activation_bytes = pl.tensor.dim(scales, 1)
    a_bytes = pl.tensor.view(scales, [activation_bytes], layout=pl.ND)
    b_bytes = pl.tensor.view(wkv_scale, [scale_width * weight_width], layout=pl.ND)
    nz_weight: pl.Tensor[[D, weight_width], pl.FP8E4M3FN, pl.NZ] = wkv[:, :]
    columns = CONTEXT_KV_WIDTH // n_tile
    tasks = ((tokens + m_tile - 1) // m_tile) * columns
    workers = pl.max(pl.min(tasks, pl.min(32, pl.system.available_cluster_count())), 1)
    # Assign row-major tiles round-robin across the group.
    for worker in pl.spmd(workers, name_hint="context_kv_proj"):
        for task in pl.range(worker, tasks, pl.tile.get_block_num()):
            row = task // columns * m_tile
            col = task % columns * n_tile
            weight_col = col
            if weight_width != CONTEXT_KV_WIDTH:
                weight_col = (task % (weight_width // n_tile)) * n_tile
            valid_rows = pl.min(m_tile, tokens - row)
            a_window = pl.tensor.view(a_bytes, [m_tile * scale_width], offsets=[row * scale_width])
            a_scales = pl.tensor.view(a_window, [m_tile, scale_width], layout=pl.MX_A_ZZ)
            b_window = pl.tensor.view(b_bytes, [n_tile * scale_width], offsets=[weight_col * scale_width])
            b_scales = pl.tensor.view(b_window, [scale_width, n_tile], layout=pl.MX_B_NN)
            # Up to 64 full FP8 rows fit in L1 alongside the pipelined
            # weight panels. Larger tiles stream both operands.
            if m_tile <= 64:
                full_a = pl.load(payload, [row, 0], [m_tile, D], target_memory=pl.Mem.Mat)
                a0 = full_a[:, :k_tile]
            else:
                a0 = pl.load(payload, [row, 0], [m_tile, k_tile], target_memory=pl.Mem.Mat)
            sa0 = pl.load(a_scales, [0, 0], [m_tile, groups])
            b0 = pl.load(nz_weight, [0, weight_col], [k_tile, n_tile], target_memory=pl.Mem.Mat)
            sb0 = pl.load(b_scales, [0, 0], [groups, n_tile])
            acc = pl.matmul_mx(a0, sa0, b0, sb0)
            for k in pl.pipeline(k_tile, D, k_tile, stage=2):
                if m_tile <= 64:
                    a = pl.tile.slice(full_a, [m_tile, k_tile], [0, k])
                else:
                    a = pl.load(payload, [row, k], [m_tile, k_tile], target_memory=pl.Mem.Mat)
                sa = pl.load(a_scales, [0, k // 32], [m_tile, groups])
                b = pl.load(nz_weight, [k, weight_col], [k_tile, n_tile], target_memory=pl.Mem.Mat)
                sb = pl.load(b_scales, [k // 32, 0], [groups, n_tile])
                acc = pl.matmul_mx_acc(acc, a, sa, b, sb)
            valid = pl.set_validshape(acc, valid_rows, n_tile)
            layer_row = col // HEAD_DIM * tokens + row
            layer_col = col % HEAD_DIM
            kv_projection = pl.store(valid, [layer_row, layer_col], kv_projection)
    return kv_projection


@pl.jit.incore
def context_norm_rope_publish(
    source: pl.Tensor,
    weight: pl.Tensor,
    cosine: pl.Tensor,
    sine: pl.Tensor,
    slots: pl.Tensor,
    cache: pl.InOut[pl.Tensor],
    rows: pl.Scalar[pl.INT32],
    row_tile: pl.constexpr,
):
    """Transform contiguous token tiles and publish their unique cache slots."""
    gamma = pl.load(weight, [0], [HEAD_DIM], target_memory=pl.Mem.Vec)
    tiles = (rows + row_tile - 1) // row_tile
    for tile in pl.range(pl.tile.get_block_idx(), tiles, pl.tile.get_block_num()):
        base = tile * row_tile
        count = pl.min(row_tile, rows - base)
        v = pl.load(source, [base, 0], [WINDOW_ROW_TILE, HEAD_DIM], valid_shape=[count, HEAD_DIM], target_memory=pl.Mem.Vec)
        c = pl.load(cosine, [base, 0], [WINDOW_ROW_TILE, 32], valid_shape=[count, 32], target_memory=pl.Mem.Vec)
        s = pl.load(sine, [base, 0], [WINDOW_ROW_TILE, 32], valid_shape=[count, 32], target_memory=pl.Mem.Vec)
        targets = pl.load(slots, [base], [WINDOW_ROW_TILE], valid_shape=[count], target_memory=pl.Mem.Vec)
        raw = pl.reshape(pl.set_validshape(v, WINDOW_ROW_TILE, HEAD_DIM), [WINDOW_ROW_TILE * HEAD_DIM])
        cos = pl.reshape(pl.set_validshape(c, WINDOW_ROW_TILE, 32), [WINDOW_ROW_TILE * 32])
        sin = pl.reshape(pl.set_validshape(s, WINDOW_ROW_TILE, 32), [WINDOW_ROW_TILE * 32])
        payload, factors = _window_postprocess(raw, gamma, cos, sin, row_tile)
        payload_rows = pl.reshape(payload, [WINDOW_ROW_TILE, HEAD_DIM])
        code_rows = pl.reshape(factors, [WINDOW_ROW_TILE, 32])
        for i in pl.range(count):
            slot = pl.tile.read(targets, [i])
            if slot >= 0:
                value = pl.tile.slice(payload_rows, [1, HEAD_DIM], [i, 0])
                tail = pl.tile.slice(code_rows, [1, 32], [i, 0])
                record = pl.tile.create([1, HEAD_DIM + 32], dtype=pl.UINT8, target_memory=pl.Mem.Vec)
                record = pl.tile.assemble(record, value, [0, 0])
                record = pl.tile.assemble(record, tail, [0, HEAD_DIM])
                _data = pl.store(pl.set_validshape(record, 1, WINDOW_CACHE_BYTES), [slot, 0], cache)
    return cache


@pl.jit.inline(auto_scope=False)
def _dspark_proj_dynamic(
    target_hidden: pl.Tensor,
    weight: pl.Tensor,
    scales: pl.Tensor,
    projected: pl.Tensor,
    rows: pl.Scalar[pl.INDEX],
    padded_rows: pl.Scalar[pl.INDEX],
):
    """Dispatch a dynamic context to the corresponding static projection."""
    if padded_rows == QUANT_M_TILE:
        dspark_proj(target_hidden, weight, scales, projected, rows, QUANT_M_TILE, 160, 160, 480, True)
    elif padded_rows == 64:
        dspark_proj(target_hidden, weight, scales, projected, rows, 64, 160, 160, 480, True)
    elif padded_rows == 128:
        dspark_proj(target_hidden, weight, scales, projected, rows, 128, 160, 160, 392, True)
    else:
        dspark_proj(target_hidden, weight, scales, projected, rows, PROJ_MAX_M_TILE, 80, 96, 64, False)


PREFILL_CONTEXT_SCALE_ROWS = 16
PREFILL_CONTEXT_SCALE_GROUPS = D // MX_GROUP
PREFILL_CONTEXT_SCALE_BYTES = PREFILL_CONTEXT_SCALE_ROWS * PREFILL_CONTEXT_SCALE_GROUPS


@pl.jit.inline(auto_scope=False)
def _prefill_context_norm_quant(
    projected: pl.Tensor, weight: pl.Tensor, active: pl.Scalar[pl.INT32], row_tile: pl.constexpr,
):
    """Normalize and quantize draft context directly into the packed KV projection input."""
    capacity = (active + row_tile - 1) // row_tile * row_tile
    payload = pl.create_tensor([capacity, D], dtype=pl.FP8E4M3FN)
    scales = pl.create_tensor([1, capacity * PREFILL_CONTEXT_SCALE_GROUPS], dtype=pl.FP8E8M0)
    tasks = capacity // PREFILL_CONTEXT_SCALE_ROWS
    workers = pl.min(tasks, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="dspark_prefill_context_norm_quant"):
        worker = pl.tile.get_block_idx()
        gamma = pl.load(weight, [0], [D], target_memory=pl.Mem.Vec)
        for tile in pl.range(worker, tasks, workers):
            first = tile * PREFILL_CONTEXT_SCALE_ROWS
            live = pl.max(0, pl.min(PREFILL_CONTEXT_SCALE_ROWS, active - first))
            codes = pl.tile.full([1, PREFILL_CONTEXT_SCALE_BYTES], dtype=pl.UINT8, value=0)
            for row in pl.range(live):
                source = pl.load(projected, [first + row, 0], [1, D], target_memory=pl.Mem.Vec)
                normalized = _rms_norm_rows(source, gamma, D, 1, D * 4 // 5)
                fp8_row = pl.create_tile([1, D], dtype=pl.INT8, target_memory=pl.Mem.Vec)
                fp8_words = pl.reinterpret_view(fp8_row, pl.UINT32, shape=[D // 4])
                codes_flat = pl.reshape(codes, [PREFILL_CONTEXT_SCALE_BYTES])
                with pl.reg_scope():
                    full = pl.reg.full_mask(lanes=256)
                    groups = pl.reg.full_mask(lanes=8)
                    for chunk in pl.hardware_loop(D // 256):
                        values = pl.reg.convert(pl.reg.load(normalized, chunk * 256, lanes=256), dtype=pl.FP32)
                        maxima = pl.reg.reduce_max(pl.reg.abs(values, full), full, group_size=MX_GROUP)
                        bits = pl.reg.interpret_cast(maxima, dtype=pl.INT32)
                        exponent = pl.reg.adds(pl.reg.shift_rights(bits, 23, groups), -8, groups)
                        exponent = pl.reg.maximums(exponent, 0, groups)
                        nonzero = pl.reg.minimums(exponent, 1, groups)
                        inverse = pl.reg.adds(pl.reg.muls(exponent, -1, groups), 254, groups)
                        inverse = pl.reg.mul(inverse, nonzero, groups)
                        inverse = pl.reg.interpret_cast(pl.reg.shift_lefts(inverse, 23, groups), dtype=pl.FP32)
                        scaled = pl.reg.mul(values, pl.reg.group_broadcast(inverse, lanes=256), full)
                        bounded = pl.reg.minimums(pl.reg.maximums(scaled, -448.0, full), 448.0, full)
                        fp8 = pl.reg.convert(bounded, dtype=pl.FP8E4M3FN, rounding="R", saturate=False)
                        _data = pl.reg.store(fp8_words, chunk * 64, pl.reg.interpret_cast(fp8, dtype=pl.UINT32))
                        bytes_out = pl.reg.convert(exponent, dtype=pl.UINT8, saturate=False)
                        _codes = pl.reg.store(codes_flat, row * PREFILL_CONTEXT_SCALE_GROUPS + chunk * 8, bytes_out, groups)
                quantized = pl.reinterpret_view(fp8_row, pl.FP8E4M3FN)
                pl.store(quantized, [first + row, 0], payload)
            if live < PREFILL_CONTEXT_SCALE_ROWS:
                for row in pl.range(live, PREFILL_CONTEXT_SCALE_ROWS):
                    zero = pl.tile.full([1, D], dtype=pl.INT8, value=0)
                    pl.store(pl.reinterpret_view(zero, pl.FP8E4M3FN), [first + row, 0], payload)
            scratch = pl.create_tile([1, 64 + PREFILL_CONTEXT_SCALE_GROUPS], dtype=pl.UINT8)
            packed = pl.tmov_x2zz(codes, scratch, group_axis=1, dst_rows=PREFILL_CONTEXT_SCALE_ROWS, dst_cols=PREFILL_CONTEXT_SCALE_GROUPS)
            packed_bytes = pl.reshape(packed, [1, PREFILL_CONTEXT_SCALE_BYTES])
            pl.store(pl.reinterpret_view(packed_bytes, pl.FP8E8M0), [0, first * PREFILL_CONTEXT_SCALE_GROUPS], scales)
    return payload, scales


@pl.jit.inline(auto_scope=False)
def dspark_kv(
    target_hidden: pl.Tensor[[T_DYN, MAIN_IN], pl.BF16],
    main_proj_weight: pl.Tensor[[D, MAIN_IN], pl.FP8E4M3FN],
    main_proj_scale: pl.Tensor[[MAIN_IN // MX_GROUP, D], pl.FP8E8M0],
    main_norm_weight: pl.Tensor[[D], pl.BF16],
    num_tokens: pl.Tensor[[1], pl.INT32],
    context_slots: pl.Tensor[[DSPARK_DRAFT_LAYERS, T_DYN], pl.INT64],
    context_rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    context_rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    wkv: pl.Tensor,
    wkv_scale: pl.Tensor,
    kv_norm_weight: pl.Tensor,
    window_cache: pl.InOut[pl.Tensor[[DSPARK_DRAFT_LAYERS, C.ORI_BLOCKS_DYN,
                                       BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    weight_bank_size: pl.constexpr,
    proj_m_tile: pl.constexpr,
    proj_mad_n_tile: pl.constexpr,
    proj_n_pad_tile: pl.constexpr,
    proj_scale_k_tile: pl.constexpr,
    proj_single_m_block: pl.constexpr,
    kv_m_tile: pl.constexpr,
    kv_n_tile: pl.constexpr,
    kv_publish_row_tile: pl.constexpr,
    proj_dynamic: pl.constexpr,
    prefill_context: pl.constexpr,
):
    target_hidden.bind_dynamic(0, T_DYN)
    context_slots.bind_dynamic(1, T_DYN)
    context_rope_cos.bind_dynamic(0, T_DYN)
    context_rope_sin.bind_dynamic(0, T_DYN)
    if pl.read(num_tokens, [0]) > 0:
        context_tokens = pl.tensor.dim(target_hidden, 0)
        # RMS consumes only the active context rows.
        proj_rows = proj_m_tile
        if proj_dynamic:
            proj_rows = (context_tokens + PROJ_MAX_M_TILE - 1) // PROJ_MAX_M_TILE * PROJ_MAX_M_TILE
            if context_tokens <= QUANT_M_TILE:
                proj_rows = QUANT_M_TILE
            elif context_tokens <= 64:
                proj_rows = 64
            elif context_tokens <= 128:
                proj_rows = 128
        elif not proj_single_m_block:
            proj_rows = (context_tokens + proj_m_tile - 1) // proj_m_tile * proj_m_tile
        projected = pl.create_tensor([proj_rows, D], dtype=pl.BF16)
        if proj_dynamic:
            _dspark_proj_dynamic(target_hidden, main_proj_weight, main_proj_scale, projected, context_tokens, proj_rows)
        else:
            dspark_proj(
                target_hidden, main_proj_weight, main_proj_scale, projected, context_tokens,
                proj_m_tile, proj_mad_n_tile, proj_n_pad_tile, proj_scale_k_tile, proj_single_m_block,
            )
        if prefill_context:
            payload, scales = _prefill_context_norm_quant(projected, main_norm_weight, context_tokens, kv_m_tile)
        else:
            main_x = pl.create_tensor([context_tokens, D], dtype=pl.BF16)
            rms_norm(projected, main_norm_weight, main_x, context_tokens, width=D, zero_tail=False)
            payload, scales, _ = qkv_quant(main_x, context_tokens, row_tile=kv_m_tile)
        _cache = dspark_context_kv_layers(payload, scales, wkv, wkv_scale, kv_norm_weight, context_slots,
                                         context_rope_cos, context_rope_sin, window_cache, context_tokens,
                                         weight_bank_size, kv_m_tile, kv_n_tile, kv_publish_row_tile)


@pl.jit.inline(auto_scope=False)
def dspark_context_kv_layers(
    payload: pl.Tensor,
    scales: pl.Tensor,
    wkv: pl.Tensor,
    wkv_scale: pl.Tensor,
    kv_norm_weight: pl.Tensor,
    slots: pl.Tensor,
    cosine: pl.Tensor,
    sine: pl.Tensor,
    cache: pl.Tensor,
    tokens: pl.Scalar[pl.INT32],
    weight_bank_size: pl.constexpr,
    m_tile: pl.constexpr,
    n_tile: pl.constexpr,
    publish_row_tile: pl.constexpr,
):
    """Project all three draft layers with a single AIC launch and publish layer-local cache rows."""
    # NZ weights and MX_B_NN scales are contiguous in output-column block order.
    merged_wkv = pl.reshape(wkv, [D, weight_bank_size * HEAD_DIM])
    merged_scale = pl.reshape(wkv_scale, [D // MX_GROUP, weight_bank_size * HEAD_DIM])
    projected = pl.create_tensor([DSPARK_DRAFT_LAYERS * tokens, HEAD_DIM], dtype=pl.BF16)
    # Reserve two panels in each 64 KiB L0 operand buffer.
    projected = dspark_context_kv_proj(
        payload, scales, merged_wkv, merged_scale, projected, tokens,
        m_tile=m_tile, n_tile=n_tile,
        k_tile=512 if m_tile <= 64 and n_tile <= 64 else 256,
        weight_width=weight_bank_size * HEAD_DIM,
    )
    tiles = (tokens + publish_row_tile - 1) // publish_row_tile
    available_vectors = 2 * pl.system.available_cluster_count()
    workers = pl.max(1, pl.min(tiles, available_vectors))
    for layer in pl.range(DSPARK_DRAFT_LAYERS):
        layer_projection = projected[layer * tokens:(layer + 1) * tokens, :]
        layer_weight = kv_norm_weight[layer % weight_bank_size]
        layer_slots = slots[layer]
        layer_cache = cache[layer]
        flat_cache = pl.reshape(layer_cache, [pl.tensor.dim(layer_cache, 0) * BLOCK_SIZE, WINDOW_CACHE_BYTES])
        with pl.spmd(workers, name_hint="context_norm_rope_publish"):
            _published = context_norm_rope_publish(layer_projection, layer_weight, cosine, sine, layer_slots, flat_cache, tokens, publish_row_tile)
    return cache


def _dspark_prefill_context_kv_rank(
    target_hidden: pl.Tensor[[T_DYN, MAIN_IN], pl.BF16],
    main_proj_weight: pl.Tensor[[D, MAIN_IN], pl.FP8E4M3FN],
    main_proj_scale: pl.Tensor[[MAIN_IN // MX_GROUP, D], pl.FP8E8M0],
    main_norm_weight: pl.Tensor[[D], pl.BF16],
    num_tokens: pl.Tensor[[1], pl.INT32],
    context_slots: pl.Tensor[[DSPARK_DRAFT_LAYERS, T_DYN], pl.INT64],
    context_rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    context_rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    wkv: pl.Tensor[[DSPARK_DRAFT_LAYERS, D, HEAD_DIM], pl.FP8E4M3FN],
    wkv_scale: pl.Tensor[[DSPARK_DRAFT_LAYERS, D // MX_GROUP, HEAD_DIM], pl.FP8E8M0],
    kv_norm_weight: pl.Tensor[[DSPARK_DRAFT_LAYERS, HEAD_DIM], pl.BF16],
    window_cache: pl.InOut[pl.Tensor[[DSPARK_DRAFT_LAYERS, C.ORI_BLOCKS_DYN,
                                       BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
) -> None:
    dspark_kv(
        target_hidden, main_proj_weight, main_proj_scale, main_norm_weight,
        num_tokens, context_slots, context_rope_cos, context_rope_sin,
        wkv, wkv_scale, kv_norm_weight, window_cache,
        DSPARK_DRAFT_LAYERS, PROJ_MAX_M_TILE, 80, 96, 64, False, KV_M_TILE, 64, WINDOW_CONTEXT_ROW_TILE,
        proj_dynamic=True, prefill_context=True,
    )


l2_dspark_prefill_context_kv_rank = pl.jit(auto_scope=False)(
    _dspark_prefill_context_kv_rank
)


@pl.jit.host
def l3_dspark_prefill_context_kv(
    target_hidden: pl.Tensor[[C.EP_SIZE, T_DYN, MAIN_IN], pl.BF16],
    main_proj_weight: pl.Tensor[[C.EP_SIZE, D, MAIN_IN], pl.FP8E4M3FN],
    main_proj_scale: pl.Tensor[[C.EP_SIZE, MAIN_IN // MX_GROUP, D], pl.FP8E8M0],
    main_norm_weight: pl.Tensor[[C.EP_SIZE, D], pl.BF16],
    num_tokens: pl.Tensor[[C.EP_SIZE, 1], pl.INT32],
    context_slots: pl.Tensor[[C.EP_SIZE, DSPARK_DRAFT_LAYERS, T_DYN], pl.INT64],
    context_rope_cos: pl.Tensor[[C.EP_SIZE, T_DYN, ROPE_DIM // 2], pl.FP32],
    context_rope_sin: pl.Tensor[[C.EP_SIZE, T_DYN, ROPE_DIM // 2], pl.FP32],
    wkv: pl.Tensor[[C.EP_SIZE, DSPARK_DRAFT_LAYERS, D, HEAD_DIM], pl.FP8E4M3FN],
    wkv_scale: pl.Tensor[[C.EP_SIZE, DSPARK_DRAFT_LAYERS, D // MX_GROUP, HEAD_DIM], pl.FP8E8M0],
    kv_norm_weight: pl.Tensor[[C.EP_SIZE, DSPARK_DRAFT_LAYERS, HEAD_DIM], pl.BF16],
    window_cache: pl.InOut[pl.Tensor[[C.EP_SIZE, DSPARK_DRAFT_LAYERS, C.ORI_BLOCKS_DYN,
                                       BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
):
    """Write draft context KV from target hidden taps without running the drafter.

    This is the Lib-owned composite used by the prefill migration.  It keeps
    projection, normalization and all three context writes in one L3 boundary,
    leaving Serving responsible only for slots, RoPE tables and buffers.
    """
    target_hidden.bind_dynamic(1, T_DYN)
    context_slots.bind_dynamic(2, T_DYN)
    context_rope_cos.bind_dynamic(1, T_DYN)
    context_rope_sin.bind_dynamic(1, T_DYN)
    window_cache.bind_dynamic(2, C.ORI_BLOCKS_DYN)
    for rank in pl.range(EP_SIZE):
        l2_dspark_prefill_context_kv_rank(
            target_hidden[rank], main_proj_weight[rank], main_proj_scale[rank],
            main_norm_weight[rank], num_tokens[rank], context_slots[rank],
            context_rope_cos[rank], context_rope_sin[rank], wkv[rank],
            wkv_scale[rank], kv_norm_weight[rank], window_cache[rank], device=rank,
        )


def build_context_kv_specs():
    """Build bounded inputs to check context KV writes across ranks."""
    from golden import TensorSpec
    from pypto.ir.param_info import block_nz_shape
    from quant import pack_fp8_nz, pack_mx_b_scale

    dynamic_sizes = {
        "DSPARK_CONTEXT_T_DYN": 6,
        "ORI_BLOCKS_DYN": 2,
    }
    dtypes = {
        "bfloat16": torch.bfloat16,
        "fp8e4m3fn": torch.float8_e4m3fn,
        "fp8e8m0": torch.float8_e8m0fnu,
        "fp32": torch.float32,
        "int32": torch.int32,
        "int64": torch.int64,
        "uint8": torch.uint8,
    }
    specs = []
    parameters = inspect.signature(l3_dspark_prefill_context_kv._func).parameters
    for name, parameter in parameters.items():
        annotation = parameter.annotation
        shape = [size if isinstance(size, int) else dynamic_sizes[size.name] for size in annotation.shape]
        dtype = dtypes[str(annotation.dtype)]
        if annotation.layout == pl.NZ:
            shape = block_nz_shape(shape, dtype)
        initial = 1 if dtype == torch.float8_e8m0fnu or name == "context_rope_cos" else None
        specs.append(TensorSpec(name, shape, dtype, init_value=initial))
    params = {spec.name: spec for spec in specs}
    rows = params["target_hidden"].shape[1]
    counts = (torch.arange(EP_SIZE, dtype=torch.int32) + rows - 2) % rows + 1
    if EP_SIZE > 1:
        counts[-1] = 0
    params["num_tokens"].init_value = counts[:, None]
    signs = 1 - 2 * ((torch.arange(EP_SIZE)[:, None] + torch.arange(rows)) % 2)
    hidden = signs[:, :, None].expand(-1, -1, MAIN_IN)
    params["target_hidden"].init_value = hidden.to(torch.bfloat16).contiguous()
    # Each K group receives a distinct scale from its neighbors. Mix K and N
    # in the weights so a scale-pair swap changes the normalized cache values.
    params["main_proj_weight"].init_value = 1
    norm_groups = torch.exp2(torch.arange(D // MX_GROUP, dtype=torch.float32) % 5 - 2)
    main_norm = norm_groups.repeat_interleave(MX_GROUP).bfloat16()
    params["main_norm_weight"].init_value = main_norm.expand(*params["main_norm_weight"].shape).contiguous()
    layer = torch.arange(DSPARK_DRAFT_LAYERS)[:, None, None]
    k_group = torch.arange(D // MX_GROUP)[None, :, None]
    n_group = (torch.arange(HEAD_DIM) // MX_GROUP)[None, None, :]
    sign = 1 - 2 * ((n_group + layer) % (layer + 2) == 0).to(torch.int32)
    sign = sign * (1 - 2 * ((k_group + n_group + layer) % 17 == 0).to(torch.int32))
    magnitude = 1 + (k_group + layer) % 2
    weight = (sign * magnitude).repeat_interleave(MX_GROUP, dim=1).to(torch.float8_e4m3fn)
    weight = weight.unsqueeze(0).expand(EP_SIZE, -1, -1, -1).contiguous()
    params["wkv"].init_value = pack_fp8_nz(weight)
    codes = 126 + (n_group + layer) % 3 + k_group % 2
    codes = codes.to(torch.uint8).unsqueeze(0).expand(EP_SIZE, -1, -1, -1).contiguous()
    params["wkv_scale"].init_value = pack_mx_b_scale(codes).view(torch.float8_e8m0fnu)
    norm = torch.exp2(torch.arange(DSPARK_DRAFT_LAYERS, dtype=torch.float32) - 1)
    norm = norm[None, :, None].expand(EP_SIZE, -1, HEAD_DIM).contiguous()
    params["kv_norm_weight"].init_value = norm.bfloat16()

    # Exercise quarter-turn RoPE, invalid slots, page boundaries and idle ranks.
    cos = torch.ones(EP_SIZE, rows, ROPE_DIM // 2, dtype=torch.float32)
    sin = torch.zeros_like(cos)
    cos[:, ::2] = 0
    sin[:, ::2] = 1
    params["context_rope_cos"].init_value = cos
    params["context_rope_sin"].init_value = sin
    slots = torch.full(params["context_slots"].shape, -1, dtype=torch.int64)
    addresses = torch.tensor([0, BLOCK_SIZE - 1, BLOCK_SIZE, 2 * BLOCK_SIZE - 1, 1, BLOCK_SIZE + 1])
    for rank, count in enumerate(counts.tolist()):
        mapped = count or rows
        for layer_id in range(DSPARK_DRAFT_LAYERS):
            slots[rank, layer_id, :mapped] = (addresses[:mapped] + layer_id * 3) % (2 * BLOCK_SIZE)
            if count > 2:
                slots[rank, layer_id, 1] = -1
    params["context_slots"].init_value = slots
    params["window_cache"].init_value = 71
    return specs


def golden_context_kv(values):
    from quant import decode_e8m0, pack_quantized_cache, quantize_mxfp8_cache, unpack_fp8_nz, unpack_mx_b_scale
    from qkv_proj_rope import golden_rope_interleave
    from rmsnorm import golden_rms_norm

    cache = values["window_cache"]
    for rank, count in enumerate(values["num_tokens"].flatten().tolist()):
        if count:
            # Signed unit rows scaled by powers of two survive OCP quantization exactly.
            signs = values["target_hidden"][rank, :count, :1].float()
            activation = signs * values["main_norm_weight"][rank].float()
            for layer in range(DSPARK_DRAFT_LAYERS):
                weight = unpack_fp8_nz(values["wkv"][rank, layer]).float()
                scale = decode_e8m0(unpack_mx_b_scale(values["wkv_scale"][rank, layer]))
                projected = activation @ (weight * scale.repeat_interleave(MX_GROUP, dim=0))
                normalized = golden_rms_norm(projected.bfloat16(), values["kv_norm_weight"][rank, layer])
                cos = values["context_rope_cos"][rank, :count]
                sin = values["context_rope_sin"][rank, :count]
                rotated = golden_rope_interleave(normalized[:, -ROPE_DIM:], cos, sin)
                kv = torch.cat((normalized[:, :-ROPE_DIM], rotated), dim=-1)
                slots = values["context_slots"][rank, layer, :count]
                active = slots >= 0
                packed = pack_quantized_cache(*quantize_mxfp8_cache(kv[active]))
                cache[rank, layer].view(-1, WINDOW_CACHE_BYTES)[slots[active]] = packed


@pl.jit(auto_scope=False)
def _validate_context_quant(
    source: pl.Tensor[[QUANT_M_TILE - 1, MAIN_IN], pl.BF16],
    payload: pl.Out[pl.Tensor[[QUANT_M_TILE, MAIN_IN], pl.FP8E4M3FN]],
    scales: pl.Out[pl.Tensor[[QUANT_M_TILE // 16, 16 * (MAIN_IN // MX_GROUP)], pl.FP8E8M0]],
):
    tasks = MAIN_IN // QUANT_K_TILE
    workers = pl.min(pl.min(tasks, 64), pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="dspark_quant"):
        _quantize_context(source, payload, scales, QUANT_M_TILE - 1, tasks, pl.tile.get_block_idx())
    return payload, scales


def _build_context_quant_specs():
    from golden import TensorSpec

    # Vary adjacent lanes, paired rows and 32-column groups independently.
    rows = torch.arange(QUANT_M_TILE - 1)[:, None]
    cols = torch.arange(MAIN_IN)[None, :]
    exponent = (rows + cols // MX_GROUP) % 9 - 4
    source = (torch.exp2(exponent.float()) * ((cols % 9 - 4) / 4)).bfloat16()
    return [
        TensorSpec("source", list(source.shape), torch.bfloat16, init_value=source),
        TensorSpec("payload", [QUANT_M_TILE, MAIN_IN], torch.float8_e4m3fn),
        TensorSpec("scales", [QUANT_M_TILE // 16, 16 * (MAIN_IN // MX_GROUP)], torch.float8_e8m0fnu, init_value=1),
    ]


def _golden_context_quant(values):
    from quant import pack_mx_a_scale, quantize_mxfp8_upward_reference

    source = torch.nn.functional.pad(values["source"], (0, 0, 0, 1))
    payload, codes = quantize_mxfp8_upward_reference(source)
    values["payload"].copy_(payload)
    values["scales"].view(torch.uint8).copy_(pack_mx_a_scale(codes).reshape_as(values["scales"]))


@pl.jit(auto_scope=False)
def _validate_draft_metadata(
    slot_ids: pl.Tensor[[DECODE_BATCH], pl.INT32],
    generations: pl.Tensor[[DECODE_BATCH], pl.INT32],
    state_tokens: pl.Tensor[[DECODE_BATCH, STATE_TOKEN_WIDTH], pl.INT64],
    state_meta: pl.Tensor[[DECODE_BATCH, REJECTION_STATE_META_WIDTH], pl.INT32],
    block_tables: pl.Tensor[[DSPARK_DRAFT_LAYERS, B_DYN, TABLE_DYN], pl.INT32],
    draft_rope_table: pl.Tensor[[ROPE_ROWS_DYN, ROPE_DIM], pl.FP32],
    padded_slots: pl.Out[pl.Tensor[[DSPARK_DRAFT_LAYERS, MOE_TOKENS], pl.INT32]],
    padded_indices: pl.Out[pl.Tensor[[DSPARK_DRAFT_LAYERS, MOE_TOKENS, DSPARK_SWA_INDEX_WIDTH], pl.INT32]],
    markov_initial: pl.Out[pl.Tensor[[DECODE_BATCH], pl.INT32]],
    markov_slots: pl.Out[pl.Tensor[[DECODE_BATCH], pl.INT32]],
    proposal_owner: pl.Out[pl.Tensor[[DECODE_BATCH], pl.INT32]],
    submitted_requests: pl.Scalar[pl.INDEX],
) -> None:
    """Expose draft pages and the Markov token, write slot and owner from the metadata kernel."""
    block_tables.bind_dynamic(1, B_DYN)
    block_tables.bind_dynamic(2, TABLE_DYN)
    draft_rope_table.bind_dynamic(0, ROPE_ROWS_DYN)
    request_rows = pl.tensor.dim(block_tables, 1)
    anchor_ids = pl.create_tensor([request_rows], dtype=pl.INT64)
    first_positions = pl.create_tensor([request_rows], dtype=pl.INT32)
    proposal_rows = pl.create_tensor([MOE_TOKENS], dtype=pl.INT32)
    markov_offsets = pl.create_tensor([DECODE_BATCH], dtype=pl.INT32)
    markov_stopped = pl.create_tensor([DECODE_BATCH], dtype=pl.INT8)
    padded_ids = pl.create_tensor([MOE_TOKENS], dtype=pl.INT64)
    qkv_positions = pl.create_tensor([MOE_TOKENS], dtype=pl.INT32)
    rope_cos = pl.create_tensor([MOE_TOKENS, ROPE_DIM // 2], dtype=pl.FP32)
    rope_sin = pl.create_tensor([MOE_TOKENS, ROPE_DIM // 2], dtype=pl.FP32)
    pre_mix = pl.create_tensor([MOE_TOKENS, HC_MULT], dtype=pl.FP32)
    dspark_metadata(
        slot_ids, generations, state_tokens, state_meta, block_tables, draft_rope_table,
        anchor_ids, first_positions, proposal_rows,
        markov_initial, markov_offsets, markov_slots, markov_stopped, proposal_owner,
        padded_ids, padded_slots, padded_indices, qkv_positions, rope_cos, rope_sin, pre_mix,
        submitted_requests,
    )


def _build_draft_metadata_specs():
    """Cover page boundaries, duplicate owners, stale generations, and retained drafts."""
    from golden import ScalarSpec, TensorSpec

    requests = DECODE_BATCH - int(4 <= DECODE_BATCH <= 64)
    table_rows, table_pages = DECODE_BATCH, 3
    rope_rows = (table_pages + 1) * BLOCK_SIZE
    table_shape = [DSPARK_DRAFT_LAYERS, table_rows, table_pages]
    block_tables = torch.arange(1, DSPARK_DRAFT_LAYERS * table_rows * table_pages + 1, dtype=torch.int32)
    block_tables = block_tables.reshape(table_shape)
    slot_ids = torch.arange(DECODE_BATCH - 1, -1, -1, dtype=torch.int32)
    generations = slot_ids + 1
    state_tokens = torch.zeros((DECODE_BATCH, STATE_TOKEN_WIDTH), dtype=torch.int64)
    state_tokens[:, 0] = torch.arange(101, 101 + DECODE_BATCH)
    state_meta = torch.zeros((DECODE_BATCH, REJECTION_STATE_META_WIDTH), dtype=torch.int32)
    state_meta[:, STATE_VALID] = 1
    state_meta[:, STATE_GENERATION] = torch.arange(1, DECODE_BATCH + 1)
    state_meta[:, STATE_ANCHOR] = BLOCK_SIZE - 1
    state_meta[::2, STATE_ANCHOR] = table_pages * BLOCK_SIZE - 1
    state_meta[:, STATE_LIMIT] = rope_rows
    if requests >= 7:
        # A stale earlier generation must not steal the last request's slot.
        slot_ids[1] = slot_ids[requests - 1]
        slot_ids[2] = -1
        slot_ids[requests - 2] = slot_ids[0]
        generations[requests - 2] = generations[0]
        state_meta[3, STATE_DRAFT_COUNT] = 1
    slots_shape = [DSPARK_DRAFT_LAYERS, MOE_TOKENS]
    return [
        TensorSpec("slot_ids", [DECODE_BATCH], torch.int32, init_value=slot_ids),
        TensorSpec("generations", [DECODE_BATCH], torch.int32, init_value=generations),
        TensorSpec("state_tokens", list(state_tokens.shape), torch.int64, init_value=state_tokens),
        TensorSpec("state_meta", list(state_meta.shape), torch.int32, init_value=state_meta),
        TensorSpec("block_tables", table_shape, torch.int32, init_value=block_tables),
        TensorSpec("draft_rope_table", [rope_rows, ROPE_DIM], torch.float32, init_value=0),
        TensorSpec("padded_slots", slots_shape, torch.int32),
        TensorSpec("padded_indices", [*slots_shape, DSPARK_SWA_INDEX_WIDTH], torch.int32),
        TensorSpec("markov_initial", [DECODE_BATCH], torch.int32),
        TensorSpec("markov_slots", [DECODE_BATCH], torch.int32),
        TensorSpec("proposal_owner", [DECODE_BATCH], torch.int32),
        ScalarSpec("submitted_requests", torch.int64, requests, compile_runtime=True),
    ]


def _golden_draft_metadata(values):
    """Read reference page IDs directly from the original three-dimensional table."""
    table = values["block_tables"]
    table_pages = table.shape[-1]
    slots = values["padded_slots"].fill_(-1)
    indices = values["padded_indices"].fill_(-1)
    initial = values["markov_initial"].zero_()
    write_slots = values["markov_slots"].zero_()
    owners = values["proposal_owner"].fill_(-1)
    for request in range(values["submitted_requests"]):
        slot = int(values["slot_ids"][request])
        if not 0 <= slot < DECODE_BATCH:
            continue
        meta = values["state_meta"][slot]
        if meta[STATE_VALID] != 1 or meta[STATE_GENERATION] != values["generations"][request]:
            continue
        anchor = int(meta[STATE_ANCHOR])
        end = anchor + DSPARK_QUERY_WIDTH
        if anchor <= 0 or end >= meta[STATE_LIMIT] or end > values["draft_rope_table"].shape[0]:
            continue
        initial[request] = values["state_tokens"][slot, 0]
        if meta[STATE_DRAFT_COUNT] == 0 and owners[slot] == -1:
            owners[slot] = request
            write_slots[request] = slot + 1
        queries = torch.arange(anchor, end, dtype=torch.int32)
        history = torch.arange(max(anchor - DSPARK_WINDOW, 0), end, dtype=torch.int32)
        first_row = request * DSPARK_QUERY_WIDTH
        rows = slice(first_row, first_row + DSPARK_QUERY_WIDTH)
        query_pages = table[:, request, queries // BLOCK_SIZE % table_pages]
        history_pages = table[:, request, history // BLOCK_SIZE % table_pages]
        slots[:, rows] = query_pages * BLOCK_SIZE + queries % BLOCK_SIZE
        history_slots = history_pages * BLOCK_SIZE + history % BLOCK_SIZE
        indices[:, rows, :history.numel()] = history_slots[:, None, :]


if __name__ == "__main__":
    from golden import run
    from pypto.ir import DistributedConfig

    parser = argparse.ArgumentParser(description="V4.1 DSpark context KV validation", allow_abbrev=False)
    parser.add_argument("--decode-batch", type=int, default=DECODE_BATCH)
    parser.add_argument("--ep", type=int, default=C.EP_SIZE, choices=C.SUPPORTED_EP_SIZES)
    parser.add_argument("-p", "--platform", choices=("a5",), default="a5")
    parser.add_argument("-d", "--device", default=",".join(str(rank) for rank in range(EP_SIZE)))
    parser.add_argument("--runtime-dir", type=str, default=None)
    parser.add_argument("--compile-only", action="store_true")
    args = parser.parse_args()
    devices = [int(device) for device in args.device.split(",")]
    if len(devices) != EP_SIZE:
        parser.error(f"drafter needs {EP_SIZE} devices")

    config = {
        "backend_type": args.platform,
        "distributed_config": DistributedConfig(device_ids=devices, num_sub_workers=0),
        "execution_mode": False,
        "ring_heap": (2 * 1024**3, 2 * 1024**3, 1024**3, 512 * 1024**2),
    }
    result = run(
        a5_default_runtime="host_build_graph",
        runtime_dir=args.runtime_dir,
        fn=l3_dspark_prefill_context_kv,
        specs=build_context_kv_specs(),
        golden_fn=golden_context_kv,
        config=config,
        compile_only=args.compile_only,
        rtol=0,
        atol=0,
    )
    print(result)
    if not result.passed:
        raise SystemExit(1)

    if args.runtime_dir is None:
        quant_result = run(
            a5_default_runtime="host_build_graph",
            fn=_validate_context_quant,
            specs=_build_context_quant_specs(),
            golden_fn=_golden_context_quant,
            config=dict(backend_type=args.platform, execution_mode=False, device_id=devices[0]),
            compile_only=args.compile_only,
            rtol=0,
            atol=0,
        )
        if not quant_result.passed:
            raise SystemExit(quant_result.error or 1)

        metadata_result = run(
            a5_default_runtime="host_build_graph",
            fn=_validate_draft_metadata,
            specs=_build_draft_metadata_specs(),
            golden_fn=_golden_draft_metadata,
            config=dict(backend_type=args.platform, execution_mode=False, device_id=devices[0]),
            compile_only=args.compile_only,
            rtol=0,
            atol=0,
        )
        if not metadata_result.passed:
            raise SystemExit(1)
