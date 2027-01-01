# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""DSpark context KV projection, cache publication and sliding-window attention."""

import inspect
import os
from pathlib import Path

import pypto.language as pl
import torch

from quant import decode_window_cache_compare, pack_quantized_cache, unpack_quantized_cache

from config import (
    BLOCK_SIZE, DECODE_BATCH, DECODE_SEQ, DSPARK_DRAFT_LAYERS, DSPARK_QUERY_WIDTH, DSPARK_SWA_INDEX_WIDTH,
    EP_SIZE, FLASH, MOE_TOKENS, ORI_BLOCKS_DYN, T_DYN, WINDOW_CACHE_BYTES,
)
from hc import (
    build_decode_attention_hc_specs, decode_attention_fixture_inputs, golden_decode_attention_hc, mega_mhc,
)
from rmsnorm import rms_norm
from qkv_proj_rope import PROJ_M_TILE as KV_M_TILE
from qkv_proj_rope import (
    KV_BALANCED_M_TILE, WINDOW_ROW_TILE, _window_postprocess, kv_proj, qkv_quant,
    norm_projection_tile, pack_projection_scales, quantize_projection_tile,
    DECODE_ROPE_ROWS_DYN, NATIVE_WEIGHT_BYTES, decode_qkv_fixture_names, prepare_decode_qkv_specs, qkv_proj,
)
from flashmla import decode_mla
from o_proj import o_proj


# Dynamic shape variables.
CONTEXT_T_DYN = pl.dynamic("DSPARK_CONTEXT_T_DYN")
PROJ_ROWS_DYN = pl.dynamic("DSPARK_PROJ_ROWS_DYN")
PROJ_SCALE_ROWS_DYN = pl.dynamic("DSPARK_PROJ_SCALE_ROWS_DYN")


# model config
HC_MULT = FLASH.hc_mult
HC_DIM = FLASH.hc_dim
MIX_HC = FLASH.mix_hc
D = FLASH.hidden_size
HEAD_DIM = FLASH.head_dim
LOCAL_H = FLASH.num_attention_heads
LOCAL_O_GROUPS = FLASH.o_groups
LOCAL_O_WIDTH = LOCAL_O_GROUPS * FLASH.o_lora_rank
O_GROUP_IN = FLASH.num_attention_heads * HEAD_DIM // FLASH.o_groups
O_LORA = FLASH.o_lora_rank
Q_LORA = FLASH.q_lora_rank
ROPE_DIM = FLASH.qk_rope_head_dim
MX_GROUP = FLASH.weight_block_size[0]
MAIN_IN = DSPARK_DRAFT_LAYERS * D
CONTEXT_KV_WIDTH = DSPARK_DRAFT_LAYERS * HEAD_DIM


# Context KV tiles.
CONTEXT_PREFILL_N_TILE = 128
CONTEXT_PREFILL_PUBLISH_ROW_TILE = 7
CONTEXT_DECODE_ROWS = DECODE_BATCH * DECODE_SEQ
CONTEXT_DECODE_PUBLISH_ROW_TILE = 2 if CONTEXT_DECODE_ROWS <= 128 else 4
if CONTEXT_DECODE_ROWS <= 256:
    CONTEXT_DECODE_M_TILE = 16 if CONTEXT_DECODE_ROWS <= 16 else (
        32 if CONTEXT_DECODE_ROWS <= 32 else 64 if CONTEXT_DECODE_ROWS <= 128 else 128
    )
    CONTEXT_DECODE_N_TILE = 64 if CONTEXT_DECODE_ROWS <= 64 else 128
else:
    CONTEXT_DECODE_M_TILE = KV_M_TILE
    if 4 * KV_M_TILE < CONTEXT_DECODE_ROWS <= 4 * KV_BALANCED_M_TILE:
        CONTEXT_DECODE_M_TILE = KV_BALANCED_M_TILE
    CONTEXT_DECODE_N_TILE = 64
CONTEXT_DECODE_K_TILE = 512 if CONTEXT_DECODE_M_TILE <= 64 and CONTEXT_DECODE_N_TILE <= 64 else 256

# Projection tiles.
PROJ_MAX_M_TILE = 256
PROJ_REPLAY_M_TILE = 160
PROJ_N_TILE = 160
QUANT_M_TILE = 32
QUANT_K_TILE = 1024
PREFILL_CONTEXT_ROWS = 4
PREFILL_CONTEXT_SCALE_ROWS = 16
PREFILL_CONTEXT_SCALE_GROUPS = D // MX_GROUP
PREFILL_CONTEXT_SCALE_PAIRS = PREFILL_CONTEXT_SCALE_GROUPS // 2
PREFILL_CONTEXT_PAIR_BYTES = PREFILL_CONTEXT_SCALE_ROWS * 2


def dspark_proj_tiling(rows: int) -> tuple[int, int, int, int]:
    m_tile = min(PROJ_MAX_M_TILE, max(QUANT_M_TILE, 1 << (rows - 1).bit_length()))
    mad_n_tile = 80 if m_tile == 256 else 160
    n_pad_tile = (mad_n_tile + 31) // 32 * 32
    scale_k_tile = 64 if m_tile == 256 else 392 if m_tile == 128 else 480
    return m_tile, mad_n_tile, n_pad_tile, scale_k_tile


DECODE_PROJ_M, DECODE_PROJ_MAD_N, DECODE_PROJ_N_PAD, DECODE_PROJ_SCALE_K = dspark_proj_tiling(CONTEXT_DECODE_ROWS)
DECODE_PROJ_SINGLE_M = CONTEXT_DECODE_ROWS <= DECODE_PROJ_M


_PRO_RMSNORM_DIR = os.environ.get("PYPTO_DSPARK_RMSNORM_PRO_DIR")
_USE_PRO_RMSNORM = bool(_PRO_RMSNORM_DIR)
if _USE_PRO_RMSNORM:
    _pro_headers = Path(_PRO_RMSNORM_DIR).resolve()
    _pro_source = _pro_headers / "dspark_rmsnorm_pro_generated.h"
    if not _pro_source.is_file():
        raise FileNotFoundError(f"Build the PTO Pro RMSNorm with dspark_rmsnorm_pro.py --emit: {_pro_source}")
    _cann_root = Path(os.environ["ASCEND_HOME_PATH"])
    _cann_asc = _cann_root / "asc"
    _pro_includes = (
        _pro_headers, _cann_asc, _cann_asc / "include", _cann_asc / "include/basic_api",
        _cann_asc / "include/comm_api/aicore", _cann_root / "include",
    )
    _cann_pro = _cann_root / "python/site-packages/pypto_pro/include"
    if _cann_pro.is_dir():
        _pro_includes += (_cann_pro,)
    _pro_adapter = Path(__file__).with_name("kernels") / "dspark_rmsnorm_pro.cpp"

    @pl.jit.extern(core_type="aiv", source=_pro_adapter, include_dirs=_pro_includes)
    def _dspark_rmsnorm_pro(
        source: pl.Tensor,
        weight: pl.Tensor,
        output: pl.Out[pl.Tensor],
        rows: pl.Scalar[pl.INT32],
    ) -> None:
        ...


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
    target_hidden: pl.Tensor[[CONTEXT_T_DYN, MAIN_IN], pl.BF16],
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
    """Publish disjoint layer and token tiles in one launch, preserving the physical slot stride."""
    tiles = (rows + row_tile - 1) // row_tile
    cache_rows = pl.tensor.dim(cache, 0) // DSPARK_DRAFT_LAYERS
    for tile in pl.range(pl.tile.get_block_idx(), tiles * DSPARK_DRAFT_LAYERS, pl.tile.get_block_num()):
        layer = tile // tiles
        base = tile % tiles * row_tile
        bank = layer % pl.tensor.dim(weight, 0)
        gamma_row = pl.load(weight, [bank, 0], [1, HEAD_DIM], target_memory=pl.Mem.Vec)
        gamma = pl.reshape(gamma_row, [HEAD_DIM])
        count = pl.min(row_tile, rows - base)
        v = pl.load(
            source, [layer * rows + base, 0], [WINDOW_ROW_TILE, HEAD_DIM],
            valid_shape=[count, HEAD_DIM], target_memory=pl.Mem.Vec,
        )
        c = pl.load(cosine, [base, 0], [WINDOW_ROW_TILE, 32], valid_shape=[count, 32], target_memory=pl.Mem.Vec)
        s = pl.load(sine, [base, 0], [WINDOW_ROW_TILE, 32], valid_shape=[count, 32], target_memory=pl.Mem.Vec)
        targets = pl.load(slots, [layer, base], [1, WINDOW_ROW_TILE], valid_shape=[1, count], target_memory=pl.Mem.Vec)
        raw = pl.reshape(pl.set_validshape(v, WINDOW_ROW_TILE, HEAD_DIM), [WINDOW_ROW_TILE * HEAD_DIM])
        cos = pl.reshape(pl.set_validshape(c, WINDOW_ROW_TILE, 32), [WINDOW_ROW_TILE * 32])
        sin = pl.reshape(pl.set_validshape(s, WINDOW_ROW_TILE, 32), [WINDOW_ROW_TILE * 32])
        payload, factors = _window_postprocess(raw, gamma, cos, sin, count)
        payload_rows = pl.reshape(payload, [WINDOW_ROW_TILE, HEAD_DIM])
        code_rows = pl.reshape(factors, [WINDOW_ROW_TILE, 32])
        records = pl.tile.create([WINDOW_ROW_TILE, HEAD_DIM + 32], dtype=pl.UINT8, target_memory=pl.Mem.Vec)
        records = pl.tile.assemble(records, payload_rows, [0, 0])
        records = pl.tile.assemble(records, code_rows, [0, HEAD_DIM])
        # Consecutive cache records need one store. A ring wrap or a masked row breaks the run.
        first_slot = pl.tile.read(targets, [0, 0])
        contiguous = first_slot >= 0
        for i in pl.range(1, count):
            current_slot = pl.tile.read(targets, [0, i])
            if current_slot != first_slot + i:
                contiguous = False
        if contiguous:
            data = pl.set_validshape(records, count, WINDOW_CACHE_BYTES)
            _all = pl.store(data, [layer * cache_rows + first_slot, 0], cache)
        else:
            for i in pl.range(count):
                slot = pl.tile.read(targets, [0, i])
                if slot >= 0:
                    record = pl.tile.slice(records, [1, HEAD_DIM + 32], [i, 0], valid_shape=[1, WINDOW_CACHE_BYTES])
                    _data = pl.store(record, [layer * cache_rows + slot, 0], cache)
    return cache


@pl.jit.inline(auto_scope=False)
def _publish_context_kv(
    projected: pl.Tensor,
    kv_norm_weight: pl.Tensor,
    slots: pl.Tensor,
    cosine: pl.Tensor,
    sine: pl.Tensor,
    cache: pl.Tensor,
    tokens: pl.Scalar[pl.INT32],
    publish_row_tile: pl.constexpr,
):
    """Normalize, rotate and publish all three draft layers in one launch."""
    tiles = (tokens + publish_row_tile - 1) // publish_row_tile
    workers = pl.max(1, pl.min(tiles * DSPARK_DRAFT_LAYERS, pl.system.available_aiv_count()))
    cache_rows = pl.tensor.dim(cache, 1) * BLOCK_SIZE
    flat_cache = pl.reshape(cache, [DSPARK_DRAFT_LAYERS * cache_rows, WINDOW_CACHE_BYTES])
    with pl.spmd(workers, name_hint="context_norm_rope_publish"):
        _published = context_norm_rope_publish(
            projected, kv_norm_weight, cosine, sine, slots, flat_cache, tokens, publish_row_tile,
        )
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
    elif padded_rows == PROJ_REPLAY_M_TILE:
        # One N160 panel and two 240-group scale loads cover a short replay.
        dspark_proj(target_hidden, weight, scales, projected, rows, PROJ_REPLAY_M_TILE, 160, 160, 240, True)
    else:
        dspark_proj(target_hidden, weight, scales, projected, rows, PROJ_MAX_M_TILE, 80, 96, 64, False)


@pl.jit.inline(auto_scope=False)
def _prefill_context_norm_quant(
    projected: pl.Tensor, weight: pl.Tensor, active: pl.Scalar[pl.INT32], row_tile: pl.constexpr,
):
    """Normalize and quantize draft context directly into the packed KV projection input."""
    capacity = (active + row_tile - 1) // row_tile * row_tile
    payload = pl.create_tensor([capacity, D], dtype=pl.FP8E4M3FN)
    scales = pl.create_tensor([1, capacity * PREFILL_CONTEXT_SCALE_GROUPS], dtype=pl.FP8E8M0)
    # Each MX_A_ZZ scale pair spans 16 rows. Four tasks fill disjoint row ranges.
    scale_tiles = pl.reshape(
        scales, [capacity // PREFILL_CONTEXT_SCALE_ROWS * PREFILL_CONTEXT_SCALE_PAIRS, PREFILL_CONTEXT_PAIR_BYTES],
    )
    tasks = capacity // PREFILL_CONTEXT_ROWS
    workers = pl.min(tasks, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="dspark_prefill_context_norm_quant"):
        worker = pl.tile.get_block_idx()
        gamma = pl.load(weight, [0], [D], target_memory=pl.Mem.Vec)
        for tile in pl.range(worker, tasks, workers):
            first = tile * PREFILL_CONTEXT_ROWS
            live = pl.max(0, pl.min(PREFILL_CONTEXT_ROWS, active - first))
            if live > 0:
                loaded = pl.load(
                    projected, [first, 0], [PREFILL_CONTEXT_ROWS, D],
                    valid_shape=[live, D], target_memory=pl.Mem.Vec,
                )
                padded = pl.tile.fillpad_inplace(loaded, pad_value=pl.PadValue.zero)
                input_rows = pl.set_validshape(padded, PREFILL_CONTEXT_ROWS, D)
                input_flat = pl.reshape(input_rows, [PREFILL_CONTEXT_ROWS * D])
                rounded = norm_projection_tile(input_flat, gamma, PREFILL_CONTEXT_ROWS, D)
                payload_words, code_bytes = quantize_projection_tile(rounded)
                quant_bytes = pl.reinterpret_view(payload_words, pl.INT8, shape=[PREFILL_CONTEXT_ROWS, D])
                packed = pack_projection_scales(code_bytes, PREFILL_CONTEXT_ROWS, D)
                pl.store(pl.reinterpret_view(quant_bytes, pl.FP8E4M3FN), [first, 0], payload)
            else:
                # The KV projection can have more padded rows than the main projection.
                zero_data = pl.tile.full([PREFILL_CONTEXT_ROWS, D], dtype=pl.INT8, value=0)
                zero_codes = pl.tile.full(
                    [PREFILL_CONTEXT_SCALE_PAIRS, PREFILL_CONTEXT_PAIR_BYTES], dtype=pl.UINT8, value=0,
                )
                packed = pl.reinterpret_view(zero_codes, pl.FP8E8M0)
                pl.store(pl.reinterpret_view(zero_data, pl.FP8E4M3FN), [first, 0], payload)
            scale_data = pl.set_validshape(packed, PREFILL_CONTEXT_SCALE_PAIRS, PREFILL_CONTEXT_ROWS * 2)
            pair = first // PREFILL_CONTEXT_SCALE_ROWS * PREFILL_CONTEXT_SCALE_PAIRS
            pl.store(scale_data, [pair, first % PREFILL_CONTEXT_SCALE_ROWS * 2], scale_tiles)
    return payload, scales


@pl.jit.inline(auto_scope=False)
def prefill_dspark_kv(
    target_hidden: pl.Tensor[[CONTEXT_T_DYN, MAIN_IN], pl.BF16],
    main_proj_weight: pl.Tensor[[D, MAIN_IN], pl.FP8E4M3FN],
    main_proj_scale: pl.Tensor[[MAIN_IN // MX_GROUP, D], pl.FP8E8M0],
    main_norm_weight: pl.Tensor[[D], pl.BF16],
    active: pl.Scalar[pl.INT32],
    context_slots: pl.Tensor[[DSPARK_DRAFT_LAYERS, CONTEXT_T_DYN], pl.INT64],
    context_rope_cos: pl.Tensor[[CONTEXT_T_DYN, ROPE_DIM // 2], pl.FP32],
    context_rope_sin: pl.Tensor[[CONTEXT_T_DYN, ROPE_DIM // 2], pl.FP32],
    wkv: pl.Tensor,
    wkv_scale: pl.Tensor,
    kv_norm_weight: pl.Tensor,
    window_cache: pl.InOut[pl.Tensor[[DSPARK_DRAFT_LAYERS, ORI_BLOCKS_DYN,
                                       BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
):
    """Build the three draft KV banks from the live prefix of the captured target rows."""
    target_hidden.bind_dynamic(0, CONTEXT_T_DYN)
    context_slots.bind_dynamic(1, CONTEXT_T_DYN)
    context_rope_cos.bind_dynamic(0, CONTEXT_T_DYN)
    context_rope_sin.bind_dynamic(0, CONTEXT_T_DYN)
    if active > 0:
        context_tokens = pl.min(pl.tensor.dim(target_hidden, 0), pl.cast(active, pl.INDEX))
        proj_rows = (context_tokens + PROJ_MAX_M_TILE - 1) // PROJ_MAX_M_TILE * PROJ_MAX_M_TILE
        if context_tokens <= QUANT_M_TILE:
            proj_rows = QUANT_M_TILE
        elif context_tokens <= 64:
            proj_rows = 64
        elif context_tokens <= 128:
            proj_rows = 128
        elif context_tokens <= PROJ_REPLAY_M_TILE:
            proj_rows = PROJ_REPLAY_M_TILE
        projected = pl.create_tensor([proj_rows, D], dtype=pl.BF16)
        _dspark_proj_dynamic(target_hidden, main_proj_weight, main_proj_scale, projected, context_tokens, proj_rows)
        payload, scales = _prefill_context_norm_quant(projected, main_norm_weight, context_tokens, KV_M_TILE)

        # NZ weights and MX_B_NN scales are contiguous in output-column block order.
        merged_wkv = pl.reshape(wkv, [D, CONTEXT_KV_WIDTH])
        merged_scale = pl.reshape(wkv_scale, [D // MX_GROUP, CONTEXT_KV_WIDTH])
        kv_tokens = pl.cast(context_tokens, pl.INT32)
        kv = pl.create_tensor([DSPARK_DRAFT_LAYERS * kv_tokens, HEAD_DIM], dtype=pl.BF16)
        kv = kv_proj(
            payload, scales, merged_wkv, merged_scale, kv, kv_tokens,
            m_tile=KV_M_TILE, n_tile=CONTEXT_PREFILL_N_TILE, k_tile=256, max_workers=32, prefetch_four_panels=True,
            heads=DSPARK_DRAFT_LAYERS, name_hint="context_kv_proj",
        )
        _cache = _publish_context_kv(
            kv, kv_norm_weight, context_slots, context_rope_cos, context_rope_sin,
            window_cache, kv_tokens, CONTEXT_PREFILL_PUBLISH_ROW_TILE,
        )


@pl.jit.inline(auto_scope=False)
def decode_dspark_kv(
    target_hidden: pl.Tensor[[CONTEXT_T_DYN, MAIN_IN], pl.BF16],
    main_proj_weight: pl.Tensor[[D, MAIN_IN], pl.FP8E4M3FN],
    main_proj_scale: pl.Tensor[[MAIN_IN // MX_GROUP, D], pl.FP8E8M0],
    main_norm_weight: pl.Tensor[[D], pl.BF16],
    active: pl.Scalar[pl.INT32],
    context_slots: pl.Tensor[[DSPARK_DRAFT_LAYERS, CONTEXT_T_DYN], pl.INT64],
    context_rope_cos: pl.Tensor[[CONTEXT_T_DYN, ROPE_DIM // 2], pl.FP32],
    context_rope_sin: pl.Tensor[[CONTEXT_T_DYN, ROPE_DIM // 2], pl.FP32],
    wkv: pl.Tensor,
    wkv_scale: pl.Tensor,
    kv_norm_weight: pl.Tensor,
    window_cache: pl.InOut[pl.Tensor[[DSPARK_DRAFT_LAYERS, ORI_BLOCKS_DYN,
                                       BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    weight_bank_size: pl.constexpr,
):
    """Preserve fixed per-request row offsets and skip masked slots when publishing accepted tokens."""
    target_hidden.bind_dynamic(0, CONTEXT_T_DYN)
    context_slots.bind_dynamic(1, CONTEXT_T_DYN)
    context_rope_cos.bind_dynamic(0, CONTEXT_T_DYN)
    context_rope_sin.bind_dynamic(0, CONTEXT_T_DYN)
    if active > 0:
        context_tokens = pl.tensor.dim(target_hidden, 0)
        proj_rows = DECODE_PROJ_M
        if not DECODE_PROJ_SINGLE_M:
            proj_rows = (context_tokens + DECODE_PROJ_M - 1) // DECODE_PROJ_M * DECODE_PROJ_M
        projected = pl.create_tensor([proj_rows, D], dtype=pl.BF16)
        dspark_proj(
            target_hidden, main_proj_weight, main_proj_scale, projected, context_tokens,
            DECODE_PROJ_M, DECODE_PROJ_MAD_N, DECODE_PROJ_N_PAD, DECODE_PROJ_SCALE_K, DECODE_PROJ_SINGLE_M,
        )
        main_x = pl.create_tensor([context_tokens, D], dtype=pl.BF16)
        if _USE_PRO_RMSNORM:
            workers = pl.min(context_tokens, pl.system.available_aiv_count())
            live_rows = pl.cast(context_tokens, pl.INT32)
            with pl.spmd(workers, name_hint="dspark_rmsnorm_pro"):
                _dspark_rmsnorm_pro(projected, main_norm_weight, main_x, live_rows)
        else:
            rms_norm(projected, main_norm_weight, main_x, context_tokens, width=D, zero_tail=False)
        payload, scales, _ = qkv_quant(main_x, context_tokens, row_tile=CONTEXT_DECODE_M_TILE)

        merged_wkv = pl.reshape(wkv, [D, weight_bank_size * HEAD_DIM])
        merged_scale = pl.reshape(wkv_scale, [D // MX_GROUP, weight_bank_size * HEAD_DIM])
        kv_tokens = pl.cast(context_tokens, pl.INT32)
        kv = pl.create_tensor([DSPARK_DRAFT_LAYERS * kv_tokens, HEAD_DIM], dtype=pl.BF16)
        kv = dspark_context_kv_proj(
            payload, scales, merged_wkv, merged_scale, kv, kv_tokens,
            m_tile=CONTEXT_DECODE_M_TILE, n_tile=CONTEXT_DECODE_N_TILE, k_tile=CONTEXT_DECODE_K_TILE,
            weight_width=weight_bank_size * HEAD_DIM,
        )
        _cache = _publish_context_kv(
            kv, kv_norm_weight, context_slots, context_rope_cos, context_rope_sin,
            window_cache, kv_tokens, CONTEXT_DECODE_PUBLISH_ROW_TILE,
        )


@pl.jit.inline(auto_scope=False)
def dspark_attn(
    payload: pl.Tensor[[T_DYN, D], pl.FP8E4M3FN],
    scales: pl.Tensor,
    wqkv: pl.Tensor[[NATIVE_WEIGHT_BYTES], pl.UINT8],
    kv_norm_weight: pl.Tensor[[HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[LOCAL_O_GROUPS, O_GROUP_IN // 64, O_LORA], pl.INT16],
    wo_b: pl.Tensor[[D, LOCAL_O_WIDTH], pl.FP8E4M3FN],
    wo_b_scale: pl.Tensor[[LOCAL_O_WIDTH // 64, D], pl.INT16],
    qkv_rope_table: pl.Tensor[[DECODE_ROPE_ROWS_DYN, ROPE_DIM], pl.FP32],
    qkv_positions: pl.Tensor[[T_DYN], pl.INT32],
    window_slots: pl.Tensor[[T_DYN], pl.INT32],
    window_indices: pl.Tensor,
    window_cache: pl.InOut[pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    output: pl.Out[pl.Tensor[[T_DYN, D], pl.BF16]],
    num_tokens: pl.Scalar[pl.INT32],
):
    """Project padded QKV and run attention and O projection on the planned prefix."""
    tokens = pl.tensor.dim(payload, 0)
    q = pl.create_tensor([tokens, LOCAL_H * HEAD_DIM], dtype=pl.BF16)
    qkv_proj(
        payload, scales, kv_norm_weight, wqkv, qkv_rope_table, qkv_positions,
        window_slots, window_cache, tokens, q, None, 0,
        query_width=LOCAL_H * HEAD_DIM,
    )
    attn_payload, attn_scales = decode_mla(
        q, window_indices, window_cache, window_indices, window_cache,
        attn_sink, qkv_rope_table, qkv_positions, num_tokens, 0,
    )

    o_proj(
        attn_payload, attn_scales, wo_a, wo_a_scale, wo_b, wo_b_scale, output, num_tokens, prefill=False,
    )
    return output


@pl.jit(auto_scope=False)
def l2_dspark_attn(
    previous: pl.Tensor[[T_DYN, D], pl.BF16],
    residual: pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16],
    prev_post_mix: pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32],
    prev_residual_mix: pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32],
    pre_mix: pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32],
    hc_attn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[3], pl.FP32],
    hc_attn_base: pl.Tensor[[MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[D], pl.BF16],
    wqkv: pl.Tensor[[NATIVE_WEIGHT_BYTES], pl.UINT8],
    kv_norm_weight: pl.Tensor[[HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[LOCAL_O_GROUPS, O_GROUP_IN // 64, O_LORA], pl.INT16],
    wo_b: pl.Tensor[[D, LOCAL_O_WIDTH], pl.FP8E4M3FN],
    wo_b_scale: pl.Tensor[[LOCAL_O_WIDTH // 64, D], pl.INT16],
    rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    qkv_rope_table: pl.Tensor[[DECODE_ROPE_ROWS_DYN, ROPE_DIM], pl.FP32],
    qkv_positions: pl.Tensor[[T_DYN], pl.INT32],
    window_slots: pl.Tensor[[T_DYN], pl.INT32],
    window_indices: pl.Tensor[[T_DYN, DSPARK_SWA_INDEX_WIDTH], pl.INT32],
    window_cache: pl.InOut[pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    output: pl.Out[pl.Tensor[[T_DYN, D], pl.BF16]],
    next_residual: pl.Out[pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16]],
    next_post_mix: pl.Out[pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32]],
    next_residual_mix: pl.Out[pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32]],
    next_pre_mix: pl.Out[pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32]],
    num_tokens: pl.Scalar[pl.INT32],
) -> None:
    previous.bind_dynamic(0, T_DYN)
    qkv_rope_table.bind_dynamic(0, DECODE_ROPE_ROWS_DYN)
    window_cache.bind_dynamic(0, ORI_BLOCKS_DYN)
    mhc_rows = pl.tensor.dim(previous, 0)
    pl.system.set_outer_calendar_hash(mhc_rows * (MOE_TOKENS + 1) + num_tokens)
    normalized = pl.create_tensor([mhc_rows, D], dtype=pl.BF16)
    payload = pl.create_tensor([mhc_rows, D], dtype=pl.FP8E4M3FN)
    mhc_scale_pitch = (mhc_rows + 3) // 4 * 4
    scales = pl.create_tensor([D // 64, mhc_scale_pitch], dtype=pl.INT16)
    mega_mhc(
        previous, residual, pre_mix, prev_post_mix, prev_residual_mix,
        hc_attn_fn, hc_attn_scale, hc_attn_base, attn_norm_weight,
        next_residual, next_pre_mix, next_post_mix, next_residual_mix,
        normalized, payload, scales,
    )
    dspark_attn(
        payload, scales, wqkv, kv_norm_weight, attn_sink, wo_a, wo_a_scale, wo_b, wo_b_scale,
        qkv_rope_table, qkv_positions, window_slots, window_indices, window_cache,
        output, num_tokens,
    )


def _dspark_prefill_context_kv_rank(
    target_hidden: pl.Tensor[[CONTEXT_T_DYN, MAIN_IN], pl.BF16],
    main_proj_weight: pl.Tensor[[D, MAIN_IN], pl.FP8E4M3FN],
    main_proj_scale: pl.Tensor[[MAIN_IN // MX_GROUP, D], pl.FP8E8M0],
    main_norm_weight: pl.Tensor[[D], pl.BF16],
    num_tokens: pl.Tensor[[1], pl.INT32],
    context_slots: pl.Tensor[[DSPARK_DRAFT_LAYERS, CONTEXT_T_DYN], pl.INT64],
    context_rope_cos: pl.Tensor[[CONTEXT_T_DYN, ROPE_DIM // 2], pl.FP32],
    context_rope_sin: pl.Tensor[[CONTEXT_T_DYN, ROPE_DIM // 2], pl.FP32],
    wkv: pl.Tensor[[DSPARK_DRAFT_LAYERS, D, HEAD_DIM], pl.FP8E4M3FN],
    wkv_scale: pl.Tensor[[DSPARK_DRAFT_LAYERS, D // MX_GROUP, HEAD_DIM], pl.FP8E8M0],
    kv_norm_weight: pl.Tensor[[DSPARK_DRAFT_LAYERS, HEAD_DIM], pl.BF16],
    window_cache: pl.InOut[pl.Tensor[[DSPARK_DRAFT_LAYERS, ORI_BLOCKS_DYN,
                                       BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
) -> None:
    active_tokens = pl.read(num_tokens, [0])
    pl.system.set_outer_calendar_hash(active_tokens)
    prefill_dspark_kv(
        target_hidden, main_proj_weight, main_proj_scale, main_norm_weight,
        active_tokens, context_slots, context_rope_cos, context_rope_sin,
        wkv, wkv_scale, kv_norm_weight, window_cache,
    )


l2_dspark_prefill_context_kv_rank = pl.jit(auto_scope=False)(
    _dspark_prefill_context_kv_rank
)


@pl.jit.host
def l3_dspark_prefill_context_kv(
    target_hidden: pl.Tensor[[EP_SIZE, CONTEXT_T_DYN, MAIN_IN], pl.BF16],
    main_proj_weight: pl.Tensor[[EP_SIZE, D, MAIN_IN], pl.FP8E4M3FN],
    main_proj_scale: pl.Tensor[[EP_SIZE, MAIN_IN // MX_GROUP, D], pl.FP8E8M0],
    main_norm_weight: pl.Tensor[[EP_SIZE, D], pl.BF16],
    num_tokens: pl.Tensor[[EP_SIZE, 1], pl.INT32],
    context_slots: pl.Tensor[[EP_SIZE, DSPARK_DRAFT_LAYERS, CONTEXT_T_DYN], pl.INT64],
    context_rope_cos: pl.Tensor[[EP_SIZE, CONTEXT_T_DYN, ROPE_DIM // 2], pl.FP32],
    context_rope_sin: pl.Tensor[[EP_SIZE, CONTEXT_T_DYN, ROPE_DIM // 2], pl.FP32],
    wkv: pl.Tensor[[EP_SIZE, DSPARK_DRAFT_LAYERS, D, HEAD_DIM], pl.FP8E4M3FN],
    wkv_scale: pl.Tensor[[EP_SIZE, DSPARK_DRAFT_LAYERS, D // MX_GROUP, HEAD_DIM], pl.FP8E8M0],
    kv_norm_weight: pl.Tensor[[EP_SIZE, DSPARK_DRAFT_LAYERS, HEAD_DIM], pl.BF16],
    window_cache: pl.InOut[pl.Tensor[[EP_SIZE, DSPARK_DRAFT_LAYERS, ORI_BLOCKS_DYN,
                                       BLOCK_SIZE, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
):
    """Write draft context KV from captured target rows on each rank."""
    target_hidden.bind_dynamic(1, CONTEXT_T_DYN)
    context_slots.bind_dynamic(2, CONTEXT_T_DYN)
    context_rope_cos.bind_dynamic(1, CONTEXT_T_DYN)
    context_rope_sin.bind_dynamic(1, CONTEXT_T_DYN)
    window_cache.bind_dynamic(2, ORI_BLOCKS_DYN)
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
        "DSPARK_CONTEXT_T_DYN": 160,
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
    # Cover a compact 4K replay and keep the final rank idle.
    counts = torch.tensor([140, 5, 64, 128, 129, 159, rows, 0][:EP_SIZE], dtype=torch.int32)
    if EP_SIZE > 1:
        counts[-1] = 0
    params["num_tokens"].init_value = counts[:, None]
    signs = 1 - 2 * ((torch.arange(EP_SIZE)[:, None] + torch.arange(rows)) % 2)
    hidden = signs[:, :, None].expand(-1, -1, MAIN_IN)
    hidden = hidden.to(torch.bfloat16).contiguous()
    # Capture defines only the replay prefix. Poison unused rows, including the entire idle rank.
    for rank, count in enumerate(counts.tolist()):
        hidden[rank, count:] = float("nan")
    params["target_hidden"].init_value = hidden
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
    slots = torch.empty(params["context_slots"].shape, dtype=torch.int64)
    addresses = torch.arange(rows) + BLOCK_SIZE - 3
    for rank, count in enumerate(counts.tolist()):
        # Keep valid slots beyond the live prefix to detect unintended padding writes.
        for layer_id in range(DSPARK_DRAFT_LAYERS):
            slots[rank, layer_id] = (addresses + layer_id * 3) % (2 * BLOCK_SIZE)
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
def validate_context_quant(
    source: pl.Tensor[[QUANT_M_TILE - 1, MAIN_IN], pl.BF16],
    payload: pl.Out[pl.Tensor[[QUANT_M_TILE, MAIN_IN], pl.FP8E4M3FN]],
    scales: pl.Out[pl.Tensor[[QUANT_M_TILE // 16, 16 * (MAIN_IN // MX_GROUP)], pl.FP8E8M0]],
):
    pl.system.set_outer_calendar_hash(0)
    tasks = MAIN_IN // QUANT_K_TILE
    workers = pl.min(pl.min(tasks, 64), pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="dspark_quant"):
        _quantize_context(source, payload, scales, QUANT_M_TILE - 1, tasks, pl.tile.get_block_idx())
    return payload, scales


def build_context_quant_specs():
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


def golden_context_quant(values):
    from quant import pack_mx_a_scale, quantize_mxfp8_upward_reference

    source = torch.nn.functional.pad(values["source"], (0, 0, 0, 1))
    payload, codes = quantize_mxfp8_upward_reference(source)
    values["payload"].copy_(payload)
    values["scales"].view(torch.uint8).copy_(pack_mx_a_scale(codes).reshape_as(values["scales"]))


def golden_dspark_attn(tensors):
    """Compose QKV, shared-history attention, output projection and HC references."""
    from hc import golden_hc_head_norm, golden_hc_mixes, golden_hc_post
    from o_proj import golden_o_proj
    from qkv_proj_rope import golden_qkv_proj_rope
    from quant import quantize_mxfp8_cache
    from flashmla import golden_gather_sparse_attention
    from quant import _publish_quantized_cache

    active = int(tensors["num_tokens"])
    pre, post, residual = golden_hc_mixes(
        tensors["x_hc"], tensors["hc_attn_fn"], tensors["hc_attn_scale"], tensors["hc_attn_base"],
    )
    tensors["attention_pre_mix"].copy_(pre)
    normalized = golden_hc_head_norm(tensors["x_hc"], tensors["incoming_pre_mix"], tensors["attn_norm_weight"])
    payload, factors = unpack_quantized_cache(tensors["window_cache"], False)
    inputs = dict(tensors, x=normalized, window_cache=payload, window_cache_scale=factors)
    for name in ("x", "rope_cos", "rope_sin", "window_slots", "window_indices"):
        inputs[name] = inputs[name][:active]
    projection = torch.zeros_like(tensors["x_hc"][:, 0], dtype=torch.bfloat16)
    packed_cache = tensors["window_cache"]
    if active:
        query, window_kv, _ = golden_qkv_proj_rope(
            inputs["x"], inputs["wq_a"], inputs["wq_a_scale"], inputs["q_norm_weight"],
            inputs["wq_b"], inputs["wq_b_scale"], inputs["wkv"], inputs["wkv_scale"], inputs["kv_norm_weight"],
            inputs["rope_cos"], inputs["rope_sin"], sequential_query=True, qa_scale_alg=1, input_scale_alg=1,
        )
        cache, scale = _publish_quantized_cache(
            inputs["window_cache"], inputs["window_cache_scale"],
            window_kv, inputs["window_slots"], quantize_mxfp8_cache,
        )
        packed_cache = pack_quantized_cache(cache, scale)
        indices = inputs["window_indices"]
        attention_output = golden_gather_sparse_attention(
            query, indices, packed_cache, indices, packed_cache, inputs["attn_sink"],
            compressed_keys=0, key_tile=64,
        )
        projected = golden_o_proj(
            attention_output, inputs["rope_cos"], inputs["rope_sin"], inputs["wo_a"], inputs["wo_b"], inputs["wo_b_scale"],
            wo_a_scale=inputs["wo_a_scale"], sequential_projection=True,
        )
        projection[:active].copy_(projected)
    tensors["attention_output"] = projection
    tensors["attention_hidden"].copy_(golden_hc_post(projection, tensors["x_hc"], post, residual))
    tensors["window_cache"].copy_(packed_cache)


def build_attention_specs(seed: int = 43, *, param_names=None):
    """Build shared-history queries, HC inputs and runtime specifications."""
    import torch
    from golden import ScalarSpec, TensorSpec
    from hc import make_hc_inputs
    import math
    from quant import pack_fp8_nz, pack_mx_b_scale
    from quant import quantize_mxfp8_upward_reference, quantize_o_projection_weight
    from quant import quantize_mxfp8_cache
    from rope_tables import precompute_rope_tables
    from utils import DECODE_FIXTURE_PREFIX, compact_window_table, paged_slots

    gen = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return torch.randn(*shape, generator=gen)

    def weight(k, n):
        payload, scales = quantize_mxfp8_upward_reference(rand(n, k) / math.sqrt(k))
        packed_scales = pack_mx_b_scale(scales.T.contiguous()).view(torch.float8_e8m0fnu)
        return payload.T.contiguous(), packed_scales

    qa, qas = weight(D, Q_LORA)
    qb, qbs = weight(Q_LORA, LOCAL_H * HEAD_DIM)
    kv, kvs = weight(D, HEAD_DIM)
    ob, obs = quantize_o_projection_weight(rand(D, LOCAL_O_WIDTH) / math.sqrt(LOCAL_O_WIDTH))
    qa = pack_fp8_nz(qa)
    qb = pack_fp8_nz(qb)
    kv = pack_fp8_nz(kv)
    prefix = DECODE_FIXTURE_PREFIX
    query_width = DSPARK_QUERY_WIDTH
    active = DECODE_BATCH * query_width
    table, pages = compact_window_table([prefix] * DECODE_BATCH, [query_width] * DECODE_BATCH)
    cache, cache_scale = quantize_mxfp8_cache(rand(pages, BLOCK_SIZE, 1, HEAD_DIM).to(torch.bfloat16))
    hc_inputs = make_hc_inputs(MOE_TOKENS, seed, "random")
    hc_inputs["x_hc"][active:] = 0
    values = dict(
        x_hc=hc_inputs["x_hc"], incoming_pre_mix=hc_inputs["pre_mix"],
        hc_attn_fn=hc_inputs["hc_attn_fn"], hc_attn_scale=hc_inputs["hc_attn_scale"],
        hc_attn_base=hc_inputs["hc_attn_base"], attn_norm_weight=hc_inputs["attn_norm_weight"],
        wq_a=qa, wq_a_scale=qas, q_norm_weight=(rand(Q_LORA) * 0.1 + 1).to(torch.bfloat16),
        wq_b=qb, wq_b_scale=qbs,
        wkv=kv, wkv_scale=kvs, kv_norm_weight=(rand(HEAD_DIM) * 0.1 + 1).to(torch.bfloat16),
        attn_sink=rand(LOCAL_H) * 2,
    )
    wo_a = (rand(LOCAL_O_GROUPS, O_LORA, O_GROUP_IN) / math.sqrt(O_GROUP_IN)).to(torch.bfloat16)
    values["wo_a"], values["wo_a_scale"] = quantize_o_projection_weight(wo_a)
    values.update(wo_b=ob, wo_b_scale=obs)
    end = prefix + query_width
    positions = torch.arange(prefix, end).repeat(DECODE_BATCH)
    requests = torch.arange(DECODE_BATCH).repeat_interleave(query_width)
    cos, sin = precompute_rope_tables(end, compressed_attention=False)
    values["rope_cos"] = cos[positions]
    values["rope_sin"] = sin[positions]
    values["window_slots"] = paged_slots(positions, requests, table)
    visible_start = max(0, prefix - FLASH.sliding_window)
    visible = torch.arange(visible_start, end).expand(DECODE_BATCH, -1)
    owners = torch.arange(DECODE_BATCH).unsqueeze(1).expand_as(visible)
    shared_slots = paged_slots(visible.flatten(), owners.flatten(), table)
    shared_indices = shared_slots.reshape_as(visible).to(torch.int32)
    indices = torch.full((active, DSPARK_SWA_INDEX_WIDTH), -1, dtype=torch.int32)
    indices[:, :visible.shape[1]] = shared_indices.repeat_interleave(query_width, dim=0)
    values["window_indices"] = indices
    for name in ("rope_cos", "rope_sin", "window_slots", "window_indices"):
        current = values[name]
        fill = -1 if name in ("window_slots", "window_indices") else 0
        padded = torch.full((MOE_TOKENS, *current.shape[1:]), fill, dtype=current.dtype)
        padded[:active] = current
        values[name] = padded
    values["window_cache"] = pack_quantized_cache(cache, cache_scale)
    specs = [TensorSpec(name, list(value.shape), value.dtype, init_value=value) for name, value in values.items()]
    specs.append(TensorSpec("attention_pre_mix", [MOE_TOKENS, HC_MULT], torch.float32))
    specs.append(TensorSpec("attention_hidden", [MOE_TOKENS, HC_MULT, D], torch.float32))
    specs.append(ScalarSpec("num_tokens", torch.int32, active, compile_runtime=True))
    by_name = {spec.name: spec for spec in specs}
    return [by_name[name] for name in param_names] if param_names is not None else specs


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(allow_abbrev=False, description="V4.1 DSpark non-causal SWA validation")
    parser.add_argument("--decode-batch", type=int, default=DECODE_BATCH)
    parser.add_argument("--decode-seq", type=int, default=DECODE_SEQ, help="Verification positions per request (K + 1)")
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a5"], default="a5")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--runtime-dir", type=str, default=None)
    args = parser.parse_args()
    if args.execution_mode:
        parser.error("DSpark native attention requires A5 device execution; simulator support is unavailable")
    from golden import ratio_allclose, run

    args.golden_data = None
    fixture_names = decode_qkv_fixture_names(l2_dspark_attn.param_names)
    original = build_attention_specs(param_names=decode_attention_fixture_inputs(fixture_names))
    original = build_decode_attention_hc_specs(original, fixture_names, 43, trim_rows=DECODE_BATCH * DSPARK_QUERY_WIDTH)

    def golden(tensors):
        golden_decode_attention_hc(tensors, golden_dspark_attn, swa_outputs=True)

    specs, _, _, reference = prepare_decode_qkv_specs(
        original, args, l2_dspark_attn.param_names, golden,
    )
    result = run(
        a5_default_runtime="host_build_graph",
        fn=l2_dspark_attn,
        specs=specs,
        golden_fn=reference,
        compare_fn={
            "output": ratio_allclose(atol=1e-2, rtol=1.0 / 128),
            "next_pre_mix": ratio_allclose(atol=2.5e-5, rtol=5e-3),
            "next_post_mix": ratio_allclose(atol=2.5e-5, rtol=5e-3),
            "next_residual_mix": ratio_allclose(atol=2.5e-5, rtol=5e-3),
            "next_residual": ratio_allclose(atol=5e-4, rtol=8e-3, max_error_ratio=1e-3),
            "window_cache": decode_window_cache_compare(DECODE_BATCH * DSPARK_QUERY_WIDTH),
        },
        config={"backend_type": args.backend_type, "device_id": args.device,
                "execution_mode": args.execution_mode},
        compile_only=args.compile_only,
        runtime_dir=args.runtime_dir,
    )
    print(result)
    if not result.passed:
        raise SystemExit(1)
