# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""DeepSeek-V4.1-Flash W8A8 Decode MoE operator, FusedDeepMoE kernel binding, and EP16 validation entry."""

import argparse
import ctypes
import math
import re
import shutil
import statistics
import subprocess
import time
from pathlib import Path

import pypto.language as pl
import pypto.language.distributed as pld

import config as C

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-p", "--platform", choices=["a2a3"], default="a2a3")
    parser.add_argument("-d", "--device", default="0")
    parser.add_argument("--tp", type=int, choices=C.SUPPORTED_TP_SIZES, default=None,
                        help="tensor-parallel size (single-device gate: 1, EP16 default: 4)")
    parser.add_argument("--rows", type=int, default=8,
                        help="live token rows per DP group (default 8; e.g. 6/12/24/48 for TP1 DSpark BS16/32/64/128)")
    parser.add_argument("--fused", action=argparse.BooleanOptionalAction, default=True,
                        help="use the fused 1C2V EP16 MoE kernel (default: enabled for CI validation)")
    parser.add_argument("--routed-dtype", choices=["I8", "I4"], default="I8",
                        help="routed expert HBM weight dtype (I8 or packed INT4 I4)")
    parser.add_argument("--repeat-experts", action="store_true", help="check upper expert slots and varied scales")
    parser.add_argument("--wait", action="store_true", help="wait for an idle 16-device A3 host")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--runtime-dir", type=Path)
    mode.add_argument("--compile-only", action="store_true", help="generate the graph only")
    mode.add_argument("--prepare", action="store_true", help="also build chip binaries without dispatch")
    args = parser.parse_args()
    devices = [int(device) for device in args.device.split(",")]
    build_only = args.compile_only or args.prepare
    single = len(devices) == 1 and not build_only
    if min(devices) < 0 or len(devices) != len(set(devices)) or len(devices) not in (1, C.EP_SIZE):
        parser.error("provide one device or sixteen distinct nonnegative device IDs")
    if single and (args.wait or args.runtime_dir or args.repeat_experts or not args.fused or args.tp not in (None, 1)):
        parser.error("distributed validation requires an explicit EP16 device list")
    args.tp = args.tp or (1 if single else 4)
    if build_only:
        if args.wait:
            parser.error("build-only mode does not reserve devices")
        print("BUILD ONLY - no numerical validation")
        devices = list(range(C.EP_SIZE))
    if args.runtime_dir:
        cfg_text = (args.runtime_dir / "next_levels/l2_decode_moe/kernel_config.py").read_text()
        if ("fuseddeepmoe_aic" in cfg_text) != args.fused:
            parser.error("The selected artifact and --fused must match")
    if args.wait and devices != list(range(C.EP_SIZE)):
        parser.error("--wait requires the full physical device range 0-15")
    dp = C.EP_SIZE // args.tp
    if not 1 <= args.rows <= 64 or args.rows % args.tp != 0:
        parser.error(f"--rows ({args.rows}) must be in 1..64 and divisible by --tp ({args.tp})")
    if (args.rows * dp * C._DEFAULT_FLASH.num_experts_per_tok) % C.EP_SIZE != 0:
        parser.error(f"total routes ({args.rows * dp * C._DEFAULT_FLASH.num_experts_per_tok}) must divide EP16 evenly")
    capacity = next((cap for cap in C.DECODE_CAPACITIES if cap >= args.rows), None)
    if capacity is None:
        parser.error(f"no Decode capacity in {C.DECODE_CAPACITIES} covers --rows {args.rows}")
    req_slots = 8 if (args.tp == 4 and args.rows <= 8) else 1
    C.configure(
        tp=args.tp, dp=dp, ep=C.EP_SIZE, decode_capacity=capacity, request_slots=req_slots,
        fused_moe=args.fused, routed_weight_dtype=args.routed_dtype,
    )
    if args.runtime_dir and not args.fused:
        pair_expected = (
            args.rows == 2 * C.TP_SIZE
            and not C.ROUTED_INT4
            and (C.TP_SIZE == 1 or C.PACKED_ROUTED_WEIGHTS)
        )
        if ("dispatch_pair" in cfg_text) != pair_expected:
            parser.error("The selected artifact row mode and --rows must match")
        if ("w4a8_grouped" in cfg_text) != C.ROUTED_INT4:
            parser.error("The selected artifact and --routed-dtype must match")

from config import DECODE_CAPACITY, FUSED_MOE, ROUTE_T_DYN, ROUTED_INT4, SLAB_T_DYN, T_DYN
from gate import gate_from_fp32
from hc import hc_ffn_decode_mixes
from rmsnorm import _decode_rms_norm_owner_tile
from moe import (
    AUX_WIDTH, D, EP_SIZE, HC_DIM, HC_MULT, MIX_HC, MOE_INTER, N_EXPERTS, N_LOCAL_EXPERTS,
    ROUTE_WIDTH, SIGNAL_PAD, TOPK, TP_SIZE, _decode_ffn_owner_norm, _local_token_count,
    clear_moe_signals, moe_sublayer,
)


# Fused Decode (EP16 external kernel)
FDM_CLUSTERS = 24
FDM_MAX_OWNED = min(64, (DECODE_CAPACITY + TP_SIZE - 1) // TP_SIZE)
FDM_GATE_CAP = 16 if FDM_MAX_OWNED <= 16 else (32 if FDM_MAX_OWNED <= 32 else 64)

# Gate clears the full padded route panel. The EP kernel consumes only the compact owner prefix.
FDM_ROUTE_ROWS = FDM_GATE_CAP if TP_SIZE == 2 else FDM_MAX_OWNED

# Reuse recv_meta as the symmetric FusedDeepMoE workspace (32 KiB rows; layout owned by kernels/fuseddeepmoe.cpp).
_FDM_ROW_KIB = 32
_FDM_WORDS_PER_KIB = 1024 // 4
FDM_WORDS = _FDM_ROW_KIB * _FDM_WORDS_PER_KIB
_FDM_ROWS_PER_MIB = 1024 // _FDM_ROW_KIB


def _fdm_window_mib(max_rows: int, *, routed_int4: bool = False) -> tuple[int, int, int]:
    """Return (data_mib, scratch_mib, total_mib) for the FusedDeepMoE window; must match kernels/fuseddeepmoe.cpp."""
    mib = 1024 * 1024
    align512 = lambda n: (n + 511) // 512 * 512
    ceil_mib = lambda n: (n + mib - 1) // mib
    data_mib = ceil_mib(2 * N_EXPERTS * max_rows * D * 2 + EP_SIZE * 512)
    count = max_rows * EP_SIZE * TOPK + max_rows
    if routed_int4:
        # Native W4A8 mad_s4 keeps 2-row (hi/lo) INT32 GEMM outputs disjoint from FP32 SwiGLU output.
        swap_bytes = 2 * count * (2 * MOE_INTER) * 4 + count * (2 * MOE_INTER) * 4
        gmm2_c_bytes = 2 * count * D * 4
    else:
        swap_bytes = count * D * 4
        gmm2_c_bytes = count * D * 4
    gmm2_c_off = (
        512 * 1024
        + count * D
        + align512(count * 4)
        + swap_bytes
        + 512 + N_LOCAL_EXPERTS * 72 * 32
        + align512(max_rows * TOPK * 4)
        + N_EXPERTS * 4
    )
    scratch_mib = ceil_mib(gmm2_c_off + gmm2_c_bytes)
    return data_mib, scratch_mib, data_mib + 2 + scratch_mib + 2


def validate_fused_rows(rows: int, tp: int = TP_SIZE, max_owned: int = 64) -> None:
    """Validate that per-rank owned rows fit within FusedDeepMoE's 64-row kernel limit."""
    if rows < 0:
        raise ValueError(f"FusedDeepMoE group row count must be nonnegative, got {rows}")
    owned = (rows + tp - 1) // tp
    if owned > max_owned:
        raise ValueError(
            f"FusedDeepMoE supports at most {max_owned} owned rows per rank "
            f"(got {rows} group rows with TP={tp} -> {owned} owned rows)"
        )


FDM_DATA_MIB, FDM_SCRATCH_MIB, FDM_TOTAL_MIB = _fdm_window_mib(FDM_MAX_OWNED, routed_int4=ROUTED_INT4)
_FDM_STATE_ROW = FDM_DATA_MIB * _FDM_ROWS_PER_MIB
META_ROWS, META_COLS = (FDM_TOTAL_MIB * _FDM_ROWS_PER_MIB, FDM_WORDS) if FUSED_MOE else (EP_SIZE, N_LOCAL_EXPERTS)

# Per-launch local counter slices inside the 2 MiB state bank (offsets match kernels/fuseddeepmoe.cpp).
FDM_NOTIFY_GMM2_ROW = _FDM_STATE_ROW + 802 // _FDM_ROW_KIB
FDM_NOTIFY_GMM2_COL = (802 % _FDM_ROW_KIB) * _FDM_WORDS_PER_KIB
FDM_NOTIFY_GMM2_WORDS = (N_LOCAL_EXPERTS + 1) * 32

FDM_GROUP_TOKEN_ROW = _FDM_STATE_ROW + 932 // _FDM_ROW_KIB
FDM_GROUP_TOKEN_COL = (932 % _FDM_ROW_KIB) * _FDM_WORDS_PER_KIB
FDM_GROUP_TOKEN_WORDS = (N_LOCAL_EXPERTS + 1) * 32

FDM_SOFT_SYNC_ROW = _FDM_STATE_ROW + 964 // _FDM_ROW_KIB
FDM_SOFT_SYNC_COL = (964 % _FDM_ROW_KIB) * _FDM_WORDS_PER_KIB
FDM_SOFT_SYNC_WORDS = (2 * N_LOCAL_EXPERTS + 1) * 128

FDM_SEND_DONE_ROW = _FDM_STATE_ROW + 992 // _FDM_ROW_KIB
FDM_SEND_DONE_COL = (992 % _FDM_ROW_KIB) * _FDM_WORDS_PER_KIB
FDM_SEND_DONE_WORDS = (N_LOCAL_EXPERTS + 1) * N_LOCAL_EXPERTS * 8


@pl.jit.inline(auto_scope=False)
def _prepare_fdm_gate(
    source: pl.Tensor, norm_weight: pl.Tensor, x: pl.Tensor, gate_x: pl.Tensor,
    local_tokens: pl.Scalar[pl.INDEX], tp_rank: pl.Scalar[pl.INT32],
):
    """Normalize TP1 and TP2 owner rows and share the rounded BF16 input with the FP32 gate."""
    weight = pl.reshape(norm_weight, [1, D])
    workers = pl.min(FDM_GATE_CAP, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="fdm_gate_cast", allow_early_resolve=True):
        worker = pl.tile.get_block_idx()
        for row in pl.range(worker, FDM_GATE_CAP, workers):
            if row < local_tokens:
                if TP_SIZE <= 2:
                    owner = pl.cast(row, pl.INT32) * TP_SIZE + tp_rank
                    value = _decode_rms_norm_owner_tile(source, weight, owner)
                    pl.tile.store(value, [row, 0], x)
                else:
                    value = pl.tile.load(x, [row, 0], [1, D])
                pl.tile.store(pl.cast(value, pl.FP32), [row, 0], gate_x)
            else:
                zero = pl.tile.full([1, D], dtype=pl.FP32, value=0.0)
                pl.tile.store(zero, [row, 0], gate_x)


@pl.jit.inline(auto_scope=False)
def _clear_fdm_workspace(window: pld.DistributedTensor):
    """Reset per-launch local counters before fuseddeepmoe without touching persistent parity state."""
    worker = pl.tile.get_block_idx()
    zeros = pl.tile.full([1, FDM_SOFT_SYNC_WORDS], dtype=pl.INT32, value=0)
    if worker == 0:
        pl.tile.store(pl.tile.slice(zeros, [1, FDM_SEND_DONE_WORDS], [0, 0]),
                      [FDM_SEND_DONE_ROW, FDM_SEND_DONE_COL], window)
    elif worker == 1:
        pl.tile.store(pl.tile.slice(zeros, [1, FDM_NOTIFY_GMM2_WORDS], [0, 0]),
                      [FDM_NOTIFY_GMM2_ROW, FDM_NOTIFY_GMM2_COL], window)
    elif worker == 2:
        pl.tile.store(pl.tile.slice(zeros, [1, FDM_GROUP_TOKEN_WORDS], [0, 0]),
                      [FDM_GROUP_TOKEN_ROW, FDM_GROUP_TOKEN_COL], window)
    elif worker == 3:
        pl.tile.store(pl.tile.slice(zeros, [1, FDM_SOFT_SYNC_WORDS], [0, 0]),
                      [FDM_SOFT_SYNC_ROW, FDM_SOFT_SYNC_COL], window)


def _fuseddeepmoe_kernel():
    """Bind kernels/fuseddeepmoe.cpp as a mixed 1C2V external kernel using standard CANN headers."""
    from utils import cann_include_dirs

    kernel = (Path(__file__).parent / "kernels" / "fuseddeepmoe.cpp").resolve()
    return pl.jit.extern(core_type="mixed", aic_source=kernel, aiv_source=kernel,
                         dual_aiv_dispatch=True, include_dirs=(kernel.parent, *cann_include_dirs()))


if FUSED_MOE:
    @_fuseddeepmoe_kernel()
    def fuseddeepmoe(
        x: pl.Tensor, ids: pl.Tensor, weights: pl.Tensor,
        w1: pl.Tensor, w3: pl.Tensor, s13: pl.Tensor, w2: pl.Tensor, s2: pl.Tensor,
        sw13: pl.Tensor, ss13: pl.Tensor, sw2: pl.Tensor, ss2: pl.Tensor,
        window: pl.InOut[pld.DistributedTensor],
        routed: pl.Out[pl.Tensor], shared: pl.Out[pl.Tensor],
        actual_rows: pl.Scalar[pl.INT32], max_rows: pl.Scalar[pl.INT32],
    ) -> None:
        """Mixed 1C2V FusedDeepMoE kernel (17 explicit args; Simpler appends CommContext* at slot 17)."""
        ...


@pl.jit.inline(auto_scope=False)
def _fused_moe_sublayer(
    x_hc: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    pre_mix: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
    hc_ffn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[3], pl.FP32],
    hc_ffn_base: pl.Tensor[[MIX_HC], pl.FP32],
    ffn_norm_weight: pl.Tensor[[D], pl.BF16],
    gate_weight: pl.Tensor,
    correction_bias: pl.Tensor,
    routed_w1: pl.Tensor,
    routed_w1_scale: pl.Tensor,
    routed_w2: pl.Tensor,
    routed_w2_scale: pl.Tensor,
    routed_w3: pl.Tensor,
    routed_w3_scale: pl.Tensor,

    shared_w13: pl.Tensor[[D, 2 * MOE_INTER], pl.INT8, pl.NZ],
    shared_w1_scale: pl.Tensor[[1, MOE_INTER], pl.FP32, pl.ND],
    shared_w2: pl.Tensor[[MOE_INTER, D], pl.INT8, pl.NZ],
    shared_w2_scale: pl.Tensor[[1, D], pl.FP32, pl.ND],
    shared_w3_scale: pl.Tensor[[1, MOE_INTER], pl.FP32, pl.ND],
    recv_meta: pld.DistributedTensor,
    recv_x: pld.DistributedTensor,
    recv_weights: pld.DistributedTensor,
    arrived: pld.DistributedTensor[[EP_SIZE, SIGNAL_PAD], pl.INT32],
    data_arrived: pld.DistributedTensor,
    routed_output: pld.DistributedTensor[[ROUTE_T_DYN, D], pl.BF16],
    combine_arrived: pld.DistributedTensor,
    ffn_input: pl.Tensor[[T_DYN, D], pl.BF16],
    ffn_owned: pl.Tensor[[T_DYN, D], pl.BF16],
    next_pre_mix: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
    post_mix: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
    residual_mix: pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32],
    local_ffn_normed: pl.Tensor[[SLAB_T_DYN, D], pl.BF16],
    indices: pl.Tensor,
    weights: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    ep_rank: pl.Scalar[pl.INT32],
    tp_rank: pl.Scalar[pl.INT32],
    moe_epoch: pl.Scalar[pl.INT32],
    reuse_deps: pl.Array[1, pl.TASK_ID],
    next_round_deps: pl.Array[1, pl.TASK_ID],
    prefill: pl.constexpr,
    hc_precomputed: pl.constexpr,
    slab_rows: pl.constexpr,
    x_norm_mx: pl.Tensor[[SLAB_T_DYN, D], pl.INT8],
    x_norm_scale: pl.Tensor[[1, SLAB_T_DYN], pl.FP32],
    source_mask: pl.Scalar[pl.INDEX] = 0,
    route_signals: pl.Scalar[pl.BOOL] = False,
    overlap_round_fence: pl.Scalar[pl.BOOL] = False,
    all_two_rows: pl.Scalar[pl.INDEX] = 0,
    local_experts: pl.constexpr = N_LOCAL_EXPERTS,
    top_k: pl.constexpr = TOPK,
):
    """Fused Decode MoE sublayer with the same interface and mHC side outputs as moe_sublayer."""
    # 1. Update mHC decode mixes (skip idle ranks whose attention_hidden tail is uninitialized).
    if not hc_precomputed:
        if num_tokens == 1:
            hc_ffn_decode_mixes(
                x_hc, hc_ffn_fn, hc_ffn_scale, hc_ffn_base, next_pre_mix, post_mix, residual_mix,
                num_tokens, one_token=True,
            )
        elif num_tokens > 0:
            hc_ffn_decode_mixes(
                x_hc, hc_ffn_fn, hc_ffn_scale, hc_ffn_base, next_pre_mix, post_mix, residual_mix,
                num_tokens, one_token=False,
            )

    # 2. Normalize owner rows and write compact top-k routes for the fused kernel.
    # Bound local_tokens <= FDM_MAX_OWNED before route packing; fuseddeepmoe traps on out-of-range counts.
    # Idle ranks (local_tokens == 0) still enter fuseddeepmoe so EP parity and barriers stay in lockstep.
    local_tokens = _local_token_count(num_tokens, tp_rank)
    # The standalone validator supplies compact IDs. Forward layers keep private per-layer routes.
    if indices.shape[1] == TOPK:
        route_ids = indices
    else:
        route_ids = pl.create_tensor([FDM_ROUTE_ROWS, TOPK], dtype=pl.INT32)
    route_weights = pl.create_tensor([FDM_ROUTE_ROWS, TOPK], dtype=pl.FP32)
    if local_tokens > 0 and local_tokens <= FDM_MAX_OWNED:
        if TP_SIZE > 2:
            _decode_ffn_owner_norm(ffn_input, ffn_norm_weight, local_ffn_normed, num_tokens, tp_rank, local_tokens)
        gate_x = pl.create_tensor([FDM_GATE_CAP, D], dtype=pl.FP32)
        _prepare_fdm_gate(ffn_input, ffn_norm_weight, local_ffn_normed, gate_x, local_tokens, tp_rank)
        if TP_SIZE <= 2 and FDM_ROUTE_ROWS == FDM_GATE_CAP:
            gate_from_fp32(gate_x, gate_weight, correction_bias, local_tokens, route_ids, route_weights,
                           FDM_GATE_CAP, decode=True, n_experts=N_EXPERTS, top_k=TOPK)
        else:
            gate_from_fp32(gate_x, gate_weight, correction_bias, local_tokens, indices, weights, FDM_GATE_CAP,
                           decode=True, n_experts=N_EXPERTS, top_k=TOPK)
            with pl.at(level=pl.Level.CORE_GROUP, name_hint="fdm_pack_routes"):
                for row in pl.range(local_tokens):
                    for k in pl.range(TOPK):
                        pl.write(route_ids, [row, k], pl.read(indices, [row, k]))
                        pl.write(route_weights, [row, k], pl.read(weights, [row, k]))
    elif TP_SIZE != 1 and num_tokens > 0:
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="fdm_peer_attn_fence"):
            _attn_done = pl.read(ffn_input, [0, 0])
            pl.write(ffn_input, [0, 0], _attn_done)
            pl.write(route_ids, [0, 0], pl.const(0, pl.INT32))

    # 3. Concatenate gate/up dequant scales into [gate, up] halves; weights stay in native NZ layout.
    s13 = pl.create_tensor([N_LOCAL_EXPERTS, 2 * MOE_INTER], dtype=pl.FP32)
    ss13 = pl.create_tensor([1, 2 * MOE_INTER], dtype=pl.FP32)
    scale_workers = pl.min(N_LOCAL_EXPERTS, pl.system.available_aiv_count())
    with pl.spmd(scale_workers, name_hint="fdm_scales"):
        worker = pl.tile.get_block_idx()
        for i in pl.range(worker, N_LOCAL_EXPERTS, scale_workers):
            pl.tile.store(pl.tile.load(routed_w1_scale, [i, 0], [1, MOE_INTER]), [i, 0], s13)
            pl.tile.store(pl.tile.load(routed_w3_scale, [i, 0], [1, MOE_INTER]), [i, MOE_INTER], s13)
            if i == 0:
                pl.tile.store(pl.tile.load(shared_w1_scale, [0, 0], [1, MOE_INTER]), [0, 0], ss13)
                pl.tile.store(pl.tile.load(shared_w3_scale, [0, 0], [1, MOE_INTER]), [0, MOE_INTER], ss13)

    # 4. Reset per-launch counters, launch the 24-cluster fused kernel, then fence the EP round.
    # Launching with fixed FDM_CLUSTERS (24) rejects smaller virtual partitions before EP16 collective entry.
    actual_rows = pl.cast(local_tokens, pl.INT32)
    max_rows = pl.const(FDM_MAX_OWNED, pl.INT32)
    routed = pl.create_tensor([FDM_MAX_OWNED, D], dtype=pl.FP32)
    shared = pl.create_tensor([FDM_MAX_OWNED, D], dtype=pl.BF16)
    with pl.spmd(4, name_hint="fdm_clear_recv", deps=[reuse_deps]) as cleared:
        _clear_fdm_workspace(recv_meta)
    with pl.spmd(FDM_CLUSTERS, sync_start=True, deps=[cleared], name_hint="fuseddeepmoe") as done:
        fuseddeepmoe(
            local_ffn_normed, route_ids, route_weights,             # slots 0..2  : x, compact ids, compact weights
            routed_w1, routed_w3, s13, routed_w2, routed_w2_scale,  # slots 3..7  : routed W1/W3/s13/W2/s2
            shared_w13, ss13, shared_w2, shared_w2_scale,           # slots 8..11 : shared W13/ss13/W2/ss2
            recv_meta, routed, shared, actual_rows, max_rows,       # slots 12..16: window, outs, scalars (+17 ctx)
        )

    release_workers = pl.min(EP_SIZE, pl.system.available_aiv_count())
    with pl.spmd(release_workers, name_hint="fdm_round_release", deps=[done],
                 allow_early_resolve=False) as release_tid:
        worker = pl.tile.get_block_idx()
        for peer in pl.range(worker, EP_SIZE, release_workers):
            if peer != ep_rank:
                pld.system.notify(target=arrived, peer=peer, offsets=[ep_rank, 0],
                                  value=moe_epoch, op=pld.NotifyOp.Set)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="fdm_round_released", deps=[release_tid]) as released:
        for peer in pl.range(EP_SIZE):
            if peer != ep_rank:
                pld.system.defer_wait(signal=arrived, offsets=[peer, 0],
                                      expected=moe_epoch, cmp=pld.WaitCmp.Ge)

    next_round_deps[0] = released

    # 5. Sum routed + shared outputs in FP32 and scatter back to interleaved TP positions.
    scatter_workers = pl.min(FDM_MAX_OWNED, pl.system.available_aiv_count())
    with pl.spmd(scatter_workers, name_hint="fdm_add_scatter", deps=[released], allow_early_resolve=True):
        worker = pl.tile.get_block_idx()
        for row in pl.range(worker, FDM_MAX_OWNED, scatter_workers):
            if row < local_tokens:
                routed_row = pl.tile.load(routed, [row, 0], [1, D])
                shared_row = pl.tile.load(shared, [row, 0], [1, D])
                total = pl.add(routed_row, pl.cast(shared_row, pl.FP32))
                pl.tile.store(pl.cast(total, pl.BF16, mode="rint"), [row * TP_SIZE + tp_rank, 0], ffn_owned)

    # Record idle-rank completion and write one dead counter slot after release to order the next layer's reset.
    round_counts = pl.create_tensor([3], dtype=pl.INT32)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="fdm_round_counts", deps=[released],
               allow_early_resolve=False):
        pl.write(round_counts, [0], pl.const(0, pl.INT32))
        pl.write(recv_meta, [FDM_SEND_DONE_ROW, FDM_SEND_DONE_COL], pl.const(0, pl.INT32))
    return ffn_owned, round_counts


# Select the Decode MoE path before tracing so non-fused graphs never trace the mixed kernel.
decode_moe_sublayer = _fused_moe_sublayer if FUSED_MOE else moe_sublayer


# Single-layer EP16 Golden validation and benchmark entry
E, L, K, I = EP_SIZE, N_LOCAL_EXPERTS, TOPK, MOE_INTER
T = min(64, C.DECODE_CAPACITY)
ID_WIDTH = TOPK if FUSED_MOE and TP_SIZE <= 2 else ROUTE_WIDTH
ROWS = args.rows if __name__ == "__main__" else 8
BATCH = ROWS * C.DP_SIZE
OWNED = ROWS // TP_SIZE
RECEIVED = BATCH * K // E
SOURCE_MASK = (1 << E) - 1
RECV = E * T * K
ALL_TWO_ROWS = int(ROWS == 2 * TP_SIZE)

# host preflight thresholds
_HOST_MIN_RAM_BYTES = 48 << 30
_HOST_MIN_SHM_BYTES = 24 << 30
_CHIP_MIN_FREE_HBM_MIB = 4096


@pl.jit(auto_scope=False)
def l2_decode_moe(
    source: pl.Tensor[[T, D], pl.BF16],
    norm: pl.Tensor[[D], pl.BF16],
    gate_w: pl.Tensor[[N_EXPERTS, D], pl.FP32],
    bias: pl.Tensor[[N_EXPERTS], pl.FP32],
    w1: pl.Tensor[[L, C.ROUTED_UP_K, C.ROUTED_UP_N], pl.INT8, C.ROUTED_LAYOUT],
    w2: pl.Tensor[[L, C.ROUTED_DOWN_K, C.ROUTED_DOWN_N], pl.INT8, C.ROUTED_LAYOUT],
    w3: pl.Tensor[[L, C.ROUTED_UP_K, C.ROUTED_UP_N], pl.INT8, C.ROUTED_LAYOUT],
    s1: pl.Tensor[[L, I], pl.FP32],
    s2: pl.Tensor[[L, D], pl.FP32],
    s3: pl.Tensor[[L, I], pl.FP32],
    shared13: pl.Tensor[[1, D, 2 * I], pl.INT8, pl.NZ],
    shared2: pl.Tensor[[1, I, D], pl.INT8, pl.NZ],
    ss1: pl.Tensor[[1, I], pl.FP32],
    ss2: pl.Tensor[[1, D], pl.FP32],
    ss3: pl.Tensor[[1, I], pl.FP32],
    recv_meta: pld.DistributedTensor[[META_ROWS, META_COLS], pl.INT32],
    payload: pld.DistributedTensor[[RECV, D], pl.INT8],
    aux: pld.DistributedTensor[[RECV, AUX_WIDTH], pl.FP32],
    arrived: pld.DistributedTensor[[E, SIGNAL_PAD], pl.INT32],
    data_ready: pld.DistributedTensor[[E, L, SIGNAL_PAD], pl.INT32],
    routed: pld.DistributedTensor[[T * K, D], pl.BF16],
    combined: pld.DistributedTensor[[E, L, SIGNAL_PAD], pl.INT32],
    rank: pl.Scalar[pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
    rounds: pl.Scalar[pl.INT32],
    ids: pl.Out[pl.Tensor[[T, ID_WIDTH], pl.INT32]],
    output: pl.Out[pl.Tensor[[T, D], pl.BF16]],
):
    """Run Decode MoE sublayer for `rounds` consecutive dispatches and clear EP arrival signals."""
    # source is already mHC-collapsed; mHC tensors are unused with hc_precomputed=True.
    hidden = pl.create_tensor([T, HC_MULT, D], dtype=pl.FP32)
    pre = pl.create_tensor([T, HC_MULT], dtype=pl.FP32)
    fn = pl.create_tensor([MIX_HC, HC_DIM], dtype=pl.FP32)
    beta = pl.create_tensor([3], dtype=pl.FP32)
    base = pl.create_tensor([MIX_HC], dtype=pl.FP32)
    post = pl.create_tensor([T, HC_MULT], dtype=pl.FP32)
    residual = pl.create_tensor([T, HC_MULT, HC_MULT], dtype=pl.FP32)
    normed = pl.create_tensor([T, D], dtype=pl.BF16)
    weights = pl.create_tensor([T, ROUTE_WIDTH], dtype=pl.FP32)
    codes = pl.create_tensor([T, D], dtype=pl.INT8)
    scales = pl.create_tensor([1, T], dtype=pl.FP32)
    reuse_deps = pl.array.create(1, pl.TASK_ID)
    next_deps = pl.array.create(1, pl.TASK_ID)
    up: pl.Tensor[[D, 2 * I], pl.INT8, pl.NZ] = shared13[0]
    down: pl.Tensor[[I, D], pl.INT8, pl.NZ] = shared2[0]
    for step in pl.range(rounds):
        decode_moe_sublayer(
            hidden, pre, fn, beta, base, norm, gate_w, bias,
            w1, s1, w2, s2, w3, s3, up, ss1, down, ss2, ss3,
            recv_meta, payload, aux, arrived, data_ready, routed, combined,
            source, output, pre, post, residual, normed, ids, weights,
            num_tokens, rank, rank % TP_SIZE, pl.cast(step + 1, pl.INT32), reuse_deps, next_deps,
            False, True, T, codes, scales, pl.const(SOURCE_MASK, pl.INDEX), False, False,
            all_two_rows=pl.const(ALL_TWO_ROWS, pl.INDEX), local_experts=L, top_k=K,
        )
        reuse_deps[0] = next_deps[0]
    clear_moe_signals(output, arrived, data_ready, combined, (0, 0), False)
    return ids, output


@pl.jit.host
def l3_decode_moe(
    source: pl.Array[E, pl.Tensor[[T, D], pl.BF16]],
    norm: pl.Array[E, pl.Tensor[[D], pl.BF16]],
    gate_w: pl.Array[E, pl.Tensor[[N_EXPERTS, D], pl.FP32]],
    bias: pl.Array[E, pl.Tensor[[N_EXPERTS], pl.FP32]],
    # Routed weights upload as [K, N] when NZ-packed and [N, K] otherwise.
    w1: pl.Array[E, pl.Tensor[[L, C.ROUTED_UP_K, C.ROUTED_UP_N], pl.INT8]],
    w2: pl.Array[E, pl.Tensor[[L, C.ROUTED_DOWN_K, C.ROUTED_DOWN_N], pl.INT8]],
    w3: pl.Array[E, pl.Tensor[[L, C.ROUTED_UP_K, C.ROUTED_UP_N], pl.INT8]],
    s1: pl.Array[E, pl.Tensor[[L, I], pl.FP32]],
    s2: pl.Array[E, pl.Tensor[[L, D], pl.FP32]],
    s3: pl.Array[E, pl.Tensor[[L, I], pl.FP32]],
    shared13: pl.Array[E, pl.Tensor[[1, D, 2 * I], pl.INT8, pl.NZ]],
    shared2: pl.Array[E, pl.Tensor[[1, I, D], pl.INT8, pl.NZ]],
    ss1: pl.Array[E, pl.Tensor[[1, I], pl.FP32]],
    ss2: pl.Array[E, pl.Tensor[[1, D], pl.FP32]],
    ss3: pl.Array[E, pl.Tensor[[1, I], pl.FP32]],
    ids: pl.Out[pl.Tensor[[E, T, ID_WIDTH], pl.INT32]],
    output: pl.Out[pl.Tensor[[E, T, D], pl.BF16]],
    num_tokens: pl.Scalar[pl.INT32],
    rounds: pl.Scalar[pl.INT32],
):
    """Allocate EP16 symmetric windows and dispatch l2_decode_moe across 16 devices."""
    meta_buf = pld.alloc_window_buffer([META_ROWS, META_COLS], dtype=pl.INT32)
    payload_buf = pld.alloc_window_buffer([RECV, D], dtype=pl.INT8)
    aux_buf = pld.alloc_window_buffer([RECV, AUX_WIDTH], dtype=pl.FP32)
    arrived_buf = pld.alloc_window_buffer([E, SIGNAL_PAD], dtype=pl.INT32)
    data_buf = pld.alloc_window_buffer([E, L, SIGNAL_PAD], dtype=pl.INT32)
    routed_buf = pld.alloc_window_buffer([T * K, D], dtype=pl.BF16)
    combined_buf = pld.alloc_window_buffer([E, L, SIGNAL_PAD], dtype=pl.INT32)
    for rank in pl.range(pld.world_size()):
        recv_meta = pld.window(meta_buf, [META_ROWS, META_COLS], dtype=pl.INT32)
        payload = pld.window(payload_buf, [RECV, D], dtype=pl.INT8)
        aux = pld.window(aux_buf, [RECV, AUX_WIDTH], dtype=pl.FP32)
        arrived = pld.window(arrived_buf, [E, SIGNAL_PAD], dtype=pl.INT32)
        data_ready = pld.window(data_buf, [E, L, SIGNAL_PAD], dtype=pl.INT32)
        routed = pld.window(routed_buf, [T * K, D], dtype=pl.BF16)
        combined = pld.window(combined_buf, [E, L, SIGNAL_PAD], dtype=pl.INT32)
        l2_decode_moe(
            source[rank], norm[rank], gate_w[rank], bias[rank],
            w1[rank], w2[rank], w3[rank], s1[rank], s2[rank], s3[rank],
            shared13[rank], shared2[rank], ss1[rank], ss2[rank], ss3[rank],
            recv_meta, payload, aux, arrived, data_ready, routed, combined, rank, num_tokens, rounds,
            ids[rank], output[rank], device=rank,
        )
    return ids, output


def comparisons():
    """Return exact top-k ID and BF16 owned-row comparators."""
    import torch
    from golden import ratio_allclose

    close = ratio_allclose(atol=0.003, rtol=0.03, max_error_ratio=0.005)

    def compare_ids(actual, expected, **kwargs):
        return torch.equal(actual[:, :OWNED, :K], expected[:, :OWNED, :K]), f"all {E * OWNED * K} routed expert IDs"

    def compare_owned(actual, expected, **kwargs):
        # Each TP rank owns only its interleaved rows. Other rows are undefined.
        for rank in range(EP_SIZE):
            rows = slice(rank % TP_SIZE, ROWS, TP_SIZE)
            ok, detail = close(actual[rank, rows], expected[rank, rows], **kwargs)
            if not ok:
                return False, f"rank {rank}: {detail}"
        return True, f"{BATCH} owned FFN outputs"

    return {"ids": compare_ids, "output": compare_owned}


def wait_for_host():
    """Wait until all 16 physical A3 devices are healthy, idle, and have enough host/HBM headroom."""
    driver = Path("/usr/local/Ascend/driver/lib64/driver/libascend_hal.so")
    hal = ctypes.CDLL(str(driver) if driver.exists() else "libascend_hal.so")
    for rank in range(E):
        physical = ctypes.c_uint32(0xffffffff)
        if hal.drvDeviceGetPhyIdByIndex(rank, ctypes.byref(physical)) or physical.value != rank:
            raise RuntimeError(f"Expected physical device {rank} at logical index {rank}")
    available = int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1]) * 1024
    if available < _HOST_MIN_RAM_BYTES:
        raise RuntimeError("EP16 Golden requires 48 GiB of free host memory including headroom")
    if shutil.disk_usage("/dev/shm").free < _HOST_MIN_SHM_BYTES:
        raise RuntimeError("EP16 resident weights need 24 GiB of free shared memory including headroom")
    previous = None
    while True:
        report = subprocess.check_output(["npu-smi", "info"], text=True, timeout=15)
        cards, _, processes = report.partition("Process id")
        free = set(re.findall(r"No running processes found in NPU (\d+)", processes))
        healthy = re.findall(r"\|\s*(\d+)\s+Ascend910\s*\|\s*OK\s*\|[^\n]+\n"
                             r"\|\s*([01])\s+(\d+)\s*\|[^|]+\|\s*0\s+[^|]*?(\d+)\s*/\s*(\d+)\s*\|", cards)
        if not healthy and "Ascend910" not in cards:
            raise RuntimeError(f"Unable to parse Ascend910 chips from `npu-smi info` output:\n{report}")
        ready = {int(dev) for card, chip, dev, used, total in healthy
                 if card in free and int(dev) == 2 * int(card) + int(chip) and int(total) - int(used) >= _CHIP_MIN_FREE_HBM_MIB}
        missing = sorted(set(range(E)) - ready)
        if not missing:
            print(report, flush=True)
            return
        if missing != previous:
            print(report, flush=True)
            print("Waiting for healthy idle physical IDs:", missing, flush=True)
            previous = missing
        time.sleep(5)


def fixture(expected, repeat_experts=False, wait=False):
    """Build deterministic W8A8 inputs, balanced top-k routing, and the CPU reference closure."""
    import torch
    from expert_routed import golden_expert_routed
    from expert_shared import golden_expert_shared
    from gate import golden_gate_reference
    from gemm import golden_activation_int8
    from quant import pack_projection_int8_nz, pack_shared_gate_up
    from rmsnorm import golden_rms_norm_tiled

    rng = torch.Generator().manual_seed(1210)
    source = torch.randint(0, 2, (C.DP_SIZE, T, D), generator=rng).bfloat16() * 2 - 1
    # Use 0 when multiple tokens share an expert so cross-token gate terms do not cancel.
    source[:, :ROWS, :BATCH] = 0 if (repeat_experts or BATCH * TOPK > N_EXPERTS) else -1
    if repeat_experts:
        source[:, :ROWS, BATCH::2] *= torch.linspace(0.5, 1.5, ROWS).bfloat16()[:, None]
    gate = torch.zeros(N_EXPERTS, D)
    # Assign six distinct destinations per token with non-tied descending scores.
    for token in range(BATCH):
        source[token // ROWS, token % ROWS, token] = 1
        for k in range(TOPK):
            route = token * TOPK + k
            slot = (route // EP_SIZE) % N_LOCAL_EXPERTS
            if repeat_experts:
                slot = N_LOCAL_EXPERTS - 1 - (slot // 2)
            expert = (route % EP_SIZE) * N_LOCAL_EXPERTS + slot
            gate[expert, token] = 4.0 - k * 0.5

    def bank(rows, cols):
        return torch.randint(-2, 3, (rows, cols), dtype=torch.int8, generator=rng)

    def expert_bank(rows, cols):
        # Overlapping host views give each expert distinct weights before NZ packing.
        sequence = bank(rows + N_EXPERTS - 1, cols)
        return sequence.unfold(0, rows, 1).transpose(1, 2).unflatten(0, (EP_SIZE, N_LOCAL_EXPERTS))

    factor = torch.exp2(torch.randint(-1, 2, (EP_SIZE, N_LOCAL_EXPERTS, D), generator=rng).float())
    shared1, shared3, shared2 = bank(D, MOE_INTER), bank(D, MOE_INTER), bank(MOE_INTER, D)
    data = dict(
        source=source.repeat_interleave(TP_SIZE, 0), norm=torch.ones(EP_SIZE, D, dtype=torch.bfloat16),
        gate_w=gate.expand(EP_SIZE, -1, -1), bias=torch.zeros(EP_SIZE, N_EXPERTS),
        w1=expert_bank(MOE_INTER, D), w2=expert_bank(D, MOE_INTER), w3=expert_bank(MOE_INTER, D),
        s1=torch.full((EP_SIZE, N_LOCAL_EXPERTS, MOE_INTER), 1 / 128),
        s2=factor / 64, s3=torch.full((EP_SIZE, N_LOCAL_EXPERTS, MOE_INTER), 1 / 128),
        shared13=pack_shared_gate_up(shared1.t(), shared3.t()).expand(EP_SIZE, 1, -1, -1, -1, -1),
        shared2=pack_projection_int8_nz(shared2).expand(EP_SIZE, 1, -1, -1, -1, -1),
        ss1=torch.full((EP_SIZE, 1, MOE_INTER), 1 / 128), ss2=torch.full((EP_SIZE, 1, D), 1 / 64),
        ss3=torch.full((EP_SIZE, 1, MOE_INTER), 1 / 128),
    )

    if repeat_experts:
        data["s3"] *= 2
        data["ss3"] *= 2

    if C.ROUTED_WEIGHT_DTYPE == "I4":
        # Exact half-way SwiGLU canary on token 0's top-0 routed expert: BF16 [15.25, 7.625, 0, ...]
        # -> INT8 [127, 64, 0, ...] with Down W4 cols [1, -2, ...], shifting all D cols by 0.48 if 63.
        source[0, 0].zero_()
        source[0, 0, 0] = 1
        n0 = float(golden_rms_norm_tiled(source[0, 0:1], data["norm"][0])[0, 0])
        slot0 = N_LOCAL_EXPERTS - 1 if repeat_experts else 0
        for k in range(TOPK):
            slot = (k // EP_SIZE) % N_LOCAL_EXPERTS
            if repeat_experts:
                slot = N_LOCAL_EXPERTS - 1 - (slot // 2)
            gate[(k % EP_SIZE) * N_LOCAL_EXPERTS + slot, 0] = (4.0 if k == 0 else (3.9883 - k * 0.5)) / n0
        data["source"] = source.repeat_interleave(TP_SIZE, 0)
        data["gate_w"] = gate.expand(EP_SIZE, -1, -1)
        data["w1"][0, slot0, :2, 0] = 7
        data["w1"][0, slot0, 2:, 0] = 0
        data["s1"][0, slot0, :2] = 1.0
        data["w3"][0, slot0, 0, 0] = 2
        data["w3"][0, slot0, 1, 0] = 1
        data["w3"][0, slot0, 2:, 0] = 0
        data["s3"][0, slot0, :2] = 2.53125 / n0
        data["w2"][0, slot0, :, 0] = 1
        data["w2"][0, slot0, :, 1] = -2
        data["s2"][0, slot0].fill_(2.0)
        shared1[0, 0] = 2
        shared3[0, 0] = 2
        shared2[0, 0] = 2
        data["shared13"] = pack_shared_gate_up(shared1.t(), shared3.t()).expand(EP_SIZE, 1, -1, -1, -1, -1)
        data["shared2"] = pack_projection_int8_nz(shared2).expand(EP_SIZE, 1, -1, -1, -1, -1)

    def golden(tensors):
        """Compute CPU reference RMSNorm, gate, and shared/routed W8A8 FFN."""
        x = tensors["source"][::TP_SIZE, :ROWS].reshape(BATCH, D)
        norm = golden_rms_norm_tiled(x, tensors["norm"][0])
        weights, ids = golden_gate_reference(norm.float(), tensors["gate_w"][0], tensors["bias"][0])
        destinations = ids.long() // N_LOCAL_EXPERTS
        if torch.bincount(destinations.flatten(), minlength=EP_SIZE).tolist() != [RECEIVED] * EP_SIZE:
            raise ValueError("Unbalanced reference dispatch")
        codes = golden_activation_int8(norm)
        scales = norm.float().abs().amax(-1, keepdim=True) / 127
        shared = golden_expert_shared(
            codes, scales, shared1, tensors["ss1"][0], shared3, tensors["ss3"][0], shared2, tensors["ss2"][0],
        )
        acc = shared.float()
        for token in range(BATCH):
            for k in range(TOPK):
                owner, slot = divmod(int(ids[token, k]), N_LOCAL_EXPERTS)
                routed = golden_expert_routed(
                    codes[token : token + 1], scales[token : token + 1], weights[token, k : k + 1],
                    tensors["w1"][owner, slot], tensors["s1"][owner, slot : slot + 1],
                    tensors["w3"][owner, slot], tensors["s3"][owner, slot : slot + 1],
                    tensors["w2"][owner, slot], tensors["s2"][owner, slot : slot + 1],
                )
                if not routed.any() or not shared[token].any():
                    raise ValueError("Degenerate expert output")
                acc[token] += routed[0].float()
        tensors["ids"].zero_()
        for token in range(BATCH):
            group, row = divmod(token, ROWS)
            rank = group * TP_SIZE + row % TP_SIZE
            tensors["ids"][rank, row // TP_SIZE, :K] = ids[token]
            tensors["output"][rank, row] = acc[token].bfloat16()
        expected.update(ids=tensors["ids"], output=tensors["output"])
        if wait:
            wait_for_host()

    return data, golden


def pack_routed(weight):
    """Pack [E, L, N, K] routed weights into Ascend INT8 NZ [E, L, K, N] buffers."""
    from quant import pack_projection_int8_nz

    ranks, experts, n, k = weight.shape
    packed = weight.new_empty(ranks, experts, k, n).share_memory_()
    for rank in range(ranks):
        for expert in range(experts):
            packed[rank, expert] = pack_projection_int8_nz(weight[rank, expert].t()).view(k, n)
    return packed


def pack_routed_i4(weight):
    """Pack [E, L, N, K] signed INT4 weights into L0B Zn fractals + trailing FP32 bias."""
    from quant import pack_projection_int4_zn

    ranks, experts, n, k = weight.shape
    rows = (n // 16) * (k // 64) * 2 + (n // 64)
    packed = weight.new_empty(ranks, experts, rows, 256).share_memory_()
    for rank in range(ranks):
        for expert in range(experts):
            packed[rank, expert] = pack_projection_int4_zn(weight[rank, expert])
    return packed


def build_specs(data, rounds=2):
    """Build Golden TensorSpecs and ScalarSpecs for l3_decode_moe."""
    import torch
    from golden import ScalarSpec, TensorSpec

    def resident(name, shape, dtype=torch.float32):
        return TensorSpec(name, shape, dtype, init_value=data.get(name), resident="stacked")

    def routed(name, k, n):
        if C.ROUTED_WEIGHT_DTYPE == "I4":
            return TensorSpec(
                name, [E, L, n, k], torch.int8, init_value=data.get(name), resident="stacked",
                pack_for_upload=lambda tensors: pack_routed_i4(tensors[name]),
                upload_shape=[E, L, (n // 16) * (k // 64) * 2 + (n // 64), 256],
            )
        if C.PACKED_ROUTED_WEIGHTS:
            return TensorSpec(
                name, [E, L, n, k], torch.int8, init_value=data.get(name), resident="stacked",
                pack_for_upload=lambda tensors: pack_routed(tensors[name]), upload_shape=[E, L, k, n],
            )
        return TensorSpec(name, [E, L, n, k], torch.int8, init_value=data.get(name), resident="stacked")

    return [
        resident("source", [E, T, D], torch.bfloat16),
        resident("norm", [E, D], torch.bfloat16),
        resident("gate_w", [E, N_EXPERTS, D]),
        resident("bias", [E, N_EXPERTS]),
        routed("w1", D, I), routed("w2", I, D), routed("w3", D, I),
        resident("s1", [E, L, I]), resident("s2", [E, L, D]), resident("s3", [E, L, I]),
        # Each rank owns a complete NZ descriptor, including its singleton batch axis.
        resident("shared13", [E, 1, 2 * I // 32, D // 16, 16, 32], torch.int8),
        resident("shared2", [E, 1, D // 32, I // 16, 16, 32], torch.int8),
        resident("ss1", [E, 1, I]), resident("ss2", [E, 1, D]), resident("ss3", [E, 1, I]),
        TensorSpec("ids", [E, T, ID_WIDTH], torch.int32),
        TensorSpec("output", [E, T, D], torch.bfloat16),
        ScalarSpec("num_tokens", torch.int32, ROWS, compile_runtime=True),
        ScalarSpec("rounds", torch.int32, rounds, compile_runtime=True),
    ]


def max_rank_samples(bench):
    """Return per-round max-rank effective_us samples after validating all 16 ranks."""
    if bench is None or bench.fallback_flattened:
        raise ValueError("Missing grouped MoE measurements")
    ranks = bench.per_rank("effective")
    if len(ranks) != E or any(len(row) != bench.rounds or any(not math.isfinite(t) or t <= 0 for t in row)
                              for row in ranks.values()):
        raise ValueError("Missing or invalid EP16 effective_us samples")
    return bench.per_round("effective")


@pl.jit(auto_scope=False)
def _validate_gate(
    source: pl.Tensor[[ROWS, D], pl.BF16],
    norm: pl.Tensor[[D], pl.BF16],
    gate_w: pl.Tensor[[N_EXPERTS, D], pl.FP32],
    bias: pl.Tensor[[N_EXPERTS], pl.FP32],
    gate_x: pl.Out[pl.Tensor[[FDM_GATE_CAP, D], pl.FP32]],
    ids: pl.Out[pl.Tensor[[FDM_GATE_CAP, TOPK], pl.INT32]],
    weights: pl.Out[pl.Tensor[[FDM_GATE_CAP, TOPK], pl.FP32]],
):
    normalized = pl.create_tensor([ROWS, D], dtype=pl.BF16)
    _prepare_fdm_gate(source, norm, normalized, gate_x, ROWS, 0)
    gate_from_fp32(gate_x, gate_w, bias, ROWS, ids, weights, FDM_GATE_CAP,
                   decode=True, n_experts=N_EXPERTS, top_k=TOPK)
    return gate_x, ids, weights


def validate_local_gate(device):
    """Check the TP1 fused path up to the EP dispatch boundary."""
    import torch
    from gate import golden_gate_reference
    from golden import TensorSpec, run
    from rmsnorm import golden_rms_norm_tiled

    # Vary the RMS independently of the one-hot features used for routing.
    background = (torch.arange(ROWS) % 8 + 3) / 8
    source = background[:, None].expand(ROWS, D).to(torch.bfloat16).contiguous()
    source[:, :ROWS] = torch.eye(ROWS)
    norm = torch.tensor([0.5, 1.5], dtype=torch.bfloat16).repeat(D // 2)
    gate = torch.zeros(N_EXPERTS, D)
    for row in range(ROWS):
        gate[(row * TOPK + torch.arange(TOPK)) % N_EXPERTS, row] = torch.arange(TOPK, 0, -1).float()
    bias = torch.zeros(N_EXPERTS)

    def reference(tensors):
        rounded = golden_rms_norm_tiled(source, norm)
        tensors["gate_x"].zero_()[:ROWS].copy_(rounded)
        weights, ids = golden_gate_reference(rounded, gate, bias)
        tensors["ids"].zero_()[:ROWS].copy_(ids)
        tensors["weights"].zero_()[:ROWS].copy_(weights)

    result = run(fn=_validate_gate, specs=[
        TensorSpec("source", [ROWS, D], torch.bfloat16, init_value=source),
        TensorSpec("norm", [D], torch.bfloat16, init_value=norm),
        TensorSpec("gate_w", [N_EXPERTS, D], torch.float32, init_value=gate),
        TensorSpec("bias", [N_EXPERTS], torch.float32, init_value=bias),
        TensorSpec("gate_x", [FDM_GATE_CAP, D], torch.float32),
        TensorSpec("ids", [FDM_GATE_CAP, TOPK], torch.int32),
        TensorSpec("weights", [FDM_GATE_CAP, TOPK], torch.float32),
    ], golden_fn=reference, config=dict(backend_type="a2a3", execution_mode=False, device_id=device),
        rtol=0.001, atol=0.0001)
    if not result.passed:
        raise RuntimeError(result.error or "Decode MoE routing failed")


if __name__ == "__main__":
    from pypto.ir import DistributedCompiledProgram, DistributedConfig
    from golden import run, validate_golden
    from golden.runner import _bench_enabled

    if single:
        validate_local_gate(devices[0])
        raise SystemExit(0)

    if C.FUSED_MOE:
        validate_fused_rows(ROWS, tp=TP_SIZE)
        # Verify the 64/65 owned-row boundary on TP1 before dispatching.
        validate_fused_rows(64, tp=1)
        try:
            validate_fused_rows(65, tp=1)
        except ValueError:
            pass
        else:
            raise AssertionError("validate_fused_rows must reject 65 owned rows on TP1")

    compile_only = args.compile_only or args.prepare
    benchmark = not compile_only and _bench_enabled()
    # Run 2 consecutive dispatches reusing the same window in validation/CI; keep 1 round for timing.
    rounds = 1 if benchmark else 2
    if not compile_only and args.wait:
        wait_for_host()
    expected = {}
    data, golden = ({}, None) if compile_only else fixture(expected, args.repeat_experts, args.wait)
    compare = comparisons()
    dist = DistributedConfig(device_ids=devices, num_sub_workers=0)
    result = run(
        fn=l3_decode_moe,
        specs=build_specs(data, rounds=rounds),
        golden_fn=golden,
        compare_fn=compare,
        compile_only=compile_only,
        runtime_dir=args.runtime_dir,
        return_tensors=benchmark,
        config=dict(backend_type=args.platform, execution_mode=False, distributed_config=dist),
    )
    if not result.passed:
        raise RuntimeError(result.error or "MoE validation failed")
    if args.prepare:
        from pypto.runtime.distributed_runner import _assemble_chip_callables

        _assemble_chip_callables(DistributedCompiledProgram.from_dir(result.work_dir))
        print("BINARY READY", result.work_dir)
    elif compile_only:
        print("GRAPH READY", result.work_dir)
    elif benchmark:
        # Golden checks warmup[0]. Validate once more after communication window reuse.
        validate_golden({name: result.tensors[name] for name in expected}, expected, compare_fn=compare)
        samples = max_rank_samples(result.bench)
        fastest = min(statistics.median(row) for row in result.bench.per_rank("effective").values())
        print(
            f"MOE 1L | tp={TP_SIZE} dp={C.DP_SIZE} rows={ROWS} owned={OWNED} batch={BATCH} "
            f"cap={C.DECODE_CAPACITY} fused={int(args.fused)} | "
            f"max rank P50={statistics.median(samples):.3f} us | fastest rank median={fastest:.3f} us"
        )
        print("Per-round max rank effective_us", samples)
