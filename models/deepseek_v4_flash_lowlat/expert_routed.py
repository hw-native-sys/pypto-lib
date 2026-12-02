# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Routed and persistent expert execution and validation."""

import pypto.language as pl


if __package__:
    from .fp32_numerics import rne_exp_signed
else:
    from fp32_numerics import rne_exp_signed

if __package__:
    from .config import FLASH as M, INT8_SCALE_MAX, INT8_AMAX_EPS
else:
    from config import FLASH as M, INT8_SCALE_MAX, INT8_AMAX_EPS
if __package__:
    from .decode_shapes import DECODE_BATCH, DECODE_SEQ, TP
else:
    from decode_shapes import DECODE_BATCH, DECODE_SEQ, TP


# model config
B = DECODE_BATCH
S = DECODE_SEQ
T = B * S
D = M.hidden_size
TOPK = M.num_experts_per_tok
MOE_INTER = M.moe_intermediate_size // TP  # this rank's slice of the intermediate dim
SWIGLU_LIMIT = M.swiglu_limit
N_EXPERTS = M.n_routed_experts

# Grouped-route layout: one padded row tile per active expert. A step routes
# T * TOPK pairs, so no more than that many experts can be active at once.
RECV_TILE = 16
N_SLOTS = min(N_EXPERTS, T * TOPK)
RECV_MAX = RECV_TILE
IDX_PAD = 8  # INT32 tile width: a vector fill needs a 32-byte row

# The shared expert is just another expert: every rank sees the same tokens, it
# runs the same INT8 SwiGLU FFN over the same intermediate slice, and its output
# is summed into the same TP partial. So it becomes expert ``SHARED_EID`` of an
# extended weight bank, routed to one extra slot past the routing table's last
# with every row weighted 1.0 -- and a separate shared-expert task chain
# disappears. Routing can fill at most ``T * TOPK`` slots, so ``SH_SLOT`` is
# never claimed by a routed expert.
SHARED_EID = N_EXPERTS
N_BANK = N_EXPERTS + 1
SH_SLOT = N_SLOTS
N_SLOTS_B = N_SLOTS + 1
# The shared slot carries every active token in ONE row tile.
assert T <= RECV_MAX, f"the shared-expert slot holds all {T} tokens in one tile of {RECV_MAX} rows"

# tiling
K_TILE = 512
INTER_K = min(512, MOE_INTER // 2)  # >= 2 K steps: a single-trip accumulate loop breaks L0C reuse
# Four cube blocks per submit, not two: 62 blocks over 24 AIC cores packed
# raggedly (min 2 / max 3 per core). Blocks are free -- one spmd submits once.
MM_INTER_TILE = min(256, max(64, MOE_INTER // 4))
MM_GATE_INNER = 1
ACT_INTER_TILE = min(128, MOE_INTER // 2)
ACT_GATE_INNER = 1
D_OUT_TILE = 256
# h_tile_i8 store innermost = QUANT_TILE bytes (int8); 512 hits the a2a3 L2 cache
# line (perf_hint PH001 flagged the prior 256B store as sub-line).
QUANT_TILE = min(512, MOE_INTER)
D_OUT_TILE_ACT = 512
W2_INNER = 4
W2_ACT_INNER = 8

# One submit covers SLOT_GROUP expert slots for the two cheap stages only: the AICPU
# pays per submit, not per block, but a grouped task is also a barrier over its
# whole group, so the two heavy matmuls keep one submit per active slot and only
# the quantize / dequantize epilogues are fanned out of a shared submit. Each
# grouped block re-reads its own row count and runs a 0-or-1-trip loop around its
# body, which is the empty-slot skip the per-slot loop used to do on the AICPU.
SLOT_GROUP = max(g for g in (12, 8, 6, 4, 3, 2, 1) if N_SLOTS % g == 0)


@pl.jit.inline(auto_scope=False)
def expert_routed(
    recv_x: pl.Tensor[[N_SLOTS, RECV_MAX, D], pl.INT8],
    recv_scale_dq: pl.Tensor[[N_SLOTS, RECV_MAX], pl.FP32],
    recv_weights: pl.Tensor[[N_SLOTS, RECV_MAX], pl.FP32],
    recv_expert_count: pl.Tensor[[N_SLOTS, IDX_PAD], pl.INT32],
    slot_expert: pl.Tensor[[N_SLOTS, IDX_PAD], pl.INT32],
    routed_w1: pl.Tensor[[N_EXPERTS, MOE_INTER, D], pl.INT8],
    routed_w1_scale: pl.Tensor[[N_EXPERTS, MOE_INTER], pl.FP32],
    routed_w3: pl.Tensor[[N_EXPERTS, MOE_INTER, D], pl.INT8],
    routed_w3_scale: pl.Tensor[[N_EXPERTS, MOE_INTER], pl.FP32],
    routed_w2: pl.Tensor[[N_EXPERTS, D, MOE_INTER], pl.INT8],
    routed_w2_scale: pl.Tensor[[N_EXPERTS, D], pl.FP32],
    recv_y: pl.Tensor[[N_SLOTS, RECV_MAX, D], pl.BF16],
):
    recv_y_flat = pl.reshape(recv_y, [N_SLOTS * RECV_MAX, D])
    recv_x_flat = pl.reshape(recv_x, [N_SLOTS * RECV_MAX, D])

    with pl.scope():
        # Keep only the requantized SwiGLU result across the W1/W3 and W2 phases.
        # The full INT32 gate/up tensors would occupy 512 MiB at EP8; h_i8 and its
        # per-row dequant scale occupy about 64 MiB instead.
        h_i8 = pl.create_tensor([N_SLOTS * RECV_MAX, MOE_INTER], dtype=pl.INT8)
        h_scale_dq = pl.create_tensor([N_SLOTS * RECV_MAX, 1], dtype=pl.FP32, manual_dep=True)
        # Slot-major so a grouped quantize block can address its own rows.
        # manual_dep: the pool's only real edge is gate_up -> h_q, restated below
        # per slot group, so the scheduler skips creator retention and the
        # tensormap overlap walk over a 768-row tensor.
        # Split variant: the cube task writes INT32 gate/up here so it stays
        # AIC-only instead of reserving its two paired AIV cores for the whole
        # matmul. 1.5 MiB at the decode shape; scales with N_SLOTS*RECV_MAX.
        gate_i32 = pl.create_tensor([N_SLOTS * RECV_MAX, MOE_INTER], dtype=pl.INT32, manual_dep=True)
        up_i32 = pl.create_tensor([N_SLOTS * RECV_MAX, MOE_INTER], dtype=pl.INT32, manual_dep=True)
        h_fp32 = pl.create_tensor([N_SLOTS * RECV_MAX, MOE_INTER], dtype=pl.FP32, manual_dep=True)
        gate_up_tids = pl.array.create(N_SLOTS, pl.TASK_ID)

        for local_i in pl.parallel(N_SLOTS):
            flat_base = local_i * RECV_MAX
            expert_i = pl.cast(pl.read(slot_expert, [local_i, 0]), pl.INDEX)

            n_rows = pl.read(recv_expert_count, [local_i, 0])
            n_tiles = (n_rows + RECV_TILE - 1) // RECV_TILE

            for t in pl.parallel(n_tiles):
                t0 = t * RECV_TILE
                flat_t0 = flat_base + t0
                valid_rows = pl.min(RECV_TILE, n_rows - t0)

                # Cube only: gate and up share the x tile and the K loop, so one
                # spmd covers both. The SwiGLU epilogue is a separate AIV task, so
                # this one never reserves the paired vector cores.
                with pl.spmd(MOE_INTER // MM_INTER_TILE, name_hint="exp_gate_up_mm") as gate_up_tid:
                    nb_idx = pl.tile.get_block_idx()
                    n0 = nb_idx * MM_INTER_TILE

                    gate_acc = pl.create_tensor([1, RECV_TILE, MM_INTER_TILE], dtype=pl.INT32)
                    for k0 in pl.pipeline(0, D, K_TILE, stage=2):
                        x_k = recv_x_flat[flat_t0 : flat_t0 + RECV_TILE, k0 : k0 + K_TILE]
                        w1_k = routed_w1[
                            expert_i : expert_i + 1,
                            n0 : n0 + MM_INTER_TILE,
                            k0 : k0 + K_TILE,
                        ]
                        if k0 == 0:
                            gate_acc = pl.matmul(x_k, w1_k, b_trans=True, out_dtype=pl.INT32)
                        else:
                            gate_acc = pl.matmul_acc(gate_acc, x_k, w1_k, b_trans=True)

                    up_acc = pl.create_tensor([1, RECV_TILE, MM_INTER_TILE], dtype=pl.INT32)
                    for uk0 in pl.pipeline(0, D, K_TILE, stage=2):
                        x_u = recv_x_flat[flat_t0 : flat_t0 + RECV_TILE, uk0 : uk0 + K_TILE]
                        w3_k = routed_w3[
                            expert_i : expert_i + 1,
                            n0 : n0 + MM_INTER_TILE,
                            uk0 : uk0 + K_TILE,
                        ]
                        if uk0 == 0:
                            up_acc = pl.matmul(x_u, w3_k, b_trans=True, out_dtype=pl.INT32)
                        else:
                            up_acc = pl.matmul_acc(up_acc, x_u, w3_k, b_trans=True)

                    gate_i32[flat_t0 : flat_t0 + RECV_TILE, n0 : n0 + MM_INTER_TILE] = pl.reshape(
                        gate_acc, [RECV_TILE, MM_INTER_TILE]
                    )
                    up_i32[flat_t0 : flat_t0 + RECV_TILE, n0 : n0 + MM_INTER_TILE] = pl.reshape(
                        up_acc, [RECV_TILE, MM_INTER_TILE]
                    )
                gate_up_tids[local_i] = gate_up_tid

        # AIV -> AIV with no other consumer: the SwiGLU epilogue and the
        # requantize are one task. `gated` stays in UB (RECV_TILE x MOE_INTER
        # requantize are one task, so the epilogue chain costs one submit, not two.
        for ga in pl.parallel(N_SLOTS // SLOT_GROUP):
            with pl.spmd(
                SLOT_GROUP,
                name_hint="exp_act_h_q",
                deps=[gate_up_tids[ga * SLOT_GROUP + s_] for s_ in range(SLOT_GROUP)],
            ):
                a_sub = pl.tile.get_block_idx()
                a_slot = ga * SLOT_GROUP + a_sub
                flat_a0 = a_slot * RECV_MAX
                a_expert = pl.cast(pl.read(slot_expert, [a_slot, 0]), pl.INDEX)
                a_rows = pl.read(recv_expert_count, [a_slot, 0])
                for _a in pl.range((a_rows + RECV_TILE - 1) // RECV_TILE):
                    a_valid = pl.min(RECV_TILE, a_rows)
                    a_scale = pl.reshape(recv_scale_dq[a_slot : a_slot + 1, 0:RECV_TILE], [RECV_TILE, 1])
                    eh_amax = pl.full([1, RECV_TILE], dtype=pl.FP32, value=INT8_AMAX_EPS)
                    for ag in pl.pipeline(MOE_INTER // ACT_INTER_TILE, stage=2):
                        a0 = ag * ACT_INTER_TILE
                        g_i32 = gate_i32[flat_a0 : flat_a0 + RECV_TILE, a0 : a0 + ACT_INTER_TILE]
                        u_i32 = up_i32[flat_a0 : flat_a0 + RECV_TILE, a0 : a0 + ACT_INTER_TILE]
                        w1_sc = routed_w1_scale[a_expert : a_expert + 1, a0 : a0 + ACT_INTER_TILE]
                        w3_sc = routed_w3_scale[a_expert : a_expert + 1, a0 : a0 + ACT_INTER_TILE]
                        g2 = pl.create_tensor([RECV_TILE, ACT_INTER_TILE], dtype=pl.FP32)
                        g2 = pl.cast(g_i32, target_type=pl.FP32, mode="none")
                        u2 = pl.cast(u_i32, target_type=pl.FP32, mode="none")
                        g2 = pl.col_expand_mul(pl.row_expand_mul(g2, a_scale), w1_sc)
                        u2 = pl.col_expand_mul(pl.row_expand_mul(u2, a_scale), w3_sc)
                        if SWIGLU_LIMIT > 0.0:
                            g2 = pl.minimum(g2, SWIGLU_LIMIT)
                            u2 = pl.maximum(pl.minimum(u2, SWIGLU_LIMIT), -SWIGLU_LIMIT)
                        sg_fix_exponential = rne_exp_signed(
                            g2, rows=RECV_TILE, cols=ACT_INTER_TILE,
                            safe_zero=False, negate=True,
                        )
                        sg_fix_denominator = pl.add(sg_fix_exponential, 1.0)
                        sg_fix_original = pl.recip(sg_fix_denominator)
                        sg_fix_bounded = pl.minimum(sg_fix_denominator, 4294967296.0)
                        sg_fix_estimate = sg_fix_original
                        sg_fix_product = sg_fix_estimate
                        sg_fix_error = sg_fix_estimate
                        sg_fix_a_split = pl.mul(sg_fix_estimate, 4097.0)
                        sg_fix_a_delta = pl.sub(sg_fix_a_split, sg_fix_estimate)
                        sg_fix_a_hi = pl.sub(sg_fix_a_split, sg_fix_a_delta)
                        sg_fix_a_lo = pl.sub(sg_fix_estimate, sg_fix_a_hi)
                        sg_fix_b_split = pl.mul(sg_fix_bounded, 4097.0)
                        sg_fix_b_delta = pl.sub(sg_fix_b_split, sg_fix_bounded)
                        sg_fix_b_hi = pl.sub(sg_fix_b_split, sg_fix_b_delta)
                        sg_fix_b_lo = pl.sub(sg_fix_bounded, sg_fix_b_hi)
                        sg_fix_product = pl.mul(sg_fix_estimate, sg_fix_bounded)
                        sg_fix_high_product = pl.mul(sg_fix_a_hi, sg_fix_b_hi)
                        sg_fix_error = pl.sub(sg_fix_high_product, sg_fix_product)
                        sg_fix_high_low = pl.mul(sg_fix_a_hi, sg_fix_b_lo)
                        sg_fix_error = pl.add(sg_fix_error, sg_fix_high_low)
                        sg_fix_low_high = pl.mul(sg_fix_a_lo, sg_fix_b_hi)
                        sg_fix_error = pl.add(sg_fix_error, sg_fix_low_high)
                        sg_fix_low_product = pl.mul(sg_fix_a_lo, sg_fix_b_lo)
                        sg_fix_error = pl.add(sg_fix_error, sg_fix_low_product)
                        sg_fix_one = pl.full([RECV_TILE, ACT_INTER_TILE], dtype=pl.FP32, value=1.0)
                        sg_fix_residual_hi = pl.sub(sg_fix_one, sg_fix_product)
                        sg_fix_residual = pl.sub(sg_fix_residual_hi, sg_fix_error)
                        sg_fix_correction = pl.div(sg_fix_residual, sg_fix_bounded)
                        sg_fix_corrected = pl.add(sg_fix_estimate, sg_fix_correction)
                        sg_fix_overflow = pl.sub(sg_fix_denominator, 4294967296.0)
                        sg_fix_overflow = pl.mul(sg_fix_overflow, 0.001953125)
                        sg_fix_overflow = pl.minimum(pl.maximum(sg_fix_overflow, 0.0), 1.0)
                        sg_fix_inside = pl.sub(sg_fix_one, sg_fix_overflow)
                        sg_fix_fixed_inside = pl.mul(sg_fix_corrected, sg_fix_inside)
                        sg_fix_retained = pl.mul(sg_fix_original, sg_fix_overflow)
                        sg_fix_fixed = pl.add(sg_fix_fixed_inside, sg_fix_retained)
                        sig = sg_fix_fixed
                        gd = pl.mul(pl.mul(g2, sig), u2)
                        gd_valid = pl.set_validshape(gd, a_valid, ACT_INTER_TILE)
                        gd_pad = pl.fillpad(gd_valid, pad_value=pl.PadValue.zero)
                        h_fp32[flat_a0 : flat_a0 + RECV_TILE, a0 : a0 + ACT_INTER_TILE] = gd_pad
                        eh_amax = pl.maximum(
                            eh_amax,
                            pl.reshape(pl.row_max(pl.maximum(gd_pad, pl.neg(gd_pad))), [1, RECV_TILE]),
                        )
                    qd_erh_numerator = pl.full([1, RECV_TILE], dtype=pl.FP32, value=INT8_SCALE_MAX)
                    qd_erh_work = pl.mul(eh_amax, 5.421010862427522e-20)
                    qd_erh_estimate = pl.div(qd_erh_numerator, qd_erh_work)
                    qd_erh_left_split = pl.mul(qd_erh_estimate, 4097.0)
                    qd_erh_left_delta = pl.sub(qd_erh_left_split, qd_erh_estimate)
                    qd_erh_left_hi = pl.sub(qd_erh_left_split, qd_erh_left_delta)
                    qd_erh_left_lo = pl.sub(qd_erh_estimate, qd_erh_left_hi)
                    qd_erh_right_split = pl.mul(qd_erh_work, 4097.0)
                    qd_erh_right_delta = pl.sub(qd_erh_right_split, qd_erh_work)
                    qd_erh_right_hi = pl.sub(qd_erh_right_split, qd_erh_right_delta)
                    qd_erh_right_lo = pl.sub(qd_erh_work, qd_erh_right_hi)
                    qd_erh_product = pl.mul(qd_erh_estimate, qd_erh_work)
                    qd_erh_hi_product = pl.mul(qd_erh_left_hi, qd_erh_right_hi)
                    qd_erh_error = pl.sub(qd_erh_hi_product, qd_erh_product)
                    qd_erh_hi_lo = pl.mul(qd_erh_left_hi, qd_erh_right_lo)
                    qd_erh_error = pl.add(qd_erh_error, qd_erh_hi_lo)
                    qd_erh_lo_hi = pl.mul(qd_erh_left_lo, qd_erh_right_hi)
                    qd_erh_error = pl.add(qd_erh_error, qd_erh_lo_hi)
                    qd_erh_lo_product = pl.mul(qd_erh_left_lo, qd_erh_right_lo)
                    qd_erh_error = pl.add(qd_erh_error, qd_erh_lo_product)
                    qd_erh_residual_hi = pl.sub(qd_erh_numerator, qd_erh_product)
                    qd_erh_residual = pl.sub(qd_erh_residual_hi, qd_erh_error)
                    qd_erh_correction = pl.div(qd_erh_residual, qd_erh_work)
                    qd_erh_corrected_work = pl.add(qd_erh_estimate, qd_erh_correction)
                    eh_sq_row = pl.mul(qd_erh_corrected_work, 5.421010862427522e-20)
                    h_scale_dq[flat_a0 : flat_a0 + RECV_TILE, 0:1] = pl.reshape(
                        pl.recip(eh_sq_row), [RECV_TILE, 1]
                    )
                    eh_sq_col = pl.reshape(eh_sq_row, [RECV_TILE, 1])
                    for k1 in pl.pipeline(0, MOE_INTER, QUANT_TILE, stage=2):
                        eh_q_scaled = pl.row_expand_mul(
                            h_fp32[flat_a0 : flat_a0 + RECV_TILE, k1 : k1 + QUANT_TILE], eh_sq_col
                        )
                        eh_q_i32 = pl.cast(eh_q_scaled, target_type=pl.INT32, mode="rint")
                        eh_q_half = pl.cast(eh_q_i32, target_type=pl.FP16, mode="round")
                        h_i8[flat_a0 : flat_a0 + RECV_TILE, k1 : k1 + QUANT_TILE] = pl.cast(
                            eh_q_half, target_type=pl.INT8, mode="trunc"
                        )

        with pl.scope():
            y_i32 = pl.create_tensor([N_SLOTS * RECV_MAX, D], dtype=pl.INT32, manual_dep=True)
            w2_mm_tids = pl.array.create(N_SLOTS, pl.TASK_ID)

            for local_e in pl.parallel(N_SLOTS):
                e_flat_base = local_e * RECV_MAX
                expert_e = pl.cast(pl.read(slot_expert, [local_e, 0]), pl.INDEX)

                e_rows = pl.read(recv_expert_count, [local_e, 0])
                e_tiles = (e_rows + RECV_TILE - 1) // RECV_TILE

                for tt in pl.parallel(e_tiles):
                    tt0 = tt * RECV_TILE
                    flat_tt0 = e_flat_base + tt0
                    h_tile_i8 = h_i8[flat_tt0 : flat_tt0 + RECV_TILE]
                    y_tile_i32 = y_i32[flat_tt0 : flat_tt0 + RECV_TILE]

                    with pl.spmd(
                        D // (W2_INNER * D_OUT_TILE),
                        name_hint="exp_w2_mm",
                        allow_early_resolve=True,
                    ) as w2_mm_tid:
                        wb_idx = pl.tile.get_block_idx()
                        d_base = wb_idx * (W2_INNER * D_OUT_TILE)
                        for dg in pl.range(W2_INNER):
                            d0 = d_base + dg * D_OUT_TILE
                            y_acc = pl.create_tensor([1, RECV_TILE, D_OUT_TILE], dtype=pl.INT32)
                            for k0 in pl.pipeline(0, MOE_INTER, INTER_K, stage=2):
                                h_k = h_tile_i8[:, k0 : k0 + INTER_K]
                                w2_k = routed_w2[
                                    expert_e : expert_e + 1, d0 : d0 + D_OUT_TILE, k0 : k0 + INTER_K
                                ]
                                if k0 == 0:
                                    y_acc = pl.matmul(h_k, w2_k, b_trans=True, out_dtype=pl.INT32)
                                else:
                                    y_acc = pl.matmul_acc(y_acc, h_k, w2_k, b_trans=True)
                            y_tile_i32[:, d0 : d0 + D_OUT_TILE] = pl.reshape(y_acc, [RECV_TILE, D_OUT_TILE])
                    w2_mm_tids[local_e] = w2_mm_tid

            for ga in pl.parallel(N_SLOTS // SLOT_GROUP):
                # Restate the y_i32 RAW edge the manual_dep pool no longer infers.
                with pl.spmd(
                    SLOT_GROUP * (D // (W2_ACT_INNER * D_OUT_TILE_ACT)),
                    name_hint="exp_w2_act",
                    allow_early_resolve=True,
                    deps=[w2_mm_tids[ga * SLOT_GROUP + s] for s in range(SLOT_GROUP)],
                ):
                    act_blk = pl.tile.get_block_idx()
                    act_sub = act_blk // (D // (W2_ACT_INNER * D_OUT_TILE_ACT))
                    db_idx = act_blk % (D // (W2_ACT_INNER * D_OUT_TILE_ACT))
                    act_slot = ga * SLOT_GROUP + act_sub
                    flat_at0 = act_slot * RECV_MAX
                    act_rows = pl.read(recv_expert_count, [act_slot, 0])
                    for _a in pl.range((act_rows + RECV_TILE - 1) // RECV_TILE):
                        expert_a = pl.cast(pl.read(slot_expert, [act_slot, 0]), pl.INDEX)
                        act_d_base = db_idx * (W2_ACT_INNER * D_OUT_TILE_ACT)
                        w_col_blk = pl.reshape(
                            recv_weights[act_slot : act_slot + 1, 0:RECV_TILE],
                            [RECV_TILE, 1],
                        )
                        row_scale_blk = pl.mul(h_scale_dq[flat_at0 : flat_at0 + RECV_TILE, 0:1], w_col_blk)
                        for dg in pl.pipeline(W2_ACT_INNER, stage=2):
                            act_d0 = act_d_base + dg * D_OUT_TILE_ACT
                            y_2d_i32 = y_i32[
                                flat_at0 : flat_at0 + RECV_TILE, act_d0 : act_d0 + D_OUT_TILE_ACT
                            ]
                            w2_scale_chunk = routed_w2_scale[
                                expert_a : expert_a + 1, act_d0 : act_d0 + D_OUT_TILE_ACT
                            ]
                            y_2d = pl.cast(y_2d_i32, target_type=pl.FP32, mode="none")
                            y_2d = pl.col_expand_mul(pl.row_expand_mul(y_2d, row_scale_blk), w2_scale_chunk)
                            recv_y_flat[flat_at0 : flat_at0 + RECV_TILE, act_d0 : act_d0 + D_OUT_TILE_ACT] = (
                                pl.cast(y_2d, target_type=pl.BF16, mode="rint")
                            )

    return recv_y


@pl.jit
def expert_routed_test(
    recv_x: pl.Tensor[[N_SLOTS, RECV_MAX, D], pl.INT8],
    recv_scale_dq: pl.Tensor[[N_SLOTS, RECV_MAX], pl.FP32],
    recv_weights: pl.Tensor[[N_SLOTS, RECV_MAX], pl.FP32],
    recv_expert_count: pl.Tensor[[N_SLOTS, IDX_PAD], pl.INT32],
    slot_expert: pl.Tensor[[N_SLOTS, IDX_PAD], pl.INT32],
    routed_w1: pl.Tensor[[N_EXPERTS, MOE_INTER, D], pl.INT8],
    routed_w1_scale: pl.Tensor[[N_EXPERTS, MOE_INTER], pl.FP32],
    routed_w3: pl.Tensor[[N_EXPERTS, MOE_INTER, D], pl.INT8],
    routed_w3_scale: pl.Tensor[[N_EXPERTS, MOE_INTER], pl.FP32],
    routed_w2: pl.Tensor[[N_EXPERTS, D, MOE_INTER], pl.INT8],
    routed_w2_scale: pl.Tensor[[N_EXPERTS, D], pl.FP32],
    recv_y: pl.Out[pl.Tensor[[N_SLOTS, RECV_MAX, D], pl.BF16]],
):
    expert_routed(
        recv_x,
        recv_scale_dq,
        recv_weights,
        recv_expert_count,
        slot_expert,
        routed_w1,
        routed_w1_scale,
        routed_w3,
        routed_w3_scale,
        routed_w2,
        routed_w2_scale,
        recv_y,
    )
    return recv_y



if __package__:
    from .config import INT8_SCALE_MAX, INT8_AMAX_EPS
else:
    from config import INT8_SCALE_MAX, INT8_AMAX_EPS


NUM_CORES = 24
WORK_SLOTS_PAD = (N_SLOTS_B + IDX_PAD - 1) // IDX_PAD * IDX_PAD

# One cluster = 1 cube core + 2 buddy vector cores.
AIV_LANES = 2
ROW_HALF = RECV_TILE // AIV_LANES

# Whole-shard tiles preserve the guarded native TP8 Cube contract. Wider
# shards retain all columns and quantize only after a full-shard maximum.
FUSED_N_TILE = min(256, MOE_INTER)
# Two double-buffered INT32 accumulators share the 128 KiB L0C.
assert 4 * RECV_TILE * FUSED_N_TILE * 4 <= 131072, "gate/up accumulator tiles exceed L0C"
FUSED_K_TILE = max(64, min(512, 131072 // FUSED_N_TILE))
FUSED_Y_TILE = max(64, min(512, 131072 // MOE_INTER))


@pl.jit.inline(auto_scope=False)
def expert_routed_persistent_planned(
    recv_x: pl.Tensor[[N_SLOTS_B, RECV_MAX, D], pl.INT8],
    recv_scale_dq: pl.Tensor[[N_SLOTS_B, RECV_MAX], pl.FP32],
    recv_weights: pl.Tensor[[N_SLOTS_B, RECV_MAX], pl.FP32],
    work_slot: pl.Tensor[[WORK_SLOTS_PAD], pl.INT32],
    work_rows: pl.Tensor[[WORK_SLOTS_PAD], pl.INT32],
    slot_expert: pl.Tensor[[N_SLOTS_B, IDX_PAD], pl.INT32],
    routed_w1: pl.Tensor[[N_BANK, MOE_INTER, D], pl.INT8],
    routed_w1_scale: pl.Tensor[[N_BANK, MOE_INTER], pl.FP32],
    routed_w3: pl.Tensor[[N_BANK, MOE_INTER, D], pl.INT8],
    routed_w3_scale: pl.Tensor[[N_BANK, MOE_INTER], pl.FP32],
    routed_w2: pl.Tensor[[N_BANK, D, MOE_INTER], pl.INT8],
    routed_w2_scale: pl.Tensor[[N_BANK, D], pl.FP32],
    recv_y: pl.Tensor[[N_SLOTS_B, RECV_MAX, D], pl.BF16],
):
    recv_x_flat = pl.reshape(recv_x, [N_SLOTS_B * RECV_MAX, D])
    recv_y_flat = pl.reshape(recv_y, [N_SLOTS_B * RECV_MAX, D])

    # Fold the expert axis into the row axis so every matmul operand is 2-D and
    # the accumulator comes back 2-D (no [1, RECV_TILE, TILE] reshape unwrap).
    w1_2d = pl.reshape(routed_w1, [N_BANK * MOE_INTER, D])
    w3_2d = pl.reshape(routed_w3, [N_BANK * MOE_INTER, D])
    w2_2d = pl.reshape(routed_w2, [N_BANK * D, MOE_INTER])

    with pl.scope():
        grid_count = pl.min(N_SLOTS_B, pl.cast(pl.system.available_cluster_count(), pl.INDEX))
        with pl.spmd(
            grid_count, name_hint="exp_routed_balanced", sync_start=True,
            allow_early_resolve=True,
        ):
            core = pl.tile.get_block_idx()
            num_cores = pl.cast(pl.tile.get_block_num(), pl.INDEX)

            for w in pl.range(core, N_SLOTS_B, num_cores):
                s = pl.cast(pl.read(work_slot, [w]), pl.INDEX)
                eid = pl.cast(pl.read(slot_expert, [s, 0]), pl.INDEX)
                n_rows = pl.read(work_rows, [w])
                e_w1 = eid * MOE_INTER
                e_w2 = eid * D
                slot_base = s * RECV_MAX

                # 0-or-1 trip: the zero case IS the empty-slot skip.
                for t in pl.range((n_rows + RECV_TILE - 1) // RECV_TILE):
                    t0 = t * RECV_TILE
                    flat_t0 = slot_base + t0
                    valid_rows = pl.min(RECV_TILE, n_rows - t0)

                    h_full = pl.create_tensor([ROW_HALF, MOE_INTER], dtype=pl.FP32)
                    h_gathered = pl.create_tensor([RECV_TILE, FUSED_N_TILE], dtype=pl.INT8)
                    h_gathered_full = pl.create_tensor([RECV_TILE, MOE_INTER], dtype=pl.INT8)
                    row_scale = pl.create_tensor([ROW_HALF, 1], dtype=pl.FP32)

                    for inter_start in pl.unroll(0, MOE_INTER, FUSED_N_TILE):
                        inter_base = e_w1 + inter_start
                        gate_acc = pl.create_tensor([RECV_TILE, FUSED_N_TILE], dtype=pl.INT32)
                        for kb in pl.pipeline(0, D // FUSED_K_TILE, stage=2):
                            k0 = kb * FUSED_K_TILE
                            x_k = pl.slice(recv_x_flat, [RECV_TILE, FUSED_K_TILE], [flat_t0, k0],
                                           valid_shape=[valid_rows, FUSED_K_TILE])
                            w1_k = w1_2d[inter_base : inter_base + FUSED_N_TILE, k0 : k0 + FUSED_K_TILE]
                            gate_acc = pl.matmul_acc(gate_acc, x_k, w1_k, b_trans=True, init_cond=(kb == 0))

                        up_acc = pl.create_tensor([RECV_TILE, FUSED_N_TILE], dtype=pl.INT32)
                        for ukb in pl.pipeline(0, D // FUSED_K_TILE, stage=2):
                            uk0 = ukb * FUSED_K_TILE
                            x_u = pl.slice(recv_x_flat, [RECV_TILE, FUSED_K_TILE], [flat_t0, uk0],
                                           valid_shape=[valid_rows, FUSED_K_TILE])
                            w3_k = w3_2d[inter_base : inter_base + FUSED_N_TILE, uk0 : uk0 + FUSED_K_TILE]
                            up_acc = pl.matmul_acc(up_acc, x_u, w3_k, b_trans=True, init_cond=(ukb == 0))

                        w1_sc = routed_w1_scale[eid : eid + 1, inter_start : inter_start + FUSED_N_TILE]
                        w3_sc = routed_w3_scale[eid : eid + 1, inter_start : inter_start + FUSED_N_TILE]

                        # ---- vector phase 1: dequant + SwiGLU + per-row A8 requant ----
                        # UP_DOWN halves the shard on rows, so each lane holds ROW_HALF
                        # COMPLETE rows and pl.row_max is a within-lane reduction.
                        for aiv_id in pl.split_aiv(AIV_LANES, mode=pl.SplitMode.UP_DOWN):
                            # A lane-derived read address is what marks the load
                            # per-lane for the region's half-width scan. Column-sliced
                            # in place rather than through a 1-D view of the whole
                            # table: a 2-D -> 1-D reshape of an inline parameter loses
                            # its inferred metadata once moe.py nests this call.
                            lane_r0 = pl.cast(aiv_id * ROW_HALF, pl.INDEX)
                            if MOE_INTER > FUSED_N_TILE:
                                if inter_start == 0:
                                    h_full = pl.full([ROW_HALF, MOE_INTER], dtype=pl.FP32, value=0.0)

                            x_sc = pl.reshape(
                                recv_scale_dq[s : s + 1, lane_r0 : lane_r0 + ROW_HALF],
                                [ROW_HALF, 1])
                            w_col = pl.reshape(
                                recv_weights[s : s + 1, lane_r0 : lane_r0 + ROW_HALF],
                                [ROW_HALF, 1])
                            gate_sh = pl.aiv_shard(gate_acc)
                            up_sh = pl.aiv_shard(up_acc)
                            gate_f = pl.cast(gate_sh, target_type=pl.FP32, mode="none")
                            up_f = pl.cast(up_sh, target_type=pl.FP32, mode="none")
                            gate_f = pl.col_expand_mul(pl.row_expand_mul(gate_f, x_sc), w1_sc)
                            up_f = pl.col_expand_mul(pl.row_expand_mul(up_f, x_sc), w3_sc)
                            if SWIGLU_LIMIT > 0.0:
                                gate_f = pl.minimum(gate_f, SWIGLU_LIMIT)
                                up_f = pl.maximum(pl.minimum(up_f, SWIGLU_LIMIT), -SWIGLU_LIMIT)
                            sigmoid = pl.recip(pl.add(pl.exp(pl.neg(gate_f)), 1.0))
                            h_raw = pl.mul(pl.mul(gate_f, sigmoid), up_f)
                            if MOE_INTER == FUSED_N_TILE:
                                # valid_shape rides the matmul's A operand through the c2v push
                                # and the per-lane pop, so h_raw already carries this lane's
                                # row extent; re-marking it is rejected ("cannot re-narrow a
                                # popped tile"). Mask the tail, then re-widen so the narrowed
                                # extent does not leave the pad rows of y undefined.
                                h_pad = pl.fillpad(h_raw, pad_value=pl.PadValue.zero)
                                h_f32 = pl.set_validshape(h_pad, ROW_HALF, FUSED_N_TILE)

                                h_abs = pl.maximum(h_f32, pl.neg(h_f32))
                                h_amax = pl.maximum(
                                    pl.full([1, ROW_HALF], dtype=pl.FP32, value=INT8_AMAX_EPS),
                                    pl.reshape(pl.row_max(h_abs), [1, ROW_HALF]),
                                )
                                sq_row = pl.div(
                                    pl.full([1, ROW_HALF], dtype=pl.FP32, value=INT8_SCALE_MAX), h_amax
                                )
                                h_scale_dq = pl.reshape(pl.recip(sq_row), [ROW_HALF, 1])
                                sq_col = pl.reshape(sq_row, [ROW_HALF, 1])
                                q_scaled = pl.row_expand_mul(h_f32, sq_col)
                                q_i32 = pl.cast(q_scaled, target_type=pl.INT32, mode="rint")
                                q_f16 = pl.cast(q_i32, target_type=pl.FP16, mode="round")
                                h_i8 = pl.cast(q_f16, target_type=pl.INT8, mode="trunc")

                                row_scale = pl.mul(h_scale_dq, w_col)

                                # V->C: the two lanes' row bands are stitched back into one
                                # full RECV_TILE operand in L1 for the down matmul.
                                h_gathered = pl.aic_gather(h_i8)
                            else:
                                # Empty lanes retain the initial zeros. TINSERT
                                # requires a positive number of source rows.
                                if lane_r0 < valid_rows:
                                    h_full[:, inter_start : inter_start + FUSED_N_TILE] = h_raw

                    if MOE_INTER > FUSED_N_TILE:
                        # Reduce the whole shard before quantizing any column tile.
                        for aiv_quant in pl.split_aiv(AIV_LANES, mode=pl.SplitMode.UP_DOWN):
                            lane_r0 = pl.cast(aiv_quant * ROW_HALF, pl.INDEX)
                            w_col = pl.reshape(recv_weights[s : s + 1, lane_r0 : lane_r0 + ROW_HALF], [ROW_HALF, 1])
                            h_amax = pl.full([1, ROW_HALF], dtype=pl.FP32, value=INT8_AMAX_EPS)
                            for amax_start in pl.range(0, MOE_INTER, FUSED_N_TILE):
                                h_amax_chunk = h_full[:, amax_start : amax_start + FUSED_N_TILE]
                                h_abs = pl.maximum(h_amax_chunk, pl.neg(h_amax_chunk))
                                h_chunk_max = pl.reshape(pl.row_max(h_abs), [1, ROW_HALF])
                                h_amax = pl.maximum(h_amax, h_chunk_max)
                            sq_row = pl.div(
                                pl.full([1, ROW_HALF], dtype=pl.FP32, value=INT8_SCALE_MAX), h_amax
                            )
                            h_scale_dq = pl.reshape(pl.recip(sq_row), [ROW_HALF, 1])
                            sq_col = pl.reshape(sq_row, [ROW_HALF, 1])
                            h_f16 = pl.create_tensor([ROW_HALF, MOE_INTER], dtype=pl.FP16)
                            for q_start in pl.range(0, MOE_INTER, FUSED_N_TILE):
                                h_chunk = h_full[:, q_start : q_start + FUSED_N_TILE]
                                q_scaled = pl.row_expand_mul(h_chunk, sq_col)
                                q_i32 = pl.cast(q_scaled, target_type=pl.INT32, mode="rint")
                                q_f16 = pl.cast(q_i32, target_type=pl.FP16, mode="round")
                                h_f16[:, q_start : q_start + FUSED_N_TILE] = q_f16

                            h_i8_full = pl.cast(h_f16, target_type=pl.INT8, mode="trunc")
                            row_scale = pl.mul(h_scale_dq, w_col)

                            # V->C: the two lanes' row bands are stitched back into one
                            # full RECV_TILE operand in L1 for the down matmul.
                            h_gathered_full = pl.aic_gather(h_i8_full)

                    for db in pl.pipeline(D // FUSED_Y_TILE, stage=2):
                        d0 = db * FUSED_Y_TILE
                        if MOE_INTER == FUSED_N_TILE:
                            w2_k = w2_2d[e_w2 + d0 : e_w2 + d0 + FUSED_Y_TILE, 0:FUSED_N_TILE]
                            y_acc = pl.matmul(h_gathered, w2_k, b_trans=True, out_dtype=pl.INT32)
                        else:
                            w2_full = w2_2d[e_w2 + d0 : e_w2 + d0 + FUSED_Y_TILE, 0:MOE_INTER]
                            y_acc = pl.matmul(h_gathered_full, w2_full, b_trans=True, out_dtype=pl.INT32)
                        w2_sc = routed_w2_scale[eid : eid + 1, d0 : d0 + FUSED_Y_TILE]

                        # ---- vector phase 2: dequant + store ----
                        # Same row split, so this lane's row_scale from phase 1 lines
                        # up with this lane's half of the accumulator.
                        for aiv_id2 in pl.split_aiv(AIV_LANES, mode=pl.SplitMode.UP_DOWN):
                            y_off = flat_t0 + pl.cast(aiv_id2 * ROW_HALF, pl.INDEX)
                            y_sh = pl.aiv_shard(y_acc)
                            y_f = pl.cast(y_sh, target_type=pl.FP32, mode="none")
                            y_f = pl.col_expand_mul(pl.row_expand_mul(y_f, row_scale), w2_sc)
                            recv_y_flat[y_off : y_off + ROW_HALF, d0 : d0 + FUSED_Y_TILE] = \
                                pl.cast(y_f, target_type=pl.BF16, mode="rint")

    return recv_y


@pl.jit.inline(auto_scope=False)
def expert_routed_persistent_balanced(
    recv_x: pl.Tensor[[N_SLOTS_B, RECV_MAX, D], pl.INT8],
    recv_scale_dq: pl.Tensor[[N_SLOTS_B, RECV_MAX], pl.FP32],
    recv_weights: pl.Tensor[[N_SLOTS_B, RECV_MAX], pl.FP32],
    recv_expert_count: pl.Tensor[[N_SLOTS_B, IDX_PAD], pl.INT32],
    slot_expert: pl.Tensor[[N_SLOTS_B, IDX_PAD], pl.INT32],
    routed_w1: pl.Tensor[[N_BANK, MOE_INTER, D], pl.INT8],
    routed_w1_scale: pl.Tensor[[N_BANK, MOE_INTER], pl.FP32],
    routed_w3: pl.Tensor[[N_BANK, MOE_INTER, D], pl.INT8],
    routed_w3_scale: pl.Tensor[[N_BANK, MOE_INTER], pl.FP32],
    routed_w2: pl.Tensor[[N_BANK, D, MOE_INTER], pl.INT8],
    routed_w2_scale: pl.Tensor[[N_BANK, D], pl.FP32],
    recv_y: pl.Tensor[[N_SLOTS_B, RECV_MAX, D], pl.BF16],
):
    work_slot = pl.create_tensor([WORK_SLOTS_PAD], dtype=pl.INT32)
    work_rows = pl.create_tensor([WORK_SLOTS_PAD], dtype=pl.INT32)

    with pl.spmd(1, name_hint="exp_balance_plan", allow_early_resolve=True) as plan_tid:
        plan_core = pl.tile.get_block_idx()
        zero_i32 = pl.cast(0, pl.INT32)
        for pad in pl.range(plan_core, N_SLOTS_B):
            pl.write(work_slot, [pad], zero_i32)
            pl.write(work_rows, [pad], zero_i32)
        n_live = pl.cast(0, pl.INDEX)
        for scan in pl.range(plan_core, N_SLOTS_B):
            scan_rows = pl.read(recv_expert_count, [scan, 0])
            if scan_rows > 0:
                pl.write(work_slot, [n_live], pl.cast(scan, pl.INT32))
                pl.write(work_rows, [n_live], scan_rows)
                n_live = n_live + 1

    expert_routed_persistent_planned(
        recv_x, recv_scale_dq, recv_weights, work_slot, work_rows, slot_expert,
        routed_w1, routed_w1_scale, routed_w3, routed_w3_scale,
        routed_w2, routed_w2_scale, recv_y,
    )
    return recv_y


@pl.jit
def expert_routed_persistent_balanced_test(
    recv_x: pl.Tensor[[N_SLOTS_B, RECV_MAX, D], pl.INT8],
    recv_scale_dq: pl.Tensor[[N_SLOTS_B, RECV_MAX], pl.FP32],
    recv_weights: pl.Tensor[[N_SLOTS_B, RECV_MAX], pl.FP32],
    recv_expert_count: pl.Tensor[[N_SLOTS_B, IDX_PAD], pl.INT32],
    slot_expert: pl.Tensor[[N_SLOTS_B, IDX_PAD], pl.INT32],
    routed_w1: pl.Tensor[[N_BANK, MOE_INTER, D], pl.INT8],
    routed_w1_scale: pl.Tensor[[N_BANK, MOE_INTER], pl.FP32],
    routed_w3: pl.Tensor[[N_BANK, MOE_INTER, D], pl.INT8],
    routed_w3_scale: pl.Tensor[[N_BANK, MOE_INTER], pl.FP32],
    routed_w2: pl.Tensor[[N_BANK, D, MOE_INTER], pl.INT8],
    routed_w2_scale: pl.Tensor[[N_BANK, D], pl.FP32],
    recv_y: pl.Out[pl.Tensor[[N_SLOTS_B, RECV_MAX, D], pl.BF16]],
):
    expert_routed_persistent_balanced(
        recv_x, recv_scale_dq, recv_weights, recv_expert_count, slot_expert,
        routed_w1, routed_w1_scale, routed_w3, routed_w3_scale,
        routed_w2, routed_w2_scale,
        recv_y,
    )
    return recv_y


def golden_expert_routed(tensors):
    """Integer-accumulate W8A8 reference for one TP intermediate partition."""
    import torch

    if __package__:
        from .utils import int8_quant_per_row
    else:
        from utils import int8_quant_per_row

    counts = tensors["recv_expert_count"]
    recv_y = torch.zeros_like(tensors["recv_y"], dtype=torch.float32)
    for slot in range(counts.shape[0]):
        n_rows = int(counts[slot, 0])
        if not 0 <= n_rows <= tensors["recv_x"].shape[1]:
            raise ValueError("Expert row count exceeds the receive buffer")
        if n_rows == 0:
            continue
        expert = int(tensors["slot_expert"][slot, 0])
        x_i32 = tensors["recv_x"][slot, :n_rows].to(torch.int32)
        row_scale = tensors["recv_scale_dq"][slot, :n_rows].float().unsqueeze(-1)
        route_weight = tensors["recv_weights"][slot, :n_rows].float().unsqueeze(-1)
        gate_acc = x_i32 @ tensors["routed_w1"][expert].to(torch.int32).T
        up_acc = x_i32 @ tensors["routed_w3"][expert].to(torch.int32).T
        gate = (gate_acc.float() * row_scale) * tensors["routed_w1_scale"][expert].float()
        up = (up_acc.float() * row_scale) * tensors["routed_w3_scale"][expert].float()
        if SWIGLU_LIMIT > 0:
            gate = gate.clamp(max=SWIGLU_LIMIT)
            up = up.clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
        sigmoid_exp = torch.exp(-gate.double()).float()
        sigmoid = torch.reciprocal(sigmoid_exp + 1.0)
        hidden = (gate * sigmoid) * up
        hidden_i8, hidden_scale = int8_quant_per_row(hidden, direct_div=True)
        down_acc = hidden_i8.to(torch.int32) @ tensors["routed_w2"][expert].to(torch.int32).T
        row_scale = hidden_scale * route_weight
        recv_y[slot, :n_rows] = (down_acc.float() * row_scale) * tensors["routed_w2_scale"][expert].float()
    tensors["recv_y"].copy_(recv_y.to(torch.bfloat16))


def gen_routed_weight(shape, dequant_std):
    """Synthesize a routed-expert per-channel-symmetric INT8 weight + FP32 scale by
    simulating the real DeepSeek-V4-Flash MXFP4 routed-expert quant grid (e2m1, per-32-group
    E8M0 scale), then re-quantizing per-output-channel. A plain ``randn`` INT8 is wrong:
    routed collapses onto ~37 discrete levels with an ~11.6% zero spike (the FP4 grid) and a
    per-channel scale CV ~0.09 (the fine group scale flattens it). Per-output-channel INT8 is
    scale-invariant, so the level structure / zero spike emerge from the grid alone and
    ``dequant_std`` only sets the absolute scale magnitude. (shared experts use a different
    grid -- see utils.gen_shared_weight.)

    ``shape`` last dim = reduction (in) dim; leading dims map to the per-output-channel
    scale shape ([E, out, in] -> scale [E, out]).
    """
    import torch

    FP4_MAG = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    FP4_MID = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])  # nearest-grid bounds
    FP4_MAX, TINY = 6.0, 1e-20
    GROUP = 32
    CHUNK_ELEMS = 1 << 25  # elements per pass; unchunked this walks GiB-sized temporaries

    *lead, out, inn = shape
    n_lead = 1
    for dim in lead:
        n_lead *= dim

    W = torch.randn(*shape).reshape(n_lead, out, inn)
    w_i8 = torch.empty(n_lead, out, inn, dtype=torch.int8)
    scale = torch.empty(n_lead, out, 1, dtype=torch.float32)

    # e2m1 + per-32-group E8M0 (round-up) scale on the in dim, then per-output-channel
    # INT8. Chunked over the leading dim: every reduction here is confined to one
    # (out, in) row, so the chunk boundary cannot change a result.
    step = max(1, CHUNK_ELEMS // (out * inn))
    for i0 in range(0, n_lead, step):
        w = W[i0 : i0 + step]
        wg = w.reshape(-1, out, inn // GROUP, GROUP)
        absw = wg.abs()
        grp_scale = torch.exp2(
            torch.ceil(torch.log2((absw.amax(-1, keepdim=True) / FP4_MAX).clamp_min(TINY)))
        )
        idx = torch.bucketize(absw.div_(grp_scale), FP4_MID).clamp_max_(7)
        wq = (torch.sign(wg) * FP4_MAG[idx]).mul_(grp_scale).reshape(w.shape)
        amax = wq.abs().amax(dim=-1, keepdim=True).clamp_min(INT8_AMAX_EPS)
        chan_scale = amax / INT8_SCALE_MAX
        w_i8[i0 : i0 + step] = (
            torch.round(wq.div_(chan_scale)).clamp_(-INT8_SCALE_MAX, INT8_SCALE_MAX).to(torch.int8)
        )
        scale[i0 : i0 + step] = chan_scale
    del W

    scale = (scale * (dequant_std / (w_i8.float() * scale).std())).squeeze(-1).float()
    return w_i8.reshape(*shape), scale.reshape(*lead, out)


def compare_recv_y(actual, expected, *, inputs, **kwargs):
    """Compare only the input-declared active rows of each expert slot."""
    import torch
    from golden import ratio_reldiff

    if actual.shape != expected.shape or actual.ndim != 3:
        return False, "Expert output must have matching [slots, rows, channels] shapes"
    counts = inputs.get("recv_expert_count")
    if counts is None or counts.ndim != 2 or counts.shape[0] != actual.shape[0] or counts.shape[1] < 1:
        return False, "Missing or incompatible recv_expert_count input"
    if counts.dtype not in (torch.int32, torch.int64):
        return False, "Expert row counts must have an integer dtype"
    rows = counts.cpu()[:, 0].to(torch.int64)
    if bool(((rows < 0) | (rows > actual.shape[1])).any()):
        return False, "Expert row count is outside the output capacity"
    valid = torch.arange(actual.shape[1]).unsqueeze(0) < rows.unsqueeze(1)
    if not bool(valid.any()):
        return True, ""
    return ratio_reldiff(diff_thd=2e-3, pct_thd=0.01)(
        actual.cpu()[valid], expected.cpu()[valid], inputs=inputs, **kwargs,
    )


def build_tensor_specs(merged=False):
    """Fixture for the routed expert.

    ``merged=True`` builds the shared-expert-merged form: ``N_SLOTS_B`` slots
    whose last one carries every token at weight 1.0, and an ``N_BANK`` bank
    whose last expert is a shared-expert weight set (a different quant grid --
    MXFP8, not MXFP4 -- so the merge does not silently change the numerics the
    shared path is validated against).
    """
    if __package__:
        from .utils import int8_quant_per_row
    else:
        from utils import int8_quant_per_row
    import torch
    from golden import TensorSpec

    # Across-layer-mean dequant std (typical layer) of the real DeepSeek-V4-Flash MXFP4
    # routed experts; gen_routed_weight simulates the FP4 grid (see its docstring).
    ROUTED_DEQUANT_STD = {"w1": 2.47e-2, "w2": 2.44e-2, "w3": 2.46e-2}
    SHARED_DEQUANT_STD = {"w1": 2.31e-2, "w2": 2.39e-2, "w3": 2.30e-2}

    n_slots = N_SLOTS_B if merged else N_SLOTS
    n_bank = N_BANK if merged else N_EXPERTS

    # One slot per active expert: T * TOPK routed pairs spread over N_SLOTS slots,
    # each slot holding at most T rows. Slot experts are distinct global ids.
    total = T * TOPK
    counts = torch.bincount(torch.randint(0, N_SLOTS, (total,)), minlength=N_SLOTS)
    counts = counts.clamp(max=T).to(torch.int32)
    slot_expert_1d = torch.randperm(N_EXPERTS)[:N_SLOTS].to(torch.int32)
    if merged:
        # The shared slot holds every token, at expert id SHARED_EID.
        counts = torch.cat([counts, torch.tensor([T], dtype=torch.int32)])
        slot_expert_1d = torch.cat([slot_expert_1d, torch.tensor([SHARED_EID], dtype=torch.int32)])
    counts_2d = torch.zeros(n_slots, IDX_PAD, dtype=torch.int32)
    counts_2d[:, 0] = counts
    slot_expert_2d = torch.zeros(n_slots, IDX_PAD, dtype=torch.int32)
    slot_expert_2d[:, 0] = slot_expert_1d

    # Build a consistent INT8 recv_x + per-row dequant scale (dispatch is
    # responsible for per-token quantization). Invalid tail rows go to INT8 0
    # with scale 0 so dequant produces 0.
    x_bf16 = torch.randn(n_slots, RECV_MAX, D, dtype=torch.bfloat16)
    valid_mask_3d = torch.arange(RECV_MAX).reshape(1, RECV_MAX, 1) < counts.reshape(n_slots, 1, 1)
    recv_x_i8_pre, recv_scale_dq_pre = int8_quant_per_row(x_bf16)
    recv_x_i8_pre = torch.where(valid_mask_3d, recv_x_i8_pre, torch.zeros_like(recv_x_i8_pre))
    valid_mask_2d = valid_mask_3d.squeeze(-1)
    recv_scale_dq_pre = torch.where(
        valid_mask_2d,
        recv_scale_dq_pre.squeeze(-1),
        torch.zeros_like(recv_scale_dq_pre.squeeze(-1)),
    )

    def init_recv_x():
        return recv_x_i8_pre

    def init_recv_scale_dq():
        return recv_scale_dq_pre.float()

    def init_recv_expert_count():
        return counts_2d

    def init_slot_expert():
        return slot_expert_2d

    # Per-row routing weight in [0, 1); tail rows (slot >= count) stay 0 so
    # they don't perturb the BF16 round-trip in expert_routed.
    recv_weights_pre = torch.rand(n_slots, RECV_MAX, dtype=torch.float32)
    recv_weights_pre = torch.where(valid_mask_2d, recv_weights_pre, torch.zeros_like(recv_weights_pre))
    if merged:
        # The shared expert is not gated: its rows come in at weight 1.0.
        recv_weights_pre[SH_SLOT, :] = torch.where(
            valid_mask_2d[SH_SLOT, :], torch.ones(RECV_MAX), torch.zeros(RECV_MAX)
        )

    def init_recv_weights():
        return recv_weights_pre

    # Only the slot experts are ever read, so synthesize N_SLOTS weight sets and
    # scatter them into the full expert bank; the rest stay zero.
    def scatter_bank(shape_tail, dequant_std, shared_dequant_std, chan_cv):
        if __package__:
            from .utils import gen_shared_weight
        else:
            from utils import gen_shared_weight

        w_i8, w_s = gen_routed_weight((N_SLOTS, *shape_tail), dequant_std)
        bank_i8 = torch.zeros(n_bank, *shape_tail, dtype=torch.int8)
        bank_s = torch.zeros(n_bank, shape_tail[0], dtype=torch.float32)
        routed_eids = slot_expert_1d[:N_SLOTS].long()
        bank_i8[routed_eids] = w_i8
        bank_s[routed_eids] = w_s
        if merged:
            sh_i8, sh_s = gen_shared_weight(shape_tail, shared_dequant_std, chan_cv=chan_cv)
            bank_i8[SHARED_EID] = sh_i8
            bank_s[SHARED_EID] = sh_s
        return bank_i8, bank_s

    w1_i8, w1_s = scatter_bank((MOE_INTER, D), ROUTED_DEQUANT_STD["w1"], SHARED_DEQUANT_STD["w1"], 0.50)
    w3_i8, w3_s = scatter_bank((MOE_INTER, D), ROUTED_DEQUANT_STD["w3"], SHARED_DEQUANT_STD["w3"], 0.50)
    w2_i8, w2_s = scatter_bank((D, MOE_INTER), ROUTED_DEQUANT_STD["w2"], SHARED_DEQUANT_STD["w2"], 0.33)

    return [
        TensorSpec("recv_x", [n_slots, RECV_MAX, D], torch.int8, init_value=init_recv_x),
        TensorSpec("recv_scale_dq", [n_slots, RECV_MAX], torch.float32, init_value=init_recv_scale_dq),
        TensorSpec("recv_weights", [n_slots, RECV_MAX], torch.float32, init_value=init_recv_weights),
        TensorSpec("recv_expert_count", [n_slots, IDX_PAD], torch.int32, init_value=init_recv_expert_count),
        TensorSpec("slot_expert", [n_slots, IDX_PAD], torch.int32, init_value=init_slot_expert),
        TensorSpec("routed_w1", [n_bank, MOE_INTER, D], torch.int8, init_value=lambda: w1_i8),
        TensorSpec("routed_w1_scale", [n_bank, MOE_INTER], torch.float32, init_value=lambda: w1_s),
        TensorSpec("routed_w3", [n_bank, MOE_INTER, D], torch.int8, init_value=lambda: w3_i8),
        TensorSpec("routed_w3_scale", [n_bank, MOE_INTER], torch.float32, init_value=lambda: w3_s),
        TensorSpec("routed_w2", [n_bank, D, MOE_INTER], torch.int8, init_value=lambda: w2_i8),
        TensorSpec("routed_w2_scale", [n_bank, D], torch.float32, init_value=lambda: w2_s),
        TensorSpec("recv_y", [n_slots, RECV_MAX, D], torch.bfloat16),
    ]


def validate_routed():
    import argparse
    from golden import run

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-p", "--platform", type=str, default="a2a3", choices=["a2a3", "a2a3sim", "a5", "a5sim"]
    )
    parser.add_argument("--sim", action="store_true")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument(
        "--tp",
        type=int,
        default=TP,
        choices=[1, 2, 4, 8],
        help="tensor-parallel degree; config freezes it at import",
    )
    parser.add_argument("--compile-only", action="store_true", default=False)
    parser.add_argument("--save-data", action="store_true", default=False)
    parser.add_argument(
        "--golden-data",
        type=str,
        default=None,
        help="dir with cached in/{name}.pt + out/{name}.pt; reuses them "
        "instead of regenerating inputs + recomputing golden.",
    )
    parser.add_argument("--enable-chip-swimlane", type=int, nargs="?", const=4, default=0, choices=range(5))
    parser.add_argument("--dump-passes", action="store_true", default=False)
    args = parser.parse_args()

    result = run(
        compile_only=args.compile_only,
        fn=expert_routed_test,
        specs=build_tensor_specs(),
        golden_fn=golden_expert_routed,
        golden_data=args.golden_data,
        save_data=args.save_data,
        config=dict(
            dump_passes=args.dump_passes,
            backend_type=args.platform.removesuffix("sim"),
            execution_mode=args.sim or args.platform.endswith("sim"),
            device_id=args.device,
            enable_chip_swimlane=args.enable_chip_swimlane,
        ),
        rtol=1e-3,
        atol=1e-3,
        compare_fn={
            # BF16 recv_y, ~1 ULP. Gen weights reproduce real(L21): 0.016% vs 0.015% of points > 1e-3.
            "recv_y": compare_recv_y,
        },
    )
    if not result.passed:
        if result.error:
            print(result.error)
        raise SystemExit(1)



def validate_persistent():
    import argparse

    if __package__:
        from .decode_shapes import TP
    else:
        from decode_shapes import TP
    from golden import run

    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--platform", type=str, default="a2a3",
                        choices=["a2a3", "a2a3sim", "a5", "a5sim"])
    parser.add_argument("--sim", action="store_true", default=False)
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--tp", type=int, default=TP, choices=[1, 2, 4, 8], help="tensor-parallel degree; config freezes it at import")
    parser.add_argument("--compile-only", action="store_true", default=False)
    parser.add_argument("--save-data", action="store_true", default=False)
    parser.add_argument("--golden-data", type=str, default=None,
                        help="dir with cached in/{name}.pt + out/{name}.pt; reuses them "
                             "instead of regenerating inputs + recomputing golden.")
    parser.add_argument("--enable-chip-swimlane", type=int, nargs="?", const=4, default=0, choices=range(5))
    parser.add_argument("--dump-passes", action="store_true", default=False)
    args = parser.parse_args()

    result = run(
        compile_only=args.compile_only,
        fn=expert_routed_persistent_balanced_test,
        specs=build_tensor_specs(merged=True),
        golden_fn=golden_expert_routed,
        golden_data=args.golden_data,
        save_data=args.save_data,
        config=dict(
            dump_passes=args.dump_passes,
            backend_type=args.platform.removesuffix("sim"),
            execution_mode=args.sim or args.platform.endswith("sim"),
            device_id=args.device,
            enable_chip_swimlane=args.enable_chip_swimlane,
        ),
        rtol=1e-3,
        atol=1e-3,
        compare_fn={
            "recv_y": compare_recv_y,
        },
    )
    if not result.passed:
        if result.error:
            print(result.error)
        raise SystemExit(1)



def benchmark_activation():
    """Measure routed expert scheduling across different active-slot counts."""
    import argparse

    import torch
    from golden import TensorSpec, run

    if __package__:
        from .utils import int8_quant_per_row
    else:
        from utils import int8_quant_per_row

    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True, choices=["expert_routed", "expert_routed_persistent_balanced"])
    p.add_argument("--n-active", type=int, required=True, help="Active slots. Set PYPTO_BENCH=1 for timing.")
    p.add_argument("--tp", type=int, default=TP, choices=(1, 2, 4, 8), help="Tensor-parallel degree.")
    p.add_argument("-d", "--device", type=int, default=0)
    p.add_argument("--dense", action="store_true", help="active slots are 0..n-1, as moe.route_group emits them")
    a = p.parse_args()
    if not 0 <= a.n_active <= N_SLOTS:
        p.error(f"--n-active must be between 0 and {N_SLOTS}")

    # Only the balanced wrapper includes the shared-expert slot and bank entry.
    merged = a.variant == "expert_routed_persistent_balanced"
    n_slots = N_SLOTS_B if merged else N_SLOTS
    n_bank = N_BANK if merged else N_EXPERTS

    torch.manual_seed(1234)
    counts = torch.zeros(n_slots, dtype=torch.int32)
    live = (torch.arange(a.n_active) if a.dense else torch.randperm(N_SLOTS)[:a.n_active])
    counts[live] = torch.randint(1, 9, (a.n_active,), dtype=torch.int32)
    se = torch.randperm(N_EXPERTS)[:N_SLOTS].to(torch.int32)
    if merged:
        counts[SH_SLOT] = 8
        se = torch.cat([se, torch.tensor([SHARED_EID], dtype=torch.int32)])
    counts_2d = torch.zeros(n_slots, IDX_PAD, dtype=torch.int32); counts_2d[:, 0] = counts
    se_2d = torch.zeros(n_slots, IDX_PAD, dtype=torch.int32); se_2d[:, 0] = se

    x = torch.randn(n_slots, RECV_MAX, D, dtype=torch.bfloat16)
    v3 = torch.arange(RECV_MAX).reshape(1, RECV_MAX, 1) < counts.reshape(n_slots, 1, 1)
    xi, xs = int8_quant_per_row(x)
    xi = torch.where(v3, xi, torch.zeros_like(xi)); v2 = v3.squeeze(-1)
    xs = torch.where(v2, xs.squeeze(-1), torch.zeros_like(xs.squeeze(-1)))
    wt = torch.where(v2, torch.rand(n_slots, RECV_MAX), torch.zeros(n_slots, RECV_MAX))

    def bank(tail, std):
        wi, ws = gen_routed_weight((n_slots, *tail), std)
        bi = torch.zeros(n_bank, *tail, dtype=torch.int8)
        bs = torch.zeros(n_bank, tail[0], dtype=torch.float32)
        bi[se.long()] = wi; bs[se.long()] = ws
        return bi, bs

    w1, w1s = bank((MOE_INTER, D), 2.47e-2)
    w3, w3s = bank((MOE_INTER, D), 2.46e-2)
    w2, w2s = bank((D, MOE_INTER), 2.44e-2)

    fn = expert_routed_persistent_balanced_test if merged else expert_routed_test
    r = run(
        fn=fn,
        specs=[
            TensorSpec("recv_x", [n_slots, RECV_MAX, D], torch.int8, init_value=lambda: xi),
            TensorSpec("recv_scale_dq", [n_slots, RECV_MAX], torch.float32, init_value=lambda: xs.float()),
            TensorSpec("recv_weights", [n_slots, RECV_MAX], torch.float32, init_value=lambda: wt),
            TensorSpec("recv_expert_count", [n_slots, IDX_PAD], torch.int32, init_value=lambda: counts_2d),
            TensorSpec("slot_expert", [n_slots, IDX_PAD], torch.int32, init_value=lambda: se_2d),
            TensorSpec("routed_w1", [n_bank, MOE_INTER, D], torch.int8, init_value=lambda: w1),
            TensorSpec("routed_w1_scale", [n_bank, MOE_INTER], torch.float32, init_value=lambda: w1s),
            TensorSpec("routed_w3", [n_bank, MOE_INTER, D], torch.int8, init_value=lambda: w3),
            TensorSpec("routed_w3_scale", [n_bank, MOE_INTER], torch.float32, init_value=lambda: w3s),
            TensorSpec("routed_w2", [n_bank, D, MOE_INTER], torch.int8, init_value=lambda: w2),
            TensorSpec("routed_w2_scale", [n_bank, D], torch.float32, init_value=lambda: w2s),
            TensorSpec("recv_y", [n_slots, RECV_MAX, D], torch.bfloat16),
        ],
        golden_fn=golden_expert_routed,
        config=dict(backend_type='a2a3', execution_mode=False, device_id=a.device),
        rtol=1e-3, atol=1e-3,
        compare_fn={"recv_y": compare_recv_y},
    )
    if r.passed and r.bench is None:
        print("Validation completed. Set PYPTO_BENCH=1 to measure kernel time.")
    raise SystemExit(0 if r.passed else 1)


if __name__ == "__main__":
    from models.deepseek_v4_flash_lowlat.utils import run_operator_validations

    run_operator_validations(
        {
            'routed': validate_routed,
            'persistent': validate_persistent,
            'activation': benchmark_activation,
        },
        standalone_options={"routed": {"--golden-data"}},
        automatic=('routed', 'persistent'),
    )
