# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""DeepSeek-V4 routed local expert FFN over one receive tile: W1/W3 matmul, SwiGLU, INT8 requant, W2."""


import pypto.language as pl

from config import FLASH as M, DECODE_BATCH, DECODE_SEQ, INT8_SCALE_MAX, INT8_AMAX_EPS, EP_WORLD_SIZE, RECV_MAX


# model config
B = DECODE_BATCH
S = DECODE_SEQ
T = B * S
D = M.hidden_size
MOE_INTER = M.moe_intermediate_size
SWIGLU_LIMIT = M.swiglu_limit
N_LOCAL_EXPERTS = M.n_routed_experts // EP_WORLD_SIZE

# tiling
RECV_TILE = 16
K_TILE = 512
INTER_K_TILE = 512
MM_INTER_TILE = 256
MM_GATE_INNER = 4
ACT_INTER_TILE = 128
ACT_GATE_INNER = 4
D_OUT_TILE = 256
QUANT_TILE = 512
D_OUT_ACT_TILE = 512
W2_INNER = 2
W2_ACT_INNER = 8

# A partial last tile would read and write the next expert's rows.
assert RECV_MAX % RECV_TILE == 0, "RECV_MAX must be a whole number of RECV_TILE row-tiles"


# Offload passes one-row weight and scale slot subviews. Row zero holds this expert's weights.
@pl.jit.inline(auto_scope=False)
def expert_routed_tile(
    recv_x: pl.Tensor[[N_LOCAL_EXPERTS, RECV_MAX, D], pl.INT8],
    recv_scale_dq: pl.Tensor[[N_LOCAL_EXPERTS, RECV_MAX], pl.FP32],
    recv_weights: pl.Tensor[[N_LOCAL_EXPERTS, RECV_MAX], pl.FP32],
    routed_w1: pl.Tensor,
    routed_w1_scale: pl.Tensor,
    routed_w3: pl.Tensor,
    routed_w3_scale: pl.Tensor,
    routed_w2: pl.Tensor,
    routed_w2_scale: pl.Tensor,
    recv_y_tile: pl.Tensor[[RECV_TILE, D], pl.BF16],
    local_e: pl.Scalar[pl.INDEX],
    tile_row: pl.Scalar[pl.INDEX],
    valid_rows_by_tile: pl.Tensor[[N_LOCAL_EXPERTS, RECV_MAX // RECV_TILE], pl.INT32],
    tile: pl.Scalar[pl.INDEX],
    count_tid: pl.Scalar[pl.TASK_ID],
    resident: pl.constexpr = True,
) -> pl.Scalar[pl.TASK_ID]:
    """One RECV_TILE of one local expert: gate/up, SwiGLU, requant, W2, output scaling."""
    if resident:
        weight_e = local_e
    else:
        weight_e = pl.cast(0, pl.INDEX)
    recv_x_flat = pl.reshape(recv_x, [N_LOCAL_EXPERTS * RECV_MAX, D])
    flat_tile_row = local_e * RECV_MAX + tile_row
    h_tile_i8 = pl.create_tensor([RECV_TILE, MOE_INTER], dtype=pl.INT8)
    h_tile_scale_dq = pl.create_tensor([RECV_TILE, 1], dtype=pl.FP32, manual_dep=True)

    with pl.scope():
        gate_tile_i32 = pl.create_tensor([RECV_TILE, MOE_INTER], dtype=pl.INT32)
        up_tile_i32 = pl.create_tensor([RECV_TILE, MOE_INTER], dtype=pl.INT32)

        with pl.spmd(MOE_INTER // (MM_GATE_INNER * MM_INTER_TILE), name_hint="exp_gate_mm", deps=[count_tid], predicate=(valid_rows_by_tile[local_e, tile] > 0)):
            pl.set_cache_policy(routed_w1, pl.CachePolicy.BYPASS)
            nb_idx = pl.tile.get_block_idx()
            n_base = nb_idx * (MM_GATE_INNER * MM_INTER_TILE)
            for ng in pl.range(MM_GATE_INNER):
                n0 = n_base + ng * MM_INTER_TILE
                gate_acc = pl.create_tensor([1, RECV_TILE, MM_INTER_TILE], dtype=pl.INT32)
                for k0 in pl.pipeline(0, D, K_TILE, stage=2):
                    x_k = recv_x_flat[flat_tile_row : flat_tile_row + RECV_TILE, k0 : k0 + K_TILE]
                    w1_k = routed_w1[weight_e : weight_e + 1, n0 : n0 + MM_INTER_TILE, k0 : k0 + K_TILE]
                    gate_acc = pl.matmul_acc(gate_acc, x_k, w1_k, b_trans=True, init_cond=(k0 == 0))
                gate_tile_i32[:, n0 : n0 + MM_INTER_TILE] = pl.reshape(gate_acc, [RECV_TILE, MM_INTER_TILE])

        with pl.spmd(MOE_INTER // (MM_GATE_INNER * MM_INTER_TILE), name_hint="exp_up_mm", deps=[count_tid], predicate=(valid_rows_by_tile[local_e, tile] > 0)):
            pl.set_cache_policy(routed_w3, pl.CachePolicy.BYPASS)
            ub_idx = pl.tile.get_block_idx()
            u_base = ub_idx * (MM_GATE_INNER * MM_INTER_TILE)
            for ug in pl.range(MM_GATE_INNER):
                u0 = u_base + ug * MM_INTER_TILE
                up_acc = pl.create_tensor([1, RECV_TILE, MM_INTER_TILE], dtype=pl.INT32)
                for uk0 in pl.pipeline(0, D, K_TILE, stage=2):
                    x_u = recv_x_flat[flat_tile_row : flat_tile_row + RECV_TILE, uk0 : uk0 + K_TILE]
                    w3_k = routed_w3[weight_e : weight_e + 1, u0 : u0 + MM_INTER_TILE, uk0 : uk0 + K_TILE]
                    up_acc = pl.matmul_acc(up_acc, x_u, w3_k, b_trans=True, init_cond=(uk0 == 0))
                up_tile_i32[:, u0 : u0 + MM_INTER_TILE] = pl.reshape(up_acc, [RECV_TILE, MM_INTER_TILE])

        h_tile_fp32 = pl.create_tensor([RECV_TILE, MOE_INTER], dtype=pl.FP32)
        with pl.spmd(MOE_INTER // (ACT_GATE_INNER * ACT_INTER_TILE), name_hint="exp_gate_up_act", predicate=(valid_rows_by_tile[local_e, tile] > 0)):
            valid_rows = pl.cast(pl.read(valid_rows_by_tile, [local_e, tile]), pl.INDEX)
            ab_idx = pl.tile.get_block_idx()
            a_base = ab_idx * (ACT_GATE_INNER * ACT_INTER_TILE)
            for ag in pl.pipeline(ACT_GATE_INNER, stage=2):
                a0 = a_base + ag * ACT_INTER_TILE
                gate_2d_i32 = gate_tile_i32[:, a0 : a0 + ACT_INTER_TILE]
                up_2d_i32 = up_tile_i32[:, a0 : a0 + ACT_INTER_TILE]
                recv_x_scale_row = recv_scale_dq[local_e : local_e + 1, tile_row : tile_row + RECV_TILE]
                recv_x_scale_tile = pl.reshape(recv_x_scale_row, [RECV_TILE, 1])
                w1_scale_chunk = routed_w1_scale[weight_e : weight_e + 1, a0 : a0 + ACT_INTER_TILE]
                w3_scale_chunk = routed_w3_scale[weight_e : weight_e + 1, a0 : a0 + ACT_INTER_TILE]
                gate_2d = pl.cast(gate_2d_i32, target_type=pl.FP32, mode="none")
                up_2d = pl.cast(up_2d_i32, target_type=pl.FP32, mode="none")
                gate_2d = pl.col_expand_mul(pl.row_expand_mul(gate_2d, recv_x_scale_tile), w1_scale_chunk)
                up_2d = pl.col_expand_mul(pl.row_expand_mul(up_2d, recv_x_scale_tile), w3_scale_chunk)
                if SWIGLU_LIMIT > 0.0:
                    gate_2d = pl.minimum(gate_2d, SWIGLU_LIMIT)
                    up_2d = pl.maximum(pl.minimum(up_2d, SWIGLU_LIMIT), -SWIGLU_LIMIT)
                sigmoid = pl.recip(pl.add(pl.exp(pl.neg(gate_2d)), 1.0))
                silu = pl.mul(gate_2d, sigmoid)
                gated = pl.mul(silu, up_2d)
                gated_valid = pl.set_validshape(gated, valid_rows, ACT_INTER_TILE)
                h_tile_fp32[:, a0 : a0 + ACT_INTER_TILE] = pl.fillpad(gated_valid, pad_value=pl.PadValue.zero)

        with pl.at(level=pl.Level.CORE_GROUP, name_hint="exp_h_q", predicate=(valid_rows_by_tile[local_e, tile] > 0)):
            eh_amax = pl.full([1, RECV_TILE], dtype=pl.FP32, value=INT8_AMAX_EPS)
            for k0 in pl.pipeline(0, MOE_INTER, QUANT_TILE, stage=2):
                eh_a_f32 = h_tile_fp32[:, k0 : k0 + QUANT_TILE]
                eh_a_abs = pl.maximum(eh_a_f32, pl.neg(eh_a_f32))
                eh_a_max = pl.reshape(pl.row_max(eh_a_abs), [1, RECV_TILE])
                eh_amax = pl.maximum(eh_amax, eh_a_max)
            eh_sq_row = pl.div(pl.full([1, RECV_TILE], dtype=pl.FP32, value=INT8_SCALE_MAX), eh_amax)
            h_tile_scale_dq[:, :] = pl.reshape(pl.recip(eh_sq_row), [RECV_TILE, 1])
            eh_sq_col = pl.reshape(eh_sq_row, [RECV_TILE, 1])
            for k1 in pl.pipeline(0, MOE_INTER, QUANT_TILE, stage=2):
                eh_q_f32 = h_tile_fp32[:, k1 : k1 + QUANT_TILE]
                eh_q_scaled = pl.row_expand_mul(eh_q_f32, eh_sq_col)
                eh_q_i32 = pl.cast(eh_q_scaled, target_type=pl.INT32, mode="rint")
                eh_q_half = pl.cast(eh_q_i32, target_type=pl.FP16, mode="round")
                h_tile_i8[:, k1 : k1 + QUANT_TILE] = pl.cast(eh_q_half, target_type=pl.INT8, mode="trunc")

    y_i32 = pl.create_tensor([RECV_TILE, D], dtype=pl.INT32)
    with pl.spmd(D // (W2_INNER * D_OUT_TILE), name_hint="exp_w2_mm", allow_early_resolve=resident, predicate=(valid_rows_by_tile[local_e, tile] > 0)):
        pl.set_cache_policy(routed_w2, pl.CachePolicy.BYPASS)
        wb_idx = pl.tile.get_block_idx()
        d_base = wb_idx * (W2_INNER * D_OUT_TILE)
        for dg in pl.range(W2_INNER):
            d0 = d_base + dg * D_OUT_TILE
            y_acc = pl.create_tensor([1, RECV_TILE, D_OUT_TILE], dtype=pl.INT32)
            for k0 in pl.pipeline(0, MOE_INTER, INTER_K_TILE, stage=2):
                h_k = h_tile_i8[:, k0 : k0 + INTER_K_TILE]
                w2_k = routed_w2[weight_e : weight_e + 1, d0 : d0 + D_OUT_TILE, k0 : k0 + INTER_K_TILE]
                y_acc = pl.matmul_acc(y_acc, h_k, w2_k, b_trans=True, init_cond=(k0 == 0))
            y_i32[:, d0 : d0 + D_OUT_TILE] = pl.reshape(y_acc, [RECV_TILE, D_OUT_TILE])

    with pl.spmd(D // (W2_ACT_INNER * D_OUT_ACT_TILE), name_hint="exp_w2_act", allow_early_resolve=resident, predicate=(valid_rows_by_tile[local_e, tile] > 0)) as w2_act_tid:
        db_idx = pl.tile.get_block_idx()
        act_d_base = db_idx * (W2_ACT_INNER * D_OUT_ACT_TILE)
        w_row_blk = recv_weights[local_e : local_e + 1, tile_row : tile_row + RECV_TILE]
        w_col_blk = pl.reshape(w_row_blk, [RECV_TILE, 1])
        row_scale_blk = pl.mul(h_tile_scale_dq, w_col_blk)
        for dg in pl.pipeline(W2_ACT_INNER, stage=2):
            act_d0 = act_d_base + dg * D_OUT_ACT_TILE
            y_2d_i32 = y_i32[:, act_d0 : act_d0 + D_OUT_ACT_TILE]
            w2_scale_chunk = routed_w2_scale[weight_e : weight_e + 1, act_d0 : act_d0 + D_OUT_ACT_TILE]
            y_2d = pl.cast(y_2d_i32, target_type=pl.FP32, mode="none")
            y_2d = pl.col_expand_mul(pl.row_expand_mul(y_2d, row_scale_blk), w2_scale_chunk)
            recv_y_tile[:, act_d0 : act_d0 + D_OUT_ACT_TILE] = pl.cast(y_2d, target_type=pl.BF16, mode="rint")
    return w2_act_tid


@pl.jit(auto_scope=False)
def expert_routed_test(
    recv_x: pl.Tensor[[N_LOCAL_EXPERTS, RECV_MAX, D], pl.INT8],
    recv_scale_dq: pl.Tensor[[N_LOCAL_EXPERTS, RECV_MAX], pl.FP32],
    recv_weights: pl.Tensor[[N_LOCAL_EXPERTS, RECV_MAX], pl.FP32],
    recv_expert_count: pl.Tensor[[N_LOCAL_EXPERTS, 1], pl.INT32],
    routed_w1: pl.Tensor[[N_LOCAL_EXPERTS, MOE_INTER, D], pl.INT8, pl.NZ],
    routed_w1_scale: pl.Tensor[[N_LOCAL_EXPERTS, MOE_INTER], pl.FP32],
    routed_w3: pl.Tensor[[N_LOCAL_EXPERTS, MOE_INTER, D], pl.INT8, pl.NZ],
    routed_w3_scale: pl.Tensor[[N_LOCAL_EXPERTS, MOE_INTER], pl.FP32],
    routed_w2: pl.Tensor[[N_LOCAL_EXPERTS, D, MOE_INTER], pl.INT8, pl.NZ],
    routed_w2_scale: pl.Tensor[[N_LOCAL_EXPERTS, D], pl.FP32],
    recv_y: pl.Out[pl.Tensor[[N_LOCAL_EXPERTS, RECV_MAX, D], pl.BF16]],
    offload: pl.constexpr = False,
):
    recv_y_flat = pl.reshape(recv_y, [N_LOCAL_EXPERTS * RECV_MAX, D])
    valid_rows_by_tile = pl.create_tensor([N_LOCAL_EXPERTS, RECV_MAX // RECV_TILE], dtype=pl.INT32)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="expert_tile_counts") as count_tid:
        for local_e in pl.range(N_LOCAL_EXPERTS):
            n_rows = pl.read(recv_expert_count, [local_e, 0])
            for tile in pl.range(RECV_MAX // RECV_TILE):
                rows = pl.max(0, pl.min(RECV_TILE, n_rows - tile * RECV_TILE))
                pl.write(valid_rows_by_tile, [local_e, tile], pl.cast(rows, pl.INT32))
    for local_e in pl.parallel(N_LOCAL_EXPERTS):
        for tile in pl.parallel(RECV_MAX // RECV_TILE):
            tile_row = tile * RECV_TILE
            flat_tile_row = local_e * RECV_MAX + tile_row
            with pl.scope():
                recv_y_tile = pl.create_tensor([RECV_TILE, D], dtype=pl.BF16)
                if offload:
                    w1 = pl.slice(routed_w1, [1, MOE_INTER, D], [local_e, 0, 0])
                    s1 = pl.slice(routed_w1_scale, [1, MOE_INTER], [local_e, 0])
                    w3 = pl.slice(routed_w3, [1, MOE_INTER, D], [local_e, 0, 0])
                    s3 = pl.slice(routed_w3_scale, [1, MOE_INTER], [local_e, 0])
                    w2 = pl.slice(routed_w2, [1, D, MOE_INTER], [local_e, 0, 0])
                    s2 = pl.slice(routed_w2_scale, [1, D], [local_e, 0])
                    tile_ready = expert_routed_tile(
                        recv_x, recv_scale_dq, recv_weights,
                        w1, s1, w3, s3, w2, s2,
                        recv_y_tile,
                        local_e, tile_row, valid_rows_by_tile, tile, count_tid, False,
                    )
                else:
                    tile_ready = expert_routed_tile(
                        recv_x, recv_scale_dq, recv_weights,
                        routed_w1, routed_w1_scale, routed_w3, routed_w3_scale, routed_w2, routed_w2_scale,
                        recv_y_tile,
                        local_e, tile_row, valid_rows_by_tile, tile, count_tid, True,
                    )
                with pl.at(
                    level=pl.Level.CORE_GROUP, name_hint="expert_result", deps=[tile_ready],
                    predicate=(valid_rows_by_tile[local_e, tile] > 0),
                ):
                    for d0 in pl.range(0, D, D_OUT_ACT_TILE):
                        result = recv_y_tile[:, d0 : d0 + D_OUT_ACT_TILE]
                        recv_y_flat[flat_tile_row : flat_tile_row + RECV_TILE, d0 : d0 + D_OUT_ACT_TILE] = result
                with pl.at(
                    level=pl.Level.CORE_GROUP, name_hint="expert_empty", deps=[tile_ready],
                    predicate=(valid_rows_by_tile[local_e, tile] == 0),
                ):
                    for d0 in pl.range(0, D, D_OUT_ACT_TILE):
                        zeros = pl.full([RECV_TILE, D_OUT_ACT_TILE], dtype=pl.BF16, value=0.0)
                        recv_y_flat[flat_tile_row : flat_tile_row + RECV_TILE, d0 : d0 + D_OUT_ACT_TILE] = zeros
    return recv_y


def golden_expert_routed(tensors, nz_weights=True):
    """Torch reference for the routed expert. recv_y is the per-row routing-
    weight-scaled SwiGLU output, ready for combine reduce to simply sum.

    Per-expert layout: recv_x[e, 0:cnt[e], :] is the valid INT8 receive
    payload; recv_y[e, cnt[e]:, :] stays at zero. ``nz_weights`` says the routed
    weights arrive in FRACTAL_NZ order, as the decode kernels declare them."""
    from utils import int8_quant_per_row, unpack_nz
    import torch

    def project(x, e, weight_name):
        weight = tensors[weight_name][e]
        if nz_weights:
            weight = unpack_nz(weight)
        return (x.to(torch.int32) @ weight.to(torch.int32).T).float()

    recv_x_i8 = tensors["recv_x"]  # INT8, pre-quantized in dispatch
    recv_scale_dq = tensors["recv_scale_dq"].float()  # [E, RECV_MAX]
    recv_weights = tensors["recv_weights"].float()  # [E, RECV_MAX]
    recv_expert_count = tensors["recv_expert_count"]  # [E, 1] int32
    recv_y = torch.zeros_like(recv_x_i8, dtype=torch.float32)
    for e in range(N_LOCAL_EXPERTS):
        n_rows = int(recv_expert_count[e, 0].item())
        if n_rows == 0:
            continue
        x_sub_i8 = recv_x_i8[e, :n_rows, :]
        x_sub_sd = recv_scale_dq[e, :n_rows].reshape(-1, 1)
        w_per_row = recv_weights[e, :n_rows].reshape(-1, 1)

        gate = project(x_sub_i8, e, "routed_w1") * x_sub_sd * tensors["routed_w1_scale"][e]
        up = project(x_sub_i8, e, "routed_w3") * x_sub_sd * tensors["routed_w3_scale"][e]
        if SWIGLU_LIMIT > 0:
            gate = gate.clamp(max=SWIGLU_LIMIT)
            up = up.clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
        # Quantization is sensitive to the rounding order of the gate and its scales.
        h = (gate * torch.reciprocal(torch.exp(-gate) + 1.0)) * up
        # A8 requant before w2 matmul.
        h_i8, h_sd = int8_quant_per_row(h)
        recv_y[e, :n_rows, :] = project(h_i8, e, "routed_w2") * (h_sd * w_per_row) * tensors["routed_w2_scale"][e]

    tensors["recv_y"][:] = recv_y.to(torch.bfloat16)


def compare_expert_routed(actual, expected, *, inputs, **kwargs):
    """Compare each expert's active prefix and require an exactly zero tail."""
    from golden import ratio_reldiff

    counts = inputs["recv_expert_count"].flatten().tolist()
    for expert, count in enumerate(counts):
        compare = ratio_reldiff(diff_thd=2e-3, pct_thd=0.01, valid_rows=count, zero_tail=True)
        ok, detail = compare(actual[expert], expected[expert], inputs=inputs, **kwargs)
        if not ok:
            return False, f"expert {expert}, rows {count}: {detail}"
    return True, ""


def gen_routed_weight(shape, dequant_std, nz=True):
    """Synthesize a per-output-channel INT8 routed-expert weight + FP32 scale on a simulated
    MXFP4 grid (e2m1, per-32-group E8M0 scale); ``dequant_std`` sets the dequantized std.

    ``shape`` last dim = reduction (in) dim; ``[E, out, in]`` -> scale ``[E, out]``.
    With ``nz`` the INT8 weight comes back in FRACTAL_NZ order, which both the
    decode and prefill kernels declare and their goldens read back through
    ``unpack_nz``.
    """
    import torch

    from utils import pack_nz

    FP4_MAG = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    FP4_MID = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])  # nearest-grid bounds
    FP4_MAX, TINY = 6.0, 1e-20
    GROUP = 32
    CHUNK_ELEMS = 1 << 25  # elements per pass

    *lead, out, inn = shape
    n_lead = 1
    for dim in lead:
        n_lead *= dim

    W = torch.randn(*shape).reshape(n_lead, out, inn)
    w_i8 = torch.empty(n_lead, out, inn, dtype=torch.int8)
    scale = torch.empty(n_lead, out, 1, dtype=torch.float32)

    # e2m1 + per-32-group E8M0 (round-up) scale on the in dim, then per-output-channel
    # INT8, chunked over the leading dim.
    step = max(1, CHUNK_ELEMS // (out * inn))
    for i0 in range(0, n_lead, step):
        w = W[i0:i0 + step]
        wg = w.reshape(-1, out, inn // GROUP, GROUP)
        absw = wg.abs()
        grp_scale = torch.exp2(torch.ceil(torch.log2((absw.amax(-1, keepdim=True) / FP4_MAX).clamp_min(TINY))))
        idx = torch.bucketize(absw.div_(grp_scale), FP4_MID).clamp_max_(7)
        wq = (torch.sign(wg) * FP4_MAG[idx]).mul_(grp_scale).reshape(w.shape)
        amax = wq.abs().amax(dim=-1, keepdim=True).clamp_min(INT8_AMAX_EPS)
        chan_scale = amax / INT8_SCALE_MAX
        w_i8[i0:i0 + step] = torch.round(wq.div_(chan_scale)).clamp_(-INT8_SCALE_MAX, INT8_SCALE_MAX).to(torch.int8)
        scale[i0:i0 + step] = chan_scale
    del W

    scale = (scale * (dequant_std / (w_i8.float() * scale).std())).squeeze(-1).float()
    w_i8 = w_i8.reshape(*shape)
    return (pack_nz(w_i8) if nz else w_i8), scale.reshape(*lead, out)


def build_tensor_specs():
    from utils import int8_quant_per_row
    import torch
    from golden import TensorSpec

    # Across-layer-mean dequant std of the real DeepSeek-V4-Flash MXFP4 routed experts.
    ROUTED_DEQUANT_STD = {"w1": 2.47e-2, "w2": 2.44e-2, "w3": 2.46e-2}

    # Empty, partial, full, cross-tile and capacity-bound experts in one dispatch.
    boundary_counts = [0, 1, RECV_TILE - 1, RECV_TILE, RECV_TILE + 1, RECV_MAX]
    counts = torch.zeros(N_LOCAL_EXPERTS, dtype=torch.int32)
    for expert, count in enumerate(boundary_counts):
        counts[expert] = min(count, RECV_MAX)
    counts_2d = counts.reshape(N_LOCAL_EXPERTS, 1)

    # INT8 recv_x + per-row dequant scale; tail rows are INT8 0 with scale 0.
    x_bf16 = torch.randn(N_LOCAL_EXPERTS, RECV_MAX, D, dtype=torch.bfloat16)
    valid_mask_3d = (torch.arange(RECV_MAX).reshape(1, RECV_MAX, 1) < counts.reshape(N_LOCAL_EXPERTS, 1, 1))
    recv_x_i8_pre, recv_scale_dq_pre = int8_quant_per_row(x_bf16)
    recv_x_i8_pre = torch.where(valid_mask_3d, recv_x_i8_pre, torch.zeros_like(recv_x_i8_pre))
    valid_mask_2d = valid_mask_3d.squeeze(-1)
    recv_scale_dq_row = recv_scale_dq_pre.squeeze(-1)
    recv_scale_dq_pre = torch.where(valid_mask_2d, recv_scale_dq_row, torch.zeros_like(recv_scale_dq_row))

    def init_recv_x():
        return recv_x_i8_pre

    def init_recv_scale_dq():
        return recv_scale_dq_pre.float()

    def init_recv_expert_count():
        return counts_2d

    # Per-row routing weight in [0, 1); tail rows (slot >= count) are 0.
    recv_weights_pre = torch.rand(N_LOCAL_EXPERTS, RECV_MAX, dtype=torch.float32)
    recv_weights_pre = torch.where(valid_mask_2d, recv_weights_pre, torch.zeros_like(recv_weights_pre))

    def init_recv_weights():
        return recv_weights_pre

    # INT8 weights + per-channel scales on the simulated MXFP4 grid.
    w1_i8, w1_s = gen_routed_weight((N_LOCAL_EXPERTS, MOE_INTER, D), ROUTED_DEQUANT_STD["w1"])
    w3_i8, w3_s = gen_routed_weight((N_LOCAL_EXPERTS, MOE_INTER, D), ROUTED_DEQUANT_STD["w3"])
    w2_i8, w2_s = gen_routed_weight((N_LOCAL_EXPERTS, D, MOE_INTER), ROUTED_DEQUANT_STD["w2"])

    return [
        TensorSpec("recv_x", [N_LOCAL_EXPERTS, RECV_MAX, D], torch.int8, init_value=init_recv_x),
        TensorSpec("recv_scale_dq", [N_LOCAL_EXPERTS, RECV_MAX], torch.float32, init_value=init_recv_scale_dq),
        TensorSpec("recv_weights", [N_LOCAL_EXPERTS, RECV_MAX], torch.float32, init_value=init_recv_weights),
        TensorSpec("recv_expert_count", [N_LOCAL_EXPERTS, 1], torch.int32, init_value=init_recv_expert_count),
        TensorSpec("routed_w1", [N_LOCAL_EXPERTS, MOE_INTER, D], torch.int8, init_value=lambda: w1_i8),
        TensorSpec("routed_w1_scale", [N_LOCAL_EXPERTS, MOE_INTER], torch.float32, init_value=lambda: w1_s),
        TensorSpec("routed_w3", [N_LOCAL_EXPERTS, MOE_INTER, D], torch.int8, init_value=lambda: w3_i8),
        TensorSpec("routed_w3_scale", [N_LOCAL_EXPERTS, MOE_INTER], torch.float32, init_value=lambda: w3_s),
        TensorSpec("routed_w2", [N_LOCAL_EXPERTS, D, MOE_INTER], torch.int8, init_value=lambda: w2_i8),
        TensorSpec("routed_w2_scale", [N_LOCAL_EXPERTS, D], torch.float32, init_value=lambda: w2_s),
        TensorSpec("recv_y", [N_LOCAL_EXPERTS, RECV_MAX, D], torch.bfloat16),
    ]


if __name__ == "__main__":
    import argparse
    from golden import run

    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a2a3", "a5"], default="a2a3")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--enable-chip-swimlane", type=int, nargs="?", const=1, default=0, choices=range(5))
    parser.add_argument("--dump-passes", action="store_true", default=False)
    parser.add_argument(
        "--offload", action="store_true", default=False, help="validate the one-row slot-subview routed expert path"
    )
    args = parser.parse_args()

    result = run(
        fn=expert_routed_test.specialize(offload=True) if args.offload else expert_routed_test,
        specs=build_tensor_specs(),
        golden_fn=golden_expert_routed,
        config=dict(
            dump_passes=args.dump_passes,
            backend_type=args.backend_type,
            execution_mode=args.execution_mode,
            device_id=args.device,
            enable_chip_swimlane=args.enable_chip_swimlane,
        ),
        rtol=1e-3,
        atol=1e-3,
        compare_fn={
            "recv_y": compare_expert_routed,
        },
    )
    if not result.passed:
        if result.error:
            print(result.error)
        raise SystemExit(1)
