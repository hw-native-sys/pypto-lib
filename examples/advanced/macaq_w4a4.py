# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""MACaQ W4A4 projection: per-channel scaling, H_32 rotation, native MXFP4 quant_mx, and native FP4 matmul_mx.

Reference: https://github.com/huawei-csl/MACaQ (https://huawei-csl.com/blog/macaq/)
"""

import pypto.language as pl

# model config
M_DIM = 512
K_DIM = 4096
N_DIM = 4096
MX_GROUP = 32
HADAMARD_SCALE = 0.17677669529663687
SCALE_FLOOR = 1e-12

# tiling
M_TILE = 128
K_TILE = 512
K_PACKED_TILE = K_TILE // 2
K_SCALE_TILE = K_TILE // MX_GROUP
N_HALF_TILE = 128
N_TILE = 256
QUANT_M_TILE = 16
QUANT_K_TILE = 256
QUANT_K_PACKED_TILE = QUANT_K_TILE // 2
QUANT_K_SCALE_TILE = QUANT_K_TILE // MX_GROUP
REG_LANES = 64
W_CACHE = pl.CachePolicy.NOT_ALLOC_KEEP


@pl.jit.inline(auto_scope=False)
def quantize_macaq_tile(
    x: pl.Tensor,
    diag: pl.Tensor,
    m0: pl.Scalar[pl.INDEX],
    k0: pl.Scalar[pl.INDEX],
):
    """Scale, rotate by H_32 in registers, and quantize to native FP4E2M1X2 + MX_A_ZZ via pl.quant_mx."""
    x_tile = pl.load(x, [m0, k0], [QUANT_M_TILE, QUANT_K_TILE], target_memory=pl.Mem.Vec)
    d_tile = pl.load(diag, [0, k0], [1, QUANT_K_TILE], target_memory=pl.Mem.Vec)
    x_flat = pl.reshape(x_tile, [QUANT_M_TILE * QUANT_K_TILE])
    d_flat = pl.reshape(d_tile, [QUANT_K_TILE])
    rot_flat = pl.tile.create([QUANT_M_TILE * QUANT_K_TILE], dtype=pl.BF16, target_memory=pl.Mem.Vec)
    with pl.reg_scope(auto_sync=False):
        active = pl.reg.full_mask(lanes=REG_LANES)
        lane_id = pl.reg.index_gen(0, lanes=REG_LANES, dtype=pl.UINT32)
        s1 = pl.reg.broadcast(1, lanes=REG_LANES, dtype=pl.UINT32)
        s2 = pl.reg.broadcast(2, lanes=REG_LANES, dtype=pl.UINT32)
        s4 = pl.reg.broadcast(4, lanes=REG_LANES, dtype=pl.UINT32)
        s8 = pl.reg.broadcast(8, lanes=REG_LANES, dtype=pl.UINT32)
        s16 = pl.reg.broadcast(16, lanes=REG_LANES, dtype=pl.UINT32)
        partner_1 = pl.reg.bitwise_xor(lane_id, s1, active)
        partner_2 = pl.reg.bitwise_xor(lane_id, s2, active)
        partner_4 = pl.reg.bitwise_xor(lane_id, s4, active)
        partner_8 = pl.reg.bitwise_xor(lane_id, s8, active)
        partner_16 = pl.reg.bitwise_xor(lane_id, s16, active)
        is_hi_1 = pl.reg.compares(pl.reg.bitwise_and(lane_id, s1, active), 0, active, predicate="ne")
        is_hi_2 = pl.reg.compares(pl.reg.bitwise_and(lane_id, s2, active), 0, active, predicate="ne")
        is_hi_4 = pl.reg.compares(pl.reg.bitwise_and(lane_id, s4, active), 0, active, predicate="ne")
        is_hi_8 = pl.reg.compares(pl.reg.bitwise_and(lane_id, s8, active), 0, active, predicate="ne")
        is_hi_16 = pl.reg.compares(pl.reg.bitwise_and(lane_id, s16, active), 0, active, predicate="ne")
        for row in pl.hardware_loop(QUANT_M_TILE):
            for chunk in pl.hardware_loop(QUANT_K_TILE // REG_LANES):
                d_offset = chunk * REG_LANES
                x_offset = row * QUANT_K_TILE + d_offset
                x_bf16 = pl.reg.load(x_flat, x_offset, lanes=REG_LANES)
                d_bf16 = pl.reg.load(d_flat, d_offset, lanes=REG_LANES)
                x_fp32 = pl.reg.convert(x_bf16, dtype=pl.FP32)
                d_fp32 = pl.reg.convert(d_bf16, dtype=pl.FP32)
                cur = pl.reg.mul(x_fp32, d_fp32, active)
                p1 = pl.reg.gather_lanes(cur, partner_1)
                cur = pl.reg.select(is_hi_1, pl.reg.sub(p1, cur, active), pl.reg.add(cur, p1, active))
                p2 = pl.reg.gather_lanes(cur, partner_2)
                cur = pl.reg.select(is_hi_2, pl.reg.sub(p2, cur, active), pl.reg.add(cur, p2, active))
                p4 = pl.reg.gather_lanes(cur, partner_4)
                cur = pl.reg.select(is_hi_4, pl.reg.sub(p4, cur, active), pl.reg.add(cur, p4, active))
                p8 = pl.reg.gather_lanes(cur, partner_8)
                cur = pl.reg.select(is_hi_8, pl.reg.sub(p8, cur, active), pl.reg.add(cur, p8, active))
                p16 = pl.reg.gather_lanes(cur, partner_16)
                cur = pl.reg.select(is_hi_16, pl.reg.sub(p16, cur, active), pl.reg.add(cur, p16, active))
                rotated = pl.reg.muls(cur, HADAMARD_SCALE, active)
                rot_bf16 = pl.reg.convert(rotated, dtype=pl.BF16, rounding="R", saturate=False)
                _rot_written = pl.reg.store(rot_flat, x_offset, value=rot_bf16)
    rot_2d = pl.reshape(rot_flat, [QUANT_M_TILE, QUANT_K_TILE])
    payload_fp4, packed_scale = pl.quant_mx(rot_2d, group_axis=1, dtype=pl.FP4E2M1X2)
    return payload_fp4, packed_scale


@pl.jit.incore(level=pl.Level.AIV)
def _macaq_quant_vector(
    x: pl.Tensor,
    diag: pl.Tensor,
    a_payload: pl.InOut[pl.Tensor],
    a_scale_backing: pl.InOut[pl.Tensor],
):
    """Quantize M-slabs across all 56 AIV cores into native FP4E2M1X2 and signal Cube per slab."""
    pl.func_attr({"split_aiv": True, "dual_aiv_dispatch": True})
    aiv_id = pl.tile.get_block_idx() * 2 + pl.tile.get_subblock_idx()
    aiv_num = pl.tile.get_block_num() * 2
    slab_tiles = (M_TILE // QUANT_M_TILE) * (K_DIM // QUANT_K_TILE)
    scale_span = QUANT_M_TILE * QUANT_K_SCALE_TILE
    for slab in pl.unroll(M_DIM // M_TILE):
        m_slab_base = slab * (M_TILE // QUANT_M_TILE)
        for wave in pl.range((slab_tiles + aiv_num - 1) // aiv_num):
            local_id = wave * aiv_num + aiv_id
            if local_id < slab_tiles:
                mt_local = local_id // (K_DIM // QUANT_K_TILE)
                kt = local_id % (K_DIM // QUANT_K_TILE)
                mt = m_slab_base + mt_local
                m0 = mt * QUANT_M_TILE
                k0 = kt * QUANT_K_TILE
                k0_packed = kt * QUANT_K_PACKED_TILE
                payload_fp4, scale_tile = quantize_macaq_tile(x, diag, m0, k0)
                a_payload = pl.store(payload_fp4, [m0, k0_packed], a_payload)
                scale_offset = kt * scale_span
                scale_flat = pl.reshape(scale_tile, [1, scale_span])
                a_scale_backing = pl.store(scale_flat, [mt, scale_offset], a_scale_backing)
        pl.system.fence()
        pl.system.syncall(core_type=pl.KernelType.AIV)
        pl.system.set_intra_block(pl.cast(slab % 8, pl.INT32), pipe=pl.PipeType.MTE3)
    return a_payload, a_scale_backing


@pl.jit.incore(level=pl.Level.AIC)
def _macaq_matmul_cube(
    a_payload: pl.Tensor,
    a_scale_backing: pl.Tensor,
    weight_nk: pl.Tensor,
    w_scale_mx: pl.Tensor,
    out: pl.Out[pl.Tensor],
):
    """Consume native FP4E2M1X2 M-slabs across 28 Cube cores with dual accumulators and FIXPIPE BF16 store."""
    a_scale_flat = pl.tensor.view(a_scale_backing, [1, M_DIM * (K_DIM // MX_GROUP)], layout=pl.ND)
    a_scale_all = pl.tensor.view(a_scale_flat, [M_DIM, K_DIM // MX_GROUP], layout=pl.MX_A_ZZ)
    worker = pl.tile.get_block_idx()
    block_num = pl.tile.get_block_num()
    n_blocks = N_DIM // N_TILE
    total_out = (M_DIM // M_TILE) * n_blocks
    last_slab = -1
    for wave in pl.range((total_out + block_num - 1) // block_num):
        tile_id = wave * block_num + worker
        if tile_id < total_out:
            slab = tile_id // n_blocks
            nt = tile_id % n_blocks
            if slab != last_slab:
                pl.system.wait_intra_block(pl.cast(slab % 8, pl.INT32), pipe=pl.PipeType.MTE2)
                last_slab = slab
            m0 = slab * M_TILE
            n0 = nt * N_TILE
            n1 = n0 + N_HALF_TILE
            a0_mat = pl.tile.load(a_payload, [m0, 0], [M_TILE, K_PACKED_TILE], target_memory=pl.Mem.Mat)
            a0 = pl.tile.move(a0_mat, pl.Mem.Left)
            sa0_mat = pl.tile.load(a_scale_all, [m0, 0], [M_TILE, K_SCALE_TILE], target_memory=pl.Mem.Mat)
            sa0 = pl.tile.move(sa0_mat, pl.Mem.LeftScale)
            b0_lo_nk = pl.tile.load(
                weight_nk, [n0, 0], [N_HALF_TILE, K_PACKED_TILE], target_memory=pl.Mem.Mat, cache=W_CACHE
            )
            b0_lo = pl.tile.move(pl.tile.transpose_view(b0_lo_nk), pl.Mem.Right)
            sb0_lo_mat = pl.tile.load(w_scale_mx, [0, n0], [K_SCALE_TILE, N_HALF_TILE], target_memory=pl.Mem.Mat)
            sb0_lo = pl.tile.move(sb0_lo_mat, pl.Mem.RightScale)
            acc0 = pl.matmul_mx(a0, sa0, b0_lo, sb0_lo, acc_phase=pl.AccPhase.Partial)
            b0_hi_nk = pl.tile.load(
                weight_nk, [n1, 0], [N_HALF_TILE, K_PACKED_TILE], target_memory=pl.Mem.Mat, cache=W_CACHE
            )
            b0_hi = pl.tile.move(pl.tile.transpose_view(b0_hi_nk), pl.Mem.Right)
            sb0_hi_mat = pl.tile.load(w_scale_mx, [0, n1], [K_SCALE_TILE, N_HALF_TILE], target_memory=pl.Mem.Mat)
            sb0_hi = pl.tile.move(sb0_hi_mat, pl.Mem.RightScale)
            acc1 = pl.matmul_mx(a0, sa0, b0_hi, sb0_hi, acc_phase=pl.AccPhase.Partial)
            for k0 in pl.pipeline(K_TILE, K_DIM - K_TILE, K_TILE, stage=2):
                k0_p = k0 // 2
                k0_s = k0 // MX_GROUP
                a_mat = pl.tile.load(a_payload, [m0, k0_p], [M_TILE, K_PACKED_TILE], target_memory=pl.Mem.Mat)
                a = pl.tile.move(a_mat, pl.Mem.Left)
                sa_mat = pl.tile.load(a_scale_all, [m0, k0_s], [M_TILE, K_SCALE_TILE], target_memory=pl.Mem.Mat)
                sa = pl.tile.move(sa_mat, pl.Mem.LeftScale)
                b_lo_nk = pl.tile.load(
                    weight_nk, [n0, k0_p], [N_HALF_TILE, K_PACKED_TILE], target_memory=pl.Mem.Mat, cache=W_CACHE
                )
                b_lo = pl.tile.move(pl.tile.transpose_view(b_lo_nk), pl.Mem.Right)
                sb_lo_mat = pl.tile.load(w_scale_mx, [k0_s, n0], [K_SCALE_TILE, N_HALF_TILE], target_memory=pl.Mem.Mat)
                sb_lo = pl.tile.move(sb_lo_mat, pl.Mem.RightScale)
                acc0 = pl.matmul_mx_acc(acc0, a, sa, b_lo, sb_lo, acc_phase=pl.AccPhase.Partial)
                b_hi_nk = pl.tile.load(
                    weight_nk, [n1, k0_p], [N_HALF_TILE, K_PACKED_TILE], target_memory=pl.Mem.Mat, cache=W_CACHE
                )
                b_hi = pl.tile.move(pl.tile.transpose_view(b_hi_nk), pl.Mem.Right)
                sb_hi_mat = pl.tile.load(w_scale_mx, [k0_s, n1], [K_SCALE_TILE, N_HALF_TILE], target_memory=pl.Mem.Mat)
                sb_hi = pl.tile.move(sb_hi_mat, pl.Mem.RightScale)
                acc1 = pl.matmul_mx_acc(acc1, a, sa, b_hi, sb_hi, acc_phase=pl.AccPhase.Partial)
            k_last = K_DIM - K_TILE
            k_last_p = k_last // 2
            k_last_s = k_last // MX_GROUP
            a_last_mat = pl.tile.load(a_payload, [m0, k_last_p], [M_TILE, K_PACKED_TILE], target_memory=pl.Mem.Mat)
            a_last = pl.tile.move(a_last_mat, pl.Mem.Left)
            sa_last_mat = pl.tile.load(a_scale_all, [m0, k_last_s], [M_TILE, K_SCALE_TILE], target_memory=pl.Mem.Mat)
            sa_last = pl.tile.move(sa_last_mat, pl.Mem.LeftScale)
            b_last_lo_nk = pl.tile.load(
                weight_nk, [n0, k_last_p], [N_HALF_TILE, K_PACKED_TILE], target_memory=pl.Mem.Mat, cache=W_CACHE
            )
            b_last_lo = pl.tile.move(pl.tile.transpose_view(b_last_lo_nk), pl.Mem.Right)
            sb_last_lo_mat = pl.tile.load(
                w_scale_mx, [k_last_s, n0], [K_SCALE_TILE, N_HALF_TILE], target_memory=pl.Mem.Mat
            )
            sb_last_lo = pl.tile.move(sb_last_lo_mat, pl.Mem.RightScale)
            acc0 = pl.matmul_mx_acc(acc0, a_last, sa_last, b_last_lo, sb_last_lo, acc_phase=pl.AccPhase.Final)
            out = pl.store(acc0, [m0, n0], out, st_phase=pl.STPhase.Final)
            b_last_hi_nk = pl.tile.load(
                weight_nk, [n1, k_last_p], [N_HALF_TILE, K_PACKED_TILE], target_memory=pl.Mem.Mat, cache=W_CACHE
            )
            b_last_hi = pl.tile.move(pl.tile.transpose_view(b_last_hi_nk), pl.Mem.Right)
            sb_last_hi_mat = pl.tile.load(
                w_scale_mx, [k_last_s, n1], [K_SCALE_TILE, N_HALF_TILE], target_memory=pl.Mem.Mat
            )
            sb_last_hi = pl.tile.move(sb_last_hi_mat, pl.Mem.RightScale)
            acc1 = pl.matmul_mx_acc(acc1, a_last, sa_last, b_last_hi, sb_last_hi, acc_phase=pl.AccPhase.Final)
            out = pl.store(acc1, [m0, n1], out, st_phase=pl.STPhase.Final)
    return out


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _macaq_core_group(
    x: pl.Tensor,
    diag: pl.Tensor,
    weight_nk: pl.Tensor,
    w_scale_mx: pl.Tensor,
    a_payload: pl.InOut[pl.Tensor],
    a_scale_backing: pl.InOut[pl.Tensor],
    out: pl.Out[pl.Tensor],
):
    out = _macaq_matmul_cube(a_payload, a_scale_backing, weight_nk, w_scale_mx, out)
    a_payload, a_scale_backing = _macaq_quant_vector(x, diag, a_payload, a_scale_backing)
    return a_payload, a_scale_backing, out


@pl.jit
def macaq_w4a4(
    x: pl.Tensor[[M_DIM, K_DIM], pl.BF16],
    diag: pl.Tensor[[1, K_DIM], pl.BF16],
    weight: pl.Tensor[[N_DIM, K_DIM // 2], pl.FP4E2M1X2],
    weight_scale: pl.Tensor[[K_DIM // MX_GROUP, N_DIM], pl.FP8E8M0, pl.MX_B_NN],
    out: pl.Out[pl.Tensor[[M_DIM, N_DIM], pl.BF16]],
):
    """Run fused native-FP4 MACaQ W4A4 projection: y = ((x * diag) @ H_32)_mxfp4 @ weight_mxfp4^T."""
    a_payload = pl.create_tensor([M_DIM, K_DIM // 2], dtype=pl.FP4E2M1X2)
    a_scale_backing = pl.create_tensor([M_DIM // QUANT_M_TILE, QUANT_M_TILE * (K_DIM // MX_GROUP)], dtype=pl.FP8E8M0)
    with pl.spmd(pl.system.available_cluster_count(), sync_start=True, name_hint="macaq_w4a4_native_fp4"):
        a_payload, a_scale_backing, out = _macaq_core_group(
            x, diag, weight, weight_scale,
            a_payload, a_scale_backing,
            out,
        )
    return out


def _fwht_32_ref(values):
    import torch

    cur = values.float().reshape(-1, MX_GROUP)
    for stride in (1, 2, 4, 8, 16):
        cur = cur.reshape(-1, MX_GROUP // (2 * stride), 2, stride)
        a, b = cur[:, :, 0, :], cur[:, :, 1, :]
        cur = torch.stack((a + b, a - b), dim=2).reshape(-1, MX_GROUP)
    return (cur * HADAMARD_SCALE).reshape(values.shape).to(torch.bfloat16)


def _quantize_mxfp4_codes_ref(values):
    import torch

    e2m1_grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
    order = torch.tensor([0, 2, 4, 6, 1, 3, 5, 7], dtype=torch.long)
    grouped = values.float().reshape(-1, MX_GROUP)
    amax = grouped.abs().amax(dim=-1, keepdim=True).clamp_min(SCALE_FLOOR)
    exp = (torch.floor(torch.log2(amax)) - 2.0 + 127.0).clamp(0.0, 254.0).to(torch.int32)
    scale = torch.exp2(exp.to(torch.float32) - 127.0)
    norm = grouped / scale
    distance = (norm.abs().unsqueeze(-1) - e2m1_grid).abs()
    mag_code = order[distance[..., order].argmin(dim=-1)]
    sign_code = torch.signbit(norm).to(torch.uint8) << 3
    codes = (mag_code.to(torch.uint8) | sign_code).reshape(values.shape)
    packed = codes[..., 0::2] | (codes[..., 1::2] << 4)
    q_val = torch.where(torch.signbit(norm), -e2m1_grid[mag_code], e2m1_grid[mag_code]).reshape(values.shape)
    exp_shape = values.shape[:-1] + (values.shape[-1] // MX_GROUP,)
    return packed, q_val, exp.to(torch.uint8).reshape(exp_shape)


def _decode_fp4_e2m1(packed):
    import torch

    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
    )
    raw = packed.view(torch.uint8)
    codes = torch.stack((raw & 15, raw >> 4), dim=-1).flatten(-2).long()
    return lut[codes]


def _pack_mx_b_scale(scale):
    k_groups, n_dim = scale.shape
    packed = scale.reshape(k_groups // 2, 2, n_dim // 16, 16).permute(2, 0, 3, 1)
    return packed.contiguous().reshape(k_groups, n_dim)


def _unpack_mx_b_scale(scale):
    k_groups, n_dim = scale.shape
    logical = scale.reshape(n_dim // 16, k_groups // 2, 16, 2).permute(1, 3, 0, 2)
    return logical.contiguous().reshape(k_groups, n_dim)


def build_tensor_specs(
    m_dim: int = M_DIM,
    k_dim: int = K_DIM,
    n_dim: int = N_DIM,
):
    import torch
    from golden import TensorSpec

    torch.manual_seed(0)
    w_raw = torch.randn(n_dim, k_dim, dtype=torch.bfloat16) * 0.25
    w_packed, _w_q, w_exp = _quantize_mxfp4_codes_ref(w_raw)
    w_fp4 = w_packed.view(torch.float4_e2m1fn_x2)
    w_scale_e8m0 = _pack_mx_b_scale(w_exp.t().contiguous()).view(torch.float8_e8m0fnu)

    def init_x():
        return torch.randn(m_dim, k_dim, dtype=torch.bfloat16) * 0.25

    def init_diag():
        return torch.randn(1, k_dim, dtype=torch.bfloat16) * 0.25 + 1.0

    return [
        TensorSpec("x", [m_dim, k_dim], torch.bfloat16, init_value=init_x),
        TensorSpec("diag", [1, k_dim], torch.bfloat16, init_value=init_diag),
        TensorSpec("weight", [n_dim, k_dim // 2], torch.float4_e2m1fn_x2, init_value=lambda: w_fp4),
        TensorSpec("weight_scale", [k_dim // MX_GROUP, n_dim], torch.float8_e8m0fnu, init_value=lambda: w_scale_e8m0),
        TensorSpec("out", [m_dim, n_dim], torch.bfloat16),
    ]


def golden_macaq_w4a4(tensors):
    import torch

    x = tensors["x"].float()
    diag = tensors["diag"].float()
    rotated = _fwht_32_ref(x * diag)
    _a_p, a_q, a_exp = _quantize_mxfp4_codes_ref(rotated)
    a_scale = torch.exp2(a_exp.to(torch.float32) - 127.0).repeat_interleave(MX_GROUP, dim=-1)
    a_deq = a_q * a_scale
    w_q = _decode_fp4_e2m1(tensors["weight"]).t().contiguous()
    w_scale = torch.exp2(_unpack_mx_b_scale(tensors["weight_scale"].view(torch.uint8)).to(torch.float32) - 127.0)
    w_deq = w_q * w_scale.repeat_interleave(MX_GROUP, dim=0)
    tensors["out"][:] = (a_deq @ w_deq).to(torch.bfloat16)


if __name__ == "__main__":
    import argparse
    from golden import run

    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a5"], default="a5")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--enable-chip-swimlane", type=int, nargs="?", const=1, default=0, choices=range(5))
    args = parser.parse_args()

    result = run(
        fn=macaq_w4a4,
        specs=build_tensor_specs(),
        golden_fn=golden_macaq_w4a4,
        config=dict(
            backend_type=args.backend_type,
            execution_mode=args.execution_mode,
            device_id=args.device,
            enable_chip_swimlane=args.enable_chip_swimlane,
        ),
        rtol=2e-2,
        atol=2e-2,
    )
    if not result.passed:
        if result.error:
            print(result.error)
        raise SystemExit(1)
