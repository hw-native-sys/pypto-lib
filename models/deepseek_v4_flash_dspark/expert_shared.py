# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""DeepSeek-V4 MoE shared expert compute (decode, EP single-card).

Split out of ``expert_routed.py``: only the shared-expert FFN path lives here.
The routed local experts are computed by ``expert_routed.py``; both kernels
are composed inside ``prefill_moe.py`` and ``decode_moe.py``.

The shared expert reuses the per-token INT8 quant already produced by
``gate`` (``x_norm_i8`` + ``x_norm_scale``) — the same INT8 view
that ``dispatch`` packs for the routed path. This avoids a second
amax+rescale of the same tokens.
"""


from math import gcd

import pypto.language as pl

from config import (FLASH as M, MOE_TOKENS, INT8_SCALE_MAX, INT8_AMAX_EPS)


# model config
T = MOE_TOKENS
D = M.hidden_size
MOE_INTER = M.moe_intermediate_size
SWIGLU_LIMIT = M.swiglu_limit

# tiling
SH_M_TILE = 128 if T % 128 == 0 else (max(16, gcd(T, 64)) if T > 64 else 64)
SH_ROW_PAD = 8
T_PAD = ((T + SH_M_TILE - 1) // SH_M_TILE) * SH_M_TILE
SH_VALID_M = T if T < SH_M_TILE else SH_M_TILE
SH_ROWS_PER_BLOCK = gcd(SH_ROW_PAD, SH_VALID_M, T)
N_MTILES = T_PAD // SH_M_TILE
assert SH_VALID_M % SH_ROWS_PER_BLOCK == 0

K_TILE = 512
INTER_K = 512
MM_INTER_TILE = 128
SH_MM_BLOCKS = 16 if SH_M_TILE == 128 else 8
ACT_INTER_TILE = 1024
D_OUT_TILE = 128 if SH_M_TILE == 128 or T % SH_M_TILE != 0 else 256
W2_PIPE_SLOTS = 1 if SH_M_TILE == 128 else 2
W2_INNER = 2
# h_tile_i8 stores use a whole number of a2a3 512-byte L2 cache lines.
QUANT_TILE = 2048


@pl.jit.inline
def expert_shared_tile(
    x_local_i8: pl.Tensor[[T, D], pl.INT8],
    x_local_scale_dq: pl.Tensor[[T, 1], pl.FP32],
    shared_w1: pl.Tensor[[MOE_INTER, D], pl.INT8, pl.NZ],
    shared_w1_scale: pl.Tensor[[MOE_INTER], pl.FP32],
    shared_w3: pl.Tensor[[MOE_INTER, D], pl.INT8, pl.NZ],
    shared_w3_scale: pl.Tensor[[MOE_INTER], pl.FP32],
    shared_w2: pl.Tensor[[D, MOE_INTER], pl.INT8, pl.NZ],
    shared_w2_scale: pl.Tensor[[D], pl.FP32],
    sh: pl.Out[pl.Tensor[[T, D], pl.BF16]],
    M_ROWS: pl.constexpr,
    VALID_M: pl.constexpr,
    M_TILES: pl.constexpr,
):
    # One M-tile of M_ROWS rows per iteration.
    for mt in pl.parallel(M_TILES):
        ts0 = mt * M_ROWS
        valid_m = VALID_M
        if T > M_ROWS and T % M_ROWS != 0:
            valid_m = pl.min(M_ROWS, T - ts0)

        gate_i32 = pl.create_tensor([M_ROWS, MOE_INTER], dtype=pl.INT32)
        up_i32 = pl.create_tensor([M_ROWS, MOE_INTER], dtype=pl.INT32)

        # Paired gate/up projections with a shared input tile.
        for nb_idx in pl.spmd(SH_MM_BLOCKS, name_hint="sh_gate_up_mm", allow_early_resolve=True):
            for ng in pl.range(nb_idx, MOE_INTER // MM_INTER_TILE, SH_MM_BLOCKS):
                n0 = ng * MM_INTER_TILE
                xs_first = pl.slice(x_local_i8, [M_ROWS, K_TILE], [ts0, 0], valid_shape=[valid_m, K_TILE])
                sw1_first = shared_w1[n0 : n0 + MM_INTER_TILE, 0:K_TILE]
                sw3_first = shared_w3[n0 : n0 + MM_INTER_TILE, 0:K_TILE]
                gate_acc = pl.matmul(xs_first, sw1_first, b_trans=True, out_dtype=pl.INT32)
                up_acc = pl.matmul(xs_first, sw3_first, b_trans=True, out_dtype=pl.INT32)
                for k0 in pl.pipeline(K_TILE, D, K_TILE, stage=2):
                    xs_k = pl.slice(x_local_i8, [M_ROWS, K_TILE], [ts0, k0], valid_shape=[valid_m, K_TILE])
                    sw1_k = shared_w1[n0 : n0 + MM_INTER_TILE, k0 : k0 + K_TILE]
                    sw3_k = shared_w3[n0 : n0 + MM_INTER_TILE, k0 : k0 + K_TILE]
                    gate_acc = pl.matmul_acc(gate_acc, xs_k, sw1_k, b_trans=True)
                    up_acc = pl.matmul_acc(up_acc, xs_k, sw3_k, b_trans=True)
                gate_i32[:, n0 : n0 + MM_INTER_TILE] = gate_acc
                up_i32[:, n0 : n0 + MM_INTER_TILE] = up_acc

        # Each AIV block owns SH_ROWS_PER_BLOCK rows across the intermediate axis.
        # Activation, row-amax, scale, and requant share one task.
        h_tile_fp32 = pl.create_tensor([M_ROWS, MOE_INTER], dtype=pl.FP32)
        h_tile_i8 = pl.create_tensor([M_ROWS, MOE_INTER], dtype=pl.INT8)
        h_tile_scale_dq = pl.create_tensor(
            [M_ROWS, SH_ROW_PAD], dtype=pl.FP32, manual_dep=True
        )
        for init_block in pl.spmd(M_ROWS // 16, name_hint="sh_h_tile_i8_init"):
            init_row = init_block * 16
            h_tile_i8[init_row : init_row + 16, :] = pl.cast(
                pl.full([16, MOE_INTER], dtype=pl.FP16, value=0.0),
                target_type=pl.INT8,
                mode="trunc",
            )
        for row_block in pl.spmd(
            valid_m // SH_ROWS_PER_BLOCK,
            name_hint="sh_gate_up_act_q",
            allow_early_resolve=True,
        ):
            row0 = row_block * SH_ROWS_PER_BLOCK
            x_scale = pl.slice(
                x_local_scale_dq,
                [SH_ROW_PAD, 1],
                [ts0 + row0, 0],
                valid_shape=[SH_ROWS_PER_BLOCK, 1],
            )
            row_amax = pl.set_validshape(
                pl.full(
                    [1, SH_ROW_PAD],
                    dtype=pl.FP32,
                    value=INT8_AMAX_EPS,
                ),
                1,
                SH_ROWS_PER_BLOCK,
            )
            for part in pl.pipeline(0, MOE_INTER // ACT_INTER_TILE, stage=1):
                n0 = part * ACT_INTER_TILE
                gate_rows_i32 = pl.slice(
                    gate_i32,
                    [SH_ROW_PAD, ACT_INTER_TILE],
                    [row0, n0],
                    valid_shape=[SH_ROWS_PER_BLOCK, ACT_INTER_TILE],
                )
                up_rows_i32 = pl.slice(
                    up_i32,
                    [SH_ROW_PAD, ACT_INTER_TILE],
                    [row0, n0],
                    valid_shape=[SH_ROWS_PER_BLOCK, ACT_INTER_TILE],
                )
                w1_scale = pl.reshape(
                    shared_w1_scale[n0 : n0 + ACT_INTER_TILE],
                    [1, ACT_INTER_TILE],
                )
                w3_scale = pl.reshape(
                    shared_w3_scale[n0 : n0 + ACT_INTER_TILE],
                    [1, ACT_INTER_TILE],
                )
                gate_fp32 = pl.cast(
                    gate_rows_i32, target_type=pl.FP32, mode="none"
                )
                up_fp32 = pl.cast(
                    up_rows_i32, target_type=pl.FP32, mode="none"
                )
                gate_fp32 = pl.col_expand_mul(
                    pl.row_expand_mul(gate_fp32, x_scale), w1_scale
                )
                up_fp32 = pl.col_expand_mul(
                    pl.row_expand_mul(up_fp32, x_scale), w3_scale
                )
                if SWIGLU_LIMIT > 0.0:
                    gate_fp32 = pl.minimum(gate_fp32, SWIGLU_LIMIT)
                    up_fp32 = pl.maximum(
                        pl.minimum(up_fp32, SWIGLU_LIMIT), -SWIGLU_LIMIT
                    )
                sigmoid = pl.recip(pl.add(pl.exp(pl.neg(gate_fp32)), 1.0))
                gated = pl.mul(pl.mul(gate_fp32, sigmoid), up_fp32)
                chunk_amax = pl.set_validshape(
                    pl.reshape(pl.row_max(pl.abs(gated)), [1, SH_ROW_PAD]),
                    1,
                    SH_ROWS_PER_BLOCK,
                )
                row_amax = pl.maximum(row_amax, chunk_amax)
                h_tile_fp32[
                    row0 : row0 + SH_ROWS_PER_BLOCK,
                    n0 : n0 + ACT_INTER_TILE,
                ] = gated[0:SH_ROWS_PER_BLOCK, :]

            scale_num = pl.set_validshape(
                pl.full(
                    [1, SH_ROW_PAD],
                    dtype=pl.FP32,
                    value=INT8_SCALE_MAX,
                ),
                1,
                SH_ROWS_PER_BLOCK,
            )
            row_scale_q = pl.div(scale_num, row_amax)
            row_scale_q_col = pl.set_validshape(
                pl.reshape(row_scale_q, [SH_ROW_PAD, 1]),
                SH_ROWS_PER_BLOCK,
                1,
            )
            row_scale_dq_col = pl.set_validshape(
                pl.reshape(pl.recip(row_scale_q), [SH_ROW_PAD, 1]),
                SH_ROWS_PER_BLOCK,
                1,
            )
            row_scale_dq = pl.row_expand(
                pl.set_validshape(
                    pl.full(
                        [SH_ROW_PAD, SH_ROW_PAD], dtype=pl.FP32, value=0.0
                    ),
                    SH_ROWS_PER_BLOCK,
                    SH_ROW_PAD,
                ),
                row_scale_dq_col,
            )
            h_tile_scale_dq[
                row0 : row0 + SH_ROWS_PER_BLOCK, :
            ] = row_scale_dq[0:SH_ROWS_PER_BLOCK, :]
            for q_idx in pl.pipeline(0, MOE_INTER // QUANT_TILE, stage=1):
                k0 = q_idx * QUANT_TILE
                h_fp32 = pl.slice(
                    h_tile_fp32,
                    [SH_ROW_PAD, QUANT_TILE],
                    [row0, k0],
                    valid_shape=[SH_ROWS_PER_BLOCK, QUANT_TILE],
                )
                h_scaled = pl.row_expand_mul(h_fp32, row_scale_q_col)
                h_i32 = pl.cast(h_scaled, target_type=pl.INT32, mode="rint")
                h_fp16 = pl.cast(h_i32, target_type=pl.FP16, mode="round")
                h_tile_i8[
                    row0 : row0 + SH_ROWS_PER_BLOCK,
                    k0 : k0 + QUANT_TILE,
                ] = pl.cast(h_fp16, target_type=pl.INT8, mode="trunc")[
                    0:SH_ROWS_PER_BLOCK, :
                ]

        # W2 matmul, dequantization, and BF16 output.
        for db_idx in pl.spmd(
            D // (W2_INNER * D_OUT_TILE),
            name_hint="sh_w2_mm",
            allow_early_resolve=True,
            optimizations=[pl.cross_core_slot(slot_num=W2_PIPE_SLOTS)],
        ):
            d_base = db_idx * (W2_INNER * D_OUT_TILE)
            for dg in pl.range(W2_INNER):
                d0 = d_base + dg * D_OUT_TILE
                y_acc = pl.create_tensor([M_ROWS, D_OUT_TILE], dtype=pl.INT32)
                for k0 in pl.pipeline(0, MOE_INTER, INTER_K, stage=2):
                    hs_k = h_tile_i8[:, k0 : k0 + INTER_K]
                    sw2_k = shared_w2[
                        d0 : d0 + D_OUT_TILE, k0 : k0 + INTER_K
                    ]
                    y_acc = pl.matmul_acc(y_acc, hs_k, sw2_k, b_trans=True, init_cond=(k0 == 0))
                if T % M_ROWS == 0:
                    for lane in pl.split_aiv(2, mode=pl.SplitMode.UP_DOWN):
                        y_shard = pl.aiv_shard(y_acc)
                        row = lane * (M_ROWS // 2)
                        out_row = ts0 + row
                        h_scale = pl.row_max(h_tile_scale_dq[row : row + M_ROWS // 2, :])
                        w2_scale = pl.reshape(shared_w2_scale[d0 : d0 + D_OUT_TILE], [1, D_OUT_TILE])
                        y_fp32 = pl.cast(y_shard, target_type=pl.FP32, mode="none")
                        y_scaled = pl.row_expand_mul(y_fp32, h_scale)
                        y_dequant = pl.col_expand_mul(y_scaled, w2_scale)
                        y_bf16 = pl.cast(y_dequant, target_type=pl.BF16, mode="rint")
                        sh[out_row : out_row + M_ROWS // 2, d0 : d0 + D_OUT_TILE] = y_bf16
                else:
                    h_scale_full = pl.row_max(h_tile_scale_dq[:, :])
                    w2_scale_full = pl.reshape(shared_w2_scale[d0 : d0 + D_OUT_TILE], [1, D_OUT_TILE])
                    y_fp32_full = pl.cast(y_acc, target_type=pl.FP32, mode="none")
                    y_scaled_full = pl.row_expand_mul(y_fp32_full, h_scale_full)
                    y_dequant_full = pl.col_expand_mul(y_scaled_full, w2_scale_full)
                    y_bf16_full = pl.cast(y_dequant_full, target_type=pl.BF16, mode="rint")
                    if T > M_ROWS:
                        y_valid = pl.slice(y_bf16_full, [M_ROWS, D_OUT_TILE], [0, 0], valid_shape=[valid_m, D_OUT_TILE])
                        sh = pl.assemble(sh, y_valid, [ts0, d0])
                    else:
                        sh[ts0 : ts0 + VALID_M, d0 : d0 + D_OUT_TILE] = y_bf16_full[0:VALID_M, :]

    # The @pl.inline parser requires inline call expressions to have a return
    # value; sh is convenient because it's already pl.Out.
    return sh


def _expert_shared(
    x_local_i8: pl.Tensor[[T, D], pl.INT8],
    x_local_scale_dq: pl.Tensor[[T, 1], pl.FP32],
    shared_w1: pl.Tensor[[MOE_INTER, D], pl.INT8, pl.NZ],
    shared_w1_scale: pl.Tensor[[MOE_INTER], pl.FP32],
    shared_w3: pl.Tensor[[MOE_INTER, D], pl.INT8, pl.NZ],
    shared_w3_scale: pl.Tensor[[MOE_INTER], pl.FP32],
    shared_w2: pl.Tensor[[D, MOE_INTER], pl.INT8, pl.NZ],
    shared_w2_scale: pl.Tensor[[D], pl.FP32],
    sh: pl.Out[pl.Tensor[[T, D], pl.BF16]],
):
    return expert_shared_tile(
        x_local_i8, x_local_scale_dq, shared_w1, shared_w1_scale, shared_w3,
        shared_w3_scale, shared_w2, shared_w2_scale, sh, SH_M_TILE, SH_VALID_M, N_MTILES,
    )


expert_shared = pl.jit.inline(_expert_shared)
expert_shared_test = pl.jit(_expert_shared)


def golden_expert_shared(tensors):
    """Torch reference for the shared expert.

    Input is the per-token INT8 quant produced by gate (shared with
    dispatch / routed expert); we dequant inside to match the kernel's
    dequant-then-matmul pattern. The shared weights arrive in FRACTAL_NZ
    order, as the kernel declares them."""
    from utils import int8_quant_per_row, unpack_nz
    import torch
    import torch.nn.functional as F

    def dequant_w(w_i8, w_scale):
        return unpack_nz(w_i8).to(torch.float32) * w_scale.unsqueeze(-1)

    x_local_i8 = tensors["x_local_i8"]                       # [T, D] int8
    x_local_scale_dq = tensors["x_local_scale_dq"].float()   # [T, 1]
    x_local = x_local_i8.float() * x_local_scale_dq
    sw1 = dequant_w(tensors["shared_w1"], tensors["shared_w1_scale"].float())
    sw3 = dequant_w(tensors["shared_w3"], tensors["shared_w3_scale"].float())
    sw2 = dequant_w(tensors["shared_w2"], tensors["shared_w2_scale"].float())

    sh_gate = x_local @ sw1.T
    sh_up = x_local @ sw3.T
    if SWIGLU_LIMIT > 0:
        sh_gate = sh_gate.clamp(max=SWIGLU_LIMIT)
        sh_up = sh_up.clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
    sh_h = F.silu(sh_gate) * sh_up
    sh_h_i8, sh_h_sd = int8_quant_per_row(sh_h)
    sh_h = sh_h_i8.float() * sh_h_sd
    sh = sh_h @ sw2.T

    tensors["sh"][:] = sh.to(torch.bfloat16)


def gen_shared_weight(shape, dequant_std, chan_cv):
    """Synthesize a shared-expert per-channel-symmetric INT8 weight + FP32 scale by
    simulating the real DeepSeek-V4-Flash MXFP8 shared-expert quant grid (e4m3, 128x128-block
    E8M0 scale), then re-quantizing per-output-channel. Unlike routed (MXFP4 -> ~37 discrete
    levels), shared stays near-Gaussian (~200 levels). The coarse 128-block scale does NOT
    flatten the real per-output-channel magnitude spread, so ``chan_cv`` (log-space source-gain
    std) injects it to reproduce the real INT8 scale CV (~0.5 gate/up, ~0.35 down). Per-output-
    channel INT8 is scale-invariant, so the grid sets the level shape and ``dequant_std`` only
    sets the absolute scale magnitude. (routed experts use a different grid -- see
    expert_routed.gen_routed_weight.)

    ``shape`` last dim = reduction (in) dim; leading dims map to the per-output-channel
    scale shape ([out, in] -> scale [out]). The returned INT8 weight comes back in
    FRACTAL_NZ order, matching what the kernel declares; the golden reads it back through
    ``unpack_nz``.
    """
    import torch

    from utils import pack_nz

    FP8_MAX, TINY = 448.0, 1e-20

    def sim_fp8(W, block=128):   # e4m3 + 128x128-block E8M0 (round-up) scale on (out, in)
        out, inn = W.shape
        Wb = W.reshape(out // block, block, inn // block, block)
        scale = torch.exp2(torch.ceil(torch.log2((Wb.abs().amax(dim=(1, 3), keepdim=True) / FP8_MAX).clamp_min(TINY))))
        q = (Wb / scale).to(torch.float8_e4m3fn).float() * scale
        return q.reshape(out, inn)

    W = torch.randn(*shape) * torch.exp(chan_cv * torch.randn(*shape[:-1], 1))  # per-channel gain
    Wq = sim_fp8(W)
    amax = Wq.abs().amax(dim=-1, keepdim=True).clamp_min(INT8_AMAX_EPS)
    scale = amax / INT8_SCALE_MAX
    w_i8 = torch.round(Wq / scale).clamp_(-INT8_SCALE_MAX, INT8_SCALE_MAX).to(torch.int8)
    scale = (scale * (dequant_std / (w_i8.float() * scale).std())).squeeze(-1).float()
    return pack_nz(w_i8), scale


def build_tensor_specs():
    from utils import int8_quant_per_row
    import torch
    from golden import TensorSpec

    # Pre-quantize x_local once so the i8 / scale specs see consistent values
    # (mirrors what gate produces in the full pipeline).
    x_local_bf16 = torch.randn(T, D, dtype=torch.bfloat16)
    x_local_i8_pre, x_local_sd_pre = int8_quant_per_row(x_local_bf16)

    # Synthesize (int8, per-channel scale) by simulating the real MXFP8 shared-expert
    # quant grid (gen_shared_weight). chan_cv reproduces the real per-output-channel scale
    # CV (~0.5 gate/up, ~0.35 down) the coarse FP8 block scale leaves behind.
    SHARED_DEQUANT_STD = {"w1": 1.71e-2, "w2": 1.68e-2, "w3": 1.70e-2}
    sw1_i8, sw1_s = gen_shared_weight((MOE_INTER, D), SHARED_DEQUANT_STD["w1"], chan_cv=0.50)
    sw3_i8, sw3_s = gen_shared_weight((MOE_INTER, D), SHARED_DEQUANT_STD["w3"], chan_cv=0.50)
    sw2_i8, sw2_s = gen_shared_weight((D, MOE_INTER), SHARED_DEQUANT_STD["w2"], chan_cv=0.33)

    return [
        TensorSpec("x_local_i8", [T, D], torch.int8, init_value=lambda: x_local_i8_pre),
        TensorSpec("x_local_scale_dq", [T, 1], torch.float32, init_value=lambda: x_local_sd_pre.float()),
        TensorSpec("shared_w1", [MOE_INTER, D], torch.int8, init_value=lambda: sw1_i8),
        TensorSpec("shared_w1_scale", [MOE_INTER], torch.float32, init_value=lambda: sw1_s),
        TensorSpec("shared_w3", [MOE_INTER, D], torch.int8, init_value=lambda: sw3_i8),
        TensorSpec("shared_w3_scale", [MOE_INTER], torch.float32, init_value=lambda: sw3_s),
        TensorSpec("shared_w2", [D, MOE_INTER], torch.int8, init_value=lambda: sw2_i8),
        TensorSpec("shared_w2_scale", [D], torch.float32, init_value=lambda: sw2_s),
        TensorSpec("sh", [T, D], torch.bfloat16),
    ]


if __name__ == "__main__":
    import argparse
    from golden import ratio_reldiff, run

    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a2a3", "a5"], default="a2a3")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--enable-chip-swimlane", type=int, nargs="?", const=1, default=0, choices=range(5))
    parser.add_argument("--dump-passes", action="store_true", default=False)
    parser.add_argument("--save-data", action="store_true", default=False)
    parser.add_argument("--golden-data", type=str, default=None)
    args = parser.parse_args()

    result = run(
        fn=expert_shared_test,
        specs=build_tensor_specs(),
        golden_fn=golden_expert_shared,
        save_data=args.save_data,
        golden_data=args.golden_data,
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
            # BF16 sh, ~1 ULP. Gen weights reproduce real(L21): 0.01% vs 0.004% of points > 1e-3.
            "sh": ratio_reldiff(diff_thd=2e-3, pct_thd=0.01),
        },
    )
    if not result.passed:
        if result.error:
            print(result.error)
        raise SystemExit(1)
