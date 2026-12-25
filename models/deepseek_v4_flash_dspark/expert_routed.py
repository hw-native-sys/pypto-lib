# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""DeepSeek-V4 MoE routed expert: gate/up matmul, SwiGLU, requant, W2, output scaling."""


from types import SimpleNamespace

from config import HBG_PROGRAM_CONTEXT_LIMIT, NATIVE_SINGLE_REQUEST_HBG
import pypto.language as pl

from config import (FLASH as M, DECODE_BATCH, DECODE_SEQ, INT8_SCALE_MAX, INT8_AMAX_EPS,
                    EP, RECV_MAX, MOE_TOKENS)


# model config
B = DECODE_BATCH
S = DECODE_SEQ
T = B * S
D = M.hidden_size
MOE_INTER = M.moe_intermediate_size
SWIGLU_LIMIT = M.swiglu_limit

# EP layout / recv buffers (single-card view: kernel only sees the local shard)
N_LOCAL_EXPERTS = M.n_routed_experts // EP

# The standalone grouped case specializes the same kernels to two four-expert groups.
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a2a3", "a5"], default="a2a3")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--enable-chip-swimlane", type=int, nargs="?", const=1, default=0, choices=range(5))
    parser.add_argument("--dump-passes", action="store_true", default=False)
    parser.add_argument("--case", choices=["all", "random", "boundaries", "grouped-medium"], default="all")
    args = parser.parse_args()
    if args.case == "grouped-medium":
        MOE_TOKENS = 32
        N_LOCAL_EXPERTS = 8
        RECV_MAX = 64

# tiling
RECV_TILE = 16 if MOE_TOKENS <= 8 else (128 if RECV_MAX % 128 == 0 else 64)
W2_EXPERT_ROWS = (MOE_TOKENS * M.num_experts_per_tok + N_LOCAL_EXPERTS - 1) // N_LOCAL_EXPERTS
INTER_K = 256 if W2_EXPERT_ROWS >= 2 * RECV_TILE else 512
MM_INTER_TILE = 256
MM_GATE_INNER = 2
ACT_INTER_TILE = MOE_INTER // 2
D_OUT_TILE = 512 if W2_EXPERT_ROWS >= 2 * RECV_TILE else 256
QUANT_ROW_TILE = 8
D_OUT_TILE_ACT = 512 if MOE_TOKENS <= 8 else (128 if RECV_TILE == 128 else 256)
W2_INNER = 2
W2_ACT_INNER = 8
ZERO_D_TILE = 512 if RECV_TILE == 128 else 1024
ZERO_WORKERS = 40
TILES_PER_EXPERT = RECV_MAX // RECV_TILE
EXPERT_GROUP_TILE = 4 if N_LOCAL_EXPERTS % 4 == 0 else (2 if N_LOCAL_EXPERTS % 2 == 0 else 1)
TAIL_TILE = 32 if RECV_TILE == 64 else min(64, RECV_TILE)
TAIL_INTER_K = 256 if W2_EXPERT_ROWS >= 2 * TAIL_TILE else 512
TAIL_D_OUT_TILE = 512 if W2_EXPERT_ROWS >= 2 * TAIL_TILE else 256
TAIL_D_OUT_TILE_ACT = 512 if MOE_TOKENS <= 8 else 256

MID_TILE = 48 if RECV_TILE == 64 else TAIL_TILE
MID_K_TILE = 256 if W2_EXPERT_ROWS >= 2 * MID_TILE else 512
MID_D_TILE = 512 if W2_EXPERT_ROWS >= 2 * MID_TILE else 256
MID_D_ACT_TILE = 512 if MOE_TOKENS <= 8 else 256

assert RECV_MAX % RECV_TILE == 0, "RECV_MAX must be a whole number of RECV_TILE row-tiles"

EXPERT_GROUP_TILE = 1

W2_ACT_INNER = min(W2_ACT_INNER, 4)
EXPERT_GROUP_TILE = 1


@pl.jit.incore
def _gate_up_python(
    x: pl.Tensor,
    w1: pl.Tensor[[N_LOCAL_EXPERTS, MOE_INTER, D], pl.INT8, pl.NZ],
    w3: pl.Tensor[[N_LOCAL_EXPERTS, MOE_INTER, D], pl.INT8, pl.NZ],
    gate: pl.Out[pl.Tensor],
    up: pl.Out[pl.Tensor],
    row: pl.Scalar[pl.INDEX],
    expert: pl.Scalar[pl.INDEX],
    ROW_TILE: pl.constexpr,
    GROUP_TILE: pl.constexpr,
    STREAM_WEIGHTS: pl.constexpr,
) -> tuple[pl.Tensor, pl.Tensor]:
    group = pl.tile.get_block_idx() // 4
    out_row = group * ROW_TILE
    if GROUP_TILE > 1:
        expert = expert + group
        row = row + group * RECV_MAX
    if ROW_TILE <= 64:
        block = pl.tile.get_block_idx() % 4
        x_full = pl.load(x, [row, 0], [ROW_TILE, D], target_memory=pl.Mem.Mat)
        gate_acc = pl.create_tile([ROW_TILE, 128], dtype=pl.INT32, target_memory=pl.Mem.Acc)
        up_acc = pl.create_tile([ROW_TILE, 128], dtype=pl.INT32, target_memory=pl.Mem.Acc)
        for panel in pl.pipeline(4 * (D // 512), stage=2):
            n0 = block * 512 + (panel // (D // 512)) * 128
            k0 = (panel % (D // 512)) * 512
            if STREAM_WEIGHTS:
                gate_l1 = pl.load(w1, [expert, n0, k0], [1, 128, 512], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.BYPASS)
                up_l1 = pl.load(w3, [expert, n0, k0], [1, 128, 512], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.BYPASS)
            else:
                gate_l1 = pl.load(w1, [expert, n0, k0], [1, 128, 512], target_memory=pl.Mem.Mat)
                up_l1 = pl.load(w3, [expert, n0, k0], [1, 128, 512], target_memory=pl.Mem.Mat)
            gate_2d = pl.reshape(gate_l1, [128, 512])
            up_2d = pl.reshape(up_l1, [128, 512])
            gate_t = pl.tile.transpose_view(gate_2d)
            up_t = pl.tile.transpose_view(up_2d)
            for kk in pl.pipeline(0, 512, 128, stage=2):
                x_l0 = pl.tile.extract(x_full, 0, k0 + kk, [ROW_TILE, 128], target_memory=pl.Mem.Left)
                gate_l0 = pl.tile.extract(gate_t, kk, 0, [128, 128], target_memory=pl.Mem.Right)
                up_l0 = pl.tile.extract(up_t, kk, 0, [128, 128], target_memory=pl.Mem.Right)
                gate_acc = pl.tile.matmul_acc(gate_acc, x_l0, gate_l0, init_cond=(k0 == 0 and kk == 0))
                up_acc = pl.tile.matmul_acc(up_acc, x_l0, up_l0, init_cond=(k0 == 0 and kk == 0))
            if k0 + 512 == D:
                pl.store(gate_acc, [out_row, n0], gate)
                pl.store(up_acc, [out_row, n0], up)
    else:
        block = pl.tile.get_block_idx() % 4
        gate_acc = pl.create_tile([ROW_TILE, 128], dtype=pl.INT32, target_memory=pl.Mem.Acc)
        up_acc = pl.create_tile([ROW_TILE, 128], dtype=pl.INT32, target_memory=pl.Mem.Acc)
        x0: pl.Tile[[ROW_TILE, 512], pl.INT8, pl.MemRef("x0"), pl.Mem.Mat] = pl.load(x, [row, 0], [ROW_TILE, 512], target_memory=pl.Mem.Mat)
        g0: pl.Tile[[1, 128, 512], pl.INT8, pl.MemRef("g0"), pl.Mem.Mat] = pl.load(w1, [expert, block * 512, 0], [1, 128, 512], target_memory=pl.Mem.Mat)
        u0: pl.Tile[[1, 128, 512], pl.INT8, pl.MemRef("u0"), pl.Mem.Mat] = pl.load(w3, [expert, block * 512, 0], [1, 128, 512], target_memory=pl.Mem.Mat)
        for pair in pl.unroll(0, 4 * (D // 512), 2):
            next_panel = pair + 1
            next_n = block * 512 + (next_panel // (D // 512)) * 128
            next_k = (next_panel % (D // 512)) * 512
            x1: pl.Tile[[ROW_TILE, 512], pl.INT8, pl.MemRef("x1"), pl.Mem.Mat] = pl.load(x, [row, next_k], [ROW_TILE, 512], target_memory=pl.Mem.Mat)
            g1: pl.Tile[[1, 128, 512], pl.INT8, pl.MemRef("g1"), pl.Mem.Mat] = pl.load(w1, [expert, next_n, next_k], [1, 128, 512], target_memory=pl.Mem.Mat)
            u1: pl.Tile[[1, 128, 512], pl.INT8, pl.MemRef("u1"), pl.Mem.Mat] = pl.load(w3, [expert, next_n, next_k], [1, 128, 512], target_memory=pl.Mem.Mat)
            n0 = block * 512 + (pair // (D // 512)) * 128
            k0 = (pair % (D // 512)) * 512
            gate_2d0 = pl.reshape(g0, [128, 512])
            up_2d0 = pl.reshape(u0, [128, 512])
            gate_t0 = pl.tile.transpose_view(gate_2d0)
            up_t0 = pl.tile.transpose_view(up_2d0)
            a0_0: pl.Tile[[ROW_TILE, 128], pl.INT8, pl.MemRef("l0a", slots=2)[0], pl.Mem.Left] = pl.tile.extract(x0, 0, 0, [ROW_TILE, 128], target_memory=pl.Mem.Left)
            gb0_0: pl.Tile[[128, 128], pl.INT8, pl.MemRef("l0g", slots=2)[0], pl.Mem.Right] = pl.tile.extract(gate_t0, 0, 0, [128, 128], target_memory=pl.Mem.Right)
            ub0_0: pl.Tile[[128, 128], pl.INT8, pl.MemRef("l0u", slots=2)[0], pl.Mem.Right] = pl.tile.extract(up_t0, 0, 0, [128, 128], target_memory=pl.Mem.Right)
            a0_1: pl.Tile[[ROW_TILE, 128], pl.INT8, pl.MemRef("l0a", slots=2)[1], pl.Mem.Left] = pl.tile.extract(x0, 0, 128, [ROW_TILE, 128], target_memory=pl.Mem.Left)
            gb0_1: pl.Tile[[128, 128], pl.INT8, pl.MemRef("l0g", slots=2)[1], pl.Mem.Right] = pl.tile.extract(gate_t0, 128, 0, [128, 128], target_memory=pl.Mem.Right)
            ub0_1: pl.Tile[[128, 128], pl.INT8, pl.MemRef("l0u", slots=2)[1], pl.Mem.Right] = pl.tile.extract(up_t0, 128, 0, [128, 128], target_memory=pl.Mem.Right)
            gate_acc = pl.tile.matmul_acc(gate_acc, a0_0, gb0_0, init_cond=k0 == 0)
            up_acc = pl.tile.matmul_acc(up_acc, a0_0, ub0_0, init_cond=k0 == 0)
            a0_2: pl.Tile[[ROW_TILE, 128], pl.INT8, pl.MemRef("l0a", slots=2)[0], pl.Mem.Left] = pl.tile.extract(x0, 0, 256, [ROW_TILE, 128], target_memory=pl.Mem.Left)
            gb0_2: pl.Tile[[128, 128], pl.INT8, pl.MemRef("l0g", slots=2)[0], pl.Mem.Right] = pl.tile.extract(gate_t0, 256, 0, [128, 128], target_memory=pl.Mem.Right)
            ub0_2: pl.Tile[[128, 128], pl.INT8, pl.MemRef("l0u", slots=2)[0], pl.Mem.Right] = pl.tile.extract(up_t0, 256, 0, [128, 128], target_memory=pl.Mem.Right)
            gate_acc = pl.tile.matmul_acc(gate_acc, a0_1, gb0_1, init_cond=False)
            up_acc = pl.tile.matmul_acc(up_acc, a0_1, ub0_1, init_cond=False)
            a0_3: pl.Tile[[ROW_TILE, 128], pl.INT8, pl.MemRef("l0a", slots=2)[1], pl.Mem.Left] = pl.tile.extract(x0, 0, 384, [ROW_TILE, 128], target_memory=pl.Mem.Left)
            gb0_3: pl.Tile[[128, 128], pl.INT8, pl.MemRef("l0g", slots=2)[1], pl.Mem.Right] = pl.tile.extract(gate_t0, 384, 0, [128, 128], target_memory=pl.Mem.Right)
            ub0_3: pl.Tile[[128, 128], pl.INT8, pl.MemRef("l0u", slots=2)[1], pl.Mem.Right] = pl.tile.extract(up_t0, 384, 0, [128, 128], target_memory=pl.Mem.Right)
            gate_acc = pl.tile.matmul_acc(gate_acc, a0_2, gb0_2, init_cond=False)
            up_acc = pl.tile.matmul_acc(up_acc, a0_2, ub0_2, init_cond=False)
            gate_acc = pl.tile.matmul_acc(gate_acc, a0_3, gb0_3, init_cond=False)
            up_acc = pl.tile.matmul_acc(up_acc, a0_3, ub0_3, init_cond=False)
            if k0 + 512 == D:
                pl.store(gate_acc, [out_row, n0], gate)
                pl.store(up_acc, [out_row, n0], up)
            if pair + 2 < 4 * (D // 512):
                future_panel = pair + 2
                future_n = block * 512 + (future_panel // (D // 512)) * 128
                future_k = (future_panel % (D // 512)) * 512
                x0: pl.Tile[[ROW_TILE, 512], pl.INT8, pl.MemRef("x0"), pl.Mem.Mat] = pl.load(x, [row, future_k], [ROW_TILE, 512], target_memory=pl.Mem.Mat)
                g0: pl.Tile[[1, 128, 512], pl.INT8, pl.MemRef("g0"), pl.Mem.Mat] = pl.load(w1, [expert, future_n, future_k], [1, 128, 512], target_memory=pl.Mem.Mat)
                u0: pl.Tile[[1, 128, 512], pl.INT8, pl.MemRef("u0"), pl.Mem.Mat] = pl.load(w3, [expert, future_n, future_k], [1, 128, 512], target_memory=pl.Mem.Mat)
            n0 = block * 512 + ((pair + 1) // (D // 512)) * 128
            k0 = ((pair + 1) % (D // 512)) * 512
            gate_2d1 = pl.reshape(g1, [128, 512])
            up_2d1 = pl.reshape(u1, [128, 512])
            gate_t1 = pl.tile.transpose_view(gate_2d1)
            up_t1 = pl.tile.transpose_view(up_2d1)
            a1_0: pl.Tile[[ROW_TILE, 128], pl.INT8, pl.MemRef("l0a", slots=2)[0], pl.Mem.Left] = pl.tile.extract(x1, 0, 0, [ROW_TILE, 128], target_memory=pl.Mem.Left)
            gb1_0: pl.Tile[[128, 128], pl.INT8, pl.MemRef("l0g", slots=2)[0], pl.Mem.Right] = pl.tile.extract(gate_t1, 0, 0, [128, 128], target_memory=pl.Mem.Right)
            ub1_0: pl.Tile[[128, 128], pl.INT8, pl.MemRef("l0u", slots=2)[0], pl.Mem.Right] = pl.tile.extract(up_t1, 0, 0, [128, 128], target_memory=pl.Mem.Right)
            a1_1: pl.Tile[[ROW_TILE, 128], pl.INT8, pl.MemRef("l0a", slots=2)[1], pl.Mem.Left] = pl.tile.extract(x1, 0, 128, [ROW_TILE, 128], target_memory=pl.Mem.Left)
            gb1_1: pl.Tile[[128, 128], pl.INT8, pl.MemRef("l0g", slots=2)[1], pl.Mem.Right] = pl.tile.extract(gate_t1, 128, 0, [128, 128], target_memory=pl.Mem.Right)
            ub1_1: pl.Tile[[128, 128], pl.INT8, pl.MemRef("l0u", slots=2)[1], pl.Mem.Right] = pl.tile.extract(up_t1, 128, 0, [128, 128], target_memory=pl.Mem.Right)
            gate_acc = pl.tile.matmul_acc(gate_acc, a1_0, gb1_0, init_cond=k0 == 0)
            up_acc = pl.tile.matmul_acc(up_acc, a1_0, ub1_0, init_cond=k0 == 0)
            a1_2: pl.Tile[[ROW_TILE, 128], pl.INT8, pl.MemRef("l0a", slots=2)[0], pl.Mem.Left] = pl.tile.extract(x1, 0, 256, [ROW_TILE, 128], target_memory=pl.Mem.Left)
            gb1_2: pl.Tile[[128, 128], pl.INT8, pl.MemRef("l0g", slots=2)[0], pl.Mem.Right] = pl.tile.extract(gate_t1, 256, 0, [128, 128], target_memory=pl.Mem.Right)
            ub1_2: pl.Tile[[128, 128], pl.INT8, pl.MemRef("l0u", slots=2)[0], pl.Mem.Right] = pl.tile.extract(up_t1, 256, 0, [128, 128], target_memory=pl.Mem.Right)
            gate_acc = pl.tile.matmul_acc(gate_acc, a1_1, gb1_1, init_cond=False)
            up_acc = pl.tile.matmul_acc(up_acc, a1_1, ub1_1, init_cond=False)
            a1_3: pl.Tile[[ROW_TILE, 128], pl.INT8, pl.MemRef("l0a", slots=2)[1], pl.Mem.Left] = pl.tile.extract(x1, 0, 384, [ROW_TILE, 128], target_memory=pl.Mem.Left)
            gb1_3: pl.Tile[[128, 128], pl.INT8, pl.MemRef("l0g", slots=2)[1], pl.Mem.Right] = pl.tile.extract(gate_t1, 384, 0, [128, 128], target_memory=pl.Mem.Right)
            ub1_3: pl.Tile[[128, 128], pl.INT8, pl.MemRef("l0u", slots=2)[1], pl.Mem.Right] = pl.tile.extract(up_t1, 384, 0, [128, 128], target_memory=pl.Mem.Right)
            gate_acc = pl.tile.matmul_acc(gate_acc, a1_2, gb1_2, init_cond=False)
            up_acc = pl.tile.matmul_acc(up_acc, a1_2, ub1_2, init_cond=False)
            gate_acc = pl.tile.matmul_acc(gate_acc, a1_3, gb1_3, init_cond=False)
            up_acc = pl.tile.matmul_acc(up_acc, a1_3, ub1_3, init_cond=False)
            if k0 + 512 == D:
                pl.store(gate_acc, [out_row, n0], gate)
                pl.store(up_acc, [out_row, n0], up)
    return gate, up


def _expert_geometry(local_experts: int):
    """Per-instantiation constants that depend on the local expert capacity."""
    if local_experts <= 0:
        raise ValueError("Local expert capacity must be positive")
    w2_expert_rows = (MOE_TOKENS * M.num_experts_per_tok + local_experts - 1) // local_experts
    return SimpleNamespace(
        local_experts=local_experts,
        w2_expert_rows=w2_expert_rows,
        inter_k=256 if w2_expert_rows >= 2 * RECV_TILE else 512,
        d_out_tile=512 if w2_expert_rows >= 2 * RECV_TILE else 256,
        tail_inter_k=256 if w2_expert_rows >= 2 * TAIL_TILE else 512,
        tail_d_out_tile=512 if w2_expert_rows >= 2 * TAIL_TILE else 256,
        mid_k_tile=256 if w2_expert_rows >= 2 * MID_TILE else 512,
        mid_d_tile=512 if w2_expert_rows >= 2 * MID_TILE else 256,
        expert_group_tile=4 if local_experts % 4 == 0 else (2 if local_experts % 2 == 0 else 1),
    )


class ExpertRoutedTile:
    """One specialized expert tile plus the geometry its caller must pass."""

    def __init__(self, tile, geometry):
        self.tile = tile
        self.local_experts = geometry.local_experts
        self.w2_expert_rows = geometry.w2_expert_rows
        self.expert_group_tile = geometry.expert_group_tile
        self.inter_k = geometry.inter_k
        self.d_out_tile = geometry.d_out_tile
        self.tail_inter_k = geometry.tail_inter_k
        self.tail_d_out_tile = geometry.tail_d_out_tile
        self.mid_k_tile = geometry.mid_k_tile
        self.mid_d_tile = geometry.mid_d_tile


def make_expert_routed_tile(local_experts: int):
    """Specialize the expert bank extent independently for target and drafter."""
    geometry = _expert_geometry(local_experts)
    LOCAL_EXPERTS = geometry.local_experts

    @pl.jit.inline(auto_scope=False)
    def expert_routed_tile(
        recv_x: pl.Tensor[[LOCAL_EXPERTS, RECV_MAX, D], pl.INT8],
        recv_scale_dq: pl.Tensor[[LOCAL_EXPERTS, RECV_MAX], pl.FP32],
        recv_weights: pl.Tensor[[LOCAL_EXPERTS, RECV_MAX], pl.FP32],
        routed_w1: pl.Tensor[[LOCAL_EXPERTS, MOE_INTER, D], pl.INT8, pl.NZ],
        routed_w1_scale: pl.Tensor[[LOCAL_EXPERTS, MOE_INTER], pl.FP32],
        routed_w3: pl.Tensor[[LOCAL_EXPERTS, MOE_INTER, D], pl.INT8, pl.NZ],
        routed_w3_scale: pl.Tensor[[LOCAL_EXPERTS, MOE_INTER], pl.FP32],
        routed_w2: pl.Tensor[[LOCAL_EXPERTS, D, MOE_INTER], pl.INT8, pl.NZ],
        routed_w2_scale: pl.Tensor[[LOCAL_EXPERTS, D], pl.FP32],
        recv_expert_count: pl.Tensor[[LOCAL_EXPERTS, 1], pl.INT32],
        recv_y_tile: pl.Tensor,
        local_e: pl.Scalar[pl.INDEX],
        tile_row: pl.Scalar[pl.INDEX],
        valid_rows: pl.Scalar[pl.INDEX],
        inputs_ready: pl.Scalar[pl.TASK_ID],
        ROW_TILE: pl.constexpr,
        INTER_K: pl.constexpr,
        D_OUT_TILE: pl.constexpr,
        D_OUT_TILE_ACT: pl.constexpr,
        GROUP_TILE: pl.constexpr,
        Y_ROW_TILE: pl.constexpr,
    ) -> pl.Scalar[pl.TASK_ID]:
        recv_x_flat = pl.reshape(recv_x, [LOCAL_EXPERTS * RECV_MAX, D])
        flat_tile_row = local_e * RECV_MAX + tile_row
        recv_x_tile = recv_x_flat[flat_tile_row : flat_tile_row + (GROUP_TILE - 1) * RECV_MAX + ROW_TILE, :]
        recv_scale_flat = pl.reshape(recv_scale_dq, [1, LOCAL_EXPERTS * RECV_MAX])
        recv_scale_tile = recv_scale_flat[:, flat_tile_row : flat_tile_row + (GROUP_TILE - 1) * RECV_MAX + ROW_TILE]
        recv_weight_flat = pl.reshape(recv_weights, [1, LOCAL_EXPERTS * RECV_MAX])
        recv_weight_tile = recv_weight_flat[:, flat_tile_row : flat_tile_row + (GROUP_TILE - 1) * RECV_MAX + ROW_TILE]
        h_tile_i8 = pl.create_tensor([GROUP_TILE * ROW_TILE, MOE_INTER], dtype=pl.INT8)
        h_tile_row_scale = pl.create_tensor([1, GROUP_TILE * ROW_TILE], dtype=pl.FP32, manual_dep=True)
        quant_tids = pl.array.create(1, pl.TASK_ID)

        with pl.scope():
            gate_tile_i32 = pl.create_tensor([GROUP_TILE * ROW_TILE, MOE_INTER], dtype=pl.INT32)
            up_tile_i32 = pl.create_tensor([GROUP_TILE * ROW_TILE, MOE_INTER], dtype=pl.INT32)

            expert_rows = pl.cast(RECV_MAX, pl.INDEX)
            if not NATIVE_SINGLE_REQUEST_HBG and HBG_PROGRAM_CONTEXT_LIMIT == 0:
                expert_rows = pl.cast(pl.read(recv_expert_count, [local_e, 0]), pl.INDEX)
            if ROW_TILE <= 64 and expert_rows <= RECV_TILE:
                with pl.spmd(GROUP_TILE * MOE_INTER // (MM_GATE_INNER * MM_INTER_TILE), name_hint="exp_gate_up_mm", deps=[inputs_ready]):
                    gate_tile_i32, up_tile_i32 = _gate_up_python(
                        recv_x_tile,
                        routed_w1, routed_w3,
                        gate_tile_i32, up_tile_i32,
                        0, local_e, ROW_TILE, GROUP_TILE, True,
                    )

            else:
                with pl.spmd(GROUP_TILE * MOE_INTER // (MM_GATE_INNER * MM_INTER_TILE), name_hint="exp_gate_up_mm", deps=[inputs_ready]):
                    gate_tile_i32, up_tile_i32 = _gate_up_python(
                        recv_x_tile,
                        routed_w1, routed_w3,
                        gate_tile_i32, up_tile_i32,
                        0, local_e, ROW_TILE, GROUP_TILE, False,
                    )

            with pl.spmd(GROUP_TILE * ROW_TILE // QUANT_ROW_TILE, name_hint="exp_gate_up_act_q") as quant_tid:
                quant_block = pl.tile.get_block_idx()
                group = quant_block // (ROW_TILE // QUANT_ROW_TILE)
                group_expert = local_e + group
                quant_row = (quant_block % (ROW_TILE // QUANT_ROW_TILE)) * QUANT_ROW_TILE
                out_quant_row = group * ROW_TILE + quant_row
                scale_row = group * RECV_MAX + quant_row
                if GROUP_TILE > 1 or NATIVE_SINGLE_REQUEST_HBG or HBG_PROGRAM_CONTEXT_LIMIT > 0:
                    count = pl.cast(pl.read(recv_expert_count, [group_expert, 0]), pl.INDEX)
                    valid_rows = pl.min(ROW_TILE, pl.max(0, count - tile_row))
                valid_quant_rows = pl.min(QUANT_ROW_TILE, pl.max(0, valid_rows - quant_row))
                x_scale = recv_scale_tile[:, scale_row : scale_row + QUANT_ROW_TILE]
                x_scale = pl.reshape(x_scale, [QUANT_ROW_TILE, 1])
                row_amax = pl.full([1, QUANT_ROW_TILE], dtype=pl.FP32, value=INT8_AMAX_EPS)
                gate0_i32 = gate_tile_i32[out_quant_row : out_quant_row + QUANT_ROW_TILE, :ACT_INTER_TILE]
                gate0_fp32 = pl.cast(gate0_i32, target_type=pl.FP32, mode="none")
                gate0_scaled = pl.row_expand_mul(gate0_fp32, x_scale)
                w1_scale0 = routed_w1_scale[group_expert : group_expert + 1, :ACT_INTER_TILE]
                gate0_fp32 = pl.col_expand_mul(gate0_scaled, w1_scale0)
                if SWIGLU_LIMIT > 0.0:
                    gate0_fp32 = pl.minimum(gate0_fp32, SWIGLU_LIMIT)
                sigmoid0 = pl.recip(pl.add(pl.exp(pl.neg(gate0_fp32)), 1.0))
                silu0 = pl.mul(gate0_fp32, sigmoid0)
                up0_i32 = up_tile_i32[out_quant_row : out_quant_row + QUANT_ROW_TILE, :ACT_INTER_TILE]
                up0_fp32 = pl.cast(up0_i32, target_type=pl.FP32, mode="none")
                up0_scaled = pl.row_expand_mul(up0_fp32, x_scale)
                w3_scale0 = routed_w3_scale[group_expert : group_expert + 1, :ACT_INTER_TILE]
                up0_fp32 = pl.col_expand_mul(up0_scaled, w3_scale0)
                if SWIGLU_LIMIT > 0.0:
                    up0_fp32 = pl.maximum(pl.minimum(up0_fp32, SWIGLU_LIMIT), -SWIGLU_LIMIT)
                activated0 = pl.mul(silu0, up0_fp32)
                activated0 = pl.set_validshape(activated0, valid_quant_rows, ACT_INTER_TILE)
                activated0 = pl.fillpad(activated0, pad_value=pl.PadValue.zero)
                abs0 = pl.maximum(activated0, pl.neg(activated0))
                row_amax = pl.maximum(row_amax, pl.reshape(pl.row_max(abs0), [1, QUANT_ROW_TILE]))

                gate1_i32 = gate_tile_i32[out_quant_row : out_quant_row + QUANT_ROW_TILE, ACT_INTER_TILE:]
                gate1_fp32 = pl.cast(gate1_i32, target_type=pl.FP32, mode="none")
                gate1_scaled = pl.row_expand_mul(gate1_fp32, x_scale)
                w1_scale1 = routed_w1_scale[group_expert : group_expert + 1, ACT_INTER_TILE:]
                gate1_fp32 = pl.col_expand_mul(gate1_scaled, w1_scale1)
                if SWIGLU_LIMIT > 0.0:
                    gate1_fp32 = pl.minimum(gate1_fp32, SWIGLU_LIMIT)
                sigmoid1 = pl.recip(pl.add(pl.exp(pl.neg(gate1_fp32)), 1.0))
                silu1 = pl.mul(gate1_fp32, sigmoid1)
                up1_i32 = up_tile_i32[out_quant_row : out_quant_row + QUANT_ROW_TILE, ACT_INTER_TILE:]
                up1_fp32 = pl.cast(up1_i32, target_type=pl.FP32, mode="none")
                up1_scaled = pl.row_expand_mul(up1_fp32, x_scale)
                w3_scale1 = routed_w3_scale[group_expert : group_expert + 1, ACT_INTER_TILE:]
                up1_fp32 = pl.col_expand_mul(up1_scaled, w3_scale1)
                if SWIGLU_LIMIT > 0.0:
                    up1_fp32 = pl.maximum(pl.minimum(up1_fp32, SWIGLU_LIMIT), -SWIGLU_LIMIT)
                activated1 = pl.mul(silu1, up1_fp32)
                activated1 = pl.set_validshape(activated1, valid_quant_rows, MOE_INTER - ACT_INTER_TILE)
                activated1 = pl.fillpad(activated1, pad_value=pl.PadValue.zero)
                abs1 = pl.maximum(activated1, pl.neg(activated1))
                row_amax = pl.maximum(row_amax, pl.reshape(pl.row_max(abs1), [1, QUANT_ROW_TILE]))

                quant_scale = pl.div(pl.full([1, QUANT_ROW_TILE], dtype=pl.FP32, value=INT8_SCALE_MAX), row_amax)
                dequant_scale = pl.recip(quant_scale)
                route_weight = recv_weight_tile[:, scale_row : scale_row + QUANT_ROW_TILE]
                h_tile_row_scale[:, out_quant_row : out_quant_row + QUANT_ROW_TILE] = pl.mul(dequant_scale, route_weight)
                quant_scale_col = pl.reshape(quant_scale, [QUANT_ROW_TILE, 1])
                scaled0 = pl.row_expand_mul(activated0, quant_scale_col)
                i32_0 = pl.cast(scaled0, target_type=pl.INT32, mode="rint")
                fp16_0 = pl.cast(i32_0, target_type=pl.FP16, mode="round")
                h_tile_i8[out_quant_row : out_quant_row + QUANT_ROW_TILE, :ACT_INTER_TILE] = pl.cast(fp16_0, pl.INT8, mode="trunc")
                scaled1 = pl.row_expand_mul(activated1, quant_scale_col)
                i32_1 = pl.cast(scaled1, target_type=pl.INT32, mode="rint")
                fp16_1 = pl.cast(i32_1, target_type=pl.FP16, mode="round")
                h_tile_i8[out_quant_row : out_quant_row + QUANT_ROW_TILE, ACT_INTER_TILE:] = pl.cast(fp16_1, pl.INT8, mode="trunc")
            quant_tids[0] = quant_tid

        y_i32 = pl.create_tensor([GROUP_TILE * ROW_TILE, D], dtype=pl.INT32)
        with pl.spmd(
            GROUP_TILE * D // (W2_INNER * D_OUT_TILE),
            name_hint="exp_w2_mm",
            deps=[quant_tids[0]],
            allow_early_resolve=True,
        ) as w2_tid:
            group_block = pl.tile.get_block_idx()
            group = group_block // (D // (W2_INNER * D_OUT_TILE))
            block = group_block % (D // (W2_INNER * D_OUT_TILE))
            group_expert = local_e + group
            out_row = group * ROW_TILE
            d_base = block * (W2_INNER * D_OUT_TILE)
            h_l1 = pl.create_l1([ROW_TILE, MOE_INTER], dtype=pl.INT8)
            h_l1 = pl.gather_row(h_l1, h_tile_i8, [0, 0], [out_row, 0], [ROW_TILE, MOE_INTER])
            for inner in pl.range(W2_INNER):
                d0 = d_base + inner * D_OUT_TILE
                y_acc = pl.create_tensor([1, ROW_TILE, D_OUT_TILE], dtype=pl.INT32)
                for k0 in pl.pipeline(0, MOE_INTER, INTER_K, stage=2):
                    h_w2_chunk = h_l1[:, k0 : k0 + INTER_K]
                    w2_chunk = routed_w2[group_expert : group_expert + 1, d0 : d0 + D_OUT_TILE, k0 : k0 + INTER_K]
                    y_acc = pl.matmul_acc(y_acc, h_w2_chunk, w2_chunk, b_trans=True, init_cond=(k0 == 0))
                y_i32[out_row : out_row + ROW_TILE, d0 : d0 + D_OUT_TILE] = pl.reshape(y_acc, [ROW_TILE, D_OUT_TILE])

        with pl.spmd(
            GROUP_TILE * D // (W2_ACT_INNER * D_OUT_TILE_ACT),
            name_hint="exp_w2_act",
            deps=[w2_tid],
            allow_early_resolve=True,
        ) as w2_act_tid:
            group_block = pl.tile.get_block_idx()
            group = group_block // (D // (W2_ACT_INNER * D_OUT_TILE_ACT))
            block = group_block % (D // (W2_ACT_INNER * D_OUT_TILE_ACT))
            group_expert = local_e + group
            out_row = group * ROW_TILE
            d_base = block * (W2_ACT_INNER * D_OUT_TILE_ACT)
            y_out_row = group * Y_ROW_TILE
            row_scale = h_tile_row_scale[:, out_row : out_row + ROW_TILE]
            row_scale = pl.reshape(row_scale, [ROW_TILE, 1])
            for inner in pl.pipeline(W2_ACT_INNER, stage=2):
                d0 = d_base + inner * D_OUT_TILE_ACT
                y_fp32 = pl.cast(y_i32[out_row : out_row + ROW_TILE, d0 : d0 + D_OUT_TILE_ACT], target_type=pl.FP32, mode="none")
                y_fp32 = pl.col_expand_mul(
                    pl.row_expand_mul(y_fp32, row_scale),
                    routed_w2_scale[
                        group_expert : group_expert + 1,
                        d0 : d0 + D_OUT_TILE_ACT,
                    ],
                )
                recv_y_tile[y_out_row : y_out_row + ROW_TILE, d0 : d0 + D_OUT_TILE_ACT] = pl.cast(y_fp32, target_type=pl.BF16, mode="rint")
        return w2_act_tid

    return ExpertRoutedTile(expert_routed_tile, geometry)


expert_routed_tile = make_expert_routed_tile(N_LOCAL_EXPERTS).tile


@pl.jit(auto_scope=False)
def _expert_routed_before_fence(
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
):
    recv_y_flat = pl.reshape(recv_y, [N_LOCAL_EXPERTS * RECV_MAX, D])
    d_tiles = D // ZERO_D_TILE
    # Rows past an expert's receive count are never written by a tile; zero them
    # so the whole recv_y slab matches the golden.
    with pl.spmd(ZERO_WORKERS, name_hint="expert_recv_y_zero") as inputs_ready:
        worker = pl.tile.get_block_idx()
        zero_tile = pl.full([RECV_TILE, ZERO_D_TILE], dtype=pl.BF16, value=0.0)
        for block in pl.range(worker, N_LOCAL_EXPERTS * TILES_PER_EXPERT * d_tiles, ZERO_WORKERS):
            zero_row = (block // d_tiles) * RECV_TILE
            zero_col = (block % d_tiles) * ZERO_D_TILE
            recv_y_flat[zero_row : zero_row + RECV_TILE, zero_col : zero_col + ZERO_D_TILE] = zero_tile
    for group_start in pl.parallel(0, N_LOCAL_EXPERTS, EXPERT_GROUP_TILE):
        group_min = pl.cast(RECV_MAX, pl.INDEX)
        group_max = pl.cast(0, pl.INDEX)
        for member in pl.range(EXPERT_GROUP_TILE):
            count = pl.cast(pl.read(recv_expert_count, [group_start + member, 0]), pl.INDEX)
            group_min = pl.min(group_min, count)
            group_max = pl.max(group_max, count)
        if RECV_TILE == 64 and group_min > TAIL_TILE and group_max <= MID_TILE:
            with pl.scope():
                dst_start = group_start * RECV_MAX
                grouped_y_mid = recv_y_flat[dst_start : dst_start + (EXPERT_GROUP_TILE - 1) * RECV_MAX + MID_TILE, :]
                expert_routed_tile(
                    recv_x, recv_scale_dq, recv_weights,
                    routed_w1, routed_w1_scale, routed_w3, routed_w3_scale, routed_w2, routed_w2_scale,
                    recv_expert_count, grouped_y_mid,
                    group_start, 0, group_max, inputs_ready,
                    MID_TILE, MID_K_TILE, MID_D_TILE, MID_D_ACT_TILE, EXPERT_GROUP_TILE, RECV_MAX,
                )
        elif group_min > MID_TILE and group_max <= RECV_TILE:
            with pl.scope():
                dst_start = group_start * RECV_MAX
                grouped_y = recv_y_flat[dst_start : dst_start + (EXPERT_GROUP_TILE - 1) * RECV_MAX + RECV_TILE, :]
                expert_routed_tile(
                    recv_x, recv_scale_dq, recv_weights,
                    routed_w1, routed_w1_scale, routed_w3, routed_w3_scale, routed_w2, routed_w2_scale,
                    recv_expert_count, grouped_y,
                    group_start, 0, group_max, inputs_ready,
                    RECV_TILE, INTER_K, D_OUT_TILE, D_OUT_TILE_ACT, EXPERT_GROUP_TILE, RECV_MAX,
                )
        elif group_min > 0 and group_max <= TAIL_TILE:
            with pl.scope():
                dst_start = group_start * RECV_MAX
                grouped_y_tail = recv_y_flat[dst_start : dst_start + (EXPERT_GROUP_TILE - 1) * RECV_MAX + TAIL_TILE, :]
                expert_routed_tile(
                    recv_x, recv_scale_dq, recv_weights,
                    routed_w1, routed_w1_scale, routed_w3, routed_w3_scale, routed_w2, routed_w2_scale,
                    recv_expert_count, grouped_y_tail,
                    group_start, 0, group_max, inputs_ready,
                    TAIL_TILE, TAIL_INTER_K, TAIL_D_OUT_TILE, TAIL_D_OUT_TILE_ACT, EXPERT_GROUP_TILE, RECV_MAX,
                )
        else:
            for local_e in pl.parallel(group_start, group_start + EXPERT_GROUP_TILE):
                n_rows = pl.cast(pl.read(recv_expert_count, [local_e, 0]), pl.INDEX)
                n_tiles = (n_rows + RECV_TILE - 1) // RECV_TILE
                for tile in pl.parallel(n_tiles):
                    tile_row = tile * RECV_TILE
                    valid_rows = pl.min(RECV_TILE, n_rows - tile_row)
                    flat_tile_row = local_e * RECV_MAX + tile_row
                    if RECV_TILE == 64 and valid_rows > TAIL_TILE and valid_rows <= MID_TILE:
                        with pl.scope():
                            recv_y_mid = pl.create_tensor([MID_TILE, D], dtype=pl.BF16)
                            expert_routed_tile(
                                recv_x, recv_scale_dq, recv_weights,
                                routed_w1, routed_w1_scale, routed_w3, routed_w3_scale, routed_w2, routed_w2_scale,
                                recv_expert_count, recv_y_mid,
                                local_e, tile_row, valid_rows, inputs_ready,
                                MID_TILE, MID_K_TILE, MID_D_TILE, MID_D_ACT_TILE, 1, MID_TILE,
                            )
                            recv_y_flat[flat_tile_row : flat_tile_row + MID_TILE, :] = recv_y_mid
                    elif valid_rows > TAIL_TILE or RECV_TILE <= TAIL_TILE:
                        with pl.scope():
                            recv_y_tile = pl.create_tensor([RECV_TILE, D], dtype=pl.BF16)
                            expert_routed_tile(
                                recv_x, recv_scale_dq, recv_weights,
                                routed_w1, routed_w1_scale, routed_w3, routed_w3_scale, routed_w2, routed_w2_scale,
                                recv_expert_count, recv_y_tile,
                                local_e, tile_row, valid_rows, inputs_ready,
                                RECV_TILE, INTER_K, D_OUT_TILE, D_OUT_TILE_ACT, 1, RECV_TILE,
                            )
                            recv_y_flat[flat_tile_row : flat_tile_row + RECV_TILE, :] = recv_y_tile
                    else:
                        with pl.scope():
                            recv_y_tail = pl.create_tensor([TAIL_TILE, D], dtype=pl.BF16)
                            expert_routed_tile(
                                recv_x, recv_scale_dq, recv_weights,
                                routed_w1, routed_w1_scale, routed_w3, routed_w3_scale, routed_w2, routed_w2_scale,
                                recv_expert_count, recv_y_tail,
                                local_e, tile_row, valid_rows, inputs_ready,
                                TAIL_TILE, TAIL_INTER_K, TAIL_D_OUT_TILE, TAIL_D_OUT_TILE_ACT, 1, TAIL_TILE,
                            )
                            recv_y_flat[flat_tile_row : flat_tile_row + TAIL_TILE, :] = recv_y_tail
    return recv_y


@pl.jit.inline(auto_scope=False)
def _standalone_fenced_tile(
    recv_x: pl.Tensor[[N_LOCAL_EXPERTS, RECV_MAX, D], pl.INT8],
    recv_scale_dq: pl.Tensor[[N_LOCAL_EXPERTS, RECV_MAX], pl.FP32],
    recv_weights: pl.Tensor[[N_LOCAL_EXPERTS, RECV_MAX], pl.FP32],
    routed_w1: pl.Tensor[[N_LOCAL_EXPERTS, MOE_INTER, D], pl.INT8, pl.NZ],
    routed_w1_scale: pl.Tensor[[N_LOCAL_EXPERTS, MOE_INTER], pl.FP32],
    routed_w3: pl.Tensor[[N_LOCAL_EXPERTS, MOE_INTER, D], pl.INT8, pl.NZ],
    routed_w3_scale: pl.Tensor[[N_LOCAL_EXPERTS, MOE_INTER], pl.FP32],
    routed_w2: pl.Tensor[[N_LOCAL_EXPERTS, D, MOE_INTER], pl.INT8, pl.NZ],
    routed_w2_scale: pl.Tensor[[N_LOCAL_EXPERTS, D], pl.FP32],
    recv_expert_count: pl.Tensor[[N_LOCAL_EXPERTS, 1], pl.INT32],
    recv_y_tile: pl.Tensor,
    local_e: pl.Scalar[pl.INDEX],
    tile_row: pl.Scalar[pl.INDEX],
    valid_rows: pl.Scalar[pl.INDEX],
    clear_done: pl.Scalar[pl.TASK_ID],
    ROW_TILE: pl.constexpr,
    INTER_K: pl.constexpr,
    D_OUT_TILE: pl.constexpr,
    D_OUT_TILE_ACT: pl.constexpr,
    GROUP_TILE: pl.constexpr,
    Y_ROW_TILE: pl.constexpr,
) -> pl.Scalar[pl.TASK_ID]:
    recv_x_flat = pl.reshape(recv_x, [N_LOCAL_EXPERTS * RECV_MAX, D])
    flat_tile_row = local_e * RECV_MAX + tile_row
    recv_x_tile = recv_x_flat[flat_tile_row : flat_tile_row + (GROUP_TILE - 1) * RECV_MAX + ROW_TILE, :]
    recv_scale_flat = pl.reshape(recv_scale_dq, [1, N_LOCAL_EXPERTS * RECV_MAX])
    recv_scale_tile = recv_scale_flat[:, flat_tile_row : flat_tile_row + (GROUP_TILE - 1) * RECV_MAX + ROW_TILE]
    recv_weight_flat = pl.reshape(recv_weights, [1, N_LOCAL_EXPERTS * RECV_MAX])
    recv_weight_tile = recv_weight_flat[:, flat_tile_row : flat_tile_row + (GROUP_TILE - 1) * RECV_MAX + ROW_TILE]
    h_tile_i8 = pl.create_tensor([GROUP_TILE * ROW_TILE, MOE_INTER], dtype=pl.INT8)
    h_tile_row_scale = pl.create_tensor([1, GROUP_TILE * ROW_TILE], dtype=pl.FP32, manual_dep=True)
    quant_tids = pl.array.create(1, pl.TASK_ID)

    with pl.scope():
        gate_tile_i32 = pl.create_tensor([GROUP_TILE * ROW_TILE, MOE_INTER], dtype=pl.INT32)
        up_tile_i32 = pl.create_tensor([GROUP_TILE * ROW_TILE, MOE_INTER], dtype=pl.INT32)

        expert_rows = pl.cast(pl.read(recv_expert_count, [local_e, 0]), pl.INDEX)
        if ROW_TILE <= 64 and expert_rows <= RECV_TILE:
            with pl.spmd(GROUP_TILE * MOE_INTER // (MM_GATE_INNER * MM_INTER_TILE), name_hint="exp_gate_up_mm"):
                gate_tile_i32, up_tile_i32 = _gate_up_python(
                    recv_x_tile, gate_tile_i32, up_tile_i32,
                    routed_w1, routed_w3, 0, local_e, ROW_TILE, GROUP_TILE, True,
                )

        else:
            with pl.spmd(GROUP_TILE * MOE_INTER // (MM_GATE_INNER * MM_INTER_TILE), name_hint="exp_gate_up_mm"):
                gate_tile_i32, up_tile_i32 = _gate_up_python(
                    recv_x_tile, gate_tile_i32, up_tile_i32,
                    routed_w1, routed_w3, 0, local_e, ROW_TILE, GROUP_TILE, False,
                )

        with pl.spmd(GROUP_TILE * ROW_TILE // QUANT_ROW_TILE, name_hint="exp_gate_up_act_q") as quant_tid:
            quant_block = pl.tile.get_block_idx()
            group = quant_block // (ROW_TILE // QUANT_ROW_TILE)
            group_expert = local_e + group
            quant_row = (quant_block % (ROW_TILE // QUANT_ROW_TILE)) * QUANT_ROW_TILE
            out_quant_row = group * ROW_TILE + quant_row
            scale_row = group * RECV_MAX + quant_row
            if GROUP_TILE > 1:
                count = pl.cast(pl.read(recv_expert_count, [group_expert, 0]), pl.INDEX)
                valid_rows = pl.min(ROW_TILE, pl.max(0, count - tile_row))
            valid_quant_rows = pl.min(QUANT_ROW_TILE, pl.max(0, valid_rows - quant_row))
            x_scale = recv_scale_tile[:, scale_row : scale_row + QUANT_ROW_TILE]
            x_scale = pl.reshape(x_scale, [QUANT_ROW_TILE, 1])
            row_amax = pl.full([1, QUANT_ROW_TILE], dtype=pl.FP32, value=INT8_AMAX_EPS)
            gate0_i32 = gate_tile_i32[out_quant_row : out_quant_row + QUANT_ROW_TILE, :ACT_INTER_TILE]
            gate0_fp32 = pl.cast(gate0_i32, target_type=pl.FP32, mode="none")
            gate0_scaled = pl.row_expand_mul(gate0_fp32, x_scale)
            w1_scale0 = routed_w1_scale[group_expert : group_expert + 1, :ACT_INTER_TILE]
            gate0_fp32 = pl.col_expand_mul(gate0_scaled, w1_scale0)
            if SWIGLU_LIMIT > 0.0:
                gate0_fp32 = pl.minimum(gate0_fp32, SWIGLU_LIMIT)
            sigmoid0 = pl.recip(pl.add(pl.exp(pl.neg(gate0_fp32)), 1.0))
            silu0 = pl.mul(gate0_fp32, sigmoid0)
            up0_i32 = up_tile_i32[out_quant_row : out_quant_row + QUANT_ROW_TILE, :ACT_INTER_TILE]
            up0_fp32 = pl.cast(up0_i32, target_type=pl.FP32, mode="none")
            up0_scaled = pl.row_expand_mul(up0_fp32, x_scale)
            w3_scale0 = routed_w3_scale[group_expert : group_expert + 1, :ACT_INTER_TILE]
            up0_fp32 = pl.col_expand_mul(up0_scaled, w3_scale0)
            if SWIGLU_LIMIT > 0.0:
                up0_fp32 = pl.maximum(pl.minimum(up0_fp32, SWIGLU_LIMIT), -SWIGLU_LIMIT)
            activated0 = pl.mul(silu0, up0_fp32)
            activated0 = pl.set_validshape(activated0, valid_quant_rows, ACT_INTER_TILE)
            activated0 = pl.fillpad(activated0, pad_value=pl.PadValue.zero)
            abs0 = pl.maximum(activated0, pl.neg(activated0))
            row_amax = pl.maximum(row_amax, pl.reshape(pl.row_max(abs0), [1, QUANT_ROW_TILE]))

            gate1_i32 = gate_tile_i32[out_quant_row : out_quant_row + QUANT_ROW_TILE, ACT_INTER_TILE:]
            gate1_fp32 = pl.cast(gate1_i32, target_type=pl.FP32, mode="none")
            gate1_scaled = pl.row_expand_mul(gate1_fp32, x_scale)
            w1_scale1 = routed_w1_scale[group_expert : group_expert + 1, ACT_INTER_TILE:]
            gate1_fp32 = pl.col_expand_mul(gate1_scaled, w1_scale1)
            if SWIGLU_LIMIT > 0.0:
                gate1_fp32 = pl.minimum(gate1_fp32, SWIGLU_LIMIT)
            sigmoid1 = pl.recip(pl.add(pl.exp(pl.neg(gate1_fp32)), 1.0))
            silu1 = pl.mul(gate1_fp32, sigmoid1)
            up1_i32 = up_tile_i32[out_quant_row : out_quant_row + QUANT_ROW_TILE, ACT_INTER_TILE:]
            up1_fp32 = pl.cast(up1_i32, target_type=pl.FP32, mode="none")
            up1_scaled = pl.row_expand_mul(up1_fp32, x_scale)
            w3_scale1 = routed_w3_scale[group_expert : group_expert + 1, ACT_INTER_TILE:]
            up1_fp32 = pl.col_expand_mul(up1_scaled, w3_scale1)
            if SWIGLU_LIMIT > 0.0:
                up1_fp32 = pl.maximum(pl.minimum(up1_fp32, SWIGLU_LIMIT), -SWIGLU_LIMIT)
            activated1 = pl.mul(silu1, up1_fp32)
            activated1 = pl.set_validshape(activated1, valid_quant_rows, MOE_INTER - ACT_INTER_TILE)
            activated1 = pl.fillpad(activated1, pad_value=pl.PadValue.zero)
            abs1 = pl.maximum(activated1, pl.neg(activated1))
            row_amax = pl.maximum(row_amax, pl.reshape(pl.row_max(abs1), [1, QUANT_ROW_TILE]))

            quant_scale = pl.div(pl.full([1, QUANT_ROW_TILE], dtype=pl.FP32, value=INT8_SCALE_MAX), row_amax)
            dequant_scale = pl.recip(quant_scale)
            route_weight = recv_weight_tile[:, scale_row : scale_row + QUANT_ROW_TILE]
            h_tile_row_scale[:, out_quant_row : out_quant_row + QUANT_ROW_TILE] = pl.mul(dequant_scale, route_weight)
            quant_scale_col = pl.reshape(quant_scale, [QUANT_ROW_TILE, 1])
            scaled0 = pl.row_expand_mul(activated0, quant_scale_col)
            i32_0 = pl.cast(scaled0, target_type=pl.INT32, mode="rint")
            fp16_0 = pl.cast(i32_0, target_type=pl.FP16, mode="round")
            h_tile_i8[out_quant_row : out_quant_row + QUANT_ROW_TILE, :ACT_INTER_TILE] = pl.cast(fp16_0, pl.INT8, mode="trunc")
            scaled1 = pl.row_expand_mul(activated1, quant_scale_col)
            i32_1 = pl.cast(scaled1, target_type=pl.INT32, mode="rint")
            fp16_1 = pl.cast(i32_1, target_type=pl.FP16, mode="round")
            h_tile_i8[out_quant_row : out_quant_row + QUANT_ROW_TILE, ACT_INTER_TILE:] = pl.cast(fp16_1, pl.INT8, mode="trunc")
        quant_tids[0] = quant_tid

    y_i32 = pl.create_tensor([GROUP_TILE * ROW_TILE, D], dtype=pl.INT32)
    with pl.spmd(
        GROUP_TILE * D // (W2_INNER * D_OUT_TILE),
        name_hint="exp_w2_mm",
        deps=[quant_tids[0]],
        allow_early_resolve=True,
    ) as w2_tid:
        group_block = pl.tile.get_block_idx()
        group = group_block // (D // (W2_INNER * D_OUT_TILE))
        block = group_block % (D // (W2_INNER * D_OUT_TILE))
        group_expert = local_e + group
        out_row = group * ROW_TILE
        d_base = block * (W2_INNER * D_OUT_TILE)
        h_l1 = pl.create_l1([ROW_TILE, MOE_INTER], dtype=pl.INT8)
        h_l1 = pl.gather_row(h_l1, h_tile_i8, [0, 0], [out_row, 0], [ROW_TILE, MOE_INTER])
        for inner in pl.range(W2_INNER):
            d0 = d_base + inner * D_OUT_TILE
            y_acc = pl.create_tensor([1, ROW_TILE, D_OUT_TILE], dtype=pl.INT32)
            for k0 in pl.pipeline(0, MOE_INTER, INTER_K, stage=2):
                h_w2_chunk = h_l1[:, k0 : k0 + INTER_K]
                w2_chunk = routed_w2[group_expert : group_expert + 1, d0 : d0 + D_OUT_TILE, k0 : k0 + INTER_K]
                y_acc = pl.matmul_acc(y_acc, h_w2_chunk, w2_chunk, b_trans=True, init_cond=(k0 == 0))
            y_i32[out_row : out_row + ROW_TILE, d0 : d0 + D_OUT_TILE] = pl.reshape(y_acc, [ROW_TILE, D_OUT_TILE])

    with pl.spmd(
        GROUP_TILE * D // (W2_ACT_INNER * D_OUT_TILE_ACT),
        name_hint="exp_w2_act",
        deps=[w2_tid, clear_done],
        allow_early_resolve=True,
    ) as w2_act_tid:
        group_block = pl.tile.get_block_idx()
        group = group_block // (D // (W2_ACT_INNER * D_OUT_TILE_ACT))
        block = group_block % (D // (W2_ACT_INNER * D_OUT_TILE_ACT))
        group_expert = local_e + group
        out_row = group * ROW_TILE
        d_base = block * (W2_ACT_INNER * D_OUT_TILE_ACT)
        y_out_row = group * Y_ROW_TILE
        row_scale = h_tile_row_scale[:, out_row : out_row + ROW_TILE]
        row_scale = pl.reshape(row_scale, [ROW_TILE, 1])
        for inner in pl.pipeline(W2_ACT_INNER, stage=2):
            d0 = d_base + inner * D_OUT_TILE_ACT
            y_fp32 = pl.cast(y_i32[out_row : out_row + ROW_TILE, d0 : d0 + D_OUT_TILE_ACT], target_type=pl.FP32, mode="none")
            y_fp32 = pl.col_expand_mul(
                pl.row_expand_mul(y_fp32, row_scale),
                routed_w2_scale[
                    group_expert : group_expert + 1,
                    d0 : d0 + D_OUT_TILE_ACT,
                ],
            )
            recv_y_tile[y_out_row : y_out_row + ROW_TILE, d0 : d0 + D_OUT_TILE_ACT] = pl.cast(y_fp32, target_type=pl.BF16, mode="rint")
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
):
    recv_y_flat = pl.reshape(recv_y, [N_LOCAL_EXPERTS * RECV_MAX, D])
    d_tiles = D // ZERO_D_TILE
    # Rows past an expert's receive count are never written by a tile; zero them
    # so the whole recv_y slab matches the golden.
    with pl.spmd(ZERO_WORKERS, name_hint="expert_recv_y_zero") as clear_done:
        worker = pl.tile.get_block_idx()
        zero_tile = pl.full([RECV_TILE, ZERO_D_TILE], dtype=pl.BF16, value=0.0)
        for block in pl.range(worker, N_LOCAL_EXPERTS * TILES_PER_EXPERT * d_tiles, ZERO_WORKERS):
            zero_row = (block // d_tiles) * RECV_TILE
            zero_col = (block % d_tiles) * ZERO_D_TILE
            recv_y_flat[zero_row : zero_row + RECV_TILE, zero_col : zero_col + ZERO_D_TILE] = zero_tile
    for group_start in pl.parallel(0, N_LOCAL_EXPERTS, EXPERT_GROUP_TILE):
        group_min = pl.cast(RECV_MAX, pl.INDEX)
        group_max = pl.cast(0, pl.INDEX)
        for member in pl.range(EXPERT_GROUP_TILE):
            count = pl.cast(pl.read(recv_expert_count, [group_start + member, 0]), pl.INDEX)
            group_min = pl.min(group_min, count)
            group_max = pl.max(group_max, count)
        if RECV_TILE == 64 and group_min > TAIL_TILE and group_max <= MID_TILE:
            with pl.scope():
                dst_start = group_start * RECV_MAX
                grouped_y_mid = recv_y_flat[dst_start : dst_start + (EXPERT_GROUP_TILE - 1) * RECV_MAX + MID_TILE, :]
                _standalone_fenced_tile(
                    recv_x, recv_scale_dq, recv_weights,
                    routed_w1, routed_w1_scale, routed_w3, routed_w3_scale, routed_w2, routed_w2_scale,
                    recv_expert_count, grouped_y_mid,
                    group_start, 0, group_max, clear_done,
                    MID_TILE, MID_K_TILE, MID_D_TILE, MID_D_ACT_TILE, EXPERT_GROUP_TILE, RECV_MAX,
                )
        elif group_min > MID_TILE and group_max <= RECV_TILE:
            with pl.scope():
                dst_start = group_start * RECV_MAX
                grouped_y = recv_y_flat[dst_start : dst_start + (EXPERT_GROUP_TILE - 1) * RECV_MAX + RECV_TILE, :]
                _standalone_fenced_tile(
                    recv_x, recv_scale_dq, recv_weights,
                    routed_w1, routed_w1_scale, routed_w3, routed_w3_scale, routed_w2, routed_w2_scale,
                    recv_expert_count, grouped_y,
                    group_start, 0, group_max, clear_done,
                    RECV_TILE, INTER_K, D_OUT_TILE, D_OUT_TILE_ACT, EXPERT_GROUP_TILE, RECV_MAX,
                )
        elif group_min > 0 and group_max <= TAIL_TILE:
            with pl.scope():
                dst_start = group_start * RECV_MAX
                grouped_y_tail = recv_y_flat[dst_start : dst_start + (EXPERT_GROUP_TILE - 1) * RECV_MAX + TAIL_TILE, :]
                _standalone_fenced_tile(
                    recv_x, recv_scale_dq, recv_weights,
                    routed_w1, routed_w1_scale, routed_w3, routed_w3_scale, routed_w2, routed_w2_scale,
                    recv_expert_count, grouped_y_tail,
                    group_start, 0, group_max, clear_done,
                    TAIL_TILE, TAIL_INTER_K, TAIL_D_OUT_TILE, TAIL_D_OUT_TILE_ACT, EXPERT_GROUP_TILE, RECV_MAX,
                )
        else:
            for local_e in pl.parallel(group_start, group_start + EXPERT_GROUP_TILE):
                n_rows = pl.cast(pl.read(recv_expert_count, [local_e, 0]), pl.INDEX)
                n_tiles = (n_rows + RECV_TILE - 1) // RECV_TILE
                for tile in pl.parallel(n_tiles):
                    tile_row = tile * RECV_TILE
                    valid_rows = pl.min(RECV_TILE, n_rows - tile_row)
                    flat_tile_row = local_e * RECV_MAX + tile_row
                    if RECV_TILE == 64 and valid_rows > TAIL_TILE and valid_rows <= MID_TILE:
                        with pl.scope():
                            recv_y_mid = pl.create_tensor([MID_TILE, D], dtype=pl.BF16)
                            _standalone_fenced_tile(
                                recv_x, recv_scale_dq, recv_weights,
                                routed_w1, routed_w1_scale, routed_w3, routed_w3_scale, routed_w2, routed_w2_scale,
                                recv_expert_count, recv_y_mid,
                                local_e, tile_row, valid_rows, clear_done,
                                MID_TILE, MID_K_TILE, MID_D_TILE, MID_D_ACT_TILE, 1, MID_TILE,
                            )
                            recv_y_flat[flat_tile_row : flat_tile_row + MID_TILE, :] = recv_y_mid
                    elif valid_rows > TAIL_TILE or RECV_TILE <= TAIL_TILE:
                        with pl.scope():
                            recv_y_tile = pl.create_tensor([RECV_TILE, D], dtype=pl.BF16)
                            _standalone_fenced_tile(
                                recv_x, recv_scale_dq, recv_weights,
                                routed_w1, routed_w1_scale, routed_w3, routed_w3_scale, routed_w2, routed_w2_scale,
                                recv_expert_count, recv_y_tile,
                                local_e, tile_row, valid_rows, clear_done,
                                RECV_TILE, INTER_K, D_OUT_TILE, D_OUT_TILE_ACT, 1, RECV_TILE,
                            )
                            recv_y_flat[flat_tile_row : flat_tile_row + RECV_TILE, :] = recv_y_tile
                    else:
                        with pl.scope():
                            recv_y_tail = pl.create_tensor([TAIL_TILE, D], dtype=pl.BF16)
                            _standalone_fenced_tile(
                                recv_x, recv_scale_dq, recv_weights,
                                routed_w1, routed_w1_scale, routed_w3, routed_w3_scale, routed_w2, routed_w2_scale,
                                recv_expert_count, recv_y_tail,
                                local_e, tile_row, valid_rows, clear_done,
                                TAIL_TILE, TAIL_INTER_K, TAIL_D_OUT_TILE, TAIL_D_OUT_TILE_ACT, 1, TAIL_TILE,
                            )
                            recv_y_flat[flat_tile_row : flat_tile_row + TAIL_TILE, :] = recv_y_tail
    return recv_y


def golden_expert_routed(tensors):
    """Torch reference for the routed expert. recv_y is the per-row routing-
    weight-scaled SwiGLU output, ready for combine reduce to simply sum.

    Per-expert layout: recv_x[e, 0:cnt[e], :] is the valid INT8 receive
    payload; recv_y[e, cnt[e]:, :] stays at zero. The routed weights arrive in
    FRACTAL_NZ order, as the kernel declares them."""
    from utils import int8_quant_per_row, unpack_nz
    import torch
    import torch.nn.functional as F

    def dequant_w(w_i8, w_scale):
        return unpack_nz(w_i8).to(torch.float32) * w_scale.unsqueeze(-1)

    recv_x_i8 = tensors["recv_x"]  # INT8, pre-quantized in dispatch
    recv_scale_dq = tensors["recv_scale_dq"].float()  # [E, RECV_MAX]
    recv_weights = tensors["recv_weights"].float()  # [E, RECV_MAX]
    recv_expert_count = tensors["recv_expert_count"]  # [E, 1] int32
    w1 = dequant_w(tensors["routed_w1"], tensors["routed_w1_scale"].float())
    w3 = dequant_w(tensors["routed_w3"], tensors["routed_w3_scale"].float())
    w2 = dequant_w(tensors["routed_w2"], tensors["routed_w2_scale"].float())

    # Derive the expert/row geometry from the inputs: one caller (the MoE
    # integration test) runs a physical slot count that differs from this
    # module's logical default.
    recv_y = torch.zeros(recv_x_i8.shape[0], recv_x_i8.shape[1], w2.shape[1])
    for e in range(recv_x_i8.shape[0]):
        n_rows = int(recv_expert_count[e, 0].item())
        if n_rows == 0:
            continue
        x_sub_i8 = recv_x_i8[e, :n_rows, :]
        x_sub_sd = recv_scale_dq[e, :n_rows].reshape(-1, 1)
        x_sub_q = x_sub_i8.float() * x_sub_sd
        w_per_row = recv_weights[e, :n_rows].reshape(-1, 1)

        gate = x_sub_q @ w1[e].T
        up = x_sub_q @ w3[e].T
        if SWIGLU_LIMIT > 0:
            gate = gate.clamp(max=SWIGLU_LIMIT)
            up = up.clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
        h = F.silu(gate) * up
        # A8 requant before w2 matmul.
        h_i8, h_sd = int8_quant_per_row(h)
        h = h_i8.float() * (h_sd * w_per_row)
        recv_y[e, :n_rows, :] = h @ w2[e].T

    tensors["recv_y"][:] = recv_y.to(torch.bfloat16)


def gen_routed_weight(shape, dequant_std):
    """Synthesize a routed-expert per-channel-symmetric INT8 weight + FP32 scale by
    simulating the real DeepSeek-V4-Flash MXFP4 routed-expert quant grid (e2m1, per-32-group
    E8M0 scale), then re-quantizing per-output-channel. A plain ``randn`` INT8 is wrong:
    routed collapses onto ~37 discrete levels with an ~11.6% zero spike (the FP4 grid) and a
    per-channel scale CV ~0.09 (the fine group scale flattens it). Per-output-channel INT8 is
    scale-invariant, so the level structure / zero spike emerge from the grid alone and
    ``dequant_std`` only sets the absolute scale magnitude. (shared experts use a different
    grid -- see expert_shared.gen_shared_weight.)

    ``shape`` last dim = reduction (in) dim; leading dims map to the per-output-channel
    scale shape ([E, out, in] -> scale [E, out]). The returned INT8 weight comes back in
    FRACTAL_NZ order, matching what the kernel declares; the golden reads it back through
    ``unpack_nz``.
    """
    import torch

    from utils import pack_nz

    FP4_MAG = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    FP4_MID = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])  # nearest-grid bounds
    FP4_MAX, TINY = 6.0, 1e-20
    GROUP = 32
    CHUNK_ELEMS = 1 << 25    # elements per pass; unchunked this walks GiB-sized temporaries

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
    return pack_nz(w_i8.reshape(*shape)), scale.reshape(*lead, out)


def build_tensor_specs(expert_counts=None):
    from utils import int8_quant_per_row
    import torch
    from golden import TensorSpec

    # Across-layer-mean dequant std of the real DeepSeek-V4-Flash MXFP4 routed experts.
    ROUTED_DEQUANT_STD = {"w1": 2.47e-2, "w2": 2.44e-2, "w3": 2.46e-2}

    # Distribute B*S*TOPK token-expert pairs uniformly across local experts.
    total = B * S * M.num_experts_per_tok
    if expert_counts is None:
        counts = torch.bincount(torch.randint(0, N_LOCAL_EXPERTS, (total,)), minlength=N_LOCAL_EXPERTS).to(torch.int32)
    else:
        counts = torch.tensor(expert_counts, dtype=torch.int32)
        if counts.shape != (N_LOCAL_EXPERTS,) or bool(((counts < 0) | (counts > RECV_MAX)).any()):
            raise ValueError("expert_counts must contain one count in [0, RECV_MAX] per local expert")
    counts_2d = counts.reshape(N_LOCAL_EXPERTS, 1)

    # INT8 recv_x + per-row dequant scale. Tail rows are INT8 0 with scale 0,
    # so dequant produces 0.
    x_bf16 = torch.randn(N_LOCAL_EXPERTS, RECV_MAX, D, dtype=torch.bfloat16)
    valid_mask_3d = (torch.arange(RECV_MAX).reshape(1, RECV_MAX, 1) < counts.reshape(N_LOCAL_EXPERTS, 1, 1))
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

    # Per-row routing weight in [0, 1); tail rows (slot >= count) stay 0.
    recv_weights_pre = torch.rand(N_LOCAL_EXPERTS, RECV_MAX, dtype=torch.float32)
    recv_weights_pre = torch.where(valid_mask_2d, recv_weights_pre, torch.zeros_like(recv_weights_pre))

    def init_recv_weights():
        return recv_weights_pre

    # (int8, per-channel scale) on the real MXFP4 routed-expert quant grid.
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


def compare_expert_rows(actual, expected, *, inputs, **kwargs):
    """Compare packed active rows and require every inactive row to be zero."""
    from golden import ratio_reldiff
    import torch

    actual_rows = []
    expected_rows = []
    compare_tail = ratio_reldiff(valid_rows=0, zero_tail=True)
    for expert, count in enumerate(inputs["recv_expert_count"].reshape(-1).tolist()):
        passed, error = compare_tail(actual[expert, count:], expected[expert, count:], inputs=inputs, **kwargs)
        if not passed:
            return False, f"expert {expert}: {error}"
        actual_rows.append(actual[expert, :count])
        expected_rows.append(expected[expert, :count])
    compare = ratio_reldiff(diff_thd=2e-3, pct_thd=0.01)
    return compare(torch.cat(actual_rows), torch.cat(expected_rows), inputs=inputs, **kwargs)


if __name__ == "__main__":
    import subprocess
    import sys

    from golden import run
    import torch

    if args.case == "all":
        # Shapes are bound at import. Finish the specialized child before this process opens the device.
        subprocess.run([sys.executable, __file__, *sys.argv[1:], "--case", "grouped-medium"], check=True)

    boundary_counts = [0, 1, 15, 16, 17, 63, 64, 65, 127, 128, 129, 191, 192, 193, 255, 256]
    if RECV_TILE == 64:
        boundary_counts = [0, 1, 31, 32, 33, 47, 48, 49, 63, 64, 65, 95, 96, 97, RECV_MAX - 1, RECV_MAX]
    boundary_counts = [count for count in boundary_counts if count <= RECV_MAX]
    counts = [boundary_counts[expert % len(boundary_counts)] for expert in range(N_LOCAL_EXPERTS)]
    cases = {"random": None, "boundaries": counts}
    if args.case == "grouped-medium":
        # The first group fits M48. The 49th row sends the second group through the per-expert path.
        cases = {"grouped-medium": [33, 37, 47, 48, 33, 47, 48, 49]}
    elif args.case != "all":
        cases = {args.case: cases[args.case]}
    for case_name, expert_counts in cases.items():
        print(f"[CASE] {case_name}", flush=True)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            specs = build_tensor_specs(expert_counts)
        result = run(
            fn=expert_routed_test,
            specs=specs,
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
            compare_fn={"recv_y": compare_expert_rows},
        )
        if not result.passed:
            if result.error:
                print(result.error)
            raise SystemExit(1)
