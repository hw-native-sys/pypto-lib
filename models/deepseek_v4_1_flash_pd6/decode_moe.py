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
"""DeepSeek-V4.1 decode MoE with HC and expert parallelism."""

import argparse
import os
import sys
import pypto.language as pl
import pypto.language.distributed as pld
import config


def add_eplb_arguments(parser: argparse.ArgumentParser) -> None:
    """Register opt-in EPLB replica routing flags for V4.1 decode harnesses."""
    parser.add_argument(
        "--eplb",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="enable EPLB logical-to-physical expert replica routing",
    )
    parser.add_argument(
        "--logical-experts",
        type=int,
        default=None,
        help="number of target logical experts (defaults to EP * experts-per-rank)",
    )
    parser.add_argument(
        "--draft-logical-experts",
        type=int,
        default=None,
        help="number of drafter logical experts (defaults to EP * draft-experts-per-rank)",
    )
    parser.add_argument(
        "--eplb-max-replicas",
        type=int,
        default=8,
        help="width of logical_to_physical replica lookup table",
    )


def _parse_eplb_options():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    add_eplb_arguments(parser)
    opts = parser.parse_known_args(sys.argv[1:])[0]
    if not opts.eplb and os.environ.get("PYPTO_V41_EPLB") == "1":
        opts.eplb = True
    if opts.eplb_max_replicas <= 0:
        parser.error("--eplb-max-replicas must be positive")
    return opts


_eplb_options = _parse_eplb_options()
EPLB_ENABLED = bool(_eplb_options.eplb)
REQUESTED_LOGICAL_EXPERTS = _eplb_options.logical_experts
REQUESTED_DRAFT_LOGICAL_EXPERTS = _eplb_options.draft_logical_experts
EPLB_MAX_REPLICAS = int(_eplb_options.eplb_max_replicas)


MAX_LOGICAL_EXPERTS = config.FLASH.n_routed_experts


def resolve_logical_experts(requested, physical_total: int, topk: int) -> int:
    """Resolve logical expert count independently from physical slot count."""
    logical = physical_total if requested is None else int(requested)
    max_logical = min(physical_total, MAX_LOGICAL_EXPERTS)
    if not topk <= logical <= max_logical:
        raise ValueError(
            f"logical experts ({logical}) must be in [{topk}, {max_logical}] "
            f"(physical_total={physical_total}, max_logical={MAX_LOGICAL_EXPERTS})"
        )
    if not EPLB_ENABLED and logical != physical_total:
        raise ValueError(
            f"--logical-experts={logical} differs from physical_total={physical_total}; pass --eplb"
        )
    return logical


def parse_expert_token():
    flags = ("--experts-per-rank", "--num-tokens", "--num-tokens-per-rank")
    values = {}
    for index, argument in enumerate(sys.argv):
        flag, separator, value = argument.partition("=")
        if flag not in flags or flag in values:
            continue
        if not separator:
            if index + 1 == len(sys.argv):
                raise ValueError(f"{flag} requires a value")
            value = sys.argv[index + 1]
        values[flag] = value
    experts = int(values["--experts-per-rank"]) if "--experts-per-rank" in values else None
    tokens = values.get("--num-tokens-per-rank", values.get("--num-tokens", str(config.MOE_TOKENS)))
    counts = [int(value) for value in tokens.split(",")]
    capacity = max(1, max(counts)) if __name__ == "__main__" else max(config.MOE_TOKENS, max(counts))
    return experts, capacity


# Resolve entry dimensions before importing kernels.
_requested_experts, _token_capacity = parse_expert_token()
N_LOCAL_EXPERTS = config.N_LOCAL_EXPERTS if _requested_experts is None else _requested_experts
# The EP2 full-forward smoke fixture uses a bounded weight bank.
FORWARD_LOCAL_EXPERTS = 64 if config.EP_SIZE == 2 and _requested_experts is None else N_LOCAL_EXPERTS
config.set_moe_tokens((_token_capacity + 15) // 16 * 16)
_test_experts = config.EP_SIZE * N_LOCAL_EXPERTS
if N_LOCAL_EXPERTS <= 0 or not config.FLASH.num_experts_per_tok <= _test_experts <= 1024:
    raise ValueError("--experts-per-rank must give between TopK and 1024 total routed physical slots")


from config import FLASH as M, EP_SIZE, MOE_TOKENS, MOE_RECV_MAX, T_DYN
from gate import gate, route_tokens
from expert_shared import SWIGLU_WORKER_TILE, W13_WORKER_TILE, W2_WORKER_TILE, expert_shared
from mega_moe import (
    FP4_PANEL_ROWS, forward_routed_weight_spec,
    megamoe, use_packed_decode_weights, workspace_layout,
)
from expert_routed import (
    ROUTED_CUBE_WORKER_TILE, ROUTED_VECTOR_WORKER_TILE, dispatch,
    MX_PACKED_LANE_COLS, MX_W1_PACKED_ROWS, MX_W2_PACKED_ROWS, MX_W3_PACKED_ROWS, expert_routed_scatter,
)
from hc import mega_mhc_moe


# model config
D = M.hidden_size
HC_MULT = M.hc_mult
HC_DIM = M.hc_dim
MIX_HC = M.mix_hc
TOPK = M.num_experts_per_tok
N_PHYSICAL_SLOTS = EP_SIZE * N_LOCAL_EXPERTS
N_EXPERTS = resolve_logical_experts(REQUESTED_LOGICAL_EXPERTS, N_PHYSICAL_SLOTS, TOPK)
MOE_INTER = M.moe_intermediate_size
MX_GROUP = M.weight_block_size[0]


BALANCED_ROUTING = "--balanced-routing" in sys.argv

# EP transport layout
RECV_MAX = MOE_RECV_MAX
ROUTE_WIDTH = 8
T = MOE_TOKENS
N_RANKS = EP_SIZE
N_LOCAL = N_LOCAL_EXPERTS
K_SCALE = D // MX_GROUP
MAX_PER_SRC = T
IDX_PAD = ROUTE_WIDTH
SIGNAL_PAD = 128  # 512-byte padded monotonic counter lane

# tiling
COMBINE_T_TILE = 2

# Main decode worker budgets, ordered as W13 Cube, W2 Cube, SwiGLU Vector.
FULL_ROUTED_CUBES, FULL_ROUTED_VECTORS = 32, 64
SHORT_SHARED_W13, SHORT_SHARED_W2, SHORT_SHARED_ACT = 18, 10, 32
SHORT_TOKEN_LIMIT = 80
LONG_TOKEN_MIN = 256
SHORT_EXPERT_ROWS_MIN = 32
LONG_EXPERT_ROWS_MIN = 64
DENSE_EXPERT_ROWS = 128


MOE_WORKSPACE_BYTES, MOE_INPUT_PAYLOAD_OFFSET, MOE_INPUT_SCALE_OFFSET = workspace_layout(EP_SIZE, N_LOCAL_EXPERTS, MOE_TOKENS, TOPK, D, MOE_INTER)


@pl.jit.inline(auto_scope=False)
def initialize_balanced_routes(
    routes: pl.Out[pl.Tensor],
    num_tokens: pl.Scalar[pl.INT32],
    rank: pl.Scalar[pl.INT32],
    local_experts: pl.constexpr,
    topk: pl.constexpr,
):
    """Write the equal-token balanced-routing fixture used by the MoE entry."""
    capacity = pl.tensor.dim(routes, 0)
    with pl.spmd(32, name_hint="initialize_balanced_routes"):
        core = pl.tile.get_block_idx()
        expanded = num_tokens * topk
        rank_offset = rank * expanded + rank
        for row in pl.range(core, capacity, 32):
            values = pl.tile.full([1, 8], dtype=pl.INT32, value=0)
            for lane in pl.unroll(topk):
                offset = row * topk + lane + rank_offset
                peer = offset % N_RANKS
                expert = offset // N_RANKS % local_experts
                expert_id = pl.cast(peer * local_experts + expert, pl.INT32)
                pl.tile.write(values, [0, lane], expert_id)
            valid_values = pl.set_validshape(values, 1, topk)
            routes = pl.store(valid_values, [row, 0], routes)
    return routes


@pl.jit.inline(auto_scope=False)
def clear_moe_signals(
    completion_anchor: pl.Tensor,
    data_arrived: pld.DistributedTensor,
    combine_arrived: pld.DistributedTensor,
    anchor_indices: pl.constexpr,
):
    """Clear a completed entry's MoE arrival signals."""
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="moe_signal_clear", allow_early_resolve=False):
        anchor = pl.read(completion_anchor, anchor_indices)
        zero = pl.cast(0, pl.INT32)
        for peer in pl.range(EP_SIZE):
            pl.write(data_arrived, [peer, 0, 0], zero)
            pl.write(combine_arrived, [peer, 0, 0], zero)
        pl.write(completion_anchor, anchor_indices, anchor)
    return completion_anchor


@pl.jit.inline
def combine_scattered(
    shared_output: pl.Tensor[[T, D], pl.BF16],
    ffn_out: pl.Tensor[[T, D], pl.BF16],
    routed_output: pld.DistributedTensor,
    combine_arrived: pld.DistributedTensor,
    scatter_done: pl.Scalar[pl.TASK_ID],
    num_tokens: pl.Scalar[pl.INT32],
    my_rank: pl.Scalar[pl.INT32],
    moe_epoch: pl.Scalar[pl.INT32],
    topk: pl.constexpr = TOPK,
):
    with pl.spmd(N_RANKS, name_hint="combine_notify", deps=[scatter_done], allow_early_resolve=False) as notify_tid:
        peer = pl.tile.get_block_idx()
        if peer != my_rank:
            pld.system.notify(target=combine_arrived, peer=peer, offsets=[my_rank, 0, 0], value=moe_epoch, op=pld.NotifyOp.Set)

    peer_waits = pl.array.create(N_RANKS, pl.TASK_ID)
    for src in pl.range(N_RANKS):
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="combine_wait", deps=[scatter_done], no_dep_args=[combine_arrived]) as peer_wait:
            if src != my_rank:
                pld.system.defer_wait(signal=combine_arrived, offsets=[src, 0, 0], expected=moe_epoch, cmp=pld.WaitCmp.Ge)
        peer_waits[src] = peer_wait
    _cwait_tid = pl.system.task_dummy(deps=[peer_waits])

    # Wait for local and peer routed-output stores.
    routed_rows = pl.tensor.view(routed_output, [T, topk * D])
    with pl.spmd(pl.min((T + COMBINE_T_TILE - 1) // COMBINE_T_TILE, 64), name_hint="combine_reduce", deps=[_cwait_tid, notify_tid]) as ready:
        core = pl.tile.get_block_idx()
        for t in pl.range(core * COMBINE_T_TILE, T, 64 * COMBINE_T_TILE):
            rows = pl.min(COMBINE_T_TILE, T - t)
            active_rows = pl.min(rows, pl.max(num_tokens - t, 0))
            result = pl.tile.full([COMBINE_T_TILE, D], dtype=pl.BF16, value=0.0)
            if active_rows > 0:
                shared_row = pl.load(shared_output, [t, 0], [COMBINE_T_TILE, D], valid_shape=[active_rows, D])
                acc = pl.cast(shared_row, target_type=pl.FP32)
                for k in pl.pipeline(topk, stage=2):
                    routed_row = pl.load(routed_rows, [t, k * D], [COMBINE_T_TILE, D], valid_shape=[active_rows, D])
                    routed_fp32 = pl.cast(routed_row, target_type=pl.FP32)
                    acc = pl.add(acc, routed_fp32)
                ffn_row = pl.cast(acc, target_type=pl.BF16, mode="rint")
                result = pl.tile.assemble(result, ffn_row, [0, 0])
            result_valid = pl.set_validshape(result, rows, D)
            ffn_out = pl.store(result_valid, [t, 0], ffn_out)
    return ready


@pl.jit.inline(auto_scope=False)
def _decode_ffn_workers(num_tokens: pl.Scalar[pl.INT32], local_experts: pl.constexpr, topk: pl.constexpr):
    """Select launch sizes from the active rows on this rank and the balanced expert workload."""
    rw13 = pl.cast(ROUTED_CUBE_WORKER_TILE, pl.INT32)
    rw2 = pl.cast(ROUTED_CUBE_WORKER_TILE, pl.INT32)
    ract = pl.cast(ROUTED_VECTOR_WORKER_TILE, pl.INT32)
    sw13 = pl.cast(W13_WORKER_TILE, pl.INT32)
    sw2 = pl.cast(W2_WORKER_TILE, pl.INT32)
    sact = pl.cast(SWIGLU_WORKER_TILE, pl.INT32)
    if topk == 6:
        routed_rows = num_tokens * topk
        if num_tokens <= SHORT_TOKEN_LIMIT:
            if routed_rows >= local_experts * SHORT_EXPERT_ROWS_MIN:
                rw13 = pl.cast(FULL_ROUTED_CUBES, pl.INT32)
                rw2 = pl.cast(FULL_ROUTED_CUBES, pl.INT32)
                ract = pl.cast(FULL_ROUTED_VECTORS, pl.INT32)
                sw13 = pl.cast(SHORT_SHARED_W13, pl.INT32)
                sw2 = pl.cast(SHORT_SHARED_W2, pl.INT32)
                sact = pl.cast(SHORT_SHARED_ACT, pl.INT32)
        elif (num_tokens >= LONG_TOKEN_MIN) and (routed_rows >= local_experts * LONG_EXPERT_ROWS_MIN):
            rw13 = pl.cast(FULL_ROUTED_CUBES, pl.INT32)
            rw2 = pl.cast(FULL_ROUTED_CUBES, pl.INT32)
            ract = pl.cast(FULL_ROUTED_VECTORS, pl.INT32)
            sw13 = pl.cast(18, pl.INT32)
            sw2 = pl.cast(20, pl.INT32)
            sact = pl.cast(8, pl.INT32)
            if routed_rows >= local_experts * DENSE_EXPERT_ROWS:
                sw13 = pl.cast(16, pl.INT32)
                sw2 = pl.cast(16, pl.INT32)
    return rw13, rw2, ract, sw13, sw2, sact


@pl.jit.inline(auto_scope=False)
def decode_moe(
    x_norm: pl.Tensor[[T_DYN, D], pl.BF16],
    gate_weight: pl.Tensor,
    correction_bias: pl.Tensor,
    routed_w1: pl.Tensor,
    routed_w1_scale: pl.Tensor[None, pl.FP8E8M0, pl.MX_B_NN],
    routed_w2: pl.Tensor,
    routed_w2_scale: pl.Tensor[None, pl.FP8E8M0, pl.MX_B_NN],
    routed_w3: pl.Tensor,
    routed_w3_scale: pl.Tensor[None, pl.FP8E8M0, pl.MX_B_NN],
    shared_w1: pl.Tensor[[D, MOE_INTER], pl.FP8E4M3FN],
    shared_w1_scale: pl.Tensor[[D // MX_GROUP, MOE_INTER], pl.FP8E8M0, pl.MX_B_NN],
    shared_w2: pl.Tensor[[MOE_INTER, D], pl.FP8E4M3FN],
    shared_w2_scale: pl.Tensor[[MOE_INTER // MX_GROUP, D], pl.FP8E8M0, pl.MX_B_NN],
    shared_w3: pl.Tensor[[D, MOE_INTER], pl.FP8E4M3FN],
    shared_w3_scale: pl.Tensor[[D // MX_GROUP, MOE_INTER], pl.FP8E8M0, pl.MX_B_NN],
    output: pl.Out[pl.Tensor[[T_DYN, D], pl.BF16]],
    recv_meta: pld.DistributedTensor,
    recv_x: pld.DistributedTensor,
    recv_routes: pld.DistributedTensor,
    data_arrived: pld.DistributedTensor,
    routed_output: pld.DistributedTensor,
    combine_arrived: pld.DistributedTensor,
    num_tokens: pl.Scalar[pl.INT32],
    ep_rank: pl.Scalar[pl.INT32],
    moe_epoch: pl.Scalar[pl.INT32],
    force_topk: pl.Tensor,
    recv_x_local: pl.Tensor,
    recv_x_last_use: pl.Array[1, pl.TASK_ID],
    local_experts: pl.constexpr = N_LOCAL_EXPERTS,
    topk: pl.constexpr = TOPK,
    dispatch_worker_limit: pl.constexpr = 0,
) -> pl.Scalar[pl.TASK_ID]:
    """Route normalized BF16 tokens through separate dispatch, expert and combine kernels."""
    pl.static_assert(gate_weight.shape[0] == EP_SIZE * local_experts, "Split MoE requires one slot per expert")
    t = MOE_TOKENS
    rw13, rw2, ract, sw13, sw2, sact = _decode_ffn_workers(num_tokens, local_experts, topk)
    # MoE transport and routed-result scope.
    with pl.scope():
        x_norm_mx = pl.create_tensor([t, D], dtype=pl.FP8E4M3FN)
        x_norm_scale = pl.create_tensor([1, t * (D // MX_GROUP)], dtype=pl.FP8E8M0)
        indices = pl.create_tensor([MOE_TOKENS, topk], dtype=pl.INT32)
        weights = pl.create_tensor([t, topk], dtype=pl.FP32)
        gate(
            x_norm, gate_weight, correction_bias, num_tokens,
            x_norm_mx, x_norm_scale, indices, weights, n_experts=EP_SIZE * local_experts, topk=topk,
        )
        if BALANCED_ROUTING:
            dispatch_indices = force_topk
        else:
            dispatch_indices = indices

        shared_output = pl.create_tensor([t, D], dtype=pl.BF16)
        shared_result = expert_shared(
            x_norm_mx, x_norm_scale,
            shared_w1, shared_w1_scale,
            shared_w3, shared_w3_scale,
            shared_w2, shared_w2_scale,
            shared_output, sw13, sw2, sact,
        )

        # Contiguous ND backing for the routed-expert MX_A_ZZ view.
        recv_scale_local_backing = pl.create_tensor([1, local_experts * RECV_MAX * (D // MX_GROUP)], dtype=pl.FP8E8M0)
        recv_weight_local = pl.create_tensor([local_experts, RECV_MAX], dtype=pl.FP32)
        recv_route_local = pl.create_tensor([local_experts, RECV_MAX], dtype=pl.INT32)
        recv_count_local = pl.create_tensor([local_experts, 1], dtype=pl.INT32)
        recv_meta_local = pl.create_tensor([EP_SIZE, local_experts], dtype=pl.INT32)
        dispatch(
            dispatch_indices, x_norm_mx, x_norm_scale, weights,
            recv_x_local, recv_scale_local_backing,
            recv_weight_local, recv_route_local, recv_count_local, recv_meta_local,
            recv_meta, recv_x, recv_routes,
            data_arrived, num_tokens, ep_rank, moe_epoch, recv_x_last_use[0],
            local_experts=local_experts, topk=topk, dispatch_worker_limit=dispatch_worker_limit,
        )

        scatter_done = expert_routed_scatter(
            recv_x_local, recv_scale_local_backing,
            recv_weight_local, recv_count_local,
            routed_w1, routed_w1_scale, routed_w3, routed_w3_scale,
            routed_w2, routed_w2_scale,
            recv_route_local, recv_meta_local,
            routed_output, local_experts=local_experts, topk=topk,
            w13_workers=rw13, w2_workers=rw2, swiglu_workers=ract,
        )
        ready = combine_scattered(
            shared_result, output,
            routed_output, combine_arrived,
            scatter_done,
            num_tokens, ep_rank, moe_epoch, topk=topk,
        )
        recv_x_last_use[0] = scatter_done
    return ready


# The standalone entry owns the resident upload. Layer/forward callers
# pass weights in the public FP4 layout unless they opt into the packed ABI.
PACK_ROUTED_WEIGHTS = __name__ == "__main__" and use_packed_decode_weights(MOE_TOKENS, N_LOCAL_EXPERTS, TOPK)
PANEL_ROWS = FP4_PANEL_ROWS if PACK_ROUTED_WEIGHTS else 1
WEIGHT_PANEL_BYTES = PANEL_ROWS * MX_PACKED_LANE_COLS
W1_DEVICE_ROWS = MX_W1_PACKED_ROWS // PANEL_ROWS
W2_DEVICE_ROWS = MX_W2_PACKED_ROWS // PANEL_ROWS
W3_DEVICE_ROWS = MX_W3_PACKED_ROWS // PANEL_ROWS
@pl.jit.inline(auto_scope=False)
def decode_megamoe(
    indices: pl.Tensor,
    normalized: pl.Tensor,
    weights: pl.Tensor,
    output: pl.Tensor,
    w1: pl.Tensor,
    w1_scale: pl.Tensor[None, pl.FP8E8M0, pl.MX_B_NN],
    w3: pl.Tensor,
    w3_scale: pl.Tensor[None, pl.FP8E8M0, pl.MX_B_NN],
    w2: pl.Tensor,
    w2_scale: pl.Tensor[None, pl.FP8E8M0, pl.MX_B_NN],
    shared_w1: pl.Tensor,
    shared_w1_scale: pl.Tensor[None, pl.FP8E8M0, pl.MX_B_NN],
    shared_w3: pl.Tensor,
    shared_w3_scale: pl.Tensor[None, pl.FP8E8M0, pl.MX_B_NN],
    shared_w2: pl.Tensor,
    shared_w2_scale: pl.Tensor[None, pl.FP8E8M0, pl.MX_B_NN],
    workspace: pld.DistributedTensor,
    num_tokens: pl.Scalar[pl.INT32],
):
    """Run MegaMoE on the MXFP8 activations prepared by MegaMHC."""
    return megamoe(
        indices, normalized, weights, output,
        w1, w1_scale, w3, w3_scale, w2, w2_scale,
        shared_w1, shared_w1_scale, shared_w3, shared_w3_scale, shared_w2, shared_w2_scale,
        workspace, num_tokens, prepared_input=True, native_w13_layer=0,
    )


@pl.jit.inline(auto_scope=False)
def eplb_map_routes(
    logical_ids: pl.Tensor,
    logical_to_physical: pl.Tensor,
    replica_count: pl.Tensor,
    physical_ids: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    rank: pl.Scalar[pl.INT32],
    layer_id: pl.Scalar[pl.INT32],
    n_logical: pl.constexpr,
    n_ranks: pl.constexpr,
    local_experts: pl.constexpr,
    topk: pl.constexpr,
    bank_layers: pl.constexpr,
    balanced: pl.constexpr = False,
):
    """Map logical top-k expert IDs to physical EP slots via EPLB replica tables."""
    capacity = pl.tensor.dim(logical_ids, 0)
    workers = pl.min(capacity, pl.system.available_aiv_count())
    layer_base = (layer_id % bank_layers) * n_logical
    with pl.spmd(workers, name_hint="eplb_select_replica"):
        core = pl.tile.get_block_idx()
        for row in pl.range(core, capacity, workers):
            values = pl.tile.full([1, 8], dtype=pl.INT32, value=0)
            for lane in pl.unroll(topk):
                logical = pl.read(logical_ids, [row, lane])
                phys = pl.cast(0, pl.INT32)
                if row < num_tokens and logical >= 0 and logical < n_logical:
                    table_row = layer_base + logical
                    cnt = pl.max(pl.read(replica_count, [table_row]), 1)
                    seed = row + lane * 3 + rank * 7 + layer_id * 11
                    replica = seed % cnt
                    phys = pl.read(logical_to_physical, [table_row, replica])
                    if balanced:
                        expanded = num_tokens * topk
                        rank_offset = rank * expanded + rank
                        offset = row * topk + lane + rank_offset
                        peer = offset % n_ranks
                        local_slot = (offset // n_ranks) % local_experts
                        balanced_phys = pl.cast(peer * local_experts + local_slot, pl.INT32)
                        if phys >= 0:
                            phys = balanced_phys
                pl.tile.write(values, [0, lane], phys)
            valid_values = pl.set_validshape(values, 1, topk)
            physical_ids = pl.store(valid_values, [row, 0], physical_ids)
    return physical_ids


@pl.jit.inline(auto_scope=False)
def route_decode_megamoe(
    x_norm: pl.Tensor, gate_weight: pl.Tensor, correction_bias: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32], force_topk: pl.Tensor,
    local_experts: pl.constexpr, topk: pl.constexpr, n_logical: pl.constexpr,
):
    """Select the routes and weights for the native MegaMoE launch."""
    pl.static_assert(
        n_logical == EP_SIZE * local_experts,
        "Non-EPLB routing requires one slot per logical expert. Use the EPLB path with replica tables.",
    )
    indices = pl.create_tensor([MOE_TOKENS, topk], dtype=pl.INT32)
    weights = pl.create_tensor([MOE_TOKENS, topk], dtype=pl.FP32)
    route_tokens(
        x_norm, gate_weight, correction_bias, num_tokens, indices, weights,
        n_experts=n_logical, topk=topk, capacity=MOE_TOKENS, fused_prefill=False,
    )
    if BALANCED_ROUTING:
        dispatch_indices = force_topk
    else:
        dispatch_indices = indices
    return dispatch_indices, weights


@pl.jit.inline(auto_scope=False)
def route_decode_megamoe_eplb(
    x_norm: pl.Tensor, gate_weight: pl.Tensor, correction_bias: pl.Tensor,
    num_tokens: pl.Scalar[pl.INT32],
    eplb_l2p: pl.Tensor, eplb_rc: pl.Tensor,
    rank: pl.Scalar[pl.INT32], layer_id: pl.Scalar[pl.INT32],
    local_experts: pl.constexpr, topk: pl.constexpr,
    n_logical: pl.constexpr, bank_layers: pl.constexpr,
):
    """Route over logical experts and map selected IDs to physical EP slots via EPLB."""
    indices = pl.create_tensor([MOE_TOKENS, topk], dtype=pl.INT32)
    weights = pl.create_tensor([MOE_TOKENS, topk], dtype=pl.FP32)
    route_tokens(
        x_norm, gate_weight, correction_bias, num_tokens, indices, weights,
        n_experts=n_logical, topk=topk, capacity=MOE_TOKENS, fused_prefill=False,
    )
    mapped_indices = pl.create_tensor([MOE_TOKENS, topk], dtype=pl.INT32)
    dispatch_indices = eplb_map_routes(
        indices, eplb_l2p, eplb_rc, mapped_indices,
        num_tokens, rank, layer_id,
        n_logical, EP_SIZE, local_experts, topk, bank_layers,
        balanced=BALANCED_ROUTING,
    )
    return dispatch_indices, weights


@pl.jit
def l2_megamoe(
    previous: pl.Tensor[[T_DYN, D], pl.BF16],
    residual: pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16],
    prev_post_mix: pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32],
    prev_residual_mix: pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32],
    pre_mix: pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32],
    hc_ffn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[3], pl.FP32],
    hc_ffn_base: pl.Tensor[[MIX_HC], pl.FP32],
    norm_weight: pl.Tensor[[D], pl.BF16],
    gate_weight: pl.Tensor[[N_EXPERTS, D], pl.BF16],
    correction_bias: pl.Tensor[[N_EXPERTS], pl.FP32],
    routed_w1: pl.Tensor[[N_LOCAL_EXPERTS, W1_DEVICE_ROWS, WEIGHT_PANEL_BYTES], pl.UINT8],
    routed_w1_scale: pl.Tensor[[N_LOCAL_EXPERTS * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0, pl.MX_B_NN],
    routed_w2: pl.Tensor[[N_LOCAL_EXPERTS, W2_DEVICE_ROWS, WEIGHT_PANEL_BYTES], pl.UINT8],
    routed_w2_scale: pl.Tensor[[N_LOCAL_EXPERTS * (MOE_INTER // MX_GROUP), D], pl.FP8E8M0, pl.MX_B_NN],
    routed_w3: pl.Tensor[[N_LOCAL_EXPERTS, W3_DEVICE_ROWS, WEIGHT_PANEL_BYTES], pl.UINT8],
    routed_w3_scale: pl.Tensor[[N_LOCAL_EXPERTS * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0, pl.MX_B_NN],
    shared_w1: pl.Tensor[[D, MOE_INTER], pl.FP8E4M3FN],
    shared_w1_scale: pl.Tensor[[D // MX_GROUP, MOE_INTER], pl.FP8E8M0, pl.MX_B_NN],
    shared_w2: pl.Tensor[[MOE_INTER, D], pl.FP8E4M3FN],
    shared_w2_scale: pl.Tensor[[MOE_INTER // MX_GROUP, D], pl.FP8E8M0, pl.MX_B_NN],
    shared_w3: pl.Tensor[[D, MOE_INTER], pl.FP8E4M3FN],
    shared_w3_scale: pl.Tensor[[D // MX_GROUP, MOE_INTER], pl.FP8E8M0, pl.MX_B_NN],
    moe_workspace: pld.DistributedTensor,
    num_tokens: pl.Tensor[[EP_SIZE], pl.INT32],
    force_topk: pl.Tensor[[MOE_TOKENS, TOPK], pl.INT32],
    output: pl.InOut[pl.Tensor[[T_DYN, D], pl.BF16]],
    next_residual: pl.Out[pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16]],
    next_post_mix: pl.Out[pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32]],
    next_residual_mix: pl.Out[pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32]],
    ep_rank: pl.Scalar[pl.INT32],
    next_pre_mix: pl.Out[pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32]],
):
    """Apply the previous attention post and run the current FFN."""
    previous.bind_dynamic(0, T_DYN)
    local_num_tokens = pl.read(num_tokens, [ep_rank])
    mhc_rows = pl.tensor.dim(previous, 0)
    x_norm = pl.create_tensor([mhc_rows, D], dtype=pl.BF16)
    mega_mhc_moe(
        previous, residual, pre_mix, prev_post_mix, prev_residual_mix,
        hc_ffn_fn, hc_ffn_scale, hc_ffn_base, norm_weight,
        next_residual, next_pre_mix, next_post_mix, next_residual_mix,
        x_norm, moe_workspace, MOE_INPUT_PAYLOAD_OFFSET, MOE_INPUT_SCALE_OFFSET,
    )
    moe_indices, moe_weights = route_decode_megamoe(
        x_norm, gate_weight, correction_bias, local_num_tokens, force_topk,
        N_LOCAL_EXPERTS, TOPK, N_EXPERTS,
    )
    decode_megamoe(
        moe_indices, x_norm, moe_weights, output,
        routed_w1, routed_w1_scale, routed_w3, routed_w3_scale, routed_w2, routed_w2_scale,
        shared_w1, shared_w1_scale, shared_w3, shared_w3_scale, shared_w2, shared_w2_scale,
        moe_workspace, local_num_tokens,
    )


@pl.jit.host
def l3_megamoe(
    previous: pl.Tensor[[EP_SIZE, MOE_TOKENS, D], pl.BF16],
    residual: pl.Tensor[[EP_SIZE, MOE_TOKENS, HC_MULT, D], pl.BF16],
    prev_post_mix: pl.Tensor[[EP_SIZE, MOE_TOKENS, HC_MULT, 1], pl.FP32],
    prev_residual_mix: pl.Tensor[[EP_SIZE, MOE_TOKENS, HC_MULT, HC_MULT], pl.FP32],
    pre_mix: pl.Tensor[[EP_SIZE, MOE_TOKENS, HC_MULT, 1], pl.FP32],
    hc_ffn_fn: pl.Array[EP_SIZE, pl.Tensor[[MIX_HC, HC_DIM], pl.FP32]],
    hc_ffn_scale: pl.Array[EP_SIZE, pl.Tensor[[3], pl.FP32]],
    hc_ffn_base: pl.Array[EP_SIZE, pl.Tensor[[MIX_HC], pl.FP32]],
    norm_weight: pl.Array[EP_SIZE, pl.Tensor[[D], pl.BF16]],
    gate_weight: pl.Array[EP_SIZE, pl.Tensor[[N_EXPERTS, D], pl.BF16]],
    correction_bias: pl.Array[EP_SIZE, pl.Tensor[[N_EXPERTS], pl.FP32]],
    routed_w1: pl.Array[EP_SIZE, pl.Tensor[[N_LOCAL_EXPERTS, W1_DEVICE_ROWS, WEIGHT_PANEL_BYTES], pl.UINT8]],
    routed_w1_scale: pl.Array[EP_SIZE, pl.Tensor[[N_LOCAL_EXPERTS * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0]],
    routed_w2: pl.Array[EP_SIZE, pl.Tensor[[N_LOCAL_EXPERTS, W2_DEVICE_ROWS, WEIGHT_PANEL_BYTES], pl.UINT8]],
    routed_w2_scale: pl.Array[EP_SIZE, pl.Tensor[[N_LOCAL_EXPERTS * (MOE_INTER // MX_GROUP), D], pl.FP8E8M0]],
    routed_w3: pl.Array[EP_SIZE, pl.Tensor[[N_LOCAL_EXPERTS, W3_DEVICE_ROWS, WEIGHT_PANEL_BYTES], pl.UINT8]],
    routed_w3_scale: pl.Array[EP_SIZE, pl.Tensor[[N_LOCAL_EXPERTS * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0]],
    shared_w1: pl.Array[EP_SIZE, pl.Tensor[[D, MOE_INTER], pl.FP8E4M3FN]],
    shared_w1_scale: pl.Array[EP_SIZE, pl.Tensor[[D // MX_GROUP, MOE_INTER], pl.FP8E8M0]],
    shared_w2: pl.Array[EP_SIZE, pl.Tensor[[MOE_INTER, D], pl.FP8E4M3FN]],
    shared_w2_scale: pl.Array[EP_SIZE, pl.Tensor[[MOE_INTER // MX_GROUP, D], pl.FP8E8M0]],
    shared_w3: pl.Array[EP_SIZE, pl.Tensor[[D, MOE_INTER], pl.FP8E4M3FN]],
    shared_w3_scale: pl.Array[EP_SIZE, pl.Tensor[[D // MX_GROUP, MOE_INTER], pl.FP8E8M0]],
    num_tokens: pl.Tensor[[EP_SIZE], pl.INT32],
    force_topk: pl.Array[EP_SIZE, pl.Tensor[[MOE_TOKENS, TOPK], pl.INT32]],
    output: pl.InOut[pl.Tensor[[EP_SIZE, MOE_TOKENS, D], pl.BF16]],
    next_residual: pl.Out[pl.Tensor[[EP_SIZE, MOE_TOKENS, HC_MULT, D], pl.BF16]],
    next_post_mix: pl.Out[pl.Tensor[[EP_SIZE, MOE_TOKENS, HC_MULT, 1], pl.FP32]],
    next_residual_mix: pl.Out[pl.Tensor[[EP_SIZE, MOE_TOKENS, HC_MULT, HC_MULT], pl.FP32]],
    moe_epoch: pl.Scalar[pl.INT32],
    next_pre_mix: pl.Out[pl.Tensor[[EP_SIZE, MOE_TOKENS, HC_MULT, 1], pl.FP32]],
):
    """Dispatch the lazy HC and MoE work on each EP rank."""
    moe_workspace_buf = pld.alloc_window_buffer([MOE_WORKSPACE_BYTES], dtype=pl.UINT8)

    rank_count = pld.world_size()
    for r in pl.range(rank_count):
        moe_workspace = pld.window(moe_workspace_buf, [MOE_WORKSPACE_BYTES], dtype=pl.UINT8)
        # Per-rank MX_B_NN scale views.
        routed_w1_scale_r: pl.Tensor[[N_LOCAL_EXPERTS * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0, pl.MX_B_NN] = routed_w1_scale[r]
        routed_w2_scale_r: pl.Tensor[[N_LOCAL_EXPERTS * (MOE_INTER // MX_GROUP), D], pl.FP8E8M0, pl.MX_B_NN] = routed_w2_scale[r]
        routed_w3_scale_r: pl.Tensor[[N_LOCAL_EXPERTS * (D // MX_GROUP), MOE_INTER], pl.FP8E8M0, pl.MX_B_NN] = routed_w3_scale[r]
        shared_w1_scale_r: pl.Tensor[[D // MX_GROUP, MOE_INTER], pl.FP8E8M0, pl.MX_B_NN] = shared_w1_scale[r]
        shared_w2_scale_r: pl.Tensor[[MOE_INTER // MX_GROUP, D], pl.FP8E8M0, pl.MX_B_NN] = shared_w2_scale[r]
        shared_w3_scale_r: pl.Tensor[[D // MX_GROUP, MOE_INTER], pl.FP8E8M0, pl.MX_B_NN] = shared_w3_scale[r]
        l2_megamoe(
            previous[r], residual[r], prev_post_mix[r], prev_residual_mix[r], pre_mix[r],
            hc_ffn_fn[r], hc_ffn_scale[r], hc_ffn_base[r],
            norm_weight[r], gate_weight[r], correction_bias[r],
            routed_w1[r], routed_w1_scale_r, routed_w2[r], routed_w2_scale_r,
            routed_w3[r], routed_w3_scale_r, shared_w1[r], shared_w1_scale_r,
            shared_w2[r], shared_w2_scale_r, shared_w3[r], shared_w3_scale_r,
            moe_workspace, num_tokens, force_topk[r], output[r], next_residual[r],
            next_post_mix[r],
            next_residual_mix[r], r, next_pre_mix[r], device=r,
        )


def _normalise_num_tokens(value):
    """Return validated local-token counts for every EP source rank."""
    import torch

    counts = torch.as_tensor(value, dtype=torch.int32).reshape(-1)
    if counts.numel() == 1:
        counts = counts.repeat(EP_SIZE)
    if counts.numel() != EP_SIZE:
        raise ValueError(f'num_tokens must be a scalar or contain {EP_SIZE} counts, got shape {tuple(counts.shape)}')
    if bool((counts < 0).any()) or bool((counts > MOE_TOKENS).any()):
        raise ValueError(f'num_tokens values must be in [0, {MOE_TOKENS}], got {counts.tolist()}')
    if BALANCED_ROUTING:
        if not bool((counts == counts[0]).all()) or int(counts[0]) * TOPK % EP_SIZE:
            raise ValueError("balanced routing requires equal token counts and per-rank routes divisible by EP")
    return counts.contiguous()


def _route_bias(experts=N_EXPERTS):
    """Build correction biases for TopK expert ids spread across ranks."""
    import torch

    selected = (torch.arange(TOPK, dtype=torch.int64) * max(1, experts // TOPK))
    selected = torch.remainder(selected, experts)
    bias = torch.full((experts,), -1.0, dtype=torch.float32)
    bias[selected] = 4.0
    return bias


def reference_balanced_routes(counts):
    """Match the device's balanced expert IDs for each rank's active rows."""
    import torch

    force_topk = torch.zeros(EP_SIZE, MOE_TOKENS, TOPK, dtype=torch.int32)
    for rank in range(EP_SIZE):
        active = int(counts[rank])
        expanded = active * TOPK
        slots = torch.arange(expanded, dtype=torch.int64)
        offsets = slots + expanded * rank + rank
        dst = offsets % EP_SIZE
        local_expert = offsets // EP_SIZE % N_LOCAL_EXPERTS
        force_topk[rank, :active] = (dst * N_LOCAL_EXPERTS + local_expert).reshape(active, TOPK)
    return force_topk


def build_moe_specs(num_tokens=MOE_TOKENS, *, initialize=True, lazy_hc=False):
    """Build HC, expert weights, EP outputs, and runtime specifications."""
    import math
    import torch
    from functools import partial
    from golden import ScalarSpec, TensorSpec
    from expert_routed import ROUTED_DEQUANT_STD, gen_routed_mxfp4_weights
    from quant import generate_mxfp8_weight_kn

    counts = _normalise_num_tokens(num_tokens)
    torch.manual_seed(41)
    previous = (torch.randn(EP_SIZE, MOE_TOKENS, D) * 0.25).to(torch.bfloat16)
    norm_weight = torch.ones(EP_SIZE, D, dtype=torch.bfloat16)
    gate_weight = torch.randn(N_EXPERTS, D) / D ** 0.5
    gate_weight = gate_weight.unsqueeze(0).expand(EP_SIZE, -1, -1).contiguous()
    correction_bias = _route_bias().unsqueeze(0).expand(EP_SIZE, -1).contiguous()

    shapes = {
        "norm_weight": [EP_SIZE, D],
        "gate_weight": [EP_SIZE, N_EXPERTS, D],
        "correction_bias": [EP_SIZE, N_EXPERTS],
        "routed_w1": [EP_SIZE, N_LOCAL_EXPERTS, MX_W1_PACKED_ROWS, MX_PACKED_LANE_COLS],
        "routed_w1_scale": [EP_SIZE, N_LOCAL_EXPERTS * (D // MX_GROUP), MOE_INTER],
        "routed_w2": [EP_SIZE, N_LOCAL_EXPERTS, MX_W2_PACKED_ROWS, MX_PACKED_LANE_COLS],
        "routed_w2_scale": [EP_SIZE, N_LOCAL_EXPERTS * (MOE_INTER // MX_GROUP), D],
        "routed_w3": [EP_SIZE, N_LOCAL_EXPERTS, MX_W3_PACKED_ROWS, MX_PACKED_LANE_COLS],
        "routed_w3_scale": [EP_SIZE, N_LOCAL_EXPERTS * (D // MX_GROUP), MOE_INTER],
        "shared_w1": [EP_SIZE, D, MOE_INTER],
        "shared_w1_scale": [EP_SIZE, D // MX_GROUP, MOE_INTER],
        "shared_w2": [EP_SIZE, MOE_INTER, D],
        "shared_w2_scale": [EP_SIZE, MOE_INTER // MX_GROUP, D],
        "shared_w3": [EP_SIZE, D, MOE_INTER],
        "shared_w3_scale": [EP_SIZE, D // MX_GROUP, MOE_INTER],
        "x_hc": [EP_SIZE, MOE_TOKENS, HC_MULT, D],
        "pre_mix": [EP_SIZE, MOE_TOKENS, HC_MULT],
        "hc_ffn_fn": [EP_SIZE, MIX_HC, HC_DIM],
        "hc_ffn_scale": [EP_SIZE, 3],
        "hc_ffn_base": [EP_SIZE, MIX_HC],
        "next_pre_mix": [EP_SIZE, MOE_TOKENS, HC_MULT],
        "x_mixed": [EP_SIZE, MOE_TOKENS, D],
        "x_next": [EP_SIZE, MOE_TOKENS, HC_MULT, D],
        "num_tokens": [EP_SIZE],
        "force_topk": [EP_SIZE, MOE_TOKENS, TOPK],
    }
    values = {"norm_weight": norm_weight, "gate_weight": gate_weight, "correction_bias": correction_bias}
    if initialize:
        shards = [
            gen_routed_mxfp4_weights(N_LOCAL_EXPERTS, ROUTED_DEQUANT_STD, seed_base=rank * N_LOCAL_EXPERTS * 3)
            for rank in range(EP_SIZE)
        ]
        routed_names = ("routed_w1", "routed_w1_scale", "routed_w3", "routed_w3_scale", "routed_w2", "routed_w2_scale")
        for index, name in enumerate(routed_names):
            values[name] = torch.stack([shard[index] for shard in shards])
        for name, out_dim, in_dim, std, chan_cv, seed in (
            ("shared_w1", MOE_INTER, D, 1.71e-2, 0.50, 101),
            ("shared_w3", MOE_INTER, D, 1.70e-2, 0.50, 102),
            ("shared_w2", D, MOE_INTER, 1.68e-2, 0.33, 103),
        ):
            weight, scale = generate_mxfp8_weight_kn(out_dim, in_dim, std, chan_cv=chan_cv, seed=seed)
            values[name] = weight.unsqueeze(0).expand(EP_SIZE, -1, -1).contiguous()
            values[name + "_scale"] = scale.unsqueeze(0).expand(EP_SIZE, -1, -1).contiguous()

    generator = torch.Generator().manual_seed(3)
    magnitudes = (0.5 + torch.arange(MOE_TOKENS) % 4).reshape(1, -1, 1, 1)
    x_hc = torch.randn(EP_SIZE, MOE_TOKENS, HC_MULT, D, generator=generator) * magnitudes
    values["x_hc"] = x_hc.bfloat16().float()
    values["pre_mix"] = torch.sigmoid(torch.randn(EP_SIZE, MOE_TOKENS, HC_MULT, generator=generator)) + M.hc_eps
    hc_ffn_fn = torch.randn(MIX_HC, HC_DIM, generator=generator) / math.sqrt(HC_DIM)
    hc_ffn_scale = torch.randn(3, generator=generator)
    hc_ffn_base = torch.randn(MIX_HC, generator=generator)
    values["hc_ffn_fn"] = hc_ffn_fn.unsqueeze(0).expand(EP_SIZE, -1, -1).contiguous()
    values["hc_ffn_scale"] = hc_ffn_scale.unsqueeze(0).expand(EP_SIZE, -1).contiguous()
    values["hc_ffn_base"] = hc_ffn_base.unsqueeze(0).expand(EP_SIZE, -1).contiguous()
    values["num_tokens"] = counts
    values["force_topk"] = reference_balanced_routes(counts)

    if lazy_hc:
        streams = [EP_SIZE, MOE_TOKENS, HC_MULT, D]
        mixes = [EP_SIZE, MOE_TOKENS, HC_MULT, 1]
        matrix = [EP_SIZE, MOE_TOKENS, HC_MULT, HC_MULT]
        shapes.update(
            previous=[EP_SIZE, MOE_TOKENS, D], residual=streams,
            prev_post_mix=mixes, prev_residual_mix=matrix,
            pre_mix=mixes, next_pre_mix=mixes, next_post_mix=mixes, next_residual_mix=matrix,
            output=[EP_SIZE, MOE_TOKENS, D], next_residual=streams,
        )
        values["previous"] = previous
        # Seed inactive output rows so a missing device tail clear fails validation.
        values["output"] = torch.ones(shapes["output"], dtype=torch.bfloat16)
        values["residual"] = x_hc.bfloat16()
        values["pre_mix"] = values["pre_mix"].unsqueeze(-1)
        values["prev_post_mix"] = 2 * torch.randn(mixes, generator=generator).sigmoid()
        values["prev_residual_mix"] = torch.randn(matrix, generator=generator).softmax(dim=-1)

    fp8 = torch.float8_e4m3fn
    e8m0 = getattr(torch, "float8_e8m0fnu", torch.uint8)
    nonresident = {"x_hc", "pre_mix", "next_pre_mix", "x_mixed", "x_next", "num_tokens"}
    specs = []
    if lazy_hc:
        nonresident.update({
            "previous", "residual", "prev_post_mix", "prev_residual_mix", "output",
            "next_residual", "next_post_mix", "next_residual_mix",
        })
        param_names = l3_megamoe.param_names
    else:
        param_names = (*shapes, "moe_epoch")
    for name in param_names:
        if name == "moe_epoch":
            specs.append(ScalarSpec(name, torch.int32, 1, compile_runtime=True))
            continue
        dtype = torch.float32
        if name in ("norm_weight", "x_mixed", "gate_weight", "previous", "residual", "output", "next_residual"):
            dtype = torch.bfloat16
        elif name == "num_tokens" or name == "force_topk":
            dtype = torch.int32
        elif name.startswith("routed_"):
            dtype = e8m0 if name.endswith("_scale") else torch.uint8
        elif name.startswith("shared_"):
            dtype = e8m0 if name.endswith("_scale") else fp8
        value = values.get(name)
        init = None if value is None else partial(torch.clone, value)
        resident = None if name in nonresident else "stacked"
        shape = shapes[name]
        if name.startswith(("routed_", "shared_")):
            if PACK_ROUTED_WEIGHTS and name in ("routed_w1", "routed_w2", "routed_w3"):
                shape = [*shape[:-2], shape[-2] // PANEL_ROWS, WEIGHT_PANEL_BYTES]
            spec = forward_routed_weight_spec(name, shape, dtype, init, PACK_ROUTED_WEIGHTS,
                                              local_experts=N_LOCAL_EXPERTS)
            spec.resident = resident
            specs.append(spec)
        else:
            specs.append(TensorSpec(name, shape, dtype, init_value=init, resident=resident))
    return specs


def golden_moe(tensors):
    """Compose the validated HC references around the MoE reference."""
    import torch
    from mega_moe import golden_weight_views
    tensors = golden_weight_views(tensors)
    from hc import golden_mega_mhc, golden_hc_mixes, golden_hc_collapse, golden_hc_norm, golden_hc_post
    from gate import golden_gate_normalized_core
    from expert_shared import golden_expert_shared
    from expert_routed import golden_expert_routed
    from quant import pack_mx_a_scale, unpack_mx_a_scale

    lazy_hc = "previous" in tensors
    if lazy_hc:
        x_hc = golden_mega_mhc(tensors, ("hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base"))
        pre_mix = tensors["pre_mix"].squeeze(-1)
    else:
        x_hc = tensors["x_hc"]
        pre_mix = tensors["pre_mix"]
        next_pre_mix = torch.zeros(EP_SIZE, MOE_TOKENS, HC_MULT, dtype=torch.float32)
        post_mix = torch.zeros_like(next_pre_mix)
        residual_mix = torch.zeros(EP_SIZE, MOE_TOKENS, HC_MULT, HC_MULT, dtype=torch.float32)
        for rank in range(EP_SIZE):
            pre, post, residual = golden_hc_mixes(
                x_hc[rank],
                tensors["hc_ffn_fn"][rank], tensors["hc_ffn_scale"][rank], tensors["hc_ffn_base"][rank],
            )
            next_pre_mix[rank] = pre
            post_mix[rank] = post
            residual_mix[rank] = residual
        tensors["next_pre_mix"].copy_(next_pre_mix)

    x_mixed = torch.stack([
        golden_hc_collapse(x_hc[rank], pre_mix[rank]).to(torch.bfloat16)
        for rank in range(EP_SIZE)
    ])
    if not lazy_hc:
        tensors["x_mixed"].copy_(x_mixed)

    counts = _normalise_num_tokens(tensors.get("num_tokens", MOE_TOKENS))
    fp8 = torch.float8_e4m3fn
    e8m0 = getattr(torch, "float8_e8m0fnu", torch.uint8)

    all_indices = []
    all_weights = []
    all_x_mx = []
    all_scale_packed = []
    all_scale_logical = []
    all_shared = []


    for src in range(EP_SIZE):
        active = int(counts[src])
        x_norm_mx = torch.zeros(MOE_TOKENS, D, dtype=torch.uint8).view(fp8)
        x_norm_scale = torch.zeros(1, MOE_TOKENS * (D // MX_GROUP), dtype=torch.uint8).view(e8m0)
        indices = torch.zeros(MOE_TOKENS, TOPK, dtype=torch.int32)
        weights = torch.zeros(MOE_TOKENS, TOPK, dtype=torch.float32)
        golden_gate_normalized_core({
            "x_normed": golden_hc_norm(x_mixed[src], tensors['norm_weight'][src]),
            "gate_w": tensors["gate_weight"][src],
            "gate_bias": tensors["correction_bias"][src],
            "num_tokens": active,
            "x_norm_mx": x_norm_mx,
            "x_norm_scale": x_norm_scale,
            "indices": indices,
            "weights": weights,
        })
        if BALANCED_ROUTING:
            indices[:active] = tensors["force_topk"][src, :active]
        shared = torch.zeros(MOE_TOKENS, D, dtype=torch.bfloat16)
        golden_expert_shared({
            "x_local": x_norm_mx,
            "x_local_scale": x_norm_scale,
            "shared_w1": tensors["shared_w1"][src],
            "shared_w1_scale": tensors["shared_w1_scale"][src],
            "shared_w3": tensors["shared_w3"][src],
            "shared_w3_scale": tensors["shared_w3_scale"][src],
            "shared_w2": tensors["shared_w2"][src],
            "shared_w2_scale": tensors["shared_w2_scale"][src],
            "sh": shared,
        })
        all_indices.append(indices)
        all_weights.append(weights)
        all_x_mx.append(x_norm_mx)
        scale_bytes = x_norm_scale.view(torch.uint8).reshape(MOE_TOKENS, D // MX_GROUP)
        all_scale_logical.append(unpack_mx_a_scale(scale_bytes))
        all_scale_packed.append(x_norm_scale)
        all_shared.append(shared)

    send_counts = torch.zeros(EP_SIZE, EP_SIZE, N_LOCAL_EXPERTS, dtype=torch.int32)
    for src in range(EP_SIZE):
        for t in range(int(counts[src])):
            for k in range(TOPK):
                eid = int(all_indices[src][t, k].item())
                dst, local_e = divmod(eid, N_LOCAL_EXPERTS)
                send_counts[src, dst, local_e] += 1

    dst_recv_y = []
    for dst in range(EP_SIZE):
        recv_x = torch.zeros(N_LOCAL_EXPERTS, RECV_MAX, D, dtype=torch.uint8).view(fp8)
        recv_scale_logical = torch.zeros(N_LOCAL_EXPERTS * RECV_MAX, D // MX_GROUP, dtype=torch.uint8)
        recv_weights = torch.zeros(N_LOCAL_EXPERTS, RECV_MAX, dtype=torch.float32)
        recv_count = torch.zeros(N_LOCAL_EXPERTS, 1, dtype=torch.int32)
        slot_offsets = torch.zeros(EP_SIZE, N_LOCAL_EXPERTS, dtype=torch.int32)
        running = torch.zeros(N_LOCAL_EXPERTS, dtype=torch.int32)
        for src in range(EP_SIZE):
            slot_offsets[src] = running.clone()
            running = running + send_counts[src, dst]
        recv_count[:, 0] = running

        for src in range(EP_SIZE):
            cursors = torch.zeros(N_LOCAL_EXPERTS, dtype=torch.int32)
            for t in range(int(counts[src])):
                for k in range(TOPK):
                    eid = int(all_indices[src][t, k].item())
                    route_dst, local_e = divmod(eid, N_LOCAL_EXPERTS)
                    if route_dst != dst:
                        continue
                    slot = int(slot_offsets[src, local_e].item() + cursors[local_e].item())
                    cursors[local_e] += 1
                    recv_x[local_e, slot] = all_x_mx[src][t]
                    recv_scale_logical[local_e * RECV_MAX + slot] = all_scale_logical[src][t]
                    recv_weights[local_e, slot] = all_weights[src][t, k]

        recv_y = torch.zeros(N_LOCAL_EXPERTS, RECV_MAX, D, dtype=torch.bfloat16)
        golden_expert_routed({
            "recv_x": recv_x,
            "recv_mx_scale": pack_mx_a_scale(recv_scale_logical).view(e8m0),
            "recv_weights": recv_weights,
            "recv_expert_count": recv_count,
            "routed_w1_packed": tensors["routed_w1"][dst],
            "routed_w1_scale": tensors["routed_w1_scale"][dst],
            "routed_w3_packed": tensors["routed_w3"][dst],
            "routed_w3_scale": tensors["routed_w3_scale"][dst],
            "routed_w2_packed": tensors["routed_w2"][dst],
            "routed_w2_scale": tensors["routed_w2_scale"][dst],
            "recv_y": recv_y,
        })
        dst_recv_y.append(recv_y)

    output = torch.zeros(EP_SIZE, MOE_TOKENS, D, dtype=torch.bfloat16)
    for src in range(EP_SIZE):
        routed = torch.zeros(MOE_TOKENS * TOPK, D, dtype=torch.bfloat16)
        cursors = {}
        for t in range(int(counts[src])):
            for k in range(TOPK):
                eid = int(all_indices[src][t, k].item())
                dst, local_e = divmod(eid, N_LOCAL_EXPERTS)
                src_off = int(send_counts[:src, dst, local_e].sum().item())
                cursor = cursors.get((dst, local_e), 0)
                cursors[(dst, local_e)] = cursor + 1
                routed[t * TOPK + k] = dst_recv_y[dst][local_e, src_off + cursor]
        for t in range(int(counts[src])):
            acc = all_shared[src][t].float()
            for k in range(TOPK):
                acc = acc + routed[t * TOPK + k].float()
            output[src, t] = acc.to(torch.bfloat16)

    if lazy_hc:
        tensors["output"].copy_(output)
        return

    sublayer = output
    x_next = torch.zeros(EP_SIZE, MOE_TOKENS, HC_MULT, D, dtype=torch.float32)
    for rank in range(EP_SIZE):
        x_next[rank] = golden_hc_post(sublayer[rank], x_hc[rank], post_mix[rank], residual_mix[rank])
    tensors["x_next"][:] = x_next


def _local_hc_compare(num_tokens):
    """Compare the complete local-token output for every EP rank."""
    import torch
    from golden.validation import ratio_reldiff

    counts = _normalise_num_tokens(num_tokens)
    base_compare = ratio_reldiff(diff_thd=3e-3, pct_thd=0.02)
    max_abs_diff = 0.25

    def compare_region(actual, expected, **kwargs):
        ok, message = base_compare(actual, expected, **kwargs)
        if not ok:
            return False, message
        actual_f = actual.float()
        expected_f = expected.float()
        abs_diff = (actual_f - expected_f).abs()
        worst_flat = int(abs_diff.flatten().argmax().item())
        worst_abs = float(abs_diff.flatten()[worst_flat].item())
        if worst_abs > max_abs_diff:
            actual_value = float(actual_f.flatten()[worst_flat].item())
            expected_value = float(expected_f.flatten()[worst_flat].item())
            return False, (
                f"    worst absolute diff={worst_abs:.6g} at flat index "
                f"{worst_flat}: actual={actual_value:.8g}, "
                f"expected={expected_value:.8g}; exceeds "
                f"max_abs_diff={max_abs_diff:.6g}"
            )
        return True, ""

    def compare(actual, expected, **kwargs):
        if actual.shape != expected.shape:
            return False, (
                f"    output shape mismatch: actual={tuple(actual.shape)} "
                f"expected={tuple(expected.shape)}"
            )
        # Validate the active prefixes against the fixture counts.
        inputs = kwargs.get("inputs", {})
        if "num_tokens" in inputs:
            try:
                runtime_counts = _normalise_num_tokens(inputs["num_tokens"])
            except (TypeError, ValueError) as exc:
                return False, f"    invalid num_tokens: {exc}"
            if not torch.equal(runtime_counts, counts):
                return False, (
                    "    num_tokens changed between fixture and comparator: "
                    f"expected={counts.tolist()} actual={runtime_counts.tolist()}"
                )
        for rank, active in enumerate(counts.tolist()):
            if active:
                ok, message = compare_region(actual[rank:rank + 1, :active], expected[rank:rank + 1, :active], **kwargs)
                if not ok:
                    return False, (
                        f"    rank {rank} active rows [:{active}] left the "
                        f"MoE budget\n{message}"
                    )
            for row in range(active, MOE_TOKENS):
                ok, message = compare_region(
                    actual[rank:rank + 1, row:row + 1],
                    expected[rank:rank + 1, row:row + 1],
                    **kwargs,
                )
                if not ok:
                    return False, (
                        f"    rank {rank} padded row {row} left the "
                        f"padding budget\n{message}"
                    )
        return True, ""

    compare.__name__ = f"local_hc_compare(num_tokens={counts.tolist()})"
    return compare


_EPLB_TEST_CAPACITY = 16
_EPLB_TEST_ACTIVE = 12
_EPLB_TEST_LOGICAL = 8
_EPLB_TEST_RANKS = 2
_EPLB_TEST_LOCAL = 8
_EPLB_TEST_BANK_LAYERS = 2
_EPLB_TEST_MAX_REPLICAS = 4


@pl.jit
def _validate_eplb_map_routes(
    logical_ids: pl.Tensor[[_EPLB_TEST_CAPACITY, TOPK], pl.INT32],
    logical_to_physical: pl.Tensor[[_EPLB_TEST_BANK_LAYERS * _EPLB_TEST_LOGICAL, _EPLB_TEST_MAX_REPLICAS], pl.INT32],
    replica_count: pl.Tensor[[_EPLB_TEST_BANK_LAYERS * _EPLB_TEST_LOGICAL], pl.INT32],
    num_tokens: pl.Scalar[pl.INT32],
    rank: pl.Scalar[pl.INT32],
    layer_id: pl.Scalar[pl.INT32],
    physical_ids: pl.Out[pl.Tensor[[_EPLB_TEST_CAPACITY, TOPK], pl.INT32]],
    balanced_ids: pl.Out[pl.Tensor[[_EPLB_TEST_CAPACITY, TOPK], pl.INT32]],
):
    """Standalone device entry that validates EPLB replica mapping."""
    physical_ids = eplb_map_routes(
        logical_ids, logical_to_physical, replica_count, physical_ids,
        num_tokens, rank, layer_id,
        _EPLB_TEST_LOGICAL, _EPLB_TEST_RANKS, _EPLB_TEST_LOCAL, TOPK, _EPLB_TEST_BANK_LAYERS,
        balanced=False,
    )
    balanced_ids = eplb_map_routes(
        logical_ids, logical_to_physical, replica_count, balanced_ids,
        num_tokens, rank, layer_id,
        _EPLB_TEST_LOGICAL, _EPLB_TEST_RANKS, _EPLB_TEST_LOCAL, TOPK, _EPLB_TEST_BANK_LAYERS,
        balanced=True,
    )
    return physical_ids, balanced_ids


def _build_eplb_validation_specs():
    """Build deterministic inputs that test hot-expert replica spread and tail zeroing."""
    import torch
    from golden import ScalarSpec, TensorSpec

    rows = _EPLB_TEST_CAPACITY
    bank_rows = _EPLB_TEST_BANK_LAYERS * _EPLB_TEST_LOGICAL
    logical_ids = torch.zeros((rows, TOPK), dtype=torch.int32)
    for row in range(rows):
        logical_ids[row, 0] = 0  # Hot expert with 2 replicas at fixed lane 0.
        logical_ids[row, 1] = 1  # Hot expert with 3 replicas at fixed lane 1.
        for lane in range(2, TOPK):
            logical_ids[row, lane] = (row + lane) % _EPLB_TEST_LOGICAL
    logical_ids[_EPLB_TEST_ACTIVE - 1, TOPK - 1] = -1  # Out-of-range guard check.

    logical_to_physical = torch.zeros((bank_rows, _EPLB_TEST_MAX_REPLICAS), dtype=torch.int32)
    replica_count = torch.ones((bank_rows,), dtype=torch.int32)
    # Layer 0 placements (distinct from layer 1 to exercise bank_layers modulo).
    for expert in range(_EPLB_TEST_LOGICAL):
        logical_to_physical[expert, 0] = expert
    # Layer 1 placements (selected when layer_id=3, bank_layers=2).
    layer1 = _EPLB_TEST_LOGICAL
    layer1_table = (
        (3, 11),
        (1, 7, 14),
        (5,),
        (2, 9, 12, 15),
        (4, 10),
        (6, 13, 0),
        (8,),
        (15, 2),
    )
    for expert, replicas in enumerate(layer1_table):
        replica_count[layer1 + expert] = len(replicas)
        for rep_idx, phys in enumerate(replicas):
            logical_to_physical[layer1 + expert, rep_idx] = phys

    return [
        TensorSpec("logical_ids", [rows, TOPK], torch.int32, init_value=logical_ids),
        TensorSpec(
            "logical_to_physical",
            [bank_rows, _EPLB_TEST_MAX_REPLICAS],
            torch.int32,
            init_value=logical_to_physical,
        ),
        TensorSpec("replica_count", [bank_rows], torch.int32, init_value=replica_count),
        ScalarSpec("num_tokens", torch.int32, _EPLB_TEST_ACTIVE, compile_runtime=True),
        ScalarSpec("rank", torch.int32, 1, compile_runtime=True),
        ScalarSpec("layer_id", torch.int32, 3, compile_runtime=True),
        TensorSpec("physical_ids", [rows, TOPK], torch.int32, init_value=torch.full((rows, TOPK), -1, dtype=torch.int32)),
        TensorSpec("balanced_ids", [rows, TOPK], torch.int32, init_value=torch.full((rows, TOPK), -1, dtype=torch.int32)),
    ]


def _golden_eplb_validation(tensors):
    """Reference EPLB replica mapping for _validate_eplb_map_routes."""
    import torch

    logical_ids = tensors["logical_ids"]
    logical_to_physical = tensors["logical_to_physical"]
    replica_count = tensors["replica_count"]
    num_tokens = int(tensors["num_tokens"])
    rank = int(tensors["rank"])
    layer_id = int(tensors["layer_id"])
    rows, topk = logical_ids.shape
    layer_base = (layer_id % _EPLB_TEST_BANK_LAYERS) * _EPLB_TEST_LOGICAL
    rank_offset = rank * (num_tokens * topk) + rank

    expected_phys = torch.zeros((rows, topk), dtype=torch.int32)
    expected_bal = torch.zeros((rows, topk), dtype=torch.int32)
    for row in range(rows):
        for lane in range(topk):
            logical = int(logical_ids[row, lane].item())
            if row < num_tokens and 0 <= logical < _EPLB_TEST_LOGICAL:
                table_row = layer_base + logical
                cnt = max(int(replica_count[table_row].item()), 1)
                seed = row + lane * 3 + rank * 7 + layer_id * 11
                phys = int(logical_to_physical[table_row, seed % cnt].item())
                expected_phys[row, lane] = phys
                offset = row * topk + lane + rank_offset
                peer = offset % _EPLB_TEST_RANKS
                local_slot = (offset // _EPLB_TEST_RANKS) % _EPLB_TEST_LOCAL
                expected_bal[row, lane] = peer * _EPLB_TEST_LOCAL + local_slot if phys >= 0 else phys

    # Confirm hot experts at fixed lanes spread across every replica.
    assert set(expected_phys[:num_tokens, 0].tolist()) == {3, 11}
    assert set(expected_phys[:num_tokens, 1].tolist()) == {1, 7, 14}
    tensors["physical_ids"].copy_(expected_phys)
    tensors["balanced_ids"].copy_(expected_bal)


if __name__ == "__main__":
    import torch
    from pypto.ir import DistributedConfig
    from config import SUPPORTED_EP_SIZES

    import argparse

    from golden import ratio_allclose, run
    from mega_moe import compare_active_moe_rows

    parser = argparse.ArgumentParser()
    add_eplb_arguments(parser)
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a5"], default="a5")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("--ep", type=int, default=EP_SIZE, choices=list(SUPPORTED_EP_SIZES))
    parser.add_argument("-d", "--device", type=str, default=",".join(str(i) for i in range(EP_SIZE)))
    parser.add_argument('--experts-per-rank', type=int, default=N_LOCAL_EXPERTS, help='local routed experts; test model has EP times this many total experts')
    parser.add_argument("--balanced-routing", action="store_true", help="force balanced expert ids, retaining gate weights")
    parser.add_argument("--num-tokens", type=int, default=None)
    parser.add_argument('--num-tokens-per-rank', type=str, default=None, help='comma-separated local counts (overrides --num-tokens)')
    parser.add_argument("--moe-epoch", type=int, default=1)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--runtime-dir", type=str, default=None)
    parser.add_argument("--save-data", action="store_true", default=False)
    parser.add_argument("--golden-data", type=str, default=None)
    parser.add_argument("--enable-dep-gen", action="store_true")
    parser.add_argument("--enable-chip-swimlane", type=int, nargs="?", const=1, default=0, choices=range(5))
    parser.add_argument("--dump-passes", action="store_true", default=False)
    parser.add_argument("--log-level", type=str, default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device_ids = [int(d) for d in args.device.split(",") if d != ""]
    if len(device_ids) != EP_SIZE:
        raise SystemExit(f"need exactly {EP_SIZE} device ids for EP{EP_SIZE}, got {device_ids}")
    if args.ep != EP_SIZE:
        raise SystemExit(
            "--ep is parsed by config.py before argparse; run the module "
            "with the desired values, for example `python models/deepseek_v4_1_flash/decode_moe.py --ep 8 ...`"
        )

    entry = l3_megamoe
    if args.num_tokens_per_rank is None:
        count_value = MOE_TOKENS if args.num_tokens is None else args.num_tokens
    else:
        try:
            count_value = [int(value) for value in args.num_tokens_per_rank.split(",")]
        except ValueError as exc:
            raise SystemExit('--num-tokens-per-rank must be comma-separated integers') from exc
    try:
        counts = _normalise_num_tokens(count_value)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    from golden.runner import _bench_enabled

    count_cases = [counts]
    if (args.num_tokens is None and args.num_tokens_per_rank is None
            and not (args.compile_only or args.golden_data or args.runtime_dir or args.save_data or _bench_enabled())):
        partial = min(9, MOE_TOKENS - 1)
        while BALANCED_ROUTING and partial * TOPK % EP_SIZE:
            partial -= 1
        count_cases.append(_normalise_num_tokens(partial))
    for counts in count_cases:
        print(f"[MegaMoE] active rows per rank: {counts.tolist()}", flush=True)
        specs = build_moe_specs(counts, initialize=not (args.compile_only or args.golden_data), lazy_hc=True)
        golden_fn = golden_moe
        compare_fn = {
            "next_pre_mix": ratio_allclose(atol=2.5e-5, rtol=5e-3),
            "next_post_mix": ratio_allclose(atol=2.5e-5, rtol=5e-3),
            "next_residual_mix": ratio_allclose(atol=2.5e-5, rtol=5e-3),
            "next_residual": ratio_allclose(atol=5e-4, rtol=8e-3, max_error_ratio=1e-3),
            "output": compare_active_moe_rows(
                counts, ratio_allclose(atol=1e-2, rtol=1e-2, max_error_ratio=0.01), zero_tail=True,
            ),
        }

        result = run(
            a5_default_runtime="host_build_graph",
            fn=entry,
            specs=specs,
            golden_fn=golden_fn,
            golden_data=args.golden_data,
            save_data=args.save_data,
            compile_only=args.compile_only,
            runtime_dir=args.runtime_dir,
            config=dict(
                dump_passes=args.dump_passes,
                distributed_config=DistributedConfig(
                    device_ids=device_ids,
                    num_sub_workers=0,
                ),
                backend_type=args.backend_type,
                execution_mode=args.execution_mode,
                enable_dep_gen=args.enable_dep_gen,
                enable_chip_swimlane=args.enable_chip_swimlane,
                # Resident MoE heap capacity.
                ring_heap=2 * 1024**3,
                log_level=args.log_level,
            ),
            rtol=1e-3,
            atol=1e-3,
            compare_fn=compare_fn,
        )
        if not result.passed:
            raise SystemExit(result.error or 1)

    if args.runtime_dir is None and not args.golden_data and not _bench_enabled():
        eplb_result = run(
            a5_default_runtime="host_build_graph",
            fn=_validate_eplb_map_routes,
            specs=_build_eplb_validation_specs(),
            golden_fn=_golden_eplb_validation,
            config=dict(
                backend_type=args.backend_type,
                execution_mode=args.execution_mode,
                device_id=device_ids[0],
                log_level=args.log_level,
            ),
            compile_only=args.compile_only,
            rtol=0,
            atol=0,
        )
        print(eplb_result)
        if not eplb_result.passed:
            raise SystemExit(eplb_result.error or 1)
