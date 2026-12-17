# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Shared DSpark MoE shapes, fixture generation, and Torch reference."""

import dataclasses
import functools
import sys

import config

from eplb import EPLB_ABI_VERSION as EPLB_ABI_VERSION

# Sub-kernels freeze EP / n_routed_experts into their shapes at import
# time. Configure the shared shape contract before either phase imports them.
_EP_CHOICES = (2, 4, 8, 16)
_EP_DEFAULT = 2
# Fixed reference for the default density -- not config.EP, which a caller
# (e.g. dspark_drafter.py) may already have overwritten before importing this.
_CHECKPOINT_N_ROUTED_EXPERTS = config.FLASH.n_routed_experts


def _parse_int_argv(name, default):
    for i, tok in enumerate(sys.argv):
        if tok == name and i + 1 < len(sys.argv):
            return int(sys.argv[i + 1])
        if tok.startswith(name + "="):
            return int(tok.split("=", 1)[1])
    return default


EP = _parse_int_argv("--ep", _EP_DEFAULT)
# Capped by EP so the default density (32/rank) can't overflow the checkpoint's
# 256 experts past EP8 -- gate.py's score buffers are fixed at that width.
_EXPERTS_PER_RANK_DEFAULT = min(_CHECKPOINT_N_ROUTED_EXPERTS // 8, _CHECKPOINT_N_ROUTED_EXPERTS // EP)
EXPERTS_PER_RANK = _parse_int_argv("--experts-per-rank", _EXPERTS_PER_RANK_DEFAULT)
if EXPERTS_PER_RANK <= 0:
    raise ValueError(f"--experts-per-rank must be a positive integer (got {EXPERTS_PER_RANK})")
config.FLASH = dataclasses.replace(config.FLASH, n_routed_experts=EXPERTS_PER_RANK * EP)
config.EP = EP
MOE_TOKEN_CAPACITY = _parse_int_argv("--token-capacity", config.MOE_TOKENS)
TOKEN_CAPACITY_SPECIFIED = any(arg == "--token-capacity" or arg.startswith("--token-capacity=") for arg in sys.argv)
if TOKEN_CAPACITY_SPECIFIED and (MOE_TOKEN_CAPACITY <= 0 or (MOE_TOKEN_CAPACITY > 64 and MOE_TOKEN_CAPACITY % 64 != 0)):
    raise ValueError("--token-capacity must be positive and, above 64, a multiple of 64")
config.MOE_TOKENS = MOE_TOKEN_CAPACITY
_RECV_ALIGNMENT = 16 if MOE_TOKEN_CAPACITY <= 8 else 64
config.RECV_MAX = ((EP * config.MOE_TOKENS + _RECV_ALIGNMENT - 1) // _RECV_ALIGNMENT) * _RECV_ALIGNMENT

from config import FLASH as M, MOE_TOKENS, RECV_MAX

# model config
T = MOE_TOKENS
D = M.hidden_size
TOPK = M.num_experts_per_tok
VOCAB = M.vocab_size

HC_MULT = M.hc_mult
MIX_HC = M.mix_hc
HC_DIM = M.hc_dim
MOE_INTER = M.moe_intermediate_size
SWIGLU_LIMIT = M.swiglu_limit

N_RANKS = EP
N_EXPERTS_GLOBAL = M.n_routed_experts
NUM_REDUNDANT_EXPERTS = _parse_int_argv("--num-redundant-experts", 0)
N_PHYSICAL_EXPERTS = N_EXPERTS_GLOBAL + NUM_REDUNDANT_EXPERTS
if NUM_REDUNDANT_EXPERTS < 0 or N_PHYSICAL_EXPERTS % N_RANKS:
    raise ValueError("Physical expert capacity must be non-negative and divisible by EP")
EPLB_ENABLED = "--enable-eplb" in sys.argv
MOONEP_ENABLED = "--enable-moonep" in sys.argv
EPLB_LAYERS = _parse_int_argv("--weight-bank-size", 1)
EPLB_BANK_ROWS = EPLB_LAYERS * N_EXPERTS_GLOBAL
N_LOCAL = N_PHYSICAL_EXPERTS // N_RANKS
META_SLOTS = (N_LOCAL + 15) // 16 * 16
if N_LOCAL > N_EXPERTS_GLOBAL:
    raise ValueError("Physical expert capacity exceeds unique experts per rank")
# TaskAllocator ring heap, scaled from the 256 MiB runtime default per 16 local experts.
MOE_RING_HEAP = (1 << 28) * max(1, N_LOCAL // 16)
N_ROUTES = T * TOPK

# === Golden + test ==========================================================
def _golden_moe_single(tensors):
    """Per-rank torch reference. Replays the 4 stages on host. Each rank's
    output depends only on its own inputs because the dispatch+combine round-
    trip is r_route-keyed and shape-preserving (test_l3 pattern).

    The per-route result is invariant to the packing layout (each recv row's
    SwiGLU output depends only on that row's own input), so this src-major host
    packing matches the device's per-source-lane cumsum layout by construction."""
    import torch

    from hc_pre import golden_hc_pre
    from hc_post import golden_hc_post
    from gate import golden_gate_core
    from expert_shared import golden_expert_shared
    from expert_routed import golden_expert_routed

    x_next_out = torch.zeros(N_RANKS, T, HC_MULT, D, dtype=torch.float32)
    # Decode uses one count, prefill can have a different live prefix on each CP rank.
    counts = torch.as_tensor(tensors.get("num_tokens", T)).reshape(-1).expand(N_RANKS).clamp(0, T).tolist()
    output_counts = torch.as_tensor(tensors.get("output_tokens", -1)).reshape(-1).expand(N_RANKS).tolist()

    # Stages 1-2: hc_pre + gate per rank. Rank-independent, so compute once and
    # reuse for both the dispatch replay and each rank's local stages.
    all_post = []
    all_comb = []
    all_indices = []
    all_x_i8 = []
    all_scale = []
    all_weights = []
    for src in range(N_RANKS):
        src_x_mixed = torch.zeros(T, D, dtype=torch.bfloat16)
        src_post = torch.zeros(T, HC_MULT, dtype=torch.float32)
        src_comb = torch.zeros(T, HC_MULT * HC_MULT, dtype=torch.float32)
        golden_hc_pre({
            "x":        tensors["x_hc"][src],
            "hc_fn":    tensors["hc_ffn_fn"][src],
            "hc_scale": tensors["hc_ffn_scale"][src],
            "hc_base":  tensors["hc_ffn_base"][src],
            "x_mixed":  src_x_mixed,
            "post":     src_post,
            "comb":     src_comb,
        })
        src_x_norm_i8 = torch.zeros(T, D, dtype=torch.int8)
        src_x_norm_scale = torch.zeros(T, 1, dtype=torch.float32)
        src_indices = torch.zeros(T, TOPK, dtype=torch.int32)
        src_weights = torch.zeros(T, TOPK, dtype=torch.float32)
        golden_gate_core({
            "x_mixed":      src_x_mixed,
            "norm_w":       tensors["norm_w"][src],
            "gate_w":       tensors["gate_w"][src],
            "gate_bias":    tensors["gate_bias"][src],
            "layer_id":     tensors["layer_id"],
            "num_tokens":   counts[src],
            "tid2eid":      tensors["tid2eid"][src],
            "input_ids":    tensors["input_ids"][src],
            "x_norm_i8":    src_x_norm_i8,
            "x_norm_scale": src_x_norm_scale,
            "indices":      src_indices,
            "weights":      src_weights,
        })
        all_post.append(src_post)
        all_comb.append(src_comb)
        if "route_indices" in tensors:
            tensors["route_indices"][src].copy_(src_indices)
        all_indices.append(src_indices)
        all_x_i8.append(src_x_norm_i8)
        all_scale.append(src_x_norm_scale)
        all_weights.append(src_weights)

    # EPLB routing: a logical expert reaches a physical slot through the
    # placement table, with the same seed the device uses. The identity path
    # keeps the logical id as the physical slot.
    eplb_on = EPLB_ENABLED and "eplb_mapping" in tensors
    layer_bank = int(tensors["layer_id"]) % EPLB_LAYERS
    epoch = int(tensors["eplb_control"][0, 0].item()) if eplb_on else 0

    def physical_route(src, t, k, eid):
        if not eplb_on:
            return eid
        row = layer_bank * N_EXPERTS_GLOBAL + eid
        count = int(tensors["eplb_replicas"][src, row].item())
        replica = (t + src * T + k + epoch) % count
        return int(tensors["eplb_mapping"][src, row, replica].item())

    all_physical = []
    for src in range(N_RANKS):
        physical = torch.zeros(T, TOPK, dtype=torch.int32)
        for t in range(counts[src]):
            for k in range(TOPK):
                physical[t, k] = physical_route(src, t, k, int(all_indices[src][t, k].item()))
        all_physical.append(physical)

    # Route counts per (src, dst, physical slot); drives the per-source lane cumsum.
    send_counts = torch.zeros(N_RANKS, N_RANKS, N_LOCAL, dtype=torch.int32)
    for src in range(N_RANKS):
        for t in range(counts[src]):
            for k in range(TOPK):
                slot = int(all_physical[src][t, k].item())
                send_counts[src, slot // N_LOCAL, slot % N_LOCAL] += 1
    if eplb_on:
        for dst in range(N_RANKS):
            if tensors["eplb_control"][dst, 1] != 0:
                row = tensors["eplb_load"][dst, layer_bank]
                row.zero_()
                row[:N_LOCAL] = send_counts[:, dst].sum(dim=0)

    # Stages 4-5: dispatch replay + routed expert per dst. Also rank-independent
    # (each recv row's SwiGLU output depends only on that row), so compute once.
    dst_recv_y = {}
    for dst in range(N_RANKS):
        # Pack onto rank dst in src-major order within each local expert — same
        # convention as dispatch's per-source lane cumsum.
        d_recv_x = torch.zeros(N_LOCAL, RECV_MAX, D, dtype=torch.int8)
        d_recv_scale = torch.zeros(N_LOCAL, RECV_MAX, dtype=torch.float32)
        d_recv_w = torch.zeros(N_LOCAL, RECV_MAX, dtype=torch.float32)
        d_recv_count = torch.zeros(N_LOCAL, 1, dtype=torch.int32)
        d_slot_offsets = torch.zeros(N_RANKS, N_LOCAL, dtype=torch.int32)
        d_running = torch.zeros(N_LOCAL, dtype=torch.int32)
        for src in range(N_RANKS):
            d_slot_offsets[src] = d_running.clone()
            d_running = d_running + send_counts[src, dst]
        for e in range(N_LOCAL):
            d_recv_count[e, 0] = int(d_running[e].item())
        for src in range(N_RANKS):
            cursor = torch.zeros(N_LOCAL, dtype=torch.int32)
            for t in range(counts[src]):
                for k in range(TOPK):
                    slot = int(all_physical[src][t, k].item())
                    if slot // N_LOCAL != dst:
                        continue
                    loc_e = slot % N_LOCAL
                    slot = int(d_slot_offsets[src, loc_e].item() + cursor[loc_e].item())
                    cursor[loc_e] += 1
                    d_recv_x[loc_e, slot, :] = all_x_i8[src][t, :]
                    d_recv_scale[loc_e, slot] = float(all_scale[src][t, 0].item())
                    d_recv_w[loc_e, slot] = float(all_weights[src][t, k].item())
        d_recv_y = torch.zeros(N_LOCAL, RECV_MAX, D, dtype=torch.bfloat16)
        golden_expert_routed({
            "recv_x":            d_recv_x,
            "recv_scale_dq":     d_recv_scale,
            "recv_weights":      d_recv_w,
            "recv_expert_count": d_recv_count,
            "routed_w1":         tensors["routed_w1"][dst],
            "routed_w1_scale":   tensors["routed_w1_scale"][dst],
            "routed_w3":         tensors["routed_w3"][dst],
            "routed_w3_scale":   tensors["routed_w3_scale"][dst],
            "routed_w2":         tensors["routed_w2"][dst],
            "routed_w2_scale":   tensors["routed_w2_scale"][dst],
            "recv_y":            d_recv_y,
        })
        dst_recv_y[dst] = d_recv_y

    for r in range(N_RANKS):
        x_norm_i8 = all_x_i8[r]
        x_norm_scale = all_scale[r]
        post_t = all_post[r]
        comb_t = all_comb[r]

        # Stage 3: expert_shared (local)
        sh = torch.zeros(T, D, dtype=torch.bfloat16)
        golden_expert_shared({
            "x_local_i8":       x_norm_i8,
            "x_local_scale_dq": x_norm_scale,
            "num_tokens":       counts[r],
            "shared_w1":        tensors["shared_w1"][r],
            "shared_w1_scale":  tensors["shared_w1_scale"][r],
            "shared_w3":        tensors["shared_w3"][r],
            "shared_w3_scale":  tensors["shared_w3_scale"][r],
            "shared_w2":        tensors["shared_w2"][r],
            "shared_w2_scale":  tensors["shared_w2_scale"][r],
            "sh":               sh,
        })

        # Stage 6: combine — for each (src, t, k) that originated on this
        # rank, find the (loc_e, slot) on rank dst where the SwiGLU result
        # landed, then accumulate by r_route = t*TOPK+k.
        my_routes = []
        for t in range(counts[r]):
            for k in range(TOPK):
                slot = int(all_physical[r][t, k].item())
                dst = slot // N_LOCAL
                loc_e = slot % N_LOCAL
                my_routes.append((t, k, dst, loc_e))

        # Rank r's contribution to dst sits at slot offset
        # Sigma_{s<r} send_counts[s, dst, loc_e] plus a running per-(dst, loc_e)
        # cursor over r's own routes in (t, k) order.
        routed_y_buf_r = torch.zeros(N_ROUTES, D, dtype=torch.bfloat16)
        cursors = {}
        for (t, k, dst, loc_e) in my_routes:
            src_off = int(send_counts[:r, dst, loc_e].sum().item())
            cursor = cursors.get((dst, loc_e), 0)
            cursors[(dst, loc_e)] = cursor + 1
            r_route = t * TOPK + k
            routed_y_buf_r[r_route, :] = dst_recv_y[dst][loc_e, src_off + cursor, :]

        # Stage 7: reduce + sh + hc_post
        acc = sh.float().clone()
        for k in range(TOPK):
            for t in range(counts[r]):
                acc[t, :] += routed_y_buf_r[t * TOPK + k, :].float()
        ffn_out = acc.to(torch.bfloat16)
        if "ffn_out" in tensors:
            tensors["ffn_out"][r].copy_(ffn_out)
        x_next_r = torch.zeros(T, HC_MULT, D, dtype=torch.float32)
        golden_hc_post({
            "x":        ffn_out,
            "residual": tensors["x_hc"][r],
            "post":     post_t,
            "comb":     comb_t,
            "y":        x_next_r,
            "num_tokens": output_counts[r],
        })
        x_next_out[r] = x_next_r

    tensors["x_next"][:] = x_next_out


def golden_moe(tensors):
    """Evaluate one MoE layer."""
    _golden_moe_single(tensors)

# === Routing profile =========================================================
# Balanced routing hands every expert the same row count, so the per-expert
# receive-tile loop never runs a second tile and neither card carries more rows
# than the other. Production routing is uneven on both axes. The table below is
# one captured decode step's route counts over 256 global experts, inlined so
# this file needs nothing on disk. Of 6321 captured decode steps it is the one
# whose EP2 receive-tile count, over-tile expert count, peak rows and busier-card
# rows all sit at the median.
#   EP2 rows per local expert, sorted, one line per card:
#     card 0: 196 184  88  76  64  52  40  24  24  24  24  24  16  12   4   4  sum 856, 23 tiles
#     card 1: 200 108 108  56  40  32  28  24  20  20  16  12   8   8   0   0  sum 680, 19 tiles
REAL_PROFILE = (
    0, 8, 0, 4, 9, 1, 0, 0, 0, 2, 6, 1, 0, 0, 1, 0,
    0, 0, 0, 1, 0, 0, 0, 0, 6, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 43, 6, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0,
    0, 4, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0,
    0, 6, 1, 0, 0, 5, 0, 1, 4, 0, 0, 0, 0, 0, 2, 0,
    0, 14, 0, 0, 4, 0, 1, 0, 0, 2, 0, 0, 0, 0, 0, 2,
    0, 1, 1, 0, 0, 0, 4, 0, 1, 0, 0, 5, 0, 0, 0, 0,
    1, 0, 9, 0, 3, 0, 3, 0, 2, 40, 0, 0, 0, 1, 3, 0,
    0, 0, 11, 1, 0, 0, 0, 2, 1, 0, 0, 0, 0, 0, 2, 0,
    0, 1, 0, 0, 2, 0, 2, 1, 0, 0, 1, 16, 1, 0, 9, 0,
    0, 0, 3, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 8,
    0, 0, 27, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 3, 1, 1,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 1, 0, 0, 5, 0,
    0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 1, 0, 1,
    48, 0, 0, 1, 0, 0, 0, 1, 0, 2, 0, 0, 3, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0,
)
ROUTING_CHOICES = ("uniform", "balanced", "real")


def _profile_routes(active_tokens):
    """Per-token expert picks reproducing the captured expert-load shape."""
    from expert_routed import RECV_TILE

    fold = len(REAL_PROFILE) // N_EXPERTS_GLOBAL
    folded = [sum(REAL_PROFILE[e * fold:(e + 1) * fold]) for e in range(N_EXPERTS_GLOBAL)]
    # Rescale to one rank's route budget. Every rank replays the same shape, so
    # each expert's global row count keeps the captured spread.
    budget = active_tokens * TOPK
    scale = budget / sum(folded)
    exact = [c * scale for c in folded]
    demand = [int(v) for v in exact]
    order = sorted(range(N_EXPERTS_GLOBAL), key=lambda e: exact[e] - demand[e], reverse=True)
    for e in order[: budget - sum(demand)]:
        demand[e] += 1
    assert max(demand) <= active_tokens, "profile routes one token to an expert twice"

    counts = [d * N_RANKS for d in demand]
    tiles = sum((c + RECV_TILE - 1) // RECV_TILE for c in counts)
    over_tile = sum(1 for c in counts if c > RECV_TILE)
    print(f"[moe] routing 'real': {N_EXPERTS_GLOBAL} experts, {N_RANKS * budget} routes, "
          f"rows min={min(counts)} max={max(counts)} "
          f"over_tile={over_tile}/{N_EXPERTS_GLOBAL} recv_tiles={tiles}")
    print(f"[moe] per-expert rows: {counts}")

    # Each token takes the TOPK experts with the most demand left, so they stay
    # distinct and every expert lands on exactly its count.
    routes = []
    for _ in range(active_tokens):
        picked = sorted(range(N_EXPERTS_GLOBAL), key=lambda e: demand[e], reverse=True)[:TOPK]
        for e in picked:
            demand[e] -= 1
        routes.append(picked)
    return routes


# Routed = MXFP4 (gen_routed_weight), shared = MXFP8 (gen_shared_weight). This
# is an integration test whose x_next-equivalent output is dominated by near-zero
# residual+FFN cancellations, so it keeps the smaller *behaviorally-calibrated* magnitude
# (random fixtures blow up the relative metric at the real ~2.5e-2 magnitude); only the
# grid SHAPE (FP4/FP8 discreteness, scale CV) matches the real distribution.
ROUTED_DEQUANT_STD = {"w1": 1.08e-2, "w2": 2.54e-2, "w3": 1.10e-2}
SHARED_DEQUANT_STD = {"w1": 7.65e-3, "w2": 2.39e-2, "w3": 7.39e-3}


@functools.cache
def _routed_weights():
    """Per-rank routed expert weights (different shards), generated once per process."""
    import torch
    from expert_routed import gen_routed_weight

    shapes = {
        "w1": (N_LOCAL, MOE_INTER, D),
        "w3": (N_LOCAL, MOE_INTER, D),
        "w2": (N_LOCAL, D, MOE_INTER),
    }
    weights = {}
    for key, shape in shapes.items():
        per_rank = [gen_routed_weight(shape, ROUTED_DEQUANT_STD[key]) for _ in range(N_RANKS)]
        weights[f"routed_{key}"] = torch.stack([w_i8 for w_i8, _ in per_rank])
        weights[f"routed_{key}_scale"] = torch.stack([w_s for _, w_s in per_rank])
    return weights


@functools.cache
def _shared_weights():
    """Shared expert weights replicated across ranks, generated once per process."""
    from expert_shared import gen_shared_weight

    shapes = {
        "w1": ((MOE_INTER, D), 0.50),
        "w3": ((MOE_INTER, D), 0.50),
        "w2": ((D, MOE_INTER), 0.33),
    }
    weights = {}
    for key, (shape, chan_cv) in shapes.items():
        w_i8, w_s = gen_shared_weight(shape, SHARED_DEQUANT_STD[key], chan_cv=chan_cv)
        weights[f"shared_{key}"] = w_i8.unsqueeze(0).expand(N_RANKS, -1, -1).contiguous()
        weights[f"shared_{key}_scale"] = w_s.unsqueeze(0).expand(N_RANKS, -1).contiguous()
    return weights


def _build_tensor_specs(layer_id, num_tokens, routing, fixture_rounds, *, record_eplb=True):
    import torch
    from golden import ScalarSpec, TensorSpec

    retain_round_axis = fixture_rounds is not None
    rounds = fixture_rounds if retain_round_axis else 1

    assert routing in ROUTING_CHOICES, f"--routing must be one of {ROUTING_CHOICES}"
    balanced_routing = routing == "balanced"
    real_routes = None
    if routing == "real":
        assert layer_id < M.num_hash_layers, "the routing profile requires a hash-routing layer"
        real_routes = _profile_routes(max(0, min(T, num_tokens)))

    # Shared (replicated) weights are broadcast across ranks; the routed
    # weights are per-rank shards.
    def init_x_hc():
        value = torch.randn(rounds, N_RANKS, T, HC_MULT, D)
        return value if retain_round_axis else value[0]

    # Real layer-0 hc_ffn scale/base (fn synthetic at real magnitude). A synthetic
    # scale=0.5/base=0 leaves hc_pre post~=1 + near-uniform comb, cancelling the FFN output and
    # hc residual to near-zero in x_next where W8A8 noise blows up the relative tail.
    def init_hc_ffn_fn():
        x = torch.randn(MIX_HC, HC_DIM) * 0.0635
        return x.unsqueeze(0).expand(N_RANKS, -1, -1).contiguous()

    def init_hc_ffn_scale():
        x = torch.tensor([0.11334, 0.035901, 0.058183])
        return x.unsqueeze(0).expand(N_RANKS, -1).contiguous()

    def init_hc_ffn_base():
        x = torch.tensor([
            2.4153, -2.0252, -2.0019, -2.1947,
            -1.5430, -3.0228, -6.8248, 0.5894,
            2.1916, -7.2132, -3.0938, -2.1119,
            -3.0161, 3.3293, -3.2224, -4.0226,
            -2.0428, -3.3478, 3.0893, -3.4166,
            -1.8144, -3.8147, -3.1307, 1.7862,
        ])
        return x.unsqueeze(0).expand(N_RANKS, -1).contiguous()

    def init_norm_w():
        x = torch.ones(D)
        return x.unsqueeze(0).expand(N_RANKS, -1).contiguous()

    def init_gate_w():
        x = torch.randn(N_EXPERTS_GLOBAL, D) / D ** 0.5
        return x.unsqueeze(0).expand(N_RANKS, -1, -1).contiguous()

    def init_gate_bias():
        x = torch.zeros(N_EXPERTS_GLOBAL)
        return x.unsqueeze(0).expand(N_RANKS, -1).contiguous()

    def init_tid2eid():
        if balanced_routing:
            token_ids = torch.arange(VOCAB, dtype=torch.int64).unsqueeze(1)
            topk_slots = torch.arange(TOPK, dtype=torch.int64).unsqueeze(0)
            x = (token_ids * TOPK + topk_slots) % N_EXPERTS_GLOBAL
            return x.to(torch.int32).unsqueeze(0).expand(N_RANKS, -1, -1).contiguous()
        # Distinct experts per token (sample without replacement) like real top-k,
        # so the route-keyed distributed combine stays unambiguous.
        x = torch.argsort(torch.rand(VOCAB, N_EXPERTS_GLOBAL), dim=1)[:, :TOPK].to(torch.int32)
        if real_routes is not None:
            x[:len(real_routes)] = torch.tensor(real_routes, dtype=torch.int32)
        return x.unsqueeze(0).expand(N_RANKS, -1, -1).contiguous()

    def init_input_ids():
        if balanced_routing:
            # Active tokens across ranks consume consecutive tid2eid rows, making
            # their route ids one contiguous round-robin sequence over experts.
            round_starts = torch.arange(rounds, dtype=torch.int64).view(rounds, 1, 1)
            rank_starts = torch.arange(N_RANKS, dtype=torch.int64).view(1, N_RANKS, 1)
            token_offsets = torch.arange(T, dtype=torch.int64).view(1, 1, T)
            round_offsets = round_starts * N_RANKS
            stream_indices = round_offsets + rank_starts
            stream_starts = stream_indices * num_tokens
            value = stream_starts + token_offsets
            return value if retain_round_axis else value[0]
        if real_routes is not None:
            # Every rank replays the same profile, so they share one id block.
            value = torch.arange(T, dtype=torch.int64).view(1, 1, T).expand(rounds, N_RANKS, T)
            value = value.contiguous()
            return value if retain_round_axis else value[0]
        # Distinct per-rank token streams.
        value = torch.randint(0, VOCAB, (rounds, N_RANKS, T), dtype=torch.int64)
        return value if retain_round_axis else value[0]

    if balanced_routing:
        assert layer_id < M.num_hash_layers, "balanced routing requires a hash-routing layer"

    x_hc_shape = [N_RANKS, T, HC_MULT, D]
    input_ids_shape = [N_RANKS, T]
    if retain_round_axis:
        x_hc_shape = [rounds, *x_hc_shape]
        input_ids_shape = [rounds, *input_ids_shape]

    # EPLB fixtures: a non-identity placement with redundant slots, distinct per
    # bank, plus the per-call route epoch that feeds replica selection. The
    # identity path ignores them.
    physical_slots = N_LOCAL * N_RANKS
    if physical_slots < N_EXPERTS_GLOBAL:
        raise ValueError("EPLB routing validation needs at least one slot per logical expert")
    placement = torch.zeros(EPLB_LAYERS, N_EXPERTS_GLOBAL, N_RANKS, dtype=torch.int32)
    replica_counts = torch.zeros(EPLB_LAYERS, N_EXPERTS_GLOBAL, dtype=torch.int32)
    for bank in range(EPLB_LAYERS):
        face = (torch.arange(physical_slots) + bank) % N_EXPERTS_GLOBAL
        for expert in range(N_EXPERTS_GLOBAL):
            slots = torch.nonzero(face == expert).flatten()
            placement[bank, expert, :slots.numel()] = slots
            replica_counts[bank, expert] = slots.numel()
    placement = placement.reshape(EPLB_LAYERS * N_EXPERTS_GLOBAL, N_RANKS)
    replica_counts = replica_counts.reshape(-1)
    if int(replica_counts.max()) > N_RANKS:
        raise ValueError("A bank row cannot host more replicas than the placement table's rank axis")

    def init_eplb_mapping():
        return placement.unsqueeze(0).expand(N_RANKS, -1, -1).contiguous()

    def init_eplb_replicas():
        return replica_counts.unsqueeze(0).expand(N_RANKS, -1).contiguous()

    def init_eplb_control():
        control = torch.zeros(N_RANKS, 2, dtype=torch.int32)
        control[:, 0] = 1  # route epoch
        control[:, 1] = int(record_eplb)
        return control

    specs = [
        TensorSpec("x_hc", x_hc_shape, torch.float32, init_value=init_x_hc),
        TensorSpec("hc_ffn_fn",     [N_RANKS, MIX_HC, HC_DIM],       torch.float32,  init_value=init_hc_ffn_fn),
        TensorSpec("hc_ffn_scale",  [N_RANKS, 3],                    torch.float32,  init_value=init_hc_ffn_scale),
        TensorSpec("hc_ffn_base",   [N_RANKS, MIX_HC],               torch.float32,  init_value=init_hc_ffn_base),
        TensorSpec("norm_w",        [N_RANKS, D],                    torch.bfloat16,  init_value=init_norm_w),
        TensorSpec("gate_w",        [N_RANKS, N_EXPERTS_GLOBAL, D],  torch.float32,  init_value=init_gate_w),
        TensorSpec("gate_bias",     [N_RANKS, N_EXPERTS_GLOBAL],     torch.float32,  init_value=init_gate_bias),
        TensorSpec("tid2eid",       [N_RANKS, VOCAB, TOPK],          torch.int32,    init_value=init_tid2eid),
        TensorSpec("input_ids", input_ids_shape, torch.int64, init_value=init_input_ids),
        TensorSpec("routed_w1",        [N_RANKS, N_LOCAL, MOE_INTER, D], torch.int8,    init_value=lambda: _routed_weights()["routed_w1"]),
        TensorSpec("routed_w1_scale",  [N_RANKS, N_LOCAL, MOE_INTER],    torch.float32, init_value=lambda: _routed_weights()["routed_w1_scale"]),
        TensorSpec("routed_w3",        [N_RANKS, N_LOCAL, MOE_INTER, D], torch.int8,    init_value=lambda: _routed_weights()["routed_w3"]),
        TensorSpec("routed_w3_scale",  [N_RANKS, N_LOCAL, MOE_INTER],    torch.float32, init_value=lambda: _routed_weights()["routed_w3_scale"]),
        TensorSpec("routed_w2",        [N_RANKS, N_LOCAL, D, MOE_INTER], torch.int8,    init_value=lambda: _routed_weights()["routed_w2"]),
        TensorSpec("routed_w2_scale",  [N_RANKS, N_LOCAL, D],            torch.float32, init_value=lambda: _routed_weights()["routed_w2_scale"]),
        TensorSpec("shared_w1",        [N_RANKS, MOE_INTER, D],          torch.int8,    init_value=lambda: _shared_weights()["shared_w1"]),
        TensorSpec("shared_w1_scale",  [N_RANKS, MOE_INTER],             torch.float32, init_value=lambda: _shared_weights()["shared_w1_scale"]),
        TensorSpec("shared_w3",        [N_RANKS, MOE_INTER, D],          torch.int8,    init_value=lambda: _shared_weights()["shared_w3"]),
        TensorSpec("shared_w3_scale",  [N_RANKS, MOE_INTER],             torch.float32, init_value=lambda: _shared_weights()["shared_w3_scale"]),
        TensorSpec("shared_w2",        [N_RANKS, D, MOE_INTER],          torch.int8,    init_value=lambda: _shared_weights()["shared_w2"]),
        TensorSpec("shared_w2_scale",  [N_RANKS, D],                     torch.float32, init_value=lambda: _shared_weights()["shared_w2_scale"]),
        TensorSpec("eplb_mapping", [N_RANKS, EPLB_BANK_ROWS, N_RANKS], torch.int32, init_value=init_eplb_mapping),
        TensorSpec("eplb_replicas", [N_RANKS, EPLB_BANK_ROWS], torch.int32, init_value=init_eplb_replicas),
        TensorSpec("eplb_control", [N_RANKS, 2], torch.int32, init_value=init_eplb_control),
        # Expose unwritten rows in the standalone InOut result.
        TensorSpec("x_next", x_hc_shape, torch.float32, init_value=float("nan") if retain_round_axis else None),
        TensorSpec("eplb_load", [N_RANKS, EPLB_LAYERS, META_SLOTS], torch.int32,
                   init_value=lambda: torch.full((N_RANKS, EPLB_LAYERS, META_SLOTS), -7, dtype=torch.int32),
                   resident="stacked"),
        ScalarSpec("layer_id",         torch.int32,                      layer_id),
        ScalarSpec("num_tokens",       torch.int32,                      num_tokens),
    ]

    # Keep the static weight parameters device-resident (child_memory), sharded
    # per rank: each shard is a leading-dim-stacked [N_RANKS, *tail] tensor sliced
    # as weight[r] and dispatched to device=r; resident="stacked" uploads shard r
    # to card r once and reuses it across dispatches, skipping the per-dispatch
    # H2D/D2H. Covers the routed/shared expert weights and their scales, the gate,
    # the HC-FFN constants, the RMSNorm gamma, and the static tid2eid route table —
    # but NOT the per-step activation (x_hc), per-step input_ids, or the output.
    # All resident names are pure inputs, so the flag is always valid.
    RESIDENT_WEIGHT_NAMES = frozenset([
        "hc_ffn_fn", "hc_ffn_scale", "hc_ffn_base", "norm_w",
        "gate_w", "gate_bias", "tid2eid",
        "routed_w1", "routed_w1_scale", "routed_w3", "routed_w3_scale",
        "routed_w2", "routed_w2_scale",
        "shared_w1", "shared_w1_scale", "shared_w3", "shared_w3_scale",
        "shared_w2", "shared_w2_scale",
    ])
    for spec in specs:
        if spec.name in RESIDENT_WEIGHT_NAMES:
            spec.resident = "stacked"

    return specs


def build_tensor_specs(layer_id=0, num_tokens=T, routing="uniform"):
    return _build_tensor_specs(layer_id, num_tokens, routing, fixture_rounds=None)
