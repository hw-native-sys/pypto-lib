# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Kimi K3.1 Stable LatentMoE on a single host with two, four or eight ranks."""

from typing import NamedTuple

import torch

from models.Kimi.megamoe.ops import CHUNK, INPUT_WIDTH, LATENT, LOCAL_EXPERTS, TOP_K, Experts, _check


WIDTH = INPUT_WIDTH
INTERMEDIATE = 3072
SHARED = 6144 // 8
ROUTED = 32 * LOCAL_EXPERTS
BF = torch.bfloat16


class PackedLinear(NamedTuple):
    """Input-major NZ matrix with optional FP8 group-32 scales."""

    data: torch.Tensor
    scales: torch.Tensor | None


class MXProjection(NamedTuple):
    """128 output channels per panel and a pair of scales per 64 inputs."""

    data: torch.Tensor
    scales: torch.Tensor


Linear = torch.Tensor | PackedLinear | MXProjection


class FeedForward(NamedTuple):
    gate_up: Linear
    down: Linear


class ExpertMatrices(NamedTuple):
    gate_up: torch.Tensor
    gate_up_scales: torch.Tensor
    down: torch.Tensor
    down_scales: torch.Tensor


class Weights(NamedTuple):
    router: torch.Tensor
    bias: torch.Tensor
    latent_down: Linear
    gamma: torch.Tensor
    latent_up: Linear
    shared: FeedForward
    experts: ExpertMatrices


def pack_projection(matrix, scales, device):
    """Reorder an output-major E4M3 matrix and E8M0 scales once before inference."""
    n, k = matrix.shape
    if (n, k) not in ((LATENT, WIDTH), (WIDTH, LATENT), (2 * SHARED, WIDTH), (WIDTH, SHARED)):
        raise ValueError("Expected a Kimi shared or latent projection")
    _check(matrix, (n, k), torch.float8_e4m3fn, matrix.device)
    _check(scales, (n, k // 32), torch.uint8, scales.device)
    raw = matrix.view(torch.uint8).view(n // 128, 128, k // 32, 32)
    sf = scales.view(n // 128, 8, 16, k // 64, 2)
    return MXProjection(raw.transpose(1, 2).contiguous().to(device), sf.transpose(2, 3).contiguous().to(device))


def pack_linear(matrix, device, scales=None):
    """Convert an output-major BF16 or MXFP8 linear weight once at load time."""
    import torch_npu

    n, k = matrix.shape
    if n % 16 or k % 64:
        raise ValueError("Invalid K3.1 linear shape")
    _check(matrix, (n, k), BF if scales is None else torch.float8_e4m3fn, matrix.device)
    packed = None
    if scales is not None:
        _check(scales, (n, k // 32), torch.uint8, scales.device)
        packed = scales.to(device).view(n, k // 64, 2).transpose(0, 1).contiguous()
    data = torch_npu.npu_format_cast(matrix.to(device).t().contiguous(), 29)
    return PackedLinear(data, packed)


def _quant_mm(x, factors, w):
    import torch_npu

    return torch_npu.npu_quant_matmul(
        x, w.data, w.scales, pertoken_scale=factors, output_dtype=BF, scale_dtype=torch_npu.float8_e8m0fnu,
        pertoken_scale_dtype=torch_npu.float8_e8m0fnu, group_sizes=[1, 1, 32],
    )


def _linear(x, w: Linear, n, gamma=None, eps=1.0e-5):
    """Apply optional post-combine norm, fusing it with MXFP8 quantization."""
    import torch_npu

    k = x.shape[1]
    if isinstance(w, PackedLinear):
        data, scales = w
        _check(data, (k, n), BF if scales is None else torch.float8_e4m3fn, x.device)
        if scales is not None:
            _check(scales, (k // 64, n, 2), torch.uint8, x.device)
            if gamma is None:
                a, s = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn)
            else:
                a, s, _ = torch_npu.npu_rms_norm_dynamic_mx_quant(
                    x, gamma, beta=None, epsilon=eps, round_mode="rint", dst_type=torch.float8_e4m3fn,
                )
            return _quant_mm(a, s, w)
    else:
        _check(w, (n, k), BF, x.device)
        data = w.t()
    if gamma is not None:
        x, _ = torch_npu.npu_rms_norm(x, gamma, eps)
    return torch.mm(x, data)


def pack_experts(w: ExpertMatrices, device):
    """Pack output-major FP4 checkpoint bytes and group-32 E8M0 scales once.

    Two consecutive K values share a byte, low nibble first. Each 128-column
    panel holds 32-element K fragments. Scale pairs follow L0B groups of 16.
    """
    def pack(data, scales, n, k):
        _check(data, (LOCAL_EXPERTS, n, k // 2), torch.uint8, data.device)
        _check(scales, (LOCAL_EXPERTS, n, k // 32), torch.uint8, scales.device)
        raw = data.view(LOCAL_EXPERTS, n // 128, 128, k // 32, 16)
        sf = scales.view(LOCAL_EXPERTS, n // 128, 8, 16, k // 64, 2)
        return raw.transpose(2, 3).contiguous().to(device), sf.transpose(3, 4).contiguous().to(device)

    first = pack(w.gate_up, w.gate_up_scales, 2 * INTERMEDIATE, LATENT)
    second = pack(w.down, w.down_scales, LATENT, INTERMEDIATE)
    return ExpertMatrices(*first, *second)


def feed_forward(op: Experts, x, weights: FeedForward):
    """TP8 SiTU MLP for shared or first-layer dense weights."""
    down = weights.down
    inner = down.data.size(0) if isinstance(down, PackedLinear) else down.size(1)
    _check(x, (x.size(0), WIDTH), BF, op.device)
    if inner not in (SHARED, 33792 // 8):
        raise ValueError("Expected a TP8 shared or dense shard")
    gathered = op.pair.gather(x, group=8)
    partial = _shared_partial(op, gathered, weights, inner)
    return op.pair.scatter(partial, group=8)


def _shared_partial(op, gathered, weights, inner):
    hidden = op.situ(_linear(gathered, weights.gate_up, 2 * inner))
    return _linear(hidden, weights.down, WIDTH)


def _route_async(group, x, w):
    router = group.router_stream
    x.record_stream(router)
    with torch.npu.stream(router):
        router.wait_event(group.start)
        ids, probability = route(x, w.router, w.bias)
        ids.record_stream(group.stream)
        probability.record_stream(group.stream)
        group.routed.record(router)
    return ids, probability


def _overlap_shared(op, x, w):
    # AllGather, the router and the latent projection are independent.
    # Return from the TP stream is consumed only at the final addition.
    group = op.pair
    main, comm = group.stream, group.shared_stream
    x.record_stream(comm)
    group.start.record(main)
    with torch.npu.stream(comm):
        comm.wait_event(group.start)
        gathered = group.gather(x, group=8)
        gathered.record_stream(main)
        group.gathered[0].record(comm)
    if x.size(0) <= 64:
        ids, probability = _route_async(group, x, w)
    else:
        ids, probability = route(x, w.router, w.bias)
    latent = _linear(x, w.latent_down, LATENT)
    main.wait_event(group.gathered[0])
    partial = _shared_partial(op, gathered, w.shared, SHARED)
    partial.record_stream(comm)
    group.projected[0].record(main)
    with torch.npu.stream(comm):
        comm.wait_event(group.projected[0])
        shared = group.scatter(partial, group=8)
        shared.record_stream(main)
        group.done.record(comm)
    if x.size(0) <= 64:
        main.wait_event(group.routed)
    return ids, probability, latent, shared


def _tp_block(rows, world):
    # Keep the first collective small enough to launch the shared MLP
    # early. Split larger single chunks so the first scatter can finish
    # before it competes with the routed return traffic.
    if 256 <= rows <= CHUNK and world in (4, 8):
        parts = (rows + 127) // 128 if world == 8 else 2
        return (rows + parts - 1) // parts
    if rows > CHUNK and world == 4:
        return 4 * CHUNK
    return CHUNK


def _overlap_mx(op, x, w):
    """Reuse the same quantized input in the latent and the TP8 projections."""
    import torch_npu

    group = op.pair
    main, comm = group.stream, group.shared_stream
    rows = x.size(0)
    for weight, n in ((w.latent_down, LATENT), (w.shared.gate_up, SHARED * 2)):
        _check(weight.data, (WIDTH, n), torch.float8_e4m3fn, x.device)
        _check(weight.scales, (WIDTH // 64, n, 2), torch.uint8, x.device)
    if rows <= 64:
        group.start.record(main)
        ids, probability = _route_async(group, x, w)
    packet = None
    if rows <= (16 if group.world == 8 else 64):
        packet, q, factors = op.pack_input(x)
    else:
        q, factors = torch_npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn)
    data = q.new_empty(8 * rows, WIDTH)
    scales = factors.new_empty(8 * rows, WIDTH // 64, 2)
    shared = torch.empty_like(x)
    for value in (q, factors, data, scales, shared):
        value.record_stream(comm)
    size = _tp_block(rows, group.world)
    group.quantized.record(main)
    with torch.npu.stream(comm):
        comm.wait_event(group.quantized)
        for i, b in enumerate(range(0, rows, size)):
            end = min(rows, b + size)
            if packet is not None:
                combined = group.gather_packet(packet)
                op.unpack_input(combined, data, scales)
            else:
                group.gather_mx(data[8 * b:8 * end], scales[8 * b:8 * end], q[b:end], factors[b:end])
            group.gathered[i].record(comm)
    if rows > 64:
        ids, probability = route(x, w.router, w.bias)
    latent = _quant_mm(q, factors, w.latent_down)
    down = w.shared.down
    packed = isinstance(down, PackedLinear) and down.scales is not None
    if packed:
        _check(down.data, (SHARED, WIDTH), torch.float8_e4m3fn, x.device)
        _check(down.scales, (SHARED // 64, WIDTH, 2), torch.uint8, x.device)
    for i, b in enumerate(range(0, rows, size)):
        end = min(rows, b + size)
        main.wait_event(group.gathered[i])
        h = _quant_mm(data[8 * b:8 * end], scales[8 * b:8 * end], w.shared.gate_up)
        if packed:
            partial = _quant_mm(*op.shared_situ_mx(h), down)
        else:
            partial = _linear(op.situ(h), down, WIDTH)
        partial.record_stream(comm)
        group.projected[i].record(main)
        with torch.npu.stream(comm):
            comm.wait_event(group.projected[i])
            group.scatter(partial, group=8, out=shared[b:end])
            if end == rows:
                group.done.record(comm)
    if rows <= 64:
        main.wait_event(group.routed)
    return ids, probability, latent, shared


def route(x, weight, bias):
    """The correction bias changes the selected indices only."""
    import torch_npu

    logits = torch.mm(x, weight.t(), out_dtype=torch.float32)
    probability, ids, _ = torch_npu.npu_moe_gating_top_k(
        logits, k=TOP_K, bias=bias, k_group=1, group_count=1, group_select_mode=1,
        renorm=0, norm_type=1, out_flag=False, routed_scaling_factor=1.0, eps=1e-20,
    )
    return ids, probability


def multistream_moe(op: Experts, x, w: Weights, *, prefill=False, eps=1.0e-5):
    """Comparison with external projections, TP collectives and the routed kernel."""
    rows = x.size(0)
    if not 1 <= rows <= 3200 or not 0 < eps < float("inf"):
        raise ValueError("Expected 1..3200 local rows and a finite positive RMSNorm epsilon")
    _check(x, (rows, WIDTH), BF, op.device)
    _check(w.router, (ROUTED, WIDTH), BF, op.device)
    _check(w.bias, (ROUTED,), torch.float32, op.device)
    _check(w.gamma, (LATENT,), BF, op.device)
    overlap = getattr(op.pair, "shared_stream", None) is not None
    if overlap:
        op._stream()
        reuse = all(
            isinstance(p, PackedLinear) and p.scales is not None for p in (w.latent_down, w.shared.gate_up)
        )
        execute = _overlap_mx if reuse else _overlap_shared
        ids, probability, latent, shared = execute(op, x, w)
    else:
        ids, probability = route(x, w.router, w.bias)
        shared = feed_forward(op, x, w.shared)
        latent = _linear(x, w.latent_down, LATENT)
    # Write each chunk directly into the latent projection input. Even
    # on a long prompt, every output position is written exactly once.
    merged = torch.empty_like(latent)
    for start in range(0, rows, CHUNK):
        chunk = slice(start, start + CHUNK)
        op._routed_into(latent[chunk], ids[chunk], probability[chunk], w.experts, prefill, merged[chunk])
    projected = _linear(merged, w.latent_up, WIDTH, w.gamma, eps)
    if overlap:
        op.pair.stream.wait_event(op.pair.done)
    return projected + shared


def mega_moe_from_routes(op: Experts, x, ids, probability, w: Weights, *, prefill=False, eps=1.0e-5):
    """Execute both branches, TP8, EP and the final merge in a single mixed launch."""
    projections = (w.latent_down, w.latent_up, w.shared.gate_up, w.shared.down)
    if not all(isinstance(weight, MXProjection) for weight in projections):
        raise TypeError("Pack all four MX matrices with pack_projection before launching MegaMoE")
    return op.mixed(x, ids, probability, projections, w.experts, w.gamma, prefill, eps)


def mega_moe(op: Experts, x, w: Weights, *, prefill=False, eps=1.0e-5):
    """Score and select the experts, then issue a single MegaMoE on the same stream."""
    rows = x.size(0)
    if not 1 <= rows <= 3200 or not 0 < eps < float("inf"):
        raise ValueError("Expected 1..3200 local rows and a finite positive RMSNorm epsilon")
    op._stream()
    _check(x, (rows, WIDTH), BF, op.device)
    _check(w.router, (ROUTED, WIDTH), BF, op.device)
    _check(w.bias, (ROUTED,), torch.float32, op.device)
    ids, probability = route(x, w.router, w.bias)
    return mega_moe_from_routes(op, x, ids, probability, w, prefill=prefill, eps=eps)
