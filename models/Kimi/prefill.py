# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Kimi K3.1 single-rank Prefill from gathered projections to local output."""
# ci: no-sim

import argparse
import ctypes as ct
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ.setdefault("TASK_QUEUE_ENABLE", "0")

import torch
import torch.nn.functional as F

from golden import ratio_allclose, validate_golden
from models.Kimi.config import WIDTH, DIM, HEADS, P
from models.Kimi.cp import (
    Chunks,
    Inputs,
    STATE,
    preprocess,
    main_scan,
    golden_chunks,
    golden_scan,
    check_chunks,
)
from models.Kimi.utils import (
    BF,
    Kernels,
    Weights,
    check,
    check_weights,
    pack_weights,
    random_weights,
    validation_library,
)


def _linear(kernels, x, weight):
    tokens, depth = x.shape
    width = weight.size(1)
    out = torch.empty((tokens, width), dtype=BF, device=kernels.device)
    kernels.launch("projection", [x, weight, out], tokens, width, depth)
    return out


def project_inputs(kernels: Kernels, x, w: Weights, previous):
    """Project one TND shard and use the three preceding QKV rows.

    A CP caller may supply a function of the projected QKV tensor. It can
    exchange the last three rows before convolution without a second GEMM.
    """
    tokens = x.size(0)
    device = kernels.device
    if not 1 <= tokens <= 51200:
        raise ValueError("Expected 1..51200 local tokens")
    check(x, (tokens, WIDTH), BF, device)
    check_weights(w, device)
    gate = _linear(kernels, x, w.gate)
    raw = _linear(kernels, x, w.qkv)
    if callable(previous):
        previous = previous(raw)
    check(previous, (3, 3 * P), BF, device)
    q, k, v = [torch.empty((tokens, HEADS, DIM), device=device, dtype=BF) for _ in range(3)]
    history = torch.empty_like(previous)
    kernels.launch("conv", [raw, w.conv, previous, q, k, v, history], tokens)
    # Fixpipe writes only the six live beta columns to the TND input.
    bottleneck = torch.empty((tokens, DIM), device=device, dtype=BF)
    beta = torch.empty((tokens, HEADS), device=device, dtype=BF)
    kernels.launch("projection_pair", [x, w.decay_a, w.beta, bottleneck, beta], tokens)
    g = _linear(kernels, bottleneck, w.decay_b)
    return Inputs(q, k, v, g.view_as(q), beta), gate, history


def project_output(kernels: Kernels, attention, gate, w: Weights, norm_eps):
    """Apply per-head RMSNorm, sigmoid gating and the rank-local output projection."""
    tokens = attention.size(0)
    if not 0 < norm_eps < float("inf") or not 1 <= tokens <= 51200:
        raise ValueError("Invalid token count or normalization epsilon")
    check(attention, (tokens, HEADS, DIM), BF, kernels.device)
    check(gate, (tokens, P), BF, kernels.device)
    check_weights(w, kernels.device)
    gated = torch.empty_like(gate)
    kernels.launch("gate", [attention, gate, w.norm, gated], tokens, ct.c_float(norm_eps))
    return _linear(kernels, gated, w.output)


def prefill(kernels: Kernels, x, w: Weights, previous, initial_state, *, lower_bound=-5.0, norm_eps=1.0e-6):
    """Evaluate the local shard with externally supplied prefix and convolution state.

    Distributed callers can run project_inputs and preprocess separately,
    exchange the two affine components and supply the prefix to main_scan.
    """
    inputs, gate, history = project_inputs(kernels, x, w, previous)
    chunks = preprocess(kernels, inputs, w.log_a, w.bias, lower_bound)
    attention, final = main_scan(kernels, chunks, initial_state)
    out = project_output(kernels, attention, gate, w, norm_eps)
    return out, history, final, chunks.transition, chunks.extension


def golden_prefill(x, w, previous, initial, lower, norm_eps):
    """Unpacked projections, causal Conv1D and a reference chunk recurrence."""

    def linear(x, weight):
        return F.linear(x.float(), weight.float()).bfloat16()

    t = x.size(0)
    raw = linear(x, w.qkv)
    history = torch.cat((previous, raw))
    acc = sum(history[i : i + t].float() * tap for i, tap in enumerate(w.conv.flatten(1).float()))
    q, k, v = F.silu(acc).bfloat16().reshape(t, 3, HEADS, DIM).unbind(1)
    g = linear(linear(x, w.decay_a), w.decay_b).view_as(q)
    beta = linear(x, w.beta)
    inputs = Inputs(q, k, v, g, beta)
    chunks = golden_chunks(inputs, w.log_a, w.bias, lower)
    attention, final = golden_scan(chunks, initial)
    gain = w.norm.bfloat16().float()
    scale = torch.rsqrt(attention.float().square().mean(-1, keepdim=True) + norm_eps)
    norm = (attention.float() * scale * gain).bfloat16()
    gate = linear(x, w.gate)
    y = norm.flatten(1) * gate.float().sigmoid().bfloat16()
    return inputs, gate, chunks, attention, final, linear(y, w.output), history[-3:].clone()


def fixture(seed, tokens, lower):
    gen = torch.Generator().manual_seed(seed)

    def sample(*shape, dtype=BF, scale=0.02):
        return (torch.randn(shape, generator=gen) * scale).to(dtype)

    x = sample(tokens, WIDTH, scale=0.2)
    w = random_weights(sample)
    previous = sample(3, 3 * P, scale=0.1)
    initial = sample(*STATE, dtype=torch.float32, scale=0.2)
    inputs, gate, chunks, attention, final, out, history = golden_prefill(
        x, w, previous, initial, lower, 1.0e-6
    )
    return dict(
        x=x,
        weights=list(pack_weights(w)),
        previous=previous,
        initial=initial,
        lower=lower,
        inputs=list(inputs),
        gate=gate,
        chunks=list(chunks),
        attention=attention,
        final=final,
        out=out,
        history=history,
    )


def validate(kernels, case):
    device = kernels.device
    w = Weights(*(x.to(device) for x in case["weights"]))
    x = case["x"].to(device)
    previous = case["previous"].to(device).clone()
    initial = case["initial"].to(device).clone()
    inputs, gate, history = project_inputs(kernels, x, w, previous)
    values = dict(**inputs._asdict(), gate=gate, history=history)
    expected = dict(**Inputs(*case["inputs"])._asdict(), gate=case["gate"], history=case["history"])
    projection_tol = ratio_allclose(atol=1e-5, rtol=0.01, max_error_ratio=0.001)
    validate_golden(values, expected, rtol=0.01, atol=1e-5, compare_fn={k: projection_tol for k in values})
    chunks = preprocess(kernels, inputs, w.log_a, w.bias, case["lower"])
    check_chunks(chunks, Chunks(*case["chunks"]))
    attention, final = main_scan(kernels, chunks, initial)
    # The main kernel consumes the public BF16 intermediates. Check both
    # the scan in isolation and the end result against unpacked weights.
    target, carry = golden_scan(Chunks(*(t.cpu() for t in chunks)), case["initial"])
    validate_golden(
        {"scan": attention, "carry": final}, {"scan": target, "carry": carry}, atol=0.003, rtol=0.03
    )
    out = project_output(kernels, attention, gate, w, 1.0e-6)
    validate_golden(
        {"initial": initial, "previous": previous},
        {"initial": case["initial"], "previous": case["previous"]},
        atol=0,
        rtol=0,
    )
    outputs = {"attention": attention, "final": final, "out": out}
    validate_golden(outputs, {k: case[k] for k in outputs}, atol=0.003, rtol=0.03)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--save-data", type=Path)
    modes.add_argument("--device", "-d", type=int)
    modes.add_argument("--sim", action="store_true")
    parser.add_argument("--platform", "-p", choices=("a5",), default="a5")
    parser.add_argument("--library", type=Path)
    parser.add_argument("--golden-data", type=Path)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--tokens", type=int)
    parser.add_argument("--lower-bound", type=float, default=-5.0)
    args = parser.parse_args()
    if args.save_data and args.golden_data:
        parser.error("--save-data and --golden-data are mutually exclusive")
    if args.tokens is not None and not 1 <= args.tokens <= 51200:
        parser.error("Expected 1..51200 local tokens")
    if not -5 <= args.lower_bound <= 0:
        parser.error("Expected a lower bound between -5 and 0")
    if args.save_data:
        args.save_data.parent.mkdir(parents=True, exist_ok=True)
        torch.save(fixture(args.seed, args.tokens or 129, args.lower_bound), args.save_data)
    else:
        kernels = Kernels(validation_library("prefill", args.library), args.device)
        case = (
            torch.load(args.golden_data, weights_only=True, map_location="cpu", mmap=True)
            if args.golden_data
            else fixture(args.seed, args.tokens or 129, args.lower_bound)
        )
        if args.tokens and case["x"].size(0) != args.tokens:
            parser.error("Saved length and --tokens differ")
        validate(kernels, case)
