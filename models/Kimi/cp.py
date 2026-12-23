# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Kimi K3.1 context-parallel KDA on one nonempty TND shard."""

import ctypes as ct
from typing import NamedTuple

import torch

from golden import ratio_allclose, validate_golden
from models.Kimi.config import DIM, HEADS
from models.Kimi.utils import BF, Kernels, check

CHUNK = 64
STATE = (1, HEADS, DIM, DIM)


class Inputs(NamedTuple):
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    g: torch.Tensor
    beta: torch.Tensor


class Chunks(NamedTuple):
    transition: torch.Tensor
    extension: torch.Tensor
    decay: torch.Tensor
    qg: torch.Tensor
    kg: torch.Tensor
    u: torch.Tensor
    w: torch.Tensor
    mqk: torch.Tensor


def preprocess(kernels: Kernels, inputs: Inputs, log_a, bias, lower_bound=-5.0):
    """Construct chunk matrices and the affine state map for an external CP prefix scan."""
    device = kernels.device
    tokens = inputs.q.size(0)
    if not 1 <= tokens <= 51200 or not -5 <= lower_bound <= 0:
        raise ValueError("Invalid local sequence length or decay lower bound")
    for x in inputs[:4]:
        check(x, (tokens, HEADS, DIM), BF, device)
    check(inputs.beta, (tokens, HEADS), BF, device)
    check(log_a, (HEADS,), torch.float32, device)
    check(bias, (HEADS, DIM), torch.float32, device)
    count = (tokens + CHUNK - 1) // CHUNK
    decay = torch.empty((1, HEADS, count, DIM), device=device, dtype=torch.float32)
    mqk = torch.empty((1, HEADS, count, CHUNK, CHUNK), device=device, dtype=BF)
    transition = torch.empty(STATE, device=device, dtype=torch.float32)
    extension = torch.empty_like(transition)
    qg, kg, u, w = [torch.empty_like(inputs.q) for _ in range(4)]
    kernels.launch(
        "preprocess", [*inputs, log_a, bias, decay, qg, kg, u, w, mqk], tokens, ct.c_float(lower_bound)
    )
    kernels.launch("summary", [kg, u, w, decay, transition, extension], tokens)
    return Chunks(transition, extension, decay, qg, kg, u, w, mqk)


def main_scan(kernels: Kernels, chunks: Chunks, initial_state):
    """Consume a supplied rank-local prefix state, stored as [B,H,Dv,Dk]."""
    device = kernels.device
    tokens = chunks.qg.size(0)
    if not 1 <= tokens <= 51200:
        raise ValueError("Invalid local sequence length")
    count = (tokens + CHUNK - 1) // CHUNK
    for x in (chunks.qg, chunks.kg, chunks.u, chunks.w):
        check(x, (tokens, HEADS, DIM), BF, device)
    check(chunks.mqk, (1, HEADS, count, CHUNK, CHUNK), BF, device)
    check(chunks.decay, (1, HEADS, count, DIM), torch.float32, device)
    check(initial_state, STATE, torch.float32, device)
    output = torch.empty_like(chunks.qg)
    final = torch.empty_like(initial_state)
    tensors = [
        chunks.qg,
        chunks.kg,
        chunks.u,
        chunks.w,
        chunks.mqk,
        chunks.decay,
        initial_state,
        output,
        final,
    ]
    kernels.launch("main", tensors, tokens)
    return output, final


def golden_chunks(inputs: Inputs, log_a, bias, lower_bound):
    """Solve the causal triangular system independently of the CCE panel factorization."""
    tokens = inputs.q.size(0)
    count = (tokens + CHUNK - 1) // CHUNK
    qg, kg, u, w = [torch.empty_like(inputs.q) for _ in range(4)]
    mqk = torch.zeros((1, HEADS, count, CHUNK, CHUNK), dtype=BF)
    decay = torch.empty((1, HEADS, count, DIM))
    eye = torch.eye(CHUNK)
    transition = torch.eye(DIM).repeat(HEADS, 1, 1)
    extension = torch.zeros_like(transition)

    def unit(x):
        return (x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)).bfloat16().float()

    for i in range(count):
        part = slice(i * CHUNK, min(tokens, (i + 1) * CHUNK))
        n = part.stop - part.start
        q, k, v, g, beta = (x[part].transpose(0, 1).float() for x in inputs)
        q, k = unit(q), unit(k)
        log = (lower_bound * torch.sigmoid(log_a.exp()[:, None, None] * (g + bias[:, None]))).cumsum(dim=1)
        # Only the lower triangle is used. Clamp the upper half before exp
        # so even a full chunk at the most negative gate remains finite.
        pair = (log[:, :, None] - log[:, None]).clamp_max_(0).exp_()
        products = pair.mul_(k[:, None])
        kk = (k[:, :, None] * products).sum(-1)
        qk = (q[:, :, None] * products).sum(-1) * DIM**-0.5
        beta = beta.sigmoid()
        lhs = eye[:n, :n] + (kk * beta.unsqueeze(-1)).tril(-1)
        a = torch.linalg.solve_triangular(lhs, torch.diag_embed(beta), upper=False, unitriangular=True)
        last = log[:, -1]
        key = k * (last[:, None] - log).exp()
        value = a @ v
        weight = -(a @ (k * log.exp()))
        factor = last.exp()
        qg[part] = (q * log.exp() * DIM**-0.5).transpose(0, 1)
        kg[part] = key.transpose(0, 1)
        u[part] = value.transpose(0, 1)
        w[part] = weight.transpose(0, 1)
        mqk[0, :, i, :n, :n] = qk.tril()
        decay[0, :, i] = factor
        change = torch.diag_embed(factor) + weight.transpose(1, 2) @ key
        transition = transition @ change
        extension = extension @ change + value.transpose(1, 2) @ key
    return Chunks(transition[None], extension[None], decay, qg, kg, u, w, mqk)


def golden_scan(chunks: Chunks, initial):
    """Reload the state and round the corrected values at BF16 chunk boundaries."""
    output = torch.empty_like(chunks.qg)
    state = initial[0]
    tokens = output.size(0)
    for i, start in enumerate(range(0, tokens, CHUNK)):
        part = slice(start, min(start + CHUNK, tokens))
        n = part.stop - start
        q, k, u, w = (t[part].transpose(0, 1).float() for t in chunks[3:7])
        carry = state.bfloat16().float()
        delta = (u + w @ carry.transpose(1, 2)).bfloat16().float()
        attention = q @ carry.transpose(1, 2) + chunks.mqk[0, :, i, :n, :n].float() @ delta
        output[part] = attention.transpose(0, 1)
        state = carry * chunks.decay[0, :, i, None] + delta.transpose(1, 2) @ k
    return output, state[None]


def check_chunks(actual, expected):
    compare = ratio_allclose(atol=0.005, rtol=0.005, max_error_ratio=0.001)
    validate_golden(
        actual._asdict(),
        expected._asdict(),
        atol=0.005,
        rtol=0.005,
        compare_fn={name: compare for name in Chunks._fields},
    )
