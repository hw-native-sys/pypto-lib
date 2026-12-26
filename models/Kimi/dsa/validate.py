# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check paged DSA Prefill, Verify and truncation at 2048 visible positions."""
# ci: no-sim
# ci: devices=2

import argparse

import torch
import torch.nn.functional as F

from golden import validate_golden
from models.Kimi.dsa.attention import BF, DSA, FP8, Weights, select
from models.Kimi.dsa.cache import allocate, decode_step, prefill_step
from models.Kimi.dsa.config import AUX, DIM, HEADS, INDEX, KV_RANK, LOCAL, PAGE, Q_RANK, STEPS, TOP_K, TP, WIDTH
from models.Kimi.tp.transport import run_pair


def example_weights(seed=402):
    gen = torch.Generator().manual_seed(seed)

    def matrix(n, k):
        return (torch.randn(n, k, generator=gen) * (0.65 / k**0.5)).bfloat16()

    return Weights(
        matrix(Q_RANK, WIDTH), torch.ones(Q_RANK, dtype=BF), matrix(HEADS * (DIM + AUX), Q_RANK),
        matrix(KV_RANK + AUX, WIDTH), torch.ones(KV_RANK, dtype=BF), matrix(HEADS * 2 * DIM, KV_RANK),
        matrix(INDEX * DIM, Q_RANK), matrix(DIM, WIDTH), matrix(INDEX, WIDTH), torch.ones(DIM, dtype=BF),
        torch.zeros(DIM, dtype=BF), matrix(LOCAL * DIM, WIDTH), matrix(WIDTH, LOCAL * DIM),
    )


def _index_check(p):
    # Exactly TOP_K of the visible positions have a positive dot product.
    # The expected set crosses page boundaries and excludes both ends.
    length = TOP_K + 256
    step = decode_step(p.device, [length])
    cache = allocate(p.device, step.pages)
    codes = torch.tensor([-1.0, 1.0]).to(FP8).view(torch.uint8).tolist()
    cache.keys.fill_(codes[0])
    cache.keys.flatten(0, 2)[PAGE + 100:PAGE + 100 + TOP_K].fill_(codes[1])
    cache.scales.fill_(127)
    q = torch.full((STEPS, INDEX, DIM), codes[1], device=p.device, dtype=torch.uint8)
    qs = torch.full((STEPS, INDEX, DIM // 64, 2), 127, device=p.device, dtype=torch.uint8)
    scores = torch.ones(STEPS, INDEX, device=p.device)
    result = select(q, qs, scores, cache, step).cpu().sort(-1).values
    truth = torch.arange(100, 100 + TOP_K, dtype=torch.int32).expand_as(result)
    validate_golden({"topk": result}, {"topk": truth}, atol=0, rtol=0)


def _gather(shards, rank):
    return torch.cat([*shards, *([shards[1 - rank]] * (TP - 2))])


def _scatter(partials, rank):
    a, b = [v.view(TP, -1, WIDTH).float() for v in partials]
    result = a[rank] + b[rank]
    for i in range(2, TP):
        result.add_((a if rank else b)[i])
    return result.bfloat16()


def _linear(x, w):
    return F.linear(x.float(), w.float()).bfloat16()


def _norm(x, w):
    y = x.float()
    return (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + 1.0e-6) * w).bfloat16()


def _values(x, w, fields, heads, start):
    # The short correctness case sees fewer than 2048 tokens. The sparse
    # softmax then has precisely the dense causal support on the used pages.
    kv, aux = fields
    query = _linear(_norm(_linear(x, w.qa), w.q_gamma), w.qb[:heads * (DIM + AUX)])
    no_rope, extra = query.view(len(x), heads, DIM + AUX).split([DIM, AUX], -1)
    k, v = w.kvb.view(HEADS, 2 * DIM, KV_RANK)[:heads].chunk(2, dim=1)
    absorbed = (no_rope.transpose(0, 1).float() @ k.float()).bfloat16().float()
    logits = (absorbed @ kv.t() + extra.transpose(0, 1).float() @ aux.t()) * (DIM + AUX) ** -0.5
    mask = torch.arange(len(kv))[None] > torch.arange(start, start + len(x))[:, None]
    logits.masked_fill_(mask, float("-inf"))
    latent = (logits.softmax(-1) @ kv).bfloat16()
    y = (latent.float() @ v.transpose(1, 2).float()).bfloat16()
    return y.transpose(0, 1).flatten(1)


def _cache_fields(buf, projected, start):
    packed = buf.kv.view(torch.uint8).cpu().flatten(0, 2)
    if packed[:PAGE].count_nonzero().item():
        raise AssertionError("Null page was overwritten")
    used = packed[PAGE:PAGE + start + len(projected)]
    kv = used[:, :KV_RANK].view(FP8).float().view(-1, KV_RANK // 128, 128)
    scale = used[:, KV_RANK + 2 * AUX:].view(torch.float32)
    kv = (kv * scale.unsqueeze(-1)).flatten(1)
    aux = used[:, KV_RANK:KV_RANK + 2 * AUX].view(BF).float()
    expected = _norm(projected[:, :KV_RANK], torch.ones(KV_RANK))
    if not (kv[start:] - expected).norm() < 0.04 * expected.norm():
        raise AssertionError("Invalid per-128 FP8 cache values or scales")
    validate_golden({"aux": aux[start:]}, {"aux": projected[:, KV_RANK:].float()}, rtol=0.01, atol=0.001)
    return kv, aux


def _out(value, x, w):
    return _linear(value * _linear(x, w.gate).float().sigmoid().bfloat16(), w.out)


def _run(p):
    w = example_weights()
    layer = DSA(p, w)
    _index_check(p)
    gen = torch.Generator().manual_seed(6891)
    prompt = torch.randn((2, 4, WIDTH), generator=gen).bfloat16()
    tokens = torch.randn((2, STEPS, WIDTH), generator=gen).bfloat16()
    pref = prefill_step(p.device, p.rank, 4)
    step = decode_step(p.device, [PAGE + STEPS])
    cache = allocate(p.device, step.pages)
    p.barrier()
    y = layer.prefill(prompt[p.rank].to(p.device), pref, cache)
    p.check()
    full = [_gather(prompt, r) for r in range(2)]
    both = torch.cat(full)
    fields = _cache_fields(cache, _linear(both, w.kva), 0)
    partials = [_out(_values(a, w, fields, LOCAL, r * len(a)), a, w) for r, a in enumerate(full)]
    target = _scatter(partials, p.rank)
    _verify(y, target, "prefill")
    p.barrier()
    y = layer.decode(tokens[p.rank].to(p.device), step, cache)
    p.check()
    fields = _cache_fields(cache, _linear(tokens[p.rank], w.kva), PAGE)
    values = []
    for rank in range(2):
        if rank != p.rank:
            # Reconstruct the other owner's eight new KV rows independently.
            raw = _linear(tokens[rank], w.kva)
            kv = _norm(raw[:, :KV_RANK], w.kv_gamma).float().view(STEPS, -1, 128)
            scale = kv.abs().amax(-1, keepdim=True).clamp_min(1.0e-8) / 448
            kv = ((kv / scale).clamp(-448, 448).to(FP8).float() * scale).flatten(1)
            history = torch.cat((fields[0][:PAGE], kv)), torch.cat((fields[1][:PAGE], raw[:, KV_RANK:].float()))
        else:
            history = fields
        value = _values(tokens[rank], w, history, HEADS, PAGE)
        values.append(value.view(STEPS, TP, -1).transpose(0, 1))
    partials = []
    for rank in range(2):
        recv = values[1 - rank].clone()
        recv[rank] = values[rank][rank]
        recv[1 - rank] = values[1 - rank][rank]
        partials.append(_out(recv.flatten(0, 1), _gather(tokens, rank), w))
    _verify(y, _scatter(partials, p.rank), "verify")


def _verify(actual, expected, label):
    ref = expected.float()
    relative = (actual.cpu().float() - ref).norm() / ref.norm()
    print(f"{label} relative L2 {relative.item():.7f}", flush=True)
    if not relative < 0.02:
        raise AssertionError(f"{label} relative L2 exceeds 2%")
    validate_golden({label: actual}, {label: expected}, atol=0.01, rtol=0.04)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", help="Two allocated device indices separated by a comma")
    run_pair(_run, devices=parser.parse_args().device)
