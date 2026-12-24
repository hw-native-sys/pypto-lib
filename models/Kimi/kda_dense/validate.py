# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check the TP16 / CP2 KDA -> external boundary -> TP8 Dense interfaces."""
# ci: devices=2
# ci: no-sim

import argparse
import json
from pathlib import Path

import torch

from golden import validate_golden
from models.Kimi.config import P, TP, WIDTH
from models.Kimi.cp import STATE
from models.Kimi.decode import STEPS, golden_verify
from models.Kimi.kda_dense.kda import EPS, KdaAttention, make_cache, seed_request
from models.Kimi.prefill import golden_prefill
from models.Kimi.tp.benchmark import measure
from models.Kimi.tp.transport import run_pair
from models.Kimi.utils import BF, Weights, pack_weights, random_weights


def sample(seed):
    rng = torch.Generator().manual_seed(seed)

    def draw(*shape, dtype=BF, scale=0.02):
        return (torch.randn(shape, generator=rng) * scale).to(dtype)

    return draw


def to_device(w, device):
    return Weights(*(t.to(device) for t in pack_weights(w)))


def _gather(shards, rank):
    return torch.cat([*shards, *([shards[1 - rank]] * (TP - 2))])


def _scatter(tensors, rank):
    a, b = [t.view(TP, -1, WIDTH).float() for t in tensors]
    result = a[rank] + b[rank]
    for k in range(2, TP):
        result += (a if rank else b)[k]
    return result.bfloat16()


def _attention(first, raw, w):
    p = first.pair
    draw = sample(600)
    shards = draw(2, 5, WIDTH, scale=0.2)
    initial = draw(*STATE, dtype=torch.float32, scale=0.003)
    # Five row shards imply 80 tokens per CP rank, including a short chunk.
    p.barrier()
    y = first.prefill(shards[p.rank].to(p.device), w, initial.to(p.device))
    p.check()
    tail = torch.zeros((3, 3 * P), dtype=BF)
    prefix = initial
    outs = []
    for rank in range(2):
        _, _, chunks, _, final, local, tail = golden_prefill(
            _gather(shards, rank), raw, tail, prefix, -5.0, EPS,
        )
        outs.append(local)
        prefix = prefix @ chunks.transition + chunks.extension
    validate_golden({"attention": y.delta, "checkpoint": y.checkpoint, "tail": y.history},
                    {"attention": _scatter(outs, p.rank), "checkpoint": final, "tail": tail},
                    rtol=0.03, atol=0.003)
    cache = make_cache(p.device, 1)
    for row in range(TP):
        seed_request(cache, row, row + 1, y)
    slots = torch.arange(1, TP + 1, dtype=torch.int32)
    pool, state = cache.conv.cpu(), cache.checkpoint.cpu()
    torch.testing.assert_close(pool[1, -3:], y.history.cpu(), rtol=0, atol=0)
    records = [None, None]
    pools = [pool.clone(), pool.clone()]
    states = [state.clone(), state.clone()]
    # Capture once. Replay with new activations, convolution slots, and
    # acceptance counts on every step, keeping the prior step's live state.
    x = torch.zeros(STEPS, WIDTH, device=p.device, dtype=BF)
    ids = slots.to(p.device)
    taps = torch.full_like(ids, STEPS)
    counts = torch.zeros_like(ids)
    p.barrier()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=p.stream):
        out = first.decode(x, w, cache, ids, taps, counts)
    p.barrier()
    cache.conv.copy_(pool)
    cache.checkpoint.copy_(state)
    for step in range(4):
        if step == 0:
            accepted = torch.zeros_like(slots)
            conv = torch.full_like(slots, STEPS)
        elif step == 1:
            # A row that has just become padding can still owe a Commit.
            slots[::5] = 0
            accepted = torch.arange(TP, dtype=torch.int32) % (STEPS + 1)
            conv = accepted.clamp_min(1)
        else:
            length = STEPS if step == 2 else 1
            accepted = torch.where(slots == 0, 0, torch.full_like(slots, length))
            conv = accepted.clamp_min(1)
        inputs = draw(2, STEPS, WIDTH, scale=0.2)
        x.copy_(inputs[p.rank])
        ids.copy_(slots)
        taps.copy_(conv)
        counts.copy_(accepted)
        p.barrier()
        graph.replay()
        p.check()
        outputs = []
        for rank in range(2):
            if step:
                u, k, decay = records[rank]
                for i in range(STEPS):
                    active = accepted > i
                    update = u[active, i].float().unsqueeze(-1) * k[active, i].float().unsqueeze(-2)
                    states[rank][active] = states[rank][active] * decay[active, i].unsqueeze(-2) + update
            data = _gather(inputs, rank).view(TP, STEPS, WIDTH)
            result, pools[rank], records[rank] = golden_verify(
                data, raw, pools[rank], states[rank], slots, conv, -5.0, EPS,
            )
            outputs.append(result)
        validate_golden({"verify": out, "pool": cache.conv, "state": cache.checkpoint},
                        {"verify": _scatter(outputs, p.rank), "pool": pools[p.rank], "state": states[p.rank]},
                        rtol=0.03, atol=0.003)
        validate_golden(cache.replay._asdict(), records[p.rank]._asdict(), rtol=0.01, atol=0.001)


def dense_weights(rank):
    from models.Kimi.kda_dense.layer import DENSE
    from models.Kimi.megamoe.layer import FeedForward

    draw = sample(400 + rank)
    return FeedForward(draw(2 * DENSE, WIDTH, scale=0.009), draw(WIDTH, DENSE, scale=0.012))


def _dense(first):
    from models.Kimi.megamoe.layer import FeedForward, pack_linear
    from models.Kimi.megamoe.reference import dense_golden

    p = first.pair
    local = dense_weights(p.rank)
    ff = FeedForward(*(pack_linear(t, p.device) for t in local))
    x = sample(81 + p.rank)(8, WIDTH, scale=0.6)
    expected = dense_golden(x, local, dense_weights(1 - p.rank))
    p.barrier()
    actual = first.dense(x.to(p.device), ff)
    p.check()
    validate_golden({"dense": actual}, {"dense": expected}, rtol=0.02, atol=0.002)
    return ff


def _run(p, rounds, path, attention_only):
    if attention_only:
        first = KdaAttention(p)
    else:
        from models.Kimi.kda_dense.layer import FirstLayer

        first = FirstLayer(p)
    raw = random_weights(sample(77))
    w = to_device(raw, p.device)
    _attention(first, raw, w)
    ff = None if attention_only else _dense(first)
    if not p.rank:
        print("PASS CP2 Prefill and four TP16 Decode graph replays with first, mixed, padded and full acceptance", flush=True)
    if not rounds:
        return
    result = []
    for rows in (8, 16, 32, 64, 128, 256, 3200):
        x = sample(119 + p.rank)(rows, WIDTH, scale=0.2).to(p.device)
        if rows == 3200:
            h0 = torch.zeros(STATE, dtype=torch.float32, device=p.device)

            def attention():
                return first.prefill(x, w, h0).delta

            reset = None
        else:
            cache = make_cache(p.device, rows // STEPS)
            count = torch.arange(cache.checkpoint.size(0), dtype=torch.int32).to(p.device)
            slots = count + 1
            accepts = count % STEPS + 1

            def attention():
                return first.decode(x, w, cache, slots, accepts, accepts)

            def reset():
                cache.conv.zero_()
                cache.checkpoint.zero_()
                cache.replay.u.zero_()
                cache.replay.k.zero_()
                cache.replay.decay.fill_(1.0)

        cases = [("prefill" if rows == 3200 else "decode", attention, reset)]
        if ff is not None:
            cases.append(("dense", lambda: first.dense(x, ff), None))
        for name, fn, restore in cases:
            p.barrier()
            if restore:
                restore()
            y = fn()
            p.check()
            live, item = measure(p, f"{name}.m{rows}", fn, rounds, restore=restore, evict_mib=224)
            validate_golden({"repeat": live}, {"repeat": y}, rtol=0, atol=0)
            result.append(item)
    if path and p.rank == 0:
        Path(path).write_text(json.dumps(result), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", help="Two allocated devices separated by a comma")
    parser.add_argument("--attention-only", action="store_true", help="Run KDA without loading FFN code or weights")
    parser.add_argument("--rounds", type=int, default=0)
    parser.add_argument("--output", help="JSON timing results")
    args = parser.parse_args()
    size = (672 if args.rounds else 16) << 20
    run_pair(_run, args.rounds, args.output, args.attention_only, capacity=size, devices=args.device)
