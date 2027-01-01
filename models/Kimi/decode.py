# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Kimi K3.1 ReplaySSM verification on a TP16 shard with seven DSpark drafts."""
# ci: no-sim

import argparse
import ctypes as ct
import os
from pathlib import Path
from typing import NamedTuple

if __name__ == "__main__":
    os.environ.setdefault("TASK_QUEUE_ENABLE", "0")

import pypto.language as pl
import torch
import torch.nn.functional as F

from golden import ScalarSpec, TensorSpec, ratio_allclose, run, validate_golden
from models.Kimi.config import DIM, HEADS, MAX_REQUESTS_PER_RANK, P, TP, WIDTH
from models.Kimi.utils import (
    Kernels,
    Weights,
    check,
    check_weights,
    pack_weights,
    random_weights,
    validation_library,
)

STEPS = 1 + 7  # Current token and DSpark's next_n=7 proposals.
NORM_EPS = 1e-6  # Default in the main model configuration.
BF = torch.bfloat16

_BATCH = pl.dynamic("KDA_BATCH")
_CONV_BLOCKS = pl.dynamic("KDA_CONV_BLOCKS")
_RING_BATCH = 8 * TP
_SCRATCH_WIDTH = 9 * P + 16
_EXTERN = Path(__file__).resolve().parent / "decode" / "extern.cpp"


@pl.jit.extern(
    core_type="mixed",
    aic_source=_EXTERN,
    aiv_source=_EXTERN,
    include_dirs=(_EXTERN.parent,),
    dual_aiv_dispatch=True,
)
def _verify_task(
    x: pl.Tensor,
    wqkv: pl.Tensor,
    wa: pl.Tensor,
    wb: pl.Tensor,
    wbeta: pl.Tensor,
    wg: pl.Tensor,
    norm: pl.Tensor,
    wo: pl.Tensor,
    filter: pl.Tensor,
    ids: pl.Tensor,
    counts: pl.Tensor,
    a_log: pl.Tensor,
    bias: pl.Tensor,
    pool: pl.InOut[pl.Tensor],
    state: pl.InOut[pl.Tensor],
    u: pl.Out[pl.Tensor],
    k: pl.Out[pl.Tensor],
    decay: pl.Out[pl.Tensor],
    out: pl.Out[pl.Tensor],
    scratch: pl.Out[pl.Tensor],
    eps: pl.Scalar[pl.FP32],
): ...


@pl.jit
def verify_program(
    x: pl.Tensor[[_BATCH, STEPS, WIDTH], pl.BF16],
    wqkv: pl.Tensor,
    wa: pl.Tensor,
    wb: pl.Tensor,
    wbeta: pl.Tensor,
    wg: pl.Tensor,
    norm: pl.Tensor,
    wo: pl.Tensor,
    filter: pl.Tensor,
    ids: pl.Tensor[[_BATCH], pl.INT32],
    counts: pl.Tensor[[_BATCH], pl.INT32],
    a_log: pl.Tensor,
    bias: pl.Tensor,
    pool: pl.InOut[pl.Tensor],
    state: pl.InOut[pl.Tensor],
    u: pl.Out[pl.Tensor],
    k: pl.Out[pl.Tensor],
    decay: pl.Out[pl.Tensor],
    out: pl.Out[pl.Tensor[[_BATCH, STEPS, WIDTH], pl.BF16]],
    eps: pl.Scalar[pl.FP32],
):
    x.bind_dynamic(0, _BATCH)
    ids.bind_dynamic(0, _BATCH)
    counts.bind_dynamic(0, _BATCH)
    pool.bind_dynamic(0, _CONV_BLOCKS)
    state.bind_dynamic(0, _BATCH)
    u.bind_dynamic(0, _BATCH)
    k.bind_dynamic(0, _BATCH)
    decay.bind_dynamic(0, _BATCH)
    out.bind_dynamic(0, _BATCH)
    # The single task needs all workers to reach the same barriers.
    pl.system.set_outer_calendar_hash(0)
    rows = pl.min(pl.tensor.dim(x, 0), _RING_BATCH) * STEPS
    scratch = pl.create_tensor([rows * _SCRATCH_WIDTH], dtype=pl.BF16)
    workers = pl.system.available_cluster_count()
    with pl.spmd(workers, sync_start=True, name_hint="mega_kda_verify"):
        _verify_task(
            x,
            wqkv,
            wa,
            wb,
            wbeta,
            wg,
            norm,
            wo,
            filter,
            ids,
            counts,
            a_log,
            bias,
            pool,
            state,
            u,
            k,
            decay,
            out,
            scratch,
            eps,
        )


def scratch_shape(batch):
    """Reserve two waves of FP32 QKV, BF16 decay, beta, gate and gated output.

    Each wave contains at most four TP16 groups. The device chooses
    its actual height using the request count and available workers.
    Decay's 128-column bottleneck is exchanged directly through L1.
    Input projections and the preceding scan use opposite halves of the
    buffer. The earlier wave's output occupies disjoint channels.
    For one TP group, the first FP32 partials use scratch. The other
    partials and the narrow projections fit in the output buffer until
    Vector completes its deterministic sum and consumes them.
    """
    return min(batch, _RING_BATCH) * STEPS, _SCRATCH_WIDTH


class Replay(NamedTuple):
    u: torch.Tensor
    k: torch.Tensor
    decay: torch.Tensor


def check_records(device, state, replay):
    batch = state.size(0)
    if batch % TP or not TP <= batch <= TP * MAX_REQUESTS_PER_RANK:
        raise ValueError("Expected 1 to 32 requests per TP16 rank")
    check(state, (batch, HEADS, DIM, DIM), torch.float32, device)
    for t, dt in zip(replay, (torch.float16, torch.float16, torch.float32), strict=True):
        check(t, (batch, STEPS, HEADS, DIM), dt, device)
    return batch


def check_inputs(device, x, w, pool, state, replay, indices, conv_accepted, lower_bound, norm_eps):
    batch = check_records(device, state, replay)
    check(x, (batch, STEPS, WIDTH), BF, device)
    check(pool, (batch + 1, STEPS + 2, 3 * P), BF, device)
    for t in (indices, conv_accepted):
        check(t, (batch,), torch.int32, device)
    check_weights(w, device)
    norm_eps = ct.c_float(norm_eps).value
    if not -5 <= lower_bound <= 0 or not 0 < norm_eps < float("inf"):
        raise ValueError("Invalid decay lower bound or normalization epsilon")
    return batch, norm_eps


def verify(
    kernels: Kernels,
    x,
    w: Weights,
    pool,
    state,
    replay: Replay,
    indices,
    conv_accepted,
    scratch,
    *,
    lower_bound=-5.0,
    norm_eps=NORM_EPS,
):
    """Consume the gathered batch and write the local output immediately before ReduceScatter.

    Verify reads the FP32 checkpoint and replaces the eight replay records.
    Slot zero is immutable. Live slot IDs must be distinct within 1..batch.
    Conv counts (0..8) select history independently of the Commit counts.
    """
    device = kernels.device
    batch, norm_eps = check_inputs(
        device, x, w, pool, state, replay, indices, conv_accepted, lower_bound, norm_eps
    )
    check(scratch, scratch_shape(batch), BF, device)
    out = torch.empty_like(x)
    tensors = [x, *w[:8], pool, state, *replay, indices, conv_accepted, w.log_a, w.bias, out, scratch]
    kernels.launch("mega", tensors, ct.c_float(lower_bound), ct.c_float(norm_eps), batch // TP)
    return out


def golden_verify(x, w, pool, state, ids, counts, lower_bound, norm_eps):
    """Unpacked Torch reference. Use FP32 for the current tap and BF16 for earlier taps."""

    def linear(x, weight):
        return F.linear(x.float(), weight.float()).bfloat16()

    def unit(x):
        return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)

    projected = F.linear(x.float(), w.qkv.float())
    mixed = torch.zeros_like(projected, dtype=BF)
    taps = w.conv.flatten(1).float()
    pool = pool.clone()
    for batch, slot in enumerate(ids.tolist()):
        if not slot:
            continue
        start = max(int(counts[batch]) - 1, 0)
        previous = pool[slot, start : start + 3].clone()
        history = torch.cat((previous, projected[batch].bfloat16()))
        acc = sum(history[i : i + STEPS].float() * taps[i] for i in range(3))
        mixed[batch] = F.silu(acc + projected[batch] * taps[-1])
        pool[slot] = history[1:]
    record = (x.size(0), STEPS, HEADS, DIM)
    q, k, v = mixed.float().reshape(x.size(0), STEPS, 3, HEADS, DIM).unbind(2)
    q, k = unit(q), unit(k)
    raw = linear(linear(x, w.decay_a), w.decay_b).view(record).float()
    decay = (lower_bound * torch.sigmoid(w.log_a.exp()[:, None] * (raw + w.bias))).exp()
    beta = linear(x, w.beta).float().sigmoid().unsqueeze(-1)
    cur = state.clone()
    values, updates = [], []
    for t in range(STEPS):
        cur *= decay[:, t].unsqueeze(-2)
        key = k[:, t].unsqueeze(-2)
        du = beta[:, t] * (v[:, t] - (cur * key).sum(-1))
        cur += du.unsqueeze(-1) * key
        values.append((cur * q[:, t].unsqueeze(-2)).sum(-1) * DIM**-0.5)
        updates.append(du)
    attention = torch.stack(values, 1)
    normalized = attention * torch.rsqrt(attention.square().mean(-1, keepdim=True) + norm_eps) * w.norm
    gate = linear(x, w.gate).view(record).float().sigmoid()
    y = linear((normalized * gate).flatten(2).bfloat16(), w.output)
    return y, pool, Replay(torch.stack(updates, 1).half(), k.half(), decay)


def fixture(seed, requests, scenario="verify", norm_eps=NORM_EPS):
    batch = requests * TP
    gen = torch.Generator().manual_seed(seed)

    def sample(*shape, dtype=BF, scale=0.02):
        return (torch.randn(shape, generator=gen) * scale).to(dtype)

    x = sample(batch, STEPS, WIDTH)
    w = random_weights(sample)
    pool = sample(batch + 1, STEPS + 2, 3 * P)
    state = sample(batch, HEADS, DIM, DIM, dtype=torch.float32, scale=0.002)
    slots = torch.arange(1, batch + 1, dtype=torch.int32)
    if scenario == "verify":
        counts = torch.arange(batch, dtype=torch.int32) % STEPS + 1
    elif scenario == "first":
        # Read the last three entries of the convolution pool after Prefill.
        counts = torch.full_like(slots, STEPS)
    elif scenario == "padded":
        slots = torch.randperm(batch, generator=gen).int() + 1
        slots[::7] = 0
        counts = torch.arange(batch, dtype=torch.int32) % (STEPS + 1)
    else:
        raise ValueError(f"Unknown Verify scenario {scenario!r}")
    out, cache, records = golden_verify(x, w, pool, state, slots, counts, -5.0, norm_eps)
    return dict(
        norm_eps=norm_eps,
        x=x,
        weights=list(pack_weights(w)),
        pool=pool,
        state=state,
        slots=slots,
        counts=counts,
        out=out,
        cache=cache,
        records=list(records),
    )


def run_case(kernels, case):
    batch = case["state"].size(0)
    device = kernels.device
    weights = Weights(*(x.to(device) for x in case["weights"]))
    state = case["state"].to(device).clone()
    pool = case["pool"].to(device).clone()
    replay = Replay(*(torch.full_like(x, float("nan"), device=device) for x in case["records"]))
    scratch = torch.empty(scratch_shape(batch), dtype=BF, device=device)
    out = verify(
        kernels,
        case["x"].to(device),
        weights,
        pool,
        state,
        replay,
        case["slots"].to(device),
        case["counts"].to(device),
        scratch,
        norm_eps=case.get("norm_eps", 1e-5),
    )
    return dict(
        out=out.cpu(), pool=pool.cpu(), state=state.cpu(), **{k: t.cpu() for k, t in replay._asdict().items()}
    )


def check_slots(case, pool):
    batch = case["state"].size(0)
    untouched = sorted(set(range(batch + 1)) - (set(case["slots"].tolist()) - {0}))
    torch.testing.assert_close(pool[untouched], case["pool"][untouched], rtol=0, atol=0)


def tolerances():
    return {
        "out": ratio_allclose(atol=5e-5, max_error_ratio=0),
        "u": ratio_allclose(atol=1e-5, max_error_ratio=0),
        "state": ratio_allclose(atol=0, rtol=0, max_error_ratio=0),
    }


def expected_outputs(case):
    records = Replay(*case["records"])
    return dict(pool=case["cache"], state=case["state"], out=case["out"], **records._asdict())


def check_result(case, actual):
    expected = expected_outputs(case)
    validate_golden(
        {k: actual[k] for k in expected}, expected, atol=0.005, rtol=0.005, compare_fn=tolerances()
    )
    check_slots(case, actual["pool"])


def validate(kernels, case):
    check_result(case, run_case(kernels, case))


def run_golden(case, options):
    """Submit one mixed task through the repository's prepare/dispatch boundary."""
    weights = Weights(*case["weights"])
    _, eps = check_inputs(
        torch.device("cpu"),
        case["x"],
        weights,
        case["pool"],
        case["state"],
        Replay(*case["records"]),
        case["slots"],
        case["counts"],
        -5.0,
        case.get("norm_eps", 1e-5),
    )
    values = dict(
        x=case["x"],
        wqkv=weights.qkv,
        wa=weights.decay_a,
        wb=weights.decay_b,
        wbeta=weights.beta,
        wg=weights.gate,
        norm=weights.norm,
        wo=weights.output,
        filter=weights.conv,
        ids=case["slots"],
        counts=case["counts"],
        a_log=weights.log_a,
        bias=weights.bias,
        pool=case["pool"],
        state=case["state"],
    )
    specs = [
        TensorSpec(name, list(t.shape), t.dtype, init_value=t.clone() if name in ("pool", "state") else t)
        for name, t in values.items()
    ]
    for name, t in Replay(*case["records"])._asdict().items():
        specs.append(TensorSpec(name, list(t.shape), t.dtype))
    specs.append(TensorSpec("out", list(case["x"].shape), BF))
    specs.append(ScalarSpec("eps", torch.float32, eps))

    def golden(tensors):
        for name, value in expected_outputs(case).items():
            tensors[name].copy_(value)

    result = run(
        fn=verify_program,
        specs=specs,
        golden_fn=golden,
        compare_fn=tolerances(),
        atol=0.005,
        rtol=0.005,
        config=dict(backend_type="a5", execution_mode=False, device_id=options.device or 0),
        a5_default_runtime="host_build_graph",
        return_tensors=True,
        compile_only=options.compile_only,
        runtime_dir=options.runtime_dir,
    )
    if not result.passed:
        raise RuntimeError(result.error)
    if not options.compile_only:
        check_slots(case, result.tensors["pool"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--compile-only", action="store_true")
    modes.add_argument("--save-data", type=Path)
    modes.add_argument("--device", "-d", type=int)
    modes.add_argument("--sim", action="store_true")
    modes.add_argument("--check-result", type=Path)
    parser.add_argument("--runtime-dir")
    parser.add_argument("--save-result", type=Path)
    parser.add_argument("--golden-data", type=Path)
    parser.add_argument("--platform", "-p", choices=("a5",), default="a5")
    parser.add_argument("--library", type=Path)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--scenario", choices=("verify", "first", "padded"))
    parser.add_argument("--norm-eps", type=float)
    parser.add_argument("--requests-per-rank", type=int, choices=range(1, MAX_REQUESTS_PER_RANK + 1))
    args = parser.parse_args()
    if args.library and not (args.device is not None or args.sim):
        parser.error("--library requires --device or --sim")
    if args.check_result and not args.golden_data:
        parser.error("--check-result requires --golden-data")
    if args.save_result and (args.device is None or not args.library):
        parser.error("--save-result requires --device and --library")
    if args.runtime_dir and (args.device is None or args.library):
        parser.error("--runtime-dir requires --device without --library")
    if args.save_data and args.golden_data:
        parser.error("--save-data and --golden-data are mutually exclusive")
    if args.golden_data and (args.scenario or args.norm_eps is not None):
        parser.error("--scenario and --norm-eps select generated data only")
    if args.norm_eps is not None and not 0 < ct.c_float(args.norm_eps).value < float("inf"):
        parser.error("Expected a positive finite --norm-eps")

    def generate():
        return fixture(
            args.seed, args.requests_per_rank or 1, args.scenario or "verify", args.norm_eps or NORM_EPS
        )

    if args.save_data:
        args.save_data.parent.mkdir(parents=True, exist_ok=True)
        torch.save(generate(), args.save_data)
    else:
        case = (
            torch.load(args.golden_data, weights_only=True, map_location="cpu", mmap=True)
            if args.golden_data
            else generate()
        )
        if args.requests_per_rank and case["x"].size(0) != args.requests_per_rank * TP:
            parser.error("Saved batch and --requests-per-rank differ")
        if args.check_result:
            result = torch.load(args.check_result, weights_only=True, map_location="cpu", mmap=True)
            check_result(case, result)
        elif args.library or args.sim:
            kernels = Kernels(validation_library("decode", args.library), args.device)
            if args.save_result:
                args.save_result.parent.mkdir(parents=True, exist_ok=True)
                torch.save(run_case(kernels, case), args.save_result)
            else:
                validate(kernels, case)
        else:
            run_golden(case, args)
