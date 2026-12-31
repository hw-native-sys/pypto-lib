# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Kimi K3.2 Flash causal MegaKDA prefill on one Ascend 950 shard."""
# ci: no-sim

import argparse
import os
import subprocess
from pathlib import Path

import pypto.language as pl
import torch
import torch.nn.functional as F

from golden import ScalarSpec, TensorSpec, ratio_allclose, run, validate_golden
from models.kimi_k3_2_flash.config import DK, DV, HIDDEN, LATENT
from models.kimi_k3_2_flash.utils import (
    BF,
    F8,
    FP,
    Kernel,
    checked_tensor,
    pack_nz,
    projection_inputs,
    projection_tensors,
    quantize,
    unpack,
)

_TOKENS = pl.dynamic("KDA_PREFILL_TOKENS")
_PADDED = pl.dynamic("KDA_LATENT_ROWS")
_PANEL = 128
_WINDOW = {8: 1024, 64: 512}
# Exercise concurrent input, scan and output work as well as a partial tail.
_DEFAULT_TOKENS = 2 * _WINDOW[8] + 1
_EXTERN = Path(__file__).resolve().parent / "kernels" / "prefill_extern.cpp"


@pl.jit.extern(
    core_type="mixed",
    aic_source=_EXTERN,
    aiv_source=_EXTERN,
    include_dirs=(_EXTERN.parent,),
    dual_aiv_dispatch=True,
)
def _prefill_task(
    x: pl.Tensor,
    xs: pl.Tensor,
    wc: pl.Tensor,
    wcs: pl.Tensor,
    gain: pl.Tensor,
    wqk: pl.Tensor,
    wqks: pl.Tensor,
    wv: pl.Tensor,
    wvs: pl.Tensor,
    wa: pl.Tensor,
    wb: pl.Tensor,
    wbet: pl.Tensor,
    wg: pl.Tensor,
    wgs: pl.Tensor,
    norm: pl.Tensor,
    wo: pl.Tensor,
    wos: pl.Tensor,
    filter: pl.Tensor,
    a: pl.Tensor,
    bias: pl.Tensor,
    previous: pl.Tensor,
    initial: pl.Tensor,
    out: pl.Out[pl.Tensor],
    history: pl.Out[pl.Tensor],
    final: pl.Out[pl.Tensor],
    latent: pl.Out[pl.Tensor],
    scratch: pl.Out[pl.Tensor],
    scale: pl.Scalar[pl.FP32],
    lower: pl.Scalar[pl.FP32],
    eps: pl.Scalar[pl.FP32],
): ...


@pl.jit
def prefill_program(
    x: pl.Tensor[[_TOKENS, HIDDEN], pl.UINT8],
    xs: pl.Tensor[[_TOKENS, HIDDEN // 32], pl.UINT8],
    wc: pl.Tensor,
    wcs: pl.Tensor,
    gain: pl.Tensor,
    wqk: pl.Tensor,
    wqks: pl.Tensor,
    wv: pl.Tensor,
    wvs: pl.Tensor,
    wa: pl.Tensor,
    wb: pl.Tensor,
    wbet: pl.Tensor,
    wg: pl.Tensor,
    wgs: pl.Tensor,
    norm: pl.Tensor,
    wo: pl.Tensor,
    wos: pl.Tensor,
    filter: pl.Tensor,
    a: pl.Tensor,
    bias: pl.Tensor,
    previous: pl.Tensor,
    initial: pl.Tensor,
    out: pl.Out[pl.Tensor[[_TOKENS, HIDDEN], pl.BF16]],
    history: pl.Out[pl.Tensor],
    final: pl.Out[pl.Tensor],
    latent: pl.Out[pl.Tensor[[_PADDED, LATENT], pl.BF16]],
    scale: pl.Scalar[pl.FP32],
    lower: pl.Scalar[pl.FP32],
    eps: pl.Scalar[pl.FP32],
    window: pl.constexpr,
    fixed_bytes: pl.constexpr,
    row_bytes: pl.constexpr,
    gate_bytes: pl.constexpr,
):
    x.bind_dynamic(0, _TOKENS)
    xs.bind_dynamic(0, _TOKENS)
    out.bind_dynamic(0, _TOKENS)
    latent.bind_dynamic(0, _PADDED)
    pl.system.set_outer_calendar_hash(0)
    tokens = pl.tensor.dim(x, 0)
    rows = pl.min(pl.tensor.dim(latent, 0), window)
    gates = pl.min(2, (tokens + window - 1) // window)
    total = fixed_bytes + rows * (row_bytes + gates * gate_bytes)
    scratch = pl.create_tensor([total], dtype=pl.UINT8)
    workers = pl.system.available_cluster_count()
    with pl.spmd(workers, sync_start=True, name_hint="mega_kda_prefill"):
        _prefill_task(
            x,
            xs,
            wc,
            wcs,
            gain,
            wqk,
            wqks,
            wv,
            wvs,
            wa,
            wb,
            wbet,
            wg,
            wgs,
            norm,
            wo,
            wos,
            filter,
            a,
            bias,
            previous,
            initial,
            out,
            history,
            final,
            latent,
            scratch,
            scale,
            lower,
            eps,
        )


def _capacity(tokens):
    return (tokens + _PANEL - 1) // _PANEL * _PANEL


def _workspace_layout(heads):
    width = heads * DV
    window = _WINDOW[heads]
    # The input and convolution history have one staging buffer each.
    fixed = _PANEL * (HIDDEN + HIDDEN // 32) + 3 * 2 * width * BF.itemsize
    # Temporary projections, excluding the independent gate buffers.
    key_width = heads * DK
    qkv = 2 * width * FP.itemsize
    decay = (key_width + max(16, heads)) * BF.itemsize
    latent = LATENT * FP.itemsize
    # FP32 Q/K/decay and beta, BF16 V and one MX latent.
    scan = (3 * key_width + heads) * FP.itemsize + width * BF.itemsize
    per_row = qkv + decay + latent + scan + LATENT + LATENT // 32
    gate = width * BF.itemsize
    mx_output = width + width // 32
    if heads == 64:
        # Each TP1 worker gates its complete head in UB. Its MX output
        # alternates with the preceding window being read by Wo.
        gate += mx_output
    else:
        # TP8 assembles the attention slices before applying the gate.
        per_row += width * FP.itemsize + mx_output
    return dict(window=window, fixed_bytes=fixed, row_bytes=per_row, gate_bytes=gate)


def _workspace_bytes(tokens, heads):
    layout = _workspace_layout(heads)
    window = layout["window"]
    gates = 2 if tokens > window else 1
    stride = layout["row_bytes"] + gates * layout["gate_bytes"]
    return layout["fixed_bytes"] + min(window, _capacity(tokens)) * stride


def scratch_bytes(tokens, heads):
    """Bytes for a direct launch with an independent normalized latent."""
    if not 1 <= tokens <= 2**31 - 1 or heads not in (8, 64):
        raise ValueError("Expected a nonempty sequence and 8 or 64 local heads")
    return _capacity(tokens) * LATENT * BF.itemsize + _workspace_bytes(tokens, heads)


def bind_arguments(args, out, history, final, scratch, scale, lower_bound, eps, host_device):
    tokens, heads = args["x"].size(0), args["a"].numel()
    size = scratch_bytes(tokens, heads)
    tensors = projection_tensors(args, scale, lower_bound, eps, host_device)
    device = args["x"].device

    def bind(name, value, dtype, shape):
        tensors[name] = checked_tensor(name, value, dtype, shape, device)

    conv = (3, 2 * heads * DV)
    state = (heads, DV, DK)
    bind("a", args["a"], FP, (heads,))
    bind("bias", args["bias"], FP, (heads, DK))
    bind("previous", args["previous"], BF, conv)
    bind("initial", args["initial"], FP, state)
    bind("out", out, BF, (tokens, HIDDEN))
    bind("history", history, BF, conv)
    bind("final", final, FP, state)
    bind("scratch", scratch, torch.uint8, (size,))
    return tensors, (tokens, heads)


def prefill(
    kernel,
    args,
    out,
    history,
    final,
    scratch,
    *,
    scale=DK**-0.5,
    lower_bound=-5.0,
    eps=1e-5,
    host_device=None,
):
    """Consume one contiguous sequence and return its local output and both continuation states.

    Supply disjoint contiguous tensors, with non-aliasing previous and next
    states. Only live input rows belong in x and xs. Keep all buffers live
    on the calling stream until the kernel finishes.
    """
    tensors, dims = bind_arguments(args, out, history, final, scratch, scale, lower_bound, eps, host_device)
    kernel.run(
        tensors,
        (scale, lower_bound, eps),
        dims,
        host_device=host_device,
        symbol="run_prefill",
        latent_rows=_capacity(dims[0]),
    )
    return out, history, final


@torch.inference_mode()
def reference(args, scale, lower, eps):
    """Unpacked, token-ordered FP32 recurrence with BF16 convolution history."""
    heads = args["a"].numel()
    width = heads * DV
    weights = {k: unpack(args[k], args[k + "s"]) for k in ("wc", "wqk", "wv", "wg", "wo")}
    state = args["initial"].clone()
    previous = args["previous"]
    results, normalized = [], []
    # Limit temporary host allocations independently of the device tiling.
    for x, xs in zip(args["x"].split(2048), args["xs"].split(2048), strict=True):
        x = unpack(x, xs)
        c = F.linear(x, weights["wc"])
        c = c * torch.rsqrt(c.square().mean(-1, keepdim=True) + eps) * args["gain"].float()
        normalized.append(c)
        latent = c.bfloat16()
        z = unpack(*quantize(latent))
        raw = torch.cat((F.linear(z, weights["wqk"]), F.linear(x, weights["wv"])), -1)
        history = torch.cat((previous, raw.bfloat16()))
        previous = history[-3:].clone()
        taps = args["filter"]
        conv = sum(history[i : i + len(x)].float() * taps[i] for i in range(3))
        mixed = F.silu(conv + raw * taps[3]).bfloat16().float()
        q, k, v = mixed.split((width // 2, width // 2, width), dim=-1)

        def unit(t):
            t = t.unflatten(-1, (heads, DK))
            return t * torch.rsqrt(t.square().sum(-1, keepdim=True) + 1e-6)

        q, k = unit(q), unit(k)
        v = v.unflatten(-1, (heads, DV))
        inner = F.linear(latent.float(), args["wa"].float()).bfloat16()
        decay = F.linear(inner.float(), args["wb"].float()).bfloat16().float().view_as(q)
        decay = torch.exp(lower * torch.sigmoid(args["a"].exp()[:, None] * (decay + args["bias"])))
        beta = F.linear(latent.float(), args["wbet"].float()).bfloat16().float().sigmoid()
        values = torch.empty_like(v)
        for t in range(len(x)):
            state.mul_(decay[t].unsqueeze(-2))
            key = k[t].unsqueeze(-2)
            update = beta[t, :, None] * (v[t] - (state * key).sum(-1))
            state.add_(update.unsqueeze(-1) * key)
            values[t] = (state * q[t].unsqueeze(-2)).sum(-1) * scale
        values = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + eps)
        gate = F.linear(z, weights["wg"]).bfloat16().float().sigmoid()
        gated = (values * args["norm"]).flatten(1) * gate
        results.append(F.linear(unpack(*quantize(gated)), weights["wo"]).bfloat16())
    return {"out": torch.cat(results), "history": previous, "final": state}, torch.cat(normalized)


def fixture(tp=8, tokens=_DEFAULT_TOKENS, seed=32):
    if tp not in (1, 8):
        raise ValueError("Expected TP1 or TP8")
    heads = 64 // tp
    scratch_bytes(tokens, heads)
    generator = torch.Generator().manual_seed(seed)

    def sample(*shape, dtype=BF, std=0.02):
        return (torch.randn(shape, generator=generator) * std).to(dtype)

    args = projection_inputs(tokens, heads, sample)
    args["a"] = sample(heads, dtype=FP, std=0.1)
    args["bias"] = sample(heads, DK, dtype=FP, std=0.1)
    args["previous"] = sample(3, 2 * heads * DV)
    args["initial"] = sample(heads, DV, DK, dtype=FP, std=0.002)
    scalars = (DK**-0.5, -5.0, 1e-5)
    expected, normalized = reference(args, *scalars)
    for name in ("wc", "wqk", "wv", "wa", "wb", "wbet", "wg", "wo"):
        args[name] = pack_nz(args[name])
    return dict(args=args, expected=expected, normalized=normalized, scalars=scalars)


def expected_outputs(case):
    ref = case["normalized"]
    return dict(**case["expected"], latent=F.pad(ref.bfloat16(), (0, 0, 0, _capacity(len(ref)) - len(ref))))


def tolerances(case):
    def check_history(actual, expected, **kwargs):
        # Recheck the Q/K tap at the exact BF16-to-MX boundary when a
        # latent rounding midpoint changes the corresponding MX payload.
        args = case["args"]
        tokens = len(args["x"])
        tail = min(3, tokens)
        observed = kwargs["actual_outputs"]["latent"][:tokens][-tail:].cpu()
        predicted = case["normalized"][-tail:].bfloat16()
        target = case["expected"]["history"]
        if not torch.equal(observed, predicted):
            target = target.clone()
            w = unpack(args["wqk"].transpose(0, 1).flatten(1), args["wqks"])
            target[-tail:, : w.size(0)] = F.linear(unpack(*quantize(observed)), w).bfloat16()
        return ratio_allclose(max_error_ratio=0)(actual, target, **kwargs)

    return {
        "history": check_history,
        "out": ratio_allclose(atol=5e-5, max_error_ratio=0),
        "final": ratio_allclose(atol=5e-5, max_error_ratio=0),
    }


def check_storage(case, actual):
    ref = case["normalized"]
    observed = actual["latent"].cpu()
    live = observed[: len(ref)]
    low, high = (ref - 5e-6).bfloat16(), (ref + 5e-6).bfloat16()
    if not ((live >= low) & (live <= high)).all() or observed[len(ref) :].count_nonzero():
        raise AssertionError("Invalid normalized latent or nonzero latent padding")
    if len(ref) < 3 and not torch.equal(
        actual["history"].cpu()[: 3 - len(ref)], case["args"]["previous"][len(ref) :]
    ):
        raise AssertionError("Prefill dropped the incoming convolution history")
    for name, target in case["expected"].items():
        value = actual[name].cpu().float()
        if not torch.isfinite(value).all() or (value - target.float()).norm() > 0.005 * target.float().norm():
            raise AssertionError(f"{name} is non-finite or exceeds 0.5% relative L2 error")


def validate(case, actual):
    validate_golden(actual, expected_outputs(case), atol=0.005, rtol=0.01, compare_fn=tolerances(case))
    check_storage(case, actual)


def buffers(args):
    tokens, heads = len(args["x"]), len(args["a"])
    return {
        "out": torch.full((tokens, HIDDEN), torch.nan, dtype=BF),
        "history": torch.full_like(args["previous"], torch.nan),
        "final": torch.full_like(args["initial"], torch.nan),
        "scratch": torch.empty(scratch_bytes(tokens, heads), dtype=torch.uint8),
    }


def run_case(kernel, case, device):
    args = case["args"]
    result = buffers(args)
    scale, lower, eps = case["scalars"]
    prefill(kernel, args, **result, scale=scale, lower_bound=lower, eps=eps, host_device=device)
    tokens = len(args["x"])
    scratch = result.pop("scratch")
    result["latent"] = scratch[: _capacity(tokens) * LATENT * BF.itemsize].view(BF).view(-1, LATENT).clone()
    return result


def run_golden(case, options):
    inputs = case["args"]
    tokens, heads = len(inputs["x"]), len(inputs["a"])
    bind_arguments(
        inputs,
        **buffers(inputs),
        scale=case["scalars"][0],
        lower_bound=case["scalars"][1],
        eps=case["scalars"][2],
        host_device=options.device,
    )
    specs = []
    for name in prefill_program.param_names:
        if name in inputs:
            t = inputs[name]
            if t.dtype == F8:
                t = t.view(torch.uint8)
            specs.append(TensorSpec(name, list(t.shape), t.dtype, init_value=t))
    for name, value in expected_outputs(case).items():
        specs.append(TensorSpec(name, list(value.shape), value.dtype))
    for name, value in zip(("scale", "lower", "eps"), case["scalars"], strict=True):
        specs.append(ScalarSpec(name, FP, value))

    def golden(tensors):
        for name, value in expected_outputs(case).items():
            tensors[name].copy_(value)

    result = run(
        fn=prefill_program,
        specs=specs,
        golden_fn=golden,
        compare_fn=tolerances(case),
        atol=0.005,
        rtol=0.01,
        constexpr=_workspace_layout(heads),
        config=dict(backend_type="a5", execution_mode=False, device_id=options.device or 0),
        a5_default_runtime="host_build_graph",
        return_tensors=True,
        compile_only=options.compile_only,
        runtime_dir=options.runtime_dir,
    )
    if not result.passed:
        raise RuntimeError(result.error)
    if not options.compile_only:
        check_storage(case, result.tensors)


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--compile-only", action="store_true")
    modes.add_argument("--save-data", type=Path)
    modes.add_argument("--device", "-d", type=int)
    modes.add_argument("--check-result", type=Path)
    parser.add_argument("--platform", "-p", choices=("a5",), default="a5")
    parser.add_argument("--tp", type=int, choices=(1, 8))
    parser.add_argument("--tokens", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--golden-data", type=Path)
    parser.add_argument("--save-result", type=Path)
    parser.add_argument("--runtime-dir")
    options = parser.parse_args()
    if options.runtime_dir and (options.device is None or options.library or options.save_result):
        parser.error("--runtime-dir requires --device without --library or --save-result")
    if options.library and options.device is None:
        parser.error("--library requires --device")
    if options.check_result and not options.golden_data:
        parser.error("--check-result requires --golden-data")
    if options.save_result and options.device is None:
        parser.error("--save-result requires --device")
    if options.golden_data:
        shape_args = (options.tp, options.tokens, options.seed)
        if options.save_data or any(v is not None for v in shape_args):
            parser.error("--golden-data already includes the generated configuration")
        case = torch.load(options.golden_data, map_location="cpu", weights_only=True, mmap=True)
    else:
        tp = options.tp or 8
        tokens = _DEFAULT_TOKENS if options.tokens is None else options.tokens
        case = fixture(tp, tokens, 32 if options.seed is None else options.seed)
    if options.save_data:
        options.save_data.parent.mkdir(parents=True, exist_ok=True)
        torch.save(case, options.save_data)
        return
    if options.compile_only or not (options.library or options.check_result or options.save_result):
        run_golden(case, options)
        return
    if options.check_result:
        result = torch.load(options.check_result, map_location="cpu", weights_only=True, mmap=True)
    else:
        library = options.library
        if library is None:
            root = Path(__file__).resolve().parents[2]
            subprocess.run(
                ["bash", str(Path(__file__).with_name("build.sh")), "prefill"], cwd=root, check=True
            )
            build = Path(os.environ.get("PYPTO_PROG_BUILD_DIR") or "build_output")
            library = root / build / "kimi_k3_2_flash/prefill.so"
        result = run_case(Kernel(library), case, options.device)
    if options.save_result:
        options.save_result.parent.mkdir(parents=True, exist_ok=True)
        torch.save(result, options.save_result)
        return
    validate(case, result)


if __name__ == "__main__":
    main()
