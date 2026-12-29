# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Kimi K3.2 Flash MegaKDA Verify on one Ascend 950 shard."""
# ci: no-sim

import argparse
import os
import subprocess
from pathlib import Path

import pypto.language as pl
import torch
import torch.nn.functional as F

from golden import ScalarSpec, TensorSpec, ratio_allclose, run, validate_golden
from models.kimi_k3_2_flash.config import DK, DV, HIDDEN, LATENT, TP1_BATCHES, TP8_BATCHES
from models.kimi_k3_2_flash.utils import Kernel

BF = torch.bfloat16
FP = torch.float32
F8 = torch.float8_e4m3fn
POOLS = ("pool", "state", "u", "k", "d")

_EXTERN = Path(__file__).resolve().parent / "kernels" / "extern.cpp"


@pl.jit.extern(
    core_type="mixed",
    aic_source=_EXTERN,
    aiv_source=_EXTERN,
    include_dirs=(_EXTERN.parent,),
    dual_aiv_dispatch=True,
)
def _verify_task(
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
    ids: pl.Tensor,
    counts: pl.Tensor,
    a: pl.Tensor,
    bias: pl.Tensor,
    pool: pl.InOut[pl.Tensor],
    state: pl.InOut[pl.Tensor],
    u: pl.InOut[pl.Tensor],
    k: pl.InOut[pl.Tensor],
    d: pl.InOut[pl.Tensor],
    out: pl.Out[pl.Tensor],
    latent: pl.Out[pl.Tensor],
    scratch: pl.Out[pl.Tensor],
    scale: pl.Scalar[pl.FP32],
    lower: pl.Scalar[pl.FP32],
    eps: pl.Scalar[pl.FP32],
): ...


@pl.jit
def verify_program(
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
    ids: pl.Tensor,
    counts: pl.Tensor,
    a: pl.Tensor,
    bias: pl.Tensor,
    pool: pl.InOut[pl.Tensor],
    state: pl.InOut[pl.Tensor],
    u: pl.InOut[pl.Tensor],
    k: pl.InOut[pl.Tensor],
    d: pl.InOut[pl.Tensor],
    out: pl.Out[pl.Tensor],
    latent: pl.Out[pl.Tensor],
    scale: pl.Scalar[pl.FP32],
    lower: pl.Scalar[pl.FP32],
    eps: pl.Scalar[pl.FP32],
    scratch_size: pl.constexpr,
):
    # Every specialization has one fixed task. Its barriers need all workers together.
    pl.system.set_outer_calendar_hash(0)
    scratch = pl.create_tensor([scratch_size], dtype=pl.UINT8)
    workers = pl.system.available_cluster_count()
    with pl.spmd(workers, sync_start=True, name_hint="mega_kda_verify"):
        _verify_task(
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
            ids,
            counts,
            a,
            bias,
            pool,
            state,
            u,
            k,
            d,
            out,
            latent,
            scratch,
            scale,
            lower,
            eps,
        )


def dimensions(batch, heads, steps):
    if heads == 8 and steps in (4, 8) and batch % 8 == 0 and batch // 8 in TP8_BATCHES:
        return
    if heads == 64 and steps == 8 and batch in TP1_BATCHES:
        return
    raise ValueError("Expected TP8 S4/S8 or TP1 S8 with a supported gathered batch")


def scratch_bytes(rows, heads):
    # Keep the direct launcher's buffer contract for existing shared libraries.
    width = heads * DV
    return rows * (3 * LATENT + LATENT // 32 + 12 * width + width // 32 + 2 * max(16, heads))


def _workspace_bytes(rows, heads):
    # The graph returns the BF16 latent separately. The FP32 projection
    # and the MXFP8 input to Wo share storage across the last norm barrier.
    width = heads * DV
    shared = max(LATENT * FP.itemsize, width + width // 32)
    value = width * FP.itemsize if heads == 64 else 0
    decay_and_beta = (heads * DK + max(16, heads)) * BF.itemsize
    return rows * (LATENT + LATENT // 32 + shared + value + decay_and_beta)


def pack_nz(matrix):
    """Pack [N,K] into physical [K/C0, ceil(N/16)*16, C0] with 32-byte C0."""
    n, k = matrix.shape
    c0 = 32 // matrix.element_size()
    if n % 16:
        matrix = F.pad(matrix, (0, 0, 0, 16 - n % 16))
    return matrix.view(-1, k // c0, c0).transpose(0, 1).contiguous()


def bind_arguments(args, out, scratch, scale, lower_bound, eps, host_device):
    """Check the physical buffers before either CCE entry sees them."""
    batch, heads = args["ids"].numel(), args["a"].numel()
    rows = args["x"].size(0)
    if not batch or rows % batch:
        raise ValueError("Expected a whole number of positions per request")
    steps = rows // batch
    dimensions(batch, heads, steps)
    width, blocks = heads * DV, args["pool"].size(0)
    length = args["pool"].size(1)
    if not blocks or length < steps + 2:
        raise ValueError("Expected at least one block and S + 2 convolution rows")
    if not -5 <= lower_bound <= 0 or not torch.finfo(FP).tiny <= eps <= torch.finfo(FP).max:
        raise ValueError("Invalid decay lower bound or normalization epsilon")
    if not abs(scale) <= torch.finfo(FP).max:
        raise ValueError("Expected a finite FP32 query scale")
    device = args["x"].device
    if host_device is not None and device.type != "cpu":
        raise ValueError("Host validation requires CPU tensors")
    tensors = {}

    def bind(name, dtype, shape, tensor=None):
        value = args[name] if tensor is None else tensor
        layout = value.is_contiguous()
        if name in POOLS and value.ndim > 1 and value.size(0) > 0:
            layout = value[0].is_contiguous() and value.stride(0) >= value[0].numel()
        if value.device != device or value.dtype != dtype or value.shape != shape or not layout:
            raise ValueError(f"Invalid {name}, expected {dtype} {shape} on {device}")
        tensors[name] = value

    def mx(name, n, k):
        bind(name, F8, (k // 32, n, 32))
        bind(name + "s", torch.uint8, (n, k // 32))

    bind("x", F8, (rows, HIDDEN))
    bind("xs", torch.uint8, (rows, HIDDEN // 32))
    mx("wc", LATENT, HIDDEN)
    bind("gain", BF, (LATENT,))
    mx("wqk", width, LATENT)
    mx("wv", width, HIDDEN)
    bind("wa", BF, (LATENT // 16, DK, 16))
    bind("wb", BF, (DK // 16, heads * DK, 16))
    bind("wbet", BF, (LATENT // 16, max(16, heads), 16))
    mx("wg", width, LATENT)
    bind("norm", FP, (DV,))
    mx("wo", HIDDEN, width)
    bind("filter", FP, (4, 2 * width))
    bind("pool", BF, (blocks, length, 2 * width))
    bind("state", FP, (blocks, heads, DV, DK))
    bind("u", FP, (blocks, heads, steps, DV))
    bind("k", torch.float16, (blocks, heads, steps, DK))
    bind("d", FP, (blocks, heads, steps, DK))
    bind("ids", torch.int32, (batch,))
    bind("counts", torch.int32, (batch,))
    bind("a", FP, (heads,))
    bind("bias", FP, (heads, DK))
    bind("out", BF, (rows, HIDDEN), out)
    bind("scratch", torch.uint8, (scratch_bytes(rows, heads),), scratch)
    integers = (batch, blocks, *(tensors[name].stride(0) for name in POOLS), heads, steps)
    return tensors, integers


def verify(kernel, args, out, scratch, *, scale=DK**-0.5, lower_bound=-5.0, eps=1e-5, host_device=None):
    """Verify one gathered shard and publish Conv, FP32 U, FP16 K and FP32 decay.

    Nonzero slot IDs must be unique in [1, blocks). The caller supplies
    contiguous physical NZ buffers and keeps the stream inputs alive.
    """
    tensors, integers = bind_arguments(args, out, scratch, scale, lower_bound, eps, host_device)
    kernel.run(tensors, (scale, lower_bound, eps), integers, host_device=host_device)
    return out, args["pool"], args["u"], args["k"], args["d"]


def quantize(x):
    """Round to BF16, then use OCP group-32 scale selection and saturating E4M3."""
    values = x.bfloat16().float().unflatten(-1, (-1, 32))
    maximum = values.abs().amax(-1)
    exponent = torch.frexp(maximum)[1]
    codes = (exponent + 118).clamp(0, 254).byte()
    codes[maximum == 0] = 0
    inverse = torch.where(codes > 0, torch.exp2(127 - codes.float()), 0.0)
    payload = (values * inverse.unsqueeze(-1)).clamp(-448, 448).to(F8)
    return payload.flatten(-2), codes


def unpack(payload, scales):
    return (payload.float().unflatten(-1, (-1, 32)) * torch.exp2(scales.float() - 127).unsqueeze(-1)).flatten(-2)


def reference(args, steps, scale, lower, eps):
    """Unpacked FP32 Torch recurrence with one state update per token."""
    ids = args["ids"].long()
    batch = len(ids)
    heads = args["a"].numel()
    width = heads * DV
    live = ids != 0

    def linear(x, name):
        return F.linear(x, unpack(args[name], args[name + "s"]))

    def norm(x, gain):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * gain.float()

    x = unpack(args["x"], args["xs"])
    c = linear(x, "wc")
    normalized = norm(c, args["gain"])
    latent = normalized.bfloat16()
    z = unpack(*quantize(latent))
    raw = torch.cat((linear(z, "wqk"), linear(x, "wv")), -1).view(batch, steps, 2 * width)
    conv = args["pool"].clone()
    start = (args["counts"].long() - 1).clamp_min(0)
    prev = conv[ids[:, None], start[:, None] + torch.arange(3)]
    history = torch.cat((prev, raw.bfloat16()), 1)
    conv[ids[live], : steps + 2] = history[live, 1:]
    taps = args["filter"]
    acc = sum(history[:, i : i + steps].float() * taps[i] for i in range(3))
    mixed = F.silu(acc + raw * taps[3]).bfloat16().float()
    q, k, v = mixed.split((heads * DK, heads * DK, width), -1)

    def unit(tensor):
        t = tensor.view(batch, steps, heads, DK)
        return t * torch.rsqrt(t.square().sum(-1, keepdim=True) + 1e-6)

    q, k = unit(q), unit(k)
    v = v.view(batch, steps, heads, DV)
    inner = F.linear(latent.float(), args["wa"].float()).bfloat16()
    raw_d = F.linear(inner.float(), args["wb"].float()).bfloat16().view_as(q)
    d = (lower * torch.sigmoid(args["a"].exp()[:, None] * (raw_d.float() + args["bias"]))).exp()
    beta = F.linear(latent.float(), args["wbet"].float()).bfloat16().view(batch, steps, heads, 1).float().sigmoid()
    state = args["state"][ids]
    updates, outputs = [], []
    for t in range(steps):
        state *= d[:, t].unsqueeze(-2)
        key = k[:, t].unsqueeze(-2)
        du = beta[:, t] * (v[:, t] - (state * key).sum(-1))
        state += du.unsqueeze(-1) * key
        outputs.append((state * q[:, t].unsqueeze(-2)).sum(-1) * scale)
        updates.append(du)
    gate = linear(z, "wg").bfloat16().float()
    gated = norm(torch.stack(outputs, 1), args["norm"]).reshape(-1, width) * gate.sigmoid()
    out = linear(unpack(*quantize(gated)), "wo").bfloat16()
    out.view(batch, steps, HIDDEN)[~live] = 0
    result = {"out": out, "pool": conv}
    for name, value in (("u", torch.stack(updates, 1)), ("k", k.half()), ("d", d)):
        result[name] = args[name].clone()
        result[name][ids[live]] = value.transpose(1, 2)[live]
    return result, normalized


def fixture(tp=8, requests=16, steps=4, seed=32, padded=False):
    heads, batch = 64 // tp, requests * tp
    dimensions(batch, heads, steps)
    rows, width, blocks = batch * steps, heads * DV, batch + 3
    generator = torch.Generator().manual_seed(seed)

    def sample(*shape, dtype=BF, std=0.02):
        return (torch.randn(shape, generator=generator) * std).to(dtype)

    args = {}

    def mx(name, n, k):
        args[name], args[name + "s"] = quantize(sample(n, k))

    mx("x", rows, HIDDEN)
    mx("wc", LATENT, HIDDEN)
    args["gain"] = 1 + sample(LATENT, std=0.1)
    mx("wqk", width, LATENT)
    mx("wv", width, HIDDEN)
    args["wa"] = sample(DK, LATENT)
    args["wb"] = sample(heads * DK, DK)
    args["wbet"] = sample(heads, LATENT)
    mx("wg", width, LATENT)
    args["norm"] = sample(DV, dtype=FP, std=0.2)
    mx("wo", HIDDEN, width)
    args["filter"] = sample(4, 2 * width, dtype=FP)
    args["pool"] = sample(blocks, steps + 2 + int(padded), 2 * width)
    args["state"] = sample(blocks, heads, DV, DK, dtype=FP, std=0.002)
    args["u"] = sample(blocks, heads, steps, DV, dtype=FP)
    args["k"] = sample(blocks, heads, steps, DK, dtype=torch.float16)
    args["d"] = sample(blocks, heads, steps, DK, dtype=FP)
    args["ids"] = torch.randperm(blocks - 1, generator=generator)[:batch].int() + 1
    if padded:
        args["ids"][::7] = 0
    args["counts"] = torch.arange(batch, dtype=torch.int32) % (steps + 1)
    args["a"] = sample(heads, dtype=FP, std=0.1)
    args["bias"] = sample(heads, DK, dtype=FP, std=0.1)
    scalars = (DK**-0.5, -5.0, 1e-5)
    expected, normalized = reference(args, steps, *scalars)
    for name in ("wc", "wqk", "wv", "wa", "wb", "wbet", "wg", "wo"):
        args[name] = pack_nz(args[name])
    return dict(args=args, expected=expected, normalized=normalized, scalars=scalars)


def convolution_reference(case, latent):
    """Check latent rounding before projecting the Q/K history from that boundary.

    A tiny FP32 reduction difference can flip BF16 rounding and then an
    E4M3 code. Only rows with a changed MX value require another CPU GEMM.
    The end-to-end reference for output, replay and relative L2 stays fixed.
    """
    args = case["args"]
    ref = case["normalized"]
    if latent.shape != ref.shape or latent.dtype != BF:
        raise ValueError("Expected a BF16 normalized latent")
    # Allow only BF16 codes reachable from a 5e-6 neighborhood of the
    # FP32 reference, including either neighbor at a rounding midpoint.
    low, high = (ref - 5e-6).bfloat16(), (ref + 5e-6).bfloat16()
    if not ((latent >= low) & (latent <= high)).all():
        raise AssertionError("Latent is outside the BF16 rounding interval")
    validate_golden({"latent": latent.float()}, {"latent": ref}, atol=5e-6, rtol=2**-8)
    predicted = unpack(*quantize(ref))
    observed = unpack(*quantize(latent))
    steps, width = args["u"].size(2), args["a"].numel() * DV
    ids = args["ids"].long()
    rows = (predicted != observed).any(-1).nonzero().flatten()
    rows = rows[ids[rows // steps] != 0]
    expected = case["expected"]["pool"]
    if not rows.numel():
        return expected
    print(f"[RUN]   {len(rows)} rows cross an MXFP8 rounding boundary")
    weight = unpack(args["wqk"].transpose(0, 1).flatten(1), args["wqks"])
    corrected = expected.clone()
    corrected[ids[rows // steps], 2 + rows % steps, :width] = F.linear(observed[rows], weight).bfloat16()
    return corrected


def check_storage(case, actual):
    """Check untouched blocks, padded slots, holes and the end-to-end error."""
    inputs, expected = case["args"], case["expected"]
    live = inputs["ids"].long()
    unused = torch.ones(inputs["pool"].size(0), dtype=torch.bool)
    unused[live] = False
    unused[0] = True
    for name in POOLS:
        t = actual[name].cpu()
        gap = t.stride(0) - t[0].numel()
        if gap > 0:
            holes = t.as_strided((t.size(0) - 1, gap), (t.stride(0), 1), t[0].numel())
            torch.testing.assert_close(holes, torch.full_like(holes, -7), rtol=0, atol=0)
    for name in ("pool", "u", "k", "d"):
        torch.testing.assert_close(actual[name].cpu()[unused], inputs[name][unused], rtol=0, atol=0)
    steps = inputs["u"].size(2)
    torch.testing.assert_close(
        actual["pool"].cpu()[:, steps + 2 :], inputs["pool"][:, steps + 2 :], rtol=0, atol=0
    )
    torch.testing.assert_close(
        actual["out"].cpu().view(-1, steps, HIDDEN)[live == 0],
        expected["out"].view(-1, steps, HIDDEN)[live == 0],
        rtol=0,
        atol=0,
    )
    for name, target in expected.items():
        value, ref = actual[name].cpu().float(), target.float()
        if (value - ref).norm() > 0.005 * ref.norm():
            raise AssertionError(f"{name} relative L2 error exceeds 0.5%")


def tolerances(case):
    def check_history(actual, expected, **kwargs):
        target = convolution_reference(case, kwargs["actual_outputs"]["latent"].cpu())
        return ratio_allclose(max_error_ratio=0)(actual, target, **kwargs)

    return {
        "pool": check_history,
        "out": ratio_allclose(atol=5e-5, max_error_ratio=0),
        "u": ratio_allclose(atol=5e-5, max_error_ratio=0),
        "state": ratio_allclose(atol=0, rtol=0, max_error_ratio=0),
        "k": ratio_allclose(max_error_ratio=0),
    }


def expected_outputs(case):
    return dict(**case["expected"], state=case["args"]["state"], latent=case["normalized"].bfloat16())


def validate(case, actual):
    """Use the same per-element and storage checks as the Golden entry."""
    expected = expected_outputs(case)
    validate_golden(
        {k: actual[k] for k in expected}, expected, atol=0.005, rtol=0.01, compare_fn=tolerances(case)
    )
    check_storage(case, actual)


def run_case(kernel, case, device):
    args = case["args"].copy()
    padded = args["pool"].size(1) > args["u"].size(2) + 2
    for i, name in enumerate(POOLS):
        t = args[name]
        if padded:
            stride = t[0].numel() + 32 * (i + 1)
            storage = torch.full((t.size(0), stride), -7, dtype=t.dtype)
            args[name] = storage[:, : t[0].numel()].view_as(t).copy_(t)
        else:
            args[name] = t.clone()
    rows = args["x"].size(0)
    scratch = torch.empty(scratch_bytes(rows, args["a"].numel()), dtype=torch.uint8)
    out = torch.full((rows, HIDDEN), torch.nan, dtype=BF)
    scale, lower, eps = case["scalars"]
    verify(kernel, args, out, scratch, scale=scale, lower_bound=lower, eps=eps, host_device=device)
    latent = scratch[: rows * LATENT * BF.itemsize].view(BF).view(rows, LATENT).clone()
    return {"out": out, "latent": latent, **{name: args[name] for name in POOLS}}


def run_golden(case, options):
    """Pass physical MXFP8 bytes and five in-place buffers to a single mixed task."""
    inputs = case["args"]
    rows, heads = inputs["x"].size(0), inputs["a"].numel()
    # The direct launcher stores the normalized latent at the front of scratch.
    # Make it a separate output here so the host can verify its rounding boundary.
    size = scratch_bytes(rows, heads)
    scratch = torch.empty(size, dtype=torch.uint8)
    bind_arguments(inputs, case["expected"]["out"], scratch, *case["scalars"], options.device)
    specs = []
    for name in verify_program.param_names:
        if name in inputs:
            t = inputs[name]
            if t.dtype == F8:
                t = t.view(torch.uint8)
            if name in POOLS:
                t = t.clone()
            specs.append(TensorSpec(name, list(t.shape), t.dtype, init_value=t))
    specs.append(TensorSpec("out", [rows, HIDDEN], BF))
    specs.append(TensorSpec("latent", [rows, LATENT], BF))
    for name, value in zip(("scale", "lower", "eps"), case["scalars"], strict=True):
        specs.append(ScalarSpec(name, FP, value))

    def golden(tensors):
        for name, value in expected_outputs(case).items():
            tensors[name].copy_(value)

    result = run(
        fn=verify_program,
        specs=specs,
        golden_fn=golden,
        compare_fn=tolerances(case),
        atol=0.005,
        rtol=0.01,
        constexpr={"scratch_size": _workspace_bytes(rows, heads)},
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
    parser.add_argument("--steps", type=int, choices=(4, 8))
    parser.add_argument("--requests-per-rank", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--padded", action="store_true")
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
        shape_args = (options.tp, options.steps, options.requests_per_rank, options.seed)
        if options.save_data or options.padded or any(v is not None for v in shape_args):
            parser.error("--golden-data already includes the generated configuration")
        case = torch.load(options.golden_data, map_location="cpu", weights_only=True, mmap=True)
    else:
        tp = options.tp or 8
        steps = options.steps or (8 if tp == 1 else 4)
        requests = 16 if options.requests_per_rank is None else options.requests_per_rank
        case = fixture(tp, requests, steps, 32 if options.seed is None else options.seed, options.padded)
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
            subprocess.run(["bash", str(Path(__file__).with_name("build.sh"))], cwd=root, check=True)
            build = Path(os.environ.get("PYPTO_PROG_BUILD_DIR") or "build_output")
            library = root / build / "kimi_k3_2_flash/mega.so"
        result = run_case(Kernel(library), case, options.device)
    if options.save_result:
        options.save_result.parent.mkdir(parents=True, exist_ok=True)
        torch.save(result, options.save_result)
        return
    validate(case, result)


if __name__ == "__main__":
    main()
