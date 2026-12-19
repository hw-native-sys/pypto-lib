# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""Native routed projection for the TP8 six-token target path."""

if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "models.deepseek_v4_1_flash_lowlat"

from pathlib import Path

import pypto.language as pl
import pypto.language.distributed as pld
from pypto.runtime import pto_isa_include_dir

_KERNELS = Path(__file__).parent / "kernels"
_INCLUDES = (pto_isa_include_dir(), _KERNELS)
_SOURCE = _KERNELS / "routed_mx4_ring.cpp"
_STRIDED_SOURCE = _KERNELS / "routed_mx4_ring_strided.cpp"
_LUT_SOURCE = _KERNELS / "routed_mx4_lut.cpp"
MX4_LUT_BYTES = 7936
MX4_ROWS = 48
_D = 5120
_W2_K = 2304
_SHARED_W2_K = 320
_W2_N = 160
_W2_PANELS = 32
_W13_PANELS = 36
_MX_GROUP = 32
_T_PAD = 16
_ACTIVE_TOKENS = 6
_CASE_EXPERTS = 2
_CASE_SLOTS = 12
_REDUCED_WORKERS = 13


@pl.jit.extern(core_type="aiv", aiv_source=_LUT_SOURCE, include_dirs=_INCLUDES)
def _initialize_lut(lut: pl.InOut[pl.Tensor[[1, MX4_LUT_BYTES], pl.UINT8]]):
    ...


@pl.jit.inline(auto_scope=False)
def routed_mx4_lut(lut: pl.Tensor[[1, MX4_LUT_BYTES], pl.UINT8]):
    with pl.spmd(1, name_hint="routed_mx4_lut"):
        _initialize_lut(lut)


@pl.jit.extern(core_type="mixed", aic_source=_SOURCE, aiv_source=_SOURCE,
               include_dirs=_INCLUDES, dual_aiv_dispatch=True)
def expert_routed_mx4(
    lut: pl.Tensor[[1, MX4_LUT_BYTES], pl.UINT8],
    x: pl.Tensor, sx: pl.Tensor, w13: pl.Tensor, s13: pl.Tensor,
    w2: pl.Tensor, s2: pl.Tensor, ids: pl.Tensor, count: pl.Tensor, coeff: pl.Tensor,
    shared_x: pl.Tensor, shared_sx: pl.Tensor,
    shared_w: pl.Tensor[None, pl.FP8E4M3FN, pl.NZ], shared_s2: pl.Tensor,
    payload: pl.InOut[pl.Tensor], backing: pl.InOut[pl.Tensor],
    wire: pl.InOut[pld.DistributedTensor], wire_row: pl.Scalar[pl.INDEX],
    x4: pl.InOut[pl.Tensor], s4: pl.InOut[pl.Tensor],
    h4: pl.InOut[pl.Tensor], hs4: pl.InOut[pl.Tensor],
):
    ...


@pl.jit.extern(core_type="mixed", aic_source=_STRIDED_SOURCE, aiv_source=_STRIDED_SOURCE,
               include_dirs=_INCLUDES, dual_aiv_dispatch=True)
def expert_routed_mx4_strided(
    lut: pl.Tensor[[1, MX4_LUT_BYTES], pl.UINT8],
    x: pl.Tensor, sx: pl.Tensor, w13: pl.Tensor, s13: pl.Tensor,
    w2: pl.Tensor, s2: pl.Tensor, ids: pl.Tensor, count: pl.Tensor, coeff: pl.Tensor,
    shared_x: pl.Tensor, shared_sx: pl.Tensor,
    shared_w: pl.Tensor[None, pl.FP8E4M3FN, pl.NZ], shared_s2: pl.Tensor,
    payload: pl.InOut[pl.Tensor], backing: pl.InOut[pl.Tensor],
    wire: pl.InOut[pld.DistributedTensor], wire_row: pl.Scalar[pl.INDEX],
    x4: pl.InOut[pl.Tensor], s4: pl.InOut[pl.Tensor],
    h4: pl.InOut[pl.Tensor], hs4: pl.InOut[pl.Tensor],
    sync_buf: pl.InOut[pl.Tensor], soft_sync: pl.Scalar[pl.INT32],
):
    ...


@pl.jit.inline(auto_scope=False)
def prepare_routed_mx4_sync(workers: pl.Scalar[pl.INDEX]):
    """Allocate per-launch barrier scratch and zero it only for sub-cluster launches."""
    sync_buf = pl.create_tensor([4, 96, 64], dtype=pl.UINT8)
    use_soft_sync = (
        workers < pl.system.available_cluster_count()
        or 2 * workers < pl.system.available_aiv_count()
    )
    soft_sync = pl.cast(use_soft_sync, pl.INT32)
    if use_soft_sync:
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="zero_mx4_soft_sync"):
            zeros = pl.tile.full([96, 64], dtype=pl.UINT8, value=0)
            for phase in pl.unroll(4):
                pl.store(zeros, [phase, 0, 0], sync_buf)
    return sync_buf, soft_sync


@pl.jit.inline(auto_scope=False)
def _run_routed_mx4_case(
    lut: pl.Tensor, x: pl.Tensor, sx: pl.Tensor, w13: pl.Tensor, s13: pl.Tensor,
    w2: pl.Tensor, s2: pl.Tensor, ids: pl.Tensor, count: pl.Tensor, coeff: pl.Tensor,
    shared_x: pl.Tensor, shared_sx: pl.Tensor, shared_nz: pl.Tensor[None, pl.FP8E4M3FN, pl.NZ], shared_s2: pl.Tensor,
    wire: pld.DistributedTensor, wire_row: pl.Scalar[pl.INDEX], workers: pl.Scalar[pl.INDEX],
    output: pl.Tensor,
):
    aivs = pl.system.available_aiv_count()
    with pl.spmd(pl.min(_W2_PANELS, aivs), name_hint="seed_mx4_wire") as seeded:
        worker = pl.tile.get_block_idx()
        stride = pl.tile.get_block_num()
        sentinel = pl.tile.full([_ACTIVE_TOKENS, _W2_N], dtype=pl.BF16, value=7.0)
        for panel in pl.range(worker, _W2_PANELS, stride):
            pl.store(sentinel, [wire_row, panel * _W2_N], wire)
    payload = pl.create_tensor([_CASE_SLOTS * _T_PAD, _W2_K], dtype=pl.FP8E4M3FN)
    backing = pl.create_tensor([_CASE_SLOTS, _T_PAD * (_W2_K // _MX_GROUP)], dtype=pl.FP8E8M0)
    x4 = pl.create_tensor([MX4_ROWS, _D // 2], dtype=pl.UINT8)
    s4 = pl.create_tensor([MX4_ROWS, _D // _MX_GROUP], dtype=pl.UINT8)
    h4 = pl.create_tensor([_CASE_SLOTS * MX4_ROWS, _W2_K // 2], dtype=pl.UINT8)
    hs4 = pl.create_tensor([_CASE_SLOTS * MX4_ROWS, 96], dtype=pl.UINT8)
    ready = pl.system.task_invalid()
    if (
        workers == _W2_PANELS
        and pl.system.available_cluster_count() == _W2_PANELS
        and pl.system.available_aiv_count() == 2 * _W2_PANELS
    ):
        with pl.spmd(_W2_PANELS, name_hint="expert_routed_mx4", sync_start=True, deps=[seeded]) as ready:
            expert_routed_mx4(
                lut, x, sx, w13, s13, w2, s2, ids, count, coeff,
                shared_x, shared_sx, shared_nz, shared_s2,
                payload, backing, wire, wire_row, x4, s4, h4, hs4,
            )
    else:
        sync_buf, soft_sync = prepare_routed_mx4_sync(workers)
        with pl.spmd(workers, name_hint="expert_routed_mx4_strided", sync_start=True, deps=[seeded]) as ready:
            expert_routed_mx4_strided(
                lut, x, sx, w13, s13, w2, s2, ids, count, coeff,
                shared_x, shared_sx, shared_nz, shared_s2,
                payload, backing, wire, wire_row, x4, s4, h4, hs4, sync_buf, soft_sync,
            )
    with pl.spmd(pl.min(_W2_PANELS, aivs), name_hint="read_mx4_wire", deps=[ready]):
        worker = pl.tile.get_block_idx()
        stride = pl.tile.get_block_num()
        for panel in pl.range(worker, _W2_PANELS, stride):
            col = panel * _W2_N
            tile = pl.load(wire, [wire_row, col], [_ACTIVE_TOKENS, _W2_N])
            pl.store(tile, [0, col], output)


@pl.jit
def routed_mx4_rank(
    x: pl.Tensor[[_T_PAD, _D], pl.FP8E4M3FN],
    sx: pl.Tensor[[1, _T_PAD * (_D // _MX_GROUP)], pl.FP8E8M0],
    w13: pl.Tensor[[_CASE_EXPERTS, _W13_PANELS, 2, _D // 2, 64], pl.UINT8],
    s13: pl.Tensor[[_CASE_EXPERTS, (_D // _MX_GROUP) * (2 * _W2_K)], pl.FP8E8M0],
    w2: pl.Tensor[[_CASE_EXPERTS, _W2_PANELS, _W2_K, _W2_N // 2], pl.UINT8],
    s2: pl.Tensor[[_CASE_EXPERTS, (_W2_K // _MX_GROUP) * _D], pl.FP8E8M0],
    ids_single: pl.Tensor[[1, _CASE_SLOTS], pl.INT32],
    count_single: pl.Tensor[[1], pl.INT32],
    coeff_single: pl.Tensor[[_CASE_SLOTS, _T_PAD], pl.FP32],
    ids_reduced: pl.Tensor[[1, _CASE_SLOTS], pl.INT32],
    count_reduced: pl.Tensor[[1], pl.INT32],
    coeff_reduced: pl.Tensor[[_CASE_SLOTS, _T_PAD], pl.FP32],
    shared_x: pl.Tensor[[_T_PAD, _SHARED_W2_K], pl.FP8E4M3FN],
    shared_sx: pl.Tensor[[1, _T_PAD * (_SHARED_W2_K // _MX_GROUP)], pl.FP8E8M0],
    shared_w: pl.Tensor[[_SHARED_W2_K, _D], pl.FP8E4M3FN],
    shared_s2: pl.Tensor[[_SHARED_W2_K // _MX_GROUP, _D], pl.FP8E8M0],
    wire: pld.DistributedTensor,
    out_single: pl.Out[pl.Tensor[[_ACTIVE_TOKENS, _D], pl.BF16]],
    out_single_strided: pl.Out[pl.Tensor[[_ACTIVE_TOKENS, _D], pl.BF16]],
    out_reduced: pl.Out[pl.Tensor[[_ACTIVE_TOKENS, _D], pl.BF16]],
    worker_counts: pl.Out[pl.Tensor[[2], pl.INT32]],
):
    lut = pl.create_tensor([1, MX4_LUT_BYTES], dtype=pl.UINT8)
    routed_mx4_lut(lut)
    shared_nz: pl.Tensor[[_SHARED_W2_K, _D], pl.FP8E4M3FN, pl.NZ] = shared_w[:, :]
    mixed_capacity = pl.min(pl.system.available_cluster_count(), pl.system.available_aiv_count() // 2)
    full_workers = pl.min(_W2_PANELS, mixed_capacity)
    reduced_workers = pl.cast(1, pl.INDEX)
    if full_workers > 1:
        candidate = pl.min(_REDUCED_WORKERS, full_workers - 1)
        if candidate % 2 == 0:
            candidate = pl.max(1, candidate - 1)
        reduced_workers = candidate
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="record_mx4_workers"):
        pl.write(worker_counts, [0], pl.cast(full_workers, pl.INT32))
        pl.write(worker_counts, [1], pl.cast(reduced_workers, pl.INT32))
    _run_routed_mx4_case(
        lut, x, sx, w13, s13, w2, s2, ids_single, count_single, coeff_single,
        shared_x, shared_sx, shared_nz, shared_s2, wire, pl.cast(0, pl.INDEX), full_workers, out_single,
    )
    _run_routed_mx4_case(
        lut, x, sx, w13, s13, w2, s2, ids_single, count_single, coeff_single,
        shared_x, shared_sx, shared_nz, shared_s2, wire, pl.cast(_T_PAD, pl.INDEX), reduced_workers,
        out_single_strided,
    )
    _run_routed_mx4_case(
        lut, x, sx, w13, s13, w2, s2, ids_reduced, count_reduced, coeff_reduced,
        shared_x, shared_sx, shared_nz, shared_s2, wire, pl.cast(2 * _T_PAD, pl.INDEX), reduced_workers,
        out_reduced,
    )
    return out_single, out_single_strided, out_reduced, worker_counts


@pl.jit.host
def routed_mx4_test(
    x: pl.Tensor[[1, _T_PAD, _D], pl.FP8E4M3FN],
    sx: pl.Tensor[[1, 1, _T_PAD * (_D // _MX_GROUP)], pl.FP8E8M0],
    w13: pl.Tensor[[1, _CASE_EXPERTS, _W13_PANELS, 2, _D // 2, 64], pl.UINT8],
    s13: pl.Tensor[[1, _CASE_EXPERTS, (_D // _MX_GROUP) * (2 * _W2_K)], pl.FP8E8M0],
    w2: pl.Tensor[[1, _CASE_EXPERTS, _W2_PANELS, _W2_K, _W2_N // 2], pl.UINT8],
    s2: pl.Tensor[[1, _CASE_EXPERTS, (_W2_K // _MX_GROUP) * _D], pl.FP8E8M0],
    ids_single: pl.Tensor[[1, 1, _CASE_SLOTS], pl.INT32],
    count_single: pl.Tensor[[1, 1], pl.INT32],
    coeff_single: pl.Tensor[[1, _CASE_SLOTS, _T_PAD], pl.FP32],
    ids_reduced: pl.Tensor[[1, 1, _CASE_SLOTS], pl.INT32],
    count_reduced: pl.Tensor[[1, 1], pl.INT32],
    coeff_reduced: pl.Tensor[[1, _CASE_SLOTS, _T_PAD], pl.FP32],
    shared_x: pl.Tensor[[1, _T_PAD, _SHARED_W2_K], pl.FP8E4M3FN],
    shared_sx: pl.Tensor[[1, 1, _T_PAD * (_SHARED_W2_K // _MX_GROUP)], pl.FP8E8M0],
    shared_w: pl.Tensor[[1, _SHARED_W2_K, _D], pl.FP8E4M3FN],
    shared_s2: pl.Tensor[[1, _SHARED_W2_K // _MX_GROUP, _D], pl.FP8E8M0],
    out_single: pl.Out[pl.Tensor[[1, _ACTIVE_TOKENS, _D], pl.BF16]],
    out_single_strided: pl.Out[pl.Tensor[[1, _ACTIVE_TOKENS, _D], pl.BF16]],
    out_reduced: pl.Out[pl.Tensor[[1, _ACTIVE_TOKENS, _D], pl.BF16]],
    worker_counts: pl.Out[pl.Tensor[[1, 2], pl.INT32]],
):
    wire_buf = pld.alloc_window_buffer([3 * _T_PAD, _D], dtype=pl.BF16)
    for rank in pl.range(1):
        wire = pld.window(wire_buf, [3 * _T_PAD, _D], dtype=pl.BF16)
        routed_mx4_rank(
            x[rank], sx[rank], w13[rank], s13[rank], w2[rank], s2[rank],
            ids_single[rank], count_single[rank], coeff_single[rank],
            ids_reduced[rank], count_reduced[rank], coeff_reduced[rank],
            shared_x[rank], shared_sx[rank], shared_w[rank], shared_s2[rank],
            wire, out_single[rank], out_single_strided[rank], out_reduced[rank], worker_counts[rank], device=rank,
        )


def build_routed_mx4_specs():
    import torch

    from .mx4_weight_layout import to_native
    from .quant import (
        _quantize_mxfp8_activation,
        golden_mx_a_codes,
        pack_fp4_panels,
        pack_mx_b_scale_banks,
        pack_routed_w13,
        pack_routed_w13_scales,
        pack_w2_zn_panels,
    )
    from .validation import operator_specs, small_fp4_indices, small_fp8, small_scale

    torch.manual_seed(73)
    x_bf16 = torch.randn(_T_PAD, _D, dtype=torch.bfloat16)
    x_bf16[_ACTIVE_TOKENS:] = 0
    x_fp8, _ = _quantize_mxfp8_activation(x_bf16, scale_alg=0)
    sx = golden_mx_a_codes(x_bf16).view(torch.float8_e8m0fnu)

    shared_bf16 = torch.randn(_T_PAD, _SHARED_W2_K, dtype=torch.bfloat16) * 0.25
    shared_bf16[_ACTIVE_TOKENS:] = 0
    shared_fp8, _ = _quantize_mxfp8_activation(shared_bf16, scale_alg=0)
    shared_sx = golden_mx_a_codes(shared_bf16).view(torch.float8_e8m0fnu)

    # Nonzero W13 and W2 weights differing across layout positions in native MXFP4 layout.
    w1 = small_fp4_indices((_CASE_EXPERTS, _D, _W2_K), ())
    w3 = small_fp4_indices((_CASE_EXPERTS, _D, _W2_K), ())
    s1 = torch.randint(119, 123, (_CASE_EXPERTS, _D // _MX_GROUP, _W2_K), dtype=torch.uint8)
    s3 = torch.randint(119, 123, (_CASE_EXPERTS, _D // _MX_GROUP, _W2_K), dtype=torch.uint8)
    w2_codes = small_fp4_indices((_CASE_EXPERTS, _W2_K, _D), ())
    s2 = torch.randint(119, 123, (_CASE_EXPERTS, _W2_K // _MX_GROUP, _D), dtype=torch.uint8)

    w13 = to_native("routed_w13", pack_routed_w13(w1, w3))
    s13 = pack_routed_w13_scales(s1, s3).view(torch.float8_e8m0fnu)
    w2 = to_native("routed_w2", pack_w2_zn_panels(pack_fp4_panels(w2_codes, _W2_N)))
    s2_packed = pack_mx_b_scale_banks(s2).view(torch.float8_e8m0fnu)

    ids_single = torch.full((1, _CASE_SLOTS), -1, dtype=torch.int32)
    ids_single[0, 0] = 0
    count_single = torch.tensor([1], dtype=torch.int32)
    coeff_single = torch.zeros((_CASE_SLOTS, _T_PAD), dtype=torch.float32)
    coeff_single[0, :_ACTIVE_TOKENS] = torch.linspace(0.4, 0.9, _ACTIVE_TOKENS)

    ids_reduced = torch.full((1, _CASE_SLOTS), -1, dtype=torch.int32)
    ids_reduced[0, :8] = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.int32)
    count_reduced = torch.tensor([8], dtype=torch.int32)
    coeff_reduced = torch.zeros((_CASE_SLOTS, _T_PAD), dtype=torch.float32)
    for slot in range(8):
        coeff_reduced[slot, :_ACTIVE_TOKENS] = torch.linspace(0.08 + 0.02 * slot, 0.18 + 0.02 * slot, _ACTIVE_TOKENS)

    initial = dict(
        x=x_fp8.flatten(-2).unsqueeze(0),
        sx=sx.reshape(1, 1, -1),
        w13=w13.unsqueeze(0),
        s13=s13.unsqueeze(0),
        w2=w2.unsqueeze(0),
        s2=s2_packed.unsqueeze(0),
        ids_single=ids_single.unsqueeze(0),
        count_single=count_single.unsqueeze(0),
        coeff_single=coeff_single.unsqueeze(0),
        ids_reduced=ids_reduced.unsqueeze(0),
        count_reduced=count_reduced.unsqueeze(0),
        coeff_reduced=coeff_reduced.unsqueeze(0),
        shared_x=shared_fp8.flatten(-2).unsqueeze(0),
        shared_sx=shared_sx.reshape(1, 1, -1),
        shared_w=small_fp8((_SHARED_W2_K, _D)).unsqueeze(0),
        shared_s2=small_scale((_SHARED_W2_K // _MX_GROUP, _D)).unsqueeze(0),
    )
    return operator_specs(routed_mx4_test, initial)


def golden_routed_mx4(tensors):
    import torch
    import torch.nn.functional as F

    from .config import FLASH
    from .mx4_weight_layout import to_broker
    from .quant import (
        _quantize_mxfp8_activation,
        decode_e8m0,
        unpack_fp4_panels,
        unpack_fp8_nz,
        unpack_mx_b_scale,
        unpack_routed_w13,
        unpack_w2_zn_panels,
    )

    def dequant_a(payload, scales):
        rows, width = payload.shape
        groups = width // _MX_GROUP
        raw = scales.view(torch.uint8).reshape(rows // 16, groups // 2, 16, 2).permute(0, 2, 1, 3).reshape(rows, groups)
        return (payload.float().unflatten(-1, (groups, _MX_GROUP)) * decode_e8m0(raw).unsqueeze(-1)).flatten(-2)

    def scaled_w(weight, scale):
        return weight.float() * decode_e8m0(scale).repeat_interleave(_MX_GROUP, 0)

    x_val = dequant_a(tensors["x"][0], tensors["sx"][0])
    shared_val = dequant_a(tensors["shared_x"][0], tensors["shared_sx"][0])
    shared_w = scaled_w(unpack_fp8_nz(tensors["shared_w"][0]), unpack_mx_b_scale(tensors["shared_s2"][0]))
    shared_out = shared_val @ shared_w

    w13_broker = to_broker("routed_w13", tensors["w13"][0])
    w2_broker = to_broker("routed_w2", tensors["w2"][0])
    expert_outs = []
    for expert in range(_CASE_EXPERTS):
        gate, up, sg, su = unpack_routed_w13(w13_broker[expert], tensors["s13"][0, expert])
        down = unpack_fp4_panels(unpack_w2_zn_panels(w2_broker[expert]))
        sd = unpack_mx_b_scale(tensors["s2"][0, expert].reshape(_W2_K // _MX_GROUP, _D))
        rw1, rw2, rw3 = scaled_w(gate, sg), scaled_w(down, sd), scaled_w(up, su)
        g = (x_val @ rw1).bfloat16().float().clamp(max=FLASH.swiglu_limit)
        u = (x_val @ rw3).bfloat16().float().clamp(-FLASH.swiglu_limit, FLASH.swiglu_limit)
        h = F.silu(g) * u
        h8, hs = _quantize_mxfp8_activation(h, scale_alg=0)
        expert_outs.append((h8.float() * hs.unsqueeze(-1)).flatten(-2) @ rw2)

    for suffix, out_names in (("single", ("out_single", "out_single_strided")), ("reduced", ("out_reduced",))):
        used = tensors[f"count_{suffix}"][0, 0].item()
        ids = tensors[f"ids_{suffix}"][0, 0]
        coeff = tensors[f"coeff_{suffix}"][0]
        total = shared_out.clone()
        for slot in range(used):
            total = total + expert_outs[ids[slot].item()] * coeff[slot, :, None]
        expected = total[:_ACTIVE_TOKENS].bfloat16()
        assert (expected.float() - shared_out[:_ACTIVE_TOKENS].bfloat16().float()).abs().max().item() > 0.05
        for name in out_names:
            tensors[name][0] = expected
    tensors["worker_counts"][0, 0] = _W2_PANELS
    tensors["worker_counts"][0, 1] = _REDUCED_WORKERS


def _compare_worker_counts(actual, expected, **kwargs):
    full_w, reduced_w = (int(v) for v in actual[0].tolist())
    if full_w < 1 or full_w > _W2_PANELS or reduced_w < 1 or reduced_w > full_w:
        return False, f"invalid worker counts full={full_w} reduced={reduced_w}"
    if full_w > 1 and (reduced_w >= full_w or reduced_w % 2 == 0):
        return False, f"expected strictly smaller odd reduced_workers than full={full_w}, got {reduced_w}"
    return True, f"full_workers={full_w}, reduced_workers={reduced_w}"


def validate():
    import argparse

    import torch
    from golden import ratio_allclose, run
    from pypto.ir import DistributedConfig

    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--platform", choices=("a5",), default="a5")
    parser.add_argument("-d", "--device", default="0")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--runtime-dir", type=str, default=None)
    args = parser.parse_args()
    devices = [int(value) for value in args.device.split(",")]
    if len(devices) != 1 or devices[0] < 0:
        parser.error("expected one non-negative device ID")
    config = dict(backend_type="a5", execution_mode=False, distributed_config=DistributedConfig(device_ids=devices))
    cmp = ratio_allclose(atol=0.015, rtol=0.015, max_error_ratio=1e-4)
    result = run(
        fn=routed_mx4_test,
        specs=build_routed_mx4_specs(),
        golden_fn=golden_routed_mx4,
        rtol=0.015,
        atol=0.015,
        compare_fn={
            "out_single": cmp,
            "out_single_strided": cmp,
            "out_reduced": cmp,
            "worker_counts": _compare_worker_counts,
        },
        config=config,
        compile_only=args.compile_only,
        runtime_dir=args.runtime_dir,
        return_tensors=not args.compile_only,
        a5_default_runtime="host_build_graph",
    )
    if not result.passed:
        raise SystemExit(result.error or 1)
    if not args.compile_only:
        full_w, reduced_w = (int(v) for v in result.tensors["worker_counts"][0].tolist())
        if full_w > 1:
            assert reduced_w < full_w and reduced_w % 2 == 1
            torch.testing.assert_close(
                result.tensors["out_single"], result.tensors["out_single_strided"], rtol=0, atol=0,
            )
        else:
            print("[routed_mx4] cross-grid parity not checked on 1 mixed block; golden comparison passed.")


if __name__ == "__main__":
    validate()
