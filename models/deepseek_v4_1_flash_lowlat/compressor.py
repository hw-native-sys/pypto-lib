# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# ci: no-sim
"""Ratio-1 and ratio-2 compression into a provisional KV and index suffix."""

import pypto.language as pl
import torch
from golden import ScalarSpec, TensorSpec
from pypto.runtime import pto_isa_include_dir

from models.deepseek_v4_1_flash_lowlat.config import (
    COMPRESSED_CACHE_BYTES, D, HEAD_DIM, INDEX_HEAD_DIM, INDEX_ROW_BYTES, RMS_EPS,
)
from models.deepseek_v4_1_flash_lowlat.decode_shapes import M_TILE
from models.deepseek_v4_1_flash_lowlat.projection import KERNELS
from models.deepseek_v4_1_flash_lowlat.utils import FP4_LEVELS, rope
from models.deepseek_v4_1_flash_lowlat.validation import validate

STATE_RING = 8
HEAD_INV = 1.0 / HEAD_DIM
INDEX_INV = 1.0 / INDEX_HEAD_DIM
PROJ_N_TILE = 16
FIXTURE_HISTORY = 256


@pl.jit.extern(core_type="aiv", source=KERNELS / "compressor_pack.cpp", include_dirs=(pto_isa_include_dir(),))
def _pack(
    latent: pl.Tensor, index: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor, request: pl.Tensor,
    kv: pl.InOut[pl.Tensor], keys: pl.InOut[pl.Tensor],
    rows: pl.Scalar[pl.INDEX], ratio: pl.Scalar[pl.INDEX], base: pl.Scalar[pl.INDEX],
) -> tuple[pl.Tensor, pl.Tensor]:
    return kv, keys


@pl.jit.extern(core_type="aic", source=KERNELS / "bf16_proj_fast.cpp", include_dirs=(pto_isa_include_dir(),))
def _bf16_project(
    x: pl.Tensor, weight: pl.Tensor, out: pl.Out[pl.Tensor],
    kdim: pl.Scalar[pl.INDEX], ndim: pl.Scalar[pl.INDEX],
) -> pl.Tensor:
    return out


@pl.jit.inline(auto_scope=False)
def bf16_projection(
    x: pl.Tensor, weight: pl.Tensor, out: pl.Tensor,
    kdim: pl.constexpr, ndim: pl.constexpr, n_tile: pl.constexpr, dep: pl.Scalar[pl.TASK_ID],
):
    workers = pl.min(ndim // n_tile, pl.system.available_cluster_count())
    with pl.spmd(workers, name_hint="bf16_projection", deps=[dep], allow_early_resolve=True) as ready:
        out = _bf16_project(x, weight, out, kdim, ndim)
    return out, ready


@pl.jit.extern(core_type="aic", source=KERNELS / "compressor_pair.cpp", include_dirs=(pto_isa_include_dir(),))
def _bf16_project_pair(
    x: pl.Tensor, weight: pl.Tensor, gate: pl.Tensor, out: pl.Out[pl.Tensor], gates: pl.Out[pl.Tensor],
    kdim: pl.Scalar[pl.INDEX], ndim: pl.Scalar[pl.INDEX],
) -> tuple[pl.Tensor, pl.Tensor]:
    return out, gates


@pl.jit.inline(auto_scope=False)
def compress(
    x: pl.Tensor, wkv: pl.Tensor, wgate: pl.Tensor, gamma: pl.Tensor, wk: pl.Tensor, index_gamma: pl.Tensor,
    cos: pl.Tensor, sin: pl.Tensor, request: pl.Tensor, ring: pl.Tensor, provisional_ring: pl.Tensor,
    cache: pl.Tensor, keys: pl.Tensor, rows: pl.constexpr, ratio: pl.constexpr,
    dep: pl.Scalar[pl.TASK_ID],
):
    """Keep committed pair state and pages read-only during speculative verification."""
    projected = pl.create_tensor([M_TILE, HEAD_DIM], dtype=pl.FP32)
    gates = pl.create_tensor([M_TILE, HEAD_DIM], dtype=pl.FP32)
    if ratio == 2:
        workers = pl.min(HEAD_DIM // PROJ_N_TILE, pl.system.available_cluster_count())
        with pl.spmd(workers, name_hint="compressor_pair", deps=[dep], allow_early_resolve=True) as projected_pair:
            projected, gates = _bf16_project_pair(x, wkv, wgate, projected, gates, D, HEAD_DIM)
        kv_ready = projected_pair
    else:
        projected, kv_ready = bf16_projection(x, wkv, projected, D, HEAD_DIM, PROJ_N_TILE, dep)
    latent = pl.create_tensor([M_TILE, HEAD_DIM], dtype=pl.BF16)
    with pl.spmd(M_TILE, name_hint="compress_pool_normalize", deps=[kv_ready],
                 allow_early_resolve=True) as normalized:
        row = pl.tile.get_block_idx()
        value = pl.full([1, HEAD_DIM], dtype=pl.FP32, value=0.0)
        if row < rows and row < pl.read(request, [1]):
            current = projected[row : row + 1, :]
            value = current
            if ratio == 2:
                pos = pl.read(request, [0]) + row
                score = gates[row : row + 1, :]
                provisional_ring[row : row + 1, 0:HEAD_DIM] = current
                provisional_ring[row : row + 1, HEAD_DIM:2 * HEAD_DIM] = score
                if pos % 2 == 1:
                    if row == 0:
                        prev_slot = (pos - 1) % STATE_RING
                        previous = ring[prev_slot : prev_slot + 1, 0:HEAD_DIM]
                        prev_score = ring[prev_slot : prev_slot + 1, HEAD_DIM:2 * HEAD_DIM]
                    else:
                        previous = projected[row - 1 : row, :]
                        prev_score = gates[row - 1 : row, :]
                    high = pl.maximum(prev_score, score)
                    w0 = pl.exp(pl.sub(prev_score, high))
                    w1 = pl.exp(pl.sub(score, high))
                    denominator = pl.add(w0, w1)
                    a = pl.mul(previous, pl.div(w0, denominator))
                    b = pl.mul(current, pl.div(w1, denominator))
                    value = pl.add(a, b)
        rounded = pl.cast(value, pl.BF16, mode="rint")
        value32 = pl.cast(rounded, pl.FP32)
        square = pl.mul(value32, value32)
        sums = pl.col_sum(pl.reshape(square, [HEAD_DIM // 8, 8]))
        total = pl.cast(0.0, pl.FP32)
        for i in pl.unroll(8):
            total = total + pl.read(sums, [0, i])
        factors = pl.add(pl.full([1, 8], dtype=pl.FP32, value=0.0), total * HEAD_INV + RMS_EPS)
        inverse = pl.read(pl.rsqrt(factors), [0, 0])
        latent[row : row + 1, :] = pl.cast(pl.mul(pl.mul(value32, inverse), pl.cast(gamma[:, :], pl.FP32)), pl.BF16, mode="rint")
    projected_index = pl.create_tensor([M_TILE, INDEX_HEAD_DIM], dtype=pl.FP32)
    projected_index, index_ready = bf16_projection(latent, wk, projected_index, HEAD_DIM, INDEX_HEAD_DIM, PROJ_N_TILE, normalized)
    index = pl.create_tensor([M_TILE, INDEX_HEAD_DIM], dtype=pl.BF16)
    with pl.spmd(rows, name_hint="compress_index_rms", deps=[index_ready], allow_early_resolve=True) as index_norm:
        row = pl.tile.get_block_idx()
        rounded = pl.cast(projected_index[row : row + 1, :], pl.BF16, mode="rint")
        value32 = pl.cast(rounded, pl.FP32)
        square = pl.mul(value32, value32)
        sums = pl.col_sum(pl.reshape(square, [INDEX_HEAD_DIM // 8, 8]))
        total = pl.cast(0.0, pl.FP32)
        for i in pl.unroll(8):
            total = total + pl.read(sums, [0, i])
        factors = pl.add(pl.full([1, 8], dtype=pl.FP32, value=0.0), total * INDEX_INV + RMS_EPS)
        inverse = pl.read(pl.rsqrt(factors), [0, 0])
        index[row : row + 1, :] = pl.cast(pl.mul(pl.mul(value32, inverse), pl.cast(index_gamma[:, :], pl.FP32)), pl.BF16, mode="rint")
    base = pl.tensor.dim(cache, 0) - M_TILE
    packed_rows = (rows + ratio - 1) // ratio
    pack_workers = pl.min(packed_rows * (HEAD_DIM // INDEX_HEAD_DIM + 1), pl.system.available_aiv_count())
    with pl.spmd(pack_workers, name_hint="compress_publish_provisional", deps=[index_norm],
                 allow_early_resolve=True) as ready:
        cache, keys = _pack(latent, index, cos, sin, request, cache, keys, rows, ratio, base)
    return cache, keys, ready


def golden_pack(values, group, *, e8m0, even):
    grouped = values.float().unflatten(-1, (-1, group))
    floor = 2.0 ** -126 if e8m0 else 2.0 ** -9
    scale = (grouped.abs().amax(-1) / 6).clamp_min(floor)
    if e8m0:
        exp = scale.log2().ceil().clamp(-126, 127)
        stored = (exp + 127).byte()
        scale = exp.exp2()
    else:
        stored = scale.bfloat16()
        scale = stored.float()
    value = grouped / scale.unsqueeze(-1)
    levels = torch.tensor(FP4_LEVELS)
    distance = (value.abs().unsqueeze(-1) - levels).abs()
    if even:
        choices = distance == distance.amin(-1, keepdim=True)
        rank = torch.tensor([0, 9, 2, 11, 4, 13, 6, 15])
        code = torch.where(choices, rank, 32).argmin(-1).byte()
    else:
        code = distance.argmin(-1).byte()
    code |= torch.signbit(value).byte() << 3
    flat = code.flatten(-2)
    payload = flat[..., 0::2] | (flat[..., 1::2] << 4)
    return torch.cat((payload, stored.contiguous().view(torch.uint8)), -1)


def golden_unpack(packed, width, group, *, e8m0):
    payload = packed[..., :width // 2]
    code = torch.stack((payload & 15, payload >> 4), -1).flatten(-2)
    values = torch.tensor(FP4_LEVELS)[(code & 7).long()]
    values = torch.where(code & 8 != 0, -values, values)
    scales = packed[..., width // 2:].contiguous()
    scales = (scales.float() - 127).exp2() if e8m0 else scales.view(torch.bfloat16).float()
    return values * scales.repeat_interleave(group, -1)


def golden_provisional(projected, gates, ring, anchor, active, ratio):
    """Return the active latent inputs, valid-cache mask and separate ring writes."""
    values = projected[:active].clone()
    valid = torch.ones(active, dtype=torch.bool)
    pending = torch.cat((projected[:active], gates[:active]), -1)
    if ratio == 2:
        for row in range(active):
            pos = anchor + row
            valid[row] = pos % 2 == 1
            if valid[row]:
                previous = pending[row - 1] if row else ring[(pos - 1) % STATE_RING]
                pv, pg = previous.chunk(2)
                weights = torch.stack((pg, gates[row])).softmax(0)
                values[row] = pv * weights[0] + projected[row] * weights[1]
    return values.bfloat16(), valid, pending


@pl.jit(auto_scope=False)
def compressor_entry(
    x: pl.Tensor, wkv: pl.Tensor, wgate: pl.Tensor, gamma: pl.Tensor, wk: pl.Tensor, index_gamma: pl.Tensor,
    cos: pl.Tensor, sin: pl.Tensor, request: pl.Tensor, ring: pl.Tensor,
    pending: pl.Out[pl.Tensor], cache: pl.InOut[pl.Tensor], keys: pl.InOut[pl.Tensor],
    rows: pl.constexpr, ratio: pl.constexpr,
):
    start = pl.system.task_invalid()
    cache, keys, _ = compress(x, wkv, wgate, gamma, wk, index_gamma, cos, sin, request, ring, pending,
                              cache, keys, rows, ratio, start)
    return pending, cache, keys


def pack_compressor_weight(weight: torch.Tensor) -> torch.Tensor:
    """Store output columns contiguously along the projection's K dimension."""
    return weight.transpose(-1, -2).contiguous()


def build(g):
    bf = torch.bfloat16
    tensors = [
        ("x", (M_TILE, D), bf), ("wkv", (HEAD_DIM, D), bf), ("wgate", (HEAD_DIM, D), bf),
        ("gamma", (1, HEAD_DIM), bf), ("wk", (INDEX_HEAD_DIM, HEAD_DIM), bf),
        ("index_gamma", (1, INDEX_HEAD_DIM), bf), ("cos", (M_TILE, 32), torch.float32),
        ("sin", (M_TILE, 32), torch.float32), ("request", (8,), torch.int32),
        ("ring", (STATE_RING, 2 * HEAD_DIM), torch.float32), ("pending", (M_TILE, 2 * HEAD_DIM), torch.float32),
        ("cache", (FIXTURE_HISTORY + M_TILE, COMPRESSED_CACHE_BYTES), torch.uint8),
        ("keys", (FIXTURE_HISTORY + M_TILE, INDEX_ROW_BYTES), torch.uint8),
    ]
    return [*(TensorSpec(n, s, d) for n, s, d in tensors), ScalarSpec("rows", torch.int32, g.rows)]


def check(g):
    rng = torch.Generator().manual_seed(59)
    weight = torch.arange(24, dtype=torch.bfloat16).reshape(6, 4)
    packed = pack_compressor_weight(weight)
    assert packed.is_contiguous() and packed.shape == (4, 6)
    torch.testing.assert_close(packed.T, weight, rtol=0, atol=0)
    for ratio in (1, 2):
        for anchor in (7, 8, 127, 128, 255, 256):
            keys = torch.randn(g.rows, HEAD_DIM, generator=rng)
            gates = torch.randn(g.rows, HEAD_DIM, generator=rng)
            ring = torch.randn(STATE_RING, 2 * HEAD_DIM, generator=rng)
            old = ring.clone()
            latent, valid, pending = golden_provisional(keys, gates, ring, anchor, g.rows, ratio)
            expected = []
            for row in range(g.rows):
                pos = anchor + row
                value = keys[row]
                if ratio == 2 and pos % 2:
                    prev, coeff = (pending[row - 1] if row else old[(pos - 1) % STATE_RING]).chunk(2)
                    value = torch.lerp(value, prev, (coeff - gates[row]).sigmoid())
                expected.append(value)
            torch.testing.assert_close(latent.float(), torch.stack(expected).bfloat16().float(), atol=0.008, rtol=0.001)
            assert valid.sum().item() == sum(ratio == 1 or pos % 2 for pos in range(anchor, anchor + g.rows))
            cos = torch.ones(g.rows, 32)
            sin = torch.zeros_like(cos)
            rotated = rope(latent[:, None, :], cos, sin).squeeze(1)
            packed = golden_pack(rotated, 16, e8m0=False, even=ratio == 1)
            idx = golden_pack(rotated[:, :INDEX_HEAD_DIM], 32, e8m0=True, even=True)
            assert packed.shape == (g.rows, COMPRESSED_CACHE_BYTES)
            assert idx.shape == (g.rows, INDEX_ROW_BYTES)
            assert torch.isfinite(golden_unpack(packed, HEAD_DIM, 16, e8m0=False)).all()
            for accepted in (0, 1, g.rows):
                committed = old.clone()
                for row in range(accepted):
                    committed[(anchor + row) % STATE_RING] = pending[row]
                for row in range(accepted, g.rows):
                    slot = (anchor + row) % STATE_RING
                    torch.testing.assert_close(committed[slot], old[slot])
            torch.testing.assert_close(ring, old, rtol=0, atol=0)


if __name__ == "__main__":
    validate(compressor_entry, build, check, variants={"ratio": (1, 2)})
