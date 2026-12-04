# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""CPU differential checks for MK1 row-head reduction and MX_A_ZZ stores."""

import pytest
import torch

from .utils import pack_a_scales, quantize_activation, rope


HEADS, PADDED, DIM, PANEL = 8, 16, 512, 64


def _factors(peaks, masses, sink):
    live = masses > 0
    ordered = torch.where(live, peaks, -1e30)
    maximum = torch.maximum(ordered.amax(-1, keepdim=True), sink)
    factors = (ordered - maximum).exp()
    total = torch.where(live, masses * factors, 0.0).sum(-1, keepdim=True)
    return factors, 1.0 / (total + (sink - maximum).exp())


def _ordered_bf16(numerators, factors, inverse):
    result = torch.zeros_like(numerators[..., 0, :])
    for part in range(numerators.shape[-2]):
        coefficient = factors[..., part, None]
        result = result + torch.where(coefficient > 0, numerators[..., part, :] * coefficient, 0.0)
    return (result * inverse).bfloat16()


def _wide_encode(values, cos, sin):
    groups = rope(values, cos, sin, inverse=True).float().reshape(-1, 16, 32)
    max_bits = groups.abs().amax(-1).view(torch.int32)
    exponent = ((max_bits >> 23) - 8).clamp(min=0)
    reciprocal = ((254 - exponent) << 23).view(torch.float32)
    fp32 = torch.where(exponent[..., None] > 0, groups * reciprocal[..., None], 0.0)
    return fp32.clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8).reshape(-1, DIM), exponent.to(torch.uint8)


@pytest.mark.parametrize("rows", range(1, 7))
@pytest.mark.parametrize("parts", (5, 21))
def test_row_head_merge_matches_panel_payload_and_scale_bytes(rows, parts):
    rng = torch.Generator().manual_seed(2048 + rows + parts)
    peaks = torch.randn(rows, HEADS, parts, generator=rng)
    masses = torch.rand(rows, HEADS, parts, generator=rng)
    masses[..., 1::4] = 0
    masses[0, 0] = 0
    peaks[masses == 0] = float("nan")
    sink = torch.randn(1, HEADS, 1, generator=rng)
    amplitudes = torch.tensor([-120, -118, -12, -7, -1, 0, 1, 4, 8, 9, 10, 81, 31, 62, 32, -32])
    ratios = torch.ldexp(torch.ones(DIM), amplitudes.repeat_interleave(32))
    num = torch.randn(rows, HEADS, parts, DIM, generator=rng) * ratios
    num[masses == 0] = float("nan")
    angles = torch.randn(rows, 32, generator=rng)
    cos, sin = angles.cos(), angles.sin()
    expected_payload = torch.zeros((PADDED, HEADS, DIM), dtype=torch.uint8)
    panel_bf16 = torch.empty((rows, HEADS, DIM), dtype=torch.bfloat16)
    expected_codes = torch.full((PADDED, HEADS * DIM // 32), 127, dtype=torch.uint8)
    for panel in range(DIM // PANEL):
        factor, inverse = _factors(peaks, masses, sink)
        at = slice(panel * PANEL, (panel + 1) * PANEL)
        tile = _ordered_bf16(num[..., at], factor, inverse)
        panel_bf16[..., at] = tile
        if panel == DIM // PANEL - 1:
            tile = rope(tile, cos, sin, inverse=True)
        payload, codes = quantize_activation(tile)
        # The native encoder masks a zero group to positive zero and code 0.
        zero = tile.reshape(rows, HEADS, 2, 32).abs().amax(-1) == 0
        codes = codes.masked_fill(zero, 0)
        expected_payload[:rows, :, at] = payload.view(torch.uint8).masked_fill(zero.repeat_interleave(32, -1), 0)
        expected_codes.reshape(PADDED, HEADS, 16)[:rows, :, 2 * panel:2 * panel + 2] = codes

    factors, inverse = _factors(peaks, masses, sink)
    wide = _ordered_bf16(num, factors, inverse)
    assert torch.equal(wide.view(torch.int16), panel_bf16.view(torch.int16))
    payload, codes = _wide_encode(wide, cos, sin)
    row_owner = torch.zeros((PADDED, HEADS, DIM), dtype=torch.uint8)
    scratch = torch.full((rows * HEADS, 32), 0xA5, dtype=torch.uint8)
    row_owner[:rows] = payload.reshape(rows, HEADS, DIM)
    scratch[:, :16] = codes
    packed = torch.full((HEADS, 8, PADDED, 2), 127, dtype=torch.uint8)
    for head in range(HEADS):
        packed[head, :, :rows] = scratch[head::HEADS, :16].reshape(rows, 8, 2).transpose(0, 1)
    assert torch.equal(row_owner, expected_payload)
    assert torch.equal(packed.flatten(), pack_a_scales(expected_codes).flatten())
    assert (packed[:, :, rows:] == 127).all()
    assert (row_owner[rows:] == 0).all()


def test_ordered_reduction_detects_partition_reassociation():
    parts = torch.tensor([2.0**25, 1.0, -2.0**25], dtype=torch.float32).reshape(3, 1)
    factors = torch.ones(3)
    one = torch.ones(1)
    assert _ordered_bf16(parts, factors, one).item() == 0.0
    assert _ordered_bf16(parts[[0, 2, 1]], factors, one).item() == 1.0


@pytest.mark.parametrize("active", range(7))
def test_alignment_and_event_balance_for_the_full_aiv_grid(active):
    row_bases = (0, 2048, 3072, 3200, 3328, 3456, 4480, 4992, 5024)
    pack_bases = (0, 512, 768)
    for worker in range(64):
        cluster, lane = divmod(worker, 2)
        assert 2 * cluster + lane == worker
        row, head = divmod(worker, HEADS)
        owns_row = row < active
        packs_head = worker < HEADS
        outstanding = set()
        arrivals = []

        def issue(producer, consumer, event):
            key = (producer, consumer, event)
            assert key not in outstanding
            outstanding.add(key)

        def await_event(producer, consumer, event):
            outstanding.remove((producer, consumer, event))

        def handoff(producer, consumer, event):
            issue(producer, consumer, event)
            await_event(producer, consumer, event)

        if owns_row:
            assert row < 6 and head < HEADS
            active_bases = list(row_bases)
            active_bases.extend(row_bases[1] + part * 32 for part in range(32))
            active_bases.extend(row_bases[-1] + (part * DIM + panel * PANEL) * 4
                                for part in range(32) for panel in range(8))
            active_bases.extend(row_bases[5] + panel * PANEL * 2 for panel in range(8))
            active_bases.extend(row_bases[6] + panel * PANEL for panel in range(8))
            assert all(address % 32 == 0 and address < 192 * 1024 for address in active_bases)
            assert (row * HEADS + head) * 32 + 32 <= 1536
            issue("MTE2", "V", 2)
            issue("MTE2", "V", 0)
            await_event("MTE2", "V", 2)
            handoff("V", "S", 0)
            await_event("MTE2", "V", 0)
            handoff("V", "S", 0)
            handoff("V", "MTE3", 0)
            handoff("MTE3", "S", 0)
        assert not outstanding
        arrivals.append(worker)
        if packs_head:
            assert all(address % 32 == 0 for address in pack_bases)
            assert all((pack_bases[1] + panel * PADDED * 2) % 32 == 0 for panel in range(8))
            if active:
                handoff("MTE2", "V", 0)
            handoff("V", "MTE3", 0)
        handoff("MTE3", "S", 7)
        assert not outstanding and arrivals == [worker]
        if worker >= 48:
            assert not owns_row and not packs_head
