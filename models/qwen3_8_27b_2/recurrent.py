# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Qwen3.8-27B grouped-key FP32 recurrent attention over a sequence of normalized Q/K vectors."""

from pathlib import Path

import pypto.language as pl

# Dynamic shape variables.
TOKENS = pl.dynamic("tokens")

# model config
HEADS = 48
KEY_HEADS = 16
DIM = 128

# tiling
CONV_TILE = 2048


@pl.jit.extern(
    core_type="aiv",
    aiv_source=Path(__file__).parent / "native/recurrent.cpp",
)
def head_sequence(
    mixed: pl.Tensor,
    decay: pl.Tensor,
    beta: pl.Tensor,
    flat: pl.Tensor,
    norm: pl.Tensor,
    unused: pl.Tensor,
    state: pl.InOut[pl.Tensor],
    out: pl.Out[pl.Tensor],
    length: pl.Scalar[pl.INDEX],
    mode: pl.Scalar[pl.INDEX],
) -> None: ...


@pl.jit.extern(
    core_type="aiv",
    aiv_source=Path(__file__).parent / "native/recurrent.cpp",
)
def head_segments(
    mixed: pl.Tensor,
    decay: pl.Tensor,
    beta: pl.Tensor,
    flat: pl.Tensor,
    norm: pl.Tensor,
    owners: pl.Tensor,
    state: pl.InOut[pl.Tensor],
    out: pl.Out[pl.Tensor],
    length: pl.Scalar[pl.INDEX],
    mode: pl.Scalar[pl.INDEX],
) -> None: ...


@pl.jit.inline
def prepare_row(
    ab: pl.Tensor,
    rate: pl.Tensor,
    bias: pl.Tensor,
    t: pl.Scalar[pl.INDEX],
    decay: pl.Tensor,
    beta: pl.Tensor,
):
    b = pl.cast(ab[t : t + 1, 0:HEADS], target_type=pl.FP32)
    a = pl.cast(ab[t : t + 1, HEADS : 2 * HEADS], target_type=pl.FP32)
    beta_bf = pl.cast(pl.recip(pl.add(pl.exp(pl.neg(b)), 1.0)), target_type=pl.BF16, mode="rint")
    beta[t : t + 1, :] = pl.cast(beta_bf, target_type=pl.FP32)
    shifted = pl.add(a, bias[:, :])
    softplus = pl.maximum(pl.log(pl.add(pl.exp(pl.minimum(shifted, 20.0)), 1.0)), shifted)
    decay[t : t + 1, :] = pl.exp(pl.mul(softplus, rate[:, :]))
    return decay, beta


@pl.jit.inline
def prepare_sequence(ab: pl.Tensor, rate: pl.Tensor, bias: pl.Tensor, length: pl.Scalar[pl.INDEX]):
    beta = pl.create_tensor([length, HEADS], dtype=pl.FP32)
    decay = pl.create_tensor([length, HEADS], dtype=pl.FP32)
    for worker in pl.spmd(pl.min(length, 48), name_hint="prepare_delta"):
        for t in pl.range(worker, length, 48):
            decay, beta = prepare_row(ab, rate, bias, t, decay, beta)
    return decay, beta


@pl.jit.extern(
    core_type="mixed",
    aic_source=Path(__file__).parent / "native/delta_dot.cpp",
    aiv_source=Path(__file__).parent / "native/delta_update.cpp",
    dual_aiv_dispatch=True,
    include_dirs=(Path(__file__).parent / "native",),
)
def solve_delta_block(
    stacked: pl.Tensor,
    mixed: pl.Tensor,
    decay: pl.Tensor,
    beta: pl.Tensor,
    gates: pl.Tensor,
    weight: pl.Tensor,
    state: pl.InOut[pl.Tensor],
    scratch: pl.InOut[pl.Tensor],
    out: pl.Out[pl.Tensor],
    base: pl.Scalar[pl.INDEX],
    valid: pl.Scalar[pl.INDEX],
) -> None: ...


@pl.jit.inline
def conv_pack(packed: pl.Tensor, taps: pl.Tensor, history: pl.Tensor, stacked: pl.Tensor, mixed: pl.Tensor):
    """Prepare a 64 to 128 token block for the FP32 delta solve."""
    length = pl.tensor.dim(packed, 0)
    for h in pl.spmd(80, name_hint="conv_prepare"):
        c = h * DIM
        w0 = pl.cast(taps[0:1, c : c + DIM], target_type=pl.FP32)
        w1 = pl.cast(taps[1:2, c : c + DIM], target_type=pl.FP32)
        w2 = pl.cast(taps[2:3, c : c + DIM], target_type=pl.FP32)
        w3 = pl.cast(taps[3:4, c : c + DIM], target_type=pl.FP32)
        # Each key head owns adjacent 128-row K and Q panels, including
        # zeros after the last token. The remaining 48 heads write V directly.
        for j in pl.range(4):
            t = j * 32
            if t < length:
                n = pl.min(32, length - t)
                window = pl.full([35, DIM], dtype=pl.BF16, value=0.0)
                if j == 0:
                    window = pl.assemble(window, history[1:4, c : c + DIM], [0, 0])
                    window = pl.assemble(window, packed[:32, c : c + DIM], [3, 0])
                else:
                    source = pl.slice(packed, [35, DIM], [t - 3, c], valid_shape=[n + 3, DIM])
                    window = pl.assemble(window, source, [0, 0])
                v = pl.cast(window, target_type=pl.FP32)
                a = pl.col_expand_mul(v[:32, :], w0)
                b = pl.col_expand_mul(v[1:33, :], w1)
                d = pl.col_expand_mul(v[2:34, :], w2)
                e = pl.col_expand_mul(v[3:35, :], w3)
                total = pl.add(pl.add(pl.add(a, b), d), e)
                conv = pl.cast(pl.cast(total, target_type=pl.BF16, mode="rint"), target_type=pl.FP32)
                value = pl.cast(
                    pl.div(conv, pl.add(pl.exp(pl.neg(conv)), 1.0)), target_type=pl.BF16, mode="rint"
                )
                if h < 32:
                    z = pl.cast(value, target_type=pl.FP32)
                    inv = pl.rsqrt(pl.add(pl.row_sum(pl.mul(z, z)), 1e-6), high_precision=True)
                    unit = pl.row_expand_mul(z, inv)
                    live = pl.set_validshape(unit, n, DIM)
                    norm = pl.set_validshape(pl.fillpad(live, pad_value=0), 32, DIM)
                    if h < KEY_HEADS:
                        idx = h * 256 + 128 + t
                        stacked[idx : idx + 32, :] = pl.mul(norm, 0.08838834764831845)
                    else:
                        idx = (h - KEY_HEADS) * 256 + t
                        stacked[idx : idx + 32, :] = norm
                else:
                    mixed[t : t + 32, c : c + DIM] = pl.set_validshape(value, n, DIM)
            elif h < 32:
                blank = h % KEY_HEADS * 256 + (1 - h // KEY_HEADS) * 128 + t
                stacked[blank : blank + 32, :] = pl.full([32, DIM], dtype=pl.FP32, value=0.0)
        history[:, c : c + DIM] = packed[length - 4 : length, c : c + DIM]
    return history, stacked, mixed


def build_gdn_sequence(blocked):
    """Select the FP32 block solve or the chronological update at compile time."""
    @pl.jit.inline
    def gdn_sequence(
        packed: pl.Tensor,
        ab: pl.Tensor,
        taps: pl.Tensor,
        rate: pl.Tensor,
        bias: pl.Tensor,
        norm_weight: pl.Tensor,
        history: pl.Tensor,
        state: pl.Tensor,
        dest: pl.Tensor,
        scratch: pl.Tensor,
    ):
        length = pl.tensor.dim(packed, 0)
        mixed = pl.create_tensor([length, 80, 128], dtype=pl.BF16)
        flat = pl.reshape(mixed, [length, 10240])
        decay, beta = prepare_sequence(ab, rate, bias, length)
        gate_flat = pl.reshape(packed, [length * 16384])
        if blocked and length >= 64 and length <= 128:
            stacked = pl.create_tensor([4096, 128], dtype=pl.FP32)
            history, stacked, flat_mix = conv_pack(packed, taps, history, stacked, flat)
            flat_dest = pl.reshape(dest, [length * 6144])
            # One workspace per value head holds the Gram, triangular solve and state products.
            with pl.spmd(24, name_hint="factored_gdn"):
                solve_delta_block(
                    stacked, flat_mix, decay, beta, gate_flat, norm_weight, state, scratch, flat_dest, 0, length
                )
        else:
            for part in pl.spmd(40, name_hint="causal_conv"):
                c = part * 256
                w0 = pl.cast(taps[0:1, c : c + 256], target_type=pl.FP32)
                w1 = pl.cast(taps[1:2, c : c + 256], target_type=pl.FP32)
                w2 = pl.cast(taps[2:3, c : c + 256], target_type=pl.FP32)
                w3 = pl.cast(taps[3:4, c : c + 256], target_type=pl.FP32)
                # Only the first three outputs depend on the incoming convolution history.
                for t in pl.range(pl.min(3, length)):
                    x0 = history[1:2, c : c + 256]
                    x1 = history[2:3, c : c + 256]
                    x2 = history[3:4, c : c + 256]
                    x3 = packed[t : t + 1, c : c + 256]
                    prefix_tap0 = pl.col_expand_mul(pl.cast(x0, target_type=pl.FP32), w0)
                    prefix_tap1 = pl.col_expand_mul(pl.cast(x1, target_type=pl.FP32), w1)
                    prefix_tap2 = pl.col_expand_mul(pl.cast(x2, target_type=pl.FP32), w2)
                    prefix_tap3 = pl.col_expand_mul(pl.cast(x3, target_type=pl.FP32), w3)
                    prefix_sum = pl.add(pl.add(pl.add(prefix_tap0, prefix_tap1), prefix_tap2), prefix_tap3)
                    prefix_value = pl.cast(
                        pl.cast(prefix_sum, target_type=pl.BF16, mode="rint"), target_type=pl.FP32
                    )
                    flat[t : t + 1, c : c + 256] = pl.cast(
                        pl.div(prefix_value, pl.add(pl.exp(pl.neg(prefix_value)), 1.0)),
                        target_type=pl.BF16,
                        mode="rint",
                    )
                    history[0:1, c : c + 256] = x0
                    history[1:2, c : c + 256] = x1
                    history[2:3, c : c + 256] = x2
                    history[3:4, c : c + 256] = x3
                if length >= 4:
                    for block in pl.range((length - 3) // 8):
                        t = 3 + block * 8
                        block_tap0 = pl.col_expand_mul(
                            pl.cast(packed[t - 3 : t + 5, c : c + 256], target_type=pl.FP32), w0
                        )
                        block_tap1 = pl.col_expand_mul(
                            pl.cast(packed[t - 2 : t + 6, c : c + 256], target_type=pl.FP32), w1
                        )
                        block_tap2 = pl.col_expand_mul(
                            pl.cast(packed[t - 1 : t + 7, c : c + 256], target_type=pl.FP32), w2
                        )
                        block_tap3 = pl.col_expand_mul(
                            pl.cast(packed[t : t + 8, c : c + 256], target_type=pl.FP32), w3
                        )
                        block_sum = pl.add(pl.add(pl.add(block_tap0, block_tap1), block_tap2), block_tap3)
                        block_value = pl.cast(
                            pl.cast(block_sum, target_type=pl.BF16, mode="rint"), target_type=pl.FP32
                        )
                        flat[t : t + 8, c : c + 256] = pl.cast(
                            pl.div(block_value, pl.add(pl.exp(pl.neg(block_value)), 1.0)),
                            target_type=pl.BF16,
                            mode="rint",
                        )
                    for t in pl.range(length - (length - 3) % 8, length):
                        tail_tap0 = pl.col_expand_mul(
                            pl.cast(packed[t - 3 : t - 2, c : c + 256], target_type=pl.FP32), w0
                        )
                        tail_tap1 = pl.col_expand_mul(
                            pl.cast(packed[t - 2 : t - 1, c : c + 256], target_type=pl.FP32), w1
                        )
                        tail_tap2 = pl.col_expand_mul(
                            pl.cast(packed[t - 1 : t, c : c + 256], target_type=pl.FP32), w2
                        )
                        tail_tap3 = pl.col_expand_mul(
                            pl.cast(packed[t : t + 1, c : c + 256], target_type=pl.FP32), w3
                        )
                        tail_sum = pl.add(pl.add(pl.add(tail_tap0, tail_tap1), tail_tap2), tail_tap3)
                        tail_value = pl.cast(
                            pl.cast(tail_sum, target_type=pl.BF16, mode="rint"), target_type=pl.FP32
                        )
                        flat[t : t + 1, c : c + 256] = pl.cast(
                            pl.div(tail_value, pl.add(pl.exp(pl.neg(tail_value)), 1.0)),
                            target_type=pl.BF16,
                            mode="rint",
                        )
                    history[:, c : c + 256] = packed[length - 4 : length, c : c + 256]

            with pl.spmd(48, name_hint="recurrent_gated_norm"):
                head_sequence(mixed, decay, beta, gate_flat, norm_weight, rate, state, dest, length, 0)
        return dest, history, state

    return gdn_sequence


gdn_sequence = build_gdn_sequence(True)
ordered_sequence = build_gdn_sequence(False)


def build_steps(independent):
    # For repeated owners, give each worker the same channel slice across
    # every token, so reads of convolution history follow the previous write.
    conv_tile = CONV_TILE if independent else 256
    parts = 10240 // conv_tile
    workers = 48 if independent else parts

    @pl.jit.inline
    def gdn_steps(
        packed: pl.Tensor,
        ab: pl.Tensor,
        taps: pl.Tensor,
        rate: pl.Tensor,
        bias: pl.Tensor,
        norm_weight: pl.Tensor,
        history: pl.Tensor,
        state: pl.Tensor,
        dest: pl.Tensor,
        owners: pl.Tensor,
    ):
        length = pl.tensor.dim(packed, 0)
        mixed = pl.create_tensor([length, 80, 128], dtype=pl.BF16)
        flat = pl.reshape(mixed, [length, 10240])
        decay = pl.create_tensor([length, HEADS], dtype=pl.FP32)
        beta = pl.create_tensor([length, HEADS], dtype=pl.FP32)
        # Both inputs to the recurrence are independent functions of the
        # projections. Prepare the row gates on the same vector workers.
        for worker in pl.spmd(workers, name_hint="causal_conv_steps"):
            for row in pl.range(worker, length, workers):
                decay, beta = prepare_row(ab, rate, bias, row, decay, beta)
            for task in pl.range(worker, length * parts, workers):
                t = task // parts
                owner = pl.cast(pl.read(owners, [t]), pl.INDEX)
                c = (task % parts) * conv_tile
                w0 = pl.cast(taps[0:1, c : c + conv_tile], target_type=pl.FP32)
                w1 = pl.cast(taps[1:2, c : c + conv_tile], target_type=pl.FP32)
                w2 = pl.cast(taps[2:3, c : c + conv_tile], target_type=pl.FP32)
                w3 = pl.cast(taps[3:4, c : c + conv_tile], target_type=pl.FP32)
                x0 = history[owner, 1:2, c : c + conv_tile]
                x1 = history[owner, 2:3, c : c + conv_tile]
                x2 = history[owner, 3:4, c : c + conv_tile]
                x3 = packed[t : t + 1, c : c + conv_tile]
                prefix_tap0 = pl.col_expand_mul(pl.cast(x0, target_type=pl.FP32), w0)
                prefix_tap1 = pl.col_expand_mul(pl.cast(x1, target_type=pl.FP32), w1)
                prefix_tap2 = pl.col_expand_mul(pl.cast(x2, target_type=pl.FP32), w2)
                prefix_tap3 = pl.col_expand_mul(pl.cast(x3, target_type=pl.FP32), w3)
                prefix_sum = pl.add(pl.add(pl.add(prefix_tap0, prefix_tap1), prefix_tap2), prefix_tap3)
                prefix_value = pl.cast(pl.cast(prefix_sum, target_type=pl.BF16, mode="rint"), target_type=pl.FP32)
                flat[t : t + 1, c : c + conv_tile] = pl.cast(
                    pl.div(prefix_value, pl.add(pl.exp(pl.neg(prefix_value)), 1.0)),
                    target_type=pl.BF16,
                    mode="rint",
                )
                history[owner, 0:1, c : c + conv_tile] = x0
                history[owner, 1:2, c : c + conv_tile] = x1
                history[owner, 2:3, c : c + conv_tile] = x2
                history[owner, 3:4, c : c + conv_tile] = x3
        gate_flat = pl.reshape(packed, [length * 16384])
        with pl.spmd(48, name_hint="recurrent_gated_norm_steps"):
            head_segments(mixed, decay, beta, gate_flat, norm_weight, owners, state, dest, length, 1)
        return dest, history, state

    return gdn_steps


gdn_steps = build_steps(True)
interleaved_steps = build_steps(False)
