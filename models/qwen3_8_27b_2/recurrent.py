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
from pypto.runtime import pto_isa_include_dir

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
    include_dirs=(pto_isa_include_dir(),),
)
def head_sequence(
    mixed: pl.Tensor,
    decay: pl.Tensor,
    beta: pl.Tensor,
    out: pl.Out[pl.Tensor],
    state: pl.InOut[pl.Tensor],
    flat: pl.Tensor,
    norm: pl.Tensor,
    unused: pl.Tensor,
    length: pl.Scalar[pl.INDEX],
    mode: pl.Scalar[pl.INDEX],
) -> pl.Tensor: ...


@pl.jit.extern(
    core_type="aiv",
    aiv_source=Path(__file__).parent / "native/recurrent.cpp",
    include_dirs=(pto_isa_include_dir(),),
)
def head_segments(
    mixed: pl.Tensor,
    decay: pl.Tensor,
    beta: pl.Tensor,
    out: pl.Out[pl.Tensor],
    state: pl.InOut[pl.Tensor],
    flat: pl.Tensor,
    norm: pl.Tensor,
    owners: pl.Tensor,
    length: pl.Scalar[pl.INDEX],
    mode: pl.Scalar[pl.INDEX],
) -> pl.Tensor: ...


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
    include_dirs=(pto_isa_include_dir(), Path(__file__).parent / "native"),
)
def solve_delta_block(
    stacked: pl.Tensor,
    mixed: pl.Tensor,
    decay: pl.Tensor,
    beta: pl.Tensor,
    out: pl.Out[pl.Tensor],
    state: pl.InOut[pl.Tensor],
    scratch: pl.InOut[pl.Tensor],
    base: pl.Scalar[pl.INDEX],
    valid: pl.Scalar[pl.INDEX],
    gates: pl.Tensor,
    weight: pl.Tensor,
) -> pl.Tensor: ...


@pl.jit.extern(
    core_type="aiv",
    aiv_source=Path(__file__).parent / "native/conv_prepare.cpp",
    include_dirs=(pto_isa_include_dir(),),
)
def conv_pack(
    packed: pl.Tensor,
    taps: pl.Tensor,
    history: pl.InOut[pl.Tensor],
    stacked: pl.Out[pl.Tensor],
    mixed: pl.InOut[pl.Tensor],
    length: pl.Scalar[pl.INDEX],
) -> pl.Tensor: ...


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
            flat_mix = pl.reshape(mixed, [length * 10240])
            flat_dest = pl.reshape(dest, [length * 6144])
            with pl.spmd(80, name_hint="conv_prepare"):
                stacked = conv_pack(gate_flat, taps, history, stacked, flat_mix, length)
            # One workspace per value head holds the Gram, triangular solve and state products.
            with pl.spmd(24, name_hint="factored_gdn"):
                flat_dest = solve_delta_block(
                    stacked, flat_mix, decay, beta, flat_dest, state, scratch, 0, length, gate_flat, norm_weight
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
                dest = head_sequence(mixed, decay, beta, dest, state, gate_flat, norm_weight, rate, length, 0)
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
            dest = head_segments(mixed, decay, beta, dest, state, gate_flat, norm_weight, owners, length, 1)
        return dest, history, state

    return gdn_steps


gdn_steps = build_steps(True)
interleaved_steps = build_steps(False)
