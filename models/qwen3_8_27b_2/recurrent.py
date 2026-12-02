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

@pl.jit.extern(core_type="aiv", aiv_source=Path(__file__).parent / "native/recurrent.cpp",
               include_dirs=(pto_isa_include_dir(),))
def head_sequence(q: pl.Tensor, k: pl.Tensor, v: pl.Tensor, decay: pl.Tensor, beta: pl.Tensor,
                  out: pl.Out[pl.Tensor], state: pl.InOut[pl.Tensor],
                  unused: pl.Tensor, length: pl.Scalar[pl.INDEX], mode: pl.Scalar[pl.INDEX]) -> pl.Tensor: ...

@pl.jit.inline
def recurrent(q: pl.Tensor, k: pl.Tensor, v: pl.Tensor, decay: pl.Tensor, beta: pl.Tensor,
              state: pl.Tensor, out: pl.Tensor):
    length = pl.tensor.dim(q, 0)
    with pl.spmd(HEADS, name_hint="gated_delta"):
        out = head_sequence(q, k, v, decay, beta, out, state, q, length, 0)
    return state, out

@pl.jit.extern(core_type="aiv", aiv_source=Path(__file__).parent / "native/recurrent.cpp",
               include_dirs=(pto_isa_include_dir(),))
def head_segments(q: pl.Tensor, k: pl.Tensor, v: pl.Tensor, decay: pl.Tensor, beta: pl.Tensor,
                  out: pl.Out[pl.Tensor], state: pl.InOut[pl.Tensor], spans: pl.Tensor,
                  count: pl.Scalar[pl.INDEX], mode: pl.Scalar[pl.INDEX]) -> pl.Tensor: ...


def build_delta_stages():
    @pl.jit.inline
    def prepare_delta(mixed: pl.Tensor, ab: pl.Tensor, rate: pl.Tensor, bias: pl.Tensor, length: pl.Scalar[pl.INDEX]):
        q = pl.create_tensor([length, 16, 128], dtype=pl.FP32)
        k = pl.create_tensor([length, 16, 128], dtype=pl.FP32)
        v = pl.create_tensor([length, HEADS, 128], dtype=pl.BF16)
        beta = pl.create_tensor([length, HEADS], dtype=pl.FP32)
        decay = pl.create_tensor([length, HEADS], dtype=pl.FP32)
        for worker in pl.spmd(pl.min(length, 48), name_hint="prepare_delta"):
            for t in pl.range(worker, length, 48):
                vectors = pl.cast(mixed[t, 0:32, :], target_type=pl.FP32)
                inv = pl.rsqrt(pl.add(pl.row_sum(pl.mul(vectors, vectors)), 1e-6), high_precision=True)
                qk_unit = pl.row_expand_mul(vectors, inv)
                q[t, :, :] = qk_unit[0:16, :]
                k[t, :, :] = qk_unit[16:32, :]
                v[t, :, :] = mixed[t, 32:80, :]

                b = pl.cast(ab[t:t + 1, 0:HEADS], target_type=pl.FP32)
                a = pl.cast(ab[t:t + 1, HEADS:2 * HEADS], target_type=pl.FP32)
                beta_bf = pl.cast(pl.recip(pl.add(pl.exp(pl.neg(b)), 1.0)), target_type=pl.BF16, mode="rint")
                beta[t:t + 1, :] = pl.cast(beta_bf, target_type=pl.FP32)
                shifted = pl.add(a, bias[:, :])
                softplus = pl.maximum(pl.log(pl.add(pl.exp(pl.minimum(shifted, 20.0)), 1.0)), shifted)
                decay[t:t + 1, :] = pl.exp(pl.mul(softplus, rate[:, :]))

        return q, k, v, decay, beta


    @pl.jit.inline
    def gate_output(core: pl.Tensor, packed: pl.Tensor, norm_weight: pl.Tensor, dest: pl.Tensor):
        length = pl.tensor.dim(core, 0)
        for worker in pl.spmd(pl.min(length, 48), name_hint="gated_rms"):
            for t in pl.range(worker, length, 48):
                core_flat = core[t, :, :]
                core_bf = pl.cast(core_flat[:, :], target_type=pl.BF16, mode="rint")
                fcore = pl.cast(core_bf, target_type=pl.FP32)
                ms = pl.mul(pl.row_sum(pl.mul(fcore, fcore)), 1.0 / 128)
                inv_rms = pl.rsqrt(pl.add(ms, 1e-6), high_precision=True)
                unit = pl.cast(pl.row_expand_mul(fcore, inv_rms), target_type=pl.BF16, mode="rint")
                unit_f = pl.cast(unit, target_type=pl.FP32)
                weight_f = pl.cast(norm_weight[:, :], target_type=pl.FP32)
                weighted = pl.cast(pl.col_expand_mul(unit_f, weight_f), target_type=pl.BF16, mode="rint")
                z = pl.cast(pl.reshape(packed[t:t + 1, 10240:16384], [HEADS, 128]), target_type=pl.FP32)
                y = pl.mul(pl.cast(weighted, target_type=pl.FP32), pl.div(z, pl.add(pl.exp(pl.neg(z)), 1.0)))
                yrow = pl.reshape(pl.cast(y, target_type=pl.BF16, mode="rint"), [1, HEADS * DIM])
                dest[t:t + 1, :] = yrow
        return dest

    return prepare_delta, gate_output


prepare_sequence, gate_sequence = build_delta_stages()
prepare_steps, gate_steps = build_delta_stages()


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
):
    length = pl.tensor.dim(packed, 0)
    mixed = pl.create_tensor([length, 80, 128], dtype=pl.BF16)
    flat = pl.reshape(mixed, [length, 10240])
    for part in pl.spmd(40, name_hint="causal_conv"):
        c = part * 256
        w0 = pl.cast(taps[0:1, c:c + 256], target_type=pl.FP32)
        w1 = pl.cast(taps[1:2, c:c + 256], target_type=pl.FP32)
        w2 = pl.cast(taps[2:3, c:c + 256], target_type=pl.FP32)
        w3 = pl.cast(taps[3:4, c:c + 256], target_type=pl.FP32)
        # Only the first three outputs depend on the incoming convolution history.
        for t in pl.range(pl.min(3, length)):
            x0 = history[1:2, c:c + 256]
            x1 = history[2:3, c:c + 256]
            x2 = history[3:4, c:c + 256]
            x3 = packed[t:t + 1, c:c + 256]
            prefix_tap0 = pl.col_expand_mul(pl.cast(x0, target_type=pl.FP32), w0)
            prefix_tap1 = pl.col_expand_mul(pl.cast(x1, target_type=pl.FP32), w1)
            prefix_tap2 = pl.col_expand_mul(pl.cast(x2, target_type=pl.FP32), w2)
            prefix_tap3 = pl.col_expand_mul(pl.cast(x3, target_type=pl.FP32), w3)
            prefix_sum = pl.add(pl.add(pl.add(prefix_tap0, prefix_tap1), prefix_tap2), prefix_tap3)
            prefix_value = pl.cast(pl.cast(prefix_sum, target_type=pl.BF16, mode="rint"), target_type=pl.FP32)
            flat[t:t + 1, c:c + 256] = pl.cast(pl.div(prefix_value, pl.add(pl.exp(pl.neg(prefix_value)), 1.0)), target_type=pl.BF16, mode="rint")
            history[0:1, c:c + 256] = x0
            history[1:2, c:c + 256] = x1
            history[2:3, c:c + 256] = x2
            history[3:4, c:c + 256] = x3
        if length >= 4:
            for block in pl.range((length - 3) // 8):
                t = 3 + block * 8
                block_tap0 = pl.col_expand_mul(pl.cast(packed[t - 3:t + 5, c:c + 256], target_type=pl.FP32), w0)
                block_tap1 = pl.col_expand_mul(pl.cast(packed[t - 2:t + 6, c:c + 256], target_type=pl.FP32), w1)
                block_tap2 = pl.col_expand_mul(pl.cast(packed[t - 1:t + 7, c:c + 256], target_type=pl.FP32), w2)
                block_tap3 = pl.col_expand_mul(pl.cast(packed[t:t + 8, c:c + 256], target_type=pl.FP32), w3)
                block_sum = pl.add(pl.add(pl.add(block_tap0, block_tap1), block_tap2), block_tap3)
                block_value = pl.cast(pl.cast(block_sum, target_type=pl.BF16, mode="rint"), target_type=pl.FP32)
                flat[t:t + 8, c:c + 256] = pl.cast(pl.div(block_value, pl.add(pl.exp(pl.neg(block_value)), 1.0)), target_type=pl.BF16, mode="rint")
            for t in pl.range(length - (length - 3) % 8, length):
                tail_tap0 = pl.col_expand_mul(pl.cast(packed[t - 3:t - 2, c:c + 256], target_type=pl.FP32), w0)
                tail_tap1 = pl.col_expand_mul(pl.cast(packed[t - 2:t - 1, c:c + 256], target_type=pl.FP32), w1)
                tail_tap2 = pl.col_expand_mul(pl.cast(packed[t - 1:t, c:c + 256], target_type=pl.FP32), w2)
                tail_tap3 = pl.col_expand_mul(pl.cast(packed[t:t + 1, c:c + 256], target_type=pl.FP32), w3)
                tail_sum = pl.add(pl.add(pl.add(tail_tap0, tail_tap1), tail_tap2), tail_tap3)
                tail_value = pl.cast(pl.cast(tail_sum, target_type=pl.BF16, mode="rint"), target_type=pl.FP32)
                flat[t:t + 1, c:c + 256] = pl.cast(pl.div(tail_value, pl.add(pl.exp(pl.neg(tail_value)), 1.0)), target_type=pl.BF16, mode="rint")
            history[:, c:c + 256] = packed[length - 4:length, c:c + 256]

    q, k, v, decay, beta = prepare_sequence(mixed, ab, rate, bias, length)
    core = pl.create_tensor([length, HEADS, 128], dtype=pl.FP32)
    state, core = recurrent(q, k, v, decay, beta, state, core)
    dest = gate_sequence(core, packed, norm_weight, dest)
    return dest, history, state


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
    for worker in pl.spmd(48, name_hint="causal_conv_steps"):
        for task in pl.range(worker, length * 40, 48):
            t = task // 40
            owner = pl.cast(pl.read(owners, [t]), pl.INDEX)
            c = (task % 40) * 256
            w0 = pl.cast(taps[0:1, c:c + 256], target_type=pl.FP32)
            w1 = pl.cast(taps[1:2, c:c + 256], target_type=pl.FP32)
            w2 = pl.cast(taps[2:3, c:c + 256], target_type=pl.FP32)
            w3 = pl.cast(taps[3:4, c:c + 256], target_type=pl.FP32)
            x0 = history[owner, 1:2, c:c + 256]
            x1 = history[owner, 2:3, c:c + 256]
            x2 = history[owner, 3:4, c:c + 256]
            x3 = packed[t:t + 1, c:c + 256]
            prefix_tap0 = pl.col_expand_mul(pl.cast(x0, target_type=pl.FP32), w0)
            prefix_tap1 = pl.col_expand_mul(pl.cast(x1, target_type=pl.FP32), w1)
            prefix_tap2 = pl.col_expand_mul(pl.cast(x2, target_type=pl.FP32), w2)
            prefix_tap3 = pl.col_expand_mul(pl.cast(x3, target_type=pl.FP32), w3)
            prefix_sum = pl.add(pl.add(pl.add(prefix_tap0, prefix_tap1), prefix_tap2), prefix_tap3)
            prefix_value = pl.cast(pl.cast(prefix_sum, target_type=pl.BF16, mode="rint"), target_type=pl.FP32)
            flat[t:t + 1, c:c + 256] = pl.cast(pl.div(prefix_value, pl.add(pl.exp(pl.neg(prefix_value)), 1.0)), target_type=pl.BF16, mode="rint")
            history[owner, 0:1, c:c + 256] = x0
            history[owner, 1:2, c:c + 256] = x1
            history[owner, 2:3, c:c + 256] = x2
            history[owner, 3:4, c:c + 256] = x3
    q, k, v, decay, beta = prepare_steps(mixed, ab, rate, bias, length)
    core = pl.create_tensor([length, HEADS, 128], dtype=pl.FP32)
    with pl.spmd(48, name_hint="gated_delta_steps"):
        core = head_segments(q, k, v, decay, beta, core, state, owners, length, 1)
    dest = gate_steps(core, packed, norm_weight, dest)
    return dest, history, state
