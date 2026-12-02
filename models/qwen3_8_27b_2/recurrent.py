# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Qwen3.8-27B grouped-key FP32 recurrent attention over a sequence of normalized Q/K vectors."""
import pypto.language as pl

# Dynamic shape variables.
TOKENS = pl.dynamic("tokens")

# model config
HEADS = 48
KEY_HEADS = 16
DIM = 128

# tiling
VALUE_TILE = 64


@pl.jit.inline
def recurrent(
    q: pl.Tensor[[TOKENS, KEY_HEADS, DIM], pl.FP32],
    k: pl.Tensor[[TOKENS, KEY_HEADS, DIM], pl.FP32],
    v: pl.Tensor[[TOKENS, HEADS, DIM], pl.BF16],
    decay: pl.Tensor[[TOKENS, HEADS], pl.FP32],
    beta: pl.Tensor[[TOKENS, HEADS], pl.FP32],
    state: pl.Tensor[[HEADS * DIM, DIM], pl.FP32],
    out: pl.Tensor[[TOKENS, HEADS, DIM], pl.FP32],
):
    tokens = pl.tensor.dim(q, 0)
    queries = pl.reshape(q, [tokens * KEY_HEADS, DIM])
    keys = pl.reshape(k, [tokens * KEY_HEADS, DIM])
    values = pl.reshape(v, [tokens * HEADS, DIM])
    result = pl.reshape(out, [tokens * HEADS, DIM])
    for worker in pl.spmd(HEADS * (DIM // VALUE_TILE), name_hint="gated_delta"):
        head = worker // (DIM // VALUE_TILE)
        r = head * DIM
        col = (worker % (DIM // VALUE_TILE)) * VALUE_TILE
        seed = state[r:r + DIM, col:col + VALUE_TILE]
        for t, (carry,) in pl.range(tokens, init_values=(seed,)):
            row = t * HEADS + head
            qk_row = t * KEY_HEADS + head // (HEADS // KEY_HEADS)
            key = pl.reshape(keys[qk_row:qk_row + 1, :], [DIM, 1])
            query = pl.mul(queries[qk_row:qk_row + 1, :], DIM ** -0.5)
            query_col = pl.reshape(query, [DIM, 1])
            value = pl.cast(values[row:row + 1, col:col + VALUE_TILE], target_type=pl.FP32)
            decayed = pl.mul(carry, pl.read(decay, [t, head]))
            prediction = pl.col_sum(pl.row_expand_mul(decayed, key))
            rate = pl.read(beta, [t, head])
            delta = pl.mul(pl.sub(value, prediction), rate)
            ones = pl.full([DIM, VALUE_TILE], dtype=pl.FP32, value=1.0)
            update = pl.row_expand_mul(pl.col_expand_mul(ones, delta), key)
            next_state = pl.add(decayed, update)
            result[row:row + 1, col:col + VALUE_TILE] = pl.col_sum(pl.row_expand_mul(next_state, query_col))
            final, = pl.yield_(next_state)
        state[r:r + DIM, col:col + VALUE_TILE] = final
    return state, out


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
    for head in pl.spmd(16, name_hint="causal_conv"):
        for group in pl.range(5):
            row = group * 16 + head
            c = row * 128
            for t in pl.range(length):
                current = packed[t:t + 1, c:c + 128]
                acc = pl.full([1, 128], dtype=pl.FP32, value=0.0)
                for j in pl.unroll(3):
                    tap = pl.cast(taps[j:j + 1, c:c + 128], target_type=pl.FP32)
                    old = history[j + 1:j + 2, c:c + 128]
                    acc = pl.add(acc, pl.mul(pl.cast(old, target_type=pl.FP32), tap))
                    history[j:j + 1, c:c + 128] = old
                last = pl.cast(taps[3:4, c:c + 128], target_type=pl.FP32)
                val = pl.add(acc, pl.mul(pl.cast(current, target_type=pl.FP32), last))
                rounded = pl.cast(val, target_type=pl.BF16, mode="rint")
                f = pl.cast(rounded, target_type=pl.FP32)
                activated = pl.div(f, pl.add(pl.exp(pl.neg(f)), 1.0))
                mixed[t, row:row + 1, :] = pl.cast(activated, target_type=pl.BF16, mode="rint")
                history[3:4, c:c + 128] = current

    q = pl.create_tensor([length, 16, 128], dtype=pl.FP32)
    k = pl.create_tensor([length, 16, 128], dtype=pl.FP32)
    v = pl.create_tensor([length, HEADS, 128], dtype=pl.BF16)
    for t in pl.spmd(length, name_hint="qk_normalize"):
        vectors = pl.cast(mixed[t, 0:32, :], target_type=pl.FP32)
        inv = pl.rsqrt(pl.add(pl.row_sum(pl.mul(vectors, vectors)), 1e-6), high_precision=True)
        qk_unit = pl.row_expand_mul(vectors, inv)
        q[t, :, :] = qk_unit[0:16, :]
        k[t, :, :] = qk_unit[16:32, :]
        v[t, :, :] = mixed[t, 32:80, :]

    beta = pl.create_tensor([length, HEADS], dtype=pl.FP32)
    decay = pl.create_tensor([length, HEADS], dtype=pl.FP32)
    for t in pl.spmd(length, name_hint="delta_controls"):
        b = pl.cast(ab[t:t + 1, 0:HEADS], target_type=pl.FP32)
        a = pl.cast(ab[t:t + 1, HEADS:2 * HEADS], target_type=pl.FP32)
        beta_bf = pl.cast(pl.recip(pl.add(pl.exp(pl.neg(b)), 1.0)), target_type=pl.BF16, mode="rint")
        beta[t:t + 1, :] = pl.cast(beta_bf, target_type=pl.FP32)
        shifted = pl.add(a, bias[:, :])
        softplus = pl.maximum(pl.log(pl.add(pl.exp(pl.minimum(shifted, 20.0)), 1.0)), shifted)
        decay[t:t + 1, :] = pl.exp(pl.mul(softplus, rate[:, :]))

    core = pl.create_tensor([length, HEADS, 128], dtype=pl.FP32)
    state, core = recurrent(q, k, v, decay, beta, state, core)
    for t in pl.spmd(length, name_hint="gated_rms"):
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
    return dest, history, state
