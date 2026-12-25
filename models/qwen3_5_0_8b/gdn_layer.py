# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Qwen3.5 recurrent mixer for packed tokens with device-selected cache owners."""
import pypto.language as pl

from models.qwen3_5_0_8b.gated_delta import recurrent
from models.qwen3_5_0_8b.projection import HIDDEN, projection

# model config
CHANNELS = 6144
GDN_WIDTH = 2048
PACKED = 8256  # 8192 QKV/Z channels, 32 B/A channels and 32 padding columns.

in_projection = projection(HIDDEN, PACKED)
out_projection = projection(GDN_WIDTH, HIDDEN)


@pl.jit.inline
def gdn_sequence(
    packed: pl.Tensor,
    taps: pl.Tensor,
    rate: pl.Tensor,
    bias: pl.Tensor,
    norm_weight: pl.Tensor,
    owner_ids: pl.Tensor,
    history: pl.Tensor,
    state: pl.Tensor,
    dest: pl.Tensor,
):
    length = pl.tensor.dim(packed, 0)
    mixed = pl.create_tensor([length, 48, 128], dtype=pl.BF16)
    for row in pl.spmd(48, name_hint="causal_conv"):
        c = row * 128
        tap0 = pl.cast(taps[0:1, c:c + 128], target_type=pl.FP32)
        tap1 = pl.cast(taps[1:2, c:c + 128], target_type=pl.FP32)
        tap2 = pl.cast(taps[2:3, c:c + 128], target_type=pl.FP32)
        tap3 = pl.cast(taps[3:4, c:c + 128], target_type=pl.FP32)
        for t in pl.range(length):
            owner = pl.cast(pl.read(owner_ids, [t]), pl.INDEX)
            current = packed[t:t + 1, c:c + 128]
            prev0 = history[owner, 1:2, c:c + 128]
            prev1 = history[owner, 2:3, c:c + 128]
            prev2 = history[owner, 3:4, c:c + 128]
            term0 = pl.mul(pl.cast(prev0, target_type=pl.FP32), tap0)
            term1 = pl.mul(pl.cast(prev1, target_type=pl.FP32), tap1)
            term2 = pl.mul(pl.cast(prev2, target_type=pl.FP32), tap2)
            term3 = pl.mul(pl.cast(current, target_type=pl.FP32), tap3)
            val = pl.add(pl.add(pl.add(term0, term1), term2), term3)
            history[owner, 0:1, c:c + 128] = prev0
            history[owner, 1:2, c:c + 128] = prev1
            history[owner, 2:3, c:c + 128] = prev2
            rounded = pl.cast(val, target_type=pl.BF16, mode="rint")
            f = pl.cast(rounded, target_type=pl.FP32)
            activated = pl.div(f, pl.add(pl.exp(pl.neg(f)), 1.0))
            mixed[t, row:row + 1, :] = pl.cast(activated, target_type=pl.BF16, mode="rint")
            history[owner, 3:4, c:c + 128] = current

    q = pl.create_tensor([length, 16, 128], dtype=pl.FP32)
    k = pl.create_tensor([length, 16, 128], dtype=pl.FP32)
    v = pl.create_tensor([length, 16, 128], dtype=pl.BF16)
    for t in pl.spmd(length, name_hint="qk_normalize"):
        vectors = pl.cast(mixed[t, 0:32, :], target_type=pl.FP32)
        inv = pl.rsqrt(pl.add(pl.row_sum(pl.mul(vectors, vectors)), 1e-6), high_precision=True)
        qk_unit = pl.row_expand_mul(vectors, inv)
        q[t, :, :] = qk_unit[0:16, :]
        k[t, :, :] = qk_unit[16:32, :]
        v[t, :, :] = mixed[t, 32:48, :]

    beta = pl.create_tensor([length, 16], dtype=pl.FP32)
    decay = pl.create_tensor([length, 16], dtype=pl.FP32)
    for t in pl.spmd(length, name_hint="delta_controls"):
        b = pl.cast(packed[t:t + 1, 8192:8208], target_type=pl.FP32)
        a = pl.cast(packed[t:t + 1, 8208:8224], target_type=pl.FP32)
        beta_bf = pl.cast(pl.recip(pl.add(pl.exp(pl.neg(b)), 1.0)), target_type=pl.BF16, mode="rint")
        beta[t:t + 1, :] = pl.cast(beta_bf, target_type=pl.FP32)
        shifted = pl.add(a, bias[:, :])
        softplus = pl.maximum(pl.log(pl.add(pl.exp(pl.minimum(shifted, 20.0)), 1.0)), shifted)
        decay[t:t + 1, :] = pl.exp(pl.mul(softplus, rate[:, :]))

    core = pl.create_tensor([length, 16, 128], dtype=pl.FP32)
    state, core = recurrent(q, k, v, decay, beta, state, owner_ids, core)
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
        z = pl.cast(pl.reshape(packed[t:t + 1, CHANNELS:8192], [16, 128]), target_type=pl.FP32)
        y = pl.mul(pl.cast(weighted, target_type=pl.FP32), pl.div(z, pl.add(pl.exp(pl.neg(z)), 1.0)))
        yrow = pl.reshape(pl.cast(y, target_type=pl.BF16, mode="rint"), [1, GDN_WIDTH])
        dest[t:t + 1, :] = yrow
    return dest, history, state
