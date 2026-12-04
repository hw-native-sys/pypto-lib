# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Project accepted target taps and publish three independent BF16 drafter KV histories."""

import pypto.language as pl
from config import FLASH as M, DSPARK as S
from gemm import make_gemm_bf16_native
from qkv_proj_rope import kv_proj_rope
from rmsnorm import rms_norm_tiled


ROWS = pl.dynamic("DSPARK_CONTEXT_ROWS")


D = M.hidden_size


K = M.head_dim


ROPE = M.qk_rope_head_dim // 2


TAPS = S.tap_width


LAYERS = S.layers


CACHE_ROWS = S.context_pages * 128


main_projection = make_gemm_bf16_native(k_subtile=0, weight_k=TAPS, weight_n=D)


@pl.jit.inline
def publish_context(
    source: pl.Tensor,
    slots: pl.Tensor,
    cache: pl.Tensor,
    count: pl.Scalar[pl.INT32],
):
    workers = pl.max(1, pl.min(count, pl.system.available_aiv_count()))
    for worker in pl.spmd(workers, name_hint="dspark_publish_bf16_kv"):
        for row in pl.range(worker, count, workers):
            slot = pl.read(slots, [row])
            if slot >= 0:
                cache[slot:slot + 1, :] = source[row:row + 1, :]
    return cache


@pl.jit(auto_scope=False)
def context_stage(
    taps: pl.Tensor[[ROWS, TAPS], pl.BF16],
    main_proj: pl.Tensor[[TAPS, D], pl.BF16, pl.NZ],
    main_norm: pl.Tensor[[D], pl.BF16],
    wkv: pl.Tensor[[LAYERS, D, K], pl.BF16, pl.NZ],
    kv_norm_weight: pl.Tensor[[LAYERS * K], pl.BF16],
    rope_cos: pl.Tensor[[ROWS, ROPE], pl.FP32],
    rope_sin: pl.Tensor[[ROWS, ROPE], pl.FP32],
    slots: pl.Tensor[[ROWS], pl.INT64],
    count: pl.Tensor[[1], pl.INT32],
    cache: pl.InOut[pl.Tensor[[LAYERS, CACHE_ROWS, K], pl.BF16]],
):
    taps.bind_dynamic(0, ROWS)
    rows = pl.tensor.dim(taps, 0)
    active = pl.read(count, [0])
    projected = pl.create_tensor([rows, D], dtype=pl.FP32)
    main_projection(taps, main_proj, projected, active, TAPS, D, 128, 256, 24,
                     "dspark_context_projection", 0, 0, 16, 2, 0)
    rounded = pl.create_tensor([rows, D], dtype=pl.BF16)
    workers = pl.max(1, pl.min((active + 3) // 4, pl.system.available_aiv_count()))
    for worker in pl.spmd(workers, name_hint="dspark_projection_round"):
        for row in pl.range(worker * 4, active, workers * 4):
            values = pl.slice(projected, [4, D], [row, 0], valid_shape=[pl.min(4, active - row), D])
            rounded[row:row + 4, :] = pl.cast(values, pl.BF16, mode="rint")
    context = pl.create_tensor([rows, D], dtype=pl.BF16)
    norm_workers = pl.max(1, pl.min((active + 7) // 8, pl.system.available_aiv_count()))
    for worker in pl.spmd(norm_workers, name_hint="dspark_context_norm"):
        for tile in pl.range(worker, (active + 7) // 8, norm_workers):
            rms_norm_tiled(rounded, main_norm, context, tile, active, False, False)
    scales = pl.create_tensor([rows, 1], dtype=pl.FP32)
    weight_scale = pl.create_tensor([1, K], dtype=pl.FP32)
    for layer in pl.range(LAYERS):
        kv_projection = pl.create_tensor([rows, K], dtype=pl.BF16)
        kv = pl.create_tensor([rows, K], dtype=pl.BF16)
        gamma = kv_norm_weight[layer * K:(layer + 1) * K]
        kv_proj_rope(context, scales, wkv[layer], weight_scale, gamma,
                     rope_cos, rope_sin, kv_projection, kv, active)
        publish_context(kv, slots, cache[layer], active)
    return cache


@pl.jit.host
def l3_context(
    taps: pl.Tensor[[16, ROWS, TAPS], pl.BF16],
    main_proj: pl.Tensor[[16, 1, TAPS, D], pl.BF16, pl.NZ],
    main_norm: pl.Tensor[[16, D], pl.BF16],
    wkv: pl.Tensor[[16, LAYERS, D, K], pl.BF16, pl.NZ],
    kv_norm_weight: pl.Tensor[[16, LAYERS * K], pl.BF16],
    rope_cos: pl.Tensor[[16, ROWS, ROPE], pl.FP32],
    rope_sin: pl.Tensor[[16, ROWS, ROPE], pl.FP32],
    slots: pl.Tensor[[16, ROWS], pl.INT64],
    count: pl.Tensor[[1], pl.INT32],
    cache: pl.InOut[pl.Tensor[[16, LAYERS, CACHE_ROWS, K], pl.BF16]],
    owner: pl.Scalar[pl.INT32] = 0,
):
    for rank in pl.range(owner, owner + 4):
        context_stage(taps[rank], main_proj[rank, 0], main_norm[rank], wkv[rank],
                      kv_norm_weight[rank], rope_cos[rank], rope_sin[rank], slots[rank],
                      count, cache[rank], device=rank)
    return cache


def golden_context(taps, main_proj, main_norm, wkv, kv_norm, rope_cos, rope_sin):
    import torch
    from qkv_proj_rope import golden_rope_tail
    from rmsnorm import golden_rms_norm

    projected = (taps.float() @ main_proj.float().t()).bfloat16()
    context = golden_rms_norm(projected, main_norm, M.rms_norm_eps)
    outputs = []
    for layer in range(LAYERS):
        raw = (context.float() @ wkv[layer].float().t()).bfloat16()
        normalized = golden_rms_norm(raw, kv_norm[layer], M.rms_norm_eps)
        outputs.append(golden_rope_tail(normalized, rope_cos, rope_sin))
    return torch.stack(outputs)
























