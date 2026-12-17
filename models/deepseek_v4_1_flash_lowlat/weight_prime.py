# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Prime the packed Q-A and KV weight prefixes for the next attention layer."""

import pypto.language as pl

from .config import D, FLASH, MX_GROUP, WEIGHT_BANK_SIZE

Q_LORA = FLASH.q_lora_rank
HEAD_DIM = FLASH.head_dim
N_LAYERS = FLASH.num_hidden_layers
ENGRAM_LAYERS = FLASH.engram_layer_ids

QKV_PRIME_N_TILE = 32
QKV_PRIME_PREFIX_K = 1280
QKV_PRIME_WORKERS = 12


@pl.jit.inline(auto_scope=False)
def _prime_mxfp8_prefix(
    weight: pl.Tensor, scale: pl.Tensor, panel: pl.Scalar[pl.INDEX], width: pl.constexpr,
):
    """Read one packed weight prefix and its scale stripes into L2."""
    weight_rows = D // 16
    scale_rows = D // 64
    packed_weight = pl.tensor.view(weight, [width // QKV_PRIME_N_TILE * weight_rows, 512], layout=pl.ND)
    packed_scale = pl.tensor.view(scale, [width // 16 * scale_rows, 32], layout=pl.ND)
    _weight = pl.load(
        packed_weight, [panel * weight_rows, 0], [QKV_PRIME_PREFIX_K // 16, 512],
        target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NORMAL_LAST_VICTIM, prefetch=True,
    )
    for half in pl.unroll(2):
        offset = (2 * panel + half) * scale_rows
        _scale = pl.load(
            packed_scale, [offset, 0], [32, 32], valid_shape=[QKV_PRIME_PREFIX_K // 64, 32],
            target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NORMAL_LAST_VICTIM, prefetch=True,
        )
    pl.system.barrier(pipe=pl.PipeType.MTE2)


@pl.jit.inline(auto_scope=False)
def prime_next_qkv_prefix(
    partial_ready: pl.Scalar[pl.TASK_ID], next_layer: pl.Scalar[pl.INDEX],
    qa: pl.Tensor, qa_scale: pl.Tensor, kv: pl.Tensor, kv_scale: pl.Tensor,
):
    """Launch read-only Cube tasks alongside the current layer's H1 mesh."""
    if next_layer < N_LAYERS and next_layer != ENGRAM_LAYERS[0] and next_layer != ENGRAM_LAYERS[1]:
        bank = next_layer % WEIGHT_BANK_SIZE
        next_qa = qa[bank]
        next_kv = kv[bank]
        scale_row = bank * (D // MX_GROUP)
        next_qa_scale = pl.slice(qa_scale, [D // MX_GROUP, Q_LORA], [scale_row, 0])
        next_kv_scale = pl.slice(kv_scale, [D // MX_GROUP, HEAD_DIM], [scale_row, 0])
        panels = (Q_LORA + HEAD_DIM) // QKV_PRIME_N_TILE
        workers = pl.min(pl.system.available_cluster_count(), QKV_PRIME_WORKERS)
        with pl.spmd(workers, name_hint="prime_qkv_prefix", allow_early_resolve=True, deps=[partial_ready]):
            for panel in pl.range(pl.tile.get_block_idx(), panels, pl.tile.get_block_num()):
                if panel < Q_LORA // QKV_PRIME_N_TILE:
                    _prime_mxfp8_prefix(next_qa, next_qa_scale, panel, Q_LORA)
                else:
                    kv_panel = panel - Q_LORA // QKV_PRIME_N_TILE
                    _prime_mxfp8_prefix(next_kv, next_kv_scale, kv_panel, HEAD_DIM)
