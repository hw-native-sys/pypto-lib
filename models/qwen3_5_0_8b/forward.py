# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Compiled text forward over the 24 Qwen3.5-0.8B decoder layers."""
import pypto.language as pl

from models.qwen3_5_0_8b.attention import attention_rows, CAPACITY, input_projection, output_projection
from models.qwen3_5_0_8b.gdn_layer import gdn_sequence, in_projection, out_projection
from models.qwen3_5_0_8b.projection import HIDDEN, ROWS, mlp, normalize, projection

OWNER_RUN_STRIDE = ROWS + 1
VOCAB = 248320
TOKENS = pl.dynamic("input_tokens")
SLOTS = pl.dynamic("slots")
BLOCKS = pl.dynamic("blocks")
POOL = pl.dynamic("pool_tokens")
OUTPUTS = pl.dynamic("outputs")
LOGIT_COLUMNS = pl.dynamic("logit_columns")
head_projection = projection(HIDDEN, VOCAB)


@pl.jit.inline
def greedy(full: pl.Tensor, rows: pl.Tensor, sampled: pl.Out[pl.Tensor]):
    count = pl.tensor.dim(rows, 0)
    maxima = pl.create_tensor([count, VOCAB // 160], dtype=pl.FP32)
    winners = pl.create_tensor([count, VOCAB // 160], dtype=pl.INT32)
    for worker in pl.spmd(16, name_hint="greedy_segments"):
        for row in pl.range(count):
            src = pl.cast(pl.read(rows, [row]), pl.INDEX)
            for block in pl.range(worker, VOCAB // 1280, 16):
                col = block * 1280
                tile = pl.cast(full[src:src + 1, col:col + 1280], target_type=pl.FP32)
                groups = pl.reshape(tile, [8, 160])
                maxima[row:row + 1, block * 8:block * 8 + 8] = pl.reshape(pl.row_max(groups), [1, 8])
                winners[row:row + 1, block * 8:block * 8 + 8] = pl.reshape(pl.row_argmax(groups), [1, 8])
    for row in pl.spmd(count, name_hint="greedy_token"):
        segment_max = maxima[row:row + 1, :]
        ones = pl.full([8, VOCAB // 160], dtype=pl.FP32, value=1.0)
        all_max = pl.col_expand_mul(ones, segment_max)
        segment = pl.read(pl.row_argmax(all_max), [0, 0])
        local = pl.read(winners, [row, pl.cast(segment, pl.INDEX)])
        pl.write(sampled, [row, 0], segment * pl.cast(160, pl.INT32) + local)
    return sampled


@pl.jit
def forward(
    ids: pl.Tensor[[TOKENS], pl.INT32],
    positions: pl.Tensor[[TOKENS], pl.INT32],
    owners: pl.Tensor[[TOKENS], pl.INT32],
    device_owners: pl.Tensor[[TOKENS], pl.INT32],
    table: pl.Tensor[[SLOTS, BLOCKS], pl.INT32],
    page_size: pl.Scalar[pl.INDEX],
    emit: pl.Scalar[pl.INT32],
    shared_owner: pl.Scalar[pl.INT32],
    output_rows: pl.Tensor[[OUTPUTS], pl.INT32],
    embed: pl.Tensor[[VOCAB, HIDDEN], pl.BF16],
    pre: pl.Tensor[[24, HIDDEN], pl.FP32],
    post: pl.Tensor[[24, HIDDEN], pl.FP32],
    gate_up: pl.Tensor[[24, 7168, HIDDEN], pl.BF16],
    down: pl.Tensor[[24, HIDDEN, 3584], pl.BF16],
    lin_in: pl.Tensor[[18, 8224, HIDDEN], pl.BF16],
    taps: pl.Tensor[[18, 4, 6144], pl.BF16],
    rate: pl.Tensor[[18, 16], pl.FP32],
    bias: pl.Tensor[[18, 16], pl.FP32],
    gn: pl.Tensor[[18, 128], pl.BF16],
    lin_out: pl.Tensor[[18, HIDDEN, 2048], pl.BF16],
    qkv: pl.Tensor[[6, 5120, HIDDEN], pl.BF16],
    qn: pl.Tensor[[6, 256], pl.FP32],
    kn: pl.Tensor[[6, 256], pl.FP32],
    attn_out: pl.Tensor[[6, HIDDEN, 2048], pl.BF16],
    norm: pl.Tensor[[1, HIDDEN], pl.FP32],
    cos: pl.Tensor[[CAPACITY, 32], pl.BF16],
    sin: pl.Tensor[[CAPACITY, 32], pl.BF16],
    history: pl.InOut[pl.Tensor[[18, SLOTS, 4, 6144], pl.BF16]],
    state: pl.InOut[pl.Tensor[[18, SLOTS, 2048, 128], pl.FP32]],
    keys: pl.InOut[pl.Tensor[[6, 2, POOL, 256], pl.BF16]],
    values: pl.InOut[pl.Tensor[[6, 2, POOL, 256], pl.BF16]],
    logits: pl.Out[pl.Tensor[[OUTPUTS, LOGIT_COLUMNS], pl.BF16]],
    sampled: pl.Out[pl.Tensor[[OUTPUTS, 16], pl.INT32]],
):
    total = pl.tensor.dim(ids, 0)
    for base in pl.range(0, total, ROWS):
        tokens = pl.min(ROWS, total - base)
        hidden = pl.create_tensor([ROWS, HIDDEN], dtype=pl.BF16)
        for r in pl.spmd(ROWS, name_hint="embedding"):
            token = pl.cast(pl.read(ids, [base + pl.min(r, tokens - 1)]), pl.INDEX)
            hidden[r:r + 1, :] = embed[token:token + 1, :]
        for layer in pl.range(24):
            normed = pl.create_tensor([ROWS, HIDDEN], dtype=pl.BF16)
            normed = normalize(hidden, pre[layer:layer + 1, :], normed)
            mixed = pl.create_tensor([ROWS, HIDDEN], dtype=pl.BF16)
            lanes = pl.create_tensor([ROWS, 2048], dtype=pl.BF16)
            with pl.at(level=pl.Level.CORE_GROUP, name_hint="init_lanes"):
                lanes[:, :] = pl.full([ROWS, 2048], dtype=pl.BF16, value=0.0)
            group = layer // 4
            if layer % 4 < 3:
                j = group * 3 + layer % 4
                packed = pl.create_tensor([ROWS, 8224], dtype=pl.BF16)
                packed = in_projection(normed, lin_in[j], packed)
                if shared_owner != 0:
                    owner = pl.cast(pl.read(owners, [base]), pl.INDEX)
                    lane, hist, st = gdn_sequence(
                        packed[0:tokens, :], taps[j], rate[j:j + 1, :], bias[j:j + 1, :],
                        gn[j:j + 1, :], history[j, owner], state[j, owner], lanes[0:tokens, :],
                    )
                else:
                    for token_row in pl.range(tokens):
                        owner_run = pl.read(owners, [base + token_row])
                        run_length = pl.cast(owner_run % OWNER_RUN_STRIDE, pl.INDEX)
                        if run_length > 0:
                            owner = pl.cast(owner_run // OWNER_RUN_STRIDE, pl.INDEX)
                            stop = token_row + run_length
                            single, h_single, s_single = gdn_sequence(
                                packed[token_row:stop, :], taps[j], rate[j:j + 1, :], bias[j:j + 1, :],
                                gn[j:j + 1, :], history[j, owner], state[j, owner], lanes[token_row:stop, :],
                            )
                mixed = out_projection(lanes, lin_out[j], mixed)
            else:
                packed_attn = pl.create_tensor([ROWS, 5120], dtype=pl.BF16)
                packed_attn = input_projection(normed, qkv[group], packed_attn)
                lanes, kc, vc = attention_rows(
                    packed_attn, qn[group:group + 1, :], kn[group:group + 1, :], cos, sin,
                    positions[base:base + tokens], device_owners[base:base + tokens], table, page_size,
                    keys[group], values[group], lanes,
                )
                mixed = output_projection(lanes, attn_out[group], mixed)
            skip = pl.create_tensor([ROWS, HIDDEN], dtype=pl.BF16)
            for half in pl.spmd(2, name_hint="mixer_residual"):
                r = half * 8
                lhs = pl.cast(hidden[r:r + 8, :], target_type=pl.FP32)
                rhs = pl.cast(mixed[r:r + 8, :], target_type=pl.FP32)
                skip[r:r + 8, :] = pl.cast(pl.add(lhs, rhs), target_type=pl.BF16, mode="rint")
            next_hidden = pl.create_tensor([ROWS, HIDDEN], dtype=pl.BF16)
            hidden = mlp(skip, post[layer:layer + 1, :], gate_up[layer], down[layer], next_hidden)
        if emit != 0 and base + tokens == total:
            final = pl.create_tensor([ROWS, HIDDEN], dtype=pl.BF16)
            final = normalize(hidden, norm, final)
            full = pl.create_tensor([ROWS, VOCAB], dtype=pl.BF16)
            full = head_projection(final, embed, full)
            if emit == 2:
                sampled = greedy(full, output_rows, sampled)
            else:
                count = pl.tensor.dim(output_rows, 0)
                for panel in pl.spmd(16, name_hint="last_logits"):
                    for r in pl.range(count):
                        src = pl.cast(pl.read(output_rows, [r]), pl.INDEX)
                        for c in pl.range(panel * 64, VOCAB, 16 * 64):
                            logits[r:r + 1, c:c + 64] = full[src:src + 1, c:c + 64]
    return logits, sampled, history, state, keys, values

@pl.jit
def clear_owner(
    history: pl.InOut[pl.Tensor[[18, SLOTS, 4, 6144], pl.BF16]],
    state: pl.InOut[pl.Tensor[[18, SLOTS, 2048, 128], pl.FP32]],
    owner: pl.Scalar[pl.INDEX],
):
    for layer in pl.spmd(18, name_hint="clear_owner"):
        for chunk in pl.range(0, 6144, 256):
            history[layer, owner, :, chunk:chunk + 256] = pl.full([4, 256], dtype=pl.BF16, value=0.0)
        for r in pl.range(0, 2048, 32):
            state[layer, owner, r:r + 32, :] = pl.full([32, 128], dtype=pl.FP32, value=0.0)
    return history, state
