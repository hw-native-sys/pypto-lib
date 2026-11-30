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

from models.qwen3_5_0_8b.attention import attention_rows, input_projection, output_projection
from models.qwen3_5_0_8b.gdn_layer import gdn_sequence, in_projection, out_projection
from models.qwen3_5_0_8b.projection import HIDDEN, RMS_TILE, ROW_TILE, mlp, normalize, projection

# Dynamic shape variables.
CAPACITY = pl.dynamic("capacity")
TOKENS = pl.dynamic("input_tokens")
SLOTS = pl.dynamic("slots")
BLOCKS = pl.dynamic("blocks")
POOL = pl.dynamic("pool_tokens")
OUTPUTS = pl.dynamic("outputs")
LOGIT_COLUMNS = pl.dynamic("logit_columns")

# model config
VOCAB = 248320

# tiling
SEGMENT_TILE = 160
VOCAB_TILE = 1280
LOGIT_TILE = 64
HISTORY_TILE = 256
STATE_TILE = 32

# Packed owner and run-length encoding.
OWNER_RUN_STRIDE = ROW_TILE + 1

head_projection = projection(HIDDEN, VOCAB)


@pl.jit.inline
def greedy(
    full: pl.Tensor,
    rows: pl.Tensor,
    sampled: pl.Tensor,
):
    count = pl.tensor.dim(rows, 0)
    segments = VOCAB // SEGMENT_TILE
    maxima = pl.create_tensor([count, segments], dtype=pl.FP32)
    winners = pl.create_tensor([count, segments], dtype=pl.INT32)
    for worker in pl.spmd(16, name_hint="greedy_segments"):
        for row in pl.range(count):
            src = pl.cast(pl.read(rows, [row]), pl.INDEX)
            for block in pl.range(worker, VOCAB // VOCAB_TILE, 16):
                col = block * VOCAB_TILE
                tile = pl.cast(full[src:src + 1, col:col + VOCAB_TILE], target_type=pl.FP32)
                groups = pl.reshape(tile, [8, SEGMENT_TILE])
                maxima[row:row + 1, block * 8:block * 8 + 8] = pl.reshape(pl.row_max(groups), [1, 8])
                winners[row:row + 1, block * 8:block * 8 + 8] = pl.reshape(pl.row_argmax(groups), [1, 8])
    for row in pl.spmd(count, name_hint="greedy_token"):
        segment_max = maxima[row:row + 1, :]
        ones = pl.full([8, segments], dtype=pl.FP32, value=1.0)
        all_max = pl.col_expand_mul(ones, segment_max)
        segment = pl.read(pl.row_argmax(all_max), [0, 0])
        local = pl.read(winners, [row, pl.cast(segment, pl.INDEX)])
        pl.write(sampled, [row, 0], segment * pl.cast(SEGMENT_TILE, pl.INT32) + local)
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
    ids.bind_dynamic(0, TOKENS)
    positions.bind_dynamic(0, TOKENS)
    owners.bind_dynamic(0, TOKENS)
    device_owners.bind_dynamic(0, TOKENS)
    table.bind_dynamic(0, SLOTS)
    table.bind_dynamic(1, BLOCKS)
    output_rows.bind_dynamic(0, OUTPUTS)
    cos.bind_dynamic(0, CAPACITY)
    sin.bind_dynamic(0, CAPACITY)
    history.bind_dynamic(1, SLOTS)
    state.bind_dynamic(1, SLOTS)
    keys.bind_dynamic(2, POOL)
    values.bind_dynamic(2, POOL)
    logits.bind_dynamic(0, OUTPUTS)
    logits.bind_dynamic(1, LOGIT_COLUMNS)
    sampled.bind_dynamic(0, OUTPUTS)

    total = pl.tensor.dim(ids, 0)
    for base in pl.range(0, total, ROW_TILE):
        tokens = pl.min(ROW_TILE, total - base)

        hidden = pl.create_tensor([ROW_TILE, HIDDEN], dtype=pl.BF16)
        for r in pl.spmd(ROW_TILE, name_hint="embedding"):
            token = pl.cast(pl.read(ids, [base + pl.min(r, tokens - 1)]), pl.INDEX)
            hidden[r:r + 1, :] = embed[token:token + 1, :]
        for layer in pl.range(24):
            normed = pl.create_tensor([ROW_TILE, HIDDEN], dtype=pl.BF16)
            normed = normalize(hidden, pre[layer:layer + 1, :], normed)

            lanes = pl.create_tensor([ROW_TILE, 2048], dtype=pl.BF16)
            with pl.at(level=pl.Level.CORE_GROUP, name_hint="init_lanes"):
                lanes[:, :] = pl.full([ROW_TILE, 2048], dtype=pl.BF16, value=0.0)
            group = layer // 4

            mixed = pl.create_tensor([ROW_TILE, HIDDEN], dtype=pl.BF16)
            if layer % 4 < 3:
                j = group * 3 + layer % 4

                packed = pl.create_tensor([ROW_TILE, 8224], dtype=pl.BF16)
                packed = in_projection(normed, lin_in[j], packed)
                if shared_owner != 0:
                    owner = pl.cast(pl.read(owners, [base]), pl.INDEX)
                    lane, hist, st = gdn_sequence(
                        packed[0:tokens, :],
                        taps[j], rate[j:j + 1, :], bias[j:j + 1, :], gn[j:j + 1, :],
                        history[j, owner], state[j, owner],
                        lanes[0:tokens, :],
                    )
                else:
                    for token_row in pl.range(tokens):
                        owner_run = pl.read(owners, [base + token_row])
                        run_length = pl.cast(owner_run % OWNER_RUN_STRIDE, pl.INDEX)
                        if run_length > 0:
                            owner = pl.cast(owner_run // OWNER_RUN_STRIDE, pl.INDEX)
                            stop = token_row + run_length
                            single, h_single, s_single = gdn_sequence(
                                packed[token_row:stop, :],
                                taps[j], rate[j:j + 1, :], bias[j:j + 1, :], gn[j:j + 1, :],
                                history[j, owner], state[j, owner],
                                lanes[token_row:stop, :],
                            )
                mixed = out_projection(lanes, lin_out[j], mixed)
            else:
                packed_attn = pl.create_tensor([ROW_TILE, 5120], dtype=pl.BF16)
                packed_attn = input_projection(normed, qkv[group], packed_attn)
                lanes, kc, vc = attention_rows(
                    packed_attn, qn[group:group + 1, :], kn[group:group + 1, :], cos, sin,
                    positions[base:base + tokens], device_owners[base:base + tokens], table, page_size,
                    keys[group], values[group],
                    lanes,
                )
                mixed = output_projection(lanes, attn_out[group], mixed)

            skip = pl.create_tensor([ROW_TILE, HIDDEN], dtype=pl.BF16)
            for half in pl.spmd(ROW_TILE // RMS_TILE, name_hint="mixer_residual"):
                r = half * RMS_TILE
                lhs = pl.cast(hidden[r:r + RMS_TILE, :], target_type=pl.FP32)
                rhs = pl.cast(mixed[r:r + RMS_TILE, :], target_type=pl.FP32)
                skip[r:r + RMS_TILE, :] = pl.cast(pl.add(lhs, rhs), target_type=pl.BF16, mode="rint")

            next_hidden = pl.create_tensor([ROW_TILE, HIDDEN], dtype=pl.BF16)
            hidden = mlp(skip, post[layer:layer + 1, :], gate_up[layer], down[layer], next_hidden)
        if emit != 0 and base + tokens == total:
            final = pl.create_tensor([ROW_TILE, HIDDEN], dtype=pl.BF16)
            final = normalize(hidden, norm, final)

            full = pl.create_tensor([ROW_TILE, VOCAB], dtype=pl.BF16)
            full = head_projection(final, embed, full)
            if emit == 2:
                sampled = greedy(full, output_rows, sampled)
            else:
                count = pl.tensor.dim(output_rows, 0)
                for panel in pl.spmd(16, name_hint="last_logits"):
                    for r in pl.range(count):
                        src = pl.cast(pl.read(output_rows, [r]), pl.INDEX)
                        for c in pl.range(panel * LOGIT_TILE, VOCAB, 16 * LOGIT_TILE):
                            logits[r:r + 1, c:c + LOGIT_TILE] = full[src:src + 1, c:c + LOGIT_TILE]
    return logits, sampled, history, state, keys, values


@pl.jit
def clear_owner(
    history: pl.InOut[pl.Tensor[[18, SLOTS, 4, 6144], pl.BF16]],
    state: pl.InOut[pl.Tensor[[18, SLOTS, 2048, 128], pl.FP32]],
    owner: pl.Scalar[pl.INDEX],
):
    history.bind_dynamic(1, SLOTS)
    state.bind_dynamic(1, SLOTS)

    for layer in pl.spmd(18, name_hint="clear_owner"):
        for chunk in pl.range(0, 6144, HISTORY_TILE):
            empty_history = pl.full([4, HISTORY_TILE], dtype=pl.BF16, value=0.0)
            history[layer, owner, :, chunk:chunk + HISTORY_TILE] = empty_history
        for r in pl.range(0, 2048, STATE_TILE):
            state[layer, owner, r:r + STATE_TILE, :] = pl.full([STATE_TILE, 128], dtype=pl.FP32, value=0.0)
    return history, state


@pl.jit
def fork_owner(
    history: pl.InOut[pl.Tensor[[18, SLOTS, 4, 6144], pl.BF16]],
    state: pl.InOut[pl.Tensor[[18, SLOTS, 2048, 128], pl.FP32]],
    source: pl.Scalar[pl.INDEX],
    destination: pl.Scalar[pl.INDEX],
):
    history.bind_dynamic(1, SLOTS)
    state.bind_dynamic(1, SLOTS)
    for layer in pl.spmd(18, name_hint="fork_owner"):
        for chunk in pl.range(0, 6144, HISTORY_TILE):
            history[layer, destination, :, chunk:chunk + HISTORY_TILE] = history[layer, source, :, chunk:chunk + HISTORY_TILE]
        for r in pl.range(0, 2048, STATE_TILE):
            state[layer, destination, r:r + STATE_TILE, :] = state[layer, source, r:r + STATE_TILE, :]
    return history, state
