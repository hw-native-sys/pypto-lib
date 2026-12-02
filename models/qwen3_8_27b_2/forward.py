# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Compiled text forward over the 64 mixed-precision Qwen3.8-27B decoder layers."""
import pypto.language as pl

from models.qwen3_8_27b_2.attention import attention_rows
from models.qwen3_5_0_8b.forward import greedy
from models.qwen3_8_27b_2.projection import HIDDEN, RMS_TILE, ROW_TILE, build_mlp, build_norm, projection, quantized_projection
from models.qwen3_8_27b_2.recurrent import gdn_sequence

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
LOGIT_TILE = 64
HISTORY_TILE = 256
STATE_TILE = 32

# Packed owner and run-length encoding.
OWNER_RUN_STRIDE = ROW_TILE + 1

head_projection = projection(HIDDEN, VOCAB)

head_norm = build_norm(ROW_TILE)


def build_forward(row_tile):
    in_projection = quantized_projection(HIDDEN, 16384, row_tile)
    ab_projection = projection(HIDDEN, 96, row_tile)
    out_projection = projection(6144, HIDDEN, row_tile)
    input_projection = quantized_projection(HIDDEN, 14336, row_tile)
    output_projection = quantized_projection(6144, HIDDEN, row_tile)
    normalize = build_norm(row_tile)
    mlp = build_mlp(row_tile, normalize)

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
        lm_head: pl.Tensor[[VOCAB, HIDDEN], pl.BF16],
        pre: pl.Tensor[[64, HIDDEN], pl.FP32],
        post: pl.Tensor[[64, HIDDEN], pl.FP32],
        gate_up: pl.Tensor[[64, 34816, HIDDEN], pl.INT8],
        gate_up_scale: pl.Tensor[[64, 34816], pl.FP32],
        down: pl.Tensor[[64, HIDDEN, 17408], pl.INT8],
        down_scale: pl.Tensor[[64, 5120], pl.FP32],
        lin_in: pl.Tensor[[48, 16384, HIDDEN], pl.INT8],
        lin_in_scale: pl.Tensor[[48, 16384], pl.FP32],
        ab_weights: pl.Tensor[[48, 96, HIDDEN], pl.BF16],
        taps: pl.Tensor[[48, 4, 10240], pl.BF16],
        rate: pl.Tensor[[48, 48], pl.FP32],
        bias: pl.Tensor[[48, 48], pl.FP32],
        gn: pl.Tensor[[48, 128], pl.BF16],
        lin_out: pl.Tensor[[48, HIDDEN, 6144], pl.BF16],
        qkv: pl.Tensor[[16, 14336, HIDDEN], pl.INT8],
        qkv_scale: pl.Tensor[[16, 14336], pl.FP32],
        qn: pl.Tensor[[16, 256], pl.FP32],
        kn: pl.Tensor[[16, 256], pl.FP32],
        attn_out: pl.Tensor[[16, HIDDEN, 6144], pl.INT8],
        attn_out_scale: pl.Tensor[[16, 5120], pl.FP32],
        norm: pl.Tensor[[1, HIDDEN], pl.FP32],
        cos: pl.Tensor[[CAPACITY, 32], pl.BF16],
        sin: pl.Tensor[[CAPACITY, 32], pl.BF16],
        history: pl.InOut[pl.Tensor[[48, SLOTS, 4, 10240], pl.BF16]],
        state: pl.InOut[pl.Tensor[[48, SLOTS, 6144, 128], pl.FP32]],
        keys: pl.InOut[pl.Tensor[[16, 4, POOL, 256], pl.BF16]],
        values: pl.InOut[pl.Tensor[[16, 4, POOL, 256], pl.BF16]],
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
        for base in pl.range(0, total, row_tile):
            tokens = pl.min(row_tile, total - base)

            hidden = pl.create_tensor([row_tile, HIDDEN], dtype=pl.BF16)
            for r in pl.spmd(row_tile, name_hint="embedding"):
                token = pl.cast(pl.read(ids, [base + pl.min(r, tokens - 1)]), pl.INDEX)
                hidden[r:r + 1, :] = embed[token:token + 1, :]
            for layer in pl.range(64):
                normed = pl.create_tensor([row_tile, HIDDEN], dtype=pl.BF16)
                normed = normalize(hidden, pre[layer:layer + 1, :], normed)

                lanes = pl.create_tensor([row_tile, 6144], dtype=pl.BF16)
                for lane_row in pl.spmd(row_tile, name_hint="init_lanes"):
                    lanes[lane_row:lane_row+1, :] = pl.full([1, 6144], dtype=pl.BF16, value=0.0)
                group = layer // 4

                mixed = pl.create_tensor([row_tile, HIDDEN], dtype=pl.BF16)
                if layer % 4 < 3:
                    j = group * 3 + layer % 4

                    packed = pl.create_tensor([row_tile, 16384], dtype=pl.BF16)
                    packed = in_projection(normed, lin_in[j], lin_in_scale[j:j+1, :], packed)
                    ab = pl.create_tensor([row_tile, 96], dtype=pl.BF16)
                    ab = ab_projection(normed, ab_weights[j], ab)
                    if shared_owner != 0:
                        owner = pl.cast(pl.read(owners, [base]), pl.INDEX)
                        lane, hist, st = gdn_sequence(
                            packed[0:tokens, :], ab[0:tokens, :],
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
                                    packed[token_row:stop, :], ab[token_row:stop, :],
                                    taps[j], rate[j:j + 1, :], bias[j:j + 1, :], gn[j:j + 1, :],
                                    history[j, owner], state[j, owner],
                                    lanes[token_row:stop, :],
                                )
                    mixed = out_projection(lanes, lin_out[j], mixed)
                else:
                    packed_attn = pl.create_tensor([row_tile, 14336], dtype=pl.BF16)
                    packed_attn = input_projection(normed, qkv[group], qkv_scale[group:group+1, :], packed_attn)
                    lanes, kc, vc = attention_rows(
                        packed_attn, qn[group:group + 1, :], kn[group:group + 1, :], cos, sin,
                        positions[base:base + tokens], device_owners[base:base + tokens], table, page_size,
                        keys[group], values[group],
                        lanes,
                    )
                    mixed = output_projection(lanes, attn_out[group], attn_out_scale[group:group+1, :], mixed)

                skip = pl.create_tensor([row_tile, HIDDEN], dtype=pl.BF16)
                for half in pl.spmd(row_tile // RMS_TILE, name_hint="mixer_residual"):
                    r = half * RMS_TILE
                    lhs = pl.cast(hidden[r:r + RMS_TILE, :], target_type=pl.FP32)
                    rhs = pl.cast(mixed[r:r + RMS_TILE, :], target_type=pl.FP32)
                    skip[r:r + RMS_TILE, :] = pl.cast(pl.add(lhs, rhs), target_type=pl.BF16, mode="rint")

                next_hidden = pl.create_tensor([row_tile, HIDDEN], dtype=pl.BF16)
                hidden = mlp(skip, post[layer:layer + 1, :], gate_up[layer], gate_up_scale[layer:layer+1, :],
                             down[layer], down_scale[layer:layer+1, :], next_hidden)
            if emit != 0 and base + tokens == total:
                final_start = (tokens - 1) // ROW_TILE * ROW_TILE
                final = pl.create_tensor([ROW_TILE, HIDDEN], dtype=pl.BF16)
                final = head_norm(hidden[final_start:final_start+ROW_TILE, :], norm, final)

                full = pl.create_tensor([ROW_TILE, VOCAB], dtype=pl.BF16)
                full = head_projection(final, lm_head, full)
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


    return forward


forward = build_forward(ROW_TILE)
prefill = build_forward(64)


@pl.jit
def clear_owner(
    history: pl.InOut[pl.Tensor[[48, SLOTS, 4, 10240], pl.BF16]],
    state: pl.InOut[pl.Tensor[[48, SLOTS, 6144, 128], pl.FP32]],
    owner: pl.Scalar[pl.INDEX],
):
    history.bind_dynamic(1, SLOTS)
    state.bind_dynamic(1, SLOTS)

    for layer in pl.spmd(48, name_hint="clear_owner"):
        for chunk in pl.range(0, 10240, HISTORY_TILE):
            empty_history = pl.full([4, HISTORY_TILE], dtype=pl.BF16, value=0.0)
            history[layer, owner, :, chunk:chunk + HISTORY_TILE] = empty_history
        for r in pl.range(0, 6144, STATE_TILE):
            state[layer, owner, r:r + STATE_TILE, :] = pl.full([STATE_TILE, 128], dtype=pl.FP32, value=0.0)
    return history, state


@pl.jit
def fork_owner(
    history: pl.InOut[pl.Tensor[[48, SLOTS, 4, 10240], pl.BF16]],
    state: pl.InOut[pl.Tensor[[48, SLOTS, 6144, 128], pl.FP32]],
    source: pl.Scalar[pl.INDEX],
    destination: pl.Scalar[pl.INDEX],
):
    history.bind_dynamic(1, SLOTS)
    state.bind_dynamic(1, SLOTS)
    for layer in pl.spmd(48, name_hint="fork_owner"):
        for chunk in pl.range(0, 10240, HISTORY_TILE):
            history[layer, destination, :, chunk:chunk + HISTORY_TILE] = history[layer, source, :, chunk:chunk + HISTORY_TILE]
        for r in pl.range(0, 6144, STATE_TILE):
            state[layer, destination, r:r + STATE_TILE, :] = state[layer, source, r:r + STATE_TILE, :]
    return history, state
