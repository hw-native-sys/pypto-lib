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

from models.qwen3_8_27b_2.attention import attention_rows, grouped_rows, matrix_rows, prepare
from models.qwen3_5_0_8b.forward import greedy
from models.qwen3_8_27b_2.projection import (
    HIDDEN,
    DECODE_TILE,
    PACKED_MLP,
    ROW_TILE,
    build_norm,
    build_norm_projection,
    build_quantize,
    build_quantized_mlp,
    build_quantized_projection,
    projection,
)
from models.qwen3_8_27b_2.recurrent import gdn_sequence, gdn_steps, interleaved_steps, ordered_sequence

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
# Each wave holds at most four sequences of at least 64 rows.
PREFILL_WAVE = 256
MIN_BLOCK = 64
MAX_SEGMENTS = PREFILL_WAVE // MIN_BLOCK

# Positive counts describe contiguous sequences with explicit state slices.
# Other layouts select the owner for each token from the device tensor.
INDEPENDENT = 0
INTERLEAVED = -1


@pl.jit.inline
def segment_bounds(
    segment: pl.Scalar[pl.INDEX],
    tokens: pl.Scalar[pl.INDEX],
    end0: pl.Scalar[pl.INT32],
    end1: pl.Scalar[pl.INT32],
    end2: pl.Scalar[pl.INT32],
):
    if segment == 0:
        start = pl.cast(0, pl.INDEX)
        stop = pl.cast(end0, pl.INDEX)
    elif segment == 1:
        start = pl.cast(end0, pl.INDEX)
        stop = pl.cast(end1, pl.INDEX)
    elif segment == 2:
        start = pl.cast(end1, pl.INDEX)
        stop = pl.cast(end2, pl.INDEX)
    else:
        start = pl.cast(end2, pl.INDEX)
        stop = tokens
    return start, stop


def build_forward(row_tile, batch_prefill=False, grouped=False, ordered_prefill=False):
    sequence = ordered_sequence if ordered_prefill or row_tile < MIN_BLOCK else gdn_sequence
    matrix_prefill = grouped and not ordered_prefill
    attend = attention_rows
    if grouped:
        attend = matrix_rows if matrix_prefill and row_tile == 128 and not batch_prefill else grouped_rows
    scratch_size = max(row_tile * PACKED_MLP if batch_prefill else 1, 48 * max(16, min(128, row_tile)) * 256)
    embedding_workers = min(48, row_tile)
    solve_width = 196736 if row_tile >= MIN_BLOCK and not ordered_prefill else 1
    head_rows = row_tile if row_tile <= DECODE_TILE else ROW_TILE
    head_projection = projection(HIDDEN, VOCAB, head_rows)
    head_norm = build_norm(head_rows)
    pre_norm = build_quantize(HIDDEN, row_tile, normalize=True)
    post_norm = build_quantize(HIDDEN, row_tile, normalize=True, post=True)
    ab_projection = projection(HIDDEN, 96, row_tile)
    out_projection = projection(6144, HIDDEN, row_tile)
    output_projection = build_quantized_projection(6144, HIDDEN, row_tile)
    linear_input = build_norm_projection(16384, row_tile)
    attention_input = build_norm_projection(14336, row_tile)
    mlp = build_quantized_mlp(row_tile)

    @pl.jit
    def forward(
        ids: pl.Tensor[[TOKENS], pl.INT32],
        positions: pl.Tensor[[TOKENS], pl.INT32],
        owners: pl.Tensor[[TOKENS], pl.INT32],
        table: pl.Tensor[[SLOTS, BLOCKS], pl.INT32],
        page_size: pl.Scalar[pl.INDEX],
        emit: pl.Scalar[pl.INT32],
        segments: pl.Scalar[pl.INDEX],
        owner0: pl.Scalar[pl.INT32],
        end0: pl.Scalar[pl.INT32],
        owner1: pl.Scalar[pl.INT32],
        end1: pl.Scalar[pl.INT32],
        owner2: pl.Scalar[pl.INT32],
        end2: pl.Scalar[pl.INT32],
        owner3: pl.Scalar[pl.INT32],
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
        # Only one state update is live at a time. Reuse its large temporary
        # across all value-head solves, prompt segments and recurrent layers.
        solve_workspace = pl.create_tensor([48, solve_width], dtype=pl.FP32)
        gathered = pl.create_tensor([head_rows, HIDDEN], dtype=pl.BF16)
        for base in pl.range(0, total, row_tile):
            tokens = pl.min(row_tile, total - base)

            hidden = pl.create_tensor([row_tile, HIDDEN], dtype=pl.BF16)
            # All layers share the same active prefix. Initialize the unused
            # rows once, alongside the embedding, before reading full tiles.
            lanes_buf = pl.create_tensor([row_tile, 6144], dtype=pl.BF16)
            for worker in pl.spmd(embedding_workers, name_hint="embedding"):
                for r in pl.range(worker, row_tile, embedding_workers):
                    token = pl.cast(pl.read(ids, [base + pl.min(r, tokens - 1)]), pl.INDEX)
                    hidden[r:r + 1, :] = embed[token:token + 1, :]
                    if r >= tokens:
                        lanes_buf[r:r + 1, :] = pl.full([1, 6144], dtype=pl.BF16, value=0.0)
            # Every layer can reuse the same integer projection accumulator.
            workspace = pl.create_tensor([scratch_size], dtype=pl.INT32)
            normed_buf = pl.create_tensor([row_tile, HIDDEN], dtype=pl.BF16)
            mixed_buf = pl.create_tensor([row_tile, HIDDEN], dtype=pl.BF16)
            packed_buf = pl.create_tensor([row_tile, 16384], dtype=pl.BF16)
            ab_buf = pl.create_tensor([row_tile, 96], dtype=pl.BF16)
            packed_attn_buf = pl.create_tensor([row_tile, 14336], dtype=pl.BF16)
            skip_buf = pl.create_tensor([row_tile, HIDDEN], dtype=pl.BF16)
            for layer in pl.range(64):
                # The BF16 output feeds the gate projection. The INT8 copy feeds the wider mixer.
                normed = normed_buf
                quantized_input = pl.create_tensor([row_tile, HIDDEN], dtype=pl.INT8)
                input_scale = pl.create_tensor([row_tile, 8], dtype=pl.FP32)
                pre_weight = pre[layer : layer + 1, :]
                normed, quantized_input, input_scale = pre_norm(
                    hidden, hidden, pre_weight, normed, quantized_input, input_scale
                )

                lanes = lanes_buf
                group = layer // 4

                mixed = mixed_buf
                if layer % 4 < 3:
                    j = group * 3 + layer % 4

                    packed = packed_buf
                    packed = linear_input(
                        quantized_input, input_scale, lin_in[j], lin_in_scale[j : j + 1, :], packed, workspace
                    )

                    ab = ab_buf
                    ab = ab_projection(normed, ab_weights[j], ab)
                    if batch_prefill:
                        for segment in pl.range(segments):
                            start, stop = segment_bounds(segment, tokens, end0, end1, end2)
                            if segment == 0:
                                owner = pl.cast(owner0, pl.INDEX)
                            elif segment == 1:
                                owner = pl.cast(owner1, pl.INDEX)
                            elif segment == 2:
                                owner = pl.cast(owner2, pl.INDEX)
                            else:
                                owner = pl.cast(owner3, pl.INDEX)
                            block_lanes, block_history, block_state = sequence(
                                packed[start:stop, :], ab[start:stop, :],
                                taps[j], rate[j:j + 1, :], bias[j:j + 1, :], gn[j:j + 1, :],
                                history[j, owner], state[j, owner], lanes[start:stop, :], solve_workspace,
                            )
                    elif segments == INDEPENDENT:
                        separate, hs, ss = gdn_steps(
                            packed[:tokens, :], ab[:tokens, :], taps[j], rate[j:j + 1, :], bias[j:j + 1, :],
                            gn[j:j + 1, :], history[j], state[j], lanes[:tokens, :], owners[base:base + tokens],
                        )
                    elif segments == 1:
                        lane, hist, st = sequence(
                            packed[0:tokens, :], ab[0:tokens, :],
                            taps[j], rate[j:j + 1, :], bias[j:j + 1, :], gn[j:j + 1, :],
                            history[j, pl.cast(owner0, pl.INDEX)], state[j, pl.cast(owner0, pl.INDEX)],
                            lanes[0:tokens, :], solve_workspace,
                        )
                    else:
                        ordered, h_ordered, s_ordered = interleaved_steps(
                            packed[:tokens, :], ab[:tokens, :], taps[j], rate[j:j + 1, :], bias[j:j + 1, :],
                            gn[j:j + 1, :], history[j], state[j], lanes[:tokens, :], owners[base:base + tokens],
                        )
                    mixed = out_projection(lanes, lin_out[j], mixed)
                else:
                    packed_attn = packed_attn_buf
                    packed_attn = attention_input(
                        quantized_input,
                        input_scale,
                        qkv[group],
                        qkv_scale[group : group + 1, :],
                        packed_attn,
                        workspace,
                    )
                    # Publish the entire active prefix once. Segment-local causal
                    # attention still uses each request's page table and positions.
                    query, key_cache, value_cache = prepare(
                        packed_attn, qn[group:group + 1, :], kn[group:group + 1, :], cos, sin,
                        positions[base:base + tokens], owners[base:base + tokens], table, page_size,
                        keys[group], values[group],
                    )
                    if batch_prefill and matrix_prefill:
                        for seg in pl.range(segments):
                            begin, end = segment_bounds(seg, tokens, end0, end1, end2)
                            attention_out = matrix_rows(
                                query[begin:end, :, :], packed_attn[begin:end, :],
                                positions[base + begin:base + end], owners[base + begin:base + end],
                                table, page_size, key_cache, value_cache, lanes[begin:end, :],
                            )
                    else:
                        lanes = attend(
                            query, packed_attn, positions[base:base + tokens], owners[base:base + tokens],
                            table, page_size, key_cache, value_cache, lanes,
                        )
                    mixed = output_projection(lanes, attn_out[group], attn_out_scale[group:group+1, :], mixed, workspace)

                skip = skip_buf
                mlp_input = pl.create_tensor([row_tile, HIDDEN], dtype=pl.INT8)
                mlp_scale = pl.create_tensor([row_tile, 8], dtype=pl.FP32)
                post_weight = post[layer : layer + 1, :]
                skip, mlp_input, mlp_scale = post_norm(hidden, mixed, post_weight, skip, mlp_input, mlp_scale)
                next_hidden = pl.create_tensor([row_tile, HIDDEN], dtype=pl.BF16)
                hidden = mlp(
                    skip,
                    mlp_input,
                    mlp_scale,
                    gate_up[layer],
                    gate_up_scale[layer : layer + 1, :],
                    down[layer],
                    down_scale[layer : layer + 1, :],
                    next_hidden,
                    workspace,
                )
            if batch_prefill and emit != 0:
                selected_count = pl.tensor.dim(output_rows, 0)
                for r in pl.spmd(head_rows, name_hint="gather_wave_end"):
                    selected = pl.cast(pl.read(output_rows, [pl.min(r, selected_count - 1)]), pl.INDEX)
                    if base <= selected and selected < base + tokens:
                        local_row = selected - base
                        gathered[r:r + 1, :] = hidden[local_row:local_row + 1, :]
            if emit != 0 and base + row_tile >= total:
                final_start = (tokens - 1) // head_rows * head_rows
                final = pl.create_tensor([head_rows, HIDDEN], dtype=pl.BF16)
                if batch_prefill:
                    final = head_norm(gathered, norm, final)
                else:
                    final = head_norm(hidden[final_start:final_start+head_rows, :], norm, final)

                full = pl.create_tensor([head_rows, VOCAB], dtype=pl.BF16)
                full = head_projection(final, lm_head, full)
                if emit >= 2:
                    if batch_prefill:
                        count = pl.tensor.dim(output_rows, 0)
                        indices = pl.create_tensor([count], dtype=pl.INT32)
                        for worker in pl.spmd(1, name_hint="head_indices"):
                            for r in pl.range(count):
                                pl.write(indices, [r], pl.cast(r, pl.INT32))
                        sampled = greedy(full, indices, sampled)
                    else:
                        sampled = greedy(full, output_rows, sampled)
                if emit != 2:
                    count = pl.tensor.dim(output_rows, 0)
                    for panel in pl.spmd(16, name_hint="last_logits"):
                        for r in pl.range(count):
                            if batch_prefill:
                                src = r
                            else:
                                src = pl.cast(pl.read(output_rows, [r]), pl.INDEX)
                            for c in pl.range(panel * LOGIT_TILE, VOCAB, 16 * LOGIT_TILE):
                                logits[r:r + 1, c:c + LOGIT_TILE] = full[src:src + 1, c:c + LOGIT_TILE]
        return history, state, keys, values, logits, sampled


    return forward


forward = build_forward(ROW_TILE, grouped=True)
prefill = build_forward(64)
