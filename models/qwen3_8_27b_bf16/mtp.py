# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
# ci: devices=2
"""MTP3 speculative drafter forward, cache seeding, and fused verify-to-draft bridge."""

import pypto.language as pl
import pypto.language.distributed as pld

from config import (
    B,
    DECISION_ROWS,
    FUSED_TEACHER_ROWS,
    HIDDEN,
    L,
    POOL,
    R,
    SLOTS,
    SOURCE_ROWS,
    TABLE,
    TEACHER_RETURN_R,
    TP_VOCAB,
    VOCAB,
)
from embedding import embed
from ffn import mlp_partial
from full_attn_layer import (
    full_attention,
    norm_rope,
    write_kv,
    write_kv_prefill,
)
from linear import (
    linear_bf16,
    linear_partial,
)
from lm_head import (
    agree_draft_token,
    compact_hidden,
    draft_publish_local_proposal,
    draft_teacher_packet,
    draft_top1_b1,
    packed_greedy_inline,
)
from norm_comm import (
    draft_tp_sum,
    residual_add,
    rms_norm,
    tp_finish,
    tp_sum_with_epilogue,
    zero_tail,
)

@pl.jit.inline(auto_scope=False)
def drafter_mtp3_body(
    row_shape: pl.Tensor[[R, 5120], pl.BF16],
    proposal_tokens: pl.Out[pl.Tensor[[B, 3], pl.INT32]],
    input_ids: pl.Tensor[[R], pl.INT32],
    previous_source: pl.Tensor[[SOURCE_ROWS, 5120], pl.BF16],
    source_rows: pl.Tensor[[R], pl.INT32],
    embedding: pl.Tensor[[248320, 5120], pl.BF16],
    lm_head: pl.Tensor[[124160, 5120], pl.BF16],
    mtp_fc: pl.Tensor[[5120, 5120], pl.BF16],
    mtp_embedding_gamma: pl.Tensor[[1, 5120], pl.FP32],
    mtp_hidden_gamma: pl.Tensor[[1, 5120], pl.FP32],
    mtp_final_gamma: pl.Tensor[[1, 5120], pl.FP32],
    mtp_input_gamma: pl.Tensor[[1, 5120], pl.FP32],
    mtp_post_gamma: pl.Tensor[[1, 5120], pl.FP32],
    mtp_q_gamma: pl.Tensor[[1, 256], pl.FP32],
    mtp_k_gamma: pl.Tensor[[1, 256], pl.FP32],
    mtp_q: pl.Tensor[[6144, 5120], pl.BF16],
    mtp_k: pl.Tensor[[512, 5120], pl.BF16],
    mtp_v: pl.Tensor[[512, 5120], pl.BF16],
    mtp_out: pl.Tensor[[5120, 3072], pl.BF16],
    mtp_mlp_gate: pl.Tensor[[8704, 5120], pl.BF16],
    mtp_mlp_up: pl.Tensor[[8704, 5120], pl.BF16],
    mtp_mlp_down: pl.Tensor[[5120, 8704], pl.BF16],
    counts: pl.Tensor[[B], pl.INT32],
    row_offsets: pl.Tensor[[B], pl.INT32],
    row_sequences: pl.Tensor[[R], pl.INT32],
    positions: pl.Tensor[[B], pl.INT32],
    slot_ids: pl.Tensor[[B], pl.INT32],
    cos: pl.Tensor[[R, 64], pl.BF16],
    sin: pl.Tensor[[R, 64], pl.BF16],
    block_tables: pl.Tensor[[32, TABLE], pl.INT32],
    key_pool: pl.InOut[pl.Tensor[[17, 2, POOL, 128, 256], pl.BF16]],
    value_pool: pl.InOut[pl.Tensor[[17, 2, POOL, 128, 256], pl.BF16]],
    comm_data: pld.DistributedTensor[[16384, 5120], pl.FP32],
    comm_signals: pld.DistributedTensor[[2, 1], pl.INT32],
    rank: pl.Scalar[pl.INT32],
    decision_valid: pl.Tensor[[L], pl.INT32],
    tail_rows: pl.Tensor[[32], pl.INT32],
    tails: pl.InOut[pl.Tensor[[32, 5120], pl.BF16]],
    teacher_return: pl.Out[pl.Tensor[[TEACHER_RETURN_R, 16], pl.FP32]],
    proposal_scores: pl.Out[pl.Tensor[[B, 3], pl.FP32]],
    num_steps: pl.Scalar[pl.INT32],
    cos_step1: pl.Tensor[[R, 64], pl.BF16],
    sin_step1: pl.Tensor[[R, 64], pl.BF16],
    cos_step2: pl.Tensor[[R, 64], pl.BF16],
    sin_step2: pl.Tensor[[R, 64], pl.BF16],
    compact_rows: pl.Scalar[pl.INT32],
    epoch_base: pl.constexpr,
):
    # The fused host provides capacity-sized metadata buffers allocated before
    # the worker fork. The read-only shape reference and proposal output
    # carry the current dimensions. The reference can alias previous_source.
    batch = pl.tensor.dim(proposal_tokens, 0)
    physical_rows = pl.tensor.dim(row_shape, 0)
    packed_rows = (batch + 15) // 16 * 16
    inactive_rows = (physical_rows - packed_rows) * compact_rows
    live_shape = pl.slice(row_shape, [physical_rows - inactive_rows, 5120], [0, 0])
    rows = pl.tensor.dim(live_shape, 0)
    input_ids = pl.slice(input_ids, [rows], [0])
    source_rows = pl.slice(source_rows, [rows], [0])
    row_sequences = pl.slice(row_sequences, [rows], [0])
    counts = pl.slice(counts, [batch], [0])
    row_offsets = pl.slice(row_offsets, [batch], [0])
    positions = pl.slice(positions, [batch], [0])
    slot_ids = pl.slice(slot_ids, [batch], [0])
    cos = pl.slice(cos, [rows, 64], [0, 0])
    sin = pl.slice(sin, [rows, 64], [0, 0])
    cos_step1 = pl.slice(cos_step1, [rows, 64], [0, 0])
    sin_step1 = pl.slice(sin_step1, [rows, 64], [0, 0])
    cos_step2 = pl.slice(cos_step2, [rows, 64], [0, 0])
    sin_step2 = pl.slice(sin_step2, [rows, 64], [0, 0])
    coalesced_top1 = pl.cast(0, pl.INT32)
    if compact_rows == 1:
        if batch % 16 == 0:
            coalesced_top1 = pl.cast(1, pl.INT32)
    source_count0 = pl.tensor.dim(previous_source, 0)
    step_ids = pl.create_tensor([rows], dtype=pl.INT32)
    step_ids2 = pl.create_tensor([rows], dtype=pl.INT32)
    step_sequences = pl.create_tensor([rows], dtype=pl.INT32)
    step_sequences2 = pl.create_tensor([rows], dtype=pl.INT32)
    step_counts = pl.create_tensor([batch], dtype=pl.INT32)
    step_counts2 = pl.create_tensor([batch], dtype=pl.INT32)
    step_source_rows = pl.create_tensor([rows], dtype=pl.INT32)
    step_positions = pl.create_tensor([batch], dtype=pl.INT32)
    step_positions2 = pl.create_tensor([batch], dtype=pl.INT32)
    valid_r = decision_valid
    hidden0 = pl.create_tensor([rows, 5120], dtype=pl.BF16)
    hidden1 = pl.create_tensor([rows, 5120], dtype=pl.BF16)
    hidden2 = pl.create_tensor([rows, 5120], dtype=pl.BF16)
    # Both draft entry paths supply one prediction row per request.
    draft_logit_rows = (batch + 15) // 16 * 16
    logits0 = pl.create_tensor([draft_logit_rows, TP_VOCAB], dtype=pl.BF16)
    logits1 = pl.create_tensor([draft_logit_rows, TP_VOCAB], dtype=pl.BF16)
    logits2 = pl.create_tensor([draft_logit_rows, TP_VOCAB], dtype=pl.BF16)
    decision0 = pl.create_tensor([DECISION_ROWS, 16], dtype=pl.FP32)
    decision1 = pl.create_tensor([DECISION_ROWS, 16], dtype=pl.FP32)
    decision2 = pl.create_tensor([DECISION_ROWS, 16], dtype=pl.FP32)
    if epoch_base == 0:
        packet_rows = pl.tensor.dim(teacher_return, 0)
    else:
        packet_rows = FUSED_TEACHER_ROWS
    packet0 = pl.create_tensor([packet_rows, 16], dtype=pl.FP32)
    packet1 = pl.create_tensor([packet_rows, 16], dtype=pl.FP32)
    packet2 = teacher_return
    with pl.spmd(1, name_hint="qwen_mtp3_prepare_chain"):
        for row in pl.range(pl.tile.get_block_idx(), rows, 1):
            pl.write(step_ids, [row], pl.cast(-1, pl.INT32))
            pl.write(step_ids2, [row], pl.cast(-1, pl.INT32))
            pl.write(step_sequences, [row], pl.cast(-1, pl.INT32))
            pl.write(step_sequences2, [row], pl.cast(-1, pl.INT32))
            pl.write(step_source_rows, [row], pl.cast(row, pl.INT32))
        for request in pl.range(pl.tile.get_block_idx(), batch, 1):
            position = pl.read(positions, [request])
            # `positions` already points at the accepted draft input token.
            # The combined model host builds it as target_position + accepted_count.
            # Advance relative to that token exactly once for MTP steps 1 and 2.
            pl.write(step_positions, [request], pl.cast(position + 1, pl.INT32))
            pl.write(step_positions2, [request], pl.cast(position + 2, pl.INT32))

    with pl.scope():
        embedded = pl.create_tensor([rows, 5120], dtype=pl.BF16)
        embed(input_ids, embedding, row_sequences, embedded)
        normalized = pl.create_tensor([rows, 5120], dtype=pl.BF16)
        if rank == 0:
            rms_norm(embedded, mtp_embedding_gamma, normalized, 128)
        else:
            previous_hidden = pl.create_tensor([rows, 5120], dtype=pl.BF16)
            for worker in pl.spmd(64, name_hint="qwen_mtp3_resident_gather0"):
                for row in pl.range(worker, rows, 64):
                    index = pl.read(source_rows, [row])
                    gather_value0 = pl.full([1, 5120], dtype=pl.BF16, value=0.0)
                    if index >= 0 and index < source_count0:
                        gather_value0 = pl.slice(previous_source, [1, 5120], [index, 0])
                    previous_hidden[row:row + 1, :] = gather_value0
            rms_norm(previous_hidden, mtp_hidden_gamma, normalized, 128)
        fc_partial = pl.create_tensor([rows, 5120], dtype=pl.FP32)
        linear_partial(normalized, mtp_fc, fc_partial, 5120, 5120)
        running = pl.create_tensor([rows, 5120], dtype=pl.BF16)
        draft_tp_sum(fc_partial, comm_data, comm_signals, running, rank, epoch_base + 1, rows, batch)
        rms_norm(running, mtp_input_gamma, normalized, 128)
        attention_partial = pl.create_tensor([rows, 5120], dtype=pl.FP32)
        with pl.scope():
            fa_qp0 = pl.create_tensor([rows, 6144], dtype=pl.BF16)
            fa_kp0 = pl.create_tensor([rows, 512], dtype=pl.BF16)
            fa_vp0 = pl.create_tensor([rows, 512], dtype=pl.BF16)
            fa_q0 = pl.create_tensor([rows, 3072], dtype=pl.BF16)
            fa_k0 = pl.create_tensor([rows, 512], dtype=pl.BF16)
            fa_g0 = pl.create_tensor([rows, 3072], dtype=pl.BF16)
            fa_att0 = pl.create_tensor([rows, 3072], dtype=pl.BF16)
            full_attention(normalized, mtp_q, mtp_k, mtp_v, mtp_q_gamma, mtp_k_gamma, mtp_out, cos, sin, counts, row_offsets, positions, slot_ids, block_tables, key_pool, value_pool, attention_partial, 16, 1,
                           fa_qp0, fa_kp0, fa_vp0, fa_q0, fa_k0, fa_g0, fa_att0)
        attention_output = pl.create_tensor([rows, 5120], dtype=pl.BF16)
        draft_tp_sum(attention_partial, comm_data, comm_signals, attention_output, rank, epoch_base + 2, rows, batch)
        residual = pl.create_tensor([rows, 5120], dtype=pl.BF16)
        residual_add(running, attention_output, residual, 16, False)
        rms_norm(residual, mtp_post_gamma, normalized, 128)
        partial = pl.create_tensor([rows, 5120], dtype=pl.FP32)
        with pl.scope():
            draft_ffn_gate_ws0 = pl.create_tensor([rows, 8704], dtype=pl.BF16)
            draft_ffn_up_ws0 = pl.create_tensor([rows, 8704], dtype=pl.BF16)
            draft_ffn_middle_ws0 = pl.create_tensor([rows, 8704], dtype=pl.BF16)
            mlp_partial(normalized, mtp_mlp_gate, mtp_mlp_up, mtp_mlp_down, partial,
                        draft_ffn_gate_ws0, draft_ffn_up_ws0, draft_ffn_middle_ws0)
        mlp_output = pl.create_tensor([rows, 5120], dtype=pl.BF16)
        draft_tp_sum(partial, comm_data, comm_signals, mlp_output, rank, epoch_base + 3, rows, batch)
        residual_add(residual, mlp_output, running, 16, False)
        rms_norm(running, mtp_final_gamma, hidden0, 128)
        zero_tail(hidden0, counts, row_offsets, 5120)
        if batch != 1:
            selected = pl.create_tensor([draft_logit_rows, HIDDEN], dtype=pl.BF16)
            compact_hidden(hidden0, counts, row_offsets, selected, 1)
            linear_bf16(selected, lm_head, logits0, 124160, 5120)
    with pl.scope():
        if batch == 1:
            draft_top1_b1(hidden0, lm_head, counts, row_offsets, valid_r, decision0, rank)
        else:
            packed_greedy_inline(logits0, valid_r, decision0, rank, 4, coalesced_top1)
        if epoch_base == 0:
            draft_teacher_packet(hidden0, decision0, tail_rows, tails, packet0,
                                 "qwen_mtp3_teacher_return0")
    if num_steps > 1:
        if epoch_base == 0:
            agree_draft_token(packet0, proposal_tokens, proposal_scores, step_ids,
                              row_sequences, step_sequences, step_counts,
                              comm_data, comm_signals, rank, 0, epoch_base + 4, 1)
        else:
            agree_draft_token(decision0, proposal_tokens, proposal_scores, step_ids,
                              row_sequences, step_sequences, step_counts,
                              comm_data, comm_signals, rank, 0, epoch_base + 4, 0)
    else:
        if epoch_base == 0:
            draft_publish_local_proposal(packet0, proposal_tokens, proposal_scores, 0, 1,
                                         "qwen_mtp3_candidate_publish")
        else:
            draft_publish_local_proposal(decision0, proposal_tokens, proposal_scores, 0, 0,
                                         "qwen_mtp3_candidate_publish")
    if num_steps > 1:
        rows = pl.tensor.dim(step_ids, 0)
        with pl.scope():
            embedded = pl.create_tensor([rows, 5120], dtype=pl.BF16)
            embed(step_ids, embedding, step_sequences, embedded)
            normalized = pl.create_tensor([rows, 5120], dtype=pl.BF16)
            if rank == 0:
                rms_norm(embedded, mtp_embedding_gamma, normalized, 128)
            else:
                previous_hidden = pl.create_tensor([rows, 5120], dtype=pl.BF16)
                source_count1 = pl.tensor.dim(hidden0, 0)
                for worker in pl.spmd(64, name_hint="qwen_mtp3_resident_gather1"):
                    for row in pl.range(worker, rows, 64):
                        index = pl.read(step_source_rows, [row])
                        gather_value1 = pl.full([1, 5120], dtype=pl.BF16, value=0.0)
                        if index >= 0 and index < source_count1:
                            gather_value1 = pl.slice(hidden0, [1, 5120], [index, 0])
                        previous_hidden[row:row + 1, :] = gather_value1
                rms_norm(previous_hidden, mtp_hidden_gamma, normalized, 128)
            fc_partial = pl.create_tensor([rows, 5120], dtype=pl.FP32)
            linear_partial(normalized, mtp_fc, fc_partial, 5120, 5120)
            running = pl.create_tensor([rows, 5120], dtype=pl.BF16)
            draft_tp_sum(fc_partial, comm_data, comm_signals, running, rank, epoch_base + 5, rows, batch)
            rms_norm(running, mtp_input_gamma, normalized, 128)
            attention_partial = pl.create_tensor([rows, 5120], dtype=pl.FP32)
            with pl.scope():
                fa_qp1 = pl.create_tensor([rows, 6144], dtype=pl.BF16)
                fa_kp1 = pl.create_tensor([rows, 512], dtype=pl.BF16)
                fa_vp1 = pl.create_tensor([rows, 512], dtype=pl.BF16)
                fa_q1 = pl.create_tensor([rows, 3072], dtype=pl.BF16)
                fa_k1 = pl.create_tensor([rows, 512], dtype=pl.BF16)
                fa_g1 = pl.create_tensor([rows, 3072], dtype=pl.BF16)
                fa_att1 = pl.create_tensor([rows, 3072], dtype=pl.BF16)
                full_attention(normalized, mtp_q, mtp_k, mtp_v, mtp_q_gamma, mtp_k_gamma, mtp_out, cos_step1, sin_step1, step_counts, row_offsets, step_positions, slot_ids, block_tables, key_pool, value_pool, attention_partial, 16, 1,
                               fa_qp1, fa_kp1, fa_vp1, fa_q1, fa_k1, fa_g1, fa_att1)
            attention_output = pl.create_tensor([rows, 5120], dtype=pl.BF16)
            draft_tp_sum(attention_partial, comm_data, comm_signals, attention_output, rank, epoch_base + 6, rows, batch)
            residual = pl.create_tensor([rows, 5120], dtype=pl.BF16)
            residual_add(running, attention_output, residual, 16, False)
            rms_norm(residual, mtp_post_gamma, normalized, 128)
            partial = pl.create_tensor([rows, 5120], dtype=pl.FP32)
            with pl.scope():
                draft_ffn_gate_ws1 = pl.create_tensor([rows, 8704], dtype=pl.BF16)
                draft_ffn_up_ws1 = pl.create_tensor([rows, 8704], dtype=pl.BF16)
                draft_ffn_middle_ws1 = pl.create_tensor([rows, 8704], dtype=pl.BF16)
                mlp_partial(normalized, mtp_mlp_gate, mtp_mlp_up, mtp_mlp_down, partial,
                            draft_ffn_gate_ws1, draft_ffn_up_ws1, draft_ffn_middle_ws1)
            mlp_output = pl.create_tensor([rows, 5120], dtype=pl.BF16)
            draft_tp_sum(partial, comm_data, comm_signals, mlp_output, rank, epoch_base + 7, rows, batch)
            residual_add(residual, mlp_output, running, 16, False)
            rms_norm(running, mtp_final_gamma, hidden1, 128)
            zero_tail(hidden1, step_counts, row_offsets, 5120)
            if batch != 1:
                selected = pl.create_tensor([draft_logit_rows, HIDDEN], dtype=pl.BF16)
                compact_hidden(hidden1, step_counts, row_offsets, selected, 1)
                linear_bf16(selected, lm_head, logits1, 124160, 5120)
        with pl.scope():
            if batch == 1:
                draft_top1_b1(hidden1, lm_head, step_counts, row_offsets, valid_r, decision1, rank)
            else:
                packed_greedy_inline(logits1, valid_r, decision1, rank, 4, coalesced_top1)
            if epoch_base == 0:
                draft_teacher_packet(hidden1, decision1, tail_rows, tails, packet1,
                                     "qwen_mtp3_teacher_return1")
    if num_steps > 2:
        if epoch_base == 0:
            agree_draft_token(packet1, proposal_tokens, proposal_scores, step_ids2,
                              step_sequences, step_sequences2, step_counts2,
                              comm_data, comm_signals, rank, 1, epoch_base + 8, 1)
        else:
            agree_draft_token(decision1, proposal_tokens, proposal_scores, step_ids2,
                              step_sequences, step_sequences2, step_counts2,
                              comm_data, comm_signals, rank, 1, epoch_base + 8, 0)
    elif num_steps > 1:
        if epoch_base == 0:
            draft_publish_local_proposal(packet1, proposal_tokens, proposal_scores, 1, 1,
                                         "qwen_mtp3_candidate_publish_second")
        else:
            draft_publish_local_proposal(decision1, proposal_tokens, proposal_scores, 1, 0,
                                         "qwen_mtp3_candidate_publish_second")
    if num_steps > 2:
        rows = pl.tensor.dim(step_ids2, 0)
        with pl.scope():
            embedded2 = pl.create_tensor([rows, 5120], dtype=pl.BF16)
            embed(step_ids2, embedding, step_sequences2, embedded2)
            normalized2 = pl.create_tensor([rows, 5120], dtype=pl.BF16)
            if rank == 0:
                rms_norm(embedded2, mtp_embedding_gamma, normalized2, 128)
            else:
                previous_hidden2 = pl.create_tensor([rows, 5120], dtype=pl.BF16)
                source_count2 = pl.tensor.dim(hidden1, 0)
                for worker in pl.spmd(64, name_hint="qwen_mtp3_resident_gather2"):
                    for row in pl.range(worker, rows, 64):
                        index = pl.read(step_source_rows, [row])
                        gather_value2 = pl.full([1, 5120], dtype=pl.BF16, value=0.0)
                        if index >= 0 and index < source_count2:
                            gather_value2 = pl.slice(hidden1, [1, 5120], [index, 0])
                        previous_hidden2[row:row + 1, :] = gather_value2
                rms_norm(previous_hidden2, mtp_hidden_gamma, normalized2, 128)
            fc_partial2 = pl.create_tensor([rows, 5120], dtype=pl.FP32)
            linear_partial(normalized2, mtp_fc, fc_partial2, 5120, 5120)
            running2 = pl.create_tensor([rows, 5120], dtype=pl.BF16)
            draft_tp_sum(fc_partial2, comm_data, comm_signals, running2, rank, epoch_base + 9, rows, batch)
            rms_norm(running2, mtp_input_gamma, normalized2, 128)
            attention_partial2 = pl.create_tensor([rows, 5120], dtype=pl.FP32)
            with pl.scope():
                fa_qp2 = pl.create_tensor([rows, 6144], dtype=pl.BF16)
                fa_kp2 = pl.create_tensor([rows, 512], dtype=pl.BF16)
                fa_vp2 = pl.create_tensor([rows, 512], dtype=pl.BF16)
                fa_q2 = pl.create_tensor([rows, 3072], dtype=pl.BF16)
                fa_k2 = pl.create_tensor([rows, 512], dtype=pl.BF16)
                fa_g2 = pl.create_tensor([rows, 3072], dtype=pl.BF16)
                fa_att2 = pl.create_tensor([rows, 3072], dtype=pl.BF16)
                full_attention(normalized2, mtp_q, mtp_k, mtp_v, mtp_q_gamma, mtp_k_gamma, mtp_out, cos_step2, sin_step2, step_counts2, row_offsets, step_positions2, slot_ids, block_tables, key_pool, value_pool, attention_partial2, 16, 1,
                               fa_qp2, fa_kp2, fa_vp2, fa_q2, fa_k2, fa_g2, fa_att2)
            attention_output2 = pl.create_tensor([rows, 5120], dtype=pl.BF16)
            draft_tp_sum(attention_partial2, comm_data, comm_signals, attention_output2, rank, epoch_base + 10, rows, batch)
            residual2 = pl.create_tensor([rows, 5120], dtype=pl.BF16)
            residual_add(running2, attention_output2, residual2, 16, False)
            rms_norm(residual2, mtp_post_gamma, normalized2, 128)
            partial2 = pl.create_tensor([rows, 5120], dtype=pl.FP32)
            with pl.scope():
                draft_ffn_gate_ws2 = pl.create_tensor([rows, 8704], dtype=pl.BF16)
                draft_ffn_up_ws2 = pl.create_tensor([rows, 8704], dtype=pl.BF16)
                draft_ffn_middle_ws2 = pl.create_tensor([rows, 8704], dtype=pl.BF16)
                mlp_partial(normalized2, mtp_mlp_gate, mtp_mlp_up, mtp_mlp_down, partial2,
                            draft_ffn_gate_ws2, draft_ffn_up_ws2, draft_ffn_middle_ws2)
            mlp_output2 = pl.create_tensor([rows, 5120], dtype=pl.BF16)
            draft_tp_sum(partial2, comm_data, comm_signals, mlp_output2, rank, epoch_base + 11, rows, batch)
            residual_add(residual2, mlp_output2, running2, 16, False)
            rms_norm(running2, mtp_final_gamma, hidden2, 128)
            zero_tail(hidden2, step_counts2, row_offsets, 5120)
            if batch != 1:
                selected = pl.create_tensor([draft_logit_rows, HIDDEN], dtype=pl.BF16)
                compact_hidden(hidden2, step_counts2, row_offsets, selected, 1)
                linear_bf16(selected, lm_head, logits2, 124160, 5120)
        with pl.scope():
            if batch == 1:
                draft_top1_b1(hidden2, lm_head, step_counts2, row_offsets, valid_r, decision2, rank)
            else:
                packed_greedy_inline(logits2, valid_r, decision2, rank, 4, coalesced_top1)
            if epoch_base == 0:
                draft_teacher_packet(hidden2, decision2, tail_rows, tails, packet2,
                                     "qwen_mtp3_teacher_return2")
    if num_steps > 2:
        if epoch_base == 0:
            draft_publish_local_proposal(packet2, proposal_tokens, proposal_scores, 2, 1,
                                         "qwen_mtp3_candidate_publish_third")
        else:
            draft_publish_local_proposal(decision2, proposal_tokens, proposal_scores, 2, 0,
                                         "qwen_mtp3_candidate_publish_third")
    tp_finish(comm_signals, rank, pl.cast(epoch_base + num_steps * 4 - 1, pl.INT32))
    return (key_pool, value_pool, hidden2, logits2, tails, packet2)


@pl.jit(auto_scope=False)
def drafter_mtp3_fwd(
    row_shape: pl.Tensor[[R, 5120], pl.BF16],
    input_ids: pl.Tensor[[R], pl.INT32],
    previous_source: pl.Tensor[[SOURCE_ROWS, 5120], pl.BF16],
    source_rows: pl.Tensor[[R], pl.INT32],
    embedding: pl.Tensor[[248320, 5120], pl.BF16],
    lm_head: pl.Tensor[[124160, 5120], pl.BF16],
    mtp_fc: pl.Tensor[[5120, 5120], pl.BF16],
    mtp_embedding_gamma: pl.Tensor[[1, 5120], pl.FP32],
    mtp_hidden_gamma: pl.Tensor[[1, 5120], pl.FP32],
    mtp_final_gamma: pl.Tensor[[1, 5120], pl.FP32],
    mtp_input_gamma: pl.Tensor[[1, 5120], pl.FP32],
    mtp_post_gamma: pl.Tensor[[1, 5120], pl.FP32],
    mtp_q_gamma: pl.Tensor[[1, 256], pl.FP32],
    mtp_k_gamma: pl.Tensor[[1, 256], pl.FP32],
    mtp_q: pl.Tensor[[6144, 5120], pl.BF16],
    mtp_k: pl.Tensor[[512, 5120], pl.BF16],
    mtp_v: pl.Tensor[[512, 5120], pl.BF16],
    mtp_out: pl.Tensor[[5120, 3072], pl.BF16],
    mtp_mlp_gate: pl.Tensor[[8704, 5120], pl.BF16],
    mtp_mlp_up: pl.Tensor[[8704, 5120], pl.BF16],
    mtp_mlp_down: pl.Tensor[[5120, 8704], pl.BF16],
    counts: pl.Tensor[[B], pl.INT32],
    row_offsets: pl.Tensor[[B], pl.INT32],
    row_sequences: pl.Tensor[[R], pl.INT32],
    positions: pl.Tensor[[B], pl.INT32],
    slot_ids: pl.Tensor[[B], pl.INT32],
    cos: pl.Tensor[[R, 64], pl.BF16],
    sin: pl.Tensor[[R, 64], pl.BF16],
    cos_step1: pl.Tensor[[R, 64], pl.BF16],
    sin_step1: pl.Tensor[[R, 64], pl.BF16],
    cos_step2: pl.Tensor[[R, 64], pl.BF16],
    sin_step2: pl.Tensor[[R, 64], pl.BF16],
    block_tables: pl.Tensor[[32, TABLE], pl.INT32],
    decision_valid: pl.Tensor[[L], pl.INT32],
    tail_rows: pl.Tensor[[32], pl.INT32],
    comm_data: pld.DistributedTensor[[16384, 5120], pl.FP32],
    comm_signals: pld.DistributedTensor[[2, 1], pl.INT32],
    key_pool: pl.InOut[pl.Tensor[[17, 2, POOL, 128, 256], pl.BF16]],
    value_pool: pl.InOut[pl.Tensor[[17, 2, POOL, 128, 256], pl.BF16]],
    tails: pl.InOut[pl.Tensor[[32, 5120], pl.BF16]],
    proposal_tokens: pl.Out[pl.Tensor[[B, 3], pl.INT32]],
    proposal_scores: pl.Out[pl.Tensor[[B, 3], pl.FP32]],
    teacher_return: pl.Out[pl.Tensor[[TEACHER_RETURN_R, 16], pl.FP32]],
    rank: pl.Scalar[pl.INT32],
    num_steps: pl.Scalar[pl.INT32],
    compact_rows: pl.Scalar[pl.INT32],
):
    drafter_mtp3_body(
        row_shape, proposal_tokens, input_ids, previous_source, source_rows, embedding,
        lm_head, mtp_fc, mtp_embedding_gamma, mtp_hidden_gamma, mtp_final_gamma, mtp_input_gamma,
        mtp_post_gamma, mtp_q_gamma, mtp_k_gamma, mtp_q, mtp_k, mtp_v,
        mtp_out, mtp_mlp_gate, mtp_mlp_up, mtp_mlp_down, counts, row_offsets,
        row_sequences, positions, slot_ids, cos, sin, block_tables,
        key_pool, value_pool, comm_data, comm_signals, rank, decision_valid,
        tail_rows, tails, teacher_return, proposal_scores, num_steps, cos_step1,
        sin_step1, cos_step2, sin_step2, compact_rows, 0,
    )


@pl.jit.inline(auto_scope=False)
def prepare_fused_mtp3_inline(
    row_offsets: pl.Tensor[[B], pl.INT32],
    positions: pl.Tensor[[B], pl.INT32],
    slot_ids: pl.Tensor[[B], pl.INT32],
    cos_step1: pl.Tensor[[R, 64], pl.BF16],
    sin_step1: pl.Tensor[[R, 64], pl.BF16],
    cos_step2: pl.Tensor[[R, 64], pl.BF16],
    sin_step2: pl.Tensor[[R, 64], pl.BF16],
    cos_step3: pl.Tensor[[R, 64], pl.BF16],
    sin_step3: pl.Tensor[[R, 64], pl.BF16],
    accepted_counts: pl.Tensor[[B], pl.INT32],
    accepted_tokens: pl.Tensor[[B, 4], pl.INT32],
    draft_input_ids: pl.Tensor[[R], pl.INT32],
    draft_source_rows: pl.Tensor[[R], pl.INT32],
    draft_counts: pl.Tensor[[B], pl.INT32],
    draft_offsets: pl.Tensor[[B], pl.INT32],
    draft_sequences: pl.Tensor[[R], pl.INT32],
    draft_positions: pl.Tensor[[B], pl.INT32],
    draft_slots: pl.Tensor[[B], pl.INT32],
    draft_cos: pl.Tensor[[R, 64], pl.BF16],
    draft_sin: pl.Tensor[[R, 64], pl.BF16],
    draft_cos_step1: pl.Tensor[[R, 64], pl.BF16],
    draft_sin_step1: pl.Tensor[[R, 64], pl.BF16],
    draft_cos_step2: pl.Tensor[[R, 64], pl.BF16],
    draft_sin_step2: pl.Tensor[[R, 64], pl.BF16],
    draft_valid: pl.Tensor[[L], pl.INT32],
    draft_tail_rows: pl.Tensor[[32], pl.INT32],
):
    """Pack the target's accepted tokens as inputs to the next MTP3 round."""
    rows = pl.tensor.dim(cos_step1, 0)
    batch = pl.tensor.dim(accepted_counts, 0)
    with pl.spmd(1, name_hint="qwen_fused_mtp_prepare") as prepare:
        for row in pl.range(pl.tile.get_block_idx(), rows, 1):
            pl.write(draft_input_ids, [row], pl.cast(-1, pl.INT32))
            pl.write(draft_source_rows, [row], pl.cast(-1, pl.INT32))
            pl.write(draft_sequences, [row], pl.cast(-1, pl.INT32))
        for row in pl.range(pl.tensor.dim(draft_valid, 0)):
            pl.write(draft_valid, [row], pl.cast(0, pl.INT32))
        for slot in pl.range(pl.tile.get_block_idx(), 32, 1):
            pl.write(draft_tail_rows, [slot], pl.cast(-1, pl.INT32))
        for request in pl.range(pl.tile.get_block_idx(), batch, 1):
            pl.write(draft_counts, [request], pl.cast(0, pl.INT32))
            pl.write(draft_offsets, [request], pl.cast(request, pl.INT32))
            pl.write(draft_positions, [request], pl.cast(0, pl.INT32))
            pl.write(draft_slots, [request], pl.cast(-1, pl.INT32))
            accepted = pl.read(accepted_counts, [request])
            if accepted > 0 and accepted <= 4:
                source = pl.cast(pl.read(row_offsets, [request]) + accepted - 1, pl.INT32)
                token = pl.read(accepted_tokens, [request, accepted - 1])
                if token >= 0 and token < VOCAB:
                    pl.write(draft_input_ids, [request], token)
                    pl.write(draft_source_rows, [request], source)
                    pl.write(draft_counts, [request], pl.cast(1, pl.INT32))
                    pl.write(draft_sequences, [request], pl.cast(request, pl.INT32))
                    pl.write(draft_positions, [request], pl.read(positions, [request]) + accepted)
                    pl.write(draft_slots, [request], pl.read(slot_ids, [request]))
                    pl.write(draft_valid, [request * 4], pl.cast(1, pl.INT32))
    with pl.spmd(batch, name_hint="qwen_fused_mtp_rope", deps=[prepare]):
        request = pl.tile.get_block_idx()
        source = pl.read(draft_source_rows, [request])
        if source >= 0 and source < rows:
            draft_cos[request:request + 1, :] = pl.slice(cos_step1, [1, 64], [source, 0])
            draft_sin[request:request + 1, :] = pl.slice(sin_step1, [1, 64], [source, 0])
            draft_cos_step1[request:request + 1, :] = pl.slice(cos_step2, [1, 64], [source, 0])
            draft_sin_step1[request:request + 1, :] = pl.slice(sin_step2, [1, 64], [source, 0])
            draft_cos_step2[request:request + 1, :] = pl.slice(cos_step3, [1, 64], [source, 0])
            draft_sin_step2[request:request + 1, :] = pl.slice(sin_step3, [1, 64], [source, 0])


@pl.jit.inline(auto_scope=False)
def seed_drafter_accepted_cache(
    input_ids: pl.Tensor[[R], pl.INT32],
    hidden: pl.Tensor[[R, 5120], pl.BF16],
    embedding: pl.Tensor[[248320, 5120], pl.BF16],
    embedding_gamma: pl.Tensor[[1, 5120], pl.FP32],
    hidden_gamma: pl.Tensor[[1, 5120], pl.FP32],
    input_gamma: pl.Tensor[[1, 5120], pl.FP32],
    fc: pl.Tensor[[5120, 5120], pl.BF16],
    kw: pl.Tensor[[512, 5120], pl.BF16],
    vw: pl.Tensor[[512, 5120], pl.BF16],
    kgamma: pl.Tensor[[1, 256], pl.FP32],
    offsets: pl.Tensor[[B], pl.INT32],
    sequences: pl.Tensor[[R], pl.INT32],
    positions: pl.Tensor[[B], pl.INT32],
    slots: pl.Tensor[[B], pl.INT32],
    accepted: pl.Tensor[[B], pl.INT32],
    cos: pl.Tensor[[R, 64], pl.BF16],
    sin: pl.Tensor[[R, 64], pl.BF16],
    tables: pl.Tensor[[32, TABLE], pl.INT32],
    key_pool: pl.InOut[pl.Tensor[[17, 2, POOL, 128, 256], pl.BF16]],
    value_pool: pl.InOut[pl.Tensor[[17, 2, POOL, 128, 256], pl.BF16]],
    data: pld.DistributedTensor[[16384, 5120], pl.FP32],
    signals: pld.DistributedTensor[[2, 1], pl.INT32],
    rank: pl.Scalar[pl.INT32],
):
    """Refresh accepted history with the matching Target hidden states."""
    rows = pl.tensor.dim(input_ids, 0)
    batch = pl.tensor.dim(accepted, 0)
    seed_counts = pl.create_tensor([batch], dtype=pl.INT32)
    seed_positions = pl.create_tensor([batch], dtype=pl.INT32)
    with pl.spmd(1, name_hint="qwen_teacher_decode_metadata"):
        for request in pl.range(pl.tile.get_block_idx(), batch):
            pl.write(seed_counts, [request], pl.cast(pl.max(0, pl.read(accepted, [request]) - 1), pl.INT32))
            pl.write(seed_positions, [request], pl.cast(pl.read(positions, [request]) + 1, pl.INT32))

    normalized = pl.create_tensor([rows, 5120], dtype=pl.BF16)
    with pl.scope():
        teacher = pl.create_tensor([rows, 5120], dtype=pl.BF16)
        lanes = pl.min(rows, pl.system.available_aiv_count())
        with pl.spmd(lanes, name_hint="qwen_teacher_decode_input"):
            worker = pl.tile.get_block_idx()
            for row in pl.range(worker, rows, lanes):
                seq = pl.cast(pl.read(sequences, [row]), pl.INDEX)
                teacher_row = pl.full([1, 5120], dtype=pl.BF16, value=0.0)
                if seq >= 0:
                    offset = pl.read(offsets, [seq])
                    count = pl.read(seed_counts, [seq])
                    if row >= offset and row < offset + count:
                        if rank == 0:
                            token = pl.read(input_ids, [row + 1])
                            teacher_row = pl.slice(embedding, [1, 5120], [token, 0])
                        else:
                            teacher_row = pl.slice(hidden, [1, 5120], [row, 0])
                teacher[row:row + 1, :] = teacher_row
        if rank == 0:
            rms_norm(teacher, embedding_gamma, normalized, 128)
        else:
            rms_norm(teacher, hidden_gamma, normalized, 128)

    with pl.scope():
        partial = pl.create_tensor([rows, 5120], dtype=pl.FP32)
        running = pl.create_tensor([rows, 5120], dtype=pl.BF16)
        linear_partial(normalized, fc, partial, 5120, 5120)
        tp_sum_with_epilogue(partial, data, signals, running, rank, 1, rows, running,
                             add_residual=False, fuse_publish=False, clear_draft_tail=False, prefer_full_rows=0)
        rms_norm(running, input_gamma, normalized, 128)

    raw_keys = pl.create_tensor([rows, 512], dtype=pl.BF16)
    keys = pl.create_tensor([rows, 512], dtype=pl.BF16)
    values = pl.create_tensor([rows, 512], dtype=pl.BF16)
    linear_bf16(normalized, kw, raw_keys, 512, 5120)
    linear_bf16(normalized, vw, values, 512, 5120)
    with pl.spmd(rows // 16 * 2, name_hint="qwen_teacher_decode_rope"):
        index = pl.tile.get_block_idx()
        row = index // 2 * 16
        col = index % 2 * 256
        key = pl.slice(raw_keys, [16, 256], [row, col])
        c = pl.slice(cos, [16, 64], [row, 0])
        s = pl.slice(sin, [16, 64], [row, 0])
        keys[row:row + 16, col:col + 256] = norm_rope(key, kgamma, c, s)
    return write_kv(keys, values, seed_counts, offsets, seed_positions, slots, tables,
             key_pool, value_pool, 16, 0)


@pl.jit(auto_scope=False)
def seed_drafter_mixed_cache(
    input_ids: pl.Tensor[[R], pl.INT32],
    hidden: pl.Tensor[[R, 5120], pl.BF16],
    embedding: pl.Tensor[[248320, 5120], pl.BF16],
    embedding_gamma: pl.Tensor[[1, 5120], pl.FP32],
    hidden_gamma: pl.Tensor[[1, 5120], pl.FP32],
    input_gamma: pl.Tensor[[1, 5120], pl.FP32],
    fc: pl.Tensor[[5120, 5120], pl.BF16],
    kw: pl.Tensor[[512, 5120], pl.BF16],
    vw: pl.Tensor[[512, 5120], pl.BF16],
    kgamma: pl.Tensor[[1, 256], pl.FP32],
    counts: pl.Tensor[[B], pl.INT32],
    offsets: pl.Tensor[[B], pl.INT32],
    sequences: pl.Tensor[[R], pl.INT32],
    positions: pl.Tensor[[B], pl.INT32],
    slots: pl.Tensor[[B], pl.INT32],
    accepted: pl.Tensor[[B], pl.INT32],
    cos: pl.Tensor[[R, 64], pl.BF16],
    sin: pl.Tensor[[R, 64], pl.BF16],
    tables: pl.Tensor[[32, TABLE], pl.INT32],
    data: pld.DistributedTensor[[16384, 5120], pl.FP32],
    signals: pld.DistributedTensor[[2, 1], pl.INT32],
    tails: pl.InOut[pl.Tensor[[32, 5120], pl.BF16]],
    key_pool: pl.InOut[pl.Tensor[[17, 2, POOL, 128, 256], pl.BF16]],
    value_pool: pl.InOut[pl.Tensor[[17, 2, POOL, 128, 256], pl.BF16]],
    rank: pl.Scalar[pl.INT32],
    mode: pl.Scalar[pl.INT32],
):
    """Store committed prompt and decode history with the matching Target hidden."""
    rows = pl.tensor.dim(input_ids, 0)
    batch = pl.tensor.dim(counts, 0)
    with pl.scope():
        seed_counts = pl.create_tensor([batch], dtype=pl.INT32)
        seed_offsets = pl.create_tensor([batch], dtype=pl.INT32)
        seed_positions = pl.create_tensor([batch], dtype=pl.INT32)
        with pl.spmd(1, name_hint="qwen_teacher_prefill_metadata"):
            for meta_seq in pl.range(pl.tile.get_block_idx(), batch):
                meta_count = pl.read(counts, [meta_seq])
                meta_offset = pl.read(offsets, [meta_seq])
                meta_position = pl.read(positions, [meta_seq])
                seed_count = pl.cast(0, pl.INT32)
                meta_first = pl.cast(0, pl.INT32)
                if meta_count > 0:
                    if mode == 0 or pl.read(accepted, [meta_seq]) < 0:
                        if meta_position == 0:
                            meta_first = pl.cast(1, pl.INT32)
                        seed_count = pl.cast(meta_count - meta_first, pl.INT32)
                    else:
                        # The preceding target row predicts this accepted input.
                        # The final bonus token is stored by the main drafter.
                        meta_first = pl.cast(1, pl.INT32)
                        seed_count = pl.cast(pl.max(pl.read(accepted, [meta_seq]) - 1, 0), pl.INT32)
                pl.write(seed_counts, [meta_seq], seed_count)
                pl.write(seed_offsets, [meta_seq], pl.cast(meta_offset + meta_first, pl.INT32))
                pl.write(seed_positions, [meta_seq], pl.cast(meta_position + meta_first, pl.INT32))

        normalized = pl.create_tensor([rows, 5120], dtype=pl.BF16)
        with pl.scope():
            teacher_source = pl.create_tensor([rows, 5120], dtype=pl.BF16)
            lanes = pl.system.available_aiv_count()
            with pl.spmd(lanes, name_hint="qwen_teacher_prefill_input"):
                worker = pl.tile.get_block_idx()
                for row in pl.range(worker, rows, lanes):
                    seq = pl.cast(pl.read(sequences, [row]), pl.INDEX)
                    teacher_input = pl.full([1, 5120], dtype=pl.BF16, value=0.0)
                    if seq >= 0:
                        start = pl.read(seed_offsets, [seq])
                        count = pl.read(seed_counts, [seq])
                        if row >= start and row < start + count:
                            if rank == 0:
                                token = pl.read(input_ids, [row])
                                teacher_input = pl.slice(embedding, [1, 5120], [token, 0])
                            else:
                                offset = pl.read(offsets, [seq])
                                if row > offset:
                                    teacher_input = pl.slice(hidden, [1, 5120], [row - 1, 0])
                                else:
                                    slot = pl.read(slots, [seq])
                                    teacher_input = pl.slice(tails, [1, 5120], [slot, 0])
                    teacher_source[row:row + 1, :] = teacher_input
            if rank == 0:
                rms_norm(teacher_source, embedding_gamma, normalized, 128)
            else:
                rms_norm(teacher_source, hidden_gamma, normalized, 128)
        with pl.scope():
            partial = pl.create_tensor([rows, 5120], dtype=pl.FP32)
            running = pl.create_tensor([rows, 5120], dtype=pl.BF16)
            linear_partial(normalized, fc, partial, 5120, 5120)
            tp_sum_with_epilogue(partial, data, signals, running, rank, 1, rows, running,
                                 add_residual=False, fuse_publish=False, clear_draft_tail=False, prefer_full_rows=0)
            rms_norm(running, input_gamma, normalized, 128)
            tp_finish(signals, rank, 1)
        raw_k = pl.create_tensor([rows, 512], dtype=pl.BF16)
        k = pl.create_tensor([rows, 512], dtype=pl.BF16)
        v = pl.create_tensor([rows, 512], dtype=pl.BF16)
        linear_bf16(normalized, kw, raw_k, 512, 5120)
        linear_bf16(normalized, vw, v, 512, 5120)
        tasks = rows // 16 * 2
        workers = pl.min(tasks, pl.system.available_aiv_count())
        with pl.spmd(workers, name_hint="qwen_teacher_prefill_k_rope"):
            for index in pl.range(pl.tile.get_block_idx(), tasks, workers):
                row = index // 2 * 16
                col = index % 2 * 256
                key = pl.slice(raw_k, [16, 256], [row, col])
                c = pl.slice(cos, [16, 64], [row, 0])
                s = pl.slice(sin, [16, 64], [row, 0])
                k[row:row + 16, col:col + 256] = norm_rope(key, kgamma, c, s)
        write_kv_prefill(k, v, seed_counts, seed_offsets, seed_positions, slots,
                         tables, key_pool, value_pool, 16, 0)
        with pl.spmd(batch, name_hint="qwen_teacher_prefill_save_tail"):
            tail_seq = pl.tile.get_block_idx()
            tail_count = pl.read(counts, [tail_seq])
            if tail_count > 0:
                if mode == 0 or pl.read(accepted, [tail_seq]) < 0:
                    tail_row = pl.cast(pl.read(offsets, [tail_seq]) + tail_count - 1, pl.INDEX)
                    tail_slot = pl.read(slots, [tail_seq])
                    tails[tail_slot:tail_slot + 1, :] = pl.slice(hidden, [1, 5120], [tail_row, 0])


@pl.jit.inline(auto_scope=False)
def draft_after_verify_body(
    input_ids: pl.Tensor[[R], pl.INT32],
    hidden: pl.Tensor[[R, 5120], pl.BF16],
    proposal_tokens: pl.Out[pl.Tensor[[B, 3], pl.INT32]],
    proposal_scores: pl.Out[pl.Tensor[[B, 3], pl.FP32]],
    embedding: pl.Tensor[[248320, 5120], pl.BF16],
    lm_head: pl.Tensor[[124160, 5120], pl.BF16],
    mtp_fc: pl.Tensor[[5120, 5120], pl.BF16],
    mtp_embedding_gamma: pl.Tensor[[1, 5120], pl.FP32],
    mtp_hidden_gamma: pl.Tensor[[1, 5120], pl.FP32],
    mtp_final_gamma: pl.Tensor[[1, 5120], pl.FP32],
    mtp_input_gamma: pl.Tensor[[1, 5120], pl.FP32],
    mtp_post_gamma: pl.Tensor[[1, 5120], pl.FP32],
    mtp_q_gamma: pl.Tensor[[1, 256], pl.FP32],
    mtp_k_gamma: pl.Tensor[[1, 256], pl.FP32],
    mtp_q: pl.Tensor[[6144, 5120], pl.BF16],
    mtp_k: pl.Tensor[[512, 5120], pl.BF16],
    mtp_v: pl.Tensor[[512, 5120], pl.BF16],
    mtp_out: pl.Tensor[[5120, 3072], pl.BF16],
    mtp_mlp_gate: pl.Tensor[[8704, 5120], pl.BF16],
    mtp_mlp_up: pl.Tensor[[8704, 5120], pl.BF16],
    mtp_mlp_down: pl.Tensor[[5120, 8704], pl.BF16],
    row_offsets: pl.Tensor[[B], pl.INT32],
    row_sequences: pl.Tensor[[R], pl.INT32],
    positions: pl.Tensor[[B], pl.INT32],
    slot_ids: pl.Tensor[[B], pl.INT32],
    accepted_counts: pl.Tensor[[B], pl.INT32],
    accepted_tokens: pl.Tensor[[B, 4], pl.INT32],
    block_tables: pl.Tensor[[32, TABLE], pl.INT32],
    key_pool: pl.InOut[pl.Tensor[[17, 2, POOL, 128, 256], pl.BF16]],
    value_pool: pl.InOut[pl.Tensor[[17, 2, POOL, 128, 256], pl.BF16]],
    tails: pl.InOut[pl.Tensor[[32, 5120], pl.BF16]],
    cos_step1: pl.Tensor[[R, 64], pl.BF16],
    sin_step1: pl.Tensor[[R, 64], pl.BF16],
    cos_step2: pl.Tensor[[R, 64], pl.BF16],
    sin_step2: pl.Tensor[[R, 64], pl.BF16],
    cos_step3: pl.Tensor[[R, 64], pl.BF16],
    sin_step3: pl.Tensor[[R, 64], pl.BF16],
    comm_data: pld.DistributedTensor[[16384, 5120], pl.FP32],
    comm_signals: pld.DistributedTensor[[2, 1], pl.INT32],
    rank: pl.Scalar[pl.INT32],
):
    draft_input_ids = pl.create_tensor([DECISION_ROWS], dtype=pl.INT32)
    draft_source_rows = pl.create_tensor([DECISION_ROWS], dtype=pl.INT32)
    draft_counts = pl.create_tensor([SLOTS], dtype=pl.INT32)
    draft_offsets = pl.create_tensor([SLOTS], dtype=pl.INT32)
    draft_sequences = pl.create_tensor([DECISION_ROWS], dtype=pl.INT32)
    draft_positions = pl.create_tensor([SLOTS], dtype=pl.INT32)
    draft_slots = pl.create_tensor([SLOTS], dtype=pl.INT32)
    draft_valid = pl.create_tensor([DECISION_ROWS], dtype=pl.INT32)
    draft_tail_rows = pl.create_tensor([SLOTS], dtype=pl.INT32)
    draft_cos = pl.create_tensor([DECISION_ROWS, 64], dtype=pl.BF16)
    draft_sin = pl.create_tensor([DECISION_ROWS, 64], dtype=pl.BF16)
    draft_cos_step1 = pl.create_tensor([DECISION_ROWS, 64], dtype=pl.BF16)
    draft_sin_step1 = pl.create_tensor([DECISION_ROWS, 64], dtype=pl.BF16)
    draft_cos_step2 = pl.create_tensor([DECISION_ROWS, 64], dtype=pl.BF16)
    draft_sin_step2 = pl.create_tensor([DECISION_ROWS, 64], dtype=pl.BF16)
    teacher_return = pl.create_tensor([FUSED_TEACHER_ROWS, 16], dtype=pl.FP32)
    prepare_fused_mtp3_inline(
        row_offsets, positions, slot_ids, cos_step1, sin_step1, cos_step2,
        sin_step2, cos_step3, sin_step3, accepted_counts, accepted_tokens, draft_input_ids,
        draft_source_rows, draft_counts, draft_offsets, draft_sequences, draft_positions, draft_slots,
        draft_cos, draft_sin, draft_cos_step1, draft_sin_step1, draft_cos_step2, draft_sin_step2,
        draft_valid, draft_tail_rows,
    )
    # History seeding owns the first TP epoch. The drafter continues from that release.
    key_pool, value_pool = seed_drafter_accepted_cache(
        input_ids, hidden, embedding, mtp_embedding_gamma, mtp_hidden_gamma, mtp_input_gamma,
        mtp_fc, mtp_k, mtp_v, mtp_k_gamma, row_offsets, row_sequences,
        positions, slot_ids, accepted_counts, cos_step1, sin_step1, block_tables,
        key_pool, value_pool, comm_data, comm_signals, rank,
    )
    drafter_mtp3_body(
        hidden, proposal_tokens, draft_input_ids, hidden, draft_source_rows, embedding,
        lm_head, mtp_fc, mtp_embedding_gamma, mtp_hidden_gamma, mtp_final_gamma, mtp_input_gamma,
        mtp_post_gamma, mtp_q_gamma, mtp_k_gamma, mtp_q, mtp_k, mtp_v,
        mtp_out, mtp_mlp_gate, mtp_mlp_up, mtp_mlp_down, draft_counts, draft_offsets,
        draft_sequences, draft_positions, draft_slots, draft_cos, draft_sin, block_tables,
        key_pool, value_pool, comm_data, comm_signals, rank, draft_valid,
        draft_tail_rows, tails, teacher_return, proposal_scores, 3, draft_cos_step1,
        draft_sin_step1, draft_cos_step2, draft_sin_step2, 1, 1,
    )


@pl.jit.host
def drafter_mtp3_host(
    row_shape: pl.Tensor[[2, R, 5120], pl.BF16],
    input_ids: pl.Tensor[[2, R], pl.INT32],
    previous_source: pl.Tensor[[2, SOURCE_ROWS, 5120], pl.BF16],
    source_rows: pl.Tensor[[2, R], pl.INT32],
    embedding: pl.Tensor[[2, 248320, 5120], pl.BF16],
    lm_head: pl.Tensor[[2, 124160, 5120], pl.BF16],
    mtp_fc: pl.Tensor[[2, 5120, 5120], pl.BF16],
    mtp_embedding_gamma: pl.Tensor[[2, 1, 5120], pl.FP32],
    mtp_hidden_gamma: pl.Tensor[[2, 1, 5120], pl.FP32],
    mtp_final_gamma: pl.Tensor[[2, 1, 5120], pl.FP32],
    mtp_input_gamma: pl.Tensor[[2, 1, 5120], pl.FP32],
    mtp_post_gamma: pl.Tensor[[2, 1, 5120], pl.FP32],
    mtp_q_gamma: pl.Tensor[[2, 1, 256], pl.FP32],
    mtp_k_gamma: pl.Tensor[[2, 1, 256], pl.FP32],
    mtp_q: pl.Tensor[[2, 6144, 5120], pl.BF16],
    mtp_k: pl.Tensor[[2, 512, 5120], pl.BF16],
    mtp_v: pl.Tensor[[2, 512, 5120], pl.BF16],
    mtp_out: pl.Tensor[[2, 5120, 3072], pl.BF16],
    mtp_mlp_gate: pl.Tensor[[2, 8704, 5120], pl.BF16],
    mtp_mlp_up: pl.Tensor[[2, 8704, 5120], pl.BF16],
    mtp_mlp_down: pl.Tensor[[2, 5120, 8704], pl.BF16],
    counts: pl.Tensor[[2, B], pl.INT32],
    row_offsets: pl.Tensor[[2, B], pl.INT32],
    row_sequences: pl.Tensor[[2, R], pl.INT32],
    positions: pl.Tensor[[2, B], pl.INT32],
    slot_ids: pl.Tensor[[2, B], pl.INT32],
    cos: pl.Tensor[[2, R, 64], pl.BF16],
    sin: pl.Tensor[[2, R, 64], pl.BF16],
    cos_step1: pl.Tensor[[2, R, 64], pl.BF16],
    sin_step1: pl.Tensor[[2, R, 64], pl.BF16],
    cos_step2: pl.Tensor[[2, R, 64], pl.BF16],
    sin_step2: pl.Tensor[[2, R, 64], pl.BF16],
    block_tables: pl.Tensor[[2, 32, TABLE], pl.INT32],
    decision_valid: pl.Tensor[[2, L], pl.INT32],
    tail_rows: pl.Tensor[[2, 32], pl.INT32],
    key_pool: pl.InOut[pl.Tensor[[2, 17, 2, POOL, 128, 256], pl.BF16]],
    value_pool: pl.InOut[pl.Tensor[[2, 17, 2, POOL, 128, 256], pl.BF16]],
    tails: pl.InOut[pl.Tensor[[2, 32, 5120], pl.BF16]],
    proposal_tokens: pl.Out[pl.Tensor[[2, B, 3], pl.INT32]],
    proposal_scores: pl.Out[pl.Tensor[[2, B, 3], pl.FP32]],
    teacher_return: pl.Out[pl.Tensor[[2, TEACHER_RETURN_R, 16], pl.FP32]],
    num_steps: pl.Scalar[pl.INT32],
):
    data_buffer = pld.alloc_window_buffer([16384, 5120], dtype=pl.FP32)
    signal_buffer = pld.alloc_window_buffer([2, 1], dtype=pl.INT32)
    for rank in pl.range(2):
        data = pld.window(data_buffer, [16384, 5120], dtype=pl.FP32)
        signal = pld.window(signal_buffer, [2, 1], dtype=pl.INT32)
        drafter_mtp3_fwd(
            row_shape[rank], input_ids[rank], previous_source[rank], source_rows[rank],
            embedding[rank], lm_head[rank], mtp_fc[rank], mtp_embedding_gamma[rank],
            mtp_hidden_gamma[rank], mtp_final_gamma[rank], mtp_input_gamma[rank],
            mtp_post_gamma[rank], mtp_q_gamma[rank], mtp_k_gamma[rank], mtp_q[rank],
            mtp_k[rank], mtp_v[rank], mtp_out[rank], mtp_mlp_gate[rank], mtp_mlp_up[rank],
            mtp_mlp_down[rank], counts[rank], row_offsets[rank], row_sequences[rank],
            positions[rank], slot_ids[rank], cos[rank], sin[rank], cos_step1[rank],
            sin_step1[rank], cos_step2[rank], sin_step2[rank], block_tables[rank],
            decision_valid[rank], tail_rows[rank], data, signal, key_pool[rank],
            value_pool[rank], tails[rank], proposal_tokens[rank], proposal_scores[rank],
            teacher_return[rank], rank, num_steps, 0, device=rank,
        )


def _mtp_rms_norm(x, gamma):
    import torch

    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    return (xf * inv * gamma.float()).to(torch.bfloat16)


def _mtp_norm_rope(raw, gamma, cos, sin):
    import torch

    a = raw.float()
    inv = torch.rsqrt(a.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    normed = (a * inv * gamma.float()).to(torch.bfloat16)
    x = normed[..., :32].float()
    y = normed[..., 32:64].float()
    c0, c1 = cos[..., :32].float(), cos[..., 32:64].float()
    s0, s1 = sin[..., :32].float(), sin[..., 32:64].float()
    r0 = ((x * c0).to(torch.bfloat16).float() - (y * s0).to(torch.bfloat16).float()).to(torch.bfloat16)
    r1 = ((y * c1).to(torch.bfloat16).float() + (x * s1).to(torch.bfloat16).float()).to(torch.bfloat16)
    return torch.cat([r0, r1, normed[..., 64:]], dim=-1)


def _mtp_step_hidden_ref(tensors, tok_id: int, prev_hidden, pos: int, cos_row, sin_row,
                         key_pool, value_pool, block_tables):
    """Run one TP2 MTP3 layer for a single active token and return hidden [1, 5120] BF16."""
    import math
    import torch
    import torch.nn.functional as F

    # Rank 0 embeds token; rank 1 consumes previous hidden.
    emb_norm = _mtp_rms_norm(tensors["embedding"][0, tok_id : tok_id + 1], tensors["mtp_embedding_gamma"][0])
    hid_norm = _mtp_rms_norm(prev_hidden, tensors["mtp_hidden_gamma"][1])
    fc_sum = (
        emb_norm.float() @ tensors["mtp_fc"][0].float().T
        + hid_norm.float() @ tensors["mtp_fc"][1].float().T
    ).to(torch.bfloat16)
    norm1 = _mtp_rms_norm(fc_sum, tensors["mtp_input_gamma"][0])

    attn_sum = torch.zeros((1, HIDDEN), dtype=torch.float32)
    scale = 1.0 / math.sqrt(256.0)
    blk = int(block_tables[0, 0, pos // 128].item())
    idx = pos % 128
    for r in range(2):
        qp = (norm1.float() @ tensors["mtp_q"][r].float().T).to(torch.bfloat16).view(1, 12, 512)
        kp = (norm1.float() @ tensors["mtp_k"][r].float().T).to(torch.bfloat16).view(1, 2, 256)
        vp = (norm1.float() @ tensors["mtp_v"][r].float().T).to(torch.bfloat16).view(1, 2, 256)
        q_rot = _mtp_norm_rope(qp[:, :, :256], tensors["mtp_q_gamma"][r, 0], cos_row, sin_row)
        k_rot = _mtp_norm_rope(kp, tensors["mtp_k_gamma"][r, 0], cos_row, sin_row)
        gate_in = qp[:, :, 256:].float()
        for kh in range(2):
            key_pool[r, 16, kh, blk, idx].copy_(k_rot[0, kh])
            value_pool[r, 16, kh, blk, idx].copy_(vp[0, kh])
        # minimum_position = 1 in drafter full_attention
        pages = [int(block_tables[r, 0, b].item()) for b in range((pos + 1 + 127) // 128)]
        k_hist = torch.cat([key_pool[r, 16, :, p] for p in pages], dim=1)[:, 1 : pos + 1, :].float()
        v_hist = torch.cat([value_pool[r, 16, :, p] for p in pages], dim=1)[:, 1 : pos + 1, :].float()
        att = torch.empty((1, 12, 256), dtype=torch.bfloat16)
        for h in range(12):
            kh = h // 6
            scores = (q_rot[:, h].float() @ k_hist[kh].T) * scale
            probs = torch.softmax(scores, dim=-1)
            ctx = (probs @ v_hist[kh]).to(torch.bfloat16).float()
            g = torch.sigmoid(gate_in[:, h]).to(torch.bfloat16).float()
            att[:, h] = (ctx * g).to(torch.bfloat16)
        attn_sum += att.view(1, 3072).float() @ tensors["mtp_out"][r].float().T

    residual = (fc_sum.float() + attn_sum.to(torch.bfloat16).float()).to(torch.bfloat16)
    norm2 = _mtp_rms_norm(residual, tensors["mtp_post_gamma"][0])
    mlp_sum = torch.zeros((1, HIDDEN), dtype=torch.float32)
    for r in range(2):
        g = (norm2.float() @ tensors["mtp_mlp_gate"][r].float().T).to(torch.bfloat16).float()
        u = (norm2.float() @ tensors["mtp_mlp_up"][r].float().T).to(torch.bfloat16).float()
        mid = (F.silu(g).to(torch.bfloat16).float() * u).to(torch.bfloat16).float()
        mlp_sum += mid @ tensors["mtp_mlp_down"][r].float().T
    running2 = (residual.float() + mlp_sum.to(torch.bfloat16).float()).to(torch.bfloat16)
    return _mtp_rms_norm(running2, tensors["mtp_final_gamma"][0])


def _make_rope_row(pos: int):
    import torch

    freqs = 1.0 / (10000.0 ** (torch.arange(0, 32, dtype=torch.float32) / 32.0))
    angles = float(pos) * freqs
    c = torch.cat([torch.cos(angles), torch.cos(angles)], dim=-1).to(torch.bfloat16)
    s = torch.cat([torch.sin(angles), torch.sin(angles)], dim=-1).to(torch.bfloat16)
    return c, s


def build_mtp_specs():
    import torch
    from golden import ScalarSpec, TensorSpec

    rows = 16
    pool = 4
    table_len = 8
    start_pos = 4
    init_token = 123

    gen = torch.Generator().manual_seed(1001)
    # Build banded embedding once, replicate across ranks (rank 0 reads it).
    emb_single = torch.empty(248320, HIDDEN, dtype=torch.bfloat16)
    for r0 in range(0, 248320, 16384):
        cnt = min(16384, 248320 - r0)
        emb_single[r0 : r0 + cnt] = (torch.randn(cnt, HIDDEN, generator=gen) * 0.1).to(torch.bfloat16)
    embedding = emb_single.unsqueeze(0).repeat(2, 1, 1).contiguous()

    # Build banded lm_head shards across TP2.
    lm_head = torch.empty(2, TP_VOCAB, HIDDEN, dtype=torch.bfloat16)
    for r in range(2):
        for r0 in range(0, TP_VOCAB, 16384):
            cnt = min(16384, TP_VOCAB - r0)
            lm_head[r, r0 : r0 + cnt] = (torch.randn(cnt, HIDDEN, generator=gen) * 0.01).to(torch.bfloat16)

    def rep_gamma(shape, seed_off):
        g = torch.Generator().manual_seed(1010 + seed_off)
        base = 1.0 + 0.05 * torch.randn(*shape, generator=g)
        return base.unsqueeze(0).repeat(2, *([1] * len(shape))).contiguous()

    def sharded_bf16(shape, scale, seed_off):
        g = torch.Generator().manual_seed(1020 + seed_off)
        return (torch.randn(2, *shape, generator=g) * scale).to(torch.bfloat16)

    mtp_fc = sharded_bf16((HIDDEN, HIDDEN), 0.02, 1)
    mtp_embedding_gamma = rep_gamma((1, HIDDEN), 2)
    mtp_hidden_gamma = rep_gamma((1, HIDDEN), 3)
    mtp_final_gamma = rep_gamma((1, HIDDEN), 4)
    mtp_input_gamma = rep_gamma((1, HIDDEN), 5)
    mtp_post_gamma = rep_gamma((1, HIDDEN), 6)
    mtp_q_gamma = rep_gamma((1, 256), 7)
    mtp_k_gamma = rep_gamma((1, 256), 8)
    mtp_q = sharded_bf16((6144, HIDDEN), 0.02, 9)
    mtp_k = sharded_bf16((512, HIDDEN), 0.02, 10)
    mtp_v = sharded_bf16((512, HIDDEN), 0.02, 11)
    mtp_out = sharded_bf16((HIDDEN, 3072), 0.02, 12)
    mtp_mlp_gate = sharded_bf16((8704, HIDDEN), 0.02, 13)
    mtp_mlp_up = sharded_bf16((8704, HIDDEN), 0.02, 14)
    mtp_mlp_down = sharded_bf16((HIDDEN, 8704), 0.02, 15)

    prev_src_single = (torch.randn(rows, HIDDEN, generator=gen) * 0.25).to(torch.bfloat16)
    previous_source = prev_src_single.unsqueeze(0).repeat(2, 1, 1).contiguous()
    row_shape = torch.zeros((2, rows, HIDDEN), dtype=torch.bfloat16)

    input_ids = torch.full((2, rows), -1, dtype=torch.int32)
    input_ids[:, 0] = init_token
    source_rows = torch.full((2, rows), -1, dtype=torch.int32)
    source_rows[:, 0] = 0
    counts = torch.ones((2, 1), dtype=torch.int32)
    row_offsets = torch.zeros((2, 1), dtype=torch.int32)
    row_sequences = torch.full((2, rows), -1, dtype=torch.int32)
    row_sequences[:, 0] = 0
    positions = torch.full((2, 1), start_pos, dtype=torch.int32)
    slot_ids = torch.zeros((2, 1), dtype=torch.int32)
    block_tables = torch.zeros((2, 32, table_len), dtype=torch.int32)
    block_tables[:, 0, 0] = 1
    decision_valid = torch.zeros((2, 16), dtype=torch.int32)
    decision_valid[:, 0] = 1
    tail_rows = torch.full((2, 32), -1, dtype=torch.int32)
    tail_rows[:, 0] = 0

    def rope_tensor(pos_val):
        c_row, s_row = _make_rope_row(pos_val)
        c = torch.zeros((2, rows, 64), dtype=torch.bfloat16)
        s = torch.zeros((2, rows, 64), dtype=torch.bfloat16)
        c[:, 0] = c_row
        s[:, 0] = s_row
        return c, s

    cos, sin = rope_tensor(start_pos)
    cos_step1, sin_step1 = rope_tensor(start_pos + 1)
    cos_step2, sin_step2 = rope_tensor(start_pos + 2)

    key_pool = torch.zeros((2, 17, 2, pool, 128, 256), dtype=torch.bfloat16)
    value_pool = torch.zeros((2, 17, 2, pool, 128, 256), dtype=torch.bfloat16)
    # Seed committed history positions 1..start_pos-1 in layer 16 page 1.
    key_pool[:, 16, :, 1, 1:start_pos] = (torch.randn(2, 2, start_pos - 1, 256, generator=gen) * 0.2).to(torch.bfloat16)
    value_pool[:, 16, :, 1, 1:start_pos] = (torch.randn(2, 2, start_pos - 1, 256, generator=gen) * 0.2).to(torch.bfloat16)
    tails = torch.zeros((2, 32, HIDDEN), dtype=torch.bfloat16)

    # Plant clear LM-head peaks along the 3-step trajectory so rank 0 wins step 0,
    # rank 1 wins step 1 (exercising cross-rank agreement), and both ranks have
    # distinct unambiguous local winners at step 2.
    probe = dict(
        embedding=embedding, mtp_fc=mtp_fc, mtp_embedding_gamma=mtp_embedding_gamma,
        mtp_hidden_gamma=mtp_hidden_gamma, mtp_final_gamma=mtp_final_gamma,
        mtp_input_gamma=mtp_input_gamma, mtp_post_gamma=mtp_post_gamma,
        mtp_q_gamma=mtp_q_gamma, mtp_k_gamma=mtp_k_gamma, mtp_q=mtp_q, mtp_k=mtp_k,
        mtp_v=mtp_v, mtp_out=mtp_out, mtp_mlp_gate=mtp_mlp_gate, mtp_mlp_up=mtp_mlp_up,
        mtp_mlp_down=mtp_mlp_down,
    )
    kp_tmp = key_pool.clone()
    vp_tmp = value_pool.clone()
    h0 = _mtp_step_hidden_ref(probe, init_token, previous_source[1, 0:1], start_pos,
                              cos[0, 0:1].unsqueeze(1), sin[0, 0:1].unsqueeze(1),
                              kp_tmp, vp_tmp, block_tables)
    tok0_local = 1001  # rank 0 winner -> global 1001
    lm_head[0, tok0_local] = (h0[0].float() * 0.25).to(torch.bfloat16)
    h1 = _mtp_step_hidden_ref(probe, tok0_local, h0, start_pos + 1,
                              cos_step1[0, 0:1].unsqueeze(1), sin_step1[0, 0:1].unsqueeze(1),
                              kp_tmp, vp_tmp, block_tables)
    tok1_local = 2002  # rank 1 winner -> global TP_VOCAB + 2002
    lm_head[1, tok1_local] = (h1[0].float() * 0.25).to(torch.bfloat16)
    h2 = _mtp_step_hidden_ref(probe, TP_VOCAB + tok1_local, h1, start_pos + 2,
                              cos_step2[0, 0:1].unsqueeze(1), sin_step2[0, 0:1].unsqueeze(1),
                              kp_tmp, vp_tmp, block_tables)
    lm_head[0, 3003] = (h2[0].float() * 0.25).to(torch.bfloat16)
    lm_head[1, 4004] = (h2[0].float() * 0.25).to(torch.bfloat16)

    return [
        TensorSpec("row_shape", [2, rows, HIDDEN], torch.bfloat16, init_value=row_shape),
        TensorSpec("input_ids", [2, rows], torch.int32, init_value=input_ids),
        TensorSpec("previous_source", [2, rows, HIDDEN], torch.bfloat16, init_value=previous_source),
        TensorSpec("source_rows", [2, rows], torch.int32, init_value=source_rows),
        TensorSpec("embedding", [2, 248320, HIDDEN], torch.bfloat16, init_value=embedding),
        TensorSpec("lm_head", [2, TP_VOCAB, HIDDEN], torch.bfloat16, init_value=lm_head),
        TensorSpec("mtp_fc", [2, HIDDEN, HIDDEN], torch.bfloat16, init_value=mtp_fc),
        TensorSpec("mtp_embedding_gamma", [2, 1, HIDDEN], torch.float32, init_value=mtp_embedding_gamma),
        TensorSpec("mtp_hidden_gamma", [2, 1, HIDDEN], torch.float32, init_value=mtp_hidden_gamma),
        TensorSpec("mtp_final_gamma", [2, 1, HIDDEN], torch.float32, init_value=mtp_final_gamma),
        TensorSpec("mtp_input_gamma", [2, 1, HIDDEN], torch.float32, init_value=mtp_input_gamma),
        TensorSpec("mtp_post_gamma", [2, 1, HIDDEN], torch.float32, init_value=mtp_post_gamma),
        TensorSpec("mtp_q_gamma", [2, 1, 256], torch.float32, init_value=mtp_q_gamma),
        TensorSpec("mtp_k_gamma", [2, 1, 256], torch.float32, init_value=mtp_k_gamma),
        TensorSpec("mtp_q", [2, 6144, HIDDEN], torch.bfloat16, init_value=mtp_q),
        TensorSpec("mtp_k", [2, 512, HIDDEN], torch.bfloat16, init_value=mtp_k),
        TensorSpec("mtp_v", [2, 512, HIDDEN], torch.bfloat16, init_value=mtp_v),
        TensorSpec("mtp_out", [2, HIDDEN, 3072], torch.bfloat16, init_value=mtp_out),
        TensorSpec("mtp_mlp_gate", [2, 8704, HIDDEN], torch.bfloat16, init_value=mtp_mlp_gate),
        TensorSpec("mtp_mlp_up", [2, 8704, HIDDEN], torch.bfloat16, init_value=mtp_mlp_up),
        TensorSpec("mtp_mlp_down", [2, HIDDEN, 8704], torch.bfloat16, init_value=mtp_mlp_down),
        TensorSpec("counts", [2, 1], torch.int32, init_value=counts),
        TensorSpec("row_offsets", [2, 1], torch.int32, init_value=row_offsets),
        TensorSpec("row_sequences", [2, rows], torch.int32, init_value=row_sequences),
        TensorSpec("positions", [2, 1], torch.int32, init_value=positions),
        TensorSpec("slot_ids", [2, 1], torch.int32, init_value=slot_ids),
        TensorSpec("cos", [2, rows, 64], torch.bfloat16, init_value=cos),
        TensorSpec("sin", [2, rows, 64], torch.bfloat16, init_value=sin),
        TensorSpec("cos_step1", [2, rows, 64], torch.bfloat16, init_value=cos_step1),
        TensorSpec("sin_step1", [2, rows, 64], torch.bfloat16, init_value=sin_step1),
        TensorSpec("cos_step2", [2, rows, 64], torch.bfloat16, init_value=cos_step2),
        TensorSpec("sin_step2", [2, rows, 64], torch.bfloat16, init_value=sin_step2),
        TensorSpec("block_tables", [2, 32, table_len], torch.int32, init_value=block_tables),
        TensorSpec("decision_valid", [2, 16], torch.int32, init_value=decision_valid),
        TensorSpec("tail_rows", [2, 32], torch.int32, init_value=tail_rows),
        TensorSpec("key_pool", [2, 17, 2, pool, 128, 256], torch.bfloat16, init_value=key_pool),
        TensorSpec("value_pool", [2, 17, 2, pool, 128, 256], torch.bfloat16, init_value=value_pool),
        TensorSpec("tails", [2, 32, HIDDEN], torch.bfloat16, init_value=tails),
        TensorSpec("proposal_tokens", [2, 1, 3], torch.int32),
        TensorSpec("proposal_scores", [2, 1, 3], torch.float32),
        TensorSpec("teacher_return", [2, 1 + DECISION_ROWS + SLOTS, 16], torch.float32),
        ScalarSpec("num_steps", torch.int32, 3),
    ]


def golden_mtp(tensors):
    import torch

    pos0 = int(tensors["positions"][0, 0].item())
    tok = int(tensors["input_ids"][0, 0].item())
    prev_h = tensors["previous_source"][1, 0:1]
    cos_list = [tensors["cos"][0, 0:1].unsqueeze(1), tensors["cos_step1"][0, 0:1].unsqueeze(1),
                tensors["cos_step2"][0, 0:1].unsqueeze(1)]
    sin_list = [tensors["sin"][0, 0:1].unsqueeze(1), tensors["sin_step1"][0, 0:1].unsqueeze(1),
                tensors["sin_step2"][0, 0:1].unsqueeze(1)]

    prop_tok = torch.full((2, 1, 3), -1, dtype=torch.int32)
    prop_score = torch.zeros((2, 1, 3), dtype=torch.float32)
    teacher_ret = torch.zeros((2, 1 + DECISION_ROWS + SLOTS, 16), dtype=torch.float32)
    teacher_ret[:, 0, 0] = 100.0
    teacher_ret[:, 0, 1] = float(DECISION_ROWS)
    teacher_ret[:, 0, 2] = float(SLOTS)
    teacher_ret[:, 1 : 1 + DECISION_ROWS, 0] = -1.0
    # Slot 0 has tail_rows[:, 0] == 0 (valid tail saved), remaining slots are -1 (status 0).
    teacher_ret[:, 1 + DECISION_ROWS, 0] = 1.0

    for step in range(3):
        h = _mtp_step_hidden_ref(
            tensors, tok, prev_h, pos0 + step, cos_list[step], sin_list[step],
            tensors["key_pool"], tensors["value_pool"], tensors["block_tables"],
        )
        tensors["tails"][:, 0].copy_(h[0])
        local_tok = []
        local_val = []
        for r in range(2):
            logits = (h.float() @ tensors["lm_head"][r].float().T).to(torch.bfloat16).float()[0]
            val, idx = logits.max(dim=0)
            local_tok.append(r * TP_VOCAB + int(idx.item()))
            local_val.append(float(val.item()))
        if step < 2:
            if local_val[0] > local_val[1] or (local_val[0] == local_val[1] and local_tok[0] <= local_tok[1]):
                win_tok, win_val = local_tok[0], local_val[0]
            else:
                win_tok, win_val = local_tok[1], local_val[1]
            prop_tok[:, 0, step] = win_tok
            prop_score[:, 0, step] = win_val
            tok = win_tok
            prev_h = h
        else:
            for r in range(2):
                prop_tok[r, 0, 2] = local_tok[r]
                prop_score[r, 0, 2] = local_val[r]
                teacher_ret[r, 1, 0] = float(local_tok[r])
                teacher_ret[r, 1, 1] = local_val[r]
                teacher_ret[r, 1, 2] = 1.0
    tensors["proposal_tokens"].copy_(prop_tok)
    tensors["proposal_scores"].copy_(prop_score)
    tensors["teacher_return"].copy_(teacher_ret)


def _compare_mtp_tokens(actual, expected, **_kwargs):
    import torch

    if torch.equal(actual, expected):
        return True, f"proposal_tokens exact match: {actual.tolist()}"
    return False, f"proposal_tokens mismatch: actual={actual.tolist()} expected={expected.tolist()}"


def _compare_teacher_return(actual, expected, **_kwargs):
    import torch

    header_ok = torch.equal(actual[:, 0, :3], expected[:, 0, :3])
    tok_ok = torch.equal(actual[:, 1 : 1 + DECISION_ROWS, 0], expected[:, 1 : 1 + DECISION_ROWS, 0])
    status_ok = torch.equal(actual[:, 1 : 1 + DECISION_ROWS, 2], expected[:, 1 : 1 + DECISION_ROWS, 2])
    tail_ok = torch.equal(actual[:, 1 + DECISION_ROWS :, :], expected[:, 1 + DECISION_ROWS :, :])
    diff = (actual[:, 1, 1] - expected[:, 1, 1]).abs()
    tol = 0.2 + 0.05 * expected[:, 1, 1].abs()
    score_ok = bool((diff <= tol).all().item())
    if header_ok and tok_ok and status_ok and tail_ok and score_ok:
        return True, "teacher_return header/token/status/tail exact and score within tolerance"
    return False, (
        f"teacher_return mismatch: header_ok={header_ok} tok_ok={tok_ok} status_ok={status_ok} "
        f"tail_ok={tail_ok} score_ok={score_ok} actual={actual[:, :2, :3].tolist()} "
        f"expected={expected[:, :2, :3].tolist()}"
    )


if __name__ == "__main__":
    import argparse

    from golden import ratio_reldiff, run
    from pypto.ir import DistributedConfig

    parser = argparse.ArgumentParser(description="Qwen3.8-27B BF16 TP2 MTP3 drafter golden test.")
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a2a3", "a5"], default="a2a3")
    parser.add_argument("-d", "--device", type=str, default="0,1")
    parser.add_argument("--compile-only", action="store_true", default=False)
    args = parser.parse_args()

    device_ids = [int(d) for d in args.device.split(",")]
    assert len(device_ids) >= 2, f"drafter_mtp3_host requires 2 devices, got {device_ids}"

    print("[case] drafter_mtp3_host TP2 B=1 num_steps=3", flush=True)
    result = run(
        fn=drafter_mtp3_host,
        specs=build_mtp_specs(),
        golden_fn=golden_mtp,
        config=dict(
            backend_type=args.backend_type,
            execution_mode=False,
            distributed_config=DistributedConfig(device_ids=device_ids[:2], num_sub_workers=0),
        ),
        compare_fn={
            "key_pool": ratio_reldiff(diff_thd=0.03, pct_thd=0.05),
            "value_pool": ratio_reldiff(diff_thd=0.03, pct_thd=0.05),
            "tails": ratio_reldiff(diff_thd=0.03, pct_thd=0.05),
            "proposal_tokens": _compare_mtp_tokens,
            "proposal_scores": ratio_reldiff(diff_thd=0.05, pct_thd=0.05),
            "teacher_return": _compare_teacher_return,
        },
        compile_only=args.compile_only,
    )
    if not result.passed:
        if result.error:
            print(result.error)
        raise SystemExit("FAILED drafter_mtp3_host")
