# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# devices: 1
# ci: no-sim
"""Compact LM head, packed greedy reduction, and draft top-1 selection kernels."""

import pypto.language as pl
import pypto.language.distributed as pld

from config import (
    B,
    DRAFT_TOP1_PANELS,
    HIDDEN,
    L,
    PROJECTION_ROWS,
    R,
    SLOTS,
    TEACHER_RETURN_R,
    TP_VOCAB,
    VOCAB,
)
from linear import (
    linear_bf16,
    linear_bf16_m128_prefix,
    linear_bf16_m16,
)

@pl.jit.inline
def compact_hidden(hidden: pl.Tensor[[R, HIDDEN], pl.BF16],
                   counts: pl.Tensor[[B], pl.INT32], row_offsets: pl.Tensor[[B], pl.INT32],
                   out: pl.Tensor[[PROJECTION_ROWS, HIDDEN], pl.BF16],
                   rows_per_request: pl.constexpr):
    rows = pl.tensor.dim(out, 0)
    batch = pl.tensor.dim(counts, 0)
    with pl.spmd(rows, name_hint='qwen_compact_logit_input'):
        row = pl.tile.get_block_idx()
        seq = row // rows_per_request
        token = row % rows_per_request
        if seq < batch:
            count = pl.read(counts, [seq])
            keep = pl.min(count, rows_per_request)
            offset = pl.read(row_offsets, [seq])
            if token < keep:
                source = offset + count - keep + token
                out[row:row + 1, 0:5120] = pl.slice(hidden, [1, 5120], [source, 0])
            else:
                out[row:row + 1, 0:5120] = pl.full([1, 5120], dtype=pl.BF16, value=0.0)
        else:
            out[row:row + 1, 0:5120] = pl.full([1, 5120], dtype=pl.BF16, value=0.0)
    return out


@pl.jit.inline(auto_scope=False)
def target_lm_head(hidden: pl.Tensor, counts: pl.Tensor, row_offsets: pl.Tensor,
                   weight: pl.Tensor, logits: pl.Tensor, full_decode: pl.Scalar[pl.INT32]):
    rows = (pl.tensor.dim(counts, 0) * 4 + 15) // 16 * 16
    selected = pl.create_tensor([rows, HIDDEN], dtype=pl.BF16)
    compact_hidden(hidden, counts, row_offsets, selected, 4)
    if full_decode == 1:
        linear_bf16_m128_prefix(selected, weight, logits, 124160, 5120)
    elif pl.tensor.dim(counts, 0) == 1:
        linear_bf16_m16(selected, weight, logits, True, 124160, 5120)
    else:
        linear_bf16(selected, weight, logits, 124160, 5120)
    return logits


@pl.jit.inline(auto_scope=False)
def draft_top1_b1(
    hidden: pl.Tensor[[R, HIDDEN], pl.BF16], weight: pl.Tensor[[TP_VOCAB, HIDDEN], pl.BF16],
    counts: pl.Tensor[[B], pl.INT32], offsets: pl.Tensor[[B], pl.INT32],
    valid: pl.Tensor[[L], pl.INT32], decision: pl.Tensor[[L, 16], pl.FP32],
    rank: pl.Scalar[pl.INT32],
):
    panels = TP_VOCAB // 128
    merge_workers = 32
    selected = pl.create_tensor([16, 5120], dtype=pl.BF16)
    compact_hidden(hidden, counts, offsets, selected, 1)
    panel_records = pl.create_tensor([DRAFT_TOP1_PANELS, 16], dtype=pl.FP32)
    for worker in pl.spmd(pl.system.available_cluster_count(), name_hint="qwen_draft_head_top1"):
        for panel in pl.range(worker, panels, pl.tile.get_block_num()):
            col = panel * 128
            record = pl.full([1, 16], dtype=pl.FP32, value=0.0)
            acc = pl.create_tensor([16, 128], dtype=pl.FP32)
            for k in pl.pipeline(0, 10, stage=2):
                a = pl.slice(selected, [16, 512], [0, k * 512], valid_shape=[1, 512])
                w = pl.slice(weight, [128, 512], [col, k * 512])
                acc = pl.matmul_acc(acc, a, w, b_trans=True, init_cond=k == 0)
            bf16 = pl.cast(pl.set_validshape(acc, 1, 128), pl.BF16, mode="rint")
            selected_rows = pl.slice(bf16, [8, 128], [0, 0], valid_shape=[1, 128])
            padded = pl.set_validshape(pl.fillpad(selected_rows, pad_value=pl.PadValue.zero), 8, 128)
            values = pl.cast(padded, pl.FP32)
            panel_finite = pl.read(pl.row_min(pl.cmp(pl.abs(values), 3.3895313892515355e38, cmp_type=3)), [0, 0])
            score = pl.row_max(values)
            hits = pl.cast(pl.cmp(values, pl.row_expand_add(pl.full([8, 128], dtype=pl.FP32, value=0.0), score),
                                  cmp_type=0), pl.INT32)
            ramp = pl.col_expand(pl.full([8, 128], dtype=pl.INT32, value=0),
                                 pl.arange(0, [1, 128], dtype=pl.INT32))
            panel_token = pl.read(pl.row_min(pl.add(pl.mul(hits, pl.sub(ramp, 2048)), 2048)), [0, 0])
            pl.write(record, [0, 0], pl.cast(pl.cast(rank * TP_VOCAB + col + panel_token, pl.INT32), pl.FP32))
            pl.write(record, [0, 1], pl.read(score, [0, 0]))
            pl.write(record, [0, 2], panel_finite)
            panel_records[panel:panel + 1, :] = record
    merged = pl.create_tensor([merge_workers, 16], dtype=pl.FP32)
    for worker in pl.spmd(merge_workers, name_hint="qwen_draft_head_merge_panels"):
        pl.system.cacheinvalid()
        best = pl.cast(-3.4028234663852886e38, pl.FP32)
        token = pl.cast(248320.0, pl.FP32)
        finite = pl.cast(1.0, pl.FP32)
        for panel in pl.range(worker, panels, merge_workers):
            current = pl.read(panel_records, [panel, 1])
            idx = pl.read(panel_records, [panel, 0])
            if pl.read(panel_records, [panel, 2]) != 1.0:
                finite = pl.cast(0.0, pl.FP32)
            if current > best:
                best = current
                token = idx
            elif current == best and idx < token:
                token = idx
        result = pl.full([1, 16], dtype=pl.FP32, value=0.0)
        pl.write(result, [0, 0], token)
        pl.write(result, [0, 1], best)
        pl.write(result, [0, 2], finite)
        merged[worker:worker + 1, :] = result
    for row in pl.spmd(pl.tensor.dim(decision, 0), name_hint="qwen_draft_head_pack_top1"):
        pl.system.cacheinvalid()
        result = pl.full([1, 16], dtype=pl.FP32, value=0.0)
        pl.write(result, [0, 0], pl.cast(-1.0, pl.FP32))
        if row == 0 and pl.read(valid, [0]) != 0:
            best = pl.cast(-3.4028234663852886e38, pl.FP32)
            token = pl.cast(248320.0, pl.FP32)
            finite = pl.cast(1.0, pl.FP32)
            for worker in pl.range(merge_workers):
                current = pl.read(merged, [worker, 1])
                idx = pl.read(merged, [worker, 0])
                if pl.read(merged, [worker, 2]) != 1.0:
                    finite = pl.cast(0.0, pl.FP32)
                if current > best:
                    best = current
                    token = idx
                elif current == best and idx < token:
                    token = idx
            pl.write(result, [0, 2], pl.cast(2.0, pl.FP32))
            if finite == 1.0 and token < 248320.0:
                pl.write(result, [0, 0], token)
                pl.write(result, [0, 1], best)
                pl.write(result, [0, 2], pl.cast(1.0, pl.FP32))
        decision[row:row + 1, :] = result
    return decision


@pl.jit.inline(auto_scope=False)
def agree_draft_token(
    packet: pl.Tensor[[TEACHER_RETURN_R, 16], pl.FP32],
    tokens: pl.Tensor[[B, 3], pl.INT32],
    scores: pl.Tensor[[B, 3], pl.FP32],
    next_ids: pl.Tensor[[R], pl.INT32],
    sequences: pl.Tensor[[R], pl.INT32],
    next_sequences: pl.Tensor[[R], pl.INT32],
    next_counts: pl.Tensor[[B], pl.INT32],
    proposals: pld.DistributedTensor[[16384, 5120], pl.FP32],
    ready: pld.DistributedTensor[[2, 1], pl.INT32],
    rank: pl.Scalar[pl.INT32],
    step: pl.constexpr,
    epoch: pl.constexpr,
    header_rows: pl.constexpr,
):
    batch = pl.tensor.dim(tokens, 0)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="qwen_draft_top1_reuse",
               allow_early_resolve=False) as reuse:
        for peer in pl.range(2):
            pld.system.wait(ready, offsets=[peer, 0], expected=(epoch - 1) * 2, cmp=pld.WaitCmp.Ge)
    with pl.spmd(batch, name_hint="qwen_draft_top1_publish", deps=[reuse]) as publish:
        request = pl.tile.get_block_idx()
        candidate = pl.load(packet, [header_rows + request * 4, 0], [1, 8],
                            target_memory=pl.MemorySpace.Vec)
        pld.tile.remote_store(candidate, proposals, peer=rank, offsets=[request, 0])
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="qwen_draft_top1_notify",
               deps=[publish]) as notify:
        for peer in pl.range(2):
            pld.system.notify(ready, peer=peer, offsets=[rank, 0], value=1,
                              op=pld.NotifyOp.AtomicAdd)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="qwen_draft_top1_wait",
               deps=[notify], allow_early_resolve=False) as wait:
        for peer in pl.range(2):
            pld.system.wait(ready, offsets=[peer, 0], expected=epoch * 2 - 1, cmp=pld.WaitCmp.Ge)
    with pl.spmd(1, name_hint="qwen_draft_top1_select", deps=[wait]) as select:
        for request in pl.range(pl.tile.get_block_idx(), batch):
            pl.write(next_sequences, [request], pl.cast(-1, pl.INT32))
            pl.write(next_counts, [request], pl.cast(0, pl.INT32))
            seq = pl.read(sequences, [request])
            if seq >= 0:
                token = pl.cast(-1, pl.INT32)
                score = pl.cast(-3.4028234663852886e38, pl.FP32)
                for peer in pl.range(2):
                    record = pld.tile.remote_load(proposals, peer=peer, offsets=[request, 0], shape=[1, 8])
                    shard_token = pl.cast(pl.tile.read(record, [0, 0]), pl.INT32)
                    shard_score = pl.tile.read(record, [0, 1])
                    if shard_token >= 0 and shard_token < VOCAB:
                        if token < 0 or shard_score > score:
                            token = shard_token
                            score = shard_score
                        elif shard_score == score:
                            token = pl.min(token, shard_token)
                pl.write(tokens, [request, step], pl.cast(token, pl.INT32))
                pl.write(scores, [request, step], score)
                pl.write(next_ids, [request], pl.cast(token, pl.INT32))
                if token >= 0:
                    pl.write(next_sequences, [request], seq)
                    pl.write(next_counts, [request], pl.cast(1, pl.INT32))
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="qwen_draft_top1_release", deps=[select]):
        for peer in pl.range(2):
            pld.system.notify(ready, peer=peer, offsets=[rank, 0], value=1,
                              op=pld.NotifyOp.AtomicAdd)


@pl.jit.inline(auto_scope=False)
def draft_teacher_packet(hidden: pl.Tensor, decision: pl.Tensor, tail_rows: pl.Tensor,
                         tails: pl.Tensor, packet: pl.Tensor, scope_name: pl.constexpr):
    tail_status = pl.create_tensor([SLOTS, 16], dtype=pl.INT32)
    source_count = pl.tensor.dim(hidden, 0)
    for slot in pl.spmd(SLOTS):
        index = pl.read(tail_rows, [slot])
        flags = pl.full([1, 16], dtype=pl.INT32, value=0)
        if index >= 0:
            pl.write(flags, [0, 0], pl.cast(2, pl.INT32))
            if index < source_count:
                tails[slot:slot + 1, :] = pl.slice(hidden, [1, HIDDEN], [index, 0])
                pl.write(flags, [0, 0], pl.cast(1, pl.INT32))
        elif index < -1:
            pl.write(flags, [0, 0], pl.cast(2, pl.INT32))
        tail_status[slot:slot + 1, :] = flags
    logits = pl.tensor.dim(decision, 0)
    for worker in pl.spmd(64, name_hint=scope_name):
        for row in pl.range(worker, pl.tensor.dim(packet, 0), 64):
            record = pl.full([1, 16], dtype=pl.FP32, value=0.0)
            if row == 0:
                pl.write(record, [0, 0], pl.cast(pl.cast(100, pl.INT32), pl.FP32))
                pl.write(record, [0, 1], pl.cast(pl.cast(logits, pl.INT32), pl.FP32))
                pl.write(record, [0, 2], pl.cast(pl.cast(SLOTS, pl.INT32), pl.FP32))
            elif row < 1 + logits:
                record = pl.slice(decision, [1, 16], [row - 1, 0])
            elif row < 1 + logits + SLOTS:
                record = pl.cast(pl.slice(tail_status, [1, 16], [row - 1 - logits, 0]), pl.FP32)
            packet[row:row + 1, :] = record


@pl.jit.inline(auto_scope=False)
def draft_publish_local_proposal(record: pl.Tensor, tokens: pl.Tensor, scores: pl.Tensor,
                                 step: pl.constexpr, header_rows: pl.constexpr, scope_name: pl.constexpr):
    batch = pl.tensor.dim(tokens, 0)
    with pl.spmd(1, name_hint=scope_name):
        for request in pl.range(pl.tile.get_block_idx(), batch):
            row = header_rows + request * 4
            token = pl.read(record, [row, 0])
            score = pl.read(record, [row, 1])
            pl.write(tokens, [request, step], pl.cast(token, pl.INT32))
            pl.write(scores, [request, step], score)


@pl.jit.inline(auto_scope=False)
def greedy_local_chunks(
    logits: pl.Tensor, row_valid: pl.Tensor, partial_scores: pl.Tensor,
    partial_ids: pl.Tensor, partial_status: pl.Tensor, rows: pl.Scalar[pl.INDEX],
    rank: pl.Scalar[pl.INT32], row_stride: pl.constexpr,
):
    for worker in pl.spmd(64, name_hint='qwen_greedy_local_chunks'):
        for task in pl.range(worker, rows * 128, 64):
            row = task // 128
            chunk = task % 128
            flag = pl.cast(0, pl.INT32)
            token = pl.cast(-1, pl.INT32)
            value = pl.cast(0.0, pl.FP32)
            if pl.read(row_valid, [row * row_stride]) != 0:
                if chunk < 122:
                    if chunk < 121:
                        block_flat = pl.cast(pl.slice(logits, [1, 1024], [row, chunk * 1024]), pl.FP32)
                        block_x = pl.reshape(block_flat, [8, 128])
                        block_finite = pl.row_min(pl.cmp(pl.abs(block_x), 3.3895313892515355e38, cmp_type=3))
                        block_max = pl.row_max(block_x)
                        block_broadcast = pl.row_expand_add(pl.full([8, 128], dtype=pl.FP32, value=0.0), block_max)
                        block_hit = pl.cast(pl.cmp(block_x, block_broadcast, cmp_type=0), pl.INT32)
                        block_ramp = pl.col_expand(pl.full([8, 128], dtype=pl.INT32, value=0), pl.arange(0, [1, 128], dtype=pl.INT32))
                        block_candidates = pl.add(pl.mul(block_hit, pl.sub(block_ramp, 2048)), 2048)
                        block_winners = pl.row_min(block_candidates)
                        finite = pl.cast(1.0, pl.FP32)
                        best = pl.cast(-3.4028234663852886e38, pl.FP32)
                        winner = pl.cast(2147483647, pl.INT32)
                        for lane in pl.range(8):
                            lane_finite_block = pl.read(block_finite, [lane, 0])
                            if lane_finite_block < finite:
                                finite = lane_finite_block
                            lane_value = pl.read(block_max, [lane, 0])
                            lane_token = pl.cast(lane * 128 + pl.read(block_winners, [lane, 0]), pl.INT32)
                            if lane_value > best:
                                best = lane_value
                                winner = lane_token
                            else:
                                if lane_value == best:
                                    winner = pl.min(winner, lane_token)
                    else:
                        tail_flat = pl.cast(pl.slice(logits, [1, 256], [row, 123904]), pl.FP32)
                        tail_x = pl.reshape(tail_flat, [8, 32])
                        tail_finite = pl.row_min(pl.cmp(pl.abs(tail_x), 3.3895313892515355e38, cmp_type=3))
                        tail_max = pl.row_max(tail_x)
                        tail_broadcast = pl.row_expand_add(pl.full([8, 32], dtype=pl.FP32, value=0.0), tail_max)
                        tail_hit = pl.cast(pl.cmp(tail_x, tail_broadcast, cmp_type=0), pl.INT32)
                        tail_ramp = pl.col_expand(pl.full([8, 32], dtype=pl.INT32, value=0), pl.arange(0, [1, 32], dtype=pl.INT32))
                        tail_candidates = pl.add(pl.mul(tail_hit, pl.sub(tail_ramp, 2048)), 2048)
                        tail_winners = pl.row_min(tail_candidates)
                        finite = pl.cast(1.0, pl.FP32)
                        best = pl.cast(-3.4028234663852886e38, pl.FP32)
                        winner = pl.cast(2147483647, pl.INT32)
                        for lane in pl.range(8):
                            lane_finite_tail = pl.read(tail_finite, [lane, 0])
                            if lane_finite_tail < finite:
                                finite = lane_finite_tail
                            lane_value = pl.read(tail_max, [lane, 0])
                            lane_token = pl.cast(lane * 32 + pl.read(tail_winners, [lane, 0]), pl.INT32)
                            if lane_value > best:
                                best = lane_value
                                winner = lane_token
                            else:
                                if lane_value == best:
                                    winner = pl.min(winner, lane_token)
                    flag = pl.cast(2, pl.INT32)
                    if finite == 1.0:
                        flag = pl.cast(1, pl.INT32)
                        token = pl.cast(rank * 124160 + chunk * 1024 + winner, pl.INT32)
                        value = best
            score_pad = pl.full([1, 16], dtype=pl.FP32, value=0.0)
            id_pad = pl.full([1, 16], dtype=pl.INT32, value=-1)
            flag_pad = pl.full([1, 16], dtype=pl.INT32, value=0)
            pl.write(score_pad, [0, 0], value)
            pl.write(id_pad, [0, 0], token)
            pl.write(flag_pad, [0, 0], flag)
            partial_scores[task:task + 1, :] = score_pad
            partial_ids[task:task + 1, :] = id_pad
            partial_status[task:task + 1, :] = flag_pad


@pl.jit.inline(auto_scope=False)
def greedy_local_batched_chunks(
    logits: pl.Tensor, partial_scores: pl.Tensor, partial_ids: pl.Tensor,
    partial_status: pl.Tensor, rows: pl.Scalar[pl.INDEX], rank: pl.Scalar[pl.INT32],
):
    for worker in pl.spmd(64, name_hint='qwen_greedy_local_chunks'):
        for task in pl.range(worker, (rows + 7) // 8 * 122, 64):
            row = task // 122 * 8
            chunk = task % 122
            lanes = pl.min(8, rows - row)
            if chunk < 121:
                block = pl.cast(pl.slice(logits, [8, 1024], [row, chunk * 1024], valid_shape=[lanes, 1024]), pl.FP32)
                block = pl.set_validshape(pl.fillpad(block, pad_value=pl.PadValue.zero), 8, 1024)
                block_finite = pl.row_min(pl.cmp(pl.abs(block), 3.3895313892515355e38, cmp_type=3))
                block_scores = pl.row_max(block)
                block_broadcast = pl.row_expand_add(pl.full([8, 1024], dtype=pl.FP32, value=0.0), block_scores)
                block_hit = pl.cast(pl.cmp(block, block_broadcast, cmp_type=0), pl.INT32)
                block_ramp = pl.col_expand(pl.full([8, 1024], dtype=pl.INT32, value=0),
                                           pl.arange(0, [1, 1024], dtype=pl.INT32))
                block_winners = pl.row_min(pl.add(pl.mul(block_hit, pl.sub(block_ramp, 2048)), 2048))
                finite, best, winner = pl.yield_(block_finite, block_scores, block_winners)
            else:
                tail = pl.cast(pl.slice(logits, [8, 256], [row, 123904], valid_shape=[lanes, 256]), pl.FP32)
                tail = pl.set_validshape(pl.fillpad(tail, pad_value=pl.PadValue.zero), 8, 256)
                tail_finite = pl.row_min(pl.cmp(pl.abs(tail), 3.3895313892515355e38, cmp_type=3))
                tail_scores = pl.row_max(tail)
                tail_broadcast = pl.row_expand_add(pl.full([8, 256], dtype=pl.FP32, value=0.0), tail_scores)
                tail_hit = pl.cast(pl.cmp(tail, tail_broadcast, cmp_type=0), pl.INT32)
                tail_ramp = pl.col_expand(pl.full([8, 256], dtype=pl.INT32, value=0),
                                          pl.arange(0, [1, 256], dtype=pl.INT32))
                tail_winners = pl.row_min(pl.add(pl.mul(tail_hit, pl.sub(tail_ramp, 2048)), 2048))
                finite, best, winner = pl.yield_(tail_finite, tail_scores, tail_winners)
            # Keep each group of eight candidates packed in an aligned row.
            output = task // 122 * 128 + chunk
            flags = pl.sub(pl.full([1, 8], dtype=pl.INT32, value=2), pl.cast(pl.reshape(finite, [1, 8]), pl.INT32))
            tokens = pl.add(pl.reshape(winner, [1, 8]), pl.cast(rank * 124160 + chunk * 1024, pl.INT32))
            partial_scores[output:output + 1, 0:8] = pl.reshape(best, [1, 8])
            partial_ids[output:output + 1, 0:8] = tokens
            partial_status[output:output + 1, 0:8] = flags


@pl.jit.inline(auto_scope=False)
def greedy_pack_batched(
    partial_scores: pl.Tensor, partial_ids: pl.Tensor, partial_status: pl.Tensor,
    row_valid: pl.Tensor, decision_out: pl.Tensor, rows: pl.Scalar[pl.INDEX],
    rank: pl.Scalar[pl.INT32], row_stride: pl.constexpr,
):
    records = pl.tensor.dim(decision_out, 0)
    group_rows = 8 * row_stride
    for group in pl.spmd((records + group_rows - 1) // group_rows, name_hint='qwen_greedy_pack_batched'):
        first_row = group * 8
        # The producer writes 122 vocab chunks into each 128-row group.
        # Lanes >= rows never read the producer's uninitialized groups.
        if first_row < rows:
            chunk_base = group * 128
            flags = pl.load(partial_status, [chunk_base, 0], [122, 8], target_memory=pl.MemorySpace.Vec)
            scores = pl.load(partial_scores, [chunk_base, 0], [122, 8], target_memory=pl.MemorySpace.Vec)
            ids = pl.load(partial_ids, [chunk_base, 0], [122, 8], target_memory=pl.MemorySpace.Vec)
            valid_score = pl.tile.cmps(flags, 1, cmp_type=0)
            masked_scores = pl.tile.select(valid_score, scores, -3.4028234663852886e38)
            best = pl.tile.col_max(masked_scores)
            best_by_chunk = pl.tile.col_expand(masked_scores, best)
            is_best = pl.tile.cmp(masked_scores, best_by_chunk, cmp_type=0)
            candidate_ids = pl.tile.select(is_best, pl.cast(ids, pl.FP32), 248320.0)
            eligible_ids = pl.tile.select(valid_score, candidate_ids, 248320.0)
            winners = pl.tile.col_min(eligible_ids)
            any_invalid = pl.tile.col_max(pl.cast(flags, pl.FP32))
            for i in pl.range(group_rows):
                row = group * group_rows + i
                if row < records:
                    record = pl.full([1, 16], dtype=pl.FP32, value=0.0)
                    pl.write(record, [0, 0], pl.cast(-1.0, pl.FP32))
                    lane = i // row_stride
                    if i % row_stride == 0 and first_row + lane < rows:
                        if pl.read(row_valid, [row]) != 0:
                            pl.write(record, [0, 2], pl.cast(2.0, pl.FP32))
                            token = pl.read(winners, [0, lane])
                            if pl.read(any_invalid, [0, lane]) == 1.0 and token < 248320.0:
                                # Keep the original score for exact signed-zero behavior.
                                chunk = (pl.cast(token, pl.INT32) - rank * TP_VOCAB) // 1024
                                pl.write(record, [0, 0], token)
                                pl.write(record, [0, 1], pl.read(scores, [chunk, lane]))
                                pl.write(record, [0, 2], pl.cast(1.0, pl.FP32))
                    decision_out[row:row + 1, :] = record
        else:
            for i in pl.range(group_rows):
                row = group * group_rows + i
                if row < records:
                    record = pl.full([1, 16], dtype=pl.FP32, value=0.0)
                    pl.write(record, [0, 0], pl.cast(-1.0, pl.FP32))
                    decision_out[row:row + 1, :] = record


@pl.jit.inline(auto_scope=False)
def packed_greedy_inline(logits: pl.Tensor, row_valid: pl.Tensor[[L], pl.INT32], decision_out: pl.Tensor, rank: pl.Scalar[pl.INT32], row_stride: pl.constexpr, use_batched: pl.Scalar[pl.INT32]):
    rows = pl.min(pl.tensor.dim(logits, 0), pl.tensor.dim(row_valid, 0) // row_stride)
    partial_scores = pl.create_tensor([rows * 128, 16], dtype=pl.FP32)
    partial_ids = pl.create_tensor([rows * 128, 16], dtype=pl.INT32)
    partial_status = pl.create_tensor([rows * 128, 16], dtype=pl.INT32)
    if use_batched == 1:
        greedy_local_batched_chunks(logits, partial_scores, partial_ids, partial_status, rows, rank)
        greedy_pack_batched(partial_scores, partial_ids, partial_status,
                            row_valid, decision_out, rows, rank, row_stride)
    else:
        greedy_local_chunks(logits, row_valid, partial_scores, partial_ids, partial_status,
                            rows, rank, row_stride)
        token_ids = pl.create_tensor([rows, 16], dtype=pl.INT32)
        scores = pl.create_tensor([rows, 16], dtype=pl.FP32)
        status = pl.create_tensor([rows, 16], dtype=pl.INT32)
        for worker in pl.spmd(32, name_hint='qwen_greedy_local_merge'):
            pl.system.cacheinvalid()
            for row in pl.range(worker, rows, 32):
                best_score = pl.cast(-3.4028234663852886e38, pl.FP32)
                best_id = pl.cast(2147483647, pl.INT32)
                bad = pl.cast(0, pl.INT32)
                candidate_row = row * 128
                candidate_col = 0
                for chunk in pl.range(128):
                    f = pl.read(partial_status, [candidate_row + chunk, candidate_col])
                    if f == 2:
                        bad = pl.cast(1, pl.INT32)
                    if f == 1:
                        v = pl.read(partial_scores, [candidate_row + chunk, candidate_col])
                        t = pl.read(partial_ids, [candidate_row + chunk, candidate_col])
                        if v > best_score:
                            best_score = v
                            best_id = t
                        else:
                            if v == best_score:
                                best_id = pl.min(best_id, t)
                ids = pl.full([1, 16], dtype=pl.INT32, value=-1)
                vals = pl.full([1, 16], dtype=pl.FP32, value=0.0)
                flags = pl.full([1, 16], dtype=pl.INT32, value=0)
                if pl.read(row_valid, [row * row_stride]) != 0:
                    pl.write(flags, [0, 0], pl.cast(2, pl.INT32))
                    if bad == 0:
                        if best_id < 248320:
                            pl.write(ids, [0, 0], best_id)
                            pl.write(vals, [0, 0], best_score)
                            pl.write(flags, [0, 0], pl.cast(1, pl.INT32))
                token_ids[row:row + 1, :] = ids
                scores[row:row + 1, :] = vals
                status[row:row + 1, :] = flags
        for worker in pl.spmd(32, name_hint='qwen_pack_local_decision'):
            pl.system.cacheinvalid()
            for row in pl.range(worker, pl.tensor.dim(decision_out, 0), 32):
                record = pl.full([1, 16], dtype=pl.FP32, value=0.0)
                pl.write(record, [0, 0], pl.cast(-1.0, pl.FP32))
                if row % row_stride == 0 and row // row_stride < rows:
                    source = row // row_stride
                    # Token <248320 and -1, status0/1/2 are exactly representable FP32.
                    pl.write(record, [0, 0], pl.cast(pl.read(token_ids, [source, 0]), pl.FP32))
                    pl.write(record, [0, 1], pl.read(scores, [source, 0]))
                    pl.write(record, [0, 2], pl.cast(pl.read(status, [source, 0]), pl.FP32))
                decision_out[row:row + 1, :] = record
    return decision_out


@pl.jit(auto_scope=False)
def target_lm_head_greedy_fwd(
    hidden: pl.Tensor[[R, HIDDEN], pl.BF16],
    counts: pl.Tensor[[B], pl.INT32],
    row_offsets: pl.Tensor[[B], pl.INT32],
    weight: pl.Tensor[[TP_VOCAB, HIDDEN], pl.BF16],
    decision_valid: pl.Tensor[[L], pl.INT32],
    logits_out: pl.Out[pl.Tensor[[L, TP_VOCAB], pl.BF16]],
    decision_out: pl.Out[pl.Tensor[[L, 16], pl.FP32]],
    full_decode: pl.Scalar[pl.INT32],
    rank: pl.Scalar[pl.INT32],
):
    target_lm_head(hidden, counts, row_offsets, weight, logits_out, full_decode)
    packed_greedy_inline(logits_out, decision_valid, decision_out, rank, 1, full_decode)
    return logits_out, decision_out


@pl.jit(auto_scope=False)
def draft_top1_b1_fwd(
    hidden: pl.Tensor[[R, HIDDEN], pl.BF16],
    weight: pl.Tensor[[TP_VOCAB, HIDDEN], pl.BF16],
    counts: pl.Tensor[[B], pl.INT32],
    offsets: pl.Tensor[[B], pl.INT32],
    valid: pl.Tensor[[L], pl.INT32],
    decision: pl.Out[pl.Tensor[[L, 16], pl.FP32]],
    rank: pl.Scalar[pl.INT32],
):
    return draft_top1_b1(hidden, weight, counts, offsets, valid, decision, rank)


def _banded_lm_head(seed: int, peak_tokens: list[int], peak_dirs):
    """Build a BF16 [TP_VOCAB, HIDDEN] weight with clear peaks on chosen tokens."""
    import torch

    gen = torch.Generator().manual_seed(seed)
    w = torch.empty(TP_VOCAB, HIDDEN, dtype=torch.bfloat16)
    band = 16384
    for r0 in range(0, TP_VOCAB, band):
        cnt = min(band, TP_VOCAB - r0)
        w[r0 : r0 + cnt] = (torch.randn(cnt, HIDDEN, generator=gen) * 0.015).to(torch.bfloat16)
    for tok, vec in zip(peak_tokens, peak_dirs):
        w[tok] = (vec * 0.35).to(torch.bfloat16)
    return w


def _build_target_lm_head_specs(rank: int = 1, inject_nan: bool = False):
    import torch
    from golden import ScalarSpec, TensorSpec

    batch = 4
    rows = 16
    l_rows = 16
    gen = torch.Generator().manual_seed(701)
    hidden = (torch.randn(rows, HIDDEN, generator=gen) * 0.1).to(torch.bfloat16)
    counts = torch.tensor([2, 1, 3, 1], dtype=torch.int32)
    offsets = torch.tensor([0, 2, 3, 6], dtype=torch.int32)
    valid = torch.zeros(l_rows, dtype=torch.int32)
    peak_tokens = []
    peak_dirs = []
    for seq in range(batch):
        c = int(counts[seq].item())
        off = int(offsets[seq].item())
        for tok in range(c):
            row = seq * 4 + tok
            valid[row] = 1
            peak_tok = 1000 + row * 7111
            peak_tokens.append(peak_tok)
            peak_dirs.append(hidden[off + tok].float())
    weight = _banded_lm_head(702, peak_tokens, peak_dirs)
    if inject_nan:
        hidden[0, 0] = float("nan")
    return [
        TensorSpec("hidden", [rows, HIDDEN], torch.bfloat16, init_value=hidden),
        TensorSpec("counts", [batch], torch.int32, init_value=counts),
        TensorSpec("row_offsets", [batch], torch.int32, init_value=offsets),
        TensorSpec("weight", [TP_VOCAB, HIDDEN], torch.bfloat16, init_value=weight),
        TensorSpec("decision_valid", [l_rows], torch.int32, init_value=valid),
        TensorSpec("logits_out", [l_rows, TP_VOCAB], torch.bfloat16),
        TensorSpec("decision_out", [l_rows, 16], torch.float32),
        ScalarSpec("full_decode", torch.int32, 0),
        ScalarSpec("rank", torch.int32, rank),
    ]


def _golden_target_lm_head(tensors):
    import torch

    hidden = tensors["hidden"]
    counts = tensors["counts"]
    offsets = tensors["row_offsets"]
    weight = tensors["weight"]
    valid = tensors["decision_valid"]
    rank = int(tensors["rank"])
    l_rows = tensors["logits_out"].shape[0]
    selected = torch.zeros((l_rows, HIDDEN), dtype=torch.bfloat16)
    for seq in range(counts.shape[0]):
        c = int(counts[seq].item())
        keep = min(c, 4)
        off = int(offsets[seq].item())
        for tok in range(keep):
            selected[seq * 4 + tok] = hidden[off + c - keep + tok]
    logits = (selected.float() @ weight.float().T).to(torch.bfloat16)
    tensors["logits_out"].copy_(logits)
    dec = torch.zeros((l_rows, 16), dtype=torch.float32)
    dec[:, 0] = -1.0
    for row in range(l_rows):
        if int(valid[row].item()) == 0:
            continue
        vals = logits[row].float()
        if not torch.isfinite(vals).all():
            dec[row, 2] = 2.0
        else:
            best_val, best_idx = vals.max(dim=0)
            dec[row, 0] = float(rank * TP_VOCAB + int(best_idx.item()))
            dec[row, 1] = float(best_val.item())
            dec[row, 2] = 1.0
    tensors["decision_out"].copy_(dec)


def _compare_decision(actual, expected, **_kwargs):
    import torch

    # Exact token ID and status match; allow BF16 matmul tolerance on finite scores.
    status_ok = torch.equal(actual[:, 2], expected[:, 2])
    token_ok = torch.equal(actual[:, 0], expected[:, 0])
    finite_mask = expected[:, 2] == 1.0
    score_ok = True
    if finite_mask.any():
        diff = (actual[finite_mask, 1] - expected[finite_mask, 1]).abs()
        tol = 0.05 + 0.02 * expected[finite_mask, 1].abs()
        score_ok = bool((diff <= tol).all().item())
    if status_ok and token_ok and score_ok:
        return True, "decision exact token/status and score within tolerance"
    return False, (
        f"decision mismatch: status_ok={status_ok} token_ok={token_ok} score_ok={score_ok} "
        f"actual={actual[:, :3].tolist()} expected={expected[:, :3].tolist()}"
    )


def _build_draft_top1_specs(rank: int = 0, inject_nan: bool = False):
    import torch
    from golden import ScalarSpec, TensorSpec

    gen = torch.Generator().manual_seed(711)
    hidden = (torch.randn(16, HIDDEN, generator=gen) * 0.1).to(torch.bfloat16)
    counts = torch.tensor([1], dtype=torch.int32)
    offsets = torch.tensor([0], dtype=torch.int32)
    valid = torch.zeros(16, dtype=torch.int32)
    valid[0] = 1
    weight = _banded_lm_head(712, [42123], [hidden[0].float()])
    if inject_nan:
        hidden[0, 3] = float("nan")
    return [
        TensorSpec("hidden", [16, HIDDEN], torch.bfloat16, init_value=hidden),
        TensorSpec("weight", [TP_VOCAB, HIDDEN], torch.bfloat16, init_value=weight),
        TensorSpec("counts", [1], torch.int32, init_value=counts),
        TensorSpec("offsets", [1], torch.int32, init_value=offsets),
        TensorSpec("valid", [16], torch.int32, init_value=valid),
        TensorSpec("decision", [16, 16], torch.float32),
        ScalarSpec("rank", torch.int32, rank),
    ]


def _golden_draft_top1(tensors):
    import torch

    hidden = tensors["hidden"]
    weight = tensors["weight"]
    valid = tensors["valid"]
    rank = int(tensors["rank"])
    dec = torch.zeros((16, 16), dtype=torch.float32)
    dec[:, 0] = -1.0
    if int(valid[0].item()) != 0:
        vals = (hidden[0:1].float() @ weight.float().T).to(torch.bfloat16).float()[0]
        if not torch.isfinite(vals).all():
            dec[0, 2] = 2.0
        else:
            best_val, best_idx = vals.max(dim=0)
            dec[0, 0] = float(rank * TP_VOCAB + int(best_idx.item()))
            dec[0, 1] = float(best_val.item())
            dec[0, 2] = 1.0
    tensors["decision"].copy_(dec)


if __name__ == "__main__":
    import argparse

    from golden import ratio_reldiff, run

    parser = argparse.ArgumentParser(description="Qwen3.8-27B BF16 LM head and greedy golden tests.")
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a2a3", "a5"], default="a2a3")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--compile-only", action="store_true", default=False)
    args = parser.parse_args()

    for label, inject_nan in (("finite", False), ("nan_sentinel", True)):
        print(f"[case] target_lm_head_greedy {label}", flush=True)
        compare = {"decision_out": _compare_decision}
        if not inject_nan:
            compare["logits_out"] = ratio_reldiff(diff_thd=0.02, pct_thd=0.02)
        else:
            compare["logits_out"] = lambda a, e, **_kw: (True, "skipped for NaN-injection sentinel case")
        result = run(
            fn=target_lm_head_greedy_fwd,
            specs=_build_target_lm_head_specs(rank=1, inject_nan=inject_nan),
            golden_fn=_golden_target_lm_head,
            config=dict(backend_type=args.backend_type, execution_mode=False, device_id=args.device),
            compare_fn=compare,
            compile_only=args.compile_only,
        )
        if not result.passed:
            if result.error:
                print(result.error)
            raise SystemExit(f"FAILED target_lm_head_greedy {label}")

    for label, inject_nan in (("finite", False), ("nan_sentinel", True)):
        print(f"[case] draft_top1_b1 {label}", flush=True)
        result = run(
            fn=draft_top1_b1_fwd,
            specs=_build_draft_top1_specs(rank=0, inject_nan=inject_nan),
            golden_fn=_golden_draft_top1,
            config=dict(backend_type=args.backend_type, execution_mode=False, device_id=args.device),
            compare_fn={"decision": _compare_decision},
            compile_only=args.compile_only,
        )
        if not result.passed:
            if result.error:
                print(result.error)
            raise SystemExit(f"FAILED draft_top1_b1 {label}")
