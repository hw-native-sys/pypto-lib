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
"""Full GQA attention RoPE, KV append, SplitKV streaming decode, and wide prefill kernels."""

import pypto.language as pl

from config import (
    B,
    GQA_PROBABILITY_READY,
    GQA_PV_READY,
    GQA_SCORE_READY,
    GQA_STREAM_PROBABILITY_READY,
    GQA_STREAM_PV_READY,
    GQA_STREAM_QK_READY,
    GQA_STREAM_RING_SIZE,
    GQA_STREAM_SLOT_RELEASED,
    GQA_STREAM_SPLITS,
    GQA_STREAM_STACK_PAGES,
    GQA_STREAM_STACK_TOKENS,
    MAX_MIXED_LAUNCH_BLOCKS,
    POOL,
    R,
    TABLE,
)
from linear import (
    attention_output_decode,
    attention_partial_bf16,
    linear_bf16,
    linear_bf16_bands,
    linear_bf16_m128_prefix,
    linear_bf16_with_wide_prefill,
    linear_partial,
    linear_partial_bands,
    linear_qkv_decode_band,
)
from norm_comm import zero_tail

@pl.jit.inline
def norm_rope(raw: pl.Tensor[[16, 256], pl.BF16], gamma: pl.Tensor[[1, 256], pl.FP32], cos: pl.Tensor[[16, 64], pl.BF16], sin: pl.Tensor[[16, 64], pl.BF16]) -> pl.Tensor[[16, 256], pl.BF16]:
    a = pl.cast(raw, pl.FP32)
    first = pl.slice(a, [16, 128], [0, 0])
    second = pl.slice(a, [16, 128], [0, 128])
    total = pl.add(pl.reshape(pl.row_sum(pl.mul(first, first)), [1, 16]), pl.reshape(pl.row_sum(pl.mul(second, second)), [1, 16]))
    inv = pl.reshape(pl.rsqrt(pl.add(pl.mul(total, 1.0 / 256), 1e-06), high_precision=True), [16, 1])
    normalized = pl.cast(pl.col_expand_mul(pl.row_expand_mul(a, inv), gamma), pl.BF16, mode='rint')
    x = pl.cast(pl.slice(normalized, [16, 32], [0, 0]), pl.FP32)
    y = pl.cast(pl.slice(normalized, [16, 32], [0, 32]), pl.FP32)
    c0 = pl.cast(pl.slice(cos, [16, 32], [0, 0]), pl.FP32)
    c1 = pl.cast(pl.slice(cos, [16, 32], [0, 32]), pl.FP32)
    s0 = pl.cast(pl.slice(sin, [16, 32], [0, 0]), pl.FP32)
    s1 = pl.cast(pl.slice(sin, [16, 32], [0, 32]), pl.FP32)
    xc = pl.cast(pl.cast(pl.mul(x, c0), pl.BF16, mode='rint'), pl.FP32)
    ys = pl.cast(pl.cast(pl.mul(y, s0), pl.BF16, mode='rint'), pl.FP32)
    yc = pl.cast(pl.cast(pl.mul(y, c1), pl.BF16, mode='rint'), pl.FP32)
    xs = pl.cast(pl.cast(pl.mul(x, s1), pl.BF16, mode='rint'), pl.FP32)
    r0 = pl.cast(pl.sub(xc, ys), pl.BF16, mode='rint')
    r1 = pl.cast(pl.add(yc, xs), pl.BF16, mode='rint')
    return pl.concat(pl.concat(r0, r1), pl.slice(normalized, [16, 192], [0, 64]))


@pl.jit.inline
def prepare_heads(qp: pl.Tensor, kp: pl.Tensor, qgamma: pl.Tensor, kgamma: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor, q: pl.Tensor, k: pl.Tensor, gate: pl.Tensor, key_col: pl.constexpr):
    rows = pl.tensor.dim(qp, 0)
    if rows >= 2048:
        # Reuse the row's cosine and sine coefficients for two query heads.
        rope_tasks = rows // 16 * 6
        workers = pl.min(rope_tasks, pl.system.available_aiv_count())
        with pl.spmd(workers, name_hint='qwen_q_norm_rope_pairs'):
            for task in pl.range(pl.tile.get_block_idx(), rope_tasks, workers):
                row = task // 6 * 16
                pair = task % 6
                ct = pl.slice(cos, [16, 64], [row, 0])
                st = pl.slice(sin, [16, 64], [row, 0])
                gamma = pl.slice(qgamma, [1, 256], [0, 0])
                for local_head in pl.range(2):
                    head = pair * 2 + local_head
                    raw = pl.slice(qp, [16, 256], [row, head * 512])
                    qr = norm_rope(raw, gamma, ct, st)
                    q[row:row + 16, head * 256:head * 256 + 256] = qr
                    gate[row:row + 16, head * 256:head * 256 + 256] = pl.slice(qp, [16, 256], [row, head * 512 + 256])
    else:
        with pl.spmd(rows // 16 * 12, name_hint='qwen_q_norm_rope'):
            task = pl.tile.get_block_idx()
            row = task // 12 * 16
            head = task % 12
            raw = pl.slice(qp, [16, 256], [row, head * 512])
            ct = pl.slice(cos, [16, 64], [row, 0])
            st = pl.slice(sin, [16, 64], [row, 0])
            qr = norm_rope(raw, qgamma, ct, st)
            q[row:row + 16, head * 256:head * 256 + 256] = qr
            gate[row:row + 16, head * 256:head * 256 + 256] = pl.slice(qp, [16, 256], [row, head * 512 + 256])
    with pl.spmd(rows // 16 * 2, name_hint='qwen_k_norm_rope'):
        task = pl.tile.get_block_idx()
        row = task // 2 * 16
        head = task % 2
        raw = pl.slice(kp, [16, 256], [row, key_col + head * 256])
        ct = pl.slice(cos, [16, 64], [row, 0])
        st = pl.slice(sin, [16, 64], [row, 0])
        kr = norm_rope(raw, kgamma, ct, st)
        k[row:row + 16, head * 256:head * 256 + 256] = kr
    return (q, k, gate)


@pl.jit.inline
def prepare_heads_draft(qp: pl.Tensor, kp: pl.Tensor, qgamma: pl.Tensor, kgamma: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor, q: pl.Tensor, k: pl.Tensor, gate: pl.Tensor, key_col: pl.constexpr):
    rows = pl.tensor.dim(qp, 0)
    with pl.spmd(rows // 16 * 12, name_hint='qwen_q_norm_rope_draft'):
        task = pl.tile.get_block_idx()
        row = task // 12 * 16
        head = task % 12
        raw = pl.slice(qp, [16, 256], [row, head * 512])
        ct = pl.slice(cos, [16, 64], [row, 0])
        st = pl.slice(sin, [16, 64], [row, 0])
        qr = norm_rope(raw, qgamma, ct, st)
        q[row:row + 16, head * 256:head * 256 + 256] = qr
        gate[row:row + 16, head * 256:head * 256 + 256] = pl.slice(qp, [16, 256], [row, head * 512 + 256])
    with pl.spmd(rows // 16 * 2, name_hint='qwen_k_norm_rope_draft'):
        task = pl.tile.get_block_idx()
        row = task // 2 * 16
        head = task % 2
        raw = pl.slice(kp, [16, 256], [row, key_col + head * 256])
        ct = pl.slice(cos, [16, 64], [row, 0])
        st = pl.slice(sin, [16, 64], [row, 0])
        kr = norm_rope(raw, kgamma, ct, st)
        k[row:row + 16, head * 256:head * 256 + 256] = kr
    return (q, k, gate)


@pl.jit.inline
def write_kv(k: pl.Tensor, v: pl.Tensor, counts: pl.Tensor, row_offsets: pl.Tensor, positions: pl.Tensor, slots: pl.Tensor, tables: pl.Tensor, kpool: pl.Tensor, vpool: pl.Tensor, layer: pl.Scalar[pl.INT32], value_col: pl.constexpr):
    batch = pl.tensor.dim(counts, 0)
    with pl.spmd(batch * 2, name_hint='qwen_append_paged_kv'):
        task = pl.tile.get_block_idx()
        seq = task // 2
        head = task % 2
        count = pl.read(counts, [seq])
        offset_row = pl.read(row_offsets, [seq])
        if count > 0:
            slot = pl.read(slots, [seq])
            position = pl.read(positions, [seq])
            if layer == 16 and position == 1:
                first_page = pl.read(tables, [slot, 0])
                kpool[16:17, head:head + 1, first_page:first_page + 1, 0:1, 0:256] = pl.full([1, 1, 1, 1, 256], dtype=pl.BF16, value=0.0)
                vpool[16:17, head:head + 1, first_page:first_page + 1, 0:1, 0:256] = pl.full([1, 1, 1, 1, 256], dtype=pl.BF16, value=0.0)
            for token in pl.range(count):
                page = pl.read(tables, [slot, (position + token) // 128])
                offset = (position + token) % 128
                kt = pl.slice(k, [1, 256], [offset_row + token, head * 256])
                vt = pl.slice(v, [1, 256], [offset_row + token, value_col + head * 256])
                kpool[layer:layer + 1, head:head + 1, page:page + 1, offset:offset + 1, 0:256] = pl.reshape(kt, [1, 1, 1, 1, 256])
                vpool[layer:layer + 1, head:head + 1, page:page + 1, offset:offset + 1, 0:256] = pl.reshape(vt, [1, 1, 1, 1, 256])
    return (kpool, vpool)


@pl.jit.inline
def write_kv_prefill(k: pl.Tensor, v: pl.Tensor, counts: pl.Tensor, row_offsets: pl.Tensor, positions: pl.Tensor, slots: pl.Tensor, tables: pl.Tensor, kpool: pl.Tensor, vpool: pl.Tensor, layer: pl.Scalar[pl.INT32], value_col: pl.constexpr):
    batch = pl.tensor.dim(counts, 0)
    pool_blocks = pl.tensor.dim(kpool, 2)
    cache_rows = pl.tensor.dim(kpool, 0) * 2 * pool_blocks * 128
    kflat = pl.reshape(kpool, [cache_rows, 256])
    vflat = pl.reshape(vpool, [cache_rows, 256])
    lanes_per_head = pl.system.available_aiv_count() // 2
    with pl.spmd(lanes_per_head * 2, name_hint='qwen_append_paged_kv_prefill'):
        block = pl.tile.get_block_idx()
        head = block % 2
        lane = block // 2
        for seq in pl.range(batch):
            count = pl.read(counts, [seq])
            if count > 0:
                offset_row = pl.read(row_offsets, [seq])
                position = pl.read(positions, [seq])
                slot = pl.read(slots, [seq])
                # Stripe 32-row, page-aligned fragments across AIVs for each KV head.
                row_lane = offset_row // 32 % lanes_per_head
                if lane < row_lane:
                    first_slab, = pl.yield_(lane + lanes_per_head - row_lane)
                else:
                    first_slab, = pl.yield_(lane - row_lane)
                misalignment = position % 32
                slabs = (count + misalignment + 31) // 32
                head_base = (layer * 2 + head) * pool_blocks
                for slab in pl.range(first_slab, slabs, lanes_per_head):
                    start = slab * 32 - misalignment
                    token = pl.max(start, 0)
                    valid = pl.min(start + 32, count) - token
                    page = pl.read(tables, [slot, (position + token) // 128])
                    cache_row = (head_base + page) * 128 + (position + token) % 128
                    kt = pl.load(k, [offset_row + token, head * 256], [32, 256],
                                 valid_shape=[valid, 256], target_memory=pl.MemorySpace.Vec)
                    vt = pl.load(v, [offset_row + token, value_col + head * 256], [32, 256],
                                 valid_shape=[valid, 256], target_memory=pl.MemorySpace.Vec)
                    pl.store(kt, [cache_row, 0], kflat)
                    pl.store(vt, [cache_row, 0], vflat)
    return (kpool, vpool)


@pl.jit.inline(auto_scope=False)
def write_target_kv(k: pl.Tensor, v: pl.Tensor, counts: pl.Tensor, row_offsets: pl.Tensor, positions: pl.Tensor, slots: pl.Tensor, tables: pl.Tensor, kpool: pl.Tensor, vpool: pl.Tensor, layer: pl.Scalar[pl.INT32], value_col: pl.constexpr):
    if pl.tensor.dim(k, 0) > 128:
        write_kv_prefill(k, v, counts, row_offsets, positions, slots, tables, kpool, vpool, layer, value_col)
    else:
        write_kv(k, v, counts, row_offsets, positions, slots, tables, kpool, vpool, layer, value_col)
    return (kpool, vpool)


@pl.jit.inline
def gqa_decode_pack(q: pl.Tensor, gate: pl.Tensor, counts: pl.Tensor, row_offsets: pl.Tensor, positions: pl.Tensor, slots: pl.Tensor, tables: pl.Tensor, kpool: pl.Tensor, vpool: pl.Tensor, qpacked: pl.Tensor, gpacked: pl.Tensor, ktail: pl.Tensor, vtail: pl.Tensor, layer: pl.Scalar[pl.INT32]):
    batch = pl.tensor.dim(counts, 0)
    tasks = batch * 2
    blocks = pl.min(tasks, MAX_MIXED_LAUNCH_BLOCKS)
    pool_blocks = pl.tensor.dim(kpool, 2)
    cache_rows = pl.tensor.dim(kpool, 0) * pl.tensor.dim(kpool, 1) * pool_blocks * 128
    kflat = pl.reshape(kpool, [cache_rows, 256])
    vflat = pl.reshape(vpool, [cache_rows, 256])
    with pl.spmd(blocks, name_hint='qwen_gqa_decode_pack'):
        for pack_task in pl.range(pl.tile.get_block_idx(), tasks, blocks):
            seq = pack_task // 2
            kvhead = pack_task % 2
            count = pl.read(counts, [seq])
            offset_row = pl.read(row_offsets, [seq])
            packed_row = pack_task * 32
            if count > 0:
                if count <= 4:
                    for token in pl.range(4):
                        qrow = pl.tile.full([1, 1536], dtype=pl.BF16, value=0.0)
                        grow = pl.tile.full([1, 1536], dtype=pl.BF16, value=0.0)
                        if token < count:
                            qrow = pl.load(q, [offset_row + token, kvhead * 1536], [1, 1536], target_memory=pl.MemorySpace.Vec)
                            grow = pl.load(gate, [offset_row + token, kvhead * 1536], [1, 1536], target_memory=pl.MemorySpace.Vec)
                        pl.store(pl.tile.reshape(qrow, [6, 256]), [packed_row + token * 6, 0], qpacked)
                        pl.store(pl.tile.reshape(grow, [6, 256]), [packed_row + token * 6, 0], gpacked)
                    padding = pl.tile.full([8, 256], dtype=pl.BF16, value=0.0)
                    pl.store(padding, [packed_row + 24, 0], qpacked)
                    pl.store(padding, [packed_row + 24, 0], gpacked)
                position = pl.read(positions, [seq])
                slot = pl.read(slots, [seq])
                last_block = (position + count - 1) // 128
                last_count = (position + count - 1) % 128 + 1
                if last_count < 128:
                    page = pl.read(tables, [slot, last_block])
                    cache_row = ((layer * 2 + kvhead) * pool_blocks + page) * 128
                    for slab in pl.range(8):
                        slab_valid = pl.max(0, pl.min(16, last_count - slab * 16))
                        if slab_valid > 0:
                            kl = pl.load(kflat, [cache_row + slab * 16, 0], [16, 256], valid_shape=[slab_valid, 256], target_memory=pl.MemorySpace.Vec)
                            vl = pl.load(vflat, [cache_row + slab * 16, 0], [16, 256], valid_shape=[slab_valid, 256], target_memory=pl.MemorySpace.Vec)
                            kr = pl.tile.fillpad_expand(kl, [16, 256], pad_value=0)
                            vr = pl.tile.fillpad_expand(vl, [16, 256], pad_value=0)
                            pl.store(kr, [pack_task * 128 + slab * 16, 0], ktail)
                            pl.store(vr, [pack_task * 128 + slab * 16, 0], vtail)
                        else:
                            kz = pl.tile.full([16, 256], dtype=pl.BF16, value=0.0)
                            vz = pl.tile.full([16, 256], dtype=pl.BF16, value=0.0)
                            pl.store(kz, [pack_task * 128 + slab * 16, 0], ktail)
                            pl.store(vz, [pack_task * 128 + slab * 16, 0], vtail)
    return qpacked, gpacked, ktail, vtail


@pl.jit.inline
def gqa_decode_page_scan(qpacked: pl.Tensor, gpacked: pl.Tensor, ktail: pl.Tensor, vtail: pl.Tensor, counts: pl.Tensor, row_offsets: pl.Tensor, positions: pl.Tensor, slots: pl.Tensor, tables: pl.Tensor, kpool: pl.Tensor, vpool: pl.Tensor, out: pl.Tensor, layer: pl.Scalar[pl.INT32], minimum_position: pl.Scalar[pl.INT32], strip_page_mask: pl.constexpr, query_rows: pl.constexpr):
    batch = pl.tensor.dim(counts, 0)
    tasks = batch * 2
    blocks = pl.min(tasks, MAX_MIXED_LAUNCH_BLOCKS)
    pool_blocks = pl.tensor.dim(kpool, 2)
    cache_rows = pl.tensor.dim(kpool, 0) * pl.tensor.dim(kpool, 1) * pool_blocks * 128
    kflat = pl.reshape(kpool, [cache_rows, 256])
    vflat = pl.reshape(vpool, [cache_rows, 256])
    with pl.spmd(blocks, name_hint='qwen_gqa_decode_page_scan', optimizations=[pl.cross_core_slot(slot_num=2)]):
        for scan_task in pl.range(pl.tile.get_block_idx(), tasks, blocks):
            seq = scan_task // 2
            kvhead = scan_task % 2
            count = pl.read(counts, [seq])
            if count > 0 and count <= 4:
                if count * 6 <= query_rows:
                    slot = pl.read(slots, [seq])
                    position = pl.read(positions, [seq])
                    offset_row = pl.read(row_offsets, [seq])
                    packed_row = scan_task * 32
                    pages = (position + count + 127) // 128
                    qt = pl.load(qpacked, [packed_row, 0], [query_rows, 256], target_memory=pl.MemorySpace.Mat)
                    maximum = pl.tile.full([1, query_rows], dtype=pl.FP32, value=-1e+30)
                    denominator = pl.tile.full([1, query_rows], dtype=pl.FP32, value=0.0)
                    total = pl.tile.full([query_rows, 256], dtype=pl.FP32, value=0.0)
                    lane_index = pl.tile.cast(pl.tile.arange(0, [1, query_rows], dtype=pl.INT32), pl.FP32)
                    token1 = pl.tile.select(pl.tile.cmps(lane_index, 6.0, cmp_type=5), pl.tile.full([1, query_rows], dtype=pl.FP32, value=1.0), 0.0)
                    token2 = pl.tile.select(pl.tile.cmps(lane_index, 12.0, cmp_type=5), pl.tile.full([1, query_rows], dtype=pl.FP32, value=1.0), 0.0)
                    token3 = pl.tile.select(pl.tile.cmps(lane_index, 18.0, cmp_type=5), pl.tile.full([1, query_rows], dtype=pl.FP32, value=1.0), 0.0)
                    lane_token = pl.tile.add(pl.tile.add(token1, token2), token3)
                    query_position_row = pl.tile.adds(lane_token, pl.cast(pl.cast(position, pl.INT32), pl.FP32))
                    query_positions = pl.tile.reshape(query_position_row, [query_rows, 1])
                    query_valid = pl.tile.select(pl.tile.cmps(lane_index, pl.cast(pl.cast(count * 6, pl.INT32), pl.FP32), cmp_type=2), pl.tile.full([1, query_rows], dtype=pl.FP32, value=1.0), 0.0)
                    query_mask = pl.tile.reshape(query_valid, [query_rows, 1])
                    visible_columns = pl.tile.full([query_rows, 128], dtype=pl.FP32, value=1.0)
                    full_page_mask = pl.tile.row_expand_mul(visible_columns, query_mask)
                    first_full_page = (minimum_position + 127) // 128
                    last_full_page = (position + 1) // 128
                    reduce_tmp = pl.create_tile([query_rows, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
                    for block in pl.range(pages):
                        page = pl.read(tables, [slot, block])
                        key_count = pl.min(128, position + count - block * 128)
                        cache_row = ((layer * 2 + kvhead) * pool_blocks + page) * 128
                        if key_count < 128:
                            kt = pl.load(ktail, [scan_task * 128, 0], [128, 256], target_memory=pl.MemorySpace.Mat)
                        else:
                            kt = pl.load(kflat, [cache_row, 0], [128, 256], target_memory=pl.MemorySpace.Mat)
                        raw_acc = pl.matmul(pl.tile.move(qt, target_memory=pl.MemorySpace.Left), pl.tile.move(pl.tile.transpose_view(kt), target_memory=pl.MemorySpace.Right), out_dtype=pl.FP32)
                        raw = pl.tile.cast(raw_acc, pl.BF16, mode='rint')
                        raw = pl.tile.fillpad_expand(raw, [query_rows, 128], pad_value=0)
                        scaled = pl.tile.cast(pl.tile.mul(pl.tile.cast(raw, pl.FP32), 1.0 / 16), pl.BF16, mode='rint')
                        full_page = 0
                        if strip_page_mask:
                            if block >= first_full_page and block < last_full_page:
                                full_page = 1
                        if full_page == 1:
                            valid, = pl.yield_(full_page_mask)
                        else:
                            key_positions = pl.tile.cast(pl.tile.arange(pl.cast(block * 128, pl.INT32), [1, 128], dtype=pl.INT32), pl.FP32)
                            key_matrix = pl.tile.col_expand_mul(pl.tile.full([query_rows, 128], dtype=pl.FP32, value=1.0), key_positions)
                            causal = pl.tile.select(pl.tile.cmps(pl.tile.row_expand_sub(key_matrix, query_positions), 0.0, cmp_type=3), pl.tile.full([query_rows, 128], dtype=pl.FP32, value=1.0), 0.0)
                            minimum = pl.tile.select(pl.tile.cmps(key_positions, pl.cast(pl.cast(minimum_position, pl.INT32), pl.FP32), cmp_type=5), pl.tile.full([1, 128], dtype=pl.FP32, value=1.0), 0.0)
                            key_valid = pl.tile.select(pl.tile.cmps(key_positions, pl.cast(pl.cast(position + count - 1, pl.INT32), pl.FP32), cmp_type=3), pl.tile.full([1, 128], dtype=pl.FP32, value=1.0), 0.0)
                            partial_mask = pl.tile.row_expand_mul(pl.tile.col_expand_mul(causal, pl.tile.mul(minimum, key_valid)), query_mask)
                            valid, = pl.yield_(partial_mask)
                        scores = pl.tile.add(pl.tile.mul(pl.tile.cast(scaled, pl.FP32), valid), pl.tile.mul(pl.tile.sub(valid, 1.0), 1e+30))
                        next_maximum = pl.tile.maximum(maximum, pl.tile.reshape(pl.tile.row_max(scores, reduce_tmp), [1, query_rows]))
                        correction = pl.tile.exp(pl.tile.sub(maximum, next_maximum))
                        mass = pl.tile.mul(pl.tile.exp(pl.tile.row_expand_sub(scores, pl.tile.reshape(next_maximum, [query_rows, 1]))), valid)
                        denominator = pl.tile.add(pl.tile.mul(denominator, correction), pl.tile.reshape(pl.tile.row_sum(mass, reduce_tmp), [1, query_rows]))
                        probability = pl.tile.cast(mass, pl.BF16, mode='rint')
                        if key_count < 128:
                            vt = pl.load(vtail, [scan_task * 128, 0], [128, 256], target_memory=pl.MemorySpace.Mat)
                        else:
                            vt = pl.load(vflat, [cache_row, 0], [128, 256], target_memory=pl.MemorySpace.Mat)
                        pv_acc = pl.matmul(pl.tile.move(probability, target_memory=pl.MemorySpace.Left), pl.tile.move(vt, target_memory=pl.MemorySpace.Right), out_dtype=pl.FP32)
                        total = pl.tile.add(pl.tile.row_expand_mul(total, pl.tile.reshape(correction, [query_rows, 1])), pv_acc)
                        maximum = next_maximum
                    weighted = pl.tile.cast(pl.tile.row_expand_div(total, pl.tile.reshape(pl.tile.maximums(denominator, 1.0), [query_rows, 1])), pl.BF16, mode='rint')
                    gpad = pl.load(gpacked, [packed_row, 0], [query_rows, 256], target_memory=pl.MemorySpace.Vec)
                    g = pl.tile.cast(pl.tile.fillpad_expand(gpad, [query_rows, 256], pad_value=0), pl.FP32)
                    sigmoid_value_exp = pl.tile.exp(pl.tile.neg(pl.tile.abs(g)))
                    sigmoid_value_pos = pl.tile.select(pl.tile.cmps(g, 0.0, cmp_type=5), pl.tile.full([query_rows, 256], dtype=pl.FP32, value=1.0), 0.0)
                    sigmoid_value = pl.tile.div(pl.tile.sub(sigmoid_value_exp, pl.tile.mul(sigmoid_value_pos, pl.tile.sub(sigmoid_value_exp, 1.0))), pl.tile.add(sigmoid_value_exp, 1.0), high_precision=True)
                    sigmoid = pl.tile.cast(sigmoid_value, pl.BF16, mode='rint')
                    result = pl.tile.cast(pl.tile.mul(pl.tile.cast(weighted, pl.FP32), pl.tile.cast(sigmoid, pl.FP32)), pl.BF16, mode='rint')
                    for token in pl.range(count):
                        for local_head in pl.range(6):
                            result_row = pl.tile.slice(result, [1, 256], [token * 6 + local_head, 0])
                            pl.store(result_row, [offset_row + token, (kvhead * 6 + local_head) * 256], out)
    return out


@pl.jit.inline
def gqa_paged_workers(q: pl.Tensor, gate: pl.Tensor, ktail: pl.Tensor, vtail: pl.Tensor, counts: pl.Tensor, row_offsets: pl.Tensor, positions: pl.Tensor, slots: pl.Tensor, tables: pl.Tensor, kpool: pl.Tensor, vpool: pl.Tensor, out: pl.Tensor, layer: pl.Scalar[pl.INT32], minimum_position: pl.Scalar[pl.INT32],
                                 qpacked: pl.Tensor, gpacked: pl.Tensor,
                                 include_prefill: pl.constexpr, include_decode: pl.constexpr,
                                 decode_rows: pl.constexpr, decode_lane_rows: pl.constexpr,
                                 wide_prefill: pl.constexpr, query_rows: pl.constexpr, lane_rows: pl.constexpr,
                                 striped_prefill: pl.constexpr = False):
    batch = pl.tensor.dim(counts, 0)
    rows = pl.tensor.dim(q, 0)
    decode_tasks = pl.cast(0, pl.INDEX)
    if include_decode:
        decode_tasks = batch * 2
    prefill_tasks = pl.cast(0, pl.INDEX)
    score_columns = 128
    rows_per_slot = decode_rows
    if include_prefill:
        query_tiles_bound = (rows + query_rows - 1) // query_rows + batch - 1
        prefill_tasks = query_tiles_bound * 12
        score_columns = 256
        rows_per_slot = query_rows
    logical_tasks = prefill_tasks + decode_tasks
    # Group tasks by KV head once both heads' long histories compete for cache.
    group_by_kv_head = pl.cast(0, pl.INT32)
    if wide_prefill:
        if batch == 1:
            if pl.read(positions, [0]) >= 73728:
                group_by_kv_head = pl.cast(1, pl.INT32)
    pool_blocks = pl.tensor.dim(kpool, 2)
    cache_rows = pl.tensor.dim(kpool, 0) * pl.tensor.dim(kpool, 1) * pool_blocks * 128
    kflat = pl.reshape(kpool, [cache_rows, 256])
    vflat = pl.reshape(vpool, [cache_rows, 256])
    # Assign each cluster a cyclic share of the query tiles to avoid a partial final wave.
    physical_blocks = pl.min(logical_tasks, pl.system.available_cluster_count())
    exchange_rows = physical_blocks * 3 * rows_per_slot
    score_exchange = pl.create_tensor([exchange_rows, score_columns], dtype=pl.BF16)
    probability_exchange = pl.create_tensor([exchange_rows, score_columns], dtype=pl.BF16)
    value_exchange = pl.create_tensor([exchange_rows, 256], dtype=pl.FP32)
    # One FFTS context and three GM exchange slots per physical cluster.
    ffts = pl.create_tensor([256], dtype=pl.INT64)
    with pl.spmd(physical_blocks, name_hint='qwen_paged_attention_swpipe'):
        pl.system.set_ffts(ffts)
        exchange_base = pl.tile.get_block_idx() * 3 * rows_per_slot
        for task in pl.range(pl.tile.get_block_idx(), logical_tasks, physical_blocks):
            if include_decode and task < decode_tasks:
                decode_seq = task // 2
                decode_head = task % 2
                decode_count = pl.read(counts, [decode_seq])
                if decode_count > 0 and decode_count <= 4:
                    decode_slot = pl.read(slots, [decode_seq])
                    decode_position = pl.read(positions, [decode_seq])
                    decode_offset = pl.read(row_offsets, [decode_seq])
                    decode_pages = (decode_position + decode_count + 127) // 128
                    decode_cache_base = (layer * 2 + decode_head) * pool_blocks
                    decode_query = pl.load(qpacked, [task * 32, 0], [decode_rows, 256], target_memory=pl.MemorySpace.Mat)
                    for decode_tick in pl.range(decode_pages + 2):
                        if decode_tick < decode_pages:
                            decode_key_page = pl.read(tables, [decode_slot, decode_tick])
                            if (decode_tick + 1) * 128 > decode_position + decode_count:
                                decode_key = pl.load(ktail, [task * 128, 0], [128, 256], target_memory=pl.MemorySpace.Mat)
                            elif (decode_tick + 1) * 128 <= decode_position:
                                decode_key = pl.load(kflat, [(decode_cache_base + decode_key_page) * 128, 0], [128, 256],
                                              target_memory=pl.MemorySpace.Mat, cache=pl.CachePolicy.BYPASS)
                            else:
                                # Page completed by this step's KV append must read through the cached view.
                                decode_key = pl.load(kflat, [(decode_cache_base + decode_key_page) * 128, 0], [128, 256],
                                              target_memory=pl.MemorySpace.Mat)
                            decode_raw = pl.tile.matmul(pl.tile.move(decode_query, target_memory=pl.MemorySpace.Left),
                                                 pl.tile.move(pl.tile.transpose_view(decode_key), target_memory=pl.MemorySpace.Right))
                            pl.store(decode_raw, [exchange_base + (decode_tick % 3) * decode_rows, 0], score_exchange)
                            pl.system.sync_set(GQA_SCORE_READY, pipe=pl.PipeType.FIX, ffts_mode=2, core_type=pl.KernelType.AIC)
                        if decode_tick >= 2:
                            decode_page = decode_tick - 2
                            decode_value_page = pl.read(tables, [decode_slot, decode_page])
                            if (decode_page + 1) * 128 > decode_position + decode_count:
                                decode_value = pl.load(vtail, [task * 128, 0], [128, 256], target_memory=pl.MemorySpace.Mat)
                            elif (decode_page + 1) * 128 <= decode_position:
                                decode_value = pl.load(vflat, [(decode_cache_base + decode_value_page) * 128, 0], [128, 256],
                                                target_memory=pl.MemorySpace.Mat, cache=pl.CachePolicy.BYPASS)
                            else:
                                # Page completed by this step's KV append must read through the cached view.
                                decode_value = pl.load(vflat, [(decode_cache_base + decode_value_page) * 128, 0], [128, 256],
                                                target_memory=pl.MemorySpace.Mat)
                            decode_transfer = exchange_base + (decode_page % 3) * decode_rows
                            pl.system.sync_wait(GQA_PROBABILITY_READY, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)
                            decode_probability = pl.load(probability_exchange, [decode_transfer, 0], [decode_rows, 128], target_memory=pl.MemorySpace.Mat)
                            decode_pv = pl.tile.matmul(pl.tile.move(decode_probability, target_memory=pl.MemorySpace.Left),
                                                pl.tile.move(decode_value, target_memory=pl.MemorySpace.Right))
                            pl.store(decode_pv, [decode_transfer, 0], value_exchange)
                            pl.system.sync_set(GQA_PV_READY, pipe=pl.PipeType.FIX, ffts_mode=2, core_type=pl.KernelType.AIC)
                    for decode_lane in pl.split_aiv(2, mode=pl.SplitMode.NONE):
                        decode_lane_row = decode_lane * decode_lane_rows
                        decode_max_init = pl.tile.full([1, decode_lane_rows], dtype=pl.FP32, value=-1e+30)
                        decode_denominator_init = pl.tile.full([1, decode_lane_rows], dtype=pl.FP32, value=0.0)
                        decode_numerator_init = pl.tile.full([decode_lane_rows, 256], dtype=pl.FP32, value=0.0)
                        decode_scale0_init = pl.tile.full([1, decode_lane_rows], dtype=pl.FP32, value=1.0)
                        decode_scale1_init = pl.tile.full([1, decode_lane_rows], dtype=pl.FP32, value=1.0)
                        decode_row_ids = pl.tile.cast(pl.tile.arange(pl.cast(decode_lane_row, pl.INT32), [1, decode_lane_rows], dtype=pl.INT32), pl.FP32)
                        decode_one = pl.tile.full([1, decode_lane_rows], dtype=pl.FP32, value=1.0)
                        decode_token1 = pl.tile.select(pl.tile.cmps(decode_row_ids, 6.0, cmp_type=5), decode_one, 0.0)
                        decode_token2 = pl.tile.select(pl.tile.cmps(decode_row_ids, 12.0, cmp_type=5), decode_one, 0.0)
                        decode_token3 = pl.tile.select(pl.tile.cmps(decode_row_ids, 18.0, cmp_type=5), decode_one, 0.0)
                        decode_token_offset = pl.tile.add(pl.tile.add(decode_token1, decode_token2), decode_token3)
                        decode_query_positions = pl.tile.reshape(pl.tile.adds(decode_token_offset, pl.cast(pl.cast(decode_position, pl.INT32), pl.FP32)), [decode_lane_rows, 1])
                        decode_query_valid = pl.tile.select(pl.tile.cmps(decode_row_ids, pl.cast(pl.cast(decode_count * 6, pl.INT32), pl.FP32), cmp_type=2), decode_one, 0.0)
                        decode_query_mask = pl.tile.reshape(decode_query_valid, [decode_lane_rows, 1])
                        decode_reduce_tmp = pl.create_tile([decode_lane_rows, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
                        for decode_tick, (decode_old_max, decode_old_denominator, decode_old_numerator, decode_pending0, decode_pending1) in pl.range(
                                decode_pages + 2, init_values=(decode_max_init, decode_denominator_init, decode_numerator_init, decode_scale0_init, decode_scale1_init)):
                            if decode_tick < decode_pages:
                                decode_transfer_row = exchange_base + (decode_tick % 3) * decode_rows + decode_lane_row
                                pl.system.sync_wait(GQA_SCORE_READY, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
                                decode_ready = pl.load(score_exchange, [decode_transfer_row, 0], [decode_lane_rows, 128], target_memory=pl.MemorySpace.Vec)
                                decode_rounded = pl.tile.cast(pl.tile.mul(pl.tile.cast(decode_ready, pl.FP32), 1.0 / 16), pl.BF16, mode='rint')
                                if decode_tick * 128 >= minimum_position and decode_tick * 128 + 127 <= decode_position:
                                    # Keep the full-decode_page mask local to this iteration. The branch result
                                    # can share tile storage with the mask built for a partial decode_page.
                                    decode_valid, = pl.yield_(pl.tile.row_expand_mul(pl.tile.full([decode_lane_rows, 128], dtype=pl.FP32, value=1.0), decode_query_mask))
                                else:
                                    decode_indices = pl.tile.cast(pl.tile.arange(pl.cast(decode_tick * 128, pl.INT32), [1, 128], dtype=pl.INT32), pl.FP32)
                                    decode_key_ones = pl.tile.full([1, 128], dtype=pl.FP32, value=1.0)
                                    decode_key_matrix = pl.tile.col_expand_mul(pl.tile.full([decode_lane_rows, 128], dtype=pl.FP32, value=1.0), decode_indices)
                                    decode_causal = pl.tile.select(pl.tile.cmps(pl.tile.row_expand_sub(decode_key_matrix, decode_query_positions), 0.0, cmp_type=3), pl.tile.full([decode_lane_rows, 128], dtype=pl.FP32, value=1.0), 0.0)
                                    decode_minimum = pl.tile.select(pl.tile.cmps(decode_indices, pl.cast(pl.cast(minimum_position, pl.INT32), pl.FP32), cmp_type=5), decode_key_ones, 0.0)
                                    decode_length = pl.tile.select(pl.tile.cmps(decode_indices, pl.cast(pl.cast(decode_position + decode_count - 1, pl.INT32), pl.FP32), cmp_type=3), decode_key_ones, 0.0)
                                    decode_valid, = pl.yield_(pl.tile.row_expand_mul(pl.tile.col_expand_mul(decode_causal, pl.tile.mul(decode_minimum, decode_length)), decode_query_mask))
                                decode_masked = pl.tile.add(pl.tile.mul(pl.tile.cast(decode_rounded, pl.FP32), decode_valid), pl.tile.mul(pl.tile.sub(decode_valid, 1.0), 1e+30))
                                decode_next_max = pl.tile.maximum(decode_old_max, pl.tile.reshape(pl.tile.row_max(decode_masked, decode_reduce_tmp), [1, decode_lane_rows]))
                                decode_correction = pl.tile.exp(pl.tile.sub(decode_old_max, decode_next_max))
                                decode_mass = pl.tile.mul(pl.tile.exp(pl.tile.row_expand_sub(decode_masked, pl.tile.reshape(decode_next_max, [decode_lane_rows, 1]))), decode_valid)
                                decode_denominator = pl.tile.add(pl.tile.mul(decode_old_denominator, decode_correction), pl.tile.reshape(pl.tile.row_sum(decode_mass, decode_reduce_tmp), [1, decode_lane_rows]))
                                pl.store(pl.tile.cast(decode_mass, pl.BF16, mode='rint'), [decode_transfer_row, 0], probability_exchange)
                                pl.system.sync_set(GQA_PROBABILITY_READY, pipe=pl.PipeType.MTE3, ffts_mode=2, core_type=pl.KernelType.AIV)
                                decode_next_maximum, decode_next_denominator, decode_next_scale = pl.yield_(decode_next_max, decode_denominator, decode_correction)
                            else:
                                decode_next_maximum, decode_next_denominator, decode_next_scale = pl.yield_(decode_old_max, decode_old_denominator, decode_pending1)
                            if decode_tick >= 2:
                                decode_transfer_row = exchange_base + ((decode_tick - 2) % 3) * decode_rows + decode_lane_row
                                pl.system.sync_wait(GQA_PV_READY, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
                                decode_pv_ready = pl.load(value_exchange, [decode_transfer_row, 0], [decode_lane_rows, 256], target_memory=pl.MemorySpace.Vec)
                                decode_next_numerator, = pl.yield_(pl.tile.add(pl.tile.row_expand_mul(decode_old_numerator, pl.tile.reshape(decode_pending0, [decode_lane_rows, 1])), decode_pv_ready))
                            else:
                                decode_next_numerator, = pl.yield_(decode_old_numerator)
                            decode_maximum, decode_denominator_final, decode_numerator, decode__, decode__ = pl.yield_(
                                decode_next_maximum, decode_next_denominator, decode_next_numerator, decode_pending1, decode_next_scale,
                            )
                        decode_weighted = pl.tile.cast(pl.tile.row_expand_div(decode_numerator, pl.tile.reshape(pl.tile.maximums(decode_denominator_final, 1.0), [decode_lane_rows, 1])), pl.BF16, mode='rint')
                        decode_gate = pl.tile.cast(pl.load(gpacked, [task * 32 + decode_lane_row, 0], [decode_lane_rows, 256], target_memory=pl.MemorySpace.Vec), pl.FP32)
                        decode_e = pl.tile.exp(pl.tile.neg(pl.tile.abs(decode_gate)))
                        decode_is_positive = pl.tile.select(pl.tile.cmps(decode_gate, 0.0, cmp_type=5), pl.tile.full([decode_lane_rows, 256], dtype=pl.FP32, value=1.0), 0.0)
                        decode_sigmoid = pl.tile.div(pl.tile.sub(decode_e, pl.tile.mul(decode_is_positive, pl.tile.sub(decode_e, 1.0))), pl.tile.add(decode_e, 1.0), high_precision=True)
                        decode_output = pl.tile.cast(pl.tile.mul(pl.tile.cast(decode_weighted, pl.FP32), pl.tile.cast(pl.tile.cast(decode_sigmoid, pl.BF16, mode='rint'), pl.FP32)), pl.BF16, mode='rint')
                        for decode_lane_index in pl.range(pl.min(decode_lane_rows, pl.max(0, decode_count * 6 - decode_lane_row))):
                            decode_packed_row = decode_lane_row + decode_lane_index
                            decode_output_row = pl.tile.slice(decode_output, [1, 256], [decode_lane_index, 0])
                            pl.store(decode_output_row, [decode_offset + decode_packed_row // 6, (decode_head * 6 + decode_packed_row % 6) * 256], out)
            else:
                if include_prefill:
                    prefill_task = task - decode_tasks
                    if group_by_kv_head == 1:
                        tiles_per_kv_head = prefill_tasks // 2
                        grouped_head = prefill_task // tiles_per_kv_head
                        task_in_kv_head = prefill_task % tiles_per_kv_head
                        tile_index, head = pl.yield_(task_in_kv_head // 6, grouped_head * 6 + task_in_kv_head % 6)
                    else:
                        tile_index, head = pl.yield_(prefill_task // 12, prefill_task % 12)
                    kvhead = head // 6
                    tile_prefix = 0
                    selected_seq = 0
                    query_start = 0
                    selected = 0
                    for candidate_seq in pl.range(batch):
                        candidate_count = pl.read(counts, [candidate_seq])
                        next_prefix = tile_prefix + (candidate_count + query_rows - 1) // query_rows
                        if tile_index >= tile_prefix:
                            if tile_index < next_prefix:
                                selected_seq = candidate_seq
                                query_start = (tile_index - tile_prefix) * query_rows
                                selected = 1
                        tile_prefix = next_prefix
                    if selected > 0:
                        if pl.read(counts, [selected_seq]) > 4:
                            seq = selected_seq
                            count = pl.read(counts, [seq])
                            slot = pl.read(slots, [seq])
                            position = pl.read(positions, [seq])
                            offset_row = pl.read(row_offsets, [seq])
                            query_count = pl.min(query_rows, count - query_start)
                            pages = (position + query_start + query_count + 127) // 128
                            queries = pl.load(q, [offset_row + query_start, head * 256],
                                              [query_rows, 256], valid_shape=[query_count, 256], target_memory=pl.MemorySpace.Mat)
                            groups = (pages + 1) // 2
                            # QK and probability for group g overlap with PV for group g-2.
                            # AIC waits for both AIV probability stores before PV reads a slot.
                            # Each AIV drains the previous PV before advancing to the next slot.
                            for tick in pl.range(groups + 2):
                                if tick < groups:
                                    group = tick
                                    produced_row = exchange_base + (tick % 3) * query_rows
                                    keys_first = pl.tile.create([256, 128], dtype=pl.BF16,
                                                                target_memory=pl.MemorySpace.Mat, transpose=True)
                                    keys_next = pl.tile.create([256, 128], dtype=pl.BF16,
                                                               target_memory=pl.MemorySpace.Mat, transpose=True)
                                    cache_tail = (seq * 2 + kvhead) * 128
                                    first_page = group * 2
                                    next_page = pl.min(first_page + 1, pages - 1)
                                    if first_page * 128 + 128 > position + count:
                                        first, = pl.yield_(pl.tile.gather_row(keys_first, ktail, [0, 0],
                                                                              [cache_tail, 0], [128, 256], transpose=True))
                                    else:
                                        page_row = ((layer * 2 + kvhead) * pool_blocks + pl.read(tables, [slot, first_page])) * 128
                                        first, = pl.yield_(pl.tile.gather_row(keys_first, kflat, [0, 0],
                                                                              [page_row, 0], [128, 256], transpose=True))
                                    if next_page * 128 + 128 > position + count:
                                        second, = pl.yield_(pl.tile.gather_row(keys_next, ktail, [0, 0],
                                                                              [cache_tail, 0], [128, 256], transpose=True))
                                    else:
                                        page_row = ((layer * 2 + kvhead) * pool_blocks + pl.read(tables, [slot, next_page])) * 128
                                        second, = pl.yield_(pl.tile.gather_row(keys_next, kflat, [0, 0],
                                                                              [page_row, 0], [128, 256], transpose=True))
                                    queries_left = pl.tile.move(queries, target_memory=pl.MemorySpace.Left)
                                    first_scores = pl.tile.matmul(queries_left, pl.tile.move(first, target_memory=pl.MemorySpace.Right))
                                    pl.store(first_scores, [produced_row, 0], score_exchange)
                                    next_scores = pl.tile.matmul(queries_left, pl.tile.move(second, target_memory=pl.MemorySpace.Right))
                                    pl.store(next_scores, [produced_row, 128], score_exchange)
                                    pl.system.sync_set(GQA_SCORE_READY, pipe=pl.PipeType.FIX, ffts_mode=2, core_type=pl.KernelType.AIC)
                                if tick >= 2:
                                    group = tick - 2
                                    consumed_row = exchange_base + (group % 3) * query_rows
                                    value_page_0 = group * 2
                                    value_page_1 = pl.min(value_page_0 + 1, pages - 1)
                                    cache_row_0 = ((layer * 2 + kvhead) * pool_blocks + pl.read(tables, [slot, value_page_0])) * 128
                                    cache_row_1 = ((layer * 2 + kvhead) * pool_blocks + pl.read(tables, [slot, value_page_1])) * 128
                                    if value_page_0 * 128 + 128 > position + count:
                                        v0 = pl.load(vtail, [(seq * 2 + kvhead) * 128, 0], [128, 256], target_memory=pl.MemorySpace.Mat)
                                    else:
                                        v0 = pl.load(vflat, [cache_row_0, 0], [128, 256], target_memory=pl.MemorySpace.Mat)
                                    if value_page_1 * 128 + 128 > position + count:
                                        v1 = pl.load(vtail, [(seq * 2 + kvhead) * 128, 0], [128, 256], target_memory=pl.MemorySpace.Mat)
                                    else:
                                        v1 = pl.load(vflat, [cache_row_1, 0], [128, 256], target_memory=pl.MemorySpace.Mat)
                                    # V is independent of the probability, so begin the page DMA first.
                                    pl.system.sync_wait(GQA_PROBABILITY_READY, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)
                                    p0 = pl.load(probability_exchange, [consumed_row, 0], [query_rows, 128], target_memory=pl.MemorySpace.Mat)
                                    partial_pv = pl.tile.matmul(pl.tile.move(p0, target_memory=pl.MemorySpace.Left),
                                                                pl.tile.move(v0, target_memory=pl.MemorySpace.Right))
                                    p1 = pl.load(probability_exchange, [consumed_row, 128], [query_rows, 128], target_memory=pl.MemorySpace.Mat)
                                    pv_acc = pl.tile.matmul_acc(partial_pv, pl.tile.move(p1, target_memory=pl.MemorySpace.Left),
                                                               pl.tile.move(v1, target_memory=pl.MemorySpace.Right))
                                    pl.store(pv_acc, [consumed_row, 0], value_exchange)
                                    pl.system.sync_set(GQA_PV_READY, pipe=pl.PipeType.FIX, ffts_mode=2, core_type=pl.KernelType.AIC)
                            if striped_prefill:
                                for aiv_id in pl.split_aiv(2, mode=pl.SplitMode.NONE):
                                    lane_offset_s0 = (aiv_id * 2 + 0) * lane_rows
                                    lane_count_s0 = pl.max(0, pl.min(lane_rows, query_count - lane_offset_s0))
                                    initial_maximum_s0 = pl.tile.full([1, lane_rows], dtype=pl.FP32, value=-1e+30)
                                    initial_denominator_s0 = pl.tile.full([1, lane_rows], dtype=pl.FP32, value=0.0)
                                    initial_total_s0 = pl.tile.full([lane_rows, 256], dtype=pl.FP32, value=0.0)
                                    lane_position_s0 = position + query_start + lane_offset_s0
                                    query_position_row_s0 = pl.tile.cast(
                                        pl.tile.arange(pl.cast(lane_position_s0, pl.INT32), [1, lane_rows], dtype=pl.INT32), pl.FP32)
                                    query_positions_s0 = pl.tile.reshape(query_position_row_s0, [lane_rows, 1])
                                    initial_scale0_s0 = pl.tile.full([1, lane_rows], dtype=pl.FP32, value=1.0)
                                    initial_scale1_s0 = pl.tile.full([1, lane_rows], dtype=pl.FP32, value=1.0)
                                    lane_offset_s1 = (aiv_id * 2 + 1) * lane_rows
                                    lane_count_s1 = pl.max(0, pl.min(lane_rows, query_count - lane_offset_s1))
                                    initial_maximum_s1 = pl.tile.full([1, lane_rows], dtype=pl.FP32, value=-1e+30)
                                    initial_denominator_s1 = pl.tile.full([1, lane_rows], dtype=pl.FP32, value=0.0)
                                    initial_total_s1 = pl.tile.full([lane_rows, 256], dtype=pl.FP32, value=0.0)
                                    lane_position_s1 = position + query_start + lane_offset_s1
                                    query_position_row_s1 = pl.tile.cast(
                                        pl.tile.arange(pl.cast(lane_position_s1, pl.INT32), [1, lane_rows], dtype=pl.INT32), pl.FP32)
                                    query_positions_s1 = pl.tile.reshape(query_position_row_s1, [lane_rows, 1])
                                    initial_scale0_s1 = pl.tile.full([1, lane_rows], dtype=pl.FP32, value=1.0)
                                    initial_scale1_s1 = pl.tile.full([1, lane_rows], dtype=pl.FP32, value=1.0)

                                    for tick, (current_maximum_s0, current_denominator_s0, current_total_s0, pending_scale0_s0, pending_scale1_s0,
                                               current_maximum_s1, current_denominator_s1, current_total_s1, pending_scale0_s1, pending_scale1_s1) in pl.range(
                                            groups + 2, init_values=(initial_maximum_s0, initial_denominator_s0, initial_total_s0, initial_scale0_s0, initial_scale1_s0,
                                                                     initial_maximum_s1, initial_denominator_s1, initial_total_s1, initial_scale0_s1, initial_scale1_s1)):
                                        if tick < groups:
                                            group = tick
                                            produced_row = exchange_base + (tick % 3) * query_rows
                                            pl.system.sync_wait(GQA_SCORE_READY, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
                                            ready_scores_s0 = pl.load(score_exchange, [produced_row + lane_offset_s0, 0], [lane_rows, 256], target_memory=pl.MemorySpace.Vec)
                                            raw_0_s0 = pl.tile.slice(ready_scores_s0, [lane_rows, 128], [0, 0])
                                            raw_1_s0 = pl.tile.slice(ready_scores_s0, [lane_rows, 128], [0, 128])
                                            first_query_s0 = position + query_start
                                            first_key_0_s0 = group * 256 + 0
                                            scores_0_s0 = pl.tile.cast(pl.tile.cast(pl.tile.mul(pl.tile.cast(raw_0_s0, pl.FP32), 1.0 / 16),
                                                                               pl.BF16, mode='rint'), pl.FP32)
                                            if first_key_0_s0 >= minimum_position and first_key_0_s0 + 127 <= first_query_s0:
                                                masked_0_s0, = pl.yield_(scores_0_s0)
                                            else:
                                                keys_0_s0 = pl.tile.cast(pl.tile.arange(pl.cast(first_key_0_s0, pl.INT32), [1, 128], dtype=pl.INT32), pl.FP32)
                                                positions_0_s0 = pl.tile.col_expand_mul(pl.tile.full([lane_rows, 128], dtype=pl.FP32, value=1.0), keys_0_s0)
                                                causal_diff_0_s0 = pl.tile.row_expand_sub(positions_0_s0, query_positions_s0)
                                                if first_key_0_s0 < minimum_position:
                                                    invalid_key_0_s0 = pl.tile.select(pl.tile.cmps(keys_0_s0, pl.cast(pl.cast(minimum_position, pl.INT32), pl.FP32), cmp_type=2),
                                                                                 pl.tile.full([1, 128], dtype=pl.FP32, value=1e30), 0.0)
                                                    mask_input_0_s0, = pl.yield_(pl.tile.col_expand_add(causal_diff_0_s0, invalid_key_0_s0))
                                                else:
                                                    mask_input_0_s0, = pl.yield_(causal_diff_0_s0)
                                                causal_mask_0_s0 = pl.tile.cmps(mask_input_0_s0, 0.0, cmp_type=3)
                                                masked_0_s0, = pl.yield_(pl.tile.select(causal_mask_0_s0, scores_0_s0, -1e30))
                                            first_key_1_s0 = group * 256 + 128
                                            scores_1_s0 = pl.tile.cast(pl.tile.cast(pl.tile.mul(pl.tile.cast(raw_1_s0, pl.FP32), 1.0 / 16),
                                                                               pl.BF16, mode='rint'), pl.FP32)
                                            if first_key_1_s0 >= minimum_position and first_key_1_s0 + 127 <= first_query_s0:
                                                masked_1_s0, = pl.yield_(scores_1_s0)
                                            else:
                                                keys_1_s0 = pl.tile.cast(pl.tile.arange(pl.cast(first_key_1_s0, pl.INT32), [1, 128], dtype=pl.INT32), pl.FP32)
                                                positions_1_s0 = pl.tile.col_expand_mul(pl.tile.full([lane_rows, 128], dtype=pl.FP32, value=1.0), keys_1_s0)
                                                causal_diff_1_s0 = pl.tile.row_expand_sub(positions_1_s0, query_positions_s0)
                                                if first_key_1_s0 < minimum_position:
                                                    invalid_key_1_s0 = pl.tile.select(pl.tile.cmps(keys_1_s0, pl.cast(pl.cast(minimum_position, pl.INT32), pl.FP32), cmp_type=2),
                                                                                 pl.tile.full([1, 128], dtype=pl.FP32, value=1e30), 0.0)
                                                    mask_input_1_s0, = pl.yield_(pl.tile.col_expand_add(causal_diff_1_s0, invalid_key_1_s0))
                                                else:
                                                    mask_input_1_s0, = pl.yield_(causal_diff_1_s0)
                                                causal_mask_1_s0 = pl.tile.cmps(mask_input_1_s0, 0.0, cmp_type=3)
                                                masked_1_s0, = pl.yield_(pl.tile.select(causal_mask_1_s0, scores_1_s0, -1e30))
                                            reduce_tmp_s0 = pl.tile.create([lane_rows, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
                                            peak_0_s0 = pl.tile.reshape(pl.tile.row_max(masked_0_s0, reduce_tmp_s0), [1, lane_rows])
                                            peak_1_s0 = pl.tile.reshape(pl.tile.row_max(masked_1_s0, reduce_tmp_s0), [1, lane_rows])
                                            next_maximum_s0 = pl.tile.maximum(current_maximum_s0, pl.tile.maximum(peak_0_s0, peak_1_s0))
                                            correction_s0 = pl.tile.exp(pl.tile.sub(current_maximum_s0, next_maximum_s0))
                                            # Masked logits exponentiate to zero once a valid score exists.
                                            # A wholly masked row must also keep zero probability.
                                            row_has_mass_s0 = pl.tile.select(pl.tile.cmps(next_maximum_s0, -1e30, cmp_type=4),
                                                                          pl.tile.full([1, lane_rows], dtype=pl.FP32, value=1.0), 0.0)
                                            active_mass_rows_s0 = pl.tile.reshape(row_has_mass_s0, [lane_rows, 1])
                                            if wide_prefill:
                                                maximum_column_s0 = pl.tile.reshape(next_maximum_s0, [lane_rows, 1])
                                                weight_0_s0 = pl.tile.exp(pl.tile.row_expand_sub(masked_0_s0, maximum_column_s0))
                                            else:
                                                maximum_column_s0 = pl.tile.reshape(next_maximum_s0, [lane_rows, 1])
                                                weight_0_s0 = pl.tile.row_expand_mul(
                                                    pl.tile.exp(pl.tile.row_expand_sub(masked_0_s0, maximum_column_s0)), active_mass_rows_s0)
                                            partial_sum_0_s0 = pl.tile.reshape(pl.tile.row_sum(weight_0_s0, reduce_tmp_s0), [1, lane_rows])
                                            probability_0_s0 = pl.tile.cast(weight_0_s0, pl.BF16, mode='rint')
                                            if wide_prefill:
                                                weight_1_s0 = pl.tile.exp(pl.tile.row_expand_sub(masked_1_s0, maximum_column_s0))
                                            else:
                                                weight_1_s0 = pl.tile.row_expand_mul(
                                                    pl.tile.exp(pl.tile.row_expand_sub(masked_1_s0, maximum_column_s0)), active_mass_rows_s0)
                                            partial_sum_1_s0 = pl.tile.reshape(pl.tile.row_sum(weight_1_s0, reduce_tmp_s0), [1, lane_rows])
                                            probability_1_s0 = pl.tile.cast(weight_1_s0, pl.BF16, mode='rint')
                                            pl.store(probability_0_s0, [produced_row + lane_offset_s0, 0], probability_exchange)
                                            pl.store(probability_1_s0, [produced_row + lane_offset_s0, 128], probability_exchange)
                                            next_denominator_s0 = pl.tile.add(pl.tile.mul(current_denominator_s0, correction_s0),
                                                                           pl.tile.add(partial_sum_0_s0, partial_sum_1_s0))
                                            ready_scores_s1 = pl.load(score_exchange, [produced_row + lane_offset_s1, 0], [lane_rows, 256], target_memory=pl.MemorySpace.Vec)
                                            raw_0_s1 = pl.tile.slice(ready_scores_s1, [lane_rows, 128], [0, 0])
                                            raw_1_s1 = pl.tile.slice(ready_scores_s1, [lane_rows, 128], [0, 128])
                                            first_query_s1 = position + query_start
                                            first_key_0_s1 = group * 256 + 0
                                            scores_0_s1 = pl.tile.cast(pl.tile.cast(pl.tile.mul(pl.tile.cast(raw_0_s1, pl.FP32), 1.0 / 16),
                                                                               pl.BF16, mode='rint'), pl.FP32)
                                            if first_key_0_s1 >= minimum_position and first_key_0_s1 + 127 <= first_query_s1:
                                                masked_0_s1, = pl.yield_(scores_0_s1)
                                            else:
                                                keys_0_s1 = pl.tile.cast(pl.tile.arange(pl.cast(first_key_0_s1, pl.INT32), [1, 128], dtype=pl.INT32), pl.FP32)
                                                positions_0_s1 = pl.tile.col_expand_mul(pl.tile.full([lane_rows, 128], dtype=pl.FP32, value=1.0), keys_0_s1)
                                                causal_diff_0_s1 = pl.tile.row_expand_sub(positions_0_s1, query_positions_s1)
                                                if first_key_0_s1 < minimum_position:
                                                    invalid_key_0_s1 = pl.tile.select(pl.tile.cmps(keys_0_s1, pl.cast(pl.cast(minimum_position, pl.INT32), pl.FP32), cmp_type=2),
                                                                                 pl.tile.full([1, 128], dtype=pl.FP32, value=1e30), 0.0)
                                                    mask_input_0_s1, = pl.yield_(pl.tile.col_expand_add(causal_diff_0_s1, invalid_key_0_s1))
                                                else:
                                                    mask_input_0_s1, = pl.yield_(causal_diff_0_s1)
                                                causal_mask_0_s1 = pl.tile.cmps(mask_input_0_s1, 0.0, cmp_type=3)
                                                masked_0_s1, = pl.yield_(pl.tile.select(causal_mask_0_s1, scores_0_s1, -1e30))
                                            first_key_1_s1 = group * 256 + 128
                                            scores_1_s1 = pl.tile.cast(pl.tile.cast(pl.tile.mul(pl.tile.cast(raw_1_s1, pl.FP32), 1.0 / 16),
                                                                               pl.BF16, mode='rint'), pl.FP32)
                                            if first_key_1_s1 >= minimum_position and first_key_1_s1 + 127 <= first_query_s1:
                                                masked_1_s1, = pl.yield_(scores_1_s1)
                                            else:
                                                keys_1_s1 = pl.tile.cast(pl.tile.arange(pl.cast(first_key_1_s1, pl.INT32), [1, 128], dtype=pl.INT32), pl.FP32)
                                                positions_1_s1 = pl.tile.col_expand_mul(pl.tile.full([lane_rows, 128], dtype=pl.FP32, value=1.0), keys_1_s1)
                                                causal_diff_1_s1 = pl.tile.row_expand_sub(positions_1_s1, query_positions_s1)
                                                if first_key_1_s1 < minimum_position:
                                                    invalid_key_1_s1 = pl.tile.select(pl.tile.cmps(keys_1_s1, pl.cast(pl.cast(minimum_position, pl.INT32), pl.FP32), cmp_type=2),
                                                                                 pl.tile.full([1, 128], dtype=pl.FP32, value=1e30), 0.0)
                                                    mask_input_1_s1, = pl.yield_(pl.tile.col_expand_add(causal_diff_1_s1, invalid_key_1_s1))
                                                else:
                                                    mask_input_1_s1, = pl.yield_(causal_diff_1_s1)
                                                causal_mask_1_s1 = pl.tile.cmps(mask_input_1_s1, 0.0, cmp_type=3)
                                                masked_1_s1, = pl.yield_(pl.tile.select(causal_mask_1_s1, scores_1_s1, -1e30))
                                            reduce_tmp_s1 = pl.tile.create([lane_rows, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
                                            peak_0_s1 = pl.tile.reshape(pl.tile.row_max(masked_0_s1, reduce_tmp_s1), [1, lane_rows])
                                            peak_1_s1 = pl.tile.reshape(pl.tile.row_max(masked_1_s1, reduce_tmp_s1), [1, lane_rows])
                                            next_maximum_s1 = pl.tile.maximum(current_maximum_s1, pl.tile.maximum(peak_0_s1, peak_1_s1))
                                            correction_s1 = pl.tile.exp(pl.tile.sub(current_maximum_s1, next_maximum_s1))
                                            # Masked logits exponentiate to zero once a valid score exists.
                                            # A wholly masked row must also keep zero probability.
                                            row_has_mass_s1 = pl.tile.select(pl.tile.cmps(next_maximum_s1, -1e30, cmp_type=4),
                                                                          pl.tile.full([1, lane_rows], dtype=pl.FP32, value=1.0), 0.0)
                                            active_mass_rows_s1 = pl.tile.reshape(row_has_mass_s1, [lane_rows, 1])
                                            if wide_prefill:
                                                maximum_column_s1 = pl.tile.reshape(next_maximum_s1, [lane_rows, 1])
                                                weight_0_s1 = pl.tile.exp(pl.tile.row_expand_sub(masked_0_s1, maximum_column_s1))
                                            else:
                                                maximum_column_s1 = pl.tile.reshape(next_maximum_s1, [lane_rows, 1])
                                                weight_0_s1 = pl.tile.row_expand_mul(
                                                    pl.tile.exp(pl.tile.row_expand_sub(masked_0_s1, maximum_column_s1)), active_mass_rows_s1)
                                            partial_sum_0_s1 = pl.tile.reshape(pl.tile.row_sum(weight_0_s1, reduce_tmp_s1), [1, lane_rows])
                                            probability_0_s1 = pl.tile.cast(weight_0_s1, pl.BF16, mode='rint')
                                            if wide_prefill:
                                                weight_1_s1 = pl.tile.exp(pl.tile.row_expand_sub(masked_1_s1, maximum_column_s1))
                                            else:
                                                weight_1_s1 = pl.tile.row_expand_mul(
                                                    pl.tile.exp(pl.tile.row_expand_sub(masked_1_s1, maximum_column_s1)), active_mass_rows_s1)
                                            partial_sum_1_s1 = pl.tile.reshape(pl.tile.row_sum(weight_1_s1, reduce_tmp_s1), [1, lane_rows])
                                            probability_1_s1 = pl.tile.cast(weight_1_s1, pl.BF16, mode='rint')
                                            pl.store(probability_0_s1, [produced_row + lane_offset_s1, 0], probability_exchange)
                                            pl.store(probability_1_s1, [produced_row + lane_offset_s1, 128], probability_exchange)
                                            next_denominator_s1 = pl.tile.add(pl.tile.mul(current_denominator_s1, correction_s1),
                                                                           pl.tile.add(partial_sum_0_s1, partial_sum_1_s1))
                                            pl.system.sync_set(GQA_PROBABILITY_READY, pipe=pl.PipeType.MTE3, ffts_mode=2, core_type=pl.KernelType.AIV)
                                            maximum_after_s0, denominator_after_s0, scale_after_s0, maximum_after_s1, denominator_after_s1, scale_after_s1 = pl.yield_(
                                                next_maximum_s0, next_denominator_s0, correction_s0, next_maximum_s1, next_denominator_s1, correction_s1)
                                        else:
                                            maximum_after_s0, denominator_after_s0, scale_after_s0, maximum_after_s1, denominator_after_s1, scale_after_s1 = pl.yield_(
                                                current_maximum_s0, current_denominator_s0, pending_scale1_s0, current_maximum_s1, current_denominator_s1, pending_scale1_s1)
                                        if tick >= 2:
                                            group = tick - 2
                                            consumed_row = exchange_base + (group % 3) * query_rows
                                            pl.system.sync_wait(GQA_PV_READY, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
                                            pv_s0 = pl.load(value_exchange, [consumed_row + lane_offset_s0, 0],
                                                            [lane_rows, 256], target_memory=pl.MemorySpace.Vec)
                                            updated_s0 = pl.tile.add(pl.tile.row_expand_mul(current_total_s0, pl.tile.reshape(pending_scale0_s0, [lane_rows, 1])), pv_s0)
                                            pv_s1 = pl.load(value_exchange, [consumed_row + lane_offset_s1, 0],
                                                            [lane_rows, 256], target_memory=pl.MemorySpace.Vec)
                                            updated_s1 = pl.tile.add(pl.tile.row_expand_mul(current_total_s1, pl.tile.reshape(pending_scale0_s1, [lane_rows, 1])), pv_s1)
                                            total_after_s0, total_after_s1 = pl.yield_(updated_s0, updated_s1)
                                        else:
                                            total_after_s0, total_after_s1 = pl.yield_(current_total_s0, current_total_s1)
                                        maximum_s0, denominator_s0, total_s0, scale0_s0, scale1_s0, maximum_s1, denominator_s1, total_s1, scale0_s1, scale1_s1 = pl.yield_(
                                            maximum_after_s0, denominator_after_s0, total_after_s0, pending_scale1_s0, scale_after_s0,
                                            maximum_after_s1, denominator_after_s1, total_after_s1, pending_scale1_s1, scale_after_s1)
                                    if lane_count_s0 > 0:
                                        for gate_half_s0 in pl.range(2):
                                            gate_col_s0 = gate_half_s0 * 128
                                            total_slice_s0 = pl.tile.slice(total_s0, [lane_rows, 128], [0, gate_col_s0])
                                            half_weighted_s0 = pl.tile.cast(pl.tile.row_expand_div(total_slice_s0, pl.tile.reshape(pl.tile.maximums(denominator_s0, 1.0), [lane_rows, 1])), pl.BF16, mode='rint')
                                            half_gpad_s0 = pl.load(gate, [offset_row + query_start + lane_offset_s0, head * 256 + gate_col_s0], [lane_rows, 128], valid_shape=[lane_count_s0, 128], target_memory=pl.MemorySpace.Vec)
                                            half_g_s0 = pl.tile.cast(pl.tile.fillpad_expand(half_gpad_s0, [lane_rows, 128], pad_value=0), pl.FP32)
                                            half_sigmoid_value_exp_s0 = pl.tile.exp(pl.tile.neg(pl.tile.abs(half_g_s0)))
                                            half_sigmoid_value_pos_s0 = pl.tile.select(pl.tile.cmps(half_g_s0, 0.0, cmp_type=5), pl.tile.full([lane_rows, 128], dtype=pl.FP32, value=1.0), 0.0)
                                            half_sigmoid_value_s0 = pl.tile.div(pl.tile.sub(half_sigmoid_value_exp_s0, pl.tile.mul(half_sigmoid_value_pos_s0, pl.tile.sub(half_sigmoid_value_exp_s0, 1.0))), pl.tile.add(half_sigmoid_value_exp_s0, 1.0), high_precision=True)
                                            half_sigmoid_s0 = pl.tile.cast(half_sigmoid_value_s0, pl.BF16, mode='rint')
                                            half_result_s0 = pl.tile.cast(pl.tile.mul(pl.tile.cast(half_weighted_s0, pl.FP32), pl.tile.cast(half_sigmoid_s0, pl.FP32)), pl.BF16, mode='rint')
                                            half_result_s0 = pl.set_validshape(half_result_s0, lane_count_s0, 128)
                                            pl.store(half_result_s0, [offset_row + query_start + lane_offset_s0, head * 256 + gate_col_s0], out)
                                    if lane_count_s1 > 0:
                                        for gate_half_s1 in pl.range(2):
                                            gate_col_s1 = gate_half_s1 * 128
                                            total_slice_s1 = pl.tile.slice(total_s1, [lane_rows, 128], [0, gate_col_s1])
                                            half_weighted_s1 = pl.tile.cast(pl.tile.row_expand_div(total_slice_s1, pl.tile.reshape(pl.tile.maximums(denominator_s1, 1.0), [lane_rows, 1])), pl.BF16, mode='rint')
                                            half_gpad_s1 = pl.load(gate, [offset_row + query_start + lane_offset_s1, head * 256 + gate_col_s1], [lane_rows, 128], valid_shape=[lane_count_s1, 128], target_memory=pl.MemorySpace.Vec)
                                            half_g_s1 = pl.tile.cast(pl.tile.fillpad_expand(half_gpad_s1, [lane_rows, 128], pad_value=0), pl.FP32)
                                            half_sigmoid_value_exp_s1 = pl.tile.exp(pl.tile.neg(pl.tile.abs(half_g_s1)))
                                            half_sigmoid_value_pos_s1 = pl.tile.select(pl.tile.cmps(half_g_s1, 0.0, cmp_type=5), pl.tile.full([lane_rows, 128], dtype=pl.FP32, value=1.0), 0.0)
                                            half_sigmoid_value_s1 = pl.tile.div(pl.tile.sub(half_sigmoid_value_exp_s1, pl.tile.mul(half_sigmoid_value_pos_s1, pl.tile.sub(half_sigmoid_value_exp_s1, 1.0))), pl.tile.add(half_sigmoid_value_exp_s1, 1.0), high_precision=True)
                                            half_sigmoid_s1 = pl.tile.cast(half_sigmoid_value_s1, pl.BF16, mode='rint')
                                            half_result_s1 = pl.tile.cast(pl.tile.mul(pl.tile.cast(half_weighted_s1, pl.FP32), pl.tile.cast(half_sigmoid_s1, pl.FP32)), pl.BF16, mode='rint')
                                            half_result_s1 = pl.set_validshape(half_result_s1, lane_count_s1, 128)
                                            pl.store(half_result_s1, [offset_row + query_start + lane_offset_s1, head * 256 + gate_col_s1], out)
                            else:
                                for aiv_id in pl.split_aiv(2, mode=pl.SplitMode.NONE):
                                    lane_offset = aiv_id * lane_rows
                                    lane_count = pl.max(0, pl.min(lane_rows, query_count - lane_offset))
                                    initial_maximum = pl.tile.full([1, lane_rows], dtype=pl.FP32, value=-1e+30)
                                    initial_denominator = pl.tile.full([1, lane_rows], dtype=pl.FP32, value=0.0)
                                    initial_total = pl.tile.full([lane_rows, 256], dtype=pl.FP32, value=0.0)
                                    lane_position = position + query_start + lane_offset
                                    query_position_row = pl.tile.cast(
                                        pl.tile.arange(pl.cast(lane_position, pl.INT32), [1, lane_rows], dtype=pl.INT32), pl.FP32)
                                    query_positions = pl.tile.reshape(query_position_row, [lane_rows, 1])
                                    initial_scale0 = pl.tile.full([1, lane_rows], dtype=pl.FP32, value=1.0)
                                    initial_scale1 = pl.tile.full([1, lane_rows], dtype=pl.FP32, value=1.0)
                                    for tick, (current_maximum, current_denominator, current_total, pending_scale0, pending_scale1) in pl.range(
                                            groups + 2, init_values=(initial_maximum, initial_denominator, initial_total, initial_scale0, initial_scale1)):
                                        if tick < groups:
                                            group = tick
                                            produced_row = exchange_base + (tick % 3) * query_rows
                                            pl.system.sync_wait(GQA_SCORE_READY, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
                                            ready_scores = pl.load(score_exchange, [produced_row + lane_offset, 0], [lane_rows, 256], target_memory=pl.MemorySpace.Vec)
                                            raw_0 = pl.tile.slice(ready_scores, [lane_rows, 128], [0, 0])
                                            raw_1 = pl.tile.slice(ready_scores, [lane_rows, 128], [0, 128])
                                            first_query = position + query_start
                                            first_key_0 = group * 256 + 0
                                            scores_0 = pl.tile.cast(pl.tile.cast(pl.tile.mul(pl.tile.cast(raw_0, pl.FP32), 1.0 / 16),
                                                                               pl.BF16, mode='rint'), pl.FP32)
                                            if first_key_0 >= minimum_position and first_key_0 + 127 <= first_query:
                                                masked_0, = pl.yield_(scores_0)
                                            else:
                                                keys_0 = pl.tile.cast(pl.tile.arange(pl.cast(first_key_0, pl.INT32), [1, 128], dtype=pl.INT32), pl.FP32)
                                                positions_0 = pl.tile.col_expand_mul(pl.tile.full([lane_rows, 128], dtype=pl.FP32, value=1.0), keys_0)
                                                causal_diff_0 = pl.tile.row_expand_sub(positions_0, query_positions)
                                                if first_key_0 < minimum_position:
                                                    invalid_key_0 = pl.tile.select(pl.tile.cmps(keys_0, pl.cast(pl.cast(minimum_position, pl.INT32), pl.FP32), cmp_type=2),
                                                                                 pl.tile.full([1, 128], dtype=pl.FP32, value=1e30), 0.0)
                                                    mask_input_0, = pl.yield_(pl.tile.col_expand_add(causal_diff_0, invalid_key_0))
                                                else:
                                                    mask_input_0, = pl.yield_(causal_diff_0)
                                                causal_mask_0 = pl.tile.cmps(mask_input_0, 0.0, cmp_type=3)
                                                masked_0, = pl.yield_(pl.tile.select(causal_mask_0, scores_0, -1e30))
                                            first_key_1 = group * 256 + 128
                                            scores_1 = pl.tile.cast(pl.tile.cast(pl.tile.mul(pl.tile.cast(raw_1, pl.FP32), 1.0 / 16),
                                                                               pl.BF16, mode='rint'), pl.FP32)
                                            if first_key_1 >= minimum_position and first_key_1 + 127 <= first_query:
                                                masked_1, = pl.yield_(scores_1)
                                            else:
                                                keys_1 = pl.tile.cast(pl.tile.arange(pl.cast(first_key_1, pl.INT32), [1, 128], dtype=pl.INT32), pl.FP32)
                                                positions_1 = pl.tile.col_expand_mul(pl.tile.full([lane_rows, 128], dtype=pl.FP32, value=1.0), keys_1)
                                                causal_diff_1 = pl.tile.row_expand_sub(positions_1, query_positions)
                                                if first_key_1 < minimum_position:
                                                    invalid_key_1 = pl.tile.select(pl.tile.cmps(keys_1, pl.cast(pl.cast(minimum_position, pl.INT32), pl.FP32), cmp_type=2),
                                                                                 pl.tile.full([1, 128], dtype=pl.FP32, value=1e30), 0.0)
                                                    mask_input_1, = pl.yield_(pl.tile.col_expand_add(causal_diff_1, invalid_key_1))
                                                else:
                                                    mask_input_1, = pl.yield_(causal_diff_1)
                                                causal_mask_1 = pl.tile.cmps(mask_input_1, 0.0, cmp_type=3)
                                                masked_1, = pl.yield_(pl.tile.select(causal_mask_1, scores_1, -1e30))
                                            reduce_tmp = pl.tile.create([lane_rows, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
                                            peak_0 = pl.tile.reshape(pl.tile.row_max(masked_0, reduce_tmp), [1, lane_rows])
                                            peak_1 = pl.tile.reshape(pl.tile.row_max(masked_1, reduce_tmp), [1, lane_rows])
                                            next_maximum = pl.tile.maximum(current_maximum, pl.tile.maximum(peak_0, peak_1))
                                            correction = pl.tile.exp(pl.tile.sub(current_maximum, next_maximum))
                                            # Masked logits exponentiate to zero once a valid score exists.
                                            # A wholly masked row must also keep zero probability.
                                            row_has_mass = pl.tile.select(pl.tile.cmps(next_maximum, -1e30, cmp_type=4),
                                                                          pl.tile.full([1, lane_rows], dtype=pl.FP32, value=1.0), 0.0)
                                            active_mass_rows = pl.tile.reshape(row_has_mass, [lane_rows, 1])
                                            if wide_prefill:
                                                # In an empty row scores are at most -1e30. Subtracting zero
                                                # makes exp underflow to zero, with no post-exp matrix mask.
                                                exp_maximum = pl.tile.select(pl.tile.cmps(next_maximum, -1e30, cmp_type=4),
                                                                             next_maximum, 0.0)
                                                maximum_column = pl.tile.reshape(exp_maximum, [lane_rows, 1])
                                                weight_0 = pl.tile.exp(pl.tile.row_expand_sub(masked_0, maximum_column))
                                            else:
                                                maximum_column = pl.tile.reshape(next_maximum, [lane_rows, 1])
                                                weight_0 = pl.tile.row_expand_mul(
                                                    pl.tile.exp(pl.tile.row_expand_sub(masked_0, maximum_column)), active_mass_rows)
                                            partial_sum_0 = pl.tile.reshape(pl.tile.row_sum(weight_0, reduce_tmp), [1, lane_rows])
                                            probability_0 = pl.tile.cast(weight_0, pl.BF16, mode='rint')
                                            if wide_prefill:
                                                weight_1 = pl.tile.exp(pl.tile.row_expand_sub(masked_1, maximum_column))
                                            else:
                                                weight_1 = pl.tile.row_expand_mul(
                                                    pl.tile.exp(pl.tile.row_expand_sub(masked_1, maximum_column)), active_mass_rows)
                                            partial_sum_1 = pl.tile.reshape(pl.tile.row_sum(weight_1, reduce_tmp), [1, lane_rows])
                                            probability_1 = pl.tile.cast(weight_1, pl.BF16, mode='rint')
                                            pl.store(probability_0, [produced_row + lane_offset, 0], probability_exchange)
                                            pl.store(probability_1, [produced_row + lane_offset, 128], probability_exchange)
                                            pl.system.sync_set(GQA_PROBABILITY_READY, pipe=pl.PipeType.MTE3, ffts_mode=2, core_type=pl.KernelType.AIV)
                                            next_denominator = pl.tile.add(pl.tile.mul(current_denominator, correction),
                                                                           pl.tile.add(partial_sum_0, partial_sum_1))
                                            maximum_after, denominator_after, scale_after = pl.yield_(next_maximum, next_denominator, correction)
                                        else:
                                            maximum_after, denominator_after, scale_after = pl.yield_(current_maximum, current_denominator, pending_scale1)
                                        if tick >= 2:
                                            group = tick - 2
                                            consumed_row = exchange_base + (group % 3) * query_rows
                                            pl.system.sync_wait(GQA_PV_READY, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
                                            pv = pl.load(value_exchange, [consumed_row + lane_offset, 0], [lane_rows, 256], target_memory=pl.MemorySpace.Vec)
                                            total_after, = pl.yield_(pl.tile.add(pl.tile.row_expand_mul(current_total, pl.tile.reshape(pending_scale0, [lane_rows, 1])), pv))
                                        else:
                                            total_after, = pl.yield_(current_total)
                                        maximum, denominator, total, scale0, scale1 = pl.yield_(maximum_after, denominator_after, total_after, pending_scale1, scale_after)
                                    if lane_count > 0:
                                        final_lane = aiv_id
                                        if wide_prefill:
                                            for gate_half in pl.range(2):
                                                gate_col = gate_half * 128
                                                total_slice = pl.tile.slice(total, [lane_rows, 128], [0, gate_col])
                                                half_weighted = pl.tile.cast(pl.tile.row_expand_div(total_slice, pl.tile.reshape(pl.tile.maximums(denominator, 1.0), [lane_rows, 1])), pl.BF16, mode='rint')
                                                half_gpad = pl.load(gate, [offset_row + query_start + final_lane * lane_rows, head * 256 + gate_col], [lane_rows, 128], valid_shape=[lane_count, 128], target_memory=pl.MemorySpace.Vec)
                                                half_g = pl.tile.cast(pl.tile.fillpad_expand(half_gpad, [lane_rows, 128], pad_value=0), pl.FP32)
                                                half_sigmoid_value_exp = pl.tile.exp(pl.tile.neg(pl.tile.abs(half_g)))
                                                half_sigmoid_value_pos = pl.tile.select(pl.tile.cmps(half_g, 0.0, cmp_type=5), pl.tile.full([lane_rows, 128], dtype=pl.FP32, value=1.0), 0.0)
                                                half_sigmoid_value = pl.tile.div(pl.tile.sub(half_sigmoid_value_exp, pl.tile.mul(half_sigmoid_value_pos, pl.tile.sub(half_sigmoid_value_exp, 1.0))), pl.tile.add(half_sigmoid_value_exp, 1.0), high_precision=True)
                                                half_sigmoid = pl.tile.cast(half_sigmoid_value, pl.BF16, mode='rint')
                                                half_result = pl.tile.cast(pl.tile.mul(pl.tile.cast(half_weighted, pl.FP32), pl.tile.cast(half_sigmoid, pl.FP32)), pl.BF16, mode='rint')
                                                half_result = pl.set_validshape(half_result, lane_count, 128)
                                                pl.store(half_result, [offset_row + query_start + final_lane * lane_rows, head * 256 + gate_col], out)
                                        else:
                                            weighted = pl.tile.cast(pl.tile.row_expand_div(total, pl.tile.reshape(pl.tile.maximums(denominator, 1.0), [lane_rows, 1])), pl.BF16, mode='rint')
                                            gpad = pl.load(gate, [offset_row + query_start + final_lane * lane_rows, head * 256], [lane_rows, 256], valid_shape=[lane_count, 256], target_memory=pl.MemorySpace.Vec)
                                            g = pl.tile.cast(pl.tile.fillpad_expand(gpad, [lane_rows, 256], pad_value=0), pl.FP32)
                                            sigmoid_value_exp = pl.tile.exp(pl.tile.neg(pl.tile.abs(g)))
                                            sigmoid_value_pos = pl.tile.select(pl.tile.cmps(g, 0.0, cmp_type=5), pl.tile.full([lane_rows, 256], dtype=pl.FP32, value=1.0), 0.0)
                                            sigmoid_value = pl.tile.div(pl.tile.sub(sigmoid_value_exp, pl.tile.mul(sigmoid_value_pos, pl.tile.sub(sigmoid_value_exp, 1.0))), pl.tile.add(sigmoid_value_exp, 1.0), high_precision=True)
                                            sigmoid = pl.tile.cast(sigmoid_value, pl.BF16, mode='rint')
                                            result = pl.tile.cast(pl.tile.mul(pl.tile.cast(weighted, pl.FP32), pl.tile.cast(sigmoid, pl.FP32)), pl.BF16, mode='rint')
                                            result = pl.set_validshape(result, lane_count, 256)
                                            pl.store(result, [offset_row + query_start + final_lane * lane_rows, head * 256], out)
    return out


@pl.jit.inline
def _gqa_wide_store_gated_stripe(
    acc: pl.Tile[[32, 256], pl.FP32, pl.Mem.Vec],
    den: pl.Tile[[1, 32], pl.FP32, pl.Mem.Vec],
    gate: pl.Tensor, out: pl.Tensor,
    row_base: pl.Scalar[pl.INDEX], col_base: pl.Scalar[pl.INDEX], valid_rows: pl.Scalar[pl.INDEX],
):
    w = pl.tile.cast(pl.tile.row_expand_div(acc, pl.tile.reshape(pl.tile.maximums(den, 1.0), [32, 1])), pl.BF16, mode='rint')
    g_pad = pl.load(gate, [row_base, col_base], [32, 256], valid_shape=[valid_rows, 256], target_memory=pl.MemorySpace.Vec)
    g = pl.tile.cast(pl.tile.fillpad_expand(g_pad, [32, 256], pad_value=0), pl.FP32)
    e = pl.tile.exp(pl.tile.neg(pl.tile.abs(g)))
    p = pl.tile.select(pl.tile.cmps(g, 0.0, cmp_type=5), pl.tile.full([32, 256], dtype=pl.FP32, value=1.0), 0.0)
    s = pl.tile.cast(pl.tile.div(pl.tile.sub(e, pl.tile.mul(p, pl.tile.sub(e, 1.0))), pl.tile.add(e, 1.0), high_precision=True), pl.BF16, mode='rint')
    r = pl.set_validshape(pl.tile.cast(pl.tile.mul(pl.tile.cast(w, pl.FP32), pl.tile.cast(s, pl.FP32)), pl.BF16, mode='rint'), valid_rows, 256)
    pl.store(r, [row_base, col_base], out)


@pl.jit.inline
def _gqa_wide_swpipe_workers(
    q_wide: pl.Tensor,
    kflat: pl.Tensor,
    vflat: pl.Tensor,
    ktail: pl.Tensor,
    vtail: pl.Tensor,
    tables: pl.Tensor,
    slots: pl.Tensor,
    tile_meta: pl.Tensor,
    gate: pl.Tensor,
    out: pl.Tensor,
    layer: pl.Scalar[pl.INT32],
    pool_blocks: pl.Scalar[pl.INDEX],
    logical_tasks: pl.Scalar[pl.INDEX],
):
    # 2 Q heads x 64 tokens = 128 rows per Cube task (2x KV sharing, full M=128 Cube, ~20KB AIV binary)
    physical_blocks = pl.min(logical_tasks, pl.system.available_cluster_count())
    ffts = pl.create_tensor([256], dtype=pl.INT64)
    score_ex = pl.create_tensor([physical_blocks * 3 * 256, 128], dtype=pl.BF16)
    prob_ex = pl.create_tensor([physical_blocks * 3 * 256, 128], dtype=pl.BF16)
    val_ex = pl.create_tensor([physical_blocks * 3 * 128, 256], dtype=pl.FP32)
    with pl.spmd(physical_blocks, name_hint='qwen_wide_prefill_swpipe'):
        pl.system.set_ffts(ffts)
        pl.system.cacheinvalid()
        block = pl.tile.get_block_idx()
        tasks_per_kv = logical_tasks // 2
        ex_base_256 = block * (3 * 256)
        ex_base_128 = block * (3 * 128)

        for task in pl.range(block, logical_tasks, physical_blocks):
            kvhead = task // tasks_per_kv
            in_kv = task % tasks_per_kv
            tile_index = in_kv // 3
            pair_in_kv = in_kv % 3
            pair_id = kvhead * 3 + pair_in_kv
            q_toks = pl.read(tile_meta, [tile_index, 2])
            if q_toks > 0:
                seq = pl.read(tile_meta, [tile_index, 0])
                query_start = pl.read(tile_meta, [tile_index, 1])
                full_pages = pl.read(tile_meta, [tile_index, 3])
                total_pages = pl.read(tile_meta, [tile_index, 4])
                offset_row = pl.read(tile_meta, [tile_index, 5])
                position = pl.read(tile_meta, [tile_index, 6])
                full_kv_pages = pl.read(tile_meta, [tile_index, 7])
                slot = pl.read(slots, [seq])
                groups = (total_pages + 1) // 2
                q_task_id = tile_index * 6 + pair_id
                cache_base = (layer * 2 + kvhead) * pool_blocks
                tail_row = (seq * 2 + kvhead) * 128

                # ==================== AIC (CUBE): Branch-free overlapped QK/PV + K/V prefetch ====================
                q_mat = pl.load(q_wide, [q_task_id * 128, 0], [128, 256], target_memory=pl.MemorySpace.Mat)
                if groups >= 4:
                    # Prolog: QK(0), QK(1) — guaranteed < full_kv_pages since groups >= 4
                    for g_pre in pl.range(2):
                        s_slot = ex_base_256 + (g_pre % 3) * 256
                        pg0 = g_pre * 2
                        pg1 = pg0 + 1
                        k0 = pl.load(kflat, [(cache_base + pl.read(tables, [slot, pg0])) * 128, 0], [128, 256], target_memory=pl.MemorySpace.Mat)
                        k1 = pl.load(kflat, [(cache_base + pl.read(tables, [slot, pg1])) * 128, 0], [128, 256], target_memory=pl.MemorySpace.Mat)
                        q_l = pl.tile.move(q_mat, target_memory=pl.MemorySpace.Left)
                        s0 = pl.tile.matmul(q_l, pl.tile.move(pl.tile.transpose_view(k0), target_memory=pl.MemorySpace.Right))
                        s1 = pl.tile.matmul(q_l, pl.tile.move(pl.tile.transpose_view(k1), target_memory=pl.MemorySpace.Right))
                        pl.store(s0, [s_slot, 0], score_ex)
                        pl.store(s1, [s_slot + 128, 0], score_ex)
                        pl.system.sync_set(GQA_SCORE_READY, pipe=pl.PipeType.FIX, ffts_mode=2, core_type=pl.KernelType.AIC)

                    k0_init = pl.load(kflat, [(cache_base + pl.read(tables, [slot, 4])) * 128, 0], [128, 256], target_memory=pl.MemorySpace.Mat)
                    k1_init = pl.load(kflat, [(cache_base + pl.read(tables, [slot, 5])) * 128, 0], [128, 256], target_memory=pl.MemorySpace.Mat)

                    # Branch-free steady state: ticks 2 .. groups - 2 (all pages strictly < full_kv_pages)
                    for tick, (k0_cur, k1_cur) in pl.range(2, groups - 1, init_values=(k0_init, k1_init)):
                        s_slot = ex_base_256 + (tick % 3) * 256
                        g_v = tick - 2
                        v_slot_256 = ex_base_256 + (g_v % 3) * 256
                        v_slot_128 = ex_base_128 + (g_v % 3) * 128
                        v0_p = pl.read(tables, [slot, g_v * 2])
                        v1_p = pl.read(tables, [slot, g_v * 2 + 1])

                        q_l = pl.tile.move(q_mat, target_memory=pl.MemorySpace.Left)
                        s0 = pl.tile.matmul(q_l, pl.tile.move(pl.tile.transpose_view(k0_cur), target_memory=pl.MemorySpace.Right))
                        v0 = pl.load(vflat, [(cache_base + v0_p) * 128, 0], [128, 256], target_memory=pl.MemorySpace.Mat)
                        s1 = pl.tile.matmul(q_l, pl.tile.move(pl.tile.transpose_view(k1_cur), target_memory=pl.MemorySpace.Right))
                        v1 = pl.load(vflat, [(cache_base + v1_p) * 128, 0], [128, 256], target_memory=pl.MemorySpace.Mat)
                        pl.store(s0, [s_slot, 0], score_ex)
                        pl.store(s1, [s_slot + 128, 0], score_ex)
                        pl.system.sync_set(GQA_SCORE_READY, pipe=pl.PipeType.FIX, ffts_mode=2, core_type=pl.KernelType.AIC)

                        pl.system.sync_wait(GQA_PROBABILITY_READY, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)
                        p0 = pl.load(prob_ex, [v_slot_256, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                        p1 = pl.load(prob_ex, [v_slot_256 + 128, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                        pv0 = pl.tile.matmul(pl.tile.move(p0, target_memory=pl.MemorySpace.Left), pl.tile.move(v0, target_memory=pl.MemorySpace.Right))
                        next_g = pl.min(tick + 1, groups - 2)
                        k0_next = pl.load(kflat, [(cache_base + pl.read(tables, [slot, next_g * 2])) * 128, 0], [128, 256], target_memory=pl.MemorySpace.Mat)
                        pv = pl.tile.matmul_acc(pv0, pl.tile.move(p1, target_memory=pl.MemorySpace.Left), pl.tile.move(v1, target_memory=pl.MemorySpace.Right))
                        k1_next = pl.load(kflat, [(cache_base + pl.read(tables, [slot, next_g * 2 + 1])) * 128, 0], [128, 256], target_memory=pl.MemorySpace.Mat)
                        pl.store(pv, [v_slot_128, 0], val_ex)
                        pl.system.sync_set(GQA_PV_READY, pipe=pl.PipeType.FIX, ffts_mode=2, core_type=pl.KernelType.AIC)
                        _k0_fin, _k1_fin = pl.yield_(k0_next, k1_next)

                    # Final QK group (tick = groups - 1, tail-safe)
                    last_g = groups - 1
                    s_slot = ex_base_256 + (last_g % 3) * 256
                    l_pg0 = last_g * 2
                    l_pg1 = pl.min(l_pg0 + 1, total_pages - 1)
                    if l_pg0 >= full_kv_pages:
                        lk0, = pl.yield_(pl.load(ktail, [tail_row, 0], [128, 256], target_memory=pl.MemorySpace.Mat))
                    else:
                        lk0, = pl.yield_(pl.load(kflat, [(cache_base + pl.read(tables, [slot, l_pg0])) * 128, 0], [128, 256], target_memory=pl.MemorySpace.Mat))
                    if l_pg1 >= full_kv_pages:
                        lk1, = pl.yield_(pl.load(ktail, [tail_row, 0], [128, 256], target_memory=pl.MemorySpace.Mat))
                    else:
                        lk1, = pl.yield_(pl.load(kflat, [(cache_base + pl.read(tables, [slot, l_pg1])) * 128, 0], [128, 256], target_memory=pl.MemorySpace.Mat))
                    q_l = pl.tile.move(q_mat, target_memory=pl.MemorySpace.Left)
                    ls0 = pl.tile.matmul(q_l, pl.tile.move(pl.tile.transpose_view(lk0), target_memory=pl.MemorySpace.Right))
                    ls1 = pl.tile.matmul(q_l, pl.tile.move(pl.tile.transpose_view(lk1), target_memory=pl.MemorySpace.Right))
                    pl.store(ls0, [s_slot, 0], score_ex)
                    pl.store(ls1, [s_slot + 128, 0], score_ex)
                    pl.system.sync_set(GQA_SCORE_READY, pipe=pl.PipeType.FIX, ffts_mode=2, core_type=pl.KernelType.AIC)

                    # Drain final 3 PV groups: groups - 3, groups - 2, groups - 1 (last one tail-safe)
                    for g_v in pl.range(groups - 3, groups):
                        v_slot_256 = ex_base_256 + (g_v % 3) * 256
                        v_slot_128 = ex_base_128 + (g_v % 3) * 128
                        vp0 = g_v * 2
                        vp1 = pl.min(vp0 + 1, total_pages - 1)
                        if vp0 >= full_kv_pages:
                            v0, = pl.yield_(pl.load(vtail, [tail_row, 0], [128, 256], target_memory=pl.MemorySpace.Mat))
                        else:
                            v0, = pl.yield_(pl.load(vflat, [(cache_base + pl.read(tables, [slot, vp0])) * 128, 0], [128, 256], target_memory=pl.MemorySpace.Mat))
                        if vp1 >= full_kv_pages:
                            v1, = pl.yield_(pl.load(vtail, [tail_row, 0], [128, 256], target_memory=pl.MemorySpace.Mat))
                        else:
                            v1, = pl.yield_(pl.load(vflat, [(cache_base + pl.read(tables, [slot, vp1])) * 128, 0], [128, 256], target_memory=pl.MemorySpace.Mat))
                        pl.system.sync_wait(GQA_PROBABILITY_READY, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)
                        p0 = pl.load(prob_ex, [v_slot_256, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                        p1 = pl.load(prob_ex, [v_slot_256 + 128, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                        pv0 = pl.tile.matmul(pl.tile.move(p0, target_memory=pl.MemorySpace.Left), pl.tile.move(v0, target_memory=pl.MemorySpace.Right))
                        pv = pl.tile.matmul_acc(pv0, pl.tile.move(p1, target_memory=pl.MemorySpace.Left), pl.tile.move(v1, target_memory=pl.MemorySpace.Right))
                        pl.store(pv, [v_slot_128, 0], val_ex)
                        pl.system.sync_set(GQA_PV_READY, pipe=pl.PipeType.FIX, ffts_mode=2, core_type=pl.KernelType.AIC)
                else:
                    # Short context fallback (groups <= 3, tail-safe)
                    for tick in pl.range(groups + 2):
                        if tick < groups:
                            slot_256 = ex_base_256 + (tick % 3) * 256
                            pg0 = tick * 2
                            pg1 = pl.min(pg0 + 1, total_pages - 1)
                            if pg0 >= full_kv_pages:
                                k0, = pl.yield_(pl.load(ktail, [tail_row, 0], [128, 256], target_memory=pl.MemorySpace.Mat))
                            else:
                                k0, = pl.yield_(pl.load(kflat, [(cache_base + pl.read(tables, [slot, pg0])) * 128, 0], [128, 256], target_memory=pl.MemorySpace.Mat))
                            if pg1 >= full_kv_pages:
                                k1, = pl.yield_(pl.load(ktail, [tail_row, 0], [128, 256], target_memory=pl.MemorySpace.Mat))
                            else:
                                k1, = pl.yield_(pl.load(kflat, [(cache_base + pl.read(tables, [slot, pg1])) * 128, 0], [128, 256], target_memory=pl.MemorySpace.Mat))
                            q_left = pl.tile.move(q_mat, target_memory=pl.MemorySpace.Left)
                            s0 = pl.tile.matmul(q_left, pl.tile.move(pl.tile.transpose_view(k0), target_memory=pl.MemorySpace.Right))
                            s1 = pl.tile.matmul(q_left, pl.tile.move(pl.tile.transpose_view(k1), target_memory=pl.MemorySpace.Right))
                            pl.store(s0, [slot_256, 0], score_ex)
                            pl.store(s1, [slot_256 + 128, 0], score_ex)
                            pl.system.sync_set(GQA_SCORE_READY, pipe=pl.PipeType.FIX, ffts_mode=2, core_type=pl.KernelType.AIC)
                        if tick >= 2:
                            g_v = tick - 2
                            v_slot_256 = ex_base_256 + (g_v % 3) * 256
                            v_slot_128 = ex_base_128 + (g_v % 3) * 128
                            vp0 = g_v * 2
                            vp1 = pl.min(vp0 + 1, total_pages - 1)
                            if vp0 >= full_kv_pages:
                                v0, = pl.yield_(pl.load(vtail, [tail_row, 0], [128, 256], target_memory=pl.MemorySpace.Mat))
                            else:
                                v0, = pl.yield_(pl.load(vflat, [(cache_base + pl.read(tables, [slot, vp0])) * 128, 0], [128, 256], target_memory=pl.MemorySpace.Mat))
                            if vp1 >= full_kv_pages:
                                v1, = pl.yield_(pl.load(vtail, [tail_row, 0], [128, 256], target_memory=pl.MemorySpace.Mat))
                            else:
                                v1, = pl.yield_(pl.load(vflat, [(cache_base + pl.read(tables, [slot, vp1])) * 128, 0], [128, 256], target_memory=pl.MemorySpace.Mat))
                            pl.system.sync_wait(GQA_PROBABILITY_READY, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)
                            p0 = pl.load(prob_ex, [v_slot_256, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                            p1 = pl.load(prob_ex, [v_slot_256 + 128, 0], [128, 128], target_memory=pl.MemorySpace.Mat)
                            pv0 = pl.tile.matmul(pl.tile.move(p0, target_memory=pl.MemorySpace.Left), pl.tile.move(v0, target_memory=pl.MemorySpace.Right))
                            pv = pl.tile.matmul_acc(pv0, pl.tile.move(p1, target_memory=pl.MemorySpace.Left), pl.tile.move(v1, target_memory=pl.MemorySpace.Right))
                            pl.store(pv, [v_slot_128, 0], val_ex)
                            pl.system.sync_set(GQA_PV_READY, pipe=pl.PipeType.FIX, ffts_mode=2, core_type=pl.KernelType.AIC)

                # ==================== AIV (VEC): compact ~20KB softmax + PV accumulation ====================
                for aiv_id in pl.split_aiv(2, mode=pl.SplitMode.NONE):
                    head = pair_id * 2 + aiv_id
                    off_s0 = aiv_id * 64
                    off_s1 = aiv_id * 64 + 32

                    max0_init = pl.tile.full([1, 32], dtype=pl.FP32, value=-1e30)
                    den0_init = pl.tile.full([1, 32], dtype=pl.FP32, value=0.0)
                    acc0_init = pl.tile.full([32, 256], dtype=pl.FP32, value=0.0)
                    sc00_init = pl.tile.full([1, 32], dtype=pl.FP32, value=1.0)
                    sc01_init = pl.tile.full([1, 32], dtype=pl.FP32, value=1.0)

                    max1_init = pl.tile.full([1, 32], dtype=pl.FP32, value=-1e30)
                    den1_init = pl.tile.full([1, 32], dtype=pl.FP32, value=0.0)
                    acc1_init = pl.tile.full([32, 256], dtype=pl.FP32, value=0.0)
                    sc10_init = pl.tile.full([1, 32], dtype=pl.FP32, value=1.0)
                    sc11_init = pl.tile.full([1, 32], dtype=pl.FP32, value=1.0)

                    max_valid_qpos = pl.cast(pl.cast(position + query_start + q_toks - 1, pl.INT32), pl.FP32)
                    qpos_s0 = pl.tile.reshape(
                        pl.tile.minimums(
                            pl.tile.cast(pl.tile.arange(pl.cast(position + query_start, pl.INT32), [1, 32], dtype=pl.INT32), pl.FP32),
                            max_valid_qpos,
                        ),
                        [32, 1],
                    )
                    qpos_s1 = pl.tile.reshape(
                        pl.tile.minimums(
                            pl.tile.cast(pl.tile.arange(pl.cast(position + query_start + 32, pl.INT32), [1, 32], dtype=pl.INT32), pl.FP32),
                            max_valid_qpos,
                        ),
                        [32, 1],
                    )
                    rtmp = pl.tile.create([32, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)

                    for tick, (m0, d0, a0, p00, p01, m1, d1, a1, p10, p11) in pl.range(
                        groups + 2,
                        init_values=(max0_init, den0_init, acc0_init, sc00_init, sc01_init,
                                     max1_init, den1_init, acc1_init, sc10_init, sc11_init),
                    ):
                        if tick < groups:
                            g_slot = ex_base_256 + (tick % 3) * 256
                            pg0 = tick * 2
                            pg1 = pg0 + 1
                            pl.system.sync_wait(GQA_SCORE_READY, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)

                            if pg1 < full_pages:
                                r0_0 = pl.load(score_ex, [g_slot + off_s0, 0], [32, 128], target_memory=pl.MemorySpace.Vec)
                                r0_1 = pl.load(score_ex, [g_slot + 128 + off_s0, 0], [32, 128], target_memory=pl.MemorySpace.Vec)
                                r1_0 = pl.load(score_ex, [g_slot + off_s1, 0], [32, 128], target_memory=pl.MemorySpace.Vec)
                                r1_1 = pl.load(score_ex, [g_slot + 128 + off_s1, 0], [32, 128], target_memory=pl.MemorySpace.Vec)

                                s0_0 = pl.tile.cast(r0_0, pl.FP32)
                                s0_1 = pl.tile.cast(r0_1, pl.FP32)
                                nm0 = pl.tile.maximum(m0, pl.tile.reshape(pl.tile.row_max(pl.tile.maximum(s0_0, s0_1), rtmp), [1, 32]))
                                c0 = pl.tile.exp(pl.tile.sub(m0, nm0))
                                nm0_col = pl.tile.reshape(nm0, [32, 1])
                                w0_0 = pl.tile.exp(pl.tile.row_expand_sub(s0_0, nm0_col))
                                w0_1 = pl.tile.exp(pl.tile.row_expand_sub(s0_1, nm0_col))
                                pl.store(pl.tile.cast(w0_0, pl.BF16, mode='rint'), [g_slot + off_s0, 0], prob_ex)
                                pl.store(pl.tile.cast(w0_1, pl.BF16, mode='rint'), [g_slot + 128 + off_s0, 0], prob_ex)
                                nd0 = pl.tile.add(pl.tile.mul(d0, c0), pl.tile.reshape(pl.tile.row_sum(pl.tile.add(w0_0, w0_1), rtmp), [1, 32]))

                                s1_0 = pl.tile.cast(r1_0, pl.FP32)
                                s1_1 = pl.tile.cast(r1_1, pl.FP32)
                                nm1 = pl.tile.maximum(m1, pl.tile.reshape(pl.tile.row_max(pl.tile.maximum(s1_0, s1_1), rtmp), [1, 32]))
                                c1 = pl.tile.exp(pl.tile.sub(m1, nm1))
                                nm1_col = pl.tile.reshape(nm1, [32, 1])
                                w1_0 = pl.tile.exp(pl.tile.row_expand_sub(s1_0, nm1_col))
                                w1_1 = pl.tile.exp(pl.tile.row_expand_sub(s1_1, nm1_col))
                                pl.store(pl.tile.cast(w1_0, pl.BF16, mode='rint'), [g_slot + off_s1, 0], prob_ex)
                                pl.store(pl.tile.cast(w1_1, pl.BF16, mode='rint'), [g_slot + 128 + off_s1, 0], prob_ex)
                                nd1 = pl.tile.add(pl.tile.mul(d1, c1), pl.tile.reshape(pl.tile.row_sum(pl.tile.add(w1_0, w1_1), rtmp), [1, 32]))
                                pl.system.sync_set(GQA_PROBABILITY_READY, pipe=pl.PipeType.MTE3, ffts_mode=2, core_type=pl.KernelType.AIV)
                                am0, ad0, ac0, am1, ad1, ac1 = pl.yield_(nm0, nd0, c0, nm1, nd1, c1)
                            else:
                                k0_idx = pl.tile.cast(pl.tile.arange(pl.cast(pg0 * 128, pl.INT32), [1, 128], dtype=pl.INT32), pl.FP32)
                                k1_idx = pl.tile.cast(pl.tile.arange(pl.cast(pg1 * 128, pl.INT32), [1, 128], dtype=pl.INT32), pl.FP32)
                                ones_p = pl.tile.full([32, 128], dtype=pl.FP32, value=1.0)
                                k0_mat = pl.tile.col_expand_mul(ones_p, k0_idx)
                                k1_mat = pl.tile.col_expand_mul(ones_p, k1_idx)

                                s0_0 = pl.tile.cast(pl.load(score_ex, [g_slot + off_s0, 0], [32, 128], target_memory=pl.MemorySpace.Vec), pl.FP32)
                                s0_1 = pl.tile.cast(pl.load(score_ex, [g_slot + 128 + off_s0, 0], [32, 128], target_memory=pl.MemorySpace.Vec), pl.FP32)
                                t0_0 = pl.tile.select(pl.tile.cmps(pl.tile.row_expand_sub(k0_mat, qpos_s0), 0.0, cmp_type=3), s0_0, -1e30)
                                t0_1 = pl.tile.select(pl.tile.cmps(pl.tile.row_expand_sub(k1_mat, qpos_s0), 0.0, cmp_type=3), s0_1, -1e30)
                                nm0 = pl.tile.maximum(m0, pl.tile.reshape(pl.tile.row_max(pl.tile.maximum(t0_0, t0_1), rtmp), [1, 32]))
                                c0 = pl.tile.exp(pl.tile.sub(m0, nm0))
                                nm0_col = pl.tile.reshape(nm0, [32, 1])
                                w0_0 = pl.tile.exp(pl.tile.row_expand_sub(t0_0, nm0_col))
                                pl.store(pl.tile.cast(w0_0, pl.BF16, mode='rint'), [g_slot + off_s0, 0], prob_ex)
                                w0_1 = pl.tile.exp(pl.tile.row_expand_sub(t0_1, nm0_col))
                                pl.store(pl.tile.cast(w0_1, pl.BF16, mode='rint'), [g_slot + 128 + off_s0, 0], prob_ex)
                                nd0 = pl.tile.add(pl.tile.mul(d0, c0), pl.tile.reshape(pl.tile.row_sum(pl.tile.add(w0_0, w0_1), rtmp), [1, 32]))

                                s1_0 = pl.tile.cast(pl.load(score_ex, [g_slot + off_s1, 0], [32, 128], target_memory=pl.MemorySpace.Vec), pl.FP32)
                                s1_1 = pl.tile.cast(pl.load(score_ex, [g_slot + 128 + off_s1, 0], [32, 128], target_memory=pl.MemorySpace.Vec), pl.FP32)
                                t1_0 = pl.tile.select(pl.tile.cmps(pl.tile.row_expand_sub(k0_mat, qpos_s1), 0.0, cmp_type=3), s1_0, -1e30)
                                t1_1 = pl.tile.select(pl.tile.cmps(pl.tile.row_expand_sub(k1_mat, qpos_s1), 0.0, cmp_type=3), s1_1, -1e30)
                                nm1 = pl.tile.maximum(m1, pl.tile.reshape(pl.tile.row_max(pl.tile.maximum(t1_0, t1_1), rtmp), [1, 32]))
                                c1 = pl.tile.exp(pl.tile.sub(m1, nm1))
                                nm1_col = pl.tile.reshape(nm1, [32, 1])
                                w1_0 = pl.tile.exp(pl.tile.row_expand_sub(t1_0, nm1_col))
                                pl.store(pl.tile.cast(w1_0, pl.BF16, mode='rint'), [g_slot + off_s1, 0], prob_ex)
                                w1_1 = pl.tile.exp(pl.tile.row_expand_sub(t1_1, nm1_col))
                                pl.store(pl.tile.cast(w1_1, pl.BF16, mode='rint'), [g_slot + 128 + off_s1, 0], prob_ex)
                                nd1 = pl.tile.add(pl.tile.mul(d1, c1), pl.tile.reshape(pl.tile.row_sum(pl.tile.add(w1_0, w1_1), rtmp), [1, 32]))
                                pl.system.sync_set(GQA_PROBABILITY_READY, pipe=pl.PipeType.MTE3, ffts_mode=2, core_type=pl.KernelType.AIV)
                                am0, ad0, ac0, am1, ad1, ac1 = pl.yield_(nm0, nd0, c0, nm1, nd1, c1)
                            rm0, rd0, rc0, rm1, rd1, rc1 = pl.yield_(am0, ad0, ac0, am1, ad1, ac1)
                        else:
                            rm0, rd0, rc0, rm1, rd1, rc1 = pl.yield_(m0, d0, p01, m1, d1, p11)

                        if tick >= 2:
                            v_slot = ex_base_128 + ((tick - 2) % 3) * 128
                            pl.system.sync_wait(GQA_PV_READY, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
                            pv_s0 = pl.load(val_ex, [v_slot + off_s0, 0], [32, 256], target_memory=pl.MemorySpace.Vec)
                            scaled_a0 = pl.tile.row_expand_mul(a0, pl.tile.reshape(p00, [32, 1]))
                            pv_s1 = pl.load(val_ex, [v_slot + off_s1, 0], [32, 256], target_memory=pl.MemorySpace.Vec)
                            ua0 = pl.tile.add(scaled_a0, pv_s0)
                            ua1 = pl.tile.add(pl.tile.row_expand_mul(a1, pl.tile.reshape(p10, [32, 1])), pv_s1)
                            ra0, ra1 = pl.yield_(ua0, ua1)
                        else:
                            ra0, ra1 = pl.yield_(a0, a1)

                        _fm0, fd0, fa0, _fp00, _fp01, _fm1, fd1, fa1, _fp10, _fp11 = pl.yield_(
                            rm0, rd0, ra0, p01, rc0, rm1, rd1, ra1, p11, rc1
                        )

                    rb = offset_row + query_start
                    cb = head * 256
                    v0_rows = pl.cast(pl.min(q_toks, 32), pl.INDEX)
                    _gqa_wide_store_gated_stripe(fa0, fd0, gate, out, rb, cb, v0_rows)
                    if q_toks > 32:
                        v1_rows = pl.cast(q_toks - 32, pl.INDEX)
                        _gqa_wide_store_gated_stripe(fa1, fd1, gate, out, rb + 32, cb, v1_rows)


@pl.jit.inline
def gqa_wide_prefill_swpipe(
    q: pl.Tensor, gate: pl.Tensor, ktail: pl.Tensor, vtail: pl.Tensor,
    counts: pl.Tensor, row_offsets: pl.Tensor, positions: pl.Tensor,
    slots: pl.Tensor, tables: pl.Tensor, kpool: pl.Tensor, vpool: pl.Tensor,
    out: pl.Tensor, layer: pl.Scalar[pl.INT32],
):
    batch = pl.tensor.dim(counts, 0)
    rows = pl.tensor.dim(q, 0)
    pool_blocks = pl.tensor.dim(kpool, 2)
    cache_rows = pl.tensor.dim(kpool, 0) * pl.tensor.dim(kpool, 1) * pool_blocks * 128
    kflat = pl.reshape(kpool, [cache_rows, 256])
    vflat = pl.reshape(vpool, [cache_rows, 256])
    query_tiles_bound = (rows + 63) // 64 + batch - 1
    logical_tasks = query_tiles_bound * 6
    tile_meta = pl.create_tensor([query_tiles_bound, 8], dtype=pl.INT32)
    q_wide = pl.create_tensor([logical_tasks * 128, 256], dtype=pl.BF16)

    with pl.spmd(1, name_hint='qwen_wide_prefill_meta'):
        for t in pl.range(pl.tile.get_block_idx(), query_tiles_bound, 1):
            pl.write(tile_meta, [t, 2], pl.cast(0, pl.INT32))
        for s, (cur_t,) in pl.range(batch, init_values=(pl.cast(0, pl.INDEX),)):
            cnt = pl.read(counts, [s])
            if cnt > 4:
                off = pl.read(row_offsets, [s])
                pos = pl.read(positions, [s])
                f_kv_pages = (pos + cnt) // 128
                nt = (cnt + 63) // 64
                for lt in pl.range(nt):
                    qs = lt * 64
                    qtok = pl.min(64, cnt - qs)
                    tot_pages = (pos + qs + qtok + 127) // 128
                    f_pages = (pos + qs) // 128
                    t_idx = cur_t + lt
                    pl.write(tile_meta, [t_idx, 0], pl.cast(s, pl.INT32))
                    pl.write(tile_meta, [t_idx, 1], pl.cast(qs, pl.INT32))
                    pl.write(tile_meta, [t_idx, 2], pl.cast(qtok, pl.INT32))
                    pl.write(tile_meta, [t_idx, 3], pl.cast(f_pages, pl.INT32))
                    pl.write(tile_meta, [t_idx, 4], pl.cast(tot_pages, pl.INT32))
                    pl.write(tile_meta, [t_idx, 5], pl.cast(off, pl.INT32))
                    pl.write(tile_meta, [t_idx, 6], pl.cast(pos, pl.INT32))
                    pl.write(tile_meta, [t_idx, 7], pl.cast(f_kv_pages, pl.INT32))
                next_t, = pl.yield_(cur_t + nt)
            else:
                next_t, = pl.yield_(cur_t)
            _final_t, = pl.yield_(next_t)

    pack_blocks = pl.min(logical_tasks, pl.system.available_aiv_count())
    with pl.spmd(pack_blocks, name_hint='qwen_wide_prefill_pack_q'):
        pl.system.cacheinvalid()
        for task in pl.range(pl.tile.get_block_idx(), logical_tasks, pack_blocks):
            t_idx = task // 6
            pair_id = task % 6
            qtok = pl.read(tile_meta, [t_idx, 2])
            if qtok > 0:
                qs = pl.read(tile_meta, [t_idx, 1])
                off = pl.read(tile_meta, [t_idx, 5])
                h0 = pair_id * 2
                h1 = h0 + 1
                qtok_idx = pl.cast(qtok, pl.INDEX)
                q0 = pl.load(q, [off + qs, h0 * 256], [64, 256], valid_shape=[qtok_idx, 256], target_memory=pl.MemorySpace.Vec)
                q0_pad = pl.tile.cast(pl.tile.mul(pl.tile.cast(pl.tile.fillpad_expand(q0, [64, 256], pad_value=0), pl.FP32), 1.0 / 16.0), pl.BF16, mode='rint')
                pl.store(q0_pad, [task * 128, 0], q_wide)
                q1 = pl.load(q, [off + qs, h1 * 256], [64, 256], valid_shape=[qtok_idx, 256], target_memory=pl.MemorySpace.Vec)
                q1_pad = pl.tile.cast(pl.tile.mul(pl.tile.cast(pl.tile.fillpad_expand(q1, [64, 256], pad_value=0), pl.FP32), 1.0 / 16.0), pl.BF16, mode='rint')
                pl.store(q1_pad, [task * 128 + 64, 0], q_wide)

    _gqa_wide_swpipe_workers(
        q_wide, kflat, vflat, ktail, vtail, tables, slots, tile_meta, gate, out,
        layer, pool_blocks, logical_tasks,
    )
    return out


@pl.jit.inline
def gqa_decode_score_writer(qpacked: pl.Tensor, ktail: pl.Tensor, vtail: pl.Tensor,
                      counts: pl.Tensor, positions: pl.Tensor, slots: pl.Tensor, tables: pl.Tensor,
                      kpool: pl.Tensor, vpool: pl.Tensor,
                      partial_max: pl.Tensor, partial_den: pl.Tensor, partial_sum: pl.Tensor,
                      layer: pl.Scalar[pl.INT32], minimum_position: pl.Scalar[pl.INT32],
                      strip_page_mask: pl.constexpr, query_rows: pl.constexpr, splits: pl.constexpr,
                      prefix_source: pl.Tensor, use_prefix_max: pl.constexpr, maximum_only: pl.constexpr,
                      emit_pages: pl.constexpr, page_capacity: pl.Scalar[pl.INDEX], score_cache: pl.Tensor, page_rows: pl.constexpr):
    batch = pl.tensor.dim(counts, 0)
    tasks = batch * 2 * splits
    blocks = pl.min(tasks, pl.system.available_cluster_count())
    pool_blocks = pl.tensor.dim(kpool, 2)
    cache_rows = pl.tensor.dim(kpool, 0) * pl.tensor.dim(kpool, 1) * pool_blocks * 128
    kflat = pl.reshape(kpool, [cache_rows, 256])
    vflat = pl.reshape(vpool, [cache_rows, 256])
    with pl.spmd(blocks, name_hint='qwen_gqa_decode_score_writer', optimizations=[pl.cross_core_slot(slot_num=2)]):
        for task in pl.range(pl.tile.get_block_idx(), tasks, blocks):
            scan_task = task // splits
            shard = task % splits
            seq = scan_task // 2
            kvhead = scan_task % 2
            count = pl.read(counts, [seq])
            if count > 0 and count <= 4:
                if count * 6 <= query_rows:
                    slot = pl.read(slots, [seq])
                    position = pl.read(positions, [seq])
                    packed_row = scan_task * 32
                    pages = (position + count + 127) // 128
                    qt = pl.load(qpacked, [packed_row, 0], [query_rows, 256], target_memory=pl.MemorySpace.Mat)
                    maximum = pl.tile.full([1, query_rows], dtype=pl.FP32, value=-1e+30)
                    if use_prefix_max:
                        # Reconstruct the direct scan's maximum immediately before this shard.
                        for previous_shard in pl.range(shard):
                            previous_max = pl.load(prefix_source, [scan_task * splits + previous_shard, 0],
                                                   [1, query_rows], target_memory=pl.Mem.Vec)
                            maximum = pl.tile.maximum(maximum, previous_max)
                    denominator = pl.tile.full([1, query_rows], dtype=pl.FP32, value=0.0)
                    total = pl.tile.full([query_rows, 256], dtype=pl.FP32, value=0.0)
                    lane_index = pl.tile.cast(pl.tile.arange(0, [1, query_rows], dtype=pl.INT32), pl.FP32)
                    token1 = pl.tile.select(pl.tile.cmps(lane_index, 6.0, cmp_type=5), pl.tile.full([1, query_rows], dtype=pl.FP32, value=1.0), 0.0)
                    token2 = pl.tile.select(pl.tile.cmps(lane_index, 12.0, cmp_type=5), pl.tile.full([1, query_rows], dtype=pl.FP32, value=1.0), 0.0)
                    token3 = pl.tile.select(pl.tile.cmps(lane_index, 18.0, cmp_type=5), pl.tile.full([1, query_rows], dtype=pl.FP32, value=1.0), 0.0)
                    lane_token = pl.tile.add(pl.tile.add(token1, token2), token3)
                    query_position_row = pl.tile.adds(lane_token, pl.cast(pl.cast(position, pl.INT32), pl.FP32))
                    query_positions = pl.tile.reshape(query_position_row, [query_rows, 1])
                    query_valid = pl.tile.select(pl.tile.cmps(lane_index, pl.cast(pl.cast(count * 6, pl.INT32), pl.FP32), cmp_type=2), pl.tile.full([1, query_rows], dtype=pl.FP32, value=1.0), 0.0)
                    query_mask = pl.tile.reshape(query_valid, [query_rows, 1])
                    visible_columns = pl.tile.full([query_rows, 128], dtype=pl.FP32, value=1.0)
                    first_full_page = (minimum_position + 127) // 128
                    last_full_page = (position + 1) // 128
                    reduce_tmp = pl.create_tile([query_rows, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
                    pages_per_shard = (pages + splits - 1) // splits
                    first_page = pl.min(pages, shard * pages_per_shard)
                    last_page = pl.min(pages, first_page + pages_per_shard)
                    for block, (running_maximum,) in pl.pipeline(
                            first_page, last_page, stage=2, init_values=(maximum,)):
                        page = pl.read(tables, [slot, block])
                        key_count = pl.min(128, position + count - block * 128)
                        cache_row = ((layer * 2 + kvhead) * pool_blocks + page) * 128
                        if key_count < 128:
                            kt = pl.load(ktail, [scan_task * 128, 0], [128, 256], target_memory=pl.MemorySpace.Mat)
                        else:
                            kt = pl.load(kflat, [cache_row, 0], [128, 256], target_memory=pl.MemorySpace.Mat)
                        raw_acc = pl.matmul(pl.tile.move(qt, target_memory=pl.MemorySpace.Left), pl.tile.move(pl.tile.transpose_view(kt), target_memory=pl.MemorySpace.Right), out_dtype=pl.FP32)
                        raw = pl.tile.cast(raw_acc, pl.BF16, mode='rint')
                        raw = pl.tile.fillpad_expand(raw, [query_rows, 128], pad_value=0)
                        scaled = pl.tile.cast(pl.tile.mul(pl.tile.cast(raw, pl.FP32), 1.0 / 16), pl.BF16, mode='rint')
                        score_row = (scan_task * page_capacity + block) * page_rows
                        pl.store(pl.set_validshape(scaled, page_rows, 128), [score_row, 0], score_cache)
                        full_page = 0
                        if strip_page_mask:
                            if block >= first_full_page and block < last_full_page:
                                full_page = 1
                        if full_page == 1:
                            page_mask = pl.tile.row_expand_mul(visible_columns, query_mask)
                            valid, = pl.yield_(page_mask)
                        else:
                            key_positions = pl.tile.cast(pl.tile.arange(pl.cast(block * 128, pl.INT32), [1, 128], dtype=pl.INT32), pl.FP32)
                            key_matrix = pl.tile.col_expand_mul(pl.tile.full([query_rows, 128], dtype=pl.FP32, value=1.0), key_positions)
                            causal = pl.tile.select(pl.tile.cmps(pl.tile.row_expand_sub(key_matrix, query_positions), 0.0, cmp_type=3), pl.tile.full([query_rows, 128], dtype=pl.FP32, value=1.0), 0.0)
                            minimum = pl.tile.select(pl.tile.cmps(key_positions, pl.cast(pl.cast(minimum_position, pl.INT32), pl.FP32), cmp_type=5), pl.tile.full([1, 128], dtype=pl.FP32, value=1.0), 0.0)
                            key_valid = pl.tile.select(pl.tile.cmps(key_positions, pl.cast(pl.cast(position + count - 1, pl.INT32), pl.FP32), cmp_type=3), pl.tile.full([1, 128], dtype=pl.FP32, value=1.0), 0.0)
                            partial_mask = pl.tile.row_expand_mul(pl.tile.col_expand_mul(causal, pl.tile.mul(minimum, key_valid)), query_mask)
                            valid, = pl.yield_(partial_mask)
                        scores = pl.tile.add(pl.tile.mul(pl.tile.cast(scaled, pl.FP32), valid), pl.tile.mul(pl.tile.sub(valid, 1.0), 1e+30))
                        next_maximum = pl.tile.maximum(running_maximum, pl.tile.reshape(pl.tile.row_max(scores, reduce_tmp), [1, query_rows]))
                        if not maximum_only:
                            correction = pl.tile.exp(pl.tile.sub(running_maximum, next_maximum))
                            mass = pl.tile.mul(pl.tile.exp(pl.tile.row_expand_sub(scores, pl.tile.reshape(next_maximum, [query_rows, 1]))), valid)
                            page_den = pl.tile.reshape(pl.tile.row_sum(mass, reduce_tmp), [1, query_rows])
                            probability = pl.tile.cast(mass, pl.BF16, mode='rint')
                            if key_count < 128:
                                vt = pl.load(vtail, [scan_task * 128, 0], [128, 256], target_memory=pl.MemorySpace.Mat)
                            else:
                                vt = pl.load(vflat, [cache_row, 0], [128, 256], target_memory=pl.MemorySpace.Mat)
                            pv_acc = pl.matmul(pl.tile.move(probability, target_memory=pl.MemorySpace.Left), pl.tile.move(vt, target_memory=pl.MemorySpace.Right), out_dtype=pl.FP32)
                            if emit_pages:
                                page_index = scan_task * page_capacity + block
                                pl.store(correction, [page_index, 0], partial_max)
                                pl.store(page_den, [page_index, 0], partial_den)
                                pl.store(pl.set_validshape(pv_acc, page_rows, 256), [page_index * page_rows, 0], partial_sum)
                            else:
                                denominator = pl.tile.add(pl.tile.mul(denominator, correction), page_den)
                                total = pl.tile.add(pl.tile.row_expand_mul(total, pl.tile.reshape(correction, [query_rows, 1])), pv_acc)
                        final_maximum, = pl.yield_(next_maximum)
                    if not emit_pages:
                        pl.store(final_maximum, [task, 0], partial_max)
                        if not maximum_only:
                            pl.store(denominator, [task, 0], partial_den)
                            pl.store(total, [task * query_rows, 0], partial_sum)
    return partial_max, partial_den, partial_sum, score_cache


@pl.jit.inline
def gqa_decode_score_reader(qpacked: pl.Tensor, ktail: pl.Tensor, vtail: pl.Tensor,
                      counts: pl.Tensor, positions: pl.Tensor, slots: pl.Tensor, tables: pl.Tensor,
                      kpool: pl.Tensor, vpool: pl.Tensor,
                      partial_max: pl.Tensor, partial_den: pl.Tensor, partial_sum: pl.Tensor,
                      layer: pl.Scalar[pl.INT32], minimum_position: pl.Scalar[pl.INT32],
                      strip_page_mask: pl.constexpr, query_rows: pl.constexpr, splits: pl.constexpr,
                      prefix_source: pl.Tensor, use_prefix_max: pl.constexpr, maximum_only: pl.constexpr,
                      emit_pages: pl.constexpr, page_capacity: pl.Scalar[pl.INDEX], score_cache: pl.Tensor, page_rows: pl.constexpr):
    batch = pl.tensor.dim(counts, 0)
    tasks = batch * 2 * splits
    blocks = pl.min(tasks, pl.system.available_cluster_count())
    pool_blocks = pl.tensor.dim(kpool, 2)
    cache_rows = pl.tensor.dim(kpool, 0) * pl.tensor.dim(kpool, 1) * pool_blocks * 128
    kflat = pl.reshape(kpool, [cache_rows, 256])
    vflat = pl.reshape(vpool, [cache_rows, 256])
    with pl.spmd(blocks, name_hint='qwen_gqa_decode_score_reader', optimizations=[pl.cross_core_slot(slot_num=2)]):
        for task in pl.range(pl.tile.get_block_idx(), tasks, blocks):
            scan_task = task // splits
            shard = task % splits
            seq = scan_task // 2
            kvhead = scan_task % 2
            count = pl.read(counts, [seq])
            if count > 0 and count <= 4:
                if count * 6 <= query_rows:
                    slot = pl.read(slots, [seq])
                    position = pl.read(positions, [seq])
                    history_pages = 0
                    # Bypass only the long, read-only prefix. Loads of pages being
                    # appended by this Decode step must use the cached view.
                    if position >= 96 * 1024:
                        history_pages = position // 128
                    packed_row = scan_task * 32
                    pages = (position + count + 127) // 128
                    maximum = pl.tile.full([1, query_rows], dtype=pl.FP32, value=-1e+30)
                    if use_prefix_max:
                        # Reconstruct the direct scan's maximum immediately before this shard.
                        for previous_shard in pl.range(shard):
                            previous_max = pl.load(prefix_source, [scan_task * splits + previous_shard, 0],
                                                   [1, query_rows], target_memory=pl.Mem.Vec)
                            maximum = pl.tile.maximum(maximum, previous_max)
                    denominator = pl.tile.full([1, query_rows], dtype=pl.FP32, value=0.0)
                    total = pl.tile.full([query_rows, 256], dtype=pl.FP32, value=0.0)
                    lane_index = pl.tile.cast(pl.tile.arange(0, [1, query_rows], dtype=pl.INT32), pl.FP32)
                    token1 = pl.tile.select(pl.tile.cmps(lane_index, 6.0, cmp_type=5), pl.tile.full([1, query_rows], dtype=pl.FP32, value=1.0), 0.0)
                    token2 = pl.tile.select(pl.tile.cmps(lane_index, 12.0, cmp_type=5), pl.tile.full([1, query_rows], dtype=pl.FP32, value=1.0), 0.0)
                    token3 = pl.tile.select(pl.tile.cmps(lane_index, 18.0, cmp_type=5), pl.tile.full([1, query_rows], dtype=pl.FP32, value=1.0), 0.0)
                    lane_token = pl.tile.add(pl.tile.add(token1, token2), token3)
                    query_position_row = pl.tile.adds(lane_token, pl.cast(pl.cast(position, pl.INT32), pl.FP32))
                    query_positions = pl.tile.reshape(query_position_row, [query_rows, 1])
                    query_valid = pl.tile.select(pl.tile.cmps(lane_index, pl.cast(pl.cast(count * 6, pl.INT32), pl.FP32), cmp_type=2), pl.tile.full([1, query_rows], dtype=pl.FP32, value=1.0), 0.0)
                    query_mask = pl.tile.reshape(query_valid, [query_rows, 1])
                    visible_columns = pl.tile.full([query_rows, 128], dtype=pl.FP32, value=1.0)
                    first_full_page = (minimum_position + 127) // 128
                    last_full_page = (position + 1) // 128
                    reduce_tmp = pl.create_tile([query_rows, 128], dtype=pl.FP32, target_memory=pl.MemorySpace.Vec)
                    pages_per_shard = (pages + splits - 1) // splits
                    first_page = pl.min(pages, shard * pages_per_shard)
                    last_page = pl.min(pages, first_page + pages_per_shard)
                    for block in pl.range(first_page, last_page):
                        page = pl.read(tables, [slot, block])
                        key_count = pl.min(128, position + count - block * 128)
                        cache_row = ((layer * 2 + kvhead) * pool_blocks + page) * 128
                        score_row = (scan_task * page_capacity + block) * page_rows
                        staged_scores = pl.load(score_cache, [score_row, 0], [query_rows, 128],
                                                valid_shape=[page_rows, 128], target_memory=pl.Mem.Vec)
                        scaled = pl.tile.fillpad_expand(staged_scores, [query_rows, 128], pad_value=0)
                        full_page = 0
                        if strip_page_mask:
                            if block >= first_full_page and block < last_full_page:
                                full_page = 1
                        if full_page == 1:
                            page_mask = pl.tile.row_expand_mul(visible_columns, query_mask)
                            valid, = pl.yield_(page_mask)
                        else:
                            key_positions = pl.tile.cast(pl.tile.arange(pl.cast(block * 128, pl.INT32), [1, 128], dtype=pl.INT32), pl.FP32)
                            key_matrix = pl.tile.col_expand_mul(pl.tile.full([query_rows, 128], dtype=pl.FP32, value=1.0), key_positions)
                            causal = pl.tile.select(pl.tile.cmps(pl.tile.row_expand_sub(key_matrix, query_positions), 0.0, cmp_type=3), pl.tile.full([query_rows, 128], dtype=pl.FP32, value=1.0), 0.0)
                            minimum = pl.tile.select(pl.tile.cmps(key_positions, pl.cast(pl.cast(minimum_position, pl.INT32), pl.FP32), cmp_type=5), pl.tile.full([1, 128], dtype=pl.FP32, value=1.0), 0.0)
                            key_valid = pl.tile.select(pl.tile.cmps(key_positions, pl.cast(pl.cast(position + count - 1, pl.INT32), pl.FP32), cmp_type=3), pl.tile.full([1, 128], dtype=pl.FP32, value=1.0), 0.0)
                            partial_mask = pl.tile.row_expand_mul(pl.tile.col_expand_mul(causal, pl.tile.mul(minimum, key_valid)), query_mask)
                            valid, = pl.yield_(partial_mask)
                        scores = pl.tile.add(pl.tile.mul(pl.tile.cast(scaled, pl.FP32), valid), pl.tile.mul(pl.tile.sub(valid, 1.0), 1e+30))
                        next_maximum = pl.tile.maximum(maximum, pl.tile.reshape(pl.tile.row_max(scores, reduce_tmp), [1, query_rows]))
                        if not maximum_only:
                            correction = pl.tile.exp(pl.tile.sub(maximum, next_maximum))
                            mass = pl.tile.mul(pl.tile.exp(pl.tile.row_expand_sub(scores, pl.tile.reshape(next_maximum, [query_rows, 1]))), valid)
                            page_den = pl.tile.reshape(pl.tile.row_sum(mass, reduce_tmp), [1, query_rows])
                            probability = pl.tile.cast(mass, pl.BF16, mode='rint')
                            if block < history_pages:
                                vt = pl.load(vflat, [cache_row, 0], [128, 256],
                                             target_memory=pl.MemorySpace.Mat, cache=pl.CachePolicy.BYPASS)
                            elif key_count < 128:
                                vt = pl.load(vtail, [scan_task * 128, 0], [128, 256], target_memory=pl.MemorySpace.Mat)
                            else:
                                vt = pl.load(vflat, [cache_row, 0], [128, 256], target_memory=pl.MemorySpace.Mat)
                            pv_acc = pl.matmul(pl.tile.move(probability, target_memory=pl.MemorySpace.Left), pl.tile.move(vt, target_memory=pl.MemorySpace.Right), out_dtype=pl.FP32)
                            if emit_pages:
                                page_index = scan_task * page_capacity + block
                                pl.store(correction, [page_index, 0], partial_max)
                                pl.store(page_den, [page_index, 0], partial_den)
                                pl.store(pl.set_validshape(pv_acc, page_rows, 256), [page_index * page_rows, 0], partial_sum)
                            else:
                                denominator = pl.tile.add(pl.tile.mul(denominator, correction), page_den)
                                total = pl.tile.add(pl.tile.row_expand_mul(total, pl.tile.reshape(correction, [query_rows, 1])), pv_acc)
                        maximum = next_maximum
                    if not emit_pages:
                        pl.store(maximum, [task, 0], partial_max)
                        if not maximum_only:
                            pl.store(denominator, [task, 0], partial_den)
                            pl.store(total, [task * query_rows, 0], partial_sum)
    return partial_max, partial_den, partial_sum


@pl.jit.inline(auto_scope=False)
def gqa_merge_ordered_pages(gpacked: pl.Tensor, counts: pl.Tensor, row_offsets: pl.Tensor,
                     page_correction: pl.Tensor, partial_den: pl.Tensor, partial_sum: pl.Tensor,
                     out: pl.Tensor, query_rows: pl.constexpr,
                     rows_per_worker: pl.constexpr, positions: pl.Tensor,
                     page_capacity: pl.Scalar[pl.INDEX], page_rows: pl.constexpr,
                     cols_per_worker: pl.constexpr):
    head_parts = page_rows // rows_per_worker
    col_parts = 256 // cols_per_worker
    workers = pl.tensor.dim(counts, 0) * 2 * head_parts * col_parts
    for worker in pl.spmd(workers, name_hint='qwen_gqa_merge_shards'):
        scan_task = worker // (head_parts * col_parts)
        column_start = (worker % col_parts) * cols_per_worker
        seq = scan_task // 2
        kvhead = scan_task % 2
        head_start = ((worker // col_parts) % head_parts) * rows_per_worker
        count = pl.read(counts, [seq])
        if count > 0 and count * 6 <= query_rows and head_start < count * 6:
            offset_row = pl.read(row_offsets, [seq])
            denominator = pl.tile.full([1, rows_per_worker], dtype=pl.FP32, value=0.0)
            numerator = pl.tile.full([rows_per_worker, cols_per_worker], dtype=pl.FP32, value=0.0)
            position = pl.read(positions, [seq])
            pages = (position + count + 127) // 128
            for block, (running_den, running_sum) in pl.pipeline(
                    0, pages, stage=2, init_values=(denominator, numerator)):
                page_index = scan_task * page_capacity + block
                correction = pl.load(page_correction, [page_index, head_start],
                                     [1, rows_per_worker], target_memory=pl.Mem.Vec)
                page_den = pl.load(partial_den, [page_index, head_start],
                                   [1, rows_per_worker], target_memory=pl.Mem.Vec)
                page_sum = pl.load(partial_sum, [page_index * page_rows + head_start, column_start],
                                   [rows_per_worker, cols_per_worker], target_memory=pl.Mem.Vec)
                next_den = pl.tile.add(pl.tile.mul(running_den, correction), page_den)
                next_sum = pl.tile.add(
                    pl.tile.row_expand_mul(running_sum, pl.tile.reshape(correction, [rows_per_worker, 1])),
                    page_sum)
                ordered_den, ordered_sum = pl.yield_(next_den, next_sum)
            denominator = pl.tile.maximums(ordered_den, 1.0)
            weighted = pl.tile.cast(pl.tile.row_expand_div(ordered_sum, pl.tile.reshape(denominator, [rows_per_worker, 1])), pl.BF16, mode='rint')
            gate_tile = pl.load(gpacked, [scan_task * 32 + head_start, column_start], [rows_per_worker, cols_per_worker], target_memory=pl.Mem.Vec)
            gate = pl.tile.cast(gate_tile, pl.FP32)
            gate_exp = pl.tile.exp(pl.tile.neg(pl.tile.abs(gate)))
            positive = pl.tile.select(pl.tile.cmps(gate, 0.0, cmp_type=5),
                                      pl.tile.full([rows_per_worker, cols_per_worker], dtype=pl.FP32, value=1.0), 0.0)
            sigmoid = pl.tile.div(pl.tile.sub(gate_exp, pl.tile.mul(positive, pl.tile.sub(gate_exp, 1.0))),
                                  pl.tile.add(gate_exp, 1.0), high_precision=True)
            sigmoid_bf16 = pl.tile.cast(sigmoid, pl.BF16, mode='rint')
            result = pl.tile.cast(pl.tile.mul(pl.tile.cast(weighted, pl.FP32), pl.tile.cast(sigmoid_bf16, pl.FP32)), pl.BF16, mode='rint')
            for row in pl.range(pl.min(rows_per_worker, count * 6 - head_start)):
                head = head_start + row
                result_row = pl.tile.slice(result, [1, cols_per_worker], [row, 0])
                final_row = offset_row + head // 6
                final_column = (kvhead * 6 + head % 6) * 256 + column_start
                pl.store(result_row, [final_row, final_column], out)
    return out


@pl.jit.inline(auto_scope=False)
def gqa_decode_split_kv(qpacked: pl.Tensor, gpacked: pl.Tensor, ktail: pl.Tensor, vtail: pl.Tensor,
                        counts: pl.Tensor, row_offsets: pl.Tensor, positions: pl.Tensor, slots: pl.Tensor,
                        tables: pl.Tensor, kpool: pl.Tensor, vpool: pl.Tensor, out: pl.Tensor,
                        layer: pl.Scalar[pl.INT32], minimum_position: pl.Scalar[pl.INT32],
                        query_rows: pl.constexpr, page_rows: pl.constexpr):
    # This branch has one request. Size intermediates to its live KV prefix.
    position = pl.read(positions, [0])
    count = pl.read(counts, [0])
    pages = (pl.cast(position, pl.INDEX) + pl.cast(count, pl.INDEX) + 127) // 128
    # Each scan writes its own logical pages in the first pass.
    score_cache = pl.create_tensor([2 * pages * page_rows, 128], dtype=pl.BF16)
    shard_max = pl.create_tensor([24, query_rows], dtype=pl.FP32)
    page_correction = pl.create_tensor([2 * pages, query_rows], dtype=pl.FP32)
    page_den = pl.create_tensor([2 * pages, query_rows], dtype=pl.FP32)
    page_sum = pl.create_tensor([2 * pages * page_rows, 256], dtype=pl.FP32)
    shard_max, page_den, page_sum, score_cache = gqa_decode_score_writer(
        qpacked, ktail, vtail, counts, positions, slots, tables, kpool, vpool,
        shard_max, page_den, page_sum, layer, minimum_position, True, query_rows, 12,
        page_correction, False, True, False, pages, score_cache, page_rows)
    page_correction, page_den, page_sum = gqa_decode_score_reader(
        qpacked, ktail, vtail, counts, positions, slots, tables, kpool, vpool,
        page_correction, page_den, page_sum, layer, minimum_position, True, query_rows, 12,
        shard_max, True, False, True, pages, score_cache, page_rows)
    return gqa_merge_ordered_pages(gpacked, counts, row_offsets, page_correction, page_den, page_sum,
                                   out, query_rows, 8, positions, pages, page_rows, 128)


@pl.jit.inline
def stream_shards(
    qpacked: pl.Tensor, ktail: pl.Tensor, vtail: pl.Tensor,
    counts: pl.Tensor, positions: pl.Tensor, slots: pl.Tensor, tables: pl.Tensor,
    kpool: pl.Tensor, vpool: pl.Tensor,
    shard_max: pl.Tensor, shard_den: pl.Tensor, shard_sum: pl.Tensor,
    layer: pl.Scalar[pl.INT32], minimum_position: pl.Scalar[pl.INT32],
    query_rows: pl.constexpr, lane_rows: pl.constexpr,
    splits: pl.constexpr = GQA_STREAM_SPLITS,
):
    batch = pl.tensor.dim(counts, 0)
    total_tasks = batch * 2 * splits
    blocks = pl.min(total_tasks, pl.system.available_cluster_count())
    pool_blocks = pl.tensor.dim(kpool, 2)
    cache_rows = pl.tensor.dim(kpool, 0) * 2 * pool_blocks * 128
    keys = pl.reshape(kpool, [cache_rows, 256])
    values = pl.reshape(vpool, [cache_rows, 256])
    exchange_rows = blocks * GQA_STREAM_RING_SIZE * query_rows
    scores = pl.create_tensor([exchange_rows, GQA_STREAM_STACK_TOKENS], dtype=pl.FP32)
    probs = pl.create_tensor([exchange_rows, GQA_STREAM_STACK_TOKENS], dtype=pl.BF16)
    numerators = pl.create_tensor([exchange_rows, 256], dtype=pl.FP32)
    ffts = pl.create_tensor([256], dtype=pl.INT64)
    with pl.spmd(blocks, name_hint="qwen_gqa_decode_stream_two_pages"):
        pl.system.set_ffts(ffts)
        core = pl.tile.get_block_idx()
        for task in pl.range(core, total_tasks, blocks):
            scan = task // splits
            shard = task % splits
            seq = scan // 2
            kvhead = scan % 2
            count = pl.read(counts, [seq])
            if count > 0 and count * 6 <= query_rows:
                position = pl.cast(pl.read(positions, [seq]), pl.INDEX)
                slot = pl.read(slots, [seq])
                end_token = position + count
                pages = (end_token + 127) // 128
                shard_pages = (pages + splits - 1) // splits
                first = pl.min(shard * shard_pages, pages)
                end = pl.min(first + shard_pages, pages)
                groups = (end - first + GQA_STREAM_STACK_PAGES - 1) // GQA_STREAM_STACK_PAGES
                cache_base = (layer * 2 + kvhead) * pool_blocks
                transfer_base = core * GQA_STREAM_RING_SIZE * query_rows
                bypass_end = 0
                if position >= 96 * 1024:
                    bypass_end = position // 128

                query = pl.load(qpacked, [scan * 32, 0], [query_rows, 256],
                                target_memory=pl.Mem.Mat)
                for tick in pl.range(groups + 1):
                    if tick < groups:
                        if tick >= GQA_STREAM_RING_SIZE:
                            pl.system.sync_wait(GQA_STREAM_SLOT_RELEASED, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)
                        start_page = first + tick * GQA_STREAM_STACK_PAGES
                        group_pages = pl.min(GQA_STREAM_STACK_PAGES, end - start_page)
                        write_row = transfer_base + tick % GQA_STREAM_RING_SIZE * query_rows
                        for index in pl.pipeline(group_pages, stage=2):
                            page = start_page + index
                            if page * 128 + 128 > end_token:
                                tail_tile = pl.load(ktail, [scan * 128, 0], [128, 256], target_memory=pl.Mem.Mat)
                                keys_tile, = pl.yield_(tail_tile)
                            else:
                                page_id = pl.read(tables, [slot, page])
                                cached_tile = pl.load(keys, [(cache_base + page_id) * 128, 0], [128, 256],
                                                      target_memory=pl.Mem.Mat)
                                keys_tile, = pl.yield_(cached_tile)
                            qk = pl.matmul(pl.tile.move(query, target_memory=pl.Mem.Left),
                                           pl.tile.move(pl.tile.transpose_view(keys_tile), target_memory=pl.Mem.Right),
                                           out_dtype=pl.FP32)
                            pl.store(qk, [write_row, index * 128], scores)
                        pl.system.sync_set(GQA_STREAM_QK_READY, pipe=pl.PipeType.FIX,
                                           ffts_mode=2, core_type=pl.KernelType.AIC)

                    if tick > 0:
                        group = tick - 1
                        start_page = first + group * GQA_STREAM_STACK_PAGES
                        group_pages = pl.min(GQA_STREAM_STACK_PAGES, end - start_page)
                        exchange_row = transfer_base + group % GQA_STREAM_RING_SIZE * query_rows
                        pl.system.sync_wait(GQA_STREAM_PROBABILITY_READY, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)
                        acc = pl.create_tile([query_rows, 256], dtype=pl.FP32, target_memory=pl.Mem.Acc)
                        for index in pl.range(group_pages):
                            page = start_page + index
                            if page * 128 + 128 > end_token:
                                tail_tile = pl.load(vtail, [scan * 128, 0], [128, 256], target_memory=pl.Mem.Mat)
                                values_tile, = pl.yield_(tail_tile)
                            else:
                                page_id = pl.read(tables, [slot, page])
                                offset = (cache_base + page_id) * 128
                                if page < bypass_end:
                                    bypassed = pl.load(values, [offset, 0], [128, 256], target_memory=pl.Mem.Mat,
                                                      cache=pl.CachePolicy.BYPASS)
                                    pool_tile, = pl.yield_(bypassed)
                                else:
                                    cached = pl.load(values, [offset, 0], [128, 256], target_memory=pl.Mem.Mat)
                                    pool_tile, = pl.yield_(cached)
                                values_tile, = pl.yield_(pool_tile)
                            probability = pl.load(probs, [exchange_row, index * 128], [query_rows, 128],
                                                  target_memory=pl.Mem.Mat)
                            pv_left = pl.tile.move(probability, target_memory=pl.Mem.Left)
                            pv_right = pl.tile.move(values_tile, target_memory=pl.Mem.Right)
                            acc = pl.tile.matmul_acc(acc, pv_left, pv_right, init_cond=index == 0)
                        pl.store(acc, [exchange_row, 0], numerators)
                        pl.system.sync_set(GQA_STREAM_PV_READY, pipe=pl.PipeType.FIX,
                                           ffts_mode=2, core_type=pl.KernelType.AIC)
                for pending in pl.range(pl.min(groups, GQA_STREAM_RING_SIZE)):
                    pl.system.sync_wait(GQA_STREAM_SLOT_RELEASED, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)

                for lane in pl.split_aiv(2, mode=pl.SplitMode.NONE):
                    lane_start = lane * lane_rows
                    state_max = pl.tile.full([1, lane_rows], dtype=pl.FP32, value=-1e30)
                    state_den = pl.tile.full([1, lane_rows], dtype=pl.FP32, value=0.0)
                    state_out = pl.tile.full([lane_rows, 256], dtype=pl.FP32, value=0.0)
                    lagged_scale = pl.tile.full([1, lane_rows], dtype=pl.FP32, value=1.0)
                    lane_index = pl.tile.cast(pl.tile.arange(pl.cast(lane_start, pl.INT32),
                                                            [1, lane_rows], dtype=pl.INT32), pl.FP32)
                    one = pl.tile.full([1, lane_rows], dtype=pl.FP32, value=1.0)
                    token1 = pl.tile.select(pl.tile.cmps(lane_index, 6.0, cmp_type=5), one, 0.0)
                    token2 = pl.tile.select(pl.tile.cmps(lane_index, 12.0, cmp_type=5), one, 0.0)
                    token3 = pl.tile.select(pl.tile.cmps(lane_index, 18.0, cmp_type=5), one, 0.0)
                    query_positions = pl.tile.reshape(pl.tile.adds(pl.tile.add(pl.tile.add(token1, token2), token3),
                        pl.cast(pl.cast(position, pl.INT32), pl.FP32)), [lane_rows, 1])
                    tmp = pl.create_tile([lane_rows, GQA_STREAM_STACK_TOKENS], dtype=pl.FP32, target_memory=pl.Mem.Vec)

                    for tick, (running_max, running_den, running_out, prev_scale) in pl.range(
                        groups + 1, init_values=(state_max, state_den, state_out, lagged_scale)
                    ):
                        if tick < groups:
                            first_key = (first + tick * GQA_STREAM_STACK_PAGES) * 128
                            used_cols = pl.min(GQA_STREAM_STACK_PAGES, end - first - tick * GQA_STREAM_STACK_PAGES) * 128
                            full_group = used_cols == GQA_STREAM_STACK_TOKENS and first_key >= minimum_position and first_key + GQA_STREAM_STACK_TOKENS <= position + 1
                            write_row = transfer_base + tick % GQA_STREAM_RING_SIZE * query_rows + lane_start
                            pl.system.sync_wait(GQA_STREAM_QK_READY, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
                            loaded = pl.load(scores, [write_row, 0], [lane_rows, GQA_STREAM_STACK_TOKENS],
                                             valid_shape=[lane_rows, used_cols], target_memory=pl.Mem.Vec)
                            defined = pl.tile.fillpad_expand(loaded, [lane_rows, GQA_STREAM_STACK_TOKENS], pad_value=0)
                            raw_bf16 = pl.tile.cast(defined, pl.BF16, mode="rint")
                            scaled = pl.tile.mul(pl.tile.cast(raw_bf16, pl.FP32), 1.0 / 16)
                            # BF16 multiplication by 2^-4 matches the serving score boundary.
                            scaled_bf16 = pl.tile.cast(scaled, pl.BF16, mode="rint")
                            if full_group:
                                logits, = pl.yield_(pl.tile.cast(scaled_bf16, pl.FP32))
                            else:
                                indices = pl.tile.cast(pl.tile.arange(pl.cast(first_key, pl.INT32),
                                                                       [1, GQA_STREAM_STACK_TOKENS], dtype=pl.INT32), pl.FP32)
                                matrix = pl.tile.col_expand_mul(
                                    pl.tile.full([lane_rows, GQA_STREAM_STACK_TOKENS], dtype=pl.FP32, value=1.0), indices)
                                causal = pl.tile.cmps(pl.tile.row_expand_sub(matrix, query_positions), 0.0, cmp_type=3)
                                floor = pl.tile.cmps(matrix, pl.cast(pl.cast(minimum_position, pl.INT32), pl.FP32), cmp_type=5)
                                in_group = pl.tile.cmps(matrix, pl.cast(pl.cast(first_key + used_cols, pl.INT32), pl.FP32), cmp_type=2)
                                clipped = pl.tile.select(causal, pl.tile.cast(scaled_bf16, pl.FP32), -1e30)
                                clipped_floor = pl.tile.select(floor, clipped, -1e30)
                                masked = pl.tile.select(in_group, clipped_floor, -1e30)
                                logits, = pl.yield_(masked)

                            local_max = pl.tile.reshape(pl.tile.row_max(logits, tmp), [1, lane_rows])
                            next_max = pl.tile.maximum(running_max, local_max)
                            correction = pl.tile.exp(pl.tile.sub(running_max, next_max))
                            unmasked_mass = pl.tile.exp(pl.tile.row_expand_sub(logits,
                                                       pl.tile.reshape(next_max, [lane_rows, 1])))
                            if full_group:
                                mass, = pl.yield_(unmasked_mass)
                            else:
                                mass, = pl.yield_(pl.tile.select(pl.tile.cmps(logits, -1e29, cmp_type=4),
                                                               unmasked_mass, 0.0))
                            group_den = pl.tile.reshape(pl.tile.row_sum(mass, tmp), [1, lane_rows])
                            probability = pl.tile.cast(mass, pl.BF16, mode="rint")
                            pl.store(probability, [write_row, 0], probs)
                            pl.system.sync_set(GQA_STREAM_PROBABILITY_READY, pipe=pl.PipeType.MTE3, ffts_mode=2,
                                               core_type=pl.KernelType.AIV)
                            next_den = pl.tile.add(pl.tile.mul(running_den, correction), group_den)
                            max_after, den_after, scale_after = pl.yield_(next_max, next_den, correction)
                        else:
                            max_after, den_after, scale_after = pl.yield_(running_max, running_den, prev_scale)

                        if tick > 0:
                            read_row = transfer_base + (tick - 1) % GQA_STREAM_RING_SIZE * query_rows + lane_start
                            pl.system.sync_wait(GQA_STREAM_PV_READY, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
                            group_pv = pl.load(numerators, [read_row, 0], [lane_rows, 256],
                                               target_memory=pl.Mem.Vec)
                            pl.system.sync_set(GQA_STREAM_SLOT_RELEASED, pipe=pl.PipeType.MTE2,
                                               ffts_mode=2, core_type=pl.KernelType.AIV)
                            out_after, = pl.yield_(pl.tile.add(pl.tile.row_expand_mul(
                                running_out, pl.tile.reshape(prev_scale, [lane_rows, 1])), group_pv))
                        else:
                            out_after, = pl.yield_(running_out)
                        final_max, final_den, final_out, final_scale = pl.yield_(
                            max_after, den_after, out_after, scale_after)

                    pl.store(final_max, [task, lane_start], shard_max)
                    pl.store(final_den, [task, lane_start], shard_den)
                    pl.store(final_out, [task * query_rows + lane_start, 0], shard_sum)
    return shard_max, shard_den, shard_sum


@pl.jit.inline(auto_scope=False)
def gqa_merge_compact_shards(gpacked: pl.Tensor, counts: pl.Tensor, row_offsets: pl.Tensor,
                     final_max: pl.Tensor, partial_den: pl.Tensor, partial_sum: pl.Tensor,
                     out: pl.Tensor, query_rows: pl.constexpr,
                     rows_per_worker: pl.constexpr, splits: pl.constexpr,
                     page_rows: pl.constexpr, cols_per_worker: pl.constexpr):
    head_parts = page_rows // rows_per_worker
    col_parts = 256 // cols_per_worker
    workers = pl.tensor.dim(counts, 0) * 2 * head_parts * col_parts
    for worker in pl.spmd(workers, name_hint='qwen_gqa_merge_shards'):
        scan_task = worker // (head_parts * col_parts)
        column_start = (worker % col_parts) * cols_per_worker
        seq = scan_task // 2
        kvhead = scan_task % 2
        head_start = ((worker // col_parts) % head_parts) * rows_per_worker
        count = pl.read(counts, [seq])
        if count > 0 and count * 6 <= query_rows and head_start < count * 6:
            offset_row = pl.read(row_offsets, [seq])
            denominator = pl.tile.full([1, rows_per_worker], dtype=pl.FP32, value=0.0)
            numerator = pl.tile.full([rows_per_worker, cols_per_worker], dtype=pl.FP32, value=0.0)
            maximum = pl.tile.full([1, rows_per_worker], dtype=pl.FP32, value=-1e+30)
            for split, (running_max, running_den, running_sum) in pl.range(
                    splits, init_values=(maximum, denominator, numerator)):
                shard = scan_task * splits + split
                shard_max = pl.load(final_max, [shard, head_start],
                                    [1, rows_per_worker], target_memory=pl.Mem.Vec)
                shard_den = pl.load(partial_den, [shard, head_start],
                                    [1, rows_per_worker], target_memory=pl.Mem.Vec)
                shard_sum = pl.load(partial_sum, [shard * query_rows + head_start, column_start],
                                    [rows_per_worker, cols_per_worker], target_memory=pl.Mem.Vec)
                merged = pl.tile.maximum(running_max, shard_max)
                carry_weight = pl.tile.exp(pl.tile.sub(running_max, merged))
                shard_weight = pl.tile.exp(pl.tile.sub(shard_max, merged))
                next_den = pl.tile.add(pl.tile.mul(running_den, carry_weight), pl.tile.mul(shard_den, shard_weight))
                next_sum = pl.tile.add(
                    pl.tile.row_expand_mul(running_sum, pl.tile.reshape(carry_weight, [rows_per_worker, 1])),
                    pl.tile.row_expand_mul(shard_sum, pl.tile.reshape(shard_weight, [rows_per_worker, 1])))
                merged_max, ordered_den, ordered_sum = pl.yield_(merged, next_den, next_sum)
            denominator = pl.tile.maximums(ordered_den, 1.0)
            weighted = pl.tile.cast(pl.tile.row_expand_div(ordered_sum, pl.tile.reshape(denominator, [rows_per_worker, 1])), pl.BF16, mode='rint')
            gate_tile = pl.load(gpacked, [scan_task * 32 + head_start, column_start], [rows_per_worker, cols_per_worker], target_memory=pl.Mem.Vec)
            gate = pl.tile.cast(gate_tile, pl.FP32)
            gate_exp = pl.tile.exp(pl.tile.neg(pl.tile.abs(gate)))
            positive = pl.tile.select(pl.tile.cmps(gate, 0.0, cmp_type=5),
                                      pl.tile.full([rows_per_worker, cols_per_worker], dtype=pl.FP32, value=1.0), 0.0)
            sigmoid = pl.tile.div(pl.tile.sub(gate_exp, pl.tile.mul(positive, pl.tile.sub(gate_exp, 1.0))),
                                  pl.tile.add(gate_exp, 1.0), high_precision=True)
            sigmoid_bf16 = pl.tile.cast(sigmoid, pl.BF16, mode='rint')
            result = pl.tile.cast(pl.tile.mul(pl.tile.cast(weighted, pl.FP32), pl.tile.cast(sigmoid_bf16, pl.FP32)), pl.BF16, mode='rint')
            for row in pl.range(pl.min(rows_per_worker, count * 6 - head_start)):
                head = head_start + row
                result_row = pl.tile.slice(result, [1, cols_per_worker], [row, 0])
                final_row = offset_row + head // 6
                final_column = (kvhead * 6 + head % 6) * 256 + column_start
                pl.store(result_row, [final_row, final_column], out)
    return out


@pl.jit.inline(auto_scope=False)
def gqa_decode_split_kv_streamed(
    qpacked: pl.Tensor, gpacked: pl.Tensor, ktail: pl.Tensor, vtail: pl.Tensor,
    counts: pl.Tensor, row_offsets: pl.Tensor, positions: pl.Tensor, slots: pl.Tensor,
    tables: pl.Tensor, kpool: pl.Tensor, vpool: pl.Tensor, out: pl.Tensor,
    layer: pl.Scalar[pl.INT32], minimum_position: pl.Scalar[pl.INT32],
    query_rows: pl.constexpr, page_rows: pl.constexpr,
    splits: pl.constexpr = GQA_STREAM_SPLITS,
):
    total_shards = pl.tensor.dim(counts, 0) * 2 * splits
    final_max = pl.create_tensor([total_shards, query_rows], dtype=pl.FP32)
    local_den = pl.create_tensor([total_shards, query_rows], dtype=pl.FP32)
    local_sum = pl.create_tensor([total_shards * query_rows, 256], dtype=pl.FP32)
    final_max, local_den, local_sum = stream_shards(
        qpacked, ktail, vtail, counts, positions, slots, tables, kpool, vpool,
        final_max, local_den, local_sum, layer, minimum_position, query_rows, query_rows // 2, splits)
    return gqa_merge_compact_shards(
        gpacked, counts, row_offsets, final_max, local_den, local_sum,
        out, query_rows, 8, splits, page_rows, 128)


@pl.jit.inline
def paged_attention(q: pl.Tensor, gate: pl.Tensor, counts: pl.Tensor, row_offsets: pl.Tensor, positions: pl.Tensor, slots: pl.Tensor, tables: pl.Tensor, kpool: pl.Tensor, vpool: pl.Tensor, out: pl.Tensor, layer: pl.Scalar[pl.INT32], minimum_position: pl.Scalar[pl.INT32], strip_page_mask: pl.constexpr, single_token_queries: pl.constexpr, mixed_target: pl.Scalar[pl.INT32]):
    batch = pl.tensor.dim(counts, 0)
    qpacked = pl.create_tensor([batch * 64, 256], dtype=pl.BF16)
    gpacked = pl.create_tensor([batch * 64, 256], dtype=pl.BF16)
    ktail = pl.create_tensor([batch * 256, 256], dtype=pl.BF16)
    vtail = pl.create_tensor([batch * 256, 256], dtype=pl.BF16)
    gqa_decode_pack(q, gate, counts, row_offsets, positions, slots, tables, kpool, vpool, qpacked, gpacked, ktail, vtail, layer)
    use_pipeline = 0
    if strip_page_mask:
        if batch == 32:
            if pl.tensor.dim(q, 0) == 128:
                use_pipeline = 1
            elif mixed_target >= 1:
                use_pipeline = 1
    if single_token_queries:
        if batch == 32:
            use_pipeline = 2
    use_split_kv = 0
    if batch == 1:
        split_kv_allowed = mixed_target
        if single_token_queries:
            split_kv_allowed = pl.cast(1, pl.INT32)
        if split_kv_allowed == 1:
            if pl.read(positions, [0]) >= 2048:
                query_count = pl.read(counts, [0])
                if query_count > 0:
                    if query_count <= 4:
                        use_split_kv = 1
    elif batch == 4:
        # Multi-request split-KV streaming: saturate all 24 AIC / 48 AIV cores
        # instead of leaving 67-83% of the chip idle in gqa_decode_page_scan.
        for s_idx in pl.range(batch):
            q_cnt = pl.read(counts, [s_idx])
            if q_cnt > 0:
                if q_cnt <= 4:
                    if pl.read(positions, [s_idx]) >= 2048:
                        use_split_kv = 2
    elif batch == 16:
        for s_idx in pl.range(batch):
            q_cnt = pl.read(counts, [s_idx])
            if q_cnt > 0:
                if q_cnt <= 4:
                    if pl.read(positions, [s_idx]) >= 4096:
                        use_split_kv = 3
    shared_workers = 0
    if mixed_target == 2:
        if use_pipeline == 1:
            if pl.tensor.dim(q, 0) > 128:
                shared_workers = 1
    if shared_workers == 1:
        out = gqa_paged_workers(q, gate, ktail, vtail, counts, row_offsets, positions,
                                           slots, tables, kpool, vpool, out, layer, minimum_position,
                                           qpacked, gpacked, True, True, 32, 16, False, 96, 48, striped_prefill=False)
    else:
        if use_pipeline == 1:
            out = gqa_paged_workers(q, gate, ktail, vtail, counts, row_offsets, positions, slots, tables,
                                    kpool, vpool, out, layer, minimum_position, qpacked, gpacked,
                                    False, True, 32, 16, False, 96, 48, striped_prefill=False)
        elif use_pipeline == 2:
            out = gqa_paged_workers(q, gate, ktail, vtail, counts, row_offsets, positions, slots, tables,
                                    kpool, vpool, out, layer, minimum_position, qpacked, gpacked,
                                    False, True, 16, 8, False, 96, 48, striped_prefill=False)
        elif use_split_kv == 1:
            if single_token_queries:
                if pl.read(positions, [0]) >= 32 * 1024:
                    out = gqa_decode_split_kv_streamed(qpacked, gpacked, ktail, vtail, counts, row_offsets,
                        positions, slots, tables, kpool, vpool, out, layer, minimum_position, 16, 8, GQA_STREAM_SPLITS)
                else:
                    out = gqa_decode_split_kv(qpacked, gpacked, ktail, vtail, counts, row_offsets,
                        positions, slots, tables, kpool, vpool, out, layer, minimum_position, 16, 8)
            else:
                if pl.read(positions, [0]) >= 32 * 1024:
                    out = gqa_decode_split_kv_streamed(qpacked, gpacked, ktail, vtail, counts, row_offsets,
                        positions, slots, tables, kpool, vpool, out, layer, minimum_position, 32, 24, GQA_STREAM_SPLITS)
                else:
                    out = gqa_decode_split_kv(qpacked, gpacked, ktail, vtail, counts, row_offsets,
                        positions, slots, tables, kpool, vpool, out, layer, minimum_position, 32, 24)
        elif use_split_kv == 2:
            if single_token_queries:
                out = gqa_decode_split_kv_streamed(qpacked, gpacked, ktail, vtail, counts, row_offsets,
                    positions, slots, tables, kpool, vpool, out, layer, minimum_position, 16, 8, 6)
            else:
                out = gqa_decode_split_kv_streamed(qpacked, gpacked, ktail, vtail, counts, row_offsets,
                    positions, slots, tables, kpool, vpool, out, layer, minimum_position, 32, 24, 6)
        elif use_split_kv == 3:
            if single_token_queries:
                out = gqa_decode_split_kv_streamed(qpacked, gpacked, ktail, vtail, counts, row_offsets,
                    positions, slots, tables, kpool, vpool, out, layer, minimum_position, 16, 8, 3)
            else:
                out = gqa_decode_split_kv_streamed(qpacked, gpacked, ktail, vtail, counts, row_offsets,
                    positions, slots, tables, kpool, vpool, out, layer, minimum_position, 32, 24, 3)
        elif single_token_queries:
            # Draft proposals have one query token, or six query heads per KV head.
            out = gqa_decode_page_scan(qpacked, gpacked, ktail, vtail, counts, row_offsets, positions, slots, tables, kpool, vpool,
                                       out, layer, minimum_position, strip_page_mask, 16)
        else:
            out = gqa_decode_page_scan(qpacked, gpacked, ktail, vtail, counts, row_offsets, positions, slots, tables, kpool, vpool,
                                       out, layer, minimum_position, strip_page_mask, 32)
        any_prefill = pl.cast(0, pl.INT32)
        for ws in pl.range(batch):
            if pl.read(counts, [ws]) > 4:
                any_prefill = pl.cast(1, pl.INT32)
        if any_prefill == 1:
            if minimum_position == 0:
                out = gqa_wide_prefill_swpipe(
                    q, gate, ktail, vtail, counts, row_offsets, positions,
                    slots, tables, kpool, vpool, out, layer,
                )
            else:
                out = gqa_paged_workers(q, gate, ktail, vtail, counts, row_offsets, positions, slots, tables, kpool, vpool, out, layer, minimum_position, qpacked, gpacked, True, False, 32, 16, False, 96, 48, striped_prefill=False)
    zero_tail(out, counts, row_offsets, 3072)
    return out


@pl.jit.inline
def full_attention(x: pl.Tensor, qw: pl.Tensor, kw: pl.Tensor, vw: pl.Tensor, qgamma: pl.Tensor, kgamma: pl.Tensor, ow: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor, counts: pl.Tensor, row_offsets: pl.Tensor, positions: pl.Tensor, slots: pl.Tensor, tables: pl.Tensor, kpool: pl.Tensor, vpool: pl.Tensor, partial: pl.Tensor, layer: pl.Scalar[pl.INT32], minimum_position: pl.Scalar[pl.INT32],
                   qp: pl.Tensor, kp: pl.Tensor, vp: pl.Tensor, q: pl.Tensor, k: pl.Tensor, draft_attn_gate_ws: pl.Tensor, attended: pl.Tensor):
    qp = linear_bf16(x, qw, qp, 6144, 5120)
    kp = linear_bf16(x, kw, kp, 512, 5120)
    vp = linear_bf16(x, vw, vp, 512, 5120)
    q, k, draft_attn_gate_ws = prepare_heads_draft(qp, kp, qgamma, kgamma, cos, sin, q, k, draft_attn_gate_ws, 0)
    kpool, vpool = write_kv(k, vp, counts, row_offsets, positions, slots, tables, kpool, vpool, layer, 0)
    attended = paged_attention(q, draft_attn_gate_ws, counts, row_offsets, positions, slots, tables, kpool, vpool, attended, layer, minimum_position, False, single_token_queries=True, mixed_target=0)
    partial = linear_partial(attended, ow, partial, 5120, 3072)
    return (partial, kpool, vpool)


@pl.jit.inline(auto_scope=False)
def full_attention_scratch(x: pl.Tensor, qkv_w: pl.Tensor, qgamma: pl.Tensor, kgamma: pl.Tensor, ow: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor, counts: pl.Tensor, row_offsets: pl.Tensor, positions: pl.Tensor, slots: pl.Tensor, tables: pl.Tensor, kpool: pl.Tensor, vpool: pl.Tensor, fa_partial_out: pl.Tensor[[R, 5120], pl.FP32], layer: pl.Scalar[pl.INT32], minimum_position: pl.Scalar[pl.INT32], fa_projected_qkv_ws: pl.Tensor[[R, 7168], pl.BF16], fa_q_ws: pl.Tensor[[R, 3072], pl.BF16], fa_k_ws: pl.Tensor[[R, 512], pl.BF16], fa_gate_ws: pl.Tensor[[R, 3072], pl.BF16], fa_attended_ws: pl.Tensor[[R, 3072], pl.BF16], wide_decode: pl.Scalar[pl.INT32], verify_mode: pl.Scalar[pl.INT32],
                           rounded_partial: pl.Tensor[[R, 5120], pl.BF16], use_large_mixed: pl.Scalar[pl.INT32],
                           direct_tp: pl.Scalar[pl.INT32]):
    if wide_decode == 1:
        rows = pl.tensor.dim(x, 0)
        if rows == 16:
            linear_qkv_decode_band(x, qkv_w, fa_projected_qkv_ws, 16)
        elif rows == 32:
            linear_qkv_decode_band(x, qkv_w, fa_projected_qkv_ws, 32)
        elif rows == 48:
            linear_qkv_decode_band(x, qkv_w, fa_projected_qkv_ws, 48)
        elif rows == 64:
            linear_qkv_decode_band(x, qkv_w, fa_projected_qkv_ws, 64)
        elif rows == 80:
            linear_qkv_decode_band(x, qkv_w, fa_projected_qkv_ws, 80)
        elif rows == 96:
            linear_qkv_decode_band(x, qkv_w, fa_projected_qkv_ws, 96)
        elif rows == 112:
            linear_qkv_decode_band(x, qkv_w, fa_projected_qkv_ws, 112)
        else:
            linear_bf16_m128_prefix(x, qkv_w, fa_projected_qkv_ws, 7168, 5120)
    else:
        linear_bf16_with_wide_prefill(x, qkv_w, fa_projected_qkv_ws, verify_mode, 7168, 5120)
    # Pass the complete allocation and select columns inside the kernels so
    # the projected Q/K/V loads use the correct 7168-element row stride.
    prepare_heads(fa_projected_qkv_ws, fa_projected_qkv_ws, qgamma, kgamma, cos, sin, fa_q_ws, fa_k_ws, fa_gate_ws, 6144)
    write_target_kv(fa_k_ws, fa_projected_qkv_ws, counts, row_offsets, positions, slots, tables, kpool, vpool, layer, 6656)
    paged_attention(fa_q_ws, fa_gate_ws, counts, row_offsets, positions, slots, tables, kpool, vpool, fa_attended_ws, layer, minimum_position, True, single_token_queries=False, mixed_target=verify_mode)
    if wide_decode == 1:
        attention_output_decode(fa_attended_ws, ow, fa_partial_out)
    elif use_large_mixed == 1:
        if direct_tp == 0:
            attention_partial_bf16(fa_attended_ws, ow, rounded_partial)
    else:
        linear_partial(fa_attended_ws, ow, fa_partial_out, 5120, 3072)
    return (fa_partial_out, kpool, vpool)


@pl.jit.inline(auto_scope=False)
def full_attention_scratch_split_qkv(x: pl.Tensor, qkv_w: pl.Tensor, qgamma: pl.Tensor, kgamma: pl.Tensor, ow: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor, counts: pl.Tensor, row_offsets: pl.Tensor, positions: pl.Tensor, slots: pl.Tensor, tables: pl.Tensor, kpool: pl.Tensor, vpool: pl.Tensor, fa_partial_out: pl.Tensor[[R, 5120], pl.FP32], layer: pl.Scalar[pl.INT32], minimum_position: pl.Scalar[pl.INT32], fa_projected_q_ws: pl.Tensor[[R, 6144], pl.BF16], fa_projected_k_ws: pl.Tensor[[R, 512], pl.BF16], fa_projected_v_ws: pl.Tensor[[R, 512], pl.BF16], fa_q_ws: pl.Tensor[[R, 3072], pl.BF16], fa_k_ws: pl.Tensor[[R, 512], pl.BF16], fa_gate_ws: pl.Tensor[[R, 3072], pl.BF16], fa_attended_ws: pl.Tensor[[R, 3072], pl.BF16],
                                     verify_mode: pl.Scalar[pl.INT32], use_small_mixed_bands: pl.Scalar[pl.INT32]):
    qw = pl.slice(qkv_w, [6144, 5120], [0, 0])
    kw = pl.slice(qkv_w, [512, 5120], [6144, 0])
    vw = pl.slice(qkv_w, [512, 5120], [6656, 0])
    if use_small_mixed_bands == 1:
        linear_bf16_bands(x, qw, fa_projected_q_ws, 6144, 5120)
        linear_bf16_bands(x, kw, fa_projected_k_ws, 512, 5120)
        linear_bf16_bands(x, vw, fa_projected_v_ws, 512, 5120)
    else:
        linear_bf16(x, qw, fa_projected_q_ws, 6144, 5120)
        linear_bf16(x, kw, fa_projected_k_ws, 512, 5120)
        linear_bf16(x, vw, fa_projected_v_ws, 512, 5120)
    prepare_heads(fa_projected_q_ws, fa_projected_k_ws, qgamma, kgamma, cos, sin, fa_q_ws, fa_k_ws, fa_gate_ws, 0)
    write_target_kv(fa_k_ws, fa_projected_v_ws, counts, row_offsets, positions, slots, tables, kpool, vpool, layer, 0)
    decode_mode = pl.cast(0, pl.INT32)
    if verify_mode == 1:
        decode_mode = pl.cast(1, pl.INT32)
    paged_attention(fa_q_ws, fa_gate_ws, counts, row_offsets, positions, slots, tables, kpool, vpool, fa_attended_ws, layer, minimum_position, True, single_token_queries=False, mixed_target=decode_mode)
    if use_small_mixed_bands == 1:
        linear_partial_bands(fa_attended_ws, ow, fa_partial_out, 5120, 3072)
    else:
        linear_partial(fa_attended_ws, ow, fa_partial_out, 5120, 3072)
    return (fa_partial_out, kpool, vpool)


@pl.jit(auto_scope=False)
def full_attn_layer_fwd(
    qp: pl.Tensor[[R, 6144], pl.BF16],
    kp: pl.Tensor[[R, 512], pl.BF16],
    vp: pl.Tensor[[R, 512], pl.BF16],
    qgamma: pl.Tensor[[1, 256], pl.FP32],
    kgamma: pl.Tensor[[1, 256], pl.FP32],
    cos: pl.Tensor[[R, 64], pl.BF16],
    sin: pl.Tensor[[R, 64], pl.BF16],
    counts: pl.Tensor[[B], pl.INT32],
    row_offsets: pl.Tensor[[B], pl.INT32],
    positions: pl.Tensor[[B], pl.INT32],
    slots: pl.Tensor[[B], pl.INT32],
    tables: pl.Tensor[[32, TABLE], pl.INT32],
    kpool: pl.InOut[pl.Tensor[[17, 2, POOL, 128, 256], pl.BF16]],
    vpool: pl.InOut[pl.Tensor[[17, 2, POOL, 128, 256], pl.BF16]],
    out: pl.Out[pl.Tensor[[R, 3072], pl.BF16]],
    mixed_target: pl.Scalar[pl.INT32],
):
    rows = pl.tensor.dim(qp, 0)
    q = pl.create_tensor([rows, 3072], dtype=pl.BF16)
    k = pl.create_tensor([rows, 512], dtype=pl.BF16)
    gate = pl.create_tensor([rows, 3072], dtype=pl.BF16)
    prepare_heads(qp, kp, qgamma, kgamma, cos, sin, q, k, gate, 0)
    write_target_kv(k, vp, counts, row_offsets, positions, slots, tables, kpool, vpool, 0, 0)
    paged_attention(
        q, gate, counts, row_offsets, positions, slots, tables, kpool, vpool,
        out, 0, 0, True, False, mixed_target,
    )
    return kpool, vpool, out


def _norm_rope_ref(raw, gamma, cos, sin):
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


def _golden_full_attn(tensors):
    import math
    import torch

    qp = tensors["qp"]
    kp = tensors["kp"]
    vp = tensors["vp"]
    qgamma = tensors["qgamma"][0]
    kgamma = tensors["kgamma"][0]
    cos = tensors["cos"]
    sin = tensors["sin"]
    counts = tensors["counts"].tolist()
    offsets = tensors["row_offsets"].tolist()
    positions = tensors["positions"].tolist()
    slots = tensors["slots"].tolist()
    tables = tensors["tables"]
    kpool = tensors["kpool"]
    vpool = tensors["vpool"]
    rows = qp.shape[0]
    out = torch.zeros((rows, 3072), dtype=torch.bfloat16)

    scale = 1.0 / math.sqrt(256.0)
    for seq_idx, (count, off, pos, slot) in enumerate(zip(counts, offsets, positions, slots)):
        if count <= 0:
            continue
        q_raw = qp[off : off + count].view(count, 12, 512)
        q_in = q_raw[:, :, :256]
        gate_in = q_raw[:, :, 256:].float()
        k_in = kp[off : off + count].view(count, 2, 256)
        v_in = vp[off : off + count].view(count, 2, 256)
        c_seq = cos[off : off + count].unsqueeze(1)
        s_seq = sin[off : off + count].unsqueeze(1)
        q_rot = _norm_rope_ref(q_in, qgamma, c_seq, s_seq)
        k_rot = _norm_rope_ref(k_in, kgamma, c_seq, s_seq)

        # Append K/V into paged pool at layer 0.
        for t in range(count):
            p = pos + t
            blk = int(tables[slot, p // 128].item())
            idx = p % 128
            for kh in range(2):
                kpool[0, kh, blk, idx].copy_(k_rot[t, kh])
                vpool[0, kh, blk, idx].copy_(v_in[t, kh])

        # Gather full causal KV history [0 .. pos + count - 1].
        total_kv = pos + count
        num_pages = (total_kv + 127) // 128
        pages = [int(tables[slot, b].item()) for b in range(num_pages)]
        k_hist = torch.cat([kpool[0, :, p] for p in pages], dim=1)[:, :total_kv, :].float()
        v_hist = torch.cat([vpool[0, :, p] for p in pages], dim=1)[:, :total_kv, :].float()

        q_pos = torch.arange(pos, pos + count)[:, None]
        k_pos = torch.arange(total_kv)[None, :]
        causal = k_pos <= q_pos

        seq_out = torch.empty((count, 12, 256), dtype=torch.bfloat16)
        for h in range(12):
            kh = h // 6
            scores = (q_rot[:, h].float() @ k_hist[kh].T) * scale
            scores = scores.masked_fill(~causal, -1e30)
            probs = torch.softmax(scores, dim=-1)
            ctx = (probs @ v_hist[kh]).to(torch.bfloat16).float()
            g = torch.sigmoid(gate_in[:, h]).to(torch.bfloat16).float()
            seq_out[:, h] = (ctx * g).to(torch.bfloat16)
        out[off : off + count].copy_(seq_out.view(count, 3072))
    tensors["out"].copy_(out)


def _make_rope_tables(rows: int, positions_per_row):
    import torch

    pos = torch.tensor(positions_per_row, dtype=torch.float32)[:, None]
    freqs = 1.0 / (10000.0 ** (torch.arange(0, 32, dtype=torch.float32) / 32.0))
    angles = pos * freqs[None, :]
    cos = torch.cat([torch.cos(angles), torch.cos(angles)], dim=-1).to(torch.bfloat16)
    sin = torch.cat([torch.sin(angles), torch.sin(angles)], dim=-1).to(torch.bfloat16)
    return cos, sin


def _build_full_attn_specs(
    rows: int,
    counts_list: list[int],
    offsets_list: list[int],
    positions_list: list[int],
    pool: int,
    table_len: int,
    mixed_target: int,
    seed: int,
    poison_tail: bool = False,
):
    import torch
    from golden import ScalarSpec, TensorSpec

    batch = len(counts_list)
    gen = torch.Generator().manual_seed(seed)
    qp = (torch.randn(rows, 6144, generator=gen) * 0.3).to(torch.bfloat16)
    kp = (torch.randn(rows, 512, generator=gen) * 0.3).to(torch.bfloat16)
    vp = (torch.randn(rows, 512, generator=gen) * 0.3).to(torch.bfloat16)
    if poison_tail:
        active = offsets_list[-1] + counts_list[-1]
        qp[active:] = float("nan")
        kp[active:] = float("nan")
        vp[active:] = float("nan")

    qgamma = 1.0 + 0.1 * torch.randn(1, 256, generator=gen)
    kgamma = 1.0 + 0.1 * torch.randn(1, 256, generator=gen)

    row_pos = [0] * rows
    tables = torch.zeros((32, table_len), dtype=torch.int32)
    kpool = torch.zeros((17, 2, pool, 128, 256), dtype=torch.bfloat16)
    vpool = torch.zeros((17, 2, pool, 128, 256), dtype=torch.bfloat16)
    next_page = 1
    for slot, (cnt, off, pos) in enumerate(zip(counts_list, offsets_list, positions_list)):
        for t in range(cnt):
            row_pos[off + t] = pos + t
        pages_needed = (pos + cnt + 127) // 128
        for p_idx in range(pages_needed):
            tables[slot, p_idx] = next_page
            if p_idx * 128 < pos:
                kpool[0, :, next_page] = (torch.randn(2, 128, 256, generator=gen) * 0.25).to(torch.bfloat16)
                vpool[0, :, next_page] = (torch.randn(2, 128, 256, generator=gen) * 0.25).to(torch.bfloat16)
            next_page += 1
    assert next_page <= pool, f"need {next_page} pages but pool={pool}"
    cos, sin = _make_rope_tables(rows, row_pos)

    return [
        TensorSpec("qp", [rows, 6144], torch.bfloat16, init_value=qp),
        TensorSpec("kp", [rows, 512], torch.bfloat16, init_value=kp),
        TensorSpec("vp", [rows, 512], torch.bfloat16, init_value=vp),
        TensorSpec("qgamma", [1, 256], torch.float32, init_value=qgamma),
        TensorSpec("kgamma", [1, 256], torch.float32, init_value=kgamma),
        TensorSpec("cos", [rows, 64], torch.bfloat16, init_value=cos),
        TensorSpec("sin", [rows, 64], torch.bfloat16, init_value=sin),
        TensorSpec("counts", [batch], torch.int32, init_value=torch.tensor(counts_list, dtype=torch.int32)),
        TensorSpec("row_offsets", [batch], torch.int32, init_value=torch.tensor(offsets_list, dtype=torch.int32)),
        TensorSpec("positions", [batch], torch.int32, init_value=torch.tensor(positions_list, dtype=torch.int32)),
        TensorSpec("slots", [batch], torch.int32, init_value=torch.arange(batch, dtype=torch.int32)),
        TensorSpec("tables", [32, table_len], torch.int32, init_value=tables),
        TensorSpec("kpool", [17, 2, pool, 128, 256], torch.bfloat16, init_value=kpool),
        TensorSpec("vpool", [17, 2, pool, 128, 256], torch.bfloat16, init_value=vpool),
        TensorSpec("out", [rows, 3072], torch.bfloat16),
        ScalarSpec("mixed_target", torch.int32, mixed_target),
    ]


def _make_kv_pool_comparator(specs, counts_list, positions_list, exact_appended: bool):
    """Validate appended KV rows (exact for V, ratio_reldiff for RoPE K) and exact pool preservation."""
    import torch
    from golden import ratio_reldiff

    tables = next(s.init_value for s in specs if s.name == "tables")
    num_cmp = ratio_reldiff(diff_thd=0.01, pct_thd=0.01)

    def _cmp(actual, expected, **kwargs):
        if not torch.equal(actual[1:], expected[1:]):
            return False, "untouched layers 1..16 modified"
        appended_mask = torch.zeros(actual.shape[2:4], dtype=torch.bool)
        for slot, (cnt, pos) in enumerate(zip(counts_list, positions_list)):
            for t in range(cnt):
                p = pos + t
                blk = int(tables[slot, p // 128].item())
                appended_mask[blk, p % 128] = True
        a_app = actual[0][:, appended_mask, :]
        e_app = expected[0][:, appended_mask, :]
        if exact_appended:
            if not torch.equal(a_app, e_app):
                return False, "appended V rows do not match exactly"
        else:
            ok, msg = num_cmp(a_app, e_app, **kwargs)
            if not ok:
                return False, f"appended K rows mismatch: {msg}"
        if not torch.equal(actual[0][:, ~appended_mask, :], expected[0][:, ~appended_mask, :]):
            return False, "non-appended layer-0 KV slots modified"
        return True, "appended KV rows valid and untouched pool entries exact"

    return _cmp


if __name__ == "__main__":
    import argparse

    from golden import ratio_reldiff, run

    parser = argparse.ArgumentParser(description="Qwen3.8-27B BF16 full attention golden tests.")
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a2a3", "a5"], default="a2a3")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--compile-only", action="store_true", default=False)
    args = parser.parse_args()

    cases = [
        ("prefill_pos0", 192, [160], [0], [0], 8, 8, 0, 901, False),
        ("prefill_pos128", 192, [160], [0], [128], 8, 8, 0, 902, False),
        ("mixed_decode_prefill_nan_tail", 192, [3, 140], [0, 3], [135, 0], 12, 8, 0, 903, True),
        ("decode_splitkv_b4", 16, [1, 4, 2, 3], [0, 1, 5, 7], [2048, 2176, 2050, 2200], 80, 32, 1, 904, False),
    ]
    for name, rows, counts_l, offsets_l, pos_l, pool, tbl, mixed, seed, poison in cases:
        print(f"[case] full_attn {name}", flush=True)
        specs = _build_full_attn_specs(rows, counts_l, offsets_l, pos_l, pool, tbl, mixed, seed, poison)
        result = run(
            fn=full_attn_layer_fwd,
            specs=specs,
            golden_fn=_golden_full_attn,
            config=dict(backend_type=args.backend_type, execution_mode=False, device_id=args.device),
            compare_fn={
                "kpool": _make_kv_pool_comparator(specs, counts_l, pos_l, exact_appended=False),
                "vpool": _make_kv_pool_comparator(specs, counts_l, pos_l, exact_appended=True),
                "out": ratio_reldiff(diff_thd=0.02, pct_thd=0.02),
            },
            compile_only=args.compile_only,
        )
        if not result.passed:
            if result.error:
                print(result.error)
            raise SystemExit(f"FAILED full_attn {name}")
