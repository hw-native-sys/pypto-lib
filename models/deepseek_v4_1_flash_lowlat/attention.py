# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# ci: no-sim
"""Single-rank dispatch for the six target attention layer modes."""

import pypto.language as pl
import pypto.language.distributed as pld
import torch
from golden import ScalarSpec, TensorSpec

from models.deepseek_v4_1_flash_lowlat.collectives import COMM_MODES, LANES
from models.deepseek_v4_1_flash_lowlat.compressor import FIXTURE_HISTORY, STATE_RING, compress
from models.deepseek_v4_1_flash_lowlat.config import (
    C1A_STORAGE_ROWS, C2A_STORAGE_ROWS, COMPRESSED_CACHE_BYTES, D, HC_MIX, HC_MULT,
    HEAD_DIM, INDEX_HEADS, INDEX_HEAD_DIM, INDEX_ROW_BYTES, O_LORA, Q_LORA, WINDOW_CACHE_BYTES,
)
from models.deepseek_v4_1_flash_lowlat.decode_indexer import POOL, TOP, WIDTH, project_packed_index_query, select_index
from models.deepseek_v4_1_flash_lowlat.decode_shapes import M_TILE, MX_GROUP, SIGNAL_WORDS, cache_owners, layer_mode
from models.deepseek_v4_1_flash_lowlat.hc import SPLIT_RMS, hc_project
from models.deepseek_v4_1_flash_lowlat.o_proj import GROUP_WIDTH, o_latent_project, o_project
from models.deepseek_v4_1_flash_lowlat.projection import rms_input_buffers, rms_quant, rms_quant_prepared
from models.deepseek_v4_1_flash_lowlat.qkv_proj_rope import project_unrotated_query
from models.deepseek_v4_1_flash_lowlat.sparse_attention import check as check_sparse
from models.deepseek_v4_1_flash_lowlat.sparse_attention import CMP_PARTS, compressed_partials
from models.deepseek_v4_1_flash_lowlat.swa import (
    STATS_TILE, UNION_TILE, WINDOW_PARTS, attend_into, dual_partials, merge_attention_quant,
)
from models.deepseek_v4_1_flash_lowlat.utils import FP8
from models.deepseek_v4_1_flash_lowlat.validation import validate

LAYER_MODES = ("swa", "c2a_full", "c2a_reuse", "c1a_full", "c1a_reindex", "c1a_reuse")
CACHE_ROWS = 256


@pl.jit.inline(auto_scope=False)
def attention(
    x: pl.Tensor, incoming: pl.Tensor, norm: pl.Tensor, linear: pl.Tensor, gain: pl.Tensor, bias: pl.Tensor,
    ones: pl.Tensor, active: pl.Tensor, qa: pl.Tensor, sa: pl.Tensor, qb: pl.Tensor, sb: pl.Tensor,
    kv: pl.Tensor, skv: pl.Tensor, qnorm: pl.Tensor, kvnorm: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor,
    slots: pl.Tensor, cache: pl.Tensor, union_slots: pl.Tensor, key_positions: pl.Tensor,
    positions: pl.Tensor, sink: pl.Tensor, wa: pl.Tensor, swa_scale: pl.Tensor, wb: pl.Tensor, swb: pl.Tensor,
    cmpw: pl.Tensor, cmpgate: pl.Tensor, cmpnorm: pl.Tensor, index_key: pl.Tensor, index_norm: pl.Tensor,
    cmp_cos: pl.Tensor, cmp_sin: pl.Tensor, ring: pl.Tensor, pending: pl.Tensor,
    cmp: pl.Tensor, idx: pl.Tensor, pages: pl.Tensor, request: pl.Tensor,
    idxq: pl.Tensor, idxs: pl.Tensor, idxw: pl.Tensor, top: pl.Tensor, pool: pl.Tensor,
    pre: pl.Tensor, out: pl.Tensor,
    rs: pld.DistributedTensor, ag: pld.DistributedTensor, signal: pld.DistributedTensor,
    row_window: pld.DistributedTensor, pool_window: pld.DistributedTensor, index_signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], epoch: pl.Tensor, index_epoch: pl.Tensor,
    layer: pl.Scalar[pl.INDEX], layer_offset: pl.Scalar[pl.INDEX], index_offset: pl.Scalar[pl.INDEX],
    tp: pl.constexpr, rows: pl.constexpr, width: pl.constexpr, heads: pl.constexpr,
    q_width: pl.constexpr, packed_q: pl.constexpr, padded_heads: pl.constexpr,
    groups: pl.constexpr, o_width: pl.constexpr, comm_mode: pl.constexpr, use_union_kv: pl.constexpr,
    previous_top: pl.Scalar[pl.TASK_ID], previous_cache: pl.Scalar[pl.TASK_ID], previous_pool: pl.Scalar[pl.TASK_ID],
    previous_sent: pl.Scalar[pl.TASK_ID] = None,
    prepared: pl.Tensor = None, squares: pl.Tensor = None, use_prepared: pl.Scalar[pl.INDEX] = 0,
    next_z: pl.Tensor = None, next_squares: pl.Tensor = None, prepare_rms: pl.Scalar[pl.INDEX] = 0,
):
    """Run the layer's attention and keep the candidate pool live independently."""
    post = pl.create_tensor([rows, HC_MULT], dtype=pl.FP32)
    comb = pl.create_tensor([rows, HC_MULT * HC_MULT], dtype=pl.FP32)
    pre, post, comb, mixes = hc_project(x, linear, gain, bias, pre, post, comb, rows)
    normalized = pl.create_tensor([M_TILE, D], dtype=pl.BF16)
    start = pl.system.task_invalid()
    if SPLIT_RMS != 0:
        normalized, q_input, q_codes, z_ready = rms_quant_prepared(
            x, incoming, norm, active, normalized, prepared, squares, D, rows, 1, use_prepared)
    else:
        normalized, q_input, q_codes, z_ready = rms_quant(
            x, incoming, norm, active, normalized, D, rows, 1, 1, start)
    query = pl.create_tensor([M_TILE, q_width], dtype=pl.BF16)
    query, cache, q_ready, window_ready, _latent, q_quantized, q_payload, q_scale = project_unrotated_query(
        q_input, q_codes, active, qa, sa, qb, sb, kv, skv, qnorm, kvnorm, cos, sin, slots,
        query, cache, rows, heads, q_width, z_ready,
    )
    is_source = ((layer == 2 or layer == 8 or layer == 14 or layer == 20)
                 or (layer >= 24 and layer % 4 == 0))
    split = layer < 2 or is_source or use_union_kv
    win_num = pl.create_tensor([rows * WINDOW_PARTS * padded_heads, HEAD_DIM], dtype=pl.FP32)
    win_stats = pl.create_tensor([rows * WINDOW_PARTS * padded_heads, STATS_TILE], dtype=pl.FP32)
    win_done = pl.system.task_invalid()
    if split:
        win_num, win_stats, watched = attend_into(
            query, cache, union_slots, key_positions, positions, query, union_slots, union_slots,
            rows, heads, padded_heads, WINDOW_PARTS, CACHE_ROWS, 0, q_ready, start, window_ready,
            cos, sin, True, win_num, win_stats,
        )
        win_done = watched
    data = pl.create_tensor([groups, M_TILE, GROUP_WIDTH], dtype=pl.FP8E4M3FN)
    codes = pl.create_tensor([groups, 1, M_TILE * GROUP_WIDTH // MX_GROUP], dtype=pl.UINT8)
    top_ready = previous_top
    pool_ready = previous_pool
    cache_ready = previous_cache
    active_cmp = cmp
    active_idx = idx
    attn_ready = pl.system.task_invalid()
    if layer < 2:
        data, codes, ready = merge_attention_quant(win_num, win_stats, win_num, win_stats, sink, cos, sin,
                                                   active, data, codes, heads, rows, 0, GROUP_WIDTH, win_done, start)
        attn_ready = ready
    else:
        if layer == 2 or layer == 8 or layer == 14:
            active_cmp, active_idx, published = compress(
                normalized, cmpw, cmpgate, cmpnorm, index_key, index_norm,
                cmp_cos, cmp_sin, request, ring, pending, cmp, idx, rows, 2, z_ready,
            )
            cache_ready = published
        elif layer == 20:
            active_cmp, active_idx, published = compress(
                normalized, cmpw, cmpgate, cmpnorm, index_key, index_norm,
                cmp_cos, cmp_sin, request, ring, pending, cmp, idx, rows, 1, z_ready,
            )
            cache_ready = published
        if is_source:
            iq, qscale, iw, packed, weighted = project_packed_index_query(
                normalized, q_payload, q_scale, idxq, idxs, idxw, cos, sin, rows, z_ready, q_quantized,
            )
            if layer < 20:
                top, pool, selected, _ = select_index(
                    iq, qscale, iw, active_idx, pages, request, pool, top, pool,
                    row_window, pool_window, index_signal, index_epoch, rank, index_offset, rows, tp,
                    "seq_shard", C2A_STORAGE_ROWS, 2, 0, 0, 0, packed, weighted, cache_ready, pool_ready,
                )
                top_ready = selected
            elif layer == 20:
                top, pool, selected, coarse = select_index(
                    iq, qscale, iw, active_idx, pages, request, pool, top, pool,
                    row_window, pool_window, index_signal, index_epoch, rank, index_offset, rows, tp,
                    "seq_shard", C1A_STORAGE_ROWS, 1, 0, 1, 0, packed, weighted, cache_ready, pool_ready,
                )
                top_ready = selected
                pool_ready = coarse
            else:
                top, pool, selected, _ = select_index(
                    iq, qscale, iw, active_idx, pages, request, pool, top, pool,
                    row_window, pool_window, index_signal, index_epoch, rank, index_offset, rows, tp,
                    "seq_shard", C1A_STORAGE_ROWS, 1, 1, 0, 0, packed, weighted, cache_ready, pool_ready,
                )
                top_ready = selected
        if split:
            cmp_num, cmp_stats, cmp_done = compressed_partials(
                query, active_cmp, top, rows, heads, padded_heads, use_union_kv,
                q_ready, top_ready, cache_ready, cos, sin, True,
            )
            data, codes, ready = merge_attention_quant(
                win_num, win_stats, cmp_num, cmp_stats, sink, cos, sin, active,
                data, codes, heads, rows, CMP_PARTS, GROUP_WIDTH, win_done, cmp_done,
            )
        else:
            win_num, win_stats, cmp_num, cmp_stats, done = dual_partials(
                query, cache, union_slots, key_positions, positions, active_cmp, top, win_num, win_stats,
                cos, sin, rows, heads, padded_heads, CACHE_ROWS, CMP_PARTS,
                q_ready, window_ready, top_ready, cache_ready,
            )
            data, codes, ready = merge_attention_quant(
                win_num, win_stats, cmp_num, cmp_stats, sink, cos, sin, active,
                data, codes, heads, rows, CMP_PARTS, GROUP_WIDTH, done, done,
            )
        attn_ready = ready
    projected = pl.create_tensor([M_TILE, o_width], dtype=pl.FP8E4M3FN)
    scale = pl.create_tensor([1, M_TILE * o_width // MX_GROUP], dtype=pl.UINT8)
    projected, scale, ready = o_latent_project(data, codes, wa, swa_scale, active, projected, scale,
                                               groups, o_width, attn_ready)
    sent = o_project(projected, scale, wb, swb, x, post, comb, out, rs, ag, signal,
              rank, epoch, tp, rows, width, o_width, comm_mode, ready, mixes, layer_offset, previous_sent,
              pre, next_z, next_squares, prepare_rms)
    return pre, out, top_ready, cache_ready, pool_ready, sent


def attention_weight_specs(g):
    q_width = g.local_h * HEAD_DIM
    groups = g.local_o_groups
    o_width = groups * O_LORA
    f32, bf, byte = torch.float32, torch.bfloat16, torch.uint8
    return (
        ("norm", (1, D), bf), ("linear", (HC_MIX, HC_MULT * D), f32),
        ("gain", (1, 3), f32), ("bias", (1, HC_MIX), f32),
        ("qa", (D, Q_LORA), FP8), ("sa", (D // 32, Q_LORA), byte),
        ("qb", (Q_LORA, q_width), FP8), ("sb", (Q_LORA // 32, q_width), byte),
        ("kv", (D, HEAD_DIM), FP8), ("skv", (D // 32, HEAD_DIM), byte),
        ("qnorm", (1, Q_LORA), bf), ("kvnorm", (1, HEAD_DIM), bf), ("sink", (1, g.local_h), f32),
        ("wa", (groups, GROUP_WIDTH, O_LORA), FP8), ("swa_scale", (groups, GROUP_WIDTH // 32, O_LORA), byte),
        ("wb", (o_width, D), FP8), ("swb", (o_width // 32, D), byte),
    )


def compression_weight_specs():
    bf = torch.bfloat16
    return (
        ("cmpw", (D, HEAD_DIM), bf), ("cmpgate", (D, HEAD_DIM), bf), ("cmpnorm", (1, HEAD_DIM), bf),
        ("index_key", (HEAD_DIM, INDEX_HEAD_DIM), bf), ("index_norm", (1, INDEX_HEAD_DIM), bf),
    )


def index_weight_specs():
    return (
        ("idxq", (Q_LORA, WIDTH), FP8), ("idxs", (Q_LORA // 32, WIDTH), torch.uint8),
        ("idxw", (D, INDEX_HEADS), torch.bfloat16),
    )


def attention_geometry(g):
    return (
        ("tp", g.tp), ("rows", g.rows), ("width", g.local_d), ("heads", g.local_h),
        ("q_width", g.local_h * HEAD_DIM), ("packed_q", max(M_TILE, g.rows * g.local_h)),
        ("padded_heads", max(M_TILE, g.local_h)), ("groups", g.local_o_groups),
        ("o_width", g.local_o_groups * O_LORA),
    )


@pl.jit(auto_scope=False)
def attention_rank(
    norm: pl.Tensor, linear: pl.Tensor, gain: pl.Tensor, bias: pl.Tensor, qa: pl.Tensor,
    sa: pl.Tensor, qb: pl.Tensor, sb: pl.Tensor, kv: pl.Tensor, skv: pl.Tensor,
    qnorm: pl.Tensor, kvnorm: pl.Tensor, sink: pl.Tensor, wa: pl.Tensor, swa_scale: pl.Tensor,
    wb: pl.Tensor, swb: pl.Tensor, cmpw: pl.Tensor, cmpgate: pl.Tensor, cmpnorm: pl.Tensor,
    index_key: pl.Tensor, index_norm: pl.Tensor, idxq: pl.Tensor, idxs: pl.Tensor, idxw: pl.Tensor,
    x: pl.Tensor, incoming: pl.Tensor, ones: pl.Tensor, active: pl.Tensor, cos: pl.Tensor,
    sin: pl.Tensor, slots: pl.Tensor, cache: pl.InOut[pl.Tensor], union_slots: pl.Tensor, key_positions: pl.Tensor,
    positions: pl.Tensor, cmp_cos: pl.Tensor, cmp_sin: pl.Tensor, ring: pl.Tensor, pending: pl.InOut[pl.Tensor],
    cmp: pl.InOut[pl.Tensor], idx: pl.InOut[pl.Tensor], pages: pl.Tensor, request: pl.Tensor, top: pl.InOut[pl.Tensor],
    pool: pl.InOut[pl.Tensor], pre: pl.Out[pl.Tensor], out: pl.Out[pl.Tensor], epoch: pl.Tensor, index_epoch: pl.Tensor,
    rs: pld.DistributedTensor, ag: pld.DistributedTensor, signal: pld.DistributedTensor,
    row_window: pld.DistributedTensor, pool_window: pld.DistributedTensor, index_signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32],
    tp: pl.constexpr, rows: pl.constexpr, width: pl.constexpr, heads: pl.constexpr,
    q_width: pl.constexpr, packed_q: pl.constexpr, padded_heads: pl.constexpr, groups: pl.constexpr,
    o_width: pl.constexpr,
    comm_mode: pl.constexpr, mode: pl.constexpr, use_union_kv: pl.constexpr,
):
    layer = 0
    if mode == "c2a_full":
        layer = 2
    elif mode == "c2a_reuse":
        layer = 3
    elif mode == "c1a_full":
        layer = 20
    elif mode == "c1a_reindex":
        layer = 24
    elif mode == "c1a_reuse":
        layer = 21
    start = pl.system.task_invalid()
    z, squares = rms_input_buffers(rows, D)
    pre, out, _, _, _, sent = attention(
        x, incoming, norm, linear, gain, bias, ones, active, qa, sa, qb, sb, kv, skv,
        qnorm, kvnorm, cos, sin, slots, cache, union_slots, key_positions, positions, sink, wa, swa_scale, wb, swb,
        cmpw, cmpgate, cmpnorm, index_key, index_norm, cmp_cos, cmp_sin, ring, pending,
        cmp, idx, pages, request, idxq, idxs, idxw, top, pool, pre, out,
        rs, ag, signal, row_window, pool_window, index_signal,
        rank, epoch, index_epoch, layer, 0, 0, tp, rows, width, heads, q_width, packed_q, padded_heads,
        groups, o_width, comm_mode, use_union_kv, start, start, start, start,
        z, squares, 0, z, squares, 0,
    )
    return pre, out


@pl.jit.host
def attention_entry(
    norm: pl.Tensor, linear: pl.Tensor, gain: pl.Tensor, bias: pl.Tensor, qa: pl.Tensor,
    sa: pl.Tensor, qb: pl.Tensor, sb: pl.Tensor, kv: pl.Tensor, skv: pl.Tensor,
    qnorm: pl.Tensor, kvnorm: pl.Tensor, sink: pl.Tensor, wa: pl.Tensor, swa_scale: pl.Tensor,
    wb: pl.Tensor, swb: pl.Tensor, cmpw: pl.Tensor, cmpgate: pl.Tensor, cmpnorm: pl.Tensor,
    index_key: pl.Tensor, index_norm: pl.Tensor, idxq: pl.Tensor, idxs: pl.Tensor, idxw: pl.Tensor,
    x: pl.Tensor, incoming: pl.Tensor, ones: pl.Tensor, active: pl.Tensor, cos: pl.Tensor,
    sin: pl.Tensor, slots: pl.Tensor, cache: pl.InOut[pl.Tensor], union_slots: pl.Tensor, key_positions: pl.Tensor,
    positions: pl.Tensor, cmp_cos: pl.Tensor, cmp_sin: pl.Tensor, ring: pl.Tensor, pending: pl.InOut[pl.Tensor],
    cmp: pl.InOut[pl.Tensor], idx: pl.InOut[pl.Tensor], pages: pl.Tensor, request: pl.Tensor, top: pl.InOut[pl.Tensor],
    pool: pl.InOut[pl.Tensor], pre: pl.Out[pl.Tensor], out: pl.Out[pl.Tensor], epoch: pl.Tensor, index_epoch: pl.Tensor,
    tp: pl.constexpr, rows: pl.constexpr, width: pl.constexpr, heads: pl.constexpr,
    q_width: pl.constexpr, packed_q: pl.constexpr, padded_heads: pl.constexpr, groups: pl.constexpr,
    o_width: pl.constexpr,
    comm_mode: pl.constexpr, mode: pl.constexpr, use_union_kv: pl.constexpr,
):
    rs_rows = LANES * tp * rows
    rs_width = width
    if comm_mode == "mesh":
        rs_width = D
    ag_rows = LANES * tp * rows
    comm_rows = LANES * 3 * tp
    band_handle = pld.alloc_window_buffer([rs_rows, rs_width], dtype=pl.FP32)
    reduced_handle = pld.alloc_window_buffer([ag_rows, width], dtype=pl.BF16)
    signal_handle = pld.alloc_window_buffer([comm_rows, SIGNAL_WORDS], dtype=pl.INT32)
    row_handle = pld.alloc_window_buffer([ag_rows, 2 * TOP], dtype=pl.INT32)
    pool_handle = pld.alloc_window_buffer([ag_rows, 2 * POOL], dtype=pl.INT32)
    index_handle = pld.alloc_window_buffer([LANES * 3 * tp, SIGNAL_WORDS], dtype=pl.INT32)
    for rank in pl.range(pld.world_size()):
        rs = pld.window(band_handle, [rs_rows, rs_width], dtype=pl.FP32)
        ag = pld.window(reduced_handle, [ag_rows, width], dtype=pl.BF16)
        signal = pld.window(signal_handle, [comm_rows, SIGNAL_WORDS], dtype=pl.INT32)
        row_window = pld.window(row_handle, [ag_rows, 2 * TOP], dtype=pl.INT32)
        pool_window = pld.window(pool_handle, [ag_rows, 2 * POOL], dtype=pl.INT32)
        index_signal = pld.window(index_handle, [LANES * 3 * tp, SIGNAL_WORDS], dtype=pl.INT32)
        attention_rank(
            norm[rank], linear[rank], gain[rank], bias[rank], qa[rank], sa[rank], qb[rank], sb[rank],
            kv[rank], skv[rank], qnorm[rank], kvnorm[rank], sink[rank], wa[rank], swa_scale[rank], wb[rank],
            swb[rank], cmpw[rank], cmpgate[rank], cmpnorm[rank], index_key[rank], index_norm[rank], idxq[rank], idxs[rank],
            idxw[rank], x[rank], incoming[rank], ones[rank], active[rank], cos[rank], sin[rank], slots[rank],
            cache[rank], union_slots[rank], key_positions[rank], positions[rank], cmp_cos[rank], cmp_sin[rank], ring[rank], pending[rank],
            cmp[rank], idx[rank], pages[rank], request[rank], top[rank], pool[rank], pre[rank], out[rank],
            epoch[rank], index_epoch[rank],
            rs, ag, signal, row_window, pool_window, index_signal, rank,
            tp, rows, width, heads, q_width, packed_q, padded_heads, groups, o_width,
            comm_mode, mode, use_union_kv, device=rank,
        )
    return pre, out


def build(g):
    f32, bf, byte, i32 = torch.float32, torch.bfloat16, torch.uint8, torch.int32
    tensors = (
        *attention_weight_specs(g), *compression_weight_specs(), *index_weight_specs(),
        ("x", (M_TILE, HC_MULT, D), f32), ("incoming", (M_TILE, HC_MULT), f32),
        ("ones", (1, M_TILE), f32), ("active", (1, 8), i32),
        ("cos", (M_TILE, 32), f32), ("sin", (M_TILE, 32), f32), ("slots", (M_TILE,), i32),
        ("cache", (2, 128, WINDOW_CACHE_BYTES), byte), ("union_slots", (1, UNION_TILE), i32),
        ("key_positions", (1, UNION_TILE), i32), ("positions", (1, M_TILE), i32),
        ("cmp_cos", (M_TILE, 32), f32), ("cmp_sin", (M_TILE, 32), f32),
        ("ring", (STATE_RING, 2 * HEAD_DIM), f32), ("pending", (M_TILE, 2 * HEAD_DIM), f32),
        ("cmp", (FIXTURE_HISTORY + M_TILE, COMPRESSED_CACHE_BYTES), byte),
        ("idx", (FIXTURE_HISTORY + M_TILE, INDEX_ROW_BYTES), byte),
        ("pages", (FIXTURE_HISTORY // C2A_STORAGE_ROWS,), i32), ("request", (8,), i32),
        ("top", (g.rows, TOP), i32), ("pool", (g.rows, POOL), i32),
        ("pre", (g.rows, HC_MULT), f32), ("out", (M_TILE, HC_MULT, D), f32),
        ("epoch", (1,), i32), ("index_epoch", (1,), i32),
    )
    return [
        *(TensorSpec(name, [g.tp, *shape], dtype) for name, shape, dtype in tensors),
        *(ScalarSpec(name, i32, value) for name, value in attention_geometry(g)),
    ]


def check(g):
    assert tuple(layer_mode(i) for i in (0, 2, 3, 20, 24, 25)) == LAYER_MODES
    assert [cache_owners(i) for i in (0, 7, 13, 19, 23, 27, 39)] == [
        (None, None), (2, 2), (8, 8), (14, 14), (20, 20), (20, 24), (20, 36),
    ]
    check_sparse(g)


if __name__ == "__main__":
    validate(attention_entry, build, check, distributed=True, comm_modes=COMM_MODES,
             variants={"mode": LAYER_MODES, "use_union_kv": (0, 1)})
