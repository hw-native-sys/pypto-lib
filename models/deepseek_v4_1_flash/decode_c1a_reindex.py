# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""C1A reindex decode attention with HC."""

from quant import decode_window_cache_compare, packed_cache_compare

import pypto.language as pl


from config import (
    CACHE_ROWS_DYN,
    INDEX_CACHE_GROUP, FLASH as M, CMP_BLOCKS_DYN, INDEX_BLOCKS_DYN, INDEX_POOL_BLOCKS_DYN,
    ORI_BLOCKS_DYN, TABLE_DYN, T_DYN, WINDOW_CACHE_BYTES, COMPRESSED_CACHE_BYTES,
)
from hc import (
    build_decode_attention_hc_specs, decode_attention_fixture_inputs, golden_decode_attention_hc, mega_mhc,
)
from indexer_ops import make_paged_sparse_workspace, score_reindex_native, score_reindex_reuse_native
from indexer_ops import (
    INDEX_PROJECTION_CORES, index_q_postprocess, index_weights_projection,
)
from qkv_proj_rope import (
    DECODE_ROPE_ROWS_DYN, INDEX_QUERY_WIDTH, NATIVE_INDEXED_WEIGHT_BYTES,
    decode_qkv_fixture_names, prepare_decode_qkv_specs, qkv_proj,
)
from flashmla import decode_mla
from o_proj import mx_o_projection


# model config
LOCAL_H = M.num_attention_heads
LOCAL_O_GROUPS = M.o_groups
LOCAL_O_WIDTH = M.o_groups * M.o_lora_rank
D = M.hidden_size
HEAD_DIM = M.head_dim
ROPE_DIM = M.qk_rope_head_dim
O_LORA = M.o_lora_rank
O_GROUP_IN = M.num_attention_heads * M.head_dim // M.o_groups
HC_MULT = M.hc_mult
HC_DIM = M.hc_dim
MIX_HC = M.mix_hc
INDEX_H = M.index_n_heads
INDEX_DIM = M.index_head_dim
INDEX_TOPK = M.index_topk
CANDIDATE_BLOCK_SIZE = M.candidate_block_size



@pl.jit.inline(auto_scope=False)
def decode_c1a_reindex(
    x_norm: pl.Tensor[[T_DYN, D], pl.BF16],
    payload: pl.Tensor[[T_DYN, D], pl.FP8E4M3FN],
    scales: pl.Tensor,
    wqkv: pl.Tensor[[NATIVE_INDEXED_WEIGHT_BYTES], pl.UINT8],
    kv_norm_weight: pl.Tensor[[HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[LOCAL_O_GROUPS, O_GROUP_IN // 64, O_LORA], pl.INT16],
    wo_b: pl.Tensor[[D, LOCAL_O_WIDTH], pl.FP8E4M3FN],
    wo_b_scale: pl.Tensor[[LOCAL_O_WIDTH // 64, D], pl.INT16],
    rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    qkv_rope_table: pl.Tensor[[DECODE_ROPE_ROWS_DYN, ROPE_DIM], pl.FP32],
    qkv_positions: pl.Tensor[[T_DYN], pl.INT32],
    window_slots: pl.Tensor[[T_DYN], pl.INT32],
    window_indices: pl.Tensor[[T_DYN, 128], pl.INT32],
    window_cache: pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8],
    compressed_cache: pl.Tensor[[CMP_BLOCKS_DYN, CACHE_ROWS_DYN, 1, COMPRESSED_CACHE_BYTES], pl.UINT8],
    request_ids: pl.Tensor[[T_DYN], pl.INT32],
    compressed_lens: pl.Tensor[[T_DYN], pl.INT32],
    index_cache: pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_DIM // 2 + INDEX_DIM // INDEX_CACHE_GROUP], pl.UINT8],
    index_block_table: pl.Tensor[[T_DYN, TABLE_DYN], pl.INT32],
    pool_block_ids: pl.Tensor[[T_DYN, INDEX_POOL_BLOCKS_DYN], pl.INT32],
    index_weights_proj: pl.Tensor[[INDEX_H, D], pl.BF16],
    mapping: pl.Tensor,
    physical: pl.Tensor,
    kv_splits: pl.Tensor,
    compact: pl.Tensor,
    stats: pl.Tensor,
    range_costs: pl.Tensor,
    compact_lens: pl.Tensor,
    is_first: pl.Scalar[pl.INT32],
    topk_indices: pl.Tensor[[T_DYN, INDEX_TOPK], pl.INT32],
    output: pl.Out[pl.Tensor[[T_DYN, D], pl.BF16]],
    num_tokens: pl.Scalar[pl.INT32],
    # Table pitches are evaluated by the caller outside the graph scope: a live tensor.dim inside a Spmd
    # wrapper is not traceable as a Group argument.
    table_stride: pl.Scalar[pl.INDEX],
    table_width: pl.Scalar[pl.INDEX],
):
    """Run native QKV, sparse attention and O projection."""
    tokens = pl.tensor.dim(payload, 0)
    index_query = pl.create_tensor([tokens, INDEX_H * INDEX_DIM // 2], dtype=pl.UINT8)
    index_query_scale = pl.create_tensor([tokens * INDEX_H, 4], dtype=pl.FP8E8M0)
    index_weights = pl.create_tensor([tokens, INDEX_H], dtype=pl.BF16)
    projected_query = pl.create_tensor([tokens, LOCAL_H * HEAD_DIM + INDEX_QUERY_WIDTH], dtype=pl.BF16)
    qkv_proj(
        payload, scales, kv_norm_weight, wqkv, qkv_rope_table, qkv_positions,
        window_slots, window_cache, tokens, projected_query,
    )
    index_q_b = pl.slice(projected_query, [tokens, INDEX_H * INDEX_DIM], [0, LOCAL_H * HEAD_DIM])
    index_q_postprocess(index_q_b, rope_cos, rope_sin, index_query, index_query_scale, num_tokens, LOCAL_H * HEAD_DIM + INDEX_QUERY_WIDTH)
    with pl.spmd(INDEX_PROJECTION_CORES, name_hint="index_weights_projection"):
        index_weights_projection(x_norm, index_weights_proj, index_weights, num_tokens)

    # Flat extern operands: created here (the graph body) so the stride pass proves packed storage once;
    # the kernels take the pitches as explicit scalars.
    score_cache_view = pl.reshape(
        index_cache,
        [pl.tensor.dim(index_cache, 0) * pl.tensor.dim(index_cache, 1) * (INDEX_DIM // 2 + INDEX_DIM // INDEX_CACHE_GROUP)],
    )
    score_table_view = pl.reshape(
        index_block_table, [pl.tensor.dim(index_block_table, 0) * pl.tensor.dim(index_block_table, 1)],
    )
    if is_first != 0:
        score_reindex_native(
            index_query, index_query_scale, index_weights, score_cache_view,
            score_table_view, request_ids, compressed_lens, pool_block_ids,
            mapping, physical, kv_splits, compact, stats, range_costs, compact_lens,
            topk_indices, num_tokens, pl.tensor.dim(index_cache, 1), table_stride, table_width,
        )
    else:
        score_reindex_reuse_native(
            index_query, index_query_scale, index_weights, score_cache_view,
            score_table_view, compressed_lens, pool_block_ids,
            mapping, physical, kv_splits, compact, compact_lens, topk_indices, num_tokens,
            pl.tensor.dim(index_cache, 1), table_stride, table_width,
        )

    attn_payload, attn_scales = decode_mla(
        projected_query, window_indices, window_cache, topk_indices, compressed_cache,
        attn_sink, rope_cos, rope_sin, num_tokens, INDEX_TOPK,
    )
    mx_o_projection(
        attn_payload, attn_scales, wo_a, wo_a_scale, wo_b, wo_b_scale, output, num_tokens, prefill=False,
    )
    return output


@pl.jit.inline(auto_scope=False)
def _negate_2d(
    src: pl.Tensor,
    dst: pl.Tensor,
    cols: pl.constexpr,
    tile_cols: pl.constexpr,
    is_fp32: pl.constexpr,
):
    """Negate a 2-D ND tensor row-wise to synthesize distinct warmup query/weight inputs."""
    rows = pl.tensor.dim(src, 0)
    workers = pl.max(1, pl.min(rows, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="negate_reuse_warmup"):
        worker = pl.tile.get_block_idx()
        stride = pl.tile.get_block_num()
        for row in pl.range(worker, rows, stride):
            for col in pl.range(0, cols, tile_cols):
                tile = pl.tile.load(src, [row, col], [1, tile_cols], target_memory=pl.MemorySpace.Vec)
                zero = pl.tile.full([1, tile_cols], dtype=pl.FP32, value=0.0)
                if is_fp32:
                    dst = pl.tile.store(pl.sub(zero, tile), [row, col], dst)
                else:
                    neg = pl.sub(zero, pl.cast(tile, pl.FP32))
                    dst = pl.tile.store(pl.cast(neg, pl.BF16), [row, col], dst)


@pl.jit
def l2_decode_c1a_reindex(
    previous: pl.Tensor[[T_DYN, D], pl.BF16],
    residual: pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16],
    prev_post_mix: pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32],
    prev_residual_mix: pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32],
    pre_mix: pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32],
    hc_attn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[3], pl.FP32],
    hc_attn_base: pl.Tensor[[MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[D], pl.BF16],
    wqkv: pl.Tensor[[NATIVE_INDEXED_WEIGHT_BYTES], pl.UINT8],
    kv_norm_weight: pl.Tensor[[HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[LOCAL_O_GROUPS, O_GROUP_IN // 64, O_LORA], pl.INT16],
    wo_b: pl.Tensor[[D, LOCAL_O_WIDTH], pl.FP8E4M3FN],
    wo_b_scale: pl.Tensor[[LOCAL_O_WIDTH // 64, D], pl.INT16],
    rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    qkv_rope_table: pl.Tensor[[DECODE_ROPE_ROWS_DYN, ROPE_DIM], pl.FP32],
    qkv_positions: pl.Tensor[[T_DYN], pl.INT32],
    window_slots: pl.Tensor[[T_DYN], pl.INT32],
    window_indices: pl.Tensor[[T_DYN, 128], pl.INT32],
    request_ids: pl.Tensor[[T_DYN], pl.INT32],
    compressed_lens: pl.Tensor[[T_DYN], pl.INT32],
    index_block_table: pl.Tensor[[T_DYN, TABLE_DYN], pl.INT32],
    index_weights_proj: pl.Tensor[[INDEX_H, D], pl.BF16],
    window_cache: pl.InOut[pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    compressed_cache: pl.InOut[pl.Tensor[[CMP_BLOCKS_DYN, CACHE_ROWS_DYN, 1, COMPRESSED_CACHE_BYTES], pl.UINT8]],
    index_cache: pl.InOut[pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_DIM // 2 + INDEX_DIM // INDEX_CACHE_GROUP], pl.UINT8]],
    pool_block_ids: pl.InOut[pl.Tensor[[T_DYN, INDEX_POOL_BLOCKS_DYN], pl.INT32]],
    topk_indices: pl.Out[pl.Tensor[[T_DYN, INDEX_TOPK], pl.INT32]],
    output: pl.Out[pl.Tensor[[T_DYN, D], pl.BF16]],
    next_residual: pl.Out[pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16]],
    next_post_mix: pl.Out[pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32]],
    next_residual_mix: pl.Out[pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32]],
    next_pre_mix: pl.Out[pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32]],
    num_tokens: pl.Scalar[pl.INT32],
    validate_reuse: pl.constexpr = False,
):
    previous.bind_dynamic(0, T_DYN)
    qkv_rope_table.bind_dynamic(0, DECODE_ROPE_ROWS_DYN)
    window_cache.bind_dynamic(0, ORI_BLOCKS_DYN)
    compressed_cache.bind_dynamic(0, CMP_BLOCKS_DYN)
    compressed_cache.bind_dynamic(1, CACHE_ROWS_DYN)
    index_cache.bind_dynamic(0, INDEX_BLOCKS_DYN)
    index_cache.bind_dynamic(1, CACHE_ROWS_DYN)
    index_block_table.bind_dynamic(0, T_DYN)
    index_block_table.bind_dynamic(1, TABLE_DYN)
    pool_block_ids.bind_dynamic(1, INDEX_POOL_BLOCKS_DYN)
    mhc_rows = pl.tensor.dim(previous, 0)
    x_norm = pl.create_tensor([mhc_rows, D], dtype=pl.BF16)
    payload = pl.create_tensor([mhc_rows, D], dtype=pl.FP8E4M3FN)
    mhc_scale_pitch = (mhc_rows + 3) // 4 * 4
    scales = pl.create_tensor([D // 64, mhc_scale_pitch], dtype=pl.INT16)
    mega_mhc(
        previous, residual, pre_mix, prev_post_mix, prev_residual_mix,
        hc_attn_fn, hc_attn_scale, hc_attn_base, attn_norm_weight,
        next_residual, next_pre_mix, next_post_mix, next_residual_mix,
        x_norm, payload, scales,
    )
    mapping, physical, kv_splits, compact, stats, range_costs, compact_lens = make_paged_sparse_workspace(
        payload, capacity=0,
    )
    if validate_reuse:
        # First pass builds compacted NZ KV using negated query RoPE and head weights so the
        # reuse pass must score the real query/weights against compact rather than pass-1 state.
        warmup_x_norm = pl.create_tensor([mhc_rows, D], dtype=pl.BF16)
        warmup_rope_sin = pl.create_tensor([mhc_rows, ROPE_DIM // 2], dtype=pl.FP32)
        _negate_2d(x_norm, warmup_x_norm, D, 1024, False)
        _negate_2d(rope_sin, warmup_rope_sin, ROPE_DIM // 2, ROPE_DIM // 2, True)
        warmup_topk = pl.create_tensor([mhc_rows, INDEX_TOPK], dtype=pl.INT32)
        warmup_out = pl.create_tensor([mhc_rows, D], dtype=pl.BF16)
        decode_c1a_reindex(
            warmup_x_norm, payload, scales, wqkv, kv_norm_weight, attn_sink, wo_a, wo_a_scale, wo_b, wo_b_scale,
            rope_cos, warmup_rope_sin, qkv_rope_table, qkv_positions, window_slots, window_indices, window_cache,
            compressed_cache, request_ids, compressed_lens, index_cache, index_block_table,
            pool_block_ids, index_weights_proj,
            mapping, physical, kv_splits, compact, stats, range_costs, compact_lens, 1,
            warmup_topk, warmup_out, num_tokens, pl.tensor.dim(index_block_table, 1), pl.tensor.dim(index_block_table, 1),
        )
        is_first = pl.const(0, pl.INT32)
    else:
        is_first = pl.const(1, pl.INT32)
    decode_c1a_reindex(
        x_norm, payload, scales, wqkv, kv_norm_weight, attn_sink, wo_a, wo_a_scale, wo_b, wo_b_scale,
        rope_cos, rope_sin, qkv_rope_table, qkv_positions, window_slots, window_indices, window_cache,
        compressed_cache, request_ids, compressed_lens, index_cache, index_block_table,
        pool_block_ids, index_weights_proj,
        mapping, physical, kv_splits, compact, stats, range_costs, compact_lens, is_first,
        topk_indices, output, num_tokens, pl.tensor.dim(index_block_table, 1), pl.tensor.dim(index_block_table, 1),
    )


@pl.jit.host
def l3_decode_c1a_reindex(
    previous: pl.Tensor[[T_DYN, D], pl.BF16],
    residual: pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16],
    prev_post_mix: pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32],
    prev_residual_mix: pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32],
    pre_mix: pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32],
    hc_attn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[3], pl.FP32],
    hc_attn_base: pl.Tensor[[MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[D], pl.BF16],
    wqkv: pl.Tensor[[NATIVE_INDEXED_WEIGHT_BYTES], pl.UINT8],
    kv_norm_weight: pl.Tensor[[HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[LOCAL_O_GROUPS, O_LORA, O_GROUP_IN], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[LOCAL_O_GROUPS, O_GROUP_IN // 64, O_LORA], pl.INT16],
    wo_b: pl.Tensor[[D, LOCAL_O_WIDTH], pl.FP8E4M3FN],
    wo_b_scale: pl.Tensor[[LOCAL_O_WIDTH // 64, D], pl.INT16],
    rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    qkv_rope_table: pl.Tensor[[DECODE_ROPE_ROWS_DYN, ROPE_DIM], pl.FP32],
    qkv_positions: pl.Tensor[[T_DYN], pl.INT32],
    window_slots: pl.Tensor[[T_DYN], pl.INT32],
    window_indices: pl.Tensor[[T_DYN, 128], pl.INT32],
    request_ids: pl.Tensor[[T_DYN], pl.INT32],
    compressed_lens: pl.Tensor[[T_DYN], pl.INT32],
    index_block_table: pl.Tensor[[T_DYN, TABLE_DYN], pl.INT32],
    index_weights_proj: pl.Tensor[[INDEX_H, D], pl.BF16],
    window_cache: pl.InOut[pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    compressed_cache: pl.InOut[pl.Tensor[[CMP_BLOCKS_DYN, CACHE_ROWS_DYN, 1, COMPRESSED_CACHE_BYTES], pl.UINT8]],
    index_cache: pl.InOut[pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_DIM // 2 + INDEX_DIM // INDEX_CACHE_GROUP], pl.UINT8]],
    pool_block_ids: pl.InOut[pl.Tensor[[T_DYN, INDEX_POOL_BLOCKS_DYN], pl.INT32]],
    topk_indices: pl.Out[pl.Tensor[[T_DYN, INDEX_TOPK], pl.INT32]],
    output: pl.Out[pl.Tensor[[T_DYN, D], pl.BF16]],
    next_residual: pl.Out[pl.Tensor[[T_DYN, HC_MULT, D], pl.BF16]],
    next_post_mix: pl.Out[pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32]],
    next_residual_mix: pl.Out[pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32]],
    next_pre_mix: pl.Out[pl.Tensor[[T_DYN, HC_MULT, 1], pl.FP32]],
    num_tokens: pl.Scalar[pl.INT32],
    validate_reuse: pl.constexpr = False,
):
    previous.bind_dynamic(0, T_DYN)
    qkv_rope_table.bind_dynamic(0, DECODE_ROPE_ROWS_DYN)
    rope_cos.bind_dynamic(0, T_DYN)
    window_cache.bind_dynamic(0, ORI_BLOCKS_DYN)
    compressed_cache.bind_dynamic(0, CMP_BLOCKS_DYN)
    compressed_cache.bind_dynamic(1, CACHE_ROWS_DYN)
    index_cache.bind_dynamic(0, INDEX_BLOCKS_DYN)
    index_cache.bind_dynamic(1, CACHE_ROWS_DYN)
    index_block_table.bind_dynamic(0, T_DYN)
    index_block_table.bind_dynamic(1, TABLE_DYN)
    pool_block_ids.bind_dynamic(1, INDEX_POOL_BLOCKS_DYN)
    l2_decode_c1a_reindex(
        previous, residual, prev_post_mix, prev_residual_mix, pre_mix, hc_attn_fn, hc_attn_scale,
        hc_attn_base, attn_norm_weight, wqkv, kv_norm_weight, attn_sink, wo_a, wo_a_scale, wo_b,
        wo_b_scale, rope_cos, rope_sin, qkv_rope_table, qkv_positions, window_slots, window_indices,
        request_ids, compressed_lens, index_block_table, index_weights_proj, window_cache, compressed_cache,
        index_cache, pool_block_ids, topk_indices, output,
        next_residual, next_post_mix, next_residual_mix, next_pre_mix, num_tokens, validate_reuse=validate_reuse, device=0,
    )


def validate_reindex_replay(source, tokens):
    """Check the fixed-width Full pool before native sparse planning trusts its prefix."""
    from pathlib import Path
    import torch
    from utils import validate_decode_candidate_pool

    inputs = Path(source) / "in"
    lengths = torch.load(inputs / "compressed_lens.pt", weights_only=True)
    pool = torch.load(inputs / "pool_block_ids.pt", weights_only=True)
    validate_decode_candidate_pool(pool, lengths, tokens)


if __name__ == "__main__":
    from functools import partial
    from config import BLOCK_SIZE, DECODE_BATCH, DECODE_SEQ
    from decode_c1a_full import build_c1a_specs, compare_c1a_topk, golden_c1a
    from golden import ratio_allclose, run

    from utils import DECODE_FIXTURE_PREFIX

    import argparse

    from pypto.ir import DistributedConfig

    parser = argparse.ArgumentParser(description="A5 HC C1A reindex validation")
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a5"], default="a5")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument(
        "--start-pos", "--startpos", dest="startpos",
        type=lambda value: [int(part) for part in value.split(",")],
        default=[DECODE_FIXTURE_PREFIX] * DECODE_BATCH,
        help="comma-separated prefix lengths per request",
    )
    parser.add_argument(
        "--query-lens", type=lambda value: [int(part) for part in value.split(",")],
        help="comma-separated query lengths per request (default: config.DECODE_SEQ each)",
    )
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--case", choices=["random", "ragged", "masked", "sink", "reuse"], default="random")
    parser.add_argument("--compile-only", action="store_true", default=False)
    parser.add_argument("--save-data", action="store_true", default=False)
    parser.add_argument("--golden-data", type=str, default=None)
    parser.add_argument("--runtime-dir", type=str, default=None)
    parser.add_argument("--prepare-only", action="store_true",
                        help="off-card step: compile and save inputs/golden, never dispatch to a device")
    parser.add_argument("--dump-passes", action="store_true", default=False)
    parser.add_argument("--enable-chip-swimlane", type=int, nargs="?", const=1, default=0, choices=range(5))
    args = parser.parse_args()
    args.requests = len(args.startpos)
    if args.query_lens is None:
        args.query_lens = [DECODE_SEQ] * args.requests
    if len(args.query_lens) != args.requests:
        parser.error("--query-lens must contain one length per --start-pos value")
    if any(length <= 0 for length in args.query_lens):
        parser.error("--query-lens must contain positive lengths")
    ends = [pos + length for pos, length in zip(args.startpos, args.query_lens)]
    if min(args.startpos) < 0 or max(ends) > M.max_position_embeddings:
        parser.error("query blocks must fit the model position range")
    args.tokens = sum(args.query_lens)
    if args.golden_data:
        validate_reindex_replay(args.golden_data, args.tokens)
    args.pages = (max(ends) + BLOCK_SIZE - 1) // BLOCK_SIZE
    validate_reuse = args.case == "reuse"
    spec_case = "ragged" if validate_reuse else args.case
    host = l3_decode_c1a_reindex.specialize(validate_reuse=validate_reuse)
    param_names = [name for name in l3_decode_c1a_reindex.param_names if name != "validate_reuse"]
    specs = None
    if not args.golden_data:
        fixture_names = decode_qkv_fixture_names(param_names, indexed=True)
        specs = build_c1a_specs(
            "reindex", args.tokens, args.pages, args.requests, args.seed, spec_case,
            start_pos=args.startpos, query_lens=args.query_lens, param_names=decode_attention_fixture_inputs(fixture_names),
        )
        specs = build_decode_attention_hc_specs(specs, fixture_names, args.seed)

    specs, replay, replay_dir, reference = prepare_decode_qkv_specs(
        specs, args, param_names,
        lambda tensors: golden_decode_attention_hc(
            tensors, partial(golden_c1a, mode="reindex", qa_scale_alg=1, input_scale_alg=1),
        ), indexed=True,
    )
    result = run(
        a5_default_runtime="host_build_graph",
        fn=host,
        specs=specs,
        golden_fn=reference,
        compile_only=args.compile_only,
        save_data=args.save_data,
        golden_data=replay,
        runtime_dir=args.runtime_dir,
        prepare_only=args.prepare_only,
        config=dict(
            backend_type=args.backend_type,
            execution_mode=args.execution_mode,
            dump_passes=args.dump_passes,
            enable_chip_swimlane=args.enable_chip_swimlane,
            distributed_config=DistributedConfig(device_ids=[args.device], num_sub_workers=0),
        ),
        rtol=1e-3,
        atol=1e-3,
        compare_fn={
            "topk_indices": partial(compare_c1a_topk, reindex=True),
            "pool_block_ids": ratio_allclose(atol=0.0, rtol=0.0, max_error_ratio=0.0),
            "next_pre_mix": ratio_allclose(atol=2.5e-5, rtol=5e-3),
            "next_post_mix": ratio_allclose(atol=2.5e-5, rtol=5e-3),
            "next_residual_mix": ratio_allclose(atol=2.5e-5, rtol=5e-3),
            "next_residual": ratio_allclose(atol=5e-4, rtol=8e-3, max_error_ratio=1e-3),
            "output": ratio_allclose(atol=1e-2, rtol=1e-2, max_error_ratio=0.01),
            "window_cache": decode_window_cache_compare(args.tokens),
            "compressed_cache": packed_cache_compare(
                ratio_allclose(atol=0.0, rtol=0.0, max_error_ratio=0.0),
                ratio_allclose(atol=0.0, rtol=0.0, max_error_ratio=0.0),
                fp4=True,
            ),
            "index_cache": ratio_allclose(atol=0.0, rtol=0.0, max_error_ratio=0.0),
        },
    )
    if not result.passed:
        raise SystemExit(result.error or 1)
