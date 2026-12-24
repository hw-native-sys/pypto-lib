# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Causal grouped-query attention with online softmax over each request's cached and current tokens."""

import pypto.language as pl

from models.qwen3_8_27b_w8a8.config import KV_PAGE_SIZE, QWEN3_8_27B

# Dynamic shape variables.
T_DYN = pl.dynamic("T_DYN")                 # tokens
K_DYN = pl.dynamic("K_DYN")                 # cached prefix plus current tokens
ROW_DYN = pl.dynamic("ATTN_ROW_DYN")       # packed cache-owner rows

# model config
HQ = QWEN3_8_27B.num_attention_heads    # query heads
HKV = QWEN3_8_27B.num_key_value_heads   # KV heads
D = QWEN3_8_27B.head_dim                # head dimension
Q_WIDTH = HQ * D
KV_WIDTH = HKV * D
GROUP = HQ // HKV

# tiling
ROW_TILE = 64
KV_TILE = 256
AIV_LANES = 2
LANE_TILE = ROW_TILE // AIV_LANES
BIAS_WIDTH = 2 * KV_TILE - ROW_TILE
M_SEED = -3.0e38
MASK_NEG = -1.0e30

if ROW_TILE % AIV_LANES or KV_TILE % ROW_TILE:
    raise ValueError("Each KV tile must contain whole query tiles split evenly across the vector lanes")

# validation
DEFAULT_CASES = ((256, 1), (512, 1), (768, 2))
BENCH_SEQ = 8192


def causal_bias(row_tile: int = ROW_TILE, kv_tile: int = KV_TILE):
    """The mask table: `[row_tile, 2 * kv_tile - row_tile]` FP32, 0 or MASK_NEG.

    Column `c'` of row `i` is open when `c' <= i + kv_tile - row_tile`. A
    diagonal tile whose first key sits `diag` positions before its first query
    reads the `kv_tile` columns from `kv_tile - row_tile - diag`, which opens
    exactly the keys `c <= i + diag`.
    """
    import torch

    rows = torch.arange(row_tile)[:, None]
    cols = torch.arange(2 * kv_tile - row_tile)[None, :]
    open_ = cols <= rows + (kv_tile - row_tile)
    return torch.where(open_, 0.0, MASK_NEG).to(torch.float32)


def row_starts(t: int, rows: int = 1) -> list:
    """The packed start of each of `rows` rows tiling `t` tokens, each a multiple of KV_TILE.

    The first `rows - 1` rows take one KV tile and the last takes the rest, so a packed
    case has rows of unequal length and a last row that spans several KV tiles.
    """
    tiles = t // KV_TILE
    if t % KV_TILE or rows < 1 or rows > tiles:
        raise ValueError(f"{rows} rows need t a multiple of KV_TILE={KV_TILE} and at least "
                         f"{rows * KV_TILE} tokens; got t={t}")
    starts, tile = [], 0
    for size in [1] * (rows - 1) + [tiles - (rows - 1)]:
        starts.append(tile * KV_TILE)
        tile += size
    return starts


def row_base_table(t: int, rows: int = 1):
    """`[t]` INT32: the packed start of the row each token belongs to."""
    import torch

    starts = row_starts(t, rows)
    spans = [end - start for start, end in zip(starts, starts[1:] + [t])]
    pieces = [torch.full((span,), start, dtype=torch.int32) for start, span in zip(starts, spans)]
    return torch.cat(pieces)


def row_owner_table(t: int, rows: int = 1):
    """`[t]` INT32: the block-table and scratch-band owner for each token."""
    import torch

    starts = row_starts(t, rows)
    ends = starts[1:] + [t]
    return torch.cat([
        torch.full((end - start,), owner, dtype=torch.int32)
        for owner, (start, end) in enumerate(zip(starts, ends))
    ])


def build_kernel(heads: int = HQ, kv_heads: int = HKV, *, inline: bool = False):
    GROUP = heads // kv_heads
    Q_WIDTH = heads * D
    KV_WIDTH = kv_heads * D

    @(pl.jit.inline if inline else pl.jit)
    def _qwen3_attn_core(
        q: pl.Tensor[[T_DYN, Q_WIDTH], pl.BF16],
        k: pl.Tensor[[K_DYN, KV_WIDTH], pl.BF16],
        v: pl.Tensor[[K_DYN, KV_WIDTH], pl.BF16],
        mask_bias: pl.Tensor[[ROW_TILE, BIAS_WIDTH], pl.FP32],
        row_base: pl.Tensor[[T_DYN], pl.INT32],
        row_owner: pl.Tensor[[T_DYN], pl.INT32],
        page_bases: pl.Tensor[[ROW_DYN], pl.INT32],
        out: pl.Out[pl.Tensor[[T_DYN, Q_WIDTH], pl.BF16]],
    ):
        """Attend to whole KV tiles within each request, masking only the diagonal tile."""
        q.bind_dynamic(0, T_DYN)
        k.bind_dynamic(0, K_DYN)
        v.bind_dynamic(0, K_DYN)
        row_base.bind_dynamic(0, T_DYN)
        row_owner.bind_dynamic(0, T_DYN)
        page_bases.bind_dynamic(0, ROW_DYN)
        out.bind_dynamic(0, T_DYN)
        t_dim = pl.tensor.dim(q, 0)
        key_stride = pl.tensor.dim(k, 0) // pl.tensor.dim(page_bases, 0)
        tasks = (t_dim // ROW_TILE) * heads
        clusters = pl.min(pl.system.available_cluster_count(), pl.system.available_aiv_count() // AIV_LANES)
        workers = pl.min(tasks, clusters)
        for worker in pl.spmd(workers, name_hint="attn_core", optimizations=[pl.cross_core_slot(slot_num=1)]):
            for task in pl.range(worker, tasks, workers):
                r0 = (task // heads) * ROW_TILE
                hh = task % heads
                qd0 = hh * D
                kd0 = (hh // GROUP) * D
                base = pl.cast(pl.read(row_base, [r0]), pl.INDEX)
                owner = pl.cast(pl.read(row_owner, [r0]), pl.INDEX)
                prefix = pl.cast(pl.read(page_bases, [owner]), pl.INDEX) * KV_PAGE_SIZE
                key_base = owner * key_stride
                position = prefix + r0 - base
                diagonal = position // KV_TILE
                bias_c0 = KV_TILE - ROW_TILE - (position % KV_TILE)
                q_tile = q[r0 : r0 + ROW_TILE, qd0 : qd0 + D]
                for _ in pl.split_aiv(AIV_LANES, mode=pl.SplitMode.NONE):
                    zero_col = pl.row_max(pl.full([LANE_TILE, KV_TILE], dtype=pl.FP32, value=0.0))
                    m_init = pl.add(zero_col, M_SEED)
                    o_init = pl.full([LANE_TILE, D], dtype=pl.FP32, value=0.0)

                for step, (m_run, l_run, o_run) in pl.range(diagonal + 1, init_values=(m_init, zero_col, o_init)):
                    k0 = key_base + step * KV_TILE
                    k_tile = k[k0 : k0 + KV_TILE, kd0 : kd0 + D]
                    qk = pl.matmul(q_tile, k_tile, b_trans=True, out_dtype=pl.FP32)
                    for lane in pl.split_aiv(AIV_LANES, mode=pl.SplitMode.UP_DOWN):
                        scores = pl.aiv_shard(qk)
                        if step == diagonal:
                            row = lane * LANE_TILE
                            bias = mask_bias[row : row + LANE_TILE, bias_c0 : bias_c0 + KV_TILE]
                            scores = pl.add(scores, bias)
                        m_new = pl.maximum(m_run, pl.row_max(scores))
                        rescale = pl.exp(pl.sub(m_run, m_new))
                        probs = pl.exp(pl.row_expand_sub(scores, m_new))
                        l_new = pl.add(pl.mul(l_run, rescale), pl.row_sum(probs))
                        probs_bf = pl.cast(probs, target_type=pl.BF16, mode="rint")
                        p_tile = pl.aic_gather(probs_bf)

                    v_tile = v[k0 : k0 + KV_TILE, kd0 : kd0 + D]
                    pv = pl.matmul(p_tile, v_tile, out_dtype=pl.FP32)
                    for _ in pl.split_aiv(AIV_LANES, mode=pl.SplitMode.UP_DOWN):
                        o_new = pl.add(pl.row_expand_mul(o_run, rescale), pl.aiv_shard(pv))
                    m_end, l_end, o_end = pl.yield_(m_new, l_new, o_new)

                for out_lane in pl.split_aiv(AIV_LANES, mode=pl.SplitMode.NONE):
                    start = r0 + out_lane * LANE_TILE
                    ctx = pl.row_expand_mul(o_end, pl.recip(l_end, high_precision=True))
                    out[start : start + LANE_TILE, qd0 : qd0 + D] = pl.cast(ctx, target_type=pl.BF16, mode="rint")
        return out

    return _qwen3_attn_core

qwen3_attn_core = build_kernel(inline=True)
qwen3_attn_core_test = build_kernel()


# host only: the spread of the scores the input draw produces. q is drawn at
# SCORE_STD / sqrt(D) against unit k, which is what a pre-scaled q looks like.
SCORE_STD = 4.0


def build_tensor_specs(t: int = BENCH_SEQ, rows: int = 1, hq: int = HQ, hkv: int = HKV,
                       d: int = D, row_tile: int = ROW_TILE, kv_tile: int = KV_TILE,
                       prefix_tiles: int = 0, row_prefix_tiles: tuple[int, ...] | None = None):
    import torch
    from golden import TensorSpec

    starts = row_starts(t, rows)
    largest = max(end - start for start, end in zip(starts, starts[1:] + [t]))
    prefixes = row_prefix_tiles if row_prefix_tiles is not None else (prefix_tiles,) * rows
    if len(prefixes) != rows or any(p < 0 for p in prefixes):
        raise ValueError("row_prefix_tiles must contain one nonnegative value per row")
    key_stride = max(prefixes) * kv_tile + largest
    total = rows * key_stride

    def draw(seed, cols, scale):
        def make():
            gen = torch.Generator().manual_seed(seed)
            return (torch.randn(t, cols, generator=gen) * scale).to(torch.bfloat16)
        return make

    return [
        TensorSpec("q", [t, hq * d], torch.bfloat16, init_value=draw(42, hq * d, SCORE_STD * d ** -0.5)),
        TensorSpec("k", [total, hkv * d], torch.bfloat16,
                   init_value=lambda: (torch.randn(total, hkv * d,
                                                   generator=torch.Generator().manual_seed(43))).to(torch.bfloat16)),
        TensorSpec("v", [total, hkv * d], torch.bfloat16,
                   init_value=lambda: (torch.randn(total, hkv * d,
                                                   generator=torch.Generator().manual_seed(44))).to(torch.bfloat16)),
        TensorSpec("mask_bias", [row_tile, 2 * kv_tile - row_tile], torch.float32,
                   init_value=lambda: causal_bias(row_tile, kv_tile)),
        TensorSpec("row_base", [t], torch.int32, init_value=lambda: row_base_table(t, rows)),
        TensorSpec("row_owner", [t], torch.int32,
                   init_value=lambda: row_owner_table(t, rows)),
        TensorSpec("page_bases", [rows], torch.int32,
                   init_value=lambda: torch.tensor(
                       [p * kv_tile // KV_PAGE_SIZE for p in prefixes], dtype=torch.int32)),
        TensorSpec("out", [t, hq * d], torch.bfloat16),
    ]


# acceptance, against the float64 attention of the same bf16 operands. The
# kernel rounds p to BF16 for the second product and the output to BF16; the
# golden rounds only the output.
MAX_REL = 1e-2          # whole tensor, relative Frobenius
MAX_ROW_REL = 2e-2      # worst token row


def compare_out(actual, expected, **_kwargs):
    """Whole-tensor and worst-row relative distance to the float64 golden."""
    dev, ref = actual.double(), expected.double()
    rel = float((dev - ref).norm() / ref.norm())
    row = float(((dev - ref).norm(dim=-1) / ref.norm(dim=-1)).max())
    peak = float((dev - ref).abs().max())
    detail = (f"[stats] out vs golden: rel frob {rel:.3e} (gate {MAX_REL}), worst row {row:.3e} "
              f"(gate {MAX_ROW_REL}), max abs {peak:.3e}")
    ok = rel <= MAX_REL and row <= MAX_ROW_REL
    return ok, "" if ok else detail


def golden_qwen3_attn_core(tensors):
    import torch

    from models.qwen3_8_27b_w8a8 import reference

    q, k, v = tensors["q"], tensors["k"], tensors["v"]
    hkv = k.shape[1] // D
    hq = q.shape[1] // D
    starts = sorted(set(tensors["row_base"].tolist()))
    key_stride = k.shape[0] // tensors["page_bases"].shape[0]
    for r0, r1 in zip(starts, starts[1:] + [q.shape[0]]):
        owner = int(tensors["row_owner"][r0])
        prefix = int(tensors["page_bases"][owner]) * KV_PAGE_SIZE
        first = owner * key_stride
        length = prefix + r1 - r0
        q_full = torch.cat([torch.zeros(prefix, q.shape[1], dtype=q.dtype), q[r0:r1]])
        ref = reference.causal_gqa_attention(q_full, k[first : first + length],
                                             v[first : first + length], hq, hkv, D)
        tensors["out"][r0:r1].copy_(ref[prefix:].to(torch.bfloat16))



if __name__ == "__main__":
    import argparse

    from golden import run

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a2a3", "a5"], default="a2a3")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--seq-len", type=int, default=None,
                        help="one shape instead of DEFAULT_CASES")
    parser.add_argument("--rows", type=int, default=1,
                        help="sequences packed into the buffer, with --seq-len")
    parser.add_argument("--prefix-tiles", type=int, default=0,
                        help="cached 256-token tiles before this chunk, with --seq-len")
    parser.add_argument("--row-prefix-tiles", type=str, default=None,
                        help="comma-separated cached 256-token tiles for each packed row")
    parser.add_argument("--save-data", action="store_true", default=False)
    parser.add_argument("--golden-data", type=str, default=None)
    parser.add_argument("--runtime-dir", type=str, default=None)
    parser.add_argument("--compile-only", action="store_true", default=False)
    args = parser.parse_args()
    cases = [(args.seq_len, args.rows, args.prefix_tiles)] if args.seq_len else [
        (t, rows, 0) for t, rows in DEFAULT_CASES]
    if args.seq_len and args.seq_len % KV_TILE:
        parser.error(f"--seq-len must be a multiple of KV_TILE={KV_TILE}")
    if args.row_prefix_tiles and not args.seq_len:
        parser.error("--row-prefix-tiles requires --seq-len")
    row_prefix_tiles = (None if args.row_prefix_tiles is None else
                        tuple(int(value) for value in args.row_prefix_tiles.split(",")))
    if row_prefix_tiles is not None and (len(row_prefix_tiles) != args.rows or
                                         any(value < 0 for value in row_prefix_tiles)):
        parser.error("--row-prefix-tiles needs one nonnegative value per row")
    if len(cases) > 1 and (args.golden_data or args.runtime_dir):
        parser.error("--golden-data and --runtime-dir carry one shape; name it with --seq-len")
    compile_only = args.compile_only

    for t, rows, prefix_tiles in cases:
        print(f"[case] attn_core T={t} rows={rows} prefix_tiles={prefix_tiles} "
              f"row_prefix_tiles={row_prefix_tiles}", flush=True)
        result = run(
            fn=qwen3_attn_core_test,
            specs=build_tensor_specs(t=t, rows=rows, prefix_tiles=prefix_tiles,
                                     row_prefix_tiles=row_prefix_tiles),
            golden_fn=None if compile_only else golden_qwen3_attn_core,
            compare_fn=None if compile_only else {"out": compare_out},
            golden_data=args.golden_data,
            runtime_dir=args.runtime_dir,
            save_data=args.save_data,
            config=dict(
                backend_type=args.backend_type,
                execution_mode=args.execution_mode,
                device_id=args.device,
            ),
            rtol=1e-2,
            atol=1e-2,
            compile_only=compile_only,
        )
        if not result.passed:
            if result.error:
                print(result.error)
            raise SystemExit(f"FAILED at T={t} rows={rows}")
