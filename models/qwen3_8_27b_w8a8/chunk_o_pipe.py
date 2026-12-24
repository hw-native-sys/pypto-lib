# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Gated DeltaNet chunk output with inclusive causal masking and recurrent state decay."""
import pypto.language as pl
import torch

from models.qwen3_8_27b_w8a8.chunk_cumsum import CHUNK_TILE
from models.qwen3_8_27b_w8a8.config import QWEN3_8_27B
from models.qwen3_8_27b_w8a8.delta_rule_reference import (
    chunk_h_ref, chunk_o_ref, cumsum_ref, kkt_ref, solve_tril_ref, wy_fast_ref,
)
from models.qwen3_8_27b_w8a8.reference import flat_state, frob_ok, make_inputs, to_hT

# Dynamic shape variables.
T_DYN = pl.dynamic("T_DYN")                 # tokens
STATE_DYN = pl.dynamic("GDN_STATE_DYN")     # (T // CHUNK_TILE) * H * D, the snapshot rows

# model config
H = QWEN3_8_27B.linear_num_value_heads      # value heads
HG = QWEN3_8_27B.linear_num_key_heads       # QK heads; H // HG value heads share one
D = QWEN3_8_27B.linear_value_head_dim       # head dimension
GRP = H // HG                               # value heads sharing one key head
KEY_WIDTH = HG * D
VAL_WIDTH = H * D

# tiling
AIV_LANES = 2
ROW_TILE = CHUNK_TILE // AIV_LANES

if CHUNK_TILE % AIV_LANES:
    raise ValueError(f"CHUNK_TILE={CHUNK_TILE} must divide by AIV_LANES={AIV_LANES}")
if H % HG:
    raise ValueError(f"H={H} must be a multiple of HG={HG}")

# validation
DEFAULT_CASES = (128, 256)
BENCH_SEQ = 8192


def build_kernel(heads: int = H, key_heads: int = HG, *, inline: bool = False):
    GRP = heads // key_heads
    KEY_WIDTH = key_heads * D
    VAL_WIDTH = heads * D

    @(pl.jit.inline if inline else pl.jit)
    def _gdn_chunk_o_pipe(
        q: pl.Tensor[[T_DYN, key_heads, D], pl.FP16],
        k: pl.Tensor[[T_DYN, key_heads, D], pl.FP16],
        v: pl.Tensor[[T_DYN, heads, D], pl.FP16],
        state: pl.Tensor[[STATE_DYN, D], pl.FP16],
        g_sum: pl.Tensor[[heads, T_DYN], pl.FP32],
        mask: pl.Tensor[[CHUNK_TILE, CHUNK_TILE], pl.FP32],
        o_out: pl.Out[pl.Tensor[[T_DYN, heads, D], pl.FP16]],
    ):
        """Combine gated intra-chunk attention with exp(g_sum) * (Q @ state) per chunk and value head."""
        q.bind_dynamic(0, T_DYN)
        k.bind_dynamic(0, T_DYN)
        v.bind_dynamic(0, T_DYN)
        state.bind_dynamic(0, STATE_DYN)
        g_sum.bind_dynamic(1, T_DYN)
        o_out.bind_dynamic(0, T_DYN)
        t_dim = pl.tensor.dim(q, 0)
        tasks = (t_dim // CHUNK_TILE) * heads
        clusters = pl.min(pl.system.available_cluster_count(), pl.system.available_aiv_count() // AIV_LANES)
        workers = pl.min(tasks, clusters)
        q_flat = pl.reshape(q, [t_dim, KEY_WIDTH])
        k_flat = pl.reshape(k, [t_dim, KEY_WIDTH])
        v_flat = pl.reshape(v, [t_dim, VAL_WIDTH])
        o_flat = pl.reshape(o_out, [t_dim, VAL_WIDTH])
        for worker in pl.spmd(workers, name_hint="chunk_o_pipe", optimizations=[pl.cross_core_slot(slot_num=1)]):
            for task in pl.range(worker, tasks, workers):
                t0 = (task // heads) * CHUNK_TILE
                hh = task % heads
                dg0 = (hh // GRP) * D
                d0 = hh * D
                qc = q_flat[t0 : t0 + CHUNK_TILE, dg0 : dg0 + D]
                kc = k_flat[t0 : t0 + CHUNK_TILE, dg0 : dg0 + D]
                qk = pl.matmul(qc, kc, b_trans=True, out_dtype=pl.FP32)
                for lane in pl.split_aiv(AIV_LANES, mode=pl.SplitMode.UP_DOWN):
                    r0 = lane * ROW_TILE
                    g_row = g_sum[hh : hh + 1, t0 : t0 + CHUNK_TILE]
                    g_lane = g_sum[hh : hh + 1, t0 + r0 : t0 + r0 + ROW_TILE]
                    zero = pl.full([ROW_TILE, CHUNK_TILE], dtype=pl.FP32, value=0.0)
                    g_col = pl.reshape(g_lane, [ROW_TILE, 1])
                    diff = pl.col_expand_sub(pl.row_expand_add(zero, g_col), g_row)
                    decay = pl.exp(pl.minimum(diff, 0.0))
                    gate = pl.mul(decay, mask[r0 : r0 + ROW_TILE, :])
                    scores = pl.mul(pl.aiv_shard(qk), gate)
                    gated = pl.aic_gather(pl.cast(scores, target_type=pl.FP16, mode="rint"))

                s_row = task * D
                qs = pl.matmul(qc, state[s_row : s_row + D, :], out_dtype=pl.FP32)
                vc = v_flat[t0 : t0 + CHUNK_TILE, d0 : d0 + D]
                intra = pl.matmul(gated, vc, out_dtype=pl.FP32)
                for out_lane in pl.split_aiv(AIV_LANES, mode=pl.SplitMode.UP_DOWN):
                    row = t0 + out_lane * ROW_TILE
                    g_out = g_sum[hh : hh + 1, row : row + ROW_TILE]
                    scale = pl.reshape(pl.exp(g_out), [ROW_TILE, 1])
                    inter = pl.row_expand_mul(pl.aiv_shard(qs), scale)
                    result = pl.add(inter, pl.aiv_shard(intra))
                    o_flat[row : row + ROW_TILE, d0 : d0 + D] = pl.cast(result, target_type=pl.FP16, mode="rint")
        return o_out

    return _gdn_chunk_o_pipe

gdn_chunk_o_pipe = build_kernel(inline=True)
gdn_chunk_o_pipe_test = build_kernel()


_INPUTS: dict = {}


def _inputs(t: int) -> dict:
    """The chain this stage consumes, memoised so the several specs pay for it once."""
    key = t
    if key not in _INPUTS:
        st = make_inputs(t, H, D, HG)
        st["g_sum"] = cumsum_ref(st["g"], CHUNK_TILE)
        a16 = kkt_ref(st["k"], st["beta"], st["g_sum"], CHUNK_TILE).to(torch.float16)
        a_inv16 = solve_tril_ref(a16, CHUNK_TILE).to(torch.float16)
        w, u = wy_fast_ref(st["k"], st["v"], st["beta"], a_inv16, st["g_sum"], CHUNK_TILE)
        w16 = w.to(torch.float16)
        u16 = u.to(torch.float16)
        state, v_new, _ = chunk_h_ref(st["k"], w16, u16, st["g_sum"], CHUNK_TILE)
        st["state"] = state
        st["v_new16"] = v_new.to(torch.float16)
        _INPUTS[key] = st
    return _INPUTS[key]


def build_tensor_specs(t: int = BENCH_SEQ):
    from golden import TensorSpec

    def draw(key, transform=None):
        def make():
            value = _inputs(t)[key]
            return transform(value) if transform is not None else value

        return make

    nc = t // CHUNK_TILE

    def init_mask():
        rows = torch.arange(CHUNK_TILE)[:, None]
        cols = torch.arange(CHUNK_TILE)[None, :]
        return (rows >= cols).float()      # inclusive diagonal

    return [
        TensorSpec("q", [t, HG, D], torch.float16, init_value=draw("q")),
        TensorSpec("k", [t, HG, D], torch.float16, init_value=draw("k")),
        TensorSpec("v", [t, H, D], torch.float16, init_value=draw("v_new16")),
        TensorSpec("state", [nc * H * D, D], torch.float16, init_value=draw("state", flat_state)),
        TensorSpec("g_sum", [H, t], torch.float32, init_value=draw("g_sum", to_hT)),
        TensorSpec("mask", [CHUNK_TILE, CHUNK_TILE], torch.float32, init_value=init_mask),
        TensorSpec("o_out", [t, H, D], torch.float16),
    ]


def golden_gdn_chunk_o_pipe(tensors):
    t, _, d = tensors["q"].shape          # q and k have Hg heads under GQA
    h = tensors["v"].shape[1]             # V, O and the state are per value head
    chunk = tensors["mask"].shape[0]
    state = tensors["state"].reshape(t // chunk, h, d, d)
    o = chunk_o_ref(tensors["q"], tensors["k"], tensors["v"], state, tensors["g_sum"].t(), chunk)
    tensors["o_out"].copy_(o)


if __name__ == "__main__":
    import argparse
    import os

    from golden import run

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a2a3", "a5"], default="a2a3")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--seq-len", type=int, default=None,
                        help="one shape instead of DEFAULT_CASES")
    parser.add_argument("--rounds", type=int, default=0)
    parser.add_argument("--save-data", action="store_true", default=False)
    parser.add_argument("--golden-data", type=str, default=None)
    parser.add_argument("--runtime-dir", type=str, default=None)
    parser.add_argument("--compile-only", action="store_true", default=False)
    args = parser.parse_args()
    cases = [args.seq_len] if args.seq_len else list(DEFAULT_CASES)
    if len(cases) > 1 and (args.golden_data or args.runtime_dir):
        parser.error("--golden-data and --runtime-dir carry one shape; name it with --seq-len")
    if args.seq_len and args.seq_len % CHUNK_TILE:
        parser.error(f"--seq-len must be a multiple of CHUNK_TILE={CHUNK_TILE}")
    compile_only = args.compile_only
    if args.rounds:
        os.environ["PYPTO_BENCH"] = "1"
        os.environ["PYPTO_BENCH_ROUNDS"] = str(args.rounds)
        os.environ["PYPTO_BENCH_WARMUP"] = "5"

    for t in cases:
        print(f"[case] chunk_o_pipe T={t}", flush=True)
        result = run(
            fn=gdn_chunk_o_pipe_test,
            specs=build_tensor_specs(t=t),
            golden_fn=None if compile_only else golden_gdn_chunk_o_pipe,
            golden_data=args.golden_data,
            runtime_dir=args.runtime_dir,
            save_data=args.save_data,
            config=dict(backend_type=args.backend_type, execution_mode=args.execution_mode,
                        device_id=args.device),
            compare_fn={"o_out": frob_ok()},
            compile_only=compile_only,
        )
        if not result.passed:
            if result.error:
                print(result.error)
            raise SystemExit(f"FAILED at T={t}")
