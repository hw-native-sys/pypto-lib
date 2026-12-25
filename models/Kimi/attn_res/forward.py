# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""A5 Kimi AttnRes forward with a reusable history buffer and supplied attention and FFN deltas."""

from __future__ import annotations

import pypto.language as pl

if __package__:
    from .block import block_ring_heap, compare_slots, golden_block, run_attn_res_block, run_block_slots
    from .config import HIDDEN_SIZE as D, HISTORY_CAPACITY, LAST_BLOCK_SLOTS, RMS_NORM_EPS, SLOTS_PER_BLOCK, TOTAL_SLOTS
    from .output import golden_output, output_attn_res
    from .utils import AIV_INCLUDES, KERNEL_DIR
else:
    from block import block_ring_heap, compare_slots, golden_block, run_attn_res_block, run_block_slots
    from config import HIDDEN_SIZE as D, HISTORY_CAPACITY, LAST_BLOCK_SLOTS, RMS_NORM_EPS, SLOTS_PER_BLOCK, TOTAL_SLOTS
    from output import golden_output, output_attn_res
    from utils import AIV_INCLUDES, KERNEL_DIR

T = pl.dynamic("tokens")


@pl.jit.extern(core_type="aiv", aiv_source=KERNEL_DIR / "history.cpp", include_dirs=AIV_INCLUDES)
def _write_entry(entry: pl.Tensor, history: pl.InOut[pl.Tensor], index: pl.Scalar[pl.INT64]) -> None:
    ...


@pl.jit.extern(core_type="aiv", aiv_source=KERNEL_DIR / "end_history.cpp", include_dirs=AIV_INCLUDES)
def _end_history(
    delta: pl.Tensor, partial: pl.Tensor, history: pl.InOut[pl.Tensor], index: pl.Scalar[pl.INT64],
) -> None:
    ...


@pl.jit.inline(auto_scope=False)
def append_history(entry: pl.Tensor, history: pl.Tensor, index: pl.Scalar[pl.INT64]):
    """Widen the BF16 input of block index into history[:, index, :]."""
    rows = entry.shape[0]
    workers = pl.min(rows, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="attn_res_history"):
        _write_entry(entry, history, index)
    return history


@pl.jit
def attn_res_forward(
    embedding: pl.Tensor[[T, D], pl.BF16],
    queries: pl.Tensor[[TOTAL_SLOTS, D], pl.FP32],
    deltas: pl.Tensor[[TOTAL_SLOTS, T, D], pl.BF16],
    gammas: pl.Tensor[[TOTAL_SLOTS, D], pl.BF16],
    output_query: pl.Tensor[[D], pl.FP32],
    output_gamma: pl.Tensor[[D], pl.BF16],
    history: pl.InOut[pl.Tensor[[T, HISTORY_CAPACITY, D], pl.FP32]],
    y: pl.Out[pl.Tensor[[TOTAL_SLOTS, T, D], pl.BF16]],
    carry: pl.Out[pl.Tensor[[T, D], pl.BF16]],
    mixture: pl.Out[pl.Tensor[[T, D], pl.BF16]],
    output: pl.Out[pl.Tensor[[T, D], pl.BF16]],
    score_eps: pl.Scalar[pl.FP32],
    norm_eps: pl.Scalar[pl.FP32],
):
    """Rebuild history from the embedding and seven exits, then merge the eighth exit once."""
    rows = embedding.shape[0]
    pl.system.set_outer_calendar_hash(rows)
    workers = pl.min(rows, pl.system.available_aiv_count())
    append_history(embedding, history, 0)
    # The first seven blocks have the same number of slots and feed the next history entry.
    for block in pl.range(HISTORY_CAPACITY - 1):
        start = block * SLOTS_PER_BLOCK
        prefix = block + 1
        block_queries = queries[start:start + SLOTS_PER_BLOCK, :]
        block_deltas = deltas[start:start + SLOTS_PER_BLOCK, :, :]
        block_gammas = gammas[start:start + SLOTS_PER_BLOCK, :]
        block_y = y[start:start + SLOTS_PER_BLOCK, :, :]
        partial = pl.create_tensor([rows, D], dtype=pl.FP32)
        run_block_slots(
            history, block_queries, block_deltas, block_gammas,
            partial, block_y, prefix, score_eps, norm_eps,
        )
        # Only the next block needs this exit. Round and insert it without a GM carry.
        last = pl.reshape(block_deltas[SLOTS_PER_BLOCK - 1:SLOTS_PER_BLOCK, :, :], [rows, D])
        with pl.spmd(workers, name_hint="attn_res_end_history"):
            _end_history(last, partial, history, prefix)

    # The last 18 slots produce the separate ninth candidate.
    tail_queries = queries[TOTAL_SLOTS - LAST_BLOCK_SLOTS:, :]
    tail_deltas = deltas[TOTAL_SLOTS - LAST_BLOCK_SLOTS:, :, :]
    tail_gammas = gammas[TOTAL_SLOTS - LAST_BLOCK_SLOTS:, :]
    tail_y = y[TOTAL_SLOTS - LAST_BLOCK_SLOTS:, :, :]
    tail_partial = pl.create_tensor([rows, D], dtype=pl.FP32)
    run_attn_res_block(
        history, tail_queries, tail_deltas, tail_gammas,
        tail_partial, tail_y, carry, HISTORY_CAPACITY, score_eps, norm_eps,
    )
    output_attn_res(history, carry, output_query, output_gamma, mixture, output, HISTORY_CAPACITY, score_eps, norm_eps)
    return history, y, carry, mixture, output


def golden_forward(values):
    """Run the eight blocks using a new logical history prefix for this forward."""
    import torch

    history = values["history"]
    entry = values["embedding"]
    partial = torch.empty_like(entry, dtype=torch.float32)
    for index, start in enumerate(range(0, TOTAL_SLOTS, SLOTS_PER_BLOCK)):
        history[:, index].copy_(entry)
        span = slice(start, min(start + SLOTS_PER_BLOCK, TOTAL_SLOTS))
        step = dict(
            history=history, queries=values["queries"][span], deltas=values["deltas"][span],
            gammas=values["gammas"][span], partial=partial, y=values["y"][span], carry=values["carry"],
            valid_blocks=index + 1, score_eps=values["score_eps"], norm_eps=values["norm_eps"],
        )
        golden_block(step)
        entry = values["carry"]
    final = dict(values, query=values["output_query"], gamma=values["output_gamma"], valid_blocks=HISTORY_CAPACITY)
    golden_output(final)


def build_specs(tokens, *, seed=83, score_eps=RMS_NORM_EPS, norm_eps=RMS_NORM_EPS, poison_history=False):
    """Generate 93 pairs of sublayer weights and outputs with unrelated prior history."""
    import torch
    from golden import ScalarSpec, TensorSpec

    if tokens < 1:
        raise ValueError("Expected a positive token count.")

    def sample(offset, *shape):
        return torch.randn(*shape, generator=torch.Generator().manual_seed(seed + offset))

    def queries():
        return sample(1, TOTAL_SLOTS, D) / D**0.5

    def deltas():
        return sample(2, TOTAL_SLOTS, tokens, D)

    def gammas():
        return 1 + 0.1 * sample(3, TOTAL_SLOTS, D)

    def stale_history():
        if poison_history:
            return torch.full((tokens, HISTORY_CAPACITY, D), torch.nan)
        return 16 * sample(6, tokens, HISTORY_CAPACITY, D)

    return [
        TensorSpec("embedding", [tokens, D], torch.bfloat16, init_value=lambda: sample(0, tokens, D)),
        TensorSpec("queries", [TOTAL_SLOTS, D], torch.float32, init_value=queries),
        TensorSpec("deltas", [TOTAL_SLOTS, tokens, D], torch.bfloat16, init_value=deltas),
        TensorSpec("gammas", [TOTAL_SLOTS, D], torch.bfloat16, init_value=gammas),
        TensorSpec("output_query", [D], torch.float32, init_value=lambda: sample(4, D) / D**0.5),
        TensorSpec("output_gamma", [D], torch.bfloat16, init_value=lambda: 1 + 0.1 * sample(5, D)),
        TensorSpec("history", [tokens, HISTORY_CAPACITY, D], torch.float32, init_value=stale_history),
        TensorSpec("y", [TOTAL_SLOTS, tokens, D], torch.bfloat16),
        TensorSpec("carry", [tokens, D], torch.bfloat16),
        TensorSpec("mixture", [tokens, D], torch.bfloat16),
        TensorSpec("output", [tokens, D], torch.bfloat16),
        ScalarSpec("score_eps", torch.float32, score_eps),
        ScalarSpec("norm_eps", torch.float32, norm_eps),
    ]


if __name__ == "__main__":
    import argparse

    from golden import ratio_allclose, run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-p", "--platform", choices=["a5"], default="a5")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--score-eps", type=float, default=RMS_NORM_EPS)
    parser.add_argument("--norm-eps", type=float, default=RMS_NORM_EPS)
    parser.add_argument("--poison-history", action="store_true", help="Fill prior history with NaNs before the forward")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--save-data", action="store_true")
    parser.add_argument("--golden-data")
    parser.add_argument("--runtime-dir")
    args = parser.parse_args()
    compare = ratio_allclose(atol=0, rtol=1e-3, max_error_ratio=0.001)
    heap = block_ring_heap(args.tokens, SLOTS_PER_BLOCK, include_partial=True)
    result = run(
        fn=attn_res_forward,
        specs=build_specs(
            args.tokens, score_eps=args.score_eps, norm_eps=args.norm_eps, poison_history=args.poison_history,
        ),
        golden_fn=golden_forward,
        config=dict(backend_type=args.platform, device_id=args.device, execution_mode=False, ring_heap=heap),
        rtol=0, atol=0, compare_fn={"y": compare_slots, "mixture": compare, "output": compare},
        compile_only=args.compile_only, save_data=args.save_data, golden_data=args.golden_data,
        runtime_dir=args.runtime_dir, a5_default_runtime="host_build_graph",
    )
    if not result.passed:
        raise SystemExit(result.error or "AttnRes forward validation failed")
