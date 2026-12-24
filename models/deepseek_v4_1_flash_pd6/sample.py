# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""Greedy, stochastic, and rejection sampling for DeepSeek-V4.1 logits."""

import os
from pathlib import Path

import pypto.language as pl
from pypto.runtime import pto_isa_include_dir

from models.deepseek_v4_1_flash.sample import (
    COMPACT_LOOKUP_THREADS,
    COMPACT_POOL_ROWS,
    COMPACT_POOL_SLOTS as COMPACT_POOL_SLOTS,
    COMPACT_ROWS,
    COMPACT_TOPK,
    SAMPLING_EPS,
    _parse_int_argv,
    fused_sampling_aiv,
    lookup_aiv,
    prepare_read_rows,
    sample_remap,
    validate_sample as validate_sample,
    validate_seeded_sample as validate_seeded_sample,
    golden_rejection_sample as golden_rejection_sample,
)
from config import DECODE_BATCH, DECODE_MAX_TOKENS, DECODE_SEQ, DSPARK_QUERY_WIDTH
from config import FLASH as M


# model config
VOCAB = M.vocab_size
SAMPLED_IDS_PAD = 8

# Standalone validation shape.
if __name__ == "__main__":
    SAMPLE_ROWS = _parse_int_argv("--rows", DECODE_MAX_TOKENS)
    if SAMPLE_ROWS <= 0:
        raise SystemExit(f"--rows must be positive, got {SAMPLE_ROWS}")
else:
    SAMPLE_ROWS = DECODE_MAX_TOKENS

SAMPLING_KERNEL_DIR = Path(__file__).parent / "kernels"
SAMPLING_CANN = Path(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest"))
SAMPLING_ASC = SAMPLING_CANN / "asc/include"
SAMPLING_CANN_INCLUDES = (
    SAMPLING_ASC, SAMPLING_ASC.parent, SAMPLING_ASC / "basic_api",
    SAMPLING_ASC / "interface", SAMPLING_CANN / "include",
)
SAMPLING_INCLUDES = (SAMPLING_KERNEL_DIR, pto_isa_include_dir(),
                     *(path for path in SAMPLING_CANN_INCLUDES if path.is_dir()))


@pl.jit.extern(
    source=SAMPLING_KERNEL_DIR / 'sample_topk.cpp', core_type='aiv',
    include_dirs=SAMPLING_INCLUDES,
)
def sample_topk(
    logits: pl.Tensor,
    values: pl.Out[pl.Tensor],
    ids: pl.Out[pl.Tensor],
):
    return values, ids


@pl.jit.inline(auto_scope=False)
def sample(
    logits: pl.Tensor,
    temperatures: pl.Tensor,
    top_ks: pl.Tensor,
    top_ps: pl.Tensor,
    seeds: pl.Tensor,
    positions: pl.Tensor,
    sampled_ids: pl.Tensor,
):
    """Sample fresh tokens using the shared compact sampling kernels."""
    rows = pl.tensor.dim(logits, 0)
    values = pl.create_tensor([rows, COMPACT_TOPK], dtype=pl.FP32)
    indices = pl.create_tensor([rows, COMPACT_TOPK], dtype=pl.INT32)
    workers = pl.min(rows, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="sample_topk"):
        values, indices = sample_topk(logits, values, indices)
    p_cdf = pl.create_tensor([rows, COMPACT_TOPK], dtype=pl.INT32)
    q_cdf = pl.create_tensor([1, COMPACT_TOPK], dtype=pl.INT32)
    logprobs = pl.create_tensor([rows, COMPACT_TOPK], dtype=pl.FP32)
    selected = pl.create_tensor([rows], dtype=pl.INT32)
    accepted = pl.create_tensor([1], dtype=pl.INT8)
    no_verify = pl.create_tensor([1], dtype=pl.INT8)
    selected_draft_lp = pl.create_tensor([1], dtype=pl.FP32)
    with pl.spmd(workers, name_hint="fused_sampling"):
        p_cdf, q_cdf, logprobs, selected, accepted, selected_draft_lp = fused_sampling_aiv(
            values, temperatures, top_ps, top_ks, values, positions, positions, positions,
            seeds, positions, no_verify, p_cdf, q_cdf, logprobs, selected, accepted, selected_draft_lp, False, 1,
        )
    lookup_tiles = (rows + COMPACT_LOOKUP_THREADS - 1) // COMPACT_LOOKUP_THREADS
    with pl.spmd(pl.min(lookup_tiles, workers), name_hint="sample_lookup"):
        sampled_ids = lookup_aiv(indices, selected, sampled_ids, True)
    return sampled_ids


@pl.jit.inline(auto_scope=False)
def dspark_rejection_sample(
    logits: pl.Tensor[[COMPACT_ROWS, VOCAB], pl.FP32],
    proposals: pl.Tensor,
    active_widths: pl.Tensor[[DECODE_BATCH], pl.INT32],
    temperatures: pl.Tensor[[DECODE_BATCH], pl.FP32],
    top_ps: pl.Tensor[[DECODE_BATCH], pl.FP32],
    seeds: pl.Tensor[[DECODE_BATCH], pl.INT64],
    positions: pl.Tensor[[COMPACT_ROWS], pl.INT32],
    token_pool: pl.Tensor[[COMPACT_POOL_ROWS], pl.INT32],
    index_pool: pl.Tensor[[COMPACT_POOL_ROWS, COMPACT_TOPK], pl.INT32],
    prob_pool: pl.Tensor[[COMPACT_POOL_ROWS, COMPACT_TOPK], pl.FP32],
    sampled_ids: pl.Out[pl.Tensor[[COMPACT_ROWS, SAMPLED_IDS_PAD], pl.INT32]],
    submitted_rows: pl.Scalar[pl.INDEX],
):
    """Produce raw target decisions; decode_accept owns prefix and cache commit."""
    read_rows = pl.create_tensor([COMPACT_ROWS], dtype=pl.INT32)
    is_verify = pl.create_tensor([COMPACT_ROWS], dtype=pl.INT8)
    row_to_req = pl.create_tensor([COMPACT_ROWS], dtype=pl.INT32)
    prepare_read_rows(proposals, active_widths, read_rows, is_verify, row_to_req)
    candidate = pl.create_tensor([COMPACT_ROWS], dtype=pl.INT32)
    accepted = pl.create_tensor([COMPACT_ROWS], dtype=pl.INT8)
    logprobs = pl.create_tensor([COMPACT_ROWS, COMPACT_TOPK], dtype=pl.FP32)
    selected = pl.create_tensor([COMPACT_ROWS], dtype=pl.INT32)
    selected_draft_lp = pl.create_tensor([COMPACT_ROWS], dtype=pl.FP32)
    topk_values = pl.create_tensor([COMPACT_ROWS, COMPACT_TOPK], dtype=pl.FP32)
    target_ids = pl.create_tensor([COMPACT_ROWS, COMPACT_TOPK], dtype=pl.INT32)
    aligned = pl.create_tensor([COMPACT_ROWS, COMPACT_TOPK], dtype=pl.FP32)
    local = pl.create_tensor([COMPACT_ROWS], dtype=pl.INT32)
    identity = pl.create_tensor([COMPACT_ROWS], dtype=pl.INT32)
    outside = pl.create_tensor([COMPACT_ROWS], dtype=pl.INT32)
    # The external kernel iterates over the row extent of its first output.
    # Restrict that extent as well as the worker count to the local prefix.
    if submitted_rows > 0:
        with pl.spmd(pl.min(submitted_rows, pl.system.available_aiv_count()), name_hint="sample_topk"):
            sample_topk(logits[:submitted_rows, :], topk_values[:submitted_rows, :], target_ids[:submitted_rows, :])
    # Remap and rejection sampling still consume fixed-size compact buffers.
    if submitted_rows < COMPACT_ROWS:
        tail_rows = COMPACT_ROWS - submitted_rows
        with pl.spmd(pl.min(tail_rows, pl.system.available_aiv_count()), name_hint="clear_inactive_topk"):
            first = submitted_rows + pl.tile.get_block_idx()
            for row in pl.range(first, COMPACT_ROWS, pl.tile.get_block_num()):
                no_value = pl.tile.full([1, COMPACT_TOPK], pl.FP32, 0.0)
                no_id = pl.tile.full([1, COMPACT_TOPK], pl.INT32, 0)
                topk_values = pl.store(no_value, [row, 0], topk_values)
                target_ids = pl.store(no_id, [row, 0], target_ids)
    workers = pl.min(COMPACT_ROWS, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="sample_remap"):
        aligned, local, identity, outside = sample_remap(index_pool, prob_pool, token_pool, read_rows,
                                                        target_ids, aligned, local, identity, outside)
    p_cdf = pl.create_tensor([COMPACT_ROWS, COMPACT_TOPK], dtype=pl.INT32)
    q_cdf = pl.create_tensor([COMPACT_ROWS, COMPACT_TOPK], dtype=pl.INT32)
    with pl.spmd(workers, name_hint="fused_sampling"):
        p_cdf, q_cdf, logprobs, selected, accepted, selected_draft_lp = fused_sampling_aiv(
            topk_values, temperatures, top_ps, local, aligned, identity, local, outside,
            seeds, positions, is_verify, p_cdf, q_cdf, logprobs, selected, accepted, selected_draft_lp, True, DECODE_SEQ,
        )
    lookup_tiles = (COMPACT_ROWS + COMPACT_LOOKUP_THREADS - 1) // COMPACT_LOOKUP_THREADS
    with pl.spmd(pl.min(lookup_tiles, workers), name_hint="sample_lookup"):
        candidate = lookup_aiv(target_ids, selected, candidate, False)
    with pl.spmd(workers, name_hint="compact_pack_decisions"):
        worker = pl.tile.get_block_idx()
        for row in pl.range(worker, COMPACT_ROWS, pl.tile.get_block_num()):
            out = pl.tile.full([1, SAMPLED_IDS_PAD], pl.INT32, 0)
            request = pl.read(row_to_req, [row])
            if request >= 0:
                pl.tile.write(out, [0, 0], pl.read(candidate, [row]))
                if pl.read(is_verify, [row]) != 0:
                    decision = pl.cast(-1, pl.INT32)
                    if pl.read(accepted, [row]) != 0:
                        decision = pl.cast(1, pl.INT32)
                    pl.tile.write(out, [0, 1], decision)
            pl.store(out, [row, 0], sampled_ids)
    return sampled_ids


@pl.jit.inline(auto_scope=False)
def pad_logits(
    logits: pl.Tensor,
    start_row: pl.Scalar[pl.INDEX],
    end_row: pl.Scalar[pl.INDEX],
    *,
    ordered: pl.constexpr = True,
):
    """Initialize padded rows [start_row, end_row) of an FP32 logit buffer."""
    workers = pl.min(64, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="compact_pad_logits"):
        worker = pl.tile.get_block_idx()
        # Touch an untouched live tile via MTE2/MTE3 so the graph builder
        # orders overlapping padding writes after the upstream LM head gather.
        if ordered and worker == 0 and start_row > 0:
            anchor = pl.load(logits, [0, 0], [1, 16])
            logits = pl.store(anchor, [0, 0], logits)
        row_count = pl.max(0, end_row - start_row)
        tiles_per_row = (VOCAB + 4095) // 4096
        total_tiles = row_count * tiles_per_row
        zeros = pl.tile.full([1, 4096], pl.FP32, 0.0)
        for work in pl.range(worker, total_tiles, workers):
            row = start_row + work // tiles_per_row
            col = (work % tiles_per_row) * 4096
            count = pl.min(4096, VOCAB - col)
            logits = pl.store(pl.set_validshape(zeros, 1, count), [row, col], logits)
        pl.system.barrier(pipe=pl.PipeType.ALL)
    return logits


def build_tensor_specs(temperature=None, top_k=None, top_p=None, *, dspark_fixture=False):
    import torch

    from golden import TensorSpec

    rng_fixture = (
        SAMPLE_ROWS >= 16 and not dspark_fixture
        and temperature is None and top_k is None and top_p is None
    )

    def init_logits():
        generator = torch.Generator().manual_seed(20260821)
        logits = torch.randn(SAMPLE_ROWS, VOCAB, generator=generator, dtype=torch.float32)
        logits[0, 7] = 20.0
        if SAMPLE_ROWS > 2:
            logits[2].zero_()
        if SAMPLE_ROWS > 3:
            logits[3].fill_(-1.0)
            logits[3, [17, 60000, VOCAB - 1]] = 1.0
        if SAMPLE_ROWS > 4:
            logits[4, 42] = 20.0
        if SAMPLE_ROWS > 5:
            logits[5, 0:1200] = 10.0
        if SAMPLE_ROWS > 6:
            logits[6] = torch.linspace(-1e-10, 1e-10, VOCAB)
            logits[6, 0] = 1.0
        if rng_fixture:
            logits[8:16].fill_(-100.0)
            logits[8:16, 17] = 0.0
            logits[8:16, 60000] = 1.0986122886681098
        return logits

    def repeat_rows(values, dtype):
        repeats = (SAMPLE_ROWS + len(values) - 1) // len(values)
        return torch.tensor(values, dtype=dtype).repeat(repeats)[:SAMPLE_ROWS]

    temperatures = temperature
    top_ks = top_k
    top_ps = top_p
    seeds = repeat_rows([1, 7, 19, 1234, 42, 99, 2026, 65537], torch.int64)
    positions = repeat_rows([0, 1, 17, 1024, 4, 55, 4096, 32767], torch.int32)
    if temperatures is None:
        temperatures = repeat_rows([0.0, 0.3, 0.7, 1.0, 0.0, 0.5, 1.3, 2.0], torch.float32)
    if top_ks is None:
        top_ks = repeat_rows([VOCAB, 1, 8, 32, 128, 1000, 4096, VOCAB], torch.int32)
    if top_ps is None:
        top_ps = repeat_rows([1.0, 0.9, 0.95, 0.5, 1.0, 0.99, 0.8, 0.999], torch.float32)
    if dspark_fixture:
        batch = SAMPLE_ROWS // DECODE_SEQ
        seeds = torch.arange(batch, dtype=torch.int64).repeat_interleave(DECODE_SEQ)
        temperatures = torch.where(seeds % 2 == 0, 0.7, 0.0)
        positions = torch.arange(DECODE_SEQ, dtype=torch.int32).repeat(batch)
        top_ks = -1
        top_ps = 1.0

    temperatures = torch.as_tensor(temperatures, dtype=torch.float32).expand(SAMPLE_ROWS).clone()
    top_ks = torch.as_tensor(top_ks, dtype=torch.int32).expand(SAMPLE_ROWS).clone()
    top_ps = torch.as_tensor(top_ps, dtype=torch.float32).expand(SAMPLE_ROWS).clone()
    if rng_fixture:
        # Keep the candidate order constant while varying the seed,
        # position, and probability of the two nonzero fixed-point masses.
        seeds[8:16] = torch.tensor([2, 3, 1, 2, 1, 9, 2, 5], dtype=torch.int64)
        temperatures[8:16] = torch.tensor([2.0, 1.0, 2.0, 1.0, 2.0, 0.5, 1.0, 2.0])
        top_ks[8:16] = -1
        top_ps[8:16] = 1.0
    low_temperature = temperatures < SAMPLING_EPS
    temperatures[low_temperature] = SAMPLING_EPS
    top_ks[low_temperature] = -1
    top_ps[low_temperature] = 1.0

    return [
        TensorSpec("logits", [SAMPLE_ROWS, VOCAB], torch.float32, init_value=init_logits),
        TensorSpec("temperatures", [SAMPLE_ROWS], torch.float32, init_value=temperatures),
        TensorSpec("top_ks", [SAMPLE_ROWS], torch.int32, init_value=top_ks),
        TensorSpec("top_ps", [SAMPLE_ROWS], torch.float32, init_value=top_ps),
        TensorSpec("seeds", [SAMPLE_ROWS], torch.int64, init_value=seeds),
        TensorSpec("positions", [SAMPLE_ROWS], torch.int32, init_value=positions),
        TensorSpec("sampled_ids", [SAMPLE_ROWS, SAMPLED_IDS_PAD], torch.int32),
    ]


@pl.jit(auto_scope=False)
def sample_test(
    logits: pl.Tensor[[SAMPLE_ROWS, VOCAB], pl.FP32],
    temperatures: pl.Tensor[[SAMPLE_ROWS], pl.FP32],
    top_ks: pl.Tensor[[SAMPLE_ROWS], pl.INT32],
    top_ps: pl.Tensor[[SAMPLE_ROWS], pl.FP32],
    seeds: pl.Tensor[[SAMPLE_ROWS], pl.INT64],
    positions: pl.Tensor[[SAMPLE_ROWS], pl.INT32],
    sampled_ids: pl.Out[pl.Tensor[[SAMPLE_ROWS, SAMPLED_IDS_PAD], pl.INT32]],
):
    return sample(logits, temperatures, top_ks, top_ps, seeds, positions, sampled_ids)


@pl.jit(auto_scope=False)
def rejection_sample_test(
    logits: pl.Tensor[[COMPACT_ROWS, VOCAB], pl.FP32],
    proposals: pl.Tensor[[COMPACT_ROWS, SAMPLED_IDS_PAD], pl.INT32],
    active_widths: pl.Tensor[[DECODE_BATCH], pl.INT32],
    temperatures: pl.Tensor[[DECODE_BATCH], pl.FP32],
    top_ps: pl.Tensor[[DECODE_BATCH], pl.FP32],
    seeds: pl.Tensor[[DECODE_BATCH], pl.INT64],
    positions: pl.Tensor[[COMPACT_ROWS], pl.INT32],
    token_pool: pl.Tensor[[COMPACT_POOL_ROWS], pl.INT32],
    index_pool: pl.Tensor[[COMPACT_POOL_ROWS, COMPACT_TOPK], pl.INT32],
    prob_pool: pl.Tensor[[COMPACT_POOL_ROWS, COMPACT_TOPK], pl.FP32],
    sampled_ids: pl.Out[pl.Tensor[[COMPACT_ROWS, SAMPLED_IDS_PAD], pl.INT32]],
    submitted_rows: pl.Scalar[pl.INT32],
):
    return dspark_rejection_sample(logits, proposals, active_widths, temperatures, top_ps, seeds,
                                   positions, token_pool, index_pool, prob_pool, sampled_ids, pl.cast(submitted_rows, pl.INDEX))


def build_rejection_specs(submitted_requests=DECODE_BATCH):
    """Cover accepted, corrected, bonus and inactive rows with deterministic candidate distributions."""
    import torch
    from golden import ScalarSpec, TensorSpec

    rows = COMPACT_ROWS
    logits = torch.full((rows, VOCAB), -40.0)
    winners = torch.arange(rows) + 10000
    logits[torch.arange(rows), winners] = 10.0
    proposals = torch.full((rows, SAMPLED_IDS_PAD), -1, dtype=torch.int32)
    widths = torch.arange(DECODE_BATCH, dtype=torch.int32) % (DECODE_SEQ + 1)
    widths[submitted_requests:] = 0
    # Keep the last submitted row observable even when the allocation needs multiple waves.
    if submitted_requests:
        widths[submitted_requests - 1] = DECODE_SEQ
    token_pool = torch.full((COMPACT_POOL_ROWS,), VOCAB - 1, dtype=torch.int32)
    index_pool = torch.arange(COMPACT_TOPK, dtype=torch.int32).repeat(COMPACT_POOL_ROWS, 1)
    index_pool[:, 0] = VOCAB - 1
    prob_pool = torch.full((COMPACT_POOL_ROWS, COMPACT_TOPK), -torch.inf)
    prob_pool[:, 0] = 0
    for req in range(DECODE_BATCH):
        slot = DECODE_BATCH - 1 - req
        for step in range(max(int(widths[req]) - 1, 0)):
            row = req * DECODE_SEQ + step
            physical = (slot + 1) * DSPARK_QUERY_WIDTH + step
            draft = int(winners[row]) + (row % 2) * 1000
            proposals[row, :3] = torch.tensor([draft, slot, physical], dtype=torch.int32)
            token_pool[physical] = draft
            index_pool[physical, 0] = draft
    return [
        TensorSpec("logits", [rows, VOCAB], torch.float32, logits),
        TensorSpec("proposals", list(proposals.shape), torch.int32, proposals),
        TensorSpec("active_widths", [DECODE_BATCH], torch.int32, widths),
        TensorSpec("temperatures", [DECODE_BATCH], torch.float32, 0.7),
        TensorSpec("top_ps", [DECODE_BATCH], torch.float32, 0.95),
        TensorSpec("seeds", [DECODE_BATCH], torch.int64, 71),
        TensorSpec("positions", [rows], torch.int32, torch.arange(rows, dtype=torch.int32)),
        TensorSpec("token_pool", [COMPACT_POOL_ROWS], torch.int32, token_pool),
        TensorSpec("index_pool", list(index_pool.shape), torch.int32, index_pool),
        TensorSpec("prob_pool", list(prob_pool.shape), torch.float32, prob_pool),
        TensorSpec("sampled_ids", [rows, SAMPLED_IDS_PAD], torch.int32),
        ScalarSpec("submitted_rows", torch.int32, submitted_requests * DECODE_SEQ, compile_runtime=True),
    ]


if __name__ == "__main__":
    import argparse
    import math

    from golden import run

    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--platform", choices=("a5",), default="a5")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--rows", type=int, default=SAMPLE_ROWS)
    parser.add_argument("--compile-only", action="store_true", default=False)
    parser.add_argument("--runtime-dir", type=str, default=None)
    parser.add_argument("--enable-chip-swimlane", nargs="?", const=1, type=int, choices=(1, 2, 3, 4), default=0)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--dspark-fixture", action="store_true", help="Use the DSpark decode smoke sampling parameters")
    parser.add_argument("--submitted-requests", type=int, choices=range(DECODE_BATCH + 1))
    parser.add_argument("--rejection", action="store_true", help="Validate DSpark rejection sampling")
    parser.add_argument("--save-data", action="store_true", default=False)
    parser.add_argument("--golden-data", type=str, default=None)
    args = parser.parse_args()

    if args.submitted_requests is not None and not args.rejection:
        parser.error("--submitted-requests requires --rejection")
    if args.rows != SAMPLE_ROWS:
        parser.error(f"--rows has conflicting values; the entry compiled {SAMPLE_ROWS} rows")
    overrides = (args.temperature, args.top_k, args.top_p)
    if args.dspark_fixture and (SAMPLE_ROWS % DECODE_SEQ != 0 or any(value is not None for value in overrides)):
        parser.error("--dspark-fixture requires complete decode requests and default sampling parameters")
    if args.temperature is not None and not math.isfinite(args.temperature):
        parser.error(f"--temperature must be finite, got {args.temperature}")
    if args.temperature is not None and args.temperature < 0.0:
        parser.error(f"--temperature must be non-negative, got {args.temperature}")
    if args.top_p is not None and not 0.0 < args.top_p <= 1.0:
        parser.error(f"--top-p must be in (0, 1], got {args.top_p}; 1.0 disables nucleus filtering")
    cases = []
    if not args.rejection:
        specs = build_tensor_specs(args.temperature, args.top_k, args.top_p, dspark_fixture=args.dspark_fixture)
        cases.append((sample_test, specs, None))
    elif args.dspark_fixture or any(value is not None for value in overrides):
        parser.error("--rejection uses its own sampling fixture")

    uses_custom_inputs = args.dspark_fixture or any(value is not None for value in overrides)
    uses_artifact = args.runtime_dir or args.golden_data or args.save_data
    if args.rejection or not (uses_custom_inputs or uses_artifact):
        count = DECODE_BATCH if args.submitted_requests is None else args.submitted_requests
        cases.append((rejection_sample_test, build_rejection_specs(count), golden_rejection_sample))

    for fn, specs, golden_fn in cases:
        result = run(
            a5_default_runtime="host_build_graph",
            fn=fn,
            specs=specs,
            golden_fn=golden_fn,
            golden_data=args.golden_data,
            save_data=args.save_data,
            compile_only=args.compile_only,
            runtime_dir=args.runtime_dir,
            config=dict(
                backend_type=args.platform,
                execution_mode=False,
                device_id=args.device,
                enable_chip_swimlane=args.enable_chip_swimlane,
            ),
            rtol=0,
            atol=0,
            return_tensors=fn is sample_test,
        )
        if not result.passed:
            if result.error:
                print(result.error)
            raise SystemExit(1)
        if fn is sample_test and not args.compile_only:
            validate_sample(result.tensors)
            if SAMPLE_ROWS >= 16 and not uses_custom_inputs and args.golden_data is None:
                validate_seeded_sample(result.tensors)
