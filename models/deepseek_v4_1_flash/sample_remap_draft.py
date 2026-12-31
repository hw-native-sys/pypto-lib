# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""Remap a compact draft distribution into the target TopK space."""

import argparse
from pathlib import Path

import pypto.language as pl
import torch

from golden import TensorSpec, run

ROWS = 256
CANDIDATES = 1024

WORKERS = 64
LANES = 64
VOCAB_CHUNK = 43136
NEG_INF = float('-inf')
INT32_MAX = 2147483647


@pl.jit.aiv
def remap_aiv(
    draft_ids: pl.Tensor[[ROWS, CANDIDATES], pl.INT32],
    draft_lp: pl.Tensor[[ROWS, CANDIDATES], pl.FP32],
    draft_tokens: pl.Tensor[[ROWS], pl.INT32],
    target_ids: pl.Tensor[[ROWS, CANDIDATES], pl.INT32],
    read_rows: pl.Tensor[[ROWS], pl.INT32],
    local_out: pl.InOut[pl.Tensor[[ROWS], pl.INT32]],
    identity_out: pl.InOut[pl.Tensor[[ROWS], pl.INT32]],
    outside_out: pl.InOut[pl.Tensor[[ROWS], pl.INT32]],
    aligned_out: pl.Out[pl.Tensor[[ROWS, CANDIDATES], pl.FP32]],
):
    block = pl.tile.get_block_idx()
    pool: pl.Tile[[VOCAB_CHUNK], pl.FP32, pl.MemRef('pool'), pl.Mem.Vec] = pl.tile.create(
        [VOCAB_CHUNK], pl.FP32, pl.Mem.Vec
    )
    local_ub = pl.tile.full([8], pl.INT32, 0)
    outside_ub = pl.tile.full([8], pl.UINT32, 0)
    for wave in pl.unroll(ROWS // WORKERS):
        row = wave * WORKERS + block
        target = pl.tile.load(target_ids, [row, 0], [1, CANDIDATES], target_memory=pl.Mem.Vec)
        source = pl.tensor.read(read_rows, [row])
        source = pl.cast(source, pl.INDEX)
        draft = pl.tile.load(draft_ids, [source, 0], [1, CANDIDATES], target_memory=pl.Mem.Vec)
        lp = pl.tile.load(draft_lp, [source, 0], [1, CANDIDATES], target_memory=pl.Mem.Vec)
        token = pl.tensor.read(draft_tokens, [source])
        aligned: pl.Tile[[1, CANDIDATES], pl.FP32, pl.MemRef('aligned', slots=2)[wave % 2], pl.Mem.Vec] = (
            pl.tile.create([1, CANDIDATES], pl.FP32, pl.Mem.Vec)
        )

        target = pl.reshape(target, [CANDIDATES])
        draft = pl.reshape(draft, [CANDIDATES])
        lp = pl.reshape(lp, [CANDIDATES])
        aligned = pl.reshape(aligned, [CANDIDATES])

        with pl.reg_scope():
            local_mask = pl.reg.full_mask(lanes=LANES)
            missing = pl.reg.broadcast(INT32_MAX, lanes=LANES, dtype=pl.INT32)
            best = missing
            for local_v in pl.hardware_loop(CANDIDATES // LANES):
                local_off = local_v * LANES
                local_query = pl.reg.load(target, local_off, lanes=LANES)
                local_match = pl.reg.compares(local_query, token, local_mask, predicate='eq')
                local_position = pl.reg.index_gen(pl.cast(local_off, pl.INT32), lanes=LANES, dtype=pl.INT32)
                local_candidate = pl.reg.select(local_match, local_position, missing)
                best = pl.reg.minimum(best, local_candidate, local_mask)
            local_min = pl.reg.reduce_min(best, local_mask)
            local_ub = pl.reg.store(local_ub, 0, local_min)

        for chunk in pl.unroll(3):
            adjust = pl.cast(-chunk * VOCAB_CHUNK, pl.INT32)
            with pl.reg_scope():
                clear_mask = pl.reg.full_mask(lanes=LANES)
                blank = pl.reg.broadcast(NEG_INF, lanes=LANES, dtype=pl.FP32)
                for clear_v in pl.hardware_loop(CANDIDATES // LANES):
                    clear_id = pl.reg.load(target, clear_v * LANES, lanes=LANES)
                    clear_idx = pl.reg.adds(clear_id, adjust, clear_mask)
                    clear_idx = pl.reg.interpret_cast(clear_idx, dtype=pl.UINT32)
                    active_clear = pl.reg.compares(clear_idx, VOCAB_CHUNK, clear_mask, predicate='lt')
                    clear_write = pl.reg.scatter(pool, clear_idx, blank, active_clear)
            with pl.reg_scope():
                draft_mask = pl.reg.full_mask(lanes=LANES)
                for draft_v in pl.hardware_loop(CANDIDATES // LANES):
                    draft_pos = draft_v * LANES
                    draft_id = pl.reg.load(draft, draft_pos, lanes=LANES)
                    draft_idx = pl.reg.adds(draft_id, adjust, draft_mask)
                    draft_idx = pl.reg.interpret_cast(draft_idx, dtype=pl.UINT32)
                    active_draft = pl.reg.compares(draft_idx, VOCAB_CHUNK, draft_mask, predicate='lt')
                    draft_value = pl.reg.load(lp, draft_pos, lanes=LANES)
                    draft_write = pl.reg.scatter(pool, draft_idx, draft_value, active_draft)
            with pl.reg_scope():
                gather_mask = pl.reg.full_mask(lanes=LANES)
                for gather_v in pl.hardware_loop(CANDIDATES // LANES):
                    gather_pos = gather_v * LANES
                    gather_id = pl.reg.load(target, gather_pos, lanes=LANES)
                    gather_idx = pl.reg.adds(gather_id, adjust, gather_mask)
                    gather_idx = pl.reg.interpret_cast(gather_idx, dtype=pl.UINT32)
                    active_gather = pl.reg.compares(gather_idx, VOCAB_CHUNK, gather_mask, predicate='lt')
                    gather_value = pl.reg.gather(pool, gather_idx, active_gather)
                    gather_write = pl.reg.store(aligned, gather_pos, gather_value, active_gather)

        # Quantize each probability before accumulating outside mass.
        with pl.reg_scope():
            mass_mask = pl.reg.full_mask(lanes=LANES)
            mass = pl.reg.broadcast(0, lanes=LANES, dtype=pl.UINT32)
            for mass_v in pl.hardware_loop(CANDIDATES // LANES):
                mass_offset = mass_v * LANES
                draft_logprob = pl.reg.load(lp, mass_offset, lanes=LANES)
                aligned_logprob = pl.reg.load(aligned, mass_offset, lanes=LANES)
                draft_prob = pl.reg.exp(draft_logprob, mass_mask)
                aligned_prob = pl.reg.exp(aligned_logprob, mass_mask)
                draft_scaled = pl.reg.muls(draft_prob, 2147483648.0, mass_mask)
                aligned_scaled = pl.reg.muls(aligned_prob, 2147483648.0, mass_mask)
                draft_fixed = pl.reg.convert(draft_scaled, dtype=pl.INT32, rounding='Z', saturate=True)
                aligned_fixed = pl.reg.convert(aligned_scaled, dtype=pl.INT32, rounding='Z', saturate=True)
                draft_fixed = pl.reg.interpret_cast(draft_fixed, dtype=pl.UINT32)
                aligned_fixed = pl.reg.interpret_cast(aligned_fixed, dtype=pl.UINT32)
                diff = pl.reg.sub(draft_fixed, aligned_fixed, mass_mask)
                mass = pl.reg.add(mass, diff, mass_mask)
            mass_sum = pl.reg.reduce_sum(mass, mass_mask)
            outside_ub = pl.reg.store(outside_ub, 0, mass_sum)
        local = pl.tile.read(local_ub, [0])
        if local == INT32_MAX:
            local = pl.cast(-1, pl.INT32)
        outside_signed = pl.reinterpret_view(outside_ub, pl.INT32)
        outside = pl.tile.read(outside_signed, [0])
        with pl.simt_scope(dims=(1, 1, 1)):
            pl.simt.store(local_out, (row,), local)
            pl.simt.store(identity_out, (row,), pl.cast(row, pl.INT32))
            pl.simt.store(outside_out, (row,), outside)
        aligned = pl.reshape(aligned, [1, CANDIDATES])
        aligned_out = pl.tile.store(aligned, [row, 0], aligned_out, cache=pl.CachePolicy.NOT_ALLOC_CLEAN)
    return local_out, identity_out, outside_out, aligned_out


@pl.jit
def remap(
    draft_ids: pl.Tensor[[ROWS, CANDIDATES], pl.INT32],
    draft_lp: pl.Tensor[[ROWS, CANDIDATES], pl.FP32],
    draft_tokens: pl.Tensor[[ROWS], pl.INT32],
    target_ids: pl.Tensor[[ROWS, CANDIDATES], pl.INT32],
    read_rows: pl.Tensor[[ROWS], pl.INT32],
    local_out: pl.InOut[pl.Tensor[[ROWS], pl.INT32]],
    identity_out: pl.InOut[pl.Tensor[[ROWS], pl.INT32]],
    outside_out: pl.InOut[pl.Tensor[[ROWS], pl.INT32]],
    aligned_out: pl.Out[pl.Tensor[[ROWS, CANDIDATES], pl.FP32]],
):
    (local_out, identity_out, outside_out, aligned_out), _ = pl.spmd_submit(
        remap_aiv, draft_ids, draft_lp, draft_tokens, target_ids, read_rows,
        local_out, identity_out, outside_out, aligned_out, core_num=WORKERS,
    )
    return local_out, identity_out, outside_out, aligned_out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-d', '--device', type=int, default=0)
    parser.add_argument('--compile-only', action='store_true')
    parser.add_argument('--fixture-dir', type=Path, help='Directory with native reference tensors')
    parser.add_argument('--sim', action='store_true')
    parser.add_argument('--runtime-dir')
    parser.add_argument('--chip-swimlane', type=int, default=0)
    args = parser.parse_args()
    if not args.compile_only and args.fixture_dir is None:
        parser.error("--fixture-dir is required for native-reference validation")
    inp = {}
    ref = {}
    if args.fixture_dir is not None:
        inp = torch.load(args.fixture_dir / "inputs.pt", map_location="cpu", weights_only=True)
        ref = torch.load(args.fixture_dir / "native_outputs.pt", map_location="cpu", weights_only=True)
    specs = [
        TensorSpec('draft_ids', [ROWS, CANDIDATES], torch.int32, init_value=inp['draft_indices'] if args.fixture_dir is not None else None),
        TensorSpec('draft_lp', [ROWS, CANDIDATES], torch.float32, init_value=inp['draft_lp'] if args.fixture_dir is not None else None),
        TensorSpec('draft_tokens', [ROWS], torch.int32, init_value=inp['draft_tokens'] if args.fixture_dir is not None else None),
        TensorSpec('target_ids', [ROWS, CANDIDATES], torch.int32, init_value=ref['indices'] if args.fixture_dir is not None else None),
        TensorSpec('read_rows', [ROWS], torch.int32, init_value=inp['read_rows'] if args.fixture_dir is not None else None),
        TensorSpec('local_out', [ROWS], torch.int32, init_value=-777),
        TensorSpec('identity_out', [ROWS], torch.int32, init_value=-777),
        TensorSpec('outside_out', [ROWS], torch.int32, init_value=-777),
        TensorSpec('aligned_out', [ROWS, CANDIDATES], torch.float32),
    ]

    def golden(tensors):
        for name in ('aligned', 'local', 'identity', 'outside'):
            tensors[name + '_out'].copy_(ref[name].view(torch.int32) if name == 'outside' else ref[name])

    def compare_exact(actual, expected, **kwargs):
        match = actual == expected
        return bool(match.all()), f'exact matches: {int(match.sum())}/{match.numel()}'

    config = dict(backend_type='a5', execution_mode=args.sim, device_id=args.device)
    config['enable_chip_swimlane'] = args.chip_swimlane
    result = run(
        fn=remap, specs=specs, golden_fn=None if args.fixture_dir is None else golden, compile_only=args.compile_only, runtime_dir=args.runtime_dir,
        compare_fn={'aligned_out': compare_exact}, a5_default_runtime='host_build_graph', config=config, rtol=0, atol=0,
    )
    if not result.passed:
        raise SystemExit(result.error or 1)
    print('ARTIFACT:', result.work_dir, flush=True)


if __name__ == '__main__':
    main()
