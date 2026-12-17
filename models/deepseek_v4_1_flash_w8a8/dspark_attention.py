# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# devices: 1
"""Attend a noncausal five-query window over the drafter's private BF16 pages."""

import pypto.language as pl

from config import TP_SIZE, DSPARK as S, FLASH as M
from dspark_context import publish_context
from sparse_attention import attention_tile

T = pl.dynamic("DSPARK_QUERY_CAPACITY")
D = M.head_dim
H = M.num_attention_heads // TP_SIZE
KEYS = S.attention_indices
CACHE_ROWS = S.context_pages * 128
HEAD_TILE = 16
KEY_TILE = 64
QUERY_ROWS = S.query_rows


@pl.jit.inline(auto_scope=False)
def draft_attention(
    query: pl.Tensor[[T, H * D], pl.BF16],
    kv: pl.Tensor[[T, D], pl.BF16],
    slots: pl.Tensor[[T], pl.INT64],
    indices: pl.Tensor[[T, KEYS], pl.INT32],
    sink: pl.Tensor[[H], pl.FP32],
    cache: pl.Tensor[[CACHE_ROWS, D], pl.BF16],
    output: pl.Tensor[[T, H * D], pl.BF16],
    active: pl.Scalar[pl.INT32],
):
    publish_context(kv, slots, cache, active)
    rows = pl.tensor.dim(query, 0)
    selected = pl.create_tensor([rows * KEYS, D], dtype=pl.BF16)
    tiles = active * (KEYS // 16)
    workers = pl.max(1, pl.min(tiles, pl.system.available_aiv_count()))
    with pl.spmd(workers, name_hint="dspark_gather_context") as gathered:
        worker = pl.tile.get_block_idx()
        for tile in pl.range(worker, tiles, workers):
            row = tile // (KEYS // 16)
            column = tile % (KEYS // 16) * 16
            values = pl.full([16, D], dtype=pl.BF16, value=0.0)
            for lane in pl.range(16):
                slot = pl.read(indices, [row, column + lane])
                if slot >= 0:
                    value = cache[slot:slot + 1, :]
                    values = pl.assemble(values, value, [lane, 0])
            selected[row * KEYS + column:row * KEYS + column + 16, :] = values
    qflat = pl.reshape(query, [rows * H, D])
    oflat = pl.reshape(output, [rows * H, D])
    sinks = pl.reshape(sink, [1, H])
    tasks = active * (H // HEAD_TILE)
    core_count = pl.max(1, pl.min(tasks, pl.system.available_cluster_count()))
    with pl.spmd(core_count, name_hint="dspark_noncausal_attention", deps=[gathered]):
        worker = pl.tile.get_block_idx()
        for task in pl.range(worker, tasks, core_count):
            row = task // (H // HEAD_TILE)
            head = task % (H // HEAD_TILE) * HEAD_TILE
            attention_tile(qflat, selected, indices, sinks, oflat, row * H + head, row * KEYS,
                           row, head, HEAD_TILE, KEYS, KEY_TILE, False)
    return output


@pl.jit(auto_scope=False)
def attention_stage(
    query: pl.Tensor[[16, H * D], pl.BF16],
    kv: pl.Tensor[[16, D], pl.BF16],
    slots: pl.Tensor[[16], pl.INT64],
    indices: pl.Tensor[[16, KEYS], pl.INT32],
    sink: pl.Tensor[[H], pl.FP32],
    cache: pl.InOut[pl.Tensor[[CACHE_ROWS, D], pl.BF16]],
    output: pl.Out[pl.Tensor[[16, H * D], pl.BF16]],
):
    draft_attention(query, kv, slots, indices, sink, cache, output, QUERY_ROWS)
    return cache, output


def golden_attention(query, cache, indices, sink):
    import torch
    from sparse_attention import golden_selected_attention

    rows = query.shape[0]
    empty_indices = torch.empty((rows, 0), dtype=torch.int32)
    pages = cache.reshape(S.context_pages, 128, 1, D)
    result = golden_selected_attention(query.reshape(rows, H, D), pages, indices,
                                       pages, empty_indices, sink, key_tile=KEY_TILE)
    return result.reshape(rows, H * D)


def validate_draft_state():
    import torch
    from config import STATE_CAPACITY
    from utils import accept, draft_metadata

    cases = 0
    drafts = (10, 11, 12, 13, 14)
    for position in (0, 1, 6, 7, 8, 100, 101, 127, 128, 129, 255, 256, 257, 16384, 16385):
        for matched in range(6):
            target = list(drafts) + [99]
            if matched < 5:
                target[matched] = 99
            result = accept(position, drafts, target, remaining=10)
            if result.emitted_ids != drafts[:matched] + (99,) or result.committed_rows != matched + 1:
                raise RuntimeError("incorrect accepted token prefix")
            if result.anchor_position != position + matched + 1 or result.anchor_id != 99:
                raise RuntimeError("incorrect pending anchor")
            # Simulate candidate writes, then the odd-start predecessor read in the next invocation.
            ring = {p % STATE_CAPACITY: p for p in range(max(0, position - 8), position + 6)}
            if result.anchor_position % 2 and ring[(result.anchor_position - 1) % STATE_CAPACITY] != result.anchor_position - 1:
                raise RuntimeError("verification overwrote the accepted C2A predecessor")
            for budget in range(1, 7):
                tail = accept(position, drafts, target, remaining=budget)
                if tail.emitted_ids != result.emitted_ids[:budget] or tail.committed_rows != len(tail.emitted_ids):
                    raise RuntimeError("incorrect length-limited commit")
            for token in result.emitted_ids:
                stopped = accept(position, drafts, target, remaining=10, eos_ids=(token,))
                if not stopped.finished or stopped.emitted_ids[-1] != token:
                    raise RuntimeError("EOS did not terminate at its first occurrence")
            cases += 1
        _, slots, indices = draft_metadata(position)
        expected = min(position, 128) + 5
        valid = indices[0][indices[0] >= 0]
        if valid.unique().numel() != expected or not torch.equal(valid[-5:].long(), slots):
            raise RuntimeError("drafter page aliases or missing query keys")
        if not bool((indices == indices[0]).all()):
            raise RuntimeError("drafter query rows must share the noncausal key set")
    print(f"DSPARK_STATE_PASS acceptance_cases={cases}")


def validate(*, sim=False, compile_only=False, device=0):
    import torch
    from golden import TensorSpec, run
    from golden.validation import ratio_allclose
    from utils import draft_metadata

    generator = torch.Generator().manual_seed(1017)
    for position in (0, 127, 256, 384):
        _, query_slots, query_indices = draft_metadata(position)
        slots = torch.full((16,), -1, dtype=torch.int64)
        indices = torch.full((16, KEYS), -1, dtype=torch.int32)
        slots[:S.query_rows], indices[:S.query_rows] = query_slots, query_indices
        values = dict(query=torch.randn((16, H * D), generator=generator).bfloat16(),
                      kv=torch.randn((16, D), generator=generator).bfloat16(), slots=slots, indices=indices,
                      sink=torch.randn(H, generator=generator),
                      cache=torch.randn((CACHE_ROWS, D), generator=generator).bfloat16(),
                      output=torch.zeros((16, H * D), dtype=torch.bfloat16))

        def golden(tensors):
            tensors["cache"][query_slots] = values["kv"][:S.query_rows]
            tensors["output"][:S.query_rows] = golden_attention(
                values["query"][:S.query_rows], tensors["cache"], query_indices, values["sink"])

        specs = [TensorSpec(name, value.shape, value.dtype, init_value=value) for name, value in values.items()]
        result = run(attention_stage, specs, golden_fn=golden, compile_only=compile_only,
                     config=dict(backend_type="a2a3", execution_mode=sim, device_id=device),
                     compare_fn={"cache": ratio_allclose(atol=0, rtol=0, max_error_ratio=0),
                                 "output": ratio_allclose(atol=2e-3, rtol=1.0 / 64, valid_rows=S.query_rows)})
        if not result.passed:
            raise RuntimeError(result.error)
        print(f"DSPARK_ATTENTION_PASS position={position}", flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--sim", action="store_true")
    parser.add_argument("-p", "--platform", choices=["a2a3"], default="a2a3")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("-d", "--device", type=int, default=0)
    args = parser.parse_args()
    validate_draft_state()
    validate(sim=args.sim, compile_only=args.compile_only, device=args.device)
