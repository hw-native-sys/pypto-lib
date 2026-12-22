# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Stage the paged attention cache as contiguous KV for a prefill chunk."""

import pypto.language as pl

from models.qwen3_8_27b_w8a8.config import KV_PAGE_SIZE, QWEN3_8_27B
from models.qwen3_8_27b_w8a8.prefill_kv_write import KVROWS_DYN

# model config
HKV = QWEN3_8_27B.num_key_value_heads
D = QWEN3_8_27B.head_dim
KV_WIDTH = HKV * D

# validation
DEFAULT_CASES = ((256, 0), (256, 4), (512, 4))
# Requests whose count exceeds the 48 AIVs an A3 allocation grants, so the launch is
# capped and every owner past the cap is reached by a worker's later stride.
TAIL_ROWS = 56

# tiling
ROW_TILE = 16


def build_kernel(rows: int, max_pages: int, page: int = KV_PAGE_SIZE,
                 row_tile: int = ROW_TILE, inline: bool = False, *, kv_width: int = KV_WIDTH):
    """Gather each packed request's visible pages into its own contiguous scratch band.

    One request is the same program with a one-entry descriptor set, so there is no
    separate single-owner gather: `visible_pages[owner]` carries the prefix a resumed
    request already holds plus the pages this chunk writes.
    """
    if rows < 1 or max_pages < 2 or page % row_tile:
        raise ValueError("packed KV gather dimensions are invalid")

    @(pl.jit.inline if inline else pl.jit)
    def qwen3_prefill_kv_read(
        k_pages: pl.Tensor[[KVROWS_DYN, kv_width], pl.BF16],
        v_pages: pl.Tensor[[KVROWS_DYN, kv_width], pl.BF16],
        block_table: pl.Tensor[[rows, max_pages], pl.INT32],
        visible_pages: pl.Tensor[[rows], pl.INT32],
        layer_base: pl.Scalar[pl.INDEX],
        k_all: pl.InOut[pl.Tensor[[rows * max_pages * page, kv_width], pl.BF16]],
        v_all: pl.InOut[pl.Tensor[[rows * max_pages * page, kv_width], pl.BF16]],
    ):
        k_pages.bind_dynamic(0, KVROWS_DYN)
        v_pages.bind_dynamic(0, KVROWS_DYN)
        # Copies with no matmul, so the launch is vector-only and takes the allocation's
        # AIVs rather than one worker per request: the serving extent packs more requests
        # than an A3 grant has AIVs. `get_block_num` reports the width actually granted,
        # which is the stride that reaches every owner including the tail.
        read_blocks = pl.min(rows, pl.cast(pl.system.available_aiv_count(), pl.INDEX))
        for core in pl.spmd(read_blocks, name_hint="prefill_kv_read"):
            workers = pl.cast(pl.tile.get_block_num(), pl.INDEX)
            for owner in pl.range(core, rows, workers):
                count = pl.cast(pl.read(visible_pages, [owner]), pl.INDEX)
                for p in pl.range(count):
                    phys = pl.cast(pl.read(block_table, [owner, p]), pl.INDEX)
                    src = layer_base + phys * page
                    dst = (owner * max_pages + p) * page
                    for r in pl.range(0, page, row_tile):
                        k_all[dst + r : dst + r + row_tile, :] = k_pages[src + r : src + r + row_tile, :]
                        v_all[dst + r : dst + r + row_tile, :] = v_pages[src + r : src + r + row_tile, :]
        return k_all, v_all

    return qwen3_prefill_kv_read


def _inputs(t: int, starts: tuple[int, ...], bases: tuple[int, ...],
                   max_pages: int, page: int):
    import torch

    from models.qwen3_8_27b_w8a8 import prefill_kv_write

    values = prefill_kv_write._inputs(t, starts, bases, max_pages, page)
    ends = (*starts[1:], t)
    values["visible_pages"] = torch.tensor(
        [base + (end - start) // page for base, start, end in zip(bases, starts, ends)],
        dtype=torch.int32,
    )
    shape = (len(starts) * max_pages * page, KV_WIDTH)
    values["k_all"] = torch.full(shape, -99.0, dtype=torch.bfloat16)
    values["v_all"] = torch.full(shape, -99.0, dtype=torch.bfloat16)
    values["layer_base"] = torch.tensor(0, dtype=torch.int64)
    return values


def build_tensor_specs(t: int = 768, starts: tuple[int, ...] = (0,),
                       bases: tuple[int, ...] = (0,), max_pages: int = 10,
                       page: int = KV_PAGE_SIZE):
    import torch
    from golden import ScalarSpec, TensorSpec

    values = _inputs(t, starts, bases, max_pages, page)
    rows = len(starts)
    pool_rows = values["k_pages"].shape[0]
    scratch_rows = rows * max_pages * page
    return [
        TensorSpec("k_pages", [pool_rows, KV_WIDTH], torch.bfloat16,
                   init_value=lambda: values["k_pages"]),
        TensorSpec("v_pages", [pool_rows, KV_WIDTH], torch.bfloat16,
                   init_value=lambda: values["v_pages"]),
        TensorSpec("block_table", [rows, max_pages], torch.int32,
                   init_value=lambda: values["block_table"]),
        TensorSpec("visible_pages", [rows], torch.int32,
                   init_value=lambda: values["visible_pages"]),
        ScalarSpec("layer_base", torch.int64, 0, compile_runtime=True),
        TensorSpec("k_all", [scratch_rows, KV_WIDTH], torch.bfloat16,
                   init_value=lambda: values["k_all"]),
        TensorSpec("v_all", [scratch_rows, KV_WIDTH], torch.bfloat16,
                   init_value=lambda: values["v_all"]),
    ]


def golden_qwen3_prefill_kv_read(tensors):
    from models.qwen3_8_27b_w8a8 import reference

    table = tensors["block_table"]
    max_pages = table.shape[1]
    base = int(tensors["layer_base"])
    for owner in range(table.shape[0]):
        count = int(tensors["visible_pages"][owner])
        if not 0 <= count <= max_pages:
            raise ValueError("packed KV visible page count exceeds block table")
        rows = reference.kv_page_rows(table, owner, count * KV_PAGE_SIZE, KV_PAGE_SIZE)
        start = owner * max_pages * KV_PAGE_SIZE
        end = start + count * KV_PAGE_SIZE
        tensors["k_all"][start:end].copy_(tensors["k_pages"][base + rows])
        tensors["v_all"][start:end].copy_(tensors["v_pages"][base + rows])


def owner_control() -> None:
    """Reading another owner's table must move the gather, and a write must round-trip."""
    import torch

    from models.qwen3_8_27b_w8a8 import prefill_kv_write

    values = _inputs(768, (0, 256), (0, 4), 10, KV_PAGE_SIZE)
    truth = {name: value.clone() for name, value in values.items()}
    wrong = {name: value.clone() for name, value in values.items()}
    wrong["block_table"] = wrong["block_table"].flip(0)
    golden_qwen3_prefill_kv_read(truth)
    golden_qwen3_prefill_kv_read(wrong)
    if torch.equal(truth["k_all"], wrong["k_all"]):
        raise RuntimeError("packed KV owner control cannot detect wrong cache reads")
    roundtrip = _inputs(768, (0, 256), (0, 4), 10, KV_PAGE_SIZE)
    prefill_kv_write.golden_qwen3_prefill_kv_write(roundtrip)
    golden_qwen3_prefill_kv_read(roundtrip)
    for owner, start, end, first in ((0, 0, 256, 0), (1, 256, 768, 4)):
        offset = (owner * 10 + first) * KV_PAGE_SIZE
        length = end - start
        if not torch.equal(roundtrip["k_all"][offset : offset + length],
                           roundtrip["k_rot"][start:end]):
            raise RuntimeError(f"packed K roundtrip failed for owner {owner}")
        if not torch.equal(roundtrip["v_all"][offset : offset + length],
                           roundtrip["v"][start:end]):
            raise RuntimeError(f"packed V roundtrip failed for owner {owner}")


if __name__ == "__main__":
    import argparse

    from golden import run

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a2a3", "a5"], default="a2a3")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--page-base", type=int, default=0)
    parser.add_argument("--packed", action="store_true", default=False,
                        help="only the multi-request case")
    parser.add_argument("--compile-only", action="store_true", default=False)
    args = parser.parse_args()

    # One owner is the packed layout with one entry per descriptor, so the single-request
    # shapes run the same kernel with a one-row block table.
    single = [] if args.packed else [(t, (0,), (base,)) for t, base in (
        [(args.seq_len, args.page_base)] if args.seq_len else DEFAULT_CASES)]
    # The last case packs more requests than an A3 allocation has AIVs, so every worker
    # walks its stride more than once and the tail lands on one that already gathered.
    packed = [(768, (0, 256), (0, 4)),
              (TAIL_ROWS * 256, tuple(256 * q for q in range(TAIL_ROWS)), (0,) * TAIL_ROWS)]
    plan = single + ([] if args.seq_len and not args.packed else packed)
    for t, starts, bases in plan:
        ends = starts[1:] + (t,)
        max_pages = max(base + (end - start) // KV_PAGE_SIZE
                        for base, start, end in zip(bases, starts, ends)) + 2
        if not args.compile_only and len(starts) > 1:
            owner_control()
        # The tail case names dozens of requests; print its shape rather than every start.
        shape = (f"starts={starts} bases={bases}" if len(starts) <= 4 else
                 f"{len(starts)} requests of {t // len(starts)} tokens")
        print(f"[case] prefill_kv_read t={t} {shape}", flush=True)
        result = run(
            fn=build_kernel(rows=len(starts), max_pages=max_pages),
            specs=build_tensor_specs(t=t, starts=starts, bases=bases, max_pages=max_pages),
            golden_fn=None if args.compile_only else golden_qwen3_prefill_kv_read,
            config=dict(backend_type=args.backend_type,
                        execution_mode=args.execution_mode, device_id=args.device),
            rtol=0.0,
            atol=0.0,
            compile_only=args.compile_only,
        )
        if not result.passed:
            if result.error:
                print(result.error)
            raise SystemExit(f"FAILED at t={t} {shape}")
