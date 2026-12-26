# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Write a prefill chunk's K and V into the paged cache a decode step reads.

Each request packed into the extent owns a block-table row, and its tokens land in the
rows that row names:

    row = block_table[owner, page_bases[owner] + p] * KV_PAGE_SIZE   for its page p

**A task is one page**, so it copies a page-contiguous `[KV_PAGE_SIZE, KV_WIDTH]` run
rather than scattering single rows: 64 tasks a layer at `t = 8192` against 8192, which
is the difference between a bandwidth cost and a per-task one. The page granularity is
free -- the runner pads every packed row to a multiple of 256 tokens, and the page is
128 -- so a request boundary is page-aligned and no page is ever split between two
requests. `build_kernel` refuses a `t` that is not a multiple of 256, because that case
would drop the tail quietly.

K is the post-norm, post-RoPE `k_rot`, which is what `decode_attention` expects to find
cached; V is the projection output untouched. Both come out of `gated_attention` as
`[t, KV_WIDTH]` BF16, already the pool's row layout, so this kernel is a copy and its
gate is exact.
"""
import pypto.language as pl

from models.qwen3_8_27b_w8a8.config import KV_PAGE_SIZE, QWEN3_8_27B

# Dynamic shape variables.
KVROWS_DYN = pl.dynamic("KVROWS_DYN")       # rows of the page pool

# model config
HKV = QWEN3_8_27B.num_key_value_heads
D = QWEN3_8_27B.head_dim
KV_WIDTH = HKV * D                          # one token's K or V, flat

# validation
# (tokens, first logical page): a chunk at the start of a sequence, then a resumed
# chunk whose pages sit past the ones an earlier chunk filled.
DEFAULT_CASES = ((256, 0), (512, 4))
# Tokens whose page count exceeds the 48 AIVs an A3 allocation grants, so the launch is
# capped and every page past the cap is reached by a worker's later stride.
TAIL_SEQ = 8192
BENCH_SEQ = 8192        # prefill tokens, selected explicitly with --seq-len

# tiling
ROW_TILE = 16           # tokens per copy; [16, 1024] BF16 is 32 KiB of UB


def build_kernel(t: int, rows: int, max_pages: int, page: int = KV_PAGE_SIZE,
                 row_tile: int = ROW_TILE, inline: bool = False, *, kv_width: int = KV_WIDTH):
    """Scatter the packed chunk's full pages to each request's own cache allocation.

    `row_base[token]` gives that request's start in the packed token buffer and
    `row_owner[token]` selects its block-table row. One request is the same program with
    a one-entry descriptor set, so there is no separate single-owner writer. The caller
    supplies complete 256-token requests, so no token in this entry is padding.
    """
    if t % (2 * page) or rows < 1 or rows > t // (2 * page):
        raise ValueError("packed KV rows need at least two whole pages each")
    if page % row_tile or rows * max_pages < t // page:
        raise ValueError("packed KV page or block-table extent is invalid")
    pages = t // page

    @(pl.jit.inline if inline else pl.jit)
    def qwen3_prefill_kv_write(
        k_rot: pl.Tensor[[t, kv_width], pl.BF16],
        v: pl.Tensor[[t, kv_width], pl.BF16],
        row_base: pl.Tensor[[t], pl.INT32],
        row_owner: pl.Tensor[[t], pl.INT32],
        page_bases: pl.Tensor[[rows], pl.INT32],
        block_table: pl.Tensor[[rows, max_pages], pl.INT32],
        layer_base: pl.Scalar[pl.INDEX],
        k_pages: pl.InOut[pl.Tensor[[KVROWS_DYN, kv_width], pl.BF16]],
        v_pages: pl.InOut[pl.Tensor[[KVROWS_DYN, kv_width], pl.BF16]],
    ):
        k_pages.bind_dynamic(0, KVROWS_DYN)
        v_pages.bind_dynamic(0, KVROWS_DYN)
        # Copies with no matmul, so the launch is vector-only and takes the allocation's
        # AIVs rather than one worker per page: at the serving extent the page count is
        # already past an A3 grant. `get_block_num` reports the width actually granted,
        # which is the stride that reaches every page including the tail.
        write_blocks = pl.min(pages, pl.cast(pl.system.available_aiv_count(), pl.INDEX))
        for core in pl.spmd(write_blocks, name_hint="prefill_kv_write"):
            workers = pl.cast(pl.tile.get_block_num(), pl.INDEX)
            for packed_page in pl.range(core, pages, workers):
                t0 = packed_page * page
                owner = pl.cast(pl.read(row_owner, [t0]), pl.INDEX)
                start = pl.cast(pl.read(row_base, [t0]), pl.INDEX)
                first = pl.cast(pl.read(page_bases, [owner]), pl.INDEX)
                logical = first + (t0 - start) // page
                phys = pl.cast(pl.read(block_table, [owner, logical]), pl.INDEX)
                dst = layer_base + phys * page
                for r in pl.range(0, page, row_tile):
                    k_pages[dst + r : dst + r + row_tile, :] = k_rot[t0 + r : t0 + r + row_tile, :]
                    v_pages[dst + r : dst + r + row_tile, :] = v[t0 + r : t0 + r + row_tile, :]
        return k_pages, v_pages

    return qwen3_prefill_kv_write


def pool_pages(page_base: int, t: int, page: int = KV_PAGE_SIZE) -> int:
    """Pages a sequence's table must carry to hold a chunk ending at this one."""
    return page_base + t // page


def _inputs(t: int, starts: tuple[int, ...], bases: tuple[int, ...],
                   max_pages: int, page: int, layer_base: int = 0) -> dict:
    import torch

    if not starts or starts[0] != 0 or len(starts) != len(bases):
        raise ValueError("packed KV rows need matching starts and page bases")
    ends = (*starts[1:], t)
    if any(start >= end or start % (2 * page) or (end - start) % (2 * page)
           for start, end in zip(starts, ends)):
        raise ValueError("packed KV rows must be positive and 256-token aligned")
    if any(base < 0 or base + (end - start) // page > max_pages
           for base, start, end in zip(bases, starts, ends)):
        raise ValueError("packed KV row exceeds its block table")
    if layer_base < 0 or layer_base % page:
        raise ValueError("packed KV layer offset must be nonnegative and page aligned")
    gen = torch.Generator().manual_seed(88)
    owners = torch.empty(t, dtype=torch.int32)
    row_base = torch.empty(t, dtype=torch.int32)
    for owner, (start, end) in enumerate(zip(starts, ends)):
        owners[start:end] = owner
        row_base[start:end] = start
    table = (torch.randperm(len(starts) * max_pages, generator=gen) + 3).reshape(
        len(starts), max_pages).int()
    pool_rows = layer_base + (len(starts) * max_pages + 3) * page
    return {
        "k_rot": torch.randn(t, KV_WIDTH, generator=gen).to(torch.bfloat16),
        "v": torch.randn(t, KV_WIDTH, generator=gen).to(torch.bfloat16),
        "row_base": row_base,
        "row_owner": owners,
        "page_bases": torch.tensor(bases, dtype=torch.int32),
        "block_table": table,
        "layer_base": torch.tensor(layer_base, dtype=torch.int64),
        "k_pages": torch.randn(pool_rows, KV_WIDTH, generator=gen).to(torch.bfloat16),
        "v_pages": torch.randn(pool_rows, KV_WIDTH, generator=gen).to(torch.bfloat16),
    }


def build_tensor_specs(t: int = 768, starts: tuple[int, ...] = (0,),
                       bases: tuple[int, ...] = (0,), max_pages: int = 10,
                       page: int = KV_PAGE_SIZE, layer_base: int = 0):
    from golden import ScalarSpec, TensorSpec

    import torch

    values = _inputs(t, starts, bases, max_pages, page, layer_base)
    rows = len(starts)
    pool_rows = values["k_pages"].shape[0]
    return [
        TensorSpec("k_rot", [t, KV_WIDTH], torch.bfloat16,
                   init_value=lambda: values["k_rot"]),
        TensorSpec("v", [t, KV_WIDTH], torch.bfloat16,
                   init_value=lambda: values["v"]),
        TensorSpec("row_base", [t], torch.int32,
                   init_value=lambda: values["row_base"]),
        TensorSpec("row_owner", [t], torch.int32,
                   init_value=lambda: values["row_owner"]),
        TensorSpec("page_bases", [rows], torch.int32,
                   init_value=lambda: values["page_bases"]),
        TensorSpec("block_table", [rows, max_pages], torch.int32,
                   init_value=lambda: values["block_table"]),
        ScalarSpec("layer_base", torch.int64, layer_base, compile_runtime=True),
        TensorSpec("k_pages", [pool_rows, KV_WIDTH], torch.bfloat16,
                   init_value=lambda: values["k_pages"]),
        TensorSpec("v_pages", [pool_rows, KV_WIDTH], torch.bfloat16,
                   init_value=lambda: values["v_pages"]),
    ]


def golden_qwen3_prefill_kv_write(tensors):
    from models.qwen3_8_27b_w8a8 import reference

    owners = tensors["row_owner"]
    bases = tensors["row_base"]
    layer_base = int(tensors["layer_base"])
    for owner in range(tensors["block_table"].shape[0]):
        positions = (owners == owner).nonzero().flatten()
        if positions.numel() == 0:
            continue
        start = int(positions[0])
        end = int(positions[-1]) + 1
        if int(bases[start]) != start:
            raise ValueError("packed row base does not name its first token")
        reference.write_kv_pages(
            tensors["k_pages"][layer_base:], tensors["v_pages"][layer_base:],
            tensors["block_table"][owner : owner + 1],
            tensors["k_rot"][start:end], tensors["v"][start:end],
            int(tensors["page_bases"][owner]) * KV_PAGE_SIZE, KV_PAGE_SIZE,
        )


def owner_control(t: int, starts: tuple[int, ...], bases: tuple[int, ...],
                  max_pages: int, page: int = KV_PAGE_SIZE) -> None:
    """Moving a token's owner, or two of its table's pages, must move the pool writes.

    The device comparison is exact, so only a kernel that read both descriptors can pass
    it; this says the descriptors it was given discriminate. The owner control hands every
    token to owner 0, so its tables carry the whole extent rather than one request's share.
    """
    import torch

    from models.qwen3_8_27b_w8a8 import reference

    control_pages = max(max_pages, max(bases) + t // page)
    values = _inputs(t, starts, bases, control_pages, page)
    if len(starts) > 1:
        truth = {name: value.clone() for name, value in values.items()}
        wrong = {name: value.clone() for name, value in values.items()}
        wrong["row_owner"][starts[1]:] = 0
        golden_qwen3_prefill_kv_write(truth)
        golden_qwen3_prefill_kv_write(wrong)
        if torch.equal(truth["k_pages"], wrong["k_pages"]):
            raise RuntimeError("packed KV owner control cannot detect wrong cache writes")
    if t // page < 2:
        raise ValueError(f"the control needs at least two pages, got {t // page}")
    table = values["block_table"]
    scrambled = table.clone()
    lo, hi = bases[0], bases[0] + 1
    scrambled[0, lo], scrambled[0, hi] = table[0, hi].clone(), table[0, lo].clone()
    ordered, moved = values["k_pages"].clone(), values["k_pages"].clone()
    span = slice(0, starts[1] if len(starts) > 1 else t)
    for pool, chosen in ((ordered, table), (moved, scrambled)):
        reference.write_kv_pages(pool, values["v_pages"].clone(), chosen[0:1],
                                 values["k_rot"][span], values["v"][span],
                                 bases[0] * page, page)
    if torch.equal(ordered, moved):
        raise RuntimeError("the block-table control is blind at this shape")


if __name__ == "__main__":
    import argparse

    from golden import run

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a2a3", "a5"], default="a2a3")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--seq-len", type=int, default=None, help="one chunk size instead of DEFAULT_CASES")
    parser.add_argument("--page-base", type=int, default=0, help="first logical page, with --seq-len")
    parser.add_argument("--row-tile", type=int, default=ROW_TILE)
    parser.add_argument("--packed", action="store_true", default=False,
                        help="only the multi-request cases")
    parser.add_argument("--compile-only", action="store_true", default=False)
    args = parser.parse_args()

    # One owner is the packed layout with one entry per descriptor, so the single-request
    # shapes run the same kernel with a one-row block table.
    single = [] if args.packed else [(t, (0,), (base,), pool_pages(base, t) + 2) for t, base in (
        [(args.seq_len, args.page_base)] if args.seq_len else DEFAULT_CASES)]
    # The last case has more pages than an A3 allocation has AIVs, so every worker walks
    # its stride more than once and the tail lands on a worker that already copied a page.
    packed = [(768, (0, 256), (0, 4), 10), (768, (0, 256), (0, 0), 4),
              (TAIL_SEQ, (0,), (0,), TAIL_SEQ // KV_PAGE_SIZE)]
    plan = single + ([] if args.seq_len and not args.packed else packed)
    for t, starts, bases, max_pages in plan:
        if not args.compile_only:
            owner_control(t, starts, bases, max_pages)
        print(f"[case] prefill_kv_write t={t} starts={starts} bases={bases}", flush=True)
        result = run(
            fn=build_kernel(t=t, rows=len(starts), max_pages=max_pages,
                            row_tile=args.row_tile),
            specs=build_tensor_specs(t=t, starts=starts, bases=bases,
                                     max_pages=max_pages, layer_base=2 * KV_PAGE_SIZE),
            golden_fn=None if args.compile_only else golden_qwen3_prefill_kv_write,
            config=dict(backend_type=args.backend_type, execution_mode=args.execution_mode,
                        device_id=args.device),
            rtol=0.0,
            atol=0.0,
            compile_only=args.compile_only,
        )
        if not result.passed:
            if result.error:
                print(result.error)
            raise SystemExit(f"FAILED at t={t} starts={starts}")
