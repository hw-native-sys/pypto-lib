# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# devices: 1
# ci: no-sim
"""Token embedding lookup kernel for Qwen3.8-27B BF16."""

import pypto.language as pl

from config import HIDDEN, R, VOCAB


@pl.jit.inline
def embed(ids: pl.Tensor, embedding: pl.Tensor, row_sequences: pl.Tensor, out: pl.Tensor):
    rows = pl.tensor.dim(ids, 0)
    with pl.spmd(rows, name_hint='qwen_embed'):
        row = pl.tile.get_block_idx()
        seq = pl.read(row_sequences, [row])
        valid = pl.cast(0, pl.INT32)
        token = pl.cast(0, pl.INT32)
        if seq >= 0:
            token = pl.read(ids, [row])
            if token >= 0 and token < VOCAB:
                valid = pl.cast(1, pl.INT32)
        if valid == 1:
            out[row:row + 1, 0:5120] = pl.slice(embedding, [1, 5120], [token, 0])
        else:
            out[row:row + 1, 0:5120] = pl.full([1, 5120], dtype=pl.BF16, value=0.0)
    return out


@pl.jit
def embed_fwd(
    ids: pl.Tensor[[R], pl.INT32],
    embedding: pl.Tensor[[VOCAB, HIDDEN], pl.BF16],
    row_sequences: pl.Tensor[[R], pl.INT32],
    out: pl.Out[pl.Tensor[[R, HIDDEN], pl.BF16]],
):
    return embed(ids, embedding, row_sequences, out)


_INIT_ROW_BAND = 16384


def _banded_normal(rows: int, cols: int, seed: int):
    """Build a BF16 [rows, cols] normal tensor band-by-band to bound host RAM."""
    import torch

    gen = torch.Generator().manual_seed(seed)
    out = torch.empty(rows, cols, dtype=torch.bfloat16)
    for r0 in range(0, rows, _INIT_ROW_BAND):
        count = min(_INIT_ROW_BAND, rows - r0)
        out[r0 : r0 + count] = torch.randn(count, cols, generator=gen).to(torch.bfloat16)
    return out


def build_tensor_specs(rows: int = 16):
    import torch
    from golden import TensorSpec

    def init_ids():
        gen = torch.Generator().manual_seed(42)
        ids = torch.randint(0, VOCAB, (rows,), generator=gen, dtype=torch.int32)
        # Cover out-of-range active token IDs alongside inactive padding rows.
        ids[-4] = -1
        ids[-3] = VOCAB
        ids[-2:] = -1
        return ids

    def init_row_sequences():
        seqs = torch.arange(rows, dtype=torch.int32)
        seqs[-2:] = -1
        return seqs

    return [
        TensorSpec("ids", [rows], torch.int32, init_value=init_ids),
        TensorSpec("embedding", [VOCAB, HIDDEN], torch.bfloat16,
                   init_value=lambda: _banded_normal(VOCAB, HIDDEN, seed=43)),
        TensorSpec("row_sequences", [rows], torch.int32, init_value=init_row_sequences),
        TensorSpec("out", [rows, HIDDEN], torch.bfloat16),
    ]


def golden_embed(tensors):
    import torch

    ids = tensors["ids"].long()
    seqs = tensors["row_sequences"]
    table = tensors["embedding"]
    out = torch.zeros_like(tensors["out"])
    active = (seqs >= 0) & (ids >= 0) & (ids < VOCAB)
    if active.any():
        out[active] = table[ids[active]]
    tensors["out"].copy_(out)


if __name__ == "__main__":
    import argparse

    from golden import run

    parser = argparse.ArgumentParser(description="Qwen3.8-27B BF16 embedding golden test.")
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a2a3", "a5"], default="a2a3")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--rows", type=int, default=None)
    parser.add_argument("--compile-only", action="store_true", default=False)
    args = parser.parse_args()

    cases = [args.rows] if args.rows is not None else [16, 64]
    for rows in cases:
        print(f"[case] embed rows={rows}", flush=True)
        result = run(
            fn=embed_fwd,
            specs=build_tensor_specs(rows=rows),
            golden_fn=golden_embed,
            config=dict(backend_type=args.backend_type, execution_mode=False, device_id=args.device),
            rtol=0,
            atol=0,
            compile_only=args.compile_only,
        )
        if not result.passed:
            if result.error:
                print(result.error)
            raise SystemExit(f"FAILED embed at rows={rows}")
