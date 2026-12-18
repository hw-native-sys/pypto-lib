# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Engram — fused n-gram embedding lookup, projection, and gated scaling.

Teaching-width single-rank Engram block in the spirit of the DeepSeek V4.1
model path, kept small enough to read in one sitting:

    emb   = concat_c table[hash_ids[:, c] + head_off[c]]   # 24 gathered rows
    key   = emb @ wk                                       # paired projection
    value = emb @ wv
    arg   = cos(key, hidden) * HIDDEN**-0.5                # dual RMS-normalized dot
    gate  = sigmoid(sign(arg) * sqrt(|arg| + eps))         # signed-sqrt gating
    out   = gate * value

Structure notes:
- The gather runs as one bulk ``pl.tile.mgather`` per 16-token block into a GM
  workspace, replacing per-element row copies.  A full token tile at native
  model width would need a [16, 6144] vector buffer (~197 KB), over the a2a3
  vector budget (188,416 B); the GM workspace sidesteps that limit.
- Key and value share one projection pass (paired accumulators per tile), so
  the gathered embedding is read once.
- The gate evaluates the normalization sums and applies the sigmoid in a
  single pass over the hidden axis per 16-row group.

BF16 in/out with FP32 accumulation.  Measured on Ascend 910C (a2a3), median
effective latency over 50 rounds: 38.0 us (T=64), 41.0 us (T=256),
75.7 us (T=1024).
"""

import pypto.language as pl

# shape constants (teaching width)
TOKENS = 256
HEADS = 24
HEAD_DIM = 32
EMBED = HEADS * HEAD_DIM  # 768 flattened lookup width
HIDDEN = 1024
VOCAB = 4096  # table rows per head; head h occupies rows [h*VOCAB, (h+1)*VOCAB)

ROW_TILE = 128  # projection rows per task
COL_TILE = 128  # projection columns per task
RED_TILE = 256  # reduction steps per pipeline stage
GATE_ROWS = 16  # rows per gate group
GATE_TILE = 256  # hidden-axis chunk per gate iteration
EPS = 1e-6


@pl.jit
def engram(
    hash_ids: pl.Tensor[[TOKENS, HEADS], pl.INT32],
    head_off: pl.Tensor[[1, HEADS], pl.INT32],
    table: pl.Tensor[[HEADS * VOCAB, HEAD_DIM], pl.BF16],
    wk: pl.Tensor[[EMBED, HIDDEN], pl.BF16],
    wv: pl.Tensor[[EMBED, HIDDEN], pl.BF16],
    hidden: pl.Tensor[[TOKENS, HIDDEN], pl.BF16],
    out: pl.Out[pl.Tensor[[TOKENS, HIDDEN], pl.BF16]],
):
    # ---- bulk-gather the n-gram rows into a GM workspace ----
    workspace = pl.create_tensor([TOKENS, EMBED], dtype=pl.BF16)
    for block in pl.spmd(TOKENS // 16, name_hint="gather_embedding", allow_early_resolve=True):
        base_token = block * 16
        local_ids = pl.load(hash_ids, [base_token, 0], [16, HEADS])
        offsets = pl.load(head_off, [0, 0], [1, HEADS])
        row_ids = pl.tile.col_expand_add(local_ids, offsets)
        flat_rows = pl.reshape(row_ids, [1, 16 * HEADS])
        bulk_rows = pl.tile.mgather(table, flat_rows, coalesce="row", gather_oob="undefined")
        bulk_embedding = pl.reshape(bulk_rows, [16, EMBED])
        workspace = pl.store(bulk_embedding, [base_token, 0], workspace)

    # ---- paired projection: key and value share the gathered rows ----
    key_workspace = pl.create_tensor([TOKENS, HIDDEN], dtype=pl.FP32)
    value_workspace = pl.create_tensor([TOKENS, HIDDEN], dtype=pl.FP32)
    for block in pl.spmd(
        TOKENS // ROW_TILE * (HIDDEN // COL_TILE), name_hint="paired_projection", allow_early_resolve=True
    ):
        row = (block // (HIDDEN // COL_TILE)) * ROW_TILE
        column = (block % (HIDDEN // COL_TILE)) * COL_TILE
        key_acc = pl.create_tensor([ROW_TILE, COL_TILE], dtype=pl.FP32)
        value_acc = pl.create_tensor([ROW_TILE, COL_TILE], dtype=pl.FP32)
        for reduction in pl.pipeline(EMBED // RED_TILE, stage=2):
            embedding_tile = workspace[
                row : row + ROW_TILE, reduction * RED_TILE : (reduction + 1) * RED_TILE
            ]
            key_weights = wk[reduction * RED_TILE : (reduction + 1) * RED_TILE, column : column + COL_TILE]
            value_weights = wv[reduction * RED_TILE : (reduction + 1) * RED_TILE, column : column + COL_TILE]
            key_acc = pl.matmul_acc(key_acc, embedding_tile, key_weights, init_cond=reduction == 0)
            value_acc = pl.matmul_acc(value_acc, embedding_tile, value_weights, init_cond=reduction == 0)
        key_workspace[row : row + ROW_TILE, column : column + COL_TILE] = key_acc
        value_workspace[row : row + ROW_TILE, column : column + COL_TILE] = value_acc

    # ---- signed-sqrt cosine gate over the hidden axis ----
    for block in pl.spmd(TOKENS // GATE_ROWS, name_hint="vector_gate"):
        row = block * GATE_ROWS
        vector_key_zero = pl.tile.full([16, GATE_TILE], dtype=pl.FP32, value=0.0)
        vector_query_zero = pl.tile.full([16, GATE_TILE], dtype=pl.FP32, value=0.0)
        vector_dot_zero = pl.tile.full([16, GATE_TILE], dtype=pl.FP32, value=0.0)
        vector_key_squares = pl.tile.set_validshape(vector_key_zero, GATE_ROWS, GATE_TILE)
        vector_query_squares = pl.tile.set_validshape(vector_query_zero, GATE_ROWS, GATE_TILE)
        vector_key_dot = pl.tile.set_validshape(vector_dot_zero, GATE_ROWS, GATE_TILE)
        for vector_column in pl.range(HIDDEN // GATE_TILE):
            vector_key = pl.load(key_workspace, [row, vector_column * GATE_TILE], [16, GATE_TILE])
            vector_query = pl.tile.cast(
                pl.load(hidden, [row, vector_column * GATE_TILE], [16, GATE_TILE]), pl.FP32
            )
            vector_key_squares = pl.tile.add(vector_key_squares, pl.tile.mul(vector_key, vector_key))
            vector_query_squares = pl.tile.add(vector_query_squares, pl.tile.mul(vector_query, vector_query))
            vector_key_dot = pl.tile.add(vector_key_dot, pl.tile.mul(vector_key, vector_query))
        vector_reduce_scratch = pl.create_tile([16, GATE_TILE], dtype=pl.FP32)
        vector_key_sum = pl.tile.row_sum(vector_key_squares, vector_reduce_scratch)
        vector_query_sum = pl.tile.row_sum(vector_query_squares, vector_reduce_scratch)
        vector_dot_sum = pl.tile.row_sum(vector_key_dot, vector_reduce_scratch)
        compact_key_sum = pl.reshape(vector_key_sum, [1, GATE_ROWS])
        compact_query_sum = pl.reshape(vector_query_sum, [1, GATE_ROWS])
        compact_dot_sum = pl.reshape(vector_dot_sum, [1, GATE_ROWS])
        compact_scratch = pl.create_tile([1, GATE_ROWS], dtype=pl.FP32)
        compact_key_scale = pl.tile.rsqrt(
            pl.tile.add(pl.tile.mul(compact_key_sum, 1.0 / HIDDEN), EPS), compact_scratch
        )
        compact_query_scale = pl.tile.rsqrt(
            pl.tile.add(pl.tile.mul(compact_query_sum, 1.0 / HIDDEN), EPS), compact_scratch
        )
        compact_argument = pl.tile.mul(
            pl.tile.mul(compact_dot_sum, pl.tile.mul(compact_key_scale, compact_query_scale)), HIDDEN**-0.5
        )
        compact_magnitude = pl.tile.sqrt(pl.tile.add(pl.tile.abs(compact_argument), EPS))
        compact_negative_or_zero = pl.tile.select(
            pl.tile.cmps(compact_argument, 0.0, cmp_type=2), pl.tile.neg(compact_magnitude), 0.0
        )
        compact_signed_root = pl.tile.select(
            pl.tile.cmps(compact_argument, 0.0, cmp_type=4), compact_magnitude, compact_negative_or_zero
        )
        compact_denominator = pl.tile.add(pl.tile.exp(pl.tile.neg(compact_signed_root)), 1.0)
        compact_estimate = pl.tile.recip(compact_denominator)
        compact_correction = pl.tile.sub(
            pl.tile.full([1, GATE_ROWS], dtype=pl.FP32, value=2.0),
            pl.tile.mul(compact_denominator, compact_estimate),
        )
        compact_gate = pl.tile.mul(compact_estimate, compact_correction)
        gate_column = pl.reshape(compact_gate, [GATE_ROWS, 1])
        for vector_column in pl.range(HIDDEN // GATE_TILE):
            vector_value = pl.load(value_workspace, [row, vector_column * GATE_TILE], [GATE_ROWS, GATE_TILE])
            vector_result = pl.tile.row_expand_mul(vector_value, gate_column)
            vector_output = pl.tile.cast(vector_result, pl.BF16)
            out = pl.store(vector_output, [row, vector_column * GATE_TILE], out)
    return out


def build_tensor_specs(tokens: int = TOKENS):
    import torch
    from golden import TensorSpec

    storage = torch.bfloat16

    def random_scaled(*dimensions, scale=0.02):
        return lambda: (torch.randn(*dimensions) * scale).to(storage)

    return [
        TensorSpec(
            "hash_ids",
            [tokens, HEADS],
            torch.int32,
            init_value=lambda: torch.randint(0, VOCAB, (tokens, HEADS), dtype=torch.int32),
        ),
        TensorSpec(
            "head_off",
            [1, HEADS],
            torch.int32,
            init_value=lambda: (torch.arange(HEADS, dtype=torch.int32) * VOCAB).view(1, HEADS),
        ),
        TensorSpec(
            "table",
            [HEADS * VOCAB, HEAD_DIM],
            storage,
            init_value=random_scaled(HEADS * VOCAB, HEAD_DIM, scale=0.5),
        ),
        TensorSpec("wk", [EMBED, HIDDEN], storage, init_value=random_scaled(EMBED, HIDDEN)),
        TensorSpec("wv", [EMBED, HIDDEN], storage, init_value=random_scaled(EMBED, HIDDEN)),
        TensorSpec("hidden", [tokens, HIDDEN], storage, init_value=random_scaled(tokens, HIDDEN, scale=0.5)),
        TensorSpec("out", [tokens, HIDDEN], storage),
    ]


def golden_engram(tensors):
    import torch

    rows = tensors["hash_ids"].long() + tensors["head_off"].long()
    embedding = tensors["table"].float()[rows].reshape(tensors["hash_ids"].shape[0], EMBED)
    key = embedding @ tensors["wk"].float()
    value = embedding @ tensors["wv"].float()
    query = tensors["hidden"].float()
    normalized_key = key * torch.rsqrt(key.square().mean(-1, keepdim=True) + EPS)
    normalized_query = query * torch.rsqrt(query.square().mean(-1, keepdim=True) + EPS)
    gate_argument = (normalized_key * normalized_query).sum(-1, keepdim=True) / HIDDEN**0.5
    gate = torch.sigmoid(torch.sign(gate_argument) * torch.sqrt(torch.abs(gate_argument) + EPS))
    tensors["out"][:] = (gate * value).to(tensors["out"].dtype)


if __name__ == "__main__":
    import argparse

    from golden import run

    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a2a3", "a5"], default="a2a3")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--enable-chip-swimlane", type=int, nargs="?", const=1, default=0, choices=range(5))
    args = parser.parse_args()

    result = run(
        fn=engram,
        specs=build_tensor_specs(),
        golden_fn=golden_engram,
        config=dict(
            backend_type=args.backend_type,
            execution_mode=args.execution_mode,
            device_id=args.device,
            enable_chip_swimlane=args.enable_chip_swimlane,
        ),
        rtol=2e-2,
        atol=2e-2,
    )
    if not result.passed:
        if result.error:
            print(result.error)
        raise SystemExit(1)
