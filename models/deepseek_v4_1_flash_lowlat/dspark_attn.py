# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# ci: no-sim
"""Full-block DSpark attention over committed and ephemeral window rows."""

import math

import pypto.language as pl
import torch
from golden import ScalarSpec, TensorSpec

from models.deepseek_v4_1_flash_lowlat.attention import CACHE_ROWS
from models.deepseek_v4_1_flash_lowlat.config import (
    DSPARK_SPEC_TOKENS, DSPARK_SWA_INDEX_WIDTH, HEAD_DIM, WINDOW,
)
from models.deepseek_v4_1_flash_lowlat.decode_shapes import M_TILE
from models.deepseek_v4_1_flash_lowlat.swa import Q_TILE, swa
from models.deepseek_v4_1_flash_lowlat.validation import validate


@pl.jit.inline(auto_scope=False)
def dspark_attn(
    query: pl.Tensor, cache: pl.Tensor, window: pl.Tensor, sink: pl.Tensor, output: pl.Tensor,
    heads: pl.constexpr, packed_q: pl.constexpr,
    query_ready: pl.Scalar[pl.TASK_ID], published: pl.Scalar[pl.TASK_ID],
):
    """Read all five draft KVs and up to 128 past rows for each query."""
    # The full-block path does not use position values for masking.
    return swa(query, cache, window, window, window, sink, output, DSPARK_SPEC_TOKENS, heads,
               packed_q, CACHE_ROWS, query_ready, published, True)


@pl.jit(auto_scope=False)
def attention_entry(
    query: pl.Tensor, cache: pl.Tensor, window: pl.Tensor, sink: pl.Tensor,
    output: pl.Out[pl.Tensor], heads: pl.constexpr, packed_q: pl.constexpr,
):
    """Execute non-causal attention with a packed window cache and sink."""
    start = pl.system.task_invalid()
    output, _ = dspark_attn(query, cache, window, sink, output, heads, packed_q, start, start)
    return output


def draft_query_rows(heads):
    return ((DSPARK_SPEC_TOKENS * heads + Q_TILE - 1) // Q_TILE) * Q_TILE


def build(g):
    width = g.local_h * HEAD_DIM
    return [
        TensorSpec("query", (M_TILE, width), torch.bfloat16),
        TensorSpec("cache", (CACHE_ROWS, 544), torch.uint8),
        TensorSpec("window", (1, DSPARK_SWA_INDEX_WIDTH), torch.int32),
        TensorSpec("sink", (1, g.local_h), torch.float32),
        TensorSpec("output", (M_TILE, width), torch.bfloat16),
        ScalarSpec("heads", torch.int32, g.local_h),
        ScalarSpec("packed_q", torch.int32, draft_query_rows(g.local_h)),
    ]


def golden_dspark_attn(q, values, sink, *, split=False):
    """Compute sink-augmented attention, optionally merging independent KV chunks."""
    logits = torch.einsum("thd,nd->thn", q.float(), values.float()) / math.sqrt(q.shape[-1])
    if not split:
        score = torch.cat((logits, sink.expand(*logits.shape[:2]).unsqueeze(-1)), dim=-1)
        return score.softmax(dim=-1)[..., :-1] @ values.float()
    maximum = sink.expand(*logits.shape[:2])
    denom = torch.ones_like(maximum)
    accum = torch.zeros_like(q, dtype=torch.float32)
    for chunk, keys in zip(logits.split(32, dim=-1), values.split(32), strict=True):
        common = torch.maximum(maximum, chunk.amax(-1))
        factor = torch.exp(maximum - common)
        exp = torch.exp(chunk - common.unsqueeze(-1))
        accum = accum * factor.unsqueeze(-1) + exp @ keys.float()
        denom = denom * factor + exp.sum(-1)
        maximum = common
    return accum / denom.unsqueeze(-1)


def check(g):
    rng = torch.Generator().manual_seed(87)
    heads, width = g.local_h, HEAD_DIM
    q = torch.randn(DSPARK_SPEC_TOKENS, 64, width, generator=rng).bfloat16()
    sink = torch.randn(1, 64, generator=rng)
    values = torch.randn(WINDOW + DSPARK_SPEC_TOKENS, width, generator=rng).bfloat16()
    assert draft_query_rows(8) == 48 and DSPARK_SPEC_TOKENS * 8 == 40
    for length in (0, 1, 127, 128):
        keys = torch.cat((values[:length], values[WINDOW:]))
        ref = golden_dspark_attn(q, keys, sink)
        result = torch.cat([golden_dspark_attn(q[:, base:base + heads], keys, sink[:, base:base + heads], split=True)
                            for base in range(0, 64, heads)], dim=1)
        torch.testing.assert_close(result, ref, atol=2e-6, rtol=2e-5)
    changed = values.clone()
    changed[-1] += 4
    assert not torch.equal(golden_dspark_attn(q, values, sink)[0], golden_dspark_attn(q, changed, sink)[0])


if __name__ == "__main__":
    validate(attention_entry, build, check)
