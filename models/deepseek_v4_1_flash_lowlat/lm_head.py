# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Vocabulary-sharded M16 LM head with per-tile and deterministic rank argmax."""

import pypto.language as pl
import torch
from golden import ScalarSpec, TensorSpec
from pypto.runtime import pto_isa_include_dir

from models.deepseek_v4_1_flash_lowlat.config import D, VOCAB
from models.deepseek_v4_1_flash_lowlat.decode_shapes import M_TILE
from models.deepseek_v4_1_flash_lowlat.projection import KERNELS
from models.deepseek_v4_1_flash_lowlat.validation import validate

VOCAB_TILE = 128
PAIR_WORDS = 16
SOURCE = KERNELS / "lm_vocab.cpp"


@pl.jit.extern(core_type="mixed", aic_source=SOURCE, aiv_source=SOURCE, dual_aiv_dispatch=True,
               include_dirs=(pto_isa_include_dir(),))
def _lm_tiles(
    hidden: pl.Tensor, weight: pl.Tensor, logits: pl.Out[pl.Tensor],
    score: pl.Out[pl.Tensor], ids: pl.Out[pl.Tensor], active: pl.Tensor,
    base: pl.Scalar[pl.INT32], vocab: pl.Scalar[pl.INDEX], rows: pl.Scalar[pl.INDEX],
    full: pl.Scalar[pl.INDEX],
) -> tuple[pl.Tensor, pl.Tensor, pl.Tensor]:
    return logits, score, ids


@pl.jit.inline(auto_scope=False)
def local_lm_head(
    hidden: pl.Tensor, weight: pl.Tensor, logits: pl.Tensor, score: pl.Tensor, ids: pl.Tensor,
    base: pl.Scalar[pl.INT32], vocab: pl.constexpr, rows: pl.constexpr,
    full: pl.constexpr, dep: pl.Scalar[pl.TASK_ID], active: pl.Tensor,
):
    """Return one FP32 score and global INT32 token per active row."""
    count = (vocab + VOCAB_TILE - 1) // VOCAB_TILE
    scores = pl.create_tensor([2 * count * M_TILE, PAIR_WORDS], dtype=pl.FP32)
    tokens = pl.create_tensor([2 * count * M_TILE, PAIR_WORDS], dtype=pl.INT32)
    workers = pl.min(count, pl.system.available_cluster_count())
    with pl.spmd(workers, name_hint="lm_vocab_tiles", deps=[dep]) as projected:
        logits, scores, tokens = _lm_tiles(hidden, weight, logits, scores, tokens, active, base, vocab, rows, full)
    ready = projected
    if full != 2:
        with pl.spmd(rows, name_hint="lm_rank_max", deps=[projected]) as folded:
            row = pl.tile.get_block_idx()
            best = pl.read(scores, [row, 0])
            token = pl.read(tokens, [row, 0])
            for block in pl.range(1, 2 * count):
                candidate = pl.read(scores, [block * M_TILE + row, 0])
                new_id = pl.read(tokens, [block * M_TILE + row, 0])
                if candidate > best or (candidate == best and new_id < token):
                    best = candidate
                    token = new_id
            score_row = pl.full([1, PAIR_WORDS], dtype=pl.FP32, value=0.0)
            id_row = pl.full([1, PAIR_WORDS], dtype=pl.INT32, value=0)
            pl.write(score_row, [0, 0], best)
            pl.write(id_row, [0, 0], token)
            score[row : row + 1, :] = score_row
            ids[row : row + 1, :] = id_row
        ready = folded
    return logits, score, ids, ready


@pl.jit(auto_scope=False)
def lm_head_entry(
    hidden: pl.Tensor, weight: pl.Tensor, logits: pl.Out[pl.Tensor], scores: pl.Out[pl.Tensor],
    ids: pl.Out[pl.Tensor], vocab: pl.constexpr, rows: pl.constexpr,
):
    """Compute local vocabulary logits and the deterministic per-row winner."""
    start = pl.system.task_invalid()
    logits, scores, ids, _ = local_lm_head(hidden, weight, logits, scores, ids, 0, vocab, rows, 1, start, ids)
    return logits, scores, ids


def build(g):
    return [
        TensorSpec("hidden", [M_TILE, D], torch.bfloat16),
        TensorSpec("weight", [g.vocab, D], torch.bfloat16),
        TensorSpec("logits", [M_TILE, g.vocab], torch.float32),
        TensorSpec("scores", [g.rows, PAIR_WORDS], torch.float32),
        TensorSpec("ids", [g.rows, PAIR_WORDS], torch.int32),
        ScalarSpec("vocab", torch.int32, g.vocab),
        ScalarSpec("rows", torch.int32, g.rows),
    ]


def check(g):
    from models.deepseek_v4_1_flash_lowlat.collectives import golden_argmax

    x = torch.zeros(g.rows, 64, dtype=torch.bfloat16)
    x[:, 0] = 1
    weight = torch.zeros(VOCAB, 64, dtype=torch.bfloat16)
    weight[g.vocab - 1, 0] = 7
    weight[VOCAB - 1, 0] = 7
    results = [torch.max(x.float() @ part.float().T, dim=-1) for part in weight.chunk(g.tp)]
    scores = torch.stack([r.values for r in results])
    ids = torch.stack([r.indices + i * g.vocab for i, r in enumerate(results)])
    full = (x.float() @ weight.float().T).argmax(-1)
    torch.testing.assert_close(golden_argmax(scores, ids), full)
    assert torch.all(full == g.vocab - 1)


if __name__ == "__main__":
    validate(lm_head_entry, build, check)
