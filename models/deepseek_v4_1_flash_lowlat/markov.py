# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# ci: no-sim
"""Distributed vocabulary-sharded DSpark recurrence."""

import pypto.language as pl
import pypto.language.distributed as pld
import torch
from golden import ScalarSpec, TensorSpec
from pypto.runtime import pto_isa_include_dir

from models.deepseek_v4_1_flash_lowlat.collectives import LANES, publish_argmax, reduce_argmax
from models.deepseek_v4_1_flash_lowlat.config import D, DSPARK_MARKOV_RANK, DSPARK_SPEC_TOKENS, VOCAB
from models.deepseek_v4_1_flash_lowlat.decode_shapes import M_TILE, SIGNAL_WORDS
from models.deepseek_v4_1_flash_lowlat.lm_head import PAIR_WORDS, VOCAB_TILE
from models.deepseek_v4_1_flash_lowlat.projection import KERNELS
from models.deepseek_v4_1_flash_lowlat.validation import validate

MARKOV_SOURCE = KERNELS / "markov_score.cpp"
CONF_TILE = 256


@pl.jit.extern(core_type="mixed", aic_source=MARKOV_SOURCE, aiv_source=MARKOV_SOURCE, dual_aiv_dispatch=True,
               include_dirs=(pto_isa_include_dir(),))
def _score(
    emb: pl.Tensor, w2: pl.Tensor, logits: pl.Tensor, scores: pl.Out[pl.Tensor], ids: pl.Out[pl.Tensor],
    enabled: pl.Tensor, base: pl.Scalar[pl.INT32], vocab: pl.Scalar[pl.INDEX], step: pl.Scalar[pl.INDEX],
) -> tuple[pl.Tensor, pl.Tensor]:
    return scores, ids


@pl.jit.inline(auto_scope=False)
def markov_sample(
    logits: pl.Tensor, hidden: pl.Tensor, anchor: pl.Tensor, enabled: pl.Tensor,
    w1: pl.Tensor, w2: pl.Tensor, confidence_weight: pl.Tensor, epoch: pl.Tensor,
    drafts: pl.Tensor, confidence: pl.Tensor, pairs: pld.DistributedTensor, signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], tp: pl.constexpr, vocab: pl.constexpr, offset: pl.Scalar[pl.INDEX],
):
    tiles = (vocab + VOCAB_TILE - 1) // VOCAB_TILE
    workers = pl.min(tiles, pl.system.available_cluster_count())
    previous = anchor
    global_base = pl.cast(rank * vocab, pl.INT32)
    for step in pl.range(DSPARK_SPEC_TOKENS):
        emb = pl.create_tensor([M_TILE, DSPARK_MARKOV_RANK], dtype=pl.BF16)
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="markov_previous") as looked_up:
            prev_id = pl.max(0, pl.min(VOCAB - 1, pl.read(previous, [0, 0])))
            if pl.read(enabled, [0]) == 1:
                emb[0:1, :] = w1[prev_id : prev_id + 1, :]
            else:
                zero = pl.full([1, DSPARK_MARKOV_RANK], dtype=pl.FP32, value=0.0)
                emb[0:1, :] = pl.cast(zero, pl.BF16)
            zero_tail = pl.full([M_TILE - 1, DSPARK_MARKOV_RANK], dtype=pl.FP32, value=0.0)
            emb[1:M_TILE, :] = pl.cast(zero_tail, pl.BF16)

        with pl.at(level=pl.Level.CORE_GROUP, name_hint="markov_confidence", deps=[looked_up]):
            prob = pl.cast(0.0, pl.FP32)
            if pl.read(enabled, [0]) == 1:
                product = pl.mul(pl.cast(emb[0:1, :], pl.FP32), confidence_weight[:, D:])
                for col in pl.range(0, D, CONF_TILE):
                    f = pl.cast(hidden[step : step + 1, col : col + CONF_TILE], pl.FP32)
                    w = confidence_weight[:, col : col + CONF_TILE]
                    product = pl.add(product, pl.mul(f, w))
                sums = pl.col_sum(pl.reshape(product, [CONF_TILE // 8, 8]))
                total = pl.cast(0.0, pl.FP32)
                for lane in pl.unroll(8):
                    total = total + pl.read(sums, [0, lane])
                values = pl.add(pl.full([1, 8], dtype=pl.FP32, value=0.0), -total)
                prob = pl.read(pl.recip(pl.add(pl.exp(values), 1.0)), [0, 0])
            pl.write(confidence, [step, 0], prob)

        scores = pl.create_tensor([2 * tiles, PAIR_WORDS], dtype=pl.FP32)
        ids = pl.create_tensor([2 * tiles, PAIR_WORDS], dtype=pl.INT32)
        with pl.spmd(workers, name_hint="markov_dual_aiv_vocab", deps=[looked_up], allow_early_resolve=True) as scored:
            scores, ids = _score(emb, w2, logits, scores, ids,
                                 enabled, global_base, vocab, step)
        score = pl.create_tensor([1, PAIR_WORDS], dtype=pl.FP32)
        token = pl.create_tensor([1, PAIR_WORDS], dtype=pl.INT32)
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="markov_rank_argmax", deps=[scored],
                   allow_early_resolve=True) as local:
            best = pl.cast(0.0, pl.FP32)
            best_id = pl.cast(rank * vocab, pl.INT32)
            if pl.read(enabled, [0]) == 1:
                best = pl.read(scores, [0, 0])
                best_id = pl.read(ids, [0, 0])
                for item in pl.range(1, 2 * tiles):
                    candidate = pl.read(scores, [item, 0])
                    candidate_id = pl.read(ids, [item, 0])
                    if candidate > best or (candidate == best and candidate_id < best_id):
                        best = candidate
                        best_id = candidate_id
            pl.write(score, [0, 0], best)
            pl.write(token, [0, 0], best_id)
        next_id = pl.create_tensor([1, PAIR_WORDS], dtype=pl.INT32)
        sent = publish_argmax(score, token, pairs, signal, rank, epoch, tp, 1, local, offset + step)
        next_id = reduce_argmax(score, token, pairs, signal, next_id, rank, epoch, tp, 1, sent, offset + step)
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="markov_store_winner"):
            pl.write(drafts, [step, 0], pl.read(next_id, [0, 0]))
        previous = next_id
    return drafts, confidence


@pl.jit(auto_scope=False)
def markov_rank(
    logits: pl.Tensor, hidden: pl.Tensor, anchor: pl.Tensor, enabled: pl.Tensor,
    w1: pl.Tensor, w2: pl.Tensor, confidence_weight: pl.Tensor, epoch: pl.Tensor,
    drafts: pl.Out[pl.Tensor], confidence: pl.Out[pl.Tensor],
    pairs: pld.DistributedTensor, signal: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], tp: pl.constexpr, vocab: pl.constexpr,
):
    return markov_sample(logits, hidden, anchor, enabled, w1, w2, confidence_weight, epoch,
                         drafts, confidence, pairs, signal, rank, tp, vocab, 0)


@pl.jit.host
def markov_entry(
    logits: pl.Tensor, hidden: pl.Tensor, anchor: pl.Tensor, enabled: pl.Tensor,
    w1: pl.Tensor, w2: pl.Tensor, confidence_weight: pl.Tensor, epoch: pl.Tensor,
    drafts: pl.Out[pl.Tensor], confidence: pl.Out[pl.Tensor], tp: pl.constexpr, vocab: pl.constexpr,
):
    """Bind two retained score-pair lanes for the five Markov steps."""
    pair_window = pld.alloc_window_buffer([LANES * tp, PAIR_WORDS], dtype=pl.INT32)
    ready_window = pld.alloc_window_buffer([LANES * 2 * tp, SIGNAL_WORDS], dtype=pl.INT32)
    for rank in pl.range(pld.world_size()):
        pairs = pld.window(pair_window, [LANES * tp, PAIR_WORDS], dtype=pl.INT32)
        signal = pld.window(ready_window, [LANES * 2 * tp, SIGNAL_WORDS], dtype=pl.INT32)
        markov_rank(logits[rank], hidden[rank], anchor[rank], enabled[rank], w1[rank], w2[rank], confidence_weight[rank],
                    epoch[rank], drafts[rank], confidence[rank], pairs, signal, rank, tp, vocab, device=rank)
    return drafts, confidence


def build(g):
    f32, bf, i32 = torch.float32, torch.bfloat16, torch.int32
    tensors = (
        ("logits", (DSPARK_SPEC_TOKENS, g.vocab), f32), ("hidden", (M_TILE, D), bf),
        ("anchor", (1, PAIR_WORDS), i32), ("enabled", (1,), i32),
        ("w1", (VOCAB, DSPARK_MARKOV_RANK), bf), ("w2", (g.vocab, DSPARK_MARKOV_RANK), bf),
        ("confidence_weight", (1, D + DSPARK_MARKOV_RANK), f32), ("epoch", (1,), i32),
        ("drafts", (DSPARK_SPEC_TOKENS, PAIR_WORDS), i32), ("confidence", (DSPARK_SPEC_TOKENS, 8), f32),
    )
    return [*(TensorSpec(name, (g.tp, *shape), dtype) for name, shape, dtype in tensors),
            ScalarSpec("tp", i32, g.tp), ScalarSpec("vocab", i32, g.vocab)]


def golden_markov(logits, anchor, w1, w2, hidden, weight, tp, *, batched=False):
    """Run the global recurrence over contiguous local vocabularies."""
    prev = anchor
    vocab = logits.shape[-1] // tp
    factors = w2.float().split(vocab)
    shards = logits.split(vocab, dim=-1)
    tokens = []
    confidence = []
    for step, row in enumerate(hidden.float()):
        emb = w1[prev].float()
        if batched:
            prev = (logits[step] + factors[0] @ emb).argmax().item()
        else:
            local = [(shard[step] + w @ emb).max(dim=0) for shard, w in zip(shards, factors, strict=True)]
            winner = max(range(tp), key=lambda rank: local[rank][0].item())
            prev = winner * vocab + local[winner][1].item()
        tokens.append(prev)
        confidence.append(torch.sigmoid(torch.cat((row, emb)) @ weight.float().T).item())
    return torch.tensor(tokens), torch.tensor(confidence)


def check(g):
    generator = torch.Generator().manual_seed(325)
    logits = torch.full((DSPARK_SPEC_TOKENS, VOCAB), -10.0)
    w1 = torch.zeros(VOCAB, DSPARK_MARKOV_RANK, dtype=torch.bfloat16)
    w2 = torch.zeros_like(w1)
    hidden = torch.randn(DSPARK_SPEC_TOKENS, 64, generator=generator).bfloat16()
    weight = torch.randn(1, 64 + DSPARK_MARKOV_RANK, generator=generator) / 32
    expected = [g.vocab - 1, VOCAB - 1, g.vocab // 2, 9, 0]
    anchor = 17
    for step, (prev, token) in enumerate(zip([anchor, *expected], expected, strict=False)):
        w1[prev, step] = step + 1
        w2[token, step] = 2
        logits[step, token] = 0.0
    if g.tp > 1:
        w2[g.vocab, 0] = 2
        logits[0, g.vocab] = 0
    ids, confidence = golden_markov(logits, anchor, w1, w2, hidden, weight, g.tp)
    ref, ref_conf = golden_markov(logits, anchor, w1, w2, hidden, weight, 1, batched=True)
    assert ids.tolist() == expected
    torch.testing.assert_close(ids, ref, atol=0, rtol=0)
    torch.testing.assert_close(confidence, ref_conf, atol=0, rtol=0)


if __name__ == "__main__":
    validate(markov_entry, build, check, distributed=True)
