# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# devices: 1
"""Generate five chained greedy drafts and confidence values from independent MTP logits."""

import pypto.language as pl

from config import DSPARK as S, FLASH as M
from gemm import make_gemm_bf16_native
from lm_head import greedy_sample

D = M.hidden_size
V = M.vocab_size
R = S.markov_rank
STEPS = S.query_rows
CAPACITY = 16
markov_projection = make_gemm_bf16_native(k_subtile=0, weight_k=R, weight_n=V)


@pl.jit(auto_scope=False)
def markov_stage(
    hidden: pl.Tensor[[CAPACITY, D], pl.BF16],
    base_logits: pl.Tensor[[CAPACITY, V], pl.FP32],
    embedding: pl.Tensor[[V, R], pl.BF16],
    head: pl.Tensor[[R, V], pl.BF16, pl.NZ],
    confidence_weight: pl.Tensor[[1, D + R], pl.FP32],
    anchor: pl.Tensor[[8], pl.INT32],
    draft_ids: pl.Out[pl.Tensor[[STEPS, 8], pl.INT32]],
    confidence: pl.Out[pl.Tensor[[STEPS, 8], pl.FP32]],
):
    for step in pl.range(STEPS):
        with pl.scope():
            previous_embedding = pl.create_tensor([CAPACITY, R], dtype=pl.BF16)
            with pl.at(level=pl.Level.CORE_GROUP, name_hint="dspark_markov_lookup"):
                previous = pl.read(anchor, [0])
                if step > 0:
                    previous = pl.read(draft_ids, [step - 1, 0])
                previous_embedding[:, :] = pl.full([CAPACITY, R], dtype=pl.BF16, value=0.0)
                previous_embedding[0:1, :] = embedding[previous:previous + 1, :]
            correction = pl.create_tensor([CAPACITY, V], dtype=pl.FP32)
            markov_projection(previous_embedding, head, correction, 1, R, V, 128, 128, 24,
                              "dspark_markov_projection", 0, 0, 16, 1, 0)
            workers = pl.min(48, pl.system.available_aiv_count())
            for worker in pl.spmd(workers, name_hint="dspark_markov_logits"):
                for column in pl.range(worker * 256, V, workers * 256):
                    base = base_logits[step:step + 1, column:column + 256]
                    delta = correction[0:1, column:column + 256]
                    correction[0:1, column:column + 256] = pl.add(base, delta)
            scores = correction[0:1, :]
            sampled = draft_ids[step:step + 1, :]
            greedy_sample(scores, sampled)
            with pl.at(level=pl.Level.CORE_GROUP, name_hint="dspark_confidence"):
                total = pl.full([1, 8], dtype=pl.FP32, value=0.0)
                broadcast = pl.full([8, 256], dtype=pl.FP32, value=1.0)
                for column in pl.range(0, D, 256):
                    value = pl.cast(hidden[step:step + 1, column:column + 256], pl.FP32)
                    weight = confidence_weight[:, column:column + 256]
                    products = pl.mul(broadcast, pl.mul(value, weight))
                    total = pl.add(total, pl.reshape(pl.row_sum(products), [1, 8]))
                markov = pl.cast(previous_embedding[0:1, :], pl.FP32)
                markov_weight = confidence_weight[:, D:D + R]
                markov_products = pl.mul(broadcast, pl.mul(markov, markov_weight))
                total = pl.add(total, pl.reshape(pl.row_sum(markov_products), [1, 8]))
                denominator = pl.add(pl.exp(pl.mul(total, -1.0)), 1.0)
                probability = pl.div(pl.full([1, 8], dtype=pl.FP32, value=1.0), denominator)
                confidence[step:step + 1, :] = probability
    return draft_ids, confidence


@pl.jit.host
def l3_markov(
    hidden: pl.Tensor[[CAPACITY, D], pl.BF16],
    base_logits: pl.Tensor[[CAPACITY, V], pl.FP32],
    embedding: pl.Tensor[[V, R], pl.BF16],
    head: pl.Tensor[[R, V], pl.BF16, pl.NZ],
    confidence_weight: pl.Tensor[[1, D + R], pl.FP32],
    anchor: pl.Tensor[[8], pl.INT32],
    draft_ids: pl.Out[pl.Tensor[[STEPS, 8], pl.INT32]],
    confidence: pl.Out[pl.Tensor[[STEPS, 8], pl.FP32]],
    owner: pl.Scalar[pl.INT32] = 0,
):
    markov_stage(hidden, base_logits, embedding, head, confidence_weight, anchor,
                 draft_ids, confidence, device=owner)
    return draft_ids, confidence


def golden_markov(hidden, base_logits, embedding, head, confidence_weight, anchor):
    import torch

    previous = int(anchor)
    drafts, confidence = [], []
    for step in range(STEPS):
        e = embedding[previous].float()
        logits = base_logits[step].float() + e @ head.float().t()
        token = int(logits.argmax())
        confidence.append(torch.sigmoid(torch.cat((hidden[step].float(), e)) @ confidence_weight.float().flatten()))
        drafts.append(token)
        previous = token
    return torch.tensor(drafts, dtype=torch.int32), torch.stack(confidence)


def validate(*, sim=False, compile_only=False, device=0):
    import torch
    from golden import TensorSpec, run
    from golden.validation import ratio_allclose
    from quant import pack_bf16_nz

    torch.set_num_threads(8)
    generator = torch.Generator().manual_seed(1017)
    hidden = torch.randn((CAPACITY, D), generator=generator).bfloat16()
    logits = torch.randn((CAPACITY, V), generator=generator) * 5
    embedding = torch.randn((V, R), generator=generator, dtype=torch.bfloat16)
    head = torch.randn((V, R), generator=generator, dtype=torch.bfloat16) * R**-0.5
    confidence_weight = torch.randn((1, D + R), generator=generator) * (D + R)**-0.5
    anchor = torch.full((8,), 11, dtype=torch.int32)
    values = {"hidden": hidden, "base_logits": logits, "embedding": embedding,
              "head": pack_bf16_nz(head.t()), "confidence_weight": confidence_weight, "anchor": anchor,
              "draft_ids": torch.zeros((STEPS, 8), dtype=torch.int32),
              "confidence": torch.zeros((STEPS, 8), dtype=torch.float32)}

    def golden(tensors):
        ids, confidence = golden_markov(hidden, logits, embedding, head, confidence_weight, int(anchor[0]))
        tensors["draft_ids"][:, 0] = ids
        tensors["confidence"].copy_(confidence[:, None].expand(-1, 8))

    def compare_ids(actual, expected, **kwargs):
        return ratio_allclose(atol=0, rtol=0, max_error_ratio=0)(actual[:, 0], expected[:, 0], **kwargs)

    specs = [TensorSpec(name, value.shape, value.dtype, init_value=value) for name, value in values.items()]
    result = run(markov_stage, specs, golden_fn=golden, compile_only=compile_only,
                 config=dict(backend_type="a2a3", execution_mode=sim, device_id=device),
                 compare_fn={"draft_ids": compare_ids, "confidence": ratio_allclose(atol=1e-5, rtol=1e-4)})
    if not result.passed:
        raise RuntimeError(result.error)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--platform", choices=["a2a3"], default="a2a3")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--sim", action="store_true")
    parser.add_argument("-d", "--device", type=int, default=0)
    args = parser.parse_args()
    validate(sim=args.sim, compile_only=args.compile_only, device=args.device)
