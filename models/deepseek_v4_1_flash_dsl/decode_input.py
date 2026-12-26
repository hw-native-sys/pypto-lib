# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Initialize the four L0 residual streams and normalize the first attention input."""

import pypto.language as pl
import torch
from golden import TensorSpec, ratio_allclose

from models.deepseek_v4_1_flash_dsl.config import HIDDEN, RMS_EPS, STREAMS, VOCAB_SIZE
from models.deepseek_v4_1_flash_dsl.rmsnorm import rms_norm

ROWS = pl.dynamic("EMBEDDING_ROWS")


@pl.jit
def decode_input(
    token_id: pl.Tensor[[1], pl.INT32],
    table: pl.Tensor[[ROWS, HIDDEN], pl.BF16],
    norm_weight: pl.Tensor[[1, HIDDEN], pl.BF16],
    residual: pl.Out[pl.Tensor[[STREAMS, HIDDEN], pl.BF16]],
    normalized: pl.Out[pl.Tensor[[1, HIDDEN], pl.BF16]],
):
    table.bind_dynamic(0, ROWS)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="decode_embedding"):
        row = pl.cast(pl.read(token_id, [0]), pl.INDEX)
        embedding = table[row : row + 1, :]
        for stream in pl.range(STREAMS):
            residual[stream : stream + 1, :] = embedding

    # The initial pre-mix selects stream zero.
    rms_norm(residual[0:1, :], norm_weight, normalized)
    return residual, normalized


def golden_input(tensors: dict[str, torch.Tensor]) -> None:
    embedding = torch.nn.functional.embedding(tensors["token_id"], tensors["table"])
    tensors["residual"].copy_(embedding.expand(STREAMS, -1))
    unit = torch.nn.functional.rms_norm(embedding.float(), (HIDDEN,), eps=RMS_EPS)
    tensors["normalized"].copy_(unit * tensors["norm_weight"].float())


def build_specs(rows: int, token: int) -> list[TensorSpec]:
    if not 0 <= token < rows <= VOCAB_SIZE:
        raise ValueError("The token ID must index a row of the embedding table")

    def make_table():
        generator = torch.Generator().manual_seed(41)
        table = torch.randn(rows, HIDDEN, dtype=torch.bfloat16, generator=generator)
        table[0].mul_(1e-3)
        return table

    weight = torch.linspace(0.5, 1.5, HIDDEN).reshape(1, HIDDEN)
    return [
        TensorSpec("token_id", [1], torch.int32, init_value=token),
        TensorSpec("table", [rows, HIDDEN], torch.bfloat16, init_value=make_table),
        TensorSpec("norm_weight", [1, HIDDEN], torch.bfloat16, init_value=weight),
        TensorSpec("residual", [STREAMS, HIDDEN], torch.bfloat16),
        TensorSpec("normalized", [1, HIDDEN], torch.bfloat16),
    ]


if __name__ == "__main__":
    from validation import operator_parser, run_operator

    parser = operator_parser(__doc__)
    parser.add_argument("--full-vocab", action="store_true", help="Use all 129,280 embedding rows")
    args = parser.parse_args()
    rows = VOCAB_SIZE if args.full_vocab else 32
    cases = ((f"token {token}", build_specs(rows, token)) for token in (0, rows - 1))
    checks = {"normalized": ratio_allclose(rtol=0.008, atol=1e-6, max_error_ratio=0)}
    run_operator(args, decode_input, golden_input, cases, compare_fn=checks)
