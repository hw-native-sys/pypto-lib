# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Capture selected pre-layer HC means in a bounded BF16 feature buffer."""

import pypto.language as pl

from config import FLASH as M, DSPARK as S
from config import LOCAL_T_DYN

TAP_ROWS_DYN = pl.dynamic("DSPARK_TAP_ROWS_DYN")
D = M.hidden_size
HC_MULT = M.hc_mult
TAP_WIDTH = S.tap_width
D_TILE = 256
WORKERS = 48


@pl.jit.inline
def capture_tap(
    hidden: pl.Tensor[[LOCAL_T_DYN, HC_MULT, D], pl.FP32],
    rows: pl.Tensor[[TAP_ROWS_DYN], pl.INT32],
    output: pl.Tensor[[TAP_ROWS_DYN, TAP_WIDTH], pl.BF16],
    slot: pl.Scalar[pl.INDEX],
):
    count = pl.tensor.dim(rows, 0)
    work = count * (D // D_TILE)
    workers = pl.min(pl.min(WORKERS, work), pl.system.available_aiv_count())
    for worker in pl.spmd(workers, name_hint="dspark_target_tap"):
        for tile in pl.range(worker, work, workers):
            row = tile // (D // D_TILE)
            column = tile % (D // D_TILE) * D_TILE
            source = pl.read(rows, [row])
            if source >= 0:
                value = pl.slice(hidden, [1, HC_MULT, D_TILE], [source, 0, column])
                streams = pl.reshape(value, [HC_MULT, D_TILE])
                mean = pl.mul(pl.col_sum(streams), 1.0 / HC_MULT)
                output[row:row + 1, slot * D + column:slot * D + column + D_TILE] = pl.cast(mean, pl.BF16, mode="rint")
    return output


def golden_capture(hidden, rows, output, slot):
    valid = rows >= 0
    output[valid, slot * D:(slot + 1) * D] = hidden[rows[valid].long()].float().mean(1).bfloat16()


def validate():
    import argparse
    import torch
    from golden import TensorSpec, run

    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--platform", choices=["a2a3"], default="a2a3")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--sim", action="store_true")
    parser.add_argument("-d", "--device", type=int, default=0)
    args = parser.parse_args()
    generator = torch.Generator().manual_seed(1017)
    hidden = torch.randn((16, HC_MULT, D), generator=generator)
    hidden[:, 1] += 3
    rows = torch.tensor([5, -1, 0, 15, 2, 7, -1, 3], dtype=torch.int32)
    initial = torch.randn((8, TAP_WIDTH), generator=generator).bfloat16()

    @pl.jit
    def entry(
        hidden: pl.Tensor[[16, HC_MULT, D], pl.FP32],
        rows: pl.Tensor[[8], pl.INT32],
        output: pl.InOut[pl.Tensor[[8, TAP_WIDTH], pl.BF16]],
    ):
        capture_tap(hidden, rows, output, 0)
        capture_tap(hidden, rows, output, 1)
        capture_tap(hidden, rows, output, 2)
        return output

    def golden(values):
        for slot in range(3):
            golden_capture(values["hidden"], values["rows"], values["output"], slot)

    specs = [TensorSpec("hidden", hidden.shape, hidden.dtype, init_value=hidden),
             TensorSpec("rows", rows.shape, rows.dtype, init_value=rows),
             TensorSpec("output", initial.shape, initial.dtype, init_value=initial)]
    result = run(entry, specs, golden_fn=golden, compile_only=args.compile_only,
                 config=dict(backend_type="a2a3", execution_mode=args.sim, device_id=args.device), rtol=0, atol=0)
    if not result.passed:
        raise RuntimeError(result.error)


if __name__ == "__main__":
    validate()
