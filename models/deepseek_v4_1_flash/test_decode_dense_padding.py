# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check A5 dense FP4 Decode logits for 32 active rows in capacities 32 and 64.

Prepare on a build host with --prepare-only, execute the prepared artifact on A5
with --runtime-dir DIR --device N, then validate off device with --check DIR.
"""

import argparse
import os
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pypto.language as pl
import torch
from golden import TensorSpec, run
from pypto.ir import DistributedConfig

from indexer_ops import _paged_dense_candidate_score, _paged_dense_prepare, _paged_dense_score, index_q_postprocess
from quant import pack_fused_index_cache

ACTIVE, PADDED, HISTORY = 32, 64, 1024
C1A_PAGE, C2A_PAGE = 128, 64
C1A_PAGES, C2A_PAGES = HISTORY // C1A_PAGE, HISTORY // C2A_PAGE


@pl.jit.inline(auto_scope=False)
def _dense_pass(
    qb: pl.Tensor, cos: pl.Tensor, sin: pl.Tensor, weights: pl.Tensor, lens: pl.Tensor, ids: pl.Tensor,
    cache1: pl.Tensor, table1: pl.Tensor, cache2: pl.Tensor, table2: pl.Tensor,
    logits1: pl.Tensor, logits2: pl.Tensor, capacity: pl.constexpr,
):
    q = pl.create_tensor([capacity, 2048], dtype=pl.UINT8)
    sf = pl.create_tensor([2 * capacity * 32, 2], dtype=pl.FP8E8M0)
    index_q_postprocess(qb, cos, sin, q, sf, ACTIVE, 4096)

    # C1A also publishes candidate scores. The flat schedule selects this ABI.
    schedule1 = pl.create_tensor([66], dtype=pl.INT32)
    with pl.spmd(1, name_hint="prepare_c1a") as prepared1:
        _paged_dense_prepare(lens, ids, schedule1, ACTIVE)
    scores = pl.create_tensor([capacity, 512], dtype=pl.BF16)
    counts = pl.create_tensor([capacity], dtype=pl.INT32)
    with pl.spmd(32, name_hint="score_c1a", deps=[prepared1]):
        _paged_dense_candidate_score(
            q, sf, cache1, weights, lens, table1, ids, schedule1, logits1, scores, counts,
            ACTIVE, C1A_PAGES, C1A_PAGE * 68, C1A_PAGE,
        )

    schedule2 = pl.create_tensor([33, 2], dtype=pl.INT32)
    with pl.spmd(1, name_hint="prepare_c2a") as prepared2:
        _paged_dense_prepare(lens, ids, schedule2, ACTIVE)
    with pl.spmd(32, name_hint="score_c2a", deps=[prepared2]):
        logits2 = _paged_dense_score(
            q, sf, cache2, weights, lens, table2, ids, schedule2, logits2,
            ACTIVE, C2A_PAGES, C2A_PAGE * 68, C2A_PAGE,
        )
    return logits1, logits2


@pl.jit
def decode_dense_padding(
    qb: pl.Tensor[[PADDED, 4096], pl.BF16], cos: pl.Tensor[[PADDED, 32], pl.FP32],
    sin: pl.Tensor[[PADDED, 32], pl.FP32], weights: pl.Tensor[[PADDED, 32], pl.BF16],
    lens: pl.Tensor[[PADDED], pl.INT32], ids: pl.Tensor[[PADDED], pl.INT32],
    cache1: pl.Tensor[[HISTORY * 68], pl.UINT8], table1: pl.Tensor[[PADDED * C1A_PAGES], pl.INT32],
    cache2: pl.Tensor[[HISTORY * 68], pl.UINT8], table2: pl.Tensor[[PADDED * C2A_PAGES], pl.INT32],
    c1a: pl.Out[pl.Tensor[[ACTIVE, HISTORY], pl.BF16]], c2a: pl.Out[pl.Tensor[[ACTIVE, HISTORY], pl.BF16]],
    c1a_pad: pl.Out[pl.Tensor[[PADDED, HISTORY], pl.BF16]], c2a_pad: pl.Out[pl.Tensor[[PADDED, HISTORY], pl.BF16]],
):
    c1a, c2a = _dense_pass(
        qb, cos, sin, weights, lens, ids, cache1, table1, cache2, table2, c1a, c2a, ACTIVE,
    )
    c1a_pad, c2a_pad = _dense_pass(
        qb, cos, sin, weights, lens, ids, cache1, table1, cache2, table2, c1a_pad, c2a_pad, PADDED,
    )
    return c1a, c2a, c1a_pad, c2a_pad


def query():
    # One head has four groups with exactly representable FP4 scales 1/4, 1/2, 1 and 2.
    head = torch.tensor([1, 3, 4, 8]).repeat_interleave(32)
    return ((1 + torch.arange(PADDED)[:, None] % 2) * head.repeat(32)).bfloat16()


def cache(page):
    # E2M1 payload 1 with alternating UE8M0 scales 1 and 2.
    data = torch.full((HISTORY // page, page, 1, 64), 0x22, dtype=torch.uint8)
    scales = (127 + torch.arange(HISTORY) % 2).byte().reshape(-1, page, 1, 1).expand(-1, -1, 1, 4)
    return pack_fused_index_cache(data, scales).flatten()


def specs():
    return [
        TensorSpec("qb", [PADDED, 4096], torch.bfloat16, init_value=query),
        TensorSpec("cos", [PADDED, 32], torch.float32, init_value=1),
        TensorSpec("sin", [PADDED, 32], torch.float32, init_value=0),
        TensorSpec("weights", [PADDED, 32], torch.bfloat16, init_value=1),
        TensorSpec("lens", [PADDED], torch.int32, init_value=HISTORY),
        TensorSpec("ids", [PADDED], torch.int32, init_value=lambda: torch.arange(PADDED, dtype=torch.int32)),
        TensorSpec("cache1", [HISTORY * 68], torch.uint8, init_value=lambda: cache(C1A_PAGE)),
        TensorSpec("table1", [PADDED * C1A_PAGES], torch.int32,
                   init_value=lambda: torch.arange(C1A_PAGES, dtype=torch.int32).repeat(PADDED)),
        TensorSpec("cache2", [HISTORY * 68], torch.uint8, init_value=lambda: cache(C2A_PAGE)),
        TensorSpec("table2", [PADDED * C2A_PAGES], torch.int32,
                   init_value=lambda: torch.arange(C2A_PAGES, dtype=torch.int32).repeat(PADDED)),
        TensorSpec("c1a", [ACTIVE, HISTORY], torch.bfloat16),
        TensorSpec("c2a", [ACTIVE, HISTORY], torch.bfloat16),
        TensorSpec("c1a_pad", [PADDED, HISTORY], torch.bfloat16),
        TensorSpec("c2a_pad", [PADDED, HISTORY], torch.bfloat16),
    ]


def check(directory):
    # 32 heads, 32 lanes per group, identity RoPE, and unit head weights.
    expected = 32 * 32 * (1 + 3 + 4 + 8) * (1 + torch.arange(ACTIVE)[:, None] % 2)
    expected = (expected * (1 + torch.arange(HISTORY) % 2)).bfloat16()
    for name in ("c1a", "c2a"):
        plain = torch.load(directory / "actuals" / f"{name}.pt", weights_only=True)
        padded = torch.load(directory / "actuals" / f"{name}_pad.pt", weights_only=True)
        torch.testing.assert_close(plain, expected, rtol=0, atol=0)
        torch.testing.assert_close(padded[:ACTIVE], plain, rtol=0, atol=0)
        print(f"PASS {name}: {plain.numel()} live logits agree with padded execution and analytic values")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--runtime-dir", type=Path)
    mode.add_argument("--check", type=Path)
    parser.add_argument("--device", type=int, default=int(os.getenv("TASK_DEVICE", "0")))
    args = parser.parse_args()
    if args.check:
        check(args.check)
        return
    config = dict(backend_type="a5", execution_mode=False,
                  distributed_config=DistributedConfig(device_ids=[args.device], num_sub_workers=0))
    common = dict(specs=specs(), config=config, golden_fn=None, a5_default_runtime="host_build_graph")
    os.environ["PYPTO_BENCH"] = "0"
    if args.prepare_only:
        result = run(fn=decode_dense_padding, prepare_only=True, save_data=True, **common)
    else:
        os.environ["PYPTO_DUMP_ACTUALS"] = str(args.runtime_dir / "actuals")
        result = run(fn=None, runtime_dir=str(args.runtime_dir), golden_data=str(args.runtime_dir / "data"), **common)
    if not result.passed:
        raise SystemExit(result.error or "A5 dense padding test failed")
    if args.prepare_only:
        print(f"Prepared artifact: {Path(result.work_dir).resolve()}", flush=True)


if __name__ == "__main__":
    main()
