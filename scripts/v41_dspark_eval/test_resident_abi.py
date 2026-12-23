# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check rank-array specialization without a compiler or a device."""

from __future__ import annotations

import ast
import inspect
from types import SimpleNamespace
from unittest.mock import MagicMock
import unittest

from scripts.v41_dspark_eval.resident_abi import as_rank_arrays


pl, pld, rows, chip = (MagicMock() for _ in range(4))


def _host(fn):
    return SimpleNamespace(_func=fn)


@_host
def _entry(
    weights: pl.Tensor[[8, 32, 64], pl.BF16, pl.NZ],
    cache: pl.InOut[pl.Tensor[[8, rows, 64], pl.BF16]],
    feedback: pl.Out[pl.Tensor[[8, rows], pl.INT32]],
    table: pld.DistributedTensor[[128, 32], pl.UINT8],
):
    cache.bind_dynamic(1, rows)
    feedback.bind_dynamic(1, rows)
    for rank in pl.range(pld.world_size()):
        chip(weights[rank], cache[rank], feedback[rank], table, worker=rank, outer_calendar_hash=123)


class ResidentAbiTests(unittest.TestCase):
    def test_group_keeps_local_shape_layout_direction_and_host_bindings(self):
        result = as_rank_arrays(_entry, {"feedback"})
        source = ast.parse(inspect.getsource(result._func)).body[0]
        self.assertEqual([ast.unparse(arg.annotation) for arg in source.args.args], [
            "pl.Array[8, pl.Tensor[[32, 64], pl.BF16, pl.NZ]]",
            "pl.InOut[pl.Array[8, pl.Tensor[[rows, 64], pl.BF16]]]",
            "pl.Out[pl.Tensor[[8, rows], pl.INT32]]",
            "pld.DistributedTensor[[128, 32], pl.UINT8]",
        ])
        self.assertEqual(len(source.body), 3)
        self.assertEqual(ast.unparse(source.body[0]), "cache.bind_dynamic(0, rows)")
        self.assertEqual(ast.unparse(source.body[1]), "feedback.bind_dynamic(1, rows)")
        group = source.body[2]
        self.assertEqual(ast.unparse(group.items[0].context_expr), "pld.spmd(8)")
        self.assertEqual(ast.unparse(group.body[0]), "rank = pld.rank_idx()")
        self.assertEqual(ast.unparse(group.body[1]),
                         "chip(weights[rank], cache[rank], feedback[rank], table, outer_calendar_hash=123)")

    def test_rank_specific_dispatch_keeps_worker_selection(self):
        entry = as_rank_arrays(_entry, {"feedback"}, group=False)
        tree = ast.parse(inspect.getsource(entry._func))
        self.assertIn("worker=rank", ast.unparse(tree))
        self.assertIsInstance(tree.body[0].body[-1], ast.For)
