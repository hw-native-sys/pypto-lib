# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exercise pre-bound HOST submissions with rank-specific scheduling keys."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from scripts.v41_dspark_eval.runtime import optimize_host_orch_source


SOURCE = """
def entry(orch, _args, config, *, tensors, callables, sub_ids, _keep, world_size):
    for rank in range(0, world_size, 1):
        task = TaskArgs()
        task.append(tensors['data'][rank])
        for ref in dict.fromkeys(('domain', 'domain')):
            task.append(tensors[ref][rank])
        _keep.append(task)
        _submit_chip(orch, callables['decoder'], task, config, worker=rank)

entry._pypto_distributed_entry = True

def _submit_chip(orch, chip, args, config, **kwargs):
    seed = config.outer_calendar_hash
    config.outer_calendar_hash = seed + args[0]
    try:
        return orch.submit_next_level(chip, args, config, **kwargs)
    finally:
        config.outer_calendar_hash = seed
"""


def execute(source, tasks, orch, config):
    scope = {"TaskArgs": list}
    exec(compile(source, "<sample_host>", "exec"), scope)
    retained = []
    scope["entry"](orch, None, config, tensors={"data": tasks, "domain": list(range(8))},
                   callables={"decoder": 123}, sub_ids={}, _keep=retained, world_size=8)
    return retained


class BoundHostTest(unittest.TestCase):
    def test_group_matches_individual_arguments_and_preserves_calendar(self):
        source, stats = optimize_host_orch_source(SOURCE)
        self.assertTrue(stats["bound_descriptors"])
        self.assertEqual(optimize_host_orch_source(source)[0], source)
        config = SimpleNamespace(outer_calendar_hash=13)
        rows = list(range(8, 16))
        original = Mock()
        expected = execute(SOURCE, rows, original, config)
        self.assertEqual(original.submit_next_level.call_count, 8)
        keys = []

        def submit(handle, args, cfg, *, workers):
            self.assertEqual(handle, 123)
            self.assertEqual(workers, list(range(8)))
            self.assertEqual(args, [[value, rank] for rank, value in enumerate(rows)])
            keys.append(cfg.outer_calendar_hash)

        orch = SimpleNamespace(submit_next_level_group=submit)
        self.assertEqual(execute(source, rows, orch, config), expected)
        execute(source, rows, orch, config)
        rows[-1] += 1
        execute(source, rows, orch, config)
        self.assertEqual(keys[0], keys[1])
        self.assertNotEqual(keys[1], keys[2])
        self.assertEqual(config.outer_calendar_hash, 13)
        orch.submit_next_level_group = Mock(side_effect=ValueError("rejected"))
        with self.assertRaisesRegex(ValueError, "rejected"):
            execute(source, rows, orch, config)
        self.assertEqual(config.outer_calendar_hash, 13)

    def test_rank_bound_must_be_the_world_size(self):
        for bound in ("world_size", "world_size - 1"):
            source = SOURCE.replace("for rank in range(0, world_size, 1):",
                                    f"limit = {bound}\n    for rank in range(0, limit, 1):")
            _, stats = optimize_host_orch_source(source)
            self.assertEqual(stats["optimized"], bound == "world_size")

    def test_do_not_rewrite_other_workers_or_sidecars(self):
        for replacement in ("worker=0", "worker=rank, ccu_bindings=ccu"):
            original = SOURCE.replace("worker=rank", replacement)
            source, stats = optimize_host_orch_source(original)
            self.assertEqual(source, original)
            self.assertFalse(stats["optimized"])
