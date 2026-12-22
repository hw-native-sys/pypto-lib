# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exercise pre-bound HOST submissions with rank-specific scheduling keys."""

import ast
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from scripts.v41_dspark_eval import runtime, weight_cache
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

    def test_explicit_calendar_group_includes_all_ranks(self):
        keyed = SOURCE.replace("worker=rank)", "worker=rank, outer_calendar_hash=tensors['data'][rank])")
        keyed = keyed.replace("seed + args[0]", "kwargs.pop('outer_calendar_hash')")
        source, stats = optimize_host_orch_source(keyed)
        self.assertTrue(stats["optimized"])
        keys = []
        orch = SimpleNamespace(
            submit_next_level_group=lambda _, _args, cfg, **kw: keys.append(cfg.outer_calendar_hash)
        )
        config = SimpleNamespace(outer_calendar_hash=37)
        for last in (7, 7, 9):
            execute(source, [*range(7), last], orch, config)
            self.assertEqual(config.outer_calendar_hash, 37)
        self.assertEqual(keys[0], keys[1])
        self.assertNotEqual(keys[0], keys[2])


class CountAdapterTest(unittest.TestCase):
    def test_selected_count_signature(self):
        entry = Path(runtime.__file__).with_name("entries.py").read_bytes()
        old = b"moe_num_tokens: pl.Tensor, attention_num_tokens: pl.Tensor"
        new = b"local_moe_tokens: pl.Scalar[pl.INT32], attention_count: pl.Scalar[pl.INT32], group_rows: pl.Scalar[pl.INT32]"

        def adapt(params):
            model = b"def _decode_fwd_dspark_body(shared_w3_scale, " + params + b", final_norm_weight): pass"
            return runtime._adapt_count_abi(entry, model)

        self.assertEqual(adapt(old), entry)
        with self.assertRaisesRegex(ValueError, "token-count ABI"):
            adapt(new.replace(b"pl.INT32", b"pl.INT64"))
        with self.assertRaisesRegex(ValueError, "token-count ABI"):
            adapt(new.replace(b"group_rows", b"unknown"))
        tree = ast.parse(adapt(new))
        functions = {x.name: x for x in tree.body if isinstance(x, ast.FunctionDef)}
        host = functions["l3_decode_fwd_dspark_eval"]
        chip = functions["l2_decode_fwd_dspark_eval"]
        orig = next(n for n in ast.parse(entry).body if isinstance(n, ast.FunctionDef) and n.name == host.name)
        self.assertEqual(ast.dump(host.args), ast.dump(orig.args))
        names = [p.arg for p in chip.args.args]
        i = names.index("shared_w3_scale") + 1
        counts = ["local_moe_tokens", "attention_count", "group_rows"]
        self.assertEqual(names[i:i+3], counts)
        call = next(n for n in ast.walk(host) if isinstance(n, ast.Call) and ast.unparse(n.func) == chip.name)
        self.assertEqual(len(call.args), len(names))
        self.assertEqual([ast.unparse(a) for a in call.args[i:i+3]], counts)
        self.assertEqual([k.arg for k in call.keywords], ["worker", "outer_calendar_hash"])
        body = next(n for n in ast.walk(chip) if isinstance(n, ast.Call) and ast.unparse(n.func) == "_decode_fwd_dspark_body")
        self.assertEqual([ast.unparse(a) for a in body.args[i:i+3]], counts)

        # Exercise the scalar prefix in isolation for idle and uneven TP peers.
        loop = next(n for n in host.body if isinstance(n, ast.For))
        index = next(i for i, stmt in enumerate(loop.body) if ast.unparse(stmt).startswith("local_moe_tokens ="))
        prefix = compile(ast.Module(body=loop.body[index:-1], type_ignores=[]), "<counts>", "exec")
        pl = SimpleNamespace(read=lambda x, ix: x[ix[0]], unroll=range, cast=lambda x, _: x, max=max, INT64=64)
        attention = [0, 0, 4, 12, 0, 24, 32, 8]
        moe = list(reversed(attention))
        for tp in (1, 2, 4, 8):
            for rank in range(8):
                args = dict(pl=pl, LM_HEAD_TP_SIZE=tp, DECODE_BATCH=8, PADDED_ROWS=32, rank=rank,
                            moe_num_tokens=moe, attention_num_tokens=attention)
                exec(prefix, args)
                base = rank // tp * tp
                group = max(1, *attention[base:base + tp])
                self.assertEqual([args[key] for key in counts], [moe[rank], attention[rank], group])
                self.assertEqual(args["bucket"], ((attention[rank] * 33 + moe[rank]) * 33 + group) * 9 + 8)

    def test_fixed_source_is_literal(self):
        with patch.dict(os.environ, V41_EVAL_VERSION_MODE="fixed"):
            self.assertEqual(runtime._entry_source(), Path(runtime.__file__).with_name("entries.py").read_bytes())

    def test_weight_admission_is_directional_and_keeps_contract_checks(self):
        for routed, producer, consumer in (
            (False, weight_cache._SHARED_4C1CEBCC, weight_cache._SHARED_E269E776),
            (True, weight_cache._ROUTED_5623019E, weight_cache._ROUTED_E269E776),
        ):
            old = dict(abi=1, layout=producer, pypto_serving="tested", world_size=8)
            new = dict(old, layout=consumer)
            self.assertTrue(weight_cache._compatible_contract(old, new, routed=routed))
            self.assertFalse(weight_cache._compatible_contract(new, old, routed=routed))
            self.assertFalse(weight_cache._compatible_contract(old, new, routed=not routed))
            for key in old:
                changed = {key: "unexpected"}
                self.assertFalse(weight_cache._compatible_contract({**old, **changed}, new, routed=routed))
                self.assertFalse(weight_cache._compatible_contract(old, {**new, **changed}, routed=routed))
