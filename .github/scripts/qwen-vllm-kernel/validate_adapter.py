# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check Kernel staging and capture replay ownership on CPU before device allocation."""

import gc
import weakref
from types import SimpleNamespace
from unittest import TestCase, main

import torch
from kernel_io import ReplayCounter, stage_inputs

BATCH = 16


class AdapterValidation(TestCase):
    def _backend(self):
        return SimpleNamespace(values={
            "sampled_ids_in": torch.zeros((BATCH, 16), dtype=torch.int32),
            "seq_lens": torch.zeros(BATCH, dtype=torch.int32),
            "slot_mapping": torch.zeros(BATCH, dtype=torch.int32),
            "block_table": torch.full((BATCH * 32,), -777, dtype=torch.int32),
        })

    def test_staging_defines_every_column_across_width_changes(self):
        backend = self._backend()
        addresses = {name: value.data_ptr() for name, value in backend.values.items()}
        for step, width in enumerate((0, 1, 26, 27, 28, 31, 32, 1, 32, 0, 32, 3, 32)):
            with self.subTest(width=width, step=step):
                source = (torch.arange(BATCH * width * 2, dtype=torch.int32) + step).view(BATCH, width * 2)[:, ::2]
                ids = torch.arange(BATCH * 2, dtype=torch.int64)[::2] + step
                metadata = SimpleNamespace(
                    block_tables=source, seq_lens=ids + 127, slot_mapping=ids + 256,
                )
                backend.values["block_table"].fill_(-777)
                table = stage_inputs(backend.values, ids, metadata)
                expected = torch.full_like(table, -1)
                expected[:, :width].copy_(source)
                self.assertTrue(torch.equal(table, expected))
                self.assertTrue(torch.equal(backend.values["sampled_ids_in"][:, 0], ids.to(torch.int32)))
                self.assertTrue(torch.equal(backend.values["seq_lens"], metadata.seq_lens.to(torch.int32)))
                self.assertTrue(torch.equal(backend.values["slot_mapping"], metadata.slot_mapping.to(torch.int32)))
                self.assertEqual(addresses, {name: value.data_ptr() for name, value in backend.values.items()})

    def test_invalid_staging_shape_preserves_buffers(self):
        backend = self._backend()
        cases = (((15,), (16, 32)), ((16,), (15, 32)), ((16,), (16,)), ((16,), (16, 33)), ((16, 1), (16, 32)))
        for id_shape, shape in cases:
            with self.subTest(id_shape=id_shape, shape=shape):
                before = {name: value.clone() for name, value in backend.values.items()}
                metadata = SimpleNamespace(block_tables=torch.zeros(shape))
                with self.assertRaises(ValueError):
                    stage_inputs(backend.values, torch.zeros(id_shape), metadata)
                self.assertTrue(all(torch.equal(before[name], value) for name, value in backend.values.items()))

    def test_counter_preserves_result_exception_and_close_ownership(self):
        result = object()
        native = lambda: result
        graph = SimpleNamespace(replay=native)
        counter = ReplayCounter(graph)
        self.assertIs(graph.replay(), result)
        self.assertEqual((counter.calls, counter.failures), (1, 0))
        counter.check(graph)
        with self.assertRaises(RuntimeError):
            counter.check(SimpleNamespace(replay=counter))
        replacement = lambda: None
        graph.replay = replacement
        with self.assertRaises(RuntimeError):
            counter.check(graph)
        counter.close()
        self.assertIs(graph.replay, replacement)
        self.assertIsNone(counter.graph)
        self.assertIsNone(counter.native)
        counter.close()
        with self.assertRaises(RuntimeError):
            counter()
        graph.replay = native
        counter = ReplayCounter(graph)
        counter.close()
        self.assertIs(graph.replay, native)

    def test_class_replay_restoration_releases_graph_without_gc(self):
        class Graph:
            def replay(self):
                return "class replay"

        gc_enabled = gc.isenabled()
        gc.disable()
        try:
            for instance_override in (False, True):
                with self.subTest(instance_override=instance_override):
                    graph = Graph()
                    override = lambda: "instance replay"
                    if instance_override:
                        graph.replay = override
                    reference = weakref.ref(graph)
                    counter = ReplayCounter(graph)
                    expected = "instance replay" if instance_override else "class replay"
                    self.assertEqual(graph.replay(), expected)
                    counter.close()
                    counter.close()
                    self.assertEqual(graph.replay(), expected)
                    self.assertEqual("replay" in vars(graph), instance_override)
                    if instance_override:
                        self.assertIs(graph.replay, override)
                    self.assertIsNone(counter.graph)
                    self.assertIsNone(counter.native)
                    del graph
                    self.assertIsNone(reference())
        finally:
            if gc_enabled:
                gc.enable()

    def test_counter_propagates_native_failure_and_cancellation(self):
        for failure in (ValueError("native failure"), KeyboardInterrupt("cancel")):
            with self.subTest(failure=type(failure).__name__):
                def replay():
                    raise failure

                counter = ReplayCounter(SimpleNamespace(replay=replay))
                with self.assertRaises(type(failure)):
                    counter()
                self.assertEqual((counter.calls, counter.failures), (0, 1))
                counter.close()

    def test_submission_requires_one_success_and_no_new_failure(self):
        for successes, failures in ((1, 0), (0, 0), (2, 0), (1, 1)):
            with self.subTest(successes=successes, failures=failures):
                fail = [False]

                def replay():
                    if fail[0]:
                        raise ValueError("caught native failure")
                    return "logits"

                graph = SimpleNamespace(replay=replay)
                counter = ReplayCounter(graph)
                # Prior invocations must not affect this submission's delta.
                counter()
                before_calls, before_failures = counter.calls, counter.failures
                fail[0] = True
                for _ in range(failures):
                    with self.assertRaises(ValueError):
                        counter()
                fail[0] = False
                for _ in range(successes):
                    counter()
                if successes == 1 and failures == 0:
                    counter.check_submission(graph, before_calls, before_failures)
                else:
                    with self.assertRaises(RuntimeError):
                        counter.check_submission(graph, before_calls, before_failures)
                graph.replay = replay
                with self.assertRaises(RuntimeError):
                    counter.check_submission(graph, before_calls, before_failures)
                counter.close()


if __name__ == "__main__":
    main()
