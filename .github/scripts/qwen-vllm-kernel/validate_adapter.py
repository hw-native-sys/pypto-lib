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
import subprocess
import sys
import weakref
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

import torch
from kernel_io import ReplayCounter, stage_inputs, validate_active_batch
from qwen_model import HEADS, HIDDEN, LAYERS, MAX_SEQ_LEN, validate_config

BATCH = 16


class PrivatePageValidation(TestCase):
    def _pool(self, count, caching=False):
        from qwen_scheduler import use_private_pages
        from vllm.v1.core.block_pool import BlockPool

        pool = BlockPool(count, caching, 128)
        original = pool.free_block_queue
        use_private_pages(pool)
        if caching:
            self.assertIs(pool.free_block_queue, original)
        return pool

    def test_repeated_prefill_and_decode(self):
        pool = self._pool(512)
        for _ in range(7):
            groups = [pool.get_new_blocks(27) for _ in range(BATCH)]
            for i, group in enumerate(groups):
                self.assertEqual([b.block_id for b in group], list(range(1 + i * 27, 28 + i * 27)))
                group.extend(pool.get_new_blocks(1))
                self.assertEqual(group[-1].block_id, 433 + i)
            for group in reversed(groups):
                pool.free_blocks(reversed(group))
            self.assertEqual(pool.get_num_free_blocks(), 511)

    def test_partial_release_and_reallocation(self):
        pool = self._pool(9)
        first = pool.get_new_blocks(3)
        live = pool.get_new_blocks(2)
        pool.touch(first[:1])
        pool.free_blocks(reversed(first))
        self.assertEqual(pool.get_new_blocks(0), [])
        reused = pool.get_new_blocks(3)
        self.assertEqual([b.block_id for b in reused], [2, 3, 6])
        self.assertEqual([b.ref_cnt for b in live], [1, 1])
        self.assertEqual(first[0].ref_cnt, 1)
        pool.free_blocks(first[:1])
        pool.free_blocks(reversed(reused))
        self.assertEqual([b.block_id for b in pool.get_new_blocks(6)], [1, 2, 3, 6, 7, 8])
        self.assertEqual(pool.get_num_free_blocks(), 0)

    def test_prefix_cache_keeps_eviction_priority(self):
        pool = self._pool(5, caching=True)
        blocks = pool.get_new_blocks(3)
        pool.free_blocks(reversed(blocks))
        pool.touch(blocks[1:2])
        self.assertEqual([b.block_id for b in pool.get_new_blocks(3)], [4, 3, 1])


class AdapterValidation(TestCase):
    def test_smoke_helpers_import_without_device_frameworks(self):
        result = subprocess.run(
            [sys.executable, "-c", "import smoke"],
            cwd=Path(__file__).resolve().parent, capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def _config(self, *, capture, async_scheduling, kernel):
        return SimpleNamespace(
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(
                    model_type="qwen3", num_hidden_layers=LAYERS, hidden_size=HIDDEN, num_key_value_heads=HEADS,
                ),
                dtype=torch.bfloat16, quantization=None, enable_sleep_mode=False,
                enforce_eager=not capture, max_model_len=MAX_SEQ_LEN,
            ),
            parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1),
            speculative_config=None, lora_config=None, kv_transfer_config=None,
            cache_config=SimpleNamespace(enable_prefix_caching=False),
            scheduler_config=SimpleNamespace(
                enable_chunked_prefill=False, async_scheduling=async_scheduling, max_num_seqs=BATCH,
            ),
            additional_config={"kernel": kernel},
        )

    def test_async_requires_the_matching_mode_opt_in(self):
        versions = {"vllm": "0.20.2", "vllm-ascend": "0.20.2rc1"}
        with patch("qwen_model.importlib.metadata.version", side_effect=versions.__getitem__):
            cases = product(("tmr", "hbg"), (False, True), (False, True), (False, True), (False, True))
            for runtime, capture, scheduling, eager, graph in cases:
                with self.subTest(runtime=runtime, capture=capture, scheduling=scheduling, eager=eager, graph=graph):
                    kernel = {
                        "runtime": runtime, "cache": "prepared-cache",
                        "experimental_async_eager": eager, "experimental_async_capture": graph,
                    }
                    config = self._config(capture=capture, async_scheduling=scheduling, kernel=kernel)
                    expected = (eager, graph) == (scheduling and not capture, scheduling and capture)
                    if expected:
                        validate_config(config, capture=capture)
                    else:
                        with self.assertRaises(ValueError):
                            validate_config(config, capture=capture)

    def test_sync_defaults_and_invalid_async_options(self):
        versions = {"vllm": "0.20.2", "vllm-ascend": "0.20.2rc1"}
        with patch("qwen_model.importlib.metadata.version", side_effect=versions.__getitem__):
            for capture in (False, True):
                kernel = {"runtime": "tmr", "cache": "prepared-cache"}
                config = self._config(capture=capture, async_scheduling=False, kernel=kernel)
                validate_config(config, capture=capture)
                config.scheduler_config.async_scheduling = True
                with self.assertRaises(ValueError):
                    validate_config(config, capture=capture)
                flag = "experimental_async_capture" if capture else "experimental_async_eager"
                for invalid in ("true", "false", 1, None):
                    with self.subTest(capture=capture, invalid=invalid):
                        kernel[flag] = invalid
                        with self.assertRaises(ValueError):
                            validate_config(config, capture=capture)
                kernel[flag] = True
                for field, value in (("enable_chunked_prefill", True), ("max_num_seqs", BATCH - 1)):
                    with self.subTest(field=field):
                        original = getattr(config.scheduler_config, field)
                        setattr(config.scheduler_config, field, value)
                        with self.assertRaises(ValueError):
                            validate_config(config, capture=capture)
                        setattr(config.scheduler_config, field, original)

    def test_overlap_requires_boolean_and_matching_async_mode(self):
        versions = {"vllm": "0.20.2", "vllm-ascend": "0.20.2rc1"}
        with patch("qwen_model.importlib.metadata.version", side_effect=versions.__getitem__):
            flags = (False, True)
            for mode, capture, scheduling, value in product(("capture", "eager"), flags, flags, (*flags, "true", 1, None)):
                with self.subTest(mode=mode, capture=capture, scheduling=scheduling, value=value):
                    kernel = {"runtime": "tmr", "cache": "prepared-cache", f"{mode}_overlap": value}
                    if scheduling:
                        kernel[f"experimental_async_{'capture' if capture else 'eager'}"] = True
                    config = self._config(capture=capture, async_scheduling=scheduling, kernel=kernel)
                    if type(value) is bool and (not value or ((mode == "capture") == capture and scheduling)):
                        validate_config(config, capture=capture)
                    else:
                        with self.assertRaises(ValueError):
                            validate_config(config, capture=capture)

    def test_timing_requires_async_eager_overlap(self):
        versions = {"vllm": "0.20.2", "vllm-ascend": "0.20.2rc1"}
        flags = (False, True)
        with patch("qwen_model.importlib.metadata.version", side_effect=versions.__getitem__):
            for capture, scheduling, overlap, timing in product(flags, flags, flags, (*flags, 0, 1, None, "false")):
                mode = "capture" if capture else "eager"
                kernel = {
                    "runtime": "tmr", "cache": "prepared-cache", "eager_timing": timing,
                    f"experimental_async_{mode}": scheduling, f"{mode}_overlap": overlap and scheduling,
                }
                config = self._config(capture=capture, async_scheduling=scheduling, kernel=kernel)
                with self.subTest(kernel=kernel):
                    if timing is False or (timing is True and not capture and scheduling and overlap):
                        validate_config(config, capture=capture)
                    else:
                        with self.assertRaisesRegex(ValueError, "eager_timing"):
                            validate_config(config, capture=capture)

    def test_active_batch_admission(self):
        for capture in (False, True):
            for scheduling in (False, True):
                for rows in (0, 1, BATCH - 1, BATCH, BATCH + 1):
                    with self.subTest(capture=capture, scheduling=scheduling, rows=rows):
                        options = dict(batch=BATCH, capture=capture, async_scheduling=scheduling)
                        if (capture or scheduling) and rows not in (0, BATCH):
                            with self.assertRaises(ValueError):
                                validate_active_batch(rows, **options)
                        else:
                            validate_active_batch(rows, **options)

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


class RequestValidation(TestCase):
    def _llm(self, *, fault=None, cleanup_fault=None, chunk=1):
        from smoke import CASES, OUTPUT_LENGTH

        class Engine:
            def __init__(self):
                self.ids = []
                self.offset = 0
                self.rounds = 0
                self.process = SimpleNamespace(exitcode=None)
                self.resources = SimpleNamespace(
                    engine_dead=False, engine_manager=SimpleNamespace(processes=[self.process]),
                )
                self.engine_core = self
                self.closed = False
                self.teardown = []

            def add_request(self, request_id, prompt, sampling):
                if fault == "admission":
                    raise RuntimeError("admission failed")
                if prompt != {"prompt_token_ids": CASES[len(self.ids) % 2][0]}:
                    raise AssertionError("unexpected prompt")
                self.ids.append(request_id)

            def has_unfinished_requests(self):
                return self.offset < OUTPUT_LENGTH

            def step(self):
                if fault == "step":
                    raise RuntimeError("step failed")
                end = min(self.offset + chunk, OUTPUT_LENGTH)
                finished = end == OUTPUT_LENGTH
                outputs = [SimpleNamespace(
                    request_id=request_id, prompt_token_ids=CASES[i % 2][0], finished=finished,
                    outputs=[SimpleNamespace(
                        index=0, token_ids=CASES[i % 2][1][self.offset:end],
                        finish_reason="length" if finished else None,
                    )],
                ) for i, request_id in enumerate(self.ids)]
                outputs.reverse()
                if fault == "swap":
                    outputs[0].outputs, outputs[1].outputs = outputs[1].outputs, outputs[0].outputs
                self.offset = end
                if fault == "missing":
                    return outputs[:-1]
                if fault == "foreign":
                    outputs[0].request_id = "unknown"
                if fault == "prompt":
                    outputs[0].prompt_token_ids = [1]
                if fault == "candidate":
                    outputs[0].outputs[0].index = 1
                if fault == "multiple":
                    outputs[0].outputs *= 2
                if fault == "token":
                    outputs[0].outputs[0].token_ids = [0]
                if fault == "cumulative":
                    outputs[0].outputs[0].token_ids = CASES[1][1][:end]
                if fault == "premature":
                    outputs[0].finished = True
                    outputs[0].outputs[0].finish_reason = "length"
                if fault == "unfinished":
                    outputs[0].finished = False
                if fault == "reason" and finished:
                    outputs[0].outputs[0].finish_reason = "stop"
                if fault == "early_reason":
                    outputs[0].outputs[0].finish_reason = "length"
                if fault == "duplicate" and finished:
                    outputs.append(outputs[0])
                return outputs

            def shutdown(self, timeout):
                self.teardown.append("shutdown")
                self.closed = True
                self.process.exitcode = 1 if cleanup_fault == "exit" else 0
                if cleanup_fault == "shutdown":
                    raise RuntimeError("shutdown failed")

        engine = Engine()

        def sleep(*, level, mode):
            if level == 0 and mode == "abort":
                engine.teardown.append("abort")
                if cleanup_fault == "abort":
                    raise RuntimeError("abort failed")
                engine.offset = OUTPUT_LENGTH
                return
            engine.ids = []
            engine.offset = 0
            engine.rounds += 1

        def rpc(method):
            if method == "close_kernel":
                engine.teardown.append("close_busy" if engine.has_unfinished_requests() else "close_idle")
                if cleanup_fault == "close":
                    raise RuntimeError("close failed")
                return [{"graph_reset": True, "pypto_reentered": True, "torch_usable": cleanup_fault != "receipt"}]
            steps = (OUTPUT_LENGTH - 1) * engine.rounds
            counts = {key: 1 if fault == key else engine.rounds for key in ("prepared", "identity")}
            return [{
                "eager_overlap": counts, "capture_overlap": counts, "eager_timing": fault == "timing",
                "device_id": 3, "failed": False, "steps": steps, "audited_steps": steps,
                "native_prefills": BATCH * engine.rounds,
                "audited_address_ranges": steps * BATCH * LAYERS * 2,
                "captures": 1, "replays": steps, "record_only_verified": True,
            }]

        return SimpleNamespace(llm_engine=engine, sleep=sleep, wake_up=lambda **kwargs: None, collective_rpc=rpc)

    def test_delta_stream_accepts_reordered_rows_and_multi_token_chunks(self):
        from smoke import CASES, OUTPUT_LENGTH, collect_cohort

        for chunk in (1, 3, OUTPUT_LENGTH):
            with self.subTest(chunk=chunk):
                rows = collect_cohort(self._llm(chunk=chunk), object(), batch=BATCH, cohort=0)
                self.assertEqual(len(rows), BATCH)
                self.assertEqual(len({row["request_id"] for row in rows}), BATCH)
                for i, row in enumerate(rows):
                    self.assertEqual(row["tokens"], CASES[i % 2][1])
                    self.assertEqual(row["finish_reason"], "length")
                    self.assertTrue(row["finished"])

    def test_delta_stream_rejects_swapped_token_chains(self):
        from smoke import OUTPUT_LENGTH, collect_cohort

        with self.assertRaisesRegex(RuntimeError, "incorrect Kernel token stream"):
            collect_cohort(self._llm(fault="swap", chunk=OUTPUT_LENGTH), object(), batch=BATCH, cohort=0)

    def test_delta_stream_rejects_invalid_request_outputs(self):
        from smoke import collect_cohort

        for fault in ("missing", "foreign", "prompt", "candidate", "multiple", "token", "cumulative",
                      "premature", "unfinished", "reason", "early_reason", "duplicate"):
            with self.subTest(fault=fault), self.assertRaises(RuntimeError):
                collect_cohort(self._llm(fault=fault), object(), batch=BATCH, cohort=0)

    def test_cohorts_preserve_existing_audits_and_checked_shutdown(self):
        from smoke import CASES, run_requests

        for capture in (False, True):
            for cohorts in (1, 2):
                with self.subTest(capture=capture, cohorts=cohorts):
                    llm = self._llm()
                    result = run_requests(
                        llm, object(), batch=BATCH, layers=LAYERS, device=3, capture=capture, cohorts=cohorts,
                        async_scheduling=cohorts == 2,
                    )
                    expected = [CASES[i % 2][1] for i in range(BATCH)]
                    self.assertEqual(result["cohort_tokens"], [expected] * cohorts)
                    self.assertEqual(len(result["request_streams"]), cohorts)
                    self.assertEqual(result["engine_exit_code"], 0)
                    self.assertEqual(llm.llm_engine.teardown, ["close_idle", "shutdown"])
                    self.assertTrue(llm.llm_engine.closed)

    def test_second_async_cohort_must_resume_both_paths(self):
        from smoke import run_requests

        for capture, stalled in product((False, True), ("prepared", "identity")):
            with self.subTest(capture=capture, stalled=stalled):
                llm = self._llm(fault=stalled)
                with self.assertRaisesRegex(RuntimeError, f"cohort 2.*{stalled}"):
                    run_requests(
                        llm, object(), batch=BATCH, layers=LAYERS, device=3, capture=capture,
                        cohorts=2, async_scheduling=True,
                    )
                self.assertEqual(llm.llm_engine.teardown, ["abort", "close_idle", "shutdown"])

    def test_bad_first_delta_stops_decode_before_capture_reset(self):
        from smoke import run_requests

        for failure, expected in (
            (None, ["abort", "close_idle", "shutdown"]),
            ("abort", ["abort", "shutdown"]),
            ("dead", ["shutdown"]),
        ):
            with self.subTest(failure=failure):
                llm = self._llm(fault="token", cleanup_fault=failure)
                llm.llm_engine.resources.engine_dead = failure == "dead"
                with self.assertRaisesRegex(RuntimeError, "incorrect Kernel token stream"):
                    run_requests(llm, object(), batch=BATCH, layers=LAYERS, device=3, capture=True, cohorts=1)
                self.assertEqual(llm.llm_engine.teardown, expected)

    def test_timing_cannot_qualify_even_with_complete_audit_counts(self):
        from smoke import run_requests

        llm = self._llm(fault="timing")
        with self.assertRaisesRegex(RuntimeError, "eager timing"):
            run_requests(llm, object(), batch=BATCH, layers=LAYERS, device=3, capture=False,
                         cohorts=2, async_scheduling=True)
        self.assertEqual(llm.llm_engine.teardown, ["abort", "close_idle", "shutdown"])

    def test_worker_audit_failures_cannot_pass_request_acceptance(self):
        from smoke import run_requests

        failures = {
            "device_id": 4, "native_prefills": 0, "failed": True, "steps": 0, "audited_steps": 0,
            "audited_address_ranges": 0, "captures": 0, "replays": 0, "record_only_verified": False,
        }
        for field, value in failures.items():
            with self.subTest(field=field):
                llm = self._llm()
                rpc = llm.collective_rpc

                def invalid_stats(method):
                    result = rpc(method)
                    if method == "kernel_stats":
                        result[0][field] = value
                    return result

                llm.collective_rpc = invalid_stats
                with self.assertRaises(RuntimeError):
                    run_requests(llm, object(), batch=BATCH, layers=LAYERS, device=3, capture=True, cohorts=1)
                self.assertTrue(llm.llm_engine.closed)

    def test_execution_failure_survives_cleanup_failure(self):
        from smoke import run_requests

        for fault in ("admission", "step"):
            for cleanup_fault in (None, "close", "shutdown", "exit", "receipt"):
                with self.subTest(fault=fault, cleanup=cleanup_fault):
                    llm = self._llm(fault=fault, cleanup_fault=cleanup_fault)
                    with self.assertRaisesRegex(RuntimeError, f"{fault} failed"):
                        run_requests(llm, object(), batch=BATCH, layers=LAYERS, device=3, capture=True, cohorts=1)
                    self.assertTrue(llm.llm_engine.closed)

    def test_cleanup_failure_cannot_pass_acceptance(self):
        from smoke import run_requests

        for cleanup_fault in ("close", "shutdown", "exit", "receipt"):
            with self.subTest(cleanup=cleanup_fault):
                llm = self._llm(cleanup_fault=cleanup_fault)
                with self.assertRaises(RuntimeError):
                    run_requests(llm, object(), batch=BATCH, layers=LAYERS, device=3, capture=True, cohorts=1)
                self.assertTrue(llm.llm_engine.closed)


if __name__ == "__main__":
    main()
