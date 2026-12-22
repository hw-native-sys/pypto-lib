# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CPU checks for recurrent state, cross-width token comparisons and command boundaries."""

import contextlib
import ctypes
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from scripts.v41_dataset import dataset
from scripts.v41_dspark_eval import dataset_kv
from scripts.v41_lowlat_eval import eval, validation
from scripts.v41_lowlat_eval.test_report import _record


def _step(count, tp=8):
    vocab = 12
    drafts = torch.tensor([[[1, 2, 3, 4, 5, 6, 7]]]).repeat(tp, 1, 1)
    meta = torch.zeros((tp, 1, 16 + 7 * vocab), dtype=torch.int32)
    meta[..., :6] = torch.tensor([1, 7, 100 + count, 100 + count, 7, 1024])
    meta[..., 16:].view(torch.float32).view(tp, 7, vocab).scatter_(-1, drafts.transpose(1, 2), 1.0)
    ones = torch.ones(tp, 1, dtype=torch.int32)
    accepted = torch.arange(8).view(1, 1, 8).repeat(tp, 1, 1)
    accepted[..., count - 1] = 9
    # Inactive output IDs are unspecified on non-owner ranks.
    accepted[-1, :, count:] = -1
    out = {
        "accepted_ids": accepted, "accepted_counts": ones * count, "active_widths": ones * 8,
        "committed": ones, "state_meta": meta, "state_tokens": torch.cat((ones[..., None] * 9, drafts), -1),
        "last_sampled": ones * 9, "draft_ids": drafts, "confidences": torch.full((tp, 1, 7), 0.5),
    }
    controls = dict(anchor=100, generation=7, limit=1024, previous=torch.arange(-1, 7), width=8,
                    vocab=vocab, greedy=True)
    return out, controls


class TransitionTest(unittest.TestCase):
    def test_disjoint_route_capacity(self):
        target = SimpleNamespace(TOPK=6, ROUTE_SLOTS=48)
        draft = SimpleNamespace(TOPK=3, ROUTE_SLOTS=24)
        eval.program._check_route_slots(target, draft)
        for stack, old in ((target, 40), (draft, 16), (draft, 21)):
            with patch.object(stack, "ROUTE_SLOTS", old), self.assertRaisesRegex(ValueError, "MoE capacity"):
                eval.program._check_route_slots(target, draft)

    def test_fixed_five_or_failure(self):
        out, options = _step(5)
        self.assertEqual(validation.verify_step(out, **options), [0, 1, 2, 3, 9])
        for n in (1, 2, 3, 4, 6, 7, 8):
            out, options = _step(n)
            with self.assertRaises(ValueError):
                validation.verify_step(out, **options)
        for tp in (2, 4):
            out, options = _step(5, tp)
            with self.assertRaises(ValueError):
                validation.verify_step(out, **options)

    def test_anchor_only_and_partial_header(self):
        out, options = _step(1)
        out["active_widths"].fill_(1)
        options["width"] = 1
        out["state_meta"] = out["state_meta"][..., :16]
        self.assertEqual(validation.verify_step(out, **options), [9])
        out["accepted_counts"].fill_(2)
        with self.assertRaises(ValueError):
            validation.verify_step(out, **options)

    def test_reuse_readback_after_the_first_step(self):
        from scripts.v41_lowlat_eval.session import _read_step, _step_buffers

        values, options = _step(5)
        meta = values["state_meta"]
        specs = [SimpleNamespace(name=name, shape=tensor.shape, dtype=tensor.dtype)
                 for name, tensor in values.items()]
        host = _step_buffers(specs)
        self.assertTrue(all(buf.is_shared() for buf in host.values()))
        buffers = dict(values)
        buffers["state_meta"] = SimpleNamespace(
            shards=[SimpleNamespace(data_ptr=t.data_ptr()) for t in meta],
        )

        def download(source, dest):
            dest.copy_(meta if source is buffers["state_meta"] else source)

        worker = SimpleNamespace(copy_stacked_from=download,
                                 copy_from=lambda dst, src, n, **kw: ctypes.memmove(dst, src, n))
        first = _read_step(worker, buffers, host, True)
        self.assertEqual(validation.verify_step(first, **options), [0, 1, 2, 3, 9])
        meta[..., 2:4] += 2
        meta[..., 16:].fill_(0)
        options["anchor"] += 2
        second = _read_step(worker, buffers, host, False)
        self.assertEqual(second["state_meta"].shape[-1], 16)
        self.assertEqual(validation.verify_step(second, **options), [0, 1, 2, 3, 9])
        with self.assertRaisesRegex(ValueError, "distribution"):
            validation.verify_step(_read_step(worker, buffers, host, True), **options)

    def test_hash_excludes_padding_but_detects_changed_proposals(self):
        from scripts.v41_lowlat_eval.session import _step_digest

        out, _ = _step(2)
        digest = _step_digest(out, 2)
        out["accepted_ids"][0, 0, 3] = 42
        out["state_meta"][0, 0, 14] = -1
        self.assertEqual(_step_digest(out, 2), digest)
        out["state_meta"][0, 0, 16] = 1
        self.assertNotEqual(_step_digest(out, 2), digest)

    def test_first_different_row_is_retained(self):
        from scripts.v41_lowlat_eval.session import _capture_diagnostic

        sample = torch.arange(30, dtype=torch.float32).view(1, 6, 5)
        output = SimpleNamespace(full_shape=sample.shape, dtype=sample.dtype,
                                 shards=[SimpleNamespace(data_ptr=sample.data_ptr())])
        buffers = dict(x_hc=output, pre_mix=output, target_hidden_padded=output)
        worker = SimpleNamespace(copy_from=lambda dst, src, n, src_offset, worker_id:
                                 ctypes.memmove(dst, src + src_offset, n))
        diag = {}
        reference = [4, 2, 7, 0, 6]
        _capture_diagnostic(diag, worker, buffers, 0, [4], reference)
        self.assertIsNone(diag["offset"])
        _capture_diagnostic(diag, worker, buffers, 1, [2, 7, 1], reference)
        _capture_diagnostic(diag, worker, buffers, 4, [3], reference)
        self.assertEqual((diag["offset"], diag["reference_id"], diag["selected_id"]), (3, 0, 1))
        torch.testing.assert_close(diag["first_hidden"], sample[0, 0])
        torch.testing.assert_close(diag["x_hc"], sample[0, 2])

    def test_detect_bad_transitions(self):
        for name in ("committed", "accepted_ids", "accepted_counts", "draft_ids", "state_tokens",
                     "confidences", "active_widths", "last_sampled", "state_meta"):
            with self.subTest(name=name):
                out, options = _step(5)
                out[name][-1].flatten()[0] = -1
                with self.assertRaises(ValueError):
                    validation.verify_step(out, **options)
        out, options = _step(5)
        out["accepted_ids"][:, 0, 0] = 8
        with self.assertRaisesRegex(ValueError, "previous draft"):
            validation.verify_step(out, **options)
        out, options = _step(5)
        out["state_meta"][:, 0, 16:].zero_()
        with self.assertRaisesRegex(ValueError, "distribution"):
            validation.verify_step(out, **options)

    def test_greedy_prefix_across_step_boundaries(self):
        ref = validation.reference_prefix([4, 5, 7, 8, 9], 64, [8, 1])
        self.assertEqual(ref, [4, 5, 7, 8])
        self.assertTrue(validation.compare_tokens([4] + [5, 7, 8, 6], ref)["passed"])
        short = validation.compare_tokens([4, 5], ref)
        self.assertIsNone(short["first_mismatch"])
        self.assertFalse(short["passed"])
        self.assertEqual(short["matched"], 2)
        self.assertEqual(validation.compare_tokens([4, 1, 7, 8], ref)["matched"], 1)
        with self.assertRaisesRegex(ValueError, "only"):
            validation.reference_prefix([4, 5, 7], 64, 1)


class DriverTest(unittest.TestCase):
    def test_persistent_worker_signatures(self):
        from scripts.v41_dspark_eval.runtime import prepare_persistent

        def original(config, *, persistent, reset_persistent_windows=None):
            return config, persistent, reset_persistent_windows

        def current(config, *, persistent):
            return config, persistent

        self.assertEqual(prepare_persistent(SimpleNamespace(prepare=original), "old"), ("old", True, False))
        self.assertEqual(prepare_persistent(SimpleNamespace(prepare=current), "new"), ("new", True))

    def test_outer_calendar_tracks_shape_and_restores_worker(self):
        from scripts.v41_lowlat_eval.session import _case_calendar

        class Worker:
            def _submit_native_dispatch(self, handle, frame, state, tensors, config):
                return config

        worker = Worker()

        def submit(key=None):
            return worker._submit_native_dispatch(None, None, None, {}, SimpleNamespace(outer_calendar_hash=key))

        keys = []
        for extent in (16384, 131072, 16384):
            specs = [SimpleNamespace(name="rope", shape=(8, extent, 32), dtype=torch.float32)]
            with _case_calendar(worker, specs):
                first = submit().outer_calendar_hash
                self.assertEqual(submit().outer_calendar_hash, first)
                self.assertEqual(submit(0).outer_calendar_hash, first)
                self.assertEqual(submit(17).outer_calendar_hash, 17)
                legacy = SimpleNamespace()
                worker._submit_native_dispatch(None, None, None, {}, legacy)
                self.assertFalse(hasattr(legacy, "outer_calendar_hash"))
                self.assertTrue(0 <= first < 2**64)
                keys.append(first)
            self.assertIsNone(submit().outer_calendar_hash)
        self.assertEqual(keys[0], keys[2])
        self.assertNotEqual(keys[0], keys[1])

    def test_repeat_restores_every_request_and_excludes_control_timings(self):
        from scripts.v41_lowlat_eval import session

        # Exercise the real loop and case binding with a mock worker and small host-only outputs.
        model = SimpleNamespace(ENGRAM_STORAGE="device")
        config = SimpleNamespace(distributed_config=SimpleNamespace(device_ids=tuple(range(8))))
        worker = SimpleNamespace(_submit_native_dispatch=lambda *args: None)
        compiled = SimpleNamespace(prepare=lambda *args, **kwargs: contextlib.nullcontext(worker))
        pack = SimpleNamespace(aliases={}, names=set(), inherited_host_tensors=lambda: (), upload=lambda *args: None)
        cases = []
        for rank in (0, 2):
            meta = dict(steps=3, warmup=1, rounds=2, anchor=100, case_index=rank, snapshot_id="test",
                        rank=rank, request=0)
            cases.append((dict(metadata=meta, history=[rank], tensors={"initial": rank}), []))
        visited = []

        def decode(model, worker, compiled, config, buffers, host, data, diag):
            rank = data["metadata"]["rank"]
            visited.append(rank)
            self.assertEqual(data["tensors"]["initial"], rank)
            data["tensors"]["initial"] = -1
            if diag is not None:
                diag["offset"] = 0
            return {"step_digests": [str(rank) * 64] * 3}

        mocks = {"golden.runner": SimpleNamespace(_l3_pure_out_names=lambda program: set())}
        samples = {metric: [[n] * 8 for n in range(1, 13)] for metric in ("device_wall_us", "aicore_wall_us")}
        diagnostics = []
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.dict(sys.modules, mocks))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(patch.object(session, "_engram", return_value={}))
            stack.enter_context(patch.object(session, "_allocate", return_value={}))
            stack.enter_context(patch.object(session, "_decode", side_effect=decode))
            stack.enter_context(patch.object(session, "capture_trace", return_value=contextlib.nullcontext()))
            stack.enter_context(patch.object(session, "parse_trace", return_value=samples))
            result = session.run_cases(model, compiled, config, cases, pack, None, Path("unused"),
                                       check_replay=True, diagnostics=diagnostics)
        self.assertEqual(visited, [0, 2, 0, 2])
        self.assertEqual([item["rank"] for item in diagnostics], [0, 2])
        self.assertEqual([item["samples"]["device_wall_us"][0][0] for item in result], [2, 5])
        for item in result:
            self.assertEqual(item["step_digests"], item["replay_digests"])

    def test_layout_defaults_and_fixed_model(self):
        self.assertEqual(eval.program.routed_layout("latest", None), "nz")
        self.assertEqual(eval.program.routed_layout("fixed", None), "native")
        args = eval.parser().parse_args(["prepare", "--routed-layout", "native"])
        self.assertEqual(eval.program.routed_layout("latest", args.routed_layout), "native")
        with self.assertRaisesRegex(ValueError, "Fixed"):
            eval.program.routed_layout("fixed", "nz")

    def test_independent_options(self):
        with patch.dict(os.environ, TASK_DEVICE="7,6,5,4,3,2,1,0"):
            self.assertEqual(eval.parser().parse_args(["run"]).device, tuple(reversed(range(8))))
        with contextlib.redirect_stderr(io.StringIO()):
            for args in (["prepare", "--ep-mode", "8"], ["run", "--device", "0,0"],
                         ["prepare", "--tp", "2"], ["prepare", "--tp", "4"], ["prepare", "--smoke"],
                         ["accuracy"], ["prepare", "--contexts", "1,1"], ["prepare", "--request", "1"],
                         ["prepare", "--dataset-dir", "relative"], ["perf", "--dataset-dir", "relative"],
                         ["run", "--dataset-dir", "relative"], ["perf", "--archive"]):
                with self.assertRaises(SystemExit):
                    eval.parser().parse_args(args)
        for args in (["prepare", "--rounds", "0"], ["prepare", "--warmup", "0"]):
            with self.assertRaises(ValueError):
                eval.main(args)

    def test_context_selection_and_capture_identity(self):
        records = dataset.snapshot_records()
        identity = records["16384"]["checkpoint_identity"]
        paths = [dataset_kv.path_for(dataset.default_directory().name, identity, n) for n in eval.CONTEXTS]

        def verified(directory, checkpoint, length):
            self.assertEqual(directory, dataset.default_directory())
            self.assertEqual(checkpoint, identity)
            return paths[eval.CONTEXTS.index(length)], records[str(length)]

        with tempfile.TemporaryDirectory() as directory, patch.object(dataset_kv, "verified_snapshot", verified):
            root = Path(directory)
            for n in eval.CONTEXTS:
                path = root / "snapshots" / f"full_{n // 1024}k_r1"
                path.mkdir(parents=True)
                (path / "manifest.json").write_text(json.dumps({"pool_geometry": {"prompt_tokens": n}}))
            args = eval.parser().parse_args(["prepare"])
            self.assertEqual(eval._snapshots(args, root, identity), paths)
            args.snapshot_dir = paths[::-1]
            self.assertEqual(eval._snapshots(args, root, identity), paths)
            for invalid in ([paths[0], paths[0]], [paths[0], path], [*paths, paths[0]]):
                args.snapshot_dir = invalid
                with self.assertRaises(ValueError):
                    eval._snapshots(args, root, identity)
            args.snapshot_dir = None
            args.contexts = (4096,)
            with self.assertRaises(ValueError):
                eval._snapshots(args, root, identity)
            args.contexts = (16384,)
            self.assertEqual(eval._snapshots(args, root, identity), paths[:1])
            args.snapshot_dir = [paths[1]]
            with self.assertRaises(ValueError):
                eval._snapshots(args, root, identity)
            args.snapshot_dir = None
            with patch.object(dataset_kv, "verified_snapshot", side_effect=FileNotFoundError):
                with self.assertRaises(FileNotFoundError):
                    eval._snapshots(args, root, identity)

    def test_default_plan_has_no_legacy_fallback(self):
        records = dataset.snapshot_records()
        cases = [dict(records[str(n)], rank=0, request=0) for n in eval.CONTEXTS]
        plan = dict(dataset_id=dataset.default_directory().name, checkpoint_identity=cases[0]["checkpoint_identity"],
                    cases=cases + [dict(cases[0], rank=1)])
        for command in ("prepare", "run", "perf"):
            self.assertEqual(eval.parser().parse_args([command]).dataset_dir, dataset.default_directory())
        with patch.object(dataset_kv, "verified_snapshot", side_effect=lambda d, c, n: (None, records[str(n)])) as verify:
            eval._check_dataset_plan(plan)
            self.assertEqual(verify.call_count, len(eval.CONTEXTS))
            other = Path("/private/copy")
            eval._check_dataset_plan(plan, other)
            verify.assert_called_with(other, plan["checkpoint_identity"], 131072)
            for key in ("prompt_sha256", "capture_pins", "snapshot_id", "checkpoint_identity",
                        "dataset_id", "serving_build", "model_source_identity"):
                wrong = [cases[0], dict(cases[1], **{key: "stale"})]
                with self.subTest(field=key), self.assertRaises(ValueError):
                    eval._check_dataset_plan(dict(plan, cases=wrong))
            for row in (cases[0], dict(cases[1], request=1), dict(cases[1], rank=8)):
                with self.assertRaisesRegex(ValueError, "distinct TP8"):
                    eval._check_dataset_plan(dict(plan, cases=[cases[0], row]))
        with self.assertRaisesRegex(ValueError, "Rerun prepare"):
            eval._check_dataset_plan(dict(cases=cases))

    def test_old_plan_fails_before_loading_the_model(self):
        from scripts.v41_lowlat_eval.scenario import PLAN, scenario_fields

        plan = dict(format=PLAN, **scenario_fields(), routed_layout="nz", engram_storage="device",
                    warmup=10, rounds=100, cases=[dict(prompt_tokens=16384, snapshot_id="old")])
        with tempfile.TemporaryDirectory() as directory, patch.object(eval, "_configure") as configure:
            (Path(directory) / "plan.json").write_text(json.dumps(plan))
            for command in ("run", "perf"):
                with self.assertRaisesRegex(ValueError, "Rerun prepare"):
                    eval.main([command, "--workdir", directory])
            configure.assert_not_called()

    def test_report_returns_failure_when_reference_differs(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            result = _record(stage="run")
            result["accuracy"] = dict(passed=False, matched=2, required=3, first_mismatch=2)
            (root / "results.json").write_text(json.dumps([result]))
            with self.assertRaisesRegex(ValueError, "archive"):
                eval.main(["report", directory, "--output-dir", directory])
            self.assertEqual(eval.main(["report", directory, "--output-dir", directory, "--archive"]), 1)
            self.assertTrue((root / "report.csv").is_file())

    def test_replay_does_not_override_serving_failure(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            result = _record(stage="run")
            result.update(step_digests=["1" * 64] * 3, replay_digests=["1" * 64] * 3)
            result["accuracy"] = dict(passed=False, matched=2, required=3, first_mismatch=2)
            self.assertEqual(eval._report(root, [result], "en", archive=True), 1)
            self.assertIn("Fail 2/3, first mismatch 2 | Pass |", (root / "report.md").read_text())
            result["accuracy"] = dict(passed=True, matched=3, required=3, first_mismatch=None)
            self.assertEqual(eval._report(root, [result], "en", archive=True), 0)
            result["replay_digests"][1] = "a" * 64
            self.assertEqual(eval._report(root, [result], "en", archive=True), 1)
            result["replay_digests"].pop()
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                eval._report(root, [result], "en", archive=True)

    def test_exceeding_allocated_steps_fails_before_model_access(self):
        args = eval.parser().parse_args(["perf", "--rounds", "11"])
        with self.assertRaisesRegex(ValueError, "headroom"):
            eval._load_cases(args, None, {"mode": "real", "warmup": 2, "rounds": 10}, None)
