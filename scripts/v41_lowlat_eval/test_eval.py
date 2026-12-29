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

    def test_fixed_six_latency_replay(self):
        out, options = _step(6)
        self.assertEqual(validation.verify_step(out, accept=6, **options), [0, 1, 2, 3, 4, 9])
        for n in (1, 2, 3, 4, 5, 7, 8):
            out, options = _step(n)
            with self.assertRaises(ValueError):
                validation.verify_step(out, accept=6, **options)
        out, options = _step(1)
        out["active_widths"].fill_(1)
        options["width"] = 1
        self.assertEqual(validation.verify_step(out, accept=6, **options), [9])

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
    def test_snapshot_uses_host_output_ownership_even_when_chip_reads_temporary(self):
        from scripts.v41_lowlat_eval import session

        def host(cache: SimpleNamespace(_param_direction="InOut"),
                 context_rope_cos: SimpleNamespace(_param_direction="Out"), slot_ids):
            pass

        entry = SimpleNamespace(_func=host)
        self.assertEqual(session._resident_outputs(entry), {"context_rope_cos"})
        model = SimpleNamespace(ENGRAM_STORAGE="device", decode_fwd_lowlat=entry)
        config = SimpleNamespace(distributed_config=SimpleNamespace(device_ids=tuple(range(8))))
        pack = SimpleNamespace(names=set(), aliases={})
        specs = [SimpleNamespace(name=name) for name in ("slot_ids", "context_rope_cos", "cache")]
        mock = SimpleNamespace(_l3_pure_out_names=lambda compiled: set(session._FEEDBACK))
        with patch.dict(sys.modules, {"golden.runner": mock}), patch.dict(os.environ, V41_EVAL_VERSION_MODE="latest"):
            with self.assertRaisesRegex(ValueError, r"Missing recurrent inputs: \['cache'\]"):
                session.run_cases(model, None, config, [({"tensors": {"slot_ids": None}}, specs)],
                                  pack, None, Path("unused"))

    def test_tp8_array_contract_checks_each_shard_and_preserves_pack_shape(self):
        device = SimpleNamespace(name="slot_ids", shape=[8, 1])
        host = SimpleNamespace(name="accepted_counts", shape=[8, 1])
        infos = [SimpleNamespace(array_extent=8), SimpleNamespace(array_extent=None)]
        elements = eval.program._element_specs(infos, [device, host])
        self.assertEqual(elements[0].shape, [1])
        self.assertEqual(device.shape, [8, 1])
        self.assertIs(elements[1], host)
        for rank, extent in ((0, None), (0, 4), (1, 8)):
            bad = infos.copy()
            bad[rank] = SimpleNamespace(array_extent=extent)
            with self.subTest(rank=rank, extent=extent), self.assertRaisesRegex(ValueError, "array_extent"):
                eval.program._element_specs(bad, [device, host])
        device.shape = [1, 1]
        with self.assertRaisesRegex(ValueError, "8 resident shards"):
            eval.program._element_specs(infos, [device, host])

    def test_lowlat_cli_captures_output_and_preserves_failed_transcripts(self):
        with tempfile.TemporaryDirectory() as root, contextlib.redirect_stdout(io.StringIO()) as screen:
            work = Path(root)
            child = work / "runner.py"
            child.write_text(
                "import sys\n"
                "print('TP8 initialization')\n"
                "print('worker diagnostics', file=sys.stderr)\n"
                "sys.exit(3 if sys.argv[1] == 'run' else 0)\n"
            )
            for command, code in (("perf", 0), ("run", 3)):
                output = work / command
                argv = [command, "--output-dir", str(output), "--lang", "en"]
                self.assertEqual(eval.launch_cli(child, argv), code)
                log = output / "display-lowlat.log"
                transcript = log.read_text()
                self.assertIn("TP8 initialization", transcript)
                self.assertIn("worker diagnostics", transcript)
                self.assertIn(transcript, screen.getvalue())
                if code:
                    self.assertIn("Run stopped with exit code 3", transcript)
                with self.assertRaises(FileExistsError):
                    eval.launch_cli(child, argv)
                self.assertEqual(log.read_text(), transcript)

    def test_result_dir_accepts_only_active_private_transcript(self):
        with tempfile.TemporaryDirectory() as root:
            output = Path(root) / "result"
            output.mkdir()
            log = output / "display-lowlat.log"
            log.touch()
            args = eval.parser().parse_args(["perf", "--output-dir", str(output), "--log-file", str(log)])
            with patch.dict(os.environ, V41_EVAL_LOG_FILE=str(log.resolve())):
                self.assertEqual(eval._result_directory(args), output)
                (output / "results.json").touch()
                with self.assertRaisesRegex(ValueError, "active transcript"):
                    eval._result_directory(args)
            with patch.dict(os.environ, V41_EVAL_LOG_FILE=""):
                with self.assertRaisesRegex(ValueError, "active transcript"):
                    eval._result_directory(args)

    def test_native_tp8_entry_keeps_array_annotations_and_existing_spmd(self):
        def host(slot_ids):
            return slot_ids

        entry = SimpleNamespace(_func=host)
        with patch("scripts.v41_dspark_eval.resident_abi.as_rank_arrays") as convert:
            host.__annotations__["slot_ids"] = SimpleNamespace(extent=8)
            self.assertIs(eval.program._rank_entry(entry), entry)
            host.__annotations__["slot_ids"] = SimpleNamespace(extent=4)
            with self.assertRaisesRegex(ValueError, "8 slot_id shards"):
                eval.program._rank_entry(entry)
            convert.assert_not_called()
            host.__annotations__["slot_ids"] = SimpleNamespace(shape=[8, 1])
            self.assertIs(eval.program._rank_entry(entry), convert.return_value)

    def test_bind_only_array_feedback_and_keep_host_slot_for_validation(self):
        from scripts.v41_lowlat_eval import session

        worker, resident, drafts = object(), object(), object()
        host = torch.arange(8).reshape(8, 1).share_memory_()
        values = {"slot_ids": resident, "accepted_counts": host, "committed": host, "draft_ids": drafts}
        infos = [SimpleNamespace(name=name, array_extent=extent)
                 for name, extent in (("slot_ids", 8), ("accepted_counts", 8), ("committed", None), ("draft_ids", 8))]
        compiled = SimpleNamespace(_get_metadata=lambda: (infos, None, None))
        runner = SimpleNamespace(_strip_ssa_suffix=lambda name: name)
        golden = SimpleNamespace(bind_host_array=lambda owner, value: tuple(value.unbind(0)))
        with patch.dict(sys.modules, {"golden": golden, "golden.runner": runner}):
            device, bound, dense, resident_drafts = session._dispatch_args(worker, compiled, values)
        self.assertIs(device, resident)
        self.assertIs(resident_drafts, drafts)
        self.assertIs(dense, host)
        self.assertIs(values["accepted_counts"], host)
        self.assertEqual([row.data_ptr() for row in bound], [row.data_ptr() for row in host])

    def test_native_tp8_reads_chip_temporaries_only_after_dispatch(self):
        from scripts.v41_lowlat_eval import session

        resident = {"draft_ids", "committed"}
        pure = set(session._FEEDBACK) - resident
        specs = [SimpleNamespace(name=name, direction="out" if name in pure else "inout")
                 for name in session._FEEDBACK]
        metadata = [SimpleNamespace(is_distributed=False, array_extent=8) for _ in specs]
        compiled = SimpleNamespace(_get_metadata=lambda: (metadata, None, None))
        runner = SimpleNamespace(_validate_compiled_spec_abi=lambda *args: None, _check_param_abi=None,
                                 _stamp_directions=None, _l3_pure_out_names=lambda entry: pure)
        config = SimpleNamespace(distributed_config=SimpleNamespace(device_ids=list(range(8))))
        model = SimpleNamespace(ENGRAM_STORAGE="device", decode_fwd_lowlat=None)
        pack = SimpleNamespace(names=set(), aliases={})
        with patch.dict(sys.modules, {"golden.runner": runner}), patch.dict(os.environ, V41_EVAL_VERSION_MODE="latest"):
            eval.program.validate_abi(compiled, specs, "device")
            with patch.object(session, "_resident_outputs", return_value=resident):
                with self.assertRaisesRegex(ValueError, "Pipelined decode feedback"):
                    session.run_cases(model, compiled, config, [], pack, None, Path("unused"), pipelined=True)
            next(s for s in specs if s.name == "committed").direction = "in"
            with self.assertRaisesRegex(ValueError, "feedback directions"):
                eval.program.validate_abi(compiled, specs, "device")

    def test_synchronous_array_feedback_uses_host_slot_and_reads_state(self):
        from scripts.v41_lowlat_eval import session

        values, options = _step(5)
        specs = [SimpleNamespace(name=name, shape=value.shape, dtype=value.dtype)
                 for name, value in values.items()]
        host = session._step_buffers(specs)
        buffers = dict(values)
        for name in session.STEP_OUTPUTS:
            host[name].copy_(values[name])
            buffers[name] = host[name]
        copied = []

        def read(source, target):
            copied.append(source)
            target.copy_(source)

        outputs = session._read_step(SimpleNamespace(copy_stacked_from=read), buffers, host, True)
        self.assertEqual(validation.verify_step(outputs, **options), [0, 1, 2, 3, 9])
        self.assertEqual(len(copied), 2)
        self.assertIs(copied[0], buffers["state_tokens"])
        self.assertIs(copied[1], buffers["state_meta"])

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

    def test_latency_replay_detection_and_compile_kwargs(self):
        def legacy_host(slot_ids):
            return slot_ids

        def replay_host(slot_ids, latency_replay=False):
            return slot_ids

        legacy_entry = SimpleNamespace(_func=legacy_host)
        replay_entry = SimpleNamespace(_func=replay_host)
        self.assertFalse(eval.program.has_latency_replay(legacy_entry))
        self.assertTrue(eval.program.has_latency_replay(replay_entry))
        self.assertEqual(eval.program.replay_accept(SimpleNamespace(decode_fwd_lowlat=legacy_entry)), 5)
        self.assertEqual(
            eval.program.replay_accept(SimpleNamespace(decode_fwd_lowlat=replay_entry, REPLAY_TOKENS=6)), 6
        )
        with self.assertRaisesRegex(ValueError, "replay acceptance"):
            eval.program.replay_accept(SimpleNamespace(decode_fwd_lowlat=replay_entry, REPLAY_TOKENS=7))

        # Verify compile_model passes latency_replay=True only when declared by the host entry.
        for label, entry, expected_kwargs in (
            ("legacy", legacy_entry, {}),
            ("pr2418", replay_entry, {"latency_replay": True}),
        ):
            with self.subTest(label=label), tempfile.TemporaryDirectory() as root:
                work = Path(root)
                calls = []

                def fake_compile(*, config, **kwargs):
                    calls.append(kwargs)
                    out = Path(config.save_kernels_dir)
                    (out / "orchestration").mkdir(parents=True, exist_ok=True)
                    for rel in ("distributed_meta.json", "binary_manifest.json", "orchestration/host_orch.py"):
                        (out / rel).write_text("{}")
                    return SimpleNamespace(output_dir=str(out))

                entry.compile = fake_compile
                entry.param_names = ("engram_scales", "slot_ids")
                model = SimpleNamespace(ENGRAM_STORAGE="device", decode_fwd_lowlat=entry)
                fake_passes = SimpleNamespace(
                    PassContext=lambda *a, **kw: contextlib.nullcontext(),
                    runtime_kind_from_name=lambda n: n,
                    get_default_verification_level=lambda: 0,
                    get_default_diagnostic_phase=lambda: 0,
                )
                fake_prebuilt = SimpleNamespace(BuildKind=SimpleNamespace(DISTRIBUTED="dist"),
                                                prepare_prebuilt=lambda *a, **kw: None)
                fake_manifest = SimpleNamespace(MANIFEST_NAME="manifest.ready",
                                                encode_manifest=lambda m: b"{}",
                                                make_manifest=lambda *a, **kw: {})
                mods = {
                    "pypto.pypto_core": SimpleNamespace(passes=fake_passes),
                    "pypto.runtime._prebuilt": fake_prebuilt,
                    "pypto.jit._artifact_manifest": fake_manifest,
                }
                with (patch.dict(sys.modules, mods),
                      patch.dict(os.environ, V41_EVAL_VERSION_MODE="fixed"),
                      patch.object(eval.program, "run_config",
                                   side_effect=lambda devs, **kw: SimpleNamespace(**kw)),
                      patch.object(eval.program, "_ready_handle",
                                   return_value=SimpleNamespace(key="k", spec="s")),
                      contextlib.redirect_stdout(io.StringIO())):
                    eval.program.compile_model(work, model, "key-" + label, 8)
                self.assertEqual(calls, [expected_kwargs])

        fake_tools = SimpleNamespace(usable=True, digest="tool-digest")
        with (patch.dict(sys.modules, {"pypto.jit._toolchain": SimpleNamespace(capture_toolchain=lambda *a: fake_tools)}),
              patch.dict(os.environ, V41_EVAL_VERSION_MODE="fixed"),
              patch.object(eval.program, "ROOT", Path(__file__).resolve().parents[2])):
            k5 = eval.program.build_key(8, "real", "host", layout="native", fixed_accept=5)
            k6 = eval.program.build_key(8, "real", "host", layout="native", fixed_accept=6)
            self.assertNotEqual(k5, k6)
            with self.assertRaisesRegex(ValueError, "fixed acceptance"):
                eval.program.build_key(8, "real", "host", layout="native", fixed_accept=7)

    def _feedback_run(self, corrupt=None, *, accept=5):
        from scripts.v41_lowlat_eval import session

        out, _ = _step(1)
        out["first_query_positions"] = torch.zeros(8, 1, dtype=torch.int32)
        specs = [SimpleNamespace(name=k, shape=t.shape, dtype=t.dtype) for k, t in out.items()]
        entry_fn = (lambda latency_replay=False: None) if accept == 6 else (lambda: None)
        model = SimpleNamespace(ENGRAM_STORAGE="device", decode_fwd_lowlat=SimpleNamespace(_func=entry_fn),
                                REPLAY_TOKENS=accept, VOCAB=12, REJECTION_STATE_META_WIDTH=100,
                                STATE_ENGRAM_HISTORY_START=8)
        data = dict(metadata=dict(steps=4, warmup=1, rounds=3, anchor=100, temperature=0., limit=1024),
                    tensors=dict(engram_token_map=torch.empty(0), generations=torch.tensor([7]),
                                 state_tokens=torch.zeros(1, 8), state_meta=torch.zeros(1, 100)),
                    current_token=0, history=[2, 3, 4])
        submissions = []
        reads = []
        outstanding = set()

        def submit(program, *args, config):
            step = len(submissions)
            self.assertIs(program, compiled)
            self.assertEqual(outstanding, set() if step < 2 else {step - 1})
            bound = dict(zip(out, args))
            submissions.append(bound)
            outstanding.add(step)

            def result():
                self.assertEqual(min(outstanding), step)
                outstanding.remove(step)
                feedback, _ = _step(accept if step else 1)
                if step:
                    feedback["accepted_ids"][:, 0, :accept - 1] += 1
                else:
                    feedback["active_widths"].fill_(1)
                pos = 101 + accept * step
                feedback["first_query_positions"] = torch.full((8, 1), pos)
                feedback["state_meta"][:, 0, 2:4] = pos
                tail = [accept - 1, accept - 2, accept - 3] if step else [0, 2, 3]
                feedback["state_meta"][:, 0, 8:11] = torch.tensor(tail)
                if corrupt:
                    corrupt(step, feedback)
                for name, value in feedback.items():
                    bound[name].copy_(value)
            return SimpleNamespace(result=result)

        def read(src, dst):
            self.assertFalse(outstanding)
            reads.append(len(submissions))
            dst.copy_(src)

        worker = SimpleNamespace(submit=submit, copy_stacked_from=read, _submit_native_dispatch=lambda *args: None)
        compiled = SimpleNamespace(prepare=lambda *args, **kwargs: contextlib.nullcontext(worker),
                                   _get_metadata=lambda: (specs, None, None))
        config = SimpleNamespace(distributed_config=SimpleNamespace(device_ids=tuple(range(8))))
        pack = SimpleNamespace(aliases={}, names=set(), inherited_host_tensors=lambda: (), upload=lambda *args: None)
        mocks = {"golden.runner": SimpleNamespace(_l3_pure_out_names=lambda program: set(session._FEEDBACK),
                                                  _strip_ssa_suffix=lambda name: name)}
        samples = {metric: [[1] * 8 for _ in range(4)] for metric in ("device_wall_us", "aicore_wall_us")}
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ, V41_EVAL_VERSION_MODE="latest"))
            stack.enter_context(patch.dict(sys.modules, mocks))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(patch.object(session, "_engram", return_value={}))
            stack.enter_context(patch.object(session, "_allocate", side_effect=lambda stack, w, specs:
                                              {s.name: torch.empty_like(out[s.name]) for s in specs}))
            stack.enter_context(patch.object(session, "_upload"))
            stack.enter_context(patch.object(session, "capture_trace", return_value=contextlib.nullcontext()))
            stack.enter_context(patch.object(session, "parse_trace", return_value=samples))
            result, = session.run_cases(model, compiled, config, [(data, specs)], pack, None, Path("unused"),
                                        pipelined=True)
        self.assertEqual(reads, [1, 1, 4, 4])
        for name in session._FEEDBACK:
            self.assertTrue(submissions[0][name].is_shared())
            self.assertIsNot(submissions[0][name], submissions[1][name])
            self.assertIs(submissions[0][name], submissions[2][name])
        for name in ("state_tokens", "state_meta"):
            self.assertIs(submissions[0][name], submissions[1][name])
        return result

    def test_two_ordered_steps_share_device_history(self):
        row = self._feedback_run()
        self.assertEqual(row["accepted_counts"], [1, 5, 5, 5])
        self.assertEqual(row["final_anchor"], 116)
        self.assertEqual(row["replay_mode"], "ordered_two_inflight")
        results = row["host_result_monotonic_ns"]
        self.assertEqual(len(results), 4)
        self.assertEqual(results, sorted(results))
        self.assertEqual(row["state_checks"], "first_last")
        self.assertEqual(len(set(row["step_digests"])), 4)

    def test_two_ordered_steps_fixed_six_replay(self):
        row = self._feedback_run(accept=6)
        self.assertEqual(row["accepted_counts"], [1, 6, 6, 6])
        self.assertEqual(row["final_anchor"], 119)
        self.assertEqual(row["replay_mode"], "ordered_two_inflight")
        self.assertEqual(len(set(row["step_digests"])), 4)

    def test_intermediate_feedback_survives_slot_reuse(self):
        from scripts.v41_lowlat_eval import session

        baseline = self._feedback_run()
        events = []

        def returned(step, out):
            events.append(("result", step))
            if step == 1:
                out["confidences"].fill_(0.75)
            if step == 2:
                out["accepted_ids"][:, 0, 5:].fill_(-1)  # Inactive suffix must not enter the digest.

        def check(outputs, **kwargs):
            events.append(("check", kwargs["anchor"]))
            return validation.verify_feedback(outputs, **kwargs)

        with patch.object(session, "verify_feedback", side_effect=check):
            row = self._feedback_run(returned)
        self.assertEqual(events, [("result", 0), ("check", 100), ("result", 1), ("result", 2),
                                  ("result", 3), ("check", 101), ("check", 106), ("check", 111)])
        differences = [i for i, pair in enumerate(zip(row["step_digests"], baseline["step_digests"]))
                       if pair[0] != pair[1]]
        self.assertEqual(differences, [1])

    def test_invalid_live_prefix_stops_submission_and_drains_next_step(self):
        for name, value in (("accepted_counts", 9), ("accepted_ids", 12)):
            returned = []

            def corrupt(step, out):
                returned.append(step)
                if step == 1:
                    out[name][0].flatten()[0] = value

            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "step 1"):
                self._feedback_run(corrupt)
            self.assertEqual(returned, [0, 1, 2])

    def test_feedback_and_boundary_failures(self):
        for step, name in [(0, "state_meta"), (1, "first_query_positions"), (2, "committed"),
                           (2, "accepted_ids"), (3, "state_tokens")]:
            def corrupt(index, out):
                if index == step:
                    out[name][-1].flatten()[0] = -1
            with self.subTest(step=step, name=name), self.assertRaises(ValueError):
                self._feedback_run(corrupt)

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
            stack.enter_context(patch.dict(os.environ, V41_EVAL_VERSION_MODE="fixed"))
            stack.enter_context(patch.dict(sys.modules, mocks))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(patch.object(session, "_engram", return_value={}))
            stack.enter_context(patch.object(session, "_allocate", return_value={}))
            stack.enter_context(patch.object(session, "_decode", side_effect=decode))
            stack.enter_context(patch.object(session, "capture_trace", return_value=contextlib.nullcontext()))
            stack.enter_context(patch.object(session, "parse_trace", return_value=samples))
            result = session.run_cases(model, compiled, config, cases, pack, None, Path("unused"),
                                       check_replay=True, diagnostics=diagnostics, pipelined=True)
        self.assertEqual(visited, [0, 2, 0, 2])
        self.assertEqual([item["rank"] for item in diagnostics], [0, 2])
        self.assertEqual([item["samples"]["device_wall_us"][0][0] for item in result], [2, 5])
        for item in result:
            self.assertEqual(item["step_digests"], item["replay_digests"])
            self.assertEqual(item["replay_mode"], "synchronous")
            self.assertEqual(item["state_checks"], "every_step")

    def test_layout_defaults_and_fixed_model(self):
        self.assertEqual(eval.program.routed_layout("latest", None), "nz")
        self.assertEqual(eval.program.routed_layout("fixed", None), "native")
        args = eval.parser().parse_args(["prepare", "--routed-layout", "native"])
        self.assertEqual(eval.program.routed_layout("latest", args.routed_layout), "native")
        with self.assertRaisesRegex(ValueError, "Fixed"):
            eval.program.routed_layout("fixed", "nz")

    def test_tp8_overlap_requires_explicit_perf_request(self):
        parser = eval.parser()
        for command in ("perf", "run"):
            self.assertFalse(parser.parse_args([command]).two_inflight)
        self.assertTrue(parser.parse_args(["perf", "--two-inflight"]).two_inflight)
        with contextlib.redirect_stderr(io.StringIO()):
            for command in (["run"], ["perf", "--check-replay"]):
                with self.assertRaises(SystemExit):
                    parser.parse_args([*command, "--two-inflight"])

    def test_independent_options(self):
        with patch.dict(os.environ, TASK_DEVICE="7,6,5,4,3,2,1,0"):
            self.assertEqual(eval.parser().parse_args(["run"]).device, tuple(reversed(range(8))))
        with contextlib.redirect_stderr(io.StringIO()):
            for args in (["prepare", "--ep-mode", "8"], ["run", "--device", "0,0"],
                         ["prepare", "--tp", "2"], ["prepare", "--tp", "4"], ["prepare", "--smoke"],
                         ["unknown"], ["prepare", "--contexts", "1,1"], ["prepare", "--request", "1"],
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
            args.contexts = (262144,)
            with self.assertRaisesRegex(ValueError, "explicit full Serving"):
                eval._snapshots(args, root, identity)
            custom = root / "custom-256k"
            custom.mkdir()
            (custom / "manifest.json").write_text(json.dumps({
                "format": "v41_dspark_snapshot_v1", "world_size": 8,
                "pool_geometry": {"prompt_tokens": 262144, "requests_per_rank": 1},
                "dump_config": {"checkpoint_identity": identity},
            }))
            args.snapshot_dir = [custom]
            self.assertEqual(eval._snapshots(args, root, identity), [custom.resolve()])
            args.contexts = (16384,)
            args.snapshot_dir = None
            self.assertEqual(eval._snapshots(args, root, identity), paths[:1])
            args.snapshot_dir = [paths[1]]
            with self.assertRaises(ValueError):
                eval._snapshots(args, root, identity)
            args.snapshot_dir = None
            with patch.object(dataset_kv, "verified_snapshot", side_effect=FileNotFoundError):
                with self.assertRaises(FileNotFoundError):
                    eval._snapshots(args, root, identity)

    def test_256k_custom_plan_skips_natural_accuracy_lock(self):
        from scripts.v41_lowlat_eval.scenario import PLAN, scenario_fields

        case = {
            "prompt_tokens": 262144, "rank": 0, "request": 0,
            "snapshot_validation": "custom_256k_performance",
            "dataset_id": "d" * 64, "prompt_sha256": "p" * 64,
            "snapshot_id": "s" * 32, "checkpoint_identity": "c" * 64,
            "capture_pins": {"pypto": "a" * 40}, "serving_build": "b" * 40,
            "model_source_identity": "m" * 64,
        }
        plan = dict(format=PLAN, **scenario_fields(), routed_layout="nz", engram_storage="device",
                    warmup=10, rounds=100, dataset_id=dataset.default_directory().name,
                    checkpoint_identity="c" * 64, cases=[case])
        with patch.object(dataset_kv, "verified_snapshot", side_effect=AssertionError("lock lookup")):
            eval._check_dataset_plan(plan)

    def test_256k_accuracy_is_rejected(self):
        from scripts.v41_lowlat_eval.scenario import PLAN, scenario_fields

        with tempfile.TemporaryDirectory() as directory:
            plan = dict(format=PLAN, **scenario_fields(), routed_layout="nz", engram_storage="device",
                        warmup=10, rounds=100, cases=[{"prompt_tokens": 262144}])
            (Path(directory) / "plan.json").write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError, "accuracy is not supported"):
                eval.main(["accuracy", "--workdir", directory])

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
