# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CPU checks of the two DSpark Calendar contracts and scoped option forwarding."""

from contextlib import ExitStack
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from scripts.v41_dspark_eval import calendar_compat as compat


def _legacy_setter(call_config, run_config):
    options = run_config.run_options() if isinstance(run_config, RunConfig) else run_config
    call_config.outer_calendar_hash = options.outer_calendar_hash if options is not None else 0
    if options is not None:
        call_config.calendar_pgo_mode = options.calendar_pgo_mode


class RunConfig:
    def __init__(self, bucket=0, mode=1):
        self.outer_calendar_hash = bucket
        self.calendar_pgo_mode = mode

    def run_options(self):
        return self


class Native:
    __slots__ = ("calendar_pgo_mode",)


def _case(ep):
    return SimpleNamespace(ep_mode=ep, eplb=ep == 64, accept_control=ep == 64, engram_mode="device-full",
                           routing_mode="balanced" if ep == 64 else "real", lm_head_tp=1 if ep == 64 else 8)


def _generated(directory, cfg):
    chip = compat._chip(cfg)
    host, native = compat._paths(directory, chip)
    for path in (host, native):
        path.parent.mkdir(parents=True)
    group = f"""\
_ta_0.add_scalar(first_moe_tokens__ssa_v0)
_ta_0.add_scalar(first_attn_tokens__ssa_v0)
_submit_chip(orch, callables["{chip}"], _ta_0, config, workers=_ta_0_workers, outer_calendar_hash=0)
"""
    rank = f"""\
attn_empty__ssa_v0 = int((int(local_attn_tokens__ssa_v0) <= 0))
moe_empty__ssa_v0 = int((int(local_moe_tokens__ssa_v0) <= 0))
outer_hash__ssa_v0 = ((attn_empty__ssa_v0 * 2) + moe_empty__ssa_v0)
_ta_1.add_scalar(local_moe_tokens__ssa_v0)
_ta_1.add_scalar(local_attn_tokens__ssa_v0)
_submit_chip(orch, callables["{chip}"], _ta_1, config, worker=rank__idx_v0, outer_calendar_hash=outer_hash__ssa_v0)
"""
    host.write_text(group + ("" if cfg.accept_control else rank) + compat._OLD_SUBMIT)
    native.write_text(compat._ENTRY + "\n" + compat._COUNTS + "    rt_submit_graph(&inner, args, cfg, key);\n}\n")
    return host, native


class CalendarCompatibilityTests(unittest.TestCase):
    def test_only_removed_outer_option_with_known_legacy_writer(self):
        self.assertTrue(compat._needs_migration(Native, _legacy_setter))
        self.assertFalse(compat._needs_migration(type("Legacy", (), {"outer_calendar_hash": None}), _legacy_setter))
        self.assertFalse(compat._needs_migration(Native, lambda config, run: None))
        def changed_setter(config, run):
            config.other_field = run.outer_calendar_hash

        with self.assertRaisesRegex(ValueError, "Unrecognized"):
            compat._needs_migration(Native, changed_setter)
        with patch.dict(os.environ, V41_EVAL_VERSION_MODE="fixed"):
            self.assertIsNone(compat.identity())
            self.assertFalse(compat.prepare(Path("missing"), _case(8)))
        self.assertFalse(compat.prepare(Path("missing"), _case(16)))

    def test_controlled_replay_has_one_bucket_for_all_expert_topologies(self):
        for ep in (8, 16, 32, 64):
            with self.subTest(ep=ep), tempfile.TemporaryDirectory() as tmp, patch.object(compat, "_runner"):
                cfg = _case(ep)
                cfg.accept_control = True
                root = Path(tmp)
                _, native = _generated(root, cfg)
                self.assertTrue(compat.prepare(root, cfg))
                self.assertIn("rt_set_outer_calendar_hash(0);", native.read_text())

    def test_failed_worker_setup_restores_dispatch(self):
        from scripts.v41_dspark_eval import runtime

        runner = SimpleNamespace(_apply_dispatch_overrides=_legacy_setter)
        with tempfile.TemporaryDirectory() as tmp, patch.object(compat, "_runner", return_value=runner):
            session = runtime.StandaloneDSparkSession.__new__(runtime.StandaloneDSparkSession)
            session.artifact_dir, session.cfg, session.run_config = Path(tmp), _case(8), RunConfig()
            session.synthetic_weights, session.host_slots, session.devices = True, (), range(8)
            session.manifest, session._stack, session.compiled = {}, ExitStack(), object()
            session.worker = session.weights = None
            directory = session.artifact_dir / "compiled"
            _generated(directory, session.cfg)
            self.assertTrue(compat.prepare(directory, session.cfg))

            def fail(*args, **kwargs):
                self.assertIsNot(runner._apply_dispatch_overrides, _legacy_setter)
                raise RuntimeError("worker startup failed")

            with patch.object(runtime, "prepare_persistent", fail), self.assertRaisesRegex(RuntimeError, "startup"):
                with session:
                    self.fail("Session should not start")
            self.assertIs(runner._apply_dispatch_overrides, _legacy_setter)

    def test_group_and_rank_buckets_move_to_native_entry(self):
        for ep in (8, 64):
            with self.subTest(ep=ep), tempfile.TemporaryDirectory() as tmp, patch.object(compat, "_runner"):
                directory = Path(tmp)
                cfg = _case(ep)
                host, native = _generated(directory, cfg)
                self.assertTrue(compat.prepare(directory, cfg))
                source = native.read_text()
                self.assertEqual(source.count("rt_set_outer_calendar_hash("), 1)
                expected = "2ULL * (local_attn_tokens <= 0) + (local_moe_tokens <= 0)" if ep == 8 else "0"
                self.assertIn(f"rt_set_outer_calendar_hash({expected});", source)
                self.assertIn("rt_submit_graph(&inner, args, cfg, key);", source)
                self.assertNotIn("config.outer_calendar_hash", host.read_text())
                namespace = {}
                exec(host.read_text()[host.read_text().index("def _submit_chip("):], namespace)
                submit = namespace["_submit_chip"]
                orch, config = Mock(), Native()
                submit(orch, "chip", "args", config, workers=[0, 1], outer_calendar_hash=0)
                orch.submit_next_level_group.assert_called_once_with("chip", "args", config, workers=[0, 1])
                submit(orch, "chip", "args", config, worker=1, outer_calendar_hash=3)
                orch.submit_next_level.assert_called_once_with("chip", "args", config, worker=1)
                with self.assertRaisesRegex(ValueError, "bucket"):
                    submit(orch, "chip", "args", config, workers=[0, 1], outer_calendar_hash=3)

    def test_reject_changed_semantics_before_writing_either_source(self):
        for before, after in [
            ("_ta_1.add_scalar(local_moe", "_ta_1.add_scalar(local_wrong"),
            ("outer_calendar_hash=0", "outer_calendar_hash=99"),
            ("attn_empty__ssa_v0 * 2", "attn_empty__ssa_v0 * 4"),
            ("orch_args.scalar<int32_t>(0)", "orch_args.scalar<int32_t>(1)"),
            ("rt_submit_graph(", "rt_set_outer_calendar_hash(17); rt_submit_graph("),
        ]:
            with self.subTest(before=before), tempfile.TemporaryDirectory() as tmp, patch.object(compat, "_runner"):
                root = Path(tmp)
                paths = _generated(root, _case(8))
                for path in paths:
                    path.write_text(path.read_text().replace(before, after))
                original = [p.read_bytes() for p in paths]
                with self.assertRaises(ValueError):
                    compat.prepare(root, _case(8))
                self.assertEqual([p.read_bytes() for p in paths], original)

    def test_scoped_config_only_changes_migrated_session(self):
        runner = SimpleNamespace(_apply_dispatch_overrides=_legacy_setter)
        with tempfile.TemporaryDirectory() as tmp, patch.object(compat, "_runner", return_value=runner):
            root, cfg, run = Path(tmp), _case(8), RunConfig()
            _generated(root, cfg)
            with self.assertRaisesRegex(ValueError, "Rerun prepare"), compat.dispatch(root, cfg, run):
                self.fail("Unmigrated entries cannot dispatch")
            self.assertTrue(compat.prepare(root, cfg))
            with self.assertRaisesRegex(ValueError, "Cannot override"), compat.dispatch(root, cfg, run):
                for mode in (0, 1, 2):
                    native, run.calendar_pgo_mode = Native(), mode
                    runner._apply_dispatch_overrides(native, run)
                    self.assertEqual(native.calendar_pgo_mode, mode)
                    self.assertFalse(hasattr(native, "outer_calendar_hash"))
                other = RunConfig(bucket=19)
                untouched = SimpleNamespace()
                runner._apply_dispatch_overrides(untouched, other)
                self.assertEqual(untouched.outer_calendar_hash, 19)
                run.outer_calendar_hash = 123
                runner._apply_dispatch_overrides(Native(), run)
            self.assertIs(runner._apply_dispatch_overrides, _legacy_setter)
            (root / "binary_manifest.json").touch()
            with self.assertRaisesRegex(ValueError, "fresh codegen"):
                compat.prepare(root, cfg)
