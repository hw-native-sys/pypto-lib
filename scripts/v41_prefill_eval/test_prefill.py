# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exercise the prefill matrix, queue safety and daily publication gates without devices."""

from argparse import Namespace
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common.init_engram import adapt_worker
import board
import provision
import check_pairs
import daily
from provision import ORDER, _adapt_forward, _native_capacity, case_dir, flags, metadata, natural_case


class PrefillTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_removed_sdma_option(self):
        def validate(options):
            if "enable_sdma" in options:
                raise TypeError("Worker no longer accepts enable_sdma")

        class Worker:
            def __init__(self, **options):
                validate(options)
                self.options = options

        adapt_worker(Worker, validate)
        self.assertEqual(Worker(enable_sdma=False, level=3).options, {"level": 3})
        with self.assertRaises(TypeError):
            Worker(enable_sdma=True)
        with self.assertRaises(TypeError):
            adapt_worker(Worker, lambda _: (_ for _ in ()).throw(TypeError("unrelated")))

    def test_matrix(self):
        self.assertEqual(ORDER, (4096, 2048, 8192, 16384, 32768))
        for n in ORDER:
            args = flags(n)
            self.assertEqual(args[-1], "--force-physical-routing")
            cfg = dict(zip(args[:-1:2], args[1:-1:2], strict=True))
            q = min(n, 4096)
            self.assertEqual(cfg["--query-lens"].split(","), [str(q)] * (n // q))
            self.assertEqual(cfg["--replay-lens"].split(","), ["140"] * (n // q))
            self.assertEqual(cfg["--start-pos"].split(","), [str(131072 - q)] * (n // q))
            self.assertEqual(cfg["--capacity"], str(n))
            for opt, expected in (
                ("ep", 8),
                ("dp", 8),
                ("cp", 1),
                ("lm-head-tp", 1),
                ("prefill-physical-experts-per-rank", 52),
                ("weight-bank-size", 40),
            ):
                self.assertEqual(cfg["--" + opt], str(expected))
            self.assertEqual(len(check_pairs.route_counts(n, 0)), 8)
            for rank in range(8):
                counts = check_pairs.route_counts(n, rank)
                self.assertEqual(sum(map(sum, counts)), 6 * n)
                self.assertTrue(all(len(c) == 52 for c in counts))
        with self.assertRaises(ValueError):
            flags(12288)

    def test_native_capacity_requires_both_kernels_and_indexer(self):
        config = self.root / "config.py"
        config.write_text("PREFILL_MAX_TOKENS = 8192\n")
        self.assertFalse(_native_capacity(self.root))
        config.write_text("PREFILL_MAX_TOKENS = 32768\n")
        (self.root / "kernels").mkdir()
        for filename, text in (
            ("hc.py", "#define MHC_REPLAY_ROWS {max(MOE_TOKENS, 8192)}"),
            ("kernels/mhc.cpp", "kMaxRows = MHC_REPLAY_ROWS;"),
            ("prefill_moe.py", "#define MOE_PREFILL_ROWS {MOE_TOKENS}"),
            ("kernels/megamoe.cpp", "kMaxTokensPerRank = MOE_PREFILL_ROWS;"),
            ("prefill_indexer.py", "logits_width = (pl.min(max_row_keys, MAX_REQUEST_KEYS) + 255)\n"
             "row_keys = pl.min(max_row_keys, MAX_REQUEST_KEYS)"),
        ):
            (self.root / filename).write_text(text)
        self.assertTrue(_native_capacity(self.root))
        (self.root / "kernels/megamoe.cpp").write_text("kMaxTokensPerRank = 8192;")
        with self.assertRaisesRegex(ValueError, "megamoe.cpp"):
            _native_capacity(self.root)
        config.write_text("PREFILL_MAX_TOKENS = 327680\n")
        with self.assertRaisesRegex(ValueError, "token limit"):
            _native_capacity(self.root)

    def test_16k_writer_is_source_and_capacity_specific(self):
        from hashlib import sha256

        (self.root / "kernels").mkdir()
        entry = self.root / "prefill_fwd.py"
        selector = "STAGE_REUSE_SLOTS = CP_SIZE == 1 and CAPACITY > LOCAL_SLOT_ROWS"
        entry.write_text(selector)
        binding = self.root / "prefill_c1a_reuse.py"
        binding.write_text("LOCAL_SLOT_ROWS = 16384")
        kernel = self.root / "kernels/prefill_reuse_qkv.hpp"
        kernel.write_text("writer")
        self.assertFalse(provision._stage_writer_at_limit(self.root, 16384))
        hashes = [sha256(f.read_bytes()).digest() for f in (entry, binding, kernel)]
        with patch.object(provision, "_STAGED_WRITER_16K", {sha256(b"".join(hashes)).hexdigest()}):
            for n in ORDER:
                if n != 16384:
                    self.assertFalse(provision._stage_writer_at_limit(self.root, n))
            for item in (entry, binding, kernel):
                original = item.read_bytes()
                item.write_bytes(original + b"\n")
                self.assertFalse(provision._stage_writer_at_limit(self.root, 16384))
                item.write_bytes(original)
            self.assertEqual(entry.read_text(), selector)
            self.assertTrue(provision._stage_writer_at_limit(self.root, 16384))
            self.assertEqual(entry.read_text(), selector.replace(" > ", " >= "))
            self.assertFalse(provision._stage_writer_at_limit(self.root, 16384))
            self.assertEqual(kernel.read_text(), "writer")

    def test_overlay_preserves_draft_matrix_and_full_vocabulary(self):
        entry = (
            "vocab_rows = max(1, CAPACITY) + 17\n"
            "specs = build_tensor_specs(args, dspark=True, max_seq_len=max_seq_len)\n"
            "fn=l3_prefill_fwd_dspark if args.runtime_dir else l3_prefill_fwd_dspark.specialize(),\n"
        )
        for n in ORDER:
            result = _adapt_forward(entry, n)
            self.assertIn("vocab_rows = VOCAB", result)
            self.assertIn(f"dspark={n <= 8192}", result)
            self.assertEqual("fn=l3_prefill_fwd_dspark " in result, n <= 8192)
        for changed in (entry + entry, entry.replace("dspark=True", "dspark=auto")):
            with self.assertRaises(ValueError):
                _adapt_forward(changed, 16384)

    def test_natural_input_is_isolated(self):
        case = case_dir(self.root, 4096)
        model = case / "src/models/deepseek_v4_1_flash"
        model.mkdir(parents=True)
        moe = model / "prefill_moe.py"
        moe.write_text(
            "limit = (1024 if FORCE_PHYSICAL_ROUTING else _logical_limit)\ndispatch_indices = indices\n"
        )
        for name in ("inject_kv.py", "tokens", "tmp-dir", "initial-writes.pt", "binaries-ready"):
            (case / name).touch()
        (self.root / "resolved.sh").touch()
        (self.root / "real-di").mkdir()
        (self.root / "real-di/fixed-input.json").touch()
        (self.root / "real-di/real-4096").mkdir()
        root = natural_case(self.root)
        natural = case_dir(root, 4096)
        self.assertIn("_logical_limit + 32", (natural / moe.relative_to(case)).read_text())
        self.assertNotIn("+ 32", moe.read_text())
        self.assertNotIn("--force-physical-routing", (natural / "flags").read_text())
        self.assertTrue((natural / "accuracy-only").is_file())
        self.assertTrue((root / "real-di/fixed-input.json").samefile(self.root / "real-di/fixed-input.json"))
        self.assertFalse((root / "real-di/real-4096").exists())
        self.assertFalse((natural / "initial-writes.pt").exists())
        self.assertFalse((natural / "binaries-ready").exists())

    def test_private_checkpoint_view(self):
        model = self.root / "model"
        model.mkdir()
        original = {"text_config": {"engram_vocab_size": 16000000}}
        (model / "config.json").write_text(json.dumps(original))
        (model / "bank").touch()
        dest = self.root / "view"
        metadata(model, dest)
        self.assertTrue((dest / "bank").samefile(model / "bank"))
        self.assertEqual(
            json.loads((dest / "config.json").read_text())["text_config"]["engram_vocab_size"], 4000000
        )
        self.assertEqual(json.loads((model / "config.json").read_text()), original)

    def test_queue_retry_and_recovery(self):
        shell = board.command(self.root / "path with spaces", {"DI_RESULT": "x $var"})
        self.assertIn('"$TASK_DEVICE"', shell)
        self.assertIn("DI_RESULT=x $var", shlex.split(shell))
        replies = [
            subprocess.CompletedProcess([], 75, "", "retry"),
            subprocess.CompletedProcess([], 0, "task_123_456\n", ""),
            None,
            None,
        ]
        with (
            patch.object(board.subprocess, "run", side_effect=replies) as run,
            patch.object(board, "query", side_effect=["pending", "running", board.OK, board.OK]),
            patch.object(board.time, "sleep"),
        ):
            board.submit(self.root, shell)
            board.submit(self.root, shell)
            with self.assertRaises(ValueError):
                board.submit(self.root, shell + " --other")
        self.assertEqual(run.call_count, 4)
        self.assertEqual(run.call_args_list[0].args[0][1:5], ["--device", "auto", "--device-num", "8"])
        self.assertEqual((self.root / "task-id").read_text().strip(), "task_123_456")
        options = run.call_args_list[0].args[0]
        self.assertEqual(options[options.index("--timeout") + 1], "14400")
        self.assertEqual(options[options.index("--max-time") + 1], "179")

    def test_queue_budget_excludes_board_runtime(self):
        with (
            patch.object(board.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "task_123")),
            patch.object(board, "query", side_effect=["pending", "pending", "cancelled"]),
            patch.object(board.time, "monotonic", side_effect=[0, 3601, 14400]),
            patch.object(board.time, "sleep") as sleep,
            self.assertRaisesRegex(RuntimeError, "cancelled"),
        ):
            board.submit(self.root, "run")
        sleep.assert_called_once_with(8)

    def test_status_timeout_reuses_pending_id(self):
        with (
            patch.object(
                board.subprocess,
                "check_output",
                side_effect=[subprocess.TimeoutExpired("task-submit", 90), "pending\n"],
            ) as query,
            patch.object(board.time, "sleep"),
        ):
            self.assertEqual(board.query("--status", "task_1"), "pending")
            self.assertEqual(query.call_count, 2)
            self.assertEqual(query.call_args_list[0], query.call_args_list[1])

    def test_capture_order_and_modes(self):
        root = self.root / "real-di"
        root.mkdir()
        (root / "real-moe-dir").write_text("/private/bank")
        (root / "real-moe-ready").touch()
        with (
            patch.dict(os.environ, PREFILL_DI_SOURCE="/ref", PREFILL_DI_PYTHON="/python"),
            patch.object(board, "submit") as submit,
        ):
            with self.assertRaises(FileNotFoundError):
                board.capture(self.root, 2048)
            board.capture(self.root, 4096)
            self.assertIn("DI_EXPORT_DENSE_BANK=1", submit.call_args.args[1])
            (root / "real-4096/task-status").write_text(board.OK)
            for n in ORDER[1:]:
                board.capture(self.root, n)
                cmd = submit.call_args.args[1]
                self.assertIn(f"DI_NEXTN={5 if n <= 8192 else 0} ", cmd)
                self.assertIn(f"DI_NONCACHED={min(n, 4096)} ", cmd)
                self.assertIn("DI_EXPORT_DENSE_BANK=0", cmd)
                self.assertIn("DI_SHARED_ENGRAM_FIXTURE=1 ", cmd)
            self.assertEqual(submit.call_count, 5)
            board.capture(self.root, 4096, natural=True)
            cmd = submit.call_args.args[1]
            self.assertIn("DI_ACCURACY_ONLY=1 ", cmd)
            self.assertIn("DI_SHARED_ENGRAM_FIXTURE=0 ", cmd)
        self.assertEqual(case_dir(self.root, 4096).name, "pypto-real-4k")

    def test_failed_daily_never_publishes(self):
        args = Namespace(
            state=self.root,
            cache=self.root / "cache",
            stage=self.root / "stage",
            check_only=False,
            refresh=True,
        )
        (self.root / "driver.sha").write_text("driver")
        with (
            patch.object(daily, "git", side_effect=["driver", ""]),
            patch.object(daily.subprocess, "run", side_effect=RuntimeError("sync failed")),
            patch.object(daily, "publish") as publish,
        ):
            with self.assertRaisesRegex(RuntimeError, "sync failed"):
                daily.daily(args)
            publish.assert_not_called()
        self.assertEqual(list(args.stage.iterdir()), [])
        (status,) = (self.root / "run").glob("*/status.json")
        self.assertEqual(json.loads(status.read_text())["phase"], "failed")


if __name__ == "__main__":
    unittest.main()
