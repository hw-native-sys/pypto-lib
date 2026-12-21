# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check dataset isolation and rank-to-prompt evidence without a device or a checkpoint."""

from contextlib import redirect_stderr
from importlib.util import find_spec
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import accuracy
from common import prompt_bank as bank
import eval as driver
from provision import case_dir, natural_case


def dataset():
    ids = [[r] * (bank.CONTEXT - 1) + [r + 1] for r in range(8)]
    return dict(
        dataset_id="d" * 64,
        prompts=ids,
        questions=[f"Question {i}" for i in range(8)],
        answers=["3 people", *map(str, range(1, 8))],
        hashes=[bank.digest(row) for row in ids],
    )


class DatasetTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.root = self.work / "real-di"
        self.root.mkdir()
        self.pins = self.work / "versions.json"
        self.pins.write_text("{}")

    def prepare(self):
        source = self.work / "source"
        source.mkdir()
        mock = Mock(return_value=dataset())
        with patch.dict(sys.modules, {"scripts.v41_dataset.dataset": SimpleNamespace(load=mock)}):
            accuracy.prepare_dataset(self.work, source)
        source.rmdir()
        mock.assert_called_once_with(source, length=131072)
        return bank.load_manifest(self.root)

    def test_cli_rejects_late_or_relative_selection(self):
        for args in (["report", "--dataset-dir", str(self.work)], ["prepare", "--dataset-dir", "relative"]):
            with (
                patch.object(
                    sys, "argv", ["eval.py", *args, "--workdir", str(self.work), "--sources", str(self.work)]
                ),
                redirect_stderr(io.StringIO()),
            ):
                with self.assertRaises(SystemExit):
                    driver.main()

    def test_freeze_then_check_natural_copy_and_tampering(self):
        manifest = self.prepare()
        self.assertEqual(bank.identity(manifest, 0)["expected_char"], "3")
        case = case_dir(self.work, 4096)
        model = case / "src/models/deepseek_v4_1_flash"
        model.mkdir(parents=True)
        (model / "prefill_moe.py").write_text(
            "limit = (1024 if FORCE_PHYSICAL_ROUTING else _logical_limit)\ndispatch_indices = indices\n"
        )
        for filename in ("tokens", "inject_kv.py", "tmp-dir"):
            (case / filename).touch()
        (self.work / "resolved.sh").touch()
        natural = natural_case(self.work) / "real-di"
        self.assertEqual(bank.load_manifest(natural), manifest)
        self.assertEqual(bank.read_prompt(natural, manifest, 0)[0], 0)
        self.assertEqual(bank.read_prompt(self.root, manifest, 7)[0], 7)
        (self.root / "prompt-7.json").write_bytes((self.root / "fixed-input.json").read_bytes())
        with self.assertRaises(ValueError):
            bank.read_prompt(self.root, manifest, 7)
        manifest["records"][0]["answer"] = "wrong"
        (self.root / "dataset.json").write_bytes(bank.encode(manifest))
        with self.assertRaises(ValueError):
            bank.load_manifest(natural)

    def test_reject_changed_full_prompt_before_capture(self):
        data = dataset()
        data["prompts"][2][1] += 1
        with self.assertRaises(ValueError):
            bank.freeze(self.root, data)
        self.assertFalse((self.root / "fixed-input.json").exists())

    @unittest.skipUnless(find_spec("torch"), "Requires CPU PyTorch")
    def test_all_five_suffixes_and_eight_ranks(self):
        import torch

        manifest = self.prepare()
        for rank in range(8):
            ids = bank.read_prompt(self.root, manifest, rank)
            prompt = bank.identity(manifest, rank)
            self.assertEqual(prompt["question_index"], rank)
            for n in (2048, 4096, 8192, 16384, 32768):
                q = min(n, 4096)
                source = dict(
                    input_ids=torch.tensor(ids[-q:]).repeat(n // q, 1),
                    positions=torch.arange(bank.CONTEXT - q, bank.CONTEXT).repeat(n // q, 1),
                    prompt=prompt,
                )
                bank.check_suffix(source, ids, n, prompt)
                source["input_ids"][-1, -1] += 1
                with self.assertRaises(ValueError):
                    bank.check_suffix(source, ids, n, prompt)

    @unittest.skipUnless(find_spec("torch"), "Requires CPU PyTorch")
    def test_only_natural_uses_one_question_for_all_ranks(self):
        import torch

        manifest = self.prepare()
        capture = self.root / "real-4096"
        capture.mkdir()
        replay = self.work / "pypto-real-4k"
        replay.mkdir()
        (replay / "sanity.json").write_text(
            json.dumps(dict(checks=[dict(rank=r, greedy=21) for r in range(8)]))
        )
        tokenizer = SimpleNamespace(decode=lambda *a, **k: "3", get_added_tokens_decoder=dict)
        first = bank.read_prompt(self.root, manifest, 0)
        for balanced in (True, False):
            for rank in range(8):
                idx = rank if balanced else 0
                prompt = bank.identity(manifest, idx)
                ids = bank.read_prompt(self.root, manifest, idx)
                torch.save(
                    dict(
                        input_ids=torch.tensor(ids[-4096:]),
                        positions=torch.arange(126976, 131072),
                        prompt=prompt,
                    ),
                    capture / f"input-{rank}.pt",
                )
                (capture / f"greedy-{rank}.json").write_text(json.dumps(dict(rank=rank, greedy=21, **prompt)))
            result = accuracy.compare(self.work, tokenizer, first, manifest=manifest, balanced=balanced)
            self.assertEqual(
                [r["question_index"] for r in result["ranks"]], list(range(8)) if balanced else [0] * 8
            )
            with self.assertRaises(ValueError):
                accuracy.compare(self.work, tokenizer, first, manifest=manifest, balanced=not balanced)


if __name__ == "__main__":
    unittest.main()
