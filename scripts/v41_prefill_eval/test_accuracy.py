# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check Unicode handling, input identity and alignment before reporting accuracy."""

from pathlib import Path
import sys
import json
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import accuracy


class Tokenizer:
    def __init__(self, special):
        self.special = special

    def get_added_tokens_decoder(self):
        return self.special

    def decode(self, tokens, skip_special_tokens):
        assert not skip_special_tokens and len(tokens) == 1
        return {1: "4 more", 2: " answer", 3: "你好", 4: "\ufffd", 5: "[EOS]"}[tokens[0]]


class AccuracyTests(unittest.TestCase):
    def test_first_character_is_not_the_entire_token(self):
        tokenizer = Tokenizer({5: "[EOS]"})
        for token, expected in enumerate(("4", " ", "你", None, None), start=1):
            self.assertEqual(accuracy.first(tokenizer, token), dict(id=token, char=expected))
        for token in (-1, True, accuracy.VOCAB):
            with self.assertRaises(ValueError):
                accuracy.first(tokenizer, token)

    def test_pinned_prompt_bank_matches_the_shared_release(self):
        from common import prompt_bank as bank

        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from scripts.v41_dataset import dataset

        metadata = dataset.release()
        self.assertEqual(len(metadata["contexts"]["131072"]["rows"]), 8)
        records = [
            dict(question=book["question"], answer=book["answer"], input_sha256=row["sha256"])
            for book, row in zip(dataset._books(), metadata["contexts"]["131072"]["rows"], strict=True)
        ]
        manifest = dict(
            dataset_id=dataset.default_directory().name,
            records=records,
            tokenizer_sha256=metadata["tokenizer_sha256"],
        )
        self.assertEqual(bank.digest(manifest), bank.MANIFEST_SHA)
        self.assertEqual(bank.identity(manifest, 0)["expected_char"], "3")

    @staticmethod
    def _continuation(*, mismatch=False, eos=True):
        digest = "a" * 64
        ranks = []
        tokens = [21, 2, 1] if eos else list(range(64))
        for rank in range(8):
            pypto = {
                "token_ids": list(tokens),
                "eos": eos,
                "eos_index": 2 if eos else None,
                "state_checks": {"passed": True, "position": True},
                "text": "3 answer",
            }
            reference = json.loads(json.dumps(pypto))
            if mismatch and rank == 3:
                reference["token_ids"][1] += 1
            ranks.append({"rank": rank, "pypto": pypto, "reference": reference})
        return {
            "format": accuracy.CONTINUATION_FORMAT,
            "limit": 64,
            "dataset_id": "dataset",
            "question_index": 0,
            "prefill_input_digest": digest,
            "kv_provenance": {
                "pypto": {"snapshot_id": "pypto-kv", "sha256": "b" * 64, "prefill_input_digest": digest},
                "reference": {"snapshot_id": "reference-kv", "sha256": "c" * 64, "prefill_input_digest": digest},
            },
            "ranks": ranks,
        }

    def test_continuation_compares_eos_inclusive_prefix(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "continuation.json"
            path.write_text(json.dumps(self._continuation()))
            result = accuracy.compare_continuation(path, prefill_input_digest="a" * 64, dataset_id="dataset")
        self.assertTrue(result["passed"])
        self.assertEqual(result["matched_tokens"], 24)
        self.assertEqual(result["required_tokens"], 24)

    def test_continuation_requires_all_64_without_eos(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "continuation.json"
            path.write_text(json.dumps(self._continuation(eos=False)))
            result = accuracy.compare_continuation(path, prefill_input_digest="a" * 64, dataset_id="dataset")
        self.assertEqual(result["matched_tokens"], 8 * 64)

    def test_continuation_rejects_token_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "continuation.json"
            path.write_text(json.dumps(self._continuation(mismatch=True)))
            with self.assertRaisesRegex(ValueError, "token mismatch"):
                accuracy.compare_continuation(path, prefill_input_digest="a" * 64, dataset_id="dataset")

    def test_continuation_requires_state_checks_and_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "continuation.json"
            data = self._continuation()
            data["ranks"][0]["pypto"]["state_checks"] = {"passed": False}
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "state_checks"):
                accuracy.compare_continuation(path, prefill_input_digest="a" * 64, dataset_id="dataset")

    def test_continuation_missing_is_hard_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "Missing required Prefill continuation"):
                accuracy.compare_continuation(
                    Path(directory) / "missing.json", prefill_input_digest="a" * 64, dataset_id="dataset"
                )


if __name__ == "__main__":
    unittest.main()
