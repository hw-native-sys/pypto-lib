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


if __name__ == "__main__":
    unittest.main()
