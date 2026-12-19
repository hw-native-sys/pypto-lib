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

    def test_prompt_is_stable(self):
        class Encoder(Tokenizer):
            def encode(self, text, add_special_tokens):
                assert not add_special_tokens and text.endswith("2+2=")
                return type("Encoding", (), {"ids": [20, 13, 20, 31]})

        tok = Encoder({0: "pad"})
        ids = accuracy.fixed_input(tok)
        self.assertEqual(len(ids), 131072)
        self.assertNotIn(0, ids)
        self.assertEqual(ids[-4:], [20, 13, 20, 31])
        self.assertEqual(accuracy.digest(ids), accuracy.digest(accuracy.fixed_input(tok)))
        ids[0] += 1
        self.assertNotEqual(accuracy.digest(ids), accuracy.digest(accuracy.fixed_input(tok)))


if __name__ == "__main__":
    unittest.main()
