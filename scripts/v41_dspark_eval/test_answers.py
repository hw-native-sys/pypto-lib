# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Validate fresh EP8 question boundaries without an NPU."""

import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json

import torch

from scripts.v41_dspark_eval import eval as replay


class AnswerSnapshotTest(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(decode_anchor="last_prompt_token", prefill_tokens=131071, warmup_steps=0)
        self.geom = dict(prompt_tokens=131072, requests_per_rank=1, dump_seq_lens=[131072] * 8)
        self.manifest = dict(dump_config=self.cfg, pool_geometry=self.geom, warmup_steps=0)
        self.slots = torch.zeros(8, 1, dtype=torch.long)
        self.meta = torch.zeros(8, 1, 16, dtype=torch.int32)
        self.tokens = torch.zeros(8, 1, 4, dtype=torch.int32)
        self.prompts = [[11 + r, 2, 9, 400 + r] for r in range(8)]
        for rank, prompt in enumerate(self.prompts):
            self.meta[rank, 0, 6:9] = torch.tensor(prompt[-2::-1])
            self.tokens[rank, 0, 0] = prompt[-1]

    def verify(self):
        with patch.object(replay.dataset_kv, "dataset", return_value=dict(prompts=self.prompts)):
            replay._check_answer_anchor(self.manifest, dict(state_tokens=self.tokens), self.slots, self.meta, None)

    def test_only_prompt_suffix_without_drafts(self):
        self.verify()
        for row, field in ((self.cfg, "warmup_steps"), (self.cfg, "prefill_tokens"),
                           (self.geom, "prompt_tokens"), (self.geom, "requests_per_rank")):
            with self.subTest(field=field), patch.dict(row, {field: row[field] + 1}), self.assertRaises(ValueError):
                self.verify()
        for x, i in ((self.tokens, 0), (self.meta, 4), (self.meta, 6), (self.meta, 8)):
            x[7, 0, i] += 1
            with self.assertRaises(ValueError):
                self.verify()
            x[7, 0, i] -= 1

    def test_cannot_time_or_prewarm_an_answer_case(self):
        with self.assertRaisesRegex(ValueError, "reserved"):
            replay._check_request_config({}, self.manifest, performance=True)
        self.geom["dump_seq_lens"][-1] += 4
        with self.assertRaises(ValueError):
            self.verify()

    def test_accuracy_binds_custom_snapshot_geometry(self):
        with TemporaryDirectory() as directory:
            snapshot = Path(directory)
            (snapshot / "manifest.json").write_text(json.dumps({
                "pool_geometry": {"prompt_tokens": 16384, "requests_per_rank": 1},
                "dump_config": {"question_only": False, "lm_head_tp": 8, "engram_mode": "device-full"},
            }))
            args = SimpleNamespace(
                command="accuracy", prompts_file=None, sample_question=None,
                question_only=None, dataset_dir=None, snapshot_dir=[snapshot],
            )
            result = replay._accuracy_request_config(args, {"dump": {"prompt_tokens": 131072}}, snapshot)
            self.assertEqual(result["prompt_tokens"], 16384)
            self.assertNotIn("dataset_dir", result)
