# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CPU checks for conversion of a serving request to the lowlat decode contract."""

from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from scripts.v41_lowlat_eval import snapshot
from scripts.v41_dspark_eval import data_io as capture


class CacheTest(unittest.TestCase):
    def test_window_wrap_and_scale(self):
        # The source ring has three permuted physical pages. The target has two.
        source = torch.zeros((1, 3, 128, 1, 528), dtype=torch.uint8)
        source[0, :, :, 0, 0] = torch.tensor([[10], [20], [30]])
        source[..., 512:] = 125
        pages = torch.tensor([[2, 0, 1]])
        out = snapshot._window(source, pages, 2, 390)
        self.assertEqual(out.shape, (1, 2, 128, 1, 544))
        self.assertEqual(out[0, 0, :7, 0, 0].tolist(), [0] * 6 + [20])
        self.assertEqual(out[0, 1, :7, 0, 0].tolist(), [30] * 6 + [0])
        self.assertTrue(out[0, 1, :6, 0, 512:].view(torch.bfloat16).eq(0.25).all())
        self.assertTrue(out[0, 1, 6:, 0, 512:].view(torch.bfloat16).eq(1).all())

    def test_compressed_sources_and_new_page(self):
        # Logical page 0 uses page 1 for C2A and page 2 for both halves of C1A.
        source = torch.zeros((15, 64, 1, 288), dtype=torch.uint8)
        source[:, :, 0, 0] = torch.arange(1, 16)[:, None]
        source[..., 256:] = torch.tensor(0.375).to(torch.float8_e4m3fn).view(torch.uint8)
        out = snapshot._prefix(source, torch.tensor([1, 0]), torch.tensor([2, 0]), 3, 3, 131,
                               "compressed_cache_pool")
        self.assertEqual(out.shape, (15, 64, 1, 320))
        self.assertEqual(out[:, 0, 0, 0].tolist(), [2, 1, 0, 5, 4, 0, 8, 7, 0, 14, 15, 10, 0, 0, 0])
        self.assertEqual(out[1, 1, 0, 0].item(), 0)
        self.assertTrue(out[11, :3, 0, 256:].view(torch.bfloat16).eq(0.375).all())
        self.assertTrue(out[11, 3:, 0, 256:].view(torch.bfloat16).eq(1).all())

    def test_index_scale_bytes(self):
        raw = torch.arange(10, dtype=torch.uint8)[:, None, None, None].expand(10, 64, 1, 4).contiguous()
        scales = raw.view(torch.float8_e8m0fnu)
        out = snapshot._prefix(scales, torch.tensor([1]), torch.tensor([0]), 2, 1, 65,
                               "index_cache_scale_pool")
        self.assertEqual(out.dtype, scales.dtype)
        self.assertEqual(out.view(torch.uint8)[:, 0, 0, 0].tolist(), [1, 3, 5, 6, 7])
        self.assertEqual(out.view(torch.uint8)[4, 1, 0, 0].item(), 127)

    def test_invalid_pages_and_truncated_pool(self):
        for ids in ([-1, 0], [0, 0], [0, 2]):
            with self.assertRaisesRegex(ValueError, "page"):
                snapshot._pages(torch.tensor(ids), 2, "table")
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            snapshot._prefix(torch.zeros((5, 64, 1, 64), dtype=torch.uint8),
                             torch.tensor([0]), torch.tensor([0]), 1, 2, 130, "index_cache_pool")
        layout = {
            "storage": "device_stacked", "shape": [8, 1], "bytes": 8, "dtype": "torch.uint8",
            "shards": [{"worker": 3, "shape": [1], "bytes": 2, "dtype": "torch.uint8"}],
        }
        with self.assertRaisesRegex(ValueError, "shard"):
            snapshot._load_pool(Path("."), {"world_size": 8, "pool_layouts": {"test": layout}}, "test", 3, (1,))


class RequestTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        primes, offsets = capture._engram_columns()
        multipliers = capture.compute_hash_multipliers(capture.ENGRAM_LAYER_IDS, 4, capture.ENGRAM_COMPRESSED_VOCAB_SIZE)
        token_map = torch.arange(capture.MODEL_VOCAB_SIZE, dtype=torch.int32) % capture.ENGRAM_COMPRESSED_VOCAB_SIZE
        rows = (capture.ENGRAM_TABLE_ROWS + 7) // 8
        cls.tables = capture.EngramHashTables(
            "device-full", rows * 8, 8, rows, 2, 2, token_map, multipliers, primes, offsets,
        )

    def test_recurrent_hashes_and_positions(self):
        data = {
            "engram": self.tables.as_dict(), "history": [3, 2, -1], "current_token": 4, "current_anchor": 20,
            "tensors": {},
        }
        initial = snapshot._step_inputs(data, [4], 20)
        ids = initial["engram_ids"].view(2, 16, 24)
        expected = capture.compute_engram_hashes_cpu(torch.tensor([4]), self.tables, [3, 2, -1])
        self.assertTrue(ids[:, 1:].eq(-1).all())
        torch.testing.assert_close(ids[:, :1], expected)
        for accepted, history in (([5], [4, 3, 2]), ([6, 7], [6, 5, 4]), ([8, 9, 10, 11, 12, 13], [12, 11, 10])):
            anchor = data["current_anchor"] + len(accepted)
            tokens = torch.arange(accepted[-1], accepted[-1] + 8)
            updated = snapshot.update_inputs(data, accepted=accepted, state_tokens=tokens[None], anchor=anchor)
            expected = capture.compute_engram_hashes_cpu(tokens, self.tables, history)
            self.assertEqual(data["history"], history)
            torch.testing.assert_close(updated["engram_ids"].view(2, 16, 24)[:, :8], expected)
            self.assertEqual(updated["sampling_positions"].tolist(), list(range(anchor + 1, anchor + 9)))
        with self.assertRaisesRegex(ValueError, "disagree"):
            snapshot.update_inputs(data, accepted=[5], state_tokens=tokens, anchor=anchor + 1)

    def test_device_hashing_preserves_history_without_step_uploads(self):
        data = {"history": [3, 2, 1], "current_token": 4, "current_anchor": 20,
                "tensors": self.tables.as_dict()}
        for accepted, tail in (([5], [4, 3, 2]), ([6, 7, 8, 9, 10], [9, 8, 7])):
            tokens = torch.arange(accepted[-1], accepted[-1] + 8)
            updates = snapshot.update_inputs(data, accepted=accepted, state_tokens=tokens,
                                             anchor=data["current_anchor"] + len(accepted))
            self.assertEqual(updates, {})
            self.assertEqual(data["history"], tail)

    def test_flatten_selected_reference(self):
        def step(ids, anchor, row):
            full = torch.full((2, 2, 4), -1, dtype=torch.int32)
            full[1, row, :len(ids)] = torch.tensor(ids)
            counts = torch.zeros((2, 2), dtype=torch.int32)
            counts[1, row] = len(ids)
            meta = torch.zeros((2, 2, 16), dtype=torch.int32)
            meta[1, row, :4] = torch.tensor([1, 3, anchor, anchor])
            tokens = torch.full((2, 2, 4), ids[-1])
            slots = torch.full((2, 8), -1)
            slots[1, row] = 7
            return {
                "step": anchor, "outputs": {"accepted_ids": full, "accepted_counts": counts},
                "inputs": {"slot_ids": slots, "generations": torch.full_like(slots, 3)},
                "post_state": {"state_tokens": tokens, "state_meta": meta},
            }

        trace = {"steps": [step([42], 101, 0), step([43, 44], 103, 1)]}
        with patch.object(snapshot, "load_reference_trace", return_value=trace):
            stream = snapshot._reference(Path("."), {"verify_steps": 2}, 1, 7, 3, 100)
            self.assertEqual(stream, [42, 43, 44])
            with self.assertRaisesRegex(ValueError, "Reference state"):
                snapshot._reference(Path("."), {"verify_steps": 2}, 1, 7, 3, 99)
            with self.assertRaisesRegex(ValueError, "lost"):
                snapshot._reference(Path("."), {"verify_steps": 2}, 1, 7, 4, 100)


if __name__ == "__main__":
    unittest.main()
