# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Portable release checks with optional end-to-end verification of a local dataset."""

from pathlib import Path
import hashlib
import json
import os
import struct
import tempfile
import unittest
from unittest.mock import patch

from scripts.v41_dataset import dataset as ds


class DatasetTests(unittest.TestCase):
    def test_provenance(self):
        books = ds._books()
        self.assertEqual([b["language"] for b in books], ["zh"] * 4 + ["en"] * 4)
        self.assertEqual(len({b["sha256"] for b in books}), 8)
        self.assertTrue(all(b["source_url"].startswith("https://www.gutenberg.org/ebooks/") for b in books))
        self.assertEqual(
            ds.default_directory().name, "047d69583934ecb69753f208264ce6bf0980392826ae380e7fd30cfe91ad240e"
        )
        for b in books:
            self.assertRegex(b["url"], r"/[a-f0-9]{40}/")
            self.assertNotIn(b["answer"], b["question"])
        for n in ds.LENGTHS:
            rows = ds.release()["contexts"][str(n)]["rows"]
            self.assertEqual([row["id"] for row in rows], [b["id"] for b in books])
            self.assertEqual(len({row["sha256"] for row in rows}), 8)

    def test_decode_bindings_are_release_specific(self):
        rows = ds.snapshot_records()
        for n in ds.LENGTHS:
            r = rows[str(n)]
            ds.check_capture(r, n, producer=True)
            for key in ("dataset_id", "prompt_sha256", "snapshot_id", "checkpoint_identity",
                        "capture_pins", "model_source_identity", "serving_build"):
                with self.subTest(n=n, key=key), self.assertRaisesRegex(ValueError, key):
                    ds.check_capture({k: v for k, v in r.items() if k != key}, n, producer=True)
        with self.assertRaises(ValueError):
            ds.check_capture(rows["16384"], 131072)
        with self.assertRaises(ValueError):
            ds.check_capture(rows["16384"], 8192)

    def test_source_bytes_checked_before_normalization(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            raw = b"\xef\xbb\xbfBEGIN\r\nFirst line\r\nEND"
            record = dict(id="pg123", start="BEGIN", end="END", sha256=ds._sha(raw))
            src = path / "pg123.txt"
            src.write_bytes(raw)
            self.assertEqual(ds._read_book(record, path), "BEGIN\nFirst line")
            src.write_bytes(raw.replace(b"\r", b""))
            with self.assertRaisesRegex(ValueError, "checksum"):
                ds._read_book(record, path)

    def test_exact_rows_and_fail_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            seqs = [[i, i + 10] for i in range(8)]
            ids = b"".join(struct.pack("<ii", *row) for row in seqs)
            books = ds._books()
            rows = [
                dict(id=b["id"], sha256=ds._sha(ds._json(seq))) for b, seq in zip(books, seqs, strict=True)
            ]
            metadata = dict(contexts={"2": dict(prompt_sha256=ds._sha(ids), rows=rows)})
            manifest = path / "manifest.json"
            manifest.write_bytes(ds._json(metadata) + b"\n")
            data = path / "2.i32"
            data.write_bytes(ids)
            with patch.object(ds, "LENGTHS", (2,)), patch.object(ds, "release", return_value=metadata):
                self.assertEqual(ds.load(path, 2)["prompts"], seqs)
                with self.assertRaises(ValueError):
                    ds.load(path, 3)
                for bad in (ids[:8] + ids, ids[8:] + ids[:8], ids[:-1]):
                    data.write_bytes(bad)
                    with self.assertRaises(ValueError):
                        ds.load(path, 2)
                data.write_bytes(ids)
                manifest.write_bytes(b"{}")
                with self.assertRaises(ValueError):
                    ds.load(path, 2)

    def test_reflow_preserves_words_and_order(self):
        text = "An opening\nline.\n\nNext paragraph."
        body, breaks = ds._reflow(text, "en")
        self.assertEqual(body, "An opening line.\n\nNext paragraph.")
        self.assertEqual(ds._wrap(body, breaks), text)

    @unittest.skipUnless(os.getenv("V41_TEST_DATASET"), "Optional local dataset")
    def test_real_release(self):
        root = Path(os.environ["V41_TEST_DATASET"])
        key = ds.verify(root)
        for length in ds.LENGTHS:
            obj = ds.load(root, length)
            self.assertEqual(obj["dataset_id"], key)
            self.assertEqual(len(obj["prompts"]), 8)
            for seq, digest in zip(obj["prompts"], obj["hashes"], strict=True):
                self.assertEqual(len(seq), length)
                self.assertEqual(seq[:2], [0, 128803])
                self.assertEqual(seq[-2:], [128804, 128822])
                self.assertTrue(all(3 <= i < 128000 for i in seq[2:-2]))
                self.assertEqual(
                    hashlib.sha256(json.dumps(seq, separators=(",", ":")).encode()).hexdigest(), digest
                )
        for b in ds._books():
            short, full = [
                (root / str(n) / (b["id"] + ".txt")).read_text(encoding="utf-8") for n in ds.LENGTHS
            ]
            self.assertEqual(full.count(b["question"]), 1)
            self.assertEqual(short.count(b["question"]), 1)
            self.assertTrue(full.startswith(short.rsplit("\n\n", 1)[0]))


if __name__ == "__main__":
    unittest.main()
