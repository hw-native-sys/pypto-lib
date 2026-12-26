# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CPU tests for real-weight manifest validation, transfers and full Engram windows."""

import ctypes
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from scripts.v41_lowlat_eval import weights


class WeightPackTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.checkpoint = self.root / "model"
        self.checkpoint.mkdir()
        self.specs = []
        entries = {}
        for i, name in enumerate(sorted(weights._REQUIRED)):
            file = weights._SHARED.get(name, name) + ".bin"
            dtype = torch.float32 if "embedding_weight" in name else torch.uint8
            count = 8 * 3 * dtype.itemsize
            (self.root / file).write_bytes(bytes(range(i, i + count)))
            self.specs.append(SimpleNamespace(name=name, dtype=dtype, shape=(8, 3)))
            entries[name] = dict(file=file, dtype=str(dtype)[6:], shape=[8, 3], nbytes=count)
        self.manifest = dict(weights._HEADER, source_checkpoint="model", tensors=entries)

        # Two rows per rank. Layers end partway through ranks 4 and 7.
        dims = patch.multiple(weights.data_io, ENGRAM_TABLE_ROWS=15, ENGRAM_LAYER_ROWS=(9, 15))
        dims.start()
        self.addCleanup(dims.stop)
        header = {}
        payload = bytearray()
        for layer, rows in ((1, 9), (14, 15)):
            for field, width, dtype in (("weight", 256, "F8_E4M3"), ("scale", 8, "F8_E8M0")):
                start = len(payload)
                for row in range(rows):
                    payload.extend(bytes([layer + row]) * width)
                header[f"layers.{layer}.engram.embed.{field}"] = dict(
                    shape=[rows, width], dtype=dtype, data_offsets=[start, len(payload)],
                )
        blob = json.dumps(header).encode()
        self.bank = self.checkpoint / "engram.safetensors"
        self.bank.write_bytes(len(blob).to_bytes(8, "little") + blob + payload)
        index = {"weight_map": dict.fromkeys(header, self.bank.name)}
        (self.checkpoint / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")

    def pack(self):
        (self.root / "manifest.json").write_text(json.dumps(self.manifest), encoding="utf-8")
        return weights.WeightPack(self.root, self.checkpoint, self.specs)

    def test_routed_layout_is_bound_to_the_graph(self):
        self.assertEqual(self.pack().routed_layout, "native")
        with self.assertRaisesRegex(ValueError, "Expected nz"):
            weights.WeightPack(self.root, self.checkpoint, self.specs, layout="nz")
        with patch.dict(self.manifest, routed_layout="nz"):
            with self.assertRaisesRegex(ValueError, "Expected native"):
                self.pack()
            pack = weights.WeightPack(self.root, self.checkpoint, self.specs, layout="nz")
            self.assertEqual(pack.routed_layout, "nz")

    def test_checkpoint_replaced_at_same_path(self):
        self.manifest["checkpoint_identity"] = weights.data_io.checkpoint_identity(self.checkpoint)
        self.assertTrue(self.pack().checkpoint_bound)
        (self.checkpoint / "config.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "checkpoint has changed"):
            self.pack()

    def test_alias_and_mapped_upload(self):
        pack = self.pack()
        self.assertEqual(len(pack.names), 90)
        self.assertNotIn("mapped", vars(pack))
        self.assertEqual(len(pack.mapped), 88)
        self.assertEqual(len(pack.files), 89)
        self.assertIn(self.bank, pack.files)
        for alias, name in weights._SHARED.items():
            self.assertIs(pack.tensor(alias), pack.tensor(name))
        buffers = {}
        for key, source in pack.mapped.items():
            # Allow two guard bytes on each side of every destination view.
            shards = []
            for row in source:
                storage = torch.zeros(row.nbytes + 4, dtype=torch.uint8)
                shards.append(SimpleNamespace(data_ptr=storage.data_ptr() + 2, nbytes=row.nbytes,
                                              byte_offset=2, storage=storage))
            buffers[key] = SimpleNamespace(full_shape=tuple(source.shape), dtype=source.dtype,
                                           worker_ids=range(8), shards=shards)

        ranks = {shard.storage.data_ptr(): rank for buffer in buffers.values()
                 for rank, shard in enumerate(buffer.shards)}

        def copy_to(base, src, size, *, dst_offset, worker_id):
            self.assertTrue(0 < size <= 2)
            self.assertEqual(worker_id, ranks[base])
            ctypes.memmove(base + dst_offset, src, size)

        with patch.object(weights, "_CHUNK", 2):
            pack.upload(SimpleNamespace(copy_to=copy_to), buffers)
        for key, buffer in buffers.items():
            raw = (self.root / (key + ".bin")).read_bytes()
            for rank, shard in enumerate(buffer.shards):
                chunk = raw[rank * shard.nbytes:(rank + 1) * shard.nbytes]
                self.assertEqual(bytes(shard.storage.tolist()), b"\0\0" + chunk + b"\0\0")
        buffers["target_embedding_weight"].worker_ids = tuple(reversed(range(8)))
        with self.assertRaisesRegex(ValueError, "destination ranks"):
            pack.upload(None, buffers)

    def test_stream_order_and_padding(self):
        with self.pack().window_sources() as sources:
            self.assertEqual(set(sources), {"engram_payload", "engram_scale"})
            for key, width in (("engram_payload", 256), ("engram_scale", 8)):
                self.assertEqual(len(sources[key]), 8)
                for rank, stream in enumerate(sources[key]):
                    expected = b"".join(
                        bytes([layer + row if row < rows else 0]) * width
                        for layer, rows in ((1, 9), (14, 15)) for row in (rank * 2, rank * 2 + 1)
                    )
                    self.assertEqual(stream.read(), expected)
                    self.assertEqual(stream.tell(), 4 * width)
                    stream.seek(-2 * width, io.SEEK_END)
                    self.assertEqual(stream.read(3), expected[2 * width:2 * width + 3])
        self.assertTrue(all(stream.closed for streams in sources.values() for stream in streams))

    def test_manifest_rejects_incompatible_weight_packs(self):
        for change in (dict(tp_size=4), dict(weight_bank_size=1), dict(draft_weight_bank_size=1),
                       dict(routed_layout="nz"), dict(source_checkpoint="other")):
            with patch.dict(self.manifest, change), self.assertRaises(ValueError):
                self.pack()
        record = self.manifest["tensors"]["routed_w13"]
        for change in (dict(file="../invalid.bin"), dict(shape=[3, 8]), dict(dtype="int8"), dict(nbytes=48),
                       dict(file="routed_w2.bin")):
            with patch.dict(record, change), self.assertRaises(ValueError):
                self.pack()
        (self.root / "routed_w2.bin").write_bytes(b"short")
        with self.assertRaisesRegex(ValueError, "file size"):
            self.pack()
        del self.manifest["tensors"]["draft_routed_w13"]
        with self.assertRaisesRegex(ValueError, "draft_routed_w13"):
            self.pack()

    def test_truncated_engram_bank(self):
        self.bank.write_bytes(self.bank.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, "truncated"):
            self.pack()

    def test_unchanged_manifest_with_replaced_shard(self):
        original = self.pack().identity
        file = self.root / "routed_w2.bin"
        mtime = file.stat().st_mtime_ns
        file.write_bytes(bytes(file.stat().st_size))
        os.utime(file, ns=(mtime, mtime + 1_000_000_000))
        self.assertNotEqual(self.pack().identity, original)
