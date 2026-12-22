# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Regression tests for the async prefix boundary and fixed-input checkpoint lookups."""

from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


def load_module(name, directory="real-di"):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parent / directory / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prefix = load_module("prefix")


class PrefixTests(unittest.TestCase):
    def test_stop_at_scheduled_boundary_for_every_case(self):
        for asynchronous in (False, True):
            for capacity in (2048, 4096, 8192, 16384, 32768):
                target = 131072 - min(capacity, 4096)
                seq = SimpleNamespace(
                    chunk_checkpoints=[], num_cached_tokens=0, total_inflight_tokens=0, get_len=lambda: 131072
                )

                def finish():
                    seq.num_cached_tokens += seq.total_inflight_tokens
                    seq.total_inflight_tokens = 0

                def issue():
                    finish()
                    # The request is allowed to advance into the tail once
                    # the scheduler has consumed the chunk checkpoint.
                    end = seq.chunk_checkpoints[0] if seq.chunk_checkpoints else seq.get_len()
                    seq.total_inflight_tokens = min(capacity, end - seq.num_cached_tokens)
                    if seq.chunk_checkpoints and seq.num_cached_tokens + seq.total_inflight_tokens == end:
                        seq.chunk_checkpoints.pop(0)
                    if not asynchronous:
                        finish()

                engine = SimpleNamespace(
                    step=Mock(side_effect=issue), flush_inflight_reqs=Mock(side_effect=finish)
                )
                prefix.prefill_cached_prefix(engine, seq, target)
                self.assertEqual(seq.num_cached_tokens, target)
                self.assertEqual(seq.total_inflight_tokens, 0)
                self.assertEqual(seq.chunk_checkpoints, [])
                self.assertEqual(engine.step.call_count, (target + capacity - 1) // capacity)
                self.assertEqual(engine.flush_inflight_reqs.call_count, int(asynchronous))

    def test_reject_overshoot_and_incomplete_flush(self):
        for pending in (17, 16):
            seq = SimpleNamespace(
                chunk_checkpoints=[], num_cached_tokens=0, total_inflight_tokens=0, get_len=lambda: 32
            )
            engine = SimpleNamespace(
                step=lambda: setattr(seq, "total_inflight_tokens", pending), flush_inflight_reqs=lambda: None
            )
            with self.assertRaises(RuntimeError):
                prefix.prefill_cached_prefix(engine, seq, 16)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Checkpoint lookups require CPU PyTorch")
class LookupTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.torch = torch
        self.module = load_module("real_engram")
        self.runtime = load_module("lookup_runtime")

    def test_stage_both_embedding_layouts_and_replay_heaps(self):
        fixture = load_module("shared_fixture", "common")
        old = "SMOKE_RING_HEAP_BYTES = 4 * 1024**3"
        native = "heap = prefill_forward_ring_heap(specs)"
        for args in ("(vocab_rows, D), 0.0", "\n            (vocab_rows, D), 0.0, device=_FIXTURE_DEVICE"):
            entry = Mock()
            entry.read_text.return_value = (
                f"        embedding_weight = torch.full({args})\n"
                "        # Use nonsequential, repeated IDs\n"
                "    resident_inputs = set()\n"
                "        if name in weight_layouts:\n"
            )
            rewritten = fixture.stage_source(entry)
            self.assertIn('dtype=torch.bfloat16, device="meta"', rewritten)
            self.assertIn("[RANKS, VOCAB, D]", rewritten)
        for source in (old, native):
            self.assertEqual(fixture.replay_heap(source, 4096), source)
            for tokens, gib in ((8192, 16), (16384, 16), (32768, 18)):
                self.assertIn(f"{gib} * 1024**3", fixture.replay_heap(source, tokens))
        for source in ("", native + old, native + native):
            with self.assertRaises(ValueError):
                fixture.replay_heap(source, 32768)

    def test_detect_overwritten_prefix_row(self):
        t = self.torch
        with patch.object(Path, "read_text", return_value="4096"):
            alignment = load_module("align", "common")
        rows = t.full((128, 528), 127, dtype=t.uint8)
        rows[:, :512].fill_(0x38)  # FP8 1.0 with E8M0 unit scale
        kv = {"layers": [{"window_cache": rows}]}
        expected = t.ones((127, 448))
        self.assertGreater(alignment.check_prefix(kv, expected), 0.99)
        rows[1, :512].zero_()
        with self.assertRaisesRegex(ValueError, "SWA prefix"):
            alignment.check_prefix(kv, expected)

    def test_reject_corrupted_shared_bank(self):
        import accuracy

        t = self.torch
        fields = {"weight": t.ones((1, 256), dtype=t.uint8), "scale": t.full((1, 8), 120, dtype=t.uint8)}
        digests = {k: hashlib.sha256(v.numpy()).hexdigest() for k, v in fields.items()}
        plan = {"layer_ids": [1], "bank_sha256": {1: digests}}
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "layer-1.pt"
            t.save(fields, path)
            accuracy.verify_banks(Path(tmp), plan)
            for field in fields:
                t.save({**fields, field: fields[field] + 1}, path)
                with self.assertRaises(ValueError):
                    accuracy.verify_banks(Path(tmp), plan)

    def test_shared_engram_cache_matches_before_loading(self):
        cache = load_module("shared_engram")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "checkpoint"
            checkpoint.mkdir()
            (checkpoint / "config.json").write_text("{}")
            (checkpoint / "model.safetensors").write_bytes(b"test")
            cache.CHECKPOINT = cache.checkpoint_identity(checkpoint)
            public = root / "shared"
            work = root / "work"
            work.mkdir()
            with patch.dict(os.environ, PREFILL_DATASET_ENGRAM_ROOT=str(public)):

                def restore():
                    return cache.restore(work, checkpoint, cache.DATASET, cache.PROMPT)

                self.assertFalse(restore())
                release = public / cache.DATASET / cache.CHECKPOINT
                release.mkdir(parents=True)
                with self.assertRaises(ValueError):
                    restore()
                self.torch.save(dict(layer_ids=[1, 14], input_sha256=cache.PROMPT), release / "map.pt")
                for name in ("layer-1.pt", "layer-14.pt"):
                    (release / name).write_bytes(b"bank")
                for file in release.iterdir():
                    cache.FILES[file.name] = (
                        file.stat().st_size,
                        hashlib.sha256(file.read_bytes()).hexdigest(),
                    )
                    file.chmod(0o444)
                with self.assertRaises(ValueError):
                    cache.restore(work, checkpoint, cache.DATASET, "0" * 64)
                (checkpoint / "config.json").write_text('{"different":true}')
                with self.assertRaises(ValueError):
                    restore()
                (checkpoint / "config.json").write_text("{}")
                last = release / "layer-14.pt"
                last.chmod(0o644)
                last.write_bytes(b"junk")
                last.chmod(0o444)
                with patch.object(self.torch, "load") as load, self.assertRaises(ValueError):
                    restore()
                load.assert_not_called()
                self.assertFalse((work / "lookup").exists())
                last.unlink()
                last.symlink_to(release / "layer-1.pt")
                with self.assertRaises(ValueError):
                    restore()
                last.unlink()
                last.write_bytes(b"bank")
                last.chmod(0o444)
                self.assertTrue(restore())
                for name in cache.FILES:
                    local = work / "lookup" / name
                    self.assertFalse(local.samefile(release / name))
                    self.assertEqual(local.read_bytes(), (release / name).read_bytes())

    def test_verify_dataset_engram_for_all_ranks(self):
        import accuracy

        t = self.torch
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            lookup = work / "real-di/lookup"
            ref = work / "real-di/real-4096"
            case = work / "pypto-real-4k"
            for folder in (lookup, ref, case):
                folder.mkdir(parents=True)
            (ref / "command").write_text("DI_SHARED_ENGRAM_FIXTURE=0 ")
            fields = {"weight": t.ones((1, 256), dtype=t.uint8), "scale": t.full((1, 8), 120, dtype=t.uint8)}
            digests = {k: hashlib.sha256(v.numpy()).hexdigest() for k, v in fields.items()}
            sha = "d" * 64
            hashes = t.tensor([123], dtype=t.int32).expand(2, 4096, 24)
            ids = t.tensor([12], dtype=t.int32).expand(4096, 4)
            for layer in (1, 14):
                t.save(fields, lookup / f"layer-{layer}.pt")
            t.save(
                dict(
                    layer_ids=[1, 14],
                    keys=[[1], [2]],
                    hashes=hashes,
                    ngram_token_ids=ids,
                    input_sha256=sha,
                    bank_sha256={1: digests, 14: digests},
                ),
                lookup / "map.pt",
            )
            audit = [
                dict(name=f"engram_{key}", ranks=list(range(8)), checkpoint_bytes=width * 4)
                for key, width in (("payload", 256), ("scales", 8))
            ]
            (case / "sanity.json").write_text(json.dumps(dict(audit=audit)))
            blob = dict(real_table=True, hashes=hashes, ngram_token_ids=ids)
            for rank in range(8):
                t.save(blob, ref / f"engram-rank{rank}.pt")
            self.assertEqual(accuracy.validate_lookup(work, sha), 2)
            with self.assertRaises(ValueError):
                accuracy.validate_lookup(work, "e" * 64)
            t.save(dict(blob, hashes=hashes + 1), ref / "engram-rank7.pt")
            with self.assertRaises(ValueError):
                accuracy.validate_lookup(work, sha)

    def test_preserve_original_owners_and_repeated_rows(self):
        t = self.torch
        hashes = t.tensor(
            [[[0, 99, 99, 128, 255, 256, 511, 399]], [[127, 128, 128, 129, 256, 400, 401, 500]]],
            dtype=t.int32,
        )
        dummy = SimpleNamespace(ngram_multipliers=0, ngram_vocab_sizes=0, ngram_offsets=0)
        with patch.object(self.module, "ROWS", [512, 512]):
            plan = self.module.compact_map(None, hashes, dummy, [3, 3])
            for idx, slots in enumerate(plan["slots"]):
                self.assertTrue(t.equal(slots // 3, hashes[idx] // 128))
                self.assertEqual(int(slots[0, 1]), int(slots[0, 2]))
            with self.assertRaises(ValueError):
                self.module.compact_map(None, hashes, dummy, [1, 1])

    def test_only_verified_prompt_addresses_are_mapped(self):
        t = self.torch
        plan = dict(
            old_shards=[8, 8],
            multipliers=t.arange(2),
            vocab_sizes=t.ones(2),
            offsets=t.zeros(2),
            hashes=t.arange(16).reshape(2, 4, 2),
            slots=t.arange(16).reshape(2, 4, 2).flip(2),
        )
        buf = SimpleNamespace(fetch=lambda x: x)

        def fetch(ids, mask, is_prompt):
            return buf.fetch(ids)

        layer = SimpleNamespace(ngram_embedding=SimpleNamespace(num_local_embeddings=8))
        rt = SimpleNamespace(
            _buffer=buf,
            fetch=fetch,
            _layers=[layer, layer],
            _multipliers=t.arange(2),
            _vocab_sizes=None,
            _head_offsets=None,
        )

        @contextmanager
        def allow():
            yield

        with (
            patch.dict(sys.modules, {"deepinfer.utils": SimpleNamespace(allow_cuda_sync=allow)}),
            patch.object(self.runtime, "load", return_value=plan),
        ):
            self.runtime.install_lookup(rt)
            self.assertEqual(rt.fetch("placeholder"), "placeholder")
            self.assertTrue(t.equal(rt.fetch(plan["hashes"][:, :2], is_prompt=True), plan["slots"][:, :2]))
            with self.assertRaises(ValueError):
                rt.fetch(plan["hashes"][:, :2], is_prompt=True)
            self.assertIsNone(rt._vocab_sizes)
            self.assertTrue(t.equal(rt.fetch(plan["hashes"][:, 2:], is_prompt=True), plan["slots"][:, 2:]))


if __name__ == "__main__":
    unittest.main()
