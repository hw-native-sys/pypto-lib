# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Prepare the real Engram rows touched by the fixed 128K natural-routing prompt."""

import hashlib
import json
import mmap
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

LAYERS = [1, 14]
ROWS = [384006168, 384016682]
PARTS = 4
CONTEXT = 131072
INPUT_SHA = "bb8cc310922faea502f4a3bb6cb42140285079a90016e863a8266d4b01309f79"


def fixed_tokens(path):
    ids = json.loads(path.read_text())
    if len(ids) != CONTEXT or any(type(token) is not int or not 0 <= token < 129280 for token in ids):
        raise ValueError("Expected 131072 checkpoint token IDs")
    digest = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
    if digest != INPUT_SHA:
        raise ValueError("Unexpected fixed prompt")
    return ids


def shard_sizes(rows):
    # NgramEmbeddingParameters pads each whole table to a multiple of 256.
    return [(n + 255) // 256 * (256 // PARTS) for n in rows]


def build_map(checkpoint, ids):
    from deepinfer.hugging_face.config import _build_engram
    from deepinfer.model_executor.models.v4_modules.engram_metadata import (
        CompressedVocabulary,
        EngramLayout,
        NgramHashMapping,
    )
    from tile_kernels.torch.engram import engram_hash_ref

    hf = json.loads((checkpoint / "config.json").read_text())
    text = hf["text_config"]
    required = {
        "engram_layer_ids": LAYERS,
        "engram_num_embeddings": ROWS,
        "engram_vocab_size": 16000000,
        "engram_compressed_vocab_size": 99092,
        "engram_max_ngram_size": 4,
        "engram_pad_token_id": 2,
        "engram_n_heads": 8,
        "engram_head_dim": 256,
        "vocab_size": 129280,
    }
    if any(text.get(k) != v for k, v in required.items()):
        raise ValueError("Expected Flash-1017 Engram tables")
    config = _build_engram(hf, checkpoint)
    mapping = NgramHashMapping(config, device="cpu")
    vocabulary = CompressedVocabulary(config.tokenizer_name_or_path)
    if len(vocabulary) != text["engram_compressed_vocab_size"]:
        raise ValueError("Unexpected compressed vocabulary")
    sizes = mapping.ngram_vocab_sizes
    if sizes.sum(dim=(1, 2)).tolist() != ROWS or not config.fp8_embed:
        raise ValueError("Checkpoint and DeepInfer disagree on Engram layout")

    # Create the history once across all chunk boundaries, newest token first.
    pad = vocabulary.old2new[config.engram_pad_token_id]
    tokens = torch.from_numpy(vocabulary.lookup_table[ids])
    windows = torch.nn.functional.pad(tokens, (3, 0), value=pad).unfold(0, 4, 1).flip(1)
    if not torch.equal(windows[:, 0], tokens) or windows[0, 1:].tolist() != [pad] * 3:
        raise ValueError("Incorrect Engram history alignment")
    hashes = engram_hash_ref(windows, mapping.ngram_multipliers, sizes, mapping.ngram_offsets)
    if hashes.shape != (2, CONTEXT, 24) or hashes.dtype != torch.int32:
        raise ValueError("Invalid Engram hash output")

    # The reduced tables supply storage capacity only. All IDs above come from
    # the full vocabulary, including the rows used to build the 126976-token prefix.
    config.vocab_size = [n // 4 for n in config.vocab_size]
    physical = EngramLayout.from_cfg(config)
    capacities = shard_sizes([sum(map(sum, physical.layer_vocab_sizes[i])) for i in LAYERS])
    return compact_map(windows, hashes, mapping, capacities)


def compact_map(windows, hashes, mapping, capacities):
    """Keep the original four-way owner and pack distinct rows within that owner."""
    widths = shard_sizes(ROWS)
    slots = torch.empty_like(hashes)
    keys, starts = [], []
    for i, width in enumerate(widths):
        unique, inverse = torch.unique(hashes[i], sorted=True, return_inverse=True)
        if unique[0] < 0 or unique[-1] >= ROWS[i]:
            raise ValueError(f"Out-of-range Engram row in layer {LAYERS[i]}")
        boundaries = torch.searchsorted(unique, torch.arange(PARTS + 1) * width)
        if (boundaries.diff() > capacities[i]).any():
            raise ValueError(f"Insufficient compact storage in layer {LAYERS[i]}")
        owner = hashes[i].long() // width
        slots[i] = owner * capacities[i] + inverse - boundaries[owner]
        routed, local = slots[i] // capacities[i], slots[i] % capacities[i]
        restored = unique[boundaries[routed.long()] + local]
        if not torch.equal(routed, owner) or not torch.equal(restored, hashes[i]):
            raise ValueError(f"Lossy Engram address mapping in layer {LAYERS[i]}")
        keys.append(unique)
        starts.append(boundaries.tolist())
    return dict(
        input_sha256=INPUT_SHA,
        ngram_token_ids=windows,
        hashes=hashes,
        multipliers=mapping.ngram_multipliers,
        vocab_sizes=mapping.ngram_vocab_sizes,
        offsets=mapping.ngram_offsets,
        layer_ids=LAYERS,
        shard_rows=widths,
        old_shards=capacities,
        keys=keys,
        starts=starts,
        slots=slots,
    )


def identity(stat):
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def verify_replica(view, record):
    """Check the pinned replica against a separately supplied checkpoint receipt."""
    chunk, digests = record["chunk"], record["sha256"]
    if chunk != 4 << 20 or not isinstance(digests, list) or len(digests) != (len(view) + chunk - 1) // chunk:
        raise ValueError("Incomplete Engram replica receipt")

    def check(index):
        start = index * chunk
        if hashlib.sha256(view[start : start + chunk]).hexdigest() != digests[index]:
            raise ValueError(f"Invalid Engram replica block {index}")

    with ThreadPoolExecutor(max_workers=8) as pool:
        for _ in pool.map(check, range(len(digests))):
            pass


def read_rows(original, source, record, layer, rows, keys):
    original_id = identity(original.stat())
    with source.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
        stat = os.fstat(stream.fileno())
        source_id = identity(stat)
        if record is not None:
            if (
                str(original.resolve()) != record["original"]
                or str(source.resolve()) != record["cache"]
                or stat.st_mode & 0o222
                or source_id != record["cache_id"]
                or original_id != record["original_id"]
                or len(data) != original_id[2]
            ):
                raise ValueError(f"Unverified Engram replica for layer {layer}")
            with memoryview(data) as view:
                verify_replica(view, record)

        base = 8 + int.from_bytes(data[:8], "little")
        if base > min(len(data), 100_000_008):
            raise ValueError("Invalid safetensors header length")
        header = json.loads(data[8:base])
        result = {}
        for field, width, dtype in (("weight", 256, "F8_E4M3"), ("scale", 8, "F8_E8M0")):
            name = f"layers.{layer}.engram.embed.{field}"
            spec = header[name]
            start, end = spec["data_offsets"]
            if (
                spec["dtype"] != dtype
                or spec["shape"] != [rows, width]
                or not 0 <= start < end <= len(data) - base
                or end - start != rows * width
            ):
                raise ValueError(f"Unexpected checkpoint layout for {name}")
            # Sorted keys keep access sequential. Only the selected rows are copied.
            table = np.ndarray((rows, width), np.uint8, buffer=data, offset=base + start)
            result[field] = torch.from_numpy(table[keys.numpy()])
            del table

        if identity(original.stat()) != original_id or identity(source.stat()) != source_id:
            raise RuntimeError("Engram checkpoint changed during preparation")
    return result


def prepare(directory):
    checkpoint = Path(os.environ["PREFILL_CHECKPOINT"])
    if not checkpoint.is_absolute():
        raise ValueError("PREFILL_CHECKPOINT must be an absolute directory")
    checkpoint = checkpoint.resolve(strict=True)
    cache, receipt = os.getenv("PREFILL_ENGRAM_CACHE"), os.getenv("PREFILL_ENGRAM_RECEIPT")
    if bool(cache) != bool(receipt):
        raise ValueError("Set PREFILL_ENGRAM_CACHE and PREFILL_ENGRAM_RECEIPT together")
    if cache and (not Path(cache).is_absolute() or not Path(receipt).is_absolute()):
        raise ValueError("Engram replica and receipt paths must be absolute")
    records = json.loads(Path(receipt).read_text()) if receipt else {}
    if not isinstance(records, dict):
        raise ValueError("Invalid Engram replica receipt")
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    destination = directory / "lookup"
    if destination.exists():
        raise FileExistsError(destination)
    info = build_map(checkpoint, fixed_tokens(directory / "fixed-input.json"))
    info["bank_sha256"] = {}
    with tempfile.TemporaryDirectory(prefix=".lookup-", dir=directory) as staging:
        for i, layer in enumerate(LAYERS):
            prefix = f"layers.{layer}.engram.embed"
            name = index[f"{prefix}.weight"]
            if Path(name).name != name or index[f"{prefix}.scale"] != name:
                raise ValueError(f"Expected one checkpoint shard for {prefix}")
            source = Path(cache) / name if cache else checkpoint / name
            record = records.get(name)
            if cache and not isinstance(record, dict):
                raise ValueError(f"Missing Engram receipt for {name}")
            rows = read_rows(checkpoint / name, source, record, layer, ROWS[i], info["keys"][i])
            # Both engines use this compact copy. Keep a digest of its original
            # contents so a stale or damaged copy cannot certify agreement.
            info["bank_sha256"][layer] = {k: hashlib.sha256(v.numpy()).hexdigest() for k, v in rows.items()}
            torch.save(rows, Path(staging) / f"layer-{layer}.pt")
            print(f"Engram layer {layer} retained {len(info['keys'][i])} distinct rows", flush=True)
            del rows
        torch.save(info, Path(staging) / "map.pt")
        Path(staging).rename(destination)


if __name__ == "__main__":
    os.umask(0o077)
    torch.set_num_threads(4)
    prepare(Path(__file__).resolve().parent)
