# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Bind dataset prompts to independent serving captures and reviewed performance inputs."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import struct

from scripts.v41_dspark_eval import public_cache

LENGTHS = (16384, 131072)
LOCK = Path(__file__).with_name("snapshot_lock.json")


def _digest(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("Invalid SHA-256 identity")
    return value


def dataset(directory, length, *, requests_per_rank=1):
    from scripts.v41_dataset.dataset import load

    if length not in LENGTHS:
        raise ValueError("Dataset capture requires 16K or 128K")
    result = load(Path(directory), length=length)
    _digest(result["dataset_id"])
    _digest(result["tokenizer_sha256"])
    _digest(result["prompt_sha256"])
    if len(result["prompts"]) != 8 or len(result["hashes"]) != 8:
        raise ValueError("Expected eight dataset prompts")
    for prompt, digest in zip(result["prompts"], result["hashes"], strict=True):
        if len(prompt) != length or hashlib.sha256(
            json.dumps(prompt, separators=(",", ":")).encode()
        ).hexdigest() != _digest(digest):
            raise ValueError("Dataset prompt differs from the selected token sequence")
    if type(requests_per_rank) is not int or not 1 <= requests_per_rank <= 16:
        raise ValueError("Expected 1 to 16 requests per rank")
    if requests_per_rank == 1:
        return result

    # Serving enumerates local slots before ranks. Preserve the rank's
    # standard request in slot zero and give EP8 all eight distinct books.
    order = [(rank + slot) % 8 for rank in range(8) for slot in range(requests_per_rank)]
    rows = [struct.pack(f"<{length}i", *prompt) for prompt in result["prompts"]]
    digest = hashlib.sha256()
    for index in order:
        digest.update(rows[index])
    expanded = dict(result, prompt_sha256=digest.hexdigest())
    for key in ("prompts", "hashes", "questions", "answers"):
        if key in result:
            expanded[key] = [result[key][i] for i in order]
    return expanded


def binding(data):
    return dict(dataset_id=data["dataset_id"], prompt_sha256=data["prompt_sha256"],
                prompt_hashes=data["hashes"], tokenizer_sha256=data["tokenizer_sha256"])


def capture_inputs(directory, length, output, *, resumable, requests_per_rank=1):
    """Use a fresh private output, or resume exactly the same prompt set."""
    data = dataset(directory, length, requests_per_rank=requests_per_rank)
    out = public_cache.private_output(Path(output).resolve())
    if out.is_relative_to(Path(directory).resolve()):
        raise ValueError("Cannot write a serving snapshot into the dataset")
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    marker = out / ".dataset-capture.json"
    stamp = dict(binding(data), prompt_tokens=length)
    # The launcher creates ``logs/`` before the capture reaches this helper.
    # Treat that diagnostic directory as out-of-band so a genuinely fresh
    # capture is not rejected merely because its first log was opened.
    payload = [entry for entry in out.iterdir() if entry.name != "logs"]
    if payload:
        if (not resumable or (out / "manifest.json").exists() or not marker.is_file()
                or marker.is_symlink() or json.loads(marker.read_bytes()) != stamp):
            raise ValueError("Use a fresh directory or resume the same incomplete dataset capture")
    else:
        with marker.open("x", encoding="utf-8") as stream:
            json.dump(stamp, stream, sort_keys=True)
    return data


def capture_metadata(data, config):
    from scripts.v41_dspark_eval.versions import DEFAULT_PINS, active_versions

    if data["prompt_sha256"] != config["prompt_sha256"]:
        raise ValueError("Serving input IDs differ from the dataset")
    versions = active_versions()
    pins = {}
    for component in DEFAULT_PINS:
        row = versions[component]
        if row["status"] != "ok" or row["actual"] != row["requested"]:
            raise ValueError(f"Unverified serving component: {component}")
        pins[component] = row["actual"]
    return dict(binding(data), capture_pins=pins)


def path_for(dataset_id, checkpoint, length):
    if length not in LENGTHS:
        raise ValueError("Unsupported serving snapshot length")
    return (public_cache.ROOT / "dataset_snapshots" / _digest(dataset_id) / _digest(checkpoint)
            / f"full_{length // 1024}k_r1")


def _sha(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or indirect dataset snapshot file: {path.name}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _file_digests(path):
    from scripts.v41_dspark_eval.data_io import CACHE_POOL_NAMES

    # A CRC inside a pool would also validate an intact shard from another prompt.
    names = ["host_meta.pt", "dspark_state.pt", "reference_trace.pt"]
    names.extend(f"pools/{pool}.rank{rank}.lz4b" for pool in CACHE_POOL_NAMES for rank in range(8))
    if (path / "pools").is_symlink():
        raise ValueError("Unexpected dataset pools symlink")
    with ThreadPoolExecutor(max_workers=4) as workers:
        hashes = workers.map(_sha, (path / name for name in names))
        return dict(zip(names, hashes, strict=True))


def snapshot_record(path, data, checkpoint, length):
    """Compute the record for review offline. KV pools carry separate block checksums."""
    path = Path(path)
    if (path / "manifest.json").is_symlink():
        raise ValueError("Unexpected dataset manifest symlink")
    raw = (path / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    config = manifest["dump_config"]
    geometry = manifest["pool_geometry"]
    wanted = dict(binding(data), checkpoint_identity=checkpoint, prompt_tokens=length, requests_per_rank=1,
                  lm_head_tp=8, engram_mode="device-full", question_only=False, temperature=0.0, top_p=1.0)
    if (manifest["format"] != "v41_dspark_snapshot_v1" or manifest["world_size"] != 8
            or geometry["prompt_tokens"] != length or geometry["requests_per_rank"] != 1
            or any(config.get(key) != expected for key, expected in wanted.items())
            or config.get("prompts_file_sha256") or config.get("sample_question_sha256")
            or not re.fullmatch("[a-f0-9]{32}", manifest["snapshot_id"])):
        raise ValueError("Serving capture is not bound to this dataset and checkpoint")
    return dict(
        snapshot_id=manifest["snapshot_id"], dataset_id=data["dataset_id"], prompt_tokens=length,
        checkpoint_identity=checkpoint, prompt_sha256=data["prompt_sha256"],
        manifest_sha256=hashlib.sha256(raw).hexdigest(), capture_pins=config["capture_pins"],
        serving_build=config["serving_build"], model_source_identity=config["model_source_identity"],
        files=_file_digests(path),
    )


def answer_path(dataset_id, checkpoint):
    return path_for(dataset_id, checkpoint, 131072).with_name("answers_128k_r1")


def verified_snapshot(directory, checkpoint, length, *, path=None, manifest=None, answers=False):
    """An untrusted capture cannot opt itself into cross-version replay."""
    data = dataset(directory, length)
    if answers:
        from scripts.v41_dataset.dataset import answer_snapshot

        expected = answer_path(data["dataset_id"], checkpoint)
        record = answer_snapshot()
    else:
        expected = path_for(data["dataset_id"], checkpoint, length)
        lock = json.loads(LOCK.read_bytes())
        if lock.get("format") != "v41_dataset_snapshots_v1":
            raise ValueError("Unsupported dataset snapshot lock")
        record = lock["snapshots"].get(str(length))
    if expected.resolve() != expected or (path is not None and Path(path).resolve() != expected):
        raise ValueError("Unexpected dataset snapshot location")
    if (record is None or record != snapshot_record(expected, data, checkpoint, length)
            or (manifest is not None and manifest != json.loads((expected / "manifest.json").read_bytes()))):
        raise ValueError("Unapproved dataset snapshot or modified serving artifacts")
    return expected, record
