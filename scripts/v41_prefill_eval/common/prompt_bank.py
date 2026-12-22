# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Freeze the selected 128K requests and check their identities through capture and replay."""

import hashlib
import json
import re


CONTEXT = 131072
VOCAB = 129280
# Pin the eight hashes, ordered questions, answers, tokenizer and release ID together.
# This module is copied into each worker without the rest of the repository.
MANIFEST_SHA = "9b9c6f4405287a8031efc6c0ba0dfb23a7163afa26c75af57c6e7d91204b94fc"


def encode(value):
    return json.dumps(value, separators=(",", ":")).encode()


def digest(ids):
    return hashlib.sha256(encode(ids)).hexdigest()


def _path(root, index):
    return root / ("fixed-input.json" if index == 0 else f"prompt-{index}.json")


def _validate(ids, expected):
    if (
        not isinstance(ids, list)
        or len(ids) != CONTEXT
        or any(type(token) is not int or not 0 <= token < VOCAB for token in ids)
        or digest(ids) != expected
    ):
        raise ValueError("Invalid or changed 128K prefill sequence")


def freeze(root, dataset):
    """Keep only the eight performance prompts. Accuracy uses the first of those prompts."""
    dataset_id = dataset["dataset_id"]
    fields = ("prompts", "questions", "answers", "hashes")
    if not re.fullmatch("[0-9a-f]{64}", dataset_id) or any(len(dataset[k]) != 8 for k in fields):
        raise ValueError("Expected eight 128K dataset prompts with a SHA-256 dataset ID")
    records = []
    for index in range(8):
        ids, question, answer, sha = (dataset[k][index] for k in fields)
        _validate(ids, sha)
        if not all(isinstance(s, str) and s.strip() for s in (question, answer)):
            raise ValueError("Each prompt needs a question and an expected answer")
        records.append(dict(question=question, answer=answer, input_sha256=sha))
    manifest = dict(dataset_id=dataset_id, records=records, tokenizer_sha256=dataset["tokenizer_sha256"])
    if digest(manifest) != MANIFEST_SHA:
        raise ValueError("Unexpected natural prompt release")
    for index, tokens in enumerate(dataset["prompts"]):
        with _path(root, index).open("xb") as stream:
            stream.write(encode(tokens))
    with (root / "dataset.json").open("xb") as stream:
        stream.write(encode(manifest))
    return dict(dataset_id=dataset_id, dataset_sha256=MANIFEST_SHA)


def check_tokenizer(data, tokenizer):
    if hashlib.sha256(tokenizer.read_bytes()).hexdigest() != data.get("tokenizer_sha256"):
        raise ValueError("Dataset and checkpoint tokenizers differ")


def load_manifest(root):
    """Match the run's immutable pin, including the mapping from questions to expected answers."""
    path = root / "dataset.json"
    pins = root.parent / "versions.json"
    versions = json.loads(pins.read_bytes()) if pins.exists() else {}
    if not path.is_file() or not re.fullmatch("[0-9a-f]{64}", versions.get("dataset_id", "")):
        raise ValueError("Missing prefill dataset identity")
    data = json.loads(path.read_bytes())
    if (
        versions.get("dataset_sha256") != MANIFEST_SHA
        or digest(data) != MANIFEST_SHA
        or data["dataset_id"] != versions["dataset_id"]
    ):
        raise ValueError("Changed prefill dataset manifest")
    return data


def identity(manifest, index):
    row = manifest["records"][index]
    return dict(
        dataset_id=manifest["dataset_id"],
        question_index=index,
        input_sha256=row["input_sha256"],
        expected_char=row["answer"][0],
    )


def read_prompt(root, manifest, index):
    sha = identity(manifest, index)["input_sha256"]
    ids = json.loads(_path(root, index).read_bytes())
    _validate(ids, sha)
    return ids


def verify_bank(root):
    """Reject missing or altered private inputs before queuing a job or publishing a result."""
    manifest = load_manifest(root)
    for rank in range(8):
        read_prompt(root, manifest, rank)
    return manifest


def check_suffix(snapshot, ids, tokens, expected):
    """A rank forks identical requests only from its own prompt's prefix."""
    size = min(tokens, 4096)
    copies = tokens // size
    if (
        snapshot.get("prompt") != expected
        or snapshot["input_ids"].flatten().tolist() != ids[-size:] * copies
        or snapshot["positions"].flatten().tolist() != list(range(CONTEXT - size, CONTEXT)) * copies
    ):
        raise ValueError("Mismatched prefill prompt, suffix or positions")
