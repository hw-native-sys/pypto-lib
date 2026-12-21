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
INPUT_SHA = "bb8cc310922faea502f4a3bb6cb42140285079a90016e863a8266d4b01309f79"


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
    if not re.fullmatch("[0-9a-f]{64}", dataset_id) or any(len(dataset[k]) < 8 for k in fields):
        raise ValueError("Expected eight 128K dataset prompts with a SHA-256 dataset ID")
    records = []
    for index in range(8):
        ids, question, answer, sha = (dataset[k][index] for k in fields)
        _validate(ids, sha)
        if not all(isinstance(s, str) and s.strip() for s in (question, answer)):
            raise ValueError("Each prompt needs a question and an expected answer")
        records.append(dict(question=question, answer=answer, input_sha256=sha))
    manifest = dict(dataset_id=dataset_id, records=records)
    if "tokenizer_sha256" in dataset:
        manifest["tokenizer_sha256"] = dataset["tokenizer_sha256"]
    for index in range(8):
        _path(root, index).write_bytes(encode(dataset["prompts"][index]))
    (root / "dataset.json").write_bytes(encode(manifest))
    return dict(dataset_id=dataset_id, dataset_sha256=digest(manifest))


def check_tokenizer(data, tokenizer):
    if (
        "tokenizer_sha256" in data
        and hashlib.sha256(tokenizer.read_bytes()).hexdigest() != data["tokenizer_sha256"]
    ):
        raise ValueError("Dataset and checkpoint tokenizers differ")


def load_manifest(root):
    """Match the run's immutable pin, including the mapping from questions to expected answers."""
    path = root / "dataset.json"
    pins = root.parent / "versions.json"
    versions = json.loads(pins.read_bytes()) if pins.exists() else {}
    if "dataset_id" not in versions and "dataset_sha256" not in versions and not path.exists():
        return None
    if not path.is_file() or not re.fullmatch("[0-9a-f]{64}", versions.get("dataset_id", "")):
        raise ValueError("Missing prefill dataset identity")
    data = json.loads(path.read_bytes())
    if (
        data["dataset_id"] != versions["dataset_id"]
        or len(data["records"]) != 8
        or digest(data) != versions.get("dataset_sha256")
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
    sha = identity(manifest, index)["input_sha256"] if manifest else INPUT_SHA
    ids = json.loads(_path(root, index).read_bytes())
    _validate(ids, sha)
    return ids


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
