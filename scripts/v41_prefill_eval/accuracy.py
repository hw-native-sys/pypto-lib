# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Verify Prefill input alignment and its greedy Decode continuation."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

from common.prompt_bank import (
    CONTEXT,
    VOCAB,
    check_tokenizer,
    digest,
    freeze,
    identity,
    load_manifest,
    read_prompt,
)

CONTINUATION_FORMAT = "v41_prefill_continuation_v1"
CONTINUATION_LIMIT = 64


def _digest(value, name):
    if type(value) is not str or len(value) != 64:
        raise ValueError(f"{name} must be a SHA-256 hex digest")
    try:
        int(value, 16)
    except ValueError as exc:
        raise ValueError(f"{name} must be a SHA-256 hex digest") from exc
    return value


def _state_checks(value, name):
    if not isinstance(value, dict) or value.get("passed") is not True:
        raise ValueError(f"{name} must report passed=true")
    failures = []

    def walk(node, path):
        if isinstance(node, bool):
            if not node:
                failures.append(path)
        elif isinstance(node, dict):
            for key, child in node.items():
                if key in {"passed", "ok", "valid"} and child is False:
                    failures.append(f"{path}.{key}")
                else:
                    walk(child, f"{path}.{key}")
        elif isinstance(node, list):
            for index, child in enumerate(node):
                walk(child, f"{path}[{index}]")

    walk(value, name)
    if failures:
        raise ValueError(f"{name} contains failed checks: {', '.join(failures)}")


def _text(value, name):
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be non-empty text")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{name} must be valid UTF-8 text") from exc
    return value


def _tokens(value, name):
    if not isinstance(value, list) or any(type(token) is not int or token < 0 for token in value):
        raise ValueError(f"{name} must be a list of nonnegative token IDs")
    return value


def _side(side, name):
    if not isinstance(side, dict):
        raise ValueError(f"Missing {name} continuation side")
    tokens = _tokens(side.get("token_ids"), f"{name}.token_ids")
    eos = side.get("eos")
    if type(eos) is not bool:
        raise ValueError(f"{name}.eos must be boolean")
    eos_index = side.get("eos_index")
    if eos:
        if type(eos_index) is not int or not 0 <= eos_index < len(tokens):
            raise ValueError(f"{name}.eos_index must point into token_ids")
    elif eos_index is not None:
        raise ValueError(f"{name}.eos_index must be null when eos=false")
    _state_checks(side.get("state_checks"), f"{name}.state_checks")
    _text(side.get("text"), f"{name}.text")
    return tokens, eos, eos_index, side["text"]


def _compare_token_prefix(actual, reference, *, limit, rank):
    """Compare up to limit tokens, including EOS when it occurs in-range."""
    a_tokens, a_eos, a_eos_index, a_text = _side(actual, f"rank {rank} pypto")
    r_tokens, r_eos, r_eos_index, r_text = _side(reference, f"rank {rank} reference")
    if a_eos != r_eos:
        raise ValueError(f"rank {rank} EOS presence differs")
    if a_eos and a_eos_index != r_eos_index and min(a_eos_index, r_eos_index) < limit:
        raise ValueError(f"rank {rank} EOS position differs")
    if a_eos and a_eos_index is not None and a_eos_index < limit:
        required = a_eos_index + 1
    else:
        required = limit
    if len(a_tokens) < required or len(r_tokens) < required:
        raise ValueError(f"rank {rank} continuation has fewer than {required} tokens")
    if a_tokens[:required] != r_tokens[:required]:
        mismatch = next(i for i, (a, r) in enumerate(zip(a_tokens, r_tokens)) if a != r)
        raise ValueError(f"rank {rank} token mismatch at offset {mismatch}")
    if a_text != r_text:
        raise ValueError(f"rank {rank} decoded text differs")
    return {
        "rank": rank,
        "compared_tokens": required,
        "matched_tokens": required,
        "eos": a_eos,
        "eos_index": a_eos_index,
        "text": a_text,
    }


def compare_continuation(path, *, prefill_input_digest, dataset_id, question_index=0,
                         limit=CONTINUATION_LIMIT):
    """Validate a same-KV Prefill-to-Decode continuation artifact.

    The artifact is intentionally separate from the Prefill sanity output. It must
    identify the exact Prefill input and both KV producers, then provide one
    PyPTO/reference Decode record per rank. A missing artifact is a hard failure.
    """
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"Missing required Prefill continuation record: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("format") != CONTINUATION_FORMAT:
        raise ValueError(f"Expected {CONTINUATION_FORMAT} continuation record")
    if type(data.get("limit")) is not int or data["limit"] != limit:
        raise ValueError(f"Continuation limit must be exactly {limit}")
    if data.get("dataset_id") != dataset_id or data.get("question_index") != question_index:
        raise ValueError("Continuation dataset identity differs from Prefill accuracy input")
    if data.get("prefill_input_digest") != prefill_input_digest:
        raise ValueError("Continuation Prefill input digest differs from accuracy input")
    provenance = data.get("kv_provenance")
    if not isinstance(provenance, dict):
        raise ValueError("Missing kv_provenance")
    for producer in ("pypto", "reference"):
        item = provenance.get(producer)
        if not isinstance(item, dict) or not item.get("snapshot_id"):
            raise ValueError(f"Missing {producer} KV snapshot provenance")
        _digest(item.get("sha256"), f"{producer} KV snapshot sha256")
        if item.get("prefill_input_digest") != prefill_input_digest:
            raise ValueError(f"{producer} KV provenance input digest differs")
    ranks = data.get("ranks")
    if not isinstance(ranks, list) or [row.get("rank") for row in ranks] != list(range(8)):
        raise ValueError("Continuation must contain ranks 0 through 7 in order")
    checks = [
        _compare_token_prefix(row.get("pypto"), row.get("reference"), limit=limit, rank=row["rank"])
        for row in ranks
    ]
    return {
        "format": CONTINUATION_FORMAT,
        "limit": limit,
        "prefill_input_digest": prefill_input_digest,
        "kv_provenance": provenance,
        "passed": True,
        "passed_ranks": len(checks),
        "matched_tokens": sum(row["matched_tokens"] for row in checks),
        "required_tokens": sum(row["compared_tokens"] for row in checks),
        "ranks": checks,
    }


def first(tokenizer, token):
    if type(token) is not int or not 0 <= token < VOCAB:
        raise ValueError("Invalid greedy token")
    text = tokenizer.decode([token], skip_special_tokens=False)
    # Incomplete UTF-8 and special tokens cannot certify character agreement.
    char = text[:1]
    if not char or char == "\ufffd" or token in tokenizer.get_added_tokens_decoder():
        char = None
    return {"id": token, "char": char}


def compare(work, tokenizer, ids, *, manifest, balanced=False):
    import torch

    capture = work / "real-di/real-4096"
    replay = work / "pypto-real-4k"
    checks = json.loads((replay / "sanity.json").read_text())["checks"]
    if len(checks) != 8:
        raise ValueError("Need all PyPTO ranks")
    rows = []
    for rank, check in enumerate(checks):
        index = rank if balanced else 0
        expected = identity(manifest, index)
        request = read_prompt(work / "real-di", manifest, index) if balanced else ids
        inputs = torch.load(capture / f"input-{rank}.pt", map_location="cpu", weights_only=True)
        ref = json.loads((capture / f"greedy-{rank}.json").read_text())
        if (
            check["rank"] != rank
            or ref["rank"] != rank
            or ref["input_sha256"] != digest(request)
            or inputs.get("prompt", {}) != expected
            or any(ref.get(k) != v for k, v in expected.items())
            or inputs["input_ids"].flatten().tolist() != request[-4096:]
            or inputs["positions"].flatten().tolist() != list(range(CONTEXT - 4096, CONTEXT))
        ):
            raise ValueError(f"Unaligned 4K accuracy input on rank {rank}")
        rows.append(
            {
                "rank": rank,
                **expected,
                "pypto": first(tokenizer, check["greedy"]),
                "deepinfer": first(tokenizer, ref["greedy"]),
            }
        )
    return {"ranks": rows, **identity(manifest, 0)}


def verify_banks(lookup, plan):
    import torch

    for layer in plan["layer_ids"]:
        rows = torch.load(lookup / f"layer-{layer}.pt", map_location="cpu", mmap=True, weights_only=True)
        digests = {k: hashlib.sha256(rows[k].numpy()).hexdigest() for k in ("weight", "scale")}
        if digests != plan["bank_sha256"][layer]:
            raise ValueError(f"Changed checkpoint Engram data in layer {layer}")


def validate_lookup(work, expected_sha):
    """Refuse to promote synthetic or stale output as a checkpoint accuracy result."""
    import torch

    ref = work / "real-di/real-4096"
    case = work / "pypto-real-4k"
    if "DI_SHARED_ENGRAM_FIXTURE=0 " not in (ref / "command").read_text():
        raise ValueError("Accuracy requires real Engram on DeepInfer")
    plan = torch.load(work / "real-di/lookup/map.pt", map_location="cpu", mmap=True, weights_only=True)
    if plan["input_sha256"] != expected_sha or plan["layer_ids"] != [1, 14]:
        raise ValueError("Unexpected Engram lookup input")
    verify_banks(work / "real-di/lookup", plan)
    for rank in range(8):
        blob = torch.load(ref / f"engram-rank{rank}.pt", map_location="cpu", weights_only=True)
        if (
            not blob.get("real_table")
            or not torch.equal(blob["hashes"], plan["hashes"][:, -4096:])
            or not torch.equal(blob["ngram_token_ids"], plan["ngram_token_ids"][-4096:])
        ):
            raise ValueError(f"Unverified Engram hashes for rank {rank}")
    rows = sum(len(keys) for keys in plan["keys"])
    # Each four-way table is replicated once across the eight ranks.
    wanted = {"engram_payload": 2 * rows * 256, "engram_scales": 2 * rows * 8}
    actual = json.loads((case / "sanity.json").read_text())["audit"]
    if {r["name"]: r.get("checkpoint_bytes") for r in actual if r["ranks"] == list(range(8))} != wanted:
        raise ValueError("Incomplete PyPTO checkpoint table readback")
    return rows


def prepare_dataset(work, directory=None):
    """Load the shared release once, then use the private frozen copy for every phase."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from scripts.v41_dataset.dataset import default_directory, load

    if directory is None:
        directory = default_directory()
    if not directory.is_absolute():
        raise ValueError("Expected an absolute dataset directory")
    pins = work / "versions.json"
    versions = json.loads(pins.read_bytes())
    data = load(directory, length=CONTEXT)
    check_tokenizer(data, Path(os.environ["PREFILL_CHECKPOINT"]) / "tokenizer.json")
    versions.update(freeze(work / "real-di", data))
    pins.write_text(json.dumps(versions, indent=2, sort_keys=True) + "\n")


def main():
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "check"))
    parser.add_argument("--dataset-dir", type=Path)
    parser.add_argument(
        "--continuation",
        type=Path,
        help="Same-Prefill-KV Decode continuation.json. Required for check.",
    )
    args = parser.parse_args()
    work = Path.cwd()
    tokenizer = Tokenizer.from_file(str(Path(os.environ["PREFILL_CHECKPOINT"]) / "tokenizer.json"))
    if tokenizer.get_vocab_size() != VOCAB:
        raise ValueError("Expected the Flash-1017 tokenizer")
    if args.action == "prepare":
        prepare_dataset(work, args.dataset_dir)
        return
    if args.dataset_dir is not None:
        parser.error("Only prepare can select a dataset")
    root = work / "real-di"
    manifest = load_manifest(root)
    check_tokenizer(manifest, Path(os.environ["PREFILL_CHECKPOINT"]) / "tokenizer.json")
    ids = read_prompt(root, manifest, 0)
    separate = work / "natural"
    if load_manifest(separate / "real-di") != manifest:
        raise ValueError("Different prefill datasets for timing and accuracy")
    ref = separate / "real-di/real-4096"
    case = separate / "pypto-real-4k"
    for directory in (ref, case):
        if (directory / "task-status").read_text().strip() != "completed (exit=0)":
            raise ValueError("Incomplete natural-routing accuracy run")
    if (
        "DI_ACCURACY_ONLY=1 " not in (ref / "command").read_text()
        or "--force-physical-routing" in (case / "flags").read_text()
        or not (case / "accuracy-only").is_file()
        or (case / "task.log").read_text().count("[INPUT] restored all active cache slots") != 1
    ):
        raise ValueError("Expected a dedicated natural-routing replay")
    if (
        len(
            {
                row["rank"]
                for row in json.loads((case / "aligned.json").read_text())
                if row.get("prompt") == identity(manifest, 0)
                and row["embedding_match"]
                and row["layers"] == 40
                and not row["history"]["capture_errors"]
                and row["history"]["prefix_min_cosine"] > 0.98
            }
        )
        != 8
    ):
        raise ValueError("Incomplete natural-routing alignment")
    result = compare(separate, tokenizer, ids, manifest=manifest)
    result["routing"] = "natural"
    result["engram_checkpoint_rows"] = validate_lookup(separate, digest(ids))
    continuation = args.continuation or (separate / "continuation.json")
    result["continuation"] = compare_continuation(
        continuation,
        prefill_input_digest=digest(ids),
        dataset_id=manifest["dataset_id"],
        question_index=0,
    )
    # Report the forced-route observation separately. Its expert choices
    # are intentionally unrelated to the model's logical gate decisions.
    if (work / "pypto-real-4k/sanity.json").exists():
        result["balanced"] = compare(work, tokenizer, ids, manifest=manifest, balanced=True)["ranks"]
    (work / "accuracy.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
