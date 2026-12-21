# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Verify one fixed 128K input and compare the first greedy character on the 4K replay."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys

from common.prompt_bank import (
    CONTEXT,
    INPUT_SHA,
    VOCAB,
    check_tokenizer,
    digest,
    encode,
    freeze,
    identity,
    load_manifest,
    read_prompt,
)

TAIL = "\n\nComplete the final equation with a single digit.\n1+1=2\n3+3=6\n2+2="


def fixed_input(tokenizer):
    """Use checkpoint text IDs and a local generator, independent of model sampling."""
    excluded = set(tokenizer.get_added_tokens_decoder())
    valid = [i for i in range(VOCAB) if i not in excluded]
    suffix = tokenizer.encode(TAIL, add_special_tokens=False).ids
    rng = random.Random(2198)
    return [rng.choice(valid) for _ in range(CONTEXT - len(suffix))] + suffix


def first(tokenizer, token):
    if type(token) is not int or not 0 <= token < VOCAB:
        raise ValueError("Invalid greedy token")
    text = tokenizer.decode([token], skip_special_tokens=False)
    # Incomplete UTF-8 and special tokens cannot certify character agreement.
    char = text[:1]
    if not char or char == "\ufffd" or token in tokenizer.get_added_tokens_decoder():
        char = None
    return {"id": token, "char": char}


def compare(work, tokenizer, ids, *, manifest=None, balanced=False):
    import torch

    capture = work / "real-di/real-4096"
    replay = work / "pypto-real-4k"
    checks = json.loads((replay / "sanity.json").read_text())["checks"]
    if len(checks) != 8:
        raise ValueError("Need all PyPTO ranks")
    rows = []
    for rank, check in enumerate(checks):
        index = rank if balanced else 0
        expected = identity(manifest, index) if manifest else {}
        request = read_prompt(work / "real-di", manifest, index) if manifest and balanced else ids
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
    return {"input_sha256": digest(ids), "ranks": rows, **(identity(manifest, 0) if manifest else {})}


def verify_banks(lookup, plan):
    import torch

    for layer in plan["layer_ids"]:
        rows = torch.load(lookup / f"layer-{layer}.pt", map_location="cpu", mmap=True, weights_only=True)
        digests = {k: hashlib.sha256(rows[k].numpy()).hexdigest() for k in ("weight", "scale")}
        if digests != plan["bank_sha256"][layer]:
            raise ValueError(f"Changed checkpoint Engram data in layer {layer}")


def validate_lookup(work, expected_sha=INPUT_SHA):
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


def prepare_dataset(work, directory):
    """Use the dataset loader only at preparation time, in the selected CPU environment."""
    if not directory.is_absolute():
        raise ValueError("Expected an absolute dataset directory")
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from scripts.v41_dataset.dataset import load

    pins = work / "versions.json"
    versions = json.loads(pins.read_bytes())
    data = load(directory, length=CONTEXT)
    if "tokenizer_sha256" in data:
        check_tokenizer(data, Path(os.environ["PREFILL_CHECKPOINT"]) / "tokenizer.json")
    versions.update(freeze(work / "real-di", data))
    pins.write_text(json.dumps(versions, indent=2, sort_keys=True) + "\n")


def main():
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "check"))
    parser.add_argument("--dataset-dir", type=Path)
    args = parser.parse_args()
    work = Path.cwd()
    tokenizer = Tokenizer.from_file(str(Path(os.environ["PREFILL_CHECKPOINT"]) / "tokenizer.json"))
    if tokenizer.get_vocab_size() != VOCAB:
        raise ValueError("Expected the Flash-1017 tokenizer")
    if args.dataset_dir is not None:
        if args.action != "prepare":
            parser.error("Only prepare can select a dataset")
        prepare_dataset(work, args.dataset_dir)
        return
    root = work / "real-di"
    manifest = load_manifest(root)
    if not manifest:
        ids = fixed_input(tokenizer)
        if digest(ids) != INPUT_SHA:
            raise ValueError("The fixed 128K prompt or tokenizer changed")
        if args.action == "prepare":
            (root / "fixed-input.json").write_bytes(encode(ids))
            return
    elif args.action == "prepare":
        raise ValueError("Refusing to overwrite a dataset with the default input")
    else:
        check_tokenizer(manifest, Path(os.environ["PREFILL_CHECKPOINT"]) / "tokenizer.json")
    ids = read_prompt(root, manifest, 0)
    if args.action == "check":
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
            or (case / "task.log").read_text().count("[INPUT] restored all active cache slots") != 2
        ):
            raise ValueError("Expected a dedicated natural-routing replay")
        if (
            len(
                {
                    row["rank"]
                    for row in json.loads((case / "aligned.json").read_text())
                    if row.get("prompt") == (identity(manifest, 0) if manifest else None)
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
        # Report the forced-route observation separately. Its expert choices
        # are intentionally unrelated to the model's logical gate decisions.
        if (work / "pypto-real-4k/sanity.json").exists():
            result["balanced"] = compare(work, tokenizer, ids, manifest=manifest, balanced=True)["ranks"]
        (work / "accuracy.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
