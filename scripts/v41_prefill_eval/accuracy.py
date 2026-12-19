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

CONTEXT = 131072
TAIL = "\n\nComplete the final equation with a single digit.\n1+1=2\n3+3=6\n2+2="
VOCAB = 129280
INPUT_SHA = "bb8cc310922faea502f4a3bb6cb42140285079a90016e863a8266d4b01309f79"


def fixed_input(tokenizer):
    """Use checkpoint text IDs and a local generator, independent of model sampling."""
    excluded = set(tokenizer.get_added_tokens_decoder())
    valid = [i for i in range(VOCAB) if i not in excluded]
    suffix = tokenizer.encode(TAIL, add_special_tokens=False).ids
    rng = random.Random(2198)
    return [rng.choice(valid) for _ in range(CONTEXT - len(suffix))] + suffix


def digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def first(tokenizer, token):
    if type(token) is not int or not 0 <= token < VOCAB:
        raise ValueError("Invalid greedy token")
    text = tokenizer.decode([token], skip_special_tokens=False)
    # Incomplete UTF-8 and special tokens cannot certify character agreement.
    char = text[:1]
    if not char or char == "\ufffd" or token in tokenizer.get_added_tokens_decoder():
        char = None
    return {"id": token, "char": char}


def compare(work, tokenizer, ids):
    import torch

    capture = work / "real-di/real-4096"
    replay = work / "pypto-real-4k"
    checks = json.loads((replay / "sanity.json").read_text())["checks"]
    if len(checks) != 8:
        raise ValueError("Need all PyPTO ranks")
    rows = []
    for rank, check in enumerate(checks):
        inputs = torch.load(capture / f"input-{rank}.pt", map_location="cpu", weights_only=True)
        ref = json.loads((capture / f"greedy-{rank}.json").read_text())
        if (
            check["rank"] != rank
            or ref["rank"] != rank
            or ref["input_sha256"] != digest(ids)
            or inputs["input_ids"].flatten().tolist() != ids[-4096:]
            or inputs["positions"].flatten().tolist() != list(range(CONTEXT - 4096, CONTEXT))
        ):
            raise ValueError(f"Unaligned 4K accuracy input on rank {rank}")
        rows.append(
            {
                "rank": rank,
                "pypto": first(tokenizer, check["greedy"]),
                "deepinfer": first(tokenizer, ref["greedy"]),
            }
        )
    return {"input_sha256": digest(ids), "ranks": rows}


def main():
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "check"))
    args = parser.parse_args()
    work = Path.cwd()
    tokenizer = Tokenizer.from_file(str(Path(os.environ["PREFILL_CHECKPOINT"]) / "tokenizer.json"))
    if tokenizer.get_vocab_size() != VOCAB:
        raise ValueError("Expected the Flash-1017 tokenizer")
    ids = fixed_input(tokenizer)
    if digest(ids) != INPUT_SHA:
        raise ValueError("The fixed 128K prompt or tokenizer changed")
    source = work / "real-di/fixed-input.json"
    if args.action == "prepare":
        source.write_text(json.dumps(ids, separators=(",", ":")))
    else:
        if json.loads(source.read_text()) != ids:
            raise ValueError("The fixed input changed")
        separate = work / "natural"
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
                    if row["embedding_match"] and row["layers"] == 40 and not row["history"]["capture_errors"]
                }
            )
            != 8
        ):
            raise ValueError("Incomplete natural-routing alignment")
        result = compare(separate, tokenizer, ids)
        result["routing"] = "natural"
        # Report the forced-route observation separately. Its expert choices
        # are intentionally unrelated to the model's logical gate decisions.
        if (work / "pypto-real-4k/sanity.json").exists():
            result["balanced"] = compare(work, tokenizer, ids)["ranks"]
        (work / "accuracy.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
