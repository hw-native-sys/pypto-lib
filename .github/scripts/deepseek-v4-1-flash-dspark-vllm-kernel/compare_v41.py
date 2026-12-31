# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Compare matching V4.1 runs within one decode mode at the offline engine boundary."""

import argparse
import json
from math import isfinite
from pathlib import Path


def _measure(request):
    t = request["arrival_seconds"]
    if (
        not t or len(t) != len(request["token_ids"]) or not all(map(isfinite, t))
        or not isfinite(request["elapsed_seconds"]) or not isfinite(request["start_seconds"])
        or t != sorted(t) or t[0] < 0 or t[-1] > request["elapsed_seconds"]
    ):
        raise ValueError("Missing or invalid token delivery times")
    return {
        "ttft_ms": t[0] * 1000,
        "first_to_second_ms": (t[1] - t[0]) * 1000 if len(t) >= 2 else None,
        "after_second_ms_per_token": (t[-1] - t[1]) * 1000 / (len(t) - 2) if len(t) > 2 else None,
        "request_ms": request["elapsed_seconds"] * 1000,
        "start_to_last_ms": (request["start_seconds"] + t[-1]) * 1000,
    }


def compare(runs):
    from smoke_v41 import _check
    from v41_state import ROWS

    if len(runs) < 2 or not runs[0]["results"]:
        raise ValueError("Expected at least two nonempty reports")
    first = runs[0]
    length = len(first["results"][0]["token_ids"])
    for run in runs:
        if run.get("native_match") is not True:
            raise ValueError("Expected a successful native reference comparison for every run")
        for field in ("checkpoint", "sha256", "kv_bytes", "versions", "allow_requantize"):
            if run[field] != first[field]:
                raise ValueError(f"Cannot compare different {field}")
        if run.get("draft_tokens", 3) != ROWS - 1:
            raise ValueError("Run DSpark width does not match the selected configuration")
        if run.get("kv_conversion") != first.get("kv_conversion"):
            raise ValueError("Cannot compare different KV conversion policies")
        if run["mode"] not in ("capture", "eager") or run["mode"] != first["mode"] or not run["sha256"]:
            raise ValueError("Expected pinned runs with the same decode mode")
        if run["mode"] == "eager" and run.get("pre_record_override"):
            raise ValueError("Eager runs cannot pre-record a graph")
        previous = run["init_seconds"]
        if not isfinite(previous) or previous < 0:
            raise ValueError("Invalid initialization times")
        for result in run["results"]:
            if result["start_seconds"] < previous:
                raise ValueError("Overlapping request times")
            previous = result["start_seconds"] + result["elapsed_seconds"]
        _check(run["results"], argparse.Namespace(max_tokens=length, native=False, reference=None))
        for expected, result in zip(first["results"], run["results"], strict=True):
            for field in ("prompt_token_ids", "token_ids", "ranks"):
                if result[field] != expected[field]:
                    raise ValueError(f"Cannot compare different {field}")
    return [
        {
            "worker": run["worker"], "mode": run["mode"],
            "pre_record_override": run.get("pre_record_override"),
            "init_ms": run["init_seconds"] * 1000,
            "requests": [_measure(item) for item in run["results"]],
        }
        for run in runs
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    print(json.dumps(compare([json.loads(p.read_text()) for p in parser.parse_args().runs]), indent=2))
