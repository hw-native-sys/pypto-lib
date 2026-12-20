# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Measure async Qwen Kernel DELTA arrivals after independent audited qualification."""

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path

from smoke import run_case

CASES = ("tmr-eager", "tmr-capture", "hbg-eager", "hbg-capture")
BATCH, ROUNDS, SKIP = 16, 7, 5
# Frozen native vLLM Qwen3-14B reference, including the first token from prefill.
PARAGRAPH = [
    32, 53142, 24017, 13598, 264, 5326, 1922, 315, 35517, 11, 23501, 11, 24824, 11, 323, 13656,
    11291, 13, 1752, 1817, 4343, 279, 4143, 3255, 279, 3728, 11, 279, 2530, 315, 279, 1995, 11,
    323, 1246, 279, 1992, 5497, 916, 882, 13, 2379, 9429, 18706, 14043, 448, 6788, 14043, 11, 323,
    807, 1868, 35118, 10695, 369, 3395, 518, 279, 1790, 6438, 624,
]
# Specify the country order: free continuation can branch at the fifth country.
PROMPT = PARAGRAPH * 53 + PARAGRAPH[:32] + [
    198, 852, 279, 92999, 315, 1493, 5837, 304, 6896, 419, 1973, 11, 825, 11652, 817, 3146,
    25, 9625, 11, 9856, 11, 15344, 11, 17689, 11, 279, 3639, 15072, 11, 8359, 11, 6323,
    11, 5616, 11, 6747, 11, 8330, 11, 14867, 11, 12270, 11, 6864, 11, 4882, 11862, 11,
    23968, 11, 29467, 11, 24427, 11, 27602, 11, 23190, 11, 31503, 11, 34340, 11, 36255, 11,
    34898, 11, 32961, 624, 785, 6722, 315, 9625, 374,
]
EXPECTED = [
    12095, 624, 785, 6722, 315, 9856, 374, 19846, 624, 785, 6722, 315, 15344, 374, 21718, 624,
    785, 6722, 315, 17689, 374, 24081, 624, 785, 6722, 315, 279, 3639, 15072, 374, 7148, 624,
    785, 6722, 315, 8359, 374, 22415, 624, 785, 6722, 315, 6323, 374, 26194, 624, 785, 6722,
    315, 5616, 374, 26549, 624, 785, 6722, 315, 6747, 374, 1532, 21996, 624, 785, 6722, 315,
    8330, 374, 68790, 624, 785, 6722, 315, 14867, 374, 52550, 624, 785, 6722, 315, 12270, 374,
    12270, 4311, 624, 785, 6722, 315, 6864, 374, 32166, 624, 785, 6722, 315, 4882, 11862, 374,
    50189, 624, 785, 6722, 315, 23968, 374, 63033, 624, 785, 6722, 315, 29467, 374, 59016, 624,
    785, 6722, 315, 24427, 374, 45826, 624, 785, 6722, 315, 27602, 374, 72176, 624, 785, 6722,
]


def limits(raw):
    if not raw:
        return {}
    values = json.loads(raw)
    if not isinstance(values, dict) or values.keys() != set(CASES) or any(
        type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in values.values()
    ):
        raise ValueError("expected one positive finite TPOT limit in ms per Kernel case")
    return values


def summarize(rows):
    if len(rows) != BATCH or len({row["request_id"] for row in rows}) != BATCH:
        raise ValueError("expected a full batch of distinct requests")
    for row in rows:
        stamps = row["timestamps_ns"]
        if row["tokens"] != EXPECTED or len(stamps) != len(EXPECTED) or any(
            b <= a for a, b in zip(stamps, stamps[1:])
        ):
            raise ValueError("invalid Kernel token stream or timestamps")
    positions = [statistics.median(column) for column in zip(*(row["timestamps_ns"] for row in rows), strict=True)]
    intervals = [(b - a) / 1e6 for a, b in zip(positions, positions[1:])][SKIP:]
    mean = statistics.fmean(intervals)
    return {"tpot_ms": mean, "p99_ms": sorted(intervals)[math.ceil(0.99 * len(intervals)) - 1],
            "tokens_per_second": BATCH * 1000 / mean}


def measure(sample, limit):
    attempts = []
    for _ in range(2):
        cohorts = sample()
        if len(cohorts) != ROUNDS + 1:
            raise ValueError("missing warmup or measurement rounds")
        warmup, *rounds = map(summarize, cohorts)
        mean = statistics.fmean(row["tpot_ms"] for row in rounds)
        attempts.append(dict(warmup=warmup, rounds=rounds, mean_ms=mean))
        if limit is None or mean <= limit:
            break
    status = "unrated" if limit is None else "pass" if mean <= limit else "regression"
    return dict(status=status, limit_ms=limit, attempts=attempts)


def run_case_series(output, case, limit):
    def launch(stage):
        path = output / f"{case}-{stage}-result.json"
        if path.exists():
            raise FileExistsError(f"use a fresh output directory: {path}")
        subprocess.run([sys.executable, __file__, str(output), "--case", case, "--stage", stage], check=True)
        result = json.loads(path.read_text())
        if (f"{result['runtime']}-{result['mode']}" != case or not result["async_scheduling"]
                or result["input_tokens_per_request"] != len(PROMPT) or result["output_tokens_per_request"] != len(EXPECTED)
                or result["engine_exit_code"] != 0):
            raise ValueError(f"unexpected Kernel result for {case} {stage}")
        return result

    def sample():
        result = launch(next(stages))
        for field in ("device_id", "artifact_metadata_sha256", "packages", "model_sources"):
            if result[field] != audit[field]:
                raise ValueError(f"{case}: {field} changed after qualification")
        return result["request_streams"]

    audit = launch("audit")
    stages = iter(("timing", "confirm"))
    return measure(sample, limit)


def run(output):
    thresholds = limits(os.getenv("QWEN_KERNEL_TPOT_LIMITS_MS"))
    report = {}
    for case in CASES:
        report[case] = run_case_series(output, case, thresholds.get(case))
        (output / "performance-result.json").write_text(json.dumps(report, indent=2) + "\n")
        print(case, report[case]["status"], report[case]["attempts"][-1]["mean_ms"], flush=True)
    return int(any(item["status"] == "regression" for item in report.values()))


def publish(output):
    path = output / "performance-result.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    print("## Qwen3-14B async Kernel: Engine DELTA, B16, 3338 in / 128 out\n")
    print("| Case | Seven-round mean (ms) | Mean P99 (ms) | Batch tok/s | Limit (ms) | Verdict |")
    print("| --- | ---: | ---: | ---: | ---: | --- |")
    failed = False
    for case in CASES:
        if case not in results:
            print(f"| {case} | - | - | - | - | missing |")
            failed = True
            continue
        entry = results[case]
        means = " -> ".join(f"{attempt['mean_ms']:.3f}" for attempt in entry["attempts"])
        rounds = entry["attempts"][-1]["rounds"]
        p99 = statistics.fmean(row["p99_ms"] for row in rounds)
        throughput = statistics.fmean(row["tokens_per_second"] for row in rounds)
        print(f"| {case} | {means} | {p99:.3f} | {throughput:.1f} | {entry['limit_ms'] or '-'} | {entry['status']} |")
        failed |= entry["status"] not in ("pass", "unrated")
    return int(failed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--stage", choices=("audit", "timing", "confirm"))
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if bool(args.case) != bool(args.stage) or (args.report and args.case):
        parser.error("--case and --stage must be paired and are incompatible with --report")
    if args.report:
        sys.exit(publish(args.prepared))
    if not args.case:
        sys.exit(run(args.prepared))
    args.runtime, args.mode = args.case.split("-")
    args.async_scheduling = True
    args.model = Path(os.environ["PYPTO_QWEN3_MODEL_DIR"])
    args.output = args.prepared / f"{args.case}-{args.stage}-result.json"
    timed = args.stage != "audit"
    run_case(args, ROUNDS + 1 if timed else 1, performance_case=(PROMPT, EXPECTED), timing=timed)
