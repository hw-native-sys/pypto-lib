# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""One diagnostic step of a prepared PR 2198 decode case on eight allocated A5 devices."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch


@contextmanager
def capture_step(runtime, raw, warmup):
    """Instrument only the selected worker's first post-warmup CallConfig."""
    prepare = runtime.prepare_persistent
    calls = 0
    kernels = []

    @contextmanager
    def instrument(compiled, config, **kwargs):
        nonlocal calls
        if config.enable_chip_swimlane or calls:
            raise ValueError("Expected one unprofiled decode session")
        with prepare(compiled, config, **kwargs) as worker:
            original = worker._prepare_dispatch_config

            def configure(program, options, dispatch_id):
                nonlocal calls
                if program is not compiled or options.dfx_options().any():
                    raise ValueError("Unexpected program or concurrent DFX capture")
                call, directory, two_pass = original(program, options, dispatch_id)
                if directory is not None or two_pass or calls > warmup:
                    raise ValueError("Expected exactly one native dispatch per decode step")
                if calls == warmup:
                    # L3 RunConfig would run the graph and timing passes on the same KV.
                    # Enable both collectors on this single native dispatch instead.
                    raw.mkdir()
                    call.output_prefix = str(raw)
                    call.enable_dep_gen = True
                    call.enable_chip_swimlane = 1
                    kernels.extend((Path(program.output_dir) / "next_levels").glob("*/kernel_config.py"))
                calls += 1
                return call, directory, two_pass

            with patch.object(worker, "_prepare_dispatch_config", configure):
                yield worker

    with patch.object(runtime, "prepare_persistent", instrument):
        yield kernels
    if calls != warmup + 1:
        raise RuntimeError(f"Expected {warmup + 1} decode steps, got {calls}")


def selection(suite, driver, argv):
    """Use the suite's parser and prepared defaults, including config overrides."""
    if suite == "throughput":
        args = driver.build_parser().parse_args(argv)
        perf = driver._load_optional_config(args.config).get("perf", {})
        if args.resume or len(driver._perf_cases(args, perf)) != 1:
            raise ValueError("Select one --ep-mode and one --batches value without --resume")
        warmup = int(driver._option(args, perf, "warmup", 3))
    else:
        args = driver.parser().parse_args(argv)
        if args.check_replay or not args.cases or len(args.cases) != 1:
            raise ValueError("Select one prepared --cases index without --check-replay")
        plan = json.loads((args.workdir / "plan.json").read_text())
        warmup, _ = driver._sizes(args, plan)
    if args.device is not None:
        requested = args.device if isinstance(args.device, str) else ",".join(map(str, args.device))
        if requested != os.environ.get("TASK_DEVICE"):
            raise ValueError("Requested devices differ from the allocation")
    if args.output_dir or args.rounds not in (None, 1) or warmup < 0:
        raise ValueError("The skill owns --output-dir and runs one diagnostic round after warmup")
    return warmup


@patch.dict(os.environ, PYPTO_BENCH="0")
def capture(suite, output, options):
    devices = os.environ.get("TASK_DEVICE")
    if not devices:
        raise ValueError("Set TASK_DEVICE inside an eight-device allocation")
    cards = [int(card) for card in devices.split(",")]
    if len(cards) != 8 or len(set(cards)) != 8 or min(cards) < 0:
        raise ValueError("Expected eight distinct allocated devices in TASK_DEVICE")
    from scripts.v41_dspark_eval import runtime

    if suite == "throughput":
        from scripts.v41_dspark_eval import eval as driver
    else:
        from scripts.v41_lowlat_eval import eval as driver

    argv = ["perf", *options]
    warmup = selection(suite, driver, argv)
    run = output / "diagnostic"
    output.mkdir(parents=True, exist_ok=False)
    argv.extend(["-d", devices, "--rounds", "1", "--output-dir", str(run)])
    if suite == "throughput":
        argv.append("--no-report")
    print("Device swimlane only. Exclude all timings from benchmarks.", flush=True)
    with capture_step(runtime, output / "raw", warmup) as kernels:
        if driver.main(argv):
            raise RuntimeError("Decode validation failed")

    if suite == "throughput":
        result = "diagnostic/perf_summary.json"
        (row,) = json.loads((output / result).read_text())["results"]
        ep = row["ep_mode"]
        mode = "native EP8" if ep == 8 else f"equivalent EP{ep} on EP8"
        case = f"Throughput · {mode} · B{row['per_rank_batch']} per card"
    else:
        result = "diagnostic/results.json"
        (row,) = json.loads((output / result).read_text())
        case = f"Low latency · TP8 · {row['prompt_tokens']} tokens · case {row['case_index']}"
    if row["devices"] != cards or row["warmup"] != warmup or row["rounds"] != 1:
        raise ValueError("Decode result disagrees with capture")
    for rank in range(8):
        records = list((output / "raw" / f"rank{rank}").rglob("chip_swimlane_records.json"))
        if len(records) != 1 or not records[0].stat().st_size:
            raise ValueError(f"Missing or ambiguous device records for rank {rank}")
    manifest = dict(case=case, devices=cards, warmup=warmup, result=result, diagnostic_only=True, level=1,
                    kernel=str(kernels[0].resolve()) if len(kernels) == 1 else None)
    (output / "capture.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Capture complete. Render after releasing the devices in {output}")


if __name__ == "__main__":
    os.umask(0o077)
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("throughput", "lowlat"))
    parser.add_argument("output", type=Path, help="New private directory")
    parser.add_argument("options", nargs=argparse.REMAINDER, help="Single-case perf options")
    args = parser.parse_args()
    capture(args.suite, args.output.resolve(), args.options)
