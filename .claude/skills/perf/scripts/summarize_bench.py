# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Summarize pypto-lib PYPTO_BENCH raw samples per selected device."""

from __future__ import annotations

import argparse
import math
import re
import statistics
import sys
from pathlib import Path
from typing import TextIO


# Older headers may omit fields; keep their samples without inferring round timing.
HEADER_RE = re.compile(r"^\[RUN\]\s+raw samples:(?P<fields>.*)$")
TIMING_FIELD = r"(?P<metric>eff_us|aicore_wall_us)"
METRIC_NAMES = {"eff_us": "Effective", "aicore_wall_us": "AICore wall"}
SAMPLE_RE = re.compile(
    rf"^\[RUN\]\s+rank\s+(?P<rank>\S+)\s+raw\s+n=(?P<n>\d+)\s+{TIMING_FIELD}=\[(?P<samples>[^\]]*)\]\s*$"
)
# Golden summarizes the per-round maxima before rounding each raw dispatch.
ROUND_RE = re.compile(
    r"^\[RUN\]\s+(?P<metric>effective_us|aicore_wall_us) \((?P<rounds>\d+) rounds\)"
    r"\s+.*?\bmedian=(?P<median>\d+(?:\.\d+)?)\b"
)


def _parse_devices(value: str) -> list[str]:
    devices = [item.strip() for item in value.split(",") if item.strip()]
    if not devices:
        raise argparse.ArgumentTypeError("provide at least one device ID")
    return devices


def _parse_samples(value: str) -> list[float]:
    if not value.strip():
        return []
    return [float(item.strip()) for item in value.split(",")]


class Block:
    """One raw benchmark block: its samples plus the context to read them."""

    def __init__(
        self, rounds: int | None, ranks: int | None = None, *,
        warmup: int | None = None, flattened: bool = False, metric: str = "eff_us",
    ) -> None:
        self.rounds = rounds
        self.ranks = ranks
        self.warmup = warmup
        self.flattened = flattened
        self.metric = metric
        self.rows: list[tuple[str, int, list[float]]] = []
        self.round_median: float | None = None


def _read_blocks(stream: TextIO) -> list[Block]:
    blocks: list[Block] = []
    current: Block | None = None
    pending = None

    for raw_line in stream:
        line = raw_line.rstrip("\n")

        summary = ROUND_RE.match(line)
        if summary:
            pending = summary
            continue

        header = HEADER_RE.match(line)
        if header is not None:
            fields = dict(re.findall(r"(\w+)=(\w+)", header.group("fields")))
            current = Block(
                int(fields["rounds"]) if "rounds" in fields else None,
                int(fields["ranks"]) if "ranks" in fields else None,
                warmup=int(fields["warmup"]) if "warmup" in fields else None,
                flattened=fields.get("fallback_flattened", "0") != "0",
                metric=fields.get("metric", "eff_us"),
            )
            if pending:
                metric = "eff_us" if pending["metric"] == "effective_us" else pending["metric"]
                if metric == current.metric and int(pending["rounds"]) == current.rounds:
                    current.round_median = float(pending["median"])
                pending = None
            blocks.append(current)
            continue

        match = SAMPLE_RE.match(line)
        if match is None:
            continue
        if current is None:
            current = Block(None, metric=match.group("metric"))
            pending = None
            blocks.append(current)
        if match.group("metric") != current.metric:
            raise ValueError("raw sample metric differs from the benchmark block header")
        current.rows.append(
            (
                match.group("rank"),
                int(match.group("n")),
                _parse_samples(match.group("samples")),
            )
        )

    return blocks


def _open_input(path: Path | None) -> TextIO:
    if path is None:
        return sys.stdin
    return path.open(encoding="utf-8", errors="replace")


def _print_headline(block: Block, device_of: dict[str, str]) -> None:
    """Report the median of each round's maximum rank total."""
    if block.flattened or block.rounds is None or block.ranks is None:
        print(
            "warning: flattened samples or missing round/rank metadata; "
            "no per-round headline is available",
            file=sys.stderr,
        )
        return

    if any(0.0 in samples for _, _, samples in block.rows):
        print("warning: missing dispatch timings; no per-round headline is available", file=sys.stderr)
        return

    median = block.round_median
    source = "benchmark summary"
    if median is None:
        # The header and sample counts were validated before printing. Each
        # rank can issue a different number of serial dispatches per round.
        totals = []
        for _, n, samples in block.rows:
            width = n // block.rounds
            totals.append([sum(samples[i:i + width]) for i in range(0, n, width)])
        median = statistics.median(map(max, zip(*totals, strict=True)))
        source = "raw samples"

    print()
    if len(device_of) == 1:
        rank, device = next(iter(device_of.items()))
        label = f"median of device {device} (rank {rank})"
    else:
        label = f"median of per-round maxima across {len(device_of)} ranks"
    print(f"**headline** {median:.2f} us — {label}, from the {source}.")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Parse raw benchmark log lines and print per-device timing "
            "statistics as Markdown tables."
        )
    )
    parser.add_argument(
        "--devices",
        required=True,
        type=_parse_devices,
        help="Comma-separated device IDs in the order passed to the target",
    )
    parser.add_argument(
        "log",
        nargs="?",
        type=Path,
        help="Task log path; read standard input when omitted",
    )
    args = parser.parse_args()

    try:
        with _open_input(args.log) as stream:
            blocks = _read_blocks(stream)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    if not blocks:
        print("No PYPTO_BENCH raw samples found.", file=sys.stderr)
        return 1

    for block_index, block in enumerate(blocks, start=1):
        ranks = [rank for rank, _, _ in block.rows]
        if not ranks or len(set(ranks)) != len(ranks):
            print("error: empty block or duplicate rank samples", file=sys.stderr)
            return 1
        if block.ranks is not None and len(ranks) != block.ranks:
            print(
                f"error: block declares {block.ranks} ranks, but {len(ranks)} were parsed",
                file=sys.stderr,
            )
            return 1
        if len(blocks) > 1:
            print(f"### Benchmark block {block_index}")
            print()
        rounds = block.rounds if block.rounds is not None else "unknown"
        warmup = block.warmup if block.warmup is not None else "unknown"
        print(f"metric={METRIC_NAMES[block.metric]}, rounds={rounds} warmup={warmup}")
        print()
        print("| device | rank | n | min_us | max_us | median_us | mean_us | stdev_us |")
        print("|---:|---:|---:|---:|---:|---:|---:|---:|")

        mapping_is_exact = len(args.devices) == len(block.rows)
        device_of: dict[str, str] = {}
        for rank_index, (rank, declared_n, samples) in enumerate(block.rows):
            device = args.devices[rank_index] if mapping_is_exact else "unknown"
            device_of[rank] = device
            if declared_n != len(samples):
                print(
                    f"error: rank {rank} declares n={declared_n}, "
                    f"but {len(samples)} samples were parsed",
                    file=sys.stderr,
                )
                return 1
            if not samples or any(not math.isfinite(value) or value < 0 for value in samples):
                print(f"error: rank {rank} has empty or invalid samples", file=sys.stderr)
                return 1
            if not block.flattened and block.rounds is not None and (
                block.rounds <= 0 or len(samples) % block.rounds != 0
            ):
                print(f"error: rank {rank} has incomplete rounds", file=sys.stderr)
                return 1

            valid_samples = [sample for sample in samples if sample > 0.0]
            missing = len(samples) - len(valid_samples)
            if missing:
                print(
                    f"warning: rank {rank}: excluded {missing} zero-valued missing timing samples; "
                    "n counts valid samples",
                    file=sys.stderr,
                )
            samples = valid_samples
            if not samples:
                print(f"| {device} | {rank} | 0 | N/A | N/A | N/A | N/A | N/A |")
                continue
            stdev = statistics.stdev(samples) if len(samples) > 1 else 0.0
            print(
                f"| {device} | {rank} | {len(samples)} | "
                f"{min(samples):.2f} | {max(samples):.2f} | "
                f"{statistics.median(samples):.2f} | "
                f"{statistics.fmean(samples):.2f} | {stdev:.2f} |"
            )

        _print_headline(block, device_of)
        if block_index != len(blocks):
            print()

    if any(len(block.rows) != len(args.devices) for block in blocks):
        print(
            "warning: runtime rank count does not match the selected device "
            "count; device labels are unknown",
            file=sys.stderr,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
