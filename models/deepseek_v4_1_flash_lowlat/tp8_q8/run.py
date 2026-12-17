# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""Bind a prefilled 128K request to the resident TP8 program and replay it."""

import argparse
import json
import os
import statistics
import struct
import subprocess
import time
from pathlib import Path

from .layout import ENGRAM, RANKS, STEPS
from .toolchain import STACK

EOS = 1


def _engram_files(checkpoint):
    # The last two safetensors shards each hold one 2/3/4-gram table.
    files = {}
    for i, layer in enumerate((1, 14)):
        path = checkpoint / f"model-{47 + i:05d}-of-00048.safetensors"
        with path.open("rb") as reader:
            size = int.from_bytes(reader.read(8), "little")
            if not 0 < size < 1 << 24:
                raise ValueError(f"invalid safetensors header in {path}")
            header = json.loads(reader.read(size))
        for prefix, part, width in (("e", "weight", 256), ("s", "scale", 8)):
            name = f"{prefix}{i}"
            tensor = header[f"layers.{layer}.engram.embed.{part}"]
            first, last = tensor["data_offsets"]
            rows = (384006168, 384016682)[i]
            if tensor["shape"] != [rows, width] or last - first != rows * width:
                raise ValueError(f"invalid Engram layout for {name}")
            files[name] = path, 8 + size + first
    return files


def _field(path, name, offset, nbytes):
    if any(ch.isspace() for ch in str(path)):
        raise ValueError(f"expected a whitespace-free path for {name}")
    if not path.is_file() or path.stat().st_size < offset + nbytes:
        raise ValueError(f"missing or incomplete {name} at {path}")


def _request(folder, state_sizes, max_steps):
    for name, nbytes in state_sizes.items():
        path = folder / name
        _field(path, name, 0, nbytes)
        if path.stat().st_size != nbytes:
            raise ValueError(f"expected eight rank slices of {name}")
    with (folder / "state_meta").open("rb") as state:
        valid, _, anchor, committed, proposals, capacity = struct.unpack("<6i", state.read(24))
    if valid != 1 or anchor != committed or anchor < 131072 or proposals != 7 or capacity != 132000:
        raise ValueError("expected a 128K handoff with seven pending DSpark proposals")
    # Eager warm-up and an optional trace precede the first restore.
    if anchor + 8 * max(max_steps, 2 * STEPS) >= capacity:
        raise ValueError("insufficient rotary table or cache capacity")
    return anchor


def bind(build, output, checkpoint, weights, inputs, requests, max_steps):
    tables = _engram_files(checkpoint)
    state_sizes = {}
    for rank in range(RANKS):
        header, *arguments = (build / f"rank{rank}.layout").read_text().splitlines()
        plan = [header]
        for row in arguments:
            mode, key, storage, offset, length, *desc = row.split()
            offset, nbytes = int(offset), int(length)
            if storage == "-":
                plan.append(row)
                continue
            if mode == "state":
                path = requests[0] / key
                state_sizes[key] = nbytes * RANKS
            elif storage in ENGRAM:
                path, start = tables[storage]
                offset += start
            elif storage == "hash_params":
                path = inputs / "hash.i32"
            else:
                path = inputs / storage
                if not path.is_file():
                    path = weights / (storage + ".bin")
            path = path.resolve()
            _field(path, key, offset, nbytes)
            if (
                not rank
                and key == "sampling_temperatures"
                and (path.stat().st_size != RANKS * nbytes or any(path.read_bytes()))
            ):
                raise ValueError("the resident entry supports greedy sampling only")
            plan.append(" ".join([mode, key, str(path), str(offset), length, *desc]))
        (output / f"plan{rank}.txt").write_text("\n".join(plan) + "\n")
    entries = [f"{len(requests)} {max_steps - 1} {EOS}"]
    for ordinal, folder in enumerate(requests):
        anchor = _request(folder, state_sizes, max_steps)
        entries.append(f"{ordinal} {anchor} {folder}")
    (output / "requests.txt").write_text("\n".join(entries) + "\n")
    (output / "barrier").write_bytes(bytes(4096))


def launch(build, output, devices, repeats, trace):
    # Every rank owns a single stream and a separate instance of the HBG
    # binding adapter. All requests run sequentially with the same weights.
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (str(build), env.get("LD_LIBRARY_PATH"))))
    env.pop("LAT_DURATION_TABLE", None)
    processes = []
    try:
        for rank, device in enumerate(devices):
            cmd = [build / "resident", device, rank, STACK, build, output, repeats, int(trace)]
            processes.append(subprocess.Popen(list(map(str, cmd)), env=env))
        pending = set(processes)
        while pending:
            for process in tuple(pending):
                status = process.poll()
                if status is None:
                    continue
                if status:
                    raise subprocess.CalledProcessError(status, process.args)
                pending.remove(process)
            if pending:
                time.sleep(0.1)
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def _delivery(paths, ordinal):
    rows = [(p / f"req{ordinal}.tsv").read_text().splitlines() for p in paths]
    if len({lines[0] for lines in rows}) != 1:
        raise RuntimeError("TP8 ranks disagree on the final cursor")
    start, end, groups = map(int, rows[0][0].split())
    if any(len(x) != groups + 1 for x in rows):
        raise RuntimeError("incomplete request")
    begin = min(int(x[1].split()[0]) for x in rows)
    finish = max(int(x[-1].split()[1]) for x in rows)
    delivered = []
    stamps = []
    raw = 0
    for line in rows[0][1:]:
        record = list(map(int, line.split()))
        for step in range(STEPS):
            offset = 2 + 10 * step
            stamp, count = record[offset : offset + 2]
            raw += count
            if delivered and delivered[-1] == EOS:
                continue
            stamps.append(stamp)
            for token in record[offset + 2 : offset + 2 + count]:
                delivered.append(token)
                if token == EOS:
                    break
    if end - start != raw:
        raise RuntimeError("accepted token count disagrees with final position")
    gaps = [(a - b) / 1000 for a, b in zip(stamps, [begin, *stamps[:-1]], strict=True)]
    return delivered, gaps, finish - begin


def summarize(output, requests, repeats, trace):
    ranks = [output / f"rank{r}" for r in range(RANKS)]
    tokens = elapsed = 0
    intervals = []
    for i in range(repeats):
        paths = [p / f"repeat{i}" if i else p for p in ranks]
        results = []
        for ordinal in range(requests):
            ids, gaps, duration = _delivery(paths, ordinal)
            tokens += len(ids)
            intervals.extend(gaps)
            elapsed += duration
            results.append(ids)
        (output / f"tokens{i}.json").write_text(json.dumps(results))
    steps = len(intervals)
    mean_us = elapsed / 1000 / steps
    data = dict(
        effective_steps=steps,
        accepted_tokens=tokens,
        host_inclusive_us=mean_us,
        median_receipt_us=statistics.median(intervals),
        observed_tps=tokens * 1e9 / elapsed,
        tps_if_five_hits=6e6 / mean_us,
    )
    if trace:
        events = []
        for rank in ranks:
            rows = (rank / "checked/device.tsv").read_text().splitlines()
            events.append({tuple(map(int, line.split()[:2])): float(line.split()[2]) for line in rows})
        if not events[0] or any(t.keys() != events[0].keys() for t in events):
            raise ValueError("incomplete ACL event replay")
        critical = sum(max(t[k] for t in events) for k in events[0])
        data["device_us_per_executed_step"] = critical / (len(events[0]) * STEPS)
    (output / "summary.json").write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(data, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--request", type=Path, action="append")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=64, choices=range(8, 65, 8))
    parser.add_argument("--repeats", type=int, default=1, choices=range(1, 6))
    parser.add_argument("--trace", action="store_true", help="collect separate DFX and ACL event replays")
    launch_mode = parser.add_mutually_exclusive_group(required=True)
    launch_mode.add_argument("--devices", help="eight comma-separated IDs allocated to this job")
    launch_mode.add_argument(
        "--prepare-only", action="store_true", help="bind input files without opening a device"
    )
    args = parser.parse_args()
    requests = [p.resolve() for p in args.request or [args.inputs]]
    if len(requests) > RANKS:
        parser.error("at most eight consecutive requests per replay")
    devices = []
    if args.devices is not None:
        devices = [int(device) for device in args.devices.split(",")]
        if len(devices) != RANKS or len(set(devices)) != RANKS or min(devices) < 0:
            parser.error("expected 8 distinct nonnegative device IDs")
    build = args.build.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, mode=0o700)
    bind(build, output, args.checkpoint, args.weights or args.inputs, args.inputs, requests, args.max_steps)
    if args.prepare_only:
        return
    launch(build, output, devices, args.repeats, args.trace)
    summarize(output, len(requests), args.repeats, args.trace)


if __name__ == "__main__":
    main()
