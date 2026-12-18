# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""Replay prefilled requests of different lengths on the same resident TP8 program."""

import argparse
import json
import math
import os
import statistics
import struct
import subprocess
import time
from pathlib import Path

from ..config import FLASH
from . import STACK
from .layout import ENGRAM, RANKS, STEPS, VERIFY_ROWS, context_axes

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


def _request(folder, state_sizes, max_steps, capacity):
    for name, nbytes in state_sizes.items():
        path = folder / name
        _field(path, name, 0, nbytes)
        if path.stat().st_size != nbytes:
            raise ValueError(f"expected eight rank slices of {name}")
    with (folder / "state_meta").open("rb") as state:
        header = state.read(36)
        for rank in range(1, RANKS):
            state.seek(rank * (state_sizes["state_meta"] // RANKS))
            if state.read(36) != header:
                raise ValueError("TP8 ranks disagree on the request cursor or history")
    valid, _, anchor, committed, proposals, limit = struct.unpack_from("<6i", header)
    if valid != 1 or anchor != committed or anchor < 0 or proposals != VERIFY_ROWS - 1:
        raise ValueError("expected a committed prefix with seven pending DSpark proposals")
    # Even if every proposal matches, the last step must still be able
    # to publish all seven proposals for the following verification.
    if limit > capacity or anchor + VERIFY_ROWS * (max_steps + 1) > limit:
        raise ValueError(
            f"prefix {anchor} and {max_steps} steps do not fit limit {limit} and capacity {capacity}"
        )
    return anchor


def _sampling(output, inputs, weights, options):
    """Select the head once, before uploading weights or opening any device."""
    fields = (
        ("sampling_temperatures", "f", options.temperature),
        ("sampling_top_ks", "i", options.top_k),
        ("sampling_top_ps", "f", options.top_p),
        ("sampling_seeds", "i", options.seed),
    )
    files = {}
    rows = {}
    for key, kind, value in fields:
        per_rank = struct.Struct(f"<{VERIFY_ROWS}{kind}")
        if value is None:
            path = inputs / key
            if not path.is_file():
                path = weights / f"{key}.bin"
        else:
            path = output / key
            try:
                path.write_bytes(per_rank.pack(*([value] * VERIFY_ROWS)) * RANKS)
            except (OverflowError, struct.error) as exc:
                raise ValueError(f"{key} does not fit the model input dtype") from exc
        if path.stat().st_size != RANKS * per_rank.size:
            raise ValueError(f"expected eight TP8 slices of {key}")
        values = list(per_rank.iter_unpack(path.read_bytes()))
        if any(row != values[0] for row in values[1:]):
            raise ValueError(f"all ranks must use identical {key} for one TP8 request")
        files[key] = path
        rows[key] = values[0]
    if not all(math.isfinite(t) and t >= 0 for t in rows["sampling_temperatures"]):
        raise ValueError("expected finite nonnegative temperatures")
    if not all(0 <= p <= 1 for p in rows["sampling_top_ps"]):
        raise ValueError("expected top-p values in [0, 1]")
    # The full graph applies the model's small-temperature cutoff per row.
    # A mixed group always retains access to the full probability state.
    sampled = any(t > 0 for t in rows["sampling_temperatures"])
    (output / "sampling.json").write_text(json.dumps(dict(sampled=sampled, **rows), indent=2) + "\n")
    return files, sampled


def bind(build, output, checkpoint, weights, inputs, requests, max_steps, sampling, trace):
    def input_path(key):
        path = inputs / key
        return path if path.is_file() else weights / f"{key}.bin"

    tables = _engram_files(checkpoint)
    state_sizes = {}
    # RoPE is dense FP32, with one draft table per rank. The compiled
    # rank layout is a template. Resolve all context extents together,
    # independently of the live prefix in each request's state_meta.
    capacity = input_path("draft_cos").stat().st_size // (RANKS * (FLASH.qk_rope_head_dim // 2) * 4)
    axes = context_axes(capacity)
    for rank in range(RANKS):
        header, *arguments = (build / f"rank{rank}.layout").read_text().splitlines()
        plan = [header]
        for row in arguments:
            mode, key, storage, offset, length, *desc = row.split()
            offset, nbytes = int(offset), int(length)
            if storage == "-":
                plan.append(row)
                continue
            if key in axes:
                axis, extent = axes[key]
                dtype, ndim, *shape = desc
                nbytes = nbytes // int(shape[axis]) * extent
                shape[axis] = str(extent)
                offset = rank * nbytes
                desc = [dtype, ndim, *shape]
            if mode == "state":
                path = requests[0] / key
                state_sizes[key] = nbytes * RANKS
            elif storage in ENGRAM:
                path, start = tables[storage]
                offset += start
            elif storage == "hash_params":
                path = inputs / "hash.i32"
            elif storage in sampling:
                path = sampling[storage]
            else:
                path = input_path(storage)
            path = path.resolve()
            _field(path, key, offset, nbytes)
            if key in axes and path.stat().st_size != nbytes * RANKS:
                raise ValueError(f"{key} is incompatible with RoPE capacity {capacity}")
            plan.append(" ".join([mode, key, str(path), str(offset), str(nbytes), *desc]))
        (output / f"plan{rank}.txt").write_text("\n".join(plan) + "\n")
    entries = [f"{len(requests)} {max_steps - 1} {EOS}"]
    for ordinal, folder in enumerate(requests):
        # The first prefix also supplies warmup and the optional independent trace.
        warmup = STEPS * (1 + int(trace)) if ordinal == 0 else 0
        anchor = _request(folder, state_sizes, max(max_steps, warmup), capacity)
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
    return start, delivered, gaps, finish - begin


def _metrics(tokens, elapsed, intervals):
    steps = len(intervals)
    mean_us = elapsed / 1000 / steps
    return dict(
        effective_steps=steps,
        accepted_tokens=tokens,
        host_inclusive_us=mean_us,
        median_receipt_us=statistics.median(intervals),
        observed_tps=tokens * 1e9 / elapsed,
        tps_if_five_hits=6e6 / mean_us,
    )


def summarize(output, requests, repeats, trace):
    ranks = [output / f"rank{r}" for r in range(RANKS)]
    starts = [None] * requests
    tokens = [0] * requests
    elapsed = [0] * requests
    intervals = [[] for _ in range(requests)]
    for i in range(repeats):
        paths = [p / f"repeat{i}" if i else p for p in ranks]
        results = []
        for ordinal in range(requests):
            start, ids, gaps, duration = _delivery(paths, ordinal)
            if starts[ordinal] not in (None, start):
                raise RuntimeError("restored request cursor changed across repeats")
            starts[ordinal] = start
            tokens[ordinal] += len(ids)
            intervals[ordinal].extend(gaps)
            elapsed[ordinal] += duration
            results.append(ids)
        (output / f"tokens{i}.json").write_text(json.dumps(results))
    data = _metrics(sum(tokens), sum(elapsed), [gap for seq in intervals for gap in seq])
    data["requests"] = [
        dict(request=i, start_position=starts[i], **_metrics(tokens[i], elapsed[i], intervals[i]))
        for i in range(requests)
    ]
    if trace:
        events = []
        for rank in ranks:
            rows = (rank / "checked/device.tsv").read_text().splitlines()
            events.append({tuple(map(int, line.split()[:2])): float(line.split()[2]) for line in rows})
        if not events[0] or any(t.keys() != events[0].keys() for t in events):
            raise ValueError("incomplete ACL event replay")
        critical = {k: max(t[k] for t in events) for k in events[0]}
        data["device_us_per_executed_step"] = statistics.mean(critical.values()) / STEPS
        for item in data["requests"]:
            times = [v for (i, _), v in critical.items() if i == item["request"]]
            item["device_us_per_executed_step"] = statistics.mean(times) / STEPS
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
    parser.add_argument("--temperature", type=float, help="override the temperature for all eight rows")
    parser.add_argument("--top-k", type=int, help="override the top-k cutoff (0 disables it)")
    parser.add_argument("--top-p", type=float, help="override the nucleus cutoff (1 disables it)")
    parser.add_argument("--seed", type=int, help="override the signed int32 request seed")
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
    weights = args.weights or args.inputs
    sampling, sampled = _sampling(output, args.inputs, weights, args)
    if sampled:
        build = build / "sampled"
        if not (build / "decode.bin").is_file():
            parser.error("the sampled image is missing, rebuild the resident program with tp8_q8.build")
    bind(build, output, args.checkpoint, weights, args.inputs, requests, args.max_steps, sampling, args.trace)
    if args.prepare_only:
        return
    launch(build, output, devices, args.repeats, args.trace)
    summarize(output, len(requests), args.repeats, args.trace)


if __name__ == "__main__":
    main()
