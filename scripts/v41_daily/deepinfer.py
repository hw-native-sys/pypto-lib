# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Read and verify the two frozen DeepInfer references without model or site dependencies."""

import csv
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import median

COMMIT = "68f0edbe7f273b2465303b014a5b763b0d3643df"
_ROOT = Path(__file__).resolve().with_name("baselines")
_BATCHES = (8, 16, 32, 64, 128, 256)
_DIGESTS = {
    "deepinfer.md": "a8937afcc49eb84eb5d8bfaa7ea3ac051ff3cf6eb3133dc0c7f6292f77468c10",
    "deepinfer.json": "3fa2f2ad6340eeff9242d853c5e5e3224d27e9dc16ee1b200d768f18dd902f7d",
    "deepinfer.csv": "abf99b9be1676861ee0a991cf9418f124e01d4d37302b9a70d4d9f929caf016e",
    "deepinfer-host.csv": "c822b6c34268229a7ecb2e6c7674d63f4dff4815780c2a8f36ac365726568dc2",
    "deepinfer-device.csv": "42bd05044353b0027b1701b0c0b4fe236c433b3d29a8bdc8d17617c4bfa696dd",
}


def _require(condition, reason):
    if not condition:
        raise ValueError(f"DeepInfer baseline: {reason}")


def files() -> dict[str, str]:
    """Return only the pinned, flat set of public report files."""
    result = {}
    for name, digest in _DIGESTS.items():
        path = _ROOT / name
        _require(path.is_file() and not path.is_symlink(), f"missing regular file {name}")
        content = path.read_bytes()
        _require(hashlib.sha256(content).hexdigest() == digest, f"changed file {name}")
        result[name] = content.decode("utf-8")
    return result


def _samples(text, host, *, serial=False):
    """Require complete ordered groups, including the last warmup return for Host."""
    records = iter(csv.DictReader(io.StringIO(text)))
    unit = "ns" if host else "ms"
    prefix = "serial_" if serial else ""
    for batch in _BATCHES:
        for group in range(1, 4 if host or batch > 64 else 10):
            rows = []
            prior_submit = []
            for step in range(-2 if host else 1, 11):
                row = next(records, None)
                _require(row and (int(row["batch"]), int(row["group"]), int(row["step"])) == (batch, group, step),
                         f"missing or reordered B{batch} group {group} step {step}")
                values = [(int if host else float)(row[f"{prefix}r{r}_{unit}"]) for r in range(8)]
                _require(all(math.isfinite(x) and x > 0 for x in values), "invalid rank sample")
                if host:
                    stamps = [row.get(f"{prefix}r{rank}_forward_ns") for rank in range(8)]
                    _require(all(t and t.isdigit() for t in stamps), "missing forward timestamps")
                    submitted = [int(t) for t in stamps]
                    _require(all(0 < start < end for start, end in zip(submitted, values, strict=True)),
                             "missing forward submission")
                    if rows and serial:
                        _require(all(a < b for a, b in zip(rows[-1], submitted, strict=True)),
                                 "serial control overlaps")
                    elif rows:
                        _require(all(a < b < c for a, b, c in zip(prior_submit, submitted, rows[-1], strict=True)),
                                 "missing ZOS overlap")
                        if len(rows) >= 2:
                            _require(all(a < b for a, b in zip(rows[-2], submitted, strict=True)),
                                     "too many pending ZOS steps")
                    prior_submit = submitted
                    _require(int(row["warmup"]) == (step <= 0), "incorrect warmup marker")
                    if not serial:
                        _require(int(row["last_ready_ns"]) == max(values)
                                 and int(row["last_rank"]) == values.index(max(values))
                                 and int(row["rank_spread_ns"]) == max(values) - min(values),
                                 "incorrect return metadata")
                    _require(not rows or all(x > prev for x, prev in zip(values, rows[-1], strict=True)),
                             "non-increasing return timestamp")
                rows.append(values)
            yield batch, group, rows
    _require(next(records, None) is None, "unexpected extra samples")


def load(versions) -> dict[int, dict[str, float]]:
    """Recompute the exact comparison values and reject incompatible throughput inputs."""
    data = files()
    meta = json.loads(data["deepinfer.json"])
    _require(meta["components"]["DeepInfer"] == COMMIT, "wrong revision")
    host = meta["host"]
    _require(host["scheduler"] == "DeepInfer COMPLETION" and host["native_dispatches_per_rank"] == 13
             and host["steps_with_early_submission"] == 12 and host["forced_counts_by"] == "sequence_id",
             "wrong Host scheduling mode")
    _require(host["zero_overhead_scheduling"] is True and host["final_flush"] is True
             and host["groups"] == 3 and host["warmup_returns"] == 3 and host["measured_returns"] == 10
             and host["timing"] == "latest_rank_result_interval", "incompatible Host protocol")
    for field, value in meta["inputs"].items():
        _require(versions.get(field) == value, f"incompatible {field}")

    hosts = {b: [] for b in _BATCHES}
    devices = {b: [] for b in _BATCHES}
    controls = {b: [] for b in _BATCHES}
    for b, _, rows in _samples(data["deepinfer-host.csv"], host=True, serial=True):
        controls[b].append((max(rows[-1]) - max(rows[2])) / 10_000_000)
    _require({str(b): median(means) for b, means in controls.items()} == host["serial_control_ms"],
             "serial control summary mismatch")
    for b, group, rows in _samples(data["deepinfer-host.csv"], host=True):
        # Take the latest rank separately at every step. The last rank can change.
        returns = [max(row) for row in rows[2:]]
        intervals = [end - start for start, end in zip(returns[:-1], returns[1:], strict=True)]
        hosts[b].append(((returns[-1] - returns[0]) / 10_000_000, group, median(intervals) / 1_000_000))
    for b, group, rows in _samples(data["deepinfer-device.csv"], host=False):
        devices[b].append((min(map(median, zip(*rows, strict=True))), group))

    result = {}
    summary = csv.DictReader(io.StringIO(data["deepinfer.csv"]))
    for batch, row in zip(_BATCHES, summary, strict=True):
        host, host_group, _ = sorted(hosts[batch])[1]
        device, device_group = min(devices[batch])
        _require(int(row["batch"]) == batch and int(row["host_group"]) == host_group
                 and int(row["device_group"]) == device_group and float(row["host_ms"]) == host
                 and float(row["host_interval_p50_ms"]) == median(x[2] for x in hosts[batch])
                 and float(row["device_ms"]) == device, f"summary mismatch for B{batch}")
        result[batch] = {"host_ms": host, "device_ms": device}
    return result
