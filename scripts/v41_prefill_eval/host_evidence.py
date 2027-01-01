# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Verify unmodified Simpler HostTrace exports against the original per-process timing records."""

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory


def require(ok, message):
    if not ok:
        raise ValueError(message)


def spans(files):
    """Index recorded AI Core and device clocks by process and invocation, never by file order."""
    clocks = {}
    for log in files:
        for line in log.read_text(errors="replace").splitlines():
            _, marker, raw = line.partition("[STRACE] ")
            if not marker:
                continue
            row = dict(v.split("=", 1) for v in raw.split() if "=" in v)
            name = row.get("name", "")
            if name not in ("chip.run.runner_run.aicore_wall", "chip.run.runner_run.device_wall"):
                continue
            key = int(row["pid"]), int(row["inv"])
            series = clocks.setdefault(key, {})
            field = "aicore" if name.endswith(".aicore_wall") else "dev"
            hz = int(row[field + "_cnt_hz"])
            start, end = (int(row[field + "_" + k + "_cycle"]) for k in ("start", "end"))
            ns = int(row["dur"])
            require(field not in series and hz > 0 and 0 <= start < end and ns > 0
                    and abs(ns - (end - start) * 1e9 / hz) <= max(1, 1e9 / hz), "Invalid chip clock")
            series[field] = ns
            if field == "dev":
                series.update(device=int(row["dev_id"]), start=start, end=end, hz=hz)
    return clocks


def verify_trace(trace, devices, count, clocks):
    metadata = trace["metadata"]
    flows = metadata["host_flows"]
    require(metadata["runtime"] == "host_build_graph" and trace["traceEvents"]
            and flows["edges"] and not flows["omitted_edges"], "Incomplete native HostTrace")
    chips = metadata["chip_execution"]["devices"]
    by_id = {chip["device_id"]: chip for chip in chips}
    require(len(chips) == len(set(devices)) == len(devices) == 8 and set(by_id) == set(devices),
            "Wrong device set in Prefill HostTrace")
    require(len(clocks) == 8 * count, "Unexpected number of Prefill chip calls")
    expected = None
    pids = set()
    samples = []
    for rank, device in enumerate(devices):
        entries = by_id[device]["instances"]
        runs = [r["run_id"] for r in entries]
        if expected is None:
            expected = runs
        require(len(entries) == count and runs == sorted(set(runs)) == expected, "Misaligned Prefill steps")
        pids.add(entries[0]["os_pid"])
        for i, item in enumerate(entries):
            key = item["os_pid"], item["host_invocation"]
            clock = clocks.pop(key, {})
            require(key[0] == entries[0]["os_pid"] and "aicore" in clock
                    and (device, item["device_id"], item["start_cycle"], item["end_cycle"],
                         item["counter_frequency_hz"], item["device_wall_ns"])
                    == (clock["device"], clock["device"], clock["start"], clock["end"], clock["hz"], clock["dev"]),
                    "HostTrace disagrees with recorded Prefill clocks")
            if i or count == 1:
                samples.append(dict(rank=rank, step=i or 1, aicore_ms=clock["aicore"] / 1e6,
                                    device_ms=clock["dev"] / 1e6))
    require(not clocks and len(pids) == 8, "Incomplete HostTrace rank coverage")
    return samples


def capture(directory, output, *, accuracy=False):
    """Export offline after the job has released all devices."""
    files = sorted((directory / "host").glob("host.*.log"))
    require(files and all(p.is_file() and not p.is_symlink() for p in files), "Missing Simpler process logs")
    count = 1 if accuracy else 6
    log = (directory / "task.log").read_text(errors="replace")
    require((directory / "task-status").read_text().strip() == "completed (exit=0)"
            and log.count("[INPUT] restored all active cache slots") == count
            and "[FWD] Aligned output sanity checks passed." in log
            and "WARNING: host-log flush" not in log and "l3_swimlane_pass=" not in log,
            "Missing replay checks or diagnostic device capture")
    devices = [int(v) for v in (directory / "allocated-devices").read_text().strip().split(",")]
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "HostTrace.json"
        command = [sys.executable, "-B", "-m", "simpler_setup.tools.host_trace", directory / "host",
                   "--runtime", "host_build_graph", "-o", path]
        result = subprocess.run(command, check=True, text=True, stderr=subprocess.PIPE, timeout=300)
        require(not re.search(r"dropped [1-9]\d* host-log|records are incomplete", result.stderr),
                "Incomplete Simpler process logs")
        payload = path.read_bytes()
        samples = verify_trace(json.loads(payload), devices, count, spans(files))
        path.replace(output)
    return dict(sha256=hashlib.sha256(payload).hexdigest(), devices=devices, samples=samples)


# Only export known Simpler labels and numeric diagnostics. In particular, do
# not copy arbitrary log attributes, nested dependencies, clocks or OS IDs.
LABELS = {
    'L3 Build', 'Submit', 'Dispatch', 'Publish Frame', 'Native Prepare',
    'Publish Image', 'Stage Inputs', 'Prepare Execution', 'Activate', 'Chip Execution',
    'node.scheduler_loop', 'node.complete', 'chip.run.claim_release', 'chip.run.validate',
    'chip.run.bind.compatibility', 'chip.run.bind.calendar.plan', 'chip.run.bind.calendar.assemble',
    'chip.run.bind.calendar.outer_seed', 'chip.run.bind.calendar.graph_seed',
    'chip.spmd_read', 'chip.run.bind.calendar.layout',
}
SOURCES = LABELS | {
    'node.graph_build', 'node.submit', 'node.dispatch', 'node.frame_submit', 'chip.run.bind',
    'chip.run.publish_image', 'chip.run.stage_inputs', 'chip.run.prepare_execution',
    'node.activate', 'chip.run.runner_run.device_wall',
}
FLOWS = {'call context', 'thread order', 'submit to dispatch', 'prepare to publish', 'launch to chip'}
NUMERIC = set('run_id depth worker_id dispatch_id slot_id generation group_size group_index task_slot '
              'host_invocation outcome device_wall_ns previous_device_gap_ns placement_uncertainty_ns '
              'counter_frequency_hz dispatched drained drain_ns spins'.split())


def _number(v):
    require(type(v) in (int, float) and math.isfinite(v), 'Invalid trace number')
    return v


def _block_id(v):
    require(isinstance(v, str) and re.fullmatch(r'host_block_[0-9]+', v), 'Invalid block ID')
    return v


def public_trace(trace, devices):
    """Keep original spans, nesting, track membership, flow endpoints and relative timing."""
    require(trace.get('displayTimeUnit') == 'ns', 'Unknown trace units')
    lanes = trace['metadata']['chip_execution']['devices']
    chips = {d['device_id']: d for d in lanes}
    require(len(devices) == len(chips) == len(lanes) == 8 and set(chips) == set(devices)
            and all(d['instances'] for d in lanes), 'Unexpected HostTrace device layout')
    ranks = {chips[device]['instances'][0]['os_pid']: i for i, device in enumerate(devices)}
    pids = {p: r + 2 for p, r in ranks.items()}
    parents = {e['pid'] for e in trace['traceEvents']} - set(pids)
    require(len(ranks) == 8 and len(parents) == 1, 'Unexpected worker layout')
    pids[parents.pop()] = 1
    tids = {}
    result = []
    ends = defaultdict(dict)
    blocks = set()
    for e in trace['traceEvents']:
        pid, ph, name, a = e['pid'], e['ph'], e['name'], e['args']
        row = dict(ph=ph, pid=pids[pid], name=name)
        if 'tid' in e:
            # Preserve main-thread identity and assign distinct IDs to other tracks.
            key = (pid, e['tid'])
            row['tid'] = tids.setdefault(key, pids[pid] if pid == e['tid'] else 100 + len(tids))
        if ph == 'M':
            if name in ('thread_sort_index', 'process_sort_index'):
                row['args'] = dict(sort_index=_number(a['sort_index']))
            else:
                require(name in ('thread_name', 'process_name'), 'Unknown track metadata')
                label = a['name'].split(' / ')[0]
                require(label in {'L3 Worker', 'L3 Facade', 'L3 Scheduler', 'L2 Chip Worker',
                                  'L2 Orch Main', 'Chip Execution'}, 'Unknown track name')
                if label in ('L2 Chip Worker', 'Chip Execution'):
                    label += f' / Rank {ranks[pid]}'
                row['args'] = dict(name=label)
        elif ph == 'X':
            source = a['source_event_name']
            require(re.sub(r'^run[0-9]+ ', '', name) in LABELS and source in SOURCES,
                    'Unknown HostTrace event')
            require(e['cat'] in ('host_operation', 'host_device_execution')
                    and e['cname'] in ('good', 'generic_work', 'rail_response', 'cq_build_running'),
                    'Unexpected trace style')
            require(e['id'] not in blocks, 'Duplicate event')
            blocks.add(e['id'])
            args = {k: _number(a[k]) for k in sorted(NUMERIC.intersection(a)) if a[k] is not None}
            args['source_event_name'] = source
            if pid in ranks:
                args['rank'] = ranks[pid]
            row.update(id=_block_id(e['id']), cat=e['cat'], cname=e['cname'],
                       ts=_number(e['ts']), dur=_number(e['dur']), args=args)
        else:
            require(ph in ('s', 'f') and name in FLOWS and e['cat'] == 'host_flow',
                    'Unknown flow')
            row.update(id=_number(e['id']), ts=_number(e['ts']), cat='host_flow',
                       bind_id=_block_id(e['bind_id']))
            if ph == 'f':
                row['bp'] = 'e'
            pair = ends[row['id']]
            require(ph not in pair, 'Duplicate flow endpoint')
            pair[ph] = row['bind_id']
        result.append(row)
    require(all(len(pair) == 2 and set(pair.values()) <= blocks for pair in ends.values()),
            'Unpaired flow in HostTrace')
    require(sum(e.get('cat') == 'host_device_execution' for e in result) ==
            sum(len(lane['instances']) for lane in lanes), 'Incomplete HostTrace chip execution')
    return json.dumps(dict(traceEvents=result, displayTimeUnit="ns"), separators=(",", ":"), allow_nan=False) + "\n"
