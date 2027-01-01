# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Publish Simpler's original HostTrace tracks and flows using only safe fields."""

import csv
import io
import json
import math
import re
from collections import defaultdict

from host_report import _perfetto
from swimlane import render_svg
from trace_data import _check as require, extract

CASES = {'throughput': ('B8', 'B16', 'B32', 'B64', 'B128', 'B256'), 'lowlat': ('16K', '128K')}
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


def _public_events(trace, devices):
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
    return result, ends


def _measured(events, ends, runs):
    """Select existing blocks and both ends of each internal flow. Keep original timestamps."""
    spans = [e for e in events if e['ph'] == 'X' and e['args'].get('run_id') in runs]
    start = min(e['ts'] for e in spans)
    end = max(e['ts'] + e['dur'] for e in spans)
    selected = {e['id'] for e in spans}
    selected.update(e['id'] for e in events if e['ph'] == 'X' and 'run_id' not in e['args']
                    and e['ts'] <= end and e['ts'] + e['dur'] >= start)
    flows = {fid for fid, edge in ends.items() if all(block in selected for block in edge.values())}
    return [e for e in events if e['ph'] == 'M' or
            e['id'] in (selected if e['ph'] == 'X' else flows)]


def _encode(events):
    from reports import clean

    text = json.dumps(dict(traceEvents=events, displayTimeUnit='ns'),
                      separators=(',', ':'), allow_nan=False) + '\n'
    require(clean(text) == text, 'Unexpected private trace field')
    return text


def original_accuracy(trace, devices):
    """Return the full sanitized EP8 accuracy capture, including non-timed steps."""
    events, _ = _public_events(trace, devices)
    return _encode(events)


def originals(suite, folder, files):
    """Require agreement with the published five-track JSON and every device wall sample."""
    from reports import read

    require(suite in CASES, 'Unknown trace suite')
    raw = json.loads(files['raw.json'])
    groups = {}
    if suite == 'throughput':
        walls = {(int(r['per_card']), int(r['step']), int(r['rank'])): float(r['device_wall_us'])
                 for r in csv.DictReader(io.StringIO(files['samples.csv']))}
        for entry in raw['performance']['primary']:
            b = entry['per_rank_batch']
            samples = [[walls[b, step, rank] for rank in range(8)] for step in range(1, entry['rounds'] + 1)]
            groups[f'B{b}'] = (entry['devices'], [(f'B{b}', entry['warmup'], samples)])
    else:
        groups['TP8'] = (raw[0]['devices'],
                         [(f"{r['prompt_tokens']//1024}K", r['warmup'], r['samples']['device_wall_us'])
                          for r in raw])
    require(tuple(case for _, cases in groups.values() for case, _, _ in cases) == CASES[suite],
            'Unexpected trace cases')
    output = {}
    for capture, (devices, cases) in groups.items():
        name = f'HostTrace-{capture}.json'
        trace = json.loads(read(folder / 'host-traces' / name))
        projected = extract(trace, devices, cases)
        events, edges = _public_events(trace, devices)
        output[name] = _encode(events)
        ids = [i['run_id'] for i in trace['metadata']['chip_execution']['devices'][0]['instances']]
        offset = 0
        for case, warmup, samples in cases:
            data = projected[case]
            stem = f'host-{case.lower()}'
            svg = render_svg(case, data['steps'], data['gap_ms'], data['uncertainty_us'])
            require(_perfetto(data) == files[stem + '.json'] and svg == files[stem + '.svg'],
                    f'Source and published swimlane differ for {case}')
            first = offset + warmup
            offset = first + len(samples)
            window = _measured(events, edges, set(ids[first:offset]))
            require(sum(e.get('cat') == 'host_device_execution' for e in window) == 8 * len(samples),
                    'Incomplete measured window')
            output[f'HostTrace-{case}-measured.json'] = _encode(window)
    return output
