# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Validate one full measurement, export the suite's reports and render a short PR comment."""

from __future__ import annotations

import csv
from datetime import datetime
import io
import json
import math
from pathlib import Path
import re
import socket
import sys
from statistics import median
from zoneinfo import ZoneInfo

from host_report import add_swimlanes, collect

# The standalone scheduler runs from a pinned checkout, without a model environment.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.v41_dataset import dataset

SUITES = ("throughput", "lowlat")
BATCHES = (8, 16, 32, 64, 128, 256)
CONTEXTS = (16384, 131072)
BEIJING = ZoneInfo("Asia/Shanghai")
RANKS = {str(i) for i in range(8)}
HOST_LABELS = {"run_duration": "Host 端到端 ms/步", "result_interval": "Host 结果间隔 ms/步"}
MARKER = "<!-- pypto-lib-2198-{suite} -->"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    require(path.is_file() and not path.is_symlink(), f"Expected a regular file at {path}")
    return path.read_text(encoding="utf-8")


def one(folder, pattern):
    path, = folder.glob(pattern)
    return read(path)


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n"


def positive(x):
    return type(x) in (float, int) and math.isfinite(x) and x > 0


def clean(text, hosts=()):
    """Keep benchmark values while removing absolute paths, node names and queue diagnostics."""
    for host in (*hosts, socket.gethostname(), socket.getfqdn()):
        if host:
            text = text.replace(host, "[host]")
    text = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", text)
    text = re.sub(r"""/(?:data|home|tmp|var|opt|usr|root|mnt|dev|etc|proc|run|sys|workspace)/[^\s"'<>(),|`\]]*""",
                  "$LOCAL", text)
    forbidden = (
        r"/(?:data|home|tmp|var|opt|usr|root|mnt|dev|etc|proc|run|sys|workspace)/|"
        r"hypernode|novalocal|pyptouser|task_\d{8}|pid=|0x[\da-f]{9,}|"
        r"github_pat_|gh[opusr]_|private.key|authorization:|bearer |https?://[^/\s]+@|"
        r"""(?:password|passwd|token|api[_-]?key|secret)["']?\s*[:=]\s*["']?[^\s,}]+|"""
        r"""(?:^|[\s='"])/(?:srv|users|export|media|vol|work|storage|cache|local|scratch|private)/|"""
        r"\b(?:10|127|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}(?:\.\d{1,3})?\b|"
        r"Traceback \(most recent call last\)|\[ERROR\]|\[错误\]|\[taskqueue\]|"
        r"[\x00-\x08\x0b-\x0c\x0e-\x1f\x7f]"
    )
    require(not re.search(forbidden, text, re.I), "Unsafe or failed output in publication bundle")
    if len(Path.home().name) >= 4:
        require(Path.home().name not in text, "Local username in report")
    return text


def input_versions(suite):
    """Derive provenance for the site adapters from the checked-in release, without loading Torch."""
    require(suite in SUITES, "Unknown suite")
    records = dataset.snapshot_records()
    long = records["131072"]
    shared = dict(dataset_id=long["dataset_id"], checkpoint_identity=long["checkpoint_identity"],
                  serving=long["capture_pins"], serving_build=long["serving_build"])
    if suite == "throughput":
        return dict(**shared, snapshot_id=long["snapshot_id"], prompt_sha256=long["prompt_sha256"],
                    capture_manifest_sha256=long["manifest_sha256"],
                    capture_source_identity=long["model_source_identity"])
    return dict(**shared, snapshot_ids={k: r["snapshot_id"] for k, r in records.items()},
                prompt_sha256_by_context={k: r["prompt_sha256"] for k, r in records.items()})


def check_inputs(suite, versions):
    expected = input_versions(suite)
    require(all(versions.get(k) == v for k, v in expected.items()), "Wrong natural dataset or Serving capture")


def dataset_note(suite, versions):
    check_inputs(suite, versions)
    selection = "每卡对应一条书摘" if suite == "throughput" else "两种长度均使用第 0 题"
    return (f"自然语言输入基线 · 题库 `{versions['dataset_id'][:12]}` · {selection}。"
            "切换前的旧输入数据单独比较。")


def host_interval(row, entry, median_ms, batch):
    """Charge all ten return intervals including feedback, wait and Host submission."""
    stamps = row.get("host_result_monotonic_ns")
    require(row["host_timing"] == "result_interval" and row["host_buffer_slots"] == 2
            and row["enable_chip_swimlane"] == 0
            and isinstance(stamps, list) and len(stamps) == 13 and stamps == entry.get("host_result_monotonic_ns")
            and all(type(x) is int for x in stamps) and all(y > x for x, y in zip(stamps, stamps[1:])),
            f"Missing ordered result times for B{batch}")
    values = [(y - x) / 1e6 for x, y in zip(stamps[2:], stamps[3:])]
    require(abs(median(values) - median_ms) < .0001, f"Host median mismatch for B{batch}")
    elapsed = (stamps[-1] - stamps[2]) / 1e6 / len(values)
    if "host_step_mean_ms" in row:
        require(abs(row["host_step_mean_ms"] - elapsed) < .0001, f"Host interval mismatch for B{batch}")
    return elapsed


def _throughput(folder, versions, group="legacy"):
    report = folder / "report"
    raw = json.loads(one(report, "*.json"))
    require(raw["overall_status"] == "COMPLETED" and not raw.get("accuracy") and not raw["performance"]["skipped"],
            "Expected a completed performance-only report")
    entries = raw["performance"]["primary"]
    require([e["per_rank_batch"] for e in entries] == list(BATCHES), "Expected all six EP64 batches")
    md, table = one(report, "*.md"), one(report, "*.csv")
    require(raw["report_id"] in md and versions["snapshot_id"] in md, "Markdown from a different measurement")
    csv_rows = list(csv.DictReader(io.StringIO(table)))
    logs, rows, identities, hosts = {}, [], set(), {raw["environment"]["hostname"]}
    for batch, entry, exported in zip(BATCHES, entries, csv_rows, strict=True):
        row = json.loads(read(folder / "ep64" / f"gb{8 * batch}.json"))
        if group == "device":
            from scripts.v41_dspark_eval.replay import replay_gap

            plan = replay_gap("auto", batch)
            for item in (row, entry):
                require(item.get("device_gap") == item["run_options"].get("device_gap") == "auto"
                        and item.get("gap_burst_steps") == plan.burst_steps
                        and item.get("gap_pause_ms") == plan.pause_ms
                        and item.get("replay_mode") == plan.mode(True), f"B{batch} has the wrong device schedule")
        else:
            require(all(not r.get("device_gap") and not r.get("run_options", {}).get("device_gap")
                        for r in (row, entry)), "Daily throughput requires unpaced replay")
            if group == "host":
                require(row["replay_mode"] == entry["replay_mode"] == "ordered_two_inflight",
                        f"Host replay must keep ordered submission for B{batch}")
        dataset.check_capture(row, 131072)
        dataset.check_capture(entry, 131072)
        require(row["run_identity"] == entry["run_identity"] and row["strace"] == entry["strace"]
                and row.get("trace_sha256") == entry.get("trace_sha256") and row["devices"] == entry["devices"],
                "Measured case and report differ")
        expected = dict(status="measured", ep_mode=64, physical_ep=8, equivalent_ep=True, eplb=True,
                        per_rank_batch=batch, global_batch=8 * batch, routing_mode="balanced",
                        context_tokens=131072, batch_unit="per_card", engram_mode="device-full",
                        warmup=3, rounds=10, lm_head_tp=1, accept_control=True, measured_accept_rate=3.5,
                        verified_requests=8 * batch, decode_calls_per_step=1, measured_active_width=4,
                        per_rank_verify_rows=batch * 4, synthetic_weights=False, zero_engram=False,
                        timing_source="aicore_wall_us")
        require(all(row.get(k) == v for k, v in expected.items()) and row["run_options"]["synthetic_kv"] is False,
                f"Wrong EP64 workload B{batch}")
        require(all(exported[k] == str(row[k]) for k in
                    ("per_rank_batch", "global_batch", "snapshot_id", "status", "fastest_rank_median_ms"))
                and f"| {batch} | {batch * 8} |" in md, f"Stale CSV or Markdown for B{batch}")
        identities.add((row["snapshot_id"], row["input_identity"], row["environment_identity"]))
        env = row["environment"]
        hosts.add(env["hostname"])
        require(env.get("version_mode", "fixed") == versions.get("version_mode", "fixed"), "Mixed throughput modes")
        require(env["repos"]["suite"]["commit"] == versions["driver"], "Wrong measurement driver")
        for k in ("pypto_lib", "pypto", "simpler", "pto_isa", "pypto_serving", "ptoas"):
            pin = env["pins"][k]
            require(pin["actual"] == pin["requested"] == versions[k] and pin["status"] == "ok",
                    f"Different {k} revision")
        require(env["pins"]["simpler"]["native_commit"] == versions["simpler"], "Wrong native Simpler")
        trace = row["strace"]
        times, walls = trace["per_rank_raw_us"], trace["device_wall_per_rank_median_ms"]
        dispatches = trace["per_rank_dispatches_per_round"]
        require(set(times) == set(walls) == set(dispatches) == RANKS, "Missing EP64 rank")
        for rank, values in times.items():
            require(len(values) == 10 and all(map(positive, values)) and positive(walls[rank])
                    and dispatches[rank] == [1] * 10, "Invalid EP64 timing or dispatch count")
        core = min(median(values) for values in times.values()) / 1000
        device = min(walls.values())
        host = row.get("host_wall_median_ms")
        require(positive(host), f"Missing or invalid Host step time for B{batch}")
        timing = row.get("host_timing")
        require(timing in HOST_LABELS and timing == entry.get("host_timing"), f"Invalid Host timing for B{batch}")
        if group != "legacy":
            host = host_interval(row, entry, host, batch)
        tpot = device / row["measured_accept_rate"]
        rows.append((batch, batch * 8, core, device, host, timing, tpot, batch * 1000 / tpot))
        log = Path(env["terminal_log"])
        require(log.parent.resolve() == folder.resolve() and re.fullmatch(r"display-[\d_]+\.log", log.name),
                "Unexpected source of the terminal log")
        if log not in logs:
            text = read(log)
            require("Command finished" in text or "命令已结束" in text, "Incomplete measurement log")
            logs[log] = text
    require(len(identities) == 1, "Mixed EP64 snapshots or builds")
    require(identities.pop()[0] == versions["snapshot_id"], "Unexpected KV snapshot")
    display = "\n".join(logs.values())
    return rows, raw, md, table, display, hosts


def _lowlat(folder, versions):
    records = json.loads(read(folder / "results.json"))
    require([r["prompt_tokens"] for r in records] == list(CONTEXTS), "Expected 16K and 128K")
    rows = []
    layout = "nz" if versions.get("version_mode") == "latest" else "native"
    require(versions.get("routed_layout", layout) == layout, "Incorrect lowlat deployment layout")
    fixed_accept = None
    for row in records:
        require(row.get("routed_layout", "native") == layout, "Wrong lowlat routed layout")
        dataset.check_capture(row, row["prompt_tokens"], producer=True)
        accept = row.get("fixed_accept")
        require(type(accept) is int and accept in (5, 6), "Wrong lowlat fixed acceptance")
        if fixed_accept is None:
            fixed_accept = accept
        require(accept == fixed_accept, "Mixed lowlat fixed acceptance")
        expected = dict(tp=8, batch=1, mode="real", draft_tokens=7, verify_width=8, fixed_accept=accept,
                        stage="perf", runtime="host_build_graph", engram_storage="device", warmup=10,
                        rounds=100, rank=0, request=0, temperature=0, top_p=1, seed=0,
                        model_revision=versions["pypto_lib"], simpler_commit=versions["simpler"],
                        build_id=versions["build_id"], checkpoint_identity=versions["checkpoint_identity"])
        measured_tokens = 100 * accept
        total_tokens = 1 + 109 * accept
        require(all(row.get(k) == v for k, v in expected.items()) and row["accepted_counts"] == [1] + [accept] * 109
                and row["final_anchor"] - row["anchor"] == total_tokens
                and row["snapshot_id"] == versions["snapshot_ids"][str(row["prompt_tokens"])],
                "Wrong lowlat input, runtime, or acceptance schedule")
        require(row.get("version_mode", "fixed") == versions.get("version_mode", "fixed"), "Mixed lowlat modes")
        if row.get("version_mode") == "latest":
            require(all(row["pins"][k] == versions[k] for k in
                        ("pypto_lib", "pypto", "simpler", "pto_isa", "ptoas")), "Wrong lowlat build")
        medians = []
        for clock in ("aicore_wall_us", "device_wall_us"):
            data = row["samples"][clock]
            require(len(data) == 100 and all(len(step) == 8 and all(map(positive, step)) for step in data),
                    "Incomplete lowlat timings")
            fastest = min(map(median, zip(*data, strict=True))) / 1000
            tpot = math.fsum(max(step) / 1000 for step in data) / measured_tokens
            summary = row["summary"][clock]
            require(math.isclose(fastest, summary["fastest_rank_median_ms"]) and math.isclose(tpot, summary["tpot_ms"])
                    and row["summary"]["accepted_tokens"] == measured_tokens, "Incorrect lowlat summary")
            medians.append(fastest)
        rows.append((f"{row['prompt_tokens'] // 1024}K", *medians, tpot, 1000 / tpot))
        row.pop("step_digests", None)
        row.pop("replay_digests", None)
    transcript = folder / "display-lowlat.log"
    display = read(transcript if transcript.is_file() else folder.with_name(folder.name + ".log"))
    start = re.search(r"^(?:Lowlat Simpler [a-f0-9]{40}|TP8 · real · A5)", display, re.M)
    end = re.search(r"^Report · .*?$", display, re.M)
    require(start and end and start.start() < end.start(), "Incomplete lowlat display")
    screen = display if transcript.is_file() else display[start.start():end.end()] + "\n"
    return rows, records, read(folder / "report.md"), read(folder / "report.csv"), screen, ()


def bundle(suite, folder, versions, *, env, group="legacy"):
    check_inputs(suite, versions)
    if suite == "throughput":
        rows, raw, md, csv_text, screen, hosts = _throughput(folder, versions, group)
    else:
        rows, raw, md, csv_text, screen, hosts = _lowlat(folder, versions)
    require(len(list(csv.DictReader(io.StringIO(csv_text)))) == (6 if suite == "throughput" else 4),
            "Wrong number of report CSV rows")
    md = md.rstrip() + "\n\n" + dataset_note(suite, versions) + "\n"
    files = {"report.md": md, "report.csv": csv_text, "display.log": screen, "versions.json": encode(versions)}
    samples = []
    if suite == "throughput":
        data = read(folder / "verified-traces.csv")
        samples = list(csv.DictReader(io.StringIO(data)))
        require(len(samples) == 480 and all(len(item) == 7 and all(positive(float(item[k])) for k in
                ("device_wall_us", "aicore_wall_us")) for item in samples), "Missing checked EP64 samples")
        require({(int(r["per_card"]), int(r["rank"]), int(r["step"])) for r in samples} ==
                {(b, i, n) for b in BATCHES for i in range(8) for n in range(1, 11)}, "Mixed trace ranks")
        fields = {"per_card", "global_batch", "step", "rank", "device", "aicore_wall_us", "device_wall_us"}
        for item in samples:
            require(set(item) == fields and int(item["device"]) >= 0 and int(item["global_batch"]) ==
                    8 * int(item["per_card"]), "Unexpected trace CSV columns")
        for b, _, core, wall, *_ in rows:
            for column, expected in (("aicore_wall_us", core), ("device_wall_us", wall)):
                fastest = min(median(float(r[column]) for r in samples if int(r["per_card"]) == b
                                     and r["rank"] == rank) for rank in RANKS) / 1000
                require(abs(fastest - expected) < 0.0001, f"B{b} trace and report medians differ")
        files["samples.csv"] = clean(data)
    timelines = collect(suite, folder, raw, env, samples)
    metrics = add_swimlanes(files, suite, raw, timelines)
    files["raw.json"] = encode(raw)
    files = {name: clean(value, hosts) for name, value in files.items()}
    json.loads(files["raw.json"])
    from original_trace import originals

    files.update(originals(suite, folder, files))
    return [(*row, *extra) for row, extra in zip(rows, metrics, strict=True)], files


def link(name, repo, revision):
    require(re.fullmatch("[a-f0-9]{40}", revision), f"Missing Git revision for {name}")
    return f"[{name} `{revision[:8]}`](https://github.com/{repo}/commit/{revision})"


def comment_swimlanes(suite, cases, base):
    """Link each measured case to its Host trace in the same report revision."""
    lines = ["<details>", "<summary>Host 泳道图 · 展开查看所有场景</summary>", ""]
    for case in cases:
        key = f"B{case}" if suite == "throughput" else case
        stem = f"{base}/host-{key.lower()}"
        lines += [f"**{key}** · [大图]({stem}.svg) · [Perfetto JSON]({stem}.json?raw=1)",
                  "", f"![{key} Host 泳道图]({stem}.svg?raw=1)", ""]
    lines.append("</details>")
    return "\n".join(lines)


def comment(suite, rows, versions, base, measured):
    check_inputs(suite, versions)
    require(all(re.fullmatch(r"[0-9]+(?:\.[0-9]+)+", versions[k]) for k in ("cann", "ptoas")),
            "Invalid CANN or PTOAS version")
    high = suite == "throughput"
    when = datetime.fromtimestamp(measured, BEIJING).strftime("%Y-%m-%d %H:%M")
    name = "高吞吐 · 128K · 等效 EP64" if high else "低延迟 · TP8 · Batch 1"
    lines = [MARKER.format(suite=suite), f"### [{name} · {when} 北京时间 · 8 × A5]({base}/report.md)", ""]
    if high:
        timings = {row[5] for row in rows}
        require(len(timings) == 1, "Mixed Host timing across throughput batches")
        label = HOST_LABELS[timings.pop()]
        lines += [f"| B/卡 | GB | AICore ms | Device ms | {label} | 步间隔 ms | ms/token | tok/s/卡 |",
                  "|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for batch, gb, core, device, host, _, tpot, card, gap, _, _ in rows:
            lines.append(f"| {batch} | {gb} | {core:.4f} | {device:.4f} | {host:.4f} | {gap:.4f} | {tpot:.4f} | {card:,.2f} |")
    else:
        lines += ["| 上下文 | AICore ms | Device ms | 步间隔 ms | 整组 TPOT ms | 单请求 tok/s |", "|---:|---:|---:|---:|---:|---:|"]
        for context, core, device, tpot, rate, gap, _, _ in rows:
            lines.append(f"| {context} | {core:.3f} | {device:.3f} | {gap:.3f} | {tpot:.3f} | {rate:,.2f} |")
    lines += ["", comment_swimlanes(suite, (row[0] for row in rows), base), "", components(suite, versions)]
    return clean("\n".join(lines))


def components(suite, versions):
    high = suite == "throughput"
    require(all(re.fullmatch(r"[0-9]+(?:\.[0-9]+)+", versions[k]) for k in ("cann", "ptoas")),
            "Invalid CANN or PTOAS version")
    latest = versions.get("version_mode") == "latest"
    repo = "hw-native-sys/pypto-lib" if high or latest else "lwDavid/pypto-lib"
    parts = [link("pypto-lib", repo, versions["pypto_lib"]),
             link("PyPTO", "hw-native-sys/pypto", versions["pypto"]),
             link("Simpler", "hw-native-sys/simpler", versions["simpler"]),
             link("PTO ISA", "hw-native-sys/pto-isa", versions["pto_isa"])]
    if high or latest:
        parts.append(link("回放脚本", "lwDavid/pypto-lib", versions["driver"]))
    serving = versions["serving"]
    parts.append(link("Serving", "hw-native-sys/pypto-serving", serving["pypto_serving"]))
    parts.append(link("KV 模型", "hw-native-sys/pypto-lib", serving["pypto_lib"]))
    parts.extend([f"CANN {versions['cann']}", f"PTOAS {versions['ptoas']}"])
    return " · ".join(parts)
