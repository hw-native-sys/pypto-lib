# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Rebuild TP decode reports from saved samples without loading the device runtime."""

import csv
import json
import math
import re
from pathlib import Path
from statistics import stdev

from scripts.v41_dataset import dataset
from scripts.v41_lowlat_eval.metrics import summarize
from scripts.v41_lowlat_eval.scenario import RESULT, SUPPORTED_CONTEXTS, check_counts, check_scenario


_FIELDS = (
    "format", "mode", "stage", "tp", "devices", "prompt_tokens", "anchor", "final_anchor",
    "warmup", "rounds", "seed", "temperature", "top_p", "model_revision", "build_id",
    "snapshot_id", "rank", "request", "trace",
)
_CLOCKS = {"aicore_wall_us": "AICore wall", "device_wall_us": "Device wall"}


def _check_accuracy(record: dict) -> None:
    accuracy = record["accuracy"]
    if record["format"] == RESULT:
        if accuracy is not None:
            raise ValueError("Forced acceptance is performance only")
        return
    if accuracy is None:
        if record["stage"] == "accuracy" or (record["stage"] == "run" and record["mode"] == "real"):
            raise ValueError("Missing reference comparison")
        return
    if record["mode"] != "real" or record["stage"] == "perf":
        raise ValueError("Only real accuracy and run cases may include a reference comparison")
    if record["temperature"] != 0:
        raise ValueError("Reference agreement requires greedy decode")
    if not isinstance(accuracy, dict) or type(accuracy.get("passed")) is not bool:
        raise ValueError("Invalid accuracy result")
    matched, required = accuracy.get("matched"), accuracy.get("required")
    mismatch = accuracy.get("first_mismatch")
    if (type(matched) is not int or type(required) is not int or required < 1
            or not 0 <= matched <= min(required, sum(record["accepted_counts"]))
            or (mismatch is not None and (type(mismatch) is not int or mismatch != matched or mismatch >= required))
            or (not accuracy["passed"] and mismatch is None and matched != sum(record["accepted_counts"]))
            or (accuracy["passed"] and (matched != required or mismatch is not None))):
        raise ValueError("Inconsistent token comparison")


def _rows(record: dict, number: int) -> list[dict]:
    if not isinstance(record, dict) or record.get("format") not in ("v41_lowlat_v1", RESULT):
        raise ValueError("Expected a lowlat result")
    missing = set((*_FIELDS, "accuracy", "accepted_counts", "samples")) - record.keys()
    if missing:
        raise ValueError(f"Missing result fields {sorted(missing)}")
    if record["mode"] not in ("real", "smoke") or record["stage"] not in ("run", "perf", "accuracy"):
        raise ValueError("Unknown lowlat mode or stage")
    for name in ("tp", "prompt_tokens", "anchor", "final_anchor", "warmup", "rounds", "seed"):
        if type(record[name]) is not int:
            raise ValueError(f"Invalid integer field {name}")
    tp, devices = record["tp"], record["devices"]
    if (tp not in (2, 4, 8) or not isinstance(devices, (list, tuple)) or len(devices) != tp
            or any(type(device) is not int or device < 0 for device in devices) or len(set(devices)) != tp):
        raise ValueError("Each TP rank requires a distinct device")
    if record["mode"] == "real":
        if (tp != 8 or not record["snapshot_id"] or type(record["rank"]) is not int or not 0 <= record["rank"] < 8
                or type(record["request"]) is not int or record["request"] < 0):
            raise ValueError("Expected the original serving snapshot, source rank and request")
    for name in ("temperature", "top_p"):
        value = record[name]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid {name}")
    if record["format"] == RESULT:
        check_scenario(record)
        if record.get("routed_layout", "native") not in ("native", "nz"):
            raise ValueError("Unknown routed layout")
        if record["prompt_tokens"] not in SUPPORTED_CONTEXTS or record["stage"] not in ("perf", "run"):
            raise ValueError("Expected a 16K, 128K or 256K performance case")
        check_counts(record["accepted_counts"], record["warmup"], record["rounds"], accept=record["fixed_accept"])
    warmup, rounds = record["warmup"], record["rounds"]
    counts, samples = record["accepted_counts"], record["samples"]
    if (warmup < 0 or rounds < 1 or not isinstance(counts, list) or len(counts) != warmup + rounds
            or any(type(n) is not int or not 1 <= n <= 6 for n in counts)):
        raise ValueError("Expected one acceptance count in [1, 6] per warmup and measured step")
    if not 0 < record["prompt_tokens"] <= record["anchor"] or record["anchor"] + sum(counts) != record["final_anchor"]:
        raise ValueError("Anchor advancement disagrees with accepted tokens")
    if not isinstance(samples, dict):
        raise ValueError("Missing timing samples")
    for metric in _CLOCKS:
        grid = samples.get(metric)
        if not isinstance(grid, list) or any(not isinstance(row, list) or len(row) != tp for row in grid):
            raise ValueError(f"Expected {tp} rank timings per step for {metric}")
    summary = summarize(samples, counts[warmup:])
    _check_accuracy(record)
    comparison = record["accuracy"] or {}
    replay_passed = None
    if "replay_digests" in record:
        for key in ("step_digests", "replay_digests"):
            digests = record.get(key)
            if not isinstance(digests, list) or len(digests) != len(counts) or not all(
                isinstance(d, str) and re.fullmatch("[0-9a-f]{64}", d) for d in digests
            ):
                raise ValueError("Expected one SHA-256 per decode step")
        replay_passed = record["step_digests"] == record["replay_digests"]
    common = {
        "routed_layout": record.get("routed_layout", "native"),
        "dataset_id": record.get("dataset_id"), "prompt_sha256": record.get("prompt_sha256"),
        "case": number, "engram_storage": record.get("engram_storage", "unknown"), **{name: record[name] for name in _FIELDS}, "devices": json.dumps(devices),
        "version_mode": record.get("version_mode"),
        "pypto_commit": record.get("pins", {}).get("pypto"),
        "simpler_commit": record.get("simpler_commit"),
        "draft_tokens": record.get("draft_tokens", 5), "fixed_accept": record.get("fixed_accept"),
        "verify_width": record.get("verify_width", 6), "batch": record.get("batch", 1),
        "measured_anchor": record["anchor"] + sum(counts[:warmup]),
        "accepted_tokens": summary["accepted_tokens"], "mean_accepted": summary["mean_accepted"],
        "replay_passed": replay_passed,
        "accuracy_passed": comparison.get("passed"), "matched": comparison.get("matched"),
        "required": comparison.get("required"), "first_mismatch": comparison.get("first_mismatch"),
    }
    rows = []
    for metric, label in _CLOCKS.items():
        times = [max(step) / 1000 for step in samples[metric]]
        rows.append({
            **common, "metric": label, **summary[metric],
            "per_rank_median_ms": json.dumps(summary[metric]["per_rank_median_ms"]),
            "min_ms": min(times), "max_ms": max(times), "stdev_ms": stdev(times) if rounds > 1 else None,
        })
    return rows


def _markdown(rows: list[dict], lang: str) -> str:
    def tr(zh, en):
        return zh if lang == "zh" else en

    lines = [
        "# DeepSeek V4.1 Flash · " + tr("单请求低时延解码", "Single-request low-latency decode"),
        "",
        tr("每个 TP 组处理一个请求。预热步仅推进状态，计时和接受数统计均排除预热。",
           "Each TP group serves one request. Warmup advances state and is excluded from timings and token totals."),
        "",
        tr("## 测试场景", "## Cases"),
        "",
        tr("| 编号 | 模式 / 阶段 | TP | 输入 token | 测量位置 [起, 止) | 预热 / 测量 | 接受 token | 每步接受 | 服务端比对 | 重复回放 |",
           "| Case | Mode / stage | TP | Prompt tokens | Measured positions [start, end) | Warmup / rounds | "
           "Accepted tokens | Tokens/step | Serving check | Repeat check |"),
        "|---|---|---:|---:|---|---|---:|---:|---|---|",
    ]
    for row in rows[::2]:
        check = tr("未比对", "Not checked")
        if row["accuracy_passed"] is not None:
            check = tr("通过", "Pass") if row["accuracy_passed"] else tr("失败", "Fail")
            check += f" {row['matched']}/{row['required']}"
            if not row["accuracy_passed"] and row["first_mismatch"] is None:
                check += tr("，生成长度不足", ", insufficient output")
            if row["first_mismatch"] is not None:
                check += tr("，首次不一致位置 ", ", first mismatch ") + str(row["first_mismatch"])
        repeat = "—"
        if row["replay_passed"] is not None:
            repeat = tr("通过", "Pass") if row["replay_passed"] else tr("失败", "Fail")
        mode = tr("真实权重", "Real") if row["mode"] == "real" else tr("合成冒烟", "Synthetic smoke")
        if row["format"] == RESULT:
            mode += f" · {row['routed_layout'].upper()}"
            mode += tr(f" · B1 K7 固定接受{row['fixed_accept']}", f" · B1 K7 fixed {row['fixed_accept']}")
            check = tr("仅测性能", "Performance only")
        lines.append(
            f"| {row['case']} | {mode} / {row['stage']} | {row['tp']} | {row['prompt_tokens']} | "
            f"[{row['measured_anchor']}, {row['final_anchor']}) | {row['warmup']} / {row['rounds']} | "
            f"{row['accepted_tokens']} | {row['mean_accepted']:.3f} | {check} | {repeat} |"
        )
    lines.extend([
        "", tr("## 时延", "## Latency"), "",
        tr("每步取各卡耗时最大值，再计算分位数与均值。最快卡列单独列出各卡中位数的最小值。"
           "TPOT 为测量总耗时除以实际接受的 token 数。每个 token 在组内只计一次。",
           "Percentiles and means use the maximum rank time per step. The fastest rank has the lowest "
           "individual median. TPOT divides total measured time by accepted tokens counted once per TP group."),
        "",
        tr("| 编号 | 指标 | 最快卡中位数 ms | P50 ms | P90 ms | P99 ms | 均值 ms | TPOT ms | token/s |",
           "| Case | Metric | Fastest rank median ms | P50 ms | P90 ms | P99 ms | Mean ms | TPOT ms | token/s |"),
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in rows:
        lines.append(
            f"| {row['case']} | {row['metric']} | R{row['fastest_rank']} {row['fastest_rank_median_ms']:.3f} | "
            f"{row['p50_ms']:.3f} | {row['p90_ms']:.3f} | {row['p99_ms']:.3f} | {row['mean_ms']:.3f} | "
            f"{row['tpot_ms']:.3f} | {row['tokens_per_second']:.2f} |"
        )
    lines.extend(["", tr("## 运行参数", "## Run details"), ""])
    for row in rows[::2]:
        source = ""
        if row["mode"] == "real":
            source = f" · snapshot `{row['snapshot_id']}` · rank {row['rank']} · request {row['request']}"
        if row["dataset_id"]:
            source += f" · dataset `{row['dataset_id']}` · prompt bank `{row['prompt_sha256']}`"
        else:
            source += tr(" · 历史输入归档", " · Archived inputs")
        runtime = f" · Simpler `{row['simpler_commit']}`" if row["simpler_commit"] else ""
        if row["pypto_commit"]:
            runtime = f" · PyPTO `{row['pypto_commit']}`{runtime} · `{row['version_mode']}`"
        lines.extend([
            f"- **{row['case']}** · A5 `{row['devices']}` · seed {row['seed']} · temperature {row['temperature']} "
            f"· top_p {row['top_p']} · Engram `{row['engram_storage']}`{source}",
            f"  - model `{row['model_revision']}`{runtime} · build `{row['build_id']}` · trace `{row['trace']}`",
        ])
    return "\n".join(lines) + "\n"


def write_report(directory: Path, records: list[dict], lang: str = "zh", *, archive: bool = False) -> None:
    """Validate each result independently and write two CSV rows per case, one per clock."""
    if lang not in ("zh", "en") or not records:
        raise ValueError("Provide at least one result and select zh or en")
    if len({r.get("format") for r in records if isinstance(r, dict)}) > 1:
        raise ValueError("Report historical and fixed-acceptance samples separately")
    rows = [row for index, record in enumerate(records, 1) for row in _rows(record, index)]
    for record in records:
        if archive:
            if any(k in record for k in ("dataset_id", "prompt_sha256", "capture_pins", "serving_build")):
                raise ValueError("Archive reports accept only pre-dataset records")
        else:
            if record["format"] != RESULT or not record.get("dataset_id"):
                raise ValueError("Expected natural prompt results. Use report --archive for pre-dataset files")
            if record["request"] != 0:
                raise ValueError("The released dataset has one request per rank")
            if not (record["prompt_tokens"] == 262144
                    and record.get("snapshot_validation") == "custom_256k_performance"):
                dataset.check_capture(record, record["prompt_tokens"], producer=True)
    markdown = _markdown(rows, lang)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "report.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (directory / "report.md").write_text(markdown, encoding="utf-8")
