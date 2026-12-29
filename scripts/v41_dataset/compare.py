# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Compare the #2198 legacy inputs (A) with one locked natural-prompt release (B) offline."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
from statistics import median
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.v41_daily.trace_data import extract
from scripts.v41_dataset import dataset
from scripts.v41_lowlat_eval import scenario
from scripts.v41_lowlat_eval.metrics import summarize
from scripts.v41_prefill_eval.common.prompt_bank import VOCAB, digest, identity

BATCHES = (8, 16, 32, 64, 128, 256)
SIZES = (2048, 4096, 8192, 16384, 32768)
PIN_KEYS = ("pypto_lib", "pypto", "simpler", "pto_isa", "ptoas")
# The original TP8 records lack prompt hashes. Bind A to the reviewed serving captures.
LEGACY = {16384: "8e7ee95bfa7641a1b70baf4e5e1e1709", 131072: "91e8721935ee45a9a62ffcbb2f11ef13"}
# Only for identifying archived measurements. The retired input is never generated.
INPUT_SHA = "bb8cc310922faea502f4a3bb6cb42140285079a90016e863a8266d4b01309f79"
OLD_PROMPT = "c3f96b7af67cca2ab59310d947a4905a0674415c6ebbf9be69b7b85c9ded026c"
LOCK = Path(__file__).resolve().parents[1] / "v41_dspark_eval/snapshot_lock.json"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fields(row, **expected):
    for key, value in expected.items():
        require(
            key in row and row[key] == value and isinstance(value, bool) == isinstance(row[key], bool),
            f"Invalid or missing {key}",
        )


def fingerprint(value, length=64):
    require(isinstance(value, str) and re.fullmatch(f"[0-9a-f]{{{length}}}", value), "Invalid identity")
    return value


def number(x):
    require(type(x) in (int, float) and math.isfinite(x) and x > 0, "Invalid timing")
    return x


def pins(row, extra):
    values = {k: row[k] for k in (*PIN_KEYS, extra)}
    for k, v in values.items():
        if k == "ptoas":
            require(re.fullmatch(r"[0-9]+(?:\.[0-9]+)+", v), "Invalid PTOAS version")
        else:
            fingerprint(v, 40)
    return values


class Evidence:
    """Hash the exact files read. Keep host paths and raw captures out of the summary."""

    def __init__(self, root):
        self.root = root
        self.files = {}

    def read(self, name):
        data = (self.root / name).read_bytes()
        self.files[name] = hashlib.sha256(data).hexdigest()
        return data

    def json(self, name):
        return json.loads(self.read(name))

    def csv(self, name):
        return csv.DictReader(io.StringIO(self.read(name).decode("utf-8")), strict=True)

    def optional(self, *names):
        return next((n for n in names if (self.root / n).exists()), None)


def decode_input(row, length, candidate):
    snapshot = fingerprint(row["snapshot_id"], 32)
    if not candidate:
        require("dataset_id" not in row and snapshot == LEGACY[length], "Not the original serving capture")
        if "per_rank_batch" in row:
            fields(row, prompt_sha256=OLD_PROMPT)
    else:
        meta = dataset.release()
        fields(
            row,
            dataset_id=dataset._identity(meta),
            prompt_sha256=meta["contexts"][str(length)]["prompt_sha256"],
        )
        require(snapshot not in LEGACY.values(), "Original KV reused for a new prompt")
        lock = json.loads(LOCK.read_bytes())
        fields(lock, format="v41_dataset_snapshots_v1")
        approved = lock["snapshots"].get(str(length))
        require(approved and approved["prompt_tokens"] == length, "Missing reviewed dataset capture")
        fields(
            row,
            **{
                k: approved[k]
                for k in (
                    "dataset_id",
                    "prompt_sha256",
                    "snapshot_id",
                    "checkpoint_identity",
                    "model_source_identity",
                )
            },
        )
    return snapshot


def device_samples(source):
    """Cross-check independent per-step samples when the daily verifier has run."""
    name = source.optional("verified-traces.csv", "publication/samples.csv")
    if not name:
        return {}
    samples = {}
    for r in source.csv(name):
        b, i, j = (int(r[k]) for k in ("per_card", "step", "rank"))
        require(
            b in BATCHES
            and int(r["global_batch"]) == 8 * b
            and 1 <= i <= 10
            and 0 <= j < 8
            and (b, i, j) not in samples,
            "Duplicate or mismatched EP64 sample",
        )
        samples[b, i, j] = (
            int(r["device"]),
            number(float(r["aicore_wall_us"])),
            number(float(r["device_wall_us"])),
        )
    require(len(samples) == 480, "Incomplete EP64 samples")
    return samples


def gaps(source, cases, expected, devices, suite):
    """Keep same-device gaps separate from signed submit-minus-complete host intervals."""
    data = {}
    if name := source.optional("host-gaps.csv", "publication/host-gaps.csv"):
        for row in source.csv(name):
            key = row["case"]
            series = data.setdefault(key, [])
            n = len(series) + 1
            v = [float(row[f"r{i}_gap_us"]) for i in range(8)]
            lead = float(row["next_submit_minus_last_complete_us"])
            require(
                key in cases
                and all(math.isfinite(x) and x >= 0 for x in v)
                and math.isfinite(lead)
                and int(row["from_step"]) == n
                and int(row["to_step"]) == n + 1
                and max(v) == float(row["max_gap_us"]),
                "Invalid host gap boundary",
            )
            series.append((v, lead))
        require(set(data) == set(cases), "Missing host gap cases")
    high = suite == "throughput"
    groups = {k: [k] for k in cases} if high else {"TP8": list(cases)}
    for group, keys in groups.items():
        if path := source.optional(f"host-traces/HostTrace-{group}.json", f"HostTrace-{group}.json"):
            trace = source.json(path)
            if high and not expected[group]:
                chips = {c["device_id"]: c for c in trace["metadata"]["chip_execution"]["devices"]}
                expected[group] = [
                    [chips[d]["instances"][i]["device_wall_ns"] / 1000 for d in devices] for i in range(3, 13)
                ]
            checks = [(k, 3 if high else 10, expected[k]) for k in keys]
            for k, info in extract(trace, devices, checks).items():
                steps = info["steps"]
                series = [
                    (v, round(min(a for a, _ in after["submit"]) - max(b for _, b in before["complete"]), 6))
                    for v, before, after in zip(info["gaps_us"], steps[:-1], steps[1:], strict=True)
                ]
                require(data.setdefault(k, series) == series, "Host gaps differ from Simpler export")
    for key, series in data.items():
        require(len(series) == (9 if high else 99), "Missing boundaries after warmup")
        cases[key].update(
            device_gap_ms=median(max(v) for v, _ in series) / 1000,
            host_delta_ms=median(d for _, d in series) / 1000,
        )


def throughput(source, candidate):
    if not (source.root / "ep64").is_dir():
        raise FileNotFoundError("Missing EP64 results")
    require(
        {p.name for p in (source.root / "ep64").glob("gb*.json")} == {f"gb{b * 8}.json" for b in BATCHES},
        "Missing or unexpected EP64 case",
    )
    cases, walls, common = {}, {}, {}
    samples = device_samples(source)
    for b in BATCHES:
        row = source.json(f"ep64/gb{8 * b}.json")
        require(not row.get("device_gap") and not row.get("run_options", {}).get("device_gap"),
                "Input comparisons require unpaced replay")
        fields(
            row,
            status="measured",
            ep_mode=64,
            physical_ep=8,
            equivalent_ep=True,
            eplb=True,
            per_rank_batch=b,
            compiled_per_rank_batch=b,
            global_batch=b * 8,
            routing_mode="balanced",
            context_tokens=131072,
            batch_unit="per_card",
            engram_mode="device-full",
            warmup=3,
            rounds=10,
            lm_head_tp=1,
            accept_control=True,
            target_accept_rate=3.5,
            measured_accept_rate=3.5,
            planned_accept_rate=3.5,
            verified_requests=8 * b,
            decode_calls_per_step=1,
            measured_active_width=4,
            per_rank_verify_rows=b * 4,
            synthetic_weights=False,
            zero_engram=False,
            timing_source="aicore_wall_us",
            weight_bank_size=40,
            draft_weight_bank_size=3,
            snapshot_requests_per_rank=1,
            packed_routed_weights=True,
            target_local_physical_slots=7,
            draft_local_physical_slots=3,
            target_logical_experts=48,
            draft_logical_experts=16,
        )
        fields(row["run_options"], synthetic_kv=False, start_pos=131072, enable_chip_swimlane=0)
        env = row["environment"]
        versions = pins({k: v["actual"] for k, v in env["pins"].items()}, "pypto_serving")
        for k, v in versions.items():
            fields(env["pins"][k], requested=v, status="ok")
        fields(env["pins"]["simpler"], native_commit=versions["simpler"])
        fields(env["repos"]["suite"], dirty=False)
        fields(env, version_mode="latest")
        spec = dict(
            pins=versions,
            driver=fingerprint(env["repos"]["suite"]["commit"], 40),
            devices=row["devices"],
            checkpoint=fingerprint(row["checkpoint_identity"]),
            snapshot=decode_input(row, 131072, candidate),
            prompt=row["prompt_sha256"],
            run_input=fingerprint(row["input_identity"]),
            environment=fingerprint(row["environment_identity"]),
        )
        if not common:
            common = spec
        require(common == spec, "Mixed EP64 runs")
        trace = row["strace"]
        fields(trace, source="aicore_wall_us")
        rank_keys = {str(i) for i in range(8)}
        raw, medians = trace["per_rank_raw_us"], trace["device_wall_per_rank_median_ms"]
        require(
            set(raw) == set(medians) == rank_keys
            and trace["per_rank_dispatches_per_round"] == dict.fromkeys(rank_keys, [1] * 10),
            "Missing rank or dispatch",
        )
        for values in raw.values():
            require(
                isinstance(values, list) and len(values) == 10 and all(map(number, values)),
                "Missing EP64 samples",
            )
        for dispatch in trace["per_rank_dispatches_per_round"].values():
            require(all(type(value) is int for value in dispatch), "Invalid EP64 dispatch count")
        key = f"B{b}"
        device = min(map(number, medians.values()))
        # The daily rate uses Device wall. The raw performance JSON also contains an AICore rate.
        tpot = device / row["measured_accept_rate"]
        cases[key] = dict(device_ms=device, per_card_tokens_per_s=b * 1000 / tpot)
        walls[key] = []
        if samples:
            for i in range(1, 11):
                group = [samples[b, i, j] for j in range(8)]
                require(
                    [d for d, _, _ in group] == row["devices"]
                    and all(a == raw[str(j)][i - 1] for j, (_, a, _) in enumerate(group)),
                    "EP64 rank samples differ",
                )
                walls[key].append([d for _, _, d in group])
        cases[key]["rank_medians"] = medians
    gaps(source, cases, walls, common["devices"], "throughput")
    for key, metrics in cases.items():
        medians = metrics.pop("rank_medians")
        if walls[key]:
            for j, values in enumerate(zip(*walls[key], strict=True)):
                require(abs(median(values) / 1000 - medians[str(j)]) <= 0.000051, "Incorrect Device median")
    return dict(**common, cases=cases, device_samples=all(walls.values()), samples_per_case=80)


def lowlat(source, candidate):
    rows = source.json("results.json")
    require([r["prompt_tokens"] for r in rows] == list(scenario.CONTEXTS), "Missing or mixed TP8 cases")
    cases, walls, snapshots, common = {}, {}, {}, {}
    for i, row in enumerate(rows):
        scenario.check_scenario(row)
        fields(
            row,
            format=scenario.RESULT,
            stage="perf",
            warmup=10,
            rounds=100,
            steps=110,
            rank=0,
            request=0,
            temperature=0,
            top_p=1,
            seed=0,
            engram_storage="device",
            case_index=i,
            version_mode="latest",
            model_revision=row["pins"]["pypto_lib"],
            simpler_commit=row["pins"]["simpler"],
        )
        require(row.get("routed_layout", "nz") == "nz", "Expected NZ packed weights")
        accept = row["fixed_accept"]
        scenario.check_counts(row["accepted_counts"], 10, 100, accept=accept)
        length = row["prompt_tokens"]
        require(
            row["anchor"] >= length
            and row["final_anchor"] == row["anchor"] + 1 + 109 * accept
            and row["limit"] >= row["final_anchor"]
            and len(row["step_digests"]) == 110,
            "Invalid TP8 replay window",
        )
        snapshots[str(length)] = decode_input(row, length, candidate)
        require(len(set(snapshots.values())) == len(snapshots), "Repeated TP8 snapshot")
        spec = dict(
            pins=pins(row["pins"], "pypto_serving"),
            devices=row["devices"],
            build=fingerprint(row["build_id"]),
            checkpoint=fingerprint(row["checkpoint_identity"]),
            weights=fingerprint(row["weight_id"]),
            converter=fingerprint(row["converter"]),
            fixed_accept=accept,
        )
        if not common:
            common = spec
        require(common == spec and row["accuracy"] is None, "Mixed runs or unsupported TP8 accuracy record")
        key = f"{length // 1024}K"
        summary = summarize(row["samples"], row["accepted_counts"][10:])
        v = summary["device_wall_us"]
        require(
            summary == row["summary"] and len(v["per_rank_median_ms"]) == 8, "Incorrect TP8 timing summary"
        )
        cases[key] = dict(
            device_ms=v["fastest_rank_median_ms"],
            group_tpot_ms=v["tpot_ms"],
            p50_ms=v["p50_ms"],
            p99_ms=v["p99_ms"],
        )
        walls[key] = row["samples"]["device_wall_us"]
    gaps(source, cases, walls, common["devices"], "lowlat")
    return dict(**common, cases=cases, snapshots=snapshots, samples_per_case=800)


def prompt_manifest():
    meta = dataset.release()
    records = [
        dict(question=b["question"], answer=b["answer"], input_sha256=v["sha256"])
        for b, v in zip(dataset._books(), meta["contexts"]["131072"]["rows"], strict=True)
    ]
    return dict(
        dataset_id=dataset._identity(meta), records=records, tokenizer_sha256=meta["tokenizer_sha256"]
    )


def accuracy(result, manifest):
    """The forced-route performance output is never an accuracy reference."""
    fields(result, routing="natural")
    rows = result["ranks"]
    require([r["rank"] for r in rows] == list(range(8)), "Missing natural-routing rank")
    count = result["engram_checkpoint_rows"]
    require(type(count) is int and 0 < count <= 131072 * 48, "Missing checkpoint Engram evidence")
    if manifest:
        expected = identity(manifest, 0)
        for row in (result, *rows):
            fields(row, **expected)
        answer = expected["expected_char"]
    else:
        require(
            "dataset_id" not in result and result["input_sha256"] == INPUT_SHA, "Wrong legacy accuracy input"
        )
        answer = "4"
    summary = dict(expected=answer, input_sha256=result["input_sha256"])
    for engine in ("pypto", "deepinfer"):
        chars = []
        for row in rows:
            p = row[engine]
            i, c = p["id"], p["char"]
            require(
                type(i) is int
                and 0 <= i < VOCAB
                and (c is None or (isinstance(c, str) and len(c) == 1 and c != "\ufffd")),
                "Invalid greedy token",
            )
            if 18 <= i <= 27:
                require(c == str(i - 18), "Inconsistent digit token")
            chars.append(c)
        summary[engine] = dict(chars=chars, ids=[row[engine]["id"] for row in rows], hits=chars.count(answer))
    summary["agreements"] = sum(
        a is not None and a == b
        for a, b in zip(summary["pypto"]["chars"], summary["deepinfer"]["chars"], strict=True)
    )
    return summary


def prefill(source, candidate):
    versions = source.json("versions.json")
    manifest = prompt_manifest() if candidate else None
    if candidate:
        fields(versions, dataset_id=manifest["dataset_id"], dataset_sha256=digest(manifest))
    else:
        require("dataset_id" not in versions and "dataset_sha256" not in versions, "Wrong legacy prefill")
    audit = source.json("alignment-summary.json") if source.optional("alignment-summary.json") else None
    if audit is not None:
        require(len(audit) == len(SIZES), "Incomplete prefill alignment")
    samples = {}
    for row in source.csv("real-samples.csv"):
        key = int(row["tokens_per_rank"]), row["engine"], int(row["round"]), int(row["rank"])
        require(key not in samples, "Duplicate prefill sample")
        samples[key] = number(float(row["device_span_ms"]))
    require(len(samples) == 400, "Incomplete prefill measurements")
    cases = {}
    for index, (n, row) in enumerate(zip(SIZES, source.csv("real-comparison.csv"), strict=True)):
        fields(row, tokens_per_rank=str(n), dflash=str(n <= 8192), status="matched")
        if audit is not None:
            copies = max(1, n // 4096)
            fields(
                audit[index],
                tokens_per_rank=n,
                requests_per_rank=copies,
                context=131072,
                yoco_tokens_per_rank=140 * copies,
                pypto=True,
                deepinfer=True,
                dflash=n <= 8192,
                aligned_ranks=8,
                history_restores=6 if audit[index].get("timing_source") == "aicore_wall" else 12,
                route_audit_records=640,
                real_weight_layers=40,
                dflash_stores_per_rank_per_step=3 if n <= 8192 else 0,
            )
            expected = [identity(manifest, i) for i in range(8)] if manifest else None
            require(audit[index].get("prompts") == expected, "Incorrect prefill performance prompt order")
        values = {}
        for engine in ("PyPTO", "DeepInfer"):
            device = median(max(samples[n, engine, i, j] for j in range(8)) for i in range(1, 6))
            require(
                float(row[engine.lower() + "_max_rank_median_ms"]) == device, "Incorrect slowest-rank median"
            )
            values[engine.lower() + "_ms"] = device
        ratio = (values["pypto_ms"] / values["deepinfer_ms"] - 1) * 100
        require(abs(float(row["pypto_delta_pct"]) - ratio) < 1e-5, "Incorrect PyPTO/DeepInfer ratio")
        cases[f"{n // 1024}K"] = {**values, "pypto_delta_pct": ratio}
    return dict(
        pins=pins(versions, "deepinfer"),
        driver=fingerprint(versions["driver"], 40),
        manifest_sha256=fingerprint(versions["manifest_sha256"]),
        init_memref_patch=versions.get("init_memref_patch"),
        alignment_verified=audit is not None,
        cases=cases,
        samples_per_case=80,
        accuracy=accuracy(source.json("accuracy.json"), manifest),
    )


SUITES = {"throughput": throughput, "lowlat": lowlat, "prefill": prefill}


def read_run(suite, root, candidate):
    source = Evidence(root)
    run = SUITES[suite](source, candidate)
    if suite != "prefill":
        dev = run["devices"]
        require(
            len(dev) == len(set(dev)) == 8 and all(type(d) is int and d >= 0 for d in dev),
            "Expected eight devices",
        )
        if name := source.optional("publication/versions.json", "versions.json"):
            v = source.json(name)
            fields(v, **run["pins"], checkpoint_identity=run["checkpoint"])
            if suite == "throughput":
                fields(v, snapshot_id=run["snapshot"])
            else:
                fields(v, snapshot_ids=run["snapshots"], build_id=run["build"])
            if "driver" in run:
                fields(v, driver=run["driver"])
            run["driver"] = fingerprint(v["driver"], 40)
            require(re.fullmatch(r"\d+(?:\.\d+)+", v["cann"]), "Invalid CANN version")
            run["cann"] = v["cann"]
    return dict(
        **run, files=source.files, dataset_id=dataset._identity(dataset.release()) if candidate else None
    )


def compare(suite, paths, threshold):
    if not paths:
        return {"status": "not_measured"}
    pair = {}
    for k, root in zip(("old", "new"), paths, strict=True):
        try:
            pair[k] = read_run(suite, root, k == "new")
        except FileNotFoundError:
            pair[k] = {"status": "not_measured"}
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            IndexError,
            AttributeError,
            OverflowError,
            csv.Error,
        ) as exc:
            pair[k] = {
                "status": "invalid",
                "reason": str(exc) if type(exc) is ValueError else type(exc).__name__,
            }
    a, b = pair["old"], pair["new"]
    for status in ("invalid", "not_measured"):
        if status in (a.get("status"), b.get("status")):
            return dict(**pair, status=status)
    # Drivers may differ because B adds input capture and provenance. Keep the
    # workload, toolchain, checkpoint and reported model revisions fixed.
    fixed = (
        "pins",
        "devices",
        "checkpoint",
        "weights",
        "build",
        "converter",
        "fixed_accept",
        "manifest_sha256",
        "init_memref_patch",
    )
    different = [k for k in fixed if a.get(k) != b.get(k)]
    if a.get("cann") and b.get("cann") and a["cann"] != b["cann"]:
        different.append("cann")
    if different:
        return dict(**pair, status="incompatible", different=different)
    changes = {}
    for key, old in a["cases"].items():
        new = b["cases"][key]
        changes[key] = {}
        for metric, x in old.items():
            if metric not in new:
                continue
            y = new[metric]
            # Relative changes of a signed lead time or a percentage are misleading.
            pct = None if x == 0 or metric in ("host_delta_ms", "pypto_delta_pct") else (y - x) * 100 / x
            changes[key][metric] = dict(
                old=x,
                new=y,
                difference=y - x,
                change_pct=pct,
                retest=pct is not None
                and abs(pct) > threshold
                and not math.isclose(abs(pct), threshold, abs_tol=1e-10),
            )
    failed = any(
        run["accuracy"][k]["hits"] != 8 for run in (a, b) if "accuracy" in run for k in ("pypto", "deepinfer")
    )
    return dict(**pair, status="accuracy_mismatch" if failed else "compared", changes=changes)


LABELS = {
    "device_ms": "Device",
    "per_card_tokens_per_s": "每卡 tok/s",
    "group_tpot_ms": "TPOT",
    "p50_ms": "p50",
    "p99_ms": "p99",
    "host_delta_ms": "Host Δ",
    "device_gap_ms": "Device gap",
    "pypto_ms": "PyPTO",
    "deepinfer_ms": "DeepInfer",
    "pypto_delta_pct": "PyPTO / DeepInfer − 1 (%)",
}
STATUS = {
    "not_measured": "未实测",
    "invalid": "数据不完整或无效",
    "incompatible": "配置不一致",
    "compared": "已比较",
    "accuracy_mismatch": "首字未全部命中",
}


def characters(chars):
    labels = [c if c is not None and c.isalnum() else (f"U+{ord(c):04X}" if c else "N/A") for c in chars]
    return ", ".join(labels)


def markdown(report):
    lines = [
        "# PR 2198 长文本题库 A/B 对照",
        "",
        "A 为原输入，B 为固定题库。耗时单位为 ms，变化率按 (B / A − 1) × 100% 计算。"
        f"变化率绝对值超过 {report['threshold_pct']:g}% 时提示复测。此工具不切换输入或更新线上报告。",
        "",
        "Device 取八卡各自中位数的最小值。每卡吞吐按每卡批量 × 实测接受数 × 1000 ÷ Device 耗时折算。"
        "TP8 的 p50、p99 取每步最慢卡，整组 TPOT 用其总耗时除以测量阶段接受的总 token 数。"
        "Prefill 每端各取五轮最慢卡耗时的中位数。",
        "",
        "Device gap 取每个相邻步边界的最大同卡间隔，再取中位数。Host Δ 取下一步最早提交减去上一步最晚完成的中位数。"
        "Host Δ 为负时存在提前提交，不能单凭这一点确认完全重叠。",
        "",
    ]
    for suite, pair in report["suites"].items():
        lines += [f"## {suite} · {STATUS[pair['status']]}", ""]
        for side, label in (("old", "A"), ("new", "B")):
            run = pair.get(side)
            if not run:
                continue
            if "status" in run:
                lines += [f"{label} · {STATUS[run['status']]}", ""]
                continue
            driver = run.get("driver", "未记录")
            lines += [
                f"{label} · driver `{driver}` · {run['samples_per_case']} 个样本/档 · "
                f"输入 `{run['dataset_id'] or 'legacy'}`",
                "",
            ]
            if run.get("device_samples") is False:
                lines += ["仅记录了逐卡 Device 中位数，样本数按 AICore 和调度记录核对。", ""]
            if run.get("alignment_verified") is False:
                lines += ["缺少独立对齐检查记录。", ""]
            if "accuracy" in run:
                acc = run["accuracy"]
                lines += [
                    f"{label} 自然路由首字期望 `{acc['expected']}`，PyPTO 命中 {acc['pypto']['hits']}/8，"
                    f"DeepInfer 命中 {acc['deepinfer']['hits']}/8，两端一致 {acc['agreements']}/8。"
                    "八卡复用同一道题。",
                    f"各卡首字依次为 PyPTO `{characters(acc['pypto']['chars'])}`，"
                    f"DeepInfer `{characters(acc['deepinfer']['chars'])}`。",
                    "",
                ]
        if "changes" not in pair:
            if "different" in pair:
                lines += ["不一致字段 " + ", ".join(pair["different"]), ""]
            continue
        if pair["old"].get("driver") != pair["new"].get("driver"):
            lines += ["测试脚本版本不同或一端未记录。模型和工具链版本已逐项核对。", ""]
        pinned = pair["old"]["pins"]
        lines += [" · ".join(f"{key} `{v[:8]}`" for key, v in pinned.items()), ""]
        if suite != "prefill":
            lines += ["解码性能组使用强制路由或固定接受数，生成精度未实测。", ""]
        lines += ["| 档位 | 指标 | A | B | 变化 | 建议 |", "|:--|:--|--:|--:|--:|:--|"]
        for case, metrics in pair["changes"].items():
            for metric in LABELS:
                if metric not in metrics:
                    if suite != "prefill" and metric in ("device_gap_ms", "host_delta_ms"):
                        values = [pair[side]["cases"][case].get(metric) for side in ("old", "new")]
                        cells = " | ".join(f"{v:.4f}" if v is not None else "未实测" for v in values)
                        lines.append(f"| {case} | {LABELS[metric]} | {cells} | — | — |")
                    continue
                entry = metrics[metric]
                change = entry["change_pct"]
                delta = (
                    f"{change:+.2f}%"
                    if change is not None
                    else f"{entry['difference']:+.4f} {'百分点' if metric == 'pypto_delta_pct' else 'ms'}"
                )
                lines.append(
                    f"| {case} | {LABELS[metric]} | {entry['old']:.4f} | {entry['new']:.4f} | "
                    f"{delta} | {'复测' if entry['retest'] else '—'} |"
                )
        lines.append("")
    lines.append("各端版本、逐项原值和源文件 SHA-256 见 [summary.json](summary.json)。")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name, files in (
        ("throughput", "ep64/gb*.json"),
        ("lowlat", "results.json"),
        ("prefill", "real-comparison.csv, real-samples.csv, accuracy.json and versions.json"),
    ):
        parser.add_argument(
            "--" + name,
            nargs=2,
            metavar=("OLD", "NEW"),
            type=Path,
            help=f"Pair of result directories containing {files}",
        )
    parser.add_argument(
        "--threshold-pct",
        default=5.0,
        type=float,
        help="Suggest a retest above this absolute relative change (default 5%%)",
    )
    parser.add_argument("--out", required=True, type=Path, help="Directory for summary.md and summary.json")
    args = parser.parse_args(argv)
    if not math.isfinite(args.threshold_pct) or args.threshold_pct < 0:
        parser.error("Expected a finite nonnegative percentage")
    if not any(getattr(args, name) for name in SUITES):
        parser.error("Select at least one A/B pair")
    suites = {name: compare(name, getattr(args, name), args.threshold_pct) for name in SUITES}
    report = {"threshold_pct": args.threshold_pct, "suites": suites}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(
        json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.out / "summary.md").write_text(markdown(report), encoding="utf-8")
    return int(any(getattr(args, name) and s["status"] != "compared" for name, s in suites.items()))


if __name__ == "__main__":
    raise SystemExit(main())
