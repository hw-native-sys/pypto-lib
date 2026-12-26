# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Preview the verified EP8 prefill comparison or update its dedicated comment on PR 2198."""

from __future__ import annotations

import argparse
import csv
from datetime import date, datetime
import fcntl
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import subprocess
from zoneinfo import ZoneInfo

from attachments import bundle, upload
from common.prompt_bank import VOCAB, identity, load_manifest, verify_bank

SIZES = (2048, 4096, 8192, 16384, 32768)
BEIJING = ZoneInfo("Asia/Shanghai")
REPO = "hw-native-sys/pypto-lib"
FORK = "lwDavid/pypto-lib"
PR = 2198
MARKER = "<!-- pypto-lib-2198-prefill -->"
ISSUE = f"repos/{REPO}/issues/{PR}"
REPORTS = ("real-comparison.csv", "real-samples.csv", "alignment-summary.json", "accuracy.json")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, strict=True))


def verify(work: Path):
    """Check the paired captures and recompute both device spans from all 400 samples."""
    comparisons = rows(work / "real-comparison.csv")
    alignment = json.loads((work / "alignment-summary.json").read_text())
    require(len(comparisons) == len(alignment) == len(SIZES), "Expected all five prefill cases")
    spans = {}
    for row in rows(work / "real-samples.csv"):
        key = int(row["tokens_per_rank"]), row["engine"], int(row["round"]), int(row["rank"])
        ms = float(row["device_span_ms"])
        require(key not in spans and math.isfinite(ms) and ms > 0, "Duplicate or invalid device sample")
        spans[key] = ms

    def device_ms(tokens, engine):
        maxima = []
        for step in range(1, 6):
            entries = [spans.pop((tokens, engine, step, rank), None) for rank in range(8)]
            require(None not in entries, f"Incomplete {engine} sample for {tokens} tokens in round {step}")
            maxima.append(max(entries))
        return median(maxima)

    results = []
    manifest = verify_bank(work / "real-di")
    prompts = [identity(manifest, rank) for rank in range(8)]
    for n, case, audit in zip(SIZES, comparisons, alignment, strict=True):
        require(audit.get("prompts") == prompts, f"Wrong prefill dataset for {n} tokens")
        requests = n // min(n, 4096)
        draft = n <= 8192
        require(
            case["status"] == "matched"
            and int(case["tokens_per_rank"]) == n
            and case["dflash"] == str(draft),
            f"Missing or mismatched case for {n} tokens",
        )
        expected = dict(
            tokens_per_rank=n,
            requests_per_rank=requests,
            context=131072,
            yoco_tokens_per_rank=140 * requests,
            route_audit_records=640,
            aligned_ranks=8,
            real_weight_layers=40,
            history_restores=6 if audit.get("timing_source") == "aicore_wall" else 12,
            dflash_stores_per_rank_per_step=3 if draft else 0,
        )
        require(
            audit["pypto"] is True
            and audit["deepinfer"] is True
            and audit["dflash"] is draft
            and all(audit.get(k) == v for k, v in expected.items()),
            f"Failed alignment for {n} tokens",
        )
        pto, di = device_ms(n, "PyPTO"), device_ms(n, "DeepInfer")
        delta = 100 * (pto / di - 1)
        # The exporter rounds milliseconds and percentages independently to six decimal places.
        require(
            pto == float(case["pypto_max_rank_median_ms"])
            and di == float(case["deepinfer_max_rank_median_ms"])
            and abs(delta - float(case["pypto_delta_pct"])) < 1e-5,
            f"Incorrect summary for {n} tokens",
        )
        results.append((n, pto, di, delta))
    require(not spans, "Unexpected samples outside the EP8 prefill matrix")
    return results


def versions(work):
    pins = json.loads((work / "versions.json").read_text())
    require(date.fromisoformat(pins["date"]).isoformat() == pins["date"], "Invalid run date")
    for name in ("driver", "pypto_lib", "pypto", "simpler", "deepinfer", "pto_isa"):
        require(re.fullmatch(r"[a-f0-9]{40}", pins[name]), f"Invalid revision for {name}")
    require(re.fullmatch(r"[0-9]+(?:\.[0-9]+)+", pins["ptoas"]), "Invalid PTOAS version")
    if "writer_16k_driver" in pins:
        require(re.fullmatch(r"[a-f0-9]{40}", pins["writer_16k_driver"]), "Invalid 16K writer revision")
    return pins


def accuracy_line(work):
    """Summarize each rank against the known answer and the independent reference."""
    result = json.loads((work / "accuracy.json").read_text())
    require(result.get("routing") == "natural", "Accuracy requires natural routing")
    count = result.get("engram_checkpoint_rows")
    require(type(count) is int and 0 < count <= 131072 * 48, "Missing real Engram evidence")
    rows = result["ranks"]
    manifest = load_manifest(work / "real-di")
    expected = identity(manifest, 0)
    for row in (result, *rows):
        require(all(row.get(k) == v for k, v in expected.items()), "Wrong natural-routing dataset")
    answer = expected["expected_char"]
    require(len(rows) == 8 and [row["rank"] for row in rows] == list(range(8)), "Missing accuracy rank")
    for row in rows:
        for key in ("pypto", "deepinfer"):
            piece = row[key]
            ch = piece["char"]
            require(type(piece["id"]) is int and 0 <= piece["id"] < VOCAB, "Invalid token ID")
            if 18 <= piece["id"] <= 27:
                require(ch == str(piece["id"] - 18), "Inconsistent Flash digit token")
            require(
                ch is None or isinstance(ch, str) and len(ch) == 1 and ch != "\ufffd",
                "Invalid first character",
            )

    def safe_char(char):
        if char is None:
            char = "不可单独解码"
        elif not char.isprintable() or char.isspace() or char in "`|<>":
            char = f"U+{ord(char):04X}"
        return char

    def display(piece):
        return f"`{safe_char(piece['char'])}`（ID {piece['id']}）"

    correct = sum(r["pypto"]["char"] == answer for r in rows)
    reference = sum(r["deepinfer"]["char"] == answer for r in rows)
    agree = sum(r["pypto"]["char"] is not None and r["pypto"]["char"] == r["deepinfer"]["char"] for r in rows)
    same_id = sum(r["pypto"]["id"] == r["deepinfer"]["id"] for r in rows)
    verdict = "通过" if correct == len(rows) else "未通过"
    note = ""
    if "balanced" in result:
        forced = result["balanced"]
        require([r["rank"] for r in forced] == list(range(8)), "Incomplete balanced comparison")
        for rank, row in enumerate(forced):
            require(
                all(row.get(k) == v for k, v in identity(manifest, rank).items()), "Wrong balanced prompt"
            )
        p = sum(r["pypto"]["char"] == r["expected_char"] for r in forced)
        d = sum(r["deepinfer"]["char"] == r["expected_char"] for r in forced)
        note = f"\n\n性能档使用固定 Engram 表值和强制均衡路由，首字命中 PyPTO {p}/8、DeepInfer {d}/8，仅供排查，不计入精度判定。"

    return (
        f"**首字符精度 · {verdict}**　自然路由，使用真实 Engram，独立 4K 回放，期望 `{safe_char(answer)}`。"
        f"按采样前 logits 贪心选择，rank 0 的 PyPTO 输出 {display(rows[0]['pypto'])}，"
        f"DeepInfer 输出 {display(rows[0]['deepinfer'])}。"
        f"八卡命中期望值的数量为 PyPTO {correct}/8、DeepInfer {reference}/8。"
        f"两端首字符一致 {agree}/8，首 token ID 一致 {same_id}/8。{note}"
    )


def render(work: Path, *, include_inputs: bool = False) -> str:
    """Check all evidence for both the compact PR comment and the detailed local report."""
    pins = versions(work)
    results = verify(work)
    accuracy = accuracy_line(work)
    title = "### 整网 Prefill · EP8 · 128K"
    if include_inputs:
        lines = [
            MARKER,
            title,
            "",
            f"**自然语言输入基线** · 题库 `{pins['dataset_id']}`。性能档按卡使用题号 0–7，"
            "精度档八卡统一使用题号 0。此前使用旧输入的结果需单独比较。",
            "",
            f"{pins['date']} 北京时间 · 8 × A5 · DP8 · CP1 · LM Head TP1 · EPLB · 均衡路由",
        ]
    else:
        lines = [MARKER, f"{title} · {pins['date']} · 8 × A5"]
    lines += [
        "",
        "| 新增 token/卡 | 请求数 × 新增 token | DSpark/DFlash | PyPTO ms | DeepInfer ms | "
        "耗时变化 | PyPTO tok/s/卡 | DeepInfer tok/s/卡 |",
        "|---:|---:|:---:|---:|---:|---:|---:|---:|",
    ]
    for n, pto, di, delta in results:
        q = min(n, 4096)
        lines.append(
            f"| {n // 1024}K | {n // q} × {q} | {'开' if n <= 8192 else '关'} | "
            f"{pto:.2f} | {di:.2f} | {delta:+.2f}% | {1000 * n / pto:,.0f} | {1000 * n / di:,.0f} |"
        )
    lines.append("")
    if include_inputs:
        lines += [
            accuracy,
            "",
            "两端各取五轮，每轮取八卡中最慢一张的设备耗时，再取五轮中位数。"
            "PyPTO 丢弃首轮，计首个 AICore 任务开始到末个任务结束。"
            "DeepInfer 计首个到末个设备 kernel，含采样和 EPLB。"
            "每卡吞吐按表中设备耗时折算。耗时变化为（PyPTO ÷ DeepInfer − 1）× 100%，负值表示 PyPTO 更快。",
            "",
            "两端使用真实的 40 层权重。性能档使用四分之一词表和固定 Engram 表值，精度档用完整词表计算地址并读取真实权重和缩放值。"
            "每请求上下文 131072，YoCo 保留 140 个 token，2K 固定取请求末段。"
            "PyPTO 回放 DeepInfer 输入及历史 KV。已检查输入对齐、路由、有限值和草稿 KV 写入范围，首字符检查不覆盖后续生成。",
            "",
        ]
    links = ["追新"] if include_inputs else []
    for key, label, repo in (
        ("pypto_lib", "PyPTO-Lib", REPO),
        ("pypto", "PyPTO", "hw-native-sys/pypto"),
        ("simpler", "Simpler", "hw-native-sys/simpler"),
        ("pto_isa", "PTO ISA", "hw-native-sys/pto-isa"),
        ("deepinfer", "DeepInfer", "deepseek-ai/DeepInfer"),
        ("driver", "测试脚本", FORK),
    ):
        sha = pins[key]
        links.append(f"[{label} `{sha[:8]}`](https://github.com/{repo}/commit/{sha})")
    if "writer_16k_driver" in pins:
        sha = pins["writer_16k_driver"]
        links.append(f"[16K 分阶段写入适配 `{sha[:8]}`](https://github.com/{FORK}/commit/{sha})")
    lines.append(" · ".join([*links, f"PTOAS {pins['ptoas']}"]))
    if include_inputs and "writer_16k_driver" in pins:
        link = f"https://github.com/{FORK}/blob/{pins['writer_16k_driver']}/scripts/v41_prefill_eval/provision.py"
        lines.extend(["", f"16K 档使用[分阶段写入适配]({link})，在本地槽位容量边界选择分阶段写入，"
                      "其他档位沿用各自的写入路径。"])
    if include_inputs and pins.get("init_memref_patch"):
        link = f"https://github.com/{FORK}/blob/{pins['driver']}/scripts/v41_prefill_eval/patches/init_memref.patch"
        lines.extend(["", f"本次 PyPTO 构建使用 [InitMemRef 动态形状兼容补丁]({link})，保留编译校验。"])
    return "\n".join(lines)


def api(path, method="GET", body=None, *, paginate=False):
    args = ["gh", "api", "--hostname", "github.com", path, "--method", method]
    if paginate:
        args.extend(["--paginate", "--slurp"])
    data = None
    if body is not None:
        args.extend(["--input", "-"])
        data = json.dumps({"body": body})
    result = subprocess.run(args, input=data, text=True, capture_output=True, check=True, timeout=120)
    return json.loads(result.stdout)


def check_comment(comment, number):
    require(
        type(number) is int
        and number > 0
        and comment["id"] == number
        and comment["user"]["login"] == FORK.split("/")[0]
        and comment["issue_url"] == f"https://api.github.com/{ISSUE}"
        and comment["body"].startswith(MARKER + "\n"),
        "Comment owner, PR or marker changed",
    )


def attach(body, work, revision):
    """Append compact measurements after any site-specific baseline conversion."""
    require(re.fullmatch(r"[0-9a-f]{40}", revision), "Invalid report revision")
    page = f"https://github.com/{FORK}/blob/{revision}"
    raw = f"https://raw.githubusercontent.com/{FORK}/{revision}"
    accuracy = json.loads((work / "accuracy.json").read_text())
    ranks = accuracy["ranks"]
    answer = accuracy["expected_char"]
    require(answer == "3" and len(ranks) == 8, "Unexpected fixed input")

    def first_char(engine):
        char = ranks[0][engine]["char"]
        if not char:
            return "—"
        return char if char.isalnum() else f"U+{ord(char):04X}"

    hits = [sum(row[engine]["char"] == answer for row in ranks) for engine in ("pypto", "deepinfer")]
    same = sum(row["pypto"]["id"] == row["deepinfer"]["id"] for row in ranks)
    views = []
    for key in [*(f"{n // 1024}K" for n in SIZES), "accuracy"]:
        label = "精度" if key == "accuracy" else key
        views.append(f"[{label}](https://ui.perfetto.dev/#!/?url={raw}/HostTrace-{key}.json)")
    table, components = body.rsplit("\n\n", 1)
    return "\n".join([
        table, "", "| 自然路由精度 | 期望首字符 | PyPTO 首字符 / 命中 | DeepInfer 首字符 / 命中 | 首 token ID 一致 |",
        "|---|:---:|---:|---:|---:|",
        f"| 4K | `{answer}` | `{first_char('pypto')}` / {hits[0]}/8 | "
        f"`{first_char('deepinfer')}` / {hits[1]}/8 | {same}/8 |", "", components, "",
        f"[报告]({page}/report.md) · [终端打屏]({page}/terminal.log) · [原始 Host 泳道图 · ZIP]({raw}/HostTrace.zip)",
        " · Perfetto " + " · ".join(views),
    ])


def artifacts(work):
    """Generate a complete sanitized local bundle without invoking any remote command."""
    files = bundle(work, render(work, include_inputs=True), rows(work / "real-samples.csv"), SIZES)
    root = work / "publication"
    root.mkdir(mode=0o700, exist_ok=True)
    for name, payload in files.items():
        (root / name).write_bytes(payload)
    return files


def update(state, body, create, *, links=None):
    """Hold the state lock across discovery, a possible first POST, and readback."""
    pr = api(f"repos/{REPO}/pulls/{PR}")
    require(
        pr["state"] == "open" and not pr["locked"] and pr["head"]["repo"]["full_name"] == FORK,
        "PR closed, locked or moved",
    )
    require(api("user")["login"] == FORK.split("/")[0], "Wrong GitHub account")
    saved = state / "comment-id"
    if saved.exists():
        number = int(saved.read_text().strip())
        require(number > 0, "Invalid prefill comment ID")
    else:
        require(create, "Install the prefill comment with --create before refreshing")
        # Recover a successful POST even if the previous response or local state was lost.
        pages = api(f"{ISSUE}/comments?per_page=100", paginate=True)
        matches = [c for page in pages for c in page if c["body"].startswith(MARKER)]
        require(len(matches) <= 1, "Multiple prefill comments found")
        if not matches and links:
            body = links()
            links = None
        comment = matches[0] if matches else api(f"{ISSUE}/comments", "POST", body)
        number = comment["id"]
        check_comment(comment, number)

    path = f"repos/{REPO}/issues/comments/{number}"
    current = api(path)
    check_comment(current, number)
    if links:
        body = links()
    if current["body"] != body:
        check_comment(api(path, "PATCH", body), number)
        current = api(path)
        check_comment(current, number)
    require(current["body"] == body, "Could not verify the published prefill comment")
    if not saved.exists():
        pending = state / "comment-id.tmp"
        pending.write_text(f"{number}\n")
        pending.replace(saved)
    return f"https://github.com/{REPO}/pull/{PR}#issuecomment-{number}"


def overnight_period(work, pins, now):
    """Verify the original dated receipts of a manual run that finished after midnight."""
    folders = [work / ("pypto-real-4k" if size == 4096 else f"pypto-real-{size}") for size in SIZES]
    folders += [work / "natural" / "pypto-real-4k", work / "natural" / "real-di" / "real-4096"]
    start, end, ids = [], [], set()
    for folder in folders:
        path = folder / "task-status"
        task = (folder / "task-id").read_text().strip()
        require(re.fullmatch(r"task_\d{8}_\d{6}_\d+", task) and task not in ids
                and path.read_text().strip() == "completed (exit=0)", "Invalid task receipt")
        ids.add(task)
        stamp = datetime.strptime(task[5:20], "%Y%m%d_%H%M%S").replace(tzinfo=BEIJING)
        finish = datetime.fromtimestamp(path.stat().st_mtime, BEIJING)
        require(stamp <= finish <= now, "Invalid task period")
        start.append(stamp)
        end.append(finish)
    first, last = min(start), max(end)
    require(first.date().isoformat() == pins["date"] and last.date() == now.date() and first.date() < last.date()
            and (now - first).total_seconds() <= 12 * 3600, "Refusing stale Prefill measurements")
    checked = datetime.fromtimestamp((work / "accuracy.json").stat().st_mtime, BEIJING)
    require(max(end[-2:]) <= checked <= now, "Accuracy is not from this run")
    return f"{first:%Y-%m-%d %H:%M} 至 {last:%Y-%m-%d %H:%M}"


def publish(work: Path, state: Path, *, create=False, upload_only=False):
    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (state / "publish.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        pins = versions(work)
        require(
            not pins.get("local_comparison") and "comparison_arm" not in pins,
            "Local comparisons cannot update the daily comment",
        )
        now = datetime.now(BEIJING)
        today = now.date().isoformat()
        period = pins["date"]
        if period != today and upload_only:
            period = overnight_period(work, pins, now)
        require(
            (pins["date"] == today or period != pins["date"])
            and all(
                datetime.fromtimestamp((work / name).stat().st_mtime, BEIJING).date().isoformat() == today
                for name in REPORTS if period == pins["date"] or name != "accuracy.json"
            ),
            "Refusing to publish stale prefill measurements",
        )
        body = render(work)
        files = artifacts(work)

        if period != pins["date"]:
            body = body.replace(f" · {pins['date']} · 8 × A5", f" · {period} · 8 × A5", 1)
            require(period in body, "Missing Prefill dates")
            report = files["report.md"].decode().replace(pins["date"] + " 北京时间", period + " 北京时间", 1)
            require(period in report, "Missing Prefill report dates")
            files["report.md"] = report.encode()
            (work / "publication/report.md").write_bytes(files["report.md"])

        def linked():
            revision = upload(state, files, FORK, today)
            comment = attach(body, work, revision)
            (work / "publication/comment.md").write_text(comment + "\n")
            return comment

        if upload_only:
            return linked()
        return update(state, body, create, links=linked)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--state", type=Path, help="Persistent directory for the prefill comment ID and lock")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--create", action="store_true", help="Install the comment once or recover its ID")
    mode.add_argument("--refresh", action="store_true", help="Update the installed comment in place")
    mode.add_argument("--upload", action="store_true", help="Upload verified reports without editing the comment")
    mode.add_argument("--bundle", action="store_true", help="Verify and save the public attachments locally")
    args = parser.parse_args()
    if args.create or args.refresh or args.upload:
        if args.state is None:
            parser.error("--state is required for publication")
        print(publish(args.work, args.state, create=args.create, upload_only=args.upload))
    else:
        if args.bundle:
            artifacts(args.work)
        print(render(args.work))


if __name__ == "__main__":
    main()
