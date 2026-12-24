# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Build a private preview and publish the verified Prefill artifacts independently."""

import hashlib
import io
import json
import re
from statistics import median
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from host_evidence import public_trace, require

BRANCH = "refs/heads/reports/pr-2198-prefill"
TERMINAL = re.compile(
    r"^\[(?:REPEAT|ENGRAM|INPUT|FWD|RUN)\] "
    r"(?:begin step \d+|end step \d+|restored all active cache slots \d+|Exact replay sampling controls loaded"
    r"|Aligned output sanity checks passed\.|Verified \d+ checkpoint bytes for engram_(?:payload|scales)"
    r"|Filled and verified both fields on eight devices in [\d.]+s"
    r"|generate inputs \.\.\.|generate inputs done \([\d.]+s\)|runtime \.\.\.|runtime done \([\d.]+s\))$"
)


def terminal(case, count):
    """Only release the benchmark's own progress and checks, never input text or scheduler output."""
    lines = [s for s in (case / "task.log").read_text(errors="replace").splitlines() if TERMINAL.fullmatch(s)]
    for stage in ("begin", "end"):
        expected = [f"[REPEAT] {stage} step {i}" for i in range(1, count + 1)]
        require([s for s in lines if s.startswith(f"[REPEAT] {stage}")] == expected, "Incomplete replay transcript")
    require("[FWD] Aligned output sanity checks passed." in lines, "Missing Prefill sanity check")
    return "\n".join(lines)


def bundle(work, report, samples, sizes):
    """Bind all six complete recordings to the verified report before sharing any files."""
    folder = work / "host-traces"
    evidence = json.loads((folder / "evidence.json").read_bytes())
    expected = {(int(row["tokens_per_rank"]), int(row["round"]), int(row["rank"])): float(row["device_span_ms"])
                for row in samples if row["engine"] == "PyPTO"}
    cases = {f"{n // 1024}K": n for n in sizes}
    require(set(evidence) == set(cases) | {"accuracy"}, "Missing Prefill HostTrace")
    transcript, details = [], ["| 新增 token/卡 | AICore wall ms | Device wall ms |", "|---:|---:|---:|"]
    files = {}
    for key, n in [*cases.items(), ("accuracy", 4096)]:
        accuracy = key == "accuracy"
        count = 1 if accuracy else 6
        root = work / "natural" if accuracy else work
        case = root / ("pypto-real-4k" if n == 4096 else f"pypto-real-{n}")
        transcript.extend([f"=== {key} ===", terminal(case, count), ""])
        source = folder / f"host-{key}.json"
        record = evidence[key]
        data = source.read_bytes()
        require(not source.is_symlink() and hashlib.sha256(data).hexdigest() == record["sha256"],
                "HostTrace changed after timing verification")
        trace = json.loads(data)
        chips = {d["device_id"]: d["instances"] for d in trace["metadata"]["chip_execution"]["devices"]}
        require(all(len(calls) == count for calls in chips.values()), "Wrong Prefill invocation count")
        devices = record["devices"]
        measured = {(s["step"], s["rank"]): s for s in record["samples"]}
        require(len(measured) == len(record["samples"]) == (8 if accuracy else 40), "Missing rank samples")
        core, wall = [], []
        for step in range(1, 2 if accuracy else 6):
            for rank, device in enumerate(devices):
                item = measured[step, rank]
                actual = chips[device][0 if accuracy else step]["device_wall_ns"] / 1e6
                require(item["device_ms"] == actual, "Device wall and HostTrace differ")
                if not accuracy:
                    require(item["aicore_ms"] == expected.pop((n, step, rank)), "AICore wall differs from report")
            core.append(max(measured[step, r]["aicore_ms"] for r in range(8)))
            wall.append(max(measured[step, r]["device_ms"] for r in range(8)))
        if not accuracy:
            details.append(f"| {key} | {median(core):.6f} | {median(wall):.6f} |")
        files[f"HostTrace-{key}.json"] = public_trace(trace, devices).encode()
    require(not expected, "Unmatched Prefill samples")
    archive = io.BytesIO()
    with ZipFile(archive, "w") as output:
        for name, payload in files.items():
            output.writestr(ZipInfo(name), payload, compress_type=ZIP_DEFLATED)
    links = " · ".join(f"[{key}](HostTrace-{key}.json)" for key in (*cases, "accuracy"))
    details.extend([
        "", "AICore wall 与 Device wall 均取每步八卡最大值，再取五个正式步的中位数。"
        "Device wall 来自同卡执行计数器，包含 AICore 执行窗口以外的设备开销。",
        "", "[终端打屏](terminal.log) · [HostTrace 原始泳道图合集](HostTrace.zip)", "", links,
        "", "Perfetto JSON 保留全部轨道、预热、事件、相对时间和连线。进程、线程与卡号已映射到逻辑编号。",
    ])
    files.update({
        "HostTrace.zip": archive.getvalue(),
        "terminal.log": ("\n".join(transcript)).encode(),
        "report.md": (report.rstrip() + "\n\n### PyPTO 设备计时与 HostTrace\n\n" + "\n".join(details) + "\n").encode(),
    })
    return files


def upload(state, files, repo, date):
    """Write a single flat tree on a Prefill-only branch with a normal fast-forward push."""
    remote = f"https://github.com/{repo}.git"
    target = state / "prefill-reports.git"

    def git(*args, data=None):
        cmd = ["git", "-c", "credential.helper=", "-c", "credential.helper=!gh auth git-credential",
               "-c", f"user.name={repo.split('/')[0]}",
               "-c", f"user.email={repo.split('/')[0]}@users.noreply.github.com", *args]
        return subprocess.run(cmd, input=data, cwd=target, capture_output=True, check=True,
                              timeout=180).stdout.decode().strip()

    if not target.exists():
        subprocess.run(["git", "init", "--quiet", "--bare", target], check=True, timeout=30)
    previous = git("ls-remote", "--heads", remote, BRANCH)
    parent = []
    if previous:
        git("fetch", "--quiet", "--no-tags", remote, BRANCH)
        base = git("rev-parse", "FETCH_HEAD")
        require(previous.split()[0] == base, "Prefill report branch advanced during preparation")
        parent = ["-p", base]
    entries = []
    for name, payload in sorted(files.items()):
        require(re.fullmatch(r"report\.md|terminal\.log|HostTrace(?:\.zip|-(?:2K|4K|8K|16K|32K|accuracy)\.json)",
                             name), "Unexpected Prefill attachment")
        blob = git("hash-object", "-w", "--stdin", data=payload)
        entries.append(f"100644 blob {blob}\t{name}\n")
    tree = git("mktree", data="".join(entries).encode())
    sha = git("commit-tree", tree, *parent, "-m", f"PR 2198 Prefill measurements for {date}")
    git("push", "--quiet", remote, f"{sha}:{BRANCH}")
    require(git("ls-remote", "--heads", remote, BRANCH).split()[0] == sha, "Prefill report upload not verified")
    return sha
