# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Combine native EP8 token checks and two independent EP64 measurements for publication."""

import csv
import hashlib
import io
import json
from datetime import datetime
from statistics import median

import deepinfer
from host_report import export_trace
from original_trace import original_accuracy
from reports import BEIJING, BATCHES, MARKER, bundle, check_inputs, clean, dataset, encode, link, one, read, require
from swimlane import render_svg
from trace_data import extract


def _check_replay_summary(result, summary):
    fields = ("replay_mode", "host_buffer_slots", "post_state_source", "host_interval_median_ms")
    require(all(result.get(key) == summary.get(key) for key in fields),
            "EP8 replay summary differs from the raw measurement")


def _accuracy_timing(meta, result):
    """Separate observed early submissions from the requested replay mode."""
    steps = meta["steps"]
    require(result["host_buffer_slots"] == 2 and result["post_state_checked"]
            and result["post_state_source"] == "step_feedback"
            and len(steps) == len(result["steps"]) == result["verified_steps"],
            "Incomplete ordered accuracy replay")
    intervals = [s["host_result_interval_ms"] for s in result["steps"][1:]]
    require(all(x > 0 for x in intervals) and
            abs(median(intervals) - result["host_interval_median_ms"]) < 0.0001,
            "Invalid Host result intervals")
    # The first invocation initializes the communication domain in isolation.
    early = sum(min(s for s, _ in new["submit"]) < max(e for _, e in old["complete"])
                for old, new in zip(steps[1:-1], steps[2:], strict=True))
    return ("\n\n## EP8 异步回放\n\n"
            "| 解码步数 | Host 缓冲区 | 首步后提前提交 | 步间隔 P50 / 最大 ms |\n"
            "|---:|---:|---:|---:|\n"
            f"| {len(steps)} | 2 | {early}/{len(steps)-2} | {meta['gap_ms']:.4f} / "
            f"{max(map(max, meta['gaps_us'])) / 1000:.4f} |\n")


def _accuracy(folder, versions, env):
    result = json.loads(read(folder / "accuracy_result.json"))
    summary = json.loads(read(folder / "accuracy_report.json"))
    report = json.loads(one(folder, "v41_dspark_eval_report_*.json"))
    require(report["accuracy"] == summary and report["overall_status"] == "PASS", "Unverified EP8 report")
    _check_replay_summary(result, summary)
    capture = dataset.answer_snapshot()
    require(result["model_source_identity"] == capture["model_source_identity"]
            and capture["capture_pins"] == versions["serving"]
            and capture["serving_build"] == versions["serving_build"], "Unexpected EP8 capture producer")
    expected = dict(ep_mode=8, lm_head_tp=8, eplb=False, routing_mode="real", requests_per_rank=1,
                    global_active_requests=8, accuracy_mode="token", verified_steps=40, passed=True,
                    expert_counts={"target": 384, "draft": 128}, engram_mode="device-full",
                    decode_anchor="last_prompt_token", answers=dataset.question_answers(),
                    prompt_tokens=131072, dump_seq_lens=[131072] * 8,
                    **{k: capture[k] for k in ("checkpoint_identity", "snapshot_id", "dataset_id", "prompt_sha256")})
    require(all(result[k] == summary[k] == value for k, value in expected.items()), "Wrong EP8 accuracy case")
    source = result["environment"]
    require(source["repos"]["suite"]["commit"] == versions.get("accuracy_driver", versions["driver"])
            and not source["repos"]["suite"]["dirty"],
            "Unexpected EP8 driver")
    for k in ("pypto_lib", "pypto", "simpler", "pto_isa", "pypto_serving", "ptoas"):
        pin = source["pins"][k]
        require(pin["actual"] == pin["requested"] == versions[k] and pin["status"] == "ok", f"Wrong EP8 {k}")
    check = result["token_check"]
    require(check == summary["token_check"] and check["source"] == "live_accepted_ids"
            and check["passed"] and check["limit"] == 64 and check["total_requests"] == check["passed_requests"] == 8
            and check["matched_tokens"] == check["required_tokens"] == 16, "Incomplete token checks")
    requests = check["requests"]
    require([r["rank"] for r in requests] == list(range(8))
            and sum(r["required_tokens"] for r in requests) == check["required_tokens"], "Wrong token coverage")
    require(result["emitted_ids"] == dataset.expected_answer_ids(), "Live answer or EOS differs from reference")
    for r, ids in zip(requests, result["emitted_ids"], strict=True):
        require(r["request"] == 0 and r["passed"] and r["first_mismatch"] is None
                and len(ids) == 2 == r["reference_tokens"] == r["actual_tokens"] == r["matched_tokens"]
                == r["required_tokens"] <= 64 and all(type(i) is int and i >= 0 for i in ids),
                "Wrong per-request token result")
    log = folder / "accuracy.strace.log"
    require(hashlib.sha256(log.read_bytes()).hexdigest() == result["trace_sha256"], "EP8 trace changed")
    trace = export_trace(env, log, folder / "host-traces" / "HostTrace-EP8.json")
    chips = {x["device_id"]: x["instances"] for x in trace["metadata"]["chip_execution"]["devices"]}
    walls = [[chips[d][i]["device_wall_ns"] / 1000 for d in result["devices"]] for i in range(result["verified_steps"])]
    meta = extract(trace, result["devices"], [("EP8", 0, walls)])["EP8"]
    display = read(folder / "display-accuracy.log")
    require("Command finished" in display or "命令已结束" in display, "Incomplete accuracy transcript")
    md = one(folder, "v41_dspark_eval_report_*.md")
    require(report["report_id"] in md, "Unrelated EP8 report")
    if result.get("replay_mode") == "ordered_two_inflight":
        md += _accuracy_timing(meta, result)
    files = {"accuracy-report.md": md + "\n\n![Host](accuracy.svg)\n\n[HostTrace](accuracy-HostTrace-EP8.json)\n",
             "accuracy.json": encode(summary), "accuracy-display.log": display,
             "accuracy.svg": render_svg("EP8", meta["steps"], meta["gap_ms"], meta["uncertainty_us"]),
             "accuracy-HostTrace-EP8.json": original_accuracy(trace, result["devices"])}
    return dict(check, answers=result["answers"]), {k: clean(v, [source["hostname"]]) for k, v in files.items()}


def _stage_files(group, files):
    result = {}
    for name, text in files.items():
        if name == "versions.json":
            continue
        if name == "report.md":
            for path in files:
                text = text.replace(f"]({path})", f"]({group}-{path})")
        if name in ("raw.json", "report.csv"):
            for batch in BATCHES:
                name_svg = f"host-b{batch}.svg"
                text = text.replace(name_svg, f"{group}-{name_svg}")
        result[f"{group}-{name}"] = text
    return result


def _tables(data, base):
    check = data["accuracy"]
    lines = ["#### ① 精度 · 真实 EP8 · 完整专家", "",
             "| 请求通过 | 匹配 token（含 EOS） | 逐卡吐词（0–7） | 主干专家 | 草稿专家 | 解码步数 |",
             "|---:|---:|:---:|---:|---:|---:|",
             f"| {check['passed_requests']}/{check['total_requests']} | "
             f"{check['matched_tokens']}/{check['required_tokens']} | {' · '.join(check['answers'])} | 384 | 128 | 40 |"]
    for group in ("host", "device"):
        lines += ["", *_timing_table(group, data[group], base)]
    return lines


def _timing_table(group, rows, base):
    title, clock = {
        "host": ("② Host 掩盖 · 无插入间隔", "Host 端到端"),
        "device": ("③ Device 性能 · 自动插入间隔", "Device wall"),
    }[group]
    lines = [f"#### {title} · 等效 EP64", "",
             f"| B/卡 | GB | PyPTO {clock} ms/步 | DeepInfer {clock} ms/步 "
             f"| 耗时变化 | 步间隔 P50 / 最大 ms | {clock} ms/token | {clock} tok/s/卡 | 原始 Host 泳道图 |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|:---:|"]
    for r in rows:
        b, value, ref, gap = r["batch"], r["pypto_ms"], r["deepinfer_ms"], r["gap_ms"]
        trace = f"{group}-HostTrace-B{b}.json"
        lines.append(f"| {b} | {8*b} | {value:.4f} | {ref:.4f} | {100*(value/ref-1):+.2f}% | "
                     f"{gap:.4f} / {r['max_gap_ms']:.4f} "
                     f"| {value/3.5:.4f} | {3500*b/value:,.0f} | {trace_links(base, trace)} |")
    return lines


def _console(group, rows):
    clock = "Host 端到端" if group == "host" else "Device wall（最快卡中位数）"
    lines = [f"等效 EP64 · {clock} · ms/步",
             "B/卡       PyPTO   DeepInfer    耗时变化     步间隔 P50 / 最大 ms"]
    for r in rows:
        value, ref = r["pypto_ms"], r["deepinfer_ms"]
        lines.append(f"{r['batch']:>4}  {value:>10.4f}  {ref:>10.4f}  {100*(value/ref-1):>+8.2f}%  "
                     f"{r['gap_ms']:>10.4f} / {r['max_gap_ms']:.4f}")
    return "\n".join(lines)


def _timing_report(group, rows, raw):
    lines = _timing_table(group, rows, "")
    lines[0] = lines[0].replace("#### ", "# ", 1)
    lines += ["", "[终端打屏](" + group + "-display.log) · [DeepInfer 对照数据](deepinfer.md)"
              " · [全部组件](versions.json)", "",
              "九次步间切换各取同卡间隔的八卡最大值。原始回放报告保留八卡中最慢的中位数，"
              "本页对照表与 DeepInfer 均取最快卡的中位数。", ""]
    if group == "host":
        lines += ["端到端耗时取最后一次预热返回至第十次正式返回的时间差除以十。下表保留逐步间隔的中位数供对照。", ""]
    else:
        lines += ["Device wall 取八卡各自十步中位数中的最小值。Device 速率不含步间等待。", "",
                  "| B/卡 | Device wall ms/步 | 含等待的 Host 端到端 ms/步 | 含等待的 tok/s/卡 |",
                  "|---:|---:|---:|---:|"]
        for r in rows:
            b, host = r["batch"], r["host_ms"]
            lines.append(f"| {b} | {r['pypto_ms']:.4f} | {host:.4f} | {3500*b/host:,.0f} |")
    return "\n".join([*lines, "", raw])


def trace_links(base, name):
    if not base:
        return f"[JSON]({name})"
    raw = base.replace("https://github.com/", "https://raw.githubusercontent.com/").replace("/blob/", "/")
    url = f"{raw}/{name}"
    return f"[Perfetto](https://ui.perfetto.dev/#!/?url={url}) · [JSON]({url})"


def _links(base, group):
    prefix = f"{base}/" if base else ""
    line = f"[报告]({prefix}{group}-report.md) · [打屏]({prefix}{group}-display.log)"
    if group == "accuracy":
        line += " · " + trace_links(base, "accuracy-HostTrace-EP8.json")
    return line


def prepare(source, versions, env):
    check_inputs("throughput", versions)
    reference = deepinfer.load(versions)
    verdict, files = _accuracy(source / "accuracy", versions, env)
    data = {"accuracy": verdict}
    files.update(deepinfer.files())
    cases = {}
    for group in ("host", "device"):
        rows, artifacts = bundle("throughput", source / group, versions, env=env, group=group)
        files.update(_stage_files(group, artifacts))
        cases[group] = json.loads(artifacts["raw.json"])["performance"]["primary"]
        data[group] = [dict(batch=b, pypto_ms=host if group == "host" else device,
                            deepinfer_ms=reference[b][group + "_ms"], gap_ms=gap, host_ms=host,
                            max_gap_ms=entry["max_device_gap_ms"])
                       for (b, _, _, device, host, _, _, _, gap, _, _), entry in zip(rows, cases[group], strict=True)]
        name = group + "-report.md"
        files[name] = _timing_report(group, data[group], files[name])
        display = _console(group, data[group])
        print(display, flush=True)
        files[group + "-display.log"] += "\n" + display + "\n"
    for left, right in zip(cases["host"], cases["device"], strict=True):
        require(left["run_identity"] != right["run_identity"] and left["trace_sha256"] != right["trace_sha256"],
                "Reused the same measurement for both groups")
        for key in ("environment_identity", "input_identity", "artifact_case_key", "devices", "per_rank_batch"):
            require(left[key] == right[key], f"Different Host and Device {key}")
    lines = ["# 高吞吐 · 128K · 8 × A5", "", *_tables(data, ""), "",
             "Host 端到端耗时从最后一次预热返回到第十次正式返回，除以十，包含准备、反馈和同步。"
             "Device wall 取八卡各自十步中位数中的最小值，不含步间等待。两组各自按对应时钟换算速率。"
             "精度组以每条输入的最后一个 token 为 Decode 起点，逐卡核对实际生成的答案和 EOS。", "",
             "[DeepInfer 对照协议与数据](deepinfer.md) · [组件版本](versions.json)", ""]
    for stage, title in (("accuracy", "精度"), ("host", "Host 掩盖"), ("device", "Device 性能")):
        lines += [f"## {title}", "", _links("", stage), ""]
    files["report.md"] = clean("\n".join(lines))
    files["display.log"] = "".join(files[f"{g}-display.log"] + "\n" for g in ("accuracy", "host", "device"))
    buf = io.StringIO()
    writer = csv.DictWriter(buf, ("group", "batch", "pypto_ms", "deepinfer_ms", "gap_ms", "max_gap_ms", "host_ms"), lineterminator="\n")
    writer.writeheader()
    for group in ("host", "device"):
        writer.writerows(dict(group=group, **r) for r in data[group])
    files["report.csv"] = buf.getvalue()
    return data, files


def comment(data, versions, base, measured):
    from reports import components

    end = datetime.fromtimestamp(measured, BEIJING)
    when = end.strftime("%Y-%m-%d %H:%M")
    if versions.get("measured_from"):
        first = datetime.fromisoformat(versions["measured_from"]).astimezone(BEIJING)
        if first.date() != end.date():
            when = first.strftime("%Y-%m-%d %H:%M") + " 至 " + when
    lines = [MARKER.format(suite="throughput"), f"### [高吞吐 · 128K · 8 × A5 · {when} 北京时间]({base}/report.md)", ""]
    stage = iter(("accuracy", "host", "device"))
    for line in _tables(data, base):
        lines.append(line + (" · " + _links(base, next(stage)) if line.startswith("#### ") else ""))
    lines += ["", "<details>", "<summary>Host 泳道图</summary>", "", f"![EP8]({base}/accuracy.svg?raw=1)", ""]
    for group in ("host", "device"):
        for b in BATCHES:
            stem = f"{base}/{group}-host-b{b}"
            lines += [f"**{group} B{b}** · [大图]({stem}.svg)", "", f"![{group} B{b}]({stem}.svg?raw=1)", ""]
    version = components("throughput", versions)
    if versions.get("accuracy_driver", versions["driver"]) != versions["driver"]:
        version += " · " + link("精度脚本", "lwDavid/pypto-lib", versions["accuracy_driver"])
    lines += ["</details>", "", version + " · " + link("DeepInfer", "deepseek-ai/DeepInfer", deepinfer.COMMIT)]
    return clean("\n".join(lines))
