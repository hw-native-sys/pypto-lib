# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Match captured physical dispatch, prefill shapes and replay checks per measured case."""

import json
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent


@lru_cache(None)
def route_counts(rows, rank):
    # Each source owns an interval of row-major top-6 offsets.
    results = []
    for source in range(8):
        first = source * (rows * 6 + 1)
        end = first + rows * 6
        results.append(
            [(end - 1 - rank - 8 * j) // 416 - (first - 1 - rank - 8 * j) // 416 for j in range(52)]
        )
    return results


def inspect_routes(di, extent, keep):
    summary = {}
    for rank in range(8):
        records = json.loads((di / f"prefill-rank{rank}.route-audit.json").read_text())
        assert len(records) == 80
        assert {(item["step"], item["layer"]) for item in records} == {
            (i, j) for i in (1, 2) for j in range(40)
        }
        for item in records:
            rows = extent if item["layer"] < 20 else keep
            assert item["rows"] == rows
            assert route_counts(rows, rank) == item["receive_counts_by_source_and_local_expert"]
            counts = item["routes_per_local_expert"]
            assert len(counts) == 52 and sum(counts) == 6 * rows
            low, high = summary.get(rows, (min(counts), max(counts)))
            summary[rows] = min(low, min(counts)), max(high, max(counts))
    return summary


def inspect(n):
    di = ROOT / "real-di" / f"real-{n}"
    pto = ROOT / ("pypto-real-4k" if n == 4096 else f"pypto-real-{n}")
    q = min(n, 4096)
    req = n // q
    keep = 140 * req
    dflash = n <= 8192
    flags = (pto / "flags").read_text().split()
    for k, v in {
        "ep": 8,
        "dp": 8,
        "cp": 1,
        "lm-head-tp": 1,
        "engram-storage": "device",
        "engram-table-rows": 96014336,
        "capacity": n,
        "weight-bank-size": 40,
        "prefill-physical-experts-per-rank": 52,
        "query-lens": ",".join([str(q)] * req),
        "replay-lens": ",".join(["140"] * req),
        "start-pos": ",".join([str(131072 - q)] * req),
        "max-seq-len": 131072,
        "engram-parallel-size": 4,
    }.items():
        assert flags[flags.index("--" + k) + 1] == str(v), k
    assert "--force-physical-routing" in flags
    row = dict(
        tokens_per_rank=n,
        requests_per_rank=req,
        context=131072,
        yoco_tokens_per_rank=keep,
        dflash=dflash,
        deepinfer=False,
        pypto=False,
    )
    if not (di / "task-status").exists() or (di / "task-status").read_text().strip() != "completed (exit=0)":
        return row
    assert "DI_NEXTN=" + str(5 if dflash else 0) + " " in (di / "command").read_text()
    row["route_range_per_local_expert"] = inspect_routes(di, n, keep)
    devices = set()
    if (di.parent / "dataset.json").exists():
        import torch

        sys.path.insert(0, str(di.parent))
        from prompt_bank import check_suffix, identity, load_manifest, read_prompt

        manifest = load_manifest(di.parent)
        row["prompts"] = [identity(manifest, r) for r in range(8)]
    for rank in range(8):
        doc = json.loads((di / f"prefill-rank{rank}.shape.json").read_text())
        devices.add(doc["device"])
        if "prompts" in row:
            prompt = row["prompts"][rank]
            if doc.get("prompt") != prompt:
                raise ValueError(f"Wrong DeepInfer prompt for {n} tokens on rank {rank}")
            source = torch.load(di / f"input-{rank}.pt", weights_only=True, map_location="cpu", mmap=True)
            check_suffix(source, read_prompt(di.parent, manifest, rank), n, prompt)
        elif "prompt" in doc:
            raise ValueError("Untracked DeepInfer dataset")
        assert doc["tokens"] == n and doc["context"] == 131072
        assert doc["cached_prefix_tokens"] == 131072 - q and doc["uncached_tokens_per_request"] == q
        assert doc["yoco_keep_tokens"] == 140 and doc["kernels"] > 0
        trace = (di / f"prefill-rank{rank}.json").read_bytes()
        stores = trace.count(b"_dflash_input_store_ascend_kernel")
        assert stores == (15 if dflash else 0), (n, rank, stores)
        assert trace.count(b"mega_moe_impl") == 40 * 5
        row.update(dflash_stores_per_rank_per_step=stores // 5)
        for fname in (f"kv{rank}.pt", f"input-{rank}.pt", f"sampler-{rank}.pt", f"engram-rank{rank}.pt"):
            assert (di / fname).stat().st_size > 0
    assert len(devices) == 8
    row.update(deepinfer=True, deepinfer_task=(di / "task-id").read_text().strip(), route_audit_records=640)
    if (
        not (pto / "task-status").exists()
        or (pto / "task-status").read_text().strip() != "completed (exit=0)"
    ):
        return row
    assert len(set((pto / "allocated-devices").read_text().strip().split(","))) == 8
    aligned = json.loads((pto / "aligned.json").read_text())
    assert len(aligned) == 8
    for rank, a in enumerate(aligned):
        assert a["rank"] == rank and a["layers"] == 40 and a["embedding_match"]
        if a.get("prompt") != (row["prompts"][rank] if "prompts" in row else None):
            raise ValueError(f"Wrong PyPTO prompt for {n} tokens on rank {rank}")
        h = a["history"]
        assert not h["capture_errors"]
        if n == 4096:
            assert h["prefix_min_cosine"] > 0.98
        assert h.get("replay_tokens", h.get("replay")) == keep and h.get("prompt_tokens", h.get("rows")) == n
    audit = json.loads((pto / "sanity.json").read_text())
    assert len(audit["checks"]) == 8
    for rank, a in enumerate(audit["checks"]):
        assert a["rank"] == rank
        for name in ("hidden_states", "logits", "dspark_target_hidden"):
            assert a[name][0] is True and a[name][1] > 0
        if dflash:
            assert a["draft_rows"] == [[keep, keep, 0]] * 3, a["draft_rows"]
        else:
            assert not a["draft_rows"]
    log = (pto / "task.log").read_text()
    assert "[INPUT] Exact replay sampling controls loaded" in log
    assert log.count("[INPUT] restored all active cache slots") == 12
    assert "[FWD] Aligned output sanity checks passed." in log
    row.update(
        pypto=True,
        pypto_task=(pto / "task-id").read_text().strip(),
        aligned_ranks=len(aligned),
        real_weight_layers=40,
        history_restores=12,
    )
    return row


if __name__ == "__main__":
    result = [inspect(n) for n in (2048, 4096, 8192, 16384, 32768)]
    (ROOT / "alignment-summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(*(f"{r['tokens_per_rank']} DI={r['deepinfer']} PyPTO={r['pypto']}" for r in result), sep="\n")
