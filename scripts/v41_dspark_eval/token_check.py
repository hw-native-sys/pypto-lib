# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Request-level agreement for accepted DSpark tokens after the snapshot boundary."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from scripts.v41_dspark_eval.data_io import DECODE_SEQ, WORLD_SIZE, checkpoint_identity, load_json

TOKEN_LIMIT = 64
DRAFT_K = 10


class TokenCheck:
    """Accumulate two independent streams per request, without exporting generated IDs."""

    def __init__(self, requests_per_rank: int, eos: int | list[int] | None):
        if requests_per_rank < 1:
            raise ValueError("Token verification requires active requests")
        self.width = requests_per_rank
        self.eos = set(eos if isinstance(eos, list) else [eos]) - {None}
        self.actual = [[] for _ in range(WORLD_SIZE * self.width)]
        self.reference = [[] for _ in self.actual]
        self.draft_rows = 0
        self.draft_matches = 0

    def append(self, streams: list[list[int]], ids: torch.Tensor, counts: torch.Tensor) -> None:
        """Copy only live IDs before the runtime reuses its host buffers."""
        if (tuple(counts.shape) != (WORLD_SIZE, self.width)
                or tuple(ids.shape) != (*counts.shape, DECODE_SEQ)):
            raise ValueError("Unexpected accepted ID or count shape")
        for stream, row, count in zip(streams, ids.flatten(0, 1).tolist(), counts.flatten().tolist(), strict=True):
            if type(count) is not int or not 1 <= count <= DECODE_SEQ:
                raise ValueError("Invalid accepted token count")
            for token in row[:count]:
                if len(stream) == TOKEN_LIMIT or (stream and stream[-1] in self.eos):
                    break
                if type(token) is not int or token < 0:
                    raise ValueError("Invalid ID in accepted token range")
                stream.append(token)

    def compare_drafts(self, expected: dict, reference_committed: torch.Tensor,
                       actual: dict | None = None, committed: torch.Tensor | None = None) -> None:
        """Compare unordered draft Top-K only at matching prefixes before the token limit."""
        def candidates(state):
            scores = state["mtp_logprobs_pool"]
            values, positions = scores.topk(DRAFT_K, dim=-1)
            ids = state["mtp_logprobs_index_pool"].gather(-1, positions)
            valid = values.isfinite().all(-1) & (ids >= 0).all(-1) & (ids.sort().values.diff() != 0).all(-1)
            return ids, valid

        if expected["mtp_logprobs_pool"].shape[-1] < DRAFT_K:
            return
        ids, valid = candidates(expected)
        drafts = expected["mtp_token_ids_pool"]
        published = reference_committed[:, :self.width].bool()
        same = torch.ones_like(drafts, dtype=torch.bool)
        matches = torch.full_like(drafts, DRAFT_K)
        if actual is not None:
            other, live = candidates(actual)
            valid &= live
            published = published & committed.bool()
            same = drafts == actual["mtp_token_ids_pool"]
            matches = (ids.unsqueeze(-1) == other.unsqueeze(-2)).any(-1).sum(-1)
        # The next proposal is comparable only if all prior draft IDs match and have not ended.
        for eos in self.eos:
            same &= drafts != eos
        valid[..., 1:] &= same[..., :-1].cumprod(-1).bool()
        aligned = [len(ref) < TOKEN_LIMIT and ref[-1] not in self.eos
                   and (actual is None or ref == self.actual[i]) for i, ref in enumerate(self.reference)]
        valid &= (published & torch.tensor(aligned).view_as(published)).unsqueeze(-1)
        self.draft_rows += int(valid.sum())
        self.draft_matches += int(matches[valid].sum())

    def draft_result(self) -> dict | None:
        if not self.draft_rows:
            return None
        overlap = self.draft_matches / (DRAFT_K * self.draft_rows)
        return {"k": DRAFT_K, "rows": self.draft_rows, "overlap": overlap, "warning": overlap < 0.9}

    def result(self, *, certified: bool = False) -> dict[str, Any]:
        """Count EOS as a compared ID. A short identical prefix alone cannot pass."""
        requests = []
        # A legacy record can prove equality without storing a second copy of the IDs.
        for index, ref in enumerate(self.reference):
            required = len(ref) if ref and ref[-1] in self.eos else TOKEN_LIMIT
            length = len(ref) if certified else len(self.actual[index])
            mismatches = [] if certified else [
                i for i, (a, b) in enumerate(zip(self.actual[index], ref), 1) if a != b
            ]
            compared = min(length, len(ref))
            requests.append({
                "rank": index // self.width, "request": index % self.width,
                "actual_tokens": length, "reference_tokens": len(ref),
                "required_tokens": required, "matched_tokens": compared - len(mismatches),
                "first_mismatch": mismatches[0] if mismatches else None,
                "passed": not mismatches and length == len(ref) == required,
            })
        return {
            "source": "verified_step_equalities" if certified else "live_accepted_ids",
            "limit": TOKEN_LIMIT, "requests": requests,
            "total_requests": len(requests), "passed_requests": sum(r["passed"] for r in requests),
            "matched_tokens": sum(r["matched_tokens"] for r in requests),
            "required_tokens": sum(r["required_tokens"] for r in requests),
            "passed": all(r["passed"] for r in requests),
        }


def _certify_legacy(acc: dict, snapshot: Path, model: Path) -> TokenCheck:
    """Recover prefix coverage only when every recorded count and ID was exactly equal."""
    from scripts.v41_dspark_eval.serving_dump import load_reference_trace

    manifest = load_json(snapshot / "manifest.json")
    geometry = manifest["pool_geometry"]
    expected = {
        "snapshot_id": manifest["snapshot_id"], "engram_hash_identity": manifest["engram_hash_identity"],
        "checkpoint_identity": checkpoint_identity(model),
        "model_source_identity": manifest["dump_config"]["model_source_identity"],
        "prompt_tokens": geometry["prompt_tokens"], "dump_seq_lens": geometry["dump_seq_lens"],
        "requests_per_rank": geometry["requests_per_rank"],
        "global_active_requests": geometry["requests_per_rank"] * WORLD_SIZE,
    }
    if manifest["dump_config"]["checkpoint_identity"] != expected["checkpoint_identity"]:
        raise ValueError("The reference snapshot belongs to a different checkpoint")
    for key, value in expected.items():
        if not value or acc.get(key) != value:
            raise ValueError(f"Cannot certify saved tokens with a different {key}")
    steps = load_reference_trace(snapshot, manifest)["steps"]
    records = acc.get("steps") or []
    if not records or len(records) != acc["verified_steps"] or len(records) > len(steps):
        raise ValueError("Missing per-step token evidence")
    width = geometry["requests_per_rank"]
    check = TokenCheck(width, load_json(model / "config.json")["eos_token_id"])
    state_proven = all(r.get("post_state_exact") is True and r.get("committed_exact") is True for r in records)
    for index, record in enumerate(records):
        if (record.get("step") != index or record.get("accepted_ids_exact") is not True
                or record.get("accepted_counts_exact") is not True):
            raise ValueError(f"Insufficient token equality evidence at step {index}")
        output = steps[index]["outputs"]
        counts = output["accepted_counts"][:, :width]
        if round(counts.float().mean().item(), 4) != record.get("mean_accepted_tokens"):
            raise ValueError(f"Reference acceptance disagrees with saved step {index}")
        check.append(check.reference, output["accepted_ids"][:, :width], counts)
        if state_proven:
            check.compare_drafts(steps[index]["post_state"], output["committed"])
    return check


def select_accuracy(acc: dict, mode: str, snapshot: Path | None = None, model: Path | None = None) -> dict:
    """Select the exit status independently of the step-level developer diagnostics."""
    result = dict(acc, accuracy_mode=mode)
    if acc.get("accuracy_mode") != "token":
        result.setdefault("strict_passed", acc["passed"])
    if mode == "strict":
        if "strict_passed" not in result:
            raise ValueError("Switching a token summary to strict mode requires the raw accuracy_result.json")
        result["passed"] = result["strict_passed"]
    elif mode == "token":
        if not result.get("token_check"):
            if snapshot is None or model is None:
                raise ValueError("Legacy token reports require the original --snapshot-dir and model checkpoint")
            check = _certify_legacy(acc, snapshot, model)
            result["token_check"] = check.result(certified=True)
            result["mtp_draft_topk"] = check.draft_result()
        result["passed"] = result["token_check"]["passed"]
    else:
        raise ValueError(f"Unknown accuracy mode {mode}")
    return result
