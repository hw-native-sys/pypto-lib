# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Compare captured lowlat anchor states and reconstruct first-mismatch logits on CPU."""

import argparse
import json
from pathlib import Path

import torch

from . import program
from .weights import WeightPack


def _hidden_metrics(actual, reference):
    """Compare the same anchor's three residual means, concatenated in layer order."""
    if (actual.shape != reference.shape or actual.dtype != torch.bfloat16
            or reference.dtype != torch.bfloat16 or actual.ndim != 1 or actual.numel() % 3):
        raise ValueError("Expected two BF16 vectors with three equal capture slices")
    x, y = actual.double().view(3, -1), reference.double().view(3, -1)

    def compare(a, b):
        left, right = a.norm(), b.norm()
        if not (torch.isfinite(left) and torch.isfinite(right) and left > 0 and right > 0):
            raise ValueError("Invalid anchor hidden state")
        return {"cosine": float((a * b).sum() / (left * right)), "relative_l2": float((a - b).norm() / right)}

    return {**compare(x, y), "slices": [compare(a, b) for a, b in zip(x, y, strict=True)]}


def _lm_logits(hidden, shards):
    """Match lowlat golden_logits, materializing one BF16 NZ vocabulary shard at a time."""
    _, width, vocab = shards.shape
    if width % 16 or vocab % 16 or hidden.shape[1] != width or shards.dtype != torch.bfloat16:
        raise ValueError("Unexpected LM head geometry")
    scores = []
    for packed in shards:
        nz = packed.view(vocab // 16, width // 16, 16, 16)
        weight = nz.movedim(0, 2).reshape(width, vocab)
        scores.append((hidden.float() @ weight.float()).bfloat16().float())
    return torch.cat(scores, dim=1)


def _margin(logits, selected, reference):
    if any(type(i) is not int or not 0 <= i < logits.numel() for i in (selected, reference)):
        raise ValueError("Invalid mismatch candidate")
    if selected == reference or not torch.isfinite(logits).all():
        raise ValueError("Expected divergent IDs and finite logits")
    first, second = logits.topk(2).values
    return {
        "selected_rank": 1 + int((logits > logits[selected]).sum()),
        "reference_rank": 1 + int((logits > logits[reference]).sum()),
        "cpu_greedy_agrees": int(logits.argmax()) == selected,
        "top_gap": float(first - second), "top_ties": int((logits == first).sum()),
        "reference_gap": float(first - logits[reference]),
    }


def _reference_row(record, capture, manifest, state, host, trace):
    """Locate the request per step by its slot and generation, then select its anchor row."""
    rank, request = record["rank"], record["request"]
    geometry, config = manifest["pool_geometry"], manifest["dump_config"]
    if (manifest["snapshot_id"] != record["snapshot_id"] or manifest["world_size"] != 8
            or config["checkpoint_identity"] != record["checkpoint_identity"]
            or config["model_source_identity"] != record["model_source_identity"]
            or manifest["engram_hash_identity"] != record["engram_hash_identity"]
            or geometry["prompt_tokens"] != record["prompt_tokens"]
            or not 0 <= rank < 8 or not 0 <= request < geometry["requests_per_rank"]):
        raise ValueError("Reference snapshot does not match this result")
    slot = int(host["slot_ids"][rank, request])
    generation = int(host["generations"][rank, request])
    if not 0 <= slot < state["state_meta"].shape[1]:
        raise ValueError("Invalid source slot")
    header = state["state_meta"][rank, slot, :4].tolist()
    if header != [1, generation, record["anchor"], record["anchor"]]:
        raise ValueError("Snapshot anchor or generation changed")
    offset = capture["offset"]
    for step in trace["steps"]:
        inputs, outputs = step["inputs"], step["outputs"]
        positions = (inputs["slot_ids"][rank] == slot).nonzero().flatten()
        if len(positions) != 1 or int(inputs["generations"][rank, positions.item()]) != generation:
            raise ValueError("Trace lost the selected request")
        row = positions.item()
        ids = outputs["accepted_ids"][rank, row]
        if step["step"] == 0:
            # The throughput trace lays out four target rows per request including the anchor.
            anchor = outputs["target_hidden_padded"][rank, row * len(ids)]
            if offset is None:
                return anchor
        count = int(outputs["accepted_counts"][rank, row])
        if not 1 <= count <= len(ids):
            raise ValueError("Invalid serving acceptance count")
        if offset < count:
            if int(ids[offset]) != capture["reference_id"]:
                raise ValueError("Captured mismatch does not match the reference stream")
            return anchor
        offset -= count
    raise ValueError("Missing reference token for the captured mismatch")


def _check_case(plan, record, capture):
    index = record["case_index"]
    if (record["format"] != "v41_lowlat_v1" or record["stage"] not in ("run", "accuracy")
            or type(index) is not int or not 0 <= index < len(plan["cases"]) or record["temperature"] != 0):
        raise ValueError("Expected an accuracy result from the supplied plan")
    case = plan["cases"][index]
    for source, fields in (
        (plan, ("mode", "tp", "model_revision", "build_id", "weight_id", "engram_storage", "checkpoint_identity")),
        (case, ("snapshot_id", "rank", "request", "anchor", "model_source_identity", "engram_hash_identity")),
    ):
        if any(record[key] != source[key] for key in fields):
            raise ValueError("Result and prepared plan disagree")
    for key in ("case_index", "snapshot_id", "rank", "request"):
        if capture.get(key) != record[key]:
            raise ValueError("Diagnostic captures are out of order")
    offset = capture["offset"]
    if offset != record["accuracy"]["first_mismatch"] or (
        offset is not None and (type(offset) is not int or not 0 <= offset < sum(record["accepted_counts"]))
    ):
        raise ValueError("Unexpected first-mismatch offset")


def _analyze(plan, records, captures, snapshots, pack, head_norm):
    from scripts.v41_dspark_eval.data_io import load_snapshot_metadata
    from scripts.v41_dspark_eval.serving_dump import load_reference_trace

    if not records or not isinstance(captures, list) or len(records) != len(captures):
        raise ValueError("Expected one diagnostic capture per result")
    rows, mismatches = [], []
    current = None
    for index, (record, capture) in enumerate(zip(records, captures, strict=True)):
        _check_case(plan, record, capture)
        source = record["snapshot_id"]
        if source not in snapshots:
            raise ValueError("Missing --snapshot-dir for a selected request")
        if source != current:
            manifest, state, host = load_snapshot_metadata(snapshots[source])
            trace = load_reference_trace(snapshots[source], manifest)
            current = source
        ref = _reference_row(record, capture, manifest, state, host, trace)
        info = _hidden_metrics(capture["first_hidden"], ref)
        rows.append({"case": record["case_index"], "source_rank": record["rank"], "request": record["request"],
                     "anchor": record["anchor"], "first_hidden": info, "offset": capture["offset"]})
        if capture["offset"] is not None:
            mismatches.append(index)
    if mismatches:
        residual = torch.stack([captures[i]["x_hc"] for i in mismatches])
        mix = torch.stack([captures[i]["pre_mix"] for i in mismatches])
        norm = pack.tensor("final_norm_weight")[0]
        if (residual.shape != (len(mismatches), 4, norm.numel()) or mix.shape != residual.shape[:2]
                or residual.dtype != torch.float32 or mix.dtype != torch.float32):
            raise ValueError("Unexpected final residual or pre-mix")
        hidden = head_norm(residual, mix, norm)
        logits = _lm_logits(hidden, pack.tensor("lm_head_weight"))
        for i, row in zip(mismatches, logits, strict=True):
            rows[i]["logits"] = _margin(row, captures[i]["selected_id"], captures[i]["reference_id"])
    return rows


def _markdown(rows):
    lines = [
        "# DeepSeek V4.1 Flash TP8 · CPU diagnostics", "",
        "Hidden-state comparisons use the first anchor only. Relative L2 uses the serving norm. "
        "Offsets count accepted tokens from zero, including warmup. A dash indicates no captured mismatch.", "",
        "| Case | Source rank | Request | Cosine | Relative L2 | Offset | Selected rank | Reference rank | "
        "Top gap | Tied at top | Reference gap | CPU agrees |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        info = row["first_hidden"]
        details = "– | – | – | – | – | – | –"
        if "logits" in row:
            scores = row["logits"]
            details = (f"{row['offset']} | {scores['selected_rank']} | {scores['reference_rank']} | "
                       f"{scores['top_gap']:.5g} | {scores['top_ties']} | {scores['reference_gap']:.5g} | "
                       f"{'yes' if scores['cpu_greedy_agrees'] else 'no'}")
        lines.append(f"| {row['case']} | {row['source_rank']} | {row['request']} | "
                     f"{info['cosine']:.6f} | {info['relative_l2']:.6f} | {details} |")
    lines.extend([
        "", "CPU reconstruction uses the lowlat residuals, final normalization and BF16-rounded vocabulary "
        "projection. Equal scores share a rank. CPU agreement checks the smallest ID at the maximum. "
        "Gaps are measured from the highest reconstructed score to the second and to the reference score.",
        "", "The serving trace omits final target logits. CPU and device rounding can differ. "
        "These diagnostics cannot identify the cause of a difference or change the token comparison.", "",
    ])
    return "\n".join(lines)


@torch.inference_mode()
def diagnose(workdir, result_dir, snapshot_dirs):
    from scripts.v41_dspark_eval.data_io import checkpoint_identity, load_json

    plan = load_json(workdir / "plan.json")
    if plan["format"] != "v41_lowlat_plan_v1" or plan["tp"] != 8 or plan["mode"] != "real":
        raise ValueError("Expected a real TP8 plan")
    model = program.load_entry(8, "real", plan["engram_storage"])
    from models.deepseek_v4_1_flash_lowlat.hc import golden_hc_head_norm

    checkpoint = Path(plan["checkpoint"])
    pack = WeightPack(Path(plan["weights_dir"]), checkpoint, model.build_tensor_specs())
    if pack.identity != plan["weight_id"] or checkpoint_identity(checkpoint) != plan["checkpoint_identity"]:
        raise ValueError("Changed checkpoint or TP8 weight pack")
    snapshots = {}
    for path in snapshot_dirs:
        source = load_json(path / "manifest.json")["snapshot_id"]
        if source in snapshots:
            raise ValueError("Duplicate serving snapshot")
        snapshots[source] = path
    records = load_json(result_dir / "results.json")
    captures = torch.load(result_dir / "diagnostics.pt", map_location="cpu", weights_only=True)
    rows = _analyze(plan, records, captures, snapshots, pack, golden_hc_head_norm)
    result = {"format": "v41_lowlat_diagnostics_v1", "cases": rows}
    (result_dir / "diagnostics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    report = _markdown(rows)
    (result_dir / "diagnostics.md").write_text(report, encoding="utf-8")
    print(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--workdir", required=True, type=Path)
    parser.add_argument("--result-dir", required=True, type=Path)
    parser.add_argument("--snapshot-dir", required=True, action="append", type=Path)
    args = parser.parse_args()
    diagnose(args.workdir, args.result_dir, args.snapshot_dir)


if __name__ == "__main__":
    main()
