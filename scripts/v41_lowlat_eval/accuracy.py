# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Non-timed natural-accept greedy replay and UTF-8 text verification for TP8 lowlat."""

from __future__ import annotations

from contextlib import ExitStack
import codecs
from functools import lru_cache
import json
from pathlib import Path
import shutil

import torch

from .metrics import capture_trace
from .program import rank_arrays
from .scenario import TP, WIDTH
from .session import (
    _FEEDBACK,
    _allocate,
    _case_calendar,
    _dispatch_args,
    _engram,
    _read_step,
    _resident_outputs,
    _step_buffers,
    _upload,
)
from .snapshot import update_inputs
from .validation import compare_tokens, reference_prefix, verify_step

ACCURACY_FORMAT = "v41_lowlat_accuracy_v1"
DEFAULT_MIN_TOKENS = 64


def _byte_level_unicode_to_byte() -> dict[str, int]:
    """Standard GPT-2 / HuggingFace ByteLevel BPE unicode-char -> raw byte map."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_U2B = _byte_level_unicode_to_byte()


@lru_cache(maxsize=4)
def _load_vocab(tokenizer_json: str) -> tuple[dict[int, str], set[int]]:
    data = json.loads(Path(tokenizer_json).read_text(encoding="utf-8"))
    vocab = data.get("model", {}).get("vocab", {})
    id2tok = {int(idx): tok for tok, idx in vocab.items()}
    special = set()
    for item in data.get("added_tokens", []):
        tid = int(item["id"])
        id2tok[tid] = item["content"]
        if item.get("special"):
            special.add(tid)
    return id2tok, special


def decode_tokens(checkpoint: Path, token_ids: list[int], *, skip_special_tokens: bool = False) -> tuple[str, bool]:
    """Decode ByteLevel BPE token IDs using stdlib only; return (text, strict_utf8_valid)."""
    tok_path = Path(checkpoint) / "tokenizer.json"
    if not tok_path.is_file():
        raise FileNotFoundError(f"Missing tokenizer.json in checkpoint {checkpoint}")
    id2tok, special = _load_vocab(str(tok_path.resolve()))
    raw = bytearray()
    for tid in token_ids:
        i = int(tid)
        if skip_special_tokens and i in special:
            continue
        piece = id2tok.get(i)
        if piece is None:
            raise ValueError(f"Token ID {i} missing from {tok_path}")
        if i in special or not all(ch in _U2B for ch in piece):
            raw.extend(piece.encode("utf-8"))
        else:
            raw.extend(_U2B[ch] for ch in piece)
    try:
        return bytes(raw).decode("utf-8", errors="strict"), True
    except UnicodeDecodeError:
        # Stopping right at --min-tokens can split the final multi-byte UTF-8 character across two BPE tokens.
        try:
            text = codecs.getincrementaldecoder("utf-8")("strict").decode(bytes(raw), final=False)
            return text, True
        except UnicodeDecodeError:
            return bytes(raw).decode("utf-8", errors="replace"), False


def _eos_token_id(checkpoint: Path, explicit: int | None) -> int | None:
    if explicit is not None:
        return int(explicit)
    cfg_path = Path(checkpoint) / "config.json"
    if not cfg_path.is_file():
        return None
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    eos = cfg.get("eos_token_id", cfg.get("text_config", {}).get("eos_token_id"))
    if isinstance(eos, list):
        return int(eos[0]) if eos else None
    return int(eos) if eos is not None else None


def _decode_natural(model, worker, compiled, config, buffers, host, data, *, min_tokens: int, eos_token_id: int | None):
    """Run non-timed greedy natural-accept decode until min_tokens or EOS."""
    inputs = data["tensors"]
    meta = data["metadata"]
    args = _dispatch_args(worker, compiled, buffers)
    history: list[int] = []
    counts: list[int] = []
    anchor = int(meta["anchor"])
    limit = int(meta["limit"])
    generation = int(inputs["generations"].flatten()[0])
    previous = inputs["state_tokens"].reshape(-1, WIDTH)[0].clone()
    width = int(inputs["state_meta"].reshape(-1, model.REJECTION_STATE_META_WIDTH)[0, 4]) + 1
    eos_reached = False
    eos_position = None
    max_steps = max(min_tokens + 4, int(meta.get("steps", min_tokens + 4)))

    for step in range(max_steps):
        if len(history) >= min_tokens or eos_reached or anchor + width > limit:
            break
        worker.run(compiled, *args, config=config)
        outputs = _read_step(worker, buffers, host, full=True)
        accepted = verify_step(
            outputs, anchor=anchor, generation=generation, limit=limit, previous=previous,
            width=width, vocab=model.VOCAB, greedy=True, accept=None, eos_token_id=eos_token_id,
        )
        previous = outputs["state_tokens"][0, 0].clone()
        counts.append(len(accepted))
        if eos_token_id is not None and eos_token_id in accepted:
            cut = accepted.index(eos_token_id)
            history.extend(accepted[:cut + 1])
            eos_reached = True
            eos_position = len(history) - 1
        else:
            history.extend(accepted)
        anchor += len(accepted)
        print(
            f"[Accuracy] Step {step + 1} · anchor {anchor} · +{len(accepted)} -> {len(history)} tokens"
            + (" (EOS)" if eos_reached else ""),
            flush=True,
        )
        if eos_reached or len(history) >= min_tokens:
            break
        width = WIDTH
        updated = update_inputs(data, accepted=accepted, state_tokens=previous, anchor=anchor)
        if "engram_token_map" in inputs:
            start = model.STATE_ENGRAM_HISTORY_START
            tail = outputs["state_meta"][:, 0, start:start + len(data["history"])]
            if not tail.eq(tail.new_tensor(data["history"])).all():
                raise ValueError(f"Invalid Engram history at position {anchor}")
        for name, value in updated.items():
            host[name].copy_(value)
            for rank, shard in enumerate(buffers[name].shards):
                worker.copy_to(shard.data_ptr, host[name][rank].data_ptr(), shard.nbytes, worker_id=rank)

    if not eos_reached and len(history) < min_tokens:
        raise ValueError(
            f"Generated only {len(history)} tokens before hitting limit={limit} (requested {min_tokens})"
        )
    steady = counts[1:]
    reference = None
    expected = data.get("expected")
    if expected is None and data.get("reference_tokens") and float(meta.get("snapshot_temperature", 1.0)) < 1e-5:
        expected = data["reference_tokens"]
    if expected:
        ref = reference_prefix(expected, min(min_tokens, len(expected)), eos_token_id)
        reference = compare_tokens(history, ref)
    return {
        "steps": len(counts),
        "accepted_counts": counts,
        "accepted_tokens": len(history),
        "mean_accepted": round(len(history) / max(1, len(counts)), 3),
        "steady_mean_accepted": round(sum(steady) / len(steady), 3) if steady else 0.0,
        "final_anchor": anchor,
        "eos_token_id": eos_token_id,
        "eos_reached": eos_reached,
        "eos_position": eos_position,
        "state_checks": "every_step",
        "state_checks_passed": True,
        "token_ids": history,
        "reference": reference,
    }


def run_natural_accuracy(
    model, compiled, config, cases, pack, checkpoint: Path, trace: Path, *,
    min_tokens: int = DEFAULT_MIN_TOKENS, eos_token_id: int | None = None,
) -> list[dict]:
    """Run non-timed greedy natural-accept accuracy replay across prepared cases."""
    from golden.runner import _l3_pure_out_names
    from scripts.v41_dspark_eval.runtime import prepare_persistent

    devices = tuple(config.distributed_config.device_ids)
    if len(devices) != TP or pack is None:
        raise ValueError("TP8 and a verified real weight pack are required")
    eos = _eos_token_id(checkpoint, eos_token_id)
    external = model.ENGRAM_STORAGE == "device"
    if not external:
        needed = 2 * model.ENGRAM_SHARD_ROWS * (256 + 8) * len(devices)
        if Path("/dev/shm").is_dir() and shutil.disk_usage("/dev/shm").free < needed:
            raise RuntimeError("Insufficient shared memory for host Engram. Prepare with --engram-storage device")

    outputs = _l3_pure_out_names(compiled)
    aliases, names = pack.aliases, pack.names
    arrays = rank_arrays(model.ENGRAM_STORAGE)
    host_feedback = outputs.intersection(_FEEDBACK) if arrays else set()
    if arrays:
        outputs = outputs | _resident_outputs(model.decode_fwd_lowlat)
        if not set(_FEEDBACK).issubset(outputs):
            raise ValueError("Decode feedback must be produced by the current step")

    records = []
    with capture_trace(trace), ExitStack() as stack:
        sources = stack.enter_context(pack.window_sources()) if not external else None
        first, specs = cases[0]
        host_domain = not external and "engram_token_map" in first["tensors"]
        host = _step_buffers(specs)
        if arrays:
            host.update(_step_buffers(specs, ("first_query_positions",)))
        inherited = tuple(host.values()) + pack.inherited_host_tensors()
        worker = stack.enter_context(prepare_persistent(
            compiled, config, window_sources=None if host_domain else sources, inherited_host_tensors=inherited,
        ))
        shared = _engram(stack, worker, checkpoint, first) if external else {}
        if host_domain:
            from pypto.runtime import DomainBufferSpec

            sources["engram_scales"] = sources.pop("engram_scale")
            buffers = [DomainBufferSpec(name, (2 * model.ENGRAM_SHARD_ROWS, width), torch.uint8)
                       for name, width in (("engram_scales", 8), ("engram_payload", 256))]
            domain = worker.create_comm_domain(members=tuple(range(TP)), buffers=buffers, memory_source="host",
                                               workspace_engines=(), window_sources=sources)
            stack.callback(domain.release)
            shared = {buf.name: domain.tensor(buf.name) for buf in buffers}
        weights = [spec for spec in specs if spec.name in names and spec.name not in aliases]
        shared.update(_allocate(stack, worker, weights))
        print(f"Uploading {len(weights)} resident weight tensors for TP{len(devices)} (accuracy)", flush=True)
        pack.upload(worker, shared)
        for name, target in aliases.items():
            shared[name] = shared[target]

        for source, case_specs in cases:
            # Clone inputs & force greedy (temperature=0.0, top_p=1.0, seed=0), keeping source temperature for reference gating
            snapshot_temp = float(source["metadata"].get("temperature", 0.0))
            data = {
                **source,
                "history": list(source["history"]),
                "metadata": {
                    **source["metadata"],
                    "snapshot_temperature": snapshot_temp,
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "seed": 0,
                },
                "tensors": {k: v.clone() for k, v in source["tensors"].items()},
            }
            data["tensors"]["sampling_temperatures"].fill_(0.0)
            data["tensors"]["sampling_top_ps"].fill_(1.0)
            data["tensors"]["sampling_seeds"].fill_(0)
            print(f"[Accuracy] Restoring single request at position {data['metadata']['anchor']}", flush=True)
            with ExitStack() as local:
                dynamic = [spec for spec in case_specs if spec.name not in shared and spec.name not in host_feedback]
                buffers = {**shared, **_allocate(local, worker, dynamic)}
                if arrays:
                    buffers.update((name, host[name]) for name in host_feedback)
                for spec in dynamic:
                    if spec.name in outputs:
                        continue
                    _upload(worker, buffers[spec.name], data["tensors"][spec.name].expand(*spec.shape))
                with _case_calendar(worker, case_specs):
                    result = _decode_natural(
                        model, worker, compiled, config, buffers, host, data,
                        min_tokens=min_tokens, eos_token_id=eos,
                    )
            text, utf8_valid = decode_tokens(checkpoint, result["token_ids"], skip_special_tokens=False)
            text_clean, _ = decode_tokens(checkpoint, result["token_ids"], skip_special_tokens=True)
            ref_ok = True if result["reference"] is None else bool(result["reference"]["passed"])
            passed = bool(result["state_checks_passed"] and utf8_valid and (bool(text_clean.strip()) or result["eos_reached"]) and ref_ok)
            records.append({
                **data["metadata"],
                **result,
                "min_tokens": min_tokens,
                "decoded_text": text,
                "decoded_text_clean": text_clean,
                "utf8_valid": utf8_valid,
                "passed": passed,
            })
    return records


def write_accuracy_report(output: Path, records: list[dict], lang: str = "zh") -> None:
    """Write accuracy.json and human-readable accuracy.md with decoded natural language output."""
    output.mkdir(parents=True, exist_ok=True)
    (output / "accuracy.json").write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    zh = lang != "en"
    lines = [
        "# DeepSeek V4.1 Flash · 低时延自然语言精度验证" if zh else "# DeepSeek V4.1 Flash · Lowlat Natural-Language Accuracy",
        "",
        "非计时贪心回放（`temperature=0.0`，关闭 `latency_replay` / 强制提交，走真实自然接受路径）。"
        if zh else "Non-timed greedy replay (`temperature=0.0`, `latency_replay=False`, natural rejection sampling).",
        "",
        "| 编号 | 上下文 | 步数 | 接受 token | 稳态均接受 | EOS | 状态检查 | 参考比对 | UTF-8 | 结论 |"
        if zh else "| Case | Context | Steps | Tokens | Steady accept | EOS | State checks | Reference | UTF-8 | Status |",
        "|---:|---:|---:|---:|---:|---|---|---|---|---|",
    ]
    for i, r in enumerate(records, 1):
        ref = r.get("reference")
        ref_str = "—" if ref is None else f"{ref['matched']}/{ref['required']} ({'PASS' if ref['passed'] else 'FAIL'})"
        eos_str = f"Yes@{r['eos_position']}" if r["eos_reached"] else "No"
        lines.append(
            f"| {i} | {r['prompt_tokens']} | {r['steps']} | {r['accepted_tokens']} | "
            f"{r['steady_mean_accepted']:.3f} | {eos_str} | {'PASS' if r['state_checks_passed'] else 'FAIL'} | "
            f"{ref_str} | {'PASS' if r['utf8_valid'] else 'FAIL'} | {'PASS' if r['passed'] else 'FAIL'} |"
        )
    for i, r in enumerate(records, 1):
        lines.extend([
            "",
            f"## Case {i} · {r['prompt_tokens']} tokens (`anchor {r['anchor']} -> {r['final_anchor']}`)",
            "",
            f"- **accepted_counts**: `{r['accepted_counts']}`",
            f"- **token_ids ({len(r['token_ids'])})**: `{r['token_ids']}`",
            "",
            "### 解码文本" if zh else "### Decoded text",
            "",
            "```text",
            r["decoded_text"],
            "```",
        ])
    (output / "accuracy.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
