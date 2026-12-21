# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Keep TP weights and communication windows resident across single-request decode steps."""

from __future__ import annotations

from contextlib import ExitStack
import hashlib
import shutil
from pathlib import Path

import torch

from .metrics import attach_samples, capture_trace, parse_trace
from .scenario import TP, WIDTH, check_counts
from .snapshot import update_inputs
from .validation import compare_tokens, verify_step

_READBACK = ("accepted_ids", "accepted_counts", "active_widths", "last_sampled", "draft_ids", "confidences",
             "committed", "state_tokens")


def _engram(stack, worker, checkpoint, data):
    from scripts.v41_dspark_eval import data_io

    tensors = data["engram"]
    mapping = tensors["engram_token_map"]
    pad = data_io.ENGRAM_PAD_TOKEN_ID
    rows = (data_io.ENGRAM_TABLE_ROWS + 7) // 8
    tables = data_io.EngramHashTables(
        "device-full", rows * 8, 8, rows, pad, int(mapping[pad]), mapping,
        tensors["engram_multipliers"], tensors["engram_primes"], tensors["engram_offsets"],
    )
    scales, payload, _ = stack.enter_context(data_io.open_engram_domain(worker, checkpoint, tables))
    return {"engram_scales": scales, "engram_payload": payload}


def _allocate(stack, worker, specs):
    from golden.runner import _alloc_empty_stacked_tensor

    buffers = {}
    for spec in specs:
        buf = _alloc_empty_stacked_tensor(worker, spec)
        stack.callback(worker.free_stacked_tensor, buf)
        buffers[spec.name] = buf
    return buffers


def _upload(worker, target, value):
    from scripts.v41_dspark_eval.data_io import copy_cpu_to_stacked

    if tuple(value.shape) != tuple(target.full_shape) or value.dtype != target.dtype:
        raise ValueError(f"Host input {value.shape} {value.dtype} disagrees with device allocation")
    copy_cpu_to_stacked(value, target, worker)


def _step_buffers(specs):
    """Register these small transfers once before the chip workers fork."""
    names = {*_READBACK, "state_meta", "engram_ids", "sampling_positions"}
    return {spec.name: torch.empty(spec.shape, dtype=spec.dtype).share_memory_()
            for spec in specs if spec.name in names}


def _read_step(worker, buffers, host, full):
    for name in _READBACK:
        worker.copy_stacked_from(buffers[name], host[name])
    out = {name: host[name] for name in _READBACK}
    # Read only the fixed header between the first and last probability checks.
    meta = buffers["state_meta"]
    if full:
        worker.copy_stacked_from(meta, host["state_meta"])
        out["state_meta"] = host["state_meta"]
    else:
        header = host["state_meta"][..., :16]
        for rank, shard in enumerate(meta.shards):
            worker.copy_from(header[rank].data_ptr(), shard.data_ptr, header[rank].nbytes, worker_id=rank)
        out["state_meta"] = header
    return out


def _step_digest(outputs, count):
    """Hash only defined values after cross-rank validation."""
    digest = hashlib.sha256()
    for tensor in (outputs["accepted_ids"][0, 0, :count], outputs["state_tokens"][0], outputs["confidences"][0],
                   outputs["state_meta"][0, 0, :6], outputs["state_meta"][0, 0, 16:]):
        digest.update(tensor.contiguous().numpy().tobytes())
    return digest.hexdigest()


def _capture_diagnostic(diag, worker, buffers, offset, accepted, expected):
    """Retain just one anchor and the first differing live target row for CPU analysis."""
    def row(name, index):
        tensor = buffers[name]
        out = torch.empty(tensor.full_shape[2:], dtype=tensor.dtype)
        if index < 0 or index >= tensor.full_shape[1]:
            raise ValueError("Row outside the target output")
        worker.copy_from(out.data_ptr(), tensor.shards[0].data_ptr, out.nbytes,
                         src_offset=index * out.nbytes, worker_id=0)
        return out

    if offset == 0:
        diag.update(first_hidden=row("target_hidden_padded", 0), offset=None)
    if diag["offset"] is None:
        for i, (actual, ref) in enumerate(zip(accepted, expected[offset:])):
            if actual != ref:
                diag.update(offset=offset + i, selected_id=actual, reference_id=ref,
                            x_hc=row("x_hc", i), pre_mix=row("pre_mix", i))
                break


def _case_calendar(worker, specs):
    from scripts.v41_dspark_eval.runtime import dispatch_calendar

    layout = tuple((s.name, tuple(s.shape), str(s.dtype)) for s in specs)
    return dispatch_calendar(worker, layout)


def _decode(model, worker, compiled, config, buffers, host, data, diag):
    from golden.runner import _strip_ssa_suffix

    inputs = data["tensors"]
    meta = data["metadata"]
    args = tuple(buffers[_strip_ssa_suffix(param.name)] for param in compiled._get_metadata()[0])
    history = []
    digests = []
    counts = []
    anchor = meta["anchor"]
    generation = int(inputs["generations"].flatten()[0])
    previous = inputs["state_tokens"].reshape(-1, WIDTH)[0].clone()
    width = int(inputs["state_meta"].reshape(-1, model.REJECTION_STATE_META_WIDTH)[0, 4]) + 1
    steps = meta["steps"]
    for index in range(steps):
        worker.run(compiled, *args, config=config)
        full = index == 0 or index == steps - 1
        outputs = _read_step(worker, buffers, host, full)
        accepted = verify_step(
            outputs, anchor=anchor, generation=generation, limit=meta["limit"], previous=previous,
            width=width, vocab=model.VOCAB, greedy=meta["temperature"] < 1e-5,
        )
        previous = outputs["state_tokens"][0, 0].clone()
        width = WIDTH
        counts.append(len(accepted))
        digests.append(_step_digest(outputs, len(accepted)))
        if diag is not None:
            _capture_diagnostic(diag, worker, buffers, len(history), accepted, data["expected"])
        history.extend(accepted)
        anchor += len(accepted)
        if full or (index + 1) % 20 == 0:
            print(f"Step {index + 1}/{steps} · anchor {anchor} · accepted {len(history)} tokens", flush=True)
        if index + 1 < steps or "engram_token_map" in inputs:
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

    check_counts(counts, meta["warmup"], meta["rounds"])
    return {
        "accepted_counts": counts, "final_anchor": anchor, "step_digests": digests,
        "accuracy": compare_tokens(history, data["expected"]) if data.get("expected") else None,
    }


def run_cases(model, compiled, config, cases, pack, checkpoint, trace: Path, *, check_replay=False, diagnostics=None):
    """Use one worker for the sweep. Each case restores all its own KV, state and inputs."""
    from golden.runner import _l3_pure_out_names
    from scripts.v41_dspark_eval.runtime import prepare_persistent

    devices = tuple(config.distributed_config.device_ids)
    if len(devices) != TP or pack is None:
        raise ValueError("TP8 and a verified real weight pack are required")
    external = model.ENGRAM_STORAGE == "device"
    if not external:
        needed = 2 * model.ENGRAM_SHARD_ROWS * (256 + 8) * len(devices)
        if Path("/dev/shm").is_dir() and shutil.disk_usage("/dev/shm").free < needed:
            raise RuntimeError("Insufficient shared memory for host Engram. Prepare with --engram-storage device")

    outputs = _l3_pure_out_names(compiled)
    aliases = pack.aliases
    names = pack.names
    records = []
    with capture_trace(trace), ExitStack() as stack:
        sources = None
        if not external:
            window = pack.window_sources()
            sources = stack.enter_context(window)
        first, specs = cases[0]
        host_domain = not external and "engram_token_map" in first["tensors"]
        host = _step_buffers(specs)
        inherited = tuple(host.values())
        inherited += pack.inherited_host_tensors()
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
        print(f"Uploading {len(weights)} resident weight tensors for TP{len(devices)}", flush=True)
        pack.upload(worker, shared)
        for name, target in aliases.items():
            shared[name] = shared[target]

        for case_index, (source, specs) in enumerate(cases * (2 if check_replay else 1)):
            # The next step replaces history and the two input tensors. Keep the prepared snapshot pristine.
            data = {**source, "tensors": dict(source["tensors"])}
            diag = None
            if diagnostics is not None and case_index < len(cases):
                diag = {k: data["metadata"][k] for k in ("case_index", "snapshot_id", "rank", "request")}
                diagnostics.append(diag)
            print(f"Restoring single request at position {data['metadata']['anchor']}", flush=True)
            with ExitStack() as case:
                dynamic = [spec for spec in specs if spec.name not in shared]
                buffers = {**shared, **_allocate(case, worker, dynamic)}
                for spec in dynamic:
                    if spec.name in outputs:
                        continue
                    value = data["tensors"][spec.name].expand(*spec.shape)
                    _upload(worker, buffers[spec.name], value)
                with _case_calendar(worker, specs):
                    checked = _decode(model, worker, compiled, config, buffers, host, data, diag)
                records.append({**data["metadata"], **checked})

    # The trace covers one worker lifetime. Drop each case's own warmup after validating every dispatch.
    total = sum(case["steps"] for case in records)
    attach_samples(records, parse_trace(trace, devices, 0, total))
    if check_replay:
        for original, replay in zip(records[:len(cases)], records[len(cases):], strict=True):
            original["replay_digests"] = replay["step_digests"]
    return records[:len(cases)]
