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
import inspect
import shutil
from pathlib import Path

import torch

from .metrics import attach_samples, capture_trace, parse_trace
from .program import rank_arrays
from .scenario import HOST_FEEDBACK as _FEEDBACK
from .scenario import ACCEPT, STEP_OUTPUTS, TP, WIDTH, check_counts
from .snapshot import update_inputs
from .validation import compare_tokens, verify_feedback, verify_state, verify_step

_READBACK = (*STEP_OUTPUTS, "state_tokens")
_RECURRENT = ("state_tokens", "state_meta")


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


def _step_buffers(specs, names=(*_READBACK, "state_meta", "engram_ids", "sampling_positions")):
    """Register these small transfers once before the chip workers fork."""
    return {spec.name: torch.empty(spec.shape, dtype=spec.dtype).share_memory_()
            for spec in specs if spec.name in names}


def _read_step(worker, buffers, host, full):
    for name in _READBACK:
        if buffers[name] is not host[name]:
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


def _dispatch_args(worker, compiled, buffers):
    """Bind shared feedback rows once per slot, keeping the dense tensors for validation."""
    from golden.runner import _strip_ssa_suffix

    args = []
    for param in compiled._get_metadata()[0]:
        name = _strip_ssa_suffix(param.name)
        value = buffers[name]
        if name in _FEEDBACK and isinstance(value, torch.Tensor) and getattr(param, "array_extent", None) is not None:
            from golden import bind_host_array

            value = bind_host_array(worker, value)
        args.append(value)
    return tuple(args)


def _decode(model, worker, compiled, config, buffers, host, data, diag, *, accept=ACCEPT):
    inputs = data["tensors"]
    meta = data["metadata"]
    args = _dispatch_args(worker, compiled, buffers)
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
        # The restored anchor has one live token. Validate that bootstrap
        # dispatch with natural acceptance, then enforce fixed acceptance on
        # subsequent full-width dispatches.
        bootstrap = accept is not None and width == 1
        accepted = verify_step(
            outputs, anchor=anchor, generation=generation, limit=meta["limit"], previous=previous,
            width=width, vocab=model.VOCAB, greedy=meta["temperature"] < 1e-5,
            accept=None if bootstrap else accept,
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

    check_counts(counts, meta["warmup"], meta["rounds"], accept=accept)
    return {
        "accepted_counts": counts, "final_anchor": anchor, "step_digests": digests,
        "accuracy": compare_tokens(history, data["expected"]) if data.get("expected") else None,
    }


def _decode_feedback(model, worker, compiled, config, buffers, host, data, slots, *, accept=ACCEPT):
    """Save completed feedback before slot reuse and check every step in order."""
    from scripts.v41_dspark_eval.replay import replay_steps

    args = [_dispatch_args(worker, compiled, {**buffers, **slot}) for slot in slots]
    inputs = data["tensors"]
    meta = data["metadata"]
    anchor = meta["anchor"]
    generation = int(inputs["generations"].flatten()[0])
    previous_drafts = inputs["state_tokens"].reshape(-1, WIDTH)[0, 1:]
    width = int(inputs["state_meta"].reshape(-1, model.REJECTION_STATE_META_WIDTH)[0, 4]) + 1
    history = []
    counts = []
    digests = []
    last = meta["steps"] - 1
    # Only the two shared slots are dispatch arguments. The private CPU copy
    # holds 896 bytes per intermediate TP8 step, including non-owner ranks.
    saved = {name: value.new_empty((max(0, last - 1), *value.shape)) for name, value in slots[0].items()}

    def submit(_index, slot):
        return worker.submit(compiled, *args[slot], config=config)

    def check(index, outputs):
        nonlocal anchor, previous_drafts, width
        bootstrap = accept is not None and width == 1
        accepted = verify_feedback(outputs, anchor=anchor, previous_drafts=previous_drafts, width=width,
                                   vocab=model.VOCAB, accept=None if bootstrap else accept)
        count = len(accepted)
        if not outputs["first_query_positions"].eq(anchor + count).all():
            raise ValueError(f"Invalid first query position after {anchor}")
        history.extend(accepted)
        counts.append(count)
        digest = hashlib.sha256()
        for name in _FEEDBACK:
            value = outputs[name]
            if name == "accepted_ids":
                value = value[..., :count]
            digest.update(value.contiguous().numpy().tobytes())

        if index == 0 or index == last:
            # No other dispatch is active at either boundary.
            for name in _RECURRENT:
                worker.copy_stacked_from(buffers[name], host[name])
            full = {**outputs, **host}
            verify_state(full, anchor=anchor, generation=generation, limit=meta["limit"], accepted=accepted,
                         vocab=model.VOCAB, greedy=meta["temperature"] < 1e-5)
            start = model.STATE_ENGRAM_HISTORY_START
            expected = (history[-2::-1] + [data["current_token"]] + data["history"])[:3]
            tail = full["state_meta"][:, 0, start:start + len(expected)]
            if not tail.eq(tail.new_tensor(expected)).all():
                raise ValueError(f"Invalid Engram history at position {anchor + count}")
            digest.update(bytes.fromhex(_step_digest(full, count)))
        digests.append(digest.hexdigest())
        previous_drafts = outputs["draft_ids"][0, 0].clone()
        width = WIDTH
        anchor += count

    def consume(index, slot, _elapsed_ms):
        outputs = slots[slot]
        if index == 0:
            check(index, outputs)
            return

        # Read the actual live prefix now. Never use the fixed acceptance
        # target to slice an unvalidated buffer or consume unspecified IDs.
        count = int(outputs["accepted_counts"][0, 0])
        if count != accept:
            raise ValueError(f"Invalid acceptance at step {index}: {count}")
        accepted = outputs["accepted_ids"][0, 0, :count].tolist()
        if len(accepted) != count or any(token < 0 or token >= model.VOCAB for token in accepted):
            raise ValueError(f"Invalid accepted IDs at step {index}")
        if index < last:
            for name, values in saved.items():
                values[index - 1].copy_(outputs[name])
            return

        # The final handle has returned. Check the snapshots in order, then
        # check the still-live last slot and its full recurrent state.
        for step in range(1, last):
            check(step, {name: values[step - 1] for name, values in saved.items()})
        check(last, outputs)

    results = replay_steps(meta["steps"], submit, consume)
    check_counts(counts, meta["warmup"], meta["rounds"], accept=accept)
    return {
        "host_result_monotonic_ns": results,
        "accepted_counts": counts, "final_anchor": anchor, "step_digests": digests,
        "accuracy": compare_tokens(history, data["expected"]) if data.get("expected") else None,
    }


def _resident_outputs(entry):
    # A rank can produce a temporary and read it later in the same CHIP
    # invocation. Its lowered array may be InOut even though the HOST
    # declaration correctly excludes it from snapshot inputs.
    return {name for name, p in inspect.signature(entry._func).parameters.items()
            if getattr(p.annotation, "_param_direction", None) == "Out"}


def run_cases(model, compiled, config, cases, pack, checkpoint, trace: Path, *, check_replay=False, diagnostics=None,
              pipelined=False, accept=None):
    """Use one worker for the sweep. Each case restores all its own KV, state and inputs."""
    from golden.runner import _l3_pure_out_names
    from scripts.v41_dspark_eval.runtime import prepare_persistent
    if accept is None:
        from .program import replay_accept
        accept = replay_accept(model)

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
    arrays = rank_arrays(model.ENGRAM_STORAGE)
    host_feedback = outputs.intersection(_FEEDBACK) if arrays else set()
    if arrays:
        outputs = outputs | _resident_outputs(model.decode_fwd_lowlat)
        if not set(_FEEDBACK).issubset(outputs):
            raise ValueError("Decode feedback must be produced by the current step")
        if pipelined and not set(_FEEDBACK).issubset(host_feedback):
            raise ValueError("Pipelined decode feedback must use write-only chip outputs")
        for source, specs in cases:
            missing = {spec.name for spec in specs} - outputs - names - set(aliases) - source["tensors"].keys()
            if missing:
                raise ValueError(f"Missing recurrent inputs: {sorted(missing)}")
    records = []
    with capture_trace(trace), ExitStack() as stack:
        sources = None
        if not external:
            window = pack.window_sources()
            sources = stack.enter_context(window)
        first, specs = cases[0]
        host_domain = not external and "engram_token_map" in first["tensors"]
        # A graph with Host-side hashing needs the prior result to upload the next inputs.
        overlap = (arrays and pipelined and not check_replay and diagnostics is None
                   and all("engram_token_map" in source["tensors"] for source, _ in cases))
        slots = [_step_buffers(specs, _FEEDBACK) for _ in range(2)] if overlap else []
        host = _step_buffers(specs, _RECURRENT) if overlap else _step_buffers(specs)
        if arrays and not overlap:
            # Strict replay uses the same compiled entry with one Host output slot.
            host.update(_step_buffers(specs, ("first_query_positions",)))
        inherited = tuple(host.values()) + tuple(t for slot in slots for t in slot.values())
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
                dynamic = [spec for spec in specs if spec.name not in shared
                           and spec.name not in host_feedback]
                buffers = {**shared, **_allocate(case, worker, dynamic)}
                if arrays and not overlap:
                    buffers.update((name, host[name]) for name in host_feedback)
                for spec in dynamic:
                    if spec.name in outputs:
                        continue
                    value = data["tensors"][spec.name].expand(*spec.shape)
                    _upload(worker, buffers[spec.name], value)
                with _case_calendar(worker, specs):
                    if overlap:
                        checked = _decode_feedback(model, worker, compiled, config, buffers, host, data, slots,
                                                   accept=accept)
                    elif accept == ACCEPT:
                        # Keep the internal helper easy to monkeypatch for
                        # legacy callers that use the default acceptance.
                        checked = _decode(model, worker, compiled, config, buffers, host, data, diag)
                    else:
                        checked = _decode(model, worker, compiled, config, buffers, host, data, diag, accept=accept)
                records.append({
                    **data["metadata"], **checked,
                    "replay_mode": "ordered_two_inflight" if overlap else "synchronous",
                    "state_checks": "first_last" if overlap else "every_step",
                })

    # The trace covers one worker lifetime. Drop each case's own warmup after validating every dispatch.
    total = sum(case["steps"] for case in records)
    attach_samples(records, parse_trace(trace, devices, 0, total))
    if check_replay:
        for original, replay in zip(records[:len(cases)], records[len(cases):], strict=True):
            original["replay_digests"] = replay["step_digests"]
    return records[:len(cases)]
