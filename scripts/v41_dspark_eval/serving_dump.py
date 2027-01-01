# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""pypto-serving mid-inference KV-cache dumper and reference trace recorder (EP8, EPLB OFF).

Drives pypto-serving on custom prompts with real weights and complete checkpoint Engram tables
(zero modifications to the pypto-serving source tree), dumps the complete 6-pool KV cache and
DSpark recurrent state at step T_dump, and records subsequent reference decode steps for
bit-exact standalone pypto-lib verification.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import dataclasses
import faulthandler
import hashlib
import importlib
import math
import os
from pathlib import Path
import pickle
import shutil
import sys
import time
from types import MappingProxyType
from typing import Any
from uuid import uuid4

import torch

from scripts.v41_dspark_eval.data_io import (
    CACHE_POOL_NAMES,
    DEFAULT_ENGRAM_MODE,
    DEVICE_STATE_NAMES,
    DSPARK_SPEC_TOKENS,
    ENGRAM_HISTORY,
    ENGRAM_LAYER_IDS,
    ENGRAM_LAYER_ROWS,
    ENGRAM_N_HEADS,
    LOG,
    WORLD_SIZE,
    EngramHashTables,
    MappedPrepackedFiles,
    ResidentDeviceEngram,
    bootstrap_python_paths,
    build_engram_hash_tables,
    checkpoint_identity,
    copy_cpu_to_stacked,
    copy_stacked_to_cpu,
    default_model_dir,
    default_serving_dir,
    default_workdir,
    engram_hash_identity,
    engram_layout,
    fmt_duration,
    fmt_gb,
    fmt_rate,
    load_json,
    parse_device_ids,
    resolve_expert_topology,
    restore_tensor_lz4_exact,
    save_full_snapshot,
    save_tensor_lz4,
    validate_engram_inputs,
    validate_engram_tables,
    validate_prepacked_model,
)


def _ensure_serving_importable(serving_dir: Path | None, workdir: Path) -> Path:
    sdir = serving_dir.resolve() if serving_dir is not None else default_serving_dir(workdir)
    if sdir is None or not sdir.is_dir():
        raise FileNotFoundError(
            "pypto-serving directory not found. Pass --serving-dir or set PYPTO_SERVING "
            "to a valid pypto-serving checkout."
        )
    root = bootstrap_python_paths(serving_dir=sdir)
    serving = importlib.import_module("pypto_serving")
    if sdir.resolve() / "pypto_serving" not in [Path(p).resolve() for p in serving.__path__]:
        raise RuntimeError("A different pypto-serving checkout is loaded. Start a fresh worker.")
    return root


def _prefill_capacity(question_only: bool, requests_per_rank: int) -> int:
    """Bound the serving graph for direct chat without changing its logical tokens."""
    if type(requests_per_rank) is not int or not 1 <= requests_per_rank <= 16:
        raise ValueError("Serving supports 1 to 16 requests per rank")
    # Empty MoE slabs still consume A5 scheduler notifications. Direct chat
    # needs one page per request per chunk, independently of decode capacity.
    return 128 * requests_per_rank if question_only else 4096


def _serving_build_identity(serving_package: Path, engram_mode: str, lm_head_tp: int, prefill_capacity: int) -> str:
    from scripts.v41_dspark_eval.runtime import source_tree_identity, suite_build_identity

    digest = hashlib.sha256(Path(__file__).read_bytes())
    digest.update(suite_build_identity().encode())
    digest.update(source_tree_identity(serving_package).encode())
    digest.update(repr(engram_layout(engram_mode)).encode())
    digest.update(f"a5-host_build_graph-{WORLD_SIZE}-{DSPARK_SPEC_TOKENS}-{engram_mode}-{lm_head_tp}-{prefill_capacity}".encode())
    return digest.hexdigest()


def active_decode_state(read_tensor, slot_ids: torch.Tensor, requests_per_rank: int) -> dict[str, torch.Tensor]:
    """Select live request slots and their MTP proposals, excluding the reserved MTP slot."""
    slots = slot_ids[:, :requests_per_rank].long()
    if slots.shape != (WORLD_SIZE, requests_per_rank) or not 0 < requests_per_rank <= slot_ids.shape[1]:
        raise ValueError("Invalid number of active requests in the reference trace")
    if (slots < 0).any() or (slots >= slot_ids.shape[1]).any() or (slots.sort().values.diff() == 0).any():
        raise ValueError("Active slots must be distinct and in range on every rank")
    ranks = torch.arange(WORLD_SIZE)[:, None]
    mtp_rows = (slots[:, :, None] + 1) * DSPARK_SPEC_TOKENS + torch.arange(DSPARK_SPEC_TOKENS)
    return {
        name: read_tensor(name)[ranks[:, :, None], mtp_rows] if name.startswith("mtp_")
        else read_tensor(name)[ranks, slots]
        for name in DEVICE_STATE_NAMES
    }


def load_reference_trace(snapshot_dir: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    """Reject empty, truncated, or mismatched traces before starting a device session."""
    trace = torch.load(snapshot_dir / "reference_trace.pt", map_location="cpu", weights_only=True)
    steps = trace["steps"]
    if not steps or len(steps) != trace["verify_steps"] or len(steps) != manifest.get("verify_steps", len(steps)):
        raise ValueError("Reference trace must contain the complete, nonempty set of verification steps")
    if trace.get("snapshot_id") != manifest.get("snapshot_id"):
        raise ValueError("Reference trace and KV snapshot come from different dumps")
    if trace.get("engram_hash_identity") != manifest.get("engram_hash_identity"):
        raise ValueError("Reference trace and KV snapshot use different Engram hash tables")
    for index, step in enumerate(steps):
        if step["step"] != index:
            raise ValueError("Out-of-order reference trace")
        if "snapshot_id" in manifest and set(step.get("post_state", {})) != set(DEVICE_STATE_NAMES):
            raise ValueError(f"Missing post-decode state in reference step {index}")
    if "snapshot_id" in manifest and not {"target_hidden_padded", "draft_head_hidden"} <= steps[0]["outputs"].keys():
        raise ValueError("Missing step-0 hidden states in reference trace")
    return trace


def snapshot_ready(snapshot_dir: Path, *, require_trace: bool = True) -> bool:
    """Check the manifest and its files, including legacy snapshots without an ID."""
    try:
        manifest = load_json(snapshot_dir / "manifest.json")
        for name in ("dspark_state.pt", "host_meta.pt"):
            if not (snapshot_dir / name).is_file():
                return False
        for name in CACHE_POOL_NAMES:
            layout = manifest["pool_layouts"][name]
            suffixes = [".lz4b"] if layout["storage"] == "host" else [
                f".rank{r}.lz4b" for r in range(WORLD_SIZE)
            ]
            if any(not (snapshot_dir / "pools" / (name + suffix)).is_file() for suffix in suffixes):
                return False
        if require_trace:
            load_reference_trace(snapshot_dir, manifest)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, EOFError, pickle.UnpicklingError):
        return False
    return True


DEFAULT_SAMPLE_QUESTION = "In one sentence, how does a KV cache help a language model generate text faster?"


def sample_enabled(custom: bool) -> bool:
    value = os.environ.get("V41_EVAL_SHOW_SAMPLE")
    return value == "1" or (value is None and not custom)


def sample_line(text: str) -> str:
    """Limit terminal and report text to one printable line without control or special tokens."""
    if any(not char.isprintable() and char not in "\n\t" for char in text):
        return ""
    if any(char in text for char in ("\ufffd", "<", ">", "`")):
        return ""
    return " ".join(text.split())


def _read_prompts_file(prompts_file: Path | None, num_requests: int) -> tuple[tuple[str, ...], str | None]:
    if prompts_file is None:
        return (), None
    raw = prompts_file.read_bytes()
    lines = tuple(line for line in raw.decode("utf-8-sig").splitlines() if line.strip())
    if not 1 <= len(lines) <= num_requests:
        raise ValueError(f"--prompts-file requires 1 to {num_requests} nonempty UTF-8 lines, got {len(lines)}")
    return lines, hashlib.sha256(raw).hexdigest()


def prompts_file_digest(prompts_file: Path | None, num_requests: int) -> str | None:
    """Validate the request file and fingerprint its exact bytes for snapshot reuse."""
    return _read_prompts_file(prompts_file, num_requests)[1]


def _question_tokens(tokenizer: Any, question: str, budget: int) -> tuple[list[int], list[int]]:
    if not question.strip():
        raise ValueError("--sample-question cannot be empty")
    marker = "{v41_background}"
    template = tokenizer.apply_chat_template(
        [{"role": "user", "content": f"Background:\n{marker}\n\nQuestion:\n{question}"}],
        thinking_mode="chat", add_generation_prompt=True, tokenize=False,
    )
    prefix, separator, suffix = template.partition(marker)
    if not separator or question not in suffix:
        raise ValueError("Serving chat template did not preserve the request")
    head, tail = tokenizer.encode(prefix), tokenizer.encode(suffix)
    required = len(head) + len(tail)
    if required > budget:
        raise ValueError(f"Request with chat template requires --prompt-tokens >= {required}")
    return head, tail


def _chat_tokens(tokenizer: Any, question: str) -> list[int]:
    """Render a single unpadded chat turn with the checkpoint's own template."""
    if not question.strip():
        raise ValueError("A nonempty question is required")
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": question}],
        thinking_mode="chat", add_generation_prompt=True, tokenize=False,
    )
    if question not in text:
        raise ValueError("Chat template did not preserve the question")
    ids = list(tokenizer.encode(text))
    if not ids:
        raise ValueError("Tokenizer produced an empty chat prompt")
    return ids


def _sample_prompt(
    tokenizer: Any, prompt: list[int], question: str | None, *, custom_context: bool,
) -> dict[str, Any] | None:
    """Preview request zero. File requests already include their question and chat template."""
    if question is not None and not custom_context:
        head, tail = _question_tokens(tokenizer, question, len(prompt))
        prompt[:] = head + prompt[:len(prompt) - len(head) - len(tail)] + tail
    custom = custom_context or question not in (None, DEFAULT_SAMPLE_QUESTION)
    if not sample_enabled(custom):
        return None
    if question is not None:
        preview = sample_line(question)
        if len(preview) > 240:
            return None
    else:
        # The prefill consumes a rolling text excerpt. Record a short, contiguous tail from its actual IDs.
        preview = sample_line(tokenizer.decode(prompt[-64:], skip_special_tokens=False))
        if len(preview) > 240:
            preview = preview[-240:].partition(" ")[2]
    if not preview:
        return None
    return {
        "prompt": preview, "custom": custom,
        "prompt_kind": "question" if question is not None else "context_tail",
        "prompt_is_excerpt": question is None,
    }


def _book_backgrounds(tokenizer: Any) -> list[list[int]]:
    """Remove the stock chat and question before adding an explicit custom question."""
    from scripts.v41_dataset import dataset

    directory = dataset.default_directory()
    rows = dataset.release()["contexts"]["131072"]["rows"]
    backgrounds = []
    for row in rows:
        path = directory / "131072" / (row["id"] + ".txt")
        raw = path.read_bytes()
        if path.is_symlink() or hashlib.sha256(raw).hexdigest() != row["text_sha256"]:
            raise ValueError(f"Unverified book excerpt: {path.name}")
        body, separator, _ = raw.decode("utf-8").rpartition("\n\n")
        if not separator or not body.startswith(dataset.BEGIN):
            raise ValueError("Invalid chat template in custom prompt source")
        backgrounds.append(list(tokenizer.encode(body.removeprefix(dataset.BEGIN) + "\n\n")))
    return backgrounds


def _make_custom_prompts(
    tokenizer: Any,
    *,
    num_requests: int,
    prompt_tokens: int,
    prompts_file: Path | None = None,
    request_lines: tuple[str, ...] = (),
    backgrounds: list[list[int]] | None = None,
) -> list[list[int]]:
    """Build explicit custom questions from real book excerpts, without synthetic padding."""
    if prompts_file is not None:
        request_lines, _ = _read_prompts_file(prompts_file, num_requests)
    questions = [_question_tokens(tokenizer, line, prompt_tokens) for line in request_lines]
    if backgrounds is None:
        backgrounds = _book_backgrounds(tokenizer)

    sequences: list[list[int]] = []
    for i in range(num_requests):
        head, tail = questions[i % len(questions)] if questions else ([], [])
        budget = prompt_tokens - len(head) - len(tail)
        context = []
        for j in range(len(backgrounds)):
            text = backgrounds[(i + j) % len(backgrounds)]
            context.extend(text[:budget - len(context)])
            if len(context) == budget:
                break
        if len(context) != budget:
            raise ValueError("Custom prompt exceeds the available book excerpts")
        sequences.append(head + context + tail)
    return sequences


def _test_custom_prompts() -> None:
    """Check file parsing, request isolation and token budgets without model or device dependencies."""
    from unittest import TestCase
    from unittest.mock import Mock

    check = TestCase()
    for requests in (1, 2, 4, 8, 16):
        check.assertEqual(_prefill_capacity(True, requests), 128 * requests)
        check.assertEqual(_prefill_capacity(False, requests), 4096)
    for invalid in (0, 17):
        with check.assertRaises(ValueError):
            _prefill_capacity(True, invalid)
    tok = Mock()
    tok.tokenizer = tok._tokenizer = tok.backend_tokenizer = tok
    tok.encode.side_effect = lambda text: list(text.encode())
    tok.apply_chat_template.side_effect = lambda messages, **kw: messages[0]["content"] + "<assistant>"
    path = Mock(spec=Path)
    raw = "Request-A\r\n\n第二个问题\n".encode()
    path.read_bytes.return_value = raw
    check.assertEqual(prompts_file_digest(path, 3), hashlib.sha256(raw).hexdigest())
    check.assertIsNone(prompts_file_digest(None, 3))
    check.assertEqual(bytes(_chat_tokens(tok, "A question")), b"A question<assistant>")
    prompts = _make_custom_prompts(tok, num_requests=3, prompt_tokens=512, prompts_file=path,
                                   backgrounds=[[65] * 250, [66] * 260, [67] * 300])
    for ids, question, other in zip(
        prompts, ("Request-A", "第二个问题", "Request-A"), ("第二个问题", "Request-A", "第二个问题"), strict=True,
    ):
        check.assertEqual(len(ids), 512)
        check.assertTrue(bytes(ids).endswith((question + "<assistant>").encode()))
        check.assertEqual(bytes(ids).count(question.encode()), 1)
        check.assertNotIn(other.encode(), bytes(ids))
    with check.assertRaises(ValueError):
        _make_custom_prompts(tok, num_requests=3, prompt_tokens=4, prompts_file=path)
    with check.assertRaises(ValueError):
        run_serving_dump(output_dir=Path("."), prompts_file=path, sample_question="conflict")
    for content in (raw, b"\n  \n", b"\xff"):
        path.read_bytes.return_value = content
        with check.assertRaises(ValueError):
            prompts_file_digest(path, 1)


def _check_serving_engram(resources: Any, tables: EngramHashTables) -> None:
    """Validate the independent serving hash state and its narrowed decode ABI before any upload."""
    host = resources.host
    if tuple(host.layout.layer_ids) != ENGRAM_LAYER_IDS or tuple(host.layout.num_embeddings) != ENGRAM_LAYER_ROWS:
        raise ValueError("Serving Engram layers differ from the full checkpoint layout")
    if int(host.pad_id) != tables.compressed_pad_id:
        raise ValueError("Serving Engram compressed pad ID differs from the checkpoint")
    if tuple(host.primes.shape) != (len(ENGRAM_LAYER_IDS), ENGRAM_HISTORY, ENGRAM_N_HEADS):
        raise ValueError("Invalid serving Engram prime layout")
    actual_inputs = {}
    for name, expected in tables.as_dict().items():
        field = name.removeprefix("engram_")
        actual = getattr(host, field)
        if field == "primes":
            actual = actual.flatten(1)
        if actual.dtype != torch.int64 or not torch.equal(actual, expected.to(torch.int64)):
            raise ValueError(f"Serving HostEngram mismatch for {field} against the checkpoint hash parameters")
        actual_inputs[name] = getattr(resources, field)
    validate_engram_inputs(tables, actual_inputs)


@contextmanager
def _patch_serving_for_eval(
    *,
    model_dir: Path,
    engram_mode: str,
    lm_head_tp: int,
    engram_tables: EngramHashTables | None,
    prepacked_dir: Path | None,
    prebuilt_dir: Path | None = None,
    prefill_capacity: int,
    save_prebuilt: bool = False,
):
    """Non-invasively adapt pypto-serving in memory (zero edits to pypto-serving source tree).

    1) Keep official serving hash parameters for both full-table layouts and verify them before use.
    2) When ``prebuilt_dir`` is provided, reuse offline CPU-compiled + L2-prebuilt programs (or save them).
    3) When ``prepacked_dir`` holds ``ep8_eplb0``, upload weights via MAP_SHARED fork-inherited DMA.
    """
    from pypto_serving.model.common.compiler import compiler as srv_compiler
    from pypto_serving.model.common.compiler.l3_callable import L3Callable, callable_param_names
    from pypto_serving.model.deepseek_v41 import metadata as srv_meta
    from pypto_serving.model.deepseek_v41 import npu_runner as srv_runner
    from pypto_serving.model.deepseek_v41 import precompile as srv_precompile
    from pypto_serving.model.deepseek_v41 import resident_resources as srv_res
    from pypto_serving.model.deepseek_v41 import weight_loader as srv_wl

    storage, parallel, rows = engram_layout(engram_mode)
    if engram_tables is not None:
        validate_engram_tables(engram_tables, mode=engram_mode)
    orig_load_seg = srv_runner.load_segment_modules
    orig_precompile_load_seg = srv_precompile.load_segment_modules
    orig_compile_prefill = srv_runner.compile_prefill_fwd
    orig_precompile_compile_prefill = srv_precompile.compile_prefill_fwd
    orig_kc_compile = srv_compiler.KernelCompiler.compile
    orig_host_engram_init = srv_meta.HostEngramResources.__init__
    orig_res_engram_cls = srv_meta.ResidentEngramWeights
    orig_stream_slices = srv_runner._stream_decode_weight_slices
    orig_res_full_weights_wl = srv_wl.ResidentFullDecodeWeights
    orig_res_full_weights_res = srv_res.ResidentFullDecodeWeights
    orig_res_dspark_weights = srv_res.ResidentDSparkWeights
    orig_res_dspark_embed = srv_res.ResidentDSparkEmbedding
    orig_prefill_segment = srv_res.PrefillForwardSegment
    orig_prefill_run = orig_prefill_segment.run
    orig_prefill_submit = orig_prefill_segment.submit
    orig_get_dspark_decode_args = srv_res.V41ResidentResources._get_or_build_dspark_decode_args
    from pypto.runtime import distributed_runner as pypto_distributed_runner
    orig_bind_prepared_arg = pypto_distributed_runner.DistributedWorker._bind_prepared_dispatch_arg
    orig_v41_res_init = srv_res.V41ResidentResources.__init__
    orig_uses_external_windows = srv_res._uses_external_engram_windows
    orig_bind_engram_windows = srv_res._bind_engram_window_arguments
    mapped_files_ref: list[Any] = []
    t = LOG.text
    LOG.detail("SERVING", t(
        "核对 PyPTO、服务端源码及编译配置，检查预编译程序…",
        "Checking PyPTO, serving sources and compile options before loading programs…",
    ))
    build_id = _serving_build_identity(Path(srv_runner.__file__).resolve().parents[2], engram_mode, lm_head_tp, prefill_capacity)

    try:
        def _fixed_packed_engram_lib() -> bool:
            from scripts.v41_dspark_eval.versions import active_versions

            revision = active_versions().get("pypto_lib", {}).get("actual", "")
            return (os.environ.get("V41_EVAL_VERSION_MODE") == "fixed"
                    and revision.startswith("feeef1fb"))

        def _compat_uses_external_windows(*param_name_sets):
            try:
                return orig_uses_external_windows(*param_name_sets)
            except Exception as exc:
                if _fixed_packed_engram_lib() and os.environ.get("V41_EVAL_REUSE_PREBUILT_ABI") == "1":
                    if "must declare both" in str(exc) or "ABIs disagree" in str(exc):
                        return False
                raise

        def _compat_bind_engram_windows(arguments, param_names, engram, *, phase):
            names = set(param_names)
            if (_fixed_packed_engram_lib() and os.environ.get("V41_EVAL_REUSE_PREBUILT_ABI") == "1"
                    and (names & {"engram_scales", "engram_payload"}) == {"engram_payload"}):
                if engram is None or engram.payload is None:
                    raise ValueError(f"{phase} requires packed external Engram windows")
                arguments.update(engram_payload=engram.payload)
                return
            return orig_bind_engram_windows(arguments, param_names, engram, phase=phase)

        srv_res._uses_external_engram_windows = _compat_uses_external_windows
        srv_res._bind_engram_window_arguments = _compat_bind_engram_windows

        def _compat_bind_prepared_arg(self, info, arg, slot_id=0):
            # cf614d7d requires one Simpler host descriptor per pl.Array
            # element.  e417 metadata keeps the same values in one shared
            # [world, ...] Torch tensor, which newer runtimes split for us.
            if info.array_extent is not None and isinstance(arg, torch.Tensor):
                if arg.ndim >= 1 and int(arg.shape[0]) == int(info.array_extent):
                    views = tuple(arg[index] for index in range(int(info.array_extent)))
                else:
                    # Replicated constants such as the Engram hash tables and
                    # final weights are declared as arrays by the old lib but
                    # are stored once in serving metadata.
                    views = (arg,) * int(info.array_extent)
                return tuple(
                    pypto_distributed_runner._bind_host_tensor(self._w, view)
                    for view in views
                )
            if info.array_extent is not None and isinstance(arg, list):
                return tuple(
                    pypto_distributed_runner._bind_host_tensor(self._w, value)
                    if isinstance(value, torch.Tensor) else value
                    for value in arg
                )
            return orig_bind_prepared_arg(self, info, arg, slot_id)

        pypto_distributed_runner.DistributedWorker._bind_prepared_dispatch_arg = _compat_bind_prepared_arg

        def _compat_get_dspark_decode_args(self, buffer_slot):
            names = tuple(self.dspark_param_names.get("decode", ()))
            init_names = {"init_slot_mask", "init_state_tokens", "init_state_meta"}
            if not (init_names & set(names)):
                return orig_get_dspark_decode_args(self, buffer_slot)
            legacy_names = tuple(name for name in names if name not in init_names)
            saved_names = self.dspark_param_names["decode"]
            self.dspark_param_names["decode"] = legacy_names
            self._dspark_decode_arg_cache.pop(buffer_slot, None)
            try:
                legacy_bound = orig_get_dspark_decode_args(self, buffer_slot)
            finally:
                self.dspark_param_names["decode"] = saved_names
            self._dspark_decode_arg_cache.pop(buffer_slot, None)
            bound = dict(zip(legacy_names, legacy_bound, strict=True))
            resources = self.dspark_host_resources
            slot_buffers = resources.decode_slot(buffer_slot)
            # The legacy init_* parameters are one dense [world, batch, ...]
            # HOST tensor, while the steady-state state_* parameters are
            # per-rank DeviceTensor arrays.  Use the inherited host state only
            # for the initialization copy.
            state = resources.state
            # generations are zero for unused rows and positive for initialized
            # slots, so they are a stable shared-memory initialization mask.
            bound.update(
                init_slot_mask=slot_buffers.generations,
                init_state_tokens=state.tokens,
                init_state_meta=state.meta,
            )
            return tuple(bound[name] for name in names)

        if _fixed_packed_engram_lib():
            srv_res.V41ResidentResources._get_or_build_dspark_decode_args = _compat_get_dspark_decode_args

        if _fixed_packed_engram_lib():
            class _CompatPrefillForwardSegment(orig_prefill_segment):
                """Bind feeef's hidden_states prefill output to e417's resource contract."""

                def __init__(self, worker, program, param_names, run_config, topology,
                             weights, metadata, cache, final, engram=None, *,
                             dspark_weights=None, dspark_cache=None, embedding_weight=None):
                    names = set(param_names)
                    if "hidden_states" not in names or {"x_hc_out", "pre_mix_out"} <= names:
                        super().__init__(
                            worker, program, param_names, run_config, topology, weights,
                            metadata, cache, final, engram,
                            dspark_weights=dspark_weights, dspark_cache=dspark_cache,
                            embedding_weight=embedding_weight,
                        )
                        return
                    self.worker, self.program = worker, program
                    self.param_names = tuple(param_names)
                    self.run_config, self.metadata = run_config, metadata
                    self._uses_device_embedding = (
                        "embedding_weight" in self.param_names and embedding_weight is not None
                    )
                    self._embedding_weight = embedding_weight if self._uses_device_embedding else None
                    self.failed = False
                    self._owned = []
                    try:
                        self.residual = srv_res.alloc_device_buffer(
                            worker, (topology.world, topology.local_capacity, 4,
                                     final.host.head_weight.shape[1]), torch.bfloat16, stacked=True,
                        )
                        self._owned.append(self.residual)
                        self.pre_mix = srv_res.alloc_device_buffer(
                            worker, (topology.world, topology.local_capacity, 4),
                            torch.float32, stacked=True,
                        )
                        self._owned.append(self.pre_mix)
                        self.hidden_states = srv_res.alloc_device_buffer(
                            worker, (topology.world, topology.local_capacity,
                                     final.host.head_weight.shape[1]),
                            torch.bfloat16, stacked=True,
                        )
                        self._owned.append(self.hidden_states)
                        meta_args = dict(metadata.full_arguments())
                        if self._uses_device_embedding:
                            meta_args.pop("embedding", None)
                            meta_args["embedding_weight"] = self._embedding_weight
                        self.arguments = dict(
                            meta_args,
                            **{
                                name: weights.full(name)
                                for name in weights.layout_names
                                if name not in srv_res._PACKED_QKV_FIELDS
                            },
                            **cache.prefill_full_views(),
                            final_norm_weight=final.norm_weight,
                            lm_head_weight=final.head_weight,
                            hidden_states=self.hidden_states,
                            logits=final.host.logits,
                            sampled_ids=final.host.sampled_ids,
                        )
                        if ("dspark_target_hidden" in self.param_names
                                and "dspark_target_hidden" not in self.arguments):
                            self.dspark_target_hidden = srv_res.alloc_device_buffer(
                                worker, (topology.world, topology.local_capacity,
                                         srv_res.DSPARK_MAIN_HIDDEN_SIZE),
                                torch.bfloat16, stacked=True,
                            )
                            self._owned.append(self.dspark_target_hidden)
                            self.arguments["dspark_target_hidden"] = self.dspark_target_hidden
                        else:
                            self.dspark_target_hidden = None
                        if "draft_window_cache" in self.param_names:
                            if dspark_weights is None or dspark_cache is None:
                                raise srv_res.MissingCompositeInterface(
                                    "V4.1 DSpark prefill requires resident draft weights and cache"
                                )
                            self.arguments.update(
                                draft_main_proj_weight=dspark_weights.full("main_proj_weight"),
                                draft_main_proj_scale=dspark_weights.full("main_proj_scale"),
                                draft_main_norm_weight=dspark_weights.full("main_norm_weight"),
                                draft_wkv=dspark_weights.full("wkv"),
                                draft_wkv_scale=dspark_weights.full("wkv_scale"),
                                draft_kv_norm_weight=dspark_weights.full("kv_norm_weight"),
                                draft_window_cache=dspark_cache.window_cache,
                            )
                        for name in srv_res._SAMPLING_INPUTS:
                            if name in self.param_names:
                                self.arguments[name] = getattr(final, name)
                        if engram is not None and "engram_ids" in self.param_names:
                            self.arguments.update(
                                engram_ids=metadata.fields["engram_ids"],
                                engram_wkv=engram.wkv,
                                engram_wkv_scale=engram.wkv_scale,
                                engram_weight=engram.weight,
                            )
                        elif "engram_ids" not in self.param_names:
                            self.arguments.pop("engram_ids", None)
                        _compat_bind_engram_windows(
                            self.arguments, self.param_names, engram, phase="prefill",
                        )
                        if (len(self.param_names) != len(set(self.param_names))
                                or set(self.param_names) != set(self.arguments)):
                            missing = sorted(set(self.param_names) - set(self.arguments))
                            extra = sorted(set(self.arguments) - set(self.param_names))
                            raise ValueError(
                                "feeef full prefill ABI differs from the compatibility binding: "
                                f"missing={missing} extra={extra}"
                            )
                    except BaseException:
                        self.close()
                        raise

                def run(self, *, metadata=None, sampling_inputs=None):
                    self.worker._persistent = True
                    return super().run(metadata=metadata, sampling_inputs=sampling_inputs)

                def submit(self, *, metadata=None, sampling_inputs=None):
                    self.worker._persistent = True
                    return super().submit(metadata=metadata, sampling_inputs=sampling_inputs)

            srv_res.PrefillForwardSegment = _CompatPrefillForwardSegment

            def _compat_prefill_run(self, *, metadata=None, sampling_inputs=None):
                if self.failed:
                    raise RuntimeError("full prefill failed; recreate the worker before reuse")
                arguments = self._build_arguments(metadata=metadata, sampling_inputs=sampling_inputs)
                previous_reset = getattr(self.worker, "_reset_persistent_windows", False)
                self.worker._reset_persistent_windows = False
                try:
                    self.worker.run(
                        self.program.compiled,
                        *(arguments[name] for name in self.param_names),
                        config=self.run_config,
                    )
                except BaseException:
                    self.failed = True
                    raise
                finally:
                    self.worker._reset_persistent_windows = previous_reset
                return srv_res.LayerState(self.residual, self.pre_mix, "tp_local_token")

            def _compat_prefill_submit(self, *, metadata=None, sampling_inputs=None):
                if self.failed:
                    raise RuntimeError("full prefill failed; recreate the worker before reuse")
                arguments = self._build_arguments(metadata=metadata, sampling_inputs=sampling_inputs)
                previous_reset = getattr(self.worker, "_reset_persistent_windows", False)
                self.worker._reset_persistent_windows = False
                try:
                    return self.worker.submit(
                        self.program.compiled,
                        *(arguments[name] for name in self.param_names),
                        config=self.run_config,
                    )
                except BaseException:
                    self.failed = True
                    raise
                finally:
                    self.worker._reset_persistent_windows = previous_reset

            # Patch the original class as well.  V41ResidentResources keeps a
            # module-global reference and older serving builds can instantiate
            # that reference before the subclass assignment above.
            orig_prefill_segment.run = _compat_prefill_run
            orig_prefill_segment.submit = _compat_prefill_submit
        def _compat_compile_prefill(compiler, lib_root, topology, *, dspark=False):
            try:
                return orig_compile_prefill(compiler, lib_root, topology, dspark=dspark)
            except ValueError as exc:
                from scripts.v41_dspark_eval.versions import active_versions

                revision = active_versions().get("pypto_lib", {}).get("actual", "")
                if (os.environ.get("V41_EVAL_VERSION_MODE") != "fixed"
                        or not revision.startswith("feeef1fb")
                        or "MoE extent disagrees" not in str(exc)):
                    raise
                module = sys.modules.get("models.deepseek_v4_1_flash.prefill_fwd")
                if module is None:
                    raise
                decode = srv_runner.SegmentTopology.for_decode(
                    tp=topology.tp, dp=topology.dp, lm_head_tp=topology.lm_head_tp,
                )
                module.MOE_TOKENS = decode.local_capacity
                module.MOE_RECV_MAX = module.RANKS * module.MOE_TOKENS
                return orig_compile_prefill(compiler, lib_root, topology, dspark=dspark)

        srv_runner.compile_prefill_fwd = _compat_compile_prefill
        srv_precompile.compile_prefill_fwd = _compat_compile_prefill
        if prebuilt_dir is not None:
            pb_root = Path(prebuilt_dir).resolve()

            def _patched_kc_compile(self, name: str, jit_fn: object, **compile_kwargs: Any) -> L3Callable:
                from pypto.ir.distributed_compiled_program import DistributedCompiledProgram

                target_dc = self._run_config.distributed_config
                requested = time.perf_counter()
                prog_dir = pb_root / name
                compiled_sub = prog_dir / "compiled"
                ready_file = prog_dir / "ready.txt"
                reuse_any = os.environ.get("V41_EVAL_REUSE_PREBUILT_ABI") == "1" or os.environ.get("V41_EVAL_REUSE_PREBUILT_ONLY") == "1"
                if (ready_file.is_file() and (compiled_sub / "distributed_meta.json").is_file()
                        and (compiled_sub / "binary_manifest.json").is_file()
                        and (reuse_any or ready_file.read_text(encoding="utf-8").strip() == build_id)):
                    LOG.info("SERVING", LOG.text(
                        f"复用服务端预编译程序 {name}  ·  {compiled_sub}",
                        f"Reusing prebuilt serving program {name} <- {compiled_sub}",
                    ))
                    compiled = DistributedCompiledProgram.from_dir(compiled_sub, distributed_config=target_dc)
                    compiled._get_metadata()
                    spec = L3Callable(
                        compiled=compiled,
                        name=name,
                        aicpu_thread_num=target_dc.aicpu_thread_num,
                    )
                    spec.param_names = callable_param_names(spec)
                    LOG.detail("SERVING", t(
                        f"{name} 已加载，绑定 {len(spec.param_names)} 个参数，用时 {fmt_duration(time.perf_counter() - requested)}。",
                        f"Loaded {name} with {len(spec.param_names)} arguments in {fmt_duration(time.perf_counter() - requested)}.",
                    ))
                    return spec

                LOG.info("COMPILE", t(
                    f"正在为服务端编译 {name}，LM-head TP{lm_head_tp}  ·  {engram_mode}",
                    f"Compiling serving program {name} for LM-head TP{lm_head_tp}  ·  {engram_mode}",
                ))
                if save_prebuilt:
                    ready_file.unlink(missing_ok=True)
                    if compiled_sub.exists():
                        shutil.rmtree(compiled_sub)
                    compiled_sub.mkdir(parents=True, exist_ok=True)
                    t_c = time.perf_counter()
                    orig_save_dir = self._run_config.save_kernels_dir
                    orig_save = self._run_config.save_kernels
                    self._run_config = dataclasses.replace(
                        self._run_config,
                        save_kernels=True,
                        save_kernels_dir=str(prog_dir),
                    )
                    try:
                        saved_extra = dict(self._extra_configs)
                        self._extra_configs["save_kernels_dir"] = str(compiled_sub)
                        self._extra_configs["save_kernels"] = True
                        try:
                            spec = orig_kc_compile(self, name, jit_fn, **compile_kwargs)
                        finally:
                            self._extra_configs = saved_extra
                    finally:
                        self._run_config = dataclasses.replace(
                            self._run_config,
                            save_kernels=orig_save,
                            save_kernels_dir=orig_save_dir,
                        )
                    actual_dir = Path(getattr(spec.compiled, "output_dir", None) or compiled_sub).resolve()
                    if actual_dir != compiled_sub.resolve():
                        if compiled_sub.exists():
                            shutil.rmtree(compiled_sub)
                        shutil.copytree(actual_dir, compiled_sub)
                    from pypto.runtime._prebuilt import BuildKind, prepare_prebuilt

                    LOG.info(
                        "SERVING",
                        LOG.text(
                            f"{name} 编译完成，用时 {fmt_duration(time.perf_counter() - t_c)}，正在预编译 A5 分布式程序…",
                            f"Compiled {name} in {fmt_duration(time.perf_counter() - t_c)}. Prebuilding A5 binaries…",
                        ),
                    )
                    t_l2 = time.perf_counter()
                    prepare_prebuilt(compiled_sub, "a5", BuildKind.DISTRIBUTED)
                    ready_file.write_text(f"{build_id}\n", encoding="utf-8")
                    LOG.info(
                        "SERVING",
                        LOG.text(
                            f"{name} 预编译完成，用时 {fmt_duration(time.perf_counter() - t_l2)}  ·  {prog_dir}",
                            f"Prebuilt READY binaries for {name} in {fmt_duration(time.perf_counter() - t_l2)} -> {prog_dir}",
                        ),
                    )
                    return spec

                spec = orig_kc_compile(self, name, jit_fn, **compile_kwargs)
                elapsed = fmt_duration(time.perf_counter() - requested)
                LOG.info("COMPILE", t(f"{name} 已就绪，用时 {elapsed}。", f"{name} ready in {elapsed}."))
                return spec

            srv_compiler.KernelCompiler.compile = _patched_kc_compile

        def _patched_load_segment_modules(lib_root, topology):
            model_path = Path(lib_root).resolve() / "models/deepseek_v4_1_flash"
            if (topology.world, topology.dp, topology.lm_head_tp) != (WORLD_SIZE, WORLD_SIZE, lm_head_tp):
                raise ValueError("Serving topology disagrees with the requested EP8/DP8 and LM-head TP")
            old_argv = sys.argv
            try:
                sys.argv = [
                    old_argv[0], "--cp", "1", "--lm-head-tp", str(lm_head_tp), "--ep", str(WORLD_SIZE),
                    "--engram-storage", storage, "--engram-parallel-size", str(parallel),
                    "--engram-table-rows", str(rows),
                ]
                # Preload the requested layout before serving supplies its host defaults.
                for name in ("config", "engram"):
                    qualified = "models.deepseek_v4_1_flash." + name
                    module = sys.modules.get(qualified) or importlib.import_module(name)
                    if (Path(module.__file__).resolve() != model_path / (name + ".py")
                            or sys.modules.get(name, module) is not module):
                        raise RuntimeError(f"Conflicting V4.1 {name} module. Start a fresh worker.")
                    sys.modules[name] = sys.modules[qualified] = module
                engram = sys.modules["engram"]
                layout = (engram.ENGRAM_STORAGE, engram.ENGRAM_PARALLEL_SIZE, engram.ENGRAM_SHARD_ROWS)
                group = parallel or WORLD_SIZE
                if layout != (storage, parallel, (rows + group - 1) // group):
                    raise ValueError(f"Engram already loaded with incompatible layout {layout}")
                # Retain upstream checkout, frozen topology, and MoE validation.
                return orig_load_seg(lib_root, topology)
            finally:
                sys.argv = old_argv

        srv_runner.load_segment_modules = _patched_load_segment_modules
        srv_precompile.load_segment_modules = _patched_load_segment_modules

        def _checked_host_engram_init(self, mdir, topology, tokenizer, *, compiled_rows):
            if engram_tables is None or compiled_rows != engram_tables.table_rows:
                raise ValueError("Serving Engram compiled capacity disagrees with the full checkpoint layout")
            # This only creates source descriptors. The resident weight loader opens the selected domain.
            orig_host_engram_init(self, mdir, topology, tokenizer, compiled_rows=compiled_rows)
            _check_serving_engram(self, engram_tables)
            if storage == "device" and os.environ.get("V41_EVAL_REUSE_PREBUILT_ABI") != "1":
                # An older internal-window ABI opens these sources before constructing resident weights.
                def _reject_host_window():
                    raise ValueError("Device Engram requires the external table ABI on both serving programs")

                self.window_sources.open = _reject_host_window
            LOG.detail("ENGRAM", t(
                f"服务端词表、乘数、素数和偏移已核对，完整表共 {compiled_rows:,} 行（含对齐）。",
                f"Serving token map, multipliers, primes and offsets verified for {compiled_rows:,} padded rows.",
            ))

        srv_meta.HostEngramResources.__init__ = _checked_host_engram_init

        if storage == "device":
            class _DeviceEngramWeights(orig_res_engram_cls):
                """Reuse serving's projection weights and attach only the device-backed table domain."""

                def __init__(self, worker, host, *, external_domain=False):
                    if not external_domain and os.environ.get("V41_EVAL_REUSE_PREBUILT_ABI") != "1":
                        raise ValueError("Device Engram requires the external table ABI on both serving programs")
                    self._device_tables = None
                    compat_external = os.environ.get("V41_EVAL_REUSE_PREBUILT_ABI") == "1"
                    preallocated = getattr(worker, "_v41_preallocated_device_engram", None)
                    try:
                        # The fixed 8b ABI uses one packed Engram window. When
                        # the domain was created before the large decode-bank
                        # upload, keep that domain and skip the serving Host
                        # window allocation.
                        super().__init__(
                            worker, host,
                            external_domain=(external_domain or compat_external)
                            if preallocated is None else False,
                        )
                        if preallocated is not None:
                            self._device_tables = preallocated
                            worker._v41_preallocated_device_engram = None
                            self.scales = preallocated.scales
                            self.payload = preallocated.payload
                            return
                    except BaseException:
                        if preallocated is not None:
                            preallocated.close()
                        raise
                    try:
                        packed = compat_external
                        self._device_tables = ResidentDeviceEngram(
                            worker, model_dir, engram_tables, world_size=WORLD_SIZE, packed=packed,
                        )
                        self.scales = self._device_tables.scales
                        self.payload = self._device_tables.payload
                    except BaseException:
                        self.close()
                        raise

                def close(self):
                    try:
                        if self._device_tables is not None:
                            self._device_tables.close()
                            self._device_tables = None
                            self.scales = self.payload = None
                    finally:
                        super().close()

            srv_meta.ResidentEngramWeights = _DeviceEngramWeights
            srv_res.ResidentEngramWeights = _DeviceEngramWeights

        ep8_topo = resolve_expert_topology(8, False)
        if (
            prepacked_dir is not None
            and (prepacked_dir / "shared_backbone/manifest.json").is_file()
            and (prepacked_dir / "routed" / ep8_topo.weight_profile / "manifest.json").is_file()
        ):
            LOG.detail("WEIGHTS", t(
                "正在核验共享主干和 EP8 专家权重来源并建立只读内存映射…",
                "Checking shared backbone and EP8 expert checkpoint identities before read-only mapping…",
            ))
            validate_prepacked_model(prepacked_dir, model_dir, ep8_topo)
            mapped_files = MappedPrepackedFiles(prepacked_dir, ep8_topo)
            mapped_files_ref.append(mapped_files)
            LOG.info("WEIGHTS", LOG.text(
                f"已映射 EP8 预打包权重（MAP_SHARED DMA）  ·  {prepacked_dir}",
                f"Mapped prepacked EP8 weights (MAP_SHARED DMA) <- {prepacked_dir}",
            ))

            orig_make_seg_worker = srv_res.make_segment_worker

            def _wrapped_v41_res_init(self, *r_args, **r_kwargs):
                base_wf = r_kwargs.get("worker_factory", orig_make_seg_worker)

                def _wf_with_mapped(programs, run_config, inherited, **wk):
                    extra = mapped_files.inherited_host_tensors()
                    if os.environ.get("V41_EVAL_REUSE_PREBUILT_ABI") == "1":
                        # The legacy single-window serving programs do not
                        # consume the new external window domains.
                        wk.pop("window_sources", None)
                    LOG.info("SESSION", t(
                        f"正在启动服务端分布式工作进程，绑定 {len(extra)} 个预打包权重文件…",
                        f"Starting serving workers with {len(extra)} mapped weight files…",
                    ))
                    started = time.perf_counter()
                    worker = base_wf(programs, run_config, extra + tuple(inherited), **wk)
                    # cf614d7d's DistributedWorker keeps the persistent mode
                    # in an older startup field.  e417 serving checks the
                    # newer private marker before dispatching its full
                    # prefill/decode segments.
                    if not getattr(worker, "_persistent", False):
                        worker._persistent = True
                    # Allocate the packed device Engram before the 42 GiB/card
                    # resident decode bank.  Otherwise one rank can fail to
                    # join allocate_domain_windows and the other ranks only
                    # report a cross-rank host-mapped barrier timeout.
                    if (storage == "device" and engram_tables is not None
                            and os.environ.get("V41_EVAL_REUSE_PREBUILT_ABI") == "1"):
                        worker._v41_preallocated_device_engram = ResidentDeviceEngram(
                            worker, model_dir, engram_tables,
                            world_size=WORLD_SIZE, packed=True,
                        )
                    elapsed = fmt_duration(time.perf_counter() - started)
                    LOG.detail("SESSION", t(f"服务端工作进程已就绪，用时 {elapsed}。", f"Serving workers ready in {elapsed}."))
                    return worker

                r_kwargs["worker_factory"] = _wf_with_mapped
                return orig_v41_res_init(self, *r_args, **r_kwargs)

            srv_res.V41ResidentResources.__init__ = _wrapped_v41_res_init

            def _fast_stream_decode_weight_slices(mdir, layout, topology):
                if False:
                    yield None

            def _ptr_of(shard):
                return int(shard.data_ptr() if callable(shard.data_ptr) else shard.data_ptr)

            def _copy_chunked(worker, dst_ptr: int, src_ptr: int, nbytes: int, rank: int, transfer, label: str):
                max_chunk = 256 << 20
                for off in range(0, nbytes, max_chunk):
                    sz = min(max_chunk, nbytes - off)
                    worker.copy_to(dst_ptr, src_ptr + off, sz, dst_offset=off, worker_id=rank)
                    transfer.advance(sz, label)

            class _FastResidentFullDecodeWeights:
                """Fork-inherited MAP_SHARED | PROT_READ direct DMA uploader for pypto-serving EP8."""

                def __init__(self, worker, layout, parameter_names, slices):
                    from pypto.runtime import StackedDeviceTensor
                    from pypto_serving.model.deepseek_v41.weight_loader import (
                        DecodeWeightBank,
                        _ALL,
                        _FLAT_INDEX,
                        _FLAT_KV,
                        _FLAT_LAYER,
                        _SINGLE,
                    )

                    DecodeWeightBank.validate_abi(parameter_names)
                    self.worker = worker
                    self.layout = layout
                    self.tensors = {}
                    self._full = {}
                    self._slot_shapes = {}
                    self._stacked_tensor = StackedDeviceTensor
                    world = layout.world
                    t0 = time.perf_counter()

                    def _alloc_full(name: str, raw_shape: tuple[int, ...], dtype: torch.dtype):
                        if name in _SINGLE:
                            full_shape = raw_shape
                        else:
                            slots = layout.slots(name)
                            if raw_shape[0] != slots:
                                raise ValueError(f"{name}: stored leading dim {raw_shape[0]} != layout slots {slots}")
                            slot_shape = raw_shape[1:]
                            self._slot_shapes[name] = slot_shape
                            full_shape = (
                                (slots * slot_shape[0], *slot_shape[1:])
                                if name in (_FLAT_LAYER | _FLAT_KV | _FLAT_INDEX)
                                else (slots, *slot_shape)
                            )
                        shards = [worker.alloc_tensor(full_shape, dtype, worker_id=r) for r in range(world)]
                        self._full[name] = StackedDeviceTensor(tuple(shards), (world, *full_shape), tuple(range(world)))
                        return shards

                    try:
                        bb = mapped_files.backbone
                        routed_names = (
                            "gate_weight", "correction_bias",
                            "routed_w1", "routed_w1_scale", "routed_w2", "routed_w2_scale",
                            "routed_w3", "routed_w3_scale",
                        )
                        bb_bytes_8 = sum(bb.tensor_span(n)[1] for n in bb.header if n in _ALL) * world
                        r0 = mapped_files.ranks[0]
                        rt_bytes_8 = sum(r0.tensor_span(n)[1] for n in routed_names) * world
                        total_bytes_8 = bb_bytes_8 + rt_bytes_8
                        share_label = t("EP8 目标模型共享权重", "EP8 shared backbone")
                        transfer = LOG.transfer("WEIGHTS", total_bytes_8, share_label, start_time=t0)
                        done_bytes_8 = 0
                        LOG.info(
                            "WEIGHTS",
                            LOG.text(
                                f"通过 MAP_SHARED DMA 向 {world} 张 A5 上传 EP8 目标模型权重，"
                                f"每卡 {fmt_gb(total_bytes_8 // world)}，合计 {fmt_gb(total_bytes_8)}。",
                                f"Uploading EP8 target weights to {world}x A5 via MAP_SHARED DMA: "
                                f"{fmt_gb(total_bytes_8 // world)}/card ({fmt_gb(total_bytes_8)} total)",
                            ),
                        )
                        with ThreadPoolExecutor(max_workers=world) as pool:
                            t_bb = time.perf_counter()
                            for name in bb.header:
                                if name not in _ALL:
                                    continue
                                src_ptr, nbytes, shape, dtype = bb.tensor_span(name)
                                shards = _alloc_full(name, shape, dtype)
                                list(pool.map(
                                    lambda r, _sp=src_ptr, _nb=nbytes, _sh=shards: _copy_chunked(
                                        worker, _ptr_of(_sh[r]), _sp, _nb, r, transfer, share_label,
                                    ),
                                    range(world),
                                ))
                            done_bytes_8 += bb_bytes_8
                            LOG.progress(
                                "WEIGHTS", done_bytes_8, total_bytes_8,
                                LOG.text(
                                    f"[1/2] 目标模型共享权重（{len(self._full)} 个张量）",
                                    f"[1/2] Shared target backbone ({len(self._full)} tensors)",
                                ),
                                elapsed_sec=time.perf_counter() - t0, unit_bytes=True,
                                extra=LOG.text("本阶段 ", "Stage ") + fmt_duration(time.perf_counter() - t_bb),
                            )

                            routed_shards = {}
                            for name in routed_names:
                                _, _, shape, dtype = r0.tensor_span(name)
                                routed_shards[name] = _alloc_full(name, shape, dtype)

                            for grp_label, grp_keys in (
                                (LOG.text("门控与偏置", "Gate & Bias"), ("gate_weight", "correction_bias")),
                                (LOG.text("路由专家 FP4 W1", "Routed FP4 W1"), ("routed_w1", "routed_w1_scale")),
                                (LOG.text("路由专家 FP4 W2", "Routed FP4 W2"), ("routed_w2", "routed_w2_scale")),
                                (LOG.text("路由专家 FP4 W3", "Routed FP4 W3"), ("routed_w3", "routed_w3_scale")),
                            ):
                                t_g = time.perf_counter()
                                grp_b8 = sum(r0.tensor_span(n)[1] for n in grp_keys) * world

                                def _upload_rank(r: int, _keys=grp_keys):
                                    mf = mapped_files.ranks[r]
                                    for name in _keys:
                                        src_ptr, nbytes, _sh, _dt = mf.tensor_span(name)
                                        _copy_chunked(worker, _ptr_of(routed_shards[name][r]), src_ptr, nbytes,
                                                      r, transfer, grp_label)

                                list(pool.map(_upload_rank, range(world)))
                                done_bytes_8 += grp_b8
                                LOG.progress(
                                    "WEIGHTS", done_bytes_8, total_bytes_8,
                                    LOG.text(
                                        f"[2/2] EP8 {grp_label}（8 卡并行）",
                                        f"[2/2] EP8 {grp_label} (8 ranks parallel)",
                                    ),
                                    elapsed_sec=time.perf_counter() - t0, unit_bytes=True,
                                    extra=LOG.text("本阶段 ", "Stage ") + fmt_duration(time.perf_counter() - t_g),
                                )

                        missing = set(_ALL) - set(self._full)
                        if missing:
                            raise ValueError(f"_FastResidentFullDecodeWeights missing fields: {sorted(missing)}")
                        self.layout_names = tuple(self._full)
                        dt_all = time.perf_counter() - t0
                        LOG.info(
                            "WEIGHTS",
                            LOG.text(
                                f"已上传 {len(self._full)} 个 EP8 目标模型张量，每卡 {fmt_gb(total_bytes_8 // world)}，"
                                f"用时 {fmt_duration(dt_all)}，总带宽 {fmt_rate(total_bytes_8, dt_all)}。",
                                f"Uploaded {len(self._full)} EP8 target tensors ({fmt_gb(total_bytes_8 // world)}/card) "
                                f"in {fmt_duration(dt_all)} ({fmt_rate(total_bytes_8, dt_all)} agg)",
                            ),
                        )
                    except BaseException:
                        self.close()
                        raise
                    LOG.detail("WEIGHTS", t(
                        "开始装载输出层与 Engram 参数，随后分配 KV 缓存。",
                        "Loading the output head and Engram parameters before allocating KV pools.",
                    ))

                def full(self, name):
                    return self._full[name]

                def view(self, name, slot):
                    from pypto_serving.model.deepseek_v41.weight_loader import _SINGLE

                    if name in _SINGLE:
                        if slot != 0:
                            raise ValueError("single weight has only slot zero")
                        return self._full[name]
                    base = self._full[name]
                    shape = self._slot_shapes[name]
                    slot_bytes = math.prod(shape) * torch.empty((), dtype=base.dtype).element_size()
                    shards = tuple(
                        self.worker.view_tensor(shard, shape, byte_offset=slot * slot_bytes, worker_id=rank)
                        for rank, shard in enumerate(base.shards)
                    )
                    return self._stacked_tensor(shards, (self.layout.world, *shape), base.worker_ids)

                def close(self):
                    for tensor in reversed(tuple(getattr(self, "_full", {}).values())):
                        self.worker.free_stacked_tensor(tensor)
                    self._full.clear()
                    self.tensors.clear()

            srv_runner._stream_decode_weight_slices = _fast_stream_decode_weight_slices
            srv_wl.ResidentFullDecodeWeights = _FastResidentFullDecodeWeights
            srv_res.ResidentFullDecodeWeights = _FastResidentFullDecodeWeights

            class _FastResidentDSparkWeights:
                def __init__(self, worker, mdir, world, *, native_moe=False):
                    from pypto.runtime import StackedDeviceTensor

                    self.worker = worker
                    self._owned = []
                    self.tensors = {}
                    t0 = time.perf_counter()
                    total_b8 = 0
                    head_keys = (
                        ("draft_main_proj_weight", "main_proj_weight"),
                        ("draft_main_proj_scale", "main_proj_scale"),
                        ("draft_main_norm_weight", "main_norm_weight"),
                        ("markov_final_norm_weight", "final_norm_weight"),
                        ("markov_markov_w1", "markov_w1"),
                        ("markov_markov_w2", "markov_w2"),
                        ("markov_confidence_weight", "confidence_weight"),
                    )
                    draft_routed_keys = (
                        "draft_gate_weight", "draft_correction_bias",
                        "draft_routed_w1", "draft_routed_w1_scale",
                        "draft_routed_w2", "draft_routed_w2_scale",
                        "draft_routed_w3", "draft_routed_w3_scale",
                    )
                    shared = mapped_files.draft_shared
                    expected = world * (
                        sum(mapped_files.heads.tensor_span(k)[1] for k, _ in head_keys)
                        + sum(shared.tensor_span(k)[1] for k in shared.header)
                        + sum(mapped_files.ranks[0].tensor_span(k)[1] for k in draft_routed_keys)
                    )
                    label = t("DSpark 草稿模型权重", "DSpark draft weights")
                    transfer = LOG.transfer("WEIGHTS", expected, label, start_time=t0)
                    LOG.detail("WEIGHTS", t(
                        f"开始上传 DSpark 草稿模型与 Markov 权重，共 {fmt_gb(expected)}。",
                        f"Uploading {fmt_gb(expected)} of DSpark draft and Markov weights.",
                    ))
                    with ThreadPoolExecutor(max_workers=world) as pool:
                        def _upload_mapped_rep(abi_name: str, mf: Any, src_key: str) -> int:
                            src_ptr, nbytes, shape, dtype = mf.tensor_span(src_key)
                            shards = [worker.alloc_tensor(shape, dtype, worker_id=r) for r in range(world)]
                            for r, s in enumerate(shards):
                                self._owned.append((r, s))
                            list(pool.map(
                                lambda r: _copy_chunked(worker, _ptr_of(shards[r]), src_ptr, nbytes, r, transfer, label),
                                range(world),
                            ))
                            self.tensors[abi_name] = StackedDeviceTensor(tuple(shards), (world, *shape), tuple(range(world)))
                            return nbytes * world

                        for src_k, target_k in head_keys:
                            total_b8 += _upload_mapped_rep(target_k, mapped_files.heads, src_k)
                        for src_k in mapped_files.draft_shared.header:
                            total_b8 += _upload_mapped_rep(src_k.removeprefix("draft_"), mapped_files.draft_shared, src_k)

                        per_key: dict[str, list[Any]] = {}
                        shapes_map: dict[str, tuple[int, ...]] = {}
                        r0 = mapped_files.ranks[0]
                        for k in draft_routed_keys:
                            _, nb, shape, dtype = r0.tensor_span(k)
                            total_b8 += nb * world
                            shapes_map[k] = shape
                            shards = [worker.alloc_tensor(shape, dtype, worker_id=r) for r in range(world)]
                            for r, s in enumerate(shards):
                                self._owned.append((r, s))
                            per_key[k] = shards

                        def _load_r(r: int):
                            mf = mapped_files.ranks[r]
                            for k in draft_routed_keys:
                                src_ptr, nbytes, _sh, _dt = mf.tensor_span(k)
                                _copy_chunked(worker, _ptr_of(per_key[k][r]), src_ptr, nbytes, r, transfer, label)

                        list(pool.map(_load_r, range(world)))
                        for k, shards in per_key.items():
                            self.tensors[k.removeprefix("draft_")] = StackedDeviceTensor(
                                tuple(shards), (world, *shapes_map[k]), tuple(range(world)),
                            )
                    dt = time.perf_counter() - t0
                    LOG.info(
                        "WEIGHTS",
                        LOG.text(
                            f"DSpark 草稿模型权重上传完成，每卡 {fmt_gb(total_b8 // world)}，"
                            f"用时 {fmt_duration(dt)}，总带宽 {fmt_rate(total_b8, dt)}。",
                            f"Uploaded DSpark drafter weights ({fmt_gb(total_b8 // world)}/card) "
                            f"in {fmt_duration(dt)} ({fmt_rate(total_b8, dt)} agg)",
                        ),
                    )

                def full(self, name):
                    return self.tensors[name]

                def close(self):
                    for r, s in reversed(self._owned):
                        self.worker.free_tensor(s, worker_id=r)
                    self._owned.clear()
                    self.tensors.clear()

            class _FastResidentDSparkEmbedding:
                def __init__(self, worker, mdir, world, **_kwargs):
                    from pypto.runtime import StackedDeviceTensor

                    self.worker = worker
                    self._owned = []
                    src_ptr, nbytes, shape, dtype = mapped_files.heads.tensor_span("target_embedding_weight")
                    started = time.perf_counter()
                    label = t("目标模型词嵌入", "Target token embeddings")
                    transfer = LOG.transfer("WEIGHTS", nbytes * world, label, start_time=started)
                    LOG.detail("WEIGHTS", t(
                        f"正在向 {world} 张卡上传词嵌入，每卡 {fmt_gb(nbytes)}。",
                        f"Uploading {fmt_gb(nbytes)} of token embeddings to each of {world} cards.",
                    ))
                    shards = [worker.alloc_tensor(shape, dtype, worker_id=r) for r in range(world)]
                    for r, s in enumerate(shards):
                        self._owned.append((r, s))
                    with ThreadPoolExecutor(max_workers=world) as pool:
                        list(pool.map(
                            lambda r: _copy_chunked(worker, _ptr_of(shards[r]), src_ptr, nbytes, r, transfer, label),
                            range(world),
                        ))
                    self.tensor = StackedDeviceTensor(tuple(shards), (world, *shape), tuple(range(world)))
                    elapsed = fmt_duration(time.perf_counter() - started)
                    LOG.detail("SESSION", t(
                        f"词嵌入上传完成，用时 {elapsed}。正在分配草稿缓存和解码缓冲区…",
                        f"Token embeddings loaded in {elapsed}. Allocating draft caches and decode buffers…",
                    ))

                def close(self):
                    for r, s in reversed(self._owned):
                        self.worker.free_tensor(s, worker_id=r)
                    self._owned.clear()
                    self.tensor = None

            srv_res.ResidentDSparkWeights = _FastResidentDSparkWeights
            srv_res.ResidentDSparkEmbedding = _FastResidentDSparkEmbedding

        yield build_id
    finally:
        srv_runner.load_segment_modules = orig_load_seg
        srv_precompile.load_segment_modules = orig_precompile_load_seg
        srv_runner.compile_prefill_fwd = orig_compile_prefill
        srv_precompile.compile_prefill_fwd = orig_precompile_compile_prefill
        srv_compiler.KernelCompiler.compile = orig_kc_compile
        srv_meta.HostEngramResources.__init__ = orig_host_engram_init
        srv_meta.ResidentEngramWeights = orig_res_engram_cls
        srv_res.ResidentEngramWeights = orig_res_engram_cls
        srv_runner._stream_decode_weight_slices = orig_stream_slices
        srv_wl.ResidentFullDecodeWeights = orig_res_full_weights_wl
        srv_res.ResidentFullDecodeWeights = orig_res_full_weights_res
        srv_res.ResidentDSparkWeights = orig_res_dspark_weights
        srv_res.ResidentDSparkEmbedding = orig_res_dspark_embed
        srv_res.V41ResidentResources._get_or_build_dspark_decode_args = orig_get_dspark_decode_args
        orig_prefill_segment.run = orig_prefill_run
        orig_prefill_segment.submit = orig_prefill_submit
        srv_res.PrefillForwardSegment = orig_prefill_segment
        pypto_distributed_runner.DistributedWorker._bind_prepared_dispatch_arg = orig_bind_prepared_arg
        srv_res.V41ResidentResources.__init__ = orig_v41_res_init
        srv_res._uses_external_engram_windows = orig_uses_external_windows
        srv_res._bind_engram_window_arguments = orig_bind_engram_windows
        for mf in mapped_files_ref:
            mf.close()


def _serialize_ledger(ledger: Any) -> dict[str, Any]:
    return {
        "max_seq_len": int(ledger.max_seq_len),
        "_generations": [list(row) for row in ledger._generations],
        "free": [list(row) for row in ledger.free],
        "epoch": int(ledger.epoch),
        "sliding_groups": list(ledger.sliding_groups),
        "owners": {
            k: {
                "partition": int(o.partition),
                "slot": int(o.slot),
                "prompt_length": int(o.prompt_length),
                "length": int(o.length),
                "pages": {g: tuple(int(p) for p in v) for g, v in o.pages.items()},
                "shared_prefix_tokens": int(o.shared_prefix_tokens),
                "generation": int(o.generation),
                "anchor_token": o.anchor_token,
            }
            for k, o in ledger.owners.items()
        },
    }


def _restore_ledger(runner: Any, data: dict[str, Any]) -> None:
    from pypto_serving.model.deepseek_v41.task_args import RequestProgress

    ledger = runner._request_ledger()
    ledger._generations = [list(row) for row in data["_generations"]]
    ledger.free = [list(row) for row in data["free"]]
    ledger.epoch = int(data["epoch"])
    ledger.owners = {
        k: RequestProgress(
            partition=int(o["partition"]),
            slot=int(o["slot"]),
            prompt_length=int(o["prompt_length"]),
            length=int(o["length"]),
            pages=MappingProxyType({g: tuple(int(p) for p in v) for g, v in o["pages"].items()}),
            shared_prefix_tokens=int(o["shared_prefix_tokens"]),
            generation=int(o["generation"]),
            anchor_token=o["anchor_token"],
        )
        for k, o in data["owners"].items()
    }


def run_serving_precompile(
    *,
    model_dir: Path | None = None,
    workdir: Path | None = None,
    serving_dir: Path | None = None,
    prebuilt_dir: Path | None = None,
    engram_mode: str = DEFAULT_ENGRAM_MODE,
    lm_head_tp: int = 8,
    question_only: bool = False,
    requests_per_rank: int = 1,
) -> Path:
    """Compile and L2-prebuild pypto-serving's V4.1 programs offline on CPU (zero NPU time)."""
    engram_layout(engram_mode)
    wd = (workdir or default_workdir()).resolve()
    mdir = (model_dir or default_model_dir()).resolve()
    pypto_lib = _ensure_serving_importable(serving_dir, wd)
    from pypto_serving.model.deepseek_v41.precompile import precompile_v41_programs

    prefill_capacity = _prefill_capacity(question_only, requests_per_rank)
    pb_dir = (
        prebuilt_dir.resolve()
        if prebuilt_dir is not None
        else (wd / "serving_prebuilt" / f"{engram_mode}_tp{lm_head_tp}")
    )
    if question_only:
        pb_dir = pb_dir / f"chat_pf{prefill_capacity}"
    pb_dir.mkdir(parents=True, exist_ok=True)
    os.environ["PYPTO_DSV41_DP_SIZE"] = str(WORLD_SIZE)
    os.environ["PYPTO_DSV41_LM_HEAD_TP"] = str(lm_head_tp)
    os.environ["PYPTO_BENCH"] = "0"

    LOG.banner(
        LOG.text("pypto-serving 离线预编译", "pypto-serving offline CPU precompile"),
        {
            LOG.text("Engram 模式", "Engram mode"): engram_mode,
            "LM-Head TP": lm_head_tp,
            LOG.text("预填充容量 / 卡", "Prefill capacity per card"): prefill_capacity,
            LOG.text("产物目录", "Build directory"): str(pb_dir),
        },
    )
    t0 = time.perf_counter()
    with _patch_serving_for_eval(
        model_dir=mdir,
        engram_mode=engram_mode,
        lm_head_tp=lm_head_tp,
        engram_tables=None,
        prepacked_dir=None,
        prebuilt_dir=pb_dir,
        prefill_capacity=prefill_capacity,
        save_prebuilt=True,
    ):
        LOG.detail("COMPILE", LOG.text(
            "开始准备生成头、DSpark 解码和预填充程序。",
            "Preparing the generation head, DSpark decode and prefill programs.",
        ))
        compiled = precompile_v41_programs(
            platform="a5",
            dp=WORLD_SIZE,
            max_num_batched_tokens=prefill_capacity,
            num_speculative_tokens=DSPARK_SPEC_TOKENS,
            chip_runtime="host_build_graph",
            lm_head_tp=lm_head_tp,
            lib_root=pypto_lib,
            skip_if_uncacheable=False,
        )
    LOG.info(
        "SERVING",
        LOG.text(
            f"已在 CPU 上完成 {len(compiled)} 个程序的预编译，用时 {fmt_duration(time.perf_counter() - t0)}  ·  {pb_dir}",
            f"CPU precompile READY ({len(compiled)} programs) in {fmt_duration(time.perf_counter() - t0)} -> {pb_dir}",
        ),
    )
    return pb_dir


def run_serving_dump(
    *,
    output_dir: Path,
    device: str = "0,1,2,3,4,5,6,7",
    model_dir: Path | None = None,
    workdir: Path | None = None,
    serving_dir: Path | None = None,
    prepacked_dir: Path | None = None,
    prebuilt_dir: Path | None = None,
    prompt_tokens: int = 131072,
    prefill_chunk_tokens: int = 2048,
    requests_per_rank: int = 1,
    warmup_steps: int = 2,
    decode_anchor: str = "prefill_output",
    verify_steps: int = 16,
    lm_head_tp: int = 8,
    engram_mode: str = DEFAULT_ENGRAM_MODE,
    temperature: float = 0.0,
    top_p: float = 1.0,
    seed: int = 2026,
    prompts_file: Path | None = None,
    resumable: bool = False,
    max_wall_sec: float = 0.0,
    sample_question: str | None = None,
    question_only: bool = False,
    dataset_dir: Path | None = None,
) -> dict[str, Any]:
    """Run pypto-serving prefill + warmup, dump real 6-pool KV cache, and record reference decode steps."""
    engram_layout(engram_mode)
    if prompt_tokens <= 0 or prefill_chunk_tokens <= 0 or verify_steps <= 0:
        raise ValueError("Prompt size, prefill chunk size, and verification step count must be positive")
    prefill_capacity = _prefill_capacity(question_only, requests_per_rank)
    if prompts_file is not None and sample_question is not None:
        raise ValueError("--prompts-file and --sample-question cannot be combined")
    total_reqs = WORLD_SIZE * requests_per_rank
    dataset = None
    if dataset_dir is None and prompts_file is None and sample_question is None and not question_only:
        from scripts.v41_dataset.dataset import default_directory

        dataset_dir = default_directory()
    if dataset_dir is not None:
        from scripts.v41_dspark_eval.dataset_kv import capture_inputs

        if prompts_file is not None or sample_question is not None or question_only:
            raise ValueError("Cannot combine the dataset with custom questions")
        dataset = capture_inputs(dataset_dir, prompt_tokens, output_dir, resumable=resumable,
                                 requests_per_rank=requests_per_rank)
    if decode_anchor not in ("prefill_output", "last_prompt_token"):
        raise ValueError("Unknown decode anchor")
    hold_last = decode_anchor == "last_prompt_token"
    if hold_last and (dataset is None or prompt_tokens != 131072 or requests_per_rank != 1
                      or warmup_steps != 0 or verify_steps != 40 or lm_head_tp != 8 or temperature != 0):
        raise ValueError("Last-token capture requires the original greedy 128K EP8 dataset, TP8 and 0+40")
    request_lines, file_digest = _read_prompts_file(prompts_file, total_reqs)
    if warmup_steps < 0 or not math.isfinite(max_wall_sec) or max_wall_sec < 0:
        raise ValueError("Warmup steps and wall time must be nonnegative")
    if not math.isfinite(temperature) or temperature < 0 or not 0 < top_p <= 1:
        raise ValueError("Expected a nonnegative temperature and top_p in (0, 1]")
    max_chunk_per_part = min(prefill_capacity, max(128, int(prefill_chunk_tokens)))
    chunk_size = max(128, max_chunk_per_part // requests_per_rank // 128 * 128)
    t_run_start = time.perf_counter()
    wd = (workdir or default_workdir()).resolve()
    mdir = (model_dir or default_model_dir()).resolve()
    if dataset is not None and hashlib.sha256((mdir / "tokenizer.json").read_bytes()).hexdigest() != dataset["tokenizer_sha256"]:
        raise ValueError("Checkpoint tokenizer differs from the natural prompt release")
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    pp_dir = prepacked_dir.resolve() if prepacked_dir is not None else (wd / "prepacked")
    pb_dir = (
        prebuilt_dir.resolve()
        if prebuilt_dir is not None
        else (wd / "serving_prebuilt" / f"{engram_mode}_tp{lm_head_tp}")
    )
    if question_only:
        pb_dir = pb_dir / f"chat_pf{prefill_capacity}"

    _ensure_serving_importable(serving_dir, wd)
    faulthandler.enable(file=sys.stderr, all_threads=True)

    from pypto_serving.config.types import (
        DecodeBatch,
        ModelRecord,
        PrefillBatch,
        RuntimeConfig,
        SamplingParams,
    )
    from pypto_serving.model.deepseek_v41.npu_executor import (
        DeepSeekV41DirectoryLoader,
        DeepSeekV41PyptoExecutor,
    )
    from pypto_serving.model.model_loader import ModelLoadRequest
    from scripts.v41_dspark_eval.runtime import host_engram_progress, source_tree_identity
    from scripts.v41_dspark_eval.data_io import repo_root

    t = LOG.text
    devices = parse_device_ids(device, WORLD_SIZE)
    os.environ["PYPTO_DSV41_DP_SIZE"] = str(WORLD_SIZE)
    os.environ["PYPTO_DSV41_LM_HEAD_TP"] = str(lm_head_tp)
    os.environ.setdefault("PYPTO_CACHE", "1")
    os.environ.setdefault("PYPTO_CACHE_DIR", str(wd / "pypto_serving_cache"))

    LOG.detail("ENGRAM", t(
        f"核验 checkpoint 并生成 {engram_mode} 哈希表…",
        f"Checking the checkpoint and generating {engram_mode} hash tables…",
    ))
    engram_tables = build_engram_hash_tables(mdir, mode=engram_mode)
    hash_identity = engram_hash_identity(engram_tables)

    chat_ids = None
    if question_only:
        from pypto_serving.model.tokenizer import load_tokenizer

        if not sample_question:
            raise ValueError("--question-only requires --sample-question")
        chat_ids = _chat_tokens(load_tokenizer(mdir), sample_question)
        prompt_tokens = len(chat_ids)

    headroom = (warmup_steps + verify_steps + 4) * (DSPARK_SPEC_TOKENS + 1) + 256
    max_seq_len = ((prompt_tokens + headroom + 127) // 128) * 128
    if max_seq_len > 1_048_576:
        raise ValueError("Prompt and verification steps exceed the V4.1 context limit")
    checkpoint_id = checkpoint_identity(mdir)

    LOG.banner(
        LOG.text("pypto-serving 推理中间快照与参考轨迹", "pypto-serving KV snapshot and reference trace"),
        {
            LOG.text("并行配置", "Topology"): LOG.text(
                f"EP8  ·  EPLB 关闭  ·  LM-Head TP={lm_head_tp}  ·  设备 {list(devices)}",
                f"EP8  ·  EPLB OFF  ·  LM-Head TP={lm_head_tp}  ·  devices {list(devices)}",
            ),
            "Engram": engram_mode,
            LOG.text("预填充容量 / 卡", "Prefill capacity per card"): prefill_capacity,
            LOG.text("上下文", "Context"): LOG.text(
                f"输入 {prompt_tokens:,} 个 token，最大长度 {max_seq_len:,}，共 {total_reqs} 个请求，每卡 {requests_per_rank} 个",
                f"{prompt_tokens:,} input tokens, limit {max_seq_len:,}, {total_reqs} requests ({requests_per_rank}/rank)",
            ),
            LOG.text("执行计划", "Schedule"): LOG.text(
                f"预填充分块 {chunk_size:,}，预热 {warmup_steps} 步，验证 {verify_steps} 步，"
                f"断点续跑{'开启' if resumable else '关闭'}",
                f"Prefill chunks of {chunk_size:,}, {warmup_steps} warmup and {verify_steps} verification "
                f"steps, resumable={resumable}",
            ),
            LOG.text("输出目录", "Output directory"): str(out_dir),
        },
    )

    with _patch_serving_for_eval(
        model_dir=mdir,
        engram_mode=engram_mode,
        lm_head_tp=lm_head_tp,
        engram_tables=engram_tables,
        prepacked_dir=pp_dir,
        prebuilt_dir=pb_dir,
        prefill_capacity=prefill_capacity,
        save_prebuilt=False,
    ) as serving_build:
        runtime_cfg = RuntimeConfig(
            device="cpu",
            page_size=128,
            max_seq_len=max_seq_len,
            max_batch_size=total_reqs,
            max_num_batched_tokens=prefill_capacity * WORLD_SIZE,
            max_num_batched_tokens_per_partition=prefill_capacity,
            max_prefill_tokens_per_request=prefill_capacity,
            num_speculative_tokens=DSPARK_SPEC_TOKENS,
            chip_runtime="host_build_graph",
            ring_heap=[16 << 30, 0, 0, 0],
            ring_task_window=131072,
            ring_dep_pool=262144,
        )
        LOG.detail("SERVING", t("加载分词器与模型元数据，检查缓存配置…", "Loading tokenizer and model metadata and checking cache geometry…"))
        loaded = DeepSeekV41DirectoryLoader().load(
            ModelLoadRequest(
                model_id="deepseek-v41-flash",
                model_dir=str(mdir),
                runtime_config=runtime_cfg,
            )
        )
        LOG.info("SERVING", t(
            f"正在生成 {total_reqs} 条输入，每条 {prompt_tokens:,} 个 token。",
            f"Tokenizing {total_reqs} prompts of {prompt_tokens:,} tokens each.",
        ))
        if dataset is not None:
            prompts = dataset["prompts"]
        elif chat_ids is None:
            prompts = _make_custom_prompts(
                loaded.tokenizer, num_requests=total_reqs, prompt_tokens=prompt_tokens, request_lines=request_lines,
            )
        else:
            prompts = [chat_ids.copy() for _ in range(total_reqs)]
        sample_context = None if dataset is not None else _sample_prompt(
            loaded.tokenizer, prompts[0], request_lines[0] if request_lines else sample_question,
            custom_context=bool(request_lines) or question_only,
        )
        # Preserve the full input identity and keep its final token out of every prefill chunk.
        prefill_tokens = prompt_tokens - int(hold_last)
        if hold_last and (sample_context is not None or len(prompts) != WORLD_SIZE
                          or any(len(seq) != prompt_tokens for seq in prompts)):
            raise ValueError("Unexpected last-token input")
        record = ModelRecord(
            config=loaded.config,
            runtime=loaded.runtime_model.runtime,
            tokenizer=loaded.tokenizer,
            layer_specs=loaded.layer_specs,
            runtime_model=loaded.runtime_model,
        )
        executor = DeepSeekV41PyptoExecutor(
            platform="a5",
            device_ids=devices,
            pypto_build_dir=str(wd / "pypto_serving_build"),
            lm_head_tp_size=lm_head_tp,
        )
        try:
            LOG.info("SERVING", t(
                f"正在注册 {loaded.model_id}，加载程序、权重与缓存…",
                f"Registering {loaded.model_id} and loading programs, weights and caches…",
            ))
            # e417 Serving still passes reset_persistent_windows while the
            # PR2198 runtime removed that optional constructor keyword. Apply
            # the compatibility shim after Serving has finalized its source
            # paths and before the resident worker is constructed.
            for _module in tuple(sys.modules.values()):
                _worker_cls = getattr(_module, "DistributedWorker", None) if _module is not None else None
                if _worker_cls is None or getattr(_worker_cls, "__name__", "") != "DistributedWorker":
                    continue
                _worker_init = getattr(_worker_cls, "__init__", None)
                if _worker_init is None or getattr(_worker_init, "_v41_pr2198_compat", False):
                    continue
                _original_worker_init = _worker_init
                def _v41_pr2198_worker_init(self, *args, reset_persistent_windows=None, **kwargs):
                    return _original_worker_init(self, *args, **kwargs)
                _v41_pr2198_worker_init._v41_pr2198_compat = True
                _worker_cls.__init__ = _v41_pr2198_worker_init
            started = time.perf_counter()
            with host_engram_progress(engram_mode):
                executor.register_model(loaded.model_id, record)
            runner = executor.runners[loaded.model_id]
            res = runner.resources
            cache_plan = res.cache.plan
            family = cache_plan.family_groups
            elapsed = fmt_duration(time.perf_counter() - started)
            LOG.info("SERVING", t(f"模型注册完成，用时 {elapsed}。", f"Model registered in {elapsed}."))
            req_ids = [f"eval_r{p}_i{i}" for p in range(WORLD_SIZE) for i in range(requests_per_rank)]
            partitions = [p for p in range(WORLD_SIZE) for _ in range(requests_per_rank)]

            group_specs = {g.name: g for g in loaded.runtime_model.runtime.kv_cache_groups}
            req_blocks: list[dict[str, list[int]]] = []
            for idx in range(total_reqs):
                local_slot = idx % requests_per_rank
                per_group = {}
                for g_name, g_spec in group_specs.items():
                    n_blk = g_spec.max_blocks_per_seq
                    per_group[g_name] = list(range(local_slot * n_blk, (local_slot + 1) * n_blk))
                req_blocks.append(per_group)

            sampling_list = [
                SamplingParams(temperature=temperature, top_p=top_p, seed=seed + idx)
                for idx in range(total_reqs)
            ]
            sampling_map = dict(zip(req_ids, sampling_list, strict=True))

            t_pf = time.perf_counter()
            ckpt_dir = out_dir / "_prefill_ckpt"
            ckpt_meta_path = ckpt_dir / "ckpt_meta.pt"
            cache_pools_live = {
                "window_cache_pool": res.cache._full["window_cache_pool"],
                "compressed_cache_pool": res.cache._full["compressed_cache_pool"],
                "index_cache_pool": res.cache._full["index_cache_pool"],
                "index_cache_scale_pool": res.cache._full["index_cache_scale_pool"],
                "state_cache_pool": res.cache._full["state_cache_pool"],
                "draft_window_cache": res.dspark_cache.window_cache,
            }
            device_state_live = {
                "state_tokens": res.dspark_buffers.state.tokens,
                "state_meta": res.dspark_buffers.state.meta,
                "mtp_token_ids_pool": res.dspark_buffers.state.mtp_token_ids_pool,
                "mtp_confidence_pool": res.dspark_buffers.state.mtp_confidence_pool,
                "mtp_logprobs_index_pool": res.dspark_buffers.state.mtp_logprobs_index_pool,
                "mtp_logprobs_pool": res.dspark_buffers.state.mtp_logprobs_pool,
            }

            prompt_hash = hashlib.sha256()
            for seq in prompts:
                prompt_hash.update(torch.tensor(seq, dtype=torch.int32).numpy().tobytes())
            dump_config = {
                "checkpoint_identity": checkpoint_id, "prompt_sha256": prompt_hash.hexdigest(),
                "prompts_file_sha256": file_digest, "question_only": question_only,
                "model_source_identity": source_tree_identity(repo_root() / "models/deepseek_v4_1_flash"),
                "engram_hash_identity": hash_identity,
                "sample_question_sha256": hashlib.sha256(sample_question.encode()).hexdigest() if sample_question else None,
                "serving_build": serving_build, "prefill_capacity_per_rank": prefill_capacity,
                "chunk_size": chunk_size, "max_seq_len": max_seq_len,
                "prompt_tokens": prompt_tokens, "requests_per_rank": requests_per_rank,
                "lm_head_tp": lm_head_tp, "engram_mode": engram_mode,
                "warmup_steps": warmup_steps, "verify_steps": verify_steps,
                "temperature": temperature, "top_p": top_p, "seed": seed,
            }
            if dataset is not None:
                from scripts.v41_dspark_eval.dataset_kv import capture_metadata

                dump_config.update(capture_metadata(dataset, dump_config))
                if hold_last:
                    dump_config.update(prefill_tokens=prefill_tokens, decode_anchor=decode_anchor)
            elif not question_only:
                from scripts.v41_dataset.dataset import default_directory

                dump_config["background_dataset_id"] = default_directory().name
            resume_start = 0
            pool_generation = 0
            if resumable and ckpt_meta_path.is_file():
                t_res = time.perf_counter()
                LOG.info("PREFILL", t("正在检查并恢复预填充断点…", "Checking and restoring the prefill checkpoint…"))
                ckpt = torch.load(ckpt_meta_path, map_location="cpu", weights_only=True)
                if ckpt.get("dump_config") != dump_config:
                    raise ValueError("Checkpoint prompts, model, build or dump settings differ. "
                                     "Use a new output directory or restart with --no-resumable.")
                pool_generation = int(ckpt["pool_generation"])
                resume_start = int(ckpt["next_start"])
                if pool_generation not in (0, 1) or not 0 < resume_start < prefill_tokens or resume_start % chunk_size:
                    raise ValueError("Invalid prefill checkpoint position or generation")
                for index, (pool_name, stacked) in enumerate(cache_pools_live.items(), 1):
                    LOG.detail("KVCACHE", t(
                        f"恢复预填充断点 [{index}/6]  ·  {pool_name}",
                        f"Restoring prefill checkpoint [{index}/6]  ·  {pool_name}",
                    ))
                    restore_tensor_lz4_exact(
                        ckpt_dir / f"pools-{pool_generation}" / pool_name,
                        stacked, ckpt["pool_layouts"][pool_name], worker=res.worker,
                    )
                for st_name, stacked in device_state_live.items():
                    copy_cpu_to_stacked(ckpt["dspark_state_device"][st_name], stacked, res.worker)
                host_st = res.dspark_host_resources.state
                for h_name in ("slot_ids", "generations", "tokens", "meta"):
                    getattr(host_st, h_name).copy_(ckpt["dspark_state_host"][h_name])
                _restore_ledger(runner, ckpt["ledger"])
                res.engram_host.host.history = dict(ckpt["engram_history"])
                res.engram_host.host.raw_history = dict(ckpt["engram_raw_history"])
                res.engram_host.host.history_offsets = dict(ckpt["engram_history_offsets"])
                LOG.info(
                    "PREFILL",
                    LOG.text(
                        f"已恢复预填充进度 {resume_start:,}/{prefill_tokens:,}，用时 {fmt_duration(time.perf_counter() - t_res)}。",
                        f"Resumed prefill checkpoint at pos={resume_start}/{prefill_tokens} in {fmt_duration(time.perf_counter() - t_res)}",
                    ),
                )

            LOG.info("PREFILL", t(
                f"开始预填充，每条请求还需处理 {prefill_tokens - resume_start:,} 个 token，分块上限 {chunk_size:,}。",
                f"Starting prefill with {prefill_tokens - resume_start:,} tokens left per request in chunks of up to {chunk_size:,}.",
            ))
            first_tokens: list[int] = [0] * total_reqs
            for start in range(resume_start, prefill_tokens, chunk_size):
                end = min(start + chunk_size, prefill_tokens)
                clen = end - start
                flat_tokens = torch.tensor([tok for seq in prompts for tok in seq[start:end]], dtype=torch.int64)
                batch = PrefillBatch(
                    request_ids=req_ids,
                    token_ids=flat_tokens,
                    input_embeddings=None,
                    seq_lens=[end] * total_reqs,
                    chunk_lens=[clen] * total_reqs,
                    chunk_offsets=[i * clen for i in range(total_reqs)],
                    chunk_starts=[start] * total_reqs,
                    prompt_lens=[prefill_tokens] * total_reqs,
                    allow_device_greedy_sampling=(temperature <= 1e-6),
                    allow_device_topk_sampling=(temperature > 1e-6),
                    block_ids=[rb[family.window] for rb in req_blocks],
                    block_ids_by_group=req_blocks,
                    read_block_ids_by_group=[{} for _ in range(total_reqs)],
                    cache_partitions=partitions,
                    sampling_params=sampling_map,
                )
                chunk_start = time.perf_counter()
                pf_out = executor.run_prefill(loaded.runtime_model, batch)
                now = time.perf_counter()
                dt_pf = now - t_pf
                tok_s = ((end - resume_start) * total_reqs) / max(dt_pf, 1e-6)
                milestone = start == resume_start or end == prefill_tokens or ((start // chunk_size) + 1) % 4 == 0
                publish = LOG.progress if milestone else LOG.activity
                publish(
                    "PREFILL", end, prefill_tokens,
                    t(f"分块 [{start:,}, {end:,})", f"Chunk [{start:,}, {end:,})"),
                    elapsed_sec=dt_pf if resume_start == 0 else None,
                    extra=t("全局 ", "Global ") + f"{tok_s:.0f} tok/s  ·  "
                    + t("本块 ", "Chunk ") + fmt_duration(now - chunk_start)
                    + t("  ·  总用时 ", "  ·  Total ") + fmt_duration(now - t_run_start),
                )
                if end == prefill_tokens:
                    if hold_last:
                        # The decoder must predict the answer. Its only anchor is the held-out input token.
                        first_tokens = [int(seq[-1]) for seq in prompts]
                    elif hasattr(pf_out, "sampled_token_ids") and pf_out.sampled_token_ids is not None:
                        first_tokens = [int(t) for t in pf_out.sampled_token_ids.reshape(-1).tolist()]
                    elif hasattr(pf_out, "logits") and pf_out.logits is not None:
                        first_tokens = [int(t) for t in pf_out.logits.argmax(dim=-1).tolist()]
                    else:
                        raise RuntimeError(f"Unsupported PrefillResult fields: {dir(pf_out)}")
                elif resumable and max_wall_sec > 0 and (time.perf_counter() - t_run_start) >= max_wall_sec:
                    t_ck = time.perf_counter()
                    LOG.info("PREFILL", t(
                        f"已达到时间预算，正在保存位置 {end:,} 的 6 个缓存池和请求状态。",
                        f"Time budget reached. Saving six cache pools and request state at position {end:,}.",
                    ))
                    # Preserve the last usable generation until the metadata switch commits every pool.
                    next_pools = ckpt_dir / f"pools-{1 - pool_generation}"
                    next_pools.mkdir(parents=True, exist_ok=True)
                    pool_layouts = {
                        pool_name: save_tensor_lz4(next_pools / pool_name, stacked, worker=res.worker)
                        for pool_name, stacked in cache_pools_live.items()
                    }
                    host_st = res.dspark_host_resources.state
                    ckpt_payload = {
                        "next_start": int(end),
                        "pool_generation": 1 - pool_generation,
                        "dump_config": dump_config,
                        "pool_layouts": pool_layouts,
                        "ledger": _serialize_ledger(runner.ledger),
                        "engram_history": {k: v.clone() for k, v in res.engram_host.host.history.items()},
                        "engram_raw_history": {k: list(v) for k, v in res.engram_host.host.raw_history.items()},
                        "engram_history_offsets": dict(res.engram_host.host.history_offsets),
                        "dspark_state_device": {
                            k: copy_stacked_to_cpu(v, res.worker) for k, v in device_state_live.items()
                        },
                        "dspark_state_host": {
                            h_name: getattr(host_st, h_name).clone()
                            for h_name in ("slot_ids", "generations", "tokens", "meta")
                        },
                    }
                    tmp_path = ckpt_dir / "ckpt_meta.pt.tmp"
                    torch.save(ckpt_payload, tmp_path)
                    tmp_path.replace(ckpt_meta_path)
                    shutil.rmtree(ckpt_dir / f"pools-{pool_generation}", ignore_errors=True)
                    LOG.info(
                        "PREFILL",
                        LOG.text(
                            f"已暂停并保存预填充断点 {end:,}/{prefill_tokens:,}，用时 {fmt_duration(time.perf_counter() - t_ck)}。"
                            "再次运行相同命令可继续。",
                            f"PAUSED_CHECKPOINT at pos={end}/{prefill_tokens} saved in {fmt_duration(time.perf_counter() - t_ck)} "
                            "(re-run the exact same command to resume)",
                        ),
                    )
                    return {
                        "status": "paused_checkpoint",
                        "next_start": int(end),
                        "prompt_tokens": int(prompt_tokens),
                        "output_dir": str(out_dir),
                    }

            LOG.detail("PREFILL", t("正在初始化解码请求槽位与锚点…", "Initializing decode request slots and anchors…"))
            executor.finalize_prefill(loaded.runtime_model, req_ids, first_tokens, sampling_list)
            LOG.info(
                "PREFILL",
                LOG.text(
                    f"预填充完成，共 {total_reqs} 个请求，每个请求 {prefill_tokens:,} 个 token，"
                    f"本次用时 {fmt_duration(time.perf_counter() - t_pf)}。",
                    f"Prefill complete ({prefill_tokens} tokens x {total_reqs} reqs) in {fmt_duration(time.perf_counter() - t_pf)}",
                ),
            )

            seq_lens = [prefill_tokens + 1] * total_reqs
            cur_tokens = list(first_tokens)
            eos_id = loaded.tokenizer.eos_token_id
            if first_tokens[0] == eos_id:
                sample_context = None
            if sample_context is not None:
                sample_context.update(prefill_token_id=int(first_tokens[0]), warmup_token_ids=[])

            def _make_decode_batch() -> DecodeBatch:
                return DecodeBatch(
                    request_ids=req_ids,
                    token_ids=torch.tensor(cur_tokens, dtype=torch.int64),
                    hidden_states=None,
                    seq_lens=torch.tensor(seq_lens, dtype=torch.int64),
                    allow_device_greedy_sampling=(temperature <= 1e-6),
                    allow_device_topk_sampling=(temperature > 1e-6),
                    sampling_params=sampling_list,
                    block_ids=[rb[family.window] for rb in req_blocks],
                    block_ids_by_group=req_blocks,
                    cache_partitions=partitions,
                )

            for w_step in range(warmup_steps):
                w_batch = _make_decode_batch()
                w_prep = runner.prepare_decode(loaded.runtime_model, w_batch, buffer_slot=0)
                dec_out = runner.run_prepared_decode(loaded.runtime_model, w_batch, w_prep)
                for i in range(total_reqs):
                    accepted = (
                        dec_out.accepted_token_ids[i]
                        if dec_out.accepted_token_ids
                        else [int(dec_out.sampled_token_ids[i])]
                    )
                    if i == 0 and sample_context is not None:
                        if eos_id in accepted:
                            sample_context = None
                        else:
                            sample_context["warmup_token_ids"].extend(int(token) for token in accepted)
                    seq_lens[i] += len(accepted)
                    cur_tokens[i] = int(accepted[-1])
                LOG.info("WARMUP", LOG.text(
                    f"解码预热完成 {w_step + 1}/{warmup_steps}，首个序列长度为 {seq_lens[0]:,}。",
                    f"Warmup decode step {w_step + 1}/{warmup_steps} complete (seq_len[0]={seq_lens[0]})",
                ))

            slot0 = res.dspark_host_resources.decode_slot(0)
            pool_geometry = {
                "n_layers": 40,
                "c2a_sources": 3,
                "c1a_sources": 1,
                "draft_layers": 3,
                "window_pages_per_source": int(cache_plan.physical_group_blocks[family.window]),
                "c2a_pages_per_source": int(cache_plan.physical_group_blocks[family.c2a]),
                "c1a_pages_per_source": int(cache_plan.physical_group_blocks[family.c1a]),
                "state_slots_per_source": int(cache_plan.physical_request_slots),
                "draft_blocks_per_layer": int(res.dspark_cache.window_cache.full_shape[2]),
                "req_window_pages": int(slot0.cache_tables["target_window"].shape[-1]),
                "req_c2a_pages": int(slot0.cache_tables["target_c2a"].shape[-1]),
                "req_c1a_pages": int(slot0.cache_tables["target_c1a"].shape[-1]),
                "req_draft_pages": int(slot0.cache_tables["draft"].shape[-1]),
                "max_seq_len": int(max_seq_len),
                "prompt_tokens": int(prompt_tokens),
                "dump_seq_lens": list(seq_lens),
                "serving_decode_batch": int(slot0.slot_ids.shape[1]),
                "requests_per_rank": int(requests_per_rank),
                "lm_head_tp": int(lm_head_tp),
                "engram_mode": engram_mode,
            }

            step0_batch = _make_decode_batch()
            prepared0 = runner.prepare_decode(loaded.runtime_model, step0_batch, buffer_slot=0)
            host_meta = {
                "slot_ids": slot0.slot_ids.clone(),
                "generations": slot0.generations.clone(),
                "target_window_table": slot0.cache_tables["target_window"].clone(),
                "target_c2a_table": slot0.cache_tables["target_c2a"].clone(),
                "target_c1a_table": slot0.cache_tables["target_c1a"].clone(),
                "c2a_index_block_table": slot0.cache_tables["target_c2a"].clone(),
                "c1a_index_block_table": slot0.cache_tables["target_c1a"].clone(),
                "state_block_table": slot0.workspace["state_block_table"].clone(),
                "draft_table": slot0.cache_tables["draft"].clone(),
                "sampling_temperatures": slot0.workspace["sampling_temperatures"].clone(),
                "sampling_top_ps": slot0.workspace["sampling_top_ps"].clone(),
                "sampling_seeds": slot0.workspace["sampling_seeds"].clone(),
                "attention_num_tokens": slot0.workspace["attention_num_tokens"].clone(),
                "moe_num_tokens": slot0.workspace["moe_num_tokens"].clone(),
                "engram_token_map": res.engram_host.token_map.clone(),
                "engram_multipliers": res.engram_host.multipliers.clone(),
                "engram_primes": res.engram_host.primes.clone(),
                "engram_offsets": res.engram_host.offsets.clone(),
            }
            validate_engram_inputs(engram_tables, host_meta)
            snapshot_id = uuid4().hex
            staged = out_dir / "_snapshot_next"
            LOG.info("KVCACHE", t(
                "开始保存 6 个 KV 缓存池与 DSpark 状态，按块压缩并写入 CRC32。",
                "Saving six KV pools and DSpark state with block compression and CRC32.",
            ))
            save_full_snapshot(
                staged,
                worker=res.worker,
                cache_pools=cache_pools_live,
                device_state=device_state_live,
                host_meta=host_meta,
                pool_geometry=pool_geometry,
                extra_manifest={
                    "snapshot_id": snapshot_id,
                    "engram_hash_identity": hash_identity,
                    "dump_config": dump_config,
                    "model_dir": str(mdir),
                    "engram_mode": engram_mode,
                    "warmup_steps": warmup_steps,
                    "verify_steps": verify_steps,
                    "temperature": temperature,
                    "top_p": top_p,
                    "seed": seed,
                },
            )

            ref_steps: list[dict[str, Any]] = []
            LOG.info("REFTRACE", t(
                f"开始记录 {verify_steps} 步自然解码，包含首步隐藏状态和各步 MTP 数据。",
                f"Recording {verify_steps} natural decode steps with initial hidden states and per-step MTP data.",
            ))
            t_ref = time.perf_counter()
            for v_step in range(verify_steps):
                if v_step == 0:
                    batch, prepared = step0_batch, prepared0
                else:
                    batch = _make_decode_batch()
                    prepared = runner.prepare_decode(loaded.runtime_model, batch, buffer_slot=0)

                staged_inputs = {
                    "slot_ids": slot0.slot_ids.clone(),
                    "generations": slot0.generations.clone(),
                    "target_window_table": slot0.cache_tables["target_window"].clone(),
                    "target_c2a_table": slot0.cache_tables["target_c2a"].clone(),
                    "target_c1a_table": slot0.cache_tables["target_c1a"].clone(),
                    "c2a_index_block_table": slot0.cache_tables["target_c2a"].clone(),
                    "c1a_index_block_table": slot0.cache_tables["target_c1a"].clone(),
                    "state_block_table": slot0.workspace["state_block_table"].clone(),
                    "draft_table": slot0.cache_tables["draft"].clone(),
                    "sampling_temperatures": slot0.workspace["sampling_temperatures"].clone(),
                    "sampling_top_ps": slot0.workspace["sampling_top_ps"].clone(),
                    "sampling_seeds": slot0.workspace["sampling_seeds"].clone(),
                    "attention_num_tokens": slot0.workspace["attention_num_tokens"].clone(),
                    "moe_num_tokens": slot0.workspace["moe_num_tokens"].clone(),
                }
                dec_out = runner.run_prepared_decode(loaded.runtime_model, batch, prepared)
                acc_counts = slot0.workspace["accepted_counts"].clone()
                step_record: dict[str, Any] = {
                    "step": v_step,
                    "inputs": staged_inputs,
                    "post_state": active_decode_state(
                        lambda name: copy_stacked_to_cpu(device_state_live[name], res.worker),
                        staged_inputs["slot_ids"], requests_per_rank,
                    ),
                    "outputs": {
                        "active_widths": slot0.workspace["active_widths"].clone(),
                        "accepted_counts": acc_counts,
                        "accepted_ids": slot0.workspace["accepted_ids"].clone(),
                        "last_sampled": slot0.workspace["last_sampled"].clone(),
                        "draft_ids": copy_stacked_to_cpu(res.dspark_buffers.decode_workspace["draft_ids"], res.worker),
                        "confidences": copy_stacked_to_cpu(res.dspark_buffers.decode_workspace["confidences"], res.worker),
                        "committed": copy_stacked_to_cpu(res.dspark_buffers.decode_workspace["committed"], res.worker),
                    },
                }
                if v_step == 0:
                    step_record["outputs"]["target_hidden_padded"] = copy_stacked_to_cpu(
                        res.dspark_buffers.decode_workspace["target_hidden_padded"], res.worker,
                    )
                    step_record["outputs"]["draft_head_hidden"] = copy_stacked_to_cpu(
                        res.dspark_buffers.decode_workspace["draft_head_hidden"], res.worker,
                    )
                ref_steps.append(step_record)

                for i in range(total_reqs):
                    accepted = (
                        dec_out.accepted_token_ids[i]
                        if dec_out.accepted_token_ids
                        else [int(dec_out.sampled_token_ids[i])]
                    )
                    seq_lens[i] += len(accepted)
                    cur_tokens[i] = int(accepted[-1])

                step_acc = float(acc_counts[:, :requests_per_rank].float().mean().item())
                LOG.progress(
                    "REFTRACE", v_step + 1, verify_steps,
                    LOG.text(
                        "记录参考解码输出",
                        "Recording reference decode outputs",
                    ),
                    elapsed_sec=time.perf_counter() - t_ref,
                    extra=LOG.text(f"平均接受 {step_acc:.2f}，首序列长度 {seq_lens[0]:,}", f"Mean accepted {step_acc:.2f}, first length {seq_lens[0]:,}"),
                )

            trace = {
                "steps": ref_steps, "verify_steps": verify_steps, "snapshot_id": snapshot_id,
                "engram_hash_identity": hash_identity,
            }
            if sample_context is not None:
                trace["sample_context"] = sample_context
            LOG.detail("REFTRACE", t(
                f"已记录 {len(ref_steps)} 步，正在写入参考轨迹并发布快照。",
                f"Recorded {len(ref_steps)} steps. Writing the reference trace and publishing the snapshot.",
            ))
            torch.save(trace, staged / "reference_trace.pt")
            # The manifest is the completion marker for readers. Publish it after the matching trace.
            (out_dir / "manifest.json").unlink(missing_ok=True)
            (out_dir / "pools").mkdir(exist_ok=True)
            for shard in (staged / "pools").glob("*.lz4b"):
                shard.replace(out_dir / "pools" / shard.name)
            for name in ("dspark_state.pt", "host_meta.pt", "reference_trace.pt", "manifest.json"):
                (staged / name).replace(out_dir / name)
            shutil.rmtree(staged, ignore_errors=True)
            mean_acc = sum(
                float(s["outputs"]["accepted_counts"][:, :requests_per_rank].float().mean().item())
                for s in ref_steps
            ) / max(1, len(ref_steps))
            if ckpt_dir.exists():
                shutil.rmtree(ckpt_dir, ignore_errors=True)
            total_sec = time.perf_counter() - t_run_start
            LOG.info(
                "SERVING",
                LOG.text(
                    f"快照和参考轨迹已保存至 {out_dir}  |  共 {len(ref_steps)} 步，"
                    f"自然接受率 {mean_acc:.3f} token/步，总用时 {fmt_duration(total_sec)}。",
                    f"Dump + reference trace READY -> {out_dir} | {len(ref_steps)} steps "
                    f"(natural mean_acc={mean_acc:.3f} tok/step) in {fmt_duration(total_sec)}",
                ),
            )
            return {
                "status": "completed",
                "output_dir": str(out_dir),
                "prompt_tokens": int(prompt_tokens),
                "dump_seq_lens": pool_geometry["dump_seq_lens"],
                "verify_steps": len(ref_steps),
                "natural_mean_accept_rate": round(mean_acc, 4),
                "elapsed_sec": round(total_sec, 2),
            }
        finally:
            t_close = time.perf_counter()
            LOG.detail("SESSION", t("释放服务端权重、缓存和通信域，关闭工作进程…", "Releasing serving weights, caches and communication domains and stopping workers…"))
            executor.close()
            LOG.detail("SESSION", t("服务端会话已关闭，用时 ", "Serving session closed in ") + fmt_duration(time.perf_counter() - t_close))
