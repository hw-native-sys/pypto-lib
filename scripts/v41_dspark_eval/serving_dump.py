# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""pypto-serving mid-inference KV-cache dumper and reference trace recorder (EP8, EPLB OFF).

Drives pypto-serving on custom prompts with real weights and DeepInfer-aligned Device Engram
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
import json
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
    DEEPINFER_ENGRAM_PARALLEL_SIZE,
    DEEPINFER_ENGRAM_TABLE_ROWS,
    DEVICE_STATE_NAMES,
    DSPARK_SPEC_TOKENS,
    HOST_FULL_ENGRAM_TABLE_ROWS,
    LOG,
    WORLD_SIZE,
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
    fmt_duration,
    fmt_gb,
    fmt_rate,
    load_json,
    open_safetensors_dict,
    parse_device_ids,
    resolve_expert_topology,
    restore_tensor_lz4_exact,
    save_full_snapshot,
    save_tensor_lz4,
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


def _serving_build_identity(serving_package: Path, engram_mode: str, lm_head_tp: int) -> str:
    from scripts.v41_dspark_eval.runtime import source_tree_identity, suite_build_identity

    digest = hashlib.sha256(Path(__file__).read_bytes())
    digest.update(suite_build_identity().encode())
    digest.update(source_tree_identity(serving_package).encode())
    digest.update(f"a5-host_build_graph-{WORLD_SIZE}-{DSPARK_SPEC_TOKENS}-{engram_mode}-{lm_head_tp}".encode())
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


def _sample_prompt(
    tokenizer: Any, prompt: list[int], question: str | None, *, custom_context: bool,
) -> dict[str, Any] | None:
    """Optionally wrap rank 0 request 0 in V4.1 chat format without changing the token budget."""
    if question is not None:
        if not question.strip():
            raise ValueError("--sample-question cannot be empty")
        marker = "{v41_background}"
        template = tokenizer.apply_chat_template(
            [{"role": "user", "content": f"Background:\n{marker}\n\nQuestion:\n{question}"}],
            thinking_mode="chat", add_generation_prompt=True, tokenize=False,
        )
        prefix, separator, suffix = template.partition(marker)
        if not separator or question not in suffix:
            raise ValueError("Serving chat template did not preserve the sample question")
        head, tail = tokenizer.encode(prefix), tokenizer.encode(suffix)
        required = len(head) + len(tail)
        if required > len(prompt):
            raise ValueError(f"--sample-question requires --prompt-tokens >= {required}")
        prompt[:] = head + prompt[:len(prompt) - required] + tail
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


def _make_custom_prompts(
    tokenizer: Any,
    *,
    num_requests: int,
    prompt_tokens: int,
    prompts_file: Path | None = None,
) -> list[list[int]]:
    """Build deterministic real-tokenized prompt sequences of exact length ``prompt_tokens``."""
    base_texts = [
        (
            "You are a senior systems and machine learning engineer analyzing sparse mixture-of-experts "
            "transformers and speculative decoding on Ascend NPU accelerators. Explain step by step how "
            "key-value cache compression, sliding-window attention, hyper-connections, and Markov draft "
            "proposals interact during long-context autoregressive decoding. Include concrete mathematical "
            "definitions, memory bandwidth calculations, and synchronization invariants.\n\n"
        ),
        (
            "In distributed deep learning inference, expert parallelism partitions routed feed-forward "
            "experts across accelerator cards while data parallelism shards independent user requests. "
            "When expert load balancing introduces redundant physical replicas for hot experts, each rank "
            "maintains a logical-to-physical mapping table and replica counts per layer. Analyze the "
            "communication volume and tail latency behavior across batch sizes from 8 to 256.\n\n"
        ),
        (
            "Write a comprehensive technical monograph covering modern compiler design for tile-based "
            "matrix multiplication engines, double-buffered DMA pipelines, explicit event synchronization, "
            "block-scaled MXFP4 and MXFP8 quantization formats, and deterministic rejection sampling for "
            "multi-token speculative verification.\n\n"
        ),
        (
            "Derive the rotary positional embedding equations with YaRN context extension up to one "
            "million tokens, contrasting full compressed attention layers against local sliding-window "
            "attention layers and analyzing numerical stability under bfloat16 and float32 accumulation.\n\n"
        ),
    ]
    if prompts_file is not None:
        raw_lines = [ln.strip() for ln in prompts_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if raw_lines:
            base_texts = raw_lines

    backend = getattr(tokenizer, "tokenizer", tokenizer)
    backend = getattr(backend, "_tokenizer", backend)
    backend = getattr(backend, "backend_tokenizer", backend)

    sequences: list[list[int]] = []
    for i in range(num_requests):
        text = base_texts[i % len(base_texts)]
        header = f"[Eval Request #{i} | Context={prompt_tokens} tokens]\n"
        enc = backend.encode(header + text)
        ids = list(enc.ids if hasattr(enc, "ids") else enc)
        if not ids:
            raise ValueError("Tokenizer produced empty prompt")
        out = list(ids)
        chunk_idx = 1
        while len(out) < prompt_tokens:
            sep = backend.encode(
                f"\n--- Section {i}.{chunk_idx} ---\n" + base_texts[(i + chunk_idx) % len(base_texts)]
            )
            sep_ids = list(sep.ids if hasattr(sep, "ids") else sep)
            out.extend(sep_ids)
            chunk_idx += 1
        sequences.append(out[:prompt_tokens])
    return sequences


@contextmanager
def _patch_serving_for_eval(
    *,
    model_dir: Path,
    engram_mode: str,
    lm_head_tp: int,
    engram_tables: Any,
    prepacked_dir: Path | None,
    prebuilt_dir: Path | None = None,
    save_prebuilt: bool = False,
):
    """Non-invasively adapt pypto-serving in memory (zero edits to pypto-serving source tree).

    1) When ``engram_mode == 'deepinfer'``, bind DeepInfer Device Engram (16M real rows, group=4).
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

    orig_load_seg = srv_runner.load_segment_modules
    orig_precompile_load_seg = srv_precompile.load_segment_modules
    orig_kc_compile = srv_compiler.KernelCompiler.compile
    orig_host_engram_init = srv_meta.HostEngramResources.__init__
    orig_res_engram_cls = srv_meta.ResidentEngramWeights
    orig_stream_slices = srv_runner._stream_decode_weight_slices
    orig_res_full_weights_wl = srv_wl.ResidentFullDecodeWeights
    orig_res_full_weights_res = srv_res.ResidentFullDecodeWeights
    orig_res_dspark_weights = srv_res.ResidentDSparkWeights
    orig_res_dspark_embed = srv_res.ResidentDSparkEmbedding
    orig_v41_res_init = srv_res.V41ResidentResources.__init__
    mapped_files_ref: list[Any] = []
    build_id = _serving_build_identity(Path(srv_runner.__file__).resolve().parents[2], engram_mode, lm_head_tp)

    try:
        if prebuilt_dir is not None:
            pb_root = Path(prebuilt_dir).resolve()

            def _patched_kc_compile(self, name: str, jit_fn: object, **compile_kwargs: Any) -> L3Callable:
                from pypto.ir.distributed_compiled_program import DistributedCompiledProgram

                target_dc = self._run_config.distributed_config
                prog_dir = pb_root / name
                compiled_sub = prog_dir / "compiled"
                ready_file = prog_dir / "ready.txt"
                if (ready_file.is_file() and (compiled_sub / "distributed_meta.json").is_file()
                        and (compiled_sub / "binary_manifest.json").is_file()
                        and ready_file.read_text(encoding="utf-8").strip() == build_id):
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
                    return spec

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

                return orig_kc_compile(self, name, jit_fn, **compile_kwargs)

            srv_compiler.KernelCompiler.compile = _patched_kc_compile

        def _patched_load_segment_modules(lib_root, topology):
            model_path = Path(lib_root).resolve() / "models/deepseek_v4_1_flash"
            if (topology.world, topology.dp, topology.lm_head_tp) != (WORLD_SIZE, WORLD_SIZE, lm_head_tp):
                raise ValueError("Serving topology disagrees with the requested EP8/DP8 and LM-head TP")
            storage, parallel, rows = {
                "deepinfer": ("device", DEEPINFER_ENGRAM_PARALLEL_SIZE, DEEPINFER_ENGRAM_TABLE_ROWS),
                "host-full": ("host", 0, HOST_FULL_ENGRAM_TABLE_ROWS),
            }[engram_mode]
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

        if engram_mode == "deepinfer":

            def _patched_host_engram_init(self, mdir, topology, tokenizer, *, compiled_rows):
                from pypto_serving.model.deepseek_v41.engram import HostEngram
                from pypto_serving.model.deepseek_v41.weight_loader import V41WeightLoader
                from pypto_serving.model.deepseek_v41.weight_spec import pack_mx_scale

                loader = V41WeightLoader(
                    mdir, tp_size=1, tp_rank=0, ep_size=topology.world, ep_rank=0, max_load_bytes=8 << 30,
                )
                cfg = json.loads((Path(mdir) / "config.json").read_text(encoding="utf-8"))["text_config"]
                self.host = HostEngram(loader, tokenizer, cfg)
                self.host.token_map = engram_tables.token_map.to(torch.int64)
                self.host.multipliers = engram_tables.multipliers.to(torch.int64)
                self.host.primes = engram_tables.primes.reshape(2, 3, 8).to(torch.int64)
                self.host.offsets = engram_tables.offsets.to(torch.int64)
                self.window_sources = None
                self._eval_model_dir = Path(mdir).resolve()
                self._eval_tables = engram_tables

                heads_file = (
                    prepacked_dir / "shared_backbone/heads_and_engram.safetensors"
                    if mapped_files_ref
                    else None
                )
                if heads_file is not None and heads_file.is_file():
                    heads = open_safetensors_dict(heads_file)
                    raw_wkv = heads["engram_wkv"]
                    raw_wkv_scale = heads["engram_wkv_scale"]
                    raw_weight = heads["engram_weight"]
                else:
                    layers = self.host.layout.layer_ids
                    wkv_v, scale_v, gate_v = [], [], []
                    for layer in layers:
                        wkv = loader.store.load_tensor(f"layers.{layer}.engram.wkv.weight")
                        sc = loader.store.load_tensor(f"layers.{layer}.engram.wkv.scale")
                        q = loader.store.load_tensor(f"layers.{layer}.engram.q_weight").float()
                        k = loader.store.load_tensor(f"layers.{layer}.engram.k_weight").float()
                        wkv_v.append(wkv.t().contiguous())
                        scale_v.append(
                            pack_mx_scale(sc.view(torch.uint8).t().repeat_interleave(32, dim=1))
                            .view(torch.float8_e8m0fnu)
                        )
                        gate_v.append((q * k).to(torch.float32))
                    from models.deepseek_v4_1_flash.engram import pack_engram_projection

                    raw_wkv, raw_wkv_scale = pack_engram_projection(torch.stack(wkv_v), torch.cat(scale_v, dim=0))
                    raw_weight = torch.stack(gate_v)

                def _shared(val):
                    return val.unsqueeze(0).expand(topology.world, *val.shape).contiguous().share_memory_()

                self.wkv = _shared(raw_wkv)
                self.wkv_scale = _shared(raw_wkv_scale)
                self.weight = _shared(raw_weight)
                self.token_map = engram_tables.token_map.to(torch.int32).contiguous().share_memory_()
                self.multipliers = engram_tables.multipliers.to(torch.int64).contiguous().share_memory_()
                self.primes = engram_tables.primes.to(torch.int32).contiguous().share_memory_()
                self.offsets = engram_tables.offsets.to(torch.int32).contiguous().share_memory_()

            srv_meta.HostEngramResources.__init__ = _patched_host_engram_init

            class _DeepInferResidentEngramWeights:
                def __init__(self, worker, host, *, external_domain=False):
                    self.worker = worker
                    self.host = host
                    self._owned = []
                    self._dev_engram = None
                    self.scales = None
                    self.payload = None
                    try:
                        for v in (host.wkv, host.wkv_scale, host.weight):
                            self._owned.append(worker.alloc_stacked_tensor(v))
                        if external_domain:
                            self._dev_engram = ResidentDeviceEngram(
                                worker, host._eval_model_dir, host._eval_tables, world_size=WORLD_SIZE,
                            )
                            self.scales = self._dev_engram.scales
                            self.payload = self._dev_engram.payload
                    except BaseException:
                        self.close()
                        raise

                @property
                def wkv(self):
                    return self._owned[0]

                @property
                def wkv_scale(self):
                    return self._owned[1]

                @property
                def weight(self):
                    return self._owned[2]

                def close(self):
                    if self._dev_engram is not None:
                        self._dev_engram.close()
                        self._dev_engram = None
                    for v in reversed(self._owned):
                        self.worker.free_stacked_tensor(v)
                    self._owned.clear()

            srv_meta.ResidentEngramWeights = _DeepInferResidentEngramWeights
            srv_res.ResidentEngramWeights = _DeepInferResidentEngramWeights

        ep8_topo = resolve_expert_topology(8, False)
        if (
            prepacked_dir is not None
            and (prepacked_dir / "shared_backbone/manifest.json").is_file()
            and (prepacked_dir / "routed" / ep8_topo.weight_profile / "manifest.json").is_file()
        ):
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
                    return base_wf(programs, run_config, extra + tuple(inherited), **wk)

                r_kwargs["worker_factory"] = _wf_with_mapped
                return orig_v41_res_init(self, *r_args, **r_kwargs)

            srv_res.V41ResidentResources.__init__ = _wrapped_v41_res_init

            def _fast_stream_decode_weight_slices(mdir, layout, topology):
                if False:
                    yield None

            def _ptr_of(shard):
                return int(shard.data_ptr() if callable(shard.data_ptr) else shard.data_ptr)

            def _copy_chunked(worker, dst_ptr: int, src_ptr: int, nbytes: int, rank: int, max_chunk: int = 256 << 20):
                for off in range(0, nbytes, max_chunk):
                    sz = min(max_chunk, nbytes - off)
                    worker.copy_to(dst_ptr, src_ptr + off, sz, dst_offset=off, worker_id=rank)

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
                                        worker, _ptr_of(_sh[r]), _sp, _nb, r,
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
                                        _copy_chunked(worker, _ptr_of(routed_shards[name][r]), src_ptr, nbytes, r)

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
                    with ThreadPoolExecutor(max_workers=world) as pool:
                        def _upload_mapped_rep(abi_name: str, mf: Any, src_key: str) -> int:
                            src_ptr, nbytes, shape, dtype = mf.tensor_span(src_key)
                            shards = [worker.alloc_tensor(shape, dtype, worker_id=r) for r in range(world)]
                            for r, s in enumerate(shards):
                                self._owned.append((r, s))
                            list(pool.map(
                                lambda r: _copy_chunked(worker, _ptr_of(shards[r]), src_ptr, nbytes, r),
                                range(world),
                            ))
                            self.tensors[abi_name] = StackedDeviceTensor(tuple(shards), (world, *shape), tuple(range(world)))
                            return nbytes * world

                        for src_k, target_k in (
                            ("draft_main_proj_weight", "main_proj_weight"),
                            ("draft_main_proj_scale", "main_proj_scale"),
                            ("draft_main_norm_weight", "main_norm_weight"),
                            ("markov_final_norm_weight", "final_norm_weight"),
                            ("markov_markov_w1", "markov_w1"),
                            ("markov_markov_w2", "markov_w2"),
                            ("markov_confidence_weight", "confidence_weight"),
                        ):
                            total_b8 += _upload_mapped_rep(target_k, mapped_files.heads, src_k)
                        for src_k in mapped_files.draft_shared.header:
                            total_b8 += _upload_mapped_rep(src_k.removeprefix("draft_"), mapped_files.draft_shared, src_k)

                        draft_routed_keys = (
                            "draft_gate_weight", "draft_correction_bias",
                            "draft_routed_w1", "draft_routed_w1_scale",
                            "draft_routed_w2", "draft_routed_w2_scale",
                            "draft_routed_w3", "draft_routed_w3_scale",
                        )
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
                                _copy_chunked(worker, _ptr_of(per_key[k][r]), src_ptr, nbytes, r)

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
                    shards = [worker.alloc_tensor(shape, dtype, worker_id=r) for r in range(world)]
                    for r, s in enumerate(shards):
                        self._owned.append((r, s))
                    with ThreadPoolExecutor(max_workers=world) as pool:
                        list(pool.map(
                            lambda r: _copy_chunked(worker, _ptr_of(shards[r]), src_ptr, nbytes, r),
                            range(world),
                        ))
                    self.tensor = StackedDeviceTensor(tuple(shards), (world, *shape), tuple(range(world)))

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
        srv_compiler.KernelCompiler.compile = orig_kc_compile
        srv_meta.HostEngramResources.__init__ = orig_host_engram_init
        srv_meta.ResidentEngramWeights = orig_res_engram_cls
        srv_res.ResidentEngramWeights = orig_res_engram_cls
        srv_runner._stream_decode_weight_slices = orig_stream_slices
        srv_wl.ResidentFullDecodeWeights = orig_res_full_weights_wl
        srv_res.ResidentFullDecodeWeights = orig_res_full_weights_res
        srv_res.ResidentDSparkWeights = orig_res_dspark_weights
        srv_res.ResidentDSparkEmbedding = orig_res_dspark_embed
        srv_res.V41ResidentResources.__init__ = orig_v41_res_init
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
    engram_mode: str = "deepinfer",
    lm_head_tp: int = 8,
) -> Path:
    """Compile and L2-prebuild pypto-serving's V4.1 programs offline on CPU (zero NPU time)."""
    wd = (workdir or default_workdir()).resolve()
    mdir = (model_dir or default_model_dir()).resolve()
    pypto_lib = _ensure_serving_importable(serving_dir, wd)
    from pypto_serving.model.deepseek_v41.precompile import precompile_v41_programs

    pb_dir = (
        prebuilt_dir.resolve()
        if prebuilt_dir is not None
        else (wd / "serving_prebuilt" / f"{engram_mode}_tp{lm_head_tp}")
    )
    pb_dir.mkdir(parents=True, exist_ok=True)
    os.environ["PYPTO_DSV41_DP_SIZE"] = str(WORLD_SIZE)
    os.environ["PYPTO_DSV41_LM_HEAD_TP"] = str(lm_head_tp)
    os.environ["PYPTO_BENCH"] = "0"

    LOG.banner(
        LOG.text("pypto-serving 离线预编译", "pypto-serving offline CPU precompile"),
        {
            LOG.text("Engram 模式", "Engram mode"): engram_mode,
            "LM-Head TP": lm_head_tp,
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
        save_prebuilt=True,
    ):
        compiled = precompile_v41_programs(
            platform="a5",
            dp=WORLD_SIZE,
            max_num_batched_tokens=4096,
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
    verify_steps: int = 16,
    lm_head_tp: int = 8,
    engram_mode: str = "deepinfer",
    temperature: float = 0.0,
    top_p: float = 1.0,
    seed: int = 2026,
    prompts_file: Path | None = None,
    resumable: bool = False,
    max_wall_sec: float = 0.0,
    sample_question: str | None = None,
) -> dict[str, Any]:
    """Run pypto-serving prefill + warmup, dump real 6-pool KV cache, and record reference decode steps."""
    if prompt_tokens <= 0 or prefill_chunk_tokens <= 0 or verify_steps <= 0:
        raise ValueError("Prompt size, prefill chunk size, and verification step count must be positive")
    if not 1 <= requests_per_rank <= 16:
        raise ValueError("Serving supports 1 to 16 requests per rank")
    if warmup_steps < 0 or not math.isfinite(max_wall_sec) or max_wall_sec < 0:
        raise ValueError("Warmup steps and wall time must be nonnegative")
    if not math.isfinite(temperature) or temperature < 0 or not 0 < top_p <= 1:
        raise ValueError("Expected a nonnegative temperature and top_p in (0, 1]")
    t_run_start = time.perf_counter()
    wd = (workdir or default_workdir()).resolve()
    mdir = (model_dir or default_model_dir()).resolve()
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    pp_dir = prepacked_dir.resolve() if prepacked_dir is not None else (wd / "prepacked")
    pb_dir = (
        prebuilt_dir.resolve()
        if prebuilt_dir is not None
        else (wd / "serving_prebuilt" / f"{engram_mode}_tp{lm_head_tp}")
    )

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

    devices = parse_device_ids(device, WORLD_SIZE)
    os.environ["PYPTO_DSV41_DP_SIZE"] = str(WORLD_SIZE)
    os.environ["PYPTO_DSV41_LM_HEAD_TP"] = str(lm_head_tp)
    os.environ.setdefault("PYPTO_CACHE", "1")
    os.environ.setdefault("PYPTO_CACHE_DIR", str(wd / "pypto_serving_cache"))

    engram_tables = build_engram_hash_tables(
        mdir,
        mode=engram_mode,
        table_rows=(DEEPINFER_ENGRAM_TABLE_ROWS if engram_mode == "deepinfer" else HOST_FULL_ENGRAM_TABLE_ROWS),
        parallel_size=(DEEPINFER_ENGRAM_PARALLEL_SIZE if engram_mode == "deepinfer" else 0),
        world_size=WORLD_SIZE,
    )

    total_reqs = WORLD_SIZE * requests_per_rank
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
            LOG.text("上下文", "Context"): LOG.text(
                f"输入 {prompt_tokens:,} 个 token，最大长度 {max_seq_len:,}，共 {total_reqs} 个请求，每卡 {requests_per_rank} 个",
                f"{prompt_tokens:,} input tokens, limit {max_seq_len:,}, {total_reqs} requests ({requests_per_rank}/rank)",
            ),
            LOG.text("执行计划", "Schedule"): LOG.text(
                f"预填充分块 {prefill_chunk_tokens:,}，预热 {warmup_steps} 步，验证 {verify_steps} 步，"
                f"断点续跑{'开启' if resumable else '关闭'}",
                f"Prefill chunks of {prefill_chunk_tokens:,}, {warmup_steps} warmup and {verify_steps} verification "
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
        save_prebuilt=False,
    ) as serving_build:
        runtime_cfg = RuntimeConfig(
            device="cpu",
            page_size=128,
            max_seq_len=max_seq_len,
            max_batch_size=total_reqs,
            max_num_batched_tokens=4096 * WORLD_SIZE,
            max_num_batched_tokens_per_partition=4096,
            max_prefill_tokens_per_request=4096,
            num_speculative_tokens=DSPARK_SPEC_TOKENS,
            chip_runtime="host_build_graph",
            ring_heap=[16 << 30, 0, 0, 0],
            ring_task_window=131072,
            ring_dep_pool=262144,
        )
        loaded = DeepSeekV41DirectoryLoader().load(
            ModelLoadRequest(
                model_id="deepseek-v41-flash",
                model_dir=str(mdir),
                runtime_config=runtime_cfg,
            )
        )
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
            executor.register_model(loaded.model_id, record)
            runner = executor.runners[loaded.model_id]
            res = runner.resources
            cache_plan = res.cache.plan
            family = cache_plan.family_groups

            prompts = _make_custom_prompts(
                loaded.tokenizer,
                num_requests=total_reqs,
                prompt_tokens=prompt_tokens,
                prompts_file=prompts_file,
            )
            sample_context = _sample_prompt(
                loaded.tokenizer, prompts[0], sample_question, custom_context=prompts_file is not None,
            )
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
            max_chunk_per_part = min(4096, max(128, int(prefill_chunk_tokens)))
            chunk_size = min(max_chunk_per_part, max(128, max_chunk_per_part // requests_per_rank))
            chunk_size = max(128, (chunk_size // 128) * 128)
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
                "sample_question_sha256": hashlib.sha256(sample_question.encode()).hexdigest() if sample_question else None,
                "serving_build": serving_build, "chunk_size": chunk_size, "max_seq_len": max_seq_len,
                "prompt_tokens": prompt_tokens, "requests_per_rank": requests_per_rank,
                "lm_head_tp": lm_head_tp, "engram_mode": engram_mode,
                "warmup_steps": warmup_steps, "verify_steps": verify_steps,
                "temperature": temperature, "top_p": top_p, "seed": seed,
            }
            resume_start = 0
            pool_generation = 0
            if resumable and ckpt_meta_path.is_file():
                t_res = time.perf_counter()
                ckpt = torch.load(ckpt_meta_path, map_location="cpu", weights_only=True)
                if ckpt.get("dump_config") != dump_config:
                    raise ValueError("Checkpoint prompts, model, build or dump settings differ. "
                                     "Use a new output directory or restart with --no-resumable.")
                pool_generation = int(ckpt["pool_generation"])
                resume_start = int(ckpt["next_start"])
                if pool_generation not in (0, 1) or not 0 < resume_start < prompt_tokens or resume_start % chunk_size:
                    raise ValueError("Invalid prefill checkpoint position or generation")
                for pool_name, stacked in cache_pools_live.items():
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
                        f"已恢复预填充进度 {resume_start:,}/{prompt_tokens:,}，用时 {fmt_duration(time.perf_counter() - t_res)}。",
                        f"Resumed prefill checkpoint at pos={resume_start}/{prompt_tokens} in {fmt_duration(time.perf_counter() - t_res)}",
                    ),
                )

            first_tokens: list[int] = [0] * total_reqs
            for start in range(resume_start, prompt_tokens, chunk_size):
                end = min(start + chunk_size, prompt_tokens)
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
                    prompt_lens=[prompt_tokens] * total_reqs,
                    allow_device_greedy_sampling=(temperature <= 1e-6),
                    allow_device_topk_sampling=(temperature > 1e-6),
                    block_ids=[rb[family.window] for rb in req_blocks],
                    block_ids_by_group=req_blocks,
                    read_block_ids_by_group=[{} for _ in range(total_reqs)],
                    cache_partitions=partitions,
                    sampling_params=sampling_map,
                )
                pf_out = executor.run_prefill(loaded.runtime_model, batch)
                if start == resume_start or end == prompt_tokens or ((start // chunk_size) + 1) % 4 == 0:
                    done_this_pass = end - resume_start
                    dt_pf = time.perf_counter() - t_pf
                    tok_s = (done_this_pass * total_reqs) / max(dt_pf, 1e-6)
                    LOG.progress(
                        "PREFILL", end, prompt_tokens,
                        LOG.text(
                            f"分块 [{start:,}, {end:,})",
                            f"Chunk [{start:,}, {end:,})",
                        ),
                        elapsed_sec=dt_pf if resume_start == 0 else None,
                        extra=LOG.text("全局 ", "Global ") + f"{tok_s:.0f} tok/s  ·  " + fmt_duration(time.perf_counter() - t_run_start),
                    )
                if end == prompt_tokens:
                    if hasattr(pf_out, "sampled_token_ids") and pf_out.sampled_token_ids is not None:
                        first_tokens = [int(t) for t in pf_out.sampled_token_ids.reshape(-1).tolist()]
                    elif hasattr(pf_out, "logits") and pf_out.logits is not None:
                        first_tokens = [int(t) for t in pf_out.logits.argmax(dim=-1).tolist()]
                    else:
                        raise RuntimeError(f"Unsupported PrefillResult fields: {dir(pf_out)}")
                elif resumable and max_wall_sec > 0 and (time.perf_counter() - t_run_start) >= max_wall_sec:
                    t_ck = time.perf_counter()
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
                            f"已暂停并保存预填充断点 {end:,}/{prompt_tokens:,}，用时 {fmt_duration(time.perf_counter() - t_ck)}。"
                            "再次运行相同命令可继续。",
                            f"PAUSED_CHECKPOINT at pos={end}/{prompt_tokens} saved in {fmt_duration(time.perf_counter() - t_ck)} "
                            "(re-run the exact same command to resume)",
                        ),
                    )
                    return {
                        "status": "paused_checkpoint",
                        "next_start": int(end),
                        "prompt_tokens": int(prompt_tokens),
                        "output_dir": str(out_dir),
                    }

            executor.finalize_prefill(loaded.runtime_model, req_ids, first_tokens, sampling_list)
            LOG.info(
                "PREFILL",
                LOG.text(
                    f"预填充完成，共 {total_reqs} 个请求，每个请求 {prompt_tokens:,} 个 token，"
                    f"本次用时 {fmt_duration(time.perf_counter() - t_pf)}，前四个请求的首个 token ID 为 {first_tokens[:4]}。",
                    f"Prefill complete ({prompt_tokens} tokens x {total_reqs} reqs) in {fmt_duration(time.perf_counter() - t_pf)} "
                    f"| first_tokens[:4]={first_tokens[:4]}",
                ),
            )

            seq_lens = [prompt_tokens + 1] * total_reqs
            cur_tokens = list(first_tokens)
            eos_id = loaded.tokenizer.eos_token_id
            if first_tokens[0] == eos_id:
                sample_context = None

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
                    if i == 0 and eos_id in accepted:
                        sample_context = None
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
            snapshot_id = uuid4().hex
            staged = out_dir / "_snapshot_next"
            save_full_snapshot(
                staged,
                worker=res.worker,
                cache_pools=cache_pools_live,
                device_state=device_state_live,
                host_meta=host_meta,
                pool_geometry=pool_geometry,
                extra_manifest={
                    "snapshot_id": snapshot_id,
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

            trace = {"steps": ref_steps, "verify_steps": verify_steps, "snapshot_id": snapshot_id}
            if sample_context is not None:
                trace["sample_context"] = sample_context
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
            executor.close()
