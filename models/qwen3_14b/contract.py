# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Qwen3-14B external contract, colocated with the kernel entry points."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pypto.language as pl

from constants import QWEN3_14B, QWEN3_14B_TILING
from contract.base import (
    ContractRegistration,
    KernelSpec,
    LoadedKernelModules,
    ModelId,
    ModelContract,
    TensorArgSpec,
)
from weights import prepare_qwen3_weights

if TYPE_CHECKING:
    import torch


_KERNEL_DIR = Path(__file__).resolve().parent

prefill_fwd: Any | None = None
decode_fwd: Any | None = None
decode_logits: Any | None = None
greedy_sample_fwd: Any | None = None
decode_feedback_fwd: Any | None = None


def _arg(
    name: str,
    dtype: str,
    shape: tuple[str | int, ...],
    direction: str = "in",
) -> TensorArgSpec:
    return TensorArgSpec(name=name, dtype=dtype, shape=shape, direction=direction)


_PREFILL_ARGS = (
    _arg("input_ids", "int32", ("PREFILL_TOKENS",)),
    _arg("seq_lens", "int32", ("BATCH",)),
    _arg("chunk_lens", "int32", ("BATCH",)),
    _arg("chunk_offsets", "int32", ("BATCH",)),
    _arg("input_rms_weight", "fp32", ("L", "H")),
    _arg("wq", "bf16", ("L*H", "H")),
    _arg("wk", "bf16", ("L*H", "KVH")),
    _arg("wv", "bf16", ("L*H", "KVH")),
    _arg("q_norm_weight", "fp32", ("L", "D")),
    _arg("k_norm_weight", "fp32", ("L", "D")),
    _arg("rope_cos", "fp32", ("MAX_SEQ", "D")),
    _arg("rope_sin", "fp32", ("MAX_SEQ", "D")),
    _arg("block_table", "int32", ("BLOCK_TABLE_FLAT",)),
    _arg("slot_mapping", "int32", ("PREFILL_TOKENS",)),
    _arg("wo", "bf16", ("L*H", "H")),
    _arg("w_gate", "bf16", ("L*H", "I")),
    _arg("w_up", "bf16", ("L*H", "I")),
    _arg("w_down", "bf16", ("L*I", "H")),
    _arg("post_rms_weight", "fp32", ("L", "H")),
    _arg("final_norm_weight", "fp32", (1, "H")),
    _arg("lm_head_weight", "bf16", ("VOCAB", "H")),
    _arg("embed_weight", "bf16", ("VOCAB", "H")),
    _arg("k_cache", "bf16", ("KV_CACHE_ROWS", "D"), "inout"),
    _arg("v_cache", "bf16", ("KV_CACHE_ROWS", "D"), "inout"),
    _arg("out", "fp32", ("BATCH", "VOCAB"), "out"),
)

_DECODE_ARGS = (
    _arg("input_rms_weight", "fp32", ("L", "H")),
    _arg("wq", "bf16", ("L*H", "H")),
    _arg("wk", "bf16", ("L*H", "KVH")),
    _arg("wv", "bf16", ("L*H", "KVH")),
    _arg("q_norm_weight", "fp32", ("L", "D")),
    _arg("k_norm_weight", "fp32", ("L", "D")),
    _arg("seq_lens", "int32", ("BATCH",)),
    _arg("block_table", "int32", ("BLOCK_TABLE_FLAT",)),
    _arg("slot_mapping", "int32", ("BATCH",)),
    _arg("rope_cos", "fp32", ("MAX_SEQ", "D")),
    _arg("rope_sin", "fp32", ("MAX_SEQ", "D")),
    _arg("wo", "bf16", ("L*H", "H")),
    _arg("w_gate", "bf16", ("L*H", "I")),
    _arg("w_up", "bf16", ("L*H", "I")),
    _arg("w_down", "bf16", ("L*I", "H")),
    _arg("post_rms_weight", "fp32", ("L", "H")),
    _arg("final_norm_weight", "fp32", (1, "H")),
    _arg("lm_head_weight", "bf16", ("VOCAB", "H")),
    _arg("embed_weight", "bf16", ("VOCAB", "H")),
    _arg("sampled_ids_in", "int32", ("BATCH", "SAMPLED_IDS_PAD")),
    _arg("k_cache", "bf16", ("KV_CACHE_ROWS", "D"), "inout"),
    _arg("v_cache", "bf16", ("KV_CACHE_ROWS", "D"), "inout"),
    _arg("out", "fp32", ("BATCH", "VOCAB"), "out"),
    _arg("sampled_ids", "int32", ("BATCH", "SAMPLED_IDS_PAD"), "out"),
    _arg("next_hidden", "bf16", ("BATCH", "H"), "out"),
)


def bind_qwen3_kernel_functions(
    *,
    prefill_fwd: Any,
    decode_fwd: Any,
    greedy_sample_fwd: Any,
    decode_feedback_fwd: Any | None = None,
    decode_logits: Any | None = None,
) -> None:
    """Bind ordinary kernels and optional logits-only and feedback stages.

    Omitting an optional entry clears its previous loader binding. Runtime
    builders reject an optional stage until its entry has been supplied.
    """
    globals()["prefill_fwd"] = prefill_fwd
    globals()["decode_fwd"] = decode_fwd
    globals()["decode_logits"] = decode_logits
    globals()["greedy_sample_fwd"] = greedy_sample_fwd
    globals()["decode_feedback_fwd"] = decode_feedback_fwd


@pl.jit.host
def qwen3_prefill_host(
    input_ids: pl.Tensor,
    seq_lens: pl.Tensor,
    chunk_lens: pl.Tensor,
    chunk_offsets: pl.Tensor,
    input_rms_weight: pl.Tensor,
    wq: pl.Tensor,
    wk: pl.Tensor,
    wv: pl.Tensor,
    q_norm_weight: pl.Tensor,
    k_norm_weight: pl.Tensor,
    rope_cos: pl.Tensor,
    rope_sin: pl.Tensor,
    block_table: pl.Tensor,
    slot_mapping: pl.Tensor,
    wo: pl.Tensor,
    w_gate: pl.Tensor,
    w_up: pl.Tensor,
    w_down: pl.Tensor,
    post_rms_weight: pl.Tensor,
    final_norm_weight: pl.Tensor,
    lm_head_weight: pl.Tensor,
    embed_weight: pl.Tensor,
    k_cache: pl.InOut[pl.Tensor],
    v_cache: pl.InOut[pl.Tensor],
    out: pl.Out[pl.Tensor],
) -> None:
    prefill_fwd(
        input_ids,
        seq_lens,
        chunk_lens,
        chunk_offsets,
        input_rms_weight,
        wq,
        wk,
        wv,
        q_norm_weight,
        k_norm_weight,
        rope_cos,
        rope_sin,
        block_table,
        slot_mapping,
        wo,
        w_gate,
        w_up,
        w_down,
        post_rms_weight,
        final_norm_weight,
        lm_head_weight,
        embed_weight,
        k_cache,
        v_cache,
        out,
        worker=0,
    )


@pl.jit.host
def qwen3_decode_host(
    input_rms_weight: pl.Tensor,
    wq: pl.Tensor,
    wk: pl.Tensor,
    wv: pl.Tensor,
    q_norm_weight: pl.Tensor,
    k_norm_weight: pl.Tensor,
    seq_lens: pl.Tensor,
    block_table: pl.Tensor,
    slot_mapping: pl.Tensor,
    rope_cos: pl.Tensor,
    rope_sin: pl.Tensor,
    wo: pl.Tensor,
    w_gate: pl.Tensor,
    w_up: pl.Tensor,
    w_down: pl.Tensor,
    post_rms_weight: pl.Tensor,
    final_norm_weight: pl.Tensor,
    lm_head_weight: pl.Tensor,
    embed_weight: pl.Tensor,
    sampled_ids_in: pl.Tensor,
    k_cache: pl.InOut[pl.Tensor],
    v_cache: pl.InOut[pl.Tensor],
    out: pl.Out[pl.Tensor],
    sampled_ids: pl.Out[pl.Tensor],
    next_hidden: pl.Out[pl.Tensor],
) -> None:
    decode_fwd(
        input_rms_weight,
        wq,
        wk,
        wv,
        q_norm_weight,
        k_norm_weight,
        seq_lens,
        block_table,
        slot_mapping,
        rope_cos,
        rope_sin,
        wo,
        w_gate,
        w_up,
        w_down,
        post_rms_weight,
        final_norm_weight,
        lm_head_weight,
        embed_weight,
        sampled_ids_in,
        k_cache,
        v_cache,
        out,
        sampled_ids,
        next_hidden,
        worker=0,
    )


@pl.jit.host
def qwen3_decode_logits_host(
    input_rms_weight: pl.Tensor,
    wq: pl.Tensor,
    wk: pl.Tensor,
    wv: pl.Tensor,
    q_norm_weight: pl.Tensor,
    k_norm_weight: pl.Tensor,
    seq_lens: pl.Tensor,
    block_table: pl.Tensor,
    slot_mapping: pl.Tensor,
    rope_cos: pl.Tensor,
    rope_sin: pl.Tensor,
    wo: pl.Tensor,
    w_gate: pl.Tensor,
    w_up: pl.Tensor,
    w_down: pl.Tensor,
    post_rms_weight: pl.Tensor,
    final_norm_weight: pl.Tensor,
    lm_head_weight: pl.Tensor,
    embed_weight: pl.Tensor,
    sampled_ids_in: pl.Tensor,
    k_cache: pl.InOut[pl.Tensor],
    v_cache: pl.InOut[pl.Tensor],
    out: pl.Out[pl.Tensor],
    next_hidden: pl.Out[pl.Tensor],
) -> None:
    decode_logits(
        input_rms_weight, wq, wk, wv,
        q_norm_weight, k_norm_weight,
        seq_lens, block_table, slot_mapping,
        rope_cos, rope_sin,
        wo, w_gate, w_up, w_down,
        post_rms_weight, final_norm_weight, lm_head_weight,
        embed_weight, sampled_ids_in,
        k_cache, v_cache,
        out, next_hidden,
        worker=0,
    )


@pl.jit.host
def qwen3_decode_feedback_host(
    input_rms_weight: pl.Tensor,
    wq: pl.Tensor,
    wk: pl.Tensor,
    wv: pl.Tensor,
    q_norm_weight: pl.Tensor,
    k_norm_weight: pl.Tensor,
    seq_lens: pl.Tensor,
    block_table: pl.Tensor,
    slot_mapping: pl.Tensor,
    rope_cos: pl.Tensor,
    rope_sin: pl.Tensor,
    wo: pl.Tensor,
    w_gate: pl.Tensor,
    w_up: pl.Tensor,
    w_down: pl.Tensor,
    post_rms_weight: pl.Tensor,
    final_norm_weight: pl.Tensor,
    lm_head_weight: pl.Tensor,
    embed_weight: pl.Tensor,
    sampled_ids_in: pl.Tensor,
    k_cache: pl.InOut[pl.Tensor],
    v_cache: pl.InOut[pl.Tensor],
    out: pl.Out[pl.Tensor],
    sampled_ids: pl.Out[pl.Tensor],
    next_hidden: pl.Out[pl.Tensor],
    host_ids: pl.Out[pl.Tensor],
) -> None:
    decode_feedback_fwd(
        input_rms_weight,
        wq,
        wk,
        wv,
        q_norm_weight,
        k_norm_weight,
        seq_lens,
        block_table,
        slot_mapping,
        rope_cos,
        rope_sin,
        wo,
        w_gate,
        w_up,
        w_down,
        post_rms_weight,
        final_norm_weight,
        lm_head_weight,
        embed_weight,
        sampled_ids_in,
        k_cache,
        v_cache,
        out,
        sampled_ids,
        next_hidden,
        host_ids,
        worker=0,
    )


@pl.jit.host
def qwen3_greedy_sample_host(
    logits: pl.Tensor,
    sampled_ids: pl.Out[pl.Tensor],
) -> pl.Tensor:
    return greedy_sample_fwd(logits, sampled_ids, worker=0)


def build_prefill_compile_args(model_config: Any, runtime_config: Any) -> tuple[torch.Tensor, ...]:
    """Build dummy compile arguments for the Qwen3 prefill HOST wrapper."""
    import torch

    dims = _dims(model_config, runtime_config)
    total_tokens = dims["batch"] * dims["max_seq"]
    cache_rows = dims["batch"] * dims["runtime_cache_blocks"] * dims["layers"] * dims["kv_heads"] * dims["page"]
    return (
        torch.empty((total_tokens,), dtype=torch.int32),
        torch.empty((dims["batch"],), dtype=torch.int32),
        torch.empty((dims["batch"],), dtype=torch.int32),
        torch.empty((dims["batch"],), dtype=torch.int32),
        torch.empty((dims["layers"], dims["hidden"]), dtype=torch.float32),
        torch.empty((dims["layers"] * dims["hidden"], dims["hidden"]), dtype=torch.bfloat16),
        torch.empty((dims["layers"] * dims["hidden"], dims["kv_hidden"]), dtype=torch.bfloat16),
        torch.empty((dims["layers"] * dims["hidden"], dims["kv_hidden"]), dtype=torch.bfloat16),
        torch.empty((dims["layers"], dims["head_dim"]), dtype=torch.float32),
        torch.empty((dims["layers"], dims["head_dim"]), dtype=torch.float32),
        torch.empty((dims["max_seq"], dims["head_dim"]), dtype=torch.float32),
        torch.empty((dims["max_seq"], dims["head_dim"]), dtype=torch.float32),
        torch.empty((dims["batch"] * dims["block_table_stride"],), dtype=torch.int32),
        torch.empty((total_tokens,), dtype=torch.int32),
        torch.empty((dims["layers"] * dims["hidden"], dims["hidden"]), dtype=torch.bfloat16),
        torch.empty((dims["layers"] * dims["hidden"], dims["intermediate"]), dtype=torch.bfloat16),
        torch.empty((dims["layers"] * dims["hidden"], dims["intermediate"]), dtype=torch.bfloat16),
        torch.empty((dims["layers"] * dims["intermediate"], dims["hidden"]), dtype=torch.bfloat16),
        torch.empty((dims["layers"], dims["hidden"]), dtype=torch.float32),
        torch.empty((1, dims["hidden"]), dtype=torch.float32),
        torch.empty((dims["vocab"], dims["hidden"]), dtype=torch.bfloat16),
        torch.empty((dims["vocab"], dims["hidden"]), dtype=torch.bfloat16),
        torch.empty((cache_rows, dims["head_dim"]), dtype=torch.bfloat16),
        torch.empty((cache_rows, dims["head_dim"]), dtype=torch.bfloat16),
        torch.empty((dims["batch"], dims["vocab"]), dtype=torch.float32),
    )


def _build_decode_compile_args(model_config: Any, runtime_config: Any, *, logits_only: bool) -> tuple[torch.Tensor, ...]:
    """Build dummy compile arguments for the Qwen3 decode HOST wrapper."""
    import torch

    # No batch ceiling: decode_fwd runs a public batch above the padded pipeline
    # width as consecutive batch_pad-row windows.
    dims = _dims(model_config, runtime_config, batch_limit=None)
    cache_rows = dims["layers"] * dims["batch"] * dims["runtime_cache_blocks"] * dims["kv_heads"] * dims["page"]
    return (
        torch.empty((dims["layers"], dims["hidden"]), dtype=torch.float32),
        torch.empty((dims["layers"] * dims["hidden"], dims["hidden"]), dtype=torch.bfloat16),
        torch.empty((dims["layers"] * dims["hidden"], dims["kv_hidden"]), dtype=torch.bfloat16),
        torch.empty((dims["layers"] * dims["hidden"], dims["kv_hidden"]), dtype=torch.bfloat16),
        torch.empty((dims["layers"], dims["head_dim"]), dtype=torch.float32),
        torch.empty((dims["layers"], dims["head_dim"]), dtype=torch.float32),
        torch.empty((dims["batch"],), dtype=torch.int32),
        torch.empty((dims["batch"] * dims["block_table_stride"],), dtype=torch.int32),
        torch.empty((dims["batch"],), dtype=torch.int32),
        torch.empty((dims["max_seq"], dims["head_dim"]), dtype=torch.float32),
        torch.empty((dims["max_seq"], dims["head_dim"]), dtype=torch.float32),
        torch.empty((dims["layers"] * dims["hidden"], dims["hidden"]), dtype=torch.bfloat16),
        torch.empty((dims["layers"] * dims["hidden"], dims["intermediate"]), dtype=torch.bfloat16),
        torch.empty((dims["layers"] * dims["hidden"], dims["intermediate"]), dtype=torch.bfloat16),
        torch.empty((dims["layers"] * dims["intermediate"], dims["hidden"]), dtype=torch.bfloat16),
        torch.empty((dims["layers"], dims["hidden"]), dtype=torch.float32),
        torch.empty((1, dims["hidden"]), dtype=torch.float32),
        torch.empty((dims["vocab"], dims["hidden"]), dtype=torch.bfloat16),
        torch.empty((dims["vocab"], dims["hidden"]), dtype=torch.bfloat16),
        torch.empty((dims["batch"], dims["sampled_ids"]), dtype=torch.int32),
        torch.empty((cache_rows, dims["head_dim"]), dtype=torch.bfloat16),
        torch.empty((cache_rows, dims["head_dim"]), dtype=torch.bfloat16),
        torch.empty((dims["batch"], dims["vocab"]), dtype=torch.float32),
        *(() if logits_only else (torch.empty((dims["batch"], dims["sampled_ids"]), dtype=torch.int32),)),
        torch.empty((dims["batch"], dims["hidden"]), dtype=torch.bfloat16),
    )


def build_decode_compile_args(model_config: Any, runtime_config: Any) -> tuple[torch.Tensor, ...]:
    return _build_decode_compile_args(model_config, runtime_config, logits_only=False)


def build_decode_logits_compile_args(model_config: Any, runtime_config: Any) -> tuple[torch.Tensor, ...]:
    return _build_decode_compile_args(model_config, runtime_config, logits_only=True)


def build_decode_feedback_compile_args(model_config: Any, runtime_config: Any) -> tuple[torch.Tensor, ...]:
    """Append an independent Host token mirror to the ordinary decode ABI."""
    import torch

    if decode_feedback_fwd is None:
        raise ValueError("Qwen feedback requires a single-L2 decode feedback binding")
    args = build_decode_compile_args(model_config, runtime_config)
    return (*args, torch.empty_like(args[-2]))


def build_greedy_sample_compile_args(model_config: Any, runtime_config: Any) -> tuple[torch.Tensor, ...]:
    """Build dummy compile arguments for the Qwen3 greedy-sampling HOST wrapper."""
    import torch

    dims = _dims(model_config, runtime_config)
    return (
        torch.empty((dims["batch"], dims["vocab"]), dtype=torch.float32),
        torch.empty((dims["batch"], dims["sampled_ids"]), dtype=torch.int32),
    )


def build_prefill_runtime_args(
    inputs: Any,
    static: Any,
    *,
    k_cache: Any,
    v_cache: Any,
    logits: Any,
) -> tuple[Any, ...]:
    """Build arguments in qwen3_prefill_host signature order."""
    weights = static.decode_weights
    return (
        inputs.token_ids,
        inputs.seq_lens,
        inputs.chunk_lens,
        inputs.chunk_offsets,
        weights["decode_input_rms_weight"],
        weights["decode_wq"],
        weights["decode_wk"],
        weights["decode_wv"],
        weights["decode_q_norm_weight"],
        weights["decode_k_norm_weight"],
        static.rope_cos,
        static.rope_sin,
        inputs.block_table,
        inputs.slot_mapping,
        weights["decode_wo"],
        weights["decode_w_gate"],
        weights["decode_w_up"],
        weights["decode_w_down"],
        weights["decode_post_rms_weight"],
        static.final_norm_weight,
        static.padded_lm_head_weight,
        static.padded_embed_weight,
        k_cache,
        v_cache,
        logits,
    )


def build_decode_runtime_args(
    inputs: Any,
    static: Any,
    *,
    k_cache: Any,
    v_cache: Any,
    sampled_ids_buffer: Any,
    next_hidden_buffer: Any,
) -> tuple[Any, ...]:
    """Build arguments in qwen3_decode_host signature order."""
    weights = static.decode_weights
    return (
        weights["decode_input_rms_weight"],
        weights["decode_wq"],
        weights["decode_wk"],
        weights["decode_wv"],
        weights["decode_q_norm_weight"],
        weights["decode_k_norm_weight"],
        inputs.seq_lens,
        inputs.block_table,
        inputs.slot_mapping,
        static.rope_cos,
        static.rope_sin,
        weights["decode_wo"],
        weights["decode_w_gate"],
        weights["decode_w_up"],
        weights["decode_w_down"],
        weights["decode_post_rms_weight"],
        static.final_norm_weight,
        static.padded_lm_head_weight,
        static.padded_embed_weight,
        inputs.token_ids,
        k_cache,
        v_cache,
        inputs.logits,
        sampled_ids_buffer,
        next_hidden_buffer,
    )


def build_decode_logits_runtime_args(
    inputs: Any,
    static: Any,
    *,
    k_cache: Any,
    v_cache: Any,
    next_hidden_buffer: Any,
) -> tuple[Any, ...]:
    """Build arguments in qwen3_decode_logits_host signature order."""
    if decode_logits is None:
        raise ValueError("Qwen logits-only decode requires a decode_logits binding")
    args = build_decode_runtime_args(
        inputs, static, k_cache=k_cache, v_cache=v_cache,
        sampled_ids_buffer=None, next_hidden_buffer=next_hidden_buffer,
    )
    return (*args[:-2], args[-1])


def build_decode_feedback_runtime_args(
    inputs: Any, static: Any, *, k_cache: Any, v_cache: Any,
    sampled_ids_buffer: Any, next_hidden_buffer: Any, host_ids_buffer: Any,
) -> tuple[Any, ...]:
    """Build decode feedback arguments with an independently owned Host mirror."""
    if decode_feedback_fwd is None:
        raise ValueError("Qwen feedback requires a single-L2 decode feedback binding")
    args = build_decode_runtime_args(
        inputs, static, k_cache=k_cache, v_cache=v_cache,
        sampled_ids_buffer=sampled_ids_buffer, next_hidden_buffer=next_hidden_buffer,
    )
    return (*args, host_ids_buffer)


def build_greedy_sample_runtime_args(
    inputs: Any,
    static: Any | None = None,
    *,
    sampled_ids_buffer: Any,
) -> tuple[Any, ...]:
    """Build arguments in qwen3_greedy_sample_host signature order."""
    return (inputs.logits, sampled_ids_buffer)


def load_qwen3_kernel_modules() -> LoadedKernelModules:
    """Load Qwen3-14B kernel functions and constants from this variant directory."""
    modules = {
        "prefill": _load_kernel_module("prefill_fwd"),
        "decode": _load_kernel_module("decode_fwd"),
        "greedy_sample": _load_kernel_module("greedy_sample"),
    }
    decode = modules["decode"]
    greedy_sample = modules["greedy_sample"]
    return LoadedKernelModules(
        functions={
            "prefill_fwd": modules["prefill"].prefill_fwd,
            "decode_fwd": decode.decode_fwd,
            "decode_logits": decode.decode_logits,
            "decode_feedback_fwd": decode.decode_feedback_fwd,
            "greedy_sample_fwd": greedy_sample.greedy_sample_fwd,
        },
        constants={
            "prefill_seq_tile": int(modules["prefill"].SEQ_TILE),
            "prefill_block_size": int(modules["prefill"].BLOCK_SIZE),
            "decode_seq_tile": int(decode.SEQ_TILE),
            "decode_block_size": int(decode.BLOCK_SIZE),
            "decode_batch_pad": int(decode.BATCH_PAD),
            "decode_max_seq": int(getattr(decode, "MAX_SEQ", QWEN3_14B.max_seq)),
            "decode_vocab": int(decode.VOCAB),
            "decode_real_vocab": int(decode.REAL_VOCAB),
            "decode_num_layers": int(decode.NUM_LAYERS),
            "decode_sampled_ids_pad": int(
                getattr(decode, "SAMPLED_IDS_PAD", getattr(greedy_sample, "SAMPLED_IDS_PAD", 1))
            ),
            "greedy_sample_batch_pad": int(greedy_sample.BATCH_PAD),
            "greedy_sample_vocab": int(greedy_sample.VOCAB),
            "greedy_sample_sampled_ids_pad": int(greedy_sample.SAMPLED_IDS_PAD),
        },
    )


def validate_qwen3_kernel_modules(
    contract: ModelContract,
    loaded_kernels: LoadedKernelModules,
    model: Any,
) -> None:
    """Validate loaded Qwen3-14B kernels against model and runtime metadata."""
    constants = loaded_kernels.constants
    config = getattr(model, "config", None)
    runtime = getattr(model, "runtime", None)
    if config is None or runtime is None:
        raise TypeError("Qwen3-14B validation expects a model object with config and runtime attributes.")
    padded_vocab = _round_up(int(config.vocab_size), QWEN3_14B_TILING.vocab_chunk)
    kernel_batch_pad = int(contract.limits["batch"])

    _expect(constants, "prefill_seq_tile", QWEN3_14B_TILING.seq_tile, "prefill_fwd SEQ_TILE mismatch")
    _expect(constants, "prefill_block_size", QWEN3_14B_TILING.block_size, "prefill_fwd BLOCK_SIZE mismatch")
    _expect(constants, "decode_seq_tile", QWEN3_14B_TILING.seq_tile, "decode_fwd SEQ_TILE mismatch")
    _expect(constants, "decode_block_size", QWEN3_14B_TILING.block_size, "decode_fwd BLOCK_SIZE mismatch")
    _expect(constants, "decode_batch_pad", kernel_batch_pad, "decode_fwd BATCH_PAD mismatch")
    _expect(constants, "decode_num_layers", int(config.num_hidden_layers), "decode_fwd NUM_LAYERS mismatch")
    _expect(constants, "decode_vocab", padded_vocab, "decode_fwd VOCAB mismatch")
    _expect(constants, "decode_real_vocab", int(config.vocab_size), "decode_fwd REAL_VOCAB mismatch")
    _expect(constants, "decode_sampled_ids_pad", int(contract.limits["sampled_ids_pad"]), "decode sampled width")
    _expect(constants, "greedy_sample_batch_pad", kernel_batch_pad, "greedy_sample_fwd BATCH_PAD mismatch")
    _expect(constants, "greedy_sample_vocab", padded_vocab, "greedy_sample_fwd VOCAB mismatch")

    if int(runtime.max_seq_len) > int(constants["decode_max_seq"]):
        raise ValueError(
            f"max_model_len {runtime.max_seq_len} exceeds Qwen3-14B kernel MAX_SEQ "
            f"{constants['decode_max_seq']}. Rebuild the kernels with a larger MAX_SEQ."
        )
    if int(runtime.page_size) != QWEN3_14B_TILING.block_size:
        raise ValueError(
            f"Qwen3-14B external runtime page_size must match kernel block_size "
            f"{QWEN3_14B_TILING.block_size}, got {runtime.page_size}."
        )
    runtime_vocab_pad_multiple = getattr(runtime, "vocab_pad_multiple", None)
    if runtime_vocab_pad_multiple is None:
        raise TypeError("Qwen3-14B validation expects runtime.vocab_pad_multiple.")
    if int(runtime_vocab_pad_multiple) != QWEN3_14B_TILING.vocab_chunk:
        raise ValueError(
            f"Qwen3-14B external runtime vocab_pad_multiple must match kernel vocab_chunk "
            f"{QWEN3_14B_TILING.vocab_chunk}, got {runtime_vocab_pad_multiple}."
        )
    total_kv_pages = getattr(runtime, "total_kv_pages", None)
    if total_kv_pages is not None and int(total_kv_pages) < kernel_batch_pad:
        raise ValueError(f"total_kv_pages must be at least kernel_batch_pad ({kernel_batch_pad}), got {total_kv_pages}")
    _validate_supported_shape(config)


def get_qwen3_14b_contract() -> ModelContract:
    """Return the Qwen3-14B external ABI contract."""
    return ModelContract(
        schema_version="1",
        model=ModelId(family="qwen3", variant="14b", size="14b", quant="bf16"),
        capabilities=("paged_kv", "chunked_prefill", "device_greedy_sampling", "device_embedding", "device_token_feedback"),
        limits={
            # The padded pipeline width. It is the public-batch ceiling for
            # prefill and the standalone greedy_sample stage. DECODE is no longer
            # bounded by it: decode_fwd serves any batch >= 1 by running
            # ceil(batch / limits["batch"]) row windows, so a consumer that wants
            # a larger decode batch should size against this value as a window,
            # not as a maximum.
            "batch": QWEN3_14B.batch_pad,
            "max_seq": QWEN3_14B.max_seq,
            "page_size": QWEN3_14B_TILING.block_size,
            "vocab": QWEN3_14B.vocab,
            "real_vocab": QWEN3_14B.real_vocab,
            "num_layers": QWEN3_14B.num_layers,
            "sampled_ids_pad": QWEN3_14B.sampled_ids_pad,
            "vocab_pad_multiple": QWEN3_14B_TILING.vocab_chunk,
        },
        execution={"prefill": ("prefill",), "decode": ("decode",)},
        kernels={
            "prefill": _PREFILL_STAGE,
            "decode": _DECODE_STAGE,
            "decode_logits": _DECODE_LOGITS_STAGE,
            "decode_feedback": _DECODE_FEEDBACK_STAGE,
            "greedy_sample": _GREEDY_SAMPLE_STAGE,
        },
        kernel_binder=bind_qwen3_kernel_functions,
        prepare_weights=prepare_qwen3_weights,
        load_kernels=load_qwen3_kernel_modules,
        validate_kernels=validate_qwen3_kernel_modules,
    )


def matches_qwen3_14b_model_config(model_config: object) -> bool:
    """Return whether parsed model metadata matches this Qwen3-14B contract."""
    architectures_raw = getattr(model_config, "architectures", None) or ()
    architectures = {
        _normalize_model_config_value(str(value))
        for value in architectures_raw
    }
    architecture = getattr(model_config, "architecture", None)
    if architecture is not None:
        architectures.add(_normalize_model_config_value(str(architecture)))
    model_type = _normalize_model_config_value(str(getattr(model_config, "model_type", "") or ""))
    if not ({"qwen3", "qwen3model"} & architectures or model_type == "qwen3"):
        return False
    expected = _model_shape()
    return all(getattr(model_config, field, None) == value for field, value in expected.items())


def _load_kernel_module(module_name: str) -> Any:
    module_path = _KERNEL_DIR / f"{module_name}.py"
    if not module_path.is_file():
        raise FileNotFoundError(f"Missing pypto-lib Qwen3-14B kernel module: {module_path}")
    spec = importlib.util.spec_from_file_location(f"_pypto_lib_qwen3_14b_{module_name}", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load Qwen3-14B kernel module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    shadowed_modules = {
        name: sys.modules.pop(name)
        for name in ("config", "constants")
        if _is_other_pypto_lib_short_module(name)
    }
    sys.path.insert(0, str(_KERNEL_DIR))
    try:
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    finally:
        try:
            sys.path.remove(str(_KERNEL_DIR))
        except ValueError:
            pass
        for name, old_module in shadowed_modules.items():
            sys.modules[name] = old_module
    return module


def _is_other_pypto_lib_short_module(name: str) -> bool:
    module = sys.modules.get(name)
    module_file = str(getattr(module, "__file__", "") or "")
    pypto_lib_models_dir = str(_KERNEL_DIR.parent)
    return module_file.startswith(pypto_lib_models_dir) and not module_file.startswith(str(_KERNEL_DIR))


def _dims(model_config: Any, runtime_config: Any, batch_limit: int | None = QWEN3_14B.batch_pad) -> dict[str, int]:
    batch = int(runtime_config.max_batch_size)
    max_seq = int(runtime_config.max_seq_len)
    page = int(runtime_config.page_size)
    # The batch axes are pl.dynamic and the kernel reads the live batch from the
    # seq_lens descriptor, so the compile-time dummies below only bound buffer
    # capacity, not the runtime shape. batch_limit is the per-stage ceiling:
    # decode passes None (it chunks any batch into batch_pad-row windows), while
    # prefill and the standalone greedy_sample stage stay at the padded width.
    if batch < 1:
        raise ValueError(f"Qwen3-14B kernels require max_batch_size >= 1, got {batch}")
    if batch_limit is not None and batch > batch_limit:
        raise ValueError(
            f"Qwen3-14B kernels require 1 <= max_batch_size <= {batch_limit}, got {batch}"
        )
    if max_seq > QWEN3_14B.max_seq:
        raise ValueError(f"Qwen3-14B kernels require max_seq <= {QWEN3_14B.max_seq}, got {max_seq}")
    if page != QWEN3_14B_TILING.block_size:
        raise ValueError(
            f"Qwen3-14B external runtime page_size must match kernel block_size "
            f"{QWEN3_14B_TILING.block_size}, got {page}"
        )
    kv_heads = int(model_config.num_key_value_heads)
    head_dim = int(model_config.head_dim)
    return {
        "batch": batch,
        "max_seq": max_seq,
        "page": page,
        "hidden": int(model_config.hidden_size),
        "intermediate": int(model_config.intermediate_size),
        "layers": int(model_config.num_hidden_layers),
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "kv_hidden": kv_heads * head_dim,
        "runtime_cache_blocks": (max_seq + page - 1) // page,
        "block_table_stride": (max_seq + page - 1) // page,
        "vocab": _round_up(int(model_config.vocab_size), QWEN3_14B_TILING.vocab_chunk),
        "sampled_ids": QWEN3_14B.sampled_ids_pad,
    }


def _round_up(value: int, multiple: int) -> int:
    return ((value + multiple - 1) // multiple) * multiple


def _expect(constants: Any, name: str, expected: int, message: str) -> None:
    actual = int(constants[name])
    if actual != expected:
        raise ValueError(f"{message}: {actual} != {expected}.")


def _validate_supported_shape(config: Any) -> None:
    expected = _model_shape()
    actual = {key: getattr(config, key) for key in expected}
    if actual != expected:
        mismatch = ", ".join(
            f"{key}={actual[key]} (expected {value})"
            for key, value in expected.items()
            if actual[key] != value
        )
        raise ValueError(f"Qwen3-14B kernels support one model shape only: {mismatch}")


def _model_shape() -> dict[str, int]:
    return {
        "hidden_size": QWEN3_14B.hidden,
        "intermediate_size": QWEN3_14B.intermediate,
        "num_hidden_layers": QWEN3_14B.num_layers,
        "num_attention_heads": QWEN3_14B.num_heads,
        "num_key_value_heads": QWEN3_14B.num_kv_heads,
        "head_dim": QWEN3_14B.head_dim,
    }


def _normalize_model_config_value(value: str) -> str:
    return value.lower().replace("_", "-").replace("forcausallm", "")


_PREFILL_STAGE = KernelSpec(
    name="prefill",
    public_name="qwen3_14b.prefill_fwd",
    args=_PREFILL_ARGS,
    host_jit_fn=qwen3_prefill_host,
    compile_args_builder=build_prefill_compile_args,
    runtime_args_builder=build_prefill_runtime_args,
)

_DECODE_STAGE = KernelSpec(
    name="decode",
    public_name="qwen3_14b.decode_fwd",
    args=_DECODE_ARGS,
    host_jit_fn=qwen3_decode_host,
    compile_args_builder=build_decode_compile_args,
    runtime_args_builder=build_decode_runtime_args,
)

_DECODE_LOGITS_STAGE = KernelSpec(
    name="decode_logits",
    public_name="qwen3_14b.decode_logits",
    args=tuple(arg for arg in _DECODE_ARGS if arg.name != "sampled_ids"),
    host_jit_fn=qwen3_decode_logits_host,
    compile_args_builder=build_decode_logits_compile_args,
    runtime_args_builder=build_decode_logits_runtime_args,
)

_DECODE_FEEDBACK_STAGE = KernelSpec(
    name="decode_feedback",
    public_name="qwen3_14b.decode_feedback",
    args=(*_DECODE_ARGS, _arg("host_ids", "int32", ("BATCH", "SAMPLED_IDS_PAD"), "out")),
    host_jit_fn=qwen3_decode_feedback_host,
    compile_args_builder=build_decode_feedback_compile_args,
    runtime_args_builder=build_decode_feedback_runtime_args,
)

# NOTE: this standalone stage is STATIC batch -- greedy_sample.py fixes its
# shapes at BATCH_PAD, unlike decode, whose batch axes are pl.dynamic. It is not
# composable with a dynamic-batch decode run, and nothing requires it to be:
# decode_fwd samples inline (_greedy_sample_inline) and never calls this stage.
# Converting it is tracked separately; until then treat it as batch == BATCH_PAD
# only.
_GREEDY_SAMPLE_STAGE = KernelSpec(
    name="greedy_sample",
    public_name="qwen3_14b.greedy_sample_fwd",
    args=(
        _arg("logits", "fp32", ("BATCH", "VOCAB")),
        _arg("sampled_ids", "int32", ("BATCH", "SAMPLED_IDS_PAD"), "out"),
    ),
    host_jit_fn=qwen3_greedy_sample_host,
    compile_args_builder=build_greedy_sample_compile_args,
    runtime_args_builder=build_greedy_sample_runtime_args,
)

QWEN3_14B_REGISTRATION = ContractRegistration(
    family="qwen3",
    variant="14b",
    factory=get_qwen3_14b_contract,
    matcher=matches_qwen3_14b_model_config,
)
