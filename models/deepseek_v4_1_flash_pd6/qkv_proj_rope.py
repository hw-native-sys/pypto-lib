# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""Native indexed and dense decode projections with the shared V4.1 QKV kernel."""

from __future__ import annotations

import torch
import pypto.language as pl

from gemm import golden_gemm_bf16_via_mxfp8_to_bf16_sequential, golden_mxfp8_linear_grouped_sum
from models.deepseek_v4_1_flash.rmsnorm import golden_rms_norm
from models.deepseek_v4_1_flash.qkv_proj_rope import (
    D,
    HEAD_DIM,
    QUERY_WIDTH,
    DECODE_ROPE_ROWS_DYN as DECODE_ROPE_ROWS_DYN,
    INDEX_QUERY_WIDTH as INDEX_QUERY_WIDTH,
    KV_BALANCED_M_TILE as KV_BALANCED_M_TILE,
    NATIVE_CORES as NATIVE_CORES,
    NATIVE_INDEXED_WEIGHT_BYTES as NATIVE_INDEXED_WEIGHT_BYTES,
    NATIVE_WEIGHT_BYTES as NATIVE_WEIGHT_BYTES,
    PROJ_M_TILE as PROJ_M_TILE,
    WINDOW_HEAD_DIM as WINDOW_HEAD_DIM,
    WINDOW_ROW_TILE as WINDOW_ROW_TILE,
    _window_transform as _window_transform,
    _window_postprocess as _window_postprocess,
    kv_proj as kv_proj,
    norm_projection_tile as norm_projection_tile,
    pack_projection_scales as pack_projection_scales,
    quantize_projection_tile as quantize_projection_tile,
    _qkv_proj as _qkv_proj,
    QKV_WIDTH as QKV_WIDTH,
    Q_LORA as Q_LORA,
    qkv_quant as qkv_quant,
    decode_qkv_fixture_names as decode_qkv_fixture_names,
    golden_rope_interleave as golden_rope_interleave,
    golden_rope_tail as golden_rope_tail,
    prepare_decode_qkv_specs as prepare_decode_qkv_specs,
    pack_qkv_proj_weights as pack_qkv_proj_weights,
    unpack_qkv_proj_weights as unpack_qkv_proj_weights,
    zero_qkv_proj_weights as zero_qkv_proj_weights,
    QKV_UNPACKED_INPUTS as QKV_UNPACKED_INPUTS,
    build_qkv_test_specs as build_qkv_test_specs,
    qkv_test as qkv_test,
    golden_qkv_test as golden_qkv_test,
    compare_qkv_output as compare_qkv_output,
    compare_qkv_padding as compare_qkv_padding,
)


@pl.jit.inline(auto_scope=False)
def qkv_proj(
    payload: pl.Tensor, native_scales: pl.Tensor, kv_norm: pl.Tensor,
    wqkv: pl.Tensor, rope_table: pl.Tensor, positions: pl.Tensor, slots: pl.Tensor,
    window_cache: pl.InOut[pl.Tensor], rows: pl.Scalar[pl.INDEX], query: pl.Out[pl.Tensor],
):
    """Project logical rows using a contiguous INT16 scale backing and native RoPE metadata."""
    qkv = pl.create_tensor([rows, QKV_WIDTH], dtype=pl.BF16)
    qa = pl.create_tensor([rows, Q_LORA], dtype=pl.FP8E4M3FN)
    qa_scales = pl.create_tensor([rows, Q_LORA // 64], dtype=pl.INT16)

    clusters = pl.system.available_cluster_count()
    workers = pl.min(NATIVE_CORES, pl.min(clusters, pl.max(1, pl.system.available_aiv_count() // 2)))
    with pl.spmd(workers, sync_start=True, name_hint="qkv_proj"):
        _qkv_proj(
            payload, native_scales, wqkv, kv_norm, rope_table, positions, slots,
            window_cache, qkv, qa, qa_scales, query,
        )
    return query


def golden_qkv_proj_rope(
    x: torch.Tensor,
    wq_a: torch.Tensor,
    wq_a_scale: torch.Tensor | None,
    q_norm_weight: torch.Tensor,
    wq_b: torch.Tensor,
    wq_b_scale: torch.Tensor | None,
    wkv: torch.Tensor,
    wkv_scale: torch.Tensor | None,
    kv_norm_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    sequential_query: bool = False,
    align_query_latent: bool = False,
    qa_scale_alg: int = 0,
    input_scale_alg: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project normalized query latent and shared KV, then rotate their RoPE tails."""
    from quant import unpack_fp8_nz

    if wq_a.dtype == torch.float8_e4m3fn:
        wq_a = unpack_fp8_nz(wq_a)
    if wq_b.dtype == torch.float8_e4m3fn:
        wq_b = unpack_fp8_nz(wq_b)
    if wkv.dtype == torch.float8_e4m3fn:
        wkv = unpack_fp8_nz(wkv)

    def project(value, weight, scale, *, scale_alg=0):
        if sequential_query and scale is not None:
            return golden_gemm_bf16_via_mxfp8_to_bf16_sequential(value, weight, scale, scale_alg=scale_alg)
        return golden_mxfp8_linear_grouped_sum(value, weight, scale, scale_alg=scale_alg)

    if wq_a_scale is not None:
        projected = golden_gemm_bf16_via_mxfp8_to_bf16_sequential(
            x, wq_a, wq_a_scale, scale_alg=input_scale_alg, align_products=align_query_latent,
        )
    else:
        projected = golden_mxfp8_linear_grouped_sum(x, wq_a, wq_a_scale, scale_alg=input_scale_alg)
    qr = golden_rms_norm(projected, q_norm_weight)
    head_dim = wkv.shape[-1]
    num_heads = wq_b.shape[-1] // head_dim
    q = project(qr, wq_b, wq_b_scale, scale_alg=qa_scale_alg).unflatten(-1, (num_heads, head_dim))
    kv = golden_rms_norm(project(x, wkv, wkv_scale, scale_alg=input_scale_alg), kv_norm_weight)
    q = golden_rope_tail(q, cos, sin)
    kv = golden_rope_tail(kv, cos, sin)
    return q, kv, qr


def pack_qkv_proj_banks(weights, *, index_source_layer_ids=()):
    """Pack rank-stacked decode weights in ordinary layer order and index-source order."""
    index_layers = tuple(index_source_layer_ids)
    ranks, layers = weights["wq_a"].shape[:2]
    ordinary_layers = [0] if layers == 1 else [layer for layer in range(layers) if layer not in index_layers]
    base_weights = {name: weights[name] for name in QKV_UNPACKED_INPUTS}
    base_weights["q_norm_weight"] = weights["q_norm_weight"].reshape(ranks, layers, Q_LORA)
    base_weights["wq_a_scale"] = weights["wq_a_scale"].reshape(ranks, layers, D // 32, Q_LORA)
    base_weights["wkv_scale"] = weights["wkv_scale"].reshape(ranks, layers, D // 32, HEAD_DIM)
    base_weights["wq_b_scale"] = weights["wq_b_scale"].reshape(ranks, layers, Q_LORA // 32, QUERY_WIDTH)
    device = weights["wq_a"].device
    ordinary = torch.empty((ranks, len(ordinary_layers), NATIVE_WEIGHT_BYTES), dtype=torch.uint8, device=device)
    banks = {"wqkv": ordinary}
    if index_layers:
        indexed = torch.empty((ranks, len(index_layers), NATIVE_INDEXED_WEIGHT_BYTES), dtype=torch.uint8, device=device)
        index_scale = weights["index_wq_b_scale"].reshape(ranks, len(index_layers), Q_LORA // 32, INDEX_QUERY_WIDTH)
        banks["wqkv_indexed"] = indexed
    for rank in range(ranks):
        for dest, layer in enumerate(ordinary_layers):
            layer_weights = {name: tensor[rank, layer] for name, tensor in base_weights.items()}
            ordinary[rank, dest].copy_(pack_qkv_proj_weights(**layer_weights))
        for source, layer in enumerate(index_layers):
            layer_weights = {name: tensor[rank, layer % layers] for name, tensor in base_weights.items()}
            indexed[rank, source].copy_(pack_qkv_proj_weights(
                **layer_weights, index_wq_b=weights["index_wq_b"][rank, source],
                index_wq_b_scale=index_scale[rank, source],
            ))
    return banks


if __name__ == "__main__":
    import argparse
    from golden import run

    parser = argparse.ArgumentParser(description="Validate QKV projections against the model golden")
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a5"], default="a5")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--compile-only", action="store_true")
    args = parser.parse_args()
    config = {"backend_type": args.backend_type, "execution_mode": False, "device_id": args.device}
    outputs = ("query_latent", "query", "kv_projection")
    for active, capacity in ((72, 80), (1024, 1024)):
        result = run(
            a5_default_runtime="host_build_graph",
            fn=qkv_test,
            specs=build_qkv_test_specs(active, capacity),
            golden_fn=golden_qkv_test,
            compare_fn={**dict.fromkeys(outputs, compare_qkv_output), "scale_codes": compare_qkv_padding},
            config=config,
            compile_only=args.compile_only,
        )
        if not result.passed:
            raise SystemExit(result.error or 1)
