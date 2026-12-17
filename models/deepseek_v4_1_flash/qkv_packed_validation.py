# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""A5 regression for the packed QKV MIX with padded DSpark and indexed inputs."""

import argparse

import pypto.language as pl
import torch

from gemm import golden_gemm_bf16_via_mxfp8_to_bf16_sequential as project
from golden import TensorSpec, ratio_allclose, run
from qkv_lora_packed import QKV_TILE_ROWS as ROWS, qkv_lora_incore
from qkv_proj_rope import (
    D, HEAD_DIM, INDEX_QUERY_WIDTH, NATIVE_INDEXED_WEIGHT_BYTES, NATIVE_WEIGHT_BYTES,
    Q_LORA, QUERY_WIDTH, golden_rms_norm, golden_rope_tail, pack_qkv_proj_weights,
)
from quant import (
    decode_window_cache_compare, generate_mxfp8_weight_kn, pack_fp8_nz,
    pack_quantized_cache, quantize_mxfp8_cache, quantize_mxfp8_upward_reference,
)
from rope_tables import precompute_rope_tables
from utils import DECODE_FIXTURE_PREFIX, compact_window_table, paged_slots

PAGES = pl.dynamic("pages")
ANGLES = pl.dynamic("angles")


def packed_entry(indexed):
    """Call MIX directly so a successful C++ fallback cannot hide a regression."""
    width = QUERY_WIDTH + INDEX_QUERY_WIDTH if indexed else QUERY_WIDTH
    size = NATIVE_INDEXED_WEIGHT_BYTES if indexed else NATIVE_WEIGHT_BYTES
    batches = 2 if indexed else 1

    @pl.jit
    def packed_qkv(
        payload: pl.Tensor[[ROWS, D], pl.FP8E4M3FN],
        scales: pl.Tensor[[D // 64, ROWS], pl.INT16],
        weights: pl.Tensor[[size], pl.UINT8],
        kv_norm: pl.Tensor[[HEAD_DIM], pl.BF16],
        angles: pl.Tensor[[ANGLES, 64], pl.FP32],
        positions: pl.Tensor[[ROWS], pl.INT32],
        window_slots: pl.Tensor[[ROWS], pl.INT32],
        window_cache: pl.InOut[pl.Tensor[[PAGES, 128, 1, 528], pl.UINT8]],
        query: pl.Out[pl.Tensor[[ROWS, width], pl.BF16]],
    ):
        return qkv_lora_incore(
            payload, scales, weights, kv_norm, angles, positions, window_slots, query,
            window_cache, ROWS, 128, 256, width, batches, 64, None, 0,
        )

    return packed_qkv


def validate(args, indexed):
    # B64 reserves four rows per request. DSpark uses only the first 192 rows.
    length = 4 if indexed else 3
    active = 64 * length
    prefix = DECODE_FIXTURE_PREFIX
    table, pages = compact_window_table([prefix] * 64, [length] * 64)
    positions = torch.zeros(ROWS, dtype=torch.int32)
    positions[:active] = torch.arange(prefix, prefix + length).repeat(64)
    slots = torch.full((ROWS,), -1, dtype=torch.int32)
    owners = torch.arange(64).repeat_interleave(length)
    slots[:active] = paged_slots(positions[:active].long(), owners, table)
    cos, sin = precompute_rope_tables(prefix + length, compressed_attention=False)
    generator = torch.Generator().manual_seed(43)
    x = torch.randn(ROWS, D, generator=generator).bfloat16()
    x[active:] = 0
    payload, codes = quantize_mxfp8_upward_reference(x)
    qa, sa = generate_mxfp8_weight_kn(Q_LORA, D, D**-0.5, seed=19)
    qb, sb = generate_mxfp8_weight_kn(QUERY_WIDTH, Q_LORA, Q_LORA**-0.5, seed=23)
    kv, sk = generate_mxfp8_weight_kn(HEAD_DIM, D, D**-0.5, seed=29)
    q_norm = torch.ones(Q_LORA, dtype=torch.bfloat16)
    kv_norm = torch.ones(HEAD_DIM, dtype=torch.bfloat16)
    extra = ()
    if indexed:
        qi, si = generate_mxfp8_weight_kn(INDEX_QUERY_WIDTH, Q_LORA, Q_LORA**-0.5, seed=31)
        extra = (pack_fp8_nz(qi), si)
    weights = pack_qkv_proj_weights(
        pack_fp8_nz(qa), sa, pack_fp8_nz(qb), sb, pack_fp8_nz(kv), sk, q_norm, *extra,
    )
    inputs = dict(
        payload=payload, scales=codes.view(torch.int16).T.contiguous(), weights=weights,
        kv_norm=kv_norm, angles=torch.cat((cos, sin), dim=1), positions=positions, window_slots=slots,
        window_cache=torch.full((pages, 128, 1, 528), 0x3C, dtype=torch.uint8),
    )
    specs = [TensorSpec(name, list(t.shape), t.dtype, init_value=t) for name, t in inputs.items()]
    width = QUERY_WIDTH + INDEX_QUERY_WIDTH if indexed else QUERY_WIDTH
    specs.append(TensorSpec("query", [ROWS, width], torch.bfloat16))

    def reference(tensors):
        latent = golden_rms_norm(project(x[:active], qa, sa, scale_alg=1), q_norm)
        query = tensors["query"][:active]
        query[:, :QUERY_WIDTH] = project(latent, qb, sb, scale_alg=1)
        if indexed:
            query[:, QUERY_WIDTH:] = project(latent, qi, si, scale_alg=1)
        raw = golden_rms_norm(project(x[:active], kv, sk, scale_alg=1), kv_norm)
        pos = positions[:active]
        rotated = golden_rope_tail(raw, cos[pos], sin[pos])
        cache = tensors["window_cache"].reshape(-1, 528)
        cache[slots[:active]] = pack_quantized_cache(*quantize_mxfp8_cache(rotated)).reshape(active, 528)

    def compare_query(actual, expected, **kwargs):
        compare = ratio_allclose(atol=1e-2, rtol=1.0 / 128)
        main = (slice(active), slice(QUERY_WIDTH))
        ok, detail = compare(actual[main], expected[main], **kwargs)
        if not indexed:
            return ok, detail
        tail = (slice(active), slice(QUERY_WIDTH, None))
        tail_ok, tail_detail = compare(actual[tail], expected[tail], **kwargs)
        return ok and tail_ok, f"main {detail}, index {tail_detail}"

    result = run(
        a5_default_runtime="host_build_graph", fn=packed_entry(indexed), specs=specs, golden_fn=reference,
        compare_fn={"query": compare_query, "window_cache": decode_window_cache_compare(ROWS)},
        config={"backend_type": args.platform, "device_id": args.device, "execution_mode": False},
        compile_only=args.compile_only,
    )
    print(f"packed QKV width={width}, live rows={active}", result)
    if not result.passed:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False, description=__doc__)
    parser.add_argument("-p", "--platform", choices=["a5"], default="a5")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--compile-only", action="store_true")
    args = parser.parse_args()
    validate(args, indexed=False)
    validate(args, indexed=True)
