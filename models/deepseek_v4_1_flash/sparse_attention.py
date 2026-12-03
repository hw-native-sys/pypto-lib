# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""Validate sparse indexing and packed cache codes through the production fused decoder."""

import torch

import pypto.language as pl
from config import CACHE_ROWS_DYN, CMP_BLOCKS_DYN, COMPRESSED_CACHE_BYTES, FLASH as M, ORI_BLOCKS_DYN, T_DYN, WINDOW_CACHE_BYTES
from flashmla import PADDED, attend_mxfp8, golden_gather_sparse_attention
from quant import _quantize_mxfp8_activation, encode_e8m0, pack_quantized_cache, quantize_mxfp4_cache, quantize_mxfp8_cache

HEAD_DIM = M.head_dim
LOCAL_H = M.num_attention_heads
WINDOW_KEYS = M.sliding_window
INDEX_TOPK = M.index_topk


@pl.jit(auto_scope=False)
def validate_packed_attention(
    query: pl.Tensor[[T_DYN, LOCAL_H * HEAD_DIM], pl.BF16],
    window_indices: pl.Tensor[[T_DYN, WINDOW_KEYS], pl.INT32],
    window: pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8],
    compressed_indices: pl.Tensor[[T_DYN, INDEX_TOPK], pl.INT32],
    compressed: pl.Tensor[[CMP_BLOCKS_DYN, CACHE_ROWS_DYN, 1, COMPRESSED_CACHE_BYTES], pl.UINT8],
    sink: pl.Tensor[[LOCAL_H], pl.FP32],
    cos: pl.Tensor[[T_DYN, 32], pl.FP32],
    sin: pl.Tensor[[T_DYN, 32], pl.FP32],
    payload: pl.Out[pl.Tensor[[PADDED, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN]],
    scales: pl.Out[pl.Tensor[[PADDED, LOCAL_H * (HEAD_DIM // 32)], pl.FP8E8M0]],
    num_tokens: pl.Scalar[pl.INT32],
    start: pl.Scalar[pl.INT32],
    compressed_keys: pl.Scalar[pl.INT32],
):
    compressed.bind_dynamic(1, CACHE_ROWS_DYN)
    # A zero-token launch clears the output padding but does not read Q or KV.
    count = pl.max(1, num_tokens)
    begin = pl.min(start, pl.tensor.dim(query, 0) - count)
    q = query[begin:begin + count, :]
    wi = window_indices[begin:begin + count, :]
    ci = compressed_indices[begin:begin + count, :]
    c = cos[begin:begin + count, :]
    s = sin[begin:begin + count, :]
    if compressed_keys == 0:
        attend_mxfp8(q, wi, window, ci, compressed, sink, c, s, payload, scales, num_tokens, 0)
    else:
        attend_mxfp8(q, wi, window, ci, compressed, sink, c, s, payload, scales, num_tokens, INDEX_TOPK)
    return payload, scales


def build_sparse_attention_specs(rows, active, *, compressed_keys, start=0, case="normal"):
    """Build packed caches, irregular indices, poisoned query padding and output sentinels."""
    from golden import ScalarSpec, TensorSpec

    if not 0 <= start <= rows or not 0 <= active <= rows - start:
        raise ValueError("active query range must fit in rows")
    if compressed_keys not in (0, INDEX_TOPK) or case not in ("normal", "codes", "tile-transitions", "empty-compressed"):
        raise ValueError("unsupported compressed key count or fixture case")
    window_pages = 1 if case == "codes" else 2
    compressed_pages = 1 if not compressed_keys or case in ("codes", "empty-compressed") else 4
    values = {}

    def initialize(name):
        if not values:
            generator = torch.Generator().manual_seed(4102026 + active)
            query = torch.randn(rows, LOCAL_H * HEAD_DIM, generator=generator).mul_(0.35).bfloat16()
            window = torch.randn(window_pages, 128, 1, HEAD_DIM, generator=generator).mul_(0.6).bfloat16()
            wp, ws = quantize_mxfp8_cache(window)
            wi = torch.full((rows, WINDOW_KEYS), -1, dtype=torch.int32)
            for row in range(rows):
                kind = row % 6
                if kind == 1:
                    wi[row, :13] = torch.arange(13, dtype=torch.int32) + 127
                elif kind == 2:
                    wi[row] = (torch.arange(WINDOW_KEYS, dtype=torch.int32) + 221) % 256
                elif kind == 3:
                    wi[row] = torch.arange(WINDOW_KEYS, dtype=torch.int32) + 96
                elif kind == 4:
                    wi[row] = torch.randint(0, 256, (WINDOW_KEYS,), generator=generator, dtype=torch.int32)
                    wi[row, ::7] = -1
                    wi[row, 5:9] = 17
                elif kind == 5:
                    wi[row, :65] = torch.arange(65, dtype=torch.int32) + 64
            compressed = torch.randn(compressed_pages, 128, 1, HEAD_DIM, generator=generator).mul_(0.6).bfloat16()
            cp, cs = quantize_mxfp4_cache(compressed, 16, "e4m3")
            ci = torch.randint(0, compressed_pages * 128, (rows, INDEX_TOPK), generator=generator, dtype=torch.int32)
            ci[:, ::19] = torch.iinfo(torch.int32).min
            ci[:, 5:9] = 17
            if case == "codes":
                wp = torch.linspace(-448, 448, 128 * HEAD_DIM).reshape(1, 128, 1, HEAD_DIM)
                wp = wp.to(torch.float8_e4m3fn)
                physical_rows = torch.arange(128).reshape(128, 1)
                packed = torch.arange(128 * (HEAD_DIM // 2)).reshape(128, HEAD_DIM // 2)
                cp = ((packed * 37 + physical_rows * 13) % 256).to(torch.uint8)
                cp = cp.reshape(1, 128, 1, HEAD_DIM // 2)
                scales = torch.tensor([0.125, 0.25, 1.0, 64.0], dtype=torch.bfloat16)
                row_scale = (2.0 ** (physical_rows.remainder(5) - 2)).bfloat16()
                ws = scales.repeat(128 * (HEAD_DIM // 32) // 4).reshape(128, HEAD_DIM // 32) * row_scale
                cs = scales.repeat(128 * (HEAD_DIM // 16) // 4).reshape(128, HEAD_DIM // 16) * row_scale
                ws = ws.reshape(1, 128, 1, HEAD_DIM // 32).to(torch.float8_e8m0fnu)
                cs = cs.reshape(1, 128, 1, HEAD_DIM // 16).to(torch.float8_e4m3fn)
                wi.fill_(-2)
                ci.fill_(torch.iinfo(torch.int32).min)
                for row in range(rows):
                    if compressed_keys and row % 2:
                        ci[row, 0] = row % 128
                    else:
                        wi[row, 0] = row % 128
                query.zero_()
            elif case == "empty-compressed":
                ci.fill_(-1)
            elif case == "tile-transitions":
                # Per worker: eight sparse queries, all four compressed parts
                # live on the ninth, then holes again in the suffix.
                ci.fill_(torch.iinfo(torch.int32).min)
                current = ci[start:start + active]
                batch_end = 8 * 32
                dense_end = batch_end + 32
                current[:batch_end, 130:133] = 17
                current[batch_end:dense_end, ::128] = torch.arange(INDEX_TOPK // 128, dtype=torch.int32)
                current[dense_end:, 400:403] = 29
            else:
                ci[(wi < 0).all(dim=-1)] = -1
            if active:
                wi[start] = -1
                ci[start] = -1
            query[:start] = float("nan")
            query[start + active:] = float("nan")
            values.update(query=query, window_indices=wi, window=pack_quantized_cache(wp, ws))
            values.update(compressed_indices=ci, compressed=pack_quantized_cache(cp, cs))
            if not compressed_keys:
                values["compressed_indices"].fill_(-1)
                values["compressed"].zero_()
            values["sink"] = torch.full((LOCAL_H,), -100.0) if case == "codes" else torch.linspace(-6.0, -1.0, LOCAL_H)
            values["cos"] = torch.ones(rows, 32)
            values["sin"] = torch.zeros(rows, 32)
        return values[name].clone()

    shapes = [
        ("query", [rows, LOCAL_H * HEAD_DIM], torch.bfloat16),
        ("window_indices", [rows, WINDOW_KEYS], torch.int32),
        ("window", [window_pages, 128, 1, WINDOW_CACHE_BYTES], torch.uint8),
        ("compressed_indices", [rows, INDEX_TOPK], torch.int32),
        ("compressed", [compressed_pages, 128, 1, COMPRESSED_CACHE_BYTES], torch.uint8),
    ]
    shapes += [("sink", [LOCAL_H], torch.float32), ("cos", [rows, 32], torch.float32), ("sin", [rows, 32], torch.float32)]
    specs = []
    for name, shape, dtype in shapes:
        specs.append(TensorSpec(name, shape, dtype, init_value=lambda name=name: initialize(name)))
    padded = max(16, (active + 15) // 16 * 16)
    specs += [TensorSpec("payload", [padded, LOCAL_H * HEAD_DIM], torch.float8_e4m3fn),
              TensorSpec("scales", [padded, LOCAL_H * (HEAD_DIM // 32)], torch.float8_e8m0fnu)]
    specs += [ScalarSpec("num_tokens", torch.int32, active, compile_runtime=True)]
    specs += [ScalarSpec("start", torch.int32, start, compile_runtime=True)]
    specs += [ScalarSpec("compressed_keys", torch.int32, compressed_keys)]
    return specs


def fused_checks(exact):
    # Preserve the bare attention tolerance in BF16 space, then round its
    # endpoints into the actual group's E4M3 scale. Padding and code fixtures are exact.
    reference = {}

    def golden(t):
        n, start = int(t["num_tokens"]), int(t["start"])
        rows = slice(start, start + n)
        value = golden_gather_sparse_attention(t["query"][rows], t["window_indices"][rows], t["window"],
                                              t["compressed_indices"][rows], t["compressed"], t["sink"],
                                              compressed_keys=int(t["compressed_keys"]), key_tile=64)
        value = value.reshape(n, LOCAL_H * HEAD_DIM // 32, 32).float()
        reference["value"] = value
        t["payload"].view(torch.uint8).zero_()
        t["scales"].view(torch.uint8).zero_()
        if n:
            payload, scale = _quantize_mxfp8_activation(value.flatten(1), scale_alg=0)
            t["payload"][:n] = payload.reshape(n, -1)
            t["scales"][:n].view(torch.uint8).copy_(encode_e8m0(scale).reshape(n, LOCAL_H, 4, 4).transpose(1, 2).reshape(n, -1))

    def check(actual, expected, *, actual_outputs, **_):
        v = reference["value"]
        n = len(v)
        if actual[n:].view(torch.uint8).count_nonzero():
            return False, "padded output is not zero"
        if exact or not n:
            a, b = actual.view(torch.uint8), expected.view(torch.uint8)
            eq = a == b
            if actual.dtype == torch.float8_e4m3fn:
                eq |= ((a | b) & 127) == 0
        else:
            from quant import _ocp_e8m0_codes_from_amax

            err = 0.003 + 0.03 * v.abs()
            codes = actual_outputs["scales"][:n].view(torch.uint8).reshape(n, 4, LOCAL_H, 4).transpose(1, 2).reshape(n, -1)
            if actual.dtype == torch.float8_e8m0fnu:
                lo = _ocp_e8m0_codes_from_amax((v.abs() - err).clamp_min(0).amax(-1))
                hi = _ocp_e8m0_codes_from_amax((v.abs() + err).amax(-1))
                eq = (codes >= lo) & (codes <= hi)
                eq &= (v.abs().amax(-1) != 0) | (codes == 0)
            else:
                inv = torch.where(codes > 0, torch.exp2(127 - codes.float()), 0).unsqueeze(-1)
                def rounded(x):
                    return (x * inv).clamp(-448, 448).to(torch.float8_e4m3fn).float()
                a = actual[:n].float().reshape_as(v)
                eq = (a >= rounded(v - err)) & (a <= rounded(v + err))
        return bool(eq.all()), f"{int((~eq).sum())} invalid MXFP8 output values"

    return golden, {"payload": check, "scales": check}


if __name__ == "__main__":
    import argparse

    from golden import run

    parser = argparse.ArgumentParser(description="Validate packed gather sparse attention on Ascend950")
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a5"], default="a5")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--rows", type=int, help="active row count; defaults to boundary cases")
    parser.add_argument("--compressed-keys", type=int, choices=[0, INDEX_TOPK], help="defaults to both key counts")
    parser.add_argument("--case", choices=["normal", "codes", "tile-transitions", "empty-compressed", "all"], default="all")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--save-data", action="store_true")
    args = parser.parse_args()
    if args.rows is not None and args.rows < 0:
        parser.error("--rows must be nonnegative")
    if args.case in ("tile-transitions", "empty-compressed") and args.compressed_keys == 0:
        parser.error(f"{args.case} requires compressed keys")
    torch.set_num_threads(8)
    keys = (0, INDEX_TOPK) if args.compressed_keys is None else (args.compressed_keys,)
    cases = []
    if args.case in ("normal", "all"):
        cases = [(n + 1, n, 0, "normal") for n in (0, 1, 3, 33, 64, 96, 128, 129)]
        cases += [(13, 7, 3, "normal"), (73, 72, 1, "normal")]
    if args.case in ("codes", "all"):
        cases.append((13, 7, 3, "codes"))
    if args.case in ("tile-transitions", "all"):
        cases.append((322, 320, 1, "tile-transitions"))
    if args.case in ("empty-compressed", "all"):
        cases.append((129, 128, 1, "empty-compressed"))
    if args.rows is not None:
        cases = [(args.rows + 1, args.rows, 1, case)
                 for case in ("normal", "codes", "tile-transitions", "empty-compressed")
                 if args.case in (case, "all")]
    records = []
    for compressed_keys in keys:
        key_cases = list(cases)
        if args.rows is None and compressed_keys and args.case in ("codes", "all"):
            key_cases.append((73, 72, 1, "codes"))
        for rows, active, start, case in key_cases:
            if case in ("tile-transitions", "empty-compressed") and not compressed_keys:
                continue
            specs = build_sparse_attention_specs(rows, active, compressed_keys=compressed_keys, start=start, case=case)
            golden, checks = fused_checks(case == "codes" or active <= 1)
            result = run(
                validate_packed_attention,
                specs,
                a5_default_runtime="host_build_graph",
                golden_fn=golden, compare_fn=checks, compile_only=args.compile_only, save_data=args.save_data,
                config=dict(backend_type=args.backend_type, execution_mode=args.execution_mode, device_id=args.device),
            )
            if not result.passed:
                raise RuntimeError(result.error)
            records.append(dict(compressed_keys=compressed_keys, active=active, start=start, case=case, passed=True))
            status = "SIM_VALIDATED" if args.execution_mode else "DEVICE_VALIDATED"
            if args.compile_only:
                status = "COMPILE_ONLY"
            detail = f"compressed_keys={compressed_keys} active={active} start={start} case={case}"
            print(status, detail, result.work_dir)
    _main_results = records
