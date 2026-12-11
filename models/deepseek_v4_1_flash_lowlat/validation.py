# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Build static operator fixtures and run their distributed A5 goldens."""

import argparse
import inspect

if not __package__:
    __package__ = "models.deepseek_v4_1_flash_lowlat"

import pypto.language as pl
import torch
import torch.nn.functional as F
from pypto.ir import DistributedConfig

from golden import TensorSpec, run

from .config import TP_SIZE
from .engram import KV_OUT, golden_engram_projection
from .quant import pack_fp4_panels, pack_fp8_nz, pack_mx_b_scale


def operator_specs(entry, initial):
    types = {pl.UINT8: torch.uint8, pl.BF16: torch.bfloat16, pl.FP32: torch.float32, pl.INT32: torch.int32, pl.INT64: torch.int64,
             pl.FP8E4M3FN: torch.float8_e4m3fn, pl.FP8E8M0: torch.float8_e8m0fnu}
    annotations = inspect.get_annotations(entry._func, eval_str=True)
    return [TensorSpec(name, list(annotations[name].shape), types[annotations[name].dtype],
                       init_value=initial.get(name)) for name in entry.param_names]


def small_fp8(shape):
    return pack_fp8_nz(torch.randint(-3, 4, shape, dtype=torch.int8).to(torch.float8_e4m3fn))


def small_fp4_indices(shape, padding):
    """Generate small signed E2M1 weights with zero-padded local channels."""
    codes = torch.randint(-5, 6, shape, dtype=torch.int8)
    indices = torch.where(codes < 0, 8 - codes, codes).to(torch.uint8)
    return F.pad(indices, padding)


def small_fp4_panels(shape, n_tile, padding=()):
    return pack_fp4_panels(small_fp4_indices(shape, padding), n_tile)


def small_scale(shape):
    return pack_mx_b_scale(torch.randint(119, 123, shape, dtype=torch.uint8)).view(torch.float8_e8m0fnu)


def exact_fp8_bytes(actual, expected, **kwargs):
    mismatches = (actual.view(torch.uint8) != expected.view(torch.uint8)).sum().item()
    return mismatches == 0, f"{mismatches} packed bytes differ"


def run_operator(entry, specs, golden, *, rtol, atol, compare_fn=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--platform", choices=("a5",), default="a5")
    parser.add_argument("--tp", choices=(2, 4, 8), type=int, default=TP_SIZE)
    parser.add_argument("-d", "--device", default=",".join(map(str, range(TP_SIZE))))
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--runtime-dir", type=str, default=None)
    args = parser.parse_args()
    devices = [int(value) for value in args.device.split(",")]
    if len(devices) != TP_SIZE or len(set(devices)) != TP_SIZE or min(devices) < 0:
        parser.error(f"expected {TP_SIZE} distinct non-negative device IDs")
    config = dict(backend_type="a5", execution_mode=False, distributed_config=DistributedConfig(device_ids=devices))
    torch.manual_seed(71)
    result = run(
        fn=entry,
        specs=specs(),
        golden_fn=golden,
        rtol=rtol,
        atol=atol,
        compare_fn=compare_fn,
        config=config,
        compile_only=args.compile_only,
        runtime_dir=args.runtime_dir,
        a5_default_runtime="host_build_graph",
    )
    if not result.passed:
        raise SystemExit(result.error or 1)


def test_engram_projection():
    """Compare both packed scale banks and every TP column boundary with dense projection."""
    generator = torch.Generator().manual_seed(41)
    k = 128
    activation = torch.randint(-4, 5, (2, 6, k), generator=generator).float()
    weight = torch.randint(-4, 5, (2, k, KV_OUT), dtype=torch.int8, generator=generator).to(torch.float8_e4m3fn)
    codes = torch.randint(124, 131, (2, k // 32, KV_OUT), dtype=torch.uint8, generator=generator)
    scales = (codes.float() - 127).exp2().repeat_interleave(32, dim=1)
    expected = (activation @ (weight.float() * scales)).bfloat16()
    for tp in (2, 4, 8):
        weights = weight.chunk(tp, dim=-1)
        packed = [pack_mx_b_scale(shard).flatten(0, 1) for shard in codes.chunk(tp, dim=-1)]
        actual = golden_engram_projection(activation, weights, packed)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
