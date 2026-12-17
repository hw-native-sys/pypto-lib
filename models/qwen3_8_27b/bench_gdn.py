# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Benchmark single-sequence GDN prefill stages for Qwen3.5-0.8B and Qwen3.8-27B on Ascend A2/A3 or A5."""

import argparse
import importlib
import json
import os
import statistics
import sys
import time
from dataclasses import replace
from math import gcd
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from golden import TensorSpec, run
from golden.runner import _aicore_wall_us
from models.qwen3_8_27b.config import QWEN3_5_0_8B, QWEN3_8_27B
from models.qwen3_8_27b import chunk_cumsum, chunk_h, chunk_o_pipe, gdn_block, scaled_dot_kkt, solve_tril, wy_fast
from models.qwen3_8_27b import delta_rule_reference as delta
from models.qwen3_8_27b.reference import flat_state, make_inputs, to_hT

MODELS = {model.name: model for model in (QWEN3_5_0_8B, QWEN3_8_27B)}
CHUNK = chunk_cumsum.CHUNK_TILE
STAGES = ("chunk_cumsum", "scaled_dot_kkt", "solve_tril", "wy_fast", "chunk_h", "chunk_o")
BLOCK_KERNELS = ("quant_x", "in_proj_qkv", "in_proj_z", "in_proj_ab", "short_conv",
                 "qk_norm_gate", "gated_rmsnorm", "out_proj")


def _block_case(stage, t, data_mode):
    """Build a standalone 27B kernel using its operator's tensor specs."""
    module = importlib.import_module(f"models.qwen3_8_27b.{stage}")
    if stage == "gated_rmsnorm":
        fn = module.gdn_gated_rmsnorm_bf16_test
        specs = module.build_tensor_specs(t=t, quant=False)
    else:
        if stage in ("in_proj_qkv", "in_proj_z"):
            fn = module.build_kernel(t=t, m_group=gcd(t // module.M_TILE, module.M_GROUP))
        elif stage in ("quant_x", "in_proj_ab", "qk_norm_gate"):
            fn = module.build_kernel()
        else:
            fn = module.build_kernel(t=t)
        specs = module.build_tensor_specs(t=t)

    def random_input(spec):
        if spec.dtype.is_floating_point:
            return torch.randn(spec.shape, dtype=spec.dtype) * 0.1
        return torch.zeros(spec.shape, dtype=spec.dtype)

    if data_mode == "random":
        for index, spec in enumerate(specs):
            if isinstance(spec, TensorSpec) and spec.init_value is not None and spec.name != "row_base":
                specs[index] = replace(spec, init_value=lambda source=spec: random_input(source))
    return fn, specs


def _reference_inputs(t, stages, model):
    """Prepare the reference chain once, through the last selected delta-rule stage's inputs."""
    last = max((i for i, stage in enumerate(STAGES) if stage in stages), default=-1)
    if last < 0:
        return {}
    data = make_inputs(t, model.linear_num_value_heads, model.linear_value_head_dim, model.linear_num_key_heads)
    data["beta_ht"] = to_hT(data["beta"])
    if last >= 1:
        data["g_sum"] = delta.cumsum_ref(data["g"], CHUNK)
        data["g_sum_ht"] = to_hT(data["g_sum"])
    if last >= 2:
        data["a"] = delta.kkt_ref(data["k"], data["beta"], data["g_sum"], CHUNK).half()
    if last >= 3:
        data["a_inv"] = delta.solve_tril_ref(data["a"], CHUNK).half()
    if last >= 4:
        w, u = delta.wy_fast_ref(data["k"], data["v"], data["beta"], data["a_inv"], data["g_sum"], CHUNK)
        data.update(w=w.half(), u=u.half())
    if last >= 5:
        state, v_new, _ = delta.chunk_h_ref(data["k"], data["w"], data["u"], data["g_sum"], CHUNK)
        data.update(state=flat_state(state), v_new=v_new.half())
    return data


def _stage_case(stage, t, data, model):
    """Build the operator and its inputs for the selected model."""
    H, HG, D = model.linear_num_value_heads, model.linear_num_key_heads, model.linear_value_head_dim
    fp16, fp32, i32 = torch.float16, torch.float32, torch.int32
    head_shape = [t, H, D]
    key_shape = [t, HG, D]
    gate_shape = [H, t]
    matrix_shape = [t, H, CHUNK]
    state_shape = [t // CHUNK * H * D, D]
    mask_shape = [CHUNK, CHUNK]

    def inp(name, shape, dtype, key=None):
        def draw():
            return torch.randn(shape, dtype=dtype) * 0.1

        source = data.get(key or name, draw)
        return TensorSpec(name, shape, dtype, init_value=source)

    def mask(name, diagonal):
        return TensorSpec(name, mask_shape, fp32, init_value=lambda: torch.ones(mask_shape, dtype=fp32).tril(diagonal))

    if stage == "chunk_cumsum":
        specs = [inp("g", [t, H], fp32), mask("tril", 0), TensorSpec("g_sum", gate_shape, fp32)]
        return chunk_cumsum.build_kernel(heads=H), specs
    if stage == "solve_tril":
        specs = [
            inp("a_in", matrix_shape, fp16, "a"),
            TensorSpec("eye", mask_shape, fp16, init_value=lambda: solve_tril.eye_block(CHUNK)),
            TensorSpec("m_diag", mask_shape, fp16, init_value=lambda: solve_tril.blk_masks()[0]),
            TensorSpec("m_low", mask_shape, fp16, init_value=lambda: solve_tril.blk_masks()[1]),
            TensorSpec("t_out", matrix_shape, fp16),
        ]
        return solve_tril.build_kernel(heads=H), specs

    k = inp("k", key_shape, fp16)
    g_sum = inp("g_sum", gate_shape, fp32, "g_sum_ht")
    if stage == "scaled_dot_kkt":
        beta = inp("beta", gate_shape, fp32, "beta_ht")
        specs = [k, beta, g_sum, mask("mask", -1), TensorSpec("a_out", matrix_shape, fp16)]
        return scaled_dot_kkt.build_kernel(heads=H, key_heads=HG), specs
    if stage == "wy_fast":
        specs = [
            k, inp("v", head_shape, fp16), inp("a_in", matrix_shape, fp16, "a_inv"),
            inp("beta", gate_shape, fp32, "beta_ht"), g_sum,
            TensorSpec("w_out", head_shape, fp16), TensorSpec("u_out", head_shape, fp16),
        ]
        return wy_fast.build_kernel(heads=H, key_heads=HG), specs
    if stage == "chunk_h":
        specs = [
            k, inp("w", head_shape, fp16), inp("u", head_shape, fp16), g_sum,
            TensorSpec("row_base", [t], i32),
            TensorSpec("state_rows", [1], i32),
            TensorSpec("row_ends", [1], i32, init_value=t),
            TensorSpec("final_state", [1, H, D, D], fp32),
            TensorSpec("state", state_shape, fp16), TensorSpec("v_new", head_shape, fp16),
        ]
        return chunk_h.build_kernel(heads=H, key_heads=HG), specs
    specs = [
        inp("q", key_shape, fp16), k, inp("v", head_shape, fp16, "v_new"),
        inp("state", state_shape, fp16), g_sum, mask("mask", 0), TensorSpec("o_out", head_shape, fp16),
    ]
    return chunk_o_pipe.build_kernel(heads=H, key_heads=HG), specs


def _bench_case(stage, t, data, args, model):
    config = dict(backend_type=args.backend, execution_mode=args.sim, device_id=args.device)
    if stage == "gdn_block":
        fn = gdn_block.build_packed_kernel(t, rows=1, config=model)
        specs = gdn_block.build_packed_tensor_specs(t=t, starts=(0,), state_rows=(0,), pool_rows=1, config=model)
        config = gdn_block.run_config(args.backend, args.sim, args.device, t=t)
    elif stage in BLOCK_KERNELS:
        fn, specs = _block_case(stage, t, args.data)
    else:
        fn, specs = _stage_case(stage, t, data, model)
        if stage == "chunk_o":
            config["ring_heap"] = chunk_o_pipe.PIPE_RING_HEAP

    heads = f"H={model.linear_num_value_heads} Hg={model.linear_num_key_heads}"
    print(f"[bench] {model.name} {stage} T={t} {heads}", flush=True)
    started = time.monotonic()
    result = run(fn=fn, specs=specs, config=config)
    data_mode = "generated_layer" if stage == "gdn_block" else args.data
    record = dict(model=model.name, stage=stage, t=t, data=data_mode, ok=result.passed,
                  compile_and_run_s=round(time.monotonic() - started, 2))
    samples = []
    stats = result.bench
    record["metric"] = "effective_us"
    if stats is not None and not args.sim:
        samples = [sample for sample in stats.per_round("effective") if sample > 0]
        if not samples and args.backend == "a5":
            record["metric"] = "aicore_wall_us"
            wall = [_aicore_wall_us(inv) for inv in stats.invocations]
            if len(wall) == stats.rounds and all(value and value > 0 for value in wall):
                samples = wall
    if samples:
        record.update(samples=len(samples), median_us=round(statistics.median(samples), 1),
                      mean_us=round(statistics.fmean(samples), 1), min_us=round(min(samples), 1),
                      max_us=round(max(samples), 1))
    if not result.passed:
        record["error"] = str(result.error)
        print(f"[bench] {stage} T={t} failed: {result.error}", flush=True)
    elif not args.sim and not samples:
        print(f"[bench] {stage} T={t} has no device samples", flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=(*MODELS, "both"), default=QWEN3_5_0_8B.name,
                        help="model to benchmark (default: %(default)s)")
    parser.add_argument("-p", "--backend", choices=["a2a3", "a5"], default="a2a3")
    parser.add_argument("--sim", action="store_true", help="run on the simulator without device timing")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--seq-len", default="8192",
                        help=f"comma-separated positive multiples of {CHUNK}; chunk_cumsum requires "
                             f"multiples of {chunk_cumsum.DISPATCH_TOKENS}")
    available = (*STAGES, "gdn_block", *BLOCK_KERNELS)
    parser.add_argument("--stages", default=",".join(STAGES),
                        help="comma-separated subset of " + ", ".join((*STAGES, "gdn_block"))
                        + " or, for Qwen3.8-27B only, " + ", ".join(BLOCK_KERNELS))
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--data", choices=["random", "reference"], default="random",
                        help="input source for standalone kernels; gdn_block uses generated layer weights")
    parser.add_argument("--json", type=Path, help="write timing records to this file")
    args = parser.parse_args()

    try:
        lengths = list(dict.fromkeys(int(token) for token in args.seq_len.split(",")))
    except ValueError:
        parser.error("--seq-len must contain comma-separated integers")
    if any(t <= 0 or t % CHUNK for t in lengths):
        parser.error(f"--seq-len must contain positive multiples of {CHUNK}")
    stages = list(dict.fromkeys(stage.strip() for stage in args.stages.split(",")))
    if any(stage not in available for stage in stages):
        parser.error("--stages must contain valid stage names listed in --help")
    if args.model != QWEN3_8_27B.name and set(stages).intersection(BLOCK_KERNELS):
        parser.error(f"standalone block kernels require --model {QWEN3_8_27B.name}")
    stage_alignment = {
        "chunk_cumsum": chunk_cumsum.DISPATCH_TOKENS,
        "short_conv": 256,
        "qk_norm_gate": 256,
        "gdn_block": gdn_block.PACKED_SEQ_TILE,
    }
    for stage, alignment in stage_alignment.items():
        if stage in stages and any(t % alignment for t in lengths):
            parser.error(f"{stage} requires --seq-len to be a multiple of {alignment}")
    if args.rounds < 1 or args.warmup < 0:
        parser.error("--rounds must be positive and --warmup must be nonnegative")

    os.environ.update(PYPTO_BENCH="0" if args.sim else "1",
                      PYPTO_BENCH_ROUNDS=str(args.rounds), PYPTO_BENCH_WARMUP=str(args.warmup))
    models = MODELS.values() if args.model == "both" else (MODELS[args.model],)
    records = []
    for model in models:
        model_records = []
        for t in lengths:
            data = _reference_inputs(t, stages, model) if args.data == "reference" else {}
            model_records.extend(_bench_case(stage, t, data, args, model) for stage in stages)

        for metric, label in (("effective_us", "Effective"), ("aicore_wall_us", "AICore wall")):
            by_case = {(r["stage"], r["t"]): r for r in model_records if r["metric"] == metric}
            if not by_case:
                continue
            print(f"\n{model.name} median {label} latency (µs)")
            print("| Stage | " + " | ".join(f"T={t}" for t in lengths) + " |")
            print("|" + " --- |" * (len(lengths) + 1))
            for stage in stages:
                if any((stage, t) in by_case for t in lengths):
                    cells = [str(by_case.get((stage, t), {}).get("median_us", "n/a")) for t in lengths]
                    print(f"| {stage} | " + " | ".join(cells) + " |")
        records.extend(model_records)

    if args.json:
        platform = f"{args.backend}sim" if args.sim else args.backend
        metrics = {record["metric"] for record in records}
        metric = metrics.pop() if len(metrics) == 1 else "mixed"
        payload = dict(platform=platform, device=args.device, model=args.model, chunk=CHUNK,
                       rounds=args.rounds, warmup=args.warmup, data=args.data, metric=metric, records=records)
        for model in models:
            dims = dict(h=model.linear_num_value_heads, hg=model.linear_num_key_heads, d=model.linear_value_head_dim)
            if args.model == "both":
                payload.setdefault("dimensions", {})[model.name] = dims
            else:
                payload.update(dims)
        args.json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0 if all(record["ok"] and (args.sim or "median_us" in record) for record in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
