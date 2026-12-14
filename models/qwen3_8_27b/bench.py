# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Latency benchmark for the six GDN stages, and the block's other kernels on request.

Times each stage on device over a sweep of sequence lengths, in one process: one
compile and one timed loop per (stage, T), no re-runs for extra samples. The
head counts are the model's own -- the kernels read them from `config.py` and
take only the token count as a shape. The reported number is the mean of the per-round Effective window
-- the same field as the harness's `[RUN] effective_us ... mean=` line.

Shapes follow the reference benchmark (`megagdn-pto/benchmarks/kernel/
bench_gdn_kernels.py`): D = 128, chunk = 128, and its `--l-seg` list. That
benchmark packs `N_seq` sequences into one call, which these kernels do not
support yet, so the sweep varies the single-sequence length instead. Only
chunk_h is sensitive to the difference -- its recurrence is sequential within a
sequence, so N sequences of L tokens have N times the parallelism of one
sequence of N*L. The other five stages do identical work either way.

Inputs are random by default: the stages have no data-dependent control flow and
no denormal path, so values do not move the time. Pass `--data reference` to
time the pipeline's own data instead; that builds a float64 reference chain on
the host and is only affordable at small T.

    python models/qwen3_8_27b/bench.py -p a2a3 -d 0
    python models/qwen3_8_27b/bench.py -p a2a3 -d 0 --seq-len 4096,8192,16384

This is a manually invoked benchmark. Effective timings require a device.
"""
import argparse
import dataclasses
import importlib
import json
import os
import statistics
import time
from math import gcd

from models.qwen3_8_27b.chunk_cumsum import CHUNK_TILE
from models.qwen3_8_27b.config import QWEN3_8_27B

STAGES = ("chunk_cumsum", "scaled_dot_kkt", "solve_tril", "wy_fast",
          "chunk_h", "chunk_o")
# The block's other kernels (Q4), off by default: `--stages gated_rmsnorm`. Their
# shape is (t, h) only. In the order the block runs them.
BLOCK_KERNELS = ("quant_x", "in_proj_qkv", "in_proj_z", "in_proj_ab", "short_conv",
                 "qk_norm_gate", "gated_rmsnorm", "out_proj")
# The whole block as one program, for the composed number against the sum of the
# parts above: `--stages gdn_block`. It carries its own run config.
COMPOSED = ("gdn_block",)

D = QWEN3_8_27B.linear_value_head_dim
CHUNK = CHUNK_TILE
H = QWEN3_8_27B.linear_num_value_heads
HG = QWEN3_8_27B.linear_num_key_heads
# One shape by default so a bare run stays a few minutes; the reference
# benchmark's own --l-seg list is 4096, 8192, 16384 and --seq-len takes it.
SEQ_LENS = (8192,)


def _random_specs(specs):
    """Same shapes and dtypes, values drawn at random instead of from the chain.

    Outputs are left alone. TensorSpec.direction is stamped from the compiled
    kernel, so it cannot be read before the run; an output is the spec its
    builder gave no `init_value`, which is how every entry here writes one.
    """
    import torch
    from golden import TensorSpec

    # Constants, not data: randomising these would have solve_tril contract against a
    # random matrix instead of -I, and leave the strict causal mask non-triangular.
    leave_alone = {"mask", "mask_strict", "tril", "eye", "m_diag", "m_low", "row_base",
                   "state_rows", "row_ends"}
    out = []
    for spec in specs:
        if not isinstance(spec, TensorSpec) or spec.name in leave_alone or spec.init_value is None:
            out.append(spec)
            continue
        dtype = spec.dtype
        shape = list(spec.shape)
        if dtype in (torch.float16, torch.bfloat16, torch.float32):
            init = (lambda s=shape, dt=dtype: torch.randn(s, dtype=dt) * 0.1)
        else:
            init = (lambda s=shape, dt=dtype: torch.zeros(s, dtype=dt))
        out.append(dataclasses.replace(spec, init_value=init))
    return out


def bench_stage(stage: str, t: int, backend_type: str, device: int,
                rounds: int, warmup: int, data: str, sim: bool = False) -> dict:
    """One compile and one timed loop. Returns the record for this (stage, shape)."""
    from golden import run

    module_name = "chunk_o_pipe" if stage == "chunk_o" else stage
    mod = importlib.import_module(f"models.qwen3_8_27b.{module_name}")
    config = dict(backend_type=backend_type, execution_mode=sim, device_id=device)
    if stage in COMPOSED:
        fn = mod.build_kernel(t=t)
        config = mod.run_config(backend_type=backend_type, sim=sim, device=device, t=t)
        specs = mod.build_tensor_specs(t=t)
    elif stage == "gated_rmsnorm":
        fn = mod.gdn_gated_rmsnorm_bf16_test
        specs = mod.build_tensor_specs(t=t, quant=False)
    elif stage == "chunk_o":
        fn = mod.gdn_chunk_o_pipe_test
        specs = mod.build_tensor_specs(t=t)
        config["ring_heap"] = mod.PIPE_RING_HEAP
    elif stage == "chunk_h":
        # The recurrence also resumes and publishes the cache hand-off, so the stage
        # carries the owner specs. One owner spanning the call, as a prefill issues it.
        fn = mod.gdn_chunk_h_final_test
        specs = mod.build_final_tensor_specs(t=t)
    elif stage in ("in_proj_ab", "quant_x", "qk_norm_gate"):
        fn = getattr(mod, f"gdn_{stage}_test")
        specs = mod.build_tensor_specs(t=t)
    elif stage == "in_proj_z":
        fn = mod.build_kernel(t=t, m_group=gcd(t // mod.M_TILE, mod.M_GROUP))
        specs = mod.build_tensor_specs(t=t)
    elif stage in BLOCK_KERNELS:
        fn = mod.build_kernel(t=t)
        specs = mod.build_tensor_specs(t=t)
    else:
        # The six delta-rule kernels take their shape from the model config and the
        # token count from a dynamic dimension, so the only thing to vary is T.
        fn = getattr(mod, f"gdn_{stage}_test")
        specs = mod.build_tensor_specs(t=t)
    if data == "random":
        specs = _random_specs(specs)

    started = time.time()
    result = run(
        fn=fn,
        specs=specs,
        golden_fn=None,                       # timing only; correctness is each entry's own run
        config=config,
    )
    rec = dict(stage=stage, t=t, h=H, hg=HG, d=D, chunk=CHUNK, rounds=rounds,
               warmup=warmup, data=data, ok=bool(result.passed),
               compile_and_run_s=round(time.time() - started, 2))
    samples = []
    if result.bench is not None:
        try:
            samples = [s for s in result.bench.per_round("effective") if s > 0]
        except Exception:                     # noqa: BLE001 -- no span tree on *sim
            samples = []
    if samples:
        rec.update(mean_us=round(statistics.fmean(samples), 1),
                   median_us=round(statistics.median(samples), 1),
                   min_us=round(min(samples), 1), max_us=round(max(samples), 1))
    return rec


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-p", "--backend", dest="backend_type", choices=["a2a3", "a5"], default="a2a3")
    parser.add_argument("--sim", dest="execution_mode", action="store_true")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--seq-len", type=str,
                        default=",".join(str(x) for x in SEQ_LENS),
                        help="comma-separated single-sequence token counts")
    parser.add_argument("--stages", type=str, default=",".join(STAGES))
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--data", choices=["random", "reference"], default="random")
    parser.add_argument("--json", type=str, default=None,
                        help="write the records here as JSON")
    args = parser.parse_args()

    os.environ["PYPTO_BENCH"] = "1"
    os.environ["PYPTO_BENCH_ROUNDS"] = str(args.rounds)
    os.environ["PYPTO_BENCH_WARMUP"] = str(args.warmup)

    seq_lens = [int(x) for x in args.seq_len.split(",") if x]
    stages = [s for s in args.stages.split(",") if s]
    if args.backend_type == "a5" and "chunk_o" in stages:
        parser.error("the chunk_o stage times chunk_o_pipe, whose authored cross-core "
                     "events have no a5 path; drop it from --stages")

    records = []
    for t in seq_lens:
        for stage in stages:
            rec = bench_stage(stage, t, args.backend_type, args.device,
                              args.rounds, args.warmup, args.data, sim=args.execution_mode)
            records.append(rec)
            print(f"[bench] {stage:<16} T={t:<7} H={H:<3} Hg={HG:<3} "
                  f"mean={rec.get('mean_us', float('nan'))} us "
                  f"(median={rec.get('median_us')}, min={rec.get('min_us')}, "
                  f"max={rec.get('max_us')})", flush=True)

    print()
    print(format_table(records))
    if args.json:
        platform = f"{args.backend_type}sim" if args.execution_mode else args.backend_type
        payload = dict(platform=platform, device=args.device, d=D, chunk=CHUNK,
                       rounds=args.rounds, warmup=args.warmup, data=args.data,
                       metric="effective_us", records=records)
        with open(args.json, "w") as fh:
            json.dump(payload, fh, indent=1)
        print(f"[bench] wrote {args.json}")
    return 0 if all(r["ok"] for r in records) else 1


def format_table(records: list[dict]) -> str:
    """Stages down the rows, shapes across the columns, mean Effective µs."""
    shapes = sorted({(r["t"], r["h"]) for r in records})
    stages = [s for s in STAGES + BLOCK_KERNELS + COMPOSED
              if any(r["stage"] == s for r in records)]
    by = {(r["stage"], r["t"], r["h"]): r for r in records}
    head = f"| {'stage':<16} |" + "".join(f" T={t} H={h} |" for t, h in shapes)
    rule = f"|{'-' * 18}|" + "".join("-" * (len(f" T={t} H={h} |") - 1) + "|"
                                     for t, h in shapes)
    lines = [head, rule]
    for stage in stages:
        cells = []
        for t, h in shapes:
            rec = by.get((stage, t, h))
            width = len(f" T={t} H={h} ")
            cells.append(f"{rec.get('mean_us', 'n/a') if rec else '-':>{width}}|")
        lines.append(f"| {stage:<16} |" + "".join(cells))
    total = []
    for t, h in shapes:
        vals = [by[(s, t, h)].get("mean_us") for s in stages if (s, t, h) in by]
        # A stage with no timing leaves the total unknown; one that legitimately
        # measured 0.0 does not. `all(vals)` cannot tell those apart, and `all([])`
        # is True, which would print a total of 0 for a shape that has no records.
        complete = bool(vals) and all(v is not None for v in vals)
        width = len(f" T={t} H={h} ")
        total.append(f"{round(sum(vals), 1) if complete else '-':>{width}}|")
    lines.append(f"| {'TOTAL':<16} |" + "".join(total))
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
