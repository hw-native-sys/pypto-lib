# Benchmarking Rules

## Core Principle

**Wall time is the objective. Core busy time explains it.**

A change is a win when it lowers the end-to-end device wall time of the case
being tuned. Core busy time — the AIC/AIV time the swimlane and PMU attribute to
actual compute — is the **second** priority: use it to explain why wall time
moved, and to break ties between changes that measure the same.

| Wall time | Core busy time | Verdict |
| --- | --- | --- |
| ↓ | ↓ | Keep. |
| ↓ | ↑ | Keep — wall time wins. A shorter critical path bought with redundant work is a legitimate trade. |
| = | ↓ | Not a win yet. Keep it only if it unblocks a follow-up change, and say so — do not claim a speedup. |
| ↑ | ↓ | Revert. |

**Never report a busy-time or utilization improvement as if it were a speedup.**

Where the numbers come from — see
[`docs/debug-and-tune/performance-tuning.md`](../../docs/debug-and-tune/performance-tuning.md):

| Metric | Source | Quote |
| --- | --- | --- |
| Wall time | [`PYPTO_BENCH=1` benchmark output](../../docs/debug-and-tune/performance-tuning.md#measuring-the-benchmark-loop-pypto_bench) | `median=` for TMR Effective or A5 host-graph AICore wall. Compare matching metrics and aggregation |
| Core busy time | chip swimlane per-task durations; PMU `*_busy_cycles` vs `pmu_total_cycles` | The bottleneck pipe's ratio |

A `*sim` platform prints `effective_us unavailable: no device-domain spans`. A
simulator run can confirm compile and correctness; it **cannot rank two
variants**. Every wall-time claim needs a real device.

## Reuse Everything — One Compile, One Golden, One Process

Iteration cost is dominated by compile, input generation, and the torch golden —
none of which is the thing being measured. Do not pay for them twice.

1. **Never re-run the same script to collect more samples.** The benchmark loop
   already repeats in-process: `PYPTO_BENCH_ROUNDS` timed rounds after
   `PYPTO_BENCH_WARMUP` discarded ones. N samples means one run with N rounds,
   not N runs.
2. **Freeze the golden once.** Capture with `--save-data`, then replay every
   later run with `--golden-data <work_dir>/data` — input generation and the
   torch recompute drop out. Regenerate only when specs, inputs, or the
   reference computation change. See
   [`docs/run-and-validate/save-and-replay.md`](../../docs/run-and-validate/save-and-replay.md).
3. **Reuse the compiled work dir** — `--runtime-dir <build_output/…>` skips
   the pypto compile while validation logic, `golden_fn`, or the generated
   `.cpp` / `.pto` change. Reuse it only while the kernel source stays
   compatible with that build: the directory carries the program it was
   compiled from, so a DSL, spec, or shape change makes it stale and requires
   a fresh compile. A replay benchmarks under `PYPTO_BENCH=1` (L2 and L3), which
   is how a patched `.cpp` — e.g. task-timing slot tags — gets timed. The one
   exception is a spec with a stepped scalar (`ScalarSpec(benchmark_step=…)`):
   the harness skips the benchmark and says so, and that entry needs a compile.
4. **Batch a sweep into one process.** When comparing K tile sizes or constants,
   prefer a single process that runs all K variants over K invocations. When
   separate processes are unavoidable, they must still share one frozen golden
   directory.
5. **Cut rounds while iterating; restore them for the number you report.** 100
   rounds is ~0.1 s of device time for a decode step but minutes for a long
   prefill or a multi-card run. Any two numbers being compared must come from
   the same rounds and warmup. The local harness defaults to 100 measured
   rounds and 5 warmups. To reproduce Daily CI, use the sampling settings
   from the [case manifest](../../.github/scripts/perf_cases.json) at the
   revision being compared (currently 100 measured rounds and 10 warmups).
6. **Keep the baseline's build and data until the comparison is reported.**
   Re-measuring a baseline you already measured is the same waste as re-running
   a variant.

Neither flag is universal: an entry may expose `--save-data`, `--golden-data`,
both, or neither. Check the target's `--help` first and add the missing argparse
option and its keyword forwarding as described in
[Save and Replay Golden Data](../../docs/run-and-validate/save-and-replay.md)
before running the loop below.

```bash
# Capture once: compile, generate inputs, compute the golden, freeze it.
PYPTO_BENCH=1 PYPTO_BENCH_ROUNDS=20 python <kernel>.py -p a2a3 -d 0 --save-data
```

```bash
# Every later timed run: same compile path, no input gen, no torch golden.
PYPTO_BENCH=1 PYPTO_BENCH_ROUNDS=20 python <kernel>.py -p a2a3 -d 0 --golden-data build_output/<ProgramName>_<ts>/data
```

## Distributed (L3) timing

Report the benchmark headline `median=` for both local tuning and Daily CI.
Sum each rank's dispatch durations within a round, take the maximum across
ranks in that round, then take the median across measured rounds. If the
user requests the mean, average the same per-round maxima. The rank with
the longest total can change from round to round.

- Record the runtime and start behavior. A5 host_build_graph follows the
  program's dependencies. Other local hardware runtimes can use Golden's
  HCCL stream barrier. Compare runs with matching start behavior, metrics,
  warmup and measurement counts. Rebuild baselines that only recorded a
  single rank's summary.
- Preserve per-rank samples to diagnose startup jitter, imbalance and waits
  during execution. Do not subtract waits or select a rank for the benchmark.
- Require complete rank and round data. Flattened samples and individual
  swimlane spans cannot establish a distributed round time.
- `host_union_mean_us` includes host dispatch overhead. Keep it separate
  from device timing.

## Reporting a Result

Report the platform, devices, rounds, warmup, metric, aggregation, baseline
and golden replay status. A number without those cannot be reproduced or trusted.
