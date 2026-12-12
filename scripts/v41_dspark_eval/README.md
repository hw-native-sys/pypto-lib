# DeepSeek V4.1 Flash DSpark evaluation on Ascend A5

This experimental suite is for standalone evaluation and is excluded from mainline merge.
Run `python scripts/v41_dspark_eval/eval.py` from the pypto-lib repository root.
The suite uses eight physical A5 devices and four verification rows per request (three draft tokens).

## Quick start and terminal logs

The operator display and Markdown report default to Chinese. Use `--lang en`
for English or set `"lang": "en"` in the JSON config. CSV and JSON field names
stay the same. Run the following commands from the repository root.

```bash
EVAL=scripts/v41_dspark_eval/eval.py
python "$EVAL" init-config -o eval_config.json
python "$EVAL" doctor --config eval_config.json --self-test
python "$EVAL" doctor --config eval_config.json --lang en
```

Every public command records a timestamped UTF-8 transcript, including worker
output, pauses and failures. The path is printed at startup and on exit.
The default directory is `<explicit-output-dir>/logs` when `--output-dir` is
given, otherwise `<workdir>/logs`. Set `--log-dir` or `paths.log_dir` to collect
runs together. `--log-file` selects one new file and refuses to overwrite an
existing file. Interactive terminals refresh progress in place. Transcripts
use plain lines without ANSI controls. Quiet stages report elapsed time
every 15 seconds. Native logging defaults to warnings and errors. Set
`PYPTO_RUNTIME_LOG=timing` to display native timing diagnostics.
`--no-report` still saves the transcript.
Each report lists the transcript in its artifact index and JSON
`files.terminal_log`. A rebuilt report keeps the original measurement
environments and their log references separate from its own.

## Pinned sources

The defaults match the previously verified eight-card 128K run. They are
independent of upstream branch movement. The driver can live on a different
PR commit as long as the selected model and golden trees match the lib pin.
The report records both the checkout revision and the requested source pin.

| Component | Default revision | CLI override |
|---|---|---|
| pypto-lib model and golden | `05f3321f95a7b9a0bb2f1d969d2d0a19232af69b` | `--lib-commit` |
| PyPTO | `531f7a18e8128114472f01978aa87769b65bd63f` | `--pypto-commit` |
| simpler | `ceb99e6a1b484c4dc94145ad17194dd1c69eb96c` | `--simpler-commit` |
| pypto-serving | `e4173a7bc00de475894555ca1ca7e08a06e91ce3` | `--serving-commit` |
| PTO ISA | `b226bae3f4908b808f460882563df14c4d11b01f` | `--pto-isa-commit` |
| PTOAS binary | `0.80` | `--ptoas-version` |

Edit `pins.pypto_lib`, `pins.pypto`, `pins.simpler`, `pins.pypto_serving`,
`pins.pto_isa` and `pins.ptoas` in the generated config or pass CLI overrides.
Use full 40-digit Git SHAs. Branches, tags and abbreviated revisions are
rejected. Keep the ISA pin aligned with the selected simpler revision.
For a different version pair, use a separate work directory.

```bash
# Resolve sources with a single configuration shared by all commands.
python "$EVAL" sync --config eval_config.json
python "$EVAL" doctor --config eval_config.json
# A CLI override applies to this invocation only.
python "$EVAL" doctor --config eval_config.json --lib-commit "$LIB_SHA"
```

`sync` first reuses matching local sources. For missing revisions it fetches
the exact commits into isolated checkouts under `<workdir>/sources`, keeping
the existing branches intact. It writes `sources/resolved.json`. It does not
install native libraries or PTOAS. Build new checkouts per the installation
guide before use. Use `--lib-dir`, `--pypto-src`, `--simpler-root`,
`--serving-dir` and `--ptoas-root` for existing source builds. The CLI verifies
the required checkouts and native runtime before compilation or measurement.
Use the same environment for CPU and device jobs, including `PYTHONPATH`
and `LD_LIBRARY_PATH`. Keep reports in a separate directory from checkouts.
The `report` command can read saved measurements without a live toolchain.

## Evaluation contract

Accuracy uses native EP8, EPLB off, full real weights, natural acceptance and the
LM-head TP and Engram configuration of the serving snapshot (TP8 and device Engram by default).
Performance defaults to 131,072 prefilled tokens, EPLB on, real routing, LM-head TP1,
three warmup rounds and ten measured rounds at 3.4 committed tokens per request per step.

The default sweep runs 28 cases. Global batches 8, 16, 32, 64, 128, 256 and 512
correspond to 1, 2, 4, 8, 16, 32 and 64 active requests per card.
For GB8 the compiled per-rank batch is two, with one inactive slot checked on every step.

| Requested EP | Deployment | Target logical experts / slots per card | Draft logical experts / slots per card |
|---|---|---:|---:|
| 8 | Native EP8 | 384 / 49 | 128 / 17 |
| 16 | Equivalent on EP8 | 192 / 25 | 64 / 9 |
| 32 | Equivalent on EP8 | 96 / 13 | 32 / 5 |
| 64 | Equivalent on EP8 | 48 / 7 | 16 / 3 |

EPLB adds one redundant slot to each bank per card. Larger EP modes match the per-card
expert counts using a reduced logical expert set. Communication and throughput cover
the eight physical devices only. `--no-eplb` removes the redundant slots.
Use `--routing-mode balanced` for a forced balanced workload. The default
`--engram-mode deepinfer` uses 16 million real checkpoint rows and device groups of four.
`--engram-mode host-full` uses the full table in host memory.

The acceptance plan balances integer counts across requests and ranks. Measured rounds
have an independent plan so changing warmup cannot change their mean. When the requested
total is fractional, the nearest achievable integer total is used. The JSON records
target, planned and measured rates. A mismatch on any request fails the run.
Use `--no-accept-control` for natural acceptance or `--target-accept-rate 3.5` for
the earlier 3.5 workload.

## Environment and CPU preparation

Use the [installation guide](../../docs/get-started/installation.md) to configure
PyPTO, its pinned simpler runtime, PTOAS and CANN. Install the pypto-serving Python
dependencies, including `tokenizers` and `safetensors`, and make the system LZ4
library available. pypto-serving is required for weight packing, serving precompile,
dump and host-full Engram. Set `PYPTO_SRC` to the selected PyPTO checkout and
`PTOAS_ROOT` to the matching toolchain when using a source tree.

```bash
export MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1017
export EVAL_WORKDIR=/path/to/v41-dspark-eval-workdir
export PYPTO_SERVING=/path/to/pypto-serving
EVAL=scripts/v41_dspark_eval/eval.py

python "$EVAL" doctor --self-test
python "$EVAL" init-config -o eval_config.json
python "$EVAL" prepare --config eval_config.json --serving-precompile
```

The JSON file is optional. Explicit CLI options override matching settings.
Use `--serving-dir` to select a checkout explicitly. The default preparation builds
24 distinct performance programs (GB8 and GB16 share one program per EP) and one
accuracy program. Each EP needs its own routed weights. Check available storage first.
To run just two cases, give both `prepare` and `perf` the same
`--ep-mode 64 --batches 8,64` options. `--include-eplb-off` also prepares comparison cases.
Use `--skip-accuracy` or `--skip-perf` to omit a stage. The serving precompile runs
in a fresh interpreter so that packing cannot change the serving topology.

Old standalone artifacts lack the required source and toolchain identity.
Rerun `prepare` to rebuild them. Use a separate `--artifacts-root` to preserve
old builds. The suite validates the entry, compile options and build identity before reuse.
Legacy weight manifests identify the checkpoint by path only. Use `prepare --force`
to repack after replacing a checkpoint in place. Missing or invalid EPLB mappings
are rejected at load time. Run `prepare` to restore missing tables or repack with
`--force` if an existing table is invalid.

## Dump and replay a serving snapshot

Run device commands with the eight physical IDs assigned by the host allocator.
The following examples use `TASK_DEVICE` from that allocation. Keep preparation
and report generation outside the allocation on shared hosts.

```bash
SNAP="$EVAL_WORKDIR/snapshots/real_128k_r1"
python "$EVAL" dump -d "$TASK_DEVICE" --config eval_config.json --output-dir "$SNAP"
python "$EVAL" accuracy -d "$TASK_DEVICE" --snapshot-dir "$SNAP"
python "$EVAL" perf -d "$TASK_DEVICE" --snapshot-dir "$SNAP" --resume
```

The generated config enables chunked prefill with a 140-second checkpoint threshold.
After a pause, repeat the same command. Leave time to write the checkpoint before the
job deadline. The checkpoint records the prompts, model, serving build and dump settings.
Restart old in-progress checkpoints without this information in a new directory.
The final manifest is published only after the six KV pools, host metadata, device state
and matching nonempty reference trace are saved.

Accuracy compares the active outputs and recorded step-0 hidden tensors. New snapshots
also check the live slots in `state_tokens`, `state_meta` and four MTP buffers after each step.
Confidence values allow absolute error up to `--conf-atol` (default 1e-4).
Reports count passing steps and bit-exact steps separately. Complete legacy traces remain
readable and are explicitly labelled as lacking post-decode state checks.

For a time-limited job, warm the relevant files on CPU with
`prepare --skip-prepack --skip-compile --warm-cache --snapshot-dir "$SNAP"` and
the same EP options. Split the batch list across jobs with the same output directory
and `--resume`. A result is reused only when the resolved run configuration,
compiled artifact, suite sources, weights and snapshot identities match.

## Optional real model output

New serving dumps can capture a short prompt preview for rank 0, request 0.
To ask a question at the end of a real prompt, pass `--sample-question` to
`dump` or `run` with a fresh snapshot directory. Supplying the flag without
a value adds the built-in question. This changes the first request's token
content while preserving prompt length. Leave the option unset for standard
performance comparisons.

```bash
# CPU preparation for the complete host Engram table.
python "$EVAL" prepare --engram-mode host-full --skip-perf --serving-precompile

# Use allocated devices for these two stages.
DEMO="$EVAL_WORKDIR/snapshots/example_512"
python "$EVAL" dump -d "$TASK_DEVICE" --engram-mode host-full --sample-question \
  --prompt-tokens 512 --warmup-steps 0 --verify-steps 40 --output-dir "$DEMO"
python "$EVAL" accuracy -d "$TASK_DEVICE" --snapshot-dir "$DEMO"
```

The optional final section uses the checkpoint tokenizer and actual accepted
IDs from a passing native accuracy replay. Zero warmup includes the first
token from prefill, identified separately. With warmup, only the verified
continuation is shown. An EOS ends the excerpt. A short readability heuristic
omits obvious fragments and repetitions. This is a sample of generation,
not a semantic quality score. Performance runs with forced acceptance and
legacy snapshots without prompt metadata cannot supply samples.

Use `--no-show-sample` to suppress excerpts. Custom questions or prompt files
require explicit `--show-sample` at dump, replay and re-report time, or
`"show_sample": true` in the config. The opt-in allows the prompt and model
excerpt in saved traces, logs and reports. Keep these files private.

## Orchestration and reports

```bash
python "$EVAL" run -d "$TASK_DEVICE" --config eval_config.json --skip-prepare --resume
python "$EVAL" report \
  --accuracy "$EVAL_WORKDIR/results/accuracy_real_128k_r1" \
  --perf-dir "$EVAL_WORKDIR/results/perf_epall_eplb1_real"
```

Add `--dump-if-missing` to `run` to create an absent or incomplete snapshot.
A paused prefill stops the pipeline until the next invocation.
Use `--compare-perf-dir` and `--compare-label` for a second sweep. Comparisons
match both EP and global batch. Keep different workloads in separate directories.

The full sweep writes `epN/gbB.json` per case. A single EP uses `gbB.json` directly.
`report` reads the per-case files, including completed parts of split sweeps.
Timestamped Markdown and JSON include accuracy scope, measured configuration,
timing source and telemetry. Performance reports also include CSV.
Rank medians follow the order of the allocated device list. Use the fastest rank's
median AICore wall for kernel tuning. Slowest-rank and per-round collective medians
are separate metrics. A host-clock fallback is labelled and retains its reason in JSON.
