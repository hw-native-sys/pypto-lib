# DeepSeek V4.1 Flash DSpark evaluation on Ascend A5

This experimental suite is for standalone evaluation and is excluded from mainline merge.
Run `python scripts/v41_dspark_eval/eval.py` from the pypto-lib repository root.
The suite uses eight physical A5 devices and four verification rows per request (three draft tokens).

The [shared natural prompt bank](../v41_dataset/README.md) is the default
for capture, accuracy, performance and orchestration. Normal runs need no
input flag. To read a verified private copy of the same release, set
`dump.dataset_dir` or pass `--dataset-dir "$DATASET"`. Use a fresh
workspace when migrating. Clear any old question file or snapshot paths.
Legacy KV cannot be used as natural input.

## Daily throughput groups

The [daily runner](../v41_daily/README.md) measures three separate groups
under one component lock. Accuracy uses native EP8 with every expert,
real routing, natural acceptance and LM-head TP8. Performance uses two
independent six-batch replays of the same 128K state. Host intervals come
from the unpaced run and Device wall from the automatic gap run.

On a prepared system with eight assigned devices, run the following
commands with the same configuration and weight directory. Set
`ANSWER_SNAPSHOT` to the reviewed `answers_128k_r1` directory and
`PERF_SNAPSHOT` to the warmed `full_128k_r1` directory.

```bash
python "$EVAL" accuracy --config eval_config.json --snapshot-dir "$ANSWER_SNAPSHOT" --accuracy-mode token --max-steps 40 --host-trace --show-sample --output-dir "$OUT/accuracy" -d "$TASK_DEVICE"
python "$EVAL" perf --config eval_config.json --snapshot-dir "$PERF_SNAPSHOT" --enable-chip-swimlane 0 --device-gap off --output-dir "$OUT/host" -d "$TASK_DEVICE"
python "$EVAL" perf --config eval_config.json --snapshot-dir "$PERF_SNAPSHOT" --enable-chip-swimlane 0 --device-gap auto --output-dir "$OUT/device" -d "$TASK_DEVICE"
```

A token regression can compare an audited consumer with the immutable
reference on the public release. The check verifies the checkpoint,
snapshot, prompt bank and all input fingerprints. Private captures and
strict numerical checks still require identical model sources. The raw
token result includes each request's live accepted IDs, up to 64 or EOS.
The Host capture does not enable device profiling.

## Host feedback during performance replay

By default with the latest components, `perf` uses `replay_mode=ordered_two_inflight`.
It submits step zero alone and checks its result. In steady state it
submits step N+1 before waiting for N. It validates N before reusing
that Host slot for N+2. Each step executes its own HOST entry. The last
step drains before the driver checks the final KV positions. A failed
submission, result or check drains outstanding work and invalidates
the measurement. Fixed mode stays synchronous. The native EP8 accuracy
path uses the same ordering on the last-prompt capture as described below.

Only the forced counts and Host outputs alternate between the two slots.
Each submission reuses the program's communication windows, read-only
Engram and weights. Each chip advances its own resident KV history in
submission order. Ranks may progress at different speeds. The model must
finish all remote uses before overwriting a shared communication buffer
and distinguish successive notifications. If a model requires all ranks
to finish a step before starting the next one, wait for the result before
submitting the next step.
Verify actual enqueue overlap with both stream records in the Host trace.

Preparation declares the per-rank resident tensors as `pl.Array` parameters.
For controlled performance replay, all ranks have the same MoE and attention
row counts. The HOST entry reads those counts once and submits one native
`pld.spmd` Group. Accuracy replay retains per-rank counts. Regenerate the
compiled artifacts after switching to this interface.

In ordered replay, `host_result_monotonic_ns` records the Host clock at
each successful result return, including warmup. `host_timing=result_interval`
measures the time between those returns, starting at the first submission
for step zero. Fixed mode measures `run_duration`. Device wall time and
the same-card gap use the existing hardware counters.

Models with a single Engram window receive 264-byte rows. The uploader
combines the 256 payload bytes and eight scale bytes for each checkpoint
row before dispatch. Models with two windows keep their separate uploads.
The projection and expert weight packs are unaffected by this input layout.

## Optional gaps between Decode steps

Use `--device-gap` on `perf` or `run` to investigate Device wall time on
A5 boards that reduce their AI Core frequency under sustained load. The
option affects throughput performance replay only. It does not set hardware
clocks, change the acceptance plan, or change accuracy replay.

```bash
python scripts/v41_dspark_eval/eval.py perf --config eval_config.json --snapshot-dir "$PERF_SNAPSHOT" --enable-chip-swimlane 0 --device-gap auto
```

The flag alone selects `auto`. It uses per-card batch size to choose how
many steps to submit before draining the pipeline and how long to wait
before submitting again. The first step runs alone. The same cadence
continues through warmup and measurement. The wait starts when the last
result of a burst returns. Time spent checking that result counts toward
the budget. A burst of one prevents early submission even with a zero
pause budget.

The automatic preset is calibrated for the A5 eight-card 128K throughput
sweep with balanced EPLB, equivalent EP64, three warmups and ten timed
steps. It uses a static schedule and leaves hardware clock management to
the driver. It does not guarantee constant clocks under different power,
cooling, model or load conditions.

| Requests per card | Submission pattern after step zero | Pause budget |
|---|---|---:|
| 1–32 | Keep the default submission pattern | None |
| 33–64 | Drain every three steps | 6 ms |
| 65–128 | Wait for each result | 7 ms |
| Above 128 | Wait for each result | 23 ms |

The latest runtime can still overlap submissions within a burst. Fixed
mode keeps its synchronous calls. There is no wait after the final step.

To tune for different hardware, use a positive millisecond value such as
`--device-gap 12.5` to wait after every result. `--device-gap off` or
`--device-gap 0` restores normal submission. The equivalent configuration
field is `perf.device_gap` and defaults to `"off"`. Command-line values
take precedence. Reuse the same compiled artifacts and input snapshots.

Device wall and the rates derived from it exclude gaps. Use
`host_step_mean_ms` for the mean result interval including gaps. An
improvement in Device wall can come at the expense of continuous throughput.
The configured pause is a Host budget. The measured device gap can be
longer due to submission overhead. Check actual clocks on every card
before drawing conclusions about constant-frequency performance.

Use separate output directories for different gap policies. The default
output paths are separated automatically. The raw results, CSV and report
record the policy and resolved schedule when enabled. Unpaced daily reports
and input comparisons reject paced measurements.

## Quick start and terminal logs

The operator display and Markdown report default to Chinese. Use `--lang en`
for English or set `"lang": "en"` in the JSON config. CSV and JSON field names
stay the same. The default `--verbose` mode scrolls through setup, compilation,
weight transfers, cache checks, verification, timing and report writing.
Use `--compact` or `"verbosity": "compact"` to retain in-place terminal progress
and reduce detail. Run the following commands from the repository root.

```bash
EVAL=scripts/v41_dspark_eval/eval.py
export V41_EVAL_SOURCES="$PWD/build_output/v41-sources"
python "$EVAL" init-config -o eval_config.json
python "$EVAL" sync --config eval_config.json
PYPTO_SRC=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["pypto"]["path"])' "$V41_EVAL_SOURCES/resolved.json")
bash scripts/v41_dspark_eval/build-toolchain.sh "$PYPTO_SRC"
source "$PYPTO_SRC/runtime/.venv/bin/activate"
python "$EVAL" doctor --config eval_config.json --self-test
python "$EVAL" doctor --config eval_config.json --lang en --compact
```

Every public command records a timestamped UTF-8 transcript, including worker
output, pauses and failures. The path is printed at startup and on exit.
The default directory is `<explicit-output-dir>/logs` when `--output-dir` is
given, otherwise `<workdir>/logs`. Set `--log-dir` or `paths.log_dir` to collect
runs together. `--log-file` selects one new file and refuses to overwrite an
existing file. Transcripts use plain lines without ANSI control sequences.

Intermediate transfers report completed bytes at most once per second per
stage. Standalone compilation reports elapsed time and observed outputs
every two seconds. Fast decode loops keep their first and final steps and
sample intermediate steps in long runs. Failed checks remain visible.
After three quiet seconds, the launcher reports the elapsed wait for the
current stage. Updates slow to every six seconds after 30 seconds of silence.
On Linux they may include changes in process CPU time and disk reads.
These host counters describe observed activity and do not measure device
progress or predict completion. Compact mode uses a 15-second heartbeat.
Native logging defaults to warnings and errors. Set
`PYPTO_RUNTIME_LOG=timing` to display native timing diagnostics.
`--no-report` still saves the transcript.
Each report lists the transcript in its artifact index and JSON
`files.terminal_log`. A rebuilt report keeps the original measurement
environments and their log references separate from its own.

## Component modes

Both evaluation suites default to `latest`. Each `sync` reads the main
branch of **hw-native-sys/pypto-lib, pypto and simpler** once each. The
driver stays at the reviewed PR revision. Simpler follows its own main
branch even when the PyPTO runtime submodule points elsewhere. The
selected Simpler supplies `pto_isa.pin` and PyPTO supplies PTOAS via
`toolchain/versions.env`. Serving keeps its fixed revision.

A successful source check atomically publishes `latest.json` in
`V41_EVAL_SOURCES` (default `<workdir>/sources`). Share this directory and
run **one sync** for the throughput and lowlat suites in the same sweep.
Keep separate work directories for the compiled programs. Preparation,
measurement and workers consume the resolved commits offline. Run sync
again for a new sweep. A failed sync is an error. Do not continue using
an earlier lock for a tracking run. If the checkout or toolchain changes,
repeat the build and preparation before requesting devices. The CPU build
helper expects an A5 development environment, Python 3.11, PyTorch,
NumPy, CMake, Ninja and the selected PTOAS installation. Set
`PTOAS_ROOT` for a nonstandard installation.

To replay the frozen baseline, run `export V41_EVAL_VERSION_MODE=fixed`
before sync and the remaining commands. To resume tracking, set it to
`latest` and sync again. Selection precedence is `--version-mode`, the
environment variable, then the JSON `version_mode` field. The `pins`
section in a new config stores the fixed baseline. Legacy configs with
explicit pins and no mode keep their fixed behavior. Select fixed mode
for individual SHA overrides. Neither mode edits your working tree.

Tracking compiles the standalone draft hidden output at the exact batch
capacity allocated by the driver. This avoids an unresolvable dynamic
reshape in PyPTO's output signature check. The generated entry is saved
with the program and hashed for cache validation. Input lengths remain
dynamic and compiler validation stays enabled. When the A5 runtime
requires a calendar key on each explicit graph, the driver supplies the
per-rank capacity on generated three-argument graph submissions. Simpler
already separates graph functions and configurations. An explicit key
emitted by PyPTO takes precedence.

## Fixed baseline

The earlier 128K measurements used reduced Engram tables and are historical only. The driver can live on a different
PR commit as long as the selected model and golden trees match the lib pin.
The report records both the checkout revision and the requested source pin.
The fixed model pin is the mainline commit that restored explicit
DSpark decode graphs in [#2278](https://github.com/hw-native-sys/pypto-lib/pull/2278).
It includes the sliding-window cache publication fix, native support for
128 and 256 requests per card, and fused A5 decode attention and EPLB routing.
Run `sync` once to fetch the model revision in its own directory when it differs
from the suite checkout. Use a new snapshot directory and repeat prefill after
updating the model. A saved prompt and KV from an earlier model can replay
consistently even if the original KV was wrong.

| Component | Fixed revision | CLI override |
|---|---|---|
| pypto-lib model and golden | `4c1cebccacf7f08a7afcdc7ae221a0492370439a` | `--pypto-lib-commit` |
| PyPTO | `6cf29c34128ea5af279380c4303e745a6012d746` | `--pypto-commit` |
| simpler | `376e79aea27eeddfdc229483d07ec1e67e56cc7a` | `--simpler-commit` |
| pypto-serving | `e4173a7bc00de475894555ca1ca7e08a06e91ce3` | `--serving-commit` |
| PTO ISA | `b226bae3f4908b808f460882563df14c4d11b01f` | `--pto-isa-commit` |
| PTOAS binary | `0.80` | `--ptoas-version` |

The fixed A5 evaluation used CANN 9.3.0. The model uses the three-argument form of
`pl.reg.mask_or`, which requires the newer compiler.

Use a fresh work directory for the mainline pin. Run `sync` and `prepare`
to build its programs, then capture matching KV with `dump` or
`run --dump-if-missing`. The [shared A5 cache](#shared-a5-cache) still
provides packed weights for this revision.

Edit `pins.pypto_lib`, `pins.pypto`, `pins.simpler`, `pins.pypto_serving`,
`pins.pto_isa` and `pins.ptoas` in the generated config or pass CLI overrides.
Use full 40-digit Git SHAs. Branches, tags and abbreviated revisions are
rejected. Keep the ISA pin aligned with the selected simpler revision.
The fixed PyPTO commit records `0a640a44` for its runtime submodule.
This suite explicitly selects `376e79ae` for simpler. Build the selected
runtime under the selected PyPTO tree and use the same pair for all steps.
For this pair, the suite passes the ring capacities to the worker at
startup. Simpler selects the AICPU thread count automatically.
A recursive submodule update would restore PyPTO's recorded runtime.
Initialize the other submodules separately, preserving the runtime checkout.
The native extension must match the selected runtime even when PyPTO emits
a warning about the submodule revision. For a different pair use a separate
work directory and rebuild the programs.

PyPTO `6cf29c34` retains full ELF images in prebuilt programs and restores
text alignment when loading them. The older PyPTO `0fe61b9c` caches code
bytes without the ELF section alignment required by simpler `376e79ae`
and `6fd84a3e`. For those two older pairs the CLI checks that the ELF
readers extract identical code, retains the original alignment per function
in the prebuilt manifest and verifies it against the code digest on load.
For `sample_topk.cpp`, `lightning_indexer.cpp` and its prefill entry
`prefill_lightning_indexer.cpp`, the A5 compiler emits a trap on an
assertion failure and the linker drops unused sections. This keeps
the checks without emitting debug messages
in a separate read-only data section that the text-only loader cannot load.
The checkout and the model math are unchanged. This applies to serving and
standalone A5 programs. Rerun `prepare` after changing pins. Old stripped
kernel binaries lack this metadata.

```bash
# Resolve sources with a single configuration shared by all commands.
python "$EVAL" sync --config eval_config.json
python "$EVAL" doctor --config eval_config.json
# A CLI override applies to this invocation only.
python "$EVAL" doctor --config eval_config.json --version-mode fixed --lib-commit "$LIB_SHA"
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

The standard workload uses eight physical A5 devices, real weights, 131,072
prefilled tokens per request and DSpark K=3 (four verification rows).
Accuracy and equivalent EP64 share the standard 128K serving snapshot.
The default performance sweep runs equivalent EP64 only. Native EP8
performance is opt-in and uses a dedicated capture with eight distinct
source requests per card. Direct chat uses a separate short snapshot.

| Stage | EP on eight cards | Routing | EPLB | Sources/card | Acceptance | LM-head TP |
|---|---|---|---|---:|---|---:|
| Accuracy and direct chat | Native EP8 | Real | Off | 1 | Natural | 8 |
| Performance (opt-in) | Native EP8 | Real | On | 8 | 3.5 per request per step | 1 |
| Performance (default) | Equivalent EP64 | Forced balanced | On (static) | 1 | 3.5 per request per step | 1 |

The default `perf.ep_mode` is `[64]`. For `prepare`, `perf` and `run`, use
`--ep-mode 8` for native performance only or `--ep-mode 8,64` for both.
`--ep-mode all` also includes equivalent EP16 and EP32, which default to
real routing and EPLB on. These choices leave accuracy and chat on EP8.
An older config with `[8, 64]` still explicitly selects both. Pass
`--ep-mode 64` to override it without editing the file.

Regenerate older configs with `init-config` or set these fields under
`perf`. Explicit scalar settings in old configs still apply to all EP
modes. CLI flags `--routing-mode real|balanced` and `--eplb` or
`--no-eplb` override the selected performance cases only.

```json
{
  "ep_mode": [64],
  "routing_mode": {"8": "real", "64": "balanced"},
  "eplb": {"8": true, "64": true}
}
```

To use the default layout with a config that explicitly disables EPLB for
EP64, pass `--ep-mode 64 --eplb --routing-mode balanced` to both `prepare`
and `perf` (or `run`). Rebuild the performance programs and use a fresh
performance output directory. The accuracy snapshot can be reused.

Forced balancing retains the Gate scores and weights and replaces the
dispatch IDs to spread routes across the eight ranks. Individual experts
can still receive different counts. This changes the numerical path and
the eligible fused gate kernels. Use this measurement to study balanced
dispatch, never to validate generated text or estimate an isolated EPLB cost.

Performance requests six **per-card** batch sizes for each topology. Both `--batches` and
`perf.per_rank_batches` count requests on one physical card. The suite
multiplies by eight exactly once to obtain the global batch. Each step
runs the entire batch with a single native DSpark call on each rank.

| Requests per card (B) | Global requests (GB) | Verification rows per card | MTP pool rows per card |
|---:|---:|---:|---:|
| 8 | 64 | 32 | 195 |
| 16 | 128 | 64 | 195 |
| 32 | 256 | 128 | 195 |
| 64 | 512 | 256 | 195 |
| 128 | 1024 | 512 | 387 |
| 256 | 2048 | 1024 | 771 |

Before allocating device memory, the suite sums the concrete weight, Engram,
KV, RoPE, state and scratch tensors and the runtime heap reservation per card.
Set `hardware.hbm_gib_per_card` or `--hbm-gib-per-card` to match your hardware
(default 96 GiB). The estimate is a lower bound. Communication and runtime overhead
can require additional space. Cases above budget are recorded as
`skipped_hbm` without timing or throughput. Other failures propagate.
With full device Engram, 128K context and TP1, native EP8 at B256 needs
over 99 GiB of resident tensors alone. The same batch remains eligible on
equivalent EP64. The suite keeps the original batch and KV placement.

Each case uses three warmup rounds and ten measured rounds by default.
The suite verifies the active width and accepted counts for every request
on each step. After timing it checks the final decode position of each slot.
A complete trace must confirm exactly one dispatch per rank per measured
round. Incomplete or duplicated dispatches invalidate a run and cannot
be reused with `--resume`. Keep `enable_chip_swimlane=0` for these measurements.
Two-pass capture would advance the same KV twice.
The routed weight setting requests the packed view when supported.
Each row reports the target and draft panel sizes selected at compilation.
Regenerate earlier configurations with `init-config` or replace
`perf.global_batches` with `perf.per_rank_batches` and the intended per-card values.
Use a fresh result directory. Older reports keep their original per-card and
global counts. Filenames continue to use the global count, for example
`gb1024.json` for 128 requests per card.

For accuracy, native EP8 places 48 target and 16 draft experts on each rank.
For performance, native EP8 uses all 384 target and 128 draft experts.
With EPLB enabled, native EP8 performance adds one replica slot per bank
per card (49 target and 17 draft slots).

Equivalent EP64 keeps 48 target and 16 draft logical experts across eight
physical cards. The default matches the DeepInfer Ascend 950 decode trace:
each card holds **7 target and 3 draft slots**, including one replica in
each bank (56 and 24 physical slots in total). EPLB supplies fixed replica
tables. Balanced routing distributes requests across the physical slots
without periodically moving experts. Use `--no-eplb` for the previous
6/2 layout. Both profiles communicate only within the eight physical
cards and report throughput per physical card.

### Full checkpoint Engram

`engram_vocab_size=16000000` is the starting size **per hash column**.
Each Engram layer has 24 columns (2-, 3- and 4-grams, eight heads each).
In checkpoint order the 48 columns use consecutive distinct primes
starting at 16,000,057. Offsets are exclusive prefix sums that restart
at each layer. Layer 1 has 384,006,168 rows and layer 14 has 384,016,682.

Both supported placements use the same token map, multipliers, primes
and offsets. Only the physical location of each row changes.

| Mode | Placement on physical EP8 | Space per card for the two tables |
|---|---|---:|
| `device-full` (default) | One device copy across eight ranks | 23.60 GiB of HBM |
| `host-full` | Host communication windows across eight ranks | 23.60 GiB of host memory |

Each layer reserves 48,002,086 rows per rank. Lookup uses the original
global ID divided by that shard size to select a rank and its remainder
to index within that rank. Only the unused tail of the final shard is
padded. Account separately for the model weights, KV pools, scratch and
communication allocations. Use `host-full` if the device has insufficient HBM.
`--zero-engram` is a synthetic device performance fixture only.

**Migration**. The obsolete `deepinfer` mode used 16 million rows per
layer and changed the hash function. Replace it in all config sections
or generate a fresh config, select a new snapshot directory and rerun
`prepare`, including `--serving-precompile`, then `dump`. Old KV contains
activations from a different model and cannot be converted by replacing
hash metadata. Keep archived results separate from full-table outputs.
The `report` command labels these older measurements `ARCHIVED` with
`engram_scope=reduced-16m`. Fields inside an archived result retain the
original replay verdicts. Do not use those measurements as a full-model
accuracy or performance baseline.

### Acceptance schedule

At each performance step, half the active requests commit three tokens and half
commit four. The groups swap on the next step. Warmup and measurement start
independent schedules. Each request commits exactly 35 tokens over ten measured
rounds. The suite checks each request against its plan and derives throughput and
TPOT from the measured counts.

For existing configurations set `perf.accept_control` to `true` and
`perf.target_accept_rate` to `3.5`, or regenerate the config with `init-config`.
The equivalent flags are `--accept-control --target-accept-rate 3.5`.
Performance runs reject conflicting settings before device setup.
Resume requires matching target, planned and measured counts. Replaying
historical reports preserves their recorded rates. Serving and accuracy
verification continue to use natural acceptance.

## Environment and CPU preparation

Use the [installation guide](../../docs/get-started/installation.md) to configure
PyPTO, the suite-selected simpler runtime, PTOAS and CANN. Install the pypto-serving Python
dependencies, including `tokenizers` and `safetensors`, and make the system LZ4
library available. pypto-serving is required for weight packing, serving precompile,
dump and host-full Engram. Set `PYPTO_SRC` to the selected PyPTO checkout and
`PTOAS_ROOT` to the matching toolchain when using a source tree.

```bash
export MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1017
export EVAL_WORKDIR=/path/to/v41-dspark-eval-workdir
export PYPTO_SERVING=/path/to/pypto-serving
EVAL=scripts/v41_dspark_eval/eval.py

python "$EVAL" init-config -o eval_config.json
python "$EVAL" sync --config eval_config.json
python "$EVAL" doctor --config eval_config.json --self-test
python "$EVAL" prepare --config eval_config.json --serving-precompile
```

The JSON file is optional. Explicit CLI options override matching settings.
Use `--serving-dir` to select a checkout explicitly. The default preparation builds
six equivalent EP64 performance programs and one EP8 accuracy program.
Both EP8 modes share the same immutable primary weight files. During EP8
EPLB upload, the loader reads each layer's replica weights and scales from
the rank holding the logical expert selected by the placement table.
The resident weights and routing tables include all replicas. Equivalent
EP64 has its own smaller packed profile.
To run just two cases, give both `prepare` and `perf` the same
`--ep-mode 64 --batches 8,64` options. `--include-eplb-off` also prepares comparison cases.
Use `--skip-accuracy` or `--skip-perf` to omit a stage. The serving precompile runs
in a fresh interpreter so that packing cannot change the serving topology.

Old standalone artifacts lack the required source and toolchain identity.
Rerun `prepare` to rebuild them. Use a separate `--artifacts-root` to preserve
old builds. The suite validates the entry, compile options and build identity before reuse.

### Shared A5 cache

On hosts with `/data/disk2/models/pypto-lib/v41_dspark_eval`, the suite
looks for read-only assets there automatically. Keep the default model path
`/data/disk2/models/DeepSeek-V4.1-Flash-1017`. Use your own work directory,
source checkouts and environment. No access to the publisher's home directory
is needed. After the usual setup, check the inputs and prepare on CPU.

```bash
python "$EVAL" doctor --config eval_config.json
python "$EVAL" prepare --config eval_config.json --skip-accuracy --ep-mode 64 --serving-precompile
# Run inside an eight-device allocation.
python "$EVAL" run --config eval_config.json --skip-prepare --skip-accuracy --ep-mode 64 --dump-if-missing
```

To reproduce the earlier comparison with the shared KV and prebuilt
programs, use separate work directories and `version_mode=fixed`. Before `sync`, set `pins.pypto`
to `0fe61b9c6c0487761a68ef2076e8a5ed836c5b64` in both configs and keep
the fixed simpler pin. Set `pins.pypto_lib` to
`c13c8208020db68176ab7450be3e689adb61833b` without explicit graphs or
`5d3e0eeb8d6f8efd57ad4b36412ab07449eb236b` with explicit graphs.

- `weights/<checkpoint>/current` holds the backbone and routed weights.
  A full hit maps the files directly. For a partial hit, `prepare` links
  verified payloads into a private generation and builds only missing
  profiles. The site installation includes native EP8, equivalent EP32
  with EPLB, and equivalent EP64 with EPLB on and off.
- `dataset_snapshots/<dataset_id>/<checkpoint>/full_128k_r1` holds the
  reviewed natural 128K serving snapshot for all eight ranks. Its
  [release lock](snapshot_lock.json) binds prompt IDs, producer versions,
  manifest and 51 payload checksums. Equivalent-EP performance supports
  the reviewed consumer sources in `public_cache.json`. Tracking also
  accepts new commits with identical audited model and kernel sources.
  Accuracy requires identical model sources. Use a private natural capture
  if the serving producer and the evaluated model differ. Native EP8
  performance uses a separate eight-request-per-rank capture.
- `artifacts/<model revision>` holds fully prebuilt A5 programs for the
  six equivalent EP64 batches on `c13c8208` and `5d3e0eeb`. For a missing
  local case, `prepare` and `perf` check the archive SHA-256 against
  `public_cache.json`, the source hashes, pinned versions and toolchain
  before installing in `<workdir>/artifacts`. The local manifest records
  the producer and the verified local environment. Explicit artifact roots
  bypass automatic imports.

The suite never publishes private captures, logs or results. Missing or
incompatible assets can be built locally with `prepare` or captured with
`dump`. Use `prepare --force` for a private rebuild. Keep explicit cache
paths unset to use automatic discovery. CPU page residency is transient.
For a cold host, add `--warm-cache` to the offline preparation before
requesting devices.

### Private packed weights

By default, `prepare` and `run` share locally built weights across work directories
under `$XDG_CACHE_HOME/pypto-lib/v41_dspark_eval/weights` (usually
`~/.cache/pypto-lib/v41_dspark_eval/weights`). Select a volume with enough
space for about 330 GiB for the default profiles and temporary space for the
profiles being rebuilt. Use a filesystem supporting hard links, atomic rename
and advisory directory locks. To use a different location for all phases,
set `--weight-cache-dir`, `paths.weight_cache_dir` in JSON or
`V41_EVAL_WEIGHT_CACHE`, in that order of precedence.

```bash
export V41_EVAL_WEIGHT_CACHE=/large-volume/my-weights
python "$EVAL" prepare --config eval_config.json --skip-compile
python "$EVAL" doctor --config eval_config.json
```

Each checkpoint gets a directory keyed by its resolved path, configuration,
tokenizer, index, and shard names, sizes and modification times. The shared
backbone and each routed profile have separate compatibility checks. They
cover the packing functions, relevant model layout sources, serving revision,
layer counts, expert placement and file metadata. The suite checks tensor
headers, offsets, lengths, file identities and EPLB tables on reuse. These
checks avoid a full scan of the payload. Use `prepare --force` if you suspect
silent storage corruption.

After changing a pin, run `prepare` again. PyPTO and simpler changes alone
allow weight reuse. A lib change affecting only the Engram packer rebuilds
the backbone and keeps compatible experts. The generating pins stay in each
profile manifest. Compiled programs, native extensions, snapshots and saved
results retain their own compatibility checks.

One writer per checkpoint builds a private generation and hard-links unchanged
weight files. A missing or damaged expert shard is repaired individually.
EPLB tables can be restored without repacking experts. A successful validation
switches `current` atomically. Existing readers keep their generation until
they finish. The next preparation reclaims unused generations, including
interrupted builds.

`--prepacked-dir` selects a standalone directory outside this mechanism.
For existing installations, readers also fall back to `<workdir>/prepacked`
if no managed or site cache is available. Legacy manifests require a
checkpoint fingerprint and matching original packer pins. Run `prepare`
without `--prepacked-dir` to populate the shared cache. Use `--skip-prepack`
to skip weight updates.

## Dump and replay a serving snapshot

Run device commands with the eight physical IDs assigned by the host allocator.
The following examples use `TASK_DEVICE` from that allocation. Keep preparation
and report generation outside the allocation on shared hosts.

The default input matches the immutable 128K token IDs of the eight book
excerpts. Each rank starts with its assigned question and a private KV
history. `perf` uses the approved site capture when the standard private
location is absent. A configured or explicit private snapshot must match
the dataset, model sources, checkpoint and geometry. A mismatch stops
the run. Never truncate 128K KV to create a 16K input.

For equivalent EP64 performance with approved site inputs, run

```bash
python "$EVAL" perf -d "$TASK_DEVICE" --config eval_config.json \
  --output-dir "$EVAL_WORKDIR/results/perf" --resume
```

For a private capture and same-source accuracy check, run

```bash
SNAP="$EVAL_WORKDIR/snapshots/full_128k_r1"
python "$EVAL" dump -d "$TASK_DEVICE" --config eval_config.json --output-dir "$SNAP" --verify-steps 40
python "$EVAL" accuracy -d "$TASK_DEVICE" --config eval_config.json --snapshot-dir "$SNAP" --max-steps 40
```

Explicit long-context questions use the released book excerpts as
background. Supply one UTF-8 question per nonempty line with
`--prompts-file` or `dump.prompts_file`. A short file cycles the questions
across requests. Use the same custom flags for capture and replay. A
question file, `--sample-question` and an explicit `--dataset-dir` are
mutually exclusive. Use a separate private directory for custom captures.

The serving worker prefills and runs two natural decode steps by default. It
saves KV, DSpark state and a continuation trace, then exits. The default
`device-full` accuracy replay uses the standalone pypto-lib decode entry
and compares each step against that trace. It does not invoke serving for
inference.

### Optional native EP8 performance

The default workflow above needs only the shared 128K snapshot.
To add native EP8, select it explicitly during preparation and measurement.
Run the first command offline and the device commands inside an allocation.

```bash
python "$EVAL" prepare --config eval_config.json --ep-mode 8,64 --serving-precompile
python "$EVAL" dump -d "$TASK_DEVICE" --config eval_config.json --ep8-perf
python "$EVAL" perf -d "$TASK_DEVICE" --config eval_config.json --ep-mode 8,64 \
  --output-dir "$EVAL_WORKDIR/results/perf" --resume
```

`dump --ep8-perf` assigns all eight books to each rank. The source index
is `(rank + local_slot) % 8`, so slot zero always matches the equivalent-EP
prompt for this rank. These 64 requests have independent 131,072-token
contexts, KV pages, slots, token histories and draft state. The default capture processes 4,096
tokens per card per chunk (512 per request) and saves one reference step.
This performance capture is separate from the accuracy reference.
Use `--ep8-prompts-file` or `perf.ep8_prompts_file` to supply 64 distinct
nonempty UTF-8 lines. Use the same file for capture and replay. The
suite checks its digest, source count and snapshot metadata before use.
A one-request snapshot cannot be substituted for the native EP8 capture.

`--ep8-snapshot-dir` or `paths.ep8_snapshot_dir` selects the native EP8
performance snapshot, defaulting to `<workdir>/snapshots/full_128k_r8`.
`--snapshot-dir` or `paths.snapshot_dir` selects the accuracy and equivalent
EP snapshot. The short question-only capture stays separate. On shared
hosts repeat each resumable dump until completion in separate allocations.

Expansion cycles through each rank's sources on private KV pages.
At B8, EP8 uses each source once. B16 through B256 use each source 2,
4, 8, 16 or 32 times. The equivalent EP64 benchmark keeps the existing
one-source-per-card input. These controls reduce repetition on EP8
but do not guarantee uniform expert utilization.

The suite checks the requested prompt length, request file digest when supplied,
active slots and decode positions before reuse. Performance requires a 128K
snapshot. An explicit short prompt is supported for a separate accuracy check.

The generated config enables chunked prefill with a 140-second checkpoint threshold.
After a pause, repeat the same command. Leave time to write the checkpoint before the
job deadline. The checkpoint records the prompts, model, serving build and dump settings.
Restart old in-progress checkpoints without this information in a new directory.
The final manifest is published only after the six KV pools, host metadata, device state
and matching nonempty reference trace are saved.

### Daily EP8 generated answers

The accuracy capture has its own directory and [content lock](answer_snapshot.json).
It preserves the ordered 131,072 input IDs of all eight requests. The Serving
producer fills the KV for the first 131,071 tokens of each input. The decoder
receives the final prompt token with no draft proposals and no warmup.
The live full-expert EP8 run emits the answer digit and EOS for each request.
The driver verifies the answer key and EOS in the reference, then compares
the live IDs up to and including EOS. It captures all 40 reference steps for
diagnostics. Only the accepted output through EOS counts towards the verdict.

The performance snapshot has two warmup steps. These one-digit responses
can already have finished by that point. Using that state for question
accuracy would measure continuation beyond EOS.

### Ordered EP8 accuracy replay

In tracking mode, the array-based native EP8 entry copies the six
post-step state fields for each live request to separate output rows
before the next step can mutate the resident state. The snapshot runs
on one AIV to keep adjacent scalar stores on the same writer. The
extra outputs belong only to the natural EP8 program. Run `prepare`
again after upgrading the driver to rebuild its execution artifact.

For the reviewed last-prompt capture the runner checks all fourteen
Host inputs against every step before reuse, including both positive,
rank-uniform token counts. These counts describe verification work.
The model still makes its own per-request acceptance decisions.
The first submission initializes the communication domain and keeps
its hidden outputs in dedicated device buffers. Subsequent submissions
alternate two complete Host feedback slots. Each completed slot is
copied before reuse. Once the queue is empty, the driver checks the
last snapshot against the resident tensors, reads the initial hidden
states, and runs the usual per-step numerical and token comparisons.
This retains the original forty steps, starting at the last prompt token.

The raw timing field for pipelined steps is `host_result_interval_ms`.
The first interval starts before submission. Later intervals start at
the preceding result. The report shows their median excluding the first
interval. The linked timeline reports device gaps and observed early
submissions, excluding the first boundary from the overlap count.
Changing Host inputs, unequal counts, a single step, or an older entry
without state feedback use the synchronous path and `step_wall_ms`.

For compiler and runtime pairs that moved the outer Calendar key from
the Python launch configuration to the native HBG binder, the driver
checks the generated DSpark launch and moves the same selection to
the native entry before prebuilding. The generated signature and
artifact identity include the migration. Unsupported overrides are
rejected and the PGO mode is preserved.

### Rebuilding the EP8 reference

For a fresh offline capture, use the pinned Serving producer with the
dataset and an explicit private output directory. Preserve the default
chunk size of 2048 and use the same invocation for a paused capture.

```bash
python scripts/v41_dspark_eval/eval.py dump --config "$CFG" --output-dir "$CAPTURE" \
  --last-prompt-token --warmup-steps 0 --verify-steps 40 --resumable --lm-head-tp 8
```

An independent reviewer can reproduce the full record with
`dataset_kv.snapshot_record`. Cross-version replay verifies all shards,
the committed reference, tensor layouts, checkpoint and consumer identities.
Use the reviewed `answers_128k_r1` directory with `accuracy --snapshot-dir`,
`--accuracy-mode token --max-steps 40 --show-sample --host-trace`.
Keep the separate warmed snapshot for performance replay.

### Native EP8 accuracy criteria

For output-token acceptance, add `--accuracy-mode token` to the 40-step
`accuracy` command above or to `run --verify-steps 40`. Both sides concatenate
only `accepted_ids[:accepted_counts]` for each active request after capture.
The first 64 IDs must match in order for every request, independent of
padding and how many tokens each step accepts. Matching EOS at the same
position completes a shorter request and counts as one ID. Missing IDs
without EOS fail. Prefill and warmup tokens are excluded. The eight supplied
questions cover 512 positions when all requests reach 64.

The default `--accuracy-mode strict` retains the developer checks.
Only the selected criterion controls the accuracy verdict and exit status.
Invalid inputs and execution errors still stop the run. Both modes keep
numerical diagnostics in the raw `accuracy_result.json` for troubleshooting.
Strict sample text requires the developer checks to pass. Token mode can
show the live accepted IDs decoded for each request.

The draft diagnostic ranks the saved MTP candidates by log probability.
It averages unordered Top-10 set overlap over published positions with
matching accepted prefixes shorter than 64 and matching earlier proposals
before EOS. This describes the draft model only. Overlap below 90% raises
a warning without changing either verdict.

`report` inherits the measured mode. Use the raw result to switch modes
with `--accuracy-mode`. The terminal, Markdown and JSON reports summarize
request and token agreement and MTP draft overlap. Look for **Token
agreement** in English output. The combined JSON report stores coverage
and the first differing position (one-based) in `accuracy.token_check`.
The standalone `accuracy_report.json` stores the same data in `token_check`.

For measurements predating token summaries, use
`report --accuracy "$ACC" --accuracy-mode token --snapshot-dir "$SNAP" --model-dir "$MODEL_DIR"`.
This offline conversion requires the original checkpoint, matching snapshot
metadata and trace, and exact saved ID and count checks for every measured
step. A passing step total or a single decoded example cannot establish
token agreement. Derived results identify their source as
`verified_step_equalities`. Draft overlap also requires exact post-step
state and publication flags. Replaying the enriched accuracy record
requires neither the trace nor device access.

A matching hash identity binds each new prefill checkpoint, snapshot and
reference trace. Both accuracy and performance validate the four saved
hash tensors against the selected checkpoint before device setup.
Reusing KV requires the matching model source fingerprint. Recapture any
snapshots that predate this fingerprint, even if all four Engram tensors
match. The report command can still read saved accuracy and performance results.

For a time-limited job, warm the relevant files on CPU with
`prepare --skip-prepack --skip-compile --warm-cache --snapshot-dir "$SNAP"` and
the same EP options. This includes the original FP8 Engram weight and scale files
(about 189 GiB total) in addition to the packed projections, shared weights, routed
experts and KV pools. On shared read-only checkpoints, cache residency may be
unavailable. In that case the warmup reads the full file sequentially. Complete
this CPU step before requesting the devices.

Split the batch list across jobs with the same output directory
and `--resume`. A result is reused only when the resolved run configuration,
compiled artifact, suite sources, weights and snapshot identities match.

## Ask a question and stream the answer

Use a plain UTF-8 question with `--sample-question`. Add `--question-only`
to run a direct chat turn. The official chat template sets its actual length,
without a background passage. The same prompt is used across the eight ranks.
This mode uses a separate snapshot directory keyed by the question and starts
from the first token after prefill. Keep it separate from the 128K performance sweep.

For direct chat, each prefill chunk has capacity for 128 tokens per request.
Longer questions use consecutive chunks and keep their full token sequence.
This bounds the number of empty MoE slabs and the A5 scheduler notifications
they consume. The prefill capacity is part of the serving build identifier
and direct chat uses a separate cache. The decode ABI stays the same.

```bash
# CPU preparation after sync
python "$EVAL" prepare --config eval_config.json --skip-perf --serving-precompile --question-only

# Inside an eight-card allocation
python "$EVAL" run --config eval_config.json -d "$TASK_DEVICE" \
  --skip-prepare --skip-perf --dump-if-missing --question-only \
  --sample-question "Why do rainbows appear after rain? Answer in two sentences." \
  --show-sample --verify-steps 48
```

With the weights and standalone program already prepared, run
`dump --question-only --precompile-only` to build just the serving programs
for direct chat. Pass the same config to preparation and execution.

For a long-context test, omit `--question-only` during preparation and execution. Use a fresh snapshot directory
and set `dump.prompts_file` or `--prompts-file` to assign one question per source
request. Alternatively, `--sample-question` appends a question to request zero
while preserving the configured token count. The bare flag selects a built-in
question. Do not combine a question file with `--sample-question`.

With `--show-sample`, the terminal streams new text during accuracy replay
and saves it to the transcript. Each update follows a successful step check.
The final report shows the question, answer and number of verified tokens.
It identifies the initial token and any warmup tokens supplied by serving.
The stream uses accepted tokens from rank 0, request 0. Draft proposals and
controlled performance tokens never enter the answer. Decoding stops at the
first end-of-sequence marker. Excerpts are limited to 256 accepted tokens
and 600 displayed characters. A readability filter omits obvious fragments.
A verification failure stops the stream and excludes the example from the report.

Custom prompts are hidden by default. Enable `--show-sample` at capture,
accuracy replay and report generation, or set `"show_sample": true` in the config.
Only enable it for inputs suitable for the logs, snapshot and reports.
Use `--no-show-sample` to suppress all examples or `--compact` for the final
answer without incremental updates. Keep private inputs and outputs local.

## Orchestration and reports

```bash
python "$EVAL" run -d "$TASK_DEVICE" --config eval_config.json --skip-prepare --resume
python "$EVAL" report \
  --accuracy "$EVAL_WORKDIR/results/accuracy_full_128k_r1" \
  --perf-dir "$EVAL_WORKDIR/results/perf"
```

Add `--dump-if-missing` to `run` to create each missing snapshot needed
by the selected stages. With default settings, `run --dump-if-missing`
captures only the shared 128K input. Selecting `--ep-mode 8,64` also
enables the eight-source capture. A performance-only run with
`--skip-accuracy --ep-mode 8` needs only that capture.
A paused prefill stops the pipeline until the next invocation.
Use `--compare-perf-dir` and `--compare-label` for a second sweep. Comparisons
require matching EP, batch, routing, EPLB and source counts. Keep different
workloads in separate directories.

All new sweeps write `epN/gbB.json` with B denoting the global count.
This prevents collisions when splitting EP8 and EP64 across allocations.
For split runs, pass the same explicit `--output-dir` to each `perf` command.
The report separates measured and skipped rows in JSON, lists the memory
breakdown in Markdown and marks the CSV status column. The reader also
accepts older flat `gbB.json` files.
`report` reads the per-case files, including completed parts of split sweeps.
In verbose mode it replays the recorded transfer totals, CRC checks,
request-level results and rank timing summaries. Report log timestamps describe the
report process. Original measurement times stay in the measurement records.
Changing verbosity does not rerun a case or change the timing window.
Timestamped Markdown and JSON include accuracy scope, measured configuration,
timing source and telemetry. Performance reports also include CSV.

### Step timing

The performance table, terminal summary and CSV show two overlapping
device intervals in milliseconds per decode step. Do not add them together.

| Column | CSV field | Measurement |
|---|---|---|
| AICore wall | `aicore_wall_median_ms` | Maximum of the eight rank medians of the per-step AICore spans. |
| Device wall | `device_wall_median_ms` | Maximum of the eight rank medians of the on-device `runner_run.device_wall` span. |

Each device metric selects its slowest rank independently. The two
columns can therefore refer to different ranks. The collective median
takes the maximum across ranks on each round before taking the median.
For kernel tuning, the fastest rank remains available in the latency table.

The primary step latency, TPOT and throughput retain the recorded
`timing_source`. The suite chooses the first metric covering every rank
and measured round in order of `aicore_wall_us`, `device_wall_us` and
`effective_us`. It uses host time as the primary metric only after all
dispatches are verified and no device metric is complete. The report
records the fallback reason in JSON. Missing wall times, including
incomplete rank sets in older traces, appear as dashes in the table
and empty cells in the CSV.

### Device wall results for acceptance

Read **Device performance** in the English report or terminal summary.
Use `per_rank_batch` and `measured_accept_rate` to identify each row.
The CSV and JSON fields `device_tpot_ms`, `device_tok_s_user`,
`device_tok_s_card` and `device_tok_s_8cards` use Device wall only.
Divide Device wall by measured acceptance, then convert the unrounded
TPOT to user, card and eight-card rates. These fields remain unavailable
if Device wall is missing. The detailed primary metrics retain their
original timing source.

### Per-card throughput

DPS/card measures accepted output tokens per second per physical card.
For a batch of B requests per card and TPOT in milliseconds, it equals
`B × 1,000 / TPOT`. Equivalent EP64 uses eight physical cards. The suite
uses the per-card value computed before rounding aggregate throughput.
For earlier records that only have a total, it divides that total by eight.

The v2 JSON report and CSV expose `per_card_tok_per_s_slowest` (primary)
and `per_card_tok_per_s_fastest`. The raw per-case files retain the
original measurements, including host duration and aggregate throughput,
so the same inputs can be replayed without another device run.
