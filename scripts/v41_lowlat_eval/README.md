# DeepSeek V4.1 Flash single-request decode performance

This driver measures the 16K and 128K cases with real weights on eight Ascend A5 devices.
It can also replay an explicit 256K Serving snapshot for performance only.
One TP8 group decodes one request at a time. The `host_build_graph` runtime
keeps model weights resident while each case restores an independent serving
snapshot. TP ranks shard the selected experts along their intermediate
channels and share one token stream.

| Prompt tokens | TP | Batch | Drafts K | Verification rows | Tokens per steady step | Warmup | Timed steps |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16,384 | 8 | 1 | 7 | 8 | 6 (`latest`) / 5 (`fixed`) | 10 | 100 |
| 131,072 | 8 | 1 | 7 | 8 | 6 (`latest`) / 5 (`fixed`) | 10 | 100 |
| 262,144 (optional `--contexts`) | 8 | 1 | 7 | 8 | 6 (`latest`) / 5 (`fixed`) | 10 | 100 |

Both cases run 40 target layers and three DSpark layers with separate
per-layer weight banks, real gate routing and full Engram. The first warmup
dispatch consumes only the committed anchor and creates seven proposals.
Each later dispatch scores eight positions. On `latest` revisions exposing
the compile-time `latency_replay` constexpr (PR #2418+), preparation compiles
with `latency_replay=True` and each steady step commits five previous draft
IDs followed by one target token (6 tokens/step, 55 warmup tokens, 600
measured tokens across 100 steps, 655 total). Legacy `fixed` revisions retain
4 drafts + 1 target (5 tokens/step, 46 warmup tokens, 500 measured tokens,
546 total). The model updates the KV state, advances positions accordingly
and publishes seven new proposals. No step resets the recurrent state.

This is controlled performance replay. Forced output IDs are unsuitable
for testing agreement with serving. A failed check invalidates the run.

## Host execution and validation

In `latest` mode with Device Engram, preparation declares resident shards
as `pl.Array` inputs and lowers one `pld.spmd` scope to a native TP8 Group.
If the model already declares rank arrays, preparation keeps its original
entry. Golden binds each write-only Host feedback tensor as an ordered
view of its eight rows for that ABI. Older entries retain dense Host
feedback. If a CHIP reads its own draft IDs or commit flag, synchronous
replay reads those arrays back from resident storage after each step.
Pipelining requires all feedback to be write-only. Engram uses read-only
windows. Each step executes its own HOST orchestration. Rerun `prepare`
to rebuild the program with the new cache key.

By default, `perf` and `run` wait for each TP8 step to finish on all
ranks. A fast rank can otherwise send the next step's notification
before a slower rank resets its local counter, losing that notification.
Only use `perf --two-inflight` with a model that guarantees this ordering
across ranks. This experimental option requires latest mode with Device
Engram and cannot be combined with `--check-replay`. It enables the
[ordered two-step replay](../v41_dspark_eval/README.md#host-feedback-during-performance-replay).
After checking the first step alone, it submits N+1 before waiting for N.
Only the Host outputs alternate between two slots. Both steps reuse
the program's communication windows and read-only Engram. Each chip
updates its resident KV history in order.
The first and last state reads run with no other outstanding dispatch.
The raw `host_result_monotonic_ns` list records Host result returns
in step order, including warmup.

The `ordered_two_inflight` path checks the returned count and live token IDs
immediately. Before reusing a Host slot, it saves all ranks' feedback
(896 bytes per intermediate step). After the final result it verifies
every saved step in order, including active width, commit, accepted prefix,
draft IDs, confidences and first query position. Any failed check invalidates
the run. It reads the full recurrent state on the first and last steps
to check generation, position, saved drafts, Engram history and proposal
distributions. The raw results record `replay_mode` and `state_checks`.
Use `run` or `--check-replay` for synchronous per-step state checks.
Fixed mode, diagnostics and Host-side Engram ID updates retain that path.

## Component modes

The default `latest` mode uses the same [component lock](../v41_dspark_eval/README.md#component-modes)
as throughput. If throughput already ran `sync`, keep its
`V41_EVAL_SOURCES` and activated Python environment. For a standalone
lowlat run, start in the repository root with the A5 development tools.

```bash
export V41_EVAL_SOURCES="$PWD/build_output/v41-sources"
python scripts/v41_lowlat_eval/eval.py sync
PYPTO_SRC=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["pypto"]["path"])' "$V41_EVAL_SOURCES/resolved.json")
bash scripts/v41_dspark_eval/build-toolchain.sh "$PYPTO_SRC"
source "$PYPTO_SRC/runtime/.venv/bin/activate"
```

The three main branches are resolved at sync time. Preparation applies
the seven-draft, fixed-five controls to an isolated copy of the selected
model and records the upstream Lib revision. The model and Golden files
are verified again before replay. An unsupported source layout stops the
run. The suite keeps its TP8 and acceptance checks in both modes.

Set `V41_EVAL_VERSION_MODE=fixed` for all commands, or pass
`--version-mode fixed` on each command, to use the model and Golden trees
from `df1e7aa7`, PyPTO `6cf29c34`, Simpler `959e440f`, PTO ISA
`0beeffdd` and PTOAS `0.80`. Rerun prepare after switching modes.
The offline report reader preserves the original measurement metadata.

### Fixed lowlat environment

Use a dedicated PyPTO checkout and Python environment for lowlat. With the
[A5 build environment](../../docs/get-started/installation.md) active, set
`PYPTO_ROOT` to that checkout and run from the pypto-lib root.

```bash
SIMPLER_COMMIT=$(cat scripts/v41_lowlat_eval/simpler.pin)
git -C "$PYPTO_ROOT" submodule update --init runtime
git -C "$PYPTO_ROOT/runtime" fetch --no-tags origin "$SIMPLER_COMMIT"
git -C "$PYPTO_ROOT/runtime" checkout --detach "$SIMPLER_COMMIT"
python -m pip install --no-build-isolation --force-reinstall --no-deps "$PYPTO_ROOT/runtime" \
  --config-settings="build.targets=build_package_a5"
```

Keep the PTO ISA selected by this Simpler checkout's `pto_isa.pin`.
A later submodule update can reset the runtime to PyPTO's gitlink.
`prepare`, `perf` and `run` check the installed native extension against
[`simpler.pin`](simpler.pin) and check the runtime checkout when available.
Rerun `prepare` after a pin change. The plan, program cache key and new
results record the revision. Archived measurements keep their original
metadata.

## Inputs and preparation

The [shared natural-language prompts](../v41_dataset/README.md) are the
only performance inputs. Both lengths default to rank 0, request 0. The
16K prompt contains the start of the same book and the same reading
question as the 128K prompt. Each context has independent Serving state,
including its sliding window, compressor and index history.

Use the [A5 environment](../../docs/get-started/installation.md) from the
repository root. Keep PyPTO, Simpler, PTOAS, `PYTHONPATH` and
`LD_LIBRARY_PATH` unchanged between preparation and measurement.
Fixed mode obtains the pinned model in a separate checkout during
`sync`, `prepare` or `run`. Set `V41_LOWLAT_LIB_ROOT` to reuse a clean
checkout containing the matching seven-draft graph and Golden harness.

```bash
LL=scripts/v41_lowlat_eval/eval.py
WORK=build_output/v41_lowlat_eval
CHECKPOINT=/data/disk2/models/DeepSeek-V4.1-Flash-1017
TP8_PACK=/data/disk2/shared/DeepSeek-V4.1-Flash-1017-lowlat-tp8-nz
```

### 1. Locate both real serving snapshots

The driver automatically selects the reviewed 16K and 128K captures under
`dataset_snapshots/<dataset_id>/<checkpoint_id>/` in the
[shared cache](../v41_dataset/README.md#site-cache-inventory). It checks
the prompt tokens, producer, manifest and all KV payloads against the
[release lock](../v41_dspark_eval/snapshot_lock.json) during preparation
and again before performance replay. Local snapshots in the work directory
are ignored. Missing or changed inputs stop the run.

For a 256K performance case, pass one explicit full Serving snapshot with
`--contexts 262144 --snapshot-dir /absolute/path/to/full_256k_r1`. The
snapshot must be a complete `v41_dspark_snapshot_v1` TP8 capture with
`requests_per_rank=1`, `engram_mode=device-full` and the selected checkpoint.
This path is performance-only. Natural-language accuracy is intentionally
rejected for 256K.

No input flags are needed. To read an exact copy of the prompt bank, pass
`--dataset-dir` with its absolute directory to `prepare` and `perf` or
`run`. This option keeps the same locked KV paths. If you specify
`--snapshot-dir`, supply each selected context's exact shared path once.
The option cannot substitute an arbitrary capture. Use `--contexts` to
select a single length.

### 2. Prepare the TP8 weight pack

Use a separate output directory with at least 324 GiB free. In `latest` mode
both the offline exporter and `prepare` default to `--routed-layout nz`.
The exporter converts the target and draft MXFP4 W13 and W2 panels with
the selected model's `pack_routed_nz`. W13 changes byte order even though
its shape stays the same. W2 changes from 20 panels of 256 columns to
32 panels of 160. Scales retain their original layout. The full Engram
embedding banks remain in the checkpoint.

The NZ graph requires fused target MoE, reuse attention and DSpark.
The manifest, plan, build key and results record the layout. Changing a
manifest label alone corrupts the weight interpretation. Rebuild the pack
offline and rerun `prepare` when switching layouts. The worker only uploads
prepared weights.

```bash
# Export once on CPU. Use the same component selection for all three commands.
python -m scripts.v41_lowlat_eval.pack --checkpoint "$CHECKPOINT" --weights-dir "$TP8_PACK"
python -m scripts.v41_lowlat_eval.pack --checkpoint "$CHECKPOINT" --weights-dir "$TP8_PACK" --verify-only
```

For a native comparison, pass `--routed-layout native` to both `pack` and
`prepare` and use a separate native directory. The frozen `fixed` mode
only supports native weights and defaults to that layout. Legacy v1
manifests without a layout field are native.

New exports bind to the checkpoint metadata fingerprint. Legacy v1 packs may only identify their source by path. Run the sample verification above before using a legacy pack. Sample checks do not exhaustively validate every weight byte.

### 3. Convert KV and prebuild the A5 program on CPU

```bash
python "$LL" prepare --workdir "$WORK" --checkpoint "$CHECKPOINT" \
  --weights-dir "$TP8_PACK" --contexts 16384,131072 --warmup 10 --rounds 100
```

If the weight directory is omitted, `V41_LOWLAT_WEIGHTS` or the sibling
`shared/<checkpoint-name>-lowlat-tp8-nz` directory is used for NZ.
Native uses the sibling `shared/<checkpoint-name>-lowlat-tp8` directory. Full Engram defaults
to device storage. The original checkpoint holds both embedding banks.
Allow about 40.4 GiB of packed weights and 23.6 GiB of Engram per card,
plus KV, scratch and runtime memory. The optional `--engram-storage host`
mode needs about 189 GiB of host shared memory for full tables.
`--warm-cache` reads the files on CPU before requesting devices.

A comma-separated `--rank` list selects additional independent prompts,
each replayed sequentially. Each rank contains one request at index 0.
One dynamic program covers both lengths. The plan records the dataset ID,
token digests, capture IDs, producer revisions, actual decode anchors,
source ranks, checkpoint and weight identities, and the program build key.
Rerun `prepare` to replace any plan created with the retired inputs.

## Measure

```bash
# Optional: natural-language greedy accuracy replay for 16K/128K only
python "$LL" prepare-accuracy --workdir "$WORK"   # or pass --with-accuracy to `prepare`
python "$LL" accuracy --workdir "$WORK" -d "$TASK_DEVICE" --min-tokens 64

# Performance replay inside an eight-device allocation
python "$LL" perf --workdir "$WORK" -d "$TASK_DEVICE"
```

The sampler uses the
snapshot policy unless `--temperature` or `--seed` is supplied.
`--cases` selects zero-based plan indices. Shorter runs must retain at least
one warmup and one timed step. `--check-replay` restores each request and
compares a second pass with the first, timing only the first pass.

## Read results

The `perf` and `run` commands write `results.json`, `strace.log`, `report.md`,
`report.csv` and `display-lowlat.log` to a new directory under `$WORK/runs`
or to the new directory passed with `--output-dir`. The private terminal
log records standard output and standard error, including the report and
any failure messages. The separate Host trace retains the dispatch and
timing events used for the Host swimlanes. Device swimlanes are disabled.

Each measured step needs exactly one
call per physical rank with valid AICore wall and Device wall timings.
The fastest rank column is the minimum of eight per-rank medians. Step
percentiles and mean use the slowest rank in each step. TPOT divides the sum
of these step times by the measured output token count. Single-request
tokens/s is 1000 divided by TPOT in milliseconds. Both clocks exclude the
initial upload, warmup, host-side input refresh and readback.

```bash
python "$LL" report "$RESULT_DIR" --output-dir build_output/lowlat-report-en --lang en
python -m unittest discover -s scripts/v41_lowlat_eval -p 'test_*.py'
```

Reports show the dataset ID and prompt-bank hash. The reader checks the
recorded snapshot, producer and prompt identities against the repository
lock without requiring the shared files. For historical v1 or pre-dataset
v2 results, use `report --archive` separately. Archived data cannot enter
the normal report, preparation or measurement paths. The driver rejects
invalid widths and any deviation from the fixed acceptance schedule,
even if the mean token count happens to be five.
