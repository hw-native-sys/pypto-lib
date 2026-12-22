# DeepSeek V4.1 Flash single-request decode performance

This driver measures two cases with real weights on eight Ascend A5 devices.
One TP8 group decodes one request at a time. The `host_build_graph` runtime
keeps model weights resident while each case restores an independent serving
snapshot. TP ranks shard the selected experts along their intermediate
channels and share one token stream.

| Prompt tokens | TP | Batch | Drafts K | Verification rows | Tokens per steady step | Warmup | Timed steps |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16,384 | 8 | 1 | 7 | 8 | 5 | 10 | 100 |
| 131,072 | 8 | 1 | 7 | 8 | 5 | 10 | 100 |

Both cases run 40 target layers and three DSpark layers with separate
per-layer weight banks, real gate routing and full Engram. The first warmup
dispatch consumes only the committed anchor and creates seven proposals.
Each later dispatch scores eight positions. The device sampler commits
four previous draft IDs followed by one target token. The model updates
the KV state, advances positions by five and publishes seven new proposals.
No step resets the recurrent state. For 10 warmups, measurement starts 46
tokens after the restored anchor. Each 100-step timing interval commits 500
tokens across the entire group.

This is controlled performance replay. Forced output IDs are unsuitable
for testing agreement with serving. Each dispatch still checks rank
agreement, draft-prefix consistency, acceptance count, generation and
position advancement. The first and last steps also check proposal
distributions. A failed check invalidates the run.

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

The [optional natural-language comparison](../v41_dataset/README.md) uses
rank 0, request 0 from the reviewed 16K and 128K Serving captures. Use a
fresh work directory for this arm and pass `--dataset-dir "$DATASET"` to
both `prepare` and `perf`. Omit any legacy snapshot arguments. Keep the
same TP8 weight pack and routed layout in both runs. The capture recipe
below with `requests.txt` applies only to the original prompts.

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

By default the driver looks under `$WORK/snapshots` and then under the
checkpoint-specific [shared cache](../v41_dspark_eval/README.md#shared-a5-cache).
The names are `full_16k_r1` and `full_128k_r1`. To provide other paths, repeat
`--snapshot-dir` once per snapshot. The actual prompt length is read from each
manifest. Each length needs its own prefill, including the sliding window,
compressor and index state. Truncating a longer capture gives the wrong history.

If a capture is missing, follow the [serving setup](../v41_dspark_eval/README.md)
and precompile serving on CPU. In an allocation with eight devices, run only
the missing capture with the same requests and checkpoint.

```bash
N=16384  # Use 131072 for a missing 128K capture.
python scripts/v41_dspark_eval/eval.py dump --config eval_config.json \
  --prompt-tokens "$N" --requests-per-rank 1 \
  --prompts-file scripts/v41_dspark_eval/requests.txt \
  --temperature 0 --top-p 1 --warmup-steps 2 --verify-steps 40 \
  --output-dir "$WORK/snapshots/full_$((N / 1024))k_r1" -d "$TASK_DEVICE"
```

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

Source rank 0, request 0 is the default for both snapshots. A comma-separated
`--rank` list selects additional independent streams, each replayed sequentially.
`--contexts` can select either length for a separate job. One dynamic program
covers both lengths. The plan records capture IDs, actual decode anchors,
source ranks, checkpoint and weight identities, and the program build key.
Old plans must be prepared again.

## Measure

```bash
# Inside an eight-device allocation
python "$LL" perf --workdir "$WORK" -d "$TASK_DEVICE"
```

`run` is an alias for this performance measurement. The sampler uses the
snapshot policy unless `--temperature` or `--seed` is supplied.
`--cases` selects zero-based plan indices. Shorter runs must retain at least
one warmup and one timed step. `--check-replay` restores each request and
compares a second pass with the first, timing only the first pass.

## Read results

Each run writes `results.json`, `strace.log`, `report.md` and `report.csv` to
a new directory under `$WORK/runs`. Each measured step needs exactly one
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

The reader also supports archived v1 reports separately. The current
driver rejects old plans, invalid widths and any deviation from the fixed
acceptance schedule, even if the mean token count happens to be five.
