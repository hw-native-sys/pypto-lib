# Save and Replay Golden Data

The Golden Harness can persist one run's inputs and expected outputs, then
load that snapshot during later runs. This is useful when repeated
performance or profiling iterations preserve the same numerical contract.

By default, replay compares the new runtime output with the saved expected
output when the snapshot includes a reference.

## When to use replay

Good uses include:

- tile-size and buffer-size sweeps;
- loop or scheduling changes intended to preserve results;
- repeated runtime profiling;
- deterministic reproduction of one failing input.

Do not freeze a golden while changing:

- the intended mathematics or golden function;
- tensor names, order, shapes, or dtypes;
- scalar values or input initialization;
- quantization, rounding, or precision fixtures;
- an RNG seed when the purpose is to explore different inputs.

For precision debugging, generate fresh data unless reproducing one known
failure is the explicit goal.

## Harness API

`run` takes two keyword arguments for this:

```python
result = run(
    fn=kernel,
    specs=specs,
    golden_fn=golden_fn,
    golden_data=args.golden_data,
    save_data=args.save_data,
    config=config,
)
```

- `save_data=True` writes generated inputs and computed golden outputs under
  the run's work directory.
- `golden_data=<directory>` reads `in/` and `out/` from that directory.
- `golden_data` takes precedence over `golden_fn`.
- With `golden_fn=None`, `save_data=True` writes only `in/`, and a later
  `golden_data` replay of that directory reuses the inputs and skips
  validation — see [Inputs-only snapshots](#inputs-only-snapshots).
- `save_data` defaults to `False`; ordinary validation remains in memory and
  does not create a snapshot.

If the kernel CLI should expose this behavior, wire both options directly:

```python
parser.add_argument(
    "--save-data",
    action="store_true",
    default=False,
    help="persist inputs and golden outputs for replay",
)
parser.add_argument(
    "--golden-data",
    type=str,
    default=None,
    help="directory containing cached in/ and out/ tensors",
)
```

Then forward `args.save_data` and `args.golden_data` to `run`.
Do not assume every existing entry point already exposes both flags; check its
`--help` and call site.

## Capture a snapshot

Run once with saving enabled:

```bash
PYTHONPATH="$PWD" \
  python path/to/kernel.py -p a2a3 -d 0 --save-data
```

Only keep a snapshot from a passing run. The `RunResult.work_dir` is the
authoritative build directory, and the snapshot is:

```text
<work_dir>/data/
├── in/
│   └── <input-or-scalar-name>.pt
└── out/
    └── <output-name>.pt
```

To find recent snapshots created beneath the default output root:

```bash
find build_output -type d -name data -print
```

The output location is relative to the directory from which the script was
launched unless the compile configuration overrides it.

## Replay the snapshot

Point the next run at the `data/` directory, not its `in/` or `out/`
subdirectory:

```bash
export GOLDEN_SNAPSHOT="build_output/<program-and-timestamp>/data"

PYTHONPATH="$PWD" \
  python path/to/kernel.py -p a2a3 -d 0 \
    --golden-data "$GOLDEN_SNAPSHOT"
```

A replay reports both cache hits:

```text
[RUN] generate inputs ...
[RUN]   cache hit: .../data/in
[RUN] compute golden ...
[RUN]   cache hit: .../data/out
```

The harness checks that every required file exists before runtime:

| Spec kind | Required cache files |
|---|---|
| `ScalarSpec` | `in/<name>.pt` |
| pure tensor input | `in/<name>.pt` |
| pure tensor output | `out/<name>.pt` |
| initialized output / inout tensor | both `in/<name>.pt` and `out/<name>.pt` |

An incomplete snapshot returns a failed `RunResult` with the missing paths.

### Inputs-only snapshots

An entry that passes `golden_fn=None` (typically a performance-only model
entry whose torch reference is too expensive or absent) still benefits from a
snapshot: input generation is skipped on replay. Capturing with `save_data=True`
writes only `in/`, since there is no golden to save.

Replaying such a directory requires only the `in/` rows of the table above.
The harness detects the case — `golden_fn` is `None` and the directory has no
`out/` — and says so:

```text
[RUN]   golden_data has no out/: reusing inputs only
[RUN] generate inputs ...
[RUN]   cache hit: .../data/in
...
[RUN] PASS (…s, validation skipped: golden_data has no out/)
```

The run passes without comparing outputs. If `out/` is expected but was lost
in a copy, this is the line that reveals it. A directory without `out/` still
fails when a `golden_fn` is passed.

## Off-device preparation and validation

To keep compilation and comparison outside the device allocation, use the
same entry, specs and configuration in three steps.

1. **Prepare off device.** Call `run(..., prepare_only=True)` with both dump
   variables unset. This builds the chip binaries and saves the snapshot
   under `<work_dir>/data/` even if `save_data=False`. Use the returned
   `RunResult.work_dir` for replay. Omit `compile_only` and `runtime_dir`.
   Preparation uses a fresh build directory by default. If you set
   `save_kernels_dir`, give each run its own directory without existing
   `data/`. Keep the published snapshot read-only.
   An [inputs-only snapshot](#inputs-only-snapshots) supports execution but
   lacks the expected outputs required for step 3.
2. **Capture on device.** Set `PYPTO_DUMP_ACTUALS=<dump_dir>` and call
   `run` with `runtime_dir="<work_dir>"` and `golden_data="<work_dir>/data"`.
   The harness saves the first dispatch's outputs, records the SHA-256
   digest of each captured `.pt` file in the manifest and publishes
   `outputs.json` only after all requested benchmark rounds succeed.
   A `PASS` here confirms capture only. Step 3 checks correctness.
3. **Compare off device.** Release the device, unset `PYPTO_DUMP_ACTUALS`
   and set `PYPTO_VALIDATE_DUMP=<dump_dir>`. Repeat the replay call. The
   harness checks the artifact's parameter metadata and runs
   `TensorSpec.validate_input` on the saved inputs. It verifies each output
   against the manifest before loading it. It then compares the
   captured outputs against `data/out/` using the entry's comparators
   without compiling or dispatching.

Use a separate dump directory outside the snapshot for each concurrent run.
A writer needs exclusive access. Reusing a directory invalidates its previous
completion marker before dispatch. After an interruption, repeat the capture
successfully before validating it. Both dump modes conflict with `compile_only`.

Use the same snapshot for capture and comparison. The harness checks the
snapshot ID when present, effective scalar values, file sizes and modification
times. It does not hash large weights on the device host. Preserve timestamps
when copying a snapshot. Repeat the capture after changing files or if the
dump lacks output digests. Copy `outputs.json` and all captured outputs together.

Capture skips reference generation. Without `golden_data`, captured outputs
are for inspection only. In this mode, `save_data=True` requires a build
directory without saved inputs or references. To reuse a snapshot, pass
its path as `golden_data`.

## Invalidation rules

Delete or archive the old snapshot and capture a new one whenever its specs,
inputs, or reference computation are no longer the intended test. File
presence alone cannot prove that cached tensor data still matches revised
kernel semantics.

Snapshots can be large, especially for model weights. Keep them in
`build_output/` or another untracked location; do not commit generated `.pt`
files.

## Relationship to runtime_dir

`golden_data` and `runtime_dir` are independent:

- `golden_data` skips input generation and golden computation;
- `runtime_dir` reuses a precompiled work directory and skips PyPTO compile;
- either option supports validation against a reference;
- the `golden_data` cache is read-only during replay.

Use `runtime_dir` only while the compiled kernel logic remains compatible with
that build. See [Compile and Runtime Workflow](compile-runtime-workflow.md) and
[Debugging](../debug-and-tune/debugging.md) for compile reuse details.

The behavior above is implemented in
[`golden/runner.py`](../../golden/runner.py) and covered by
[`tests/golden/test_runner.py`](../../tests/golden/test_runner.py).
