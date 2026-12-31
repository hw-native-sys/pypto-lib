# Golden Harness

The `golden/` package provides the repository's compile, execute, and
correctness-validation path. Its public entry points are exported from
[`golden/__init__.py`](../../golden/__init__.py):

- `TensorSpec` and `ScalarSpec` describe ordered kernel arguments;
- `run` drives a kernel of either form — a module-level `@pl.jit` function or
  a `@pl.program` program;
- `prewarm_golden_data` warms cold snapshot `.pt` pages into the OS page cache
  on CPU before device queue submission;
- [`stage_golden_data`](save-and-replay.md#stage-a-snapshot-before-device-allocation)
  holds a sealed shared-memory copy for queued replays on the same Linux host;
- validation helpers provide output-specific comparison policies.

## Describe the arguments

The `specs` list must use the same order and names as the kernel's runtime
parameters. Supply compile-time arguments separately through `constexpr`.

### TensorSpec

```python
TensorSpec(
    name,
    shape,
    dtype,
    init_value=None,
)
```

`init_value` controls tensor creation:

| Value | Result |
|---|---|
| `None` | A zero-filled tensor |
| `int` or `float` | A tensor filled with that value |
| `torch.Tensor` | That tensor converted to the requested dtype |
| `torch.randn`, `torch.rand`, `torch.zeros`, or `torch.ones` | The factory called with the requested shape and dtype |
| another callable | The no-argument result converted to a tensor and the requested dtype |

Random input is therefore explicit: use `init_value=torch.randn` or another
random factory. `init_value=None` does not generate random values.

Keep expensive data generation inside the initializer. For example,
`init_value=lambda: quantize_weights()` defers quantization until input
creation, while computing `weights = quantize_weights()` before constructing
the spec still pays that cost during a compile-only run. When several specs
share generated weights and scales, cache their common factory within one
fixture construction. Separate fixtures must keep independent tensor storage.
Preserve explicit random generators and seeds when deferring initialization.
The DeepSeek V4.1 MoE and standalone routed-expert fixtures use this pattern
for packed expert weights; the decode-layer fixture inherits the MoE initializers.

A spec does not declare a direction. The harness reads each parameter's
`In` / `Out` / `InOut` from the compiled artifact and stamps it onto the spec
before any tensor is allocated, so the kernel signature is the single source of
truth: every `pl.Out` / `pl.InOut` parameter is validated, and a `pl.InOut`
tensor's `init_value` is uploaded as its initial state. A pure `pl.Out`
parameter's host buffer is never uploaded, so an `init_value` there reaches only
the golden reference, not the device.

### ScalarSpec

`ScalarSpec(name, dtype, value, compile_runtime=False, benchmark_step=None)`
represents a scalar kernel argument. The harness stores it as a
zero-dimensional PyTorch tensor and converts it to the runtime ABI form during
dispatch. The name and position must still match the kernel signature.

Set `compile_runtime=True` to pass a scalar as `pl.RUNTIME` during JIT
compilation and supply its value at dispatch. If any scalar is marked, `run`
compiles from the JIT function's fully annotated signature and forwards
unmarked scalar values by name. Every tensor parameter therefore needs a
complete `pl.Tensor[[shape...], dtype]` annotation on this path.

For an L3 benchmark that retains persistent windows, set `benchmark_step` when
the scalar must advance with every physical dispatch. Dispatch `i`, including
warmup launches, receives `value + i * benchmark_step`. Stepped scalars
require resident specs: L2 benchmarks and the non-resident L3 benchmark both
reject them, because those paths repeat one argument list per launch instead
of providing the persistent-window contract. A
stepped scalar on a `@pl.jit` kernel must also use `compile_runtime=True`;
otherwise the compiler is allowed to fold the initial value into the artifact.
Stepped scalars cannot be combined with `config={"enable_chip_swimlane":
True}`: that mode may
execute multiple physical passes for one handle call while reusing the same
argument list, so the harness rejects the combination.
`compile_runtime` affects fresh compilation only: passing `runtime_dir` does not
retrofit an older artifact. A `runtime_dir` replay benchmarks under
`PYPTO_BENCH` like a fresh compile, for L2 and L3 alike, except when a spec
carries a stepped scalar: metadata alone cannot prove that the generated host
orchestration forwards that scalar instead of a folded literal, so the harness
skips the benchmark with a `[RUN] benchmark skipped` note naming it. Recompile
artifacts when introducing a runtime scalar, and have long-lived callers verify
that generated task arguments forward it.

See [`golden/spec.py`](../../golden/spec.py) for the complete dtype and
resident-tensor contract.

### Compile-time arguments

Pass the `@pl.jit` function directly to `run` and bind its `pl.constexpr`
parameters by name. Golden forwards these values to `fn.compile`. They have
no slot in the runtime argument list or the golden function's input dictionary.

```python
result = run(
    fn=o_proj_validation,
    specs=build_o_proj_specs(active, pad_to_tile=padded, prefill=prefill),
    constexpr={"prefill": prefill},
    config={"backend_type": "a5"},
    a5_default_runtime="host_build_graph",
    compile_only=True,
)
```

In the [output projection example](../../models/deepseek_v4_1_flash/o_proj.py),
`num_tokens` is a runtime scalar and the token dimensions are dynamic. With
the same compile settings, the JIT can reuse one program per `prefill` value
in the same process. Golden checks each case against the compiled signature,
including cache hits. An IR program is already specialized, so `run` rejects
compile-time arguments for it. When replaying with `runtime_dir`, select an
artifact built with the desired constants because replay skips compilation.
The example requests a separate build directory for each case when saving
multiple snapshots with `--save-data`, so each case keeps its own inputs and
reference outputs.

## Write the golden function

A golden function receives a dictionary keyed by spec name. It must fill all
output entries in place.

The first example uses:

```python
def golden_hello_world(values):
    values["y"][:] = values["x"] + values["a"]
```

The harness gives the golden function cloned inputs and separate zero-filled
pure outputs, so runtime writes cannot mutate the already computed reference.

## Pass either kernel form

`run` takes the kernel itself. A module-level `@pl.jit` function:

```python
result = run(
    fn=hello_world,
    specs=build_specs(),
    golden_fn=golden_hello_world,
    config={
        "backend_type": args.backend_type,
        "execution_mode": args.execution_mode,
        "device_id": args.device,
    },
    rtol=1e-5,
    atol=1e-5,
)
```

A built `@pl.program`:

```python
result = run(
    fn=build_program(),
    specs=build_specs(),
    golden_fn=golden_fn,
    config={
        "backend_type": args.backend_type,
        "execution_mode": args.execution_mode,
        "device_id": args.device,
    },
)
```

`run` picks the compile path from the kernel it is handed, then performs the
same input, golden, runtime, and validation stages either way.

`config` is one dict of `pypto.runtime.RunConfig` keyword
arguments and carries **both** phases: PyPTO reads the compile half off it
(`compile_kwargs()`) and the dispatch half off it (`run_options()` /
`dfx_options()`), so nothing is restated per phase and no key has to be filed
under a phase by the caller. Write `platform`, `device_id`,
`enable_chip_swimlane`, `dump_passes`, `distributed_config`, the `ring_*`
overrides and the rest side by side. An unknown key is `RunConfig`'s own
`TypeError` naming it; the one key that is not a `RunConfig` field is the
harness's `log_level`. A ready `RunConfig` is accepted in place of the dict
when a caller wants to build it once and reuse or `dataclasses.replace` it.

The detailed sequence and the per-phase field tables are documented in
[Compile and Runtime Workflow](compile-runtime-workflow.md).


## Validation

Every `TensorSpec` marked as an output is compared with the corresponding
golden output. The default is:

```python
torch.allclose(actual, expected, rtol=rtol, atol=atol)
```

Choose tolerances from the numerical contract of the kernel, not simply to
make a failing result pass. For output types that need a different correctness
rule, pass a comparator for that output name through `compare_fn`.
For a slot-mapped paged pool, use `mapped_pool_ratio_allclose` or
`mapped_pool_ratio_reldiff` to check the mapped rows and detect writes
outside the mapping. The [validation reference](compile-runtime-workflow.md#5-validate)
lists the built-in comparators and the `error_distribution` measurement.

If neither `golden_fn` nor `golden_data` is provided, the runtime can still
execute, but validation is explicitly reported as skipped. Such a run is not
a correctness check.

## Prepare-time options

For a sharded HOST argument, pair `pl.Array[2, pl.Tensor[[32, 64], pl.FP32]]`
with `TensorSpec("weights", [2, 32, 64], torch.float32, resident="stacked")`.
The leading dimension counts shards. The runner validates each element
against the remaining dimensions and uploads shard `r` to worker `r`.
Omit `resident` for per-dispatch CPU data. The runner binds each row of
the shared CPU buffer to a Simpler descriptor. Direct callers can use
`golden.bind_host_array(worker, tensor)` after preparing the worker and
must keep the shared buffer alive through completion.

Entries with tensor arrays, named Host windows or device-resident weights
execute through `DistributedCompiledProgram.prepare()`. `run`
accepts these prepared-worker options for that path:

| Argument | Effect |
| --- | --- |
| `window_sources` | Map each named Host window to per-domain-rank binary files or contiguous CPU tensors, bound when each Host domain is created. The caller owns the sources' lifetime. Host-window entries use the prepared path even without resident specs. |
| `persistent` | Retain CommDomains across dispatches (`prepare(persistent=True)`). Current PyPTO preserves window contents. Kernels must manage signal counters and data validity across calls. |
| `dispatch_slots` | One (default) waits for each call. Selecting two allows overlapping persistent L3 benchmark calls and declares that the caller orders or isolates all conflicting local and remote accesses across calls. |
| `reset_persistent_windows` | The default `None` uses the runtime policy. `False` requests retained contents on older runtimes. `True` requires a runtime that supports clearing windows between dispatches. |
| `return_tensors` | Expose host input/output buffers through `RunResult.tensors`. [Replay](save-and-replay.md) keeps returned inputs independent of subsequent snapshot writes. For prepared L3 runs, requested resident outputs are copied back after the final dispatch, including the last benchmark round. |

With `dispatch_slots=2`, Golden requires read-only resident inputs and
provides separate output buffers. Shared communication
windows have no implicit cross-rank ordering. A fast rank can overwrite a
counter for the next call before a slow rank reads it. The caller can use
separate counter locations or order the accesses in the program. Keep one
slot if neither is possible. A correct first result cannot establish that
later calls are safe to overlap.

## Handle RunResult

`run` returns:

```python
RunResult(
    passed=...,
    error=...,
    execution_time=...,
    work_dir=...,
    bench=...,
)
```

Runnable scripts should return a non-zero process status when `passed` is
false:

```python
if not result.passed:
    if result.error:
        print(result.error)
    raise SystemExit(1)
```

`work_dir` identifies the generated build directory and is the reliable way
to locate its reports and optional saved data.

## Golden CPU threads

Importing `golden` configures PyTorch to use 16 intra-op CPU threads for the
reference computation. Override that repository default with a positive
integer when necessary:

```bash
PYPTO_GOLDEN_NUM_THREADS=8 \
  PYTHONPATH="$PWD" \
  python path/to/kernel.py -p a2a3 -d 0
```

## Next steps

- Use [Save and Replay Golden Data](save-and-replay.md) for repeated timing or
  profiling iterations whose numerical contract is unchanged.
- Use [Debugging](../debug-and-tune/debugging.md) when compile, runtime, or
  validation fails.
- Use [Precision Tuning](../debug-and-tune/precision-tuning.md) when the mismatch itself is
  the subject of the work.

## Backend and execution mode

New configurations can select `backend_type` (`BackendType.Ascend910` or
`BackendType.Ascend950`) and `execution_mode` (`ExecutionMode.ONBOARD` or
`ExecutionMode.SIM`) separately. Import `BackendType` from `pypto.backend` and
`ExecutionMode` from `pypto.runtime`. The harness passes these choices through
`RunConfig` and uses both when reloading saved builds.

Dictionary configurations also accept `backend_type="a2a3"` or `"a5"`
and `execution_mode=True` (simulator) or `False` (hardware). The harness
converts these CLI values to PyPTO enums before constructing `RunConfig`.
For example, entry scripts can define:

```python
parser.add_argument("-p", "--platform", dest="backend_type", choices=["a2a3", "a5"], default="a2a3")
parser.add_argument("--sim", dest="execution_mode", action="store_true")
```

Then pass `backend_type=args.backend_type` and
`execution_mode=args.execution_mode` in the run configuration.

Drivers that call PyPTO compilation or execution APIs directly can import
`normalize_config` from `golden` to build a `RunConfig` with the same conversion:

```python
config = normalize_config(dict(
    backend_type=args.backend_type,
    execution_mode=args.execution_mode,
    device_id=args.device,
))
compiled = kernel.compile(*inputs, config=config)
```

Existing `platform` configurations and `-p` command-line arguments remain
supported. PyPTO retains the derived platform string in cache keys and artifact
metadata, so equivalent old and new configurations select the same target.
