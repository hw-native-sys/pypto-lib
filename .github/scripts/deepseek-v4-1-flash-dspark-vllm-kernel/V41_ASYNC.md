# Compare V4.1 pre-recording and asynchronous token delivery

Use the same environment, checkpoint, prompts, eight ranks and pinned
A5 graph as the [synchronous run in #2209](https://github.com/hw-native-sys/pypto-lib/pull/2209). The two optional
workers reuse its prefill handoff, weights, state and decode code.
Each mode requires a separate process and the same native reference.
This branch includes the synchronous worker and launch scripts from
#2209. Run the [synchronous setup and reference](V41.md) from this
checkout before comparing the two optional workers.

Choose the worker for result delivery. For capture, use `--pre-record`
to record after native warmup, or `--no-pre-record` to record at the
first decode step. With no override the existing worker presets apply.
`--eager` submits the kernel directly on each step and skips recording
for either delivery mode. It cannot be combined with `--pre-record`.

| Mixed decode | Synchronous | Asynchronous |
| --- | --- | --- |
| First decode capture | Default | `--worker-class v41_async_worker.AsyncWorker --no-pre-record` |
| Warmup capture | `--pre-record` | `--worker-class v41_async_worker.AsyncWorker` |
| Eager | `--eager` | `--worker-class v41_async_worker.AsyncWorker --eager` |

The default worker is `v41_worker.V41Worker`. The existing
`v41_async_worker.PreRecordedWorker` preset still selects synchronous
delivery with warmup capture. The recording override is passed through
vLLM's `additional_config["dspark_pre_record"]`. It only affects PyPTO
decode. Native prefill and first-token sampling are unchanged.

Start with `native.json` and `sync.json` from the synchronous example.
Use the same `PYPTO_V41_DSPARK_K` for compilation, all runs and comparison.
Reports without a draft count are interpreted as K=3.
Use an identical `args` array for all runs. Inside each eight-device
allocation, run one of the following commands with the same `pin`.

```bash
mixed=("${args[@]}" --decode "$out/kernel/decode" --sha256 "$pin" --reference "$out/native.json")
recipe=.github/scripts/deepseek-v4-1-flash-dspark-vllm-kernel
bash "$recipe/run_v41_smoke.sh" "${mixed[@]}" \
  --worker-class v41_async_worker.PreRecordedWorker --output "$out/pre.json"
bash "$recipe/run_v41_smoke.sh" "${mixed[@]}" \
  --worker-class v41_async_worker.AsyncWorker --output "$out/async.json"
```

To measure eager delivery, run the two eager commands from the table
in separate allocations and compare the two reports together. Never mix
eager and captured reports in the same comparison. If you enable lossy KV
conversion, add `--allow-requantize` to all mixed commands. Preserve each
report. Run the comparison and host tests outside the allocation.

```bash
source .github/scripts/vllm_kernel_env.sh "$recipe" deepseek_v4_1_flash
python "$recipe/compare_v41.py" "$out/sync.json" "$out/pre.json" "$out/async.json"
GLOO_SOCKET_IFNAME=lo python -m pytest -q "$recipe/validate_v41_pipeline.py"
```

Use a fresh output path for each run and compare only successful commands.
Failed runs preserve the last validated file at that path.

Each mixed report must have `native_match` set to true. Regenerate
older reports with `--reference` using the current synchronous recipe.
The comparison rejects different checkpoint fingerprints, graph
digests, package versions, KV budgets, conversion policies, prompts,
IDs or rank receipts. A null `pre_record_override` means the worker
preset applies. Compare `sync.json` with `pre.json` to isolate early
recording, then `pre.json` with `async.json` to isolate asynchronous
delivery. Keep the devices and cache state
comparable and repeat each run. Report the sample count with the median.

Each result includes engine initialization time, time to first token,
the first-to-second interval, average time per token after the second,
request duration and engine start to last token. Arrival is measured
when the offline engine exposes cumulative IDs. IDs returned in one
step share a timestamp. The interval after the second token spans
`(last - second) / (count - 2)`. Missing intervals are null. For serial
requests the engine start to last token includes previous requests.

The asynchronous worker alternates two destination slots. The owner
enqueues copies to pinned CPU memory before recording a stream event.
Each result thread binds its local device, waits for completion and
exchanges errors on a separate Gloo group. Rank zero broadcasts the
accepted sequence on that group. The scheduler can use the original
group independently. A new launch waits for the previous result to
protect shared device buffers. Finishing or shutting down drains the
pending result before releasing the graph or changing the generation.

## Reusing delivery in another graph worker

Source `vllm_kernel_env.sh` with the new recipe and model. Import
`pre_record`, `result_group` and `AsyncResults` from
`vllm_common/vllm_async_results.py` using the module name `vllm_async_results`.
The shared module imports only Torch and the Python standard library.

1. For warmup capture only, call `pre_record` in the engine warmup hook
   after constructing the rank and binding buffers. Supply verification
   and recording callbacks and a collective error context. For asynchronous
   delivery, create a result group on all ranks in the same order,
   including in eager mode. The caller owns that group.
2. Construct `AsyncResults(device, group, stage, make_slot)` under a
   coordinated initialization stage. The factory allocates two independent
   host destinations, one per call. Pin buffers used for asynchronous D2H.
3. Drain before checking the next launch condition or overwriting device
   outputs. After launch call `submit(copy, validate, deliver)` on the same
   stream. Copy enqueues transfers into the supplied slot. Validate checks
   the captured request generation after event completion on every rank.
   The stage context must propagate local errors before any delivery
   collective. Deliver receives the group and slot and returns an owned
   result. Keep broadcasts and payload interpretation in that callback.
4. Drain before request retirement. Close the pipeline before destroying
   its group and releasing graph resources, including on failure.

The structured-payload test uses a two-row score matrix and independent
lengths. It exercises slot reuse without assuming a token layout or draft count.
