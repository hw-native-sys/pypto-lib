# Qwen Kernel smoke

The adapter runs native vLLM prefill and final sampling with PyPTO decode.
`run_smoke.sh` checks both `tmr` and `hbg`, eager and capture, and synchronous
and asynchronous scheduling. Each case writes its own log and result JSON. Async cases run two full
cohorts in the same Engine and check cumulative decode and replay counts.
CPU adapter validation runs before compilation and device allocation.

## Async input preparation

`setup_runtime.sh` applies the Lib-owned selection and replay hooks to a
fresh checkout of the pinned vLLM-Ascend revision before installation.
The patch digest accompanies the source revisions. Async eager cases opt
in with `kernel.eager_overlap=true` and async capture cases with
`kernel.capture_overlap=true`. Both flags default to false. Each async cohort
must increase both the preparation-stream and identity-selection counters,
including after the second prefill. `prepared` measures submissions, not temporal overlap. To
measure overlap, compare device timestamps for decode N and preparation
N+1 with the same KV audits enabled in both configurations.

For full B16 decode, four staging slots protect pinned host copies. The
preparation stream waits for the preceding input staging event, and the
main stream waits for prepared metadata and the previous sampling or
output copy. Sampling on another stream waits for logits recorded after
model execution. A new stream or prefill invalidates the staging anchor.
Unproven indices retain the gather. Without a verified recording and a
safe sampling contract, replay retains the native barrier.

Eager initializes the kernel on the main stream. The first eligible step
establishes an event after staging the input IDs and KV metadata. Later
steps can prepare metadata on the separate stream while input IDs stay
on the main stream. This event does not signal decode completion or
authorize early successor submission. Eager retains the stock PyPTO call
and, by default, per-step KV checks.

## Timing async eager decode

First qualify the workload with the default checks. For a separate timing
run with trusted inputs, start a fresh Engine with `async_scheduling=True`
and set `eager_overlap` and `eager_timing` to
`True` in `additional_config["kernel"]`. Keep the same cache, scheduler,
runtime and requests. Use a PyPTO revision containing #3879 so retiring a
completed call does not wait for later work on the same stream.

`eager_timing` skips the host readback and validation of page IDs, slot
mappings and K/V address ranges on every decode step. Invalid or overlapping
pages may go undetected. Check output tokens and termination independently.
Worker stats report `eager_timing=True` and zero audited steps and ranges.
This mode cannot qualify a smoke run and is rejected for capture and sync.

## Daily async Kernel performance

`Qwen Kernel performance` runs at 18:17 UTC daily or via **Run workflow**.
It shares the pinned smoke setup but uses `compile_decode.py --performance`
for 512 KV blocks. PR checks keep the short eight-case smoke. The daily
job runs TMR and HBG, each in eager and capture, serially on one A3.
Each case uses BF16, TP1, 16 identical 3338-token prompts, and 128 greedy
output IDs from a frozen native vLLM Qwen3-14B reference. The prompt
specifies the country order instead of asking for an open-ended list.
To reproduce the reference, generate two full batches of the fixed prompt
with native BF16 eager vLLM (no Lib worker), temperature zero, EOS ignored,
and require all 32 outputs to agree. The guard never updates its reference.

An audited cohort must pass before a fresh Engine starts timing. Capture
uses `capture_timing` only with asynchronous `capture_overlap`. Like
`eager_timing`, it skips per-step synchronous KV checks, never replay verification.
After graph reset, capture audits the final staged inputs before the
ordinary PyPTO reentry call, outside the measured interval.
Both modes check every output ID, termination, async progress, worker
counts and shutdown. Coalesced token arrivals invalidate timing samples.

Timestamps are taken when the Engine returns DELTA outputs, **not** at an
HTTP client or on the device. Exclude one warmup cohort. For each of seven
rounds, take the median across 16 streams at each token position, difference
adjacent positions and drop the first five intervals. Report the seven-round
mean TPOT over the remaining 122 intervals per round. P99 (nearest rank)
and batch throughput (16000 / TPOT in ms) are averaged across rounds.
The `qwen-vllm-kernel-a3` artifact includes raw timestamps, per-round
metrics, source revisions and worker receipts.

Leave the repository variable `QWEN_KERNEL_TPOT_LIMITS_MS` unset to collect
`unrated` results. After reviewing several comparable runs, set a JSON
object with positive numeric millisecond limits for all four keys:
`tmr-eager`, `tmr-capture`, `hbg-eager`, `hbg-capture`. Each case is judged
independently. An above-limit mean triggers a fresh warmup and seven rounds
in another process. Two consecutive breaches fail the job. The summary
shows both means and the last attempt's P99 and throughput. Missing cases,
invalid limits and correctness errors fail even without a baseline.

## Request acceptance

The existing smoke drains vLLM Engine outputs in DELTA mode. Each cohort
interleaves two prompts with distinct greedy continuations across 16
uniquely identified requests while scheduling is paused, then
checks each request's prompt, candidate, complete golden token chain and
length termination. Output order and multi-token chunks may vary; missing
requests, cumulative output in a DELTA stream and output after termination
fail the check. Async cases retain their two consecutive cohorts.

Result JSON retains `tokens`, `cohort_tokens`, worker audits and cleanup
receipts, and adds `request_streams` with the request IDs, token histories
and terminal states. Device selection, per-layer KV address audits, decode
counts and capture replay checks remain mandatory. On failure, a live Engine
aborts pending requests and pauses scheduling before kernel teardown. If the
pause fails, shutdown still runs without resetting a potentially busy graph.
Cleanup must succeed before acceptance
passes, and a cleanup error cannot hide the original execution failure.

These checks run in the existing eight-case Kernel CI matrix. The short
golden workload checks request correctness and lifecycle, not long-context
coverage or performance. Program Mode request acceptance belongs to
PyPTO Serving.

## Scheduling

Both `KernelWorker` (eager) and `CaptureWorker` support asynchronous
scheduling. `smoke.py` defaults to synchronous scheduling. Pass
`--async-scheduling` to exercise async scheduling with input overlap.
For direct calls, set `async_scheduling=True` with `QwenAsyncScheduler`.
No additional Kernel flag is required. Input overlap is optional and
requires async scheduling with the matching worker.
The adapter retains the framework's device-token handoff, final sampler,
stream ordering, result readiness and shutdown handling.

## Private KV pages

For direct `LLM` calls, use `scheduler_cls="qwen_scheduler.QwenScheduler"`
for sync or `scheduler_cls="qwen_scheduler.QwenAsyncScheduler"` for async,
as in `smoke.py`. The scheduler allocates the lowest free page IDs after
request releases, including partial releases. It never moves live KV data.
The policy leaves vLLM's prefix-cache eviction queue unchanged and does
not add prefix-cache support to the adapter.

## Scope and lifecycle

This recipe supports Qwen3-14B BF16 on a single A3 with
vLLM 0.20.2 and vLLM-Ascend 0.20.2rc1, full batches of 16 requests, greedy
sampling with EOS ignored, private KV pages of size 128, and separate
unchunked prefill. Prefix caching, speculative decoding and distributed
execution are outside this recipe. The smoke checks eight output tokens;
its success does not qualify arbitrary workloads or sampling policies.

Async eager and capture reject partial active batches before input staging
or model submission. If individual cancellation leaves fewer than 16 active
requests, the Engine fails and must be recreated. An idle worker with zero
requests remains available for framework warmup and graph recording.
Capture owns its replay checks and graph reset; eager uses ordinary PyPTO
submission. To return to sync, create a fresh Engine with `QwenScheduler`,
`async_scheduling=False` and input overlap disabled.
