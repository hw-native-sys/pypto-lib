# Overlap fixed V4.1 DSpark decode replays

Use `PipelinedWorker` as a delegate inside a vLLM V1 worker after prefill,
KV binding, graph capture and delivery of the first token. vLLM owns request
admission, scheduling, the batch queue and updates to request histories.
The delegate issues replays and delivers their results. Importing this
module does not register a worker or change the default executor.

## Contract

- Run one vLLM 0.34 UniProcExecutor per rank with async scheduling and
  a two-entry EngineCore batch queue. Submit and collect on the same
  thread, current device and NPU stream. Each rank must participate in
  each admission vote on a dedicated CPU group in the same order.
- Bind one ordered batch of distinct local request IDs per instance.
  Use fixed greedy decoding with EOS ignored, no early stop, logprobs,
  grammar, KV transfer or dynamic batch changes. Limit the interval to
  complete steps that all ranks can schedule. End it before a change
  of pages, requests or graph shape. A predeclared first step can have
  rows without proposals, as described below.
- The captured graph must update its own inputs, proposals, positions and
  KV state on device. Only the placeholder width goes back to vLLM for
  drafts. A replay that needs a fresh host token cannot use this path.
  A synthetic acceptance plan, if used, belongs to the graph owner.
  Queue any per-step control copy on the replay stream inside its
  `replay()` method before launching the graph.
- Keep the graph and tensors alive. The output mapping holds contiguous
  NPU int32 tensors `accepted_counts[B]`, `active_widths[B]` and
  `accepted_ids[B, W]`. By default each request reserves W tokens, including
  W - 1 proposals. For BS5 and DSpark5, B is 5 and W is 6.
- Set `stop_before` to an exclusive output bound safe for every request.
  Include the first token. For a 128-token output cap and 128 writable KV
  positions with five reserved for lookahead, use `min(128, 128 - 5 + 1)`.
  vLLM already includes outstanding placeholders in its output counts.
  Even a rank without room for the first replay must enter the window.
  Its stop vote sends all ranks to handoff without scheduling a step.

## Worker integration

Call `run_replay_window` on the engine thread with the V1 batch queue empty.
It temporarily routes the UniProc executor to the replay worker. The owner
must have exclusive access to the engine and keep the original worker and
its captured state alive throughout the call. The schedule must contain
exactly the fixed running requests with no pending completions or transfers.

```python
from v41_batch_replay import PipelinedWorker, run_replay_window

window = PipelinedWorker(graph, values, request_ids, stop_before=124, group=cpu_group)
result = run_replay_window(
    engine_core,
    window,
    max_steps=steps_before_page_change,
    deliver=publish_engine_outputs,
    handoff=resume_tail,
)
```

Set `max_steps` to a safe local bound on replays before any change of KV
pages, request set or graph bindings. The shortest budget wins. Before V1
schedules each step, the ranks vote on the current output lengths including
uncollected placeholders. If any request could reach the exclusive bound,
all ranks stop submitting. For example, one delivered token and width four
allow one replay before a bound of nine. The second reservation would
reach nine, so the caller collects the first result without scheduling again.

## First replay after refill

Finish prefill, bind the new request and its KV pages, and retire the old
generation before opening a new window. All rows must already be cached
requests. To start four existing rows with five drafts each and one new
row without drafts, pass their logical widths in request order.

```python
window = PipelinedWorker(
    graph, values, request_ids,
    stop_before=124, group=cpu_group,
    first_widths=(6, 6, 6, 6, 1),
)
# During coordinated setup, if the async scheduler has not already
# installed these placeholder lengths, do so before the first schedule.
engine_core.scheduler.update_draft_token_ids(window.take_draft_token_ids())
```

Use the same `run_replay_window` entry point after setup succeeds on all
ranks. Async V1 does not pull the initial placeholders in post_step.
Keep the next draft count fixed at five. The first V1
schedule must reserve 25 positions. Omit the fifth ID from
`scheduled_spec_decode_tokens`. Subsequent schedules reserve all 30
positions. The worker checks these reservations without modifying the
scheduler. The graph owner supplies the matching controls on the replay
stream, masks inactive lanes and leaves the physical B × W collective
shape unchanged. Every rank participates in both CPU votes. The next
schedule, admission vote and replay can then precede the first event wait.
Retirement checks `active_widths` against the plan for the submitted step.

### Optional device-enforced output budgets

Pass `device_remaining=(8, 32, 32, 32, 32)` only if **both** conditions hold.

- The scheduler permits full reservations and the KV allocation covers
  all speculative reads and writes. The independent `stop_before` bound
  still applies at full width, including outstanding placeholders.
- The graph tracks each row's remaining output tokens on device. It clips
  accepted tokens and the corresponding state updates before the next
  replay can read them. The host verifies cumulative counts at retirement
  and aborts on overflow. This check cannot prevent a device overrun.

This option caps the window at two submissions. Zero remaining tokens on
any row skip the window. The second submission requires each initial
balance to exceed its first width. With eight left, accepting six leaves
room for at most two more, even when the next verification width is six.
With six left, all ranks drain after the first step. An exhausted row
must go through the tail owner before another window. If either guarantee
is unavailable, omit this option and keep the actual output limit in
`stop_before`. A short budget then prevents a second full reservation.

## Drain and recovery

The V1 queue collects the oldest future after the second submission. Each
slot owns pinned host buffers and one event. When the window ends, the
caller pauses scheduling, runs the same queue until empty and passes each
nonempty engine response to `deliver` once. Each rank closes the window
and restores the original worker and scheduler. All ranks must confirm
that these operations succeeded before calling `handoff(engine_core)`.
The tail owner must reconcile device KV, token and draft state with the
restored worker before resuming decoding. Neither callback may reenter the
replay loop.

The three output views may share storage only if their byte ranges are
disjoint. Worker construction is local. If setup fails on any rank,
stop all ranks before calling `run_replay_window`. Inside the call,
ranks agree on entry before replacing the worker. A failed
entry leaves the existing queue and pause state intact. If scheduling
fails before execution, the rank rejects the same admission vote as its
peers. Ranks also agree on drain readiness before delivering the last
result. Discard a failed process group without retrying collectives.

After entry, a delivery cancellation or other failure rejects the pending
vote. An abort fences the original replay stream even if the callback
changed the current stream. It drops queued replay futures, restores the
original worker and pauses the scheduler on every rank. The scheduler
cannot enter another replay window. Outstanding placeholders, KV
updates and partially delivered tokens cannot be rolled back safely.
Shut down all ranks and rebuild the scheduler, queue and affected
device state before resuming any decoding. Do not manually unpause.

## Host validation

From this directory, run the delayed-copy tests with PyTorch. The second
command also needs vLLM 0.34.0 and two Gloo processes.

```sh
python validate_v41_batch_replay.py
python -m torch.distributed.run --standalone --nproc-per-node 2 validate_v41_queue.py
```

The queue tests use V1 EngineCore queue logic, UniProcExecutor, real output
classes and scheduler placeholder accounting. They supply synthetic schedules
and simulate NPU commands. They cover B8/W4 and B5/W6, a mixed first step,
collective drain on a short peer budget, ordered delivery, one-sided
failures and the tail handoff. A device trace is still required to
measure overlap.
