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
  of pages, requests or speculative width.
- The captured graph must update its own inputs, proposals, positions and
  KV state on device. Only the placeholder width goes back to vLLM for
  drafts. A replay that needs a fresh host token cannot use this path.
  A synthetic acceptance plan, if used, belongs to the graph owner.
  Queue any per-step control copy on the replay stream inside its
  `replay()` method before launching the graph.
- Keep the graph and tensors alive. The output mapping holds contiguous
  NPU int32 tensors `accepted_counts[B]`, `active_widths[B]` and
  `accepted_ids[B, W]`. Each request reserves W tokens, including
  W - 1 proposals. For BS5 and DSpark5, B is 5 and W is 6.
- Set `stop_before` to an exclusive output bound safe for every request.
  Include the first token. For a 128-token output cap and 128 writable KV
  positions with five reserved for lookahead, use `min(128, 128 - 5 + 1)`.
  vLLM already includes outstanding placeholders in its output counts.

## Worker integration

Construct the delegate once per fixed interval. Route the worker's
`execute_model`, `sample_tokens` and `take_draft_token_ids` methods to the
delegate during that interval. For example, the following shows the call
order when two consecutive scheduler outputs are available.

```python
from v41_batch_replay import PipelinedWorker

window = PipelinedWorker(graph, values, request_ids, stop_before=124, group=cpu_group)
try:
    window.execute_model(batch_0)
    first = window.sample_tokens()
    window.execute_model(batch_1)
    second = window.sample_tokens()
    result_0 = first.get_output()
    result_1 = second.get_output()
    window.close()
except BaseException:
    window.close(abort=True)
    raise
```

In the engine, return each deferred sample directly to the executor.
EngineCore collects the oldest result when its batch queue fills. Each
replay queues three nonblocking copies into one of two pinned slots and
records an event after the copies. The next replay can overwrite the
device outputs in stream order. Collecting the first result waits only
for its event and copies the accepted prefixes into independent Python
lists. Step 2 can then reuse slot 0 while step 1 remains outstanding.

Stop new submissions and drain the queue before closing normally. An
admission failure on any rank prevents that step from launching. After
an exception, the owner must coordinate shutdown across ranks and abort
the window before releasing storage. Abort fences local stream work,
including partial copies. It cannot roll back device state or recover a
lost peer. Rebuild the affected state before starting another interval.

## Host validation

Run the following from the repository root with PyTorch installed.

```sh
python .github/scripts/deepseek-v4-flash-dspark-vllm-kernel/validate_v41_batch_replay.py
```

The CPU tests defer stream commands until an event wait and simulate
peer votes and the vLLM output types. They check submission order, slot
lifetimes, output contents and rejection paths. A device trace is needed
to measure overlap on a particular graph and executor.
