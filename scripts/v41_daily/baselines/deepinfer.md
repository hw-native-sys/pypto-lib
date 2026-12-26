# DeepInfer decode references

[Published values](deepinfer.csv) · [Host returns](deepinfer-host.csv) · [Device events](deepinfer-device.csv) · [Versions and KV identity](deepinfer.json)

The two columns come from separate captures of the same DeepSeek V4.1 Flash workload.
Both use DeepInfer `68f0edbe` with the Ascend adaptation on eight Ascend 950DT cards.
Physical EP8 represents EP64 by matching local expert counts. The 40 main layers
use seven slots per card and the three draft layers use three. Static EPLB and
balanced routing stay enabled. Each rank replays its own 128K Serving snapshot
with separate KV pages for each request. Batch size is per card. Every step
verifies four rows per request and the controlled acceptance plan averages 3.5 tokens.

## Host, December 25, 2026

The Ascend run enables DeepInfer's native zero-overhead scheduling (ZOS)
for the completion engine. Each group starts from the restored 128K
snapshot with preassigned KV pages, state IDs and MTP slots. The native
scheduler and worker handle all 13 steps. The acceptance mask follows
each request ID across row permutations. Accepted drafts come from the
live inputs and the last token comes from the model.

After the first step, the worker submits each new forward pass before
returning the previous result. The worker uses device-side remapping,
length correction and token gathering. The last result comes from
`flush_inflight_reqs()`. Timings include scheduling, input preparation,
the graph launches, result waits, post-processing and the request state
update. A barrier precedes each group. Full payload checks run in an
independent validation replay per batch. Each timed replay restores the
same KV snapshot. Subsequent checks cover the returned IDs, acceptance,
final positions and routing. The CPU admission helper binds the loaded
blocks to already active requests before scheduling. The native
`Scheduler.schedule` and `Worker.execute_model_step` handle the entire
measured loop with `DEEPINFER_ZERO_OVERHEAD_SCHEDULING=1` and no forced
clock or added pauses.

The [raw Host samples](deepinfer-host.csv) use a common monotonic origin
for the eight ranks of one group. Each row contains the time immediately
after the forward replay call for each rank (`rN_forward_ns`) and its
Host result time after accepting tokens (`rN_ns`). These submission
times verify Host ordering. They do not measure chip execution times.

1. For each step take the latest of the eight Host results. Steps −2,
   −1 and 0 are the warmups. Verify that each rank submitted the next
   forward before returning the previous result for all 12 transitions.
2. Subtract the step 0 return from the step 10 return and divide by
   10,000,000 for milliseconds per step. The final drain is included.
3. Use the median of three group means. The auxiliary
   `host_interval_p50_ms` is the median of the three within-group
   interval medians.

The previous December 24 reference used a serial replay with per-step
barriers and validation. Changes from that result include both scheduling
and benchmark overhead. These times cover steady decode on the Host,
excluding initial model loading and KV restoration.

### Matched scheduling control

The same runner also executed the six cases with ZOS disabled in a
separate eight-card allocation. The `serial_` columns in the Host CSV
use the control replay's own origin. Each row below compares the
medians of three ten-step means.

| Batch per card | ZOS off (ms) | ZOS on (ms) | Time reduction |
|---:|---:|---:|---:|
| 8 | 14.5926 | 12.3038 | 15.68% |
| 16 | 16.6698 | 13.1583 | 21.06% |
| 32 | 19.0235 | 16.5102 | 13.21% |
| 64 | 27.7026 | 24.5864 | 11.25% |
| 128 | 45.0746 | 44.2069 | 1.93% |
| 256 | 82.8383 | 82.2429 | 0.72% |

The modes start with identical snapshots, model weights and acceptance
plans. Native scheduling can order requests differently after the first
step. Balanced dispatch assigns experts by physical row, so generated
IDs can diverge across modes. Within each mode, sampled and draft IDs
match its independent validation replay for every rank and step.
B256 group means overlap across modes. The measured difference there
is small relative to the run-to-run variation.

## Device, December 22, 2026

Device retains the original frozen NPU Event timings in milliseconds. Each event
pair spans the main graph, sampling, verification and DFlash, including gaps
between graphs. Input assembly, the preceding barrier and Host post-processing
fall outside that interval. The December 25 replay supplies only the Host column.

The Device CSV contains ten measured steps after three warmups for each trial.
Groups 1–3 cover every batch. Groups 4–9 cover batches 8–64 with CPU affinity
and cyclic garbage collection paused during replay. For each group, compute the
median of the ten samples on each rank and take the smallest rank median. The
historical selection uses the lowest such value across complete groups for the
batch. The `device_group` column identifies the selected trial. Group numbers
are local to each capture.

The two capture dates, timing boundaries and selection rules differ. Subtracting
Device from Host would not isolate Host overhead.
