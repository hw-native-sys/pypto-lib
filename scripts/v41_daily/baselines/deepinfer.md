# DeepInfer decode references

[Published values](deepinfer.csv) · [Host returns](deepinfer-host.csv) · [Device events](deepinfer-device.csv) · [Versions and KV identity](deepinfer.json)

The two columns come from separate captures of the same DeepSeek V4.1 Flash workload.
Both use DeepInfer `68f0edbe` with the Ascend adaptation on eight Ascend 950DT cards.
Physical EP8 represents EP64 by matching local expert counts. The 40 main layers
use seven slots per card and the three draft layers use three. Static EPLB and
balanced routing stay enabled. Each rank replays its own 128K Serving snapshot
with separate KV pages for each request. Batch size is per card. Every step
verifies four rows per request and the controlled acceptance plan averages 3.5 tokens.

## Host, December 24, 2026

Each of the three unpaced replays per batch restores the input and KV state,
warms up for three steps and measures ten consecutive steps. The original
December 22 records lacked the return timestamps needed for this metric.

The Host CSV records relative monotonic nanoseconds for each rank, with a common
origin within each replay. Steps −2, −1 and 0 are warmups. A rank records its
return after native post-processing, with the sampled, accepted and draft IDs
and acceptance counts available on the Host, before validating the result.

1. Take the latest of the eight returns at each step, including step 0.
2. Subtract the step 0 return from the step 10 return and divide by 10,000,000
   to obtain milliseconds per step.
3. Take the median of the three replay means. The `host_group` column identifies
   that replay. For the separate `host_interval_p50_ms` statistic, take each
   replay's median of ten adjacent return intervals, then the median across replays.

The span includes intermediate checks, request preparation, synchronization,
dispatch, execution and return. It excludes setup, KV restoration and checks after
the last return. This measures replay throughput with Host work included.
It does not measure client request latency.

## Device, December 22, 2026

Device retains the original frozen NPU Event timings in milliseconds. Each event
pair spans the main graph, sampling, verification and DFlash, including gaps
between graphs. Input assembly, the preceding barrier and Host post-processing
fall outside that interval. The December 24 replay supplies only the Host column.

The Device CSV contains ten measured steps after three warmups for each trial.
Groups 1–3 cover every batch. Groups 4–9 cover batches 8–64 with CPU affinity
and cyclic garbage collection paused during replay. For each group, compute the
median of the ten samples on each rank and take the smallest rank median. The
historical selection uses the lowest such value across complete groups for the
batch. The `device_group` column identifies the selected trial. Group numbers
are local to each capture.

The two capture dates, timing boundaries and selection rules differ. Subtracting
Device from Host would not isolate Host overhead.
