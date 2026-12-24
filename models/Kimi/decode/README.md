# K3.1 MegaKDA verification

[Decode](../decode.py) runs all projections, the
causal convolution, the eight-position recurrence, RMSNorm and output
gating in one mixed Cube and Vector kernel. See the [KDA setup](../README.md)
for device and build requirements.

## Workload

This is the main model's Verify step for DSpark with `next_n=7` and
ReplaySSM. Each active request normally has one anchor token and seven
drafts. Regardless of how many drafts were accepted in the previous
round, the kernel computes all eight positions and writes all eight
replay records.
The DSpark proposal model, Commit, AllGather and ReduceScatter are outside
this kernel.

Let `R` be requests per rank before gathering and `B = 16 * R` be
requests presented to one MegaKDA call. The default K3.1 32-device deployment
with two attention DP groups uses `R = 1`. The other cases measure the
operator with larger gathered batches. A single binary handles integer
`R` from 1 through 32.

| Requests per rank | Gathered requests | Rows per projection |
| --- | --- | --- |
| 1 | 16 | 128 |
| 2 | 32 | 256 |
| 4 | 64 | 512 |
| 8 | 128 | 1024 |
| 16 | 256 | 2048 |
| 32 | 512 | 4096 |

## Kernel schedule

A single mixed kernel selects the tile height at run time. It uses
two 256-row tiles per wave when 32 Cube workers are available and
`R` is at least eight and divisible by four. Each of these waves covers
64 gathered requests. Other shapes and smaller grids use 128-row tiles.
The two scratch regions alternate between producers and consumers,
with at most 1024 rows in total.

Cube prepares the input for one wave while it projects the gated
output from two waves earlier. Vector consumes the intervening wave.
Before an output is available, the 128-row path on 32 cores dedicates
21 workers to QKV, seven to the gate, and two each to decay and beta.
When the input wave has only 128 rows, two successive 128-wide
activation reads share one weight transfer of depth 256. Five L1
slots hold activations and three hold weights. This halves the weight
transfer count without changing the MMAD accumulation order.

Each initial 256-row tile uses 16 workers. Eleven workers handle
208 QKV columns each, and four compute 192 gate columns each. The
remaining worker shares one activation read across decay A, beta
and the last 16 columns of QKV. FIX keeps QKV in FP32, writes the
rounded bottleneck to L1 for decay B, and stores beta in the workspace.

On a 512-row wave, adjacent input workers handle the same weight panel
with different row groups. When the next wave keeps the same assignment,
a worker can load its first three 128-column K panels of input and
weights into L1 as the previous matching slots become free. At the
transition to the steady schedule, the 24 QKV and gate workers keep
their row assignments. They reuse the first three activation panels
but load fresh weights for their new columns. Within the timed kernel,
idle Vector workers also read the first 2048 columns of the following
input wave to warm the cache. This read uses the second UB region.

In a full steady wave on 32 Cube workers, the narrow projection
worker also produces two output tiles of width 128 per row group.
Three additional workers each produce 18 tiles for that group.
During the output-only phases, 28 workers reuse their 256-column
weight panels across row tiles. Smaller grids can process multiple
projection jobs with a stride equal to the worker count.

For the final 512-row wave, Vector first computes 256 request-head
pairs. This completes all six heads for 42 requests, plus four heads
of the next request. Cube can now project 40 complete requests as two
160-row tiles while Vector finishes the 128 outstanding heads. The
last 192 rows wait for all their heads to finish.

For each request and head, Vector computes all eight key and query
products with the incoming checkpoint. Two lower triangular matrices
describe how earlier updates affect each later position. An eight-step
forward substitution then yields the updates and outputs without
writing a full state matrix for each draft. All intermediate state
products and the solve use FP32. Vector reuses four checkpoint rows at
a time. Normalization and substitution write FP16 replay copies of
keys and updates directly, keeping their FP32 values for computation.
The caller receives these copies and the FP32 decay factors.

## State ownership

- The first call after Prefill uses one real token and seven placeholders.
  The caller selects the Prefill convolution tail with a count of eight
  and commits zero previous records. Only the first input advances the
  checkpoint on the following call.
- During steady-state decoding, DSpark proposes seven drafts. If the
  target model accepts the first `k`, the caller commits the records for
  the current anchor and those `k` drafts before the next verification.
  The replacement or bonus token becomes the next anchor.
- Inactive requests can share a batch with live requests. The caller
  tracks the validity of the previous replay window separately from
  the current convolution slot.
- `verify` receives gathered BF16 `[B,8,7168]` and returns the BF16 local
  output of the same shape. Pack static output-major weights once with
  `pack_weights`. Allocate private BF16 scratch using `scratch_shape(B)`.
- The FP32 `[B,6,128,128]` checkpoint is read-only. The caller commits
  the previous step before verification. Verification always replaces
  the entire `[B,8,6,128]` replay window with FP16 updates and keys and
  FP32 decay factors.
- The BF16 convolution pool has shape `[B+1,10,2304]`. The caller supplies
  two INT32 vectors of length `B`. Nonzero slot IDs must be unique and in
  `1..B`. Slot zero denotes a padded request. Counts in `0..8` select a
  three-row history starting at `max(count-1, 0)`. The kernel writes two
  retained rows and eight new projections to each live slot. Slot zero
  and unassigned slots remain unchanged.

## Precision check

Generate a fixture on the CPU with the independent, unpacked Torch
reference. Run the second command below for each desired value of `R`.
The final command runs inside a single-device allocation with the
assigned device index in `TASK_DEVICE`.

```bash
bash models/Kimi/build.sh decode
python -m models.Kimi.decode --requests-per-rank 1 --save-data build_output/Kimi/decode.pt
TASK_QUEUE_ENABLE=0 python -m models.Kimi.decode --device "$TASK_DEVICE" --library build_output/Kimi/decode.so --golden-data build_output/Kimi/decode.pt
```

The check compares output, convolution history and all three replay
buffers. It checks the checkpoint and unassigned slots exactly. Choose
the scenario when generating the fixture. The fixtures use synthetic
hidden states and model the KDA metadata for each case. Use `--seed` to
vary the data. The default `--norm-eps 1e-6` follows the main model's
configuration default. Use the checkpoint's `rms_norm_eps` and
`gate_lower_bound` when calling `verify` in a model.

| Scenario | Active requests | Convolution counts |
| --- | --- | --- |
| `--scenario verify` (default) | All | Cycle through 1 to 8, including the current token |
| `--scenario first` | All | 8, selecting the three-row Prefill tail |
| `--scenario padded` | Shuffled live slots and inactive requests | Cycle through 0 to 8 |
