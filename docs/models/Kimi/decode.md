# K3.1 MegaKDA verification

[Decode](../../../models/Kimi/decode.py) runs all projections, the
causal convolution, the eight-position recurrence, RMSNorm and output
gating in one mixed Cube and Vector kernel. See the [KDA setup](index.md)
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
operator with larger gathered batches. One compiled graph accepts integer
`R` from 1 through 32. It sizes the scratch ring from the batch
dimension at run time, with space for at most 128 gathered requests.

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
two 256-row tiles per wave on 32 Cube workers when `R` exceeds 16.
For 8 to 16 requests per rank it pairs 128-row waves when their count,
`ceil(R / 2)`, is even. A complete tall wave covers 64 gathered requests.
Other shapes and smaller grids use 128-row tiles. The L1 prefetch
from the second tall wave requires a complete third wave.
The two scratch regions alternate between producers
and consumers, with at most 1024 rows in total.

A partial wave on the 256-row grid has 128, 256 or 384 rows. Its last
128-row tile, if present, keeps the 1024-row scratch pitch. The input
workers carry L1 panels only between complete waves. Vector prefetch
and state addressing use the exact request count.

When one input tile overlaps two earlier Wo tiles on a full grid,
the ratio of row counts determines the column partition. With
equal height, each 768-column projection uses three strips of 160
columns and two of 144. Five workers handle each Wo tile, with
at most twelve output strips each. A half-height input uses four
192-column strips per projection. Each earlier Wo tile then has
seven workers and each worker handles eight output strips.
Each of the final two input workers shares the same X rows
between the decay and beta projections and computes half of the
live rows. Both workers round the bottleneck once to BF16.
The Wo workers retain their activation rows in L1 while
projecting contiguous strips of 128 columns.

Cube prepares the input for one wave while it projects the gated
output from two waves earlier. Vector consumes the intervening wave.

For `R = 1`, 14 pairs of Cube jobs split the K dimension of QKV and
the gate into two contiguous intervals of 3584. Ten pairs own 208 QKV
columns each, one owns 224, and three own 256 gate columns each. Each
of the last four jobs shares 32 activation rows between decay and beta.
The assignments stay fixed when a smaller allocation runs multiple
jobs per worker.

Each pair writes two disjoint FP32 partials. The first goes to scratch
and the second uses space in the output buffer before its final write.
For this shape Vector can prefetch two checkpoints per worker during
the input projections. After the producer barrier, exactly one Vector
worker per request and head adds the lower and upper K contributions
in that order. The gate is rounded to BF16 once after the sum. The
convolution adds the two FP32 QKV partials as it reads each tap.
Splitting K changes the FP32 reduction order relative to a single
accumulation. Repeated execution for fixed inputs and state uses
the same reduction order.

On the full grid the first 64 request-head pairs finish all six heads
for ten requests. Cube projects these 80 rows while Vector finishes
the last 32 pairs. The second QKV partial still occupies the output
buffer, so each Cube worker holds its first tile in the upper half of
L0C until the next barrier. It can then publish that tile and compute
the remaining 48 rows in the lower half. Each 128-column activation
transfer feeds two 64-column matrix multiplications.

For 256-row startup waves on 32 cores, 21 workers project QKV, seven
project the gate and two each handle decay and beta. When the next
wave has the same assignment, the QKV and gate workers stage the
first four K panels of inputs and weights in L1. Short tiles use
one 256-wide weight read per two 128-wide activation reads.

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
weight panels across row tiles. Input weights for the two K intervals
bypass L2. Output weights bypass L2 when all their uses fit in the
output-only stages. Repeated input activations keep normal caching.
Smaller grids process multiple projection jobs with a stride equal
to the worker count.

For a final complete 512-row wave, Vector first computes 256 request-head
pairs. This completes all six heads for 42 requests, plus four heads
of the next request. Cube can now project 40 complete requests as two
160-row tiles while Vector finishes the 128 outstanding heads. The
last 192 rows wait for all their heads to finish. At `R = 2` on the
full grid, Vector publishes 128 request-head pairs first. Cube projects
160 rows while Vector finishes the remaining 64 pairs, then projects
the last 96 rows.

For each request and head, Vector computes all eight key and query
products with the incoming checkpoint. Two lower triangular matrices
describe how earlier updates affect each later position. An eight-step
forward substitution then yields the updates and outputs without
writing a full state matrix for each draft. All intermediate state
products and the solve use FP32. Vector reuses four checkpoint rows at
a time. Normalization and substitution write FP16 replay copies of
keys and updates directly, keeping their FP32 values for computation.
The caller receives these copies and the FP32 decay factors.

The solve explicitly unrolls its two 64-channel halves. This keeps
the coefficient broadcasts local to each half and avoids exceeding
the Vector function stack during compilation. Both halves visit the
eight positions in the same order.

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

The [default PyPTO entry](index.md#verify-entry-points) runs the
Golden harness. To test the standalone launcher with the same checks,
build the library and generate a CPU fixture for each desired `R`.

```bash
bash models/Kimi/build.sh decode
python -m models.Kimi.decode --requests-per-rank 1 --save-data build_output/Kimi/decode.pt
```

Run inside a single-device A5 allocation with the assigned device index.

```bash
TASK_QUEUE_ENABLE=0 python -m models.Kimi.decode --device "$TASK_DEVICE" \
    --library build_output/Kimi/decode.so --golden-data build_output/Kimi/decode.pt \
    --save-result build_output/Kimi/result.pt
```

After releasing the device, compare on the host.

```bash
python -m models.Kimi.decode --golden-data build_output/Kimi/decode.pt \
    --check-result build_output/Kimi/result.pt
```

The check compares output, convolution history and all three replay
buffers. The FP16 update record is checked in FP32 with absolute
tolerance 1e-5 and relative tolerance 0.005. The checkpoint and
unassigned slots must match exactly. Choose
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
