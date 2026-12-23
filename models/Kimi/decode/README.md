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

A single mixed kernel selects the tile height from the number of
requests and the physical worker count. A wave has two tiles. With 32
Cube workers, at least 16 requests per rank and a multiple of four
requests per rank, each tile spans 256 rows. This processes 64 gathered
requests in one wave. Other cases use 128 rows per tile and handle
up to 32 gathered requests in one wave.

Cube prepares the input for one wave and projects the gated output
from two waves earlier. Vector consumes the intervening wave. The two
scratch regions alternate across these handoffs. `scratch_shape` allows
up to 1024 rows for both regions together.

Before the first output, the 128-row path on 32 cores dedicates 21
workers to QKV, seven to the gate, and two each to decay and beta.
With one tile, seven workers process six 112-column strips and a final
96-column strip. With two tiles, the first six workers split the rows
and each processes 224 columns.

The 256-row path and steady waves share each activation panel between
decay A and beta. FIX writes beta to the workspace and the BF16
bottleneck to L1 for the expansion. In a full steady wave on 32 cores,
the bottleneck worker takes one output tile after the expansion. Three
other workers take nine tiles each. The final two waves keep output
weights resident in L1. Smaller grids distribute jobs by worker stride.

For each request and head, Vector computes all eight key and query
products with the incoming checkpoint. Two lower triangular matrices
describe how earlier updates affect each later position. An eight-step
forward substitution then yields the updates and outputs without
writing a full state matrix for each draft. All intermediate state
products and the solve use FP32. The caller receives FP16 replay updates
and keys and FP32 decay factors.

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
