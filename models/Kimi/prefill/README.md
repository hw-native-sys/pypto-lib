# K3.1 KDA prefill

[Prefill](../prefill.py) evaluates one nonempty TND shard on one
Ascend 950. One binary handles sequence lengths from 1 through 51200.
The 102400-token deployment with context parallelism of two uses 51200
local tokens per rank. The shard already contains the gathered hidden
rows for TP16. Each rank projects six local heads.

Pass only the live rows. For a contiguous allocation with extra capacity,
pass `x[:tokens]`. All rows in the supplied view update the convolution
history and the recurrent state, including rows whose values are zero.

## Operator boundary

1. `project_inputs` consumes BF16 `[T,7168]` and packed [weights](../utils.py).
   It computes the output gate, QKV, two decay projections and beta.
   On short inputs the first decay projection and beta occupy separate
   column strips. Longer inputs share one activation read and combine
   the two weight panels in L1. FIX writes just the six live beta columns.
   The causal convolution reads three preceding BF16 QKV rows of width 2304
   and returns three rows for the next shard. Supply zeros at the start
   of a sequence.
2. [`preprocess`](../cp.py) produces two FP32 state summaries and six
   chunk tensors. Chunks span 64 tokens with padding for a final partial
   chunk. The caller can exchange the summaries at this point.
3. `main_scan` reads the externally computed prefix state, emits BF16
   attention and returns the final FP32 state. All states use value rows
   and key columns in a tensor of shape `[1,6,128,128]`.
4. `project_output` applies per-head RMSNorm and sigmoid gating before
   the local BF16 output projection. The caller owns ReduceScatter.

The single-rank `prefill` entry accepts the three preceding rows and
a local initial state. Its five outputs are the local projection, the
three new convolution rows, the final state, the transition matrix and
the additive state term. The incoming tensors stay unchanged.

The host selects projection tiles using the number of available workers,
the number of rounds of tiles and the compute and transfer cost of each
tile. This allows short sequences and long CP shards to share a binary.
The Q and K Vector workers form a stacked K then Q tile. Cube returns
KK to the Q worker for triangular solve and QK to the K worker for masking.
The solve starts with four rows. A full chunk adds twelve groups of
five. A partial chunk stops at the first group boundary covering its
live rows. For example, eight live rows need nine solved rows. The
extra row has zero beta and the other 55 packed rows are cleared for
Cube. Every accumulator consumes history in increasing order. The
next tile can start while Cube writes U and W for the current tile.
Only reuse of the first shared L1 panel waits for that write.

The convolution rotates through five 92-row DMA slots. Within each
slot it uses four overlapping windows from seven consecutive
samples. Each group carries the final three inputs into the next group.
The remaining one to three rows use the same four taps in order.

Normalization reduces each row to one FP32 square sum in UB. A vector
of 64 independent sums shares one FP32 square root and division
instruction pair. Q and K use the sum plus epsilon. The output gate
divides the sum by the head dimension before adding epsilon. It rotates
through five 64-row slots with one vector of inverse scales per tile.
Unused lanes start at zero. Each live row reads its own inverse scale.
The row reduction order and the BF16 rounding points stay fixed.

The scan partitions each of six heads into four 32-row chains. The
summary has two independent components per head, each with two 64-row
chains. Both grids therefore have 24 independent work items. When the
device exposes fewer core pairs, the host launches disjoint ranges on
the same stream. Each mixed block processes one whole chain. The
32-core configuration still uses a single launch per scan.

## Context-parallel interface

For state `S`, one shard represents the affine map
`S @ transition + extension`. The six other tensors have these shapes
for `C = ceil(T / 64)`.

| Tensors | Shape | Type |
| --- | --- | --- |
| End-of-chunk decay | `[1,6,C,128]` | FP32 |
| Scaled queries, restored keys, U, W | `[T,6,128]` | BF16 |
| Causal QK with its diagonal | `[1,6,C,64,64]` | BF16 |

The scan converts its carry to BF16 at chunk boundaries. For each
chunk it rounds `U + W @ S.T` to BF16, then uses the corrected values
both for the output and for the FP32 state update. Cube accumulates
`I @ U` into the FP32 product before FIX rounds the result and sends it
directly to L1. The identity is loaded into L0A once per chain. The linear
part of the summary has no additive input and skips this multiply.

## Precision check

Follow the [build and runtime setup](../README.md). Generate a case
once on the CPU and run the final command inside a single-device
allocation with the assigned device index in `TASK_DEVICE`.

```bash
bash models/Kimi/build.sh prefill
python -m models.Kimi.prefill --tokens 129 --save-data build_output/Kimi/prefill.pt
TASK_QUEUE_ENABLE=0 python -m models.Kimi.prefill --device "$TASK_DEVICE" \
    --library build_output/Kimi/prefill.so --golden-data build_output/Kimi/prefill.pt
```

The default case covers two complete chunks and a one-token tail.
Use `--tokens 385` to check decay writeback when workers process more
than one chunk. On a 32-worker device, the six heads of the final
one-token chunk reuse workers that processed a full chunk.
Use `--tokens 65 --lower-bound -0.1` at generation time to keep a
measurable contribution from the prefix across the chunk boundary.
The independent Torch reference uses a triangular solve. Validation
checks the projection and convolution outputs, all eight preprocessing
outputs, the scan fed with device intermediates, the local projection and
the caller-owned input states.
