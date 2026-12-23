# K3.1 KDA prefill

[Prefill](../prefill.py) evaluates one nonempty TND shard on one
Ascend 950. One binary handles sequence lengths from 1 through 51200.
The 102400-token deployment with context parallelism of two uses 51200
local tokens per rank. The shard already contains the gathered hidden
rows for TP16. Each rank projects six local heads.

## Operator boundary

1. `project_inputs` consumes BF16 `[T,7168]` and packed [weights](../utils.py).
   It computes the output gate, QKV, two decay projections and beta.
   The first decay projection and beta share one read of the input.
   Their weights remain separate. The kernel combines both panels in L1
   and writes the two results separately. The causal convolution reads three preceding BF16 QKV rows of width 2304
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
The preprocessing kernel fetches the next head or chunk while it solves
the current chunk. The scan starts the next state update before writing
the current output.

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
both for the output and for the FP32 state update.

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
Use `--tokens 65 --lower-bound -0.1` at generation time to keep a
measurable contribution from the prefix across the chunk boundary.
The independent Torch reference uses a triangular solve. Validation
checks the projection and convolution outputs, all eight preprocessing
outputs, the scan fed with device intermediates, the local projection and
the caller-owned input states.
