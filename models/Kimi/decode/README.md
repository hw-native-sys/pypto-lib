# K3.1 MegaKDA verification

[Decode](../decode.py) runs all projections, the
causal convolution, the eight-position recurrence, RMSNorm and output
gating in one mixed Cube and Vector kernel. See the [KDA setup](../README.md)
for device and build requirements.

## Workload

Let `R` be requests per rank before gathering and `B = 16 * R` be
requests presented to one MegaKDA call. Each request has one current
token and seven draft positions. The default K3.1 32-device deployment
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

## State ownership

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
buffers. It checks the checkpoint and unassigned slots exactly. The
default fixture includes null slots, shuffled live slots and a mixture
of accepted counts. Use `--seed` to change the input distribution sample.
