# Kimi K3.1 first KDA and Dense sublayers

This two-device entry covers the attention and Dense parts of the
first layer. The caller supplies normalized BF16 [S, 7168] inputs at
both boundaries. It consumes each delta in its own attention residual
implementation. No residual update or post-attention normalization is
approximated in this component.

## Interfaces

`kda.KdaAttention` runs attention independently of the FFN. The
`layer.FirstLayer` subclass adds the Dense entry.

* `prefill` gathers S rows per logical TP16 rank for one equally split
  CP2 prompt. The context ranks exchange the preceding three projected
  QKV rows before convolution, the FP32 affine maps before the main scan,
  and the final states. The state layout is [Dv, Dk]. The returned delta
  is local after ReduceScatter. For 102400 tokens, S is 3200.
* `make_cache` reserves the gathered Decode batch. Use `seed_request`
  to install the FP32 checkpoint and three BF16 QKV history rows.
  The caller owns request placement. At first Verify, a convolution
  count of eight reads rows 7 through 9 of the ten-row pool. A replay
  count of zero leaves the checkpoint intact.
* `decode` runs a single fused AllGather and ReplaySSM Commit kernel,
  then MegaKDA Verify and TP16 ReduceScatter. The same kernel serves
  all 1 to 32 requests per rank at DSpark next_n=7. The local input
  has S = 8R rows, the gathered controls have 16R entries, and the
  returned delta has S rows. Use distinct live convolution slots, zero
  for padding and counts in [0, 8]. The replay count describes the
  previous record, even when a row just became inactive. Verify reads
  the updated FP32 checkpoint and replaces the eight records.
* `FirstLayer.dense` takes a separately normalized input of 1 to 3200
  rows per rank. One mixed kernel runs TP8 AllGather, Gate/Up, SiTU,
  Down and ReduceScatter. The same entry serves Decode and Prefill.
  `dense.Dense` exposes this computation without loading KDA.

The same physical pair represents CP2 and the folded TP groups in
sequence. It exercises real transfers of the logical payload to a
single peer. Repeated slices and the physical link cannot reproduce
a distributed TP16 mesh. Component timings should be reported
separately until the residual interface is connected.

## First-layer Dense weights

Use the Kimi projection packer from #2374. Each TP8 shard has 4224
intermediate channels. Supply contiguous [K, N] matrices. Gate occupies
the first 4224 output columns and Up occupies the remaining 4224.

| Projection | BF16 or E4M3 weight | E8M0 scale for MXFP8 |
|---|---|---|
| Gate/Up | [7168, 8448] | [112, 8448, 2] |
| Down | [4224, 7168] | [66, 7168, 2] |

Each scale pair covers two consecutive groups of 32 input channels.
The packer accepts [K/64, N, 2] and [N, K/64, 2], as E8M0 or uint8.
Pass `None` for each BF16 matrix. Gate/Up and Down can independently
use either precision. The packer reads logical TorchNPU NZ weights
and forms 128-column NZ panels for Cube once at load time.

```python
from models.Kimi.kda_dense.dense import Dense
from models.Kimi.megamoe.layer import FeedForward, pack_projection

weights = FeedForward(pack_projection(gate_up, gate_scale), pack_projection(down, down_scale))
dense = Dense(pair)
delta = dense(normalized, weights)
```

In this example all tensors are on the pair's device. CPU packing is
also supported. Move all packed data and scales to the device before
calling Dense. Keep the pair, projections and graph inputs alive for
all replays. Use the same weight shapes, dtypes, row count and call
order on both ranks. Each rank supplies its own weight values.

Cube sends paired BF16 Gate and Up panels straight to AIV1 through UB.
AIV1 applies SiTU and rounds both branches to BF16 before multiplying.
For MXFP8 Down it also quantizes the result. The 4224 input channels
use 16 full 256-channel MX reads and a separate 128-channel read.
BF16 Down uses 33 reads of 128 channels. No weight or scale padding
is required. The reduction adds the local and seven peer contributions
in FP32 and rounds the final delta to BF16.

The kernel chooses tiles separately for the two GEMMs using the live
row count and the available Cubes. Gate/Up has 33 pairs of 128-column
panels. Down has 28 tiles of 256 columns. If at least two Cubes can
share each remaining tile in the last wave, they split its rows.
Gate/Up can also split both branches into matching 32- or 64-column
stripes. Each output retains the full K reduction in its original order.

For example, 32 local rows produce 256 gathered rows. With 32 Cubes,
the first wave handles 32 Gate/Up pairs. Sixteen Cubes share the last
pair, each handling 64 rows and 32 columns from each branch. Down
covers the same rows in a single wave of 28 tiles.

AIV0 sends disjoint ranges across the available UB_CTP channels.
With MXFP8 Gate/Up, each rank quantizes its input once before transfer
and sends the scale bytes alongside the data. On long inputs, the
kernel alternates between two buffers of up to 512 local rows each.
It returns the preceding block during Gate/Up and gathers the next
block while computing Down. The peer window must fit seven BF16
slices. A 64 MiB window covers the maximum block.

## KDA execution and ownership

The communication workers submit nonblocking writes into the remote
registered gather buffer. The other workers copy the local block. All
workers update disjoint rows of the checkpoint. Each row follows the
accepted tokens in chronological order with FP16 U and K, FP32 decay
and FP32 accumulation. The kernel must finish both directions of the
transfer and all state stores before Verify reads either result.

For a physical TP16 group, `kda.DistributedKdaAttention` takes an explicit
`tp.groups.AttentionGroups` and uses the existing HCCL collectives.
This interface runs Commit separately and requires a real 16-rank group.
Only the two-device harness uses the fused communication kernel.

## Running

This draft consumes Decode #2355, Prefill #2356, TP #2371 and the
packing and device headers from #2374. Attention alone needs the first
three. Standalone Dense needs only #2371 and #2374.
Use a combined source tree or place the checkout roots in `PYTHONPATH`.
For separate roots, set
`KIMI_DECODE_DIR` to the Decode checkout's `models/Kimi` directory,
`KIMI_TP_DIR` to the TP checkout's `models/Kimi/tp` directory and
`KIMI_MOE_DIR` to the `models/Kimi/megamoe` directory from #2374.
Export a common absolute `PYPTO_PROG_BUILD_DIR`. Use the Simpler A5
onboard runtime and the torch_npu environment described by the TP entry.

```bash
bash models/Kimi/build.sh decode
bash models/Kimi/build.sh prefill
bash models/Kimi/tp/build.sh
bash models/Kimi/kda_dense/build.sh
bash models/Kimi/kda_dense/build_dense.sh
```

Use the following commands within a two-device allocation. The
attention-only entry works without the Dense build or #2374.

```bash
export TASK_QUEUE_ENABLE=0
python -m models.Kimi.kda_dense.validate --device "$TASK_DEVICE" --attention-only

# Include the separate Dense boundary.
python -m models.Kimi.kda_dense.validate --device "$TASK_DEVICE"
```

Validation compares a short final Prefill chunk and four consecutive
replays of one Decode graph with Torch references. Inputs and acceptance
counts change across steps, including first Verify, mixed acceptance,
padding, full acceptance and one accepted token. The default mode also
checks the Dense output. Add `--rounds 100 --output FILE` for independent
component timings. Decode timing includes Commit, AllGather, Verify and
ReduceScatter.

### Validate Dense independently

Build the TP library and `first_dense.so` with the TP and Dense build
scripts above. Prepare the inputs, packed weights and CPU reference
before requesting devices. The default case uses eight local rows.

```bash
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
python -m models.Kimi.kda_dense.validate --prepare-dense "$DATA" --rows 8 16 24 32 40 64 96 128 192 256 3200
```

Inside one two-device allocation, run only the BF16 and MXFP8 Dense
cases. Omit `--rounds` and `--output` for a single eager call per case.

```bash
export TASK_QUEUE_ENABLE=0
python -m models.Kimi.kda_dense.validate --dense-only "$DATA" --device "$TASK_DEVICE" \
    --rounds 100 --output "$DATA/timings.json"
```

After releasing the devices, check both ranks on CPU.

```bash
python -m models.Kimi.kda_dense.validate --check-dense "$DATA"
```

The checker requires relative L2 error below 1% for every saved output.
It also checks the original eight-row BF16 case with `rtol=0.02` and
`atol=0.002`. When timing is enabled the replay must match the eager
output bit for bit. Device events cover the complete Dense launch.
Timings use the median of each round's slower rank after ten warmups.
