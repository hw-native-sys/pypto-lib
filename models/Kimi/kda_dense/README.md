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
* `FirstLayer.dense` takes a separately supplied normalized input.
  It uses TP8 AllGather, gate/up, SiTU, down and ReduceScatter. Each
  shard has 4224 intermediate channels. The checkpoint conversion
  supports BF16 and MXFP8 linear weights.

The same physical pair represents CP2 and the folded TP groups in
sequence. It exercises real transfers of the logical payload to a
single peer. Repeated slices and the physical link cannot reproduce
a distributed TP16 mesh. Component timings should be reported
separately until the residual interface is connected.

## Execution and ownership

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
shared FFN utilities from #2374. Attention alone needs the first three.
Use a combined source tree or place the checkout roots in `PYTHONPATH`.
For separate roots, set
`KIMI_DECODE_DIR` to the Decode checkout's `models/Kimi` directory
and `KIMI_TP_DIR` to the TP checkout's `models/Kimi/tp` directory.
Export a common absolute `PYPTO_PROG_BUILD_DIR`. Use the Simpler A5
onboard runtime and the torch_npu environment described by the TP entry.

```bash
bash models/Kimi/build.sh decode
bash models/Kimi/build.sh prefill
bash models/Kimi/tp/build.sh
bash models/Kimi/kda_dense/build.sh
export TASK_QUEUE_ENABLE=0
python -m models.Kimi.kda_dense.validate --device "$TASK_DEVICE" --attention-only

# Include the separate Dense boundary.
bash models/Kimi/megamoe/build.sh
python -m models.Kimi.kda_dense.validate --device "$TASK_DEVICE"
```

Validation compares a short final Prefill chunk and four consecutive
replays of one Decode graph with Torch references. Inputs and acceptance
counts change across steps, including first Verify, mixed acceptance,
padding, full acceptance and one accepted token. The default mode also
checks the Dense output. Add `--rounds 100 --output FILE` for independent
component timings. Decode timing includes Commit, AllGather, Verify and
ReduceScatter.
