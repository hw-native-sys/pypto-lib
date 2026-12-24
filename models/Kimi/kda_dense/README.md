# Kimi K3.1 first KDA and Dense sublayers

This two-device entry covers the attention and Dense pieces of the
first layer. The caller supplies normalized BF16 [S, 7168] inputs at
both boundaries. It consumes each delta in its own attention residual
implementation. No residual update or post-attention normalization is
approximated in this component.

## Interfaces

* `FirstLayer.prefill` gathers S rows per logical TP16 rank for one
  equally split CP2 prompt. The two ranks exchange the preceding three
  projected QKV rows before convolution, the FP32 affine maps before
  the main scan, and the final states. The state layout is [Dv, Dk].
  The returned output delta is local after ReduceScatter. For a
  102400-token prompt S is 3200.
* `make_cache` reserves the gathered Decode batch. Use `seed_request`
  to place the FP32 checkpoint and the last three BF16 QKV rows in a
  live request. At first Verify, a convolution count of eight reads
  rows 7 through 9 of the ten-row pool. A replay count of zero skips
  the preceding state update. The caller owns request placement.
* `FirstLayer.decode` runs an ordered CCE Commit, TP16 AllGather, a
  single MegaKDA Verify and TP16 ReduceScatter. S is eight times the
  request count per rank, from one to 32 requests. The integer controls
  refer to the gathered batch. Supply unique live convolution slots,
  zero for padding and counts in [0, 8]. Use the previous record's
  acceptance for Commit even if the current row has just become
  inactive. Verify replaces the records for the next invocation.
* `FirstLayer.dense` takes a separately supplied normalized input.
  It uses TP8 AllGather, gate/up, SiTU, down and ReduceScatter. Each
  shard has 4224 intermediate channels. The checkpoint conversion
  supports BF16 and MXFP8 linear weights.

The same physical pair represents CP2 and the folded TP groups in
sequence. It exercises real transfers of the logical payload to a
single peer. Repeated slices and the physical link cannot reproduce
a distributed TP16 mesh. Component timings should be reported
separately until the residual interface is connected.

## Running

This draft consumes Decode #2355, Prefill #2356, TP #2371 and the
shared FFN utilities from #2374. Use a combined source tree or place
the five checkout roots in `PYTHONPATH`. For separate roots, set
`KIMI_DECODE_DIR` to the Decode checkout's `models/Kimi` directory
and `KIMI_TP_DIR` to the TP checkout's `models/Kimi/tp` directory.
Export a common absolute `PYPTO_PROG_BUILD_DIR`. Use the Simpler A5
onboard runtime and the torch_npu environment described by the TP entry.

```bash
bash models/Kimi/build.sh decode
bash models/Kimi/build.sh prefill
bash models/Kimi/tp/build.sh
bash models/Kimi/megamoe/build.sh
bash models/Kimi/kda_dense/build.sh
export TASK_QUEUE_ENABLE=0
python -m models.Kimi.kda_dense.validate --device "$TASK_DEVICE"
```

The default validation uses Torch references for an uneven last
64-token chunk, the Prefill-to-Verify handoff, a second Verify with
mixed acceptance and padding, and a separate Dense input. For
optional standalone graph timings add `--rounds 100 --output FILE`.
