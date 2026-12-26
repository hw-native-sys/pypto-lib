# Kimi K3.1 paged DSA on an Ascend 950 pair

This standalone attention entry consumes normalized BF16 [S, 7168]
activations. It returns the local BF16 delta for an external residual
update. It depends on the two-rank transport from #2371. The FFN and
attention residual are separate components.

The implementation follows the K3.1 Pro quantized DSA configuration.
BF16 projections produce a 1536-wide normalized query bottleneck,
512 latent KV channels and 64 unrotated auxiliary channels. The indexer
uses 32 heads of width 128, a normalized Hadamard transform and MXFP8
groups of 32. The CANN Lightning Indexer selects up to 2048 visible
keys. Sparse Flash Attention reads 128-row pages. Each KV row has
512 E4M3 bytes, 64 BF16 auxiliary values and four FP32 descales.
The indexer maintains separate key and scale pages.

* `DSA.prefill` handles one prompt with two nonempty equal CP shards.
  It gathers TP16 input, exchanges the three paged fields and maps
  contiguous quarter sequences [0, 1] and [2, 3] to zigzag pairs
  [0, 3] and [1, 2]. Six attention heads are padded to eight for
  sparse attention. The inverse permutation restores token order.
* `DSA.decode` processes eight positions per live request. It performs
  projections and cache writes on the request owner with 96 heads.
  Pad to 128 for the CANN 9.3 sparse operator and remove padding before
  the value projection. Transpose the packed value shards across the
  folded TP16 group.
  The gate input uses a separate TP16 AllGather. The CCE gate rounds
  sigmoid to BF16 before multiplication. The output projection in both
  phases ends with a TP16 ReduceScatter.
* `decode_step` takes lengths including the new positions. Pass the
  existing CPU block table for a persistent batch. Page zero is
  reserved. Live Verify destinations must not overlap. The caller
  controls speculative positions by supplying the updated lengths.
  Prepare metadata outside the layer for every new batch.
* Load the same CP head partition on both ranks, including its local
  gate and output projection. The pair folds the other TP streams
  onto one endpoint. It cannot validate independent weights for all
  remote head shards or full TP16 latency.

Build with the same environment as the Kimi TP entry. Make the CANN
Python package `cann_ops_transformer` available for the quantized
Lightning Indexer and its metadata operator. Use torch_npu with the
950 KV quantized sparse attention and transpose batch matmul operators.
For separate worktrees, include both checkout roots in `PYTHONPATH`
and export a shared absolute `PYPTO_PROG_BUILD_DIR`.

```bash
bash models/Kimi/tp/build.sh
bash models/Kimi/dsa/build.sh
export TASK_QUEUE_ENABLE=0
python -m models.Kimi.dsa.validate --device "$TASK_DEVICE"
```

The validation uses a constructed 2304-token context with exactly
2048 positive-scoring positions. It checks the selected set, a complete
128-token CP prompt, the resident pages, and one subsequent Verify.
The latter two cases use a dense causal Torch reference on the short
context. The reference dequantizes the paged KV bytes and independently
checks their values and auxiliary channels.
