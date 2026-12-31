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
  contiguous quarters [0, 1] and [2, 3] to zigzag pairs [0, 3] and
  [1, 2] with a two-way transpose. The two query projections share
  the exchanged normalized rows. KV stays in prompt order. Rank 0
  indexes the outer quarters separately for prompts of 16384 tokens
  or more. The CCE attention kernel handles all six local heads.
  It reads the temporary prompt pages in their original contiguous
  order after page zero. The inverse transpose restores token order.
  Always use `prefill_step` for these two equal segments. Its optional
  `index_parts` field holds the per-quarter Indexer metadata.
* `DSA.decode` processes eight positions per live request. It performs
  projections and cache writes on the request owner with 96 heads.
  A mixed CCE launch reduces each Q-A tile across the full input width,
  stores BF16 and overlaps its RMSNorm with the KV-A projection. Both
  weights must use FRACTAL_NZ. Q-B and the Indexer share the normalized
  BF16 rows. Decode uses a transposed view of the Indexer query
  weight and an NZ copy of the key weight. The query projection
  writes directly into the leading rows of a BF16 buffer. The
  normalized keys fill the remaining rows before joint rotation
  and MX quantization.
  The Indexer uses BSND queries, per-request KV lengths and paged keys.
  With at least 512 page-table columns, the CCE path uses one Cube
  per request for 28 to 32 requests. It scores all eight queries
  together. At 16 requests, two Cubes split each request's key pages
  into disjoint ranges. They write into the same eight score rows.
  A Vector barrier orders the score writes before TopK in the same
  launch. All Vector cores participate, including those with no pages.
  Each Vector core reduces four query rows together, applying
  ReLU before weighting and accumulating the 32 heads in order.
  Both paths read the causal prefix in logical page order.
  TopK prefetches the next 14,336 scores while processing the
  current chunk. It keeps the previous 2,048 winners first and
  admits new scores only above the previous cutoff.
  Earlier keys win ties at that cutoff.
  TopK can collect candidates from up to four consecutive chunks
  before the next selection. It selects earlier when the next
  chunk would overflow the buffer. A dense chunk can use its
  original positions directly. The result contains ordered
  logical IDs.
  Other batches, narrower tables and devices with too few available
  cores use the CANN operator. For 28 or more requests with at least
  512 columns, that fallback selects 16 requests and then the rest.
  Prefill keeps TND.
  A CCE kernel normalizes the latent KV in FP32 and quantizes
  each group of 128 channels directly to E4M3. The descale is
  the larger of the absolute maximum and 1e-4, divided by 448. It stores
  the four FP32 descales, the untouched BF16 auxiliary channels and
  both Indexer fields with the same slot mapping. Sparse attention
  keeps all 96 heads without padding. Each Cube pair takes a
  consecutive range of queries with 48 heads per Cube. Decode uses
  the fixed eight queries per request to compute this range directly.
  The kernel rounds the maximum number of keys per query up to
  whole 128-key tiles, then multiplies by the query count per pair.
  This gives every Vector core the same barrier count, including
  idle cores. Four Vector cores gather the selected KV rows in
  Indexer order, including partial causal tiles. One vector function
  dequantizes each row in four groups of 128 and copies its 64 BF16
  auxiliary channels into the same NZ tile. Both Cubes share three
  dequantized 128-row tiles in a temporary workspace.
  Each layer uses a projection stream during Decode. Prefill and
  Decode use the same transpose batch matmul for key absorption.
  During Decode, Q-B, key absorption and the Indexer query and key
  transforms run alongside the TP16 AllGather of the gate input.
  The transport stream computes local FP32 Indexer scores after
  AllGather and applies the two scales in order. Cache writes and
  selection follow the stream join. The value projection packs
  the shards for the TP16 transpose, which runs alongside the gate
  projection. All collectives stay on the transport stream. Both
  branches rejoin it before their outputs are used. The CCE gate
  rounds sigmoid to BF16 before multiplication. With 12 or more
  Verify requests per rank, Decode projects the first 3072 output
  columns and runs TP16 ReduceScatter while the projection stream
  computes the remaining 4096 columns.
  Both projections read views of the original BF16 weight and keep
  the full input width. The two reductions preserve the TP16 order.
  Only the local rows are concatenated. Prefill and smaller batches
  use the full NZ weight followed by one TP16 ReduceScatter.
* `decode_step` takes lengths including the new positions. Pass the
  existing CPU block table for a persistent batch. Page zero is
  reserved. Live Verify destinations must not overlap. The caller
  controls speculative positions by supplying the updated lengths.
  Prepare metadata outside the layer for every new batch. The
  grouping depends on the captured batch size and table width.
  For grouped Decode, the metadata tensor stacks both schedules.
  Update it together with the live lengths and page table on replay.
  A shorter block table can reuse a larger resident allocation. All three cache
  tensors must still cover the same physical pages.
* Load the same CP head partition on both ranks, including its local
  gate and output projection. The pair folds the other TP streams
  onto one endpoint. It cannot validate independent weights for all
  remote head shards or full TP16 latency.

## Cache compatibility

Prefill follows the [CANN recipe's KV packing](https://github.com/hicann/cann-recipes-infer/blob/6884deab91ffffed341f5af67a5c2dd0d1106eec/models/kimi_k3_1/models/modeling_kimi_k3.py#L4023-L4039).
It passes the BF16 RMSNorm result to `npu_dynamic_block_quant` with
one row and 128 channels per block. Each row stores the E4M3 codes,
the original BF16 auxiliary channels and four FP32 descales.
Replacing explicit FP32 scaling can change the stored bytes and
subsequent expert routing. Rebuild resident pages from the prompt
when switching from the previous packer.

The rounding boundaries follow the quantized Decode Prolog in
[the Kimi K3.1 CANN recipe](https://github.com/hicann/cann-recipes-infer/blob/6884deab91ffffed341f5af67a5c2dd0d1106eec/models/kimi_k3_1/models/modeling_kimi_k3.py#L3931-L4020).
Replacing separate matrix multiplies and BF16 KV normalization can
change Indexer selections, cache bytes and downstream expert routing.
Regenerate Decode reference outputs when switching implementations.

## Build and validation

Rebuild `dsa.so` with the same environment as the Kimi TP entry.
Both CCE attention kernels specialize the KV read stage in the CANN
9.3 arch35 QSFA template. The Decode Indexer also specializes the
arch35 quant_lightning_indexer_v2 template. Both templates use headers under
`$ASCEND_HOME_PATH/opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc`.
The tested version is weekly-20261223.01. Rebuild `dsa.so` and validate
after changing the SDK because these templates are internal to CANN.
Make the CANN Python package `cann_ops_transformer` available for the quantized
Lightning Indexer and its metadata operator. Use torch_npu with the
950 KV quantized sparse attention and transpose batch matmul operators.
For long prompts or large Verify batches, pass a sufficient byte
capacity to `run_pair` for the TP16 gather. With BF16 inputs, reserve
at least `max(prefill_rows, requests * STEPS) * WIDTH * 2 * (TP - 1)`,
where `prefill_rows` counts local rows before the gather. The default
32 MiB window is too small for 32 requests or a 102400-token prompt.
For separate worktrees, include both checkout roots in `PYTHONPATH`
and export a shared absolute `PYPTO_PROG_BUILD_DIR`.

```bash
bash models/Kimi/tp/build.sh
bash models/Kimi/dsa/build.sh
export TASK_QUEUE_ENABLE=0
python -m models.Kimi.dsa.validate --device "$TASK_DEVICE"
```

The validation checks the CP2 permutation and its inverse on distinct
token rows. A byte-level Prefill check covers E4M3 ties, signed zero,
a zero group, per-row scales and BF16 auxiliary channels. The six-head
Prefill check compares against padded CANN attention on a 2080-token
prompt with shuffled sparse IDs, causal tails and a partial last page.
A Decode check covers shuffled physical pages and every causal tail
length in a 128-row tile. The split output is checked
byte for byte against a full projection and reduction. Decode graphs with
11 and 12 requests replay a different input and then the original one.
Both replays must exactly match eager outputs after clearing the cache.
Decode Indexer projections match the separate BF16 transforms byte for
byte at 1, 16 and 32 requests. Two unequal contexts check selection
with 2048 positive-scoring positions at different offsets.
At the request and table-width thresholds, graph replay compares
ordered IDs against a single Indexer call. It covers tied keys,
unequal lengths, changed page mappings and a partial request group.
With 16 and 32 requests and 801 columns, it checks the CANN reference
after changing two live lengths to 8 and 2049. Another replay shortens
every request to one page, leaving the second Cube in each pair idle.
Two further replays use rising and falling score levels to check the
cases where every new score clears the cutoff and where none do.
Two mixed cases force an early selection before buffer overflow
and exercise 16-bit positions across four chunks.
Decode projections and Q-A normalization are compared with Torch
at 8, 136 and 256 tokens.
Two 32-request cases exercise reversed physical pages, zero groups,
small values and signed normalization weights. One requires exact
byte matches to Torch for all three cache fields. For random dyadic
inputs the check allows one FP32 ULP at the RMS root. All 656 bytes
of a KV row must match the same root. The Indexer fields and unused
rows still require exact matches.
A dense reference checks a complete 128-token CP prompt and the
resident pages. Eight-token Verify calls start at positions 128, 124
and 0 on the same resident allocation. These cover a new page, a page
crossing and an empty prefix with stale cache rows. The final call
uses just the first page of the original table.
The dense causal Torch reference dequantizes the paged KV bytes and
independently checks their values and auxiliary channels. It rounds the
descaled latent values to BF16 before QK and PV, as the 950 SFA does.
