# DeepSeek V4-Flash, DSpark point

`models/deepseek_v4_flash_dspark/` is the second deployment point of the same
V4-Flash checkpoint: a wide-batch serving configuration whose speculation comes
from a **DSpark drafter** instead of one MTP layer, and whose attention is
tensor-parallel and context-parallel instead of purely data-parallel.

The model body — 43 layers, the three attention paths, the 256-expert MoE, the
hyper-connection stack — is the one described on the
[V4-Flash MTP page](../deepseek_v4_flash_mtp/index.md), and both trees read the
same `FLASH` preset. This page covers what the DSpark point changes.

## Deployment configuration

[config.py](../../../models/deepseek_v4_flash_dspark/config.py) carries the same
`DeepSeekV4Config` presets as the MTP tree and its own deployment constants
below the presets.

| Deployment property | Value |
| --- | --- |
| Speculative decoding | DSpark — a three-layer drafter proposes `DSPARK_SPEC_TOKENS = 7` drafts per request, so the target model verifies `S = 8` token rows per step (`DECODE_SEQ`) |
| Decode capacity | 64 requests (512 verification rows) per attention TP group. At TP4 each rank owns 16 requests (128 rows). |
| Decode context length | up to 1,048,576 positions, paged in **32-token** pages (`max_position_embeddings`, `BLOCK_SIZE`) |
| Prefill shape | one packed request stream per CP group, `PREFILL_SEQ = 512` tokens per dispatch; longer prompts arrive as chunks against a resident prefix |
| Platform | Ascend A2/A3, single node |
| Attention tensor parallelism | `--tp 1/2/4`; the deployment point is TP 4, including the grouped output projection and DSA-CP token split |
| LM-head tensor parallelism | `--lm-head-tp 1/2/4/8/16` controls vocabulary sharding for target and Markov sampling. Decode defaults to `min(4, EP_SIZE)`. Prefill defaults to the attention TP size. |
| Context parallelism | DSA-CP reuses that same physical TP group: each rank owns a slice of the step's token rows, and the attention KV stream is replicated rank-major across the group |
| Expert parallelism | `--ep 2/4/8/16`. The full checkpoint distributes 256 routed experts across the EP group, giving 16 per rank at the EP16 deployment point. |
| Data parallelism | `DP = 4` groups per node, so the deployment point is 16 cards (`TP * DP`) |
| Quantization | W8A8 INT8, identical to the MTP tree — INT8 weights with FP32 dequant scales, activations quantized per token at the INT8 matmuls |

`BLOCK_SIZE = 32` sets four page sizes at once: the paged KV cache, the
compressed KV cache, the indexer cache, and — through
`C4A_COMPRESSOR_BLOCK_SIZE = 2` and `C128_COMPRESSOR_BLOCK_SIZE = 8` — both
compressor-state pools.

### What DSpark changes

| | MTP point | DSpark point |
| --- | --- | --- |
| Drafting | one MTP layer, 1 draft token | a 3-layer drafter, 7 draft tokens, plus a Markov head |
| Verification rows per rank at capacity | 4 requests × 2 = 8 | 16 requests × 8 = 128 at TP4 |
| Attention parallelism | data-parallel; each rank owns its own micro-batch | TP-sharded output projection over a DSA-CP token split |
| Page size | 128 | 32 |
| Context ceiling | `max_position_embeddings` truncated to 16,384 | the checkpoint's own 1,048,576, and the cache capacities are sized from it |

DSA-CP splits the 512 verification rows across the TP group and shards the
output projection over the same ranks.

## Model structure, top down

### `decode_fwd`

[decode_fwd.py](../../../models/deepseek_v4_flash_dspark/decode_fwd.py) hand-unrolls
the 43-layer schedule inside one rank-generic `@pl.jit` kernel, launched per
rank from an `@pl.jit.host` driver — the same shape as the MTP tree's forward,
with each attention and MoE stage in its own `pl.scope()` under
`auto_scope=False`:

```
decode_fwd
├── preamble          embedding lookup, metadata lowering, CP token all-gather
├── layers 0, 1       decode_swa  → moe
├── loop ×20          decode_csa  → moe        (layers 2, 4, …, 40)
│                     decode_hca  → moe        (layers 3, 5, …, 41)
├── layer 42          decode_csa  → moe
└── tail              hc_head → rms_norm → lm_head (TP vocab shard)
                      → greedy_sample
```

`decode_fwd` is the plain forward: it takes its token ids, positions, and
sequence lengths from the host and carries no persistent-state coupling.
Both the prefill and decode forwards require a rank-sharded `grammar_mask`
input for LM-head sampling. Its `int16` shape per rank is
`[MAX_LOGIT_ROWS, VOCAB // 808, 64]`: each 808-token segment stores allowed
tokens in consecutive words, with token offset `i` in bit `i % 16` of word
`i // 16` (including signed bit 15). The last word of segment zero is a
header: `-1` selects unconstrained argmax, while `0` selects masked argmax.
An unconstrained row can fill the entire mask with `-1`; a constrained row
must have at least one allowed vocabulary token and set its header to `0`.

Speculative decoding brackets it with two device-state stages that
[decode_prepare.py](../../../models/deepseek_v4_flash_dspark/decode_prepare.py)
exports, and the fused DSpark L2 in
[decode_fwd_dspark.py](../../../models/deepseek_v4_flash_dspark/decode_fwd_dspark.py)
is the only place that composes them:

```
prepare_target_group_from_device_state   late-bind the step from request slots
decode_fwd_inline                        the forward above, unchanged
accept_target_into_device_state          accept the longest matching prefix
```

The fused decode also requires rank-sharded `valid_draft_counts` with shape
`[DECODE_BATCH]` per rank. For each request, preparation and acceptance cap
the stored draft count by `max(valid_draft_counts[request], 0)`, so invalid
proposals cannot enter the target or accepted prefix.

Every `decode_{swa,csa,hca}` entry has a `_tp1` twin: the single-rank form runs
the layer without the CP gather and the TP publish, and is what the golden
compares against. The `--start-pos` list sets the rank-local batch by supplying
one position per request. At TP4 the default batch is 16 requests per rank.

### `prefill_fwd`

[prefill_fwd.py](../../../models/deepseek_v4_flash_dspark/prefill_fwd.py) mirrors
that structure for a packed prompt: the same per-rank kernel shape, the same
per-stage scopes, `prefill_{swa,hca,csa}` in place of the decode
orchestrations, and the same `hc_head → rms_norm → lm_head` tail. Prompt
sequence lengths that do not divide the CP group are padded rather than
rejected, so one program serves an arbitrary chunk against a resident prefix.

Prefill also takes `state_checkpoint_ends`, an INT32
`[requests, checkpoint_tiles, 6]` tensor (rank-stacked in L3).
Checkpoint tiles follow each request's own 512-token projection tiles. Each
ordered row names at most four periodic boundaries on the common 128-token
alignment plus two replay/shared boundaries; unused entries are zero. The
caller chooses the retention interval independently of the Prefill chunk.
A boundary is placed in the tile where it ends. Any earlier fragment of its
history is covered by the preceding tile's normal tail, whose extent is at
least the required checkpoint history. Empty rows skip extra publication.
HCA and both CSA compressors publish the union of the selected history windows
from existing tile projections, in addition to their normal terminal tails.
Intermediate state positions are not all materialized and must not be indexed
as immutable Prefix Cache solely because their tokens have been computed.

Prefill state read tables and write slot mappings may name different physical
pages. The read tables preserve the entry history before the request's first
position; earlier tiles in the same forward are read through the existing
write slot mappings, and the current tile uses projection scratch. Callers
must retain entry pages until the forward settles and keep both views stable
during execution. This permits compact state rings without copying history or
changing the Prefill tensor-argument list. The three compressors' references
accept both shared and distinct read/write views.

Checkpoint publication and the normal tile tail must not assign different
logical positions to the same physical row. Published checkpoint pages remain
immutable until the caller drops their references; later tiles and forwards
must use other pages or the caller's existing copy-on-write mechanism.
Increasing the read view alone does not protect checkpoint destination pages.

The compressor fixture builders accept `checkpoint_end=0` by default. A
nonzero boundary, or a tuple of boundaries with at most six ending per tile, allocates non-aliasing
entry and publication rows covering that bounded fixture. A partial entry page retains its history rows and accepts
new rows in place, keeping the checkpoint representable by one page table.
The Host references reject missing or aliased state.
The three standalone compressor validations run the original zero-boundary
case plus checkpoints inside a tile and across a tile boundary, including a
non-aligned start. HCA/CSA CP builders forward `checkpoint_end`; their ragged
builders accept per-request `checkpoint_ends`. These checks and extra fixture
pages are validation-only and add no scan or synchronization to model execution.

### Attention under DSA-CP

The three attention paths are the MTP tree's, re-cut along the token axis:

```
decode_swa   hc_pre → rmsnorm → qkv_proj_rope → decode_sparse_attn_swa
                    → decode_o_proj (TP publish)                      → hc_post
decode_hca   … → decode_compressor_ratio128 → decode_sparse_attn_hca  → …
decode_csa   … → decode_compressor_ratio4 (main, inner)
                 → decode_indexer → decode_indexer_compressor
                 → decode_sparse_attn_csa                             → …
```

- [decode_cp_allgather.py](../../../models/deepseek_v4_flash_dspark/decode_cp_allgather.py)
  gathers projected payloads into rank-major order on **every** rank.
  Each rank then writes the group's whole KV stream into its own replicated
  cache, so a compressor or indexer sees the full context while its queries stay
  on their token owner.
- SWA projects and normalizes KV on the token owner, then uses
  `decode_cp_kv_allgather_step` from the same module
  to gather the 512-wide KV rows. KV projection and normalization weights are
  replicated across the CP group. The shared 4096-column window remains
  compatible with the full forward entry; SWA transfers only its KV columns.
- HCA and CSA project compressor/indexer values and scores on the token owner
  as well. FP32 projections are transported through lossless BF16 bit views,
  without numeric conversion; normalized hidden rows are never gathered.
  HCA uses one 2560-column payload containing compressor values, scores and KV.
  CSA gathers its 1536-column indexer/KV payload first, then its 4096-column
  main-compressor payload after the first epoch retires. Their pooling and
  replicated cache/state updates still consume the full projected stream.
  The standalone transport fixture selects layouts with
  `--payload-kind {kv,hca,csa-main,csa-aux}`; `--raw-bits` checks opaque 16-bit
  payloads bit-for-bit, including BF16 NaN patterns, across two retained-window
  epochs. Use `--local-t 17` to exercise partial row bands.
- [decode_o_proj.py](../../../models/deepseek_v4_flash_dspark/decode_o_proj.py)
  owns the grouped output projection and its TP communication: each rank
  dequantizes and projects its own `o_groups` shard, then publishes the result
  to the group so every rank leaves the stage with the complete rows.
- The prefill side is the same decomposition over
  [prefill_cp_token_allgather.py](../../../models/deepseek_v4_flash_dspark/prefill_cp_token_allgather.py)
  and [prefill_o_proj.py](../../../models/deepseek_v4_flash_dspark/prefill_o_proj.py).

The shared KV projection uses two FP32 split-K partial sums. Four atomic
partials can accumulate in different orders and change the BF16 cache result
even when every run passes the operator's golden tolerance. Device replay of
fixed 32-row and 257-row inputs, 16 times each, was bitwise stable with two
partials; the four-part control produced 2 and 12 distinct outputs respectively.
All 64 control/candidate dispatches passed the original golden gates. This
checks those fixed inputs and execution shapes, not equality across different
batch geometries or correctness of a complete serving deployment. Prefill,
Decode and the drafter all use this shared projection.

### MoE and output stages

In backbone layers 0–2, the [gate](../../../models/deepseek_v4_flash_dspark/gate.py)
reads six expert IDs from the layer's `tid2eid` table using the input token ID.
Later layers select the six highest bias-adjusted router scores. Both paths
normalize the selected experts' unbiased scores and multiply by the routing
scale to obtain their weights. [Prefill MoE](../../../models/deepseek_v4_flash_dspark/prefill_moe.py)
exchanges routed token waves and groups expert FFN work across the EP group.
[Decode MoE](../../../models/deepseek_v4_flash_dspark/decode_moe.py) owns the
decode dispatch and combine path used by both the backbone and the drafter.
At TP4 each decode rank contributes up to 128 input rows, so the EP16 receive
buffers allow up to 2,048 rows per expert. Both paths reuse the gate and the
shared expert.

`hc_head` folds the hyper-connection stack back to one hidden row, the final
`rms_norm` normalizes it, and [lm_head.py](../../../models/deepseek_v4_flash_dspark/lm_head.py)
all-gathers the group's hidden rows, projects them against this card's
`vocab / lm_head_tp` shard, and all-to-alls the logits back to their row owners.

### The DSpark drafter

The drafter is a small model of its own, run after the target step over the
target's hidden states:

```
dspark_proj        main_proj(concat of 3 target layers' hidden) → RMSNorm
dspark_context_kv  project the target's token stream into each draft layer's
                   paged SWA cache (per proposal, decode rows or prompt chunk)
dspark_drafter     ×3  hc_pre → rmsnorm → qkv_proj_rope
                          → dspark_attention → o_proj publish → hc_post
                          → moe
markov_head        low-rank (256) Markov embedding + full-vocabulary logits
dspark_markov      lm_head → sequential Markov sampling → confidence head
```

- `dspark_proj`, in
  [dspark_drafter.py](../../../models/deepseek_v4_flash_dspark/dspark_drafter.py),
  collapses three target layers' hidden states (`TARGET_LAYER_IDS`, declared by
  each forward that exposes the tap) into one drafter hidden row. `main_proj` stays BF16: the W8A8 checkpoint quantizes it
  only under an FP8 quant method.
- [dspark_attention.py](../../../models/deepseek_v4_flash_dspark/dspark_attention.py)
  runs one anchor-first draft query block of 7 rows per request against the
  paged sliding window. Every draft row sees the trailing window plus the whole
  block through one index list, so there is no causal mask inside the block.
- [dspark_markov.py](../../../models/deepseek_v4_flash_dspark/dspark_markov.py)
  emits the 7 drafts sequentially — each step's sampled id feeds the next
  through a rank-256 Markov transition — and a sigmoid confidence head scores
  the block for the acceptance policy.
- `dspark_drafter.py --mode prefill` runs the same program over a prompt:
  prompt-context KV insertion followed by the same seven-query proposal.
  `--mode decode`, the default, starts from the accepted decode rows instead.

The drafter pads each seven-row query block to eight rows in its local MoE
buffer. The decode entry sizes this buffer to `DECODE_TOKENS // TP_SIZE`,
giving each rank capacity for 64, 32 or 16 requests at TP1, TP2 or TP4.

[decode_fwd_dspark.py](../../../models/deepseek_v4_flash_dspark/decode_fwd_dspark.py)
composes the whole recurrent step — prepare, target forward, accept, drafter,
Markov sampler, state commit — into one L2, and runs it end to end without a
golden. The fused step and three-layer drafter accept `--tp 1/2/4`. At TP1,
each EP rank owns an independent attention/cache group. EP MoE communication
spans the selected world.

The fused target takes views of the padded metadata. Compressor tables cover
the group's requests and group RoPE covers their verification rows. Attention
cache tables and sequence lengths cover only the requests owned by the rank.

For attention TP1 / EP16, `--lm-head-tp 4` keeps the head's BF16 NZ weight
vocabulary-sharded without changing the attention/cache layout. As in MTP,
rank `r` joins head group `r // head_tp`, owns shard `r % head_tp`, and receives
its own full-vocabulary logits. Idle attention owners still participate in
the head collective. Target, drafter/Markov and bootstrap share this grouping;
the draft attention and request-state publication retain the attention TP.
The head TP must divide the model world. A full-vocabulary TP1 head remains
subject to the toolchain's NZ GM burst-gap limit; the independent TP4 head
avoids that layout without changing the SDK or using ND weights.

## Status

On relevant PRs the serving accuracy job runs the K=7 generation and grouped
prefix-cache case on eight A3 devices at TP4/EP8. The model's standalone
entries have separate Golden Harness fixtures. The
`decode_fwd` / `prefill_fwd` / `decode_layer` / `prefill_layer` compositions and
the distributed communication oracles are device-only and do not run on a
simulator. Most kernels are a plain function exposed twice — as the
`pl.jit.inline` stage the layer and forward kernels compose, and as the `@pl.jit`
entry its own fixture drives — so the composed and standalone forms cannot
drift.

```bash
python models/deepseek_v4_flash_dspark/decode_layer.py -p a2a3 --tp 2 --ep 2 -d 0,1
python models/deepseek_v4_flash_dspark/decode_fwd.py -p a2a3 --tp 2 --ep 2 -d 0,1
python models/deepseek_v4_flash_dspark/dspark_drafter.py -p a2a3 --tp 2 --ep 2 -d 0,1
python models/deepseek_v4_flash_dspark/decode_fwd_dspark.py -p a2a3 --tp 2 --ep 2 -d 0,1
# Independent attention TP1 and LM-head TP4, with EP16.
python models/deepseek_v4_flash_dspark/decode_fwd_dspark.py -p a2a3 --tp 1 --lm-head-tp 4 --ep 16 -d 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
```

`--tp`, `--lm-head-tp` and `--ep` are read at import time, because the shapes they derive
freeze before the kernels are traced; passing a value the module did not import
with is rejected rather than silently ignored.

## Files

| Group | Files |
| --- | --- |
| Full forward | [decode_fwd.py](../../../models/deepseek_v4_flash_dspark/decode_fwd.py), [prefill_fwd.py](../../../models/deepseek_v4_flash_dspark/prefill_fwd.py) |
| Layer composition | [decode_layer.py](../../../models/deepseek_v4_flash_dspark/decode_layer.py), [prefill_layer.py](../../../models/deepseek_v4_flash_dspark/prefill_layer.py) |
| DSpark drafter | [dspark_drafter.py](../../../models/deepseek_v4_flash_dspark/dspark_drafter.py), [dspark_attention.py](../../../models/deepseek_v4_flash_dspark/dspark_attention.py), [dspark_context_kv.py](../../../models/deepseek_v4_flash_dspark/dspark_context_kv.py) |
| DSpark sampling | [dspark_markov.py](../../../models/deepseek_v4_flash_dspark/dspark_markov.py), [markov_head.py](../../../models/deepseek_v4_flash_dspark/markov_head.py) |
| Decode attention orchestration | [decode_swa.py](../../../models/deepseek_v4_flash_dspark/decode_swa.py), [decode_csa.py](../../../models/deepseek_v4_flash_dspark/decode_csa.py), [decode_hca.py](../../../models/deepseek_v4_flash_dspark/decode_hca.py) |
| Decode sparse attention | [decode_sparse_attn_swa.py](../../../models/deepseek_v4_flash_dspark/decode_sparse_attn_swa.py), [decode_sparse_attn_csa.py](../../../models/deepseek_v4_flash_dspark/decode_sparse_attn_csa.py), [decode_sparse_attn_hca.py](../../../models/deepseek_v4_flash_dspark/decode_sparse_attn_hca.py) |
| Decode compressors and indexer | [decode_compressor_ratio4.py](../../../models/deepseek_v4_flash_dspark/decode_compressor_ratio4.py), [decode_compressor_ratio128.py](../../../models/deepseek_v4_flash_dspark/decode_compressor_ratio128.py), [decode_indexer.py](../../../models/deepseek_v4_flash_dspark/decode_indexer.py), [decode_indexer_compressor.py](../../../models/deepseek_v4_flash_dspark/decode_indexer_compressor.py) |
| Prefill attention and cache | [prefill_swa.py](../../../models/deepseek_v4_flash_dspark/prefill_swa.py), [prefill_csa.py](../../../models/deepseek_v4_flash_dspark/prefill_csa.py), [prefill_hca.py](../../../models/deepseek_v4_flash_dspark/prefill_hca.py), [prefill_sparse_attn.py](../../../models/deepseek_v4_flash_dspark/prefill_sparse_attn.py), [prefill_compressor_ratio4.py](../../../models/deepseek_v4_flash_dspark/prefill_compressor_ratio4.py), [prefill_compressor_ratio128.py](../../../models/deepseek_v4_flash_dspark/prefill_compressor_ratio128.py), [prefill_indexer.py](../../../models/deepseek_v4_flash_dspark/prefill_indexer.py), [prefill_indexer_compressor.py](../../../models/deepseek_v4_flash_dspark/prefill_indexer_compressor.py) |
| Output projection and CP transport | [decode_o_proj.py](../../../models/deepseek_v4_flash_dspark/decode_o_proj.py), [prefill_o_proj.py](../../../models/deepseek_v4_flash_dspark/prefill_o_proj.py), [decode_cp_allgather.py](../../../models/deepseek_v4_flash_dspark/decode_cp_allgather.py), [prefill_cp_token_allgather.py](../../../models/deepseek_v4_flash_dspark/prefill_cp_token_allgather.py) |
| Shared transforms | [rmsnorm.py](../../../models/deepseek_v4_flash_dspark/rmsnorm.py), [qkv_proj_rope.py](../../../models/deepseek_v4_flash_dspark/qkv_proj_rope.py), [hc_pre.py](../../../models/deepseek_v4_flash_dspark/hc_pre.py), [hc_post.py](../../../models/deepseek_v4_flash_dspark/hc_post.py), [hc_head.py](../../../models/deepseek_v4_flash_dspark/hc_head.py), [rope_interleave.py](../../../models/deepseek_v4_flash_dspark/rope_interleave.py), [lookup_embedding.py](../../../models/deepseek_v4_flash_dspark/lookup_embedding.py) |
| MoE and output | [prefill_moe.py](../../../models/deepseek_v4_flash_dspark/prefill_moe.py), [decode_moe.py](../../../models/deepseek_v4_flash_dspark/decode_moe.py), [gate.py](../../../models/deepseek_v4_flash_dspark/gate.py), [expert_shared.py](../../../models/deepseek_v4_flash_dspark/expert_shared.py), [expert_routed.py](../../../models/deepseek_v4_flash_dspark/expert_routed.py), [lm_head.py](../../../models/deepseek_v4_flash_dspark/lm_head.py) |
| Metadata and host helpers | [decode_prepare.py](../../../models/deepseek_v4_flash_dspark/decode_prepare.py), [prefill_metadata.py](../../../models/deepseek_v4_flash_dspark/prefill_metadata.py), [config.py](../../../models/deepseek_v4_flash_dspark/config.py), [utils.py](../../../models/deepseek_v4_flash_dspark/utils.py) |

`config.py`, `utils.py`, `rope_interleave.py`, and `prefill_o_proj.py` have no
`__main__` block: they are imported rather than run.

## Native prefill and DSpark decode on eight A3 NPUs


The adapter compiles the existing rank-local [drafter bootstrap](../../../models/deepseek_v4_flash_dspark/prefill_bootstrap_one_l2.py)
and [fused decode](../../../models/deepseek_v4_flash_dspark/decode_fwd_dspark.py).
The [all-gather fixture](../../../models/deepseek_v4_flash_dspark/decode_cp_allgather.py) covers the four communication payloads independently.

The DSpark example uses vLLM Ascend's DeepSeek V4 Flash W8A8 backbone for prefill
and its first greedy sample. On the next scheduler step, the worker maps the live
KV rows and the last hidden states into the DSpark bootstrap, converts the resident
routed experts on the NPU, then submits fused decode through the Simpler KERNEL
runtime. Gloo coordinates the handoff and opens the SHMEM windows. The DSpark
kernels use those windows for inter-rank model data. Native prefill uses Ascend's
usual device communication.

The example accepts one complete 128-token prompt and 1–64 greedy output tokens
per engine. It requires TP8/EP8 for native prefill and two TP4 groups for DSpark
decode. Once the worker releases the native model, another prompt needs a new
engine. This fixed-shape workload has been exercised with vLLM 0.20.2 and
vLLM Ascend revision `367b8e62`.

From the pypto-lib root, set `MODEL` to the DSpark W8A8 checkpoint and `BUNDLE` to a new directory. Put pypto-serving
revision `9e16e450` on the Python path for offline weight preparation. Prepare all
three phases on the CPU host with the A3 build toolchain. The weight packer needs
several hundred GiB of host memory. Keep the same checkpoint and shard timestamps
for the device run.

```bash
for phase in bootstrap decode weights; do
    python -m models.deepseek_v4_flash_dspark.kernel_mode.prepare "$phase" \
        --model "$MODEL" --output "$BUNDLE" || exit 1
done
```

In the eight-device allocation, enable the native V4 attention patch, FlashComm1
and hybrid KV cache groups. Generate with a JSON array of 128 vocabulary IDs.

```bash
export VLLM_ASCEND_APPLY_DSV4_PATCH=1 VLLM_ASCEND_ENABLE_FLASHCOMM1=1 VLLM_ASCEND_ENABLE_FUSED_MC2=0
export USE_MULTI_BLOCK_POOL=1 USE_MULTI_GROUPS_KV_CACHE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export NPU_SHMEM_SYMMETRIC_SIZE=2147483648 HCCL_BUFFSIZE=1024
python -m models.deepseek_v4_flash_dspark.kernel_mode.generate --model "$MODEL" --bundle "$BUNDLE" \
    --prompt prompt.json --output dspark.json
```

To run the native and DSpark paths in separate engines and compare every generated token:

```bash
PYPTO_DSPARK_MODEL="$MODEL" PYPTO_DSPARK_BUNDLE="$BUNDLE" python -m pytest -q \
    models/deepseek_v4_flash_dspark/kernel_mode/validation.py -k matches_native_generate
```

The CPU unit job runs the request-shape cases in `tests/contract/test_deepseek_v4_flash_dspark_contract.py`.
The model-specific handoff checks in `kernel_mode/validation.py` can also run without devices. In a one-NPU allocation, set
`PYPTO_DSPARK_NZ_TEST=1` and select `-k native_expert_weights_and_nz_staging`
to check the actual device weight layout and reusable upload buffers.
