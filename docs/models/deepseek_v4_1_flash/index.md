# DeepSeek V4.1 Flash

DeepSeek V4.1 Flash on Ascend A5 combines a mixture-of-experts text backbone,
sparse attention, and multi-stream hyper-connections. This implementation also
includes Engram embeddings, DSpark speculative decoding, and a standalone
vision encoder.

## Development priorities

| Field | Current priority |
| --- | --- |
| Performance target | Decode with 4 query tokens per request, per-rank batch sizes 8, 16, 32, 64, 128, and 256, 128K context, and an EP64-equivalent MoE workload. Native prefill with TP1/CP1 attention using full attention weights and an EP8-equivalent MoE workload. Each request has a total sequence length of 128K (131,072 tokens), including new tokens. Target per-rank workloads are 2K (one request with a 126K cached prefix), 4K (one request with a 124K cached prefix), and 8K (two requests, each with 4K new tokens and a 124K cached prefix). Apply optimizations to the shared implementation across all attention layers and adapt all affected callers. |
| Deferred performance work | Performance tuning for other token counts and prefill parallel configurations remains secondary to these targets; correctness and the shared fused output projection / HC-post implementation remain required. |
| Compatibility requirements | Preserve correctness and interface contracts for already supported paths, including other token counts and DP/CP configurations. Update affected callers to use revised shared implementations. The optimized C++ routed FFN requires A5 device execution; simulation requests fail explicitly rather than selecting a different numerical implementation. |

## Text backbone

| Component | Configuration |
| --- | --- |
| Transformer | 40 layers, hidden width 5,120, vocabulary 129,280 |
| Attention | 64 heads, head width 512, rotary width 64, sliding window 128 |
| Projections | Query LoRA rank 1,280, output LoRA rank 1,024 in 8 groups |
| MoE | 384 routed experts, top-6 routing, and one shared expert |
| Hyper-connections | Four residual streams, with BF16 lazy residuals and FP32 mixes |
| Context ceiling | 1,048,576 positions |

Each layer runs attention followed by MoE. Hyper-connections mix the residual
streams around both sublayers. The forward starts with HC pre and ends with
HC post. MegaMHC fuses adjacent HC post and HC pre operations where they can
run together. Engram adds embeddings
from hashed token IDs at layers 1 and 14. The model preset and layer schedule
are defined in [`config.py`](../../../models/deepseek_v4_1_flash/config.py).

## Attention schedule and cache ownership

Every layer reads the sliding window. C2A and C1A also attend to selected entries
from shared compressed KV caches. Layer numbers are zero-based.

| Layers | Attention | Compressed cache behavior |
| --- | --- | --- |
| 0–1 | SWA | Sliding window only |
| 2–19 | C2A | Layers 2, 8, and 14 publish compressed KV and select entries. Other layers reuse both. |
| 20–39 | C1A | Layer 20 publishes compressed KV and selects entries. Layers 24, 28, 32, and 36 recompute the selection. Other layers reuse it. |

Projection weights use MXFP8 and routed expert weights use MXFP4. Sliding-window
KV uses FP8 and compressed KV uses FP4.

The shared [output projection](../../../models/deepseek_v4_1_flash/o_proj.py)
consumes the attention payload and paired scales directly and writes the plain
BF16 `attention_output` that MegaMHC consumes. Store O-A and O-B weights as
contiguous E4M3 `[8, 1024, 4096]` and `[5120, 8192]` tensors, respectively.
Their scales are contiguous INT16 pairs in `[8, 64, 1024]` and `[128, 5120]`
order, with the lower K group in the low byte.

## Prefill and decode

[Prefill](../../../models/deepseek_v4_1_flash/prefill_fwd.py) builds the KV caches
from prompt tokens. [Decode](../../../models/deepseek_v4_1_flash/decode_fwd.py)
advances the backbone using each request's existing cache. Prefill can split
attention work across context-parallel ranks. MoE distributes experts across
ranks in both phases, and the vocabulary projection can be sharded independently.

[DSpark](../../../models/deepseek_v4_1_flash/decode_fwd_dspark.py) uses a draft
model to propose three tokens. The target model verifies the draft and applies
rejection sampling.

### Lightning Indexer inputs

The full Prefill, Decode and DSpark forwards accept the Serving layout.
Standalone attention entries accept the DeepInfer layout. Both use the
same FP4 scoring, selection and cache publication rules. Serving allocates
both key and scale buffers in 64-row units. Each C2A page-table entry
addresses one such unit. Each C1A entry addresses a logical 128-row page
formed by viewing two consecutive units together. Keep the public buffer
row dimension at 64 for both families.

| Input | Full forward | Standalone attention |
| --- | --- | --- |
| BF16 `index_wk` | NZ `[512, 128]` | Checkpoint `[128, 512]` |
| BF16 `index_weights_proj` | NZ `[5120, 32]` | Checkpoint `[32, 5120]` |
| Index pages | Separate FP4 keys and UE8M0 scales | Key bytes followed by scale bytes in each page |
| Decode page table | One row per request | One row per query, consistent within a request |

Serving loads each projection once as a transposed NZ matrix. To prepare
standalone attention from separate buffers, use
[`pack_fused_index_cache`](../../../models/deepseek_v4_1_flash/quant.py).
Regenerate saved inputs and recompile when changing layouts.

Prefill takes one index page table row per request. For each phase, pack
the gathered slots in request order, omitting requests with no queries in
that phase. A replayed request retains its original KV prefix. Top-K entries
address the gathered rows. The full forward retains `main_map` for Serving
compatibility and derives ranges from request boundaries and positions.
Standalone attention takes ranges in query order. Replay with the original
request lengths, starting positions and DP/CP layout. Reuse accepts gathered
row indices in each query's causal range and `-1` padding.

DSpark uses the target table for publication and the index table for reads.
They can be the same view or disjoint views with identical visible pages.
Keep C1A and C2A writable tables separate. Requests may share read-only
prefixes. Each write must refer to a slot owned exclusively by its request.
Before remapping between dispatches, synchronize the current request state
and pass the remaining step count to
[`remap_decode_pages`](../../../models/deepseek_v4_1_flash/decode_fwd_dspark.py).
An unchanged mapping needs no per-step readback.

Use a trusted per-user build cache. The compiler reads generated C++
wrappers from `XDG_CACHE_HOME` (by default `~/.cache`) or falls back to
`PYPTO_PROG_BUILD_DIR` (by default `build_output`). Only trusted build
processes should be able to write to these directories.

### Static EPLB placement for decode

Call [`plan_eplb_layer`](../../../models/deepseek_v4_1_flash/utils.py)
offline for each target and draft layer. Supply logical expert IDs before
replica selection in a CPU INT32 or INT64 tensor of shape
`[steps, source_ranks, rows, topk]`. Preserve row and lane order and mark
inactive entries with `-1`. Use the layer ID passed to the gate, before
reducing it modulo the number of weight banks. Optional `prefixes` give
equally weighted active row counts. Pass `replica_count` to preserve a
fixed number of copies per expert.

The standard EP8 target layout has 384 logical experts and 48 slots per
rank, with no replicas. The example below reserves **49 slots per rank**
(392 physical slots). Configure the EPLB-aware harness with
`--ep 8 --eplb --experts-per-rank 49 --logical-experts 384` and allocate
the corresponding weight banks before using this plan. A trace with 256 rows per rank can
cover several decode batches.

```python
from utils import plan_eplb_layer

l2p, counts, packed = plan_eplb_layer(
    routes, experts=384, slots_per_rank=49, layer=layer,
    prefixes=[4, 8, 16, 32, 64, 128, 256],
)
```

Pack logical expert `packed[rank, slot]` into that physical slot for W1,
W2, W3 and their scales. Keep gate weights and biases in logical order.
Concatenate `l2p` and `counts` separately in bank order for the EPLB
routing inputs. The mapping width must match the compiled replica limit.
All ranks must use the same tables and matching weights. Changing the
tables alone would select the wrong experts.

The stock decode and DSpark runners disable EPLB. In an EPLB-enabled
composition, pass the target tables as `eplb_l2p` and `eplb_rc` to
`decode_fwd`, which forwards them to both `decode_encoder` and
`decode_decoder`. For DSpark, pass those tables and `draft_eplb_l2p` and
`draft_eplb_rc` to `_decode_fwd_dspark_body`. Set `use_eplb=True` in the
composition. Independently planned layers require separate weight banks.
Layers sharing one bank must share its placement and packed weights.

Leave `--balanced-routing` off for model inference. This benchmark option
replaces valid physical IDs with synthetic slots independently of the
selected logical experts.

### Sampling ABI

Prefill and the ordinary generation head share compact sampling with a fixed
TopK candidate width of 1,024. The sampling inputs are per request:

| Tensor | Shape | Dtype |
| --- | --- | --- |
| `sampling_temperatures` | `[N]` | FP32 |
| `sampling_top_ps` | `[N]` | FP32 |
| `sampling_top_ks` | `[N]` | INT32 |
| `sampling_seeds` | `[N]` | INT64 |
| `sampling_positions` | `[N]` | INT32 |

The caller supplies positive temperatures, top-p thresholds in (0, 1], and
top-k limits of -1 (disabled) or positive integers. Normalize temperatures
below 1e-5 to 1e-5 with top-p of 1 and top-k of -1 before uploading the
controls. Seeds carry the original unsigned 64-bit values as INT64 bit
patterns.

Prefill accepts the actual request extent `N` for the sampling controls and
sampled IDs. The caller pads the LM-head row-index list with -1 to its aligned
capacity. Select the rank-local request capacity with `--max-requests`; the
LM-head row capacity is rounded up to a multiple of 16.

DSpark proposes three tokens per request. Its batch capacity `B` is
configured in [`config.py`](../../../models/deepseek_v4_1_flash/config.py).
Draft and target sampling share the per-request temperatures, top-p
thresholds, and seeds of shape `[B]`. DSpark uses the fixed candidate width
without an additional per-request top-k limit. The caller supplies logical
`slot_ids` and `generations`; the device maintains current sampling positions
in recurrent state. Markov confidence weights use BF16.

Set `--decode-batch` to the request capacity **per rank**. Supported
capacities are 1 through 64, 128 and 256. Each request has space for four
verification rows. In the standalone `decode_fwd_dspark.py` fixture,
`--active-requests` selects the number submitted per rank and defaults to 1.
With `--decode-batch 256 --active-requests 256` on eight physical cards,
one call submits 2,048 requests with 8,192 verification rows.

The per-rank persistent MTP pool uses `max(65, B + 1)` slots, including
reserved slot 0. Each slot has three rows. The row count `P` is 195 for
B up to 64, 387 for B=128 and 771 for B=256.

| Tensor | Shape | Dtype |
|---|---|---|
| `mtp_token_ids_pool` | `[P]` | INT32 |
| `mtp_confidence_pool` | `[P]` | FP32 |
| `mtp_logprobs_index_pool` | `[P, 1024]` | INT32 |
| `mtp_logprobs_pool` | `[P, 1024]` | FP32 |

Logical slot `s` maps to physical slot `s+1`; zero-based proposal `j` is stored
at row `(s+1)*3+j`. Initialize each reserved slot-0 row with token
`vocab_size-1`, confidence 1, candidate IDs `[vocab_size-1, 1, ..., 1023]`,
and log probabilities `[0, -inf, ...]`. Other rows hold the proposal
tokens, confidence scores, unsorted candidate IDs, and normalized log probabilities.

The distributed entry adds an `EP_SIZE` leading dimension to the per-rank
shapes. Recompile the model and reinitialize the MTP state when migrating
from the previous dense sampling ABI. The ordinary sampling ABI also requires
INT64 seeds; recompile generation and prefill artifacts using the previous
INT32 seed interface.

### Engram storage

`--engram-lookup host|device` selects Host or NPU memory for Engram tables.
Host is the default. `--engram-storage` is an alias. The projection uses
the table's original MXFP8 values and scales. Pack weights with
`engram.pack_engram_projection` before upload.

Recompile when changing lookup backing, `--engram-parallel-size`, or
`--engram-table-rows`.
Lookup IDs are relative to each contiguous Engram group when grouping is enabled.

## Vision

The [vision encoder](../../../models/deepseek_v4_1_flash/vision.py) is a BF16 ViT
with 32 blocks, width 1,024, 16 attention heads, and 14×14 RGB patches. Its
aligner groups 3×3 patch neighborhoods and projects them into the text
backbone's 5,120-channel embedding space.
