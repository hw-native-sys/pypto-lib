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
model to propose one to seven tokens. The target model verifies the draft and applies
rejection sampling.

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
`decode_decoder`. For DSpark, also pass the draft tables as
`draft_eplb_l2p` and `draft_eplb_rc` to `dspark_query`. In your L2
composition, set `use_eplb=True` on both `decode_fwd` and `dspark_query`.
Independently planned layers require separate weight banks.
Layers sharing one bank must share its placement and packed weights.

Leave `--balanced-routing` off for model inference. This benchmark option
replaces valid physical IDs with synthetic slots independently of the
selected logical experts.

### Dynamic EPLB for decode (host prototype)

[DynamicEPLB](../../../models/deepseek_v4_1_flash/dynamic_eplb.py) accepts the
physical placement of the resident weights as a CPU integer tensor of shape
`[banks, ranks, slots_per_rank]`. Use a separate instance for each target or
draft bank family. Each logical expert must occur at least once and at most
once per rank. The initial gate tables enumerate replicas in physical slot
order. Use the returned tables from the first dispatch onwards.

```python
from dynamic_eplb import DynamicEPLB

state = DynamicEPLB(packed, experts=384, max_replicas=8,
                    window_size=1000, step_interval=10000)
eplb_l2p, eplb_rc = state.gate_tables()
```

At each completed step, supply the actual per-slot receive counts for that
dispatch across all EP ranks. Use the same shape as `packed`, exclude shared
experts and padding, and sum layers sharing a bank. Keep forced routing off.
Record the generation at dispatch and serialize calls on one coordinator.

```python
updated = state.step(received, generation=dispatch_generation, install=install)
```

The controller merges replica counts by logical expert. Inspired by
[DeepInfer's policy](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/eplb/policy.py),
it allocates spare copies by their reduction in per-step peak expert load
and places copies using the sum of peak rank loads. It preserves rank-local
slots and skips banks without predicted improvement. Predictions assume
equal use of replicas. Actual dispatch keeps the existing gate hash and
routing coefficients. The first evaluation occurs after the larger of a
full window and one quarter of the interval, then once per interval.

The coordinator calls `install(update)` only for a changed layout.
`update.sources[bank, rank, slot]` gives the old rank and slot for each
destination. `update.changed` identifies the destinations to move.
For CPU staging, `update.repack_bank(bank, weights)` gathers one bank of
`routed_w1`, `routed_w2`, `routed_w3` and their `_scale` tensors from
contiguous `[ranks, slots_per_rank, ...]` views into new storage.

The serving caller must drain in-flight work, stage all changed weights and
scales from the old generation, then publish `update.logical_to_physical`
and `update.replica_count` on every rank. Return `True` only after all ranks
acknowledge the switch. Failure or rejection keeps the old host generation.
The caller owns rollback of any device writes before resuming inference.
This prototype does not collect device counters, implement distributed
weight transport or enable EPLB in the stock runners.

### Sampling ABI

The PyPTO TopK kernels require logits without NaNs. They do not trap on
NaN inputs. DSpark target sampling uses the upper 16 bits of FP32 logits
expanded from BF16 by the LM head. General FP32 and Markov sampling use
all 32 bits.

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

Set `PYPTO_V41_DSPARK_K` to the number of proposals per request before
importing the model. K ranges from 1 to 7 and defaults to 3. The target
verifies one anchor and K proposals. The equivalent `PYPTO_V41_DECODE_SEQ`
or `--decode-seq` value is K + 1, from 2 to 8. Empty environment values
are ignored. All explicit settings must agree.

Use the same K for compilation and serving (`num_speculative_tokens`).
Start a fresh process and rebuild the graph and recurrent state when
changing K. Keep artifacts for different widths in separate directories.
For K=5, the following commands select the same six-row graph.

```bash
PYPTO_V41_DSPARK_K=5 python models/deepseek_v4_1_flash/decode_fwd_dspark.py --compile-only --active-requests 2
python models/deepseek_v4_1_flash/decode_fwd_dspark.py --decode-seq 6 --compile-only --active-requests 2
```

The batch capacity `B` is
configured in [`config.py`](../../../models/deepseek_v4_1_flash/config.py).
Draft and target sampling share the per-request temperatures, top-p
thresholds, and seeds of shape `[B]`. DSpark uses the fixed candidate width
without an additional per-request top-k limit. The caller supplies logical
`slot_ids` and `generations`; the device maintains current sampling positions
in recurrent state. Markov confidence weights use BF16.

To admit joining requests without draining an asynchronous decode pipeline,
`l3_decode_fwd_dspark` and `l2_decode_fwd_dspark` also accept per-step slot
initialization tensors (`init_slot_mask` of shape `[B]` `INT32`,
`init_state_tokens` of shape `[B, K + 1]` `INT64`, and `init_state_meta` of
shape `[B, 16]` `INT32`, with a leading `EP_SIZE` dimension on L3). Before the
drafter reads recurrent state, any slot with `init_slot_mask[slot] != 0` copies
its staged token row and 9-element metadata header into the resident
`state_tokens` and `state_meta` buffers; zero entries leave resident state
untouched.

Set `--decode-batch` to the request capacity **per rank**. Supported
capacities are 1 through 64, 128 and 256. Each request has space for `K + 1`
verification rows. In the standalone `decode_fwd_dspark.py` fixture,
`--active-requests` selects the number submitted per rank and defaults to 1.
With `--decode-batch 256 --active-requests 256` on eight physical cards,
one call submits 2,048 requests with 8,192 rows at K=3 or 12,288 rows at K=5.

The per-rank persistent MTP pool uses `max(65, B + 1)` slots, including
reserved slot 0. Each slot has K rows. The row count is `P = max(65, B + 1) * K`.

| Tensor | Shape | Dtype |
|---|---|---|
| `mtp_token_ids_pool` | `[P]` | INT32 |
| `mtp_confidence_pool` | `[P]` | FP32 |
| `mtp_logprobs_index_pool` | `[P, 1024]` | INT32 |
| `mtp_logprobs_pool` | `[P, 1024]` | FP32 |

Logical slot `s` maps to physical slot `s+1`; zero-based proposal `j` is stored
at row `(s+1)*K+j`. Initialize each reserved slot-0 row with token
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
Host is the default. `--engram-storage` is an alias. Both backing modes share a
single distributed window `engram_payload` of shape
`[2 * ENGRAM_SHARD_ROWS, 264]` (`UINT8`), storing each row as
`[256B MXFP8 payload | 8B UE8M0 scales]` with no separate `engram_scales`
window. Pack logical payload and scale tables with `engram.pack_engram_table`
and projection weights with `engram.pack_engram_projection` before upload.

Recompile when changing lookup backing, `--engram-parallel-size`, or
`--engram-table-rows`, and when migrating from the previous two-window
(`engram_scales` + `engram_payload`) Engram ABI.
Lookup IDs are relative to each contiguous Engram group when grouping is enabled.

### DSpark rank kernel on A5

The `l2_decode_fwd_dspark_kernel` entry shares decoding and sampling with
`l2_decode_fwd_dspark`. It accepts scalar counts for the local rank and the two
complete Engram tables for layers 1 and 14. Its configuration is EP8, CP1,
LM-head TP1, 16 request slots, four rows per slot and three draft layers.
PROGRAM reads the count vectors on the host and passes each rank's live
attention and MoE token counts to L2. The TP1 KERNEL accepts these counts
directly. Both use fixed launch capacities. PROGRAM retains its sharded
Engram windows. Both L2 entries disable EPLB and forced acceptance.

Prepare the HBG kernel on the host in an environment with PyPTO, Simpler,
PTOAS and the A5 toolchain. Run each specialization in a fresh process from
the repository root.

```bash
recipe=.github/scripts/deepseek-v4-flash-dspark-vllm-kernel
export PYTHONPATH="$PWD/models/deepseek_v4_1_flash:$PWD${PYTHONPATH:+:$PYTHONPATH}"
python "$recipe/prepare_v41.py" --output build/banked
python "$recipe/prepare_v41.py" --output build/native --routed-w13-layout native_w13
```

The default `banked` layout passes W1 and W3 as matrices.
Use it for compilation and reference loading through PyPTO only. The A5
vLLM worker requires `--routed-w13-layout native_w13` and the pinned
manifest digest. Only
`native_w13` accepts two local read-only UINT8 descriptor tables of shape
`[1920, 1, 128]`. The first row in each 48-row layer stores four 64-bit
words. They hold the projection address, the tag `0x4453504b57313300`
plus the projection number (1 or 3), the layer extent in bytes, and the
zero-based layer number. The two addresses refer to a single contiguous
MXFP4 format-50 allocation with 48 local experts. W3 starts 36,864 bytes
after W1. Bind these tables in the owning process and keep the allocations
alive through the last replay. W2, scales, shared experts and draft experts
keep their matrix layouts.

The command writes `decode/kernel.json` below the output directory and
prints the manifest SHA-256. Keep this digest separately and verify it
before loading a graph. Device addresses are never part of the artifact.

For layer-local Engram projections, a negative head ID contributes zero
without reading either table.

## Vision

The [vision encoder](../../../models/deepseek_v4_1_flash/vision.py) is a BF16 ViT
with 32 blocks, width 1,024, 16 attention heads, and 14×14 RGB patches. Its
aligner groups 3×3 patch neighborhoods and projects them into the text
backbone's 5,120-channel embedding space.
