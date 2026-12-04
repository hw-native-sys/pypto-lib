# DeepSeek V4.1 Flash

This directory documents the Ascend A5 implementation in
[`models/deepseek_v4_1_flash/`](../../../models/deepseek_v4_1_flash/config.py).
It includes the text backbone, prefill and decode forwards, DSpark speculative
decoding, and a separately callable vision encoder. Operator entries provide
Torch references and standalone validation; forward entries compose those same
operators.

## Development priorities

| Field | Current priority |
| --- | --- |
| Performance target | Decode with 4 query tokens per request, batch sizes 8, 16, 32, and 64, 128K context, and an EP64-equivalent MoE workload. Prefill with DP1/CP1 attention using full attention weights, a single 2,048-token chunk after a 128K prefix, and an EP8-equivalent MoE workload. Apply optimizations to the shared implementation across all attention layers and adapt all affected callers. |
| Deferred performance work | Performance tuning for other token counts and prefill parallel configurations remains secondary to these targets; correctness and the shared fused output projection / HC-post implementation remain required. |
| Compatibility requirements | Preserve correctness and interface contracts for already supported paths, including other token counts and DP/CP configurations. Update affected callers to use revised shared implementations. The optimized C++ routed FFN requires A5 device execution; simulation requests fail explicitly rather than selecting a different numerical implementation. |

## Model configuration

[`config.py`](../../../models/deepseek_v4_1_flash/config.py) owns the model
preset, layer schedule, and parallel configuration. The tensor specs in each
operator define its executable storage and layout contracts.

| Property | Configuration |
| --- | --- |
| Text backbone | 40 layers, hidden width 5,120, vocabulary 129,280 |
| Attention | 64 heads, head width 512, rotary width 64, sliding window 128 |
| Projections | Query LoRA rank 1,280; output LoRA rank 1,024 in 8 groups |
| MoE | 384 routed experts, top-6 routing, one shared expert; intermediate width 2,304 |
| Hyper-connections | 4 streams; persistent hidden state is FP32 |
| Context ceiling | 1,048,576 positions, with 128-token cache pages |
| Engram | At layers 1 and 14, prefill and decode use hash IDs to fetch FP8 embedding rows and their E8M0 scales from the owning rank's host-memory shards, then dequantize the rows on device. |
| DSpark | 3 speculative tokens plus one verification row per request. The default per-rank decode capacity is 16 requests, or 64 local verification rows. |

Quantized projection paths use MXFP8 weights and activations; routed expert
weights use packed MXFP4. Scale tensors use the owning operator's MX layout.
Norms, residual mixing and unquantized weights retain their
specified BF16 or FP32 types. Checkpoint metadata alone does not describe every
runtime tensor's dtype.

On Ascend 950, backbone SWA, C1A, C2A and DSpark draft attention call the same
[CCE sparse attention kernel](../../../models/deepseek_v4_1_flash/kernels/sparse_attention.cpp)
through [the PyPTO extern bindings](../../../models/deepseek_v4_1_flash/flashmla.py).
Decode fuses QKV projection and SWA cache writes. Compression and O-A use PyPTO DSL operators. The CCE
source adapts the [DeepSeek FlashMLA contributors' Ascend implementation](https://github.com/deepseek-ai/FlashMLA/tree/bfba1fdfafc28fd9eb9b8e91319033976339940c/csrc/ascend_kernels/prefill/sparse)
under the MIT license reproduced in the kernel header.

Q-B passes unrotated BF16 heads. Attention rotates the final 32 interleaved
pairs once, without another Q RMSNorm. It applies inverse RoPE to the result and
writes the FP8 payload in head order. For each 32 channels, the UE8M0 scale
is the smallest power of two at least as large as `max(amax, 1e-4) / 448`.
Two adjacent codes share one int16, with the lower channel group in the low byte.
The [Ascend FlashMLA scale layout](https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/csrc/api/fused_norm_rope_attn_rope_cast_fwd.cpp)
is physically `[512, align_up(T, 16)]` for 64 heads, or logically
`[T, 8, 64]` with token stride one in int16 units. O-A loads the scale
pairs into L1 in MX order and bounds payload loads by the active row count.

All tiles, including partially masked compressed and draft tiles, use
FlashMLA's deferred softmax rescaling threshold of 6.

Both phases persist KV in the packed layouts below. Decode gathers physical rows directly.
Prefill follows [DeepInfer's V4.1 KV preparation and sparse attention](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/attn.py):
it snapshots historical SWA rows before overwriting persistent slots, stages the current
normalized and rotated SWA in BF16 before quantization, and loads the compressed suffix
once per KV-source segment. Only the last window of each request is persisted. Subsequent
layers refresh their SWA slices and reuse the compressed suffix. Reindex rebuilds the
merged indices; reuse keeps them. Prefill attention reads workspace-relative indices from
one contiguous BF16 table and still emits MXFP8 for O-A. The workspace is temporary;
handing the persistent pools to decode requires no conversion.

All six prefill attention entries call `prefill_attention_output`, which passes the
BF16 table to `attend_prefill_mxfp8` and the `_bf16_attention` extern:

| Prefill layer | Serving implementation |
| --- | --- |
| SWA | [prefill_swa](../../../models/deepseek_v4_1_flash/prefill_swa.py) |
| C1A full / reindex / reuse | [full](../../../models/deepseek_v4_1_flash/prefill_c1a_full.py), [reindex](../../../models/deepseek_v4_1_flash/prefill_c1a_reindex.py), [reuse](../../../models/deepseek_v4_1_flash/prefill_c1a_reuse.py) |
| C2A full / reuse | [full](../../../models/deepseek_v4_1_flash/prefill_c2a_full.py); [reuse](../../../models/deepseek_v4_1_flash/prefill_c2a_reuse.py) shares the C1A reuse implementation with C2A metadata |

The prefill serving inputs distinguish ordered physical load slots (`history_slots`,
`main_slots`), the physical-to-workspace lookup for compressed selection (`main_map`),
and per-query workspace indices (`window_indices`). A negative store slot suppresses
persistent publication only; the current row remains visible in BF16. Any different
encoder and replay query layouts need their own window indices, load lists and compressed
slot lookup. The old post-attention `window_restore_slots` copy is no longer part of
the forward ABI. Pass an allocator-owned `window_block_table` to `prepare_prefill_inputs`
for a rolling SWA pool; resuming a request must preserve its page mapping and cache.
If SWA history is empty or was truncated, set `swa_valid_start` to the first
readable absolute SWA position (one value or one per request). For an empty
window at a nonzero `start_pos`, pass `start_pos` itself. Earlier SWA rows are
masked before page lookup; the compressed history and absolute RoPE positions
remain available. The default, zero, keeps all available history.

| Cache | Payload | Inline scales | Bytes per row |
| --- | --- | --- | ---: |
| SWA (including DSpark draft KV) | 512 E4M3 values | 16 UE8M0 codes, group 32 | 528 |
| C1A and C2A | 256 bytes of E2M1 pairs, even channel in the low nibble | 32 E4M3 scales, group 16 | 288 |

Compressed payloads are quantized against the rounded E4M3 scale.
Backbone decode passes physical indices into the packed SWA and optional compressed pools.
DSpark follows [DeepInfer's DFlash attention call](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/attn.py#L1108-L1123):
it passes the draft window and its noncausal indices, with no compressed keys.
Both context and draft-step KV are published in the 528-byte SWA format. In all
paths Q-B emits unrotated BF16 and O-A consumes the fused MXFP8 result directly.
Rebuild any prefix pages stored with the previous BF16 scale format before use.

## Attention schedule and cache ownership

Layer numbers below are zero-based. All attention stages include the sliding
window; C1A and C2A also attend to selected compressed-cache entries.

| Layers | Family | Cache and selection behavior |
| --- | --- | --- |
| 0–1 | SWA | Sliding-window attention |
| 2–19 | C2A, ratio 2 | Full paths at 2, 8, and 14; intervening layers reuse their source's cache and selection |
| 20–39 | C1A, ratio 1 | Full path at 20; reindex at 24, 28, 32, and 36; other layers reuse |

A **full** path projects and publishes KV, updates compression and index state,
and selects entries for attention. **Reindex** reuses the source KV cache and
computes a new selection. **Reuse** consumes existing KV and selection state.
The source-layer tables in `config.py` determine ownership; these are different
roles in one forward, rather than interchangeable execution options. C2A reuse
uses the shared C1A reuse kernels with ratio-2 metadata.

## Execution structure

Prefill composes embedding and metadata preparation, the configured attention/MoE
layer schedule, HC collapse, RMSNorm, and vocabulary projection, and samples the
last query row per request. The reusable `decode_fwd` and its L3 entry
run only the backbone, retaining final HC state and DSpark target taps. DSpark
composes the output head and sampling after that backbone. `lm_head` writes
FP32 logits in place; the prefill rows (both the forward tail and the resident
generation head) sample through `sample` (`sample.py`). DSpark uses
device-side rejection sampling for target verification. Engram contributes at its configured
layers. A layer follows this structure:

```text
HC state → HC pre-mix / attention norm → Q/KV projection and KV RoPE
         → cache publication / compression / selection as required
         → Q RoPE + sparse attention + inverse O RoPE → output projection + HC post
         → HC pre-mix / router → shared and routed experts → combine / HC post
```

HC-post retains its completed residual state in FP32 for the next HC-pre.
HC collapse rounds its FP32 sum to BF16 before RMSNorm and quantized
projections. HC coefficients and residual mixing remain FP32.

The output projection uses the fused O-B + HC-post implementation in
[`o_proj.py`](../../../models/deepseek_v4_1_flash/o_proj.py).
Attention entries own chunk scheduling and dependencies around that shared
implementation. MoE dispatches local token rows to EP expert owners and combines
the results back into the local HC state.

DSpark K=3 uses rejection sampling. Callers retain the INT32
`state_meta` tensor with `REJECTION_STATE_META_WIDTH` columns per request
slot across bootstrap and decode. The state includes three full-vocabulary
FP32 proposal distributions. The first draft block uses the same proposal
sampler as subsequent decode iterations.

## Parallel configuration

| Component | Contract |
| --- | --- |
| Attention weights | Full weights on every rank; no attention TP |
| Prefill CP | `--cp 1/2/4/8`; CP1 uses local attention, CP>1 uses head-tail query placement and KV publication across peers |
| MoE EP | `--ep 2/4/8`; EP1 is unsupported |
| Prefill DP | `DP_SIZE = EP_SIZE // CP_SIZE`; CP must divide EP |
| Decode attention | CP1. Each rank owns its requests, KV caches, and compressor state |
| Decode MoE | Dispatch across the EP group and return results to the originating rank |
| LM-head TP | `--lm-head-tp 1/2/4/8` partitions the vocabulary projection independently of attention. The forward requires `EP_SIZE % LM_HEAD_TP_SIZE == 0` |

For prefill, at CP1, each DP group may pack multiple independent requests. At CP>1, each DP
group supports one request. Different DP groups own independent requests and
cache state. The standalone attention entries can run CP1 on a single device;
layer and forward entries also compose EP MoE and require multiple devices.

For a sequence divided into `2 * CP` contiguous segments, CP rank `r` owns
segments `r` and `2 * CP - 1 - r`. Thus CP2 assigns segments `(0, 3)` to rank 0
and `(1, 2)` to rank 1. Metadata restores chronological KV order and the caller's
row order. CP1 avoids the CP communication path.

Prefill supports a nonzero preceding sequence length for chunked continuation.
This requires the caller to preserve matching cache and compressor state;
a prefix length does not populate that state or provide a prefix-cache manager.
The checkpoint `generate` entry currently requires CP1.

Contiguous LM-head TP groups exchange selected hidden rows, compute vocabulary
shards, and return results to the row owners.

## Entry points and validation

| Purpose | Entry files |
| --- | --- |
| Prefill attention | `prefill_swa.py`, `prefill_c1a_full.py`, `prefill_c1a_reindex.py`, `prefill_c1a_reuse.py`, `prefill_c2a_full.py`, `prefill_c2a_reuse.py` |
| Decode attention | Corresponding `decode_swa.py`, `decode_c1a_*` and `decode_c2a_*` files |
| Layer composition | [`prefill_layer.py`](../../../models/deepseek_v4_1_flash/prefill_layer.py), [`decode_layer.py`](../../../models/deepseek_v4_1_flash/decode_layer.py) |
| Text forward | [`prefill_fwd.py`](../../../models/deepseek_v4_1_flash/prefill_fwd.py), [`decode_fwd.py`](../../../models/deepseek_v4_1_flash/decode_fwd.py) |
| DSpark forward | [`l3_prefill_fwd_dspark`](../../../models/deepseek_v4_1_flash/prefill_fwd.py) and [`l3_decode_fwd_dspark`](../../../models/deepseek_v4_1_flash/decode_fwd_dspark.py) |
| Shared operators | `hc.py`, `qkv_proj_rope.py`, `compressor.py`, `flashmla.py`, `o_proj.py`, `engram.py`, `lm_head.py`, and `sample.py` |

MegaMoE uploads routed FP4 weights in ZN order with per-expert DN scales.
The upload adds six to finite supported weight exponents to compensate the
FP4-to-FP8 expansion; 255 is preserved and codes 249–254 are rejected.
Shared FP8 weights use NZ with MX_B_NN scales. The split expert kernels keep
their existing input layout. Native checkpoint loading converts directly from
the checkpoint bytes before execution.

The DSpark `--packed-routed-weights` switch selects the compiled parameter
shape. Both parameter shapes use the same resident MegaMoE weight bytes.
Recompile old MegaMoE artifacts before replaying them with this upload path.

`prefill_fwd.py` defaults to `l3_prefill_fwd_dspark`, which writes the prompt's
draft KV. Use `l3_prefill_fwd` for target-only prefill. Before the first
`l3_decode_fwd_dspark` call, initialize each live request's slot on its rank.

- Set `slot_ids[request]` to the slot and match `generations[request]` to
  `state_meta[slot, STATE_GENERATION]`. Set the slot ID to `-1` for inactive
  requests.
- Store the token sampled by prefill in `state_tokens[slot, 0]`. Set
  `STATE_ANCHOR` and `STATE_COMMITTED` to the committed prompt length, which
  is also the sampled token's zero-based position.
- Set `STATE_LIMIT` to the exclusive position limit and `STATE_DRAFT_COUNT`
  to `0`, then set `STATE_VALID` to `1`.

The DSpark decode fixture defaults to one request per rank. Use
`--active-requests 16 --start-pos 8192` for 64 verification rows per rank with
an 8K prefix. Set `DECODE_BATCH` in `config.py` before compiling for a
different per-rank capacity and use the same value when replaying the
artifact. For example, `DECODE_BATCH = 64` with `--active-requests 64`
uses 256 verification rows per rank.

In a multi-step DSpark fixture, `build_tensor_specs` keeps the fixed page tables
and intermediate outputs on device between dispatches. Slot and generation IDs,
Engram history, sampling controls, and accepted IDs and counts remain available
to the host at each step. Pass `host_step_tensors=("target_c1a_table", "x_hc")`,
for example, to update that table and inspect that output at each step.
A caller supplying checkpoint-backed specs can apply the same placement with
`decode_fwd_dspark.configure_decode_workspace(specs, decode_steps=n, host_step_tensors=...)`
before preparing its worker.
`golden.run(..., return_tensors=True)` also returns the final resident state and
outputs after the last dispatch.

The low-latency resident launcher uses the model's direct-resident
builder with stock PyPTO. Set `DSPARK_RESIDENT_GENERATED_DIR` to the generated
resident headers, `DSPARK_RESIDENT_BRIDGE_DIR` to the percounter launch barrier
header directory, and `PYPTO_PROG_BUILD_DIR` to the artifact cache. The model
binds the resulting host extension to the rank's existing stream and packet
arena during setup. Set `DSPARK_RESIDENT_LEGACY_CTYPES=1` before setup and pass
the legacy host library to select the comparison arm.

The direct artifact enables all 29 PyPTO-generated sub-kernels by default. Set
`DSPARK_STAGE2_PYPTO_LEAVES=0` before rank setup to compile the native-only
comparison arm under the same typed host launcher. The selector is a build
input and produces a distinct cache entry.

The six standalone decode attention entries accept explicit request starts and
query lengths through `--start-pos` and `--query-lens`. Both lists have one
comma-separated value per request. Their lengths and sum determine the request
and token counts. For example, batch 64 with four query tokens per request
uses 64 starting positions and 64 query lengths of `4` (256 tokens).
Query blocks must remain within the model position range.

For prefill attention, `--tokens` is capacity per DP group, before CP partitioning.
`--query-lens '65,31;96'` describes two requests in DP0 and one in DP1;
`--start-pos '127,0;256'` supplies their respective preceding lengths.
Commas separate requests and semicolons separate DP groups. `--requests` provides
a balanced split when explicit query lengths are omitted. The forward entry
uses `--capacity` for the number of input tokens per DP group in a chunk.
For chunked forward prefill, reserve the per-request history with `max_seq_len`
in `build_tensor_specs` (`--max-seq-len` on the command line). Keep this value
and the request-slot order fixed for the prepared worker so later chunks see
the same RoPE rows and physical KV pages. The bound includes the prefix and
all tokens appended during the session.

For example, these commands generate SWA artifacts without executing devices:

```bash
python models/deepseek_v4_1_flash/prefill_swa.py -p a5 --cp 1 --tokens 512 --compile-only
python models/deepseek_v4_1_flash/prefill_swa.py -p a5 --cp 2 --tokens 1024 --compile-only
```

Use allocated devices for execution and consult each entry's `--help` for its
options. See the [compile/runtime workflow](../../run-and-validate/compile-runtime-workflow.md)
and [golden harness](../../run-and-validate/golden-harness.md) for artifact and
comparison behavior. Standalone operators compare against Torch references.
The prefill, decode, and DSpark decode smoke entries use `golden.run`
without a full numerical golden.
Forward smoke fixtures exercise composition and execution; they do not establish
checkpoint-level generation accuracy or a complete numerical forward golden.
The configured context ceiling and supported parallel-size choices are not a
claim that every size/sequence-length combination has been device validated.

## Vision

[`vision.py`](../../../models/deepseek_v4_1_flash/vision.py) provides a BF16 ViT
and visual aligner on A5. The released profile has 32 blocks, width 1,024,
16 attention heads, and 14×14 RGB patches. The aligner packs 3×3 neighborhoods
and projects them to 5,120-channel language embeddings.

`VisionEncoder` accepts preprocessed CPU BF16 patches and a patch-grid shape;
`load_vision_weights` loads the vision and aligner checkpoint tensors. One call
processes one image. The caller owns resizing, normalization, image delimiters,
and insertion of aligned rows into the language input. Vision has separate 2D
RoPE tables. This callable component does not itself provide an end-to-end
multimodal serving pipeline.

The standalone entry defaults to a reduced two-layer Torch comparison;
`--checkpoint` selects the released profile and weights, while `--patches` and
`--grid` supply preprocessed input.
