<!--
Copyright (c) PyPTO Contributors.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# DeepSeek V4.1 Flash single-request prefill and decode

One Ascend A5 tensor-parallel group serves one request. A step verifies the anchor and up to K proposals, accepts a prefix, runs the three-layer DSpark drafter and commits K Markov proposals. K defaults to five. The default group has eight ranks. Groups of two and four use the same entry.

The target runs all 40 layers. Layers 0 and 1 use sliding-window attention. Layers 2, 8 and 14 produce fresh C2A caches and indices. Layer 20 produces the C1A cache and indices. Layers 24, 28, 32 and 36 refresh the C1A indices. Intervening layers reuse their family's cache and indices. Engram runs on layers 1 and 14. The drafter consumes the concatenated residual means after layers 36, 37 and 38.

## Tensor ownership

Ranks replicate request state, routing inputs and router weights. The embedding tables and language-model output weights are sharded over vocabulary. Query heads and output-projection groups are contiguous shards. The router selects the same experts on every rank. Each rank evaluates its intermediate slice of the selected experts and shared expert.

| Per-rank extent | TP2 | TP4 | TP8 |
| --- | ---: | ---: | ---: |
| Engram projection output columns | 12800 | 6400 | 3200 |
| Query heads | 32 | 16 | 8 |
| Output groups | 4 | 2 | 1 |
| MoE intermediate channels | 1152 | 576 | 288 |
| Physical W2 input channels | 1152 | 576 | 320 |
| Vocabulary entries | 64640 | 32320 | 16160 |

Each rank owns consecutive output columns of both Engram projection weights and their group-32 scales. The ranks gather BF16 columns in rank order before residual gating. Layer 1 can start its lookup at step entry. Layer 14 can start its lookup once the Layer 1 gate completes. Decode keeps the lookup tables in device HBM by default. Use `--engram-storage host` (alias `--engram-lookup host`) to keep them in registered host memory. Both modes compute the lookup IDs on the NPU.

Target and draft routed experts use MXFP4 weights with MXFP8 activations. Each UINT8 byte packs adjacent output columns, with the even column in the low nibble. W13 interleaves each 64-column gate strip with its matching 64-column up strip. Its physical layout per expert is `[W2_K / 64, 2, D / 2, 64]` bytes. Lane 0 owns the first 128 K rows of each K256 tile, and lane 1 owns the next 128. The group-32 scales follow the same gate/up column order and are packed as one MX_B_NN matrix per expert. W2 uses contiguous 256-column panels and its own MX_B_NN scales. At TP8, pad the last 32 gate/up columns and W2 rows with zeros and unit scales (code 127). Shared experts use MXFP8 weights in NZ order, with the W2 input axis padded to the same physical width. Activation scales use MX_A_ZZ. The target and draft use separate weights and recurrent cache state.

See [kernel coverage and compiler limits](kernel_support.md) for the PyPTO and C++ kernel boundaries.

## Development priorities

- **Performance target**: Minimize end-to-end batch-one decode latency on eight Ascend A5 ranks at 16K and 128K context lengths under the `host_build_graph` runtime.
- **Deferred performance work**: Multi-request batching is outside this directory's scope. TP2 and TP4 share the same graph for smaller-topology validation.
- **Compatibility requirements**: Preserve TP2, TP4, and TP8 execution with native MXFP4 routed MoE weights (`FP4E2M1X2` + `FP8E8M0`), MXFP8 shared MoE and attention projections, and full 40-layer target plus 3-layer DSpark drafter numerics.

## Chunked prefill and decode handoff

`prefill_fwd.py` serves one prompt on TP2, TP4 or TP8. Call
`prepare_prefill_inputs` for each chunk, passing the previous plan as
`cache_state` and the committed prefix length as `start_pos`. Set
`max_seq_len` to cover the prompt and subsequent decode steps. Keep the same
decode-compatible cache pools and page tables across chunks. Each compressed
cache and its index share a page mapping. The three draft banks also share
one mapping.

Use `--dspark` to publish the draft window alongside the target caches.
After the last chunk finishes, call `prefill_utils.init_decode_handoff_state`
with the full prompt, its sampled next token and `cache_state=plan`. Handoff
requires the complete sliding window preceding the anchor in both the
target and the draft. A short replay can leave a gap in that window.
If you manage complete identity-mapped pools separately, supply both
`window_pages` and `prefix_pages` to declare that coverage explicitly.

## Engram setup and state

The decode entry takes two retained distributed tensors, `engram_scales` and `engram_payload`. Each rank holds the two layers in order, with `2 * ceil(engram_table_rows / TP)` rows of 8 scale bytes and 256 payload bytes each. Set `--engram-table-rows` to the per-layer capacity before compiling. The CLI smoke fixture uses synthetic inputs and a small table.

For a checkpoint, bind the packed scale and payload shards to a host communication domain. For device storage, compile `engram.init_engram_tables` with the same table capacity and TP size and include it in `extra_compiled` when preparing the Simpler worker. Allocate a matching device domain and run the initializer once with host scales, host payload, device scales and device payload in that order. Pass the two device tensors to every decode call. For host storage, pass the two host tensors directly. Keep the selected domain alive across steps.

Replace per-step `engram_ids` and `sampling_positions` uploads with these replicated checkpoint tensors. Shapes below exclude the leading TP axis.

| Input | Shape | Dtype |
| --- | --- | --- |
| `engram_token_map` | `[129280]` | INT32 |
| `engram_multipliers` | `[2, 4]` | INT64 |
| `engram_primes` | `[2, 24]` | INT32 |
| `engram_offsets` | `[2, 24]` | INT32 |

When creating, restoring or reusing a slot, initialize `state_meta[..., 7:10]` with the last three raw token IDs **before** the anchor, newest first. Fill missing entries with `-1`. Restore these fields from the committed prefix when migrating older state. The proposal format tag and probability offset stay at 6 and 16. Each verification step advances the history by the old anchor and the accepted draft prefix. Rejected drafts and the new anchor stay out of the history. Sampling uses the absolute positions computed by the decode graph.

## Decode graph

The decode entry requests `host_build_graph` by default across TP2, TP4 and TP8. The embedding, HC, projection, MoE and mesh stages use PyPTO. Target sparse attention, index scoring and selection call the A5 kernels under `kernels/`.

On the six- or eight-token TP8 NZ target with 384 routed experts, 30 reuse layers start with `mega_mesh_reuse_attn_tp8`. These are the five reuse layers in each C2A group (layers 3-7, 9-13 and 15-19) and all 15 C1A reuse layers. This mixed kernel reduces the preceding MoE partial, updates the residual, computes the HC coefficients and runs attention through O-B. The residual entering layers 37, 38 and 39 is captured for DSpark immediately after this kernel. The following `mega_mesh_moe_tp8` consumes the attention partial and HC coefficients.

On other C1A and C2A reuse paths, `mega_qkv` assigns the 20 Q-A and eight KV projection tiles to one worker group. After Q-A normalization, `query_publish` computes Q-B and publishes the window cache in the same mixed launch. Target layers that compute indices or use sliding-window attention keep independent Q-A and KV projections. The drafter also uses separate projections except on the TP8 NZ path with five or seven tokens and 128 draft experts, which fuses attention and MoE into two launches per layer.

Sparse attention passes partial outputs and softmax statistics to the output projection, which merges the partitions and applies inverse RoPE.

The embedding, attention output projection and MoE share a BF16 mesh with two alternating data banks. Each bank tracks one cumulative counter per target row pair, three at K=5 and four at K=7. Each exchange advances every counter by seven on TP8. At K=5 and on the unfused paths, each remote sender contributes one increment per pair. Embedding and the unpaired HC paths send the full active region and increment every counter in the bank.

The fused TP8 K=7 path signals completion separately for each source rank and row pair. The sender loads residuals and mixing coefficients during the transfer, drains the pipelines and fences the payload before writing the current epoch into the unused half of its 16-row slot. Each receiver waits for the exact epoch and clears it before the vector barrier. The local copy worker advances the cumulative counter by seven so the next unfused exchange observes the expected count. The intervening exchange in the opposite bank prevents a sender from reusing the slot before the receiver clears it.

For eight rows, 60 vector cores then process 20 strips of 256 columns in groups of three, three and two rows. Each reducer sums BF16 partials in logical rank order in FP32 and rounds once to BF16. Embedding zero-fills the padded rows. Attention and MoE fuse the four-stream FP32 HC residual update into `mesh_reduce_hc_post`. Decode updates the logical rows and initializes residual scratch padding once before reuse. Standalone operators also update the padded residual streams with zero sublayer contribution.

At each attention-to-MoE boundary, the mesh reduction also collapses the four updated residual streams with the next pre-mix from Sinkhorn and records partial sums of squares for both the rounded collapse and the four FP32 streams. `hc_norm_quant` combines those partials to produce BF16 router inputs, OCP MXFP8 expert inputs, and the residual inverse RMS for Sinkhorn.

The same handoff feeds the next attention layer across ordinary MoE boundaries, including the three read-only DSpark captures. Target layers 0, 1 and 14 and draft layer 0 collapse their input after embedding or Engram and compute residual inverse RMS. The remaining 39 attention layers reuse the folded sum-of-squares records. The final target and draft heads retain their own normalization.

`proj_o_a_quant` rounds each latent tile to BF16 and quantizes it in the same task for the second projection. `shared_w13` and `shared_swiglu_quant` compute the MXFP8 shared expert in parallel with routing (`gate_select_compact`). `mega_moe` combines the routed W13 projection, SwiGLU, OCP quantization, W2 projection and weighted accumulation in one mixed kernel. Both AIV lanes expand FP4 weights to FP8 NZ and stream them to the Cube through L1 FIFOs. Each rank accumulates the shared and routed contributions in FP32 and rounds its partial to BF16.

Each rank runs 88 mesh exchanges per decode across TP2, TP4 and TP8 (two for target and draft embeddings, 43 after `proj_o_b`, and 43 after `mega_moe`).

Compile with `--greedy` when every row of the request uses greedy sampling.
All ranks then exchange the winning target scores and token IDs and retain the first
target BF16 logits row. The draft keeps its base logits on the vocabulary
owner. Each of the K Markov steps exchanges winners after adding the
predecessor bias. Equal scores select the lowest global token ID.

The default recurrent state includes dense proposal probabilities for
callers that read those bytes. With `--compact-greedy-proposals`, the state
encodes a greedy proposal as a point mass at its stored token ID. Stochastic
verification can consume either representation, including after a change in
sampling policy. Use the default graph for positive-temperature or mixed
sampling. It retains the vocabulary distribution and applies top-k and
top-p filters.

Before handing live recurrent state to an older graph, check that no live slot
has pending point-mass proposals. Drain those proposals with a graph that
understands the format tag or rebuild the slot from its committed prefix
before handing it to a dense-only reader.

## Verified output and latency replay

For TP8 greedy generation, compile with `--tp 8 --routed-layout nz --spec-tokens 7 --greedy`. The Python entry defaults to verified acceptance even when its caller selects the seven-proposal width through the CLI. Only consume `accepted_ids[rank, request, :accepted_counts[rank, request]]`. The last ID is the next pending anchor, also returned in `last_sampled`. The Markov `draft_ids` are proposals for the next step.

Verification stops at the first rejection, the bonus sample, or the first target EOS (ID 1 for the 1017 checkpoint). The accepted count includes that boundary token. Engram history includes the old anchor and verified drafts preceding the boundary. On EOS the slot becomes inactive, the draft count is zero and no new proposals are committed. Stop dispatching the request and initialize a new generation before reusing its slot.

The CLI option `--lowlat-fixed-five` explicitly selects latency replay. Python benchmarks must pass `latency_replay=True` at compile time. With seven proposals, replay takes the first five stored drafts and the target token at row 5 (zero-based), for six outputs per full step. Earlier builds counted the target in the five. Recompile before comparing measurements. If fewer than five proposals are available, replay uses them all and one target token. Replay ignores rejection and EOS. For a fixed output budget, retain the requested prefix of the final step and record its full accepted count separately. Do not use replay output for text generation or token accuracy. Compile separate artifacts and initialize fresh state for each mode. Loading a runtime directory reuses its compiled policy.

## Entry points

With the project environment active, run the independent Torch comparisons on CPU with

```bash
python3 models/deepseek_v4_1_flash_lowlat/cpu_reference.py
python3 -m pytest models/deepseek_v4_1_flash_lowlat/cpu_reference.py
```

Run `prefill_fwd.py` with `-p a5 --tp 2`, `--tp 4` or `--tp 8`. Set
`--capacity` for the compiled chunk size and `--query-lens` for the live
token count. The standalone prefill entries are `prefill_swa.py`,
`prefill_c2a_full.py`, `prefill_c2a_reuse.py`, `prefill_c1a_full.py`,
`prefill_c1a_reindex.py`, `prefill_c1a_reuse.py`, `prefill_moe.py` and
`prefill_layer.py`. All support `--compile-only`.

The distributed A5 operator entries are `comm_mesh.py`, `tp_embedding.py`, `o_proj_tp.py`, `moe_tp.py`, `engram.py` and `lm_head.py`. Each accepts `-p a5`, `--tp`, `-d` and `--compile-only`. The single-card `gate.py` entry checks target Top6 and draft Top3 selection and normalized weights against a Torch reference. It also checks compacted expert order, count and coefficients. The LM head entry checks target and draft logits and the padded exchange. The single-card `qkv_proj_rope.py` entry checks the packed window payload and scales byte for byte.

To compile the experimental seven-proposal TP8 path, pass `--tp 8 --routed-layout nz --spec-tokens 7`. The default `--spec-tokens 5` keeps six target rows, five draft rows and one sparse attention pass. K=7 uses eight target rows and seven draft rows. For a full eight-row batch in the fused reuse kernel, all 32 clusters process one compressed partition each. Clusters 16-23 also handle the window for the same token, reusing the query in L1. They decode compressed KV during query normalization and stage the window during Q-B. The mixed barrier after Q-B makes both KV tiles available to Cube. Separate score buffers in UB and probability buffers in L1 let Cube compute window scores while the vector cores run softmax on the compressed partition. Cube writes the eight live heads of each partition directly to the merge buffer. The vector cores write the softmax statistics before the merge barrier. Other TP8 sparse attention launches cover the extra eight partitions with a second pass on the first eight clusters. The mesh, expert buffers and sampling state are sized at compile time. Create fresh recurrent state when switching widths. A checkpoint trained with a five-token draft block can have a different acceptance rate at K=7.

The full graph accepts `--weight-bank-size {1,40}` and `--draft-weight-bank-size {1,3}`. The default smoke fixture ties weights within each stack (1 target bank and 1 draft bank). For per-layer checkpoint weights, use `--weight-bank-size 40 --draft-weight-bank-size 3`. The default decode run reads back the recurrent state and checks the committed anchor, accepted IDs, draft tokens, confidences and proposal distributions across ranks.

The Engram entry checks exact INT32 lookup IDs for both layers against PyTorch, including a prefix boundary and inactive rows. It compares host and device lookups, sharded projection and residual gating against the same reference. The check covers a partial final copy tile on each rank.

The mesh test checks normalized rows, the HC inverse RMS, FP8 payloads and packed scale bytes. The projection test checks latent scale bytes. The MoE test checks compacted routes, coefficients and the last scale pair of both the shared expert and the first routed expert. A second MoE step consumes the first collapse and checks the next collapsed row and both sums of squares.

```bash
python3 models/deepseek_v4_1_flash_lowlat/engram.py -p a5 --tp 2
python3 models/deepseek_v4_1_flash_lowlat/comm_mesh.py -p a5 --tp 2
python3 models/deepseek_v4_1_flash_lowlat/decode_fwd_lowlat.py -p a5 --tp 2 \
    --num-routed-experts 6 --draft-routed-experts 3 --compile-only
python3 models/deepseek_v4_1_flash_lowlat/decode_fwd_lowlat.py -p a5 --tp 8 \
    -d 0,1,2,3,4,5,6,7 --enable-chip-swimlane 4
```

For the TP8 16K and 128K benchmarks, set the committed prefix length with `--start-pos`:

```bash
PYPTO_BENCH=1 PYPTO_BENCH_WARMUP=10 PYPTO_BENCH_ROUNDS=100 SIMPLER_DEVICE_STRACE_ENABLE=1 \
    python3 models/deepseek_v4_1_flash_lowlat/decode_fwd_lowlat.py -p a5 --tp 8 -d 0,1,2,3,4,5,6,7 --start-pos 16384
PYPTO_BENCH=1 PYPTO_BENCH_WARMUP=10 PYPTO_BENCH_ROUNDS=100 SIMPLER_DEVICE_STRACE_ENABLE=1 \
    python3 models/deepseek_v4_1_flash_lowlat/decode_fwd_lowlat.py -p a5 --tp 8 -d 0,1,2,3,4,5,6,7 --start-pos 131072
```

Recurrent state advances continuously across the 10 warmup and 100 timed dispatches. The fixture sizes its page tables and RoPE tables to `STATE_LIMIT`, reserving room for the maximum accepted prefix at every dispatch and one additional verification step.
