# DeepSeek V4.1 Flash batch-one decode

One Ascend A5 tensor-parallel group serves one request. A step verifies the anchor and up to five proposals, accepts a prefix, runs the three-layer DSpark drafter and commits five Markov proposals. The default group has eight ranks. Groups of two and four use the same entry.

The [resident TP8 entry](#resident-tp8-decode-with-seven-dspark-proposals) supports greedy and sampled decode from variable-length prefixes. It verifies eight rows per step and uses all target and draft weight banks of the 1017 checkpoint. The five-proposal entry remains the default.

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

Each rank owns consecutive output columns of both Engram projection weights and their group-32 scales. The ranks gather BF16 columns in rank order before residual gating. Layer 1 can start its lookup at step entry. Layer 14 can start its lookup once the Layer 1 gate completes. The decode flag `--engram-storage host|device` (alias `--engram-lookup`) selects host-backed lookup tables by default or device HBM.

Target and draft routed experts use MXFP4 weights with MXFP8 activations. Each UINT8 byte packs adjacent output columns, with the even column in the low nibble. W13 interleaves each 64-column gate strip with its matching 64-column up strip. Its physical layout per expert is `[W2_K / 64, 2, D / 2, 64]` bytes. Lane 0 owns the first 128 K rows of each K256 tile, and lane 1 owns the next 128. The group-32 scales follow the same gate/up column order and are packed as one MX_B_NN matrix per expert. W2 uses contiguous 256-column panels and its own MX_B_NN scales. At TP8, pad the last 32 gate/up columns and W2 rows with zeros and unit scales (code 127). Shared experts use MXFP8 weights in NZ order, with the W2 input axis padded to the same physical width. Activation scales use MX_A_ZZ. The target and draft use separate weights and recurrent cache state.

See [kernel coverage and compiler limits](kernel_support.md) for the PyPTO and C++ kernel boundaries.

## Development priorities

- **Performance target**: Minimize end-to-end batch-one decode latency on eight Ascend A5 ranks at 16K and 128K context lengths under the `host_build_graph` runtime.
- **Deferred performance work**: Multi-request batching and prefill are outside this directory's scope; TP2 and TP4 share the same graph for smaller-topology validation.
- **Compatibility requirements**: Preserve TP2, TP4, and TP8 execution with native MXFP4 routed MoE weights (`FP4E2M1X2` + `FP8E8M0`), MXFP8 shared MoE and attention projections, and full 40-layer target plus 3-layer DSpark drafter numerics.

## Decode graph

The decode entry requests `host_build_graph` by default across TP2, TP4 and TP8. The embedding, HC, projection, MoE and mesh stages use PyPTO. Target sparse attention, index scoring and selection call the A5 kernels under `kernels/`.

On C1A and C2A layers that reuse indices, `mega_qkv` combines Q-A and KV projection. After Q-A normalization, `query_publish` computes Q-B and publishes the window cache in the same mixed launch. Layers that compute indices, sliding-window attention and the drafter keep independent Q-A and KV projections.

Sparse attention passes partial outputs and softmax statistics to the output projection, which merges the partitions and applies inverse RoPE.

The embedding, attention output projection and MoE share a BF16 mesh with two alternating data banks. Each bank uses three completion counters. The six-row HC path sends three independent pairs of rows to each peer. Each pair has one sender per peer and increments its own counter on arrival. Embedding and the other HC shapes send the full active region and increment all three counters.

A reducer waits until its counter has accumulated one contribution from every peer for the current use of the bank. It sums BF16 partials in logical rank order in FP32 and rounds once to BF16. Embedding zero-fills the padded rows. Attention and MoE fuse the four-stream FP32 HC residual update into `mesh_reduce_hc_post`. Decode updates the logical rows and initializes residual scratch padding once before reuse. Standalone operators also update the padded residual streams with zero sublayer contribution.

At each attention-to-MoE boundary, the mesh reduction also collapses the four updated residual streams with the next pre-mix from Sinkhorn and records partial sums of squares for both the rounded collapse and the four FP32 streams. `hc_norm_quant` combines those partials to produce BF16 router inputs, OCP MXFP8 expert inputs, and the residual inverse RMS for Sinkhorn.

The same handoff feeds the next attention layer across ordinary MoE boundaries, including the three read-only DSpark captures. Target layers 0, 1 and 14 and draft layer 0 collapse their input after embedding or Engram and compute residual inverse RMS with `hc_rms`; the remaining 39 attention layers reuse the folded sum-of-squares records. The final target and draft heads retain their own normalization.

`proj_o_a_quant` rounds each latent tile to BF16 and quantizes it in the same task for the second projection. `shared_w13` and `shared_swiglu_quant` compute the MXFP8 shared expert in parallel with routing (`gate_select_compact`). `mega_moe` combines the routed W13 projection, SwiGLU, OCP quantization, W2 projection and weighted accumulation in one mixed kernel. Both AIV lanes expand FP4 weights to FP8 NZ and stream them to the Cube through L1 FIFOs. Each rank accumulates the shared and routed contributions in FP32 and rounds its partial to BF16.

Each rank runs 88 mesh exchanges per decode across TP2, TP4 and TP8 (two for target and draft embeddings, 43 after `proj_o_b`, and 43 after `mega_moe`).

## Entry points

With the project environment active, run the independent Torch comparisons on CPU with

```bash
python3 models/deepseek_v4_1_flash_lowlat/cpu_reference.py
python3 -m pytest models/deepseek_v4_1_flash_lowlat/validation.py
```

The distributed A5 operator entries are `comm_mesh.py`, `tp_embedding.py`, `o_proj_tp.py`, `moe_tp.py`, `engram.py` and `lm_head.py`. Each accepts `-p a5`, `--tp`, `-d` and `--compile-only`. The single-card `gate.py` entry checks target Top6 and draft Top3 selection and normalized weights against a Torch reference. It also checks compacted expert order, count and coefficients. The LM head entry checks target and draft logits and the padded exchange. The single-card `qkv_proj_rope.py` entry checks the packed window payload and scales byte for byte.

The full graph accepts `--weight-bank-size {1,40}` and `--draft-weight-bank-size {1,3}`. The default smoke fixture ties weights within each stack (1 target bank and 1 draft bank). For per-layer checkpoint weights, use `--weight-bank-size 40 --draft-weight-bank-size 3`. The default decode run reads back the recurrent state and checks the committed anchor, accepted IDs, draft tokens, confidences and proposal distributions across ranks.

The Engram operator compares both lookup banks, sharded projection and residual gating with Torch. The mesh test checks normalized rows, the HC inverse RMS, FP8 payloads and packed scale bytes. The projection test checks latent scale bytes. The MoE test checks compacted routes, coefficients and the last scale pair of both the shared expert and the first routed expert. A second MoE step consumes the first collapse and checks the next collapsed row and both sums of squares.

```bash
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

## Resident TP8 decode with seven DSpark proposals

One group of eight A5 ranks serves one prefilled DeepSeek V4.1 Flash 1017 request. Each rank owns eight attention heads, one output group, 288 intermediate channels per expert and 16,160 output vocabulary entries. Each rank also holds a complete input embedding table. The target verifies the anchor and seven proposed tokens. Acceptance determines the next anchor, the committed history and the cursor. The three-layer drafter and seven Markov iterations produce the next proposal set.

The entry uses the 1017 checkpoint's RMSNorm epsilon of `1e-20`, including the C2A compressor and window KV. The HC Sinkhorn regularizer uses `1e-6`. The entry requires all 40 target and three draft weight banks, the model's packed MX formats and the complete prefix state. Prefill, tokenization and serving transport are outside the entry.

### Build on the host

Use a Linux AArch64 environment with the A5 CANN toolkit, a C++17 compiler, OpenSSL development headers, PyPTO and an installed Simpler built from the matching source tree. Set `ASCEND_HOME_PATH` and `SIMPLER_ROOT` in that environment. Run from the repository root.

The host adapter uses Simpler's HBG task and heap layouts. The reference stack uses PyPTO `d02e3966a`, Simpler `bba607829` and PTOAS 0.80. Retain the A5 `sim` and `onboard` host_build_graph build directories under `$SIMPLER_ROOT/build/cache`, including their objects, linker commands and `compile_commands.json`. The build checks the runtime binaries before linking the adapter into the output directory. The installed runtime stays unchanged.

```bash
module=models.deepseek_v4_1_flash_lowlat.tp8_q8
export PYPTO_BUILD_JOBS=2
python3 -m "$module.build" --resident-q8 --output "$BUILD"
```

Choose a fresh directory for `BUILD`. This host-only command builds both PyPTO graphs and a shared weight placement kernel. The default image uses fused greedy heads. The `sampled/` image uses [two mixed kernels](kernel_support.md#full-distribution-sampling) for verification and proposal generation, retaining full distributions for rejection sampling. Files named `rank0.layout` through `rank7.layout` describe template input layouts and persistent communication windows. Pass `--max-seq-len N` to generate a template for a particular allocation. The default template holds 132,000 positions.

### Bind the prefix

Use the original 1017 checkpoint for the two Engram table shards and rank-major TP8 weights in the [model layouts](#tensor-ownership). Put one flat binary per input in `INPUTS`, named by the storage column in `rank0.layout`. The loader also accepts `WEIGHTS/<storage>.bin` for fields absent from `INPUTS`. The draft embedding and Markov vocabulary projection share the target embedding and language-model head.

Supply `target_embedding_weight` once as the eight contiguous vocabulary shards in rank order, forming a 129,280 by 5,120 BF16 matrix. Every rank loads the same file at offset zero. The target and draft share the allocation on that rank. This uses about 1.08 GiB of additional HBM per rank compared with keeping one input shard and removes two embedding exchanges per step. The output vocabulary projection remains sharded.

Each layout row after the header contains the argument mode, tensor name, storage name, byte offset, byte count, Simpler dtype, number of dimensions and the physical dimensions. Use the offsets for all eight ranks. The runner allocates outputs and windows. Supply the following additional data.

- Put the two Engram banks in their original safetensors shards 47 and 48. The loader slices them directly. Supply `INPUTS/hash.i32` as 129,408 little-endian int32 words shared across ranks. Pack the 129,280-entry token map, eight int64 multipliers, 48 primes and 48 offsets in layer order, then zero the remaining 16 words.
- Use three circular window pages and dense FP32 rotary tables of capacity `C` for both models. The runner derives `C` from `draft_cos` and binds all dependent shapes and rank offsets before loading weights. Use `ceil(C / 128)` prefix pages per table and five times that many 64-row units for each compressed or index pool. A new allocation size can reuse the same binaries.
- Supply complete, rank-major `state_tokens`, `state_meta`, `window_cache_pool`, `compressed_cache_pool`, `index_cache_pool`, `index_cache_scale_pool`, `state_cache_pool` and `draft_window_cache` files. The first eight int64 tokens per rank hold the unprocessed anchor and seven real proposals. Use the prefilled draft window that produced those proposals.
- Each metadata row begins with validity, generation, anchor position, committed position, proposal count, position limit and the last three committed input IDs in reverse order. Use the Engram pad ID 2 for unavailable history. Starting at word 16, store the seven FP32 distributions that produced the pending proposals, in order, with 129,280 entries per row. A greedy proposal has a one-hot distribution.

The anchor position equals the number of committed input tokens. It can be any integer within the available context, including values smaller than a window and values between page boundaries. The runner reserves room for the largest possible advance and another full verification block. For `S` steps, require `anchor + 8 * (S + 1) <= position_limit <= C <= 1048576`. With `--trace`, reserve at least 16 steps for the first request to cover warm-up and the independent trace. The actual cursor advances by one plus the number of accepted proposals.

### Select a sampling policy

Supply eight values per rank for `sampling_temperatures` (FP32), `sampling_top_ps` (FP32), `sampling_top_ks` (int32) and `sampling_seeds` (int32). All ranks must agree. The corresponding `--temperature`, `--top-p`, `--top-k` and `--seed` flags override a field for the entire replay. The runner records the effective inputs in `sampling.json`.

Zero temperatures select the fused greedy heads. A positive temperature selects the sampled graph, which applies the model's small-temperature cutoff per row. Nucleus filtering precedes top-k. Set top-p to 1 and top-k to 0 to disable both filters. Each target draw uses the live successor position. The seven dependent draft draws use the request's first sampling row and the new anchor. The legacy `sampling_positions` field remains in the input layout for compatibility.

Use paths without whitespace for the file-backed tensors. Check the input layout on the host with a fresh output directory.

```bash
python3 -m "$module.run" --build "$BUILD" --weights "$WEIGHTS" \
    --inputs "$INPUTS" --checkpoint "$CHECKPOINT" \
    --output "$BINDING" --prepare-only
```

### Run on eight allocated devices

Set `DEVICES` to the comma-separated device IDs allocated to the job. Each rank runs in its own process. Initial weight placement, eager warm-up and prefix restore happen outside the decode timer.

```bash
python3 -m "$module.run" --build "$BUILD" --weights "$WEIGHTS" \
    --inputs "$INPUTS" --checkpoint "$CHECKPOINT" \
    --output "$RESULTS" --devices "$DEVICES" --max-steps 64 --trace
```

The default request state is in `INPUTS`. Repeat `--request DIR` to restore up to eight independent states sequentially against the same weights, hash map, generation and page tables. Each directory supplies the eight state files. `--max-steps` accepts multiples of eight from 8 to 64. `--repeats` replays that request list in the same process. Treat the result directory as private because it contains file paths and generated token IDs.

For example, replay two prefixes in order with a shared allocation and a fixed sampling seed.

```bash
python3 -m "$module.run" --build "$BUILD" --weights "$WEIGHTS" \
    --inputs "$INPUTS" --checkpoint "$CHECKPOINT" \
    --request "$PREFIX_32K" --request "$PREFIX_128K" \
    --temperature 0.7 --top-p 0.95 --top-k 40 --seed 2026 \
    --output "$RESULTS" --devices "$DEVICES" --max-steps 64 --trace
```

### Execution and timing

One recorded submission executes eight dependent steps. Each step checks the replicas and publishes a receipt before its successor can read the state. The runner snapshots mutable inputs at group boundaries. On a rejected vote it can restore the last snapshot and replay once, checking any already delivered prefix. A second rejection or a changed prefix fails the run.

`summary.json` reports the following measurements across all requests. Its `requests` list gives the same metrics per prefix along with the actual initial `start_position`.

| Field | Interpretation |
| --- | --- |
| `host_inclusive_us` | Time from the earliest rank's first snapshot and submission to the last rank's final drain, divided by delivered steps. This includes retries and the rest of the group after EOS. |
| `median_receipt_us` | Median gap between successive live receipts. The first gap starts at host submission. |
| `observed_tps` | Delivered tokens through the first EOS divided by elapsed seconds. |
| `tps_if_five_hits` | Conditional rate for five accepted proposals plus one new token per step. Acceptance in the graph is data dependent. |
| `device_us_per_executed_step` | With `--trace`, the sum of the slowest rank's ACL stream event durations per group in a separate replay, divided by all executed steps. |

With `--trace`, a separate invocation writes per-rank DFX data, layer timestamps and mesh timestamps. Use `kernel_names.json` to associate the function IDs with the recorded kernels. See the [resident kernel boundaries](kernel_support.md#resident-tp8) for the grouping rules. Device event durations include in-stream waits and communication. The independent wall-clock and event replays cannot isolate host cost by subtraction.
