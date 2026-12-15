# DeepSeek V4.1 Flash batch-one decode

One Ascend A5 tensor-parallel group serves one request. A step verifies the anchor and up to five proposals, accepts a prefix, runs the three-layer DSpark drafter and commits five Markov proposals. The default group has eight ranks. Groups of two and four use the same entry.

The target runs all 40 layers. Layers 0 and 1 use sliding-window attention. Layers 2, 8 and 14 produce fresh C2A caches and indices. Layer 20 produces the C1A cache and indices. Layers 24, 28, 32 and 36 refresh the C1A indices. Intervening layers reuse their family's cache and indices. Engram runs on layers 1 and 14. The drafter consumes the concatenated residual means after layers 36, 37 and 38.

## Tensor ownership

Ranks replicate request state, routing inputs and router weights. The embedding tables and language-model output weights are sharded over vocabulary. Query heads and output-projection groups are contiguous shards. The router selects the same logical experts on every rank. The shared expert and the default routed experts use intermediate-axis sharding.

| Per-rank extent | TP2 | TP4 | TP8 |
| --- | ---: | ---: | ---: |
| Engram projection output columns | 12800 | 6400 | 3200 |
| Query heads | 32 | 16 | 8 |
| Output groups | 4 | 2 | 1 |
| MoE intermediate channels | 1152 | 576 | 288 |
| Physical W2 input channels | 1152 | 576 | 320 |
| Vocabulary entries | 64640 | 32320 | 16160 |

The decode entry accepts `--moe-placement tp|ep|ep_rep2`. The default is `tp`.

| Placement | Target routed weight bank | Draft default |
| --- | --- | --- |
| `tp` | One intermediate slice of every expert per rank | `tp` |
| `ep` | One full expert on rank `expert_id % world_size` | `ep` |
| `ep_rep2` | A full expert on its primary rank and a second full copy at a rank offset that varies by expert stripe | `full` |

EP requires the expert count to be divisible by the group size. Each local bank stores its primary experts in ascending logical ID order. In `ep_rep2`, the secondary experts follow in ascending order, with unused slots at the end of short shards. Each layer assigns active experts in router order to the less loaded replica, using the expert ID to break ties. A rebalance pass moves experts when their alternate rank has at least two fewer assignments. The selected rank serves every token routed to that expert in the step. With either optional target policy, `--draft-moe-placement ep|full` selects the draft bank layout. The `full` draft bank stores every expert on every rank and assigns active experts in round-robin order starting at a rank derived from the first active expert. The shared expert stays sharded for every placement.

Full routed experts use all 2304 intermediate channels. The mesh rounds rank partials to BF16 before summing. Changing which terms share a rank can change the final rounding.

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

The Engram operator compares both lookup banks, sharded projection and residual gating with Torch. The mesh test checks normalized rows, the HC inverse RMS, FP8 payloads and packed scale bytes. The projection test checks latent scale bytes. The MoE test checks compacted local weight slots, coefficients and the last scale pair of both the shared expert and the first active routed expert. A second MoE step consumes the first collapse and checks the next collapsed row and both sums of squares. Use `--exact-fixture` to require a bitwise match against Torch for the first output on a controlled eight-expert fixture.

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
