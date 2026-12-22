# Qwen3.8-27B

`models/qwen3_8_27b_w8a8/` implements W8A8 Gated DeltaNet and gated-attention
operators, decoder layers, and text prefill/decode entries. Packed prefill
uses separate convolution/recurrent state rows and paged K/V ownership for
each request. Model and serving integration remain under development.

Qwen3.8-27B interleaves three Gated DeltaNet layers with one gated-attention
layer, `LLLA` repeated sixteen times over 64 layers, so 48 of its layers run the
operators in this directory.

Run the commands below from the repository root with the root on `PYTHONPATH`
(for example, `export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"`).

## Model configuration

[config.py](../../../models/qwen3_8_27b_w8a8/config.py) carries the values from the
published `config.json` under their HuggingFace names, so they can be checked
against it without a translation table. The prefill and decode factories
default to `QWEN3_8_27B`. Pass `config=QWEN3_5_0_8B` to use the
[Qwen3.5-0.8B dimensions](../qwen3_5_0_8b/index.md#serving-interface).

| Property | Value |
| --- | --- |
| Hidden size | 5120 |
| Layers | 64 — 48 linear attention, 16 full attention (`full_attention_interval = 4`) |
| Linear-attention heads | 48 value, 16 QK (`linear_num_value_heads`, `linear_num_key_heads`) |
| Linear-attention head dim | 128 for both key and value |
| Short convolution | depthwise, kernel 4, over all 10240 q/k/v channels |
| Chunk length | 128 — our tiling choice, not a model constant |
| Platform | Ascend A2/A3 (`-p a2a3`) and A5 (`-p a5`) for kernel and model entries. End-to-end serving on A5 remains unvalidated. |
| Quantization | W8A8 QKV and Z projections with per-channel INT8 weights and per-token INT8 activations. The A/B projections, gated RMSNorm output, and output projection use BF16. |

Grouped-query attention is the shape that matters here: value head `h` reads key
head `h // 3`. q and k carry 16 heads; v, beta, the gate, the state and the
output are per value head.

## Serving interface

As in the DeepSeek model, pypto-lib owns the L3/HOST entries and the kernel
capability manifest. Serving supplies runtime dimensions and buffers; it does
not redefine the kernel signatures. Qwen's factories specialize the fixed
prefill extent, owner count, decode batch and resident cache extents:

| Module | Entry factory | Computation |
| --- | --- | --- |
| [prefill_text_fwd.py](../../../models/qwen3_8_27b_w8a8/prefill_text_fwd.py) | `build_l3_kernel(t, rows=..., max_pages=..., kv_layer_stride=..., state_count=...)` | Packed text prefill, updated caches and selected logits |
| [decode_fwd.py](../../../models/qwen3_8_27b_w8a8/decode_fwd.py) | `build_l3_kernel(batch, max_pages=..., kv_rows=..., state_count=..., active_rows=...)` | Decoder layers over stacked weights and layer-specific cache descriptors |
| [embedding.py](../../../models/qwen3_8_27b_w8a8/embedding.py) | `build_l3_kernel(batch)` | Token embedding |
| [rms_lm_head.py](../../../models/qwen3_8_27b_w8a8/rms_lm_head.py) | `build_l3_kernel(batch)` | Final normalization and vocabulary logits |

Each factory returns a `pl.jit.host` entry calling the existing L2 compute
implementation. The forward entries declare convolution, recurrent and K/V
cache tensors as `pl.InOut`; serving keeps these buffers device-resident.
Parameters are declared as inputs, then `pl.InOut`, then outputs, with scalars
last, and every writable tensor comes back in that declaration order, so a
caller building the call positionally passes the caches before the outputs.
Weights stack on the row axis in global-layer order for common tensors,
GDN-layer order for linear-attention tensors, and attention-layer order for
full-attention tensors. The caller owns request metadata and cache allocation.

[serving_contract.py](../../../models/qwen3_8_27b_w8a8/serving_contract.py) is
importable without PyPTO and describes scheduling and shape limits. It requires
exact fused prefill extents: padding must not update a live recurrent state.
Fused extents are multiples of 2048 tokens, up to 32768, and each packed owner
contributes spans aligned to 256 tokens. Decode batches are padded to a multiple
of 16, at most 128 rows. These are implementation limits; the complete serving
path has been validated at a 2048-token extent with two concurrent requests.

## The operators

The layer's core is the chunked delta rule, split the way the reference
PTO-ISA implementation splits it. Each file is a standalone entry point. The
first six are the delta rule; the rest are the block around it, in the order
the block runs them.

| Operator | What it computes |
| --- | --- |
| [chunk_cumsum.py](../../../models/qwen3_8_27b_w8a8/chunk_cumsum.py) | chunk-local prefix sum of the gate logits |
| [scaled_dot_kkt.py](../../../models/qwen3_8_27b_w8a8/scaled_dot_kkt.py) | the gated key-key matrix `A`, strictly lower triangular |
| [solve_tril.py](../../../models/qwen3_8_27b_w8a8/solve_tril.py) | `(I + A)^-1` per chunk with FP16 cube operands and FP32 accumulation |
| [wy_fast.py](../../../models/qwen3_8_27b_w8a8/wy_fast.py) | the WY representation, `W` and `U` |
| [chunk_h.py](../../../models/qwen3_8_27b_w8a8/chunk_h.py) | the inter-chunk state recurrence and `V_new` |
| [chunk_o_pipe.py](../../../models/qwen3_8_27b_w8a8/chunk_o_pipe.py) | the sum of the decayed state projection and causal intra-chunk attention |
| [quant_x.py](../../../models/qwen3_8_27b_w8a8/quant_x.py) | per-token int8 quantisation of the hidden states, shared by the projections that read them |
| [in_proj_qkv.py](../../../models/qwen3_8_27b_w8a8/in_proj_qkv.py) | hidden states to q, k and v, A8W8 |
| [in_proj_z.py](../../../models/qwen3_8_27b_w8a8/in_proj_z.py) | hidden states to the gated norm's gate, A8W8 |
| [in_proj_ab.py](../../../models/qwen3_8_27b_w8a8/in_proj_ab.py) | hidden states to `a` and `b`, the two fused into one bf16 matmul |
| [short_conv.py](../../../models/qwen3_8_27b_w8a8/short_conv.py) | the depthwise causal convolution over the q/k/v channels, with silu |
| [qk_norm_gate.py](../../../models/qwen3_8_27b_w8a8/qk_norm_gate.py) | the q/k L2-norm and scaling, and `beta` and the decay gate from the a/b projections |
| [gated_rmsnorm.py](../../../models/qwen3_8_27b_w8a8/gated_rmsnorm.py) | the gated RMSNorm after the delta rule, in bf16 for the block and with a per-token INT8 epilogue for an A8W8 reader |
| [out_proj.py](../../../models/qwen3_8_27b_w8a8/out_proj.py) | the normed output back to the residual stream, BF16 both sides |
| [gdn_layer.py](../../../models/qwen3_8_27b_w8a8/gdn_layer.py) | the delta rule's six stages as one program |
| [gdn_block.py](../../../models/qwen3_8_27b_w8a8/gdn_block.py) | all fourteen as one program, hidden states in and out |
| [prefill_layer.py](../../../models/qwen3_8_27b_w8a8/prefill_layer.py) | a whole decoder layer over a prefill chunk, either mixer, with both residual adds and the MLP |

The two A8W8 projections are the same arithmetic at two shapes and share
one implementation, [a8w8_linear.py](../../../models/qwen3_8_27b_w8a8/a8w8_linear.py);
each instance file supplies its shape, its tiles and where its weight and
references come from.

`solve_tril` is the delta-rule triangular inversion of
[arXiv:2605.21325](https://arxiv.org/abs/2605.21325).

The kernel casts FP32 accumulator tiles to FP16 on L0C-to-L1 transfers
and publishes the inverse in FP16.

## The layer

[gdn_layer.py](../../../models/qwen3_8_27b_w8a8/gdn_layer.py) composes all six as one
forward. `A`, `A_inv`, `W`, `U`, the per-chunk state snapshots and `V_new` are
internal. The caller supplies q, k, v, the gate, beta, and each request's
recurrent state row. The layer returns its output and updates the recurrent
state in place. The layer output and state are scored against the reference.

The standalone and composed paths use the same operators. The solver
accumulates matrix products in FP32 and stores diagonal inverses and merge
intermediates in FP16. The final inverse is also FP16, the dtype `wy_fast` consumes.

`gdn_layer.py` is the delta rule alone. The surrounding block is
[gdn_block.py](../../../models/qwen3_8_27b_w8a8/gdn_block.py), below.

## The block

[gdn_block.py](../../../models/qwen3_8_27b_w8a8/gdn_block.py) runs all fourteen
operators as one program: bf16 hidden states in, bf16 hidden states out, with
every intermediate allocated inside and never reaching the caller. The delta
rule inlines into it as one callee in turn, so the six stages inline into
`gdn_layer` and `gdn_layer` inlines here.

Three interfaces are shaped by the composition rather than by any one operator,
and each is answered where it costs nothing:

- The convolution reads the K-1 tokens before each of its windows, so
  `in_proj_qkv` takes a `row_off` and writes straight into the padded buffer
  the convolution wants; the rows above it are zeroed by a ten-task fill.
  Nothing copies `[T, C]` into `[T + K - 1, C]`.
- The convolution writes q, k and v as three tensors rather than one, so each
  consumer reads the rows of a contiguous buffer -- and v, which goes straight
  to the delta rule, is written in fp16 at the store instead of by a later
  cast pass.
- The gated norm declares `z` in the `[T, H*D]` layout `in_proj_z` writes.

No slicing is needed at any call site: every delta-rule kernel already
reshapes its rank-3 inputs to `[T, heads*D]` as its first statement, so what
the consumers need is each tensor contiguous in its own buffer, not a
particular rank.

Composing the fourteen into one program is what lets the runtime overlap them,
and the gain is concentrated at the head, where `in_proj_ab`, the halo fill,
the gate half of `qk_norm_gate` and `chunk_cumsum` all run underneath
`quant_x`.

**Accuracy is scored as ratios against the quantization floor, not as an
element-wise tolerance**, because the block quantizes the hidden states per
token: a difference far below the int8 step flips values that sit near a
rounding boundary, and every projection downstream then reads a different
integer -- so an element-wise comparison taken after a quantiser measures
which side of a boundary a value fell on, not whether the kernel is right.
The gate is instead total relative error within 1.05x of what W8A8 alone
costs and worst token row within 1.25x, plus the same two distances to the
fake-quant chain itself. The worst row is the sharper of the two: one dead
row moves it by an order of magnitude where the whole-tensor norm barely
registers the same row.

Packed GDN uses separate convolution halos and recurrent state rows for each
request. The caller provides the row boundaries and cache owners.

## The decoder layer

[prefill_layer.py](../../../models/qwen3_8_27b_w8a8/prefill_layer.py) wraps either
mixer in the rest of a decoder layer: the input norm, the mixer, the
post-attention norm and the MLP. Each norm is `rmsnorm`'s fused add-and-norm,
which reads the running residual and the previous stage's delta and writes both
the new residual and the normed stream, so **the layer boundary sits one
addition behind the module boundary**: it takes the `(residual, delta)` pair
and leaves the `(residual_out, mlp_out)` pair for the next layer. The caches it
updates are declared and returned ahead of that pair, as above. The residual
runs in FP32 and everything else in
BF16 -- bf16 has eight mantissa bits, and a 64-layer accumulation would spend
half of them. `--kind gdn` composes `gdn_block`, `--kind attn` composes
`gated_attention`, and both are gated against `reference.residual_layer`, which
takes the mixer as a callable and serves the decode path too.

A caller sizes ring 1 to the chunk: the layer's live intermediates are charged
there, `ring_heap` is per ring and each entry must be a power of two, so the
four-entry list raises ring 1 alone. An undersized ring heap surfaces as a
generic AICPU exception rather than an allocation error, so it reads as a
device fault; `fwd_ring_heap` derives a size from the token count for the
forward entries.

Cost in tokens is **linear** through the GDN layer and **quadratic** through
the attention layer, so the chunk a configuration can carry is set by the
attention path and by what the ring heap leaves for the resident weights.

## The short convolution

[short_conv.py](../../../models/qwen3_8_27b_w8a8/short_conv.py) is the depthwise
causal convolution that follows the q/k/v projection: four taps over the token
axis per channel, fp32 accumulate, silu fused in the epilogue, no bias.

Its input is `[T + K - 1, C]`, carrying the K-1 tokens before the sequence in
its first rows. That is what keeps every tap offset non-negative, so no block
needs a head-padding special case; for prefill those rows are zero, and they
are where a decode cache would sit.

On a2a3 at T = 8192 over all 10240 channels, 50 rounds: **648 us**, 517 GB/s of
GM traffic against a measured copy roof of 1236 GB/s. CANN's own depthwise
`conv1d` plus silu takes 1532 us channels-first and 2597 us once the transpose
our token-major layout would need is charged, so 2.4x and 4.0x. Accuracy
against the float64 reference is max abs 2.6e-02 on the real layer, inside the
6e-02 the hand-written PTO-ISA kernel's own tests use for bf16.

## The qk-norm and gate

[qk_norm_gate.py](../../../models/qwen3_8_27b_w8a8/qk_norm_gate.py) produces the
four things the delta rule reads: q and k L2-normalised over the head dim with
the epsilon inside the square root and q scaled by `D^-0.5`, `beta` as a
sigmoid of one small projection, and the decay `g` from the other.

`beta` comes out head-major, `[H, T]`, because that is what `wy_fast` and
`scaled_dot_kkt` declare; the kernel transposes on chip rather than leaving it
to the host. `softplus` is written as `log(1 + exp(x))` with the exponent
clamped, since the naive form overflows fp32 and this model's `dt_bias`
already reaches 19.25.

On a2a3 at T = 8192, 50 rounds: **122 us**, 1135 GB/s against a measured copy
roof of 1236 GB/s, so this kernel is bandwidth-bound. Accuracy against the
float64 reference is 1.6e-03 relative Frobenius on q and k, and better on
`beta` and `g`.

## The gated RMSNorm

[gated_rmsnorm.py](../../../models/qwen3_8_27b_w8a8/gated_rmsnorm.py) is the norm
that follows the delta rule, `y = o * rsqrt(mean(o^2) + eps) * norm_w * silu(z)`
per (token, head) over the head dim, with the cast sequence the model's own
`Qwen3_5RMSNormGated` uses: fp32 variance and rsqrt, narrow to the model dtype,
apply the weight there, apply the gate in fp32.

The block takes the form that ends in the module's own cast, `out_proj` being
bf16 both sides. The file also carries an epilogue that quantises the result
per token over the whole 6144-wide row -- what an A8W8 reader of this output
needs, which is how the block read it before the BF16 `out_proj` -- and
`--bf16-out` selects between the two.

## The projections

Two of the four projections around the delta rule are W8A8: `in_proj_qkv` and
`in_proj_z`, with int8 weights at one scale per output channel, int8
activations at one scale per token, INT32 accumulation over a pipelined K loop,
dequantised by the two scales and written as bf16. The other two are bf16 --
`in_proj_ab` because int8 there buys nothing (below), and `out_proj` because
the deployed checkpoint publishes that weight unquantized.

[quant_x.py](../../../models/qwen3_8_27b_w8a8/quant_x.py) does the activation side
once for everything that reads the hidden states, and it is the block's only
activation quantisation. The gated norm has the same arithmetic available in
its own epilogue, for an A8W8 reader of its output; the block does not use it.

[a8w8_linear.py](../../../models/qwen3_8_27b_w8a8/a8w8_linear.py) is the matmul.
Its one structural choice is that a block walks an `m_group` by `n_group`
**patch** of output tiles rather than a single tile. One output tile is capped
near 128x128 by the cube-to-vector crossing -- the cross-core ring is sized by
the INT32 accumulator and charged to the same vector buffer that holds the
working copy -- and at one tile per block `in_proj_qkv` is 5120 tasks, more
than the runtime's ring heap carries. A patch fixes both: it cuts the task
count and it is what a bigger tile would have bought, since a block reads
`(m_group * m_tile + n_group * n_tile) * K` bytes for
`m_group * n_group` tiles of output. Square patches win; the shape alone is
worth 1.4x at identical tiles.

The cap is on the tile that *crosses*, though, not on what the cube may work
on, so the inner loop takes two n-tiles against one activation tile and drains
them separately -- the cube sees a 128x256 region from a single L1 operand
while each crossing stays 128x128. That is worth another 6 to 8%.

[in_proj_ab.py](../../../models/qwen3_8_27b_w8a8/in_proj_ab.py) stays bf16 and fuses
`in_proj_a` and `in_proj_b` into one `[96, 5120]` weight: N = 48 alone is legal
under the multiple-of-16 tile rule but a poor cube tile, and two passes over
the hidden states would cost twice what one does.

On a2a3 at T = 8192, 50 rounds, against `torch_npu` 2.10.0 on the same card:

| kernel | PyPTO us | CANN operator | CANN us |
| --- | ---: | --- | ---: |
| `quant_x` | 191 | `npu_dynamic_quant` | 105 |
| `in_proj_qkv` | 1813 | `npu_quant_matmul` | 1660 |
| `in_proj_z` | 1014 | `npu_quant_matmul` | 993 |
| `in_proj_ab` | 115 | `F.linear` bf16 | 47 |

The two GEMMs run at 474 and 508 INT8 TOPS, about 1.7x their own bf16
`F.linear` at the same shapes and 0.92 to 0.98x of CANN's dedicated W8A8
operator. A
control that drops the dequantisation entirely measures within the noise of the
full kernel, so that gap is the cube schedule under a 128x128 output tile, not
the epilogue. Accuracy: each GEMM sits 1.7e-03 from the float64 W8A8 chain it
implements -- bf16 output rounding and nothing else -- and the quantisation is
the whole of the rest.

## Packed prefill

[prefill_fwd.py](../../../models/qwen3_8_27b_w8a8/prefill_fwd.py) composes three GDN
layers and one full-attention layer per group. Its packed requests share
weights and token-local projections, with separate sequence boundaries and
cache owners. [prefill_text_fwd.py](../../../models/qwen3_8_27b_w8a8/prefill_text_fwd.py)
adds embedding lookup and scores the final token of each packed request.
Both forward entries default to one four-layer group at 512 tokens, and
`--seq-len` takes any multiple of that. A bare device run adds a second case
with two packed requests and two groups, which checks weight and cache indices
across groups. Both entries accept `--model Qwen3.8-27B` (default, up to 16
groups) or `--model Qwen3.5-0.8B` (up to 6 groups). The `--real` weight
dumps are specific to Qwen3.8-27B.

The stack takes these INT32 descriptors, where `R` is the number of requests:

| Argument | Shape | Meaning |
| --- | --- | --- |
| `row_base` | `[T]` | First packed token index of the token's request |
| `row_owner` | `[T]` | Request index for each token |
| `row_ends` | `[R]` | Exclusive packed end of each request |
| `state_rows` | `[gdn_layers * R]` | Pool row at `layer * R + owner`, shared by convolution and recurrent state |
| `page_bases` | `[R]` | Number of cached 128-token pages before each current request chunk |
| `visible_pages` | `[R]` | Cached plus current pages for each request |
| `block_table` | `[R, max_pages]` | Logical-to-physical KV page map for each request |

Request indices follow packed order: request `q` occupies the span that ends at
`row_ends[q]` and begins at `row_ends[q - 1]`, which is how the recurrence reads
each owner's chunk range. `kv_layer_stride` gives the physical pool rows between
attention layers. State rows must be distinct across active layer/request pairs; current KV writes
must not overlap another request's pages. Fresh requests need zero incoming
GDN state. Resumed requests supply their own convolution halo, recurrent state,
KV prefix, and absolute-position RoPE tables.

Current request lengths and cached prefixes must align to 256 tokens. The
total packed extent must be a multiple of 512 tokens, the widest projection
patch the token axis fills whole; the serving contract above holds callers to
its larger 2048-token fused extent. Padding tokens through GDN updates state,
so callers must handle remainders through decode until valid-token masking is
supported.

`--groups` sets how many four-layer groups the stack runs, `--page-bases` gives
each request its cached page count, and `--resume` additionally seeds that
request's GDN state. Run them on a device assigned by the site's allocator:

```bash
python models/qwen3_8_27b_w8a8/prefill_fwd.py -p a2a3 -d "$TASK_DEVICE" --packed --groups 1
python models/qwen3_8_27b_w8a8/prefill_text_fwd.py -p a2a3 -d "$TASK_DEVICE" --packed --groups 2 --page-bases 0,4 --resume
```

The text entry scores only the first `valid_rows` logit rows: the kernel
leaves the padded tail undefined, so a caller must not read it.

Chunk extents beyond the documented cases need their own runtime-buffer
capacity and correctness checks before they can be served.

The pypto-serving Qwen3.8 runner packs complete 256-token request spans into
these launches, maps owner-major physical state slots to the kernel's
layer-major descriptors, and restores logits to batch order. Unaligned
positions and tails use decode without synthetic padding. Served generation is
matched against vLLM-ascend v0.23.0 at two sequences, context 4096,
2048-token scheduling, 128-token pages and disabled prefix caching. Serving
performance against the default vendor configuration must be remeasured after
kernel changes.

## Validating and benchmarking

From the repository root, run the [GDN prefill benchmark](../qwen3_5_0_8b/index.md#benchmark-gated-deltanet-prefill)
with `--model Qwen3.8-27B` or use `--model both` to include Qwen3.5-0.8B.

```bash
python -m models.qwen3_8_27b_w8a8.bench_gdn --model Qwen3.8-27B -d "$TASK_DEVICE" --seq-len 4096,8192
```

Use `-p a5` to select A5 instead of the default A2/A3 backend.
With `--model Qwen3.8-27B`, you can also time individual block kernels
with `--stages quant_x,in_proj_qkv,in_proj_z,in_proj_ab,short_conv,qk_norm_gate,gated_rmsnorm,out_proj`.

Each operator file provides a golden and validation entry. The delta-rule
entries share the Torch stage operations in
[delta_rule_reference.py](../../../models/qwen3_8_27b_w8a8/delta_rule_reference.py)
and check device results against their goldens.
[reference.py](../../../models/qwen3_8_27b_w8a8/reference.py) holds what they share: the
drawn inputs, the two layout conversions and the acceptance criterion.
A default invocation runs each entry's own bounded correctness cases, and `--seq-len`
runs one shape instead. `PYPTO_BENCH=1` turns any of them into a benchmark, and the
harness prints the median `effective_us`.

[bench_gdn.py](../../../models/qwen3_8_27b_w8a8/bench_gdn.py) times all six GDN stages
individually at 8192 tokens by default.
Use `gdn_layer.py` to check the combined output and recurrent state against
Torch. On an allocated A5 device, run both with

```bash
python models/qwen3_8_27b_w8a8/bench_gdn.py --model Qwen3.8-27B -p a5 -d "$TASK_DEVICE"
python models/qwen3_8_27b_w8a8/gdn_layer.py -p a5 -d "$TASK_DEVICE" --seq-len 512 --packed --resume
```

Around those six, `reference.py` carries the whole block: the four projections, the
depthwise convolution, the qk-norm and gate, the gated RMSNorm and `out_proj`, read
line by line from `Qwen3_5GatedDeltaNet` in `transformers`. That block chain is what
every operator and the composed block are scored against, so it
is itself checked against the model's own module:
[gdn_block.py](../../../models/qwen3_8_27b_w8a8/gdn_block.py)'s own entry
runs `Qwen3_5GatedDeltaNet` on the same hidden states and weights and compares
the two at every projection, after the delta rule, after the norm and at the
output. With the module in float64 the projections agree exactly and everything
after the gate to about 3e-7 -- the module computes its gate, delta rule and norm
statistics in fp32 by its own code, which is the floor. In the model's own bf16
the block output sits 3e-3 to 7e-3 from the float64 chain, which is the
yardstick for what a device-side block can be held to.

The block has a float64 reference and a fake-quant reference. The fake-quant
reference uses per-channel INT8 QKV and Z weights and per-token INT8 hidden
states. The gated norm and output projection use BF16. Reference validation
measures device error against both the fake-quant output and the float64
reference. `gdn_block.py --quant` also measures the effect of
quantizing the normed activations separately.

Two weight sets serve that check and every later one: random weights drawn the
way the module's own `__init__` draws them, and one real layer.
[weights.py](../../../models/qwen3_8_27b_w8a8/weights.py) fetches a layer's nine
`linear_attn` tensors from the published checkpoint by range request, so no
checkpoint download is needed. A trained layer's `A_log` and `dt_bias` reach a
decay range the random init does not, and that is the range where a wrong
scale, a wrong eps or a saturating gate would show.

```bash
python models/qwen3_8_27b_w8a8/gdn_block.py -p a2a3 -d "$TASK_DEVICE"
python models/qwen3_8_27b_w8a8/gdn_layer.py -p a2a3 -d "$TASK_DEVICE"
python models/qwen3_8_27b_w8a8/chunk_h.py -p a2a3 --sim
python models/qwen3_8_27b_w8a8/solve_tril.py -p a2a3 --sim --seq-len 1024
PYPTO_BENCH=1 python models/qwen3_8_27b_w8a8/gdn_layer.py -p a2a3 -d "$TASK_DEVICE" --seq-len 8192
```

The standalone block validates a fresh sequence and a resumed one with two
requests. `--packed` selects packed validation, whose total is 512-token
aligned and whose requests are 256-token aligned. `--weights` takes the
original floating-point layer, which is what the quantization floor is
measured against.

The reference checks need no NPU, only `transformers` (5.17.0), and skip with a message if it is absent. Each decode operator runs its own under `--golden-only`, which stops before the device cases; `weights.py --self-test` runs the loader's. `weights.py` needs `--fetch` the first time, since it pulls from the checkpoint:

```bash
python models/qwen3_8_27b_w8a8/weights.py --self-test
python models/qwen3_8_27b_w8a8/reference.py
python models/qwen3_8_27b_w8a8/decode_delta_rule.py --golden-only
python models/qwen3_8_27b_w8a8/weights.py --layer 0 --fetch
python models/qwen3_8_27b_w8a8/weights.py --quantize
python models/qwen3_8_27b_w8a8/gdn_block.py --golden-only --check-seq-len 8192
python models/qwen3_8_27b_w8a8/gdn_block.py --golden-only --check-seq-len 8192 --weights build_output/qwen3_8_27b_w8a8/linear_attn_layer0.pt
python models/qwen3_8_27b_w8a8/gdn_block.py --golden-only --check-seq-len 8192 --weights build_output/qwen3_8_27b_w8a8/linear_attn_layer0.pt --quant
python models/qwen3_8_27b_w8a8/gdn_block.py --golden-only --module-dtype float64,bfloat16
```

The example commands invoke validation scripts directly. Device validation
compiles and runs the kernel. The CPU block reference defaults to random
weights and accepts an extracted layer for real-weight validation.

`decode_layer.py` scores both mixer forms and the MLP against the Torch chain at
random and real weights. `decode_fwd.py` is a smoke entry over the composed host
program serving compiles. It builds and runs with random weights and no golden.
Use `--model Qwen3.8-27B` (default) or `--model Qwen3.5-0.8B` to select the
dimensions. Both default to two groups. For the full stack, use `--groups 16`
for 27B or `--groups 6` for 0.8B.

```bash
python models/qwen3_8_27b_w8a8/decode_layer.py -p a2a3 -d "$TASK_DEVICE" --kind attn
python models/qwen3_8_27b_w8a8/decode_fwd.py -p a2a3 -d "$TASK_DEVICE"
python models/qwen3_8_27b_w8a8/decode_fwd.py -p a2a3 --groups 16 --compile-only
```

## How the decode path was optimized

[Qwen3.8-27B decode optimization](optimization.md) follows the tuning of the
decode path in order — the weight-stream regime and its tiles, the fused
attention projection, the vector stages that lose their token axis at a decode
batch, the recurrence and convolution task counts, the attention page splits, the
MLP, and the one precision decision — with the measurement behind each constant
the kernels ship with.

## Composed decode serving entry

`decode_fwd.build_kernel` composes consecutive groups of three GDN layers and one
full-attention layer. The serving adapter uses all sixteen groups in one NPU
submission, between the existing embedding and final-head programs. Inputs use
stacked weights, layer-major state-row mappings and per-layer attention page
tables; cache pools remain resident and inactive rows use private scratch slots.
The caller must keep `group_start` and the selected group count within the stacked
weight extent.

The optional `active_rows` build argument restricts the GDN recurrence to a live
prefix, while matrix and convolution stages keep their padded extent. Inactive
recurrence outputs are zeroed and their state rows remain untouched. The default,
zero, processes all padded rows. Serving builds one- and two-row variants at
`ACTIVE_HEAD_TILE`, which it reads from this module, and keeps the padded decoder
for larger active batches. Runtime argument shapes and cache ownership are
unchanged. The standalone GDN block exposes `--active-rows` for reference
validation.

The composition reuses the decode layer operators without changing arithmetic or
precision, so this model's numbers are validated per layer rather than over the
stack.
