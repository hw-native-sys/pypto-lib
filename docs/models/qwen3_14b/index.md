# Qwen3-14B

`models/qwen3_14b/` implements the HuggingFace **Qwen3-14B** checkpoint: a BF16
prefill and decode pair with the serving contract, plus A8W8 and TurboQuant
variants and the sampling components. Together with
[V4-Flash MTP](../deepseek_v4_flash_mtp/index.md) it is one of the two trees wired up
for full `pypto-serving` integration.

## Deployment configuration

[constants.py](../../../models/qwen3_14b/constants.py) is the single source of the
model shape and of every constant that is part of the external ABI;
[config.py](../../../models/qwen3_14b/config.py) adds the `pl.dynamic` dimensions
the kernel signatures bind.

| Deployment property | Value |
| --- | --- |
| Layers / heads | 40 layers, 40 attention heads over 8 KV heads (GQA), `head_dim = 128` |
| Hidden / MLP | 5120 hidden, 17,408 intermediate |
| Vocabulary | 152,064 padded, 151,936 real |
| Context length | up to 4096 positions, paged in 128-token pages (`seq_tile`) |
| Decode batch | the pipeline is padded to **16 rows** (`batch_pad`); any public batch ≥ 1 runs as `ceil(batch / 16)` row windows |
| Parallelism | single card — no TP, no EP, no DP |
| Platform | Ascend A2/A3; the native PyPTO BF16 decode path also has A2/A3-sim compile coverage |
| Precision, main path | BF16 weights and KV cache, FP32 inter-layer residual carry, FP32 RMSNorm weights |
| Precision, A8W8 path | INT8 weights with per-token INT8 activations, in the `*_a8w8` entries only |
| Serving | [contract.py](../../../models/qwen3_14b/contract.py) registers the BF16 prefill and decode stages for `pypto-serving` |

`batch_pad` is a throughput knob, not a capacity limit: a wider pad does more
rows per weight read, while public batches above 16 are split into row windows
by the device-side `decode_fwd`. Each window reuses the native Page Attention
scratch tensors through explicit task dependencies and re-reads the weights.

## Model structure, top down

### `prefill_fwd`

[prefill_fwd.py](../../../models/qwen3_14b/prefill_fwd.py) loops the same fused
layer body over all 40 layer rows of the flattened weight tensors:

```
prefill_fwd   per layer   input RMSNorm → Q/K/V projection → RoPE
                          → KV cache update → causal attention
                          → output projection → post-attention RMSNorm
                          → SwiGLU MLP → residual
              tail        rms_lm_head (final RMSNorm + LM head)
```

Every batch-dependent signature dim is a `pl.dynamic` variable
(`BATCH_DYN`, `PREFILL_TOKENS_DYN`, `KV_CACHE_ROWS_DYN`,
`BLOCK_TABLE_FLAT_DYN`), so one compiled program serves any batch that fits the
host KV cache. Inputs are packed token-major (`T = sum(chunk_lens)`, no
`[batch, max_seq]` padding), the embedding is gathered on device, and hidden
state lifetime is bounded by processing 128-token windows.

### `decode_fwd`

[decode_fwd.py](../../../models/qwen3_14b/decode_fwd.py) is a single fused
device-side step:

```
decode_fwd    _token_embed_inline (embed the previously sampled id)
              ×40  _decode_layer
                     RMSNorm → QKV projection → Q/K norm → RoPE
                     → BSND KV cache write → native PyPTO paged attention
                     → output projection → post-attention RMSNorm
                     → SwiGLU MLP → FP32 residual
              rms_lm_head → _greedy_sample_inline → sampled_ids_out
```

The production attention stage is generated from
[paged_attention_pypto.py](../../../models/qwen3_14b/paged_attention_pypto.py).
Its Phase 0 applies Q/K norm and RoPE, then appends K/V to the paged BSND cache;
the following mixed AIC/AIV task computes ragged GQA Page Attention. The public
ABI remains vLLM-compatible: Q/O are active TND and the flat paged K/V buffers
are ordered `[page, token, kv_head, dim]`.

The original hand-written CCE implementation remains available as a standalone
reference and regression target. [paged_attention_cce.py](../../../models/qwen3_14b/paged_attention_cce.py)
binds the kernel under
[kernels/paged_attention_cce/](../../../models/qwen3_14b/kernels/paged_attention_cce/)
through `pl.jit.extern`, while
[rope_qkv_regen.py](../../../models/qwen3_14b/rope_qkv_regen.py) regenerates its
embedded Phase-0 header. Production `decode_fwd` does not call this CCE path.

The standalone [PyPTO Page Attention tutorial](paged_attention_pypto.md)
walks through the native kernel in implementation order, from task/page/stack
decomposition to the mixed AIC/AIV software pipeline.

`decode_fwd_layers` in the same file is the same fused body over a contiguous
layer *chunk* with no LM head, for callers that compose the stack externally.

#### Logits-only decode

`decode_logits` shares embedding, the decode layer stack and the LM head with
`decode_fwd`. Its 24-argument ABI produces FP32 logits and the embedding output;
K/V remain `InOut`. The `decode_logits` contract stage supplies matching compile
and runtime argument builders. Both vLLM Kernel modes consume this entry and
retain vLLM as the final sampler. Program full/feedback entries continue to
produce their sampled IDs and optional Host mirror.

Use `--validate-logits --batch N` for an isolated case, optionally with
`--layer-graph` for HBG. Compile-only smoke also traces the 24-argument entry.

#### HBG layer Graphs

The decode entry supports a layer-Graph form selected before compilation by
calling `decode_fwd.configure_layer_graph(True)` and targeting
`passes.RuntimeKind.HOST_BUILD_GRAPH`. The standalone `--layer-graph` option
selects both settings:

```bash
python models/qwen3_14b/decode_fwd.py -p a2a3 --smoke --layer-graph --fwd-layers 40
python models/qwen3_14b/decode_fwd.py -p a2a3 -d 0 --layer-graph --fwd-layers 4 --repeat-runs 8
```

Each decode invocation constructs its own layer Definition and execution
contents. Layers within that invocation share the Definition, with individual
weight offsets, KV boundaries, residual outputs and completion dependencies.
Batch windows serialize access to the shared paged-attention scratch buffers.
K/V parameters are `InOut` throughout the decode call chain.

The decode Q/K/V, output, Gate/Up and Down projections accumulate FP32
split-K contributions atomically into explicitly seeded destinations. Atomic arrival order can change floating-point rounding,
including the greedy token for a near-tied logit pair. FP32 residual carry,
KV layout, Graph parameter directions and the prefill implementation retain
their existing contracts.

`--layer-graph` selects production forward validation. Ordinary decode remains
the default for forward validation, timing and dependency capture. Add
`--feedback` to exercise the composed sampling-to-Host mirror entry; each
replay seeds the device IDs and Host mirror with distinct sentinels and
requires their complete INT32 tensors to match exactly. A single-step forward
(`--validate-fwd` or `--layer-graph`) restores initial KV before each replay,
requires finite FP32 logits and validates every replay against the first
with the existing forward tolerance (`rtol=atol=0.05`, no outliers). Sampled
IDs must match each replay's logits argmax; a different greedy ID is accepted
only when its reference logit is within that tolerance of the reference maximum.
It reports logits-byte and greedy-ID changes relative to the first replay. The default is three invocations;
`--repeat-runs` controls that count. `--strict-repeatability` additionally fails
on any such change; it is a diagnostic requirement that atomic split-K does
not guarantee. The independent layer-stack reference starts from the same
initial KV and checks every saved replay against its logits with the same
numeric and bounded greedy criteria. Existing golden tolerances, KV updated-slot and untouched-byte
checks, and fixed serving token references are unchanged. Replay observation
alone does not establish numerical accuracy or task quality.

`--decode-steps` runs a separate context-growth timing mode when greater than
one and does not perform same-state replay observation.

Graph compilation requires a PyPTO version containing the boundary alias and
run-invariant resource-query fixes in [PyPTO #3560](https://github.com/hw-native-sys/pypto/pull/3560).
Layer Graphs require [PyPTO #3671](https://github.com/hw-native-sys/pypto/pull/3671)
(commit `67328872` or later) and its pinned runtime.
The attention launch retains its full-cohort hard-syncall requirement.

The default invocation runs the one/two-layer goldens, then a single one-layer
full decode with the same B16 fixture and an independent Torch reference.
Both use the golden harness for device allocation and KV validation.
The composed feedback check then runs in a fresh process.
The forward check compares the input-token embedding exactly, checks sampled
IDs against the logits argmax, and requires zero sampled-ID padding. Explicit
`--validate-fwd` replays initialize outputs with NaNs or negative IDs before dispatch.

Use `--layer-graph --layer-golden` to validate the shared one/two-layer stack
against the independent Torch output and KV goldens with Graph scheduling.

The layer goldens also check KV writeback. Appended tokens use
BF16 relative precision (`rtol=1/128`, no outliers); cache bytes outside the
supplied slots must remain identical. Same-state forward replays retain the
exact FP32 logits and token-ID checks described above.

### Device token feedback

`decode_fwd.qwen3_decode_feedback_host` extends the ordinary decode ABI with
an independent INT32 `host_ids` output. The `decode_feedback` contract stage
exposes the same interface to contract-based callers. Both entries submit one
`decode_feedback_fwd` L2 execution containing the shared decode computation
and an inline copy of sampled token rows into the Host mirror; K/V remain `InOut`. The default model validation checks token mirrors
exactly at B1/B16/B17 and runs a one-layer B1 composed feedback check twice
through the golden harness, alongside the layer goldens. `--validate-fwd --feedback` runs
the composed feedback entry and checks the Host mirror against sampled IDs
on every replay, alongside the existing logits and independent reference checks.
`--validate-feedback --batch N` checks the one-layer composed path at the
requested batch; omitting `--batch` retains the B1 default.

A caller may retain `sampled_ids` as a device output and bind that buffer as
the successor's `sampled_ids_in`, while delivering `host_ids` to the client.
The caller must preserve device dependency ordering and keep every input,
output and mirror alive until all corresponding consumers finish. The Lib
entry does not schedule requests or decide when buffers can be recycled.
Ordinary decode remains available for Host-token execution.

### Quantized and compressed variants

```
decode_layer_a8w8   one A8W8 decode layer (INT8 weights, per-token INT8 activations)
prefill_fwd_a8w8    the A8W8 full-layer prefill, imported rather than run directly
prefill_tq_draft    prefill_layer_tq → turboquant_kv_quantize (PolarQuant)
                                     → turboquant_qjl_k       (QJL, K only)
decode_tq_draft     the TurboQuant decode counterpart, built on decode_fwd
decode_ssn_draft    serial 4D-blocked single-layer decode
```

[turboquant_kv.py](../../../models/qwen3_14b/turboquant_kv.py) holds the Lloyd-Max
codebook computation, the prefill KV quantization, and the QJL K-residual
quantization. The three `*_draft.py` files are work in progress and are not
part of the tracked runnable set.

### Sampling and output

`rms_lm_head` (final RMSNorm plus the LM-head projection, in vocab chunks of
512) is shared by both forwards. [greedy_sample.py](../../../models/qwen3_14b/greedy_sample.py)
and [topk_select.py](../../../models/qwen3_14b/topk_select.py) are the standalone
sampling components; `decode_fwd` inlines its own greedy sample so a step
produces the next token without a host round trip.

### Serving glue

[weights.py](../../../models/qwen3_14b/weights.py) prepares the kernel-ready
weight layout and [contract.py](../../../models/qwen3_14b/contract.py) — colocated
with the entry points it names — registers prefill, decode, decode feedback,
and greedy sampling. The prefill and decode forward entries return `None`.
Supply the read-only inputs first, then the K/V caches (`InOut`), then the
output buffers. Read logits and sampled IDs from the buffers named by the
stage's argument spec.

### vLLM Kernel smoke

The Lib CI adapter lives under
[`.github/scripts/qwen-vllm-kernel/`](../../../.github/scripts/qwen-vllm-kernel/).
It owns the Qwen model, Worker/Runner subclasses, weight packing, KV allocation,
metadata staging and eager/capture integration. PyPTO supplies the public Torch
Kernel dispatch and tracks each graph's resources. Compilation and execution
use the same PyPTO and pinned runtime.

Each runtime and decode mode supports both synchronous and asynchronous
scheduling. All eight cases guard **native vLLM prefill followed by Lib decode**. The shared
`qwen_kernel_worker.py` provides `KernelWorker` for eager and `CaptureWorker`
for capture; both preserve the native Qwen prefill forward using the adapter's
shared packed weights and KV views.

| Lib decode runtime | Eager case | Capture case |
| --- | --- | --- |
| TMR | Native vLLM prefill, then Lib TMR decode | Native vLLM prefill, then graph-replayed Lib TMR decode |
| HBG | Native vLLM prefill, then Lib HBG decode | Native vLLM prefill, then graph-replayed Lib HBG decode |

`compile_decode.py` builds TMR and HBG logits-only Kernel artifacts from the
Lib checkout under test. `run_smoke.sh` runs eager and capture against each artifact, producing
one log and result JSON file per case. `smoke.py` defaults to synchronous
scheduling (one cohort). `--async-scheduling` runs two consecutive cohorts
in the same Engine. Each cohort runs 16 requests with five input tokens and
eight expected output tokens. Native prefill produces the first
token and seven Lib decode steps produce the rest. Every decode step checks
private KV pages and address ranges across all 40 layers. Capture requires one
recording after synchronized eager warmup, seven actual graph replays per cohort, graph
reset, and successful PyPTO and Torch calls after reset. The worker uses the
physical device assigned by TaskQueue.

The preparation step builds Kernel binaries and populates the PyPTO JIT cache
before card allocation. Eager and capture invoke the same Lib JIT function.
The CI preparation script uses the upstream PyPTO checkout's JIT cache internals.
The worker uses the public Torch dispatch path and refuses a cold build.
Preparation and playback use the same Python and library search paths. The HBG
smoke sets a 384 MiB scratch heap for the fused B16 decode.

Capture uses `FULL_DECODE_ONLY`; prefill runs outside the recorded decode graph.
The pinned native prefill environment retains `triton-ascend==3.2.1`, including
its download checksum and cache. The smoke uses Torch-NPU 2.10.0.post2 as
required by the PyPTO lifecycle guard, overriding vLLM-Ascend's 2.10.0
dependency metadata. NumPy stays at Triton's required 1.26.4. A
Triton-free native fallback is not qualified by these cases. Lib's
`prefill_fwd` is covered through the separate Serving integration, rather than
being substituted into this vLLM path. The existing `qwen-vllm-eager` CI check
and cache identities are retained for compatibility; its script directory and
result artifacts use the Kernel name.

The adapter allocates separate contiguous K/V roots shaped
`[40, pages, 128, 8, 128]`. Native prefill receives per-layer views while Lib
decode receives flattened views of the same storage. No per-step KV repacking
is needed. Token IDs and page/length/slot metadata are staged into stable
buffers. FP32 normalization weights are loaded from the checkpoint separately
from the BF16 native model weights.

This is a pinned single-device BF16 B16 smoke. It excludes prefix
caching, chunked prefill, quantization, speculative decoding and distributed
execution. Both modes use public PyPTO Torch Kernel dispatch. This smoke does
not establish long-request or Clean performance qualification.

## How it was optimized

[Qwen3-14B optimization](optimization.md) follows the
tuning of this tree in order — the shape constraint that forbids the obvious
attention fusion, the measurement surface and the pass-rate golden, the general
task-count and tiling levers, the attention, sampling and KV-cache rewrites, and
scheduling — with the limit measured at each step.

## Files

| Group | Files |
| --- | --- |
| Forwards | [decode_fwd.py](../../../models/qwen3_14b/decode_fwd.py), [prefill_fwd.py](../../../models/qwen3_14b/prefill_fwd.py) |
| Quantized variants | [decode_layer_a8w8.py](../../../models/qwen3_14b/decode_layer_a8w8.py), [prefill_fwd_a8w8.py](../../../models/qwen3_14b/prefill_fwd_a8w8.py), [turboquant_kv.py](../../../models/qwen3_14b/turboquant_kv.py) |
| Page Attention | [paged_attention_pypto.py](../../../models/qwen3_14b/paged_attention_pypto.py), [test_paged_attention_pypto.py](../../../models/qwen3_14b/test_paged_attention_pypto.py) |
| Retained CCE attention | [paged_attention_cce.py](../../../models/qwen3_14b/paged_attention_cce.py), [kernels/paged_attention_cce/](../../../models/qwen3_14b/kernels/paged_attention_cce/), [rope_qkv_regen.py](../../../models/qwen3_14b/rope_qkv_regen.py), [test_paged_attention_cce.py](../../../models/qwen3_14b/test_paged_attention_cce.py) |
| Output and sampling | [rms_lm_head.py](../../../models/qwen3_14b/rms_lm_head.py), [greedy_sample.py](../../../models/qwen3_14b/greedy_sample.py), [topk_select.py](../../../models/qwen3_14b/topk_select.py) |
| Configuration and serving | [constants.py](../../../models/qwen3_14b/constants.py), [config.py](../../../models/qwen3_14b/config.py), [weights.py](../../../models/qwen3_14b/weights.py), [contract.py](../../../models/qwen3_14b/contract.py) |
| Drafts (work in progress) | [decode_ssn_draft.py](../../../models/qwen3_14b/decode_ssn_draft.py), [decode_tq_draft.py](../../../models/qwen3_14b/decode_tq_draft.py), [prefill_tq_draft.py](../../../models/qwen3_14b/prefill_tq_draft.py) |

`constants.py`, `config.py`, `contract.py`, `weights.py`, `rms_lm_head.py`,
`paged_attention_cce.py`, `paged_attention_pypto.py`, `turboquant_kv.py`,
`decode_layer_a8w8.py`, and `prefill_fwd_a8w8.py` do not define standalone
entry points and are not run directly.
