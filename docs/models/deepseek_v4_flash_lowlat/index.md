# DeepSeek V4-Flash low-latency prefill and decode

This model serves batch-one requests with CP8 prefill and TP8 decode. Prefill
processes an ordered sequence of prompt chunks. The streaming target verifies
six rows per cycle and uses the three-layer Drafter and sharded Markov head for
proposals. The single-query role shares the target operators.

## Build the six roles

Run the builder from the repository root in the configured PyPTO environment.

```bash
python -m models.deepseek_v4_flash_lowlat.build \
  --profile eight --devices 0,1,2,3,4,5,6,7 \
  --cache build_output/lowlat-cache \
  --report build_output/lowlat-eight.json
```

| Profile | Public arguments | Purpose |
| --- | ---: | --- |
| `prefill` | 97 | One prefill chunk, with final logits and sampling on the terminal chunk |
| `single` | 81 | S1 target decode |
| `one` | 153 | One S6 verification cycle per parent |
| `two` | 153 | Up to two S6 verification cycles per parent |
| `eight` | 153 | Up to eight cycles with ECHO request carry |
| `eight-eos` | 153 | Eight-cycle ECHO parent with device EOS termination |

The public arguments include the ordered tensor shapes, types, layout and
direction recorded in the generated metadata. Native streaming checks for at
least 24 mixed clusters and an AIV capacity of eight per rank. On A2/A3, the
24 clusters provide 48 AIV lanes. Independent standalone AIV blocks can
dispatch in waves as lanes become free. The logical build IDs describe the
rank topology. Map them to the actual devices during runtime admission.

The build generates sources without loading weights or opening a Worker.
Prepare the native binaries before registering the compiled programs. Use a
fresh process per profile because decode geometry is frozen at import time.
The cache key includes the source fingerprint, role and expert layout.
`--ptoas-timeout-seconds` controls the per-kernel assembler deadline.

## Context and weights

The default compiled maximum sequence length is 1,048,576 positions. The
prompt length, prefill chunk size and compiled context capacity are separate
settings. Native streaming roles use the 1M ABI. Provide RoPE, KV page tables
and compression-state storage for the selected capacity and live history.

Bind the checkpoint's rank-local weight banks in rank order and retain the
original W8A8 scales. The native streaming path uses the five-weight static
attention NZ layout, interleaved expert NZ banks and a packed Drafter main
projection. Drafter KV weights remain ND. Consult `resident_layouts.py` for
layout identifiers and packing functions.

`single` always reads expert banks packed as
`target-expert-nz-w1-w3-w2-interleaved-v1`. Bind packed banks for `single`
when handing off from ordinary ND prefill.

Ordinary prefill reads separate ND expert banks. For resident packed experts,
build `prefill` with `--prefill-expert-layout packed` and bind
`target-expert-nz-w1-w3-w2-interleaved-v1`. Supply the same identifier as
`expert_weight_layout` to `prefill_fwd.submit_prefill`. It checks the layout
before dispatch. The routed-expert layout choice retains the public shapes and
argument order.

## Prefill and cache ownership

Each CP8 rank holds the full chunk's input and computes its eighth of the
attention queries. Supply expanded FP32 HC rows in `x_hc`, including the
padding to a multiple of eight. Expand compact BF16 embedding inputs into the
FP32 HC tensor before submission. Keep borrowed views and their owning
storage alive through completion.

Use `prefill_fwd.prepare_prefill_bindings` to combine weights, input metadata,
scratch and cache views. `prefill_cache.prefill_cache_views` borrows the same
allocations as decode. Prefill uses 32-row raw KV pages and 2-row ratio-4
compressor-state pages. Decode uses its original 128-row raw KV pages and
4-row compressor-state pages. Use the existing table and slot mapping helpers
with each rank's actual physical page IDs.

Initialize newly owned pages before the first write. Preserve live history
and shared-prefix pages across chunks and dependent submissions. Supply
non-aliased live cache rows for the current prompt and preceding SWA
window, along with the required HCA compressor history. Retain the original
decode block tables and counts when handing off to decode.

The prefill build defaults to two indexer arenas, eight rows per ordered MoE
combine task and stage views for complete MoE waves. Use
`--prefill-indexer-arenas 1`, `--prefill-moe-combine-rows 1` or `4`, and
`--no-prefill-moe-stage-view` to select the corresponding alternatives.
The prefill plan also records projection replication and the batching of the
A and B projection stages. The causal attention variant follows its own
query and cache geometry. Changing a scheduling option does not change the
causal mask or cache ownership.

Submit chunks in order on the registered Worker. The terminal chunk emits
the initial token for decode. Use that token at the prompt length and retain
the same cache allocations through decode. `load_prefill_programs(mode="serial")`
provides the six ordered component entries for ordinary ND validation.

When retaining projection communication windows across chunks, call
`prefill_fwd.advance_projection_epochs` with the completed chunk's physical
request lengths after each successful chunk. Bind the new
`projection_epoch_bases` before the next submission. Keep topology and degrees
fixed for the communication domain and discard it after a failed chunk. The
helper advances the bases for projection degrees 1, 2 and 4 and preserves the
bases for degree 8.

## Decode state and numerical validation

Keep the four INT64 request-state fields in order: epoch, committed anchor,
remaining budget and last delivered token. Target history retains 128 live
rows in a 136-row allocation. The target features are the three 4096-wide HC
means from the last three layers. The ECHO backing uses 19,392 bytes, with
state and carry offsets of 64 and 128 bytes. Clear the owning request backing
before reuse and retain it while any dependent parent is in flight.

The FP32 HC residual stream, BF16 activation boundaries, W8A8 scale encoding
and rank-ordered FP32 reductions are shared between source profiles. Greedy
selection resolves ties to the smallest index. Golden comparisons check the
declared numerical tolerance for each output and the exact state where
specified. Complete-model token and EOS qualification requires a checkpoint
and a real request.

Runnable validation entries use the [golden harness](../../run-and-validate/golden-harness.md).
For example, run `decode_hca.py` with `-p a2a3sim` for its standalone HCA
fixtures. The CI selector reads the `ci: devices` and `ci: no-sim` markers
from runnable entries. Ratio-4 validation keeps legal compression-boundary
starts within the compiled capacity, including short verification shapes.
