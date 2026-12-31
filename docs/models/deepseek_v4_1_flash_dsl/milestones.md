# DeepSeek V4.1 Flash DSL milestones

**2026-12-26 · A5 · G4 implementation and G5 validation · First target M1**

All eight cases in the four [standalone entries](#standalone-validation)
passed in simulation and on A5. The next step is O03, starting with the
query and shared KV projections and rotary embeddings. The first complete
block also needs packed KV storage, output projections, MoE and both mHC
transitions wired into one call.

| Scope | Progress | What counts |
| --- | --- | --- |
| Operator work packages | 3 of 14 started, 0 accepted | All required paths in the package pass on A5 |
| Standalone entries | 4 of 4 compiled for both targets | A5 and A5 simulator builds |
| Runtime accuracy | Simulator 4 of 4, A5 4 of 4 | All cases in each entry pass against the golden |
| Decode | 0 of 6 layer types, 0 of 40 layers | Composed hidden state and persistent state verified on A5 |
| Prefill | 0 of 6 layer types, 0 of 40 layers | Checked independently of decode |
| End to end | Pending | Checkpoint, prompt, prefill, consecutive decode steps and generated tokens |

## Delivery milestones

| ID | Target | Status | Acceptance evidence |
| --- | --- | --- | --- |
| M1 | L0 SWA decode | **In progress** | At B=1, S=1, run P=127 then 128 with the same cache. Compare both mHC updates, attention, routed and shared experts, hidden state and overwritten slot. Capture an A5 trace. |
| M2 | L1 with Engram | Pending | Compare the lookup and residual injection. Advance history once per token. |
| M3 | C2A full and reuse | Pending | Check L2 to L3 publication and reuse, partial groups and the independent L14 Engram table. |
| M4 | C1A full, reindex and reuse | Pending | Check L20 to L21, then L24 to L25 and L36. Reindex while preserving L20 KV. |
| M5 | 40-layer decode | Pending | Load weights, run L0 through L39 and compare logits and persistent state across consecutive tokens. |
| M6 | Prefill and text generation | Pending | Verify all prefill layers, cache handoff, first decode logits and a reproducible generated token sequence. |
| M7 | Performance and delivery | Pending | Publish reproducible A5 measurements, MegaMoE comparison, supported configurations and run instructions. |

## Development stages

Stages overlap as each work package moves from design to integration.

| Stage | Status | Scope |
| --- | --- | --- |
| G1 Model analysis | Reviewed | 40-layer architecture and state owners |
| G2 Layer requirements | Reviewed | Six layer types mapped to 14 work packages |
| G3 Operator contracts | In progress | Shared decode contracts reviewed. Finalize shapes, precision and cases per operator. |
| G4 DSL implementation | In progress | O01, O02 and O04 have partial implementations. |
| G5 Operator verification | In progress | Four entries passed on A5. Remaining operators and performance are pending. |
| G6 Layer verification | Pending | M1 through M4, then prefill coverage |
| G7 Full model | Pending | M5 and M6 |
| G8 Performance and delivery | Pending | M7 against the [performance target](index.md#development-priorities) |

## Standalone validation

| Entry | Package | A5 compile | Sim compile | Sim golden | A5 golden |
| --- | --- | --- | --- | --- | --- |
| [decode_input](../../../models/deepseek_v4_1_flash_dsl/decode_input.py) | O01, O02 | Pass | Pass | Pass | Pass |
| [hc_mix](../../../models/deepseek_v4_1_flash_dsl/hc_mix.py) | O02 | Pass | Pass | Pass | Pass |
| [hc](../../../models/deepseek_v4_1_flash_dsl/hc.py) | O02 | Pass | Pass | Pass | Pass |
| [decode_swa](../../../models/deepseek_v4_1_flash_dsl/decode_swa.py) | O04 | Pass | Pass | Pass | Pass |

Use the [run commands](index.md#run-the-operators) and
[operator contracts](index.md#operator-contracts). Compare mHC with the same
weight precision on both sides. The projection uses FP32 and a reference
that rounds weights to HF32 can produce different coefficients.

## Operator work packages

| ID | Package | DSL status | Remaining acceptance work |
| --- | --- | --- | --- |
| O01 | Embedding | Partial | Load checkpoint rows and verify replicated streams. |
| O02 | mHC and RMSNorm | Partial | Connect mixes, residual updates and normalization with distinct weights for both sublayers. |
| O03 | Attention input | Pending | Project Q and KV, apply RoPE and publish MXFP8 cache rows. |
| O04 | Sparse attention | Partial | Extend the post-RoPE BF16 SWA core to paged KV and selected long-range rows. |
| O05 | Attention output | Pending | Apply inverse RoPE and both grouped projections to the context. |
| O06 | KV compression | Pending | Publish complete groups and retain partial state. |
| O07 | Indexer | Pending | Check scores and cross-rank reduction. |
| O08 | Selection | Pending | Verify candidate blocks, deterministic Top-K and reuse. |
| O09 | Router | Pending | Verify IDs, weights and stable expert slot order. |
| O10 | Dispatch and combine | Pending | Restore token order and reduce contributions across ranks. |
| O11 | Experts | Pending | Verify routed and shared experts, including zero loads. |
| O12 | Engram hash | Pending | Update token history exactly once per step. |
| O13 | Engram lookup | Pending | Check L1 and L14 tables and residual injection separately. |
| O14 | Output | Pending | Check final normalization and vocabulary logits. |

For M1, complete the L0 paths of O01 through O05 and O09 through O11.
Long-range attention is needed from M3. For MegaMoE, use the
[EP8 workload](index.md#integration-order) and compare matched routing and
timing boundaries against the hand-written C++ implementation.

## Layer coverage

| Type | Representative layers | Decode verified | Prefill verified |
| --- | --- | --- | --- |
| SWA | L0, L1 | 0/2 | 0/2 |
| C2A full | L2, L14 | 0/3 | 0/3 |
| C2A reuse | L3 | 0/15 | 0/15 |
| C1A full | L20 | 0/1 | 0/1 |
| C1A reindex | L24, L36 | 0/4 | 0/4 |
| C1A reuse | L21, L25 | 0/15 | 0/15 |

Count a type once its representative layers pass. Count each physical layer
only for its own verified execution. See the [layer map](index.md#integration-order)
for each layer's cache and index dependencies.

## Evidence and updates

Update the affected rows, totals, date and next step with each implementation,
validation or integration change. Record the revision, configuration and
result link for new runs. Keep failures visible until a passing rerun, and
reopen affected checks when their implementation or contract changes.
Only pure DSL computation counts. Keep detailed traces and timings in the
corresponding PR.

| Date | Evidence | Effect |
| --- | --- | --- |
| 2026-12-26 | Default single-token cases on A5 and A5 simulator with PyPTO `22c9f9f5`, Simpler `d3f19478` and PTOAS 0.80. | Eight cases and 17 tensor comparisons passed on each target. The SWA cache passed from P=127 to P=128 via host readback. Full L0 remains open. |
| 2026-12-25 | Torch reference checks covered embedding boundaries, mHC and SWA positions 0, 63, 127 and 128. The A5 submission hit the pending-job limit. | Device execution remains unconfirmed. |
