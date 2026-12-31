# DeepSeek V4.1 Flash in PyPTO DSL

This independent [model build](../../../models/deepseek_v4_1_flash_dsl/config.py)
targets single-token text decode on A5. See [model milestones](milestones.md)
for operator validation, layer coverage and the next integration target.
The existing [V4.1 Flash build](../deepseek_v4_1_flash/index.md) remains independent.

## Development priorities

| Field | Scope |
| --- | --- |
| Performance target | Establish correctness at batch one and one new token. For MegaMoE, target at most twice the hand-written C++ latency with matched routing, workload, devices and measurement boundaries. |
| Deferred performance work | Tune after the first SWA block passes. Track prefill and multi-request workloads separately. |
| Compatibility requirements | Preserve model dimensions, numerical boundaries and cache ownership. Internal layouts and scratch space can differ from the mixed C++ build. Only PyPTO computations count toward DSL coverage. |

## Run the operators

Follow the [installation guide](../../get-started/installation.md) and put the
repository root on `PYTHONPATH`. Use the allocated device ID for `DEVICE`.

```bash
model=models/deepseek_v4_1_flash_dsl
python "$model/decode_input.py" -p a5 -d "$DEVICE"
python "$model/hc_mix.py" -p a5 -d "$DEVICE"
python "$model/hc.py" -p a5 -d "$DEVICE"
python "$model/decode_swa.py" -p a5 -d "$DEVICE"
```

For simulation, replace `-d "$DEVICE"` with `--sim`.
Use `--compile-only` to print the build directory. Pass that directory to
`--runtime-dir` on the same entry to run all its cases without recompiling.
For device traces add `--enable-chip-swimlane 1`. Each executable uses the
[Golden harness](../../run-and-validate/golden-harness.md) and fails on any
mismatch. Compilation alone does not validate results.

## Operator contracts

1. [Decode input](../../../models/deepseek_v4_1_flash_dsl/decode_input.py)
   reads one in-range INT32 ID, replicates its BF16 embedding into four
   5,120-wide residual streams and applies the L0 identity pre-mix and
   attention [RMSNorm](../../../models/deepseek_v4_1_flash_dsl/rmsnorm.py).
   The default checks both ends of a 32-row table. Row zero has small
   magnitude to exercise epsilon. Use `--full-vocab` for 129,280 rows.
2. [mHC mixes](../../../models/deepseek_v4_1_flash_dsl/hc_mix.py) takes
   the residual **before** the sublayer. Its FP32 projection has shape
   `[24, 20480]`. The four pre coefficients feed the **next** sublayer.
   The four post coefficients and 4 by 4 matrix apply to this sublayer.
   The matrix undergoes 20 Sinkhorn iterations.
3. [mHC transition](../../../models/deepseek_v4_1_flash_dsl/hc.py) updates
   destination stream `j` with `post[j] * output + sum_i mix[i,j] * residual[i]`.
   Each updated stream rounds to BF16 before the pre-weighted sum. That
   sum rounds to BF16 before FP32 RMSNorm with epsilon `1e-6`. The test uses
   asymmetric coefficients to detect swapped source and destination axes.
4. [SWA core](../../../models/deepseek_v4_1_flash_dsl/decode_swa.py) takes
   post-RoPE BF16 queries `[64, 512]`, a shared BF16 KV row and one FP32
   sink per head. For zero-based position `P`, write slot `P % 128` before
   reading the last `min(P + 1, 128)` rows. The sink adds softmax mass with
   zero value. The value product uses BF16 weights and FP32 accumulation.
   The FP32 context precedes inverse RoPE. Cases cover positions 0, 63,
   127 and 128, including a dominant sink and a query matching the new row.
   The host passes the verified cache from position 127 into position 128.
   Two heads query the retained last row and the evicted first row. Compare
   the entire cache and context after both steps.
   This decoded BF16 boundary leaves MXFP8 cache packing to a later stage.

Residual copies, the HC transition fixture's updated streams and the entire
ring buffer require exact matches. Normalization allows one BF16 rounding
step. SWA compares every context element against FP32 softmax with absolute
tolerance 0.003 and relative tolerance 0.008.

## Integration order

The [work packages](milestones.md#operator-work-packages) cover the full
model, including the checkpoint and output stages.

For O10 and O11, use eight physical ranks with six routed experts each and
Top-6 routing. This reproduces the per-rank expert count of EP64 with 384
experts. It cannot establish EP64 network latency.

Start with the complete L0 block at `B=1, S=1, P=127` and advance to 128
using the same cache. Check attention, MoE, both residual transitions and
the overwritten slot. Repeat with L1 and its Engram state before adding
long-range attention.

| Layer type | Layers (zero-based) | State to verify |
| --- | --- | --- |
| SWA | 0–1 | Per-layer window, Engram at L1 |
| C2A full | 2, 8, 14 | Publish compressed KV and indices, Engram at L14 |
| C2A reuse | 3–7, 9–13, 15–19 | Read the preceding full layer's KV and indices |
| C1A full | 20 | Publish shared KV, candidates and indices |
| C1A reindex | 24, 28, 32, 36 | Keep L20 KV and refresh selection |
| C1A reuse | 21–23, 25–27, 29–31, 33–35, 37–39 | Read L20 KV and the latest selection |

After the layer checks, compare 40-layer decode logits and persistent state
over consecutive tokens. Then check prefill-to-decode handoff and end-to-end
generation before measuring the full model.
