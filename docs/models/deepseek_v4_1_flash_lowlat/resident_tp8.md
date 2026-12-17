# Resident TP8 decode with seven DSpark proposals

One group of eight A5 ranks serves one prefilled DeepSeek V4.1 Flash 1017 request. Each rank owns eight attention heads, one output group, 288 intermediate channels per expert and 16,160 vocabulary entries. The target verifies the anchor and seven proposed tokens. Greedy acceptance determines the next anchor, the committed history and the cursor. The three-layer drafter and seven Markov iterations produce the next proposal set.

The entry uses the 1017 checkpoint's RMSNorm epsilon of `1e-20`. It keeps the HC Sinkhorn regularizer at `1e-6`. It requires all 40 target and three draft weight banks, the model's packed MX formats and the complete prefix state. Prefill, tokenization and serving transport are outside the entry.

## Build on the host

Use a Linux AArch64 environment with the A5 CANN toolkit, a C++17 compiler, OpenSSL development headers, PyPTO and an installed Simpler built from the matching source tree. Set `ASCEND_HOME_PATH` and `SIMPLER_ROOT` in that environment. Run from the repository root.

The host adapter uses Simpler's HBG task and heap layouts. The reference stack uses PyPTO `d02e3966a`, Simpler `bba607829` and PTOAS 0.80. Retain the A5 `sim` and `onboard` host_build_graph build directories under `$SIMPLER_ROOT/build/cache`, including their objects, linker commands and `compile_commands.json`. The build checks the runtime binaries before linking the adapter into the output directory. The installed runtime stays unchanged.

```bash
module=models.deepseek_v4_1_flash_lowlat.tp8_q8
export PYPTO_BUILD_JOBS=2
python3 -m "$module.build" --resident-q8 --output "$BUILD"
```

Choose a fresh directory for `BUILD`. The command needs neither weights nor an NPU. It compiles the single-step PyPTO graph, the placement kernel and the fused program. Files named `rank0.layout` through `rank7.layout` describe the physical input files and the persistent communication windows.

## Bind the prefix

Use the original 1017 checkpoint for the two Engram table shards and rank-major TP8 weights in the [model layouts](index.md#tensor-ownership). Put one flat binary per input in `INPUTS`, named by the storage column in `rank0.layout`. The loader also accepts `WEIGHTS/<storage>.bin` for fields absent from `INPUTS`. The draft embedding and Markov vocabulary projection share the target embedding and language-model head.

Each layout row after the header contains the argument mode, tensor name, storage name, byte offset, byte count, Simpler dtype, number of dimensions and the physical dimensions. Use the offsets for all eight ranks. The runner allocates outputs and windows. Supply the following additional data.

- Put the two Engram banks in their original safetensors shards 47 and 48. The loader slices them directly. Supply `INPUTS/hash.i32` as 129,408 little-endian int32 words shared across ranks. Pack the 129,280-entry token map, eight int64 multipliers, 48 primes and 48 offsets in layer order, then zero the remaining 16 words.
- Set all sampling temperatures to zero. Use three window pages, 1,032 prefix pages and rotary tables covering 132,000 positions. The 131,072-token prompt may already have advanced by a few tokens during handoff.
- Supply complete, rank-major `state_tokens`, `state_meta`, `window_cache_pool`, `compressed_cache_pool`, `index_cache_pool`, `index_cache_scale_pool`, `state_cache_pool` and `draft_window_cache` files. The first eight int64 tokens per rank hold the unprocessed anchor and seven real proposals. Use the prefilled draft window that produced those proposals.
- Each metadata row begins with validity, generation, anchor position, committed position, proposal count, position limit and the last three committed input IDs in reverse order. Start the seven proposal distributions at word 16. Keep the metadata, tables and caches consistent with the same request.

Use paths without whitespace for the file-backed tensors. Check the input layout on the host with a fresh output directory.

```bash
python3 -m "$module.run" --build "$BUILD" --weights "$WEIGHTS" \
    --inputs "$INPUTS" --checkpoint "$CHECKPOINT" \
    --output "$BINDING" --prepare-only
```

## Run on eight allocated devices

Set `DEVICES` to the comma-separated device IDs allocated to the job. Each rank runs in its own process. Initial weight placement, eager warm-up and prefix restore happen outside the decode timer.

```bash
python3 -m "$module.run" --build "$BUILD" --weights "$WEIGHTS" \
    --inputs "$INPUTS" --checkpoint "$CHECKPOINT" \
    --output "$RESULTS" --devices "$DEVICES" --max-steps 64 --trace
```

The default request state is in `INPUTS`. Repeat `--request DIR` to restore up to eight independent states sequentially against the same weights, hash map, generation and page tables. Each directory supplies the eight state files. `--max-steps` accepts multiples of eight from 8 to 64. `--repeats` replays that request list in the same process. Treat the result directory as private because it contains file paths and generated token IDs.

## Execution and timing

The CPU evaluates PyPTO's emitted tensor views and records all dependencies. Each step contains 16 mixed layer launches. A launch can begin at the first TP exchange of a layer and continue through the following attention-reuse layers. The longest group covers six layers. The original index generation and DSpark hidden-state captures stay outside these groups. Each mixed launch uses 32 Cube blocks and 64 Vector lanes. A producer writes local BF16 contributions into its own receive window, publishes an epoch after the writes retire and reads the peer contributions in rank order.

One recorded submission executes eight dependent steps. Each step checks the replicas and publishes a receipt before its successor can read the state. The runner snapshots mutable inputs at group boundaries. On a rejected vote it can restore the last snapshot and replay once, checking any already delivered prefix. A second rejection or a changed prefix fails the run.

`summary.json` reports the following measurements.

| Field | Interpretation |
| --- | --- |
| `host_inclusive_us` | Time from the earliest rank's first snapshot and submission to the last rank's final drain, divided by delivered steps. This includes retries and the rest of the group after EOS. |
| `median_receipt_us` | Median gap between successive live receipts. The first gap starts at host submission. |
| `observed_tps` | Delivered tokens through the first EOS divided by elapsed seconds. |
| `tps_if_five_hits` | Conditional rate for five accepted proposals plus one new token per step. Acceptance in the graph is data dependent. |
| `device_us_per_executed_step` | With `--trace`, the sum of the slowest rank's ACL stream event durations per group in a separate replay, divided by all executed steps. |

With `--trace`, a separate invocation writes per-rank DFX data, layer timestamps and mesh timestamps. Use `kernel_names.json` to associate the task IDs with the recorded kernels. Device event durations include in-stream waits and communication. The independent wall-clock and event replays cannot isolate host cost by subtraction.
