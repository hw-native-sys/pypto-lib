# DeepSeek V4.1 Flash PD6 decode on A5

This adapter consumes native prefill pages in a rank-local PyPTO KERNEL
graph on A5. Use a fresh process for the PD6 model. PD6 shares the V4.1 projection, normalization and quantization operators.
Its graph configuration, native KV pages and W13 bindings are specific to the
PD6 adapter. Keep the adapter and PD6 model first on the module search path.

## Graph setup

Use an A5 PyPTO environment with the matching Simpler runtime, PTOAS,
CANN, and Torch bridge. From the repository root, select the model and
the native routed weight layout before building the graph.

```bash
adapter=.github/scripts/deepseek-v4-flash-pd6-vllm-kernel
export PYTHONPATH="$PWD/$adapter:$PWD/models/deepseek_v4_1_flash_pd6:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYPTO_V41_DSPARK_K=5 PYPTO_V41_DECODE_BATCH=10
python "$adapter/prepare_v41.py" --routed-w13-layout native_w13 --output build_output/pd6
```

For K=5 with at most eight concurrent requests per rank, set
`PYPTO_V41_DECODE_BATCH=8` before compiling and use a separate output directory.
The worker must load the matching graph. The eight-slot graph uses 48 rows for
both verification and the native MoE workspace. The default stays at ten slots.

For three proposals, run the following in a fresh process with the same
adapter and model paths. Use a separate output directory for each profile.

```bash
export PYPTO_V41_DSPARK_K=3 PYPTO_V41_DECODE_BATCH=8
python "$adapter/prepare_v41.py" --routed-w13-layout native_w13 --output build_output/pd6-k3
```

| Draft tokens (K) | Graph slots per rank | Verification rows per request | Padded rows per rank |
| --- | --- | --- | --- |
| 3 | 8 | 4 | 32 |
| 5 | 8 | 6 | 48 |
| 5 (default) | 10 | 6 | 64 |

Set the same variables before importing the worker and set the service's
`num_speculative_tokens` to K. The adapter derives the slot capacity if
`PYPTO_V41_DECODE_BATCH` is unset and rejects mismatched profiles. Changing
K or the compiled slot count requires a new process and a matching manifest and digest.

The compiler writes a decode manifest pointer under the output directory.
Use the generated digest when restoring the graph. Rebuild when the
signature, weight layout, compiler or runtime changes.

## Serving contract

- EP8, CP1, LM-head TP1. One anchor and K proposals occupy K + 1 verification rows.
  Active rows are dynamic. The draft state starts at column nine.
- Supply C2A and C1A block tables, native index pages and corresponding
  histories for layers 2, 8, 14 and 20. The caller owns page lifetimes
  and must keep borrowed storage valid until work completes. Compressed
  attention data and index pages have distinct layouts.
- Keep Engram disabled. Use the graph's real rejection sampler. Read
  only the accepted prefix of each output row. The graph also exports
  target hidden states and logits for the serving adapter.
- Use a pypto-serving build supporting the selected K and slot capacity and rank-local weight slicing
  via `iter_decode_weight_slices(..., ep_rank=rank)`. The vLLM worker
  owns request scheduling, long-context pools, KV exchange and sampling
  of the first token. The small single-request helper in `v41_state.py`
  is for short handoff checks only. It copies all live index rows into
  private pools and binds zero native page counts and lookup entries.
  The C1A reindex lookup uses zero for private pages. A caller borrowing
  C1A pages must reserve native ID zero or copy that page into the private pool.

## CPU contract check

Run `python -m pytest -q tests/contract/test_deepseek_v4_1_flash_pd6_contract.py`
in a PyPTO environment with Torch. This checks the graph interface,
borrowed KV rows and acceptance boundaries without allocating an NPU.

## Two-step replay check

For a deterministic short prompt, call `validate_two_steps(decode_rank, reference)`
from `v41_rank` on every EP rank after a fresh native handoff, in place of
the ordinary decode loop. Reserve at least `1 + 2 * (K + 1)` output tokens.
Use a prompt far enough from the context limit to allow both draft writes.
Retire the request with `finish()` after the check. If `step()` fails, the
device may have advanced the request before delivering its tokens. Retire
that request on every rank before a fresh handoff. No service request
runs this validation automatically.

On rank zero supply two CPU tensor dictionaries from a known-good run with
the same weights, layout, prompt, sampling seeds and page allocation. Other
ranks may pass `None`. Each dictionary contains the following exact values.

- `target_hidden_padded` and `sample_logits_buf` hold only the first K + 1 rows.
- `accepted_ids` is the unpadded INT32 vector. Its length is the expected count.
- `context_slots` is the INT64 slot matrix for the accepted prefix across
  three layers. `draft_kv` holds the corresponding UINT8 rows in layer order
  with shape `[3, count, 528]`.

The second call consumes the first call's state without a reset. The check
requires an independent reference and compares exact outputs. It does not
derive expected results from the graph under test.
