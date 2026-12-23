# DeepSeek V4.1 Flash PD6 decode on A5

This adapter consumes native prefill pages in a rank-local PyPTO KERNEL
graph on A5. Use a fresh process for the PD6 model. The standard Flash
model and PD6 define modules with the same import names and different
tensor contracts.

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

For three proposals, run the following in a fresh process with the same
adapter and model paths. Use a separate output directory for each profile.

```bash
export PYPTO_V41_DSPARK_K=3 PYPTO_V41_DECODE_BATCH=8
python "$adapter/prepare_v41.py" --routed-w13-layout native_w13 --output build_output/pd6-k3
```

| Draft tokens (K) | Graph slots per rank | Verification rows per request | Padded rows per rank |
| --- | --- | --- | --- |
| 3 | 8 | 4 | 32 |
| 5 (default) | 10 | 6 | 64 |

Set the same variables before importing the worker and set the service's
`num_speculative_tokens` to K. The adapter derives the slot capacity if
`PYPTO_V41_DECODE_BATCH` is unset and rejects mismatched profiles. Changing
K requires a new process and a matching manifest and digest.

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
  is for short handoff checks only.

## CPU contract check

Run `python -m pytest -q tests/contract/test_deepseek_v4_1_flash_pd6_contract.py`
in a PyPTO environment with Torch. This checks the graph interface,
borrowed KV rows and acceptance boundaries without allocating an NPU.
