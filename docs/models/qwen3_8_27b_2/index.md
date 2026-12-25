# Qwen3.8-27B A8W8 text decoder

The decoder runs 48 Gated DeltaNet layers and 16 full-attention layers on one device. It uses the [original checkpoint configuration and loader](../qwen3_8_27b/index.md).

## Generate text

Use PyPTO built with `PYPTO_BUILD_TORCH_NPU=ON`, matching Torch NPU and Simpler packages, and a local copy of the `atlas03/Qwen3.8-27B-w8a8` checkpoint. Run from the PyPTO-Lib root.

```bash
python -m models.qwen3_8_27b_2.model 'What is the capital of France?' \
  --model /path/to/Qwen3.8-27B-w8a8 --max-new-tokens 24 --graph
```

The runner applies the checkpoint chat template. Both Qwen sizes share the [Torch NPU execution path](../../../models/qwen3_5_0_8b/execution.py) and use PyPTO’s `host_build_graph` runtime. Omit `--graph` for eager dispatch. The Python interface supports `Model.append`, `generate`, independent request slots and indexed KV pages. Call `Model.close()` to release the model’s graphs and resident tensors. PyPTO owns the process worker.

[model.py](../../../models/qwen3_8_27b_2/model.py) validates and packs the original checkpoint at load time. [forward.py](../../../models/qwen3_8_27b_2/forward.py) schedules all 64 decoder layers and the untied vocabulary head. Every quantized projection uses dynamic row scales, signed INT8 weights, INT32 accumulation and FP32 channel scales. The decoder carries each request’s FP32 Gated DeltaNet state through prefill and decode.

PyPTO DSL kernels implement RMSNorm, row quantization, rotary embeddings, paged K/V writes and causal convolution. Packed matrix products, grouped attention, recurrent state updates and the blocked delta solve still use PTO-ISA externs. The attention preparation step writes each active token once before the request-specific causal reads. Only query and key heads are normalized and rotated.

## Batched inference

Use `prefill_packed()` for up to 16 distinct owners. The model splits long prompt groups into bounded calls and returns results for the requested owners in input order. For decode, `run_rows()` can select outputs from up to 32 independent requests in one call. Pass one token, position and owner per active request. Split larger batches at `model.decode_tile`. Repeated positions for the same owner are invalid. When an owner has multiple tokens, supply them in increasing position order and select outputs from the final 16-row group.

Captured execution keeps separate recordings for complete decode groups, partial groups, and prefill with or without output. Token IDs, positions, page mappings and independent owner IDs can change between replays. A change to a recording’s shape or host-side program arguments requires a new capture.

For serving, call `model.prepare(max_batch_size, max_prefill_tokens)` during startup. This registers the kernels needed for those limits without advancing any request. Standalone calls compile on demand. The execution helper uses PyPTO’s internal prepared-artifact and Torch launch APIs, tested with PyPTO `9cdff3ec8`, Simpler `d3f19478` and PTOAS 0.80. A process should use a single worker configuration. The 27B model sets a 4 GiB temporary heap limit for packed prompts.

The model keeps blocked recurrent solves on their original token boundaries. Shorter tails can share a projection while each channel processes repeated owners in token order. Run the following check on one NPU to compare packed logits, greedy choices and all four cache buffers with independent appends.

```bash
python -m models.qwen3_8_27b_2.test_prefill --model /path/to/Qwen3.8-27B-w8a8
```
