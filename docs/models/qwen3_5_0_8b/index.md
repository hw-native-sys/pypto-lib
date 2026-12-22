# Qwen3.5-0.8B

`models/qwen3_8_27b_w8a8/` runs the text decoder from the official Qwen3.5-0.8B
checkpoint on one Ascend A2/A3 device or its simulator. The decoder uses the
shared Qwen3.8-27B kernels at the 0.8B model dimensions. Each of its six
groups contains three Gated DeltaNet (GDN) layers followed by one gated
full-attention layer. The hidden width is 1024 and the MLP width is 3584.
[Upstream configuration](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json)
· [Shared kernel architecture](../qwen3_8_27b_w8a8/index.md)

## Download the model weights

In your [PyPTO environment](../../get-started/installation.md), install the
Hugging Face CLI and download the [checkpoint and tokenizer](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/main)
to a local directory.

```bash
python -m pip install -U huggingface_hub
CHECKPOINT="$HOME/models/Qwen3.5-0.8B"
hf download Qwen/Qwen3.5-0.8B --local-dir "$CHECKPOINT"
```

If you already have the weights, set `CHECKPOINT` to the directory containing
`model.safetensors.index.json` and its referenced shards. If all the weights
are in one safetensors file, you can set `CHECKPOINT` to that file instead.

## Run a text forward

Run from the repository root in the same shell with PyPTO and the Python
`safetensors` package installed. Supply integer token IDs from the checkpoint
tokenizer.

To check a short prompt, run the two-token prefix on the simulator. The CLI
prints the five highest-scoring next-token IDs for each request. To run on
hardware, replace `--sim` with `-d <device-id>` for your allocated device.

```bash
python -m models.qwen3_8_27b_w8a8.text_fwd \
    --checkpoint "$CHECKPOINT" --tokens 9707 1879 --sim --check
```

## Batch inputs and continue decoding

Pass one `--tokens` argument per request or use `--prompts` with a JSON array
of token-ID arrays. Each request must be nonempty.

| Prefix mode | Prompt lengths | Execution |
| --- | --- | --- |
| Stepwise (default) | Up to 128 prompts, all of the same length. | Decode consumes one token per request at each step. The host looks up the embeddings and the device runs the decoder and vocabulary head. |
| Packed (`--packed`) | Each length is a multiple of 256. The batch total must be 2048 or 4096 tokens. | One prefill processes the batch. Each request keeps its own GDN state and paged KV cache for subsequent decode steps. |

`--decode-steps N` consumes N greedy continuation tokens per request after
the prefix. The default is zero. Set `TASK_DEVICE` to your allocated device
ID to prefill two 1024-token prompts and consume two more tokens per request.

```bash
python -c 'import json; print(json.dumps([[9707, 1879, 13, 220] * 256, [785, 35, 279, 25] * 256]))' > prompts.json
python -m models.qwen3_8_27b_w8a8.text_fwd \
    --checkpoint "$CHECKPOINT" --prompts prompts.json \
    --packed --decode-steps 2 -d "$TASK_DEVICE" --check
```

## Outputs and validation

The Python entry `text_forward(prompts, weights, ...)` takes the weights
returned by `hf_weights.load_checkpoint(path, QWEN3_5_0_8B)`. It returns FP32 next-token logits of shape
`[requests, 248320]` after the last token consumed.

`--check` runs Torch golden checks for each decoder and vocabulary-head
dispatch. It also compares logits at the end of each prefix and after every
continuation step against a W8A8 Torch reference, using the original
checkpoint weights to measure quantization error. It also checks each
request's final convolution and recurrent state in the first GDN layer and
verifies that inactive recurrent-state rows stay zero. A passing run prints
`[GOLDEN] PASS logits and GDN caches`.

## Serving interface

Import `QWEN3_5_0_8B` from `models.qwen3_8_27b_w8a8.config` and pass it to both
L3/HOST factories for the 24-layer text decoder. The factories default to
`QWEN3_8_27B` when the config is omitted.

| Module | Factory | Output |
| --- | --- | --- |
| [prefill_text_fwd.py](../../../models/qwen3_8_27b_w8a8/prefill_text_fwd.py) | `build_l3_kernel(t, rows=..., max_pages=..., kv_layer_stride=..., state_count=..., config=QWEN3_5_0_8B)` | Packed prefill with selected FP32 next-token logits |
| [decode_fwd.py](../../../models/qwen3_8_27b_w8a8/decode_fwd.py) | `build_l3_kernel(batch, max_pages=..., kv_rows=..., state_count=..., active_rows=batch, config=QWEN3_5_0_8B)` | FP32 residual and BF16 MLP output for one token per request |

Both use the [shared Qwen serving ABI](../qwen3_8_27b_w8a8/index.md#serving-interface).
The caller supplies request metadata, stacked weights and the convolution,
recurrent, K and V buffers. Prefill updates the four buffers in place for
decode to use. For the full decoder pass, set decode's `group_start` to zero,
then send its residual and MLP outputs through the shared
[`rms_lm_head.build_l3_kernel`](../../../models/qwen3_8_27b_w8a8/rms_lm_head.py)
with `hidden=1024` to obtain logits.

Decode accepts up to 128 requests. Its tensor batch dimension rounds up to
a multiple of 16, and the text runner sets `active_rows` to the unpadded `batch`
argument for GDN. The caller supplies one embedded token per live row.
Full attention also visits the padding rows, which need a valid sequence
length and private scratch pages. Packed prefill uses the token alignment
and extent limits above.

## Benchmark Gated DeltaNet prefill

Run the six delta-rule stages on one Ascend A2/A3 device using synthetic
inputs. The benchmark reports median device Effective latency per stage
and sequence length. Set `TASK_DEVICE` to your allocated device ID and run
the benchmark from the repository root.

```bash
python -m models.qwen3_8_27b_w8a8.bench_gdn -d "$TASK_DEVICE" \
    --seq-len 4096,8192,16384 --json gdn-bench.json
```

The default model is `Qwen3.5-0.8B`. Use `--model Qwen3.8-27B` for the larger
model or `--model both` to run the same sweep for each model. Each model
gets a separate table and every JSON record includes the model name.

Use `--stages gdn_block` to time one complete GDN block with generated
layer weights at the same sequence lengths. Use `--data reference` to
feed the individual stages from the Torch delta-rule chain. It is
intended for short sequences. `--sim` runs the cases without device
timings. [Benchmark metric](../../debug-and-tune/performance-tuning.md#measuring-the-benchmark-loop-pypto_bench)

## Files

| File | Role |
| --- | --- |
| [config.py](../../../models/qwen3_8_27b_w8a8/config.py) | Sets the 0.8B dimensions and attention head counts for the shared kernels. |
| [hf_weights.py](../../../models/qwen3_8_27b_w8a8/hf_weights.py) | Loads the text tensors, ties the vocabulary head to the embedding weight, and packs the mixed W8A8/BF16 decoder weights in memory. |
| [text_fwd.py](../../../models/qwen3_8_27b_w8a8/text_fwd.py) | Provides the CLI and `text_forward`, manages per-request caches, and checks results against Torch. |
| [bench_gdn.py](../../../models/qwen3_8_27b_w8a8/bench_gdn.py) | Sweeps single-sequence GDN prefill shapes and reports per-stage device latency. |
