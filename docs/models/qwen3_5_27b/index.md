# Qwen3.5-27B

`models/qwen3_5_27b/` runs the text decoder from the official Qwen3.5-27B
checkpoint on one Ascend A2/A3 device using the shared Qwen3.8-27B W8A8/BF16
kernels. Each of its 16 groups contains three Gated DeltaNet (GDN) layers and
one gated full-attention layer, for 64 layers total. The hidden width is 5120
and the MLP width is 17408. The checkpoint supplies separate embedding and
vocabulary-head matrices.
[Upstream configuration](https://huggingface.co/Qwen/Qwen3.5-27B/blob/main/config.json) ·
[Shared kernel architecture](../qwen3_8_27b/index.md)

## Run a text forward

Run from the repository root with PyPTO and `safetensors` installed. Set
`CHECKPOINT` to a local snapshot with `model.safetensors.index.json` and the
referenced text-weight shards. The runner loads the text tensors and
quantizes the supported projections on the host. Allow host memory for both
source and packed weights. Set `TASK_DEVICE` to an allocated device with room
for the packed model and its caches. [Environment setup](../../get-started/installation.md)

Pass integer token IDs from the checkpoint tokenizer. The example consumes
a two-token prefix through stepwise decode. Use `--sim` to select the A2/A3
simulator.

```bash
CHECKPOINT=/path/to/Qwen3.5-27B
python -m models.qwen3_5_27b.text_fwd \
    --checkpoint "$CHECKPOINT" --tokens 9707 1879 -d "$TASK_DEVICE" --check
```

## Batch inputs and continue decoding

Pass one `--tokens` argument per request or use `--prompts` with a JSON array
of token-ID arrays. The runner accepts 1 to 128 nonempty requests with token
IDs from 0 through 248319.

| Prefix mode | Prompt lengths | Execution |
| --- | --- | --- |
| Stepwise (default) | All prompts have the same length. | Decode consumes one token per request at each step. |
| Packed (`--packed`) | Each length is a multiple of 256. The batch total is a multiple of 2048 from 2048 through 32768. | One prefill processes the batch and initializes each request's GDN state and paged K/V cache for decode. |

`--decode-steps N` consumes N greedy continuation tokens per request. It
defaults to zero. Each prompt plus its continuation must fit within the
configured context limit of 262144 tokens and available memory. This example
packs two prompts of different lengths into a single 2048-token prefill,
then consumes two continuation tokens per request.

```bash
python -c 'import json; print(json.dumps([[9707, 1879, 13, 220] * 192, [785, 35, 279, 25] * 320]))' > prompts.json
python -m models.qwen3_5_27b.text_fwd \
    --checkpoint "$CHECKPOINT" --prompts prompts.json \
    --packed --decode-steps 2 -d "$TASK_DEVICE"
```

## Outputs and validation

The CLI prints the five highest-scoring next-token IDs per request after
the last token consumed. The Python entry
[`text_forward(prompts, weights, ...)`](../../../models/qwen3_5_27b/text_fwd.py)
takes weights from [`load_checkpoint`](../../../models/qwen3_5_27b/weights.py)
and returns FP32 logits of shape `[requests, 248320]` at that position.

`--check` compares logits at the end of each prompt and after every
continuation step with a W8A8 Torch reference, using the source weights to
account for quantization error. It checks each request's final convolution
and recurrent state in the first GDN layer and verifies that the padded
recurrent-state rows stay zero. A passing run prints
`[GOLDEN] PASS logits and GDN caches`.

## Serving interface

| Module | Factory | Output |
| --- | --- | --- |
| [prefill_text_fwd.py](../../../models/qwen3_5_27b/prefill_text_fwd.py) | `build_l3_kernel(t, rows=..., max_pages=..., kv_layer_stride=..., state_count=...)` | Packed prefill with selected FP32 vocabulary logits |
| [decode_fwd.py](../../../models/qwen3_5_27b/decode_fwd.py) | `build_l3_kernel(batch, max_pages=..., kv_rows=..., state_count=..., active_rows=...)` | FP32 residual and BF16 MLP output for one token per request |

The factories use the [shared Qwen serving ABI](../qwen3_8_27b/index.md#serving-interface).
The caller supplies request metadata, stacked weights, and the convolution,
recurrent, K, and V buffers. Prefill updates those buffers in place for decode.

Decode accepts one embedded token per live row and pads the batch dimension
to a multiple of 16. The `active_rows` argument defaults to the unpadded
`batch` for GDN. Full attention visits the padding rows too, so supply a
valid sequence length and private scratch pages for each of those rows.

Set decode's `group_start` to zero for the full 64-layer pass. Pass the
checkpoint's vocabulary-head weight as `lm_w` to prefill and to the shared
[`rms_lm_head.build_l3_kernel`](../../../models/qwen3_8_27b/rms_lm_head.py)
after decode. Build the head for the padded batch with `hidden=5120` and
pass the live request count as `valid_rows`.
