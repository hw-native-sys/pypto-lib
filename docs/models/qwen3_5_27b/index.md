# Qwen3.5-27B

`models/qwen3_5_27b/` runs the text decoder from the official Qwen3.5-27B
checkpoint with the shared Qwen3.8-27B W8A8/BF16 kernels. The text decoder has
64 layers, with three Gated DeltaNet layers followed by one gated full-attention
layer in each of its 16 groups. The hidden width is 5120 and the MLP width is
17408. The checkpoint supplies separate embedding and vocabulary-head matrices.
[Upstream configuration](https://huggingface.co/Qwen/Qwen3.5-27B/blob/main/config.json) ·
[Shared kernel architecture](../qwen3_8_27b/index.md)

## Run a text forward

Run from the repository root with PyPTO and `safetensors` installed. Set
`CHECKPOINT` to a local snapshot with `model.safetensors.index.json` and the
referenced text-weight shards. The runner packs the BF16 checkpoint weights
on the host before execution. Allow host memory for both source and packed
weights. Set `TASK_DEVICE` to an allocated Ascend A2/A3 device with room for
the packed model and its caches.

```bash
CHECKPOINT=/path/to/Qwen3.5-27B
python -m models.qwen3_5_27b.text_fwd \
    --checkpoint "$CHECKPOINT" --tokens 9707 1879 -d "$TASK_DEVICE" --check
```

The Python entry `text_forward(prompts, weights, ...)` takes weights from
[`load_checkpoint`](../../../models/qwen3_5_27b/weights.py) and returns FP32
logits of shape `[requests, 248320]`. Use `--packed` for aligned prefill,
`--decode-steps` for greedy continuation, `--sim` for simulator execution,
and `--check` for Torch validation.
[Prompt and validation examples](../qwen3_5_0_8b/index.md#batch-inputs-and-continue-decoding)

## Serving interface

| Module | Factory | Output |
| --- | --- | --- |
| [prefill_text_fwd.py](../../../models/qwen3_5_27b/prefill_text_fwd.py) | `build_l3_kernel(t, rows=..., max_pages=..., kv_layer_stride=..., state_count=...)` | Packed prefill with selected vocabulary logits |
| [decode_fwd.py](../../../models/qwen3_5_27b/decode_fwd.py) | `build_l3_kernel(batch, max_pages=..., kv_rows=..., state_count=..., active_rows=...)` | Residual and MLP output for one token per request |

The factories use the [shared Qwen serving ABI](../qwen3_8_27b/index.md#serving-interface),
including caller-owned GDN state and paged K/V cache buffers. Pass the
checkpoint's vocabulary-head weight as `lm_w` to prefill and to the
[shared final RMSNorm and vocabulary head](../../../models/qwen3_8_27b/rms_lm_head.py)
after decode. Set decode's `group_start` to zero for the full 64-layer pass.
