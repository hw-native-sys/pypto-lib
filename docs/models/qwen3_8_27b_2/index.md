# Qwen3.8-27B A8W8 text decoder

The decoder runs 48 Gated DeltaNet layers and 16 full-attention layers on one device. It uses the [original checkpoint configuration and loader](../qwen3_8_27b/index.md).

## Generate text

Use the A2/A3 PyPTO environment and a local copy of the `atlas03/Qwen3.8-27B-w8a8` checkpoint. Run from the PyPTO-Lib root.

```bash
python -m models.qwen3_8_27b_2.model 'What is the capital of France?' \
  --model /path/to/Qwen3.8-27B-w8a8 --max-new-tokens 24 --graph
```

The runner applies the checkpoint chat template. Omit `--graph` to use the uncaptured worker. The Python interface supports `Model.append`, `generate`, independent request slots and indexed KV pages. Call `Model.close()` to release the worker.

[model.py](../../../models/qwen3_8_27b_2/model.py) validates and packs the original checkpoint at load time. [forward.py](../../../models/qwen3_8_27b_2/forward.py) schedules all 64 decoder layers and the untied vocabulary head. Every quantized projection uses dynamic row scales, signed INT8 weights, INT32 accumulation and FP32 channel scales. The full decoder carries its FP32 Gated DeltaNet state through prefill and decode with the same recurrent update. Single-owner prefill can use 64-row projection tiles. Decode and mixed-owner calls use 16-row tiles.
