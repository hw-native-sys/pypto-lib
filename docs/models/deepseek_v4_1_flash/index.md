# DeepSeek V4.1 Flash

DeepSeek V4.1 Flash on Ascend A5 combines a mixture-of-experts text backbone,
sparse attention, and multi-stream hyper-connections. This implementation also
includes Engram embeddings, DSpark speculative decoding, and a standalone
vision encoder.

## Text backbone

| Component | Configuration |
| --- | --- |
| Transformer | 40 layers, hidden width 5,120, vocabulary 129,280 |
| Attention | 64 heads, head width 512, rotary width 64, sliding window 128 |
| Projections | Query LoRA rank 1,280, output LoRA rank 1,024 in 8 groups |
| MoE | 384 routed experts, top-6 routing, and one shared expert |
| Hyper-connections | Four residual streams, with BF16 lazy residuals and FP32 mixes |
| Context ceiling | 1,048,576 positions |

Each layer runs attention followed by MoE. Hyper-connections mix the residual
streams around both sublayers. The forward starts with HC pre and ends with
HC post. MegaMHC fuses adjacent HC post and HC pre operations where they can
run together. Engram adds embeddings
from hashed token IDs at layers 1 and 14. The model preset and layer schedule
are defined in [`config.py`](../../../models/deepseek_v4_1_flash/config.py).

## Attention schedule and cache ownership

Every layer reads the sliding window. C2A and C1A also attend to selected entries
from shared compressed KV caches. Layer numbers are zero-based.

| Layers | Attention | Compressed cache behavior |
| --- | --- | --- |
| 0–1 | SWA | Sliding window only |
| 2–19 | C2A | Layers 2, 8, and 14 publish compressed KV and select entries. Other layers reuse both. |
| 20–39 | C1A | Layer 20 publishes compressed KV and selects entries. Layers 24, 28, 32, and 36 recompute the selection. Other layers reuse it. |

Projection weights use MXFP8 and routed expert weights use MXFP4. Sliding-window
KV uses FP8 and compressed KV uses FP4.

The shared [output projection](../../../models/deepseek_v4_1_flash/o_proj.py)
consumes the attention payload and paired scales directly and writes the plain
BF16 `attention_output` that MegaMHC consumes. Store O-A and O-B weights as
contiguous E4M3 `[8, 1024, 4096]` and `[5120, 8192]` tensors, respectively.
Their scales are contiguous INT16 pairs in `[8, 64, 1024]` and `[128, 5120]`
order, with the lower K group in the low byte.

## Prefill and decode

[Prefill](../../../models/deepseek_v4_1_flash/prefill_fwd.py) builds the KV caches
from prompt tokens. [Decode](../../../models/deepseek_v4_1_flash/decode_fwd.py)
advances the backbone using each request's existing cache. Prefill can split
attention work across context-parallel ranks. MoE distributes experts across
ranks in both phases, and the vocabulary projection can be sharded independently.

[DSpark](../../../models/deepseek_v4_1_flash/decode_fwd_dspark.py) uses a draft
model to propose three tokens. The target model verifies the draft and applies
rejection sampling.

### Engram storage

`--engram-lookup host|device` selects Host or NPU memory for Engram tables.
Host is the default. `--engram-storage` is an alias. The projection uses
the table's original MXFP8 values and scales. Pack weights with
`engram.pack_engram_projection` before upload.

Recompile when changing lookup backing, `--engram-parallel-size`, or
`--engram-table-rows`.
Lookup IDs are relative to each contiguous Engram group when grouping is enabled.

## Vision

The [vision encoder](../../../models/deepseek_v4_1_flash/vision.py) is a BF16 ViT
with 32 blocks, width 1,024, 16 attention heads, and 14×14 RGB patches. Its
aligner groups 3×3 patch neighborhoods and projects them into the text
backbone's 5,120-channel embedding space.
