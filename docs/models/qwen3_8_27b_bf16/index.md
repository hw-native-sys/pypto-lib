# Qwen3.8-27B TP2 BF16

`models/qwen3_8_27b_bf16/` implements a unified two-card (TP2) BF16 build of
Qwen3.8-27B for Ascend A2/A3 (`-p a2a3`), combining 48 Gated DeltaNet (GDN)
layers, 16 gated full-attention layers, SwiGLU FFNs with NZ-packed gate/up
weights, paged KV caches, 1-bank recurrent state snapshots, and a fused
three-step Multi-Token Prediction (MTP3) speculative drafter.

## Model configuration

[config.py](../../../models/qwen3_8_27b_bf16/config.py) defines the model
dimensions, tiling constants, dynamic shape symbols, and TP2 weight-bank
specifications.

| Property | Value |
| --- | --- |
| Hidden size | 5120 |
| Vocabulary | 248320 total (124160 per TP rank) |
| Layers | 64 — 48 Gated DeltaNet (`LLLA` x 16), 16 full GQA attention |
| GDN heads (per TP rank) | 24 value heads, 8 QK heads, head dim 128, depthwise conv width 4 |
| Full-attention heads (per TP rank) | 12 query heads, 2 KV heads, head dim 256, partial RoPE dim 64 |
| FFN intermediate (per TP rank) | 8704 SwiGLU (17408 interleaved gate/up rows in NZ layout) |
| Speculative decoding | Fused 1-layer MTP3 drafter (`num_steps = 3`) over layer slot 16 |
| Parallelism & platform | TP2 BF16 on Ascend A2/A3 (`-p a2a3`) |

## Module architecture

The model is decomposed into focused operator, layer, and orchestration
modules with an acyclic import graph:

| Module | Role |
| --- | --- |
| [config.py](../../../models/qwen3_8_27b_bf16/config.py) | Shared constants, dynamic dims, and `TP_BANK_SPECS` |
| [linear.py](../../../models/qwen3_8_27b_bf16/linear.py) | BF16 and FP32-partial GEMM tiles, wide prefill bands, fused Q/Z projections |
| [norm_comm.py](../../../models/qwen3_8_27b_bf16/norm_comm.py) | RMSNorm, residual add, fused residual+RMSNorm, and L3 TP2 all-reduce primitives |
| [embedding.py](../../../models/qwen3_8_27b_bf16/embedding.py) | Token embedding gather with inactive-row zeroing |
| [gdn_layer.py](../../../models/qwen3_8_27b_bf16/gdn_layer.py) | Causal conv1d, QK L2 norm, C128 varlen chunked prefill, serial gated decode, 1-bank snapshots |
| [full_attn_layer.py](../../../models/qwen3_8_27b_bf16/full_attn_layer.py) | QK norm + partial RoPE, paged KV append, SplitKV streaming decode, software-pipelined wide prefill |
| [ffn.py](../../../models/qwen3_8_27b_bf16/ffn.py) | NZ-packed gate/up SwiGLU and down-projection tiles across decode and prefill |
| [lm_head.py](../../../models/qwen3_8_27b_bf16/lm_head.py) | Compact LM head, packed greedy reduction with NaN sentinel detection, and batch-1 draft top-1 |
| [state_ops.py](../../../models/qwen3_8_27b_bf16/state_ops.py) | Device state zeroing, 1-bank snapshot restore, KV page copy/reset, and prefix state restore |
| [mtp.py](../../../models/qwen3_8_27b_bf16/mtp.py) | Standalone TP2 MTP3 drafter (`drafter_mtp3_host`), cache seeding, and fused verify-to-draft bridge |
| [model_fwd.py](../../../models/qwen3_8_27b_bf16/model_fwd.py) | Unified 64-layer prefill/decode + verify-and-draft entry (`model_host`) and state host exports |

## Running golden validations

Every operator and layer module provides a standalone `golden/` validation
harness targeting Ascend A2/A3 hardware (`model_fwd.py` composes all 64 layers
and does not define a standalone `__main__` golden).

```bash
# Single-card operator and layer goldens
python models/qwen3_8_27b_bf16/embedding.py -p a2a3 -d 0
python models/qwen3_8_27b_bf16/linear.py -p a2a3 -d 0
python models/qwen3_8_27b_bf16/norm_comm.py -p a2a3 --tp 1 -d 0
python models/qwen3_8_27b_bf16/state_ops.py -p a2a3 -d 0
python models/qwen3_8_27b_bf16/ffn.py -p a2a3 -d 0
python models/qwen3_8_27b_bf16/lm_head.py -p a2a3 -d 0
python models/qwen3_8_27b_bf16/gdn_layer.py -p a2a3 -d 0
python models/qwen3_8_27b_bf16/full_attn_layer.py -p a2a3 -d 0

# Two-card TP2 collectives and MTP3 drafter goldens
python models/qwen3_8_27b_bf16/norm_comm.py -p a2a3 -d 0,1
python models/qwen3_8_27b_bf16/mtp.py -p a2a3 -d 0,1
```
