# Qwen3.5-0.8B

This single-card text decoder loads the BF16 Qwen3.5-0.8B safetensors checkpoint. It runs all 24 layers, the final RMSNorm, the tied vocabulary projection, and greedy sampling on the NPU. The host owns request scheduling and tokenization.

| Property | Value |
| --- | --- |
| Architecture | 18 Gated DeltaNet layers interleaved with 6 gated grouped-query attention layers |
| Hidden and MLP widths | 1,024 and 3,584 |
| Recurrent attention | 16 heads of width 128, four-tap depthwise convolution, FP32 recurrent matrices |
| Full attention | 8 query heads, 2 KV heads, head width 256, 64 rotary channels |
| Output | BF16 logits over 248,320 tokens or one greedy token per selected row |
| Target | One Ascend 910B2 with the A2/A3 runtime |

## Run

Use an environment with PyPTO and its pinned simpler, PTOAS and PTO ISA, plus Torch, safetensors and Transformers. Run from the PyPTO-Lib root with the original checkpoint available locally.

```bash
PYTHONPATH=. python -m models.qwen3_5_0_8b.generate 'Why is ice slippery?' --model "$CHECKPOINT" --max-new-tokens 32
PYTHONPATH=. python -m models.qwen3_5_0_8b.gated_delta -d 0
```

## Serving interface

`Model(checkpoint, capacity, device=0)` prepares PyPTO kernels and uploads weights once. `append(ids)` consumes a nonempty vector of prompt or continuation tokens and returns FP32 host logits for its last row. `generate(prompt, max_new_tokens, eos_token_id)` yields greedy IDs. Use `reset()` before a new sequence, `snapshot()` and `restore()` to branch a single request with its page mapping held fixed, and `close()` to release device resources.

The packed forward processes up to 32 rows at a time, each with its own token ID, position and recurrent-state owner. A single prefill invocation consumes up to 128 consecutive prompt tokens. The runner splits longer prompts automatically. For decode, submit up to `model.decode_tile` active requests per call. Rows in each tile share projection weight reads. All model kernels use the PyPTO DSL. The linear layers keep activations in L1 and stream read-only weight panels through a two-stage pipeline. The cube accumulates in FP32 and writes BF16 directly. The recurrent mixer's packed input projection includes 32 padding columns so each transposed weight tile is complete. These columns never enter the recurrent state.

Each slot has its own convolution and recurrent state. Full attention maps logical positions through a block table into the BF16 KV pool. Fixed consecutive pages give dense-cache semantics. Each KV head has contiguous 16-position tiles within a physical page. The attention kernel reads each tile together and accumulates causal softmax and value terms in position order. Serving code can reserve pages on demand and submit only active rows. The parent engine adapter also accepts a batch of reserved prompts with different lengths. It packs prompt rows by cache owner, keeping the final token of each request in the same activation tile. Each group of up to 16 requests then shares a vocabulary projection. The recurrent mixer reads the owner for each token on device and updates that owner in token order.

For concurrent HTTP serving, the Qwen3.5 executor in PyPTO Serving calls `prefill_packed()` and `run_rows()`. With `forkable=True`, the model can copy one recurrent owner’s convolution history and FP32 matrices into another owner at a prefix boundary. The serving scheduler assigns the corresponding attention pages and checkpoint blocks.

## Captured execution

Use PyPTO with the upstream Torch NPU adapter enabled (`PYPTO_BUILD_TORCH_NPU=ON`) and matching Simpler, CANN and torch_npu. The model uses the PyPTO KERNEL execution mode for both prompt and decode. The same process owns the weights and cache tensors across both phases.

```bash
PYTHONPATH=. python -m models.qwen3_5_0_8b.generate 'What is ice?' --model "$CHECKPOINT" --graph
```

Set `graph=True` to replay decode on a Torch NPU stream. Prefill runs eagerly by default. A caller with repeated prompt shapes may separately request `prefill_graph=True`. The first call of each new signature executes eagerly and registers the kernel. A subsequent call records the graph and executes that step once. Token IDs, positions, state owners, selected output rows and physical page mappings can change in the recorded buffers. Full decode tiles and partial tails each keep a binding, so a batch wider than 32 can reuse both recordings. Changing shapes or output mode within a binding replaces its recording.
