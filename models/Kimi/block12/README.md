# Kimi K3.1 Pro interior block

`Block12` composes one complete all-MoE block on an Ascend 950 pair.
In block 2, layers 13–24, DSA runs at 16, 20 and 24. The other nine
layers use KDA. Every attention output feeds AttnRes, then MegaMoE
returns the FFN output. One Prepare, 23 Updates and one End consume
the 24 sublayer outputs in order. AttnRes applies the receiving RMSNorm.

## Components

Build each component from its checkout root. Use a common absolute
`PYPTO_PROG_BUILD_DIR` and include the checkout roots in `PYTHONPATH`.
For separate roots set `KIMI_DECODE_DIR` to the Verify checkout's
`models/Kimi` directory and `KIMI_TP_DIR` to the TP checkout's
`models/Kimi/tp` directory.

| Component | Change | Build |
| --- | --- | --- |
| TP pair | #2371 | `bash models/Kimi/tp/build.sh` |
| KDA Verify | #2355 | `bash models/Kimi/build.sh decode` |
| KDA Prefill | #2356 | `bash models/Kimi/build.sh prefill` |
| KDA attention and Commit | #2375 | `bash models/Kimi/kda_dense/build.sh` |
| DSA | #2376 | `bash models/Kimi/dsa/build.sh` |
| MegaMoE | #2374 | `bash models/Kimi/megamoe/build.sh` |
| AttnRes Torch API | #2368 | `bash models/Kimi/attn_res/build.sh` |

## Calling the block

Use the same pair and stream for all layers. Reserve at least 64 MiB
per peer and enough for `15 * max_local_rows * 7168 * 2` bytes.
Pass each component's weights and caches in increasing layer order.
The folded FP32 queries and BF16 RMSNorm weights have shape
`[24, 7168]` in alternating attention and FFN order. Local FP32 history
has shape `[S, 8, 7168]` with the first `depth` entries populated.

```python
from models.Kimi.attn_res.torch_api import AttnRes
from models.Kimi.block12.block import Block12, Prefill, Verify
from models.Kimi.dsa.cache import prefill_step, decode_step

block = Block12(pair, 2, queries, gammas, kda_weights, dsa_layers, ffn_weights)
pf = AttnRes(prompt_history)
prompt = prefill_step(pair.device, pair.cp_rank, pf.rows)
carry = block.forward(pf, prompt, pages, caches, Prefill(row=0, slot=1))

dc = AttnRes(verify_history)
step = decode_step(pair.device, lengths_including_eight, page_table)
request = Verify(slots, conv_count, replay_count)
history = block.forward(dc, step, pages, caches, request, append=True)
```

- Prefill runs one CP2 prompt of `32 * S` tokens. KDA's `seed_request`
  installs each layer's checkpoint and convolution tail at the selected
  gathered row and nonzero pool slot. DSA writes its three page caches.
- Verify uses eight positions per live request. Pass TP16-gathered INT32
  controls. Start with convolution count 8 and replay count 0. Advance
  DSA cursors by the accepted lengths used for the next ReplaySSM Commit.
- The default exit is a BF16 carry. With `append=True`, End writes the
  rounded carry to the next history column and returns the full history.
  Do not apply another residual add. Bind workspaces outside capture and
  keep captured buffers alive. Python row and slot indices are fixed at
  capture. Change Verify metadata in place between replays.

## Validation

Use the component environments with PyPTO, Torch NPU and the CANN
quantized Lightning Indexer. Prepare weights on CPU before allocating
devices. Run the final command on a scheduled pair.

```bash
export TASK_QUEUE_ENABLE=0
python -m models.Kimi.block12.validate --prepare "$FIXTURE_DIR"
python -m models.Kimi.block12.validate --prepared "$FIXTURE_DIR" --device "$TASK_DEVICE"
```

The default case runs a 128-token Prefill and four Verify steps.
`--rows 3200 --requests 32` exercises 102400 tokens and a folded batch.
Validation observes the graph's real deltas and uses the AttnRes Torch
reference for all slots. Above 256 rows it samples the first two,
middle and last two rows. It also checks state handoff across turns.
Synthetic weights and one replicated prompt exercise composition on two
devices. The draft model and acceptance decision stay with the caller.
