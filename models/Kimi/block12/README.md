# Kimi K3.1 Pro interior block on an Ascend 950 pair

`Block12` composes the attention and feed-forward sublayers of a complete
interior residual block. The second block covers layers 13 through 24
with DSA at 16, 20 and 24. The other nine attention layers use KDA.
Each of the twelve FFNs runs the router and Top-16 followed by the
single-launch MegaMoE. Both Prefill and Verify use the same layer order.

The caller provides folded queries, RMSNorm weights, incoming history
and per-layer caches. The block consumes the output of each live
sublayer immediately. Embeddings, the first Dense layer, the partial
last block, Output AttnRes, the draft model and token selection are
outside this entry.

## Dependencies

Place the following Kimi components in one checkout or include each
checkout root in `PYTHONPATH`. Use a shared absolute
`PYPTO_PROG_BUILD_DIR` with the libraries under `Kimi/`. Build these
components before starting either rank.

| Component | Change | Build command from its checkout root |
| --- | --- | --- |
| TP pair | #2371 | `bash models/Kimi/tp/build.sh` |
| KDA Verify | #2355 | `bash models/Kimi/build.sh decode` |
| KDA Prefill | #2356 | `bash models/Kimi/build.sh prefill` |
| KDA attention and Commit | #2375 | `bash models/Kimi/kda_dense/build.sh` |
| DSA | #2376 | `bash models/Kimi/dsa/build.sh` |
| MegaMoE | #2374 | `bash models/Kimi/megamoe/build.sh` |
| AttnRes Torch API | #2368 | `bash models/Kimi/attn_res/build.sh` |

For separate checkouts, set `KIMI_DECODE_DIR` to the Verify checkout's
`models/Kimi` directory and `KIMI_TP_DIR` to the TP checkout's
`models/Kimi/tp` directory. Use the same CANN and Torch NPU versions
for all components. The validation also imports the PyPTO AttnRes
golden and the CANN quantized Lightning Indexer.

## Calling a block

Construct the components on the current stream of a `tp.transport.Pair`
before graph capture. Reserve a peer window of at least 64 MiB and
at least `15 * max_prefill_or_verify_rows * 7168 * 2` bytes per rank.
Keep the pair, weights, graph, workspaces and captured tensors alive
through the last replay.

- Depth is one-based. Blocks 2 through 7 have twelve MoE layers each.
  Pass nine packed KDA weights, three DSA instances and twelve MegaMoE
  weight sets in increasing layer order within each group. Use
  `pack_projection` for all four shared and latent projections.
- Create `attn_res.torch_api.AttnRes` with contiguous FP32 history
  shaped `[S, 8, 7168]`. The first `depth` columns include the current
  block's entry. Fold the scoring RMSNorm weights into the FP32 query
  vectors. Stack those vectors and the BF16 receiving RMSNorm weights
  in alternating attention and FFN order, each shaped `[24, 7168]`.
- One Prepare supplies the first normalized attention input. Updates
  1 through 23 consume the preceding BF16 delta and normalize the
  input to the receiving sublayer. End consumes the last FFN delta.
  The caller must apply neither another residual add nor another input
  RMSNorm. The default exit is a BF16 `[S, 7168]` carry. With
  `append=True`, End widens the rounded carry into column `depth` and
  returns the entire FP32 history. Do not append this exit twice.

```python
from models.Kimi.attn_res.torch_api import AttnRes
from models.Kimi.block12.block import Block12, Verify
from models.Kimi.dsa.cache import prefill_step, decode_step

block = Block12(pair, 2, queries, gammas, kda_weights, dsa_layers, ffn_weights)
prompt_op = AttnRes(prompt_history)
prompt = prefill_step(pair.device, pair.cp_rank, prompt_op.rows)
carry, prefixes = block.forward(prompt_op, prompt, pages)

# Install this prompt at one gathered row and one live convolution slot.
for seed, cache in zip(prefixes, kda_caches, strict=True):
    cache.checkpoint[row].copy_(seed.checkpoint[0])
    cache.conv[slot, :-3].zero_()
    cache.conv[slot, -3:].copy_(seed.history)

# Keep the three DSA caches and their physical pages resident across turns.
verify_op = AttnRes(verify_history)
step = decode_step(pair.device, lengths_including_eight, page_table)
state = Verify(kda_caches, slots, conv_count, replay_count)
history, _ = block.forward(verify_op, step, pages, verify=state, append=True)
```

Prefill takes one fresh, equally split CP2 prompt. Each rank starts
with S local rows, for a prompt length of `32 * S`. The nine prefixes
contain three BF16 convolution history rows and the FP32 SSM checkpoint.
Place them in the live convolution slots and gathered checkpoint rows
before the first Verify. Use a unique nonzero slot per live request. DSA writes the prompt directly into the three
separate resident page caches. Physical page zero is reserved.

Verify uses `S = 8 * R` for R local requests. The caller supplies a
separate KDA cache per layer and three contiguous INT32 control tensors
of length `16 * R` in gathered TP order. On the first call use
`conv_count = 8` and `replay_count = 0`. On later calls commit the
accepted prefix of the previous eight records. Advance each local DSA
cursor by that same accepted length before adding the next eight
positions. Keep the page table stable. Refill the captured tensors in
place between replays at a fixed shape.

## Validation

Set `TASK_QUEUE_ENABLE=0` before importing Torch NPU. Prepare the
synthetic weights on CPU before requesting devices. The two ranks use
independent packed expert weights and share the attention weights.
The default prompt has 128 tokens, followed by four Verify calls.

```bash
export TASK_QUEUE_ENABLE=0
python -m models.Kimi.block12.validate --prepare "$FIXTURE_DIR"
```

Run the next command on a scheduled pair. Use `--rows 3200` for a
102400-token prompt. Set `--requests` to the number of live requests
per rank, from 1 to 32.

```bash
python -m models.Kimi.block12.validate --prepared "$FIXTURE_DIR" --device "$TASK_DEVICE"
```

The check observes the actual attention and FFN outputs in the graph.
It checks the normalized inputs against the Torch AttnRes reference,
the block exit against the rounded sum, and the checkpoint updates
and DSA writes across Verify turns. Above 256 rows it samples the first
two, middle and final two rows for the residual checks. All local
requests are seeded from one prompt for this test.

The pair exercises folded TP16, TP8 and EP32 traffic with one physical
peer. The fixture and checks cover composition and state handoff.
Independent full-model accuracy and production network performance
require checkpoint weights and the deployed process groups.
