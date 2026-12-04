# DeepSeek V4.1 Flash W8A8 Prefill and Decode on A3

The Prefill and Decode forward operators each compose 40 layers on 16 A3
devices (DP4/TP4/EP16). Callers supply prepared rank-local weight tensors,
quantization scales, packed request metadata and paged cache buffers. Prefill
supports six attention modes. Decode has separate encoder and decoder schedules.

## Development priorities

- Performance target: run one distributed dispatch per prompt chunk and one
  per subsequent token, reusing rank-local weights, communication windows
  and cache allocations.
- Compatibility requirements: preserve the W8A8 checkpoint layout, six
  Prefill attention modes, Decode layer roles, DP4/TP4/EP16 ownership and
  the seven shared cache buffers.
- Deferred performance work: measure end-to-end timing and tune kernels on
  an allocated 16-device group.

## Forward inputs and validation

Use `l3_prefill_fwd` and `l3_decode_fwd` with the tensor shapes, dtypes and
layouts in their signatures. Keep the cache allocations across dispatches and
map each active request to its own physical pages. The default Q-A and KV
projection weights use INT8. For prepared BF16 projections, call
`config.configure(input_dtype="BF16", rms_norm_eps=...)` with the source
model's epsilon before importing either forward module.

The executable entries use deterministic synthetic inputs. From the repository
root, set `PYTHONPATH` and pass one allocated A3 device to each command.

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
model=models/deepseek_v4_1_flash_w8a8
python "$model/prefill_fwd.py" -p a2a3 -d "$TASK_DEVICE"
python "$model/decode_fwd.py" -p a2a3 -d "$TASK_DEVICE"
python "$model/lm_head.py" -p a2a3 -d "$TASK_DEVICE"
```

Prefill checks hidden-row replay and two successive packed cache updates.
Decode compares cache write slots and visible history across a page boundary.
The LM head checks greedy sampling against Torch, including ties across
vocabulary chunks. To validate the full distributed LM head, pass all 16
allocated device IDs as a comma-separated list to `lm_head.py -d`.
