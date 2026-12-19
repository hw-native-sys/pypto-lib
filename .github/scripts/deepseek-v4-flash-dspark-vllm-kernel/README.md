# DeepSeek V4 Flash DSpark vLLM Ascend integration

The adapter compiles the existing rank-local [drafter bootstrap](../../../models/deepseek_v4_flash_dspark/prefill_bootstrap_one_l2.py)
and [fused decode](../../../models/deepseek_v4_flash_dspark/decode_fwd_dspark.py).
The [all-gather fixture](../../../models/deepseek_v4_flash_dspark/decode_cp_allgather.py) covers the four communication payloads independently.

The DSpark example uses vLLM Ascend's DeepSeek V4 Flash W8A8 backbone for prefill
and its first greedy sample. On the next scheduler step, the worker maps the live
KV rows and the last hidden states into the DSpark bootstrap, converts the resident
routed experts on the NPU, then submits fused decode through the Simpler KERNEL
runtime. Gloo coordinates the handoff and opens the SHMEM windows. The DSpark
kernels use those windows for inter-rank model data. Native prefill uses Ascend's
usual device communication.

The example accepts one complete 128-token prompt and 1–64 greedy output tokens
per engine. It requires TP8/EP8 for native prefill and two TP4 groups for DSpark
decode. Once the worker releases the native model, another prompt needs a new
engine. The integration targets vLLM 0.20.2 and
vLLM Ascend revision `367b8e62`.

From the pypto-lib root, set `MODEL` to the original DSpark W8A8 checkpoint and
`KERNELS` to the directory for compiled kernels. Use PyPTO with the dense NCDHW kernel input support from
[PyPTO #3765](https://github.com/hw-native-sys/pypto/pull/3765). Each DSpark worker uses pypto-serving's rank-selective
`DSparkWeightStore` to pack its decode and drafter parameters from the same checkpoint
as vLLM. Install the matching Serving checkout in the vLLM environment. The adapter calls
`load_drafter_weights(local_rank=...)` and
`load_stacked_layer_weights(local_rank=..., include_routed_weights=False)`.
The target routed expert matrices come from the live vLLM worker after prefill.
Compile both kernels on the CPU host with the A3 toolchain. Select `tmr`
or `hbg` for the pair and keep each pair in its own output directory. The
worker checks each artifact's request layout, phase and runtime before binding
communication windows. Bundles prepared with the old two-field `kernel.json`
need to be prepared again so the worker can verify their request layout. The smoke test
records the fused decode on its first step and replays it on every step for
both runtimes.

Each rank reports launch and synchronization failures over Gloo outside graph
capture. All ranks must complete bootstrap before loading decode weights and
finish each decode step before the owner broadcasts the accepted tokens.
Only `prepare.py --runtime hbg` selects the single-request HBG specialization.

On A3, HBG needs a Simpler build whose host heap planner can fit the full
decode in the 6 GiB device heap. The default planner at revision
`ceb99e6a1` falls back to a layout larger than the device heap. The
single-request HBG path orders successive uses of each MoE window even on
ranks with no local input tokens.

```bash
scripts=.github/scripts/deepseek-v4-flash-dspark-vllm-kernel
source "$scripts/python_env.sh"
for phase in bootstrap decode; do
    python "$scripts/prepare.py" "$phase" --runtime hbg --output "$KERNELS" || exit 1
done
```

In the eight-device allocation, source the same script environment and enable the native V4 attention patch, FlashComm1
and hybrid KV cache groups. Generate with a JSON array of 128 vocabulary IDs.

```bash
scripts=.github/scripts/deepseek-v4-flash-dspark-vllm-kernel
source "$scripts/python_env.sh"
export VLLM_ASCEND_APPLY_DSV4_PATCH=1 VLLM_ASCEND_ENABLE_FLASHCOMM1=1 VLLM_ASCEND_ENABLE_FUSED_MC2=0
export USE_MULTI_BLOCK_POOL=1 USE_MULTI_GROUPS_KV_CACHE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export NPU_SHMEM_SYMMETRIC_SIZE=2147483648 HCCL_BUFFSIZE=1024
python "$scripts/smoke.py" --model "$MODEL" --kernels "$KERNELS" \
    --prompt prompt.json --output dspark.json
```

The A3 W8A8 handoff uses Ascend Triton, when installed, to transpose
physical NZ expert tiles. Other environments use the Torch conversion. The worker prepares the shape specializations at startup and
retains each source allocation until its device copy completes.

For a cold-request latency comparison with native vLLM, pass
`--warm-native-decode` to warm the same native decode graph at startup.
The 128-token prefill runs eagerly and DSpark captures its own fused
decode graph after the handoff. Include engine initialization when
comparing total wall time.

The eight-card smoke runs native and DSpark generation in separate engines. Prepare `$OUTPUT/kernels/tmr` and `$OUTPUT/kernels/hbg`
using the commands above. Put a JSON array of 128 prompt token IDs in `$OUTPUT/prompt.json`.
Inside the allocation run the smoke. After the allocation compare both 64-token outputs with the native output on the host.

```bash
bash "$scripts/run_smoke.sh" "$MODEL" "$OUTPUT"
cmp "$OUTPUT/native-result.json" "$OUTPUT/dspark-result.json"
cmp "$OUTPUT/native-result.json" "$OUTPUT/dspark-hbg-result.json"
```

Run the host handoff checks with `python -m pytest -q "$scripts/validate_adapter.py"`.
In a one-NPU allocation, set `PYPTO_DSPARK_NZ_TEST=1` and select
`-k native_expert_weights_and_nz_staging` for device weight layout and upload coverage.

## Expert weight staging on A3

[Single-request performance and run conditions](performance.md)

The eight-rank KERNEL recipe accepts `--expert-staging handoff|device|host`.
The default `handoff` converts the native expert weights after the first token.
With `device` or `host`, the worker prepares the decode banks before it accepts
the request. The native prefill reuses two layer-sized NZ buffers, reconstructing
the current layer's gate/up and down projections before its forward pass. The
experimental `host` option stages the packed gate/up bytes in CPU memory during
conversion (21.5 GiB per rank on the tested checkpoint).

The startup modes require Ascend Triton. For the measured configuration, set
`PYTORCH_NPU_ALLOC_CONF=expandable_segments:True` before starting Python and add
`--warm-native-decode --expert-staging device` (or `host`) to the KERNEL
`smoke.py` invocation. vLLM callers can set `dspark_expert_staging` in
`additional_config`. The worker still accepts a single complete prompt.

## Bind an existing A5 V4.1 native W13 graph

A V4.1 worker with an existing HBG KERNEL decode artifact can keep the
live vLLM Ascend gate/up weights on their original devices. This API
requires EP8, CP1, LM-head TP1, a 16-request bucket and three draft tokens.
The target must accept two read-only UINT8 address tables of shape
`[1920, 1, 128]`. The worker verifies the platform, artifact digest and
descriptor ABI before binding the tables. Obtain the expected SHA-256
of `artifact_manifest.json` from the build that produced the native graph.
Ordinary banked graphs can have the same request geometry.

In each owning process, initialize PyPTO on the current A5 device for
`host_build_graph` and use a Gloo group in expert-rank order.

```python
import torch

from dspark_kernel import DSparkRankKernel, load_dspark_kernel, rank_local_stage

with rank_local_stage(group, "restore V4.1 decode"):
    artifact = load_dspark_kernel(
        decode_directory, scratch, "decode", native_w13_sha256=expected_manifest_sha256,
    )
kernel = DSparkRankKernel(artifact, group, local_rank, language_model=native_model.language_model)
```

Supply the remaining `kernel.inputs` to `kernel.submit`, including W2,
the scales and the draft weights. All ranks call eager `submit` in the same
order. A failed input, owner or call-frame check stops every rank before
launch. For graph capture, agree on the recording result outside the
capture stream before publishing or replaying the graph.

```python
with rank_local_stage(group, "record V4.1 decode"):
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        kernel.submit(values)
    torch.npu.synchronize()
```

The kernel retains the original W13
owners and constructs the two address tables inside each process. Keep the
model and expert placement immutable until all work and captured graphs
have been retired. If recording before prefill, call
`kernel.native_w13.verify()` on all ranks after prefill and before replay
inside a `rank_local_stage`. Rebuild the bindings on any weight reload.
The `prepare.py` and `smoke.py` commands above still target A2/A3. A5
graph compilation, request scheduling and KV transfer are separate from
this binding API.
