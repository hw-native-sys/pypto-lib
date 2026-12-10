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
