#!/usr/bin/env bash
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
set -eo pipefail
: "${TASK_DEVICE:?Run inside an eight-device TaskQueue allocation}"
here="$(cd "$(dirname "$0")" && pwd)"
model="${1:?DSpark checkpoint directory}"
output="${2:?Prepared output directory}"
source "$here/python_env.sh"
export ASCEND_RT_VISIBLE_DEVICES="$TASK_DEVICE"
export VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export USE_MULTI_BLOCK_POOL=1 USE_MULTI_GROUPS_KV_CACHE=1
export VLLM_ASCEND_APPLY_DSV4_PATCH=1 VLLM_ASCEND_ENABLE_FLASHCOMM1=1 VLLM_ASCEND_ENABLE_FUSED_MC2=0
export NPU_SHMEM_SYMMETRIC_SIZE=2147483648 HCCL_BUFFSIZE=1024
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:False OMP_NUM_THREADS=1 OMP_PROC_BIND=false
unset VLLM_BATCH_INVARIANT
for mode in native dspark dspark-hbg; do
    case "$mode" in
        native) args=(--native) ;;
        dspark) args=(--kernels "$output/kernels/tmr" --expected-runtime tensormap_and_ringbuffer) ;;
        dspark-hbg) args=(--kernels "$output/kernels/hbg" --expected-runtime host_build_graph) ;;
    esac
    python "$here/smoke.py" --model "$model" --prompt "$output/prompt.json" --max-tokens 64 \
        "${args[@]}" --output "$output/$mode-result.json" 2>&1 | tee "$output/$mode.log"
done
