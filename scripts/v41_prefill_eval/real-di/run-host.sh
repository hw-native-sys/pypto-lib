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
capture="$(cd "$(dirname "$0")" && pwd)"
: "${TASK_DEVICE:?Eight-card task allocation required}"
: "${DI_RESULT:?Output directory required}"
IFS=, read -r -a cards <<< "$TASK_DEVICE"
[[ "${#cards[@]}" -eq 8 ]]
if [[ -n "${PREFILL_CANN_ENV:-}" ]]; then source "$PREFILL_CANN_ENV"; fi
di_repo="${PREFILL_DI_SOURCE:?}"
di_python="${PREFILL_DI_PYTHON:?}"
export DEEPINFER_ACCELERATOR=ascend
export CUDA_VISIBLE_DEVICES="$TASK_DEVICE" ASCEND_RT_VISIBLE_DEVICES="$TASK_DEVICE"
export DEEPINFER_USE_NEXTN_DECODE=${DI_NEXTN:-5} DEEPINFER_USE_MULTIMODAL_POOL=0 OMP_NUM_THREADS=1
export RANK=0 WORLD_SIZE=1 DEVICE_OFFSET=0 MASTER_ADDR=127.0.0.1
export MASTER_PORT=${MASTER_PORT:-29864}
# Python resource sharing needs short Unix socket paths.
export TMPDIR=/tmp
export TASK_QUEUE_ENABLE=0
export DI_SYNTHETIC_TRACE_KV_GIB=${DI_SYNTHETIC_TRACE_KV_GIB:-4}
: "${DI_PREFILL_CHUNK:?Prefill token budget required}"
cd "$di_repo"
export PYTHONPATH="$di_repo/examples:$di_repo:${PYTHONPATH:-}"
exec "$di_python" -u "$capture/benchmark.py" --model_name "${DI_MODEL_METADATA:?}" \
    --non_cached_tokens "${DI_NONCACHED:?}" --prefill_batch_size "$DI_PREFILL_CHUNK" --tracing_path "$DI_RESULT"
