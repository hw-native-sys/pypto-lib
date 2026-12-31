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
source "$here/../vllm_kernel_env.sh" "$here" deepseek_v4_1_flash
export ASCEND_RT_VISIBLE_DEVICES="$TASK_DEVICE"
export VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_V2_MODEL_RUNNER=1
export NPU_SHMEM_SYMMETRIC_SIZE="${NPU_SHMEM_SYMMETRIC_SIZE:-1073741824}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=8 "$here/smoke_v41.py" "$@"
