#!/usr/bin/env bash
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# You may obtain a copy of the License at:
#     http://www.hiascend.com/en/software/cann/community
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# Source with the integration script directory and its model directory name.
# The vLLM environment owns the Torch adapter. CANN also supplies a package named pypto.
vllm_kernel_scripts="$(cd "$1" && pwd)"
vllm_kernel_lib="$(cd "$vllm_kernel_scripts/../../.." && pwd)"
vllm_kernel_site="$(python -c 'import sysconfig; p=sysconfig.get_paths(); print(p["platlib"] + ":" + p["purelib"])')"
# V4.1 shares the rank kernel and weight views with the original V4 adapter.
if [[ "$vllm_kernel_scripts" == */deepseek-v4-1-flash-dspark-vllm-kernel ]]; then
    vllm_kernel_scripts+=":$vllm_kernel_lib/.github/scripts/deepseek-v4-flash-dspark-vllm-kernel"
fi
export PYTHONPATH="$vllm_kernel_scripts:$vllm_kernel_lib:$vllm_kernel_lib/models/$2:$vllm_kernel_lib/.github/scripts/vllm_common:$vllm_kernel_site${PYTHONPATH:+:$PYTHONPATH}${ASCEND_HOME_PATH:+:$ASCEND_HOME_PATH/python/site-packages}"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
unset vllm_kernel_scripts vllm_kernel_lib vllm_kernel_site
