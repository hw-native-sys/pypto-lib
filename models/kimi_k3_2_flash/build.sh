#!/usr/bin/env bash
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
set -euo pipefail
cd "$(dirname "$0")/../.."
out="${PYPTO_PROG_BUILD_DIR:-build_output}/kimi_k3_2_flash"
mkdir -p "$out"
case "${1:-verify}" in
    verify) source_name=mega ;;
    prefill) source_name=prefill ;;
    *) echo "Usage: bash build.sh [verify|prefill]" >&2; exit 2 ;;
esac
bisheng -O3 -std=c++17 -xcce --npu-arch=dav-3510 -fPIC -shared \
    -I"$ASCEND_HOME_PATH/asc/include" "models/kimi_k3_2_flash/kernels/$source_name.cpp" \
    -L"$ASCEND_HOME_PATH/lib64" -lprofapi -o "$out/$source_name.so"
