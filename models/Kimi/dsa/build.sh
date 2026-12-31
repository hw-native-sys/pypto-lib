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
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
out="${PYPTO_PROG_BUILD_DIR:-$root/build_output}/Kimi"
mkdir -p "$out"
ops="$ASCEND_HOME_PATH/opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc"
inc="$ASCEND_HOME_PATH/asc/include"
highlevel="$ASCEND_HOME_PATH/$(uname -m)-linux/ascendc/include/highlevel_api"
bisheng -O3 -std=c++17 -xcce --npu-arch=dav-3510 -fPIC -shared \
    -I"$ASCEND_HOME_PATH/asc" -I"$inc" -I"$inc/basic_api" -I"$inc/interface" -I"$highlevel" \
    -I"$ops/common" -I"$ops/common/op_kernel" -I"$ops/kv_quant_sparse_flash_attention/op_kernel/arch35" \
    -I"$ops/quant_lightning_indexer_v2/op_kernel/arch35" \
    "$here/index.cpp" "$here/qa.cpp" "$here/gate.cpp" "$here/pack.cpp" "$here/sfa.cpp" \
    -L"$ASCEND_HOME_PATH/lib64" -lprofapi -lruntime -o "$out/dsa.so"
