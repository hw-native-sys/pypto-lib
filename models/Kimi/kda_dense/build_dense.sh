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
tp="${KIMI_TP_DIR:-$here/../tp}"
moe="${KIMI_MOE_DIR:-$here/../megamoe}"
test -f "$tp/send.hpp" || { echo "Set KIMI_TP_DIR to the Kimi TP directory" >&2; exit 2; }
test -f "$moe/shared.hpp" || { echo "Set KIMI_MOE_DIR to the Kimi MegaMoE directory" >&2; exit 2; }
mkdir -p "$out"
a=${ASCEND_HOME_PATH:?Source the CANN environment first}
if [[ ! -f "$a/asc/include/comm_api/aicore/asccomm/asccomm.h" ]]; then
    echo "Expected the Ascend C communication headers with asc::asccomm" >&2
    exit 2
fi
bisheng -O3 -std=c++17 -xcce --npu-arch=dav-3510 -fPIC -shared -DKIMI_EP_SIZE=2 \
    -I"$tp" -I"$moe" -I"$a/include" -I"$a/include/hccl" -I"$a/include/hcomm" -I"$a/pkg_inc/hcomm" \
    -I"$a/asc" -I"$a/asc/include" -I"$a/asc/include/basic_api" -I"$a/asc/include/adv_api" \
    -I"$a/asc/include/comm_api/aicore/asccomm" -I"$a/asc/include/interface" -I"$a/asc/impl" -I"$a/asc/impl/basic_api" \
    "$here/dense.cpp" -L"$a/lib64" -lprofapi -o "$out/first_dense.so"
