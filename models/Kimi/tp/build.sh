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
a=${ASCEND_HOME_PATH:?Source the CANN environment first}
if [[ ! -f "$a/asc/include/comm_api/aicore/asccomm/asccomm.h" ]]; then
    echo "Expected the Ascend C communication headers with asc::asccomm" >&2
    exit 2
fi
includes=(-I"$a/include" -I"$a/include/hccl" -I"$a/include/hcomm" -I"$a/pkg_inc/hcomm")
bisheng -O3 -std=c++17 -fPIC -c "${includes[@]}" -I"$a/include/hcomm/ccu" -I"$a/pkg_inc/hcomm/ccu" \
    "$here/channels.cpp" -o "$out/channels.o"
bisheng -O3 -std=c++17 -fPIC -xcce --npu-arch=dav-3510 "${includes[@]}" \
    -I"$a/asc" -I"$a/asc/include" -I"$a/asc/include/basic_api" -I"$a/asc/include/adv_api" \
    -I"$a/asc/include/comm_api/aicore/asccomm" -I"$a/asc/include/interface" -I"$a/asc/impl" -I"$a/asc/impl/basic_api" \
    -c "$here/transfer.cpp" -o "$out/transfer.o"
bisheng -shared "$out/transfer.o" "$out/channels.o" -L"$a/lib64" -Wl,--no-as-needed \
    -lhcomm -lhccl -lascendcl -lprofapi -lstdc++ -o "$out/tp.so"
