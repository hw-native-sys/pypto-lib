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
tp_dir="${KIMI_TP_DIR:-$here/../tp}"
test -f "$tp_dir/window.hpp" || { echo "Set KIMI_TP_DIR to the Kimi tp directory" >&2; exit 2; }
# Compile the same device algorithm with constant peer counts. Existing
# two-rank callers continue to use megamoe.so.
for ranks in 2 4 8; do
    target="megamoe_ep${ranks}.so"
    if [[ "$ranks" == 2 ]]; then
        target=megamoe.so
    fi
    bisheng -O3 -std=c++17 -xcce --npu-arch=dav-3510 -fPIC -shared -DKIMI_EP_SIZE="$ranks" \
        -I"$tp_dir" -I"$ASCEND_HOME_PATH/asc/include" "$here"/*.cpp \
        -L"$ASCEND_HOME_PATH/lib64" -lprofapi -o "$out/$target"
done
