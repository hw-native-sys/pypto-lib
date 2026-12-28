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
out="${PYPTO_PROG_BUILD_DIR:-$root/build_output}/kimi_k3_2_flash"
mkdir -p "$out"
tp_dir="${KIMI_TP_DIR:-$root/models/Kimi/tp}"
test -f "$tp_dir/window.hpp" || { echo "Set KIMI_TP_DIR to the Kimi tp directory" >&2; exit 2; }
# Dtype pairs are fixed at model load. Specialize away all unused
# conversions and mixed-precision branches before graph capture.
for latent in 1 0; do
    for shared in 0 1; do
        bisheng -O3 -std=c++17 -xcce --npu-arch=dav-3510 -fPIC -shared -DKIMI_EP_SIZE=8 -DKIMI_K32_FLASH \
            -DKIMI_LATENT_MX="$latent" -DKIMI_SHARED_MX="$shared" -I"$tp_dir" -I"$root/models/Kimi/megamoe" \
            -I"$ASCEND_HOME_PATH/asc/include" "$here/mega_moe.cpp" -L"$ASCEND_HOME_PATH/lib64" \
            -lprofapi -o "$out/mega_moe_${latent}${shared}.so"
    done
done
