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
# The private site file selects the reviewed driver, shared sources, trusted
# Python seed, CANN and the two work directories. Keep it outside the PR.
source "$(dirname "$0")/site.sh"
cd "$DRIVER"
test "$(git rev-parse HEAD)" = "$V41_DRIVER_SHA"
test -z "$(git status --porcelain)"
unset TASK_DEVICE
export TMPDIR="$D/tmp" XDG_CACHE_HOME="$D/cache"
for attempt in 1 2 3; do
    if "$V41_SEED_VENV/bin/python" -u "$E" sync --workdir "$BASE" --version-mode latest --lang en; then
        break
    fi
    if [[ $attempt == 3 ]]; then exit 1; fi
    sleep 15
done
"$V41_SEED_VENV/bin/python" -u "$DRIVER/scripts/v41_daily/select_run.py"
source "$TRACK/resolved.sh"
cd "$DRIVER"
export CCACHE_DIR="$BASE/ccache"
export V41_BUILD_JOBS="${V41_BUILD_JOBS:-10}"
bash scripts/v41_dspark_eval/build-toolchain.sh "$PYPTO_SRC"
cp "$V41_EVAL_SOURCES/latest.json" "$TRACK/latest.json.new"
mv -f "$TRACK/latest.json.new" "$TRACK/latest.json"
