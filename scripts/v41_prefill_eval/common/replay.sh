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
mode=$1
if [[ -n "${PREFILL_CANN_ENV:-}" ]]; then source "$PREFILL_CANN_ENV"; fi
source "${PREFILL_SELECTED_ENV:?}"
out=$(cd "$(dirname "$0")" && pwd)
repo="$out/src"
cd "$out"
export PYTHONPATH="$PYPTO_ROOT/python:$repo:${PYTHONPATH:-}"
export PYPTO_BENCH=0 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TMPDIR="$(cat tmp-dir)"
mapfile -t flags < flags
entry="$repo/models/deepseek_v4_1_flash/prefill_fwd.py"
read -r artifact < build-dir
if [[ "$mode" == run ]]; then
    IFS=, read -r -a cards <<< "$TASK_DEVICE"
    [[ "${#cards[@]}" -eq 8 ]]
    export SIMPLER_DEVICE_STRACE_ENABLE=1 PYPTO_RUNTIME_LOG=timing
    flags+=(--log-level timing -d "${TASK_DEVICE:?Expected eight allocated devices}")
    printf "%s\n" "$TASK_DEVICE" > allocated-devices
fi
exec "$PREFILL_PTO_PYTHON" -u "$out/shared_fixture.py" "$mode" "$out/shared" "$entry" -- "${flags[@]}" --runtime-dir "$artifact" --enable-chip-swimlane "${PREFILL_CHIP_SWIMLANE:-0}"
