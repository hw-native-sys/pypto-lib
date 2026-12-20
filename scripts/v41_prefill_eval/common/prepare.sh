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
out=$(cd "$(dirname "$0")" && pwd)
repo="$out/src"
cd "$out"
export PYTHONPATH="$PYPTO_ROOT/python:$repo:${PYTHONPATH:-}"
export PYPTO_BENCH=0 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TMPDIR="$(cat tmp-dir)"
mapfile -t flags < flags
entry="$repo/models/deepseek_v4_1_flash/prefill_fwd.py"
"$PREFILL_PTO_PYTHON" "$entry" --help > help.txt
compile_flags=()
for ((i=0; i<${#flags[@]}; ++i)); do
    case "${flags[i]}" in
        --start-pos|--max-seq-len|--query-lens|--replay-lens) ((i+=1));;
        *) compile_flags+=("${flags[i]}");;
    esac
done
"$PREFILL_PTO_PYTHON" -u "$entry" "${compile_flags[@]}" --query-lens 16 --replay-lens 16 --max-seq-len 16 --enable-chip-swimlane 1 --compile-only > compile.log 2>&1
shopt -s nullglob
artifacts=("$out"/build_output/_jit_l3_prefill_fwd_*)
[[ ${#artifacts[@]} == 1 ]]
printf '%s\n' "${artifacts[0]}" > build-dir
"$PREFILL_PTO_PYTHON" - "${artifacts[0]}" <<'PY' > binaries.log 2>&1
from pathlib import Path
import sys
from pypto.runtime._prebuilt import BuildKind, prepare_prebuilt, read_prebuilt
art = Path(sys.argv[1])
prepare_prebuilt(art, "a5", BuildKind.DISTRIBUTED)
read_prebuilt(art, "a5", BuildKind.DISTRIBUTED)
print("A5 distributed binaries verified", art)
PY
touch binaries-ready
