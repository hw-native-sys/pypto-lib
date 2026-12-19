#!/usr/bin/env bash
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# Build on the CPU after sync, with the resolved PyPTO and Simpler checkouts.
# Usage: [PREFILL_SEED_VENV=/path/to/compatible/venv] bash build-toolchain.sh PYPTO_ROOT
set -eo pipefail
umask 077
fail() { echo "build-toolchain: $*" >&2; exit 1; }
[[ $# == 1 ]] || fail "expected the synchronized PyPTO source directory"
export PYPTO_ROOT
PYPTO_ROOT=$(cd "$1" && pwd -P)
export SIMPLER_ROOT="$PYPTO_ROOT/runtime" PTO_ISA_ROOT="$PYPTO_ROOT/runtime/build/pto-isa"
python3.11 -IB - "$(dirname "$0")" "$PYPTO_ROOT" "$SIMPLER_ROOT" <<'PY'
from pathlib import Path
import sys

sys.path.insert(0, sys.argv[1])
from sync import compiler_patch, git, verify

pypto, simpler = map(Path, sys.argv[2:])
sha = git("rev-parse", "HEAD", cwd=pypto)
verify(pypto, sha, compiler_patch(pypto, sha))
verify(simpler, git("rev-parse", "HEAD", cwd=simpler))
PY

jobs=${PREFILL_BUILD_JOBS:-8}
[[ "$jobs" =~ ^([1-9]|1[0-2])$ ]] || fail "PREFILL_BUILD_JOBS must be between 1 and 12"
export CMAKE_BUILD_PARALLEL_LEVEL="$jobs" MAX_JOBS="$jobs"
export PYTHONDONTWRITEBYTECODE=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=2
unset PYTHONHOME PYTHONPATH PYTHONUSERBASE PYTHONNOUSERSITE PYTHONOPTIMIZE PYPTO_SKIP_RUNTIME_PIN_CHECK
export TMPDIR="$PYPTO_ROOT/build/tmp" XDG_CACHE_HOME="$PYPTO_ROOT/build/cache"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
exec 9>"$PYPTO_ROOT/build/toolchain.lock"
flock 9

if [[ -n ${PREFILL_SEED_VENV:-} ]]; then
    PREFILL_SEED_VENV=$(cd "$PREFILL_SEED_VENV" && pwd -P)
fi
# Updating all submodules would reset the independently selected runtime.
for dep in 3rdparty/libbacktrace 3rdparty/msgpack-c; do
    path="$PYPTO_ROOT/$dep"
    revision=$(git -C "$PYPTO_ROOT" rev-parse "HEAD:$dep")
    if [[ ! -e "$path/.git" ]]; then
        timeout 300 git -C "$PYPTO_ROOT" submodule update --init --depth=1 -- "$dep"
    fi
    [[ $(git -C "$path" rev-parse HEAD) == "$revision" &&
       -z $(git -C "$path" status --porcelain) ]] || fail "wrong revision or dirty checkout $path"
done
[[ -e "$PTO_ISA_ROOT/.git" &&
   $(git -C "$PTO_ISA_ROOT" rev-parse HEAD) == "$(<"$SIMPLER_ROOT/pto_isa.pin")" &&
   -z $(git -C "$PTO_ISA_ROOT" status --porcelain) ]] || fail "PTO-ISA checkout differs from Simpler's pin"

if [[ -z ${ASCEND_HOME_PATH:-} ]]; then
    source "${CANN_ENV:-/usr/local/Ascend/cann/set_env.sh}"
fi
ptoas=$(sed -n 's/^PTOAS_VERSION=v\{0,1\}//p' "$PYPTO_ROOT/toolchain/versions.env")
export PTOAS_ROOT="${PTOAS_ROOT:-/usr/local/ptoas/$ptoas}"
[[ -d "$PTOAS_ROOT" ]] || fail "set PTOAS_ROOT to the PTOAS $ptoas installation"

venv="$SIMPLER_ROOT/.venv"
if [[ ! -x "$venv/bin/python" ]]; then
    python3.11 -m venv --system-site-packages "$venv"
fi
source "$venv/bin/activate"
python -c 'import sys; assert sys.version_info[:2] == (3, 11)'
cd "$PYPTO_ROOT"
# An optional trusted Python 3.11 environment can seed dependencies offline.
# Do not copy packages from either source checkout or any editable installs.
if [[ -n ${PREFILL_SEED_VENV:-} && ! "$PREFILL_SEED_VENV" -ef "$venv" && ! -f "$venv/.seeded" ]]; then
    source_pkgs="$PREFILL_SEED_VENV/lib/python3.11/site-packages"
    [[ -d "$source_pkgs" ]] || fail "PREFILL_SEED_VENV must be a Python 3.11 environment"
    for dep in nanobind cloudpickle tokenizers safetensors ml_dtypes einops decorator yaml _yaml pyyaml \
               huggingface_hub packaging requests certifi idna charset_normalizer urllib3 tqdm filelock fsspec; do
        for src in "$source_pkgs/$dep" "$source_pkgs/$dep"-*.dist-info; do
            if [[ -d "$src" ]]; then cp -a "$src" "$venv/lib/python3.11/site-packages/"; fi
        done
    done
    touch "$venv/.seeded"
fi
nanobind=$(sed -n 's/^nanobind==//p' build-constraints.txt)
[[ -n "$nanobind" ]] || fail "missing nanobind version in build-constraints.txt"
if ! python -c 'import cloudpickle, decorator, einops, ml_dtypes, nanobind, safetensors, tokenizers, yaml, sys
sys.exit(nanobind.__version__ != sys.argv[1])' "$nanobind" 2>/dev/null; then
    python -m pip install "nanobind==$nanobind" 'cloudpickle>=2.2' decorator einops ml_dtypes \
        safetensors 'tokenizers>=0.21,<0.22' pyyaml
fi
python -c 'import numpy; from torch import float8_e4m3fn, float8_e8m0fnu' ||
    fail "install NumPy and a PyTorch build with FP8 weights and scales"
export PATH="$PTOAS_ROOT/bin:$PATH"
export PYTHONPATH="$PTOAS_ROOT:$PYPTO_ROOT/python:$SIMPLER_ROOT:$SIMPLER_ROOT/python"
export PYTHONPATH="$PYTHONPATH:$ASCEND_HOME_PATH/python/site-packages:${ASCEND_OPP_PATH:-$ASCEND_HOME_PATH/opp}/built-in/op_impl/ai_core/tbe"

# Simpler invokes nested parallel builds with independent job counts.
cpus=$(python -c 'import os,sys; print(",".join(map(str, sorted(os.sched_getaffinity(0))[:int(sys.argv[1])])))' "$jobs")
build() {
    cmake -S "$1" -B "$2" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DPython_EXECUTABLE="$venv/bin/python" -Dnanobind_DIR="$(python -m nanobind --cmake_dir)"
    taskset -c "$cpus" cmake --build "$2" --target "$3" --parallel "$jobs"
}
build "$PYPTO_ROOT" "$PYPTO_ROOT/build" pypto_core
build "$SIMPLER_ROOT" "$SIMPLER_ROOT/build/native" build_package_a5
# A missing cross compiler can cause RuntimeBuilder to skip the A5 target.
for binary in aicore_kernel.o libaicpu_kernel.so libhost_runtime.so; do
    [[ -s "$SIMPLER_ROOT/build/lib/a5/onboard/host_build_graph/$binary" ]] || fail "missing A5 $binary"
done
python - "$(git -C "$SIMPLER_ROOT" rev-parse HEAD)" <<'PY'
import os
from pathlib import Path
import sys

from pypto import pypto_core
from pypto.runtime.runtime_pin import check_runtime_pin, runtime_tree_is_dirty
from pypto.runtime._prebuilt import BuildKind, prepare_prebuilt, read_prebuilt
from simpler_setup import ensure_pto_isa_root
from simpler_setup.tools import swimlane_converter

status = check_runtime_pin()
if not Path(pypto_core.__file__).resolve().is_relative_to(Path(os.environ["PYPTO_ROOT"]) / "python"):
    raise RuntimeError(f"External PyPTO extension: {pypto_core.__file__}")
if not status.extension_path or not Path(status.extension_path).resolve().is_relative_to(Path(os.environ["SIMPLER_ROOT"]) / "python"):
    raise RuntimeError(f"External Simpler extension: {status.extension_path}")
if status.installed != sys.argv[1] or status.expected != sys.argv[1] or runtime_tree_is_dirty(status):
    raise RuntimeError(f"Unexpected native Simpler revision: {status}")
if Path(ensure_pto_isa_root()).resolve() != Path(os.environ["PTO_ISA_ROOT"]).resolve():
    raise RuntimeError("Unexpected PTO-ISA directory")
print(f"Built {pypto_core.__file__} and Simpler {status.installed}")
PY
