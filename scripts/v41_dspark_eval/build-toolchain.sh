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
# Usage: [V41_SEED_VENV=/path/to/compatible/venv] bash build-toolchain.sh PYPTO_SRC
set -eo pipefail
umask 077
fail() { echo "build-toolchain: $*" >&2; exit 1; }
[[ $# == 1 ]] || fail "expected the synchronized PyPTO source directory"
export PYPTO_SRC
PYPTO_SRC=$(cd "$1" && pwd -P)
export SIMPLER_ROOT="$PYPTO_SRC/runtime" PTO_ISA_ROOT="$PYPTO_SRC/runtime/build/pto-isa"
for root in "$PYPTO_SRC" "$SIMPLER_ROOT"; do
    [[ -e "$root/.git" ]] || fail "run sync before building $root"
    [[ -z $(git -C "$root" status --porcelain --ignore-submodules=all) ]] || fail "dirty checkout $root"
done

jobs=${V41_BUILD_JOBS:-8}
[[ "$jobs" =~ ^([1-9]|1[0-2])$ ]] || fail "V41_BUILD_JOBS must be between 1 and 12"
export CMAKE_BUILD_PARALLEL_LEVEL="$jobs" MAX_JOBS="$jobs"
export PYTHONDONTWRITEBYTECODE=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=2
unset PYTHONHOME PYTHONPATH PYTHONUSERBASE PYTHONNOUSERSITE PYPTO_SKIP_RUNTIME_PIN_CHECK
export TMPDIR="$PYPTO_SRC/build/tmp" XDG_CACHE_HOME="$PYPTO_SRC/build/cache"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
exec 9>"$PYPTO_SRC/build/toolchain.lock"
flock 9

if [[ -n ${V41_SEED_VENV:-} ]]; then
    V41_SEED_VENV=$(cd "$V41_SEED_VENV" && pwd -P)
fi
# Fetch just the gitlinks. Updating all submodules would reset the selected
# runtime. Publish a checkout only after a successful fetch, so cron can retry.
for dep in 3rdparty/libbacktrace 3rdparty/msgpack-c; do
    path="$PYPTO_SRC/$dep"
    revision=$(git -C "$PYPTO_SRC" rev-parse "HEAD:$dep")
    if [[ ! -e "$path/.git" ]]; then
        url=$(git -C "$PYPTO_SRC" config -f .gitmodules --get "submodule.$dep.url")
        seed="${V41_SEED_VENV:-}/../../$dep"
        if [[ -n ${V41_SEED_VENV:-} && -e "$seed/.git" ]] && git -C "$seed" cat-file -e "$revision^{commit}"; then
            url=$seed
        fi
        staged=$(mktemp -d "$TMPDIR/dependency.XXXXXXXX")
        git -C "$staged" init -q
        git -C "$staged" fetch -q --no-tags --depth=1 -- "$url" "$revision"
        git -C "$staged" checkout -q --detach "$revision"
        mv -T "$staged" "$path"
    fi
    [[ $(git -C "$path" rev-parse HEAD) == "$revision" &&
       -z $(git -C "$path" status --porcelain) ]] || fail "wrong revision or dirty checkout $path"
done
if [[ -e "$PTO_ISA_ROOT" ]]; then
    [[ -e "$PTO_ISA_ROOT/.git" &&
       $(git -C "$PTO_ISA_ROOT" rev-parse HEAD) == "$(<"$SIMPLER_ROOT/pto_isa.pin")" &&
       -z $(git -C "$PTO_ISA_ROOT" status --porcelain) ]] || fail "PTO-ISA checkout differs from Simpler's pin"
fi

if [[ -z ${ASCEND_HOME_PATH:-} ]]; then
    source "${CANN_ENV:-/usr/local/Ascend/cann/set_env.sh}"
fi
ptoas=$(sed -n 's/^PTOAS_VERSION=v\{0,1\}//p' "$PYPTO_SRC/toolchain/versions.env")
export PTOAS_ROOT="${PTOAS_ROOT:-/usr/local/ptoas/$ptoas}"
[[ -d "$PTOAS_ROOT" ]] || fail "set PTOAS_ROOT to the PTOAS $ptoas installation"

venv="$SIMPLER_ROOT/.venv"
if [[ ! -x "$venv/bin/python" ]]; then
    python3.11 -m venv --system-site-packages "$venv"
fi
source "$venv/bin/activate"
python -c 'import sys; assert sys.version_info[:2] == (3, 11)'
cd "$PYPTO_SRC"
# An optional trusted Python 3.11 environment can seed dependencies offline.
# Do not copy packages from either source checkout or any editable installs.
if [[ -n ${V41_SEED_VENV:-} && ! "$V41_SEED_VENV" -ef "$venv" && ! -f "$venv/.seeded" ]]; then
    source_pkgs="$V41_SEED_VENV/lib/python3.11/site-packages"
    [[ -d "$source_pkgs" ]] || fail "V41_SEED_VENV must be a Python 3.11 environment"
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
python -c 'import torch, numpy' || fail "install torch and numpy for Python 3.11 first"
export PATH="$PTOAS_ROOT/bin:$PATH"
export PYTHONPATH="$PTOAS_ROOT:$PYPTO_SRC/python:$SIMPLER_ROOT:$SIMPLER_ROOT/python"
export PYTHONPATH="$PYTHONPATH:$ASCEND_HOME_PATH/python/site-packages:${ASCEND_OPP_PATH:-$ASCEND_HOME_PATH/opp}/built-in/op_impl/ai_core/tbe"

# Simpler invokes nested parallel builds with independent job counts.
cpus=$(python -c 'import os,sys; print(",".join(map(str, sorted(os.sched_getaffinity(0))[:int(sys.argv[1])])))' "$jobs")
build() {
    cmake -S "$1" -B "$2" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DPython_EXECUTABLE="$venv/bin/python" -Dnanobind_DIR="$(python -m nanobind --cmake_dir)"
    taskset -c "$cpus" cmake --build "$2" --target "$3" --parallel "$jobs"
}
build "$PYPTO_SRC" "$PYPTO_SRC/build" pypto_core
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
from simpler_setup import ensure_pto_isa_root

status = check_runtime_pin()
if not Path(pypto_core.__file__).resolve().is_relative_to(Path(os.environ["PYPTO_SRC"]) / "python"):
    raise RuntimeError(f"External PyPTO extension: {pypto_core.__file__}")
if not status.extension_path or not Path(status.extension_path).resolve().is_relative_to(Path(os.environ["SIMPLER_ROOT"]) / "python"):
    raise RuntimeError(f"External Simpler extension: {status.extension_path}")
if status.installed != sys.argv[1] or status.expected != sys.argv[1] or runtime_tree_is_dirty(status):
    raise RuntimeError(f"Unexpected native Simpler revision: {status}")
if Path(ensure_pto_isa_root()).resolve() != Path(os.environ["PTO_ISA_ROOT"]).resolve():
    raise RuntimeError("Unexpected PTO-ISA directory")
print(f"Built {pypto_core.__file__} and Simpler {status.installed}")
PY
