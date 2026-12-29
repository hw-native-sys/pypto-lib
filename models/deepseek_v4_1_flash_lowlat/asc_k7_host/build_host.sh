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

host_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
native_root=${ASC_K7_NATIVE_ROOT:-"$host_dir/../kernels/asc_k7_native"}
build_dir=${ASC_K7_BUILD_DIR:-"$host_dir/_build"}
mkdir -p -- "$build_dir"
build_dir=$(cd -- "$build_dir" && pwd -P)
out_so=${ASC_K7_OUT_SO:-"$build_dir/libasc_k7_hbg_host.so"}
mkdir -p -- "$build_dir/objects" "$build_dir/tmp" "$(dirname -- "$out_so")"
out_so=$(cd -- "$(dirname -- "$out_so")" && pwd -P)/$(basename -- "$out_so")
export TMPDIR="$build_dir/tmp" TMP="$build_dir/tmp" TEMP="$build_dir/tmp"
exec 9>"$build_dir/build.lock"
flock 9

if [[ ! -f "$native_root/include/dsv41_k7/config.hpp" || ! -d "$native_root/csrc" ]]; then
    printf 'Ascend K7 device headers are missing. Set ASC_K7_NATIVE_ROOT to the native kernel directory.\n' >&2
    exit 1
fi
native_root=$(cd -- "$native_root" && pwd -P)

simpler_dir=${ASC_K7_SIMPLER_DIR:-}
if [[ -z "$simpler_dir" ]]; then
    simpler_dir=$(python3 - "$host_dir" <<'PY'
from importlib.util import find_spec
from pathlib import Path
import os
import sys

repo = Path(sys.argv[1]).resolve().parents[2]
roots = [repo / "runtime"]
if os.environ.get("PTOAS_ROOT"):
    roots.insert(0, Path(os.environ["PTOAS_ROOT"]) / "rt")
for name in ("simpler", "pypto"):
    spec = find_spec(name)
    if spec is None or spec.origin is None:
        continue
    for parent in Path(spec.origin).resolve().parents:
        roots.extend((parent, parent / "rt", parent / "runtime", parent / "simpler"))
for root in roots:
    if (root / "src/common/task_interface/assert_compat.cpp").is_file():
        print(root.resolve())
        break
PY
)
fi
if [[ ! -f "$simpler_dir/src/common/task_interface/assert_compat.cpp" ]]; then
    printf 'Simpler source headers are missing. Set ASC_K7_SIMPLER_DIR to the installed Simpler source root.\n' >&2
    exit 1
fi
simpler_dir=$(cd -- "$simpler_dir" && pwd -P)

cann_dir=${ASCEND_HOME_PATH:-${ASCEND_TOOLKIT_HOME:-}}
if [[ -z "$cann_dir" ]] && command -v ccec >/dev/null; then
    cann_dir=$(dirname -- "$(dirname -- "$(readlink -f -- "$(command -v ccec)")")")
fi
if [[ ! -f "$cann_dir/include/acl/acl.h" || ! -d "$cann_dir/lib64" ]]; then
    printf 'CANN headers and libraries are missing. Source the CANN setup script or set ASCEND_HOME_PATH.\n' >&2
    exit 1
fi
cann_dir=$(cd -- "$cann_dir" && pwd -P)
json_include=${ASC_K7_JSON_INCLUDE_DIR:-"$cann_dir/python/site-packages/pypto/lib/framework/3rd/include"}

native_objects=(
    engine_host engine_agentx agentx_replay draft_rank_packets ipc_mesh
    engram_window weights_mmap target_rank target_binder target_cache
    target_layer_packets target_leaf_packets target_prepare_host target_model_packets
    target_moe_packets w2_compact_loader w13_loader stream_expert_weights draft_binder
)
{
    printf 'host_dir := %s\nbuild_dir := %s\nout_so := %s\nnative_root := %s\nsimpler_dir := %s\ncann_dir := %s\njson_include := %s\n' \
        "$host_dir" "$build_dir" "$out_so" "$native_root" "$simpler_dir" "$cann_dir" "$json_include"
    printf 'native_objects := %s\n' "${native_objects[*]}"
    cat <<'MAKE'
.DEFAULT_GOAL := all
SHELL := /bin/bash
objects_dir := $(build_dir)/objects
CXXFLAGS += -std=c++17 -O2 -fPIC -Wall -Wextra -Werror -MMD -MP
CPPFLAGS += -I$(host_dir) -I$(host_dir)/runtime -I$(native_root)/include -I$(native_root)/csrc \
    -I$(native_root)/csrc/runtime -I$(cann_dir)/include -I$(cann_dir)/pkg_inc/runtime \
    -I$(cann_dir)/pkg_inc -I$(json_include) -I$(simpler_dir)/src/common \
    -I$(simpler_dir)/src/common/task_interface
CANN_LDFLAGS := -Wl,-z,defs -Wl,-rpath,$(cann_dir)/lib64 -L$(cann_dir)/lib64
WRAP_FLAGS := -Wl,--wrap=dsv41_upload_engram_ipc -Wl,--wrap=aclrtMalloc -Wl,--wrap=aclrtMemcpy
LDLIBS += -lascendcl -lruntime -lmsprofiler -ldl -pthread
objects := $(addprefix $(objects_dir)/,$(addsuffix .o,$(native_objects))) $(objects_dir)/assert_compat.o

.PHONY: all smoke check-nz
all: $(out_so)
smoke: $(build_dir)/smoke/libasc_k7_hbg_host.so
check-nz: $(build_dir)/test_tmpfs_nz
	$<

$(out_so): $(objects_dir)/asc_k7_hbg_host.o $(objects) $(build_dir)/host.map
	$(CXX) $(LDFLAGS) -shared $(CANN_LDFLAGS) $(WRAP_FLAGS) \
		-Wl,--version-script=$(build_dir)/host.map $(filter %.o,$^) $(LDLIBS) -o $@.next
	mv -f -- $@.next $@

$(build_dir)/smoke/libasc_k7_hbg_host.so: $(objects_dir)/asc_k7_hbg_smoke.o $(objects) $(build_dir)/smoke.map
	mkdir -p $(@D)
	$(CXX) $(LDFLAGS) -shared $(CANN_LDFLAGS) $(WRAP_FLAGS) \
		-Wl,--version-script=$(build_dir)/smoke.map $(filter %.o,$^) $(LDLIBS) -o $@.next
	mv -f -- $@.next $@

$(build_dir)/test_tmpfs_nz: $(objects_dir)/test_tmpfs_nz.o $(objects_dir)/draft_binder_test.o $(filter-out $(objects_dir)/draft_binder.o,$(objects))
	$(CXX) $(LDFLAGS) $(CANN_LDFLAGS) $^ $(LDLIBS) -o $@

$(objects_dir)/test_tmpfs_nz.o: $(host_dir)/test_tmpfs_nz.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -DASC_K7_NZ_TEST -c $< -o $@

$(objects_dir)/draft_binder_test.o: $(host_dir)/runtime/draft_binder.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -DASC_K7_NZ_TEST -c $< -o $@

$(objects_dir)/asc_k7_hbg_host.o: $(host_dir)/asc_k7_hbg_host.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(objects_dir)/asc_k7_hbg_smoke.o: $(host_dir)/asc_k7_hbg_host.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -DASC_K7_PRIMARY_SMOKE -c $< -o $@

$(objects_dir)/assert_compat.o: $(simpler_dir)/src/common/task_interface/assert_compat.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(objects_dir)/%.o: $(host_dir)/runtime/%.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

-include $(wildcard $(objects_dir)/*.d)
MAKE
} > "$build_dir/Makefile"

printf '%s\n' '{ global: asc_k7_host_*; local: *; };' > "$build_dir/host.map"
printf '%s\n' '{ global: asc_k7_host_*; asc_k7_smoke_*; local: *; };' > "$build_dir/smoke.map"
make -f "$build_dir/Makefile" -j16 "$@"
