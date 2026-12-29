# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Host-built A5 graphs for one strict per-layer Ascend K=7 decode step.

ASC_K7_BUILD_ROOT overrides the generated Mode A header location. By default,
prefer the HBG scratch build when available and fall back to build/track0.
"""

import json
import os
from pathlib import Path
import re

import pypto.language as pl
import pypto.language.distributed as pld
from pypto import ir
from pypto.backend import BackendType
from pypto.pypto_core.passes import RuntimeKind
from pypto.runtime import pto_isa_include_dir

TP_SIZE = 8
CLUSTERS = 32
SOURCE_LAYERS = (2, 8, 14, 20, 24, 28, 32, 36)
_SOURCE_LAYER_MASK = sum(1 << layer for layer in SOURCE_LAYERS)
_KERNELS = Path(__file__).resolve().parent / "kernels"
_ASC_K7_ROOT = Path(os.environ.get("ASC_K7_SOURCE_ROOT", Path.home() / "work/dsv41-scratch/pure-asc-k7"))
_ASC_K7_HBG_BUILD = _ASC_K7_ROOT.parent.parent / "tmp/pypto-hbg-perlayer/tmp/c2-attn-h0/asc-k7-c2"
if "ASC_K7_BUILD_ROOT" in os.environ:
    _ASC_K7_BUILD_ROOT = Path(os.environ["ASC_K7_BUILD_ROOT"])
elif (
    (_ASC_K7_HBG_BUILD / "resident-mode-a/resident_native_target.hpp").is_file()
    and (_ASC_K7_HBG_BUILD / "generated/resident_native_generated_prepare.hpp").is_file()
):
    _ASC_K7_BUILD_ROOT = _ASC_K7_HBG_BUILD
else:
    _ASC_K7_BUILD_ROOT = _ASC_K7_ROOT / "build/track0"
_MODEL_DIR = _ASC_K7_ROOT / "track1-engine/src/models/deepseek_v4_1_flash_lowlat"
_RESIDENT = _ASC_K7_BUILD_ROOT / "resident-mode-a"
_ASC_K7_INCLUDES = (
    pto_isa_include_dir(), _KERNELS, _RESIDENT, _RESIDENT / "kernels",
    _ASC_K7_ROOT / "include", _ASC_K7_ROOT / "csrc", _ASC_K7_ROOT / "csrc/runtime",
    _MODEL_DIR, _MODEL_DIR / "kernels", _ASC_K7_BUILD_ROOT / "generated",
    _ASC_K7_ROOT / "track3-moe-mla/draft_lm_k7", _ASC_K7_ROOT / "csrc/ascend_kernels/engram",
)
_PREPARE = _KERNELS / "asc_k7_prepare_tp8.cpp"
_SWA = _KERNELS / "asc_k7_target_swa_tp8.cpp"
_SOURCE = _KERNELS / "asc_k7_target_source_tp8.cpp"
_REUSE = _KERNELS / "asc_k7_target_reuse_tp8.cpp"
_TAIL_FRONT = _KERNELS / "asc_k7_tail_front_tp8.cpp"
_DRAFT = _KERNELS / "asc_k7_draft_layer_tp8.cpp"
_TAIL_MARKOV = _KERNELS / "asc_k7_tail_markov_tp8.cpp"
_MARKOV = _KERNELS / "asc_k7_build_markov_tp8.cpp"


@pl.jit.extern(core_type="mixed", aic_source=_PREPARE, aiv_source=_PREPARE,
               include_dirs=_ASC_K7_INCLUDES, dual_aiv_dispatch=True)
def asc_k7_prepare_tp8(handles: pl.Tensor[[4], pl.INT64], carry: pl.InOut[pl.Tensor[[16], pl.INT64]]):
    ...


@pl.jit.extern(core_type="mixed", aic_source=_SWA, aiv_source=_SWA,
               include_dirs=_ASC_K7_INCLUDES, dual_aiv_dispatch=True)
def asc_k7_target_swa_tp8(
    handles: pl.Tensor[[4], pl.INT64], carry: pl.InOut[pl.Tensor[[16], pl.INT64]], layer_id: pl.Scalar[pl.INT32],
):
    ...


@pl.jit.extern(core_type="mixed", aic_source=_SOURCE, aiv_source=_SOURCE,
               include_dirs=_ASC_K7_INCLUDES, dual_aiv_dispatch=True)
def asc_k7_target_source_tp8(
    handles: pl.Tensor[[4], pl.INT64], carry: pl.InOut[pl.Tensor[[16], pl.INT64]], layer_id: pl.Scalar[pl.INT32],
):
    ...


@pl.jit.extern(core_type="mixed", aic_source=_REUSE, aiv_source=_REUSE,
               include_dirs=_ASC_K7_INCLUDES, dual_aiv_dispatch=True)
def asc_k7_target_reuse_tp8(
    handles: pl.Tensor[[4], pl.INT64], carry: pl.InOut[pl.Tensor[[16], pl.INT64]], layer_id: pl.Scalar[pl.INT32],
):
    ...


@pl.jit.extern(core_type="mixed", aic_source=_TAIL_FRONT, aiv_source=_TAIL_FRONT,
               include_dirs=_ASC_K7_INCLUDES, dual_aiv_dispatch=True)
def asc_k7_tail_front_tp8(handles: pl.Tensor[[4], pl.INT64], carry: pl.InOut[pl.Tensor[[16], pl.INT64]]):
    ...


@pl.jit.extern(core_type="mixed", aic_source=_DRAFT, aiv_source=_DRAFT,
               include_dirs=_ASC_K7_INCLUDES, dual_aiv_dispatch=True)
def asc_k7_draft_layer_tp8(
    handles: pl.Tensor[[4], pl.INT64], carry: pl.InOut[pl.Tensor[[16], pl.INT64]], layer_id: pl.Scalar[pl.INT32],
):
    ...


@pl.jit.extern(core_type="mixed", aic_source=_TAIL_MARKOV, aiv_source=_TAIL_MARKOV,
               include_dirs=_ASC_K7_INCLUDES, dual_aiv_dispatch=True)
def asc_k7_tail_markov_tp8(handles: pl.Tensor[[4], pl.INT64], carry: pl.InOut[pl.Tensor[[16], pl.INT64]]):
    ...


@pl.jit.extern(core_type="mixed", aic_source=_MARKOV, aiv_source=_MARKOV,
               include_dirs=_ASC_K7_INCLUDES, dual_aiv_dispatch=True)
def asc_k7_build_markov_tp8(markov_ptrs: pl.Tensor[[4], pl.INT64], done: pl.InOut[pl.Tensor[[8], pl.INT64]]):
    ...


@pl.jit(auto_scope=False)
def asc_k7_step_rank(handles: pl.Tensor[[4], pl.INT64], carry: pl.InOut[pl.Tensor[[16], pl.INT64]]):
    pl.system.set_outer_calendar_hash(0)
    with pl.spmd(CLUSTERS, sync_start=True, allow_early_resolve=True):
        asc_k7_prepare_tp8(handles, carry)
    for layer in pl.unroll(40):
        if layer < 2:
            with pl.spmd(CLUSTERS, sync_start=True, allow_early_resolve=True):
                asc_k7_target_swa_tp8(handles, carry, pl.cast(layer, pl.INT32))
        elif ((_SOURCE_LAYER_MASK >> layer) & 1) != 0:
            with pl.spmd(CLUSTERS, sync_start=True, allow_early_resolve=True):
                asc_k7_target_source_tp8(handles, carry, pl.cast(layer, pl.INT32))
        else:
            with pl.spmd(CLUSTERS, sync_start=True, allow_early_resolve=True):
                asc_k7_target_reuse_tp8(handles, carry, pl.cast(layer, pl.INT32))
    with pl.spmd(CLUSTERS, sync_start=True, allow_early_resolve=True):
        asc_k7_tail_front_tp8(handles, carry)
    for layer in pl.unroll(3):
        with pl.spmd(CLUSTERS, sync_start=True, allow_early_resolve=True):
            asc_k7_draft_layer_tp8(handles, carry, pl.cast(layer, pl.INT32))
    with pl.spmd(CLUSTERS, sync_start=True, allow_early_resolve=True):
        asc_k7_tail_markov_tp8(handles, carry)


@pl.jit(auto_scope=False)
def asc_k7_build_markov_rank(markov_ptrs: pl.Tensor[[4], pl.INT64], done: pl.InOut[pl.Tensor[[8], pl.INT64]]):
    pl.system.set_outer_calendar_hash(0)
    with pl.spmd(CLUSTERS, sync_start=True):
        asc_k7_build_markov_tp8(markov_ptrs, done)


@pl.jit.host
def asc_k7_step_tp8(
    handles: pl.Array[TP_SIZE, pl.Tensor[[4], pl.INT64]],
    carry: pl.InOut[pl.Array[TP_SIZE, pl.Tensor[[16], pl.INT64]]],
):
    with pld.spmd(TP_SIZE):
        rank = pld.rank_idx()
        asc_k7_step_rank(handles[rank], carry[rank])


@pl.jit.host
def asc_k7_build_markov_program(
    markov_ptrs: pl.Array[TP_SIZE, pl.Tensor[[4], pl.INT64]],
    done: pl.InOut[pl.Array[TP_SIZE, pl.Tensor[[8], pl.INT64]]],
):
    with pld.spmd(TP_SIZE):
        rank = pld.rank_idx()
        asc_k7_build_markov_rank(markov_ptrs[rank], done[rank])


def _expected_step():
    launches = [(_PREPARE.stem, None)]
    for layer in range(40):
        if layer < 2:
            name = _SWA.stem
        elif layer in SOURCE_LAYERS:
            name = _SOURCE.stem
        else:
            name = _REUSE.stem
        launches.append((name, layer))
    launches.append((_TAIL_FRONT.stem, None))
    launches.extend((_DRAFT.stem, layer) for layer in range(3))
    launches.append((_TAIL_MARKOV.stem, None))
    return launches


def _validate_program(path: Path, entry: str, inputs: tuple[str, str], extent: int, expected):
    meta = json.loads((path / "distributed_meta.json").read_text())
    binding = [
        (item["name"].split("__ssa")[0], item["direction"], item["dtype"], item["shape"], item.get("array_extent"))
        for item in meta["params"]
    ]
    required = [(inputs[0], "In", "int64", [4], TP_SIZE), (inputs[1], "InOut", "int64", [extent], TP_SIZE)]
    if binding != required or meta["distributed_config"]["runtime"] != "host_build_graph":
        raise ValueError(f"{path} has an unexpected distributed binding or runtime: {binding}")
    chip = path / "next_levels" / entry
    config = (chip / "kernel_config.py").read_text()
    names = {int(key): name for key, name in re.findall(r'"func_id":\s*(\d+),\s*"name":\s*"([^"]+)"', config)}
    if not names or any("mega_" in name for name in names.values()):
        raise ValueError(f"{chip} has missing kernels or an unexpected grouped kernel")
    text = (chip / "orchestration" / f"{entry}.cpp").read_text()
    if not re.search(r"rt_set_outer_calendar_hash\((?:static_cast<uint64_t>\(0\)|0)\)", text):
        raise ValueError(f"{entry} is missing the static outer-calendar key")
    actual = []
    pattern = (
        r"CoreTaskArgs (params_t\d+);(.*?)MixedKernels (mixed_\d+) = \{(\d+), (\d+), (\d+)\};"
        r"\s*[^\n]*rt_submit_task\(\3, \1\)"
    )
    for _, args, _, aic, aiv0, aiv1 in re.findall(pattern, text, re.S):
        cube, vector = names[int(aic)], names[int(aiv0)]
        name = re.sub(r"(?:__\d+)?_aic$", "", cube)
        if (
            aiv0 != aiv1 or re.sub(r"(?:__\d+)?_aiv$", "", vector) != name
            or ".set_block_num(32);" not in args or ".set_require_sync_start(true);" not in args
            or (entry == "asc_k7_step_rank" and ".set_allow_early_resolve(true);" not in args)
            or len(re.findall(r"\.add_input\(", args)) != 1 or len(re.findall(r"\.add_inout\(", args)) != 1
        ):
            raise ValueError(f"{entry} has an invalid MIX launch for {name}")
        scalars = re.findall(r"\.add_scalar\((.*?)\);", args)
        layer_id = None
        if scalars:
            layer = re.fullmatch(r"\(uint64_t\)static_cast<int32_t>\((\d+)\)", scalars[0])
            if len(scalars) != 1 or layer is None:
                raise ValueError(f"{entry} requires a literal layer id for {name}: {scalars}")
            layer_id = int(layer[1])
        actual.append((name, layer_id))
    if actual != expected or text.count("rt_submit_task(") != len(expected):
        raise ValueError(f"{entry} expected {len(expected)} launches, found {actual}")
    return len(actual)


def validate_asc_k7_graphs(out_dir: Path) -> dict[str, int]:
    """Validate the executable launch sequence and rank-local ABI of both graphs."""
    out_dir = Path(out_dir)
    return {
        "step": _validate_program(out_dir / "step", "asc_k7_step_rank", ("handles", "carry"), 16, _expected_step()),
        "markov": _validate_program(
            out_dir / "markov", "asc_k7_build_markov_rank", ("markov_ptrs", "done"), 8, [(_MARKOV.stem, None)],
        ),
    }


def build_asc_k7_graphs(out_dir: Path) -> dict[str, int]:
    """Lower and verify both distributed graph artifacts offline."""
    out_dir = Path(out_dir)
    config = ir.DistributedConfig(device_ids=list(range(TP_SIZE)), num_sub_workers=0, runtime="host_build_graph")
    for name, program in (("step", asc_k7_step_tp8), ("markov", asc_k7_build_markov_program)):
        ir.compile(
            program.specialize(), output_dir=str(out_dir / name), backend_type=BackendType.Ascend950,
            distributed_config=config, runtime=RuntimeKind.HOST_BUILD_GRAPH, dump_passes=False,
        )
    return validate_asc_k7_graphs(out_dir)
