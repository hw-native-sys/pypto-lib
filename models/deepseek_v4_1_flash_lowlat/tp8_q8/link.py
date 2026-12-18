# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Compile the private host adapter and link the contracted PyPTO rank program."""

import ctypes
import hashlib
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

from pypto.runtime import _device_image, pto_isa_include_dir
from pypto.runtime._prebuilt import BuildKind, load_prebuilt, read_prebuilt
from pypto.runtime.kernel_compiler import KernelCompiler
from simpler.task_interface import ArgDirection, ChipCallable, CoreCallable

from . import ASSETS, HOST, KERNELS, STACK, fusion
from .layout import STEPS, rank_layout

RUNTIME = "libhost_runtime.so"


def _compile(build, output, source, defines=()):
    commands = json.loads((build / "compile_commands.json").read_text())
    unit = next(row for row in commands if row["file"].endswith("/runtime_maker.cpp"))
    command = shlex.split(unit["command"])
    index = command.index("-o")
    args = [*command[:index], *defines, "-o", output, "-c", HOST / source]
    subprocess.run(args, cwd=build, check=True)


def _symbols(build):
    commands = json.loads((build / "compile_commands.json").read_text())
    unit = next(row for row in commands if row["file"].endswith("/runtime_maker.cpp"))
    command = shlex.split(unit["command"])
    symbols = subprocess.check_output(["nm", command[command.index("-o") + 1]], cwd=build, text=True)
    (planner,) = [
        v.split()[-1] for v in symbols.splitlines() if " U " in v and "26plan_and_rewrite_host_heap" in v
    ]
    (calendar,) = [
        v.split()[-1]
        for v in symbols.splitlines()
        if " W _ZN7simpler10percounter21build_static_calendar" in v
    ]
    return planner, calendar


def _link(build, destination, extra):
    # Use the original object order. CMake may use a different generator
    # for its CPU and device builds.
    link = build / "CMakeFiles/host_runtime.dir/link.txt"
    if link.exists():
        command = shlex.split(link.read_text())
    else:
        commands = subprocess.check_output(["ninja", "-t", "commands", RUNTIME], cwd=build, text=True)
        command = shlex.split(commands.strip().splitlines()[-1].split("&&")[1])
    command[command.index("-o") + 1] = destination
    subprocess.run([*command, *extra], cwd=build, check=True)


def _runner(output):
    sdk = Path(os.environ["ASCEND_HOME_PATH"])
    common = ASSETS / "src/common"
    includes = [common, common / "platform/include", common / "task_interface", sdk / "include"]
    libraries = [output, Path(os.getenv("CONDA_PREFIX", sys.prefix)) / "lib", sdk / "lib64"]
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-pthread",
            *["-I" + str(path) for path in includes],
            HOST / "resident.cpp",
            *["-L" + str(path) for path in libraries],
            "-Wl,-rpath,$ORIGIN:" + str(libraries[1]),
            "-lhost_runtime",
            "-lascendcl",
            "-ldl",
            "-lcrypto",
            "-o",
            output / "resident",
        ],
        check=True,
    )


def compile_host(output):
    simpler = Path(os.environ["SIMPLER_ROOT"]).resolve()

    def build_path(target):
        build = simpler / "build/cache/a5" / target / "host_build_graph/host"
        library = simpler / "build/lib/a5" if target == "sim" else STACK
        reference = library / target / "host_build_graph" / RUNTIME
        if (
            hashlib.sha256((build / RUNTIME).read_bytes()).digest()
            != hashlib.sha256(reference.read_bytes()).digest()
        ):
            raise ValueError(f"source tree and installed {target} HBG objects disagree")
        return build

    sim = build_path("sim")
    _compile(sim, output / "inspect.o", "inspect.cpp")
    _link(sim, output / "libinspect.so", [output / "inspect.o"])
    device = build_path("onboard")
    planner, calendar = _symbols(device)
    adapter = output / "static_args.o"
    guide = output / "guided.o"
    _compile(device, adapter, "static_args.cpp", [f'-DHEAP_PLANNER_NAME="{planner}"'])
    _compile(device, guide, "guided.cpp", [f'-DCALENDAR_ENTRY="{calendar}"'])
    _link(
        device,
        output / RUNTIME,
        [adapter, "-Wl,--wrap=publish_run_image_impl", "-Wl,--wrap=" + planner, guide],
    )
    _runner(output)


class LayerCompiler(KernelCompiler):
    """Keep the layer entry at byte zero even with an outlined inner loop."""

    def _run(self, cmd, output, label, *, env=None):
        if label == "Incore":
            cmd = [cmd[0], "-ffunction-sections", *cmd[1:]]
        if label == "Incore-link":
            order = output.with_name("entry.order")
            order.write_text("kernel_entry\n")
            cmd = [cmd[0], "--symbol-ordering-file=" + str(order), *cmd[1:]]
        return super()._run(cmd, output, label, env=env)


def _inspect(output, names, image, *, fused):
    # The host builder sees tagged virtual addresses. All aliases and views
    # are preserved, and the CPU never reads a tensor payload.
    sim = Path(os.environ["SIMPLER_ROOT"]) / "build/lib/libcpu_sim_context.so"
    ctypes.CDLL(str(sim), mode=ctypes.RTLD_GLOBAL)
    lib = ctypes.CDLL(str(output / "libinspect.so"))
    lib.inspect_hbg.argtypes = [ctypes.c_char_p] * 3 + [ctypes.c_int]
    dest = image.with_suffix(".tasks")
    files = (image, output / "rank0.layout", dest)
    rc = lib.inspect_hbg(*(os.fsencode(p) for p in files), 3 if fused else 1)
    if rc:
        raise RuntimeError(f"could not bind the CPU graph ({rc})")
    tasks = []
    for row in dest.read_text().splitlines():
        meta, fanin, tensors, values = row.split("|")
        index, kind, blocks, *ids = map(int, meta.split())
        deps = list(map(int, fanin.split()))
        mask = sum(1 << i for i, k in enumerate(ids) if k != -1)
        name = "+".join(names[k] for k in sorted(set(ids)) if k != -1) or "-"
        if index != len(tasks) or any(d < 0 or d >= index for d in deps):
            raise ValueError(f"invalid predecessor of task {index}")
        tasks.append(
            dict(
                t=index,
                kind=kind,
                blocks=blocks,
                mask=mask,
                name=name,
                deps=deps,
                tensors=tensors.split(),
                scalars=list(map(int, values.split())),
            )
        )
    gates = [task["t"] for task in tasks if task["name"] == "step_gate"]
    if len(gates) != STEPS or gates[-1] != len(tasks) - 1:
        raise ValueError("incomplete TP8 recurrence")
    return tasks


def _orchestrate(output, compiler, names, code, fused):
    source = output / ("chain.cpp" if fused else "recurrence.cpp")
    source.write_text(code)
    binary = compiler.compile_orchestration("host_build_graph", str(source))
    path = source.with_suffix(".so")
    path.write_bytes(binary)
    return binary, _inspect(output, names, path, fused=fused)


def _export(path, program):
    path.write_bytes(ctypes.string_at(program.buffer_ptr(), program.buffer_size()))


def _directions(fields):
    return [getattr(ArgDirection, k) for k in fields]


def _core(kernel):
    data = kernel["binary"]
    _device_image.validate_device_entry(data)
    return (
        kernel["func_id"],
        CoreCallable.build(
            signature=_directions(kernel["signature"]), binary=_device_image.extract_device_text(data)
        ),
    )


def _pack(signature, function, binary, children):
    """Keep the layer-chain AIV at the same position in both images."""

    def pack(code):
        return ChipCallable.build(signature=signature, func_name=function, binary=code, children=children)

    # The measured layout puts the last child at byte 16 modulo 128
    # relative to the start of the orchestration ELF. Earlier kernels
    # vary in size across sampling policies. Only pad the ELF tail.
    binary += bytes(-len(binary) % 16)
    program = pack(binary)
    shift = (16 - program.child_offset(program.child_count - 1)) % 128
    return pack(binary + bytes(shift)) if shift else program


def link(output, specs, *, placement=None):
    path = output / "step"
    signal, contexts = rank_layout(path, specs)
    record = read_prebuilt(path, "a5", BuildKind.DISTRIBUTED)["decode_fwd_rank"]
    if record["runtime_name"] != "host_build_graph" or record.get("ccu_modules"):
        raise ValueError("expected an A5 HBG rank graph")
    orch = record["orchestration"]
    src = path / "next_levels/decode_fwd_rank/orchestration/decode_fwd_rank.cpp"
    kernels = record["kernels"]
    fid = max(k["func_id"] for k in kernels) + 1
    if fid + 3 >= 256:
        raise ValueError("no free CCEC function IDs")
    additions = [
        ("step_gate", "publish_step.cpp", "aiv", ["INOUT", "INOUT", "IN", "IN"]),
        (
            "compare_replicas",
            "compare_replicas.cpp",
            "aiv",
            ["IN"] * len(fusion.REPLICA_FIELDS) + ["IN", "OUT", "INOUT", "INOUT", "OUT", "OUT"],
        ),
        ("reuse_stack_aic", "layer_chain.cpp", "aic", ["INOUT"] * 6),
        ("reuse_stack_aiv", "layer_chain.cpp", "aiv", ["INOUT"] * 6),
    ]
    compiler = KernelCompiler("a5")
    layer_compiler = LayerCompiler("a5")
    names = {item["func_id"]: item["name"] for item in kernels}
    names.update({fid + i: meta[0] for i, meta in enumerate(additions)})
    # The first scalar is the rank, followed by the communication domains.
    mail_index = contexts + 1
    recurrent = fusion.repeat_step(src.read_text(), signal, fid, mail_index)
    _, before = _orchestrate(output, compiler, names, recurrent, False)
    layout = fusion.contract(before)
    code = fusion.fuse(recurrent, fid + 2, mail_index, layout)
    binary, after = _orchestrate(output, compiler, names, code, True)
    fusion.check_dependencies(before, after, layout)
    _costs(output, after)
    (output / "kernel_names.json").write_text(json.dumps(names, indent=2))
    include = Path(pto_isa_include_dir())
    for i, (name, file, kind, signature) in enumerate(additions):
        unit = layer_compiler if file == "layer_chain.cpp" else compiler
        data = unit.compile_incore(
            str(KERNELS / file),
            kind,
            pto_isa_root=str(include.parent),
            runtime_name="host_build_graph",
            extra_include_dirs=[str(include), str(KERNELS)],
        )
        kernels.append(dict(func_id=fid + i, name=name, signature=signature, binary=data))
    program = _pack(
        _directions(orch["signature"]), orch["function_name"], binary, [_core(k) for k in kernels]
    )
    _export(output / "decode.bin", program)
    (weights,) = load_prebuilt(placement or output / "weights", "a5", BuildKind.DISTRIBUTED).values()
    _export(output / "weights.bin", weights[0])
    print(f"TP8 HBG has {len(after) // STEPS} tasks and {len(fusion.CHAINS)} layer chains per decode step")


# Scheduling hints in nanoseconds per participating lane. The static
# calendar also checks the block mask and block count for every launch.
# Chain estimates account for the missing prologue of an indexing layer.
LANE_NS = {
    "accept_rows/64": 5177,
    "accept_state/1": 5474,
    "c1a_compress_python/8": 7594,
    "clear_hc_padding/32": 890,
    "clear_hc_padding/36": 1406,
    "compare_replicas/64": 41686,
    "decode_fwd_rank_incore/16": 5697,
    "decode_prepare/16": 6882,
    "decode_publish/16": 8792,
    "deepseek_select/16": 8945,
    "deepseek_select/64": 8945,
    "deepseek_select_pool/16": 9458,
    "draft_head/96": 125000,
    "dspark_commit_drafts/1": 1301,
    "dspark_metadata/48": 3619,
    "dspark_proj/32": 29822,
    "dspark_rejection_proposals/8": 1637,
    "dspark_store_proposal_probs/64": 6000,
    "dspark_verify_rows/8": 500000,
    "engram_allgather/8": 3646,
    "engram_gate/64": 5314,
    "engram_proj/25": 19490,
    "engram_publish/7": 5805,
    "engram_quant/64": 3329,
    "hc_collapse_norm/4": 5534,
    "hc_collapse_norm/7": 2387,
    "hc_collapse_norm/8": 3240,
    "hc_four/4": 5672,
    "idx_k_norm_rope_publish/4": 3070,
    "idx_plan_pool/32": 2109,
    "idx_plan_reindex/1": 1381,
    "idx_score_topk/96": 17402,
    "index_seed/96": 5400,
    "latent_kv/84": 4726,
    "lm_exchange/64": 24000,
    "lm_head_project/32": 56000,
    "lm_head_select/16": 1632,
    "lookup_collect/32": 3645,
    "lookup_rows/32": 4146,
    "lookup_send/8": 3428,
    "markov_normalize_all/7": 35000,
    "markov_panel_max/24": 5500,
    "markov_proposal_confidence/1": 4600,
    "markov_proposal_embedding/16": 2500,
    "markov_proposal_prepare/1": 350000,
    "markov_proposal_publish/1": 1400,
    "markov_proposal_sample/1": 70000,
    "markov_proposal_sharded_masses/64": 7500,
    "markov_score/96": 32000,
    "mhc_sinkhorn/3": 2422,
    "norm_rope_publish/8": 3250,
    "plane_rms/16": 4000,
    "pool_eight/8": 3500,
    "prepare_compressed_lens/1": 963,
    "proj_cmp/32": 6112,
    "proj_idx_k/4": 2401,
    "proj_idx_w/4": 2738,
    "proj_kv/48": 4493,
    "query_rotate/96": 2968,
    "reduce_idx_w/1": 1400,
    "reuse_stack_short_1/96": 60000,
    "reuse_stack_short_3/96": 260000,
    "reuse_stack_short_4/96": 360000,
    "reuse_stack_short_6/96": 560000,
    "rms_norm/1": 8480,
    "sample_positions/1": 2000,
    "score/96": 10970,
    "score_candidates/96": 19089,
    "score_prepare/1": 5705,
    "spark_out/96": 15500,
    "spark_window/7": 1400,
    "step_gate/1": 4628,
    "swa_out/96": 13500,
    "table_row/64": 3200,
    "target_head/96": 60500,
    "up_input/64": 2243,
    "up_query/20": 1849,
    "v41_rope_rows/32": 1870,
}


def _costs(output, tasks):
    rows = []
    for task in tasks:
        if not task["mask"]:
            continue
        name = fusion.canonical(task["name"].split("+")[0])
        lanes = task["blocks"] * task["mask"].bit_count()
        if name == "reuse_stack":
            _, layers, start = task["scalars"]
            kind = "short" if start in fusion.TAILS else "full"
            name = f"reuse_stack_{kind}_{layers}"
        ns = LANE_NS[f"{name}/{lanes}"]
        rows.append(f"{task['blocks']} {task['mask']} {ns}")
    (output / "durations.txt").write_text(f"{len(rows)} 1\n" + "\n".join(rows) + "\n")
