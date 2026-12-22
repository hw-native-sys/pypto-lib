# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Link the contracted PyPTO program against the installed A5 HBG runtime."""

import ctypes
import json
import os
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


def compile_host(output):
    """Use the same installed A5 ABI for CPU graph inspection and device execution."""
    sdk = Path(os.environ["ASCEND_HOME_PATH"])
    common = ASSETS / "src/common"
    inputs = [
        common,
        common / "task_interface",
        common / "host_build_graph",
        common / "log/include",
        common / "platform/include",
        ASSETS / "src/a5/platform/include",
        sdk / "include",
    ]
    (output / RUNTIME).symlink_to(STACK / "onboard/host_build_graph" / RUNTIME)
    libraries = [output, Path(os.getenv("CONDA_PREFIX", sys.prefix)) / "lib", sdk / "lib64"]
    for source, name, flags in (
        ("inspect.cpp", "libinspect.so", ["-fPIC", "-shared", "-Wl,-z,defs"]),
        ("resident.cpp", "resident", ["-lascendcl", "-lcrypto"]),
    ):
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O2",
                "-Wall",
                "-Wextra",
                "-pthread",
                *["-I" + str(path) for path in inputs],
                HOST / source,
                *["-L" + str(path) for path in libraries],
                "-Wl,-rpath,$ORIGIN:" + str(libraries[1]),
                "-lhost_runtime",
                "-ldl",
                *flags,
                "-o",
                output / name,
            ],
            check=True,
        )


class LayerCompiler(KernelCompiler):
    """Keep the layer entry at byte zero even with an outlined inner loop."""

    def __init__(self, platform, entry=None):
        super().__init__(platform)
        self.defines = [f"-D{entry}_ENTRY"] if entry else []

    def _run(self, cmd, output, label, *, env=None):
        if label == "Incore":
            cmd = [cmd[0], "-ffunction-sections", *self.defines, *cmd[1:]]
        if label == "Incore-link":
            order = output.with_name("entry.order")
            order.write_text("kernel_entry\n")
            cmd = [cmd[0], "--symbol-ordering-file=" + str(order), *cmd[1:]]
        return super()._run(cmd, output, label, env=env)


def _inspect(output, names, image, *, fused):
    # The host builder sees tagged virtual addresses. All aliases and views
    # are preserved, and the CPU never reads a tensor payload.
    lib = ctypes.CDLL(str(output / "libinspect.so"))
    lib.inspect_hbg.argtypes = [ctypes.c_char_p] * 3 + [ctypes.c_int]
    dest = image.with_suffix(".tasks")
    files = (image, output / "rank0.layout", dest)
    rc = lib.inspect_hbg(*(os.fsencode(p) for p in files), 3 if fused else 1)
    if rc:
        raise RuntimeError(f"could not bind the CPU graph ({rc})")
    tasks = []
    buffers = {}
    allocation = 0
    for row in dest.read_text().splitlines():
        meta, fanin, tensors, values = row.split("|")
        index, kind, blocks, *ids = map(int, meta.split())
        deps = list(map(int, fanin.split()))
        mask = sum(1 << i for i, k in enumerate(ids) if k != -1)
        name = "+".join(names[k] for k in sorted(set(ids)) if k != -1) or "-"
        if index != len(tasks) or any(d < 0 or d >= index for d in deps):
            raise ValueError(f"invalid predecessor of task {index}")
        # Normalise by allocation and output ordinal. The scratch added
        # to the first allocation can otherwise renumber all later buffers.
        views = []
        sizes = []
        for j, token in enumerate(tensors.split()):
            address, offset, size = map(int, token.split("/"))
            if kind == 1:
                buffers[address] = (allocation, j)
            views.append((buffers.get(address, address), offset))
            sizes.append(size)
        allocation += int(kind == 1)
        tasks.append(
            dict(
                t=index,
                kind=kind,
                blocks=blocks,
                mask=mask,
                name=name,
                deps=deps,
                tensors=views,
                sizes=sizes,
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
    """Align the indexed layer-chain AIV in both decode images."""

    def pack(code):
        return ChipCallable.build(signature=signature, func_name=function, binary=code, children=children)

    # Place the main Vector body at byte 16 modulo 128. The four
    # window and draft children follow it in the packed program.
    binary += bytes(-len(binary) % 16)
    program = pack(binary)
    shift = (16 - program.child_offset(program.child_count - 5)) % 128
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
    if fid + 7 >= 256:
        raise ValueError("no free CCEC function IDs")
    additions = [
        ("step_gate", "publish_step.cpp", "aiv", ["INOUT", "INOUT", "IN", "IN"]),
        (
            "compare_replicas",
            "compare_replicas.cpp",
            "aiv",
            ["IN"] * len(fusion.REPLICA_FIELDS) + ["IN", "OUT", "INOUT", "INOUT", "INOUT", "INOUT"],
        ),
        ("reuse_stack_aic", "layer_chain.cpp", "aic", ["INOUT"] * fusion.CHAIN_ARGS),
        ("reuse_stack_aiv", "layer_chain.cpp", "aiv", ["INOUT"] * fusion.CHAIN_ARGS),
        ("reuse_stack_0_aic", "layer_chain.cpp", "aic", ["INOUT"] * fusion.CHAIN_ARGS),
        ("reuse_stack_0_aiv", "layer_chain.cpp", "aiv", ["INOUT"] * fusion.CHAIN_ARGS),
        ("reuse_stack_40_aic", "layer_chain.cpp", "aic", ["INOUT"] * fusion.CHAIN_ARGS),
        ("reuse_stack_40_aiv", "layer_chain.cpp", "aiv", ["INOUT"] * fusion.CHAIN_ARGS),
    ]
    compiler = KernelCompiler("a5")
    layers = {
        "reuse_stack": LayerCompiler("a5"),
        "reuse_stack_0": LayerCompiler("a5", "SWA"),
        "reuse_stack_40": LayerCompiler("a5", "DRAFT"),
    }
    names = {item["func_id"]: item["name"] for item in kernels}
    names.update({fid + i: meta[0] for i, meta in enumerate(additions)})
    # The first scalar is the rank, followed by the communication domains.
    mail_index = contexts + 1
    recurrent = fusion.repeat_step(src.read_text(), signal, fid, mail_index)
    _, before = _orchestrate(output, compiler, names, recurrent, False)
    layout = fusion.contract(before)
    signatures = {k["name"]: k["signature"] for k in kernels}
    signatures.update({name: sig for name, _, _, sig in additions})
    code = fusion.fuse(recurrent, fid + 2, mail_index, layout, before, signatures)
    binary, after = _orchestrate(output, compiler, names, code, True)
    fusion.check_dependencies(before, after, layout)
    (output / "kernel_names.json").write_text(json.dumps(names, indent=2))
    include = Path(pto_isa_include_dir())
    for i, (name, file, kind, signature) in enumerate(additions):
        unit = layers[name.rsplit("_", 1)[0]] if file == "layer_chain.cpp" else compiler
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
