# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Build a private HBG host adapter with the active Simpler CMake objects."""

import hashlib
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import simpler_setup

HOST = Path(__file__).resolve().parent / "host"
ASSETS = Path(simpler_setup.__file__).resolve().parent / "_assets"
STACK = ASSETS / "build/lib/a5"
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
