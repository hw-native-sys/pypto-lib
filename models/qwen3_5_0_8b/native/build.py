# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Build the optional native A2/A3 HBG replay adapter in the current environment."""
import os
from pathlib import Path
import subprocess
import sysconfig
import tempfile

import simpler_setup
import torch


def main():
    directory = Path(__file__).resolve().parent
    assets = Path(simpler_setup.__file__).resolve().parent / "_assets"
    common = assets / "src/common"
    runtime = assets / "build/lib/a2a3/onboard/host_build_graph"
    cann = Path(os.environ["ASCEND_HOME_PATH"])
    includes = (sysconfig.get_path("include"), Path(torch.__file__).parent / "include", common,
                common / "worker", common / "task_interface", cann / "include")
    output = directory / ("_qwen_capture" + sysconfig.get_config_var("EXT_SUFFIX"))
    with tempfile.TemporaryDirectory(dir=directory) as temp:
        binary = Path(temp) / output.name
        link_paths = [f"-L{p}" for p in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep) if p]
        subprocess.run([
            os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-fPIC", "-shared", str(directory / "capture.cpp"),
            *(f"-I{p}" for p in includes), f"-L{runtime}", f"-Wl,-rpath,{runtime}", "-lhost_runtime",
            f"-L{cann / 'lib64'}", "-lascendcl", *link_paths, "-l:libstdc++.so.6", "-o", str(binary),
        ], check=True)
        binary.replace(output)
    print(output)


if __name__ == "__main__":
    main()
