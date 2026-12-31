# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Forward legacy compilation imports and CLI calls to the V4.1 recipe."""

import runpy
from pathlib import Path

_recipe = Path(__file__).resolve().parents[1] / "deepseek-v4-1-flash-dspark-vllm-kernel"
_impl = runpy.run_path(str(_recipe / "prepare_v41.py"))
MODEL_DIR = _impl["MODEL_DIR"]
LAYOUTS = _impl["LAYOUTS"]
specialize = _impl["specialize"]
check_layout = _impl["check_layout"]
compile_kernel = _impl["compile_kernel"]
main = _impl["main"]

if __name__ == "__main__":
    main()
