# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Keep the original #2208 compilation command working after the V4.1 move."""

import runpy
from pathlib import Path

if __name__ == "__main__":
    recipe = Path(__file__).resolve().parents[1] / "deepseek-v4-1-flash-dspark-vllm-kernel"
    runpy.run_path(str(recipe / "prepare_v41.py"), run_name="__main__")
