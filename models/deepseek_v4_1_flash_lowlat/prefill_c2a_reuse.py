# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: devices=2
# ci: no-sim
"""C2A reuse prefill with resident compressed keys and indices."""

import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "models.deepseek_v4_1_flash_lowlat"

from functools import partial

from .prefill_c1a_reuse import (
    l2_prefill_c1a_reuse as l2_prefill_c2a_reuse,
)
from .prefill_c1a_reuse import (
    l3_prefill_c1a_reuse as l3_prefill_c2a_reuse,
)
from .prefill_c1a_reuse import (
    prefill_c1a_reuse as prefill_c2a_reuse,
)
from .prefill_c1a_reuse import (
    prefill_reuse_ring_heap,
)
from .prefill_c2a_full import build_c2a_specs, golden_c2a_prefill
from .prefill_swa import run_attention

__all__ = [
    "prefill_c2a_reuse",
    "l2_prefill_c2a_reuse",
    "l3_prefill_c2a_reuse",
    "build_c2a_specs",
    "golden_c2a_prefill",
]


if __name__ == "__main__":
    run_attention(
        l3_prefill_c2a_reuse,
        build_c2a_specs,
        partial(golden_c2a_prefill, mode="reuse"),
        prefill_reuse_ring_heap,
        mode="reuse",
    )
