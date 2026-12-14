# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Qwen3.5-0.8B packed text prefill HOST entry."""

from models.qwen3_5_0_8b.config import QWEN3_5_0_8B as CONFIG
from models.qwen3_8_27b import prefill_text_fwd as shared_prefill


def build_l3_kernel(t: int, *, rows: int, max_pages: int, kv_layer_stride: int, state_count: int):
    """Build packed prefill with selected logits and caller-owned hybrid caches."""
    return shared_prefill.build_l3_kernel(
        t, rows=rows, max_pages=max_pages, kv_layer_stride=kv_layer_stride,
        state_count=state_count, config=CONFIG,
    )
