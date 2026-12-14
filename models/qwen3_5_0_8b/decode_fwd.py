# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Qwen3.5-0.8B single-token decode HOST entry."""

from models.qwen3_5_0_8b.config import QWEN3_5_0_8B as CONFIG
from models.qwen3_5_common import decode_fwd as shared_decode


def build_l3_kernel(batch: int, *, max_pages: int, kv_rows: int, state_count: int, active_rows: int | None = None):
    """Build decode with padded tensors and a fixed count of live GDN rows."""
    return shared_decode.build_l3_kernel(
        batch, max_pages=max_pages, kv_rows=kv_rows, state_count=state_count,
        active_rows=active_rows, config=CONFIG,
    )
