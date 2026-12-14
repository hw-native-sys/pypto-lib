# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Build the Qwen3.5 decode endpoint from the shared decoder kernels."""

from models.qwen3_8_27b import decode_fwd
from models.qwen3_8_27b.config import MAX_DECODE_BATCH, Qwen38Config
from models.qwen3_8_27b.decode_projection import padded_batch


def build_l3_kernel(
    batch: int, *, max_pages: int, kv_rows: int, state_count: int,
    active_rows: int | None, config: Qwen38Config,
):
    """Validate the batch and specialize decode with the live GDN row count."""
    if type(batch) is not int or not 1 <= batch <= MAX_DECODE_BATCH:
        raise ValueError(f"Decode batch must be an integer in [1, {MAX_DECODE_BATCH}]")
    if active_rows is None:
        active_rows = batch
    if type(active_rows) is not int or not 0 <= active_rows <= padded_batch(batch):
        raise ValueError("Active GDN rows must be an integer within the padded decode batch")
    return decode_fwd.build_l3_kernel(
        batch, max_pages=max_pages, kv_rows=kv_rows, state_count=state_count,
        active_rows=active_rows, config=config,
    )
