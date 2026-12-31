# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Shared V4.1 utils imports for direct operator entry points."""

from models.deepseek_v4_1_flash.kernel_source import materialize_kernel_source as materialize_kernel_source
from models.deepseek_v4_1_flash.utils import (
    DECODE_FIXTURE_PREFIX as DECODE_FIXTURE_PREFIX,
    compact_window_table as compact_window_table,
    packed_query_lengths as packed_query_lengths,
    paged_slots as paged_slots,
    window_metadata as window_metadata,
)
