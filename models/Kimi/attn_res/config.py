# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Kimi K3.1 Pro text backbone dimensions used by Block Attention Residuals."""

HIDDEN_SIZE = 7168
RMS_NORM_EPS = 1e-5
HISTORY_CAPACITY = 8
SLOTS_PER_BLOCK = 24
LAST_BLOCK_SLOTS = 18
TOTAL_SLOTS = (HISTORY_CAPACITY - 1) * SLOTS_PER_BLOCK + LAST_BLOCK_SLOTS
