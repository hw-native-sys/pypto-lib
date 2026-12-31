# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Interior Kimi K3.1 Pro residual blocks."""

from models.Kimi.attn_res.config import HISTORY_CAPACITY, SLOTS_PER_BLOCK

LAYERS = SLOTS_PER_BLOCK // 2
DSA_LAYERS = (4, 8, 12)  # One-based within each interior block.
KDA_COUNT = LAYERS - len(DSA_LAYERS)
INTERIOR_BLOCKS = range(2, HISTORY_CAPACITY)
