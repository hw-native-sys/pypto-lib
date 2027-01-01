# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Kimi K3.1 Pro DSA dimensions shared by Prefill and Verify."""

WIDTH = 7168
HEADS = 96
TP = 16
LOCAL = HEADS // TP
DIM = 128
AUX = 64
Q_RANK = 1536
KV_RANK = 512
INDEX = 32
TOP_K = 2048
PAGE = 128
CACHE_BYTES = KV_RANK + AUX * 2 + KV_RANK // 128 * 4
STEPS = 8
MAX_PROMPT = 102400
MAX_REQUESTS = 32
