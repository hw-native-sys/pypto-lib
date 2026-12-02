# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Scratch and launch geometry for the TP8 persistent Markov MIX task."""

BLOCKS = 24
STEPS = 5
EMBEDDING_WIDTH = 256
CHUNKS_PER_SHARD = 64
PAIR_WORDS = 16
FIFO_WORDS_PER_BLOCK = 8192

EMBEDDINGS_SHAPE = (STEPS, EMBEDDING_WIDTH)
WINNERS_SHAPE = (CHUNKS_PER_SHARD, PAIR_WORDS)
FIFO_SHAPE = (BLOCKS * FIFO_WORDS_PER_BLOCK,)

