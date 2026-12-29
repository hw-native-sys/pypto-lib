# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""First K3.1 layer with an external residual and normalization boundary."""

from models.Kimi.kda_dense.dense import Dense
from models.Kimi.kda_dense.kda import EPS, DecodeCache, KdaAttention, PrefillResult, make_cache, seed_request
from models.Kimi.megamoe.layer import DENSE, FeedForward

__all__ = ["DENSE", "EPS", "DecodeCache", "FirstLayer", "PrefillResult", "make_cache", "seed_request"]


class FirstLayer(KdaAttention):
    """Add the TP8 Dense sublayer to the TP16 KDA interface."""

    def __init__(self, pair, directory=None):
        super().__init__(pair, directory)
        self.ffn = Dense(pair, self.directory / "first_dense.so")

    def dense(self, normalized, weights: FeedForward):
        """Return only the FFN delta for the supplied post-attention normalized tokens."""
        return self.ffn(normalized, weights)
