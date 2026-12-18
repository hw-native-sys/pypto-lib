# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Lightweight Qwen3.8 kernel shape and scheduling capabilities for serving."""

from dataclasses import dataclass

try:    # imported as `models.qwen3_8_27b.serving_contract`, by the contract test
    from .config import (DECODE_BATCH_TILE, KV_PAGE_SIZE, MAX_DECODE_BATCH,
                         MAX_PREFILL_TOKENS, PREFILL_REQUEST_ALIGN, PREFILL_TILE_TOKENS)
except ImportError:     # imported with the model directory on `sys.path`, by the kernels
    from config import (DECODE_BATCH_TILE, KV_PAGE_SIZE, MAX_DECODE_BATCH,
                        MAX_PREFILL_TOKENS, PREFILL_REQUEST_ALIGN, PREFILL_TILE_TOKENS)


@dataclass(frozen=True)
class Qwen38ServingContract:
    """Limits for exact-token prefill, padded decode and hybrid cache ownership."""

    schema_version: str
    prefill_tile_tokens: int
    prefill_request_alignment: int
    max_prefill_tokens_per_request: int
    decode_batch_tile: int
    max_decode_batch_size: int
    kv_page_tokens: int
    requires_homogeneous_prefill_decode: bool
    preserve_prefill_chunks: bool

    def validate_prefill_tokens(self, num_tokens: int) -> None:
        """Require a full fused extent; recurrent state must not consume padding."""
        if isinstance(num_tokens, bool) or not isinstance(num_tokens, int):
            raise TypeError("prefill tokens must be an int")
        if not self.prefill_tile_tokens <= num_tokens <= self.max_prefill_tokens_per_request:
            raise ValueError(
                f"Qwen3.8 prefill requires {self.prefill_tile_tokens} to "
                f"{self.max_prefill_tokens_per_request} tokens"
            )
        if num_tokens % self.prefill_tile_tokens:
            raise ValueError(f"Qwen3.8 prefill requires a multiple of {self.prefill_tile_tokens} tokens")


# `config` owns the capacities; this carries them to serving under the ABI's own names.
QWEN3_8_27B_SERVING_CONTRACT = Qwen38ServingContract(
    schema_version="1",
    prefill_tile_tokens=PREFILL_TILE_TOKENS,
    prefill_request_alignment=PREFILL_REQUEST_ALIGN,
    max_prefill_tokens_per_request=MAX_PREFILL_TOKENS,
    decode_batch_tile=DECODE_BATCH_TILE,
    max_decode_batch_size=MAX_DECODE_BATCH,
    kv_page_tokens=KV_PAGE_SIZE,
    requires_homogeneous_prefill_decode=True,
    preserve_prefill_chunks=True,
)
