# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Finish only the requested prefix before sharing its KV and sliding window."""


def prefill_cached_prefix(engine, sequence, target):
    if sequence.chunk_checkpoints or not 0 < target < sequence.get_len():
        raise ValueError("Expected a fresh request with an uncached suffix")
    sequence.chunk_checkpoints = [target]
    # ZOS processes completion of the previous step during the next forward.
    # Use the same start offset as the scheduler, otherwise one extra step
    # writes the suffix into the rolling SWA buffer before the fork.
    while sequence.num_cached_tokens + sequence.total_inflight_tokens < target:
        engine.step()
    committed = sequence.num_cached_tokens
    inflight = sequence.total_inflight_tokens
    if committed + inflight != target:
        raise RuntimeError(f"Crossed prefix boundary: {committed=} {inflight=} {target=}")
    if inflight:
        engine.flush_inflight_reqs()
    if sequence.num_cached_tokens != target or sequence.total_inflight_tokens:
        raise RuntimeError("Prefix did not finish cleanly before the fork")
    print(f"[INPUT] Prefix verified: {committed=} {inflight=} {target=}", flush=True)
