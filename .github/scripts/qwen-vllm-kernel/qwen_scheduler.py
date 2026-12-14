# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Keep private Qwen KV allocations independent of request completion order."""

from operator import attrgetter

from vllm.v1.core.kv_cache_utils import FreeKVCacheBlockQueue
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler


class _PrivatePageQueue(FreeKVCacheBlockQueue):
    # Coalesce reverse-order releases until the next allocation. Only free
    # pages participate; running requests keep their block tables unchanged.
    _released = False

    def append_n(self, blocks):
        super().append_n(blocks)
        if blocks:
            self._released = True

    def popleft_n(self, n):
        if n and self._released:
            free = self.get_all_free_blocks()
            free.sort(key=attrgetter("block_id"))
            super().__init__(free)
            self._released = False
        return super().popleft_n(n)


def use_private_pages(pool):
    # Cached blocks have an eviction priority that must take precedence.
    if not pool.enable_caching:
        pool.free_block_queue = _PrivatePageQueue(pool.free_block_queue.get_all_free_blocks())


class QwenScheduler(Scheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        use_private_pages(self.kv_cache_manager.block_pool)


class QwenAsyncScheduler(AsyncScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        use_private_pages(self.kv_cache_manager.block_pool)
