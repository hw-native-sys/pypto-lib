# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Use existing model process groups for KDA without two-rank traffic emulation."""

import torch
import torch.distributed as dist


class AttentionGroups:
    """Borrow the caller's TP, output reduction and optional CP process groups."""

    def __init__(self, attn_tp_group, attn_reduce_scatter_group, cp_group=None):
        if attn_tp_group is None or attn_reduce_scatter_group is None:
            raise ValueError("Both attention groups are required")
        members = dist.get_process_group_ranks(attn_tp_group)
        if members != dist.get_process_group_ranks(attn_reduce_scatter_group):
            raise ValueError("Input and output TP ranks must match in order")
        if dist.get_rank() not in members:
            raise ValueError("The current rank must participate in attention TP")
        self.device = torch.device("npu", torch.npu.current_device())
        self.gather_group = attn_tp_group
        self.scatter_group = attn_reduce_scatter_group
        self.size = len(members)
        self.cp_group = cp_group
        self.cp_rank = None
        if cp_group is not None:
            if dist.get_world_size(cp_group) != 2 or dist.get_rank(cp_group) not in (0, 1):
                raise ValueError("KDA Prefill needs a two-member context group")
            self.cp_rank = dist.get_rank(cp_group)

    def gather(self, x, group):
        if group != self.size:
            raise ValueError(f"Expected physical TP{group}, got TP{self.size}")
        output = x.new_empty((x.shape[0] * group, *x.shape[1:]))
        dist.all_gather_into_tensor(output, x.contiguous(), group=self.gather_group)
        return output

    def scatter(self, x, group):
        if group != self.size or x.shape[0] % self.size:
            raise ValueError(f"Expected equal row shards on physical TP{group}")
        output = x.new_empty((x.shape[0] // group, *x.shape[1:]))
        dist.reduce_scatter_tensor(output, x.contiguous(), op=dist.ReduceOp.SUM, group=self.scatter_group)
        return output

    def exchange(self, x):
        if self.cp_group is None:
            raise ValueError("Supply a CP2 group for KDA Prefill")
        output = x.new_empty((2 * x.shape[0], *x.shape[1:]))
        dist.all_gather_into_tensor(output, x.contiguous(), group=self.cp_group)
        return output.view(2, *x.shape)[1 - self.cp_rank]
