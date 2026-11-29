# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Request-owned state and optional ECHO carry behind the public state slot."""

import torch
from pypto.runtime.device_tensor import DeviceTensor, StackedDeviceTensor
from pypto.runtime.tensor_arg import make_tensor_arg
from simpler.task_interface import DataType, TensorArgType

RANKS = 8
STATE_WORDS = 4
STATE_OFFSET = 64
CARRY_OFFSET = 128
CARRY_LAYERS = 43
CARRY_ROWS = 2 * CARRY_LAYERS
CARRY_WORDS = 16
# Preserve the v24 reserved suffix. The live route table uses the first 86 rows.
BACKING_BYTES = CARRY_OFFSET + CARRY_LAYERS * (3 * 64 + 256)
BACKING_WORDS = BACKING_BYTES // 8


def allocate(worker, stream):
    """Return the private allocation and its public INT64 [8, 4] view."""
    backing = stream.allocate(worker, (BACKING_WORDS,), torch.int64)
    if len(backing.shards) != RANKS:
        raise ValueError("LowLat carry requires eight rank-local allocations")
    shards = []
    for root in backing.shards:
        if root.buffer is None or root.buffer.nbytes != BACKING_BYTES or root.byte_offset != 0:
            raise ValueError("LowLat carry requires an owning 19392-byte device buffer per rank")
        shard = DeviceTensor(root.data_ptr + STATE_OFFSET, (STATE_WORDS,), torch.int64,
                             buffer=root.buffer, byte_offset=STATE_OFFSET)
        shards.append(shard)
    return backing, StackedDeviceTensor(tuple(shards), (RANKS, STATE_WORDS), backing.worker_ids)


def clear(worker, stream, backing):
    """Clear private storage after the previous request drains and before reseeding."""
    if backing is not None:
        stream.replicate(worker, backing, torch.zeros(BACKING_WORDS, dtype=torch.int64))


def add_carry_arg(args, worker, rank_state, owner_counts):
    """Append the private argument after public tensors and before scalars."""
    backing = getattr(rank_state, "buffer", None)
    if backing is not None and rank_state.byte_offset == STATE_OFFSET and backing.nbytes == BACKING_BYTES:
        carry = backing.tensor(shapes=(CARRY_ROWS, CARRY_WORDS), dtype=DataType.INT32, byte_offset=CARRY_OFFSET)
        args.add_tensor(carry, TensorArgType.INOUT)
    else:
        # A rank-one owner-count sentinel cannot alias the writable state slot.
        args.add_tensor(make_tensor_arg(worker, owner_counts), TensorArgType.INPUT)
