# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bind the resident MK2 stage arguments once for the whole-cycle grid."""

"""Default expert placement policies for the resident EP8 router."""

from .resident_native_moe import pack_replica_map


def rep2(rank):
    """Place two copies of each Target expert across eight ranks."""
    primary = [expert // 48 for expert in range(384)]
    secondary = [(owner + 1 + expert % 7) % 8 for expert, owner in enumerate(primary)]
    secondary[330:336] = [7] * 6
    local_order = tuple(
        expert for owners in (primary, secondary) for expert, owner in enumerate(owners) if owner == rank
    )
    return pack_replica_map(primary, secondary, local_order)


POLICIES = {"rep2": rep2}


def resolve_policy(name=None):
    """Resolve a named policy for the EP8 two-replica configuration."""
    name = "rep2" if name is None else name
    try:
        return POLICIES[name]
    except KeyError as exc:
        raise ValueError(f"Unknown resident replica policy {name!r}") from exc
