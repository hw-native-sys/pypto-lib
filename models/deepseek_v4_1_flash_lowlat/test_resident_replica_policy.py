# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bind the resident MK2 stage arguments once for the whole-cycle grid."""

"""Serving placement overrides for the resident router."""

import sys
from types import SimpleNamespace

import pytest
import torch

from . import resident_native_moe as moe
from .resident_native_runtime import DTYPE
from .resident_native_segments import NativeSegments
from .resident_native_target import NativeTarget
from .resident_replica_policy import rep2


@pytest.fixture
def target(monkeypatch):
    def initialize(instance, rank, *_):
        instance.rank = rank

    monkeypatch.setattr(NativeSegments, "__init__", initialize)
    view = SimpleNamespace(shape=(2, 16, 32), dtype=DTYPE["FLOAT32"][0], itemsize=DTYPE["FLOAT32"][1])

    def new(rank=0, *, world=8, **options):
        handle = SimpleNamespace(rank=rank, world=world, views={"rope_cos": view, "rope_sin": view})
        return NativeTarget(handle, None, {}, routed_pack="checkpoint", **options)

    return new


def test_default_ep8_and_rep2_layout(target):
    assert target().replica_factor == 1
    assert target().target_replica_map is None
    owners_by_rank = []
    for rank in range(8):
        model = target(rank, replica_factor=2)
        expected_primaries = list(range(rank * 48, (rank + 1) * 48))
        assert list(model.target_experts[:48]) == expected_primaries
        assert len(model.target_experts) == 96
        assert torch.equal(model.target_replica_map, rep2(rank))
        owners_by_rank.append(model.target_replica_map & 63)
    assert all(torch.equal(owners_by_rank[0], row) for row in owners_by_rank)
    named = target(7, replica_policy="rep2")
    assert torch.equal(named.target_replica_map, rep2(7))


def test_serving_map_controls_the_packed_weight_order(target, monkeypatch):
    rank = 3
    primary = [expert // 48 for expert in range(384)]
    secondary = [(owner + 3) % 8 for owner in primary]
    order = tuple(expert for expert in reversed(range(384)) if rank in (primary[expert], secondary[expert]))
    mapping = moe.pack_replica_map(primary, secondary, order)
    expected = mapping.clone()
    # The explicit serving map bypasses the default policy module.
    monkeypatch.setitem(sys.modules, rep2.__module__, None)
    model = target(rank, replica_map=mapping)
    mapping.zero_()
    assert model.replica_factor == 2
    assert torch.equal(model.target_replica_map, expected)
    assert model.target_experts == order

    monkeypatch.setattr(NativeSegments, "_upload_weights", lambda self, layer, dense: dense)
    monkeypatch.setattr(moe, "upload_replicated_routed",
                        lambda rank, pack, carrier, layer, experts: {"weight_order": experts})
    assert model._upload_weights(0, {"dense": 4, "w1": 3}) == {"dense": 4, "weight_order": order}


def test_callable_policy_receives_rank(target):
    calls = []

    def serving_policy(rank):
        calls.append(rank)
        return rep2(rank)

    model = target(6, replica_policy=serving_policy)
    assert calls == [6]
    assert torch.equal(model.target_replica_map, rep2(6))


@pytest.mark.parametrize("malformed", ["dtype", "shape", "duplicate slot", "foreign slot", "same owner", "negative"])
def test_invalid_serving_map_is_rejected(target, malformed):
    mapping = rep2(0)
    if malformed == "dtype":
        mapping = mapping.to(torch.int64)
    elif malformed == "shape":
        mapping = mapping.reshape(1, 384)
    elif malformed == "duplicate slot":
        mapping[1] = mapping[0]
    elif malformed == "foreign slot":
        rank_one = next(i for i, value in enumerate(mapping.tolist()) if value >> 6 == 0)
        mapping[rank_one] |= 1 << 6
    elif malformed == "same owner":
        mapping[0] &= ~56
    else:
        mapping[0] = -1
    with pytest.raises(ValueError):
        target(replica_map=mapping)


@pytest.mark.parametrize("options, message", [
    ({"replica_factor": 1}, "requires replica_factor=2"),
    ({"world": 4}, "whole EP8 cycle"),
    ({"whole": False}, "whole EP8 cycle"),
    ({"replica_policy": "rep2"}, "either replica_policy or replica_map"),
])
def test_incompatible_override_is_rejected(target, options, message):
    with pytest.raises(ValueError, match=message):
        target(replica_map=rep2(0), **options)


def test_unknown_policy_is_rejected(target):
    with pytest.raises(ValueError, match="Unknown resident replica policy"):
        target(replica_policy="unknown")
