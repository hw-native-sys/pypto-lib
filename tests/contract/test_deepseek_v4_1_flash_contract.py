# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check the V4.1 DSpark import-time contract without a device."""

import runpy
import sys
from pathlib import Path
from types import ModuleType

import pytest


CONFIG = Path(__file__).resolve().parents[2] / "models/deepseek_v4_1_flash/config.py"


@pytest.fixture
def read_config(monkeypatch):
    language = ModuleType("pypto.language")
    language.dynamic = str
    package = ModuleType("pypto")
    package.language = language
    monkeypatch.setitem(sys.modules, "pypto", package)
    monkeypatch.setitem(sys.modules, "pypto.language", language)

    def read(k, batch, seq=None, args=()):
        monkeypatch.setattr(sys, "argv", [str(CONFIG), *args])
        if seq is None:
            monkeypatch.delenv("PYPTO_V41_DECODE_SEQ", raising=False)
        else:
            monkeypatch.setenv("PYPTO_V41_DECODE_SEQ", seq)
        if k is None:
            monkeypatch.delenv("PYPTO_V41_DSPARK_K", raising=False)
        else:
            monkeypatch.setenv("PYPTO_V41_DSPARK_K", k)
        monkeypatch.setenv("PYPTO_V41_DECODE_BATCH", str(batch))
        return runpy.run_path(str(CONFIG))

    return read


@pytest.mark.parametrize("k", [None, "", *map(str, range(1, 8))])
@pytest.mark.parametrize("batch", [1, 8, 10, 16, 64, 128, 256])
def test_dspark_extents(read_config, k, batch):
    config = read_config(k, batch)
    width = int(k or 3)
    rows = batch * (width + 1)
    assert config["DSPARK_SPEC_TOKENS"] == config["DSPARK_QUERY_WIDTH"] == width
    assert config["DECODE_SEQ"] == width + 1
    assert config["DECODE_MAX_TOKENS"] == rows
    assert config["MOE_TOKENS"] == (rows + 15) // 16 * 16
    assert config["DSPARK_DRAFT_LAYERS"] == 3


@pytest.mark.parametrize("k", [" ", "0", "8", "-1", "5.0", "05"])
def test_invalid_width(read_config, k):
    with pytest.raises(ValueError, match="PYPTO_V41_DSPARK_K"):
        read_config(k, 16)


@pytest.mark.parametrize("k", range(1, 8))
def test_decode_sequence_matches_draft_count(read_config, k):
    seq = str(k + 1)
    assert read_config(None, 16, seq)["DSPARK_QUERY_WIDTH"] == k
    assert read_config("", 16, "", ("--decode-seq", seq))["DSPARK_SPEC_TOKENS"] == k
    config = read_config(str(k), 10, seq, (f"--decode-seq={seq}",))
    assert config["DECODE_MAX_TOKENS"] == (k + 1) * 10
    assert config["DSPARK_SUPPORTED_K"] == tuple(range(1, 8))


@pytest.mark.parametrize("seq", ["1", "9", "-1", "6.0", "06", " "])
def test_invalid_decode_sequence(read_config, seq):
    with pytest.raises(ValueError, match="PYPTO_V41_DECODE_SEQ"):
        read_config(None, 16, seq)


@pytest.mark.parametrize("k, seq, args", [
    ("3", "6", ()),
    ("5", None, ("--decode-seq=4",)),
    (None, "2", ("--decode-seq", "8")),
    (None, None, ("--decode-seq", "4", "--decode-seq=8")),
    (None, None, ("--decode-seq",)),
    (None, None, ("--decode-seq=",)),
])
def test_reject_invalid_or_conflicting_profiles(read_config, k, seq, args):
    with pytest.raises(ValueError, match="Conflicting|--decode-seq"):
        read_config(k, 16, seq, args)


@pytest.fixture
def dynamic_eplb():
    torch = pytest.importorskip("torch")
    module = runpy.run_path(str(CONFIG.with_name("dynamic_eplb.py")))
    return torch, module["DynamicEPLB"]


def test_eplb_decode_banks_and_panel_migration(dynamic_eplb):
    torch, controller = dynamic_eplb
    base = torch.tensor([[[0, 1, 2], [3, 4, 0]], [[2, 1, 0], [0, 4, 3]]], dtype=torch.int32)
    state = controller(base, experts=5, max_replicas=2, window_size=2, step_interval=8)
    tables, counts = state.gate_tables()
    assert tables.shape == (10, 2) and counts.shape == (10,)
    assert tables.dtype == counts.dtype == torch.int32
    hits = torch.zeros_like(base)
    hits[0, 0, 1] = 60

    def install(update):
        assert state.generation == 0 and update.generation == 1
        assert torch.equal(state.gate_tables()[0], tables)
        assert update.changed.nonzero().tolist() == [[0, 1, 2]]
        assert update.sources[0, 1, 2].tolist() == [0, 1]
        assert torch.equal(update.physical_to_logical[1], base[1])
        panels = {}
        for i in (1, 2, 3):
            panels[f"routed_w{i}"] = (base[0] + i * 10).byte().unsqueeze(-1)
            panels[f"routed_w{i}_scale"] = (base[0] + i * 100).short()
        staged = update.repack_bank(0, panels)
        for name, original in panels.items():
            assert torch.equal(staged[name][1, 2], original[0, 1])
            assert torch.equal(staged[name][0], original[0])
            assert staged[name].data_ptr() != original.data_ptr()
        del panels["routed_w3_scale"]
        with pytest.raises(ValueError, match="three scales"):
            update.repack_bank(0, panels)
        return True

    assert not state.step(hits, generation=0, install=install)
    assert state.step(hits, generation=0, install=install)
    new_tables, new_counts = state.gate_tables()
    assert new_tables[1].tolist() == [1, 5] and new_tables[0].tolist() == [0, -1]
    assert new_counts[:5].tolist() == [1, 2, 1, 1, 1]
    assert torch.equal(new_tables[5:], tables[5:]) and torch.equal(new_counts[5:], counts[5:])
    with pytest.raises(ValueError, match="stale"):
        state.step(hits, generation=0, install=install)

    # Only the last two steps count. The new replica in slot 5 now belongs to expert 1.
    def unexpected(_):
        pytest.fail("unexpected migration")

    hits.zero_()
    hits[0, 1, 0] = 1000
    for _ in range(6):
        assert not state.step(hits, generation=1, install=unexpected)
    hits.zero_()
    hits[0, 1, 2] = 60
    assert not state.step(hits, generation=1, install=unexpected)
    assert not state.step(hits, generation=1, install=unexpected)
    assert state.generation == 1

    # A new hotspot triggers another change after a complete interval.
    hits.zero_()
    hits[0, 1, 0] = 1000
    for _ in range(7):
        assert not state.step(hits, generation=1, install=unexpected)
    assert state.step(hits, generation=1, install=lambda _: True)
    assert state.generation == 2 and state.gate_tables()[1][3].item() == 2


def test_eplb_update_requires_acknowledgement(dynamic_eplb):
    torch, controller = dynamic_eplb
    packed = torch.tensor([[[0, 1], [2, 3]]])
    state = controller(packed, experts=4, max_replicas=1, window_size=1, step_interval=1)
    hits = torch.tensor([[[9, 8], [1, 2]]])

    def reject(plan):
        with pytest.raises(ValueError, match="reentrant"):
            state.step(hits, generation=0, install=reject)
        raise RuntimeError("installation failed")

    assert not state.step(hits, generation=0, install=lambda plan: False)
    with pytest.raises(RuntimeError, match="installation failed"):
        state.step(hits, generation=0, install=reject)
    assert state.generation == 0 and state.gate_tables()[0].flatten().tolist() == [0, 1, 2, 3]
    updates = []
    assert state.step(hits, generation=0, install=lambda plan: updates.append(plan) is None)
    rank, slot = updates[0].sources[0].long().unbind(-1)
    assert torch.equal(packed[0, rank, slot], updates[0].physical_to_logical[0])
    assert hits[0, rank, slot].sum(-1).max() < hits.sum(-1).max()


def test_eplb_invalid_samples_do_not_advance_the_window(dynamic_eplb):
    torch, controller = dynamic_eplb
    packed = torch.tensor([[[0, 1], [2, 0]]])
    with pytest.raises(ValueError, match="copies"):
        controller(packed, experts=3, max_replicas=1)
    with pytest.raises(ValueError, match="same expert"):
        controller(torch.tensor([[[0, 0], [1, 2]]]), experts=3)
    with pytest.raises(ValueError, match="window"):
        controller(packed, experts=3, window_size=2, step_interval=1)
    state = controller(packed, experts=3, window_size=2, step_interval=2)
    for bad in (packed.float(), packed - 1, packed.flatten()):
        with pytest.raises(ValueError):
            state.step(bad, generation=0, install=lambda _: pytest.fail("unexpected migration"))
    hot = torch.tensor([[[0, 0], [9, 0]]])
    assert not state.step(hot, generation=0, install=lambda _: pytest.fail("unexpected migration"))
    assert state.step(hot, generation=0, install=lambda plan: True)
