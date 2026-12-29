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
    monkeypatch.delenv("PYPTO_V41_BENCHMARK_ACCEPTANCE_LENGTH", raising=False)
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


def test_benchmark_acceptance_is_opt_in(read_config, monkeypatch):
    assert not read_config("5", 8)["DSPARK_SYNTHETIC_K5"]
    monkeypatch.setenv("PYPTO_V41_BENCHMARK_ACCEPTANCE_LENGTH", "3.51")
    assert read_config("5", 8)["DSPARK_SYNTHETIC_K5"]
    with pytest.raises(ValueError, match="K=5"):
        read_config("3", 8)
    monkeypatch.setenv("PYPTO_V41_BENCHMARK_ACCEPTANCE_LENGTH", "3.5")
    with pytest.raises(ValueError, match="3.51"):
        read_config("5", 8)
