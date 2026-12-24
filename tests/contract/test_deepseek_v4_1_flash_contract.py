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
    monkeypatch.setattr(sys, "argv", [str(CONFIG)])

    def read(k, batch):
        if k is None:
            monkeypatch.delenv("PYPTO_V41_DSPARK_K", raising=False)
        else:
            monkeypatch.setenv("PYPTO_V41_DSPARK_K", k)
        monkeypatch.setenv("PYPTO_V41_DECODE_BATCH", str(batch))
        return runpy.run_path(str(CONFIG))

    return read


@pytest.mark.parametrize("k", [None, "", "3", "5"])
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


@pytest.mark.parametrize("k", [" ", "0", "4", "5.0", "05"])
def test_invalid_width(read_config, k):
    with pytest.raises(ValueError, match="PYPTO_V41_DSPARK_K"):
        read_config(k, 16)
