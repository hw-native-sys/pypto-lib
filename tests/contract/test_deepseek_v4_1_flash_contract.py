# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check the V4.1 DSpark import-time contract without a device."""

import ast
import importlib
import runpy
import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "models/deepseek_v4_1_flash/config.py"
LOWLAT_CONFIG = ROOT / "models/deepseek_v4_1_flash_lowlat/config.py"
LOWLAT_METADATA = ROOT / "models/deepseek_v4_1_flash_lowlat/decode_metadata.py"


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


@pytest.fixture
def read_lowlat_config(monkeypatch):
    language = ModuleType("pypto.language")
    language.dynamic = str
    language.system = SimpleNamespace()
    package = ModuleType("pypto")
    package.language = language
    monkeypatch.setitem(sys.modules, "pypto", package)
    monkeypatch.setitem(sys.modules, "pypto.language", language)

    def read(*args):
        monkeypatch.setattr(sys, "argv", [str(LOWLAT_CONFIG), *args])
        return runpy.run_path(str(LOWLAT_CONFIG))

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


def test_lowlat_serving_contract_capabilities() -> None:
    from models.deepseek_v4_1_flash_lowlat.serving_contract import (
        CHECKPOINT_POOLS,
        DEEPSEEK_V4_1_FLASH_LOWLAT_SERVING_CONTRACT as CONTRACT,
        PROPOSAL_DENSE,
        PROPOSAL_POINT_MASS,
        make_serving_contract,
    )

    assert CONTRACT.schema_version == "1"
    assert CONTRACT.tp_size == 8
    assert CONTRACT.decode_batch_size == 1
    assert CONTRACT.decode_seq == 6
    assert CONTRACT.supported_spec_tokens == (5, 7)
    assert CONTRACT.default_spec_tokens == 5
    assert CONTRACT.routed_layout == "native"
    assert CONTRACT.draft_layers == 3
    assert CONTRACT.vocab_size == 129280
    assert CONTRACT.window_page_rows == 128
    assert CONTRACT.window_row_bytes == 544
    assert CONTRACT.ordinary_window_row_bytes == 528
    assert CONTRACT.c2a_page_rows == 64
    assert CONTRACT.c2a_row_bytes == 320
    assert CONTRACT.ordinary_c2a_row_bytes == 288
    assert CONTRACT.c1a_page_rows == 128
    assert CONTRACT.index_page_rows == 64
    assert CONTRACT.index_row_bytes == 64
    assert CONTRACT.index_scale_bytes == 4
    assert CONTRACT.requires_explicit_prefill_bridge is True
    assert CONTRACT.state_token_width == 6
    assert CONTRACT.proposal_dense_tag == PROPOSAL_DENSE == 0
    assert CONTRACT.proposal_point_mass_tag == PROPOSAL_POINT_MASS == 0x44535001
    assert CONTRACT.checkpoint_pools == CHECKPOINT_POOLS
    assert len(CONTRACT.checkpoint_pools) == 9

    k7_nz = make_serving_contract(tp_size=8, spec_tokens=7, routed_layout="nz")
    assert k7_nz.decode_seq == 8
    assert k7_nz.state_token_width == 8
    assert k7_nz.routed_layout == "nz"
    assert k7_nz.supported_spec_tokens == (5, 7)

    tp2 = make_serving_contract(tp_size=2)
    assert tp2.supported_spec_tokens == (5,)
    assert tp2.decode_seq == 6


def test_lowlat_serving_contract_import_has_no_argv_or_pypto_side_effect(monkeypatch) -> None:
    monkeypatch.setattr(
        sys, "argv", ["pytest", "--tp", "999", "--spec-tokens", "99", "--routed-layout", "bad"],
    )
    monkeypatch.delitem(sys.modules, "models.deepseek_v4_1_flash_lowlat.serving_contract", raising=False)
    module = importlib.import_module("models.deepseek_v4_1_flash_lowlat.serving_contract")
    assert module.DEEPSEEK_V4_1_FLASH_LOWLAT_SERVING_CONTRACT.schema_version == "1"


def test_lowlat_serving_contract_matches_config_and_decode_metadata(read_config, read_lowlat_config) -> None:
    from models.deepseek_v4_1_flash_lowlat.serving_contract import (
        DEEPSEEK_V4_1_FLASH_LOWLAT_SERVING_CONTRACT as CONTRACT,
        STATE_ANCHOR,
        STATE_COMMITTED,
        STATE_DRAFT_COUNT,
        STATE_ENGRAM_HISTORY_START,
        STATE_ENGRAM_HISTORY_WIDTH,
        STATE_GENERATION,
        STATE_LIMIT,
        STATE_META_WIDTH,
        STATE_PROPOSAL_FORMAT,
        STATE_PROPOSAL_START,
        STATE_VALID,
        make_serving_contract,
    )

    ordinary = read_config(None, 1)
    lowlat_k5 = read_lowlat_config("--tp", "8", "--spec-tokens", "5")
    lowlat_k7 = read_lowlat_config("--tp", "8", "--spec-tokens", "7", "--routed-layout", "nz")

    assert CONTRACT.decode_batch_size == lowlat_k5["DECODE_BATCH"]
    assert CONTRACT.decode_seq == lowlat_k5["DECODE_SEQ"]
    assert CONTRACT.draft_layers == lowlat_k5["DSPARK_DRAFT_LAYERS"]
    assert CONTRACT.vocab_size == lowlat_k5["FLASH"].vocab_size
    assert CONTRACT.window_page_rows == lowlat_k5["BLOCK_SIZE"]
    assert CONTRACT.window_row_bytes == lowlat_k5["WINDOW_CACHE_BYTES"]
    assert CONTRACT.ordinary_window_row_bytes == ordinary["WINDOW_CACHE_BYTES"]
    assert CONTRACT.c2a_page_rows == lowlat_k5["C2A_STORAGE_ROWS"]
    assert CONTRACT.c2a_row_bytes == lowlat_k5["COMPRESSED_CACHE_BYTES"]
    assert CONTRACT.ordinary_c2a_row_bytes == ordinary["COMPRESSED_CACHE_BYTES"]
    assert CONTRACT.c1a_page_rows == lowlat_k5["C1A_STORAGE_ROWS"]
    assert CONTRACT.index_page_rows == lowlat_k5["COMPRESSED_POOL_UNIT_ROWS"]
    assert CONTRACT.index_row_bytes == lowlat_k5["FLASH"].index_head_dim // 2
    assert CONTRACT.index_scale_bytes == lowlat_k5["FLASH"].index_head_dim // lowlat_k5["INDEX_CACHE_GROUP"]
    assert CONTRACT.state_engram_history_width == lowlat_k5["FLASH"].engram_max_ngram_size - 1
    k7_contract = make_serving_contract(tp_size=8, spec_tokens=7, routed_layout="nz")
    assert k7_contract.decode_seq == lowlat_k7["DECODE_SEQ"]
    assert k7_contract.state_token_width == lowlat_k7["DECODE_SEQ"]

    tree = ast.parse(LOWLAT_METADATA.read_text(encoding="utf-8"))
    literals: dict[str, int] = {}
    exprs: dict[str, str] = {}
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ):
            name = node.targets[0].id
            exprs[name] = ast.unparse(node.value)
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, int):
                literals[name] = node.value.value

    assert literals["STATE_VALID"] == CONTRACT.state_valid_offset == STATE_VALID
    assert literals["STATE_GENERATION"] == CONTRACT.state_generation_offset == STATE_GENERATION
    assert literals["STATE_ANCHOR"] == CONTRACT.state_anchor_offset == STATE_ANCHOR
    assert literals["STATE_COMMITTED"] == CONTRACT.state_committed_offset == STATE_COMMITTED
    assert literals["STATE_DRAFT_COUNT"] == CONTRACT.state_draft_count_offset == STATE_DRAFT_COUNT
    assert literals["STATE_LIMIT"] == CONTRACT.state_limit_offset == STATE_LIMIT
    assert literals["STATE_PROPOSAL_FORMAT"] == CONTRACT.state_proposal_format_offset == STATE_PROPOSAL_FORMAT
    assert (
        literals["STATE_ENGRAM_HISTORY_START"]
        == CONTRACT.state_engram_history_start
        == STATE_ENGRAM_HISTORY_START
    )
    assert literals["PROPOSAL_POINT_MASS"] == CONTRACT.proposal_point_mass_tag
    assert literals["STATE_PROPOSAL_START"] == CONTRACT.state_proposal_start == STATE_PROPOSAL_START
    assert STATE_META_WIDTH == STATE_ENGRAM_HISTORY_START + STATE_ENGRAM_HISTORY_WIDTH
    assert exprs["STATE_TOKEN_WIDTH"] == "ROWS"
    assert exprs["REJECTION_STATE_META_WIDTH"] == "STATE_PROPOSAL_START + DSPARK_QUERY_WIDTH * VOCAB"


@pytest.mark.parametrize(("spec_tokens", "expected_width"), [(5, 16 + 5 * 129280), (7, 16 + 7 * 129280)])
def test_lowlat_serving_contract_helpers_accept_valid_inputs(spec_tokens: int, expected_width: int) -> None:
    from models.deepseek_v4_1_flash_lowlat.serving_contract import (
        DEEPSEEK_V4_1_FLASH_LOWLAT_SERVING_CONTRACT as CONTRACT,
        PROPOSAL_DENSE,
        PROPOSAL_POINT_MASS,
    )

    assert CONTRACT.validate_spec_tokens(spec_tokens) == spec_tokens
    assert CONTRACT.state_meta_width_for_spec_tokens(spec_tokens) == expected_width
    assert CONTRACT.state_token_width_for_spec_tokens(spec_tokens) == spec_tokens + 1
    assert CONTRACT.validate_proposal_format_tag(PROPOSAL_DENSE) == PROPOSAL_DENSE
    assert CONTRACT.validate_proposal_format_tag(PROPOSAL_POINT_MASS) == PROPOSAL_POINT_MASS
    CONTRACT.validate_cache_row_bytes(544, 320)
    CONTRACT.validate_cache_row_bytes(544, 320, 64, 4)


@pytest.mark.parametrize("bad_k", [0, -1, 3, 6, 8])
def test_lowlat_serving_contract_rejects_invalid_spec_tokens(bad_k: int) -> None:
    from models.deepseek_v4_1_flash_lowlat.serving_contract import (
        DEEPSEEK_V4_1_FLASH_LOWLAT_SERVING_CONTRACT as CONTRACT,
        make_serving_contract,
    )

    with pytest.raises(ValueError, match="spec_tokens"):
        CONTRACT.validate_spec_tokens(bad_k)
    with pytest.raises(ValueError, match="spec_tokens"):
        CONTRACT.state_meta_width_for_spec_tokens(bad_k)
    with pytest.raises(ValueError, match="spec_tokens"):
        make_serving_contract(tp_size=2).validate_spec_tokens(7)


@pytest.mark.parametrize("bad_value", [True, False, 5.0, "5", None])
def test_lowlat_serving_contract_rejects_non_int_inputs(bad_value: object) -> None:
    from models.deepseek_v4_1_flash_lowlat.serving_contract import (
        DEEPSEEK_V4_1_FLASH_LOWLAT_SERVING_CONTRACT as CONTRACT,
        make_serving_contract,
    )

    with pytest.raises(TypeError, match="must be an int"):
        CONTRACT.validate_spec_tokens(bad_value)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="must be an int"):
        CONTRACT.state_meta_width_for_spec_tokens(bad_value)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="must be an int"):
        CONTRACT.validate_proposal_format_tag(bad_value)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="must be an int"):
        CONTRACT.validate_cache_row_bytes(bad_value, 320)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="must be an int"):
        make_serving_contract(tp_size=bad_value)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("args", "match"),
    [
        ((528, 320), "explicit serving bridge"),
        ((544, 288), "explicit serving bridge"),
        ((512, 320), "window_row_bytes"),
        ((544, 256), "c2a_row_bytes"),
        ((544, 320, 32, 4), "index_row_bytes"),
        ((544, 320, 64, 8), "index_scale_bytes"),
    ],
)
def test_lowlat_serving_contract_rejects_wrong_cache_row_bytes(
    args: tuple[int, ...],
    match: str,
) -> None:
    from models.deepseek_v4_1_flash_lowlat.serving_contract import (
        DEEPSEEK_V4_1_FLASH_LOWLAT_SERVING_CONTRACT as CONTRACT,
    )

    with pytest.raises(ValueError, match=match):
        CONTRACT.validate_cache_row_bytes(*args)


@pytest.mark.parametrize("bad_tag", [-1, 1, 0x44535000, 0x44535002])
def test_lowlat_serving_contract_rejects_unknown_proposal_format_tag(bad_tag: int) -> None:
    from models.deepseek_v4_1_flash_lowlat.serving_contract import (
        DEEPSEEK_V4_1_FLASH_LOWLAT_SERVING_CONTRACT as CONTRACT,
    )

    with pytest.raises(ValueError, match="proposal format tag"):
        CONTRACT.validate_proposal_format_tag(bad_tag)


def test_lowlat_serving_contract_rejects_invalid_profiles_and_invariants() -> None:
    from models.deepseek_v4_1_flash_lowlat.serving_contract import (
        DEEPSEEK_V4_1_FLASH_LOWLAT_SERVING_CONTRACT as CONTRACT,
        make_serving_contract,
    )

    with pytest.raises(ValueError, match="tp_size"):
        make_serving_contract(tp_size=1)
    with pytest.raises(ValueError, match="spec_tokens"):
        make_serving_contract(tp_size=2, spec_tokens=7)
    with pytest.raises(ValueError, match="routed_layout"):
        make_serving_contract(tp_size=4, routed_layout="nz")
    with pytest.raises(ValueError, match="routed_layout"):
        make_serving_contract(tp_size=8, routed_layout="unknown")
    with pytest.raises(ValueError, match="schema_version"):
        replace(CONTRACT, schema_version="2")
    with pytest.raises(ValueError, match="state_token_width"):
        replace(CONTRACT, state_token_width=8)
    with pytest.raises(ValueError, match="checkpoint_pools"):
        replace(CONTRACT, checkpoint_pools=())
