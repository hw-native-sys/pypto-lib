# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

from models.deepseek_v4_flash_mtp import config
from models.deepseek_v4_flash_mtp.serving_contract import (
    DEEPSEEK_V4_FLASH_SERVING_CONTRACT as CONTRACT,
)


def test_deepseek_v4_flash_serving_capabilities() -> None:
    assert CONTRACT.schema_version == "1"
    assert CONTRACT.prefill_tile_tokens == 128
    assert CONTRACT.max_prefill_tokens_per_request == 8192
    assert CONTRACT.max_prefill_requests_per_partition == 1
    assert CONTRACT.requires_homogeneous_prefill_decode is True


@pytest.mark.parametrize(
    ("active_tokens", "expected"),
    [(1, 128), (128, 128), (129, 256), (8191, 8192), (8192, 8192)],
)
def test_deepseek_v4_flash_prefill_padding(
    active_tokens: int,
    expected: int,
) -> None:
    assert CONTRACT.padded_prefill_tokens(active_tokens) == expected


@pytest.mark.parametrize("active_tokens", [0, -1, 8193])
def test_deepseek_v4_flash_prefill_padding_rejects_invalid_extents(
    active_tokens: int,
) -> None:
    with pytest.raises(ValueError):
        CONTRACT.padded_prefill_tokens(active_tokens)


@pytest.mark.parametrize("active_tokens", [True, 128.5, "128"])
def test_deepseek_v4_flash_prefill_padding_rejects_non_integer_extents(
    active_tokens: object,
) -> None:
    with pytest.raises(TypeError, match="must be an int"):
        CONTRACT.padded_prefill_tokens(active_tokens)


def test_deepseek_v4_flash_contract_matches_kernel_prefill_shape() -> None:
    assert config.PREFILL_BATCH == CONTRACT.max_prefill_requests_per_partition
    assert config.PREFILL_SEQ == CONTRACT.prefill_tile_tokens


def test_deepseek_entry_callers_preserve_program_abi() -> None:
    """The PROGRAM serving ABI accepts tensors; rank-local KERNEL takes request scalars."""
    if getattr(sys.modules.get("pypto"), "__pypto_stub__", False) or importlib.util.find_spec("pypto") is None:
        pytest.skip("Requires PyPTO for model entry specialization")
    model = Path(__file__).resolve().parents[2] / "models" / "deepseek_v4_flash_mtp"
    script = """
import sys
sys.path.insert(0, sys.argv[1])
sys.argv = [sys.argv[0], '--ep', '8', '--tp', '4']
import decode_fwd
import prefill_fwd
from golden import TensorSpec
specs = prefill_fwd.build_tensor_specs(num_tokens=64, active_ranks=2)
assert all(isinstance(s, TensorSpec) for s in specs)
assert [s.name for s in specs] == prefill_fwd.l3_prefill_fwd._param_names()
for entry in (prefill_fwd.l3_prefill_fwd, decode_fwd.l3_decode_fwd):
    names = entry._param_names()
    first_cache = names.index('kv_cache')
    assert names[first_cache - 2:first_cache] == ['num_tokens_per_owner', 'logit_row_indices']
    assert names.index('attn_sink') < first_cache < names.index('pre_hc_hidden_out')
assert decode_fwd.l2_decode_fwd._param_names()[-2:] == ['num_tokens', 'my_rank']
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(model)],
        cwd=model.parents[1], capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_deepseek_host_plan_prefill_contract() -> None:
    if getattr(sys.modules.get("pypto"), "__pypto_stub__", False) or importlib.util.find_spec("pypto") is None:
        pytest.skip("Requires PyPTO for model entry specialization")
    model = Path(__file__).resolve().parents[2] / "models" / "deepseek_v4_flash_mtp"
    script = """
import sys

import pytest

sys.path.insert(0, sys.argv[1])
sys.argv = [sys.argv[0], '--ep', '8', '--cp', '8', '--tp', '4', '--num-tokens', '127']
from pypto import passes
with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):
    import prefill_fwd
assert prefill_fwd.l2_prefill_kernel.specialize() is not None
specs = prefill_fwd.build_tensor_specs(num_tokens=127)
assert [s.name for s in specs] == prefill_fwd.l3_prefill_fwd._param_names()
counts = next(s for s in specs if s.name == 'num_tokens_per_owner').create_tensor()
assert counts.tolist() == [127, 0, 0, 0, 0, 0, 0, 0]
with pytest.raises(ValueError, match='fresh'):
    prefill_fwd.build_tensor_specs(num_tokens=127, start_pos=128)
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(model)],
        cwd=model.parents[1], capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_deepseek_moe_weight_layouts() -> None:
    if getattr(sys.modules.get("pypto"), "__pypto_stub__", False) or importlib.util.find_spec("pypto") is None:
        pytest.skip("Requires PyPTO for model entry specialization")
    model = Path(__file__).resolve().parents[2] / "models" / "deepseek_v4_flash_mtp"
    script = """
import sys

sys.path.insert(0, sys.argv[1])
sys.argv = [sys.argv[0], '--ep', '8', '--experts-per-rank', '32']
import decode_moe
import prefill_moe

# W1 and W2 have equal element counts but require distinct copy specializations.
assert decode_moe.l2_moe.specialize() is not None
assert prefill_moe.prefill_moe_test.specialize() is not None
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(model)],
        cwd=model.parents[1], capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
