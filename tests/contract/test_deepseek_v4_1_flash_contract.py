# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Host placement contract for multi-step DeepSeek V4.1 Flash decode."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture(scope="module")
def configure_decode_workspace():
    # Load the host-only function without importing the device DSL in CPU contract tests.
    path = Path(__file__).resolve().parents[2] / "models/deepseek_v4_1_flash/decode_fwd_dspark.py"
    function = next(node for node in ast.parse(path.read_text()).body
                    if isinstance(node, ast.FunctionDef) and node.name == "configure_decode_workspace")
    namespace = {}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[function.name]


@pytest.mark.parametrize("steps, expected", [(1, None), (3, "stacked")])
def test_repeated_decode_retains_workspace_and_preserves_host_controls(steps, expected, configure_decode_workspace):
    layout = {
        "target_window_table": None, "target_c2a_table": None, "x_hc": None,
        "target_hidden_padded": None, "draft_head_hidden": None,
        "state_meta": "stacked", "lm_head_weight": "stacked", "slot_ids": None, "sampling_seeds": None,
        "attention_num_tokens": None, "accepted_ids": None, "accepted_counts": None,
    }
    specs = [SimpleNamespace(name=name, resident=value) for name, value in layout.items()]
    configure_decode_workspace(specs, decode_steps=steps, host_step_tensors=("target_c2a_table", "x_hc"))
    assert {spec.name: spec.resident for spec in specs} == {
        **layout, "target_window_table": expected, "target_hidden_padded": expected, "draft_head_hidden": expected,
    }


@pytest.mark.parametrize("name", ["state_meta", "lm_head_weight", "misspelled"])
def test_per_step_workspace_selection_is_limited_to_workspace_tensors(name, configure_decode_workspace):
    specs = [SimpleNamespace(name="x_hc", resident=None), SimpleNamespace(name=name, resident="stacked")]
    with pytest.raises(ValueError, match=name):
        configure_decode_workspace(specs, decode_steps=3, host_step_tensors=[name])
    assert specs[0].resident is None
    assert specs[1].resident == "stacked"
