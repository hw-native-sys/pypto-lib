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


@pytest.fixture(scope="module")
def prefill_metadata():
    import torch

    root = Path(__file__).resolve().parents[2] / "models/deepseek_v4_1_flash"
    names = {"window_metadata", "paged_slots", "make_prefill_plan", "prefill_store_tail"}
    functions = [n for n in ast.parse((root / "utils.py").read_text()).body
                 if isinstance(n, ast.FunctionDef) and n.name in names]
    scope = {"torch": torch, "M": SimpleNamespace(sliding_window=128), "BLOCK_SIZE": 128}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(root / "utils.py"), "exec"), scope)
    return SimpleNamespace(**{name: scope[name] for name in names})


def test_prefill_workspace_survives_ring_wrap_and_preserves_request_boundaries(prefill_metadata):
    import torch

    lengths, starts = [130, 0, 2], [3, 100, 1]
    wi = torch.full((132, 128), -1, dtype=torch.int32)
    row = 0
    for req, (n, start) in enumerate(zip(lengths, starts)):
        for t in range(start, start + n):
            positions = torch.arange(max(0, t - 127), t + 1)
            wi[row, :len(positions)] = req * 128 + positions % 128
            row += 1
    table = torch.tensor([[2, 0], [-1, -1], [1, -1]])
    idx, history, main, inv = prefill_metadata.make_prefill_plan(wi, lengths, starts, 4, table, 2, 67, 192)
    assert history.tolist() == [0, 1, 2, 256]
    assert idx[0, :5].tolist() == [0, 1, 2, 4, -1]
    assert idx[129].tolist() == list(range(6, 134))
    assert idx[130, :3].tolist() == [3, 134, -1]
    assert main.tolist() == [*range(128, 192), 0, 1, 64]
    assert torch.equal(inv[main.long()], torch.arange(67))
    stores = prefill_metadata.prefill_store_tail(torch.arange(132), lengths)
    assert stores[:3].tolist() == [-1, -1, 2] and stores[-2:].tolist() == [130, 131]


def test_prefill_zero_state_and_partial_history_in_one_batch(prefill_metadata):
    import torch

    # Request 0 starts at 128 with no readable history and no allocation for its old page.
    # Request 1 shares the batch but retains absolute rows 3 and 4 of its history.
    pos = torch.tensor([128, 129, 5, 6])
    req = torch.tensor([0, 0, 1, 1])
    table = torch.tensor([[-1, 0], [2, 3]], dtype=torch.int32)
    slots, wi, live = prefill_metadata.window_metadata(
        pos, req, table, rolling=True, swa_valid_starts=torch.tensor([128, 3]),
    )
    assert slots.tolist() == [0, 1, 261, 262]
    assert live.tolist() == [1, 2, 3, 4]
    idx, hist, _, _ = prefill_metadata.make_prefill_plan(wi, [2, 2], [128, 5], 132)
    assert hist.tolist() == [-1] * 130 + [259, 260]
    assert [row[row >= 0].tolist() for row in idx] == [
        [132], [132, 133], [130, 131, 134], [130, 131, 134, 135],
    ]
    # Without a zero-state cutoff the old page is required; do not hide a lost allocation.
    with pytest.raises(ValueError, match="no physical allocation"):
        prefill_metadata.window_metadata(pos, req, table, rolling=True)


def test_prefill_rejects_a_later_reference_to_missing_history(prefill_metadata):
    import torch

    wi = torch.full((2, 128), -1, dtype=torch.int32)
    wi[0, :4] = torch.tensor([-1, -1, -1, 3])
    wi[1, :5] = torch.tensor([-1, 1, -1, 3, 4])
    with pytest.raises(ValueError, match="later query references a historical SWA row"):
        prefill_metadata.make_prefill_plan(wi, [2], [3], 3)
