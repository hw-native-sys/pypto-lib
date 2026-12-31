# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Contract checks for DeepSeek-V4.1 Flash W8A8 A3 DSpark configurations."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest


MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / "deepseek_v4_1_flash_w8a8"


def test_tp4_context_accepts_resident_taps_and_draft_cache():
    """Keep the TP4 handoff rank-local and update the draft cache in place."""
    tree = ast.parse((MODEL_DIR / "dspark_context.py").read_text())
    entry = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "l3_context")
    params = {arg.arg: ast.unparse(arg.annotation) for arg in entry.args.args}
    assert params["taps"] == "pl.Array[16, pl.Tensor[[ROWS, TAP_WIDTH], pl.BF16]]"
    assert params["cache"] == "pl.InOut[pl.Array[16, pl.Tensor[[LAYERS, CACHE_ROWS, K], pl.BF16]]]"


def test_decode_fwd_dspark_aligns_draft_moe_rows_and_broadcasts_tp_samples():
    """Ensure compact MoE extents stay <= 64 and TP>1 shares TP0's sampled decisions."""
    source = (MODEL_DIR / "decode_fwd_dspark.py").read_text()
    tree = ast.parse(source)
    assigns = {
        target.id: ast.unparse(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    assert assigns.get("DRAFT_MOE_TOKENS") == "TARGET_MOE_TOKENS"
    assert "_broadcast_tp_sampled_ids" in source


def test_decode_fwd_retires_tp1_signals_on_active_ranks():
    """Ensure ordinary TP1 single-token decode retires self-notified TP signals."""
    source = (MODEL_DIR / "decode_fwd.py").read_text()
    tree = ast.parse(source)
    for fn_name in ("l2_decode_fwd", "l2_device_step"):
        fn = next(
            node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == fn_name
        )
        retire_ifs = [
            node
            for node in ast.walk(fn)
            if isinstance(node, ast.If)
            and any(
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Name)
                and call.func.id == "retire_prefill_signals"
                for call in ast.walk(node)
            )
        ]
        assert len(retire_ifs) == 1
        cond_text = ast.unparse(retire_ifs[0].test)
        assert "TP_SIZE == 2" not in cond_text
        assert "TP_SIZE > 2" in cond_text
        assert "attention_num_tokens" in cond_text
        assert "moe_num_tokens" in cond_text


@pytest.mark.parametrize(
    ("tp", "capacity", "allowed"),
    [
        (1, 16, True),
        (1, 32, True),
        (1, 80, False),
        (2, 16, True),
        (2, 32, True),
        (2, 80, True),
        (4, 16, False),
    ],
)
def test_decode_fwd_dspark_capacity_contract(monkeypatch, tp: int, capacity: int, allowed: bool):
    """Validate import-time TP1/TP2 capacity bounds without requiring a device."""
    import sys
    from unittest.mock import patch

    pypto = pytest.importorskip("pypto")
    if getattr(pypto, "__pypto_stub__", False):
        pytest.skip("Module import specialization requires real PyPTO language primitives")

    monkeypatch.syspath_prepend(str(MODEL_DIR))
    with patch.dict(sys.modules):
        for path in MODEL_DIR.glob("*.py"):
            sys.modules.pop(path.stem, None)
        import config as cfg

        cfg.configure(
            input_dtype="BF16",
            tp=tp,
            dp=16 // tp,
            ep=16,
            decode_capacity=capacity,
            capture_decode_taps=True,
            engram_storage="device",
            fused_moe=False,
        )
        if allowed:
            import decode_fwd_dspark as mod

            assert mod.DRAFT_MOE_TOKENS == mod.TARGET_MOE_TOKENS <= 64
        else:
            with pytest.raises(ValueError, match="decode_fwd_dspark"):
                import decode_fwd_dspark  # noqa: F401


def test_tp1_i4_prefill_fwd_compiles_without_dunder_variant_collision():
    """Verify full-graph TP1/EP16 INT4 l3_prefill_fwd lowers and generates code cleanly."""
    import os
    import subprocess
    import sys

    pypto = pytest.importorskip("pypto")
    if getattr(pypto, "__pypto_stub__", False):
        pytest.skip("Full-graph prefill compilation requires real PyPTO compiler")

    sys.path.insert(0, str(MODEL_DIR))
    try:
        from utils import cann_include_dirs

        try:
            cann_include_dirs()
        except RuntimeError:
            pytest.skip("Ascend CANN headers are required to bind W4A8 extern kernels")
    finally:
        if sys.path and sys.path[0] == str(MODEL_DIR):
            sys.path.pop(0)

    repo_root = MODEL_DIR.parents[1]
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(repo_root), str(MODEL_DIR), existing) if part
    )
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import tempfile\n"
                "from pypto.backend import BackendType\n"
                "from pypto.ir import DistributedConfig\n"
                "from pypto.runtime import ExecutionMode, RunConfig\n"
                "import config as C\n"
                "C.configure(tp=1, dp=16, ep=16, routed_weight_dtype='I4')\n"
                "import prefill_fwd\n"
                "backend = BackendType.Ascend910 if hasattr(BackendType, 'Ascend910') else BackendType.Ascend910B\n"
                "with tempfile.TemporaryDirectory() as tmp:\n"
                "    cfg = RunConfig(\n"
                "        backend_type=backend,\n"
                "        execution_mode=ExecutionMode.ONBOARD,\n"
                "        codegen_only=True,\n"
                "        save_kernels=True,\n"
                "        save_kernels_dir=tmp,\n"
                "        distributed_config=DistributedConfig(device_ids=list(range(16)), num_sub_workers=0),\n"
                "    )\n"
                "    prefill_fwd.l3_prefill_fwd.compile(config=cfg)\n"
            ),
        ],
        check=True,
        env=env,
    )
