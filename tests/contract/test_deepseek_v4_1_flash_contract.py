# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check the actual rank and PROGRAM annotations in isolated model configurations."""

import importlib.util
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / ".github" / "scripts" / "deepseek-v4-flash-dspark-vllm-kernel"
MODEL = ROOT / "models" / "deepseek_v4_1_flash"


def _run(source, *args):
    # Both config and decode_fwd specialize on argv at first import.
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(SCRIPT), str(MODEL), str(ROOT), env.get("PYTHONPATH", "")])
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(source), *args],
        env=env, cwd=ROOT, capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_prepare_rejects_unknown_layout_before_loading_the_model():
    _run("""
        import sys
        from prepare_v41 import specialize

        argv = sys.argv
        try:
            specialize("auto")
        except ValueError as error:
            assert "Unknown" in str(error)
        else:
            raise AssertionError("Expected explicit layout selection")
        assert sys.argv is argv and "decode_fwd" not in sys.modules
    """)


def _real_pypto():
    if "pypto" in sys.modules:
        return not getattr(sys.modules["pypto"], "__pypto_stub__", False)
    return importlib.util.find_spec("pypto") is not None


@pytest.mark.skipif(not _real_pypto(), reason="Kernel restore imports PyPTO")
def test_a5_loader_explains_unsupported_layout_before_importing_a2_config():
    _run("""
        import json
        import tempfile
        from pathlib import Path

        import pytest
        from dspark_kernel import load_dspark_kernel

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for layout, digest, message in (
                ("banked", None, "--routed-w13-layout native_w13"),
                ("banked", "pinned", "--routed-w13-layout native_w13"),
                ("native_w13", None, "pinned manifest digest"),
            ):
                pointer = {"platform": "a5", "routed_w13_layout": layout}
                (root / "kernel.json").write_text(json.dumps(pointer))
                with pytest.raises(ValueError, match=message):
                    load_dspark_kernel(root, root / "scratch", "decode", native_w13_sha256=digest)
    """)


@pytest.mark.skipif(not _real_pypto(), reason="Needs actual JIT annotations")
@pytest.mark.parametrize("layout", ["banked", "native_w13"])
def test_rank_signature_and_pinned_layout(layout):
    _run("""
        import inspect
        import sys
        from copy import copy
        from types import SimpleNamespace

        import pytest
        from prepare_v41 import check_layout, specialize
        from pypto.pypto_core import DataType
        from pypto.pypto_core.ir import ParamDirection

        layout = sys.argv[1]
        argv = sys.argv
        fused = specialize(layout)
        assert sys.argv is argv
        import decode_fwd as target

        # Packed EPLB compositions pass all tensor operands positionally.
        for entry, count, payload, l2p in (
            (fused._decode_fwd_dspark_body, 160, 13, 155),
            (target.decode_fwd, 67, 1, 65),
            (target.decode_encoder, 69, 1, 67),
        ):
            signature = inspect.signature(entry._func)
            call = signature.bind(*range(count), use_eplb=True)
            call.apply_defaults()
            assert call.arguments["engram_payload"] == payload
            assert call.arguments["eplb_l2p"] == l2p
            assert call.arguments["eplb_rc"] == l2p + 1
            assert call.arguments["use_eplb"] is True
            assert "native_engram" not in signature.parameters

        program = inspect.signature(fused.l2_decode_fwd_dspark._func).parameters
        kernel = inspect.signature(fused.l2_decode_fwd_dspark_kernel._func).parameters
        assert program.keys() - kernel.keys() == {"group_rows"}
        for key in ("local_moe_tokens", "attention_count"):
            assert program[key].annotation.dtype == kernel[key].annotation.dtype == DataType.INT32
        assert kernel.keys() - program.keys() == {
            "engram_scales", "engram_payload_layer14", "engram_scales_layer14",
        }
        assert tuple(program["engram_payload"].annotation.shape) == (2 * fused.TARGET_FWD_ENGRAM_SHARD_ROWS, 264)
        assert len(kernel) == 157
        shapes = {k: tuple(p.annotation.shape) for k, p in kernel.items() if hasattr(p.annotation, "shape")}
        for k in ("routed_w1", "routed_w3"):
            assert shapes[k] == (1920, 1 if layout == "native_w13" else 46080, 128)
            assert shapes["draft_" + k] == (3, 16, 46080, 128)
            assert shapes[k + "_scale"] == (307200, 2304)
        assert shapes["routed_w2"] == (1920, 46080, 128)
        assert shapes["shared_w1"] == (40, 5120, 2304)
        assert shapes["engram_payload"] == (384006168, 256)
        assert shapes["engram_payload_layer14"] == (384016682, 256)
        params = {
            name: SimpleNamespace(
                name=name, shape=shape, dtype=kernel[name].annotation.dtype,
                direction=ParamDirection.In, layout="ND", is_distributed=False,
            )
            for name, shape in shapes.items() if hasattr(kernel[name].annotation, "dtype")
        }
        artifact = SimpleNamespace(metadata=SimpleNamespace(parameters=list(params.values())))
        check_layout(artifact, fused, layout)
        named = artifact.metadata.parameters
        versioned = [copy(p) for p in named]
        for i, p in enumerate(versioned):
            p.name = f"{p.name}__ssa_v{i}"
        artifact.metadata.parameters = versioned
        check_layout(artifact, fused, layout)
        versioned.append(params["routed_w1"])
        with pytest.raises(ValueError, match="Duplicate compiled parameter names"):
            check_layout(artifact, fused, layout)
        versioned.pop()
        next(p for p in versioned if p.name.startswith("routed_w1__ssa_v")).name = "routed_w1__ssa_v0_extra"
        with pytest.raises(ValueError, match="routed_w1"):
            check_layout(artifact, fused, layout)
        artifact.metadata.parameters = named
        other = "banked" if layout == "native_w13" else "native_w13"
        with pytest.raises(ValueError, match="routed_w1"):
            check_layout(artifact, fused, other)
        for name, field, value in (
            ("routed_w1", "is_distributed", True),
            ("routed_w3", "direction", ParamDirection.InOut),
            ("routed_w2", "shape", (1920, 1, 128)),
            ("draft_routed_w1", "shape", (3, 16, 1, 128)),
            ("engram_payload_layer14", "shape", shapes["engram_payload"]),
            ("engram_scales", "dtype", DataType.INT8),
        ):
            old = getattr(params[name], field)
            setattr(params[name], field, value)
            with pytest.raises(ValueError, match=name):
                check_layout(artifact, fused, layout)
            setattr(params[name], field, old)
        with pytest.raises(ValueError, match="fresh process"):
            specialize(other)
        assert sys.argv is argv
    """, layout)


@pytest.mark.skipif(not _real_pypto(), reason="Needs actual model geometry")
def test_default_keeps_banked_matrices():
    _run("""
        import decode_fwd as model
        assert not model.NATIVE_W13
        assert model.W1_DEVICE_ROWS * model.PANEL_ROWS == model.MX_W1_PACKED_ROWS
        assert model.W3_DEVICE_ROWS * model.PANEL_ROWS == model.MX_W3_PACKED_ROWS
    """)


@pytest.mark.skipif(not _real_pypto(), reason="Needs actual model geometry")
@pytest.mark.parametrize("option", [("--weight-bank-size", "1"), ("--packed-routed-weights",)])
def test_native_w13_rejects_incompatible_storage(option):
    _run("""
        import pytest
        with pytest.raises(ValueError, match="Native W13 requires"):
            import decode_fwd
    """, "--ep", "8", "--cp", "1", "--lm-head-tp", "1", "--decode-batch", "16",
        "--experts-per-rank", "48", "--routed-w13-layout", "native_w13", *option)
