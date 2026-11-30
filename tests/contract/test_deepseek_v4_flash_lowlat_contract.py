# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import ast
from pathlib import Path

import pytest

_MODEL = Path(__file__).resolve().parents[2] / "models/deepseek_v4_flash_lowlat"


def _model_function(filename: str, name: str) -> ast.FunctionDef:
    module = ast.parse((_MODEL / filename).read_text())
    return next(node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == name)


def test_owned_csa_wires_deferred_projection_and_early_exchange() -> None:
    packed = _model_function("decode_csa_owned.py", "attention_csa_packed")
    for filename, name, parameter, predecessor in (
        ("decode_indexer.py", "indexer_original_leaves", "late_dep", "late_dep"),
        ("c4_epilogues.py", "exchange_and_plan", "current_layer_ready", "rms_tid"),
    ):
        call, = (
            node for node in ast.walk(packed)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == name
        )
        keywords = {keyword.arg: keyword.value for keyword in call.keywords}
        if parameter in keywords:
            dependency = keywords[parameter]
        else:
            signature = _model_function(filename, name).args
            parameters = [arg.arg for arg in (*signature.posonlyargs, *signature.args)]
            dependency = call.args[parameters.index(parameter)]
        assert isinstance(dependency, ast.Name) and dependency.id == predecessor, name


def test_dma_exchange_keeps_original_on_unsafe_post_wait_access() -> None:
    from models.deepseek_v4_flash_lowlat.native_lowering import _select_dma_exchanges

    name = "c4_exchange_plan_fused"
    selectors = {name: (72, ("IN", "INOUT", "INOUT", "IN", "INOUT", "IN", "INOUT", "INOUT"))}
    location = 'loc("exchange.py":1:1)'
    for operation, reason in (
        ("%scalar = pto.load %ptr[%index] : !pto.ptr<i32>", "Scalar GM load reachable after TWAIT"),
        ("pto.unknown_side_effect", "Unknown PTO operation"),
    ):
        ir = f'''module attributes {{pto.target_arch = "a2a3"}} {{
  func.func @{name}(%ptr: !pto.ptr<i32>, %index: index) attributes {{pto.kernel_kind = "vector"}} {{
    pto.comm.twait(%ptr, %index) {location}
    pto.cmo.cacheinvalid all #pto.address_space<gm> {location}
    {operation}
    return
  }}
}}
'''
        files = {f"ptoas/{name}.pto": ir, f"kernels/aiv/{name}.cpp": "original source"}
        selected, audit = _select_dma_exchanges(files, "", selectors)
        assert selected == {}
        assert audit[name]["status"] == "kept_original"
        assert reason in audit[name]["reason"]


def _generated_call(label, inputs=(), inouts=(), scalars=(), dependency=None):
    args = f"{label}_args"
    lines = [f"    // Task 1: {label}", f"    CoreTaskArgs {args};"]
    for mode, values in (("input", inputs), ("inout", inouts), ("scalar", scalars)):
        lines.extend(f"    {args}.add_{mode}({value});" for value in values)
    if dependency:
        lines.extend((
            f"    {args}_deps[{args}_deps_count++] = {dependency};",
            f"    {args}.set_dependencies({args}_deps, {args}_deps_count);",
        ))
    lines.append(f"    TaskOutputTensors {label}_done = rt_submit_aiv_task(1, {args});")
    return "\n".join(lines) + "\n"


def _projection_calls(ordinal):
    scalars = ["rank_row"]
    if ordinal in (2, 3):
        scalars += ["bank", "epoch", "row"]
    projection = "".join((
        _generated_call("quant_pad_zero", inouts=["i8"]),
        _generated_call("proj_a_mm", ["packed", "wo_a"], ["proj_a"], ["base"]),
        _generated_call("quant", inouts=["act_scale", "i8"]),
        _generated_call("proj_b_mm", ["i8", "wo_b"], ["partial_all"]),
        _generated_call("oproj_dequant", ["partial_all", "act_scale", "wo_b_scale"], ["part_f32"],
                        dependency="proj_b_ready"),
        "    group_done_fixture[0] = task_done;\n",
    ))
    exchange = _generated_call("oproj_exchange_hc_fused", ["part_f32", "post", "comb", "x"],
                               ["window", "signal", "out"], [*scalars, "window_ctx", "signal_ctx"],
                               dependency="dequant_ready")
    manual = "".join("    " + line for line in projection.splitlines(keepends=True))
    return "    SIMPLER_SCOPE(ScopeMode::MANUAL) {\n" + manual + "    }\n" + exchange


@pytest.mark.parametrize(("ordinal", "batch"), [
    (0, ("proj_a", "part_f32", "partial_all")),
    (1, ("part_f32", "partial_all")),
    (2, ("partial_all", "part_f32")),
    (3, ("proj_a", "partial_all", "part_f32", "act_scale")),
    (4, ("part_f32",)),
])
def test_mk2_projection_partial_is_owned_only_on_fallback(ordinal, batch):
    from models.deepseek_v4_flash_lowlat import mk2_source, native_lowering as lowering

    arguments = ", ".join(f"{name}_ci" for name in batch)
    eager = f"    TaskOutputTensors alloc_1 = alloc_tensors({arguments});\n"
    eager += "".join(f"    const Tensor& {name} = alloc_1.get_ref({i});\n" for i, name in enumerate(batch))
    old = eager + _projection_calls(ordinal)
    edits, exchange, operands = lowering._mk2_projection_inputs(old, len(eager))
    tail = mk2_source.attention_tails("eight")[ordinal]
    launch = lowering._mk2_launch(ordinal, tail, exchange, operands, set(lowering._MK2_QK_SLOTS[ordinal]) | {
        "head_base", "group", "sink", "rope_cos", "rope_sin", "rope_swap", "compressed_blocks",
    })
    new = old
    for start, stop, replacement in sorted([*edits, launch], reverse=True):
        new = new[:start] + replacement + new[stop:]
    before_manual, manual = new.split("    SIMPLER_SCOPE(ScopeMode::MANUAL) {\n")
    projection, fused = manual.split("\n    if (mk2_pending) {\n")
    capture, fallback = projection.split("        } else {\n")
    submit, fallback_exchange = fused.split("    } else {\n")
    scope, fallback_allocation = before_manual.split("    if (!mk2_pending) {\n")
    assert "Tensor part_f32 = ext_d_main_proj_weight;" in scope
    remaining = [name for name in batch if name != "part_f32"]
    assert ("alloc_1 = alloc_tensors(" in scope) == bool(remaining)
    for index, name in enumerate(remaining):
        assert f"const Tensor& {name} = alloc_1.get_ref({index});" in scope
    assert new.count("alloc_tensors(part_f32_ci)") == 1
    assert "part_f32" not in capture + submit
    assert "mk2_proj_b_i32 = partial_all;" in capture
    assert "rt_submit_task(mk2_mix, mk2_args);" in submit
    assert "auto lowlat_part_f32 = alloc_tensors(part_f32_ci);" in fallback_allocation
    assert "part_f32 = lowlat_part_f32.get_ref(0);" in fallback_allocation
    assert "oproj_dequant_args.add_inout(part_f32);" in fallback
    assert "oproj_dequant_args.set_dependencies(" in fallback
    assert "oproj_exchange_hc_fused_args.add_input(part_f32);" in fallback_exchange
    assert "oproj_exchange_hc_fused_args.set_dependencies(" in fallback_exchange
