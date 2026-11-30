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
