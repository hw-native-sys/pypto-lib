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
