# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Expose the two read-only Engram tables as inputs to the lowlat host entry."""

import ast
import inspect
import linecache


def _take_call(body, name, operation):
    """Remove one named window binding from its original scope."""
    matches = [
        node for node in body
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and ast.unparse(node.targets[0]) == name
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one binding for {name} in the lowlat host entry")
    call = matches[0].value
    if not isinstance(call, ast.Call) or ast.unparse(call.func) != operation:
        raise ValueError(f"Expected {operation} for {name}")
    body.remove(matches[0])
    return call


def get_entry(model):
    """Lift only the two Engram windows into the signature before PyPTO specialization.

    The runtime can initialize internal windows from files only in Host memory.
    The evaluation worker uploads real tables to a separate device domain. Reuse
    the model's rank annotations, dynamic bindings, scratch windows and rank call.
    """
    source = model.decode_fwd_lowlat._func
    host = ast.parse(inspect.getsource(source)).body[0]
    rank = ast.parse(inspect.getsource(model.decode_fwd_rank._func)).body[0]
    loops = [node for node in host.body if isinstance(node, ast.For)]
    if len(loops) != 1 or ast.unparse(loops[0].iter) != "pl.range(pld.world_size())":
        raise ValueError("Expected one lowlat TP rank loop")
    launch = loops[0].body[-1]
    if not (isinstance(launch, ast.Expr) and isinstance(launch.value, ast.Call)
            and ast.unparse(launch.value.func) == "decode_fwd_rank"):
        raise ValueError("Expected a direct decode_fwd_rank call")

    names = model.decode_fwd_lowlat.param_names
    first = names.index("engram_ids") + 1
    tables = ("engram_scales", "engram_payload")
    inputs = rank.args.args[first:first + 2]
    if (tuple(arg.arg for arg in inputs) != tables
            or tuple(map(ast.unparse, launch.value.args[first:first + 2])) != tables):
        raise ValueError("Engram inputs moved in the lowlat rank signature or call")
    for arg in inputs:
        view = _take_call(loops[0].body, arg.arg, "pld.window")
        buffer = ast.unparse(view.args[0])
        allocation = _take_call(host.body, buffer, "pld.alloc_window_buffer")
        shape = ast.unparse(view.args[1])
        if (ast.unparse(allocation.args[0]) != shape
                or ast.unparse(arg.annotation) != f"pld.DistributedTensor[{shape}, pl.UINT8]"):
            raise ValueError(f"Unexpected Engram shape or dtype for {arg.arg}")

    host.args.args[first:first] = inputs
    host.name = "decode_fwd_lowlat_device"
    text = ast.unparse(host) + "\n"
    # PyPTO uses inspect.getsource at specialization time.
    filename = source.__code__.co_filename + ".device_engram.py"
    linecache.cache[filename] = (len(text), None, text.splitlines(True), filename)
    namespace = dict(source.__globals__)
    exec(compile(text, filename, "exec"), namespace)
    entry = namespace[host.name]
    if entry.param_names != names[:first] + tables + names[first:]:
        raise ValueError("Unexpected lowlat device entry ABI")
    return entry
