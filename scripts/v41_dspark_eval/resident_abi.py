# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Describe per-device allocations as arrays before specializing the HOST entry."""

import ast
import inspect
import linecache
import textwrap


def _array_annotation(param):
    outer = param.annotation
    direction = isinstance(outer, ast.Subscript) and ast.unparse(outer.value) in ("pl.Out", "pl.InOut", "pl.In")
    tensor = outer.slice if direction else outer
    if not isinstance(tensor, ast.Subscript):
        raise ValueError(f"Unexpected HOST argument {param.arg}")
    if ast.unparse(tensor.value) == "pld.DistributedTensor":
        return None
    if ast.unparse(tensor.value) != "pl.Tensor" or not isinstance(tensor.slice, ast.Tuple):
        raise ValueError(f"Expected a rank-major Tensor for {param.arg}")
    shape = tensor.slice.elts[0]
    if not isinstance(shape, ast.List) or len(shape.elts) < 2:
        raise ValueError(f"Missing rank or local dimensions on {param.arg}")
    extent = shape.elts.pop(0)
    array = ast.Subscript(ast.parse("pl.Array", mode="eval").body, ast.Tuple([extent, tensor], ast.Load()), ast.Load())
    if direction:
        outer.slice = array
    else:
        param.annotation = array
    return extent


def _bind_local_axis(node, arrays):
    if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.Call):
        return
    method = node.value.func
    if (isinstance(method, ast.Attribute) and method.attr == "bind_dynamic"
            and isinstance(method.value, ast.Name) and method.value.id in arrays):
        axis = node.value.args[0]
        if not isinstance(axis, ast.Constant) or type(axis.value) is not int or axis.value < 1:
            raise ValueError(f"Expected a local dynamic dimension on {method.value.id}")
        axis.value -= 1


def _group(host, extent):
    loops = [node for node in host.body if isinstance(node, ast.For)]
    if len(loops) != 1 or ast.unparse(loops[0].iter) != "pl.range(pld.world_size())":
        raise ValueError("Expected one HOST rank loop")
    loop = loops[0]
    launch = loop.body[-1]
    if not (isinstance(launch, ast.Expr) and isinstance(launch.value, ast.Call)
            and ast.unparse(loop.target) == "rank" and not loop.orelse):
        raise ValueError("Expected a direct CHIP call for each rank")
    placement = [k for k in launch.value.keywords if k.arg in ("device", "worker")]
    if len(placement) != 1 or ast.unparse(placement[0].value) != "rank":
        raise ValueError("Expected identity placement for each rank")
    launch.value.keywords.remove(placement[0])
    scope = ast.parse(f"with pld.spmd({ast.unparse(extent)}):\n    rank = pld.rank_idx()").body[0]
    scope.body.extend(loop.body)
    host.body[host.body.index(loop)] = scope


def as_rank_arrays(entry, host_names, *, group=True):
    """Keep dense Host buffers and communication windows intact.

    Array elements carry the local layout and dynamic dimensions. PyPTO
    emits those bindings from the element type when lowering the HOST.
    """
    source = entry._func
    host = ast.parse(textwrap.dedent(inspect.getsource(source))).body[0]
    arrays = {}
    for param in host.args.args:
        if param.arg not in host_names:
            extent = _array_annotation(param)
            if extent is not None:
                arrays[param.arg] = extent
    if not arrays:
        raise ValueError("Expected resident rank arrays")
    for node in host.body:
        _bind_local_axis(node, arrays)
    if group:
        _group(host, next(iter(arrays.values())))
    text = ast.unparse(host) + "\n"
    filename = source.__code__.co_filename + f".{host.name}.arrays.py"
    linecache.cache[filename] = (len(text), None, text.splitlines(True), filename)
    namespace = dict(source.__globals__)
    exec(compile(text, filename, "exec"), namespace)
    return namespace[host.name]
