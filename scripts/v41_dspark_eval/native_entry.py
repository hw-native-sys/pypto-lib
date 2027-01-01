# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Specialize the tracked array-based DSpark entry for controlled replay."""

import ast
from copy import deepcopy


def _function(tree, name):
    items = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    if len(items) != 1:
        raise ValueError(f"Expected one {name} in the DSpark entry")
    return items[0]


def _rank_array(param, *, dense):
    """Match resident arrays and the evaluator's dense feedback and control buffers."""
    node = param.annotation
    if isinstance(node, ast.Subscript) and ast.unparse(node.value) in ("pl.Out", "pl.InOut", "pl.In"):
        node = node.slice
    if not isinstance(node, ast.Subscript):
        raise ValueError(f"Unexpected HOST argument {param.arg}")
    if dense:
        if ast.unparse(node.value) != "pl.Array":
            return
        count, tensor = node.slice.elts
        if ast.unparse(tensor.value) != "pl.Tensor":
            raise ValueError(f"Unknown array element for {param.arg}")
        tensor.slice.elts[0].elts.insert(0, count)
        node.value, node.slice = tensor.value, tensor.slice
    else:
        from scripts.v41_dspark_eval.resident_abi import _array_annotation

        _array_annotation(param)


def _control(chip):
    # The model passes dummy slot_ids when verification or EPLB is disabled.
    # Bind only the declared placeholders. All other computations come from the model.
    hooks = {
        "dspark_query": (-2, ["draft_eplb_l2p", "draft_eplb_rc"], "use_eplb", "EPLB_ENABLED"),
        "decode_fwd": (-3, ["eplb_l2p", "eplb_rc"], "use_eplb", "EPLB_ENABLED"),
        "decode_accept": (-1, ["forced_accept_counts"], "use_accept_control", "ACCEPT_CONTROL_ENABLED"),
    }
    # Newer entries keep the dummy mapping rank two for specialization.
    # Accept only that exact view and only where the two replica tables belong.
    matrix = "slot_ids"
    aliases = [n for n in ast.walk(chip) if isinstance(n, ast.Name) and n.id == "unused_l2p"]
    if aliases:
        view = [s for s in chip.body if ast.unparse(s) == "unused_l2p = pl.reshape(slot_ids, [DECODE_BATCH, 1])"]
        if len(view) != 1 or len(aliases) != 3:
            raise ValueError("Unexpected disabled EPLB mapping")
        matrix = "unused_l2p"
    for call in ast.walk(chip):
        if not isinstance(call, ast.Call) or ast.unparse(call.func) not in hooks:
            continue
        offset, names, key, flag = hooks.pop(ast.unparse(call.func))
        arg = next((kw for kw in call.keywords if kw.arg == key), None)
        if arg is None or ast.unparse(arg.value) != "False":
            raise ValueError(f"Expected disabled {key} on the native entry")
        arg.value = ast.Name(flag, ast.Load())
        for index, name in enumerate(names, offset):
            placeholder = matrix if name.endswith("_l2p") else "slot_ids"
            if ast.unparse(call.args[index]) != placeholder:
                raise ValueError(f"Unexpected argument at {name} control point")
            call.args[index] = ast.Name(name, ast.Load())
    if aliases:
        chip.body.remove(view[0])
    if hooks:
        raise ValueError(f"Missing DSpark control points: {sorted(hooks)}")


def _capture_state(chip, host):
    """Publish each request's own post-step state before the next step can mutate it."""
    outputs = {
        "state_tokens": ("DECODE_BATCH, STATE_OPS_STATE_TOKEN_WIDTH", "INT64"),
        "state_meta": ("DECODE_BATCH, REJECTION_STATE_META_WIDTH", "INT32"),
        "mtp_token_ids_pool": ("DECODE_BATCH * DSPARK_QUERY_WIDTH", "INT32"),
        "mtp_confidence_pool": ("DECODE_BATCH * DSPARK_QUERY_WIDTH", "FP32"),
        "mtp_logprobs_index_pool": ("DECODE_BATCH * DSPARK_QUERY_WIDTH, COMPACT_K", "INT32"),
        "mtp_logprobs_pool": ("DECODE_BATCH * DSPARK_QUERY_WIDTH, COMPACT_K", "FP32"),
    }
    # All six tensors remain resident InOut arguments. The new Out tensors
    # carry only active rows back through the normal host feedback slots.
    if chip.args.args[-1].arg != "rank" or not outputs.keys() <= {p.arg for p in chip.args.args}:
        raise ValueError("Unexpected DSpark state parameters")
    calls = [c for c in ast.walk(host) if isinstance(c, ast.Call) and ast.unparse(c.func) == chip.name]
    if not calls or any(ast.unparse(c.args[-1]) != "rank" for c in calls):
        raise ValueError("Expected rank-local accuracy dispatch")
    for key, (dims, dtype) in outputs.items():
        name = f"post_{key}"
        for func, prefix, offset in ((chip, "", -1), (host, "EP_SIZE, ", len(host.args.args))):
            ty = ast.parse(f"pl.Out[pl.Tensor[[{prefix}{dims}], pl.{dtype}]]", mode="eval").body
            func.args.args.insert(offset, ast.arg(arg=name, annotation=ty))
        for call in calls:
            call.args.insert(-1, ast.parse(f"{name}[rank]", mode="eval").body)
    # One writer owns adjacent three-element scalar records in a cache line.
    chip.body.extend(ast.parse("""
with pl.at(level=pl.Level.CORE_GROUP, name_hint="accuracy_state", allow_early_resolve=False):
    for req in pl.range(DECODE_BATCH):
        slot = pl.read(slot_ids, [req])
        if slot >= 0 and slot < DECODE_BATCH:
            tokens = pl.load(state_tokens, [slot, 0], [1, STATE_OPS_STATE_TOKEN_WIDTH])
            meta = pl.load(state_meta, [slot, 0], [1, REJECTION_STATE_META_WIDTH])
            pl.store(tokens, [req, 0], post_state_tokens)
            pl.store(meta, [req, 0], post_state_meta)
            for j in pl.range(DSPARK_QUERY_WIDTH):
                src = (slot + 1) * DSPARK_QUERY_WIDTH + j
                dst = req * DSPARK_QUERY_WIDTH + j
                pl.write(post_mtp_token_ids_pool, [dst], pl.read(mtp_token_ids_pool, [src]))
                pl.write(post_mtp_confidence_pool, [dst], pl.read(mtp_confidence_pool, [src]))
                indices = pl.load(mtp_logprobs_index_pool, [src, 0], [1, COMPACT_K])
                values = pl.load(mtp_logprobs_pool, [src, 0], [1, COMPACT_K])
                pl.store(indices, [dst, 0], post_mtp_logprobs_index_pool)
                pl.store(values, [dst, 0], post_mtp_logprobs_pool)
""").body)
    ast.fix_missing_locations(chip)
    ast.fix_missing_locations(host)


def specialize(model: bytes, wrapper: bytes, host_names: frozenset[str], *, uniform_counts: bool,
               capture_state: bool = False) -> bytes:
    """Use the model's exact current kernel and communication-window signatures."""
    tree, template = ast.parse(model), ast.parse(wrapper)
    chip = _function(tree, "l2_decode_fwd_dspark")
    host = _function(tree, "l3_decode_fwd_dspark")
    if not any("pl.Array[" in ast.unparse(p.annotation) for p in host.args.args):
        raise ValueError("Expected the tracked DSpark resident array ABI")
    for p in host.args.args:
        if p.arg in host_names:
            _rank_array(p, dense=True)
    if capture_state:
        if uniform_counts:
            raise ValueError("Post-step snapshots are reserved for natural acceptance")
        _capture_state(chip, host)
    if uniform_counts:
        # submit_step checks both vectors before dispatch. Newer model files
        # expose a uniform_active branch, while PyPTO-Lib feeef1fb keeps the
        # original two-path host launch. The latter is already a single
        # logical decode entry, so retain both branches and only add the
        # replay control tensors.
        branch = host.body[-1]
        uniform_launch = isinstance(branch, ast.If) and ast.unparse(branch.test) == "uniform_active"
        if uniform_launch:
            first = next(i for i, line in enumerate(host.body)
                         if isinstance(line, ast.Assign) and ast.unparse(line.targets[0]) == "uniform_active")
            host.body[first:] = branch.body
        chip.name += "_eval"
        host.name += "_eval"
        extra = []
        for fun in (chip, host):
            args = _function(template, fun.name).args.args
            fields = deepcopy(args[[a.arg for a in args].index("eplb_l2p"):][:5])
            extra = [a.arg for a in fields]
            if extra != ["eplb_l2p", "eplb_rc", "draft_eplb_l2p", "draft_eplb_rc", "forced_accept_counts"]:
                raise ValueError("Unexpected replay control signature")
            if fun is host:
                for field in fields[:-1]:
                    _rank_array(field, dense=False)
            index = [p.arg for p in fun.args.args].index("markov_confidence_weight") + 1
            fun.args.args[index:index] = fields
        calls = [n for n in ast.walk(host) if isinstance(n, ast.Call) and ast.unparse(n.func) == "l2_decode_fwd_dspark"]
        if uniform_launch and len(calls) != 1:
            raise ValueError("Expected a single uniform DSpark launch")
        if not calls:
            raise ValueError("Missing DSpark launch")
        for launch in calls:
            launch.func = ast.Name(chip.name, ast.Load())
            if ast.unparse(launch.args[index]) != "target_fwd_moe_workspace":
                raise ValueError("Unexpected DSpark workspace position")
            launch.args[index:index] = [ast.parse(f"{name}[rank]", mode="eval").body for name in extra]
        _control(chip)

    parser = _function(template, "_parse_accept_control")
    parts = [
        "import argparse", "import os", "import sys", "from decode_fwd_dspark import *",
        "from decode_moe import EPLB_ENABLED, EPLB_MAX_REPLICAS",
        ast.unparse(parser), "ACCEPT_CONTROL_ENABLED = _parse_accept_control()",
        "NATIVE_ARRAYS = True", ast.unparse(chip), ast.unparse(host),
        f"def select_dspark_entry():\n    return {host.name}",
    ]
    return ("\n\n".join(parts) + "\n").encode()
