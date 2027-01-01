# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Offline A5 compiler, host_orch launch-skew optimizer, runtime session, and strace timing."""

from __future__ import annotations

import ast
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
import hashlib
import importlib.util
import inspect
import io
import json
import os
from pathlib import Path
import re
import shutil
import shlex
from statistics import mean, median
import subprocess
import sys
import tempfile
import time
import zipfile
from typing import Any

import torch

from scripts.v41_dspark_eval import calendar_compat, public_cache
from scripts.v41_dspark_eval.data_io import (
    CACHE_POOL_NAMES,
    DECODE_SEQ,
    DSPARK_SPEC_TOKENS,
    MIN_MTP_SLOTS,
    DEVICE_STATE_NAMES,
    ENGRAM_MODES,
    ENGRAM_HEAD_DIM,
    ENGRAM_SCALE_DIM,
    ENGRAM_ROW_BYTES,
    ENGRAM_LAYER_ROWS,
    engram_hash_identity,
    validate_engram_inputs,
    validate_engram_tables,
    LOG,
    N_C1A_SOURCES,
    N_C2A_SOURCES,
    N_TARGET_LAYERS,
    WORLD_SIZE,
    EngramHashTables,
    EvalCaseConfig,
    ExpandedBatchPlan,
    MappedPrepackedFiles,
    ResidentPrepackedWeights,
    bootstrap_python_paths,
    build_engram_hash_tables,
    copy_cpu_to_stacked,
    copy_stacked_to_cpu,
    default_model_dir,
    default_workdir,
    fmt_duration,
    fmt_gb,
    fmt_rate,
    load_json,
    open_engram_domain,
    restore_expanded_pools_to_device,
    restore_tensor_lz4_exact,
    save_json,
)


# ---------------------------------------------------------------------------
# L3 host_orch.py Launch-Skew Optimizer (AST Rewrite, Forward-Compatible)
# ---------------------------------------------------------------------------

OPT_MARKER = "# [v41_dspark_eval:host_orch_opt_v1]"
GROUP_REWRITE_VERSION = "rank-array-spmd-v1"

_HELPER_BLOCK = """\
# --- v41_dspark_eval host_orch_opt helpers (self-contained, no sys.path dependency) ---
from pathlib import Path as _EvalPath
from pypto.runtime.distributed_runner import (
    _dfx_rank_label as _eval_dfx_rank_label,
    _record_dispatch_program as _eval_record_dispatch_program,
    _resolve_chip_worker as _eval_resolve_chip_worker,
)

def _eval_prepare_wires(callables, worker, key, source, shape, count):
    if count <= 0:
        return None
    col = prepare_rank_column(callables, worker, key, source, shape)
    return col[1] if col is not None else None

def _eval_submit_chip_group(
    orch,
    callable_id,
    task_args_list,
    config,
    workers,
    *,
    ccu_bindings=None,
):
    if not task_args_list:
        return None
    resolved = [_eval_resolve_chip_worker(orch, w) for w in workers]
    if isinstance(ccu_bindings, dict):
        bindings = {"ccu_bindings": {rw: ccu_bindings[w] for w, rw in zip(workers, resolved)}}
    elif ccu_bindings is not None:
        bindings = {"ccu_bindings": ccu_bindings}
    else:
        bindings = {}
    if len(set(resolved)) != len(resolved) or not hasattr(orch, "submit_next_level_group"):
        handles = []
        for idx, (ta, w) in enumerate(zip(task_args_list, resolved)):
            item_bind = {}
            if isinstance(ccu_bindings, dict):
                item_bind = {"ccu_bindings": ccu_bindings[workers[idx]]}
            elif ccu_bindings is not None:
                item_bind = {"ccu_bindings": ccu_bindings}
            handles.append(_submit_chip(orch, callable_id, ta, config, w, **item_bind))
        return handles
    base = config.output_prefix
    if not base:
        return orch.submit_next_level_group(
            callable_id, task_args_list, config, workers=resolved, **bindings
        )
    idx_map = getattr(orch, "_dfx_dispatch_idx", None)
    if idx_map is None:
        idx_map = orch._dfx_dispatch_idx = {}
    planned = []
    for w in resolved:
        rank_label = _eval_dfx_rank_label(w)
        k = idx_map.get(rank_label, 0)
        _eval_record_dispatch_program(orch, callable_id, _EvalPath(f"{base}/{rank_label}/d{k}"))
        planned.append((rank_label, k))
    handle = orch.submit_next_level_group(
        callable_id, task_args_list, config, workers=resolved, **bindings
    )
    for rank_label, k in planned:
        idx_map[rank_label] = k + 1
    return handle
# --- end v41_dspark_eval host_orch_opt helpers ---
"""


def _references_name(node: ast.AST, target: str) -> bool:
    return any(isinstance(n, ast.Name) and n.id == target for n in ast.walk(node))


def _match_tensors_key(node: ast.AST) -> str | None:
    if (
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Name)
        and node.value.id == "tensors"
        and isinstance(node.slice, ast.Constant)
        and isinstance(node.slice.value, str)
    ):
        return node.slice.value
    return None


def _match_range_stop(iter_node: ast.AST) -> ast.AST | None:
    if (
        not isinstance(iter_node, ast.Call)
        or not isinstance(iter_node.func, ast.Name)
        or iter_node.func.id != "range"
        or iter_node.keywords
    ):
        return None
    args = iter_node.args
    if len(args) == 1:
        return args[0]
    if len(args) == 2 and isinstance(args[0], ast.Constant) and args[0].value == 0:
        return args[1]
    if (
        len(args) == 3
        and isinstance(args[0], ast.Constant) and args[0].value == 0
        and isinstance(args[2], ast.Constant) and args[2].value == 1
    ):
        return args[1]
    return None


@dataclass
class _RankSliceSpec:
    stmt_idx: int
    tmp_name: str
    src_name: str
    upper_exprs: list[str]
    rhs_code: str
    inline_only: bool = False


def _match_rank_slice_stmt(stmt: ast.stmt, loop_var: str) -> _RankSliceSpec | None:
    if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
        return None
    tmp_name = _match_tensors_key(stmt.targets[0])
    if tmp_name is None or not isinstance(stmt.value, ast.Subscript):
        return None
    src_name = _match_tensors_key(stmt.value.value)
    if src_name is None:
        return None

    idx = stmt.value.slice
    upper_exprs: list[str] = []
    if isinstance(idx, ast.Name) and idx.id == loop_var:
        pass
    elif isinstance(idx, ast.Tuple) and len(idx.elts) >= 1:
        first = idx.elts[0]
        if not (isinstance(first, ast.Name) and first.id == loop_var):
            return None
        for elt in idx.elts[1:]:
            if (
                not isinstance(elt, ast.Slice)
                or not (isinstance(elt.lower, ast.Constant) and elt.lower.value == 0)
                or elt.upper is None
                or elt.step is not None
                or _references_name(elt.upper, loop_var)
            ):
                return None
            upper_exprs.append(ast.unparse(elt.upper))
    else:
        return None

    return _RankSliceSpec(-1, tmp_name, src_name, upper_exprs, ast.unparse(stmt.value))


def _match_submit_chip_stmt(stmt: ast.stmt) -> ast.Call | None:
    if (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Call)
        and isinstance(stmt.value.func, ast.Name)
        and stmt.value.func.id == "_submit_chip"
        and len(stmt.value.args) == 5
    ):
        return stmt.value
    return None


def _match_add_chip_tensor_arg(stmt: ast.stmt) -> tuple[ast.Call, str | None] | None:
    if (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Call)
        and isinstance(stmt.value.func, ast.Name)
        and stmt.value.func.id == "add_chip_tensor_arg"
        and len(stmt.value.args) == 7
        and not stmt.value.keywords
    ):
        return stmt.value, _match_tensors_key(stmt.value.args[2])
    return None


def _contains_other_submit(stmts: list[ast.stmt]) -> bool:
    for stmt in stmts:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id == "_submit_chip":
                    return True
                if isinstance(node.func, ast.Attribute) and node.func.attr in {
                    "submit_next_level", "submit_next_level_group", "submit_sub", "submit_sub_group",
                }:
                    return True
    return False


def _find_entry_function(tree: ast.Module) -> ast.FunctionDef | None:
    marked: set[str] = set()
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            tgt = stmt.targets[0]
            if (
                isinstance(tgt, ast.Attribute)
                and tgt.attr == "_pypto_distributed_entry"
                and isinstance(tgt.value, ast.Name)
                and isinstance(stmt.value, ast.Constant)
                and stmt.value.value is True
            ):
                marked.add(tgt.value.id)
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef) and stmt.name in marked:
            return stmt
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef) and stmt.args.args and stmt.args.args[0].arg == "orch":
            return stmt
    return None


def _count_tensor_key_refs(root: ast.AST, key: str) -> int:
    return sum(1 for node in ast.walk(root) if _match_tensors_key(node) == key)


def _collect_mutated_tensor_keys(stmts: list[ast.stmt]) -> set[str]:
    mutated: set[str] = set()
    for stmt in stmts:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    key = _match_tensors_key(tgt)
                    if key is not None:
                        mutated.add(key)
            elif isinstance(node, ast.AugAssign):
                key = _match_tensors_key(node.target)
                if key is not None:
                    mutated.add(key)
            elif isinstance(node, ast.Delete):
                for tgt in node.targets:
                    key = _match_tensors_key(tgt)
                    if key is not None:
                        mutated.add(key)
    return mutated


def _find_candidate_rank_loops(entry_fn: ast.FunctionDef) -> list[ast.For]:
    loops: list[ast.For] = []

    def _walk(stmts: list[ast.stmt]) -> None:
        for stmt in stmts:
            if isinstance(stmt, ast.For):
                if (
                    isinstance(stmt.target, ast.Name)
                    and not stmt.orelse
                    and stmt.body
                    and _match_range_stop(stmt.iter) is not None
                    and _match_submit_chip_stmt(stmt.body[-1]) is not None
                    and not _contains_other_submit(stmt.body[:-1])
                ):
                    loops.append(stmt)
                else:
                    _walk(stmt.body)
            elif isinstance(stmt, ast.With):
                _walk(stmt.body)
            elif isinstance(stmt, ast.If):
                _walk(stmt.body)
                _walk(stmt.orelse)

    _walk(entry_fn.body)
    return loops


def _render_optimized_loop(
    entry_fn: ast.FunctionDef,
    for_node: ast.For,
    lines: list[str],
    batch_idx: int,
) -> tuple[list[str], dict[str, int]]:
    assert isinstance(for_node.target, ast.Name)
    loop_var = for_node.target.id
    stop_node = _match_range_stop(for_node.iter)
    assert stop_node is not None
    stop_code = ast.unparse(stop_node)

    submit_call = _match_submit_chip_stmt(for_node.body[-1])
    assert submit_call is not None
    orch_arg, callee_arg, ta_arg, config_arg, worker_arg = submit_call.args
    if any(_references_name(a, loop_var) for a in (stop_node, orch_arg, callee_arg, config_arg)):
        raise ValueError("Rank loop has loop-variant stop/orch/callee/config expression")

    ccu_kw: ast.keyword | None = None
    for kw in submit_call.keywords:
        if kw.arg == "ccu_bindings":
            ccu_kw = kw
        else:
            raise ValueError(f"Unsupported _submit_chip keyword argument: {kw.arg}")

    mutated_keys = _collect_mutated_tensor_keys(for_node.body)
    slices_by_stmt: dict[int, _RankSliceSpec] = {}
    slices_by_tmp: dict[str, _RankSliceSpec] = {}
    for idx, stmt in enumerate(for_node.body[:-1]):
        spec = _match_rank_slice_stmt(stmt, loop_var)
        if spec is None or spec.src_name in mutated_keys or spec.tmp_name in slices_by_tmp:
            continue
        spec.stmt_idx = idx
        slices_by_stmt[idx] = spec
        slices_by_tmp[spec.tmp_name] = spec

    add_arg_uses: dict[str, int] = {}
    for stmt in for_node.body[:-1]:
        matched = _match_add_chip_tensor_arg(stmt)
        if matched is not None and matched[1] is not None:
            add_arg_uses[matched[1]] = add_arg_uses.get(matched[1], 0) + 1

    for tmp_name, spec in slices_by_tmp.items():
        uses_in_add = add_arg_uses.get(tmp_name, 0)
        spec.inline_only = uses_in_add >= 1 and _count_tensor_key_refs(entry_fn, tmp_name) == 1 + uses_in_add

    invariant_keys_order: list[str] = []
    invariant_var_by_key: dict[str, str] = {}
    for stmt in for_node.body[:-1]:
        matched = _match_add_chip_tensor_arg(stmt)
        if matched is None:
            continue
        _, key = matched
        if key is None or key in mutated_keys or key in slices_by_tmp:
            continue
        if key not in invariant_var_by_key:
            var_name = f"__inv_w_{batch_idx}_{len(invariant_keys_order)}"
            invariant_var_by_key[key] = var_name
            invariant_keys_order.append(key)

    for_header_line = lines[for_node.lineno - 1]
    indent = for_header_line[: len(for_header_line) - len(for_header_line.lstrip(" \t"))]
    body_indent = indent + "    "

    orch_code = ast.unparse(orch_arg)
    callee_code = ast.unparse(callee_arg)
    ta_code = ast.unparse(ta_arg)
    config_code = ast.unparse(config_arg)
    worker_code = ast.unparse(worker_arg)

    worker_local = f"_eval_worker_{batch_idx}"
    callee_local = f"_eval_callee_{batch_idx}"
    args_list_local = f"__batch_args_{batch_idx}"
    workers_list_local = f"__batch_workers_{batch_idx}"
    ccu_map_local = f"__batch_ccu_{batch_idx}"
    ccu_is_per_rank = ccu_kw is not None and _references_name(ccu_kw.value, loop_var)

    out: list[str] = [
        f"{indent}{worker_local} = {orch_code}._worker",
        f"{indent}{callee_local} = {callee_code}",
    ]
    for spec in slices_by_stmt.values():
        dims_tuple = "(" + ", ".join([stop_code, *spec.upper_exprs]) + ",)"
        cache_key = f"{entry_fn.name}.{spec.tmp_name}"
        if spec.inline_only:
            out.append(
                f"{indent}__rc_w_{batch_idx}_{spec.tmp_name} = _eval_prepare_wires("
                f'callables, {worker_local}, "{cache_key}", tensors["{spec.src_name}"], '
                f"{dims_tuple}, {stop_code})"
            )
        else:
            out.append(
                f"{indent}__rc_{batch_idx}_{spec.tmp_name} = prepare_rank_column("
                f'callables, {worker_local}, "{cache_key}", tensors["{spec.src_name}"], '
                f"{dims_tuple}) if {stop_code} > 0 else None"
            )
    for key in invariant_keys_order:
        inv_var = invariant_var_by_key[key]
        out.append(f'{indent}{inv_var} = make_tensor_arg({worker_local}, tensors["{key}"]) if {stop_code} > 0 else None')
    out.extend([f"{indent}{args_list_local} = []", f"{indent}{workers_list_local} = []"])
    if ccu_is_per_rank:
        out.append(f"{indent}{ccu_map_local} = {{}}")

    out.append(for_header_line)
    for idx, stmt in enumerate(for_node.body[:-1]):
        if idx in slices_by_stmt:
            spec = slices_by_stmt[idx]
            if spec.inline_only:
                continue
            rc_var = f"__rc_{batch_idx}_{spec.tmp_name}"
            out.append(f"{body_indent}if {rc_var} is None:")
            for raw in lines[stmt.lineno - 1 : stmt.end_lineno]:
                out.append("    " + raw)
            out.append(f"{body_indent}else:")
            out.append(f'{body_indent}    tensors["{spec.tmp_name}"] = {rc_var}[0][{loop_var}]')
            continue

        matched_add = _match_add_chip_tensor_arg(stmt)
        if matched_add is not None:
            call_node, key = matched_add
            arg0 = ast.unparse(call_node.args[0])
            arg1_orig = ast.unparse(call_node.args[1])
            arg1 = worker_local if arg1_orig == f"{orch_code}._worker" else arg1_orig
            rest = [ast.unparse(a) for a in call_node.args[3:]]
            if key is not None and key in slices_by_tmp:
                spec = slices_by_tmp[key]
                if spec.inline_only:
                    rc_w = f"__rc_w_{batch_idx}_{spec.tmp_name}"
                    arg2 = f"({rc_w}[{loop_var}] if {rc_w} is not None else {spec.rhs_code})"
                else:
                    rc_var = f"__rc_{batch_idx}_{spec.tmp_name}"
                    arg2 = f'({rc_var}[1][{loop_var}] if {rc_var} is not None else tensors["{key}"])'
            elif key is not None and key in invariant_var_by_key:
                arg2 = invariant_var_by_key[key]
            else:
                arg2 = ast.unparse(call_node.args[2])
            out.append(f"{body_indent}add_chip_tensor_arg({arg0}, {arg1}, {arg2}, {', '.join(rest)})")
            continue

        out.extend(lines[stmt.lineno - 1 : stmt.end_lineno])

    out.append(f"{body_indent}{args_list_local}.append({ta_code})")
    out.append(f"{body_indent}{workers_list_local}.append({worker_code})")
    if ccu_is_per_rank and ccu_kw is not None:
        out.append(f"{body_indent}{ccu_map_local}[{worker_code}] = {ast.unparse(ccu_kw.value)}")

    if ccu_is_per_rank:
        ccu_suffix = f", ccu_bindings={ccu_map_local}"
    elif ccu_kw is not None:
        ccu_suffix = f", ccu_bindings={ast.unparse(ccu_kw.value)}"
    else:
        ccu_suffix = ""
    out.append(
        f"{indent}_eval_submit_chip_group("
        f"{orch_code}, {callee_local}, {args_list_local}, {config_code}, {workers_list_local}{ccu_suffix})"
    )
    return out, {
        "hoisted_rank_columns": len(slices_by_stmt),
        "inlined_rank_columns": sum(1 for s in slices_by_stmt.values() if s.inline_only),
        "hoisted_invariant_tensors": len(invariant_keys_order),
        "batched_dispatches": 1,
    }


# Newer PyPTO pre-binds the tensor descriptors and generates its own
# _submit_chip helper. Let that helper compute each rank's Calendar key.
# Simpler snapshots one CallConfig for the group, so the group key must
# distinguish changes in *any* rank's scheduling inputs.
_BOUND_GROUP = """
class _EvalRankGroup:
    def __init__(self, config):
        self.config = config
        self.tasks = []
        self.keys = []

    def submit_next_level(self, chip, args, config, *, worker):
        if config is not self.config or worker != len(self.tasks):
            raise ValueError("Inconsistent group config or worker order")
        if self.tasks and chip is not self.chip:
            raise ValueError("Mixed CHIP callables in rank loop")
        self.chip = chip
        self.tasks.append(args)
        self.keys.append(config.outer_calendar_hash)

    def publish(self, orch, world_size):
        from hashlib import blake2b

        if len(self.tasks) != world_size or not self.tasks:
            raise ValueError("Incomplete rank group")
        seed = self.config.outer_calendar_hash
        bucket = self.keys[0]
        if any(key != bucket for key in self.keys):
            digest = blake2b(repr(tuple(self.keys)).encode("ascii"), digest_size=8).digest()
            bucket = int.from_bytes(digest, "little")
        self.config.outer_calendar_hash = bucket
        try:
            return orch.submit_next_level_group(
                self.chip, self.tasks, self.config, workers=list(range(world_size))
            )
        finally:
            self.config.outer_calendar_hash = seed
"""


def _batch_bound_entry(source: str, entry: ast.FunctionDef) -> tuple[str, dict[str, Any]]:
    """Batch exactly one argument-only rank loop with a terminal, unused submission."""
    calls = [
        node for node in ast.walk(entry)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "_submit_chip"
    ]
    invalid = {"optimized": False, "reason": "unsupported_bound_rank_loop", "loops_rewritten": 0}
    if len(calls) != 1 or "_eval_group" in source or "_EvalRankGroup" in source:
        return source, invalid
    call = calls[0]
    for loop in ast.walk(entry):
        if not (isinstance(loop, ast.For) and isinstance(loop.target, ast.Name) and not loop.orelse
                and isinstance(loop.body[-1], ast.Expr) and loop.body[-1].value is call):
            continue
        stop = _match_range_stop(loop.iter)
        if not isinstance(stop, ast.Name):
            return source, invalid
        if stop.id != "world_size":
            # A materialized pld.world_size() is emitted as a single SSA alias.
            aliases = [n for n in ast.walk(entry) if isinstance(n, ast.Assign) and len(n.targets) == 1
                       and isinstance(n.targets[0], ast.Name) and n.targets[0].id == stop.id]
            if len(aliases) != 1 or ast.unparse(aliases[0].value) != "world_size":
                return source, invalid
        if not (len(call.args) == 4 and ast.unparse(call.args[0]) == "orch"
                and ast.unparse(call.args[3]) == "config"
                and isinstance(call.args[2], ast.Name)
                and isinstance(call.args[1], ast.Subscript) and ast.unparse(call.args[1].value) == "callables"
                and isinstance(call.args[1].slice, ast.Constant)
                and [kw.arg for kw in call.keywords] in (["worker"], ["worker", "outer_calendar_hash"])
                and ast.unparse(call.keywords[0].value) == loop.target.id):
            return source, invalid
        task = call.args[2].id
        if not any(ast.unparse(stmt) == f"{task} = TaskArgs()" for stmt in loop.body):
            return source, invalid
        if _contains_other_submit(loop.body[:-1]) or any(
            isinstance(node, (ast.Break, ast.Continue, ast.Return)) for node in ast.walk(loop)
        ):
            return source, invalid
        lines = source.splitlines()
        indent = " " * loop.col_offset
        call.args[0] = ast.Name(id="_eval_group", ctx=ast.Load())
        lines[loop.end_lineno:loop.end_lineno] = [indent + "_eval_group.publish(orch, world_size)"]
        lines[call.lineno - 1:call.end_lineno] = [" " * call.col_offset + ast.unparse(call)]
        lines.insert(loop.lineno - 1, indent + "_eval_group = _EvalRankGroup(config)")
        result = OPT_MARKER + "\n" + "\n".join(lines) + "\n" + _BOUND_GROUP
        compile(result, "<bound_host_orch>", "exec")
        return result, dict(optimized=True, entry_name=entry.name, loops_rewritten=1, bound_descriptors=True)
    return source, invalid


def optimize_host_orch_source(source: str) -> tuple[str, dict[str, Any]]:
    """Rewrite generated PyPTO ``host_orch.py`` to hoist rank columns and batch group submits.

    Gracefully returns a no-op if the source is already optimized or if upstream PyPTO
    natively emits ``submit_next_level_group``.
    """
    if OPT_MARKER in source:
        return source, {
            "optimized": True, "already_optimized": True, "loops_rewritten": 0,
            "hoisted_rank_columns": 0, "inlined_rank_columns": 0, "hoisted_invariant_tensors": 0,
        }
    tree = ast.parse(source)
    entry_fn = _find_entry_function(tree)
    if entry_fn is None:
        return source, {"optimized": False, "reason": "no_entry_function", "loops_rewritten": 0}
    # The generated Calendar helper contains both submit methods. The entry
    # selects a single rank with worker= and a native group with workers=.
    if any(
        isinstance(call, ast.Call) and (
            (isinstance(call.func, ast.Attribute) and call.func.attr == "submit_next_level_group")
            or (isinstance(call.func, ast.Name) and call.func.id == "_submit_chip"
                and any(kw.arg == "workers" for kw in call.keywords))
        )
        for call in ast.walk(entry_fn)
    ):
        return source, {
            "optimized": False, "native_batched": True, "loops_rewritten": 0,
            "hoisted_rank_columns": 0, "inlined_rank_columns": 0, "hoisted_invariant_tensors": 0,
        }

    if any(isinstance(n, ast.FunctionDef) and n.name == "_submit_chip" for n in tree.body):
        return _batch_bound_entry(source, entry_fn)
    loops = _find_candidate_rank_loops(entry_fn)
    if not loops:
        return source, {"optimized": False, "reason": "no_candidate_rank_loop", "loops_rewritten": 0}

    lines = source.splitlines()
    total_stats: dict[str, Any] = {
        "optimized": True, "already_optimized": False, "entry_name": entry_fn.name,
        "loops_rewritten": 0, "hoisted_rank_columns": 0,
        "inlined_rank_columns": 0, "hoisted_invariant_tensors": 0,
    }
    replacements: list[tuple[int, int, list[str]]] = []
    for batch_idx, for_node in enumerate(loops):
        assert for_node.end_lineno is not None
        new_block, loop_stats = _render_optimized_loop(entry_fn, for_node, lines, batch_idx)
        replacements.append((for_node.lineno - 1, for_node.end_lineno, new_block))
        total_stats["loops_rewritten"] += 1
        total_stats["hoisted_rank_columns"] += loop_stats["hoisted_rank_columns"]
        total_stats["inlined_rank_columns"] += loop_stats["inlined_rank_columns"]
        total_stats["hoisted_invariant_tensors"] += loop_stats["hoisted_invariant_tensors"]

    new_lines = list(lines)
    for start_idx, end_idx, block in reversed(replacements):
        new_lines[start_idx:end_idx] = block

    insert_after = 0
    for stmt in tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)) and stmt.end_lineno is not None:
            insert_after = max(insert_after, stmt.end_lineno)
        else:
            break
    new_lines[insert_after:insert_after] = ["", *_HELPER_BLOCK.splitlines(), ""]
    new_source = OPT_MARKER + "\n" + "\n".join(new_lines) + "\n"
    compile(new_source, "<host_orch_opt>", "exec")
    return new_source, total_stats


def _sync_distributed_meta_digest(host_orch_path: Path) -> bool:
    compiled_dir = host_orch_path.parent.parent
    meta_path = compiled_dir / "distributed_meta.json"
    if not meta_path.is_file():
        return False
    raw = json.loads(meta_path.read_text(encoding="utf-8"))
    if "entry_digest" not in raw:
        return False
    try:
        from pypto.ir.compiled_program import _load_meta
        from pypto.ir.distributed_compiled_program import (
            _DISTRIBUTED_META_FILENAME,
            _EXTERNAL_META_SCHEMA,
            _META_SCHEMA,
            _host_entry_digest,
        )

        schemas = (_META_SCHEMA, _EXTERNAL_META_SCHEMA)
        if raw.get("schema") == 5:
            from pypto.ir.distributed_compiled_program import _TENSOR_ARRAY_META_SCHEMA

            schemas += (_TENSOR_ARRAY_META_SCHEMA,)
        meta = _load_meta(meta_path, filename=_DISTRIBUTED_META_FILENAME, schema=schemas)
        new_digest = _host_entry_digest(host_orch_path, meta["param_infos"])
    except Exception:
        if raw.get("schema") == 5:
            raise
        digest = hashlib.sha256(host_orch_path.read_bytes())
        digest.update(json.dumps(raw.get("params", []), sort_keys=True).encode())
        new_digest = digest.hexdigest()

    if raw.get("entry_digest") == new_digest:
        return True
    raw["entry_digest"] = new_digest
    tmp_meta = meta_path.with_suffix(".json.opt_tmp")
    tmp_meta.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")
    tmp_meta.replace(meta_path)
    return True


def optimize_host_orch_file(host_orch_path: Path | str, *, force: bool = False) -> dict[str, Any]:
    path = Path(host_orch_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"host_orch.py not found: {path}")
    orig_path = path.with_suffix(".py.orig")
    if force and orig_path.is_file():
        raw_source = orig_path.read_text(encoding="utf-8")
    else:
        raw_source = path.read_text(encoding="utf-8")
        if OPT_MARKER in raw_source:
            return {
                "path": str(path), "orig_path": str(orig_path) if orig_path.is_file() else None,
                "optimized": True, "already_optimized": True,
                "entry_digest_synced": _sync_distributed_meta_digest(path),
            }
    new_source, stats = optimize_host_orch_source(raw_source)
    if not stats.get("optimized"):
        stats["path"] = str(path)
        return stats
    if not orig_path.is_file():
        shutil.copy2(path, orig_path)
    tmp_path = path.with_suffix(".py.opt_tmp")
    tmp_path.write_text(new_source, encoding="utf-8")
    tmp_path.replace(path)
    stats["path"] = str(path)
    stats["orig_path"] = str(orig_path)
    stats["entry_digest_synced"] = _sync_distributed_meta_digest(path)
    return stats


def restore_host_orch_file(host_orch_path: Path | str) -> bool:
    """Restore ``host_orch.py`` from ``host_orch.py.orig`` and re-sync ``distributed_meta.json``."""
    path = Path(host_orch_path).resolve()
    orig_path = path.with_suffix(".py.orig")
    if not orig_path.is_file():
        return False
    shutil.copy2(orig_path, path)
    _sync_distributed_meta_digest(path)
    return True


# ---------------------------------------------------------------------------
# Offline A5 Compiler & L2 Native Prebuilder
# ---------------------------------------------------------------------------

_ARTIFACT_FORMAT = "v41_dspark_compiled_case_v3"
_BUILD_INPUTS = ("pypto_lib", "pypto", "simpler", "pto_isa", "ptoas")


_TEXT_LAYOUT = "v41_a5_text_layout_v2"
# A5 only uploads .text. Preserve the external kernels' assertion
# conditions while avoiding CANN's out-of-section printf strings.
_TEXT_ONLY_ASSERT = """#pragma once
#include <utils/debug/asc_assert.h>
#undef ascendc_assert
#define ascendc_assert(condition, ...) do { if (!(condition)) trap(); } while (0)
"""


def _text_digest(fid: int, alignment: int, binary: bytes) -> str:
    return hashlib.sha256(f"{fid}:{alignment}:".encode() + binary).hexdigest()


def _restore_kernel_layouts(record: dict, text_type: type) -> None:
    """Restore the exact ELF metadata after PyPTO has verified every payload."""
    layouts = record["runtime_config"].pop(_TEXT_LAYOUT, None)
    kernels = record["kernels"]
    if not isinstance(layouts, dict) or set(layouts) != {str(k["func_id"]) for k in kernels}:
        raise ValueError("Missing or incomplete A5 text alignment metadata. Rerun prepare.")
    for kernel in kernels:
        fid = kernel["func_id"]
        alignment, digest = layouts[str(fid)]
        binary = kernel["binary"]
        if type(alignment) is not int or digest != _text_digest(fid, alignment, binary):
            raise ValueError(f"A5 text layout mismatch for kernel {fid}. Rerun prepare.")
        # Use the same validated reconstruction as simpler_setup.scene_test_cache.
        kernel["binary"] = text_type._from_bytes(binary, alignment)


def prepare_persistent(compiled, config, **kwargs):
    """Retain worker windows across steps on both generations of PyPTO."""
    if "reset_persistent_windows" in inspect.signature(compiled.prepare).parameters:
        kwargs["reset_persistent_windows"] = False
    return compiled.prepare(config, persistent=True, **kwargs)


@contextmanager
def dispatch_calendar(worker, layout):
    """Key A5 HBG calendars by tensor layout for this worker and registered callable."""
    # Hook the last step shared by normal and two-pass profiling dispatches.
    # Older Simpler has no calendar field. PyPTO uses either None or zero
    # as the default host seed. Preserve any nonzero caller-supplied seed.
    key = int.from_bytes(hashlib.blake2b(repr(layout).encode(), digest_size=8).digest(), "little")
    submit = worker._submit_native_dispatch
    saved = vars(worker).get("_submit_native_dispatch")

    def dispatch(handle, frame, state, tensors, call_config):
        if hasattr(call_config, "outer_calendar_hash") and call_config.outer_calendar_hash in (None, 0):
            call_config.outer_calendar_hash = key
        return submit(handle, frame, state, tensors, call_config)

    worker._submit_native_dispatch = dispatch
    try:
        yield
    finally:
        if saved is None:
            del worker._submit_native_dispatch
        else:
            worker._submit_native_dispatch = saved


@contextmanager
def worker_capacity_at_init():
    """Translate the pinned compiler's L3 startup contract to simpler 376e79ae."""
    from pypto.runtime import distributed_runner
    from simpler import task_interface

    original_config = task_interface.CallConfig
    original_init = distributed_runner._init_local_worker

    class StartupConfig(original_config):
        # PyPTO populates this object before starting the worker. The AICPU
        # thread count is now selected automatically by simpler.
        def __init__(self):
            super().__init__()
            self.runtime_env = task_interface.RuntimeEnv()

    def initialize(worker, prewarm_config):
        worker.init(runtime_env=prewarm_config.runtime_env)

    try:
        task_interface.CallConfig = StartupConfig
        distributed_runner._init_local_worker = initialize
        yield
    finally:
        distributed_runner._init_local_worker = original_init
        task_interface.CallConfig = original_config


@contextmanager
def a5_text_only_assertions():
    """Keep assertion checks in the text-only A5 image on both compiler revisions."""
    from pypto.runtime import device_runner
    from scripts.v41_dspark_eval.data_io import repo_root

    original_run = device_runner.KernelCompiler._run
    original_compile = device_runner.KernelCompiler.compile_incore
    original_single = device_runner._compile_single_kernel
    patched_sources: dict[Path, str] = {}

    # PyPTO-Lib feeef1fb's MegaMoE timeout diagnostics are valid for a full
    # ELF load but place format strings in .rodata. A5's text-only loader has
    # no data segment. Temporarily remove those unreachable timeout prints in
    # the isolated compiler process and restore the checkout on exit.
    megamoe = repo_root() / "models/deepseek_v4_1_flash/kernels/megamoe.cpp"
    if ("9.3.0" in os.environ.get("ASCEND_HOME_PATH", "")
            and os.environ.get("V41_EVAL_NO_SOURCE_PATCH") != "1" and megamoe.is_file()):
        original = megamoe.read_text(encoding="utf-8")
        patched = re.sub(
            r'(__asc_(?:aicore|simt_vf)::printf\(\s*)"(?:[^"\\]|\\.)*"',
            r"\1nullptr",
            original,
        )
        patched = patched.replace(
            "__asc_aicore::printf(nullptr",
            "if constexpr (false) __asc_aicore::printf(nullptr",
        ).replace(
            "__asc_simt_vf::printf(nullptr",
            "if constexpr (false) __asc_simt_vf::printf(nullptr",
        )
        if patched != original:
            patched_sources[megamoe] = original
            megamoe.write_text(patched, encoding="utf-8")

    def run(compiler, cmd, output, label, **kwargs):
        # PyPTO uses a private temporary directory per incore compilation.
        # Keep linker GC confined to the same source files as the header.
        header = output.parent / "v41_text_assert.h"
        if compiler.platform == "a5" and label == "Incore":
            # Older CANN 9.3.0 emits assert/diagnostic strings from generated
            # AICore adapters as well as the three model-owned kernels below.
            # Keep every A5 text-only image self-contained. The header only
            # changes device-side assertions and the linker drops unused data.
            header.write_text(_TEXT_ONLY_ASSERT, encoding="utf-8")
            # CANN 9.3.0's clang frontend can crash while optimizing the
            # large DSpark metadata kernel. Keep the text-only/linker bridge
            # and lower CCE compiles to O2. The metadata kernel is still
            # unstable at O2 on this CANN release, so compile that one unit at
            # O1 while leaving all other serving and standalone kernels at O2.
            source_hint = f"{output} {' '.join(map(str, cmd))}"
            opt = "-O1" if "dspark_metadata" in source_hint else "-O2"
            cmd = [cmd[0], "-DNDEBUG", "-fdata-sections", "-ffunction-sections", "-include", str(header), *cmd[1:], opt]
        elif compiler.platform == "a5" and label == "Incore-link" and header.is_file():
            cmd = [cmd[0], "--gc-sections", *cmd[1:]]
        return original_run(compiler, cmd, output, label, **kwargs)

    def compile_incore(compiler, source, *args, **kwargs):
        try:
            return original_compile(compiler, source, *args, **kwargs)
        except ValueError as exc:
            raise ValueError(f"{exc} [A5 source: {source}]") from exc

    def compile_single(kernel, *args, **kwargs):
        try:
            return original_single(kernel, *args, **kwargs)
        except ValueError as exc:
            raise ValueError(f"{exc} [A5 source: {kernel.get('source', '<unknown>')}]") from exc

    try:
        device_runner.KernelCompiler._run = run
        device_runner.KernelCompiler.compile_incore = compile_incore
        device_runner._compile_single_kernel = compile_single
        yield
    finally:
        device_runner.KernelCompiler._run = original_run
        device_runner.KernelCompiler.compile_incore = original_compile
        device_runner._compile_single_kernel = original_single
        for source, original in patched_sources.items():
            source.write_text(original, encoding="utf-8")


@contextmanager
def a5_kernel_alignment():
    """Bridge PyPTO 0fe61b9c's bytes-only loader to simpler's aligned kernel ABI.

    The suite runs each compilation and device session in an isolated process.
    Scope the adapter to this invocation and keep both checkouts unchanged.
    """
    from pypto.runtime import _prebuilt, device_runner
    from simpler_setup.elf_parser import ExtractedText, extract_text_section

    original_extract = device_runner.extract_text_section
    original_load = device_runner._load_binary
    original_write = _prebuilt.write_chip_binaries
    original_read = _prebuilt._read_chip

    def extract(raw):
        text = extract_text_section(raw)
        if text != original_extract(raw):
            raise ValueError("PyPTO and simpler disagree on the A5 kernel text")
        return text

    def load(path):
        # The legacy stripped incore cache has no alignment. Re-extract the
        # original object on direct (non-prebuilt) execution.
        if path.suffix == ".bin" and path.name.startswith("incore_"):
            return None
        return original_load(path)

    def write(directory, platform, orchestration, kernels, orchestration_binary, runtime_name, runtime_config, **kwargs):
        if platform == "a5":
            layouts = {}
            for kernel, binary in kernels:
                if not isinstance(binary, ExtractedText):
                    raise ValueError("A5 prebuild requires the original ELF text and alignment")
                fid = kernel["func_id"]
                layouts[str(fid)] = [binary.alignment, _text_digest(fid, binary.alignment, binary)]
            runtime_config = {**runtime_config, _TEXT_LAYOUT: layouts}
        return original_write(directory, platform, orchestration, kernels, orchestration_binary,
                              runtime_name, runtime_config, **kwargs)

    def read(root, platform, validated_files):
        record = original_read(root, platform, validated_files)
        if platform == "a5":
            _restore_kernel_layouts(record, ExtractedText)
        return record

    try:
        device_runner.extract_text_section = extract
        device_runner._load_binary = load
        _prebuilt.write_chip_binaries = write
        _prebuilt._read_chip = read
        yield
    finally:
        device_runner.extract_text_section = original_extract
        device_runner._load_binary = original_load
        _prebuilt.write_chip_binaries = original_write
        _prebuilt._read_chip = original_read


def source_tree_identity(path: Path) -> str:
    """Hash model and kernel sources, including local edits and untracked files."""
    if not path.is_dir():
        raise FileNotFoundError(f"Missing source directory: {path}")
    digest = hashlib.sha256()
    for src in sorted(path.rglob("*")):
        if src.suffix in (".py", ".c", ".cc", ".cpp", ".h", ".hpp", ".inc") and src.is_file():
            digest.update(src.relative_to(path).as_posix().encode() + b"\0")
            digest.update(hashlib.sha256(src.read_bytes()).digest())
    return digest.hexdigest()


_GRAPH_CALENDAR_ABI = "a5-hbg-per-capacity-v1"


def _graph_calendars(source: str, batch: int) -> str:
    """Supply the per-graph calendar bucket for PyPTO's three-argument A5 submissions."""
    # Simpler already scopes calendars by graph function and Config. All
    # launches of this compiled program use the same per-rank capacity.
    # Leave explicit calendar keys from newer generators untouched.
    pattern = r"(\brt_submit_graph\(&pypto_graph_\w+, (params_t\d+), \2_config)\)"
    return re.sub(pattern, rf"\1, simpler::hbg::GraphSubmitOptions{{{batch}}})", source)


def _prepare_graph_calendars(directory: Path, batch: int) -> None:
    if os.getenv("V41_EVAL_VERSION_MODE") != "latest":
        return
    header = Path(os.environ["SIMPLER_ROOT"]) / "src/a5/runtime/host_build_graph/common/orchestration_api.h"
    if "calendar_graph_submit.h" not in header.read_text(encoding="utf-8"):
        return
    for path in directory.glob("next_levels/*/orchestration/*.cpp"):
        source = path.read_text(encoding="utf-8")
        updated = _graph_calendars(source, batch)
        if source != updated:
            path.write_text(updated, encoding="utf-8")
            LOG.info("COMPILE", f"{path.name} · {_GRAPH_CALENDAR_ABI} · B{batch}")


def _adapt_count_abi(source: bytes, model: bytes, *, uniform_counts: bool = False) -> bytes:
    """Keep the public HOST tensor ABI while forwarding scalar CHIP counts on newer models."""
    bodies = [node for node in ast.parse(model).body
              if isinstance(node, ast.FunctionDef) and node.name == "_decode_fwd_dspark_body"]
    if len(bodies) != 1:
        raise ValueError("Expected exactly one DSpark inline body")
    params = bodies[0].args.args
    names = [param.arg for param in params]
    start = names.index("shared_w3_scale") + 1
    counts = params[start:names.index("final_norm_weight")]
    if [p.arg for p in counts] == ["moe_num_tokens", "attention_num_tokens"]:
        return source
    if ([p.arg for p in counts] != ["local_moe_tokens", "attention_count", "group_rows"]
            or any(ast.unparse(p.annotation) != "pl.Scalar[pl.INT32]" for p in counts)):
        raise ValueError("Unknown DSpark token-count ABI")

    # Perf replay checks that the two count vectors are uniform before
    # dispatch. Read them once before SPMD so all members share a bucket.
    loop = "    for rank in pl.range(pld.world_size()):"
    launch = "        l2_decode_fwd_dspark_eval("
    if uniform_counts:
        scalar_edit = (loop, """    local_moe_tokens = pl.read(moe_num_tokens, [0])
    attention_count = pl.read(attention_num_tokens, [0])
    group_rows = pl.max(1, attention_count)
    bucket = pl.cast(attention_count, pl.INT64) * (PADDED_ROWS + 1) + local_moe_tokens
    bucket = bucket * (PADDED_ROWS + 1) + group_rows
    bucket = bucket * (DECODE_BATCH + 1) + DECODE_BATCH
""" + loop)
    else:
        scalar_edit = (launch, """        local_moe_tokens = pl.read(moe_num_tokens, [rank])
        attention_count = pl.read(attention_num_tokens, [rank])
        group_rows = pl.max(1, attention_count)
        if LM_HEAD_TP_SIZE > 1:
            tp_base = rank // LM_HEAD_TP_SIZE * LM_HEAD_TP_SIZE
            for peer in pl.unroll(LM_HEAD_TP_SIZE):
                group_rows = pl.max(group_rows, pl.read(attention_num_tokens, [tp_base + peer]))
        bucket = pl.cast(attention_count, pl.INT64) * (PADDED_ROWS + 1) + local_moe_tokens
        bucket = bucket * (PADDED_ROWS + 1) + group_rows
        bucket = bucket * (DECODE_BATCH + 1) + DECODE_BATCH
""" + launch)
    edits = (
        ("    moe_num_tokens: pl.Tensor[[EP_SIZE], pl.INT32],\n"
         "    attention_num_tokens: pl.Tensor[[EP_SIZE], pl.INT32],",
         "    local_moe_tokens: pl.Scalar[pl.INT32],\n"
         "    attention_count: pl.Scalar[pl.INT32],\n"
         "    group_rows: pl.Scalar[pl.INT32],"),
        ("        moe_num_tokens, attention_num_tokens, final_norm_weight, lm_head_weight,",
         "        local_moe_tokens, attention_count, group_rows, final_norm_weight, lm_head_weight,"),
        scalar_edit,
        ("shared_w3_scale[rank], moe_num_tokens,\n"
         "            attention_num_tokens, final_norm_weight[rank], lm_head_weight[rank],",
         "shared_w3_scale[rank],\n"
         "            local_moe_tokens, attention_count, group_rows, final_norm_weight[rank], lm_head_weight[rank],"),
        ("            device=rank,", "            worker=rank, outer_calendar_hash=bucket,"),
    )
    text = source.decode()
    for index, (before, after) in enumerate(edits):
        # L3 retains the original pair of tensor arguments.
        if text.count(before) != (2 if index == 0 else 1):
            raise ValueError("Unexpected DSpark wrapper for scalar counts")
        text = text.replace(before, after, 1)
    return text.encode()


def _adapt_engram_entry(source: bytes, model: bytes) -> bytes:
    """Match the two evaluation signatures to the model's distributed Engram windows."""
    body, = [node for node in ast.parse(model).body
             if isinstance(node, ast.FunctionDef) and node.name == "_decode_fwd_dspark_body"]
    windows = [param.arg for param in body.args.args
               if param.arg.startswith("engram_") and ast.unparse(param.annotation) == "pld.DistributedTensor"]
    if windows == ["engram_scales", "engram_payload"]:
        return source
    if windows != ["engram_payload"] or b"TARGET_FWD_ENGRAM_ROW_BYTES" not in model:
        raise ValueError(f"Unknown distributed Engram ABI: {windows}")
    decl = b"    engram_scales: pld.DistributedTensor[[2 * TARGET_FWD_ENGRAM_SHARD_ROWS, 8], pl.UINT8],\n"
    width = b"engram_payload: pld.DistributedTensor[[2 * TARGET_FWD_ENGRAM_SHARD_ROWS, 256],"
    if source.count(decl) != 2 or source.count(width) != 2 or source.count(b"engram_scales, engram_payload,") != 2:
        raise ValueError("Unexpected DSpark Engram entry")
    source = source.replace(decl, b"").replace(b"engram_scales, engram_payload,", b"engram_payload,")
    return source.replace(width, width.replace(b"256", str(ENGRAM_ROW_BYTES).encode()))


def _entry_source(*, uniform_counts: bool = False, capture_state: bool = False) -> bytes:
    """Specialize the driver's draft output to its allocated capacity in tracking builds."""
    source = Path(__file__).with_name("entries.py").read_bytes()
    from scripts.v41_dspark_eval.data_io import repo_root

    model = repo_root() / "models/deepseek_v4_1_flash/decode_fwd_dspark.py"
    model_source = model.read_bytes()
    # PyPTO-Lib feeef1fb keeps the native DSpark graph and exposes the
    # pre-EPLB l2/l3 entries, while PR2198's wrapper targets the newer
    # _decode_fwd_dspark_body ABI. Reuse the existing AST adapter for this
    # older model interface in both fixed and tracking version modes.
    if b"def _decode_fwd_dspark_body(" not in model_source:
        from scripts.v41_dspark_eval.native_entry import specialize

        return specialize(model_source, source, HOST_STEP_INPUT_NAMES | HOST_STEP_OUTPUT_NAMES,
                          uniform_counts=uniform_counts, capture_state=capture_state)
    if os.getenv("V41_EVAL_VERSION_MODE") != "latest":
        return source
    # _resolve_concrete_shapes always allocates the full compiled batch.
    # A dynamic dim inside the Markov reshape fails PyPTO's InitMemRef
    # return contract. Specialize both signatures and drop only this binding.
    dim = b"DRAFT_B_DYN, DRAFT_DSPARK_QUERY_WIDTH"
    bind = b"    draft_head_hidden.bind_dynamic(1, DRAFT_B_DYN)\n"
    if source.count(dim) != 2 or source.count(bind) != 1:
        raise ValueError("Unexpected DSpark draft output signature")
    source = source.replace(dim, b"DECODE_BATCH, DRAFT_DSPARK_QUERY_WIDTH").replace(bind, b"")
    source = _adapt_engram_entry(source, model_source)
    return _adapt_count_abi(source, model_source, uniform_counts=uniform_counts)


def _compile_entries(artifact_dir: Path, *, uniform_counts: bool = False, capture_state: bool = False):
    if os.getenv("V41_EVAL_VERSION_MODE") != "latest":
        source = _entry_source(uniform_counts=uniform_counts, capture_state=capture_state)
        # Keep the historic import path for the unchanged model ABI. The
        # adapted source must be loaded from the artifact directory so its
        # AST-specialized signature is what PyPTO inspects.
        if source == Path(__file__).with_name("entries.py").read_bytes():
            from scripts.v41_dspark_eval import entries

            return entries
        path = artifact_dir / "capacity_entry.py"
        path.write_bytes(source)
        spec = importlib.util.spec_from_file_location("v41_capacity_entry", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module
    # PyPTO inspects Python source during compilation. Keep the exact driver
    # entry with the artifact and bind its bytes into the build identity.
    path = artifact_dir / "capacity_entry.py"
    path.write_bytes(_entry_source(uniform_counts=uniform_counts, capture_state=capture_state))
    spec = importlib.util.spec_from_file_location("v41_capacity_entry", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def suite_build_identity(*, portable: bool = False) -> str:
    """Bind cached programs to the model, entry, and effective A5 build tools."""
    root = bootstrap_python_paths()
    from pypto.jit._toolchain import capture_toolchain

    tools = capture_toolchain("a5", "host_build_graph")
    if not tools.usable:
        raise RuntimeError(f"Cannot verify A5 toolchain for artifact reuse: {tools.failures}")
    tool_id = tools.digest
    if portable:
        # Native READY packages contain no JIT work. The compiler and runtime
        # checkout paths can differ. Keep their source hashes and exact pins,
        # the A5 tools, interpreter ABI and the model/entry inputs below.
        import pypto
        import simpler
        import simpler_setup

        from scripts.v41_dspark_eval.versions import pinned_sources

        tool_id = (
            pinned_sources(*_BUILD_INPUTS), tools.schema, tools.pto_isa, tools.ptoas, tools.device_toolchain,
            sys.implementation.cache_tag, os.uname().machine, torch.__version__,
            *(source_tree_identity(Path(pkg.__file__).resolve().parent) for pkg in (pypto, simpler, simpler_setup)),
        )
    inputs = (
        source_tree_identity(root / "models/deepseek_v4_1_flash"),
        hashlib.sha256(_entry_source()).hexdigest(),
        OPT_MARKER,
        _TEXT_LAYOUT,
        _TEXT_ONLY_ASSERT,
        tool_id,
    )
    if os.getenv("V41_EVAL_VERSION_MODE") == "latest":
        inputs += (
            _GRAPH_CALENDAR_ABI, GROUP_REWRITE_VERSION,
            hashlib.sha256(_entry_source(uniform_counts=True)).hexdigest(),
            hashlib.sha256(Path(__file__).with_name("resident_abi.py").read_bytes()).hexdigest(),
        )
        if bridge := calendar_compat.identity():
            inputs += (bridge,)
    return hashlib.sha256(json.dumps(inputs).encode()).hexdigest()


def _capture_accuracy_state(cfg: EvalCaseConfig) -> bool:
    return (os.getenv("V41_EVAL_VERSION_MODE") == "latest" and cfg.ep_mode == 8
            and not cfg.accept_control and not cfg.eplb and cfg.routing_mode == "real")


def _case_build_identity(cfg: EvalCaseConfig) -> str:
    base = suite_build_identity()
    if _capture_accuracy_state(cfg):
        # Do not invalidate the independent performance kernels or Serving build.
        return hashlib.sha256(base.encode() + _entry_source(capture_state=True)).hexdigest()
    return base


def _entry_name(cfg: EvalCaseConfig) -> str:
    return "l3_decode_fwd_dspark_eval" if cfg.eplb or cfg.accept_control else "l3_decode_fwd_dspark"


def validate_artifact(
    artifact_dir: Path,
    cfg: EvalCaseConfig,
    *,
    prebuild_l2: bool | None = None,
    optimize_host_orch: bool | None = None,
) -> dict[str, Any]:
    """Check the compiled ABI and program identity before reuse or loading."""
    artifact_dir = Path(artifact_dir).resolve()
    try:
        ready = (artifact_dir / "ready.txt").read_text(encoding="utf-8").strip()
        manifest = load_json(artifact_dir / "manifest.json")
    except (OSError, ValueError) as exc:
        raise ValueError(f"Incomplete artifact at {artifact_dir}: {exc}") from exc
    if ready != f"OK {cfg.artifact_case_key}" or not isinstance(manifest, dict):
        raise ValueError(f"Invalid artifact marker or manifest at {artifact_dir}")

    # GB8 and GB16 deliberately use the same two-slot program.
    compiled_cfg = replace(cfg, global_batch=cfg.compiled_per_rank_batch * WORLD_SIZE)
    expected = {
        "format": _ARTIFACT_FORMAT,
        "entry_name": _entry_name(cfg),
        "config": compiled_cfg.to_dict(),
    }
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError(f"Artifact {key} mismatch at {artifact_dir}")
    for key, requested in (("l2_prebuilt", prebuild_l2), ("optimize_host_orch", optimize_host_orch)):
        if not isinstance(manifest.get(key), bool) or (requested is not None and manifest[key] != requested):
            raise ValueError(f"Artifact {key} mismatch at {artifact_dir}")
    from scripts.v41_dspark_eval.versions import compatible_sources

    if not compatible_sources(manifest.get("build_pins"), *_BUILD_INPUTS):
        raise ValueError(f"Build revisions changed at {artifact_dir}. Run prepare with the requested pins.")
    if manifest.get("build_identity") != _case_build_identity(cfg):
        raise ValueError(f"Model, entry or toolchain changed since compilation at {artifact_dir}")
    names, metadata = manifest.get("param_names"), manifest.get("param_meta")
    if (
        not isinstance(names, list) or not names or not isinstance(metadata, list)
        or any(not isinstance(item, dict) for item in metadata)
        or [item.get("name") for item in metadata] != names
    ):
        raise ValueError(f"Inconsistent argument metadata at {artifact_dir}")
    # Verify the actual external window ABI as well as the case key. Neither
    # shape can be inferred from the checkpoint's per-head vocabulary size.
    by_name = {item["name"]: item for item in metadata}
    windows = {"engram_payload": ENGRAM_HEAD_DIM, "engram_scales": ENGRAM_SCALE_DIM}
    if b"engram_scales:" not in _entry_source():
        if "engram_scales" in by_name:
            raise ValueError(f"Stale split Engram windows at {artifact_dir}")
        windows = {"engram_payload": ENGRAM_ROW_BYTES}
    for name, width in windows.items():
        meta = by_name.get(name, {})
        if meta.get("shape") != [len(ENGRAM_LAYER_ROWS) * cfg.engram_shard_rows, width] or meta.get("dtype") != "uint8":
            raise ValueError(f"Incorrect full Engram window for {name} at {artifact_dir}. Rerun prepare.")
    batch = cfg.compiled_per_rank_batch
    pool_rows = max(MIN_MTP_SLOTS, batch + 1) * DSPARK_SPEC_TOKENS
    state_abi = {
        "slot_ids": ([WORLD_SIZE, batch], "int32"),
        "generations": ([WORLD_SIZE, batch], "int32"),
        "state_tokens": ([WORLD_SIZE, batch, DECODE_SEQ], "int64"),
        "state_meta": ([WORLD_SIZE, batch, 16], "int32"),
        "accepted_ids": ([WORLD_SIZE, batch, DECODE_SEQ], "int32"),
        "accepted_counts": ([WORLD_SIZE, batch], "int32"),
        "active_widths": ([WORLD_SIZE, batch], "int32"),
        "mtp_token_ids_pool": ([WORLD_SIZE, pool_rows], "int32"),
        "mtp_confidence_pool": ([WORLD_SIZE, pool_rows], "fp32"),
        "mtp_logprobs_index_pool": ([WORLD_SIZE, pool_rows, 1024], "int32"),
        "mtp_logprobs_pool": ([WORLD_SIZE, pool_rows, 1024], "fp32"),
    }
    if cfg.accept_control:
        state_abi["forced_accept_counts"] = ([WORLD_SIZE, batch], "int32")
    for name, (shape, dtype) in state_abi.items():
        meta = by_name.get(name, {})
        if meta.get("shape") != shape or meta.get("dtype") != dtype:
            raise ValueError(f"Expected native {name} {dtype} {shape} at {artifact_dir}. Rerun prepare.")
    compiled = artifact_dir / "compiled"
    chip = "next_levels/" + _entry_name(cfg).replace("l3_", "l2_", 1)
    required = ["distributed_meta.json", "orchestration/host_orch.py", f"{chip}/kernel_config.py"]
    if manifest["l2_prebuilt"]:
        required.extend(("binary_manifest.json", f"{chip}/binary_manifest.json"))
    if any(not (compiled / file).is_file() for file in required):
        raise ValueError(f"Incomplete compiled program at {compiled}")
    return manifest


def compile_single_in_process(
    cfg: EvalCaseConfig,
    artifact_dir: Path,
    *,
    prebuild_l2: bool = True,
    optimize_host_orch: bool = True,
) -> None:
    """Compile one EvalCaseConfig in a clean subprocess (model shapes freeze at import time)."""
    from scripts.v41_dspark_eval.versions import active_versions
    t0 = time.perf_counter()
    artifact_dir = Path(artifact_dir).resolve()
    artifact_dir.mkdir(parents=True, exist_ok=True)
    (artifact_dir / "ready.txt").unlink(missing_ok=True)
    cfg = replace(cfg, global_batch=cfg.compiled_per_rank_batch * WORLD_SIZE)
    for key in ("PYPTO_V41_EPLB", "PYPTO_V41_ACCEPT_CONTROL", "PYPTO_V41_DECODE_BATCH"):
        os.environ.pop(key, None)
    sys.argv = cfg.build_model_argv("v41_dspark_eval")
    build_identity = _case_build_identity(cfg)
    compiled_dir = artifact_dir / "compiled"
    if compiled_dir.exists():
        shutil.rmtree(compiled_dir)
    compiled_dir.mkdir(parents=True, exist_ok=True)

    from engram import engram_projection_codegen
    from pypto.ir import DistributedConfig
    from pypto.pypto_core import passes
    from pypto.runtime import RunConfig

    eval_mod = _compile_entries(artifact_dir, uniform_counts=cfg.accept_control, capture_state=_capture_accuracy_state(cfg))
    entry = eval_mod.select_dspark_entry()
    if os.getenv("V41_EVAL_VERSION_MODE") == "latest" and not getattr(eval_mod, "NATIVE_ARRAYS", False):
        from scripts.v41_dspark_eval.resident_abi import as_rank_arrays

        entry = as_rank_arrays(entry, HOST_STEP_INPUT_NAMES | HOST_STEP_OUTPUT_NAMES, group=cfg.accept_control)
    if (
        entry.__name__ != _entry_name(cfg)
        or eval_mod.EPLB_ENABLED != cfg.eplb
        or eval_mod.ACCEPT_CONTROL_ENABLED != cfg.accept_control
        or eval_mod.DECODE_BATCH != cfg.compiled_per_rank_batch
    ):
        raise RuntimeError(f"Imported DSpark entry does not match {cfg.artifact_case_key}")
    LOG.info(
        "COMPILE",
        LOG.text(
            f"[1/3] PyPTO JIT 与 PTOAS 生成代码  |  {cfg.artifact_case_key}  |  入口 {entry.__name__}  |  "
            f"每卡批量 {eval_mod.DECODE_BATCH}  |  目标模型 {eval_mod.TARGET_FWD_N_EXPERTS}/{eval_mod.TARGET_FWD_N_LOCAL_EXPERTS}  |  "
            f"草稿模型 {eval_mod.DRAFT_N_EXPERTS}/{eval_mod.DRAFT_N_LOCAL_EXPERTS}  |  "
            f"EPLB {'开启' if eval_mod.EPLB_ENABLED else '关闭'}  |  接受率控制{'开启' if eval_mod.ACCEPT_CONTROL_ENABLED else '关闭'}",
            f"[1/3] PyPTO JIT + PTOAS codegen: case={cfg.artifact_case_key} | entry={entry.__name__} | "
            f"DECODE_BATCH={eval_mod.DECODE_BATCH} | target={eval_mod.TARGET_FWD_N_EXPERTS}/{eval_mod.TARGET_FWD_N_LOCAL_EXPERTS} | "
            f"draft={eval_mod.DRAFT_N_EXPERTS}/{eval_mod.DRAFT_N_LOCAL_EXPERTS} | "
            f"EPLB={eval_mod.EPLB_ENABLED} | ACCEPT_CTRL={eval_mod.ACCEPT_CONTROL_ENABLED}",
        ),
    )

    with engram_projection_codegen():
        run_cfg = RunConfig(
            platform="a5",
            codegen_only=True,
            save_kernels=True,
            save_kernels_dir=str(compiled_dir),
            enable_chip_swimlane=cfg.enable_chip_swimlane,
            distributed_config=DistributedConfig(
                device_ids=list(range(WORLD_SIZE)),
                runtime="host_build_graph",
                num_sub_workers=0,
            ),
            ring_heap=cfg.ring_heap_bytes(),
            ring_dep_pool=131072,
        )
        runtime_kind = passes.runtime_kind_from_name("host_build_graph")
        with passes.PassContext(
            [],
            runtime=runtime_kind,
            verification_level=passes.get_default_verification_level(),
            diagnostic_phase=passes.get_default_diagnostic_phase(),
        ):
            compiled = entry.compile(config=run_cfg)

    actual_dir = Path(getattr(compiled, "output_dir", None) or compiled_dir).resolve()
    if actual_dir != compiled_dir:
        shutil.copytree(actual_dir, compiled_dir, dirs_exist_ok=True)
        actual_dir = compiled_dir
    LOG.info("COMPILE", LOG.text(
        f"[1/3] 代码生成完成，用时 {fmt_duration(time.perf_counter() - t0)}  ·  {actual_dir}",
        f"[1/3] Codegen finished in {fmt_duration(time.perf_counter() - t0)} -> {actual_dir}",
    ))

    _finish_compilation(cfg, artifact_dir, entry, compiled, build_identity, t0,
                        prebuild_l2=prebuild_l2, optimize_host_orch=optimize_host_orch)


def _session_shape(info) -> tuple[int, ...]:
    """The manifest and device allocation use the full shape including the shard count."""
    shape = tuple(int(dim) for dim in info.shape)
    extent = getattr(info, "array_extent", None)
    if extent is None:
        return shape
    if extent != WORLD_SIZE:
        raise ValueError(f"Expected {WORLD_SIZE} shards for {info.name}, got {extent}")
    return (extent, *shape)


def _workaround_cann93_dspark_metadata(compiled_dir: Path) -> None:
    """Keep CANN 9.3.0 bisheng from crashing while optimizing metadata kernels.

    The feeef1fb model emits a large ``dspark_metadata`` AIV kernel.  CANN
    9.3.0's frontend exits with SIGSEGV at ``-O3`` for this one generated
    function, while the same code compiles and links with optimization disabled
    for the function.  The attribute is scoped to the generated function and
    is applied only with the requested CANN 9.3.0 toolchain.
    """
    cann_root = os.environ.get("ASCEND_HOME_PATH", "")
    if "9.3.0" not in cann_root:
        return
    marker = "static __aicore__ void dspark_metadata("
    replacement = "static __aicore__ __attribute__((optnone)) void dspark_metadata("
    for source in compiled_dir.rglob("dspark_metadata.cpp"):
        text = source.read_text(encoding="utf-8")
        if marker not in text or replacement in text:
            continue
        source.write_text(text.replace(marker, replacement, 1), encoding="utf-8")


@contextmanager
def _cann93_prebuild_compat():
    """Use a discard-only linker script for the patched metadata kernel."""
    if "9.3.0" not in os.environ.get("ASCEND_HOME_PATH", ""):
        yield
        return

    import pypto.runtime.device_runner as device_runner

    original_compiler = device_runner.KernelCompiler

    class _CompatKernelCompiler(original_compiler):
        def compile_incore(self, source_path, *args, **kwargs):
            if not str(source_path).endswith("/dspark_metadata.cpp") or kwargs.get("text_only", False):
                return super().compile_incore(source_path, *args, **kwargs)

            original_token = self.sdk.incore_compile_cache_token

            def compatible_token(core_type):
                token = dict(original_token(core_type))
                if core_type == "aiv":
                    linker = dict(token["linker"])
                    linker["flags"] = [*linker["flags"], "--gc-sections"]
                    script = str(linker["script"]).rstrip()
                    if script.endswith("}"):
                        script = script[:-1] + " /DISCARD/ : { *(.data*) *(.bss*) *(.rodata*) *(.srodata*) } }"
                    linker["script"] = script
                    token["linker"] = linker
                return token

            self.sdk.incore_compile_cache_token = compatible_token
            try:
                return super().compile_incore(source_path, *args, **kwargs)
            finally:
                self.sdk.incore_compile_cache_token = original_token

    device_runner.KernelCompiler = _CompatKernelCompiler
    try:
        yield
    finally:
        device_runner.KernelCompiler = original_compiler


def _finish_compilation(cfg, artifact_dir, entry, compiled, build_identity, t0, *, prebuild_l2, optimize_host_orch):
    """Build the generated A5 program and publish it after checking the inputs."""
    actual_dir = artifact_dir / "compiled"
    _prepare_graph_calendars(actual_dir, cfg.compiled_per_rank_batch)
    _workaround_cann93_dspark_metadata(actual_dir)
    if calendar_compat.prepare(actual_dir, cfg):
        if not _sync_distributed_meta_digest(actual_dir / "orchestration/host_orch.py"):
            raise ValueError("Missing distributed signature after Calendar migration")
    l2_prebuilt = False
    if prebuild_l2:
        t_l2 = time.perf_counter()
        LOG.info("COMPILE", LOG.text(
            "[2/3] 在 CPU 上预编译 A5 L2 原生 CCE 程序…",
            "[2/3] Prebuilding A5 L2 native CCE binaries on CPU...",
        ))
        from pypto.runtime._prebuilt import BuildKind, prepare_prebuilt

        with _cann93_prebuild_compat():
            prepare_prebuilt(actual_dir, "a5", BuildKind.DISTRIBUTED)
        l2_prebuilt = True
        LOG.info("COMPILE", LOG.text(
            f"[2/3] 分布式程序预编译完成，用时 {fmt_duration(time.perf_counter() - t_l2)}。",
            f"[2/3] Prebuilt distributed READY binaries in {fmt_duration(time.perf_counter() - t_l2)}",
        ))

    host_orch_opt_stats: dict[str, Any] = {"optimized": False}
    if optimize_host_orch and os.getenv("V41_EVAL_VERSION_MODE") != "latest":
        host_orch_path = actual_dir / "orchestration" / "host_orch.py"
        host_orch_opt_stats = optimize_host_orch_file(host_orch_path)
        LOG.info(
            "COMPILE",
            LOG.text(
                f"[3/3] 主机编排优化{'完成' if host_orch_opt_stats.get('optimized') else '跳过'}  |  "
                f"提取 {host_orch_opt_stats.get('hoisted_rank_columns', 0)} 列分卡参数、"
                f"{host_orch_opt_stats.get('hoisted_invariant_tensors', 0)} 个不变张量，"
                f"改写 {host_orch_opt_stats.get('loops_rewritten', 0)} 个调度循环。",
                f"[3/3] host_orch_opt: optimized={host_orch_opt_stats.get('optimized')} "
                f"rank_cols={host_orch_opt_stats.get('hoisted_rank_columns', 0)} "
                f"inv_tensors={host_orch_opt_stats.get('hoisted_invariant_tensors', 0)} "
                f"batched_loops={host_orch_opt_stats.get('loops_rewritten', 0)}",
            ),
        )

    infos, _, _ = compiled._get_metadata()
    param_meta = [
        {"name": name, "shape": list(_session_shape(info)), "dtype": str(info.dtype)}
        for name, info in zip(entry.param_names, infos, strict=True)
    ]
    from scripts.v41_dspark_eval.versions import pinned_sources

    manifest = {
        "format": _ARTIFACT_FORMAT,
        "build_pins": pinned_sources(*_BUILD_INPUTS),
        "build_identity": build_identity,
        "optimize_host_orch": optimize_host_orch,
        "config": cfg.to_dict(),
        "entry_name": entry.__name__,
        "compiled_dir": "compiled",
        "param_names": list(entry.param_names),
        "param_meta": param_meta,
        "l2_prebuilt": l2_prebuilt,
        "host_orch_opt": host_orch_opt_stats,
        "compile_sec": round(time.perf_counter() - t0, 2),
    }
    if build_identity != _case_build_identity(cfg):
        raise RuntimeError("DSpark model or build inputs changed during compilation. Re-run prepare.")
    save_json(artifact_dir / "manifest.json", manifest)
    (artifact_dir / "ready.txt").write_text(f"OK {cfg.artifact_case_key}\n", encoding="utf-8")
    LOG.info("COMPILE", LOG.text(
        f"编译产物就绪，总用时 {fmt_duration(time.perf_counter() - t0)}  ·  {artifact_dir}",
        f"Artifact READY: {artifact_dir} (total {fmt_duration(time.perf_counter() - t0)})",
    ))


def import_site_program(artifact: Path, cfg: EvalCaseConfig, *, optimize_host_orch: bool | None) -> None:
    """Install an authenticated, fully prebuilt program in an empty private case directory."""
    revision = public_cache.model_revision()
    if not revision or artifact.exists():
        return
    key = cfg.artifact_case_key
    release = public_cache.catalog()["programs"].get(revision, {})
    checksum = release.get("archives", {}).get(key)
    if not checksum:
        return
    archive = public_cache.ROOT / "artifacts" / revision / (key + ".zip")
    if not archive.is_file() or release["identity"] != suite_build_identity(portable=True):
        return
    public_cache.private_output(artifact)
    try:
        data = archive.read_bytes()
        if hashlib.sha256(data).hexdigest() != checksum:
            raise ValueError(f"SHA-256 mismatch for {archive}")
        artifact.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=artifact.parent) as tmp:
            stage = Path(tmp) / key
            with zipfile.ZipFile(io.BytesIO(data)) as bundle:
                bundle.extractall(stage)
            manifest = load_json(stage / "manifest.json")
            manifest["site_archive_sha256"] = checksum
            manifest["producer_build_identity"] = manifest["build_identity"]
            manifest["build_identity"] = suite_build_identity()
            save_json(stage / "manifest.json", manifest)
            validate_artifact(stage, cfg, prebuild_l2=True, optimize_host_orch=optimize_host_orch)
            stage.rename(artifact)
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        LOG.info("COMPILE", LOG.text("跳过公共编译缓存  ", "Skipping site program  ") + str(exc))
        return
    LOG.info("COMPILE", LOG.text("复用公共编译产物  ", "Using site program  ") + str(archive))


def compile_case_subprocess(
    cfg: EvalCaseConfig,
    artifacts_root: Path,
    *,
    force: bool = False,
    prebuild_l2: bool = True,
    optimize_host_orch: bool = True,
) -> Path:
    """Compile one EvalCaseConfig in a fresh subprocess and return its artifact directory."""
    from scripts.v41_dspark_eval.versions import active_versions
    artifact_dir = Path(artifacts_root).resolve() / cfg.artifact_case_key
    options = {"prebuild_l2": prebuild_l2, "optimize_host_orch": optimize_host_orch}
    if (artifact_dir / "ready.txt").is_file() and not force:
        try:
            validate_artifact(artifact_dir, cfg, **options)
        except ValueError as exc:
            LOG.info("COMPILE", LOG.text(
                f"缓存已失效，开始重新编译。{exc}",
                f"Recompiling stale artifact: {exc}",
            ))
        else:
            LOG.info("COMPILE", LOG.text(
                f"复用编译产物  {cfg.artifact_case_key}",
                f"Cache hit: reusing compiled artifact {cfg.artifact_case_key}",
            ))
            return artifact_dir

    eval_cli = Path(__file__).resolve().parent / "eval.py"
    compiled_gb = cfg.compiled_per_rank_batch * WORLD_SIZE
    cmd = [
        sys.executable,
        str(eval_cli),
        "_compile_worker",
        "--artifacts-root", str(Path(artifacts_root).resolve()),
        "--ep-mode", str(cfg.ep_mode),
        "--eplb" if cfg.eplb else "--no-eplb",
        "--global-batch", str(compiled_gb),
        "--routing-mode", cfg.routing_mode,
        "--accept-control" if cfg.accept_control else "--no-accept-control",
        "--lm-head-tp", str(cfg.lm_head_tp),
        "--weight-bank-size", str(cfg.weight_bank_size),
        "--draft-weight-bank-size", str(cfg.draft_weight_bank_size),
        "--engram-mode", cfg.engram_mode,
        "--packed-routed-weights" if cfg.packed_routed_weights else "--no-packed-routed-weights",
        "--enable-chip-swimlane", str(cfg.enable_chip_swimlane),
        "--eplb-max-replicas", str(cfg.eplb_max_replicas),
        "--prebuild-l2" if prebuild_l2 else "--no-prebuild-l2",
        "--optimize-host-orch" if optimize_host_orch else "--no-optimize-host-orch",
    ]
    # The isolated worker has no config path. Pass the already verified source
    # selection explicitly so it cannot fall back to an editable checkout
    # discovered through site-packages or the parent shell.
    resolved = active_versions()
    if resolved:
        cmd.extend(["--version-mode", os.environ.get("V41_EVAL_VERSION_MODE", "fixed")])
        for key, flag in (
            ("pypto_lib", "--pypto-lib-commit"),
            ("pypto", "--pypto-commit"),
            ("simpler", "--simpler-commit"),
            ("pypto_serving", "--pypto-serving-commit"),
            ("pto_isa", "--pto-isa-commit"),
        ):
            value = resolved.get(key, {}).get("requested")
            if value:
                cmd.extend([flag, value])
        ptoas = resolved.get("ptoas", {}).get("requested")
        if ptoas:
            cmd.extend(["--ptoas-version", ptoas])
        for env_name, flag in (
            ("V41_EVAL_LIB_ROOT", "--lib-dir"),
            ("PYPTO_SRC", "--pypto-src"),
            ("SIMPLER_ROOT", "--simpler-root"),
            ("PYPTO_SERVING", "--serving-dir"),
            ("PTOAS_ROOT", "--ptoas-root"),
        ):
            value = os.environ.get(env_name)
            if value:
                cmd.extend([flag, value])
    artifact_dir.mkdir(parents=True, exist_ok=True)
    (artifact_dir / "compile_command.txt").write_text(shlex.join(cmd) + "\n", encoding="utf-8")
    log_path = artifact_dir / "compile.log"
    t0 = time.perf_counter()
    LOG.info("COMPILE", LOG.text(
        f"正在独立进程中编译 {cfg.artifact_case_key}，完整日志见 {log_path}。",
        f"Compiling {cfg.artifact_case_key} in isolated subprocess (full log: {log_path})...",
    ))
    from scripts.v41_dspark_eval.terminal import _activity, _activity_note

    # Compiler diagnostics go to a file. Only the parent refreshes the terminal.
    env = {**os.environ, "PYPTO_BENCH": "0", "V41_EVAL_TTY": "0"}
    # The worker receives an explicit source lock above. Do not let the
    # parent's resolved-record environment override those command-line paths.
    for name in ("V41_EVAL_PINS", "V41_EVAL_RESOLVED", "V41_EVAL_LIB_ROOT",
                 "PYPTO_SRC", "SIMPLER_ROOT", "PYPTO_SERVING", "PTOAS_ROOT"):
        env.pop(name, None)
    (artifact_dir / "ready.txt").unlink(missing_ok=True)
    with log_path.open("w", encoding="utf-8") as log_f:
        with subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT) as proc:
            previous = _activity(proc.pid) if LOG.verbose else {}
            try:
                while True:
                    try:
                        code = proc.wait(timeout=2.0 if LOG.verbose else (1.0 if LOG.interactive else None))
                        break
                    except subprocess.TimeoutExpired:
                        elapsed = time.perf_counter() - t0
                        label = f"EP{cfg.ep_mode}  ·  " + LOG.text(
                            f"编译容量 每卡 B{cfg.compiled_per_rank_batch} · GB{compiled_gb}",
                            f"Compiled capacity B{cfg.compiled_per_rank_batch}/card · GB{compiled_gb}",
                        )
                        if LOG.verbose:
                            # Read the compiler's output tree without estimating a final kernel count.
                            levels = artifact_dir / "compiled" / "next_levels"
                            sources = sum(1 for _ in levels.glob("*/ptoas/*.cpp"))
                            binaries = sum(1 for _ in levels.glob("*/prebuilt/kernel*.bin"))
                            if binaries:
                                label += LOG.text(f"  ·  已写入 {binaries} 个内核二进制文件",
                                                  f"  ·  {binaries} kernel binaries on disk")
                            elif sources:
                                label += LOG.text(f"  ·  已生成 {sources} 个 PTOAS 源文件",
                                                  f"  ·  {sources} PTOAS sources on disk")
                            else:
                                label += LOG.text("  ·  等待首批编译产物", "  ·  Waiting for the first compiler outputs")
                            current = _activity(proc.pid)
                            label += _activity_note(previous, current, LOG.lang == "zh")
                            previous = current
                        else:
                            label = cfg.artifact_case_key
                        LOG.waiting("COMPILE", label, elapsed)
            except BaseException:
                proc.kill()
                raise
    if code != 0:
        tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-45:])
        raise RuntimeError(f"Compile failed for {cfg.artifact_case_key} (exit={code}):\n{tail}")
    m = validate_artifact(artifact_dir, cfg, **options)
    opt = m.get("host_orch_opt", {})
    LOG.info(
        "COMPILE",
        LOG.text(
            f"{cfg.artifact_case_key} 编译完成，用时 {fmt_duration(time.perf_counter() - t0)}  |  "
            f"入口 {m.get('entry_name')}  |  L2 预编译{'完成' if m.get('l2_prebuilt') else '跳过'}  |  "
            f"主机编排优化{'完成' if opt.get('optimized') else '跳过'}",
            f"Compiled {cfg.artifact_case_key} in {fmt_duration(time.perf_counter() - t0)} | "
            f"entry={m.get('entry_name')} | l2_prebuilt={m.get('l2_prebuilt')} | "
            f"host_orch_opt={opt.get('optimized', False)}",
        ),
    )
    return artifact_dir


# ---------------------------------------------------------------------------
# Standalone A5 DSpark Session (Weights, Engram, KV Pools, HBM Accounting)
# ---------------------------------------------------------------------------

HOST_STEP_INPUT_NAMES = frozenset((
    "slot_ids", "generations",
    "target_window_table", "target_c2a_table", "target_c1a_table",
    "c2a_index_block_table", "c1a_index_block_table", "state_block_table", "draft_table",
    "engram_token_map", "engram_multipliers", "engram_primes", "engram_offsets",
    "moe_num_tokens", "attention_num_tokens",
    "sampling_temperatures", "sampling_top_ps", "sampling_seeds",
    "forced_accept_counts",
))

FIRST_HIDDEN = ("target_hidden_padded", "draft_head_hidden")
STATE_FEEDBACK = {name: f"post_{name}" for name in DEVICE_STATE_NAMES}

HOST_STEP_OUTPUT_NAMES = frozenset((
    "active_widths", "accepted_ids", "accepted_counts",
    "num_sampled", "last_sampled", "draft_ids", "confidences", "committed", "target_sampled_ids",
    *STATE_FEEDBACK.values(),
))

DEVICE_SCRATCH_OUTPUT_NAMES = frozenset((
    "x_hc", "pre_mix", "position_ids", "request_ids",
    "window_slots", "window_indices", "c2a_slots", "c1a_slots", "query_starts",
    "target_hidden_padded", "anchor_ids", "first_query_positions",
    "context_slots", "context_rope_cos", "context_rope_sin",
    "query_rope_cos", "query_rope_sin", "draft_head_hidden",
))


def _resolve_target_rope_tables(max_seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    bootstrap_python_paths()
    from models.deepseek_v4_1_flash import rope_tables

    target_single = rope_tables.prepare_decode_rope_tables(max_seq_len).to(torch.float32).contiguous()
    draft_single = target_single[0].contiguous()
    return (
        target_single.unsqueeze(0).expand(WORLD_SIZE, *target_single.shape).contiguous(),
        draft_single.unsqueeze(0).expand(WORLD_SIZE, *draft_single.shape).contiguous(),
    )


@dataclass
class PoolAllocationGeometry:
    """Exact physical block capacities for allocating the 6 resident KV cache pools."""

    window_pages_per_source: int
    c2a_pages_per_source: int
    c1a_pages_per_source: int
    state_slots_per_source: int
    draft_blocks_per_layer: int
    req_window_pages: int
    req_c2a_pages: int
    req_c1a_pages: int
    req_draft_pages: int
    max_seq_len: int

    @property
    def window_total_blocks(self) -> int:
        return N_TARGET_LAYERS * self.window_pages_per_source

    @property
    def compressed_total_units(self) -> int:
        return N_C2A_SOURCES * self.c2a_pages_per_source + 2 * N_C1A_SOURCES * self.c1a_pages_per_source

    @property
    def state_total_blocks(self) -> int:
        return N_C2A_SOURCES * self.state_slots_per_source


class _EngramReader(io.RawIOBase):
    """Count bytes read into the host window while the serving loader owns the source."""

    def __init__(self, stream, transfer, label):
        self.stream, self.transfer, self.label = stream, transfer, label

    def readable(self):
        return self.stream.readable()

    def seekable(self):
        return self.stream.seekable()

    def tell(self):
        return self.stream.tell()

    def seek(self, offset, whence=io.SEEK_SET):
        return self.stream.seek(offset, whence)

    def readinto(self, buffer):
        size = self.stream.readinto(buffer)
        if size:
            self.transfer.advance(size, self.label)
        return size


@contextmanager
def host_engram_progress(mode: str):
    """Observe serving and standalone host-window initialization without polling across a fork."""
    if mode != "host-full" or not (LOG.verbose or LOG.interactive):
        yield
        return
    from pypto_serving.model.deepseek_v41.engram import EngramWindowSources

    original = EngramWindowSources.open
    t = LOG.text

    @contextmanager
    def measured_open(windows):
        with original(windows) as sources:
            # Each layer has one FP8 byte per element and one scale byte per group of 32.
            rows = windows.ranks * windows.num_layers * windows.shard_rows
            total = rows * (windows.head_dim + windows.head_dim // 32)
            label = t("主机端完整 Engram", "Host-full Engram")
            LOG.info("ENGRAM", t(
                f"正在为 {windows.ranks} 张卡创建主机共享窗口，准备读取 {fmt_gb(total)} 嵌入表及缩放系数。",
                f"Creating host windows for {windows.ranks} cards and loading {fmt_gb(total)} of embeddings and scales.",
            ))
            started = time.perf_counter()
            transfer = LOG.transfer("ENGRAM", total, label, start_time=started)
            measured = {}
            for name, streams in sources.items():
                part = t("缩放系数", "scales") if name == "engram_scales" else t("嵌入向量", "embeddings")
                measured[name] = tuple(
                    _EngramReader(stream, transfer, f"{label} · {part} · rank {rank}")
                    for rank, stream in enumerate(streams)
                )
            yield measured
            if transfer.done == total:
                LOG.progress("ENGRAM", transfer.done, total, label, unit_bytes=True,
                             elapsed_sec=time.perf_counter() - started)

    EngramWindowSources.open = measured_open
    try:
        yield
    finally:
        EngramWindowSources.open = original


def snapshot_engram_mode(manifest: dict[str, Any]) -> str:
    """Reject reduced or ambiguous layouts before touching device state."""
    modes = {record["engram_mode"] for record in (
        manifest, manifest["pool_geometry"], manifest.get("dump_config", {}),
    ) if "engram_mode" in record}
    if len(modes) != 1 or not modes.issubset(ENGRAM_MODES):
        raise ValueError(LOG.text(
            "快照使用旧版缩表或缺少一致的 Engram 布局。请用完整表重新执行 dump，旧 KV 无法转换。",
            "Reduced or inconsistent Engram layout. Run dump again with the full tables. Old KV cannot be converted.",
        ))
    return modes.pop()


def check_snapshot_engram(
    manifest: dict[str, Any], host_meta: dict[str, Any], tables: EngramHashTables,
) -> str:
    """Match all four model inputs and any saved hash identities before replay."""
    source_mode = snapshot_engram_mode(manifest)
    identity = engram_hash_identity(tables)
    recorded = (manifest.get("engram_hash_identity"), manifest.get("dump_config", {}).get("engram_hash_identity"))
    # Legacy host-full dumps predate the digest but saved all four tensors.
    if not (source_mode == "host-full" and recorded == (None, None)) and recorded != (identity, identity):
        raise ValueError(LOG.text("Engram 哈希指纹不匹配，请用当前权重重新执行 dump。",
                                  "Engram hash identity mismatch. Regenerate the snapshot using the selected checkpoint."))
    validate_engram_inputs(tables, host_meta)
    return identity


def _host_replay_slots(buffers: dict[str, torch.Tensor], pipelined: bool) -> tuple[dict[str, torch.Tensor], ...]:
    """Allocate each mutable Host argument twice before the workers fork."""
    if not pipelined:
        return (buffers,)
    second = {
        name: torch.zeros_like(tensor).share_memory_()
        for name, tensor in buffers.items()
        if name == "forced_accept_counts" or name in HOST_STEP_OUTPUT_NAMES
    }
    return buffers, second


class StandaloneDSparkSession:
    """Own a compiled DSpark program, persistent DistributedWorker, weights, Engram, and KV pools."""

    def __init__(
        self,
        artifact_dir: Path | str,
        *,
        devices: tuple[int, ...],
        model_dir: Path | str | None = None,
        prepacked_dir: Path | str | None = None,
        pool_geom: PoolAllocationGeometry,
        engram_tables: EngramHashTables | None = None,
        synthetic_weights: bool = False,
        zero_engram: bool = False,
        enable_chip_swimlane: int | None = None,
        pipelined: bool = False,
    ) -> None:
        bootstrap_python_paths()
        from pypto.ir import DistributedCompiledProgram, DistributedConfig
        from pypto.ir.compiled_program import _to_torch_dtype
        from pypto.runtime import RunConfig

        self.artifact_dir = Path(artifact_dir).resolve()
        t = LOG.text
        LOG.detail("SESSION", t("正在核验程序入口、工具链和编译选项…", "Checking the entry, toolchain and build options…"))
        t_load = time.perf_counter()
        self.cfg = EvalCaseConfig.from_dict(load_json(self.artifact_dir / "manifest.json")["config"])
        if enable_chip_swimlane is not None:
            self.cfg = replace(self.cfg, enable_chip_swimlane=enable_chip_swimlane)
        self.manifest = validate_artifact(self.artifact_dir, self.cfg)
        self.devices = tuple(devices)
        self.model_dir = Path(model_dir).resolve() if model_dir else default_model_dir().resolve()
        self.prepacked_dir = Path(prepacked_dir).resolve() if prepacked_dir else (default_workdir() / "prepacked")
        self.pool_geom = pool_geom
        self.synthetic_weights = synthetic_weights
        self.zero_engram = zero_engram

        compiled_dir = self.artifact_dir / "compiled"
        self.run_config = RunConfig(
            platform="a5",
            enable_chip_swimlane=self.cfg.enable_chip_swimlane,
            distributed_config=DistributedConfig(
                device_ids=list(self.devices),
                runtime="host_build_graph",
                num_sub_workers=0,
            ),
            ring_heap=self.cfg.ring_heap_bytes(),
            ring_dep_pool=131072,
        )
        self.compiled = DistributedCompiledProgram.from_dir(
            compiled_dir,
            backend_type=self.run_config.backend_type,
            platform=self.run_config.platform,
            distributed_config=self.run_config.distributed_config,
        )

        infos, _, _ = self.compiled._get_metadata()
        self.param_names = list(self.manifest["param_names"])
        if len(infos) != len(self.param_names):
            raise RuntimeError(f"Compiled metadata count ({len(infos)}) != manifest param_names ({len(self.param_names)})")
        for meta, info in zip(self.manifest["param_meta"], infos, strict=True):
            if list(_session_shape(info)) != meta["shape"] or str(info.dtype) != meta["dtype"]:
                raise RuntimeError(f"Compiled argument {meta['name']} does not match its manifest. Rerun prepare.")
        self.param_infos = dict(zip(self.param_names, infos, strict=True))
        self.param_dtypes: dict[str, torch.dtype] = {}
        self.param_raw_shapes: dict[str, tuple[int, ...]] = {}
        for name, info in self.param_infos.items():
            if getattr(info, "is_distributed", False):
                continue
            self.param_dtypes[name] = _to_torch_dtype(info.dtype)
            self.param_raw_shapes[name] = _session_shape(info)

        self.concrete_shapes = self._resolve_concrete_shapes()
        LOG.detail("SESSION", t(
            f"已解析 {len(self.param_names)} 个参数，最大序列长度 {pool_geom.max_seq_len:,}，用时 {fmt_duration(time.perf_counter() - t_load)}。",
            f"Resolved {len(self.param_names)} arguments at a sequence limit of {pool_geom.max_seq_len:,} in "
            f"{fmt_duration(time.perf_counter() - t_load)}.",
        ))
        LOG.detail("ENGRAM", t("准备词表映射与哈希参数", "Preparing token mapping and hash parameters") + f"  ·  {self.cfg.engram_mode}")
        self.engram_tables = engram_tables or build_engram_hash_tables(
            self.model_dir,
            mode=self.cfg.engram_mode,
            table_rows=self.cfg.engram_table_rows,
            parallel_size=self.cfg.engram_parallel_size,
            world_size=WORLD_SIZE,
        )

        validate_engram_tables(self.engram_tables, mode=self.cfg.engram_mode)
        self.host_buffers: dict[str, torch.Tensor] = {}
        for name in self.param_names:
            if name in HOST_STEP_INPUT_NAMES or name in HOST_STEP_OUTPUT_NAMES:
                shape = self.concrete_shapes[name]
                dtype = self.param_dtypes[name]
                self.host_buffers[name] = torch.zeros(shape, dtype=dtype).share_memory_()
        # feeef/cf614d7d's first DSpark decode entry keeps the initial slot
        # state as dense HOST tensors.  Newer entries initialize the retained
        # device state internally and therefore do not declare these params.
        for name in ("init_slot_mask", "init_state_tokens", "init_state_meta"):
            if name in self.param_names and name not in self.host_buffers:
                shape = self.concrete_shapes[name]
                dtype = self.param_dtypes[name]
                self.host_buffers[name] = torch.zeros(shape, dtype=dtype).share_memory_()

        self.host_slots = _host_replay_slots(self.host_buffers, pipelined)
        self._capture_first = pipelined and "post_state_tokens" in self.host_buffers
        self._first_hidden: dict[str, Any] = {}
        for k, v in self.engram_tables.as_dict().items():
            if k in self.host_buffers:
                self.host_buffers[k].copy_(v.to(self.host_buffers[k].dtype))
        LOG.detail("SESSION", t(
            f"已准备 {len(self.host_buffers)} 个主机输入输出缓冲区，Engram 每个分片 {self.engram_tables.shard_rows:,} 行。",
            f"Prepared {len(self.host_buffers)} host I/O buffers and {self.engram_tables.shard_rows:,} Engram rows per shard.",
        ))

        self._stack = ExitStack()
        self.worker: Any = None
        self._mapped_files: MappedPrepackedFiles | None = None
        self.weights: ResidentPrepackedWeights | None = None
        self._owned_stacked: list[Any] = []
        self.device_buffers: dict[str, Any] = {}
        self.engram_scales: Any = None
        self.engram_payload: Any = None
        self.telemetry: dict[str, Any] = {
            "artifact_dir": str(self.artifact_dir),
            "entry_name": self.manifest["entry_name"],
            "artifact_format": self.manifest["format"],
            "build_identity": self.manifest["build_identity"],
            "host_orch_opt": self.manifest.get("host_orch_opt", {}),
        }

    def _resolve_concrete_shapes(self) -> dict[str, tuple[int, ...]]:
        g = self.pool_geom
        B = self.cfg.compiled_per_rank_batch
        vocab = 129280
        resolved: dict[str, tuple[int, ...]] = {}
        for name, shape in self.param_raw_shapes.items():
            dims = list(shape)
            if name == "target_embedding_weight":
                dims[1] = vocab
            elif name == "target_window_table":
                dims[2] = g.req_window_pages
            elif name in ("target_c2a_table", "c2a_index_block_table"):
                dims[1], dims[2] = B, g.req_c2a_pages
            elif name in ("target_c1a_table", "c1a_index_block_table"):
                dims[1], dims[2] = B, g.req_c1a_pages
            elif name == "state_block_table":
                dims[1] = B
            elif name == "qkv_rope_tables":
                dims[2] = g.max_seq_len
            elif name == "draft_rope_table":
                dims[1] = g.max_seq_len
            elif name == "draft_table":
                dims[3] = g.req_draft_pages
            elif name == "window_cache_pool":
                dims[1] = g.window_total_blocks
            elif name in ("compressed_cache_pool", "index_cache_pool", "index_cache_scale_pool"):
                dims[1] = g.compressed_total_units
            elif name == "state_cache_pool":
                dims[1] = g.state_total_blocks
            elif name == "draft_window_cache":
                dims[2] = g.draft_blocks_per_layer
            elif name == "target_hidden_padded":
                dims[1] = self.cfg.moe_tokens
            elif name in ("draft_head_hidden", "draft_ids", "confidences"):
                dims[1] = B
            if any(d <= 0 for d in dims):
                raise ValueError(f"Unresolved dynamic shape for parameter {name!r}: raw={shape} -> {dims}")
            resolved[name] = tuple(dims)
        return resolved

    def planned_hbm_per_card(self) -> dict[str, int]:
        """Count resident device tensors before allocating any worker or HBM.

        Excludes extra runtime and communication workspaces. A plan above
        the budget cannot fit. A smaller plan still requires a device run.
        """
        sizes = {"weights": 0, "kv_cache_pools": 0, "rope_state_scratch": 0, "engram": 0}
        if self.cfg.engram_storage == "device":
            sizes["engram"] = len(ENGRAM_LAYER_ROWS) * self.cfg.engram_shard_rows * (ENGRAM_HEAD_DIM + ENGRAM_SCALE_DIM)
        for name, shape in self.concrete_shapes.items():
            if name in HOST_STEP_INPUT_NAMES or name in HOST_STEP_OUTPUT_NAMES:
                continue
            if not self.synthetic_weights and name in ("draft_embedding_weight", "markov_lm_head_weight"):
                continue
            if name in CACHE_POOL_NAMES:
                group = "kv_cache_pools"
            elif name in DEVICE_STATE_NAMES or name in DEVICE_SCRATCH_OUTPUT_NAMES or name in ("qkv_rope_tables", "draft_rope_table"):
                group = "rope_state_scratch"
            else:
                group = "weights"
            copies = 2 if self._capture_first and name in FIRST_HIDDEN else 1
            sizes[group] += copies * torch.Size(shape[1:]).numel() * torch.empty((), dtype=self.param_dtypes[name]).element_size()
        sizes["resident_tensors_total"] = sum(sizes.values())
        sizes["ring_heap_reserved"] = self.cfg.ring_heap_bytes()[0]
        sizes["estimated_total_with_ring"] = sizes["resident_tensors_total"] + sizes["ring_heap_reserved"]
        return sizes

    def _alloc_stacked_device(self, name: str, init_cpu: torch.Tensor | None = None) -> Any:
        from pypto.runtime import StackedDeviceTensor

        shape = self.concrete_shapes[name]
        dtype = self.param_dtypes[name]
        shards = [self.worker.alloc_tensor(shape[1:], dtype, worker_id=rank) for rank in range(WORLD_SIZE)]
        stacked = StackedDeviceTensor(tuple(shards), shape, tuple(range(WORLD_SIZE)))
        self._owned_stacked.append(stacked)
        if init_cpu is not None:
            copy_cpu_to_stacked(init_cpu.to(dtype), stacked, self.worker)
        return stacked

    def __enter__(self) -> "StandaloneDSparkSession":
        try:
            return self._open()
        except BaseException:
            # A failed __enter__ never receives a matching __exit__.
            self.__exit__(*sys.exc_info())
            raise

    def _open(self) -> "StandaloneDSparkSession":
        t_enter = time.perf_counter()
        t = LOG.text
        LOG.info(
            "SESSION",
            LOG.text(
                f"正在初始化 8 卡 A5 会话  |  设备 {list(self.devices)}  |  {self.artifact_dir.name}  |  "
                f"入口 {self.manifest.get('entry_name')}  |  "
                f"主机编排优化{'开启' if self.manifest.get('host_orch_opt', {}).get('optimized') else '关闭'}",
                f"Initializing 8x A5 session on devices {list(self.devices)} | "
                f"artifact={self.artifact_dir.name} | entry={self.manifest.get('entry_name')} | "
                f"host_orch_opt={self.manifest.get('host_orch_opt', {}).get('optimized', False)}",
            ),
        )
        inherited: list[Any] = [tensor for slot in self.host_slots for tensor in slot.values()]
        if not self.synthetic_weights:
            from scripts.v41_dspark_eval.data_io import validate_prepacked_model

            LOG.detail("WEIGHTS", t("核对 checkpoint 并映射共享及分卡权重…", "Validating checkpoint and mapping shared and per-rank weights…"))
            validate_prepacked_model(self.prepacked_dir, self.model_dir, self.cfg.expert_topology)
            self._mapped_files = MappedPrepackedFiles(self.prepacked_dir, self.cfg.expert_topology)
            self._stack.callback(self._mapped_files.close)
            inherited.extend(self._mapped_files.inherited_host_tensors())

        LOG.info("SESSION", t(
            f"正在启动分布式工作进程，绑定 {len(inherited)} 个共享张量…",
            f"Starting distributed workers with {len(inherited)} inherited tensors…",
        ))
        t_wk = time.perf_counter()
        self._stack.enter_context(calendar_compat.dispatch(self.artifact_dir / "compiled", self.cfg, self.run_config))
        self.worker = self._stack.enter_context(
            prepare_persistent(self.compiled, self.run_config, inherited_host_tensors=tuple(inherited))
        )
        if os.getenv("V41_EVAL_VERSION_MODE") == "latest":
            layout = tuple((n, tuple(shape), str(self.param_dtypes[n])) for n, shape in self.concrete_shapes.items())
            self._stack.enter_context(dispatch_calendar(self.worker, layout))
        worker_sec = time.perf_counter() - t_wk
        self.telemetry["worker_prepare_sec"] = round(worker_sec, 3)
        LOG.info("SESSION", LOG.text(
            f"分布式工作进程就绪，设备 {list(self.devices)}，用时 {fmt_duration(worker_sec)}。",
            f"DistributedWorker ready on devices {list(self.devices)} in {fmt_duration(worker_sec)}",
        ))

        # 1) Engram CommDomain.
        LOG.detail("ENGRAM", t("初始化 Engram 通信域", "Initializing Engram communication domain") + f"  ·  {self.cfg.engram_mode}")
        with host_engram_progress(self.cfg.engram_mode):
            self.engram_scales, self.engram_payload, eng_tel = self._stack.enter_context(
                open_engram_domain(
                    self.worker, self.model_dir, self.engram_tables,
                    world_size=WORLD_SIZE, zero_fill=self.zero_engram,
                    packed="engram_scales" not in self.param_names,
                )
            )
        self.telemetry["engram"] = eng_tel

        # 2) Resident weights.
        weight_param_shapes = {
            name: self.concrete_shapes[name]
            for name in self.concrete_shapes
            if name not in HOST_STEP_INPUT_NAMES
            and name not in HOST_STEP_OUTPUT_NAMES
            and name not in DEVICE_SCRATCH_OUTPUT_NAMES
            and name not in CACHE_POOL_NAMES
            and name not in DEVICE_STATE_NAMES
            and name not in ("qkv_rope_tables", "draft_rope_table")
        }
        if self.synthetic_weights:
            from scripts.v41_dspark_eval.data_io import build_eplb_tables

            t_w = time.perf_counter()
            LOG.info("WEIGHTS", LOG.text(
                f"正在分配 {len(weight_param_shapes)} 个合成权重张量…",
                f"Allocating synthetic weights ({len(weight_param_shapes)} tensors)...",
            ))
            w_bytes = 0
            eplb_tables = build_eplb_tables(
                self.cfg.expert_topology, self.cfg.weight_bank_size, self.cfg.draft_weight_bank_size,
            )
            for name, shape in weight_param_shapes.items():
                dtype = self.param_dtypes[name]
                val = torch.zeros(shape, dtype=dtype)
                if name in eplb_tables:
                    val.copy_(eplb_tables[name])
                elif dtype == torch.float8_e8m0fnu:
                    val.view(torch.uint8).fill_(127)
                elif name in ("wo_a_scale", "wo_b_scale", "draft_wo_a_scale", "draft_wo_b_scale"):
                    val.fill_(0x7F7F)
                elif name in ("final_norm_weight", "draft_main_norm_weight", "markov_final_norm_weight"):
                    val.fill_(1.0)
                self.device_buffers[name] = self._alloc_stacked_device(name, val)
                w_bytes += int(torch.Size(shape[1:]).numel()) * torch.empty((), dtype=dtype).element_size()
                LOG.activity("WEIGHTS", len(self.device_buffers), len(weight_param_shapes), name,
                             elapsed_sec=time.perf_counter() - t_w, extra=fmt_gb(w_bytes))
            self.telemetry["weights"] = {
                "weight_profile": "synthetic",
                "transfer_mode": "synthetic",
                "bytes_per_card": w_bytes,
                "total_bytes_8cards": w_bytes * WORLD_SIZE,
                "elapsed_sec": round(time.perf_counter() - t_w, 3),
            }
        else:
            self.weights = ResidentPrepackedWeights(
                self.worker,
                self.prepacked_dir,
                self.cfg.expert_topology,
                param_shapes=weight_param_shapes,
                param_dtypes=self.param_dtypes,
                lm_head_tp=self.cfg.lm_head_tp,
                weight_bank_size=self.cfg.weight_bank_size,
                draft_weight_bank_size=self.cfg.draft_weight_bank_size,
                mapped_files=self._mapped_files,
            )
            self.device_buffers.update(self.weights.tensors)
            self.telemetry["weights"] = self.weights.telemetry

        # 3) RoPE tables.
        LOG.detail("SESSION", t(
            f"正在构建并上传目标模型及草稿模型的 RoPE 表，覆盖 {self.pool_geom.max_seq_len:,} 个位置。",
            f"Building and uploading target and draft RoPE tables for {self.pool_geom.max_seq_len:,} positions.",
        ))
        target_rope, draft_rope = _resolve_target_rope_tables(self.pool_geom.max_seq_len)
        self.device_buffers["qkv_rope_tables"] = self._alloc_stacked_device("qkv_rope_tables", target_rope)
        self.device_buffers["draft_rope_table"] = self._alloc_stacked_device("draft_rope_table", draft_rope)
        rope_bytes = int(self.device_buffers["qkv_rope_tables"].shards[0].nbytes + self.device_buffers["draft_rope_table"].shards[0].nbytes)
        del target_rope, draft_rope

        # 4) KV pools, DSpark recurrent state, and scratch buffers.
        LOG.detail("HBM", t(
            f"RoPE 表每卡 {fmt_gb(rope_bytes)}。正在分配 KV 缓存、DSpark 状态与临时缓冲区…",
            f"RoPE tables use {fmt_gb(rope_bytes)} per card. Allocating KV pools, DSpark state and scratch buffers…",
        ))
        kv_bytes, state_bytes, scratch_bytes = 0, 0, 0
        for name in (*CACHE_POOL_NAMES, *DEVICE_STATE_NAMES, *DEVICE_SCRATCH_OUTPUT_NAMES):
            if name in self.concrete_shapes:
                buf = self._alloc_stacked_device(name)
                self.device_buffers[name] = buf
                nb = int(buf.shards[0].nbytes)
                if name in CACHE_POOL_NAMES:
                    kv_bytes += nb
                    LOG.detail("HBM", f"{name}  ·  {fmt_gb(nb)}" + t(" / 卡", " / card"))
                elif name in DEVICE_STATE_NAMES:
                    state_bytes += nb
                else:
                    scratch_bytes += nb

        if self._capture_first:
            # Preserve the two step-zero hidden tensors without an inline
            # readback or an extra copy of either tensor on subsequent steps.
            for name in FIRST_HIDDEN:
                hidden = self._alloc_stacked_device(name)
                self._first_hidden[name] = hidden
                scratch_bytes += int(hidden.shards[0].nbytes)

        w_card = int(self.telemetry["weights"]["bytes_per_card"])
        eng_card = int(eng_tel.get("bytes_per_card", 0))
        # host_build_graph uses only the first ring heap.
        ring_card = int(self.cfg.ring_heap_bytes()[0])
        resident_total = w_card + eng_card + kv_bytes + rope_bytes + state_bytes + scratch_bytes
        self.telemetry["hbm_per_card_bytes"] = {
            "weights": w_card,
            "engram": eng_card,
            "kv_cache_pools": kv_bytes,
            "rope_state_scratch": rope_bytes + state_bytes + scratch_bytes,
            "resident_tensors_total": resident_total,
            "ring_heap_reserved": ring_card,
            "estimated_total_with_ring": resident_total + ring_card,
        }
        LOG.info(
            "HBM",
            LOG.text(
                f"每卡权重 {fmt_gb(w_card)}  |  Engram {fmt_gb(eng_card)}  |  KV 缓存 {fmt_gb(kv_bytes)}  |  "
                f"RoPE、状态及临时缓冲区 {fmt_gb(rope_bytes + state_bytes + scratch_bytes)}  |  "
                f"常驻合计 {fmt_gb(resident_total)}，另预留环形堆 {fmt_gb(ring_card)}  |  "
                f"会话初始化用时 {fmt_duration(time.perf_counter() - t_enter)}",
                f"Per-card resident allocation: weights={fmt_gb(w_card)} | engram={fmt_gb(eng_card)} | "
                f"kv_pools={fmt_gb(kv_bytes)} | rope+state+scratch={fmt_gb(rope_bytes + state_bytes + scratch_bytes)} | "
                f"resident_total={fmt_gb(resident_total)} (+ ring_heap={fmt_gb(ring_card)}) | "
                f"session_init={fmt_duration(time.perf_counter() - t_enter)}",
            ),
        )
        self._slot_args = tuple(self._assemble_bound_args(slot) for slot in self.host_slots)
        LOG.detail("SESSION", t(
            f"会话就绪，已绑定 {len(self.param_names)} 个参数。",
            f"Session ready with {len(self.param_names)} arguments bound.",
        ))
        return self

    def _assemble_bound_args(self, slot: dict[str, torch.Tensor]) -> tuple[Any, ...]:
        # Read-only Host inputs and the ordered device KV/state stay resident.
        host = self.host_buffers | slot
        args: list[Any] = []
        for name in self.param_names:
            if name == "engram_scales":
                args.append(self.engram_scales)
            elif name == "engram_payload":
                args.append(self.engram_payload)
            elif name in host:
                args.append(host[name])
            elif name in self.device_buffers:
                args.append(self.device_buffers[name])
            else:
                raise KeyError(f"Missing bound argument for parameter {name!r}")
        return tuple(args)

    def load_exact_snapshot(
        self,
        snapshot_dir: Path | str,
        manifest: dict[str, Any],
        dspark_state: dict[str, torch.Tensor],
        host_meta: dict[str, Any],
    ) -> dict[str, Any]:
        """Restore exact-shape 6 KV pools (with per-pool CRC32 progress), DSpark state, and host tables."""
        t0 = time.perf_counter()
        check_snapshot_engram(manifest, host_meta, self.engram_tables)
        pools_dir = Path(snapshot_dir) / "pools"
        total_8cards = sum(int(manifest["pool_layouts"][n]["bytes"]) for n in CACHE_POOL_NAMES)
        LOG.info(
            "KVCACHE",
            LOG.text(
                f"正在从 {Path(snapshot_dir).resolve()} 原样恢复 KV 缓存  |  "
                f"输入 {manifest['pool_geometry'].get('prompt_tokens', '?')} 个 token  |  "
                f"6 个缓存池每卡 {fmt_gb(total_8cards // WORLD_SIZE)}，合计 {fmt_gb(total_8cards)}。",
                f"Restoring exact KV-cache snapshot from {Path(snapshot_dir).resolve()} | "
                f"prompt={manifest['pool_geometry'].get('prompt_tokens', '?')} tokens | "
                f"6 pools = {fmt_gb(total_8cards // WORLD_SIZE)}/card ({fmt_gb(total_8cards)} total)",
            ),
        )
        done_8cards = 0
        pool_records: list[dict[str, Any]] = []
        for idx, name in enumerate(CACHE_POOL_NAMES, 1):
            pt = time.perf_counter()
            layout = manifest["pool_layouts"][name]
            LOG.detail("KVCACHE", LOG.text(
                f"[{idx}/6] 正在解压并校验 {name}，恢复 {fmt_gb(layout['bytes'])}…",
                f"[{idx}/6] Decompressing and checking {name} to restore {fmt_gb(layout['bytes'])}…",
            ))
            blocks = restore_tensor_lz4_exact(pools_dir / name, self.device_buffers[name], layout, worker=self.worker)
            dt = time.perf_counter() - pt
            b_all = int(layout["bytes"])
            done_8cards += b_all
            pool_records.append({
                "pool": name, "bytes_per_card": b_all // WORLD_SIZE, "bytes_8cards": b_all,
                "lz4_blocks_checked": blocks, "crc32_verified": True, "elapsed_sec": round(dt, 3),
            })
            LOG.progress(
                "KVCACHE", done_8cards, total_8cards,
                LOG.text(
                    f"[{idx}/6] {name}（每卡 {fmt_gb(b_all // WORLD_SIZE)}，{blocks} 个块通过 CRC32）",
                    f"[{idx}/6] {name} ({fmt_gb(b_all // WORLD_SIZE)}/card, {blocks} blocks CRC32 OK)",
                ),
                elapsed_sec=time.perf_counter() - t0, unit_bytes=True, extra=LOG.text("本阶段 ", "Stage ") + fmt_duration(dt),
            )

        LOG.detail("KVCACHE", LOG.text("同步 DSpark 状态、MTP 提议和采样参数…", "Restoring DSpark state, MTP proposals and sampling controls…"))
        for name in DEVICE_STATE_NAMES:
            copy_cpu_to_stacked(dspark_state[name], self.device_buffers[name], self.worker)
        if "init_slot_mask" in self.host_buffers:
            self.host_buffers["init_slot_mask"].copy_(self.host_buffers["generations"])
            self.host_buffers["init_state_tokens"].copy_(dspark_state["state_tokens"])
            self.host_buffers["init_state_meta"].copy_(dspark_state["state_meta"])
        for name in (
            "slot_ids", "generations",
            "target_window_table", "target_c2a_table", "target_c1a_table",
            "c2a_index_block_table", "c1a_index_block_table", "state_block_table", "draft_table",
            "sampling_temperatures", "sampling_top_ps", "sampling_seeds",
        ):
            if name in host_meta and name in self.host_buffers:
                self.host_buffers[name].copy_(host_meta[name].to(self.host_buffers[name].dtype))

        elapsed = time.perf_counter() - t0
        kv_tel = {
            "mode": "real_snapshot_exact",
            "snapshot_dir": str(Path(snapshot_dir).resolve()),
            "crc32_verified": True,
            "bytes_per_card": total_8cards // WORLD_SIZE,
            "total_bytes_8cards": total_8cards,
            "elapsed_sec": round(elapsed, 3),
            "agg_gib_per_s": round((total_8cards / (1024.0 ** 3)) / max(elapsed, 1e-6), 2),
            "pools": pool_records,
        }
        self.telemetry["kv_cache"] = kv_tel
        LOG.info(
            "KVCACHE",
            LOG.text(
                f"KV 快照与 6 个 DSpark 状态张量已恢复，用时 {fmt_duration(elapsed)}，"
                f"总带宽 {fmt_rate(total_8cards, elapsed)}，全部通过 CRC32 校验。",
                f"Exact snapshot + 6 DSpark state tensors restored in {fmt_duration(elapsed)} "
                f"({fmt_rate(total_8cards, elapsed)} agg, all CRC32 OK)",
            ),
        )
        return kv_tel

    def load_expanded_snapshot(
        self,
        snapshot_dir: Path | str,
        manifest: dict[str, Any],
        plan: ExpandedBatchPlan,
        host_meta: dict[str, Any],
    ) -> dict[str, Any]:
        """Stream-expand a dumped snapshot to target_per_rank_batch with zero physical page aliasing."""
        check_snapshot_engram(manifest, host_meta, self.engram_tables)
        kv_tel = restore_expanded_pools_to_device(
            snapshot_dir, manifest, plan,
            {name: self.device_buffers[name] for name in CACHE_POOL_NAMES},
            self.worker,
        )
        LOG.detail("KVCACHE", LOG.text(
            f"正在为每卡 {plan.target_batch} 个请求同步扩展后的 DSpark 状态和采样参数。",
            f"Restoring expanded DSpark state and sampling controls for {plan.target_batch} requests per card.",
        ))
        for name in DEVICE_STATE_NAMES:
            copy_cpu_to_stacked(getattr(plan, name), self.device_buffers[name], self.worker)
        if "init_slot_mask" in self.host_buffers:
            self.host_buffers["init_slot_mask"].copy_(self.host_buffers["generations"])
            self.host_buffers["init_state_tokens"].copy_(getattr(plan, "state_tokens"))
            self.host_buffers["init_state_meta"].copy_(getattr(plan, "state_meta"))
        for name in (
            "slot_ids", "generations",
            "target_window_table", "target_c2a_table", "target_c1a_table",
            "c2a_index_block_table", "c1a_index_block_table", "state_block_table", "draft_table",
            "sampling_temperatures", "sampling_top_ps", "sampling_seeds",
        ):
            if name in self.host_buffers:
                self.host_buffers[name].copy_(getattr(plan, name).to(self.host_buffers[name].dtype))
        active_tokens = plan.target_batch * DECODE_SEQ
        self.host_buffers["attention_num_tokens"].fill_(active_tokens)
        self.host_buffers["moe_num_tokens"].fill_(active_tokens)
        self.telemetry["kv_cache"] = kv_tel
        LOG.detail("KVCACHE", LOG.text(
            f"缓存与状态均已就绪，每卡验证 {active_tokens} 个 token。",
            f"Cache and state ready for {active_tokens} verification tokens per card.",
        ))
        return kv_tel

    def step(self) -> None:
        self.worker.run(self.compiled, *self._slot_args[0], config=self.run_config)

    def submit_step(self, slot: int, *, capture_first: bool = False):
        for name in ("attention_num_tokens", "moe_num_tokens"):
            counts = self.host_buffers[name]
            if counts.shape != (WORLD_SIZE,) or not torch.equal(counts, counts[:1].expand_as(counts)):
                raise ValueError(f"Group replay requires identical {name} across all ranks")
        args = self._slot_args[slot]
        if capture_first:
            if not self._first_hidden or slot != 0:
                raise ValueError("Missing initial accuracy outputs")
            args = self._assemble_bound_args(self.host_slots[slot] | self._first_hidden)
        return self.worker.submit(self.compiled, *args, config=self.run_config)

    def read_first_hidden(self, name: str) -> torch.Tensor:
        return copy_stacked_to_cpu(self._first_hidden[name], self.worker)

    def read_device_buffer(self, name: str) -> torch.Tensor:
        return copy_stacked_to_cpu(self.device_buffers[name], self.worker)

    def close(self) -> None:
        started = time.perf_counter()
        LOG.detail("SESSION", LOG.text(
            "正在释放设备缓冲区、权重和通信域，关闭工作进程…",
            "Releasing device buffers, weights and communication domains and stopping workers…",
        ))
        if self.worker is not None:
            for stacked in reversed(self._owned_stacked):
                try:
                    self.worker.free_stacked_tensor(stacked)
                except Exception:
                    pass
            self._owned_stacked.clear()
        try:
            if self.weights is not None:
                self.weights.close()
                self.weights = None
        finally:
            self._stack.close()
            self.worker = None
        LOG.detail("SESSION", LOG.text("会话已关闭，用时 ", "Session closed in ") + fmt_duration(time.perf_counter() - started))

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if exc_type is not None:
            import traceback

            LOG.info("SESSION", LOG.text(
                f"会话发生异常，正在释放资源（{exc_type.__name__} · {exc_val}）。",
                f"Releasing session resources after {exc_type.__name__}: {exc_val}",
            ))
            traceback.print_exception(exc_type, exc_val, exc_tb, file=sys.stderr)
            try:
                self.close()
            except Exception as close_exc:
                LOG.info("WARNING", LOG.text(
                    f"会话清理也遇到错误，保留原始异常。{close_exc}",
                    f"Secondary teardown error (suppressed): {close_exc}",
                ))
            return
        self.close()


# ---------------------------------------------------------------------------
# Strace Device Timing & Launch-Skew Extraction + Swimlane Multi-Color Audit
# ---------------------------------------------------------------------------

def extract_per_rank_device_ms(
    stats: Any,
    *,
    warmup: int,
    rounds: int,
    devices: tuple[int, ...],
    log_text: str,
) -> dict[str, Any]:
    """Map measured chip processes to logical ranks, preserving the configured device order."""
    rank_by_device = {dev: rank for rank, dev in enumerate(devices)}
    if len(devices) != WORLD_SIZE or len(rank_by_device) != WORLD_SIZE:
        raise ValueError(f"Expected {WORLD_SIZE} distinct devices, got {devices}")
    # The PyPTO parser has already discarded warmup and any swimlane graph passes.
    measured = getattr(stats, "rounds_dispatches", None)
    if (rounds <= 0 or not measured or len(measured) != rounds or getattr(stats, "warmup", warmup) != warmup
            or getattr(stats, "fallback_flattened", False) or getattr(stats, "unstable_dispatch_slots", False)):
        raise ValueError("Missing or inconsistent measured rounds in device trace")
    pids = set(measured[0])
    if len(pids) != WORLD_SIZE or any(set(row) != pids for row in measured):
        raise ValueError("Incomplete or changing chip process set in device trace")
    pid_to_rank = {}
    for m in re.finditer(r"\[chip_process\s+pid=(\d+)\s+dev=(\d+)\]", log_text):
        pid, dev = int(m.group(1)), int(m.group(2))
        if pid not in pids:
            continue
        rank = rank_by_device.get(dev)
        if rank is None or (pid in pid_to_rank and pid_to_rank[pid] != rank):
            raise ValueError(f"Unexpected device mapping for chip process {pid} on device {dev}")
        pid_to_rank[pid] = rank
    if set(pid_to_rank.values()) != set(range(WORLD_SIZE)):
        raise ValueError(f"Cannot identify all logical ranks for devices {devices} from chip process logs")

    dispatches = {
        str(pid_to_rank[pid]): [len(row[pid]) for row in measured] for pid in sorted(pids)
    }
    if any(counts != [1] * rounds for counts in dispatches.values()):
        raise ValueError("Expected one native decode invocation per rank per measured round")
    samples = {
        name: {rank: [] for rank in range(WORLD_SIZE)}
        for name in ("aicore_wall_us", "device_wall_us", "effective_us")
    }
    launch_skews_ms = []
    for row in measured:
        starts = []
        for pid, invocations in row.items():
            rank = pid_to_rank[pid]
            inv = invocations[0]
            host_starts = [s.ts for s in inv.spans if s.name == "chip.run"]
            if host_starts:
                starts.append(min(host_starts))
            for name, per_rank in samples.items():
                if name == "aicore_wall_us":
                    duration = sum(s.dur_us for s in inv.spans if s.name.endswith("aicore_wall"))
                else:
                    duration = float(getattr(inv, name, 0.0))
                if duration > 0:
                    per_rank[rank].append(float(duration))
        if len(starts) == WORLD_SIZE:
            launch_skews_ms.append((max(starts) - min(starts)) / 1e6)

    for metric_name, chosen in samples.items():
        if all(len(values) == rounds for values in chosen.values()):
            break
    else:
        # Host timing is valid only after all device calls have been accounted for.
        return {
            "source": "none", "per_rank_dispatches_per_round": dispatches,
            "fallback_reason": "No complete per-rank device timing metric in trace",
        }

    per_rank_median_ms = {str(r): round(median(chosen[r]) / 1000.0, 4) for r in range(WORLD_SIZE)}
    medians = "  ".join(f"R{rank}={ms:.3f}" for rank, ms in per_rank_median_ms.items())
    LOG.info("TIMING", LOG.text(
        f"{metric_name}  ·  {rounds} 轮各卡中位数（ms）  {medians}",
        f"{metric_name}  ·  Per-rank medians in ms over {rounds} rounds  {medians}",
    ))
    fastest_rank = min(range(WORLD_SIZE), key=lambda r: per_rank_median_ms[str(r)])
    slowest_rank = max(range(WORLD_SIZE), key=lambda r: per_rank_median_ms[str(r)])
    per_round_max_ms = [max(chosen[r][i] for r in range(WORLD_SIZE)) / 1000.0 for i in range(rounds)]
    result: dict[str, Any] = {
        "source": metric_name,
        "per_rank_dispatches_per_round": dispatches,
        "per_rank_raw_us": {str(r): chosen[r] for r in range(WORLD_SIZE)},
        "per_rank_median_ms": per_rank_median_ms,
        "fastest_rank": fastest_rank,
        "fastest_rank_median_ms": per_rank_median_ms[str(fastest_rank)],
        "slowest_rank": slowest_rank,
        "slowest_rank_median_ms": per_rank_median_ms[str(slowest_rank)],
        "collective_step_median_ms": round(median(per_round_max_ms), 4),
        "collective_step_mean_ms": round(mean(per_round_max_ms), 4),
        "collective_step_min_ms": round(min(per_round_max_ms), 4),
        "collective_step_max_ms": round(max(per_round_max_ms), 4),
        "per_round_collective_ms": [round(x, 4) for x in per_round_max_ms],
    }
    if len(launch_skews_ms) == rounds:
        result["host_launch_skew_median_ms"] = round(median(launch_skews_ms), 4)
        result["host_launch_skew_max_ms"] = round(max(launch_skews_ms), 4)
    by_rank_device = samples["device_wall_us"]
    if metric_name != "device_wall_us" and all(len(v) == rounds for v in by_rank_device.values()):
        result["device_wall_per_rank_median_ms"] = {
            str(r): round(median(by_rank_device[r]) / 1000.0, 4) for r in range(WORLD_SIZE)
        }
    return result


def _test_runtime() -> None:
    """Exercise artifact validation and physical-device mapping on CPU."""
    from tempfile import TemporaryDirectory
    from types import SimpleNamespace
    from unittest import TestCase
    from unittest.mock import patch

    from scripts.v41_dspark_eval.versions import WORKER_CAPACITY_PAIRS, active_versions, pinned_sources

    call = "rt_submit_graph(&pypto_graph_moe, params_t6, params_t6_config)"
    code = f"{call}; task.set_task_id({call}.task_id);"
    explicit = call[:-1] + ", simpler::hbg::GraphSubmitOptions{64})"
    adapted = _graph_calendars(code, 64)
    assert adapted == code.replace(call, explicit)
    assert _graph_calendars(adapted, 8) == adapted
    unrelated = call.replace("t6_config", "t7_config")
    assert _graph_calendars(unrelated, 64) == unrelated

    check = TestCase()
    active = active_versions()
    pair = active.get("pypto", {}).get("actual"), active.get("simpler", {}).get("native_commit")
    if pair in WORKER_CAPACITY_PAIRS:
        from unittest.mock import Mock

        from pypto.ir import DistributedConfig
        from pypto.runtime import RunConfig, distributed_runner

        dc = DistributedConfig(device_ids=list(range(WORLD_SIZE)), runtime="host_build_graph", num_sub_workers=0)
        heaps = (2**31, 2**31, 2**30, 2**29)
        run = RunConfig(platform="a5", distributed_config=dc, ring_heap=heaps, ring_dep_pool=131072)
        config = distributed_runner._make_call_config(dc, run)
        worker = Mock()
        distributed_runner._init_local_worker(worker, config)
        worker.init.assert_called_once_with(runtime_env=config.runtime_env)
        check.assertEqual(config.runtime_env.ring_heap, list(heaps))
        check.assertEqual(config.runtime_env.ring_dep_pool, [131072] * 4)
        config.runtime_env.validate()
        config.validate()

    # The same code bytes may be registered twice with different ELF alignments.
    binary = b"test kernel"
    metadata = {str(i): [a, _text_digest(i, a, binary)] for i, a in ((3, 16), (7, 64))}

    def restore(layouts):
        record = {
            "kernels": [{"func_id": i, "binary": binary} for i in (3, 7)],
            "runtime_config": {_TEXT_LAYOUT: layouts},
        }
        text = SimpleNamespace(_from_bytes=lambda code, align: (code, align))
        _restore_kernel_layouts(record, text)
        check.assertNotIn(_TEXT_LAYOUT, record["runtime_config"])
        return [k["binary"] for k in record["kernels"]]

    check.assertEqual(restore(metadata), [(binary, 16), (binary, 64)])
    for invalid in (None, {}, {"3": metadata["3"]}, {**metadata, "7": metadata["3"]},
                    {**metadata, "7": [32, metadata["7"][1]]}):
        with check.assertRaisesRegex(ValueError, "A5 text"):
            restore(invalid)
    with patch.object(LOG, "activity"):
        transfer = LOG.transfer("ENGRAM", 8, "test")
        stream = io.BytesIO(b"01234567")
        with _EngramReader(stream, transfer, "rank 0") as reader:
            reader.seek(2)
            check.assertEqual(reader.read(3), b"234")
            check.assertEqual(reader.tell(), 5)
            check.assertEqual(reader.read(), b"567")
            check.assertEqual(transfer.done, 6)
        check.assertFalse(stream.closed)
    cfg = EvalCaseConfig(ep_mode=64, eplb=True, global_batch=8, accept_control=True)
    cfg16 = replace(cfg, global_batch=16)
    with TemporaryDirectory() as tmp, patch.object(sys.modules[__name__], "suite_build_identity") as identity:
        identity.return_value = "test-build"
        root = Path(tmp) / cfg.artifact_case_key
        compiled = root / "compiled"
        (compiled / "orchestration").mkdir(parents=True)
        chip = compiled / "next_levels/l2_decode_fwd_dspark_eval"
        chip.mkdir(parents=True)
        (chip / "kernel_config.py").touch()
        (compiled / "distributed_meta.json").touch()
        (compiled / "orchestration/host_orch.py").touch()
        (root / "ready.txt").write_text(f"OK {cfg.artifact_case_key}\n", encoding="utf-8")
        # Exercise the external window ABI of the selected model, including packed rows.
        windows = [("engram_payload", 264)]
        if b"engram_scales:" in _entry_source():
            windows = [("engram_payload", 256), ("engram_scales", 8)]
        manifest = {
            "format": _ARTIFACT_FORMAT, "entry_name": _entry_name(cfg), "config": cfg16.to_dict(),
            "build_pins": pinned_sources(*_BUILD_INPUTS),
            "build_identity": identity.return_value, "l2_prebuilt": False, "optimize_host_orch": True,
            "param_meta": [
                {"name": "slot_ids", "shape": [8, 2], "dtype": "int32"},
                {"name": "generations", "shape": [8, 2], "dtype": "int32"},
                {"name": "forced_accept_counts", "shape": [8, 2], "dtype": "int32"},
                {"name": "state_tokens", "shape": [8, 2, 4], "dtype": "int64"},
                {"name": "state_meta", "shape": [8, 2, 16], "dtype": "int32"},
                {"name": "accepted_ids", "shape": [8, 2, 4], "dtype": "int32"},
                {"name": "accepted_counts", "shape": [8, 2], "dtype": "int32"},
                {"name": "active_widths", "shape": [8, 2], "dtype": "int32"},
                {"name": "mtp_token_ids_pool", "shape": [8, 195], "dtype": "int32"},
                {"name": "mtp_confidence_pool", "shape": [8, 195], "dtype": "fp32"},
                {"name": "mtp_logprobs_index_pool", "shape": [8, 195, 1024], "dtype": "int32"},
                {"name": "mtp_logprobs_pool", "shape": [8, 195, 1024], "dtype": "fp32"},
                *({"name": name, "shape": [96_004_172, width], "dtype": "uint8"} for name, width in windows),
            ],
        }
        manifest["param_names"] = [item["name"] for item in manifest["param_meta"]]
        save_json(root / "manifest.json", manifest)
        check.assertEqual(validate_artifact(root, cfg), validate_artifact(root, cfg16))
        with (
            patch.object(public_cache, "ROOT", Path(tmp) / "site"),
            patch.object(public_cache, "model_revision", return_value="test"),
            patch.object(LOG, "info"),
        ):
            archive = public_cache.ROOT / "artifacts/test" / (cfg.artifact_case_key + ".zip")
            archive.parent.mkdir(parents=True)
            with zipfile.ZipFile(archive, "w") as bundle:
                for file in root.rglob("*"):
                    if file.is_file() and file.name != "manifest.json":
                        bundle.write(file, file.relative_to(root))
                bundle.writestr("manifest.json", json.dumps(dict(manifest, l2_prebuilt=True, build_identity="producer")))
                for folder in (compiled, chip):
                    bundle.writestr(str(folder.relative_to(root) / "binary_manifest.json"), "{}")
            digest = hashlib.sha256(archive.read_bytes()).hexdigest()
            release = dict(identity="other", archives={cfg.artifact_case_key: digest})
            output = Path(tmp) / "private" / cfg.artifact_case_key
            with patch.object(public_cache, "catalog", return_value={"programs": {"test": release}}):
                import_site_program(output, cfg, optimize_host_orch=True)
                check.assertFalse(output.exists())
                release["identity"] = identity.return_value
                import_site_program(output, cfg, optimize_host_orch=False)
                check.assertFalse(output.exists())
                import_site_program(output, cfg, optimize_host_orch=True)
                check.assertEqual(validate_artifact(output, cfg)["producer_build_identity"], "producer")
                archive.write_bytes(b"unverified")
                import_site_program(output.parent / "bad", cfg, optimize_host_orch=True)
                check.assertFalse((output.parent / "bad").exists())
        for param in manifest["param_meta"][:-len(windows)]:
            param["shape"][1] += 1
            save_json(root / "manifest.json", manifest)
            with check.assertRaisesRegex(ValueError, "native"):
                validate_artifact(root, cfg)
            param["shape"][1] -= 1
        for param in manifest["param_meta"][-len(windows):]:
            param["shape"][0] = 8_000_000
            save_json(root / "manifest.json", manifest)
            with check.assertRaisesRegex(ValueError, "Engram window"):
                validate_artifact(root, cfg)
            param["shape"][0] = 96_004_172
        save_json(root / "manifest.json", manifest)
        with check.assertRaises(ValueError):
            validate_artifact(root, cfg, prebuild_l2=True)
        with check.assertRaises(ValueError):
            validate_artifact(root, cfg, optimize_host_orch=False)
        for field, old in (
            ("format", "v41_dspark_compiled_case_v1"), ("entry_name", "l3_decode_fwd_dspark_accept"),
            ("config", replace(cfg16, eplb_max_replicas=4).to_dict()), ("build_identity", "old-build"),
        ):
            save_json(root / "manifest.json", {**manifest, field: old})
            with check.assertRaises(ValueError):
                validate_artifact(root, cfg)
        save_json(root / "manifest.json", manifest)
        with patch.object(subprocess, "Popen") as launch, patch.object(LOG, "info"), patch.object(LOG, "waiting") as wait:
            launch.return_value.__enter__.return_value.pid = None
            launch.return_value.__enter__.return_value.wait.side_effect = [subprocess.TimeoutExpired("compile", 1), 1]
            with check.assertRaises(RuntimeError):
                compile_case_subprocess(cfg, root.parent, force=True)
            wait.assert_called_once()
            check.assertEqual(launch.call_args.kwargs["env"]["V41_EVAL_TTY"], "0")
        check.assertFalse((root / "ready.txt").exists())

    devices = (15, 9, 10, 11, 12, 13, 14, 8)
    log = "".join(f"[chip_process pid={100 + dev} dev={dev}] ready\n" for dev in devices)
    dispatches = {}
    for rank, dev in enumerate(devices):
        spans = [
            SimpleNamespace(name="chip.run", ts=rank * 100000),
            SimpleNamespace(name="chip.run.runner_run.aicore_wall", dur_us=1000 + rank),
        ]
        dispatches[100 + dev] = [SimpleNamespace(spans=spans)]
    stats = SimpleNamespace(rounds_dispatches=[dispatches])
    with patch.object(LOG, "info"):
        timing = extract_per_rank_device_ms(stats, warmup=0, rounds=1, devices=devices, log_text=log)
    check.assertEqual((timing["fastest_rank"], timing["slowest_rank"]), (0, 7))
    check.assertEqual(timing["host_launch_skew_median_ms"], 0.7)
    expected_calls = {str(rank): [1] for rank in range(WORLD_SIZE)}
    check.assertEqual(timing["per_rank_dispatches_per_round"], expected_calls)
    for count in (0, 2):
        broken = dict(dispatches)
        broken[115] = dispatches[115] * count
        with check.assertRaisesRegex(ValueError, "one native decode"):
            extract_per_rank_device_ms(SimpleNamespace(rounds_dispatches=[broken]), warmup=0, rounds=1, devices=devices, log_text=log)
    with check.assertRaisesRegex(ValueError, "measured rounds"):
        extract_per_rank_device_ms(SimpleNamespace(fallback_flattened=True, rounds_dispatches=[]),
                                   warmup=0, rounds=1, devices=devices, log_text=log)
    dispatches[115][0].spans.pop()
    fallback = extract_per_rank_device_ms(stats, warmup=0, rounds=1, devices=devices, log_text=log)
    check.assertEqual(fallback["source"], "none")
    check.assertEqual(fallback["per_rank_dispatches_per_round"], expected_calls)
    with check.assertRaises(ValueError):
        extract_per_rank_device_ms(stats, warmup=0, rounds=1, devices=devices, log_text="")


def audit_and_convert_swimlane(raw_swimlane_dir: Path, out_json_path: Path, compiled_dir: Path) -> dict[str, Any]:
    """Expand shell-only deps.json if needed, convert offline, and enforce zero-anonymous-task audit."""
    expand_script = Path.home() / ".gemini/config/skills/repro/scripts/expand_graph.py"
    raw_swimlane_dir = Path(raw_swimlane_dir).resolve()
    out_json_path = Path(out_json_path).resolve()
    out_json_path.parent.mkdir(parents=True, exist_ok=True)

    deps_files = list(raw_swimlane_dir.rglob("deps.json"))
    expanded_dir = raw_swimlane_dir
    if deps_files:
        sample_deps = json.loads(deps_files[0].read_text(encoding="utf-8"))
        tasks = sample_deps.get("tasks", sample_deps if isinstance(sample_deps, list) else [])
        if any(isinstance(t, dict) and t.get("kernel_ids") == [-1, -1, -1] for t in tasks):
            if not expand_script.is_file():
                raise RuntimeError(
                    f"Shell-only deps.json in {raw_swimlane_dir}, but {expand_script} is missing; "
                    "refusing to emit unexpanded swimlane JSON."
                )
            expanded_dir = out_json_path.parent / "expanded_swimlane"
            expanded_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run([sys.executable, str(expand_script), str(raw_swimlane_dir), str(compiled_dir), str(expanded_dir)], check=True)

    subprocess.run([sys.executable, "-m", "simpler_setup.tools.swimlane_converter", str(expanded_dir), "-o", str(out_json_path)], check=True)

    trace = json.loads(out_json_path.read_text(encoding="utf-8"))
    events = trace.get("traceEvents", trace if isinstance(trace, list) else [])
    x_events = [e for e in events if isinstance(e, dict) and e.get("ph") == "X"]
    func_neg1 = sum(1 for ev in x_events if "FuncId:-1" in str((ev.get("args") or {}).get("event-hint", "")))
    anon_tasks = sum(1 for ev in x_events if str(ev.get("name", "")).startswith(("task(g", "task_spmd(g")))
    if func_neg1 > 0 or anon_tasks > 0:
        out_json_path.unlink(missing_ok=True)
        raise RuntimeError(f"Swimlane multi-color audit failed (FuncId:-1={func_neg1}, anonymous={anon_tasks}); deleted invalid JSON.")
    return {
        "swimlane_json": str(out_json_path),
        "x_event_count": len(x_events),
        "func_id_neg1_count": func_neg1,
        "anonymous_task_count": anon_tasks,
    }
