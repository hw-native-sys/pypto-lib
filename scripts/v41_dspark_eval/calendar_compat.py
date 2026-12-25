# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Migrate the legacy DSpark outer Calendar selection to the A5 HBG native binder."""

from __future__ import annotations

import ast
from contextlib import contextmanager
from functools import wraps
import hashlib
import inspect
import os
from pathlib import Path
from textwrap import dedent


# Recognize the old PyPTO setter exactly. A changed setter may carry additional options.
_SETTER = """\
options = run_config.run_options() if isinstance(run_config, RunConfig) else run_config
call_config.outer_calendar_hash = options.outer_calendar_hash if options is not None else 0
if options is not None:
    call_config.calendar_pgo_mode = options.calendar_pgo_mode
"""
_OLD_SUBMIT = """\
def _submit_chip(orch, chip, args, config, *, outer_calendar_hash=None, **kwargs):
    submit = orch.submit_next_level_group if "workers" in kwargs else orch.submit_next_level
    default_bucket = config.outer_calendar_hash
    if outer_calendar_hash is None and default_bucket is not None:
        return submit(chip, args, config, **kwargs)
    config.outer_calendar_hash = 0 if outer_calendar_hash is None else outer_calendar_hash
    try:
        return submit(chip, args, config, **kwargs)
    finally:
        config.outer_calendar_hash = default_bucket
"""
_NEW_SUBMIT = """\
def _submit_chip(orch, chip, args, config, *, outer_calendar_hash, **kwargs):
    # The native entry selects the same bucket from the two per-member token counts.
    if outer_calendar_hash not in ((0,) if "workers" in kwargs else (0, 1, 2, 3)):
        raise ValueError("Unsupported DSpark outer Calendar bucket")
    submit = orch.submit_next_level_group if "workers" in kwargs else orch.submit_next_level
    return submit(chip, args, config, **kwargs)
"""
_ENTRY = "void aicpu_orchestration_entry(const ChipTaskArgs& orch_args) {"
_COUNTS = """\
    int32_t local_moe_tokens = orch_args.scalar<int32_t>(0);
    int32_t local_attn_tokens = orch_args.scalar<int32_t>(1);
"""
_BUCKET = "    rt_set_outer_calendar_hash(2ULL * (local_attn_tokens <= 0) + (local_moe_tokens <= 0));\n"


def _needs_migration(config_type, setter) -> bool:
    if hasattr(config_type, "outer_calendar_hash") or setter is None:
        return False
    fn = inspect.unwrap(setter)
    if "outer_calendar_hash" not in fn.__code__.co_names:
        return False
    body = ast.parse(dedent(inspect.getsource(fn))).body[0].body
    if isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body = body[1:]  # docstring
    if (not hasattr(config_type, "calendar_pgo_mode")
            or ast.dump(ast.Module(body, [])) != ast.dump(ast.parse(_SETTER))):
        raise ValueError("Unrecognized PyPTO Calendar override contract")
    return True


def _runner():
    if os.environ.get("V41_EVAL_VERSION_MODE") != "latest":
        return None
    from pypto.runtime import distributed_runner
    from simpler.task_interface import CallConfig

    setter = getattr(distributed_runner, "_apply_dispatch_overrides", None)
    return distributed_runner if _needs_migration(CallConfig, setter) else None


def identity() -> str | None:
    """Bind both local and portable artifacts to the migration only when it is active."""
    if _runner() is None:
        return None
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _chip(cfg):
    if cfg.engram_mode == "device-full":
        mode = cfg.ep_mode, cfg.eplb, cfg.accept_control, cfg.routing_mode, cfg.lm_head_tp
        if mode == (8, False, False, "real", 8):
            return "l2_decode_fwd_dspark"
        # Native control specialization selects the same single uniform
        # group for each expert topology. Check the actual codegen below.
        if cfg.accept_control and cfg.ep_mode in (8, 16, 32, 64):
            return "l2_decode_fwd_dspark_eval"
    return None


def _host_source(source, chip):
    """Check both scalar ABIs and the exact rank-dependent bucket before moving it."""
    head, sep, tail = source.partition("def _submit_chip(")
    if not sep or ast.dump(ast.parse(sep + tail)) != ast.dump(ast.parse(_OLD_SUBMIT)):
        raise ValueError("Unexpected DSpark HOST submission helper")
    calls = [f'_submit_chip(orch, callables["{chip}"], _ta_0, config, workers=_ta_0_workers, '
             'outer_calendar_hash=0)']
    groups = [("_ta_0", "first")]
    if chip == "l2_decode_fwd_dspark":
        calls.append(f'_submit_chip(orch, callables["{chip}"], _ta_1, config, worker=rank__idx_v0, '
                     'outer_calendar_hash=outer_hash__ssa_v0)')
        groups.append(("_ta_1", "local"))
        for expression in (
            "attn_empty__ssa_v0 = int((int(local_attn_tokens__ssa_v0) <= 0))",
            "moe_empty__ssa_v0 = int((int(local_moe_tokens__ssa_v0) <= 0))",
            "outer_hash__ssa_v0 = ((attn_empty__ssa_v0 * 2) + moe_empty__ssa_v0)",
        ):
            if head.count(expression) != 1:
                raise ValueError("Unexpected DSpark rank-dependent bucket")
    for args, prefix in groups:
        scalars = [line.strip() for line in head.splitlines() if line.strip().startswith(f"{args}.add_scalar(")]
        if scalars[:2] != [f"{args}.add_scalar({prefix}_{kind}_tokens__ssa_v0)" for kind in ("moe", "attn")]:
            raise ValueError("Unexpected DSpark token scalar order")
    if head.count("_submit_chip(") != len(calls) or any(head.count(item) != 1 for item in calls):
        raise ValueError("Unexpected DSpark outer Calendar dispatch")
    return head + _NEW_SUBMIT


def _native_source(source, chip):
    if (source.count(_ENTRY) != 1 or source.count(_COUNTS) != 1
            or _COUNTS not in source.partition(_ENTRY)[2] or "rt_set_outer_calendar_hash" in source):
        raise ValueError("Unexpected DSpark native Calendar entry")
    # Controlled replay has only a uniform SPMD group, whose explicit bucket is always zero.
    return source.replace(_COUNTS, _COUNTS + _native_bucket(chip))


def _native_bucket(chip):
    return _BUCKET if chip == "l2_decode_fwd_dspark" else "    rt_set_outer_calendar_hash(0);\n"


def _paths(directory, chip):
    return (directory / "orchestration/host_orch.py",
            directory / "next_levels" / chip / "orchestration" / f"{chip}.cpp")


def prepare(directory: Path, cfg) -> bool:
    """Migrate only private codegen outputs before building the native binaries."""
    chip = _chip(cfg)
    if chip is None or _runner() is None:
        return False
    host, native = _paths(directory, chip)
    if (directory / "binary_manifest.json").exists() or (native.parent.parent / "prebuilt").exists():
        raise ValueError("Calendar migration requires fresh codegen before prebuild")
    updated_host = _host_source(host.read_text(), chip)
    updated_native = _native_source(native.read_text(), chip)
    native.write_text(updated_native)
    host.write_text(updated_host)
    return True


@contextmanager
def dispatch(directory: Path, cfg, run_config):
    """Only translate this session's default override. Preserve the real native CallConfig."""
    chip = _chip(cfg)
    runner = _runner() if chip is not None else None
    if runner is None:
        yield
        return
    host, native = _paths(directory, chip)
    if (not host.read_text().endswith(_NEW_SUBMIT)
            or _COUNTS + _native_bucket(chip) not in native.read_text()):
        raise ValueError("Missing native DSpark outer Calendar migration. Rerun prepare")
    original = runner._apply_dispatch_overrides
    session_config = run_config

    @wraps(original)
    def apply(call_config, run_config):
        if run_config is not session_config:
            return original(call_config, run_config)
        options = run_config.run_options()
        if options.outer_calendar_hash != 0:
            raise ValueError("Cannot override a native DSpark outer Calendar bucket")
        call_config.calendar_pgo_mode = options.calendar_pgo_mode

    runner._apply_dispatch_overrides = apply
    try:
        yield
    finally:
        runner._apply_dispatch_overrides = original
