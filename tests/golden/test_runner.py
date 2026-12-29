# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Unit tests for the ``golden_data`` cache read-back in :func:`golden.run`.

These tests mock out ``pypto.ir.compile`` and ``golden.runner._dispatch``
so they run without a device.
"""

import ctypes
import hashlib
import inspect
import mmap
import os
import shutil
import struct
import subprocess
import sys
import types
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch
from golden import ScalarSpec, TensorSpec, run
from golden.runner import (
    RunResult,
    _bench_loop_sizes,
    _format_stale_paths,
    _fresh_compile_config,
    normalize_config,
    _ordered_args,
    _prepare_inputs,
    _report_bench,
    _report_l3_per_rank,
    _report_raw_samples,
    _report_task_slots,
    _resident_loop_sizes,
    _run_benchmark,
    _run_benchmark_l3,
    _reload_from_dir,
    _run_l3_resident,
    _save_tensors,
    _setup_runtime_dir,
    _share_in_place,
    _stale_cpps,
    _validate_compiled_spec_abi,
)


@pytest.mark.parametrize("platform", ["a5", "a5sim", "a2a3"])
def test_fresh_compile_platform_default(platform, monkeypatch):
    from pypto.pypto_core import passes

    monkeypatch.delenv("PYPTO_LIB_A5_RUNTIME", raising=False)
    cfg = normalize_config(dict(platform=platform))
    with _fresh_compile_config(cfg) as compile_cfg:
        assert compile_cfg is cfg
        assert passes.PassContext.current() is None
    with _fresh_compile_config(cfg, "host_build_graph"):
        ctx = passes.PassContext.current()
        if platform == "a2a3":
            assert ctx is None
        else:
            assert ctx.get_runtime() == passes.RuntimeKind.HOST_BUILD_GRAPH
    assert passes.PassContext.current() is None


def test_fresh_compile_a5_overrides(monkeypatch):
    from pypto.pypto_core import passes

    cfg = normalize_config(dict(platform="a5", memory_planner=passes.MemoryPlanner.PTOAS))
    monkeypatch.setenv("PYPTO_LIB_A5_RUNTIME", "tensormap_and_ringbuffer")
    with _fresh_compile_config(cfg, "host_build_graph") as compile_cfg:
        ctx = passes.PassContext.current()
        assert ctx.get_runtime() == passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER
        assert ctx.get_memory_planner() == passes.MemoryPlanner.PTOAS
        assert compile_cfg.memory_planner is None
    assert cfg.memory_planner == passes.MemoryPlanner.PTOAS
    with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):
        with _fresh_compile_config(cfg, "host_build_graph") as compile_cfg:
            assert compile_cfg is cfg
            assert passes.PassContext.current().get_runtime() == passes.RuntimeKind.HOST_BUILD_GRAPH



def test_a5_artifact_runtime_reads_selected_chip_metadata_without_execution(tmp_path, capsys):
    from golden.runner import _report_a5_artifact_runtime

    for name, value in (("one", "'percounter'"), ("two", "get_dynamic_runtime()")):
        chip_dir = tmp_path / "next_levels" / name
        chip_dir.mkdir(parents=True)
        (chip_dir / "kernel_config.py").write_text(
            f"RUNTIME_CONFIG = {{'runtime': {value}}}\nraise AssertionError('must only read metadata')\n"
        )
    cfg = types.SimpleNamespace(distributed_config=types.SimpleNamespace(device_ids=[4, 6]))
    _report_a5_artifact_runtime(None, tmp_path, cfg)
    report = capsys.readouterr().out
    assert "devices=[4, 6]" in report and "'one': 'percounter'" in report and "'two': 'unknown'" in report


def test_a5_artifact_runtime_prefers_loaded_single_chip_runtime(tmp_path, capsys):
    from golden.runner import _report_a5_artifact_runtime

    cfg = types.SimpleNamespace(distributed_config=None, device_id=3)
    compiled = types.SimpleNamespace(_runtime_name="tensormap_and_ringbuffer")
    _report_a5_artifact_runtime(compiled, tmp_path, cfg)
    assert "tensormap_and_ringbuffer" in capsys.readouterr().out


@pytest.mark.parametrize("limit, target, shard, eligible", [
    ("count", "rank", "rank", True),
    ("count", "rank", "0, rank", True),  # Unrolled round.
    ("count", "rank", "2, rank", True),
    ("count", "rank", "-1, rank", False),
    ("count", "rank", "dynamic, rank", False),
    ("count", "rank", "False, rank", False),
    ("2", "rank", "rank", False),  # Partial group.
    ("count", "0", "rank", False),  # All work goes to one worker.
    ("count", "rank", "0", False),  # Writes can serialize ranks.
])
def test_rank_start_requires_independent_full_rank_loop(tmp_path, limit, target, shard, eligible):
    from golden.runner import _is_collective_schedule

    path = tmp_path / "host_orch.py"
    path.write_text(f"""\
def entry(orch, world_size):
    with (_domain_provider or orch.allocate_domain)(workers=[*range(world_size)]):
        count = world_size
        for rank in range(0, {limit}, 1):
            out = tensors["out"][{shard}, :]
            add_chip_tensor_arg(args, orch._worker, out, TensorArgType.INOUT)
            _submit_chip(orch, fn, args, config, {target})
""")
    assert _is_collective_schedule(path, 4) is eligible


@pytest.mark.parametrize("limit, change, eligible", [
    ("count", "", True),
    ("2", "", False),
    ("count", "rank = 0", False),
    ("count", "if rank: out = tensors['x'][0, 0]", False),
    ("count", "if rank: add_chip_tensor_arg(args, orch._worker, shared, TensorArgType.INOUT)", False),
    ("count", "rank and add_chip_tensor_arg(args, orch._worker, shared, TensorArgType.INOUT)", False),
    ("count", "args.append(out := shared)", False),
    ("count", "args.add_tensor(make_tensor_arg(orch._worker, out), TensorArgType.INOUT)", True),
    ("count", "args.add_tensor(make_tensor_arg(orch._worker, shared), TensorArgType.INOUT)", False),
    ("count", "args.add_tensor(domain[rank].buffers[key].tensor(), TensorArgType.INOUT)", True),
    ("count", "args.add_tensor(domain[0].buffers[key].tensor(), TensorArgType.INOUT)", False),
])
def test_rank_start_checks_each_sibling_rank_loop(tmp_path, limit, change, eligible):
    from golden.runner import _is_collective_schedule

    path = tmp_path / "host_orch.py"
    path.write_text(f"""\
def entry(orch, world_size):
    for rank in range(world_size):
        _submit_chip(orch, attention, args, config, rank)
    count = world_size
    for rank in range(0, {limit}, 1):
        out = tensors["x"][0, rank]
        {change}
        add_chip_tensor_arg(args, orch._worker, out, TensorArgType.INOUT)
        _submit_chip(orch, moe, args, config, rank)
""")
    assert _is_collective_schedule(path, 4) is eligible


@pytest.mark.parametrize("world_size", [2, 4])
@pytest.mark.parametrize("index, rounds, ranks, shard, eligible", [
    ("step", "2", "count", "step, rank", True),
    ("step", "dynamic_rounds", "count", "step, rank", False),
    ("step", "2", "1", "step, rank", False),
    ("step", "2", "count", "step, 0", False),
    ("step", "2", "count", "other, rank", False),
    ("rank", "2", "count", "rank", False),  # Inner loop shadows the round.
])
def test_rank_start_static_rounds(tmp_path, world_size, index, rounds, ranks, shard, eligible):
    from golden.runner import _is_collective_schedule

    path = tmp_path / "host_orch.py"
    path.write_text(f"""\
def entry(orch, world_size):
    with (_domain_provider or orch.allocate_domain)(workers=[*range(world_size)]):
        for {index} in range(0, {rounds}, 1):
            count = world_size
            for rank in range(0, {ranks}, 1):
                tensors["out"] = tensors["x_next"][{shard}, :]
                tensors["state"] = tensors["retired_signals"][rank, :]
                add_chip_tensor_arg(args, orch._worker, tensors["out"], TensorArgType.INOUT)
                add_chip_tensor_arg(args, orch._worker, tensors["state"], TensorArgType.INOUT)
                _submit_chip(orch, fn, args, config, rank)
""")
    assert _is_collective_schedule(path, world_size) is eligible


@pytest.mark.parametrize("before, after, eligible", [
    ("(__ref_1,)", "(__ref_1, __ref_2)", True),
    ("prepare_rank_column", "other", False),
    ("tensors['x'][r,", "tensors['x'][0,", False),
    ("tensors['x'][r,", "tensors['other'][r,", False),
    ("tensors['row'] = __rank", "tensors['other'] = __rank", False),
    ("[0][r]", "[0][0]", False),
    ("[1][r]", "[1][0]", False),
    ("else tensors['row']", "else shared", False),
    ("[__ref][r]", "[__ref][0]", False),
    ("add_tensor(__token", "add_tensor(shared", False),
    ("_submit_chip(", "if r: _submit_chip(", False),
])
def test_rank_start_prepared_columns_and_external_windows(tmp_path, before, after, eligible):
    from golden.runner import _is_collective_schedule

    # DistributedCodegen prepares a host view and its wire descriptor together.
    source = """\
def entry(orch, world_size):
    __rank_column_row = prepare_rank_column(callables, orch._worker, 'host.row', tensors['x'], (2, 4)) if 2 > 0 else None
    for r in range(0, 2, 1):
        if __rank_column_row is None:
            tensors['row'] = tensors['x'][r, 0:4]
        else:
            tensors['row'] = __rank_column_row[0][r]
        _ta_0 = TaskArgs()
        add_chip_tensor_arg(_ta_0, orch._worker,
                            __rank_column_row[1][r] if __rank_column_row is not None else tensors['row'],
                            TensorArgType.INOUT, callables, 'chip', 0)
        for __ref in dict.fromkeys((__ref_1,)):
            __token = tensors['.domain_tokens'][__ref][r].tensor((1,), DataType.INT32)
            _ta_0.add_tensor(__token, TensorArgType.INOUT)
        _submit_chip(orch, callables['chip'], _ta_0, config, r)
"""
    assert source.count(before) == 1
    path = tmp_path / "host_orch.py"
    path.write_text(source.replace(before, after))
    assert _is_collective_schedule(path, 2) is eligible


@pytest.mark.parametrize(("before", "after", "eligible"), [
    ("range(2)", "range(2)", True),
    ("range(2)", "range(1)", False),
    ("[rank, :]", "[0, :]", False),
    ("config, rank)", "config, 0)", False),
    ("append((_ta_0", "append((other", False),
    ("workers=list(__group_workers_rank)", "workers=[0]", False),
    ("if __group_args_rank is not None:", "if rank: ", False),
    ("_submit_chip_group(orch, callables['decode']", "_submit_chip_group(orch, callables['other']", False),
])
def test_dspark_group_and_fallback_require_the_same_rank_bindings(tmp_path, before, after, eligible):
    from golden.runner import _is_collective_schedule

    # Reduced DP=EP=2 DSpark HOST from the grouped code generator (23808bd86).
    source = """\
def entry(orch, world_size):
    __group_workers_rank = range(2)
    __group_args_rank = [] if _can_group_chip_dispatch(orch, __group_workers_rank, tensors, (
        ('kv', True, True),
    )) else None
    for rank in __group_workers_rank:
        tensors['row'] = tensors['kv'][rank, :]
        _ta_0 = TaskArgs()
        add_chip_tensor_arg(_ta_0, orch._worker, tensors['row'], TensorArgType.INOUT, callables, 'decode', 0)
        if __group_args_rank is None:
            _submit_chip(orch, callables['decode'], _ta_0, config, rank)
        else:
            __group_args_rank.append((_ta_0, None))
    if __group_args_rank is not None:
        _submit_chip_group(orch, callables['decode'], __group_args_rank, config, workers=list(__group_workers_rank))
"""
    assert source.count(before) == 1
    path = tmp_path / "host_orch.py"
    path.write_text(source.replace(before, after))
    assert _is_collective_schedule(path, 2) is eligible


@pytest.mark.parametrize("runtime_metadata", [True, False])
def test_a5_host_graph_uses_unmodified_worker(tmp_path, runtime_metadata):
    from golden.runner import _rank_start

    if runtime_metadata:
        chip = tmp_path / "next_levels" / "chip"
        chip.mkdir(parents=True)
        (chip / "kernel_config.py").write_text("RUNTIME_CONFIG = {'runtime': 'host_build_graph'}\n")
    dc = types.SimpleNamespace(device_ids=[3, 1])
    compiled = types.SimpleNamespace(_distributed_config=dc, output_dir=tmp_path)
    factory = MagicMock()
    distributed_runner = types.SimpleNamespace(_construct_worker=factory)
    with (
        patch.object(sys.modules["pypto.runtime"], "distributed_runner", distributed_runner, create=True),
        patch("golden.runner._is_collective_schedule", return_value=True),
        patch("golden.runner._build_rank_start_adapter") as build,
        _rank_start(compiled, types.SimpleNamespace(platform="a5")),
    ):
        worker = distributed_runner._construct_worker(dc, "a5", "host_build_graph")
        worker._start_hierarchical()
    build.assert_not_called()
    factory.assert_called_once_with(dc, "a5", "host_build_graph")
    worker._ensure_comm_base.assert_not_called()
    assert distributed_runner._construct_worker is factory


@pytest.mark.parametrize("platform, runtime", [
    ("a5", "tensormap_and_ringbuffer"),
    ("a2a3", "host_build_graph"),
    ("a2a3", "tensormap_and_ringbuffer"),
])
def test_rank_start_selects_barrier_and_restores_factory(tmp_path, platform, runtime):
    from golden.runner import _rank_start

    @dataclass
    class Binaries:
        host_path: Path

    class Worker:
        _l3_bins = Binaries(Path("host.so"))

        def _start_hierarchical(self):
            assert self._l3_bins.host_path == adapter

        def _ensure_comm_base(self):
            raise RuntimeError("comm init failed")

    dc = types.SimpleNamespace(device_ids=[3, 1])
    compiled = types.SimpleNamespace(_distributed_config=dc, output_dir=tmp_path)
    factory = MagicMock(return_value=Worker())
    distributed_runner = types.SimpleNamespace(_construct_worker=factory)
    adapter = tmp_path / "adapter.so"
    with (
        patch.object(sys.modules["pypto.runtime"], "distributed_runner", distributed_runner, create=True),
        patch("golden.runner._is_collective_schedule", return_value=True),
        patch("golden.runner._build_rank_start_adapter", return_value=adapter) as build,
        pytest.raises(RuntimeError, match="comm init failed"),
        _rank_start(compiled, types.SimpleNamespace(platform=platform)),
    ):
        worker = distributed_runner._construct_worker(dc, platform, runtime)
        worker._start_hierarchical()
    build.assert_called_once_with(Path("host.so"), tmp_path)
    factory.assert_called_once_with(dc, platform, runtime, use_direct_mpi=False)
    assert distributed_runner._construct_worker is factory


def test_rank_start_rejects_worker_factory_bypass(tmp_path):
    from golden.runner import _rank_start

    dc = types.SimpleNamespace(device_ids=[0, 1])
    compiled = types.SimpleNamespace(_distributed_config=dc, output_dir=tmp_path)
    factory = MagicMock()
    distributed_runner = types.SimpleNamespace(_construct_worker=factory)
    with (
        patch.object(sys.modules["pypto.runtime"], "distributed_runner", distributed_runner, create=True),
        patch("golden.runner._is_collective_schedule", return_value=True),
        pytest.raises(RuntimeError, match="could not install the rank start gate"),
        _rank_start(compiled, types.SimpleNamespace(platform="a2a3")),
    ):
        distributed_runner._construct_worker(object(), "a2a3", "tensormap_and_ringbuffer")
    assert distributed_runner._construct_worker is factory


class _FakeCompiled:
    """Stand-in for CompiledProgram returned by ir.compile()."""

    def __init__(self, output_dir: Path):
        self.output_dir = output_dir


class _FakeParamDirection:
    In = "In"
    Out = "Out"
    InOut = "InOut"


def _l3_info(
    name,
    *,
    shape=None,
    dtype=torch.int32,
    direction=_FakeParamDirection.In,
):
    return types.SimpleNamespace(
        name=name,
        shape=shape,
        dtype=dtype,
        direction=direction,
    )


@contextmanager
def _l3_abi_environment():
    """Install deterministic CPU-only metadata types for L3 ABI tests."""
    dtype_module = types.ModuleType("pypto.ir.compiled_program")
    dtype_module._to_torch_dtype = lambda dtype: dtype
    with (
        patch.object(
            sys.modules["pypto.ir"],
            "ParamDirection",
            _FakeParamDirection,
            create=True,
        ),
        patch.dict(sys.modules, {"pypto.ir.compiled_program": dtype_module}),
        patch("golden.runner._is_l3", return_value=True),
    ):
        yield


def _make_build_dir(tmp_path):
    """A created ``build_output``-style directory for a compiled-artifact double."""
    build = tmp_path / "build"
    build.mkdir(exist_ok=True)
    return build


def _run_config(**kwargs):
    """A real ``RunConfig``, for tests that drive a harness internal directly."""
    from pypto.runtime import RunConfig

    return RunConfig(**kwargs)


def _artifact(output_dir, *infos):
    """A compiled-artifact double exposing *infos* as its parameter metadata."""
    return types.SimpleNamespace(
        output_dir=output_dir,
        _get_metadata=lambda: (list(infos), None, None),
    )


@pytest.fixture
def build_dir(tmp_path):
    """`_make_build_dir` as a fixture, for tests that need no other tmp files."""
    return _make_build_dir(tmp_path)


def _stamped(specs, directions):
    """Apply the direction stamp ``_validate_compiled_spec_abi`` normally copies
    from the compiled artifact, for doubles that expose no parameter metadata."""
    for spec in specs:
        if isinstance(spec, TensorSpec):
            spec.direction = directions[spec.name]
    return specs


@pytest.fixture
def three_kinds_specs():
    """TensorSpec trio covering pure input / pure output / inout."""
    return _stamped([
        TensorSpec("x", [4], torch.float32, init_value=torch.randn),           # pure input
        TensorSpec("y", [4], torch.float32),                                   # pure output
        TensorSpec("state", [4], torch.float32, init_value=torch.zeros),       # inout
    ], {"x": "in", "y": "out", "state": "inout"})


@pytest.fixture
def populated_cache(tmp_path):
    """Populate {tmp_path}/in/ + {tmp_path}/out/ for the three_kinds_specs fixture."""
    x = torch.tensor([1.0, 2.0, 3.0, 4.0])
    state_in = torch.tensor([10.0, 20.0, 30.0, 40.0])
    y_golden = torch.tensor([2.0, 3.0, 4.0, 5.0])
    state_out = torch.tensor([11.0, 22.0, 33.0, 44.0])
    _save_tensors(tmp_path / "in", {"x": x, "state": state_in})
    _save_tensors(tmp_path / "out", {"y": y_golden, "state": state_out})
    return tmp_path


def _patch_compile_and_execute(
    compiled_dir: Path,
    write_outputs_positional=None,
    *,
    fake_execute=None,
):
    """Build context managers that stub out ``ir.compile`` and the dispatch.

    Args:
        compiled_dir: What `compiled.output_dir` should resolve to.
        write_outputs_positional: Optional list whose entries correspond 1:1 to
            the dispatched args (matching the order of ``specs``).  Non-None
            entries are copied in-place into the corresponding tensor,
            simulating a correct kernel.  Ignored when ``fake_execute`` is
            given.
        fake_execute: Optional fully custom dispatch side effect
            ``(work_dir, args, **kwargs) -> None``.  Use when a test needs to
            observe args or run logic beyond the simple per-position copy that
            ``write_outputs_positional`` supports.
    """
    fake = _FakeCompiled(compiled_dir)

    if fake_execute is None:
        def fake_execute(work_dir, tensors, **kwargs):
            if write_outputs_positional is None:
                return
            for tensor, value in zip(tensors, write_outputs_positional, strict=True):
                if value is not None:
                    tensor[:] = value

    return (
        patch("pypto.ir.compile", return_value=fake),
        patch("golden.runner._dispatch", side_effect=_as_dispatch(fake_execute)),
    )


def _patch_reload(prebuilt: Path):
    """Stub the runtime_dir reload with a handle pointing at *prebuilt*."""
    return patch("golden.runner._reload_from_dir", return_value=_FakeCompiled(prebuilt))


def _as_dispatch(fake_execute):
    """Adapt a ``(work_dir, args, **kwargs)`` double onto ``_dispatch``'s signature.

    ``_dispatch`` takes the compiled handle and the tensors by name; the doubles
    predate it and read the args positionally, which is what ``_ordered_args``
    builds.
    """
    def _dispatch(compiled, specs, tensors, scalar_specs_eff, cfg):
        ordered = _ordered_args(specs, tensors, scalar_specs_eff, ctypes_scalars=True)
        fake_execute(compiled.output_dir, ordered, config=cfg)

    return _dispatch


class TestGoldenDataCacheHit:
    """``golden_data`` points at a complete cache: skip generate + compute."""

    def test_hit_skips_generate_and_golden_fn(self, populated_cache, three_kinds_specs, build_dir):
        """With cache hit: create_tensor and golden_fn must not run; validate passes."""

        # Simulate a correct kernel: it writes the cached golden values back into
        # the y and state tensors so validate_golden passes.
        y_golden = torch.tensor([2.0, 3.0, 4.0, 5.0])
        state_out = torch.tensor([11.0, 22.0, 33.0, 44.0])
        write_outputs = [None, y_golden, state_out]  # [x, y, state]

        def golden_fn_should_not_run(tensors):
            pytest.fail("golden_fn must not run when golden_data is a complete cache")

        def _no_create_tensor(self):
            pytest.fail(f"TensorSpec.create_tensor must not run for {self.name}")

        compile_p, exec_p = _patch_compile_and_execute(build_dir, write_outputs)
        with compile_p, exec_p, patch.object(TensorSpec, "create_tensor", _no_create_tensor):
            r = run(
                fn=object(),
                specs=three_kinds_specs,
                golden_fn=golden_fn_should_not_run,
                golden_data=str(populated_cache),
            )

        assert r.passed, f"unexpected failure: {r.error}"
        # Read-only: no data/ written under compiled.output_dir.
        assert not (build_dir / "data").exists()

    def test_hit_without_golden_fn_still_validates(
        self, populated_cache, three_kinds_specs, build_dir,
    ):
        """golden_fn=None + golden_data set → validation still runs via loaded out/."""

        # Same setup as the previous test but no golden_fn.
        y_golden = torch.tensor([2.0, 3.0, 4.0, 5.0])
        state_out = torch.tensor([11.0, 22.0, 33.0, 44.0])
        write_outputs = [None, y_golden, state_out]

        compile_p, exec_p = _patch_compile_and_execute(build_dir, write_outputs)
        with compile_p, exec_p:
            r = run(
                fn=object(),
                specs=three_kinds_specs,
                golden_fn=None,
                golden_data=str(populated_cache),
            )

        assert r.passed, f"unexpected failure: {r.error}"

    def test_hit_with_mismatched_device_output_fails(
        self, populated_cache, three_kinds_specs, build_dir,
    ):
        """If device writes values that differ from cached golden → validation fails."""

        bad_y = torch.full((4,), 99.0)
        bad_state = torch.full((4,), -1.0)
        write_outputs = [None, bad_y, bad_state]

        compile_p, exec_p = _patch_compile_and_execute(build_dir, write_outputs)
        with compile_p, exec_p:
            r = run(
                fn=object(),
                specs=three_kinds_specs,
                golden_fn=None,
                golden_data=str(populated_cache),
            )

        assert not r.passed
        assert "does not match golden" in (r.error or "")

    def test_hit_loads_inout_initial_value_from_in(
        self, populated_cache, three_kinds_specs, build_dir,
    ):
        """Verify that the tensor handed to execute_compiled for the inout "state"
        is the value from in/state.pt, not a freshly created one."""

        observed: dict[str, torch.Tensor] = {}

        def capture_execute(work_dir, tensors, **kwargs):
            # Positions: 0=x, 1=y, 2=state  (per three_kinds_specs order)
            observed["x"] = tensors[0].clone()
            observed["state"] = tensors[2].clone()
            # Make validate_golden pass so we reach the end.
            tensors[1][:] = torch.tensor([2.0, 3.0, 4.0, 5.0])    # y_golden
            tensors[2][:] = torch.tensor([11.0, 22.0, 33.0, 44.0])  # state_out

        fake = _FakeCompiled(build_dir)
        with patch("pypto.ir.compile", return_value=fake), \
             patch("golden.runner._dispatch", side_effect=_as_dispatch(capture_execute)):
            r = run(
                fn=object(),
                specs=three_kinds_specs,
                golden_fn=None,
                golden_data=str(populated_cache),
            )

        assert r.passed
        torch.testing.assert_close(observed["x"], torch.tensor([1.0, 2.0, 3.0, 4.0]))
        # Inout's initial value was loaded from in/state.pt.
        torch.testing.assert_close(observed["state"], torch.tensor([10.0, 20.0, 30.0, 40.0]))


class TestGoldenDataCacheMiss:
    """``golden_data`` is set but incomplete: RunResult fails immediately."""

    def test_empty_dir_lists_all_missing(self, three_kinds_specs, tmp_path):
        empty = tmp_path / "empty_cache"
        empty.mkdir()
        compiled_dir = _make_build_dir(tmp_path)
        compile_p, exec_p = _patch_compile_and_execute(compiled_dir)
        with compile_p, exec_p:
            r = run(
                fn=object(),
                specs=three_kinds_specs,
                golden_fn=lambda t: None,
                golden_data=str(empty),
            )

        assert not r.passed
        assert "golden_data is missing files" in (r.error or "")
        # All required files named in the error.
        for frag in ["x.pt", "y.pt", "state.pt"]:
            assert frag in r.error

    def test_partial_cache_still_fails(self, three_kinds_specs, tmp_path):
        """If out/ exists but in/ does not → still fail, and report the missing in/ paths."""
        partial = tmp_path / "partial"
        _save_tensors(partial / "out", {
            "y": torch.zeros(4),
            "state": torch.zeros(4),
        })
        compiled_dir = _make_build_dir(tmp_path)
        compile_p, exec_p = _patch_compile_and_execute(compiled_dir)
        with compile_p, exec_p:
            r = run(
                fn=object(),
                specs=three_kinds_specs,
                golden_fn=None,
                golden_data=str(partial),
            )

        assert not r.passed
        assert "golden_data is missing files" in (r.error or "")
        assert str(partial / "in" / "x.pt") in r.error
        assert str(partial / "in" / "state.pt") in r.error

    def test_missing_dir_fails_before_compile(self, three_kinds_specs, tmp_path):
        missing = tmp_path / "does_not_exist"
        with patch("pypto.ir.compile") as compile_mock:
            r = run(
                fn=object(),
                specs=three_kinds_specs,
                golden_fn=None,
                golden_data=str(missing),
            )

        assert not r.passed
        assert "golden_data is not a directory" in (r.error or "")
        compile_mock.assert_not_called()


class TestGoldenDataInputsOnly:
    """``golden_data`` holds ``in/`` but no ``out/``: a capture from a program
    with no ``golden_fn``."""

    @pytest.fixture
    def inputs_only_cache(self, tmp_path):
        cache = tmp_path / "inputs_only"
        _save_tensors(cache / "in", {
            "x": torch.tensor([1.0, 2.0, 3.0, 4.0]),
            "state": torch.tensor([10.0, 20.0, 30.0, 40.0]),
        })
        return cache

    def test_without_golden_fn_replays_inputs_and_skips_validation(
        self, inputs_only_cache, three_kinds_specs, tmp_path, capsys,
    ):
        observed = {}

        def fake_execute(work_dir, tensors, **_kwargs):
            observed["x"] = tensors[0].clone()
            observed["state"] = tensors[2].clone()
            tensors[1][:] = torch.full_like(tensors[1], 9999.0)

        compiled_dir = _make_build_dir(tmp_path)
        compile_p, exec_p = _patch_compile_and_execute(compiled_dir, fake_execute=fake_execute)
        with compile_p, exec_p, patch("golden.runner._validate") as validate_mock:
            r = run(
                fn=object(),
                specs=three_kinds_specs,
                golden_fn=None,
                golden_data=str(inputs_only_cache),
            )

        assert r.passed, f"unexpected failure: {r.error}"
        validate_mock.assert_not_called()
        torch.testing.assert_close(observed["x"], torch.tensor([1.0, 2.0, 3.0, 4.0]))
        torch.testing.assert_close(observed["state"], torch.tensor([10.0, 20.0, 30.0, 40.0]))
        assert not (inputs_only_cache / "out").exists()
        out = capsys.readouterr().out
        assert "golden_data has no out/: reusing inputs only" in out
        assert "validation skipped: golden_data has no out/" in out

    def test_with_golden_fn_still_requires_out(
        self, inputs_only_cache, three_kinds_specs, tmp_path,
    ):
        compiled_dir = _make_build_dir(tmp_path)
        compile_p, exec_p = _patch_compile_and_execute(compiled_dir)
        with compile_p, exec_p:
            r = run(
                fn=object(),
                specs=three_kinds_specs,
                golden_fn=lambda t: None,
                golden_data=str(inputs_only_cache),
            )

        assert not r.passed
        assert "golden_data is missing files" in (r.error or "")
        assert str(inputs_only_cache / "out" / "y.pt") in r.error
        assert str(inputs_only_cache / "in" / "x.pt") not in r.error


class TestGoldenFnPath:
    """No ``golden_data`` — the classic path that generates inputs, calls
    ``golden_fn``, and persists ``data/in/`` + ``data/out/`` under the
    compiled output directory."""

    def test_golden_fn_called_and_matches(self, three_kinds_specs, build_dir):
        """``golden_fn`` runs, writes expected outputs, and validation passes."""

        # golden_fn is called with a {name: tensor} dict — mutate y/state in place.
        def golden_fn(tensors):
            tensors["y"][:] = tensors["x"] + 1
            tensors["state"][:] = tensors["state"] + 100

        # execute_compiled must write the same values to the actual tensors.
        def fake_execute(work_dir, tensors, **_kwargs):
            # tensors positional: [x, y, state]; state was zero-initialized by
            # spec (init_value=torch.zeros), x was random.
            tensors[1][:] = tensors[0] + 1
            tensors[2][:] = tensors[2] + 100

        fake = _FakeCompiled(build_dir)
        with patch("pypto.ir.compile", return_value=fake), \
             patch("golden.runner._dispatch", side_effect=_as_dispatch(fake_execute)):
            r = run(
                fn=object(),
                specs=three_kinds_specs,
                golden_fn=golden_fn,
                save_data=True,
            )

        assert r.passed, f"unexpected failure: {r.error}"
        # Persistence: data/in/ and data/out/ written under compiled.output_dir.
        assert (build_dir / "data" / "in" / "x.pt").is_file()
        assert (build_dir / "data" / "in" / "state.pt").is_file()
        assert (build_dir / "data" / "out" / "y.pt").is_file()
        assert (build_dir / "data" / "out" / "state.pt").is_file()

    def test_golden_fn_sees_cloned_inputs_not_live_tensors(
        self, three_kinds_specs, build_dir,
    ):
        """``golden_fn`` receives a *clone* of inputs, not the live tensors
        handed to ``execute_compiled`` — so device writes don't corrupt the
        golden computation."""

        captured = {}

        def golden_fn(tensors):
            captured["x_ptr"] = tensors["x"].data_ptr()
            tensors["y"][:] = tensors["x"] + 1
            tensors["state"][:] = tensors["state"] + 100

        device_x_ptrs = {}

        def fake_execute(work_dir, tensors, **_kwargs):
            device_x_ptrs["x"] = tensors[0].data_ptr()
            tensors[1][:] = tensors[0] + 1
            tensors[2][:] = tensors[2] + 100

        fake = _FakeCompiled(build_dir)
        with patch("pypto.ir.compile", return_value=fake), \
             patch("golden.runner._dispatch", side_effect=_as_dispatch(fake_execute)):
            r = run(
                fn=object(),
                specs=three_kinds_specs,
                golden_fn=golden_fn,
            )

        assert r.passed
        # The golden_fn copy must not share storage with the device tensor.
        assert captured["x_ptr"] != device_x_ptrs["x"]

    def test_golden_fn_mismatch_fails(self, three_kinds_specs, build_dir):
        """Device output diverges from golden_fn output → FAIL."""

        def golden_fn(tensors):
            tensors["y"][:] = tensors["x"] + 1
            tensors["state"][:] = tensors["state"] + 100

        def bad_execute(work_dir, tensors, **_kwargs):
            tensors[1][:] = tensors[0] - 99  # wrong
            tensors[2][:] = tensors[2] + 100

        fake = _FakeCompiled(build_dir)
        with patch("pypto.ir.compile", return_value=fake), \
             patch("golden.runner._dispatch", side_effect=_as_dispatch(bad_execute)):
            r = run(
                fn=object(),
                specs=three_kinds_specs,
                golden_fn=golden_fn,
            )

        assert not r.passed
        assert "does not match golden" in (r.error or "")


class TestSaveData:
    """``save_data=False`` skips the ``data/`` snapshot but still validates."""

    def test_save_data_false_skips_persist_but_validates(
        self, three_kinds_specs, build_dir,
    ):
        """With save_data=False: validation runs against the in-memory golden,
        but no data/in/ or data/out/ files are written."""

        def golden_fn(tensors):
            tensors["y"][:] = tensors["x"] + 1
            tensors["state"][:] = tensors["state"] + 100

        def fake_execute(_work_dir, tensors, **_kwargs):
            tensors[1][:] = tensors[0] + 1
            tensors[2][:] = tensors[2] + 100

        fake = _FakeCompiled(build_dir)
        with patch("pypto.ir.compile", return_value=fake), \
             patch("golden.runner._dispatch", side_effect=_as_dispatch(fake_execute)):
            r = run(
                fn=object(),
                specs=three_kinds_specs,
                golden_fn=golden_fn,
                save_data=False,
            )

        assert r.passed, f"unexpected failure: {r.error}"
        # Nothing persisted under the compiled output directory.
        assert not (build_dir / "data").exists()


class TestNoValidation:
    """Neither ``golden_fn`` nor ``golden_data`` — validation is skipped."""

    def test_skip_validation_passes_even_on_nonsense_outputs(
        self, three_kinds_specs, build_dir,
    ):

        def fake_execute(work_dir, tensors, **_kwargs):
            tensors[1][:] = torch.full_like(tensors[1], 9999.0)

        fake = _FakeCompiled(build_dir)
        with patch("pypto.ir.compile", return_value=fake), \
             patch("golden.runner._dispatch", side_effect=_as_dispatch(fake_execute)):
            r = run(
                fn=object(),
                specs=three_kinds_specs,
                golden_fn=None,
                golden_data=None,
                save_data=True,
            )

        assert r.passed
        # Inputs are still persisted (classic path), outputs are NOT computed/saved.
        assert (build_dir / "data" / "in" / "x.pt").is_file()
        assert not (build_dir / "data" / "out").exists()


class TestCompileOnly:
    """``compile_only=True`` short-circuits after compile."""

    def test_compile_only_does_not_initialize_tensor_data(self, three_kinds_specs, build_dir):
        initializer = MagicMock(side_effect=AssertionError("compile-only initialized tensor data"))
        for spec in three_kinds_specs:
            spec.init_value = initializer

        with patch("pypto.ir.compile", return_value=_FakeCompiled(build_dir)):
            result = run(fn=object(), specs=three_kinds_specs, compile_only=True)

        assert result.passed
        initializer.assert_not_called()

    def test_compile_only_skips_runtime_and_validation(
        self, three_kinds_specs, build_dir,
    ):
        fake = _FakeCompiled(build_dir)

        def exec_must_not_run(*_args, **_kwargs):
            pytest.fail("execute_compiled must not run when compile_only=True")

        def golden_fn_must_not_run(_tensors):
            pytest.fail("golden_fn must not run when compile_only=True")

        with patch("pypto.ir.compile", return_value=fake), \
             patch("golden.runner._dispatch", side_effect=_as_dispatch(exec_must_not_run)):
            r = run(
                fn=object(),
                specs=three_kinds_specs,
                compile_only=True,
                golden_fn=golden_fn_must_not_run,
            )

        assert r.passed
        assert r.error is None
        # compile_only path must not persist anything under data/.
        assert not (build_dir / "data").exists()

    def test_duplicate_specs_fail_before_compile(self):
        specs = [
            TensorSpec("duplicate", [1], torch.float32),
            ScalarSpec("duplicate", torch.int32, 0),
        ]
        with patch("pypto.ir.compile") as compile_fn:
            result = run(fn=object(), specs=specs, compile_only=True)

        assert not result.passed
        assert "duplicate spec names" in result.error
        compile_fn.assert_not_called()

    def test_compile_only_validates_exact_l3_abi_before_success(self, build_dir):
        compiled = _artifact(build_dir, _l3_info("x__ssa_v0", shape=[5], dtype=torch.float32))
        specs = [TensorSpec("x", [4], torch.float32)]

        with (
            _l3_abi_environment(),
            patch("pypto.ir.compile", return_value=compiled) as compile_fn,
            patch.object(TensorSpec, "create_tensor") as create_tensor,
            patch("golden.runner._dispatch") as execute,
        ):
            result = run(fn=object(), specs=specs, compile_only=True)

        assert not result.passed
        assert "shape" in (result.error or "")
        compile_fn.assert_called_once()
        create_tensor.assert_not_called()
        execute.assert_not_called()


class TestJitCompilePath:
    def test_marked_scalar_uses_signature_mode_and_runtime_marker(self, build_dir):
        compiled = _FakeCompiled(build_dir)
        fn = types.SimpleNamespace(compile=MagicMock(return_value=compiled))
        runtime_marker = object()

        specs = [
            TensorSpec("x", [4], torch.float32),
            ScalarSpec("num_tokens", torch.int32, 4),
            ScalarSpec("epoch", torch.int32, 0, compile_runtime=True),
        ]
        with (
            patch.object(
                sys.modules["pypto.language"],
                "RUNTIME",
                runtime_marker,
                create=True,
            ),
        ):
            result = run(
                fn,
                specs,
                config={"dump_passes": False, "platform": "a5"},
                compile_only=True,
            )

        assert result.passed, result.error
        compile_call = fn.compile.call_args
        assert compile_call.args == ()
        assert compile_call.kwargs["epoch"] is runtime_marker
        assert compile_call.kwargs["num_tokens"] == 4
        cfg = compile_call.kwargs["config"]
        assert cfg.dump_passes is False
        assert cfg.platform == "a5"

    def test_stepped_scalar_requires_runtime_compilation(self):
        fn = types.SimpleNamespace(compile=MagicMock())
        result = run(
            fn,
            [ScalarSpec("epoch", torch.int32, 0, benchmark_step=1)],
            compile_only=True,
        )

        assert not result.passed
        assert "benchmark_step requires compile_runtime=True" in result.error
        fn.compile.assert_not_called()

    def test_stepped_scalar_rejects_multi_pass_swimlane_before_compile(self):
        fn = types.SimpleNamespace(compile=MagicMock())
        result = run(
            fn,
            [
                ScalarSpec(
                    "epoch", torch.int32, 0,
                    compile_runtime=True, benchmark_step=1,
                )
            ],
            config={"enable_chip_swimlane": 1},
            compile_only=True,
        )

        assert not result.passed
        assert "benchmark_step is incompatible" in (result.error or "")
        assert "enable_chip_swimlane" in (result.error or "")
        fn.compile.assert_not_called()

    def test_duplicate_specs_fail_before_compile(self):
        fn = types.SimpleNamespace(compile=MagicMock())
        specs = [
            TensorSpec("duplicate", [1], torch.float32),
            ScalarSpec("duplicate", torch.int32, 0, compile_runtime=True),
        ]

        result = run(fn, specs, compile_only=True)

        assert not result.passed
        assert "duplicate spec names" in result.error
        fn.compile.assert_not_called()

    @pytest.mark.parametrize(
        "compiled_names",
        [
            ["other__ssa_v0"],
            ["epoch__ssa_v0", "extra__ssa_v0"],
            ["epoch__ssa_v0", "epoch__ssa_v1"],
        ],
    )
    def test_compile_only_validates_l3_parameter_abi(self, build_dir, compiled_names):
        compiled = _artifact(build_dir, *[_l3_info(name) for name in compiled_names])
        fn = types.SimpleNamespace(compile=MagicMock(return_value=compiled))

        with _l3_abi_environment():
            result = run(
                fn,
                [ScalarSpec("epoch", torch.int32, 0, compile_runtime=True)],
                compile_only=True,
            )

        assert not result.passed
        assert "compiled parameter ABI mismatch" in result.error or "collide" in result.error

    @pytest.mark.parametrize(("artifact_shape", "passed"), [([4], True), ([5], False)])
    def test_compile_only_validates_l2_annotation_abi(
        self, build_dir, artifact_shape, passed
    ):
        compiled = _artifact(
            build_dir,
                _l3_info("x__ssa_v0", shape=artifact_shape, dtype=torch.float32),
                _l3_info("epoch__ssa_v0"),
        )
        fn = types.SimpleNamespace(compile=MagicMock(return_value=compiled))
        specs = [
            TensorSpec("x", [4], torch.float32),
            ScalarSpec("epoch", torch.int32, 0, compile_runtime=True),
        ]

        with (
            _l3_abi_environment(),
            patch("golden.runner._is_l3", return_value=False),
            patch.object(TensorSpec, "create_tensor") as create_tensor,
            patch("golden.runner._dispatch") as execute,
        ):
            result = run(fn, specs, compile_only=True)

        assert result.passed is passed
        if not passed:
            assert "shape" in (result.error or "")
        fn.compile.assert_called_once()
        create_tensor.assert_not_called()
        execute.assert_not_called()

    def test_compile_only_rejects_l2_parameter_order_mismatch(self, build_dir):
        compiled = _artifact(
            build_dir,
                _l3_info("b__ssa_v0", shape=[4], dtype=torch.float32),
                _l3_info("a__ssa_v0", shape=[4], dtype=torch.float32),
        )
        fn = types.SimpleNamespace(compile=MagicMock(return_value=compiled))

        with _l3_abi_environment(), patch("golden.runner._is_l3", return_value=False):
            result = run(
                fn,
                [
                    TensorSpec("a", [4], torch.float32),
                    TensorSpec("b", [4], torch.float32),
                ],
                compile_only=True,
            )

        assert not result.passed
        assert "parameter order" in (result.error or "")

    @pytest.mark.parametrize(
        ("target", "shape", "dtype", "direction", "error"),
        [
            ("x", [5], torch.float32, _FakeParamDirection.In, "shape"),
            ("x", [4], torch.int32, _FakeParamDirection.In, "dtype"),
            ("x", None, torch.float32, _FakeParamDirection.In, "expected tensor"),
            ("epoch", [1], torch.int32, _FakeParamDirection.In, "expected scalar"),
            ("epoch", None, torch.int64, _FakeParamDirection.In, "dtype"),
            ("epoch", None, torch.int32, _FakeParamDirection.InOut, "direction"),
        ],
    )
    def test_compile_only_validates_exact_l3_parameter_abi(
        self,
        build_dir,
        target,
        shape,
        dtype,
        direction,
        error,
    ):
        """Signature compilation must not hide a stale tensor/scalar spec."""
        infos = {
            "x": _l3_info("x__ssa_v0", shape=[4], dtype=torch.float32),
            "epoch": _l3_info("epoch__ssa_v0"),
        }
        infos[target] = _l3_info(
            f"{target}__ssa_v0",
            shape=shape,
            dtype=dtype,
            direction=direction,
        )
        compiled = types.SimpleNamespace(
            output_dir=build_dir,
            _get_metadata=lambda: ([infos["x"], infos["epoch"]], None, None),
        )
        fn = types.SimpleNamespace(compile=MagicMock(return_value=compiled))
        specs = [
            TensorSpec("x", [4], torch.float32),
            ScalarSpec("epoch", torch.int32, 0, compile_runtime=True),
        ]

        with (
            _l3_abi_environment(),
            patch.object(TensorSpec, "create_tensor") as create_tensor,
            patch("golden.runner._dispatch") as execute,
        ):
            result = run(fn, specs, compile_only=True)

        assert not result.passed
        assert error in (result.error or "")
        fn.compile.assert_called_once()
        create_tensor.assert_not_called()
        execute.assert_not_called()

    def test_compile_only_accepts_dynamic_l3_tensor_dimension(self, build_dir):
        compiled = _artifact(
            build_dir,
                _l3_info("x__ssa_v0", shape=[-1], dtype=torch.float32),
                _l3_info(
                "state__ssa_v0",
                shape=[4],
                dtype=torch.float32,
                direction=_FakeParamDirection.InOut,
                ),
                _l3_info("epoch__ssa_v0"),
        )
        fn = types.SimpleNamespace(compile=MagicMock(return_value=compiled))

        with _l3_abi_environment():
            result = run(
                fn,
                [
                    TensorSpec("x", [4], torch.float32),
                    TensorSpec(
                        "state",
                        [4],
                        torch.float32,
                        init_value=torch.zeros,
                    ),
                    ScalarSpec("epoch", torch.int32, 0, compile_runtime=True),
                ],
                compile_only=True,
            )

        assert result.passed, result.error

    def test_signature_compile_uses_cached_static_scalar(self, tmp_path):
        cache = tmp_path / "cache"
        _save_tensors(
            cache / "in",
            {
                "num_tokens": torch.tensor(9, dtype=torch.int32),
                "epoch": torch.tensor(86, dtype=torch.int32),
            },
        )
        compiled_dir = _make_build_dir(tmp_path)
        fn = types.SimpleNamespace(
            compile=MagicMock(return_value=_FakeCompiled(compiled_dir))
        )
        runtime_marker = object()
        specs = [
            ScalarSpec("num_tokens", torch.int32, 4),
            ScalarSpec("epoch", torch.int32, 0, compile_runtime=True),
        ]

        with patch.object(
            sys.modules["pypto.language"], "RUNTIME", runtime_marker, create=True
        ):
            result = run(
                fn,
                specs,
                golden_data=str(cache),
                compile_only=True,
            )

        assert result.passed, result.error
        assert fn.compile.call_args.kwargs["num_tokens"] == 9
        assert fn.compile.call_args.kwargs["epoch"] is runtime_marker

    def test_legacy_compile_uses_cached_static_scalar(self, tmp_path):
        cache = tmp_path / "cache"
        _save_tensors(
            cache / "in", {"num_tokens": torch.tensor(9, dtype=torch.int32)}
        )
        compiled_dir = _make_build_dir(tmp_path)
        fn = types.SimpleNamespace(
            compile=MagicMock(return_value=_FakeCompiled(compiled_dir))
        )

        result = run(
            fn,
            [ScalarSpec("num_tokens", torch.int32, 4)],
            golden_data=str(cache),
            compile_only=True,
        )

        assert result.passed, result.error
        assert fn.compile.call_args.args == (9,)

    @pytest.mark.parametrize(
        "cached",
        [
            None,
            torch.tensor([9], dtype=torch.int32),
            torch.tensor(9, dtype=torch.int64),
        ],
    )
    def test_bad_cached_scalar_fails_before_compile(self, tmp_path, cached):
        cache = tmp_path / "cache"
        if cached is not None:
            _save_tensors(cache / "in", {"num_tokens": cached})
        fn = types.SimpleNamespace(compile=MagicMock())

        result = run(
            fn,
            [ScalarSpec("num_tokens", torch.int32, 4)],
            golden_data=str(cache),
            compile_only=True,
        )

        assert not result.passed
        fn.compile.assert_not_called()


class TestRuntimeDir:
    """``runtime_dir`` skips compile and executes against a pre-compiled dir."""

    @pytest.mark.parametrize("platform", ["a5", "a5sim"])
    def test_runtime_dir_skips_compile(self, three_kinds_specs, tmp_path, platform):
        """When runtime_dir is set, ir.compile must not be called and
        execute_compiled gets the runtime_dir as work_dir."""
        prebuilt = tmp_path / "prebuilt"
        prebuilt.mkdir()

        def compile_must_not_run(*_args, **_kwargs):
            pytest.fail("ir.compile must not run when runtime_dir is provided")

        observed_work_dir: list[Path] = []

        def fake_execute(work_dir, tensors, **_kwargs):
            observed_work_dir.append(Path(work_dir))
            # Leave outputs zero; no golden_fn is provided so no validation runs.

        with patch("pypto.ir.compile", side_effect=compile_must_not_run), \
             _patch_reload(prebuilt), \
             patch("golden.runner._stale_cpps", return_value=[]) as stale, \
             patch("golden.runner._dispatch", side_effect=_as_dispatch(fake_execute)):
            r = run(
                fn=object(),
                specs=three_kinds_specs,
                runtime_dir=str(prebuilt),
                config={"platform": platform},
            )

        assert r.passed, f"unexpected failure: {r.error}"
        assert observed_work_dir == [prebuilt]
        stale.assert_called_once_with(prebuilt, platform=platform)

    def test_runtime_dir_writes_data_under_runtime_dir(
        self, three_kinds_specs, tmp_path,
    ):
        """With golden_fn, data/in and data/out are persisted under runtime_dir."""
        prebuilt = tmp_path / "prebuilt"
        prebuilt.mkdir()

        def golden_fn(tensors):
            tensors["y"][:] = tensors["x"] + 1
            tensors["state"][:] = tensors["state"] + 100

        def fake_execute(_work_dir, tensors, **_kwargs):
            tensors[1][:] = tensors[0] + 1
            tensors[2][:] = tensors[2] + 100

        with patch("pypto.ir.compile", side_effect=lambda *a, **kw: pytest.fail("compile must not run")), \
             _patch_reload(prebuilt), \
             patch("golden.runner._dispatch", side_effect=_as_dispatch(fake_execute)):
            r = run(
                fn=object(),
                specs=three_kinds_specs,
                golden_fn=golden_fn,
                runtime_dir=str(prebuilt),
                save_data=True,
            )

        assert r.passed, f"unexpected failure: {r.error}"
        assert (prebuilt / "data" / "in" / "x.pt").is_file()
        assert (prebuilt / "data" / "in" / "state.pt").is_file()
        assert (prebuilt / "data" / "out" / "y.pt").is_file()
        assert (prebuilt / "data" / "out" / "state.pt").is_file()

    def test_runtime_dir_reconstructs_and_dispatches_the_handle(
        self, three_kinds_specs, tmp_path,
    ):
        """A runtime_dir is reconstructed via _reload_from_dir and the resulting
        handle -- not the directory -- is what gets dispatched."""
        prebuilt = tmp_path / "prebuilt"
        prebuilt.mkdir()
        (prebuilt / "distributed_meta.json").write_text("{}")
        fake_l3 = object()

        with (
            patch("pypto.ir.compile", side_effect=lambda *a, **k: pytest.fail("compile must not run")),
            patch("golden.runner._reload_from_dir", return_value=fake_l3) as reload,
            patch("golden.runner._dispatch") as dispatch,
        ):
            r = run(fn=object(), specs=three_kinds_specs, runtime_dir=str(prebuilt))

        assert r.passed, f"unexpected failure: {r.error}"
        reload.assert_called_once()
        dispatch.assert_called_once()
        assert dispatch.call_args.args[0] is fake_l3

    def test_runtime_dir_l3_abi_mismatch_fails_before_input_or_runtime(self, tmp_path):
        prebuilt = tmp_path / "prebuilt"
        prebuilt.mkdir()
        compiled = _artifact(prebuilt, _l3_info("x__ssa_v0", shape=[5], dtype=torch.float32))
        specs = [TensorSpec("x", [4], torch.float32)]

        with (
            _l3_abi_environment(),
            patch("golden.runner._reload_from_dir", return_value=compiled),
            patch("pypto.ir.compile") as compile_fn,
            patch.object(TensorSpec, "create_tensor") as create_tensor,
            patch("golden.runner._dispatch") as execute,
        ):
            result = run(fn=object(), specs=specs, runtime_dir=str(prebuilt))

        assert not result.passed
        assert "shape" in (result.error or "")
        compile_fn.assert_not_called()
        create_tensor.assert_not_called()
        execute.assert_not_called()

    def test_runtime_dir_l3_abi_mismatch_fails_before_input(self, tmp_path):
        prebuilt = tmp_path / "prebuilt"
        prebuilt.mkdir()
        compiled = _artifact(prebuilt, _l3_info("x__ssa_v0", shape=[4], dtype=torch.int32))
        fn = types.SimpleNamespace(compile=MagicMock())

        with (
            _l3_abi_environment(),
            patch("golden.runner._reload_from_dir", return_value=compiled),
            patch.object(TensorSpec, "create_tensor") as create_tensor,
            patch("golden.runner._dispatch") as execute,
        ):
            result = run(
                fn,
                [TensorSpec("x", [4], torch.float32)],
                runtime_dir=str(prebuilt),
            )

        assert not result.passed
        assert "dtype" in (result.error or "")
        fn.compile.assert_not_called()
        create_tensor.assert_not_called()
        execute.assert_not_called()

    def test_runtime_dir_l3_runs_requested_benchmark(self, tmp_path, monkeypatch):
        prebuilt = tmp_path / "prebuilt"
        prebuilt.mkdir()
        compiled = _artifact(prebuilt, _l3_info("x__ssa_v0", shape=[1], dtype=torch.float32))
        specs = [TensorSpec("x", [1], torch.float32)]
        monkeypatch.setenv("PYPTO_BENCH", "1")
        stats = object()

        with (
            _l3_abi_environment(),
            patch("golden.runner._reload_from_dir", return_value=compiled),
            patch("golden.runner._run_benchmark_l3", return_value=stats) as benchmark,
            patch("golden.runner._dispatch") as execute,
        ):
            result = run(fn=object(), specs=specs, runtime_dir=str(prebuilt))

        assert result.passed, result.error
        assert result.bench is stats
        execute.assert_called_once()
        benchmark.assert_called_once()
        assert benchmark.call_args.args[0] is compiled

    def test_a5_host_graph_bench_does_not_require_barrier_eligibility(self, tmp_path, monkeypatch):
        compiled = _artifact(tmp_path)
        compiled._distributed_config = types.SimpleNamespace(device_ids=[0, 1])
        chip = tmp_path / "next_levels" / "chip"
        chip.mkdir(parents=True)
        (chip / "kernel_config.py").write_text("RUNTIME_CONFIG = {'runtime': 'host_build_graph'}\n")
        monkeypatch.setenv("PYPTO_BENCH", "1")
        with (
            patch("golden.runner._stale_cpps", return_value=[]),
            _l3_abi_environment(),
            patch("golden.runner._reload_from_dir", return_value=compiled),
            patch("golden.runner._validate_compiled_spec_abi"),
            patch("golden.runner._is_collective_schedule", return_value=False) as schedule,
            patch("golden.runner._run_benchmark_l3") as benchmark,
            patch("golden.runner._dispatch") as execute,
        ):
            result = run(
                fn=object(), specs=[TensorSpec("x", [1], torch.float32)],
                runtime_dir=str(tmp_path), config={"backend_type": "a5", "execution_mode": False},
            )

        assert result.passed, result.error
        execute.assert_called_once()
        schedule.assert_not_called()
        benchmark.assert_called_once()

    def test_unsupported_multi_card_schedule_validates_without_timing(self, tmp_path, monkeypatch, capsys):
        compiled = _artifact(tmp_path)
        compiled._distributed_config = types.SimpleNamespace(device_ids=[0, 1])
        monkeypatch.setenv("PYPTO_BENCH", "1")
        with (
            _l3_abi_environment(),
            patch("golden.runner._reload_from_dir", return_value=compiled),
            patch("golden.runner._validate_compiled_spec_abi"),
            patch("golden.runner._run_benchmark_l3") as benchmark,
            patch("golden.runner._dispatch") as execute,
        ):
            result = run(
                fn=object(), specs=[TensorSpec("x", [1], torch.float32)],
                runtime_dir=str(tmp_path), config={"backend_type": "a2a3", "execution_mode": False},
            )

        assert result.passed and result.bench is None
        execute.assert_called_once()
        benchmark.assert_not_called()
        assert "benchmark skipped: no uniform all-rank dispatch" in capsys.readouterr().out

    @pytest.mark.parametrize("enabled", ["0", "1"])
    def test_explicit_two_slots_cannot_pass_with_only_validation(self, tmp_path, monkeypatch, enabled):
        compiled = _artifact(tmp_path)
        compiled._distributed_config = types.SimpleNamespace(device_ids=[0, 1])
        monkeypatch.setenv("PYPTO_BENCH", enabled)
        with (
            _l3_abi_environment(),
            patch("golden.runner._reload_from_dir", return_value=compiled),
            patch("golden.runner._validate_compiled_spec_abi"),
            patch("golden.runner._run_l3_resident") as execute,
        ):
            result = run(
                fn=object(), specs=[TensorSpec("x", [1], torch.float32, resident="stacked")],
                runtime_dir=str(tmp_path), config={"backend_type": "a5", "execution_mode": False},
                persistent=True, dispatch_slots=2,
            )
        assert not result.passed and "dispatch_slots" in result.error
        execute.assert_not_called()

    def test_runtime_dir_stepped_scalar_skips_requested_benchmark(
        self, tmp_path, monkeypatch, capsys,
    ):
        prebuilt = tmp_path / "prebuilt"
        prebuilt.mkdir()
        specs = [
            TensorSpec("x", [1], torch.float32),
            ScalarSpec("epoch", torch.int32, 0, benchmark_step=1),
        ]
        monkeypatch.setenv("PYPTO_BENCH", "1")

        with (
            _l3_abi_environment(),
            patch("golden.runner._reload_from_dir", return_value=_artifact(prebuilt)),
            patch("golden.runner._validate_compiled_spec_abi"),
            patch("golden.runner._run_benchmark_l3") as benchmark,
            patch("golden.runner._dispatch") as execute,
        ):
            result = run(fn=object(), specs=specs, runtime_dir=str(prebuilt))

        assert result.passed, result.error
        assert result.bench is None
        execute.assert_called_once()
        benchmark.assert_not_called()
        assert "stepped scalar(s) ['epoch']" in capsys.readouterr().out

    @pytest.mark.parametrize("bench", [None, "0", "1"])
    def test_runtime_dir_l2_benchmark_reports_raw_samples(
        self, three_kinds_specs, tmp_path, monkeypatch, capsys, bench,
    ):
        prebuilt = tmp_path / "prebuilt"
        prebuilt.mkdir()
        if bench is not None:
            monkeypatch.setenv("PYPTO_BENCH", bench)
        stats = _FakeStats()

        with (
            _patch_reload(prebuilt) as reload,
            patch("golden.runner._is_l3", return_value=False),
            patch("pypto.runtime.benchmark", return_value=stats, create=True) as benchmark,
            patch("golden.runner._run_benchmark_l3") as benchmark_l3,
            patch("golden.runner._dispatch") as execute,
        ):
            result = run(fn=object(), specs=three_kinds_specs, runtime_dir=str(prebuilt))

        assert result.passed, result.error
        execute.assert_called_once()
        benchmark_l3.assert_not_called()
        out = capsys.readouterr().out
        if bench == "1":
            assert result.bench is stats
            benchmark.assert_called_once()
            assert benchmark.call_args.args[0] is reload.return_value
            assert "effective_us (2 rounds)" in out
            assert "rank 10 raw n=2 eff_us=[50.0, 51.0]" in out
            assert "rank 11 raw n=2 eff_us=[99.0, 100.4]" in out
        else:
            assert result.bench is None
            benchmark.assert_not_called()
            assert "effective_us" not in out
            assert "raw samples:" not in out

    def test_runtime_dir_missing_returns_fail(self, three_kinds_specs, tmp_path):
        missing = tmp_path / "does_not_exist"

        def compile_must_not_run(*_args, **_kwargs):
            pytest.fail("ir.compile must not run when runtime_dir is provided")

        def exec_must_not_run(*_args, **_kwargs):
            pytest.fail("execute_compiled must not run when runtime_dir is missing")

        with patch("pypto.ir.compile", side_effect=compile_must_not_run), \
             patch("golden.runner._dispatch", side_effect=_as_dispatch(exec_must_not_run)):
            r = run(
                fn=object(),
                specs=three_kinds_specs,
                runtime_dir=str(missing),
            )

        assert not r.passed
        assert "runtime_dir does not exist" in (r.error or "")

    def test_runtime_dir_with_compile_only_returns_fail(
        self, three_kinds_specs, tmp_path,
    ):
        prebuilt = tmp_path / "prebuilt"
        prebuilt.mkdir()

        def compile_must_not_run(*_args, **_kwargs):
            pytest.fail("ir.compile must not run")

        def exec_must_not_run(*_args, **_kwargs):
            pytest.fail("execute_compiled must not run")

        with patch("pypto.ir.compile", side_effect=compile_must_not_run), \
             patch("golden.runner._dispatch", side_effect=_as_dispatch(exec_must_not_run)):
            r = run(
                fn=object(),
                specs=three_kinds_specs,
                compile_only=True,
                runtime_dir=str(prebuilt),
            )

        assert not r.passed
        assert "incompatible" in (r.error or "")

    def test_runtime_dir_with_golden_data_uses_runtime_dir_and_reads_cache(
        self, populated_cache, three_kinds_specs, tmp_path,
    ):
        """runtime_dir and golden_data are independent: execute uses runtime_dir,
        but inputs/goldens come from golden_data's cache (read-only)."""
        prebuilt = tmp_path / "prebuilt"
        prebuilt.mkdir()

        observed_work_dir: list[Path] = []

        def fake_execute(work_dir, tensors, **_kwargs):
            observed_work_dir.append(Path(work_dir))
            # Write the cached golden values so validation passes.
            tensors[1][:] = torch.tensor([2.0, 3.0, 4.0, 5.0])
            tensors[2][:] = torch.tensor([11.0, 22.0, 33.0, 44.0])

        def golden_fn_should_not_run(_tensors):
            pytest.fail("golden_fn must not run when golden_data is a complete cache")

        with patch("pypto.ir.compile", side_effect=lambda *a, **kw: pytest.fail("compile must not run")), \
             _patch_reload(prebuilt), \
             patch("golden.runner._dispatch", side_effect=_as_dispatch(fake_execute)):
            r = run(
                fn=object(),
                specs=three_kinds_specs,
                golden_fn=golden_fn_should_not_run,
                golden_data=str(populated_cache),
                runtime_dir=str(prebuilt),
            )

        assert r.passed, f"unexpected failure: {r.error}"
        assert observed_work_dir == [prebuilt]
        # golden_data cache-hit path is read-only: nothing is written under runtime_dir.
        assert not (prebuilt / "data").exists()


class TestPlatformResolution:
    """The normalized RunConfig owns the platform -> backend mapping."""

    @pytest.mark.parametrize(
        "platform, expected_name",
        [
            ("a2a3", "Ascend910"),
            ("a2a3sim", "Ascend910"),
            ("a5", "Ascend950"),
            ("a5sim", "Ascend950"),
        ],
    )
    def test_known_platforms(self, platform, expected_name):
        from pypto.backend import BackendType

        cfg = normalize_config({"platform": platform})
        assert cfg.platform == platform
        assert cfg.backend_type == getattr(BackendType, expected_name)

    def test_unknown_platform_raises_valueerror(self):
        with pytest.raises(ValueError, match="Invalid platform"):
            normalize_config({"platform": "notaplatform"})

    @pytest.mark.parametrize("backend", ["a2a3", "a5"])
    @pytest.mark.parametrize("sim", [False, True])
    def test_cli_target_values_reach_compiler_as_enums(self, backend, sim):
        from pypto.backend import BackendType
        from pypto.runtime import ExecutionMode

        config = dict(backend_type=backend, execution_mode=sim, device_id=3)
        cfg = normalize_config(config)
        assert config == dict(backend_type=backend, execution_mode=sim, device_id=3)
        assert cfg.platform == backend + ("sim" if sim else "")
        assert cfg.device_id == 3
        expected_backend = BackendType.Ascend950 if backend == "a5" else BackendType.Ascend910
        expected_mode = ExecutionMode.SIM if sim else ExecutionMode.ONBOARD
        assert cfg.backend_type == expected_backend
        assert cfg.execution_mode == expected_mode
        assert cfg.compile_kwargs()["backend_type"] == expected_backend
        assert cfg.compile_kwargs()["execution_mode"] == expected_mode
        assert "platform" not in cfg.compile_kwargs()

    def test_explicit_target_enums_and_ready_config_are_preserved(self):
        from pypto.backend import BackendType
        from pypto.runtime import ExecutionMode

        cfg = normalize_config(dict(backend_type=BackendType.Ascend950, execution_mode=ExecutionMode.ONBOARD))
        assert cfg.backend_type == BackendType.Ascend950
        assert cfg.execution_mode == ExecutionMode.ONBOARD
        assert normalize_config(cfg) is cfg

    @pytest.mark.parametrize("backend", ["a5sim", "unknown"])
    def test_invalid_chip_string_is_rejected(self, backend):
        with pytest.raises(ValueError, match="Invalid backend_type"):
            normalize_config(dict(backend_type=backend, execution_mode=False))

    @pytest.mark.parametrize("mode", ["sim", 0, 1])
    def test_non_boolean_non_enum_mode_is_rejected(self, mode):
        with pytest.raises(TypeError):
            normalize_config(dict(backend_type="a2a3", execution_mode=mode))


class TestRunResultStr:
    """``RunResult.__str__`` formatting — quick regression pins."""

    def test_pass_with_time(self):
        assert str(RunResult(passed=True, execution_time=1.234)) == "PASS (1.23s)"

    def test_fail_with_error_and_time(self):
        s = str(RunResult(passed=False, error="boom", execution_time=0.5))
        assert s == "FAIL: boom (0.50s)"

    def test_fail_without_error(self):
        assert str(RunResult(passed=False)) == "FAIL"


@pytest.fixture
def mixed_specs():
    """Mix of TensorSpec input + ScalarSpec + TensorSpec output."""
    return _stamped([
        TensorSpec("x", [4], torch.float32, init_value=torch.randn),
        ScalarSpec("alpha", torch.float32, 2.5),
        TensorSpec("y", [4], torch.float32),
    ], {"x": "in", "y": "out"})


class TestScalarMixedSpecs:
    """Mixed TensorSpec + ScalarSpec exercises the scalar path through run()."""

    def test_scalar_passed_as_ctypes_to_execute(self, mixed_specs, build_dir):
        """run() forwards args in the user-declared spec order: for
        ``[Tensor x, Scalar alpha, Tensor y]`` the args list passed to
        execute_compiled is ``[x, alpha, y]`` (scalars are encoded via ctypes
        but stay in their declared position)."""

        observed: dict[str, object] = {}

        def fake_execute(work_dir, args, **_kwargs):
            observed["arg0"] = args[0]
            observed["arg1"] = args[1]
            observed["arg2"] = args[2]
            # Make validation pass: y = x + alpha (via ctypes scalar)
            args[2][:] = args[0] + args[1].value

        def golden_fn(scratch):
            scratch["y"][:] = scratch["x"] + scratch["alpha"]

        compile_p, exec_p = _patch_compile_and_execute(build_dir, fake_execute=fake_execute)
        with compile_p, exec_p:
            r = run(fn=object(), specs=mixed_specs, golden_fn=golden_fn)

        assert r.passed, f"unexpected failure: {r.error}"
        assert r.work_dir == build_dir
        # Spec order: x (input tensor), alpha (scalar), y (output tensor)
        assert isinstance(observed["arg0"], torch.Tensor)
        assert isinstance(observed["arg1"], ctypes.c_float)
        assert isinstance(observed["arg2"], torch.Tensor)
        assert observed["arg1"].value == pytest.approx(2.5)

    def test_scalar_persisted_to_pt(self, mixed_specs, build_dir):
        """After a successful run, work_dir/data/in/{name}.pt must exist with
        the spec's value as a 0-dim tensor of the spec's dtype."""

        def fake_execute(_work_dir, args, **_kwargs):
            # Spec order: [x (in tensor), alpha (scalar), y (out tensor)]
            args[2][:] = args[0] + args[1].value

        def golden_fn(scratch):
            scratch["y"][:] = scratch["x"] + scratch["alpha"]

        compile_p, exec_p = _patch_compile_and_execute(build_dir, fake_execute=fake_execute)
        with compile_p, exec_p:
            r = run(fn=object(), specs=mixed_specs, golden_fn=golden_fn, save_data=True)

        assert r.passed, f"unexpected failure: {r.error}"
        scalar_path = build_dir / "data" / "in" / "alpha.pt"
        assert scalar_path.is_file()
        loaded = torch.load(scalar_path, weights_only=True)
        assert loaded.ndim == 0
        assert loaded.dtype == torch.float32
        assert loaded.item() == pytest.approx(2.5)

    def test_scalar_cache_replay_preserves_benchmark_step(self, tmp_path):
        cache = tmp_path / "cache"
        _save_tensors(
            cache / "in",
            {"epoch": torch.tensor(86, dtype=torch.int32)},
        )
        spec = ScalarSpec(
            "epoch",
            torch.int32,
            0,
            compile_runtime=True,
            benchmark_step=43,
        )

        _, scalar_specs_eff = _prepare_inputs(
            specs=[spec],
            tensor_specs=[],
            scalar_specs=[spec],
            data_dir=cache,
            work_dir=tmp_path / "work",
            save_data=False,
        )

        replay = scalar_specs_eff["epoch"]
        assert replay.value.item() == 86
        assert replay.compile_runtime is True
        assert replay.benchmark_step == 43
        assert replay.value_for_benchmark_dispatch(2).item() == 172

    def test_duplicate_spec_names_rejected_before_dict_conversion(self, tmp_path):
        specs = [
            TensorSpec("duplicate", [1], torch.float32),
            ScalarSpec("duplicate", torch.int32, 0),
        ]
        with pytest.raises(ValueError, match="duplicate spec names.*duplicate"):
            _prepare_inputs(
                specs=specs,
                tensor_specs=[specs[0]],
                scalar_specs=[specs[1]],
                data_dir=None,
                work_dir=tmp_path,
            )

    def test_scalar_pt_loaded_from_cache(self, mixed_specs, tmp_path):
        """When golden_data has {name}.pt, the cached value (not the spec
        value) must be used for ctypes encoding."""
        compiled_dir = _make_build_dir(tmp_path)
        cache = tmp_path / "cache"
        # Pre-populate the cache: x, y, alpha.pt — alpha=10.0 (different from spec's 2.5)
        x = torch.tensor([1.0, 2.0, 3.0, 4.0])
        y_golden = torch.tensor([11.0, 12.0, 13.0, 14.0])  # x + 10.0
        _save_tensors(cache / "in", {"x": x})
        _save_tensors(cache / "out", {"y": y_golden})
        _save_tensors(cache / "in", {"alpha": torch.tensor(10.0, dtype=torch.float32)})

        observed_alpha: dict[str, object] = {}

        def fake_execute(_work_dir, args, **_kwargs):
            # Spec order: [x (in tensor), alpha (scalar), y (out tensor)]
            observed_alpha["scalar"] = args[1]
            # Device writes y = x + alpha so cache golden matches
            args[2][:] = args[0] + args[1].value

        compile_p, exec_p = _patch_compile_and_execute(compiled_dir, fake_execute=fake_execute)
        with compile_p, exec_p:
            r = run(
                fn=object(),
                specs=mixed_specs,
                golden_data=str(cache),
            )

        assert r.passed, f"unexpected failure: {r.error}"
        # Cached alpha=10.0 must override spec.value=2.5
        assert isinstance(observed_alpha["scalar"], ctypes.c_float)
        assert observed_alpha["scalar"].value == pytest.approx(10.0)

    def test_custom_comparator_receives_cached_scalar(self, mixed_specs, tmp_path):
        """Validation exposes the replayed scalar, not the spec default."""
        compiled_dir = _make_build_dir(tmp_path)
        cache = tmp_path / "cache"
        x = torch.tensor([1.0, 2.0, 3.0, 4.0])
        y_golden = torch.tensor([11.0, 12.0, 13.0, 14.0])
        _save_tensors(cache / "in", {"x": x})
        _save_tensors(cache / "out", {"y": y_golden})
        _save_tensors(
            cache / "in",
            {"alpha": torch.tensor(10.0, dtype=torch.float32)},
        )
        captured: dict[str, torch.Tensor] = {}

        def fake_execute(_work_dir, args, **_kwargs):
            args[2][:] = args[0] + args[1].value

        def compare(actual, expected, *, inputs, **_kwargs):
            captured["alpha"] = inputs["alpha"]
            return torch.equal(actual, expected), ""

        compile_p, exec_p = _patch_compile_and_execute(
            compiled_dir,
            fake_execute=fake_execute,
        )
        with compile_p, exec_p:
            result = run(
                fn=object(),
                specs=mixed_specs,
                golden_data=str(cache),
                compare_fn={"y": compare},
            )

        assert result.passed, f"unexpected failure: {result.error}"
        assert captured["alpha"].ndim == 0
        assert captured["alpha"].item() == pytest.approx(10.0)

    def test_missing_scalar_pt_in_cache_fails(self, mixed_specs, tmp_path):
        """golden_data with a ScalarSpec must include {name}.pt — missing it
        should produce a ``missing files`` error."""
        compiled_dir = _make_build_dir(tmp_path)
        cache = tmp_path / "cache"
        x = torch.tensor([1.0, 2.0, 3.0, 4.0])
        y_golden = torch.tensor([3.5, 4.5, 5.5, 6.5])
        _save_tensors(cache / "in", {"x": x})
        _save_tensors(cache / "out", {"y": y_golden})
        # Note: no alpha.pt

        compile_p, exec_p = _patch_compile_and_execute(compiled_dir)
        with compile_p, exec_p:
            r = run(fn=object(), specs=mixed_specs, golden_data=str(cache))

        assert not r.passed
        assert "alpha.pt" in (r.error or "")

    def test_scalar_pt_non_zero_dim_fails(self, mixed_specs, tmp_path):
        """A non-0-dim tensor in {name}.pt must fail via RunResult, not raise."""
        compiled_dir = _make_build_dir(tmp_path)
        cache = tmp_path / "cache"
        x = torch.tensor([1.0, 2.0, 3.0, 4.0])
        y_golden = torch.tensor([3.5, 4.5, 5.5, 6.5])
        _save_tensors(cache / "in", {"x": x})
        _save_tensors(cache / "out", {"y": y_golden})
        # Save a 1-D tensor under alpha — wrong rank.
        _save_tensors(cache / "in", {"alpha": torch.tensor([2.5], dtype=torch.float32)})

        compile_p, exec_p = _patch_compile_and_execute(compiled_dir)
        with compile_p, exec_p:
            r = run(fn=object(), specs=mixed_specs, golden_data=str(cache))

        assert not r.passed
        assert "0-dim" in (r.error or "")

    def test_scalar_pt_dtype_mismatch_fails(self, mixed_specs, tmp_path):
        """If {name}.pt has a different dtype than the spec, fail loudly."""
        compiled_dir = _make_build_dir(tmp_path)
        cache = tmp_path / "cache"
        x = torch.tensor([1.0, 2.0, 3.0, 4.0])
        y_golden = torch.tensor([3.5, 4.5, 5.5, 6.5])
        _save_tensors(cache / "in", {"x": x})
        _save_tensors(cache / "out", {"y": y_golden})
        # Save alpha as int32 — spec says fp32
        _save_tensors(cache / "in", {"alpha": torch.tensor(2, dtype=torch.int32)})

        compile_p, exec_p = _patch_compile_and_execute(compiled_dir)
        with compile_p, exec_p:
            r = run(fn=object(), specs=mixed_specs, golden_data=str(cache))

        assert not r.passed
        assert "dtype mismatch" in (r.error or "")

    def test_golden_fn_receives_scalar_python_value(self, mixed_specs, build_dir):
        """golden_fn(scratch) must see the scalar as a python float keyed by name."""

        captured: dict[str, object] = {}

        def golden_fn(scratch):
            captured["alpha"] = scratch["alpha"]
            captured["alpha_type"] = type(scratch["alpha"]).__name__
            scratch["y"][:] = scratch["x"] + scratch["alpha"]

        def fake_execute(_work_dir, args, **_kwargs):
            # Spec order: [x (in tensor), alpha (scalar), y (out tensor)]
            args[2][:] = args[0] + args[1].value

        compile_p, exec_p = _patch_compile_and_execute(build_dir, fake_execute=fake_execute)
        with compile_p, exec_p:
            r = run(fn=object(), specs=mixed_specs, golden_fn=golden_fn)

        assert r.passed, f"unexpected failure: {r.error}"
        assert captured["alpha"] == pytest.approx(2.5)
        assert captured["alpha_type"] == "float"


class TestStageOrder:
    """compute_golden runs before runtime — fail-fast on golden_fn errors."""

    @pytest.mark.parametrize("shared_initializer", ["tensor", "callable"])
    def test_shared_out_initializer_cannot_mask_wrong_device_output(
        self, shared_initializer, three_kinds_specs, build_dir,
    ):
        """Actual output and its golden must not share initializer storage."""
        initial = torch.zeros(4)
        output = next(spec for spec in three_kinds_specs if spec.name == "y")
        output.init_value = initial if shared_initializer == "tensor" else lambda: initial
        seen = {}

        def golden_fn(values):
            values["y"].fill_(1.0)

        def wrong_execute(_work_dir, tensors, **_kwargs):
            seen["before"] = tensors[1].clone()
            tensors[1].fill_(2.0)

        compile_p, exec_p = _patch_compile_and_execute(
            build_dir, fake_execute=wrong_execute,
        )
        with compile_p, exec_p:
            result = run(fn=object(), specs=three_kinds_specs, golden_fn=golden_fn)

        assert not result.passed, "wrong device output overwrote its own golden"
        torch.testing.assert_close(seen["before"], torch.zeros(4))

    def test_compute_golden_runs_before_runtime(self, three_kinds_specs, build_dir):
        """golden_fn is invoked before execute_compiled."""

        order: list[str] = []

        def golden_fn(tensors):
            order.append("golden")
            tensors["y"][:] = tensors["x"] + 1
            tensors["state"][:] = tensors["state"] + 100

        def fake_execute(_work_dir, tensors, **_kwargs):
            order.append("runtime")
            # Match what golden_fn produced so validate passes.
            tensors[1][:] = tensors[0] + 1
            tensors[2][:] = tensors[2] + 100

        compile_p, exec_p = _patch_compile_and_execute(
            build_dir, fake_execute=fake_execute,
        )
        with compile_p, exec_p:
            r = run(
                fn=object(),
                specs=three_kinds_specs,
                golden_fn=golden_fn,
            )

        assert r.passed, f"unexpected failure: {r.error}"
        assert order == ["golden", "runtime"]

    def test_golden_fn_cannot_corrupt_the_dispatch_buffers(
        self, three_kinds_specs, build_dir,
    ):
        """golden_fn writes its scratch in place; the device still gets the
        generated inputs.

        _compute_golden reads straight off the dispatch buffers and clones what
        it hands golden_fn — that clone is the only thing between the two. If
        the golden ever stopped running before the dispatch, or stopped
        cloning, the device would launch on trampled inputs.
        """
        seen: dict = {}

        def golden_fn(values):
            values["x"].fill_(-999.0)      # trample the pure input
            values["state"].fill_(-999.0)  # and the inout's initial state
            values["y"].zero_()

        def fake_execute(_work_dir, tensors, **_kwargs):
            seen["x"] = tensors[0].clone()
            seen["state"] = tensors[2].clone()
            tensors[1].zero_()          # y matches the golden
            tensors[2].fill_(-999.0)    # state matches the golden

        compile_p, exec_p = _patch_compile_and_execute(
            build_dir, fake_execute=fake_execute,
        )
        with compile_p, exec_p:
            r = run(fn=object(), specs=three_kinds_specs, golden_fn=golden_fn)

        assert r.passed, f"unexpected failure: {r.error}"
        assert not (seen["x"] == -999.0).any(), "golden_fn leaked into the input"
        torch.testing.assert_close(seen["state"], torch.zeros(4))

    def test_golden_fn_error_short_circuits_runtime(self, three_kinds_specs, build_dir):
        """A typo / shape bug in golden_fn surfaces before execute_compiled runs."""

        def bad_golden(_tensors):
            raise RuntimeError("typo in golden_fn")

        def exec_must_not_run(*_args, **_kwargs):
            pytest.fail("execute_compiled ran despite golden_fn error")

        compile_p, exec_p = _patch_compile_and_execute(
            build_dir, fake_execute=exec_must_not_run,
        )
        with compile_p, exec_p, pytest.raises(RuntimeError, match="typo in golden_fn"):
            run(
                fn=object(),
                specs=three_kinds_specs,
                golden_fn=bad_golden,
            )


class TestConfigForwarding:
    """One ``config`` reaches both pypto phases."""

    def test_compile_side_keys_reach_ir_compile(self, three_kinds_specs, build_dir):
        """Compile-side keys in config reach ir.compile as kwargs."""
        fake = _FakeCompiled(build_dir)

        captured: dict = {}

        def fake_compile(_program, **kwargs):
            captured.update(kwargs)
            return fake

        with patch("pypto.ir.compile", side_effect=fake_compile), \
             patch("golden.runner._dispatch"):
            r = run(
                fn=object(),
                specs=three_kinds_specs,
                config=dict(dump_passes=False, compile_profiling=True),
            )

        assert r.passed, f"unexpected failure: {r.error}"
        assert captured["dump_passes"] is False
        # RunConfig.compile_profiling is ir.compile's `profiling`.
        assert captured["profiling"] is True

    def test_dispatch_side_keys_reach_the_dispatch(
        self, three_kinds_specs, build_dir,
    ):
        """Dispatch-side keys in config reach the dispatch on the RunConfig."""

        captured: dict = {}

        def fake_execute(_work_dir, _tensors, **kwargs):
            captured.update(kwargs)

        compile_p, exec_p = _patch_compile_and_execute(build_dir, fake_execute=fake_execute)
        with compile_p, exec_p:
            r = run(
                fn=object(),
                specs=three_kinds_specs,
                config=dict(platform="a2a3sim", device_id=3),
            )

        assert r.passed, f"unexpected failure: {r.error}"
        assert captured["config"].platform == "a2a3sim"
        assert captured["config"].device_id == 3

    def test_unknown_key_is_rejected(self, three_kinds_specs, build_dir):
        """A key RunConfig does not accept is its own TypeError, naming the key."""
        compile_p, exec_p = _patch_compile_and_execute(build_dir)
        with compile_p, exec_p, pytest.raises(TypeError, match="pto_isa_commit"):
            run(
                fn=object(),
                specs=three_kinds_specs,
                config=dict(platform="a2a3sim", pto_isa_commit="deadbeef"),
            )

    def test_dfx_flags_reach_the_dispatch_as_dfx_options(
        self, three_kinds_specs, build_dir,
    ):
        """DFX flags ride the RunConfig and surface through its dfx_options()."""

        captured: dict = {}

        def fake_execute(_work_dir, _tensors, **kwargs):
            captured.update(kwargs)

        compile_p, exec_p = _patch_compile_and_execute(build_dir, fake_execute=fake_execute)
        with compile_p, exec_p:
            r = run(
                fn=object(),
                specs=three_kinds_specs,
                config=dict(enable_dump_args=2, enable_chip_swimlane=3),
            )

        assert r.passed, f"unexpected failure: {r.error}"
        dfx = captured["config"].dfx_options()
        assert dfx.enable_dump_args == 2
        assert dfx.enable_chip_swimlane == 3


def _set_mtime(path: Path, mtime: float) -> None:
    """Helper to force a file's mtime to a specific value."""
    import os
    os.utime(path, (mtime, mtime))


class TestStaleCpps:
    """`_stale_cpps` flags cpps whose sibling .so/.o is older."""

    def test_no_binary_is_stale(self, tmp_path):
        """cpp with no sibling .so/.o is flagged as stale.

        ``compile_and_assemble`` will rebuild it either way; flagging it
        here keeps the runner log honest ("missing binary → rebuild"
        instead of the misleading "no cpp edits; reusing cached binaries").
        """
        kernels = tmp_path / "kernels" / "aiv"
        kernels.mkdir(parents=True)
        cpp = kernels / "foo.cpp"
        cpp.write_text("// cpp")
        assert _stale_cpps(tmp_path, platform="a5sim") == [cpp]

    def test_l3_next_levels_cpp_is_scanned(self, tmp_path):
        """L3 builds keep cpps under next_levels/{rank}/ — they must be scanned
        so a hand-edited L3 kernel cpp (no sibling .so) is flagged stale."""
        kernels = tmp_path / "next_levels" / "rank0" / "kernels" / "aiv"
        kernels.mkdir(parents=True)
        cpp = kernels / "foo.cpp"
        cpp.write_text("// cpp")
        assert _stale_cpps(tmp_path, platform="a5sim") == [cpp]

    def test_so_older_than_cpp_is_stale(self, tmp_path):
        """cpp edited after .so was built → reported as stale."""
        kernels = tmp_path / "kernels" / "aiv"
        kernels.mkdir(parents=True)
        cpp = kernels / "foo.cpp"
        so = kernels / "foo.so"
        so.write_text("")
        cpp.write_text("// new")
        _set_mtime(so, 1000.0)
        _set_mtime(cpp, 2000.0)
        assert _stale_cpps(tmp_path, platform="a5sim") == [cpp]

    def test_so_newer_than_cpp_not_stale(self, tmp_path):
        """.so built after cpp last edited → not stale."""
        kernels = tmp_path / "kernels" / "aiv"
        kernels.mkdir(parents=True)
        cpp = kernels / "foo.cpp"
        so = kernels / "foo.so"
        cpp.write_text("// cpp")
        so.write_text("")
        _set_mtime(cpp, 1000.0)
        _set_mtime(so, 2000.0)
        assert _stale_cpps(tmp_path, platform="a5sim") == []

    def test_o_file_also_compared(self, tmp_path):
        """sibling .o is checked just like .so."""
        kernels = tmp_path / "kernels" / "aiv"
        kernels.mkdir(parents=True)
        cpp = kernels / "foo.cpp"
        o_file = kernels / "foo.o"
        o_file.write_text("")
        cpp.write_text("// new")
        _set_mtime(o_file, 1000.0)
        _set_mtime(cpp, 2000.0)
        assert _stale_cpps(tmp_path, platform="a5sim") == [cpp]

    def test_orchestration_dir_also_scanned(self, tmp_path):
        """orchestration/ is scanned in addition to kernels/."""
        orch = tmp_path / "orchestration"
        orch.mkdir(parents=True)
        cpp = orch / "bar.cpp"
        so = orch / "bar.so"
        so.write_text("")
        cpp.write_text("// new")
        _set_mtime(so, 1000.0)
        _set_mtime(cpp, 2000.0)
        assert _stale_cpps(tmp_path, platform="a5sim") == [cpp]


class TestGeneratedCppCache:
    """Replay uses the exact sidecar that PyPTO writes for each code contract."""

    @pytest.fixture(autouse=True)
    def _require_real_pypto(self):
        import pypto

        if getattr(pypto, "__pypto_stub__", False):
            pytest.skip("Requires the installed PyPTO cache writer")

    @staticmethod
    def _kernel(tmp_path, **overrides):
        cpp = tmp_path / "kernels" / "aiv" / "shared.cpp"
        cpp.parent.mkdir(parents=True, exist_ok=True)
        if not cpp.exists():
            cpp.write_text("// generated kernel\n")
        return dict(
            source=str(cpp), core_type="aiv", code_name="shared",
            func_id=0, signature=[], **overrides,
        )

    @staticmethod
    def _config(tmp_path, kernels):
        # Like generated configs, resolve sources against the relocated root.
        entries = [dict(k, source=str(Path(k["source"]).relative_to(tmp_path))) for k in kernels]
        (tmp_path / "kernel_config.py").write_text(
            "from pathlib import Path\n"
            f"KERNELS = {entries!r}\n"
            "for kernel in KERNELS:\n"
            "    kernel['source'] = str(Path(__file__).parent / kernel['source'])\n"
        )

    @staticmethod
    def _compile_sidecar(kernel, platform="a5sim", *, cache_dir=None):
        # Exercise the real runtime cache writer with a fake byte producer.
        # This cannot invoke a native compiler or initialize a device.
        from pypto.runtime.device_runner import KernelCompiler, _compile_single_kernel

        # ELF64 with a section-name table and a linked device entry at the
        # beginning of .text. Exercise the production image checks and extraction.
        names = b"\0.shstrtab\0.text\0"
        text = b"\0" * 4
        section_table = 96
        image = bytearray(section_table + 3 * 64)
        image[:7] = b"\x7fELF\x02\x01\x01"
        struct.pack_into("<HHIQQQIHHHHHH", image, 16, 2, 0x1029, 1, 0x1000, 0, section_table,
                         0, 64, 0, 0, 64, 3, 1)
        image[64:64 + len(names)] = names
        image[88:88 + len(text)] = text
        struct.pack_into("<IIQQQQIIQQ", image, section_table + 64, 1, 3, 0, 0, 64, len(names), 0, 0, 1, 0)
        struct.pack_into("<IIQQQQIIQQ", image, section_table + 128, 11, 1, 6, 0x1000, 88, len(text), 0, 0, 4, 0)
        compiler = KernelCompiler(platform=platform)
        compiler.compile_incore = MagicMock(return_value=bytes(image))
        _compile_single_kernel(kernel, compiler, platform, "", "hbg", cache_dir=cache_dir)
        compiler.compile_incore.assert_called_once()

    @pytest.mark.parametrize("platform", ["a5", "a5sim"])
    def test_current_runtime_sidecar_is_reused(self, tmp_path, platform):
        kernel = self._kernel(tmp_path)
        self._config(tmp_path, [kernel])
        self._compile_sidecar(kernel, platform)
        assert _stale_cpps(tmp_path, platform=platform) == []

    @pytest.mark.parametrize("platform", ["a5", "a5sim"])
    @pytest.mark.parametrize("selected_state", ["missing", "stale", "fresh"])
    def test_replay_checks_only_selected_sidecar(self, tmp_path, platform, selected_state):
        kernel = self._kernel(tmp_path)
        self._config(tmp_path, [kernel])
        other_platform = "a5" if platform.endswith("sim") else "a5sim"
        self._compile_sidecar(kernel, other_platform)
        if selected_state != "missing":
            self._compile_sidecar(kernel, platform)
        cpp = Path(kernel["source"])
        selected_suffix = ".so" if platform.endswith("sim") else ".o"
        if selected_state == "stale":
            old_sidecar = next(cpp.parent.glob(f"shared_*{selected_suffix}"))
            _set_mtime(old_sidecar, cpp.stat().st_mtime - 100)
        elif selected_state == "fresh":
            unused_suffix = ".o" if selected_suffix == ".so" else ".so"
            old_sidecar = next(cpp.parent.glob(f"shared_*{unused_suffix}"))
            _set_mtime(old_sidecar, cpp.stat().st_mtime - 100)
        expected = [] if selected_state == "fresh" else [cpp]
        assert _stale_cpps(tmp_path, platform=platform) == expected

    @pytest.mark.parametrize("condition", ["fresh", "stale", "other_platform", "edited"])
    def test_onboard_replay_checks_assembled_cache(self, tmp_path, condition):
        kernel = self._kernel(tmp_path)
        self._config(tmp_path, [kernel])
        cache = tmp_path / "cache"
        cache.mkdir()
        platform = "a2a3" if condition == "other_platform" else "a5"
        self._compile_sidecar(kernel, platform, cache_dir=cache)
        cpp = Path(kernel["source"])
        (binary,) = cache.glob("incore_*.bin")
        assert not list(cpp.parent.glob("*.o"))
        if condition == "stale":
            _set_mtime(binary, cpp.stat().st_mtime - 100)
        if condition == "edited":
            cpp.write_text("// edited source\n")
            _set_mtime(cpp, binary.stat().st_mtime - 100)
        expected = [] if condition == "fresh" else [cpp]
        assert _stale_cpps(tmp_path, platform="a5") == expected

    def test_sidecar_stays_beside_registered_symlink(self, tmp_path):
        kernel = self._kernel(tmp_path)
        cpp = Path(kernel["source"])
        target = tmp_path / "shared_source.cpp"
        cpp.rename(target)
        cpp.symlink_to(target)
        self._config(tmp_path, [kernel])
        self._compile_sidecar(kernel)
        assert _stale_cpps(tmp_path, platform="a5sim") == []

    def test_deduplicated_registrations_share_one_sidecar(self, tmp_path):
        kernel = self._kernel(tmp_path)
        other_signature = dict(kernel, func_id=9, signature=["different"])
        self._config(tmp_path, [kernel, other_signature])
        self._compile_sidecar(kernel)
        assert len(list((tmp_path / "kernels").rglob("*.so"))) == 1
        assert _stale_cpps(tmp_path, platform="a5sim") == []

    @pytest.mark.parametrize("change", ["code_name", "core_type", "extra_include_dirs"])
    def test_each_code_contract_needs_its_own_sidecar(self, tmp_path, change):
        kernel = self._kernel(tmp_path)
        value = ["unused_include"] if change == "extra_include_dirs" else "different"
        other_contract = dict(kernel, **{change: value})
        self._config(tmp_path, [kernel, other_contract])
        self._compile_sidecar(kernel)
        assert _stale_cpps(tmp_path, platform="a5sim") == [Path(kernel["source"])]
        self._compile_sidecar(other_contract)
        assert _stale_cpps(tmp_path, platform="a5sim") == []

    def test_plain_or_unrelated_hash_does_not_satisfy_generated_code(self, tmp_path):
        kernel = self._kernel(tmp_path)
        self._config(tmp_path, [kernel])
        cpp = Path(kernel["source"])
        cpp.with_suffix(".so").write_bytes(b"legacy binary")
        cpp.with_name("shared_wrong.so").write_bytes(b"wrong contract")
        assert _stale_cpps(tmp_path, platform="a5sim") == [cpp]

    def test_content_edit_with_preserved_mtime_requires_new_hash(self, tmp_path):
        kernel = self._kernel(tmp_path)
        self._config(tmp_path, [kernel])
        self._compile_sidecar(kernel)
        cpp = Path(kernel["source"])
        mtime = cpp.stat().st_mtime
        cpp.write_text("// changed kernel\n")
        _set_mtime(cpp, mtime)
        assert _stale_cpps(tmp_path, platform="a5sim") == [cpp]

    def test_touch_still_invalidates_exact_hashed_sidecar(self, tmp_path):
        kernel = self._kernel(tmp_path)
        self._config(tmp_path, [kernel])
        self._compile_sidecar(kernel)
        cpp = Path(kernel["source"])
        _set_mtime(cpp, cpp.stat().st_mtime + 100)
        assert _stale_cpps(tmp_path, platform="a5sim") == [cpp]

    def test_local_header_change_requires_new_hash(self, tmp_path):
        kernel = self._kernel(tmp_path)
        cpp = Path(kernel["source"])
        cpp.write_text('#include "local.h"\n')
        header = cpp.with_name("local.h")
        header.write_text("// version one\n")
        self._config(tmp_path, [kernel])
        self._compile_sidecar(kernel)
        header.write_text("// version two\n")
        assert _stale_cpps(tmp_path, platform="a5sim") == [cpp]

    def test_relocation_keeps_generated_code_identity(self, tmp_path):
        original = tmp_path / "original"
        kernel = self._kernel(original)
        self._config(original, [kernel])
        self._compile_sidecar(kernel)
        moved = tmp_path / "moved"
        shutil.copytree(original, moved)
        shutil.rmtree(original)
        assert _stale_cpps(moved, platform="a5sim") == []

    def test_l3_child_config_uses_its_own_registration_metadata(self, tmp_path):
        child = tmp_path / "next_levels" / "rank0"
        kernel = self._kernel(child)
        self._config(child, [kernel])
        self._compile_sidecar(kernel)
        assert _stale_cpps(tmp_path, platform="a5sim") == []

    @pytest.mark.parametrize("platform", ["a5", "a5sim"])
    def test_legacy_registration_checks_runtime_sibling(self, tmp_path, platform):
        kernel = self._kernel(tmp_path)
        del kernel["code_name"]
        self._config(tmp_path, [kernel])
        self._compile_sidecar(kernel, platform)
        assert _stale_cpps(tmp_path, platform=platform) == []
        cpp = Path(kernel["source"])
        (sidecar,) = cpp.parent.glob("shared*.so" if platform.endswith("sim") else "shared*.o")
        _set_mtime(sidecar, cpp.stat().st_mtime - 100)
        assert _stale_cpps(tmp_path, platform=platform) == [cpp]

    def test_replay_requires_matching_compile_options(self, tmp_path):
        from pypto.runtime import device_runner

        if not hasattr(device_runner, "_compile_options_identity"):
            pytest.skip("SDK predates option-specific kernel binaries")
        kernel = self._kernel(tmp_path)
        self._config(tmp_path, [kernel])
        self._compile_sidecar(kernel)
        with patch.object(device_runner, "_compile_options_identity", return_value="different"):
            assert _stale_cpps(tmp_path, platform="a5sim") == [Path(kernel["source"])]

    @pytest.mark.parametrize("fresh", [False, True])
    def test_setup_invalidates_only_missing_generated_cache(self, tmp_path, fresh):
        import importlib

        kernel = self._kernel(tmp_path)
        self._config(tmp_path, [kernel])
        if fresh:
            self._compile_sidecar(kernel)
        replay = importlib.import_module("pypto.runtime.debug.replay")
        pto = importlib.import_module("pypto.runtime.debug.pto_rebuild")
        with (
            patch.object(pto, "rebuild_kernel_cpp_from_pto"),
            patch.object(replay, "invalidate_binary_cache") as invalidate,
        ):
            _setup_runtime_dir(str(tmp_path), compile_label="test", platform="a5sim")
        assert invalidate.call_count == int(not fresh)

    @pytest.mark.parametrize("options", [{"external": True}, {"builtin": True}, {"vpto_sources": ["helper.pto"]}])
    def test_runtime_owned_caches_do_not_require_a_sidecar(self, tmp_path, options):
        kernel = self._kernel(tmp_path, **options)
        self._config(tmp_path, [kernel])
        assert _stale_cpps(tmp_path, platform="a5sim") == []


class TestFormatStalePaths:
    """`_format_stale_paths` renders work-dir-relative paths with truncation."""

    def test_short_list_not_truncated(self, tmp_path):
        paths = [tmp_path / "kernels" / "a.cpp", tmp_path / "orchestration" / "b.cpp"]
        assert _format_stale_paths(paths, tmp_path) == "kernels/a.cpp, orchestration/b.cpp"

    def test_long_list_is_truncated(self, tmp_path):
        paths = [tmp_path / "kernels" / f"k{i}.cpp" for i in range(8)]
        out = _format_stale_paths(paths, tmp_path, max_show=5)
        assert out.endswith("(+3 more)")
        assert "k0.cpp" in out and "k4.cpp" in out and "k5.cpp" not in out


class TestSetupRuntimeDir:
    """`_setup_runtime_dir` invalidates binaries iff some cpp is stale.

    ``pypto.runtime.debug.replay`` is shadowed by a same-named function
    re-exported from the parent ``debug`` package, so we resolve the
    submodule via :func:`importlib.import_module` to patch its attributes.
    """

    @staticmethod
    def _patch_pypto_helpers():
        import importlib
        replay_mod = importlib.import_module("pypto.runtime.debug.replay")
        pto_mod = importlib.import_module("pypto.runtime.debug.pto_rebuild")
        return (
            patch.object(replay_mod, "invalidate_binary_cache"),
            patch.object(pto_mod, "rebuild_kernel_cpp_from_pto"),
        )

    def test_no_stale_keeps_cached_binaries(self, tmp_path):
        """No edited cpp → invalidate_binary_cache must NOT be called."""
        inv_p, pto_p = self._patch_pypto_helpers()
        with inv_p as mock_inv, pto_p:
            _setup_runtime_dir(str(tmp_path), compile_label="compile", platform="a5sim")
        mock_inv.assert_not_called()

    def test_stale_cpp_triggers_invalidation(self, tmp_path):
        """Edited cpp (newer than .so) → invalidate_binary_cache called once."""
        kernels = tmp_path / "kernels" / "aiv"
        kernels.mkdir(parents=True)
        cpp = kernels / "foo.cpp"
        so = kernels / "foo.so"
        so.write_text("")
        cpp.write_text("// new")
        _set_mtime(so, 1000.0)
        _set_mtime(cpp, 2000.0)

        inv_p, pto_p = self._patch_pypto_helpers()
        with inv_p as mock_inv, pto_p:
            _setup_runtime_dir(str(tmp_path), compile_label="compile", platform="a5sim")
        mock_inv.assert_called_once()

    def test_missing_dir_raises(self, tmp_path):
        """Non-existent runtime_dir → ValueError surfaces."""
        missing = tmp_path / "does_not_exist"
        with pytest.raises(ValueError, match="runtime_dir does not exist"):
            _setup_runtime_dir(str(missing), compile_label="compile", platform="a5sim")


class TestLogLevelConsumption:
    """`config['log_level']` is consumed as a harness-only key."""

    def test_log_level_invokes_configure_log(self, three_kinds_specs, build_dir):
        """config['log_level'] → configure_log(level), then a restore on the way out."""
        compile_p, exec_p = _patch_compile_and_execute(build_dir)
        with compile_p, exec_p, \
             patch("pypto.runtime.log_config.configure_log") as mock_cfg, \
             patch("pypto.runtime.log_config.current_level", return_value=30):
            run(
                fn=object(),
                specs=three_kinds_specs,
                config=dict(platform="a2a3sim", device_id=0, log_level="debug"),
            )
        assert [c.args for c in mock_cfg.call_args_list] == [("debug",), (30,)]

    def test_log_level_does_not_leak_into_the_next_run(
        self, three_kinds_specs, build_dir,
    ):
        """configure_log is process-global, so a sweep sharing one process must
        not inherit the previous run's level. The restore happens even when the
        run fails, so a bad variant cannot poison the rest of the sweep."""
        compile_p, exec_p = _patch_compile_and_execute(build_dir)
        with compile_p, exec_p, \
             patch("pypto.runtime.log_config.configure_log") as mock_cfg, \
             patch("pypto.runtime.log_config.current_level", return_value=30):
            # Variant 1 raises the level and fails validation.
            noisy = run(
                fn=object(),
                specs=three_kinds_specs,
                config=dict(platform="a2a3sim", device_id=0, log_level="debug"),
                golden_fn=lambda values: values["y"].fill_(7.0),
            )
            noisy_calls = [c.args for c in mock_cfg.call_args_list]
            # Variant 2 sets no level of its own.
            mock_cfg.reset_mock()
            run(
                fn=object(),
                specs=three_kinds_specs,
                config=dict(platform="a2a3sim", device_id=0),
            )
            quiet_calls = [c.args for c in mock_cfg.call_args_list]
        assert not noisy.passed  # the failure is what makes the restore load-bearing
        assert noisy_calls == [("debug",), (30,)]  # raised, then put back
        assert quiet_calls == []  # so variant 2 inherits nothing

    def test_log_level_not_forwarded_to_the_dispatch(
        self, three_kinds_specs, build_dir,
    ):
        """log_level is popped — it never reaches the RunConfig."""
        captured: dict = {}

        def fake_execute(_w, _t, **kw):
            captured.update(kw)

        compile_p, exec_p = _patch_compile_and_execute(build_dir, fake_execute=fake_execute)
        with compile_p, exec_p, patch("pypto.runtime.log_config.configure_log"):
            run(
                fn=object(),
                specs=three_kinds_specs,
                config=dict(platform="a2a3sim", device_id=0, log_level="debug"),
            )
        assert not hasattr(captured["config"], "log_level")

    def test_no_log_level_skips_configure_log(self, three_kinds_specs, build_dir):
        """No log_level key → configure_log not called."""
        compile_p, exec_p = _patch_compile_and_execute(build_dir)
        with compile_p, exec_p, \
             patch("pypto.runtime.log_config.configure_log") as mock_cfg:
            run(
                fn=object(),
                specs=three_kinds_specs,
                config=dict(platform="a2a3sim", device_id=0),
            )
        mock_cfg.assert_not_called()


class TestReloadFromDir:
    """`_reload_from_dir` rebuilds the compiled handle from a runtime_dir."""

    @staticmethod
    def _fake_ir(from_dir, attr):
        """A ``pypto.ir`` stand-in exposing *attr* with a mocked ``from_dir``.

        CI ships a lightweight pypto where ``pypto.ir`` cannot be import-patched,
        so the in-function import resolves to this instead.
        """
        module = types.ModuleType("pypto.ir")
        setattr(module, attr, type(attr, (), {"from_dir": from_dir}))
        return module

    @pytest.mark.parametrize("platform", ["a2a3", "a2a3sim", "a5", "a5sim"])
    def test_l2_build_reconstructs_single_chip_handle(self, tmp_path, platform):
        """The L2 reload API receives the canonical platform and codegen backend."""
        sentinel = object()
        calls = []

        def from_dir(output_dir, *, platform=None, backend_type=None):
            calls.append((output_dir, platform, backend_type))
            return sentinel

        cfg = _run_config(platform=platform)
        with patch.dict(
            sys.modules, {"pypto.ir": self._fake_ir(from_dir, "CompiledProgram")}
        ):
            assert _reload_from_dir(tmp_path, cfg) is sentinel
        assert calls == [(tmp_path, platform, cfg.backend_type)]

    @pytest.mark.parametrize("platform", ["a2a3", "a2a3sim", "a5", "a5sim"])
    def test_l3_build_reconstructs_with_run_overrides(self, tmp_path, platform):
        """The strict L3 reload signature also preserves distributed overrides."""
        (tmp_path / "distributed_meta.json").write_text("{}")
        sentinel = object()
        calls = []

        def from_dir(output_dir, *, platform=None, backend_type=None, distributed_config=None):
            calls.append((output_dir, platform, backend_type, distributed_config))
            return sentinel

        cfg = _run_config(platform=platform, distributed_config="DC")
        with patch.dict(
            sys.modules,
            {"pypto.ir": self._fake_ir(from_dir, "DistributedCompiledProgram")},
        ):
            assert _reload_from_dir(tmp_path, cfg) is sentinel
        assert calls == [(tmp_path, platform, cfg.backend_type, "DC")]


class TestShareInPlace:
    """``_share_in_place`` prepares per-call IO buffers for the prepared L3 worker."""

    def test_makes_shared_and_contiguous(self):
        a = torch.zeros((4, 4), dtype=torch.float32)
        b = torch.zeros((4, 4), dtype=torch.float32).t()  # non-contiguous view
        tensors = {"a": a, "b": b}
        _share_in_place(tensors)
        assert tensors["a"].is_shared() and tensors["a"].is_contiguous()
        assert tensors["b"].is_shared() and tensors["b"].is_contiguous()
        # An already-shared+contiguous tensor is left as the same object.
        assert tensors["a"] is a


_BENCH_L3_CFG = _run_config(platform="a2a3")


def test_l3_benchmark_reuses_persistent_windows_without_runtime_reset(monkeypatch):
    """L3 benchmark rounds retain CommDomains and rely on kernel-side signal clears."""
    call = {}

    def _benchmark(compiled, args, **kwargs):
        call["compiled"] = compiled
        call["args"] = args
        call["kwargs"] = kwargs
        return None

    fake_runtime = types.ModuleType("pypto.runtime")
    fake_runtime.benchmark = _benchmark
    compiled = object()
    tensors = {"x": torch.zeros(1)}
    monkeypatch.setattr("golden.runner._ordered_args", lambda *_a, **_k: ["ORDERED"])

    with patch.dict(sys.modules, {"pypto.runtime": fake_runtime}):
        result = _run_benchmark_l3(
            compiled,
            [],
            tensors,
            {},
            _BENCH_L3_CFG,
            rounds=7,
            warmup=2,
        )

    assert result is None
    assert call == {
        "compiled": compiled,
        "args": ["ORDERED"],
        "kwargs": {
            "rounds": 7,
            "warmup": 2,
            "config": _BENCH_L3_CFG,
            "persistent": True,
            "reset_persistent_windows": False,
        },
    }


@pytest.mark.parametrize("use_jit", [False, True])
def test_nonresident_validation_precedes_benchmark_mutation(
    tmp_path, monkeypatch, use_jit
):
    """Benchmark reuse must not overwrite the dedicated correctness result."""
    compiled = _FakeCompiled(tmp_path)
    specs = _stamped([TensorSpec("y", [1], torch.float32)], {"y": "out"})
    monkeypatch.setenv("PYPTO_BENCH", "1")

    def _dispatch(_compiled, _specs, tensors, _scalars, _cfg):
        tensors["y"].zero_()

    def _benchmark(_compiled, _specs, tensors, *_args):
        tensors["y"].fill_(1.0)
        return "BENCH"

    with (
        patch("golden.runner._dispatch", side_effect=_dispatch),
        patch("golden.runner._is_l3", return_value=True),
        patch("golden.runner._run_benchmark_l3", side_effect=_benchmark),
        patch("pypto.ir.compile", return_value=compiled),
    ):
        if use_jit:
            fn = types.SimpleNamespace(compile=MagicMock(return_value=compiled))
            result = run(fn, specs, golden_fn=lambda values: values["y"].zero_())
        else:
            result = run(
                fn=object(), specs=specs,
                golden_fn=lambda values: values["y"].zero_(),
            )

    assert result.passed, result.error
    assert result.bench == "BENCH"


@pytest.mark.parametrize("l3", [False, True])
def test_benchmark_propagates_device_runtime_error(monkeypatch, l3):
    def _benchmark(*_args, **_kwargs):
        raise RuntimeError("DEVICE DISPATCH FAILED")

    fake_runtime = types.ModuleType("pypto.runtime")
    fake_runtime.benchmark = _benchmark
    cfg = _run_config()
    with patch.dict(sys.modules, {"pypto.runtime": fake_runtime}):
        with pytest.raises(RuntimeError, match="DEVICE DISPATCH FAILED"):
            if l3:
                monkeypatch.setattr("golden.runner._ordered_args", lambda *_a, **_k: [])
                _run_benchmark_l3(object(), [], {}, {}, cfg, rounds=1, warmup=1)
            else:
                _run_benchmark(object(), [], {}, {}, cfg, rounds=1, warmup=1)


def test_l3_benchmark_tolerates_only_missing_strace(monkeypatch):
    def _benchmark(*_args, **_kwargs):
        raise RuntimeError("benchmark(): no [STRACE] markers captured")

    fake_runtime = types.ModuleType("pypto.runtime")
    fake_runtime.benchmark = _benchmark
    monkeypatch.setattr("golden.runner._ordered_args", lambda *_a, **_k: [])
    cfg = _run_config()
    with patch.dict(sys.modules, {"pypto.runtime": fake_runtime}):
        assert _run_benchmark_l3(object(), [], {}, {}, cfg, rounds=1, warmup=1) is None


def test_l3_benchmark_rejects_stepped_scalar():
    # Stepped drivers benchmark on the resident dispatch path; the non-resident
    # L3 benchmark expands one args list per launch and must refuse instead of
    # silently repeating epoch values.
    epoch = ScalarSpec("epoch", torch.int32, 0, benchmark_step=43)
    with pytest.raises(ValueError, match="non-resident L3 benchmark.*benchmark_step"):
        _run_benchmark_l3(
            compiled=object(),
            specs=[epoch],
            tensors={},
            scalar_specs_eff={"epoch": epoch},
            cfg=_run_config(),
            rounds=3,
            warmup=2,
        )


def test_l2_benchmark_rejects_stepped_scalar():
    epoch = ScalarSpec("epoch", torch.int32, 0, benchmark_step=43)
    with pytest.raises(ValueError, match="L2 benchmark.*benchmark_step"):
        _run_benchmark(
            compiled=object(),
            specs=[epoch],
            tensors={},
            scalar_specs_eff={"epoch": epoch},
            cfg=_run_config(),
            rounds=3,
            warmup=2,
        )


class TestL3ParameterAbi:
    """L3 goes through the same spec-order ABI gate as L2: nothing rebinds a
    spec list that drifted from the kernel signature."""

    @staticmethod
    def _compiled(*infos):
        return types.SimpleNamespace(_get_metadata=lambda: (list(infos), None, None))

    @staticmethod
    def _x_info(name="x__ssa_v0"):
        return _l3_info(name, shape=[1], dtype=torch.float32)

    @staticmethod
    def _epoch_info(name="epoch__ssa_v0"):
        return _l3_info(name, dtype=torch.int32)

    def test_extra_spec_rejected_for_stale_artifact(self):
        compiled = self._compiled(self._x_info())
        specs = [
            TensorSpec("x", [1], torch.float32),
            ScalarSpec("moe_epoch_base", torch.int32, 0),
        ]
        with _l3_abi_environment():
            with pytest.raises(ValueError, match="moe_epoch_base.*recompile"):
                _validate_compiled_spec_abi(compiled, specs)

    def test_compiled_parameter_without_spec_rejected(self):
        compiled = self._compiled(
            self._x_info(), self._epoch_info("moe_epoch_base__ssa_v0")
        )
        specs = [TensorSpec("x", [1], torch.float32)]
        with _l3_abi_environment():
            with pytest.raises(ValueError, match="moe_epoch_base.*recompile"):
                _validate_compiled_spec_abi(compiled, specs)

    def test_spec_order_mismatch_rejected(self):
        """Same names, wrong order — previously rescued by the name-keyed reorder."""
        compiled = self._compiled(self._epoch_info("epoch__ssa_v3"), self._x_info())
        specs = [
            TensorSpec("x", [1], torch.float32),
            ScalarSpec("epoch", torch.int32, 7),
        ]
        with _l3_abi_environment():
            with pytest.raises(ValueError, match="parameter order"):
                _validate_compiled_spec_abi(compiled, specs)

    def test_matching_order_accepted_and_terminal_ssa_suffix_stripped(self):
        compiled = self._compiled(self._x_info(), self._epoch_info("epoch__ssa_v3"))
        specs = [
            TensorSpec("x", [1], torch.float32),
            ScalarSpec("epoch", torch.int32, 7),
        ]
        with _l3_abi_environment():
            _validate_compiled_spec_abi(compiled, specs)
        assert specs[0].direction == "in"


class _ResidentRT:
    """Recording stand-in for the prepared ``DistributedWorker``.

    Every worker call lands in :attr:`ops` as an ``(op, payload)`` pair, so a
    test asserts on what happened instead of embedding assertions in the fake.
    *on_dispatch* is called with the 1-based dispatch index and may raise;
    *readback* is the tensor ``copy_stacked_from`` writes into its destination.
    """

    def __init__(self, *, stacked_handle=None, on_dispatch=None, readback=None):
        self.ops: list[tuple[str, object]] = []
        self._stacked_handle = stacked_handle
        self._on_dispatch = on_dispatch
        self._readback = readback

    def payloads(self, op: str) -> list:
        return [payload for name, payload in self.ops if name == op]

    def kinds(self) -> list[str]:
        return [name for name, _ in self.ops]

    def __enter__(self):
        return self

    def __exit__(self, *_a):
        return False

    def alloc_stacked_tensor(self, host, worker_ids=None):
        self.ops.append(("alloc_stacked", (tuple(host.shape), worker_ids, host)))
        if self._stacked_handle is not None:
            return self._stacked_handle
        return types.SimpleNamespace(full_shape=tuple(host.shape))

    def alloc_tensor(self, shape, dtype, *, init=None, worker_id=0):
        self.ops.append(("alloc", (tuple(shape), dtype, init, worker_id)))
        return types.SimpleNamespace(worker_id=worker_id)

    def free_stacked_tensor(self, handle):
        self.ops.append(("free_stacked", handle))

    def free_tensor(self, handle, *, worker_id=0):
        self.ops.append(("free", (handle, worker_id)))

    def copy_stacked_from(self, handle, host):
        self.ops.append(("readback", handle))
        if self._readback is not None:
            host.copy_(self._readback)

    def __call__(self, *args, config=None):
        self.ops.append(("dispatch", (args, config)))
        if self._on_dispatch is not None:
            self._on_dispatch(len(self.payloads("dispatch")))


def _resident_dcp(rt, prepare_log=None):
    """A ``DistributedCompiledProgram`` stand-in whose ``prepare()`` yields *rt*."""

    class _DCP:
        def prepare(self, *args, **kwargs):
            if prepare_log is not None:
                prepare_log.append((args, kwargs))
            return rt

    return _DCP


def _resident_modules(dcp_cls, *, bench_capture=None, parse_stats=None, runtime=None):
    """``sys.modules`` entries `_run_l3_resident` imports, as fakes.

    Passing *bench_capture* / *parse_stats* adds the ``pypto.runtime.bench`` and
    ``pypto.runtime.log_config`` stubs the benchmark branch needs; *runtime*
    installs a ``pypto.runtime`` carrying ``StackedDeviceTensor``.
    """
    dcp_mod = types.ModuleType("pypto.ir.distributed_compiled_program")
    dcp_mod.DistributedCompiledProgram = dcp_cls
    mods = {"pypto.ir.distributed_compiled_program": dcp_mod}
    if bench_capture is not None:
        bench = types.ModuleType("pypto.runtime.bench")
        bench._STRACE_LOG_LEVEL = "v9"
        bench._capture_fd_stderr = bench_capture
        bench._parse_stats_from_strace = parse_stats
        log = types.ModuleType("pypto.runtime.log_config")
        log.configure_log = lambda _level: None
        log.current_level = lambda: "v0"
        mods["pypto.runtime.bench"] = bench
        mods["pypto.runtime.log_config"] = log
    if runtime is not None:
        mods["pypto.runtime"] = runtime
    return mods


class _NullCapture:
    """Stand-in for ``_capture_fd_stderr``: touches the log path, diverts nothing."""

    def __init__(self, path):
        self.path = path

    def __enter__(self):
        self.path.touch()
        return None

    def __exit__(self, *_a):
        return False


class _LoudCapture:
    """``_capture_fd_stderr`` stand-in that leaves a recognizable log behind."""

    BLOB = "STRACE-NOISE-" + "x" * 64

    def __init__(self, path):
        self.path = path

    def __enter__(self):
        self.path.write_text(self.BLOB)
        return None

    def __exit__(self, *_a):
        return False


def _stub_l3_helpers(monkeypatch, pure_out=frozenset()):
    """Bypass the real metadata / RunConfig helpers around `_run_l3_resident`."""
    import golden.runner as R

    monkeypatch.setattr(R, "_l3_pure_out_names", lambda _c: set(pure_out))


_RESIDENT_CFG = _run_config(platform="a2a3")
_RESIDENT_KWARGS = dict(
    cfg=_RESIDENT_CFG,
    golden_outputs=None,
    rtol=1e-5,
    atol=1e-5,
    compare_fn={},
)


class TestResidentPath:
    """resident specs route through the L3 prepare() worker."""

    def _resident_specs(self):
        return [
            TensorSpec("x", [4], torch.float32, init_value=torch.randn),     # per-call input
            TensorSpec("w", [4], torch.float32, init_value=torch.ones,       # whole-tensor resident
                       resident=0),
            TensorSpec("y", [4], torch.float32),             # output
        ]

    def test_dispatch_slots_preserves_existing_positional_run_arguments(self):
        constexpr = {"TILE": 8}
        bound = inspect.signature(run).bind(
            object(), [], None, None, None, 1e-5, 1e-5, None, False, None, False,
            None, None, "host", False, None, True, constexpr,
        )
        bound.apply_defaults()

        assert bound.arguments["return_tensors"] is True
        assert bound.arguments["constexpr"] is constexpr
        assert bound.arguments["dispatch_slots"] == 1

    def test_resident_routes_to_l3_resident_not_single_chip(self, build_dir):
        """A resident spec dispatches via _run_l3_resident; execute_compiled never runs."""

        with (
            patch("pypto.ir.compile", return_value=_FakeCompiled(build_dir)),
            patch(
                "golden.runner._dispatch",
                side_effect=lambda *a, **k: pytest.fail("single-chip path must not run for resident"),
            ),
            patch("golden.runner._run_l3_resident", return_value=None) as l3res,
        ):
            r = run(fn=object(), specs=self._resident_specs())

        assert r.passed, f"unexpected failure: {r.error}"
        l3res.assert_called_once()

    def test_runtime_dir_resident_enables_embedded_benchmark(self, tmp_path, monkeypatch):
        prebuilt = tmp_path / "prebuilt"
        prebuilt.mkdir()
        specs = self._resident_specs()
        directions = {"x": "In", "w": "In", "y": "Out"}
        compiled = _artifact(prebuilt, *[
            _l3_info(
                f"{spec.name}__ssa_v0", shape=spec.shape, dtype=spec.dtype,
                direction=getattr(_FakeParamDirection, directions[spec.name]),
            )
            for spec in specs
        ])
        monkeypatch.setenv("PYPTO_BENCH", "1")

        with (
            _l3_abi_environment(),
            patch("golden.runner._reload_from_dir", return_value=compiled),
            patch("golden.runner._run_l3_resident", return_value=None) as l3res,
            patch("golden.runner._dispatch") as execute,
        ):
            result = run(fn=object(), specs=specs, runtime_dir=str(prebuilt))

        assert result.passed, result.error
        assert l3res.call_args.kwargs["benchmark_enabled"] is True
        execute.assert_not_called()

    def test_resident_benchmark_reuses_handle_and_advances_stepped_scalar(self, monkeypatch):
        """The resident L3 benchmark reuses one handle in persistent mode."""
        state_handle = object()
        state_spec = TensorSpec(
            "state", [2, 4], torch.float32,
            init_value=torch.arange(8, dtype=torch.float32).reshape(2, 4),
            resident="stacked",
        )
        state_init = state_spec.create_tensor()
        epoch_spec = ScalarSpec("epoch", torch.int32, 0, benchmark_step=43)
        rt = _ResidentRT(stacked_handle=state_handle)
        prepared = []

        monkeypatch.setenv("PYPTO_BENCH", "1")
        monkeypatch.setenv("PYPTO_BENCH_ROUNDS", "3")
        monkeypatch.setenv("PYPTO_BENCH_WARMUP", "2")
        _stub_l3_helpers(monkeypatch)

        dcp = _resident_dcp(rt, prepare_log=prepared)
        mods = _resident_modules(
            dcp,
            bench_capture=_NullCapture,
            parse_stats=lambda *_a, **_k: types.SimpleNamespace(host_wall_us=[]),
        )
        with patch.dict(sys.modules, mods):
            result = _run_l3_resident(
                compiled=dcp(), specs=[state_spec, epoch_spec],
                tensors={"state": state_init}, scalar_specs_eff={"epoch": epoch_spec},
                **_RESIDENT_KWARGS,
            )

        assert result is None
        assert prepared == [
            ((_RESIDENT_CFG,), {"persistent": True, "reset_persistent_windows": False})
        ]
        assert rt.kinds() == ["alloc_stacked", *["dispatch"] * 5, "free_stacked"]
        dispatched = rt.payloads("dispatch")
        assert [args[1].item() for args, _cfg in dispatched] == [0, 43, 86, 129, 172]
        assert all(args[0] is state_handle for args, _cfg in dispatched)
        assert torch.equal(rt.payloads("alloc_stacked")[0][2], state_init)

    @pytest.mark.parametrize("resident", [False, True])
    @pytest.mark.parametrize("counts", [(1, 2, 3), (1, 3, 2), (2, 2, 2)])
    def test_a5_host_graph_checks_warmup_and_measured_run_ids(self, tmp_path, monkeypatch, counts, resident):
        """Six identical CHIP calls can divide evenly while crossing a run boundary."""
        self._check_a5_run_ids(tmp_path, monkeypatch, counts, resident)

    def test_a5_host_graph_lost_last_root(self, tmp_path, monkeypatch, capsys):
        """Losing only the last chip.run turns 2/2/3 into apparently valid 2/2/2."""
        self._check_a5_run_ids(tmp_path, monkeypatch, (2, 2, 3), resident=True, lost_root=True)
        assert "dropped" in capsys.readouterr().out

    def _check_a5_run_ids(self, tmp_path, monkeypatch, counts, resident, lost_root=False):
        monkeypatch.setenv("PYPTO_BENCH_ROUNDS", "2")
        monkeypatch.setenv("PYPTO_BENCH_WARMUP", "1")
        _stub_l3_helpers(monkeypatch)
        rt = _ResidentRT()
        compiled = _resident_dcp(rt)()
        compiled._distributed_config = types.SimpleNamespace(device_ids=[0, 1])
        compiled.output_dir = tmp_path
        chip = tmp_path / "next_levels" / "chip"
        chip.mkdir(parents=True)
        (chip / "kernel_config.py").write_text("RUNTIME_CONFIG = {'runtime': 'host_build_graph'}\n")
        cfg = _run_config(platform="a5")
        count = ScalarSpec("count", torch.int32, 1, compile_runtime=True, benchmark_step=1)

        def parse_stats(_log, *, rounds, warmup, distributed):
            assert distributed
            # Mirror PyPTO's equal chunks. Rank 0 always dispatches once per run.
            ids = [run for run, n in zip((7, 9, 11), counts, strict=True) for _ in range(n)]
            if lost_root:
                ids.pop()  # PyPTO skips dispatches without a root, even with device spans.
            assert len(ids) == 6

            def call(run):
                spans = {
                    "chip.group_read": types.SimpleNamespace(attrs="run_id=7"),
                    "chip.run": types.SimpleNamespace(attrs=f"run_id={run} slot_id=0"),
                }
                return types.SimpleNamespace(by_name=lambda: spans)

            rows = [
                {0: [call(run)], 1: [call(i) for i in ids[2 * k:2 * k + 2]]}
                for k, run in enumerate((7, 9, 11))
            ][warmup:]
            assert len(rows) == rounds
            return types.SimpleNamespace(
                rounds=rounds, warmup=warmup, rounds_dispatches=rows,
                invocations=[iv for row in rows for rank in row.values() for iv in rank],
                host_wall_us=[101, 51, 91][warmup:], device_wall_us=[100, 50, 90][warmup:],
                fallback_flattened=False, unstable_dispatch_slots=False,
            )

        def benchmark(_compiled, _args, *, rounds, warmup, **kwargs):
            return parse_stats(None, rounds=rounds, warmup=warmup, distributed=True)

        mods = _resident_modules(
            type(compiled), bench_capture=_NullCapture, parse_stats=parse_stats,
            runtime=types.SimpleNamespace(benchmark=benchmark),
        )
        if lost_root:
            log = (
                "[STRACE] v=1 pid=1 tid=1 inv=7 hid=1 depth=2 "
                "name=chip.run.runner_run.device_wall ts=1 dur=50000 clk=dev\n"
                "[HOSTLOG_DROPS] v=1 pid=1 new=1 total=1 queue_full=1 "
                "claim_exhausted=0 output_failed=0 not_admitted=0\n"
            )

            @contextmanager
            def capture(path):
                path.write_text(log)
                yield

            mods["pypto.runtime.bench"]._capture_fd_stderr = capture
            mods["simpler_setup.tools.strace_timing"] = types.SimpleNamespace(
                parse_drop_summaries=lambda lines: {1: {"total": 1}} if list(lines) == log.splitlines() else {},
            )
        with patch.dict(sys.modules, mods), patch("golden.runner._report_bench") as report:
            if resident:
                stats = _run_l3_resident(
                    compiled, [count], {}, {"count": count}, benchmark_enabled=True,
                    **{**_RESIDENT_KWARGS, "cfg": cfg},
                )
                assert [args[0].item() for args, _ in rt.payloads("dispatch")] == [1, 2, 3]
            else:
                stats = _run_benchmark_l3(compiled, [], {}, {}, cfg, rounds=2, warmup=1)
        if counts == (2, 2, 2):
            report.assert_called_once()
            assert (stats.warmup, stats.rounds) == (1, 2)
            assert stats.device_wall_us == [50, 90] and stats.host_wall_us == [51, 91]
            assert len(stats.invocations) == 6
            assert [len(row[1]) for row in stats.rounds_dispatches] == [2, 2]
        else:
            report.assert_not_called()
            assert stats is None

    @pytest.mark.parametrize("slots", [1, 2])
    def test_skewed_ranks_with_caller_managed_window(self, monkeypatch, slots):
        monkeypatch.setenv("PYPTO_BENCH_ROUNDS", "2")
        monkeypatch.setenv("PYPTO_BENCH_WARMUP", "1")
        _stub_l3_helpers(monkeypatch)
        # The caller partitions one shared window by the number of in-flight
        # calls. The slow rank returns its previous observation on each call.
        window = torch.zeros(slots, dtype=torch.int32)
        in_flight_at_submit = []
        observations = []

        class _SkewedRT(_ResidentRT):
            def submit(self, compiled, output, config=None):
                step = len(in_flight_at_submit) + 1
                in_flight_at_submit.append(step - len(observations))
                index = (step - 1) % slots
                window[index] = step

                def finish():
                    output.fill_(observations[-1] if observations else 0)
                    observations.append(window[index].item())

                return types.SimpleNamespace(result=finish)

            def __call__(self, output, config=None):
                self.submit(compiled, output).result()

        class _Compiled:
            def prepare(self, config=None, *, inherited_host_tensors=None, window_sources=None, **kwargs):
                assert window_sources["signals"][0] is window
                return _SkewedRT()

        compiled = _Compiled()
        output = torch.full((1,), -1.0)
        specs = _stamped([TensorSpec("y", [1], torch.float32, init_value=output)], {"y": "out"})
        mods = _resident_modules(
            _Compiled, bench_capture=_NullCapture,
            parse_stats=lambda *_a, **_k: types.SimpleNamespace(host_wall_us=[]),
        )
        with patch.dict(sys.modules, mods):
            _run_l3_resident(
                compiled, specs, {"y": output}, {}, benchmark_enabled=True, persistent=True,
                dispatch_slots=slots, window_sources={"signals": [window]},
                **{**_RESIDENT_KWARGS, "golden_outputs": {"y": torch.zeros(1)}},
            )
        assert in_flight_at_submit == [1, 1, slots]
        assert observations == [1, 2, 3]
        assert output.item() == 2

    @pytest.mark.parametrize("direction", ["out", "inout"])
    def test_two_slot_rejects_shared_writable_resident_state_before_prepare(self, monkeypatch, direction):
        prepared = []
        dcp = _resident_dcp(_ResidentRT(), prepare_log=prepared)
        specs = _stamped([TensorSpec("kv", [2, 4], torch.float32, resident="stacked")], {"kv": direction})
        _stub_l3_helpers(monkeypatch)
        with (
            patch.dict(sys.modules, _resident_modules(dcp)),
            pytest.raises(ValueError, match="writable resident.*kv"),
        ):
            _run_l3_resident(
                dcp(), specs, {"kv": torch.zeros(2, 4)}, {}, benchmark_enabled=True,
                persistent=True, dispatch_slots=2, **_RESIDENT_KWARGS,
            )
        assert not prepared

    def test_two_slot_outputs_are_registered_before_prepare_and_copy_with_grad_guard(
        self, monkeypatch,
    ):
        events = []

        class _Handle:
            def __init__(self, index):
                self.index = index

            def result(self):
                events.append(("result", self.index))

        class _AsyncRT(_ResidentRT):
            def __init__(self):
                super().__init__()
                self.submissions = []

            def submit(self, compiled, *args, config=None):
                assert compiled is dcp
                output = args[0]
                output.fill_(10 + len(self.submissions))
                self.submissions.append(output)
                events.append(("submit", len(self.submissions)))
                return _Handle(len(self.submissions))

        output_storage = torch.zeros(8, 8, dtype=torch.float32, requires_grad=True)
        output = output_storage.t()
        output_spec = _stamped(
            [TensorSpec("y", [8, 8], torch.float32, init_value=output)], {"y": "out"}
        )[0]
        rt = _AsyncRT()
        inherited = []

        class _InheritedDCP:
            def prepare(self, config=None, *, inherited_host_tensors=None, **kwargs):
                inherited.extend(inherited_host_tensors or ())
                return rt

        monkeypatch.setenv("PYPTO_BENCH_ROUNDS", "3")
        monkeypatch.setenv("PYPTO_BENCH_WARMUP", "1")
        _stub_l3_helpers(monkeypatch)
        dcp = _InheritedDCP()
        mods = _resident_modules(
            _InheritedDCP,
            bench_capture=_NullCapture,
            parse_stats=lambda *_a, **_k: types.SimpleNamespace(host_wall_us=[]),
        )
        with patch.dict(sys.modules, mods):
            _run_l3_resident(
                compiled=dcp,
                specs=[output_spec],
                tensors={"y": output},
                scalar_specs_eff={},
                benchmark_enabled=True,
                persistent=True,
                dispatch_slots=2,
                **_RESIDENT_KWARGS,
            )

        assert events == [
            ("submit", 1), ("submit", 2), ("result", 1),
            ("submit", 3), ("result", 2), ("result", 3),
        ]
        assert rt.submissions[0] is rt.submissions[2]
        assert rt.submissions[0] is not rt.submissions[1]
        assert all(slot.is_shared() for slot in rt.submissions)
        assert all(slot.is_contiguous() and slot.device.type == "cpu" for slot in rt.submissions)
        assert all(
            any(entry.data_ptr() == slot.data_ptr() for entry in inherited)
            for slot in rt.submissions
        )
        assert torch.equal(output, torch.full((8, 8), 12.0))

    def test_two_slot_submit_failure_drains_previously_accepted_handle(self, monkeypatch):
        class _Handle:
            def __init__(self):
                self.result_calls = 0

            def result(self):
                self.result_calls += 1

        class _AsyncRT(_ResidentRT):
            def __init__(self):
                super().__init__()
                self.handles = []
                self.submit_count = 0

            def submit(self, compiled, *args, config=None):
                assert compiled is dcp
                self.submit_count += 1
                if self.submit_count == 2:
                    raise RuntimeError("second submit failed")
                handle = _Handle()
                self.handles.append(handle)
                return handle

        rt = _AsyncRT()

        class _InheritedDCP:
            def prepare(self, config=None, *, inherited_host_tensors=None, **kwargs):
                return rt

        dcp = _InheritedDCP()
        monkeypatch.setenv("PYPTO_BENCH_ROUNDS", "2")
        monkeypatch.setenv("PYPTO_BENCH_WARMUP", "1")
        _stub_l3_helpers(monkeypatch)
        mods = _resident_modules(
            _InheritedDCP,
            bench_capture=_NullCapture,
            parse_stats=lambda *_a, **_k: types.SimpleNamespace(host_wall_us=[]),
        )
        with (
            patch.dict(sys.modules, mods),
            pytest.raises(RuntimeError, match="second submit failed"),
        ):
            _run_l3_resident(
                compiled=dcp,
                specs=[],
                tensors={},
                scalar_specs_eff={},
                benchmark_enabled=True,
                persistent=True,
                dispatch_slots=2,
                **_RESIDENT_KWARGS,
            )

        assert rt.submit_count == 2
        assert len(rt.handles) == 1
        assert rt.handles[0].result_calls == 1

    def test_two_slot_rejects_unregistered_output_buffers(self, monkeypatch):
        output = torch.zeros(4)
        output_spec = _stamped(
            [TensorSpec("y", [4], torch.float32, init_value=output)], {"y": "out"}
        )[0]
        prepared = []

        class _NoInheritedDCP:
            def prepare(self):
                prepared.append(True)
                return _ResidentRT()

        monkeypatch.setenv("PYPTO_BENCH_ROUNDS", "2")
        monkeypatch.setenv("PYPTO_BENCH_WARMUP", "1")
        _stub_l3_helpers(monkeypatch)
        mods = _resident_modules(
            _NoInheritedDCP,
            bench_capture=_NullCapture,
            parse_stats=lambda *_a, **_k: types.SimpleNamespace(host_wall_us=[]),
        )
        with (
            patch.dict(sys.modules, mods),
            pytest.raises(ValueError, match="inherited_host_tensors"),
        ):
            _run_l3_resident(
                compiled=_NoInheritedDCP(),
                specs=[output_spec],
                tensors={"y": output},
                scalar_specs_eff={},
                benchmark_enabled=True,
                persistent=True,
                dispatch_slots=2,
                **_RESIDENT_KWARGS,
            )

        assert prepared == []

    def test_resident_benchmark_propagates_later_dispatch_failure(self, monkeypatch):
        def _fail_on_second(index):
            if index == 2:
                raise RuntimeError("persistent dispatch failed")

        rt = _ResidentRT(on_dispatch=_fail_on_second)
        parse_stats = MagicMock()

        monkeypatch.setenv("PYPTO_BENCH", "1")
        monkeypatch.setenv("PYPTO_BENCH_ROUNDS", "2")
        monkeypatch.setenv("PYPTO_BENCH_WARMUP", "1")
        _stub_l3_helpers(monkeypatch)

        dcp = _resident_dcp(rt)
        mods = _resident_modules(dcp, bench_capture=_NullCapture, parse_stats=parse_stats)
        with (
            patch.dict(sys.modules, mods),
            pytest.raises(RuntimeError, match="persistent dispatch failed"),
        ):
            _run_l3_resident(
                compiled=dcp(), specs=[], tensors={}, scalar_specs_eff={},
                cfg=_run_config(), golden_outputs=None, rtol=1e-5, atol=1e-5, compare_fn={},
            )

        assert len(rt.payloads("dispatch")) == 2
        parse_stats.assert_not_called()

    def _bench_resident(self, monkeypatch, *, validate_error, golden_outputs):
        """Run one resident benchmark whose first dispatch fails, and return stderr."""
        monkeypatch.setenv("PYPTO_BENCH", "1")
        monkeypatch.setenv("PYPTO_BENCH_ROUNDS", "2")
        monkeypatch.setenv("PYPTO_BENCH_WARMUP", "1")
        _stub_l3_helpers(monkeypatch)
        monkeypatch.setattr(
            "golden.runner._validate", MagicMock(side_effect=validate_error)
        )
        dcp = _resident_dcp(_ResidentRT())
        mods = _resident_modules(
            dcp, bench_capture=_LoudCapture, parse_stats=MagicMock()
        )
        with (
            patch.dict(sys.modules, mods),
            pytest.raises(type(validate_error)),
        ):
            _run_l3_resident(
                compiled=dcp(), specs=[], tensors={}, scalar_specs_eff={},
                cfg=_RESIDENT_CFG, golden_outputs=golden_outputs,
                rtol=1e-5, atol=1e-5, compare_fn={},
            )

    def test_resident_validation_failure_suppresses_strace_echo(
        self, monkeypatch, capsys,
    ):
        """A golden mismatch keeps its own message instead of the v9 capture.

        The capture around the resident benchmark runs at [STRACE] level, so
        echoing it would put tens of MB between the reader and the failing
        tensor line.
        """
        self._bench_resident(
            monkeypatch,
            validate_error=AssertionError("'y' FAIL shape=(4,)"),
            golden_outputs={"y": torch.zeros(4)},
        )
        err = capsys.readouterr().err
        assert _LoudCapture.BLOB not in err
        assert "capture suppressed" in err

    def test_resident_dispatch_failure_still_echoes_strace(self, monkeypatch, capsys):
        """A runtime failure is the case the echo exists for — it must survive."""
        self._bench_resident(
            monkeypatch,
            validate_error=RuntimeError("device dispatch failed"),
            golden_outputs={"y": torch.zeros(4)},
        )
        assert _LoudCapture.BLOB in capsys.readouterr().err

    def test_run_l3_resident_stacked_uses_alloc_stacked(self, monkeypatch):
        """A resident="stacked" spec uploads and frees as a stack, never per tensor."""
        rt = _ResidentRT()
        _stub_l3_helpers(monkeypatch)
        dcp = _resident_dcp(rt)

        with patch.dict(sys.modules, _resident_modules(dcp)):
            out = _run_l3_resident(
                compiled=dcp(),
                specs=[TensorSpec("w", [2, 4], torch.float32, init_value=torch.ones,
                                  resident="stacked")],
                tensors={"w": torch.ones(2, 4)}, scalar_specs_eff={},
                **_RESIDENT_KWARGS,
            )

        assert out is None
        assert rt.kinds() == ["alloc_stacked", "dispatch", "free_stacked"]
        shape, worker_ids, _host = rt.payloads("alloc_stacked")[0]
        assert (shape, worker_ids) == ((2, 4), None)  # identity worker_ids

    def test_stacked_nz_input_reuses_packed_shards(self, monkeypatch):
        class Stack:
            def __init__(self, shards, shape, worker_ids):
                self.shards, self.full_shape, self.worker_ids = shards, shape, worker_ids

            def __getitem__(self, index):
                return self.shards[index]

        packed = torch.arange(2 * 3 * 4 * 16 * 8, dtype=torch.float32).view(2, 3, 4, 16, 8)
        storage = Stack(packed.unbind(), packed.shape, (0, 1))
        rt = _ResidentRT(stacked_handle=storage)
        rt.view_tensor = lambda shard, shape, *, worker_id: shard.view(shape)
        _stub_l3_helpers(monkeypatch)
        dcp = _resident_dcp(rt)
        param = types.SimpleNamespace(name="w__ssa_v0", layout="NZ", shape=tuple(packed.shape))
        dcp._get_metadata = lambda self: ([param], [], 0)
        runtime = types.ModuleType("pypto.runtime")
        runtime.StackedDeviceTensor = Stack

        with patch.dict(sys.modules, _resident_modules(dcp, runtime=runtime)):
            _run_l3_resident(
                compiled=dcp(), specs=[TensorSpec("w", list(packed.shape), packed.dtype, resident="stacked")],
                tensors={"w": packed}, scalar_specs_eff={}, **_RESIDENT_KWARGS,
            )

        (argument,), _ = rt.payloads("dispatch")[0]
        assert argument.full_shape == (2, 64, 24)
        for rank in range(2):
            logical = argument[rank]
            blocked = argument[rank:rank + 1, 0:3, 0:4, 0:16, 0:8]
            assert logical.shape == (64, 24)
            assert blocked.shape == (1, 3, 4, 16, 8)
            assert logical.data_ptr() == blocked.data_ptr() == packed[rank].data_ptr()
        with pytest.raises(TypeError):
            argument[0:2, :, :, :, :]
        with pytest.raises(TypeError):
            argument[0:1, 0:1, :, :, :]
        assert rt.kinds() == ["alloc_stacked", "dispatch", "free_stacked"]
        assert rt.payloads("free_stacked")[0] is storage

    def test_run_l3_resident_pure_out_stacked_skips_zero_upload(self, monkeypatch):
        """A write-only stacked resident uses empty per-rank allocations."""
        built = []

        class _FakeStackedDeviceTensor:
            def __init__(self, shards, full_shape, worker_ids):
                built.append((len(shards), tuple(full_shape), tuple(worker_ids)))

        rt = _ResidentRT()
        _stub_l3_helpers(monkeypatch, pure_out={"y"})
        dcp = _resident_dcp(rt)
        runtime = types.ModuleType("pypto.runtime")
        runtime.StackedDeviceTensor = _FakeStackedDeviceTensor

        with patch.dict(sys.modules, _resident_modules(dcp, runtime=runtime)):
            _run_l3_resident(
                compiled=dcp(),
                specs=[TensorSpec("y", [2, 4], torch.float32, resident="stacked")],
                tensors={"y": torch.zeros(2, 4)}, scalar_specs_eff={},
                **_RESIDENT_KWARGS,
            )

        assert rt.payloads("alloc_stacked") == []  # no host placeholder upload
        assert rt.kinds() == ["alloc", "alloc", "dispatch", "free_stacked"]
        assert rt.payloads("alloc") == [
            ((4,), torch.float32, None, 0),
            ((4,), torch.float32, None, 1),
        ]
        assert built == [(2, (2, 4), (0, 1))]

    def test_run_l3_resident_output_reads_back(self, monkeypatch):
        """A resident output is read back before validation, so _validate sees the
        device's final state rather than the stale host buffer."""
        import golden.runner as R

        validated = {}
        rt = _ResidentRT(readback=torch.full((2, 4), 7.0))
        _stub_l3_helpers(monkeypatch)
        monkeypatch.setattr(
            R, "_validate",
            lambda _ts, tensors, *_a, **_k: validated.update(kv=tensors["kv"].clone()),
        )
        dcp = _resident_dcp(rt)
        specs = _stamped(
            [TensorSpec("kv", [2, 4], torch.float32, init_value=torch.zeros,
                        resident="stacked")],
            {"kv": "inout"},
        )

        with patch.dict(sys.modules, _resident_modules(dcp)):
            _run_l3_resident(
                compiled=dcp(), specs=specs, tensors={"kv": torch.zeros(2, 4)},
                scalar_specs_eff={},
                cfg=_RESIDENT_CFG,
                golden_outputs={"kv": torch.full((2, 4), 7.0)},
                rtol=1e-5, atol=1e-5, compare_fn={},
            )

        assert len(rt.payloads("readback")) == 1
        assert torch.equal(validated["kv"], torch.full((2, 4), 7.0))

    def test_resident_on_non_l3_fails_cleanly(self, build_dir):
        """A resident spec against a non-L3 compiled program fails via RunResult."""

        with (
            patch.dict(sys.modules, _resident_modules(_resident_dcp(None))),
            patch("pypto.ir.compile", return_value=_FakeCompiled(build_dir)),
        ):
            r = run(fn=object(), specs=self._resident_specs())

        assert not r.passed
        assert "only supported for L3" in (r.error or "")

    def test_run_l3_resident_rejects_non_l3(self):
        """The helper itself raises ValueError for a non-L3 compiled object."""
        with (
            patch.dict(sys.modules, _resident_modules(_resident_dcp(None))),
            pytest.raises(ValueError, match="only supported for L3"),
        ):
            _run_l3_resident(
                compiled=object(),
                specs=[TensorSpec("w", [4], torch.float32, resident=0)],
                tensors={"w": torch.ones(4)}, scalar_specs_eff={},
                **_RESIDENT_KWARGS,
            )


class TestPreparedWorkerOptions:
    """``window_sources`` / ``persistent`` / ``return_tensors``."""

    def test_window_sources_route_nonresident_l3_through_prepared_worker(self, build_dir):
        """A Host-window run uses the prepared worker even without resident specs."""
        sources = {"engram_payload": [object()]}
        with (
            patch("pypto.ir.compile", return_value=_FakeCompiled(build_dir)),
            patch(
                "golden.runner._dispatch",
                side_effect=lambda *a, **k: pytest.fail("one-shot dispatch must not run"),
            ),
            patch("golden.runner._run_l3_resident", return_value=None) as l3res,
            patch("golden.runner._is_l3", return_value=True),
        ):
            r = run(
                fn=object(),
                specs=[TensorSpec("x", [4], torch.float32)],
                window_sources=sources,
                persistent=True,
                reset_persistent_windows=False,
            )

        assert r.passed, r.error
        l3res.assert_called_once()
        kwargs = l3res.call_args.kwargs
        assert kwargs["window_sources"] == sources
        assert kwargs["persistent"] is True
        assert kwargs["reset_persistent_windows"] is False

    def test_window_sources_rejected_for_non_l3(self, build_dir):
        with (
            patch("pypto.ir.compile", return_value=_FakeCompiled(build_dir)),
            patch("golden.runner._is_l3", return_value=False),
        ):
            r = run(
                fn=object(),
                specs=[TensorSpec("x", [4], torch.float32)],
                window_sources={"engram_payload": [object()]},
            )
        assert not r.passed
        assert "window_sources require an L3" in (r.error or "")

    def test_prepare_binds_sources_and_persistent_flags(self, monkeypatch):
        sentinel = object()
        cfg = _run_config()
        rt = _ResidentRT()
        prepared = []
        _stub_l3_helpers(monkeypatch)
        dcp = _resident_dcp(rt, prepare_log=prepared)
        with patch.dict(sys.modules, _resident_modules(dcp)):
            result = _run_l3_resident(
                compiled=dcp(), specs=[], tensors={}, scalar_specs_eff={},
                cfg=cfg, golden_outputs=None, rtol=1e-5, atol=1e-5, compare_fn={},
                window_sources={"engram_payload": [sentinel]},
                persistent=True, reset_persistent_windows=False,
            )

        assert result is None
        assert prepared == [
            ((cfg,), {
                "persistent": True,
                "reset_persistent_windows": False,
                "window_sources": {"engram_payload": [sentinel]},
            }),
        ]
        assert rt.kinds() == ["dispatch"]

    def test_sources_without_persistent_leave_validation_one_shot(self, monkeypatch):
        sentinel = object()
        cfg = _run_config()
        rt = _ResidentRT()
        prepared = []
        _stub_l3_helpers(monkeypatch)
        dcp = _resident_dcp(rt, prepare_log=prepared)
        with patch.dict(sys.modules, _resident_modules(dcp)):
            result = _run_l3_resident(
                compiled=dcp(), specs=[], tensors={}, scalar_specs_eff={},
                cfg=cfg, golden_outputs=None, rtol=1e-5, atol=1e-5, compare_fn={},
                window_sources={"engram_payload": [sentinel]},
            )

        assert result is None
        assert prepared == [((cfg,), {"window_sources": {"engram_payload": [sentinel]}})]
        assert rt.kinds() == ["dispatch"]

    def test_return_tensors_exposes_host_buffers(self, build_dir):
        specs = [TensorSpec("x", [2], torch.float32, init_value=1.0)]
        with (
            patch("pypto.ir.compile", return_value=_FakeCompiled(build_dir)),
            patch("golden.runner._dispatch"),
        ):
            r = run(fn=object(), specs=specs, return_tensors=True)

        assert r.passed, r.error
        assert r.tensors is not None
        assert set(r.tensors) == {"x"}
        assert torch.equal(r.tensors["x"], torch.full((2,), 1.0))

    def test_return_tensors_absent_by_default(self, build_dir):
        specs = [TensorSpec("x", [2], torch.float32, init_value=1.0)]
        with (
            patch("pypto.ir.compile", return_value=_FakeCompiled(build_dir)),
            patch("golden.runner._dispatch"),
        ):
            r = run(fn=object(), specs=specs)

        assert r.passed, r.error
        assert r.tensors is None


class _FakeInv:
    """Stand-in for a runtime ``TraceInvocation`` — only what the reporters read."""

    def __init__(self, pid: int, inv: int, effective_us: float):
        self.pid = pid
        self.inv = inv
        self.effective_us = effective_us
        self.spans = ()


class _FakeStats:
    """Stand-in for ``BenchmarkStats`` — only what the reporters read.

    Keeps the unit tests off the installed runtime (the CPU-only job runs with
    conftest's stub ``pypto``).
    """

    rounds, warmup, fallback_flattened, all_zero_device = 2, 1, False, False
    # Tuples, not lists: class-level state shared across tests must not be mutable.
    host_wall_us = (300.0, 310.0)
    invocations = (_FakeInv(11, 1, 100.44), _FakeInv(10, 0, 50.0),
                   _FakeInv(10, 1, 51.0), _FakeInv(11, 0, 99.0))
    rounds_dispatches = ({10: [], 11: []}, {10: [], 11: []})

    def per_rank(self, _metric="device"):
        return {10: [50.0, 51.0], 11: [99.0, 100.4]}

    def per_round(self, metric="device"):
        return [400.0, 410.0] if metric == "union" else [99.0, 100.4]

    def per_dispatch(self, _metric="device"):
        # One dispatch per rank per round, so it agrees with per_rank above and
        # the per-dispatch report has nothing to un-fuse.
        return {(10, 0): [50.0, 51.0], (11, 0): [99.0, 100.4]}

    def dispatch_tasks(self):
        return {(10, 0): "decode_orch", (11, 0): "decode_orch"}


class _FakeMultiDispatchStats(_FakeStats):
    """``_FakeStats`` where rank 10 dispatches twice per round.

    This is the shape ``per_rank`` fuses: rank 10's 20+30 and 21+30 are what its
    per-rank line reports as 50.0 / 51.0.
    """

    def per_dispatch(self, _metric="device"):
        return {(10, 0): [20.0, 21.0], (10, 1): [30.0, 30.0], (11, 0): [99.0, 100.4]}

    def dispatch_tasks(self):
        return {(10, 0): "prefill_orch", (10, 1): "decode_orch", (11, 0): "decode_orch"}


class TestBenchLoopSizes:
    """``PYPTO_BENCH_ROUNDS`` / ``PYPTO_BENCH_WARMUP`` override the defaults.

    conftest's autouse ``_isolate_bench_env`` clears the knobs before each test.
    """

    def test_defaults_when_unset(self):
        """Local defaults apply when the caller sets neither knob."""
        assert _bench_loop_sizes() == (100, 5)

    def test_env_overrides_both(self, monkeypatch):
        monkeypatch.setenv("PYPTO_BENCH_ROUNDS", "10")
        monkeypatch.setenv("PYPTO_BENCH_WARMUP", "0")
        assert _bench_loop_sizes() == (10, 0)

    def test_invalid_value_warns_and_falls_back(self, monkeypatch, capsys):
        """A mistyped knob must not fail an otherwise good run."""
        monkeypatch.setenv("PYPTO_BENCH_ROUNDS", "abc")
        assert _bench_loop_sizes() == (100, 5)
        assert "ignoring PYPTO_BENCH_ROUNDS" in capsys.readouterr().out

    def test_resident_clamps_warmup_to_one(self, monkeypatch):
        """The resident path burns warmup[0] on validation, so warmup=0 would
        emit rounds+1 dispatches against a declared rounds+0 and lose per-round
        segmentation."""
        monkeypatch.setenv("PYPTO_BENCH_ROUNDS", "7")
        monkeypatch.setenv("PYPTO_BENCH_WARMUP", "0")
        assert _resident_loop_sizes() == (7, 1)


class TestBenchReports:
    """The ``[RUN]`` benchmark report lines."""

    def test_host_graph_reports_aicore_wall_across_dispatches(self, capsys):
        stats = _FakeStats()

        def invocation(pid, inv, duration):
            result = _FakeInv(pid, inv, 0.0)
            result.spans = (types.SimpleNamespace(name="chip.run.runner_run.aicore_wall", dur_us=duration),)
            return result

        # Rank 11 is slower in round one, rank 10 in round two after summing its two dispatches.
        stats.rounds_dispatches = (
            {10: [invocation(10, 0, 15.0), invocation(10, 1, 25.0)], 11: [invocation(11, 0, 80.0)]},
            {10: [invocation(10, 2, 49.0), invocation(10, 3, 47.0)], 11: [invocation(11, 1, 90.0)]},
        )
        stats.invocations = tuple(inv for row in stats.rounds_dispatches for invs in row.values() for inv in invs)
        _report_bench(stats, types.SimpleNamespace(), l3=True, resident=True)
        out = capsys.readouterr().out
        assert "aicore_wall_us (2 rounds) min=80.00 median=88.00 mean=88.00 max=96.00" in out
        assert "rank 10: aicore_wall_us min=40.00 median=68.00" in out
        assert "rank_duration_spread_us (2 rounds) median=23.00 p95=40.00 max=40.00" in out
        assert "rank 10 raw n=4 aicore_wall_us=[15.0, 25.0, 49.0, 47.0]" in out
        assert "eff_us" not in out

    @pytest.mark.parametrize("values", [[51.0], [0.0, 20.0], [float("nan"), 20.0]])
    def test_rank_spread_requires_complete_rounds(self, values, capsys):
        from golden.runner import _report_rank_spread

        _report_rank_spread({10: [51.0, 38.0], 11: values}, 2)
        assert capsys.readouterr().out == ""

    def test_raw_samples_omitted_without_invocations(self, capsys):
        _report_raw_samples(types.SimpleNamespace(invocations=()))
        assert capsys.readouterr().out == ""

    def test_raw_samples_lists_every_dispatch_per_rank(self, capsys):
        _report_raw_samples(_FakeStats())
        lines = capsys.readouterr().out.splitlines()
        assert "raw samples: ranks=2 rounds=2 warmup=1" in lines[0]
        # One line per rank, ranks sorted, samples in inv order (not emission order).
        assert "rank 10 raw n=2 eff_us=[50.0, 51.0]" in lines[1]
        assert "rank 11 raw n=2 eff_us=[99.0, 100.4]" in lines[2]

    def test_per_rank_omits_slots_when_one_dispatch_per_rank(self, capsys):
        """Nothing is fused, so slot lines would only restate the rank lines."""
        _report_l3_per_rank(_FakeStats())
        out = capsys.readouterr().out
        lines = out.splitlines()
        assert "rank 10: eff_us min=50.0 median=50.5 mean=50.5 max=51.0" in lines[0]
        assert "rank 11: eff_us min=99.0 median=99.7 mean=99.7 max=100.4" in lines[1]
        assert len(lines) == 2
        assert "slot" not in out

    def test_per_rank_nests_a_ranks_fused_dispatches(self, capsys):
        """Rank 10's summed 50.0/51.0 is broken back into its two dispatches.

        Slot lines follow their own rank line (not a separate block) and are
        indented one level deeper, so the breakdown reads as a tree.
        """
        _report_l3_per_rank(_FakeMultiDispatchStats())
        lines = capsys.readouterr().out.splitlines()
        assert lines == [
            "[RUN]     rank 10: eff_us min=50.0 median=50.5 mean=50.5 max=51.0",
            "[RUN]       slot 0 (prefill_orch): eff_us min=20.0 median=20.5 mean=20.5 max=21.0",
            "[RUN]       slot 1 (decode_orch): eff_us min=30.0 median=30.0 mean=30.0 max=30.0",
            "[RUN]     rank 11: eff_us min=99.0 median=99.7 mean=99.7 max=100.4",
            "[RUN]       slot 0 (decode_orch): eff_us min=99.0 median=99.7 mean=99.7 max=100.4",
        ]

    def test_per_rank_tolerates_older_pypto(self, capsys):
        """An installed pypto without ``per_dispatch`` still gets the rank lines."""

        class _NoPerDispatch:
            def per_rank(self, _metric="device"):
                return {10: [50.0]}

        _report_l3_per_rank(_NoPerDispatch())
        out = capsys.readouterr().out
        assert "rank 10: eff_us min=50.0" in out
        assert "slot" not in out

    def test_task_slots_off_without_tagged_spans(self, capsys):
        _report_task_slots(_FakeStats())
        assert capsys.readouterr().out == ""

    def test_task_slots_merge_repeats_and_pair_by_invocation(self, capsys):
        """Slot 0 repeats in inv 0; inv 1 lacks slot 1 and inv 2 lacks slot 0.

        Inv 0's slot 0 window is 500..2000 ns. Both slots hold two samples, so a
        positional pairing would diff inv 2 against inv 1; only inv 0 carries
        both, giving ``dfin_us`` = 5.0 - 2.0.
        """

        def span(slot, ts, dur, is_device=True):
            name = f"chip.run.runner_run.device_wall.task_slot_{slot}"
            return types.SimpleNamespace(name=name, ts=ts, dur=dur, is_device=is_device)

        invs = [_FakeInv(10, i, 0.0) for i in range(3)]
        invs[0].spans = (span(0, 1000, 1000), span(0, 500, 1000), span(1, 4000, 1000),
                         span(1, 0, 90000, is_device=False))
        invs[1].spans = (span(0, 1500, 500),)
        invs[2].spans = (span(1, 11000, 1000),)
        stats = types.SimpleNamespace(invocations=list(reversed(invs)))
        _report_task_slots(stats)
        assert capsys.readouterr().out.splitlines() == [
            "[RUN]   task slots: ranks=1",
            "[RUN]     rank 10 task_slot 0: n=2 fin_us=2.0 dur_us=1.0",
            "[RUN]       raw fin_us=[2.0, 2.0]",
            "[RUN]     rank 10 task_slot 1: n=2 fin_us=8.5 dur_us=1.0 dfin_us=3.0",
            "[RUN]       raw fin_us=[5.0, 12.0]",
        ]

    def test_effective_headline_is_distinct_from_rank_and_slot_summaries(self, capsys):
        import re

        # The multi-dispatch fake exercises every reporter, including the nested
        # per-dispatch slot lines, against the single-match contract.
        stats = _FakeMultiDispatchStats()
        _report_bench(
            stats,
            _FakeCompiled(Path("/x/moe_ep2_20260722_101010")),
            l3=True,
            resident=True,
        )
        out = capsys.readouterr().out
        headline = r"effective_us \(\d+ rounds\) min=[0-9.]+ median=([0-9.]+)"
        assert "raw samples: ranks=2 rounds=2 warmup=1" in out
        assert re.findall(headline, out) == ["99.7"]
        assert "rank_duration_spread_us (2 rounds) median=49.20 p95=49.40 max=49.40" in out
        # Even with every breakdown line respelled, the pattern still picks one.
        assert re.findall(headline, out.replace("eff_us", "effective_us")) == ["99.7"]
        assert "device_wall" not in out
        assert "rank 10: eff_us min=50.0 median=50.5 mean=50.5 max=51.0" in out
        assert "slot 1 (decode_orch): eff_us" in out


@pytest.mark.parametrize("platform", ["a2a3", "a2a3sim", "a5", "a5sim"])
def test_explicit_target_config_matches_legacy_platform(platform):
    from pypto.backend import BackendType
    from pypto.runtime import ExecutionMode

    explicit = normalize_config({
        "backend_type": BackendType.Ascend950 if platform.startswith("a5") else BackendType.Ascend910,
        "execution_mode": ExecutionMode.SIM if platform.endswith("sim") else ExecutionMode.ONBOARD,
    })
    legacy = normalize_config({"platform": platform})
    assert explicit.platform == legacy.platform
    assert explicit.compile_kwargs() == legacy.compile_kwargs()


def test_jit_entry_compiles_external_distributed_params_from_signature(monkeypatch):
    from golden.runner import _jit_entry

    class _FakeDistributedTensor:
        pass

    fake_lang = types.ModuleType("pypto.language")
    fake_lang.RUNTIME = object()
    fake_dist = types.ModuleType("pypto.language.distributed")
    fake_typing = types.ModuleType("pypto.language.distributed.typing")
    fake_typing.DistributedTensor = _FakeDistributedTensor
    fake_dist.typing = fake_typing
    fake_lang.distributed = fake_dist
    monkeypatch.setitem(sys.modules, "pypto.language", fake_lang)
    monkeypatch.setitem(sys.modules, "pypto.language.distributed", fake_dist)
    monkeypatch.setitem(sys.modules, "pypto.language.distributed.typing", fake_typing)

    def _fn(x, win: _FakeDistributedTensor(), step):  # noqa: B008
        del x, win, step

    calls = []

    class _FakeJit:
        _func = staticmethod(_fn)

        def compile(self, *args, **kwargs):
            calls.append((args, kwargs))
            return "compiled"

    specs = [
        TensorSpec("x", [2, 4], torch.bfloat16),
        ScalarSpec("step", torch.int32, 7),
    ]
    compile_step, prologue, _ = _jit_entry(_FakeJit(), specs)
    compile_scalars = prologue([specs[1]], None)
    assert compile_step("cfg", compile_scalars) == "compiled"
    assert calls == [((), {"config": "cfg", "step": 7})]


class TestParallelResidentStagingAndUpload:
    """Parallel load, pack, shared-memory staging, and resident upload invariants."""

    def test_parallel_share_in_place_interleaves_chunks_waves_and_preserves_identity(self, monkeypatch):
        import golden.runner as R

        monkeypatch.setattr(R, "_PARALLEL_SHARE_THRESHOLD_BYTES", 64)
        monkeypatch.setattr(R, "_SHARE_CHUNK_BYTES", 64)
        monkeypatch.setattr(R, "_SHARE_WAVE_BYTES", 256)

        a = torch.arange(128, dtype=torch.float32)
        a_expect = a.clone()
        b = torch.arange(96, dtype=torch.bfloat16).reshape(12, 8).t()
        c = torch.tensor(42, dtype=torch.int32)
        d = torch.empty((0, 4), dtype=torch.float32)
        tensors = {"a": a, "b": b, "c": c, "d": d}
        _share_in_place(tensors)

        for name in ("a", "b", "c", "d"):
            assert tensors[name].is_shared() and tensors[name].is_contiguous(), name
        assert tensors["a"] is a and tensors["c"] is c and tensors["d"] is d
        assert torch.equal(tensors["a"], a_expect)
        assert torch.equal(tensors["b"], b.contiguous())
        assert torch.equal(tensors["c"], torch.tensor(42, dtype=torch.int32))
        assert tensors["d"].shape == (0, 4)

    @pytest.mark.parametrize("threshold_bytes", [1 << 20, 64])
    def test_resident_inout_init_value_tensor_carries_state_across_runs(self, monkeypatch, threshold_bytes):
        import golden.runner as R

        monkeypatch.setattr(R, "_PARALLEL_SHARE_THRESHOLD_BYTES", threshold_bytes)
        monkeypatch.setattr(R, "_SHARE_CHUNK_BYTES", 64)
        _stub_l3_helpers(monkeypatch)

        kv = torch.zeros((2, 4), dtype=torch.float32)
        owner = torch.zeros((3, 4), dtype=torch.float32)
        detached_owner = torch.zeros_like(kv)
        owner_nc = torch.zeros((2, 5), dtype=torch.float32)
        cases = (
            (kv, True, lambda v: torch.equal(kv, torch.full((2, 4), v))),
            (detached_owner.detach, False, lambda v: bool((detached_owner == v).all())),
            (
                lambda: owner[1:],
                False,
                lambda v: (
                    torch.equal(owner[0], torch.zeros((4,)))
                    and float(owner[1, 0].item()) == v
                    and torch.equal(owner[1:], torch.full((2, 4), v))
                ),
            ),
            (
                lambda: owner_nc[:, 1:],
                False,
                lambda v: torch.equal(owner_nc[:, 0], torch.zeros((2,)))
                and torch.equal(owner_nc[:, 1:], torch.full((2, 4), v)),
            ),
        )
        for init_val, expect_in_place, check_after in cases:
            specs = _stamped(
                [
                    TensorSpec("kv", [2, 4], torch.float32, init_value=init_val, resident="stacked"),
                    TensorSpec("w", [64], torch.float32, init_value=torch.ones, resident=0),
                ],
                {"kv": "inout", "w": "in"},
            )
            uploaded: list[float] = []

            class _SnapshotRT(_ResidentRT):
                def alloc_stacked_tensor(self, host, worker_ids=None):
                    uploaded.append(float(host.reshape(-1)[0].item()))
                    return super().alloc_stacked_tensor(host, worker_ids=worker_ids)

            for step_val in (7.0, 9.0):
                tensors, _ = _prepare_inputs(specs, specs, [], None, Path("unused"), save_data=False)
                dcp = _resident_dcp(_SnapshotRT(readback=torch.full((2, 4), step_val)))
                with patch.dict(sys.modules, _resident_modules(dcp)):
                    _run_l3_resident(
                        compiled=dcp(), specs=specs, tensors=tensors, scalar_specs_eff={},
                        readback_outputs=True, **_RESIDENT_KWARGS,
                    )
                if expect_in_place:
                    assert tensors["kv"] is kv
                assert torch.equal(tensors["kv"], torch.full((2, 4), step_val)) and check_after(step_val)
            assert uploaded == [0.0, 7.0]

    @pytest.mark.skipif(not hasattr(os, "memfd_create"), reason="requires Linux memfd")
    def test_staged_replay_uses_one_sealed_input_across_processes(self, tmp_path, monkeypatch):
        from golden import stage_golden_data, runner as R

        monkeypatch.setattr(R, "_MMAP_LOAD_MIN_BYTES", 64)
        monkeypatch.setattr(R, "_SHARE_CHUNK_BYTES", mmap.PAGESIZE)
        ro_cls = type("ReadOnlyHostTensor", (), {"__init__": lambda self, t: setattr(self, "tensor", t)})
        monkeypatch.setattr(R, "_readonly_host_tensor_cls", lambda: ro_cls)
        w = torch.arange(4097, dtype=torch.float32)
        _save_tensors(tmp_path / "in", {"w": w})
        original = tmp_path / "in/w.pt"
        spec = TensorSpec("w", [w.numel()], w.dtype, resident=0)
        spec.direction = "in"

        with stage_golden_data(tmp_path) as staged:
            assert not (staged / "out").exists()
            path = staged / "in/w.pt"
            assert path.read_bytes() == original.read_bytes()
            torch.save(torch.zeros_like(w), original)
            subprocess.run([
                sys.executable, "-c",
                "import hashlib, pathlib, sys; "
                "assert hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest() == sys.argv[2]",
                str(path), hashlib.sha256(path.read_bytes()).hexdigest(),
            ], check=True)
            with path.open("r+b") as f:
                with pytest.raises(PermissionError):
                    os.pwrite(f.fileno(), b"x", 0)
                with pytest.raises(PermissionError):
                    os.ftruncate(f.fileno(), 1)
            replay = R._ReplayInputs()
            with patch.object(R, "_read_snapshot_chunk", side_effect=AssertionError("second copy")):
                tensors, _ = _prepare_inputs(
                    [spec], [spec], [], staged, tmp_path, False, False, replay=replay, return_tensors=True,
                )
            upload = replay.readonly["w"]
            logical = tensors["w"]
            maps = Path("/proc/self/maps").read_text().splitlines()

            def mapping(tensor):
                for line in maps:
                    span, perm, _, dev, ino, *_ = line.split()
                    start, end = (int(x, 16) for x in span.split("-"))
                    if start <= tensor.data_ptr() < end:
                        return perm, dev, ino
                raise AssertionError("missing tensor mapping")

            assert mapping(upload)[0] == "r--s"
            assert mapping(logical)[0] == "rw-p"
            assert mapping(upload)[1:] == mapping(logical)[1:]
            assert torch.equal(logical, w) and torch.equal(upload, w)

        assert not staged.exists()
        logical.add_(1)
        assert torch.equal(logical, w + 1)
        assert torch.equal(upload, w)

    @pytest.mark.skipif(not hasattr(os, "memfd_create"), reason="requires Linux memfd")
    def test_staged_inout_replay_is_independent_per_call(self, tmp_path, monkeypatch):
        from golden import stage_golden_data

        monkeypatch.setattr("golden.runner._MMAP_LOAD_MIN_BYTES", 64)
        spec = TensorSpec("state", [128], torch.float32)
        spec.direction = "inout"
        _save_tensors(tmp_path / "in", {"state": torch.zeros(128)})
        _save_tensors(tmp_path / "out", {"state": torch.ones(128)})

        class AddOne:
            output_dir = tmp_path

            def __call__(self, state, config=None):
                state.add_(1)

        with stage_golden_data(tmp_path) as staged, patch("pypto.ir.compile", return_value=AddOne()):
            for mode in (mmap.MAP_PRIVATE, mmap.MAP_SHARED):
                with torch.serialization.set_default_mmap_options(mode):
                    result = run(fn=object(), specs=[spec], golden_data=str(staged), return_tensors=True)
                assert result.passed, result.error
                assert torch.equal(result.tensors["state"], torch.ones(128))
            assert torch.equal(torch.load(staged / "in/state.pt", weights_only=True), torch.zeros(128))

    @pytest.mark.skipif(not hasattr(os, "memfd_create"), reason="requires Linux memfd")
    def test_staging_error_does_not_publish_or_leak_files(self, tmp_path, monkeypatch):
        from golden import stage_golden_data

        _save_tensors(tmp_path / "in", {"w": torch.ones(256), "x": torch.zeros(256)})
        monkeypatch.setattr(os, "preadv", lambda *_: 0)
        created = []
        create = os.memfd_create

        def track(*args, **kwargs):
            fd = create(*args, **kwargs)
            created.append(fd)
            return fd

        monkeypatch.setattr(os, "memfd_create", track)
        with pytest.raises(OSError, match="Unexpected EOF"):
            with stage_golden_data(tmp_path):
                pytest.fail("published an incomplete snapshot")
        assert len(created) == 2
        for fd in created:
            with pytest.raises(OSError):
                os.fstat(fd)

    def test_one_large_input_reads_disjoint_chunks_from_one_file(self, tmp_path, monkeypatch):
        import threading
        import golden.runner as R

        monkeypatch.setattr(R, "_MMAP_LOAD_MIN_BYTES", 64)
        monkeypatch.setattr(R, "_SHARE_CHUNK_BYTES", 256)
        monkeypatch.setattr(R.os, "cpu_count", lambda: 2)
        w = torch.arange(301, dtype=torch.int32)
        _save_tensors(tmp_path / "in", {"w": w})
        spec = TensorSpec("w", [w.numel()], w.dtype)
        spec.direction = "in"
        first_pair = threading.Barrier(2, timeout=5)
        starts = []
        lock = threading.Lock()
        read = R.os.preadv

        def short_read(fd, buffers, offset):
            with lock:
                index = len(starts)
                starts.append((offset, len(buffers[0])))
                if index == 0:
                    _save_tensors(tmp_path / "in", {"w": torch.zeros_like(w)})
            if index < 2:
                first_pair.wait()
            return read(fd, [buffers[0][:113]], offset)

        monkeypatch.setattr(R.os, "preadv", short_read)
        tensors, _ = _prepare_inputs([spec], [spec], [], tmp_path, tmp_path, False, False, return_tensors=True)
        assert torch.equal(tensors["w"], w)
        assert torch.equal(torch.load(tmp_path / "in/w.pt", weights_only=True), torch.zeros_like(w))
        assert max(n for _, n in starts) == 256
        assert sum(min(n, 113) for _, n in starts) == w.nbytes

    def test_incomplete_chunk_cannot_reach_dispatch(self, tmp_path, monkeypatch):
        import golden.runner as R

        monkeypatch.setattr(R, "_MMAP_LOAD_MIN_BYTES", 64)
        monkeypatch.setattr(R.os, "preadv", lambda *_: 0)
        w = torch.arange(128, dtype=torch.float32)
        _save_tensors(tmp_path / "in", {"w": w})
        spec = TensorSpec("w", [128], w.dtype)
        spec.direction = "in"
        with pytest.raises(OSError, match="w.pt"):
            _prepare_inputs([spec], [spec], [], tmp_path, tmp_path, False, False, return_tensors=True)

    @pytest.mark.parametrize("option", [mmap.MAP_PRIVATE, mmap.MAP_SHARED])
    def test_inout_replay_never_writes_snapshot(self, tmp_path, monkeypatch, option):
        monkeypatch.setattr("golden.runner._MMAP_LOAD_MIN_BYTES", 64)
        spec = TensorSpec("state", [128], torch.float32)
        spec.direction = "inout"
        _save_tensors(tmp_path / "in", {"state": torch.zeros(128)})
        _save_tensors(tmp_path / "out", {"state": torch.ones(128)})

        class AddOne:
            output_dir = tmp_path

            def __call__(self, state, config=None):
                state.add_(1)

        with patch("pypto.ir.compile", return_value=AddOne()), torch.serialization.set_default_mmap_options(option):
            results = [run(fn=object(), specs=[spec], golden_data=str(tmp_path)) for _ in range(2)]
        assert all(r.passed for r in results)
        assert torch.equal(torch.load(tmp_path / "in/state.pt", weights_only=True), torch.zeros(128))

    @pytest.mark.parametrize("kind", ["deflated", "swapped", "missing"])
    def test_unsupported_storage_uses_ordinary_load(self, tmp_path, monkeypatch, kind):
        import golden.runner as R

        monkeypatch.setattr(R, "_MMAP_LOAD_MIN_BYTES", 64)
        monkeypatch.setattr(R, "_readonly_host_tensor_cls", lambda: object)
        w = torch.arange(128, dtype=torch.float32)
        torch.save(w, tmp_path / "plain.pt")
        path = tmp_path / "in/w.pt"
        path.parent.mkdir()
        with zipfile.ZipFile(tmp_path / "plain.pt") as src, zipfile.ZipFile(path, "w") as dst:
            for name in src.namelist():
                data, method = src.read(name), zipfile.ZIP_STORED
                if name.endswith("/byteorder"):
                    if kind == "missing":
                        continue
                    if kind == "swapped":
                        data = b"big" if sys.byteorder == "little" else b"little"
                if "/data/" in name:
                    if kind == "deflated":
                        method = zipfile.ZIP_DEFLATED
                    if kind == "swapped":
                        data = w.numpy().byteswap().tobytes()
                dst.writestr(name, data, compress_type=method)
        snapshot = path.read_bytes()
        expected = torch.load(path, weights_only=True)
        spec = TensorSpec("w", [128], w.dtype, resident=0)
        spec.direction = "in"
        for option in (mmap.MAP_PRIVATE, mmap.MAP_SHARED):
            with torch.serialization.set_default_mmap_options(option):
                replay = R._ReplayInputs()
                tensors, _ = _prepare_inputs([spec], [spec], [], tmp_path, tmp_path, False, False, replay=replay)
            assert not replay.readonly and not replay.mapped
            assert torch.equal(tensors["w"], expected)
            assert path.read_bytes() == snapshot

    def test_replay_returns_contiguous_input_with_nonunit_last_stride(self, tmp_path, monkeypatch):
        monkeypatch.setattr("golden.runner._MMAP_LOAD_MIN_BYTES", 64)
        w = torch.arange(128, dtype=torch.float32).view(1, -1).t()
        assert w.is_contiguous() and w.stride(-1) != 1
        _save_tensors(tmp_path / "in", {"w": w})
        spec = TensorSpec("w", list(w.shape), w.dtype)
        spec.direction = "in"
        with patch("pypto.ir.compile", return_value=MagicMock(output_dir=tmp_path)):
            result = run(fn=object(), specs=[spec], golden_data=str(tmp_path), return_tensors=True)
        assert result.passed, result.error
        assert torch.equal(result.tensors["w"], w)

    @pytest.mark.parametrize("extra", [False, True])
    def test_returned_inputs_are_independent_of_snapshot_size(self, tmp_path, monkeypatch, extra):
        monkeypatch.setattr("golden.runner._MMAP_LOAD_MIN_BYTES", 64)
        data = {"w": torch.ones(128)}
        if extra:
            # A broadcast view has a large logical size but needs only one byte on disk.
            data["extra"] = torch.zeros(1, dtype=torch.uint8).expand(256 << 20)
        _save_tensors(tmp_path / "in", data)
        specs = [TensorSpec(k, list(t.shape), t.dtype) for k, t in data.items()]
        _stamped(specs, {k: "in" for k in data})
        with patch("pypto.ir.compile", return_value=MagicMock(output_dir=tmp_path)):
            result = run(fn=object(), specs=specs, golden_data=str(tmp_path), return_tensors=True)
        assert result.passed, result.error
        torch.save(torch.zeros(128), tmp_path / "in/w.pt")
        assert torch.equal(result.tensors["w"], data["w"])

    @pytest.mark.parametrize("return_tensors", [False, True])
    def test_upload_uses_original_file_across_atomic_replacement(self, tmp_path, monkeypatch, return_tensors):
        import golden.runner as R

        monkeypatch.setattr(R, "_MMAP_LOAD_MIN_BYTES", 64)
        ro_cls = type("ReadOnlyHostTensor", (), {"__init__": lambda self, t: setattr(self, "tensor", t)})
        monkeypatch.setattr(R, "_readonly_host_tensor_cls", lambda: ro_cls)
        w = torch.ones(128)
        _save_tensors(tmp_path / "in", {"w": w})
        rt = _ResidentRT()
        inherited = []

        class Program:
            output_dir = tmp_path

            def prepare(self, config=None, *, inherited_host_tensors=(), **kwargs):
                inherited.extend(inherited_host_tensors)
                return rt

            def _get_metadata(self):
                return [_l3_info("w", shape=[128], dtype=w.dtype)], None, None

        def replace_after_load(*args, **kwargs):
            loaded = _prepare_inputs(*args, **kwargs)
            _save_tensors(tmp_path / "in", {"w": torch.full_like(w, 2)})
            return loaded

        spec = TensorSpec("w", [128], w.dtype, resident=0)
        with (
            _l3_abi_environment(),
            patch.dict(sys.modules, _resident_modules(Program)),
            patch.object(R, "_reload_from_dir", return_value=Program()),
            patch.object(R, "_prepare_inputs", side_effect=replace_after_load),
        ):
            result = run(fn=object(), specs=[spec], runtime_dir=str(tmp_path),
                         golden_data=str(tmp_path), return_tensors=return_tensors)
        assert result.passed, result.error
        uploaded = rt.payloads("alloc")[0][2]
        assert torch.equal(uploaded, w)
        assert len(inherited) == 1 and isinstance(inherited[0], ro_cls) and inherited[0].tensor is uploaded
        if return_tensors:
            assert torch.equal(result.tensors["w"], w)
            result.tensors["w"].zero_()
            assert torch.equal(uploaded, w)

    def test_packed_views_release_private_storage_between_waves(self, monkeypatch):
        from torch.multiprocessing.reductions import StorageWeakRef

        import golden.runner as R

        monkeypatch.setattr(R, "_SHARE_WAVE_BYTES", 256)
        monkeypatch.setattr(R, "_PARALLEL_SHARE_THRESHOLD_BYTES", 64)
        _stub_l3_helpers(monkeypatch)
        owners = []

        def pack(_):
            owner = torch.ones(64)
            owners.append(StorageWeakRef(owner.untyped_storage()))
            return owner.view(8, 8)

        specs = [TensorSpec(f"w{i}", [64], torch.float32, resident=0, upload_shape=[8, 8],
                            pack_for_upload=pack) for i in range(4)]
        _stamped(specs, {s.name: "in" for s in specs})
        infos = [_l3_info(s.name, shape=[8, 8], dtype=s.dtype) for s in specs]

        live_at_allocation = []
        allocate = torch.UntypedStorage._new_shared

        def record_allocation(nbytes):
            live_at_allocation.append(sum(not ref.expired() for ref in owners))
            return allocate(nbytes)

        monkeypatch.setattr(torch.UntypedStorage, "_new_shared", record_allocation)
        rt = _ResidentRT()
        dcp = _resident_dcp(rt)
        dcp._get_metadata = lambda self: (infos, [], 0)
        with patch.dict(sys.modules, _resident_modules(dcp)):
            _run_l3_resident(compiled=dcp(), specs=specs, tensors={s.name: torch.zeros(64) for s in specs},
                             scalar_specs_eff={}, **_RESIDENT_KWARGS)
        assert live_at_allocation == [4, 3, 2, 1]
        assert all(ref.expired() for ref in owners)
        assert all(init.is_shared() and torch.all(init == 1) for _, _, init, _ in rt.payloads("alloc"))

    def test_readonly_shared_pt_stays_private_to_uploader(self, tmp_path, monkeypatch):
        import golden.runner as R

        for attr in ("_MMAP_LOAD_MIN_BYTES", "_PARALLEL_SHARE_THRESHOLD_BYTES", "_SHARE_CHUNK_BYTES"):
            monkeypatch.setattr(R, attr, 64)
        ro_cls = type("_FakeRO", (), {"__init__": lambda s, t: setattr(s, "tensor", t)})
        dist_mod = types.ModuleType("pypto.runtime.distributed_runner")
        dist_mod.ReadOnlyHostTensor = ro_cls
        monkeypatch.setitem(sys.modules, "pypto.runtime.distributed_runner", dist_mod)

        in_dir = tmp_path / "data" / "in"
        w_ref = torch.ones((2, 32), dtype=torch.float32)
        io_ref = torch.arange(32, dtype=torch.float32).reshape(2, 16)
        _save_tensors(in_dir, {"w": w_ref, "state": io_ref})

        specs = _stamped(
            [TensorSpec("w", [2, 32], torch.float32, resident="stacked"),
             TensorSpec("state", [2, 16], torch.float32, resident="stacked")],
            {"w": "in", "state": "inout"},
        )
        replay = R._ReplayInputs()
        tensors, _ = R._prepare_inputs(
            specs, specs, [], tmp_path / "data", tmp_path / "work", False, require_outputs=False, replay=replay,
        )
        assert replay.mapped == {"w", "state"} and set(replay.readonly) == {"w"}
        _save_tensors(in_dir, {"w": torch.full_like(w_ref, 3.0)})
        assert torch.equal(tensors["w"], w_ref) and torch.equal(replay.readonly["w"], w_ref)

        prepared: list[tuple] = []
        _stub_l3_helpers(monkeypatch)

        class _InheritedDCP:
            def prepare(self, config=None, *, inherited_host_tensors=None, **kwargs):
                prepared.append((inherited_host_tensors,))
                return _ResidentRT()

        with patch.dict(sys.modules, _resident_modules(_InheritedDCP)):
            _run_l3_resident(
                compiled=_InheritedDCP(), specs=specs, tensors=tensors, scalar_specs_eff={},
                replay=replay, **_RESIDENT_KWARGS,
            )
        (inherited,), = prepared
        ro_entries = [e for e in inherited if isinstance(e, ro_cls)]
        rw_entries = [e for e in inherited if isinstance(e, torch.Tensor)]
        assert len(ro_entries) == 1 and ro_entries[0].tensor is not tensors["w"] and torch.equal(ro_entries[0].tensor, w_ref)
        assert len(rw_entries) == 1 and rw_entries[0].is_shared() and torch.equal(rw_entries[0], io_ref)

        tensors["w"][0, 0] = -5.0
        assert float(ro_entries[0].tensor[0, 0]) == 1.0

    def test_private_from_file_mapping_uses_staged_readback_not_inherited_shm(self, tmp_path, monkeypatch):
        import os

        _stub_l3_helpers(monkeypatch)
        for name in ("priv.bin", "shar.bin"):
            (tmp_path / name).write_bytes(b"\x00" * 4096)
        priv = torch.from_file(str(tmp_path / "priv.bin"), shared=False, size=1024, dtype=torch.float32)
        shar = torch.from_file(str(tmp_path / "shar.bin"), shared=True, size=1024, dtype=torch.float32)
        specs = _stamped([TensorSpec("buf", [1024], torch.float32, resident=0)], {"buf": "inout"})

        def _fork_run(child_fn):
            pid = os.fork()
            if pid == 0:
                try:
                    child_fn()
                finally:
                    os._exit(0)
            os.waitpid(pid, 0)

        def _run_forked_copy_from(buf_tensor: torch.Tensor) -> None:
            seen: list[tuple] = []

            class _ForkCopyRT(_ResidentRT):
                def alloc_tensor(self, shape, dtype, *, init=None, worker_id=0):
                    h = super().alloc_tensor(shape, dtype, init=init, worker_id=worker_id)
                    h.data_ptr, h.nbytes = 0x1000, 4096
                    return h

                def copy_from(self, dst_ptr, src_ptr, nbytes, *, worker_id=0):
                    named = any(isinstance(e, torch.Tensor) and e.data_ptr() == dst_ptr for e in seen[-1])
                    sevens = torch.full((1024,), 7.0)
                    if not hasattr(os, "fork"):
                        ctypes.memmove(dst_ptr, sevens.data_ptr(), nbytes)
                    elif named:
                        _fork_run(lambda: ctypes.memmove(dst_ptr, sevens.data_ptr(), nbytes))
                    else:
                        stage = torch.empty((1024,), dtype=torch.float32).share_memory_()
                        _fork_run(lambda: stage.fill_(7.0))
                        ctypes.memmove(dst_ptr, stage.data_ptr(), nbytes)

            class _ForkDCP:
                def prepare(self, config=None, *, inherited_host_tensors=(), **kwargs):
                    seen.append(tuple(inherited_host_tensors or ()))
                    return _ForkCopyRT()

            with patch.dict(sys.modules, _resident_modules(_ForkDCP)):
                _run_l3_resident(
                    compiled=_ForkDCP(), specs=specs, tensors={"buf": buf_tensor}, scalar_specs_eff={},
                    cfg=_RESIDENT_CFG, golden_outputs={"buf": torch.zeros(1024)}, rtol=1e-5, atol=1e-5, compare_fn={},
                )

        for buf in (priv, shar):
            with pytest.raises(AssertionError):
                _run_forked_copy_from(buf)
            assert float(buf[0].item()) == 7.0

    def test_parallel_staging_and_packing_preserve_inference_and_grad_modes(self, monkeypatch):
        import threading
        import golden.runner as R

        monkeypatch.setattr(R, "_PARALLEL_SHARE_THRESHOLD_BYTES", 64)
        monkeypatch.setattr(R, "_SHARE_CHUNK_BYTES", 64)
        outside = torch.arange(64, dtype=torch.float32)
        with torch.inference_mode():
            inside = torch.arange(64, dtype=torch.float32) + 1.0
            tensors = {"inside": inside, "outside": outside}
            _share_in_place(tensors)
        assert tensors["inside"] is inside and inside.is_shared() and outside.is_shared()
        assert torch.equal(inside, torch.arange(64, dtype=torch.float32) + 1.0)

        specs = [
            TensorSpec(
                f"w{i}", [4], torch.float32, resident=0, upload_shape=(2, 2),
                pack_for_upload=lambda ts, k=f"w{i}": torch.from_numpy((ts[k] * 2.0).numpy()).reshape(2, 2),
            )
            for i in range(4)
        ]
        infos = [types.SimpleNamespace(name=f"w{i}__ssa_v0", shape=(2, 2)) for i in range(4)]
        compiled = types.SimpleNamespace(_get_metadata=lambda: (infos, [], 0))
        grad_tensors = {f"w{i}": torch.arange(4, dtype=torch.float32, requires_grad=True) for i in range(4)}
        with torch.no_grad():
            packed = R._packed_resident_inputs(compiled, specs, grad_tensors)
        assert list(packed) == ["w0", "w1", "w2", "w3"]
        for i in range(4):
            assert torch.equal(packed[f"w{i}"], (grad_tensors[f"w{i}"].detach() * 2.0).reshape(2, 2))

        seen_modes: list[tuple[bool, bool]] = []
        mode_mu = threading.Lock()

        def _rec(ts, key: str) -> torch.Tensor:
            with mode_mu:
                seen_modes.append((torch.is_inference_mode_enabled(), torch.is_grad_enabled()))
            return ts[key].detach().reshape(2, 2)

        nested = [
            TensorSpec(f"w{i}", [4], torch.float32, resident=0, upload_shape=(2, 2), pack_for_upload=lambda ts, k=f"w{i}": _rec(ts, k))
            for i in range(2)
        ]
        for subset in (nested[:1], nested):
            seen_modes.clear()
            with torch.inference_mode(), torch.enable_grad():
                assert len(R._packed_resident_inputs(compiled, subset, grad_tensors)) == len(subset)
            assert seen_modes == [(True, True)] * len(subset)

    def test_parallel_resident_upload_preserves_arg_order_and_rolls_back_on_error(self, monkeypatch):
        import threading

        _stub_l3_helpers(monkeypatch)
        specs = _stamped(
            [TensorSpec("w0a", [4], torch.float32, resident=0),
             TensorSpec("w0b", [4], torch.float32, resident=0),
             TensorSpec("w1", [4], torch.float32, resident=1),
             TensorSpec("w2", [2, 4], torch.float32, resident="stacked")],
            {"w0a": "in", "w0b": "in", "w1": "in", "w2": "in"},
        )
        tensors = {"w0a": torch.ones(4), "w0b": torch.full((4,), 1.5), "w1": torch.full((4,), 2.0), "w2": torch.full((2, 4), 3.0)}
        barrier, seen_workers, seen_mu = threading.Barrier(2, timeout=2.0), set(), threading.Lock()

        class _OverlapRT(_ResidentRT):
            def alloc_tensor(self, shape, dtype, *, init=None, worker_id=0):
                with seen_mu:
                    first = worker_id not in seen_workers
                    seen_workers.add(worker_id)
                if first:
                    barrier.wait()
                return super().alloc_tensor(shape, dtype, init=init, worker_id=worker_id)

        rt_ok = _OverlapRT()
        dcp_ok = _resident_dcp(rt_ok)
        with patch.dict(sys.modules, _resident_modules(dcp_ok)):
            _run_l3_resident(compiled=dcp_ok(), specs=specs, tensors=dict(tensors), scalar_specs_eff={}, **_RESIDENT_KWARGS)
        (dispatched_args, _cfg), = rt_ok.payloads("dispatch")
        assert [getattr(arg, "worker_id", None) for arg in dispatched_args] == [0, 0, 1, None]
        assert dispatched_args[3].full_shape == (2, 4)

        allocated, freed, rec_mu = [], [], threading.Lock()

        first_allocated = threading.Barrier(2, timeout=5)

        class _FailingRT(_ResidentRT):
            def alloc_tensor(self, shape, dtype, *, init=None, worker_id=0):
                if worker_id == 0 and init[0].item() == 1.5:
                    raise RuntimeError("second upload failed")
                h = super().alloc_tensor(shape, dtype, init=init, worker_id=worker_id)
                with rec_mu:
                    allocated.append((h, worker_id))
                first_allocated.wait()
                return h

            def free_tensor(self, handle, *, worker_id=0):
                with rec_mu:
                    freed.append((handle, worker_id))

        dcp_fail = _resident_dcp(_FailingRT())
        with (
            patch.dict(sys.modules, _resident_modules(dcp_fail)),
            pytest.raises(RuntimeError, match="second upload failed"),
        ):
            _run_l3_resident(
                compiled=dcp_fail(), specs=specs, tensors=dict(tensors), scalar_specs_eff={}, **_RESIDENT_KWARGS,
            )
        assert {wid for _, wid in allocated} == {0, 1}
        assert len(freed) == len(allocated) == 2
        assert {(id(h), wid) for h, wid in freed} == {(id(h), wid) for h, wid in allocated}

    def test_prewarm_golden_data_skips_warm_files_and_warms_evicted_pages(self, tmp_path, monkeypatch):
        import os
        import golden.runner as R
        from golden import prewarm_golden_data

        monkeypatch.setattr(R, "_MMAP_LOAD_MIN_BYTES", 4096)
        monkeypatch.setattr(R, "_SHARE_CHUNK_BYTES", 65536)
        data_dir = tmp_path / "data"
        _save_tensors(data_dir / "in", {"w": torch.arange(32768, dtype=torch.float32)})
        w_path = data_dir / "in" / "w.pt"
        w_size = w_path.stat().st_size
        with w_path.open("rb+") as fh:
            os.fsync(fh.fileno())

        if R._LIBC_MINCORE is not None:
            assert prewarm_golden_data(data_dir) == 0
            if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                fd = os.open(w_path, os.O_RDONLY)
                try:
                    os.posix_fadvise(fd, 0, w_size, os.POSIX_FADV_DONTNEED)
                finally:
                    os.close(fd)
                if R._cold_file_chunks(w_path):
                    assert prewarm_golden_data(data_dir) > 0 and prewarm_golden_data(data_dir) == 0
        monkeypatch.setattr(R, "_LIBC_MINCORE", None)
        assert prewarm_golden_data(data_dir) == w_size
        assert R._main(["--prewarm-golden-data", str(data_dir)]) == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
