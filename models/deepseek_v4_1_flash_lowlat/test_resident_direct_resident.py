# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Offline packet and host-call parity checks for the resident launcher."""

import ctypes as C
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
import re
from struct import unpack_from
from types import SimpleNamespace

import pytest
from pypto import language as pl
from pypto.backend._ptoas_locate import find_ptoas_binary

from . import pypto_direct_resident as resident
from .pypto_direct_resident import (
    DirectResidentLeafSpec, DirectResidentManifest, build_direct_resident, emit_direct_resident_leaf,
)

from .resident_native_abi import ABI_SCHEMA, DECODE_TAIL, HOST_SAMPLE_BYTES, SEGMENT_PACKER, TARGET_PACKER


def test_python_packet_mirror_matches_cpp_contract():
    text = Path(__file__).with_name("resident_native_abi.hpp").read_text()
    layouts = ABI_SCHEMA["layouts"]
    sizes = {
        "SegmentPacket": 24, "TargetPacket": 128, "DecodeTargetPacket": 144, "TargetLayer": 128,
        "DraftArgs": 224, "MarkovArgs": 408, "Mesh": 48, "DecodeReceipt": 128, "DispatchSlot": 192, "Tensor": 128,
    }
    for name, size in sizes.items():
        assert layouts[name]["size"] == size
    for name, layout in layouts.items():
        if name == "HostDecodeSample":
            continue
        assert f"RESIDENT_LAYOUT({name}, {layout['size']}, {layout['alignment']});" in text
        fields = re.findall(rf"RESIDENT_FIELD\({name}, (\w+), (\d+), (\d+)\);", text)
        assert {field: [int(offset), int(size)] for field, offset, size in fields} == layout["fields"]
    prefix = SEGMENT_PACKER.pack(11, 22, 4, 40)
    target = TARGET_PACKER.pack(11, 22, 4, 40, *range(13))
    decode = target + DECODE_TAIL.pack(55, 66)
    assert target[:24] == prefix
    assert unpack_from("<QQ", decode, 128) == (55, 66)
    assert len(decode) == 144


@pytest.mark.parametrize("opt_out", [False, True])
def test_default_launcher_selection(monkeypatch, opt_out):
    pytest.importorskip("simpler.task_interface")
    from . import resident_native_runtime as native
    from . import resident_pypto_driver as driver

    monkeypatch.setenv("DSPARK_RESIDENT_LEGACY_CTYPES", "1" if opt_out else "0")
    calls = []
    host = object()

    def load(schema):
        assert schema == ABI_SCHEMA
        calls.append("load")
        return host

    def build():
        calls.append("build")
        return SimpleNamespace(load_host=load)

    monkeypatch.setattr(driver, "build_resident", build)
    assert native.load_direct_resident("legacy.so") is (None if opt_out else host)
    assert calls == ([] if opt_out else ["build", "load"])


@pytest.mark.parametrize(("selection", "expected"), [(None, False), ("1", True), ("0", False)])
def test_stage2_leaf_selection(monkeypatch, tmp_path, selection, expected):
    from . import resident_pypto_driver as driver

    monkeypatch.setenv("DSPARK_RESIDENT_GENERATED_DIR", str(tmp_path))
    monkeypatch.setenv("DSPARK_RESIDENT_BRIDGE_DIR", str(tmp_path))
    if selection is None:
        monkeypatch.delenv("DSPARK_STAGE2_PYPTO_LEAVES", raising=False)
    else:
        monkeypatch.setenv("DSPARK_STAGE2_PYPTO_LEAVES", selection)
    monkeypatch.setattr(resident, "build_direct_resident", lambda params: params)
    artifact = driver.build_resident()
    assert bool(artifact.leaves) is expected
    assert ("-DDSPARK_RESIDENT_PYPTO_LEAVES" in artifact.extra_flags) is expected


@pytest.mark.parametrize("persistent", [False, True])
def test_prepared_and_legacy_host_call_parity(tmp_path, persistent, monkeypatch):
    pytest.importorskip("simpler.task_interface")
    from .resident_native_engram import create_shared_engram_stage
    from .resident_native_target import NativeTarget

    receipts = bytes(range(HOST_SAMPLE_BYTES))
    path = create_shared_engram_stage(tmp_path / "engram") if persistent else None
    monkeypatch.setattr(NativeTarget, "_check_communication_faults", lambda self: self.events.append("persistent"))
    monkeypatch.setattr(NativeTarget, "validate_target", lambda self, _: self.events.append("staged"))

    def run(typed):
        target = object.__new__(NativeTarget)
        events = target.events = []
        target.rank = SimpleNamespace(
            rank=0, device=3, comm=14, copy_to=lambda *_: events.append("clear upload flag"),
            chip=SimpleNamespace(comm_barrier=lambda comm: events.append(("barrier", comm))),
        )
        target._host_table = SimpleNamespace(handle=1)
        target._host_cycle = 2
        target._host_engram_ready = target._host_engram_in_flight = False
        target.work = {
            "upload_flag": SimpleNamespace(shape=(64,), address=64),
            "host_engram_input": SimpleNamespace(address=128),
            "decode_receipt": SimpleNamespace(address=192),
        }
        target._decode_entry = 256
        target.stream = 5

        def result(position, anchor, eos, prior, budget, stage):
            events.append(("native request", position, anchor, eos, tuple(prior), budget, stage))
            return 0, [anchor], receipts

        def legacy(*args):
            assert args[:7] == (2, 1, 3, 256, 5, 128, 192)
            assert args[-2:] == (0, 64)
            status, tokens, trace = result(*args[7:10], tuple(args[10]), args[11], args[16])
            args[12][0] = tokens[0]
            args[13]._obj.value = args[15]._obj.value = 1
            C.memmove(args[14], trace, len(trace))
            return status

        target._prepared_decode = SimpleNamespace(run=result) if typed else None
        target._persistent_decode = None if typed else legacy
        target.lib = SimpleNamespace(run_native_decode_staged=legacy)
        value = target.decode_to_eos(7, 42, [2, 3, 4], 1, eos=314, shared_stage=path)
        assert target._host_engram_in_flight is False
        assert value == ([42], receipts)
        return events

    typed = run(True)
    assert typed == run(False)
    assert sum(event[0] == "native request" for event in typed if isinstance(event, tuple)) == 1
    assert typed[-1] == ("persistent" if persistent else "staged")


def test_generated_leaf_cpu_parity(tmp_path):
    """Run the generated headers against CPU models of the original leaf operations."""
    import os
    import shutil
    import subprocess

    from .resident_pypto_leaves import leaf_specs

    compiler = shutil.which("g++")
    if compiler is None or find_ptoas_binary() is None:
        pytest.skip("CPU leaf parity needs the selected PTOAS and g++")

    fixture = Path(__file__).parent
    for spec in leaf_specs():
        (tmp_path / spec.header_name).write_text(emit_direct_resident_leaf(spec, tmp_path))
    pto = tmp_path / "pto"
    pto.mkdir()
    shutil.copyfile(fixture / "resident_pypto_leaf_cpu_isa.hpp", pto / "pto-inst.hpp")
    executable = tmp_path / "resident_leaf_parity"
    env = dict(os.environ, TMPDIR=str(tmp_path), TMP=str(tmp_path), TEMP=str(tmp_path))
    subprocess.run(
        [
            compiler, "-std=c++17", "-O2", "-ffp-contract=off", "-fno-strict-aliasing", f"-I{tmp_path}",
            str(fixture / "resident_pypto_leaf_cpu.cpp"), "-o", str(executable),
        ],
        cwd=tmp_path, env=env, check=True,
    )
    subprocess.run([str(executable)], cwd=tmp_path, env=env, check=True)


@pytest.mark.parametrize("rows", [5, 6])
def test_vocab_tie_and_mask_contract(rows):
    """Freeze ranking at the native LM/Markov boundary for both row geometries."""
    torch = pytest.importorskip("torch")
    from .collectives import golden_argmax

    inactive = torch.iinfo(torch.int32).max
    scores = torch.full((8, rows), -float("inf"), dtype=torch.float32)
    ids = torch.full((8, rows), inactive, dtype=torch.int32)
    scores[0, 0], scores[7, 0] = -0.0, 0.0
    scores[0, 1] = scores[7, 1] = float("inf")
    ids[0, :2] = 31
    ids[7, :2] = 7
    assert golden_argmax(scores, ids).tolist() == [7, 7] + [inactive] * (rows - 2)


_CHAMPION = (
    "-xcce -fPIC -Xhost-start -Xhost-end -mllvm -cce-aicore-stack-size=0x8000 "
    "-mllvm -cce-aicore-function-stack-size=0x8000 -mllvm -cce-aicore-record-overflow=false "
    "-mllvm -cce-aicore-addr-transform -mllvm -cce-aicore-dcci-insert-for-scalar=false "
    "--cce-aicore-arch=dav-c310 -DREGISTER_BASE -std=c++17 -O3 -fno-jump-tables "
    "-mllvm -cce-vf-aa-between-iters=true"
).split()


@pytest.fixture
def builder(monkeypatch, tmp_path):
    base = tmp_path / "artifacts"
    monkeypatch.setenv("PYPTO_PROG_BUILD_DIR", str(base))
    for rel in (
        "ccec",
        "g++",
        "ld.lld",
        "device.cpp",
        "host.cpp",
        "abi-check.cpp",
        "headers/nested leaf.hpp",
        "headers/aic.hpp",
        "headers/aiv.hpp",
        "generated.hpp",
        "nb/src/nb_combined.cpp",
        "cann/lib64/libruntime.so",
        "cann/lib64/libascendcl.so",
    ):
        path = tmp_path / rel
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(rel)
    tools = resident._BuildTools(
        str(tmp_path / "ccec"),
        str(tmp_path / "g++"),
        tmp_path / "cann",
        tmp_path / "simpler",
        tmp_path / "isa/include",
        tmp_path / "nb",
        str(tmp_path / "ld.lld"),
    )
    monkeypatch.setattr(resident, "_resolve_tools", lambda: tools)
    commands = []
    versions = {}

    def run(command, cwd):
        assert cwd.is_relative_to(base)
        commands.append(command)
        if "--version" in command:
            return versions.get(Path(command[0]).name, command[0])
        if "-M" in command:
            header = "nested\\ leaf.hpp"
            if "--cce-aicore-arch=dav-c310-cube" in command:
                header = "aic.hpp"
            if "--cce-aicore-arch=dav-c310-vec" in command:
                header = "aiv.hpp"
            return f"resident: {command[-1]} \\\n {tmp_path / 'headers' / header}\n"
        if "-o" in command:
            Path(command[-1]).write_bytes(b"ELF mock")
        return ""

    monkeypatch.setattr(resident, "_run", run)
    params = DirectResidentManifest(
        device_sources=(tmp_path / "device.cpp",),
        host_sources=(tmp_path / "host.cpp",),
        include_dirs=(tmp_path / "headers",),
        generated_headers=(tmp_path / "generated.hpp",),
        abi_schema={"version": 1, "exports": ["prepare"]},
        symbol_prefix="mock",
        symbols=("cycle", "dispatch"),
        extra_flags=("-DTEST_TIMING=1", "-DEXACT=2"),
        timing_mode="test",
        device_abi_probe=tmp_path / "abi-check.cpp",
    )
    return params, commands, tools, versions


def test_exact_argv_and_cache_hit(builder):
    params, commands, tools, _ = builder
    artifact = build_direct_resident(params)
    assert not artifact.cache_hit
    commands_with_output = [command for command in commands if "-o" in command]
    compile_device = next(
        command for command in commands_with_output if str(params.device_sources[0]) in command
    )
    metadata = artifact.metadata
    rt = tools.runtime_root / "src"
    cann = tools.cann_root
    includes = [
        f"-I{path}"
        for path in (
            tools.isa_include,
            cann / "include",
            cann / "pkg_inc",
            cann / "pkg_inc/runtime",
            cann / "pkg_inc/runtime/runtime",
            rt / "common",
            rt / "a5/runtime/percounter/runtime",
            rt / "common/task_interface",
            *params.include_dirs,
        )
    ]
    assert compile_device == [
        tools.ccec,
        *_CHAMPION,
        *includes,
        *(f"-D{symbol}={metadata['symbols'][symbol]}" for symbol in params.symbols),
        *params.extra_flags,
        "-c",
        str(params.device_sources[0]),
        "-o",
        compile_device[-1],
    ]
    device_link = next(command for command in commands_with_output if "--cce-fatobj-link" in command)
    assert device_link == [
        tools.ccec,
        "--cce-fatobj-link",
        "-shared",
        compile_device[-1],
        f"-L{cann / 'lib64'}",
        "-lruntime",
        "-lascendcl",
        "-o",
        device_link[-1],
    ]
    host_link = next(command for command in commands_with_output if "-Wl,-rpath,$ORIGIN" in command)
    assert f"-l:{artifact.device_path.name}" in host_link
    assert any("-fsyntax-only" in command for command in commands)
    commands.clear()
    hit = build_direct_resident(params)
    assert hit.cache_hit and hit.directory == artifact.directory
    assert all("-o" not in command for command in commands)


@pytest.mark.parametrize(
    "rel",
    [
        "device.cpp",
        "headers/nested leaf.hpp",
        "headers/aic.hpp",
        "headers/aiv.hpp",
        "generated.hpp",
        "ld.lld",
        "cann/lib64/libascendcl.so",
    ],
)
def test_file_invalidation(builder, tmp_path, rel):
    params, _, _, _ = builder
    first = build_direct_resident(params)
    (tmp_path / rel).write_text("changed")
    second = build_direct_resident(params)
    assert not second.cache_hit and first.digest != second.digest


def test_abi_flags_timing_and_version_invalidation(builder):
    params, _, _, versions = builder
    first = build_direct_resident(params)
    for changed in (
        replace(params, extra_flags=params.extra_flags[::-1]),
        replace(params, timing_mode="production"),
        replace(params, abi_schema={"version": 2, "exports": ["prepare"]}),
    ):
        assert build_direct_resident(changed).digest != first.digest
    versions["ccec"] = "different compiler version, identical binary digest"
    assert build_direct_resident(params).digest != first.digest


def test_validate_pair_and_mock_host_before_launch(builder):
    params, _, _, _ = builder
    artifact = build_direct_resident(params)
    loaded = []

    def mock_loader(path, name):
        loaded.append((path, name))
        return SimpleNamespace(abi_digest=artifact.metadata["abi_digest"], prepare=lambda: None)

    with pytest.raises(ValueError, match="does not match"):
        artifact.load_host({"version": 0}, mock_loader=mock_loader)
    assert not loaded
    module = artifact.load_host(params.abi_schema, mock_loader=mock_loader)
    assert loaded == [(artifact.host_path, artifact.metadata["module"])]
    assert module.prepare() is None
    with pytest.raises(ValueError, match="extension returned"):
        artifact.load_host(params.abi_schema, mock_loader=lambda *_: SimpleNamespace(abi_digest="wrong"))
    artifact.device_path.write_bytes(b"other image")
    with pytest.raises(RuntimeError, match="pair validation"):
        artifact.load_host(params.abi_schema, mock_loader=mock_loader)
    assert len(loaded) == 1


def test_concurrent_requests_publish_one_complete_pair(builder):
    params, commands, _, _ = builder
    with ThreadPoolExecutor(max_workers=2) as pool:
        artifacts = list(pool.map(build_direct_resident, (params, params)))
    assert artifacts[0].directory == artifacts[1].directory
    assert sorted(artifact.cache_hit for artifact in artifacts) == [False, True]
    assert sum("--cce-fatobj-link" in command for command in commands) == 1


def test_generated_leaf_identity_and_publication(builder, monkeypatch, tmp_path):
    params, commands, tools, _ = builder
    emitted = {"value": "inline void copy() {}"}

    class Leaf:
        header_name = "pypto_direct_copy.hpp"

    def emit(leaf, planning, ptoas):
        text = emitted["value"]
        return text, {"header": resident.digest_record(text)}

    dependencies = resident._dependencies

    def include_leaf(command, source, cwd):
        files = dependencies(command, source, cwd)
        for arg in command:
            if arg.startswith("-I") and arg.endswith("/leaves"):
                files.add(Path(arg[2:]) / Leaf.header_name)
        return files

    monkeypatch.setattr(resident, "_dependencies", include_leaf)
    monkeypatch.setattr(resident, "find_ptoas_binary", lambda: tools.ccec)
    monkeypatch.setattr(resident, "_emit_leaf", emit)
    params = replace(params, leaves=(Leaf(),))
    original = build_direct_resident(params)
    header = original.directory / "leaves/pypto_direct_copy.hpp"
    assert header.read_text() == emitted["value"]
    assert build_direct_resident(params).cache_hit
    assert any(
        any(arg.startswith(f"-I{tmp_path}") and arg.endswith("/leaves") for arg in argv)
        for argv in commands
        if "-c" in argv and str(params.device_sources[0]) in argv
    )
    emitted["value"] = "inline void copy() { /* changed */ }"
    changed = build_direct_resident(params)
    assert changed.digest != original.digest
    assert (changed.directory / "leaves/pypto_direct_copy.hpp").read_text() == emitted["value"]
    assert build_direct_resident(replace(params, leaves=())).digest != changed.digest
    monkeypatch.setattr(resident, "_dependencies", dependencies)
    with pytest.raises(ValueError, match="did not include generated leaves"):
        build_direct_resident(params)


@pl.function(type=pl.FunctionType.AIV)
def copy_row(source: pl.Tensor[[1, 64], pl.UINT8], dest: pl.Out[pl.Tensor[[1, 64], pl.UINT8]]):
    value = pl.tile.load(source, [0, 0], [1, 64], target_memory=pl.Mem.Vec)
    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE3, 0)
    pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE3, 0)
    dest = pl.tile.store(value, [0, 0], dest)


@pl.function(type=pl.FunctionType.AIV)
def squares(source: pl.Tensor[[1, 64], pl.BF16]):
    loaded = pl.tile.load(source, [0, 0], [1, 64], target_memory=pl.Mem.Vec)
    data: pl.Tile[
        [1, 64], pl.BF16, pl.Mem.Vec, pl.TileView(valid_shape=[1, 64], stride=[64, 1], start_offset=0)
    ] = pl.tile.slice(loaded, [1, 64], [0, 0])
    dst = pl.tile.create([64], pl.FP32, pl.Mem.Vec)
    with pl.reg_scope(auto_sync=False):
        full = pl.reg.full_mask(lanes=64)
        converted = pl.reg.convert(pl.reg.load(data, lanes=64), dtype=pl.FP32)
        values = pl.reg.mul(converted, converted, full)
        _out = pl.reg.store(dst, value=values)
        pl.reg.mem_bar("VST_VLD")


@pl.function(type=pl.FunctionType.AIC)
def cube():
    pass


@pytest.fixture
def ptoas():
    if find_ptoas_binary() is None:
        pytest.skip("PTOAS is unavailable")


def test_typed_gm_tile_copy_inherits_mask(tmp_path, ptoas):
    header = emit_direct_resident_leaf(DirectResidentLeafSpec(copy_row), tmp_path)
    assert "__aicore__ inline void copy_row(__gm__ uint8_t*" in header
    assert "kernel_entry" not in header and "set_vector_mask" not in header
    assert header.count("TLOAD(") == header.count("TSTORE(") == 1
    assert "set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0)" in header


def test_lower_bf16_helper_with_frozen_ub_offsets(tmp_path, ptoas):
    spec = DirectResidentLeafSpec(squares, "ub", (0, 128))
    header = emit_direct_resident_leaf(spec, tmp_path)
    assert "__tf__ __aicore__ void squares(__ubuf__ bfloat16_t* base)" in header
    assert "squares_offsets[] = {0, 128}" in header
    assert "UNPK_B16" in header and "PART_EVEN" in header
    assert "vmul(" in header and "mem_bar(VST_VLD)" in header
    assert "TLOAD" not in header and "kernel_entry" not in header
    assert emit_direct_resident_leaf(spec, tmp_path) == header


@pytest.mark.parametrize(
    ("spec", "match"),
    [
        (DirectResidentLeafSpec(cube), "void AIV"),
        (DirectResidentLeafSpec(squares, "ub", (0, 160)), "ABI mismatch"),
        (DirectResidentLeafSpec(copy_row, "ub", (0,)), "one manual"),
    ],
)
def test_reject_unsupported_leaves(tmp_path, ptoas, spec, match):
    with pytest.raises(ValueError, match=match):
        emit_direct_resident_leaf(spec, tmp_path)


def test_reject_capture_offsets_for_gm_abi():
    with pytest.raises(ValueError, match="Capture offsets belong"):
        DirectResidentLeafSpec(copy_row, "gm", (0, 32))
