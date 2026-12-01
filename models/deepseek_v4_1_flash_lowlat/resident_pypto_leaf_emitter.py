# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""A5 native leaf emission without a task entry point."""

import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pypto._identity import digest_record

from pypto.backend._ptoas_locate import find_ptoas_binary

from .resident_pypto_vf import emit_vf_cpp

if TYPE_CHECKING:
    from pypto.pypto_core.codegen import PTOCodegenBundle
    from pypto.pypto_core.ir import Function


@dataclass(frozen=True)
class DirectResidentLeafSpec:
    """One AIV function and its ABI within an existing hard-MIX controller.

    The GM ABI exports the typed EmitC function, inheriting caller mask state.
    The UB ABI exports only the single manual VF scope. The caller supplies
    its allocated UB base and the inputs described by the function's captures.
    `capture_offsets` freezes their byte displacements from that base in
    first-use order, including scalar captures marked with -1. Positive
    offsets in `rebind` take separate typed pointers from the resident caller.
    """

    function: "Function"
    abi: Literal["gm", "ub", "cube_mad"] = "gm"
    capture_offsets: tuple[int, ...] = ()
    rebind: tuple[int, ...] = ()
    reuse_retire_barrier: bool = False
    gm_ub_offsets: tuple[tuple[str, int], ...] = ()

    def __post_init__(self) -> None:
        if self.abi not in ("gm", "ub", "cube_mad"):
            raise ValueError(f"Unsupported direct-resident leaf ABI {self.abi!r}")
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", self.function.name):
            raise ValueError(f"Invalid direct-resident leaf name {self.function.name!r}")
        if self.abi == "ub":
            if 0 not in self.capture_offsets or min(self.capture_offsets) < -1:
                raise ValueError("The UB leaf ABI requires a base capture at zero")
            if len(set(self.rebind)) != len(self.rebind) or any(
                offset <= 0 or offset not in self.capture_offsets for offset in self.rebind
            ):
                raise ValueError("Rebound UB pointers require distinct positive capture offsets")
        elif self.capture_offsets or self.rebind:
            raise ValueError("Capture offsets belong to the UB leaf ABI")
        if (self.reuse_retire_barrier or self.gm_ub_offsets) and self.abi != "gm":
            raise ValueError("The retirement barrier and fixed tile addresses belong to the GM leaf ABI")

    @property
    def header_name(self) -> str:
        """Include name published with the direct-resident artifact."""
        return f"pypto_direct_{self.function.name}.hpp"


def _bundle(spec: DirectResidentLeafSpec) -> tuple["PTOCodegenBundle", str]:
    from pypto import backend, codegen, ir  # noqa: PLC0415
    from pypto.ir.compile import _run_pass_pipeline  # noqa: PLC0415

    expected = ir.FunctionType.AIC if spec.abi == "cube_mad" else ir.FunctionType.AIV
    if spec.function.func_type != expected or spec.function.return_types:
        raise ValueError(f"Direct-resident leaf emission requires a void {expected.name} function")
    if spec.function.attrs.get("external_source") is not None:
        raise ValueError("Direct-resident leaf emission requires a PyPTO function body")
    program = ir.Program([spec.function], spec.function.name, ir.Span.unknown())
    source = ir.python_print(program, format=False)
    pipeline = _run_pass_pipeline(
        program, operation="emit_direct_resident_leaf", backend_type=backend.BackendType.Ascend950
    )
    return codegen.PTOCodegen().generate_bundle(pipeline.transformed_program, emit_source_loc=False), source


def _assemble(ptoas: str, source: str, work: Path, filename: str, flags: tuple[str, ...]) -> str:
    path, output = work / f"{filename}.pto", work / f"{filename}.out"
    path.write_text(source)
    command = [ptoas, str(path), "--pto-arch=a5", "--pto-level=level3", *flags, "-o", str(output)]
    result = subprocess.run(
        command,
        cwd=work,
        env=dict(os.environ, TMPDIR=str(work), TMP=str(work), TEMP=str(work)),
        capture_output=True,
        text=True,
        check=False,
        timeout=float(os.environ.get("PYPTO_COMPILER_TIMEOUT", "900")),
    )
    if result.returncode:
        raise RuntimeError(f"Direct-resident PTOAS lowering failed for {filename}:\n{result.stderr}")
    return output.read_text()


def _reuse_retire_barrier(source: str) -> str:
    # The phi only rebinds an already assigned UB address. The producer event
    # stays before the existing PIPE_ALL, followed by the consumer wait.
    pattern = (
        r"(?m)^(?P<indent> *)pto\.barrier <PIPE_ALL>\n"
        r"(?P<retire>(?P=indent)%[\w.$]+__phi_[\w.$]+ = pto\.alloc_tile addr = [^\n]+\n"
        r'(?P=indent)pto\.set_flag\["PIPE_V", "PIPE_MTE3", "EVENT_ID0"\]\n'
        r"(?P=indent)pto\.barrier <PIPE_ALL>\n"
        r'(?P=indent)pto\.wait_flag\["PIPE_V", "PIPE_MTE3", "EVENT_ID0"\])$'
    )
    result, count = re.subn(pattern, r"\g<retire>", source)
    if count != 1:
        raise ValueError("The resident GM leaf must have one UB phi followed by its MTE3 retirement barrier")
    return result


def _bind_cube_mad(caller: str, name: str) -> str:
    # PTO-AS emits local tile objects for the three on-chip resources. The
    # controller has already assigned their live addresses and valid extents.
    # Bind only the selected MAD operations to those existing typed objects.
    pattern = (
        rf"AICORE void {name}\(bool (?P<first>\w+)\) \{{.*?"
        r"if \((?P=first)\) \{\s*TMATMUL\((?P<acc>\w+), (?P<lhs>\w+), (?P<rhs>\w+)\);\s*"
        r"\} else \{\s*TMATMUL_ACC\((?P=acc), (?P=acc), (?P=lhs), (?P=rhs)\);\s*\}"
    )
    match = re.search(pattern, caller, re.S)
    if not match or caller.count("TMATMUL(") != 1 or caller.count("TMATMUL_ACC(") != 1:
        raise ValueError(f"Unexpected Cube MAD lowering for {name}")
    left = re.search(rf"Tile<TileType::Left, (\w+), (\d+), (\d+), [^\n]+> {match['lhs']} =", caller)
    right = re.search(rf"Tile<TileType::Right, (\w+), (\d+), (\d+), [^\n]+> {match['rhs']} =", caller)
    if not left or not right or left[1] != right[1] or left[3] != right[2]:
        raise ValueError(f"Unexpected Cube tile geometry for {name}")
    dtype, rows, depth, width = left[1], int(left[2]), int(left[3]), int(right[3])
    if dtype == "float" and "set_ctrl(sbitset1(sbitset1(__pto_saved_ctrl_0, 46), 47));" not in caller:
        raise ValueError("Resident HF32 requires the round-away MAD lowering")
    # The if-conversion keeps the caller's initial/continuation branch and
    # inherits its HF32 mode and compact placement where those are in use.
    return (
        "template <bool First, typename Acc, typename Left, typename Right>\n"
        f"__aicore__ inline void {name}(Acc& acc, Left& lhs, Right& rhs)\n"
        "{\n"
        f"    static_assert(Left::Rows == {rows} && Left::Cols == {depth} && Right::Rows == {depth});\n"
        f"    static_assert(Right::Cols > 0 && Right::Cols <= {width} && Right::Cols % 16 == 0);\n"
        "    static_assert(Acc::Rows == Left::Rows && Acc::Cols == Right::Cols);\n"
        "    if constexpr (First) TMATMUL(acc, lhs, rhs);\n"
        "    else TMATMUL_ACC(acc, acc, lhs, rhs);\n"
        "}\n"
    )


def _bind_gm_ub_tiles(source: str, offsets: tuple[tuple[str, int], ...]) -> str:
    # These GM leaves consume tiles filled by a preceding resident VF. Keep
    # the typed PTOAS TSTORE, but use the caller's allocated UB address.
    for tile, offset in offsets:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", tile) or offset < 0 or offset % 32:
            raise ValueError(f"Invalid resident UB tile {tile!r} at {offset}")
        name = f"%resident_{tile}_ub"
        pattern = (
            rf"(?m)^( *)(%{tile}__ssa_v0 = pto\.alloc_tile addr = )%[\w.$]+"
            r"([^\n]+!pto\.tile_buf<loc=vec,[^\n]*)$"
        )
        source, count = re.subn(
            pattern,
            lambda m: f"{m[1]}{name} = arith.constant {offset} : i64\n{m[1]}{m[2]}{name}{m[3]}",
            source,
        )
        if count != 1:
            raise ValueError(f"Expected one local UB placeholder for resident tile {tile}")
    return source


def _emit_leaf(spec: DirectResidentLeafSpec, work: Path, ptoas: str) -> tuple[str, dict[str, object]]:
    bundle, source = _bundle(spec)
    name = spec.function.name
    helpers = tuple(bundle.helpers)
    if len(helpers) > 1 or (spec.abi == "ub" and not helpers) or (spec.abi == "cube_mad" and helpers):
        raise ValueError("Direct-resident leaf emission supports one manual AIV VF scope")
    helper_cpp = ""
    physical = ""
    if helpers:
        helper = helpers[0]
        if helper.kind != "vf" or not helper.source.startswith("// pypto.reg_auto_sync: false\n"):
            raise ValueError("Direct-resident VF emission requires pl.reg_scope(auto_sync=False)")
        offsets = tuple(
            -1 if base == -1 else offset
            for base, offset in zip(helper.capture_base_indices, helper.capture_byte_offsets)
        )
        if spec.capture_offsets and (offsets != spec.capture_offsets or set(helper.capture_base_indices) - {0, -1}):
            raise ValueError(
                f"Direct-resident {name} UB ABI mismatch: expected {spec.capture_offsets}, "
                f"got offsets {tuple(helper.capture_byte_offsets)} "
                f"and bases {tuple(helper.capture_base_indices)}"
            )
        physical = _assemble(
            ptoas,
            helper.source,
            work,
            f"{name}_vf",
            (
                "--pto-backend=vpto",
                "--emit-vpto",
                "--vmi-fastmath=false",
                "--enable-vecscope-mem-bar=false",
                "--enable-vpto-soft-postupdate=false",
                "--vpto-lowering-strategy=no-post-update",
            ),
        )
        helper_cpp = emit_vf_cpp(
            physical,
            name if spec.abi == "ub" else helper.symbol,
            linkage="" if spec.abi == "ub" else 'extern "C" ',
            rebind=spec.rebind,
        )

    caller_source = bundle.caller_source
    core = "__DAV_VEC__"
    if spec.abi == "ub":
        offset_list = ", ".join(map(str, spec.capture_offsets))
        offset_type = "int" if -1 in spec.capture_offsets else "unsigned"
        definition = f"inline constexpr {offset_type} {name}_offsets[] = {{{offset_list}}};\n{helper_cpp}"
    elif spec.abi == "cube_mad":
        core = "__DAV_CUBE__"
        caller = _assemble(ptoas, caller_source, work, f"{name}_caller", ("--enable-insert-sync=false",))
        definition = _bind_cube_mad(caller, name)
    else:
        if spec.reuse_retire_barrier:
            caller_source = _reuse_retire_barrier(caller_source)
        caller_source = _bind_gm_ub_tiles(caller_source, spec.gm_ub_offsets)
        caller = _assemble(
            ptoas, caller_source, work, f"{name}_caller", ("--enable-insert-sync=false",)
        )
        caller = caller.removeprefix('#include "pto/pto-inst.hpp"\n')
        entry = f"AICORE void {name}("
        if caller.count(entry) != 1 or re.search(r"\bkernel_entry\b", caller):
            raise ValueError(f"Unsupported direct-resident GM ABI for {name}")
        # The mask is already configured by the native caller. PTOAS's
        # standalone-entry prologue has no place inside a resident leaf.
        caller = re.sub(r"^\s*(?:set_mask_norm\(\)|set_vector_mask\(-1, -1\));\n", "", caller, flags=re.M)
        caller = caller.replace(entry, f"__aicore__ inline void {name}(")
        if helper_cpp:
            declaration = rf'^extern "C" AICORE void {helpers[0].symbol}\([^\n]+\);$'
            caller, replaced = re.subn(declaration, lambda _: helper_cpp, caller, flags=re.M)
            if replaced != 1:
                raise ValueError(f"Unable to bind the native VF helper for {name}")
        definition = f"namespace {name}_impl {{\n{caller}\n}}\nusing {name}_impl::{name};\n"
        if spec.gm_ub_offsets:
            offsets = ", ".join(str(offset) for _, offset in spec.gm_ub_offsets)
            definition += f"inline constexpr unsigned {name}_ub_offsets[] = {{{offsets}}};\n"

    header = (
        f"#pragma once\n#include <pto/pto-inst.hpp>\n#ifdef {core}\n"
        f"namespace pypto_direct {{\n{definition}}}\n#endif\n"
    )
    return header, {
        "abi": spec.abi,
        "capture_offsets": spec.capture_offsets,
        "rebind": spec.rebind,
        "source": digest_record(source),
        "caller_pto": digest_record(caller_source),
        "helpers": tuple(digest_record(helper.source) for helper in helpers),
        "physical_vpto": digest_record(physical),
        "header": digest_record(header),
    }


def emit_direct_resident_leaf(spec: DirectResidentLeafSpec, work_dir: Path) -> str:
    """Emit a typed A5 leaf header using PyPTO's passes and the selected PTOAS."""
    ptoas = find_ptoas_binary()
    if ptoas is None:
        raise FileNotFoundError("Direct-resident leaf emission requires the selected PTOAS binary")
    directory = work_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    header, _ = _emit_leaf(spec, directory, str(Path(ptoas).absolute()))
    return header
