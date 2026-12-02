# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Assemble the LowLat TP8 MK1 PTO sources and their mixed launch contract."""

from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path
import re

SOURCE_ROOT = Path(__file__).resolve().parent / "native" / "mk1"

# One mixed launch owns 24 Cube blocks and their two Vector lanes each.
CUBE_BLOCKS = 24
VECTOR_LANES = 48
VERIFY_WIDTH = 6
DRAFT_STEPS = 2
FIDS = (230, 231, 231)

# The seven cacheline-disjoint credit words start zero for a new arena.
ARENA_BYTES = 14_195_712
CREDIT_BASE = 14_194_688
CREDIT_STRIDE_BYTES = 128
CREDIT_COUNT = 7

DECODE_ROLES = ("one", "two", "eight", "eight-eos")
ECHO_ROLES = ("eight", "eight-eos")
PUBLIC_ARITY = dict(single=81, prefill=97, one=153, two=153, eight=153, **{"eight-eos": 153})

# Positional private ABI. The public entry's signature is independent of MK1.
INPUTS = (
    "x",
    "hc_fn",
    "hc_scale",
    "hc_base",
    "gamma",
    "gate_w",
    "bias",
    "ids",
    "hash_w",
    "w1",
    "w3",
    "w2",
    "w1s",
    "w3s",
    "w2s",
)
INOUTS = ("route_signal", "win", "sig", "dst", "arena")
SCALARS = (
    "axis",
    "active",
    "route_layer",
    "rank",
    "route_epoch",
    "my_row",
    "route_ctx",
    "win_ctx",
    "sig_ctx",
    "lane_exchange",
    "expected",
    "lane_base",
)
ECHO_SCALAR = "next_roster"
TENSOR_SIGNATURE = ("IN",) * len(INPUTS) + ("INOUT",) * len(INOUTS)

CUBE_SOURCE = "kernels/aic/persistent_ffn_aic.cpp"
VECTOR_SOURCE = "kernels/aiv/persistent_ffn_aiv.cpp"
_FRAGMENTS = {
    CUBE_SOURCE: ("common.hpp", "cube.hpp"),
    VECTOR_SOURCE: ("common.hpp", "vector.hpp"),
}


def _check_role(role: str) -> None:
    if role not in PUBLIC_ARITY:
        raise ValueError(f"Unknown LowLat role {role}")


def fingerprint() -> str:
    """Key source compilation by the assembler and every included fragment."""
    digest = sha256(Path(__file__).read_bytes())
    for name in sorted({name for fragments in _FRAGMENTS.values() for name in fragments}):
        digest.update(name.encode() + b"\0")
        digest.update((SOURCE_ROOT / name).read_bytes())
    return digest.hexdigest()


def mk1_argument_names(role: str) -> tuple[str, ...]:
    """Return the private mixed launch slots for a decode role."""
    _check_role(role)
    if role not in DECODE_ROLES:
        return ()
    return INPUTS + INOUTS + SCALARS + ((ECHO_SCALAR,) if role in ECHO_ROLES else ())


def _check_capacity(role: str, *, aic_capacity: int, aiv_capacity: int) -> None:
    if role in DECODE_ROLES and (aic_capacity < CUBE_BLOCKS or aiv_capacity < VECTOR_LANES):
        raise ValueError("MK1 requires its full 24 Cube / 48 Vector mixed allocation")


def _assemble(role: str, *, aic_capacity: int, aiv_capacity: int) -> dict[str, str]:
    _check_capacity(role, aic_capacity=aic_capacity, aiv_capacity=aiv_capacity)
    if role not in DECODE_ROLES:
        return {}
    sources = {
        path: "\n".join((SOURCE_ROOT / name).read_text(encoding="utf-8") for name in fragments)
        for path, fragments in _FRAGMENTS.items()
    }
    sources[VECTOR_SOURCE] = f"#define LOWLAT_MK1_ECHO {int(role in ECHO_ROLES)}\n" + sources[VECTOR_SOURCE]
    return sources


def build_mk1_sources(
    role: str,
    *,
    expected_fingerprint: str | None = None,
    aic_capacity: int = CUBE_BLOCKS,
    aiv_capacity: int = VECTOR_LANES,
) -> dict[str, str]:
    """Return two self-contained translation units for ordinary source compilation."""
    _check_role(role)
    if expected_fingerprint is not None and fingerprint() != expected_fingerprint:
        raise ValueError("MK1 source differs from the requested build fingerprint")
    sources = _assemble(role, aic_capacity=aic_capacity, aiv_capacity=aiv_capacity)
    _check_entry_signatures(sources)
    return sources


def _check_entry_signatures(sources: Mapping[str, str]) -> None:
    for path, source in sources.items():
        declaration = r'extern "C" __aicore__ __attribute__\(\(always_inline\)\) void kernel_entry\(__gm__ int64_t\* args\)'
        entries = re.split(declaration, source)
        if len(entries) != 2:
            raise ValueError(f"{path} must have exactly one MK1 native entry")
        entry = entries[1]
        slots = {int(slot) for slot in re.findall(r"(?:args\[|data<[^>]+>\(args,)(\d+)", entry)}
        private_count = len(INPUTS + INOUTS + SCALARS)
        # The Vector template includes the gated ECHO slot in either variant.
        if slots != set(range(private_count + (path == VECTOR_SOURCE))):
            raise ValueError(f"{path} private MK1 arguments changed")


def validate_mk1_sources(
    role: str,
    sources: Mapping[str, str],
    *,
    aic_capacity: int = CUBE_BLOCKS,
    aiv_capacity: int = VECTOR_LANES,
) -> None:
    """Verify both published translation units against the tracked source and private ABI."""
    _check_role(role)
    if dict(sources) != _assemble(role, aic_capacity=aic_capacity, aiv_capacity=aiv_capacity):
        raise ValueError("MK1 must use the reviewed source for its selected role")
    _check_entry_signatures(sources)


def emit_mk1_submission(
    role: str,
    bindings: Mapping[str, str],
    *,
    aic_capacity: int = CUBE_BLOCKS,
    aiv_capacity: int = VECTOR_LANES,
) -> str:
    """Render the mixed task from the owning entry's tensor and scalar expressions.

    The caller provides a serialized arena lifetime and clears the seven
    credit words at allocation. For ECHO it passes the private next-roster
    pointer or zero. The caller retains the downstream consumers of dst.
    """
    names = mk1_argument_names(role)
    _check_capacity(role, aic_capacity=aic_capacity, aiv_capacity=aiv_capacity)
    if not names or set(bindings) != set(names) or any(not bindings[name].strip() for name in names):
        raise ValueError(f"{role} requires the complete role-specific MK1 launch bindings")
    lines = ["CoreTaskArgs mega_args;"]
    for fields, direction in ((INPUTS, "input"), (INOUTS, "inout"), (SCALARS, "scalar")):
        lines.extend(f"mega_args.add_{direction}({bindings[name]});" for name in fields)
    cube, vector, vector_partner = FIDS
    lines += [
        f"mega_args.launch_spec.set_block_num({CUBE_BLOCKS});",
        "mega_args.launch_spec.set_require_sync_start(true);",
        "mega_args.set_allow_early_resolve(true);",
        f"MixedKernels mega_mk = {{{cube}, {vector}, {vector_partner}}};",
    ]
    if role in ECHO_ROLES:
        lines.append(f"mega_args.add_scalar({bindings[ECHO_SCALAR]});")
    lines.append("rt_submit_task(mega_mk, mega_args);")
    return "\n".join(lines) + "\n"
