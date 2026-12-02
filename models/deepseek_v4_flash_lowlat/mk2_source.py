# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Assemble the LowLat attention cores and describe their private launch ABI."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re


from .native_kernels import select_units

_NATIVE = Path(__file__).resolve().parent / "native"
_ROOT = _NATIVE / "mk2"
_QUOTED_INCLUDE = re.compile(r'^[ \t]*#[ \t]*include[ \t]*"([^"\n]+)"[^\n]*$', re.MULTILINE)
_SDK_HEADERS = frozenset({"intrinsic.h", "tensor.h"})
_IDENTIFIER = re.compile(r"\b[A-Za-z_]\w*\b")
_CPP_COMMENT = re.compile(r'"(?:\\.|[^"\\])*"|//[^\n]*|/\*.*?\*/', re.DOTALL)
_BINDING_WRITE = re.compile(
    r"\b(?:(?:(?:const|static)[ \t]+)*"
    r"(?:Tensor|TaskOutputTensors|TensorCreateInfo|auto|u?int(?:32_t|64_t)?|bool)[ \t]*&?[ \t]+)?"
    r"(?P<name>[A-Za-z_]\w*)(?:[ \t]*\[[^\n\]]+\])*[ \t]*=(?!=)[ \t]*[^;]+;",
    re.MULTILINE,
)
_STAGED_ARG = re.compile(r"\b(attn_(?:tensors|scalars)\s*\[\s*\d+\s*\])\s*=\s*([^;\n]+);")
_SSA_SUFFIX = re.compile(r"(?:_inline\d+)?(?:__ssa_v\d+|__phi_v\d+)$|_inline\d+$")

STATIC_ATTENTION_LAYOUT = "5-weight-static-attention-contiguous-nz-v1"
STATIC_ATTENTION_ROOTS = (
    "s_wq_b",
    "s_wo_a_shard",
    "s_wo_b_shard",
    "s_wq_a",
    "s_csa_idx_wq_b",
)
CUBE_BLOCKS = 24
VECTOR_LANES = 48
OLD_BINARIES_LOADED = False
_LAYOUT_ROLES = ("one", "two", "eight", "eight-eos")
_ECHO_ROLES = ("eight", "eight-eos")
_CORES = ("aic", "aiv")

_PARTIALS = (("partial_li", "inout"), ("partial_mi", "inout"), ("partial_oi", "inout"))
_QK_PIPE = ("qk_pipe", "inout")
_SWA_TENSORS = (
    ("swa_indices", "input"), ("swa_lens", "input"), ("window_kv", "input"), ("q", "input"),
    ("swa_bias", "input"), *_PARTIALS, _QK_PIPE, ("sink", "input"),
    ("rope_swap", "input"), ("rope_cos", "input"), ("rope_sin", "input"),
)
_CSA_TENSORS = (
    *_PARTIALS, ("descriptors", "input"), ("sparse_bias", "input"), ("positions", "input"),
    ("swa_indices", "input"), ("window_kv", "input"), ("compressed_indices", "input"),
    ("compressed_page_table", "input"), ("compressed_kv", "input"), ("q", "input"), _QK_PIPE,
    ("sink", "input"), ("rope_cos", "input"), ("rope_sin", "input"), ("rope_swap", "input"),
)
_HCA_TENSORS = (
    ("compressed_lens", "input"), *_PARTIALS, ("swa_lens", "input"), ("swa_indices", "input"),
    ("window_kv", "input"), ("page_runs", "input"), ("compressed_kv", "input"),
    ("compressed_page_table", "input"), ("q", "input"), _QK_PIPE,
    ("sink", "input"), ("rope_cos", "input"), ("rope_sin", "input"), ("rope_swap", "input"),
)
_PROJECTION_TENSORS = (
    ("packed_attention", "inout"), ("wo_a", "input"), ("proj_a", "inout"), ("proj_a_i8", "inout"),
    ("activation_scale", "inout"), ("wo_b", "input"), ("proj_b_i32", "inout"),
    ("reduce_window", "inout"), ("reduce_signal", "inout"), ("hc_post", "input"),
    ("hc_comb", "input"), ("hc_src", "input"), ("hc_dst", "inout"), ("wo_b_scale", "input"),
)
_PROJECTION_SCALARS = ("row_base", "rank_row")
_BANK_SCALARS = ("exchange_bank", "exchange_expected", "exchange_base_row")
_CONTEXT_SCALARS = ("reduce_window_context", "reduce_signal_context")
_FAMILIES = (
    ("swa_layer0", _SWA_TENSORS, ("head_base", "group"), ()),
    ("swa_layer1", _SWA_TENSORS, ("head_base", "group"), ()),
    ("csa", _CSA_TENSORS, ("head_base", "group"), _BANK_SCALARS),
    ("hca", _HCA_TENSORS, ("compressed_blocks", "head_base", "group"), _BANK_SCALARS),
    ("csa_last", _CSA_TENSORS, ("head_base", "group"), ()),
)

# Names of the reviewed source operands, in private slot order. Keep the
# semantic names separate from the view fingerprint so a bad slot reports
# the logical contract it violated. The view proof retains SSA identities.
_SWA_BINDINGS = (
    "swa_indices swa_lens ori_kv_flat q_flat sparse_bias sparse_blk_li sparse_blk_mi sparse_blk_oi"
).split()
_CSA_BINDINGS = (
    "sparse_blk_li sparse_blk_mi sparse_blk_oi per_query csa_bias packed_positions_t1 swa_indices "
    "ori_kv_flat cmp_sorted ext_s_csa_cmp_block_table cmp_kv_flat q_flat"
).split()
_HCA_BINDINGS = (
    "fwd_hca_cmp_seq_lens sparse_blk_li sparse_blk_mi sparse_blk_oi swa_lens swa_indices ori_kv_flat "
    "cmp_run_bases cmp_kv_flat ext_s_hca_cmp_block_table q_flat"
).split()
_ATTENTION_BINDINGS = (
    (*_SWA_BINDINGS, "gm_pipe_buffer_5", "attn_sink_l0", "fwd_swa_out_rope_swap_idx",
     "fwd_swa_out_rope_cos_il", "fwd_swa_out_rope_sin_signed"),
    (*_SWA_BINDINGS, "gm_pipe_buffer_7", "attn_sink_l1", "fwd_swa_out_rope_swap_idx",
     "fwd_swa_out_rope_cos_il", "fwd_swa_out_rope_sin_signed"),
    (*_CSA_BINDINGS, "gm_pipe_buffer_10", "attn_sink_csa", "fwd_csa_out_rope_cos_il",
     "fwd_csa_out_rope_sin_signed", "fwd_csa_out_rope_swap_idx"),
    (*_HCA_BINDINGS, "gm_pipe_buffer_14", "attn_sink_hca", "fwd_hca_out_rope_cos_il",
     "fwd_hca_out_rope_sin_signed", "fwd_hca_out_rope_swap_idx"),
    (*_CSA_BINDINGS, "gm_pipe_buffer_17", "attn_sink_last", "fwd_csa_out_rope_cos_il",
     "fwd_csa_out_rope_sin_signed", "fwd_csa_out_rope_swap_idx"),
)
_PROJECTION_BINDINGS = (
    "o_packed group_a o_r_pad o_r_i8_pad act_scale_col group_b partial ext_s_oproj_reduce_window "
    "ext_s_oproj_reduce_signal post_row comb_row src dst wo_b_scale_2d"
).split()
_ROSTER_BINDINGS = ("hosted_table_196", "hosted_table_225", "hosted_table_254", "hosted_table_332")
_HEAD_BINDINGS = (
    ("head_base", "group_id"), ("head_base", "group_id"), ("head_base", "packed_group_id"),
    ("cmp_block_num", "head_base", "group_id"), ("head_base", "packed_group_id"),
)
_BANK_BINDINGS = ("lane", "expected", "lane_base")
_CONTEXT_BINDINGS = ("s_oproj_reduce_window_ctx", "s_oproj_reduce_signal_ctx")

# Per-template provenance of the reviewed argument views. A changed view,
# offset, root, or SSA identity requires reviewing the new launch contract.
_LAST_CSA_VIEW_SHA256 = "3e3737dfe8936e91c98957a27f90dcd20706d48a8c819c5f7952b64492e4a164"
_REVIEWED_VIEW_SHA256 = {
    False: (
        "13ac552c8f4b33a22c9bdb11a07c1d3c7f65590b0c0b4bc26f9a7f27dfa8984d",
        "895d6ccbb37350a80f8ebdbca37a5376b6bef59e83b6ae43b0d84065eddddfd3",
        "6ad111567d09e2a326a1289323160ef869bd4c0a43dfd141384170870a035eec",
        "4f4ca3d96a18f60d0f1a99c821e0b0b3f5d1d4f3c918cd7789bfe96277e0067e",
        _LAST_CSA_VIEW_SHA256,
    ),
    True: (
        "32ac6dbef1367a630be137e635a65ffd99a6b6064a95791cd549da88f2c65ad0",
        "64bb733db6d51d193cdf358e0bc91af63af66194b94417eb1d463a9f996875f1",
        "0f82531918654c2c198a5798f9877cab5a8f43cc7ee8d15996f2cc37ee8e1b58",
        "2ebd5f0bb74fc16be17276fc3070b5bfcab115c216ca005642d9bb6d0ba81334",
        _LAST_CSA_VIEW_SHA256,
    ),
}

_C4_ENTRIES = ("score_leaf_c4_cube", "score_leaf_c4_aiv", "score_leaf_c4_last_aiv")
_C4_SOURCE_KINDS = ("aic", "aiv", "aiv")
_NZ_CUBE_ENTRIES = (
    "qr_proj_matmul_2",
    "qproj_matmul_2",
    "idx_qr_proj_matmul",
    "idx_qr_proj_matmul_0",
    "proj_a_mm",
    "proj_b_mm",
)


@dataclass(frozen=True)
class AttentionTail:
    """Private ABI of one sync-start MIX launch."""

    family: str
    cube: str
    vector: str
    slots: tuple[tuple[str, str], ...]
    blocks: int = CUBE_BLOCKS
    require_sync_start: bool = True

    @property
    def arguments(self) -> tuple[str, ...]:
        """Return runtime argument kinds in positional order."""
        return tuple(kind for _, kind in self.slots)


@dataclass(frozen=True)
class LaunchOperand:
    """An ordered CoreTaskArgs operand and its resolved binding expression."""

    direction: str
    expression: str
    binding: str


@dataclass(frozen=True)
class AttentionLaunch:
    """Evidence captured from a single source-level MIX submission."""

    operands: tuple[LaunchOperand, ...]
    views_sha256: str


@dataclass(frozen=True)
class AttentionArguments:
    """Reviewed launch evidence bound to a role, allocation and chip source."""

    role: str
    aic_capacity: int
    aiv_capacity: int
    source_sha256: str
    launches: tuple[AttentionLaunch, ...]


def attention_tails(role: str) -> tuple[AttentionTail, ...]:
    """Return the five ordered dispatch templates for a compiled decode role."""
    if role not in _LAYOUT_ROLES:
        raise ValueError(f"Unsupported LowLat attention-tail role: {role!r}")
    echo = role in _ECHO_ROLES
    tails = []
    for ordinal, (family, attention, head_scalars, bank_scalars) in enumerate(_FAMILIES):
        tensors = attention + _PROJECTION_TENSORS
        if echo and family != "csa_last":
            tensors += (("hosted_roster", "no_dep"),)
        names = head_scalars + _PROJECTION_SCALARS + bank_scalars + _CONTEXT_SCALARS
        slots = tensors + tuple((name, "scalar") for name in names)
        cube, vector = f"attn_tail_{ordinal}_aic", f"attn_tail_{ordinal}_aiv"
        tails.append(AttentionTail(family, cube, vector, slots))
    return tuple(tails)


def validate_capacity(aic_capacity: int, aiv_capacity: int) -> None:
    """Check the available paired Cube and Vector allocation for sync-start."""
    if (type(aic_capacity) is not int or type(aiv_capacity) is not int
            or aic_capacity < CUBE_BLOCKS or aiv_capacity < VECTOR_LANES):
        raise ValueError(
            f"The attention tail requires 24 Cube and 48 Vector lanes, got {aic_capacity}/{aiv_capacity}"
        )


def _compact(expression: str) -> str:
    return re.sub(r"\s+", "", expression)


def _view_fingerprint(operands: tuple[LaunchOperand, ...], definitions: dict[str, list[tuple[int, str]]],
                      before: int) -> str:
    """Pin reaching writes to named views and their shape, offset and root inputs."""
    pending = [name for operand in operands for name in _IDENTIFIER.findall(operand.binding)]
    visited = set()
    relevant = {}
    while pending:
        name = pending.pop()
        if name in visited:
            continue
        visited.add(name)
        writes = [body for start, body in definitions.get(name, ()) if start < before]
        if writes:
            relevant[name] = writes
            pending.extend(word for body in writes for word in _IDENTIFIER.findall(body))
    evidence = [tuple(operand.binding for operand in operands), relevant]
    return sha256(json.dumps(evidence, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _read_launches(role: str, kernels: list[dict], source: str) -> tuple[AttentionLaunch, ...]:
    """Read the generated fixed-shape launch form and resolve its staged slots."""
    code = _CPP_COMMENT.sub(lambda match: match[0] if match[0].startswith('"') else "\n", source)
    fid_by_name = {row["name"]: row["func_id"] for row in kernels}
    definitions: dict[str, list[tuple[int, str]]] = {}
    for match in _BINDING_WRITE.finditer(code):
        # Retain identifier boundaries for the provenance walk.
        statement = re.sub(r"\s+", " ", match[0]).strip()
        definitions.setdefault(match["name"], []).append((match.start(), statement))

    launches = []
    previous = 0
    for tail in attention_tails(role):
        if tail.cube not in fid_by_name or tail.vector not in fid_by_name:
            raise ValueError(f"Missing LowLat {role}/{tail.family} registration")
        cube, vector = fid_by_name[tail.cube], fid_by_name[tail.vector]
        pattern = rf"\bMixedKernels\s+(\w+)\s*=\s*\{{\s*{cube},\s*{vector},\s*{vector}\s*\}};"
        matches = tuple(re.finditer(pattern, code))
        if len(matches) != 1 or matches[0].start() <= previous:
            raise ValueError(f"Expected one ordered LowLat {role}/{tail.family} launch")
        launch = matches[0]
        start = code.rfind("CoreTaskArgs ", previous, launch.start())
        params = re.match(r"CoreTaskArgs\s+(\w+)\s*;", code[start:launch.start()])
        if params is None:
            raise ValueError(f"Missing private arguments for {tail.family}")
        args = params[1]
        body = code[start:launch.start()]
        submit = rf"\s*rt_submit_task\(\s*{launch[1]}\s*,\s*{args}\s*\);"
        if re.match(submit, code[launch.end():]) is None:
            raise ValueError(f"LowLat {tail.family} launch uses another argument list")
        for method, expected in (("set_block_num", str(tail.blocks)), ("set_require_sync_start", "true")):
            values = re.findall(rf"\b{args}\.launch_spec\.{method}\s*\(\s*([^)]*?)\s*\)", body)
            if values != [expected]:
                raise ValueError(f"Invalid {method} for LowLat {tail.family}: {values}")

        staged = {}
        for write in _STAGED_ARG.finditer(code, previous, launch.start()):
            name = _compact(write[1])
            if name in staged:
                raise ValueError(f"LowLat {tail.family} rewrites staged slot {name}")
            staged[name] = _compact(write[2])
        # Anchor to complete statements so nested scalar casts remain intact.
        calls = re.findall(rf"^[ \t]*{args}\.add_(\w+)\s*\(([^;\n]+)\)\s*;", body, re.MULTILINE)
        if len(calls) != len(re.findall(rf"\b{args}\.add_\w+\s*\(", body)):
            raise ValueError(f"Unrecognized LowLat {tail.family} argument")
        operands = []
        for direction, expression in calls:
            expression = _compact(expression)
            operands.append(LaunchOperand(direction, expression, staged.get(expression, expression)))
        operands = tuple(operands)
        launches.append(AttentionLaunch(operands, _view_fingerprint(operands, definitions, launch.start())))
        previous = launch.end()
    return tuple(launches)


def _validate_arguments(role: str, proof: AttentionArguments, aic_capacity: int, aiv_capacity: int) -> None:
    validate_capacity(aic_capacity, aiv_capacity)
    if not isinstance(proof, AttentionArguments) or (
        proof.role, proof.aic_capacity, proof.aiv_capacity
    ) != (role, aic_capacity, aiv_capacity):
        raise ValueError(f"LowLat {role} requires named launch evidence for the actual allocation")
    tails = attention_tails(role)
    if len(proof.launches) != len(tails):
        raise ValueError(f"LowLat {role} requires five reviewed attention launches")

    echo = role in _ECHO_ROLES
    for index, (tail, launch) in enumerate(zip(tails, proof.launches, strict=True)):
        roots = (*_ATTENTION_BINDINGS[index], *_PROJECTION_BINDINGS)
        if echo and index < len(_ROSTER_BINDINGS):
            roots += (_ROSTER_BINDINGS[index],)
        roots += (*_HEAD_BINDINGS[index], "row_base_o", "my_row")
        if index in (2, 3):
            roots += _BANK_BINDINGS
        roots += _CONTEXT_BINDINGS
        if len(launch.operands) != len(tail.slots):
            raise ValueError(f"LowLat {tail.family} operand count differs")
        tensor = scalar = 0
        for (slot, direction), root, operand in zip(tail.slots, roots, launch.operands, strict=True):
            binding = operand.binding
            if direction == "scalar":
                expression = f"attn_scalars[{scalar}]"
                scalar += 1
                cast = re.fullmatch(r"static_cast<uint64_t>\((\w+)\)", binding)
                binding = cast[1] if cast else ""
            elif direction == "no_dep":
                expression = root
            else:
                expression = f"attn_tensors[{tensor}]"
                tensor += 1
            if (operand.direction, operand.expression, _SSA_SUFFIX.sub("", binding)) != (direction, expression, root):
                raise ValueError(
                    f"LowLat {tail.family} slot {slot} expects {direction}({expression}) bound to {root}, got "
                    f"{operand.direction}({operand.expression}) bound to {operand.binding}"
                )
        if launch.views_sha256 != _REVIEWED_VIEW_SHA256[echo][index]:
            raise ValueError(f"LowLat {tail.family} argument views differ: {launch.views_sha256}")


def validate_launches(role: str, kernels: list[dict], source: str, *,
                      aic_capacity: int, aiv_capacity: int) -> AttentionArguments:
    """Validate the complete ordered source ABI against the reviewed launch."""
    validate_capacity(aic_capacity, aiv_capacity)
    proof = AttentionArguments(
        role, aic_capacity, aiv_capacity, sha256(source.encode()).hexdigest(), _read_launches(role, kernels, source),
    )
    _validate_arguments(role, proof, aic_capacity, aiv_capacity)
    return proof


def _source(path: Path, inputs: dict[Path, str], active: tuple[Path, ...] = (),
            units: tuple[str, ...] = ()) -> str:
    """Expand and record the same model-local include graph."""
    path = path.resolve()
    if not path.is_relative_to(_NATIVE.resolve()):
        raise ValueError(f"LowLat native include leaves source tree: {path.name}")
    if path in active:
        raise ValueError(f"LowLat native include cycle at {path.name}")
    text = path.read_text(encoding="utf-8")
    inputs[path] = text
    if units:
        text = select_units(text, units)

    def include(match):
        child = path.parent / match[1]
        if match[1] in _SDK_HEADERS and not child.is_file():
            return match[0]
        return _source(child, inputs, (*active, path))

    return _QUOTED_INCLUDE.sub(include, text)


_CUBE_PHASES = (
    ("qk_swa_cube", "a_swa_cube", "b_swa_cube", "entry_swa_cube"),
    ("qk_swa_cube", "a_swa_cube", "b_swa_cube", "entry_swa_cube"),
    ("qk_csa_cube_body", "qk_csa_cube", "a_csa_cube_body", "a_csa_cube", "b_csa_cube", "entry_csa_cube"),
    ("qk_hca_cube", "a_hca_cube", "b_hca_cube", "entry_csa_cube"),
    ("qk_csa_cube_body", "qk_csa_last_cube", "a_csa_cube_body", "a_csa_last_cube", "b_csa_cube", "entry_csa_cube"),
)
_VECTOR_PHASES = (
    ("qk_swa_vector", "merge_swa_vector", "pad_swa_vector", "quant_swa_vector",
     "exchange_swa_vector", "hosted_sdma_swa_vector", "entry_swa_vector"),
    ("qk_swa_vector", "merge_swa_vector", "pad_swa_vector", "quant_swa_vector",
     "exchange_swa_first_vector", "hosted_sdma_swa_vector", "entry_swa_vector"),
    ("qk_csa_vector_body", "qk_csa_vector", "merge_csa_vector_body", "merge_csa_vector", "pad_csa_vector", "quant_csa_vector",
     "exchange_csa_vector", "hosted_sdma_swa_vector", "entry_csa_vector"),
    ("qk_hca_vector", "merge_hca_vector", "pad_hca_vector", "quant_hca_vector",
     "exchange_hca_vector", "hosted_sdma_swa_vector", "entry_hca_vector"),
    ("qk_csa_vector_body", "qk_csa_last_vector", "merge_csa_vector_body", "merge_csa_last_vector", "pad_csa_vector", "quant_csa_vector",
     "exchange_csa_last_vector", "entry_csa_last_vector"),
)


def _tail_source(ordinal: int, core: str, inputs: dict[Path, str]) -> str:
    if core == "aic":
        units = ("preamble_swa_cube", *_CUBE_PHASES[ordinal])
        return _source(_ROOT / "attention_cube.hpp", inputs, units=units)
    preamble = _source(_ROOT / "attention_vector.hpp", inputs, units=("preamble_swa_vector",))
    transport = _source(_NATIVE / "rsag_v3_transport.hpp", inputs)
    phases = _source(_ROOT / "attention_vector.hpp", inputs, units=_VECTOR_PHASES[ordinal])
    return preamble + transport + phases


def assemble_sources(
    role: str, *, attention_layout: str, launch_arguments: AttentionArguments,
    aic_capacity: int, aiv_capacity: int,
) -> dict[str, str]:
    """Return compiler-ready kernel sources after validating all five MIX calls.

    The caller owns dispatch registration, scratch views and generated FIDs.
    Keys match the usual kernels/{aic,aiv}/name.cpp paths in a generated leaf.
    """
    if attention_layout != STATIC_ATTENTION_LAYOUT:
        raise ValueError("The attention tail requires the five contiguous-NZ roots")
    _validate_arguments(role, launch_arguments, aic_capacity, aiv_capacity)
    tails = attention_tails(role)

    files = {}
    for ordinal, tail in enumerate(tails):
        for core, name in zip(_CORES, (tail.cube, tail.vector), strict=True):
            files[f"kernels/{core}/{name}.cpp"] = attention_tail_source(role, ordinal, core)
    return files


def attention_tail_source(role: str, ordinal: int, core: str) -> str:
    """Select the device template for a semantically bound generated launch."""
    if not 0 <= ordinal < len(attention_tails(role)) or core not in _CORES:
        raise ValueError("Unsupported MK2 device template")
    echo = int(role in _ECHO_ROLES)
    return f"#define LOWLAT_MK2_ECHO {echo}\n" + _tail_source(ordinal, core, {})


def score_c4_sources() -> dict[str, str]:
    """Return the HARD fused Score/TopK/C4 sources for the direct-norm path."""
    return {
        f"kernels/{kind}/{name}.cpp": _source(_ROOT / "score_c4.hpp", {}, units=(name,))
        for kind, name in zip(_C4_SOURCE_KINDS, _C4_ENTRIES, strict=True)
    }


def static_attention_sources(attention_layout: str) -> dict[str, str]:
    """Return the six Cube projections for the frozen five-root layout."""
    if attention_layout != STATIC_ATTENTION_LAYOUT:
        raise ValueError("The static projections require the five contiguous-NZ roots")
    return {
        f"kernels/aic/{name}.cpp": _source(_ROOT / "static_nz.hpp", {}, units=(name,))
        for name in _NZ_CUBE_ENTRIES
    }


def fingerprint() -> str:
    """Key builds by the selector and all transitive model-local includes."""
    digest = sha256(Path(__file__).read_bytes())
    inputs: dict[Path, str] = {}
    for ordinal in range(len(_FAMILIES)):
        for core in _CORES:
            _tail_source(ordinal, core, inputs)
    _source(_ROOT / "score_c4.hpp", inputs, units=_C4_ENTRIES)
    _source(_ROOT / "static_nz.hpp", inputs, units=_NZ_CUBE_ENTRIES)
    for path, text in sorted(inputs.items()):
        digest.update(str(path.relative_to(_NATIVE.resolve())).encode() + b"\0")
        digest.update(sha256(text.encode()).digest())
    return digest.hexdigest()


def select_sources(
    files: dict[str, str], *, role: str, attention_layout: str,
    launch_arguments: AttentionArguments, expected_fingerprint: str,
    aic_capacity: int, aiv_capacity: int,
) -> dict[str, str]:
    """Select sources in the generated decode leaf after launch registration."""
    if fingerprint() != expected_fingerprint:
        raise ValueError("LowLat attention source fingerprint differs from this build")
    kernels = assemble_sources(
        role, attention_layout=attention_layout, launch_arguments=launch_arguments,
        aic_capacity=aic_capacity, aiv_capacity=aiv_capacity,
    )
    orchestration = files.get("orchestration/l2_full_cycles.cpp")
    if orchestration is None or sha256(orchestration.encode()).hexdigest() != launch_arguments.source_sha256:
        raise ValueError("LowLat launch evidence does not match the selected chip source")
    kernels.update(score_c4_sources())
    kernels.update(static_attention_sources(attention_layout))
    missing = kernels.keys() - files.keys()
    if missing:
        raise ValueError(f"Missing LowLat attention registrations: {sorted(missing)}")
    selected = {**files, **kernels}
    selected["report/native-attention-source-selection.json"] = json.dumps(
        {
            "role": role,
            "attention_layout": attention_layout,
            "source_sha256": expected_fingerprint,
            "chip_source_sha256": launch_arguments.source_sha256,
            "aic_capacity": aic_capacity,
            "aiv_capacity": aiv_capacity,
            "kernels": {name: sha256(source.encode()).hexdigest() for name, source in sorted(kernels.items())},
            "old_binaries_loaded": OLD_BINARIES_LOADED,
            "native_build": "REQUIRED",
        },
        indent=2,
    ) + "\n"
    return selected
