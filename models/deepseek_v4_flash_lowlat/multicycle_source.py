# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Native parent profiles, bank geometry and source assembly for LowLat.

The builder keeps the public parameter list and passes the profile's policy
in the existing private depth scalar. Each rank submits one cycle with
separate output and scratch indices, then retires it through the shared
multicycle header. The host appends the carry argument before private scalars.
"""

from dataclasses import dataclass
from hashlib import sha256
import json

from . import wave_f_source
from .config import DEFAULT_MAX_SEQ_LEN as MAX_SEQ_LEN
from .resident_layouts import DRAFTER_MAIN_LAYOUT
from .resident_layouts import DRAFTER_MAIN_SHAPE as MAIN_PROJECTION_SHAPE

VERIFY_WIDTH = 6
DRAFT_STEPS = 2
RANKS = 8
SCRATCH_BANKS = 2
EOS_POLICY_BIT = 1 << 8


@dataclass(frozen=True)
class Profile:
    arity: int
    depth: int = 0
    eos: bool = False

    @property
    def policy(self):
        """Encode the depth and EOS mode in the existing private scalar."""
        return self.depth | (EOS_POLICY_BIT if self.eos else 0)


PROFILES = {
    "single": Profile(81),
    "prefill": Profile(97),
    "one": Profile(153, 1),
    "two": Profile(153, 2),
    "eight": Profile(153, 8),
    "eight-eos": Profile(153, 8, eos=True),
}

# Digest the ordered public names without compiler SSA suffixes.
_SINGLE_ORDER = "eae3cd0b9ae0c817d9c94d5994fcb4db5564a4bd5e4b4ca05076a0fbf6f52c1b"
_PREFILL_ORDER = "518545f89ead63a823f750f6e2a838821ca229c7c10e0759f1b24cc3c6165332"
_CYCLE_ORDER = "a9a266d0fffb78a8ff7a766f17597e57611a79a18a63fd3c91e2c93193c93179"

# Release signatures include the public name, shape, dtype, direction and layout at each slot.
_SHORT_PARENT_ABI = "2349c84767517eb517f30bbd9b57c7c3915e4ac29e955490bef19e954558e89b"
_EIGHT_PARENT_ABI = "9ae56ca672ccdc360633be99311f92bc17e9fa7a7e8f19f531c095fa7793d7d5"
_RELEASE_ABI = {
    "single": "316b399eae630c6614c7431c395d9c765618df162acdf1347660dd7922e9b031",
    "prefill": "7780bffdfea20ee1b2fd895010d32efe5494ebc4a78a92327b251ca7c848b58f",
    "one": _SHORT_PARENT_ABI,
    "two": _SHORT_PARENT_ABI,
    "eight": _EIGHT_PARENT_ABI,
    "eight-eos": _EIGHT_PARENT_ABI,
}

SCRATCH_SHAPES = {
    "s_request_state": (RANKS, 4),
    "s_sampled_ids": (RANKS, SCRATCH_BANKS, VERIFY_WIDTH, RANKS),
    "s_dspark_target_hidden_out": (RANKS, SCRATCH_BANKS, VERIFY_WIDTH, 12288),
    "m_draft_token_ids": (RANKS, SCRATCH_BANKS, 1, VERIFY_WIDTH - 1),
    "m_confidence_probs": (RANKS, SCRATCH_BANKS, 1, VERIFY_WIDTH - 1),
}


def output_shapes(role: str) -> dict[str, tuple[int, ...]]:
    """Only control and emitted rows grow with the parent depth."""
    profile = PROFILES[role]
    if not profile.depth:
        return {}
    rows = max(SCRATCH_BANKS, profile.depth)
    return {
        "s_control": (RANKS, rows, 16),
        "s_emitted": (RANKS, rows, VERIFY_WIDTH),
    }


def validate_signature(role, params, max_seq_len):
    """Check the public capacity and the v24 streaming tensor contracts."""
    profile = PROFILES[role]
    if len(params) != profile.arity or max_seq_len != MAX_SEQ_LEN:
        raise ValueError(f"{role} requires {profile.arity} arguments and {MAX_SEQ_LEN} positions")
    # Generated names end with the SSA suffix. The parameter order is unchanged.
    names = tuple(arg["name"].split("__ssa_")[0] for arg in params)
    expected_order = _CYCLE_ORDER if profile.depth else (_PREFILL_ORDER if role == "prefill" else _SINGLE_ORDER)
    if len(set(names)) != len(names) or sha256("\0".join(names).encode()).hexdigest() != expected_order:
        raise ValueError(f"{role} public parameter order differs from the LowLat ABI")
    ordered = [(name, arg["shape"], arg["dtype"], arg["direction"], arg.get("layout"))
               for name, arg in zip(names, params, strict=True)]
    if sha256(json.dumps(ordered, separators=(",", ":")).encode()).hexdigest() != _RELEASE_ABI[role]:
        raise ValueError(f"{role} public parameter shape, dtype, direction or layout differs from the LowLat ABI")
    specs = dict(zip(names, params, strict=True))

    def check(name, shape, dtype, direction):
        actual = specs.get(name)
        if actual is None or (tuple(actual["shape"]), actual["dtype"], actual["direction"]) != (
            shape, dtype, direction,
        ):
            raise ValueError(f"{role} argument {name} requires {shape}, {dtype}, {direction}, got {actual}")

    if role == "prefill":
        check("ori_block_table", (RANKS, -1, max_seq_len // 32), "int32", "In")
        check("hca_compress_state_block_table", (RANKS, -1, max_seq_len // 8), "int32", "In")
        check("csa_compress_state_block_table", (RANKS, -1, max_seq_len // 2), "int32", "In")
        check("csa_inner_compress_state_block_table", (RANKS, -1, max_seq_len // 2), "int32", "In")
        return

    prefix = "s_" if profile.depth else ""
    for name in ("freqs_cos", "freqs_sin"):
        check(prefix + name, (RANKS, 2, max_seq_len, 64), "bfloat16", "In")
    for name in ("block_table", "hca_cmp_block_table", "csa_cmp_block_table", "idx_block_table"):
        check(prefix + name, (RANKS, 1, max_seq_len // 128), "int32", "In")
    for name, block in (
        ("hca_compress_state_block_table", 8),
        ("csa_compress_state_block_table", 4),
        ("csa_inner_compress_state_block_table", 4),
    ):
        check(prefix + name, (RANKS, 1, max_seq_len // block), "int32", "In")
    if profile.depth:
        check("s_request_state", SCRATCH_SHAPES["s_request_state"], "int64", "InOut")
        check("s_sampled_ids", SCRATCH_SHAPES["s_sampled_ids"], "int32", "Out")
        check("s_dspark_target_hidden_out", SCRATCH_SHAPES["s_dspark_target_hidden_out"], "bfloat16", "Out")
        check("m_draft_token_ids", SCRATCH_SHAPES["m_draft_token_ids"], "int32", "Out")
        check("m_confidence_probs", SCRATCH_SHAPES["m_confidence_probs"], "fp32", "Out")
        for name, shape in output_shapes(role).items():
            check(name, shape, "int64", "Out")
        check("d_main_proj_weight", (RANKS, *MAIN_PROJECTION_SHAPE), "bfloat16", "In")
        check("d_wkv", (RANKS, 12288, 512), "bfloat16", "In")
        if specs["d_wkv"].get("layout") != "ND":
            raise ValueError(f"{role} requires ND Drafter KV")


def native_sources(
    role: str, *, drafter_main_layout: str = DRAFTER_MAIN_LAYOUT,
    aic_capacity: int = 24, aiv_capacity: int = 48, expected_fingerprint: str | None = None,
) -> dict[str, str]:
    """Build the source overlay for a TP8 role. The caller registers and dispatches it."""
    profile = PROFILES[role]
    if not profile.depth:
        return {}
    if drafter_main_layout != DRAFTER_MAIN_LAYOUT:
        raise ValueError(f"Wave F requires {DRAFTER_MAIN_LAYOUT} for Drafter main projection")
    if aic_capacity < 24 or aiv_capacity < 48:
        raise ValueError("The native LowLat parent requires 24 Cube and 48 Vector lanes")
    if expected_fingerprint is not None and expected_fingerprint != wave_f_source.fingerprint(eos=profile.eos):
        raise ValueError("Wave F sources differ from the requested build fingerprint")
    return wave_f_source.sources(eos=profile.eos)
