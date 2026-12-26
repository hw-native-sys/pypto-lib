# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Lightweight serving capabilities owned by DeepSeek-V4.1-Flash LowLat kernels.

This manifest is importable without PyPTO and exposes kernel-owned topology,
KV/index cache geometry, recurrent ``state_meta`` / ``state_tokens`` ABI
offsets, proposal format tags, and replay checkpoint pool names.  Runtime
execution, prefill bridging, checkpoint storage, and weight packing live
outside this module.
"""

from __future__ import annotations

from dataclasses import dataclass

SUPPORTED_TP_SIZES: tuple[int, ...] = (2, 4, 8)
SUPPORTED_SPEC_TOKENS: tuple[int, ...] = (5, 7)
DEFAULT_SPEC_TOKENS: int = 5
SUPPORTED_ROUTED_LAYOUTS: tuple[str, ...] = ("native", "nz")

VOCAB_SIZE: int = 129280
DECODE_BATCH_SIZE: int = 1
DRAFT_LAYERS: int = 3

WINDOW_PAGE_ROWS: int = 128
WINDOW_ROW_BYTES: int = 544
ORDINARY_WINDOW_ROW_BYTES: int = 528
C2A_PAGE_ROWS: int = 64
C2A_ROW_BYTES: int = 320
ORDINARY_C2A_ROW_BYTES: int = 288
C1A_PAGE_ROWS: int = 128
INDEX_PAGE_ROWS: int = 64
INDEX_ROW_BYTES: int = 64
INDEX_SCALE_BYTES: int = 4

# Authoritative recurrent state_meta / state_tokens ABI offsets (mirrors decode_metadata.py).
STATE_VALID: int = 0
STATE_GENERATION: int = 1
STATE_ANCHOR: int = 2
STATE_COMMITTED: int = 3
STATE_DRAFT_COUNT: int = 4
STATE_LIMIT: int = 5
STATE_PROPOSAL_FORMAT: int = 6
STATE_ENGRAM_HISTORY_START: int = 7
STATE_ENGRAM_HISTORY_WIDTH: int = 3
STATE_META_WIDTH: int = STATE_ENGRAM_HISTORY_START + STATE_ENGRAM_HISTORY_WIDTH
PROPOSAL_DENSE: int = 0
PROPOSAL_POINT_MASS: int = 0x44535001
STATE_PROPOSAL_START: int = 16
# Default K=5 state_tokens width; see contract.state_token_width for a configured profile.
STATE_TOKEN_WIDTH: int = DEFAULT_SPEC_TOKENS + 1

CHECKPOINT_POOLS: tuple[str, ...] = (
    "target_attention_cache",
    "index_cache",
    "index_scale_cache",
    "rolling_recurrent_state",
    "draft_state",
    "markov_proposal_state",
    "engram_history",
    "state_format_tag",
    "cache_epoch",
)


def _require_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {value!r}")
    return value


@dataclass(frozen=True)
class DeepSeekV41FlashLowLatServingContract:
    """Kernel limits, cache layout, and state ABI consumed by serving runtimes."""

    schema_version: str
    tp_size: int
    decode_batch_size: int
    decode_seq: int
    supported_spec_tokens: tuple[int, ...]
    default_spec_tokens: int
    routed_layout: str
    draft_layers: int
    vocab_size: int
    window_page_rows: int
    window_row_bytes: int
    ordinary_window_row_bytes: int
    c2a_page_rows: int
    c2a_row_bytes: int
    ordinary_c2a_row_bytes: int
    c1a_page_rows: int
    index_page_rows: int
    index_row_bytes: int
    index_scale_bytes: int
    requires_explicit_prefill_bridge: bool
    state_valid_offset: int
    state_generation_offset: int
    state_anchor_offset: int
    state_committed_offset: int
    state_draft_count_offset: int
    state_limit_offset: int
    state_proposal_format_offset: int
    proposal_dense_tag: int
    proposal_point_mass_tag: int
    state_engram_history_start: int
    state_engram_history_width: int
    state_proposal_start: int
    state_token_width: int
    checkpoint_pools: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.schema_version != "1":
            raise ValueError(f"unsupported schema_version: {self.schema_version!r}")
        _require_int(self.tp_size, "tp_size")
        if self.tp_size not in SUPPORTED_TP_SIZES:
            raise ValueError(f"tp_size must be one of {SUPPORTED_TP_SIZES}, got {self.tp_size}")
        _require_int(self.decode_batch_size, "decode_batch_size")
        if self.decode_batch_size != DECODE_BATCH_SIZE:
            raise ValueError(f"decode_batch_size must be {DECODE_BATCH_SIZE}, got {self.decode_batch_size}")
        if self.routed_layout not in SUPPORTED_ROUTED_LAYOUTS:
            raise ValueError(
                f"routed_layout must be one of {SUPPORTED_ROUTED_LAYOUTS}, got {self.routed_layout!r}"
            )
        if self.routed_layout == "nz" and self.tp_size != 8:
            raise ValueError("routed_layout='nz' requires tp_size=8")
        if not isinstance(self.requires_explicit_prefill_bridge, bool):
            raise TypeError(
                "requires_explicit_prefill_bridge must be a bool, "
                f"got {self.requires_explicit_prefill_bridge!r}"
            )
        if not isinstance(self.supported_spec_tokens, tuple) or not self.supported_spec_tokens or any(
            isinstance(k, bool) or not isinstance(k, int) or k not in SUPPORTED_SPEC_TOKENS
            for k in self.supported_spec_tokens
        ):
            raise ValueError(
                f"supported_spec_tokens must be a non-empty subset of {SUPPORTED_SPEC_TOKENS}, "
                f"got {self.supported_spec_tokens!r}"
            )
        if len(set(self.supported_spec_tokens)) != len(self.supported_spec_tokens):
            raise ValueError(
                f"supported_spec_tokens must not contain duplicates: {self.supported_spec_tokens!r}"
            )
        if 7 in self.supported_spec_tokens and self.tp_size != 8:
            raise ValueError("spec_tokens=7 requires tp_size=8")
        _require_int(self.default_spec_tokens, "default_spec_tokens")
        if self.default_spec_tokens not in self.supported_spec_tokens:
            raise ValueError(
                f"default_spec_tokens={self.default_spec_tokens} not in {self.supported_spec_tokens}"
            )
        _require_int(self.decode_seq, "decode_seq")
        if self.decode_seq - 1 not in self.supported_spec_tokens:
            raise ValueError(
                f"decode_seq={self.decode_seq} must equal spec_tokens + 1 "
                f"for one of {self.supported_spec_tokens}"
            )
        _require_int(self.state_token_width, "state_token_width")
        if self.state_token_width != self.decode_seq:
            raise ValueError(
                f"state_token_width ({self.state_token_width}) must equal decode_seq ({self.decode_seq})"
            )
        for name in (
            "draft_layers",
            "vocab_size",
            "window_page_rows",
            "window_row_bytes",
            "ordinary_window_row_bytes",
            "c2a_page_rows",
            "c2a_row_bytes",
            "ordinary_c2a_row_bytes",
            "c1a_page_rows",
            "index_page_rows",
            "index_row_bytes",
            "index_scale_bytes",
            "state_engram_history_width",
        ):
            val = _require_int(getattr(self, name), name)
            if val <= 0:
                raise ValueError(f"{name} must be positive, got {val}")
        header_offsets = (
            self.state_valid_offset,
            self.state_generation_offset,
            self.state_anchor_offset,
            self.state_committed_offset,
            self.state_draft_count_offset,
            self.state_limit_offset,
            self.state_proposal_format_offset,
        )
        for offset in (*header_offsets, self.state_engram_history_start, self.state_proposal_start):
            _require_int(offset, "state_meta offset")
            if offset < 0:
                raise ValueError(f"state_meta offsets must be non-negative, got {offset}")
        if len(set(header_offsets)) != len(header_offsets):
            raise ValueError("state_meta scalar offsets must be distinct")
        history_end = self.state_engram_history_start + self.state_engram_history_width
        if any(self.state_engram_history_start <= offset < history_end for offset in header_offsets):
            raise ValueError("state_meta scalar offsets must not overlap engram history")
        if self.state_proposal_start < history_end or any(
            offset >= self.state_proposal_start for offset in header_offsets
        ):
            raise ValueError("state_proposal_start must follow state_meta header and engram history")
        _require_int(self.proposal_dense_tag, "proposal_dense_tag")
        _require_int(self.proposal_point_mass_tag, "proposal_point_mass_tag")
        if self.proposal_dense_tag == self.proposal_point_mass_tag:
            raise ValueError("proposal_dense_tag and proposal_point_mass_tag must differ")
        if not isinstance(self.checkpoint_pools, tuple) or not self.checkpoint_pools or any(
            not isinstance(pool, str) or not pool for pool in self.checkpoint_pools
        ):
            raise ValueError("checkpoint_pools must be a non-empty tuple of non-empty names")
        if len(set(self.checkpoint_pools)) != len(self.checkpoint_pools):
            raise ValueError("checkpoint_pools must not contain duplicate names")

    def validate_spec_tokens(self, spec_tokens: int) -> int:
        """Validate one speculative draft width against this contract's topology."""
        width = _require_int(spec_tokens, "spec_tokens")
        if width not in self.supported_spec_tokens:
            raise ValueError(
                f"spec_tokens must be one of {self.supported_spec_tokens} for TP{self.tp_size}, got {width}"
            )
        return width

    def validate_cache_row_bytes(
        self,
        window_row_bytes: int,
        c2a_row_bytes: int,
        index_row_bytes: int | None = None,
        index_scale_bytes: int | None = None,
    ) -> None:
        """Verify cache row widths match LowLat kernels rather than unbridged prefill."""
        win = _require_int(window_row_bytes, "window_row_bytes")
        c2a = _require_int(c2a_row_bytes, "c2a_row_bytes")
        if win != self.window_row_bytes:
            hint = (
                " (ordinary prefill layout requires explicit serving bridge)"
                if win == self.ordinary_window_row_bytes
                else ""
            )
            raise ValueError(f"window_row_bytes must be {self.window_row_bytes}, got {win}{hint}")
        if c2a != self.c2a_row_bytes:
            hint = (
                " (ordinary prefill layout requires explicit serving bridge)"
                if c2a == self.ordinary_c2a_row_bytes
                else ""
            )
            raise ValueError(f"c2a_row_bytes must be {self.c2a_row_bytes}, got {c2a}{hint}")
        if index_row_bytes is not None:
            idx = _require_int(index_row_bytes, "index_row_bytes")
            if idx != self.index_row_bytes:
                raise ValueError(f"index_row_bytes must be {self.index_row_bytes}, got {idx}")
        if index_scale_bytes is not None:
            scale = _require_int(index_scale_bytes, "index_scale_bytes")
            if scale != self.index_scale_bytes:
                raise ValueError(f"index_scale_bytes must be {self.index_scale_bytes}, got {scale}")

    def validate_proposal_format_tag(self, format_tag: int) -> int:
        """Accept only dense (0) or compact greedy point-mass proposal tags."""
        tag = _require_int(format_tag, "proposal format tag")
        if tag not in (self.proposal_dense_tag, self.proposal_point_mass_tag):
            raise ValueError(
                f"unknown proposal format tag {tag:#x}; expected {self.proposal_dense_tag:#x} "
                f"or {self.proposal_point_mass_tag:#x}"
            )
        return tag

    def state_meta_width_for_spec_tokens(self, spec_tokens: int) -> int:
        """Return the full INT32 width of ``state_meta`` for one draft width."""
        width = self.validate_spec_tokens(spec_tokens)
        return self.state_proposal_start + width * self.vocab_size

    def state_token_width_for_spec_tokens(self, spec_tokens: int) -> int:
        """Return the INT64 width of ``state_tokens`` (anchor + drafts) for one draft width."""
        return self.validate_spec_tokens(spec_tokens) + 1


def make_serving_contract(
    tp_size: int = 8,
    spec_tokens: int = DEFAULT_SPEC_TOKENS,
    routed_layout: str = "native",
) -> DeepSeekV41FlashLowLatServingContract:
    """Build the immutable serving capability contract for one LowLat profile."""
    tp = _require_int(tp_size, "tp_size")
    k = _require_int(spec_tokens, "spec_tokens")
    if tp not in SUPPORTED_TP_SIZES:
        raise ValueError(f"tp_size must be one of {SUPPORTED_TP_SIZES}, got {tp}")
    supported_k: tuple[int, ...] = SUPPORTED_SPEC_TOKENS if tp == 8 else (DEFAULT_SPEC_TOKENS,)
    if k not in supported_k:
        raise ValueError(f"spec_tokens must be one of {supported_k} for TP{tp}, got {k}")
    decode_seq = k + 1
    return DeepSeekV41FlashLowLatServingContract(
        schema_version="1",
        tp_size=tp,
        decode_batch_size=DECODE_BATCH_SIZE,
        decode_seq=decode_seq,
        supported_spec_tokens=supported_k,
        default_spec_tokens=DEFAULT_SPEC_TOKENS,
        routed_layout=routed_layout,
        draft_layers=DRAFT_LAYERS,
        vocab_size=VOCAB_SIZE,
        window_page_rows=WINDOW_PAGE_ROWS,
        window_row_bytes=WINDOW_ROW_BYTES,
        ordinary_window_row_bytes=ORDINARY_WINDOW_ROW_BYTES,
        c2a_page_rows=C2A_PAGE_ROWS,
        c2a_row_bytes=C2A_ROW_BYTES,
        ordinary_c2a_row_bytes=ORDINARY_C2A_ROW_BYTES,
        c1a_page_rows=C1A_PAGE_ROWS,
        index_page_rows=INDEX_PAGE_ROWS,
        index_row_bytes=INDEX_ROW_BYTES,
        index_scale_bytes=INDEX_SCALE_BYTES,
        requires_explicit_prefill_bridge=True,
        state_valid_offset=STATE_VALID,
        state_generation_offset=STATE_GENERATION,
        state_anchor_offset=STATE_ANCHOR,
        state_committed_offset=STATE_COMMITTED,
        state_draft_count_offset=STATE_DRAFT_COUNT,
        state_limit_offset=STATE_LIMIT,
        state_proposal_format_offset=STATE_PROPOSAL_FORMAT,
        proposal_dense_tag=PROPOSAL_DENSE,
        proposal_point_mass_tag=PROPOSAL_POINT_MASS,
        state_engram_history_start=STATE_ENGRAM_HISTORY_START,
        state_engram_history_width=STATE_ENGRAM_HISTORY_WIDTH,
        state_proposal_start=STATE_PROPOSAL_START,
        state_token_width=decode_seq,
        checkpoint_pools=CHECKPOINT_POOLS,
    )


DEEPSEEK_V4_1_FLASH_LOWLAT_SERVING_CONTRACT = make_serving_contract()
