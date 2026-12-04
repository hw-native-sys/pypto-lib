# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Batch-one verify geometry and rank-local weight shapes."""

import os
from dataclasses import dataclass

from models.deepseek_v4_1_flash_lowlat.config import (
    D, DSPARK_MAX_ROUTES, DSPARK_ROUTE_TOPK, DSPARK_ROUTED_EXPERTS, DSPARK_SPEC_TOKENS,
    EXPERTS, HEADS, INTER, O_GROUPS, ROUTE_TOPK, VOCAB, WINDOW,
)

TP_CHOICES = (1, 2, 4, 8)
VERIFY_ROWS = (1, 6)
M_TILE = 16
MX_GROUP = 32
MX_K_ALIGNMENT = 64
E8M0_ONE = 0x7F
MAX_ROUTES = max(VERIFY_ROWS) * ROUTE_TOPK
WINDOW_UNION = WINDOW + max(VERIFY_ROWS) - 1
MOE_LAYOUTS = {"tp": 1, "ep4tp2": 4, "ep8": 8}
MOE_LAYOUT = os.environ.get("DSPARK_MOE_LAYOUT", "tp")
if MOE_LAYOUT not in MOE_LAYOUTS:
    raise ValueError(f"unsupported DSPARK_MOE_LAYOUT {MOE_LAYOUT!r}")
MOE_EXPERT_GROUPS = MOE_LAYOUTS[MOE_LAYOUT]
# Physical stride of one rank's signal row.
SIGNAL_WORDS = 32


@dataclass(frozen=True)
class DecodeShape:
    """Active rows and tensor-parallel ownership for a single request."""

    tp: int = 8
    rows: int = 6

    def __post_init__(self):
        if self.tp not in TP_CHOICES or self.rows not in (*VERIFY_ROWS, DSPARK_SPEC_TOKENS):
            raise ValueError(f"unsupported TP/decode width: {self.tp}/{self.rows}")
        if MOE_EXPERT_GROUPS > 1 and self.tp != 8:
            raise ValueError(f"{MOE_LAYOUT} requires eight ranks")

    @property
    def experts_count(self):
        return DSPARK_ROUTED_EXPERTS if self.rows == DSPARK_SPEC_TOKENS else EXPERTS

    @property
    def route_topk(self):
        return DSPARK_ROUTE_TOPK if self.rows == DSPARK_SPEC_TOKENS else ROUTE_TOPK

    @property
    def max_routes(self):
        return DSPARK_MAX_ROUTES if self.rows == DSPARK_SPEC_TOKENS else MAX_ROUTES

    @property
    def local_h(self):
        return HEADS // self.tp

    @property
    def local_o_groups(self):
        return O_GROUPS // self.tp

    @property
    def local_d(self):
        return D // self.tp

    @property
    def vocab(self):
        return VOCAB // self.tp

    @property
    def inter_valid(self):
        return INTER // self.tp

    @property
    def inter_pad(self):
        return ((self.inter_valid + MX_K_ALIGNMENT - 1) // MX_K_ALIGNMENT) * MX_K_ALIGNMENT

    @property
    def routed_experts(self):
        return (self.experts_count + MOE_EXPERT_GROUPS - 1) // MOE_EXPERT_GROUPS

    @property
    def routed_inter_valid(self):
        return self.inter_valid * MOE_EXPERT_GROUPS

    @property
    def routed_inter_pad(self):
        return ((self.routed_inter_valid + MX_K_ALIGNMENT - 1) // MX_K_ALIGNMENT) * MX_K_ALIGNMENT


def layer_mode(layer_id):
    from models.deepseek_v4_1_flash_lowlat.config import COMPRESS_RATIOS, INDEX_SOURCE_LAYERS, KV_SOURCE_LAYERS

    if not 0 <= layer_id < len(COMPRESS_RATIOS):
        raise ValueError(f"invalid target layer {layer_id}")
    ratio = COMPRESS_RATIOS[layer_id]
    if ratio == 0:
        return "swa"
    if layer_id in KV_SOURCE_LAYERS:
        return "c2a_full" if ratio == 2 else "c1a_full"
    if layer_id in INDEX_SOURCE_LAYERS:
        return "c1a_reindex"
    return "c2a_reuse" if ratio == 2 else "c1a_reuse"


def cache_owners(layer_id):
    """Return the compressed KV and top-k owners for a target layer."""
    from models.deepseek_v4_1_flash_lowlat.config import INDEX_SOURCE_LAYERS, KV_SOURCE_LAYERS

    if layer_mode(layer_id) == "swa":
        return None, None
    return tuple(max(owner for owner in sources if owner <= layer_id)
                 for sources in (KV_SOURCE_LAYERS, INDEX_SOURCE_LAYERS))
