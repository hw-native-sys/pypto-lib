# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bind the resident MK2 stage arguments once for the whole-cycle grid."""

import struct

import torch

from .pack_resident_checkpoint import map_routed_layer
from .utils import _pack_resident_mk2_payload
from .resident_native_runtime import DTYPE

WIDTH, ROUTED, SHARED, ROUTES = 5120, 2304, 320, 36
ROUTE_SCALE = struct.unpack("<I", struct.pack("<f", 1.5))[0]
ROUTED_FIELDS = ("w1", "s1", "w3", "s3", "w2_160", "s2")


def pack_replica_map(primary, secondary, local_order):
    """Encode the two owner ranks and local weight order for the device ABI."""
    local_slots = {expert: slot for slot, expert in enumerate(local_order, start=1)}
    # The low six bits give the two owners. Zero in the upper bits means nonresident.
    return torch.tensor(
        [p | (s << 3) | (local_slots.get(expert, 0) << 6)
         for expert, (p, s) in enumerate(zip(primary, secondary, strict=True))],
        dtype=torch.int32, device="cpu",
    )


def validate_replica_map(rank, mapping):
    """Snapshot a rank-local routing map and derive the HBM weight slot order."""
    if not 0 <= rank < 8:
        raise ValueError("Target replica_map requires an EP8 rank ID in [0, 8)")
    if (
        not isinstance(mapping, torch.Tensor) or mapping.device.type != "cpu"
        or mapping.dtype != torch.int32 or mapping.shape != (384,) or mapping.layout != torch.strided
    ):
        raise ValueError("Target replica_map must be a CPU int32 tensor with 384 entries")
    mapping = mapping.contiguous().clone()
    slots = []
    for expert, encoding in enumerate(mapping.tolist()):
        primary, secondary, slot = encoding & 7, (encoding >> 3) & 7, encoding >> 6
        if encoding < 0 or primary == secondary or (slot != 0) != (rank in (primary, secondary)):
            raise ValueError(f"Invalid owners or local slot for Target expert {expert}")
        if slot:
            slots.append((slot, expert))
    slots.sort()
    if not slots or any(slot != expected for expected, (slot, _) in enumerate(slots, start=1)):
        raise ValueError("Target replica_map must provide unique contiguous local weight slots starting at one")
    return tuple(expert for _, expert in slots), mapping


def upload_replicated_routed(rank, checkpoint, carrier, layer, expert_ids):
    """Copy whole routed weights and scales directly from their stock slices to HBM."""
    draft = layer >= 40
    local_layer = layer - 40 if draft else layer
    slots = {}
    for slot, expert in enumerate(expert_ids):
        slots.setdefault(expert % 8, []).append((slot, expert // 8))
    result = {}
    for source_rank, pairs in slots.items():
        source = map_routed_layer(checkpoint, source_rank, local_layer, draft=draft, w2_carrier=carrier)
        if not all(name in source for name in ROUTED_FIELDS):
            raise ValueError("Replicated experts require the verified 160-column W2 carrier")
        for name in ROUTED_FIELDS:
            tensor = source[name]
            if name not in result:
                result[name] = rank.alloc((len(expert_ids), *tensor.shape[1:]), *DTYPE["UINT8"])
            bank = result[name]
            for destination, original in pairs:
                rank.copy_to(bank.at(destination), tensor[original])
    return result

def pack_w2(weight):
    """Pack raw MXFP4 W2 into 32 contiguous 160-column panels."""
    return _pack_resident_mk2_payload(weight, ROUTED, WIDTH, WIDTH // 32)


def workspace(rank):
    shapes = {
        "FLOAT32": {"gate_parts": (4, 16, 384), "shared_output": (16, WIDTH)},
        "BFLOAT16": {"shared_gate": (16, SHARED), "shared_up": (16, SHARED)},
        "FP8E4M3FN": {"shared_data": (16, SHARED), "routed_data": (ROUTES, 16, ROUTED)},
        "UINT8": {"shared_codes": (1, SHARED // 2), "routed_codes": (ROUTES, 1, ROUTED // 2)},
    }
    return {name: rank.alloc(shape, *DTYPE[dtype])
            for dtype, entries in shapes.items() for name, shape in entries.items()}


def bind(packets, w, q, layer, weights, active, rows, draft, rank, split_w13=False, *,
         replica_factor=1, replica_map=None):
    experts, topk = (128, 3) if draft else (384, 6)
    wide = "w2_160" in weights
    w2 = weights["w2_160"] if wide else weights["w2"]
    s1, s3, s2 = (weights[name] if name in weights else layer("ffn_" + name)
                  for name in ("s1", "s3", "s2"))
    prefix = (
        w["attn_z"], w["attn_sq"], layer("ffn_norm"), active, q["ones"], layer("ffn_router"), layer("ffn_router_bias"),
        layer("ffn_shared_w1"), layer("ffn_shared_s1"), layer("ffn_shared_w3"), layer("ffn_shared_s3"),
        layer("ffn_shared_w2"), layer("ffn_shared_s2"),
        weights["w1"], s1, weights["w3"], s3, w2, s2,
    )
    routing = (w["ids"], w["weights"], w["experts"], w["counts"], w["tokens"], w["route_weights"], w["reverse"])
    lanes = packets.bind_lanes((
        *prefix, w["norm"], w["a"], w["sa"], w["gate_parts"], *routing,
        w["shared_gate"], w["shared_up"], w["shared_data"], w["shared_codes"], w["shared_output"],
        w["routed_data"], w["routed_codes"], w["wire"],
    ))
    bound = packets.add((*prefix, *routing, w["wire"], lanes, w["mk2_receipts"], w["mk2_workspace"], 0, rank))
    route = packets.add((w["gate_parts"], layer("ffn_router_bias"), active, w["ids"], w["weights"],
                         w["experts"], w["counts"], w["tokens"], w["route_weights"], w["reverse"],
                         rows, experts, topk, ROUTES, 0, ROUTE_SCALE, 8, rank, replica_map or 0))
    activation = packets.add((w["shared_gate"], w["shared_up"], q["ones"], active, w["shared_data"],
                              w["shared_codes"], SHARED, 288))
    down = packets.add((w["routed_data"], w["routed_codes"], w2, s2,
                        w["experts"], w["counts"], w["reverse"], w["shared_output"], w["wire"],
                        ROUTED, WIDTH, ROUTES, WIDTH // (32 if wide else 8), rows, topk, 1))
    return packets.add((bound, route, activation, down, int(split_w13), replica_factor))
