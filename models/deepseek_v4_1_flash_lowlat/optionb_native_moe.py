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

from .optionb_native_runtime import DTYPE

WIDTH, ROUTED, SHARED, ROUTES = 5120, 2304, 320, 36
ROUTE_SCALE = struct.unpack("<I", struct.pack("<f", 1.5))[0]


def workspace(rank):
    shapes = {
        "FLOAT32": {"gate_parts": (4, 16, 384), "shared_output": (16, WIDTH)},
        "BFLOAT16": {"shared_gate": (16, SHARED), "shared_up": (16, SHARED)},
        "FP8E4M3FN": {"shared_data": (16, SHARED), "routed_data": (ROUTES, 16, ROUTED)},
        "UINT8": {"shared_codes": (1, SHARED // 2), "routed_codes": (ROUTES, 1, ROUTED // 2)},
    }
    return {name: rank.alloc(shape, *DTYPE[dtype])
            for dtype, entries in shapes.items() for name, shape in entries.items()}


def bind(packets, w, q, layer, weights, active, rows, draft, rank):
    experts, topk = (128, 3) if draft else (384, 6)
    gate = packets.add((layer("ffn_router"), w["gate_parts"]))
    shared = packets.add((w["a"], w["sa"], layer("ffn_shared_w1"), layer("ffn_shared_s1"),
                          layer("ffn_shared_w3"), layer("ffn_shared_s3"), w["shared_gate"],
                          w["shared_up"], WIDTH, SHARED))
    route = packets.add((w["gate_parts"], layer("ffn_router_bias"), active, w["ids"], w["weights"],
                         w["experts"], w["counts"], w["tokens"], w["route_weights"], w["reverse"],
                         rows, experts, topk, ROUTES, 0, ROUTE_SCALE, 8, rank))
    activation = packets.add((w["shared_gate"], w["shared_up"], q["ones"], active, w["shared_data"],
                              w["shared_codes"], SHARED, 288))
    up = packets.add((w["a"], w["sa"], weights["w1"], layer("ffn_s1"), weights["w3"], layer("ffn_s3"),
                      w["experts"], w["counts"], w["tokens"], w["route_weights"], w["routed_data"],
                      w["routed_codes"], ROUTED, ROUTED, ROUTES))
    shared_down = packets.add((w["shared_data"], w["shared_codes"], layer("ffn_shared_w2"),
                               layer("ffn_shared_s2"), w["shared_output"], WIDTH))
    down = packets.add((w["routed_data"], w["routed_codes"], weights["w2"], layer("ffn_s2"),
                        w["experts"], w["counts"], w["reverse"], w["shared_output"], w["wire"],
                        ROUTED, WIDTH, ROUTES, WIDTH // 8, rows, topk, 1))
    return packets.add((gate, shared, route, activation, up, shared_down, down))
