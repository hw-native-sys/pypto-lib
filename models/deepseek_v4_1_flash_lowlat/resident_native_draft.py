# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bind the five-row draft and Markov packets for the native cycle."""

import torch

from .resident_native_runtime import DTYPE, View

D, MAIN_WIDTH, LOCAL_WIDTH = 5120, 15360, 640
DRAFT_LAYERS, STEPS = 3, 5


def workspace(rank):
    work = {}
    shapes = {
        "FLOAT32": {
            "draft_x": (4, 16, 4, D), "draft_z": (4, 6, D), "draft_squares": (4, 6, 32),
            "draft_pre": (4, 6, 4), "context_cos": (16, 32), "context_sin": (16, 32), "query_cos": (16, 32),
            "query_sin": (16, 32), "draft_logits": (STEPS, rank.views["draft_head_weight"].shape[0]),
            "draft_unused": (16, 128), "draft_head_score": (16, 64), "markov_scores": (1, 64),
            "markov_local_score": (1, 16), "markov_winner_score": (1, 16), "confidence": (STEPS, 8),
        },
        "BFLOAT16": {
            "main_near": (16, LOCAL_WIDTH), "main_full": (6, D),
            "main_hidden": (16, D), "context_kv": (3, 16, 512), "draft_hidden": (16, D), "markov_embed": (16, 256),
        },
        "FP8E4M3FN": {"main_payload": (16, MAIN_WIDTH), "context_payload": (16, D)},
        "UINT8": {"main_scale": (1, MAIN_WIDTH // 2), "context_scale": (1, D // 2), "draft_dummy_scale": (16, 160)},
        "INT32": {
            "anchor": (1, 16), "enabled": (1,), "context_active": (1, 8), "query_active": (1, 8),
            "context_slots": (DRAFT_LAYERS, 16), "query_slots": (16,), "query_ids": (16,), "draft_window": (1, 192),
            "main_fault": (32, 32), "markov_fault": (32, 32), "draft_head_ids": (16, 64), "markov_ids": (1, 64),
            "markov_local_ids": (1, 16), "markov_pair": (16,), "draft_ids": (STEPS, 16),
        },
    }
    for dtype, entries in shapes.items():
        for key, shape in entries.items():
            work[key] = rank.alloc(shape, *DTYPE[dtype])
    work["native_taps"] = rank.upload(torch.zeros((16, MAIN_WIDTH), dtype=torch.bfloat16))
    for key, shape in (("draft_visibility", (1, 160)), ("draft_position", (1, 16))):
        work[key] = rank.upload(torch.zeros(shape, dtype=torch.int32))
    work["context_all_slots"] = rank.upload(torch.tensor([0] * 6 + [-1] * 10, dtype=torch.int32))
    work["context_all_active"] = rank.upload(torch.tensor([6] + [0] * 7, dtype=torch.int32))
    rank.copy_to(work["main_hidden"], torch.zeros(work["main_hidden"].shape, dtype=torch.bfloat16))
    for key in ("draft_z", "draft_squares", "draft_pre"):
        rank.copy_to(work[key], torch.zeros(work[key].shape, dtype=torch.float32))
    return work


def bind_accept(target, cycle):
    q, w, p = target.rank.views, target.work, target.rank.persistent
    packets = target.packets
    acceptance = q["acceptance_log"].at(cycle)
    request = target._metadata("request")
    a = packets.add((q["state"], q["control"], target._metadata("ids"), p["sampled"], request, q["rope_cos"],
                     q["rope_sin"], acceptance, *(w[k] for k in ("anchor", "enabled", "context_active", "query_active",
                     "context_slots", "query_slots", "query_ids", "draft_window", "context_cos", "context_sin",
                     "query_cos", "query_sin")), target.rope_capacity, 1))
    promote = packets.add((q["cache"], q["cmp"], q["idx"], q["ring"], p["journal"], q["pages"], request,
                           acceptance, q["cmp"].shape[1] - 16, q["pages"].shape[1]))
    accept = packets.add((a, promote))
    commit = packets.add(tuple(v.address for v in (q["state"], q["control"], acceptance, w["enabled"],
                         q["pending_ids"], q["pending_confidence"], w["draft_ids"], w["confidence"], q["epochs"],
                         p["epoch_base"])))
    return accept, commit


def bind_markov(target):
    q, w = target.rank.views, target.work
    rank, packets = target.rank.rank, target.packets
    width = q["markov_w2"].shape[0]
    base = rank * width
    scores, ids = w["markov_scores"], w["markov_ids"]
    local_score, local_ids = w["markov_local_score"], w["markov_local_ids"]
    projection, confidence, select = [], [], []
    for step in range(STEPS):
        projection.append(packets.add((w["markov_embed"], q["markov_w2"], w["draft_logits"], scores, ids,
                                       w["enabled"], base, width, step)))
        confidence.append(packets.add((w["draft_hidden"], w["markov_embed"], q["markov_conf_weight"], w["enabled"],
                                      w["confidence"], step)))
        fold = packets.add((scores, ids, w["enabled"], local_score, local_ids, base, 1))
        select.extend((fold, local_score.address, local_ids.address, w["markov_pair"].address,
                       w["markov_winner_score"].address, w["draft_ids"].at(step).address))
    mesh = target._raw_mesh("native_markov", "native_markov_flags", w["markov_fault"], 1, 0)
    return packets.add((*mesh, *projection, *confidence, *select, w["markov_embed"].address,
                        q["markov_w1"].address, w["anchor"].address, w["enabled"].address, 0))


def bind_draft(target, eps):
    q, p, w = target.rank.views, target.rank.persistent, target.work
    packets = target.packets
    rank, ctx = target.rank.rank, target.rank.context
    taps = w["native_taps"]
    main_quant = packets.add((taps, taps, q["ones"], target._metadata("active"), w["main_payload"],
                              w["main_scale"], MAIN_WIDTH, MAIN_WIDTH, 1, 0))
    main_project = packets.add((w["main_payload"], w["main_scale"], q["main_weight"], q["main_scale"], w["main_near"],
                                 MAIN_WIDTH, LOCAL_WIDTH, 1, 0, 64, 0, LOCAL_WIDTH, 1))
    near = w["main_near"]
    live = View(near.address, (6, LOCAL_WIDTH), near.dtype, near.itemsize)
    gather = packets.add((p["epoch_base"].at(4), live, target.rank.windows["main_window"], w["main_full"], rank, ctx))
    rms = packets.add((w["context_slots"].at(0), w["main_full"], q["main_norm"], w["main_hidden"]))
    rms_all = packets.add((w["context_all_slots"], w["main_full"], q["main_norm"], w["main_hidden"]))
    context_quant = packets.add((w["main_hidden"], w["main_hidden"], q["ones"], w["context_active"],
                                 w["context_payload"], w["context_scale"], D, D, 1, 0))
    quant_all = packets.add((w["main_hidden"], w["main_hidden"], q["ones"], w["context_all_active"],
                             w["context_payload"], w["context_scale"], D, D, 1, 0))
    project, publish = [], []
    for lid in range(DRAFT_LAYERS):
        project.append(packets.add((w["context_payload"], w["context_scale"], q["draft_kv"].at(lid),
                                    q["draft_skv"].at(lid), w["context_kv"].at(lid), D, 512, 1, 0, 64, 0, 512, 1)))
        cache = q["draft_cache"].at(lid)
        cache = View(cache.address, (256, 544), cache.dtype, cache.itemsize)
        publish.append(packets.add((w["context_kv"].at(lid), q["draft_kvnorm"].at(lid), w["context_cos"], w["context_sin"],
                                    w["context_slots"].at(lid), cache, 6)))
    embed = packets.add((w["query_ids"], w["draft_x"].at(0), q["embedding"]))
    identity = packets.add((w["draft_pre"].at(0),))
    layers = packets.add(field for lid in range(DRAFT_LAYERS) for field in target._layer(lid, draft=True, unified=True))
    head_rms = packets.add((w["draft_x"].at(3), w["draft_pre"].at(3), q["draft_head_norm"], w["query_active"],
                           w["draft_hidden"], w["draft_unused"], w["draft_dummy_scale"], D, STEPS, 1, 0, eps))
    shard = q["draft_head_weight"].shape[0]
    head_lm = packets.add((w["draft_hidden"], q["draft_head_weight"], w["draft_logits"],
                           w["draft_head_score"], w["draft_head_ids"], w["query_active"],
                           rank * shard, shard, STEPS, 2))
    head = packets.add((0,) * 12 + (head_rms, head_lm, 0, STEPS | 1 << 32))
    markov = bind_markov(target)
    mesh = target._raw_mesh("main_window", "main_signal", w["main_fault"], 1, 0)
    slabs = w.get("draft_head_weight_slabs")
    return packets.add((*mesh, main_quant, main_project, near.address, gather, rms, context_quant,
                        *project, *publish, embed, identity, layers, head, markov, w["enabled"].address,
                        w["main_full"].address, rms_all, quant_all, slabs.address if slabs is not None else 0))
