# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Place the exported logical histories into the PyPTO block tables."""

import torch


def align_history(v, captured):
    m = captured["metadata"]
    layers = captured["layers"]
    pos = m["positions"].flatten().long()
    replay = m["yoco_consumer_query_indices"].flatten().long()
    assert torch.equal(v["position_ids"][0].long(), pos)
    assert torch.equal(v["replay_rows"][: len(replay)].long(), replay)
    assert torch.equal(v["position_ids"][1, : len(replay)].long(), pos[replay])
    assert not captured["errors"]
    starts = v["query_start_loc"][0].tolist()
    requests = len(starts) - 1
    assert requests == m["state_block_idx"].numel()
    report = {"requests": requests, "rows": len(pos), "replay": len(replay), "capture_errors": []}
    for layer, index, ratio in ((2, 0, 2), (8, 1, 2), (14, 2, 2), (20, 3, 1)):
        sources = v[f"c{ratio}a_index_block_table"]
        slots_per_page = 128 // ratio
        bank = layers[layer]
        for key, width in (("compressed_cache", 288), ("index_cache", 64), ("index_scales", 4)):
            end = None if ratio == 1 else index + 1
            target = v[key][index:end].view(torch.uint8).reshape(-1, width)
            values = bank[key]
            assert values.shape[0] == requests and values.shape[2] == width
            prefix_slots = torch.arange(values.shape[1])
            for request, row in enumerate(values):
                pages = sources[request].long()
                slots = pages[prefix_slots // slots_per_page] * slots_per_page + prefix_slots % slots_per_page
                target.index_copy_(0, slots, row)
                assert torch.equal(target.index_select(0, slots), row)
    ring = layers[0]["swa_ring_rows"]
    capacity = ((ring + 127) // 128) * 128
    physical = m["state_block_idx"].flatten().long()
    assert v["history_slots"].shape[-1] == 127 * requests
    for req in range(requests):
        before = pos[starts[req]]
        slots = (req * capacity + torch.arange(before - 127, before) % ring).long()
        v["history_slots"][0, req * 127 : (req + 1) * 127].copy_(slots.int())
        for layer in range(20):
            if layer not in layers or "window_cache" not in layers[layer]:
                continue
            dst = v["window_cache"][layer].reshape(-1, 528)
            rows = layers[layer]["window_cache"][req, 1:]
            dst.index_copy_(0, slots, rows)
            assert torch.equal(dst.index_select(0, slots), rows)
    for stage, key in enumerate(("slot_mapping_store_swa", "yoco_consumer_slot_mapping_store_swa")):
        count = int(v["counts"][stage])
        actual = m[key].flatten().long()
        assert count == len(actual)
        segments = v["query_start_loc"][stage].tolist()
        output = v["window_slots"][stage].fill_(-1)
        for req in range(requests):
            begin, end = segments[req : req + 2]
            expected = actual[begin:end]
            local = expected - physical[req] * ring
            assert torch.all((expected < 0) | ((local >= 0) & (local < ring)))
            output[begin:end].copy_(torch.where(expected < 0, -1, req * capacity + local).int())
    for stage, key in enumerate(("kv_swa_full_index_pivots", "yoco_consumer_swa_index_pivots")):
        pivots = m[key].long()
        lanes = torch.arange(128)
        first, first_len, second, second_len = pivots.T.unsqueeze(-1)
        historical = lanes < first_len
        fresh = (lanes >= first_len) & (lanes < first_len + second_len)
        history = first + lanes
        assert not (historical & (history % 128 == 0)).any()
        remapped_history = (history // 128) * 127 + history % 128 - 1
        remapped_fresh = second + lanes - first_len - requests
        indices = torch.where(historical, remapped_history, torch.where(fresh, remapped_fresh, -1))
        assert tuple(indices.shape) == (int(v["counts"][stage]), 128)
        current = v["window_indices"][stage, : len(indices)]
        assert torch.equal(current.long().sort(dim=1).values, indices.sort(dim=1).values), (
            f"SWA visibility differs in stage {stage}"
        )
        current.copy_(indices)
    if "draft_context_slots" in v:
        v["draft_context_slots"].copy_(v["window_slots"][1].expand_as(v["draft_context_slots"]))
    return report
