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


def _page_plan(metadata, requests, capacity, prefix_pages, pages_per_request):
    """Translate physical IDs once, preserving page sharing across both CA families."""
    source = None
    for ratio in (2, 1):
        width = 128 // ratio
        segments = metadata["load_segments_ca"][str(ratio)].long()
        count = requests * pages_per_request
        assert segments.shape == (count, 4), f"Unexpected C{ratio}A segment count"
        assert torch.equal(segments[:, 3], torch.arange(count) * width)
        assert (segments[:, 1] == 0).all() and (segments[:, 2] == width).all()
        table = segments[:, 0].reshape(requests, pages_per_request)
        assert (table >= 0).all()
        if source is None:
            source = table
        else:
            assert torch.equal(source, table), "C1A and C2A use different physical pages"
        new_pages = table[:, prefix_pages:].flatten()
        expected = (new_pages[:, None] * width + torch.arange(width)).flatten()
        assert torch.equal(metadata["slot_mapping_store_ca"][str(ratio)].flatten(), expected)

    history_ids = set(source[:, :prefix_pages].flatten().tolist())
    writes = new_pages.tolist()
    assert len(set(writes)) == len(writes), "Two requests write the same CA page"
    assert history_ids.isdisjoint(writes), "A CA write aliases a historical page"
    ids = history_ids.union(writes)
    assert len(ids) <= capacity
    # Only relocate pages that exceed the native allocation. Keep the existing
    # AIV owner (page modulo 64) for new pages whenever space allows.
    available = set(range(capacity)) - ids
    translation = {page: page for page in ids if page < capacity}
    for page in writes + sorted(history_ids):
        if page in translation:
            continue
        target = next(
            (candidate for candidate in range(page % 64, capacity, 64) if candidate in available), None
        )
        if target is None:
            target = min(available)
        translation[page] = target
        available.remove(target)
    mapped = torch.tensor([translation[p] for p in source.flatten().tolist()]).reshape_as(source)
    assert mapped.unique().numel() == len(ids)
    assert (mapped >= 0).all() and (mapped < capacity).all()
    return source, mapped


def _align_compressed(v, metadata, layers, requests, report):
    """Rebuild the gather workspace and physical publish slots for this 128K sweep."""
    context = 131072
    suffix = 4096
    prefix = context - suffix
    pages_per_request = context // 128
    prefix_pages = prefix // 128
    assert torch.equal(v["query_start_loc"][0].long(), torch.arange(requests + 1) * suffix)
    assert torch.equal(
        v["position_ids"][0].reshape(requests, suffix).long(),
        torch.arange(prefix, context).expand(requests, -1),
    )
    capacity = v["compressed_cache"].shape[1]
    source, mapped = _page_plan(metadata, requests, capacity, prefix_pages, pages_per_request)
    history = mapped[:, :prefix_pages].reshape(-1)
    unique, inverse, counts = history.unique(return_inverse=True, return_counts=True)
    # Read each physical page once. The verification below checks every alias.
    representatives = torch.full_like(unique, len(history))
    representatives.scatter_reduce_(0, inverse, torch.arange(len(history)), reduce="amin")
    new = mapped[:, prefix_pages:]
    original_new = source[:, prefix_pages:]
    report["ca_pages"] = {
        "prefix_references": history.numel(),
        "unique_prefix_pages": len(unique),
        "shared_prefix_pages": int((counts > 1).sum()),
        "new_pages": new.numel(),
        "remapped_pages": int(source[source != mapped].unique().numel()),
        "new_page_id_matches": int((original_new == new).sum()),
        "new_page_aiv64_owner_matches": int((original_new % 64 == new % 64).sum()),
    }
    report["index_ranges"] = {}
    for family, ratio in enumerate((2, 1)):
        width = 128 // ratio
        table = v[f"c{ratio}a_index_block_table"]
        assert table.shape == mapped.shape
        table.copy_(mapped)
        slots = (mapped[..., None] * width + torch.arange(width)).reshape(requests, -1)
        # The workspace has a separate gathered prefix for every request even
        # when two requests read the same physical backing pages.
        gathered = slots.flatten()
        main = v["main_slots"][:, family].fill_(-1)
        main[:, : len(gathered)].copy_(gathered)
        assert torch.equal(main[0, : len(gathered)].long(), gathered)
        assert torch.equal(main[0], main[1])
        if "main_map" in v and v["main_map"].shape[-1] > 1:
            # Current kernels address gathered rows directly. Keep a canonical
            # first occurrence for the legacy physical-to-logical inverse.
            reverse = v["main_map"][:, family].fill_(-1)
            logical = torch.arange(len(gathered), dtype=reverse.dtype)
            reverse[0].scatter_reduce_(0, gathered, logical, reduce="amin", include_self=False)
            reverse[1].copy_(reverse[0])
            canonical = reverse[0].index_select(0, gathered).long()
            assert (canonical >= 0).all() and torch.equal(gathered[canonical], gathered)

        writes = slots[:, prefix // ratio :].flatten()
        publish = v[f"c{ratio}a_compressed_slots"].fill_(-1)
        publish[ratio - 1 :: ratio].copy_(writes)
        assert torch.equal(publish[publish >= 0].long(), writes)
        report["index_ranges"][str(ratio)] = {
            "kv_rows": len(gathered),
            "prefix_rows": history.numel() * width,
            "new_rows": len(writes),
            "unique_prefix_rows": len(unique) * width,
        }
        banks = (
            ((2, slice(0, 1)), (8, slice(1, 2)), (14, slice(2, 3))) if ratio == 2 else ((20, slice(3, 5)),)
        )
        for layer, bank in banks:
            for key, row_bytes in (("compressed_cache", 288), ("index_cache", 64), ("index_scales", 4)):
                raw = layers[layer][key]
                assert raw.dtype == torch.uint8 and raw.shape == (requests, prefix // ratio, row_bytes)
                payload = raw.reshape(-1, width, row_bytes)
                target = v[key][bank].view(torch.uint8).view(capacity, width, row_bytes)
                target.index_copy_(0, unique, payload.index_select(0, representatives))
                for request in range(requests):
                    restored = target.index_select(0, mapped[request, :prefix_pages])
                    assert torch.equal(restored.flatten(0, 1), raw[request]), (
                        f"Conflicting shared history in layer {layer}, {key}, request {request}"
                    )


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
    _align_compressed(v, m, layers, requests, report)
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
