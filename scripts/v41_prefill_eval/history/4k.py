# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Reconstruct one CP1 prefill request's cache on the target host, in place."""

import torch


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _dense_plan(seg, size, logical_rows):
    """Validate the exact 128K page-aligned deepinfer metadata before using a compact address space."""
    pages = seg.long()
    _require(tuple(pages.shape) == (logical_rows // size, 4), "unexpected DeepInfer segment count")
    _require(
        (pages[:, 0] >= 0).all() and pages[:, 0].unique().numel() == len(pages),
        "missing or duplicate physical pages",
    )
    _require((pages[:, 1] == 0).all() and (pages[:, 2] == size).all(), "unexpected partial segment")
    _require(
        torch.equal(pages[:, 3], torch.arange(0, logical_rows, size)), "non-consecutive logical positions"
    )
    return pages[:, 0]


def _translate(physical, capacity, new_pages):
    """Preserve all page ids if possible, then prioritize the new pages and their AIV owners."""
    source = physical.tolist()
    # Physical page numbers in the 4 GiB pool can exceed the single-request cache.
    available = set(range(capacity))
    mapping = {}
    order = source[-new_pages:] + source[:-new_pages]
    for page in order[:new_pages]:
        if page in available:
            mapping[page] = page
            available.remove(page)
    for page in order[:new_pages]:
        if page not in mapping:
            dst = next((x for x in range(page % 64, capacity, 64) if x in available), None)
            if dst is None:
                dst = min(available)
            mapping[page] = dst
            available.remove(dst)
    for page in order[new_pages:]:
        if page in available:
            mapping[page] = page
            available.remove(page)
    remaining = iter(sorted(available))
    for page in sorted(source):
        if page not in mapping:
            mapping[page] = next(remaining)
    translated = torch.tensor([mapping[p] for p in source], dtype=torch.int64)
    _require(
        translated.unique().numel() == len(source) and int(translated.max()) < capacity,
        "bad compact page table",
    )
    return translated


def _window_ids(pivots):
    """Expand the two DI ranges, then omit the one unused history workspace row in PyPTO."""
    p = pivots.long()
    lanes = torch.arange(128)[None, :]
    x = torch.where(lanes < p[:, 1:2], p[:, 0:1] + lanes, -1)
    x = torch.where((lanes >= p[:, 1:2]) & (lanes < p[:, 1:2] + p[:, 3:4]), p[:, 2:3] - p[:, 1:2] + lanes, x)
    _require(not (x == 0).any() and int(x.max()) < 128 + len(p), "unexpected SWA reference")
    return torch.where(x >= 1, x - 1, -1).int()


@torch.no_grad()
def align_history(values, kv):
    """values is a dict of single-rank PyPTO tensors, kv comes from dump_kv.py."""
    v = values
    m = kv["metadata"]
    layers = kv["layers"]
    pos = m["positions"].reshape(-1).long()
    replay = m["yoco_consumer_query_indices"].reshape(-1).long()
    active = pos[replay]
    _require(torch.equal(pos, torch.arange(126976, 131072)), "wrong prefill range")
    _require(
        torch.equal(replay, torch.arange(3956, 4096))
        and torch.equal(active, m["yoco_consumer_positions"].reshape(-1)),
        "wrong replay rows",
    )
    _require(
        v["counts"].tolist() == [4096, 140] and v["history_slots"].shape == (2, 127),
        "unexpected target rank shape",
    )
    _require(v["query_start_loc"].tolist() == [[0, 4096], [0, 140]], "expected one request")
    v["position_ids"][0].copy_(pos)
    v["position_ids"][1].fill_(-1)[:140].copy_(active)
    v["replay_rows"].fill_(-1)[:140].copy_(replay)
    stats = {
        "prompt_tokens": 4096,
        "prefix_tokens": 126976,
        "replay_tokens": 140,
        "index_ranges": {},
        "layers": {},
        "capture_errors": kv.get("errors", {}),
    }
    for fam, ratio in enumerate((2, 1)):
        key = str(ratio)
        size = 128 // ratio
        count = 131072 // ratio
        prefix = 126976 // ratio
        ids = _dense_plan(m["load_segments_ca"][key], size, count)
        incoming = m["slot_mapping_store_ca"][key].long().view(-1)
        expected = (ids[-32:, None] * size + torch.arange(size)).flatten()
        _require(torch.equal(incoming, expected), "inconsistent DI new-slot mapping")
        _require(
            torch.equal(m["positions_c"][key].reshape(-1), torch.arange(126976, 131072, ratio)),
            "wrong compressed positions",
        )
        q = pos if ratio == 2 else active
        pre = "" if ratio == 2 else "yoco_consumer_"
        for suffix, reference in [("ks", torch.zeros_like(q)), ("ke", (q + 1) // ratio)]:
            _require(torch.equal(m[pre + suffix][key].reshape(-1), reference), "invalid DI " + pre + suffix)
        table = _translate(ids, v["compressed_cache"].shape[1], 32)
        v[f"c{ratio}a_index_block_table"].view(-1).copy_(table)
        slots = (table[:, None] * size + torch.arange(size)).reshape(-1)
        supply = v[f"c{ratio}a_compressed_slots"].fill_(-1)
        supply[ratio - 1 :: ratio].copy_(slots[prefix:])
        v["main_slots"][:, fam].fill_(-1)[:, :count].copy_(slots.expand(2, -1))
        if "main_map" in v and v["main_map"].shape[-1] > 1:
            inverse = v["main_map"][:, fam].fill_(-1)
            inverse[:, slots] = torch.arange(count, dtype=inverse.dtype)
        stats["index_ranges"][key] = {
            "kv_rows": count,
            "prefix_rows": prefix,
            "new_rows": count - prefix,
            "first_ke": int((q[0] + 1) // ratio),
            "last_ke": int((q[-1] + 1) // ratio),
            "remapped_pages": int((ids != table).sum()),
            "new_page_id_matches": int((ids[-32:] == table[-32:]).sum()),
            "new_page_aiv64_owner_matches": int((ids[-32:] % 64 == table[-32:] % 64).sum()),
            "new_page_aiv32_owner_matches": int((ids[-32:] % 32 == table[-32:] % 32).sum()),
        }
        for layer, selector in [(2, 0), (8, 1), (14, 2)] if ratio == 2 else [(20, slice(3, 5))]:
            src = layers[layer]
            details = stats["layers"].setdefault(str(layer), {})
            for name, width in (("compressed_cache", 288), ("index_cache", 64), ("index_scales", 4)):
                data = src[name]
                _require(
                    data.shape == (prefix, width) and data.dtype == torch.uint8,
                    f"wrong {layer} {name} payload",
                )
                dst = v[name][selector].view(torch.uint8).view(-1, width)
                _require(int(slots.max()) < len(dst), "out of bounds")
                dst.index_copy_(0, slots[:prefix], data)
                _require(torch.equal(data, dst.index_select(0, slots[:prefix])), "cache roundtrip failed")
                details[name + "_bytes"] = data.numel()
                details[name + "_nonzero_bytes"] = int(torch.count_nonzero(data))
    # This chunk starts on a compression pair boundary so no C2A state is read.
    stats["reads_c2a_state"] = False
    # The host maps the active part of each SWA ring without allocating unrelated states.
    ring = int(layers[0]["swa_ring_rows"])
    sid = int(m["state_block_idx"].reshape(-1)[0])
    limit = min(v["window_cache"][0].numel() // 528, v["draft_window_cache"][0].numel() // 528)
    start = sid * ring
    base = start if start >= 0 and start + ring <= limit else 0
    _require(128 <= ring <= limit, "invalid SWA ring size")
    history = torch.full((128,), -1, dtype=torch.long)
    for page, a, b, offset in m["load_segments_swa"].tolist():
        if page < 0:
            continue
        _require(page == sid and 0 <= a < b <= ring and 0 <= offset <= 128 - b + a, "invalid SWA load")
        history[offset : offset + b - a] = base + torch.arange(a, b)
    _require((history[1:] >= 0).all(), "missing SWA history")
    v["history_slots"].fill_(-1)[0].copy_(history[1:])
    for layer in range(20):
        source = layers[layer]["window_cache"][1:]
        dst = v["window_cache"][layer].view(-1, 528)
        dst.index_copy_(0, history[1:], source)
        _require(torch.equal(dst.index_select(0, history[1:]), source), "SWA roundtrip failed")
    stats["swa_ring_rows"] = ring
    stats["swa_base_relocated"] = bool(start != base)
    stats["swa_prefix_rows"] = 20 * 127
    for stage, pref in [(0, ""), (1, "yoco_consumer_")]:
        slots = m[pref + "slot_mapping_store_swa"].long().reshape(-1)
        q = pos if stage == 0 else active
        _require(
            len(slots) == len(q) and torch.equal(slots[slots >= 0], (start + q % ring)[slots >= 0]),
            "SWA store mismatch",
        )
        remapped = torch.where(slots >= 0, slots - start + base, -1)
        _require(
            remapped.max() < limit and remapped[remapped >= 0].unique().numel() == int((remapped >= 0).sum()),
            "invalid SWA dispatch",
        )
        v["window_slots"][stage].fill_(-1)[: len(q)].copy_(remapped)
        piv = m["kv_swa_full_index_pivots" if stage == 0 else "yoco_consumer_swa_index_pivots"]
        expanded = _window_ids(piv)
        _require(len(expanded) == len(q), "SWA pivot count mismatch")
        if stage == 1:
            _require((expanded[expanded >= 0] >= 127).all(), "unexpected history in compact window")
        valid = expanded.ge(0).sum(1)
        expected = torch.full_like(q, 128) if not stage else torch.arange(1, 141).clamp(max=128)
        _require(torch.equal(valid, expected), "SWA effective width mismatch")
        v["window_indices"][stage].fill_(-1)[: len(q)].copy_(expanded)
        stats[f"swa_writes_{stage}"] = int((slots >= 0).sum())
        stats[f"swa_pairs_{stage}"] = int(valid.sum())
    v["draft_context_slots"].copy_(v["window_slots"][1].expand_as(v["draft_context_slots"]))
    v["draft_num_tokens"].fill_(140)
    ids = v["position_ids"][1].long().clamp_min(0)
    for key in ("cos", "sin"):
        v["draft_context_rope_" + key].copy_(v["freqs_" + key][0, ids])
    return stats
