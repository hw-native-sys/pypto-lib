# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Read only the visible cache prefix for each request in the measured call."""

from pathlib import Path

import torch
from dump_kv import _history, _host, _swa


def extract_request_segments(segments, begin, end):
    clipped = []
    for physical_page, source_start, source_end, dest in segments.tolist():
        low = max(begin, dest)
        high = min(end, dest + source_end - source_start)
        if low < high:
            clipped.append(
                (physical_page, source_start + low - dest, source_start + high - dest, low - begin)
            )
    assert sum(b - a for _, a, b, _ in clipped) == end - begin
    return torch.tensor(clipped, dtype=torch.int64, device="cpu")


@torch.no_grad()
def capture(caches, metadata, directory, rank, tokens_per_request):
    directory = Path(directory)
    positions = metadata.positions.flatten().cpu().reshape(-1, tokens_per_request)
    requests = len(positions)
    prefix = 131072 - tokens_per_request
    assert torch.equal(positions, torch.arange(prefix, 131072, device="cpu").expand_as(positions))
    states = metadata.state_block_idx.flatten().cpu()
    assert len(states) == requests
    data = {}
    meta = {
        k: _host(getattr(metadata, k, None))
        for k in (
            "positions",
            "input_ids",
            "load_segments_ca",
            "load_segments_swa",
            "state_block_idx",
            "slot_mapping_store_swa",
            "slot_mapping_store_ca",
            "yoco_consumer_positions",
            "yoco_consumer_query_indices",
            "yoco_consumer_slot_mapping_store_swa",
            "kv_swa_full_index_pivots",
            "yoco_consumer_swa_index_pivots",
        )
    }
    for layer, ratio in ((2, 2), (8, 2), (14, 2), (20, 1)):
        row = data.setdefault(layer, {})
        cache = caches[layer]
        segments = metadata.load_segments_ca[str(ratio)].cpu()
        stride, prefix_rows = 131072 // ratio, prefix // ratio
        requests_by_plan = {}
        gather = []
        for req in range(requests):
            begin = req * stride
            plan = extract_request_segments(segments, begin, begin + prefix_rows)
            key = plan.numpy().tobytes()
            if key not in requests_by_plan:
                (payload,) = _history(cache.ca_cache, plan, prefix_rows)
                index, scales = _history(cache.ica_cache, plan, prefix_rows, True)
                requests_by_plan[key] = (payload, index, scales)
            gather.append(requests_by_plan[key])
        for name, values in zip(
            ("compressed_cache", "index_cache", "index_scales"), zip(*gather), strict=True
        ):
            if len(requests_by_plan) == 1:
                row[name] = values[0].unsqueeze(0).expand(requests, *values[0].shape)
            else:
                row[name] = torch.stack(values)
        if cache.ca_state is not None:
            row["state_cache"] = torch.stack([_host(cache.ca_state[int(state)]) for state in states])
    for layer in range(20):
        cache = caches[layer].swa_cache
        if cache is None:
            continue
        spans = metadata.load_segments_swa.cpu()
        histories = []
        for state in states:
            per_req = spans[spans[:, 0] == state].clone()
            per_req[:, 3].remainder_(128)
            assert int((per_req[:, 2] - per_req[:, 1]).sum()) in (127, 128)
            histories.append(_swa(cache, per_req))
        data.setdefault(layer, {})["window_cache"] = torch.stack(histories)
        data[layer]["swa_ring_rows"] = int(cache.shape[1])
    pending = directory / f"kv{rank}.pt.part"
    torch.save(dict(metadata=meta, layers=data, errors={}), pending)
    pending.replace(directory / f"kv{rank}.pt")
    print(f"[KV] captured rank={rank} requests={requests} prefix={prefix}", flush=True)
