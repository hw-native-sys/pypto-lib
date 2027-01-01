# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Read only the historical KV rows visible in a single DeepInfer 4K pre-forward hook."""

from pathlib import Path

import torch


def _host(x):
    if torch.is_tensor(x):
        return x.detach().contiguous().cpu().clone()
    if isinstance(x, dict):
        return {str(k): _host(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_host(v) for v in x]
    return x if isinstance(x, (int, float, bool, str, type(None))) else str(type(x))


def _pages(src, pages):
    """Read only requested pages. Coalesce physical runs without copying the backing pool."""
    assert src.dtype == torch.uint8 and src.ndim == 4
    assert pages and min(pages) >= 0 and max(pages) < src.shape[0]
    sorted_ids = sorted(set(pages))
    starts = (
        [0]
        + [i for i in range(1, len(sorted_ids)) if sorted_ids[i] != sorted_ids[i - 1] + 1]
        + [len(sorted_ids)]
    )
    gathered = torch.empty((len(sorted_ids), *src.shape[1:]), dtype=torch.uint8, device="cpu")
    for m, n in zip(starts, starts[1:]):
        a, b = sorted_ids[m], sorted_ids[n - 1] + 1
        # A slice can be backed by a much larger, multi-layer storage.
        if b - a == 1:
            gathered[m].copy_(src[a].detach().cpu())
            continue
        try:
            gathered[m:n].copy_(src[a:b].detach().contiguous().cpu())
        except Exception:
            for page in range(a, b):
                gathered[m + page - a].copy_(src[page].detach().cpu())
    if sorted_ids == pages:
        return gathered
    lut = {p: i for i, p in enumerate(sorted_ids)}
    return gathered.index_select(0, torch.tensor([lut[p] for p in pages], dtype=torch.long, device="cpu"))


def _history(cache, segments, cut, idx=False):
    size = cache.shape[1]
    width = 68 if idx else 288
    assert tuple(cache.shape[2:]) == (1, width)
    plan = [(page, a, min(b, a + cut - dst), dst) for page, a, b, dst in segments.tolist() if dst < cut]
    assert sum(b - a for _, a, b, _ in plan) == cut
    assert all(0 <= a < b <= size and 0 <= dst < cut for _, a, b, dst in plan)
    rows = _pages(cache, [page for page, _, _, _ in plan])
    if idx:
        # DI has block-wide [K data | scales], unlike the main KV token-interleaved format.
        flat = rows.view(len(plan), size * width)
        parts = (
            flat[:, : size * 64].reshape(len(plan), size, 64),
            flat[:, size * 64 :].reshape(len(plan), size, 4),
        )
    else:
        parts = (rows.reshape(len(plan), size, width),)
    if all(a == 0 and b == size and dst == j * size for j, (_, a, b, dst) in enumerate(plan)):
        return tuple(part.reshape(cut, -1).contiguous() for part in parts)
    ans = [torch.empty((cut, part.size(-1)), dtype=part.dtype, device="cpu") for part in parts]
    for j, (_, a, b, dst) in enumerate(plan):
        for out, part in zip(ans, parts):
            out[dst : dst + b - a].copy_(part[j, a:b])
    return tuple(ans)


def _swa(cache, segments):
    out = torch.zeros((128, 528), dtype=torch.uint8, device="cpu")
    assert tuple(cache.shape[2:]) == (1, 528)
    for page, a, b, dst in segments.tolist():
        if page < 0:
            continue
        assert 0 <= page < len(cache) and 0 <= a < b <= cache.shape[1] and 0 <= dst <= 128 - (b - a)
        out[dst : dst + b - a].copy_(cache[page, a:b, 0].detach().cpu())
    return out


@torch.no_grad()
def dump_kv(kv_caches, metadata, out_dir, rank):
    """Persist real pre-forward history by logical row, never the full backing pool."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"kv{rank}.pt"
    meta, layers, errors = {}, {}, {}
    result = {"metadata": meta, "layers": layers, "errors": errors}

    def save():
        pending = target.with_suffix(".pt.part")
        torch.save(result, pending)
        pending.replace(target)

    def attempt(name, fn):
        try:
            fn()
        except Exception as exc:
            errors[name] = f"{type(exc).__name__}: {exc}"[:500]
            print(f"[KV] rank {rank} {name} skipped {errors[name]}", flush=True)

    fields = """input_ids positions ngram_token_ids ngram_tokens gate_force_random total_q
        cu_seqlens_q cu_seqlens_k cu_compressed_seqlens_q positions_c slot_mapping_store_ca
        slot_mapping_store_swa state_block_idx load_segments_ca load_segments_swa total_k_compressed
        total_k_swa kv_swa_full_index_pivots ks ke kv_ca_index_offset_len
        yoco_consumer_query_indices yoco_consumer_cu_seqlens_q yoco_consumer_total_q
        yoco_consumer_positions yoco_consumer_swa_index_pivots yoco_consumer_ks
        yoco_consumer_ke yoco_consumer_slot_mapping_store_swa""".split()
    for key in fields:
        attempt(key, lambda: meta.update({key: _host(getattr(metadata, key, None))}))
    save()

    def extract_source(i):
        ratio = 1 if i == 20 else 2
        cache = kv_caches[i]
        row = layers.setdefault(i, {})
        seg = meta["load_segments_ca"][str(ratio)]
        cut = int(meta["positions"].flatten()[0]) // ratio
        assert cut == 126976 // ratio, cut
        row["prefix_rows"] = cut
        row["ratio"] = ratio

        def main():
            (row["compressed_cache"],) = _history(cache.ca_cache, seg, cut)

        def index():
            row["index_cache"], row["index_scales"] = _history(cache.ica_cache, seg, cut, True)

        def state():
            if cache.ca_state is not None:
                state_id = int(meta["state_block_idx"].flatten()[0])
                row["state_cache"] = _host(cache.ca_state[state_id])

        attempt(f"{i}.master", main)
        attempt(f"{i}.index", index)
        attempt(f"{i}.state", state)

    for i in (20, 2, 8, 14):
        attempt(f"layer{i}", lambda: extract_source(i))
    # Consumer layers cannot attend to SWA before the retained 140 rows.
    for i in range(20):

        def window():
            cache = kv_caches[i].swa_cache
            if cache is not None:
                row = layers.setdefault(i, {})
                row["window_cache"] = _swa(cache, meta["load_segments_swa"])
                row["swa_ring_rows"] = int(cache.shape[1])

        attempt(f"{i}.swa", window)
    save()
    print(f"[KV] rank {rank} wrote {target} bytes={target.stat().st_size} errors={len(errors)}", flush=True)
    return target
