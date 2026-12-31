# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Copy vLLM V4.1 pages into the rank-local PyPTO decode pools."""

import re
from math import prod

import torch

PAGE_SIZE = 128
CONTEXT = 256
MAX_PROMPT = 192


def _requantize(payload, scales, codes, missing, *, allow_requantize):
    """Minimize squared error per 16-value group, preserving the sign of zero."""
    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float64)
    # Prefer even E2M1 mantissas at midpoints. Then prefer the closest E4M3 scale.
    order = torch.tensor([0, 2, 4, 6, 1, 3, 5, 7])
    choices = torch.arange(127, dtype=torch.uint8).view(torch.float8_e4m3fn).double()
    candidates = choices[:, None, None] * levels[order]
    for chunk in missing.split(32):
        row, group = chunk.T
        original = payload[row, group]
        raw = torch.stack((original & 15, original >> 4), -1).flatten(1)
        scale = scales[row, group].double()
        target = levels[(raw & 7).long()] * scale[:, None]
        errors, best = (candidates - target[:, None, :, None]).abs().min(-1)
        loss = errors.square().sum(-1)
        minimum = loss.amin(-1, keepdim=True)
        reject = loss != minimum
        index = (choices - scale[:, None]).abs().masked_fill(reject, float("inf")).argmin(-1)
        selected = torch.arange(len(index)), index
        if allow_requantize is not True:
            # Half of the smallest positive E4M3 scale. Permit rounding only
            # on underflow, and check every reconstructed E2M1 value.
            bound = torch.zeros_like(scale)
            if allow_requantize == "bounded":
                bound[scale <= 2**-10] = 2**-11
            if (errors[selected].amax(-1) > bound).any():
                raise ValueError("Compressed KV conversion exceeds error bound; see --allow-requantize")
        nibbles = order[best[selected]].byte() | (raw & 8)
        payload[row, group] = nibbles[:, ::2] | (nibbles[:, 1::2] << 4)
        codes[row, group] = index.byte()


def pack_rows(rows, *, compressed=False, allow_requantize=False):
    """Return packed rows and the number of compressed groups re-encoded."""
    from quant import encode_e8m0, pack_quantized_cache

    width = 256 if compressed else 512
    if rows.device.type != "cpu" or rows.dtype != torch.uint8 or rows.shape[-1] != (320 if compressed else 544):
        raise ValueError("Expected native CPU UINT8 KV rows of width 320 or 544")
    payload = rows[..., :width].contiguous()
    scales = rows[..., width:].contiguous().view(torch.bfloat16).float()
    if not torch.isfinite(scales).all() or (scales < 0).any():
        raise ValueError("Invalid native KV scale")
    if compressed:
        codes = scales.to(torch.float8_e4m3fn)
        missing = (codes.float() != scales).reshape(-1, 32).nonzero()
        if len(missing):
            # Do not mutate borrowed pages. Only unrepresentable groups change.
            payload = payload.clone()
            _requantize(
                payload.view(-1, 32, 8), scales.view(-1, 32), codes.view(torch.uint8).view(-1, 32),
                missing, allow_requantize=allow_requantize,
            )
        return pack_quantized_cache(payload, codes), len(missing)

    zeros = scales == 0
    payload = payload.view(torch.float8_e4m3fn)
    if zeros.any():
        if (payload.float().unflatten(-1, (-1, 32))[zeros] != 0).any():
            raise ValueError("Zero native scale with nonzero window payload")
        scales = scales.masked_fill(zeros, 1.0)
    codes = encode_e8m0(scales).view(torch.float8_e8m0fnu)
    if not torch.equal(codes.float(), scales):
        raise ValueError("Window KV requires an exact E8M0 scale")
    return pack_quantized_cache(payload, codes), 0


def _source(name, component):
    """Map a native cache tensor to a logical family and layer."""
    match = re.search(r"(?:^|\.)(layers|mtp)\.(\d+)\.", name)
    if match is None:
        return None
    layer = int(match[2])
    if name.endswith(".swa_cache") and component == 0:
        return ("draft" if match[1] == "mtp" else "window"), layer
    if match[1] == "layers":
        if name.endswith(".long_kv_cache") and component == 0:
            return "compressed_cache_pool", layer
        if name.endswith(".indexer.k_cache") and component in (0, 1):
            return ("index_cache_scale_pool" if component else "index_cache_pool"), layer
        if name.endswith(".compressor.state_cache") and component == 0:
            return "state_cache_pool", layer
    return None


def capture_pages(worker, request):
    """Read only committed pages, after the native prefill sample completes."""
    groups = worker.model_runner.kv_cache_config.kv_cache_groups
    modules = worker.vllm_config.compilation_config.static_forward_context
    count = (len(request.prompt_token_ids) + PAGE_SIZE - 1) // PAGE_SIZE
    pages = {}
    for group, blocks in zip(groups, request.block_ids, strict=True):
        for name in group.layer_names:
            cache = getattr(modules.get(name), "kv_cache", None)
            tensors = cache if isinstance(cache, (tuple, list)) else (cache,)
            for component, tensor in enumerate(tensors):
                source = _source(name, component)
                if source is None or not isinstance(tensor, torch.Tensor):
                    continue
                live = blocks[:1 if source[0] == "state_cache_pool" else count]
                if len(set(live)) != len(live):
                    raise ValueError(f"Aliased live pages for {name}")
                for logical, physical in enumerate(live):
                    key = (*source, logical)
                    if not 0 < physical < tensor.shape[0] or key in pages:
                        raise ValueError(f"Invalid or duplicate live page for {key}")
                    pages[key] = tensor[physical].detach().cpu().contiguous()
    return pages


def _source_view(pool, shapes, source):
    if not pool.is_contiguous() or pool.numel() != sum(map(prod, shapes)):
        raise ValueError("Cache pool does not match the Serving plan")
    offset = sum(map(prod, shapes[:source]))
    return pool.view(-1).narrow(0, offset, prod(shapes[source])).view(shapes[source])


def transfer_prompt(pages, values, plan, layers, length, *, allow_requantize=False):
    """Populate one slot. Keep all unused rows untouched until the slot resets."""
    if not 1 <= length <= MAX_PROMPT:
        raise ValueError("Expected a prompt of 1 to 192 tokens")
    count = (length + PAGE_SIZE - 1) // PAGE_SIZE
    sources = [layer.layer_id for layer in layers if layer.kv_source == layer.layer_id]
    rings = [layer.layer_id for layer in layers if layer.mode == "c2a_full"]
    families = ("compressed_cache_pool", "index_cache_pool", "index_cache_scale_pool")
    expected = {("state_cache_pool", i, 0) for i in rings}
    for block in range(count):
        expected.update(("draft", i, block) for i in range(3))
        expected.update(("window", i, block) for i in range(len(layers)))
        expected.update((kind, i, block) for kind in families for i in sources)
    if pages.keys() != expected:
        raise ValueError(f"Invalid native page set {sorted(expected ^ pages.keys())[:6]}")

    for source, layer in enumerate(rings):
        ring = pages["state_cache_pool", layer, 0]
        if ring.dtype != torch.float32 or ring.numel() != 32 * 1024:
            raise ValueError("Invalid compressor ring")
        shapes = plan.source_shapes("state_cache_pool")
        dest = _source_view(values["state_cache_pool"], shapes, source)[0]
        if dest.shape != (8, 1024) or dest.dtype != torch.float32:
            raise ValueError("Unexpected compressor state capacity")
        positions = torch.arange(max(0, length - 8), length)
        retained = torch.zeros_like(dest, device="cpu")
        retained[positions % 8] = ring.view(32, 1024)[positions % 32]
        dest.copy_(retained)

    window_shapes = plan.source_shapes("window_cache_pool")
    if len(set(map(tuple, window_shapes))) != 1:
        raise ValueError("Expected uniform window cache capacity")
    window = values["window_cache_pool"].view(len(layers), *window_shapes[0])
    changed = 0
    for block in range(count):
        live = min(length - PAGE_SIZE * block, PAGE_SIZE)
        for family, pool in (("window", window), ("draft", values["draft_window_cache"])):
            for first in range(0, len(pool), 8):
                stop = min(first + 8, len(pool))
                rows = torch.stack([
                    pages[family, i, block].view(torch.uint8).view(PAGE_SIZE, 544)[:live]
                    for i in range(first, stop)
                ])
                packed, _ = pack_rows(rows)
                dest = pool[first:stop, block, :live]
                dest.copy_(packed.view_as(dest))

        for source, layer in enumerate(sources):
            for name in families:
                shapes = plan.source_shapes(name)
                pool = _source_view(values[name], shapes, source)
                rows = pool.shape[1]
                used = live * rows // PAGE_SIZE
                width = {"compressed_cache_pool": 320, "index_cache_pool": 64, "index_cache_scale_pool": 4}[name]
                raw = pages[name, layer, block].view(torch.uint8).view(rows, width)[:used]
                if name == "compressed_cache_pool":
                    raw, n = pack_rows(raw, compressed=True, allow_requantize=allow_requantize)
                    changed += n
                dest = pool[block, :used].view(torch.uint8)
                dest.copy_(raw.view_as(dest))
    return changed
