# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Translate one V4.1 serving snapshot request to the replicated low-latency TP input ABI."""

from __future__ import annotations

import math
from pathlib import Path

import torch

from scripts.v41_dspark_eval import data_io as capture
from scripts.v41_dspark_eval.serving_dump import load_reference_trace

from .scenario import SUPPORTED_CONTEXTS, WIDTH


def _load_pool(directory, manifest, name, rank, shape, dtype=torch.uint8):
    """Check the byte extents before the LZ4 reader decompresses directly into the CPU allocation."""
    layout = manifest["pool_layouts"][name]
    size = math.prod(shape) * dtype.itemsize
    if (layout["storage"] != "device_stacked" or layout["shape"] != [manifest["world_size"], *shape]
            or layout["dtype"] != str(dtype) or layout["bytes"] != manifest["world_size"] * size):
        raise ValueError(f"Invalid snapshot pool geometry for {name}")
    shards = [item for item in layout["shards"] if item["worker"] == rank]
    if (len(shards) != 1 or shards[0]["shape"] != list(shape) or shards[0]["bytes"] != size
            or shards[0]["dtype"] != str(dtype)):
        raise ValueError(f"Invalid {name} shard for rank {rank}")
    return capture.load_rank_shard_to_cpu(directory / "pools" / name, layout, rank)


def _pages(table, capacity, name):
    ids = table.long()
    if (not ids.numel() or ids.min() < 0 or ids.max() >= capacity or ids.unique().numel() != ids.numel()):
        raise ValueError(f"Invalid or aliased page in {name}")
    return ids


def _widen_cache(rows, *, compressed):
    """Keep KV payload bytes and decode the source's FP8 factors to the lowlat BF16 layout."""
    width, groups = (256, 32) if compressed else (512, 16)
    if rows.dtype != torch.uint8 or rows.shape[-1] != width + groups:
        raise ValueError("Expected packed V4.1 serving KV rows")
    dtype = torch.float8_e4m3fn if compressed else torch.float8_e8m0fnu
    factors = rows[..., width:].view(dtype).float().bfloat16()
    if not factors.isfinite().all():
        raise ValueError("Non-finite factor in live KV rows")
    return torch.cat((rows[..., :width], factors.view(torch.uint8)), dim=-1)


def _window(source, tables, dst_pages, anchor):
    """Relocate the last 128 committed rows across independent source and destination rings."""
    layers, pages, block, _, _ = source.shape
    out = torch.zeros((layers, dst_pages * block, 1, 544), dtype=torch.uint8)
    out[..., 512:].view(torch.bfloat16).fill_(1)
    positions = torch.arange(max(0, anchor - 128), anchor)
    for layer in range(layers):
        ids = _pages(tables[layer], pages, "window")
        if len(ids) < 2:
            raise ValueError("Window needs at least two pages")
        rows = source[layer, ids[(positions // block) % len(ids)], positions % block]
        out[layer, positions % (dst_pages * block)] = _widen_cache(rows, compressed=False)
    return out.view(layers, dst_pages, block, 1, 544)


def _prefix(source, c2a, c1a, c2a_pages, dst_pages, anchor, name):
    """Map three C2A sources and one two-unit C1A source to dense logical page numbers."""
    compressed = name == "compressed_cache_pool"
    scale = name == "index_cache_scale_pool"
    size = 320 if compressed else source.shape[-1]
    out = torch.full((5 * dst_pages, 64, 1, size), 127 if scale else 0, dtype=torch.uint8)
    if compressed:
        out[..., 256:].view(torch.bfloat16).fill_(1)
    for layer in range(4):
        ids, units, live = (c2a, 1, anchor // 2) if layer < 3 else (c1a, 2, anchor)
        needed = (live + 64 * units - 1) // (64 * units)
        if needed > min(len(ids), dst_pages):
            raise ValueError(f"Incomplete committed prefix for {name}")
        start = layer * c2a_pages
        indices = start + (ids[:needed, None] * units + torch.arange(units)).flatten()
        rows = source.view(torch.uint8).index_select(0, indices).flatten(0, 1)[:live]
        dest = out.narrow(0, layer * dst_pages, dst_pages * units).flatten(0, 1)
        dest[:live].copy_(_widen_cache(rows, compressed=True) if compressed else rows)
    return out.view(source.dtype)


def _restore_pools(directory, manifest, host, rank, request, window_pages, dst_pages, anchor):
    g = manifest["pool_geometry"]
    window, draft = g["window_pages_per_source"], g["draft_blocks_per_layer"]
    c2a_pages, c1a_pages = g["c2a_pages_per_source"], g["c1a_pages_per_source"]
    state_slots = g["state_slots_per_source"]
    units = 3 * c2a_pages + 2 * c1a_pages
    c2a = _pages(host["target_c2a_table"][rank, request], c2a_pages, "C2A")
    c1a = _pages(host["target_c1a_table"][rank, request], c1a_pages, "C1A")
    for table, key in ((c2a, "c2a_index_block_table"), (c1a, "c1a_index_block_table")):
        if not torch.equal(host[key][rank, request], table):
            raise ValueError(f"Index and KV pages disagree for {key}")

    def load(name, shape, dtype=torch.uint8):
        return _load_pool(directory, manifest, name, rank, shape, dtype)

    target_tables = host["target_window_table"][rank, request].expand(40, -1)
    draft_tables = host["draft_table"][rank, :, request]
    target_pool = load("window_cache_pool", (40 * window, 128, 1, 528)).unflatten(0, (40, window))
    draft_pool = load("draft_window_cache", (3, draft, 128, 1, 528))
    block = _pages(host["state_block_table"][rank, request], state_slots, "state").item()
    state = load("state_cache_pool", (3 * state_slots, 8, 1024), torch.float32)
    result = {
        "window_cache_pool": _window(target_pool, target_tables, window_pages, anchor).flatten(0, 1),
        "draft_window_cache": _window(draft_pool, draft_tables, window_pages, anchor),
        "state_cache_pool": state[block::state_slots].clone(),
    }
    for name, size, dtype in (
        ("compressed_cache_pool", 288, torch.uint8),
        ("index_cache_pool", 64, torch.uint8),
        ("index_cache_scale_pool", 4, torch.float8_e8m0fnu),
    ):
        source = load(name, (units, 64, 1, size), dtype)
        result[name] = _prefix(source, c2a, c1a, c2a_pages, dst_pages, anchor, name)
    return result


def _reference(directory, manifest, rank, slot, generation, anchor):
    """Flatten the selected serving stream across K=3 boundaries, omitting padded IDs."""
    if not manifest["verify_steps"]:
        return []
    trace = load_reference_trace(directory, manifest)
    tokens = []
    for step in trace["steps"]:
        # The dump compacts post_state into batch order. Follow the slot across row reordering.
        inputs = step["inputs"]
        matches = (inputs["slot_ids"][rank] == slot).nonzero().flatten()
        if len(matches) != 1 or int(inputs["generations"][rank, matches.item()]) != generation:
            raise ValueError(f"Reference lost the selected request at step {step['step']}")
        request = matches.item()
        out = step["outputs"]
        count = int(out["accepted_counts"][rank, request])
        row = out["accepted_ids"][rank, request]
        if not 1 <= count <= len(row):
            raise ValueError("Invalid reference acceptance count")
        prefix = row[:count].tolist()
        if min(prefix) < 0 or max(prefix) >= capture.MODEL_VOCAB_SIZE:
            raise ValueError("Invalid accepted token in reference trace")
        tokens.extend(prefix)
        post = step["post_state"]
        current = post["state_meta"][rank, request]
        # feeef's legacy DSpark serving ABI publishes a one-step post-state
        # snapshot repeatedly while its resident decode state advances.  The
        # accepted IDs remain the authoritative reference stream.  Keep the
        # strict state transition check for newer ABIs and only relax the
        # stale-anchor fields for this explicitly identified producer.
        stale_feeef = str(manifest.get("dump_config", {}).get("capture_pins", {}).get("pypto_lib", "")).startswith("feeef1fb")
        valid = (int(current[capture.STATE_VALID]) == 1 and int(current[capture.STATE_GENERATION]) == generation)
        position = (int(current[capture.STATE_ANCHOR]) == anchor + len(tokens)
                    and int(current[capture.STATE_COMMITTED]) == anchor + len(tokens)
                    and int(post["state_tokens"][rank, request, 0]) == prefix[-1])
        if not valid or (not position and not stale_feeef):
            raise ValueError(f"Reference state disagrees at step {step['step']}")
    return tokens


def _engram_inputs(manifest, host):
    mode = manifest["engram_mode"]
    _, parallel, rows = capture.engram_layout(mode)
    shard = math.ceil(rows / capture.WORLD_SIZE)
    token_map = host["engram_token_map"]
    pad = capture.ENGRAM_PAD_TOKEN_ID
    tables = capture.EngramHashTables(
        mode, shard * capture.WORLD_SIZE, parallel, shard, pad, int(token_map[pad]), token_map,
        host["engram_multipliers"], host["engram_primes"], host["engram_offsets"],
    )
    digest = capture.engram_hash_identity(tables)
    if digest != manifest["engram_hash_identity"] or digest != manifest["dump_config"]["engram_hash_identity"]:
        raise ValueError("Snapshot Engram inputs do not match the recorded full tables")
    return tables.as_dict()


def _step_inputs(data, tokens, anchor):
    """Hash both layers with newest-first history and pad unused lookups with -1."""
    tables = data["engram"]
    raw = torch.tensor(data["history"][::-1] + tokens, dtype=torch.long)
    if min(tokens) < 0 or max(tokens) >= capture.MODEL_VOCAB_SIZE:
        raise ValueError("Invalid input token")
    windows = raw.unfold(0, 4, 1).flip(-1)
    blocked = (windows < 0).cummax(dim=1).values
    mapped = tables["engram_token_map"][windows.masked_fill(blocked, capture.ENGRAM_PAD_TOKEN_ID)]
    products = mapped[None] * tables["engram_multipliers"][:, None]
    rolling = products[..., 0]
    hashes = []
    for shift in range(1, 4):
        rolling = rolling ^ products[..., shift]
        hashes.append(rolling)
    values = torch.stack(hashes, dim=-1).repeat_interleave(8, dim=-1)
    ids = values % tables["engram_primes"][:, None] + tables["engram_offsets"][:, None]
    padded = torch.full((2, 16, 24), -1, dtype=torch.int32)
    padded[:, :len(tokens)] = ids
    return {
        "engram_ids": padded.reshape(-1, 1),
        "sampling_positions": torch.arange(anchor + 1, anchor + 1 + WIDTH, dtype=torch.int32),
    }


def update_inputs(data, *, accepted: list[int], state_tokens: torch.Tensor, anchor: int) -> dict[str, torch.Tensor]:
    """Advance one request and refresh inputs for graphs with host-side hashing."""
    tokens = state_tokens.reshape(-1).tolist()
    if (not 1 <= len(accepted) <= WIDTH or len(tokens) != WIDTH or accepted[-1] != tokens[0]
            or min(accepted) < 0 or max(accepted) >= capture.MODEL_VOCAB_SIZE
            or anchor != data["current_anchor"] + len(accepted)):
        raise ValueError("Accepted stream, next anchor and recurrent state disagree")
    data["history"] = (accepted[-2::-1] + [data["current_token"]] + data["history"])[:3]
    data["current_token"], data["current_anchor"] = tokens[0], anchor
    if "engram_token_map" in data["tensors"]:
        return {}
    updated = _step_inputs(data, tokens, anchor)
    data["tensors"].update(updated)
    return updated


def prepare_snapshot(snapshot_dir: Path, *, rank: int = 0, request: int = 0, steps: int = 110) -> dict:
    """Prepare one CPU replica. The driver uploads it identically to every TP rank."""
    from models.deepseek_v4_1_flash_lowlat import decode_fwd_lowlat as model

    directory = Path(snapshot_dir)
    manifest, state, host = capture.load_snapshot_metadata(directory)
    g, config = manifest["pool_geometry"], manifest["dump_config"]
    if (manifest["format"] != "v41_dspark_snapshot_v1" or manifest["world_size"] != capture.WORLD_SIZE
            or not manifest["snapshot_id"] or not config["checkpoint_identity"]
            or (g["n_layers"], g["draft_layers"], g["c2a_sources"], g["c1a_sources"]) != (40, 3, 3, 1)):
        raise ValueError("Expected a full V4.1 serving snapshot")
    if not 0 <= rank < manifest["world_size"] or not 0 <= request < g["requests_per_rank"] or steps < 1:
        raise ValueError("Invalid source rank, request or decode steps")
    slot = int(host["slot_ids"][rank, request])
    if not 0 <= slot < state["state_meta"].shape[1]:
        raise ValueError("Invalid snapshot slot")
    header = state["state_meta"][rank, slot]
    if g["prompt_tokens"] not in SUPPORTED_CONTEXTS:
        raise ValueError("Only independent 16K, 128K and 256K serving captures are supported")
    anchor = int(header[capture.STATE_ANCHOR])
    generation = int(host["generations"][rank, request])
    if (header[capture.STATE_VALID] != 1 or header[capture.STATE_GENERATION] != generation
            or header[capture.STATE_COMMITTED] != anchor or anchor < g["prompt_tokens"]
            or anchor + 1 != g["dump_seq_lens"][rank * g["requests_per_rank"] + request]):
        raise ValueError("Snapshot position or generation does not match the selected request")
    token = int(state["state_tokens"][rank, slot, 0])
    history = header[capture.STATE_ENGRAM_HISTORY_START:][:3].tolist()
    if len(history) != 3 or min(history) < -1 or max(history) >= capture.MODEL_VOCAB_SIZE:
        raise ValueError("Invalid Engram history")
    data = {
        "engram": _engram_inputs(manifest, host),
        "history": history, "current_token": token, "current_anchor": anchor,
        "reference_tokens": _reference(directory, manifest, rank, slot, generation, anchor),
    }

    specs = {s.name: s for s in model.build_tensor_specs(start_pos=anchor, decode_steps=steps)}
    limit = specs["freqs_cos"].shape[-2]
    temperature, top_p = float(manifest["temperature"]), float(manifest["top_p"])
    # Serving stores a signed 64-bit seed. Lowlat hashes only the low 32 bits.
    source_seed = int(host["sampling_seeds"][rank, request])
    seed = int(host["sampling_seeds"][rank, request].int())
    data["metadata"] = {
        "snapshot_id": manifest["snapshot_id"], "checkpoint_identity": config["checkpoint_identity"],
        "engram_hash_identity": manifest["engram_hash_identity"], "model_source_identity": config["model_source_identity"],
        "rank": rank, "request": request, "prompt_tokens": g["prompt_tokens"], "steps": steps,
        "anchor": anchor, "limit": limit, "temperature": temperature, "top_p": top_p, "seed": seed,
        "source_seed": source_seed,
    }
    tensors = {name: specs[name].init_value[0].clone() for name in (
        "target_window_table", "target_c2a_table", "target_c1a_table", "c2a_index_block_table",
        "c1a_index_block_table", "state_block_table", "draft_table", "freqs_cos", "freqs_sin",
    )}
    # Start with the committed anchor. The first lowlat call generates its own seven dense proposals.
    meta = torch.zeros(specs["state_meta"].shape[1:], dtype=torch.int32)
    meta[0, :6] = torch.tensor([1, generation, anchor, anchor, 0, limit])
    tokens = torch.zeros((1, WIDTH), dtype=torch.int64)
    tokens[0, 0] = token
    tensors.update(
        slot_ids=torch.zeros(1, dtype=torch.int32), generations=torch.tensor([generation], dtype=torch.int32),
        state_meta=meta, state_tokens=tokens, zero_prefill_tokens=torch.zeros(1, dtype=torch.int64),
        draft_cos=tensors["freqs_cos"][0], draft_sin=tensors["freqs_sin"][0],
        sampling_temperatures=torch.full((WIDTH,), temperature, dtype=torch.float32),
        sampling_top_ps=torch.full((WIDTH,), top_p, dtype=torch.float32),
        sampling_top_ks=torch.zeros(WIDTH, dtype=torch.int32),
        sampling_seeds=torch.full((WIDTH,), seed, dtype=torch.int32),
    )
    if "engram_token_map" in specs:
        # Newer models hash the anchor and proposals using a newest-first history on the device.
        start = model.STATE_ENGRAM_HISTORY_START
        meta[0, start:start + len(history)] = torch.tensor(history, dtype=meta.dtype)
        tensors.update(data["engram"])
    else:
        tensors.update(_step_inputs(data, [token], anchor))
    tensors.update(_restore_pools(
        directory, manifest, host, rank, request,
        tensors["target_window_table"].size(-1), tensors["target_c2a_table"].size(-1), anchor,
    ))
    for name, value in tensors.items():
        spec = specs[name]
        if list(value.shape) != list(spec.shape[1:]) or value.dtype != spec.dtype:
            raise ValueError(f"Unexpected lowlat input {name} shape or dtype")
    data["tensors"] = tensors
    return data
