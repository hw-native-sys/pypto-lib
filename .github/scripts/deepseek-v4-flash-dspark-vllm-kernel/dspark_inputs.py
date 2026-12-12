# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Prepare immutable rank-local parameters and the single-request decode layout."""

import json
import math
from pathlib import Path

import torch
from config import DECODE_BATCH, DECODE_SEQ, FLASH, NATIVE_DECODE
from utils import block_table, pack_nz, token_local_rope

ROUTED_BANKS = frozenset({"routed_w1", "routed_w2", "routed_w3"})
# (layer count, live blocks per layer). Each padded request has a separate filler block.
CACHE_LAYOUT = {
    "raw_kv_pool": (43, 8),
    "csa_cmp_kv": (21, 2),
    "csa_idx_kv_cache": (21, 2),
    "csa_idx_kv_scale": (21, 2),
    "hca_cmp_kv": (20, 2),
    "hca_compress_state": (20, 32),
    "csa_compress_state": (21, 8),
    "csa_inner_compress_state": (21, 8),
}


def load_checkpoint_weights(model: Path, rank: int, layout) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Pack one worker's bootstrap and decode tensors from the native checkpoint."""
    from pypto_serving.model.deepseek.weight_loader import deepseek_v4_lm_head_layout  # noqa: PLC0415
    from pypto_serving.model.deepseek_dspark.weight_loader import DSparkWeightStore  # noqa: PLC0415

    config = json.loads((model / "config.json").read_text())
    store = DSparkWeightStore(
        model_dir=str(model),
        weight_map=json.loads((model / "model.safetensors.index.json").read_text())["weight_map"],
    )
    placement = dict(
        ranks=layout.ranks, tp_size=layout.tp_size, local_rank=rank, n_routed_experts=config["n_routed_experts"]
    )
    draft = store.load_drafter_weights(**placement).tensors
    boot = {key: bank[0] for key, bank in draft.items()}
    shared = store.load_global_weights()
    head = shared["head.weight"]
    head_layout = deepseek_v4_lm_head_layout(
        vocab_size=head.shape[0], hidden_size=head.shape[1], ranks=layout.lm_head_tp_size
    )
    start = (rank % head_layout.ranks) * head_layout.vocab_per_rank
    boot["lm_head_weight"] = pack_nz(head.narrow(0, start, head_layout.vocab_per_rank).to(torch.bfloat16))
    boot["embedding_weight"] = shared["embed.weight"].to(torch.bfloat16)
    banks = store.load_stacked_layer_weights(
        **placement,
        num_hash_layers=config["num_hash_layers"],
        compress_ratios=config["compress_ratios"][:FLASH.num_hidden_layers],
        include_routed_weights=False,
    ).tensors
    target = {key: bank[0] for key, bank in banks.items()}
    for key in ("hc_head_fn", "hc_head_scale", "hc_head_base"):
        target[key] = shared[key].to(torch.float32)
    target["final_norm_w"] = shared["norm.weight"]
    return boot, target


def decode_inputs(rank: int) -> dict[str, torch.Tensor]:
    """Build the single-request RoPE and cache tables for this physical rank."""
    from pypto_serving.model.deepseek_dspark.npu_runner import (  # noqa: PLC0415
        DSPARK_COMPRESSED_BLOCK_TOKENS,
        DSPARK_DECODE_CMP_C4_TABLE_BLOCKS,
        DSPARK_DECODE_ORI_TABLE_BLOCKS,
    )

    base = {}
    for n, r in [("swa", 0), ("ratio4", 4), ("ratio128", 128)]:
        limit = NATIVE_DECODE.max_model_len
        c, s = token_local_rope(FLASH, r, torch.arange(limit), max_seq_len=limit)
        base[n + "_rope_cos_table"] = c.contiguous()
        base[n + "_rope_sin_table"] = s.contiguous()
    owner_tokens = torch.zeros(NATIVE_DECODE.ranks, dtype=torch.int32)
    owner_tokens[NATIVE_DECODE.owner_rank] = DECODE_SEQ
    base["num_tokens_per_owner"] = owner_tokens
    base["grammar_mask"] = torch.full((128, 160, 64), -1, dtype=torch.int16)
    base["valid_draft_counts"] = torch.full((DECODE_BATCH,), NATIVE_DECODE.draft_tokens, dtype=torch.int32)
    # The HCA gather schedules work for every 32 columns of its compressed page table.
    hca_pages_per_tile = 32
    hca_tiles = math.ceil(NATIVE_DECODE.max_model_len / (hca_pages_per_tile * DSPARK_COMPRESSED_BLOCK_TOKENS))
    tabs = {
        "ori": ("raw_kv_pool", DSPARK_DECODE_ORI_TABLE_BLOCKS),
        "csa_cmp": ("csa_cmp_kv", DSPARK_DECODE_CMP_C4_TABLE_BLOCKS),
        "idx": ("csa_idx_kv_cache", DSPARK_DECODE_CMP_C4_TABLE_BLOCKS),
        "hca_cmp": ("hca_cmp_kv", hca_tiles * hca_pages_per_tile),
        "hca_state": ("hca_compress_state", 32),
        "csa_state": ("csa_compress_state", 8),
        "csa_inner_state": ("csa_inner_compress_state", 8),
    }
    tp_rank = rank % NATIVE_DECODE.tp_size
    owns_request = rank - tp_rank == NATIVE_DECODE.owner_group_base
    for key, (pool_name, width) in tabs.items():
        n = CACHE_LAYOUT[pool_name][1]
        t = (n + torch.arange(DECODE_BATCH, dtype=torch.int32)).reshape(-1, 1).expand(-1, width).clone()
        if owns_request:
            t[0] = block_table(batch=1, table_blocks=width, physical_blocks=n)[0]
        base["group_" + key + "_block_table"] = t
    for key in ("group_state_slot_ids", "group_state_generations"):
        t = torch.full((DECODE_BATCH,), -1, dtype=torch.int32)
        if owns_request:
            t[0] = int(key.endswith("generations"))
        base[key] = t
    rows = DECODE_BATCH // NATIVE_DECODE.tp_size
    for local_key, group_key in [
        ("csa_cmp_block_table", "group_csa_cmp_block_table"),
        ("csa_idx_block_table", "group_idx_block_table"),
        ("hca_cmp_block_table", "group_hca_cmp_block_table"),
        ("state_slot_ids", "group_state_slot_ids"),
        ("state_generations", "group_state_generations"),
    ]:
        base[local_key] = base[group_key][tp_rank * rows : (tp_rank + 1) * rows].clone()
    return base


def scratch_shapes(layout) -> dict:
    from pypto_serving.model.deepseek_dspark.task_args import (  # noqa: PLC0415
        bootstrap_metadata_specs,
        decode_scratch_specs,
    )

    decode_shapes = {key: list(shape[1:]) for key, (shape, _) in decode_scratch_specs(layout).items()}
    boot_shapes = {key: list(shape[1:]) for key, (shape, _) in bootstrap_metadata_specs(layout).items()}
    (batch,) = boot_shapes["num_sampled"]
    draft_shapes = dict(
        initial_hidden=[layout.moe_tokens, layout.hc_mult, layout.hidden_size],
        head_hidden=[batch, layout.draft_tokens, layout.hidden_size],
        draft_token_ids=[batch, layout.draft_tokens],
        confidence_probs=[batch, layout.draft_tokens],
    )
    decode_shapes.update(("draft_" + key, shape) for key, shape in draft_shapes.items())
    boot_shapes.update(
        **draft_shapes,
        next_prefill_tokens=[batch],
        context_hidden=[NATIVE_DECODE.prompt_tokens, 3 * layout.hidden_size],
        state_tokens=[1, layout.decode_seq],
    )
    return {"bootstrap": boot_shapes, "decode": decode_shapes}
