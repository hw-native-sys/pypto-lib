# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""One reusable request slot backed by the Serving cache and state contracts."""

import json
from pathlib import Path

import torch
from pd6_geometry import serving_geometry
from v41_kv import CONTEXT, MAX_PROMPT, PAGE_SIZE, transfer_prompt

VOCAB = 129280
RANKS = 8
WIDTH, BATCH = serving_geometry()
ROWS = WIDTH + 1
TARGET_ROWS = BATCH * ROWS
PADDED_ROWS = (TARGET_ROWS + 15) // 16 * 16


def check_request(prompt, limit):
    if not 3 <= len(prompt) <= MAX_PROMPT or any(type(t) is not int or not 0 <= t < VOCAB for t in prompt):
        raise ValueError("Expected 3 to 192 V4.1 token IDs including the Engram history")
    if type(limit) is not int or not 1 <= limit <= 64:
        raise ValueError("Expected a generation limit of 1 to 64 tokens")


def accepted_tokens(count, tokens):
    if type(count) is not int or not 1 <= count <= ROWS or len(tokens) < count:
        raise ValueError(f"Invalid V4.1 acceptance count {count}")
    accepted = tokens[:count]
    if any(type(t) is not int or not 0 <= t < VOCAB for t in accepted):
        raise ValueError(f"Invalid V4.1 token IDs {accepted}")
    return accepted


def _profile_view(name, tensor):
    """Narrow Serving's rank-local allocation to the selected PD6 graph."""
    if not tensor.ndim or name.startswith("mtp_"):
        return tensor
    if name == "context_slots":
        return tensor.narrow(1, 0, TARGET_ROWS).contiguous()
    if name == "draft_table":
        return tensor.narrow(1, 0, BATCH).contiguous()
    if name in (
        "x_hc", "pre_mix", "position_ids", "request_ids", "window_slots", "window_indices",
        "c2a_slots", "c1a_slots", "target_hidden_padded",
    ):
        rows = PADDED_ROWS
    elif name in ("target_sampled_ids", "context_rope_cos", "context_rope_sin", "sampling_positions"):
        rows = TARGET_ROWS
    elif name in ("query_rope_cos", "query_rope_sin"):
        rows = BATCH * WIDTH
    elif name == "query_starts":
        rows = BATCH + 1
    else:
        rows = BATCH
    return tensor.narrow(0, 0, rows)


def _bind_private_index(values, pages, device):
    # transfer_prompt copies every live index row into the private pools.
    # No complete native pages are borrowed, including physical page zero.
    values["native_complete"] = torch.zeros(BATCH, dtype=torch.int32, device=device)
    values["native_c1a_lookup"] = torch.zeros(pages, dtype=torch.int32, device=device)
    for layer in (2, 8, 14, 20):
        family, stride = ("c1a", 58368) if layer == 20 else ("c2a", 65536)
        values[f"native_history_{layer}"] = torch.zeros_like(values[family + "_index_block_table"])
        values[f"native_raw_{layer}"] = torch.zeros((1, stride), dtype=torch.uint8, device=device)


def _reserve(checkpoint, rank, device):
    import decode_fwd as abi
    from pypto_serving.model.deepseek_v41.cache_pools import plan_decode_cache_pools
    from pypto_serving.model.deepseek_v41.dspark_resources import DSparkResourceLayout, allocate_dspark_host_resources
    from pypto_serving.model.deepseek_v41.task_args import build_cache_groups
    from pypto_serving.model.deepseek_v41.weight_loader import plan_layers
    from rope_tables import prepare_decode_rope_tables

    layers = plan_layers(json.loads((Path(checkpoint) / "config.json").read_text()))
    groups = build_cache_groups(layers, CONTEXT, dp_size=RANKS, request_slots=1)
    plan = plan_decode_cache_pools(
        layers, groups, max_seq_len=CONTEXT, request_slots=1, primary_num_blocks=groups[0].max_blocks_per_seq,
        abi=abi, max_prefill_tokens=CONTEXT,
    )
    layout = DSparkResourceLayout(RANKS, CONTEXT, vocab_size=VOCAB, draft_tokens=WIDTH)
    resources = allocate_dspark_host_resources(layout, pipeline_slots=1)
    slot = resources.decode_slot(0)
    slot.workspace["state_block_table"].fill_(-1)
    for table in slot.cache_tables.values():
        table.fill_(-1)
    if rank == 0:
        resources.state.bind_request(0, 0, slot=0, generation=1)
        slot.workspace["state_block_table"][0, 0, 0] = 0
        for name in ("window", "c2a", "c1a"):
            pages = plan.group_blocks[getattr(plan.family_groups, name)]
            slot.cache_tables["target_" + name][0, 0, :pages] = torch.arange(pages, dtype=torch.int32)
        slot.cache_tables["draft"][0, :, 0] = torch.arange(3, dtype=torch.int32)

    values = {name: _profile_view(name, tensor[rank]).to(device) for name, tensor in slot.workspace.items()}
    for name in layout.state_shapes:
        values[name] = _profile_view(name, resources.state[name][rank]).to(device)
    for key, table in slot.cache_tables.items():
        values[key + "_table"] = _profile_view(key + "_table", table[rank]).to(device)
    values["c2a_index_block_table"] = values["target_c2a_table"]
    values["c1a_index_block_table"] = values["target_c1a_table"]
    _bind_private_index(values, plan.physical_group_blocks[plan.family_groups.c1a], device)
    values["sample_logits_buf"] = torch.zeros((PADDED_ROWS, VOCAB), dtype=torch.float32, device=device)
    values["qkv_rope_tables"] = prepare_decode_rope_tables(CONTEXT).to(device)
    values["draft_rope_table"] = values["qkv_rope_tables"][0]
    values["rank"] = rank
    values["local_moe_tokens"] = values["attention_count"] = ROWS if rank == 0 else 0
    values["draft_window_cache"] = torch.zeros((3, 48, PAGE_SIZE, 1, 528), device=device, dtype=torch.uint8)
    pools = {"draft_window_cache", "sample_logits_buf"}
    for spec in plan.buffers:
        dtype = torch.uint8 if spec.dtype == torch.float8_e8m0fnu else spec.dtype
        values[spec.name] = torch.zeros(spec.shape[1:], dtype=dtype, device=device).view(spec.dtype)
        pools.add(spec.name)
    return values, pools, plan, layers, resources.state, layout.engram_history


class RequestState:
    def __init__(self, checkpoint, kernel, rank, device, weights):
        self.rank = rank
        values, pools, self.plan, self.layers, self.host, self.history = _reserve(checkpoint, rank, device)
        if values.keys() & weights.keys():
            raise ValueError("Request storage aliases a resident weight name")
        self.pools = pools & kernel.inputs
        self.defaults = {
            name: value.detach().cpu().clone() for name, value in values.items()
            if name in kernel.inputs and name not in pools and torch.is_tensor(value)
            and name not in ("qkv_rope_tables", "draft_rope_table")
        }
        values.update(weights)
        self.values = {name: values[name] for name in kernel.inputs}
        self.addresses = {k: self._binding(v) for k, v in self.values.items() if torch.is_tensor(v)}
        self.generation = 0
        self.active = False
        self.reencoded = 0

    @staticmethod
    def _binding(value):
        return value.data_ptr(), value.device, value.dtype, value.shape, value.stride()

    def verify(self):
        if any(self._binding(self.values[name]) != saved for name, saved in self.addresses.items()):
            raise RuntimeError("Captured request storage changed")

    def begin(self, prompt, anchor, pages, *, allow_requantize):
        if self.active:
            raise RuntimeError("Previous V4.1 request has not retired")
        self.verify()
        if self.generation:
            for key in self.pools:
                self.values[key].view(torch.uint8).zero_()
            for key, default in self.defaults.items():
                self.values[key].copy_(default)
        self.generation += 1
        self.reencoded = 0
        if self.rank == 0:
            check_request(prompt, 1)
            if type(anchor) is not int or not 0 <= anchor < VOCAB:
                raise ValueError("Missing or invalid native prefill sample")
            self.reencoded = transfer_prompt(
                pages, self.values, self.plan, self.layers, len(prompt), allow_requantize=allow_requantize,
            )
            # Publish the generation only after the final live page has arrived.
            self.host.reset_slot(0, 0, generation=self.generation)
            self.host.bind_request(0, 0, slot=0, generation=self.generation)
            self.host.initialize_slot(
                0, 0, generation=self.generation, prompt_length=len(prompt), anchor_token=anchor,
                position_limit=CONTEXT, engram_history=list(reversed(prompt[-self.history:])),
            )
            for name in ("state_tokens", "state_meta", "generations"):
                self.values[name].copy_(_profile_view(name, self.host[name][0]))
        self.active = True

    def finish(self, generation):
        if not self.active or generation != self.generation:
            raise RuntimeError("Cannot retire a stale V4.1 request")
        self.active = False
