# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Checkpoint loading and resident packed execution for Qwen3.5-0.8B."""
import json
from math import prod
from pathlib import Path

import torch
from pypto.pypto_core import passes
from pypto.runtime import ChipWorker, ExecutionMode, RunConfig
from safetensors import safe_open

from models.qwen3_5_0_8b.forward import OWNER_RUN_STRIDE, VOCAB, clear_owner, fork_owner, forward
from models.qwen3_5_0_8b.projection import ROW_TILE

# tiling
PREFILL_TILE = 128


def load_weights(path):
    path = Path(path)
    config = json.loads((path / "config.json").read_text())["text_config"]
    layers = ["linear_attention"] * 3 + ["full_attention"]
    architecture = {
        "model_type": "qwen3_5_text", "layer_types": layers * 6, "hidden_size": 1024,
        "intermediate_size": 3584, "vocab_size": VOCAB, "tie_word_embeddings": True,
        "num_attention_heads": 8, "num_key_value_heads": 2, "head_dim": 256, "attn_output_gate": True,
        "linear_num_key_heads": 16, "linear_num_value_heads": 16, "linear_key_head_dim": 128,
        "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4, "rms_norm_eps": 1e-6,
        "hidden_act": "silu", "attention_bias": False,
    }
    for name, expected in architecture.items():
        if config.get(name) != expected:
            raise ValueError(f"Unsupported Qwen3.5-0.8B configuration for {name}: {config.get(name)!r}")
    rope = config["rope_parameters"]
    if (rope["rope_type"], rope["rope_theta"], rope["partial_rotary_factor"]) != ("default", 10_000_000, 0.25):
        raise ValueError("Expected Qwen3.5-0.8B text rotary frequencies")
    weights = {}
    prefix = "model.language_model."
    for shard in sorted(path.glob("*.safetensors")):
        with safe_open(shard, framework="pt") as reader:
            for key in reader.keys():
                if key.startswith(prefix):
                    weights[key[len(prefix):]] = reader.get_tensor(key).bfloat16()
    yield weights.pop("embed_tokens.weight")

    def collect(names, indices, transform=None):
        tensors = []
        for i in indices:
            parts = [weights.pop(f"layers.{i}.{n}") for n in names.split()]
            value = parts[0] if len(parts) == 1 else torch.cat(parts)
            tensors.append(transform(value) if transform else value)
        return torch.stack(tensors)

    def scale(v):
        return v.float() + 1

    all_layers = range(24)
    linear = [i for i in all_layers if i % 4 != 3]
    full = range(3, 24, 4)
    yield collect("input_layernorm.weight", all_layers, scale)
    yield collect("post_attention_layernorm.weight", all_layers, scale)
    yield collect("mlp.gate_proj.weight mlp.up_proj.weight", all_layers)
    yield collect("mlp.down_proj.weight", all_layers)
    yield collect(" ".join(f"linear_attn.in_proj_{n}.weight" for n in ("qkv", "z", "b", "a")), linear)
    yield collect("linear_attn.conv1d.weight", linear, lambda v: v[:, 0].T)
    yield collect("linear_attn.A_log", linear, lambda v: -v.float().exp())
    yield collect("linear_attn.dt_bias", linear, lambda v: v.float())
    yield collect("linear_attn.norm.weight", linear)
    yield collect("linear_attn.out_proj.weight", linear)
    yield collect(" ".join(f"self_attn.{n}_proj.weight" for n in ("q", "k", "v")), full)
    yield collect("self_attn.q_norm.weight", full, scale)
    yield collect("self_attn.k_norm.weight", full, scale)
    yield collect("self_attn.o_proj.weight", full)
    yield scale(weights.pop("norm.weight"))[None]


class Model:
    wide_prefill_kernel = None
    packed_prefill_limit = PREFILL_TILE
    forward_kernel = staticmethod(forward)
    clear_kernel = staticmethod(clear_owner)
    fork_kernel = staticmethod(fork_owner)
    load_weights = staticmethod(load_weights)
    linear_layers, attention_layers, conv_width, state_width, kv_heads = 18, 6, 6144, 2048, 2

    def __init__(
        self, checkpoint, capacity, device=0, *, slots=1, page_size=32, num_pages=None,
        graph=False, prefill_graph=False, forkable=False, memory_utilization=None,
    ):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("capacity must be positive")
        if type(slots) is not int or slots < 1 or type(page_size) is not int or page_size < 16 or page_size % 16:
            raise ValueError("Expected positive slots and a page size divisible by 16")
        self.slots = slots
        self.page_size = page_size
        self.blocks = (capacity + page_size - 1) // page_size
        pages = self.blocks * slots if num_pages is None else num_pages
        if type(pages) is not int or pages < 1:
            raise ValueError("Expected a positive page pool size")
        self.num_pages = pages
        self.table = torch.arange(slots * self.blocks, dtype=torch.int32).view(slots, self.blocks)
        self.capacity = capacity
        self.position = 0
        self.failed = False
        config = RunConfig(execution_mode=ExecutionMode.ONBOARD, device_id=device)
        runtime = "host_build_graph"
        with passes.PassContext([], runtime=passes.runtime_kind_from_name(runtime)):
            compiled = self.forward_kernel.compile(config=config)
            wide = self.wide_prefill_kernel.compile(config=config) if self.wide_prefill_kernel else None
            clear = self.clear_kernel.compile(config=config)
            fork = self.fork_kernel.compile(config=config) if forkable else None
        self.graph = graph
        self.prefill_graph = prefill_graph
        if graph or prefill_graph:
            from models.qwen3_5_0_8b.capture import CaptureWorker
            self.worker = CaptureWorker(device)
        else:
            self.worker = ChipWorker(config=config, runtime=runtime)
        try:
            self.program = self.worker.register(compiled)
            self.wide_program = self.worker.register(wide) if wide is not None else None
            self.clear = self.worker.register(clear)
            self.fork = self.worker.register(fork) if fork is not None else None
            self.weights = [self.upload(t) for t in self.load_weights(checkpoint)]
            inv = 1.0 / (10000000 ** (torch.arange(0, 64, 2).float() / 64))
            angles = torch.outer(torch.arange(capacity).float(), inv)
            self.weights.extend(self.upload(t.bfloat16()) for t in (angles.cos(), angles.sin()))
            kv_shape = (self.attention_layers, self.kv_heads, pages * page_size, 256)
            layout = (
                ((self.linear_layers, slots, 4, self.conv_width), torch.bfloat16),
                ((self.linear_layers, slots, self.state_width, 128), torch.float32),
                (kv_shape, torch.bfloat16), (kv_shape, torch.bfloat16),
            )
            if memory_utilization is not None:
                import ctypes

                free_bytes, total_bytes = ctypes.c_size_t(), ctypes.c_size_t()
                query = ctypes.CDLL("libascendcl.so").aclrtGetMemInfo
                query.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
                status = query(1, ctypes.byref(free_bytes), ctypes.byref(total_bytes))  # ACL_HBM_MEM
                if status != 0:
                    raise RuntimeError(f"Cannot query device HBM for Qwen cache allocation: {status}")
                required = sum(prod(shape) * dtype.itemsize for shape, dtype in layout)
                available = free_bytes.value - int(total_bytes.value * (1 - memory_utilization))
                if required > available:
                    raise ValueError(f"Qwen caches require {required} bytes, {available} available "
                                     "within the HBM budget; reduce context or concurrency")
            self.caches = [self.upload(torch.zeros(shape, dtype=dtype)) for shape, dtype in layout]
        except BaseException:
            self.close()
            raise

    def upload(self, tensor):
        return self.worker.alloc_tensor(tensor.shape, tensor.dtype, init=tensor.contiguous())

    def close(self):
        self.worker.close()

    def append(self, tokens, *, greedy=False):
        result = self.extend_slot(tokens, self.position, 0, greedy=greedy)
        self.position += len(tokens)
        return result

    def generate(self, prompt, max_new_tokens, eos_token_id):
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        if self.position + len(prompt) + max_new_tokens - 1 > self.capacity:
            raise ValueError("Prompt and generation exceed cache capacity")
        token = int(self.append(prompt, greedy=True).item())
        yield token
        for _ in range(1, max_new_tokens):
            if token == eos_token_id:
                return
            token = int(self.append([token], greedy=True).item())
            yield token

    def extend_slot(self, tokens, start, owner, *, greedy=False, emit_last=True):
        ids = torch.as_tensor(tokens, device="cpu")
        if ids.dtype not in (torch.int32, torch.int64) or ids.ndim != 1 or ids.numel() == 0:
            raise ValueError("Expected a nonempty vector of integer token IDs")
        if not 0 <= start <= self.capacity - len(ids) or torch.any((ids < 0) | (ids >= VOCAB)):
            raise ValueError("Token or position outside model bounds")
        ids = ids.to(torch.int32).contiguous()
        for offset in range(0, len(ids), PREFILL_TILE):
            tile = ids[offset:offset + PREFILL_TILE]
            count = len(tile)
            positions = torch.arange(start + offset, start + offset + count, dtype=torch.int32)
            owners = torch.full((count,), owner, dtype=torch.int32)
            emit = emit_last and offset + count == len(ids)
            result = self.run_rows(tile, positions, owners, [count - 1], emit=emit, greedy=greedy,
                                   prefill=start == 0 or len(ids) > 1)
        return result

    def prefill_packed(self, chunks, *, greedy=False):
        """Consume (tokens, start, owner, emit) chunks, returning selected rows in request order."""
        if not 1 <= len(chunks) <= ROW_TILE:
            raise ValueError("A packed prefill group must contain 1..16 requests")
        if len(chunks) == 1:
            tokens, start, owner, emit = chunks[0]
            return self.extend_slot(tokens, start, owner, greedy=greedy, emit_last=emit)
        body = []
        selected = []
        owners_seen = set()
        for tokens, start, owner, emit in chunks:
            if len(tokens) == 0 or owner in owners_seen:
                raise ValueError("Packed prompt chunks need distinct owners and at least one token")
            owners_seen.add(owner)
            rows = [(int(token), start + i, owner) for i, token in enumerate(tokens)]
            if emit:
                selected.append(rows.pop())
            body.extend(rows)
        packed = torch.tensor(body + selected, dtype=torch.int32).T.contiguous()
        total = packed.shape[1]
        # All selected rows must land in the same final projection tile.
        tail = min(total, self.packed_prefill_limit)
        if 0 < tail % ROW_TILE < len(selected):
            tail -= tail % ROW_TILE
        split = total - tail
        for base in range(0, split, self.packed_prefill_limit):
            part = packed[:, base:min(base + self.packed_prefill_limit, split)].contiguous()
            self.run_rows(*part, [part.shape[1] - 1], emit=False, prefill=True)
        output_rows = range(tail - len(selected), tail) if selected else [tail - 1]
        return self.run_rows(*packed[:, split:].contiguous(), output_rows, greedy=greedy,
                             emit=bool(selected), prefill=True)

    def _select_row_program(self, owners, shared_owner):
        if shared_owner and len(owners) >= 64 and self.wide_program:
            return self.wide_program, shared_owner
        return self.program, shared_owner

    def run_rows(self, tokens, positions, owners, output_rows, *, emit=True, greedy=False, prefill=False):
        """Consume packed rows. Select logits or greedy tokens from the final 16-row tile."""
        if self.failed:
            raise RuntimeError("Cache state is indeterminate after an execution failure")
        count = len(tokens)
        for vector, bound in ((tokens, VOCAB), (positions, self.capacity), (owners, self.slots)):
            if (not 1 <= count <= PREFILL_TILE or vector.shape != (count,) or vector.dtype != torch.int32
                    or vector.device.type != "cpu" or not vector.is_contiguous()
                    or torch.any((vector < 0) | (vector >= bound))):
                raise ValueError("Invalid packed token, position or owner vector")
        if count > 1:
            order = torch.argsort(owners, stable=True)
            grouped = owners[order]
            ordered = positions[order]
            if torch.any((grouped[:-1] == grouped[1:]) & (ordered[:-1] >= ordered[1:])):
                raise ValueError("Positions must increase within each cache owner")
        rows = torch.as_tensor(output_rows)
        last_tile = (count - 1) // ROW_TILE * ROW_TILE
        if (rows.ndim != 1 or rows.dtype not in (torch.int32, torch.int64) or not 1 <= len(rows) <= count
                or torch.any((rows < last_tile) | (rows >= count))):
            raise ValueError("Invalid output rows")
        if torch.any((self.table < 0) | (self.table >= self.num_pages)):
            raise ValueError("Page table references a row outside the physical pool")
        rows = (rows - last_tile).to(dtype=torch.int32, device="cpu").contiguous()
        mode = (2 if greedy else 1) if emit else 0
        logits = torch.empty(len(rows), VOCAB if mode == 1 else 16, dtype=torch.bfloat16)
        sampled = torch.empty(len(rows), 16, dtype=torch.int32)
        shared_owner = int(count == 1 or bool((owners == owners[0]).all()))
        # Host orchestration consumes same-owner spans. Attention still reads the device owner IDs.
        host_owners = owners
        if not shared_owner:
            packed = [0] * count
            owner_ids = owners.tolist()
            for start in range(0, count, ROW_TILE):
                end = min(start + ROW_TILE, count)
                i = start
                while i < end:
                    j = i + 1
                    while j < end and owner_ids[j] == owner_ids[i]:
                        j += 1
                    packed[i] = owner_ids[i] * OWNER_RUN_STRIDE + j - i
                    i = j
            host_owners = torch.tensor(packed, dtype=torch.int32)
        try:
            options = {}
            if self.graph or self.prefill_graph:
                graph_slot = -1
                if prefill and self.prefill_graph:
                    graph_slot = 1 if emit else 2
                elif not prefill and self.graph:
                    graph_slot = 0
                options = dict(graph_slot=graph_slot, result=(sampled if greedy else logits) if emit else None)
            program, shared_owner = self._select_row_program(owners, shared_owner)
            program(tokens, positions, host_owners, owners, self.table, self.page_size, mode, shared_owner, rows,
                         *self.weights, *self.caches, logits, sampled, **options)
        except BaseException:
            self.failed = True
            raise
        if mode == 2:
            return sampled[:, 0].clone()
        return logits.float() if emit else None

    def snapshot(self):
        buffers = []
        for cache in self.caches:
            saved = torch.empty(cache.shape, dtype=cache.dtype)
            self.worker.copy_from(saved.data_ptr(), cache.data_ptr, cache.nbytes)
            buffers.append(saved)
        return self.position, buffers

    def restore(self, snapshot):
        position, buffers = snapshot
        if len(buffers) != len(self.caches) or not 0 <= position <= self.capacity:
            raise ValueError("Incompatible cache snapshot")
        for cache, saved in zip(self.caches, buffers):
            if (tuple(saved.shape) != cache.shape or saved.dtype != cache.dtype
                    or not saved.is_contiguous() or saved.device.type != "cpu"):
                raise ValueError("Incompatible cache snapshot buffer")
        for cache, saved in zip(self.caches, buffers):
            self.worker.copy_to(cache.data_ptr, saved.data_ptr(), cache.nbytes)
        self.position = position

    def reset(self):
        self.clear(self.caches[0], self.caches[1], 0)
        self.position = 0
