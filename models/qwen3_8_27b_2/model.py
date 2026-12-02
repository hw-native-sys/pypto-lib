# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Resident single-card inference from the symmetric W8A8 text checkpoint."""
import json
from pathlib import Path

import torch
from pypto.pypto_core import passes
from pypto.runtime import ExecutionMode, RunConfig

from models.qwen3_5_0_8b.model import Model as ResidentModel
from models.qwen3_8_27b.config import QWEN3_8_27B as CONFIG
from models.qwen3_8_27b_2.forward import build_forward, clear_owner, fork_owner, forward, prefill
from models.qwen3_8_27b.weights import load_text_weights


def panel_weight(weight, paired=False):
    """Pack 32-byte K fragments, pairing matching gate/up channels when requested."""
    n, k = weight.shape
    channels = 128 if n % 128 == 0 else 32
    if weight.dtype == torch.int8 and n % 256 == 0:
        channels = 256
        if paired:
            weight = weight.reshape(2, n // 256, 128, k).transpose(0, 1).reshape(n, k)
    fragment = 32 // weight.element_size()
    return weight.reshape(n // channels, channels, k // fragment, fragment).transpose(1, 2).reshape(n, k)


def load_weights(path):
    path = Path(path)
    config = json.loads((path / "config.json").read_text())["text_config"]
    expected = {key: value for key, value in vars(CONFIG).items() if key not in ("name", "rope_theta")}
    expected.update(layer_types=list(CONFIG.layer_types), tie_word_embeddings=False,
                    hidden_act="silu", attn_output_gate=True)
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"Unsupported 27B checkpoint {key}={config.get(key)!r}")
    rope = config["rope_parameters"]
    if (rope["rope_type"], rope["rope_theta"], rope["partial_rotary_factor"]) != ("default", CONFIG.rope_theta, 0.25):
        raise ValueError("Unsupported text rotary frequencies")
    weights = load_text_weights(path)
    prefix = "model.language_model."
    yield weights.pop(prefix + "embed_tokens.weight")
    yield panel_weight(weights.pop("lm_head.weight"))

    all_layers = range(CONFIG.num_hidden_layers)
    linear = CONFIG.layers_of_type("linear_attention")
    full = CONFIG.layers_of_type("full_attention")

    def stack(layers, names, transform=None):
        output = None
        for row, layer in enumerate(layers):
            parts = [weights.pop(f"{prefix}layers.{layer}.{name}") for name in names]
            value = torch.cat(parts) if len(parts) > 1 else parts[0]
            if transform:
                value = transform(value)
            if output is None:
                output = torch.empty((len(layers), *value.shape), dtype=value.dtype)
            output[row].copy_(value)
        return output

    def quantized(layers, names):
        yield stack(
            layers,
            [n + ".weight" for n in names],
            lambda w: panel_weight(w, paired=names[0] == "mlp.gate_proj"),
        )
        scale = stack(layers, [n + ".weight_scale" for n in names])
        if not (torch.isfinite(scale) & (scale > 0)).all():
            raise ValueError(f"Invalid channel scales for {names}")
        yield scale

    def norm(w):
        return 1.0 + w.float()

    yield stack(all_layers, ["input_layernorm.weight"], norm)
    yield stack(all_layers, ["post_attention_layernorm.weight"], norm)
    yield from quantized(all_layers, ["mlp.gate_proj", "mlp.up_proj"])
    yield from quantized(all_layers, ["mlp.down_proj"])
    yield from quantized(linear, ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z"])
    yield stack(linear, ["linear_attn.in_proj_b.weight", "linear_attn.in_proj_a.weight"], panel_weight)
    yield stack(linear, ["linear_attn.conv1d.weight"], lambda w: w[:, 0].T)
    yield stack(linear, ["linear_attn.A_log"], lambda w: -w.float().exp())
    yield stack(linear, ["linear_attn.dt_bias"], torch.Tensor.float)
    yield stack(linear, ["linear_attn.norm.weight"])
    yield stack(linear, ["linear_attn.out_proj.weight"], panel_weight)
    yield from quantized(full, ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"])
    yield stack(full, ["self_attn.q_norm.weight"], norm)
    yield stack(full, ["self_attn.k_norm.weight"], norm)
    yield from quantized(full, ["self_attn.o_proj"])
    yield norm(weights.pop(prefix + "norm.weight"))[None]
    if weights:
        raise ValueError(f"Unconsumed checkpoint tensors: {list(weights)[:3]}")


class Model(ResidentModel):
    # Bound the host-built graph when each row can select a different recurrent state.
    packed_prefill_limit = 16
    wide_prefill_kernel = staticmethod(prefill)
    forward_kernel = staticmethod(forward)
    clear_kernel = staticmethod(clear_owner)
    fork_kernel = staticmethod(fork_owner)
    load_weights = staticmethod(load_weights)
    linear_layers, attention_layers = CONFIG.num_linear_layers, CONFIG.num_full_attention_layers
    conv_width, state_width, kv_heads = CONFIG.qkv_width, CONFIG.value_width, CONFIG.num_key_value_heads

    def __init__(self, checkpoint, capacity, device=0, *, ordered_prefill=False, **kwargs):
        # Both paths use the same checkpoint and greedy argmax. Ordered mode
        # preserves the pre-optimization FP32 reduction order for replay.
        self.ordered_prefill = ordered_prefill
        if capacity <= 2048:
            self.wide_prefill_kernel = build_forward(128, grouped=True, ordered_prefill=ordered_prefill)
        elif ordered_prefill:
            self.wide_prefill_kernel = build_forward(64, ordered_prefill=True)
        super().__init__(checkpoint, capacity, device, **kwargs)
        self._device_id = device
        self._packed_programs = {}

    def _select_row_program(self, owners, shared_owner):
        if len(owners) == 1:
            return self._program_for_tile(1), shared_owner
        if 2 <= len(owners) <= 8 and len(set(owners.tolist())) == len(owners):
            return self._program_for_tile(8), 2
        if shared_owner and len(owners) > 16:
            return self.wide_program, shared_owner
        if len(owners) <= 16 and len(set(owners.tolist())) == len(owners):
            return self.program, 2
        return self.program, shared_owner

    def close(self):
        super().close()
        # The raw HBG allocator and Torch share HBM. Release the checkpoint
        # and cache storage even if the caller keeps the closed Model alive.
        getattr(self, "weights", []).clear()
        getattr(self, "caches", []).clear()
        if self.graph or self.prefill_graph:
            torch.npu.empty_cache()

    def _program_for_tile(self, tile):
        if tile not in self._packed_programs:
            config = RunConfig(execution_mode=ExecutionMode.ONBOARD, device_id=self._device_id)
            packed = tile > 128
            grouped = (packed or tile == 8) and self.capacity <= 2048
            with passes.PassContext([], runtime=passes.runtime_kind_from_name("host_build_graph")):
                program = build_forward(
                    tile, batch_prefill=packed, grouped=grouped, ordered_prefill=self.ordered_prefill,
                )
                compiled = program.compile(config=config)
            self._packed_programs[tile] = self.worker.register(compiled)
        return self._packed_programs[tile]

    def _prefill_group(self, chunks, tile, greedy):
        if self.failed:
            raise RuntimeError("Cache state is indeterminate after an execution failure")
        if torch.any((self.table < 0) | (self.table >= self.num_pages)):
            raise ValueError("Page table references a row outside the physical pool")
        ids, positions, owners, selected = [], [], [], []
        # Keep each request contiguous. Independent groups can overlap in one graph.
        waves = [[]]
        occupied = 0
        for chunk in chunks:
            count = len(chunk[0])
            if occupied + count > tile:
                waves.append([])
                occupied = 0
            waves[-1].append(chunk)
            occupied += count

        host_owners = torch.zeros((len(waves), tile), dtype=torch.int32)
        for wave, group in enumerate(waves):
            cursor = 0
            metadata = host_owners[wave]
            metadata[1] = len(group)
            for i, (tokens, start, owner, emit) in enumerate(group):
                count = len(tokens)
                ids.append(torch.as_tensor(tokens, dtype=torch.int32, device="cpu"))
                positions.append(torch.arange(start, start + count, dtype=torch.int32))
                owners.append(torch.full((count,), owner, dtype=torch.int32))
                metadata[2 + 3 * i:5 + 3 * i] = torch.tensor([cursor, cursor + count, owner])
                cursor += count
                if emit:
                    selected.append(wave * tile + cursor - 1)
            metadata[0] = cursor
            if cursor < tile:
                for arrays in (ids, positions, owners):
                    arrays.append(torch.zeros(tile - cursor, dtype=torch.int32))
        rows = torch.tensor(selected or [0], dtype=torch.int32)
        # One captured prefill graph can return either output for the same selected rows.
        mode = 3 if selected else 0
        logits = torch.empty(len(rows), CONFIG.vocab_size if mode else 16, dtype=torch.bfloat16)
        sampled = torch.empty(len(rows), 16, dtype=torch.int32)
        options = {}
        if self.graph or self.prefill_graph:
            slot = (1 if mode else 2) if self.prefill_graph else -1
            options = dict(graph_slot=slot, result=(sampled if greedy else logits) if mode else None)
        program = self._program_for_tile(tile)
        try:
            program(torch.cat(ids), torch.cat(positions), host_owners.flatten(), torch.cat(owners),
                    self.table, self.page_size, mode, len(chunks), rows, *self.weights,
                    *self.caches, logits, sampled, **options)
        except BaseException:
            self.failed = True
            raise
        if mode and greedy:
            return sampled[:, 0].clone()
        return logits.float() if mode else None

    def prefill_packed(self, chunks, *, greedy=False):
        if len(chunks) <= 1 or all(len(tokens) < 64 for tokens, *_ in chunks):
            return super().prefill_packed(chunks, greedy=greedy)
        if len(chunks) > 16 or len({chunk[2] for chunk in chunks}) != len(chunks):
            raise ValueError("A packed prefill requires at most 16 distinct owners")
        for tokens, start, owner, _ in chunks:
            ids = torch.as_tensor(tokens)
            if (ids.ndim != 1 or ids.dtype not in (torch.int32, torch.int64) or len(ids) == 0
                    or not 0 <= start <= self.capacity - len(ids) or not 0 <= owner < self.slots
                    or torch.any((ids < 0) | (ids >= CONFIG.vocab_size))):
                raise ValueError("Invalid packed prefill chunk")
        # Match the independent append boundary. Splitting off the last token would
        # change the FP32 accumulation order for a blocked recurrent prefill.
        span = 128 if self.capacity <= 2048 else 64
        if all(64 <= len(tokens) <= span for tokens, *_ in chunks):
            return self._prefill_group(chunks, 256, greedy)
        results = {}
        for offset in range(0, max(len(chunk[0]) for chunk in chunks), span):
            wide = []
            for tokens, start, owner, emit in chunks:
                if offset >= len(tokens):
                    continue
                part = tokens[offset : offset + span]
                publish = emit and offset + len(part) == len(tokens)
                if len(part) >= 64:
                    wide.append((part, start + offset, owner, publish))
                else:
                    value = self.extend_slot(part, start + offset, owner, greedy=greedy, emit_last=publish)
                    if publish:
                        results[owner] = value
            if wide:
                if len(wide) == 1:
                    part, start, owner, publish = wide[0]
                    values = self.extend_slot(part, start, owner, greedy=greedy, emit_last=publish)
                else:
                    values = self._prefill_group(wide, 256, greedy)
                emitted = [owner for _, _, owner, publish in wide if publish]
                for i, owner in enumerate(emitted):
                    results[owner] = values[i : i + 1]
        selected = [results[owner] for _, _, owner, emit in chunks if emit]
        return torch.cat(selected) if selected else None


if __name__ == "__main__":
    from models.qwen3_5_0_8b.generate import main

    main(Model)
