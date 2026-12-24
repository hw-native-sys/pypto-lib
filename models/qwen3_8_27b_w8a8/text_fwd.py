# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run and validate Qwen3.5 text prefill and decode."""

import argparse
import json
import sys
from itertools import accumulate
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from pypto.ir import DistributedConfig

from golden import ScalarSpec, TensorSpec, run
from models.qwen3_8_27b_w8a8 import (
    decode_fwd, gated_rmsnorm, hf_weights, prefill_text_fwd, qk_norm_gate, reference, rms_lm_head, short_conv,
)
from models.qwen3_8_27b_w8a8.config import (
    KV_PAGE_SIZE, LINEAR_ATTENTION, MAX_DECODE_BATCH, PREFILL_REQUEST_ALIGN, QWEN3_5_0_8B,
)
from models.qwen3_8_27b_w8a8.decode_gdn_block import STATE_RTOL
from models.qwen3_8_27b_w8a8.decode_projection import padded_batch
from models.qwen3_8_27b_w8a8.serving_contract import make_serving_contract
from models.qwen3_8_27b_w8a8.utils import in_place_pool, rel_frobenius
from models.qwen3_8_27b_w8a8.weights import TEXT_TENSORS


CACHE_NAMES = ("conv_state", "final_state", "k_pages", "v_pages")
# Relative error bound for outputs after stacked W8A8 layers.
DECODE_STACK_RTOL = 0.30


def _gdn_reference(x, layer, prefix, config, *, conv_state=None, state=None):
    """Use chunked prefill precision for the prefix and carry its state into recurrent decode."""
    xq, scale = reference.quantize_rows(x)

    def project(name):
        return reference.w8a8_linear(xq, scale, layer[name], layer[name + "_scale"]).bfloat16()

    qkv, z = project("w_qkv"), project("w_z")
    a, b = reference.linear(x, layer["w_ab"], torch.float32).bfloat16().chunk(2, dim=-1)
    history = config.linear_conv_kernel_dim - 1
    if conv_state is None:
        conv_state = qkv.new_zeros(history, qkv.shape[-1])
    padded = torch.cat((conv_state, qkv))
    convolved = short_conv.golden_y(padded, layer["conv_w"], k=config.linear_conv_kernel_dim)
    key_width = config.linear_num_key_heads * config.linear_key_head_dim
    q, k, v = convolved.split((key_width, key_width, config.value_width), dim=-1)
    q = q.unflatten(-1, (config.linear_num_key_heads, config.linear_key_head_dim))
    k = k.unflatten(-1, (config.linear_num_key_heads, config.linear_key_head_dim))
    v = v.unflatten(-1, (config.linear_num_value_heads, config.linear_value_head_dim))
    q, k, beta, g = qk_norm_gate.golden_parts(q.bfloat16(), k.bfloat16(), a, b, layer["a_log"], layer["dt_bias"])
    outputs = []
    if prefix:
        pre = slice(0, prefix)
        chunked = reference.delta_rule(q[pre].half(), k[pre].half(), v[pre].half(), beta[pre], g[pre],
                                       prefill_text_fwd.CHUNK_TILE, narrow=True)
        outputs.append(chunked["o"].half())
        state = chunked["final_state"].float()
    if prefix < len(x):
        post = slice(prefix, None)
        current, state = reference.recurrent_delta_rule(q[post], k[post], v[post].bfloat16(), beta[post],
                                                        g[post], state, narrow_state=True)
        outputs.append(current.half())
    y = gated_rmsnorm.golden_y(torch.cat(outputs), z, layer["norm_w"]).bfloat16()
    return reference.linear(y, layer["w_out"], torch.float32).bfloat16(), padded[-history:], state


def _golden_decode(values, layers, rows, config):
    """Run one Torch decode step over the input caches in the harness snapshot."""
    residual, delta = values["residual"][:rows], values["delta"][:rows]
    padded_rows = values["residual"].shape[0]
    state_rows = values["state_rows"].reshape(-1, padded_rows)[:, :rows].long()
    tables = values["block_tables"].unflatten(0, (-1, padded_rows))[:, :rows]
    seq_lens = values["seq_lens"][:rows]
    cos, sin = values["rope_cos"][:rows], values["rope_sin"][:rows]
    conv, state = values["conv_state"], values["final_state"]
    k_pages, v_pages = values["k_pages"], values["v_pages"]
    linear_layer = attention_layer = 0
    for layer, kind in zip(layers, config.layer_types):
        if kind == LINEAR_ATTENTION:
            def mixer(x):
                outputs = []
                for i, owner in enumerate(state_rows[linear_layer].tolist()):
                    current, history, recurrence = _gdn_reference(
                        x[i : i + 1], layer, 0, config,
                        conv_state=conv[owner], state=state[owner].transpose(-1, -2),
                    )
                    conv[owner] = history
                    state[owner] = recurrence.transpose(-1, -2)
                    outputs.append(current)
                return torch.cat(outputs)
        else:
            def mixer(x):
                return reference.attn_w8a8_decode(
                    x, layer, cos, sin, config, k_pages, v_pages, tables[attention_layer], seq_lens, KV_PAGE_SIZE,
                )

        out = reference.residual_layer(
            residual, delta, layer["norm_in_w"], layer["norm_post_w"], mixer, layer, config,
        )
        residual, delta = out["residual_out"], out["mlp_out"]
        linear_layer += kind == LINEAR_ATTENTION
        attention_layer += kind != LINEAR_ATTENTION
    values["residual_out"][:rows].copy_(residual)
    values["mlp_out"][:rows].copy_(delta)


def _decode_comparators(rows, padded_rows):
    def state_mask(inputs, pool_rows):
        owners = inputs["state_rows"].reshape(-1, padded_rows)[:, :rows]
        mask = torch.zeros(pool_rows, dtype=torch.bool)
        mask[owners.long()] = True
        return mask

    def kv_mask(inputs, pool_rows):
        table = inputs["block_tables"].reshape(-1, padded_rows, inputs["block_tables"].shape[1])[:, :rows]
        positions = inputs["seq_lens"][:rows].long() - 1
        pages = table[:, torch.arange(rows), positions // KV_PAGE_SIZE].long()
        mask = torch.zeros(pool_rows, dtype=torch.bool)
        mask[pages * KV_PAGE_SIZE + positions % KV_PAGE_SIZE] = True
        return mask

    return {
        "conv_state": in_place_pool("convolution", state_mask, DECODE_STACK_RTOL),
        "final_state": in_place_pool("recurrence", state_mask, DECODE_STACK_RTOL),
        "k_pages": in_place_pool("key cache", kv_mask, DECODE_STACK_RTOL),
        "v_pages": in_place_pool("value cache", kv_mask, DECODE_STACK_RTOL),
        "residual_out": rel_frobenius(DECODE_STACK_RTOL, "residual"),
        "mlp_out": rel_frobenius(DECODE_STACK_RTOL, "MLP"),
    }


def _check_request(
    request, token_ids, tensors, layers, positions, actual,
    conv_state, final_state, prefix, config,
):
    """Check one request against the W8A8 and source-weight Torch references."""
    embed = tensors[TEXT_TENSORS["embed_weight"]]
    residual = embed[token_ids].float()
    delta = torch.zeros_like(residual, dtype=torch.bfloat16)
    cos, sin = reference.rotary_cos_sin(torch.arange(len(token_ids)), config)
    for index, (layer, kind) in enumerate(zip(layers, config.layer_types)):
        if kind == LINEAR_ATTENTION:
            def mixer(x):
                output, history, state = _gdn_reference(x, layer, prefix, config)
                if index == 0:
                    caches = ((conv_state, history, reference.FTOL, "convolution"),
                              (final_state, state.transpose(-1, -2), STATE_RTOL, "recurrence"))
                    for got, expected, tolerance, name in caches:
                        passed, detail = rel_frobenius(tolerance, name)(got, expected)
                        if not passed:
                            raise ValueError(f"Request {request} first-layer cache: {detail}")
                return output
        else:
            def mixer(x):
                return reference.attn_w8a8(x, layer, cos, sin, config)

        out = reference.residual_layer(
            residual, delta, layer["norm_in_w"], layer["norm_post_w"], mixer, layer, config,
        )
        residual, delta = out["residual_out"], out["mlp_out"]

    expected = torch.empty(len(positions), config.vocab_size)
    rms_lm_head.golden_qwen3_rms_lm_head(dict(
        residual=residual[positions], delta=delta[positions], norm_w=tensors[TEXT_TENSORS["final_norm_w"]],
        lm_w=tensors[TEXT_TENSORS["lm_w"]], logits=expected, valid_rows=len(positions),
    ))
    truth = reference.text_prefill(torch.tensor(token_ids), tensors, config,
                                   chunk=min(prefill_text_fwd.CHUNK_TILE, len(token_ids)),
                                   logit_positions=positions)["logits"]
    compare = prefill_text_fwd.compare_fns()["logits"]
    passed, detail = compare(torch.stack(actual), expected, {"valid_rows": len(positions)}, truth=truth)
    if not passed:
        raise ValueError(f"Request {request} logits at token positions {positions.tolist()}: {detail}")


def _execute(kernel, specs, runtime, *, golden_fn=None, compare_fn=None):
    result = run(
        fn=kernel,
        specs=specs,
        config=runtime,
        golden_fn=golden_fn,
        compare_fn=compare_fn,
        return_tensors=True,
    )
    if not result.passed:
        raise RuntimeError(result.error)
    return result.tensors


def _prefill(prompts, weights, stacks, specs, pages, state_rows, block_table, runtime, config):
    groups = config.num_full_attention_layers
    lengths = [len(row) for row in prompts]
    starts = tuple(accumulate(lengths, initial=0))
    total, rows = starts[-1], len(prompts)
    states = specs["final_state"].shape[0]
    stride = specs["k_pages"].shape[0] // groups
    kernel = prefill_text_fwd.build_l3_kernel(
        total, rows=rows, max_pages=pages, kv_layer_stride=stride, state_count=states, config=config,
    )
    prepared = dict(stacks, **{name: weights[key] for name, key in TEXT_TENSORS.items()})
    prepared.update({name: specs[name] for name in CACHE_NAMES})
    prepared.update(state_rows=state_rows[:, :rows].flatten(), block_table=block_table[:rows])
    prefill_specs = prefill_text_fwd.build_tensor_specs(
        total, groups=groups, logit_rows=rows, starts=starts[:-1], max_pages=pages,
        kv_layer_stride=stride, config=config, prepared=prepared,
    )
    by_name = {s.name: s for s in prefill_specs}
    ids = [token for row in prompts for token in row]
    by_name["input_ids"].init_value = torch.tensor(ids, dtype=torch.int32)
    ring_heap = prefill_text_fwd.text_ring_heap(total)
    if runtime["execution_mode"]:
        # Scratch for queued layer work while simulator kernels reclaim the inner ring.
        ring_heap[-1] *= 2
    runtime = dict(runtime, ring_heap=ring_heap)
    outputs = _execute(kernel, prefill_specs, runtime)
    for name in CACHE_NAMES:
        specs[name].init_value = outputs[name]
    return outputs["logits"][:rows]


def text_forward(
    prompts, weights, *, config=QWEN3_5_0_8B,
    device=0, sim=False, packed=False, decode_steps=0, check=False,
):
    """Return one final logit row per request after its prefix and optional greedy continuation."""
    runtime = dict(backend_type="a2a3", execution_mode=sim,
                   distributed_config=DistributedConfig(device_ids=[device], num_sub_workers=0))
    rows = len(prompts)
    if not 1 <= rows <= MAX_DECODE_BATCH or any(not row for row in prompts):
        raise ValueError(f"Expected 1 to {MAX_DECODE_BATCH} nonempty token sequences")
    if any(type(token) is not int or not 0 <= token < config.vocab_size for row in prompts for token in row):
        raise ValueError(f"Token IDs must be integers in [0, {config.vocab_size})")
    lengths = [len(row) for row in prompts]
    capacity = max(lengths) + decode_steps
    if decode_steps < 0 or capacity > config.max_position_embeddings:
        raise ValueError("Invalid decode step count or context length")
    if packed:
        if any(n % PREFILL_REQUEST_ALIGN for n in lengths):
            raise ValueError(f"Each packed prompt must be aligned to {PREFILL_REQUEST_ALIGN} tokens")
        make_serving_contract(config).validate_prefill_tokens(sum(lengths))
    elif len(set(lengths)) > 1:
        raise ValueError("Stepwise decode expects equal prefix lengths")
    groups = config.num_full_attention_layers
    m = padded_batch(rows)
    pages = (capacity + KV_PAGE_SIZE - 1) // KV_PAGE_SIZE
    kv_rows, states = decode_fwd.smoke_pools(rows, groups, pages)
    stride = kv_rows // groups
    decoder = decode_fwd.build_l3_kernel(
        rows, max_pages=pages, kv_rows=kv_rows, state_count=states, active_rows=rows, config=config,
    )
    decoder_specs = decode_fwd.build_tensor_specs(rows, groups, max_pages=pages, context=capacity, config=config)
    specs = {spec.name: spec for spec in decoder_specs}
    layers = hf_weights.pack_layers(weights, config)
    stacks = hf_weights.stack_weights(layers, config)
    if not check:
        del layers
    for name in specs.keys() & stacks.keys():
        specs[name].init_value = stacks[name]
    state_rows = torch.arange(config.num_linear_layers * m, dtype=torch.int32).reshape(-1, m)
    block_table = torch.arange(m * pages, dtype=torch.int32).reshape(m, pages)
    specs["state_rows"].init_value = state_rows.flatten()
    tables = [block_table + g * (stride // KV_PAGE_SIZE) for g in range(groups)]
    specs["block_tables"].init_value = torch.cat(tables)
    for name in (*CACHE_NAMES, "delta"):
        specs[name].init_value = None

    embed = weights[TEXT_TENSORS["embed_weight"]]
    lm_w = weights[TEXT_TENSORS["lm_w"]]
    sequences = [list(row) for row in prompts]
    lens = torch.ones(m, dtype=torch.int32)
    residual = torch.zeros(m, config.hidden_size, dtype=torch.float32)
    head = rms_lm_head.build_l3_kernel(m, hidden=config.hidden_size)
    decode_compare = _decode_comparators(rows, m) if check else None
    head_compare = {"logits": rms_lm_head.compare_logits()} if check else None

    def golden_decode(values):
        _golden_decode(values, layers, rows, config)

    def decode(ids):
        residual[:rows] = embed[ids].float()
        cos, sin = reference.rotary_cos_sin(lens.long() - 1, config)
        specs["seq_lens"].init_value = lens
        specs["residual"].init_value = residual
        specs["rope_cos"].init_value = cos.float()
        specs["rope_sin"].init_value = sin.float()
        outputs = _execute(
            decoder, decoder_specs, runtime,
            golden_fn=golden_decode if check else None, compare_fn=decode_compare,
        )
        for name in CACHE_NAMES:
            specs[name].init_value = outputs[name]
        inputs = dict(residual=outputs["residual_out"], delta=outputs["mlp_out"],
                      norm_w=weights[TEXT_TENSORS["final_norm_w"]], lm_w=lm_w)
        head_specs = [TensorSpec(k, list(v.shape), v.dtype, init_value=v) for k, v in inputs.items()]
        head_specs.append(TensorSpec("logits", [m, config.vocab_size], torch.float32))
        head_specs.append(ScalarSpec("valid_rows", torch.int64, rows))
        outputs = _execute(
            head, head_specs, runtime,
            golden_fn=rms_lm_head.golden_qwen3_rms_lm_head if check else None, compare_fn=head_compare,
        )
        return outputs["logits"][:rows]

    if packed:
        logits = _prefill(
            prompts, weights, stacks, specs, pages, state_rows, block_table, runtime, config,
        )
        lens[:rows] = torch.tensor(lengths)
    else:
        for pos, tokens in enumerate(zip(*prompts)):
            lens[:rows] = pos + 1
            logits = decode(list(tokens))
    history = [logits.clone()] if check else []
    for _ in range(decode_steps):
        ids = logits.argmax(dim=1).tolist()
        for seq, token in zip(sequences, ids):
            seq.append(token)
        lens[:rows] += 1
        logits = decode(ids)
        if check:
            history.append(logits.clone())
    if check:
        recurrence = specs["final_state"].init_value
        active_pool = recurrence[:state_rows.numel()].unflatten(0, state_rows.shape)
        if torch.count_nonzero(active_pool[:, rows:]):
            raise ValueError("Decode modified an inactive request's recurrent state")
        for i, sequence in enumerate(sequences):
            positions = torch.arange(lengths[i] - 1, len(sequence))
            owner = state_rows[0, i]
            conv = specs["conv_state"].init_value[owner]
            scores = [step[i] for step in history]
            prefix = lengths[i] if packed else 0
            _check_request(i, sequence, weights, layers, positions, scores, conv, recurrence[owner], prefix, config)
    return logits


def main():
    """Run the model-specific checkpoint loader and text forward."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="HF snapshot directory or shard")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--tokens", type=int, nargs="+", action="append", help="Token IDs for one request")
    source.add_argument("--prompts", type=Path, help="JSON array of token-ID arrays")
    parser.add_argument("--packed", action="store_true", help="Prefill packed token sequences")
    parser.add_argument("--decode-steps", type=int, default=0, help="Greedy continuation tokens to consume")
    parser.add_argument("--sim", action="store_true")
    parser.add_argument("--check", action="store_true", help="Check logits and GDN caches against Torch")
    parser.add_argument("-d", "--device", type=int, default=0)
    args = parser.parse_args()
    prompts = json.loads(args.prompts.read_text()) if args.prompts else args.tokens
    reference.host_torch_setup()
    weights = hf_weights.load_checkpoint(args.checkpoint, QWEN3_5_0_8B)
    logits = text_forward(prompts, weights, device=args.device, sim=args.sim, packed=args.packed,
                          decode_steps=args.decode_steps, check=args.check)
    if args.check:
        print("[GOLDEN] PASS logits and GDN caches")
    print("Top token IDs per request", logits.topk(5).indices.tolist())


if __name__ == "__main__":
    main()
