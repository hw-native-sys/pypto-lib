# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Gated grouped-query attention with Q/K normalization, partial RoPE and a persistent KV cache."""
import pypto.language as pl

from models.qwen3_5_0_8b.projection import HIDDEN, projection

# tiling
KV_TILE = 16

input_projection = projection(HIDDEN, 5120)
output_projection = projection(2048, HIDDEN)


def build_prepare(heads, kv_heads):
    ratio = heads // kv_heads

    @pl.jit.inline
    def norm_rope(
        x: pl.Tensor,
        gamma: pl.Tensor,
        cos: pl.Tensor,
        sin: pl.Tensor,
        positions: pl.Tensor,
        out: pl.Tensor,
    ):
        length = pl.tensor.dim(positions, 0)
        for t in pl.spmd(length, name_hint="norm_rope"):
            pos = pl.cast(pl.read(positions, [t]), pl.INDEX)
            xf = pl.cast(x[t, :, :], target_type=pl.FP32)
            ms = pl.mul(pl.row_sum(pl.mul(xf, xf)), 1.0 / 256)
            inv = pl.rsqrt(pl.add(ms, 1e-6), high_precision=True)
            scaled = pl.col_expand_mul(pl.row_expand_mul(xf, inv), gamma[:, :])
            rounded = pl.cast(scaled, target_type=pl.BF16, mode="rint")
            normed = pl.cast(rounded, target_type=pl.FP32)
            c = pl.cast(cos[pos:pos + 1, :], target_type=pl.FP32)
            s = pl.cast(sin[pos:pos + 1, :], target_type=pl.FP32)
            for half in pl.unroll(2):
                j = half * 32
                k = (1 - half) * 32
                a = pl.col_expand_mul(normed[:, j:j + 32], c)
                b = pl.col_expand_mul(normed[:, k:k + 32], s)
                a_bf = pl.cast(a, target_type=pl.BF16, mode="rint")
                b_bf = pl.cast(b, target_type=pl.BF16, mode="rint")
                aa = pl.cast(a_bf, target_type=pl.FP32)
                bb = pl.cast(b_bf, target_type=pl.FP32)
                if half == 0:
                    rotated = pl.sub(aa, bb)
                else:
                    rotated = pl.add(aa, bb)
                out[t, :, j:j + 32] = pl.cast(rotated, target_type=pl.BF16, mode="rint")
            for tail_head in pl.unroll(heads):
                out[t, tail_head:tail_head + 1, 64:256] = rounded[tail_head:tail_head + 1, 64:256]
        return out

    @pl.jit.inline
    def prepare(
        packed: pl.Tensor,
        q_norm: pl.Tensor,
        k_norm: pl.Tensor,
        cos: pl.Tensor,
        sin: pl.Tensor,
        positions: pl.Tensor,
        owners: pl.Tensor,
        table: pl.Tensor,
        page_size: pl.Scalar[pl.INDEX],
        keys: pl.Tensor,
        values: pl.Tensor,
    ):
        length = pl.tensor.dim(positions, 0)
        q_input = pl.create_tensor([length, heads, 256], dtype=pl.BF16)
        k_input = pl.create_tensor([length, heads, 256], dtype=pl.BF16)
        for t in pl.spmd(length, name_hint="unpack_heads"):
            for h in pl.unroll(heads):
                q_input[t, h:h + 1, :] = packed[t:t + 1, h * 512:h * 512 + 256]
                c = heads * 512 + h // ratio * 256
                k_input[t, h:h + 1, :] = packed[t:t + 1, c:c + 256]

        q = pl.create_tensor([length, heads, 256], dtype=pl.BF16)
        q = norm_rope(q_input, q_norm, cos, sin, positions, q)

        k = pl.create_tensor([length, heads, 256], dtype=pl.BF16)
        k = norm_rope(k_input, k_norm, cos, sin, positions, k)
        for publish_t in pl.spmd(length, name_hint="publish_kv"):
            publish_pos = pl.cast(pl.read(positions, [publish_t]), pl.INDEX)
            publish_owner = pl.cast(pl.read(owners, [publish_t]), pl.INDEX)
            publish_page = pl.cast(pl.read(table, [publish_owner, publish_pos // page_size]), pl.INDEX)
            for publish_h in pl.unroll(kv_heads):
                publish_row = publish_page * page_size + publish_pos % page_size
                publish_c = heads * 512 + (kv_heads + publish_h) * 256
                keys[publish_h, publish_row:publish_row + 1, :] = k[publish_t, publish_h * ratio:publish_h * ratio + 1, :]
                publish_value = packed[publish_t:publish_t + 1, publish_c:publish_c + 256]
                values[publish_h, publish_row:publish_row + 1, :] = publish_value
        return q, keys, values

    return prepare


prepare_attention = build_prepare(8, 2)


@pl.jit.inline
def attention_rows(
    packed: pl.Tensor,
    q_norm: pl.Tensor,
    k_norm: pl.Tensor,
    cos: pl.Tensor,
    sin: pl.Tensor,
    positions: pl.Tensor,
    owners: pl.Tensor,
    table: pl.Tensor,
    page_size: pl.Scalar[pl.INDEX],
    keys: pl.Tensor,
    values: pl.Tensor,
    dest: pl.Tensor,
):
    length = pl.tensor.dim(positions, 0)
    q, keys, values = prepare_attention(packed, q_norm, k_norm, cos, sin, positions, owners,
                                        table, page_size, keys, values)
    for worker in pl.spmd(16, name_hint="group_attention"):
        for group in pl.range(worker, length * 8, 16):
            token_row = group // 8
            head = group % 8
            kv_head = head // 4
            owner = pl.cast(pl.read(owners, [token_row]), pl.INDEX)
            pos = pl.cast(pl.read(positions, [token_row]), pl.INDEX)
            query = pl.cast(q[token_row, head:head + 1, :], target_type=pl.FP32)
            den0 = pl.full([1, KV_TILE], dtype=pl.FP32, value=0.0)
            peak0 = pl.full([1, KV_TILE], dtype=pl.FP32, value=-3.402823e38)
            for block, (den, peak) in pl.range(pos // KV_TILE + 1, init_values=(den0, peak0)):
                base = block * KV_TILE
                page = pl.cast(pl.read(table, [owner, base // page_size]), pl.INDEX)
                row = page * page_size + base % page_size
                key = pl.cast(keys[kv_head, row:row + KV_TILE, :], target_type=pl.FP32)
                dot = pl.reshape(pl.row_sum(pl.col_expand_mul(key, query)), [1, KV_TILE])
                rounded = pl.cast(dot, target_type=pl.BF16, mode="rint")
                scores = pl.mul(pl.cast(rounded, target_type=pl.FP32), 0.0625)
                valid = pl.min(KV_TILE, pos + 1 - base)
                for lane, (d, m) in pl.range(valid, init_values=(den, peak)):
                    one = pl.full([1, KV_TILE], dtype=pl.FP32, value=1.0)
                    score = pl.mul(one, pl.read(scores, [0, lane]))
                    next_m = pl.maximum(m, score)
                    prev = pl.exp(pl.sub(m, next_m))
                    cur = pl.exp(pl.sub(score, next_m))
                    block_d, block_m = pl.yield_(pl.add(pl.mul(d, prev), cur), next_m)
                denominator, last_peak = pl.yield_(block_d, block_m)
            inverse = pl.recip(denominator)
            zero = pl.full([1, 256], dtype=pl.FP32, value=0.0)
            for block, (acc,) in pl.range(pos // KV_TILE + 1, init_values=(zero,)):
                base = block * KV_TILE
                page = pl.cast(pl.read(table, [owner, base // page_size]), pl.INDEX)
                row = page * page_size + base % page_size
                key = pl.cast(keys[kv_head, row:row + KV_TILE, :], target_type=pl.FP32)
                value = pl.cast(values[kv_head, row:row + KV_TILE, :], target_type=pl.FP32)
                dot = pl.reshape(pl.row_sum(pl.col_expand_mul(key, query)), [1, KV_TILE])
                rounded = pl.cast(dot, target_type=pl.BF16, mode="rint")
                scores = pl.mul(pl.cast(rounded, target_type=pl.FP32), 0.0625)
                prob = pl.mul(pl.exp(pl.sub(scores, last_peak)), inverse)
                weights = pl.cast(pl.cast(prob, target_type=pl.BF16, mode="rint"), target_type=pl.FP32)
                weighted = pl.row_expand_mul(value, pl.reshape(weights, [KV_TILE, 1]))
                valid = pl.min(KV_TILE, pos + 1 - base)
                for lane, (total,) in pl.range(valid, init_values=(acc,)):
                    partial, = pl.yield_(pl.add(total, weighted[lane:lane + 1, :]))
                output, = pl.yield_(partial)
            gate_base = head * 512 + 256
            gate = pl.cast(packed[token_row:token_row + 1, gate_base:gate_base + 256], target_type=pl.FP32)
            sigmoid = pl.cast(pl.recip(pl.add(pl.exp(pl.neg(gate)), 1.0)), target_type=pl.BF16, mode="rint")
            bf = pl.cast(output, target_type=pl.BF16, mode="rint")
            gated = pl.mul(pl.cast(bf, target_type=pl.FP32), pl.cast(sigmoid, target_type=pl.FP32))
            dest[token_row:token_row + 1, head * 256:head * 256 + 256] = pl.cast(gated, pl.BF16, mode="rint")
    return dest, keys, values


@pl.jit
def check_attention(
    packed: pl.Tensor[[16, 5120], pl.BF16],
    q_norm: pl.Tensor[[1, 256], pl.FP32],
    k_norm: pl.Tensor[[1, 256], pl.FP32],
    cos: pl.Tensor[[16, 32], pl.BF16],
    sin: pl.Tensor[[16, 32], pl.BF16],
    positions: pl.Tensor[[16], pl.INT32],
    owners: pl.Tensor[[16], pl.INT32],
    table: pl.Tensor[[2, 1], pl.INT32],
    keys: pl.InOut[pl.Tensor[[2, 32, 256], pl.BF16]],
    values: pl.InOut[pl.Tensor[[2, 32, 256], pl.BF16]],
    out: pl.Out[pl.Tensor[[16, 2048], pl.BF16]],
):
    return attention_rows(packed, q_norm, k_norm, cos, sin, positions, owners, table, 16, keys, values, out)


def reference(data):
    import torch

    def normalize_rotate(x, weight, pos):
        x = x.float()
        normalized = (x * (x.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * weight).bfloat16()
        a, b = normalized[:, :32], normalized[:, 32:64]
        c, s = data["cos"][pos], data["sin"][pos]
        return torch.cat((a * c - b * s, b * c + a * s, normalized[:, 64:]), dim=-1)

    for i, row in enumerate(data["packed"]):
        pos = int(data["positions"][i])
        owner = int(data["owners"][i])
        base = int(data["table"][owner, 0]) * 16
        query, gate = row[:4096].reshape(8, 512).chunk(2, dim=-1)
        q = normalize_rotate(query, data["q_norm"], pos)
        data["keys"][:, base + pos] = normalize_rotate(row[4096:4608].view(2, 256), data["k_norm"], pos)
        data["values"][:, base + pos] = row[4608:].view(2, 256)
        keys = data["keys"][:, base:base + pos + 1].transpose(0, 1).repeat_interleave(4, dim=1)
        values = data["values"][:, base:base + pos + 1].transpose(0, 1).repeat_interleave(4, dim=1)
        scores = (q.float() * keys.float()).sum(-1).bfloat16().float() / 16
        probabilities = scores.softmax(dim=0).bfloat16().float()
        mixed = (values.float() * probabilities[:, :, None]).sum(0).bfloat16()
        data["out"][i] = (mixed * gate.float().sigmoid().bfloat16()).flatten()


if __name__ == "__main__":
    import argparse
    import torch
    from golden import TensorSpec, run

    parser = argparse.ArgumentParser()
    parser.add_argument("-d", "--device", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(41)
    angles = torch.randn(16, 32)
    specs = [
        TensorSpec("packed", [16, 5120], torch.bfloat16, torch.randn),
        TensorSpec("q_norm", [1, 256], torch.float32, torch.rand(1, 256) + 0.5),
        TensorSpec("k_norm", [1, 256], torch.float32, torch.rand(1, 256) + 0.5),
        TensorSpec("cos", [16, 32], torch.bfloat16, angles.cos().bfloat16()),
        TensorSpec("sin", [16, 32], torch.bfloat16, angles.sin().bfloat16()),
        TensorSpec("positions", [16], torch.int32, torch.arange(16, dtype=torch.int32) // 2),
        TensorSpec("owners", [16], torch.int32, torch.arange(16, dtype=torch.int32) % 2),
        TensorSpec("table", [2, 1], torch.int32, torch.tensor([[1], [0]], dtype=torch.int32)),
        TensorSpec("keys", [2, 32, 256], torch.bfloat16, torch.zeros),
        TensorSpec("values", [2, 32, 256], torch.bfloat16, torch.zeros),
        TensorSpec("out", [16, 2048], torch.bfloat16),
    ]
    result = run(
        fn=check_attention,
        specs=specs,
        golden_fn=reference,
        config=dict(backend_type="a2a3", execution_mode=False, device_id=args.device),
        atol=0.016,
        rtol=0.008,
    )
    if not result.passed:
        raise SystemExit(result.error or 1)
