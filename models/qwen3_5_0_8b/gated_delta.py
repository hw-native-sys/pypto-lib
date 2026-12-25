# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Qwen3.5-0.8B FP32 recurrent attention over a sequence of normalized Q/K vectors."""
import pypto.language as pl

# Dynamic shape variables.
TOKENS = pl.dynamic("tokens")

# model config
HEADS = 16
DIM = 128

# tiling
VALUE_TILE = 64


@pl.jit.inline
def recurrent(
    q: pl.Tensor[[TOKENS, HEADS, DIM], pl.FP32],
    k: pl.Tensor[[TOKENS, HEADS, DIM], pl.FP32],
    v: pl.Tensor[[TOKENS, HEADS, DIM], pl.BF16],
    decay: pl.Tensor[[TOKENS, HEADS], pl.FP32],
    beta: pl.Tensor[[TOKENS, HEADS], pl.FP32],
    state: pl.Tensor,
    owner_ids: pl.Tensor,
    out: pl.Tensor[[TOKENS, HEADS, DIM], pl.FP32],
):
    tokens = pl.tensor.dim(q, 0)
    queries = pl.reshape(q, [tokens * HEADS, DIM])
    keys = pl.reshape(k, [tokens * HEADS, DIM])
    values = pl.reshape(v, [tokens * HEADS, DIM])
    result = pl.reshape(out, [tokens * HEADS, DIM])
    for worker in pl.spmd(HEADS * (DIM // VALUE_TILE), name_hint="gated_delta"):
        head = worker // (DIM // VALUE_TILE)
        r = head * DIM
        col = (worker % (DIM // VALUE_TILE)) * VALUE_TILE
        # Carry consecutive prompt rows locally. At an owner boundary flush
        # the previous request and load the incoming request's recurrent tile.
        first_owner = pl.cast(pl.read(owner_ids, [0]), pl.INDEX)
        seed = state[first_owner, r:r + DIM, col:col + VALUE_TILE]
        for t, (carried,) in pl.range(tokens, init_values=(seed,)):
            owner = pl.cast(pl.read(owner_ids, [t]), pl.INDEX)
            previous = pl.cast(pl.read(owner_ids, [pl.max(0, t - 1)]), pl.INDEX)
            if owner != previous:
                carry = state[owner, r:r + DIM, col:col + VALUE_TILE]
            else:
                carry = carried
            row = t * HEADS + head
            key = pl.reshape(keys[row:row + 1, :], [DIM, 1])
            query = pl.mul(queries[row:row + 1, :], DIM ** -0.5)
            query_col = pl.reshape(query, [DIM, 1])
            value = pl.cast(values[row:row + 1, col:col + VALUE_TILE], target_type=pl.FP32)
            decayed = pl.mul(carry, pl.read(decay, [t, head]))
            prediction = pl.col_sum(pl.row_expand_mul(decayed, key))
            rate = pl.read(beta, [t, head])
            delta = pl.mul(pl.sub(value, prediction), rate)
            ones = pl.full([DIM, VALUE_TILE], dtype=pl.FP32, value=1.0)
            update = pl.row_expand_mul(pl.col_expand_mul(ones, delta), key)
            next_state = pl.add(decayed, update)
            result[row:row + 1, col:col + VALUE_TILE] = pl.col_sum(pl.row_expand_mul(next_state, query_col))
            following = pl.cast(pl.read(owner_ids, [pl.min(t + 1, tokens - 1)]), pl.INDEX)
            if t + 1 == tokens or owner != following:
                state[owner, r:r + DIM, col:col + VALUE_TILE] = next_state
            final, = pl.yield_(next_state)
    return state, out


@pl.jit
def gated_delta(
    q: pl.Tensor[[TOKENS, HEADS, DIM], pl.FP32],
    k: pl.Tensor[[TOKENS, HEADS, DIM], pl.FP32],
    v: pl.Tensor[[TOKENS, HEADS, DIM], pl.BF16],
    decay: pl.Tensor[[TOKENS, HEADS], pl.FP32],
    beta: pl.Tensor[[TOKENS, HEADS], pl.FP32],
    state: pl.InOut[pl.Tensor[[HEADS * DIM, DIM], pl.FP32]],
    out: pl.Out[pl.Tensor[[TOKENS, HEADS, DIM], pl.FP32]],
):
    q.bind_dynamic(0, TOKENS)
    k.bind_dynamic(0, TOKENS)
    v.bind_dynamic(0, TOKENS)
    decay.bind_dynamic(0, TOKENS)
    beta.bind_dynamic(0, TOKENS)
    out.bind_dynamic(0, TOKENS)

    owners = pl.create_tensor([TOKENS], dtype=pl.INT32)
    with pl.at(level=pl.Level.CORE_GROUP):
        for t in pl.range(TOKENS):
            pl.write(owners, [t], pl.cast(0, pl.INT32))
    states = pl.reshape(state, [1, HEADS * DIM, DIM])
    updated, out = recurrent(q, k, v, decay, beta, states, owners, out)
    return state, out


def reference(data):
    state = data["state"].reshape(HEADS, DIM, DIM)
    for t, query in enumerate(data["q"]):
        key = data["k"][t, :, :, None]
        state.mul_(data["decay"][t, :, None, None])
        prediction = (state * key).sum(1)
        error = data["v"][t].float() - prediction
        state.add_(key * (error * data["beta"][t, :, None])[:, None, :])
        data["out"][t].copy_((state * (query * DIM ** -0.5)[:, :, None]).sum(1))


if __name__ == "__main__":
    import argparse
    import torch
    from golden import TensorSpec, run

    parser = argparse.ArgumentParser()
    parser.add_argument("-d", "--device", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(42)
    for length in (1, 65):
        shape = [length, HEADS, DIM]
        controls = [length, HEADS]
        specs = [
            TensorSpec("q", shape, torch.float32, torch.nn.functional.normalize(torch.randn(shape), dim=-1)),
            TensorSpec("k", shape, torch.float32, torch.nn.functional.normalize(torch.randn(shape), dim=-1)),
            TensorSpec("v", shape, torch.bfloat16, torch.randn),
            TensorSpec("decay", controls, torch.float32, torch.rand),
            TensorSpec("beta", controls, torch.float32, torch.rand(controls).bfloat16().float()),
            TensorSpec("state", [HEADS * DIM, DIM], torch.float32, torch.randn),
            TensorSpec("out", shape, torch.float32),
        ]
        result = run(
            fn=gated_delta,
            specs=specs,
            golden_fn=reference,
            config=dict(backend_type="a2a3", execution_mode=False, device_id=args.device),
            atol=1e-5,
            rtol=1e-5,
        )
        if not result.passed:
            raise SystemExit(result.error or 1)
