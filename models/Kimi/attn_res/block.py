# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""A5 AttnRes block with a supplied BF16 delta for each attention and FFN sublayer."""

from __future__ import annotations

import pypto.language as pl

if __package__:
    from .config import HIDDEN_SIZE as D, HISTORY_CAPACITY, RMS_NORM_EPS, SLOTS_PER_BLOCK
    from .prepare import build_specs as prepare_specs, golden_prepare
    from .update import golden_update
    from .utils import AIV_INCLUDES, KERNEL_DIR
else:
    from config import HIDDEN_SIZE as D, HISTORY_CAPACITY, RMS_NORM_EPS, SLOTS_PER_BLOCK
    from prepare import build_specs as prepare_specs, golden_prepare
    from update import golden_update
    from utils import AIV_INCLUDES, KERNEL_DIR

# The private row holds the numerator, maximum and weight sum in vector_common.h.
PREPARED_WIDTH = D + 2
T = pl.dynamic("tokens")
S = pl.dynamic("slots")


@pl.jit.extern(core_type="aiv", aiv_source=KERNEL_DIR / "block_prepare.cpp", include_dirs=AIV_INCLUDES)
def _block_prepare(
    history: pl.Tensor, queries: pl.Tensor, gamma: pl.Tensor, prepared: pl.Out[pl.Tensor],
    y: pl.Out[pl.Tensor],
    valid_blocks: pl.Scalar[pl.INT32], score_eps: pl.Scalar[pl.FP32], norm_eps: pl.Scalar[pl.FP32],
) -> None:
    ...


@pl.jit.extern(core_type="aiv", aiv_source=KERNEL_DIR / "initial_update.cpp", include_dirs=AIV_INCLUDES)
def _initial_update(
    delta: pl.Tensor, query: pl.Tensor, prepared: pl.Tensor, gamma: pl.Tensor,
    partial: pl.Out[pl.Tensor], y: pl.Out[pl.Tensor],
    score_eps: pl.Scalar[pl.FP32], norm_eps: pl.Scalar[pl.FP32],
) -> None:
    ...


@pl.jit.extern(core_type="aiv", aiv_source=KERNEL_DIR / "block_update.cpp", include_dirs=AIV_INCLUDES)
def _block_update(
    delta: pl.Tensor, query: pl.Tensor, prepared: pl.Tensor, gamma: pl.Tensor,
    partial: pl.InOut[pl.Tensor], y: pl.Out[pl.Tensor],
    score_eps: pl.Scalar[pl.FP32], norm_eps: pl.Scalar[pl.FP32],
) -> None:
    ...


@pl.jit.extern(core_type="aiv", aiv_source=KERNEL_DIR / "end.cpp", include_dirs=AIV_INCLUDES)
def _end(delta: pl.Tensor, partial: pl.InOut[pl.Tensor], carry: pl.Out[pl.Tensor]) -> None:
    ...


@pl.jit.inline(auto_scope=False)
def _update_slot(
    deltas: pl.Tensor, queries: pl.Tensor, prepared: pl.Tensor, gammas: pl.Tensor,
    partial: pl.InOut[pl.Tensor], y: pl.InOut[pl.Tensor], slot: pl.Scalar[pl.INT64],
    score_eps: pl.Scalar[pl.FP32], norm_eps: pl.Scalar[pl.FP32], first: pl.constexpr,
):
    """Bind one sublayer's views of the prepared tensors and the shared running residual."""
    rows = partial.shape[0]
    workers = pl.min(rows, pl.system.available_aiv_count())
    delta = pl.reshape(deltas[slot - 1:slot, :, :], [rows, D])
    query = pl.reshape(queries[slot:slot + 1, :], [D])
    state = pl.reshape(prepared[slot:slot + 1, :, :], [rows, PREPARED_WIDTH])
    gamma = pl.reshape(gammas[slot:slot + 1, :], [D])
    target = pl.reshape(y[slot:slot + 1, :, :], [rows, D])
    if first:
        with pl.spmd(workers, name_hint="attn_res_initial_update"):
            _initial_update(delta, query, state, gamma, partial, target, score_eps, norm_eps)
    else:
        with pl.spmd(workers, name_hint="attn_res_update"):
            _block_update(delta, query, state, gamma, partial, target, score_eps, norm_eps)
    return partial, y


@pl.jit.inline(auto_scope=False)
def run_block_slots(
    history: pl.Tensor, queries: pl.Tensor, deltas: pl.Tensor, gammas: pl.Tensor,
    partial: pl.Tensor, y: pl.Tensor,
    valid_blocks: pl.Scalar[pl.INT32], score_eps: pl.Scalar[pl.FP32], norm_eps: pl.Scalar[pl.FP32],
):
    """Score the active prefix, normalize each sublayer input and leave the final delta for the caller."""
    rows = history.shape[0]
    slots = queries.shape[0]
    workers = pl.min(rows, pl.system.available_aiv_count())
    # The host publishes one immutable dispatch image for this call. A synchronized
    # Prepare refreshes the scalar cache on every available AIV before any consumer.
    # Slot zero is normalized in UB. Only slots 1 through S - 1 need a GM row.
    prepared = pl.create_tensor([slots, rows, PREPARED_WIDTH], dtype=pl.FP32)
    g0 = pl.reshape(gammas[0:1, :], [D])
    y0 = pl.reshape(y[0:1, :, :], [rows, D])
    with pl.spmd(pl.system.available_aiv_count(), sync_start=True, name_hint="attn_res_prepare"):
        _block_prepare(history, queries, g0, prepared, y0, valid_blocks, score_eps, norm_eps)

    # The first Update widens deltas[0] directly. Later slots accumulate in place.
    if slots > 1:
        _update_slot(deltas, queries, prepared, gammas, partial, y, 1, score_eps, norm_eps, True)
    else:
        # End adds the only delta in a single-slot block.
        with pl.spmd(workers, name_hint="attn_res_zero"):
            worker = pl.tile.get_block_idx()
            for row in pl.range(worker, rows, workers):
                partial[row:row + 1, :] = pl.full([1, D], dtype=pl.FP32, value=0.0)

    for slot in pl.range(2, slots):
        _update_slot(
            deltas, queries, prepared, gammas,
            partial, y, slot, score_eps, norm_eps, False,
        )

    return partial, y


@pl.jit.inline(auto_scope=False)
def run_attn_res_block(
    history: pl.Tensor, queries: pl.Tensor, deltas: pl.Tensor, gammas: pl.Tensor,
    partial: pl.Tensor, y: pl.Tensor, carry: pl.Tensor,
    valid_blocks: pl.Scalar[pl.INT32], score_eps: pl.Scalar[pl.FP32], norm_eps: pl.Scalar[pl.FP32],
):
    """Complete a standalone or final block and return its BF16 exit."""
    rows = history.shape[0]
    slots = queries.shape[0]
    workers = pl.min(rows, pl.system.available_aiv_count())
    partial, y = run_block_slots(history, queries, deltas, gammas, partial, y, valid_blocks, score_eps, norm_eps)
    last = pl.reshape(deltas[slots - 1:slots, :, :], [rows, D])
    with pl.spmd(workers, name_hint="attn_res_end"):
        _end(last, partial, carry)
    return partial, y, carry


@pl.jit
def attn_res_block(
    history: pl.Tensor[[T, HISTORY_CAPACITY, D], pl.FP32], queries: pl.Tensor[[S, D], pl.FP32],
    deltas: pl.Tensor[[S, T, D], pl.BF16], gammas: pl.Tensor[[S, D], pl.BF16],
    partial: pl.Out[pl.Tensor[[T, D], pl.FP32]],
    y: pl.Out[pl.Tensor[[S, T, D], pl.BF16]],
    carry: pl.Out[pl.Tensor[[T, D], pl.BF16]],
    valid_blocks: pl.Scalar[pl.INT32], score_eps: pl.Scalar[pl.FP32], norm_eps: pl.Scalar[pl.FP32],
):
    """Run the AttnRes portion of a block on the A5 host-build-graph runtime.

    History includes the block input. There is one BF16 delta and RMSNorm
    weight per slot. The caller supplies between one and eight valid rows.
    """
    pl.system.set_outer_calendar_hash(history.shape[0] * SLOTS_PER_BLOCK + queries.shape[0])
    return run_attn_res_block(
        history, queries, deltas, gammas, partial, y, carry, valid_blocks, score_eps, norm_eps,
    )


def golden_block(values):
    """Calculate the sublayer inputs and block exit from synthetic BF16 deltas."""
    import torch

    t = values["history"].shape[0]
    slots = values["queries"].shape[0]
    partial = values["partial"]
    deltas = values["deltas"]
    gammas = values["gammas"]
    y = values["y"]
    stats = dict(
        numerator=torch.empty(slots, t, D), logit_max=torch.empty(slots, t), exp_sum=torch.empty(slots, t),
    )
    golden_prepare({**values, **stats})
    partial.zero_()
    h = (stats["numerator"][0] / stats["exp_sum"][0, :, None]).bfloat16().float()
    inv = torch.rsqrt(h.square().mean(-1, keepdim=True) + values["norm_eps"])
    y[0].copy_(h * inv * gammas[0].float())
    for slot in range(1, slots):
        step = dict(
            delta=deltas[slot - 1], query=values["queries"][slot], gamma=gammas[slot],
            partial=partial, y=y[slot], score_eps=values["score_eps"], norm_eps=values["norm_eps"],
            numerator=stats["numerator"][slot], logit_max=stats["logit_max"][slot], exp_sum=stats["exp_sum"][slot],
        )
        golden_update(step)
    partial.add_(deltas[-1].float())
    values["carry"].copy_(partial)


def build_specs(tokens, slots=SLOTS_PER_BLOCK, valid_blocks=4, *, seed=31, score_eps=RMS_NORM_EPS, norm_eps=RMS_NORM_EPS):
    """Supply one BF16 increment and the corresponding input RMSNorm weight per sublayer."""
    import torch
    from golden import ScalarSpec, TensorSpec

    if valid_blocks < 1:
        raise ValueError("The block input must occupy a valid history row.")
    prepare = prepare_specs(tokens, slots, valid_blocks, seed=seed, score_eps=score_eps)
    history, queries, *_, valid, score = prepare

    def folded_queries():
        q = queries.init_value()
        if slots > 1:
            # Equal logits expose BF16 ties at the first merge.
            q[1].zero_()
        return q

    def deltas():
        return torch.randn(slots, tokens, D, generator=torch.Generator().manual_seed(seed + 2))

    def gammas():
        return 1 + 0.1 * torch.randn(slots, D, generator=torch.Generator().manual_seed(seed + 3))

    return [
        history,
        TensorSpec("queries", [slots, D], torch.float32, init_value=folded_queries),
        TensorSpec("deltas", [slots, tokens, D], torch.bfloat16, init_value=deltas),
        TensorSpec("gammas", [slots, D], torch.bfloat16, init_value=gammas),
        TensorSpec("partial", [tokens, D], torch.float32),
        TensorSpec("y", [slots, tokens, D], torch.bfloat16),
        TensorSpec("carry", [tokens, D], torch.bfloat16),
        valid, score, ScalarSpec("norm_eps", torch.float32, norm_eps),
    ]


def block_ring_heap(tokens, slots, *, include_partial=False):
    """Raise the A5 graph heap cap for the live FP32 scratch tensors."""
    # A standalone block receives partial from the caller. Forward allocates
    # it alongside the prepared rows and reuses this space across blocks.
    elements = slots * PREPARED_WIDTH
    if include_partial:
        elements += D
    required = tokens * elements * 4
    if required <= 256 * 1024**2:
        return None
    return 1 << (required - 1).bit_length()


def compare_slots(actual, expected, **kwargs):
    """Enforce the Update outlier budget for each individual sublayer."""
    from golden import ratio_allclose

    compare = ratio_allclose(atol=0, rtol=1e-3, max_error_ratio=0.001)
    for slot, (a, b) in enumerate(zip(actual, expected, strict=True)):
        passed, detail = compare(a, b, **kwargs)
        if not passed:
            return False, f"Slot {slot} {detail}"
    return True, ""


if __name__ == "__main__":
    import argparse

    from golden import run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-p", "--platform", choices=["a5"], default="a5")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--slots", type=int, default=SLOTS_PER_BLOCK)
    parser.add_argument("--valid-blocks", type=int, default=4)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--save-data", action="store_true")
    parser.add_argument("--golden-data")
    parser.add_argument("--runtime-dir")
    args = parser.parse_args()
    specs = build_specs(args.tokens, args.slots, args.valid_blocks)
    heap = block_ring_heap(args.tokens, args.slots)
    result = run(
        fn=attn_res_block, specs=specs, golden_fn=golden_block,
        config=dict(backend_type=args.platform, device_id=args.device, execution_mode=False, ring_heap=heap),
        rtol=0, atol=0, compare_fn={"y": compare_slots},
        compile_only=args.compile_only, save_data=args.save_data, golden_data=args.golden_data,
        runtime_dir=args.runtime_dir, a5_default_runtime="host_build_graph",
    )
    if not result.passed:
        raise SystemExit(result.error or "AttnRes block validation failed")
