# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# devices: 1
# ci: no-sim
"""Device state zeroing, 1-bank GDN snapshot restore, KV page copy, and prefix restore."""

import pypto.language as pl

from config import (
    GDN_SNAP_ROWS,
    POOL,
    STATE_SLOTS,
)

@pl.jit
def zero_state(slot_ids: pl.Tensor[[32], pl.INT32], conv_states: pl.InOut[pl.Tensor[[STATE_SLOTS, 48, 4, 5120], pl.BF16]], recurrent_states: pl.InOut[pl.Tensor[[STATE_SLOTS, 48, 24, 128, 128], pl.FP32]]):
    with pl.spmd(32 * 48, name_hint='qwen_zero_slot_state'):
        task = pl.tile.get_block_idx()
        slot = pl.read(slot_ids, [task // 48])
        layer = task % 48
        if slot >= 0:
            for tap in pl.range(4):
                for col in pl.range(40):
                    conv_states[slot:slot + 1, layer:layer + 1, tap:tap + 1, col * 128:col * 128 + 128] = pl.full([1, 1, 1, 128], dtype=pl.BF16, value=0.0)
            for head in pl.range(24):
                for row in pl.range(8):
                    recurrent_states[slot:slot + 1, layer:layer + 1, head:head + 1, row * 16:row * 16 + 16, 0:128] = pl.full([1, 1, 1, 16, 128], dtype=pl.FP32, value=0.0)
    return (conv_states, recurrent_states)


@pl.jit.host
def zero_state_host(slot_ids: pl.Tensor, conv_states: pl.InOut[pl.Tensor], recurrent_states: pl.InOut[pl.Tensor]):
    for rank in pl.range(2):
        zero_state(slot_ids[rank], conv_states[rank], recurrent_states[rank], device=rank)


@pl.jit
def restore_state(slot_ids: pl.Tensor[[32], pl.INT32], accepted_counts: pl.Tensor[[32], pl.INT32], conv_snapshots: pl.Tensor[[4, STATE_SLOTS, 48, 4, 5120], pl.BF16], recurrent_snapshots: pl.Tensor[[1, STATE_SLOTS, 48, 3504, 128], pl.FP32], conv_states: pl.InOut[pl.Tensor[[STATE_SLOTS, 48, 4, 5120], pl.BF16]], recurrent_states: pl.InOut[pl.Tensor[[STATE_SLOTS, 48, 24, 128, 128], pl.FP32]]):
    state_slots = pl.tensor.dim(conv_states, 0)
    snapshot_rows = pl.reshape(recurrent_snapshots, [state_slots * 48 * GDN_SNAP_ROWS, 128])
    recurrent_rows = pl.reshape(recurrent_states, [state_slots * 48 * 3072, 128])
    with pl.spmd(32 * 48, name_hint='qwen_restore_verified_prefix'):
        task = pl.tile.get_block_idx()
        entry = task // 48
        layer = task % 48
        slot = pl.read(slot_ids, [entry])
        if slot >= 0:
            accepted = pl.read(accepted_counts, [entry])
            step = accepted - 1
            for tap in pl.range(4):
                for col in pl.range(40):
                    source = pl.slice(conv_snapshots, [1, 1, 1, 1, 128], [step, slot, layer, tap, col * 128])
                    conv_states[slot:slot + 1, layer:layer + 1, tap:tap + 1, col * 128:col * 128 + 128] = pl.reshape(source, [1, 1, 1, 128])
            layer_slot = slot * 48 + layer
            snap_base = layer_slot * GDN_SNAP_ROWS
            state_base = layer_slot * 3072
            for value_half in pl.range(48):
                init_s = pl.load(snapshot_rows, [snap_base + value_half * 64, 0], [64, 128],
                                 target_memory=pl.MemorySpace.Vec)
                for tok, (prev_s,) in pl.range(accepted, init_values=(init_s,)):
                    op_row = snap_base + 3072 + (value_half * 3 + tok) * 3
                    decay = pl.load(snapshot_rows, [op_row, 0], [1, 128], target_memory=pl.MemorySpace.Vec)
                    key = pl.load(snapshot_rows, [op_row + 1, 0], [1, 128], target_memory=pl.MemorySpace.Vec)
                    factor = pl.load(snapshot_rows, [op_row + 2, 0], [1, 64], target_memory=pl.MemorySpace.Vec)
                    delta = pl.tile.reshape(factor, [64, 1])
                    decayed = pl.col_expand_mul(prev_s, decay)
                    broadcast = pl.row_expand_mul(pl.tile.full([64, 128], dtype=pl.FP32, value=1.0), delta)
                    restored, = pl.yield_(pl.add(decayed, pl.col_expand_mul(broadcast, key)))
                pl.store(restored, [state_base + value_half * 64, 0], recurrent_rows)
    return (conv_states, recurrent_states)


@pl.jit.host
def restore_host(slot_ids: pl.Tensor, accepted_counts: pl.Tensor, conv_snapshots: pl.Tensor, recurrent_snapshots: pl.Tensor, conv_states: pl.InOut[pl.Tensor], recurrent_states: pl.InOut[pl.Tensor]):
    for rank in pl.range(2):
        restore_state(slot_ids[rank], accepted_counts[rank], conv_snapshots[rank], recurrent_snapshots[rank], conv_states[rank], recurrent_states[rank], device=rank)


@pl.jit.inline
def reset_drafter_pages(dst_pages: pl.Tensor, key_pool: pl.Tensor, value_pool: pl.Tensor):
    pool_blocks = pl.tensor.dim(key_pool, 2)
    cache_rows = pl.tensor.dim(key_pool, 0) * 2 * pool_blocks * 128
    keys = pl.reshape(key_pool, [cache_rows, 256])
    values = pl.reshape(value_pool, [cache_rows, 256])
    with pl.spmd(64, name_hint="qwen_reset_drafter_pages"):
        task = pl.tile.get_block_idx()
        page = pl.read(dst_pages, [task // 2])
        head = task % 2
        if page > 0:
            first_row = ((32 + head) * pool_blocks + page) * 128
            zeros = pl.tile.full([32, 256], dtype=pl.BF16, value=0.0)
            for slab in pl.range(4):
                pl.store(zeros, [first_row + slab * 32, 0], keys)
                pl.store(zeros, [first_row + slab * 32, 0], values)
    return (key_pool, value_pool)


@pl.jit
def cache_copy_pages(src_pages: pl.Tensor[[32], pl.INT32], dst_pages: pl.Tensor[[32], pl.INT32], key_pool: pl.InOut[pl.Tensor[[17, 2, POOL, 128, 256], pl.BF16]], value_pool: pl.InOut[pl.Tensor[[17, 2, POOL, 128, 256], pl.BF16]]):
    if pl.read(src_pages, [0]) == -2:
        reset_drafter_pages(dst_pages, key_pool, value_pool)
    else:
        with pl.spmd(32 * 17 * 2, name_hint='qwen_prefix_page_cow'):
            task = pl.tile.get_block_idx()
            entry = task // 34
            layer = task % 34 // 2
            head = task % 2
            source = pl.read(src_pages, [entry])
            destination = pl.read(dst_pages, [entry])
            if source >= 0 and destination >= 0:
                k = pl.slice(key_pool, [1, 1, 1, 128, 256], [layer, head, source, 0, 0])
                v = pl.slice(value_pool, [1, 1, 1, 128, 256], [layer, head, source, 0, 0])
                key_pool[layer:layer + 1, head:head + 1, destination:destination + 1, 0:128, 0:256] = k
                value_pool[layer:layer + 1, head:head + 1, destination:destination + 1, 0:128, 0:256] = v
    return (key_pool, value_pool)


@pl.jit.host
def cache_copy_pages_host(src_pages: pl.Tensor, dst_pages: pl.Tensor, key_pool: pl.InOut[pl.Tensor], value_pool: pl.InOut[pl.Tensor]):
    for rank in pl.range(2):
        cache_copy_pages(src_pages[rank], dst_pages[rank], key_pool[rank], value_pool[rank], device=rank)


@pl.jit(auto_scope=False)
def prefix_restore_state(
    slot_ids: pl.Tensor[[32], pl.INT32],
    conv_source: pl.Tensor[[48, 4, 5120], pl.BF16],
    recurrent_source: pl.Tensor[[48, 24, 128, 128], pl.FP32],
    conv_states: pl.InOut[pl.Tensor[[STATE_SLOTS, 48, 4, 5120], pl.BF16]],
    recurrent_states: pl.InOut[pl.Tensor[[STATE_SLOTS, 48, 24, 128, 128], pl.FP32]],
):
    state_slots = pl.tensor.dim(conv_states, 0)
    with pl.spmd(48, name_hint='prefix_device_state_restore'):
        layer = pl.tile.get_block_idx()
        slot = pl.read(slot_ids, [0])
        if slot >= 0:
            if slot < state_slots:
                for tap in pl.range(4):
                    for col in pl.range(40):
                        conv_source_tile = pl.slice(conv_source, [1, 1, 128], [layer, tap, col * 128])
                        conv_states[slot:slot + 1, layer:layer + 1, tap:tap + 1, col * 128:col * 128 + 128] = pl.reshape(conv_source_tile, [1, 1, 1, 128])
                for head in pl.range(24):
                    for row in pl.range(8):
                        rec_source_tile = pl.slice(recurrent_source, [1, 1, 16, 128], [layer, head, row * 16, 0])
                        recurrent_states[slot:slot + 1, layer:layer + 1, head:head + 1, row * 16:row * 16 + 16, 0:128] = pl.reshape(rec_source_tile, [1, 1, 1, 16, 128])
    return conv_states, recurrent_states


@pl.jit.host
def prefix_restore_host(
    slot_ids: pl.Tensor[[2, 32], pl.INT32],
    conv_source: pl.Tensor[[2, 48, 4, 5120], pl.BF16],
    recurrent_source: pl.Tensor[[2, 48, 24, 128, 128], pl.FP32],
    conv_states: pl.InOut[pl.Tensor[[2, STATE_SLOTS, 48, 4, 5120], pl.BF16]],
    recurrent_states: pl.InOut[pl.Tensor[[2, STATE_SLOTS, 48, 24, 128, 128], pl.FP32]],
):
    for rank in pl.range(2):
        prefix_restore_state(slot_ids[rank], conv_source[rank], recurrent_source[rank], conv_states[rank], recurrent_states[rank], device=rank)


def _build_zero_state_specs(state_slots: int = 4):
    import torch
    from golden import TensorSpec

    def init_slots():
        slots = torch.full((32,), -1, dtype=torch.int32)
        slots[0] = 0
        slots[1] = 2
        return slots

    return [
        TensorSpec("slot_ids", [32], torch.int32, init_value=init_slots),
        TensorSpec("conv_states", [state_slots, 48, 4, 5120], torch.bfloat16,
                   init_value=lambda: torch.full((state_slots, 48, 4, 5120), 1.5, dtype=torch.bfloat16)),
        TensorSpec("recurrent_states", [state_slots, 48, 24, 128, 128], torch.float32,
                   init_value=lambda: torch.full((state_slots, 48, 24, 128, 128), -2.25, dtype=torch.float32)),
    ]


def _golden_zero_state(tensors):
    for slot in tensors["slot_ids"].tolist():
        if slot >= 0:
            tensors["conv_states"][slot].zero_()
            tensors["recurrent_states"][slot].zero_()


def _build_restore_state_specs(state_slots: int = 4):
    import torch
    from golden import TensorSpec

    def init_slots():
        slots = torch.full((32,), -1, dtype=torch.int32)
        slots[0] = 0
        slots[1] = 1
        slots[2] = 2
        return slots

    def init_accepted():
        acc = torch.zeros((32,), dtype=torch.int32)
        acc[0] = 1
        acc[1] = 2
        acc[2] = 3
        return acc

    def init_conv_snaps():
        gen = torch.Generator().manual_seed(501)
        return (torch.randn(4, state_slots, 48, 4, 5120, generator=gen) * 0.25).to(torch.bfloat16)

    def init_rec_snaps():
        gen = torch.Generator().manual_seed(502)
        snaps = torch.zeros((1, state_slots, 48, GDN_SNAP_ROWS, 128), dtype=torch.float32)
        snaps[0, :, :, :3072, :] = torch.randn(state_slots, 48, 3072, 128, generator=gen) * 0.1
        # Fill 1D replay operands (decay, key, delta) per value_half and token.
        op_view = snaps[0, :, :, 3072:, :]
        for vh in range(48):
            for tok in range(3):
                row = (vh * 3 + tok) * 3
                op_view[:, :, row, :] = 0.8 + 0.1 * torch.rand(state_slots, 48, 128, generator=gen)
                op_view[:, :, row + 1, :] = torch.randn(state_slots, 48, 128, generator=gen) * 0.2
                op_view[:, :, row + 2, :64] = torch.randn(state_slots, 48, 64, generator=gen) * 0.2
        return snaps

    return [
        TensorSpec("slot_ids", [32], torch.int32, init_value=init_slots),
        TensorSpec("accepted_counts", [32], torch.int32, init_value=init_accepted),
        TensorSpec("conv_snapshots", [4, state_slots, 48, 4, 5120], torch.bfloat16, init_value=init_conv_snaps),
        TensorSpec("recurrent_snapshots", [1, state_slots, 48, GDN_SNAP_ROWS, 128], torch.float32,
                   init_value=init_rec_snaps),
        TensorSpec("conv_states", [state_slots, 48, 4, 5120], torch.bfloat16,
                   init_value=lambda: torch.full((state_slots, 48, 4, 5120), -3.0, dtype=torch.bfloat16)),
        TensorSpec("recurrent_states", [state_slots, 48, 24, 128, 128], torch.float32,
                   init_value=lambda: torch.full((state_slots, 48, 24, 128, 128), -3.0, dtype=torch.float32)),
    ]


def _golden_restore_state(tensors):
    slots = tensors["slot_ids"].tolist()
    accepted = tensors["accepted_counts"].tolist()
    conv_snaps = tensors["conv_snapshots"]
    rec_snaps = tensors["recurrent_snapshots"][0]
    conv_out = tensors["conv_states"]
    rec_out = tensors["recurrent_states"].view(conv_out.shape[0], 48, 3072, 128)
    for idx, slot in enumerate(slots):
        if slot < 0:
            continue
        acc = accepted[idx]
        conv_out[slot].copy_(conv_snaps[acc - 1, slot])
        for vh in range(48):
            state = rec_snaps[slot, :, vh * 64 : (vh + 1) * 64, :].clone()
            for tok in range(acc):
                op_row = 3072 + (vh * 3 + tok) * 3
                decay = rec_snaps[slot, :, op_row : op_row + 1, :]
                key = rec_snaps[slot, :, op_row + 1 : op_row + 2, :]
                delta = rec_snaps[slot, :, op_row + 2, :64].unsqueeze(-1)
                state = state * decay + delta * key
            rec_out[slot, :, vh * 64 : (vh + 1) * 64, :].copy_(state)


def _build_cache_copy_specs(pool: int = 8, reset_drafter: bool = False):
    import torch
    from golden import TensorSpec

    def init_src():
        src = torch.full((32,), -1, dtype=torch.int32)
        if reset_drafter:
            src[0] = -2
        else:
            src[0] = 1
            src[1] = 2
        return src

    def init_dst():
        dst = torch.full((32,), -1, dtype=torch.int32)
        dst[0] = 4
        dst[1] = 5
        return dst

    def init_pool(seed):
        gen = torch.Generator().manual_seed(seed)
        return (torch.randn(17, 2, pool, 128, 256, generator=gen) * 0.5).to(torch.bfloat16)

    return [
        TensorSpec("src_pages", [32], torch.int32, init_value=init_src),
        TensorSpec("dst_pages", [32], torch.int32, init_value=init_dst),
        TensorSpec("key_pool", [17, 2, pool, 128, 256], torch.bfloat16, init_value=lambda: init_pool(511)),
        TensorSpec("value_pool", [17, 2, pool, 128, 256], torch.bfloat16, init_value=lambda: init_pool(512)),
    ]


def _golden_cache_copy(tensors):
    src = tensors["src_pages"].tolist()
    dst = tensors["dst_pages"].tolist()
    k = tensors["key_pool"]
    v = tensors["value_pool"]
    if src[0] == -2:
        for page in dst:
            if page > 0:
                k[16, :, page].zero_()
                v[16, :, page].zero_()
    else:
        for s, d in zip(src, dst):
            if s >= 0 and d >= 0:
                k[:, :, d].copy_(k[:, :, s])
                v[:, :, d].copy_(v[:, :, s])


def _build_prefix_restore_specs(state_slots: int = 4):
    import torch
    from golden import TensorSpec

    def init_slots():
        slots = torch.full((32,), -1, dtype=torch.int32)
        slots[0] = 2
        return slots

    def init_conv_src():
        gen = torch.Generator().manual_seed(521)
        return (torch.randn(48, 4, 5120, generator=gen) * 0.5).to(torch.bfloat16)

    def init_rec_src():
        gen = torch.Generator().manual_seed(522)
        return torch.randn(48, 24, 128, 128, generator=gen) * 0.25

    return [
        TensorSpec("slot_ids", [32], torch.int32, init_value=init_slots),
        TensorSpec("conv_source", [48, 4, 5120], torch.bfloat16, init_value=init_conv_src),
        TensorSpec("recurrent_source", [48, 24, 128, 128], torch.float32, init_value=init_rec_src),
        TensorSpec("conv_states", [state_slots, 48, 4, 5120], torch.bfloat16,
                   init_value=lambda: torch.zeros((state_slots, 48, 4, 5120), dtype=torch.bfloat16)),
        TensorSpec("recurrent_states", [state_slots, 48, 24, 128, 128], torch.float32,
                   init_value=lambda: torch.zeros((state_slots, 48, 24, 128, 128), dtype=torch.float32)),
    ]


def _golden_prefix_restore(tensors):
    slot = int(tensors["slot_ids"][0].item())
    if 0 <= slot < tensors["conv_states"].shape[0]:
        tensors["conv_states"][slot].copy_(tensors["conv_source"])
        tensors["recurrent_states"][slot].copy_(tensors["recurrent_source"])


if __name__ == "__main__":
    import argparse

    from golden import run

    parser = argparse.ArgumentParser(description="Qwen3.8-27B BF16 state-management golden tests.")
    parser.add_argument("-p", "--platform", dest="backend_type", choices=["a2a3", "a5"], default="a2a3")
    parser.add_argument("-d", "--device", type=int, default=0)
    parser.add_argument("--compile-only", action="store_true", default=False)
    args = parser.parse_args()

    cases = [
        ("zero_state", zero_state, _build_zero_state_specs(), _golden_zero_state, 0.0, 0.0),
        ("restore_state", restore_state, _build_restore_state_specs(), _golden_restore_state, 1e-4, 1e-4),
        ("cache_copy_pages_cow", cache_copy_pages, _build_cache_copy_specs(reset_drafter=False),
         _golden_cache_copy, 0.0, 0.0),
        ("cache_copy_pages_reset", cache_copy_pages, _build_cache_copy_specs(reset_drafter=True),
         _golden_cache_copy, 0.0, 0.0),
        ("prefix_restore_state", prefix_restore_state, _build_prefix_restore_specs(),
         _golden_prefix_restore, 0.0, 0.0),
    ]
    for name, fn, specs, golden_fn, rtol, atol in cases:
        print(f"[case] {name}", flush=True)
        result = run(
            fn=fn,
            specs=specs,
            golden_fn=golden_fn,
            config=dict(backend_type=args.backend_type, execution_mode=False, device_id=args.device),
            rtol=rtol,
            atol=atol,
            compile_only=args.compile_only,
        )
        if not result.passed:
            if result.error:
                print(result.error)
            raise SystemExit(f"FAILED {name}")
