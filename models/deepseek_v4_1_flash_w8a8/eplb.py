# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: devices=2
"""EPLB ABI v2 for DeepSeek-V4.1 A3 W8A8: replica routing, load publication, and migration.

Frozen conventions (serving checks them through ``EPLB_ABI_VERSION``):

- placement: ``logical_to_physical[bank_layers * E, R]`` and
  ``replica_count[bank_layers * E]``; layer ``L`` reads bank ``L % bank_layers``.
- routing: ``make_replica_lookup`` maps the gate's logical top-k ids to physical
  slots.
- load: ``publish_counts`` writes ``[bank_layer, 0:C]`` of a
  ``[bank_layers, C_PAD]`` history when ``control[1]`` is nonzero, optionally
  accumulating into the slot counts of the same wave. Every entry that exposes
  the table passes it as ``pl.InOut``, so an unsampled call keeps the contents
  the caller supplied instead of returning an unwritten ``pl.Out`` region.
- migration: ``make_eplb_transfer`` moves the six resident expert tensors
  ``[R, C, ...]`` through receive windows and two completion barriers. Serving
  dispatches every migrated layer on one persistent L3 worker with retained
  CommDomains and ``reset_persistent_windows=False``, so each peer's signal
  count keeps growing across calls: the caller passes ``epoch`` >= 1, the
  1-based call number.
"""

import pypto.language as pl
import pypto.language.distributed as pld

EPLB_ABI_VERSION = 2


# === Routing & Load Publication ==============================================


def make_replica_lookup(*, logical_experts: int, ranks: int, bank_layers: int, single_replica: bool):
    """Select one physical slot inside the task that consumes the logical gate IDs."""
    BANK_ROWS = bank_layers * logical_experts

    @pl.jit.inline
    def lookup(
        mapping: pl.Tensor[[BANK_ROWS, ranks], pl.INT32],
        counts: pl.Tensor[[BANK_ROWS], pl.INT32],
        layer: pl.Scalar[pl.INT32],
        expert: pl.Scalar[pl.INT32],
        seed: pl.Scalar[pl.INDEX],
    ) -> pl.Scalar[pl.INT32]:
        row = (layer % bank_layers) * logical_experts + expert
        if single_replica:
            replica = 0
        else:
            replica = seed % pl.read(counts, [row])
        return pl.read(mapping, [row, replica])

    return lookup


def make_load_publisher(*, local_slots: int, bank_layers: int, count_cols: int = 2):
    """Publish a sampled row inside dispatch's existing count-finalization task."""
    C = local_slots
    C_PAD = (C + 15) // 16 * 16

    @pl.jit.inline
    def publish_counts(
        counts: pl.Tensor[[C, count_cols], pl.INT32],
        output: pl.Tensor[[bank_layers, C_PAD], pl.INT32],
        control: pl.Tensor[[2], pl.INT32],
        layer: pl.Scalar[pl.INT32],
        wave: pl.Scalar[pl.INT32],
    ):
        if pl.read(control, [1]) != 0:
            bank_layer = layer % bank_layers
            row = pl.tile.full([1, C_PAD], dtype=pl.INT32, value=0)
            for expert in pl.range(C):
                value = pl.read(counts, [expert, 0])
                if wave != 0:
                    value = value + pl.read(output, [bank_layer, expert])
                pl.tile.write(row, [0, expert], value)
            pl.tile.store(row, [bank_layer, 0], output)
        return counts

    return publish_counts


# === Migration ===============================================================


def _eplb_transfer_dims(ranks: int, local_slots: int, hidden_size: int, intermediate_size: int):
    if min(ranks, local_slots, hidden_size, intermediate_size) <= 0:
        raise ValueError("EPLB transfer dimensions must be positive")
    return ranks, local_slots, hidden_size * intermediate_size, intermediate_size, hidden_size


def _make_eplb_transfer_layer(*, ranks: int, local_slots: int, hidden_size: int, intermediate_size: int):
    """Specialize the six-tensor migration kernel to one resident weight bank."""
    R, C, W, I, D = _eplb_transfer_dims(ranks, local_slots, hidden_size, intermediate_size)
    COPY_COL_TILE = 8192
    MOVE_WORKERS = min(8, C)

    @pl.jit
    def eplb_transfer_layer(
        routes: pl.Tensor[[1 + R * C, 3], pl.INT32],
        installs: pl.Tensor[[1 + C], pl.INT32],
        receive_w1: pld.DistributedTensor[[C, W], pl.INT8],
        receive_w1_scale: pld.DistributedTensor[[C, I], pl.FP32],
        receive_w3: pld.DistributedTensor[[C, W], pl.INT8],
        receive_w3_scale: pld.DistributedTensor[[C, I], pl.FP32],
        receive_w2: pld.DistributedTensor[[C, W], pl.INT8],
        receive_w2_scale: pld.DistributedTensor[[C, D], pl.FP32],
        sources_done: pld.DistributedTensor[[R, 1], pl.INT32],
        installed: pld.DistributedTensor[[R, 1], pl.INT32],
        w1: pl.InOut[pl.Tensor[[C, W], pl.INT8]],
        w1_scale: pl.InOut[pl.Tensor[[C, I], pl.FP32]],
        w3: pl.InOut[pl.Tensor[[C, W], pl.INT8]],
        w3_scale: pl.InOut[pl.Tensor[[C, I], pl.FP32]],
        w2: pl.InOut[pl.Tensor[[C, W], pl.INT8]],
        w2_scale: pl.InOut[pl.Tensor[[C, D], pl.FP32]],
        my_rank: pl.Scalar[pl.INT32],
        epoch: pl.Scalar[pl.INT32],
    ):
        # All resident reads finish before any resident write, including local moves.
        with pl.spmd(MOVE_WORKERS, name_hint="eplb_read_sources") as copies_tid:
            worker = pl.tile.get_block_idx()
            for move in pl.range(worker, pl.read(routes, [0, 0]), MOVE_WORKERS):
                source_slot = pl.read(routes, [move + 1, 0])
                peer = pl.read(routes, [move + 1, 1])
                slot = pl.read(routes, [move + 1, 2])
                pld.tensor.put(
                    receive_w1, peer, w1,
                    [slot, 0], [source_slot, 0], [1, W], chunk_cols=COPY_COL_TILE,
                )
                pld.tensor.put(
                    receive_w1_scale, peer, w1_scale,
                    [slot, 0], [source_slot, 0], [1, I], chunk_cols=COPY_COL_TILE,
                )
                pld.tensor.put(
                    receive_w3, peer, w3,
                    [slot, 0], [source_slot, 0], [1, W], chunk_cols=COPY_COL_TILE,
                )
                pld.tensor.put(
                    receive_w3_scale, peer, w3_scale,
                    [slot, 0], [source_slot, 0], [1, I], chunk_cols=COPY_COL_TILE,
                )
                pld.tensor.put(
                    receive_w2, peer, w2,
                    [slot, 0], [source_slot, 0], [1, W], chunk_cols=COPY_COL_TILE,
                )
                pld.tensor.put(
                    receive_w2_scale, peer, w2_scale,
                    [slot, 0], [source_slot, 0], [1, D], chunk_cols=COPY_COL_TILE,
                )
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="eplb_notify_sources", deps=[copies_tid]) as push_tid:
            for peer in pl.range(R):
                if peer != my_rank:
                    pld.system.notify(sources_done, peer, [my_rank, 0], 1, op=pld.NotifyOp.AtomicAdd)

        with pl.at(level=pl.Level.CORE_GROUP, name_hint="eplb_wait_sources", deps=[push_tid]) as read_wait_tid:
            for peer in pl.range(R):
                if peer != my_rank:
                    pld.system.defer_wait(sources_done, [peer, 0], epoch, cmp=pld.WaitCmp.Ge)

        with pl.spmd(MOVE_WORKERS, name_hint="eplb_install", deps=[push_tid, read_wait_tid]) as writes_tid:
            worker = pl.tile.get_block_idx()
            for move in pl.range(worker, pl.read(installs, [0]), MOVE_WORKERS):
                slot = pl.read(installs, [move + 1])
                pld.tensor.get(w1, my_rank, receive_w1, [slot, 0], [slot, 0], [1, W], chunk_cols=COPY_COL_TILE)
                pld.tensor.get(
                    w1_scale, my_rank, receive_w1_scale,
                    [slot, 0], [slot, 0], [1, I], chunk_cols=COPY_COL_TILE,
                )
                pld.tensor.get(w3, my_rank, receive_w3, [slot, 0], [slot, 0], [1, W], chunk_cols=COPY_COL_TILE)
                pld.tensor.get(
                    w3_scale, my_rank, receive_w3_scale,
                    [slot, 0], [slot, 0], [1, I], chunk_cols=COPY_COL_TILE,
                )
                pld.tensor.get(w2, my_rank, receive_w2, [slot, 0], [slot, 0], [1, W], chunk_cols=COPY_COL_TILE)
                pld.tensor.get(
                    w2_scale, my_rank, receive_w2_scale,
                    [slot, 0], [slot, 0], [1, D], chunk_cols=COPY_COL_TILE,
                )
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="eplb_notify_installed", deps=[writes_tid]) as install_tid:
            for peer in pl.range(R):
                if peer != my_rank:
                    pld.system.notify(installed, peer, [my_rank, 0], 1, op=pld.NotifyOp.AtomicAdd)

        with pl.at(level=pl.Level.CORE_GROUP, name_hint="eplb_wait_install", deps=[install_tid]):
            for peer in pl.range(R):
                if peer != my_rank:
                    pld.system.defer_wait(installed, [peer, 0], epoch, cmp=pld.WaitCmp.Ge)

        return w1, w1_scale, w3, w3_scale, w2, w2_scale

    return eplb_transfer_layer


def make_eplb_transfer(*, ranks: int, local_slots: int, hidden_size: int, intermediate_size: int):
    """EPLB HOST ABI v2: one migration call whose `epoch` is the 1-based call number."""
    R, C, W, I, D = _eplb_transfer_dims(ranks, local_slots, hidden_size, intermediate_size)
    eplb_transfer_layer = _make_eplb_transfer_layer(
        ranks=ranks, local_slots=local_slots,
        hidden_size=hidden_size, intermediate_size=intermediate_size,
    )

    @pl.jit.host
    def l3_eplb_transfer_layer(
        routes: pl.Tensor[[R, 1 + R * C, 3], pl.INT32],
        installs: pl.Tensor[[R, 1 + C], pl.INT32],
        w1: pl.InOut[pl.Array[R, pl.Tensor[[C, W], pl.INT8]]],
        w1_scale: pl.InOut[pl.Array[R, pl.Tensor[[C, I], pl.FP32]]],
        w3: pl.InOut[pl.Array[R, pl.Tensor[[C, W], pl.INT8]]],
        w3_scale: pl.InOut[pl.Array[R, pl.Tensor[[C, I], pl.FP32]]],
        w2: pl.InOut[pl.Array[R, pl.Tensor[[C, W], pl.INT8]]],
        w2_scale: pl.InOut[pl.Array[R, pl.Tensor[[C, D], pl.FP32]]],
        epoch: pl.Scalar[pl.INT32],
    ) -> None:
        """EPLB HOST ABI v2: six-tensor migration and completion epochs."""
        receive_w1_buf = pld.alloc_window_buffer([C, W], dtype=pl.INT8)
        receive_w1_scale_buf = pld.alloc_window_buffer([C, I], dtype=pl.FP32)
        receive_w3_buf = pld.alloc_window_buffer([C, W], dtype=pl.INT8)
        receive_w3_scale_buf = pld.alloc_window_buffer([C, I], dtype=pl.FP32)
        receive_w2_buf = pld.alloc_window_buffer([C, W], dtype=pl.INT8)
        receive_w2_scale_buf = pld.alloc_window_buffer([C, D], dtype=pl.FP32)
        sources_done_buf = pld.alloc_window_buffer([R, 1], dtype=pl.INT32)
        installed_buf = pld.alloc_window_buffer([R, 1], dtype=pl.INT32)
        for rank in pl.range(R):
            receive_w1 = pld.window(receive_w1_buf, [C, W], dtype=pl.INT8)
            receive_w1_scale = pld.window(receive_w1_scale_buf, [C, I], dtype=pl.FP32)
            receive_w3 = pld.window(receive_w3_buf, [C, W], dtype=pl.INT8)
            receive_w3_scale = pld.window(receive_w3_scale_buf, [C, I], dtype=pl.FP32)
            receive_w2 = pld.window(receive_w2_buf, [C, W], dtype=pl.INT8)
            receive_w2_scale = pld.window(receive_w2_scale_buf, [C, D], dtype=pl.FP32)
            sources_done = pld.window(sources_done_buf, [R, 1], dtype=pl.INT32)
            installed = pld.window(installed_buf, [R, 1], dtype=pl.INT32)
            eplb_transfer_layer(
                routes[rank], installs[rank],
                receive_w1, receive_w1_scale, receive_w3, receive_w3_scale, receive_w2, receive_w2_scale,
                sources_done, installed,
                w1[rank], w1_scale[rank], w3[rank], w3_scale[rank], w2[rank], w2_scale[rank],
                rank, epoch, device=rank,
            )

    return l3_eplb_transfer_layer


def make_eplb_transfer_rounds(*, rounds: int, ranks: int, local_slots: int,
                              hidden_size: int, intermediate_size: int):
    """Validation entry: `rounds` consecutive migrations on one retained domain."""
    if rounds < 1:
        raise ValueError("EPLB transfer validation needs at least one round")
    R, C, W, I, D = _eplb_transfer_dims(ranks, local_slots, hidden_size, intermediate_size)
    eplb_transfer_layer = _make_eplb_transfer_layer(
        ranks=ranks, local_slots=local_slots,
        hidden_size=hidden_size, intermediate_size=intermediate_size,
    )

    @pl.jit.host
    def l3_eplb_transfer_rounds(
        routes: pl.Tensor[[R, rounds, 1 + R * C, 3], pl.INT32],
        installs: pl.Tensor[[R, rounds, 1 + C], pl.INT32],
        w1: pl.InOut[pl.Tensor[[R, C, W], pl.INT8]],
        w1_scale: pl.InOut[pl.Tensor[[R, C, I], pl.FP32]],
        w3: pl.InOut[pl.Tensor[[R, C, W], pl.INT8]],
        w3_scale: pl.InOut[pl.Tensor[[R, C, I], pl.FP32]],
        w2: pl.InOut[pl.Tensor[[R, C, W], pl.INT8]],
        w2_scale: pl.InOut[pl.Tensor[[R, C, D], pl.FP32]],
        epoch0: pl.Scalar[pl.INT32],
    ):
        receive_w1_buf = pld.alloc_window_buffer([C, W], dtype=pl.INT8)
        receive_w1_scale_buf = pld.alloc_window_buffer([C, I], dtype=pl.FP32)
        receive_w3_buf = pld.alloc_window_buffer([C, W], dtype=pl.INT8)
        receive_w3_scale_buf = pld.alloc_window_buffer([C, I], dtype=pl.FP32)
        receive_w2_buf = pld.alloc_window_buffer([C, W], dtype=pl.INT8)
        receive_w2_scale_buf = pld.alloc_window_buffer([C, D], dtype=pl.FP32)
        sources_done_buf = pld.alloc_window_buffer([R, 1], dtype=pl.INT32)
        installed_buf = pld.alloc_window_buffer([R, 1], dtype=pl.INT32)
        for round_idx in pl.range(rounds):
            epoch = epoch0 + pl.cast(round_idx, pl.INT32)
            for rank in pl.range(R):
                receive_w1 = pld.window(receive_w1_buf, [C, W], dtype=pl.INT8)
                receive_w1_scale = pld.window(receive_w1_scale_buf, [C, I], dtype=pl.FP32)
                receive_w3 = pld.window(receive_w3_buf, [C, W], dtype=pl.INT8)
                receive_w3_scale = pld.window(receive_w3_scale_buf, [C, I], dtype=pl.FP32)
                receive_w2 = pld.window(receive_w2_buf, [C, W], dtype=pl.INT8)
                receive_w2_scale = pld.window(receive_w2_scale_buf, [C, D], dtype=pl.FP32)
                sources_done = pld.window(sources_done_buf, [R, 1], dtype=pl.INT32)
                installed = pld.window(installed_buf, [R, 1], dtype=pl.INT32)
                eplb_transfer_layer(
                    routes[rank, round_idx], installs[rank, round_idx],
                    receive_w1, receive_w1_scale, receive_w3, receive_w3_scale, receive_w2, receive_w2_scale,
                    sources_done, installed,
                    w1[rank], w1_scale[rank], w3[rank], w3_scale[rank], w2[rank], w2_scale[rank],
                    rank, epoch, device=rank,
                )
        return w1, w1_scale, w3, w3_scale, w2, w2_scale

    return l3_eplb_transfer_rounds


# === Routing & Load Publication Validation ===================================


def make_routing_test(*, logical_experts: int, ranks: int, tokens: int = 8, top_k: int = 6,
                      single_replica: bool = False, bank_layers: int = 1, layer: int = 0, wave: int = 0):
    """Build a distributed golden entry exercising make_replica_lookup and coprime seeds."""
    E, R, T, K = logical_experts, ranks, tokens, top_k
    BANK_ROWS = bank_layers * E
    lookup = make_replica_lookup(
        logical_experts=E, ranks=R, bank_layers=bank_layers, single_replica=single_replica,
    )

    @pl.jit
    def routing_test(
        logical_ids: pl.Tensor[[T, K], pl.INT32],
        mapping: pl.Tensor[[BANK_ROWS, R], pl.INT32],
        counts: pl.Tensor[[BANK_ROWS], pl.INT32],
        physical_ids: pl.Out[pl.Tensor[[T, K], pl.INT32]],
        rank: pl.Scalar[pl.INT32],
        epoch: pl.Scalar[pl.INT32],
    ):
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="eplb_routing_test"):
            for token in pl.range(T):
                for choice in pl.range(K):
                    expert = pl.read(logical_ids, [token, choice])
                    seed = (
                        token
                        + pl.cast(rank, pl.INDEX)
                        + pl.cast(wave, pl.INDEX) * 17
                        + choice
                        + pl.cast(epoch, pl.INDEX)
                    )
                    phys = lookup(mapping, counts, pl.cast(layer, pl.INT32), expert, seed)
                    pl.write(physical_ids, [token, choice], phys)
        return physical_ids

    @pl.jit.host
    def l3_routing_test(
        logical_ids: pl.Tensor[[R, T, K], pl.INT32],
        mapping: pl.Tensor[[R, BANK_ROWS, R], pl.INT32],
        counts: pl.Tensor[[R, BANK_ROWS], pl.INT32],
        physical_ids: pl.Out[pl.Tensor[[R, T, K], pl.INT32]],
        epoch: pl.Scalar[pl.INT32],
    ):
        for rank in pl.range(R):
            routing_test(
                logical_ids[rank], mapping[rank], counts[rank], physical_ids[rank],
                rank, epoch, device=rank,
            )
        return physical_ids

    return l3_routing_test


def _routing_placement(physical: int, logical_experts: int, bank_layers: int):
    """Distinct per-bank placements so a wrong bank lookup or identity fallback fails."""
    import torch

    mapping = torch.empty((bank_layers, physical), dtype=torch.int32)
    for bank in range(bank_layers):
        mapping[bank] = (
            bank * logical_experts
            + torch.roll(torch.arange(physical) % logical_experts, shifts=bank + 1)
        )
    return mapping.reshape(-1)


def build_routing_specs(*, logical_experts: int, ranks: int, redundant_experts: int,
                        tokens: int = 8, top_k: int = 6, bank_layers: int = 1):
    import torch

    from golden import ScalarSpec, TensorSpec

    physical = logical_experts + redundant_experts
    bank_rows = bank_layers * logical_experts
    if logical_experts < 8 or physical % ranks or physical // ranks > logical_experts:
        raise ValueError("Invalid routing fixture capacity")
    mapping = _routing_placement(physical, logical_experts, bank_layers)
    inverse = torch.full((bank_rows, ranks), -1, dtype=torch.int32)
    counts = torch.bincount(mapping, minlength=bank_rows).to(torch.int32)
    if int(counts.max()) > ranks:
        raise ValueError("A bank row cannot host more replicas than the placement table's rank axis")
    for bank_expert in range(bank_rows):
        locations = torch.nonzero(mapping == bank_expert).flatten().to(torch.int32)
        inverse[bank_expert, :len(locations)] = locations
    ids = torch.arange(ranks * tokens * top_k).reshape(ranks, tokens, top_k).remainder(logical_experts).int()
    inverse_stacked = inverse.unsqueeze(0).repeat(ranks, 1, 1)
    counts_stacked = counts.unsqueeze(0).repeat(ranks, 1)
    return [
        TensorSpec("logical_ids", [ranks, tokens, top_k], torch.int32, init_value=lambda: ids),
        TensorSpec("mapping", list(inverse_stacked.shape), torch.int32, init_value=lambda: inverse_stacked),
        TensorSpec("counts", list(counts_stacked.shape), torch.int32, init_value=lambda: counts_stacked),
        TensorSpec("physical_ids", [ranks, tokens, top_k], torch.int32),
        ScalarSpec("epoch", torch.int32, 5),
    ]


def make_golden_routing(*, bank_layers: int = 1, layer: int = 0, wave: int = 0):
    def golden_routing(tensors):
        import torch

        logical = tensors["logical_ids"].long()
        inverse = tensors["mapping"]
        counts = tensors["counts"]
        epoch = int(tensors["epoch"])
        bank_experts = inverse.shape[1] // bank_layers
        ranks, tokens, top_k = logical.shape
        result = torch.empty((ranks, tokens, top_k), dtype=torch.int32)
        for rank in range(ranks):
            for token in range(tokens):
                for choice in range(top_k):
                    expert = int(logical[rank, token, choice])
                    row = (layer % bank_layers) * bank_experts + expert
                    seed = token + rank + wave * 17 + choice + epoch
                    replica = seed % int(counts[rank, row])
                    result[rank, token, choice] = inverse[rank, row, replica]
        tensors["physical_ids"] = result

    return golden_routing


def make_load_test(*, ranks: int, local_slots: int, bank_layers: int = 2, count_cols: int = 2):
    """Build a distributed golden entry exercising sampled, unsampled, and multi-wave load updates."""
    R, C = ranks, local_slots
    C_PAD = (C + 15) // 16 * 16
    publish_counts = make_load_publisher(local_slots=C, bank_layers=bank_layers, count_cols=count_cols)

    @pl.jit
    def load_test(
        counts: pl.Tensor[[C, count_cols], pl.INT32],
        control: pl.Tensor[[2], pl.INT32],
        output: pl.InOut[pl.Tensor[[bank_layers, C_PAD], pl.INT32]],
        layer: pl.Scalar[pl.INT32],
        wave: pl.Scalar[pl.INT32],
    ):
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="eplb_load_test"):
            publish_counts(counts, output, control, layer, wave)
        return output

    @pl.jit.host
    def l3_load_test(
        counts: pl.Tensor[[R, C, count_cols], pl.INT32],
        control: pl.Tensor[[R, 2], pl.INT32],
        output: pl.InOut[pl.Tensor[[R, bank_layers, C_PAD], pl.INT32]],
        layer: pl.Scalar[pl.INT32],
        wave: pl.Scalar[pl.INT32],
    ):
        for rank in pl.range(R):
            load_test(counts[rank], control[rank], output[rank], layer, wave, device=rank)
        return output

    return l3_load_test


def build_load_specs(*, ranks: int, local_slots: int, bank_layers: int = 2, count_cols: int = 2,
                     record_enabled: int = 1, layer: int = 3, wave: int = 0):
    import torch

    from golden import ScalarSpec, TensorSpec

    C_PAD = (local_slots + 15) // 16 * 16
    counts = torch.arange(1, 1 + ranks * local_slots * count_cols, dtype=torch.int32).reshape(
        ranks, local_slots, count_cols
    )
    control = torch.zeros((ranks, 2), dtype=torch.int32)
    control[:, 1] = record_enabled
    # Seed distinct sentinel values so unsampled preservation and untouched bank rows are verified.
    initial = torch.arange(100, 100 + ranks * bank_layers * C_PAD, dtype=torch.int32).reshape(
        ranks, bank_layers, C_PAD
    )
    return [
        TensorSpec("counts", [ranks, local_slots, count_cols], torch.int32, init_value=lambda: counts),
        TensorSpec("control", [ranks, 2], torch.int32, init_value=lambda: control),
        TensorSpec("output", [ranks, bank_layers, C_PAD], torch.int32, init_value=lambda: initial.clone()),
        ScalarSpec("layer", torch.int32, layer),
        ScalarSpec("wave", torch.int32, wave),
    ]


def golden_load(tensors):
    import torch

    counts = tensors["counts"]
    control = tensors["control"]
    output = tensors["output"].clone()
    layer = int(tensors["layer"])
    wave = int(tensors["wave"])
    ranks, bank_layers, c_pad = output.shape
    local_slots = counts.shape[1]
    bank_layer = layer % bank_layers
    for rank in range(ranks):
        if int(control[rank, 1]) != 0:
            row = torch.zeros((c_pad,), dtype=torch.int32)
            if wave != 0:
                row[:local_slots] = output[rank, bank_layer, :local_slots] + counts[rank, :, 0]
            else:
                row[:local_slots] = counts[rank, :, 0]
            output[rank, bank_layer] = row
    tensors["output"] = output


# === Migration Validation ====================================================


TRANSFER_ROUNDS = 2


def build_transfer_specs(*, ranks: int, local_slots: int, hidden_size: int,
                         intermediate_size: int, rounds: int = TRANSFER_ROUNDS):
    """Exercise local moves, cross-rank copies, and two sequential rounds."""
    import torch

    from golden import ScalarSpec, TensorSpec

    R, C, D, I = ranks, local_slots, hidden_size, intermediate_size
    W = D * I
    if C < 4:
        raise ValueError("The transfer fixture needs at least four local slots")
    if rounds < 1:
        raise ValueError("The transfer fixture needs at least one round")

    def resident(limit):
        return torch.arange(R * C * limit, dtype=torch.float32).reshape(R, C, limit)

    w1 = (resident(W).to(torch.int32) % 97).to(torch.int8)
    w3 = (resident(W).to(torch.int32) % 89).to(torch.int8)
    w2 = (resident(W).to(torch.int32) % 83).to(torch.int8)
    w1_scale = resident(I) * 0.25
    w3_scale = resident(I) * 0.5 + 0.125
    w2_scale = resident(D) * 0.75 + 0.25

    plans = [
        [(0, 1, (1, 2)), (0, 2, (0, 3)), (1, 0, (1, 3)), (1, 1, (0, 3)), (1, 2, (0, 0))],
        [(0, 3, (0, 1)), (1, 3, (0, 2)), (1, 1, (1, 0)), (0, 0, (1, 1))],
    ][:rounds]
    for slot in range(4, C):
        plans[0].extend(((0, slot, (1, slot)), (1, slot, (0, slot))))
    routes = torch.zeros((R, rounds, 1 + R * C, 3), dtype=torch.int32)
    installs = torch.zeros((R, rounds, 1 + C), dtype=torch.int32)
    for round_idx, moves in enumerate(plans):
        for dest, slot, (source_rank, source_slot) in moves:
            routes[source_rank, round_idx, 0, 0] += 1
            send = int(routes[source_rank, round_idx, 0, 0])
            routes[source_rank, round_idx, send] = torch.tensor([source_slot, dest, slot])
            installs[dest, round_idx, 0] += 1
            installs[dest, round_idx, int(installs[dest, round_idx, 0])] = slot

    return [
        TensorSpec("routes", list(routes.shape), torch.int32, init_value=lambda: routes),
        TensorSpec("installs", list(installs.shape), torch.int32, init_value=lambda: installs),
        TensorSpec("w1", [R, C, W], torch.int8, init_value=lambda: w1),
        TensorSpec("w1_scale", [R, C, I], torch.float32, init_value=lambda: w1_scale),
        TensorSpec("w3", [R, C, W], torch.int8, init_value=lambda: w3),
        TensorSpec("w3_scale", [R, C, I], torch.float32, init_value=lambda: w3_scale),
        TensorSpec("w2", [R, C, W], torch.int8, init_value=lambda: w2),
        TensorSpec("w2_scale", [R, C, D], torch.float32, init_value=lambda: w2_scale),
        ScalarSpec("epoch0", torch.int32, 1),
    ]


def golden_transfer(tensors):
    """Reference: apply each round's plan to the state it starts from."""
    names = ("w1", "w1_scale", "w3", "w3_scale", "w2", "w2_scale")
    routes, installs = tensors["routes"], tensors["installs"]
    ranks, rounds = routes.shape[:2]
    for round_idx in range(rounds):
        before = {name: tensors[name].clone() for name in names}
        written = set()
        for source in range(ranks):
            entries = routes[source, round_idx]
            for src, dest, slot in entries[1:1 + int(entries[0, 0])].tolist():
                assert (dest, slot) not in written
                written.add((dest, slot))
                for name in names:
                    tensors[name][dest, slot] = before[name][source, src]
        expected = set()
        for dest in range(ranks):
            slots = installs[dest, round_idx]
            expected.update((dest, slot) for slot in slots[1:1 + int(slots[0])].tolist())
        assert written == expected


if __name__ == "__main__":
    import argparse

    from golden import ratio_allclose, run
    from pypto.ir import DistributedConfig

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-p", "--platform", choices=("a2a3", "a5"), default="a2a3")
    parser.add_argument("--sim", action="store_true")
    parser.add_argument("--case", choices=("all", "routing", "load", "transfer"), default="all")
    parser.add_argument("--ep", type=int, choices=(2, 4, 8, 16), default=2)
    parser.add_argument("--logical-experts", type=int, default=16)
    parser.add_argument("--redundant-experts", type=int, default=4)
    parser.add_argument("--num-tokens", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--local-slots", type=int, default=4)
    parser.add_argument("--hidden-size", type=int, default=8)
    parser.add_argument("--intermediate-size", type=int, default=16)
    parser.add_argument("-d", "--devices", default=None)
    parser.add_argument("--compile-only", action="store_true")
    args = parser.parse_args()
    if args.devices is None and not args.sim:
        parser.error("--devices is required for device execution")
    try:
        devices = list(range(args.ep)) if args.devices is None else [int(d) for d in args.devices.split(",")]
    except ValueError:
        parser.error("--devices must be a comma-separated integer list")
    if len(devices) != args.ep:
        parser.error("Device count must match EP")
    if any(device < 0 for device in devices) or len(set(devices)) != len(devices):
        parser.error("Device IDs must be distinct and non-negative")
    config = dict(backend_type=args.platform, execution_mode=args.sim,
                  distributed_config=DistributedConfig(device_ids=devices, num_sub_workers=0))
    results = []
    if args.case in ("all", "routing"):
        routing_cases = [
            dict(redundant_experts=0, single_replica=True, bank_layers=1, layer=0, wave=0),
            dict(redundant_experts=args.redundant_experts, single_replica=False,
                 bank_layers=2, layer=3, wave=1),
        ]
        for subcase in routing_cases:
            fn = make_routing_test(
                logical_experts=args.logical_experts, ranks=args.ep,
                tokens=args.num_tokens, top_k=args.top_k,
                single_replica=subcase["single_replica"],
                bank_layers=subcase["bank_layers"],
                layer=subcase["layer"], wave=subcase["wave"],
            )
            results.append(run(
                fn=fn,
                specs=build_routing_specs(
                    logical_experts=args.logical_experts, ranks=args.ep,
                    redundant_experts=subcase["redundant_experts"],
                    tokens=args.num_tokens, top_k=args.top_k,
                    bank_layers=subcase["bank_layers"],
                ),
                golden_fn=make_golden_routing(
                    bank_layers=subcase["bank_layers"],
                    layer=subcase["layer"], wave=subcase["wave"],
                ),
                compile_only=args.compile_only,
                config=config,
                rtol=0,
                atol=0,
                compare_fn={"physical_ids": ratio_allclose(atol=0, rtol=0, max_error_ratio=0)},
            ))
    if args.case in ("all", "load"):
        load_fn = make_load_test(ranks=args.ep, local_slots=args.local_slots, bank_layers=2)
        for record_enabled, wave in ((1, 0), (1, 1), (0, 0)):
            results.append(run(
                fn=load_fn,
                specs=build_load_specs(
                    ranks=args.ep, local_slots=args.local_slots, bank_layers=2,
                    record_enabled=record_enabled, layer=3, wave=wave,
                ),
                golden_fn=golden_load,
                compile_only=args.compile_only,
                config=config,
                rtol=0,
                atol=0,
                compare_fn={"output": ratio_allclose(atol=0, rtol=0, max_error_ratio=0)},
            ))
    if args.case in ("all", "transfer"):
        fn = make_eplb_transfer_rounds(
            rounds=TRANSFER_ROUNDS, ranks=args.ep, local_slots=args.local_slots,
            hidden_size=args.hidden_size, intermediate_size=args.intermediate_size,
        )
        results.append(run(
            fn=fn,
            specs=build_transfer_specs(
                ranks=args.ep, local_slots=args.local_slots,
                hidden_size=args.hidden_size, intermediate_size=args.intermediate_size,
                rounds=TRANSFER_ROUNDS,
            ),
            golden_fn=golden_transfer,
            compile_only=args.compile_only,
            config=config,
            rtol=0,
            atol=0,
        ))
    if not all(result.passed for result in results):
        raise SystemExit(next((result.error for result in results if not result.passed),
                              "EPLB validation failed"))
