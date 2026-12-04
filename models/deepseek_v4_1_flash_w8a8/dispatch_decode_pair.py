# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Transfer each owned Decode token once per destination when ranks have two rows each."""

import pypto.language as pl
import pypto.language.distributed as pld
from config import FLASH


D = FLASH.hidden_size


TOPK = FLASH.num_experts_per_tok


AUX_WIDTH = 8


RECV_TILE = 16


PEER_MASK_WIDTH = 16


@pl.jit.inline(auto_scope=False)
def dispatch_decode_pair(
    indices: pl.Tensor, x: pl.Tensor, scales: pl.Tensor, weights: pl.Tensor,
    scale_out: pl.Tensor, weight_out: pl.Tensor, routes_out: pl.Tensor, counts_out: pl.Tensor,
    recv_meta: pld.DistributedTensor, recv_x: pld.DistributedTensor,
    recv_aux: pld.DistributedTensor, arrived: pld.DistributedTensor,
    rank: pl.Scalar[pl.INT32], epoch: pl.Scalar[pl.INT32],
    reuse_deps: pl.Array[1, pl.TASK_ID],
    peers: pl.constexpr, experts: pl.constexpr, slab_rows: pl.constexpr,
):
    rows_per_rank = slab_rows * TOPK
    ids = pl.create_tensor([1, experts], dtype=pl.INT32)
    aux = pl.create_tensor([2, AUX_WIDTH], dtype=pl.FP32)
    masks = pl.create_tensor([1, PEER_MASK_WIDTH], dtype=pl.INT32)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="dispatch_pair_stage",
               deps=[reuse_deps], allow_early_resolve=False) as staged:
        masks_tile = pl.tile.full([1, PEER_MASK_WIDTH], dtype=pl.INT32, value=0)
        ids_tile = pl.tile.full([1, experts], dtype=pl.INT32, value=-1)
        for token in pl.range(2):
            aux_tile = pl.tile.full([1, AUX_WIDTH], dtype=pl.FP32, value=0.0)
            for choice in pl.range(TOPK):
                eid = pl.read(indices, [token, choice])
                dst = eid // experts
                mask = pl.tile.read(masks_tile, [0, dst])
                if token == 0:
                    pl.tile.write(masks_tile, [0, dst], pl.const(1, pl.INT32))
                elif mask < 2:
                    pl.tile.write(masks_tile, [0, dst], pl.cast(mask + 2, pl.INT32))
                pl.tile.write(ids_tile, [0, token * TOPK + choice], eid)
                pl.tile.write(aux_tile, [0, choice], pl.read(weights, [token, choice]))
            pl.tile.write(aux_tile, [0, TOPK], pl.read(scales, [0, token]))
            pl.store(aux_tile, [token, 0], aux)
        pl.store(masks_tile, [0, 0], masks)
        pl.store(ids_tile, [0, 0], ids)

    workers = pl.min(peers, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="dispatch_pair_push", deps=[staged], allow_early_resolve=False) as pushed:
        worker = pl.tile.get_block_idx()
        for dst in pl.range(worker, peers, workers):
            mask = pl.read(masks, [0, dst])
            if mask != 0:
                first = pl.cast(mask == 2, pl.INDEX)
                transfer_rows = 1 + pl.cast(mask == 3, pl.INDEX)
                offset = rank * rows_per_rank + first
                pld.tensor.put(dst=recv_x, peer=dst, src=x, dst_offsets=[offset, 0],
                               src_offsets=[first, 0], shape=[transfer_rows, D], chunk_rows=2)
                pld.tensor.put(dst=recv_aux, peer=dst, src=aux, dst_offsets=[offset, 0],
                               src_offsets=[first, 0], shape=[transfer_rows, AUX_WIDTH], chunk_rows=2)
            pld.tensor.put(dst=recv_meta, peer=dst, src=ids, dst_offsets=[rank, 0],
                           src_offsets=[0, 0], shape=[1, experts], chunk_rows=1)
            if dst != rank:
                pld.system.notify(target=arrived, peer=dst, offsets=[rank, 0, 0],
                                  value=epoch, op=pld.NotifyOp.Set)

    with pl.at(level=pl.Level.CORE_GROUP, name_hint="dispatch_pair_wait", deps=[pushed]) as ready:
        for src in pl.range(peers):
            if src != rank:
                pld.system.defer_wait(signal=arrived, offsets=[src, 0, 0], expected=epoch, cmp=pld.WaitCmp.Ge)

    route_stride = 2 * peers
    plan = pl.create_tensor([experts, route_stride], dtype=pl.INT32)
    with pl.at(level=pl.Level.CORE_GROUP, name_hint="dispatch_pair_plan", deps=[ready],
               allow_early_resolve=False) as planned:
        count = pl.array.create(experts, pl.INT32)
        for expert in pl.range(experts):
            count[expert] = 0
        # Gate produces unique expert IDs within each token. An expert can
        # therefore receive at most one route per token across all sources.
        for src in pl.range(peers):
            for slot in pl.range(2 * TOPK):
                eid = pl.read(recv_meta, [src, slot])
                if eid // experts == rank:
                    expert = eid % experts
                    cursor = count[expert]
                    pl.write(plan, [expert, cursor], pl.cast(src * rows_per_rank + slot, pl.INT32))
                    count[expert] = pl.cast(cursor + 1, pl.INT32)
        prefix = pl.cast(0, pl.INT32)
        for expert in pl.range(experts):
            expert_count = count[expert]
            pl.write(counts_out, [expert, 0], expert_count)
            pl.write(counts_out, [expert, 1], prefix)
            prefix = prefix + pl.cast((expert_count + RECV_TILE - 1) // RECV_TILE * RECV_TILE, pl.INT32)

    last = experts - 1
    last_start = pl.cast(pl.read(counts_out, [last, 1]), pl.INDEX)
    last_count = pl.cast(pl.read(counts_out, [last, 0]), pl.INDEX)
    recv_rows = pl.max(RECV_TILE, last_start + (last_count + RECV_TILE - 1) // RECV_TILE * RECV_TILE)
    x_out = pl.create_tensor([recv_rows, D], dtype=pl.INT8)
    tiles = experts * ((route_stride + RECV_TILE - 1) // RECV_TILE)
    gather_workers = pl.min(tiles, pl.system.available_aiv_count())
    with pl.spmd(gather_workers, name_hint="dispatch_pair_gather", deps=[planned],
                 allow_early_resolve=False) as gathered:
        worker = pl.tile.get_block_idx()
        for block in pl.range(worker, tiles, gather_workers):
            expert = block % experts
            first = block // experts * RECV_TILE
            rows = pl.cast(pl.read(counts_out, [expert, 0]), pl.INDEX)
            if first < rows:
                start = pl.cast(pl.read(counts_out, [expert, 1]), pl.INDEX)
                scale_tile = pl.tile.full([1, RECV_TILE], dtype=pl.FP32, value=0.0)
                weight_tile = pl.tile.full([1, RECV_TILE], dtype=pl.FP32, value=0.0)
                route_tile = pl.tile.full([1, RECV_TILE], dtype=pl.INT32, value=0)
                for row in pl.range(first, pl.min(first + RECV_TILE, rows)):
                    addr = pl.read(plan, [expert, row])
                    src = addr // rows_per_rank
                    slot = addr % rows_per_rank
                    offset = src * rows_per_rank + slot // TOPK
                    hidden = pl.load(recv_x, [offset, 0], [1, D])
                    x_out = pl.store(hidden, [start + row, 0], x_out)
                    pl.tile.write(scale_tile, [0, row - first], pl.read(recv_aux, [offset, TOPK]))
                    pl.tile.write(weight_tile, [0, row - first], pl.read(recv_aux, [offset, slot % TOPK]))
                    pl.tile.write(route_tile, [0, row - first], addr)
                pl.store(scale_tile, [0, start + first], scale_out)
                pl.store(weight_tile, [0, start + first], weight_out)
                pl.store(route_tile, [0, start + first], routes_out)
    return gathered, x_out












