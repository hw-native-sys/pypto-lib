# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Grouped output projection and tensor-parallel reduction."""

"""Eight-AIV Target publish, ordered reduction and HC for the native TP8 geometry."""

import pypto.language as pl
import pypto.language.distributed as pld

D = 4096
T = 6
TP = 8
T_PAD = 16
WINDOW_ROWS = 2 * TP * T_PAD
HC = 4
ROWS = 3
BAND = 1024


@pl.jit.inline(auto_scope=False)
def fused_exchange_hc(
    partial: pl.Tensor[[T,D],pl.FP32],
    window: pld.DistributedTensor[[WINDOW_ROWS,D],pl.FP32],
    signal: pld.DistributedTensor[[TP,1],pl.INT32],
    residual: pl.Tensor[[T,HC,D],pl.FP32],
    post: pl.Tensor[[T,HC],pl.FP32],
    comb: pl.Tensor[[T,HC*HC],pl.FP32],
    output: pl.Tensor[[T,HC,D],pl.FP32],
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    upstream: pl.Scalar[pl.TASK_ID],
    name: pl.constexpr,
    zero_seed: pl.constexpr,
):
    # Separate monotonically counted arrival slots for alternating data lanes.
    # Signal e+1 can overtake a slow e, but uses the other slot.
    lane = (epoch - 1) % 2
    lane_base = pl.cast(lane * TP * T_PAD, pl.INDEX)
    my_row = lane_base + pl.cast(rank,pl.INDEX)*T_PAD
    expected = pl.cast(TP * ((epoch+1)//2), pl.INT32)
    src = pl.reshape(residual,[T*HC,D])
    dst = pl.reshape(output,[T*HC,D])
    post_row = pl.reshape(post,[1,T*HC])
    comb_row = pl.reshape(comb,[1,T*HC*HC])

    with pl.spmd(TP,name_hint=name,allow_early_resolve=True,deps=[upstream]):
        peer = pl.tile.get_block_idx()
        # Every block publishes before it waits. All blocks read one local
        # completion word. No FFTS or runtime-wide synchronized start.
        pld.tensor.put(dst=window,peer=peer,src=partial,dst_offsets=[my_row,0],
                       src_offsets=[0,0],shape=[T,D],chunk_rows=T,chunk_cols=D)
        pld.system.notify(target=signal,peer=peer,offsets=[lane,0],value=1,
                          op=pld.NotifyOp.AtomicAdd)
        pld.system.wait(signal=signal,offsets=[lane,0],expected=expected,cmp=pld.WaitCmp.Ge)

        t0 = peer//(D//BAND)*ROWS
        d0 = peer%(D//BAND)*BAND
        if zero_seed:
            acc = pl.tile.full([ROWS,BAND],dtype=pl.FP32,value=0.0)
            for source_rank in pl.range(TP):
                base = lane_base+source_rank*T_PAD+t0
                acc = pl.add(acc,pl.load(window,[base,d0],[ROWS,BAND]))
        else:
            acc = pl.load(window,[lane_base+t0,d0],[ROWS,BAND])
            for source_rank in pl.range(1,TP):
                base = lane_base+source_rank*T_PAD+t0
                acc = pl.add(acc,pl.load(window,[base,d0],[ROWS,BAND]))
        narrowed = pl.cast(acc,target_type=pl.BF16,mode="rint")
        reduced = pl.cast(narrowed,target_type=pl.FP32)
        post_panel = pl.load(post_row,[0,0],[1,T*HC])
        comb_panel = pl.load(comb_row,[0,0],[1,T*HC*HC])
        for row in pl.pipeline(ROWS,stage=2):
            token = t0+row
            vec = pl.tile.slice(reduced,[1,BAND],[row,0])
            residual_panel = pl.load(src,[token*HC,d0],[HC,BAND])
            out_panel = pl.create_tile([HC,BAND],dtype=pl.FP32)
            # Process independent output channels at each FP32 fold step.
            # Keep separate mul/add and the original source order within each.
            mixed0 = pl.mul(vec,pl.tile.read(post_panel,[0,token*HC]))
            mixed1 = pl.mul(vec,pl.tile.read(post_panel,[0,token*HC+1]))
            mixed2 = pl.mul(vec,pl.tile.read(post_panel,[0,token*HC+2]))
            mixed3 = pl.mul(vec,pl.tile.read(post_panel,[0,token*HC+3]))
            for source in pl.unroll(HC):
                before = pl.tile.slice(residual_panel,[1,BAND],[source,0])
                coeff = token*HC*HC+source*HC
                part0 = pl.mul(before,pl.tile.read(comb_panel,[0,coeff]))
                part1 = pl.mul(before,pl.tile.read(comb_panel,[0,coeff+1]))
                part2 = pl.mul(before,pl.tile.read(comb_panel,[0,coeff+2]))
                part3 = pl.mul(before,pl.tile.read(comb_panel,[0,coeff+3]))
                mixed0 = pl.add(mixed0,part0)
                mixed1 = pl.add(mixed1,part1)
                mixed2 = pl.add(mixed2,part2)
                mixed3 = pl.add(mixed3,part3)
            out_panel[0:1,:] = mixed0
            out_panel[1:2,:] = mixed1
            out_panel[2:3,:] = mixed2
            out_panel[3:4,:] = mixed3
            pl.store(out_panel,[token*HC,d0],dst)
