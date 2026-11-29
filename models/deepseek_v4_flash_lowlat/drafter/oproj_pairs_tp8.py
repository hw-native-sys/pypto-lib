# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Grouped output projection and tensor-parallel reduction."""

"""Drafter output projection transport preserving the original TP4 round points."""

import pypto.language as pl
import pypto.language.distributed as pld


GROUPS = 8
PAIR_COUNT = GROUPS // 2
LIVE_ROWS = 5
D = 4096
BAND = 1024
LANE_ROWS = GROUPS * LIVE_ROWS


@pl.jit.inline(auto_scope=False)
def gather_and_round_pairs(
    projected: pl.Tensor[[LIVE_ROWS,D],pl.FP32],
    common_weight_scale: pl.Tensor[[D],pl.FP32],
    combined: pl.Out[pl.Tensor[[LIVE_ROWS,D],pl.BF16]],
    window: pld.DistributedTensor[[2*LANE_ROWS,D],pl.FP32],
    signals: pld.DistributedTensor[[GROUPS,32],pl.INT32],
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    producer: pl.Scalar[pl.TASK_ID],
) -> pl.Scalar[pl.TASK_ID]:
    """Transfer unrounded output groups; round each original pair before folding.

    All eight inputs refer to the same five real B=1 draft tokens, in the
    original query order. The caller must keep the shared scale and previous
    lane's real retirement dependency. Epochs are positive and monotone here.
    """
    lane = pl.cast((epoch % 2) * LANE_ROWS,pl.INDEX)
    counter_lane=(epoch-1)%2
    expected=pl.cast(8*((epoch+1)//2),pl.INT32)
    with pl.spmd(GROUPS,name_hint="draft_tp8_publish_o_group_fused", allow_early_resolve=True,deps=[producer]) as done:
        peer = pl.tile.get_block_idx()
        pld.tensor.put(dst=window,peer=peer,src=projected,
                       dst_offsets=[lane+rank*LIVE_ROWS,0],src_offsets=[0,0],
                       shape=[LIVE_ROWS,D],chunk_rows=LIVE_ROWS,chunk_cols=D)
        pld.system.notify(target=signals,peer=peer,offsets=[counter_lane,0],
                          value=1,op=pld.NotifyOp.AtomicAdd)
        pld.system.wait(signal=signals,offsets=[counter_lane,0],expected=expected,cmp=pld.WaitCmp.Ge)
        col = peer * (D // GROUPS)
        weight_scale = pl.load(common_weight_scale,[col],[(D // GROUPS)])
        scale = pl.reshape(weight_scale,[1,(D // GROUPS)])
        a = pl.load(window,[lane,col],[LIVE_ROWS,(D // GROUPS)])
        b = pl.load(window,[lane+LIVE_ROWS,col],[LIVE_ROWS,(D // GROUPS)])
        zero = pl.tile.full([LIVE_ROWS,(D // GROUPS)],dtype=pl.FP32,value=0.0)
        p0 = pl.col_expand_mul(pl.add(pl.add(zero,a),b),scale)
        accum = pl.cast(pl.cast(p0,target_type=pl.BF16,mode="rint"),target_type=pl.FP32,mode="none")
        for pair in pl.range(1,PAIR_COUNT):
            first = lane + 2*pair*LIVE_ROWS
            left = pl.load(window,[first,col],[LIVE_ROWS,(D // GROUPS)])
            right = pl.load(window,[first+LIVE_ROWS,col],[LIVE_ROWS,(D // GROUPS)])
            pair_fp32 = pl.col_expand_mul(pl.add(pl.add(zero,left),right),scale)
            pair_bf16 = pl.cast(pair_fp32,target_type=pl.BF16,mode="rint")
            accum = pl.add(accum,pl.cast(pair_bf16,target_type=pl.FP32,mode="none"))
        pl.store(pl.cast(accum,target_type=pl.BF16,mode="rint"),[0,col],combined)
    return done
