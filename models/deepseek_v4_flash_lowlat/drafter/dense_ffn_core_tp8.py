# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Route TP8 Drafter expert rows and combine the quantized expert projections."""

import pypto.language as pl
import pypto.language.distributed as pld


TP=8
D=4096
ROWS=40
QUERIES=5
FANOUT=6
SHARED_EID=256
STRIPE=D//TP
GATE_ROWS=32
QUANT_COLS=8

GATE_INTER=256
INTER_TILE=128
K_TILE=512
M_TILE=16
CUBE_BLOCKS=24
EXPERTS=pl.dynamic("DRAFT_TP8_GATE_WEIGHT_BANK_COUNT")

ROW_PAD = 40
LOCAL_INTERMEDIATE = 256
FULL_HIDDEN = 4096
GATE_COLS = FULL_HIDDEN // TP
ROW_TILE = 8
D_TILE = 128
SCALE_LANE_ROWS = TP * ROW_PAD
SCALE_COLS = 8
INT8_AMAX_EPS = 1e-4
INT8_SCALE_MAX = 127.0

QCOL=256
INTER=TP*QCOL
MIDDLE_STRIPE=512
TILE=128
DYNAMIC_EXPERTS=pl.dynamic("DRAFT_TP8_EXPERT_COUNT")
MIDDLE_LANE_ROWS=TP*ROWS

B1_QUERY = 5
ROUTED = 6
COLS = 512
BAND = 128


@pl.jit.inline(auto_scope=False)
def dense_ffn_from_gate(
    q8: pl.Tensor[[32,4096],pl.INT8],
    q_scale: pl.Tensor[[32,1],pl.FP32],
    indices: pl.Tensor[[32,6],pl.INT32],
    router_weight: pl.Tensor[[32,6],pl.FP32],
    w1: pl.Tensor[[257,256,4096],pl.INT8,pl.NZ],
    s1: pl.Tensor[[257,256],pl.FP32],
    w3: pl.Tensor[[257,256,4096],pl.INT8,pl.NZ],
    s3: pl.Tensor[[257,256],pl.FP32],
    w2: pl.Tensor[[257,512,2048],pl.INT8,pl.NZ],
    s2: pl.Tensor[[257,512],pl.FP32],
    output: pl.Out[pl.Tensor[[5,4096],pl.BF16]],
    max_window: pld.DistributedTensor[[640,8],pl.FP32],
    max_flags: pld.DistributedTensor[[8,32],pl.INT32],
    q8_window: pld.DistributedTensor[[640,256],pl.INT8],
    q8_flags: pld.DistributedTensor[[8,32],pl.INT32],
    output_window: pld.DistributedTensor[[80,512],pl.BF16],
    output_flags: pld.DistributedTensor[[8,32],pl.INT32],
    rank: pl.Scalar[pl.INT32],
    live_tokens: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    ready: pl.Scalar[pl.TASK_ID],
    swiglu_limit: pl.constexpr,
) -> pl.Scalar[pl.TASK_ID]:
    """Use the same six routed results and shared result for each real row."""
    packed=pl.create_tensor([40,4096],dtype=pl.INT8)
    sx=pl.create_tensor([40,8],dtype=pl.FP32)
    route=pl.create_tensor([40,8],dtype=pl.FP32)
    slots=pl.create_tensor([40,8],dtype=pl.INT32)
    channel=pl.create_tensor([40,512],dtype=pl.FP32)
    packed_ready=pack_dense_route_rows(q8,q_scale,indices,router_weight,s2,
                                     packed,sx,route,slots,channel,live_tokens,ready)

    dots_gate=pl.create_tensor([40,256],dtype=pl.INT32)
    dots_up=pl.create_tensor([40,256],dtype=pl.INT32)
    activation=pl.create_tensor([40,256],dtype=pl.FP32)
    dots=project_expert_gate_up(packed,slots,w1,w3,dots_gate,dots_up,packed_ready)
    max_local=pl.create_tensor([40,8],dtype=pl.FP32)
    activated=activate_expert_gate_up(dots_gate,dots_up,sx,slots,s1,s3,activation,max_local,dots,swiglu_limit)

    q_local=pl.create_tensor([40,256],dtype=pl.INT8)
    dq=pl.create_tensor([40,8],dtype=pl.FP32)
    quantized=globally_scaled_rows(activation,max_local,q_local,dq,max_window,max_flags,rank,epoch,activated)
    all_channels=pl.create_tensor([40,2048],dtype=pl.INT8)
    gathered=gather_quantized_middle(q_local,all_channels,q8_window,q8_flags,rank,epoch,quantized)

    w2_partial=pl.create_tensor([40,512],dtype=pl.INT32)
    computed=project_w2_output_columns(all_channels,slots,w2,w2_partial,gathered)
    out_local=pl.create_tensor([5,512],dtype=pl.BF16)
    rounded=round_expert_stripe(w2_partial,dq,channel,route,live_tokens,out_local,computed)
    return replicate_drafter_output(out_local,output,output_window,output_flags,rank,epoch,rounded)


@pl.jit.inline(auto_scope=False)
def pack_dense_route_rows(
    q8: pl.Tensor[[GATE_ROWS,D],pl.INT8],
    q_scale: pl.Tensor[[GATE_ROWS,1],pl.FP32],
    indices: pl.Tensor[[GATE_ROWS,FANOUT],pl.INT32],
    router_weights: pl.Tensor[[GATE_ROWS,FANOUT],pl.FP32],
    expert_output_scales: pl.Tensor[[SHARED_EID+1,STRIPE],pl.FP32],
    packed_q: pl.Out[pl.Tensor[[ROWS,D],pl.INT8]],
    scales: pl.Out[pl.Tensor[[ROWS,QUANT_COLS],pl.FP32]],
    route_weights: pl.Out[pl.Tensor[[ROWS,QUANT_COLS],pl.FP32]],
    slots: pl.Out[pl.Tensor[[ROWS,8],pl.INT32]],
    w2_scales: pl.Out[pl.Tensor[[ROWS,STRIPE],pl.FP32]],
    live: pl.Scalar[pl.INT32],
    gate_done: pl.Scalar[pl.TASK_ID],
) -> pl.Scalar[pl.TASK_ID]:
    """One task consumes the legacy stable route order and owns non-overlapping rows."""
    # Each instance owns a 64 B sector in each scalar metadata buffer.
    with pl.spmd(ROWS//2,name_hint="draft_tp8_pack_gate_rows", allow_early_resolve=True,deps=[gate_done]) as retired:
        base=pl.tile.get_block_idx()*2
        for part in pl.unroll(2):
            row=base+part
            token=row//FANOUT
            k=row%FANOUT
            exp=pl.cast(-1,pl.INT32)
            x_scale=0.0
            route_weight=0.0
            if row>=QUERIES*FANOUT:
                token=row-QUERIES*FANOUT
                if token<live:
                    exp=pl.cast(SHARED_EID,pl.INT32)
                    x_scale=pl.read(q_scale,[token,0])
                    route_weight=1.0
            else:
                if token<live:
                    exp=pl.read(indices,[token,k])
                    x_scale=pl.read(q_scale,[token,0])
                    route_weight=pl.read(router_weights,[token,k])
            pl.write(slots,[row,0],exp)
            pl.write(scales,[row,0],x_scale)
            pl.write(route_weights,[row,0],route_weight)
            if exp>=0:
                for col in pl.range(0,D,1024):
                    values=pl.load(q8,[token,col],[1,1024])
                    pl.store(values,[row,col],packed_q)
                scale=pl.load(expert_output_scales,[exp,0],[1,STRIPE])
                pl.store(scale,[row,0],w2_scales)
            else:
                zeros=pl.tile.full([1,STRIPE],dtype=pl.FP32,value=0.0)
                pl.store(zeros,[row,0],w2_scales)
    return retired


@pl.jit.inline(auto_scope=False)
def replicate_drafter_output(
    stripe: pl.Tensor[[QUERIES,STRIPE],pl.BF16],
    result: pl.Out[pl.Tensor[[QUERIES,D],pl.BF16]],
    slots: pld.DistributedTensor[[2*TP*QUERIES,STRIPE],pl.BF16],
    signals: pld.DistributedTensor[[TP,32],pl.INT32],
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    source_ready: pl.Scalar[pl.TASK_ID],
) -> pl.Scalar[pl.TASK_ID]:
    """Exchange only the already combined output, with no per-expert outputs."""
    lane=pl.cast((epoch % 2)*TP*QUERIES,pl.INDEX)
    with pl.spmd(TP,name_hint="draft_tp8_publish_combined_stripe_fused", allow_early_resolve=True,deps=[source_ready]) as done:
        peer=pl.tile.get_block_idx()
        pld.tensor.put(dst=slots,peer=peer,src=stripe,dst_offsets=[lane+rank*QUERIES,0],
                       src_offsets=[0,0],shape=[QUERIES,STRIPE],chunk_rows=QUERIES,chunk_cols=STRIPE)
        pld.system.notify(target=signals,peer=peer,offsets=[rank,0],value=epoch,op=pld.NotifyOp.Set)
        owner = peer
        pld.system.wait(signal=signals,offsets=[owner,0],expected=epoch,cmp=pld.WaitCmp.Ge)
        payload=pl.load(slots,[lane+owner*QUERIES,0],[QUERIES,STRIPE])
        pl.store(payload,[0,owner*STRIPE],result)
    return done


@pl.jit.inline(auto_scope=False)
def project_expert_gate_up(
    activations: pl.Tensor[[ROWS,D],pl.INT8],
    slots: pl.Tensor[[ROWS,8],pl.INT32],
    w1: pl.Tensor[[EXPERTS,GATE_INTER,D],pl.INT8,pl.NZ],
    w3: pl.Tensor[[EXPERTS,GATE_INTER,D],pl.INT8,pl.NZ],
    gate: pl.Out[pl.Tensor[[ROWS,GATE_INTER],pl.INT32]],
    up: pl.Out[pl.Tensor[[ROWS,GATE_INTER],pl.INT32]],
    producer: pl.Scalar[pl.TASK_ID],
) -> pl.Scalar[pl.TASK_ID]:
    """Retain every admitted route, including repeated expert IDs."""
    with pl.spmd(CUBE_BLOCKS,name_hint="draft_tp8_gate_up_channel_shards", allow_early_resolve=True,deps=[producer]) as ready:
        block=pl.tile.get_block_idx()
        pl.set_cache_policy(w1,pl.CachePolicy.BYPASS)
        pl.set_cache_policy(w3,pl.CachePolicy.BYPASS)
        for work in pl.range(block,ROWS*(GATE_INTER//INTER_TILE),CUBE_BLOCKS):
            row=work//(GATE_INTER//INTER_TILE)
            col=work%(GATE_INTER//INTER_TILE)*INTER_TILE
            expert=pl.read(slots,[row,0])
            if expert>=0:
                gate_dot=pl.create_tensor([M_TILE,INTER_TILE],dtype=pl.INT32)
                up_dot=pl.create_tensor([M_TILE,INTER_TILE],dtype=pl.INT32)
                for k in pl.pipeline(0,D,K_TILE,stage=2):
                    x=pl.slice(activations,[M_TILE,K_TILE],[row,k],valid_shape=[1,K_TILE])
                    a=w1[expert,col:col+INTER_TILE,k:k+K_TILE]
                    b=w3[expert,col:col+INTER_TILE,k:k+K_TILE]
                    gate_dot=pl.matmul_acc(gate_dot,x,a,b_trans=True,init_cond=k==0)
                    up_dot=pl.matmul_acc(up_dot,x,b,b_trans=True,init_cond=k==0)
                gate[row:row+1,col:col+INTER_TILE]=pl.set_validshape(gate_dot,1,INTER_TILE)
                up[row:row+1,col:col+INTER_TILE]=pl.set_validshape(up_dot,1,INTER_TILE)
            else:
                zeros=pl.full([1,INTER_TILE],dtype=pl.INT32,value=0)
                gate[row:row+1,col:col+INTER_TILE]=zeros
                up[row:row+1,col:col+INTER_TILE]=zeros
    return ready


@pl.jit.inline(auto_scope=False)
def activate_expert_gate_up(
    gate: pl.Tensor[[ROWS,GATE_INTER],pl.INT32],
    up: pl.Tensor[[ROWS,GATE_INTER],pl.INT32],
    x_scale: pl.Tensor[[ROWS,8],pl.FP32],
    slots: pl.Tensor[[ROWS,8],pl.INT32],
    s1: pl.Tensor[[EXPERTS,GATE_INTER],pl.FP32],
    s3: pl.Tensor[[EXPERTS,GATE_INTER],pl.FP32],
    result: pl.Out[pl.Tensor[[ROWS,GATE_INTER],pl.FP32]],
    maxima: pl.Out[pl.Tensor[[ROWS,8],pl.FP32]],
    computed: pl.Scalar[pl.TASK_ID],
    swiglu_limit: pl.constexpr,
) -> pl.Scalar[pl.TASK_ID]:
    """Apply the unchanged Drafter scaling, clipping and SwiGLU order."""
    # Two adjacent maxima rows share a cache line and a single writer.
    with pl.spmd(ROWS // 2,name_hint="draft_tp8_swiglu_and_amax", allow_early_resolve=True,deps=[computed]) as ready:
        row0 = pl.tile.get_block_idx() * 2
        payload = pl.tile.full([2,8],dtype=pl.FP32,value=0.0)
        max_input = pl.create_tile([8,GATE_INTER],dtype=pl.FP32)
        scratch = pl.create_tile([8,GATE_INTER],dtype=pl.FP32)
        for local_row in pl.range(2):
            row = row0 + local_row
            expert=pl.read(slots,[row,0])
            if expert>=0:
                scale=pl.read(x_scale,[row,0])
                g=pl.cast(pl.load(gate,[row,0],[1,GATE_INTER]),target_type=pl.FP32,mode="none")
                u=pl.cast(pl.load(up,[row,0],[1,GATE_INTER]),target_type=pl.FP32,mode="none")
                g=pl.mul(pl.mul(g,scale),pl.load(s1,[expert,0],[1,GATE_INTER]))
                u=pl.mul(pl.mul(u,scale),pl.load(s3,[expert,0],[1,GATE_INTER]))
                if swiglu_limit>0.0:
                    g=pl.minimum(g,swiglu_limit)
                    u=pl.maximum(pl.minimum(u,swiglu_limit),-swiglu_limit)
                sigmoid=pl.recip(pl.add(pl.exp(pl.neg(g)),1.0))
                activation = pl.mul(pl.mul(g,sigmoid),u)
                pl.store(activation,[row,0],result)
                max_input[0:1,:] = pl.abs(activation)
                maximum = pl.row_max(pl.set_validshape(max_input,1,GATE_INTER),scratch)
                pl.tile.write(payload,[local_row,0],pl.tile.read(maximum,[0,0]))
            else:
                pl.store(pl.tile.full([1,GATE_INTER],dtype=pl.FP32,value=0.0),[row,0],result)
        pl.store(payload,[row0,0],maxima)
    return ready


@pl.jit.inline(auto_scope=False)
def globally_scaled_rows(
    middle: pl.Tensor[[ROW_PAD, LOCAL_INTERMEDIATE], pl.FP32],
    local: pl.Tensor[[ROW_PAD, SCALE_COLS], pl.FP32],
    quant_input: pl.Out[pl.Tensor[[ROW_PAD, LOCAL_INTERMEDIATE], pl.INT8]],
    scale_columns: pl.Out[pl.Tensor[[ROW_PAD, SCALE_COLS], pl.FP32]],
    maxima: pld.DistributedTensor[[2*SCALE_LANE_ROWS, SCALE_COLS], pl.FP32],
    arrived: pld.DistributedTensor[[TP, 32], pl.INT32],
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    producer: pl.Scalar[pl.TASK_ID],
) -> pl.Scalar[pl.TASK_ID]:
    """Use one shared activation amax per original expert/token route row."""
    lane=pl.cast(((epoch-1)%2)*SCALE_LANE_ROWS,pl.INDEX)
    counter_lane=(epoch-1)%2
    expected=pl.cast(8*((epoch+1)//2),pl.INT32)
    with pl.spmd(TP,name_hint="draft_tp8_publish_expert_amax_fused", allow_early_resolve=True,deps=[producer]) as done:
        peer=pl.tile.get_block_idx()
        pld.tensor.put(dst=maxima,peer=peer,src=local,dst_offsets=[lane+rank*ROW_PAD,0],
                       src_offsets=[0,0],shape=[ROW_PAD,SCALE_COLS])
        pld.system.notify(target=arrived,peer=peer,offsets=[counter_lane,0],value=1,op=pld.NotifyOp.AtomicAdd)
        pld.system.wait(signal=arrived,offsets=[counter_lane,0],expected=expected,cmp=pld.WaitCmp.Ge)
        if peer < ROW_PAD // ROW_TILE:
            row0=peer*ROW_TILE
            full=pl.load(maxima,[lane+row0,0],[ROW_TILE,SCALE_COLS])
            for owner in pl.range(1,TP):
                other=pl.load(maxima,[lane+owner*ROW_PAD+row0,0],[ROW_TILE,SCALE_COLS])
                full=pl.maximum(full,other)
            row_amax=pl.tile.full([1,ROW_TILE],dtype=pl.FP32,value=0.0)
            for row in pl.range(ROW_TILE):
                pl.tile.write(row_amax,[0,row],pl.tile.read(full,[row,0]))
            floor=pl.tile.full([1,ROW_TILE],dtype=pl.FP32,value=INT8_AMAX_EPS)
            absolute_max=pl.maximum(row_amax,floor)
            scale_max=pl.tile.full([1,ROW_TILE],dtype=pl.FP32,value=INT8_SCALE_MAX)
            quant_scale=pl.div(scale_max,absolute_max)
            dequant=pl.reshape(pl.recip(quant_scale),[ROW_TILE,1])
            zeros=pl.tile.full([ROW_TILE,SCALE_COLS],dtype=pl.FP32,value=0.0)
            pl.store(pl.row_expand(zeros,dequant),[row0,0],scale_columns)
            scaled=pl.row_expand_mul(pl.load(middle,[row0,0],[ROW_TILE,LOCAL_INTERMEDIATE]),
                                     pl.reshape(quant_scale,[ROW_TILE,1]))
            q32=pl.cast(scaled,target_type=pl.INT32,mode="rint")
            q16=pl.cast(q32,target_type=pl.FP16,mode="round")
            q8=pl.cast(q16,target_type=pl.INT8,mode="trunc")
            pl.store(q8,[row0,0],quant_input)
    return done


@pl.jit.inline(auto_scope=False)
def gather_quantized_middle(
    quant: pl.Tensor[[ROWS,QCOL],pl.INT8],
    gathered: pl.Out[pl.Tensor[[ROWS,INTER],pl.INT8]],
    window: pld.DistributedTensor[[2*MIDDLE_LANE_ROWS,QCOL],pl.INT8],
    signals: pld.DistributedTensor[[TP,32],pl.INT32],
    rank: pl.Scalar[pl.INT32],
    epoch: pl.Scalar[pl.INT32],
    producer: pl.Scalar[pl.TASK_ID],
) -> pl.Scalar[pl.TASK_ID]:
    """All experts retain the one global scale used by the original activation."""
    lane=pl.cast((epoch % 2)*MIDDLE_LANE_ROWS,pl.INDEX)
    with pl.spmd(TP,name_hint="draft_tp8_publish_int8_middle_fused", allow_early_resolve=True,deps=[producer]) as done:
        peer=pl.tile.get_block_idx()
        pld.tensor.put(dst=window,peer=peer,src=quant,dst_offsets=[lane+rank*ROWS,0],
                       src_offsets=[0,0],shape=[ROWS,QCOL],chunk_rows=ROWS,chunk_cols=QCOL)
        pld.system.notify(target=signals,peer=peer,offsets=[rank,0],value=epoch,op=pld.NotifyOp.Set)
        owner = peer
        pld.system.wait(signal=signals,offsets=[owner,0],expected=epoch,cmp=pld.WaitCmp.Ge)
        data=pl.load(window,[lane+owner*ROWS,0],[ROWS,QCOL])
        pl.store(data,[0,owner*QCOL],gathered)
    return done


@pl.jit.inline(auto_scope=False)
def project_w2_output_columns(
    gathered: pl.Tensor[[ROWS,INTER],pl.INT8],
    route_slot: pl.Tensor[[ROWS,8],pl.INT32],
    weights: pl.Tensor[[DYNAMIC_EXPERTS,MIDDLE_STRIPE,INTER],pl.INT8,pl.NZ],
    outputs: pl.Out[pl.Tensor[[ROWS,MIDDLE_STRIPE],pl.INT32]],
    producer: pl.Scalar[pl.TASK_ID],
) -> pl.Scalar[pl.TASK_ID]:
    """One output-column shard, full K. A negative route slot is padding."""
    with pl.spmd(CUBE_BLOCKS,name_hint="draft_tp8_w2_owned_columns", allow_early_resolve=True,deps=[producer]) as done:
        pl.set_cache_policy(weights,pl.CachePolicy.BYPASS)
        block=pl.tile.get_block_idx()
        for item in pl.range(block,ROWS*(MIDDLE_STRIPE//TILE),CUBE_BLOCKS):
            row=item//(MIDDLE_STRIPE//TILE)
            col=item%(MIDDLE_STRIPE//TILE)*TILE
            expert=pl.read(route_slot,[row,0])
            if expert>=0:
                result=pl.create_tensor([16,TILE],dtype=pl.INT32)
                for k0 in pl.pipeline(0,INTER,QCOL,stage=2):
                    part=pl.slice(gathered,[16,QCOL],[row,k0],valid_shape=[1,QCOL])
                    w=weights[expert,col:col+TILE,k0:k0+QCOL]
                    result=pl.matmul_acc(result,part,w,b_trans=True,init_cond=k0==0)
                outputs[row:row+1,col:col+TILE]=pl.set_validshape(result,1,TILE)
            else:
                outputs[row:row+1,col:col+TILE]=pl.full([1,TILE],dtype=pl.INT32,value=0)
    return done


@pl.jit.inline(auto_scope=False)
def round_expert_stripe(
    w2: pl.Tensor[[ROWS, COLS], pl.INT32],
    activation_scale: pl.Tensor[[ROWS, SCALE_COLS], pl.FP32],
    channel_scale: pl.Tensor[[ROWS, COLS], pl.FP32],
    route_weight: pl.Tensor[[ROWS, SCALE_COLS], pl.FP32],
    live: pl.Scalar[pl.INT32],
    output: pl.Out[pl.Tensor[[B1_QUERY, COLS], pl.BF16]],
    producer: pl.Scalar[pl.TASK_ID],
) -> pl.Scalar[pl.TASK_ID]:
    """Round each expert before combining shared then the six original routes.

    Slots 0..29 are query-major, with stable route order. Slots 30..34
    contain shared results. Rows 35..39 are allocation padding.
    """
    with pl.spmd(B1_QUERY * (COLS // BAND), name_hint="draft_tp8_w2_round_combine", allow_early_resolve=True,
                 deps=[producer]) as done:
        block = pl.tile.get_block_idx()
        token = block // (COLS // BAND)
        col = block % (COLS // BAND) * BAND
        if token < live:
            shared = B1_QUERY * ROUTED + token
            shared_scale = pl.read(activation_scale,[shared,0])
            shared_i32 = pl.load(w2,[shared,col],[1,BAND])
            shared_w2_scale = pl.load(channel_scale,[shared,col],[1,BAND])
            shared_acc = pl.cast(shared_i32, target_type=pl.FP32, mode="none")
            shared_out = pl.mul(pl.mul(shared_acc,shared_scale),shared_w2_scale)
            combined = pl.cast(pl.cast(shared_out,target_type=pl.BF16,mode="rint"),
                               target_type=pl.FP32,mode="none")
            for j in pl.range(ROUTED):
                route = token * ROUTED + j
                route_scale = pl.read(activation_scale,[route,0]) * pl.read(route_weight,[route,0])
                route_i32 = pl.load(w2,[route,col],[1,BAND])
                route_w2_scale = pl.load(channel_scale,[route,col],[1,BAND])
                route_acc = pl.cast(route_i32,target_type=pl.FP32,mode="none")
                route_out = pl.mul(pl.mul(route_acc,route_scale),route_w2_scale)
                combined = pl.add(combined,pl.cast(pl.cast(route_out,target_type=pl.BF16,mode="rint"),
                                                   target_type=pl.FP32,mode="none"))
            pl.store(pl.cast(combined,target_type=pl.BF16,mode="rint"),[token,col],output)
        else:
            pl.store(pl.tile.full([1,BAND],dtype=pl.BF16,value=0.0),[token,col],output)
    return done
