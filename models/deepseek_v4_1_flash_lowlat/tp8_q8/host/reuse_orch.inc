// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// Every prepare owns a new set of handles. The static plan contains
// allocation ordinals, slot numbers and byte offsets only.
const auto device_table=orch_args.scalar<uint64_t>(@DEVICE_INDEX@);
auto host_words=reinterpret_cast<uint64_t*>(orch_args.scalar<uint64_t>(@HOST_INDEX@));
auto checked=[](bool condition) { if(!condition)__builtin_trap(); };
checked(host_words!=nullptr && device_table!=0 && seq<q8frame::Steps);
auto frame_base=host_words+q8frame::Header+seq*q8frame::StepWords;
static constexpr int16_t retained[@TOTAL@]={@PICKS@};
static constexpr int16_t finish[@TOTAL@]={@FINISH@};
static constexpr int16_t fans[@TOTAL@][@FANIN@]={@FANS@};
TaskId history[@TOTAL@];
int offset=0;
auto remember=[&](TaskOutputTensors values) {
    checked(offset<@TOTAL@);
    history[offset++]=values.task_id();
    return values;
};
struct Location { unsigned slot, bytes; };
static constexpr Location location[] = {@LOCATIONS@};
static constexpr int16_t fields[@TOTAL@][24] = {@FIELDS@};
static constexpr int16_t reads[][@WIDTH@] = {@READS@};
static constexpr int16_t writes[][@OUTPUTS@] = {@WRITES@};
constexpr unsigned nroots = sizeof(location) / sizeof(location[0]);
const Tensor *roots[nroots];
unsigned next_root = 0, group = 0;
uint64_t *bases = host_words + q8frame::Words + seq * q8frame::Bases;
auto allocate=[&](const auto&... list) {
    TaskOutputTensors result;
    if(!offset && !seq) {
        uint32_t shape[]={@SCRATCH@};
        result=remember(alloc_tensors(list...,TensorCreateInfo(shape,1,DataType::UINT8)));
        scratch=result.get_ref(sizeof...(list));
    } else {
        result=remember(alloc_tensors(list...));
    }
    checked(next_root+sizeof...(list)<=nroots);
    for(unsigned i=0;i<sizeof...(list);i++)roots[next_root++]=&result.get_ref(i);
    return result;
};
auto dummy=[&](const CoreTaskArgs& p) {return remember(rt_submit_dummy_task(p));};
auto launch=[&](const MixedKernels& mk,CoreTaskArgs& args) {
    using namespace q8frame;
    const int loc=offset;
    checked(loc<@TOTAL@);
    auto retain=[&](uint64_t *row, int column, int arg) {
        const auto& t=args.tensor(arg).ref();
        checked(t.buffer.addr && t.numel() && t.nbytes()<=t.buffer.size);
        const auto bytes=t.start_offset*get_element_size(t.dtype);
        const int root=fields[loc][arg];
        if(root<0) {
            row[column]=t.buffer.addr+bytes;
            row[24+column]=0;
        } else {
            checked(unsigned(root)<next_root && roots[root]->buffer.addr==t.buffer.addr);
            const auto place=location[root];
            checked(place.slot && place.slot<=q8frame::Bases);
            row[column]=place.bytes+bytes;
            row[24+column]=place.slot;
        }
    };
    TaskId deps[128];
    unsigned n=0;
    for(int v:fans[loc]) {
        if(!v)break;
        checked(v>0 && v-1<loc && history[v-1].is_valid());
        deps[n++]=history[v-1];
    }
    // The first window entry sends the local Engram projection. Its
    // original gather provides all four views and the shared context.
    if(retained[loc]==-500) {
        checked(!n && !args.has_error() && args.tensor_count()==3 && args.scalar_count()==4);
        return remember(TaskOutputTensors());
    }
    const bool gather=retained[loc]==-501;
    // The gather is the submission point of the first full layer.
    const int kept=gather?Ops-1:retained[loc]-1;
    if(kept<-200) {
        const int layer=(-kept-1)%100;
        const bool output=kept<-300;
        checked(index_prologue(layer,2) && !n && !args.has_error() && !args.scalar_count());
        checked(args.tensor_count()==(output?2:3));
        uint64_t *row=frame_base+(layer*Ops+2)*Slots;
        const int slot=output?13:12;
        checked(row[44]==uint64_t(slot) && !row[45]);
        retain(row,slot,1);
        row[44]++;
        return remember(TaskOutputTensors());
    }
    if(kept<-100) {
        // Reuse the ordinary attention signature in slot 5 and put
        // the selected-cache and query inputs in the vacant slot 3.
        const int layer=-kept-101;
        checked(layer>1 && layer<40 && indexed_start(layer) && !n);
        checked(args.tensor_count()==24 && !args.scalar_count() && !args.has_error());
        constexpr int order[]={15,5,16,6,7,8,9,10,11,12,13,14,17,18,19,20,21,22,23};
        for(int op=3;op<=5;op+=2) {
            uint64_t* row=frame_base+(layer*Ops+op)*Slots;
            const int nt=op==3?5:19;
            for(int t=0;t<nt;++t)retain(row,t,op==3?t:order[t]);
            row[44]=nt;
            row[45]=0;
            row[46]=mk.aic_kernel_id;
            row[47]=OpMagic+layer*Ops+op;
        }
        return remember(TaskOutputTensors());
    }
    if(kept<-1) {
        const int prior=-kept-2;
        checked(prior>=36 && prior<=38 && !n && args.tensor_count()==2 && args.scalar_count()==2);
        uint64_t* row=frame_base+(prior*Ops+15)*Slots;
        const auto& output=args.tensor(1).ref();
        checked(row[44]==3 && !row[45] && output.buffer.addr && !output.start_offset);
        uint64_t limits[2]{};
        args.pack_scalars(limits);
        checked(limits[0]==8 && limits[1]==uint64_t(prior-36)*5120);
        retain(row,3,1);
        row[4]=limits[1];
        row[44]=4;
        row[45]=1;
        return remember(TaskOutputTensors());
    }
    if(kept<0) {
        // The attention selector and the pool selector each process
        // one 16-row tensor, including the eight padding rows. They
        // have the same predecessor and disjoint output tensors.
        if(finish[loc]<0) {
            checked(!args.has_error() && args.tensor_count()==6 && args.scalar_count()==4);
            uint64_t select[4]{};
            args.pack_scalars(select);
            checked((select[0]==1 || select[0]==3) && select[1]==8 && select[3]==128);
            checked(args.launch_spec.block_num()==64);
            args.launch_spec.set_block_num(-finish[loc]);
        }
        if(n) {
            checked(n+args.explicit_dep_count()<=128);
            for(unsigned d=0;d<args.explicit_dep_count();++d)deps[n++]=args.explicit_dep(d);
            args.set_dependencies(nullptr,0);
            args.set_dependencies(deps,n);
        }
        return remember(rt_submit_task(mk,args));
    }
    const int idx=kept%Ops;
    const int layer=kept/Ops;
    const int local=finish[loc]>>4;
    const int total=finish[loc]&15;
    checked(kept<Layers*Ops && local>=0 && local<6);
    uint64_t* row=frame_base+kept*Slots;
    const int nt=args.tensor_count(),ns=args.scalar_count();
    if(gather) {
        checked(!args.has_error() && nt==4 && ns==5 && total==1 && !local && n>0);
        uint64_t v[5]{};
        args.pack_scalars(v);
        checked(v[0]==frame_base[8*Slots+9] && !v[1] && !v[2] && v[3] && v[3]==v[4]);
        auto* hc=frame_base+7*Slots;
        checked(hc[44]==7 && !hc[45]);
        for(int k=0;k<4;k++) {
            const auto& item=args.tensor(k).ref();
            constexpr uint64_t sizes[]={32,102400,1638400,819200};
            checked(item.buffer.addr && item.nbytes()==sizes[k] && !item.start_offset &&
                    item.nbytes()<=item.buffer.size);
            retain(hc,7+k,k);
        }
        hc[44]=11;
        hc[45]=1;
        hc[11]=v[3];
    } else {
        checked(nt>0 && nt<=20 && nt+ns<=24 && !args.has_error());
        for(int t=0;t<nt;++t)retain(row,t,t);
        args.pack_scalars(row+nt);
        row[44]=nt;
        row[45]=ns;
        row[46]=mk.aic_kernel_id>=0?mk.aic_kernel_id:mk.aiv0_kernel_id;
        row[47]=OpMagic+kept;
        checked(idx>=8 || !indexed_start(layer) || index_prologue(layer,idx));
    }
    if(total==0) {
        checked(n==0);
        return remember(TaskOutputTensors());
    }
    const bool adjacent=idx==4 && index_prologue(layer,idx);
    const int first=layer-local-int(adjacent);
    checked((idx==18 || adjacent) && total==local+1 && total>=1 && total<=6 && n>0);
    CoreTaskArgs packet;
    checked(group<@PACKETS@);
    // A fixed signature keeps the scalar words at the same indices in
    // every entry. Unused INOUTs alias the same private scratch.
    packet.add_inout(scratch);
    for(int root:writes[group]) {
        checked(root<0 || unsigned(root)<next_root);
        packet.add_inout(root<0?scratch:*roots[root]);
    }
    packet.add_scalar(device_table+8*(Header+seq*StepWords+first*LayerWords));
    packet.add_scalar(int32_t(total));
    packet.add_scalar(int32_t(first));
    packet.launch_spec.set_block_num(32);
    packet.launch_spec.set_require_sync_start(true);
    packet.set_allow_early_resolve(true);
    packet.set_dependencies(deps,n);
    const MixedKernels entry =
        first < 2 ? MixedKernels{@WINDOW_CUBE@,@WINDOW_VECTOR@,@WINDOW_VECTOR@} :
        first == 40 ? MixedKernels{@DRAFT_CUBE@,@DRAFT_VECTOR@,@DRAFT_VECTOR@} :
                      MixedKernels{@CUBE@,@VECTOR@,@VECTOR@};
    std::vector<simpler::hbg::IndirectTensorInput> inputs{{scratch,bases[0]}};
    for(int root:reads[group]) {
        if(root<0)break;
        checked(unsigned(root)<next_root);
        unsigned slot=location[root].slot;
        checked(slot>1 && slot<=Bases);
        inputs.push_back({*roots[root],bases[slot-1]});
    }
    ++group;
    return remember(rt_submit_task(entry,packet,inputs.data(),uint32_t(inputs.size())));
};
auto launch_aiv=[&](int id,CoreTaskArgs& a) {
    MixedKernels single;
    single.aiv0_kernel_id=id;
    return launch(single,a);
};
auto launch_aic=[&](int id,CoreTaskArgs& a) {
    MixedKernels single;
    single.aic_kernel_id=id;
    return launch(single,a);
};
