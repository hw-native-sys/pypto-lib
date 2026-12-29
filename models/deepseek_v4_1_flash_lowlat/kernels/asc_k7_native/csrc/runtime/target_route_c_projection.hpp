// Copyright (c) PyPTO Contributors.
#pragma once
#include <dsv41_k7/hc_scale.hpp>

#include "target_route_c.hpp"
#include "kernels/mxfp8_projection_m16.hpp"
#include <dsv41_k7/global_contract.hpp>

#ifdef __DAV_CUBE__
namespace dsv41_k7::runtime::route_c {

using namespace dsv41;

// Gate and Shared have disjoint owners. The caller publishes FFTS #8
// and #9 on FIX itself. Return the inputs to the next local readers
// independently of that quorum, in particular on the eight C0..7
// clusters whose FIX also forwards Gate to the selectors.
template <typename T, int Live>
__aicore__ inline void publish_projection(TileAcc<float, M, GateColumns, Live>& acc,
                                          __gm__ T* output, int pitch)
{
    using Out = dsv41::GM<T, Live, GateColumns>;
    Out dst(output, typename Out::Shape(Live, GateColumns), typename Out::Stride(Live, pitch));
    // The next MTE2 (Shared Down) aliases the right operand. The
    // next MTE1 (FFN) aliases both L0 operands.
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID6);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID6);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    TSTORE<TStoreL2Hint::NormalFirstVictim>(dst, acc);
    // FFN reuses L0C[0]. Only its first MMAD needs this credit.
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID6);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID6);
}

// Gate owns both L0B banks between the OB drain and its first two MADs.
// First K1024 is the only L1 region that FFN-HC will overwrite.
constexpr int GateK = RouteCLocalContract::gate_k;
constexpr int GateInputPitch = M * WeightK * sizeof(bfloat16_t);
using GateWeight = Tile<TileType::Mat, bfloat16_t, WeightK, GateColumns,
    BLayout::RowMajor, WeightK, GateColumns, SLayout::ColMajor, 512>;
using GateRight = Tile<TileType::Right, bfloat16_t, GateK, GateColumns,
    BLayout::RowMajor, GateK, GateColumns, SLayout::ColMajor, 512,
    PadValue::Null, CompactMode::Normal>;
static_assert(GateK * GateColumns * sizeof(bfloat16_t) == L0SlotBytes);
static_assert(WeightPanels * GateInputPitch <= FfnWeight);

__aicore__ inline void preload_gate(__gm__ bfloat16_t* weights, int first_column)
{
    // The upload already placed pairs of N16/K16 tiles in L1 order.
    Tile<TileType::Mat,uint8_t,1,GateWeightStep*WeightPanels,
         BLayout::RowMajor,1,GateWeightStep*WeightPanels,SLayout::NoneBox,512> packed;
    TASSIGN(packed,gate_l1(0));
    dsv41::GM<uint8_t,1,GateWeightStep*WeightPanels> src(
        reinterpret_cast<__gm__ uint8_t*>(weights+first_column*kHiddenSize),
        {1,GateWeightStep*WeightPanels},{1,GateWeightStep*WeightPanels});
    TLOAD<TLoadL2Hint::NotAllocKeep>(packed,src);
    PtoSetWaitFlag<PIPE_MTE2, PIPE_MTE1>();
    GateWeight w;
    TASSIGN(w, gate_l1(0));
#pragma unroll
    for (int bank = 0; bank < RouteCLocalContract::projection_slots; ++bank) {
        GateRight rhs;
        TASSIGN(rhs, bank * L0SlotBytes);
        TEXTRACT(rhs, w, bank * GateK, 0);
    }
    // Only MTE2 needs this credit. MTE1 -> M is carried by the later
    // left operand events, so there is no live flag on the failure path.
    PtoSetWaitFlag<PIPE_MTE1, PIPE_MTE2>();
}

template<class T> __aicore__ inline __gm__ T* gate_view(const __gm__ int64_t* args,int slot) {
    const auto* t = reinterpret_cast<const __gm__ Tensor*>(args[slot]);
    return reinterpret_cast<__gm__ T*>(t->buffer.addr) + t->start_offset;
}

template<int First, int Width, event_t Event>
__aicore__ inline void issue_gate_input(__gm__ bfloat16_t* x) {
    static_assert((First+Width)*M*sizeof(bfloat16_t)<=FfnWeight);
    using Input = Tile<TileType::Mat,bfloat16_t,M,Width,BLayout::ColMajor,
                       Top6Rows,Width,SLayout::RowMajor,512>;
    Input part;
    TASSIGN(part, First*M*sizeof(bfloat16_t));
    dsv41::GM<bfloat16_t,Top6Rows,Width> rows(x+First,{Top6Rows,Width},{Top6Rows,kHiddenSize});
    TLOAD(part,rows);
    set_flag(PIPE_MTE2,PIPE_MTE1,Event);
}

struct NoRows { __aicore__ inline void operator()() const {} };

template<typename Rows=NoRows>
__aicore__ inline void gate(__gm__ bfloat16_t* x, __gm__ float* output, int first_column,
                            Rows prime={})
{
    using Input = Tile<TileType::Mat, bfloat16_t, M, kHiddenSize,
        BLayout::ColMajor, Top6Rows, kHiddenSize, SLayout::RowMajor, 512>;
    using Left = Tile<TileType::Left, bfloat16_t, M, GateK, BLayout::ColMajor,
        Top6Rows, GateK, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>;
    set_atomic_none();
    set_ctrl(sbitset0(get_ctrl(), pto::MAD_MODE_BIT));
    Input input;
    TASSIGN(input, 0);
    // One M16/K1024 A extract supplies two consecutive K512 products.
    // A rolls by pair. B rolls per product. The high B credit returned
    // in the intervening pair also proves both halves of A are reusable.
    using Pair=Tile<TileType::Left,bfloat16_t,M,WeightK,BLayout::ColMajor,
                    Top6Rows,WeightK,SLayout::RowMajor,512,PadValue::Null,CompactMode::Normal>;
    static_assert(WeightK==2*GateK && M*WeightK*sizeof(bfloat16_t)==L0SlotBytes);
    issue_gate_input<0,1024,EVENT_ID2>(x);
    issue_gate_input<1024,2048,EVENT_ID3>(x);
    issue_gate_input<3072,2048,EVENT_ID4>(x);
    TileAcc<float,M,GateColumns,Top6Rows> acc;
    TASSIGN(acc,0);
#pragma unroll
    for (int pair=0;pair<WeightPanels;++pair) {
        constexpr int half=L0SlotBytes/2;
        const int offset=(pair&1)*L0SlotBytes;
        Pair panel;
        TASSIGN(panel,offset);
        if (pair==0) wait_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID2);
        if (pair==1) wait_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID3);
        if (pair==3) wait_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID4);
        TEXTRACT(panel,input,0,pair*WeightK);
        static_assert(2*M*WeightK*sizeof(bfloat16_t)>=40960);
        if (pair==1) prime();
        GateWeight weight; TASSIGN(weight,gate_l1(pair));
        Left lo,hi;
        GateRight b0,b1;
        TASSIGN(lo,offset);
        TASSIGN(hi,offset+half);
        TASSIGN(b0,0);
        TASSIGN(b1,L0SlotBytes);
        if (pair) {
            wait_flag(PIPE_M,PIPE_MTE1,EVENT_ID0);
            TEXTRACT(b0,weight,0,0);
        }
        set_flag(PIPE_MTE1,PIPE_M,EVENT_ID0);
        wait_flag(PIPE_MTE1,PIPE_M,EVENT_ID0);
        if (!pair) TMATMUL(acc,lo,b0);
        else TMATMUL_ACC(acc,acc,lo,b0);
        if (pair+1<WeightPanels) set_flag(PIPE_M,PIPE_MTE1,EVENT_ID0);
        if (pair) {
            wait_flag(PIPE_M,PIPE_MTE1,EVENT_ID1);
            TEXTRACT(b1,weight,GateK,0);
        }
        set_flag(PIPE_MTE1,PIPE_M,EVENT_ID1);
        wait_flag(PIPE_MTE1,PIPE_M,EVENT_ID1);
        TMATMUL_ACC(acc,acc,hi,b1);
        if (pair+1<WeightPanels) set_flag(PIPE_M,PIPE_MTE1,EVENT_ID1);
    }
    publish_projection<float, Top6Rows>(acc, output + first_column, kTargetExperts);
}

// Each N32 owner's packed payload is contiguous across K. The
// original pair of N16 scale stripes remains in its own tensor.
constexpr int SharedScale = SharedL1 + GateColumns * kHiddenSize;
constexpr int InputScaleBase = M * kHiddenSize;
static_assert(InputScaleBase + M * kHiddenSize / Group <= SharedL1);
static_assert(SharedScale + GateColumns * kHiddenSize / Group <= 512 * 1024);
using SharedWeight = ProjectionB<kHiddenSize, GateColumns, true>;
using SharedCodes = ProjectBS<GateColumns, kHiddenSize>;

constexpr int SharedK = RouteCLocalContract::shared_k;
constexpr int Slots = RouteCLocalContract::projection_slots;
constexpr int RhsBytes = SharedK * GateColumns;
constexpr int LhsBytes = SharedK * M;
static_assert(Slots*RhsBytes==65536 && Slots*LhsBytes<=65536);
using SharedRight = TileRight<F, SharedK, GateColumns>;
using SharedRightCodes = TileRightScale<S, SharedK / Group, GateColumns>;

__aicore__ inline void preload_shared(__gm__ F* weight, __gm__ S* scales, int col)
{
    SharedWeight w;
    SharedCodes sw;
    TASSIGN(w, SharedL1);
    TASSIGN(sw, SharedScale);
    ProjectionRawB<kHiddenSize, GateColumns> raw;
    TASSIGN(raw,SharedL1);
    dsv41::GM<S, kHiddenSize / Group, GateColumns, Layout::MX_B_NN> codes(
        scales + col * (kHiddenSize / Group), {kHiddenSize / Group, GateColumns},
        {kHiddenSize / Group, kTp8ExpertInter});
    load_projection_b<kHiddenSize,GateColumns,true>(w,raw,weight+col*kHiddenSize,
                                                     kHiddenSize,kTp8ExpertInter,0);
    TLOAD(sw, codes);
    PtoSetWaitFlag<PIPE_MTE2, PIPE_MTE1>();
#pragma unroll
    for (int i = 0; i < Slots; ++i) {
        SharedRight b;
        SharedRightCodes sb;
        TASSIGN(b, i * RhsBytes);
        TASSIGN(sb, GetScaleAddr(b.data()));
        TEXTRACT(b, w, i * SharedK, 0);
        TEXTRACT(sb, sw, i * SharedK / Group, 0);
    }
}

template<typename Rows=NoRows>
__aicore__ inline void shared(__gm__ F* x, __gm__ S* scales, __gm__ bfloat16_t* output,
                              Rows prime={})
{
    MatNZ<F, M, kHiddenSize> input;
    MatAS<kHiddenSize> sx;
    SharedWeight w;
    SharedCodes sw;
    TASSIGN(input, 0);
    TASSIGN(sx, InputScaleBase);
    TASSIGN(w, SharedL1);
    TASSIGN(sw, SharedScale);
    // The storage pitch is still M16. Only these eight rows feed
    // the five quantizers, which independently fill the padded rows.
    Tile<TileType::Mat,F,M,kHiddenSize,BLayout::ColMajor,Top6Rows,kHiddenSize,
         SLayout::RowMajor,512> live;
    TASSIGN(live,0);
    dsv41::GM<F,Top6Rows,kHiddenSize> rows(x,{Top6Rows,kHiddenSize},{Top6Rows,kHiddenSize});
    TLOAD(live,rows);
    // HC640 publishes eight 1024-byte panels. Batch the valid scale
    // pairs into the full-K activation tile below the FFN weight gap.
    hc_scale::full(scales, InputScaleBase);
    PtoSetWaitFlag<PIPE_MTE2, PIPE_MTE1>();
    Acc<GateColumns> acc;
    TASSIGN(acc, 0);
    constexpr int Steps = kHiddenSize / SharedK;
#pragma unroll
    for (int i = 0; i < Steps; ++i) {
        const int bank = i % Slots;
        const auto credit = static_cast<event_t>(bank);
        TileLeft<F, M, SharedK> a;
        TileLeftScale<S, M, SharedK / Group> sa;
        SharedRight b;
        SharedRightCodes sb;
        TASSIGN(a, bank * LhsBytes);
        TASSIGN(b, bank * RhsBytes);
        TASSIGN(sa, GetScaleAddr(a.data()));
        TASSIGN(sb, GetScaleAddr(b.data()));
        if (i >= Slots) wait_flag(PIPE_M, PIPE_MTE1, credit);
        TEXTRACT(a, input, 0, i * SharedK);
        TEXTRACT(sa, sx, 0, i * SharedK / Group);
        static_assert(3*LhsBytes>=40960);
        if (i==2) prime();
        if (i >= Slots) {
            TEXTRACT(b, w, i * SharedK, 0);
            TEXTRACT(sb, sw, i * SharedK / Group, 0);
        }
        set_flag(PIPE_MTE1, PIPE_M, credit);
        wait_flag(PIPE_MTE1, PIPE_M, credit);
        if (i == 0) TMATMUL_MX(acc, a, sa, b, sb);
        else TMATMUL_MX(acc, acc, a, sa, b, sb);
        if (i + Slots < Steps) set_flag(PIPE_M, PIPE_MTE1, credit);
    }
    publish_projection<bfloat16_t, M>(acc, output, 320);
}

}  // namespace dsv41_k7::runtime::route_c
#endif
