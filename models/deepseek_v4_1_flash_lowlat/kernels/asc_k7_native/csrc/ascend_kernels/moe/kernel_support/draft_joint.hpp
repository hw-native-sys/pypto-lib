// Copyright (c) PyPTO Contributors.
#pragma once
#include <dsv41_k7/moe_draft_local_contract.hpp>

#if defined(__DAV_CUBE__)
namespace track3::moe::draft_direct::joint {
constexpr int Groups = Hidden / 32;
constexpr int WeightBase = 192 * 1024;
constexpr int Depth = 5, PacketBytes = 64 * 1024;
constexpr int StripScales = 2*Groups*96;
constexpr int StripBytes = StripScales + Hidden*96;
static_assert(StripBytes == 522240 && WeightBase + Depth*PacketBytes == 512*1024);
static_assert(MaxRows*(Hidden/2+Groups) <= WeightBase - 2*192*Groups);

using X = Tile<TileType::Mat,F4,MaxRows,Hidden,BLayout::ColMajor,DYNAMIC,Hidden,SLayout::RowMajor,512>;
using SX = Tile<TileType::Mat,E8,MaxRows,Groups,BLayout::RowMajor,DYNAMIC,Groups,SLayout::RowMajor,32>;

// X has a constant physical M pitch of 48. Only the selected rows are
// loaded, at offset zero in each K64 plane. The scale view uses M16 blocks.
__aicore__ inline void dictionary(__gm__ int64_t* args, int first, int m)
{
    using GM = GlobalTensor<F4,Shape<1,1,1,DYNAMIC,Hidden>,
        pto::Stride<MaxRows*Hidden,MaxRows*Hidden,MaxRows*Hidden,Hidden,1>,Layout::ND>;
    using ScaleGM = GlobalTensor<E8,Shape<1,1,DYNAMIC,Hidden/64,2>,
        pto::Stride<MaxRows*Groups,MaxRows*Groups,Groups,2,1>,Layout::MX_A_ND>;
    X x(m); TASSIGN(x,0);
    SX sx(m); TASSIGN(sx,MaxRows * Hidden / 2);
    GM values(ptr_of<F4>(args,grouped_w13::X4) + first * (Hidden / 2),GM::Shape(m));
    ScaleGM scales(ptr_of<E8>(args,grouped_w13::XScale) + first * Groups,ScaleGM::Shape(m));
    TLOAD(x,values);
    TLOAD(sx,scales);
    set_flag(PIPE_MTE2,PIPE_MTE1,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k6));
}

template<int Width, int Step>
struct Panel {
    static constexpr int Span = 2 * Step;
    static constexpr int Packets = (Hidden + Span - 1) / Span;
    static constexpr int Steps = (Hidden + Step - 1) / Step;
    static_assert(Step % 64 == 0 && Span * Width <= PacketBytes);
    static_assert(Step * MaxRows / 2 <= 32768 && 2 * Width * Step / 32 <= 2048);
    static_assert(MaxRows * Width * sizeof(float) <= grouped_w13::UpRaw);
    using Acc = TileAccCompact<float,MaxRows,2*Width,DYNAMIC>;
    static constexpr int ScaleBase = WeightBase-2*Width*Groups;
    static_assert(ScaleBase % 512 == 0);
    __gm__ uint8_t* strip;
    __gm__ uint8_t* weight;

    __aicore__ inline Panel(__gm__ int64_t* args, int expert, int column)
        : strip(ptr_of<uint8_t>(args,grouped_w13::Weight) + (expert*3+column/96)*StripBytes),
          weight(strip + StripScales + column%96*32) {}

    // Gate and Up are successive K64 rows. The N96 owners consume a
    // contiguous byte range. Wider owners concatenate two adjacent
    // physical strips at the original column offset in every row.
    __aicore__ inline void fetch(int p) const
    {
        const int slot = p % Depth, k = p * Span;
        const int len = Hidden - k < Span ? Hidden - k : Span;
        constexpr auto hint = static_cast<uint8_t>(TLoadL2Hint::NotAllocDrop);
        auto* dst = reinterpret_cast<__cbuf__ uint8_t*>(
            static_cast<uintptr_t>(WeightBase + slot * PacketBytes));
        auto* src = weight + k * 96;
        if constexpr (Width == 96) {
            pto_copy_gm_to_cbuf_align_v2<uint8_t>(dst,src,0,1,len*96,0,0,false,hint,0,0);
        } else if constexpr (Width < 96) {
            pto_copy_gm_to_cbuf_align_v2<uint8_t>(dst,src,0,len/32,Width*32,0,0,false,hint,96*32,Width*32);
        } else {
            constexpr int first = Width == 160 ? 64 : 96;
            constexpr int second = Width - first;
            auto* next = src + StripBytes - (96-first)*32;
            pto_copy_gm_to_cbuf_align_v2<uint8_t>(dst,src,0,len/32,first*32,0,0,false,hint,96*32,Width*32);
            pto_copy_gm_to_cbuf_align_v2<uint8_t>(dst + first*32,next,0,len/32,second*32,0,0,false,hint,96*32,Width*32);
        }
        set_flag(PIPE_MTE2,PIPE_MTE1,static_cast<event_t>(slot));
    }

    __aicore__ inline void prime(__gm__ int64_t* args, int expert, int column) const
    {
        constexpr auto hint = static_cast<uint8_t>(TLoadL2Hint::NotAllocDrop);
        auto* dst = reinterpret_cast<__cbuf__ uint8_t*>(static_cast<uintptr_t>(ScaleBase));
        if constexpr (Width == 96) {
            static_assert(Span*Width == 61440 && StripScales + Span*Width == 92160);
            pto_copy_gm_to_cbuf_align_v2<uint8_t>(dst,strip,0,1,StripScales + Span*Width,
                                                  0,0,false,hint,0,0);
            set_flag(PIPE_MTE2,PIPE_MTE1,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k0));
        } else {
            constexpr int first = Width == 160 ? 64 : Width > 96 ? 96 : Width;
            pto_copy_gm_to_cbuf_align_v2<uint8_t>(dst,strip+(column%96)*Groups,0,2,first*Groups,
                                                  0,0,false,hint,96*Groups,Width*Groups);
            if constexpr (Width > 96) {
                pto_copy_gm_to_cbuf_align_v2<uint8_t>(dst+first*Groups,strip+StripBytes,0,2,
                    (Width-first)*Groups,0,0,false,hint,96*Groups,Width*Groups);
            }
            fetch(0);
        }
    }

    template<int K>
    __aicore__ inline void consume(int i, Acc& acc) const
    {
        using B = Tile<TileType::Mat,F4,Span,2*Width,BLayout::RowMajor,Span,2*Width,SLayout::ColMajor,512>;
        using SB = Tile<TileType::Mat,E8,Groups,2*Width,BLayout::ColMajor,Groups,2*Width,SLayout::ColMajor,32>;
        const int p = i / 2, bank = i & 1, slot = p % Depth, k = i * Step;
        const auto credit = static_cast<event_t>(slot);
        const auto reuse = static_cast<event_t>(2 + bank);
        const int m = acc.GetValidRow();
        X x(m); TASSIGN(x,0);
        SX sx(m); TASSIGN(sx,MaxRows * Hidden / 2);
        B w; TASSIGN(w,WeightBase + slot * PacketBytes);
        SB sw; TASSIGN(sw,ScaleBase);
        TileLeftCompact<F4,MaxRows,K,DYNAMIC> a(m); TASSIGN(a,bank*32768);
        TileLeftScaleCompact<E8,MaxRows,K/32,DYNAMIC> sa(m); TASSIGN(sa,GetScaleAddr(a.data()));
        TileRight<F4,K,2*Width> b; TASSIGN(b,bank*32768);
        TileRightScale<E8,K/32,2*Width> sb; TASSIGN(sb,GetScaleAddr(b.data()));
        if (i >= 2) wait_flag(PIPE_M,PIPE_MTE1,reuse);
        TEXTRACT(a,x,0,k);
        TEXTRACT(sa,sx,0,k/32);
        if (!bank) wait_flag(PIPE_MTE2,PIPE_MTE1,credit);
        TEXTRACT(b,w,bank * Step,0);
        TEXTRACT(sb,sw,k/32,0);
        set_flag(PIPE_MTE1,PIPE_M,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k0));
        if (bank && p + Depth < Packets) {
            set_flag(PIPE_MTE1,PIPE_MTE2,credit);
            wait_flag(PIPE_MTE1,PIPE_MTE2,credit);
            fetch(p + Depth);
        }
        wait_flag(PIPE_MTE1,PIPE_M,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k0));
        if (i) TMATMUL_MX(acc,acc,a,sa,b,sb);
        else TMATMUL_MX(acc,a,sa,b,sb);
        if (i + 2 < Steps) set_flag(PIPE_M,PIPE_MTE1,reuse);
    }

    __aicore__ __attribute__((noinline)) void run(__gm__ int64_t* args, int expert, int column,
                                                   bool reused, unsigned mask) const
    {
        const auto window = dsv41_k7::moe::p5::front_window(mask);
        const int m = window & 255;
        if (reused) prime(args,expert,column);
        dictionary(args,window >> 8,m);
#pragma unroll
        for (int p = 1; p < Depth && p < Packets; ++p) fetch(p);
        Acc acc(m); TASSIGN(acc,0);
        wait_flag(PIPE_MTE2,PIPE_MTE1,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k6));
#pragma clang loop unroll_count(2)
        for (int i = 0; i < Hidden / Step; ++i) consume<Step>(i,acc);
        if constexpr (Hidden % Step) consume<Hidden % Step>(Hidden / Step,acc);
        set_flag(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k7));
        wait_flag(PIPE_MTE1,PIPE_MTE2,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k7));
        set_flag(PIPE_M,PIPE_FIX,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k2));
        wait_flag(PIPE_M,PIPE_FIX,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k2));
        if (reused) wait_intra_block(PIPE_FIX,grouped_w13::Free);
        using Raw = Tile<TileType::Vec,float,MaxRows,Width,BLayout::RowMajor,DYNAMIC,Width,SLayout::NoneBox,512>;
        Raw dst(m);
        TASSIGN(dst,grouped_w13::GateRaw);
        TEXTRACT<Raw,Acc,AccToVecMode::SingleModeVec0>(dst,acc,0,0);
        TASSIGN(dst,grouped_w13::UpRaw);
        TEXTRACT<Raw,Acc,AccToVecMode::SingleModeVec0>(dst,acc,0,Width);
        set_intra_block(PIPE_FIX,grouped_w13::Ready);
        set_flag(PIPE_FIX,PIPE_M,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k2));
        wait_flag(PIPE_FIX,PIPE_M,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k2));
    }
};
} // namespace track3::moe::draft_direct::joint
#endif
