// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

#include "../dsv41_k7/moe_draft_local_contract.hpp"

namespace grouped_w13 {

using LocalContract = dsv41_k7::TargetMoeContract;

using F4 = float4_e2m1x2_t;
using mk2_fused::E8;
using mk2_fused::F8;
using mk2_fused::ptr_of;

constexpr int Hidden = LocalContract::kHidden, Tokens = LocalContract::kTokens,
              Components = LocalContract::kTopK, Rows = Tokens*Components;
#if defined(DSV41_MOE_TARGET_LEAF)
constexpr int FixBankBytes = Rows*128*sizeof(float);
constexpr int GateRaw = 0, UpRaw = 2*FixBankBytes;
constexpr int Reduced=196*1024, ReducedStride=4096, Epilogue=Reduced+2*ReducedStride;
#else
constexpr int GateRaw = 0, UpRaw = 36864;
constexpr int Reduced = 73728, ReducedStride = 12288, Epilogue = 98304;
#endif
constexpr int PanelScaleBytes = 96, ScaleStride = 32;
// Calendar uses 5–10 and PTO SYNCALL uses 11–14. Both W13 handoffs
// retire before the next MIX barrier, so W2 can reuse these local IDs.
constexpr int Ready = LocalContract::Intra::kGroupedReady;
constexpr int Free = LocalContract::Intra::kGroupedFree;

#if defined(DSV41_MOE_TARGET_LEAF)
template<int Flag>
__aicore__ inline void private_ready() {
#if defined(__DAV_CUBE__)
    set_intra_block(PIPE_FIX,Flag);
#elif defined(__DAV_VEC__)
    wait_intra_block(PIPE_V,Flag);
#endif
}

__aicore__ inline void private_ready(int job) {
    switch (job) {
        case 0: private_ready<0>(); break;
        case 1: private_ready<1>(); break;
        case 2: private_ready<2>(); break;
        case 3: private_ready<3>(); break;
        case 4: private_ready<5>(); break;
        default: private_ready<8>(); break;
    }
}
#endif

enum Argument {
    InputFp8 = 3, InputScale, Weight, WeightScale, Lut, RouteMask = 9, PackedActivation = 18, PackedScale,
    Fp8Scratch, Fp8ScaleScratch, X4, XScale,
};

#if defined(__DAV_CUBE__)
template <int M = Rows, bool Wait = true>
__aicore__ inline void load_x4(__gm__ int64_t* args, int first = 0) {
    using Mat = Tile<TileType::Mat, F4, M, Hidden, BLayout::ColMajor, M, Hidden, SLayout::RowMajor, 512>;
    using Scales = Tile<TileType::Mat, E8, M, Hidden/32, BLayout::RowMajor, M, Hidden/32, SLayout::RowMajor, 32>;
    using GM = GlobalTensor<F4, Shape<1,1,1,M,Hidden>,
                               pto::Stride<M*Hidden,M*Hidden,M*Hidden,Hidden,1>, Layout::ND>;
    using GMScale = GlobalTensor<E8, Shape<1,1,M,Hidden/64,2>,
                                      pto::Stride<M*Hidden/32,M*Hidden/32,Hidden/32,2,1>, Layout::MX_A_ND>;
    Mat x; TASSIGN(x, 0);
    Scales scale; TASSIGN(scale, M*Hidden/2);
    GM in(ptr_of<F4>(args, X4) + first * (Hidden/2));
    GMScale in_scale(ptr_of<E8>(args, XScale) + first * (Hidden/32));
    TLOAD(x, in);
    TLOAD(scale, in_scale);
    set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k6));
    if constexpr (Wait) wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k6));
}

template <int Width, int LocalWidth, int Step>
__aicore__ inline void multiply_step(
    __gm__ uint8_t* weight, int k, TileAcc<float, Rows, Width>& acc, bool first
) {
    constexpr int WeightBytes = Step*Width/2;
    constexpr int WeightL1 = 135168, WeightScaleL1 = 159744;
    static_assert(WeightBytes <= WeightScaleL1-WeightL1);
    using MatA = Tile<TileType::Mat, F4, Rows, Hidden, BLayout::ColMajor, Rows, Hidden, SLayout::RowMajor, 512>;
    using MatSA = Tile<TileType::Mat, E8, Rows, Hidden/32, BLayout::RowMajor, Rows, Hidden/32, SLayout::RowMajor, 32>;
    using MatB = Tile<TileType::Mat, F4, Step, Width, BLayout::RowMajor, Step, Width, SLayout::ColMajor, 512>;
    using MatSB = Tile<TileType::Mat, E8, Hidden/32, Width, BLayout::ColMajor, Hidden/32, Width, SLayout::ColMajor, 32>;
    using Raw = Tile<TileType::Mat, uint8_t, Step/64, Width*32, BLayout::RowMajor,
                     Step/64, Width*32, SLayout::NoneBox, 512>;
    using GM = GlobalTensor<uint8_t, Shape<1,1,1,Step/64,Width*32>,
                                    pto::Stride<LocalWidth*Step/2,LocalWidth*Step/2,LocalWidth*Step/2,LocalWidth*32,1>,
                                    Layout::ND>;
    using A = TileLeft<F4, Rows, Step>;
    using B = TileRight<F4, Step, Width>;
    using SA = TileLeftScale<E8, Rows, Step/32>;
    using SB = TileRightScale<E8, Step/32, Width>;

    Raw dest; TASSIGN(dest, WeightL1);
    GM src(weight + k*LocalWidth/2);
    TLOAD<TLoadL2Hint::NotAllocDrop>(dest, src);
    set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k0));
    wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k0));
    MatA ma; TASSIGN(ma, 0);
    MatSA msa; TASSIGN(msa, Rows*Hidden/2);
    MatB mb; TASSIGN(mb, WeightL1);
    MatSB msb; TASSIGN(msb, WeightScaleL1);
    A a; TASSIGN(a, 0);
    B b; TASSIGN(b, 0);
    SA sa; TASSIGN(sa, GetScaleAddr(a.data()));
    SB sb; TASSIGN(sb, GetScaleAddr(b.data()));
    TEXTRACT(a, ma, 0, k);
    TEXTRACT(sa, msa, 0, k/32);
    TEXTRACT(b, mb, 0, 0);
    TEXTRACT(sb, msb, k/32, 0);
    set_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(LocalContract::Events::k0));
    wait_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(LocalContract::Events::k0));
    if (first) TMATMUL_MX(acc, a, sa, b, sb);
    else TMATMUL_MX(acc, acc, a, sa, b, sb);
    // This prototype reuses one L0 operand pair and one L1 DMA slot.
    set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k1));
    wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k1));
    set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(LocalContract::Events::k1));
    wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(LocalContract::Events::k1));
}

template <int Width, int LocalWidth>
__aicore__ inline void projection(__gm__ uint8_t* weight, __gm__ E8* scales,
                                   TileAcc<float, Rows, Width>& result) {
    using MatSB = Tile<TileType::Mat, E8, Hidden/32, Width, BLayout::ColMajor, Hidden/32, Width, SLayout::ColMajor, 32>;
    using GM = GlobalTensor<E8, TileShape2D<E8, Hidden/32, Width, Layout::MX_B_NN>,
                                BaseShape2D<E8, Hidden/32, Width, Layout::MX_B_NN>, Layout::MX_B_NN>;
    MatSB scale; TASSIGN(scale, 159744);
    GM gm(scales);
    TLOAD<TLoadL2Hint::NotAllocDrop>(scale, gm);
    constexpr int Step = 192;
    for (int k = 0; k < Hidden-Hidden%Step; k += Step) {
        multiply_step<Width, LocalWidth, Step>(weight, k, result, k == 0);
    }
    multiply_step<Width, LocalWidth, Hidden%Step>(weight, Hidden-Hidden%Step, result, false);
}

// TP8: two ping-pong pairs of K panels per stream. Each slot holds at
// most K384 x N160 MX4 bytes with a separate scale plane.
// X4 and SX4 remain resident at the same addresses across expert jobs.
namespace k192 {
template <int Width>
constexpr int BlockK = Width == 96 ? 512 : Width == 192 ? 320 : Width == 288 ? 192 : 384;
constexpr int Slots = 4, MaxN = 288, FirstPrimeTiles = 1;
constexpr int GateL1 = 135168, SlotBytes = 32768;
constexpr int UpL1 = GateL1 + Slots * SlotBytes;
constexpr int WeightScaleL1 = UpL1 + Slots * SlotBytes;
constexpr int UpScaleL1 = WeightScaleL1 + MaxN * (Hidden / 32);
constexpr int EndL1 = UpScaleL1 + MaxN * (Hidden / 32);
constexpr int TailGateScaleL1 = EndL1;
constexpr int TailUpScaleL1 = TailGateScaleL1 + 96 * (Hidden / 32);
constexpr int OperandBank = 32768;
static_assert(Rows * Hidden / 2 + Rows * Hidden / 32 <= GateL1);
static_assert(SlotBytes == OperandBank && EndL1 <= 512 * 1024);
static_assert(TailUpScaleL1 + 96 * (Hidden / 32) <= 512 * 1024);
static_assert(2 * Rows * 512 / 2 <= 32768);

// GM layout [projection, K64, 288, 32]. No K384 overread at K=4992.
template <int Width, int LocalWidth, int K>
__aicore__ inline void prefetch(__gm__ uint8_t* w, int k, int slot) {
    static_assert((Width == 32 || Width == 64 || Width == 96 || Width == 128 || Width == 160 || Width == 192 || Width == 288) && LocalWidth == 288);
    static_assert(K % 64 == 0 && K * Width / 2 <= SlotBytes);
    using Raw = Tile<TileType::Mat, uint8_t, K/64, Width*32, BLayout::RowMajor,
                     K/64, Width*32, SLayout::NoneBox, 512>;
    using GM = GlobalTensor<uint8_t, Shape<1,1,1,K/64,Width*32>,
                            pto::Stride<LocalWidth*K/2,LocalWidth*K/2,LocalWidth*K/2,LocalWidth*32,1>,
                            Layout::ND>;
    Raw g, u;
    TASSIGN(g, GateL1 + slot * SlotBytes);
    TASSIGN(u, UpL1 + slot * SlotBytes);
    GM gw(w + k * LocalWidth / 2);
    GM uw(w + (Hidden + k) * LocalWidth / 2);
    TLOAD<TLoadL2Hint::NotAllocDrop>(g, gw);
    TLOAD<TLoadL2Hint::NotAllocDrop>(u, uw);
    set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
}

template <int Width, int LocalWidth, int K, int NextWidth = 0, bool SeparateScales = false,
          int M = Rows, int Step = BlockK<Width>>
__aicore__ inline void consume(__gm__ uint8_t* w, int step,
                               TileAcc<float, M, Width>& gate,
                               TileAcc<float, M, Width>& up, __gm__ uint8_t* next_w,
                               bool scale_tail = SeparateScales) {
    using MatA = Tile<TileType::Mat, F4, M, Hidden, BLayout::ColMajor, M, Hidden, SLayout::RowMajor, 512>;
    using MatSA = Tile<TileType::Mat, E8, M, Hidden/32, BLayout::RowMajor, M, Hidden/32, SLayout::RowMajor, 32>;
    using MatB = Tile<TileType::Mat, F4, K, Width, BLayout::RowMajor, K, Width, SLayout::ColMajor, 512>;
    using MatSB = Tile<TileType::Mat, E8, Hidden/32, Width, BLayout::ColMajor, Hidden/32, Width, SLayout::ColMajor, 32>;
    constexpr int Full = Hidden/Step, Tail = Hidden%Step, Steps = Full+(Tail != 0);
    static_assert(Step*Width/2 <= OperandBank && Step*Width/32 <= 2048);
    const int k = step * Step, bank = step & 1, slot = step % Slots;
    const event_t ready = static_cast<event_t>(slot);
    const event_t a_free = static_cast<event_t>(2 + bank);
    MatA ma; TASSIGN(ma, 0);
    MatSA msa; TASSIGN(msa, M * Hidden / 2);
    MatB wg, wu;
    TASSIGN(wg, GateL1 + slot * SlotBytes);
    TASSIGN(wu, UpL1 + slot * SlotBytes);
    MatSB sg, su;
    TASSIGN(sg, scale_tail ? TailGateScaleL1 : WeightScaleL1);
    TASSIGN(su, scale_tail ? TailUpScaleL1 : UpScaleL1);
    TileLeft<F4, M, K> a; TASSIGN(a, bank * OperandBank);
    TileLeftScale<E8, M, K/32> sa; TASSIGN(sa, GetScaleAddr(a.data()));
    TileRight<F4, K, Width> bg, bu;
    TASSIGN(bg, 0);
    TASSIGN(bu, OperandBank);
    TileRightScale<E8, K/32, Width> sbg, sbu;
    TASSIGN(sbg, GetScaleAddr(bg.data()));
    TASSIGN(sbu, GetScaleAddr(bu.data()));

    wait_flag(PIPE_MTE2, PIPE_MTE1, ready);
    if (step >= 2) wait_flag(PIPE_M, PIPE_MTE1, a_free);
    TEXTRACT(a, ma, 0, k);
    TEXTRACT(sa, msa, 0, k/32);
    // Gate and Up have distinct right banks. Each can be overwritten only
    // after the previous MAD of its own stream. A survives both MADs.
    if (step != 0) wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k4));
    TEXTRACT(bg, wg, 0, 0);
    TEXTRACT(sbg, sg, k/32, 0);
    set_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(LocalContract::Events::k0));
    wait_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(LocalContract::Events::k0));
    if (step == 0) TMATMUL_MX(gate, a, sa, bg, sbg);
    else TMATMUL_MX(gate, gate, a, sa, bg, sbg);
    if (step + 1 < Steps) set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k4));

    if (step != 0) wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k5));
    TEXTRACT(bu, wu, 0, 0);
    TEXTRACT(sbu, su, k/32, 0);
    set_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(LocalContract::Events::k1));
    // Retire the L1 slot at its last MTE1 read, independently of Up MAD.
    if (step + Slots < Steps) {
        set_flag(PIPE_MTE1, PIPE_MTE2, ready);
        wait_flag(PIPE_MTE1, PIPE_MTE2, ready);
        if constexpr (Tail != 0) {
            if (step + Slots == Full) prefetch<Width, LocalWidth, Tail>(w, Full * Step, slot);
            else prefetch<Width, LocalWidth, Step>(w, (step + Slots) * Step, slot);
        } else {
            prefetch<Width, LocalWidth, Step>(w, (step + Slots) * Step, slot);
        }
    } else if constexpr (NextWidth != 0) {
        if (next_w) {
            // The prior job consumed this slot for the last time.
            // The next panel uses the same slot/event numbering.
            set_flag(PIPE_MTE1, PIPE_MTE2, ready);
            wait_flag(PIPE_MTE1, PIPE_MTE2, ready);
            prefetch<NextWidth, LocalWidth, BlockK<NextWidth>>(next_w, slot * BlockK<NextWidth>, slot);
        }
    }
    wait_flag(PIPE_MTE1, PIPE_M, static_cast<event_t>(LocalContract::Events::k1));
    if (step == 0) TMATMUL_MX(up, a, sa, bu, sbu);
    else TMATMUL_MX(up, up, a, sa, bu, sbu);
    if (step + 1 < Steps) set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k5));
    if (step + 2 < Steps) set_flag(PIPE_M, PIPE_MTE1, a_free);
}

template <int Width, int LocalWidth, bool SeparateScales = false>
__aicore__ inline void prime_scales(__gm__ E8* scales) {
    using MatSB = Tile<TileType::Mat, E8, Hidden/32, Width, BLayout::ColMajor, Hidden/32, Width, SLayout::ColMajor, 32>;
    using GM = GlobalTensor<E8, TileShape2D<E8, Hidden/32, Width, Layout::MX_B_NN>,
                                BaseShape2D<E8, Hidden/32, Width, Layout::MX_B_NN>, Layout::MX_B_NN>;
    MatSB sg, su;
    TASSIGN(sg, SeparateScales ? TailGateScaleL1 : WeightScaleL1);
    TASSIGN(su, SeparateScales ? TailUpScaleL1 : UpScaleL1);
    GM gm_g(scales), gm_u(scales + (Hidden / 32) * LocalWidth);
    TLOAD<TLoadL2Hint::NotAllocDrop>(sg, gm_g);
    TLOAD<TLoadL2Hint::NotAllocDrop>(su, gm_u);
}

template <int Width, int LocalWidth, int Step = BlockK<Width>>
__aicore__ inline void prime_weights(__gm__ uint8_t* w, __gm__ E8* scales, int tiles) {
    prime_scales<Width, LocalWidth>(scales);
    // Slot zero's ready token orders both preceding scale transfers.
    for (int i = 0; i < tiles; ++i) prefetch<Width, LocalWidth, Step>(w, i*Step, i);
}

template <int Width, int LocalWidth, int NextWidth = 0, bool SeparateScales = false,
          int M = Rows, int Step = BlockK<Width>>
__aicore__ inline void paired(__gm__ uint8_t* w, __gm__ E8* scales, bool preloaded,
                              TileAcc<float, M, Width>& gate,
                              TileAcc<float, M, Width>& up, __gm__ uint8_t* next_w = nullptr,
                              __gm__ E8* next_s = nullptr, bool scale_tail = SeparateScales,
                              bool payload_ready = false) {
    constexpr int Full = Hidden/Step, Tail = Hidden%Step;
    if constexpr (NextWidth == 96) {
        static_assert(Width == 288);
        if (next_w) prime_scales<96, LocalWidth, true>(next_s);
    }
    if (!scale_tail && !payload_ready) {
        if (preloaded) {
            for (int i = FirstPrimeTiles; i < Slots; ++i) prefetch<Width, LocalWidth, Step>(w, i*Step, i);
        } else {
            prime_weights<Width, LocalWidth, Step>(w, scales, Slots);
        }
    }
#if defined(DSV41_MOE_TARGET_LEAF)
    // The dictionary copy owns ID6. Dispatch the remaining weight
    // DMAs before taking that credit, then consume the same K sequence.
    wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k6));
#endif
    for (int i = 0; i < Full; ++i)
        consume<Width, LocalWidth, Step, NextWidth, SeparateScales, M, Step>(w, i, gate, up, next_w, scale_tail);
    if constexpr (Tail != 0)
        consume<Width, LocalWidth, Tail, NextWidth, SeparateScales, M, Step>(w, Full, gate, up, next_w, scale_tail);
    // The next job may overwrite both scale planes immediately.
    if constexpr (NextWidth == 96) {
        if (next_w) return; // The four refill events already protect the transition.
    }
    set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(LocalContract::Events::k7));
    wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(LocalContract::Events::k7));
}
}  // namespace k192

template <int Width, int Col, int Step = k192::BlockK<Width>>
__aicore__ inline void prime_first_w13(__gm__ int64_t* args, int expert) {
    constexpr int LocalWidth = 288;
    auto* w = ptr_of<uint8_t>(args, Weight) + expert*Hidden*LocalWidth + Col*32;
    auto* s = ptr_of<E8>(args, WeightScale) + expert*2*(Hidden/32)*LocalWidth + Col*(Hidden/32);
    k192::prime_weights<Width, LocalWidth, Step>(w, s, k192::FirstPrimeTiles);
}

template <int Width, int LocalWidth, bool SeparateScales = false, int M = Rows,
          int Step = k192::BlockK<Width>>
__aicore__ inline void w13_cube(__gm__ int64_t* args, int expert, int col, bool reused,
                                int first_row = 0, bool scale_tail = SeparateScales, bool chain = false) {
    using Acc = TileAcc<float, M, Width>;
    using Raw = Tile<TileType::Vec, float, M, Width, BLayout::RowMajor, M, Width, SLayout::NoneBox, 512>;
    auto* w = ptr_of<uint8_t>(args, Weight) + expert*Hidden*LocalWidth + col*32;
    auto* s = ptr_of<E8>(args, WeightScale) + expert*2*(Hidden/32)*LocalWidth + col*(Hidden/32);
    Acc gate; TASSIGN(gate, 0);
    Acc up; TASSIGN(up, 65536);
    if constexpr (LocalWidth == 288) {
        if (scale_tail) wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k7));
#if defined(DSV41_MOE_TARGET_LEAF)
        const bool payload_ready = Width == 128 && chain;
        if (payload_ready) {
            // The first N160 panel already fed all four N128 slots and
            // retired its scale reads. The expert and A/SA window match.
            k192::prime_scales<Width, LocalWidth>(s);
            set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k6));
        } else {
#endif
#if defined(DSV41_MOE_TARGET_LEAF)
        // The prior projection may still be reading its A plane from L1.
        if (reused) {
            set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(LocalContract::Events::k6));
            wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(LocalContract::Events::k6));
        }
        load_x4<M, false>(args, first_row);
#endif
#if defined(DSV41_MOE_TARGET_LEAF)
        }
        constexpr int next_width = Width == 160 ? 128 : 0;
        auto* next_w = next_width && chain ? w - col*32 : nullptr;
        k192::paired<Width, LocalWidth, next_width, SeparateScales, M, Step>(
            w, s, !reused, gate, up, next_w, nullptr, scale_tail, payload_ready);
#else
        k192::paired<Width, LocalWidth, 0, SeparateScales, M, Step>(w, s, !reused, gate, up, nullptr, nullptr, scale_tail);
#endif
    } else {
        projection<Width, LocalWidth>(w, s, gate);
        projection<Width, LocalWidth>(w + Hidden*LocalWidth/2, s + (Hidden/32)*LocalWidth, up);
    }
    set_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(LocalContract::Events::k2));
    wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(LocalContract::Events::k2));
    if (reused) wait_intra_block(PIPE_FIX, Free);
    Raw g; TASSIGN(g, GateRaw);
    Raw u; TASSIGN(u, UpRaw);
    TMOV<Raw, Acc, AccToVecMode::SingleModeVec0, ReluPreMode::NoRelu>(g, gate);
    TMOV<Raw, Acc, AccToVecMode::SingleModeVec0, ReluPreMode::NoRelu>(u, up);
    set_intra_block(PIPE_FIX, Ready);
    set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(LocalContract::Events::k2));
    wait_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(LocalContract::Events::k2));
}
// One owner stages the contiguous 288-column weight stream. Fixpipe sends
// the original 128/160 panels to the two local vector lanes.
template <bool NextN96 = false, int M = Rows>
__aicore__ inline void w13_full_cube(__gm__ int64_t* args, int expert, int next_expert = -1, int next_col = 0,
                                     int first_row = 0) {
    using Acc = TileAcc<float, M, 288>;
    using Low = Tile<TileType::Vec, float, M, 128, BLayout::RowMajor, M, 128, SLayout::NoneBox, 512>;
    using High = Tile<TileType::Vec, float, M, 160, BLayout::RowMajor, M, 160, SLayout::NoneBox, 512>;
    static_assert(M * 288 * sizeof(float) <= 65536);
    Acc gate; TASSIGN(gate, 0);
    Acc up; TASSIGN(up, 65536);
    auto* weight = ptr_of<uint8_t>(args, Weight) + expert * Hidden * 288;
    auto* scale = ptr_of<E8>(args, WeightScale) + expert * 2 * (Hidden / 32) * 288;
#if defined(DSV41_MOE_TARGET_LEAF)
    load_x4<M, false>(args, first_row);
#endif
    if constexpr (NextN96) {
        auto* next_w = next_expert >= 0 ? ptr_of<uint8_t>(args, Weight) + next_expert*Hidden*288 + next_col*32 : nullptr;
        auto* next_s = next_expert >= 0 ? ptr_of<E8>(args, WeightScale) +
                      next_expert*2*(Hidden/32)*288 + next_col*(Hidden/32) : nullptr;
        k192::paired<288,288,96,false,M>(weight, scale, true, gate, up, next_w, next_s);
        // The tail's ready flags protect L1, not the reused L0 operands.
        // Retire the last N288 MAD before N96 can overwrite its A/B banks.
        if (next_w) set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k7));
    } else {
        k192::paired<288,288,0,false,M>(weight, scale, true, gate, up);
    }
    set_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(LocalContract::Events::k2));
    wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(LocalContract::Events::k2));
    Low low; High high;
    TASSIGN(low, GateRaw); TASSIGN(high, GateRaw);
    TEXTRACT<Low, Acc, AccToVecMode::SingleModeVec0>(low, gate, 0, 0);
    TEXTRACT<High, Acc, AccToVecMode::SingleModeVec1>(high, gate, 0, 128);
    TASSIGN(low, UpRaw); TASSIGN(high, UpRaw);
    TEXTRACT<Low, Acc, AccToVecMode::SingleModeVec0>(low, up, 0, 0);
    TEXTRACT<High, Acc, AccToVecMode::SingleModeVec1>(high, up, 0, 128);
    set_intra_block(PIPE_FIX, Ready);
    set_intra_block(PIPE_FIX, Ready + 16);
    set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(LocalContract::Events::k2));
    wait_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(LocalContract::Events::k2));
}

#endif

#if defined(__DAV_VEC__)
// Each MX group has 32 elements. The reduced rows are contiguous and all
// supported widths divide into whole groups. Re-view the 16*width values
// as width/16 rows of 256 elements, keeping both MX boundaries and the
// exact flattened TQUANT workload (1536, 2048, 2560, or 3072 elements).
constexpr int FlatCols = 256;
template <typename T>
using FlatRows = Tile<TileType::Vec, T, 12, FlatCols, BLayout::RowMajor, DYNAMIC, FlatCols>;
using RawReduction = Tile<TileType::Vec, float, Rows, 192>;

__tf__ __aicore__ inline void reduce_panel(
    FlatRows<float>::TileDType __out__ output_arg, RawReduction::TileDType __in__ input_arg,
    uint16_t width
#if (defined(DSV41_MOE_TARGET_LEAF) || defined(DSV41_MOE_DRAFT_LEAF))
    , uint32_t token_order, uint16_t active_rows, uint16_t rounded
    , uint16_t first_row
#endif
) {
    auto* input = (__ubuf__ float*)__cce_get_tile_ptr(input_arg);
    auto* output = (__ubuf__ float*)__cce_get_tile_ptr(output_arg);
    __VEC_SCOPE__ {
        const auto full = pset_b32(PAT_ALL);
#if (defined(DSV41_MOE_TARGET_LEAF) || defined(DSV41_MOE_DRAFT_LEAF))
        for (uint16_t packed = 0; packed < active_rows; ++packed) {
            const uint16_t row = ((token_order >> (3 * packed)) & 7) * Components - first_row;
#else
        const auto half = pset_b32(PAT_VL32);
        for (uint16_t token = 0; token < Tokens; ++token) {
#endif
            for (uint16_t col = 0; col < width; col += 64) {
#if (defined(DSV41_MOE_TARGET_LEAF) || defined(DSV41_MOE_DRAFT_LEAF))
                uint32_t remaining = width - col;
                const auto mask = CreatePredicate<float>(remaining);
#else
                const auto mask = width - col == 32 ? half : full;
#endif
                RegTensor<float> accum, value;
                vdup(accum, 0.0f, full, MODE_ZEROING);
#pragma unroll 6
                for (uint16_t component = 0; component < Components; ++component) {
#if (defined(DSV41_MOE_TARGET_LEAF) || defined(DSV41_MOE_DRAFT_LEAF))
                    vlds(value, input, (row + component) * width + col, NORM);
#else
                    vlds(value, input, (token * Components + component) * width + col, NORM);
#endif
                    vadd(accum, accum, value, mask);
                }
#if (defined(DSV41_MOE_TARGET_LEAF) || defined(DSV41_MOE_DRAFT_LEAF))
                vsts(accum, output, packed * width + col, NORM_B32, mask);
#else
                vsts(accum, output, token * width + col, NORM_B32, mask);
#endif
            }
        }
        RegTensor<float> zero;
        vdup(zero, 0.0f, full, MODE_ZEROING);
#if (defined(DSV41_MOE_TARGET_LEAF) || defined(DSV41_MOE_DRAFT_LEAF))
        for (uint16_t offset = active_rows * width; offset < rounded; offset += 64) {
            uint32_t remaining = rounded - offset;
            vsts(zero, output, offset, NORM_B32, CreatePredicate<float>(remaining));
        }
#else
        for (uint16_t offset = Tokens * width; offset < 16 * width; offset += 64) {
            vsts(zero, output, offset, NORM_B32, full);
        }
#endif
    }
}

#if defined(DSV41_MOE_TARGET_LEAF) || defined(DSV41_MOE_DRAFT_LEAF)
// Each private FIX writes two live planes. Consume all six components
// in the same order, including the BF16 boundary before each clamp.
// The last vector starts at width-64, so no load hits an adjacent
// private result (which may still be in flight on FIX).
__tf__ __aicore__ inline void activate_panel(
    FlatRows<float>::TileDType __out__ out_arg,
    RawReduction::TileDType __in__ gate_arg, RawReduction::TileDType __in__ up_arg,
    uint16_t width, uint32_t token_order, uint16_t active_rows, uint16_t rounded, uint16_t first_row
) {
    auto* gate = (__ubuf__ float*)__cce_get_tile_ptr(gate_arg);
    auto* up = (__ubuf__ float*)__cce_get_tile_ptr(up_arg);
    auto* out = (__ubuf__ float*)__cce_get_tile_ptr(out_arg);
    __VEC_SCOPE__ {
        const auto all = pset_b32(PAT_ALL);
        RegTensor<float> upper, lower, one, zero;
        vdup(upper, 10.0f, all, MODE_ZEROING);
        vdup(lower, -10.0f, all, MODE_ZEROING);
        vdup(one, 1.0f, all, MODE_ZEROING);
        vdup(zero, 0.0f, all, MODE_ZEROING);
        const uint16_t first = width % 64 ? 32 : 64;
        for (uint16_t r = 0; r < active_rows; ++r) {
            const uint16_t row = ((token_order >> (3*r)) & 7) * Components - first_row;
            for (uint16_t p = 0; p < width; p += 64) {
                const uint16_t col = p ? p + first - 64 : 0;
                uint32_t n = p ? 64 : first;
                const auto mask = CreatePredicate<float>(n);
                RegTensor<float> g, u;
                vdup(g, 0.0f, all, MODE_ZEROING);
                vdup(u, 0.0f, all, MODE_ZEROING);
#pragma unroll 6
                for (uint16_t c=0; c<Components; ++c) {
                    RegTensor<float> a, b;
                    const uint32_t offset = (row+c)*width + col;
                    vlds(a, gate, offset, NORM);
                    vlds(b, up, offset, NORM);
                    vadd(g, g, a, all);
                    vadd(u, u, b, all);
                }
                RegTensor<bfloat16_t> bg, bu;
                vcvt(bg, g, all, ROUND_R, RS_DISABLE, PART_EVEN);
                vcvt(bu, u, all, ROUND_R, RS_DISABLE, PART_EVEN);
                vcvt(g, bg, all, PART_EVEN);
                vcvt(u, bu, all, PART_EVEN);
                vmin(g, g, upper, all);
                vmin(u, u, upper, all);
                vmax(u, u, lower, all);
                RegTensor<float> v;
                vmuls(v, g, -1.0f, all, MODE_ZEROING);
                vexp(v, v, all, MODE_ZEROING);
                vadd(v, v, one, all);
                vdiv(v, one, v, all);
                vmul(v, g, v, all);
                vmul(v, v, u, all);
                vsts(v, out, r*width+col, NORM_B32, mask);
            }
        }
        for (uint16_t off = active_rows*width; off < rounded; off += 64) {
            uint32_t n = rounded-off;
            vsts(zero, out, off, NORM_B32, CreatePredicate<float>(n));
        }
    }
}
#endif

struct DefaultW13Sink {};

template <typename Sink=DefaultW13Sink>
__aicore__ __attribute__((noinline)) inline void w13_vector(
    __gm__ int64_t* args, int slot, int col, int panel, uint16_t width, const Sink& sink={}
#if defined(DSV41_MOE_TARGET_LEAF)
    , bool second_credit=false
    , int front_first=-1
    , int result_base=0, int result_plane=0, int result_id=0, unsigned live_routes=0
#endif
) {
    using BF16 = mk2_fused::BF16;
    using Exponents = Tile<TileType::Vec, uint8_t, 1, 96>;
    using Maximum = Tile<TileType::Vec, float, 1, 96>;
    using Scaling = Tile<TileType::Vec, float, 1, 192>;
#if (defined(DSV41_MOE_TARGET_LEAF) || defined(DSV41_MOE_DRAFT_LEAF))
#if defined(DSV41_MOE_TARGET_LEAF)
    const unsigned routes = [&]() __aicore__ {
        if constexpr (!std::is_same<Sink,DefaultW13Sink>::value) return live_routes;
        return static_cast<unsigned>(__builtin_cce_ld_dev(
            reinterpret_cast<__gm__ uint32_t*>(ptr_of<int32_t>(args, RouteMask) + slot), 0)) & 255u;
    }();
#else
    const unsigned routes = [&]() __aicore__ {
        if constexpr (!std::is_same<Sink,DefaultW13Sink>::value) return (sink.command>>7)&127u;
        return static_cast<unsigned>(__builtin_cce_ld_dev(
            reinterpret_cast<__gm__ uint32_t*>(ptr_of<int32_t>(args, RouteMask) + slot), 0)) & 255u;
    }();
#endif
    uint32_t token_order = 0;
    uint16_t output_rows = 0;
    for (int token = 0; token < Tokens; ++token) {
        if (routes & (1 << token)) {
            token_order |= static_cast<uint32_t>(token) << (3 * output_rows);
            ++output_rows;
        }
    }
    if (output_rows == 0) {
#if defined(DSV41_MOE_TARGET_LEAF)
        private_ready(result_id);
#else
        wait_intra_block(PIPE_S, Ready);
        set_intra_block(PIPE_S, Free);
#endif
        return;
    }
    const int flat_rows = (output_rows * width + FlatCols - 1) / FlatCols;
    const int bytes = flat_rows * FlatCols;
#else
    constexpr int output_rows = 16;
    const int flat_rows = width / 16;
    const int bytes = width * 16;
#endif
    const int bf16_bytes = bytes * sizeof(BF16);
    const int payload_ub = Epilogue + 2 * bf16_bytes + bytes * sizeof(float);
    const int scale_ub = payload_ub + bytes;

    RawReduction gate, up;
#if defined(DSV41_MOE_TARGET_LEAF)
    TASSIGN(gate,result_base);
    TASSIGN(up,result_base+result_plane);
#else
    TASSIGN(gate, GateRaw);
    TASSIGN(up, UpRaw);
#endif
#if defined(DSV41_MOE_TARGET_LEAF)
    FlatRows<float> glu(flat_rows);
    TASSIGN(glu, Epilogue + 2 * bf16_bytes);
    private_ready(result_id);
    activate_panel(glu.data(), gate.data(), up.data(), width, token_order,
                   output_rows, bytes, front_first);
#elif defined(DSV41_MOE_DRAFT_LEAF)
    const uint16_t first_row = dsv41_k7::moe::p5::front_window(routes) >> 8;
    FlatRows<float> glu(flat_rows);
    TASSIGN(glu,Epilogue + 2 * bf16_bytes);
    wait_intra_block(PIPE_V,Ready);
    activate_panel(glu.data(),gate.data(),up.data(),width,token_order,output_rows,bytes,first_row);
#else
    FlatRows<float> reduced_gate(flat_rows), reduced_up(flat_rows);
    TASSIGN(reduced_gate, Reduced);
    TASSIGN(reduced_up, Reduced + ReducedStride);
    wait_intra_block(PIPE_V, Ready);
    reduce_panel(reduced_gate.data(), gate.data(), width);
    reduce_panel(reduced_up.data(), up.data(), width);

    FlatRows<BF16> g(flat_rows), u(flat_rows);
    FlatRows<float> glu(flat_rows);
    TASSIGN(g, Epilogue);
    TASSIGN(u, Epilogue + bf16_bytes);
    TASSIGN(glu, Epilogue + 2 * bf16_bytes);
    TCVT(g, reduced_gate, RoundMode::CAST_RINT);
    TCVT(u, reduced_up, RoundMode::CAST_RINT);
    mk2_fused::swiglu_bf16_to_fp32_vf<192, FlatRows<float>, FlatRows<BF16>>(
        glu.data(), g.data(), u.data(), bytes / 64);

#endif
    FlatRows<int8_t> payload(flat_rows);
    Exponents exponent;
    Maximum maximum;
    Scaling scaling;
    TASSIGN(payload, payload_ub);
    TASSIGN(exponent, scale_ub);
    TASSIGN(maximum, scale_ub + 512);
    TASSIGN(scaling, scale_ub + 1024);
    TQUANT<1, pto::MxQuantAlg::OcpMxFp8E4M3>(payload, glu, &exponent, &maximum, &scaling);
    if constexpr (!std::is_same<Sink,DefaultW13Sink>::value) {
        sink(args,col,output_rows,payload,exponent);
        return;
    }
    set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(LocalContract::Events::k4));
    wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(LocalContract::Events::k4));

    auto* values = ptr_of<uint8_t>(args, Fp8Scratch) + slot * 16 * 2304 + col;
#if defined(DSV41_MOE_DRAFT_LEAF)
    const bool six_panels = args[dsv41_k7::draft::kPipelineLayoutArg] && ptr_of<int32_t>(args, 8)[0] == 5;
#else
    constexpr bool six_panels = false;
#endif
    auto* scales = ptr_of<uint8_t>(args, Fp8ScaleScratch) + slot * 3 * PanelScaleBytes +
        panel * (six_panels ? 32 : PanelScaleBytes);
    pto_copy_ubuf_to_gm_align_v2(values, reinterpret_cast<__ubuf__ uint8_t*>(payload.data()),
                               0, output_rows, width, 0, 2304, width);
    pto_copy_ubuf_to_gm_align_v2(scales, reinterpret_cast<__ubuf__ uint8_t*>(exponent.data()),
                               0, 1, output_rows * width / 32, 0, 0, 0);
    set_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(LocalContract::Events::k6));
    wait_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(LocalContract::Events::k6));
    dsb(DSB_DDR);
    set_intra_block(PIPE_S, Free);
}

template <int PhysicalK, typename Bytes, typename Table, typename Packed>
__tf__ __aicore__ inline void split_activation(
    typename Packed::TileDType __out__ out_arg, typename Bytes::TileDType __in__ input_arg,
    typename Table::TileDType __in__ table_arg
) {
    auto* out = (__ubuf__ uint8_t*)__cce_get_tile_ptr(out_arg);
    auto* input = (__ubuf__ uint8_t*)__cce_get_tile_ptr(input_arg);
    auto* table = (__ubuf__ uint8_t*)__cce_get_tile_ptr(table_arg);
    constexpr int PhysicalStride = (PhysicalK+511)/512*256;
    // Match the V10 six-component nibble lookup, including signed zero.
    __VEC_SCOPE__ {
        const MaskReg mask = pset_b8(PAT_ALL);
        for (uint16_t component = 0; component < Components; ++component) {
            RegTensor<uint8_t> lut;
            vlds(lut, table, component*256, NORM);
            for (uint16_t start = 0; start < static_cast<uint16_t>(PhysicalK); start += 512) {
                RegTensor<uint8_t> p0, p1, even, odd, lo, hi, packed;
                vlds(p0, input, start, NORM);
                vlds(p1, input, start+256, NORM);
                vdintlv(even, odd, p0, p1);
                vselr(lo, lut, even);
                vselr(hi, lut, odd);
                vshls(hi, hi, static_cast<uint16_t>(4), mask, MODE_ZEROING);
                vor(packed, lo, hi, mask);
                if constexpr (PhysicalK == 320) {
                    // TP8 owns 288 FP8 columns. UB bytes 288:320 are outside
                    // TLOAD's valid span. Canonicalize the 16 packed pad bytes.
                    uint32_t count = 288 / 2;
                    const MaskReg valid = CreatePredicate<uint8_t>(count);
                    RegTensor<uint8_t> zero;
                    vdup(zero, static_cast<uint8_t>(0), mask, MODE_ZEROING);
                    vsel(packed, packed, zero, valid);
                }
                vsts(packed, out, component*PhysicalStride+start/2, NORM_B8, mask);
            }
        }
    }
}

template <int LocalK, int PhysicalK, typename Input, typename Output>
__tf__ __aicore__ inline void split_exponents(
    typename Output::TileDType __out__ output_arg, typename Input::TileDType __in__ input_arg, uint16_t token,
    uint16_t first_groups, bool three_panels, bool six_panels = false
) {
    auto* src = (__ubuf__ uint8_t*)__cce_get_tile_ptr(input_arg);
    auto* dst = (__ubuf__ uint8_t*)__cce_get_tile_ptr(output_arg);
    __VEC_SCOPE__ {
        const MaskReg u16 = pset_b16(PAT_ALL);
        const MaskReg u8 = pset_b8(PAT_ALL);
        uint32_t source_groups = LocalK/32;
        uint32_t real_groups = LocalK/32;
        uint32_t destination_groups = PhysicalK/32;
        const MaskReg active = CreatePredicate<uint16_t>(source_groups);
        const MaskReg valid = CreatePredicate<uint8_t>(real_groups);
        const MaskReg store = CreatePredicate<uint8_t>(destination_groups);
        RegTensor<int16_t> group, index;
        vci(group, static_cast<int16_t>(0), INC_ORDER);
        if constexpr (LocalK == 576) {
            RegTensor<int16_t> panel, offset;
            vmuls(panel, group, static_cast<int16_t>(43), u16);
            vshrs(panel, panel, static_cast<uint16_t>(8), u16, MODE_ZEROING);
            vmuls(offset, panel, static_cast<int16_t>(PanelScaleBytes-6), u16);
            vadd(index, offset, group, u16);
            vadds(index, index, static_cast<int16_t>(token*6), u16, MODE_ZEROING);
        } else if (six_panels) {
            // Three N64 then three N32 panels; each owns one 32-byte
            // exponent record. Reads preserve the original K32 order.
            RegTensor<int16_t> pair, small, within, wide;
            MaskReg is_wide;
            vshrs(pair, group, static_cast<uint16_t>(1), u16, MODE_ZEROING);
            RegTensor<int16_t> twice;
            vshls(twice, pair, static_cast<uint16_t>(1), u16, MODE_ZEROING);
            vsub(within, group, twice, u16);
            vshls(wide, pair, static_cast<uint16_t>(5), u16, MODE_ZEROING);
            vadd(wide, wide, within, u16);
            vadds(wide, wide, static_cast<int16_t>(token * 2), u16, MODE_ZEROING);
            vshls(small, group, static_cast<uint16_t>(5), u16, MODE_ZEROING);
            vadds(small, small, static_cast<int16_t>(token - 3 * 32), u16, MODE_ZEROING);
            vcmps_lt(is_wide, group, static_cast<int16_t>(6), u16);
            vsel(index, wide, small, is_wide);
        } else if (three_panels) {
            // Integer division by three for logical groups 0 through 8.
            RegTensor<int16_t> panel, offset;
            vmuls(panel, group, static_cast<int16_t>(171), u16);
            vshrs(panel, panel, static_cast<uint16_t>(9), u16, MODE_ZEROING);
            vmuls(offset, panel, static_cast<int16_t>(PanelScaleBytes-3), u16);
            vadd(index, offset, group, u16);
            vadds(index, index, static_cast<int16_t>(token*3), u16, MODE_ZEROING);
        } else {
            RegTensor<int16_t> first, second;
            MaskReg before_cut;
            vcmps_lt(before_cut, group, static_cast<int16_t>(first_groups), u16);
            vadds(first, group, static_cast<int16_t>(token*first_groups), u16, MODE_ZEROING);
            vadds(second, group, static_cast<int16_t>(PanelScaleBytes + token*(9-first_groups)-first_groups),
                  u16, MODE_ZEROING);
            vsel(index, first, second, before_cut);
        }
        RegTensor<uint16_t> words;
        RegTensor<uint8_t> original, converted, neutral;
        vgather2(words, src, (vector_u16&)index, active);
        vpack(original, words, LOWER);
        vdup(neutral, static_cast<uint8_t>(127), u8, MODE_ZEROING);
        MaskReg zero;
        vcmps_eq(zero, (RegTensor<int8_t>&)original, static_cast<int8_t>(0), u8);
        for (uint16_t c = 0; c < Components; ++c) {
            vadds(converted, original, static_cast<uint8_t>(3*c-8), u8, MODE_ZEROING);
            vsel(converted, neutral, converted, zero);
            vsel(converted, converted, neutral, valid);
            vsts(converted, dst, c*ScaleStride, NORM_B8, store);
        }
    }
}

template <typename ScaleIn, typename ScaleOut>
__tf__ __aicore__ inline void split_front_exponents(
    typename ScaleOut::TileDType __out__ output_arg, typename ScaleIn::TileDType __in__ input_arg, uint16_t token
) {
    auto* src = (__ubuf__ uint16_t*)__cce_get_tile_ptr(input_arg);
    auto* dst = (__ubuf__ uint8_t*)__cce_get_tile_ptr(output_arg);
    __VEC_SCOPE__ {
        uint32_t pairs = Hidden/64;
        uint32_t groups = Hidden/32;
        const MaskReg pairs_mask = CreatePredicate<uint16_t>(pairs);
        const MaskReg groups_mask = CreatePredicate<uint8_t>(groups);
        const MaskReg all_pairs = pset_b16(PAT_ALL);
        const MaskReg all_bytes = pset_b8(PAT_ALL);
        RegTensor<int16_t> lane;
        RegTensor<uint16_t> offsets, words;
        RegTensor<uint8_t> original, adjusted, neutral;
        MaskReg is_zero;
        vci(lane, static_cast<int16_t>(0), INC_ORDER);
        vshls(offsets, (RegTensor<uint16_t>&)lane, static_cast<uint16_t>(4), all_pairs, MODE_ZEROING);
        vadds(offsets, offsets, token, all_pairs, MODE_ZEROING);
        vgather2(words, src, (vector_u16&)offsets, pairs_mask);
        original = (RegTensor<uint8_t>&)words;
        vdup(neutral, static_cast<uint8_t>(127), all_bytes, MODE_ZEROING);
        vcmps_eq(is_zero, (RegTensor<int8_t>&)original, static_cast<int8_t>(0), all_bytes);
        for (uint16_t c = 0; c < Components; ++c) {
            vadds(adjusted, original, static_cast<uint8_t>(3*c-8), all_bytes, MODE_ZEROING);
            vsel(adjusted, neutral, adjusted, is_zero);
            vsts(adjusted, dst, c*(Hidden/32), NORM_B8, groups_mask);
        }
    }
}

__aicore__ __attribute__((noinline)) inline void prepare_front(__gm__ int64_t* args, int token
) {
    constexpr int TableBytes = Components*256, ScaleBytes = 16*(Hidden/32);
    constexpr int WriteRows = Components;
    constexpr int PackedBytes = WriteRows*(Hidden/2), PackedScaleBytes = WriteRows*(Hidden/32);
    constexpr int TableUb = Hidden, PackedUb = TableUb+2048;
    constexpr int ScaleUb = PackedUb+PackedBytes, PackedScaleUb = ScaleUb+ScaleBytes;
    static_assert(PackedScaleUb+PackedScaleBytes <= 96*1024);
    using Input = Tile<TileType::Vec, uint8_t, 1, Hidden, BLayout::RowMajor, 1, Hidden, SLayout::NoneBox, 512>;
    using Table = Tile<TileType::Vec, uint8_t, 1, TableBytes, BLayout::RowMajor, 1, TableBytes, SLayout::NoneBox, 512>;
    constexpr int ValidRows = Components;
    using Packed = Tile<TileType::Vec, uint8_t, WriteRows, Hidden/2, BLayout::RowMajor,
                        ValidRows, Hidden/2, SLayout::NoneBox, 512>;
    using ScaleIn = Tile<TileType::Vec, uint8_t, 1, ScaleBytes, BLayout::RowMajor, 1, ScaleBytes, SLayout::NoneBox, 512>;
    using ScaleOut = Tile<TileType::Vec, uint8_t, WriteRows, Hidden/32, BLayout::RowMajor,
                          ValidRows, Hidden/32, SLayout::NoneBox, 512>;
    using InputGM = GlobalTensor<uint8_t, Shape<1,1,1,1,Hidden>, pto::Stride<Hidden,Hidden,Hidden,Hidden,1>, Layout::ND>;
    using TableGM = GlobalTensor<uint8_t, Shape<1,1,1,1,TableBytes>,
                          pto::Stride<TableBytes,TableBytes,TableBytes,TableBytes,1>, Layout::ND>;
    using ScaleGM = GlobalTensor<uint8_t, Shape<1,1,1,1,ScaleBytes>,
                          pto::Stride<ScaleBytes,ScaleBytes,ScaleBytes,ScaleBytes,1>, Layout::ND>;
    using OutputGM = GlobalTensor<uint8_t, Shape<1,1,1,ValidRows,Hidden/2>,
                          pto::Stride<PackedBytes,PackedBytes,PackedBytes,Hidden/2,1>, Layout::ND>;
    using OutputScaleGM = GlobalTensor<uint8_t, Shape<1,1,1,ValidRows,Hidden/32>,
                          pto::Stride<PackedScaleBytes,PackedScaleBytes,PackedScaleBytes,Hidden/32,1>, Layout::ND>;

    Input in; TASSIGN(in, 0);
    Table table; TASSIGN(table, TableUb);
    ScaleIn scale; TASSIGN(scale, ScaleUb);
    Packed data; TASSIGN(data, PackedUb);
    ScaleOut exponents; TASSIGN(exponents, PackedScaleUb);
    InputGM input(ptr_of<uint8_t>(args, InputFp8) + token*Hidden);
    TableGM lut(ptr_of<uint8_t>(args, Lut));
    ScaleGM sx(ptr_of<uint8_t>(args, InputScale));
    OutputGM x4(ptr_of<uint8_t>(args, X4) + token*PackedBytes);
    OutputScaleGM sx4(ptr_of<uint8_t>(args, XScale) + token*PackedScaleBytes);
    TLOAD(in, input);
    TLOAD(table, lut);
    TLOAD(scale, sx);
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(LocalContract::Events::k0));
    wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(LocalContract::Events::k0));
    split_activation<Hidden, Input, Table, Packed>(data.data(), in.data(), table.data());
    split_front_exponents<ScaleIn, ScaleOut>(exponents.data(), scale.data(), token);
    set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(LocalContract::Events::k0));
    wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(LocalContract::Events::k0));
    TSTORE(x4, data);
    TSTORE(sx4, exponents);
    set_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(LocalContract::Events::k0));
    wait_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(LocalContract::Events::k0));
    dsb(DSB_DDR);
}

template <int LocalK, int PhysicalK>
__aicore__ __attribute__((noinline)) inline void compact_token(
    __gm__ int64_t* args, int slot, int packed, int token, uint16_t first_groups, bool three_panels
#if (defined(DSV41_MOE_TARGET_LEAF) || defined(DSV41_MOE_DRAFT_LEAF))
    , int output_row
#endif
) {
    constexpr int Rounded = (PhysicalK+511)/512*512;
    using Bytes = Tile<TileType::Vec, uint8_t, 1, Rounded, BLayout::RowMajor, 1, LocalK, SLayout::NoneBox, 512,
                       PadValue::Zero>;
    using Table = Tile<TileType::Vec, uint8_t, 1, 1536, BLayout::RowMajor, 1, 1536, SLayout::NoneBox, 512>;
    using Packed = Tile<TileType::Vec, uint8_t, Components, Rounded/2, BLayout::RowMajor,
                        Components, PhysicalK/2, SLayout::NoneBox, 512>;
    using ScaleIn = Tile<TileType::Vec, uint8_t, 1, 512, BLayout::RowMajor, 1, 3*PanelScaleBytes, SLayout::NoneBox, 512>;
    using ScaleOut = Tile<TileType::Vec, uint8_t, Components, ScaleStride, BLayout::RowMajor,
                          Components, PhysicalK/32, SLayout::NoneBox, 512>;
    using InputGM = GlobalTensor<uint8_t, Shape<1,1,1,1,LocalK>, pto::Stride<LocalK,LocalK,LocalK,LocalK,1>, Layout::ND>;
    using TableGM = GlobalTensor<uint8_t, Shape<1,1,1,1,1536>, pto::Stride<1536,1536,1536,1536,1>, Layout::ND>;
    using ScaleGM = GlobalTensor<uint8_t, Shape<1,1,1,1,3*PanelScaleBytes>,
                          pto::Stride<3*PanelScaleBytes,3*PanelScaleBytes,3*PanelScaleBytes,3*PanelScaleBytes,1>, Layout::ND>;
    using OutGM = GlobalTensor<uint8_t, Shape<1,1,1,Components,PhysicalK/2>,
                                pto::Stride<Components*PhysicalK/2,Components*PhysicalK/2,Components*PhysicalK/2,PhysicalK/2,1>,
                                Layout::ND>;
    using OutScale = GlobalTensor<uint8_t, Shape<1,1,1,Components,PhysicalK/32>,
                                pto::Stride<Components*ScaleStride,Components*ScaleStride,Components*ScaleStride,ScaleStride,1>,
                                Layout::ND>;
    // At most 48 experts, each eight-slot group owns a disjoint 8 KiB
    // page of retired W13 UB. Consecutive copies can run in different pipes.
    const int base=(slot/8)*8192;
    const event_t ev=static_cast<event_t>(slot/8);
    Bytes in; TASSIGN(in, base+0);
    Table table; TASSIGN(table, base+1024);
    Packed data; TASSIGN(data, base+3072);
    ScaleIn scales; TASSIGN(scales, base+6144);
    ScaleOut exponents; TASSIGN(exponents, base+6656);
#if (defined(DSV41_MOE_TARGET_LEAF) || defined(DSV41_MOE_DRAFT_LEAF))
    const int source_row = packed;
#else
    const int source_row = token;
#endif
    InputGM input(ptr_of<uint8_t>(args, Fp8Scratch) + (slot*16+source_row)*2304);
    TableGM lut(ptr_of<uint8_t>(args, Lut));
    ScaleGM exp(ptr_of<uint8_t>(args, Fp8ScaleScratch) + slot*3*PanelScaleBytes);
#if !(defined(DSV41_MOE_TARGET_LEAF) || defined(DSV41_MOE_DRAFT_LEAF))
    const int output_row = slot*Rows + packed*Components;
#endif
    OutGM output(ptr_of<uint8_t>(args, PackedActivation) + output_row*PhysicalK/2);
    OutScale out_scale(ptr_of<uint8_t>(args, PackedScale) + output_row*ScaleStride);
    TLOAD(in, input);
    TLOAD(table, lut);
    TLOAD(scales, exp);
    set_flag(PIPE_MTE2, PIPE_V, ev);
    wait_flag(PIPE_MTE2, PIPE_V, ev);
    split_activation<PhysicalK, Bytes, Table, Packed>(data.data(), in.data(), table.data());
#if defined(DSV41_MOE_DRAFT_LEAF)
    const bool six_panels = args[dsv41_k7::draft::kPipelineLayoutArg] && ptr_of<int32_t>(args, 8)[0] == 5;
#else
    constexpr bool six_panels = false;
#endif
    split_exponents<LocalK, PhysicalK, ScaleIn, ScaleOut>(
        exponents.data(), scales.data(), source_row, first_groups, three_panels, six_panels);
    set_flag(PIPE_V, PIPE_MTE3, ev);
    wait_flag(PIPE_V, PIPE_MTE3, ev);
    TSTORE(output, data);
    TSTORE(out_scale, exponents);

}

#if !(defined(DSV41_MOE_TARGET_LEAF) || defined(DSV41_MOE_DRAFT_LEAF))
template <int LocalK, int PhysicalK>
__aicore__ inline void compact_token(
    __gm__ int64_t* args, int slot, int packed, int token, uint16_t first_groups, bool three_panels, int
) {
    compact_token<LocalK, PhysicalK>(args, slot, packed, token, first_groups, three_panels);
}
#endif
#endif
}  // namespace grouped_w13
