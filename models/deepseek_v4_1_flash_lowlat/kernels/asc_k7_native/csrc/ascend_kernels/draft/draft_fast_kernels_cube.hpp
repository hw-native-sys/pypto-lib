// Copyright (c) PyPTO Contributors.
// M5 split: Draft Cube projection path.
#pragma once
#ifdef __DAV_CUBE__
namespace dsv41_k7::draft::fast {

using LocalContract = dsv41_k7::DraftTailContract;

using namespace pto;
using namespace dsv41;

// ============================================================================
// Compact Draft Tap Projection (M=16, K=15360, N=640 -> 10 clusters x N=64)
// Two slots wrap around the four live K256 vocabulary slabs.
// ============================================================================
namespace tap {
constexpr int kTapK = 3 * kHiddenSize;
constexpr int kTapN = kShardedHcCols;
constexpr int kNT = 64;
constexpr int kKT = 1536;
constexpr int kSteps = kTapK / kKT;   // 10
constexpr int kSlots = 2;
constexpr int kSlotBytes = 32 * 1024;
constexpr int kAScaleOff = M * kKT;
// Keep all four previously primed LM panels intact at [160,416) KiB.
constexpr int kBScaleOff = 25 * 1024;
constexpr int LowRight = 64 * 1024, HighRight = 416 * 1024;
static_assert(kAScaleOff + M * kKT / Group <= kBScaleOff);
static_assert(kBScaleOff + (kKT / Group) * kNT <= kSlotBytes);
static_assert(kSlots * kSlotBytes == LowRight);
static_assert(LowRight + kKT * kNT == 160 * 1024);
static_assert(HighRight + kKT * kNT <= kAicL1Bytes);

template <bool PackedRight>
__aicore__ inline void stage_right(__gm__ F* b, __gm__ S* bs, int col, int step, int slot)
{
    constexpr int groups = kTapK / Group;
    const int offset = step * kKT;
    ProjectionB<kKT,kNT,PackedRight> bm;
    ProjectionRawB<kKT,kNT> bytes;
    ProjectBS<kNT,kKT> scales;
    TASSIGN(bm,slot ? HighRight : LowRight);
    if constexpr (PackedRight) TASSIGN(bytes,slot ? HighRight : LowRight);
    TASSIGN(scales,slot*kSlotBytes + kBScaleOff);
    dsv41::GM<S,kKT/Group,kNT,Layout::MX_B_NN> src(
        bs + col * groups + offset / Group * 16, {kKT / Group,kNT}, {groups,kTapN});
    load_projection_b<kKT,kNT,PackedRight>(bm,bytes,b + int64_t{col}*kTapK,kTapK,kTapN,offset);
    TLOAD(scales,src);
}

__aicore__ inline void preload(__gm__ int64_t* args, int panel)
{
    auto* b = data<F>(args,2);
    auto* bs = data<S>(args,3);
    const bool packed = args[13];
#pragma unroll
    for (int slot = 0; slot < kSlots; ++slot) {
        if (packed) stage_right<true>(b,bs,panel*kNT,slot,slot);
        else stage_right<false>(b,bs,panel*kNT,slot,slot);
    }
}
} // namespace tap

template <bool PackedRight>
__aicore__ __attribute__((noinline)) void tap_project_panel_impl(
    const __gm__ int64_t* args, int panel)
{
    using namespace tap;
    auto* a = data<F>(const_cast<__gm__ int64_t*>(args), 0);
    auto* as = data<S>(const_cast<__gm__ int64_t*>(args), 1);
    auto* b = data<F>(const_cast<__gm__ int64_t*>(args), 2);
    auto* bs = data<S>(const_cast<__gm__ int64_t*>(args), 3);
    auto* out = data<bfloat16_t>(const_cast<__gm__ int64_t*>(args), 4);
    const int col = panel * kNT;
    const int groups = kTapK / Group;  // 480

    auto issue = [&](int step, int slot) __aicore__ {
        const int base = slot * kSlotBytes;
        const int offset = step * kKT;
        const int scale_col = offset / Group;
        MatNZ<F, M, kKT> am;
        MatAS<kKT> asm_t;
        TASSIGN(am, base);
        TASSIGN(asm_t, base + kAScaleOff);
        dsv41::GM<F, M, kKT> ag(a + offset, {M, kKT}, {M, kTapK});
        dsv41::GM<S, M, kKT / Group, Layout::MX_A_ZZ> asg(as + scale_col * M, {M, kKT / Group}, {M, groups});
        // Both prologue DMAs are on this same MTE2 queue. L13
        // protects only the activations. Later reuses require MTE1.
        if (step >= kSlots) stage_right<PackedRight>(b,bs,col,step,slot);
        TLOAD(am, ag);
        TLOAD(asm_t, asg);
        set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
    };

    Acc<kNT> acc;
    TASSIGN(acc, 0);
    MxCubePipeline cube;
    cube.start();
    for (int s = 0; s < kSlots; ++s) issue(s, s);

    for (int step = 0; step < kSteps; ++step) {
        const int slot = step & (kSlots - 1);
        const int base = slot * kSlotBytes;
        MatNZ<F, M, kKT> am;
        MatAS<kKT> asm_t;
        ProjectionB<kKT, kNT, PackedRight> bm;
        ProjectBS<kNT, kKT> bsm;
        TASSIGN(am, base);
        TASSIGN(asm_t, base + kAScaleOff);
        TASSIGN(bm, slot ? HighRight : LowRight);
        TASSIGN(bsm, base + kBScaleOff);
        wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
        #pragma unroll
        for (int inner = 0; inner < kKT; inner += 512) {
            cube.multiply<kNT, kKT, 512>(acc, am, asm_t, bm, bsm, inner, inner);
        }
        if (step + kSlots < kSteps) {
            set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(slot));
            wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(slot));
            issue(step + kSlots, slot);
        }
    }
    cube.drain();
    PtoSetWaitFlag<PIPE_MTE1,PIPE_MTE2>();
    set_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(dsv41_k7::DraftTailContract::Events::k0));
    wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(dsv41_k7::DraftTailContract::Events::k0));
    dsv41::GM<bfloat16_t, M, kNT> dst(out + col, {M, kNT}, {M, kTapN});
    TSTORE(dst, acc);
    set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(dsv41_k7::DraftTailContract::Events::k0));
    wait_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(dsv41_k7::DraftTailContract::Events::k0));
}

__aicore__ inline void draft_tap_project_fast(const __gm__ int64_t* args, int panel)
{
    if (args[13]) tap_project_panel_impl<true>(args, panel);
    else tap_project_panel_impl<false>(args, panel);
}

// ============================================================================
// Compact Draft Context KV Projection (M=16, K=5120, N=512 -> 8 clusters x N=64)
// 3-slot K=2048/2048/1024 fused L0B pipeline (~1.5 KB .text replacing 38.9 KB!).
// ============================================================================
template <bool PackedRight>
__aicore__ __attribute__((noinline)) void context_project_panel_impl(
    const __gm__ int64_t* args, int panel)
{
    constexpr int kCtxK = kHiddenSize;  // 5120
    constexpr int kCtxN = 512;
    constexpr int kNT = 64;
    constexpr int kLongK = 2048;
    constexpr int kTailK = 1024;
    constexpr int kSlotBytes = 170 * 1024;
    static_assert(3 * kSlotBytes <= kAicL1Bytes);

    auto* a = data<F>(const_cast<__gm__ int64_t*>(args), 0);
    auto* as = data<S>(const_cast<__gm__ int64_t*>(args), 1);
    auto* b = data<F>(const_cast<__gm__ int64_t*>(args), 2);
    auto* bs = data<S>(const_cast<__gm__ int64_t*>(args), 3);
    auto* out = data<bfloat16_t>(const_cast<__gm__ int64_t*>(args), 4);
    const int col = panel * kNT;
    const int groups = kCtxK / Group;  // 160

    auto issue_k = [&]<int KT>(int offset, int slot) __aicore__ {
        const int base = slot * kSlotBytes;
        constexpr int w_off = M * KT + M * (KT / Group);
        constexpr int sw_off = w_off + KT * kNT;
        static_assert(sw_off + (KT / Group) * kNT <= kSlotBytes);
        MatNZ<F, M, KT> am;
        MatAS<KT> asm_t;
        ProjectionB<KT, kNT, PackedRight> bm;
        ProjectionRawB<KT, kNT> bm_raw;
        ProjectBS<kNT, KT> bsm;
        TASSIGN(am, base);
        TASSIGN(asm_t, base + M * KT);
        TASSIGN(bm, base + w_off);
        if constexpr (PackedRight) TASSIGN(bm_raw, base + w_off);
        TASSIGN(bsm, base + sw_off);
        const int scale_col = offset / Group;
        dsv41::GM<F, M, KT> ag(a + offset, {M, KT}, {M, kCtxK});
        dsv41::GM<S, M, KT / Group, Layout::MX_A_ZZ> asg(as + scale_col * M, {M, KT / Group}, {M, groups});
        dsv41::GM<S, KT / Group, kNT, Layout::MX_B_NN> bsg(
            bs + col * groups + scale_col * 16, {KT / Group, kNT}, {groups, kCtxN});
        TLOAD(am, ag);
        TLOAD(asm_t, asg);
        load_projection_b<KT, kNT, PackedRight>(bm, bm_raw, b + int64_t{col} * kCtxK, kCtxK, kCtxN, offset);
        TLOAD(bsm, bsg);
        set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
    };

    auto compute_k = [&]<int KT>(Acc<kNT>& acc, MxCubePipeline& cube, int slot) __aicore__ {
        const int base = slot * kSlotBytes;
        constexpr int w_off = M * KT + M * (KT / Group);
        constexpr int sw_off = w_off + KT * kNT;
        MatNZ<F, M, KT> am;
        MatAS<KT> asm_t;
        ProjectionB<KT, kNT, PackedRight> bm;
        ProjectBS<kNT, KT> bsm;
        TASSIGN(am, base);
        TASSIGN(asm_t, base + M * KT);
        TASSIGN(bm, base + w_off);
        TASSIGN(bsm, base + sw_off);
        wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
        for (int inner = 0; inner < KT; inner += 512) {
            cube.multiply<kNT, KT, 512>(acc, am, asm_t, bm, bsm, inner, inner);
        }
    };

    Acc<kNT> acc;
    TASSIGN(acc, 0);
    MxCubePipeline cube;
    cube.start();
    issue_k.template operator()<kLongK>(0, 0);
    issue_k.template operator()<kLongK>(kLongK, 1);
    issue_k.template operator()<kTailK>(2 * kLongK, 2);
    compute_k.template operator()<kLongK>(acc, cube, 0);
    compute_k.template operator()<kLongK>(acc, cube, 1);
    compute_k.template operator()<kTailK>(acc, cube, 2);
    cube.drain();
    set_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(dsv41_k7::DraftTailContract::Events::k0));
    wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(dsv41_k7::DraftTailContract::Events::k0));
    dsv41::GM<bfloat16_t, M, kNT> dst(out + col, {M, kNT}, {M, kCtxN});
    TSTORE(dst, acc);
    set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(dsv41_k7::DraftTailContract::Events::k0));
    wait_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(dsv41_k7::DraftTailContract::Events::k0));
}

__aicore__ inline void draft_context_project_fast(const __gm__ int64_t* args, int panel)
{
    if (args[13]) context_project_panel_impl<true>(args, panel);
    else context_project_panel_impl<false>(args, panel);
}

}  // namespace dsv41_k7::draft::fast
#endif
