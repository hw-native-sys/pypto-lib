// Copyright (c) PyPTO Contributors.
#pragma once
#include <dsv41_k7/moe_draft_local_contract.hpp>
#include "draft_joint.hpp"

namespace track3::moe::draft_direct {


using dsv41_k7::draft::kDraftRouteEdges;

struct Job {
    int expert;
    int begin;
    int width;
};

__aicore__ inline Job panel(int owner, int count, int wave)
{
    if (count <= 16) {
        if (wave) return {-1, 0, 0};
        if (count == 5) {
            const int part = owner % 6;
            return owner < 30 ? Job{owner / 6, 96*(part/2) + (part%2)*64,
                                    part%2 ? 32 : 64} : Job{-1, 0, 0};
        }
        if (count <= 8) {
            const int part = owner % 4;
            return owner < 4 * count ? Job{owner / 4, part < 2 ? part*64 : (part-1)*96,
                                               part == 0 ? 64 : part == 1 ? 32 : 96} : Job{-1, 0, 0};
        }
        // The longest panels occupy the earlier finishing owners.
        // All other experts use complete N96 strips.
        const int triples = count <= 10 ? count : 32 - 2*count;
        const int pairs = 2*(count-triples);
        if (owner < pairs)
            return {triples + owner/2, (owner & 1)*128, (owner & 1) ? 160 : 128};
        const int j = owner-pairs;
        return j < 3*triples ? Job{j/3, (j%3)*96, 96} : Job{-1,0,0};
    }
    const int ticket = w13_job(owner, count, wave, true);
    if (ticket < 0) return {-1, 0, 0};
    return {ticket / 2, ticket & 1 ? 96 : 0, ticket & 1 ? 192 : 96};
}

#if defined(__DAV_CUBE__)
template<bool Prime, int Width, int Step>
__aicore__ inline void dispatch(__gm__ int64_t* args, Job job, uint32_t cmd, bool reused)
{
    const int expert = cmd & 127u;
    joint::Panel<Width,Step> panel(args,expert,job.begin);
    if constexpr (Prime) panel.prime(args,expert,job.begin);
    else panel.run(args,expert,job.begin,reused,(cmd>>7)&127u);
}

template<bool Prime>
__aicore__ __attribute__((noinline)) void project(__gm__ int64_t* args, Job job, uint32_t cmd, bool reused, int)
{
    switch (job.width) {
        case 32: dispatch<Prime,32,1024>(args,job,cmd,reused); break;
        case 64: dispatch<Prime,64,512>(args,job,cmd,reused); break;
        case 96: dispatch<Prime,96,320>(args,job,cmd,reused); break;
        case 128: dispatch<Prime,128,256>(args,job,cmd,reused); break;
        case 160: dispatch<Prime,160,192>(args,job,cmd,reused); break;
        default: dispatch<Prime,192,128>(args,job,cmd,reused); break;
    }
}
#elif defined(__DAV_VEC__)
constexpr int DataStride = 128;
constexpr int ScalesUb = 8192, LutUb = 190464;
using Data = Tile<TileType::Vec, uint8_t, MaxRows, DataStride>;
using Scales = Tile<TileType::Vec, uint8_t, MaxRows, ScaleStride>;
using Lut = Tile<TileType::Vec, uint8_t, 1, 1536>;
using Exponents = Tile<TileType::Vec, uint8_t, 1, 96>;
static_assert(MaxRows * DataStride <= ScalesUb && ScalesUb + MaxRows * ScaleStride < grouped_w13::Epilogue);
static_assert(LutUb + 1536 <= 192 * 1024);

__tf__ __aicore__ inline void encode_nd(
    typename Data::TileDType __out__ data_arg,
    typename Scales::TileDType __out__ scales_arg,
    grouped_w13::FlatRows<int8_t>::TileDType __in__ input_arg,
    Exponents::TileDType __in__ exp_arg,
    Lut::TileDType __in__ lut_arg,
    uint16_t routes, uint16_t width)
{
    auto* data = reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(data_arg));
    auto* scales = reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(scales_arg));
    auto* input = reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(input_arg));
    auto* exp = reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(exp_arg));
    auto* lut = reinterpret_cast<__ubuf__ uint8_t*>(__cce_get_tile_ptr(lut_arg));
    __VEC_SCOPE__ {
        const auto all = pset_b8(PAT_ALL);
        uint32_t scale_bytes = width / 32;
        const auto valid_scale = CreatePredicate<uint8_t>(scale_bytes);
        RegTensor<uint8_t> raw_exp, group_order, zero, neutral;
        vlds(raw_exp, exp, 0, NORM);
        vci((RegTensor<int8_t>&)group_order, static_cast<int8_t>(0), INC_ORDER);
        vdup(zero, static_cast<uint8_t>(0), all, MODE_ZEROING);
        vdup(neutral, static_cast<uint8_t>(127), all, MODE_ZEROING);
        RegTensor<uint8_t> tables[Components];
#pragma unroll 6
        for (uint16_t c = 0; c < Components; ++c) vlds(tables[c], lut, c * 256, NORM);
        for (uint16_t row = 0; row < routes; ++row) {
            RegTensor<uint8_t> idx, original, expanded;
            MaskReg zero_exp;
            vadds(idx, group_order, static_cast<uint8_t>(row * (width / 32)), all, MODE_ZEROING);
            vselr(original, raw_exp, idx);
            vcmps_eq(zero_exp, (RegTensor<int8_t>&)original, static_cast<int8_t>(0), all);
#pragma unroll 6
            for (uint16_t c = 0; c < Components; ++c) {
                vadds(expanded, original, static_cast<uint8_t>(3 * c - 8), all, MODE_ZEROING);
                vsel(expanded, neutral, expanded, zero_exp);
                vsts(expanded, scales, (row * Components + c) * ScaleStride, NORM_B8, valid_scale);
            }
            for (uint16_t col = 0; col < width; col += 64) {
                RegTensor<uint8_t> bytes, even, odd;
                vlds(bytes, input, row * width + col, NORM);
                vdintlv(even, odd, bytes, zero);
                uint32_t valid_bytes = (width - col) < 64 ? (width - col) / 2 : 32;
                const auto mask = CreatePredicate<uint8_t>(valid_bytes);
#pragma unroll 6
                for (uint16_t c = 0; c < Components; ++c) {
                    RegTensor<uint8_t> lo, hi, out;
                    vselr(lo, tables[c], even);
                    vselr(hi, tables[c], odd);
                    vshls(hi, hi, static_cast<uint8_t>(4), all, MODE_ZEROING);
                    vor(out, lo, hi, all);
                    vsts(out, data, (row * Components + c) * DataStride + col / 2, NORM_B8, mask);
                }
            }
        }
    }
}

struct Sink {
    uint32_t command;
    int width;

    __aicore__ __attribute__((noinline)) void operator()(__gm__ int64_t* args, int col, uint16_t routes,
        grouped_w13::FlatRows<int8_t>& payload, Exponents& exp) const
    {
        const int rows=(command>>14)&63u;
        const int first=command>>20;
        using DynData = Tile<TileType::Vec, uint8_t, MaxRows, DataStride, BLayout::RowMajor, DYNAMIC, DataStride>;
        using DynScales = Tile<TileType::Vec, uint8_t, MaxRows, ScaleStride, BLayout::RowMajor, DYNAMIC, ScaleStride>;
        Data data;
        Scales scales;
        DynData data_live(rows);
        DynScales scales_live(rows);
        Lut lut;
        TASSIGN(data, 0);
        TASSIGN(scales, ScalesUb);
        TASSIGN(data_live, 0);
        TASSIGN(scales_live, ScalesUb);
        TASSIGN(lut, LutUb);
        TEXPANDS(data_live, uint8_t{0});
        TEXPANDS(scales_live, uint8_t{127});
        encode_nd(data.data(), scales.data(), payload.data(), exp.data(), lut.data(), routes, width);
        const int groups = width / 32;
        const int neutral = col + width == 288;
        auto* a = ptr_of<uint8_t>(args, Activation) + first * 160 + col / 2;
        auto* s = ptr_of<uint8_t>(args, ActivationScale) + first * ScaleStride + col / 32;
        set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k5));
        wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k5));
        pto_copy_ubuf_to_gm_align_v2(a, reinterpret_cast<__ubuf__ uint8_t*>(data.data()),
            0, rows, width / 2 + neutral * 16, 0, 160, DataStride);
        pto_copy_ubuf_to_gm_align_v2(s, reinterpret_cast<__ubuf__ uint8_t*>(scales.data()),
            0, rows, groups + neutral, 0, ScaleStride, ScaleStride);
        PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
        dsb(DSB_DDR);
        set_intra_block(PIPE_S, grouped_w13::Free);
    }
};
#endif

struct NoDraftCoeff {
    __aicore__ inline void operator()(int, int) const {}
};

#if defined(__DAV_CUBE__)
__aicore__ __attribute__((noinline)) inline uint32_t run_w13_cube(__gm__ int64_t* args, int owner, bool await_x4 = false)
{
    const DraftLaunch program(args);
    program.acquire();
    const int count=program.data[0], rows=program.data[1], jobs=program.data[2];
    if (args[dsv41_k7::draft::kW13StripsArg] != 522240 || count <= 0 || count > kDraftRouteEdges || jobs != kDraftRouteEdges ||
        rows < 16 * count || rows > W2BatchRows || rows % 16) {
        if (await_x4) wait_flag_dev(PIPE_MTE2, dsv41_k7::TargetMoeContract::kDraftW13Ffts);
        write_fault(args, owner, 0, -103);
        return 0;
    }
    if (count>12) program.acquire_tail();
    const unsigned begin=program.read(0), end=program.read(count-1);
    const unsigned first_rows=(begin>>14)&63u, first_offset=begin>>20;
    const unsigned last_rows=(end>>14)&63u, last_offset=end>>20;
    const unsigned first_cohort=count>DraftW2Split ? program.read(DraftW2Split)>>20 : static_cast<unsigned>(rows);
    if (first_offset != 0 || first_rows < 16 || first_rows > 48 || first_rows % 16 ||
        last_rows < 16 || last_rows > 48 || last_rows % 16 || last_offset % 16 ||
        last_offset > static_cast<uint32_t>(rows) || last_offset + last_rows != static_cast<uint32_t>(rows) ||
        first_cohort < static_cast<uint32_t>(16 * (count < DraftW2Split ? count : DraftW2Split)) ||
        first_cohort % 16 || first_cohort > static_cast<uint32_t>(rows) ||
        (count > DraftW2Split && first_cohort > last_offset)) {
        if (await_x4) wait_flag_dev(PIPE_MTE2, dsv41_k7::TargetMoeContract::kDraftW13Ffts);
        write_fault(args, owner, 0, -108);
        return 0;
    }
    const Job first = panel(owner, count, 0);
    uint32_t e0 = 0;
    if (first.expert >= 0) {
        e0 = program.read(first.expert);
        project<true>(args, first, e0, false, count);
    }
    // Slot zero and its scales are immutable. The first X4 and SX4
    // transfers, including the later waves, are all on this MTE2 queue.
    // Inactive owners also owe the activation acquire for this layer.
    if (await_x4) wait_flag_dev(PIPE_MTE2, dsv41_k7::TargetMoeContract::kDraftW13Ffts);
    if (first.expert >= 0) {
        project<false>(args, first, e0, false, count);
        for (int wave = 1; wave < 3; ++wave) {
            const Job next = panel(owner, count, wave);
            if (next.expert < 0) break;
            project<false>(args,next,program.read(next.expert),true,count);
        }
#if DSV41_PROFILE_MODE == 1
        if (count == 5 && args[dsv41_k7::draft::kPipelinePanelHitsArg]) {
            auto* hits = reinterpret_cast<__gm__ uint32_t*>(args[dsv41_k7::draft::kPipelinePanelHitsArg]);
            __builtin_cce_st_dev(1u, hits + owner * 16, 0);
        }
#endif
    }
    // paired() already retired the last scale and operand reads via
    // MTE1->MTE2 #7. w13_cube() retires FIX->M #2. Keep the real
    // cross-bank M->MTE1 edge into HC, independent of vector Free.
    set_flag(PIPE_M,PIPE_MTE1,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k6));
    wait_flag(PIPE_M,PIPE_MTE1,static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k6));
    const down::BurstWeights weights(args,true);
    for (int i=0;i<9 && i<count;++i) weights.fetch(owner,i,i);
    return static_cast<uint32_t>(count);
}

__aicore__ __attribute__((noinline)) static void run_w2_cube(__gm__ int64_t* args, int owner, int count)
{
    if (count <= 0) return;
    const int rows=DraftLaunch(args).data[1];
    mk2_fused::aic_compute_shared_w2_with_prefetch(args+1,owner*N,[&]() __aicore__ {
        const down::BurstWeights weights(args,true);
        for (int i=9;i<12 && i<count;++i) weights.fetch(owner,i,i);
    });
    shared_down(args,owner);
    // Retire W13 Free before the first reuse of credit 1 by W2.
    if (panel(owner,count,0).expert>=0) wait_intra_block(PIPE_FIX,grouped_w13::Free);
    down::run<true>(args, owner, count, rows);
    wait_intra_block(PIPE_FIX, Free);
    if (count > 1) wait_intra_block(PIPE_FIX, Free + 2);
    set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k6));
    wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k6));
    set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k6));
    wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k6));
    set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k6));
    wait_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(dsv41_k7::TargetMoeContract::Events::k6));
}
#endif

template <typename Coefficients = NoDraftCoeff>
__aicore__ __attribute__((noinline)) inline uint32_t run(__gm__ int64_t* args, int owner, int role,
                                                         const Coefficients& coeff = {})
{
    (void)coeff;
#if defined(__DAV_CUBE__)
    const uint32_t active = run_w13_cube(args, owner);
    if (!active) return 0;
    run_w2_cube(args, owner, static_cast<int>(active));
    return active;
#elif defined(__DAV_VEC__)
    const DraftLaunch program(args);
    program.acquire();
    const int count=program.data[0], rows=program.data[1], jobs=program.data[2];
    if (args[dsv41_k7::draft::kW13StripsArg] != 522240 || count <= 0 || count > kDraftRouteEdges || jobs != kDraftRouteEdges ||
        rows < 16 * count || rows > W2BatchRows || rows % 16) {
        write_fault(args, owner, role, -103);
        return 0;
    }
    if (count>12) program.acquire_tail();
    const unsigned begin=program.read(0), end=program.read(count-1);
    const unsigned first_rows=(begin>>14)&63u, first_offset=begin>>20;
    const unsigned last_rows=(end>>14)&63u, last_offset=end>>20;
    const unsigned first_cohort=count>DraftW2Split ? program.read(DraftW2Split)>>20 : static_cast<unsigned>(rows);
    if (first_offset != 0 || first_rows < 16 || first_rows > 48 || first_rows % 16 ||
        last_rows < 16 || last_rows > 48 || last_rows % 16 || last_offset % 16 ||
        last_offset > static_cast<uint32_t>(rows) || last_offset + last_rows != static_cast<uint32_t>(rows) ||
        first_cohort < static_cast<uint32_t>(16 * (count < DraftW2Split ? count : DraftW2Split)) ||
        first_cohort % 16 || first_cohort > static_cast<uint32_t>(rows) ||
        (count > DraftW2Split && first_cohort > last_offset)) {
        write_fault(args, owner, role, -108);
        return 0;
    }
    const Job first = panel(owner, count, 0);
    set_mask_norm();
    set_vector_mask(-1, -1);
    static_assert(LutUb + 1536 <= RestoreTableUb);
    static_assert(RestoreTableUb + kDraftRouteEdges * 2 * Tokens * 4 <= PTO_UBUF_SIZE_BYTES);
    if (role == 1) load_restore_table(args, count);
    int left[2]{};
    if (role == 1 && first.expert >= 0) {
        Lut lut;
        TASSIGN(lut, LutUb);
        using GM = GlobalTensor<uint8_t, TileShape2D<uint8_t, 1, 1536>, BaseShape2D<uint8_t, 1, 1536>>;
        GM src(ptr_of<uint8_t>(args, grouped_w13::Lut));
        TLOAD(lut, src);
        PtoSetWaitFlag<PIPE_MTE2, PIPE_V>();
        for (int wave = 0; wave < 3; ++wave) {
            const Job job = panel(owner, count, wave);
            if (job.expert < 0) break;
            ++left[job.expert >= DraftW2Split];
        }
    }
    for (int cohort = 0; cohort < 2; ++cohort)
        if (!left[cohort]) ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, DraftW2Flag + cohort));
    if (role == 2) {
        // V1 owns only the pre-arrivals and subsequent drains.
        return static_cast<uint32_t>(count);
    }
    if (first.expert >= 0) {
        for (int wave = 0; wave < 3; ++wave) {
            const Job job = panel(owner, count, wave);
            if (job.expert < 0) break;
            const uint32_t cmd=program.read(job.expert);
            grouped_w13::w13_vector(args, job.expert, job.begin, 0, job.width, Sink{cmd, job.width});
            const int cohort = job.expert >= DraftW2Split;
            if (--left[cohort] == 0)
                ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, DraftW2Flag + cohort));
        }
    }
    // Forward both grants on MTE3. Scalar may now consume the private
    // restore table while the other owners finish activation publication.
    wait_flag_dev(PIPE_MTE3, DraftW2Flag);
    set_intra_block(PIPE_MTE3, DraftW2Intra);
    wait_flag_dev(PIPE_MTE3, DraftW2Flag + 1);
    if (count > DraftW2Split) set_intra_block(PIPE_MTE3, DraftW2Intra + 1);
    set_mask_norm();
    set_vector_mask(-1, -1);
    combine<true>(args, owner, count);
    StripePublisher{args}(ptr_of<BF16>(args, Wire) + __builtin_cce_ld_dev(args + WireRow, 0) * Hidden,
                          owner, Tokens, N);
    return static_cast<uint32_t>(count);
#endif
}

}  // namespace track3::moe::draft_direct
