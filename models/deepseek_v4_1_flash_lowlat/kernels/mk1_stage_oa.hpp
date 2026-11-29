// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once
#include "mk1_stage_args.hpp"
#include "activation_mxfp8_m16.hpp"

namespace mk1_stage_oa {
using namespace ::dsv41;



using namespace dsv41;

using BfPanel = Tile<TileType::Vec, bfloat16_t, M, KTile>;
using FpPanel = Tile<TileType::Vec, float, M, KTile>;

#ifdef __DAV_CUBE__
__aicore__ inline void prefetch_weights(mk1::StageArgs args, int col)
{
    constexpr int K = NarrowProjectionK;
    constexpr int N = 1024;
    constexpr int Width = 4096;
    auto* weight = mk1::data<F>(args, 2);
    auto* scales = mk1::data<S>(args, 3);
    ProjectionStage<KTile, K, 0, ProjectionSlot> stage;
    using Weights = GM<F, K, KTile, Layout::NZ>;
    using Scales = GM<S, K / Group, KTile, Layout::MX_B_NN>;
    for (int slot = 0; slot < 4; ++slot) {
        const int offset = slot * K;
        stage.bind(slot);
        Weights w(weight + col * Width + offset * 32, {K, KTile}, {Width, N});
        Scales sw(scales + col * (Width / Group) + offset / Group * 16,
                  {K / Group, KTile}, {Width / Group, N});
        TLOAD<TLoadL2Hint::NotAllocKeep>(stage.weight, w);
        TLOAD(stage.weight_scale, sw);
    }
}

__aicore__ inline void project_split(
    Acc<KTile>& low, Acc<KTile>& high, __gm__ F* a, __gm__ S* as, __gm__ F* b, __gm__ S* bs,
    int k, int n, int col)
{
    constexpr int StageK = NarrowProjectionK;
    if (k == 4 * StageK) {
        ProjectionStage<KTile, StageK, 0, ProjectionSlot> stage;
        MxCubePipeline cube;
        cube.start();
        for (int slot = 0; slot < 4; ++slot) {
            const int offset = slot * StageK;
            stage.bind(slot);
            using Payload = GM<F, M, StageK>;
            using Scales = GM<S, M, StageK / Group, Layout::MX_A_ZZ>;
            Payload x(a + offset, {M, StageK}, {M, k});
            Scales sx(as + offset / Group * M, {M, StageK / Group}, {M, k / Group});
            TLOAD(stage.activation, x);
            TLOAD(stage.activation_scale, sx);
            set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
        }
        stage.compute(low, cube, 0);
        stage.compute(low, cube, 1);
        cube.step = 0;
        stage.compute(high, cube, 2);
        stage.compute(high, cube, 3);
        cube.drain();
    } else {
        const int half = k / (2 * KTile) * KTile;
        project_fp8_acc(low, a, as, b, bs, k, n, col, 0, half);
        project_fp8_acc(high, a, as, b, bs, k, n, col, half, k);
    }
}
#endif

#ifdef __DAV_VEC__
__tf__ __aicore__ inline void finish_split_panel(
    FpPanel::TileDType __in__ low_arg, FpPanel::TileDType __in__ high_arg,
    Vec64<F>::TileDType __out__ payload_arg, ScalePair::TileDType __out__ codes_arg, uint16_t rows)
{
    auto* low = (__ubuf__ float*)__cce_get_tile_ptr(low_arg);
    auto* high = (__ubuf__ float*)__cce_get_tile_ptr(high_arg);
    auto* payload = (__ubuf__ uint8_t*)__cce_get_tile_ptr(payload_arg);
    auto* codes = (__ubuf__ uint16_t*)__cce_get_tile_ptr(codes_arg);
    __VEC_SCOPE__ {
        const MaskReg full = pset_b32(PAT_ALL);
        const MaskReg lower = pset_b32(PAT_VL32);
        const MaskReg one = pset_b16(PAT_VL1);
        MaskReg upper;
        pnot(upper, lower, full);
        RegTensor<int32_t> ceiling;
        vbr(ceiling, 254);
        for (uint16_t row = 0; row < rows; ++row) {
            RegTensor<float> value;
            RegTensor<int32_t> exponent;
            vbr(value, 0.0f);
            vbr(exponent, ScaleOne);
            if (row < rows) {
                RegTensor<float> extra, magnitude, lo, hi, maximum;
                RegTensor<bfloat16_t> rounded;
                vlds(value, low, row * KTile, NORM);
                vlds(extra, high, row * KTile, NORM);
                vadd(value, value, extra, full, MODE_ZEROING);
                vcvt(rounded, value, full, ROUND_R, RS_DISABLE, PART_EVEN);
                vcvt(value, rounded, full, PART_EVEN);
                vabs(magnitude, value, full);
                vcmax(lo, magnitude, lower);
                vcmax(hi, magnitude, upper);
                vdup(lo, lo, full, POS_LOWEST, MODE_ZEROING);
                vdup(hi, hi, full, POS_LOWEST, MODE_ZEROING);
                vsel(maximum, lo, hi, lower);
                RegTensor<float> scale_input;
                vmaxs(scale_input, maximum, 1.0e-4f, full, MODE_ZEROING);
                vmuls(scale_input, scale_input, 1.0f / 448.0f, full, MODE_ZEROING);
                vadds(exponent, (RegTensor<int32_t>&)scale_input, 8388607, full, MODE_ZEROING);
                vshrs(exponent, exponent, 23, full, MODE_ZEROING);
                RegTensor<int32_t> reciprocal;
                vsub(reciprocal, ceiling, exponent, full);
                vshls(reciprocal, reciprocal, 23, full);
                MaskReg positive;
                vcmps_gt(positive, exponent, 0, full);
                vmul(value, value, (RegTensor<float>&)reciprocal, positive, MODE_ZEROING);
                vmaxs(value, value, -448.0f, full, MODE_ZEROING);
                vmins(value, value, 448.0f, full, MODE_ZEROING);
            }
            vector_f8e4m3 fp8;
            vcvt(fp8, value, full, ROUND_R, RS_ENABLE, PART_P0);
            vsts((vector_u8&)fp8, payload, row * KTile, PK4_B32, full);
            RegTensor<uint32_t> first, second;
            vdup(first, (RegTensor<uint32_t>&)exponent, full, POS_LOWEST, MODE_ZEROING);
            vdup(second, (RegTensor<uint32_t>&)exponent, full, POS_HIGHEST, MODE_ZEROING);
            vshls(second, second, 8u, full, MODE_ZEROING);
            vor(first, first, second, full);
            vsts((RegTensor<uint16_t>&)first, codes, row, ONEPT_B16, one);
        }
    }
}
#endif

template <bool PublishAtJoin = false>
__aicore__ inline void run(mk1::StageArgs args)
{
    constexpr int LowUb = 2048;
    constexpr int HighUb = LowUb + M * KTile * sizeof(float);
    constexpr int PayloadUb = HighUb + M * KTile * sizeof(float);
    constexpr int CodeUb = PayloadUb + M * KTile;
    constexpr int Ready = 0;
    constexpr int Done = 1;
    const int k = args[7], n = args[8], groups = args[9];
    const int panels = n / KTile;
    const int workers = get_block_num(args);
    for (int item = get_block_idx(args); item < groups * panels; item += workers) {
        const int group = item / panels;
        const int col = (item % panels) * KTile;
#ifdef __DAV_CUBE__
        auto* a = mk1::data<F>(args, 0) + group * M * k;
        auto* as = mk1::data<S>(args, 1) + group * M * k / Group;
        auto* b = mk1::data<F>(args, 2) + group * k * n;
        auto* bs = mk1::data<S>(args, 3) + group * k * n / Group;
        Acc<KTile> low;
        TASSIGN(low, 0);
        if (groups == 1) {
            Acc<KTile> high;
            TASSIGN(high, M * KTile * sizeof(float));
            project_split(low, high, a, as, b, bs, k, n, col);
            FpPanel low_vec, high_vec;
            TASSIGN(low_vec, LowUb);
            TASSIGN(high_vec, HighUb);
            set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
            wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
            TINSERT<FpPanel, Acc<KTile>, AccToVecMode::SingleModeVec0>(low_vec, low, 0, 0);
            TINSERT<FpPanel, Acc<KTile>, AccToVecMode::SingleModeVec0>(high_vec, high, 0, 0);
        } else {
            project_fp8_acc(low, a, as, b, bs, k, n, col);
            BfPanel bf;
            TASSIGN(bf, 0);
            set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
            wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
            TINSERT<BfPanel, Acc<KTile>, AccToVecMode::SingleModeVec0>(bf, low, 0, 0);
        }
        set_intra_block(PIPE_FIX, Ready);
        if constexpr (!PublishAtJoin) wait_intra_block(PIPE_FIX, Done);
#elif defined(__DAV_VEC__)
        auto* counts = mk1::data<int32_t>(args, 4);
        dcci(counts, SINGLE_CACHE_LINE);
        const int rows = counts[0] < M ? counts[0] : M;
        BfPanel bf;
        Vec64<F> fp;
        Vec64<uint8_t> zero_payload;
        ScalePair code;
        Tile<TileType::Vec, float, 1, M> weights;
        TASSIGN(bf, 0);
        TASSIGN(fp, PayloadUb);
        TASSIGN(zero_payload, PayloadUb);
        TASSIGN(code, CodeUb);
        TASSIGN(weights, CodeUb + 32);
        TEXPANDS(zero_payload, static_cast<uint8_t>(0));
        TEXPANDS(code, static_cast<uint8_t>(ScaleOne));
        wait_intra_block(PIPE_V, Ready);
        if (groups == 1) {
            FpPanel low_vec, high_vec;
            TASSIGN(low_vec, LowUb);
            TASSIGN(high_vec, HighUb);
            finish_split_panel(low_vec.data(), high_vec.data(), fp.data(), code.data(), rows);
        } else {
            quantize_panel<false, true>(
                fp.data(), code.data(), bf.data(), bf.data(), weights.data(), rows, KTile);
        }
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        const int offset = group * n + col;
        using Out = GM<F, M, KTile>;
        Out output(mk1::data<F>(args, 5) + offset, typename Out::Shape(M, KTile), typename Out::Stride(M, groups * n));
        GM<uint8_t, 1, M * Groups> scales(mk1::data<uint8_t>(args, 6) + offset / Group * M);
        TSTORE(output, fp);
        TSTORE(scales, code);
        if constexpr (!PublishAtJoin) set_intra_block(PIPE_MTE3, Done);
#endif
        if (item + workers < groups * panels) pipe_barrier(PIPE_ALL);
    }
    if constexpr (!PublishAtJoin) pipe_barrier(PIPE_ALL);
}

}
