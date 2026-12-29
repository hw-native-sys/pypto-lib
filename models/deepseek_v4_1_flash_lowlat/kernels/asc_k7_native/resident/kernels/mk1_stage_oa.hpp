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
template <bool PackedRight = false, bool EarlyWeights = false>
__aicore__ inline void prefetch_weights(mk1::StageArgs args, int col)
{
    constexpr int K = NarrowProjectionK;
    constexpr int N = 1024;
    constexpr int Width = 4096;
    auto* weight = mk1::data<F>(args, 2);
    auto* scales = mk1::data<S>(args, 3);
    ProjectionStage<KTile, K, 0, ProjectionSlot, PackedRight> stage;
    using Scales = GM<S, K / Group, KTile, Layout::MX_B_NN>;
#pragma clang loop unroll(disable)
    for (int slot = 0; slot < 4; ++slot) {
        const int offset = slot * K;
        if constexpr (EarlyWeights) {
            const int address = mk1::early_o::oa_weight(slot);
            stage.bind_weight(address);
            TASSIGN(stage.weight_scale, address + mk1::early_o::OaWeightBytes);
        } else {
            stage.bind(slot);
        }
        Scales sw(scales + col * (Width / Group) + offset / Group * 16,
                  {K / Group, KTile}, {Width / Group, N});
        stage.load_weight(weight + col * Width, Width, N, offset);
        TLOAD(stage.weight_scale, sw);
    }
}

__aicore__ inline void load_head_scale_rows(__gm__ S *rows, int slot, int scale_base)
{
    constexpr int Head = 512;
    constexpr int RowBytes = 32;
    using Shape = pto::Shape<1, 1, M, Head / Group / 2, 2>;
    using Stride = pto::Stride<M * RowBytes, M * RowBytes, RowBytes, 2, 1>;
    using Source = GlobalTensor<S, Shape, Stride, Layout::MX_A_ND>;
    static_assert(2 * Head == NarrowProjectionK);
    for (int half = 0; half < 2; ++half) {
        MatAS<Head> destination;
        TASSIGN(destination, scale_base + half * M * Head / Group);
        Source source(rows + (2 * slot + half) * M * RowBytes);
        TLOAD(destination, source);
    }
}

template <bool PackedRight = false, bool DirectScaleRows = false, bool StreamMerge = false, bool EarlyWeights = false, bool FourActivations = false, bool FixedK4096 = false>
__aicore__ inline void project_split(
    Acc<KTile>& low, Acc<KTile>& high, __gm__ F* a, __gm__ S* as, __gm__ F* b, __gm__ S* bs,
    int k, int n, int col, __gm__ S *scale_rows = nullptr)
{
    constexpr int StageK = NarrowProjectionK;
    if (FixedK4096 || k == 4 * StageK) {
        ProjectionStage<KTile, StageK, 0, ProjectionSlot, PackedRight> stage;
        MxCubePipeline cube;
        cube.start();
        auto bind = [&](int slot) __aicore__ {
            int scale_base = slot * ProjectionSlot + decltype(stage)::AScaleOffset;
            if constexpr (EarlyWeights) {
                static_assert(StreamMerge);
                constexpr int ExtraBase = 42 * 1024;
                static_assert(ExtraBase >= mk1::early_o::ObBlockBytes);
                static_assert(ExtraBase + 2 * mk1::early_o::ActivationPitch <= mk1::early_o::OaBase);
                const int operand = FourActivations && slot >= 2
                    ? ExtraBase + (slot - 2) * mk1::early_o::ActivationPitch
                    : mk1::early_o::activation(slot);
                const int weight = mk1::early_o::oa_weight(slot);
                scale_base = operand + decltype(stage)::AScaleOffset;
                TASSIGN(stage.activation, operand);
                TASSIGN(stage.activation_scale, scale_base);
                stage.bind_weight(weight);
                TASSIGN(stage.weight_scale, weight + mk1::early_o::OaWeightBytes);
            } else {
                stage.bind(slot);
            }
            return scale_base;
        };
        auto compute = [&](int slot) __aicore__ {
            if (slot == 2) cube.step = 0;
            auto& accum = slot < 2 ? low : high;
            if constexpr (EarlyWeights) {
                bind(slot);
                wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
                for (int inner = 0; inner < StageK; inner += 512)
                    cube.multiply<KTile, StageK, 512>(accum, stage.activation, stage.activation_scale,
                        stage.weight, stage.weight_scale, inner, inner);
            } else {
                stage.compute(accum, cube, slot);
            }
        };
        for (int slot = 0; slot < 4; ++slot) {
            const int offset = slot * StageK;
            if constexpr (EarlyWeights && !FourActivations) {
                if (slot >= 2) PtoSetWaitFlag<PIPE_MTE1, PIPE_MTE2>();
            }
            const int scale_base = bind(slot);
            using Payload = GM<F, M, StageK>;
            using Scales = GM<S, M, StageK / Group, Layout::MX_A_ZZ>;
            Payload x(a + offset, {M, StageK}, {M, k});
            Scales sx(as + offset / Group * M, {M, StageK / Group}, {M, k / Group});
            if constexpr (StreamMerge) wait_flag_dev(PIPE_MTE2, mk1::MergePayloadFlag + slot);
            TLOAD(stage.activation, x);
            if constexpr (DirectScaleRows) load_head_scale_rows(scale_rows, slot, scale_base);
            else TLOAD(stage.activation_scale, sx);
            set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
            if constexpr (StreamMerge && !FourActivations) compute(slot);
        }
        if constexpr (FourActivations) {
            static_assert(EarlyWeights);
            for (int slot = 0; slot < 4; ++slot) compute(slot);
        }
        if constexpr (!StreamMerge) {
            stage.compute(low, cube, 0);
            stage.compute(low, cube, 1);
            cube.step = 0;
            stage.compute(high, cube, 2);
            stage.compute(high, cube, 3);
        }
        cube.drain();
    } else if constexpr (!FixedK4096) {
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

template <bool PublishAtJoin = false, bool PackedRight = false, bool DirectScaleRows = false,
          bool StreamMerge = false, bool EarlyWeights = false, bool FourActivations = false,
          bool FixedTargetOa = false>
__aicore__ inline void run(mk1::StageArgs args)
{
    constexpr int LowUb = 2048;
    constexpr int HighUb = LowUb + M * KTile * sizeof(float);
    constexpr int PayloadUb = HighUb + M * KTile * sizeof(float);
    constexpr int CodeUb = PayloadUb + M * KTile;
    constexpr int Ready = 0;
    constexpr int Done = 1;
    const int k = FixedTargetOa ? 4096 : static_cast<int>(args[7]);
    const int n = FixedTargetOa ? 1024 : static_cast<int>(args[8]);
    const int groups = FixedTargetOa ? 1 : static_cast<int>(args[9]);
    const int panels = n / KTile;
    const int workers = get_block_num(args);
    for (int item = get_block_idx(args); item < groups * panels; item += workers) {
        const int group = FixedTargetOa ? 0 : (item / panels);
        const int col = (FixedTargetOa ? item : (item % panels)) * KTile;
#ifdef __DAV_CUBE__
        auto* a = mk1::data<F>(args, 0) + group * M * k;
        auto* as = mk1::data<S>(args, 1) + group * M * k / Group;
        auto* b = mk1::data<F>(args, 2) + group * k * n;
        auto* bs = mk1::data<S>(args, 3) + group * k * n / Group;
        Acc<KTile> low;
        TASSIGN(low, 0);
        if (FixedTargetOa || groups == 1) {
            Acc<KTile> high;
            TASSIGN(high, M * KTile * sizeof(float));
            auto* row_scales = DirectScaleRows ? reinterpret_cast<__gm__ S *>(args[10]) : nullptr;
            project_split<PackedRight, DirectScaleRows, StreamMerge, EarlyWeights, FourActivations, FixedTargetOa>(low, high, a, as, b, bs, k, n, col, row_scales);
            FpPanel low_vec, high_vec;
            TASSIGN(low_vec, LowUb);
            TASSIGN(high_vec, HighUb);
            set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
            wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
            TINSERT<FpPanel, Acc<KTile>, AccToVecMode::SingleModeVec0>(low_vec, low, 0, 0);
            TINSERT<FpPanel, Acc<KTile>, AccToVecMode::SingleModeVec0>(high_vec, high, 0, 0);
        } else if constexpr (!FixedTargetOa) {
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
