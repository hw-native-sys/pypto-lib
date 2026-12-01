// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include <pto/pto-inst.hpp>
#include "phase2_codec.hpp"

using namespace dsv41;
using namespace pto;

#ifdef __DAV_VEC__
namespace {
constexpr int Hidden = 5120;
constexpr int Rank = 256;
constexpr int ConfidenceStride = 8;
constexpr int HiddenUb = 0;
constexpr int WeightUb = Hidden * sizeof(bfloat16_t);
constexpr int EmbeddingUb = WeightUb + (Hidden + Rank) * sizeof(float);
constexpr int ProductUb = EmbeddingUb + Rank * sizeof(bfloat16_t);
constexpr int PanelUb = ProductUb + Rank * sizeof(float);
constexpr int SumUb = PanelUb + Rank * sizeof(float);
constexpr int ResultUb = SumUb + ConfidenceStride * sizeof(float);

template <typename T, int Width>
using Vec = Tile<TileType::Vec, T, 1, Width>;

template <typename T, int Width>
using Row = GlobalTensor<T, TileShape2D<T, 1, Width>, BaseShape2D<T, 1, Width>>;

__aicore__ inline float compute(
    __gm__ bfloat16_t* hidden, __gm__ bfloat16_t* embedding, __gm__ float* weights)
{
    Vec<bfloat16_t, Hidden> hidden_values;
    Vec<bfloat16_t, Rank> embedding_values, hidden_panel;
    Vec<float, Hidden + Rank> confidence_weights;
    Vec<float, Rank> product, weight_panel, partial;
    TASSIGN(hidden_values, HiddenUb);
    TASSIGN(embedding_values, EmbeddingUb);
    TASSIGN(confidence_weights, WeightUb);
    TASSIGN(product, ProductUb);
    TASSIGN(partial, PanelUb);
    Row<bfloat16_t, Hidden> input(hidden);
    Row<bfloat16_t, Rank> previous(embedding);
    Row<float, Hidden + Rank> coefficients(weights);
    TLOAD(hidden_values, input);
    TLOAD(embedding_values, previous);
    TLOAD(confidence_weights, coefficients);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    TASSIGN(weight_panel, WeightUb + Hidden * sizeof(float));
    TCVT(product, embedding_values, RoundMode::CAST_ROUND);
    TMUL(product, product, weight_panel);
    // Keep the projection panels and the final column sum in the original order.
    for (int col = 0; col < Hidden; col += Rank) {
        TASSIGN(hidden_panel, HiddenUb + col * sizeof(bfloat16_t));
        TASSIGN(weight_panel, WeightUb + col * sizeof(float));
        TCVT(partial, hidden_panel, RoundMode::CAST_ROUND);
        TMUL(partial, partial, weight_panel);
        TADD(product, product, partial);
    }
    Tile<TileType::Vec, float, Rank / ConfidenceStride, ConfidenceStride> columns;
    Vec<float, ConfidenceStride> sums, value;
    TASSIGN(columns, ProductUb);
    TASSIGN(sums, SumUb);
    TASSIGN(value, ResultUb);
    TCOLSUM(sums, columns);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    float total = 0.0f;
    for (int lane = 0; lane < ConfidenceStride; ++lane) {
        total += sums.GetValue(lane);
    }
    TEXPANDS(value, 0.0f);
    TADDS(value, value, -total);
#ifdef DSPARK_RESIDENT_PYPTO_LEAVES
    PtoSetWaitFlag<PIPE_V, PIPE_S>();
    ::pypto_direct::confidence_exp_plus_one(reinterpret_cast<__ubuf__ float *>(value.data()));
    PtoSetWaitFlag<PIPE_V, PIPE_S>();
#else
    TEXP(value, value);
    TADDS(value, value, 1.0f);
#endif
    TRECIP(value, value);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    return value.GetValue(0);
}
}  // namespace
#endif

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
#ifdef __DAV_VEC__
    auto* enabled = phase2_data<int32_t>(args, 3);
    const int step = args[5];
    auto* out = phase2_data<float>(args, 4) + step * ConfidenceStride;
    dcci(enabled, SINGLE_CACHE_LINE);
    float probability = 0.0f;
    if (enabled[0] == 1) {
        probability = compute(phase2_data<bfloat16_t>(args, 0) + step * Hidden,
                              phase2_data<bfloat16_t>(args, 1), phase2_data<float>(args, 2));
    }
    out[0] = probability;
    flush_row(reinterpret_cast<__gm__ uint8_t*>(out), sizeof(float));
#endif
}
