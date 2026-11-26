// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include "activation_mxfp8_m16.hpp"
#include "expert_routed_mxfp4_m16.hpp"

using namespace dsv41;

namespace {
constexpr int InputK = 64;
constexpr int Inter = 320;
constexpr int InterValid = 288;
constexpr int OutputN = 128;
constexpr int HiddenData = 65536;
constexpr int HiddenScales = HiddenData + M * Inter;
constexpr int GateUb = 0;
constexpr int UpUb = 2048;
constexpr int GateReady = 2;
constexpr int UpReady = 3;
constexpr int HiddenReady = 4;

#ifdef __DAV_CUBE__
using PanelBF16 = Tile<TileType::Vec, bfloat16_t, M, Panel>;

__aicore__ inline void deliver(Acc<Panel>* acc, int col, int ub, int event)
{
    PanelBF16 dst;
    TASSIGN(dst, ub);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    TINSERT<PanelBF16, Acc<Panel>, AccToVecMode::SingleModeVec0>(dst, acc[0], 0, 0);
    set_intra_block(PIPE_FIX, event);
    if (col + Panel < Inter) {
        TINSERT<PanelBF16, Acc<Panel>, AccToVecMode::SingleModeVec1>(dst, acc[1], 0, 0);
        set_intra_block(PIPE_FIX, event + LaneEventOffset);
    }
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
}

struct LoadL1Hidden {
    __aicore__ inline void release() {}
    __aicore__ inline void operator()(MatNZ<F, M, KTile>& a, MatAS<KTile>& s, int offset)
    {
        TASSIGN(a, HiddenData + offset * M);
        TASSIGN(s, HiddenScales + offset / Group * M);
    }
};

__aicore__ inline void cube(__gm__ int64_t* args)
{
    LoadGMActivation load{data<F>(args, 0), data<S>(args, 1), InputK};
    auto* w1_scale = data<S>(args, 3);
    auto* w3_scale = data<S>(args, 5);
    auto* w2_scale = data<S>(args, 7);
    auto* output = data<float>(args, 9);
    Acc<Panel> acc[Lanes];
    TASSIGN(acc[0], 0);
    TASSIGN(acc[1], M * Panel * sizeof(float));
    for (int col = 0; col < Inter; col += Lanes * Panel) {
        project_fp4(acc, w1_scale, InputK, Inter, col, load);
        deliver(acc, col, GateUb, GateReady);
        project_fp4(acc, w3_scale, InputK, Inter, col, load);
        deliver(acc, col, UpUb, UpReady);
        wait_intra_block(PIPE_MTE1, HiddenReady);
        if (col + Panel < Inter) wait_intra_block(PIPE_MTE1, HiddenReady + LaneEventOffset);
    }
    LoadL1Hidden hidden;
    project_fp4(acc, w2_scale, Inter, OutputN, 0, hidden);
    for (int lane = 0; lane < Lanes; ++lane) {
        store_acc<float, Panel>(acc[lane], output + lane * Panel, OutputN);
    }
}
#endif

#ifdef __DAV_VEC__
__aicore__ inline void vec(__gm__ int64_t* args)
{
    auto* w1 = data<uint8_t>(args, 2);
    auto* w3 = data<uint8_t>(args, 4);
    auto* w2 = data<uint8_t>(args, 6);
    auto* weights = data<float>(args, 8);
    int rows = args[10];
    int lane = get_subblockid();
    Vec64<bfloat16_t> gate, up;
    Vec64<F> quant;
    Vec64<int8_t> raw;
    ScalePair codes;
    Tile<TileType::Vec, float, 1, M> route;
    using NZ = Tile<TileType::Vec, int8_t, M, Panel, BLayout::ColMajor, M, Panel,
                    SLayout::RowMajor, 512, PadValue::Null, CompactMode::RowPlusOne>;
    NZ nz;
    MatNZ<int8_t, M, Inter> hidden;
    Tile<TileType::Mat, int8_t, 1, M * Inter / Group> scale;
    TASSIGN(gate, GateUb);
    TASSIGN(up, UpUb);
    TASSIGN(quant, 4096);
    TASSIGN(raw, 4096);
    TASSIGN(codes, 5120);
    TASSIGN(route, 5184);
    TASSIGN(nz, 5376);
    TASSIGN(hidden, HiddenData);
    TASSIGN(scale, HiddenScales);
    Tile<TileType::Vec, int8_t, 1, M * Groups> code_alias;
    TASSIGN(code_alias, 5120);
    GlobalTensor<float, Shape<1, 1, 1, 1, M>, pto::Stride<1, 1, 1, 1, 1>> route_gm(weights);
    TLOAD(route, route_gm);
    pipe_barrier(PIPE_ALL);
    for (int col = 0; col < Inter; col += Lanes * Panel) {
        int panel = col + lane * Panel;
        if (panel >= Inter) {
            prefetch_fp4_first(w2, OutputN, lane * Panel);
            continue;
        }
        produce_fp4(w1, InputK, Inter, col);
        wait_intra_block(PIPE_V, GateReady);
        produce_fp4(w3, InputK, Inter, col);
        wait_intra_block(PIPE_V, UpReady);
        if (col + Lanes * Panel >= Inter) prefetch_fp4_first(w2, OutputN, lane * Panel);
        int valid = InterValid - panel;
        if (valid > Panel) valid = Panel;
        quantize_panel<true, true>(quant.data(), codes.data(), gate.data(), up.data(), route.data(), rows, valid);
        TMOV(nz, raw);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        TINSERT(hidden, nz, 0, panel);
        TINSERT(scale, code_alias, 0, panel / Group * M);
        set_intra_block(PIPE_MTE3, HiddenReady);
        pipe_barrier(PIPE_ALL);
    }
    produce_fp4(w2, Inter, OutputN, 0, true);
}
#endif
}  // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
#ifdef __DAV_CUBE__
    cube(args);
#elif defined(__DAV_VEC__)
    vec(args);
#endif
}
