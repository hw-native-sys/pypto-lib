// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#include "expert_routed_mxfp4_m16.hpp"
#include "routed_panels.hpp"

using namespace dsv41;

namespace {
constexpr int RawBytes = KTile * Panel / 2;
constexpr int ConvertedUb = 4 * RawBytes;
constexpr int OutputWords = M * Panel;
constexpr int InsertMode = 1;
constexpr int RingMode = 2;
constexpr int CubeMode = 3;

#ifdef __DAV_VEC__
using Raw = Tile<TileType::Vec, uint8_t, KTile, Panel / 2>;
using FP4 = Tile<TileType::Vec, float4_e2m1x2_t, KTile, Panel>;
using FP8NZ = Tile<TileType::Vec, F, KTile, Panel, BLayout::ColMajor, KTile, Panel,
                   SLayout::RowMajor, 512, PadValue::Null, CompactMode::RowPlusOne>;

__aicore__ inline void load_panel(Raw& tile, __gm__ uint8_t* input, int item, int slot, bool bypass)
{
    GM<uint8_t, KTile, Panel / 2> in(
        input + item * RawBytes, {KTile, Panel / 2}, {KTile, Panel / 2});
    if (bypass) TLOAD<TLoadL2Hint::NotAllocKeep>(tile, in);
    else TLOAD(tile, in);
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(slot));
}

__aicore__ inline void vector_path(__gm__ int64_t* args)
{
    auto* input = data<uint8_t>(args, 0);
    auto* out = data<float>(args, 4);
    int panels = args[5] * args[6];
    int steps = panels * args[10];
    int aivs = args[7];
    int slots = args[8];
    int mode = args[9];
    int lane = get_subblockid();
    if (lane >= aivs) return;
    int worker = get_block_idx(args) * aivs + lane;
    bool ring = mode >= RingMode;
    Raw raw[4];
    FP4 packed[4];
    for (int slot = 0; slot < slots; ++slot) {
        TASSIGN(raw[slot], slot * RawBytes);
        TASSIGN(packed[slot], slot * RawBytes);
        if (slot < steps) load_panel(raw[slot], input, slot % panels, slot, ring);
    }
    FP8NZ converted;
    TASSIGN(converted, ConvertedUb);
    MatNZ<F, KTile, Panel> l1;
    TASSIGN(l1, FP4Stage + lane * KTile * Panel);
    for (int item = 0; item < steps; ++item) {
        int slot = item % slots;
        auto event = static_cast<event_t>(slot);
        if (ring || item < slots) wait_flag(PIPE_MTE2, PIPE_V, event);
        TCVT(converted, packed[slot], RoundMode::CAST_RINT);
        if (ring && item + slots < steps) {
            set_flag(PIPE_V, PIPE_MTE2, event);
            wait_flag(PIPE_V, PIPE_MTE2, event);
            load_panel(raw[slot], input, (item + slots) % panels, slot, true);
        }
        if (mode >= InsertMode) {
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
            if (mode == CubeMode && item != 0) wait_intra_block(PIPE_MTE3, WeightFree);
            TINSERT(l1, converted, 0, 0);
            if (mode == CubeMode) set_intra_block(PIPE_MTE3, WeightReady);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
        }
    }
    if (mode == CubeMode) {
        wait_intra_block(PIPE_MTE3, WeightFree);
    } else {
        pipe_barrier(PIPE_ALL);
        Tile<TileType::Vec, uint8_t, 1, 32> bits;
        TASSIGN(bits, ConvertedUb);
        float marker = static_cast<float>(bits.GetValue(0));
        auto* marker_dst = out + worker * OutputWords;
        *marker_dst = marker;
        dcci(marker_dst, SINGLE_CACHE_LINE);
    }
}
#endif

#ifdef __DAV_CUBE__
__aicore__ inline void cube_path(__gm__ int64_t* args)
{
    auto* a = data<F>(args, 1);
    auto* a_codes = data<S>(args, 2);
    auto* b_codes = data<S>(args, 3);
    auto* out = data<float>(args, 4);
    int n_panels = args[5] * args[10];
    int k_panels = args[6];
    int lanes = args[7];
    MatNZ<F, M, KTile> am;
    MatAS<KTile> as;
    MatBS<Panel> bs;
    MatNZ<F, KTile, Panel> bm;
    Acc<Panel> acc[2];
    TASSIGN(am, AData);
    TASSIGN(as, AScale);
    TASSIGN(bs, BScale);
    TASSIGN(acc[0], 0);
    TASSIGN(acc[1], OutputWords * sizeof(float));
    load_activation(am, as, a, a_codes, KTile, 0);
    load_weight_scales<Panel>(bs, b_codes, KTile, Panel, 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    for (int col = 0; col < n_panels; ++col) {
        for (int k = 0; k < k_panels; ++k) {
            for (int lane = 0; lane < lanes; ++lane) {
                TASSIGN(bm, FP4Stage + lane * KTile * Panel);
                int event = lane * LaneEventOffset;
                wait_intra_block(PIPE_MTE1, WeightReady + event);
                accumulate<Panel>(acc[lane], am, as, bm, bs, k == 0);
                set_intra_block(PIPE_MTE1, WeightFree + event);
            }
        }
    }
    for (int lane = 0; lane < lanes; ++lane) {
        auto* dst = out + (get_block_idx(args) * lanes + lane) * OutputWords;
        store_acc<float, Panel>(acc[lane], dst, Panel);
    }
}
#endif
constexpr int PackedStreamMode = 4;
constexpr int StreamN = 256;

__aicore__ inline void expert_stream(__gm__ int64_t* args)
{
    const int panels = args[5], k = args[6] * StreamK, repeats = args[10];
#ifdef __DAV_CUBE__
    auto* a = data<F>(args, 1);
    auto* as = data<S>(args, 2);
    auto* bs = data<S>(args, 3);
    auto* out = data<float>(args, 4) + get_block_idx(args) * M * StreamN;
    Acc<StreamN> acc;
    TASSIGN(acc, 0);
    const int steps = stream_steps(k);
    for (int panel = 0; panel < panels * repeats; ++panel) {
        // Reuse invariant operands and keep the conversion ring live between panels.
        const bool reuse = panel != 0;
        stream_projection_acc<StreamN>(acc, a, as, bs, k, StreamN, 0, reuse, reuse,
                                       panel * steps, panel + 1 == panels * repeats);
    }
    // The benchmark exposes the final panel for each cluster.
    store_acc<float, StreamN>(acc, out, StreamN);
#elif defined(__DAV_VEC__)
    auto* packed = data<uint8_t>(args, 0);
    stream_weight<StreamN>(packed, k, panels, repeats);
#endif
}
}  // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
    if (args[9] == PackedStreamMode) {
        expert_stream(args);
        return;
    }
#ifdef __DAV_CUBE__
    if (args[9] == CubeMode) cube_path(args);
#elif defined(__DAV_VEC__)
    vector_path(args);
#endif
}
