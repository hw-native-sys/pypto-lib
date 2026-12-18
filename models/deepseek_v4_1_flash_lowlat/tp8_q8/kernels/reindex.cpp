// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// Sparse C1A. Each MIX block owns a quarter of one token's pool.
// Reuse the model's BF16 scoring and selection, including its tie order.
#define kernel_entry inline ordinary_index
#include "../../kernels/index_score_topk.cpp"
#undef kernel_entry
#include "core.hpp"

namespace reindex {
using namespace score_core;
using namespace fast;
constexpr int Candidates = 2048, Segment = Candidates / 4;
constexpr int Panel = 64, Panels = Segment / Panel, Rows = 512;
constexpr int Payload = Rows * 64, Group = Payload + Rows * 4;
constexpr int PerWorker = Panels * Group;
static_assert(Panels == 8 && Group == 34816);
static_assert(PerWorker == 4096 * (64 + 4));

#ifdef __DAV_CUBE__
__aicore__ inline void project(args_t a, int token, int worker, int panels) {
    using Query = Tile<TileType::Mat, F4, 32, 128, BLayout::ColMajor, 32, 128, SLayout::RowMajor>;
    using ScaleShape = TileShape2D<S, DYNAMIC, 4, Layout::MX_A_ND>;
    using ScaleStride = BaseShape2D<S, DYNAMIC, 4, Layout::MX_A_ND>;
    using ScaleGrid = GlobalTensor<S, ScaleShape, ScaleStride, Layout::MX_A_ND>;
    using Key = Tile<TileType::Mat, F4, 128, Rows, BLayout::RowMajor, 128, Rows, SLayout::ColMajor>;
    using Codes = Tile<TileType::Mat, S, 4, Rows, BLayout::ColMajor, 4, Rows, SLayout::ColMajor, 32>;
    using Acc = TileAcc<float, 32, Rows>;
    using Output = Vec<bfloat16_t, 32, Rows>;
    if (!panels)
        return;
    Query q;
    QueryScale sq(32);
    TASSIGN(q, 0);
    TASSIGN(sq, 49152);
    GM<F4, 32, 128, 32, 128> query(data<F4>(a, 0) + token * 2048);
    ScaleGrid scale(data<S>(a, 1) + token * 128, ScaleShape(32, 4), ScaleStride(32, 4));
    TLOAD(q, query);
    TLOAD(sq, scale);
    TileLeft<F4, 32, 128> x;
    TileLeftScale<S, 32, 4> sx;
    TASSIGN(x, 0);
    TASSIGN(sx, GetScaleAddr(x.data()));
    order<PIPE_MTE2, PIPE_MTE1>();
    TEXTRACT(x, q, 0, 0);
    TEXTRACT(sx, sq, 0, 0);
    // At layer 24 the two Vector lanes publish one 256-key half
    // apiece. Later layers reuse that data through the graph edge
    // on the shared tensor. Each query still performs every dot product.
    for (int i = 0; i < panels; ++i) {
        int slot = i & 1, id = 2 * slot;
        auto source = data<uint8_t>(a, 14) + worker * PerWorker + i * Group;
        Key key;
        Codes codes;
        TASSIGN(key, (1 + slot) * 65536);
        TASSIGN(codes, (1 + slot) * 65536 + Payload);
        if (i >= 2)
            take<PIPE_MTE1, PIPE_MTE2>(2 + slot);
        if (a[23] == 24) {
            wait_intra_block(PIPE_MTE2, 8 + id);
            wait_intra_block(PIPE_MTE2, 24 + id);
        }
        GM<F4, 128, Rows, 128, Rows, Layout::DN> right_keys(reinterpret_cast<__gm__ F4 *>(source));
        GM<S, 4, Rows, 4, Rows, Layout::MX_B_DN> right_codes(reinterpret_cast<__gm__ S *>(source + Payload));
        TLOAD(key, right_keys);
        TLOAD(codes, right_codes);
        order<PIPE_MTE2, PIPE_MTE1>();
        TileRight<F4, 128, Rows> y;
        TileRightScale<S, 4, Rows> sy;
        TASSIGN(y, slot * Payload);
        TASSIGN(sy, GetScaleAddr(y.data()));
        if (i >= 2)
            take<PIPE_M, PIPE_MTE1>(2 + slot);
        TMOV(y, key);
        TMOV(sy, codes);
        if (i + 2 < panels)
            signal<PIPE_MTE1, PIPE_MTE2>(2 + slot);
        order<PIPE_MTE1, PIPE_M>();
        Acc dots;
        TASSIGN(dots, 0);
        TMATMUL_MX<AccPhase::Final>(dots, x, sx, y, sy);
        if (i + 2 < panels)
            signal<PIPE_M, PIPE_MTE1>(2 + slot);
        if (i >= 2)
            wait_intra_block(PIPE_FIX, 17 + id);
        Output received;
        TASSIGN(received, slot * Payload);
        TMOV<STPhase::Final, Output, Acc, AccToVecMode::SingleModeVec1, ReluPreMode::NormalRelu>(received,
                                                                                                 dots);
        set_intra_block(PIPE_FIX, 16 + id);
    }
    wait_intra_block(PIPE_FIX, 17);
    if (panels > 1)
        wait_intra_block(PIPE_FIX, 19);
}
#else
__aicore__ inline void map_ids(__ubuf__ uint32_t *ids, __ubuf__ uint32_t *table, __ubuf__ uint32_t *physical,
                               int active, int visible, int width, int pages) {
    __VEC_SCOPE__ {
        auto p = pset_b32(PAT_ALL);
        vector_u32 mask, zero;
        vbr(mask, 15u);
        vbr(zero, 0u);
        for (uint16_t j = 0; j < Panels; ++j) {
            vector_u32 block, slot, pos, high, page, valid_count, dest, low;
            MaskReg live, ok;
            vci((vector_s32 &)slot, int32_t(j * Panel), INC_ORDER);
            vlds(block, ids, j * Panel, NORM);
            vcmps_lt(live, slot, uint32_t(active), p);
            vcmps_lt(ok, block, uint32_t((visible + 7) / 8), p);
            pand(live, live, ok, p);
            vshrs(high, block, 4, p, MODE_ZEROING);
            vcmps_lt(ok, high, uint32_t(width), p);
            pand(live, live, ok, p);
            vgather2(page, table, high, live);
            vcmps_lt(ok, page, uint32_t(pages), p);
            pand(live, live, ok, p);
            // Each valid eight-key block has one through eight
            // visible keys. Compute the count before narrowing to u16.
            vector_u32 end, first, span, eight;
            vbr(eight, uint32_t(8));
            vbr(end, uint32_t(visible));
            vshls(first, block, 3, p, MODE_ZEROING);
            vsub(span, end, first, p, MODE_ZEROING);
            vmin(span, span, eight, p, MODE_ZEROING);
            vsel(valid_count, span, zero, live);
            vshls(page, page, 7, p, MODE_ZEROING);
            vand(low, block, mask, p, MODE_ZEROING);
            vshls(low, low, 3, p, MODE_ZEROING);
            vadd(pos, page, low, p, MODE_ZEROING);
            vsel(dest, pos, zero, live);
            vsts(valid_count, ids, j * Panel, NORM_B32, p);
            vsts(dest, physical, j * Panel, NORM_B32, p);
        }
    }
}

// The low halfword of each sanitized count is in [0, 8].
// Expand 16 counts at a time into a mask for 128 consecutive keys.
constexpr int Validity = 114688;
__aicore__ inline void expand_counts(__ubuf__ uint16_t *counts, __ubuf__ uint16_t *flags, uint16_t groups) {
    __VEC_SCOPE__ {
        auto all = pset_b16(PAT_ALL);
        vector_u16 sequence, source, seven, sub, one, zero;
        vci((vector_s16 &)sequence, int16_t(0), INC_ORDER);
        vshrs(source, sequence, (uint16_t)3, all, MODE_ZEROING);
        vshls(source, source, (uint16_t)1, all, MODE_ZEROING);
        vbr(seven, uint16_t(7));
        vbr(one, uint16_t(1));
        vbr(zero, uint16_t(0));
        vand(sub, sequence, seven, all, MODE_ZEROING);
        for (uint16_t part = 0; part < groups; ++part) {
            vector_u16 number, output;
            MaskReg live;
            vgather2(number, counts + part * 32, source, all);
            vcmp_lt(live, sub, number, all);
            vsel(output, one, zero, live);
            vsts(output, flags, part * 128, NORM_B16, all);
        }
    }
}

__aicore__ inline void select(args_t a, int token, int worker, int request, int first, int count, int visible,
                              int panels) {
    const int lane = get_subblockid(), width = int(a[17]);
    // Reuse gather_pool_half's two UB partitions. Each lane now reads
    // its own IDs instead of waiting for its sibling's GM round trip.
    if (!lane && a[23] != 24)
        return;
    const int names = lane ? 134656 : 32768;
    const int table = lane ? 143360 : 73728;
    const int physical = lane ? 82944 : 49152;
    static_assert(143360 + 16384 * 4 < 222208);
    to_ub(names, (bytes)(data<uint32_t>(a, 9) + token * Candidates + first), Segment * 4);
    to_ub(table, (bytes)(data<int32_t>(a, 5) + request * width), width * 4);
    order<PIPE_MTE2, PIPE_V>();
    map_ids(fused::ub<uint32_t>(names), fused::ub<uint32_t>(table), fused::ub<uint32_t>(physical), count,
            visible, width, reinterpret_cast<__gm__ Tensor *>(a[3])->shapes[0]);
    order<PIPE_V, PIPE_S>();
    if (lane) {
        prepare_weights(a, token, 1);
        expand_counts(fused::ub<uint16_t>(names), fused::ub<uint16_t>(Validity), panels * 4);
    }
    for (int i = 0; i < panels; ++i) {
        const int slot = i & 1;
        if (a[23] == 24) {
            auto dst = data<uint8_t>(a, 14) + worker * PerWorker + i * Group;
            fused::gather_pool_half(a, i, dst, slot, i >= 2);
            set_intra_block(PIPE_MTE3, 8 + 2 * slot);
        }
        if (lane) {
            wait_intra_block(PIPE_V, 2 * slot);
            fused::pool_score(fused::ub<bfloat16_t>(slot * Payload), fused::ub<bfloat16_t>(257280),
                              fused::ub<uint16_t>(98304), fused::ub<uint16_t>(251904),
                              fused::ub<uint16_t>(Validity) + i * Rows, i * Rows);
            set_intra_block(PIPE_V, 2 * slot + 1);
        }
    }
    if (a[23] == 24) {
        for (int slot = 0; slot < minimum(panels, 2); ++slot)
            take<PIPE_MTE3, PIPE_MTE2>(4 + slot);
    }
    if (lane) {
        auto keys = fused::ub<uint16_t>(51200);
        auto positions = fused::ub<uint32_t>(52224);
        fused::local_select(keys, positions, fused::ub<uint16_t>(98304), panels * Rows, first * 8,
                            fused::ub<uint16_t>(251904));
        order<PIPE_V, PIPE_MTE3>();
        int offset = (token * 32 + worker) * Rows;
        to_gm((bytes)(data<uint16_t>(a, 12) + offset), 51200, 1, Rows * 2, Rows * 2);
        to_gm((bytes)(data<uint32_t>(a, 13) + offset), 52224, 1, Rows * 4, Rows * 4);
    }
}
#endif
} // namespace reindex

extern "C" __aicore__ void kernel_entry(__gm__ int64_t *a) {
    // A complete identity pool can use the existing dense path.
    // Keep the ordinary sparse schedule for smaller physical capacities.
    if (a[19] >= 0 || a[18] != 8 || get_block_num(a) != 32 || a[17] > 16384 ||
        reinterpret_cast<__gm__ Tensor *>(a[9])->shapes[1] != reindex::Candidates ||
        read(data<int32_t>(a, 8) + 4 * a[16])) {
        ordinary_index(a);
        return;
    }
    using namespace reindex;
    set_atomic_none();
    int worker = get_block_idx(a), token = worker / 4, first = (worker & 3) * Segment;
    int request = read(data<int32_t>(a, 6) + token);
    int count = minimum(Segment, read(data<int32_t>(a, 10) + token) - first);
    if (request < 0 || request >= reinterpret_cast<__gm__ Tensor *>(a[5])->shapes[0]) {
        request = 0;
        count = 0;
    }
    count = count < 0 ? 0 : count;
    int panels = (count + Panel - 1) / Panel;
#ifdef __DAV_CUBE__
    set_ctrl(sbitset0(get_ctrl(), pto::MAD_MODE_BIT));
    project(a, token, worker, panels);
#else
    set_mask_norm();
    set_vector_mask(-1, -1);
    int visible = read(data<int32_t>(a, 7) + token);
    reindex::select(a, token, worker, request, first, count, visible < 0 ? 0 : visible, panels);
#endif
    pipe_barrier(PIPE_ALL);
    SYNCALL<SyncCoreType::AIVOnly>();
#ifdef __DAV_VEC__
    fused::merge_pool(a);
#endif
}
