// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

#include "reuse_output_vf.hpp"
constexpr int NUM_BASE = 80 * 1024;
constexpr int MAX_BASE = NUM_BASE + Splits * 512 * sizeof(float);
constexpr int COS_BASE = MAX_BASE + Splits * Record * sizeof(float);
constexpr int SIN_BASE = COS_BASE + 32 * sizeof(float);
constexpr int SINK_BASE = SIN_BASE + 32 * sizeof(float);
constexpr int PACK_BASE = SINK_BASE + 256;
constexpr int EXP_BASE = PACK_BASE + 512;
constexpr int JointFactors = 16384;
static_assert(EXP_BASE + 64 <= gather::SCORE_UB);
__aicore__ inline void merge(Args args, int item) {
    using Sink = Vec<float, 1, 8>;
    using Trig = Vec<float, 1, 32>;
    using Factors = Vec<float, 2, 64>;
    using Stats = Vec<float, Splits, Record>;
    using Values = Vec<float, Splits, 512>;
    const int row = item / 8, head = item % 8;
    auto *values = data<float>(args, PARTS) + row * Splits * SplitStride + head * 512;
    auto *stats = data<float>(args, SPLIT_STATS) + row * Splits * Record;
    Factors factors;
    Stats summary;
    Values parts;
    Sink sink;
    Trig cosine, sine;
    TASSIGN(factors, JointFactors);
    load_vec<float, 1, 8>(sink, SINK_BASE, data<float>(args, SINK));
    load_vec<float, 1, 32>(cosine, COS_BASE, data<float>(args, COSINE) + row * 32);
    load_vec<float, 1, 32>(sine, SIN_BASE, data<float>(args, SINE) + row * 32);

    // The four compressed FIX writes can retire independently of
    // the second PV on the eight window owners.
    Vec<float, 4, 512> compressed;
    Vec<float, 1, 512> window;
    TASSIGN(parts, NUM_BASE);
    wait_flag_dev(PIPE_MTE2, JointStats);
    load_vec<float, Splits, Record>(summary, MAX_BASE, stats);
    loaded();
    wait_intra_block(PIPE_MTE2, CompressedReady);
    load_vec<float, 4, 512, SplitStride>(compressed, NUM_BASE + 2048, values + SplitStride);
    wait_intra_block(PIPE_MTE2, (head & 1) ? PartsV1 : PartsReady);
    load_vec<float, 1, 512>(window, NUM_BASE, values);
    jointFactors<Stats, Sink, Factors>(summary.data(), sink.data(), factors.data(), head);
    loaded();
    Vec<int8_t, 1, 512> packed;
    Vec<uint8_t, 1, 64> codes;
    TASSIGN(packed, PACK_BASE);
    TASSIGN(codes, EXP_BASE);
    TEXPANDS(codes, uint8_t{0});
    const auto saved = get_ctrl();
    split_attention::set_ctrl_safe(static_cast<uint64_t>(1) << 50);
    reduce_head<Factors, Values, Trig, decltype(packed), decltype(codes)>(
        factors.data(), parts.data(), cosine.data(), sine.data(), packed.data(), codes.data());
    split_attention::set_ctrl_safe(saved);
    computed();
#ifdef MLA_PACKED_REUSE
    static_assert(EXP_BASE == PACK_BASE + 512);
    post_line<Delivery::HCopies, Delivery::HStride, Delivery::HRow>(args, Delivery::Head, item, PACK_BASE);
#else
    store_vec<int8_t, 1, 512>(data<int8_t>(args, PAYLOAD) + item * 512, packed);
    store_vec<uint8_t, 1, 64>(data<uint8_t>(args, SPLIT_OA_SCALES) + (head * 8 + row) * 64, codes);
#endif
}

#ifndef MLA_PACKED_REUSE
// O-A and Q-B use the same one-shot C2V channel at different times.
// The latent is packed in PyPTO's 32-byte ZZ scale records.
__aicore__ inline void quantize_oa(Args args, int tile, uint64_t active) {
    LocalPipe<8> pipe(nullptr, 0, 0);
    Vec<float, 8, 64> acc;
    TPOP<LocalPipe<8>, decltype(acc), ONE>(pipe, acc);
    Vec<int8_t, 16, 64> packed;
    Vec<uint8_t, 1, 32> codes;
    TASSIGN(packed, 32768);
    TASSIGN(codes, 34816);
    split_attention::set_ctrl_safe(uint64_t{1} << 50);
    split_attention::encodeOcp8x64_vf<decltype(acc), decltype(packed), decltype(codes)>(
        acc.data(), packed.data(), codes.data());
    split_attention::set_ctrl_safe(active);
    TFREE<LocalPipe<8>, ONE>(pipe);
    computed();
    store_vec<int8_t, 16, 64, 1024>(data<int8_t>(args, QUANT) + tile * 64, packed);
    store_vec<uint8_t, 1, 32>(data<uint8_t>(args, SCALES_B) + tile * 32, codes);
    set_intra_block(PIPE_MTE3, LatentReady);
}
#endif
