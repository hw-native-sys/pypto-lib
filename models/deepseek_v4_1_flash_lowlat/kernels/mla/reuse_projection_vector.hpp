// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

// Projection lanes with PyPTO INT64 page slots, RMS eps=1e-6 and
// OCP E4M3 on the Q-B input. The window cache uses its own FP8 codec.
#include "reuse_qkv_vf.hpp"
// V1 gain and exponent padding have no dependency on RawLocal. The
// payload's MTE2 -> V edge also covers this earlier read on the same pipe.
__aicore__ inline void preload_norm(Args args) {
    Vec<BF, 1, 1280> gain;
    Vec<uint8_t, 1, 64> codes;
    static_assert(14592 + 64 < gather::RAW_UB);
    load_vec<BF, 1, 1280>(gain, 10752, data<BF>(args, Q_NORM));
    TASSIGN(codes, 14592);
    TEXPANDS(codes, uint8_t{0});
}

__aicore__ inline void query_norm_quant(Args args, int row) {
    Vec<BF, 1, 1280> x, gain;
    Vec<int8_t, 1, 1280> packed;
    Vec<uint8_t, 1, 64> codes;
    load_vec<BF, 1, 1280>(x, 8192, data<BF>(args, Q_PROJ) + row * 1280);
    TASSIGN(gain, 10752);
    TASSIGN(packed, 13312);
    TASSIGN(codes, 14592);
    loaded();
    const auto saved = get_ctrl();
    split_attention::set_ctrl_safe(uint64_t{1} << 50);
    queryRowOcpVF<decltype(x), decltype(packed), decltype(codes)>(x.data(), gain.data(), packed.data(), codes.data());
    split_attention::set_ctrl_safe(saved);
    computed();
#ifdef MLA_PACKED_REUSE
    post_line<Delivery::QCopies, Delivery::QStride, Delivery::QRow>(args, Delivery::Query, row, 13312);
#else
    store_vec<int8_t, 1, 1280>(data<int8_t>(args, QB_X) + row * 1280, packed);
    store_vec<uint8_t, 1, 64>(data<uint8_t>(args, QB_SX) + row * 64, codes);
#endif
}

// V1 has no C2V payload. Its gather uses only the high UB. Read
// immutable per-row metadata before the raw projection frontier.
__aicore__ inline void preload_window(Args args, int row) {
    Vec<int64_t, 1, 8> slots;
    Vec<BF, 1, 512> gamma;
    Vec<float, 1, 32> cos, sin;
    load_vec<int64_t, 1, 8>(slots, 3584, data<int64_t>(args, WINDOW_SLOTS));
    load_vec<BF, 1, 512>(gamma, 1024, data<BF>(args, KV_NORM));
    load_vec<float, 1, 32>(cos, 2048, data<float>(args, COSINE) + row * 32);
    load_vec<float, 1, 32>(sin, 2304, data<float>(args, SINE) + row * 32);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
}

__aicore__ inline void publish_window_row(Args args, int row, int active) {
    Vec<int64_t, 1, 8> slots;
    TASSIGN(slots, 3584);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    const int64_t slot = slots.GetValue(row);
    if (slot < 0)
        return;
    // Only the last token targeting a slot publishes its row.
    for (int r = row + 1; r < active; ++r) {
        if (slots.GetValue(r) == slot)
            return;
    }

    Vec<BF, 1, 512> kv, gamma;
    Vec<float, 1, 32> cos, sin;
    Vec<uint8_t, 1, 544> packed;
    load_vec<BF, 1, 512>(kv, 0, data<BF>(args, KV_PROJ) + row * 512);
    TASSIGN(gamma, 1024);
    TASSIGN(cos, 2048);
    TASSIGN(sin, 2304);
    TASSIGN(packed, 2560);
    loaded();
    windowVF<decltype(packed), decltype(kv), decltype(gamma), decltype(cos)>(packed.data(), kv.data(), gamma.data(),
                                                                             cos.data(), sin.data(), 1);
    computed();
    store_vec<uint8_t, 1, 544>(data<uint8_t>(args, WINDOW) + slot * 544, packed);
}

#ifndef MLA_PACKED_REUSE
__aicore__ inline void preload_angles(Args args, int worker) {
    if (qb_column(worker) % 512 != 384) return;
    Vec<float, 8, 32> cos, sin;
    load_vec<float, 8, 32>(cos, 20480, data<float>(args, COSINE));
    load_vec<float, 8, 32>(sin, 22528, data<float>(args, SINE));
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
}

__aicore__ inline void query_rope(Args args, int worker) {
    const int col = qb_column(worker);
    if (col % 512 != 384) return;
    Vec<BF, 8, 128> rounded;
    Vec<float, 8, 32> cos, sin;
    TASSIGN(rounded, 16384);
    TASSIGN(cos, 20480);
    TASSIGN(sin, 22528);
    LocalPipe<16> pipe(nullptr, 0, 0);
    Vec<float, 8, 128> raw;
    TPOP<LocalPipe<16>, decltype(raw), ONE>(pipe, raw);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    rotate_query<decltype(raw), decltype(cos), decltype(rounded)>(rounded.data(), raw.data(), cos.data(), sin.data());
    TFREE<LocalPipe<16>, ONE>(pipe);
    computed();
    store_vec<BF, 8, 128, 4096>(data<BF>(args, QUERY) + col, rounded);
}

#endif

// Match the four-stream TCOLSUM tree, including its first inner
// addition. Read the retained stripes directly without sum/mean tiles.
__tf__ __aicore__ inline void capture_mean(__ubuf__ BF* dst, __ubuf__ float* src, uint16_t cols) {
    __VEC_SCOPE__ {
        auto all = pset_b32(PAT_ALL);
        for (uint16_t i = 0; i < cols; i += 64) {
            vector_f32 a, b, c, d, total;
            vector_bf16 rounded;
            vlds(a, src, i, NORM);
            vlds(b, src, i + cols, NORM);
            vlds(c, src, i + 2 * cols, NORM);
            vlds(d, src, i + 3 * cols, NORM);
            vadd(total, b, c, all, MODE_ZEROING);
            vadd(total, a, total, all, MODE_ZEROING);
            vadd(total, total, d, all, MODE_ZEROING);
            vmuls(total, total, 0.25f, all, MODE_ZEROING);
            vcvt(rounded, total, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vsts(rounded, dst, i, PK_B32, all);
        }
    }
}

__aicore__ inline void capture_stripe(Args args, unsigned v) {
    static_assert(28672 + 4 * 768 * sizeof(float) <= 40960);
    const int cols = (2 + (v & 1)) * 256;
    capture_mean((__ubuf__ BF*)67584, (__ubuf__ float*)28672, cols);
    auto tensor = reinterpret_cast<__gm__ Tensor*>(args.raw[reuse_pair::CaptureView]);
    auto dst = reinterpret_cast<__gm__ BF*>(tensor->buffer.addr) + tensor->start_offset;
    const int col = (v % 8) * 5 / 2 * 256;
    computed();
    hc_reduce::store(dst + (v / 8) * tensor->strides[0] + col, 67584, cols * 2);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
}
