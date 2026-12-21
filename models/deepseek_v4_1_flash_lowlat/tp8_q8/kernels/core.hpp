// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include <cstdint>
#include <pto/pto-inst.hpp>
#include "tensor.h"
#include "intrinsic.h"

namespace fast {
// The placement kernel writes both banks on the device. Avoid the
// evicting read hint for these weights across repeated decode steps.
#ifndef ROUTED_READ_HINT
#define ROUTED_READ_HINT 0
#endif
static_assert(ROUTED_READ_HINT == 0 || ROUTED_READ_HINT == 4 || ROUTED_READ_HINT == 5);
using namespace pto;
using bytes = __gm__ uint8_t *;
using block = __cbuf__ uint8_t *;
using row = __ubuf__ uint8_t *;
using fp8 = float8_e4m3_t;
using args_t = __gm__ int64_t *;
#ifdef STATIC_LAYER_FRAME
constexpr int FrameSlots = 24;
#if defined(STACK_DETAIL_CLOCKS) && defined(__DAV_CUBE__)
// Reuse the spare AIC words of the layer profile. No separate launch.
template <int Op, int Slot> __aicore__ inline void inner_clock(args_t a, int block_id) {
    auto p = reinterpret_cast<__gm__ uint32_t *>(a[23 - Op * FrameSlots]);
    if (p)
        st_dev((uint32_t)get_sys_cnt(), p + block_id * 16 + Slot, 0);
}
#endif
#endif

template <typename T = uint8_t> __aicore__ inline __gm__ T *arg(args_t args, int index) {
#ifdef INDEX_FRONT
    // The indexing call has five extra inputs and produces Q and the
    // selected keys in place of consuming them. PyPTO orders all inputs
    // before outputs. Lower the common attention indices at compile time.
    index = index >= 19  ? index - 19
            : index == 0 ? 15
            : index == 1 ? 5
            : index == 2 ? 16
            : index < 12 ? index + 3
                         : index + 5;
#endif
#ifdef BOUND_LAYER_VIEWS
    return reinterpret_cast<__gm__ T *>(args[index]);
#else
    auto *d = reinterpret_cast<__gm__ Tensor *>(args[index]);
    return reinterpret_cast<__gm__ T *>(d->buffer.addr) + d->start_offset;
#endif
}
using index_list = __gm__ int32_t *;
__aicore__ inline int fresh_count(index_list count) {
    dcci((__gm__ void *)count, cache_line_t::SINGLE_CACHE_LINE);
    return *((volatile __gm__ int32_t *)count);
}
__aicore__ inline void invalidate_list(index_list ids, int count) {
    for (int j = 0; j < count; j += 16)
        dcci((__gm__ void *)(ids + j), cache_line_t::SINGLE_CACHE_LINE);
    if (count > 0)
        dcci((__gm__ void *)(ids + count - 1), cache_line_t::SINGLE_CACHE_LINE);
}
template <pipe_t P, pipe_t Q> __aicore__ inline void signal(int slot) {
    set_flag(P, Q, static_cast<event_t>(slot));
}
template <pipe_t P, pipe_t Q> __aicore__ inline void take(int slot) {
    wait_flag(P, Q, static_cast<event_t>(slot));
}
template <pipe_t P, pipe_t Q> __aicore__ inline void order(int slot = 0) {
    signal<P, Q>(slot);
    take<P, Q>(slot);
}
template <pipe_t P> __aicore__ inline void send2(int tag) {
    set_intra_block(P, tag);
    set_intra_block(P, tag + 16);
}
template <pipe_t P> __aicore__ inline void recv2(int tag) {
    wait_intra_block(P, tag);
    wait_intra_block(P, tag + 16);
}

#ifdef __DAV_CUBE__
__aicore__ inline void to_l1(int dst, bytes src, int length, int policy = 0) {
    copy_gm_to_cbuf_align_v2((block)(uint64_t)dst, src, 0, 1, length, 0, 0, false, policy, length, length);
}
template <int K> __aicore__ inline void nd_to_l1(int dst, bytes src) {
    set_mte2_nz_para((16ULL << 32) | (1ULL << 16) | 1);
    copy_gm_to_cbuf_multi_nd2nz((block)(uint64_t)dst, src, 0, K, 0, 16, K, 0, false);
}
template <int K, int N, bool transpose = false> __aicore__ inline void b_panel(int offset, int l1, int sf) {
    auto b = (__cb__ int8_t *)(uint64_t)offset;
    auto m = (__cbuf__ int8_t *)(uint64_t)l1;
    if constexpr (transpose) {
        load_cbuf_to_cb(b, m, 0, 0, K / 16, N / 32, K / 16, N / 16, true);
    } else {
        load_cbuf_to_cb(b, m, 0, 0, N / 16, K / 32, N / 16, N / 16, false);
    }
    load_cbuf_to_cb_mx(offset / 16, (__cbuf__ void *)(uint64_t)sf, 0, 0, N / 16, K / 64, K / 64, K / 64);
}
template <int K> __aicore__ inline void a_panel(int offset, int l1, int sf) {
    load_cbuf_to_ca((__ca__ int8_t *)(uint64_t)offset, (__cbuf__ int8_t *)(uint64_t)l1, 0, 0, 1, K / 32, 1, 1,
                    false);
    load_cbuf_to_ca_mx(offset / 16, (__cbuf__ void *)(uint64_t)sf, 0, 0, 1, K / 64, K / 64, K / 64);
}
// The data operand may be loaded as one large packet. MAD_MX derives
// the scale address of each K slice from its *data* base divided by 16.
// An M16 FP8 panel has only 16*K/32 scale bytes. Leave the intervening
// half slot empty between slices, just as with separate a_panel calls.
template <int Step, int Count> __aicore__ inline void a_packets(int offset, int l1, int sf) {
    static_assert(Step % 64 == 0 && Step * Count * 16 <= 65536);
    load_cbuf_to_ca((__ca__ int8_t *)(uint64_t)offset, (__cbuf__ int8_t *)(uint64_t)l1, 0, 0, 1,
                    Count * Step / 32, 1, 1, false);
#pragma unroll
    for (int j = 0; j < Count; ++j)
        load_cbuf_to_ca_mx(offset / 16 + j * Step, (__cbuf__ void *)(uint64_t)(sf + j * Step / 2), 0, 0, 1,
                           Step / 64, Step / 64, Step / 64);
}
template <int K, int N, int M = 16> __aicore__ inline void dot(int acc, int a, int b, bool init = true) {
    mad_mx((__cc__ float *)(uint64_t)acc, (__ca__ fp8 *)(uint64_t)a, (__cb__ fp8 *)(uint64_t)b, M, K, N, 0,
           false, false, init);
}
template <int N, int M = 16, int Dual = 1> __aicore__ inline void give_result(int dst, int src) {
    constexpr int pitch = Dual == 2 ? N / 2 : N;
    pto_copy_matrix_cc_to_ub((__ubuf__ float *)(uint64_t)dst, (__cc__ float *)(uint64_t)src, 0, N, M, pitch,
                             16, Dual, false, 0, 0, QuantMode_t::NoQuant, 0, false, true, 0, 0, false, false,
                             0, false, false, false, false, false, false);
}
#endif

#ifdef __DAV_VEC__
__aicore__ inline void to_ub(int dst, bytes src, int length, int policy = 0) {
    copy_gm_to_ubuf_align_v2((row)(uint64_t)dst, src, 0, 1, length, 0, 0, false, policy, length, length);
}
__aicore__ inline void to_gm(bytes dst, int src, int rows, int width, int stride) {
    copy_ubuf_to_gm_align_v2(dst, (row)(uint64_t)src, 0, rows, width, 0, stride, width);
}
__aicore__ inline void make_lut(row dst) {
    // Build all 256 table entries on chip, with signed zero preserved.
    __VEC_SCOPE__ {
        auto mask = pset_b8(PAT_ALL);
        vector_u8 codes, mag, sign, bit, val, zero;
        vci((vector_s8 &)codes, (int8_t)0, INC_ORDER);
        vshls(mag, codes, (uint16_t)2, mask, MODE_ZEROING);
        vdup(bit, (uint8_t)28, mask, MODE_ZEROING);
        vand(mag, mag, bit, mask, MODE_ZEROING);
        vadds(val, mag, (uint8_t)48, mask, MODE_ZEROING);
        MaskReg half, z;
        vcmps_eq(half, mag, (uint8_t)4, mask);
        vcmps_eq(z, mag, (uint8_t)0, mask);
        vdup(bit, (uint8_t)48, mask, MODE_ZEROING);
        vdup(zero, (uint8_t)0, mask, MODE_ZEROING);
        vsel(val, bit, val, half);
        vsel(val, zero, val, z);
        vshls(sign, codes, (uint16_t)4, mask, MODE_ZEROING);
        vdup(bit, (uint8_t)128, mask, MODE_ZEROING);
        vand(sign, sign, bit, mask, MODE_ZEROING);
        vor(val, val, sign, mask, MODE_ZEROING);
        vsts(val, dst, 0, NORM_B8, mask);
    }
}
template <int Count> __aicore__ inline void unpack(row raw, row lut, row dst) {
    // The low nibble uses the existing table. Reconstruct the other
    // E4M3 byte on the integer pipe in parallel with the permutation.
    // Magnitudes 2..7 map to 48 + 4*m, 1 to 48 and 0 to 0. Preserve
    // the sign bit even for zero. Both halves keep their MX scales.
    __VEC_SCOPE__ {
        vector_u8 table;
        vlds(table, lut, 0, NORM);
        auto all = pset_b8(PAT_ALL);
        vector_u8 magnitude_mask, bias, sign_mask;
        vdup(magnitude_mask, (uint8_t)28, all, MODE_ZEROING);
        vdup(bias, (uint8_t)48, all, MODE_ZEROING);
        vdup(sign_mask, (uint8_t)128, all, MODE_ZEROING);
        for (uint16_t i = 0; i < Count / 512; ++i) {
            vector_u8 v, lo, hi, shifted, sign, magnitude, field;
            MaskReg half, normal;
            vlds(v, raw, i * 256, NORM);
            vselr(lo, table, v);
            vshrs(shifted, v, (uint16_t)2, all, MODE_ZEROING);
            vand(sign, v, sign_mask, all, MODE_ZEROING);
            vand(magnitude, shifted, magnitude_mask, all, MODE_ZEROING);
            vcmps_gt(normal, magnitude, (uint8_t)4, all);
            vcmps_eq(half, magnitude, (uint8_t)4, all);
            vadd(field, magnitude, bias, normal, MODE_ZEROING);
            vsel(field, bias, field, half);
            vor(hi, field, sign, all, MODE_ZEROING);
            vsts(lo, dst, i * 512, NORM_B8, all);
            vsts(hi, dst, i * 512 + 256, NORM_B8, all);
        }
    }
}
#endif
} // namespace fast
