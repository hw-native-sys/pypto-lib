// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// Every owner executes the same five K1024 records per band. Gate and
// Up occupy adjacent columns, each product advances K by 512.
#pragma once
#include "../contracts/local_layout.hpp"
namespace weight_pipeline {
// MTE2 fetches the FP4 value plane. V0 fills one complete MX scale
// bank for the same job before MTE1 can extract the first operand.
constexpr int Record=shape::Record, TailRecord=Record/2;
constexpr int Expert=shape::W13ExpertStride;
static_assert(Record%512==0 && shape::WeightDepth==5);

__aicore__ inline void fetch_bytes(__gm__ uint8_t* source,int bytes,int index) {
    constexpr auto hint=static_cast<uint8_t>(TLoadL2Hint::NotAllocDrop);
    auto* dst = reinterpret_cast<__cbuf__ uint8_t*>(shape::Relay::Records.begin + index * Record);
    pto_copy_gm_to_cbuf_align_v2<uint8_t>(dst, source, 0, 1, bytes, 0, 0, false, hint, 0, 0);
    DeviceProtocol{}.record_ready(index);
}

struct PacketSource {
    __gm__ uint8_t* weights;
    const __gm__ uint32_t* rows;
    const __gm__ shape::OwnerSchedule& schedule;
    stream_w2::Panels panels;
    int count;
    __aicore__ inline void first_low() const {
        if (count>6) panels.copy(rows[6],shape::ring_address(6));
        if (count>7) panels.copy(rows[7],shape::ring_address(7));
    }

    __aicore__ PacketSource(__gm__ int64_t* args,const __gm__ shape::OwnerSchedule& source, int owner, int n)
        : weights(ptr_of<uint8_t>(args,grouped_w13::Weight)),
          rows(plan_of(args).row), schedule(source), panels(args,owner), count(n) {}

    __aicore__ inline void fetch(int index) const {
        const auto& job=schedule.jobs[0];
        const auto size = shape::panel_width(job.part) * shape::SlabK;
        const unsigned offset = shape::Relay::expert(rows[job.slot])*Expert +
            shape::panel_col(job.part)*Hidden + index*size;
        fetch_bytes(weights+offset,size,index);
    }
};

// A consumed cell can immediately admit its counterpart from the
// next band. Only a transition between jobs needs another plan read.
struct Feed {
    __gm__ uint8_t* next;
    int bytes;
};

__aicore__ inline Feed panel_feed(const PacketSource& p, int job) {
    if (job == p.schedule.count) return {nullptr, 0};
    const auto& desc = p.schedule.jobs[job];
    const unsigned off = shape::Relay::expert(p.rows[desc.slot]) * Expert + shape::panel_col(desc.part) * Hidden;
    return {p.weights + off, desc.part == 4 ? TailRecord : Record};
}

// The two MX operations in a record share K resolution and row window.
// The first record initializes a fresh private L0C interval. The remaining
// products accumulate in the original order and never touch another job.
struct MxProgram {
    uint64_t ks, ns, a_dims, b_dims, a_stride, b_stride, sa_stride, sb_stride, init, payload;
    __aicore__ explicit inline MxProgram(const shape::Job& j) {
        ks = shape::StepK/64;
        ns = static_cast<unsigned>(j.width) >> 3;
        const uint64_t rows = static_cast<unsigned>(j.m) >> 4;
        a_dims = (ks << 40) | (rows << 32) | (static_cast<unsigned>(j.first_row) >> 4);
        b_dims = (ks << 40) | (ns << 32);
        a_stride = (rows << 16) | 3;
        b_stride = (ns << 16) | ns;
        sa_stride = (ks << 16) | 80;
        sb_stride = (ks << 16) | ks;
        init = shape::MatrixCommand::multiply(rows << 4, ks << 6, ns << 4);
        payload = (ks * ns) << 10;
    }

    template<int Bank>
    __aicore__ __attribute__((always_inline)) inline void load(uint64_t source, uint64_t origin, uint64_t code) const {
        constexpr uint64_t l0 = Bank * 32768, ls = l0 / 16, x = 0, sx = 48 * Hidden / 2;
        const auto shift = Bank * (ks << 16);
        const auto b_scale = code + Bank * (payload >> 5);
        const auto a_shape = origin + shift;
        const auto b_shape = b_dims + shift;
        asm volatile(
            "LOAD_L1_TO_L0A_2DV2.b4 [%0], [%2], %6, %7, #0\n"
            "LOAD_L1_TO_L0A_MX_2DV2 [%1], [%3], %6, %8\n"
            "LOAD_L1_TO_L0B_2DV2.b4 [%0], [%4], %9, %10, #0\n"
            "LOAD_L1_TO_L0B_MX_2DV2 [%1], [%5], %11, %12\n"
            : : "l"(l0), "l"(ls), "l"(x), "l"(sx), "l"(source), "l"(b_scale),
                "l"(a_shape), "l"(a_stride), "l"(sa_stride), "l"(b_shape), "l"(b_stride),
                "l"(b_dims), "l"(sb_stride) : "memory");
    }
};

__aicore__ __attribute__((noinline)) inline void cube_panel(
        const shape::Job& job, int j, const PacketSource& p) {
    const MxProgram mx(job);
    const uint64_t acc = static_cast<unsigned>(job.result_base);
    constexpr int blocks = shape::WeightDepth;
    auto feed = panel_feed(p, j+1);
    if (!feed.bytes) DeviceProtocol{}.release_early();
    uint64_t code = shape::Relay::Scales13.begin + shape::code_bank(j,p.schedule.count)*shape::CodeBytes;
    DeviceProtocol{}.await_codes(j);
    uint64_t origin = mx.a_dims;
    uint64_t operation = mx.init;
    DeviceProtocol{}.w13_release<0>();
    DeviceProtocol{}.w13_release<1>();
#pragma clang loop unroll(disable)
    for (int slab=0; slab<blocks; ++slab) {
        const uint64_t source = shape::Relay::Records.begin + slab * Record;
        DeviceProtocol{}.record_acquire(slab);
        DeviceProtocol{}.w13_acquire<0>();
        mx.load<0>(source,origin,code);
        DeviceProtocol{}.operand_ready<0>();
        DeviceProtocol{}.await_operand<0>();
        asm volatile("MMAD_MX.e2m1e2m1 [%0], [%1], [%1], %2\n"
            : : "l"(acc), "l"(uint64_t{0}), "l"(operation) : "memory");
        DeviceProtocol{}.w13_release<0>();
        DeviceProtocol{}.w13_acquire<1>();
        mx.load<1>(source,origin,code);
        DeviceProtocol{}.operand_ready<1>();
        if (feed.bytes) {
            DeviceProtocol{}.record_release(slab);
            fetch_bytes(feed.next, feed.bytes, slab);
            feed.next += feed.bytes;
        } else {
            DeviceProtocol{}.return_slab(slab,[&]() __aicore__ { p.first_low(); });
        }
        operation = shape::MatrixCommand::accumulate(mx.init);
        DeviceProtocol{}.await_operand<1>();
        asm volatile("MMAD_MX.e2m1e2m1 [%0], [%1], [%1], %2\n"
            : : "l"(acc), "l"(uint64_t{32768}), "l"(operation) : "memory");
        DeviceProtocol{}.w13_release<1>();
        origin += mx.ks << 17;
        code += mx.payload >> 4;
    }
    DeviceProtocol{}.w13_acquire<0>();
    DeviceProtocol{}.w13_acquire<1>();
    DeviceProtocol{}.send_product<2>();
    const uint64_t m = static_cast<unsigned>(job.m), width = static_cast<unsigned>(job.width);
    const uint64_t fix_size = shape::MatrixCommand::store(m, 2 * width);
    const uint64_t fix_pitch = shape::MatrixCommand::source_stride(m);
    set_loop3_para(1);
    asm volatile("FIX_L0C_TO_UB.f32 [%0], [%0], %1, %2\n"
        : : "l"(acc), "l"(fix_size), "l"(fix_pitch) : "memory");
    grouped_w13::private_ready(j);
}
} // namespace weight_pipeline
