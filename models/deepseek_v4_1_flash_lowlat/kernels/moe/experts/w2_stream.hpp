// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include "../contracts/local_layout.hpp"
// The seven L1 pair slots and the two L0 banks have separate lifetimes.
// A pair can be refilled as soon as its second MTE1 read has retired.
// Neither M nor FIX depends on the refill address or a later weight.
namespace stream_w2 {
using Panel = lowlat::moe::W2Panel;
static_assert(ActivationSlots == 8 && shape::GroupSlots == 4);

struct Panels {
    __gm__ uint8_t* base;
    const __gm__ uint32_t* rows;
    __aicore__ inline Panels(__gm__ int64_t* args,int owner):
        base(ptr_of<uint8_t>(args,Weight)+owner*Panel::kStoredBytes),
        rows(plan_of(args).row) {}

    __aicore__ inline void copy(uint32_t command,int address) const {
        const int expert = Relay::expert(command);
        scattered_w2::load(base + expert * Panel::kExpertStride, address);
    }

    __aicore__ inline void admit_upper(int count) const {
        constexpr int first=shape::W2Upper;
        if (count>=Relay::Depth) {
#pragma unroll
            for (int i=first; i<Relay::Depth; ++i) copy(rows[i],shape::ring_address(i));
        } else {
            for (int i=first; i<count; ++i) copy(rows[i],shape::ring_address(i));
        }
    }
};

// Single-issue MX command stream for N160. L0A/B ping-pong at
// 32 KiB, their E8 planes at 2 KiB and L0C uses the same bank index.
template<int Bank>
__aicore__ __attribute__((always_inline)) inline int append(
        uint64_t command, int slot, uint64_t address, unsigned routed, const Cut& cut) {
    static_assert(Components == 6 && N == 160 && shape::K == 320 && Relay::Capacity == 256);
    constexpr uint64_t l0 = Bank == EVENT_ID0 ? 0 : 32768;
    constexpr uint64_t ls = l0 / 16;
    const uint64_t n = Relay::routes(command);
    if (n - 1 >= Tokens || routed + n > shape::Slots) trap();
    const uint64_t live = n * Components;
    const uint64_t m = (live + 15) & 0xf0u;
    const uint64_t m16 = m >> 4;
    const bool early = slot < cut.slots;
    const uint64_t a = (early ? Relay::Early.begin : Relay::Late.begin - unsigned(cut.live) * 32u)
        + Relay::value_row(command) * 32u;
    const uint64_t sa = early ? Relay::EarlyScale.begin : Relay::LateScale.begin;
    const uint64_t scale_row = (Relay::scale_row(command) >> 4) - (early ? 0 : (cut.rows >> 4));
    const uint64_t b = address + Panel::kValueOffset;
    const uint64_t sb = address + Panel::kScaleOffset;
    constexpr uint64_t ks = shape::K / 64;
    constexpr uint64_t ns = N / 16;
    const uint64_t a_size = ((ks << 8) | m16) << 32;
    const uint64_t a_pitch = (m16 << 16) | (Relay::Capacity / 16);
    constexpr uint64_t b_size = ((ks << 8) | ns) << 32;
    constexpr uint64_t b_pitch = (ns << 16) | ns;
    constexpr uint64_t mx_pitch = (ks << 16) | ks;
    const uint64_t sa_size = a_size | scale_row;
    DeviceProtocol{}.w2_load<Bank>();
    asm volatile(
        "LOAD_L1_TO_L0A_2DV2.b4 [%0], [%2], %6, %7, #0\n"
        "LOAD_L1_TO_L0A_MX_2DV2 [%1], [%3], %8, %9\n"
        "LOAD_L1_TO_L0B_2DV2.b4 [%0], [%4], %10, %11, #0\n"
        "LOAD_L1_TO_L0B_MX_2DV2 [%1], [%5], %10, %9\n"
        : : "l"(l0), "l"(ls), "l"(a), "l"(sa), "l"(b), "l"(sb),
            "l"(a_size), "l"(a_pitch), "l"(sa_size), "l"(mx_pitch),
            "l"(b_size), "l"(b_pitch) : "memory");
    DeviceProtocol{}.w2_multiply<Bank>();
    // MXFP4 initial product, K320 N160 with the original M16 rounding.
    const uint64_t mad = shape::MatrixCommand::multiply(m, shape::K, N);
    asm volatile("MMAD_MX.e2m1e2m1 [%0], [%0], [%0], %1\n" : : "l"(l0), "l"(mad) : "memory");
    DeviceProtocol{}.w2_fix<Bank>();
    const uint64_t dest = routed * shape::ContributionBytes + (slot / shape::GroupSlots) * shape::GroupGuard;
    const uint64_t fix_size = shape::MatrixCommand::store(live, N);
    const uint64_t fix_pitch = shape::MatrixCommand::source_stride(m);
    asm volatile("FIX_L0C_TO_UB.f32 [%0], [%1], %2, %3\n"
                 : : "l"(dest), "l"(l0), "l"(fix_size), "l"(fix_pitch) : "memory");
    DeviceProtocol{}.w2_stored<Bank>();
    return routed+n;
}

// Internal linkage keeps this Cube body out of the shared section
// placed before V1 in the mixed image. Check both final images.
__aicore__ __attribute__((noinline)) static void deliver(
    __gm__ int64_t* args,const Panels& panels,int count,HybridTrace& timing) {
    set_loop3_para(1);
    DeviceProtocol{}.w2_start();
    const auto& plan=plan_of(args);
    const auto cut = split(plan);
    DeviceProtocol{}.await_first_pair();
    timing.mark(lowlat::kStageHybridW2Inputs);
    panels.admit_upper(count);
    DeviceProtocol{}.weights_issued<10>(count);
    auto append_pair = [&](int j, int address, int routed) __aicore__ {
        // Both words lie within this generation's aligned eight-word
        // shard, including the initialized partner of a final odd slot.
        const auto lo=plan.row[j],hi=plan.row[j+1];
        routed = append<0>(lo, j, address, routed, cut);
        if (j+1 < count) routed = append<1>(hi, j+1, address + shape::W2Packet, routed, cut);
        return routed;
    };
    auto refill = [&](int j, int address) __aicore__ {
        panels.copy(panels.rows[j],address);
        if(j+1<count) panels.copy(panels.rows[j+1],address+shape::W2Packet);
    };
    const int routed = DeviceProtocol{}.w2_pairs(count, cut.slots, append_pair,
        [&]() __aicore__ { return timing.trace.begin(); },
        [&](uint64_t start) __aicore__ {
            timing.trace.end(start,lowlat::kStageT8TailReady,timing.layer,count);
        }, refill);
    DeviceProtocol{}.w2_drain();
    if(routed!=shape::Slots)trap();
    timing.trace.end(timing.start,lowlat::kStageW2Append,timing.layer,routed);
}
} // namespace stream_w2
