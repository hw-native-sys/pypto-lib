// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include "tensor.h"
#include "intrinsic.h"
#include <pto/pto-inst.hpp>

#if defined(__CCE_AICORE__)
#define get_block_idx(args) get_block_idx()
#define get_block_num(args) 16
#if defined(__DAV_CUBE__)
namespace resident_hc_linear {
#define kernel_entry resident_hc_linear_entry
#include "kernels/hc_linear.cpp"
#undef kernel_entry
}
#elif defined(__DAV_VEC__)
namespace resident_hc_rms {
#define kernel_entry resident_hc_rms_entry
#include "kernels/hc_stream_rms.cpp"
#undef kernel_entry
}
#undef get_block_num
#define get_block_num(args) 6
namespace resident_hc_coeff {
#define kernel_entry resident_hc_coeff_entry
#include "kernels/hc_sinkhorn.cpp"
#undef kernel_entry
}
namespace resident_hc_cached_coeff {
#define kernel_entry resident_hc_cached_coeff_entry
#ifdef DSPARK_RESIDENT_PYPTO_LEAVES
#if defined(DSPARK_RESIDENT_UB_MESH)
#define DSPARK_RESIDENT_HC_CACHED_PANELS 64
#else
#define DSPARK_RESIDENT_HC_CACHED_PANELS 32
#endif
#include "kernels/hc_sinkhorn.cpp"
#undef DSPARK_RESIDENT_HC_CACHED_PANELS
#else
#include "resident_native_generated_hc_cached.hpp"
#endif
#undef kernel_entry
}
#endif
#undef get_block_num
#undef get_block_idx

#include "kernels/resident_hc_overlapped.hpp"

namespace resident {

struct HcProjectionPacket {
    uint64_t linear_args;
    uint64_t stream_rms_args;
    uint64_t coefficient_args;
};

__aicore__ inline void hc_projection(const __gm__ HcProjectionPacket &args, int cluster, int role)
{
#ifdef __DAV_CUBE__
    if (cluster < 16)
        resident_hc_linear::resident_hc_linear_entry(reinterpret_cast<__gm__ int64_t *>(args.linear_args));
#elif defined(__DAV_VEC__)
    if (role == 1 && cluster < 16)
        resident_hc_rms::resident_hc_rms_entry(reinterpret_cast<__gm__ int64_t *>(args.stream_rms_args));
#endif
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
    pto::SYNCALL<pto::SyncCoreType::Mix>();
#ifdef __DAV_VEC__
    if (role == 1 && cluster < 6)
        resident_hc_coeff::resident_hc_coeff_entry(reinterpret_cast<__gm__ int64_t *>(args.coefficient_args));
#endif
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
    pto::SYNCALL<pto::SyncCoreType::Mix>();
}


__aicore__ inline void hc_fresh_squares(uint64_t address, int block, int role)
{
#ifdef __DAV_VEC__
    if (role == 1 && block < 16) {
        const auto &p = *reinterpret_cast<__gm__ const HcProjectionPacket *>(address);
        resident_hc_rms::resident_hc_rms_entry(reinterpret_cast<__gm__ int64_t *>(p.stream_rms_args));
    }
#endif
}

struct HcProjectWork {
    const __gm__ HcProjectionPacket &p;
    __aicore__ inline void operator()() const
    {
#ifdef __DAV_CUBE__
        // Four O-B weight panels already occupy the front of the L1 slots
        // on some Cube lanes. Each HC load lives between that panel and its scales.
        constexpr int HcL1Base = 48 * 1024;
        constexpr int ProjectionSlot = 128 * 1024;
        static_assert(HcL1Base + resident_hc_linear::L1_SLOT_BYTES <= ProjectionSlot - 4096);
        resident_hc_linear::project(reinterpret_cast<__gm__ int64_t *>(p.linear_args),
                                  hc_overlap::ProjectionGroups, HcL1Base, ProjectionSlot);
#endif
    }
};

struct HcFactorWork {
    const __gm__ HcProjectionPacket &p;
    bool cached;
    __aicore__ inline void operator()() const
    {
#ifdef __DAV_VEC__
        auto *coeff = reinterpret_cast<__gm__ int64_t *>(p.coefficient_args);
        if (cached) resident_hc_cached_coeff::resident_hc_cached_coeff_entry(coeff);
        else resident_hc_coeff::resident_hc_coeff_entry(coeff);
#endif
    }
};

struct HcMergeHook {
    uint64_t packet;
    uint64_t notice;
    uint32_t epoch;
    bool cached;

    __aicore__ inline void operator()(int block, int role) const
    {
        const auto &p = *reinterpret_cast<__gm__ const HcProjectionPacket *>(packet);
        hc_overlap::compute(notice, epoch, block, role, HcProjectWork{p}, HcFactorWork{p, cached});
    }
};
}  // namespace resident
#endif
