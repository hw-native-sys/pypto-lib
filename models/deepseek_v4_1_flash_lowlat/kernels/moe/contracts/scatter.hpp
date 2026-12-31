// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include "local_layout.hpp"
#include "route_plan.hpp"
#include <cstdint>
#ifndef __CCE_AICORE__
#include <algorithm>
#include <array>
#include <tuple>
#include <stdexcept>
#endif

namespace lowlat::moe::hybrid {
using LocalContract = lowlat::TargetMoeContract;
inline constexpr int Owners=32, Slots=48, Rows=LocalContract::kW2BatchRows, K=LocalContract::kW2K,
                    N=LocalContract::kOwnerN;
inline constexpr int PlanArg=31, ScheduleArg=36, RecordArg=37;
inline constexpr int MaxJobs=8, CodeBanks=3, CodeBytes=20480;
inline constexpr int PrivateResultCap=176128;
inline constexpr int W13Values=5120*288, W13Codes=2*W13Values/32;
inline constexpr int W13ExpertBytes=W13Values+W13Codes/2;
inline constexpr int W13ExpertStride = 5120 * 320;
static_assert(W13ExpertBytes <= W13ExpertStride);
static_assert(W13ExpertBytes == 1520640 && W13ExpertBytes % 512 == 0);
inline constexpr int WeightL1=130560, WeightSlab=64*1024, WeightDepth=5;
inline constexpr int Record=WeightSlab;
inline constexpr int W2Ready=LocalContract::Intra::kW2Ready, W2Free=LocalContract::Intra::kW2Free;
inline constexpr int W2Packet=LocalContract::W2Panel::kStride, W2PreloadFlag=10;
static_assert(WeightL1+WeightDepth*Record<=512*1024);
struct Job { int slot, col, width, first_row, m, result_base; };
// C0 writes one word per live slot. In order from LSB to MSB:
// mask (8), expert (9), first M16 block (6), routes-1 (3), preceding
// contributions (6). A nonempty mask distinguishes slot zero from padding.
struct alignas(64) Plan {
    uint32_t row[Slots];
};
static_assert(sizeof(Plan) == Slots * sizeof(uint32_t));

inline constexpr int EarlySlots=12;
struct Band {
    uint8_t slot, part;
};
// One static line, independent of the tokens. Jobs within the first
// 8, the next 4 and the remaining slots can be reordered independently.
struct alignas(32) OwnerSchedule {
    Band jobs[MaxJobs];
    int count, early_jobs, front;
    uint32_t reserved;
};
static_assert(sizeof(OwnerSchedule)==32);
struct RankSchedule {
    OwnerSchedule shape[Slots][Owners];
};

#ifdef __CCE_AICORE__
#define HYBRID_FN __aicore__ constexpr
#else
#define HYBRID_FN constexpr
#endif
// The standalone contiguous W2 batch has a distinct layout.
inline constexpr int W2Batch=384*1024;
HYBRID_FN int w2_address(int index) { return index*W2Packet; }
static_assert(14*W2Packet <= W2Batch && W2Batch+Rows*170<=512*1024);

// The six selector-proven head weights come from V1. The first
// four Cube packets reclaim X4. Later packets reuse W13 value cells.
inline constexpr int W2Head=6, W2Low=4, W2Upper=W2Head+W2Low;
HYBRID_FN int ring_address(int index) {
    if (index>=W2Head && index<W2Upper) return (index-W2Head)*W2Packet;
    return WeightL1 + (index < W2Head ? index : index-W2Low)*W2Packet;
}
HYBRID_FN int code_bank(int job,int jobs) { return (jobs-1-job)%CodeBanks; }

// Packed activations have no gaps between experts. The last M16
// extraction on either side of the split can over-read <16 zero rows.
// A valid slot 8 covering at most 40 prior routes makes a cut at 8
// possible. Otherwise the first four slots contain 9..32 routes (or
// >=16 for U<=8), so either half fits the same 256-row buffer.
struct Relay {
    static constexpr int Gap = 16;
    static constexpr int Capacity = 40 * route_plan::Components + Gap;
    static constexpr int Pitch = Slots * route_plan::Components + 2 * Gap;
    static constexpr int Pairs = 7, Depth = Pairs * 2;
    static constexpr int Values = Capacity * K / 2;
    static constexpr int Codes = Rows * (K / 32);
    static constexpr UbRegion Head = UbRegion::from_size(12 * 1024, W2Head * W2Packet);
    static constexpr UbRegion Gather = UbRegion::from_size(188 * 1024, Values);
    static constexpr UbRegion GatherScale = Gather.next(Codes);
    static constexpr L1Region Dictionary = L1Region::from_size(0, WeightL1);
    static constexpr L1Region Records = Dictionary.next(WeightDepth * Record);
    // Count down the three E8 banks. Only the first bank is live
    // on the terminal W13 job, leaving two banks for V1's early rows.
    static constexpr L1Region Scales13 = Records.next(CodeBanks * CodeBytes);
    static constexpr L1Region Early = Scales13.sub(CodeBytes, Values);
    static constexpr L1Region EarlyScale = Early.next(8 * Slots * (K / 32));
    static constexpr L1Region Low = Dictionary.sub(0, W2Low * W2Packet);
    static constexpr L1Region Ring = Records.sub(0, (Depth-W2Low) * W2Packet);
    static constexpr L1Region Late = Ring.next(Values);
    static constexpr L1Region LateScale = Late.next(Codes);
    // The first two inserts fit slab zero. By the end of slab two
    // all six fit, and X4 has retired three K1024 operand slices.
    static_assert(Ring.begin + 2*W2Packet <= Records.begin + WeightSlab);
    static_assert(Ring.begin + W2Head*W2Packet <= Records.begin + 3*WeightSlab);
    static_assert(2*W2Packet <= 3*(48*1024/2) && Low.end <= 48*5120/2);
    static_assert(Early.begin == Scales13.begin+CodeBytes && EarlyScale.end == 523520);
    static_assert(ring_address(0)==Ring.begin && ring_address(W2Head)==Low.begin &&
                  ring_address(W2Upper)==Ring.begin+W2Head*W2Packet);
    static_assert(contract::all_valid_disjoint_ub(Head, Gather, GatherScale));
    static_assert(contract::all_valid_disjoint_l1(Dictionary, Records, Scales13));
    static_assert(contract::all_valid_disjoint_l1(Low, Ring, Late, LateScale, Early, EarlyScale));
    static_assert(Scales13.end == 519680);
    static_assert(Early.aligned(512) && Late.aligned(512) && Pitch == 320);

    HYBRID_FN static int expert(uint32_t word) { return (word>>8)&511; }
    HYBRID_FN static int mask(uint32_t word) { return word & 255; }
    HYBRID_FN static int scale_row(uint32_t word) { return ((word >> 17) & 63) * 16; }
    HYBRID_FN static int routes(uint32_t word) { return ((word >> 23) & 7) + 1; }
    HYBRID_FN static int value_row(uint32_t word) { return (word >> 26) * route_plan::Components; }
    HYBRID_FN static int split(uint32_t eighth) {
        const auto preceding = eighth >> 26;
        return preceding && preceding <= 40 ? 8 : 4;
    }
};

// dav-c310 control words shared by the two native MX streams. K is
// in elements, the products consume FP4 pairs and 32-wide scale groups.
struct MatrixCommand {
    HYBRID_FN static uint64_t multiply(uint64_t m, uint64_t k, uint64_t n) {
        return (uint64_t{1} << 63) | (uint64_t{1} << 61) | (n << 24) | (k << 12) | m;
    }
    HYBRID_FN static uint64_t accumulate(uint64_t first) {
        return first & ~(uint64_t{1} << 63);
    }
    HYBRID_FN static uint64_t store(uint64_t rows, uint64_t width) {
        return (width << 32) | (rows << 16) | (width << 4);
    }
    HYBRID_FN static uint64_t source_stride(uint64_t rows) {
        return (uint64_t{1} << 43) | rows;
    }
};
static_assert(MatrixCommand::multiply(16, 320, 160) == 0xa0000000a0140010ULL);
static_assert(MatrixCommand::store(6, 160) == 0x000000a000060a00ULL);

// Compact FIX outputs remain private until H1. A VF reads 64 floats
// at column 128 of the final row. Its last 32 lanes are inactive but
// their reads must not race the first write of the next group.
inline constexpr int GroupSlots=4, GroupGuard=256, RawRelease=12;
inline constexpr int ContributionBytes=6*N*sizeof(float);
inline constexpr int TotalStart=Slots*ContributionBytes+(Slots/GroupSlots)*GroupGuard;
HYBRID_FN int result_address(int slot,int routes_before) {
    return routes_before*ContributionBytes+(slot/GroupSlots)*GroupGuard;
}
HYBRID_FN bool close_group(int slot,int count) {
    return (slot+1)%GroupSlots==0 || slot+1==count;
}
static_assert(Slots/GroupSlots==RawRelease && GroupGuard>=32*sizeof(float));
static_assert(TotalStart==187392 && TotalStart>=PrivateResultCap);

inline constexpr int Panels=5, PrefixSlots=6, PrefixOwners=Panels*PrefixSlots;
inline constexpr int PrefixOwnerFirst=Owners-PrefixOwners, StepK=512, SlabK=2*StepK;
static_assert(PrefixOwnerFirst == 2 && WeightDepth*SlabK == 5120);
HYBRID_FN int panel_width(int part) { return part==Panels-1 ? 32 : 64; }
HYBRID_FN int panel_col(int part) { return 64*part; }
static_assert(panel_col(Panels-1)+panel_width(Panels-1)==288);
static_assert(panel_width(0)*SlabK==Record && 2*panel_width(0)*5120/32==CodeBytes);

struct PrefixSpec {
    int slot, packet_bytes;
    uint32_t offset0, offset1;
};
HYBRID_FN bool is_prefix_owner(int owner) { return owner>=PrefixOwnerFirst && owner<Owners; }
HYBRID_FN int prefix_owner(int slot,int part) { return PrefixOwnerFirst+part*PrefixSlots+slot; }
HYBRID_FN PrefixSpec prefix_spec(int owner) {
    const int ord=owner-PrefixOwnerFirst;
    const int slot=ord%PrefixSlots, part=ord/PrefixSlots;
    const int bytes=SlabK*panel_width(part);
    const uint32_t base=panel_col(part)*5120;
    return {slot,bytes,base,base+static_cast<uint32_t>(bytes)};
}

#ifndef __CCE_AICORE__
// Model a W13 job by its 32-column quanta and setup cost. The initial
// six experts have fixed owners. C0 compacts the plan, C1 lacks the
// early selector, and C8..15 can absorb more work after Shared.
// Only the CPU runs this placement. The device gets two bytes per job.
inline RankSchedule make_rank_schedule()
{
    RankSchedule schedule{};
    for (int u=PrefixSlots; u<=Slots; ++u) {
        auto& row=schedule.shape[u-1];
        std::array<int,Owners> load{}, units{};
        for (int c=0; c<Owners; ++c)
            load[c]=c==0 ? 100 : c==1 ? 32 : (c>=8 && c<16) ? -28 : c>=24 ? 8 : 0;

        auto place = [&](int c,int slot,int part) {
            if (c<0 || row[c].count>=MaxJobs) throw std::logic_error("W13 calendar overflow");
            auto& owner=row[c];
            owner.jobs[owner.count++]={static_cast<uint8_t>(slot),static_cast<uint8_t>(part)};
            owner.front+=slot<8;
            owner.early_jobs+=slot<EarlySlots;
            const bool tail=part==Panels-1;
            load[c]+=(tail ? 145 : 208) + (slot<8 ? 26 : 0);
            units[c]+=panel_width(part)/32;
        };
        for (int part=0; part<Panels; ++part)
            for (int slot=0; slot<PrefixSlots; ++slot)
                place(prefix_owner(slot,part),slot,part);

        // Every job can span all 48 rows. Cap the sum at 448 columns,
        // even when all experts cover both the first and last token.
        constexpr int MaxUnits=PrivateResultCap/(32*48*2*sizeof(float));
        static_assert(MaxUnits==14);
        auto assign = [&](int slot,int part) {
            auto score = [&](int c) {
                const auto& owner=row[c];
                bool duplicate=false;
                for (int j=0; j<owner.count; ++j) duplicate |= owner.jobs[j].slot==slot;
                return std::tuple{load[c],duplicate,owner.count,(c+17*slot)%Owners};
            };
            int chosen=-1;
            for (int c=0; c<Owners; ++c) {
                if (row[c].count==MaxJobs || units[c]+panel_width(part)/32>MaxUnits) continue;
                if (chosen<0 || score(c)<score(chosen)) chosen=c;
            }
            place(chosen,slot,part);
        };
        for (int slot=PrefixSlots; slot<u; ++slot)
            for (int part=0; part<Panels-1; ++part) assign(slot,part);
        for (int slot=PrefixSlots; slot<u; ++slot) assign(slot,Panels-1);

        auto order=[](const Band& b) {
            return std::tuple{(b.slot>=8)+(b.slot>=EarlySlots), b.part!=Panels-1, b.slot};
        };
        for (int c=0; c<Owners; ++c) {
            auto& owner=row[c];
            std::stable_sort(owner.jobs+is_prefix_owner(c), owner.jobs+owner.count,
                             [&](Band a,Band b) { return order(a)<order(b); });
        }
    }
    return schedule;
}
#endif
#undef HYBRID_FN
} // namespace lowlat::moe::hybrid
