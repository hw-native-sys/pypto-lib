// Copyright (c) PyPTO Contributors.
#pragma once

#include <dsv41_k7/moe_if.hpp>
#include <dsv41_k7/global_contract.hpp>

namespace dsv41_k7::runtime::route_c {

inline constexpr int GateColumns = RouteCLocalContract::gate_columns;
inline constexpr int WeightK = RouteCLocalContract::weight_k;
inline constexpr int WeightPanels = kHiddenSize / WeightK;
inline constexpr int GateWeightStep = GateColumns * WeightK * sizeof(uint16_t);
inline constexpr int SharedWeightBytes = GateColumns * WeightK;
inline constexpr int SharedScaleBytes = SharedWeightBytes / 32;
inline constexpr int SharedPanelBytes = SharedWeightBytes + SharedScaleBytes;
inline constexpr int SharedL1 = RouteCLocalContract::shared_l1;
inline constexpr int Top6Rows = RouteCLocalContract::selector_rows;

static_assert(WeightPanels == 5);
static_assert(GateWeightStep * WeightPanels == 327680);
static_assert(SharedPanelBytes * WeightPanels == 168960);
static_assert(SharedL1 + SharedPanelBytes * WeightPanels <= 512 * 1024);
static_assert(GlobalTopology::shared_owner_count == 18 && GlobalTopology::gate_owner_count == 12);

#ifdef __CCE_AICORE__
#define DSV41_ROUTE_C_INLINE __aicore__ inline
#else
#define DSV41_ROUTE_C_INLINE inline
#endif
DSV41_ROUTE_C_INLINE constexpr int gate_l1(int panel)
{
    // H0 takes ownership after the last OB reader.
    return 192 * 1024 + panel * GateWeightStep;
}

DSV41_ROUTE_C_INLINE constexpr bool shared_owner(int cluster)
{
    return cluster >= GlobalTopology::shared_owner_first &&
           cluster < GlobalTopology::gate_owner_first;
}

DSV41_ROUTE_C_INLINE constexpr bool gate_owner(int cluster)
{
    return cluster >= GlobalTopology::gate_owner_first
        && cluster < GlobalTopology::gate_owner_first + GlobalTopology::gate_owner_count;
}

DSV41_ROUTE_C_INLINE constexpr bool activation_owner(int cluster)
{
    return cluster >= GlobalTopology::activation_cluster_first &&
           cluster < GlobalTopology::activation_cluster_first + GlobalTopology::activation_cluster_count;
}

#undef DSV41_ROUTE_C_INLINE

// The OB epilogue has already retired both attention HC slots.
inline constexpr int FfnWeight = RouteCLocalContract::ffn_weight;
static_assert(FfnWeight + GlobalTopology::hidden_columns_per_rank *
                  RouteCLocalContract::gate_columns * sizeof(float) <= gate_l1(1));
static_assert(16 * kHiddenSize * 2 <= FfnWeight);
static_assert(gate_l1(4) + GateWeightStep <= 512 * 1024);

// FFTS IDs are per core type. All 32 Cubes arrive and retire Gate/Shared
// #8/#9; all 64 vectors retire Top6 #14. FFN coefficients retire in the plan Mix.
// Local flags use the paired partner's +16 index where appropriate.
inline constexpr int GateFfts = RouteCLocalContract::gate_fft;
inline constexpr int SharedFfts = RouteCLocalContract::shared_fft;

inline constexpr int GateLocal = RouteCLocalContract::gate_local;
inline constexpr int SharedLocal = RouteCLocalContract::shared_local;
inline constexpr int CoeffLocal = RouteCLocalContract::coeff_local;
inline constexpr int LaneOffset = GlobalFftsMap::lane_offset;

// Route-C owns the H0/Route-C boundary metadata. These masks are compile-time
// proofs and do not add a flag operation to any arrival or drain helper.
inline constexpr unsigned H0RouteCEntryLiveFfts =
    StageHandoff<StageBoundary::H0AndRouteC>::entry_live_ffts;
inline constexpr unsigned H0RouteCExitRetiredFfts =
    StageHandoff<StageBoundary::H0AndRouteC>::exit_retired_ffts;
static_assert((H0RouteCEntryLiveFfts & H0RouteCExitRetiredFfts) == 0);
static_assert((H0RouteCExitRetiredFfts & stage_fft_bit(GlobalFftsMap::plan)) == 0);

#ifdef __CCE_AICORE__
__aicore__ inline void arrive_cube(int event)
{
#ifdef __DAV_CUBE__
    ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0x0, event));
#endif
}

__aicore__ inline void arrive_vector(int event)
{
#ifdef __DAV_VEC__
    ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, event));
#endif
}

__aicore__ inline void drain_vector(int event)
{
#ifdef __DAV_VEC__
    wait_flag_dev(PIPE_S, event);
#endif
}
#endif

}  // namespace dsv41_k7::runtime::route_c
