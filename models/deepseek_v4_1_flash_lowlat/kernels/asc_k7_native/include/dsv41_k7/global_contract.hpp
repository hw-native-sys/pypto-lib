#pragma once

// Canonical compile-time contract for the R1 runtime spine.  This header is
// deliberately data-only.  It contains no device instructions, storage, or
// runtime branches, so including it cannot change the generated hot path.
#include <cstddef>
#include <cstdint>

#include <dsv41_k7/config.hpp>

namespace dsv41_k7 {

struct GlobalTopology {
    static constexpr int tp_world_size = kTpWorldSize;
    static constexpr int cluster_count = kNumClusters;
    static constexpr int cube_roles_per_cluster = 1;
    static constexpr int vector_roles_per_cluster = kAivPerCluster;
    // Keep the role ABI as an int while giving the compiler an explicit
    // fixed-width enum domain.  This remains usable in existing integer
    // comparisons and non-type template arguments.
    enum Role : int {
        cube_role = 0,
        vector_role_v0 = 1,
        vector_role_v1 = 2,
    };
    static constexpr int vector_lanes = cluster_count * vector_roles_per_cluster;
    static constexpr int total_lanes = kTotalCores;
    static constexpr int hidden_columns_per_rank = kShardedHcCols;
    static constexpr int step_rows = kStepRows;

    // Route-C cluster ownership.  The final two clusters are reserved for
    // the resident HC projection/tail work and are intentionally not route
    // projection owners.
    static constexpr int shared_owner_first = 0;
    static constexpr int shared_owner_count = 18;
    static constexpr int gate_owner_first = shared_owner_first + shared_owner_count;
    static constexpr int gate_owner_count = 12;
    static constexpr int route_reserved_first = gate_owner_first + gate_owner_count;
    static constexpr int route_reserved_count = cluster_count - route_reserved_first;
    static constexpr int route_owner_count = shared_owner_count + gate_owner_count;
    static constexpr int hc_cluster_first = 0;
    static constexpr int hc_cluster_count = cluster_count;
    static constexpr int onehop_lane_first = 0;
    static constexpr int onehop_lane_count = vector_lanes;
    static constexpr int route_role_slots = cluster_count * (cube_roles_per_cluster + vector_roles_per_cluster);
    static constexpr int hc_role_slots = hc_cluster_count * (cube_roles_per_cluster + vector_roles_per_cluster);

    // Selector and activation cohorts use a different role contract than the
    // projection-owner partition above.  Keeping both declarations here makes
    // the intentional overlap explicit and statically checked.
    static constexpr int selector_cluster_first = 0;
    static constexpr int selector_cluster_count = 8;
    static constexpr int activation_cluster_first = 8;
    static constexpr int activation_cluster_count = 5;

    static constexpr int hc80_publisher_cluster = 3;
    static constexpr int hc80_publisher_role = 1;
    static constexpr int hc80_producer_local_flag = 10;
    static constexpr int onehop_bank_count = 4;
    static constexpr int hc640_bank_count = 2;
};

struct GlobalFftsMap {
    // Cross-stage FFTS generations.  These values are part of the resident
    // ABI and are kept in one place so a stage cannot silently pick a new bit.
    static constexpr int plan = 5;
    static constexpr int activation = 6;
    static constexpr int dictionary = 7;
    static constexpr int gate = 8;
    static constexpr int shared = 9;
    static constexpr int wire_posted = 10;

    // Local or hardware-reserved flags are named separately from the global
    // generations because equal integers in different domains are legal.
    static constexpr int prefix_local = 11;
    static constexpr int insert_rest = 12;
    static constexpr int insert_local = 14;
    static constexpr int plan_local = 14;
    static constexpr int activation_local = 15;
    static constexpr int lane_offset = 16;
    static constexpr int sync_aiv_only_all = 14;
    static constexpr int sync_aic_flag = 11;
};

struct GlobalIntraFlags {
    static constexpr int first_rms = 0;
    static constexpr int dense_rms = first_rms;
    static constexpr int dictionary_local = 2;
    static constexpr int gate_row_ready = 3;
    static constexpr int hc_h1_local = 5;
    static constexpr int hc_async_norm_local = 6;
    static constexpr int gate_local = 8;
    static constexpr int shared_local = 9;
    static constexpr int hc_producer_local = GlobalTopology::hc80_producer_local_flag;
    static constexpr int coeff_local = 8;
    static constexpr int lane_offset = GlobalFftsMap::lane_offset;
    static constexpr int done_local = 13;
    static constexpr int vector_store_local = 12;
    static constexpr int ready_local = 13;
    static constexpr int cube_forward_local = 29;
};

struct GlobalRingContract {
    static constexpr int onehop_bank_count = GlobalTopology::onehop_bank_count;
    static constexpr int hc640_bank_count = GlobalTopology::hc640_bank_count;
    static constexpr int onehop_row_pairs = kStepRows / 2;
    static constexpr int consumers_per_group =
        GlobalTopology::vector_lanes / GlobalTopology::tp_world_size;
    static constexpr int hc80_hops = 2 * kTargetLayers;
    static constexpr std::size_t hc80_wire_bytes =
        std::size_t{kStepRows} * kHiddenSize * sizeof(uint16_t);
    static constexpr int hc80_generation_mask = 0xff;
    static constexpr int hc80_producer_slots = kTpWorldSize;
    static constexpr int onehop_consumer_slots = GlobalTopology::onehop_lane_count;
    static constexpr int window_ready_slots = kTpWorldSize * kTpWorldSize;
    static constexpr int window_read_done_slots = GlobalTopology::onehop_lane_count;
    static constexpr uint32_t epoch_limit = 0x0fffffffu;
    static constexpr uint32_t target_epoch_limit = 0x07ffffffu;
    static constexpr uint32_t wait_attempts = 8000000u;
    static constexpr int square_parts = 64;
    static constexpr int square_padding = 8;
    static constexpr int square_row_words = square_parts * square_padding;
    static constexpr int lease_depth = 2;
    static constexpr int hc_epoch_layer_stride = 2;
};

struct RouteCLocalContract {
    static constexpr int gate_columns = 32;
    static constexpr int weight_k = 1024;
    static constexpr int weight_panels = kHiddenSize / weight_k;
    static constexpr int gate_weight_step = gate_columns * weight_k * sizeof(uint16_t);
    static constexpr int shared_weight_bytes = gate_columns * weight_k;
    static constexpr int shared_scale_bytes = shared_weight_bytes / 32;
    static constexpr int shared_panel_bytes = shared_weight_bytes + shared_scale_bytes;
    static constexpr int shared_l1 = 240 * 1024;
    static constexpr int ffn_weight = 160 * 1024;
    static constexpr int gate_fft = GlobalFftsMap::gate;
    static constexpr int shared_fft = GlobalFftsMap::shared;
    static constexpr int gate_local = GlobalIntraFlags::gate_local;
    static constexpr int shared_local = GlobalIntraFlags::shared_local;
    static constexpr int coeff_local = GlobalIntraFlags::coeff_local;
    static constexpr int selector_rows = kStepRows;
    static constexpr int gate_k = 512;
    static constexpr int shared_k = weight_k;
    static constexpr int projection_slots = 2;
    static constexpr int first_coeff_cluster = 16;
    static constexpr int cached_hc_panels = 32;
};

// Compile-time metadata for the five handoff points in the resident 40-layer
// spine. No object of these types is materialized on a hot path.
enum class StageBoundary : uint8_t {
    ReuseMla,
    SourceMla,
    H0AndRouteC,
    MoECompute,
    H1AndNextPrime,
};

enum StageOwnerMask : uint8_t {
    kStageOwnerCube = 1u << 0,
    kStageOwnerVectorV0 = 1u << 1,
    kStageOwnerVectorV1 = 1u << 2,
    kStageOwnerVectors = kStageOwnerVectorV0 | kStageOwnerVectorV1,
    kStageOwnerAll = kStageOwnerCube | kStageOwnerVectors,
};

enum StageBankMask : uint8_t {
    kStageBankNone = 0,
    kStageBankAttention = 1u << 0,
    kStageBankSource = 1u << 1,
    kStageBankRoute = 1u << 2,
    kStageBankFfn = 1u << 3,
    kStageBankNext = 1u << 4,
};

constexpr unsigned stage_fft_bit(int id) { return 1u << id; }

template <StageBoundary Boundary>
struct StageHandoff;

template <>
struct StageHandoff<StageBoundary::ReuseMla> {
    static constexpr StageBoundary boundary = StageBoundary::ReuseMla;
    static constexpr uint8_t owner_mask = kStageOwnerVectors;
    static constexpr unsigned entry_live_ffts = 0;
    static constexpr unsigned exit_retired_ffts = 0;
    static constexpr uint8_t entry_free_l1 = kStageBankAttention;
    static constexpr uint8_t exit_free_l1 = kStageBankSource;
    static constexpr uint8_t entry_free_ub = kStageBankAttention;
    static constexpr uint8_t exit_free_ub = kStageBankSource;
};

template <>
struct StageHandoff<StageBoundary::SourceMla> {
    static constexpr StageBoundary boundary = StageBoundary::SourceMla;
    static constexpr uint8_t owner_mask = kStageOwnerVectors;
    static constexpr unsigned entry_live_ffts = stage_fft_bit(GlobalFftsMap::dictionary);
    static constexpr unsigned exit_retired_ffts = stage_fft_bit(GlobalFftsMap::dictionary);
    static constexpr uint8_t entry_free_l1 = kStageBankSource;
    static constexpr uint8_t exit_free_l1 = kStageBankRoute;
    static constexpr uint8_t entry_free_ub = kStageBankSource;
    static constexpr uint8_t exit_free_ub = kStageBankRoute;
};

template <>
struct StageHandoff<StageBoundary::H0AndRouteC> {
    static constexpr StageBoundary boundary = StageBoundary::H0AndRouteC;
    static constexpr uint8_t owner_mask = kStageOwnerAll;
    static constexpr unsigned entry_live_ffts = stage_fft_bit(GlobalFftsMap::dictionary);
    static constexpr unsigned exit_retired_ffts = stage_fft_bit(GlobalFftsMap::gate) |
                                                  stage_fft_bit(GlobalFftsMap::shared);
    static constexpr uint8_t entry_free_l1 = kStageBankRoute;
    static constexpr uint8_t exit_free_l1 = kStageBankFfn;
    static constexpr uint8_t entry_free_ub = kStageBankRoute;
    static constexpr uint8_t exit_free_ub = kStageBankFfn;
};

template <>
struct StageHandoff<StageBoundary::MoECompute> {
    static constexpr StageBoundary boundary = StageBoundary::MoECompute;
    static constexpr uint8_t owner_mask = kStageOwnerAll;
    static constexpr unsigned entry_live_ffts = stage_fft_bit(GlobalFftsMap::plan);
    static constexpr unsigned exit_retired_ffts = stage_fft_bit(GlobalFftsMap::activation);
    static constexpr uint8_t entry_free_l1 = kStageBankFfn;
    static constexpr uint8_t exit_free_l1 = kStageBankNext;
    static constexpr uint8_t entry_free_ub = kStageBankFfn;
    static constexpr uint8_t exit_free_ub = kStageBankNext;
};

template <>
struct StageHandoff<StageBoundary::H1AndNextPrime> {
    static constexpr StageBoundary boundary = StageBoundary::H1AndNextPrime;
    static constexpr uint8_t owner_mask = kStageOwnerAll;
    static constexpr unsigned entry_live_ffts = stage_fft_bit(GlobalFftsMap::wire_posted);
    static constexpr unsigned exit_retired_ffts = stage_fft_bit(GlobalFftsMap::wire_posted);
    static constexpr uint8_t entry_free_l1 = kStageBankNext;
    static constexpr uint8_t exit_free_l1 = kStageBankAttention;
    static constexpr uint8_t entry_free_ub = kStageBankNext;
    static constexpr uint8_t exit_free_ub = kStageBankAttention;
};

#ifdef __CCE_AICORE__
#define DSV41_STAGE_HANDOFF_INLINE __aicore__ inline
#else
#define DSV41_STAGE_HANDOFF_INLINE inline
#endif
template <StageBoundary Boundary>
DSV41_STAGE_HANDOFF_INLINE constexpr void stage_handoff() {
    static_assert(StageHandoff<Boundary>::owner_mask != 0);
    static_assert(StageHandoff<Boundary>::entry_free_l1 != kStageBankNone);
    static_assert(StageHandoff<Boundary>::exit_free_l1 != kStageBankNone);
    static_assert(StageHandoff<Boundary>::entry_free_ub != kStageBankNone);
    static_assert(StageHandoff<Boundary>::exit_free_ub != kStageBankNone);
}
#undef DSV41_STAGE_HANDOFF_INLINE

// Cross-stage FFTS values are distinct in the live global generation.  Local
// values are checked only against the global values that share their lifetime.
static_assert(GlobalFftsMap::plan != GlobalFftsMap::activation);
static_assert(GlobalFftsMap::activation != GlobalFftsMap::dictionary);
static_assert(GlobalFftsMap::dictionary != GlobalFftsMap::gate);
static_assert(GlobalFftsMap::gate != GlobalFftsMap::shared);
static_assert(GlobalFftsMap::shared != GlobalFftsMap::wire_posted);
static_assert(GlobalTopology::shared_owner_count + GlobalTopology::gate_owner_count +
                  GlobalTopology::route_reserved_count == GlobalTopology::cluster_count);
static_assert(GlobalTopology::gate_owner_first == GlobalTopology::shared_owner_count);
static_assert(GlobalTopology::route_owner_count + GlobalTopology::route_reserved_count ==
              GlobalTopology::cluster_count);
static_assert(GlobalTopology::hc_cluster_first == 0 &&
              GlobalTopology::hc_cluster_count == GlobalTopology::cluster_count);
static_assert(GlobalTopology::route_role_slots == GlobalTopology::hc_role_slots);
static_assert(GlobalTopology::onehop_lane_first == 0 &&
              GlobalTopology::onehop_lane_count == GlobalTopology::vector_lanes);
static_assert(GlobalTopology::selector_cluster_first + GlobalTopology::selector_cluster_count ==
              GlobalTopology::activation_cluster_first);
static_assert(GlobalTopology::activation_cluster_first + GlobalTopology::activation_cluster_count <=
              GlobalTopology::cluster_count);
static_assert(GlobalTopology::vector_lanes == 64 && GlobalTopology::total_lanes == 96);
static_assert(GlobalRingContract::onehop_bank_count == 4);
static_assert(GlobalRingContract::hc640_bank_count == 2);
static_assert(GlobalRingContract::onehop_row_pairs * 2 == kStepRows);
static_assert(GlobalRingContract::consumers_per_group == 8);
static_assert(GlobalRingContract::hc80_hops == 80);
static_assert(GlobalRingContract::hc80_producer_slots == GlobalTopology::tp_world_size);
static_assert(GlobalRingContract::onehop_consumer_slots == GlobalTopology::vector_lanes);
static_assert(GlobalRingContract::window_ready_slots == 64);
static_assert(GlobalRingContract::window_read_done_slots == 64);
static_assert(GlobalRingContract::hc80_wire_bytes ==
              std::size_t{kStepRows} * kHiddenSize * sizeof(uint16_t));
static_assert(GlobalRingContract::square_row_words == 512);
static_assert(GlobalRingContract::lease_depth == 2);
static_assert(GlobalRingContract::hc_epoch_layer_stride == 2);
static_assert(RouteCLocalContract::weight_panels == 5);
static_assert(RouteCLocalContract::gate_weight_step * RouteCLocalContract::weight_panels == 327680);
static_assert(RouteCLocalContract::shared_panel_bytes * RouteCLocalContract::weight_panels == 168960);
static_assert(RouteCLocalContract::shared_l1 +
                  RouteCLocalContract::shared_panel_bytes * RouteCLocalContract::weight_panels <=
              kAicL1Bytes);
static_assert(GlobalIntraFlags::hc_producer_local != GlobalFftsMap::sync_aic_flag);
static_assert(GlobalIntraFlags::hc_producer_local != GlobalFftsMap::sync_aiv_only_all);
static_assert(GlobalIntraFlags::hc_h1_local != GlobalIntraFlags::hc_async_norm_local);
static_assert(GlobalIntraFlags::done_local != GlobalIntraFlags::cube_forward_local);
static_assert((kStageOwnerVectors & kStageOwnerCube) == 0);
static_assert((kStageOwnerAll & kStageOwnerVectors) == kStageOwnerVectors);
static_assert(StageHandoff<StageBoundary::ReuseMla>::boundary == StageBoundary::ReuseMla);
static_assert(StageHandoff<StageBoundary::SourceMla>::boundary == StageBoundary::SourceMla);
static_assert(StageHandoff<StageBoundary::H0AndRouteC>::boundary == StageBoundary::H0AndRouteC);
static_assert(StageHandoff<StageBoundary::MoECompute>::boundary == StageBoundary::MoECompute);
static_assert(StageHandoff<StageBoundary::H1AndNextPrime>::boundary == StageBoundary::H1AndNextPrime);
static_assert((StageHandoff<StageBoundary::SourceMla>::entry_live_ffts &
               StageHandoff<StageBoundary::ReuseMla>::exit_retired_ffts) == 0);
static_assert((StageHandoff<StageBoundary::H0AndRouteC>::entry_live_ffts &
               StageHandoff<StageBoundary::SourceMla>::exit_retired_ffts) ==
              StageHandoff<StageBoundary::SourceMla>::exit_retired_ffts);
static_assert((StageHandoff<StageBoundary::MoECompute>::entry_live_ffts &
               StageHandoff<StageBoundary::H0AndRouteC>::exit_retired_ffts) == 0);
static_assert((StageHandoff<StageBoundary::H1AndNextPrime>::entry_live_ffts &
               StageHandoff<StageBoundary::MoECompute>::exit_retired_ffts) == 0);
static_assert((StageHandoff<StageBoundary::ReuseMla>::entry_free_l1 &
               StageHandoff<StageBoundary::H1AndNextPrime>::exit_free_l1) != 0);
static_assert((StageHandoff<StageBoundary::ReuseMla>::entry_free_ub &
               StageHandoff<StageBoundary::H1AndNextPrime>::exit_free_ub) != 0);

}  // namespace dsv41_k7
