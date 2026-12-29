#pragma once

#include "engram_device_s8.hpp"
#include "kernels/mk_aux_engram_resident.hpp"
#include <dsv41_k7/comm_if.hpp>

namespace dsv41_k7::engram {

__aicore__ void prepare_layer_lookup(const __gm__ LayerPacket &packet, int cluster, int role)
{
#ifdef __DAV_VEC__
    const auto &lookup = *reinterpret_cast<__gm__ const LookupArgs *>(packet.lookup);
    constexpr int Workers = comm::kHcSidecarFirst;
    static_assert(Workers == 2 * kFeatures);
    const int worker = comm::hc_streaming_lane(cluster, role);
    // Assign the 24 features to workers 24..47 (V0 9..23 + V1 15..23):
    // 100% disjoint from V0 0..7 Top6 selectors (workers 15..22) and V1 8..12
    // SharedActivation owners (workers 8..12), cutting remote HCCS DMAs 4x.
    if (worker >= kFeatures && worker < Workers)
        lookup_feature_worker(lookup, cluster, role, worker - kFeatures);
#endif
}

__aicore__ void prepare_layer_projection(const __gm__ LayerPacket &packet)
{
#ifdef __DAV_CUBE__
    const auto &exchange = *reinterpret_cast<__gm__ const dsv41::aux::EngramArgs *>(packet.exchange);
    dsv41::aux::engram_project::project_with_value_slot(
        reinterpret_cast<__gm__ int64_t *>(exchange.project),
        reinterpret_cast<__gm__ bfloat16_t *>(exchange.owned_value_slot));
#endif
}

__aicore__ void finish_layer(const __gm__ LayerPacket &packet)
{
    const auto &lookup = *reinterpret_cast<__gm__ const LookupArgs *>(packet.lookup);
    const auto &exchange = *reinterpret_cast<__gm__ const dsv41::aux::EngramArgs *>(packet.exchange);
    auto *epoch = reinterpret_cast<__gm__ uint32_t *>(packet.epoch_base);
    const auto generation = static_cast<uint32_t>(__builtin_cce_ld_dev(epoch, 0));
    // All interior sends, stats, gate and apply are vector operations.
    // The fresh HC projection is the next Cube reader of the residual.
    dsv41::aux::run_engram<true, true>(exchange, generation + lookup.bank);
#ifdef __DAV_VEC__
    if (get_subblockid() == 0) set_intra_block(PIPE_S, 12);
#else
    wait_intra_block(PIPE_S, 12);
    dsb(DSB_DDR);
#endif
}

}  // namespace dsv41_k7::engram
