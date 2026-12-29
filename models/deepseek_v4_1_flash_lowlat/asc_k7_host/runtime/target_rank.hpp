#pragma once

#include <array>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "ipc_mesh.hpp"
#include "target_cache.hpp"
#include "target_layer_packets.hpp"

namespace dsv41_k7::runtime {

class EngineMesh;

void require_rank_filepin(const Weights &weights);
size_t target_rank_ipc_bytes();
size_t target_hc80_ipc_offset();

// Each object is created and staged on its rank's selected ACL context.
// The caller synchronizes any stream that references it before destruction.
class StagedTargetRank {
public:
    StagedTargetRank(const Weights &weights, const TargetCacheImage &cache, uint32_t rank, bool draft_strips = false,
                     bool keep_reuse_reference = false);
    ~StagedTargetRank();
    StagedTargetRank(const StagedTargetRank &) = delete;
    StagedTargetRank &operator=(const StagedTargetRank &) = delete;

    const DraftDeviceBuffer &weight(uint32_t layer, const std::string &name) const;
    bool keep_reuse_reference() const { return keep_reuse_reference_; }
    uint64_t cache(TargetCacheBlock block) const { return cache_.at(static_cast<size_t>(block)); }
    uint64_t upload(const void *data, size_t bytes);
    uint64_t source_archive(size_t bank) const { return source_archives_.at(bank); }
    uint32_t source_archive_position() const { return source_archive_position_; }
    uint64_t reserve(size_t bytes);
    void restore_cache(const TargetCacheImage &image);
    void bind_routed(uint32_t layer, TargetMoeInputs &moe);
    void stage_ipc(const Weights &weights, const IpcMesh::Bases &peer_windows, size_t window_bytes);
    void reset_ipc();
    DraftBinder &draft() { return *draft_; }
    uint64_t shard_bases() const { return shard_bases_; }
    uint64_t embedding_bases() const { return embedding_bases_; }
    uint64_t communication_context() const { return communication_context_; }
    uint64_t prepare_hc_notice(aclrtStream stream);
    const W13LoadStats &w13_stats() const { return w13_stats_; }
    const W2LoadStats &w2_stats() const { return w2_stats_; }

private:
    uint64_t allocate(size_t bytes);
    void release() noexcept;

    uint32_t rank_;
    bool keep_reuse_reference_;
    aclrtContext context_{};
    std::vector<void *> allocations_;
    std::array<std::unordered_map<std::string, DraftDeviceBuffer>, kTargetLayers> dense_;
    std::array<W13RecordBuffer, kTargetLayers> w13_{};
    std::array<W2BurstDeviceBuffer, kTargetLayers> w2_{};
    std::unique_ptr<DraftBinder> draft_;
    std::array<uint64_t, kTargetCacheBlocks> cache_{};
    std::array<uint64_t, 4> source_archives_{};
    std::filesystem::path source_archive_image_;
    uint32_t source_archive_position_{};
    uint64_t cache_allocation_{};
    size_t cache_capacity_{};
    uint64_t shard_bases_{};
    uint64_t embedding_bases_{};
    uint64_t communication_context_{};
    uint64_t local_window_{};
    uint64_t routed_descriptors_{};
    aclrtCntNotify hc_notice_{};
    uint64_t hc_notice_address_{};
    uint32_t hc_notice_id_{};
    W13LoadStats w13_stats_{};
    W2LoadStats w2_stats_{};
};

using StagedTargetRanks = std::array<std::unique_ptr<StagedTargetRank>, kTpWorldSize>;
StagedTargetRanks stage_target_ranks(const EngineMesh &mesh, const Weights &weights,
                                    const std::filesystem::path &cache_manifest, bool draft_strips = false);

}  // namespace dsv41_k7::runtime
