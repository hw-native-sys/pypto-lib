#include "target_rank.hpp"
#include "reuse_v2_pack.hpp"
#include "source_index_archive.hpp"
#include <fstream>
#include "target_stage_bindings.hpp"
#include "engram_window.hpp"
#include "engine_host.hpp"

#include <dsv41_k7/engram_if.hpp>
#include "platform_comm/comm_context.h"
#include <rt_external_device.h>
#include <chrono>
#include <cstdio>
#include <future>
#include <stdexcept>

namespace dsv41_k7::runtime {
namespace {

void check(aclError status, const char *operation)
{
    if (status != ACL_SUCCESS)
        throw std::runtime_error(std::string(operation) + " ACL " + std::to_string(status));
}

constexpr uint64_t kW13Payload = kTargetLayers * kW13CompactLayerBytes;
constexpr uint64_t kW13Scales = kTargetLayers * kW13CompactLayerScaleBytes;
constexpr size_t kW2Packets = kTargetLayers * kW2BurstLayerBytes;
constexpr size_t kMutableWindowBytes = 16 * 1024 * 1024;
constexpr size_t kEmbeddingBytes = size_t{draft::kVocabPerRank} * kHiddenSize * sizeof(uint16_t);
constexpr size_t kEmbeddingOffset = kMutableWindowBytes;
constexpr size_t kEngramOffset = kEmbeddingOffset + kEmbeddingBytes;
static_assert(kEngramOffset % 4096 == 0);

}  // namespace

void require_rank_filepin(const Weights &weights)
{
    const auto* opt_in = std::getenv("DSV41_ALLOW_DISK_WEIGHTS");
    const bool allow_disk = weights.disk_weights() || (opt_in && std::strcmp(opt_in, "1") == 0);
    if (!allow_disk && weights.filepin_tensor_count() != weights.tensor_count())
        throw std::runtime_error("All 1017 Target and Draft carrier files must resolve through pto-filepin");
    for (uint32_t rank = 0; rank < kTpWorldSize; ++rank) {
        if (!weights.accepts_engram_carrier(rank))
            throw std::runtime_error("Every Engine rank needs an approved 1017 Engram slab");
    }
}

size_t target_hc80_ipc_offset()
{
    return (kEngramOffset + engram::kSlabBytes + 127) & ~size_t{127};
}
size_t target_rank_ipc_bytes() { return target_hc80_ipc_offset() + sizeof(TargetHc80Ring); }

StagedTargetRank::StagedTargetRank(const Weights &weights, const TargetCacheImage &cache, uint32_t rank, bool draft_strips,
                                   bool keep_reuse_reference)
    : rank_(rank), keep_reuse_reference_(keep_reuse_reference)
{
    require_rank_filepin(weights);
    if (rank >= kTpWorldSize || cache.path.filename() != ("rank" + std::to_string(rank) + ".bin"))
        throw std::invalid_argument("Rank must restore its own 1017 prefill cache");
    check(aclrtGetCurrentContext(&context_), "Read staged rank ACL context");
    if (!context_) throw std::invalid_argument("A staged rank requires a current ACL context");
    try {
        const auto t_start = std::chrono::steady_clock::now();
        const auto sec = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count(); };
        const auto weight_plan = plan_target_weights(weights);
        for (size_t layer = 0; layer < weight_plan.size(); ++layer) {
            const auto &bank = weight_plan[layer];
            if(reuse_mla(layer)) {
                const auto packed=pack_target_reuse_v2(weights,rank_,bank);
                dense_[layer].emplace("reuse_v2", DraftDeviceBuffer{upload(packed.data(),packed.size()),packed.size()});
            }
            if (!bank.source.empty()) {
                const auto packed = pack_target_source_v2(weights,rank_,bank);
                dense_[layer].emplace("source_v2", DraftDeviceBuffer{upload(packed.data(),packed.size()),packed.size()});
            }
            for (const auto *slices : {&bank.dense, &bank.source, &bank.engram}) {
                for (const auto &slice : *slices) {
                    const std::string name(slice.tensor);
                    if (reuse_mla(layer) && !keep_reuse_reference_ && reuse_v2::component(name)) continue;
                    const bool hc = name == "hc_attn_fn" || name == "hc_ffn_fn";
                    const auto bytes = hc ? kTargetHcShardBytes : slice.bytes;
                    const auto address = allocate(bytes);
                    if (hc) upload_target_hc640(weights, rank_, slice, address, bytes);
                    else upload_target_weight(weights, rank_, slice, address, bytes);
                    dense_[layer].emplace(name, DraftDeviceBuffer{address, bytes});
                    if (hc) {
                        const auto full = allocate(slice.bytes);
                        upload_target_weight(weights, rank_, slice, full, slice.bytes);
                        dense_[layer].emplace(name + "_full", DraftDeviceBuffer{full, slice.bytes});
                    }
                }
            }
        }
        if (rank_ == 0) { std::printf("STAGE_R0 dense=%.2fs\n", sec()); std::fflush(stdout); }
        const W13RecordBuffer w13{reinterpret_cast<void *>(allocate(kW13Payload + kW13Scales)),
                                  kW13Payload + kW13Scales};
        w13_stats_ = load_target_w13_records(weights, rank_, w13);
        if (rank_ == 0) { std::printf("STAGE_R0 w13=%.2fs\n", sec()); std::fflush(stdout); }
        for (size_t layer = 0; layer < w13_.size(); ++layer)
            w13_[layer] = {static_cast<uint8_t *>(w13.data) + layer * kW13RecordLayerBytes,
                           kW13RecordLayerBytes};
        const W2BurstDeviceBuffer w2{reinterpret_cast<void *>(allocate(kW2Packets)), kW2Packets};
        w2_stats_ = load_target_w2_burst(weights, rank_, 0, kTargetLayers, w2);
        if (rank_ == 0) { std::printf("STAGE_R0 w2=%.2fs\n", sec()); std::fflush(stdout); }
        if (w13_stats_.experts != kTargetLayers * kTargetExperts ||
            w2_stats_.experts != kTargetLayers * kTargetExperts ||
            w13_stats_.uploaded_bytes != kW13Payload + kW13Scales ||
            w2_stats_.uploaded_bytes != kW2Packets)
            throw std::runtime_error("Incomplete Target expert-bank staging");
        for (size_t layer = 0; layer < w2_.size(); ++layer)
            w2_[layer] = {static_cast<std::byte *>(w2.data) + layer * kW2BurstLayerBytes, kW2BurstLayerBytes};

        draft_ = std::make_unique<DraftBinder>(weights, rank_, draft_strips);
        if (rank_ == 0) { std::printf("STAGE_R0 draft=%.2fs\n", sec()); std::fflush(stdout); }
        cache_allocation_ = allocate(cache.bytes);
        cache_capacity_ = cache.bytes;
        restore_cache(cache);
        if (rank_ == 0) { std::printf("STAGE_R0 cache=%.2fs\n", sec()); std::fflush(stdout); }
        routed_descriptors_ = allocate(2 * kTargetLayers * target_expert_descriptor_bytes());
    } catch (...) {
        release();
        throw;
    }
}

StagedTargetRank::~StagedTargetRank() { release(); }

uint64_t StagedTargetRank::allocate(size_t bytes)
{
    void *ptr = nullptr;
    check(aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "Allocate staged-rank HBM");
    try { allocations_.push_back(ptr); } catch (...) { aclrtFree(ptr); throw; }
    return reinterpret_cast<uint64_t>(ptr);
}

uint64_t StagedTargetRank::upload(const void *data, size_t bytes)
{
    const auto address = allocate(bytes);
    check(aclrtMemcpy(reinterpret_cast<void *>(address), bytes, data, bytes, ACL_MEMCPY_HOST_TO_DEVICE),
          "Upload staged-rank data");
    return address;
}

uint64_t StagedTargetRank::reserve(size_t bytes)
{
    const auto address = allocate(bytes);
    check(aclrtMemset(reinterpret_cast<void *>(address), bytes, 0, bytes), "Clear staged-rank workspace");
    return address;
}

void StagedTargetRank::restore_cache(const TargetCacheImage &image)
{
    if (image.path.filename() != ("rank" + std::to_string(rank_) + ".bin"))
        throw std::invalid_argument("Rank must restore its own 1017 prefill cache");
    cache_ = upload_target_cache(image, cache_allocation_, cache_capacity_);
    // The 16K committed image is immutable across the timed decode steps.
    // Promote writes only the suffix, leaving these packed panels valid.
    if (image.path != source_archive_image_) {
        const auto& raw = image.blocks[static_cast<size_t>(TargetCacheBlock::kIndex)];
        const auto& table = image.blocks[static_cast<size_t>(TargetCacheBlock::kPages)];
        std::ifstream stream(image.path, std::ios::binary);
        auto records = std::vector<uint8_t>(raw.bytes);
        auto pages = std::vector<int32_t>(table.bytes / sizeof(int32_t));
        stream.seekg(raw.offset);
        if (!stream.read(reinterpret_cast<char*>(records.data()), raw.bytes))
            throw std::runtime_error("Cannot read committed Source index records");
        stream.seekg(table.offset);
        if (!stream.read(reinterpret_cast<char*>(pages.data()), table.bytes))
            throw std::runtime_error("Cannot read committed Source pages");
        std::vector<uint8_t> packed;
        for (int bank = 0; bank < kSourceArchiveBanks; ++bank) {
            const int ratio = bank == 3 ? 1 : 2;
            packed.resize(source_archive_bytes(image.coverage.position, ratio));
            const size_t record_base = size_t(bank) * (image.history_capacity + 16) * kSourceIndexRecord;
            const size_t page_base = size_t(bank) * (image.history_capacity / 64);
            const bool ok = pack_source_archive_bank(packed.data(), records.data() + record_base,
                pages.data() + page_base, image.history_capacity, image.coverage.position, ratio);
            if (ok && image.coverage.position==kSourceRollingSeed) append_source_rotation(packed,ratio);
            source_archives_[bank] = ok ? upload(packed.data(),packed.size()) : 0;
        }
        source_archive_position_ = image.coverage.position;
        source_archive_image_ = image.path;
    }

}

void StagedTargetRank::stage_ipc(const Weights &weights, const IpcMesh::Bases &peer_windows,
                                size_t window_bytes)
{
    if (shard_bases_ || window_bytes < target_rank_ipc_bytes())
        throw std::invalid_argument("Invalid Engine rank window install");
    const auto &embedding = weights.tensor("target_embedding_weight");
    if (embedding.bytes != kTpWorldSize * kEmbeddingBytes)
        throw std::invalid_argument("Incorrect 1017 rank-local embedding extent");
    IpcMesh::Bases embeddings{};
    CommContext context{};
    context.rankId = rank_;
    context.rankNum = kTpWorldSize;
    context.winSize = window_bytes;
    for (uint32_t peer = 0; peer < peer_windows.size(); ++peer) {
        const auto base = peer_windows[peer];
        if (!base || base % 128 || base > UINT64_MAX - window_bytes)
            throw std::invalid_argument("Invalid imported peer window");
        embeddings[peer] = base + kEmbeddingOffset;
        context.windowsIn[peer] = base;
        context.windowsOut[peer] = base;
    }
    local_window_ = peer_windows[rank_];
    reset_ipc();
    const auto view = weights.rank_view("target_embedding_weight", rank_, 0, kEmbeddingBytes);
    check(aclrtMemcpy(reinterpret_cast<void *>(embeddings[rank_]), kEmbeddingBytes,
                      view.data(), view.size(), ACL_MEMCPY_HOST_TO_DEVICE), "Install IPC embedding shard");
    const auto bases = allocate(sizeof(engram::ShardBases));
    const auto slab = weights.engram_path(rank_);
    if (!weights.accepts_engram_carrier(rank_))
        throw std::runtime_error("Engram requires an approved 1017 slab");
    const auto t_eng = std::chrono::steady_clock::now();
    const char* fallback = weights.routed_nz() ? nullptr : slab.c_str();
    check(dsv41_upload_engram_ipc(fallback, rank_, peer_windows.data(), window_bytes, kEngramOffset, bases),
          "Install rank Engram shard and peer pointers");
    if (rank_ == 0) {
        std::printf("STAGE_R0 engram=%.2fs\n",
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t_eng).count());
        std::fflush(stdout);
    }
    embedding_bases_ = upload(embeddings.data(), sizeof(embeddings));
    communication_context_ = upload(&context, sizeof(context));
    shard_bases_ = bases;
}

void StagedTargetRank::reset_ipc()
{
    if (!local_window_) throw std::invalid_argument("No local IPC window to reset");
    check(aclrtMemset(reinterpret_cast<void *>(local_window_), kMutableWindowBytes, 0, kMutableWindowBytes),
          "Initialize local mutable IPC prefix");
    check(aclrtMemset(reinterpret_cast<void *>(local_window_ + target_hc80_ipc_offset()),
                     offsetof(TargetHc80Ring, wire), 0, offsetof(TargetHc80Ring, wire)),
          "Clear Target HC80 Ready, Done, and Fault");
}

const DraftDeviceBuffer &StagedTargetRank::weight(uint32_t layer, const std::string &name) const
{
    return dense_.at(layer).at(name);
}

void StagedTargetRank::bind_routed(uint32_t layer, TargetMoeInputs &moe)
{
    const auto bytes = target_expert_descriptor_bytes();
    const auto address = routed_descriptors_ + 2 * layer * bytes;
    bind_target_w13_records(moe, w13_.at(layer), address, bytes);
    bind_target_w2_burst(moe, w2_.at(layer), address + bytes, bytes);

}

uint64_t StagedTargetRank::prepare_hc_notice(aclrtStream stream)
{
    if (!hc_notice_) {
        check(aclrtCntNotifyCreate(&hc_notice_, 0), "Create rank HC notice");
        try {
            check(aclrtCntNotifyGetId(hc_notice_, &hc_notice_id_), "Get rank HC notice ID");
            rtDevResInfo mapping{0, RT_PROCESS_CP1, RT_RES_TYPE_STARS_CNT_NOTIFY_RECORD, hc_notice_id_, 0};
            uint32_t bytes = 0;
            rtDevResAddrInfo info{&hc_notice_address_, &bytes};
            check(rtGetDevResAddress(&mapping, &info), "Get device rank HC notice address");
            if (!hc_notice_address_ || hc_notice_address_ % 32 || bytes < sizeof(uint32_t))
                throw std::runtime_error("Bad rank HC notice address");
        } catch (...) {
            if (hc_notice_address_) {
                rtDevResInfo mapping{0, RT_PROCESS_CP1, RT_RES_TYPE_STARS_CNT_NOTIFY_RECORD, hc_notice_id_, 0};
                rtReleaseDevResAddress(&mapping);
            }
            aclrtCntNotifyDestroy(hc_notice_);
            hc_notice_ = nullptr;
            hc_notice_address_ = 0;
            throw;
        }
    }
    check(aclrtCntNotifyReset(hc_notice_, stream), "Reset rank HC notice");
    return hc_notice_address_;
}

void StagedTargetRank::release() noexcept
{
    aclrtContext previous{};
    aclrtGetCurrentContext(&previous);
    if (context_ && aclrtSetCurrentContext(context_) == ACL_SUCCESS) {
        draft_.reset();
        if (hc_notice_) {
            rtDevResInfo mapping{0, RT_PROCESS_CP1, RT_RES_TYPE_STARS_CNT_NOTIFY_RECORD, hc_notice_id_, 0};
            rtReleaseDevResAddress(&mapping);
            aclrtCntNotifyDestroy(hc_notice_);
            hc_notice_ = nullptr;
        }
        for (auto it = allocations_.rbegin(); it != allocations_.rend(); ++it) aclrtFree(*it);
        allocations_.clear();
    }
    if (previous) aclrtSetCurrentContext(previous);
}

StagedTargetRanks stage_target_ranks(const EngineMesh &mesh, const Weights &weights,
                                    const std::filesystem::path &cache_manifest, bool draft_strips)
{
    require_rank_filepin(weights);
    std::array<TargetCacheImage, kTpWorldSize> caches;
    for (uint32_t rank = 0; rank < caches.size(); ++rank)
        caches[rank] = plan_target_cache(cache_manifest, rank);
    std::array<std::future<std::unique_ptr<StagedTargetRank>>, kTpWorldSize> uploads;
    for (uint32_t rank = 0; rank < caches.size(); ++rank) {
        uploads[rank] = std::async(std::launch::async, [&, rank] {
            mesh.select(rank);
            auto stage = std::make_unique<StagedTargetRank>(weights, caches[rank], rank, draft_strips);
            stage->stage_ipc(weights, mesh.windows().bases(rank), mesh.windows().bytes());
            return stage;
        });
    }
    StagedTargetRanks stages;
    std::exception_ptr error;
    for (uint32_t rank = 0; rank < stages.size(); ++rank) {
        try { stages[rank] = uploads[rank].get(); } catch (...) { if (!error) error = std::current_exception(); }
    }
    if (error) std::rethrow_exception(error);
    mesh.synchronize(3000);
    return stages;
}

}  // namespace dsv41_k7::runtime
