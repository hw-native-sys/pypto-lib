#include "target_cache.hpp"

#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace dsv41_k7::runtime {
namespace {
constexpr char kCheckpoint[] = "74b0686a3d2891980d5e303251b075a3bccae2c2ff650747db2620a649b98fa8";
constexpr char kAgentX[] = "b46a581365905b9247de54673933fb0998529d38f0bc044850f0c2e6353372cf";
constexpr char kRepoCoding[] = "429f8a5166b188fb62449855e54eff35a05daea84537b953dc00de63291ae125";
constexpr uint32_t kWindow = 128, kWindowRow = 544, kCompressedRow = 320, kIndexRow = 68;
constexpr uint32_t kCompressorRing = 8, kCompressorWidth = 1024, kPaddedRows = 16;
constexpr uint32_t kC1APageRows = 128, kC2APageRows = 64, kSources = 4;
}  // namespace

TargetCacheImage plan_target_cache(const std::filesystem::path &manifest, uint32_t rank)
{
    if (rank >= kTpWorldSize) throw std::invalid_argument("Invalid TP8 cache rank");
    std::ifstream stream(manifest);
    if (!stream) throw std::runtime_error("Cannot open 16K native cache manifest");
    const auto data = nlohmann::json::parse(stream);
    using U = uint32_t;
    const TargetStateCoverage coverage{
        data.at("position").get<U>(), data.at("active_rows").get<U>(),
        data.at("window_committed").get<U>(), data.at("source_committed").get<U>(),
        data.at("draft_committed").get<U>(),
    };
    validate_target_state(coverage);
    const auto capacity = data.at("history_capacity").get<U>();
    const auto prompt = data.at("prompt_sha256").get<std::string>();
    if (coverage.position != 16384 || data.at("kind") != "committed_prefill" ||
        data.at("checkpoint_index") != kCheckpoint || (prompt != kRepoCoding && prompt != kAgentX) ||
        !data.at("verification_ids").is_array() || data.at("verification_ids").size() != kStepRows ||
        data.at("lineage") != "committed_prefill_plus_recorded_verification_ids" ||
        capacity < coverage.position + kStepRows || capacity > 32768 || capacity % kC1APageRows)
        throw std::runtime_error("Expected committed real 1017 AgentX or Repo Coding state at the 16K boundary");

    const auto &ranks = data.at("ranks");
    if (!ranks.is_array() || ranks.size() != kTpWorldSize) throw std::runtime_error("Incomplete TP8 cache");
    const auto &entry = ranks.at(rank);
    const std::string filename = "rank" + std::to_string(rank) + ".bin";
    if (entry.at("rank") != rank || entry.at("file") != filename) throw std::runtime_error("Wrong TP8 cache rank");

    struct Layout {
        const char *name;
        const char *dtype;
        uint32_t item_bytes;
        std::vector<uint32_t> shape;
    };
    const std::array<Layout, kTargetCacheBlocks> layouts{{
        {"cache", "|u1", 1, {kTargetLayers, 2, kWindow, kWindowRow}},
        {"cmp", "|u1", 1, {kSources, capacity + kPaddedRows, kCompressedRow}},
        {"idx", "|u1", 1, {kSources, capacity + kPaddedRows, kIndexRow}},
        {"ring", "<f4", 4, {kSources, kCompressorRing, kCompressorWidth}},
        {"pages", "<i4", 4, {kSources, capacity / kC2APageRows}},
        {"draft_cache", "|u1", 1, {kDraftLayers, 2, kWindow, kWindowRow}},
    }};
    TargetCacheImage image{coverage, capacity, manifest.parent_path() / filename, {}, 0};
    for (size_t i = 0; i < layouts.size(); ++i) {
        const auto &layout = layouts[i];
        const auto &component = entry.at("components").at(layout.name);
        uint64_t extent = layout.item_bytes;
        for (const auto axis : layout.shape) extent *= axis;
        const auto offset = (image.bytes + 63) & ~uint64_t{63};
        if (component.at("shape").get<std::vector<U>>() != layout.shape || component.at("dtype") != layout.dtype ||
            component.at("offset") != offset || component.at("bytes") != extent)
            throw std::runtime_error(std::string("Wrong committed cache layout for ") + layout.name);
        image.blocks[i] = {offset, extent};
        image.bytes = offset + extent;
    }
    if (std::filesystem::file_size(image.path) != image.bytes)
        throw std::runtime_error("Wrong committed rank cache file extent");
    return image;
}

std::array<uint64_t, kTargetCacheBlocks> upload_target_cache(const TargetCacheImage &image,
                                                            uint64_t device_address, size_t bytes)
{
    validate_target_state(image.coverage);
    if (!device_address || device_address % 64 || !image.bytes || bytes < image.bytes ||
        image.bytes > std::numeric_limits<uint64_t>::max() - device_address)
        throw std::invalid_argument("Missing aligned device allocation for the complete rank cache");
    std::array<uint64_t, kTargetCacheBlocks> addresses{};
    for (size_t i = 0; i < addresses.size(); ++i) {
        const auto range = image.blocks[i];
        if (!range.bytes || range.offset % 64 || range.offset > image.bytes || range.bytes > image.bytes - range.offset)
            throw std::invalid_argument("Invalid cache component range");
        addresses[i] = device_address + range.offset;
    }
    const WeightView view(image.path, image.bytes, 0, image.bytes);
    const auto rc = aclrtMemcpy(reinterpret_cast<void *>(device_address), bytes, view.data(), view.size(),
                                ACL_MEMCPY_HOST_TO_DEVICE);
    if (rc != ACL_SUCCESS) throw std::runtime_error("Native rank cache upload ACL " + std::to_string(rc));
    return addresses;
}

}  // namespace dsv41_k7::runtime
