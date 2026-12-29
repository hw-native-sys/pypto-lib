#include "nz_pack.hpp"
#include "runtime/w13_loader.hpp"
#include "runtime/w2_compact_loader.hpp"
#include "runtime/weights_mmap.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>

namespace {
using namespace dsv41_k7;
using namespace dsv41_k7::runtime;
namespace fs = std::filesystem;

const char* required_env(const char* name)
{
    const auto* value = std::getenv(name);
    if (!value || !*value)
        throw std::invalid_argument(std::string("check-nz requires ") + name);
    return value;
}

void set_env(const char* name, const char* value)
{
    if (setenv(name, value, 1) != 0) throw std::runtime_error(std::string("Cannot set ") + name);
}

void compare(const char* name, unsigned rank, unsigned index, const void* actual, const void* expected, size_t bytes)
{
    if (std::memcmp(actual, expected, bytes) != 0) {
        const auto* a = static_cast<const uint8_t*>(actual);
        const auto* b = static_cast<const uint8_t*>(expected);
        size_t first = bytes, count = 0;
        for (size_t i = 0; i < bytes; ++i) {
            if (a[i] == b[i]) continue;
            if (!count) first = i;
            ++count;
        }
        throw std::runtime_error(std::string(name) + " rank=" + std::to_string(rank) +
                                 " index=" + std::to_string(index) + " diff_bytes=" + std::to_string(count) +
                                 " first_offset=" + std::to_string(first) +
                                 " actual=" + std::to_string(a[first]) + " expected=" + std::to_string(b[first]));
    }
    std::printf("%s rank=%u index=%u bytes=%zu diff_bytes=0\n", name, rank, index, bytes);
}

using Pack = void (*)(const uint8_t*, const uint8_t*, uint8_t*);
struct Bank {
    const char* payload;
    const char* scales;
    size_t payload_bytes;
    size_t scale_bytes;
    size_t output_bytes;
    Pack nz;
    Pack legacy;
};
constexpr std::array<Bank, 4> Banks{{
    {"routed_w13", "routed_w13_scale", kW13OriginalExpertBytes, kW13OriginalExpertScaleBytes,
     kW13RecordExpertBytes, pack_w13_records_nz, pack_w13_records},
    {"routed_w2", "routed_w2_scale", kW2OriginalExpertBytes, kW2OriginalExpertScaleBytes,
     kW2BurstExpertBytes, pack_w2_burst_nz, pack_w2_burst},
    {"draft_routed_w13", "draft_routed_w13_scale", kW13OriginalExpertBytes, kW13OriginalExpertScaleBytes,
     kW13RecordExpertBytes, pack_draft_strips_nz, pack_draft_strips_reference},
    {"draft_routed_w2", "draft_routed_w2_scale", kW2OriginalExpertBytes, kW2OriginalExpertScaleBytes,
     kW2BurstExpertBytes, pack_w2_burst_nz, pack_w2_burst},
}};

void compare_expert(const Weights& nz, const Weights& raw, const Bank& bank, unsigned rank, unsigned index)
{
    const auto n = nz.rank_view(bank.payload, rank, uint64_t{index} * bank.payload_bytes, bank.payload_bytes);
    const auto ns = nz.rank_view(bank.scales, rank, uint64_t{index} * bank.scale_bytes, bank.scale_bytes);
    const auto r = raw.rank_view(bank.payload, rank, uint64_t{index} * bank.payload_bytes, bank.payload_bytes);
    const auto rs = raw.rank_view(bank.scales, rank, uint64_t{index} * bank.scale_bytes, bank.scale_bytes);
    std::vector<uint8_t> actual(bank.output_bytes), expected(bank.output_bytes);
    bank.nz(reinterpret_cast<const uint8_t*>(n.data()), reinterpret_cast<const uint8_t*>(ns.data()), actual.data());
    bank.legacy(reinterpret_cast<const uint8_t*>(r.data()), reinterpret_cast<const uint8_t*>(rs.data()), expected.data());
    compare(bank.payload, rank, index, actual.data(), expected.data(), actual.size());
}

void verify_w2_padding(const Weights& nz)
{
    const auto w = nz.rank_view("routed_w2", 0, 0, kW2OriginalExpertBytes);
    const auto s = nz.rank_view("routed_w2_scale", 0, 0, kW2OriginalExpertScaleBytes);
    const auto* bytes = reinterpret_cast<const uint8_t*>(w.data());
    const auto* scales = reinterpret_cast<const uint8_t*>(s.data());
    std::vector<uint8_t> payload(bytes, bytes + w.size());
    std::vector<uint8_t> exp(scales, scales + s.size());
    std::vector<uint8_t> out(kW2BurstExpertBytes);
    const auto rejects = [&](const char* role) {
        try {
            pack_w2_burst_nz(payload.data(), exp.data(), out.data());
        } catch (const std::runtime_error&) {
            return;
        }
        throw std::runtime_error(std::string("Corrupt NZ padding accepted in ") + role);
    };
    const size_t first_pad = 160 * 80 + (288 - 160) * 16;
    payload[first_pad] = 0x1;
    rejects("payload");
    payload[first_pad] = bytes[first_pad];
    exp[16 * 8 + 1] = 126;
    rejects("scale");
    std::puts("W2 neutral padding checks PASS");
}
}  // namespace

int main()
{
    try {
        set_env("DSV41_ALLOW_DISK_WEIGHTS", "1");
        const Weights nz(required_env("ASC_K7_TEST_NZ_ROOT"));
        if (!nz.routed_nz() || nz.tensor_count() != 90 ||
            nz.tensor("draft_embedding_weight").path != nz.tensor("target_embedding_weight").path)
            throw std::runtime_error("Incorrect NZ manifest or shared embedding carrier");

        const Weights legacy(required_env("ASC_K7_TEST_LEGACY_ROOT"));
        if (legacy.routed_nz() || legacy.tensor_count() != nz.tensor_count())
            throw std::runtime_error("Incorrect legacy disk-pack detection");

        for (const auto& bank : Banks) {
            for (unsigned expert : {0, 1, 47, 100}) compare_expert(nz, legacy, bank, 0, expert);
            for (unsigned expert : {0, 1}) compare_expert(nz, legacy, bank, 3, expert);
        }
        verify_w2_padding(nz);

        const fs::path mla_root(required_env("DSV41_TARGET_MLA_L0B"));
        for (const auto* name : {"wq_a", "wkv", "wq_b", "wo_a", "wo_b"}) {
            const auto& metadata = nz.tensor(name);
            const uint64_t layer_bytes = metadata.bytes / (kTpWorldSize * kTargetLayers);
            for (unsigned rank : {0u, 3u}) {
                const unsigned layer = rank ? kTargetLayers - 1 : 0;
                const auto input = nz.rank_view(name, rank, layer * layer_bytes, layer_bytes);
                const auto expected = WeightView(mla_root / (std::string(name) + ".l0b.bin"),
                                                 metadata.bytes, (rank * kTargetLayers + layer) * layer_bytes,
                                                 layer_bytes);
                const auto actual = pack_target_mla_l0b_nz(name, input.data(), input.size());
                compare(name, rank, layer, actual.data(), expected.data(), layer_bytes);
            }
        }
        std::puts("ASC_K7_TMPFS_NZ_CPU_PASS expert_comparisons=24 mla_comparisons=10 diff_bytes=0");
    } catch (const std::exception& error) {
        std::fprintf(stderr, "TMPFS NZ byte proof failed: %s\n", error.what());
        return 1;
    }
}
