// Copyright (c) PyPTO Contributors.
#pragma once

#include <dsv41_k7/draft_if.hpp>
#include "host_build_graph/tensor.h"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace dsv41_k7::runtime {

struct DraftReplayRange {
    uint64_t address;
    size_t bytes;
    bool finite_float;
};

template<typename T>
T read_draft_receipt(uint64_t address)
{
    T value{};
    if (!address || aclrtMemcpy(&value, sizeof(T), reinterpret_cast<const void*>(address),
                              sizeof(T), ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS)
        throw std::runtime_error("Cannot read full-graph Draft receipt");
    return value;
}

inline uint64_t draft_receipt_tensor(uint64_t descriptor)
{
    const auto tensor = read_draft_receipt<simpler::hbg::Tensor>(descriptor);
    if (!tensor.buffer.addr || tensor.start_offset)
        throw std::runtime_error("Invalid contiguous Draft receipt tensor");
    return tensor.buffer.addr;
}

using DraftSnapshot = std::array<std::vector<std::vector<uint8_t>>, kTpWorldSize>;

inline DraftSnapshot snapshot_draft(const EngineMesh& mesh, const EngineBatches& batches)
{
    DraftSnapshot snapshot;
    for (size_t rank = 0; rank < batches.size(); ++rank) {
        mesh.select(rank);
        const auto& batch = batches[rank];
        const auto tail = read_draft_receipt<draft::DraftTailPacket>(batch.launch.packet.draft_addr);
        if (read_draft_receipt<uint32_t>(tail.fault))
            throw std::runtime_error("Full-graph Draft receipt has a device fault");
        const auto layers = read_draft_receipt<std::array<draft::DraftLayerPacket, kDraftLayers>>(tail.draft_layers);
        const auto select = read_draft_receipt<draft::DraftSelectBinding>(tail.target_select);
        const auto markov = read_draft_receipt<draft::MarkovLayout>(tail.markov);
        constexpr size_t VocabWorkers = 64;
        constexpr size_t Hidden = kSpecDraftTokens * kHiddenSize;
        constexpr size_t DraftKv = kDraftLayers * 2 * 128 * 544;
        std::vector<DraftReplayRange> fields{
            {select.candidate_scores, kStepRows * VocabWorkers * sizeof(float), false},
            {select.candidate_ids, kStepRows * VocabWorkers * sizeof(uint32_t), false},
            {batch.draft_logits, kSpecDraftTokens * draft::kVocabPerRank * sizeof(float), true},
        };
        for (const auto& layer : layers) {
            for (uint64_t collective : {layer.attention_collective, layer.moe_collective}) {
                const auto mesh_binding = read_draft_receipt<DraftCollectiveBinding>(collective);
                const auto post = read_draft_receipt<std::array<uint64_t, 18>>(mesh_binding.layout.post);
                fields.push_back({post[7], Hidden * 4 * sizeof(float), true});
                fields.push_back({post[8], kSpecDraftTokens * 4 * sizeof(float), true});
            }
            const auto moe = read_draft_receipt<draft::DraftMoeBinding>(layer.moe);
            fields.push_back({moe.route_rows, draft::kDraftRouteBytes, false});
        }
        const auto attention = read_draft_receipt<draft::DraftAttentionBinding>(layers[0].attention);
        const auto mla = read_draft_receipt<draft::DraftMlaPacket>(attention.mk1);
        fields.push_back({draft_receipt_tensor(mla.descriptors[24]), DraftKv, false});
        constexpr size_t ConfidenceStrideBytes = 8 * sizeof(float);
        constexpr size_t IdStrideBytes = 16 * sizeof(uint32_t);
        static_assert(ConfidenceStrideBytes == 32 && IdStrideBytes == 64);
        const auto confidence = read_draft_receipt<std::array<uint64_t, 6>>(markov.confidence[0]);
        const auto confidence_base = draft_receipt_tensor(confidence[4]);
        for (int step = 0; step < kSpecDraftTokens; ++step) {
            fields.push_back({markov.select[step][5], sizeof(uint64_t), false});
            fields.push_back({confidence_base + step * ConfidenceStrideBytes, sizeof(float), true});
        }
        for (const auto& field : fields) {
            std::vector<uint8_t> bytes(field.bytes);
            if (!field.address || aclrtMemcpy(bytes.data(), bytes.size(),
                                              reinterpret_cast<const void*>(field.address), bytes.size(),
                                              ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS)
                throw std::runtime_error("Cannot read Draft parity field");
            if (field.finite_float) {
                for (size_t i = 0; i < bytes.size(); i += sizeof(uint32_t)) {
                    uint32_t bits{};
                    std::memcpy(&bits, bytes.data() + i, sizeof(bits));
                    if ((bits & 0x7f800000u) == 0x7f800000u)
                        throw std::runtime_error("Non-finite FP32 Draft parity field on rank " + std::to_string(rank));
                }
            }
            snapshot[rank].push_back(std::move(bytes));
        }
    }
    return snapshot;
}

inline void compare_draft_snapshot(const DraftSnapshot& expected, const DraftSnapshot& actual)
{
    for (size_t rank = 0; rank < expected.size(); ++rank) {
        for (size_t field = 0; field < expected[rank].size(); ++field) {
            const auto& base = expected[rank][field];
            const auto& probe = actual[rank].at(field);
            const auto first = std::mismatch(base.begin(), base.end(), probe.begin(), probe.end());
            if (first.first != base.end() || first.second != probe.end())
                throw std::runtime_error("Draft bit mismatch rank=" + std::to_string(rank) +
                    " field=" + std::to_string(field) + " byte=" + std::to_string(first.first - base.begin()) +
                    (field == 0 ? " (Target LM local candidate scores)" : ""));
        }
    }
}

// Read the router publication and leaf verdicts after the ACL stream has
// completed, outside both timing windows. A zero stage U alone cannot
// distinguish an empty route set from a rejected W2 plan.
inline nlohmann::json read_draft_moe_receipts(const EngineMesh& mesh, const EngineBatches& batches)
{
    constexpr size_t ExpertsArg = 8;
    constexpr size_t CubeRowsArg = 17;
    constexpr size_t FaultAddressArg = 47;
    constexpr int MaxRoutes = kSpecDraftTokens * kDraftTopK;
    using MetaRow = std::array<int32_t, 16>;
    nlohmann::json result = nlohmann::json::array();
    for (size_t rank = 0; rank < batches.size(); ++rank) {
        mesh.select(rank);
        const auto& batch = batches[rank];
        const auto tail = read_draft_receipt<draft::DraftTailPacket>(batch.launch.packet.draft_addr);
        const auto layers = read_draft_receipt<std::array<draft::DraftLayerPacket, kDraftLayers>>(tail.draft_layers);
        const auto tail_fault = read_draft_receipt<uint32_t>(tail.fault);
        for (size_t layer = 0; layer < layers.size(); ++layer) {
            const auto moe = read_draft_receipt<draft::DraftMoeBinding>(layers[layer].moe);
            const auto args = read_draft_receipt<std::array<uint64_t, 48>>(moe.grouped_tp8);
            const auto header = read_draft_receipt<std::array<int32_t, 3>>(draft_receipt_tensor(args[ExpertsArg]));
            const auto active = header[0];
            const auto indices = read_draft_receipt<std::array<int32_t, MaxRoutes>>(draft_receipt_tensor(args[2]));
            const auto masks = read_draft_receipt<std::array<uint32_t, MaxRoutes>>(draft_receipt_tensor(args[9]));
            const auto restore = read_draft_receipt<std::array<MetaRow, MaxRoutes>>(draft_receipt_tensor(args[16]));
            const auto meta = read_draft_receipt<std::array<MetaRow, MaxRoutes>>(
                draft_receipt_tensor(args[CubeRowsArg]));
            const auto faults = read_draft_receipt<std::array<int32_t, kTotalCores>>(args[FaultAddressArg]);
            const auto stripes = read_draft_receipt<std::array<uint32_t, kNumClusters * 16>>(args[44]);
            unsigned writers = 0;
            for (int cluster = 0; cluster < kNumClusters; ++cluster)
                writers += stripes[cluster * 16] == args[43];
            nlohmann::json bad_lanes = nlohmann::json::array();
            for (size_t lane = 0; lane < faults.size(); ++lane)
                if (faults[lane]) bad_lanes.push_back({{"lane", lane}, {"fault", faults[lane]}});
            bool geometry_ok = active > 0 && active <= MaxRoutes;
            bool restore_ok = geometry_ok;
            int prefix = 0, jobs = 0, previous_expert = -1;
            for (int slot = 0; slot < std::clamp(active, 0, MaxRoutes); ++slot) {
                const unsigned mask = masks[slot];
                const int routed = __builtin_popcount(mask);
                const int physical = (kTargetTopK * routed + 15) / 16 * 16;
                geometry_ok &= routed > 0 && mask < (1u << kSpecDraftTokens)
                    && indices[slot] > previous_expert && indices[slot] < kDraftExperts
                    && meta[slot][0] == physical && meta[slot][1] == prefix;
                previous_expert = indices[slot];
                int packed = 0;
                for (int token = 0; token < kSpecDraftTokens; ++token) {
                    if ((mask & (1u << token)) == 0) continue;
                    const auto gain = static_cast<uint32_t>(restore[slot][2 * packed + 1]);
                    restore_ok &= restore[slot][2 * packed] == token && (gain & 0x7f800000u) != 0x7f800000u;
                    ++packed;
                }
                restore_ok &= restore[slot][2 * packed] == -1;
                prefix += physical;
                jobs += routed;
            }
            geometry_ok &= prefix == header[1] && jobs == header[2] && jobs == MaxRoutes
                && meta[0][2] == prefix && meta[0][3] == jobs;
            result.push_back({{"rank", rank}, {"layer", layer}, {"router_u", active},
                {"packed_rows", header[1]}, {"route_jobs", header[2]}, {"cube_rows", meta},
                {"expert_indices", indices}, {"route_masks", masks}, {"restore", restore},
                {"geometry_ok", geometry_ok}, {"restore_ok", restore_ok},
                {"tail_fault", tail_fault}, {"w2_wire_writers", writers}, {"leaf_faults", std::move(bad_lanes)}});
        }
    }
    return result;
}

template <typename T>
std::vector<T> read_draft_array(uint64_t address, size_t count)
{
    std::vector<T> result(count);
    const size_t bytes = count * sizeof(T);
    if (!address || aclrtMemcpy(result.data(), bytes, reinterpret_cast<const void*>(address),
                                bytes, ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS)
        throw std::runtime_error("Cannot read Draft HC wire or residual");
    return result;
}

inline float expand_draft_bf16(uint32_t code)
{
    const uint32_t bits = code << 16;
    float value{};
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

inline float round_draft_bf16(float value)
{
    uint32_t bits{};
    std::memcpy(&bits, &value, sizeof(bits));
    return expand_draft_bf16((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

inline nlohmann::json check_draft_hc_arrival(const EngineMesh& mesh, const EngineBatches& batches)
{
    constexpr int Hops = 2 * kDraftLayers;
    constexpr int Streams = 4;
    constexpr int Columns = kHiddenSize;
    constexpr int Rows = kSpecDraftTokens;
    constexpr unsigned All = (1u << kTpWorldSize) - 1;
    struct Hop {
        std::array<uint64_t, 18> post;
        uint64_t tags;
    };
    std::array<std::array<Hop, Hops>, kTpWorldSize> bindings;
    for (size_t rank = 0; rank < batches.size(); ++rank) {
        mesh.select(rank);
        const auto tail = read_draft_receipt<draft::DraftTailPacket>(batches[rank].launch.packet.draft_addr);
        const auto layers = read_draft_receipt<std::array<draft::DraftLayerPacket, kDraftLayers>>(tail.draft_layers);
        for (size_t layer = 0; layer < layers.size(); ++layer) {
            const std::array<uint64_t, 2> packets{layers[layer].attention_collective, layers[layer].moe_collective};
            for (int kind = 0; kind < 2; ++kind) {
                const auto packet = read_draft_receipt<DraftCollectiveBinding>(packets[kind]);
                auto& out = bindings[rank][2 * layer + kind];
                out = {read_draft_receipt<std::array<uint64_t, 18>>(packet.layout.post), packet.streamed};
                if (out.post[16] != 1 || !out.tags)
                    throw std::runtime_error("Missing dedicated Draft HC wire slot");
            }
        }
    }
    auto report = nlohmann::json::array();
    for (int hop = 0; hop < Hops; ++hop) {
        std::array<std::vector<uint16_t>, kTpWorldSize> wires;
        for (size_t rank = 0; rank < batches.size(); ++rank) {
            mesh.select(rank);
            wires[rank] = read_draft_array<uint16_t>(bindings[rank][hop].post[1], Rows * Columns);
        }
        for (size_t rank = 0; rank < batches.size(); ++rank) {
            mesh.select(rank);
            const auto& binding = bindings[rank][hop];
            const auto tags = read_draft_receipt<std::array<draft::DraftHc640Tag, kTpWorldSize>>(binding.tags);
            const uint32_t epoch = static_cast<uint32_t>(tags[rank].generation_fault);
            unsigned covered = 0;
            std::vector<unsigned> bounds;
            for (const auto& tag : tags)
                if (!epoch || epoch & (1u << 31) || static_cast<uint32_t>(tag.generation_fault) != epoch)
                    throw std::runtime_error("Draft HC has an incomplete peer epoch");
            bool final = false;
            for (const auto& tag : tags) {
                if ((tag.arrival_release >> 32) != epoch) continue;
                const unsigned release = static_cast<unsigned>(tag.arrival_release);
                if (bounds.size() == 2 || release & (1u << 31))
                    throw std::runtime_error("Draft HC had extra or failed releases");
                const unsigned count = (release >> 24) & 15;
                unsigned mask = 0;
                if (count > kTpWorldSize)
                    throw std::runtime_error("Draft HC release count exceeds peer capacity");
                for (unsigned i = 0; i < count; ++i)
                    mask |= 1u << ((release >> (3 * i)) & 7u);
                if (static_cast<unsigned>(__builtin_popcount(mask)) != count || (mask & covered) ||
                    (!mask && (!(release & (1u << 30)) || covered != All)))
                    throw std::runtime_error("Draft HC consumed duplicate or invalid peer receipts");
                bounds.push_back(mask);
                covered |= mask;
                final = release & (1u << 30);
                if (final) break;
            }
            if (!final || covered != All)
                throw std::runtime_error("Draft HC arrival path did not consume all eight ranks");

            const auto input = read_draft_array<float>(binding.post[3], Rows * Streams * Columns);
            const auto output = read_draft_array<float>(binding.post[7], Rows * Streams * Columns);
            const auto post = read_draft_array<float>(binding.post[4], Rows * Streams);
            const auto mix = read_draft_array<float>(binding.post[5], Rows * Streams * Streams);
            double norm = 0, actual_norm = 0, dot = 0, error = 0, max_abs = 0;
            bool finite = true;
            for (int row = 0; row < Rows; ++row) {
                for (int col = 0; col < Columns; ++col) {
                    float reduced = 0;
                    for (const auto& wire : wires) reduced += expand_draft_bf16(wire[row * Columns + col]);
                    reduced = round_draft_bf16(reduced);
                    for (int stream = 0; stream < Streams; ++stream) {
                        float reference = reduced * post[row * Streams + stream];
                        for (int source = 0; source < Streams; ++source)
                            reference += input[(row * Streams + source) * Columns + col] *
                                         mix[(row * Streams + source) * Streams + stream];
                        const double observed = output[(row * Streams + stream) * Columns + col];
                        const double difference = observed - reference;
                        finite &= std::isfinite(reference) && std::isfinite(observed);
                        norm += double(reference) * reference;
                        actual_norm += observed * observed;
                        dot += observed * reference;
                        error += difference * difference;
                        max_abs = std::max(max_abs, std::abs(difference));
                    }
                }
            }
            const double rel_l2 = norm > 0 ? std::sqrt(error / norm) : (error == 0 ? 0 : 1);
            const double cosine = norm > 0 && actual_norm > 0 ? dot / std::sqrt(norm * actual_norm) :
                                  (norm == actual_norm ? 1 : 0);
            report.push_back({{"rank", rank}, {"hop", hop}, {"epoch", epoch}, {"arrival_masks", bounds},
                              {"finite", finite}, {"rel_l2", rel_l2}, {"cos", cosine}, {"max_abs", max_abs},
                              {"passed", finite && rel_l2 <= 1e-4 && cosine >= 0.99999}});
        }
    }
    return report;
}

inline uint64_t panel_hit_address(const draft::DraftLayerPacket& layer)
{
    const auto moe = read_draft_receipt<draft::DraftMoeBinding>(layer.moe);
    const auto args = read_draft_receipt<std::array<uint64_t, 48>>(moe.grouped_tp8);
    return args[draft::kPipelinePanelHitsArg];
}

inline void reset_panel_hits(const EngineMesh& mesh, const EngineBatches& batches)
{
    for (size_t rank = 0; rank < batches.size(); ++rank) {
        mesh.select(rank);
        const auto tail = read_draft_receipt<draft::DraftTailPacket>(batches[rank].launch.packet.draft_addr);
        const auto layers = read_draft_receipt<std::array<draft::DraftLayerPacket, kDraftLayers>>(tail.draft_layers);
        for (const auto& layer : layers) {
            const auto address = panel_hit_address(layer);
            constexpr size_t Bytes = kNumClusters * 64;
            if (!address || aclrtMemset(reinterpret_cast<void*>(address), Bytes, 0, Bytes) != ACL_SUCCESS)
                throw std::runtime_error("Cannot reset Draft AIC panel coverage");
            const auto moe = read_draft_receipt<draft::DraftMoeBinding>(layer.moe);
            const auto args = read_draft_receipt<std::array<uint64_t, 48>>(moe.grouped_tp8);
            if (!args[44] || aclrtMemset(reinterpret_cast<void*>(args[44]), Bytes, 0, Bytes) != ACL_SUCCESS)
                throw std::runtime_error("Cannot reset Draft W2 wire coverage");
        }
    }
}

inline unsigned count_panel_hits(const EngineMesh& mesh, const EngineBatches& batches, const EnginePhase& phase)
{
    unsigned hits = 0;
    for (size_t rank = 0; rank < batches.size(); ++rank) {
        mesh.select(rank);
        const auto& out = phase[rank];
        const auto cap = batches[rank].storage.trace_cap_per_core;
        const auto tail = read_draft_receipt<draft::DraftTailPacket>(batches[rank].launch.packet.draft_addr);
        const auto layers = read_draft_receipt<std::array<draft::DraftLayerPacket, kDraftLayers>>(tail.draft_layers);
        std::array<unsigned, kDraftLayers> unions{};
        for (uint32_t i = 0; i < out.lanes[0].trace_count; ++i) {
            const auto& event = out.trace[i];
            const unsigned layer = event.layer_or_meta & 255;
            if (event.stage_id == kStageDraftMoe && layer < unions.size())
                unions[layer] = event.layer_or_meta >> 8;
        }
        std::array<unsigned, 2 * kDraftLayers> gate{};
        for (int lane = kNumClusters; lane < kTotalCores; ++lane) {
            for (uint32_t i = 0; i < out.lanes[lane].trace_count; ++i) {
                const auto& event = out.trace[lane * cap + i];
                if (event.stage_id != kStageDraftPipelineGate) continue;
                const unsigned hop = 2 * (event.layer_or_meta & 255) + (event.layer_or_meta >> 8);
                if (hop >= gate.size()) throw std::runtime_error("Invalid Draft pipeline hop");
                ++gate[hop];
            }
        }
        for (auto count : gate)
            if (count != kTotalCores - kNumClusters)
                throw std::runtime_error("Draft pipeline #14 gate did not cover all six hops and 64 AIV");
        for (size_t layer = 0; layer < layers.size(); ++layer) {
            const unsigned expected = unions[layer] == 5 ? 30 : 0;
            const auto panels = read_draft_receipt<std::array<uint32_t, kNumClusters * 16>>(
                panel_hit_address(layers[layer]));
            if (!unions[layer]) throw std::runtime_error("Missing Draft U receipt");
            for (unsigned core = 0; core < kNumClusters; ++core)
                if (panels[core * 16] != unsigned(core < expected))
                    throw std::runtime_error("Invalid Draft six-panel W13 owner coverage");
            hits += expected;
        }
    }
    return hits;
}
}  // namespace dsv41_k7::runtime
