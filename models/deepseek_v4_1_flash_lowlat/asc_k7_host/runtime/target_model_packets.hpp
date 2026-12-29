#pragma once

#include <dsv41_k7/target_diag.hpp>
#include "target_prepare_host.hpp"

namespace dsv41_k7::runtime {

struct TargetSourceCarry {
    uint64_t journal;
    uint64_t taps;
};

struct SourceL2Probe {
    struct Bytes { const char* name; uint64_t address; size_t bytes; };
    std::array<Bytes, 11> fields{};
};

struct TargetModelBinding {
    std::array<TargetLayerInputs, kTargetLayers> layers;
    uint64_t final_residual;
    uint64_t final_mix;
    uint64_t activation_lut;
};

TargetModelBinding bind_target_model(StagedTargetRank &rank, TargetPrepareBinding &prepare,
                                      const IpcMesh::Bases &peers, uint32_t logical_rank,
                                      uint32_t history_capacity, TargetSourceCarry carry,
                                      const std::filesystem::path &activation_lut,
                                      TargetDiagPacket *diagnostic = nullptr, SourceL2Probe *source_probe = nullptr);

}  // namespace dsv41_k7::runtime
