#pragma once

#include "target_rank.hpp"

namespace dsv41_k7::runtime {

struct TargetPrepareBinding {
    TargetInputs inputs;
    // Ordered by the K7 Prepare ABI. Reused by the MLA, Engram and Draft
    // packet builders rather than allocating a second recurrence state.
    std::array<uint64_t, 20> data;
    std::array<uint64_t, 20> descriptors;
    uint64_t residual;
    uint64_t residual_desc;
    uint64_t mix;
    uint64_t mix_desc;
    uint32_t rope_capacity;
};

TargetPrepareBinding bind_target_prepare(StagedTargetRank &rank, const std::filesystem::path &fixture,
                                         const TargetStateCoverage &coverage);

}  // namespace dsv41_k7::runtime
