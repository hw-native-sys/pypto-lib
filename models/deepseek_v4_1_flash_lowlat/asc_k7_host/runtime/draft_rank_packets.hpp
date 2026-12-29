#pragma once

#include "target_prepare_host.hpp"

namespace dsv41_k7::runtime {

// Shared with the Target layer binder. Layers 36-38 fill the three tap
// columns, and ratio-two Source layers publish into source_journal.
struct DraftTargetCarry {
    uint64_t taps;
    uint64_t source_journal;
};

DraftTargetCarry reserve_rank_draft_carry(StagedTargetRank& rank);

DraftLaunchBinding bind_rank_draft(StagedTargetRank& rank, const TargetPrepareBinding& prepared,
                                   uint64_t final_residual, uint64_t final_mix,
                                   const IpcMesh::Bases& peers, uint32_t logical_rank, uint32_t trace_capacity,
                                   DraftTargetCarry carry, uint32_t history_capacity, uint64_t activation_lut, bool pipeline = false, bool profile_pipeline = false);

}  // namespace dsv41_k7::runtime
