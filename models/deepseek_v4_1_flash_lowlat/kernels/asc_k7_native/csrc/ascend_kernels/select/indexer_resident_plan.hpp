// Copyright (c) PyPTO Contributors.
#pragma once
#include <dsv41_k7/mla_local_contract.hpp>

#include "../mla/kv_run_plan.hpp"

namespace track3::indexer {

inline constexpr int ResidentRows = 8;
inline constexpr int ResidentTop = 512;
inline constexpr int ResidentPartKeys = 32;
inline constexpr int ResidentParts = ResidentTop / ResidentPartKeys;
inline constexpr int ResidentIds = ResidentRows * ResidentTop;
inline constexpr int ResidentPlanWords = sizeof(mla::KvChunkPlan) / sizeof(int32_t);
inline constexpr int ResidentSelectedBytes = ResidentIds * sizeof(int32_t) +
    ResidentRows * ResidentParts * sizeof(mla::KvChunkPlan);

}  // namespace track3::indexer
