// Copyright (c) PyPTO Contributors.
#pragma once

#include <cstdint>
#include <dsv41_k7/mla_local_contract.hpp>

namespace track3::mla {

// Four parts per query. Each vector lane reads two compressed chunks of 32
// keys and one window chunk of 16 keys. Destination positions are never sorted.
inline constexpr int KvParts = ::dsv41_k7::SourceMlaContract::Geometry::scan_splits;
inline constexpr int KvLanes = 2;
inline constexpr int KvChunks = 3;
inline constexpr int KvRunLimit = ::dsv41_k7::SourceMlaContract::Geometry::scan_rows * 4;
inline constexpr int KvStepLimit = ::dsv41_k7::SourceMlaContract::Geometry::local_top_pool;

struct KvRun {
    int32_t source;
    int32_t step;
    int32_t destination;
    int32_t rows;
};

struct alignas(64) KvChunkPlan {
    KvRun runs[KvRunLimit];
};
static_assert(sizeof(KvChunkPlan) == 512);

constexpr int kv_plan_index(int token, int part, int lane, int chunk) {
    return ((token * KvParts + part) * KvLanes + lane) * KvChunks + chunk;
}

// Called by the producer after its final physical index mapping. A negative
// ID remains masked, and repeated or descending IDs are emitted in place.
template <typename Emit>
#ifdef __CCE_AICORE__
__aicore__
#endif
inline int emit_kv_runs(const int32_t* ids, int rows, int cache_rows, const Emit& emit) {
    if ((rows != 16 && rows != 32) || cache_rows <= 0) return -1;
    for (int row = 0; row < rows; ++row) {
        if (ids[row] < -1 || ids[row] >= cache_rows) return -1;
    }
    int run = 0;
    for (int row = 0; row < rows;) {
        const int source = ids[row];
        if (source < 0) {
            ++row;
            continue;
        }
        int count = 1;
        int step = 1;
        if (row + 1 < rows) {
            const int64_t delta = static_cast<int64_t>(ids[row + 1]) - source;
            if (delta > 0 && delta <= KvStepLimit) {
                step = static_cast<int>(delta);
                while (row + count < rows &&
                       ids[row + count] == static_cast<int64_t>(source) + count * step) {
                    ++count;
                }
            }
        }
        emit(run++, source, step, row, count);
        row += count;
    }
    return run;
}

struct KvChunkWriter {
    KvChunkPlan& plan;

#ifdef __CCE_AICORE__
    __aicore__
#endif
    void operator()(int run, int source, int step, int destination, int rows) const {
        plan.runs[run] = {source, step, destination, rows};
    }
};

#ifdef __CCE_AICORE__
__aicore__
#endif
inline bool build_kv_chunk(const int32_t* ids, int rows, int cache_rows, KvChunkPlan& plan) {
    const int count = emit_kv_runs(ids, rows, cache_rows, KvChunkWriter{plan});
    if (count < 0) return false;
    for (int i = count; i < KvRunLimit; ++i) plan.runs[i] = {};
    return true;
}

}  // namespace track3::mla
