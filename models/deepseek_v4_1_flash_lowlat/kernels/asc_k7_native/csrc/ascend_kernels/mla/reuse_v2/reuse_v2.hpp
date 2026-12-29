// Copyright (c) PyPTO Contributors.
#pragma once
#include "packet.hpp"
// The S8 scheduler is absent. Use the common unrounded VF, NZ and MX primitives.
#include "ascend_kernels/mla/reuse_v2/ordered.hpp"
#include "ascend_kernels/mla/reuse_pv.hpp"

namespace dsv41_k7::runtime::reuse_v2 {
using namespace pto;
using namespace dsv41_k7::runtime::reuse;
using InputRef = const __gm__ Frame &;
template <class T> __aicore__ inline __gm__ T *at(InputRef f, int index) {
    return reinterpret_cast<__gm__ T *>(f.address[index]);
}
static_assert(kTpWorldSize == 8 && kStepRows == 8 && kNumClusters == 32);
#ifdef R2_SINGLE_DELIVERY
constexpr bool SingleDelivery = true;
#else
constexpr bool SingleDelivery = false;
#endif

__aicore__ inline __gm__ uint8_t *record(InputRef f, int base, int stride, int copy) {
    return reinterpret_cast<__gm__ uint8_t *>(f.activation) + base + (SingleDelivery ? 0 : copy) * stride;
}

struct L1 {
    static constexpr int a = 0, sa = 81920, qa = 186368, hw = 87040, hx = 0, qb = 168960;
    static constexpr int bx = 65536, split = hw;
    // K/V is one NZ operand. Rows 0..63 and 96..159 go to separate
    // probability groups. Its entire lifetime is disjoint from O.
    static constexpr int k = 342016;
    static constexpr int q = 507904, p = q, wp = p + 4096;
    static constexpr int y = Bank::full, sy = y + 16 * 4352, oa = Bank::ob;
    static constexpr int prime = sy + 2048;
    static_assert(prime == 375808 && prime <= q);
    static_assert(k + 160 * 512 * 2 <= q && wp + 2048 <= q + 16384);
    static constexpr int out = Bank::ob, out_s = out + 16384;
    static_assert(65536 <= bx && bx + 21120 <= hw && hw + 81920 <= qa);
    static_assert(split < Bank::ob && qa < Bank::full);
    static_assert(qb + 98304 + 5120 + 65536 == qb + Bank::qb);
    static_assert(qa + Bank::qa == 524288 && out_s + 1024 <= k);
    static_assert(sa + 2560 <= hw && hx + 40960 <= 16 * 3072);
    static_assert(hw + 81920 == qb && qb + Bank::qb <= k);
    static_assert(qb + 103424 <= qa + 3 * 32768 && qb + Bank::qb <= qa + 5 * 32768);
    static_assert(q + 16384 == 524288);
    static_assert(out_s + 1024 == qa && qa < Bank::full);
};
enum Local {
    InputFree = 2,
    AllRows = 3,
    ValueFree = 2,
    ToQuery = 4,
    ToWindow = 2,
    Keys = 7,
    Update = 4,
    Cached = 3,
    WindowKeys = 11,
    PairReady = 14,
    Encoded = 14,
    WindowDone = 3,
    RearDone = 7,
    PairedScore = 14,
    PairedP = 15,
    CoeffInput = 15,
    Latent = 15
};
// Each pair of 448-column body projections has a single independent
// cluster providing both rotary tails. FIX writes all sixteen UB rows.
constexpr int RotaryUb = 53248;
static_assert(RotaryUb + 16 * 128 * 4 <= 65536);
enum CubeVote { Rows = 0, Inputs = 1, Queries = 2, Mixed = 3 };
enum VectorVote { StatsReady = 8, ValuesReady = 9, Heads = 11, LastHeads = 12, PagesReady = 13 };
// V0 uses L15 for the paired probability. Its V1 peer uses the
// other L15 for MIX and later for the assembled OB input. V13
// follows head publication, so the MIX reader has already retired.
// The last query acknowledgements retire before L14 becomes Encoded.
constexpr unsigned LocalMask = 3u | (1u << InputFree) | (1u << AllRows) | (1u << ValueFree) | (1u << ToQuery) |
                               (1u << ToWindow) | (1u << Keys) | (1u << Update) | (1u << Cached) | (1u << WindowKeys) |
                               (1u << PairReady) | (1u << Encoded) | (1u << Latent) | (1u << gather::FLAG_P_READY) |
                               (1u << gather::FLAG_SCORE_READY) | (1u << gather::WINDOW_P_READY);
constexpr unsigned kLocalBoth = LocalMask | (LocalMask << 16);
constexpr unsigned kCubeMask = (1u << Rows) | (1u << Inputs) | (1u << Queries) | (1u << Mixed);
constexpr unsigned kVectorMask =
    (1u << StatsReady) | (1u << ValuesReady) | (1u << Heads) | (1u << LastHeads) | (1u << PagesReady);

// Two contiguous waves preserve the original split indices. A wave
// holds four pairs per token. V0 also handles V1 scores on relay clusters.
__aicore__ inline int group(int b, int side) {
    return ((b & 6) >> 1) + (side ? 0 : 4);
}
__aicore__ inline int first_part(int b, int side) {
    return token(b) * 21 + 5 + 2 * group(b, side);
}

constexpr int PairedScoreUb = gather::SCORE_UB + 4096;
static_assert(PairedScoreUb + 4096 <= 157696);
using UpperPipe = TPipe<0, Direction::DIR_C2V, 8 * 64 * sizeof(float), 2, 2, true>;
struct Stage {
    TargetTrace &trace;
    uint16_t layer;
    __aicore__ inline uint64_t begin() const { return trace.begin(); }
    __aicore__ inline void end(uint64_t t, ProfStageId id, int tag) const { trace.end(t, id, layer, tag); }
};
__aicore__ inline bool norm(int b) {
    return (b & 6) == 0;
}
__aicore__ inline bool update(int b) {
    return (b & 6) == 2;
}
__aicore__ inline bool rotary(int b) {
    return (b & 6) == 6;
}

#ifdef __DAV_CUBE__
#include "cube.hpp"
#else
#include "vector.hpp"
#endif

#if STREAM_HANDOFF
// O-B FIX and all local writes are complete before the next activation
// is admitted. The upper QA bank only holds immutable next-layer data.
__aicore__ inline void release() {
#ifdef __DAV_CUBE__
    wait_intra_block(PIPE_FIX, Keys);
    wait_intra_block(PIPE_FIX, Keys + 16);
    ffts_cross_core_sync(PIPE_FIX, getFFTSMsg(0, SYNC_AIC_FLAG));
#else
    set_intra_block(PIPE_MTE3, Keys);
    wait_intra_block(PIPE_MTE2, Cached);
#endif
}
#endif

__aicore__ inline void stream(InputRef f, int b, int role, TargetTrace &trace, bool carried, const __gm__ Frame *next) {
    const auto saved = get_ctrl();
    const Stage probe{trace, static_cast<uint16_t>(f.layer)};
#ifdef __DAV_CUBE__
    set_ctrl(sbitset0(saved, pto::MAD_MODE_BIT));
    cube(f, b, probe, carried, next);
#else
    set_ctrl(sbitset0(saved, 60));
    set_mask_norm();
    set_vector_mask(-1, -1);
    if (role == 1)
        vector_stream<0>(f, b, probe);
    else
        vector_stream<1>(f, b, probe);
#endif
    set_ctrl(saved);
}
} // namespace dsv41_k7::runtime::reuse_v2
