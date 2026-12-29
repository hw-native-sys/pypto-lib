#pragma once

#include <dsv41_k7/global_contract.hpp>

// Target-only, HC80 + Route C. Keep the baseline flag space free for
// snapshots, fresh layers and the two Engram boundaries.
#if defined(__CCE_AICORE__)
namespace dsv41_k7::runtime::t8 {
// dav-c310 uses a 2 KiB preload unit. The PC is local to the actual
// role's image. Never materialize a host pointer or assume a link address.
template<int Blocks>
__aicore__ __attribute__((always_inline)) inline void fetch_text()
{
    static_assert(Blocks > 0 && Blocks <= 6);
    const uint64_t pc = get_pc() & 0xffffffffffffULL;
    preload(reinterpret_cast<const void*>(pc), Blocks);
}

// These are role-private PCs in the running image. A/B are linked
// separately, so never use host symbols or offsets from a previous ELF.
// All slots start empty at launch. They are hints, never data addresses.
struct HotText {
    uint64_t attention{}, front{}, back{}, pull{}, route{};
    __aicore__ __attribute__((always_inline)) static inline void remember(uint64_t& dst)
    {
        dst = get_pc() & 0xffffffffffffULL;
    }
    template<int Blocks>
    __aicore__ __attribute__((always_inline)) static inline void issue(uint64_t pc)
    {
        static_assert(Blocks >= 1 && Blocks <= 3);
        if (pc) preload(reinterpret_cast<const void*>(pc - 128), Blocks);
    }
};

// IDs 5 and 6 are vector FFTS generations. The carry consumes
// 0..3 before the next H0, and Ready/H0 norm share 10 in sequence.
#if defined(DSV41_MOE_TARGET_LEAF)
// Each vector sends dictionary completion before selection. The local
// MTE3 forward is consumed by Cube MTE2 before the first dictionary read.
constexpr int Dictionary = GlobalFftsMap::dictionary;
constexpr int DictionaryLocal = GlobalIntraFlags::dictionary_local; // forwarded by V1, Cube consumes 18
#endif
constexpr int WirePosted = GlobalFftsMap::wire_posted;
constexpr int Plan = GlobalFftsMap::plan;
constexpr int Activation = GlobalFftsMap::activation;
constexpr int PlanLocal = GlobalFftsMap::plan_local;
constexpr int ActivationLocal = GlobalFftsMap::activation_local;
constexpr int PrefixLocal = GlobalFftsMap::prefix_local; // AIV1 -> S, row metadata + prefix ND
constexpr int InsertLocal = GlobalFftsMap::insert_local; // AIV1 -> MTE1, 30 admits W2 pair 0
constexpr int InsertRest = GlobalFftsMap::insert_rest;  // AIV1 -> MTE1, 28 admits W2 pairs 1 and 2

// Stage-boundary flag masks are compile-time metadata only.  The event calls
// below continue to use the existing IDs and ordering.
inline constexpr unsigned ReuseMlaEntryLiveFfts =
    StageHandoff<StageBoundary::ReuseMla>::entry_live_ffts;
inline constexpr unsigned SourceMlaEntryLiveFfts =
    StageHandoff<StageBoundary::SourceMla>::entry_live_ffts;
inline constexpr unsigned H0RouteCExitRetiredFfts =
    StageHandoff<StageBoundary::H0AndRouteC>::exit_retired_ffts;
inline constexpr unsigned MoEEntryLiveFfts =
    StageHandoff<StageBoundary::MoECompute>::entry_live_ffts;
inline constexpr unsigned H1NextPrimeExitRetiredFfts =
    StageHandoff<StageBoundary::H1AndNextPrime>::exit_retired_ffts;
static_assert((SourceMlaEntryLiveFfts & ReuseMlaEntryLiveFfts) == 0);
static_assert((MoEEntryLiveFfts & H0RouteCExitRetiredFfts) == 0);

// The vector cohort is the sole producer. Each AIV0 forwards the
// global completion to its own Cube. There is no reverse Cube quorum.
template<int Event, int Local>
__aicore__ __attribute__((always_inline)) inline void release_to_cube(int role)
{
#ifdef __DAV_VEC__
    ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0, Event));
    wait_flag_dev(PIPE_S, Event);
    if (role == GlobalTopology::vector_role_v0) set_intra_block(PIPE_S, Local);
#elif defined(__DAV_CUBE__)
    wait_intra_block(PIPE_S, Local);
#endif
    dsb(DSB_DDR);
}

// AIV FFTS 14, AIC FFTS 11 and local tickets 12/13. The cohorts
// publish independently. Never wait for the other side before sending.
__aicore__ inline void vector_fence()
{
#ifdef __DAV_VEC__
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
    ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0, pto::SYNC_AIV_ONLY_ALL));
    wait_flag_dev(PIPE_S, pto::SYNC_AIV_ONLY_ALL);
    dsb(DSB_DDR);
#endif
}

__aicore__ inline void release_vector_stores()
{
#ifdef __DAV_VEC__
    vector_fence();
    if (get_subblockid() == GlobalTopology::cube_role)
        set_intra_block(PIPE_S, GlobalIntraFlags::vector_store_local);
#else
    wait_intra_block(PIPE_S, GlobalIntraFlags::vector_store_local);
    dsb(DSB_DDR);
#endif
}

__aicore__ inline void cube_fence()
{
#ifdef __DAV_CUBE__
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
    ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0, pto::SYNC_AIC_FLAG));
    wait_flag_dev(PIPE_S, pto::SYNC_AIC_FLAG);
#endif
}

template<bool CubeAlreadyJoined = false>
__aicore__ inline void exchange_ready()
{
#ifdef __DAV_CUBE__
    if constexpr (!CubeAlreadyJoined) cube_fence();
    set_intra_block(PIPE_S, GlobalIntraFlags::ready_local);
    set_intra_block(PIPE_S, GlobalIntraFlags::cube_forward_local);
    release_vector_stores();
#else
    release_vector_stores();
    wait_intra_block(PIPE_S, GlobalIntraFlags::ready_local);
    dsb(DSB_DDR);
#endif
}

// The last Done/fault is a scalar publication from C3. No vector
// produces additional data between last-reader release and this edge.
__aicore__ inline void release_done()
{
#ifdef __DAV_CUBE__
    cube_fence();
    set_intra_block(PIPE_S, GlobalIntraFlags::ready_local);
    set_intra_block(PIPE_S, GlobalIntraFlags::cube_forward_local);
#else
    wait_intra_block(PIPE_S, GlobalIntraFlags::ready_local);
    dsb(DSB_DDR);
#endif
}
}  // namespace dsv41_k7::runtime::t8
#endif
