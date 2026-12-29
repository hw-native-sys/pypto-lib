// Copyright (c) PyPTO Contributors.
#pragma once
#include "reuse_pv.hpp"

// Shared with the indexed Source path and the frozen S8 replay only.
namespace dsv41_k7::runtime::reuse {
enum Edge { RawLocal = MlaContract::LocalEvent::raw_local,
            NormReady = MlaContract::LocalEvent::norm_ready,
            QueryReady = MlaContract::LocalEvent::query_ready,
            HcRetired = MlaContract::LocalEvent::hc_released,
            PartsReady = MlaContract::LocalEvent::parts_ready,
            MergeReady = MlaContract::LocalEvent::merge_ready,
            LatentReady = MlaContract::LocalEvent::latent_ready };

// FFTS numbers are independent of the local C2V IDs. Each generation
// has exactly 32 Cube or 64 vector arrivals, and each lane consumes once.
enum VectorEvent { CompressedReady = MlaContract::Ffts::compressed_ready,
                   JointStats = MlaContract::Ffts::joint_stats,
                   WindowRows = MlaContract::Ffts::window_rows };
enum CubeEvent {
    MergeLow = MlaContract::Ffts::merge_low,
    AllNorm = MlaContract::Ffts::all_norm,
    DirectQueries = MlaContract::Ffts::direct_queries,
    AllRaw = MlaContract::Ffts::all_raw,
    AllQueries = MlaContract::Ffts::all_queries,
    MergeHigh = MlaContract::Ffts::merge_high,
    LatentHigh = MlaContract::Ffts::latent_high,
    AllParts = MlaContract::Ffts::all_parts,
    LatentLow = MlaContract::Ffts::latent_low
};

struct Probe {
    TargetTrace &trace;
    uint16_t layer;
    __aicore__ inline uint64_t start() const { return trace.begin(); }
    __aicore__ inline void end(uint64_t t, ProfStageId stage, int sub) const { trace.end(t, stage, layer, sub); }
};

#ifdef __DAV_CUBE__
template <int Base> struct OutputTile {
    static constexpr int N = kReuseObWidth;
    static constexpr int Step = 128;
    static constexpr int ScaleBase = Base + N * 1024;
    static_assert(ScaleBase + 32 * N <= (Base == 0 ? GATHER_Q_WIDE : ACT_BASE));
    __aicore__ static inline void preload(Args args, int col) {
        raw_panel<1024 * N>(data<F8>(args, WOB) + col * 1024, Base);
        ScaleB<1024, N> scales;
        TASSIGN(scales, ScaleBase);
        Scale<32, N, Layout::MX_B_NN> src(data<E8>(args, SWB) + col * 32);
        TLOAD<TLoadL2Hint::NotAllocKeep>(scales, src);
    }
    __aicore__ static inline void stage() { stage_rhs<1024, Step, N, Base, ScaleBase>(); }
};

#else
__aicore__ __attribute__((noinline, section(".text.hot.reuse_oa"))) void quantize_oa(Args args, int tile) {
    using Pipe = OAPipe;
    Pipe pipe(nullptr, 0, 0);
    Vec<float, 8, 128> acc;
    TPOP<Pipe, decltype(acc), ONE>(pipe, acc);
    quantize<1024, 8>(acc, data<int8_t>(args, QUANT), data<uint8_t>(args, SCALES_B), tile);
    TFREE<Pipe, ONE>(pipe);
}

#endif
}
