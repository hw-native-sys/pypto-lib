// Copyright (c) PyPTO Contributors.
#pragma once

#include <cstdint>
#include <dsv41_k7/prof_trace.hpp>

namespace track3 {

// Shared suffix for the native leaves. Slots 48-49 belong only to the
// standalone Simpler leaf wrappers. All native lanes share slots 0-47.
inline constexpr int StripeEpochArg = 43;
inline constexpr int StripeAddressArg = 44;
inline constexpr int TraceLayerArg = 45;
inline constexpr int TraceAddressArg = 46;
inline constexpr int FaultAddressArg = 47;
inline constexpr int TraceStages = 8;
inline constexpr int SignalWords = 64 / sizeof(uint32_t);

__aicore__ inline int trace_lane(int cluster, int role) {
    return role == 0 ? cluster : 32 + 2 * cluster + role - 1;
}

struct NoStripeConsumer {
    template <typename T>
    __aicore__ inline void operator()(__gm__ T*, int, int, int) const {}
};

// Called after GM payload visibility. The caller reserves a cache line per
// stripe and assigns a distinct nonzero epoch before each invocation.
struct StripePublisher {
    __gm__ int64_t* args;

    template <typename T>
    __aicore__ inline void operator()(__gm__ T*, int owner, int rows, int) const {
        if (rows == 0) return;
        auto* ready = reinterpret_cast<__gm__ uint32_t*>(args[StripeAddressArg]);
        __builtin_cce_st_dev(static_cast<uint32_t>(args[StripeEpochArg]), ready + owner * SignalWords, 0);
        dsb(DSB_DDR);
    }
};

__aicore__ __attribute__((noinline)) inline void write_fault(
    __gm__ int64_t* args, int cluster, int role, int value
) {
    auto* faults = reinterpret_cast<__gm__ int32_t*>(args[FaultAddressArg]);
    st_dev(static_cast<int32_t>(value), faults + trace_lane(cluster, role), 0);
    dsb(DSB_DDR);
}

struct PhaseTrace {
#if DSV41_PROFILE_MODE == 1
    dsv41_k7::CoreTracer tracer;
    uint64_t start;
    uint16_t metadata;
#endif

    __aicore__ inline PhaseTrace(__gm__ int64_t* args, int cluster, int role, int aux) {
#if DSV41_PROFILE_MODE == 1
        tracer.init(args[TraceAddressArg], TraceStages, trace_lane(cluster, role));
        metadata = static_cast<uint16_t>((aux << 8) | (args[TraceLayerArg] & 0xff));
        start = DSV41_PROF_BEGIN(tracer);
#endif
    }

    __aicore__ inline void mark(dsv41_k7::ProfStageId stage) {
#if DSV41_PROFILE_MODE == 1
        DSV41_PROF_END(tracer, start, stage, metadata);
        start = DSV41_PROF_BEGIN(tracer);
#endif
    }
};

__aicore__ inline bool stripe_configured(__gm__ int64_t* args) {
    return args[StripeAddressArg] != 0 && args[StripeEpochArg] > 0 && args[StripeEpochArg] <= UINT32_MAX;
}

}  // namespace track3
