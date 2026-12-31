// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

#include "scatter.hpp"


// The common control flow owns the synchronization decisions. Callbacks
// perform the actual projections, insertions, restores and timing probes.
// Place private_ready at the actual FIX write and V read.
namespace lowlat::moe::hybrid::sync {

// The graph keeps its own H0, Gate and Plan numbers. V0 and V1
// return their dictionary halves separately before the first MX read.
inline constexpr int ActivationSlots = 8;
inline constexpr int EarlyActivation = 14, Activation = 6;
inline constexpr int Lane = TargetMoeContract::kLaneOffset;
inline constexpr int PlanVote = 4, PlanLocal = 7, LastResult = 15;
inline constexpr int InsertLocal = 14, InsertRest = 12, PrefixLocal = 11;
inline constexpr int SharedReady = TargetMoeContract::Intra::kSharedReady;
inline constexpr int FirstInsert = 2;
inline constexpr int Pairs = Relay::Pairs, Depth = Relay::Depth;
inline constexpr int DictFree = 2, DictReady = 6;
// The V1 dictionary generation retires before Cube can return slab 2.
// Its next generation is the four-panel InsertRest.
inline constexpr int DictReadyV1 = InsertRest;
static_assert(DictFree < Lane && DictReady < Lane && DictReady != DictFree);
static_assert(ActivationSlots == 8 && GroupSlots == 4 && MaxJobs == 8);
static_assert(Slots / GroupSlots == RawRelease && RawRelease < Lane);
static_assert(SharedReady == 4 && W2Head == 6);

// A tag identifies a use of a hardware location. It is compiled out on
// device. In particular the two InsertLocal generations share one counter.
enum class Edge : uint8_t {
    Selector, HeadDma, Private, OutputBank, Early, ActivationDone,
    Preload, FirstSpace, RestSpace, FirstLow, LastLow, PlanWords, InsertFirst, InsertRest, Shared, Raw, Tail,
    WeightGroup, PairFree, PairReady, Result, Entry, Coeff,
    DictLease, DictData, DictInput, DictReuse, Gather, GatherFree, HeadExpand,
    RecordReady, RecordFree, Operand, Product, BankFree, AccFree, RelayRead,
    CodeReuse, CodeRead, CodeExpand, CodeBank
};

#ifdef __CCE_AICORE__
#define DSV41_MOE_SYNC __aicore__ __attribute__((always_inline)) inline
using Pipe = pipe_t;
static_assert(EarlyActivation == pto::SYNC_AIV_ONLY_ALL);

// CCEC selects the immediate form at the intrinsic call. Passing a
// constant through an int parameter would still materialize a register.
struct DeviceSyncOps {
    template<Pipe pipe, int id>
    DSV41_MOE_SYNC void send(Edge, int = 0) {
        set_intra_block(pipe, id);
    }
    template<Pipe pipe, int id>
    DSV41_MOE_SYNC void receive(Edge, int = 0) {
        wait_intra_block(pipe, id);
    }
    template<Pipe from, Pipe to, int id>
    DSV41_MOE_SYNC void give(Edge) {
        set_flag(from, to, static_cast<event_t>(id));
    }
    template<Pipe from, Pipe to, int id>
    DSV41_MOE_SYNC void take(Edge) {
        wait_flag(from, to, static_cast<event_t>(id));
    }
    template<Pipe pipe>
    DSV41_MOE_SYNC void send(int id, Edge, int = 0) {
        set_intra_block(pipe, id);
    }
    template<Pipe pipe>
    DSV41_MOE_SYNC void receive(int id, Edge, int = 0) {
        wait_intra_block(pipe, id);
    }
    template<Pipe pipe, int id>
    DSV41_MOE_SYNC void arrive(Edge, int = 0) {
        ffts_cross_core_sync(pipe, pto::getFFTSMsg(0, id));
    }
    template<Pipe pipe, int id>
    DSV41_MOE_SYNC void acquire(Edge) {
        wait_flag_dev(pipe, id);
    }
    template<Pipe from, Pipe to>
    DSV41_MOE_SYNC void give(int id, Edge, int = 0) {
        set_flag(from, to, static_cast<event_t>(id));
    }
    template<Pipe from, Pipe to>
    DSV41_MOE_SYNC void take(int id, Edge, int = 0) {
        wait_flag(from, to, static_cast<event_t>(id));
    }
};
#else
#define DSV41_MOE_SYNC inline
enum Pipe : uint8_t { PIPE_S, PIPE_FIX, PIPE_V, PIPE_MTE1, PIPE_MTE2, PIPE_MTE3, PIPE_M };
#endif

// V0 local 10 and 11 belong to the attention prolog.
DSV41_MOE_SYNC int result_ticket(int group) {
    return group < 10 ? group : group == 10 ? RawRelease : LastResult;
}

template<class SyncOps>
struct Protocol {
    SyncOps ops;

    // FFN is the last L1 reader. The two halves have separate producers
    // and neither relies on a rank-wide dictionary barrier.
    DSV41_MOE_SYNC void release_dictionary() {
        ops.template send<PIPE_MTE1, DictFree>(Edge::DictLease);
        ops.template send<PIPE_MTE1, DictFree + Lane>(Edge::DictLease);
    }
    DSV41_MOE_SYNC void dictionary_input() {
        ops.template give<PIPE_MTE2, PIPE_V, 4>(Edge::DictInput);
    }
    template<class Encode, class Insert>
    DSV41_MOE_SYNC void dictionary(bool secondary, Encode encode, Insert insert) {
        ops.template take<PIPE_MTE2, PIPE_V, 4>(Edge::DictInput);
        encode();
        ops.template give<PIPE_V, PIPE_MTE3, 4>(Edge::DictData);
        ops.template take<PIPE_V, PIPE_MTE3, 4>(Edge::DictData);
        ops.template receive<PIPE_MTE3, DictFree>(Edge::DictLease);
        insert();
        if (secondary) {
            ops.template send<PIPE_MTE3, DictReadyV1>(Edge::DictData);
            ops.template give<PIPE_MTE3, PIPE_MTE2, 5>(Edge::DictReuse);
        } else {
            ops.template send<PIPE_MTE3, DictReady>(Edge::DictData);
        }
    }
    template<bool Abort = false>
    DSV41_MOE_SYNC void await_dictionary() {
        constexpr Pipe consumer = Abort ? PIPE_S : PIPE_MTE1;
        ops.template receive<consumer, DictReady>(Edge::DictData);
        ops.template receive<consumer, DictReadyV1 + Lane>(Edge::DictData);
    }
    DSV41_MOE_SYNC void reuse_dictionary() {
        ops.template take<PIPE_MTE3, PIPE_MTE2, 5>(Edge::DictReuse);
    }
    template<class Expand>
    DSV41_MOE_SYNC void head_loaded(Expand expand) {
        ops.template give<PIPE_MTE2, PIPE_V, 5>(Edge::HeadExpand);
        ops.template take<PIPE_MTE2, PIPE_V, 5>(Edge::HeadExpand);
        expand();
        // MTE3 retires the expansion before releasing the head.
        ops.template give<PIPE_V, PIPE_MTE3, 7>(Edge::HeadExpand);
        ops.template take<PIPE_V, PIPE_MTE3, 7>(Edge::HeadExpand);
        ops.template give<PIPE_MTE2, PIPE_MTE3, 7>(Edge::HeadDma);
    }

    // W13 feeds two K fragments per physical record. The two L0
    // banks and the five MTE2 records advance independently.
    DSV41_MOE_SYNC void record_ready(int slab) {
        ops.template give<PIPE_MTE2, PIPE_MTE1>(slab, Edge::RecordReady);
    }
    DSV41_MOE_SYNC void record_acquire(int slab) {
        ops.template take<PIPE_MTE2, PIPE_MTE1>(slab, Edge::RecordReady);
    }
    DSV41_MOE_SYNC void record_release(int slab) {
        ops.template give<PIPE_MTE1, PIPE_MTE2>(slab, Edge::RecordFree);
        ops.template take<PIPE_MTE1, PIPE_MTE2>(slab, Edge::RecordFree);
    }
    template<int Bank>
    DSV41_MOE_SYNC void w13_release() {
        ops.template give<PIPE_M, PIPE_MTE1, Bank+2>(Edge::BankFree);
    }
    template<int Bank>
    DSV41_MOE_SYNC void w13_acquire() {
        ops.template take<PIPE_M, PIPE_MTE1, Bank+2>(Edge::BankFree);
    }
    template<int Bank>
    DSV41_MOE_SYNC void operand_ready() {
        ops.template give<PIPE_MTE1, PIPE_M, Bank>(Edge::Operand);
    }
    template<int Bank>
    DSV41_MOE_SYNC void await_operand() {
        ops.template take<PIPE_MTE1, PIPE_M, Bank>(Edge::Operand);
    }
    template<int Bank>
    DSV41_MOE_SYNC void send_product() {
        ops.template give<PIPE_M, PIPE_FIX, Bank>(Edge::Product);
        ops.template take<PIPE_M, PIPE_FIX, Bank>(Edge::Product);
    }

    // W2 can start loading another A/B bank while FIX is still reading
    // the current accumulator. Seed and drain each credit exactly once.
    DSV41_MOE_SYNC void w2_start() {
        ops.template give<PIPE_M, PIPE_MTE1, 0>(Edge::BankFree);
        ops.template give<PIPE_M, PIPE_MTE1, 1>(Edge::BankFree);
        ops.template give<PIPE_FIX, PIPE_M, 0>(Edge::AccFree);
        ops.template give<PIPE_FIX, PIPE_M, 1>(Edge::AccFree);
    }
    template<int Bank>
    DSV41_MOE_SYNC void w2_load() {
        ops.template take<PIPE_M, PIPE_MTE1, Bank>(Edge::BankFree);
    }
    template<int Bank>
    DSV41_MOE_SYNC void w2_multiply() {
        operand_ready<Bank>();
        await_operand<Bank>();
        ops.template take<PIPE_FIX, PIPE_M, Bank>(Edge::AccFree);
    }
    template<int Bank>
    DSV41_MOE_SYNC void w2_fix() {
        ops.template give<PIPE_M, PIPE_MTE1, Bank>(Edge::BankFree);
        send_product<Bank>();
    }
    template<int Bank>
    DSV41_MOE_SYNC void w2_stored() {
        ops.template give<PIPE_FIX, PIPE_M, Bank>(Edge::AccFree);
    }
    DSV41_MOE_SYNC void w2_drain() {
        w2_load<0>();
        w2_load<1>();
        ops.template take<PIPE_FIX, PIPE_M, 0>(Edge::AccFree);
        ops.template take<PIPE_FIX, PIPE_M, 1>(Edge::AccFree);
    }
    DSV41_MOE_SYNC void relay_queued() {
        ops.template give<PIPE_MTE3, PIPE_V, 5>(Edge::RelayRead);
    }
    DSV41_MOE_SYNC void before_h1_compute() {
        ops.template take<PIPE_MTE3, PIPE_V, 5>(Edge::RelayRead);
    }

    // The Plan FFTS certifies all C0 commands and the four-byte U.
    // Forward it from MTE2 before the two private loads. S never reads
    // a vector's copy until the actual MTE2 -> S credit is consumed.
    template<class Load>
    DSV41_MOE_SYNC void receive_plan(bool secondary, Load load) {
        ops.template acquire<PIPE_MTE2, PlanVote>(Edge::Entry);
        if (!secondary)
            ops.template send<PIPE_MTE2, PlanLocal>(Edge::Entry);
        load();
        ops.template give<PIPE_MTE2, PIPE_S, 0>(Edge::PlanWords);
        ops.template take<PIPE_MTE2, PIPE_S, 0>(Edge::PlanWords);
    }
    DSV41_MOE_SYNC void await_plan() {
        ops.template receive<PIPE_S, PlanLocal>(Edge::Entry);
    }

    // Only the 30 fixed first-row owners get this pre-Plan generation.
    DSV41_MOE_SYNC void selector_ready(int owner) {
        if (is_prefix_owner(owner))
            ops.template send<PIPE_MTE2, InsertLocal>(Edge::Selector);
    }
    DSV41_MOE_SYNC void await_selector() {
        ops.template receive<PIPE_S, InsertLocal + Lane>(Edge::Selector);
    }

    // SharedReady uses local flag 4. Private jobs use only V0.
    template<bool Cube>
    DSV41_MOE_SYNC void private_ready(int job) {
        const int flag = job == 4 ? 5 : job == 5 ? 8 : job;
        if constexpr (Cube) ops.template send<PIPE_FIX>(flag, Edge::Private, job);
        else ops.template receive<PIPE_V>(flag, Edge::Private, job);
    }

    // V0 and Cube have three private L1 code banks. The V0->Cube
    // ticket and the opposite FIX->V0 ticket have distinct directions.
    // A bank is reused only after its consumer has retired the matching
    // FIX. All S selectors and the X4 dictionary use separate IDs.
    template<class Read, class Expand, class Insert>
    DSV41_MOE_SYNC void produce_codes(int job, int jobs, Read read, Expand expand, Insert insert) {
        if (job) ops.template take<PIPE_MTE3, PIPE_MTE2, 6>(Edge::CodeReuse);
        read();
        ops.template give<PIPE_MTE2, PIPE_V, 6>(Edge::CodeRead);
        ops.template take<PIPE_MTE2, PIPE_V, 6>(Edge::CodeRead);
        expand();
        ops.template give<PIPE_V, PIPE_MTE3, 6>(Edge::CodeExpand);
        ops.template take<PIPE_V, PIPE_MTE3, 6>(Edge::CodeExpand);
        insert();
        ops.template send<PIPE_MTE3>(job % CodeBanks, Edge::CodeBank, job);
        if (job+1 < jobs) ops.template give<PIPE_MTE3, PIPE_MTE2, 6>(Edge::CodeReuse);
    }
    DSV41_MOE_SYNC void await_codes(int job) {
        ops.template receive<PIPE_MTE1>(job % CodeBanks, Edge::CodeBank, job);
    }
    // With the final W13 band in bank zero MTE1 can return both
    // other E8 banks before extracting any part of this last band.
    DSV41_MOE_SYNC void release_early() {
        ops.template send<PIPE_MTE1, W2PreloadFlag + Lane>(Edge::Preload);
    }

    // Slab numbers are zero-based. At slab 2 the low X4 data has a
    // separate credit from the upper weights. Start the first W2
    // fetch right here so the final two W13 slabs can still be live.
    template<class Fetch>
    DSV41_MOE_SYNC void return_slab(int slab, Fetch fetch) {
        if (slab==0) {
            ops.template send<PIPE_MTE1, Lane>(Edge::FirstSpace);
        } else if (slab==2) {
            ops.template send<PIPE_MTE1, Lane+1>(Edge::RestSpace);
            ops.template give<PIPE_MTE1, PIPE_MTE2, 5>(Edge::FirstLow);
            ops.template take<PIPE_MTE1, PIPE_MTE2, 5>(Edge::FirstLow);
            fetch();
        }
    }

    template<class Panel, class Fetch, class Retire>
    DSV41_MOE_SYNC void cube_jobs(int jobs, Panel panel, Fetch first_low, Retire retire) {
        int result_base = 0;
        if (!jobs) {
            // An idle owner has still received X4 and consumed Shared.
            release_early();
            return_slab(0,first_low);
            return_slab(2,first_low);
        }
        for (int j = 0; j < jobs; ++j) panel(j, result_base);
        retire();
        ops.template give<PIPE_MTE1, PIPE_MTE2, 6>(Edge::LastLow);
        ops.template take<PIPE_MTE1, PIPE_MTE2, 6>(Edge::LastLow);
    }

    template<class Schedule, class Project, class Send, class PrefixTrace, class ActivationTrace>
    DSV41_MOE_SYNC void vector_jobs(const Schedule& schedule, int jobs, Project project, Send send,
                                    PrefixTrace prefix_trace, ActivationTrace activation_trace) {
        // The schedule sorts twelve early slots. Only the last local job
        // contributing to slots [0,8) gates the first activation DMA.
        const int early = schedule.early_jobs;
        const int release = schedule.front;
        if (!early) prefix_trace(0);
        if (!release) {
            activation_trace(0);
            ops.template arrive<PIPE_MTE3, EarlyActivation>(Edge::Early, 0);
        }
        int result_base = 0;
        // Seed three banks, then refill each one after its FIX credit.
        // A single issue site covers both the seed and the steady state.
#ifdef __CCE_AICORE__
#pragma clang loop unroll(disable)
#endif
        for (int j = -CodeBanks; j < jobs; ++j) {
            if (j >= 0) {
                project(j, result_base, j + 2 < jobs);
                if (j + 1 == early) prefix_trace(early);
                if (j + 1 == release) {
                    activation_trace(release);
                    ops.template arrive<PIPE_MTE3, EarlyActivation>(Edge::Early, release);
                }
            }
            if (j + CodeBanks < jobs) send(j + CodeBanks);
        }
    }

    DSV41_MOE_SYNC void reuse_output(int job) {
        if (job >= 2) ops.template take<PIPE_MTE3, PIPE_V>(6 + (job & 1), Edge::OutputBank, job);
    }
    DSV41_MOE_SYNC void output_stored(int job, bool more) {
        if (more) ops.template give<PIPE_MTE3, PIPE_V>(6 + (job & 1), Edge::OutputBank, job + 2);
    }

    DSV41_MOE_SYNC void v1_activations() {
        ops.template arrive<PIPE_MTE3, EarlyActivation>(Edge::Early);
        ops.template arrive<PIPE_MTE3, Activation>(Edge::ActivationDone);
    }
    DSV41_MOE_SYNC void v0_activations() {
        ops.template acquire<PIPE_MTE3, EarlyActivation>(Edge::Early);
        ops.template arrive<PIPE_MTE3, Activation>(Edge::ActivationDone);
        ops.template acquire<PIPE_MTE3, Activation>(Edge::ActivationDone);
    }

    // V1 can gather in UB while MTE1 still reads W13. Its MTE3
    // early publication borrows the E8 banks returned by #10. The
    // last activation waits for every V0 store after the final FIX.
    template<bool Early, class Transfer>
    DSV41_MOE_SYNC void relay(Transfer& transfer) {
        ops.template acquire<PIPE_MTE2, Early ? EarlyActivation : Activation>(
            Early ? Edge::Early : Edge::ActivationDone);
        transfer.template gather<Early>();
        ops.template give<PIPE_MTE2, PIPE_MTE3, 3>(Edge::Gather);
        ops.template take<PIPE_MTE2, PIPE_MTE3, 3>(Edge::Gather);
        transfer.template publish<Early>();
    }

    template<class Transfer, class Drain>
    DSV41_MOE_SYNC void v1_insert(Transfer transfer, Drain drain) {
        ops.template receive<PIPE_MTE3, W2PreloadFlag>(Edge::Preload);
        relay<true>(transfer);
        ops.template give<PIPE_MTE3, PIPE_MTE2, 3>(Edge::GatherFree);
        ops.template take<PIPE_MTE3, PIPE_MTE2, 3>(Edge::GatherFree);
        ops.template take<PIPE_MTE2, PIPE_MTE3, 7>(Edge::HeadDma);
        ops.template receive<PIPE_MTE3, 0>(Edge::FirstSpace);
        transfer.template insert<0, FirstInsert>();
        ops.template send<PIPE_MTE3, InsertLocal>(Edge::InsertFirst);
        ops.template receive<PIPE_MTE3, 1>(Edge::RestSpace);
        transfer.template insert<FirstInsert, W2Head - FirstInsert>();
        ops.template send<PIPE_MTE3, InsertRest>(Edge::InsertRest);
        relay<false>(transfer);
        ops.template send<PIPE_MTE3, PrefixLocal>(Edge::Tail);
        drain();
    }

    // This V0 edge is after both the last private read and SharedReady.
    // FIX may now reuse the private UB and local IDs [0, 12).
    DSV41_MOE_SYNC void finish_vector(int role) {
        ops.template receive<PIPE_V, SharedReady>(Edge::Shared);
        if (role == 1)
            ops.template send<PIPE_V, RawRelease>(Edge::Raw);
    }
    DSV41_MOE_SYNC void cube_handoff() {
        // Only FIX depends on the last V0 read. MTE1 gets the relay tickets.
        ops.template receive<PIPE_FIX, RawRelease>(Edge::Raw);
    }
    DSV41_MOE_SYNC void await_first_pair() {
        ops.template receive<PIPE_MTE1, InsertLocal + Lane>(Edge::InsertFirst);
    }

    // The two initial weight groups need their own completion credits.
    // MTE2 -> MTE1 #5/#6 are retired before pair 5/6 can be refilled.
    template<int First>
    DSV41_MOE_SYNC void weights_issued(int count) {
        static_assert(First == 6 || First == 10);
        if (count > First)
            ops.template give<PIPE_MTE2, PIPE_MTE1, First == 6 ? 5 : 6>(Edge::WeightGroup);
    }

    template<class Append, class Begin, class End, class Refill>
    DSV41_MOE_SYNC int w2_pairs(int count, int cut, Append append, Begin begin, End end, Refill refill) {
        int routed = 0, pair = 0;
#ifdef __CCE_AICORE__
#pragma clang loop unroll(disable)
#endif
        for (int j = 0; j < count; j += 2) {
            if (j == FirstInsert) ops.template receive<PIPE_MTE1, InsertRest + Lane>(Edge::InsertRest);
            if (j == 6) ops.template take<PIPE_MTE2, PIPE_MTE1, 5>(Edge::WeightGroup);
            if (j == 10) ops.template take<PIPE_MTE2, PIPE_MTE1, 6>(Edge::WeightGroup);
            if (j == cut) {
                const auto start = begin();
                ops.template receive<PIPE_MTE1, PrefixLocal + Lane>(Edge::Tail);
                end(start);
            }
            if (j >= Depth) ops.template take<PIPE_MTE2, PIPE_MTE1>(pair, Edge::PairReady, j);
            const int address = ring_address(pair * 2);
            routed = append(j, address, routed);
            if ((j & 2) || j + 2 >= count)
                ops.template send<PIPE_FIX>(result_ticket(j / GroupSlots), Edge::Result, j);
            if (j + Depth < count) {
                ops.template give<PIPE_MTE1, PIPE_MTE2>(pair, Edge::PairFree, j);
                ops.template take<PIPE_MTE1, PIPE_MTE2>(pair, Edge::PairFree, j);
                refill(j + Depth, address);
                ops.template give<PIPE_MTE2, PIPE_MTE1>(pair, Edge::PairReady, j + Depth);
            }
            if (++pair == Pairs) pair = 0;
        }
        return routed;
    }

    template<class Begin, class Consume>
    DSV41_MOE_SYNC unsigned restore(int count, Begin begin, Consume consume) {
        unsigned cursor = 0, routed = 0;
        for (int slot = 0; slot < count; ++slot) {
            const auto tick = begin();
            if (slot % GroupSlots == 0) {
                ops.template receive<PIPE_V>(result_ticket(slot / GroupSlots), Edge::Result, slot);
                cursor = result_address(slot, routed);
            }
            consume(slot, tick, cursor, routed);
        }
        return routed;
    }
};

#ifdef __CCE_AICORE__
using DeviceProtocol = Protocol<DeviceSyncOps>;
#endif
#undef DSV41_MOE_SYNC
} // namespace lowlat::moe::hybrid::sync
