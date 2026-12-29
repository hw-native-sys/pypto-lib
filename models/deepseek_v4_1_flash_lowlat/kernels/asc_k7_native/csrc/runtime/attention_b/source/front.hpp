// Included inside source_mla. Only the Target 8-row specialization uses these credits.
#pragma once
#include <dsv41_k7/mla_local_contract.hpp>
#include "index_pack.hpp"
namespace split {
using namespace ::dsv41;
using namespace ::mk1;
using Overlap = ::resident::MlaFrontOverlap<TimedSource>;
constexpr int Q = pto::SYNC_AIC_FLAG;
constexpr int I = SourceContract::LocalEvent::index_projection;
constexpr int P = SourceContract::LocalEvent::source_projection;
constexpr int Main = SourceContract::LocalEvent::main;
constexpr int Indexed = SourceContract::LocalEvent::indexed;
constexpr int Pool = SourceContract::LocalEvent::pool;
constexpr int Packed = SourceContract::LocalEvent::packed;
constexpr int KeyFree = SourceContract::LocalEvent::key_free;
static_assert(Q == 11 && P != I && I < QbInputGroup);
static_assert(Main + 16 == 29 && Indexed + 16 == 28 && Packed + 16 == 30);
static_assert(Pool != KeyFree && WindowLocal + 16 == 23 && QbL1Retired + 16 == 31);

// The window has no index projection dependency. Keep its eight
// producers disjoint from norm, reindex-plan and rotary workers.
__aicore__ inline bool window_owner(int b) {
    return b >= 8 && b <= 17 && (b & 3) != 3;
}
__aicore__ inline int window_row(int b) {
    return b - 8 - ((b - 8) >> 2);
}

#ifdef __DAV_CUBE__
template <int N> __aicore__ inline void publish(Acc<N> &acc, __gm__ bfloat16_t *out, int width) {
    ::dsv41::GM<bfloat16_t, M, N> dst(out, {M, N}, {M, width});
    PtoSetWaitFlag<PIPE_M, PIPE_FIX>();
    TSTORE(dst, acc);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
    // The next raw/query vote is on the same FIX queue. Readers
    // acquire the vote before loading. No scalar reads the payload.
}

template <int N> __aicore__ inline void qa(StageArgs a, int col, bool query, bool carry) {
    auto *x = mk1::data<F>(a, 0);
    auto *sx = mk1::data<S>(a, 1);
    PackedQaStage<N, PackedLongK, true> stage;
    PackedQaStage<N, PackedTailK, true> tail;
    Acc<N> acc;
    TASSIGN(acc, 0);
    MxCubePipeline pipe;
    pipe.start();
    wait_flag_dev(PIPE_MTE2, Q);
    stage.activation_only(x, sx, 0, 0, carry);
    stage.activation_only(x, sx, PackedLongK, 1, carry);
    tail.activation_only(x, sx, 2 * PackedLongK, 2, carry);
    stage.compute(acc, pipe, 0);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
    qb_preload<true, true, true>(a, a.block);
    stage.compute(acc, pipe, 1);
    tail.compute(acc, pipe, 2);
    pipe.drain();
    publish<N>(acc, mk1::data<bfloat16_t>(a, query ? 6 : 7) + col, query ? PackedQueryWidth : PackedKvWidth);
}

__aicore__ inline void qb(StageArgs a, int b) {
    Acc<QbTile> acc;
    TASSIGN(acc, 0);
    MxCubePipeline pipe;
    pipe.start();
    auto *x = mk1::data<F>(a, 11);
    auto *sx = mk1::data<S>(a, 12);
    QbStage<512, true> first;
    QbStage<256, true> last;
    wait_flag_dev(PIPE_MTE2, QbInputGroup);
    tree::admit<512, 0>(x, sx);
    tree::admit<512, 1>(x, sx);
    tree::admit<256, 2>(x, sx);
    compute_qb<512, true, true, true>(first, acc, pipe, 0);
    compute_qb<512, true, true, true>(first, acc, pipe, 1);
    compute_qb<256, true, true, true>(last, acc, pipe, 2);
    pipe.drain();
    set_intra_block(PIPE_MTE1, QbL1Retired);
    set_intra_block(PIPE_MTE1, QbL1Retired + 16);
    if ((b & 3) == 3) {
        RopePanel panel;
        TASSIGN(panel, RopePanelUb);
        PtoSetWaitFlag<PIPE_M, PIPE_FIX>();
        TEXTRACT<RopePanel, Acc<QbTile>, AccToVecMode::SingleModeVec1>(panel, acc, 0, 0);
        set_intra_block(PIPE_FIX, LocalRopeReady + 16);
    } else {
        publish<QbTile>(acc, mk1::data<bfloat16_t>(a, 15) + b * QbTile, QbWidth);
    }
}

// Projection-to-archive ownership is fixed by rank and stripe.
// Reindexed layers have a free 52 KiB slot above the two query panels.
// Producer layers use the retired compressor prefix for the same data.
namespace archived {
namespace plan = ::dsv41_k7::source_archive;
constexpr int PlannedBase = 360448;
static_assert(PlannedBase >= linear::Input + 21120 && PlannedBase + 6 * scan::ArchivePanelBytes <= 524288);
__aicore__ inline void install(const __gm__ aux::SourceArgs &a, int b, bool planned, const Overlap &o) {
    if (b < 8)
        return;
    const auto start = o.probe.begin();
    auto *list = aux::pointer<int64_t>(a.scan);
    if (!list[20] || list[21] != plan::Seed)
        return;
    const int ratio = a.ratio;
    const int producer = 2 * (b / 8 - 1);
    const int stripe = plan::stripe(a.fine.rank, b);
    const int index = stripe * (16 / ratio) + plan::first(ratio, producer);
    const int count = 2 * plan::count(ratio, producer);
    auto *base =
        aux::pointer<uint8_t>(list[20]) + source_v2::Rotation::First + (ratio == 1 ? source_v2::Rotation::Extra : 0);
    auto *dst = reinterpret_cast<__cbuf__ uint8_t *>(planned ? PlannedBase : scan::WidePayloadL1);
    pto_copy_gm_to_cbuf_align_v2<uint8_t>(dst, base + index * scan::ArchivePanelBytes, 0, 1,
                                          count * scan::ArchivePanelBytes, 0, 0, false, 0, 0, 0);
    o.probe.end(start, 0xac);
}
} // namespace archived
#include "first_query.hpp"
#include "joint_query.hpp"

__aicore__ inline void cube(const Input &input, const int64_t *in, int b, const Overlap &o) {
    const auto &probe = o.probe;
    const int64_t descriptors[] = {in[5],  in[6], in[7],  in[8],  in[9],  in[10], in[11], in[12],
                                   in[13], in[3], in[14], in[15], in[16], in[17], in[18], in[19]};
    const StageArgs a{descriptors, b, mk1::Clusters};
    const bool indexed = o.bridge.layer_id >= 2;
    if (!input.primed && indexed) {
        linear::prime(o.bridge.layer, b);
    } else if (!input.primed) {
        qa_packed<true, false, true, false, true>(a, b);
        const auto t = probe.begin();
        QbStage<512, true> head;
        preload<true, true>(head, mk1::data<F>(a, 13), mk1::data<S>(a, 14), b * QbTile, 0, 0);
        probe.end(t, 0x98);
    }
    // Only V0 of clusters 0..7 publishes a normalized row.
    if (b >= 8)
        ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0, QbInputGroup));
    auto t = probe.begin();
    const bool fresh = o.bridge.hc_overlap.fresh;
    if (fresh) {
        if (!fresh_coeff_owner(b))
            wait_intra_block(PIPE_FIX, InputRmsReady);
        wait_intra_block(PIPE_FIX, InputRmsReady + 16);
        ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0, Q));
    }
    probe.end(t, 0x90);
    t = probe.begin();
    const auto *src = aux::pointer<const aux::SourceArgs>(o.bridge.layer.source);
    if (indexed) {
        const linear::Bank w(o.bridge.layer, b);
        if (b >= 28) {
            ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0, RawQueryFlag));
            wait_flag_dev(PIPE_MTE2, Q);
            probe.end(t, 0xa8);
            const auto time = probe.begin();
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
            if (compression::score_owner(src->reindex, b)) {
                const auto p = compression::score(o.bridge.layer.source_score, b);
                compression::activation(p);
                compression::contract<16>(p);
                reuse::raw_panel<linear::Plan::qb>(w.main(), linear::Query);
                probe.end(time, 0xa5);
            }
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
            probe.end(time, 0xa0);
        } else {
            first::project(a, w, fresh, probe);
            probe.end(t, 0x91);
            ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0, RawQueryFlag));
        }
    } else {
        if (b < 24)
            qa<64>(a, (b < 8 ? b : b - 8) * 64, b >= 8, !fresh);
        else
            qa<32>(a, 1024 + (b - 24) * 32, true, !fresh);
        probe.end(t, 0x91);
        ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0, RawQueryFlag));
    }
    t = probe.begin();
    wait_flag_dev(PIPE_FIX, RawQueryFlag);
    if (b < 8 || (indexed && window_owner(b)))
        set_intra_block(PIPE_FIX, RawLocal);
    if (!indexed && b < 8)
        set_intra_block(PIPE_FIX, RawLocal + 16);
    probe.end(t, 0x92);
    if (!indexed)
        o.projection();
    t = probe.begin();
    if (b < 8) {
        wait_intra_block(PIPE_FIX, QNormReady);
        ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0, QbInputGroup));
    }
    probe.end(t, 0x93);
    t = probe.begin();
    if (indexed)
        joint::project(a, b, *src, probe, o);
    else
        qb(a, b);
    probe.end(t, 0x94);
    t = probe.begin();
#if DSV41_PROFILE_MODE == 1
    PtoSetWaitFlag<PIPE_FIX, PIPE_S>();
    probe.end(t, 0xa6);
#endif
    if ((b & 3) == 3) {
        if (indexed)
            wait_intra_block(PIPE_FIX, Main);
        else
            wait_intra_block(PIPE_FIX, WindowLocal + 16);
    }
    if (!indexed) {
        // Only window-only layers have no later index grant.
        ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0, Q));
        wait_flag_dev(PIPE_FIX, Q);
        set_intra_block(PIPE_FIX, Main);
        set_intra_block(PIPE_FIX, Main + 16);
        probe.end(t, 0x96);
        PtoSetWaitFlag<PIPE_FIX, PIPE_MTE2>();
        return;
    }
    // The scan's C2 includes all 32 index stores, all QB FIX or RoPE
    // stores, eight window writers and, on reindex, the plan.
    probe.end(t, 0x96);
    wait_intra_block(PIPE_FIX, Packed + 16);
    if ((src->reindex && b < 8) || window_owner(b))
        wait_intra_block(PIPE_FIX, WindowLocal);
    ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0, I));
    t = probe.begin();
    if (!src->reindex) {
        const auto p = compression::latent(*src, b);
        if (src->ratio == 2)
            compression::contract<32>(p);
        else
            compression::contract<16>(p);
        if (b >= kStepRows)
            set_intra_block(PIPE_MTE1, KeyFree);
        if (!b)
            set_intra_block(PIPE_MTE1, live::WeightFree + 16);
        archived::install(*src, b, false, o);
        ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0, P));
#if DSV41_PROFILE_MODE == 1
        PtoSetWaitFlag<PIPE_FIX, PIPE_S>();
#endif
    }
    probe.end(t, 0xa2);
    if (!src->reindex && b < kStepRows) {
        wait_flag_dev(PIPE_FIX, P);
        set_intra_block(PIPE_FIX, Pool);
    }
    // Window reads Q on MTE2. For producers, the first five
    // compressor loads are independent of this last-consumer edge.
    PtoSetWaitFlag<PIPE_FIX, PIPE_MTE2>();
}
#endif

#ifdef __DAV_VEC__
__aicore__ inline void release(int local) {
    PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
    dsb(DSB_DDR);
    set_intra_block(PIPE_S, local);
}

// L24..36 only consume the rank-owned pool. Eight local producers
// divide its 2048 IDs. The final slice carries the one length record.
__aicore__ __attribute__((noinline)) inline void plan_owned(const __gm__ aux::SourceArgs &src, int b) {
    constexpr int Size = scan::Pool, Slice = Size / 8;
    static_assert(Slice == 256);
    const int row = src.fine.rank;
    auto *packet = aux::pointer<int64_t>(src.plan);
    auto *pool = phase2_data<int32_t>(packet, 0) + row * Size;
    auto *out = phase2_data<int32_t>(packet, 3) + row * (Size + 16);
    WordTile<Slice> ids;
    TASSIGN(ids, 0);
    aux::GlobalRow<Slice> from(pool + b * Slice), to(out + b * Slice);
    TLOAD(ids, from);
    PtoSetWaitFlag<PIPE_MTE2, PIPE_MTE3>();
    TSTORE(to, ids);
    if (b == 7) {
        // The fixed S8 entry has anchor >=16384, hence at least
        // 2049 logical blocks. All valid sorted prefixes need a plan.
        PtoSetWaitFlag<PIPE_MTE2, PIPE_S>();
        int valid = Size;
        if (ids.GetValue(Slice - 1) < 0) {
            int lo = 0;
            while (lo < valid) {
                const int mid = (lo + valid) / 2;
                if (::dsv41::load_device_i32(pool + mid) >= 0)
                    lo = mid + 1;
                else
                    valid = mid;
            }
        }
        WordTile<16> meta;
        TASSIGN(meta, Slice * 4);
        TEXPANDS(meta, -1);
        PtoSetWaitFlag<PIPE_V, PIPE_S>();
        meta.SetValue(0, 0);
        meta.SetValue(1, valid);
        PtoSetWaitFlag<PIPE_S, PIPE_MTE3>();
        aux::GlobalRow<16> end(out + Size);
        TSTORE<static_cast<pto::TStoreL2Hint>(12)>(end, meta);
    }
}

template <int Role> __aicore__ inline void vector(const int64_t *in, int b, const Overlap &o, __gm__ float *inv) {
    const auto &probe = o.probe;
    const bool writer = Role == 1 && b < 8;
    const bool indexed = o.bridge.layer_id >= 2;
    if (!indexed && (Role == 1 || b >= 8))
        ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0, WindowAll));
    auto t = probe.begin();
    if (o.bridge.hc_overlap.fresh) {
        if (!fresh_coeff_owner(b)) {
            prepare_front_input(in, b);
            release(InputRmsReady);
        } else if constexpr (Role == 2) {
            // One 128-column call covers both original 64-column
            // bands. V0 ran Sinkhorn and owes no input ticket.
            const int64_t rms[] = {in[0], in[1], in[2], in[3], in[4], in[5], in[6], mk1::Rows, 1, Eps};
            mk1_stage_rms::dsv41::finish<128, true>({rms, b, mk1::Clusters}, fresh_rms_column(b));
            release(InputRmsReady);
        }
    }
    probe.end(t, 0x90);
    const StageArgs a{in, b, mk1::Clusters};
    t = probe.begin();
    if constexpr (Role == 2) {
        if (!indexed && b < 8)
            wait_intra_block(PIPE_S, RawLocal);
    }
    probe.end(t, 0x92);
    t = probe.begin();
    if constexpr (Role == 1) {
        if (writer)
            tree::write_row(a, inv, b);
        if (indexed && window_owner(b)) {
            const int64_t kv[] = {in[12], in[20], in[21], in[22], in[23], in[24], mk1::Rows};
            wait_intra_block(PIPE_S, RawLocal);
            mk1_stage_publish::run_native_i32({kv, window_row(b), mk1::Rows});
            release(WindowLocal);
        }
    } else {
        if (!indexed && b < 8) {
            const int64_t kv[] = {in[12], in[20], in[21], in[22], in[23], in[24], mk1::Rows};
            mk1_stage_publish::run_native_i32({kv, b, mk1::Rows});
            PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
            dsb(DSB_DDR);
            if (!indexed)
                ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0, WindowAll));
        }
    }
    probe.end(t, 0x93);
    t = probe.begin();
    const bool reindex = o.bridge.layer_id > 20;
    if constexpr (Role == 2) {
        if (indexed) {
            const auto start = probe.begin();
            const auto &src = *aux::pointer<const aux::SourceArgs>(o.bridge.layer.source);
            index_pack::run(aux::pointer<int64_t>(src.query), b, src.fine.rank);
            set_intra_block(PIPE_S, Packed);
            probe.end(start, 0xa3);
            if (!b && !reindex)
                live::reserve_weight(src);
        }
        if (!indexed && (b & 3) == 3) {
            qb_rotate_tail(a);
            release(WindowLocal);
        }
        probe.end(t, 0xa7);
    } else {
        o.window_history();
        if (reindex && b < 8) {
            const auto start = probe.begin();
            const auto &src = *aux::pointer<const aux::SourceArgs>(o.bridge.layer.source);
            plan_owned(src, b);
            release(WindowLocal);
            probe.end(start, 0xa4);
        }
        if (indexed && (b & 3) == 3) {
            // The plan has released its low UB. The row norm writer
            // has also retired before QB can produce this panel.
            const auto start = probe.begin();
            qb_rotate_tail(a);
            release(Main);
            probe.end(start, 0xa9);
        }
    }
    probe.end(t, 0x95);
    t = probe.begin();
    if (!indexed) {
        wait_flag_dev(PIPE_S, WindowAll);
        wait_intra_block(PIPE_S, QbL1Retired);
        wait_intra_block(PIPE_S, Main);
    }
    if (Role == 1 && indexed && !reindex) {
        if (b < kStepRows) {
            // All previous low-UB consumers, including RoPE, retired.
            PtoSetWaitFlag<PIPE_V, PIPE_MTE2>();
            const auto &src = *aux::pointer<const aux::SourceArgs>(o.bridge.layer.source);
            live::prepare(src, b);
        }
        wait_intra_block(PIPE_S, b < kStepRows ? Pool : KeyFree);
    }
    dsb(DSB_DDR);
    probe.end(t, 0x96);
}
#endif
} // namespace split
