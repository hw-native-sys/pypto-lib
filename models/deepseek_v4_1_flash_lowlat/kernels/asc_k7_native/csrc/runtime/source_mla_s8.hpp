// Target-only S8 non-Reuse path. Included in dsv41_k7::runtime after
// SourceTrace and TimedSource have been defined.
#pragma once
#include <dsv41_k7/mla_local_contract.hpp>
namespace source_mla {
using SourceContract = ::dsv41_k7::SourceMlaContract;
static_assert(SourceContract::layers == 8 &&
              SourceContract::Geometry::scan_slots == 2 &&
              SourceContract::Geometry::topk_per_stripe == 320);

namespace aux = ::dsv41::aux;
namespace scan = ::dsv41::aux::source_scan;
namespace attend = ::mk1_stage_attend;

// The only H1 layout dependency. The v22 descriptor names normalized BF16
// (4), FP8 (5) and its E8M0 scale (6). Fresh layers own collapse + RMS.
struct Input {
    const __gm__ int64_t* descriptors;
    bool primed;
    __aicore__ inline void bind(int64_t* in) const {
        for (int i = 0; i < mk1_abi::FullDescriptorCount; ++i) in[i] = descriptors[i];
    }
};

// O-B writes the final BF16 ring directly. The ready stripe follows the
// last FIX write and the DDR fence inside mk1::back.
struct Output {
    __gm__ bfloat16_t* wire;
    uint64_t ready;
    uint32_t epoch;
};

__aicore__ inline Output output(uint64_t mesh, uint64_t ready, uint32_t base, int layer) {
    __gm__ bfloat16_t* wire = nullptr;
#ifdef __DAV_CUBE__
    const auto& p = *reinterpret_cast<const __gm__ TargetOneHop*>(mesh);
    wire = reinterpret_cast<__gm__ bfloat16_t*>(target_hc80_wire(p.ring[p.rank], base, layer, false));
#endif
    return {wire, ready, target_hc_generation(base, layer, false)};
}

#include "attention_b/source/projection.hpp"
#include "attention_b/source/qnorm.hpp"
#include "attention_b/source/parallel_score.hpp"
#include "attention_b/source/live_rows.hpp"
#include "attention_b/source/front.hpp"

#ifdef __DAV_CUBE__
// Load the query before O. L0A[0,16KiB) is a last-reader lease from
// attention QK to the second PV. OA and OB prefetch uses only MTE2.
__aicore__ inline void prime_query(mk1::StageArgs args, int block) {
    const attend::PartitionArguments<false> view{args};
    stage_attention_query(view, block / 4, 0);
    PtoSetWaitFlag<PIPE_MTE2, PIPE_MTE1>();
}

__aicore__ inline void window_only(mk1::StageArgs args, int block) {
    const int row = block / 4;
    const int part = block % 4;
    if (part) {
        attend::partition<false, 0>(args, row, part, true, 0, true, false, false, false, false, true);
    } else {
        const attend::PartitionArguments<false> view{args};
        const int base = kStepRows * attend::WindowParts * attend::PartialHeads + row * ::Heads;
        cube_attention<0, ::Heads>(view, row, base, true, 0, true, false, false, false, true);
    }
}
#endif

#include "attention_b/source/resident.hpp"
struct IndexWindow {
    reuse::View view;
    int block;
    uint64_t deferred_hc;
    TargetTrace *trace;
    uint16_t layer;

    __aicore__ inline void during_peer_merge() const {
#ifdef __DAV_CUBE__
        if (deferred_hc) target_onehop_project(deferred_hc, layer, false, *trace);
        const auto t = trace->begin();
        stream::window_cube(view, block);
        // The window's statistics and both normal and causal partials
        // precede this grant. Compressed QK has no dependency on the vote.
        ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0, reuse::AllParts));
        wait_flag_dev(PIPE_FIX, reuse::AllParts);
        reuse::gather::signal_both<PIPE_FIX>(stream::WindowReceipt);
        trace->end(t, kStageMk1Attend, layer, 0x7d);
#else
        if (get_subblockid()) return;
        const auto t = trace->begin();
        stream::window_vector(view, block);
#endif
        trace->end(t, kStageMk1Attend, layer, 0x80 | block);
    }
};

struct SourceIndexContext {
    const __gm__ aux::SourceArgs& args;
    const IndexWindow& window;
    TargetTrace& trace;
    uint16_t layer;
};

#include "attention_b/source/scan.hpp"
#include "attention_b/source/archive.hpp"
#include "attention_b/source/exchange.hpp"
#include "attention_b/source/online.hpp"
#include "attention_b/source/back.hpp"

__aicore__ __attribute__((noinline, section(".text.hot.source_index")))
inline void index(const __gm__ aux::SourceArgs& a, const IndexWindow& w,
                  TargetTrace& trace, uint16_t layer) {
    const auto start = trace.begin();
    SourceTrace phase{trace, start, layer};
    const int b = w.block;
    trace.progress.mark(EnginePhasePoint::kSourceProjection);

    phase.next(aux::SourcePhase::Projection);
#ifdef __DAV_VEC__
    // Before WK starts, these 16 lanes can release the history group.
    // A reindexed layer still needs its plan length and votes below.
    const bool early = !a.reindex && b < 8 && archive::Sweep(a, b).direct;
    if (early)
        aux::source_scan::source_arrive(exchange::RunLow);
#endif
    if (!a.reindex) {
        const auto t = trace.begin();
        live::emit(a, b);
#ifdef __DAV_CUBE__
        if (!b)
            trace.end(t, kStageMlaFrontV7, layer, 0xaa);
#else
        if (get_subblockid() == 0 && b < 8)
            trace.end(t, kStageMlaFrontV7, layer, 0xad);
        if (get_subblockid() == 1 && !b)
            trace.end(t, kStageMlaFrontV7, layer, 0xab);
#endif
    }
#ifdef __DAV_CUBE__
    wait_flag_dev(PIPE_S, split::I);
    set_intra_block(PIPE_S, split::Indexed);
    set_intra_block(PIPE_S, split::Indexed + 16);
#else
    wait_intra_block(PIPE_S, split::Indexed);
    dsb(DSB_DDR);
#endif
    // Only WK retires here. The window runs alongside peer selection after scan.
    // V8-live comes after the last pack store. C2 covers Q4, score and plan.
    phase.next(aux::SourcePhase::Prepare, true);
    const auto work = trace.begin();
    const archive::Sweep sweep(a,b);
#ifdef __DAV_CUBE__
    unsigned panels;
    if (sweep.direct) {
        panels = archive::score(sweep,b);
    } else {
        auto *packet = sweep.scan;
        const scan::LongScan shape(packet, a.fine.rank, b % 8);
        const auto part = scan::wide_split_plan(shape.tiles, b / 8, a.reindex != 0);
        panels = scan::score_wide_cube<>(packet, shape, part.begin, part.mid, part.end,
                                         aux::pointer<uint8_t>(packet[20]));
    }
    phase.record_source_panels(panels);
    if (!a.reindex && b >= kStepRows) wait_flag_dev(PIPE_S, split::P);
    // The per-bank score handoffs cover both final FIX readers.
    PtoSetWaitFlag<PIPE_FIX, PIPE_S>();
#else
    if (sweep.direct) {
        if (!early)
            aux::source_scan::source_arrive(b < 8 ? exchange::RunLow : exchange::RunHigh);
        archive::weigh(sweep,a,b);
    }
    else {
        if (!a.reindex && b < kStepRows && !get_subblockid()) {
            live::flush_row(a,b);
            PtoSetWaitFlag<PIPE_MTE3, PIPE_V>();
        }
        stripes::run(a,b);
    }
#endif
    trace.end(work, kStageSourceArchive, layer, sweep.direct ? (b < 8 ? 64+sweep.live() : 1) : 0);
    exchange::select_rows(a, w, phase, sweep.direct);
    // Early voters do not serialize the immutable sweep. These grants
    // must retire before the next local use of C4 or V9 in the back.
    if (!a.reindex) {
#ifdef __DAV_CUBE__
        if (b >= 8)
            wait_flag_dev(PIPE_S, live::Projected);
#else
        if (b || get_subblockid())
            wait_flag_dev(PIPE_S, live::Latent);
#endif
    }
    trace.end(start, kStageSourceIdx, layer);
}

#include "attention_b/source/stream_tail.hpp"

template<int Role>
__aicore__ __attribute__((noinline, section(".text.hot.source_front")))
inline void front(const Input& input, const int64_t* in, int block,
                  const resident::MlaFrontOverlap<TimedSource>& overlap, __gm__ float* inverse) {
    t8::HotText::remember(overlap.probe.trace.hot.front);
    t8::fetch_text<Role == 0 ? 3 : 1>();
#ifdef __DAV_CUBE__
    split::cube(input, in, block, overlap);
#else
    split::vector<Role>(in, block, overlap, inverse);
#endif
}

template<int Role>
__aicore__ inline void run(const Input& input, Output dst, const TimedSource& bridge, int block) {
    auto& trace = bridge.trace;
    const uint16_t lid = bridge.layer_id;
    const bool indexed = lid >= 2;
    int64_t in[mk1_abi::FullDescriptorCount];
    input.bind(in);
    auto* raw = input.descriptors;
    auto* inverse = reinterpret_cast<__gm__ float*>(raw[46]);
    const auto scales = static_cast<uint64_t>(raw[45]);
    const auto begun = trace.begin();
    trace.progress.mark(EnginePhasePoint::kAttention, 1);
    const resident::MlaFrontProbe probe{trace, lid};
    // Both L0/1 (streaming window-only) and indexed Source layers load window
    // history directly inside stream::window_vector.
    const resident::MlaFrontOverlap<TimedSource> overlap{bridge, in, block, kStepRows, nullptr, probe};
    front<Role>(input, in, block, overlap, inverse);
    trace.end(begun, kStageMk1Gather, lid, input.primed ? 0x65 : 0x60);
    if (bridge.hc_overlap.producer_failed()) return;
    trace.progress.mark(EnginePhasePoint::kAttention, 2);

    const reuse::View view{reinterpret_cast<const __gm__ uint64_t *>(raw), nullptr};
    const auto hc = bridge.hc_overlap.deferred_projection();
    trace.progress.mark(EnginePhasePoint::kAttention, 3);
    if (indexed) {
        const IndexWindow w{view, block, hc, &trace, lid};
        const auto& args = *aux::pointer<const aux::SourceArgs>(bridge.layer.source);
        index(args, w, trace, lid);
        stream::finish<Role>(view, block, dst, hc, {trace, lid});
        return;
    }
    // L0/L1 Fresh MLA: use unified 32-cluster streaming window + window-only
    // head merge + TPUSH/TPOP source_back instead of legacy mk1 window/grouped back.
    stream::run_window_only<Role>(view, block, dst, hc, {trace, lid});
    return;
}
} // namespace source_mla
