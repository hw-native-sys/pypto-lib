// The indexed path shares the 32-cluster projection and attention
// layout with Reuse, but executes the window before the IDs arrive.
#pragma once
#include <dsv41_k7/mla_local_contract.hpp>
namespace stream {
using namespace ::dsv41;
namespace g = ::dsv41_k7::runtime::reuse::gather;
namespace r = ::dsv41_k7::runtime::reuse;
// The front's Packed+16 has retired on FIX before the window is
// issued. V must consume this code to calculate its window state.
// Only a later V8 head publication can hand L14 back to OA.
constexpr int WindowReceipt = r::MergeReady;
static_assert(WindowReceipt != r::PartsReady);

#ifdef __DAV_CUBE__
__aicore__ __attribute__((noinline)) inline void window_cube(r::Args args, int block) {
    const auto saved = get_ctrl();
    set_ctrl(sbitset0(sbitset0(saved, pto::MAD_MODE_BIT), 51));
    PtoSetWaitFlag<PIPE_MTE1, PIPE_MTE2>();
    g::start(args, r::token(block));
    if (r::oa_owner(block)) {
        r::oa_suffix(args, block);
        r::raw_panel<r::OutputPrefix>(r::data<r::F8>(args, r::WOA) + r::oa_tile(block) * 4096 * 64, r::WOA_BASE);
    } else {
        r::OutputTile<r::WOB_BASE_HI>::preload(args, reuse_ob_column(block));
    }
    // Nothing in the scan uses L0A after its last score FIX. The
    // window and compressed QK share this exact 16 KiB allocation.
    g::Mat<g::CUBE_HEADS, g::DIM> q;
    g::Left<g::CUBE_HEADS, g::DIM> left;
    TASSIGN(q, r::GATHER_Q_WIDE);
    TASSIGN(left, g::QueryBase);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    TEXTRACT(left, q, 0, 0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
    g::window_qk();
    set_ctrl(sbitset1(get_ctrl(), 51));
    g::window_pv(r::data<float>(args, r::PARTS) + r::token(block) * r::Splits * r::PART_STRIDE, block);
    set_ctrl(saved);
}

__aicore__ __attribute__((noinline)) inline void compressed_cube(r::Args args, int block) {
    wait_intra_block(PIPE_MTE1, r::QueryReady);
    wait_intra_block(PIPE_MTE1, r::QueryReady + 16);
    g::compute_qk<true>();
    set_ctrl(sbitset1(get_ctrl(), 51));
    auto *dst = r::data<float>(args, r::PARTS) + r::split_base(block) * r::PART_STRIDE;
    g::pv_half<0>(dst);
    g::pv_half<1>(dst);
    set_intra_block(PIPE_FIX, r::PartsReady + 16);
    // V1 owns the upper half. V0 also owns the earlier
    // window and tail, whose stores precede this L11 on FIX.
    set_intra_block(PIPE_FIX, r::PartsReady);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
}
#else
__aicore__ __attribute__((noinline)) inline void window_vector(r::Args args, int block) {
    const auto saved = get_ctrl();
    set_ctrl(sbitset1(saved, 60));
    const bool contiguous = g::window_history(args, block);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
    // All eight window writes and the last QB extract preceded scan.
    g::decode_window<true>(args, block, contiguous);
    set_intra_block(PIPE_MTE3, g::WindowInserted);
    g::retire_nz();
    const int row = r::token(block);
    auto *out = r::data<float>(args, r::STATS) + (row * r::Splits + reuse_window_slice(block)) * r::Record;
    g::GatherIds ids;
    TASSIGN(ids, g::GATHER_ID_UB + 2 * g::GATHER_ID_STRIDE);
    if (r::window_tail(block))
        g::publish<true, true>(0, row, out, ids);
    else
        g::publish<true>(0, row, out, ids);
    set_intra_block(PIPE_MTE3, g::WINDOW_P_READY);
    PtoSetWaitFlag<PIPE_MTE3, PIPE_V>();
    set_ctrl(saved);
}

// A single observer acquired each peer. The resident IDs are the two
// consecutive K32 groups used by this lane, including invalid positions.
using Segment = r::Vec<int32_t, 1, 64>;
template <int Side> __aicore__ inline void fill_half(__gm__ uint8_t *cache, Segment &ids) {
    constexpr int Width = 32;
    constexpr auto hint = static_cast<uint8_t>(TLoadL2Hint::NormalFirstVictim);
    auto *raw = reinterpret_cast<__ubuf__ uint8_t *>(g::RAW_UB + Side * g::RAW_STRIDE);
    for (int i = 0; i < Width; i += 2) {
        const int a = ids.GetValue(Side * Width + i);
        const int b = ids.GetValue(Side * Width + i + 1);
        if (a >= 0 && b > a) {
            pto_copy_gm_to_ubuf_align_v2(raw + i * 544, cache + int64_t(a) * 320, 0, 2, 320, 0, 0, false, hint,
                                         (b - a) * 320, 544);
        } else {
            pto_copy_gm_to_ubuf_align_v2(raw + i * 544, cache + int64_t(a >= 0 ? a : 0) * 320, 0, 1, 320, 0, 0, false,
                                         hint, 0, 0);
            pto_copy_gm_to_ubuf_align_v2(raw + (i + 1) * 544, cache + int64_t(b >= 0 ? b : 0) * 320, 0, 1, 320, 0, 0,
                                         false, hint, 0, 0);
        }
    }
    set_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(2 + Side));
}

// This state is in a retired score-sort arena. It survives both
// the compressed K64 inserts and their paired probability code.
constexpr int WinState = 16384, WinSum = 20480;
constexpr int SelectedStats = r::MAX_BASE + 5 * r::Record * 4;
constexpr int SelectedValues = r::NUM_BASE + 5 * 512 * 4;
static_assert(WinSum + 512 * 4 <= r::NUM_BASE);
static_assert(SelectedValues + 16 * 512 * 4 == r::MAX_BASE);
static_assert(SelectedStats + 16 * r::Record * 4 <= g::SCORE_UB);
__aicore__ inline void early_window(int b, int lane);

template <int Lane> __aicore__ inline void compressed_vector(r::Args args, int block) {
    Segment ids;
    TASSIGN(ids, g::GATHER_ID_UB);
    auto *cache = r::data<uint8_t>(args, r::COMPRESSED);
    fill_half<0>(cache, ids);
    fill_half<1>(cache, ids);
    const int row = r::token(block);
    const int h = (block & 6) + Lane;
    r::Vec<float, 5, r::Record> summary;
    r::Vec<float, 5, 512> parts;
    wait_intra_block(PIPE_MTE2, WindowReceipt);
    r::load_vec<float, 5, r::Record>(summary, r::MAX_BASE,
                                     r::data<float>(args, r::STATS) + row * r::Splits * r::Record);
    r::load_vec<float, 5, 512, r::PART_STRIDE>(
        parts, r::NUM_BASE, r::data<float>(args, r::PARTS) + row * r::Splits * r::PART_STRIDE + h * 512);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    g::Mat<64, 512> dest;
    TASSIGN(dest, Lane ? r::GATHER_KV_HI : r::GATHER_KV_LO);
    // Recycle 16-row NZ banks by their actual MTE3 readers. The first
    // 32 rows can decode as soon as that DMA series has landed.
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const auto bank = static_cast<event_t>(5 + (j & 1));
        if (!(j & 1))
            wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(2 + (j >> 1)));
        if (j >= 2)
            wait_flag(PIPE_MTE3, PIPE_V, bank);
        r::Vec<uint8_t, 16, 544> raw;
        g::ChunkIds index;
        g::NzChunk nz;
        TASSIGN(raw, g::RAW_UB + j * 16 * 544);
        TASSIGN(index, g::GATHER_ID_UB + j * 64);
        TASSIGN(nz, g::NZ_UB + (j & 1) * g::NZ_STRIDE);
        sparse_dequant::decode_nz<true, g::NzChunk, decltype(raw), g::ChunkIds>(nz.data(), raw.data(), index.data());
        set_flag(PIPE_V, PIPE_MTE3, bank);
        wait_flag(PIPE_V, PIPE_MTE3, bank);
        TINSERT(dest, nz, j * 16, 0);
        if (j < 2)
            set_flag(PIPE_MTE3, PIPE_V, bank);
    }
    set_intra_block(PIPE_MTE3, r::QueryReady);
    // This MTE3 follows both raw fills and all NZ banks. The store
    // overlaps QK, and precedes the P vote that protects re-use of UB.
    const int segment = row * 8 + (block & 6) + Lane;
    auto *ordered = reinterpret_cast<__gm__ uint8_t *>(r::data<float>(args, r::PARTS)) + reuse_v2::Ordered::base;
    reuse_v2::save_segment(ordered, segment, g::RAW_UB);
    g::send_prob<false, false, Lane>(row, r::data<float>(args, r::STATS) + r::split_base(block) * r::Record, ids);
    early_window(block, Lane);
    wait_intra_block(PIPE_MTE3, r::PartsReady);
    ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0, r::JointStats));
}
#endif
} // namespace stream
