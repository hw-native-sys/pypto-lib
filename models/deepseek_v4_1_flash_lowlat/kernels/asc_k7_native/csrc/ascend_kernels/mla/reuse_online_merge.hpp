#pragma once

// Window history and online merge handoff. Included inside reuse::gather.
// decode_metadata builds a contiguous logical window on 128-row pages.
// A 32-row slice touches at most two pages, even across a circular wrap.
__aicore__ inline void window_run(__gm__ uint8_t *cache, int slot, int base, int rows) {
    Tile<TileType::Vec, uint8_t, VEC_KEYS, 544, BLayout::RowMajor, -1, 544> raw(rows);
    TASSIGN(raw, base);
    using ShapeT = Shape<1, 1, 1, -1, 544>;
    using Pitch = pto::Stride<17408, 17408, 17408, 544, 1>;
    GlobalTensor<uint8_t, ShapeT, Pitch> src(cache + (int64_t)slot * 544, ShapeT(1, 1, 1, rows, 544), Pitch());
    TLOAD(raw, src);
}

// Start committed history independently of QA. Patches at 128..135
// follow the window-writer quorum. All addresses retain the ring's wrap.
__aicore__ inline bool window_history(Args args, int block) {
    const int slice = reuse_window_slice(block);
    const int row = token(block);
    auto *ids = data<int32_t>(args, WINDOW_INDICES) + slice * VEC_KEYS;
    auto *cache = data<uint8_t>(args, WINDOW);
    GatherIds keys;
    TASSIGN(keys, GATHER_ID_UB + 2 * GATHER_ID_STRIDE);
    GM<int32_t, 1, VEC_KEYS> gm(ids);
    TLOAD(keys, gm);
    dcci(ids, SINGLE_CACHE_LINE);
    dsb(DSB_DDR);
    const int start = ids[0];
    if (start < 0) return false;
    const int skip = slice == 0 ? row : 0;
    const int count = (slice == 3 ? 31 : 32) - skip;
    const int first = (start + skip) & 127;
    const int base = RAW_UB + 2 * RAW_STRIDE + skip * 544;
    const int left = 128 - first;
    window_run(cache, first, base, left < count ? left : count);
    if (left < count) window_run(cache, 0, base + left * 544, count - left);
    return true;
}

__aicore__ inline void decode_compressed(int lane, bool hc) {
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    dequant_half<false>(lane, 0, hc);
    dequant_half<false>(lane, 1, hc);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
}

__aicore__ inline void retire_nz() {
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
}

template <bool AfterScan = false>
__aicore__ inline void decode_window(Args args, int block, bool contiguous) {
    auto *cache = data<uint8_t>(args, WINDOW);
    const int slice = reuse_window_slice(block);
    const int base = RAW_UB + 2 * RAW_STRIDE;
    if (!contiguous)
        gather_rows<false>(cache, data<int32_t>(args, WINDOW_INDICES) + slice * VEC_KEYS, base);
    else if (slice == 0 && token(block))
        window_run(cache, 129, base, token(block));
    else if (slice == 3)
        window_run(cache, 128, base + 31 * 544, 1);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    dequant_half<true>(0, 2, false);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
}

template <int Lane, int StatsReady, bool HaveWindow = false>
__aicore__ __attribute__((noinline, section(".text.hot.reuse_softmax"))) void attend_vector(Args args, int block) {
    const int row = token(block);
    auto *base = data<float>(args, STATS);
    auto *selected = data<int32_t>(args, COMPRESSED_INDICES) + row * 512 + (block & 6) * 64;
    SoftmaxIds keys;
    TASSIGN(keys, SOFTMAX_ID_UB);
    GM<int32_t, 1, TILE_KEYS> ids(selected);
    TLOAD(keys, ids);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    publish<false>(Lane, row, base + split_base(block) * Record, keys);
    set_intra_block(PIPE_MTE3, FLAG_P_READY);
    if constexpr (Lane == 0 && !HaveWindow) {
        auto *dst = base + (row * Splits + reuse_window_slice(block)) * Record;
        GatherIds window;
        TASSIGN(window, GATHER_ID_UB + 2 * GATHER_ID_STRIDE);
        if (window_tail(block)) publish<true, true>(0, row, dst, window);
        else publish<true>(0, row, dst, window);
        set_intra_block(PIPE_MTE3, WINDOW_P_READY);
    }
    // Only indexed Source joins a local PV release here. Reuse keeps C7.
    if constexpr (HaveWindow) wait_intra_block(PIPE_MTE3, 11);
    ffts_cross_core_sync(PIPE_MTE3, getFFTSMsg(0, StatsReady));
}
