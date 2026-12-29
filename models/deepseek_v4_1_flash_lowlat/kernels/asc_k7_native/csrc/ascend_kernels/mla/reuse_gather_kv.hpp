#pragma once

// Vector gather, dequant, and KV staging. Included inside reuse::gather.
template <typename T, int R, int C> using GM = GlobalTensor<T, TileShape2D<T, R, C>, BaseShape2D<T, R, C>>;

// Gather reserves the original 240 KiB UB layout through sync 0.
constexpr int RAW_SLOTS = MlaContract::UB::raw_slots;
constexpr int NZ_SLOTS = MlaContract::UB::nz_slots;
constexpr int SCORE_BYTES = VEC_HEADS * KEY_HALF * sizeof(float);
constexpr int P_STAGING_UB = MlaContract::UB::p_staging_base;
constexpr int P_STAGING_BYTES = (VEC_HEADS + 1) * KEY_HALF * sizeof(bfloat16_t);
constexpr int MAX_STATE_UB = MlaContract::UB::max_state_base;
// Raw slots use 32 packed rows with a 544-byte UB row stride.
constexpr int RAW_UB = MlaContract::UB::raw_base;
constexpr int RAW_STRIDE = MlaContract::UB::raw_stride;
constexpr int NZ_UB = MlaContract::UB::nz_base;
constexpr int NZ_STRIDE = MlaContract::UB::nz_stride;
constexpr int GATHER_ID_UB = MlaContract::UB::gather_id_base;
constexpr int GATHER_ID_STRIDE = VEC_KEYS * sizeof(int32_t);
constexpr int SOFTMAX_ID_UB = MlaContract::UB::softmax_id_base;
constexpr int UB_USED = MlaContract::UB::used;
static_assert(SCORE_UB + SCORE_BYTES <= P_STAGING_UB);
static_assert(P_STAGING_UB + P_STAGING_BYTES <= MAX_STATE_UB);
static_assert(MAX_STATE_UB + 2 * Record * sizeof(float) <= RAW_UB);
static_assert(RAW_UB + RAW_SLOTS * RAW_STRIDE <= NZ_UB);
static_assert(NZ_UB + NZ_SLOTS * NZ_STRIDE == GATHER_ID_UB);
static_assert(GATHER_ID_UB + RAW_SLOTS * GATHER_ID_STRIDE <= SOFTMAX_ID_UB);
static_assert(SOFTMAX_ID_UB + TILE_KEYS * sizeof(int32_t) <= UB_USED && UB_USED == 245760);

// AIV in-pipe events.
constexpr int EV_RAW0 = MlaContract::LocalEvent::ev_raw0;
constexpr int EV_NZ0 = MlaContract::LocalEvent::ev_nz0;
constexpr int EV_NZ1 = MlaContract::LocalEvent::ev_nz1;

using SoftmaxIds = Vec<int32_t, 1, TILE_KEYS>;
using GatherIds = Vec<int32_t, 1, VEC_KEYS>;
using NzChunk = Tile<TileType::Vec, bfloat16_t, 16, DIM, BLayout::ColMajor, 16, DIM, SLayout::RowMajor, 512,
                     PadValue::Null, CompactMode::RowPlusOne>;
using ChunkIds = Vec<int32_t, 1, 16>;

template <bool FP4>
__aicore__ inline void gather_rows(__gm__ uint8_t *cache, __gm__ const int32_t *indices, int raw_base) {
    constexpr int row_bytes = FP4 ? 320 : 544;
    constexpr uint64_t cache_line_bytes = 64;
    const uint64_t first_line = reinterpret_cast<uint64_t>(indices) & ~(cache_line_bytes - 1);
    const uint64_t last_line = reinterpret_cast<uint64_t>(indices + VEC_KEYS - 1) & ~(cache_line_bytes - 1);
    // Refresh every scalar index cache line, including unaligned tensor views.
    for (uint64_t line = first_line; line <= last_line; line += cache_line_bytes) {
        dcci(reinterpret_cast<__gm__ void *>(line), cache_line_t::SINGLE_CACHE_LINE);
    }
    dsb(DSB_DDR);
    const int first_index = indices[0];
    const int64_t index_step = static_cast<int64_t>(indices[1]) - first_index;
    bool strided = first_index >= 0 && index_step > 0;
    // Coalesce only in selection order, including the live/invalid mask.
    for (int row = 2; row < VEC_KEYS && strided; ++row) {
        strided = indices[row] == (int64_t)first_index + (int64_t)row * index_step;
    }
    if (strided) {
        Tile<TileType::Vec, uint8_t, VEC_KEYS, 544, BLayout::RowMajor, VEC_KEYS, row_bytes> rows;
        TASSIGN(rows, raw_base);
        using RowsStride = pto::Stride<1, 1, 1, DYNAMIC, 1>;
        using RowsShape = Shape<1, 1, 1, VEC_KEYS, row_bytes>;
        GlobalTensor<uint8_t, RowsShape, RowsStride> input(cache + (int64_t)first_index * row_bytes, RowsShape(),
                                                           RowsStride(1, 1, 1, (int64_t)index_step * row_bytes, 1));
        TLOAD(rows, input);
        return;
    }
    for (int row = 0; row < VEC_KEYS; row += 2) {
        const int a = indices[row];
        const int b = indices[row + 1];
        const int first = a;
        const int second = b;
        if (first >= 0 && second > first) {
            Tile<TileType::Vec, uint8_t, 2, 544, BLayout::RowMajor, 2, row_bytes> pair;
            TASSIGN(pair, raw_base + row * 544);
            using PairStride = pto::Stride<1, 1, 1, DYNAMIC, 1>;
            using PairShape = Shape<1, 1, 1, 2, row_bytes>;
            GlobalTensor<uint8_t, PairShape, PairStride> input(
                cache + (int64_t)first * row_bytes, PairShape(),
                PairStride(1, 1, 1, (int64_t)(second - first) * row_bytes, 1));
            TLOAD(pair, input);
        } else {
            for (int index = 0; index < 2; ++index) {
                const int physical = index == 0 ? a : b;
                if (physical < 0)
                    continue;
                Vec<uint8_t, 1, row_bytes> value;
                TASSIGN(value, raw_base + (row + index) * 544);
                GM<uint8_t, 1, row_bytes> input(cache + (int64_t)physical * row_bytes);
                TLOAD(value, input);
            }
        }
    }
}

__aicore__ inline void gather_half(__gm__ uint8_t *cache, __gm__ int32_t *indices, int half) {
    GatherIds ids;
    TASSIGN(ids, GATHER_ID_UB + half * GATHER_ID_STRIDE);
    GM<int32_t, 1, VEC_KEYS> ids_gm(indices);
    TLOAD(ids, ids_gm);
    gather_rows<true>(cache, indices, RAW_UB + half * RAW_STRIDE);
}

__aicore__ inline void gather_compressed(Args args, int worker, int lane) {
    int token = worker / PART_COUNT;
    int part = worker % PART_COUNT;
    auto indices = data<int32_t>(args, COMPRESSED_INDICES) + token * row_stride(args, COMPRESSED_INDICES) +
                   (part - 1) * TILE_KEYS + lane * VEC_KEYS;
    auto cache = data<uint8_t>(args, COMPRESSED);
    gather_half(cache, indices, 0);
    gather_half(cache, indices + KEY_HALF, 1);
}

// The third 17 KiB raw slot and third 128 B ID slot are private
// to the window. Only the two NZ staging buffers rotate across all three.
template <bool Window>
__aicore__ inline void dequant_half(int lane, int half, bool hc) {
    const int raw_base = RAW_UB + half * RAW_STRIDE;
    const int id_base = GATHER_ID_UB + half * GATHER_ID_STRIDE;
    const int kv_base = Window ? WINDOW_KV : (half ? GATHER_KV_HI : GATHER_KV_LO);
    NzChunk nz[2];
    TASSIGN(nz[0], NZ_UB);
    TASSIGN(nz[1], NZ_UB + NZ_STRIDE);
    wait_flag(PIPE_MTE2, PIPE_V, static_cast<event_t>(EV_RAW0 + half));
    for (int chunk = 0; chunk < 2; ++chunk) {
        ChunkIds ids;
        Vec<uint8_t, 16, 544> packed_rows;
        TASSIGN(ids, id_base + chunk * 16 * (int)sizeof(int32_t));
        TASSIGN(packed_rows, raw_base + chunk * 16 * 544);
        wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(EV_NZ0 + chunk));
        if constexpr (!Window) {
            sparse_dequant::decode_nz<true, NzChunk, decltype(packed_rows), ChunkIds>(nz[chunk].data(),
                                                                                      packed_rows.data(), ids.data());
        } else {
            sparse_dequant::decode_nz<false, NzChunk, decltype(packed_rows), ChunkIds>(nz[chunk].data(),
                                                                                       packed_rows.data(), ids.data());
        }
        set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(EV_NZ0 + chunk));
    }
    set_flag(PIPE_V, PIPE_MTE2, static_cast<event_t>(EV_RAW0 + half));
    // Dequantization only touches high UB. Start both NZ banks before
    // acquiring the former HC weight space on the first L1 insertion.
    if (hc && half == 0) wait_intra_block(PIPE_MTE3, HcReleased);
    Mat<Window ? WINDOW_KEYS : KEY_HALF, DIM> kv;
    TASSIGN(kv, kv_base);
    for (int chunk = 0; chunk < 2; ++chunk) {
        wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(EV_NZ0 + chunk));
        TINSERT(kv, nz[chunk], lane * VEC_KEYS + chunk * 16, 0);
        set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(EV_NZ0 + chunk));
    }
}
