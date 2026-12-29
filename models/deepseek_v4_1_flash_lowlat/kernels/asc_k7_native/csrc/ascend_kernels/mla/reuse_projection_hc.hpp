#pragma once

// HC projection and shared vector helpers. Included inside reuse namespace.
template <class T, int C, int Pitch, class TileT>
__aicore__ inline void load_rows(TileT &tile, __gm__ T *ptr, int rows) {
    using Dims = Shape<1, 1, 1, -1, C>;
    using Steps = pto::Stride<16 * Pitch, 16 * Pitch, 16 * Pitch, Pitch, 1>;
    GlobalTensor<T, Dims, Steps> gm(ptr, Dims(1, 1, 1, rows, C), Steps());
    TLOAD(tile, gm);
}

// Four jobs remain on the HC owner. Four peers use the gap between
// local QA retirement and the common QNorm release. No H1/H0 changes.
__aicore__ inline bool hc_helper(int block) {
    const int local = block & 7;
    return local >= 2 && local < 6;
}
#if defined(__DAV_CUBE__)
template <class T, int Rows, int K>
using NZMat = Tile<TileType::Mat, T, Rows, K, BLayout::ColMajor, -1, K, SLayout::RowMajor, 512>;
template <class T, int K, int N>
using Transposed = Tile<TileType::Mat, T, K, N, BLayout::RowMajor, K, -1, SLayout::ColMajor, 512>;
using HcAcc = Tile<TileType::Acc, float, 16, 32, BLayout::ColMajor, -1, 24, SLayout::RowMajor, 1024, PadValue::Null,
                   CompactMode::Normal>;

template <class T, int FullK, int K, int N, class Result>
__aicore__ inline void dot_step(NZMat<T, 16, FullK> &x, Transposed<T, FullK, N> &w, Result &acc, int active, int k,
                                bool first, int bank) {
    constexpr int ValidN = sizeof(T) == 4 ? 24 : N;
    Tile<TileType::Left, T, 16, K, BLayout::ColMajor, -1, K, SLayout::RowMajor, 512, PadValue::Null,
         CompactMode::Normal>
        left(active);
    Tile<TileType::Right, T, K, N, BLayout::RowMajor, K, ValidN, SLayout::ColMajor, 512, PadValue::Null,
         sizeof(T) == 4 ? CompactMode::Normal : CompactMode::Null>
        right;
    TASSIGN(left, bank * ReuseMlaContract::l0_left_bank_bytes);
    TASSIGN(right, bank * ReuseMlaContract::l0_bank_bytes);
    auto event = static_cast<event_t>(bank);
    wait_flag(PIPE_M, PIPE_MTE1, event);
    TEXTRACT(left, x, 0, k);
    TEXTRACT(right, w, k, 0);
    set_flag(PIPE_MTE1, PIPE_M, event);
    wait_flag(PIPE_MTE1, PIPE_M, event);
    if (first)
        TMATMUL(acc, left, right);
    else
        TMATMUL_ACC(acc, acc, left, right);
    set_flag(PIPE_M, PIPE_MTE1, event);
}

// The 32 independent K640 sums retain their original destinations.
constexpr int HC_K = ReuseMlaContract::Geometry::hc_k;
constexpr int HC_INPUT_BYTES = 16 * HC_K * sizeof(float);
constexpr int HC_WEIGHT_BYTES = 32 * HC_K * sizeof(float);
constexpr int QbBody = ReuseMlaContract::Geometry::query_width * 128;
constexpr int QbScale = MlaContract::L1::qb_scale_base;
constexpr int HelperWeight = QbScale + 40 * 128;
constexpr int HelperInput = QbBody;
constexpr int OwnerInput = 4 * HC_WEIGHT_BYTES;
static_assert(OwnerInput + 2 * HC_INPUT_BYTES <= QbScale);
static_assert(HelperWeight + HC_WEIGHT_BYTES <= 512 * 1024);
static_assert(QbScale + 40 * 128 <= gather::WINDOW_P_L1);
static_assert(HelperInput + HC_INPUT_BYTES <= 7 * 512 * 64);
static_assert(QbBody == 2 * HC_WEIGHT_BYTES && QbBody == 5 * 512 * 64);

__aicore__ inline int helper_part(int block) { return block + 2; }

__aicore__ inline void load_hc_weight(__gm__ float *weights, int part, int base) {
    NZMat<float, 32, HC_K> b(24);
    TASSIGN(b, base);
    ND<float, 24, HC_K, 20480> gb(weights + part * HC_K);
    TLOAD<pto::TLoadL2Hint::NotAllocKeep>(b, gb);
}

__aicore__ inline void preload_hc(Args args, int block) {
    auto *weights = data<float>(args, FUNCTION);
    for (int i = 0; i < 4; ++i)
        load_hc_weight(weights, (block & ~7) + i, i * HC_WEIGHT_BYTES);
}

__aicore__ inline void load_hc_input(__gm__ float *residual, int part, int base, event_t event) {
    NZMat<float, 16, HC_K> a(8);
    TASSIGN(a, base);
    load_rows<float, HC_K, 20480>(a, residual + part * HC_K, 8);
    set_flag(PIPE_MTE2, PIPE_MTE1, event);
}

// The three products of each slot use distinct L0C storage above QA/QB.
// Only the first two owner weights alias the next QB body.
template<bool Helper>
__aicore__ inline void hc_part(__gm__ float *dst, int part, int i) {
    const int bank = i & 1;
    const auto event = static_cast<event_t>(bank);
    NZMat<float, 16, HC_K> a(8);
    Transposed<float, HC_K, 32> bt(24);
    HcAcc acc(8);
    TASSIGN(a, Helper ? HelperInput : OwnerInput + bank * HC_INPUT_BYTES);
    TASSIGN(bt, Helper ? HelperWeight : i * HC_WEIGHT_BYTES);
    TASSIGN(acc, 8192 + i * 16 * 32 * sizeof(float));
    wait_flag(PIPE_MTE2, PIPE_MTE1, event);
    dot_step<float, HC_K, 256>(a, bt, acc, 8, 0, true, bank);
    dot_step<float, HC_K, 256>(a, bt, acc, 8, 256, false, bank ^ 1);
    dot_step<float, HC_K, 128>(a, bt, acc, 8, 512, false, bank);
    if constexpr (Helper) {
        // V0 may now reuse the upper end of this weight for the window.
        set_intra_block(PIPE_MTE1, gather::HcReleased);
        // The input occupies [163840,204800), shared with QB X and the
        // first bytes of the OA suffix. Order those MTE2 writes locally.
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
    } else {
        if (i < 2) set_flag(PIPE_MTE1, PIPE_MTE2, event);
    }
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    ND<float, 16, 24, 32> gm(dst + part * 512);
    TSTORE(gm, acc);
}

template<bool Helper>
__aicore__ inline void project_hc(Args args, int block) {
    const auto saved = get_ctrl();
    set_ctrl(sbitset1(sbitset1(saved, 46), 47));
    auto *dst = data<float>(args, MIXES);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    if constexpr (Helper) {
        hc_part<true>(dst, helper_part(block), 0);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
    } else {
        auto *residual = data<float>(args, RESIDUAL);
        const int first = block & ~7;
        load_hc_input(residual, first, OwnerInput, EVENT_ID0);
        load_hc_input(residual, first + 1, OwnerInput + HC_INPUT_BYTES, EVENT_ID1);
        for (int i = 0; i < 4; ++i) {
            hc_part<false>(dst, first + i, i);
            if (i < 2) {
                const auto event = static_cast<event_t>(i);
                wait_flag(PIPE_MTE1, PIPE_MTE2, event);
                load_hc_input(residual, first + i + 2, OwnerInput + i * HC_INPUT_BYTES, event);
            }
        }
    }
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    set_ctrl(saved);
}

#elif defined(__DAV_VEC__)
template <class T, int R, int C, int Pitch = C, class TileT>
__aicore__ inline void load_vec(TileT &tile, int address, __gm__ T *ptr) {
    TASSIGN(tile, address);
    ND<T, R, C, Pitch> gm(ptr);
    TLOAD(tile, gm);
}

template <class T, int R, int C, int Pitch = C, class TileT>
__aicore__ inline void store_vec(__gm__ T *ptr, TileT &tile) {
    ND<T, R, C, Pitch> gm(ptr);
    TSTORE(gm, tile);
}

__aicore__ inline void loaded() {
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
}

__aicore__ inline void computed() {
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
}
#endif
