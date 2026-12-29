// Copyright (c) PyPTO Contributors.
#pragma once

#include <pto/pto-inst.hpp>
#include <dsv41_k7/draft_if.hpp>
#include <dsv41_k7/moe_draft_local_contract.hpp>
#include <dsv41_k7/prof_trace.hpp>

namespace dsv41_k7::draft {

using LocalContract = dsv41_k7::DraftTailContract;
using namespace pto;

namespace head {
inline constexpr int N = LocalContract::kHeadTileN;
inline constexpr int K = LocalContract::kHeadInputPanelK;
inline constexpr int M = kPaddedRows;
inline constexpr int D = kHiddenSize;

enum class Schedule : int {
    // Draft LM Head & standalone StoreLogits:
    //   c0..21: 4xN128 (512 cols, 4 tiles!)
    //   c22..24: 3xN128 + 1xN64 + 2xN32 (512 cols, 6 tiles)
    //   c25..31: 3xN128 + 1xN64 + 1xN32 (480 cols, 5 tiles)
    Balanced = 0,
    // C0..9 take five full tiles. C10..21 take four and a narrow
    // tail (two N32 for C21). Each Tap owner takes two N128 and
    // one N64 so it can reach the context projection on time.
    TargetWithTap = 1,
};

// Wave 9C K=256 (2x K=128) N=128/64/32 packed layout constants (matches draft_head_weights.hpp).
inline constexpr int N128Tiles = LocalContract::kHeadN128Tiles;
inline constexpr int N64Tiles = LocalContract::kHeadN64Tiles;
inline constexpr int N32Tiles = LocalContract::kHeadN32Tiles;
inline constexpr int N128Cols = N128Tiles * 128;           // 15104
inline constexpr int N64Cols = N128Cols + N64Tiles * 64;   // 15744
inline constexpr int PanelK = LocalContract::kHeadPanelK;
inline constexpr int SubK = LocalContract::kHeadSubK;
inline constexpr int StepsK256 = D / PanelK;               // 20
inline constexpr int RingSlots = LocalContract::kHeadRingSlots;
static_assert(N64Cols + N32Tiles * 32 == kVocabPerRank);

__aicore__ inline int schedule_tile_count(Schedule sched, int cluster)
{
    if (sched == Schedule::TargetWithTap) {
        return cluster >= 22 ? 3 : cluster == 21 ? 6 : 5;
    }
    return cluster < 22 ? 4 : (cluster < 25 ? 6 : 5);
}

// Exact bijection (sched, cluster, tile_idx) -> (col, width in {128, 64, 32}).
// Covers all 118 N=128 tiles (0..15103), 10 N=64 tiles (15104..15743), and
// 13 N=32 tiles (15744..16159) exactly once.
__aicore__ inline void schedule_tile_at(Schedule sched, int cluster, int tile_idx, int& col, int& width)
{
    if (sched == Schedule::TargetWithTap) {
        if (tile_idx < 2) {
            col = (tile_idx * kNumClusters + cluster) * 128;
            width = 128;
        } else if (cluster >= 22) {
            col = N128Cols + (cluster - 22) * 64;
            width = 64;
        } else if (tile_idx < 4 || cluster < 10) {
            col = (64 + (tile_idx - 2) * 22 + cluster) * 128;
            width = 128;
        } else {
            col = N64Cols + (tile_idx == 5 ? 12 : cluster - 10) * 32;
            width = 32;
        }
        return;
    }
    if (tile_idx < 3) {
        col = (tile_idx * kNumClusters + cluster) * 128;
        width = 128;
        return;
    }
    if (tile_idx == 3) {
        if (cluster < 22) {
            col = (96 + cluster) * 128;
            width = 128;
        } else {
            col = N128Cols + (cluster - 22) * 64;
            width = 64;
        }
        return;
    }
    if (tile_idx == 4) {
        col = N64Cols + (cluster - 22) * 32;          // Balanced c22..31 -> tiles 0..9
        width = 32;
        return;
    }
    // tile_idx == 5 (Balanced c22..24 -> tiles 10..12)
    col = N64Cols + (10 + (cluster - 22)) * 32;
    width = 32;
}

struct StoreLogits {
    static constexpr bool inline_select = false;
    static constexpr bool stage_bias = false;
    static constexpr bool store_gm = true;
    static constexpr Schedule schedule = Schedule::Balanced;
};

#ifdef __DAV_CUBE__
inline constexpr int Steps = D / K;
inline constexpr int ActPanelBytes = M * K * sizeof(bfloat16_t);
inline constexpr int ActBytes = Steps * ActPanelBytes;
inline constexpr int L0BankBytes = 32768;
inline constexpr int ActSubBytes = M * SubK * sizeof(bfloat16_t);        // 4 KiB
inline constexpr int ActFullBytes = (D / SubK) * ActSubBytes;            // 160 KiB
inline constexpr int WeightSlotBytes = PanelK * 128 * sizeof(bfloat16_t); // 64 KiB
inline constexpr int AccBankBytes = M * 128 * sizeof(float);              // 8 KiB
static_assert(ActBytes + kL1HeadSlots * K * N * sizeof(bfloat16_t) <= kAicL1Bytes);
static_assert(ActFullBytes + RingSlots * WeightSlotBytes <= kAicL1Bytes);
static_assert(SubK * 128 * sizeof(bfloat16_t) == L0BankBytes);

template <int Rows, int Cols>
using Mat = Tile<TileType::Mat, bfloat16_t, Rows, Cols, BLayout::ColMajor, Rows, Cols, SLayout::RowMajor, 512>;

// The previous layout concatenated 40 NZ matrices of 16x128.
// Each has exactly one M fractal, so two aligned K ranges generate
// the identical L1 offsets for all subpanels, including the K1024 cut.
template<int Width, int Offset>
__aicore__ inline void load_head_rows(__gm__ bfloat16_t* x, uint16_t rows)
{
    static_assert(Offset % SubK == 0 && Width % SubK == 0 && Offset + Width <= D);
    using TileX = Tile<TileType::Mat, bfloat16_t, M, Width, BLayout::ColMajor, DYNAMIC,
                       Width, SLayout::RowMajor, 512, PadValue::Zero>;
    using Extent = Shape<1, 1, 1, DYNAMIC, Width>;
    using Pitch = pto::Stride<M*D,M*D,M*D,D,1>;
    GlobalTensor<bfloat16_t, Extent, Pitch> src(x+Offset, Extent(1,1,1,rows,Width));
    TileX a(rows);
    TASSIGN(a, Offset * M * sizeof(bfloat16_t));
    TLOAD(a,src);
}

template <bool LoadWeights = true>
__aicore__ inline void issue_k256(__gm__ bfloat16_t* weight, int col, int width, int step, int slot)
{
    if constexpr (LoadWeights) {
        // Packed layout: [20 steps][2 sub-panels of K=128][width/16 slabs][8][16][16].
        // Two back-to-back Mat<128, width> panels form one contiguous Mat<128, 2*width> NZ burst!
        const int base_off = ActFullBytes + slot * WeightSlotBytes;
        const int64_t panel_elems = int64_t{col} * D + int64_t{step} * PanelK * width;
        if (width == 128) {
            Mat<SubK, 256> raw;
            TASSIGN(raw, base_off);
            using WShape = Shape<1, 256 / kHeadFractal, SubK / kHeadFractal, kHeadFractal, kHeadFractal>;
            using WStride = pto::Stride<256 * SubK, SubK * kHeadFractal, 256, 16, 1>;
            GlobalTensor<bfloat16_t, WShape, WStride, Layout::NZ> src(weight + panel_elems);
            TLOAD<TLoadL2Hint::NotAllocKeep>(raw, src);
        } else if (width == 64) {
            Mat<SubK, 128> raw;
            TASSIGN(raw, base_off);
            using WShape = Shape<1, 128 / kHeadFractal, SubK / kHeadFractal, kHeadFractal, kHeadFractal>;
            using WStride = pto::Stride<128 * SubK, SubK * kHeadFractal, 256, 16, 1>;
            GlobalTensor<bfloat16_t, WShape, WStride, Layout::NZ> src(weight + panel_elems);
            TLOAD<TLoadL2Hint::NotAllocKeep>(raw, src);
        } else {
            Mat<SubK, 64> raw;
            TASSIGN(raw, base_off);
            using WShape = Shape<1, 64 / kHeadFractal, SubK / kHeadFractal, kHeadFractal, kHeadFractal>;
            using WStride = pto::Stride<64 * SubK, SubK * kHeadFractal, 256, 16, 1>;
            GlobalTensor<bfloat16_t, WShape, WStride, Layout::NZ> src(weight + panel_elems);
            TLOAD<TLoadL2Hint::NotAllocKeep>(raw, src);
        }
    }
    set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
}

// Preload the first RingSlots (4) K=256 weight slabs into L1 during L2 H1 while
// AICs wait for draft_head.normalized (~8.2 MB hidden inside L2 H1!).
template <Schedule Sched>
__aicore__ inline void preload_head_k256(const __gm__ HeadPacket& packet, int cluster)
{
    if (packet.weight_layout != kHeadKPanels || !packet.weights) return;
    auto* weight = reinterpret_cast<__gm__ bfloat16_t*>(packet.weights);
    int col0 = 0, width0 = 128;
    schedule_tile_at(Sched, cluster, 0, col0, width0);
    for (int idx = 0; idx < RingSlots; ++idx) {
        const int base_off = ActFullBytes + idx * WeightSlotBytes;
        const int64_t panel_elems = int64_t{col0} * D + int64_t{idx} * PanelK * width0;
        if (width0 == 128) {
            Mat<SubK, 256> raw;
            TASSIGN(raw, base_off);
            using WShape = Shape<1, 256 / kHeadFractal, SubK / kHeadFractal, kHeadFractal, kHeadFractal>;
            using WStride = pto::Stride<256 * SubK, SubK * kHeadFractal, 256, 16, 1>;
            GlobalTensor<bfloat16_t, WShape, WStride, Layout::NZ> src(weight + panel_elems);
            TLOAD<TLoadL2Hint::NotAllocKeep>(raw, src);
        } else if (width0 == 64) {
            Mat<SubK, 128> raw;
            TASSIGN(raw, base_off);
            using WShape = Shape<1, 128 / kHeadFractal, SubK / kHeadFractal, kHeadFractal, kHeadFractal>;
            using WStride = pto::Stride<128 * SubK, SubK * kHeadFractal, 256, 16, 1>;
            GlobalTensor<bfloat16_t, WShape, WStride, Layout::NZ> src(weight + panel_elems);
            TLOAD<TLoadL2Hint::NotAllocKeep>(raw, src);
        } else {
            Mat<SubK, 64> raw;
            TASSIGN(raw, base_off);
            using WShape = Shape<1, 64 / kHeadFractal, SubK / kHeadFractal, kHeadFractal, kHeadFractal>;
            using WStride = pto::Stride<64 * SubK, SubK * kHeadFractal, 256, 16, 1>;
            GlobalTensor<bfloat16_t, WShape, WStride, Layout::NZ> src(weight + panel_elems);
            TLOAD<TLoadL2Hint::NotAllocKeep>(raw, src);
        }
    }
}

template <int Width>
__aicore__ inline void compute_k256_step(int step, int slot, int acc_bank, event_t acc_ev)
{
    TileAcc<float, M, Width> acc;
    TASSIGN(acc, acc_bank * AccBankBytes);
    const int w_base = ActFullBytes + slot * WeightSlotBytes;
    constexpr int w_sub_bytes = SubK * Width * sizeof(bfloat16_t);
    wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        const auto l0_ev = static_cast<event_t>(sub);
        Mat<M, SubK> ma;
        Mat<SubK, Width> mb;
        TileLeft<bfloat16_t, M, SubK> a;
        TileRight<bfloat16_t, SubK, Width> b;
        TASSIGN(ma, (step * 2 + sub) * ActSubBytes);
        TASSIGN(mb, w_base + sub * w_sub_bytes);
        TASSIGN(a, sub * L0BankBytes);
        TASSIGN(b, sub * L0BankBytes);
        wait_flag(PIPE_M, PIPE_MTE1, l0_ev);
        TEXTRACT(a, ma, 0, 0);
        TEXTRACT(b, mb, 0, 0);
        set_flag(PIPE_MTE1, PIPE_M, l0_ev);
        wait_flag(PIPE_MTE1, PIPE_M, l0_ev);
        if (step == 0 && sub == 0) {
            wait_flag(PIPE_FIX, PIPE_M, acc_ev);
            TMATMUL(acc, a, b);
        } else {
            TMATMUL_ACC(acc, acc, a, b);
        }
        set_flag(PIPE_M, PIPE_MTE1, l0_ev);
    }
}

template <int Width, typename Epilogue>
__aicore__ inline void store_and_publish(const __gm__ HeadPacket& packet, int col, int tile_idx,
                                         int acc_bank, event_t acc_ev, const Epilogue& epilogue)
{
    set_flag(PIPE_M, PIPE_FIX, acc_ev);
    wait_flag(PIPE_M, PIPE_FIX, acc_ev);
    if constexpr (Epilogue::store_gm) {
        auto* logits = reinterpret_cast<__gm__ float*>(packet.logits);
        using Rows = Shape<1, 1, 1, DYNAMIC, Width>;
        using Pitch = pto::Stride<1, 1, 1, kVocabPerRank, 1>;
        TileAcc<float, M, Width, DYNAMIC, Width> live(packet.rows);
        TASSIGN(live, acc_bank * AccBankBytes);
        GlobalTensor<float, Rows, Pitch> dst(logits + col, Rows(1, 1, 1, packet.rows, Width));
        TSTORE(dst, live);
    }
    if constexpr (Epilogue::inline_select) {
        TileAcc<float, M, Width> acc;
        TASSIGN(acc, acc_bank * AccBankBytes);
        epilogue.template publish<Width>(acc, tile_idx);
    }
    set_flag(PIPE_FIX, PIPE_M, acc_ev);
}

// Unified continuous cross-tile K=256 N=128/64/32 streaming GEMM with 4-slot L1 ring and double-L0C!
template <typename Epilogue, bool WeightsPrimed = false>
__aicore__ inline void project_stream_k256(const __gm__ HeadPacket& packet, int cluster, const Epilogue& epilogue)
{
    constexpr Schedule sched = Epilogue::schedule;
    auto* x = reinterpret_cast<__gm__ bfloat16_t*>(packet.normalized);
    auto* weight = reinterpret_cast<__gm__ bfloat16_t*>(packet.weights);
    const int num_tiles = schedule_tile_count(sched, cluster);
    const int total_steps = num_tiles * StepsK256;

    set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k0));
    set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k1));
    set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(LocalContract::Events::k4));
    set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(LocalContract::Events::k5));

    int col0 = 0, width0 = 128;
    schedule_tile_at(sched, cluster, 0, col0, width0);
    constexpr int lead = RingSlots * PanelK;
    load_head_rows<lead, 0>(x, packet.rows);
    for (int idx = 0; idx < RingSlots; ++idx) {
        issue_k256<!WeightsPrimed>(weight, col0, width0, idx, idx);
    }
    // The first refilled MTE2 -> MTE1 slot zero also acquires this
    // suffix. The first four products can run while it transfers.
    load_head_rows<D - lead, lead>(x, packet.rows);

    int cur_tile = 0, cur_col = col0, cur_width = width0;
    for (int idx = 0; idx < total_steps; ++idx) {
        const int tile_idx = idx / StepsK256;
        const int step = idx - tile_idx * StepsK256;
        if (tile_idx != cur_tile) {
            cur_tile = tile_idx;
            schedule_tile_at(sched, cluster, cur_tile, cur_col, cur_width);
        }
        const int slot = idx & (RingSlots - 1);
        const int acc_bank = cur_tile & 1;
        const auto acc_ev = static_cast<event_t>(4 + acc_bank);

        if (cur_width == 128) compute_k256_step<128>(step, slot, acc_bank, acc_ev);
        else if (cur_width == 64) compute_k256_step<64>(step, slot, acc_bank, acc_ev);
        else compute_k256_step<32>(step, slot, acc_bank, acc_ev);

        const int next_idx = idx + RingSlots;
        if (next_idx < total_steps) {
            set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(slot));
            wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(slot));
            const int nt = next_idx / StepsK256;
            const int ns = next_idx - nt * StepsK256;
            int ncol = 0, nwidth = 128;
            schedule_tile_at(sched, cluster, nt, ncol, nwidth);
            issue_k256(weight, ncol, nwidth, ns, slot);
        }

        if (step == StepsK256 - 1) {
            if (cur_width == 128) store_and_publish<128>(packet, cur_col, cur_tile, acc_bank, acc_ev, epilogue);
            else if (cur_width == 64) store_and_publish<64>(packet, cur_col, cur_tile, acc_bank, acc_ev, epilogue);
            else store_and_publish<32>(packet, cur_col, cur_tile, acc_bank, acc_ev, epilogue);
        }
    }

    wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k0));
    wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k1));
    wait_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(LocalContract::Events::k4));
    wait_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(LocalContract::Events::k5));
    if constexpr (Epilogue::inline_select) epilogue.retire(num_tiles);
}

// Legacy unpacked NZ path (used only if packet.weight_layout == kHeadNz or stage_bias == true).
template <int Columns, bool Packed>
__aicore__ inline void issue(__gm__ bfloat16_t* x, __gm__ bfloat16_t* weight, int column,
                             int step, int slot, bool first_tile) {
    if (first_tile) {
        Mat<M, K> a;
        TASSIGN(a, step * ActPanelBytes);
        GlobalTensor<bfloat16_t, Shape<1, 1, 1, M, K>, pto::Stride<M * D, M * D, M * D, D, 1>>
            src(x + step * K);
        TLOAD(a, src);
    }
    Mat<K, Columns> b;
    TASSIGN(b, ActBytes + slot * K * Columns * sizeof(bfloat16_t));
    using WeightShape = Shape<1, Columns / kHeadFractal, K / kHeadFractal, kHeadFractal, kHeadFractal>;
    constexpr int slab_pitch = (Packed ? K : D) * kHeadFractal;
    using WeightStride = pto::Stride<Columns * (Packed ? K : D), slab_pitch, 256, 16, 1>;
    const int panel = step * K * (Packed ? Columns : kHeadFractal);
    GlobalTensor<bfloat16_t, WeightShape, WeightStride, Layout::NZ> src(weight + column * D + panel);
    TLOAD<TLoadL2Hint::NotAllocKeep>(b, src);
    set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
}

template <int Columns, bool Packed, typename Epilogue>
__aicore__ inline void project(const __gm__ HeadPacket& packet, int column, int tile, const Epilogue& epilogue) {
    auto* x = reinterpret_cast<__gm__ bfloat16_t*>(packet.normalized);
    auto* weight = reinterpret_cast<__gm__ bfloat16_t*>(packet.weights);
    auto* logits = reinterpret_cast<__gm__ float*>(packet.logits);
    if constexpr (Epilogue::stage_bias) epilogue.template stage<Columns>(column, tile);
    TileAcc<float, M, Columns> accumulator;
    TASSIGN(accumulator, 0);
    set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k0));
    set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k1));
    set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(LocalContract::Events::k4));
    for (int slot = 0; slot < kL1HeadSlots; ++slot) {
        issue<Columns, Packed>(x, weight, column, slot, slot, tile == 0);
    }
    for (int step = 0; step < Steps; ++step) {
        const int slot = step % kL1HeadSlots;
        const int l0 = step & 1;
        const auto ready = static_cast<event_t>(slot);
        const auto free = static_cast<event_t>(l0);
        Mat<M, K> ma;
        Mat<K, Columns> mb;
        TileLeft<bfloat16_t, M, K> a;
        TileRight<bfloat16_t, K, Columns> b;
        TASSIGN(ma, step * ActPanelBytes);
        TASSIGN(mb, ActBytes + slot * K * Columns * sizeof(bfloat16_t));
        TASSIGN(a, l0 * L0BankBytes);
        TASSIGN(b, l0 * L0BankBytes);
        wait_flag(PIPE_MTE2, PIPE_MTE1, ready);
        wait_flag(PIPE_M, PIPE_MTE1, free);
        TEXTRACT(a, ma, 0, 0);
        TEXTRACT(b, mb, 0, 0);
        set_flag(PIPE_MTE1, PIPE_M, free);
        wait_flag(PIPE_MTE1, PIPE_M, free);
        if (step == 0) {
            wait_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(LocalContract::Events::k4));
            TMATMUL(accumulator, a, b);
        } else {
            TMATMUL_ACC(accumulator, accumulator, a, b);
        }
        set_flag(PIPE_M, PIPE_MTE1, free);

        if (step + kL1HeadSlots < Steps) {
            set_flag(PIPE_MTE1, PIPE_MTE2, ready);
            wait_flag(PIPE_MTE1, PIPE_MTE2, ready);
            issue<Columns, Packed>(x, weight, column, step + kL1HeadSlots, slot, tile == 0);
        }
    }
    wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k0));
    wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(LocalContract::Events::k1));
    set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(LocalContract::Events::k0));
    wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(LocalContract::Events::k0));
    set_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(LocalContract::Events::k0));
    wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(LocalContract::Events::k0));
    using Rows = Shape<1, 1, 1, DYNAMIC, Columns>;
    using Pitch = pto::Stride<1, 1, 1, kVocabPerRank, 1>;
    TileAcc<float, M, Columns, DYNAMIC, Columns> live(packet.rows);
    TASSIGN(live, 0);
    GlobalTensor<float, Rows, Pitch> dst(logits + column, Rows(1, 1, 1, packet.rows, Columns));
    TSTORE(dst, live);
    if constexpr (Epilogue::inline_select) epilogue.template publish<Columns>(accumulator, tile);
}

template <bool Packed, typename Epilogue>
__aicore__ inline void project_all(const __gm__ HeadPacket& packet, int cluster, const Epilogue& epilogue) {
    int tile = 0;
    constexpr int tail = kVocabPerRank % N;
    for (int col = cluster * N; col < kVocabPerRank; col += kNumClusters * N, ++tile) {
        if (col + N <= kVocabPerRank) project<N, Packed>(packet, col, tile, epilogue);
        else project<tail, Packed>(packet, col, tile, epilogue);
    }
    if constexpr (Epilogue::inline_select) epilogue.retire(tile);
}
#endif
}  // namespace head

template <typename Epilogue, bool WeightsPrimed = false>
__aicore__ inline void run_head_k7(const __gm__ HeadPacket& packet, int cluster, int role,
                                  const Epilogue& epilogue) {
    if (packet.rows == 0 || packet.rows > kStepRows || packet.rank >= kTpWorldSize ||
        packet.normalized == 0 || packet.weights == 0 || packet.logits == 0 ||
        packet.weight_layout > kHeadKPanels) {
        auto* fault = reinterpret_cast<__gm__ uint32_t*>(packet.fault);
        if (fault && cluster == 0) __builtin_cce_st_dev(1u, fault, 0);
        return;
    }
#if defined(__DAV_CUBE__)
#if DSV41_PROFILE_MODE == 1
    CoreTracer trace;
    trace.init(packet.trace, packet.trace_capacity, cluster);
    auto t0 = DSV41_PROF_BEGIN(trace);
#endif
    set_atomic_none();
    if constexpr (Epilogue::stage_bias) {
        head::project_all<true>(packet, cluster, epilogue);
    } else if (packet.weight_layout == kHeadKPanels) {
        head::project_stream_k256<Epilogue, WeightsPrimed>(packet, cluster, epilogue);
    } else {
        head::project_all<false>(packet, cluster, epilogue);
    }
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
#if DSV41_PROFILE_MODE == 1
    DSV41_PROF_END(trace, t0, kStageLmHead, packet.rows);
#endif
#elif defined(__DAV_VEC__)
    if constexpr (Epilogue::inline_select) epilogue.consume(packet, cluster, role);
#endif
}

__aicore__ void run_head_k7(const __gm__ HeadPacket& packet, int cluster, int role) {
    run_head_k7(packet, cluster, role, head::StoreLogits{});
}

}  // namespace dsv41_k7::draft
