// Copyright (c) PyPTO Contributors.
// Stage 1 producer: 28-cluster Cube-only L1 weight preload overlapped with MoE mesh reduction under a cluster lease:
// - Clusters 0..19 (Q-A): 3-slot L1 (2048 + 2048 + 1024, SlotBytes=170 KiB -> 510 KiB <= 512 KiB) for K512x10.
// - Clusters 20..27 (KV): 2-slot L1 (2560 + 2560, KvSlotBytes=207 KiB -> 414 KiB <= 512 KiB) for K640x8.
// Uses TLoadL2Hint::NotAllocKeep to avoid L2 thrashing without occupying vector cores.

#include <cstdint>
#include <pto/pto-inst.hpp>
#include "tensor.h"
#include "intrinsic.h"

namespace mk1_qakv_l1 {
using namespace pto;

constexpr int M = 16;
constexpr int D = 5120;
constexpr int Group = 32;
constexpr int N = 64;
constexpr int QaWidth = 1280;
constexpr int KvWidth = 512;
constexpr int QaBlocks = QaWidth / N;  // 20
constexpr int LongK = 2048;
constexpr int TailK = 1024;
constexpr int KvSlotK = 2560;          // 4 * 640
constexpr int QaSlotBytes = 170 * 1024;
constexpr int KvSlotBytes = 207 * 1024;  // 211968 B (512B aligned); 2 * 207 = 414 KiB <= 512 KiB!

static_assert(3 * QaSlotBytes <= 512 * 1024);
static_assert(2 * KvSlotBytes <= 512 * 1024);

using F = float8_e4m3_t;
using S = float8_e8m0_t;

enum PrimeArgIdx {
    P_WQ_A = 0,
    P_WQ_A_SCALE = 1,
    P_WKV = 2,
    P_WKV_SCALE = 3,
};

template <typename T>
__aicore__ inline __gm__ T* ptr_arg(__gm__ int64_t* args, int idx) {
    auto* tensor = reinterpret_cast<__gm__ Tensor*>(args[idx]);
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

#if defined(__DAV_CUBE__) && !defined(__CPU_SIM)

template <typename T, int R, int C, Layout LayoutType = Layout::ND>
using GM2D = GlobalTensor<T, TileShape2D<T, R, C, LayoutType>,
                          BaseShape2D<T, DYNAMIC, DYNAMIC, LayoutType>, LayoutType>;

template <typename T, int R, int C>
using MatNZ = Tile<TileType::Mat, T, R, C, BLayout::ColMajor, R, C, SLayout::RowMajor, 512>;

template <int KT>
using ProjectBS = Tile<TileType::Mat, S, KT / Group, N, BLayout::ColMajor, KT / Group, N, SLayout::ColMajor, 32>;

template <int KT, int SlotBytes>
__aicore__ inline void preload_slot(__gm__ F* w_base, __gm__ S* s_base, int col, int width, int k_off, int slot) {
    constexpr int ActRaw = M * KT + M * (KT / Group);
    constexpr int WeightOff = (ActRaw + 511) & ~511;
    constexpr int ScaleOff = WeightOff + KT * N;
    static_assert(WeightOff % 512 == 0);
    static_assert(ScaleOff % 512 == 0);
    static_assert(ScaleOff + (KT / Group) * N <= SlotBytes);
    constexpr int KScale = D / Group;  // 160
    constexpr int SRows = KT / Group;

    const int base = slot * SlotBytes;
    MatNZ<F, KT, N> w;
    ProjectBS<KT> s;
    TASSIGN(w, base + WeightOff);
    TASSIGN(s, base + ScaleOff);

    GM2D<F, KT, N, Layout::NZ> w_gm(
        w_base + static_cast<int64_t>(col) * D + static_cast<int64_t>(k_off) * 32,
        {KT, N}, {D, width});
    GM2D<S, SRows, N, Layout::MX_B_NN> s_gm(
        s_base + static_cast<int64_t>(col) * KScale + static_cast<int64_t>(k_off / Group) * 16,
        {SRows, N}, {KScale, N});
    TLOAD<TLoadL2Hint::NotAllocKeep>(w, w_gm);
    TLOAD<TLoadL2Hint::NotAllocKeep>(s, s_gm);
}

__aicore__ inline void run_prime(__gm__ int64_t* args) {
    const int block = get_block_idx(args);
    if (block < QaBlocks) {
        auto* w = ptr_arg<F>(args, P_WQ_A);
        auto* s = ptr_arg<S>(args, P_WQ_A_SCALE);
        const int col = block * N;
        preload_slot<LongK, QaSlotBytes>(w, s, col, QaWidth, 0, 0);
        preload_slot<LongK, QaSlotBytes>(w, s, col, QaWidth, LongK, 1);
        preload_slot<TailK, QaSlotBytes>(w, s, col, QaWidth, 2 * LongK, 2);
    } else {
        auto* w = ptr_arg<F>(args, P_WKV);
        auto* s = ptr_arg<S>(args, P_WKV_SCALE);
        const int col = (block - QaBlocks) * N;
        preload_slot<KvSlotK, KvSlotBytes>(w, s, col, KvWidth, 0, 0);
        preload_slot<KvSlotK, KvSlotBytes>(w, s, col, KvWidth, KvSlotK, 1);
    }
    pipe_barrier(PIPE_ALL);
}

#endif  // __DAV_CUBE__

}  // namespace mk1_qakv_l1

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
#if !defined(__CPU_SIM) && !defined(__COSTMODEL)
    set_atomic_none();
#endif
#if defined(__DAV_CUBE__) && !defined(__CPU_SIM) && !defined(__COSTMODEL)
    mk1_qakv_l1::run_prime(args);
#endif
}
