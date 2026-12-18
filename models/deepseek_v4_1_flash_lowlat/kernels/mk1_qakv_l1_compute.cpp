// Copyright (c) PyPTO Contributors.
// Stage 1 consumer: 28-cluster Q-A + KV projection consuming L1-resident weights preloaded
// under a cluster lease (L1 residency + local dependency) with zero HBM/L2 weight reloads:
// - Clusters 0..19 (Q-A): K512x10 (2x32 KiB L0B) -> direct Fixpipe TEXTRACT L0C->AIV0 UB -> projected + q_sq_partials.
// - Clusters 20..27 (KV): K640x8  (1x40 KiB L0B) -> Fixpipe TSTORE [active, 64] BF16 -> kv.

#include <cstdint>
#include <pto/pto-inst.hpp>
#include "tensor.h"
#include "intrinsic.h"

namespace mk1_qakv_compute {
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
constexpr int KvSlotBytes = 207 * 1024;
constexpr int L0SlotBytes = 32 * 1024;

constexpr int FLAG_QA_READY = 10;      // AIC -> AIV0 intra-block flag (< 16)
constexpr int QA_UB = 0;               // [0..2048) BF16 [16, 64]
constexpr int SQ_UB = 2560;            // [2560..2624) FP32 [1, 16]

using F = float8_e4m3_t;
using S = float8_e8m0_t;

enum CompArgIdx {
    C_PAYLOAD = 0,
    C_SCALES = 1,
    C_PROJECTED = 2,
    C_Q_SQ_PARTIALS = 3,
    C_KV = 4,
    C_ACTIVE = 5,
};

template <typename T>
__aicore__ inline __gm__ T* ptr_arg(__gm__ int64_t* args, int idx) {
    auto* tensor = reinterpret_cast<__gm__ Tensor*>(args[idx]);
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

#if defined(__DAV_CUBE__) || defined(__DAV_VEC__)
template <typename T, int R, int C, Layout LayoutType = Layout::ND>
using GM2D = GlobalTensor<T, TileShape2D<T, R, C, LayoutType>,
                          BaseShape2D<T, DYNAMIC, DYNAMIC, LayoutType>, LayoutType>;

using QaPanel = Tile<TileType::Vec, bfloat16_t, M, N>;
#endif

#if defined(__DAV_CUBE__) && !defined(__CPU_SIM)

template <typename T, int R, int C>
using MatNZ = Tile<TileType::Mat, T, R, C, BLayout::ColMajor, R, C, SLayout::RowMajor, 512>;

template <int KT>
using MatAS = Tile<TileType::Mat, S, M, KT / Group, BLayout::RowMajor, M, KT / Group, SLayout::RowMajor, 32>;

template <int KT>
using ProjectBS = Tile<TileType::Mat, S, KT / Group, N, BLayout::ColMajor, KT / Group, N, SLayout::ColMajor, 32>;

using Acc64 = TileAcc<float, M, N>;

struct MxCubePipeline {
    int step = 0;

    __aicore__ inline void start() {
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    }

    __aicore__ inline void drain() {
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    }

    template <int KK, int K0>
    __aicore__ inline void multiply_db(
        Acc64& acc, MatNZ<F, M, KK>& am, MatAS<KK>& as,
        MatNZ<F, KK, N>& bm, ProjectBS<KK>& bs, int offset)
    {
        static_assert(K0 * N <= L0SlotBytes);
        const int slot = step & 1;
        const auto ev = static_cast<event_t>(slot);
        TileLeft<F, M, K0> a;
        TileRight<F, K0, N> b;
        TileLeftScale<S, M, K0 / Group> a_scale;
        TileRightScale<S, K0 / Group, N> b_scale;
        TASSIGN(a, slot * L0SlotBytes);
        TASSIGN(b, slot * L0SlotBytes);
        TASSIGN(a_scale, GetScaleAddr(a.data()));
        TASSIGN(b_scale, GetScaleAddr(b.data()));
        wait_flag(PIPE_M, PIPE_MTE1, ev);
        TEXTRACT(a, am, 0, offset);
        TEXTRACT(b, bm, offset, 0);
        TEXTRACT(a_scale, as, 0, offset / Group);
        TEXTRACT(b_scale, bs, offset / Group, 0);
        set_flag(PIPE_MTE1, PIPE_M, ev);
        wait_flag(PIPE_MTE1, PIPE_M, ev);
        if (step == 0) {
            TMATMUL_MX(acc, a, a_scale, b, b_scale);
        } else {
            TMATMUL_MX(acc, acc, a, a_scale, b, b_scale);
        }
        set_flag(PIPE_M, PIPE_MTE1, ev);
        ++step;
    }


};

template <int KT, int SlotBytes>
__aicore__ inline void load_act_slot(__gm__ F* x, __gm__ S* sx, int k_off, int slot) {
    const int base = slot * SlotBytes;
    MatNZ<F, M, KT> a;
    MatAS<KT> sa;
    TASSIGN(a, base);
    TASSIGN(sa, base + M * KT);
    GM2D<F, M, KT> a_gm(x + k_off, {M, KT}, {M, D});
    GM2D<S, M, KT / Group, Layout::MX_A_ZZ> sa_gm(
        sx + (k_off / Group) * M, {M, KT / Group}, {M, D / Group});
    TLOAD(a, a_gm);
    TLOAD(sa, sa_gm);
    set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
}

template <int KT, int SlotBytes>
__aicore__ inline void compute_qa_slot(Acc64& acc, MxCubePipeline& cube, int slot) {
    constexpr int ActRaw = M * KT + M * (KT / Group);
    constexpr int WeightOff = (ActRaw + 511) & ~511;
    constexpr int ScaleOff = WeightOff + KT * N;
    const int base = slot * SlotBytes;
    MatNZ<F, M, KT> a;
    MatAS<KT> sa;
    MatNZ<F, KT, N> w;
    ProjectBS<KT> sw;
    TASSIGN(a, base);
    TASSIGN(sa, base + M * KT);
    TASSIGN(w, base + WeightOff);
    TASSIGN(sw, base + ScaleOff);
    wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
    for (int inner = 0; inner < KT; inner += 512) {
        cube.multiply_db<KT, 512>(acc, a, sa, w, sw, inner);
    }
}

template <int KT, int SlotBytes>
__aicore__ inline void compute_kv_slot(Acc64& acc, MxCubePipeline& cube, int slot) {
    constexpr int ActRaw = M * KT + M * (KT / Group);
    constexpr int WeightOff = (ActRaw + 511) & ~511;
    constexpr int ScaleOff = WeightOff + KT * N;
    const int base = slot * SlotBytes;
    MatNZ<F, M, KT> a;
    MatAS<KT> sa;
    MatNZ<F, KT, N> w;
    ProjectBS<KT> sw;
    TASSIGN(a, base);
    TASSIGN(sa, base + M * KT);
    TASSIGN(w, base + WeightOff);
    TASSIGN(sw, base + ScaleOff);
    wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
    // A 512x64 panel uses exactly one 32 KiB L0B bank. The two banks
    // alternate across the 2560-column L1 panel boundary.
    for (int inner = 0; inner < KT; inner += 512) {
        cube.multiply_db<KT, 512>(acc, a, sa, w, sw, inner);
    }
}

__aicore__ inline void run_cube(__gm__ int64_t* args) {
    const int block = get_block_idx(args);
    const int active = static_cast<int>(args[C_ACTIVE]);
    auto* x = ptr_arg<F>(args, C_PAYLOAD);
    auto* sx = ptr_arg<S>(args, C_SCALES);

    Acc64 acc;
    TASSIGN(acc, 0);
    MxCubePipeline cube;
    cube.start();

    if (block < QaBlocks) {
        load_act_slot<LongK, QaSlotBytes>(x, sx, 0, 0);
        load_act_slot<LongK, QaSlotBytes>(x, sx, LongK, 1);
        load_act_slot<TailK, QaSlotBytes>(x, sx, 2 * LongK, 2);

        compute_qa_slot<LongK, QaSlotBytes>(acc, cube, 0);
        compute_qa_slot<LongK, QaSlotBytes>(acc, cube, 1);
        compute_qa_slot<TailK, QaSlotBytes>(acc, cube, 2);
        cube.drain();

        set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        QaPanel panel;
        TASSIGN(panel, QA_UB);
        TEXTRACT<QaPanel, Acc64, AccToVecMode::SingleModeVec0>(panel, acc, 0, 0);
        set_flag(PIPE_FIX, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_FIX, PIPE_S, EVENT_ID0);
        set_intra_block(PIPE_S, FLAG_QA_READY);
    } else {
        load_act_slot<KvSlotK, KvSlotBytes>(x, sx, 0, 0);
        load_act_slot<KvSlotK, KvSlotBytes>(x, sx, KvSlotK, 1);

        compute_kv_slot<KvSlotK, KvSlotBytes>(acc, cube, 0);
        compute_kv_slot<KvSlotK, KvSlotBytes>(acc, cube, 1);
        cube.drain();

        set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        if (active > 0) {
            const int col = (block - QaBlocks) * N;
            auto* kv = ptr_arg<bfloat16_t>(args, C_KV) + col;
            Tile<TileType::Acc, float, M, N, BLayout::ColMajor, DYNAMIC, N, SLayout::RowMajor, 1024> acc_out(active);
            TASSIGN(acc_out, 0);
            GlobalTensor<bfloat16_t, TileShape2D<bfloat16_t, DYNAMIC, N>,
                         BaseShape2D<bfloat16_t, DYNAMIC, KvWidth>> dst(
                kv, TileShape2D<bfloat16_t, DYNAMIC, N>(active, N),
                BaseShape2D<bfloat16_t, DYNAMIC, KvWidth>(active, KvWidth));
            TSTORE(dst, acc_out);
        }
    }
    pipe_barrier(PIPE_ALL);
}

#endif  // __DAV_CUBE__

#if defined(__DAV_VEC__) && !defined(__CPU_SIM)

using SqBuf = Tile<TileType::Vec, float, 1, M>;

__tf__ __aicore__ inline void qa_row_squares_64(
    SqBuf::TileDType __out__ sq_arg,
    QaPanel::TileDType __in__ panel_arg,
    uint16_t active)
{
    auto* sq = (__ubuf__ float*)__cce_get_tile_ptr(sq_arg);
    auto* src = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(panel_arg);
    __VEC_SCOPE__ {
        const MaskReg full = pset_b32(PAT_ALL);
        const MaskReg one_b32 = pset_b32(PAT_VL1);
        uint32_t m_cnt = M;
        const MaskReg mask16 = plt_b32(m_cnt, POST_UPDATE);
        RegTensor<float> zero_f;
        vbr(zero_f, 0.0f);
        vsts(zero_f, sq, 0, NORM_B32, mask16);
        mem_bar(VST_VST);
        for (uint16_t row = 0; row < active; ++row) {
            RegTensor<bfloat16_t> bf;
            RegTensor<float> val, sqv, part;
            vlds(bf, src, static_cast<uint32_t>(row) * N, UNPK_B16);
            vcvt(val, bf, full, PART_EVEN);
            vmul(sqv, val, val, full, MODE_ZEROING);
            vcadd(part, sqv, full, MODE_ZEROING);
            vsts(part, sq, row, ONEPT_B32, one_b32);
        }
        mem_bar(VST_VLD);
    }
}

__aicore__ inline void run_vec(__gm__ int64_t* args) {
    const int block = get_block_idx(args);
    if (get_sub_block_id(args) != 0 || block >= QaBlocks) return;
    const int active = static_cast<int>(args[C_ACTIVE]);

    set_mask_norm();
    set_vector_mask(-1, -1);

    wait_intra_block(PIPE_S, FLAG_QA_READY);

    QaPanel panel;
    SqBuf sq;
    TASSIGN(panel, QA_UB);
    TASSIGN(sq, SQ_UB);

    GlobalTensor<bfloat16_t, TileShape2D<bfloat16_t, M, N>, BaseShape2D<bfloat16_t, M, QaWidth>> proj_gm(
        ptr_arg<bfloat16_t>(args, C_PROJECTED) + block * N,
        TileShape2D<bfloat16_t, M, N>(), BaseShape2D<bfloat16_t, M, QaWidth>());
    TSTORE(proj_gm, panel);

    qa_row_squares_64(sq.data(), panel.data(), static_cast<uint16_t>(active));
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

    GlobalTensor<float, TileShape2D<float, 1, M>, BaseShape2D<float, 1, M>> sq_gm(
        ptr_arg<float>(args, C_Q_SQ_PARTIALS) + block * M,
        TileShape2D<float, 1, M>(), BaseShape2D<float, 1, M>());
    TSTORE(sq_gm, sq);
    pipe_barrier(PIPE_ALL);
}

#endif  // __DAV_VEC__

}  // namespace mk1_qakv_compute

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
#if !defined(__CPU_SIM) && !defined(__COSTMODEL)
    set_atomic_none();
#endif
#if defined(__DAV_CUBE__) && !defined(__CPU_SIM) && !defined(__COSTMODEL)
    set_ctrl(sbitset0(get_ctrl(), pto::MAD_MODE_BIT));
    mk1_qakv_compute::run_cube(args);
#endif
#if defined(__DAV_VEC__) && !defined(__CPU_SIM) && !defined(__COSTMODEL)
#if defined(PTO_NPU_ARCH_A5)
    set_ctrl(sbitset1(get_ctrl(), 60));
#endif
    mk1_qakv_compute::run_vec(args);
#if defined(PTO_NPU_ARCH_A5)
    set_ctrl(sbitset1(get_ctrl(), 60));
#endif
#endif
}
