// Copyright (c) PyPTO Contributors.
// Fused attention, merge, inverse RoPE, and two-stage output projection kernel for MLA target layers:
//   Single-slot attention L1 [0, 176) KiB leaves [176, 512) KiB (336 KiB) free at kernel entry.
//   Stage 0: Sparse gather attention (clusters 0..29) overlapped with weight preload:
//            Right after Q MTE2 load inside attention:
//              - Clusters 0..15 preload all 264 KiB O-A weights+scales into [176, 440) KiB (NotAllocKeep).
//              - Clusters 16..29 preload all 166 KiB O-B weights+scales into [176, 342) KiB (NotAllocKeep).
//            Idle clusters 30..31 skip attention and preload all 166 KiB O-B into [176, 342) KiB immediately.
//   Stage 1: AIV-only SYNCALL (no Cube stall) -> 64-AIV vector-scope fused
//            Merge + InvRoPE + exact OCP MXFP8 Quant (strict ascending partition reduction order).
//   Stage 2: 16-cluster O-A Cube (weights resident in [176, 440) KiB, activations in [440, 506) KiB)
//            overlapped with clusters 0..15 preloading 166 KiB O-B into freed [0, 166) KiB,
//            using direct Fixpipe TEXTRACT<SingleModeVec0> L0C -> AIV0 UB + TQUANT + TMOV x2zz.
//   Stage 3: 32-cluster O-B Cube (O-B resident in [0, 166) KiB on clusters 0..15 and [176, 342) KiB on
//            clusters 16..31, activations in [440, 458) KiB) -> Fixpipe TSTORE [active, 160] BF16 -> mesh_window.

#define SPARSE_GATHER_CUSTOM_ARGS
#define SPARSE_GATHER_NO_ENTRY
#define SPARSE_SINGLE_SLOT_L1

enum ArgumentIndex {
    // In tensors (0..11)
    ARG_QUERY = 0,
    ARG_SINK = 1,
    ARG_WINDOW = 2,
    ARG_COMPRESSED = 3,
    ARG_WINDOW_INDICES = 4,
    ARG_COMPRESSED_INDICES = 5,
    ARG_WO_A = 6,
    ARG_WO_A_SCALE = 7,
    ARG_WO_B = 8,
    ARG_WO_B_SCALE = 9,
    ARG_COSINE = 10,
    ARG_SINE = 11,
    // InOut tensors (12..13)
    ARG_PARTIALS = 12,
    ARG_MESH_WINDOW = 13,
    // Out tensors (14..17)
    ARG_PAYLOAD = 14,
    ARG_SCALES = 15,
    ARG_QUANT = 16,
    ARG_SCALES_B = 17,
    ARG_OUTPUT = 17,  // unused alias for sparse_gather_vf.cpp (never called in balanced=4)
    // Scalar args (18..24)
    ARG_TOKENS = 18,
    ARG_HEADS = 19,
    ARG_WINDOW_KEYS = 20,
    ARG_COMPRESSED_KEYS = 21,
    ARG_BALANCED = 22,
    ARG_WIRE_ROW = 23,
    ARG_ACTIVE_ROWS = 24,
};

#if defined(__DAV_CUBE__) && !defined(__CPU_SIM)
namespace mk1_back_fused {
__aicore__ inline void preload_after_q(__gm__ int64_t* args);
}
#define SPARSE_AFTER_Q_LOAD_HOOK(a) mk1_back_fused::preload_after_q(a)
#endif

#include "mk1_fast_sparse_gather.hpp"

namespace mk1_back_fused {
using namespace pto;

constexpr int M = 16;
constexpr int Group = 32;
constexpr int LocalH = 8;
constexpr int HeadDim = 512;
constexpr int OGroupIn = 4096;
constexpr int OWidth = 1024;
constexpr int OHidden = 5120;
constexpr int OaTile = 64;
constexpr int OaOwners = 16;
constexpr int ObTile = 160;
constexpr int ObChunk = 256;
constexpr int OaChunk = 1024;
constexpr int MergeParts = 5;
constexpr int MergeStripCols = 64;
constexpr int MergeMaxParts = 80;  // 16 * 5
constexpr int StatOffset = 4096;
constexpr int PartialStride = 4224;
constexpr int RopePairs = 32;

// Disjoint intra-block flags (< 16, unused by Attend which uses 4, 5, 7, 10, 11, 13!)
constexpr int FLAG_MERGE_READY = 1;    // AIV0 -> 1, AIV1 -> 17
constexpr int FLAG_OA_READY = 2;       // AIC 0..15 -> AIV0 0..15
constexpr int FLAG_OLATENT_READY = 6;  // AIV0 0..15 -> AIC 0..15

// AIV0 UB offset for direct Fixpipe TEXTRACT of O-A [16, 64] BF16 (disjoint from Stage 1 [0..38000))
constexpr int OA_PANEL_UB = 65536;

using F = float8_e4m3_t;
using S = float8_e8m0_t;

template <typename T>
__aicore__ inline __gm__ T* ptr_arg(__gm__ int64_t* args, int idx) {
    auto* tensor = reinterpret_cast<__gm__ Tensor*>(args[idx]);
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

#if defined(__DAV_CUBE__) || defined(__DAV_VEC__)
template <typename T, int R, int C, Layout LayoutType = Layout::ND>
using GM2D = GlobalTensor<T, TileShape2D<T, R, C, LayoutType>,
                          BaseShape2D<T, DYNAMIC, DYNAMIC, LayoutType>, LayoutType>;

using OAPanel = Tile<TileType::Vec, bfloat16_t, M, OaTile>;
#endif

// ---------------------------------------------------------------------------
// CUBE (AIC) PATH
// ---------------------------------------------------------------------------
#if defined(__DAV_CUBE__) && !defined(__CPU_SIM)

template <typename T, int R, int C>
using MatNZ = Tile<TileType::Mat, T, R, C, BLayout::ColMajor, R, C, SLayout::RowMajor, 512>;

template <int KT>
using MatAS = Tile<TileType::Mat, S, M, KT / Group, BLayout::RowMajor, M, KT / Group, SLayout::RowMajor, 32>;

template <int NT, int KT>
using ProjectBS = Tile<TileType::Mat, S, KT / Group, NT, BLayout::ColMajor, KT / Group, NT, SLayout::ColMajor, 32>;

constexpr int L0SlotBytes = 32 * 1024;

// Single-slot L1 map (512 KiB = 524288 B):
//   [0, 176) KiB    = [0, 180224)      : Attention Q+KV+P during Stage 0; reused for clusters 0..15 O-B in Stage 2
//   [176, 440) KiB  = [180224, 450560) : Clusters 0..15 O-A weights+scales (4 * 67584 = 270336 B = 264 KiB)
//   [176, 342) KiB  = [180224, 350208) : Clusters 16..31 O-B weights+scales (4 * 42496 = 169984 B = 166 KiB)
//   [440, 506) KiB  = [450560, 518144) : O-A acts+scales (4 * 16896 = 67584 B), reused by O-B acts (4 * 4608 = 18432 B)
constexpr int L1_ATTEND_END = 176 * 1024;         // 180224
constexpr int L1_OA_W_BASE = L1_ATTEND_END;       // 180224
constexpr int L1_OA_W_STRIDE = 65536 + 2048;      // 67584 (512B aligned!)
constexpr int L1_OA_W_END = L1_OA_W_BASE + 4 * L1_OA_W_STRIDE;  // 450560 = 440 KiB
constexpr int L1_OB_W_STRIDE = 40960 + 1536;      // 42496 (512B aligned! scale=1280B fits in 1536B)
constexpr int L1_OB_W_BASE_HI = L1_ATTEND_END;    // 180224 (for clusters 16..31, preloaded during attention)
constexpr int L1_OB_W_BASE_LO = 0;                // 0      (for clusters 0..15, preloaded during O-A)
constexpr int L1_ACT_BASE = L1_OA_W_END;          // 450560 = 440 KiB
constexpr int L1_OA_ACT_STRIDE = 16384 + 512;     // 16896 (512B aligned!)
constexpr int L1_OB_ACT_STRIDE = 4096 + 512;      // 4608  (512B aligned!)

static_assert(L1_OB_W_BASE_LO + 4 * L1_OB_W_STRIDE <= L1_ATTEND_END);
static_assert(L1_OB_W_BASE_HI + 4 * L1_OB_W_STRIDE <= L1_ACT_BASE);
static_assert(L1_ACT_BASE + 4 * L1_OA_ACT_STRIDE <= 512 * 1024);
static_assert(L1_ACT_BASE + 4 * L1_OB_ACT_STRIDE <= 512 * 1024);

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

    template <int NT, int KK, int K0>
    __aicore__ inline void multiply(
        TileAcc<float, M, NT>& acc, MatNZ<F, M, KK>& am, MatAS<KK>& as,
        MatNZ<F, KK, NT>& bm, ProjectBS<NT, KK>& bs, int offset)
    {
        static_assert(K0 * NT <= L0SlotBytes);
        const int slot = step & 1;
        const auto ev = static_cast<event_t>(slot);
        TileLeft<F, M, K0> a;
        TileRight<F, K0, NT> b;
        TileLeftScale<S, M, K0 / Group> a_scale;
        TileRightScale<S, K0 / Group, NT> b_scale;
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

__aicore__ inline void preload_oa_weights(__gm__ int64_t* args, int block) {
    auto* wa = ptr_arg<F>(args, ARG_WO_A);
    auto* sa = ptr_arg<S>(args, ARG_WO_A_SCALE);
    const int col = block * OaTile;
    constexpr int KScale = OGroupIn / Group;  // 128
    constexpr int SRows = OaChunk / Group;    // 32
    for (int slot = 0; slot < 4; ++slot) {
        const int k = slot * OaChunk;
        const int base = L1_OA_W_BASE + slot * L1_OA_W_STRIDE;
        MatNZ<F, OaChunk, OaTile> w;
        ProjectBS<OaTile, OaChunk> s;
        TASSIGN(w, base);
        TASSIGN(s, base + 65536);
        GM2D<F, OaChunk, OaTile, Layout::NZ> w_gm(
            wa + static_cast<int64_t>(col) * OGroupIn + static_cast<int64_t>(k) * 32,
            {OaChunk, OaTile}, {OGroupIn, OWidth});
        GM2D<S, SRows, OaTile, Layout::MX_B_NN> s_gm(
            sa + static_cast<int64_t>(col) * KScale + static_cast<int64_t>(k / Group) * 16,
            {SRows, OaTile}, {KScale, OaTile});
        TLOAD<TLoadL2Hint::NotAllocKeep>(w, w_gm);
        TLOAD<TLoadL2Hint::NotAllocKeep>(s, s_gm);
    }
}

__aicore__ inline void preload_ob_weights(__gm__ int64_t* args, int block, int l1_base) {
    auto* wb = ptr_arg<F>(args, ARG_WO_B);
    auto* sb = ptr_arg<S>(args, ARG_WO_B_SCALE);
    const int col = block * ObTile;
    constexpr int KScale = OWidth / Group;  // 32
    constexpr int SRows = ObChunk / Group;  // 8
    for (int slot = 0; slot < 4; ++slot) {
        const int k = slot * ObChunk;
        const int base = l1_base + slot * L1_OB_W_STRIDE;
        MatNZ<F, ObChunk, ObTile> w;
        ProjectBS<ObTile, ObChunk> s;
        TASSIGN(w, base);
        TASSIGN(s, base + 40960);
        GM2D<F, ObChunk, ObTile, Layout::NZ> w_gm(
            wb + static_cast<int64_t>(col) * OWidth + static_cast<int64_t>(k) * 32,
            {ObChunk, ObTile}, {OWidth, OHidden});
        GM2D<S, SRows, ObTile, Layout::MX_B_NN> s_gm(
            sb + static_cast<int64_t>(col) * KScale + static_cast<int64_t>(k / Group) * 16,
            {SRows, ObTile}, {KScale, ObTile});
        TLOAD<TLoadL2Hint::NotAllocKeep>(w, w_gm);
        TLOAD<TLoadL2Hint::NotAllocKeep>(s, s_gm);
    }
}

// Triggered immediately after Q MTE2 load inside attend_cube_single_small.
__aicore__ inline void preload_after_q(__gm__ int64_t* args) {
    const int block = get_block_idx(args);
    if (block < OaOwners) {
        preload_oa_weights(args, block);
#ifdef MK1_STRIDED_FALLBACK
    } else if (block < 32) {
        preload_ob_weights(args, block, L1_OB_W_BASE_HI);
    }
#else
    } else {
        preload_ob_weights(args, block, L1_OB_W_BASE_HI);
    }
#endif
}

__aicore__ inline void run_cube(__gm__ int64_t* args) {
    const int block = get_block_idx(args);
#ifdef MK1_STRIDED_FALLBACK
    const int workers = get_block_num(args);
#endif
    const int tokens = static_cast<int>(args[ARG_TOKENS]);
    const int active_attend = tokens * MergeParts;  // 30 for tokens=6

#ifdef MK1_STRIDED_FALLBACK
    // Stage 0: Attend (1 tile per cluster when active_attend <= workers, strided otherwise)
    //          overlapped with weight preload into [176, 440) KiB.
    if (active_attend <= workers) {
        if (block < active_attend) {
            attend_cube_single_small<MergeParts>(args);
            set_ctrl(sbitset0(get_ctrl(), pto::MAD_MODE_BIT));
        } else {
            set_ctrl(sbitset0(get_ctrl(), pto::MAD_MODE_BIT));
            preload_after_q(args);
        }
    } else {
        #pragma clang loop unroll(disable)
        for (int tile = block; tile < active_attend; tile += workers) {
            attend_cube_single_small<MergeParts>(args, tile, tile == block);
            if (tile + workers < active_attend) {
                pipe_barrier(PIPE_ALL);
                wait_intra_block(PIPE_S, FLAG_OLATENT_READY);
                set_intra_block(PIPE_S, FLAG_OA_READY);
                set_intra_block(PIPE_S, FLAG_OA_READY + 16);
            }
        }
        set_ctrl(sbitset0(get_ctrl(), pto::MAD_MODE_BIT));
        if (block >= active_attend) {
            preload_after_q(args);
        }
    }
#else
    // Stage 0: Attend on clusters 0..29 (which triggers preload_after_q into [176,440) KiB)
    //          || Idle clusters 30..31 skip Attend and preload O-B into [176, 342) KiB immediately.
    if (block < active_attend) {
        attend_cube_single_small<MergeParts>(args);
        set_ctrl(sbitset0(get_ctrl(), pto::MAD_MODE_BIT));
    } else {
        set_ctrl(sbitset0(get_ctrl(), pto::MAD_MODE_BIT));
        preload_after_q(args);
    }
#endif

    // Wait for both AIV0 (flag 1) and AIV1 (flag 17) to finish Merge + InvRoPE + OCP Quant
    wait_intra_block(PIPE_S, FLAG_MERGE_READY);
    wait_intra_block(PIPE_S, FLAG_MERGE_READY + 16);
    pto::SYNCALL<pto::SyncCoreType::AICOnly>();

    // Stage 2: O-A Cube on AIC 0..15 (264 KiB O-A weights ALREADY resident in [176,440) KiB since Attend!)
    //          || Right behind O-A acts, preload 166 KiB O-B into freed [0, 166) KiB!
    if (block < OaOwners) {
        // Ensure Attend PIPE_MTE1 reads of [0, 176) KiB and PIPE_FIX L0C reads have retired.
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);

        auto* payload = ptr_arg<F>(args, ARG_PAYLOAD);
        auto* scales = ptr_arg<S>(args, ARG_SCALES);
        TileAcc<float, M, OaTile> acc_a;
        TASSIGN(acc_a, 0);
        MxCubePipeline cube;
        cube.start();

        // Issue O-A activations FIRST into [440, 506) KiB so O-A compute starts immediately!
        for (int slot = 0; slot < 4; ++slot) {
            const int k = slot * OaChunk;
            const int act_base = L1_ACT_BASE + slot * L1_OA_ACT_STRIDE;
            MatNZ<F, M, OaChunk> a;
            MatAS<OaChunk> as;
            TASSIGN(a, act_base);
            TASSIGN(as, act_base + 16384);
            GM2D<F, M, OaChunk> a_gm(payload + k, {M, OaChunk}, {M, OGroupIn});
            GM2D<S, M, OaChunk / Group, Layout::MX_A_ZZ> as_gm(
                scales + (k / Group) * M, {M, OaChunk / Group}, {M, OGroupIn / Group});
            TLOAD(a, a_gm);
            TLOAD(as, as_gm);
            set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
        }

        // Queue O-B 166 KiB L1 preload into freed [0, 166) KiB right behind O-A activations!
        preload_ob_weights(args, block, L1_OB_W_BASE_LO);

        for (int slot = 0; slot < 4; ++slot) {
            const int act_base = L1_ACT_BASE + slot * L1_OA_ACT_STRIDE;
            const int w_base = L1_OA_W_BASE + slot * L1_OA_W_STRIDE;
            MatNZ<F, M, OaChunk> a;
            MatAS<OaChunk> as;
            MatNZ<F, OaChunk, OaTile> w;
            ProjectBS<OaTile, OaChunk> ws;
            TASSIGN(a, act_base);
            TASSIGN(as, act_base + 16384);
            TASSIGN(w, w_base);
            TASSIGN(ws, w_base + 65536);
            wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
            cube.multiply<OaTile, OaChunk, 512>(acc_a, a, as, w, ws, 0);
            cube.multiply<OaTile, OaChunk, 512>(acc_a, a, as, w, ws, 512);
        }
        cube.drain();

        // Direct Fixpipe TEXTRACT L0C -> AIV0 UB (ZERO tpush/tpop FIFO!)
        OAPanel oa_panel;
        TASSIGN(oa_panel, OA_PANEL_UB);
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        TEXTRACT<OAPanel, TileAcc<float, M, OaTile>, AccToVecMode::SingleModeVec0>(oa_panel, acc_a, 0, 0);
        set_flag(PIPE_FIX, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_FIX, PIPE_S, EVENT_ID0);
        set_intra_block(PIPE_S, FLAG_OA_READY);

        wait_intra_block(PIPE_S, FLAG_OLATENT_READY);

#ifdef MK1_STRIDED_FALLBACK
        // Strided O-A tail for allocations with fewer than 16 clusters (not taken when workers >= 16).
        #pragma clang loop unroll(disable)
        for (int panel = block + workers; panel < OaOwners; panel += workers) {
            pipe_barrier(PIPE_ALL);
            preload_oa_weights(args, panel);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
            MxCubePipeline tail_oa;
            tail_oa.start();
            for (int slot = 0; slot < 4; ++slot) {
                const int act_base = L1_ACT_BASE + slot * L1_OA_ACT_STRIDE;
                const int w_base = L1_OA_W_BASE + slot * L1_OA_W_STRIDE;
                MatNZ<F, M, OaChunk> a;
                MatAS<OaChunk> as;
                MatNZ<F, OaChunk, OaTile> w;
                ProjectBS<OaTile, OaChunk> ws;
                TASSIGN(a, act_base);
                TASSIGN(as, act_base + 16384);
                TASSIGN(w, w_base);
                TASSIGN(ws, w_base + 65536);
                tail_oa.multiply<OaTile, OaChunk, 512>(acc_a, a, as, w, ws, 0);
                tail_oa.multiply<OaTile, OaChunk, 512>(acc_a, a, as, w, ws, 512);
            }
            tail_oa.drain();
            set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
            wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
            TEXTRACT<OAPanel, TileAcc<float, M, OaTile>, AccToVecMode::SingleModeVec0>(oa_panel, acc_a, 0, 0);
            set_flag(PIPE_FIX, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_FIX, PIPE_S, EVENT_ID0);
            set_intra_block(PIPE_S, FLAG_OA_READY);
            wait_intra_block(PIPE_S, FLAG_OLATENT_READY);
        }
#endif
    }

    pto::SYNCALL<pto::SyncCoreType::AICOnly>();

    // Stage 3: O-B Cube on AICs (first panel preloaded in L1; strided tail handles allocations < 32 clusters)
#ifdef MK1_STRIDED_FALLBACK
    if (block < 32) {
#else
    {
#endif
        // Ensure O-A PIPE_MTE1 reads of [440, 506) KiB have retired before loading O-B acts into [440, 458) KiB.
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);

        const int ob_w_base = (block < OaOwners) ? L1_OB_W_BASE_LO : L1_OB_W_BASE_HI;
        auto* quant = ptr_arg<F>(args, ARG_QUANT);
        auto* scales_b = ptr_arg<S>(args, ARG_SCALES_B);
        TileAcc<float, M, ObTile> acc_b;
        TASSIGN(acc_b, 0);
        MxCubePipeline cube;
        cube.start();

        for (int slot = 0; slot < 4; ++slot) {
            const int k = slot * ObChunk;
            const int act_base = L1_ACT_BASE + slot * L1_OB_ACT_STRIDE;
            MatNZ<F, M, ObChunk> a;
            MatAS<ObChunk> as;
            TASSIGN(a, act_base);
            TASSIGN(as, act_base + 4096);
            GM2D<F, M, ObChunk> a_gm(quant + k, {M, ObChunk}, {M, OWidth});
            GM2D<S, M, ObChunk / Group, Layout::MX_A_ZZ> as_gm(
                scales_b + (k / Group) * M, {M, ObChunk / Group}, {M, OWidth / Group});
            TLOAD(a, a_gm);
            TLOAD(as, as_gm);
            set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
        }

#ifdef MK1_STRIDED_FALLBACK
        const int active_rows = static_cast<int>(args[ARG_ACTIVE_ROWS]);
        const int64_t wire_row = args[ARG_WIRE_ROW];
        auto* wire_base = ptr_arg<bfloat16_t>(args, ARG_MESH_WINDOW) + wire_row * OHidden;
#endif

        for (int slot = 0; slot < 4; ++slot) {
            const int act_base = L1_ACT_BASE + slot * L1_OB_ACT_STRIDE;
            const int w_base = ob_w_base + slot * L1_OB_W_STRIDE;
            MatNZ<F, M, ObChunk> a;
            MatAS<ObChunk> as;
            MatNZ<F, ObChunk, ObTile> w;
            ProjectBS<ObTile, ObChunk> ws;
            TASSIGN(a, act_base);
            TASSIGN(as, act_base + 4096);
            TASSIGN(w, w_base);
            TASSIGN(ws, w_base + 40960);
            wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
            cube.multiply<ObTile, ObChunk, 128>(acc_b, a, as, w, ws, 0);
            cube.multiply<ObTile, ObChunk, 128>(acc_b, a, as, w, ws, 128);
        }
        cube.drain();

#ifndef MK1_STRIDED_FALLBACK
        const int active_rows = static_cast<int>(args[ARG_ACTIVE_ROWS]);
#endif
        if (active_rows > 0) {
#ifdef MK1_STRIDED_FALLBACK
            auto* wire = wire_base + block * ObTile;
#else
            const int64_t wire_row = args[ARG_WIRE_ROW];
            auto* wire = ptr_arg<bfloat16_t>(args, ARG_MESH_WINDOW) + wire_row * OHidden + block * ObTile;
#endif
            Tile<TileType::Acc, float, M, ObTile, BLayout::ColMajor, DYNAMIC, ObTile, SLayout::RowMajor, 1024> acc_out(
                active_rows);
            TASSIGN(acc_out, 0);
            GlobalTensor<bfloat16_t, TileShape2D<bfloat16_t, DYNAMIC, ObTile>,
                         BaseShape2D<bfloat16_t, DYNAMIC, OHidden>> dst(
                wire, TileShape2D<bfloat16_t, DYNAMIC, ObTile>(active_rows, ObTile),
                BaseShape2D<bfloat16_t, DYNAMIC, OHidden>(active_rows, OHidden));
            set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
            wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
            TSTORE(dst, acc_out);
            set_flag(PIPE_FIX, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_FIX, PIPE_S, EVENT_ID0);
            dsb(DSB_DDR);
        }

#ifdef MK1_STRIDED_FALLBACK
        // Strided tail for allocations with fewer than 32 clusters (not taken on 32-cluster launches).
        #pragma clang loop unroll(disable)
        for (int panel = block + workers; panel < 32; panel += workers) {
            pipe_barrier(PIPE_ALL);
            preload_ob_weights(args, panel, ob_w_base);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
            MxCubePipeline tail_cube;
            tail_cube.start();
            for (int slot = 0; slot < 4; ++slot) {
                const int act_base = L1_ACT_BASE + slot * L1_OB_ACT_STRIDE;
                const int w_base = ob_w_base + slot * L1_OB_W_STRIDE;
                MatNZ<F, M, ObChunk> a;
                MatAS<ObChunk> as;
                MatNZ<F, ObChunk, ObTile> w;
                ProjectBS<ObTile, ObChunk> ws;
                TASSIGN(a, act_base);
                TASSIGN(as, act_base + 4096);
                TASSIGN(w, w_base);
                TASSIGN(ws, w_base + 40960);
                tail_cube.multiply<ObTile, ObChunk, 128>(acc_b, a, as, w, ws, 0);
                tail_cube.multiply<ObTile, ObChunk, 128>(acc_b, a, as, w, ws, 128);
            }
            tail_cube.drain();
            if (active_rows > 0) {
                auto* wire = wire_base + panel * ObTile;
                Tile<TileType::Acc, float, M, ObTile, BLayout::ColMajor, DYNAMIC, ObTile, SLayout::RowMajor, 1024>
                    acc_out(active_rows);
                TASSIGN(acc_out, 0);
                GlobalTensor<bfloat16_t, TileShape2D<bfloat16_t, DYNAMIC, ObTile>,
                             BaseShape2D<bfloat16_t, DYNAMIC, OHidden>> dst(
                    wire, TileShape2D<bfloat16_t, DYNAMIC, ObTile>(active_rows, ObTile),
                    BaseShape2D<bfloat16_t, DYNAMIC, OHidden>(active_rows, OHidden));
                set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
                wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
                TSTORE(dst, acc_out);
                set_flag(PIPE_FIX, PIPE_S, EVENT_ID0);
                wait_flag(PIPE_FIX, PIPE_S, EVENT_ID0);
                dsb(DSB_DDR);
            }
        }
#endif
    }
    pipe_barrier(PIPE_ALL);
}

#endif  // __DAV_CUBE__

// ---------------------------------------------------------------------------
// VECTOR (AIV0 + AIV1) PATH
// ---------------------------------------------------------------------------
#if defined(__DAV_VEC__) && !defined(__CPU_SIM)

using SinkBuf = Tile<TileType::Vec, float, 1, LocalH>;
using StatBuf = Tile<TileType::Vec, float, MergeMaxParts, LocalH>;
using NumBuf = Tile<TileType::Vec, float, MergeMaxParts, MergeStripCols>;
using RopeBuf = Tile<TileType::Vec, float, M, RopePairs>;
using MergeWinBuf = Tile<TileType::Vec, bfloat16_t, M, MergeStripCols, BLayout::RowMajor, M, MergeStripCols, SLayout::NoneBox, 512>;
using TqDstBuf = Tile<TileType::Vec, int8_t, M, MergeStripCols, BLayout::RowMajor, M, MergeStripCols, SLayout::NoneBox, 512>;
using TqExpBuf = Tile<TileType::Vec, uint8_t, 1, 32, BLayout::RowMajor, 1, 32, SLayout::NoneBox, 32>;
using WScratchBuf = Tile<TileType::Vec, float, 1, MergeParts * M>;

// 100% bit-exact fused Merge + InvRoPE (strip==7) producing [16, 64] BF16 window (matching o_proj_tp.py:242-369!)
__tf__ __aicore__ inline void merge_invrope_64(
    MergeWinBuf::TileDType __out__ window_arg,
    WScratchBuf::TileDType __out__ wscratch_arg,
    SinkBuf::TileDType __in__ sink_arg,
    StatBuf::TileDType __in__ maxima_arg,
    StatBuf::TileDType __in__ sums_arg,
    NumBuf::TileDType __in__ num_arg,
    RopeBuf::TileDType __in__ cos_arg,
    RopeBuf::TileDType __in__ sin_arg,
    uint16_t num_tokens,
    uint16_t head_in_8,
    bool is_rope)
{
    auto* window = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(window_arg);
    auto* wscratch = (__ubuf__ float*)__cce_get_tile_ptr(wscratch_arg);
    auto* sink_ptr = (__ubuf__ float*)__cce_get_tile_ptr(sink_arg);
    auto* m_ptr = (__ubuf__ float*)__cce_get_tile_ptr(maxima_arg);
    auto* l_ptr = (__ubuf__ float*)__cce_get_tile_ptr(sums_arg);
    auto* num_ptr = (__ubuf__ float*)__cce_get_tile_ptr(num_arg);
    auto* cos_ptr = (__ubuf__ float*)__cce_get_tile_ptr(cos_arg);
    auto* sin_ptr = (__ubuf__ float*)__cce_get_tile_ptr(sin_arg);

    __VEC_SCOPE__ {
        const MaskReg full = pset_b32(PAT_ALL);
        const MaskReg lower = pset_b32(PAT_VL32);
        uint32_t mask_size = num_tokens;
        const MaskReg token_mask = plt_b32(mask_size, POST_UPDATE);

        RegTensor<uint32_t> lane, times32, times8, offsets;
        vci((RegTensor<int32_t>&)lane, (int32_t)0, INC_ORDER);
        vshls(times32, lane, (uint32_t)5, full, MODE_ZEROING);
        vshls(times8, lane, (uint32_t)3, full, MODE_ZEROING);
        vadd(offsets, times32, times8, full, MODE_ZEROING);

        RegTensor<float> sink_v, zero_f, peak;
        vlds(sink_v, sink_ptr, head_in_8, BRC_B32);
        vbr(zero_f, 0.0f);
        vmax(peak, sink_v, sink_v, full, MODE_ZEROING);
        RegTensor<float> maxima[MergeParts], sums[MergeParts], alpha[MergeParts];
        MaskReg nonempty[MergeParts];

        #pragma unroll
        for (uint16_t part = 0; part < MergeParts; ++part) {
            RegTensor<uint32_t> index;
            vadds(index, offsets, static_cast<uint32_t>(part * LocalH + head_in_8), token_mask, MODE_ZEROING);
            RegTensor<float> local_max;
            vgather2(local_max, m_ptr, index, token_mask);
            vgather2(sums[part], l_ptr, index, token_mask);
            vcmps_gt(nonempty[part], sums[part], 0.0f, token_mask);
            vsel(maxima[part], local_max, sink_v, nonempty[part]);
            vmax(peak, peak, maxima[part], token_mask, MODE_ZEROING);
        }

        RegTensor<float> den;
        vbr(den, 0.0f);
        #pragma unroll
        for (uint16_t part = 0; part < MergeParts; ++part) {
            RegTensor<float> diff, valid_alpha, scaled;
            vsub(diff, maxima[part], peak, token_mask, MODE_ZEROING);
            vexp(valid_alpha, diff, token_mask, MODE_ZEROING);
            vsel(alpha[part], valid_alpha, zero_f, nonempty[part]);
            vmul(scaled, sums[part], alpha[part], token_mask, MODE_ZEROING);
            vadd(den, den, scaled, token_mask, MODE_ZEROING);
        }
        RegTensor<float> sink_diff, sink_mass;
        vsub(sink_diff, sink_v, peak, token_mask, MODE_ZEROING);
        vexp(sink_mass, sink_diff, token_mask, MODE_ZEROING);
        vadd(den, den, sink_mass, token_mask, MODE_ZEROING);
        #pragma unroll
        for (uint16_t part = 0; part < MergeParts; ++part) {
            RegTensor<float> weights;
            vdiv(weights, alpha[part], den, token_mask, MODE_ZEROING);
            vsts(weights, wscratch, static_cast<uint32_t>(part) * M, NORM_B32, token_mask);
        }
        mem_bar(VST_VLD);

        constexpr uint16_t kParts = static_cast<uint16_t>(MergeParts);
        constexpr uint16_t kM = static_cast<uint16_t>(M);
        for (uint16_t t = 0; t < num_tokens; ++t) {
            const uint32_t slot = static_cast<uint32_t>(t) * MergeParts;
            // Exact o_proj_tp.py:361-368: mul then add per part p0..4 (NO FMA!)
            RegTensor<float> acc;
            vbr(acc, 0.0f);
            for (uint16_t part = 0; part < kParts; ++part) {
                RegTensor<float> w_p, num_p, contrib;
                vlds(w_p, wscratch, static_cast<uint32_t>(part) * M + t, BRC_B32);
                vlds(num_p, num_ptr, (slot + static_cast<uint32_t>(part)) * MergeStripCols, NORM);
                vmul(contrib, num_p, w_p, full, MODE_ZEROING);
                vadd(acc, acc, contrib, full, MODE_ZEROING);
            }
            RegTensor<bfloat16_t> bf;
            vcvt(bf, acc, full, ROUND_R, RS_DISABLE, PART_EVEN);

            // Exact inverse RoPE on strip == 7 (o_proj_tp.py:242-254)
            if (is_rope) {
                vcvt(acc, bf, full, PART_EVEN);
                RegTensor<float> cosv, sinv, neg_sin, even, odd, a, b, real, imag, unused;
                vlds(cosv, cos_ptr, static_cast<uint32_t>(t) * RopePairs, NORM);
                vlds(sinv, sin_ptr, static_cast<uint32_t>(t) * RopePairs, NORM);
                vmuls(neg_sin, sinv, -1.0f, lower, MODE_ZEROING);
                vdintlv(even, odd, acc, acc);
                vmul(a, even, cosv, lower, MODE_ZEROING);
                vmul(b, odd, neg_sin, lower, MODE_ZEROING);
                vsub(real, a, b, lower);
                vmul(a, even, neg_sin, lower, MODE_ZEROING);
                vmul(b, odd, cosv, lower, MODE_ZEROING);
                vadd(imag, a, b, lower);
                vintlv(acc, unused, real, imag);
                vcvt(bf, acc, full, ROUND_R, RS_DISABLE, PART_EVEN);
            }
            vsts(bf, window, static_cast<uint32_t>(t) * MergeStripCols, PK_B32, full);
        }

        // Zero-fill padded rows num_tokens..15 (exact match to T_PAD=16 zero-initialized window!)
        RegTensor<bfloat16_t> zbf;
        vcvt(zbf, zero_f, full, ROUND_R, RS_DISABLE, PART_EVEN);
        for (uint16_t t = num_tokens; t < kM; ++t) {
            vsts(zbf, window, static_cast<uint32_t>(t) * MergeStripCols, PK_B32, full);
        }
        mem_bar(VST_VLD);
    }
}

// Exact bit-exact replica of o_proj_tp.py:291-308: clear magnitude bits where TQUANT scale code == 0!
__tf__ __aicore__ inline void zero_scale_sign_mask(
    TqDstBuf::TileDType payload_arg,
    TqExpBuf::TileDType __in__ exp_arg,
    uint16_t num_tokens)
{
    auto* words = (__ubuf__ uint32_t*)__cce_get_tile_ptr(payload_arg);
    auto* exp_words = (__ubuf__ uint32_t*)__cce_get_tile_ptr(exp_arg);
    __VEC_SCOPE__ {
        const MaskReg full = pset_b32(PAT_ALL);
        const MaskReg lower = pset_b32(PAT_VL32);
        RegTensor<uint32_t> lane, grp, bit_shift, three_v, ff_v, keep, sign;
        vci((RegTensor<int32_t>&)lane, (int32_t)0, INC_ORDER);
        vbr(three_v, (uint32_t)3u);
        vbr(ff_v, (uint32_t)0xFFu);
        vshrs(grp, lane, (uint32_t)3, full, MODE_ZEROING);          // 0..7
        vand(bit_shift, grp, three_v, full, MODE_ZEROING);          // 0..3
        vshls(bit_shift, bit_shift, (uint32_t)3, full, MODE_ZEROING);  // 0,8,16,24
        vbr(keep, (uint32_t)0xFFFFFFFFu);
        vbr(sign, (uint32_t)0x80808080u);

        const uint16_t blocks = static_cast<uint16_t>((static_cast<uint32_t>(num_tokens) * MergeStripCols + 255u) / 256u);
        mem_bar(VST_VLD);
        for (uint16_t b = 0; b < blocks; ++b) {
            RegTensor<uint32_t> w0, w1, w, e, wmask, val;
            vlds(w0, exp_words, static_cast<uint32_t>(b) * 2u, BRC_B32);
            vlds(w1, exp_words, static_cast<uint32_t>(b) * 2u + 1u, BRC_B32);
            vsel(w, w0, w1, lower);
            vshr(e, w, (RegTensor<int32_t>&)bit_shift, full, MODE_ZEROING);
            vand(e, e, ff_v, full, MODE_ZEROING);
            MaskReg nz;
            vcmps_ne(nz, e, (uint32_t)0u, full);
            vsel(wmask, keep, sign, nz);
            vlds(val, words, static_cast<uint32_t>(b) * 64u, NORM);
            vand(val, val, wmask, full, MODE_ZEROING);
            vsts(val, words, static_cast<uint32_t>(b) * 64u, NORM_B32, full);
        }
        mem_bar(VST_VLD);
    }
}

__aicore__ inline void run_vec(__gm__ int64_t* args) {
    const int block = get_block_idx(args);
#ifdef MK1_STRIDED_FALLBACK
    const int workers = get_block_num(args);
#endif
    const int lane = get_sub_block_id(args);
    const int tokens = static_cast<int>(args[ARG_TOKENS]);
    const int active_attend = tokens * MergeParts;  // 30 for tokens=6

#ifdef MK1_STRIDED_FALLBACK
    // Stage 0: Single-slot Attend (1 tile per cluster when active_attend <= workers, strided otherwise)
    if (active_attend <= workers) {
        if (block < active_attend) {
            attend_vector_single_small<MergeParts>(args);
            if (lane == 0) {
                dsb(DSB_DDR);
            }
        }
    } else {
        #pragma clang loop unroll(disable)
        for (int tile = block; tile < active_attend; tile += workers) {
            attend_vector_single_small<MergeParts>(args, tile);
            if (tile + workers < active_attend) {
                pipe_barrier(PIPE_ALL);
                if (lane == 0) {
                    dsb(DSB_DDR);
                    set_intra_block(PIPE_S, FLAG_OLATENT_READY);
                }
                wait_intra_block(PIPE_S, FLAG_OA_READY);
            }
        }
        if (lane == 0) {
            dsb(DSB_DDR);
        }
    }
#else
    // Stage 0: Single-slot Attend on clusters 0..29 (uses single-slot L1 [0, 176) KiB).
    if (block < active_attend) {
        attend_vector_single_small<MergeParts>(args);
        if (lane == 0) {
            dsb(DSB_DDR);
        }
    }
#endif

    // AIV-only SYNCALL (no Cube stall) so all 30 attention partials are visible to all 64 AIVs.
    pto::SYNCALL<pto::SyncCoreType::AIVOnly>();

    set_mask_norm();
    set_vector_mask(-1, -1);
#if defined(PTO_NPU_ARCH_A5)
    set_ctrl(sbitset1(get_ctrl(), 60));
#endif

    // Stage 1: Fused Merge + InvRoPE + OCP MXFP8 Quant (1 iter on 32 clusters, strided on < 32 clusters)
#ifdef MK1_STRIDED_FALLBACK
    #pragma clang loop unroll(disable)
    for (int worker = 2 * block + lane; worker < 64; worker += 2 * workers) {
#else
    {
        const int worker = 2 * block + lane;  // 0..63
#endif
        const int head = worker / 8;          // 0..7
        const int strip = worker % 8;         // 0..7
        const int col0 = strip * MergeStripCols;
        const bool is_rope = (strip == 7);
        const int valid_parts = tokens * MergeParts;  // 30

        SinkBuf sink_ub;
        StatBuf m_ub, l_ub;
        NumBuf num_ub;
        RopeBuf cos_ub, sin_ub;
        MergeWinBuf window_ub;
        WScratchBuf wscratch_ub;
        TASSIGN(sink_ub, 0);          // [0..32)
        TASSIGN(m_ub, 512);           // [512..3072)
        TASSIGN(l_ub, 3072);          // [3072..5632)
        TASSIGN(num_ub, 6144);        // [6144..26624)
        TASSIGN(cos_ub, 28672);       // [28672..30720)
        TASSIGN(sin_ub, 31232);       // [31232..33280)
        TASSIGN(window_ub, 34816);    // [34816..36864)  2048 B BF16 [16, 64]
        TASSIGN(wscratch_ub, 37376);  // [37376..37696)  5 parts * 16 FP32

        if (tokens > 0) {
            auto* partials = ptr_arg<float>(args, ARG_PARTIALS);
            auto* sink_gm_ptr = ptr_arg<float>(args, ARG_SINK);

            GlobalTensor<float, TileShape2D<float, 1, LocalH>, BaseShape2D<float, 1, LocalH>> sink_gm(
                sink_gm_ptr, TileShape2D<float, 1, LocalH>(), BaseShape2D<float, 1, LocalH>());
            TLOAD(sink_ub, sink_gm);

            using StatLoad = Tile<TileType::Vec, float, MergeMaxParts, LocalH,
                                  BLayout::RowMajor, DYNAMIC, LocalH>;
            using NumLoad = Tile<TileType::Vec, float, MergeMaxParts, MergeStripCols,
                                 BLayout::RowMajor, DYNAMIC, MergeStripCols>;
            StatLoad m_ld(valid_parts), l_ld(valid_parts);
            NumLoad num_ld(valid_parts);
            TASSIGN(m_ld, 512);
            TASSIGN(l_ld, 3072);
            TASSIGN(num_ld, 6144);

            using StatShape = TileShape2D<float, DYNAMIC, LocalH>;
            using NumShape = TileShape2D<float, DYNAMIC, MergeStripCols>;
            using PartStride = pto::Stride<1, 1, 1, PartialStride, 1>;
            GlobalTensor<float, StatShape, PartStride> m_gm(
                partials + StatOffset, StatShape(valid_parts, LocalH), PartStride());
            GlobalTensor<float, StatShape, PartStride> l_gm(
                partials + StatOffset + 64, StatShape(valid_parts, LocalH), PartStride());
            GlobalTensor<float, NumShape, PartStride> num_gm(
                partials + head * HeadDim + col0, NumShape(valid_parts, MergeStripCols), PartStride());
            TLOAD(m_ld, m_gm);
            TLOAD(l_ld, l_gm);
            TLOAD(num_ld, num_gm);

            if (is_rope) {
                using RopeLoad = Tile<TileType::Vec, float, M, RopePairs, BLayout::RowMajor, DYNAMIC, RopePairs>;
                RopeLoad cos_ld(tokens), sin_ld(tokens);
                TASSIGN(cos_ld, 28672);
                TASSIGN(sin_ld, 31232);
                GlobalTensor<float, TileShape2D<float, DYNAMIC, RopePairs>,
                             BaseShape2D<float, DYNAMIC, RopePairs>> cos_gm(
                    ptr_arg<float>(args, ARG_COSINE),
                    TileShape2D<float, DYNAMIC, RopePairs>(tokens, RopePairs),
                    BaseShape2D<float, DYNAMIC, RopePairs>(tokens, RopePairs));
                GlobalTensor<float, TileShape2D<float, DYNAMIC, RopePairs>,
                             BaseShape2D<float, DYNAMIC, RopePairs>> sin_gm(
                    ptr_arg<float>(args, ARG_SINE),
                    TileShape2D<float, DYNAMIC, RopePairs>(tokens, RopePairs),
                    BaseShape2D<float, DYNAMIC, RopePairs>(tokens, RopePairs));
                TLOAD(cos_ld, cos_gm);
                TLOAD(sin_ld, sin_gm);
            }
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        }

        merge_invrope_64(
            window_ub.data(), wscratch_ub.data(),
            sink_ub.data(), m_ub.data(), l_ub.data(), num_ub.data(),
            cos_ub.data(), sin_ub.data(),
            static_cast<uint16_t>(tokens), static_cast<uint16_t>(head), is_rope);

        // Exact o_proj_tp.py:278-308 hardware OCP TQUANT + TMOV x2zz + zero-scale sign mask!
        Tile<TileType::Vec, bfloat16_t, 1, 128, BLayout::RowMajor, 1, 32, SLayout::NoneBox, 512> tq_max;
        TASSIGN(tq_max, 37888);       // [37888..38144)
        Tile<TileType::Vec, bfloat16_t, 1, 128, BLayout::RowMajor, 1, 32, SLayout::NoneBox, 512> tq_scaling;
        TASSIGN(tq_scaling, 38400);   // [38400..38656)
        TqDstBuf tq_dst;
        TASSIGN(tq_dst, 38912);       // [38912..39936)  1024 B
        TqExpBuf tq_exp;
        TASSIGN(tq_exp, 40448);       // [40448..40480)  32 B
        Tile<TileType::Vec, uint8_t, 1, 96, BLayout::RowMajor, 1, 96, SLayout::NoneBox, 512> x2zz_tmp;
        TASSIGN(x2zz_tmp, 40960);     // [40960..41056)
        Tile<TileType::Vec, uint8_t, M, 2, BLayout::RowMajor, M, 2, SLayout::RowMajor, 32> exp_zz;
        TASSIGN(exp_zz, 41472);       // [41472..41504)  32 B

        TQUANT<1, pto::MxQuantAlg::OcpMxFp8E4M3>(tq_dst, window_ub, &tq_exp, &tq_max, &tq_scaling);
        TMOV(exp_zz, tq_exp, x2zz_tmp);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        if (tokens > 0) {
            zero_scale_sign_mask(tq_dst.data(), tq_exp.data(), static_cast<uint16_t>(tokens));
        }
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);

        Tile<TileType::Vec, S, 1, 32, BLayout::RowMajor, 1, 32, SLayout::NoneBox, 512> s_out;
        TASSIGN(s_out, 41472);
        GlobalTensor<S, TileShape2D<S, 1, 32>, BaseShape2D<S, 1, 2048>> scales_gm(
            ptr_arg<S>(args, ARG_SCALES) + head * 256 + strip * 32,
            TileShape2D<S, 1, 32>(), BaseShape2D<S, 1, 2048>());
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        TSTORE(scales_gm, s_out);

        Tile<TileType::Vec, F, M, MergeStripCols, BLayout::RowMajor, M, MergeStripCols, SLayout::NoneBox, 512> p_out;
        TASSIGN(p_out, 38912);
        GlobalTensor<F, TileShape2D<F, M, MergeStripCols>, BaseShape2D<F, M, OGroupIn>> payload_gm(
            ptr_arg<F>(args, ARG_PAYLOAD) + head * HeadDim + col0,
            TileShape2D<F, M, MergeStripCols>(), BaseShape2D<F, M, OGroupIn>());
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        TSTORE(payload_gm, p_out);

        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
#ifdef MK1_STRIDED_FALLBACK
        if (worker + 2 * workers < 64) {
            pipe_barrier(PIPE_ALL);
        }
    }
    dsb(DSB_DDR);
    set_intra_block(PIPE_S, FLAG_MERGE_READY);
#else
        dsb(DSB_DDR);
        set_intra_block(PIPE_S, FLAG_MERGE_READY);
    }
#endif

    // Stage 2: AIV0 quantize O-A [16, 64] BF16 delivered directly to UB by AIC Fixpipe TEXTRACT!
    if (lane == 0 && block < OaOwners) {
#ifdef MK1_STRIDED_FALLBACK
        #pragma clang loop unroll(disable)
        for (int panel = block; panel < OaOwners; panel += workers) {
#else
        const int panel = block;
        {
#endif
            wait_intra_block(PIPE_V, FLAG_OA_READY);

            Tile<TileType::Vec, bfloat16_t, M, OaTile, BLayout::RowMajor, M, OaTile, SLayout::NoneBox, 512> oa_in;
            TASSIGN(oa_in, OA_PANEL_UB);  // [65536..67584)
            Tile<TileType::Vec, bfloat16_t, 1, 32, BLayout::RowMajor, 1, 32, SLayout::NoneBox, 512> tq_max;
            TASSIGN(tq_max, 68096);
            Tile<TileType::Vec, bfloat16_t, 1, 128, BLayout::RowMajor, 1, 32, SLayout::NoneBox, 512> tq_scaling;
            TASSIGN(tq_scaling, 68608);
            Tile<TileType::Vec, int8_t, M, OaTile, BLayout::RowMajor, M, OaTile, SLayout::NoneBox, 512> tq_dst;
            TASSIGN(tq_dst, 69120);       // [69120..70144)
            Tile<TileType::Vec, uint8_t, 1, 32, BLayout::RowMajor, 1, 32, SLayout::NoneBox, 32> tq_exp;
            TASSIGN(tq_exp, 70656);
            Tile<TileType::Vec, uint8_t, 1, 96, BLayout::RowMajor, 1, 96, SLayout::NoneBox, 512> x2zz_tmp;
            TASSIGN(x2zz_tmp, 71168);
            Tile<TileType::Vec, uint8_t, M, 2, BLayout::RowMajor, M, 2, SLayout::RowMajor, 32> exp_zz;
            TASSIGN(exp_zz, 71680);

            TQUANT<1, pto::MxQuantAlg::OcpMxFp8E4M3>(tq_dst, oa_in, &tq_exp, &tq_max, &tq_scaling);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
            TMOV(exp_zz, tq_exp, x2zz_tmp);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);

            Tile<TileType::Vec, F, M, OaTile, BLayout::RowMajor, M, OaTile, SLayout::NoneBox, 512> q_out;
            TASSIGN(q_out, 69120);
            GlobalTensor<F, TileShape2D<F, M, OaTile>, BaseShape2D<F, M, OWidth>> q_gm(
                ptr_arg<F>(args, ARG_QUANT) + panel * OaTile,
                TileShape2D<F, M, OaTile>(), BaseShape2D<F, M, OWidth>());
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
            TSTORE(q_gm, q_out);

            Tile<TileType::Vec, S, 1, 32, BLayout::RowMajor, 1, 32, SLayout::NoneBox, 512> sb_out;
            TASSIGN(sb_out, 71680);
            GlobalTensor<S, TileShape2D<S, 1, 32>, BaseShape2D<S, 1, 512>> sb_gm(
                ptr_arg<S>(args, ARG_SCALES_B) + panel * 32,
                TileShape2D<S, 1, 32>(), BaseShape2D<S, 1, 512>());
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
            TSTORE(sb_gm, sb_out);

            set_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
            wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
            dsb(DSB_DDR);
            set_intra_block(PIPE_S, FLAG_OLATENT_READY);
#ifdef MK1_STRIDED_FALLBACK
            if (panel + workers < OaOwners) {
                pipe_barrier(PIPE_ALL);
            }
#endif
        }
    }
}

#endif  // __DAV_VEC__

}  // namespace mk1_back_fused

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
#if !defined(__CPU_SIM) && !defined(__COSTMODEL)
    set_atomic_none();
#endif
#if defined(__DAV_CUBE__) && !defined(__CPU_SIM) && !defined(__COSTMODEL)
    set_ctrl(sbitset0(get_ctrl(), pto::MAD_MODE_BIT));
    mk1_back_fused::run_cube(args);
#endif
#if defined(__DAV_VEC__) && !defined(__CPU_SIM) && !defined(__COSTMODEL)
#if defined(PTO_NPU_ARCH_A5)
    set_ctrl(sbitset1(get_ctrl(), 60));
#endif
    mk1_back_fused::run_vec(args);
    pipe_barrier(PIPE_ALL);
#if defined(PTO_NPU_ARCH_A5)
    set_ctrl(sbitset1(get_ctrl(), 60));
#endif
#endif
}
