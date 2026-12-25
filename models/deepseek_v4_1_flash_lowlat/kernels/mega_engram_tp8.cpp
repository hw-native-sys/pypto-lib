// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// Split pure-unit TP8 device Engram kernels (zero SYNCALL, zero sync_start blocking on prep/proj/pub):
//   Pure AIC (32 Cubes): BW-balanced K=512 4-slot ring projection from PREP_WS -> LOCAL_KV.
//   Pure AIV (mode 0, 24 AIVs): pipelined remote lookup + restore + MXFP8 quantize -> PREP_WS.
//   Pure AIV (mode 1,  7 AIVs): double-buffered LOCAL_KV publish -> peers' WINDOW + AtomicAdd SIGNAL.
//   Pure AIV (mode 2, 64 AIVs): per-shard TWAIT + direct WINDOW/LOCAL_KV gate/apply -> X_HC (zero kv copy).
//   Pure AIV (mode 3, 64 AIVs, sync_start): fused prior MoE one-hop mesh + HC-post + Engram gate/apply -> X_HC.
//   Mode 4: publish the second slot from the gate after the initial mesh exchange.
//   Mode 5 (mixed): first gate (dual AIV) overlapped with second projection (AIC).
//   Mode 6 (mixed): target embedding exchange overlapped with both Engram lookups & first projection.
#include "mega_sync.hpp"
#include "mega_reuse_qkv_vf.hpp"
#include <cstdint>
#include <pto/pto-inst.hpp>
#include "tensor.h"
#include "intrinsic.h"

using namespace pto;

namespace {
constexpr int D = 5120;
constexpr int HC_MULT = 4;
constexpr int N_HASH_COLS = 24;
constexpr int HEAD_DIM = 256;
constexpr int ENGRAM_K = N_HASH_COLS * HEAD_DIM; // 6144
constexpr int KV_OUT_LOCAL = 3200;               // 25600 / 8
constexpr int T_PAD = 16;
constexpr int TP_SIZE = 8;

constexpr int aligned(int bytes) { return (bytes + 511) & ~511; }
enum PrepField {
    PAYLOAD = 0,                             // [16, 6144] FP8 = 98304 B
    Q_SCALES = PAYLOAD + T_PAD * ENGRAM_K    // [16, 192] MX_A_ZZ = 3072 B
};
constexpr int PREP_WS_BYTES = aligned(Q_SCALES + T_PAD * (ENGRAM_K / 32));
static_assert(PAYLOAD == 0 && Q_SCALES == 98304 && PREP_WS_BYTES == 101376);

using Args = __gm__ int64_t*;
using BF = bfloat16_t;
using F8 = float8_e4m3_t;
using E8 = float8_e8m0_t;

enum EntryArg {
    E_HASH_IDS = 0, E_TABLE, E_SCALES, E_WKV, E_SWKV, E_TOKEN_IDS, E_EMBEDDING,
    E_KV_WINDOW, E_KV_SIGNAL, E_MESH_WINDOW, E_MESH_SIGNAL, E_HIDDEN, E_PRE_MIX, E_SCRATCH,
    E_FIRST_PREP, E_SECOND_PREP, E_LOCAL_KV,
    E_TABLE_CTX, E_SCALES_CTX, E_KV_CTX, E_KV_SIG_CTX, E_MESH_CTX, E_MESH_SIG_CTX,
    E_RANK, E_SHARD_ROWS, E_MODE, E_TOKENS, E_VOCAB_PER_RANK
};
static_assert(E_MODE == 25 && E_TOKENS == 26 && E_VOCAB_PER_RANK == 27);

template <class T>
__aicore__ inline __gm__ T* raw_data(Args args, int arg) {
    auto tensor = reinterpret_cast<__gm__ Tensor*>(args[arg]);
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

__aicore__ inline int64_t raw_row_stride(Args args, int arg) {
    return reinterpret_cast<__gm__ Tensor*>(args[arg])->strides[0];
}

template <class T, int R, int C, int Pitch = C>
using ND = GlobalTensor<T, Shape<1, 1, 1, R, C>, pto::Stride<R * Pitch, R * Pitch, R * Pitch, Pitch, 1>>;

#if defined(__DAV_CUBE__)
enum CubeArg {
    C_PREP_WS = 0,
    C_WKV = 1,
    C_SWKV = 2,
    C_LOCAL_KV = 13,
    C_MODE = 25
};
static_assert(C_PREP_WS == 0 && C_WKV == 1 && C_SWKV == 2 && C_LOCAL_KV == 13 && C_MODE == 25);

template <int R, int C, Layout L>
using Scale = GlobalTensor<E8, TileShape2D<E8, R, C, L>, BaseShape2D<E8, R, C, L>, L>;
template <int R, int C> using Mat = Tile<TileType::Mat, F8, R, C, BLayout::ColMajor, R, C, SLayout::RowMajor, 512>;
template <int K>
using ScaleA = Tile<TileType::Mat, E8, 16, K / 32, BLayout::RowMajor, 16, K / 32, SLayout::RowMajor, 32>;
template <int K, int N>
using ScaleB = Tile<TileType::Mat, E8, K / 32, N, BLayout::ColMajor, K / 32, N, SLayout::ColMajor, 32>;
template <int N> using Acc = Tile<TileType::Acc, float, 16, N, BLayout::ColMajor, 16, N, SLayout::RowMajor, 1024>;

// L1 layout (512 KiB):
//   [0, 98304)         : A_L1 [16, 6144] FP8 (96 KiB)
//   [98304, 101376)    : SA_L1 [16, 192] MX_A_ZZ (3 KiB)
//   [102400, 126976)   : SB_L1 [192, NT] MX_B_NN (<= 24 KiB)
//   [131072, 393216)   : 4-slot W_RING of [512, NT] FP8 (<= 4 * 64 KiB = 256 KiB)
constexpr int A_L1_BASE = 0;
constexpr int SA_L1_BASE = A_L1_BASE + T_PAD * ENGRAM_K;
constexpr int SB_L1_BASE = 102400;
constexpr int W_RING_BASE = 131072;
constexpr int W_SLOT_BYTES = 65536;
constexpr int KT = 512;
constexpr int INNER_K = 256;
constexpr int K_STEPS = ENGRAM_K / KT; // 12
constexpr int RING_SLOTS = 4;
static_assert(SA_L1_BASE + T_PAD * (ENGRAM_K / 32) <= SB_L1_BASE);
static_assert(SB_L1_BASE + (ENGRAM_K / 32) * 128 <= W_RING_BASE);
static_assert(W_RING_BASE + RING_SLOTS * W_SLOT_BYTES <= 512 * 1024);

template <int NT>
__aicore__ __attribute__((noinline)) void project_panel_k512(__gm__ F8* a_gm, __gm__ E8* sa_gm, __gm__ F8* w_gm,
                                                             __gm__ E8* sw_gm, __gm__ BF* dst_gm, int col,
                                                             bool wait_entry) {
    constexpr int A_BYTES = T_PAD * INNER_K; // 4096
    constexpr int B_BYTES = INNER_K * NT;    // 16384 / 24576 / 32768
    static_assert(2 * A_BYTES <= 65536 && 2 * B_BYTES <= 65536);
    static_assert(2 * (A_BYTES / 16) <= 4096 && 2 * (B_BYTES / 16) <= 4096);

    Mat<T_PAD, ENGRAM_K> a_l1;
    ScaleA<ENGRAM_K> sa_l1;
    ScaleB<ENGRAM_K, NT> sb_l1;
    TASSIGN(a_l1, A_L1_BASE);
    TASSIGN(sa_l1, SA_L1_BASE);
    TASSIGN(sb_l1, SB_L1_BASE);
    ND<F8, T_PAD, ENGRAM_K> a_src(a_gm);
    Scale<T_PAD, ENGRAM_K / 32, Layout::MX_A_ZZ> sa_src(sa_gm);
    Scale<ENGRAM_K / 32, NT, Layout::MX_B_NN> sb_src(sw_gm + static_cast<int64_t>(col) * (ENGRAM_K / 32));
    if (!wait_entry) {
        TLOAD(a_l1, a_src);
        TLOAD(sa_l1, sa_src);
    }
    TLOAD<pto::TLoadL2Hint::NotAllocKeep>(sb_l1, sb_src);
    if (!wait_entry)
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);

    auto issue_w = [&](int step, int slot) __aicore__ {
        Mat<KT, NT> w_tile;
        TASSIGN(w_tile, W_RING_BASE + slot * W_SLOT_BYTES);
        ND<F8, KT, NT, KV_OUT_LOCAL> w_src(w_gm + static_cast<int64_t>(step * KT) * KV_OUT_LOCAL + col);
        TLOAD<pto::TLoadL2Hint::NotAllocKeep>(w_tile, w_src);
        set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));
    };

    for (int s = 0; s < RING_SLOTS; ++s)
        issue_w(s, s);
    if (wait_entry) {
        // Only the activation depends on lookup. Prime the disjoint W ring first.
        mega_sync::aic_wait_aiv0<9, PIPE_MTE2>();
        TLOAD(a_l1, a_src);
        TLOAD(sa_l1, sa_src);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
    }
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);

    Acc<NT> acc;
    TASSIGN(acc, 0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);

    for (int step = 0; step < K_STEPS; ++step) {
        const int slot = step & (RING_SLOTS - 1);
        Mat<KT, NT> w_tile;
        TASSIGN(w_tile, W_RING_BASE + slot * W_SLOT_BYTES);
        wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(slot));

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int bank = sub;
            const auto ev = static_cast<event_t>(bank);
            const int global_k = step * KT + sub * INNER_K;
            Tile<TileType::Left, F8, T_PAD, INNER_K, BLayout::ColMajor, T_PAD, INNER_K, SLayout::RowMajor, 512> la;
            Tile<TileType::Right, F8, INNER_K, NT, BLayout::RowMajor, INNER_K, NT, SLayout::ColMajor, 512> lb;
            Tile<TileType::ScaleLeft, E8, T_PAD, INNER_K / 32, BLayout::RowMajor, T_PAD, INNER_K / 32,
                 SLayout::RowMajor, 32> lsa;
            Tile<TileType::ScaleRight, E8, INNER_K / 32, NT, BLayout::ColMajor, INNER_K / 32, NT,
                 SLayout::ColMajor, 32> lsb;
            TASSIGN(la, bank * A_BYTES);
            TASSIGN(lb, bank * B_BYTES);
            TASSIGN(lsa, bank * (A_BYTES / 16));
            TASSIGN(lsb, bank * (B_BYTES / 16));
            wait_flag(PIPE_M, PIPE_MTE1, ev);
            TEXTRACT(la, a_l1, 0, global_k);
            TEXTRACT(lsa, sa_l1, 0, global_k / 32);
            TExtractToB<decltype(lb), Mat<KT, NT>, true, false>(lb.data(), w_tile.data(), sub * INNER_K, 0);
            TEXTRACT(lsb, sb_l1, global_k / 32, 0);
            set_flag(PIPE_MTE1, PIPE_M, ev);
            wait_flag(PIPE_MTE1, PIPE_M, ev);
            if (step == 0 && sub == 0)
                TMATMUL_MX(acc, la, lsa, lb, lsb);
            else
                TMATMUL_MX(acc, acc, la, lsa, lb, lsb);
            set_flag(PIPE_M, PIPE_MTE1, ev);
        }

        if (step + RING_SLOTS < K_STEPS) {
            set_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(slot));
            wait_flag(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(slot));
            issue_w(step + RING_SLOTS, slot);
        }
    }

    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    ND<BF, T_PAD, NT, KV_OUT_LOCAL> out(dst_gm + col);
    TSTORE(out, acc);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
}

__aicore__ inline void engram_cube(Args args, int worker, bool entry) {
    const auto saved = get_ctrl();
    set_ctrl(sbitset0(saved, pto::MAD_MODE_BIT));
    auto* prep_base = raw_data<uint8_t>(args, entry ? static_cast<int>(E_FIRST_PREP) : static_cast<int>(C_PREP_WS));
    auto* a_gm = reinterpret_cast<__gm__ F8*>(prep_base + static_cast<int>(PAYLOAD));
    auto* sa_gm = reinterpret_cast<__gm__ E8*>(prep_base + static_cast<int>(Q_SCALES));
    auto* w_gm = raw_data<F8>(args, entry ? static_cast<int>(E_WKV) : static_cast<int>(C_WKV));
    auto* sw_gm = raw_data<E8>(args, entry ? static_cast<int>(E_SWKV) : static_cast<int>(C_SWKV));
    auto* dst_gm = raw_data<BF>(args, entry ? static_cast<int>(E_LOCAL_KV) : static_cast<int>(C_LOCAL_KV));
    // 8-card HBM-bandwidth-aware N split across all 32 Cubes (9x64 + 10x96 + 13x128 = 3200):
    if (worker < 9) {
        project_panel_k512<64>(a_gm, sa_gm, w_gm, sw_gm, dst_gm, worker * 64, entry);
    } else if (worker < 16) {
        project_panel_k512<96>(a_gm, sa_gm, w_gm, sw_gm, dst_gm, 576 + (worker - 9) * 96, entry);
    } else if (worker < 22) {
        project_panel_k512<128>(a_gm, sa_gm, w_gm, sw_gm, dst_gm, 1248 + (worker - 16) * 128, entry);
    } else if (worker == 22) {
        project_panel_k512<96>(a_gm, sa_gm, w_gm, sw_gm, dst_gm, 2016, entry);
    } else if (worker == 23) {
        project_panel_k512<128>(a_gm, sa_gm, w_gm, sw_gm, dst_gm, 2112, entry);
    } else if (worker < 26) {
        project_panel_k512<96>(a_gm, sa_gm, w_gm, sw_gm, dst_gm, 2240 + (worker - 24) * 96, entry);
    } else {
        project_panel_k512<128>(a_gm, sa_gm, w_gm, sw_gm, dst_gm, 2432 + (worker - 26) * 128, entry);
    }
    set_ctrl(saved);
}
#endif

#if defined(__DAV_VEC__)
enum VecArg {
    // In (0..11) -> InOut (12) -> Out (13) -> Scalar (14..25)
    V_IDS,
    V_TABLE,
    V_SCALES,
    V_WEIGHT,
    V_LOCAL_KV,
    V_WINDOW,
    V_SIGNAL,
    V_MESH_RESIDUAL,
    V_MESH_PARTIAL,
    V_MESH_HC_MIX,
    V_MESH_WINDOW,
    V_MESH_SIGNAL,
    V_X_HC,
    V_PREP_WS,
    V_TABLE_CTX,
    V_SCALES_CTX,
    V_WIN_CTX,
    V_SIG_CTX,
    V_MESH_WIN_CTX,
    V_MESH_SIG_CTX,
    V_RANK,
    V_SLOT,
    V_SHARD_ROWS,
    V_TOKENS,
    V_MESH_EPOCH,
    V_MODE
};
static_assert(V_LOCAL_KV == 4 && V_MESH_RESIDUAL == 7 && V_X_HC == 12 && V_PREP_WS == 13 && V_MODE == 25);

constexpr uint16_t ENGRAM_AIV_MESH_READY = 0;
constexpr uint16_t ENGRAM_AIV_MESH_DONE = 1;

template <class T>
__aicore__ inline __gm__ T* v_data(Args args, VecArg arg) {
    return raw_data<T>(args, static_cast<int>(arg));
}

template <class T, int R, int C> using Vec = Tile<TileType::Vec, T, R, C>;

__aicore__ inline float decode_e8m0(uint8_t code) {
    uint32_t bits;
    if (code == 0)
        bits = 0x00400000u;
    else if (code == 255)
        bits = 0x7FC00000u;
    else
        bits = static_cast<uint32_t>(code) << 23;
    return __builtin_bit_cast(float, bits);
}

// Decode one 256-elem FP8 row with 8 group-32 scales into 4 contiguous [16, 64] BF16 panels.
template <class RawRow, class BfPanel>
__tf__ PTO_INTERNAL OP_NAME(TCVT) OP_TYPE(element_wise)
void decodeFeatureRowVF(typename BfPanel::TileDType __out__ panels, typename RawRow::TileDType __in__ raw,
                        uint16_t row, float s0, float s1, float s2, float s3,
                        float s4, float s5, float s6, float s7) {
    auto src = (__ubuf__ uint8_t*)__cce_get_tile_ptr(raw);
    auto dst = (__ubuf__ BF*)__cce_get_tile_ptr(panels);
    __VEC_SCOPE__ {
        const MaskReg all = pset_b32(PAT_ALL);
        const MaskReg low = pset_b32(PAT_VL32);
        const MaskReg bytes = pset_b8(PAT_ALL);
        const uint32_t row_off = static_cast<uint32_t>(row) * 64u;
        vector_f8e4m3 in;
        vector_f32 val, sa, sb;
        vector_bf16 out;

        // Panel 0 (cols 0..63)
        vlds((vector_u8&)in, src, 0, UNPK4_B8);
        vcvt(val, in, bytes, PART_P0);
        vbr(sa, s0);
        vbr(sb, s1);
        vsel(sa, sa, sb, low);
        vmul(val, val, sa, all, MODE_ZEROING);
        vcvt(out, val, all, ROUND_R, RS_DISABLE, PART_EVEN);
        vsts(out, dst, 0u * 1024u + row_off, PK_B32, all);

        // Panel 1 (cols 64..127)
        vlds((vector_u8&)in, src, 64, UNPK4_B8);
        vcvt(val, in, bytes, PART_P0);
        vbr(sa, s2);
        vbr(sb, s3);
        vsel(sa, sa, sb, low);
        vmul(val, val, sa, all, MODE_ZEROING);
        vcvt(out, val, all, ROUND_R, RS_DISABLE, PART_EVEN);
        vsts(out, dst, 1u * 1024u + row_off, PK_B32, all);

        // Panel 2 (cols 128..191)
        vlds((vector_u8&)in, src, 128, UNPK4_B8);
        vcvt(val, in, bytes, PART_P0);
        vbr(sa, s4);
        vbr(sb, s5);
        vsel(sa, sa, sb, low);
        vmul(val, val, sa, all, MODE_ZEROING);
        vcvt(out, val, all, ROUND_R, RS_DISABLE, PART_EVEN);
        vsts(out, dst, 2u * 1024u + row_off, PK_B32, all);

        // Panel 3 (cols 192..255)
        vlds((vector_u8&)in, src, 192, UNPK4_B8);
        vcvt(val, in, bytes, PART_P0);
        vbr(sa, s6);
        vbr(sb, s7);
        vsel(sa, sa, sb, low);
        vmul(val, val, sa, all, MODE_ZEROING);
        vcvt(out, val, all, ROUND_R, RS_DISABLE, PART_EVEN);
        vsts(out, dst, 3u * 1024u + row_off, PK_B32, all);
    }
}

__aicore__ inline void lookup_and_quant_feature(Args args, int feature, bool entry, int entry_slot = 0) {
    const int rank = static_cast<int>(args[entry ? static_cast<int>(E_RANK) : static_cast<int>(V_RANK)]);
    const int slot = entry ? entry_slot : static_cast<int>(args[V_SLOT]);
    const int64_t shard_rows = args[entry ? static_cast<int>(E_SHARD_ROWS) : static_cast<int>(V_SHARD_ROWS)];
    const int tokens = static_cast<int>(args[entry ? static_cast<int>(E_TOKENS) : static_cast<int>(V_TOKENS)]);
    const int64_t table_stride = raw_row_stride(args, V_TABLE);
    const int64_t scale_stride = raw_row_stride(args, V_SCALES);
    const int64_t table_ctx = args[entry ? static_cast<int>(E_TABLE_CTX) : static_cast<int>(V_TABLE_CTX)];
    const int64_t scales_ctx = args[entry ? static_cast<int>(E_SCALES_CTX) : static_cast<int>(V_SCALES_CTX)];
    auto ids_gm = raw_data<int32_t>(args, V_IDS) + static_cast<int64_t>(slot) * T_PAD * N_HASH_COLS;
    auto table_local = raw_data<uint8_t>(args, V_TABLE);
    auto scales_local = raw_data<uint8_t>(args, V_SCALES);
    auto prep_base = raw_data<uint8_t>(args, entry ? (static_cast<int>(E_FIRST_PREP) + entry_slot) : static_cast<int>(V_PREP_WS));

    mega_sync::refresh_all_peers(table_ctx);
    mega_sync::refresh_all_peers(scales_ctx);
    dsb(DSB_DDR);

    constexpr int IDS_UB = 0;
    constexpr int RAW_UB = 2048;
    constexpr int SCALE_UB = 6144;
    constexpr int BF_UB = 8192;
    constexpr int PACK_UB = 16384;
    constexpr int MAX_UB = 20480;
    constexpr int SCL_UB = 20736;
    constexpr int EXP_UB = 20992;

    Vec<int32_t, 1, T_PAD * N_HASH_COLS> ids_ub;
    TASSIGN(ids_ub, IDS_UB);
    ND<int32_t, 1, T_PAD * N_HASH_COLS> ids_src(ids_gm);
    TLOAD(ids_ub, ids_src);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

    // Pre-zero BF16 panels concurrently with ID load.
    Vec<BF, 4 * T_PAD, 64> bf_all;
    TASSIGN(bf_all, BF_UB);
    TEXPANDS(bf_all, static_cast<BF>(0.0f));
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

    int active_rows[T_PAD];
    int scale_lanes[T_PAD];
    int n_active = 0;
    for (int r = 0; r < tokens && r < T_PAD; ++r) {
        const int32_t id = ids_ub.GetValue(r * N_HASH_COLS + feature);
        if (id >= 0)
            active_rows[n_active++] = r;
    }

    auto issue_range = [&](int lo, int hi, event_t ev) __aicore__ {
        for (int idx = lo; idx < hi; ++idx) {
            const int r = active_rows[idx];
            const int32_t id = ids_ub.GetValue(r * N_HASH_COLS + feature);
            const int owner = static_cast<int>(id / shard_rows);
            const int64_t src_row = static_cast<int64_t>(slot) * shard_rows + (id % shard_rows);
            __gm__ uint8_t* t_ptr = (owner == rank ? table_local : mega_sync::peer_address(table_local, table_ctx, owner))
                                    + src_row * table_stride;
            __gm__ uint8_t* s_base = (owner == rank ? scales_local : mega_sync::peer_address(scales_local, scales_ctx, owner));
            const int64_t s_byte = src_row * scale_stride;
            const int64_t s_aligned = s_byte & ~int64_t{31};
            scale_lanes[idx] = static_cast<int>(s_byte - s_aligned);

            Vec<uint8_t, 1, HEAD_DIM> raw_tile;
            Vec<uint8_t, 1, 32> spage_tile;
            TASSIGN(raw_tile, RAW_UB + r * HEAD_DIM);
            TASSIGN(spage_tile, SCALE_UB + r * 32);
            ND<uint8_t, 1, HEAD_DIM> t_src(t_ptr);
            ND<uint8_t, 1, 32> s_src(s_base + s_aligned);
            TLOAD<pto::TLoadL2Hint::NotAllocKeep>(raw_tile, t_src);
            TLOAD<pto::TLoadL2Hint::NotAllocKeep>(spage_tile, s_src);
        }
        set_flag(PIPE_MTE2, PIPE_S, ev);
        set_flag(PIPE_MTE2, PIPE_V, ev);
    };

    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    const int half = n_active > 1 ? (n_active >> 1) : n_active;
    if (n_active > 0)
        issue_range(0, half, EVENT_ID1);
    if (half < n_active)
        issue_range(half, n_active, EVENT_ID2);

    auto process_range = [&](int lo, int hi, event_t ev) __aicore__ {
        wait_flag(PIPE_MTE2, PIPE_S, ev);
        wait_flag(PIPE_MTE2, PIPE_V, ev);
        for (int idx = lo; idx < hi; ++idx) {
            const int r = active_rows[idx];
            const int sl = scale_lanes[idx];
            Vec<uint8_t, 1, HEAD_DIM> raw_tile;
            Vec<uint8_t, 1, 32> spage_tile;
            TASSIGN(raw_tile, RAW_UB + r * HEAD_DIM);
            TASSIGN(spage_tile, SCALE_UB + r * 32);
            decodeFeatureRowVF<decltype(raw_tile), decltype(bf_all)>(
                bf_all.data(), raw_tile.data(), static_cast<uint16_t>(r),
                decode_e8m0(spage_tile.GetValue(sl + 0)), decode_e8m0(spage_tile.GetValue(sl + 1)),
                decode_e8m0(spage_tile.GetValue(sl + 2)), decode_e8m0(spage_tile.GetValue(sl + 3)),
                decode_e8m0(spage_tile.GetValue(sl + 4)), decode_e8m0(spage_tile.GetValue(sl + 5)),
                decode_e8m0(spage_tile.GetValue(sl + 6)), decode_e8m0(spage_tile.GetValue(sl + 7)));
        }
    };

    if (n_active > 0)
        process_range(0, half, EVENT_ID1);
    if (half < n_active)
        process_range(half, n_active, EVENT_ID2);

    // Quantize all 4 [16, 64] panels directly to MXFP8 payload + MX_A_ZZ exponents (zero TMOV transpose).
    auto payload_gm = reinterpret_cast<__gm__ int8_t*>(prep_base + static_cast<int>(PAYLOAD));
    auto qscales_gm = reinterpret_cast<__gm__ uint8_t*>(prep_base + static_cast<int>(Q_SCALES));
    const int base_panel = feature * 4;
    for (int p = 0; p < 4; ++p) {
        Vec<BF, T_PAD, 64> panel_bf;
        Vec<int8_t, T_PAD, 64> packed;
        Vec<BF, 1, 32> maximum, scale;
        Tile<TileType::Vec, uint8_t, 1, 32, BLayout::RowMajor, 1, 32, SLayout::NoneBox, 32> exponents;
        TASSIGN(panel_bf, BF_UB + p * T_PAD * 64 * 2);
        TASSIGN(packed, PACK_UB + p * T_PAD * 64);
        TASSIGN(maximum, MAX_UB);
        TASSIGN(scale, SCL_UB);
        TASSIGN(exponents, EXP_UB + p * 32);
        TQUANT<1, MxQuantAlg::OcpMxFp8E4M3>(packed, panel_bf, &exponents, &maximum, &scale);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        Vec<int8_t, T_PAD, 64> packed;
        TASSIGN(packed, PACK_UB + p * T_PAD * 64);
        ND<int8_t, T_PAD, 64, ENGRAM_K> p_dst(payload_gm + (base_panel + p) * 64);
        TSTORE(p_dst, packed);
    }
    Vec<uint8_t, 1, 128> all_exp;
    TASSIGN(all_exp, EXP_UB);
    ND<uint8_t, 1, 128> e_dst(qscales_gm + base_panel * 32);
    TSTORE(e_dst, all_exp);
}

template <class HiddenT, class KvT>
__tf__ PTO_INTERNAL OP_NAME(TADD) OP_TYPE(element_wise)
void engramGateRowVF(typename HiddenT::TileDType __out__ out_arg, typename HiddenT::TileDType __in__ hid_arg,
                     typename KvT::TileDType __in__ key_arg, typename KvT::TileDType __in__ val_arg,
                     typename HiddenT::TileDType __in__ gain_arg) {
    auto hidden = (__ubuf__ float*)__cce_get_tile_ptr(hid_arg);
    auto key = (__ubuf__ BF*)__cce_get_tile_ptr(key_arg);
    auto value = (__ubuf__ BF*)__cce_get_tile_ptr(val_arg);
    auto weight = (__ubuf__ float*)__cce_get_tile_ptr(gain_arg);
    auto out = (__ubuf__ float*)__cce_get_tile_ptr(out_arg);
    __VEC_SCOPE__ {
        const MaskReg all = pset_b32(PAT_ALL);
        vector_f32 sx, sk, dot;
        vbr(sx, 0.0f);
        vbr(sk, 0.0f);
        vbr(dot, 0.0f);
        for (uint16_t chunk = 0; chunk < static_cast<uint16_t>(D / 64); ++chunk) {
            const uint32_t off = static_cast<uint32_t>(chunk) * 64u;
            vector_f32 xv, kv, wv, sq, prod;
            vector_bf16 kb;
            vlds(xv, hidden, off, NORM);
            vlds(kb, key, off, UNPK_B16);
            vcvt(kv, kb, all, PART_EVEN);
            vlds(wv, weight, off, NORM);
            vmul(sq, xv, xv, all, MODE_ZEROING);
            vadd(sx, sx, sq, all, MODE_ZEROING);
            vmul(sq, kv, kv, all, MODE_ZEROING);
            vadd(sk, sk, sq, all, MODE_ZEROING);
            vmul(prod, xv, wv, all, MODE_ZEROING);
            vmul(prod, prod, kv, all, MODE_ZEROING);
            vadd(dot, dot, prod, all, MODE_ZEROING);
        }
        vcadd(sx, sx, all, MODE_ZEROING);
        vcadd(sk, sk, all, MODE_ZEROING);
        vcadd(dot, dot, all, MODE_ZEROING);
        vdup(sx, sx, all, POS_LOWEST, MODE_ZEROING);
        vdup(sk, sk, all, POS_LOWEST, MODE_ZEROING);
        vdup(dot, dot, all, POS_LOWEST, MODE_ZEROING);

        constexpr float D_INV = 1.0f / 5120.0f;
        constexpr float NORM_EPS = 1.0e-6f;
        constexpr float DOT_SCALE = 0.013975424859373686f; // 5120^-0.5
        constexpr float CLAMP = 1.0e-6f;
        vmuls(sx, sx, D_INV, all, MODE_ZEROING);
        vmuls(sk, sk, D_INV, all, MODE_ZEROING);
        vadds(sx, sx, NORM_EPS, all, MODE_ZEROING);
        vadds(sk, sk, NORM_EPS, all, MODE_ZEROING);
        vector_f32 x_inv, k_inv, root, neg_root, one, gate;
        windowInverse(x_inv, sx, all);
        windowInverse(k_inv, sk, all);
        vmul(dot, dot, x_inv, all, MODE_ZEROING);
        vmul(dot, dot, k_inv, all, MODE_ZEROING);
        vmuls(dot, dot, DOT_SCALE, all, MODE_ZEROING);
        vabs(root, dot, all);
        vmaxs(root, root, CLAMP, all, MODE_ZEROING);
        vsqrt(root, root, all, MODE_ZEROING);
        MaskReg nonneg;
        vcmps_ge(nonneg, dot, 0.0f, all);
        vmuls(neg_root, root, -1.0f, all, MODE_ZEROING);
        vsel(root, root, neg_root, nonneg);
        vmuls(root, root, -1.0f, all, MODE_ZEROING);
        vexp(root, root, all, MODE_ZEROING);
        vadds(root, root, 1.0f, all, MODE_ZEROING);
        vbr(one, 1.0f);
        vdiv(gate, one, root, all, MODE_ZEROING);

        for (uint16_t chunk = 0; chunk < static_cast<uint16_t>(D / 64); ++chunk) {
            const uint32_t off = static_cast<uint32_t>(chunk) * 64u;
            vector_f32 xv, vv, y;
            vector_bf16 vb, rounded;
            vlds(xv, hidden, off, NORM);
            vlds(vb, value, off, UNPK_B16);
            vcvt(vv, vb, all, PART_EVEN);
            vmul(y, vv, gate, all, MODE_ZEROING);
            vadd(y, xv, y, all, MODE_ZEROING);
            vcvt(rounded, y, all, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(y, rounded, all, PART_EVEN);
            vsts(y, out, off, NORM_B32, all);
        }
    }
}

__aicore__ inline void load_kv_slice_from_window(int ub_base, __gm__ BF* local_kv, __gm__ BF* window,
                                                 int rank, int slot, int row, int global_col) {
    const int lane_rows = slot * TP_SIZE * T_PAD;
    int rem = D;
    int col = global_col;
    int dst_elem = 0;
    while (rem > 0) {
        const int shard = col / KV_OUT_LOCAL;
        const int off = col % KV_OUT_LOCAL;
        const int take = (KV_OUT_LOCAL - off) < rem ? (KV_OUT_LOCAL - off) : rem;
        __gm__ BF* src_ptr = (shard == rank)
            ? (local_kv + row * KV_OUT_LOCAL + off)
            : (window + (lane_rows + shard * T_PAD + row) * KV_OUT_LOCAL + off);
        if (take == 3200) {
            Vec<BF, 1, 3200> t;
            TASSIGN(t, ub_base + dst_elem * 2);
            ND<BF, 1, 3200> gm(src_ptr);
            TLOAD<pto::TLoadL2Hint::NotAllocKeep>(t, gm);
        } else if (take == 2560) {
            Vec<BF, 1, 2560> t;
            TASSIGN(t, ub_base + dst_elem * 2);
            ND<BF, 1, 2560> gm(src_ptr);
            TLOAD<pto::TLoadL2Hint::NotAllocKeep>(t, gm);
        } else if (take == 1920) {
            Vec<BF, 1, 1920> t;
            TASSIGN(t, ub_base + dst_elem * 2);
            ND<BF, 1, 1920> gm(src_ptr);
            TLOAD<pto::TLoadL2Hint::NotAllocKeep>(t, gm);
        } else if (take == 1280) {
            Vec<BF, 1, 1280> t;
            TASSIGN(t, ub_base + dst_elem * 2);
            ND<BF, 1, 1280> gm(src_ptr);
            TLOAD<pto::TLoadL2Hint::NotAllocKeep>(t, gm);
        } else {
            Vec<BF, 1, 640> t;
            TASSIGN(t, ub_base + dst_elem * 2);
            ND<BF, 1, 640> gm(src_ptr);
            TLOAD<pto::TLoadL2Hint::NotAllocKeep>(t, gm);
        }
        col += take;
        dst_elem += take;
        rem -= take;
    }
}

__aicore__ inline void engram_publish_peer(Args args, int v, bool entry = false) {
    if (v >= TP_SIZE - 1)
        return;
    const int rank = static_cast<int>(args[entry ? static_cast<int>(E_RANK) : static_cast<int>(V_RANK)]);
    const int slot = entry ? 0 : static_cast<int>(args[V_SLOT]);
    const int tokens = static_cast<int>(args[entry ? static_cast<int>(E_TOKENS) : static_cast<int>(V_TOKENS)]);
    const int peer = v >= rank ? v + 1 : v;
    const int sig_arg = entry ? static_cast<int>(E_KV_SIGNAL) : static_cast<int>(V_SIGNAL);
    const int64_t sig_stride = raw_row_stride(args, sig_arg);
    auto local_kv = raw_data<BF>(args, entry ? static_cast<int>(E_LOCAL_KV) : static_cast<int>(V_LOCAL_KV));
    auto window_gm = raw_data<BF>(args, entry ? static_cast<int>(E_KV_WINDOW) : static_cast<int>(V_WINDOW));
    auto signal_gm = raw_data<int32_t>(args, sig_arg);
    const int64_t win_ctx = args[entry ? static_cast<int>(E_KV_CTX) : static_cast<int>(V_WIN_CTX)];
    const int64_t sig_ctx = args[entry ? static_cast<int>(E_KV_SIG_CTX) : static_cast<int>(V_SIG_CTX)];
    const int lane_rows = slot * TP_SIZE * T_PAD;

    mega_sync::refresh_peers(win_ctx, rank, peer);
    mega_sync::refresh_peers(sig_ctx, rank, peer);
    dsb(DSB_DDR);
    auto remote_win = mega_sync::peer_address(window_gm, win_ctx, peer) + (lane_rows + rank * T_PAD) * KV_OUT_LOCAL;
    constexpr int CHUNK_ROWS = 4;
    constexpr int CHUNK_BYTES = CHUNK_ROWS * KV_OUT_LOCAL * 2;
    const int n_chunks = (tokens + CHUNK_ROWS - 1) / CHUNK_ROWS;
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    for (int c = 0; c < n_chunks; ++c) {
        const int bank = c & 1;
        const auto ev = static_cast<event_t>(bank);
        const int r0 = c * CHUNK_ROWS;
        const int rows = (tokens - r0) < CHUNK_ROWS ? (tokens - r0) : CHUNK_ROWS;
        Tile<TileType::Vec, BF, CHUNK_ROWS, KV_OUT_LOCAL, BLayout::RowMajor, -1, KV_OUT_LOCAL> stage(rows);
        TASSIGN(stage, bank * CHUNK_BYTES);
        using Dims = Shape<1, 1, 1, -1, KV_OUT_LOCAL>;
        using Steps = pto::Stride<CHUNK_ROWS * KV_OUT_LOCAL, CHUNK_ROWS * KV_OUT_LOCAL,
                                  CHUNK_ROWS * KV_OUT_LOCAL, KV_OUT_LOCAL, 1>;
        GlobalTensor<BF, Dims, Steps> src(local_kv + r0 * KV_OUT_LOCAL, Dims(1, 1, 1, rows, KV_OUT_LOCAL), Steps());
        GlobalTensor<BF, Dims, Steps> dst(remote_win + r0 * KV_OUT_LOCAL, Dims(1, 1, 1, rows, KV_OUT_LOCAL), Steps());
        wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
        TLOAD(stage, src);
        set_flag(PIPE_MTE2, PIPE_MTE3, ev);
        wait_flag(PIPE_MTE2, PIPE_MTE3, ev);
        TSTORE(dst, stage);
        set_flag(PIPE_MTE3, PIPE_MTE2, ev);
    }
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    dsb(DSB_DDR);
    ND<int32_t, 1, 1, 32> remote_sig(mega_sync::peer_address(signal_gm, sig_ctx, peer) + rank * sig_stride);
    pto::comm::TNOTIFY(remote_sig, 1, pto::comm::NotifyOp::AtomicAdd);
}

__aicore__ inline void engram_gate_direct(Args args, int v) {
    const int rank = static_cast<int>(args[V_RANK]);
    const int slot = static_cast<int>(args[V_SLOT]);
    const int tokens = static_cast<int>(args[V_TOKENS]);
    const int row = v / HC_MULT;
    const int stream = v % HC_MULT;
    if (row >= tokens)
        return;

    const int64_t sig_stride = raw_row_stride(args, V_SIGNAL);
    auto local_kv = v_data<BF>(args, V_LOCAL_KV);
    auto window_gm = v_data<BF>(args, V_WINDOW);
    auto signal_gm = v_data<int32_t>(args, V_SIGNAL);

    // Wait only on the peer shards covering this stream's Key and shared Value slices.
    const int first_shard = (stream * D) / KV_OUT_LOCAL;
    const int last_shard = ((stream + 1) * D - 1) / KV_OUT_LOCAL;
    for (int s = first_shard; s <= last_shard; ++s) {
        if (s != rank) {
            ND<int32_t, 1, 1, 32> local_sig(signal_gm + s * sig_stride);
            pto::comm::TWAIT(local_sig, slot + 1, pto::comm::WaitCmp::GE);
        }
    }
    if (6 != rank && 6 > last_shard) {
        ND<int32_t, 1, 1, 32> local_sig(signal_gm + 6 * sig_stride);
        pto::comm::TWAIT(local_sig, slot + 1, pto::comm::WaitCmp::GE);
    }
    if (7 != rank && 7 > last_shard) {
        ND<int32_t, 1, 1, 32> local_sig(signal_gm + 7 * sig_stride);
        pto::comm::TWAIT(local_sig, slot + 1, pto::comm::WaitCmp::GE);
    }
    dsb(DSB_DDR);
    set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);

    constexpr int HID_UB = 0;                       // 20480 B
    constexpr int GAIN_UB = HID_UB + D * 4;         // 20480 B -> 40960
    constexpr int KEY_UB = GAIN_UB + D * 4;         // 10240 B -> 51200
    constexpr int VAL_UB = KEY_UB + D * 2;          // 10240 B -> 61440
    constexpr int OUT_UB = VAL_UB + D * 2;          // 20480 B -> 81920
    static_assert(OUT_UB + D * 4 <= 240 * 1024);

    Vec<float, 1, D> hidden, gain, output;
    Vec<BF, 1, D> key, value;
    TASSIGN(hidden, HID_UB);
    TASSIGN(gain, GAIN_UB);
    TASSIGN(key, KEY_UB);
    TASSIGN(value, VAL_UB);
    TASSIGN(output, OUT_UB);

    const int64_t x_off = (static_cast<int64_t>(row) * HC_MULT + stream) * D;
    ND<float, 1, D> hid_gm(v_data<float>(args, V_X_HC) + x_off);
    ND<float, 1, D> gain_gm(v_data<float>(args, V_WEIGHT) + static_cast<int64_t>(stream) * D);
    TLOAD(hidden, hid_gm);
    TLOAD(gain, gain_gm);
    load_kv_slice_from_window(KEY_UB, local_kv, window_gm, rank, slot, row, stream * D);
    load_kv_slice_from_window(VAL_UB, local_kv, window_gm, rank, slot, row, HC_MULT * D);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    engramGateRowVF<decltype(hidden), decltype(key)>(
        output.data(), hidden.data(), key.data(), value.data(), gain.data());
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

    ND<float, 1, D> out_gm(v_data<float>(args, V_X_HC) + x_off);
    TSTORE(out_gm, output);
}

// Rank-ordered BF16 mesh all-reduce + HC post (bit-exact with mega_hc_mesh.hpp::meshHcPairVF).
template <class StripsT, class StreamsT, class MixT, class CombT>
__tf__ PTO_INTERNAL OP_NAME(TADD) OP_TYPE(element_wise)
void engramMeshHcPostVF(typename StreamsT::TileDType __out__ hidden_arg,
                        typename StripsT::TileDType __in__ strips_arg,
                        typename StreamsT::TileDType __in__ res_arg,
                        typename MixT::TileDType __in__ post_arg,
                        typename CombT::TileDType __in__ comb_arg) {
    auto src = (__ubuf__ BF*)__cce_get_tile_ptr(strips_arg);
    auto x = (__ubuf__ float*)__cce_get_tile_ptr(res_arg);
    auto p = (__ubuf__ float*)__cce_get_tile_ptr(post_arg);
    auto c = (__ubuf__ float*)__cce_get_tile_ptr(comb_arg);
    auto dst = (__ubuf__ float*)__cce_get_tile_ptr(hidden_arg);
    constexpr uint16_t Rows = CombT::Rows;
    __VEC_SCOPE__ {
        const MaskReg all = pset_b32(PAT_ALL);
#pragma unroll
        for (uint16_t row = 0; row < Rows; ++row) {
            for (uint16_t segment = 0; segment < 4u; ++segment) {
                const uint32_t off = row * 256u + segment * 64u;
                vector_f32 total, attention;
                vbr(total, 0.0f);
#pragma unroll
                for (uint16_t r = 0; r < 8u; ++r) {
                    vector_bf16 part;
                    vector_f32 wide;
                    vlds(part, src, r * (Rows * 256u) + off, UNPK_B16);
                    vcvt(wide, part, all, PART_EVEN);
                    vadd(total, total, wide, all, MODE_ZEROING);
                }
                vector_bf16 rounded;
                vcvt(rounded, total, all, ROUND_R, RS_DISABLE, PART_EVEN);
                vcvt(attention, rounded, all, PART_EVEN);

                const uint32_t base = row * 1024u + segment * 64u;
                vector_f32 r0, r1, r2, r3;
                vlds(r0, x, base, NORM);
                vlds(r1, x, base + 256u, NORM);
                vlds(r2, x, base + 512u, NORM);
                vlds(r3, x, base + 768u, NORM);
#pragma unroll
                for (uint16_t h = 0; h < 4u; ++h) {
                    vector_f32 gain, c0, c1, c2, c3, value;
                    vlds(gain, p, row * 8u + h, BRC_B32);
                    vlds(c0, c, row * 16u + h, BRC_B32);
                    vlds(c1, c, row * 16u + 4u + h, BRC_B32);
                    vlds(c2, c, row * 16u + 8u + h, BRC_B32);
                    vlds(c3, c, row * 16u + 12u + h, BRC_B32);
                    vmul(value, attention, gain, all, MODE_ZEROING);
                    vmula(value, r0, c0, all, MODE_ZEROING);
                    vmula(value, r1, c1, all, MODE_ZEROING);
                    vmula(value, r2, c2, all, MODE_ZEROING);
                    vmula(value, r3, c3, all, MODE_ZEROING);
                    vsts(value, dst, base + h * 256u, NORM_B32, all);
                }
            }
        }
    }
}

template <int Rows>
__aicore__ inline void engram_mesh_hc_post_strip(Args args, int start, int col, int laneRow) {
    auto mix = v_data<float>(args, V_MESH_HC_MIX);
    auto post_mix = mix + 64;
    auto comb_mix = mix + 128;
    auto window = v_data<BF>(args, V_MESH_WINDOW);

    Vec<float, Rows * 4, 256> residual, hidden;
    Tile<TileType::Vec, float, Rows, 8, BLayout::RowMajor, Rows, 4> post;
    Vec<float, Rows, 16> comb;
    Vec<BF, 8 * Rows, 256> strips;
    constexpr int RES_UB = 0;
    constexpr int POST_UB = 12288;
    constexpr int COMB_UB = 12800;
    constexpr int STRIPS_UB = 13312;
    constexpr int HID_UB = 26112;
    static_assert(Rows <= 3 && HID_UB + 12 * 256 * 4 <= 240 * 1024);

    TASSIGN(residual, RES_UB);
    TASSIGN(post, POST_UB);
    TASSIGN(comb, COMB_UB);
    TASSIGN(strips, STRIPS_UB);
    TASSIGN(hidden, HID_UB);

    ND<float, Rows * 4, 256, D> res_src(v_data<float>(args, V_MESH_RESIDUAL) + start * 20480 + col);
    ND<float, Rows, 4> post_src(post_mix + start * 4);
    ND<float, Rows, 16> comb_src(comb_mix + start * 16);
    GlobalTensor<BF, Shape<1, 1, 8, Rows, 256>, pto::Stride<655360, 655360, 81920, D, 1>> ranks(
        window + (laneRow + start) * D + col);
    TLOAD(residual, res_src);
    TLOAD(post, post_src);
    TLOAD(comb, comb_src);
    TLOAD<pto::TLoadL2Hint::NotAllocKeep>(strips, ranks);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    engramMeshHcPostVF<decltype(strips), decltype(hidden), decltype(post), decltype(comb)>(
        hidden.data(), strips.data(), residual.data(), post.data(), comb.data());
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

    ND<float, Rows * 4, 256, D> x_dst(v_data<float>(args, V_X_HC) + start * 20480 + col);
    TSTORE(x_dst, hidden);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
}

// Mode 3: Fused 8-row MoE one-hop mesh + HC-post -> hot L2 X_HC -> direct Engram gate/apply.
__aicore__ inline void engram_mesh_and_gate(Args args, int v) {
    const int rank = static_cast<int>(args[V_RANK]);
    const int epoch = static_cast<int>(args[V_MESH_EPOCH]);
    const int bank = (epoch - 1) & 1;
    const int laneRow = bank * 128;
    constexpr int STAMP_ROW = 8;
    constexpr int STAMP_UB = 24576;
    using MeshSignal = ND<int32_t, 1, 1, 32>;

    auto window = v_data<BF>(args, V_MESH_WINDOW);
    auto signals = v_data<int32_t>(args, V_MESH_SIGNAL);
    auto partial_base = v_data<BF>(args, V_MESH_PARTIAL);

    if (v < 60) {
        const int group = v / 15;
        const int strip = v % 15;
        const int send_start = group * 2;
        const int signalOffset = (bank * 4 + group) * 32;
        auto partial = partial_base + send_start * D;
        if (strip < 7) {
            Vec<int32_t, 1, 8> stamp;
            TASSIGN(stamp, STAMP_UB);
            TEXPANDS(stamp, epoch);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
            const int peer = strip >= rank ? strip + 1 : strip;
            mega_sync::refresh_peers(args[V_MESH_WIN_CTX], rank, peer);
            dsb(DSB_DDR);
            Vec<BF, 2, D> stage;
            TASSIGN(stage, 0);
            ND<BF, 2, D> src(partial);
            TLOAD(stage, src);
            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            const int myRow = laneRow + rank * 16 + send_start;
            auto row = mega_sync::peer_address(window, args[V_MESH_WIN_CTX], peer) + myRow * D;
            ND<BF, 2, D> dst(row);
            auto completion = reinterpret_cast<__gm__ int32_t*>(row + STAMP_ROW * D);
            wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            TSTORE(dst, stage);
            set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
            dsb(DSB_DDR);
            set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
            ND<int32_t, 1, 8> sdst(completion);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
            TSTORE(sdst, stamp);
            mega_sync::aiv_signal<ENGRAM_AIV_MESH_READY>();
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        } else if (strip < 14) {
            const int index = strip - 7;
            const int peer = index >= rank ? index + 1 : index;
            const int row = laneRow + peer * 16 + STAMP_ROW + send_start;
            auto flag = reinterpret_cast<__gm__ int32_t*>(window + row * D);
            MeshSignal ready(flag);
            pto::comm::TWAIT(ready, epoch, pto::comm::WaitCmp::EQ);
            st_dev(uint32_t{0}, reinterpret_cast<__gm__ uint32_t*>(flag), 0);
            mega_sync::aiv_signal_after_scalar<ENGRAM_AIV_MESH_READY, EVENT_ID6>();
        } else {
            const int myRow = laneRow + rank * 16 + send_start;
            Vec<BF, 2, D> stage;
            TASSIGN(stage, 0);
            ND<BF, 2, D> src(partial);
            ND<BF, 2, D> dst(window + myRow * D);
            TLOAD(stage, src);
            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            TSTORE(dst, stage);
            set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
            dsb(DSB_DDR);
            MeshSignal progress(signals + signalOffset);
            pto::comm::TNOTIFY(progress, 7, pto::comm::NotifyOp::AtomicAdd);
            mega_sync::aiv_signal_after_scalar<ENGRAM_AIV_MESH_READY, EVENT_ID6>();
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        }
    } else {
        mega_sync::aiv_signal<ENGRAM_AIV_MESH_READY>();
    }
    mega_sync::aiv_wait<ENGRAM_AIV_MESH_READY, PIPE_S>();
    dsb(DSB_DDR);
    set_flag(PIPE_S, PIPE_MTE2, EVENT_ID5);
    wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID5);

    // The second projection has long since completed. Use the four spare
    // lanes and three final strips instead of a separate seven-block launch.
    if (args[V_MODE] == 4 && v >= 57) {
        engram_publish_peer(args, v - 57);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
    }
    if (v < 60) {
        const int row_group = v / 20;
        const int col = (v % 20) * 256;
        if (row_group < 2)
            engram_mesh_hc_post_strip<3>(args, row_group * 3, col, laneRow);
        else
            engram_mesh_hc_post_strip<2>(args, 6, col, laneRow);
    }
    mega_sync::aiv_signal<ENGRAM_AIV_MESH_DONE>();
    mega_sync::aiv_wait<ENGRAM_AIV_MESH_DONE, PIPE_MTE2>();
    engram_gate_direct(args, v);
}

constexpr int ENTRY_ACTIVE = 8;
constexpr int ENTRY_ROW_BYTES = D * sizeof(BF);
static_assert(ENTRY_ACTIVE * ENTRY_ROW_BYTES <= 96 * 1024);

__aicore__ inline void entry_send_rows(Args args, int peer_index) {
    const int rank = static_cast<int>(args[E_RANK]);
    const int peer = peer_index + (peer_index >= rank);
    const int64_t width = args[E_VOCAB_PER_RANK];
    auto ids = raw_data<int64_t>(args, E_TOKEN_IDS);
    auto weight = raw_data<BF>(args, E_EMBEDDING);
    dcci(ids, cache_line_t::SINGLE_CACHE_LINE);
    dcci(ids + ENTRY_ACTIVE - 1, cache_line_t::SINGLE_CACHE_LINE);
    mega_sync::refresh_peers(args[E_MESH_CTX], rank, peer);
    mega_sync::refresh_peers(args[E_MESH_SIG_CTX], rank, peer);
    dsb(DSB_DDR);
    auto remote = mega_sync::peer_address(raw_data<BF>(args, E_MESH_WINDOW), args[E_MESH_CTX], peer) + rank * T_PAD * D;
    auto counters = mega_sync::peer_address(raw_data<int32_t>(args, E_MESH_SIGNAL), args[E_MESH_SIG_CTX], peer);
    for (int row = 0; row < ENTRY_ACTIVE; ++row) {
        const int64_t local = ids[row] - rank * width;
        if (local >= 0 && local < width) {
            Vec<BF, 1, D> value;
            TASSIGN(value, row * ENTRY_ROW_BYTES);
            ND<BF, 1, D> src(weight + local * D), dst(remote + row * D);
            TLOAD(value, src);
            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            TSTORE(dst, value);
        }
    }
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    dsb(DSB_DDR);
    for (int group = 0; group < ENTRY_ACTIVE / 2; ++group) {
        ND<int32_t, 1, 1, 32> progress(counters + group * 32);
        pto::comm::TNOTIFY(progress, 1, pto::comm::NotifyOp::AtomicAdd);
    }
}

__aicore__ inline void entry_receive_row(Args args, int row) {
    auto ids = raw_data<int64_t>(args, E_TOKEN_IDS);
    auto hidden = raw_data<float>(args, E_HIDDEN);
    auto scratch = raw_data<float>(args, E_SCRATCH);
    const int64_t width = args[E_VOCAB_PER_RANK];
    dcci(ids + row, cache_line_t::SINGLE_CACHE_LINE);
    dsb(DSB_DDR);
    const int64_t token = ids[row];
    Vec<BF, 1, D> value;
    Vec<float, 1, D> stream, zero;
    TASSIGN(value, 0);
    TASSIGN(stream, 16384);
    TASSIGN(zero, 40960);
    TEXPANDS(zero, 0.0f);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    for (int h = 0; h < HC_MULT; ++h) {
        const int off = ((row + ENTRY_ACTIVE) * HC_MULT + h) * D;
        ND<float, 1, D> x(hidden + off), y(scratch + off);
        TSTORE(x, zero);
        TSTORE(y, zero);
    }
    ND<int32_t, 1, 1, 32> arrived(raw_data<int32_t>(args, E_MESH_SIGNAL) + 2 * 32);
    pto::comm::TWAIT(arrived, TP_SIZE - 1, pto::comm::WaitCmp::GE);
    dsb(DSB_DDR);
    if (token >= 0 && token < TP_SIZE * width) {
        const int owner = token / width;
        auto src = owner == args[E_RANK] ? raw_data<BF>(args, E_EMBEDDING) + (token - owner * width) * D
                                         : raw_data<BF>(args, E_MESH_WINDOW) + (owner * T_PAD + row) * D;
        ND<BF, 1, D> gm(src);
        TLOAD(value, gm);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        TCVT(stream, value, RoundMode::CAST_NONE);
    } else {
        TEXPANDS(stream, 0.0f);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    for (int h = 0; h < HC_MULT; ++h) {
        ND<float, 1, D> dst(hidden + (row * HC_MULT + h) * D);
        TSTORE(dst, stream);
    }
}

__aicore__ inline void entry_vector(Args args, int worker) {
    const int lane = get_sub_block_id(args);
    const int v = worker * 2 + lane;
    const bool sender = lane == 1 && worker >= 24 && worker < 31;
    if (!sender)
        mega_sync::aiv_signal<4>();
    if (v < N_HASH_COLS)
        lookup_and_quant_feature(args, v, true, 0);
    mega_sync::aiv_signal<3>();
    if (sender) {
        mega_sync::aiv_wait<3, PIPE_V>();
        entry_send_rows(args, worker - 24);
        mega_sync::aiv_signal_after_scalar<4>();
    } else {
        mega_sync::aiv_forward_to_aic<3, 9>(lane == 0);
    }
    if (lane == 0 && worker >= 24) {
        mega_sync::aiv_wait<4, PIPE_S>();
        entry_receive_row(args, worker - 24);
    } else {
        mega_sync::aiv_wait<4, PIPE_MTE3>();
        if (v >= N_HASH_COLS && v < 2 * N_HASH_COLS)
            lookup_and_quant_feature(args, v - N_HASH_COLS, true, 1);
        if (lane == 0 && worker < 7) {
            wait_intra_block(PIPE_MTE2, 10);
            engram_publish_peer(args, worker, true);
        }
        if (v == 63) {
            auto pre = raw_data<uint32_t>(args, E_PRE_MIX);
            for (int i = 0; i < T_PAD * HC_MULT; ++i)
                st_dev(i % HC_MULT == 0 ? 0x3f800000u : 0u, pre + i, 0);
            dsb(DSB_DDR);
        }
    }
}

__aicore__ inline void engram_vector(Args args, int worker) {
    const int mode = static_cast<int>(args[V_MODE]);
    if (mode == 0) {
        if (worker < N_HASH_COLS)
            lookup_and_quant_feature(args, worker, false);
    } else if (mode == 1) {
        engram_publish_peer(args, worker);
    } else if (mode == 2) {
        engram_gate_direct(args, worker);
    } else if (mode == 6) {
        entry_vector(args, worker);
    } else {
        // Mode 5 (mixed gate + second projection) uses dual AIV dispatch; modes 3..4 are pure AIV.
        engram_mesh_and_gate(args, mode == 5 ? worker * 2 + get_sub_block_id(args) : worker);
    }
}
#endif
} // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    set_atomic_none();
    const int worker = get_block_idx(args);
#if defined(__DAV_CUBE__)
    const bool entry = args[C_MODE] == 6;
    engram_cube(args, worker, entry);
    if (entry) {
        mega_sync::aic_signal<3>();
        if (worker < 7)
            mega_sync::aic_forward_to_aiv<3, 10, true, false>();
        else
            mega_sync::aic_wait<3, PIPE_FIX>();
    }
#elif defined(__DAV_VEC__)
    set_mask_norm();
    set_vector_mask(-1, -1);
    set_ctrl(sbitset0(get_ctrl(), 60));
    engram_vector(args, worker);
#endif
    pipe_barrier(PIPE_ALL);
}
