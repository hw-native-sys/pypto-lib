// Copyright (c) PyPTO Contributors.
// M5 split: shared Draft reuse-MLA ABI, geometry and synchronization.
#pragma once
// Copyright (c) PyPTO Contributors.
// Draft reuse MLA, S=7, H=8, D=512, 128 keys. c0..6 own one row each.
// V0 and V1 decode complementary key tiles, then each owns four complete
// heads through the five softmax partitions, PV, inverse RoPE and OA input.
//   - Uniform 20xN64 WQ_A + 8xN64 WKV (no N=32 tail), 32-panel WQ_B (32xN128),
//     4 parallel HC_attn_fn Cubes (block & 7 == 7), 7 parallel HC Sinkhorn AIVs (c8..14 V1),
//     16 OA Cubes (c16..31) with C2V OAPipe -> 32 uniform N=160 OB Cubes (all preloaded!).
#pragma once

#include <pto/pto-inst.hpp>
#include "tensor.h"
#include "intrinsic.h"
#include <dsv41_k7/config.hpp>
#include <dsv41_k7/draft_if.hpp>
#include <dsv41_k7/moe_draft_local_contract.hpp>
#include <dsv41_k7/hc_scale.hpp>
#include "ascend_kernels/mla/kernel_support/sparse_dequant_vf.hpp"
#include "ascend_kernels/mla/reuse_qkv_vf.hpp"
#include "ascend_kernels/mla/reuse_output_vf.hpp"
#include "hc640_k7.hpp"

namespace dsv41_k7::draft::reuse_mla {

using LocalContract = dsv41_k7::DraftTailContract;

using namespace pto;
using BF = bfloat16_t;
using F8 = float8_e4m3_t;
using E8 = float8_e8m0_t;

#ifdef __DAV_VEC__
// 7-AIV (c8..14 V1, 1 row per AIV) Sinkhorn for Draft L0 (fresh 20 panels) and L1/L2 (cached 64 panels).
namespace coeff_fresh {
#define get_block_idx(args) (get_block_idx() - 8)
#define get_block_num(args) 7
#define kernel_entry draft_coeff_fresh_entry
#include "kernels/hc_sinkhorn.cpp"
#undef kernel_entry
#undef get_block_num
#undef get_block_idx
}  // namespace coeff_fresh

namespace coeff_cached {
#define get_block_idx(args) (get_block_idx() - 8)
#define get_block_num(args) 7
#define DSPARK_RESIDENT_HC_CACHED_PANELS 64
#define DSPARK_RESIDENT_HC_SQUARE_PADDING 1
#define kernel_entry draft_coeff_cached_entry
#include "kernels/hc_sinkhorn.cpp"
#undef kernel_entry
#undef DSPARK_RESIDENT_HC_SQUARE_PADDING
#undef DSPARK_RESIDENT_HC_CACHED_PANELS
#undef get_block_num
#undef get_block_idx
}  // namespace coeff_cached

namespace coeff_cached_moe {
#define get_block_idx(args) (get_block_idx() - 16)
#define get_block_num(args) 7
#define DSPARK_RESIDENT_HC_CACHED_PANELS 64
#define DSPARK_RESIDENT_HC_SQUARE_PADDING 1
#define kernel_entry draft_coeff_cached_moe_entry
#include "kernels/hc_sinkhorn.cpp"
#undef kernel_entry
#undef DSPARK_RESIDENT_HC_SQUARE_PADDING
#undef DSPARK_RESIDENT_HC_CACHED_PANELS
#undef get_block_num
#undef get_block_idx
}  // namespace coeff_cached_moe
#endif

// Descriptor indices matching DraftMlaPacket::descriptors[45] + hc[0] linear args[0..2].
enum Arg {
    X = 5,
    SX = 6,
    WQA = 7,
    SQA = 8,
    WKV = 9,
    SKV = 10,
    Q_PROJ = 11,
    KV_PROJ = 12,
    Q_NORM = 13,
    QB_X = 15,
    QB_SX = 16,
    WQB = 17,
    SQB = 18,
    QUERY = 19,
    KV_NORM = 20,
    COSINE = 21,
    SINE = 22,
    WINDOW_SLOTS = 23,
    WINDOW = 24,
    STATS = 27,
    SINK = 30,
    PAYLOAD = 31,
    SCALES = 32,
    WOA = 33,
    SWA = 34,
    QUANT = 35,
    SCALES_B = 36,
    WOB = 37,
    SWB = 38,
    WINDOW_INDICES = 40,
    RESIDUAL = 45,
    FUNCTION = 46,
    MIXES = 47,
};

struct View {
    const __gm__ uint64_t* mla;
    const __gm__ uint64_t* hc_lin;
};
using Args = const View&;

template <class T>
__aicore__ inline __gm__ T* data(Args args, Arg field)
{
    const uint64_t address = field >= RESIDUAL ? args.hc_lin[5 + field - RESIDUAL] : args.mla[field];
    return reinterpret_cast<__gm__ T*>(address);
}

template <class T, int R, int C, int Pitch = C>
using ND = GlobalTensor<T, Shape<1, 1, 1, R, C>, pto::Stride<R * Pitch, R * Pitch, R * Pitch, Pitch, 1>>;
template <class T, int R, int C>
using Vec = Tile<TileType::Vec, T, R, C>;

// Cluster ownership partition (32 clusters, 64 AIVs - Wave 2B uniform 32xN128 WQ_B + row QNorm):
//   - Stage 1: 20xN64 WQ_A + 8xN64 WKV (!hc_owner) || 4x HC_attn_fn_proj (c7,15,23,31)
//   - Stage 2: 8 row owners for fused QNorm+1017
//              || 7-AIV KV Window Publish (c16..22 V1)
//   - Stage 3: 32-Cube uniform N=128 WQ_B (ALL 32 Cubes!) + 8-AIV RoPE (c3,7,11,15,19,23,27,31 V0)
//              || early 7-AIV HC Sinkhorn (c8..14 V1)
//   - Stage 4: 7-Cluster Zero-GM-PARTS Window (c0..6) || Full WOA/WOB Preload (c7..31)
//   - Stage 5: 16-Cube WO_A (c16..31) + C2V OAPipe -> 32-Cube uniform N=160 WO_B!
__aicore__ inline bool hc_owner(int block) { return (block & 7) == 7; }
__aicore__ inline int panel(int block) { return block - (block >> 3); }
__aicore__ inline int qb_column(int block) { return block * 128; }
__aicore__ inline bool is_rope_tail(int block) { return (block & 3) == 3; }
__aicore__ inline bool window_owner(int block) { return block < kSpecDraftTokens; }       // c0..6 (7 tokens)
__aicore__ inline bool coeff_owner(int block) { return block >= 8 && block < 15; }        // c8..14 V1 (7 rows)
// One worker per row. c24 V0 supplies the physical padding row so
// every one of the eight QB readers' rows has a well-defined encoding.
__aicore__ inline bool norm_owner_v0(int block) { return block == 24; }
__aicore__ inline bool norm_owner_v1(int block) { return block >= 24 && block < 31; }
__aicore__ inline bool oa_owner(int block) { return block >= 16; }                        // c16..31 (16xN64)
__aicore__ inline int oa_tile(int block) { return block - 16; }
__aicore__ inline bool window_writer(int block) { return block >= 16 && block < 23; }     // c16..22 V1 (7 rows)
__aicore__ inline int ob_column(int block) { return block * 160; }                        // 32x160 = 5120

// Pipe & synchronization IDs (all strictly disjoint per direction).
constexpr int C2V = 0;
constexpr auto ONE = TileSplitAxis::TILE_NO_SPLIT;
// On L0 the producer may reach FIX before the V0 fresh-square reader
// has finished its last MTE2 load. TPipe reserves its first slot without
// waiting for a free credit. Keep both slots out of all HC and KV storage.
constexpr int QueryPipeUb = LocalContract::Ub::kQueryPipe;
constexpr int QuerySlot = 8 * 128 * sizeof(float);
using QBPipe = TPipe<C2V, Direction::DIR_C2V, QuerySlot, 2, 2, true>;
using OAPipe = TPipe<C2V, Direction::DIR_C2V, 8 * 128 * sizeof(float), 2, 2, true>;

enum LocalEdge {
    RawLocal = LocalContract::Intra::kRawLocal,
    NormReady = LocalContract::Intra::kNormReady,
    QueryReady = LocalContract::Intra::kQueryReady,
    H1ResLocal = LocalContract::Intra::kH1Residual,
    HcProjReady = LocalContract::Intra::kHcProjectionReady,
    WindowKvReady = LocalContract::Intra::kWindowKvReady,
    WindowScoreReady = LocalContract::Intra::kWindowScoreReady,
    WindowPHigh = LocalContract::Intra::kWindowPHigh,
    WindowPLow = LocalContract::Intra::kWindowPLow,
    PvReady = LocalContract::Intra::kPvReady,
    MergeReady = LocalContract::Intra::kMergeReady,
    LatentReady = LocalContract::Intra::kLatentReady,
};
enum CubeFfts {
    MergeLow = LocalContract::Ffts::k0,
    AllNorm = LocalContract::Ffts::k1,
    QueryPrefix = LocalContract::Ffts::k2,
    AllRaw = LocalContract::Ffts::k3,
    AllQueries = LocalContract::Ffts::k4,
    MergeHigh = LocalContract::Ffts::k5,
    LatentHigh = LocalContract::Ffts::k6,
    HcProjDone = LocalContract::Ffts::k7,
    LatentLow = LocalContract::Ffts::kCtxQuantDone,
};
enum VecFfts {
    FreshRmsDone = LocalContract::Ffts::kTapDone,
    CoeffDone = LocalContract::Ffts::kCtxQuantDone,
    WindowRows = LocalContract::Ffts::kVocabDone,
};

// ============================================================================
// L1 (512 KiB) & Window Geometry Constants
// ============================================================================
constexpr int LOCAL_H = 8;
constexpr int CUBE_HEADS = 16;
constexpr int DIM = 512;
constexpr int TILE_KEYS = 128;
constexpr int KEY_HALF = 64;
constexpr int HALF_BYTES = KEY_HALF * DIM * sizeof(BF);  // 65536 B

// Stage 1-3 (QA / QB / HC) L1 map - NO WideTail (uniform 32xN128 WQ_B!)
constexpr int QaBytes = LocalContract::L1::kQaBytes;                  // 327680
constexpr int QKV_X_BASE = LocalContract::L1::kQkvXBase;      // 337920
constexpr int QB_X_BASE = LocalContract::L1::kQbXBase;                   // 168 KiB (ends 193152 < 196608)
static_assert(QKV_X_BASE + 16 * (5120 + 160) <= 512 * 1024);
static_assert(1280 * 128 + 40 * 128 <= QB_X_BASE);

// Stage 4 (Window on c0..6) L1 map - 100% disjoint from QB [0..192K]!
constexpr int WOB_SOLO_BASE = LocalContract::L1::kWobSoloBase;
constexpr int SWB_SOLO_BASE = LocalContract::L1::kSwbSoloBase;           // 163840 (ends 168960 < 196608)
constexpr int WINDOW_Q_L1 = LocalContract::L1::kWindowQ;                 // 192 KiB (16*512*2 = 16384 -> 212992)
constexpr int WINDOW_P_L1 = LocalContract::L1::kWindowP;                 // 208 KiB (48*64*2 = 6144 -> 219136)
constexpr int WINDOW_KV_LO = LocalContract::L1::kWindowKvLo;                // 256 KiB (65536 -> 327680)
constexpr int WINDOW_KV_HI = LocalContract::L1::kWindowKvHi;                // 320 KiB (65536 -> 393216 <= 512 KiB!)
static_assert(SWB_SOLO_BASE + 32 * 160 <= WINDOW_Q_L1);
static_assert(WINDOW_Q_L1 + CUBE_HEADS * DIM * sizeof(BF) == WINDOW_P_L1);
static_assert(WINDOW_P_L1 + 48 * KEY_HALF * sizeof(BF) <= WINDOW_KV_LO);
static_assert(QB_X_BASE + 16 * (1280 + 40) <= WINDOW_KV_LO);
static_assert(WINDOW_KV_HI + HALF_BYTES <= 512 * 1024);

// Stage 5 (OA + OB on c16..31, OB on c0..15) L1 map
constexpr int WOA_BASE = 0;
constexpr int SWA_BASE = LocalContract::L1::kSwaBase;                 // 262144 (ends 270336)
constexpr int WOB_OA_BASE = LocalContract::L1::kWobOaBase;    // 270336
constexpr int SWB_OA_BASE = LocalContract::L1::kSwbOaBase;  // 434176 (ends 439296)
constexpr int ACT_BASE = LocalContract::L1::kActBase;    // 439296
constexpr int SACT_BASE = LocalContract::L1::kSactBase;     // 504832 (ends 506880 <= 524288)
static_assert(SACT_BASE + 2048 <= 512 * 1024);

// HC linear projection L1 map (4 HC owners: c7, c15, c23, c31)
constexpr int HC_K = 640;
constexpr int HC_PARTS = 8;
constexpr int HC_PRIMED = 5;
constexpr int QbSuffix = 416 * 1024;
constexpr int QbLead = 2 * 256 * 128;
constexpr int QbRest = 3 * 256 * 128;
constexpr int QbCodes = QbLead;
static_assert(QbSuffix + QbRest == 512 * 1024);
static_assert(QKV_X_BASE + 16 * (5120 + 160) <= QbSuffix);
static_assert(QbCodes + 40 * 128 <= 3 * 512 * 64);
static_assert(WINDOW_KV_HI + HALF_BYTES <= QbSuffix);
constexpr int HC_INPUT_BYTES = 16 * HC_K * sizeof(float);
constexpr int HC_WEIGHT_BYTES = 32 * HC_K * sizeof(float);
constexpr int HC_WEIGHT_BASE = LocalContract::L1::kHcWeightBase;
static_assert(HC_WEIGHT_BASE + HC_PRIMED * HC_WEIGHT_BYTES <= 512 * 1024);
static_assert(HC_WEIGHT_BASE + 4 * HC_WEIGHT_BYTES <= QbSuffix);

// Shared UB addresses between Cube and Vec (c0..6)
constexpr int PV_4_UB = LocalContract::Ub::kPv4;                      // 8 * 512 * 4 = 16384 B (rows 0..3 = part 4)
constexpr int PV_01_UB = LocalContract::Ub::kPv01;                     // 8 * 512 * 4 = 16384 B (rows 0..3 = part 0, 4..7 = part 1)
constexpr int PV_23_UB = LocalContract::Ub::kPv23;                     // 8 * 512 * 4 = 16384 B (rows 0..3 = part 2, 4..7 = part 3)
constexpr int SCORE_UB = LocalContract::Ub::kScore;                     // 16 * 64 * 4 = 4096 B

// ============================================================================
// CUBE SIDE
// ============================================================================
