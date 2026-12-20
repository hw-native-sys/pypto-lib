// Copyright (c) PyPTO Contributors.
// Standalone 950DT native routed FP4 GEMMs with exact FP8 components.
#define MX4_L1_STAGES 4
#define MX4_BALANCED_W13 1
#define MX4_EARLY_W13 1
#define MX4_EARLY_W2 1
#define MX4_BALANCE_K192 1
#define MX4_FOLD_W2_SPLIT 1
#define MX4_FOLD_VECTOR_SCALE 1
#define MX4_W2_K384 1
#define MX4_W2_BULK 1
#define MX4_PAIR_W13 1
#define MX4_PAIR_W13_WIDE 1
#define MX4_DELAY_RELEASE 1
#define MX4_E3_INPUT_NO_DRAIN 1
#define MX4_E4_PAIR_SCALE 1
#define MX4_E4_WHOLE_BEFORE_JOIN 1
#define MX4_LOW_ROUTE_PAIR 1
#define MX4_E4_ALIGN 1
#define MX4_E5_SCHEDULE 1
#define MX4_W2_NZ_ACT 1
#include "routed_mx4_epilogue.hpp"

namespace native_mx4 {
using namespace mk2_fused;
using F4 = float4_e2m1x2_t;

constexpr int Components = 6;
constexpr int Rows = 48;
constexpr int TokenRows = Rows / Components;
constexpr int KStep = 256;
#ifndef MX4_WEIGHT_BURST
#define MX4_WEIGHT_BURST 0
#endif
#ifndef MX4_SCALE_BURST
#define MX4_SCALE_BURST 0
#endif
#ifndef MX4_L1_STAGES
#define MX4_L1_STAGES 2
#endif
#ifndef MX4_EARLY_W13
#define MX4_EARLY_W13 0
#endif
#ifndef MX4_EARLY_W2
#define MX4_EARLY_W2 0
#endif
#ifndef MX4_W2_DURING_W13_TAIL
#define MX4_W2_DURING_W13_TAIL 0
#endif
#ifndef MX4_W2_TAIL_EXPERTS
#define MX4_W2_TAIL_EXPERTS 1
#endif
#ifndef MX4_DELAY_RELEASE
#define MX4_DELAY_RELEASE 0
#endif
#ifndef MX4_AIV_PREFETCH
#define MX4_AIV_PREFETCH 0
#endif
#ifndef MX4_N320_K128
#define MX4_N320_K128 0
#endif
#ifndef MX4_BALANCED_W13
#define MX4_BALANCED_W13 0
#endif
#ifndef MX4_BALANCE_K192
#define MX4_BALANCE_K192 0
#endif
#ifndef MX4_FOLD_W2_SPLIT
#define MX4_FOLD_W2_SPLIT 0
#endif
#ifndef MX4_FOLD_VECTOR_SCALE
#define MX4_FOLD_VECTOR_SCALE 0
#endif
#ifndef MX4_EARLY_SHARED
#define MX4_EARLY_SHARED 0
#endif
#ifndef MX4_W2_K384
#define MX4_W2_K384 0
#endif
#ifndef MX4_W2_STEP_OVERRIDE
#define MX4_W2_STEP_OVERRIDE 0
#endif
#ifndef MX4_W2_BULK
#define MX4_W2_BULK 0
#endif
#ifndef MX4_W2_NZ_ACT
#define MX4_W2_NZ_ACT 0
#endif
#ifndef MX4_W2_ACT_AHEAD
#define MX4_W2_ACT_AHEAD 0
#endif
#ifndef MX4_PAIR_W13
#define MX4_PAIR_W13 0
#endif
#ifndef MX4_PAIR_W13_WIDE
#define MX4_PAIR_W13_WIDE 0
#endif
#ifndef MX4_W13_INPUT_STRIPES
#define MX4_W13_INPUT_STRIPES 0
#endif
#ifndef MX4_E3_SHORT_HEAD
#define MX4_E3_SHORT_HEAD 0
#endif
#ifndef MX4_E3_INPUT_NO_DRAIN
#define MX4_E3_INPUT_NO_DRAIN 0
#endif
#ifndef MX4_E4_WHOLE_BEFORE_JOIN
#define MX4_E4_WHOLE_BEFORE_JOIN 0
#endif
#ifndef MX4_E4_PAIR_SCALE
#define MX4_E4_PAIR_SCALE 0
#endif
#ifndef MX4_VALID_M36
#define MX4_VALID_M36 0
#endif

constexpr int L1Stages = MX4_L1_STAGES;
constexpr int ActiveRows = MX4_VALID_M36 ? 36 : Rows;
constexpr int ActiveTokens = ActiveRows / Components;
template <int K, int N>
constexpr int weight_k_step = K == W2_K && MX4_W2_STEP_OVERRIDE ? MX4_W2_STEP_OVERRIDE :
                              K == W2_K && MX4_W2_K384 ? 384 :
                              K == D && N == 288 ? (MX4_BALANCE_K192 ? 192 : 128) :
                              K == D && MX4_N320_K128 && N == 320 ? 128 : KStep;
constexpr int BalanceN = 288;
constexpr int BalancePanels = 8;
constexpr int PanelScaleLane = 96;
constexpr int PanelScaleBytes = BalancePanels*2*PanelScaleLane;
constexpr int BalanceScratchBase = 5*Rows*W2_K/2;
constexpr int BalanceLookupOffset = 1536;
constexpr int TokenMapBytes = 256;

__aicore__ inline bool balanced_geometry(int used, int& panels, int& large) {
    panel_geometry(used, panels, large);
    if (MX4_BALANCED_W13 && (used == 4 || used == 8)) {
        panels = BalancePanels;
        large = 0;
        return true;
    }
    return false;
}

// E2 uses four N192 panels and twelve N128 panels per expert. E1
// uses eighteen N128 panels. Every panel and its local AIV handoff
// remain on a 64-column E8M0 scale-pair boundary.
__aicore__ inline bool low_route_geometry(int used, int& panels) {
    if (used == 1 || used == 2) {
        panels = used == 1 ? 18 : 16;
        return true;
    }
    return false;
}

__aicore__ inline bool low_wide_panel(int used, int panel) {
    return used == 2 && panel < 4;
}

__aicore__ inline int low_panel_col(int used, int panel) {
    return used == 1 ? panel*128 :
           panel < 4 ? panel*192 : 4*192 + (panel-4)*128;
}

static_assert(18*128 == W2_K && 4*192 + 12*128 == W2_K);

struct E5Panel {
    int slot;
    int col;
    bool wide;
};

__aicore__ inline E5Panel e5_panel(int job) {
    // Three experts have six N384 jobs. The other two have one N384
    // and six N320 jobs. Every expert covers 2304 columns exactly once.
    if (job < 18) return {job / 6, (job % 6)*384, true};
    const int reduced = job - 18;
    const int panel = reduced % 7;
    return {3 + reduced / 7, panel == 0 ? 0 : 384 + (panel-1)*320, panel == 0};
}

static_assert(6*384 == W2_K && 384 + 6*320 == W2_K);
constexpr int E5Jobs = 3*6 + 2*7;
static_assert(E5Jobs == W2_PANELS);
template <int N>
constexpr uint64_t w13_up_address = N == 384 ? 81920 : 65536;
static_assert(48*384*4 <= w13_up_address<384> && w13_up_address<384> + 48*384*4 <= 256*1024);

static_assert(L1Stages == 2 || L1Stages == 4);
#ifdef MX4_STRIDED_FALLBACK
constexpr int X4 = 16, S4 = 17, H4 = 18, HS4 = 19, SyncBuf = 20, WireRow = 21, SoftSync = 22;
constexpr int PanelDone = 10, Wake = 11, Release = 15;
#else
constexpr int X4 = 16, S4 = 17, H4 = 18, HS4 = 19, WireRow = 20;
constexpr int Wake = 11, Release = 15;
#endif
constexpr uint64_t WeightL1 = 135168;
constexpr uint64_t ScaleL1 = 225280 + (L1Stages-2)*40960;
constexpr uint64_t GateRaw = 0, UpRaw = 36864;
constexpr uint64_t Reduced = 147456, ReducePitch = 12288, Epilogue = 172032;
constexpr uint64_t W2Raw = 0, W2Reduced = 32768;

#include "routed_mx4_exact_w2.hpp"

template <int K> constexpr int scale_pitch = (K / 32 + 31) / 32 * 32;

#ifdef MX4_PHASE_TRACE
constexpr int PHASE_WORDS = 32;

__aicore__ inline void save_phases(__gm__ int64_t* args, int row, const uint64_t* ticks) {
    // Expert slot four is unused by E=1..4 and is disjoint from
    // the panel-scale scratch and indices stored in slot five.
    auto* trace = reinterpret_cast<__gm__ uint64_t*>(
        ptr_of<uint8_t>(args, H4) + 4*Rows*W2_K/2);
    for (int i = 0; i < PHASE_WORDS; ++i) {
        trace[row*PHASE_WORDS+i] = ticks[i];
    }
    dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
    dsb(DSB_DDR);
}
#define PHASE_INIT() uint64_t phases[PHASE_WORDS] = {}; PHASE(0)
#ifdef MX4_PIPE_MARKS
#define PHASE(index) do { bisheng::cce::mark_stamp<PIPE_S>(160 + (index)); phases[index] = get_sys_cnt(); } while (false)
#else
#define PHASE(index) phases[index] = get_sys_cnt()
#endif
#define PHASE_SAVE(row) save_phases(args, row, phases)
#define PHASE_BUFFER phases
#else
#define PHASE_INIT() ((void)0)
#define PHASE(index) ((void)0)
#define PHASE_SAVE(row) ((void)0)
#define PHASE_BUFFER nullptr
#endif

#ifdef MX4_STRIDED_FALLBACK
__attribute__((noinline))
static __aicore__ void soft_mix_barrier(__gm__ uint8_t* buf, int phase, int block, int role, int workers) {
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
    auto* base = buf + static_cast<int64_t>(phase) * 96 * 64;
    auto* mine = reinterpret_cast<__gm__ int32_t*>(base + (role * 32 + block) * 64);
    st_dev(static_cast<int32_t>(1), mine, static_cast<int16_t>(0));
    dsb(DSB_DDR);
    #pragma clang loop unroll(disable)
    for (int r = 0; r < 3; ++r) {
        #pragma clang loop unroll(disable)
        for (int b = 0; b < workers; ++b) {
            auto* peer = reinterpret_cast<__gm__ int32_t*>(base + (r * 32 + b) * 64);
            while (ld_dev(peer, static_cast<int16_t>(0)) == 0) {
            }
        }
    }
    dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
    dsb(DSB_DDR);
    pipe_barrier(PIPE_ALL);
}
#endif

#if defined(__DAV_CUBE__)

template <int K>
__aicore__ inline void load_activation(__gm__ uint8_t* data, __gm__ uint8_t* scales, bool native_zz = false, uint64_t activation_l1 = 0, bool native_nz = false) {
    constexpr int Groups = K / 32;
    using Mat = Tile<TileType::Mat, F4, Rows, K, BLayout::ColMajor, ActiveRows, K, SLayout::RowMajor, 512>;
    using MatScale = Tile<TileType::Mat, E8, Rows, Groups, BLayout::RowMajor, ActiveRows, Groups, SLayout::RowMajor, 32>;
    using GM = GlobalTensor<F4, Shape<1, 1, 1, ActiveRows, K>, pto::Stride<Rows*K, Rows*K, Rows*K, K, 1>, Layout::ND>;
    using GMS = GlobalTensor<E8, Shape<1, 1, ActiveRows, Groups/2, 2>,
                             pto::Stride<Rows*scale_pitch<K>, Rows*scale_pitch<K>, scale_pitch<K>, 2, 1>,
                             Layout::MX_A_ND>;
    Mat mat; TASSIGN(mat, activation_l1);
    MatScale mat_s; TASSIGN(mat_s, activation_l1 + Rows*K/2);
    GM gm(reinterpret_cast<__gm__ F4*>(data));
    if constexpr (MX4_W2_NZ_ACT && K == W2_K) {
        if (native_nz) {
            constexpr int Bytes = Rows*K/2;
            using Raw = Tile<TileType::Mat, uint8_t, 1, Bytes, BLayout::RowMajor,
                             1, Bytes, SLayout::NoneBox, 512>;
            using RawGm = GlobalTensor<uint8_t, Shape<1,1,1,1,Bytes>,
                                        pto::Stride<Bytes,Bytes,Bytes,Bytes,1>, Layout::ND>;
            Raw packed; TASSIGN(packed, activation_l1);
            RawGm src(data);
            TLOAD(packed, src);
        } else {
            TLOAD(mat, gm);
        }
    } else {
        TLOAD(mat, gm);
    }
    if (native_zz) {
        using GZZ = GlobalTensor<E8, TileShape2D<E8, Rows, Groups, Layout::MX_A_ZZ>,
                                 BaseShape2D<E8, Rows, Groups, Layout::MX_A_ZZ>, Layout::MX_A_ZZ>;
        GZZ packed(reinterpret_cast<__gm__ E8*>(scales));
        TLOAD(mat_s, packed);
    } else {
        GMS gm_s(reinterpret_cast<__gm__ E8*>(scales));
        TLOAD(mat_s, gm_s);
    }
}

template <int K, int N, int GlobalN, int KTile = weight_k_step<K, N>>
struct WeightDma {
    static constexpr int StepK = KTile;
    static constexpr int FullSteps = K/StepK;
    static constexpr int TailK = K%StepK;
    static constexpr int Steps = FullSteps + (TailK != 0);
    static constexpr bool Whole = MX4_W2_BULK && K == W2_K;
    static_assert(TailK%64 == 0 && (Whole || FullSteps >= L1Stages));
    static_assert(!Whole || (StepK%64 == 0 && TailK == 0 && N*StepK/2 <= 65536));
    static constexpr int Groups = K / 32;
    static constexpr int StepBytes = N * StepK / 2;
    static constexpr bool Contiguous = MX4_WEIGHT_BURST & (K == D ? 1 : 2);
    static constexpr int Bursts = Contiguous ? 1 : StepK/64;
    static constexpr int BurstBytes = StepBytes / Bursts;
    static constexpr int WeightPitch = Contiguous ? StepBytes : StepK*GlobalN/2;
    static constexpr int DmaPitch = Contiguous ? StepBytes : GlobalN*32;
    static constexpr int ScaleBytes = Groups*N;
    using Raw = Tile<TileType::Mat, uint8_t, Bursts, BurstBytes, BLayout::RowMajor,
                     Bursts, BurstBytes, SLayout::NoneBox, 512>;
    using RawScale = Tile<TileType::Mat, uint8_t, 1, ScaleBytes, BLayout::RowMajor, 1, ScaleBytes,
                          SLayout::NoneBox, 512>;
    using GMRawScale = GlobalTensor<uint8_t, Shape<1, 1, 1, 1, ScaleBytes>,
                                    pto::Stride<ScaleBytes, ScaleBytes, ScaleBytes, ScaleBytes, 1>,
                                    Layout::ND>;
    using MatSB = Tile<TileType::Mat, E8, Groups, N, BLayout::ColMajor, Groups, N, SLayout::ColMajor, 32>;
    using GMB = GlobalTensor<uint8_t, Shape<1, 1, 1, Bursts, BurstBytes>,
                             pto::Stride<WeightPitch, WeightPitch, WeightPitch, DmaPitch, 1>,
                             Layout::ND>;
    using GMSB = GlobalTensor<E8, TileShape2D<E8, Groups, N, Layout::MX_B_NN>,
                              BaseShape2D<E8, Groups, N, Layout::MX_B_NN>, Layout::MX_B_NN>;
    __aicore__ static void load(__gm__ uint8_t* panel, int step, int l1_slot,
                                uint64_t weight_l1 = WeightL1) {
        if constexpr (TailK > 0) {
            if (step == FullSteps) {
                constexpr int TailRows = Contiguous ? 1 : TailK/64;
                constexpr int TailCols = (TailK*N/2)/TailRows;
                using TailRaw = Tile<TileType::Mat, uint8_t, TailRows, TailCols, BLayout::RowMajor,
                                     TailRows, TailCols, SLayout::NoneBox, 512>;
                using TailGm = GlobalTensor<uint8_t, Shape<1,1,1,TailRows,TailCols>,
                                             pto::Stride<WeightPitch,WeightPitch,WeightPitch,DmaPitch,1>, Layout::ND>;
                TailRaw tail; TASSIGN(tail, weight_l1 + l1_slot*StepBytes);
                TailGm remaining(panel + step*WeightPitch);
                TLOAD<TLoadL2Hint::NotAllocDrop>(tail, remaining);
                return;
            }
        }
        Raw raw; TASSIGN(raw, weight_l1 + l1_slot*StepBytes);
        GMB gm(panel + step*WeightPitch);
        TLOAD<TLoadL2Hint::NotAllocDrop>(raw, gm);
    }

    __aicore__ static __gm__ uint8_t* panel(__gm__ uint8_t* weight, int col) {
        return weight + col*(Contiguous ? K/2 : 32);
    }

    template <bool Signal, int PrimeStages = L1Stages>
    __aicore__ static void prime(__gm__ uint8_t* weight, __gm__ E8* scales, int col,
                                 uint64_t weight_l1 = WeightL1, uint64_t scale_l1 = ScaleL1) {
        MatSB mat_sb; TASSIGN(mat_sb, scale_l1);
        if constexpr (MX4_SCALE_BURST) {
            RawScale raw_scales; TASSIGN(raw_scales, scale_l1);
            GMRawScale gm_scales(reinterpret_cast<__gm__ uint8_t*>(scales));
            TLOAD<TLoadL2Hint::NotAllocDrop>(raw_scales, gm_scales);
        } else {
            GMSB gm_sb(scales);
            TLOAD<TLoadL2Hint::NotAllocDrop>(mat_sb, gm_sb);
        }
        auto* base = panel(weight, col);
        if constexpr (Whole) {
            static_assert(!Signal);
            // Down-projection K64 slabs are adjacent in the original N160 panel.
            using Batch = Tile<TileType::Mat, uint8_t, Steps, StepBytes,
                               BLayout::RowMajor, Steps, StepBytes, SLayout::NoneBox, 512>;
            using BatchGM = GlobalTensor<uint8_t, Shape<1,1,1,Steps,StepBytes>,
                                            pto::Stride<K*N/2,K*N/2,K*N/2,StepBytes,1>, Layout::ND>;
            Batch all; TASSIGN(all, weight_l1);
            BatchGM gm(base);
            TLOAD<TLoadL2Hint::NotAllocDrop>(all, gm);
        } else {
            for (int step = 0; step < PrimeStages; ++step) {
                load(base, step, step, weight_l1);
                if constexpr (Signal) {
                    set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(step));
                }
            }
        }
    }
};

template <int K, int N, int GlobalN>
__aicore__ inline void gemm(__gm__ uint8_t* weight, __gm__ E8* scales, int col,
                           uint64_t result_addr, bool primed = false, uint64_t weight_l1 = WeightL1,
                           uint64_t scale_l1 = ScaleL1, uint64_t activation_l1 = 0) {
    using Dma = WeightDma<K, N, GlobalN>;
    constexpr int Groups = K/32;
    constexpr int StepK = Dma::StepK;
    constexpr int StepBytes = Dma::StepBytes;
    constexpr int RightBanks = StepBytes <= 32768 ? 2 : 1;
    using MatA = Tile<TileType::Mat, F4, Rows, K, BLayout::ColMajor, ActiveRows, K, SLayout::RowMajor, 512>;
    using MatSA = Tile<TileType::Mat, E8, Rows, Groups, BLayout::RowMajor, ActiveRows, Groups, SLayout::RowMajor, 32>;
    using MatB = Tile<TileType::Mat, F4, StepK, N, BLayout::RowMajor, StepK, N, SLayout::ColMajor, 512>;
    using MatSB = typename Dma::MatSB;
    using Left = TileLeft<F4, Rows, StepK, ActiveRows, StepK>;
    using Right = TileRight<F4, StepK, N>;
    using SA = TileLeftScale<E8, Rows, StepK/32, ActiveRows, StepK/32>;
    using SB = TileRightScale<E8, StepK/32, N>;
    using Acc = TileAcc<float, Rows, N, ActiveRows, N>;

    MatA mat_a; TASSIGN(mat_a, activation_l1);
    MatSA mat_sa; TASSIGN(mat_sa, activation_l1 + Rows*K/2);
    MatSB mat_sb; TASSIGN(mat_sb, scale_l1);
    if constexpr (Dma::Whole) {
        // The producer posted this event before queuing the next expert.
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
    } else if (!primed) {
        Dma::template prime<true>(weight, scales, col, weight_l1, scale_l1);
    } else {
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
    }
    auto* panel_weight = Dma::panel(weight, col);
    Acc acc; TASSIGN(acc, result_addr);
    for (int step = 0; step < Dma::FullSteps; ++step) {
        const int bank = step & 1;
        const int l1_slot = Dma::Whole ? step : step % L1Stages;
        const event_t ev = static_cast<event_t>(bank);
        const event_t ready = static_cast<event_t>(l1_slot);
        MatB mat_b; TASSIGN(mat_b, weight_l1 + l1_slot * StepBytes);
        Left a; TASSIGN(a, bank * 32768);
        Right b; TASSIGN(b, (bank % RightBanks) * 32768);
        SA sa; TASSIGN(sa, GetScaleAddr(a.data()));
        SB sb; TASSIGN(sb, GetScaleAddr(b.data()));
        if (step >= RightBanks) {
            wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>((step-RightBanks) & 1));
        }
        if constexpr (!Dma::Whole) {
            if (!primed || step >= L1Stages) {
                wait_flag(PIPE_MTE2, PIPE_MTE1, ready);
            }
        }
        TEXTRACT(a, mat_a, 0, step*StepK);
        TEXTRACT(sa, mat_sa, 0, step*(StepK/32));
        TEXTRACT(b, mat_b, 0, 0);
        TEXTRACT(sb, mat_sb, step*(StepK/32), 0);
        set_flag(PIPE_MTE1, PIPE_M, ev);
        if constexpr (!Dma::Whole) {
            if (step + L1Stages < Dma::Steps) {
                set_flag(PIPE_MTE1, PIPE_MTE2, ready);
                wait_flag(PIPE_MTE1, PIPE_MTE2, ready);
                Dma::load(panel_weight, step+L1Stages, l1_slot, weight_l1);
                set_flag(PIPE_MTE2, PIPE_MTE1, ready);
            }
        }
        wait_flag(PIPE_MTE1, PIPE_M, ev);
        if (step == 0) {
            TMATMUL_MX(acc, a, sa, b, sb);
        } else {
            TMATMUL_MX(acc, acc, a, sa, b, sb);
        }
        if (step + RightBanks < Dma::Steps) {
            set_flag(PIPE_M, PIPE_MTE1, ev);
        }
    }
    if constexpr (Dma::TailK > 0) {
        constexpr int Tail = Dma::TailK;
        constexpr int Step = Dma::FullSteps;
        constexpr int Bank = Step & 1;
        static_assert(Step%L1Stages == 2 && Bank == 0 && RightBanks == 2);
        using B = Tile<TileType::Mat, F4, Tail, N, BLayout::RowMajor, Tail, N, SLayout::ColMajor, 512>;
        using LeftTail = TileLeft<F4, Rows, Tail, ActiveRows, Tail>;
        using RightTail = TileRight<F4, Tail, N>;
        using ScaleATail = TileLeftScale<E8, Rows, Tail/32, ActiveRows, Tail/32>;
        using ScaleBTail = TileRightScale<E8, Tail/32, N>;
        B b_src; TASSIGN(b_src, weight_l1 + (Step%L1Stages)*StepBytes);
        LeftTail a; TASSIGN(a, Bank*32768);
        RightTail b; TASSIGN(b, (Bank%RightBanks)*32768);
        ScaleATail sa; TASSIGN(sa, GetScaleAddr(a.data()));
        ScaleBTail sb; TASSIGN(sb, GetScaleAddr(b.data()));
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        TEXTRACT(a, mat_a, 0, Step*StepK);
        TEXTRACT(sa, mat_sa, 0, Step*(StepK/32));
        TEXTRACT(b, b_src, 0, 0);
        TEXTRACT(sb, mat_sb, Step*(StepK/32), 0);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
        TMATMUL_MX(acc, acc, a, sa, b, sb);
    }
    if constexpr (Dma::Whole) {
        // Readout waits for Cube. MTE2 may still be filling the other bank.
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID7);
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID7);
    } else {
        pipe_barrier(PIPE_ALL);
    }
}

template <int N, int KTile>
struct PairW13Config {
    using Dma = WeightDma<D, N, W2_K, KTile>;
    static constexpr uint64_t UpWeight = WeightL1 + L1Stages*Dma::StepBytes;
    static constexpr uint64_t GateScale = UpWeight + L1Stages*Dma::StepBytes;
    static constexpr uint64_t UpScale = GateScale + Dma::ScaleBytes;
    static_assert(UpScale + Dma::ScaleBytes <= 512*1024);
    static_assert(Dma::StepBytes <= 32768);
};

template <int N, int KTile = weight_k_step<D, N>>
__aicore__ inline void prime_w13_pair(__gm__ uint8_t* weight, __gm__ E8* scales, int col) {
    using Layout = PairW13Config<N, KTile>;
    using Dma = typename Layout::Dma;
    constexpr int Head = MX4_E3_SHORT_HEAD && N == 256 ? 2 : L1Stages;
    Dma::template prime<false, Head>(weight, scales + col*(D/32), col, WeightL1, Layout::GateScale);
    Dma::template prime<false, Head>(weight + D*W2_K/2, scales + (W2_K+col)*(D/32), col,
                                     Layout::UpWeight, Layout::UpScale);
}

template <int N, int KTile = weight_k_step<D, N>>
__aicore__ inline void w13_pair_gemm(__gm__ uint8_t* weight, __gm__ E8* scales, int col, bool primed) {
    using Layout = PairW13Config<N, KTile>;
    using Dma = typename Layout::Dma;
    constexpr int G = D/32;
    constexpr int Step = Dma::StepK;
    constexpr int Packet = Dma::StepBytes;
    constexpr int Steps = Dma::Steps;
    constexpr int FullSteps = Dma::FullSteps;
    using MatA = Tile<TileType::Mat, F4, Rows, D, BLayout::ColMajor, ActiveRows, D, SLayout::RowMajor, 512>;
    using MatSA = Tile<TileType::Mat, E8, Rows, G, BLayout::RowMajor, ActiveRows, G, SLayout::RowMajor, 32>;
    using MatB = Tile<TileType::Mat, F4, Step, N, BLayout::RowMajor, Step, N, SLayout::ColMajor, 512>;
    using MatSB = typename Dma::MatSB;
    using Left = TileLeft<F4, Rows, Step, ActiveRows, Step>;
    using Right = TileRight<F4, Step, N>;
    using SA = TileLeftScale<E8, Rows, Step/32, ActiveRows, Step/32>;
    using SB = TileRightScale<E8, Step/32, N>;
    using Acc = TileAcc<float, Rows, N, ActiveRows, N>;
    MatA a_src; TASSIGN(a_src, 0);
    MatSA sa_src; TASSIGN(sa_src, Rows*D/2);
    MatSB gate_s; TASSIGN(gate_s, Layout::GateScale);
    MatSB up_s; TASSIGN(up_s, Layout::UpScale);
    Acc gate; TASSIGN(gate, 0);
    Acc up; TASSIGN(up, w13_up_address<N>);
    auto* gate_w = Dma::panel(weight, col);
    auto* up_w = Dma::panel(weight + D*W2_K/2, col);
    if (!primed) {
        prime_w13_pair<N, KTile>(weight, scales, col);
    }
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
    constexpr int Head = MX4_E3_SHORT_HEAD && N == 256 ? 2 : L1Stages;
    for (int step = Head; step < L1Stages; ++step) {
        Dma::load(gate_w, step, step, WeightL1);
        Dma::load(up_w, step, step, Layout::UpWeight);
        set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(step));
    }

    for (int step = 0; step < FullSteps; ++step) {
        const int bank = step & 1;
        const int slot = step % L1Stages;
        const int k = step*Step;
        const int g = k/32;
        const event_t weight_ready = static_cast<event_t>(slot);
        const event_t left_free = static_cast<event_t>(2+bank);
        Left a; TASSIGN(a, bank*32768);
        SA sa; TASSIGN(sa, GetScaleAddr(a.data()));
        Right bg; TASSIGN(bg, 0);
        Right bu; TASSIGN(bu, 32768);
        SB sg; TASSIGN(sg, GetScaleAddr(bg.data()));
        SB su; TASSIGN(su, GetScaleAddr(bu.data()));
        MatB wg; TASSIGN(wg, WeightL1+slot*Packet);
        MatB wu; TASSIGN(wu, Layout::UpWeight+slot*Packet);

        if (step >= Head) {
            wait_flag(PIPE_MTE2, PIPE_MTE1, weight_ready);
        }
        if (step >= 2) {
            wait_flag(PIPE_M, PIPE_MTE1, left_free);
        }
        TEXTRACT(a, a_src, 0, k);
        TEXTRACT(sa, sa_src, 0, g);
        if (step > 0) {
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
        }
        TEXTRACT(bg, wg, 0, 0);
        TEXTRACT(sg, gate_s, g, 0);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
        if (step == 0) {
            TMATMUL_MX(gate, a, sa, bg, sg);
        } else {
            TMATMUL_MX(gate, gate, a, sa, bg, sg);
        }
        if (step+1 < Steps) {
            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
        }
        if (step > 0) {
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
        }
        TEXTRACT(bu, wu, 0, 0);
        TEXTRACT(su, up_s, g, 0);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
        if (step+L1Stages < Steps) {
            set_flag(PIPE_MTE1, PIPE_MTE2, weight_ready);
            wait_flag(PIPE_MTE1, PIPE_MTE2, weight_ready);
            Dma::load(gate_w, step+L1Stages, slot, WeightL1);
            Dma::load(up_w, step+L1Stages, slot, Layout::UpWeight);
            set_flag(PIPE_MTE2, PIPE_MTE1, weight_ready);
        }
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
        if (step == 0) {
            TMATMUL_MX(up, a, sa, bu, su);
        } else {
            TMATMUL_MX(up, up, a, sa, bu, su);
        }
        if (step+1 < Steps) {
            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
        }
        if (step+2 < Steps) {
            set_flag(PIPE_M, PIPE_MTE1, left_free);
        }
    }
    if constexpr (Dma::TailK > 0) {
        constexpr int Tail = Dma::TailK;
        constexpr int TailStep = Dma::FullSteps;
        constexpr int Slot = TailStep%L1Stages;
        static_assert(Slot == 2 && (TailStep & 1) == 0);
        using B = Tile<TileType::Mat, F4, Tail, N, BLayout::RowMajor, Tail, N, SLayout::ColMajor, 512>;
        using A = TileLeft<F4, Rows, Tail, ActiveRows, Tail>;
        using RB = TileRight<F4, Tail, N>;
        using AS = TileLeftScale<E8, Rows, Tail/32, ActiveRows, Tail/32>;
        using BS = TileRightScale<E8, Tail/32, N>;
        B wg; TASSIGN(wg, WeightL1+Slot*Packet);
        B wu; TASSIGN(wu, Layout::UpWeight+Slot*Packet);
        A a; TASSIGN(a, 0);
        AS sa; TASSIGN(sa, GetScaleAddr(a.data()));
        RB bg; TASSIGN(bg, 0);
        RB bu; TASSIGN(bu, 32768);
        BS sg; TASSIGN(sg, GetScaleAddr(bg.data()));
        BS su; TASSIGN(su, GetScaleAddr(bu.data()));

        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        TEXTRACT(a, a_src, 0, TailStep*Step);
        TEXTRACT(sa, sa_src, 0, TailStep*(Step/32));
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
        TEXTRACT(bg, wg, 0, 0);
        TEXTRACT(sg, gate_s, TailStep*(Step/32), 0);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
        TMATMUL_MX(gate, gate, a, sa, bg, sg);

        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
        TEXTRACT(bu, wu, 0, 0);
        TEXTRACT(su, up_s, TailStep*(Step/32), 0);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
        TMATMUL_MX(up, up, a, sa, bu, su);
    }
    pipe_barrier(PIPE_ALL);
}

template <int N, int LeftWidth = 128, int KTile = weight_k_step<D, N>, bool ForcePair = false>
__aicore__ inline void w13(__gm__ uint8_t* w, __gm__ E8* s, int col, bool more, bool primed,
                           bool paired = false) {
    using Acc = TileAcc<float, Rows, N, ActiveRows, N>;
    using Vec0 = Tile<TileType::Vec, float, Rows, LeftWidth, BLayout::RowMajor, Rows, LeftWidth, SLayout::NoneBox, 512>;
    using Vec1 = Tile<TileType::Vec, float, Rows, N-LeftWidth, BLayout::RowMajor, Rows, N-LeftWidth, SLayout::NoneBox, 512>;
    if constexpr (ForcePair || (MX4_PAIR_W13 && N == 256) || (MX4_PAIR_W13_WIDE && N == BalanceN) ||
                  (MX4_LOW_ROUTE_PAIR && (N == 128 || N == 192))) {
        if (paired) {
            w13_pair_gemm<N, KTile>(w, s, col, primed);
        } else {
            gemm<D, N, W2_K>(w, s + col*(D/32), col, 0, primed);
            gemm<D, N, W2_K>(w + D*W2_K/2, s + (W2_K+col)*(D/32), col, 65536);
        }
    } else {
        gemm<D, N, W2_K>(w, s + col*(D/32), col, 0, primed);
        gemm<D, N, W2_K>(w + D*W2_K/2, s + (W2_K+col)*(D/32), col, 65536);
    }
    Acc gate; TASSIGN(gate, 0);
    Acc up; TASSIGN(up, w13_up_address<N>);
    Vec0 lo; Vec1 hi;
    TASSIGN(lo, GateRaw); TASSIGN(hi, GateRaw);
    TEXTRACT<Vec0, Acc, AccToVecMode::SingleModeVec0>(lo, gate, 0, 0);
    TEXTRACT<Vec1, Acc, AccToVecMode::SingleModeVec1>(hi, gate, 0, LeftWidth);
    TASSIGN(lo, UpRaw); TASSIGN(hi, UpRaw);
    TEXTRACT<Vec0, Acc, AccToVecMode::SingleModeVec0>(lo, up, 0, 0);
    TEXTRACT<Vec1, Acc, AccToVecMode::SingleModeVec1>(hi, up, 0, LeftWidth);
    set_intra_block(PIPE_FIX, Wake);
    set_intra_block(PIPE_FIX, Wake + LANE_OFF);
    if (more) {
        wait_intra_block(PIPE_FIX, Release);
        wait_intra_block(PIPE_FIX, Release + LANE_OFF);
    }
}

constexpr uint64_t W2ActBankBytes = 61440;
constexpr uint64_t WholeW2Base = MX4_W2_ACT_AHEAD ? 2*W2ActBankBytes : 65536;
static_assert(!MX4_W2_ACT_AHEAD || MX4_W2_BULK);
static_assert(W2ActBankBytes >= Rows*(W2_K/2+W2_K/32));
constexpr uint64_t WholeW2Bytes = W2_K*W2_N/2;
constexpr uint64_t WholeW2Scales = WholeW2Base + 2*WholeW2Bytes;
constexpr uint64_t WholeW2ScaleBytes = W2_K/32*W2_N;
static_assert(WholeW2Base >= Rows*(W2_K/2+W2_K/32));
static_assert(WholeW2Scales + 2*WholeW2ScaleBytes <= 512*1024);

constexpr uint64_t W2HeadWeightBase = 327680;
constexpr uint64_t W2HeadBankBytes = 94208;
constexpr uint64_t W2HeadWeightBytes = 4*KStep*W2_N/2;
static_assert(W2HeadWeightBase + 2*W2HeadBankBytes <= 512*1024);

__aicore__ inline uint64_t w2_tail_head_weight(int slot) {
    return slot == 0 ? WeightL1 : W2HeadWeightBase + (slot-1)*W2HeadBankBytes;
}

__aicore__ inline uint64_t w2_tail_head_scale(int slot) {
    return slot == 0 ? ScaleL1 : w2_tail_head_weight(slot)+W2HeadWeightBytes;
}

__aicore__ inline void shared_to_vector() {
    using SharedAcc = TileAcc<float, T_PAD, W2_N>;
    using SharedVec = Tile<TileType::Vec, float, HALF_M, W2_N, BLayout::RowMajor, HALF_M, W2_N, SLayout::NoneBox, 512>;
    SharedAcc shared; TASSIGN(shared, SW2_L0C_ACC);
    SharedVec dst; TASSIGN(dst, W2_TOTAL_UB);
    TMOV<SharedVec, SharedAcc, AccToVecMode::DualModeSplitM, ReluPreMode::NoRelu>(dst, shared);
}

__aicore__ inline void sync_mix_without_aic_drain() {
    // PTO MIX control events, with the AIV producer drain retained. AIC's
    // independent weight DMA is fenced at the local MTE1 consumer instead.
    wait_intra_block(PIPE_S, pto::SYNC_AIV_FLAG);
    wait_intra_block(PIPE_S, pto::SYNC_AIV_FLAG + pto::SYNC_FLAG_ID_MAX);
    ffts_cross_core_sync(PIPE_FIX, pto::getFFTSMsg(0x0, pto::SYNC_AIC_FLAG));
    wait_flag_dev(PIPE_S, pto::SYNC_AIC_FLAG);
    set_intra_block(PIPE_S, pto::SYNC_AIC_AIV_FLAG);
    set_intra_block(PIPE_S, pto::SYNC_AIC_AIV_FLAG + pto::SYNC_FLAG_ID_MAX);
}

#ifdef MX4_STRIDED_FALLBACK
__aicore__ inline void mix_sync_cube(__gm__ int64_t* args, int phase, int block, int workers, bool no_drain) {
    if (__builtin_expect(args[SoftSync] != 0, 0)) {
        soft_mix_barrier(ptr_of<uint8_t>(args, SyncBuf), phase, block, 0, workers);
    } else if (no_drain) {
        sync_mix_without_aic_drain();
    } else {
        SYNCALL<SyncCoreType::Mix>();
    }
}
#endif

__aicore__ inline void cube(__gm__ int64_t* raw) {
    auto* args = raw + 1;
    PHASE_INIT();
    dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
    const int block = get_block_idx(raw);
    const int workers = get_block_num(raw);
    const int used = ptr_of<int32_t>(args, ARG_COUNT)[0];
    auto* ids = ptr_of<int32_t>(args, ARG_IDS);
    int panels, large;
    const bool aligned4 = MX4_E4_ALIGN && used == 4;
    const bool wave5 = MX4_E5_SCHEDULE && used == 5;
    const bool balanced = balanced_geometry(used, panels, large) && !aligned4;
    const bool low_geometry = low_route_geometry(used, panels);
    const int jobs = wave5 ? E5Jobs : used*panels;
    if constexpr (MX4_EARLY_SHARED) {
        // This private UB region survives gate/up projection and split. Delay the shared
        // ready signal until all MIX barriers release the reused event IDs.
        aic_compute_shared_w2_preloaded(args, block*W2_N);
        shared_to_vector();
    }
    if constexpr (MX4_EARLY_W13) {
        if (block < jobs) {
            const E5Panel wave = wave5 ? e5_panel(block) : E5Panel{block/panels, 0, false};
            const int expert = ids[wave.slot];
            const int panel = block%panels;
            auto* weight = ptr_of<uint8_t>(args, ARG_W13) + expert*W13_EXPERT_BYTES;
            auto* scales = ptr_of<E8>(args, ARG_S13) + expert*S13_EXPERT_STRIDE;
            if (wave5) {
                if (wave.wide) prime_w13_pair<384, 128>(weight, scales, wave.col);
                else prime_w13_pair<320, 128>(weight, scales, wave.col);
            } else if (aligned4) {
                if (panel < 4) prime_w13_pair<320, 192>(weight, scales, panel*320);
                else prime_w13_pair<256, 192>(weight, scales, 4*320 + (panel-4)*256);
            } else if (low_geometry) {
                const int col = low_panel_col(used, panel);
                if (low_wide_panel(used, panel)) {
                    if constexpr (MX4_LOW_ROUTE_PAIR) {
                        prime_w13_pair<192>(weight, scales, col);
                    } else {
                        WeightDma<D, 192, W2_K>::prime<false>(weight, scales + col*(D/32), col);
                    }
                } else {
                    if constexpr (MX4_LOW_ROUTE_PAIR) {
                        prime_w13_pair<128>(weight, scales, col);
                    } else {
                        WeightDma<D, 128, W2_K>::prime<false>(weight, scales + col*(D/32), col);
                    }
                }
            } else if (balanced) {
                const int col = panel*BalanceN;
                if constexpr (MX4_PAIR_W13_WIDE) {
                    prime_w13_pair<BalanceN>(weight, scales, col);
                } else {
                    WeightDma<D, BalanceN, W2_K>::prime<false>(weight, scales + col*(D/32), col);
                }
            } else if (panel < large) {
                const int col = panel*320;
                WeightDma<D, 320, W2_K>::prime<false>(weight, scales + col*(D/32), col);
            } else {
                const int col = large*320 + (panel-large)*256;
                if (MX4_PAIR_W13 && used == 3) {
                    prime_w13_pair<256>(weight, scales, col);
                } else {
                    WeightDma<D, 256, W2_K>::prime<false>(weight, scales + col*(D/32), col);
                }
            }
        }
    }
    PHASE(1);
#ifdef MX4_STRIDED_FALLBACK
    mix_sync_cube(args, 0, block, workers, MX4_E3_INPUT_NO_DRAIN && used == 3);
#else
    if (MX4_E3_INPUT_NO_DRAIN && used == 3) {
        sync_mix_without_aic_drain();
    } else {
        SYNCALL<SyncCoreType::Mix>();
    }
#endif
    PHASE(2);
    if (block < jobs) {
        load_activation<D>(ptr_of<uint8_t>(args, X4), ptr_of<uint8_t>(args, S4));
        for (int job = block; job < jobs; job += workers) {
            const E5Panel wave = wave5 ? e5_panel(job) : E5Panel{job/panels, 0, false};
            const int expert = ids[wave.slot];
            const int panel = job%panels;
            auto* weight = ptr_of<uint8_t>(args, ARG_W13) + expert*W13_EXPERT_BYTES;
            auto* scales = ptr_of<E8>(args, ARG_S13) + expert*S13_EXPERT_STRIDE;
            const bool more = job+workers < jobs;
            if (wave5) {
                const bool primed = MX4_EARLY_W13 && job == block;
                if (wave.wide) w13<384, 192, 128, true>(weight, scales, wave.col, more, primed, true);
                else w13<320, 128, 128, true>(weight, scales, wave.col, more, primed, true);
            } else if (aligned4) {
                const bool primed = MX4_EARLY_W13 && job == block;
                if (panel < 4) w13<320, 128, 192, true>(weight, scales, panel*320, more, primed, true);
                else w13<256, 128, 192, true>(weight, scales, 4*320+(panel-4)*256, more, primed, true);
            } else if (low_geometry) {
                const int col = low_panel_col(used, panel);
                const bool primed = MX4_EARLY_W13 && job == block;
                if (low_wide_panel(used, panel)) {
                    w13<192, 128>(weight, scales, col, more, primed, MX4_LOW_ROUTE_PAIR);
                } else {
                    w13<128, 64>(weight, scales, col, more, primed, MX4_LOW_ROUTE_PAIR);
                }
            } else if (balanced) {
                if (MX4_E4_PAIR_SCALE && (panel & 1)) {
                    w13<BalanceN, 160>(weight, scales, panel*BalanceN, more, MX4_EARLY_W13 && job == block,
                                       MX4_PAIR_W13_WIDE);
                } else {
                    w13<BalanceN>(weight, scales, panel*BalanceN, more, MX4_EARLY_W13 && job == block,
                                  MX4_PAIR_W13_WIDE);
                }
            } else if (panel < large) {
                w13<320>(weight, scales, panel*320, more, MX4_EARLY_W13 && job == block);
            } else {
                w13<256>(weight, scales, large*320 + (panel-large)*256, more, MX4_EARLY_W13 && job == block,
                         MX4_PAIR_W13 && used == 3);
            }
        }
    }
    pipe_barrier(PIPE_ALL);
    PHASE(3);
    const auto prime_w2_head = [&](int panel, int slot) __aicore__ {
        const int expert = ids[slot];
        auto* weight = ptr_of<uint8_t>(args, ARG_W2) + expert*W2_EXPERT_BYTES + panel*(W2_K*W2_N/2);
        auto* scales = ptr_of<E8>(args, ARG_S2) + expert*S2_EXPERT_STRIDE + panel*(W2_K/32*W2_N);
        if constexpr (MX4_W2_BULK) {
            const int bank = slot & 1;
            WeightDma<W2_K, W2_N, W2_N>::prime<false>(
                weight, scales, 0, WholeW2Base+bank*WholeW2Bytes, WholeW2Scales+bank*WholeW2ScaleBytes);
        } else {
            WeightDma<W2_K, W2_N, W2_N>::prime<false>(
                weight, scales, 0, w2_tail_head_weight(slot), w2_tail_head_scale(slot));
        }
    };
    const bool shared_prime23 = !MX4_EARLY_SHARED && MX4_W2_BULK && (used == 2 || used == 3);
    if constexpr (!MX4_EARLY_SHARED) {
        if (shared_prime23) {
            static_assert(WholeW2Base >= 58432);
            aic_compute_shared_w2_with_prefetch(args, block*W2_N, [&]() __aicore__ { prime_w2_head(block, 0); });
            set_flag(PIPE_M, PIPE_FIX, EVENT_ID7);
            wait_flag(PIPE_M, PIPE_FIX, EVENT_ID7);
        } else {
            aic_compute_shared_w2_preloaded(args, block*W2_N);
            pipe_barrier(PIPE_ALL);
        }
    }
    PHASE(4);
    const bool tail_prime = MX4_W2_DURING_W13_TAIL && used == 4 && block%panels >= large;
    if (tail_prime) {
        for (int slot = 0; slot < MX4_W2_TAIL_EXPERTS; ++slot) {
            prime_w2_head(block, slot);
        }
    }
    const bool whole_before_join = MX4_W2_BULK && MX4_E4_WHOLE_BEFORE_JOIN && used == 4;
#ifdef MX4_STRIDED_FALLBACK
    if (!shared_prime23 && whole_before_join) {
        prime_w2_head(block, 0);
    }
    mix_sync_cube(args, 1, block, workers, shared_prime23 || whole_before_join);
#else
    if (shared_prime23) {
        sync_mix_without_aic_drain();
    } else if (whole_before_join) {
        prime_w2_head(block, 0);
        sync_mix_without_aic_drain();
    } else {
        SYNCALL<SyncCoreType::Mix>();
    }
#endif
    PHASE(5);
    if (used >= ExactW2MinRoutes) {
#ifdef MX4_STRIDED_FALLBACK
        #pragma clang loop unroll(disable)
        for (int panel = block; panel < W2_PANELS; panel += workers) {
            exact_w2_cube(args, panel, used, panel == block, panel + workers < W2_PANELS);
        }
        mix_sync_cube(args, 2, block, workers, false);
#else
        exact_w2_cube(args, block, used);
        SYNCALL<SyncCoreType::Mix>();
#endif
        return;
    }
    if constexpr (MX4_EARLY_W2) {
        if (used > 0 && !tail_prime && !whole_before_join && !shared_prime23) {
            prime_w2_head(block, 0);
        }
    }
    const bool folded_scales = MX4_FOLD_W2_SPLIT && (used <= 3 || aligned4 || (MX4_E4_PAIR_SCALE && balanced));
    if (!folded_scales) {
#ifdef MX4_STRIDED_FALLBACK
        mix_sync_cube(args, 2, block, workers, false);
#else
        SYNCALL<SyncCoreType::Mix>();
#endif
    }
    PHASE(6);

    using Acc = TileAcc<float, Rows, W2_N, ActiveRows, W2_N>;
    using Vec = Tile<TileType::Vec, float, Rows, W2_N, BLayout::RowMajor, Rows, W2_N, SLayout::NoneBox, 512>;
    const auto stage_w2_activation = [&](int slot) __aicore__ {
        load_activation<W2_K>(ptr_of<uint8_t>(args, H4) + slot*Rows*W2_K/2,
                              ptr_of<uint8_t>(args, HS4) + slot*Rows*scale_pitch<W2_K>, folded_scales,
                              MX4_W2_ACT_AHEAD ? (slot & 1)*W2ActBankBytes : 0,
                              aligned4);
    };
#ifdef MX4_STRIDED_FALLBACK
    #pragma clang loop unroll(disable)
    for (int panel = block; panel < W2_PANELS; panel += workers) {
        if (panel != block) {
            aic_compute_shared_w2_preloaded(args, panel*W2_N);
            if (used > 0) {
                prime_w2_head(panel, 0);
            }
            pipe_barrier(PIPE_ALL);
            shared_to_vector();
        } else if constexpr (!MX4_EARLY_SHARED) {
            shared_to_vector();
        }
#else
    const int panel = block;
    {
        if constexpr (!MX4_EARLY_SHARED) {
            shared_to_vector();
        }
#endif
        set_intra_block(PIPE_FIX, W2_RES_SHARED);
        set_intra_block(PIPE_FIX, W2_RES_SHARED + LANE_OFF);

        if constexpr (MX4_W2_ACT_AHEAD) {
            if (used > 0) {
                stage_w2_activation(0);
            }
        }
        for (int slot = 0; slot < used; ++slot) {
            PHASE(7+3*slot);
            const int expert = ids[slot];
            auto* weight = ptr_of<uint8_t>(args, ARG_W2) + expert*W2_EXPERT_BYTES + panel*(W2_K*W2_N/2);
            auto* scales = ptr_of<E8>(args, ARG_S2) + expert*S2_EXPERT_STRIDE + panel*(W2_K/32*W2_N);
            if constexpr (MX4_W2_BULK) {
                // Slot+1 reuses slot-1's weight bank. When A is not double
                // buffered, the next load of A also reuses the previous slot.
                // FIX readiness alone does not order that MTE2 overwrite.
                if (slot > 0 && (!MX4_W2_ACT_AHEAD || slot+1 < used)) {
                    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
                    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
                }
            }
            if constexpr (!MX4_W2_ACT_AHEAD) {
                stage_w2_activation(slot);
            }
            // Hold the previous FIX source until the next Cube has completed.
            const uint64_t acc_addr = 65536 + (MX4_DELAY_RELEASE ? (slot & 1)*32768 : 0);
            const event_t acc_free = static_cast<event_t>(slot & 1);
            if constexpr (MX4_W2_BULK && MX4_DELAY_RELEASE) {
                if (slot >= 2) {
                    wait_flag(PIPE_FIX, PIPE_M, acc_free);
                }
            }
#ifdef MX4_STRIDED_FALLBACK
            const bool tail_slot = panel == block && tail_prime && slot < MX4_W2_TAIL_EXPERTS;
            const bool primed = panel == block ? (tail_slot || (MX4_EARLY_W2 && slot == 0)) : (slot == 0);
#else
            const bool tail_slot = tail_prime && slot < MX4_W2_TAIL_EXPERTS;
            const bool primed = tail_slot || (MX4_EARLY_W2 && slot == 0);
#endif
            if constexpr (MX4_W2_BULK) {
                const int bank = slot & 1;
                set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
                if (slot+1 < used) {
                    prime_w2_head(panel, slot+1);
                    if constexpr (MX4_W2_ACT_AHEAD) {
                        stage_w2_activation(slot+1);
                    }
                }
                gemm<W2_K, W2_N, W2_N>(weight, scales, 0, acc_addr, true,
                                      WholeW2Base+bank*WholeW2Bytes, WholeW2Scales+bank*WholeW2ScaleBytes,
                                      MX4_W2_ACT_AHEAD ? bank*W2ActBankBytes : 0);
            } else {
                gemm<W2_K, W2_N, W2_N>(weight, scales, 0, acc_addr, primed,
                                      tail_slot ? w2_tail_head_weight(slot) : WeightL1,
                                      tail_slot ? w2_tail_head_scale(slot) : ScaleL1);
            }
            PHASE(8+3*slot);
            if constexpr (MX4_DELAY_RELEASE) {
                if (slot > 0) {
                    wait_intra_block(PIPE_FIX, Release);
                }
            }
            Acc acc; TASSIGN(acc, acc_addr);
            Vec vec; TASSIGN(vec, W2Raw);
            TMOV<Vec, Acc, AccToVecMode::SingleModeVec0, ReluPreMode::NoRelu>(vec, acc);
            set_intra_block(PIPE_FIX, Wake);
            if constexpr (!MX4_DELAY_RELEASE) {
                wait_intra_block(PIPE_FIX, Release);
            }
            if constexpr (MX4_W2_BULK && !MX4_DELAY_RELEASE) {
                // A single L0C bank needs FIX completion before Cube reuses it.
                set_flag(PIPE_FIX, PIPE_M, EVENT_ID6);
                wait_flag(PIPE_FIX, PIPE_M, EVENT_ID6);
            }
            if constexpr (MX4_W2_BULK && MX4_DELAY_RELEASE) {
                if (slot+2 < used) {
                    set_flag(PIPE_FIX, PIPE_M, acc_free);
                }
            }
            PHASE(9+3*slot);
        }
        if constexpr (MX4_DELAY_RELEASE) {
            if (used > 0) {
                wait_intra_block(PIPE_FIX, Release);
            }
        }
        pipe_barrier(PIPE_ALL);
#ifdef MX4_STRIDED_FALLBACK
        if (panel + workers < W2_PANELS) {
            wait_intra_block(PIPE_FIX, PanelDone);
            wait_intra_block(PIPE_FIX, PanelDone + LANE_OFF);
        }
#endif
    }
    PHASE(23);
    PHASE_SAVE(block);
#ifdef MX4_STRIDED_FALLBACK
    mix_sync_cube(args, 3, block, workers, false);
#else
    SYNCALL<SyncCoreType::Mix>();
#endif
}

#elif defined(__DAV_VEC__)

template <int K, typename Src, typename Codes, typename Out>
__tf__ __aicore__ inline void split_payload(
    typename Out::TileDType __out__ out_arg,
    typename Src::TileDType __in__ src_arg,
    typename Codes::TileDType __in__ codes_arg
) {
    auto* out = (__ubuf__ uint8_t*)__cce_get_tile_ptr(out_arg);
    auto* input = (__ubuf__ uint8_t*)__cce_get_tile_ptr(src_arg);
    auto* codes = (__ubuf__ uint8_t*)__cce_get_tile_ptr(codes_arg);
    __VEC_SCOPE__ {
        const MaskReg full = pset_b8(PAT_ALL);
        for (uint16_t component = 0; component < Components; ++component) {
            RegTensor<uint8_t> lut;
            vlds(lut, codes, component*256, NORM);
            for (uint16_t start = 0; start < K; start += 512) {
                RegTensor<uint8_t> p0, p1, even, odd, lo, hi, packed;
                vlds(p0, input, start, NORM);
                vlds(p1, input, start+256, NORM);
                vdintlv(even, odd, p0, p1);
                vselr(lo, lut, even);
                vselr(hi, lut, odd);
                vshls(hi, hi, static_cast<uint16_t>(4), full, MODE_ZEROING);
                vor(packed, lo, hi, full);
                vsts(packed, out, component*((K+511)/512*256)+start/2, NORM_B8, full);
            }
        }
    }
}

template <int K, typename Src, typename Out, typename Index, bool PanelScales>
__tf__ __aicore__ inline void split_scales(
    typename Out::TileDType __out__ out_arg, typename Src::TileDType __in__ in_arg,
    typename Index::TileDType __in__ indices_arg, uint16_t token
) {
    auto* input_bytes = (__ubuf__ uint8_t*)__cce_get_tile_ptr(in_arg);
    auto* indices = (__ubuf__ uint16_t*)__cce_get_tile_ptr(indices_arg);
    auto* input = reinterpret_cast<__ubuf__ uint16_t*>(input_bytes);
    auto* output = (__ubuf__ uint8_t*)__cce_get_tile_ptr(out_arg);
    __VEC_SCOPE__ {
        uint32_t pairs = K/64;
        uint32_t bytes = K/32;
        const MaskReg mask_pairs = CreatePredicate<uint16_t>(pairs);
        const MaskReg mask_bytes = CreatePredicate<uint8_t>(bytes);
        const MaskReg all_pairs = pset_b16(PAT_ALL);
        const MaskReg all_bytes = pset_b8(PAT_ALL);
        RegTensor<int16_t> sequence;
        RegTensor<uint16_t> index, words;
        RegTensor<uint8_t> original, adjusted, pad;
        MaskReg is_zero;
        if constexpr (PanelScales) {
            uint32_t entries = K/32;
            const MaskReg entries_mask = CreatePredicate<uint16_t>(entries);
            vlds(index, indices, 0, NORM);
            vgather2(words, input_bytes, (vector_u16&)index, entries_mask);
            vpack(original, words, LOWER);
        } else {
            vci(sequence, static_cast<int16_t>(0), INC_ORDER);
            vshls(index, (RegTensor<uint16_t>&)sequence, static_cast<uint16_t>(4), all_pairs, MODE_ZEROING);
            vadds(index, index, token, all_pairs, MODE_ZEROING);
            vgather2(words, input, (vector_u16&)index, mask_pairs);
            original = (RegTensor<uint8_t>&)words;
        }
        vdup(pad, static_cast<uint8_t>(127), all_bytes, MODE_ZEROING);
        vcmps_eq(is_zero, (RegTensor<int8_t>&)original, static_cast<int8_t>(0), all_bytes);
        for (uint16_t c = 0; c < static_cast<uint16_t>(Components); ++c) {
            vadds(adjusted, original, static_cast<uint8_t>(3*c-8), all_bytes, MODE_ZEROING);
            vsel(adjusted, pad, adjusted, is_zero);
            vsts(adjusted, output, c*scale_pitch<K>, NORM_B8, mask_bytes);
        }
    }
}

template <int K, bool PanelScales = false, int GlobalK = K>
__aicore__ inline void split(__gm__ uint8_t* input, __gm__ uint8_t* scales,
                             __gm__ uint8_t* out, __gm__ uint8_t* out_s, __gm__ uint8_t* tab,
                             int token, __gm__ uint16_t* index_base = nullptr, bool payload_ready = false) {
    constexpr int Padded = (K+511)/512*512;
    constexpr int ScalePitch = scale_pitch<K>;
    constexpr int GlobalScalePitch = scale_pitch<GlobalK>;
    using Bytes = Tile<TileType::Vec, uint8_t, 1, Padded, BLayout::RowMajor, 1, K, SLayout::NoneBox, 512,
                       PadValue::Zero>;
    using Table = Tile<TileType::Vec, uint8_t, 1, Components*256, BLayout::RowMajor, 1, Components*256,
                       SLayout::NoneBox, 512>;
    using Packed = Tile<TileType::Vec, uint8_t, Components, Padded/2, BLayout::RowMajor, Components, K/2,
                        SLayout::NoneBox, 512>;
    constexpr int ScaleBytes = PanelScales ? PanelScaleBytes : T_PAD*K/32;
    using ScaleInput = Tile<TileType::Vec, uint8_t, 1, ScaleBytes, BLayout::RowMajor, 1, ScaleBytes,
                            SLayout::NoneBox, 512>;
    using ScaleOut = Tile<TileType::Vec, uint8_t, Components, ScalePitch, BLayout::RowMajor,
                          Components, K/32, SLayout::NoneBox, 512>;
    using Index = Tile<TileType::Vec, uint16_t, 1, 128, BLayout::RowMajor, 1, 128, SLayout::NoneBox, 512>;
    using GMI = GlobalTensor<uint16_t, Shape<1,1,1,1,128>, pto::Stride<128,128,128,128,1>, Layout::ND>;
    using GSM = GlobalTensor<uint8_t, Shape<1,1,1,1,ScaleBytes>,
                             pto::Stride<ScaleBytes,ScaleBytes,ScaleBytes,ScaleBytes,1>, Layout::ND>;
    using GSO = GlobalTensor<uint8_t, Shape<1,1,1,Components,K/32>,
                             pto::Stride<Components*GlobalScalePitch,Components*GlobalScalePitch,Components*GlobalScalePitch,GlobalScalePitch,1>,
                             Layout::ND>;
    using GInput = GlobalTensor<uint8_t, Shape<1,1,1,1,K>, pto::Stride<K,K,K,K,1>, Layout::ND>;
    using GTable = GlobalTensor<uint8_t, Shape<1,1,1,1,Components*256>,
                                pto::Stride<Components*256,Components*256,Components*256,Components*256,1>, Layout::ND>;
    using GOut = GlobalTensor<uint8_t, Shape<1,1,1,Components,K/2>,
                              pto::Stride<Components*GlobalK/2,Components*GlobalK/2,Components*GlobalK/2,GlobalK/2,1>, Layout::ND>;

    Bytes bytes; TASSIGN(bytes, 0);
    Table table; TASSIGN(table, Padded);
    Packed packed; TASSIGN(packed, Padded+2048);
    constexpr int ScalesUB = (Padded + 2048 + Components*Padded/2 + 511)/512*512;
    ScaleInput scale_input; TASSIGN(scale_input, ScalesUB);
    ScaleOut scale_out; TASSIGN(scale_out, ScalesUB + (ScaleBytes+511)/512*512);
    Index scale_index; TASSIGN(scale_index, ScalesUB + (ScaleBytes+511)/512*512 + 2048);
    if constexpr (PanelScales) {
        GMI gi(index_base);
        TLOAD(scale_index, gi);
    }
    GSM gsm(scales);
    GSO gso(out_s + token*Components*GlobalScalePitch);
    GInput g_input(input+token*GlobalK);
    GTable g_table(tab);
    GOut g_out(out+token*Components*GlobalK/2);
    if (!payload_ready) {
        TLOAD(bytes, g_input);
        TLOAD(table, g_table);
    }
    TLOAD(scale_input, gsm);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (!payload_ready) {
        split_payload<K, Bytes, Table, Packed>(packed.data(), bytes.data(), table.data());
    }
    split_scales<K, ScaleInput, ScaleOut, Index, PanelScales>(scale_out.data(), scale_input.data(), scale_index.data(), token);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    if (!payload_ready) {
        TSTORE(g_out, packed);
    }
    TSTORE(gso, scale_out);
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
}

template <int Width, int OutputRows, typename Raw, typename Output>
__tf__ __aicore__ inline void reduce_components(
    typename Output::TileDType __out__ out_arg, typename Raw::TileDType __in__ in_arg
) {
    auto* input = (__ubuf__ float*)__cce_get_tile_ptr(in_arg);
    auto* output = (__ubuf__ float*)__cce_get_tile_ptr(out_arg);
    __VEC_SCOPE__ {
        for (uint16_t row = 0; row < OutputRows; ++row) {
            for (uint16_t col = 0; col < Width; col += 64) {
                const MaskReg mask = (Width-col >= 64 ? pset_b32(PAT_ALL) : pset_b32(PAT_VL32));
                RegTensor<float> sum, value;
                vdup(sum, 0.0f, mask, MODE_ZEROING);
                if (row < ActiveTokens) {
                    for (uint16_t c = 0; c < Components; ++c) {
                        vlds(value, input, (row*Components+c)*Width+col, NORM);
                        vadd(sum, sum, value, mask);
                    }
                }
                vsts(sum, output, row*Width+col, NORM_B32, mask);
            }
        }
    }
}

template <int Width, typename Src, typename Table, typename Out, bool NativeNz>
__tf__ __aicore__ inline void pack_w13_columns(
    typename Out::TileDType __out__ out_arg, typename Src::TileDType __in__ src_arg,
    typename Table::TileDType __in__ table_arg
) {
    auto* output = (__ubuf__ uint8_t*)__cce_get_tile_ptr(out_arg);
    auto* source = (__ubuf__ uint8_t*)__cce_get_tile_ptr(src_arg);
    auto* lookup = (__ubuf__ uint8_t*)__cce_get_tile_ptr(table_arg);
    __VEC_SCOPE__ {
        uint32_t count = Width/2;
        const MaskReg store_mask = CreatePredicate<uint8_t>(count);
        const MaskReg full = pset_b8(PAT_ALL);
        const MaskReg low32 = pset_b8(PAT_VL32);
        RegTensor<int8_t> index32, index64;
        if constexpr (NativeNz) {
            static_assert(Width == 64 || Width == 128 || Width == 192);
            if constexpr (Width >= 128) vci(index32, static_cast<int8_t>(32), INC_ORDER);
            if constexpr (Width == 192) vci(index64, static_cast<int8_t>(64), INC_ORDER);
        }
        for (uint16_t c = 0; c < static_cast<uint16_t>(Components); ++c) {
            RegTensor<uint8_t> lut;
            vlds(lut, lookup, c*256, NORM);
            for (uint16_t row = 0; row < static_cast<uint16_t>(TokenRows); ++row) {
                RegTensor<uint8_t> fp8, even, odd, lo, hi, packed;
                // The load is entirely inside the 16-row FP8 epilogue tile.
                // Only the first Width byte lanes contribute to this row.
                vlds(fp8, source, row*Width, NORM);
                vdintlv(even, odd, fp8, fp8);
                vselr(lo, lut, even);
                vselr(hi, lut, odd);
                vshls(hi, hi, static_cast<uint16_t>(4), full, MODE_ZEROING);
                vor(packed, lo, hi, full);
                const int m = row*Components+c;
                if constexpr (NativeNz) {
                    vsts(packed, output, m*32, NORM_B8, low32);
                    if constexpr (Width >= 128) {
                        RegTensor<uint8_t> next;
                        vselr(next, packed, (RegTensor<uint8_t>&)index32);
                        vsts(next, output, Out::Cols+m*32, NORM_B8, low32);
                    }
                    if constexpr (Width == 192) {
                        RegTensor<uint8_t> last;
                        vselr(last, packed, (RegTensor<uint8_t>&)index64);
                        vsts(last, output, 2*Out::Cols+m*32, NORM_B8, low32);
                    }
                } else {
                    vsts(packed, output, m*Out::Cols, NORM_B8, store_mask);
                }
            }
        }
    }
}

template <int Width, bool NativeNz = false>
__aicore__ inline void fold_w2_payload(__gm__ int64_t* args, int slot, int col, uint64_t fp8_ub,
                                     __gm__ uint8_t* lut) {
    constexpr int Bytes = Width/2;
    constexpr int Storage = (Bytes+31)/32*32;
    constexpr int Pitch = W2_K/2;
    constexpr int LutSize = Components*256;
    using Raw = Tile<TileType::Vec, uint8_t, T_PAD, Width, BLayout::RowMajor, T_PAD, Width, SLayout::NoneBox, 512>;
    using Table = Tile<TileType::Vec, uint8_t, 1, LutSize, BLayout::RowMajor, 1, LutSize, SLayout::NoneBox, 512>;
    constexpr int OutRows = NativeNz ? Width/64 : Rows;
    constexpr int OutStorage = NativeNz ? Rows*32 : Storage;
    constexpr int OutBytes = NativeNz ? Rows*32 : Bytes;
    constexpr int DstPitch = NativeNz ? Rows*32 : Pitch;
    using Packed = Tile<TileType::Vec, uint8_t, OutRows, OutStorage, BLayout::RowMajor,
                        OutRows, OutBytes, SLayout::NoneBox, 512>;
    using TableGm = GlobalTensor<uint8_t, Shape<1,1,1,1,LutSize>,
                                 pto::Stride<LutSize,LutSize,LutSize,LutSize,1>, Layout::ND>;
    using PackedGm = GlobalTensor<uint8_t, Shape<1,1,1,OutRows,OutBytes>,
                                  pto::Stride<Rows*Pitch,Rows*Pitch,Rows*Pitch,DstPitch,1>, Layout::ND>;
    Raw src; TASSIGN(src, fp8_ub);
    Table table; TASSIGN(table, 81920);
    Packed packed; TASSIGN(packed, 83968);
    TableGm src_lut(lut);
    PackedGm dst(ptr_of<uint8_t>(args, H4)+slot*Rows*Pitch+(NativeNz ? col/64*Rows*32 : col/2));
    TLOAD(table, src_lut);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    pack_w13_columns<Width, Raw, Table, Packed, NativeNz>(packed.data(), src.data(), table.data());
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    TSTORE(dst, packed);
}

template <int Width, typename Source, typename Out>
__tf__ __aicore__ inline void fold_w2_scale_words(
    typename Out::TileDType __out__ out_arg, typename Source::TileDType __in__ source_arg
) {
    constexpr int G = Width/32;
    auto* source = (__ubuf__ uint8_t*)__cce_get_tile_ptr(source_arg);
    auto* output = (__ubuf__ uint8_t*)__cce_get_tile_ptr(out_arg);
    for (int m = 0; m < Rows; ++m) {
        const int row = m/Components;
        const int delta = 3*(m%Components)-8;
        for (int g = 0; g < G; ++g) {
            const uint8_t code = source[row*G+g];
            output[(m/16)*G*16+(g/2)*32+(m%16)*2+g%2] =
                code ? static_cast<uint8_t>(code+delta) : 127;
        }
    }
}

template <int Width, typename Source, typename Out, int Lead = 0>
__tf__ __aicore__ inline void fold_w2_scale_vec(
    typename Out::TileDType __out__ out_arg, typename Source::TileDType __in__ source_arg
) {
    constexpr int G = Width/32;
    constexpr int Pairs = (G-Lead)/2;
    auto* source = (__ubuf__ uint8_t*)__cce_get_tile_ptr(source_arg);
    auto* output = (__ubuf__ uint8_t*)__cce_get_tile_ptr(out_arg);
    __VEC_SCOPE__ {
        const MaskReg full16 = pset_b16(PAT_ALL);
        const MaskReg full8 = pset_b8(PAT_ALL);
        const MaskReg short8 = pset_b8(PAT_VL32);
        RegTensor<uint8_t> exponents, unit;
        RegTensor<int16_t> lane, group, one;
        vlds(exponents, source, 0, NORM);
        vdup(unit, static_cast<uint8_t>(127), full8, MODE_ZEROING);
        vci(lane, static_cast<int16_t>(0), INC_ORDER);
        vdup(one, static_cast<int16_t>(1), full16, MODE_ZEROING);
        vand(group, lane, one, full16);
        vshrs(lane, lane, static_cast<uint16_t>(1), full16, MODE_ZEROING);
        for (uint16_t tile = 0; tile < static_cast<uint16_t>(Rows/16); ++tile) {
            RegTensor<int16_t> m, quotient, residual, base;
            vadds(m, lane, static_cast<int16_t>(16*tile), full16, MODE_ZEROING);
            // floor(m / 6) is exactly (43*m)>>8 for every emitted m in [0,47].
            vmuls(quotient, m, static_cast<int16_t>(43), full16);
            vshrs(quotient, quotient, static_cast<uint16_t>(8), full16, MODE_ZEROING);
            vmuls(residual, quotient, static_cast<int16_t>(6), full16);
            vsub(residual, m, residual, full16, MODE_ZEROING);
            vmuls(residual, residual, static_cast<int16_t>(3), full16);
            vadds(residual, residual, static_cast<int16_t>(-8), full16, MODE_ZEROING);
            vmuls(base, quotient, static_cast<int16_t>(G), full16);
            vadd(base, base, group, full16);
            RegTensor<uint8_t> delta;
            vpack(delta, (RegTensor<uint16_t>&)residual, LOWER);
            for (uint16_t pair = 0; pair < static_cast<uint16_t>(Pairs); ++pair) {
                RegTensor<int16_t> offsets;
                RegTensor<uint8_t> indices, original, code;
                MaskReg zero;
                vadds(offsets, base, static_cast<int16_t>(Lead+pair*2), full16, MODE_ZEROING);
                vpack(indices, (RegTensor<uint16_t>&)offsets, LOWER);
                vselr(original, exponents, indices);
                vadd(code, original, delta, full8);
                vcmps_eq(zero, (RegTensor<int8_t>&)original, static_cast<int8_t>(0), full8);
                vsel(code, unit, code, zero);
                vsts(code, output, tile*Pairs*32+pair*32, NORM_B8, short8);
            }
        }
    }
}

template <int Width>
__aicore__ inline void fold_w2_scales(__gm__ int64_t* args, int slot, int col, uint64_t fp8_ub) {
    static_assert(Width%64 == 0);
    constexpr int ExpCount = T_PAD*Width/32;
    constexpr int Stripe = Width/32*16;
    constexpr int Pitch = W2_K/32*16;
    using Source = Tile<TileType::Vec, uint8_t, 1, ExpCount, BLayout::RowMajor, 1, ExpCount, SLayout::NoneBox, 32>;
    using Out = Tile<TileType::Vec, uint8_t, Rows/16, Stripe,
                     BLayout::RowMajor, Rows/16, Stripe, SLayout::NoneBox, 512>;
    using GM = GlobalTensor<uint8_t, Shape<1,1,1,Rows/16,Stripe>,
                            pto::Stride<Rows*W2_K/32,Rows*W2_K/32,Rows*W2_K/32,Pitch,1>, Layout::ND>;
    Source scales; TASSIGN(scales, fp8_ub+T_PAD*Width);
    Out packed; TASSIGN(packed, 91136);
    GM dst(ptr_of<uint8_t>(args, HS4)+slot*Rows*scale_pitch<W2_K>+col/64*32);
    if constexpr (MX4_FOLD_VECTOR_SCALE) {
        fold_w2_scale_vec<Width, Source, Out>(packed.data(), scales.data());
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
    } else {
        set_flag(PIPE_V, PIPE_S, EVENT_ID6);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
        fold_w2_scale_words<Width, Source, Out>(packed.data(), scales.data());
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID6);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID6);
    }
    TSTORE(dst, packed);
}

constexpr int BoundaryStride = 256;
constexpr int BoundaryFlag = 128;
constexpr int RawScaleBytes = T_PAD*W2_K/32;
constexpr int NativeScalePitch = W2_K/32*16;
constexpr uint64_t PairCanonicalUB = 92000;
constexpr uint64_t PairEdgeUB = 92288;
constexpr uint64_t PairBoundaryUB = 92672;
constexpr uint64_t PairBoundaryFoldUB = 93184;

__aicore__ inline __gm__ uint8_t* boundary_record(__gm__ int64_t* args, int slot, int pair) {
    // Eight active experts need the first eight activation slots; buffer slot 8 starts after them.
    const int used = ptr_of<int32_t>(args, ARG_COUNT)[0];
    const int base = used == 8 ? 8*Rows*W2_K/2 : BalanceScratchBase;
    return ptr_of<uint8_t>(args, H4) + base + (slot*4+pair)*BoundaryStride;
}

__aicore__ inline __gm__ uint32_t* boundary_flag(__gm__ uint8_t* record) {
    return reinterpret_cast<__gm__ uint32_t*>(record+BoundaryFlag);
}

__aicore__ inline void write_boundary_flag(__gm__ uint32_t* flag, uint32_t value) {
    *reinterpret_cast<volatile __gm__ uint32_t*>(flag) = value;
    dcci(reinterpret_cast<__gm__ void*>(flag), cache_line_t::SINGLE_CACHE_LINE);
    dsb(DSB_DDR);
}

template <int Width, int Lead, typename Source, typename Out>
__tf__ __aicore__ inline void pack_w13_complete_pairs(
    typename Out::TileDType __out__ dst_arg, typename Source::TileDType __in__ source_arg
) {
    auto* source = (__ubuf__ uint8_t*)__cce_get_tile_ptr(source_arg);
    auto* dst = (__ubuf__ uint8_t*)__cce_get_tile_ptr(dst_arg);
    constexpr int Groups = Width/32;
    constexpr int Pairs = (Groups-Lead)/2;
    __VEC_SCOPE__ {
        const MaskReg full16 = pset_b16(PAT_ALL);
        const MaskReg short8 = pset_b8(PAT_VL32);
        RegTensor<uint8_t> data;
        RegTensor<int16_t> lane, half, row, one, offsets;
        vlds(data, source, 0, NORM);
        vci(lane, static_cast<int16_t>(0), INC_ORDER);
        vdup(one, static_cast<int16_t>(1), full16, MODE_ZEROING);
        vand(half, lane, one, full16);
        vshrs(row, lane, static_cast<uint16_t>(1), full16, MODE_ZEROING);
        vmuls(offsets, row, static_cast<int16_t>(Groups), full16);
        vadd(offsets, offsets, half, full16);
        for (uint16_t pair = 0; pair < static_cast<uint16_t>(Pairs); ++pair) {
            RegTensor<int16_t> shifted;
            RegTensor<uint8_t> indices, result;
            vadds(shifted, offsets, static_cast<int16_t>(Lead+2*pair), full16, MODE_ZEROING);
            vpack(indices, (RegTensor<uint16_t>&)shifted, LOWER);
            vselr(result, data, indices);
            vsts(result, dst, pair*32, NORM_B8, short8);
        }
    }
}

template <typename Source, typename Out>
__tf__ __aicore__ inline void take_boundary_exp(
    typename Out::TileDType __out__ dst_arg, typename Source::TileDType __in__ source_arg
) {
    auto* source = (__ubuf__ uint8_t*)__cce_get_tile_ptr(source_arg);
    auto* dst = (__ubuf__ uint8_t*)__cce_get_tile_ptr(dst_arg);
    __VEC_SCOPE__ {
        const MaskReg full16 = pset_b16(PAT_ALL);
        const MaskReg short8 = pset_b8(PAT_VL32);
        RegTensor<uint8_t> data, indices, result;
        RegTensor<int16_t> offsets;
        vlds(data, source, 0, NORM);
        vci(offsets, static_cast<int16_t>(0), INC_ORDER);
        vmuls(offsets, offsets, static_cast<int16_t>(5), full16);
        vadds(offsets, offsets, static_cast<int16_t>(4), full16, MODE_ZEROING);
        vpack(indices, (RegTensor<uint16_t>&)offsets, LOWER);
        vselr(result, data, indices);
        vsts(result, dst, 0, NORM_B8, short8);
    }
}

template <typename Source, typename Edge, typename Canonical, typename Fold>
__tf__ __aicore__ inline void join_boundary_exp(
    typename Canonical::TileDType __out__ canonical_arg, typename Fold::TileDType __out__ folded_arg,
    typename Source::TileDType __in__ source_arg, typename Edge::TileDType __in__ partner_arg
) {
    auto* source = (__ubuf__ uint8_t*)__cce_get_tile_ptr(source_arg);
    auto* other = (__ubuf__ uint8_t*)__cce_get_tile_ptr(partner_arg);
    auto* canonical = (__ubuf__ uint8_t*)__cce_get_tile_ptr(canonical_arg);
    auto* folded = (__ubuf__ uint8_t*)__cce_get_tile_ptr(folded_arg);
    __VEC_SCOPE__ {
        const MaskReg full16 = pset_b16(PAT_ALL);
        const MaskReg full8 = pset_b8(PAT_ALL);
        const MaskReg short8 = pset_b8(PAT_VL32);
        RegTensor<uint8_t> even_exp, odd_exp, unit, lane8, half, one8;
        RegTensor<int16_t> lane, row;
        MaskReg even;
        vlds(odd_exp, source, 0, NORM);
        vlds(even_exp, other, 0, NORM);
        vdup(unit, static_cast<uint8_t>(127), full8, MODE_ZEROING);
        vdup(one8, static_cast<uint8_t>(1), full8, MODE_ZEROING);
        vci(lane, static_cast<int16_t>(0), INC_ORDER);
        vci((RegTensor<int8_t>&)lane8, static_cast<int8_t>(0), INC_ORDER);
        vand(half, lane8, one8, full8);
        vcmps_eq(even, (RegTensor<int8_t>&)half, static_cast<int8_t>(0), full8);
        vshrs(row, lane, static_cast<uint16_t>(1), full16, MODE_ZEROING);

        RegTensor<int16_t> inner;
        RegTensor<uint8_t> even_index, odd_index, even_value, odd_value, result;
        vpack(even_index, (RegTensor<uint16_t>&)row, LOWER);
        vmuls(inner, row, static_cast<int16_t>(5), full16);
        vpack(odd_index, (RegTensor<uint16_t>&)inner, LOWER);
        vselr(even_value, even_exp, even_index);
        vselr(odd_value, odd_exp, odd_index);
        vsel(result, even_value, odd_value, even);
        vsts(result, canonical, 0, NORM_B8, short8);

        for (uint16_t tile = 0; tile < static_cast<uint16_t>(Rows/16); ++tile) {
            RegTensor<int16_t> m, token, delta16;
            vadds(m, row, static_cast<int16_t>(tile*16), full16, MODE_ZEROING);
            vmuls(token, m, static_cast<int16_t>(43), full16);
            vshrs(token, token, static_cast<uint16_t>(8), full16, MODE_ZEROING);
            vmuls(delta16, token, static_cast<int16_t>(6), full16);
            vsub(delta16, m, delta16, full16, MODE_ZEROING);
            vmuls(delta16, delta16, static_cast<int16_t>(3), full16);
            vadds(delta16, delta16, static_cast<int16_t>(-8), full16, MODE_ZEROING);
            RegTensor<uint8_t> delta, code;
            MaskReg zero;
            vpack(delta, (RegTensor<uint16_t>&)delta16, LOWER);
            vpack(even_index, (RegTensor<uint16_t>&)token, LOWER);
            vmuls(inner, token, static_cast<int16_t>(5), full16);
            vpack(odd_index, (RegTensor<uint16_t>&)inner, LOWER);
            vselr(even_value, even_exp, even_index);
            vselr(odd_value, odd_exp, odd_index);
            vsel(result, even_value, odd_value, even);
            vadd(code, result, delta, full8);
            vcmps_eq(zero, (RegTensor<int8_t>&)result, static_cast<int8_t>(0), full8);
            vsel(code, unit, code, zero);
            vsts(code, folded, tile*32, NORM_B8, short8);
        }
    }
}

template <int Width, int Lead, bool Boundary>
__aicore__ inline void publish_local_scales(__gm__ int64_t* args, int slot, int col, int pair,
                                           uint64_t fp8_ub, uint64_t* phase_ticks) {
    constexpr int ActualExp = T_PAD*Width/32;
    constexpr int StorageExp = (ActualExp+31)/32*32;
    constexpr int Bytes = ((Width/32-Lead)/2)*32;
    using Src = Tile<TileType::Vec, uint8_t, 1, StorageExp, BLayout::RowMajor, 1, ActualExp, SLayout::NoneBox, 32>;
    using Canonical = Tile<TileType::Vec, uint8_t, 1, Bytes, BLayout::RowMajor, 1, Bytes, SLayout::NoneBox, 32>;
    using Fold = Tile<TileType::Vec, uint8_t, Rows/16, Bytes,
                      BLayout::RowMajor, Rows/16, Bytes, SLayout::NoneBox, 32>;
    using Word = Tile<TileType::Vec, uint8_t, 1, 32, BLayout::RowMajor, 1, 32, SLayout::NoneBox, 32>;
    using ThreeWords = Tile<TileType::Vec, uint8_t, Rows/16, 32,
                            BLayout::RowMajor, Rows/16, 32, SLayout::NoneBox, 32>;
    using CanonicalGM = GlobalTensor<uint8_t, Shape<1,1,1,1,Bytes>, pto::Stride<Bytes,Bytes,Bytes,Bytes,1>, Layout::ND>;
    using FoldGM = GlobalTensor<uint8_t, Shape<1,1,1,Rows/16,Bytes>,
                                 pto::Stride<Rows*W2_K/32,Rows*W2_K/32,Rows*W2_K/32,NativeScalePitch,1>, Layout::ND>;
    using WordGM = GlobalTensor<uint8_t, Shape<1,1,1,1,32>, pto::Stride<32,32,32,32,1>, Layout::ND>;
    using CanonicalWordGM = WordGM;
    using FoldedWordGM = GlobalTensor<uint8_t, Shape<1,1,1,Rows/16,32>,
                                       pto::Stride<Rows*W2_K/32,Rows*W2_K/32,Rows*W2_K/32,NativeScalePitch,1>, Layout::ND>;

    Src exp; TASSIGN(exp, fp8_ub+T_PAD*Width);
    Canonical canonical; TASSIGN(canonical, PairCanonicalUB);
    Fold fold; TASSIGN(fold, 91136);
    auto* base = ptr_of<uint8_t>(args, ARG_BACKING) + slot*RawScaleBytes;
    auto* h_scale = ptr_of<uint8_t>(args, HS4) + slot*Rows*scale_pitch<W2_K>;
    const int offset = (col/32+Lead)/2*32;
    CanonicalGM raw_gm(base+offset);
    FoldGM fold_gm(h_scale+offset);
    pack_w13_complete_pairs<Width, Lead, Src, Canonical>(canonical.data(), exp.data());
    fold_w2_scale_vec<Width, Src, Fold, Lead>(fold.data(), exp.data());
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    TSTORE(raw_gm, canonical);
    TSTORE(fold_gm, fold);

    if constexpr (Boundary) {
        static_assert(Width == 160);
        auto* record = boundary_record(args, slot, pair);
        auto* flag = boundary_flag(record);
        Word edge; TASSIGN(edge, PairEdgeUB);
        WordGM record_gm(record);
#ifdef MX4_PHASE_TRACE
        if (phase_ticks != nullptr) {
            phase_ticks[24] = get_sys_cnt();
        }
#endif
        if constexpr (Lead == 0) {
            take_boundary_exp<Src, Word>(edge.data(), exp.data());
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
            TSTORE(record_gm, edge);
            set_flag(PIPE_MTE3, PIPE_S, EVENT_ID2);
            wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID2);
            dsb(DSB_DDR);
            write_boundary_flag(flag, 1);
        } else {
            // The left AIV always publishes before it can wait on another
            // boundary. The deadline exposes missing publication to parity.
            const uint64_t deadline = get_sys_cnt() + 500000;
            for (;;) {
                dcci(reinterpret_cast<__gm__ void*>(flag), cache_line_t::SINGLE_CACHE_LINE);
                if (*reinterpret_cast<volatile __gm__ uint32_t*>(flag) == 1) {
                    break;
                }
                if (static_cast<uint64_t>(get_sys_cnt()) >= deadline) {
                    // Fail the task instead of leaving boundary scale pairs unwritten before down-projection.
                    trap();
                    return;
                }
            }
#ifdef MX4_PHASE_TRACE
            if (phase_ticks != nullptr) {
                phase_ticks[25] = get_sys_cnt();
            }
#endif
            TLOAD(edge, record_gm);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
            Word raw_boundary; TASSIGN(raw_boundary, PairBoundaryUB);
            ThreeWords fold_boundary; TASSIGN(fold_boundary, PairBoundaryFoldUB);
            join_boundary_exp<Src, Word, Word, ThreeWords>(
                raw_boundary.data(), fold_boundary.data(), exp.data(), edge.data());
            const int boundary = col/64*32;
            CanonicalWordGM raw_dest(base+boundary);
            FoldedWordGM fold_dest(h_scale+boundary);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
            TSTORE(raw_dest, raw_boundary);
            TSTORE(fold_dest, fold_boundary);
        }
#ifdef MX4_PHASE_TRACE
        if (phase_ticks != nullptr) {
            phase_ticks[26] = get_sys_cnt();
        }
#endif
    }
}

template <int Width, bool PanelScales = false, int PairLead = -1>
__aicore__ inline void w13_epilogue(__gm__ int64_t* args, int slot, int col, __gm__ uint8_t* panel_scales = nullptr,
                                  __gm__ uint8_t* lut = nullptr, bool fold_payload = false, bool fold_scales = false,
                                  int boundary_pair = 0, uint64_t* phase_ticks = nullptr, bool native_nz = false) {
    using Raw = Tile<TileType::Vec, float, Rows, Width, BLayout::RowMajor, Rows, Width, SLayout::NoneBox, 512>;
    using Result = Tile<TileType::Vec, float, T_PAD, Width, BLayout::RowMajor, T_PAD, Width, SLayout::NoneBox, 512>;
    Raw gate; TASSIGN(gate, GateRaw);
    Raw up; TASSIGN(up, UpRaw);
    Result g; TASSIGN(g, Reduced);
    Result u; TASSIGN(u, Reduced+ReducePitch);
    reduce_components<Width, T_PAD, Raw, Result>(g.data(), gate.data());
    reduce_components<Width, T_PAD, Raw, Result>(u.data(), up.data());
    const auto fp8_ub = aiv_w13_epilogue_store<Width, PanelScales, PairLead < 0>(
        ptr_of<F8>(args, ARG_PAYLOAD), ptr_of<E8>(args, ARG_BACKING), slot, col, Reduced, ReducePitch, Epilogue,
        panel_scales);
    if constexpr (MX4_FOLD_W2_SPLIT) {
        if (fold_payload) {
            if constexpr (MX4_W2_NZ_ACT && Width%64 == 0 && !PanelScales) {
                if (fold_scales && native_nz) {
                    fold_w2_payload<Width, true>(args, slot, col, fp8_ub, lut);
                } else {
                    fold_w2_payload<Width>(args, slot, col, fp8_ub, lut);
                }
            } else {
                fold_w2_payload<Width>(args, slot, col, fp8_ub, lut);
            }
        }
        if constexpr (Width%64 == 0 && !PanelScales) {
            if (fold_scales) {
                fold_w2_scales<Width>(args, slot, col, fp8_ub);
            }
        }
        if constexpr (PairLead >= 0) {
            publish_local_scales<Width, PairLead, Width == 160>(args, slot, col, boundary_pair, fp8_ub, phase_ticks);
        }
    }
}

template <int N>
__aicore__ inline void warm_gate(__gm__ uint8_t* weight, int col) {
    constexpr int Width = N*32;
    constexpr int Pitch = W2_K*32;
    using Raw = Tile<TileType::Vec, uint8_t, KStep/64, Width, BLayout::RowMajor,
                     KStep/64, Width, SLayout::NoneBox, 512>;
    using GM = GlobalTensor<uint8_t, Shape<1,1,1,KStep/64,Width>,
                            pto::Stride<KStep*W2_K/2,KStep*W2_K/2,KStep*W2_K/2,Pitch,1>, Layout::ND>;
    Raw tile; TASSIGN(tile, 0);
    GM gm(weight + col*32);
    TPREFETCH(tile, gm);
}

constexpr int W2ScaleBytes = T_PAD*W2_K/32;
using ScalePackInput = Tile<TileType::Vec, uint8_t, 1, PanelScaleBytes,
                            BLayout::RowMajor, 1, PanelScaleBytes, SLayout::NoneBox, 512>;
using ScalePackIndices = Tile<TileType::Vec, uint16_t, 1, W2ScaleBytes,
                              BLayout::RowMajor, 1, W2ScaleBytes, SLayout::NoneBox, 512>;
using ScalePackOut = Tile<TileType::Vec, uint8_t, 1, W2ScaleBytes,
                          BLayout::RowMajor, 1, W2ScaleBytes, SLayout::NoneBox, 512>;

__tf__ __aicore__ inline void pack_canonical_scales(
    ScalePackOut::TileDType __out__ dst_arg, ScalePackInput::TileDType __in__ src_arg,
    ScalePackIndices::TileDType __in__ index_arg
) {
    auto* source = (__ubuf__ uint8_t*)__cce_get_tile_ptr(src_arg);
    auto* index = (__ubuf__ uint16_t*)__cce_get_tile_ptr(index_arg);
    auto* output = (__ubuf__ uint16_t*)__cce_get_tile_ptr(dst_arg);
    __VEC_SCOPE__ {
        const MaskReg mask = pset_b16(PAT_ALL);
        for (uint16_t base = 0; base < static_cast<uint16_t>(W2ScaleBytes); base += 128) {
            RegTensor<uint16_t> offsets, result;
            vlds(offsets, index, base, NORM);
            vgather2(result, source, (vector_u16&)offsets, mask);
            vsts(result, output, base/2, PK_B16, mask);
        }
    }
}

__aicore__ inline void publish_scales(__gm__ uint8_t* raw_scales, __gm__ uint16_t* index, __gm__ uint8_t* out) {
    using SrcGM = GlobalTensor<uint8_t, Shape<1,1,1,1,PanelScaleBytes>,
                               pto::Stride<PanelScaleBytes,PanelScaleBytes,PanelScaleBytes,PanelScaleBytes,1>, Layout::ND>;
    using IndexGM = GlobalTensor<uint16_t, Shape<1,1,1,1,W2ScaleBytes>,
                                   pto::Stride<W2ScaleBytes,W2ScaleBytes,W2ScaleBytes,W2ScaleBytes,1>, Layout::ND>;
    using OutGM = GlobalTensor<uint8_t, Shape<1,1,1,1,W2ScaleBytes>,
                               pto::Stride<W2ScaleBytes,W2ScaleBytes,W2ScaleBytes,W2ScaleBytes,1>, Layout::ND>;
    ScalePackInput src; TASSIGN(src, 0);
    ScalePackIndices map; TASSIGN(map, 2048);
    ScalePackOut dst; TASSIGN(dst, 4608);
    SrcGM src_gm(raw_scales);
    IndexGM index_gm(index);
    OutGM out_gm(out);
    TLOAD(src, src_gm);
    TLOAD(map, index_gm);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    pack_canonical_scales(dst.data(), src.data(), map.data());
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    TSTORE(out_gm, dst);
}

#ifdef MX4_STRIDED_FALLBACK
__aicore__ inline void mix_sync_vec(__gm__ int64_t* args, int phase, int block, int lane, int workers) {
    if (__builtin_expect(args[SoftSync] != 0, 0)) {
        soft_mix_barrier(ptr_of<uint8_t>(args, SyncBuf), phase, block, 1 + lane, workers);
    } else {
        SYNCALL<SyncCoreType::Mix>();
    }
}
#endif

__aicore__ inline void vector(__gm__ int64_t* raw) {
    auto* args = raw + 1;
    PHASE_INIT();
    set_mask_norm();
    set_vector_mask(-1, -1);
    dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
    const int block = get_block_idx(raw);
    const int workers = get_block_num(raw);
    const int lane = get_sub_block_id(raw);
    const int used = ptr_of<int32_t>(args, ARG_COUNT)[0];
    const int worker = block*2+lane;
    auto* table = ptr_of<uint8_t>(raw, 0);
    auto* balance_base = ptr_of<uint8_t>(args, H4) + BalanceScratchBase;
    int panels, large;
    const bool aligned4 = MX4_E4_ALIGN && used == 4;
    const bool wave5 = MX4_E5_SCHEDULE && used == 5;
    const bool balanced = balanced_geometry(used, panels, large) && !aligned4;
    const bool low_geometry = low_route_geometry(used, panels);
    const int jobs = wave5 ? E5Jobs : used*panels;
    const bool fold_payload = MX4_FOLD_W2_SPLIT && (used <= 4 || balanced);
    const bool fold_scales = MX4_FOLD_W2_SPLIT && (used <= 3 || aligned4 || (MX4_E4_PAIR_SCALE && balanced));
    if constexpr (MX4_E4_PAIR_SCALE) {
#ifdef MX4_STRIDED_FALLBACK
        if (balanced && lane == 0) {
            for (int job = block; job < used*panels; job += workers) {
                if (job & 1) {
                    write_boundary_flag(boundary_flag(boundary_record(args, job/panels, (job%panels)/2)), 0);
                }
            }
        }
#else
        if (balanced && (block & 1) && lane == 0) {
            for (int job = block; job < used*panels; job += workers) {
                write_boundary_flag(boundary_flag(boundary_record(args, job/panels, (job%panels)/2)), 0);
            }
        }
#endif
    }
    if constexpr (MX4_AIV_PREFETCH) {
        const int job = worker-TokenRows;
        if (job >= 0 && job < used*panels) {
            const int expert = ptr_of<int32_t>(args, ARG_IDS)[job/panels];
            const int panel = job%panels;
            auto* weight = ptr_of<uint8_t>(args, ARG_W13) + expert*W13_EXPERT_BYTES;
            if (panel < large) {
                warm_gate<320>(weight, panel*320);
            } else {
                warm_gate<256>(weight, large*320+(panel-large)*256);
            }
        }
    }
    if constexpr (MX4_W13_INPUT_STRIPES) {
        constexpr int Stripe = 1024;
        constexpr int Stripes = D/Stripe;
        static_assert(D%Stripe == 0 && Stripe/32 == 32);
#ifdef MX4_STRIDED_FALLBACK
        if (used > 0) {
            #pragma clang loop unroll(disable)
            for (int idx = worker; idx < TokenRows*Stripes; idx += 2*workers) {
                const int token = idx/Stripes;
                const int offset = (idx%Stripes)*Stripe;
                split<Stripe, false, D>(ptr_of<uint8_t>(args, ARG_X) + offset,
                                        ptr_of<uint8_t>(args, ARG_SX) + offset/32*T_PAD,
                                        ptr_of<uint8_t>(args, X4) + offset/2,
                                        ptr_of<uint8_t>(args, S4) + offset/32, table, token);
            }
        }
#else
        if (worker < TokenRows*Stripes && used > 0) {
            const int token = worker/Stripes;
            const int offset = (worker%Stripes)*Stripe;
            split<Stripe, false, D>(ptr_of<uint8_t>(args, ARG_X) + offset,
                                    ptr_of<uint8_t>(args, ARG_SX) + offset/32*T_PAD,
                                    ptr_of<uint8_t>(args, X4) + offset/2,
                                    ptr_of<uint8_t>(args, S4) + offset/32, table, token);
        }
#endif
    } else if (used > 0) {
#ifdef MX4_STRIDED_FALLBACK
        #pragma clang loop unroll(disable)
        for (int token = worker; token < TokenRows; token += 2*workers) {
            split<D>(ptr_of<uint8_t>(args, ARG_X), ptr_of<uint8_t>(args, ARG_SX),
                     ptr_of<uint8_t>(args, X4), ptr_of<uint8_t>(args, S4), table, token);
        }
#else
        if (worker < TokenRows) {
            split<D>(ptr_of<uint8_t>(args, ARG_X), ptr_of<uint8_t>(args, ARG_SX),
                     ptr_of<uint8_t>(args, X4), ptr_of<uint8_t>(args, S4), table, worker);
        }
#endif
    }
    PHASE(1);
#ifdef MX4_STRIDED_FALLBACK
    mix_sync_vec(args, 0, block, lane, workers);
#else
    SYNCALL<SyncCoreType::Mix>();
#endif
    PHASE(2);
    for (int job = block; job < jobs; job += workers) {
        const int panel = job%panels;
        const E5Panel wave = wave5 ? e5_panel(job) : E5Panel{job/panels, 0, false};
        const int slot = wave.slot;
        wait_intra_block(PIPE_V, Wake);
        if (wave5) {
            if (wave.wide) {
                w13_epilogue<192>(args, slot, wave.col+lane*192, nullptr, table, fold_payload, fold_scales);
            } else if (lane == 0) {
                w13_epilogue<128>(args, slot, wave.col, nullptr, table, fold_payload, fold_scales);
            } else {
                w13_epilogue<192>(args, slot, wave.col+128, nullptr, table, fold_payload, fold_scales);
            }
        } else if (aligned4) {
            const int col = panel < 4 ? panel*320 : 4*320+(panel-4)*256;
            if (panel < 4 && lane != 0) {
                w13_epilogue<192>(args, slot, col+128, nullptr, table, fold_payload, fold_scales, 0, nullptr, true);
            } else {
                w13_epilogue<128>(args, slot, col+lane*128, nullptr, table, fold_payload, fold_scales, 0, nullptr, true);
            }
        } else if (low_geometry) {
            const int col = low_panel_col(used, panel);
            if (low_wide_panel(used, panel) && lane == 0) {
                w13_epilogue<128>(args, slot, col, nullptr, table, fold_payload, fold_scales);
            } else {
                const int lane_offset = lane == 0 ? 0 : low_wide_panel(used, panel) ? 128 : 64;
                w13_epilogue<64>(args, slot, col+lane_offset, nullptr, table, fold_payload, fold_scales);
            }
        } else if (balanced) {
            if constexpr (MX4_E4_PAIR_SCALE) {
                if (panel & 1) {
                    if (lane == 0) {
                        w13_epilogue<160, true, 1>(args, slot, panel*BalanceN, nullptr, table, true, true, panel/2, PHASE_BUFFER);
                    } else {
                        w13_epilogue<128, true, 0>(args, slot, panel*BalanceN+160, nullptr, table, true, true, panel/2, PHASE_BUFFER);
                    }
                } else if (lane == 0) {
                    w13_epilogue<128, true, 0>(args, slot, panel*BalanceN, nullptr, table, true, true, panel/2, PHASE_BUFFER);
                } else {
                    w13_epilogue<160, true, 0>(args, slot, panel*BalanceN+128, nullptr, table, true, true, panel/2, PHASE_BUFFER);
                }
            } else {
                auto* scales = balance_base + slot*PanelScaleBytes + (panel*2+lane)*PanelScaleLane;
                if (lane == 0) {
                    w13_epilogue<128, true>(args, slot, panel*BalanceN, scales, table, fold_payload);
                } else {
                    w13_epilogue<160, true>(args, slot, panel*BalanceN+128, scales, table, fold_payload);
                }
            }
        } else if (panel < large && lane != 0) {
            w13_epilogue<192>(args, slot, panel*320+128, nullptr, table, fold_payload, fold_scales);
        } else {
            const int col = panel < large ? panel*320 : large*320+(panel-large)*256;
            w13_epilogue<128>(args, slot, col+lane*128, nullptr, table, fold_payload, fold_scales);
        }
        pipe_barrier(PIPE_ALL);
        if (job+workers < jobs) {
            set_intra_block(PIPE_V, Release);
        }
    }
    dsb(DSB_DDR);
    PHASE(3);
#ifdef MX4_STRIDED_FALLBACK
    mix_sync_vec(args, 1, block, lane, workers);
#else
    SYNCALL<SyncCoreType::Mix>();
#endif
    PHASE(5);
    if (used >= ExactW2MinRoutes) {
#ifdef MX4_STRIDED_FALLBACK
        exact_w2_vector(args, block, workers, lane, used);
        mix_sync_vec(args, 2, block, lane, workers);
#else
        exact_w2_vector(args, block, lane, used);
        SYNCALL<SyncCoreType::Mix>();
#endif
        return;
    }

    dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
    auto* h4 = ptr_of<uint8_t>(args, H4);
    auto* hs4 = ptr_of<uint8_t>(args, HS4);
    auto* backing = ptr_of<uint8_t>(args, ARG_BACKING);
    auto* payload = ptr_of<uint8_t>(args, ARG_PAYLOAD);
    if (balanced && !fold_scales && worker >= used*TokenRows && worker < used*TokenRows + used) {
        const int slot = worker-used*TokenRows;
        auto* scale_map = reinterpret_cast<__gm__ uint16_t*>(table + BalanceLookupOffset + T_PAD*TokenMapBytes);
        publish_scales(balance_base + slot*PanelScaleBytes, scale_map, backing + slot*W2ScaleBytes);
    }
    for (int job = worker; !fold_scales && job < used*TokenRows; job += 2*workers) {
        const int slot = job/TokenRows;
        const int token = job%TokenRows;
        auto* packed = h4 + slot*Rows*W2_K/2;
        auto* packed_scales = hs4 + slot*Rows*scale_pitch<W2_K>;
        if (balanced) {
            auto* token_map = reinterpret_cast<__gm__ uint16_t*>(table + BalanceLookupOffset + token*TokenMapBytes);
            split<W2_K, true>(payload + slot*T_PAD*W2_K, balance_base + slot*PanelScaleBytes,
                              packed, packed_scales, table, token, token_map, fold_payload);
        } else {
            split<W2_K>(payload + slot*T_PAD*W2_K, backing + slot*W2ScaleBytes,
                        packed, packed_scales, table, token, nullptr, fold_payload);
        }
    }
    PHASE(4);
    if (!fold_scales) {
#ifdef MX4_STRIDED_FALLBACK
        mix_sync_vec(args, 2, block, lane, workers);
#else
        SYNCALL<SyncCoreType::Mix>();
#endif
    }
    PHASE(6);
#ifdef MX4_STRIDED_FALLBACK
    #pragma clang loop unroll(disable)
    for (int panel = block; panel < W2_PANELS; panel += workers) {
#else
    const int panel = block;
    {
#endif
        wait_intra_block(PIPE_V, W2_RES_SHARED);
        if (lane == 0) {
            using Raw = Tile<TileType::Vec, float, Rows, W2_N, BLayout::RowMajor, Rows, W2_N, SLayout::NoneBox, 512>;
            using Result = Tile<TileType::Vec, float, HALF_M, W2_N, BLayout::RowMajor, HALF_M, W2_N, SLayout::NoneBox, 512>;
            using Coeff = Tile<TileType::Vec, float, 1, HALF_M, BLayout::RowMajor, 1, HALF_M, SLayout::NoneBox, 512>;
            using CoeffGM = GlobalTensor<float, Shape<1,1,1,1,HALF_M>, pto::Stride<16,16,16,16,1>, Layout::ND>;
            Raw raw; TASSIGN(raw, W2Raw);
            Result result; TASSIGN(result, W2Reduced);
            for (int slot = 0; slot < used; ++slot) {
                Coeff coeff; TASSIGN(coeff, W2_COEFF_UB + slot*HALF_M*sizeof(float));
                CoeffGM gm_coeff(ptr_of<float>(args, ARG_COEFF) + slot*T_PAD);
                TLOAD(coeff, gm_coeff);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                wait_intra_block(PIPE_V, Wake);
                reduce_components<W2_N, HALF_M, Raw, Result>(result.data(), raw.data());
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                aiv_w2_combine_slot(slot, W2Reduced);
                set_intra_block(PIPE_V, Release);
            }
        }
        aiv_w2_store_wire(ptr_of<BF16>(args, ARG_PARTIAL), args[WireRow], lane*HALF_M, panel, W2_TOTAL_UB);
#ifdef MX4_STRIDED_FALLBACK
        if (panel + workers < W2_PANELS) {
            set_intra_block(PIPE_V, PanelDone);
        }
#endif
    }
#ifdef MX4_PIPE_MARKS
    // The diagnostic last mark must follow actual store completion.
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID6);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID6);
#endif
    PHASE(23);
    PHASE_SAVE(32+worker);
#ifdef MX4_STRIDED_FALLBACK
    mix_sync_vec(args, 3, block, lane, workers);
#else
    SYNCALL<SyncCoreType::Mix>();
#endif
}
#endif
}  // namespace native_mx4

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
#if defined(__DAV_CUBE__)
    native_mx4::cube(args);
#elif defined(__DAV_VEC__)
    native_mx4::vector(args);
#endif
}
