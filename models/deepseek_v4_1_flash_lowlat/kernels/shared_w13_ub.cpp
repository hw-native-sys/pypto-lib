// Copyright (c) PyPTO Contributors.
// Ascend 950DT TP8 shared gate/up projection: 16 Cube producers, five AIV0 SwiGLU continuations.
#include "pto/pto-inst.hpp"
#include "tensor.h"
#include "intrinsic.h"

using namespace pto;

namespace {
using F = float8_e4m3_t;
using S = float8_e8m0_t;
constexpr int Rows = 16;
constexpr int Width = 5120;
constexpr int Out = 320;
constexpr int Half = 32;
constexpr int Strip = 64;
constexpr int Owners = 5;
constexpr int Blocks = 16;
constexpr int SharedReady = 12;
constexpr int CreditStride = 16;  // one 64-byte cache line per remote producer
constexpr int Remote = Blocks - Owners;

enum Arg { X, XScale, GateW, GateScale, UpW, UpScale, Credits, GateTmp, UpTmp, Payload, Scales };

template <typename T>
__aicore__ inline __gm__ T* arg(__gm__ int64_t* args, int index)
{
    auto* t = reinterpret_cast<__gm__ Tensor*>(args[index]);
    return reinterpret_cast<__gm__ T*>(t->buffer.addr) + t->start_offset;
}

template <typename T, int C>
using Vec = Tile<TileType::Vec, T, Rows, C>;

template <typename T, int R, int C, int PR, int PC, Layout L = Layout::ND>
using Gm = GlobalTensor<T, TileShape2D<T, R, C, L>, BaseShape2D<T, PR, PC, L>, L>;

constexpr int GateLocal = 0;
constexpr int UpLocal = Rows * Half * sizeof(bfloat16_t);

#if defined(__DAV_CUBE__) && !defined(__CPU_SIM)
constexpr int K = 640;
constexpr int Groups = K / 32;
constexpr int Chunks = Width / K;
constexpr int ABytes = K * Rows;
constexpr int BOffset = 10752;  // aligned after A and ZZ
constexpr int L0Bank = 32768;
static_assert(ABytes + Rows * Groups <= BOffset);

template <int C>
constexpr int Slot = (BOffset + K * C + Groups * C + 511) / 512 * 512;
static_assert(Chunks * Slot<Strip> <= 512 * 1024);

template <typename T, int R, int C>
using MatNZ = Tile<TileType::Mat, T, R, C, BLayout::ColMajor, R, C, SLayout::RowMajor, 512>;
using ZZ = Tile<TileType::Mat, S, Rows, Groups, BLayout::RowMajor, Rows, Groups, SLayout::RowMajor, 32>;

template <int C>
using NN = Tile<TileType::Mat, S, Groups, C, BLayout::ColMajor, Groups, C, SLayout::ColMajor, 32>;

__aicore__ inline void load_half(__gm__ int64_t* args, int column, bool up, int k, int base, int scale)
{
    MatNZ<F, K, Half> w;
    NN<Half> sw;
    TASSIGN(w, base);
    TASSIGN(sw, scale);
    Gm<F, K, Half, Width, Out - Half, Layout::NZ> wg(
        arg<F>(args, up ? UpW : GateW) + column * Width + k * Half);
    Gm<S, Groups, Half, Width / 32, Half, Layout::MX_B_NN> sg(
        arg<S>(args, up ? UpScale : GateScale) + column * (Width / 32) + (k / 32) * 16);
    TLOAD<TLoadL2Hint::NotAllocKeep>(w, wg);
    TLOAD<TLoadL2Hint::NotAllocKeep>(sw, sg);
}

template <int C>
__aicore__ inline void prefetch(__gm__ int64_t* args, int chunk, int column, bool up)
{
    const int k = chunk * K;
    const int base = chunk * Slot<C>;
    MatNZ<F, Rows, K> x;
    ZZ sx;
    TASSIGN(x, base);
    TASSIGN(sx, base + ABytes);
    Gm<F, Rows, K, Rows, Width> data(arg<F>(args, X) + k);
    Gm<S, Rows, Groups, Rows, Width / 32, Layout::MX_A_ZZ> scale(arg<S>(args, XScale) + (k / 32) * Rows);
    TLOAD(x, data);
    TLOAD(sx, scale);
    load_half(args, column, up, k, base + BOffset, base + BOffset + K * C);
    if constexpr (C == Strip) {
        load_half(args, column, true, k, base + BOffset + K * Half, base + BOffset + K * C + Groups * Half);
    }
    set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(chunk));
}

template <int C>
__aicore__ inline void project(__gm__ int64_t* args, int column, bool up, TileAcc<float, Rows, C>& acc)
{
    constexpr int Banks = C == Strip ? 1 : 2;
    for (int bank = 0; bank < Banks; ++bank) {
        set_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(bank));
    }
    prefetch<C>(args, 0, column, up);
    prefetch<C>(args, 1, column, up);
    for (int chunk = 0; chunk < Chunks; ++chunk) {
        if (chunk + 2 < Chunks) {
            prefetch<C>(args, chunk + 2, column, up);
        }
        const int base = chunk * Slot<C>;
        const int bank = chunk % Banks;
        const auto event = static_cast<event_t>(bank);
        MatNZ<F, Rows, K> xm;
        ZZ xsm;
        MatNZ<F, K, C> wm;
        NN<C> wsm;
        TASSIGN(xm, base);
        TASSIGN(xsm, base + ABytes);
        TASSIGN(wm, base + BOffset);
        TASSIGN(wsm, base + BOffset + K * C);
        TileLeft<F, Rows, K> x;
        TileLeftScale<S, Rows, Groups> sx;
        TileRight<F, K, C> w;
        TileRightScale<S, Groups, C> sw;
        TASSIGN(x, bank * L0Bank);
        TASSIGN(w, bank * L0Bank);
        TASSIGN(sx, GetScaleAddr(x.data()));
        TASSIGN(sw, GetScaleAddr(w.data()));
        wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(chunk));
        wait_flag(PIPE_M, PIPE_MTE1, event);
        TMOV(x, xm);
        TMOV(sx, xsm);
        TMOV(w, wm);
        TMOV(sw, wsm);
        set_flag(PIPE_MTE1, PIPE_M, event);
        wait_flag(PIPE_MTE1, PIPE_M, event);
        if (chunk == 0) {
            TMATMUL_MX(acc, x, sx, w, sw);
        } else {
            TMATMUL_MX(acc, acc, x, sx, w, sw);
        }
        set_flag(PIPE_M, PIPE_MTE1, event);
    }
    for (int bank = 0; bank < Banks; ++bank) {
        wait_flag(PIPE_M, PIPE_MTE1, static_cast<event_t>(bank));
    }
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
}

__aicore__ inline void cube(__gm__ int64_t* args, int block)
{
    Vec<bfloat16_t, Half> local_g;
    TASSIGN(local_g, GateLocal);
    if (block < 2) {
        // The first two owners compute G0/U0 and G2/U2 from one A/ZZ stream.
        TileAcc<float, Rows, Strip> acc;
        TASSIGN(acc, 0);
        project<Strip>(args, block * Strip, false, acc);
        Vec<bfloat16_t, Half> local_u;
        TASSIGN(local_u, UpLocal);
        TEXTRACT<decltype(local_g), decltype(acc), AccToVecMode::SingleModeVec0>(local_g, acc, 0, 0);
        TEXTRACT<decltype(local_u), decltype(acc), AccToVecMode::SingleModeVec0>(local_u, acc, 0, Half);
    } else {
        // Other owners keep G4/G6/G8. The remaining 11 panels have one GM consumer.
        const bool up = block >= 9;
        const int panel = block < Owners ? 2 * block : block < 9 ? 2 * (block - Owners) + 1
            : block < 11 ? 2 * (block - 9) + 1 : block - 7;
        const int col = panel * Half;
        TileAcc<float, Rows, Half> acc;
        TASSIGN(acc, 0);
        project<Half>(args, col, up, acc);
        if (block < Owners) {
            TEXTRACT<decltype(local_g), decltype(acc), AccToVecMode::SingleModeVec0>(local_g, acc, 0, 0);
        } else {
            Gm<bfloat16_t, Rows, Half, Rows, Out> out(arg<bfloat16_t>(args, up ? UpTmp : GateTmp) + col);
            TSTORE(out, acc);
        }
    }
    set_flag(PIPE_FIX, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_FIX, PIPE_S, EVENT_ID0);
    if (block < Owners) {
        set_intra_block(PIPE_S, SharedReady);
    } else {
        dsb(DSB_DDR);
        auto* ready = arg<int32_t>(args, Credits) + (block - Owners) * CreditStride;
        *ready = 1;
        dcci(ready, SINGLE_CACHE_LINE);
        dsb(DSB_DDR);
    }
}
#endif

#if defined(__DAV_VEC__) && !defined(__CPU_SIM)
__aicore__ inline void read_half(Vec<bfloat16_t, Half>& dst, __gm__ bfloat16_t* src, int column)
{
    Gm<bfloat16_t, Rows, Half, Rows, Out> gm(src + column);
    TLOAD(dst, gm);
}

template <int C>
__aicore__ inline void swiglu(Vec<float, C>& result, Vec<bfloat16_t, C>& g, Vec<bfloat16_t, C>& u)
{
    Vec<float, C> gate, up, work;
    TASSIGN(gate, 8192);
    TASSIGN(up, 12288);
    TASSIGN(work, 16384);
    TCVT(gate, g, RoundMode::CAST_ROUND, SaturationMode::OFF);
    TCVT(up, u, RoundMode::CAST_ROUND, SaturationMode::OFF);
    TMINS(gate, gate, 10.0f);
    TMINS(up, up, 10.0f);
    TMAXS(up, up, -10.0f);
    TMULS(work, gate, -1.0f);
    TEXP(work, work);
    TADDS(work, work, 1.0f);
    TRECIP(work, work);
    TMUL(gate, gate, work);
    TMUL(result, gate, up);
}

__aicore__ inline void quant_store(__gm__ int64_t* args, Vec<float, Strip>& result, int column)
{
    Vec<int8_t, Strip> data;
    Vec<F, Strip> payload;
    Tile<TileType::Vec, uint8_t, 1, 32, BLayout::RowMajor, 1, 32, SLayout::NoneBox, 32> exp;
    Tile<TileType::Vec, uint8_t, 1, 96> conversion;
    Tile<TileType::Vec, uint8_t, Rows, 2, BLayout::RowMajor, Rows, 2, SLayout::RowMajor, 32> zz;
    Tile<TileType::Vec, S, 1, 32> scales;
    Tile<TileType::Vec, float, 1, 32> maxbuf;
    Tile<TileType::Vec, float, 1, 64, BLayout::RowMajor, 1, 32> scaling;
    TASSIGN(data, 28672);
    TASSIGN(payload, 28672);
    TASSIGN(exp, 29696);
    TASSIGN(conversion, 30208);
    TASSIGN(zz, 30720);
    TASSIGN(scales, 30720);
    TASSIGN(maxbuf, 31232);
    TASSIGN(scaling, 31744);
    TQUANT<1, MxQuantAlg::OcpMxFp8E4M3>(data, result, &exp, &maxbuf, &scaling);
    TMOV(zz, exp, conversion);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    Gm<F, Rows, Strip, Rows, Out> p(arg<F>(args, Payload) + column);
    Gm<S, 1, 32, 1, Out / 2> s(arg<S>(args, Scales) + column / 2);
    TSTORE(p, payload);
    TSTORE(s, scales);
    pipe_barrier(PIPE_ALL);
}

__aicore__ inline void await_remote(__gm__ int32_t* credits, int producer)
{
    auto* ready = credits + (producer - Owners) * CreditStride;
    constexpr uint64_t TimeoutCycles = 8000000;
    const uint64_t start = get_sys_cnt();
    while (ld_dev(ready, int16_t(0)) == 0) {
        if (get_sys_cnt() - start >= TimeoutCycles) {
            trap();
        }
    }
    dsb(DSB_DDR);
}

__aicore__ inline void vector(__gm__ int64_t* args, int block)
{
    if (block >= Owners || get_sub_block_id(args) != 0) {
        return;
    }
    set_mask_norm();
    set_vector_mask(-1, -1);
    wait_intra_block(PIPE_S, SharedReady);
    const int column = block * Strip;
    Vec<bfloat16_t, Half> g0, u0, g1, u1;
    TASSIGN(g0, GateLocal);
    TASSIGN(u0, UpLocal);
    TASSIGN(g1, 2048);
    TASSIGN(u1, 3072);
    auto* g = arg<bfloat16_t>(args, GateTmp);
    auto* u = arg<bfloat16_t>(args, UpTmp);
    auto* credits = arg<int32_t>(args, Credits);
    if (block >= 2) {
        await_remote(credits, 7 + block * 2);
        read_half(u0, u, column);
    }
    if (block < Owners - 1) {
        await_remote(credits, Owners + block);
        read_half(g1, g, column + Half);
        await_remote(credits, block < 2 ? 9 + block : 8 + block * 2);
        read_half(u1, u, column + Half);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    Vec<float, Strip> result;
    TASSIGN(result, 20480);
    if (block == Owners - 1) {
        Vec<float, Half> tail;
        TASSIGN(tail, 24576);
        swiglu(tail, g0, u0);
        TEXPANDS(result, 0.0f);
        TINSERT(result, tail, 0, 0);
    } else {
        Vec<bfloat16_t, Strip> gg, uu;
        TASSIGN(gg, 4096);
        TASSIGN(uu, 6144);
        TINSERT(gg, g0, 0, 0);
        TINSERT(gg, g1, 0, Half);
        TINSERT(uu, u0, 0, 0);
        TINSERT(uu, u1, 0, Half);
        swiglu(result, gg, uu);
    }
    quant_store(args, result, column);
}
#endif
} // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
#if defined(__DAV_CUBE__) && !defined(__CPU_SIM)
    set_atomic_none();
    set_ctrl(sbitset0(get_ctrl(), pto::MAD_MODE_BIT));
    cube(args, get_block_idx(args));
#elif defined(__DAV_VEC__) && !defined(__CPU_SIM)
    set_atomic_none();
    set_ctrl(sbitset1(get_ctrl(), 60));
    vector(args, get_block_idx(args));
#endif
}
