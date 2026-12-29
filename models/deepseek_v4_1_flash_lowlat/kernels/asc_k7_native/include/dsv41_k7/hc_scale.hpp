// Copyright (c) PyPTO Contributors.
#pragma once

namespace dsv41_k7::hc_scale {
inline constexpr int Width = 640;
inline constexpr int Panels = 8;
inline constexpr int Rows = 16;
inline constexpr int Pitch = 64;
inline constexpr int Step = Rows * Pitch;
inline constexpr int Bytes = Panels * Step;
static_assert(Width * Panels == 5120 && Width / 32 <= Pitch && Bytes == 8192);

#ifdef __DAV_CUBE__
// Each row holds ten b16 scale pairs. Decompose [8 panels,8 tokens,10]
// into the hardware's DN batch, keeping the same 16-row ZZ pitch in L1.
// The upper eight rows are inactive. Strides into L1 are in 32-byte blocks.
template<class T>
__aicore__ inline void full(__gm__ T* base, int dst)
{
    constexpr uint64_t pairs = Width / 64;
    constexpr uint64_t nz = (pairs << 48) | ((Panels * pairs) << 32) | (1ULL << 16) | Panels;
    static_assert(Width * Panels / 32 * Rows == 2560 && Step == 1024);
    set_mte2_nz_para(nz);
    pto::A5LoadOp<>::template TLoadCubeInstr<pto::Layout::DN>(
        reinterpret_cast<__cbuf__ uint16_t*>(static_cast<uintptr_t>(dst)),
        reinterpret_cast<__gm__ uint16_t*>(base), Pitch, pairs, 8, Step);
}

// Same hardware ND -> ZZ conversion as the Reuse O-A reader. Load only
// complete pairs. A subrange ending inside a panel never reads its pad.
template<int Pairs, class T>
__aicore__ inline void load(__gm__ T* base, int dst, int first)
{
    using namespace pto;
    using ShapeT = Shape<1, 1, Rows, Pairs, 2>;
    using StrideT = pto::Stride<Step, Step, Pitch, 2, 1>;
    using Source = GlobalTensor<T, ShapeT, StrideT, Layout::MX_A_ND>;
    Tile<TileType::Mat, T, Rows, 2*Pairs, BLayout::RowMajor,
         Rows, 2*Pairs, SLayout::RowMajor, 32> tile;
    TASSIGN(tile, dst);
    Source src(base + (first / 10) * Step + (first % 10) * 2);
    TLOAD(tile, src);
}

// QA segments are 2048/2048/1024, Shared has five 1024 panels. Keep the
// original L1 ranges, including a split through the middle of a K640 panel.
template<int First, int Count, class T>
__aicore__ inline void range(__gm__ T* base, int dst)
{
    static_assert(First + Count <= 80 && Count > 0);
    constexpr int avail = 10 - First % 10;
    constexpr int take = Count < avail ? Count : avail;
    load<take>(base, dst, First);
    if constexpr (Count > take) range<First + take, Count - take>(base, dst + take * 32);
}
#endif
} // namespace dsv41_k7::hc_scale
