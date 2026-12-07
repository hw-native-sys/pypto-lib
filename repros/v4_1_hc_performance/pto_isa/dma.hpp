#pragma once

#include <pto/pto-inst.hpp>

namespace hc_dma {
template <typename T, int Rows, int Cols>
using UbTile = pto::Tile<pto::TileType::Vec, T, Rows, Cols,
                         pto::BLayout::RowMajor, Rows, Cols>;

template <typename T, int Rows, int Cols, int Pitch>
using GmTile = pto::GlobalTensor<T, pto::Shape<1, 1, 1, Rows, Cols>,
                                pto::Stride<Rows * Pitch, Rows * Pitch, Rows * Pitch, Pitch, 1>,
                                pto::Layout::ND>;

template <int Rows, int Cols, int Pitch = Cols, typename T>
__aicore__ inline void load(__ubuf__ T* ub, __gm__ T* gm)
{
    UbTile<T, Rows, Cols> tile;
    pto::TASSIGN(tile, reinterpret_cast<uint64_t>(ub));
    GmTile<T, Rows, Cols, Pitch> view(gm);
    pto::TLOAD(tile, view);
}

template <int Rows, int Cols, int Pitch = Cols, typename T>
__aicore__ inline void store(__gm__ T* gm, __ubuf__ T* ub)
{
    // All outer dimensions are singleton and this schedule leaves the
    // UB-to-GM loop registers in normal mode. Emit only the PTO store burst.
    using Source = UbTile<T, Rows, Cols>;
    using Destination = GmTile<T, Rows, Cols, Pitch>;
    pto::TStoreInstr<Source, Destination, pto::TStoreL2Hint::NotAllocClean>(
        gm, ub, Rows, Cols * sizeof(T), Pitch * sizeof(T), Cols * sizeof(T));
}
}
