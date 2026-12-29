// Production handoff between a full S8 Source and its following
// Reuse layers. Only the order changes; scale words remain BF16.
#pragma once
#include "packet.hpp"
#include <pto/pto-inst.hpp>

#ifdef __DAV_VEC__
namespace dsv41_k7::runtime::reuse_v2 {
using namespace pto;
using Segment = Tile<TileType::Vec, uint8_t, Ordered::count, 544, BLayout::RowMajor, Ordered::count, Ordered::width>;
using Linear = GlobalTensor<uint8_t, TileShape2D<uint8_t, Ordered::count, Ordered::width>,
                            BaseShape2D<uint8_t, Ordered::count, Ordered::width>>;
__aicore__ inline void save_segment(__gm__ uint8_t *base, int lane, int raw) {
    Segment bytes;
    TASSIGN(bytes, raw);
    Linear dst(base + lane * Ordered::bytes);
    TSTORE(dst, bytes);
}
__aicore__ inline void read_segment(__gm__ uint8_t *base, int lane, int raw) {
    Segment bytes;
    TASSIGN(bytes, raw);
    Linear src(base + lane * Ordered::bytes);
    TLOAD(bytes, src);
}
} // namespace dsv41_k7::runtime::reuse_v2
#endif
