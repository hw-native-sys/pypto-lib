// Copyright (c) PyPTO Contributors.
#pragma once

// Scratch follows two page-independent mapped-ID plans in the remap leaf.
constexpr int SourceRunScratchUb = 208 * 1024;

__aicore__ inline RegTensor<uint32_t> run_popcount(RegTensor<uint32_t> count, MaskReg lanes)
{
    RegTensor<uint32_t> shift, mask;
    vbr(mask, 0x55555555u);
    vshrs(shift, count, 1, lanes, MODE_ZEROING);
    vand(shift, shift, mask, lanes, MODE_ZEROING);
    vsub(count, count, shift, lanes, MODE_ZEROING);
    vbr(mask, 0x33333333u);
    vshrs(shift, count, 2, lanes, MODE_ZEROING);
    vand(count, count, mask, lanes, MODE_ZEROING);
    vand(shift, shift, mask, lanes, MODE_ZEROING);
    vadd(count, count, shift, lanes, MODE_ZEROING);
    vshrs(shift, count, 4, lanes, MODE_ZEROING);
    vadd(count, count, shift, lanes, MODE_ZEROING);
    vbr(mask, 0x0f0f0f0fu);
    vand(count, count, mask, lanes, MODE_ZEROING);
    vshrs(shift, count, 8, lanes, MODE_ZEROING);
    vadd(count, count, shift, lanes, MODE_ZEROING);
    vshrs(shift, count, 16, lanes, MODE_ZEROING);
    vadd(count, count, shift, lanes, MODE_ZEROING);
    vbr(mask, 63u);
    vand(count, count, mask, lanes, MODE_ZEROING);
    return count;
}

__tf__ __aicore__ inline void prefix_run_packets(
    WordTile<64>::TileDType __in__ input, WordTile<2 * track3::indexer::ResidentPlanWords>::TileDType __out__ output,
    WordTile<16>::TileDType __out__ scratch, int capacity)
{
    auto* ids = reinterpret_cast<__ubuf__ uint32_t*>(__cce_get_tile_ptr(input));
    auto* plan = reinterpret_cast<__ubuf__ uint32_t*>(__cce_get_tile_ptr(output));
    auto* tmp = reinterpret_cast<__ubuf__ uint32_t*>(__cce_get_tile_ptr(scratch));
    __VEC_SCOPE__ {
        const MaskReg half = pset_b32(PAT_VL32), first = pset_b32(PAT_VL1);
        RegTensor<int32_t> lane, zero, delta, value, previous, next;
        RegTensor<uint32_t> bits, one, upper;
        vci(lane, 0, INC_ORDER);
        vbr(zero, 0);
        vbr(one, 1u);
        vbr(upper, 0xffffffffu);
        vshl(bits, one, lane, half, MODE_ZEROING);
        MaskReg can_next, can_prev;
        vcmps_lt(can_next, lane, 31, half);
        vcmps_gt(can_prev, lane, 0, half);
        for (uint16_t part = 0; part < 2; ++part) {
            auto* data = ids + part * 32;
            RegTensor<uint32_t> index;
            vlds(value, reinterpret_cast<__ubuf__ int32_t*>(data), 0, NORM);
            vadds(index, reinterpret_cast<RegTensor<uint32_t>&>(lane), 1u, half, MODE_ZEROING);
            vgather2(reinterpret_cast<RegTensor<uint32_t>&>(next), data, index, can_next);
            vadds(index, reinterpret_cast<RegTensor<uint32_t>&>(lane), 0xffffffffu, half, MODE_ZEROING);
            vgather2(reinterpret_cast<RegTensor<uint32_t>&>(previous), data, index, can_prev);
            MaskReg live, legal, incoming, valid, same, toggle;
            vcmps_ge(live, value, 0, half);
            vsub(delta, next, value, half);
            vcmps_ge(valid, next, 0, can_next);
            pand(valid, live, valid, half);
            vcmps_gt(legal, delta, 0, valid);
            vcmps_le(legal, delta, track3::mla::KvStepLimit, legal);
            RegTensor<int32_t> prior;
            vsub(prior, value, previous, half);
            vcmps_ge(incoming, previous, 0, can_prev);
            vcmp_eq(same, prior, delta, incoming);
            pnot(toggle, same, legal);
            pand(toggle, toggle, legal, half);

            RegTensor<uint32_t> generate, propagate, alive;
            vcadd(generate, bits, legal, MODE_ZEROING);
            vcadd(propagate, bits, toggle, MODE_ZEROING);
            vcadd(alive, bits, live, MODE_ZEROING);
            vsts(generate, tmp, 0, ONEPT_B32, first);
            vsts(propagate, tmp, 1, ONEPT_B32, first);
            vsts(alive, tmp, 2, ONEPT_B32, first);
            MaskReg low, high, bad;
            vcmps_lt(low, value, -1, half);
            vcmps_ge(high, value, capacity, half);
            por(bad, low, high, half);
            RegTensor<uint32_t> invalid;
            vcadd(invalid, bits, bad, MODE_ZEROING);
            vsts(invalid, tmp, 4 + part, ONEPT_B32, first);
            mem_bar(VST_VLD);
            vlds(generate, tmp, 0, BRC_B32);
            vlds(propagate, tmp, 1, BRC_B32);
            vlds(alive, tmp, 2, BRC_B32);

            // Compose f(x) = generate ^ (propagate & x), with the edge
            // before the chunk inactive. Each V register holds a 32-edge map.
            #pragma unroll
            for (uint16_t stride = 1; stride < 32; stride <<= 1) {
                RegTensor<uint32_t> g, p;
                vshls(g, generate, stride, half, MODE_ZEROING);
                vshls(p, propagate, stride, half, MODE_ZEROING);
                vand(g, g, propagate, half, MODE_ZEROING);
                vxor(generate, generate, g, half, MODE_ZEROING);
                vand(propagate, propagate, p, half, MODE_ZEROING);
            }
            RegTensor<uint32_t> end_bits, start_bits, preceding, prefix;
            vxor(end_bits, generate, upper, half, MODE_ZEROING);
            vshls(preceding, generate, 1, half, MODE_ZEROING);
            vxor(start_bits, preceding, upper, half, MODE_ZEROING);
            vand(start_bits, start_bits, alive, half, MODE_ZEROING);
            vand(end_bits, end_bits, bits, half, MODE_ZEROING);
            MaskReg ends;
            vcmps_ne(ends, end_bits, 0u, live);
            vsub(prefix, bits, one, half, MODE_ZEROING);
            vor(prefix, prefix, bits, half, MODE_ZEROING);
            vand(prefix, prefix, start_bits, half, MODE_ZEROING);
            RegTensor<uint32_t> rank = run_popcount(prefix, half);
            // Fill all bits below the last start, then count those bits to
            // obtain the run's starting lane, without a scalar CLZ loop.
            #pragma unroll
            for (uint16_t stride = 1; stride < 32; stride <<= 1) {
                RegTensor<uint32_t> shifted;
                vshrs(shifted, prefix, stride, half, MODE_ZEROING);
                vor(prefix, prefix, shifted, half, MODE_ZEROING);
            }
            RegTensor<uint32_t> start = run_popcount(prefix, half);
            RegTensor<uint32_t> from, step, next_id, rows, dst;
            vsub(start, start, one, ends, MODE_ZEROING);
            vsub(rank, rank, one, ends, MODE_ZEROING);
            vsub(rows, reinterpret_cast<RegTensor<uint32_t>&>(lane), start, ends, MODE_ZEROING);
            vadds(rows, rows, 1u, ends, MODE_ZEROING);
            vgather2(from, data, start, ends);
            MaskReg multirun;
            vcmps_gt(multirun, rows, 1u, ends);
            vadds(index, start, 1u, multirun, MODE_ZEROING);
            vgather2(next_id, data, index, multirun);
            vbr(step, 1u);
            vsub(step, next_id, from, multirun, MODE_MERGING);
            vshls(dst, rank, 2, ends, MODE_ZEROING);
            auto* dest = plan + part * track3::indexer::ResidentPlanWords;
            vscatter(from, dest, dst, ends);
            vadds(dst, dst, 1u, ends, MODE_ZEROING);
            vscatter(step, dest, dst, ends);
            vadds(dst, dst, 1u, ends, MODE_ZEROING);
            vscatter(start, dest, dst, ends);
            vadds(dst, dst, 1u, ends, MODE_ZEROING);
            vscatter(rows, dest, dst, ends);
        }
    }
}

__aicore__ inline void map_vector_run_plans(int capacity)
{
    using namespace track3::indexer;
    WordTile<64> ids;
    WordTile<2 * ResidentPlanWords> plan;
    WordTile<16> scratch;
    TASSIGN(ids, 0);
    TASSIGN(plan, 64 * sizeof(int32_t));
    TASSIGN(scratch, SourceRunScratchUb);
    prefix_run_packets(ids.data(), plan.data(), scratch.data(), capacity);
    PtoSetWaitFlag<PIPE_V, PIPE_S>();
    if (scratch.GetValue(4) | scratch.GetValue(5)) trap();
}
