// Included within the direct Source namespace on AIV.
#pragma once

constexpr int CoarseDrop = 8;
constexpr int CoarseOfferWords = 32;
constexpr int CoarsePass = 1;
static_assert(LongPoolPrefix + CoarseOfferWords <= ScoreWords);

__aicore__ inline int source_coarse_blocks(const __gm__ SourceArgs& args, int row)
{
    return (::dsv41::load_device_i32(pointer<int32_t>(args.request)) + row + Coarse) / Coarse;
}

__aicore__ inline __gm__ uint32_t* source_coarse_offer(const __gm__ Mesh& mesh, int owner, int row)
{
    return long_pool_slot(mesh, owner, row) + LongPoolPrefix;
}

// Convert higher original IDs to lower reversed IDs. The same priority
// encoder now ranks lower scores and, on ties, higher original IDs first.
__tf__ __aicore__ inline void reverse_source_coarse(
    ScoreRecords::TileDType __in__ records, ScoreRecords::TileDType __out__ reversed,
    WordTile<CoarseOfferWords>::TileDType __out__ offer,
    int first, int count)
{
    auto* src = reinterpret_cast<__ubuf__ uint32_t*>(__cce_get_tile_ptr(records));
    auto* dst = reinterpret_cast<__ubuf__ uint32_t*>(__cce_get_tile_ptr(offer));
    auto* reversed_values = reinterpret_cast<__ubuf__ uint32_t*>(__cce_get_tile_ptr(reversed));
    __VEC_SCOPE__ {
        const MaskReg lanes = pset_b32(PAT_ALL);
        RegTensor<uint32_t> index, max_id, split, sign, invalid;
        RegTensor<int32_t> checks;
        vci((RegTensor<int32_t>&)index, 0, INC_ORDER);
        vbr(max_id, 32767u);
        vbr(split, 0xffffu);
        vbr(sign, 0x8000u);
        vbr(invalid, 0xffffffffu);
        vbr(checks, 1);
        for (uint16_t off = 0; off < LongPoolPrefix; off += 64) {
            RegTensor<uint32_t> value, ordinal, id, target, score;
            vlds(value, src, off, NORM);
            vadds(ordinal, index, off, lanes, MODE_ZEROING);
            vmuls(target, ordinal, MaxRanks, lanes, MODE_ZEROING);
            vadds(target, target, first, lanes, MODE_ZEROING);
            vshrs(id, value, 16, lanes, MODE_ZEROING);
            MaskReg live, valid, missing;
            vcmps_lt(live, ordinal, count, lanes);
            vcmp_eq(valid, id, target, live);
            vcmp_ne(missing, id, target, live);
            vdup(checks, 0, missing, MODE_MERGING);
            vsub(id, max_id, id, lanes);
            vshls(id, id, 16, lanes, MODE_ZEROING);
            vand(score, value, split, lanes, MODE_ZEROING);
            vxor(score, score, sign, lanes, MODE_ZEROING);
            vor(value, score, id, lanes, MODE_ZEROING);
            vsel(value, value, invalid, valid);
            vsts(value, reversed_values, off, NORM_B32, lanes);
        }
        vcmin(checks, checks, lanes);
        vsts((RegTensor<uint32_t>&)checks, dst, CoarseOfferWords - 1, ONEPT_B32, pset_b32(PAT_VL1));
    }
}

__aicore__ __attribute__((noinline)) inline void publish_source_coarse(const __gm__ SourceArgs& args, int row)
{
    const int blocks = source_coarse_blocks(args, row);
    if (blocks <= 0 || blocks > Pool + CoarseDrop) return;
    const int first = (args.coarse.rank + row) % MaxRanks;
    const int count = (blocks - first + MaxRanks - 1) / MaxRanks;
    constexpr int Width = 512;
    ScoreSort sort;
    WordTile<CoarseOfferWords> reversed;
    TASSIGN(reversed, SelectedUb);
    TEXPANDS(sort.records, 0xffffffffu);
    TEXPANDS(reversed, static_cast<int32_t>(InvalidPriority));
    PtoSetWaitFlag<PIPE_V, PIPE_MTE2>();
    Tile<TileType::Vec, uint32_t, 1, LongPoolPrefix> input;
    TASSIGN(input, 0);
    GM<uint32_t, 1, LongPoolPrefix> raw(long_pool_slot(args.coarse, args.coarse.rank, row));
    PtoSetWaitFlag<PIPE_MTE3, PIPE_MTE2>();
    TLOAD(input, raw);
    PtoSetWaitFlag<PIPE_MTE2, PIPE_V>();
    reverse_source_coarse(sort.records.data(), sort.records.data(), reversed.data(), first, count);
    PtoSetWaitFlag<PIPE_V, PIPE_S>();
    const auto valid = reversed.GetValue(CoarseOfferWords - 1);
    if (valid == CoarsePass && blocks > Pool) {
        sort.sort(Width);
        ScoreRecords priorities;
        TASSIGN(priorities, SelectedUb);
        copy_ranked<false, true>(sort.records.data(), sort.a.data(), priorities.data(), CoarseOfferWords);
        PtoSetWaitFlag<PIPE_V, PIPE_S>();
        Tile<TileType::Vec, uint32_t, 1, CoarseOfferWords - CoarseDrop> pad;
        TASSIGN(pad, SelectedUb + CoarseDrop * sizeof(uint32_t));
        TEXPANDS(pad, InvalidPriority);
        PtoSetWaitFlag<PIPE_V, PIPE_S>();
    }
    reversed.SetValue(CoarseOfferWords - 1, valid == CoarsePass ? InvalidPriority : 0);
    PtoSetWaitFlag<PIPE_S, PIPE_MTE3>();
    GlobalRow<CoarseOfferWords> wire(reinterpret_cast<__gm__ int32_t*>(
        source_coarse_offer(args.coarse, args.coarse.rank, row)));
    TSTORE<static_cast<pto::TStoreL2Hint>(12)>(wire, reversed);
}

__tf__ __aicore__ inline void source_coarse_apply_holes(
    WordTile<CoarseDrop>::TileDType __in__ holes_arg, WordTile<Pool>::TileDType __out__ dst_arg, uint16_t drop)
{
    auto* holes = reinterpret_cast<__ubuf__ int32_t*>(__cce_get_tile_ptr(holes_arg));
    auto* dst = reinterpret_cast<__ubuf__ int32_t*>(__cce_get_tile_ptr(dst_arg));
    __VEC_SCOPE__ {
        const MaskReg lanes = pset_b32(PAT_ALL);
        RegTensor<int32_t> lane;
        vci(lane, 0, INC_ORDER);
        for (uint16_t offset = 0; offset < Pool; offset += 64) {
            RegTensor<int32_t> id;
            vadds(id, lane, offset, lanes, MODE_ZEROING);
            for (uint16_t i = 0; i < drop; ++i) {
                RegTensor<int32_t> hole;
                MaskReg shift;
                vlds(hole, holes, i, BRC_B32);
                vcmp_ge(shift, id, hole, lanes);
                vadds(id, id, 1, shift, MODE_MERGING);
            }
            vsts(id, dst, offset, NORM_B32, lanes);
        }
    }
}

__aicore__ __attribute__((noinline)) inline bool merge_source_coarse(const __gm__ SourceArgs& args, int row)
{
    const int blocks = source_coarse_blocks(args, row);
    if (blocks <= 0 || blocks > Pool + CoarseDrop) return false;
    const auto& mesh = args.coarse;
    ScoreSort sort;
    WordTile<Pool> ids;
    TASSIGN(ids, SelectedUb);
    for (int hop = 0; hop < MaxRanks; ++hop) {
        const int peer = mesh.rank ^ hop;
        auto* slot = source_coarse_offer(mesh, peer, row);
        if (peer != mesh.rank) slot = peer_address(slot, mesh, peer);
        Tile<TileType::Vec, uint32_t, 1, CoarseOfferWords> part;
        TASSIGN(part, peer * CoarseOfferWords * sizeof(uint32_t));
        GM<uint32_t, 1, CoarseOfferWords> src(slot);
        TLOAD<TLoadL2Hint::NotAllocKeep>(part, src);
    }
    PtoSetWaitFlag<PIPE_MTE2, PIPE_S>();
    for (int peer = 0; peer < MaxRanks; ++peer)
        if (sort.records.GetValue((peer + 1) * CoarseOfferWords - 1) != InvalidPriority) return false;
    const int drop = blocks - Pool;
    if (drop <= 0) {
        dense_pool_ids(ids.data(), blocks, blocks);
    } else {
        // Retire the MTE2 receipts before interpreting the arrays as vector inputs.
        PtoSetWaitFlag<PIPE_S, PIPE_V>();
        rank_scores<CoarseOfferWords, true>(sort.records.data(), sort.ids.data(), sort.keys.data(),
                                           sort.a.data(), sort.b.data(), MaxRanks * CoarseOfferWords);
        WordTile<2 * ScoreWords> order;
        WordTile<CoarseDrop> selected;
        TASSIGN(order, 3 * ScoreBytes);
        TASSIGN(selected, SelectedUb + Pool * sizeof(int32_t));
        PtoSetWaitFlag<PIPE_V, PIPE_S>();
        int holes[CoarseDrop];
        for (int i = 0; i < drop; ++i) {
            const auto priority = static_cast<uint32_t>(order.GetValue(2 * i));
            const auto tie = static_cast<int>(priority & 32767u);
            const int hole = (priority & 0x80000000u) ? 32767 - tie : tie;
            int pos = i;
            while (pos > 0 && holes[pos - 1] > hole) {
                holes[pos] = holes[pos - 1];
                --pos;
            }
            holes[pos] = hole;
        }
        for (int i = 0; i < drop; ++i) selected.SetValue(i, holes[i]);
        PtoSetWaitFlag<PIPE_S, PIPE_V>();
        source_coarse_apply_holes(selected.data(), ids.data(), drop);
    }
    auto* packet = pointer<int64_t>(args.merge_coarse);
    GlobalRow<Pool> dst(phase2_data<int32_t>(packet, 3) + row * Pool);
    PtoSetWaitFlag<PIPE_V, PIPE_MTE3>();
    TSTORE(dst, ids);
    return true;
}
