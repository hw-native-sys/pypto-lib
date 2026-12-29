// Copyright (c) PyPTO Contributors.
#pragma once

__aicore__ inline void issue_scores(int b) {
    using namespace dsv41_k7::runtime::reuse::gather;
    constexpr int cc = 196608;
    // One 160-column rectangle. Each L0B reader covers two slots
    // while only the third slot is free for the next K64 extraction.
    constexpr int pitch = 64 * 160 * 2;
    static_assert(3 * pitch <= 65536);
    TransposedMat<512, 160> keys;
    TASSIGN(keys, L1::k);
    gather::Acc<16, 160> product;
    TASSIGN(product, 196608);

#pragma unroll
    for (int chunk = 0; chunk < 4; ++chunk) {
        Left<16, 128> x;
        Right<128, 160> bank;
        Right<64, 160> first, second;
        TASSIGN(x, 16384 + chunk * 4096);
        TASSIGN(bank, (chunk & 1) * pitch);
        TASSIGN(first, (chunk & 1) * pitch);
        TASSIGN(second, ((chunk & 1) + 1) * pitch);
        if (!chunk) {
            TEXTRACT(bank, keys, 0, 0);
            gather::Mat<16, 512> query;
            Left<16, 512> full;
            TASSIGN(query, L1::q);
            TASSIGN(full, 16384);
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
            TEXTRACT(full, query, 0, 0);
        } else if (chunk & 1) {
            TEXTRACT(second, keys, chunk * 128 + 64, 0);
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
            TEXTRACT(first, keys, chunk * 128, 0);
        } else {
            TEXTRACT(first, keys, chunk * 128, 0);
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
            TEXTRACT(second, keys, chunk * 128 + 64, 0);
        }
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID4);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID4);
        if (!chunk)
            TMATMUL(product, x, bank);
        else
            TMATMUL_ACC(product, product, x, bank);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
    }
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    Score values;
    gather::Acc<16, 64> result;
    TASSIGN(values, SCORE_UB);
    TASSIGN(result, cc);
    {
        if (rotary(b)) {
            Score pair;
            TASSIGN(pair, PairedScoreUb);
            TMOV<STPhase::Unspecified, Score, decltype(result), AccToVecMode::SingleModeVec0, ReluPreMode::NoRelu>(
                pair, result);
            set_intra_block(PIPE_FIX, PairedScore);
        } else {
            TMOV<STPhase::Unspecified, Score, decltype(result), AccToVecMode::SingleModeVec1, ReluPreMode::NoRelu>(
                values, result);
            set_intra_block(PIPE_FIX, FLAG_SCORE_READY + 16);
        }
        WindowScore tail;
        WindowAcc window;
        TASSIGN(window, cc + 4096);
        TASSIGN(tail, WINDOW_SCORE_UB);
        TMOV<STPhase::Unspecified, WindowScore, WindowAcc, AccToVecMode::SingleModeVec0, ReluPreMode::NoRelu>(tail,
                                                                                                              window);
        set_intra_block(PIPE_FIX, ToWindow);
    }
    {
        TASSIGN(result, cc + 6144);
        TMOV<STPhase::Unspecified, Score, decltype(result), AccToVecMode::SingleModeVec0, ReluPreMode::NoRelu>(values,
                                                                                                               result);
        set_intra_block(PIPE_FIX, FLAG_SCORE_READY);
    }
}

// The two linear operands reconstruct the same eight 512-wide heads
// in L1. Each 448-column slab is followed by its own 64-column tail.
__aicore__ inline void scores(InputRef f, int b) {
    using namespace dsv41_k7::runtime::reuse::gather;
    using Lead = Tile<TileType::Mat, BF, 16, 448, BLayout::ColMajor, 8, 448, SLayout::RowMajor, 512, PadValue::Zero>;
    using Last = Tile<TileType::Mat, BF, 16, 64, BLayout::ColMajor, 8, 64, SLayout::RowMajor, 512, PadValue::Zero>;
    Lead q;
    Last tail;
    TASSIGN(q, L1::q);
    TASSIGN(tail, L1::q + 14336);
    auto *base = at<BF>(f, QUERY);
    ND<BF, 8, 448> src(base + token(b) * 3584);
    ND<BF, 8, 64> rope(base + 28672 + token(b) * 512);
    wait_flag_dev(PIPE_MTE2, Queries);
    TLOAD(q, src);
    TLOAD(tail, rope);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    raw_panel<L1::split>(output_panel(f, b), 0);
    raw_panel<Bank::oa>(output_panel(f, b) + Bank::ob, Bank::ob);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
    set_ctrl(sbitset0(get_ctrl(), 51));
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    wait_intra_block(PIPE_MTE1, Keys + 16);
    wait_intra_block(PIPE_MTE1, WindowKeys);
    wait_intra_block(PIPE_MTE1, Keys);
    issue_scores(b);
    set_ctrl(sbitset1(get_ctrl(), 51));
}

// Packed two BF16 probability domains per V lane. A K64 x N512 product
// consumes both banks in one issue and produces two unrounded numerators.
template <int Side> __aicore__ inline void values(InputRef f, int b, __gm__ float *dst) {
    gather::Mat<160, 512> keys;
    gather::Right<64, 512> v;
    gather::Mat<32, 64> probs;
    gather::Left<16, 64> p;
    gather::Acc<16, 512> sum;
    TASSIGN(keys, L1::k);
    TASSIGN(v, 0);
    TASSIGN(probs, L1::p);
    TASSIGN(p, 2048 * Side);
    TASSIGN(sum, 32768 * Side);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
    TEXTRACT(v, keys, Side ? 0 : 96, 0);
    if (Side && rotary(b))
        wait_intra_block(PIPE_MTE1, PairedP);
    else
        wait_intra_block(PIPE_MTE1, gather::FLAG_P_READY + 16 * Side);
    TEXTRACT(p, probs, 16 * Side, 0);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    TMATMUL(sum, p, v);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
    ND<float, 16, 512> out(dst);
    TSTORE(out, sum);
}

__aicore__ inline void sparse(InputRef f, int b) {
    scores(f, b);
    auto *all = at<float>(f, PARTS);
    values<1>(f, b, all + first_part(b, 1) * 4096);
    gather::Mat<160, 512> keys;
    gather::Right<32, 512> v;
    gather::Mat<32, 32> weights;
    gather::Left<16, 32> p, extra;
    gather::Acc<16, 512> sum, tail;
    TASSIGN(keys, L1::k);
    TASSIGN(v, 0);
    TASSIGN(weights, L1::wp);
    TASSIGN(p, 4096);
    TASSIGN(extra, 5120);
    TASSIGN(sum, 65536);
    TASSIGN(tail, 98304);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
    TEXTRACT(v, keys, 64, 0);
    wait_intra_block(PIPE_MTE1, gather::WINDOW_P_READY);
    TEXTRACT(p, weights, 0, 0);
    if (window_tail(b))
        TEXTRACT(extra, weights, 16, 0);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    TMATMUL(sum, p, v);
    if (window_tail(b))
        TMATMUL(tail, extra, v);
    // Rear PV consumes the L0B bank after the last window product.
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
    auto *row = all + token(b) * 21 * 4096;
    Eight<512> live;
    TASSIGN(live, 65536);
    ND<float, 8, 512> out(row + reuse_window_slice(b) * 4096);
    TSTORE(out, live);
    if (window_tail(b)) {
        Eight<512> prefix;
        TASSIGN(prefix, 98304);
        ND<float, 8, 512> other(row + 4 * 4096);
        TSTORE(other, prefix);
    }
    set_intra_block(PIPE_FIX, WindowDone);
    if (!rotary(b))
        set_intra_block(PIPE_FIX, WindowDone + 16);
    values<0>(f, b, all + first_part(b, 0) * 4096);
    set_intra_block(PIPE_FIX, RearDone);
    if (!rotary(b))
        set_intra_block(PIPE_FIX, RearDone + 16);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
}
