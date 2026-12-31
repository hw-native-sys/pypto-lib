// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
// Keep the five PyPTO BF16 probability domains. A different maximum
// per 32-key pair would change P before the product with V.
namespace score {
#include "../reuse_attention.hpp"
#include "../reuse_pv.hpp"
}

__aicore__ inline void sparse(InputRef f, int b) {
    auto q = data<BF>(f, QUERY);
    const int row = token_of(b);
    if (!f.source) {
        // V0 publishes the compressed keys and the rotary tail together.
        if (hc_owner(b)) {
            wait_intra_block(PIPE_FIX, QueryReady);
            set_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID0);
        }
        mega_sync::aic_signal<AllQueries>();
        mega_sync::aic_wait<AllQueries, PIPE_MTE2>();
    }
    if (f.source) {
        score::admit_query<0, 384, 0>(q + row * 4096);
        score::admit_query<384, 128, 1>(q + row * 4096);
    } else {
        using Lead = Tile<TileType::Mat, BF, 16, 448, BLayout::ColMajor, 8, 448, SLayout::RowMajor, 512, PadValue::Zero>;
        using Last = Tile<TileType::Mat, BF, 16, 64, BLayout::ColMajor, 8, 64, SLayout::RowMajor, 512, PadValue::Zero>;
        Lead body;
        Last tail;
        TASSIGN(body, GATHER_Q_WIDE);
        TASSIGN(tail, GATHER_Q_WIDE + 14336);
        ND<BF, 8, 448> src(q + row * 3584);
        ND<BF, 8, 64> rope(q + 28672 + row * 512);
        // Retire the front's L1 reads before the first sparse refill.
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
        TLOAD(body, src);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        TLOAD(tail, rope);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
    }
    // OB stays in [0,168960) until the last OB extract. For non-window
    // workers prefetch the OA prefix below Q during sparse contractions.
    auto output = weights(f) + 28 * Bank::qa + 32 * Bank::qb + b * Bank::full;
    constexpr int Prefix = GATHER_Q_WIDE - Bank::ob;
    static_assert(Bank::ob <= split_attention::SA_WIN_KV_LO && Prefix > 0 && Prefix < Bank::oa);
    raw_panel<Bank::ob>(output, 0);
    if (!window_owner(b)) raw_panel<Prefix>(output + Bank::ob, Bank::ob);
    // MTE1 primes the first two key tiles before it waits for the query DMA.
    if (f.source || !hc_owner(b))
        wait_intra_block(PIPE_MTE1, QueryReady);
    else
        wait_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID0);
    wait_intra_block(PIPE_MTE1, QueryV1 + 16);
    score::compute_qk<false>();
    if (window_owner(b)) score::compute_qk<true>();
    set_ctrl(sbitset1(get_ctrl(), 51));
    auto parts = data<float>(f, PARTS) + row * Splits * SplitStride;
    score::project_values<false>(parts + (1 + comp_idx_of(b)) * SplitStride);
    mega_sync::aic_signal<AllCompressed>();
    if (window_owner(b)) score::project_values<true>(parts);
    PtoSetWaitFlag<PIPE_MTE1, PIPE_MTE2>();
    if (window_owner(b)) raw_panel<Bank::oa>(output + Bank::ob, Bank::ob);
    else raw_panel<Bank::oa - Prefix>(output + GATHER_Q_WIDE, GATHER_Q_WIDE);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
    mega_sync::aic_forward_to_aiv<AllCompressed, CompressedReady>();
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
    mega_sync::aic_signal<AllParts>();
    mega_sync::aic_wait<AllParts, PIPE_FIX>();
    set_intra_block(PIPE_FIX, PartsReady);
    set_intra_block(PIPE_FIX, PartsV1 + 16);
    PtoSetWaitFlag<PIPE_FIX, PIPE_M>();
}
