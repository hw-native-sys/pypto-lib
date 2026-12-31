// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// TP8 pair exchange at the LM boundary. Each sender owns two BF16
// rows and one scalar release in the existing 16-row rank slot.
#pragma once

template <uint16_t Ready>
__aicore__ inline void head_mesh(int v, int rank, int epoch, int64_t context,
                                 __gm__ BF* partial, __gm__ BF* window, __gm__ int32_t* signals) {
    const int group = v / 15, lane = v % 15;
    const int bank = (epoch - 1) & 1;
    const int row = bank * 128 + group * 2;
    if (v < 60) {
        const bool reader = lane >= 7 && lane < 14;
        const int partner = reader ? lane - 7 : lane;
        const int peer = lane == 14 ? rank : partner + (partner >= rank);
        if (reader) {
            auto* word = reinterpret_cast<__gm__ uint32_t*>(window + (row + peer * 16 + 8) * K);
            for (unsigned polls = 0; ld_dev(word, 0) != static_cast<uint32_t>(epoch); ++polls)
                if (polls == 8000000) trap();
            st_dev(uint32_t{0}, word, 0);
        } else {
            Vec<BF, 2, K> pair;
            mega_sync::load_vec<BF, 2, K>(pair, 0, partial + group * 2 * K);
            auto* dst = window + (row + rank * 16) * K;
            if (peer != rank) {
#ifndef LM_HEAD_TARGET_TAP
                refresh_peers(context, rank, peer);
                dsb(DSB_DDR);
#endif
                dst = peer_address(dst, context, peer);
            }
            PtoSetWaitFlag<PIPE_MTE2, PIPE_MTE3>();
            mega_sync::store_vec<BF, 2, K>(dst, pair);
            PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
            dsb(DSB_DDR);
            if (peer != rank) {
                st_dev(static_cast<uint32_t>(epoch), reinterpret_cast<__gm__ uint32_t*>(dst + 8 * K), 0);
            } else {
                auto* progress = signals + (bank * 4 + group) * 32;
                dcci(progress, SINGLE_CACHE_LINE);
                atomicAdd(progress, 7);
                dcci(progress, SINGLE_CACHE_LINE);
            }
        }
    }
    mega_sync::aiv_signal_after_scalar<Ready, EVENT_ID6>();
    mega_sync::aiv_wait<Ready, PIPE_MTE2>();
}
