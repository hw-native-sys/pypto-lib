// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
#include "markov_epilogue.hpp"

namespace lowlat::draft {
struct DraftHeadStages {
    __aicore__ inline void draft_project(const HeadPacket& packet, Args args, int cluster, int lane) const
    {
        const int first = packet.rank * kVocabPerRank + head::first_col(cluster);
#ifdef __DAV_CUBE__
        auto* weights = reinterpret_cast<__gm__ BF*>(packet.weights);
        head_projection::prime<false>(weights, cluster);
        InlineMarkovTable0Epilogue epilogue{tensor_data<BF>(args, MARKOV_W2) + first * K};
        markov_table::prime_anchor(args);
        mega_sync::aic_wait_aiv0<lm_head_impl::LM_LOCAL_X_READY, PIPE_MTE2>();
        head_projection::project(reinterpret_cast<__gm__ BF*>(packet.normalized), weights, cluster, epilogue);
        markov_table::project(args, cluster);
#else
        markov_table::propose(args, cluster, lane, packet.rank, first);
#endif
    }
};
} // namespace lowlat::draft
