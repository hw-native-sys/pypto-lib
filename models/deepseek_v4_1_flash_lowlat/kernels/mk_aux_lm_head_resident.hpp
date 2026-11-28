// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------


#pragma once

#include "mk_aux_vocab.hpp"

#define get_block_idx(args) get_block_idx()
#define get_block_num(args) get_block_num()
#if defined(__DAV_VEC__)
namespace dsv41::aux::lm_rms {
#define kernel_entry mk_aux_lm_rms
#include "hc_collapse_rms_quant.cpp"
#undef kernel_entry
}
#endif
namespace dsv41::aux::lm_projection {
#define kernel_entry mk_aux_lm_projection
#include "lm_vocab.cpp"
#undef kernel_entry
}
#undef get_block_idx
#undef get_block_num

namespace dsv41::aux {

struct LmHeadArgs {
    Mesh mesh;
    VocabJoin select;
    uint64_t norm;
    uint64_t projection;
    uint64_t receipt;
    uint32_t rows;
    uint32_t emit_draft_logits;
};
static_assert(sizeof(LmHeadArgs) == 128);

// Target projection packet uses full=0. Draft callers set full=2 and bind
// the logits directly to the following Markov invocation.
__aicore__ inline void run_lm_head(const __gm__ LmHeadArgs& args)
{
    const auto start = get_sys_cnt();
#if defined(__DAV_VEC__)
    if (role() == 1 && get_block_idx() < M) lm_rms::mk_aux_lm_rms(pointer<int64_t>(args.norm));
#endif
    join();
    lm_projection::mk_aux_lm_projection(pointer<int64_t>(args.projection));
    join();
    if (args.emit_draft_logits == 0)
        vocab_join(args.select, args.mesh, args.rows, args.mesh.phase);
    finish(args.receipt, args.mesh.epoch, start);
}

}  // namespace dsv41::aux
