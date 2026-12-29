// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once

#include "ascend_kernels/draft/lm_head_k7.hpp"
#include "kernels/mk_aux_accept_resident.hpp"
#include "kernels/mk_aux_lm_head_resident.hpp"
#include "kernels/mk_aux_markov_resident.hpp"

namespace asc_k7_tail {
__aicore__ inline void publish_epochs(const __gm__ dsv41_k7::draft::DraftTailPacket& packet) {
#if defined(__DAV_VEC__)
    using namespace dsv41::aux;
    using namespace dsv41_k7::draft;
    const auto& commit = *pointer<const CommitArgs>(packet.commit);
    auto* state = pointer<uint32_t>(commit.state);
    const auto generation = static_cast<uint32_t>(__builtin_cce_ld_dev(state + 2, 0)) + 1;
    const auto& select = *pointer<const DraftSelectBinding>(packet.target_select);
    const auto& context = *pointer<const DraftContextBinding>(packet.draft_context);
    const auto& first = *pointer<const DraftLayerPacket>(packet.draft_layers);
    const auto& attention = *pointer<const DraftAttentionBinding>(first.attention);
    auto* head = pointer<LmHeadArgs>(select.native_head);
    auto* markov = pointer<MarkovPacket<dsv41_k7::kSpecDraftTokens>>(packet.markov);
    __builtin_cce_st_dev(generation, &head->mesh.epoch, 0);
    __builtin_cce_st_dev(generation, &markov->mesh.epoch, 0);
    __builtin_cce_st_dev(generation, &pointer<Mesh>(context.main_mesh)->epoch, 0);
    const auto notice = static_cast<uint32_t>(__builtin_cce_ld_dev(pointer<uint32_t>(attention.hc_notice), 0));
    __builtin_cce_st_dev(notice / resident::hc_overlap::CreditsPerEpoch + 1,
                         pointer<uint32_t>(attention.hc_epoch), 0);
#endif
}
} // namespace asc_k7_tail
