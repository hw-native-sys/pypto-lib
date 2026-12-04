// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.


#pragma once

#include <cstdint>

namespace resident {

struct DecodeReceipt {
    uint64_t device_begin;
    uint64_t device_end;
    int32_t live;
    int32_t position;
    int32_t count;
    int32_t anchor;
    int32_t accepted;
    int32_t can_draft;
    int32_t pending[5];
    uint32_t target_core_ns;
    uint64_t mk1_ns;
    uint64_t mesh0_ns;
    uint64_t mk2_ns;
    uint64_t mesh1_ns;
    uint64_t source_ns;
    uint64_t draft_layers_ns;
    uint64_t lm_markov_accept_ns;
    uint64_t device_other_ns;
};

static_assert(sizeof(DecodeReceipt) == 128);

} // namespace resident
