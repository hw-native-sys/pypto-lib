// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once

namespace kimi_moe {
__aicore__ inline void barrier() {
    pipe_barrier(PIPE_ALL);
#ifdef __DAV_CUBE__
    wait_intra_block(PIPE_S, 10);
    wait_intra_block(PIPE_S, 26);
    ffts_cross_core_sync(PIPE_FIX, (1u << 8) | 1u);
    wait_flag_dev(PIPE_S, 1);
    set_intra_block(PIPE_S, 11);
    set_intra_block(PIPE_S, 27);
#else
    set_intra_block(PIPE_MTE3, 10);
    wait_intra_block(PIPE_S, 11);
#endif
}
} // namespace kimi_moe
