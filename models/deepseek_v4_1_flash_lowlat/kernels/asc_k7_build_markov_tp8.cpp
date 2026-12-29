// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// One-shot build of the native rank-local Markov bias table.
#define DSV41_PROFILE_MODE 0
#define DSPARK_TIMING_OFF 1
#define DSV41_K7_RESIDENT
#define TRACK3_HEAD_KERNEL DsparkK7Head
#define TRACK3_HEAD_LAUNCH launch_dspark_k7_head

#include "asc_k7_hbg_common.hpp"
#include "intrinsic.h"

namespace {
#if defined(__DAV_CUBE__)
__aicore__ inline int logical_cluster(__gm__ int64_t* args) {
    return get_block_idx(args);
}
#endif

__aicore__ inline int logical_blocks(__gm__ int64_t* args) {
    return get_block_num(args);
}
} // namespace

#if defined(__DAV_CUBE__)
#pragma clang section rodata=".text.asc_k7.rodata" data=".text.asc_k7.data"
#include "kernels/mk_aux_markov_resident.hpp"
namespace dsv41_k7::runtime {
class TargetTrace;
}
#include "ascend_kernels/draft/markov_table_tp8.hpp"
#pragma clang section rodata="" data=""
#endif

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    if (logical_blocks(args) != 32) {
        trap();
    } else {
        const auto* handles = asc_k7_handles(args);
#if defined(__DAV_CUBE__)
        dsv41_k7::draft::markov_table::build(reinterpret_cast<__gm__ bfloat16_t*>(handles[0]),
                                          reinterpret_cast<__gm__ bfloat16_t*>(handles[1]),
                                          reinterpret_cast<__gm__ float*>(handles[2]), logical_cluster(args));
#else
        (void)handles;
#endif
    }
    asc_k7_exit_fence();
}
