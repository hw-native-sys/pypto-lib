// Copyright (c) PyPTO Contributors.
// SPDX-License-Identifier: CANN-Open-Software-License-2.0
/*
MIT License

Copyright (c) 2025 DeepSeek

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
// PTO-ISA TopK for contiguous target verification rows.
#define DEEP_SELECT_IS_BUILD_ON_ASCEND 1

#include "tensor.h"
#include "intrinsic.h"
#include <cstdint>
#include <c_api/asc_simd.h>

template <typename T>
__aicore__ inline __gm__ T* sampling_data(__gm__ int64_t* args, uint32_t index) {
    auto* tensor = reinterpret_cast<__gm__ Tensor*>(args[index]);
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

__aicore__ inline int32_t sampling_dim(__gm__ int64_t* args, uint32_t index, uint32_t axis) {
    auto* tensor = reinterpret_cast<__gm__ Tensor*>(args[index]);
    return static_cast<int32_t>(tensor->shapes[axis]);
}

__aicore__ inline void topk_entry_body(__gm__ int64_t* args);
extern "C" __aicore__ __attribute__((section(".text"))) void kernel_entry(__gm__ int64_t* args) {
    topk_entry_body(args);
}

#pragma clang section text=".text.compact_helpers"
#include "sampling_topk.hpp"

__aicore__ inline void topk_entry_body(__gm__ int64_t* args) {
    using namespace topk_select_ascend_fp32;
    asc_init();
    const int64_t pc = asc_get_program_counter() & 0xFFFFFFFFFFFF;
    asc_icache_preload(reinterpret_cast<void*>(pc), 8);
    const uint32_t rows = sampling_dim(args, 1, 0);
    const uint32_t workers = get_block_num(args);
    RowArgs r;
    r.output_idx_offset = 0;
    r.valid_len = 129280;
    r.topk = 1024;
    r.return_value = true;
    r.abort_when_nan_found = true;
    r.idx_oob_fill = INT32_MAX;
    r.value_oob_fill = -__builtin_inff();
    for (uint32_t row = get_block_idx(args); row < rows; row += workers) {
        r.row_in = sampling_data<float>(args, 0) + row * 129280;
        r.row_out_value = sampling_data<float>(args, 1) + row * 1024;
        r.row_out_index = sampling_data<int32_t>(args, 2) + row * 1024;
        Kernel<SAMPLING_CONFIG>::run(r);
        asc_sync_pipe(PIPE_ALL);
    }
}
