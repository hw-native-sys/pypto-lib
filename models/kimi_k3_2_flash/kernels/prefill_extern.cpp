// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#include "prefill.hpp"
#include "extern.hpp"

namespace {
template <int Heads> __aicore__ inline void launch(Args args, Grid grid) {
    prompt::compute<Heads>(
        grid, buffer<uint8_t>(args, 0), buffer<uint8_t>(args, 1), buffer<uint8_t>(args, 2), buffer<uint8_t>(args, 3),
        buffer<BF>(args, 4), buffer<uint8_t>(args, 5), buffer<uint8_t>(args, 6), buffer<uint8_t>(args, 7),
        buffer<uint8_t>(args, 8), buffer<BF>(args, 9), buffer<BF>(args, 10), buffer<BF>(args, 11),
        buffer<uint8_t>(args, 12), buffer<uint8_t>(args, 13), buffer<float>(args, 14), buffer<uint8_t>(args, 15),
        buffer<uint8_t>(args, 16), buffer<float>(args, 17), buffer<float>(args, 18), buffer<float>(args, 19),
        buffer<BF>(args, 20), buffer<float>(args, 21), buffer<BF>(args, 22), buffer<BF>(args, 23),
        buffer<float>(args, 24), buffer<BF>(args, 25), buffer<uint8_t>(args, 26), scalar(args, 27),
        scalar(args, 28), scalar(args, 29), tensor(args, 0)->shapes[0]);
}
} // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
    auto grid = worker_grid(args);
    if (tensor(args, 18)->shapes[0] == 8)
        launch<8>(args, grid);
    else
        launch<64>(args, grid);
}
