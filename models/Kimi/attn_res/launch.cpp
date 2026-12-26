// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#define KIMI_DIRECT_LAUNCH
#include "prepare_rows.h"
#include "end_rows.h"
#include "history_rows.h"
#include "output_rows.h"

extern "C" __global__ __vector__ void kimi_prepare(DirectArgs args) {
    prepare_rows<true>(args);
}

extern "C" __global__ __vector__ void kimi_initial_update(DirectArgs args) {
    update_rows<true, true>(args);
}

extern "C" __global__ __vector__ void kimi_update(DirectArgs args) {
    // run_update sends every regular one-token call to kimi_update_one.
    __builtin_assume(args.rows > 1);
    update_rows<true>(args);
}

extern "C" __global__ __vector__ void kimi_end(DirectArgs args) {
    end_rows<false>(args);
}

extern "C" __global__ __vector__ void kimi_end_history(DirectArgs args) {
    end_rows<true>(args);
}

extern "C" __global__ __vector__ void kimi_history(DirectArgs args) {
    history_rows(args);
}

extern "C" __global__ __vector__ void kimi_output(DirectArgs args) {
    output_rows(args);
}

extern "C" __global__ __vector__ void kimi_update_one(DirectArgs args) {
    update_rows</*InBlock=*/true, /*Initialize=*/false, /*SingleToken=*/true>(args);
}

extern "C" void run_prepare(void* stream, int workers, const DirectArgs* args) {
    kimi_prepare<<<workers, nullptr, stream>>>(*args);
}

extern "C" void run_update(void* stream, int workers, const DirectArgs* args, bool first) {
    if (first) {
        kimi_initial_update<<<workers, nullptr, stream>>>(*args);
    } else if (args->rows == 1) {
        kimi_update_one<<<workers, nullptr, stream>>>(*args);
    } else {
        kimi_update<<<workers, nullptr, stream>>>(*args);
    }
}

extern "C" void run_end(void* stream, int workers, const DirectArgs* args, bool append) {
    if (append) {
        kimi_end_history<<<workers, nullptr, stream>>>(*args);
    } else {
        kimi_end<<<workers, nullptr, stream>>>(*args);
    }
}

extern "C" void run_history(void* stream, int workers, const DirectArgs* args) {
    kimi_history<<<workers, nullptr, stream>>>(*args);
}

extern "C" void run_output(void* stream, int workers, const DirectArgs* args) {
    kimi_output<<<workers, nullptr, stream>>>(*args);
}
