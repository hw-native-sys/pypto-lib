// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#include "update_rows.h"

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    refresh_task_args(args);
    // Fetch the first argument line while update_rows initializes the vector unit.
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(args), 0);
    update_rows</*InBlock=*/false>(args);
}
