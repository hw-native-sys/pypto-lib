// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

#pragma once

#include "mxfp8_projection_m16.hpp"
#include <pto/comm/pto_comm_inst.hpp>

#ifdef __DAV_VEC__
namespace dsv41 {

template <typename T>
__aicore__ inline __gm__ T* mesh_peer_address(__gm__ T* local, __gm__ int64_t* ctx, int peer)
{
    const int home = ctx[0];
    const auto offset = ctx[peer + 2] - ctx[home + 2];
    return reinterpret_cast<__gm__ T*>(reinterpret_cast<uint64_t>(local) + offset);
}

__aicore__ inline void mesh_peer_epoch(__gm__ int32_t* flag, int epoch)
{
    using Flag = GlobalTensor<int32_t, TileShape2D<int32_t, 1, 1>, BaseShape2D<int32_t, 1, 1>>;
    Flag target(flag);
    pto::comm::TNOTIFY(target, epoch, pto::comm::NotifyOp::Set);
}

}  // namespace dsv41
#endif
