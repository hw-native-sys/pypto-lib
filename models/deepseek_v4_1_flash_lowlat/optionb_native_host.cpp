// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "optionb_native_device.hpp"
#include "percounter_launch_barrier.h"
#include "tensor.h"

#include <time.h>

extern "C" void launch_optionb_cycle(const optionb::SegmentPacket *, void *);

extern "C" uint64_t align_and_launch(int device, const optionb::SegmentPacket *args, void *stream)
{
    if (!simpler::a5::wait_for_percounter_launch_group(device)) {
        return 0;
    }
    timespec now{};
    clock_gettime(CLOCK_MONOTONIC, &now);
    launch_optionb_cycle(args, stream);
    return static_cast<uint64_t>(now.tv_sec) * 1000000000 + now.tv_nsec;
}

extern "C" uint64_t abi_tensor_size()
{
    return sizeof(Tensor);
}

extern "C" void fill_tensor_layout(
    Tensor *descriptor, uint64_t address, const uint32_t *shape, uint32_t dims, uint8_t dtype)
{
    *descriptor = simpler::hbg::make_tensor_external(reinterpret_cast<void *>(address), shape, dims,
                                                     static_cast<DataType>(dtype));
}
