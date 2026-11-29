// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include <pto/pto-inst.hpp>
#include "optionb_native_device.hpp"
#include "optionb_native_target.hpp"

extern "C" __global__ AICORE void DsparkOptionBSegment(__gm__ const optionb::SegmentPacket *args)
{
#ifdef __CCE_AICORE__
#ifdef __DAV_VEC__
    const int role = 1 + get_subblockid();
#else
    constexpr int role = 0;
#endif
    if (args->version == optionb::TargetVersion) {
        optionb::run_target(reinterpret_cast<__gm__ const optionb::TargetPacket *>(args), get_block_idx(), role);
    } else if (args->version == optionb::CompactTargetVersion) {
        const auto *packet = reinterpret_cast<__gm__ const optionb::CompactTargetPacket *>(args);
        optionb::run_target(&packet->target, get_block_idx(), role, packet->decode_receipt);
    } else if (args->version == optionb::DecodeTargetVersion) {
        const auto *packet = reinterpret_cast<__gm__ const optionb::DecodeTargetPacket *>(args);
        optionb::run_target(&packet->compact.target, get_block_idx(), role, packet->compact.decode_receipt, packet->upload_flag);
    } else if (args->version == 2) {
        optionb::run_segment(args, get_block_idx(), role);
    }
#endif
}

extern "C" void launch_optionb_cycle(const optionb::SegmentPacket *args, void *stream)
{
    DsparkOptionBSegment<<<32, nullptr, stream>>>(args);
}
