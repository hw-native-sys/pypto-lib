// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// Gate-only launch. The seven Engram publishers use four spare workers
// and three receive-only workers, leaving all HC senders free to issue.
#define kernel_entry inline engram_common_entry
#include "mega_engram_tp8.cpp"
#undef kernel_entry

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    set_atomic_none();
    set_mask_norm();
    set_vector_mask(-1, -1);
    set_ctrl(sbitset0(get_ctrl(), 60));
    const int v = get_block_idx(args);
    if (args[V_MODE] == 4 && ((v >= 52 && v < 55) || v >= 60))
        engram_publish_peer(args, v < 55 ? v - 52 : v - 57);

    const int rank = static_cast<int>(args[V_RANK]);
    const int epoch = static_cast<int>(args[V_MESH_EPOCH]);
    const int laneRow = ((epoch - 1) & 1) * 128;
    mega_sync::one_hop_mesh_exchange<ENGRAM_AIV_MESH_READY>(
        v, rank, epoch, args[V_MESH_WIN_CTX], v_data<BF>(args, V_MESH_PARTIAL),
        v_data<BF>(args, V_MESH_WINDOW), v_data<int32_t>(args, V_MESH_SIGNAL));

    if (v < 60) {
        const int row_group = v / 20;
        const int col = (v % 20) * 256;
        auto mix = v_data<float>(args, V_MESH_HC_MIX);
        auto win = v_data<BF>(args, V_MESH_WINDOW);
        auto res = v_data<float>(args, V_MESH_RESIDUAL);
        auto xhc = v_data<float>(args, V_X_HC);
        if (row_group < 2)
            mesh_hc_post_strip<3, false, true, false>(mix, win, res, xhc, nullptr, nullptr, row_group * 3, col, laneRow);
        else
            mesh_hc_post_strip<2, false, true, false>(mix, win, res, xhc, nullptr, nullptr, 6, col, laneRow);
    }
    mega_sync::aiv_signal<ENGRAM_AIV_MESH_DONE>();
    mega_sync::aiv_wait<ENGRAM_AIV_MESH_DONE, PIPE_MTE2>();
    engram_gate_direct(args, v);
    pipe_barrier(PIPE_ALL);
}
