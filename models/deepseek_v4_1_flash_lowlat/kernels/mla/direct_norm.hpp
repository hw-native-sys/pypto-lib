// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// Instantiate once per local argument layout after mega_hc_mesh.hpp.
#if defined(__DAV_VEC__)
template <int Begin, int End, int NormEnd, int ResidualFlag, int NormFlag, uint16_t MeshDone, uint16_t NormDone,
          class Prefetch = hc_reduce::NoPrefetch>
__aicore__ inline void direct_norm(Args args, int v, __gm__ float* mix, __gm__ BF* bf16, int hops,
                                   Prefetch prefetch = {}) {
    const int epoch = static_cast<int>(args[EPOCH]);
    if (!direct_hc(args, epoch)) trap();
#ifdef MLA_SOURCE_MODE
    constexpr bool from_source = true;
#else
    constexpr bool from_source = false;
#endif
    hc_reduce::pull(v, args[RANK], epoch, hops, reinterpret_cast<__gm__ int64_t*>(args[WIN_CTX]),
                hc_tag(args, epoch), data<BF>(args, MESH_WINDOW), data<int32_t>(args, MESH_SIGNAL),
                data<float>(args, X_HC_IN), data<float>(args, RESIDUAL), mix, data<BF>(args, NORM_WEIGHT),
                data<float>(args, SQ), data<float>(args, MIXES), from_source, prefetch);
    mega_sync::aiv_signal<MeshDone>();
#if defined(PAIRED_FFN) && defined(DSPARK_RESIDENT_GROUP)
    const bool send = reuse_pair::hc_projection(v >> 1);
#else
    const bool send = v >= 2 * Begin && v < 2 * End;
#endif
    if (!(v & 1) && send) {
        mega_sync::aiv_wait<MeshDone, PIPE_S>();
        set_intra_block(PIPE_S, ResidualFlag);
    } else {
        mega_sync::aiv_wait<MeshDone, PIPE_MTE2>();
    }
    hc_reduce::normalize(v, data<float>(args, SQ), bf16, data<int8_t>(args, X), data<uint8_t>(args, SX), from_source);
#ifdef MLA_SOURCE_MODE
    // The four Sinkhorn owners acquire this row vector on NormDone.
    if (v == 40) compute_inv_rms(args, 8);
#endif
#ifdef PAIRED_FFN
    hybrid::hybrid_front::expand_stripe(data<uint8_t>(args, COLLAPSED), v);
#endif
    mega_sync::aiv_signal<NormDone>();
    if (!(v & 1) && v < 2 * NormEnd) {
        mega_sync::aiv_wait<NormDone, PIPE_MTE3>();
        set_intra_block(PIPE_MTE3, NormFlag);
        PtoSetWaitFlag<PIPE_V, PIPE_MTE2>();
    } else {
        mega_sync::aiv_wait<NormDone, PIPE_MTE2>();
    }
}
#endif
