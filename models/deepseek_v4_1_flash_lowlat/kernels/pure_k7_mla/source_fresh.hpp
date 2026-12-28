// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// The L14 gate has already updated all four streams. This is the
// Source argument specialization of the shared fresh normalization.
#if defined(__DAV_VEC__)
namespace {
template <int SqStart, bool ZeroPadTo16, int LocalHcReady, int LocalNormReady, bool FlushNormWait>
__aicore__ inline void fresh_hc_normalize(Args args, int v, int active, __gm__ float* x_hc_src,
                                          __gm__ float* pre_src, Field col_field) {
    if (v < active) {
        hc_head_norm_row(x_hc_src, pre_src, data<BF>(args, NORM_WEIGHT), data<BF>(args, col_field), v);
    } else if (ZeroPadTo16 && v < 16) {
        Vec<BF, 1, 5120> zero;
        TASSIGN(zero, 0);
        TEXPANDS(zero, BF(0));
        computed();
        store_vec<BF, 1, 5120>(data<BF>(args, col_field) + v * 5120, zero);
    } else if (v >= SqStart && v < SqStart + 20) {
        hc_sq_tile(x_hc_src, data<float>(args, SQ), v - SqStart);
    } else if (v >= 60) {
        Vec<float, 16, 32> zero;
        TASSIGN(zero, 0);
        TEXPANDS(zero, 0.0f);
        computed();
        store_vec<float, 16, 32>(data<float>(args, MIXES) + (v - 60) * 512, zero);
    }
    mega_sync::aiv_signal<mega_sync::AIV_MESH_DONE>();
    const int worker = v >> 1;
    const int lane = v & 1;
    const bool fwd_hc = lane == 0 && worker >= 28 && worker < 32;
    if (fwd_hc) {
        mega_sync::aiv_wait<mega_sync::AIV_MESH_DONE, PIPE_MTE3>();
        set_intra_block(PIPE_MTE3, LocalHcReady);
    } else if (v <= 40) {
        mega_sync::aiv_wait<mega_sync::AIV_MESH_DONE, PIPE_MTE2>();
    } else {
        mega_sync::aiv_wait<mega_sync::AIV_MESH_DONE, PIPE_MTE3>();
    }

    if (v < 40) {
        const int col = v * 128;
        Tile<TileType::Vec, BF, 16, 128, BLayout::RowMajor, -1, 128> source(active);
        Tile<TileType::Vec, BF, 16, 128, BLayout::RowMajor, 16, 128, SLayout::NoneBox, 512,
             PadValue::Zero> padded;
        static_assert(16 * 128 * 2 <= 29696);
        TASSIGN(source, 0);
        TASSIGN(padded, 0);
        if (active > 0)
            load_rows<BF, 128, 5120>(source, data<BF>(args, col_field) + col, active);
        loaded();
        TFILLPAD<TFillPadMode::InPlace>(padded, source);
        quantize_norm<5120, 0>(args, col, X, SX);
    } else if (v == 40) {
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        hc_inv_rms_rows(data<float>(args, SQ), data<float>(args, INV_RMS), active);
    }
    mega_sync::aiv_signal<mega_sync::AIV_NORM_DONE>();
    const bool fwd_norm = lane == 0 && worker < 28;
    if (fwd_norm) {
        mega_sync::aiv_wait<mega_sync::AIV_NORM_DONE, PIPE_MTE3>();
        set_intra_block(PIPE_MTE3, LocalNormReady);
        if constexpr (FlushNormWait) {
            if (v <= 40) {
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
            }
        }
    } else {
        mega_sync::aiv_wait<mega_sync::AIV_NORM_DONE, PIPE_MTE2>();
    }
}

} // namespace
#endif
