// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

// Draft, persistent Markov, history, LM gather, and EOS kernels.

#if defined(LOWLAT_UNIT_commit_history)

//
#include <cstdint>

#ifndef __gm__
#define __gm__
#endif

#ifndef __aicore__
#if defined(__CPU_SIM)
#define __aicore__
#else
#define __aicore__ [aicore]
#endif
#endif

#include <pto/pto-inst.hpp>
#include "tensor.h"

#include "intrinsic.h"


using namespace pto;


// --- ptoas-generated code ---

template <typename Tensor>
static __aicore__ inline auto PTOAS__GLOBAL_TENSOR_DATA(Tensor &tensor)
    -> decltype(tensor.data()) {
  return tensor.data();
}


enum class PTOAutoSyncTailMode : int {
  kBarrierAll = 0,
  kSetWaitMte3ToSEvent0 = 1,
};

static __aicore__ inline void ptoas_auto_sync_tail(
    PTOAutoSyncTailMode mode = PTOAutoSyncTailMode::kBarrierAll) {
  switch (mode) {
  case PTOAutoSyncTailMode::kSetWaitMte3ToSEvent0:
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    break;
  case PTOAutoSyncTailMode::kBarrierAll:
  default:
    pipe_barrier(PIPE_ALL);
    break;
  }
}

template <typename Ptr>
static __aicore__ inline void PTOAS__DCCI_SINGLE_CACHE_LINE(Ptr ptr) {
  dcci((__gm__ void*)ptr, cache_line_t::SINGLE_CACHE_LINE);
}

static __aicore__ void commit_target_features_to_history(__gm__ int64_t* v1, __gm__ bfloat16_t* v2, __gm__ bfloat16_t* v3, int32_t v4, int32_t v5) {
  using T = float;

  #if defined(__DAV_VEC__)
  set_mask_norm();
  set_vector_mask(-1, -1);
  // pto: %c0_i64
  const int64_t v6 = 0;
  // pto: %c1_index
  const int64_t v7 = 1;
  // pto: %c6_index
  const int64_t v8 = 6;
  // pto: %c12288_index
  const int64_t v9 = 12288;
  // pto: %c136_index
  const int64_t v10 = 136;
  // pto: %c24_index
  const int64_t v11 = 8;
  // pto: %c0_index
  const int64_t v12 = 0;
  // pto: %c512_index
  const int64_t v13 = 1536;
  // pto: %c4_index
  const int64_t v14 = 4;
  // pto: %c11_index
  const int64_t v15 = 11;
  // pto: %c128_i64
  const int64_t v16 = 128;
  // pto: %s_dspark_target_hidden_out_bank__ssa_v7_view
  const int64_t v17 = 1;
  // pto: %s_dspark_target_hidden_out_bank__ssa_v7_view
  const int64_t v18 = 1;
  // pto: %s_dspark_target_hidden_out_bank__ssa_v7_view
  const int64_t v19 = 1;
  // pto: %s_dspark_target_hidden_out_bank__ssa_v7_view
  int64_t v20 = v8 * v9;
  // pto: %s_dspark_target_hidden_out_bank__ssa_v7_view
  int64_t v21 = v19 * v20;
  // pto: %s_dspark_target_hidden_out_bank__ssa_v7_view
  pto::Shape<1, 1, 1, -1, -1> v22 = pto::Shape<1, 1, 1, -1, -1>(v17, v18, v19, v8, v9);
  // pto: %s_dspark_target_hidden_out_bank__ssa_v7_view
  pto::Stride<-1, -1, -1, -1, -1> v23 = pto::Stride<-1, -1, -1, -1, -1>(v18 * v21, v21, v20, v9, v7);
  // pto: %s_dspark_target_hidden_out_bank__ssa_v7_view
  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v24 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v22, v23);
  // pto: %s_history_ring__ssa_v0_view
  const int64_t v25 = 1;
  // pto: %s_history_ring__ssa_v0_view
  const int64_t v26 = 1;
  // pto: %s_history_ring__ssa_v0_view
  const int64_t v27 = 1;
  // pto: %s_history_ring__ssa_v0_view
  int64_t v28 = v10 * v9;
  // pto: %s_history_ring__ssa_v0_view
  int64_t v29 = v27 * v28;
  // pto: %s_history_ring__ssa_v0_view
  pto::Shape<1, 1, 1, -1, -1> v30 = pto::Shape<1, 1, 1, -1, -1>(v25, v26, v27, v10, v9);
  // pto: %s_history_ring__ssa_v0_view
  pto::Stride<-1, -1, -1, -1, -1> v31 = pto::Stride<-1, -1, -1, -1, -1>(v26 * v29, v29, v28, v9, v7);
  // pto: %s_history_ring__ssa_v0_view
  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v32 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v3, v30, v31);
  dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
  // pto: %block_inline46132__ssa_v0
  int64_t v33 = (int64_t) v4;
  // pto: %0
  const int64_t v34 = 1;
  // pto: %0
  const int64_t v35 = 0;
  // pto: %0
  int64_t v36 = v33 / v11;
  // pto: %0
  bool v37 = v33 < v35;
  // pto: %0
  bool v38 = v11 < v35;
  // pto: %0
  bool v39 = v37 == v38;
  // pto: %0
  int64_t v40 = v33 % v11 != v35 && v37 != v38 ? v36 - v34 : v36;
  // pto: %1
  int64_t v41 = v33 % v11;
  // pto: %2, %3, %4
  int64_t v42 = v41 < v12 ? (int64_t) ((uint64_t) v41 + (uint64_t) v11) : v41;
  // pto: %5
  int64_t v43 = (int64_t) ((uint64_t) v42 * (uint64_t) v13);
  // pto: %advance_v1_inline46135__tile
  int64_t v44 = (v1)[v14];
  // pto: %start_inline46136__tile
  int64_t v45 = (v1)[v15];
  // pto: %6
  if (v40 < v44) {
    // pto: %8, %9
    ;
    int64_t v46 = (int64_t) ((uint64_t) v45 + (uint64_t) v40) % v16;
    // pto: %10, %11, %12
    ;
    int64_t v47 = v46 < v6 ? (int64_t) ((uint64_t) v46 + (uint64_t) v16) : v46;
    // pto: %feature_inline46138__ssa_v0
    ;
    Tile<TileType::Vec, bfloat16_t, 1, 1536, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v48 = Tile<TileType::Vec, bfloat16_t, 1, 1536, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v7, v13);
    // pto: %feature_inline46138__ssa_v0
    ;
    uint64_t v49 = (uint64_t) v6;
    TASSIGN(v48, v49);
    // pto: %13
    ;
    int64_t v50 = v40 < v12 ? v12 : v40;
    // pto: %14
    ;
    int64_t v51 = v43 < v12 ? v12 : v43;
    // pto: %s_dspark_target_hidden_out_bank__ssa_v7_pview
    ;
    __gm__ bfloat16_t* v52 = PTOAS__GLOBAL_TENSOR_DATA(v24);
    // pto: %s_dspark_target_hidden_out_bank__ssa_v7_pview
    ;
    const int64_t v53 = 0;
    // pto: %s_dspark_target_hidden_out_bank__ssa_v7_pview
    ;
    const int64_t v54 = 12288;
    // pto: %s_dspark_target_hidden_out_bank__ssa_v7_pview
    ;
    pto::Shape<1, 1, 1, 1, 1536> v55 = pto::Shape<1, 1, 1, 1, 1536>();
    // pto: %s_dspark_target_hidden_out_bank__ssa_v7_pview
    ;
    pto::Stride<12288, 12288, 12288, 12288, 1> v56 = pto::Stride<12288, 12288, 12288, 12288, 1>();
    // pto: %s_dspark_target_hidden_out_bank__ssa_v7_pview
    ;
    GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 1536>, pto::Stride<12288, 12288, 12288, 12288, 1>, pto::Layout::ND> v57 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 1536>, pto::Stride<12288, 12288, 12288, 12288, 1>, pto::Layout::ND>(v52 + (v53 + v50 * v54 + v51), v55, v56);
    TLOAD(v48, v57);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    // pto: %15
    ;
    int64_t v58 = v47 < v12 ? v12 : v47;
    // pto: %s_history_ring__ssa_v0_pview
    ;
    __gm__ bfloat16_t* v59 = PTOAS__GLOBAL_TENSOR_DATA(v32);
    // pto: %s_history_ring__ssa_v0_pview
    ;
    const int64_t v60 = 0;
    // pto: %s_history_ring__ssa_v0_pview
    ;
    const int64_t v61 = 12288;
    // pto: %s_history_ring__ssa_v0_pview
    ;
    pto::Shape<1, 1, 1, 1, 1536> v62 = pto::Shape<1, 1, 1, 1, 1536>();
    // pto: %s_history_ring__ssa_v0_pview
    ;
    pto::Stride<12288, 12288, 12288, 12288, 1> v63 = pto::Stride<12288, 12288, 12288, 12288, 1>();
    // pto: %s_history_ring__ssa_v0_pview
    ;
    GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 1536>, pto::Stride<12288, 12288, 12288, 12288, 1>, pto::Layout::ND> v64 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 1536>, pto::Stride<12288, 12288, 12288, 12288, 1>, pto::Layout::ND>(v59 + (v60 + v58 * v61 + v51), v62, v63);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    TSTORE(v64, v48);
  }
  #endif // __DAV_VEC__

  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}
// --- Kernel entry point ---
extern "C" __aicore__ __attribute__((always_inline)) void kernel_entry(__gm__ int64_t* args)
{
#if !defined(__CPU_SIM) && !defined(__COSTMODEL)
    // Reset AI Core atomic mode inherited from a prior kernel.
    set_atomic_none();
#endif

#if defined(__DAV_CUBE__) && !defined(__CPU_SIM) && !defined(__COSTMODEL)
    // Start cube tasks in FP32 mode, independent of a prior task's HF32 setting.
    set_ctrl(sbitset0(get_ctrl(), pto::MAD_MODE_BIT));
#endif

    // Read logical SPMD block identity from runtime dispatch payload
    int32_t __pypto_spmd_block_idx = get_block_idx(args);
    int32_t __pypto_spmd_block_num = get_block_num(args);

    // Unpack tensor: s_control_bank__ssa_v0
    __gm__ Tensor* s_control_bank__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[0]);
    __gm__ int64_t* s_control_bank__ssa_v0 = reinterpret_cast<__gm__ int64_t*>(s_control_bank__ssa_v0_tensor->buffer.addr) + s_control_bank__ssa_v0_tensor->start_offset;

    // Unpack tensor: s_dspark_target_hidden_out_bank__ssa_v7
    __gm__ Tensor* s_dspark_target_hidden_out_bank__ssa_v7_tensor = reinterpret_cast<__gm__ Tensor*>(args[1]);
    __gm__ bfloat16_t* s_dspark_target_hidden_out_bank__ssa_v7 = reinterpret_cast<__gm__ bfloat16_t*>(s_dspark_target_hidden_out_bank__ssa_v7_tensor->buffer.addr) + s_dspark_target_hidden_out_bank__ssa_v7_tensor->start_offset;

    // Unpack tensor: s_history_ring__ssa_v0
    __gm__ Tensor* s_history_ring__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[2]);
    __gm__ bfloat16_t* s_history_ring__ssa_v0 = reinterpret_cast<__gm__ bfloat16_t*>(s_history_ring__ssa_v0_tensor->buffer.addr) + s_history_ring__ssa_v0_tensor->start_offset;

    // Forward to ptoas-generated function
    commit_target_features_to_history(s_control_bank__ssa_v0, s_dspark_target_hidden_out_bank__ssa_v7, s_history_ring__ssa_v0, __pypto_spmd_block_idx, __pypto_spmd_block_num);
}

#endif // LOWLAT_UNIT_commit_history

#if defined(LOWLAT_UNIT_commit_peer_history)

//
#include <cstdint>

#ifndef __gm__
#define __gm__
#endif

#ifndef __aicore__
#if defined(__CPU_SIM)
#define __aicore__
#else
#define __aicore__ [aicore]
#endif
#endif

#include <pto/pto-inst.hpp>
#include "tensor.h"

#include "intrinsic.h"


using namespace pto;


// --- ptoas-generated code ---

template <typename Tensor>
static __aicore__ inline auto PTOAS__GLOBAL_TENSOR_DATA(Tensor &tensor)
    -> decltype(tensor.data()) {
  return tensor.data();
}


enum class PTOAutoSyncTailMode : int {
  kBarrierAll = 0,
  kSetWaitMte3ToSEvent0 = 1,
};

static __aicore__ inline void ptoas_auto_sync_tail(
    PTOAutoSyncTailMode mode = PTOAutoSyncTailMode::kBarrierAll) {
  switch (mode) {
  case PTOAutoSyncTailMode::kSetWaitMte3ToSEvent0:
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    break;
  case PTOAutoSyncTailMode::kBarrierAll:
  default:
    pipe_barrier(PIPE_ALL);
    break;
  }
}

template <typename Ptr>
static __aicore__ inline void PTOAS__DCCI_SINGLE_CACHE_LINE(Ptr ptr) {
  dcci((__gm__ void*)ptr, cache_line_t::SINGLE_CACHE_LINE);
}

static __aicore__ void draft_tp8_commit_peer_history(__gm__ int64_t* v1, __gm__ int64_t* v2, __gm__ bfloat16_t* v3, __gm__ bfloat16_t* v4, int32_t v5, int32_t v6, int32_t v7) {
  using T = float;

  #if defined(__DAV_VEC__)
  set_mask_norm();
  set_vector_mask(-1, -1);
  // pto: %c0_i64
  const int64_t v8 = 0;
  // pto: %c1_index
  const int64_t v9 = 1;
  // pto: %c6_index
  const int64_t v10 = 6;
  // pto: %c12288_index
  const int64_t v11 = 12288;
  // pto: %c136_index
  const int64_t v12 = 136;
  // pto: %c0_index
  const int64_t v13 = 0;
  // pto: %c24_index
  const int64_t v14 = 8;
  // pto: %c512_index
  const int64_t v15 = 1536;
  // pto: %c1_i64
  const int64_t v16 = 1;
  // pto: %c128_i64
  const int64_t v17 = 128;
  // pto: %s_dspark_target_hidden_out_bank__ssa_v7_view
  const int64_t v18 = 1;
  // pto: %s_dspark_target_hidden_out_bank__ssa_v7_view
  const int64_t v19 = 1;
  // pto: %s_dspark_target_hidden_out_bank__ssa_v7_view
  const int64_t v20 = 1;
  // pto: %s_dspark_target_hidden_out_bank__ssa_v7_view
  int64_t v21 = v10 * v11;
  // pto: %s_dspark_target_hidden_out_bank__ssa_v7_view
  int64_t v22 = v20 * v21;
  // pto: %s_dspark_target_hidden_out_bank__ssa_v7_view
  pto::Shape<1, 1, 1, -1, -1> v23 = pto::Shape<1, 1, 1, -1, -1>(v18, v19, v20, v10, v11);
  // pto: %s_dspark_target_hidden_out_bank__ssa_v7_view
  pto::Stride<-1, -1, -1, -1, -1> v24 = pto::Stride<-1, -1, -1, -1, -1>(v19 * v22, v22, v21, v11, v9);
  // pto: %s_dspark_target_hidden_out_bank__ssa_v7_view
  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v25 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v3, v23, v24);
  // pto: %s_history_ring__ssa_v0_view
  const int64_t v26 = 1;
  // pto: %s_history_ring__ssa_v0_view
  const int64_t v27 = 1;
  // pto: %s_history_ring__ssa_v0_view
  const int64_t v28 = 1;
  // pto: %s_history_ring__ssa_v0_view
  int64_t v29 = v12 * v11;
  // pto: %s_history_ring__ssa_v0_view
  int64_t v30 = v28 * v29;
  // pto: %s_history_ring__ssa_v0_view
  pto::Shape<1, 1, 1, -1, -1> v31 = pto::Shape<1, 1, 1, -1, -1>(v26, v27, v28, v12, v11);
  // pto: %s_history_ring__ssa_v0_view
  pto::Stride<-1, -1, -1, -1, -1> v32 = pto::Stride<-1, -1, -1, -1, -1>(v27 * v30, v30, v29, v11, v9);
  // pto: %s_history_ring__ssa_v0_view
  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v33 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v4, v31, v32);
  // pto: %0, %1
  if ((int64_t) v5 != v13) {
    dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
    // pto: %item_inline46152__ssa_v0
    ;
    int64_t v34 = (int64_t) v6;
    // pto: %2
    ;
    const int64_t v35 = 1;
    // pto: %2
    ;
    const int64_t v36 = 0;
    // pto: %2
    ;
    int64_t v37 = v34 / v14;
    // pto: %2
    ;
    bool v38 = v34 < v36;
    // pto: %2
    ;
    bool v39 = v14 < v36;
    // pto: %2
    ;
    bool v40 = v38 == v39;
    // pto: %2
    ;
    int64_t v41 = v34 % v14 != v36 && v38 != v39 ? v37 - v35 : v37;
    // pto: %3
    ;
    int64_t v42 = v34 % v14;
    // pto: %4, %5, %6
    ;
    int64_t v43 = v42 < v13 ? (int64_t) ((uint64_t) v42 + (uint64_t) v14) : v42;
    // pto: %7
    ;
    int64_t v44 = (int64_t) ((uint64_t) v43 * (uint64_t) v15);
    // pto: %previous_inline46155__tile
    ;
    int64_t v45 = (v1)[v9];
    // pto: %t__tile
    ;
    int64_t v46 = (v2)[v9];
    // pto: %8, %9
    ;
    if (v41 < (int64_t) ((uint64_t) v46 - (uint64_t) v45)) {
      // pto: %11
      ;
      int64_t v47 = (int64_t) ((uint64_t) v45 + (uint64_t) v41);
      // pto: %12, %13
      ;
      int64_t v48 = (int64_t) ((uint64_t) v47 + (uint64_t) v16) % v17;
      // pto: %14, %15, %16
      ;
      int64_t v49 = v48 < v8 ? (int64_t) ((uint64_t) v48 + (uint64_t) v17) : v48;
      // pto: %feat_inline46158__ssa_v0
      ;
      Tile<TileType::Vec, bfloat16_t, 1, 1536, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v50 = Tile<TileType::Vec, bfloat16_t, 1, 1536, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v9, v15);
      // pto: %feat_inline46158__ssa_v0
      ;
      uint64_t v51 = (uint64_t) v8;
      TASSIGN(v50, v51);
      // pto: %17
      ;
      int64_t v52 = v41 < v13 ? v13 : v41;
      // pto: %18
      ;
      int64_t v53 = v44 < v13 ? v13 : v44;
      // pto: %s_dspark_target_hidden_out_bank__ssa_v7_pview
      ;
      __gm__ bfloat16_t* v54 = PTOAS__GLOBAL_TENSOR_DATA(v25);
      // pto: %s_dspark_target_hidden_out_bank__ssa_v7_pview
      ;
      const int64_t v55 = 0;
      // pto: %s_dspark_target_hidden_out_bank__ssa_v7_pview
      ;
      const int64_t v56 = 12288;
      // pto: %s_dspark_target_hidden_out_bank__ssa_v7_pview
      ;
      pto::Shape<1, 1, 1, 1, 1536> v57 = pto::Shape<1, 1, 1, 1, 1536>();
      // pto: %s_dspark_target_hidden_out_bank__ssa_v7_pview
      ;
      pto::Stride<12288, 12288, 12288, 12288, 1> v58 = pto::Stride<12288, 12288, 12288, 12288, 1>();
      // pto: %s_dspark_target_hidden_out_bank__ssa_v7_pview
      ;
      GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 1536>, pto::Stride<12288, 12288, 12288, 12288, 1>, pto::Layout::ND> v59 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 1536>, pto::Stride<12288, 12288, 12288, 12288, 1>, pto::Layout::ND>(v54 + (v55 + v52 * v56 + v53), v57, v58);
      TLOAD(v50, v59);
      set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
      // pto: %19
      ;
      int64_t v60 = v49 < v13 ? v13 : v49;
      // pto: %s_history_ring__ssa_v0_pview
      ;
      __gm__ bfloat16_t* v61 = PTOAS__GLOBAL_TENSOR_DATA(v33);
      // pto: %s_history_ring__ssa_v0_pview
      ;
      const int64_t v62 = 0;
      // pto: %s_history_ring__ssa_v0_pview
      ;
      const int64_t v63 = 12288;
      // pto: %s_history_ring__ssa_v0_pview
      ;
      pto::Shape<1, 1, 1, 1, 1536> v64 = pto::Shape<1, 1, 1, 1, 1536>();
      // pto: %s_history_ring__ssa_v0_pview
      ;
      pto::Stride<12288, 12288, 12288, 12288, 1> v65 = pto::Stride<12288, 12288, 12288, 12288, 1>();
      // pto: %s_history_ring__ssa_v0_pview
      ;
      GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 1536>, pto::Stride<12288, 12288, 12288, 12288, 1>, pto::Layout::ND> v66 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 1536>, pto::Stride<12288, 12288, 12288, 12288, 1>, pto::Layout::ND>(v61 + (v62 + v60 * v63 + v53), v64, v65);
      wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
      TSTORE(v66, v50);
    };
  }
  #endif // __DAV_VEC__

  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}
// --- Kernel entry point ---
extern "C" __aicore__ __attribute__((always_inline)) void kernel_entry(__gm__ int64_t* args)
{
#if !defined(__CPU_SIM) && !defined(__COSTMODEL)
    // Reset AI Core atomic mode inherited from a prior kernel.
    set_atomic_none();
#endif

#if defined(__DAV_CUBE__) && !defined(__CPU_SIM) && !defined(__COSTMODEL)
    // Start cube tasks in FP32 mode, independent of a prior task's HF32 setting.
    set_ctrl(sbitset0(get_ctrl(), pto::MAD_MODE_BIT));
#endif

    // Read logical SPMD block identity from runtime dispatch payload
    int32_t __pypto_spmd_block_idx = get_block_idx(args);
    int32_t __pypto_spmd_block_num = get_block_num(args);

    // Unpack tensor: request_snapshot__ssa_v0
    __gm__ Tensor* request_snapshot__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[0]);
    __gm__ int64_t* request_snapshot__ssa_v0 = reinterpret_cast<__gm__ int64_t*>(request_snapshot__ssa_v0_tensor->buffer.addr) + request_snapshot__ssa_v0_tensor->start_offset;

    // Unpack tensor: s_request_state__ssa_v0
    __gm__ Tensor* s_request_state__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[1]);
    __gm__ int64_t* s_request_state__ssa_v0 = reinterpret_cast<__gm__ int64_t*>(s_request_state__ssa_v0_tensor->buffer.addr) + s_request_state__ssa_v0_tensor->start_offset;

    // Unpack tensor: s_dspark_target_hidden_out_bank__ssa_v7
    __gm__ Tensor* s_dspark_target_hidden_out_bank__ssa_v7_tensor = reinterpret_cast<__gm__ Tensor*>(args[2]);
    __gm__ bfloat16_t* s_dspark_target_hidden_out_bank__ssa_v7 = reinterpret_cast<__gm__ bfloat16_t*>(s_dspark_target_hidden_out_bank__ssa_v7_tensor->buffer.addr) + s_dspark_target_hidden_out_bank__ssa_v7_tensor->start_offset;

    // Unpack tensor: s_history_ring__ssa_v0
    __gm__ Tensor* s_history_ring__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[3]);
    __gm__ bfloat16_t* s_history_ring__ssa_v0 = reinterpret_cast<__gm__ bfloat16_t*>(s_history_ring__ssa_v0_tensor->buffer.addr) + s_history_ring__ssa_v0_tensor->start_offset;

    // Unpack scalar: s_my_rank__ssa_v0
    union { uint64_t u64; int32_t val; } s_my_rank__ssa_v0_conv;
    s_my_rank__ssa_v0_conv.u64 = args[4];
    int32_t s_my_rank__ssa_v0 = s_my_rank__ssa_v0_conv.val;

    // Forward to ptoas-generated function
    draft_tp8_commit_peer_history(request_snapshot__ssa_v0, s_request_state__ssa_v0, s_dspark_target_hidden_out_bank__ssa_v7, s_history_ring__ssa_v0, s_my_rank__ssa_v0, __pypto_spmd_block_idx, __pypto_spmd_block_num);
}

#endif // LOWLAT_UNIT_commit_peer_history

#if defined(LOWLAT_UNIT_finalize_eos_state)

//
#include <cstdint>

#ifndef __gm__
#define __gm__
#endif

#ifndef __aicore__
#if defined(__CPU_SIM)
#define __aicore__
#else
#define __aicore__ [aicore]
#endif
#endif

#include <pto/pto-inst.hpp>
#include "tensor.h"



using namespace pto;


// --- ptoas-generated code ---

enum class PTOAutoSyncTailMode : int {
  kBarrierAll = 0,
  kSetWaitMte3ToSEvent0 = 1,
};

static __aicore__ inline void ptoas_auto_sync_tail(
    PTOAutoSyncTailMode mode = PTOAutoSyncTailMode::kBarrierAll) {
  switch (mode) {
  case PTOAutoSyncTailMode::kSetWaitMte3ToSEvent0:
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    break;
  case PTOAutoSyncTailMode::kBarrierAll:
  default:
    pipe_barrier(PIPE_ALL);
    break;
  }
}

template <typename Ptr>
static __aicore__ inline void PTOAS__DCCI_SINGLE_CACHE_LINE(Ptr ptr) {
  dcci((__gm__ void*)ptr, cache_line_t::SINGLE_CACHE_LINE);
}

static __aicore__ void s6_finalize_next_state(__gm__ int64_t* v1, __gm__ int64_t* v2, __gm__ int64_t* v3, __gm__ int64_t* packed) {
  using T = float;

  #if defined(__DAV_VEC__)
  set_mask_norm();
  set_vector_mask(-1, -1);
  // pto: %c4_index
  const int64_t v4 = 4;
  // pto: %c1_index
  const int64_t v5 = 1;
  // pto: %c0_index
  const int64_t v6 = 0;
  dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
  for (int64_t v7 = v6; v7 < v4; v7 += v5) {
    // pto: %t__tile
    ;
    int64_t v8 = (v1)[v7];
    if (v7 == 3) packed[3] = v8;
    (v2)[v7] = (v7 == 3 && v8 < 0) ? -1 - v8 : v8;
  }
  dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
  pipe_barrier(PIPE_ALL);
  dsb(DSB_DDR);
  pipe_barrier(PIPE_ALL);
  dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
  dsb((mem_dsb_t)0);
  #endif // __DAV_VEC__

  pipe_barrier(PIPE_ALL);
  dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
  dsb((mem_dsb_t)0);
  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}
// --- Kernel entry point ---
extern "C" __aicore__ __attribute__((always_inline)) void kernel_entry(__gm__ int64_t* args)
{
#if !defined(__CPU_SIM) && !defined(__COSTMODEL)
    // Reset AI Core atomic mode inherited from a prior kernel.
    set_atomic_none();
#endif

#if defined(__DAV_CUBE__) && !defined(__CPU_SIM) && !defined(__COSTMODEL)
    // Start cube tasks in FP32 mode, independent of a prior task's HF32 setting.
    set_ctrl(sbitset0(get_ctrl(), pto::MAD_MODE_BIT));
#endif

    // Unpack tensor: s_state_window__ssa_v0
    __gm__ Tensor* s_state_window__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[0]);
    __gm__ int64_t* s_state_window__ssa_v0 = reinterpret_cast<__gm__ int64_t*>(s_state_window__ssa_v0_tensor->buffer.addr) + s_state_window__ssa_v0_tensor->start_offset;

    // Unpack tensor: s_request_state__ssa_v0
    __gm__ Tensor* s_request_state__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[1]);
    __gm__ int64_t* s_request_state__ssa_v0 = reinterpret_cast<__gm__ int64_t*>(s_request_state__ssa_v0_tensor->buffer.addr) + s_request_state__ssa_v0_tensor->start_offset;

    // Unpack CommContext: s_state_window_ctx
    __gm__ int64_t* s_state_window_ctx = reinterpret_cast<__gm__ int64_t*>(args[3]);

    auto* packed_tensor = reinterpret_cast<__gm__ Tensor*>(args[2]);
    auto* packed = reinterpret_cast<__gm__ int64_t*>(packed_tensor->buffer.addr) + packed_tensor->start_offset;
    // Forward to ptoas-generated function
    s6_finalize_next_state(s_state_window__ssa_v0, s_request_state__ssa_v0, s_state_window_ctx, packed);
}

#endif // LOWLAT_UNIT_finalize_eos_state

#if defined(LOWLAT_UNIT_gate_aic)

//
#include "gate_up.inc"

extern "C" __aicore__ __attribute__((always_inline)) void kernel_entry(__gm__ int64_t* args)
{
#if !defined(__CPU_SIM) && !defined(__COSTMODEL)
    // Reset AI Core atomic mode inherited from a prior kernel.
    set_atomic_none();
#endif

#if defined(__DAV_CUBE__) && !defined(__CPU_SIM) && !defined(__COSTMODEL)
    // Start cube tasks in FP32 mode, independent of a prior task's HF32 setting.
    set_ctrl(sbitset0(get_ctrl(), pto::MAD_MODE_BIT));
#endif

    // Read logical SPMD block identity from runtime dispatch payload
    int32_t __pypto_spmd_block_idx = get_block_idx(args);
    int32_t __pypto_spmd_block_num = get_block_num(args);

    // Unpack tensor: dots_gate_inline35766__ssa_v0
    __gm__ Tensor* dots_gate_inline35766__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[0]);
    __gm__ int32_t* dots_gate_inline35766__ssa_v0 = reinterpret_cast<__gm__ int32_t*>(dots_gate_inline35766__ssa_v0_tensor->buffer.addr) + dots_gate_inline35766__ssa_v0_tensor->start_offset;

    // Unpack tensor: dots_up_inline35767__ssa_v0
    __gm__ Tensor* dots_up_inline35767__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[1]);
    __gm__ int32_t* dots_up_inline35767__ssa_v0 = reinterpret_cast<__gm__ int32_t*>(dots_up_inline35767__ssa_v0_tensor->buffer.addr) + dots_up_inline35767__ssa_v0_tensor->start_offset;

    // Unpack tensor: slots_inline35763__ssa_v0
    __gm__ Tensor* slots_inline35763__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[2]);
    __gm__ int32_t* slots_inline35763__ssa_v0 = reinterpret_cast<__gm__ int32_t*>(slots_inline35763__ssa_v0_tensor->buffer.addr) + slots_inline35763__ssa_v0_tensor->start_offset;

    // Unpack tensor: packed_inline35760__ssa_v0
    __gm__ Tensor* packed_inline35760__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[3]);
    __gm__ int8_t* packed_inline35760__ssa_v0 = reinterpret_cast<__gm__ int8_t*>(packed_inline35760__ssa_v0_tensor->buffer.addr) + packed_inline35760__ssa_v0_tensor->start_offset;

    // Unpack tensor: w1_inline34802__ssa_v0
    __gm__ Tensor* w1_inline34802__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[4]);
    __gm__ int8_t* w1_inline34802__ssa_v0 = reinterpret_cast<__gm__ int8_t*>(w1_inline34802__ssa_v0_tensor->buffer.addr) + w1_inline34802__ssa_v0_tensor->start_offset;

    // Unpack tensor: w3_inline34804__ssa_v0
    __gm__ Tensor* w3_inline34804__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[5]);
    __gm__ int8_t* w3_inline34804__ssa_v0 = reinterpret_cast<__gm__ int8_t*>(w3_inline34804__ssa_v0_tensor->buffer.addr) + w3_inline34804__ssa_v0_tensor->start_offset;

    // Read the device L2 no-cache alias offset from runtime dispatch payload
    uint64_t __pypto_l2_cache_offset = get_l2_cache_offset(args);

    // Forward to ptoas-generated function
    draft_tp8_gate_up_channel_shards_aic(dots_gate_inline35766__ssa_v0, dots_up_inline35767__ssa_v0, slots_inline35763__ssa_v0, packed_inline35760__ssa_v0, w1_inline34802__ssa_v0, w3_inline34804__ssa_v0, __pypto_l2_cache_offset, __pypto_spmd_block_idx, __pypto_spmd_block_num);
}

#endif // LOWLAT_UNIT_gate_aic

#if defined(LOWLAT_UNIT_gate_aiv)

//
#include "gate_up.inc"

extern "C" __aicore__ __attribute__((always_inline)) void kernel_entry(__gm__ int64_t* args)
{
#if !defined(__CPU_SIM) && !defined(__COSTMODEL)
    // Reset AI Core atomic mode inherited from a prior kernel.
    set_atomic_none();
#endif

#if defined(__DAV_CUBE__) && !defined(__CPU_SIM) && !defined(__COSTMODEL)
    // Start cube tasks in FP32 mode, independent of a prior task's HF32 setting.
    set_ctrl(sbitset0(get_ctrl(), pto::MAD_MODE_BIT));
#endif

    // Read logical SPMD block identity from runtime dispatch payload
    int32_t __pypto_spmd_block_idx = get_block_idx(args);
    int32_t __pypto_spmd_block_num = get_block_num(args);

    // Read SPMD subblock (AIV lane) id from runtime dispatch payload
    int32_t __pypto_spmd_subblock_idx = get_sub_block_id(args);

    // Unpack tensor: dots_gate_inline35766__ssa_v0
    __gm__ Tensor* dots_gate_inline35766__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[0]);
    __gm__ int32_t* dots_gate_inline35766__ssa_v0 = reinterpret_cast<__gm__ int32_t*>(dots_gate_inline35766__ssa_v0_tensor->buffer.addr) + dots_gate_inline35766__ssa_v0_tensor->start_offset;

    // Unpack tensor: dots_up_inline35767__ssa_v0
    __gm__ Tensor* dots_up_inline35767__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[1]);
    __gm__ int32_t* dots_up_inline35767__ssa_v0 = reinterpret_cast<__gm__ int32_t*>(dots_up_inline35767__ssa_v0_tensor->buffer.addr) + dots_up_inline35767__ssa_v0_tensor->start_offset;

    // Unpack tensor: slots_inline35763__ssa_v0
    __gm__ Tensor* slots_inline35763__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[2]);
    __gm__ int32_t* slots_inline35763__ssa_v0 = reinterpret_cast<__gm__ int32_t*>(slots_inline35763__ssa_v0_tensor->buffer.addr) + slots_inline35763__ssa_v0_tensor->start_offset;

    // Unpack tensor: packed_inline35760__ssa_v0
    __gm__ Tensor* packed_inline35760__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[3]);
    __gm__ int8_t* packed_inline35760__ssa_v0 = reinterpret_cast<__gm__ int8_t*>(packed_inline35760__ssa_v0_tensor->buffer.addr) + packed_inline35760__ssa_v0_tensor->start_offset;

    // Unpack tensor: w1_inline34802__ssa_v0
    __gm__ Tensor* w1_inline34802__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[4]);
    __gm__ int8_t* w1_inline34802__ssa_v0 = reinterpret_cast<__gm__ int8_t*>(w1_inline34802__ssa_v0_tensor->buffer.addr) + w1_inline34802__ssa_v0_tensor->start_offset;

    // Unpack tensor: w3_inline34804__ssa_v0
    __gm__ Tensor* w3_inline34804__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[5]);
    __gm__ int8_t* w3_inline34804__ssa_v0 = reinterpret_cast<__gm__ int8_t*>(w3_inline34804__ssa_v0_tensor->buffer.addr) + w3_inline34804__ssa_v0_tensor->start_offset;

    // Forward to ptoas-generated function
    draft_tp8_gate_up_channel_shards_aiv(dots_gate_inline35766__ssa_v0, dots_up_inline35767__ssa_v0, slots_inline35763__ssa_v0, packed_inline35760__ssa_v0, w1_inline34802__ssa_v0, w3_inline34804__ssa_v0, __pypto_spmd_block_idx, __pypto_spmd_block_num, __pypto_spmd_subblock_idx);
}

#endif // LOWLAT_UNIT_gate_aiv

#if defined(LOWLAT_UNIT_gather_kv)

//
#include <cstdint>

#ifndef __gm__
#define __gm__
#endif

#ifndef __aicore__
#if defined(__CPU_SIM)
#define __aicore__
#else
#define __aicore__ [aicore]
#endif
#endif

#include <pto/pto-inst.hpp>
#include "tensor.h"

#include "intrinsic.h"


using namespace pto;


// --- ptoas-generated code ---

template <typename Tensor>
static __aicore__ inline auto PTOAS__GLOBAL_TENSOR_DATA(Tensor &tensor)
    -> decltype(tensor.data()) {
  return tensor.data();
}


enum class PTOAutoSyncTailMode : int {
  kBarrierAll = 0,
  kSetWaitMte3ToSEvent0 = 1,
};

static __aicore__ inline void ptoas_auto_sync_tail(
    PTOAutoSyncTailMode mode = PTOAutoSyncTailMode::kBarrierAll) {
  switch (mode) {
  case PTOAutoSyncTailMode::kSetWaitMte3ToSEvent0:
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    break;
  case PTOAutoSyncTailMode::kBarrierAll:
  default:
    pipe_barrier(PIPE_ALL);
    break;
  }
}

template <typename Ptr>
static __aicore__ inline void PTOAS__DCCI_SINGLE_CACHE_LINE(Ptr ptr) {
  dcci((__gm__ void*)ptr, cache_line_t::SINGLE_CACHE_LINE);
}

static __aicore__ void dspark_gather_kv(__gm__ int32_t* v1, __gm__ bfloat16_t* v2, __gm__ int32_t* v3, __gm__ bfloat16_t* v4, int64_t v5, int32_t v6, int32_t v7) {
  using T = float;

  #if defined(__DAV_VEC__)
  set_mask_norm();
  set_vector_mask(-1, -1);
  // pto: %c0_i64
  const int64_t v8 = 0;
  // pto: %c1_index
  const int64_t v9 = 1;
  // pto: %c192_index
  const int64_t v10 = 192;
  // pto: %c512_index
  const int64_t v11 = 512;
  // pto: %c3_index
  const int64_t v12 = 3;
  // pto: %c0_index
  const int64_t v13 = 0;
  // pto: %c64_index
  const int64_t v14 = 64;
  // pto: %cst_7
  const bfloat16_t v15 = 0.0f;
  // pto: %c32_index
  const int64_t v16 = 32;
  // pto: %visible_kv_inline35037__ssa_v0_view
  const int64_t v17 = 1;
  // pto: %visible_kv_inline35037__ssa_v0_view
  const int64_t v18 = 1;
  // pto: %visible_kv_inline35037__ssa_v0_view
  const int64_t v19 = 1;
  // pto: %visible_kv_inline35037__ssa_v0_view
  int64_t v20 = v10 * v11;
  // pto: %visible_kv_inline35037__ssa_v0_view
  int64_t v21 = v19 * v20;
  // pto: %visible_kv_inline35037__ssa_v0_view
  pto::Shape<1, 1, 1, -1, -1> v22 = pto::Shape<1, 1, 1, -1, -1>(v17, v18, v19, v10, v11);
  // pto: %visible_kv_inline35037__ssa_v0_view
  pto::Stride<-1, -1, -1, -1, -1> v23 = pto::Stride<-1, -1, -1, -1, -1>(v18 * v21, v21, v20, v11, v9);
  // pto: %visible_kv_inline35037__ssa_v0_view
  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v24 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v22, v23);
  // pto: %21
  int64_t v25 = (int64_t) ((uint64_t) v5 * (uint64_t) v16);
  // pto: %kv_cache_flat_inline35016__rv_v2_view
  const int64_t v26 = 1;
  // pto: %kv_cache_flat_inline35016__rv_v2_view
  const int64_t v27 = 1;
  // pto: %kv_cache_flat_inline35016__rv_v2_view
  const int64_t v28 = 1;
  // pto: %kv_cache_flat_inline35016__rv_v2_view
  int64_t v29 = v25 * v11;
  // pto: %kv_cache_flat_inline35016__rv_v2_view
  int64_t v30 = v28 * v29;
  // pto: %kv_cache_flat_inline35016__rv_v2_view
  pto::Shape<1, 1, 1, -1, -1> v31 = pto::Shape<1, 1, 1, -1, -1>(v26, v27, v28, v25, v11);
  // pto: %kv_cache_flat_inline35016__rv_v2_view
  pto::Stride<-1, -1, -1, -1, -1> v32 = pto::Stride<-1, -1, -1, -1, -1>(v27 * v30, v30, v29, v11, v9);
  // pto: %kv_cache_flat_inline35016__rv_v2_view
  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v33 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v4, v31, v32);
  // pto: %g_task_inline35038__ssa_v0
  int64_t v34 = static_cast<int64_t>(v6 / 8);
  // pto: %1
  const int64_t v35 = 1;
  // pto: %1
  const int64_t v36 = 0;
  // pto: %1
  int64_t v37 = v34 / v12;
  // pto: %1
  bool v38 = v34 < v36;
  // pto: %1
  bool v39 = v12 < v36;
  // pto: %1
  bool v40 = v38 == v39;
  // pto: %1
  int64_t v41 = v34 % v12 != v36 && v38 != v39 ? v37 - v35 : v37;
  // pto: %2
  int64_t v42 = v34 % v12;
  // pto: %3, %4, %5
  int64_t v43 = v42 < v13 ? (int64_t) ((uint64_t) v42 + (uint64_t) v12) : v42;
  // pto: %6
  int64_t v44 = (int64_t) ((uint64_t) v43 * (uint64_t) v14);
  // pto: %7
  int64_t v45 = (int64_t) ((uint64_t) v41 * (uint64_t) v10);
  set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  // pto: %8
  int32_t v46 = (v1)[v41];
  // pto: %9, %10
  if (v44 < (int64_t) v46) {
    // pto: %11
    ;
    const int64_t start = v44 + (v6 % 8) * 8;
    for (int64_t v47=start; v47<start+8; v47+=v9) {
      // pto: %flat_offset
      ;
      int64_t v48 = (int64_t) ((uint64_t) v45 + (uint64_t) v47);
      // pto: %g_slot_i32_inline35043__tile
      ;
      int32_t v49 = (v3)[v48];
      // pto: %13
      ;
      int64_t v50 = (int64_t) v49;
      // pto: %14
      ;
      wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
      wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
      if (v50 >= v13) {
        // pto: %t__tile
        ;
        Tile<TileType::Vec, bfloat16_t, 1, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v51 = Tile<TileType::Vec, bfloat16_t, 1, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v9, v11);
        // pto: %t__tile
        ;
        uint64_t v52 = (uint64_t) v8;
        TASSIGN(v51, v52);
        // pto: %16
        ;
        int64_t v53 = v50 < v13 ? v13 : v50;
        // pto: %kv_cache_flat_inline35016__rv_v2_pview
        ;
        __gm__ bfloat16_t* v54 = PTOAS__GLOBAL_TENSOR_DATA(v33);
        // pto: %kv_cache_flat_inline35016__rv_v2_pview
        ;
        const int64_t v55 = 0;
        // pto: %kv_cache_flat_inline35016__rv_v2_pview
        ;
        const int64_t v56 = 512;
        // pto: %kv_cache_flat_inline35016__rv_v2_pview
        ;
        pto::Shape<1, 1, 1, 1, 512> v57 = pto::Shape<1, 1, 1, 1, 512>();
        // pto: %kv_cache_flat_inline35016__rv_v2_pview
        ;
        pto::Stride<512, 512, 512, 512, 1> v58 = pto::Stride<512, 512, 512, 512, 1>();
        // pto: %kv_cache_flat_inline35016__rv_v2_pview
        ;
        GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<512, 512, 512, 512, 1>, pto::Layout::ND> v59 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<512, 512, 512, 512, 1>, pto::Layout::ND>(v54 + (v55 + v53 * v56), v57, v58);
        TLOAD(v51, v59);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        // pto: %17
        ;
        int64_t v60 = v48 < v13 ? v13 : v48;
        // pto: %visible_kv_inline35037__iter_v1_pview
        ;
        __gm__ bfloat16_t* v61 = PTOAS__GLOBAL_TENSOR_DATA(v24);
        // pto: %visible_kv_inline35037__iter_v1_pview
        ;
        const int64_t v62 = 0;
        // pto: %visible_kv_inline35037__iter_v1_pview
        ;
        const int64_t v63 = 512;
        // pto: %visible_kv_inline35037__iter_v1_pview
        ;
        pto::Shape<1, 1, 1, 1, 512> v64 = pto::Shape<1, 1, 1, 1, 512>();
        // pto: %visible_kv_inline35037__iter_v1_pview
        ;
        pto::Stride<512, 512, 512, 512, 1> v65 = pto::Stride<512, 512, 512, 512, 1>();
        // pto: %visible_kv_inline35037__iter_v1_pview
        ;
        GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<512, 512, 512, 512, 1>, pto::Layout::ND> v66 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<512, 512, 512, 512, 1>, pto::Layout::ND>(v61 + (v62 + v60 * v63), v64, v65);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        TSTORE(v66, v51);
      } else {
        // pto: %0
        ;
        Tile<TileType::Vec, bfloat16_t, 1, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v67 = Tile<TileType::Vec, bfloat16_t, 1, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v9, v11);
        // pto: %0
        ;
        uint64_t v68 = (uint64_t) v8;
        TASSIGN(v67, v68);
        TEXPANDS(v67, v15);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        // pto: %19
        ;
        int64_t v69 = v48 < v13 ? v13 : v48;
        // pto: %20
        ;
        __gm__ bfloat16_t* v70 = PTOAS__GLOBAL_TENSOR_DATA(v24);
        // pto: %20
        ;
        const int64_t v71 = 0;
        // pto: %20
        ;
        const int64_t v72 = 512;
        // pto: %20
        ;
        pto::Shape<1, 1, 1, 1, 512> v73 = pto::Shape<1, 1, 1, 1, 512>();
        // pto: %20
        ;
        pto::Stride<512, 512, 512, 512, 1> v74 = pto::Stride<512, 512, 512, 512, 1>();
        // pto: %20
        ;
        GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<512, 512, 512, 512, 1>, pto::Layout::ND> v75 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<512, 512, 512, 512, 1>, pto::Layout::ND>(v70 + (v71 + v69 * v72), v73, v74);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        TSTORE(v75, v67);
      };
      set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
      set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    };
  }
  wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  #endif // __DAV_VEC__

  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}
// --- Kernel entry point ---
extern "C" __aicore__ __attribute__((always_inline)) void kernel_entry(__gm__ int64_t* args)
{
#if !defined(__CPU_SIM) && !defined(__COSTMODEL)
    // Reset AI Core atomic mode inherited from a prior kernel.
    set_atomic_none();
#endif

#if defined(__DAV_CUBE__) && !defined(__CPU_SIM) && !defined(__COSTMODEL)
    // Start cube tasks in FP32 mode, independent of a prior task's HF32 setting.
    set_ctrl(sbitset0(get_ctrl(), pto::MAD_MODE_BIT));
#endif

    // Read logical SPMD block identity from runtime dispatch payload
    int32_t __pypto_spmd_block_idx = get_block_idx(args);
    int32_t __pypto_spmd_block_num = get_block_num(args);

    // Unpack tensor: swa_lens_inline34790__ssa_v0
    __gm__ Tensor* swa_lens_inline34790__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[0]);
    __gm__ int32_t* swa_lens_inline34790__ssa_v0 = reinterpret_cast<__gm__ int32_t*>(swa_lens_inline34790__ssa_v0_tensor->buffer.addr) + swa_lens_inline34790__ssa_v0_tensor->start_offset;

    // Unpack tensor: visible_kv_inline35037__ssa_v0
    __gm__ Tensor* visible_kv_inline35037__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[1]);
    __gm__ bfloat16_t* visible_kv_inline35037__ssa_v0 = reinterpret_cast<__gm__ bfloat16_t*>(visible_kv_inline35037__ssa_v0_tensor->buffer.addr) + visible_kv_inline35037__ssa_v0_tensor->start_offset;

    // Unpack tensor: swa_indices_inline34789__ssa_v0
    __gm__ Tensor* swa_indices_inline34789__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[2]);
    __gm__ int32_t* swa_indices_inline34789__ssa_v0 = reinterpret_cast<__gm__ int32_t*>(swa_indices_inline34789__ssa_v0_tensor->buffer.addr) + swa_indices_inline34789__ssa_v0_tensor->start_offset;

    // Unpack tensor: kv_cache_flat_inline35016__rv_v2
    __gm__ Tensor* kv_cache_flat_inline35016__rv_v2_tensor = reinterpret_cast<__gm__ Tensor*>(args[3]);
    __gm__ bfloat16_t* kv_cache_flat_inline35016__rv_v2 = reinterpret_cast<__gm__ bfloat16_t*>(kv_cache_flat_inline35016__rv_v2_tensor->buffer.addr) + kv_cache_flat_inline35016__rv_v2_tensor->start_offset;

    // Extract dynamic dim: ori_block_num_inline35015__ssa_v0
    int64_t ori_block_num_inline35015__ssa_v0 = (static_cast<int64_t>(kv_cache_flat_inline35016__rv_v2_tensor->shapes[0]) / 32);

    // Forward to ptoas-generated function
    dspark_gather_kv(swa_lens_inline34790__ssa_v0, visible_kv_inline35037__ssa_v0, swa_indices_inline34789__ssa_v0, kv_cache_flat_inline35016__rv_v2, ori_block_num_inline35015__ssa_v0, __pypto_spmd_block_idx, __pypto_spmd_block_num);
}

#endif // LOWLAT_UNIT_gather_kv

#if defined(LOWLAT_UNIT_history_unpack)

//
#include <cstdint>

#ifndef __gm__
#define __gm__
#endif

#ifndef __aicore__
#if defined(__CPU_SIM)
#define __aicore__
#else
#define __aicore__ [aicore]
#endif
#endif

#include <pto/pto-inst.hpp>
#include "tensor.h"

#include "intrinsic.h"


using namespace pto;


// --- ptoas-generated code ---

template <typename Tensor>
static __aicore__ inline auto PTOAS__GLOBAL_TENSOR_DATA(Tensor &tensor)
    -> decltype(tensor.data()) {
  return tensor.data();
}


enum class PTOAutoSyncTailMode : int {
  kBarrierAll = 0,
  kSetWaitMte3ToSEvent0 = 1,
};

static __aicore__ inline void ptoas_auto_sync_tail(
    PTOAutoSyncTailMode mode = PTOAutoSyncTailMode::kBarrierAll) {
  switch (mode) {
  case PTOAutoSyncTailMode::kSetWaitMte3ToSEvent0:
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    break;
  case PTOAutoSyncTailMode::kBarrierAll:
  default:
    pipe_barrier(PIPE_ALL);
    break;
  }
}

template <typename Ptr>
static __aicore__ inline void PTOAS__DCCI_SINGLE_CACHE_LINE(Ptr ptr) {
  dcci((__gm__ void*)ptr, cache_line_t::SINGLE_CACHE_LINE);
}

static __aicore__ void history_ring_unpack(__gm__ int32_t* v1, __gm__ bfloat16_t* v2, __gm__ bfloat16_t* v3, int32_t v4, int32_t v5) {
  using T = float;

  #if defined(__DAV_VEC__)
  set_mask_norm();
  set_vector_mask(-1, -1);
  // pto: %c0_i64
  const int64_t v6 = 0;
  // pto: %c1_index
  const int64_t v7 = 1;
  // pto: %c128_index
  const int64_t v8 = 128;
  // pto: %c12288_index
  const int64_t v9 = 12288;
  // pto: %c0_index
  const int64_t v10 = 0;
  // pto: %cst_5
  const bfloat16_t v11 = 0.0f;
  // pto: %d_ring_view_inline34461__ssa_v0_view
  const int64_t v12 = 1;
  // pto: %d_ring_view_inline34461__ssa_v0_view
  const int64_t v13 = 1;
  // pto: %d_ring_view_inline34461__ssa_v0_view
  const int64_t v14 = 1;
  // pto: %d_ring_view_inline34461__ssa_v0_view
  int64_t v15 = v8 * v9;
  // pto: %d_ring_view_inline34461__ssa_v0_view
  int64_t v16 = v14 * v15;
  // pto: %d_ring_view_inline34461__ssa_v0_view
  pto::Shape<1, 1, 1, -1, -1> v17 = pto::Shape<1, 1, 1, -1, -1>(v12, v13, v14, v8, v9);
  // pto: %d_ring_view_inline34461__ssa_v0_view
  pto::Stride<-1, -1, -1, -1, -1> v18 = pto::Stride<-1, -1, -1, -1, -1>(v13 * v16, v16, v15, v9, v7);
  // pto: %d_ring_view_inline34461__ssa_v0_view
  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v19 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v17, v18);
  // pto: %ordered_target_hidden_inline34568__ssa_v0_view
  const int64_t v20 = 1;
  // pto: %ordered_target_hidden_inline34568__ssa_v0_view
  const int64_t v21 = 1;
  // pto: %ordered_target_hidden_inline34568__ssa_v0_view
  const int64_t v22 = 1;
  // pto: %ordered_target_hidden_inline34568__ssa_v0_view
  int64_t v23 = v8 * v9;
  // pto: %ordered_target_hidden_inline34568__ssa_v0_view
  int64_t v24 = v22 * v23;
  // pto: %ordered_target_hidden_inline34568__ssa_v0_view
  pto::Shape<1, 1, 1, -1, -1> v25 = pto::Shape<1, 1, 1, -1, -1>(v20, v21, v22, v8, v9);
  // pto: %ordered_target_hidden_inline34568__ssa_v0_view
  pto::Stride<-1, -1, -1, -1, -1> v26 = pto::Stride<-1, -1, -1, -1, -1>(v21 * v24, v24, v23, v9, v7);
  // pto: %ordered_target_hidden_inline34568__ssa_v0_view
  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v27 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v3, v25, v26);
  // pto: %row_inline34608__ssa_v0
  int64_t v28 = (int64_t) v4;
  // pto: %1
  int32_t v29 = (v1)[v10];
  // pto: %2
  int64_t v30 = (int64_t) v29;
  // pto: %3
  int64_t v31 = (int64_t) ((uint64_t) v30 + (uint64_t) v7);
  // pto: %4
  int64_t v32 = v31 < v8 ? v31 : v8;
  // pto: %5
  int64_t v33 = (int64_t) ((uint64_t) v30 - (uint64_t) v32);
  // pto: %6
  int64_t v34 = (int64_t) ((uint64_t) v33 + (uint64_t) v7);
  // pto: %7
  if (v28 < v32) {
    // pto: %8, %9
    ;
    int64_t v35 = (int64_t) ((uint64_t) v34 + (uint64_t) v28) % v8;
    // pto: %10, %11, %12
    ;
    int64_t v36 = v35 < v10 ? (int64_t) ((uint64_t) v35 + (uint64_t) v8) : v35;
    // pto: %t__tile
    ;
    Tile<TileType::Vec, bfloat16_t, 1, 12288, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v37 = Tile<TileType::Vec, bfloat16_t, 1, 12288, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v7, v9);
    // pto: %t__tile
    ;
    uint64_t v38 = (uint64_t) v6;
    TASSIGN(v37, v38);
    // pto: %13
    ;
    int64_t v39 = v36 < v10 ? v10 : v36;
    // pto: %d_ring_view_inline34461__ssa_v0_pview
    ;
    __gm__ bfloat16_t* v40 = PTOAS__GLOBAL_TENSOR_DATA(v19);
    // pto: %d_ring_view_inline34461__ssa_v0_pview
    ;
    const int64_t v41 = 0;
    // pto: %d_ring_view_inline34461__ssa_v0_pview
    ;
    const int64_t v42 = 12288;
    // pto: %d_ring_view_inline34461__ssa_v0_pview
    ;
    pto::Shape<1, 1, 1, 1, 12288> v43 = pto::Shape<1, 1, 1, 1, 12288>();
    // pto: %d_ring_view_inline34461__ssa_v0_pview
    ;
    pto::Stride<12288, 12288, 12288, 12288, 1> v44 = pto::Stride<12288, 12288, 12288, 12288, 1>();
    // pto: %d_ring_view_inline34461__ssa_v0_pview
    ;
    GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 12288>, pto::Stride<12288, 12288, 12288, 12288, 1>, pto::Layout::ND> v45 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 12288>, pto::Stride<12288, 12288, 12288, 12288, 1>, pto::Layout::ND>(v40 + (v41 + v39 * v42), v43, v44);
    TLOAD(v37, v45);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    // pto: %14
    ;
    int64_t v46 = v28 < v10 ? v10 : v28;
    // pto: %ordered_target_hidden_inline34568__ssa_v0_pview
    ;
    __gm__ bfloat16_t* v47 = PTOAS__GLOBAL_TENSOR_DATA(v27);
    // pto: %ordered_target_hidden_inline34568__ssa_v0_pview
    ;
    const int64_t v48 = 0;
    // pto: %ordered_target_hidden_inline34568__ssa_v0_pview
    ;
    const int64_t v49 = 12288;
    // pto: %ordered_target_hidden_inline34568__ssa_v0_pview
    ;
    pto::Shape<1, 1, 1, 1, 12288> v50 = pto::Shape<1, 1, 1, 1, 12288>();
    // pto: %ordered_target_hidden_inline34568__ssa_v0_pview
    ;
    pto::Stride<12288, 12288, 12288, 12288, 1> v51 = pto::Stride<12288, 12288, 12288, 12288, 1>();
    // pto: %ordered_target_hidden_inline34568__ssa_v0_pview
    ;
    GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 12288>, pto::Stride<12288, 12288, 12288, 12288, 1>, pto::Layout::ND> v52 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 12288>, pto::Stride<12288, 12288, 12288, 12288, 1>, pto::Layout::ND>(v47 + (v48 + v46 * v49), v50, v51);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    TSTORE(v52, v37);
  } else {
    // pto: %0
    ;
    Tile<TileType::Vec, bfloat16_t, 1, 12288, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v53 = Tile<TileType::Vec, bfloat16_t, 1, 12288, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v7, v9);
    // pto: %0
    ;
    uint64_t v54 = (uint64_t) v6;
    TASSIGN(v53, v54);
    TEXPANDS(v53, v11);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    // pto: %16
    ;
    int64_t v55 = v28 < v10 ? v10 : v28;
    // pto: %17
    ;
    __gm__ bfloat16_t* v56 = PTOAS__GLOBAL_TENSOR_DATA(v27);
    // pto: %17
    ;
    const int64_t v57 = 0;
    // pto: %17
    ;
    const int64_t v58 = 12288;
    // pto: %17
    ;
    pto::Shape<1, 1, 1, 1, 12288> v59 = pto::Shape<1, 1, 1, 1, 12288>();
    // pto: %17
    ;
    pto::Stride<12288, 12288, 12288, 12288, 1> v60 = pto::Stride<12288, 12288, 12288, 12288, 1>();
    // pto: %17
    ;
    GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 12288>, pto::Stride<12288, 12288, 12288, 12288, 1>, pto::Layout::ND> v61 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 12288>, pto::Stride<12288, 12288, 12288, 12288, 1>, pto::Layout::ND>(v56 + (v57 + v55 * v58), v59, v60);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    TSTORE(v61, v53);
  }
  #endif // __DAV_VEC__

  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}
// --- Kernel entry point ---
extern "C" __aicore__ __attribute__((always_inline)) void kernel_entry(__gm__ int64_t* args)
{
#if !defined(__CPU_SIM) && !defined(__COSTMODEL)
    // Reset AI Core atomic mode inherited from a prior kernel.
    set_atomic_none();
#endif

#if defined(__DAV_CUBE__) && !defined(__CPU_SIM) && !defined(__COSTMODEL)
    // Start cube tasks in FP32 mode, independent of a prior task's HF32 setting.
    set_ctrl(sbitset0(get_ctrl(), pto::MAD_MODE_BIT));
#endif

    // Read logical SPMD block identity from runtime dispatch payload
    int32_t __pypto_spmd_block_idx = get_block_idx(args);
    int32_t __pypto_spmd_block_num = get_block_num(args);

    // Unpack tensor: anchor_positions_inline34474__ssa_v0
    __gm__ Tensor* anchor_positions_inline34474__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[0]);
    __gm__ int32_t* anchor_positions_inline34474__ssa_v0 = reinterpret_cast<__gm__ int32_t*>(anchor_positions_inline34474__ssa_v0_tensor->buffer.addr) + anchor_positions_inline34474__ssa_v0_tensor->start_offset;

    // Unpack tensor: d_ring_view_inline34461__ssa_v0
    __gm__ Tensor* d_ring_view_inline34461__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[1]);
    __gm__ bfloat16_t* d_ring_view_inline34461__ssa_v0 = reinterpret_cast<__gm__ bfloat16_t*>(d_ring_view_inline34461__ssa_v0_tensor->buffer.addr) + d_ring_view_inline34461__ssa_v0_tensor->start_offset;

    // Unpack tensor: ordered_target_hidden_inline34568__ssa_v0
    __gm__ Tensor* ordered_target_hidden_inline34568__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[2]);
    __gm__ bfloat16_t* ordered_target_hidden_inline34568__ssa_v0 = reinterpret_cast<__gm__ bfloat16_t*>(ordered_target_hidden_inline34568__ssa_v0_tensor->buffer.addr) + ordered_target_hidden_inline34568__ssa_v0_tensor->start_offset;

    // Forward to ptoas-generated function
    const int start=4*__pypto_spmd_block_idx;
    for (int row=start; row<start+4; ++row) {
        history_ring_unpack(anchor_positions_inline34474__ssa_v0, d_ring_view_inline34461__ssa_v0, ordered_target_hidden_inline34568__ssa_v0, row, __pypto_spmd_block_num);
    }
}

#endif // LOWLAT_UNIT_history_unpack

#if defined(LOWLAT_UNIT_lm_gather)

//
#include <cstdint>

#ifndef __gm__
#define __gm__
#endif

#ifndef __aicore__
#if defined(__CPU_SIM)
#define __aicore__
#else
#define __aicore__ [aicore]
#endif
#endif

#include <pto/pto-inst.hpp>
#include "tensor.h"

#include "intrinsic.h"


using namespace pto;


// --- ptoas-generated code ---

template <typename Tensor>
static __aicore__ inline auto PTOAS__GLOBAL_TENSOR_DATA(Tensor &tensor)
    -> decltype(tensor.data()) {
  return tensor.data();
}


enum class PTOAutoSyncTailMode : int {
  kBarrierAll = 0,
  kSetWaitMte3ToSEvent0 = 1,
};

static __aicore__ inline void ptoas_auto_sync_tail(
    PTOAutoSyncTailMode mode = PTOAutoSyncTailMode::kBarrierAll) {
  switch (mode) {
  case PTOAutoSyncTailMode::kSetWaitMte3ToSEvent0:
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    break;
  case PTOAutoSyncTailMode::kBarrierAll:
  default:
    pipe_barrier(PIPE_ALL);
    break;
  }
}

template <typename Ptr>
static __aicore__ inline void PTOAS__DCCI_SINGLE_CACHE_LINE(Ptr ptr) {
  dcci((__gm__ void*)ptr, cache_line_t::SINGLE_CACHE_LINE);
}

static __aicore__ void lm_head_combine_gather(__gm__ float* v1, __gm__ float* v2, __gm__ float* v3, __gm__ int32_t* v4, __gm__ int64_t* v5, int32_t v6, int32_t v7) {
  using T = float;

  #if defined(__DAV_VEC__)
  set_mask_norm();
  set_vector_mask(-1, -1);
  // pto: %c512_i64
  const int64_t v8 = 512;
  // pto: %c768_i64
  const int64_t v9 = 768;
  // pto: %c1024_i64
  const int64_t v10 = 1024;
  // pto: %c66560_i64
  const int64_t v11 = 66560;
  // pto: %c0_i64
  const int64_t v12 = 0;
  // pto: %c256_i64
  const int64_t v13 = 256;
  // pto: %c6_index
  const int64_t v14 = 6;
  // pto: %c129280_index
  const int64_t v15 = 129280;
  // pto: %c1_index
  const int64_t v16 = 1;
  // pto: %c48_index
  const int64_t v17 = 48;
  // pto: %c8_index
  const int64_t v18 = 8;
  // pto: %cst_11
  const float v19 = -3.40282347E+38f;
  // pto: %c1073741824_i32
  const int32_t v20 = 1073741824;
  // pto: %c0_index
  const int64_t v21 = 0;
  // pto: %c16160_index
  const int64_t v22 = 16160;
  // pto: %c7_index
  const int64_t v23 = 7;
  // pto: %c2048_index
  const int64_t v24 = 2048;
  // pto: %cst_17
  const float v25 = 0.0f;
  // pto: %c0_i32
  const int32_t v26 = 0;
  // pto: %c14336_index
  const int64_t v27 = 14336;
  // pto: %c1824_index
  const int64_t v28 = 1824;
  // pto: %s_lm_head_logits_window__ssa_v0_view
  const int64_t v29 = 1;
  // pto: %s_lm_head_logits_window__ssa_v0_view
  const int64_t v30 = 1;
  // pto: %s_lm_head_logits_window__ssa_v0_view
  const int64_t v31 = 1;
  // pto: %s_lm_head_logits_window__ssa_v0_view
  int64_t v32 = v14 * v15;
  // pto: %s_lm_head_logits_window__ssa_v0_view
  int64_t v33 = v31 * v32;
  // pto: %s_lm_head_logits_window__ssa_v0_view
  pto::Shape<1, 1, 1, -1, -1> v34 = pto::Shape<1, 1, 1, -1, -1>(v29, v30, v31, v14, v15);
  // pto: %s_lm_head_logits_window__ssa_v0_view
  pto::Stride<-1, -1, -1, -1, -1> v35 = pto::Stride<-1, -1, -1, -1, -1>(v30 * v33, v33, v32, v15, v16);
  // pto: %s_lm_head_logits_window__ssa_v0_view
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v36 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v34, v35);
  // pto: %s_logits__ssa_v0_view
  const int64_t v37 = 1;
  // pto: %s_logits__ssa_v0_view
  const int64_t v38 = 1;
  // pto: %s_logits__ssa_v0_view
  const int64_t v39 = 1;
  // pto: %s_logits__ssa_v0_view
  int64_t v40 = v14 * v15;
  // pto: %s_logits__ssa_v0_view
  int64_t v41 = v39 * v40;
  // pto: %s_logits__ssa_v0_view
  pto::Shape<1, 1, 1, -1, -1> v42 = pto::Shape<1, 1, 1, -1, -1>(v37, v38, v39, v14, v15);
  // pto: %s_logits__ssa_v0_view
  pto::Stride<-1, -1, -1, -1, -1> v43 = pto::Stride<-1, -1, -1, -1, -1>(v38 * v41, v41, v40, v15, v16);
  // pto: %s_logits__ssa_v0_view
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v44 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v42, v43);
  // pto: %greedy_scores_inline45849__ssa_v0_view
  const int64_t v45 = 1;
  // pto: %greedy_scores_inline45849__ssa_v0_view
  const int64_t v46 = 1;
  // pto: %greedy_scores_inline45849__ssa_v0_view
  const int64_t v47 = 1;
  // pto: %greedy_scores_inline45849__ssa_v0_view
  int64_t v48 = v17 * v18;
  // pto: %greedy_scores_inline45849__ssa_v0_view
  int64_t v49 = v47 * v48;
  // pto: %greedy_scores_inline45849__ssa_v0_view
  pto::Shape<1, 1, 1, -1, -1> v50 = pto::Shape<1, 1, 1, -1, -1>(v45, v46, v47, v17, v18);
  // pto: %greedy_scores_inline45849__ssa_v0_view
  pto::Stride<-1, -1, -1, -1, -1> v51 = pto::Stride<-1, -1, -1, -1, -1>(v46 * v49, v49, v48, v18, v16);
  // pto: %greedy_scores_inline45849__ssa_v0_view
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v52 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v3, v50, v51);
  // pto: %greedy_indices_inline45850__ssa_v0_view
  const int64_t v53 = 1;
  // pto: %greedy_indices_inline45850__ssa_v0_view
  const int64_t v54 = 1;
  // pto: %greedy_indices_inline45850__ssa_v0_view
  const int64_t v55 = 1;
  // pto: %greedy_indices_inline45850__ssa_v0_view
  int64_t v56 = v17 * v18;
  // pto: %greedy_indices_inline45850__ssa_v0_view
  int64_t v57 = v55 * v56;
  // pto: %greedy_indices_inline45850__ssa_v0_view
  pto::Shape<1, 1, 1, -1, -1> v58 = pto::Shape<1, 1, 1, -1, -1>(v53, v54, v55, v17, v18);
  // pto: %greedy_indices_inline45850__ssa_v0_view
  pto::Stride<-1, -1, -1, -1, -1> v59 = pto::Stride<-1, -1, -1, -1, -1>(v54 * v57, v57, v56, v18, v16);
  // pto: %greedy_indices_inline45850__ssa_v0_view
  GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v60 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v4, v58, v59);
  // pto: %running_indices_inline45901__phi_v7
  Tile<TileType::Vec, int32_t, 2, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v61 = Tile<TileType::Vec, int32_t, 2, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(2, v18);
  // pto: %running_indices_inline45901__phi_v7
  uint64_t v62 = (uint64_t) v9;
  TASSIGN(v61, v62);
  // pto: %running_scores_inline45900__phi_v7
  Tile<TileType::Vec, float, 2, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v63 = Tile<TileType::Vec, float, 2, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(2, v18);
  // pto: %running_scores_inline45900__phi_v7
  uint64_t v64 = (uint64_t) v8;
  TASSIGN(v63, v64);
  // pto: %gblk_inline45899__ssa_v0
  const int64_t row_start = 2 * (v6 / 8);
  const int64_t v65 = v6 % 8;
  // pto: %running_scores_inline45900__ssa_v0
  Tile<TileType::Vec, float, 2, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v66 = Tile<TileType::Vec, float, 2, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(2, v18);
  // pto: %running_scores_inline45900__ssa_v0
  uint64_t v67 = (uint64_t) v8;
  TASSIGN(v66, v67);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
  TEXPANDS(v66, v19);
  // pto: %running_indices_inline45901__ssa_v0
  Tile<TileType::Vec, int32_t, 2, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v68 = Tile<TileType::Vec, int32_t, 2, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(2, v18);
  // pto: %running_indices_inline45901__ssa_v0
  uint64_t v69 = (uint64_t) v9;
  TASSIGN(v68, v69);
  TEXPANDS(v68, v20);
  for (int64_t v70 = v21; v70 < v18; v70 += v16) {
    // pto: %0
    ;
    int64_t v71 = (int64_t) ((uint64_t) v70 * (uint64_t) v22);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    for (int64_t v72 = v65; v72 < v23; v72 += v18) {
      // pto: %1
      ;
      int64_t v73 = (int64_t) ((uint64_t) v72 * (uint64_t) v24);
      // pto: %2
      ;
      int64_t v74 = (int64_t) ((uint64_t) v71 + (uint64_t) v73);
      // pto: %scores_inline45907__ssa_v0
      ;
      Tile<TileType::Vec, float, 2, 2048, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v75 = Tile<TileType::Vec, float, 2, 2048, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(2, v24);
      // pto: %scores_inline45907__ssa_v0
      ;
      uint64_t v76 = (uint64_t) v10;
      TASSIGN(v75, v76);
      // pto: %3
      ;
      int64_t v77 = v74 < v21 ? v21 : v74;
      // pto: %s_lm_head_logits_window__ssa_v0_pview
      ;
      __gm__ float* v78 = PTOAS__GLOBAL_TENSOR_DATA(v36);
      // pto: %s_lm_head_logits_window__ssa_v0_pview
      ;
      const int64_t v79 = row_start * v15;
      // pto: %s_lm_head_logits_window__ssa_v0_pview
      ;
      pto::Shape<1, 1, 1, 2, 2048> v80 = pto::Shape<1, 1, 1, 2, 2048>();
      // pto: %s_lm_head_logits_window__ssa_v0_pview
      ;
      pto::Stride<775680, 775680, 775680, 129280, 1> v81 = pto::Stride<775680, 775680, 775680, 129280, 1>();
      // pto: %s_lm_head_logits_window__ssa_v0_pview
      ;
      GlobalTensor<float, pto::Shape<1, 1, 1, 2, 2048>, pto::Stride<775680, 775680, 775680, 129280, 1>, pto::Layout::ND> v82 = GlobalTensor<float, pto::Shape<1, 1, 1, 2, 2048>, pto::Stride<775680, 775680, 775680, 129280, 1>, pto::Layout::ND>(v78 + (v79 + v77), v80, v81);
      wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
      TLOAD(v75, v82);
      set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
      // pto: %s_logits__ssa_v0_pview
      ;
      __gm__ float* v83 = PTOAS__GLOBAL_TENSOR_DATA(v44);
      // pto: %s_logits__ssa_v0_pview
      ;
      const int64_t v84 = row_start * v15;
      // pto: %s_logits__ssa_v0_pview
      ;
      pto::Shape<1, 1, 1, 2, 2048> v85 = pto::Shape<1, 1, 1, 2, 2048>();
      // pto: %s_logits__ssa_v0_pview
      ;
      pto::Stride<775680, 775680, 775680, 129280, 1> v86 = pto::Stride<775680, 775680, 775680, 129280, 1>();
      // pto: %s_logits__ssa_v0_pview
      ;
      GlobalTensor<float, pto::Shape<1, 1, 1, 2, 2048>, pto::Stride<775680, 775680, 775680, 129280, 1>, pto::Layout::ND> v87 = GlobalTensor<float, pto::Shape<1, 1, 1, 2, 2048>, pto::Stride<775680, 775680, 775680, 129280, 1>, pto::Layout::ND>(v83 + (v84 + v77), v85, v86);
      wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
      TSTORE(v87, v75);
      set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
      // pto: %scores_v1_inline45908__ssa_v0
      ;
      Tile<TileType::Vec, float, 2, 2048, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v88 = Tile<TileType::Vec, float, 2, 2048, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(2, v24);
      // pto: %scores_v1_inline45908__ssa_v0
      ;
      uint64_t v89 = (uint64_t) v10;
      TASSIGN(v88, v89);
      wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
      TFILLPAD<pto::TFillPadMode::InPlace>(v88, v75);
      v88.SetValidShape(2, v24);
      // pto: %reduce_tmp_inline45910__ssa_v0
      ;
      Tile<TileType::Vec, float, 2, 2048, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v90 = Tile<TileType::Vec, float, 2, 2048, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(2, v24);
      // pto: %reduce_tmp_inline45910__ssa_v0
      ;
      uint64_t v91 = (uint64_t) v11;
      TASSIGN(v90, v91);
      // pto: %tile_maxima_inline45911__ssa_v0
      ;
      Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v92 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(2, v16);
      // pto: %tile_maxima_inline45911__ssa_v0
      ;
      uint64_t v93 = (uint64_t) v12;
      TASSIGN(v92, v93);
      pipe_barrier(PIPE_V);
      TROWMAX(v92, v88, v90);
      // pto: %tile_indices_inline45912__ssa_v0
      ;
      Tile<TileType::Vec, int32_t, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v94 = Tile<TileType::Vec, int32_t, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(2, v16);
      // pto: %tile_indices_inline45912__ssa_v0
      ;
      uint64_t v95 = (uint64_t) v13;
      TASSIGN(v94, v95);
      pipe_barrier(PIPE_V);
      TROWARGMAX(v94, v88, v90);
      // pto: %score_zeros_inline45913__ssa_v0
      ;
      Tile<TileType::Vec, float, 2, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v96 = Tile<TileType::Vec, float, 2, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(2, v18);
      // pto: %score_zeros_inline45913__ssa_v0
      ;
      uint64_t v97 = (uint64_t) v10;
      TASSIGN(v96, v97);
      pipe_barrier(PIPE_V);
      TEXPANDS(v96, v25);
      // pto: %index_zeros_inline45914__ssa_v0
      ;
      Tile<TileType::Vec, int32_t, 2, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v98 = Tile<TileType::Vec, int32_t, 2, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(2, v18);
      // pto: %index_zeros_inline45914__ssa_v0
      ;
      uint64_t v99 = (uint64_t) v11;
      TASSIGN(v98, v99);
      TEXPANDS(v98, v26);
      // pto: %candidate_scores_inline45915__ssa_v0
      ;
      Tile<TileType::Vec, float, 2, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v100 = Tile<TileType::Vec, float, 2, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(2, v18);
      // pto: %candidate_scores_inline45915__ssa_v0
      ;
      uint64_t v101 = (uint64_t) v10;
      TASSIGN(v100, v101);
      pipe_barrier(PIPE_V);
      TROWEXPANDADD(v100, v96, v92);
      // pto: %t__tmp_v3898
      ;
      Tile<TileType::Vec, int32_t, 2, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v102 = Tile<TileType::Vec, int32_t, 2, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(2, v18);
      // pto: %t__tmp_v3898
      ;
      uint64_t v103 = (uint64_t) v11;
      TASSIGN(v102, v103);
      TROWEXPANDADD(v102, v98, v94);
      // pto: %candidate_indices_inline45916__ssa_v0
      ;
      Tile<TileType::Vec, int32_t, 2, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v104 = Tile<TileType::Vec, int32_t, 2, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(2, v18);
      // pto: %candidate_indices_inline45916__ssa_v0
      ;
      uint64_t v105 = (uint64_t) v11;
      TASSIGN(v104, v105);
      // pto: %5
      ;
      int32_t v106 = (int32_t) v74;
      pipe_barrier(PIPE_V);
      TADDS(v104, v102, v106);
      // pto: %newer_inline45917__ssa_v0
      ;
      Tile<TileType::Vec, uint8_t, 2, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v107 = Tile<TileType::Vec, uint8_t, 2, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(2, v16);
      // pto: %newer_inline45917__ssa_v0
      ;
      uint64_t v108 = (uint64_t) v12;
      TASSIGN(v107, v108);
      CmpMode v109 = CmpMode::GT;
      TCMP(v107, v100, v66, v109);
      // pto: %select_tmp_inline45918__ssa_v0
      ;
      Tile<TileType::Vec, int32_t, 2, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v110 = Tile<TileType::Vec, int32_t, 2, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(2, v18);
      // pto: %select_tmp_inline45918__ssa_v0
      ;
      uint64_t v111 = (uint64_t) v13;
      TASSIGN(v110, v111);
      // pto: %running_indices_inline45901__ssa_v5
      ;
      Tile<TileType::Vec, int32_t, 2, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v112 = Tile<TileType::Vec, int32_t, 2, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(2, v18);
      // pto: %running_indices_inline45901__ssa_v5
      ;
      uint64_t v113 = (uint64_t) v9;
      TASSIGN(v112, v113);
      pipe_barrier(PIPE_V);
      TSEL(v112, v107, v104, v68, v110);
      // pto: %running_scores_inline45900__ssa_v5
      ;
      Tile<TileType::Vec, float, 2, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v114 = Tile<TileType::Vec, float, 2, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(2, v18);
      // pto: %running_scores_inline45900__ssa_v5
      ;
      uint64_t v115 = (uint64_t) v8;
      TASSIGN(v114, v115);
      TMAX(v114, v66, v100);
      set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    };
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    // pto: %6
    ;
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    if (v65 == v23) {
      // pto: %7
      ;
      int64_t v116 = (int64_t) ((uint64_t) v71 + (uint64_t) v27);
      // pto: %tail_scores_inline45921__ssa_v0
      ;
      Tile<TileType::Vec, float, 2, 1824, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v117 = Tile<TileType::Vec, float, 2, 1824, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(2, v28);
      // pto: %tail_scores_inline45921__ssa_v0
      ;
      uint64_t v118 = (uint64_t) v10;
      TASSIGN(v117, v118);
      // pto: %8
      ;
      int64_t v119 = v116 < v21 ? v21 : v116;
      // pto: %9
      ;
      __gm__ float* v120 = PTOAS__GLOBAL_TENSOR_DATA(v36);
      // pto: %9
      ;
      const int64_t v121 = row_start * v15;
      // pto: %9
      ;
      pto::Shape<1, 1, 1, 2, 1824> v122 = pto::Shape<1, 1, 1, 2, 1824>();
      // pto: %9
      ;
      pto::Stride<775680, 775680, 775680, 129280, 1> v123 = pto::Stride<775680, 775680, 775680, 129280, 1>();
      // pto: %9
      ;
      GlobalTensor<float, pto::Shape<1, 1, 1, 2, 1824>, pto::Stride<775680, 775680, 775680, 129280, 1>, pto::Layout::ND> v124 = GlobalTensor<float, pto::Shape<1, 1, 1, 2, 1824>, pto::Stride<775680, 775680, 775680, 129280, 1>, pto::Layout::ND>(v120 + (v121 + v119), v122, v123);
      TLOAD(v117, v124);
      set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
      // pto: %11
      ;
      __gm__ float* v125 = PTOAS__GLOBAL_TENSOR_DATA(v44);
      // pto: %11
      ;
      const int64_t v126 = row_start * v15;
      // pto: %11
      ;
      pto::Shape<1, 1, 1, 2, 1824> v127 = pto::Shape<1, 1, 1, 2, 1824>();
      // pto: %11
      ;
      pto::Stride<775680, 775680, 775680, 129280, 1> v128 = pto::Stride<775680, 775680, 775680, 129280, 1>();
      // pto: %11
      ;
      GlobalTensor<float, pto::Shape<1, 1, 1, 2, 1824>, pto::Stride<775680, 775680, 775680, 129280, 1>, pto::Layout::ND> v129 = GlobalTensor<float, pto::Shape<1, 1, 1, 2, 1824>, pto::Stride<775680, 775680, 775680, 129280, 1>, pto::Layout::ND>(v125 + (v126 + v119), v127, v128);
      wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
      TSTORE(v129, v117);
      set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
      // pto: %tail_scores_v1_inline45922__ssa_v0
      ;
      Tile<TileType::Vec, float, 2, 1824, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null> v130 = Tile<TileType::Vec, float, 2, 1824, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Zero, CompactMode::Null>(2, v28);
      // pto: %tail_scores_v1_inline45922__ssa_v0
      ;
      uint64_t v131 = (uint64_t) v10;
      TASSIGN(v130, v131);
      wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
      TFILLPAD<pto::TFillPadMode::InPlace>(v130, v117);
      v130.SetValidShape(2, v28);
      // pto: %tail_reduce_tmp_inline45924__ssa_v0
      ;
      Tile<TileType::Vec, float, 2, 1824, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v132 = Tile<TileType::Vec, float, 2, 1824, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(2, v28);
      // pto: %tail_reduce_tmp_inline45924__ssa_v0
      ;
      uint64_t v133 = (uint64_t) v11;
      TASSIGN(v132, v133);
      // pto: %tail_tile_maxima_inline45925__ssa_v0
      ;
      Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v134 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(2, v16);
      // pto: %tail_tile_maxima_inline45925__ssa_v0
      ;
      uint64_t v135 = (uint64_t) v12;
      TASSIGN(v134, v135);
      pipe_barrier(PIPE_V);
      TROWMAX(v134, v130, v132);
      // pto: %tail_tile_indices_inline45926__ssa_v0
      ;
      Tile<TileType::Vec, int32_t, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v136 = Tile<TileType::Vec, int32_t, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(2, v16);
      // pto: %tail_tile_indices_inline45926__ssa_v0
      ;
      uint64_t v137 = (uint64_t) v13;
      TASSIGN(v136, v137);
      pipe_barrier(PIPE_V);
      TROWARGMAX(v136, v130, v132);
      // pto: %tail_score_zeros_inline45927__ssa_v0
      ;
      Tile<TileType::Vec, float, 2, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v138 = Tile<TileType::Vec, float, 2, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(2, v18);
      // pto: %tail_score_zeros_inline45927__ssa_v0
      ;
      uint64_t v139 = (uint64_t) v10;
      TASSIGN(v138, v139);
      pipe_barrier(PIPE_V);
      TEXPANDS(v138, v25);
      // pto: %tail_index_zeros_inline45928__ssa_v0
      ;
      Tile<TileType::Vec, int32_t, 2, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v140 = Tile<TileType::Vec, int32_t, 2, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(2, v18);
      // pto: %tail_index_zeros_inline45928__ssa_v0
      ;
      uint64_t v141 = (uint64_t) v11;
      TASSIGN(v140, v141);
      TEXPANDS(v140, v26);
      // pto: %tail_candidate_scores_inline45929__ssa_v0
      ;
      Tile<TileType::Vec, float, 2, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v142 = Tile<TileType::Vec, float, 2, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(2, v18);
      // pto: %tail_candidate_scores_inline45929__ssa_v0
      ;
      uint64_t v143 = (uint64_t) v10;
      TASSIGN(v142, v143);
      pipe_barrier(PIPE_V);
      TROWEXPANDADD(v142, v138, v134);
      // pto: %t__tmp_v3899
      ;
      Tile<TileType::Vec, int32_t, 2, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v144 = Tile<TileType::Vec, int32_t, 2, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(2, v18);
      // pto: %t__tmp_v3899
      ;
      uint64_t v145 = (uint64_t) v11;
      TASSIGN(v144, v145);
      TROWEXPANDADD(v144, v140, v136);
      // pto: %tail_candidate_indices_inline45930__ssa_v0
      ;
      Tile<TileType::Vec, int32_t, 2, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v146 = Tile<TileType::Vec, int32_t, 2, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(2, v18);
      // pto: %tail_candidate_indices_inline45930__ssa_v0
      ;
      uint64_t v147 = (uint64_t) v11;
      TASSIGN(v146, v147);
      // pto: %12
      ;
      int32_t v148 = (int32_t) v116;
      pipe_barrier(PIPE_V);
      TADDS(v146, v144, v148);
      // pto: %tail_newer_inline45931__ssa_v0
      ;
      Tile<TileType::Vec, uint8_t, 2, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v149 = Tile<TileType::Vec, uint8_t, 2, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(2, v16);
      // pto: %tail_newer_inline45931__ssa_v0
      ;
      uint64_t v150 = (uint64_t) v12;
      TASSIGN(v149, v150);
      CmpMode v151 = CmpMode::GT;
      TCMP(v149, v142, v66, v151);
      // pto: %tail_select_tmp_inline45932__ssa_v0
      ;
      Tile<TileType::Vec, int32_t, 2, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v152 = Tile<TileType::Vec, int32_t, 2, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(2, v18);
      // pto: %tail_select_tmp_inline45932__ssa_v0
      ;
      uint64_t v153 = (uint64_t) v13;
      TASSIGN(v152, v153);
      // pto: %running_indices_inline45901__ssa_v6
      ;
      Tile<TileType::Vec, int32_t, 2, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v154 = Tile<TileType::Vec, int32_t, 2, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(2, v18);
      // pto: %running_indices_inline45901__ssa_v6
      ;
      uint64_t v155 = (uint64_t) v9;
      TASSIGN(v154, v155);
      pipe_barrier(PIPE_V);
      TSEL(v154, v149, v146, v68, v152);
      // pto: %running_scores_inline45900__ssa_v6
      ;
      Tile<TileType::Vec, float, 2, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v156 = Tile<TileType::Vec, float, 2, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(2, v18);
      // pto: %running_scores_inline45900__ssa_v6
      ;
      uint64_t v157 = (uint64_t) v8;
      TASSIGN(v156, v157);
      TMAX(v156, v66, v142);
    };
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  }
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  // pto: %13
  int64_t v158 = (int64_t) ((uint64_t) v65 * (uint64_t) v14);
  v66.SetValidShape(2, v18);
  // pto: %14
  int64_t v159 = v158 < v21 ? v21 : v158;
  // pto: %greedy_scores_inline45849__ssa_v0_pview
  __gm__ float* v160 = PTOAS__GLOBAL_TENSOR_DATA(v52);
  // pto: %greedy_scores_inline45849__ssa_v0_pview
  const int64_t v161 = row_start * v18;
  // pto: %greedy_scores_inline45849__ssa_v0_pview
  const int64_t v162 = 8;
  // pto: %greedy_scores_inline45849__ssa_v0_pview
  pto::Shape<1, 1, 1, 2, 8> v163 = pto::Shape<1, 1, 1, 2, 8>();
  // pto: %greedy_scores_inline45849__ssa_v0_pview
  pto::Stride<48, 48, 48, 8, 1> v164 = pto::Stride<48, 48, 48, 8, 1>();
  // pto: %greedy_scores_inline45849__ssa_v0_pview
  GlobalTensor<float, pto::Shape<1, 1, 1, 2, 8>, pto::Stride<48, 48, 48, 8, 1>, pto::Layout::ND> v165 = GlobalTensor<float, pto::Shape<1, 1, 1, 2, 8>, pto::Stride<48, 48, 48, 8, 1>, pto::Layout::ND>(v160 + (v161 + v159 * v162), v163, v164);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  TSTORE(v165, v66);
  v68.SetValidShape(2, v18);
  // pto: %greedy_indices_inline45850__ssa_v0_pview
  __gm__ int32_t* v166 = PTOAS__GLOBAL_TENSOR_DATA(v60);
  // pto: %greedy_indices_inline45850__ssa_v0_pview
  const int64_t v167 = row_start * v18;
  // pto: %greedy_indices_inline45850__ssa_v0_pview
  const int64_t v168 = 8;
  // pto: %greedy_indices_inline45850__ssa_v0_pview
  pto::Shape<1, 1, 1, 2, 8> v169 = pto::Shape<1, 1, 1, 2, 8>();
  // pto: %greedy_indices_inline45850__ssa_v0_pview
  pto::Stride<48, 48, 48, 8, 1> v170 = pto::Stride<48, 48, 48, 8, 1>();
  // pto: %greedy_indices_inline45850__ssa_v0_pview
  GlobalTensor<int32_t, pto::Shape<1, 1, 1, 2, 8>, pto::Stride<48, 48, 48, 8, 1>, pto::Layout::ND> v171 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 2, 8>, pto::Stride<48, 48, 48, 8, 1>, pto::Layout::ND>(v166 + (v167 + v159 * v168), v169, v170);
  TSTORE(v171, v68);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
  #endif // __DAV_VEC__

  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}
// --- Kernel entry point ---
extern "C" __aicore__ __attribute__((always_inline)) void kernel_entry(__gm__ int64_t* args)
{
#if !defined(__CPU_SIM) && !defined(__COSTMODEL)
    // Reset AI Core atomic mode inherited from a prior kernel.
    set_atomic_none();
#endif

#if defined(__DAV_CUBE__) && !defined(__CPU_SIM) && !defined(__COSTMODEL)
    // Start cube tasks in FP32 mode, independent of a prior task's HF32 setting.
    set_ctrl(sbitset0(get_ctrl(), pto::MAD_MODE_BIT));
#endif

    // Read logical SPMD block identity from runtime dispatch payload
    int32_t __pypto_spmd_block_idx = get_block_idx(args);
    int32_t __pypto_spmd_block_num = get_block_num(args);

    // Unpack tensor: s_lm_head_logits_window__ssa_v0
    __gm__ Tensor* s_lm_head_logits_window__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[0]);
    __gm__ float* s_lm_head_logits_window__ssa_v0 = reinterpret_cast<__gm__ float*>(s_lm_head_logits_window__ssa_v0_tensor->buffer.addr) + s_lm_head_logits_window__ssa_v0_tensor->start_offset;

    // Unpack tensor: s_logits__ssa_v0
    __gm__ Tensor* s_logits__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[1]);
    __gm__ float* s_logits__ssa_v0 = reinterpret_cast<__gm__ float*>(s_logits__ssa_v0_tensor->buffer.addr) + s_logits__ssa_v0_tensor->start_offset;

    // Unpack tensor: greedy_scores_inline45849__ssa_v0
    __gm__ Tensor* greedy_scores_inline45849__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[2]);
    __gm__ float* greedy_scores_inline45849__ssa_v0 = reinterpret_cast<__gm__ float*>(greedy_scores_inline45849__ssa_v0_tensor->buffer.addr) + greedy_scores_inline45849__ssa_v0_tensor->start_offset;

    // Unpack tensor: greedy_indices_inline45850__ssa_v0
    __gm__ Tensor* greedy_indices_inline45850__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[3]);
    __gm__ int32_t* greedy_indices_inline45850__ssa_v0 = reinterpret_cast<__gm__ int32_t*>(greedy_indices_inline45850__ssa_v0_tensor->buffer.addr) + greedy_indices_inline45850__ssa_v0_tensor->start_offset;

    // Unpack CommContext: s_lm_head_logits_window_ctx
    __gm__ int64_t* s_lm_head_logits_window_ctx = reinterpret_cast<__gm__ int64_t*>(args[4]);

    // Forward to ptoas-generated function
    lm_head_combine_gather(s_lm_head_logits_window__ssa_v0, s_logits__ssa_v0, greedy_scores_inline45849__ssa_v0, greedy_indices_inline45850__ssa_v0, s_lm_head_logits_window_ctx, __pypto_spmd_block_idx, __pypto_spmd_block_num);
}

#endif // LOWLAT_UNIT_lm_gather

#if defined(LOWLAT_UNIT_main_projection_nz)

//
#include <cstdint>

#ifndef __gm__
#define __gm__
#endif

#ifndef __aicore__
#if defined(__CPU_SIM)
#define __aicore__
#else
#define __aicore__ [aicore]
#endif
#endif

#include <pto/pto-inst.hpp>
#include "tensor.h"

#include "intrinsic.h"


using namespace pto;


// --- ptoas-generated code ---

template <typename Tensor>
static __aicore__ inline auto PTOAS__GLOBAL_TENSOR_DATA(Tensor &tensor)
    -> decltype(tensor.data()) {
  return tensor.data();
}


enum class PTOAutoSyncTailMode : int {
  kBarrierAll = 0,
  kSetWaitMte3ToSEvent0 = 1,
};

static __aicore__ inline void ptoas_auto_sync_tail(
    PTOAutoSyncTailMode mode = PTOAutoSyncTailMode::kBarrierAll) {
  switch (mode) {
  case PTOAutoSyncTailMode::kSetWaitMte3ToSEvent0:
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    break;
  case PTOAutoSyncTailMode::kBarrierAll:
  default:
    pipe_barrier(PIPE_ALL);
    break;
  }
}

template <typename Ptr>
static __aicore__ inline void PTOAS__DCCI_SINGLE_CACHE_LINE(Ptr ptr) {
  dcci((__gm__ void*)ptr, cache_line_t::SINGLE_CACHE_LINE);
}

static __aicore__ void dspark_main_proj_aic(__gm__ bfloat16_t* v1, __gm__ bfloat16_t* v2, __gm__ bfloat16_t* v3, __gm__ float* v4, int32_t v5, int32_t v6) {
  using T = float;

  #if defined(__DAV_CUBE__)
  const int32_t v7 = 0;
  // pto: %c262144_i64
  const int64_t v8 = 262144;
  // pto: %c393216_i64
  const int64_t v9 = 393216;
  // pto: %c0_i64
  const int64_t v10 = 0;
  // pto: %c32768_i64
  const int64_t v11 = 32768;
  // pto: %c131072_i64
  const int64_t v12 = 131072;
  // pto: %c128_index
  const int64_t v13 = 128;
  // pto: %c12288_index
  const int64_t v14 = 12288;
  // pto: %c1_index
  const int64_t v15 = 1;
  // pto: %c4096_index
  const int64_t v16 = 4096;
  // pto: %c32_index
  const int64_t v17 = 32;
  // pto: %c0_index
  const int64_t v18 = 0;
  // pto: %c512_index
  const int64_t v19 = 512;
  // pto: %c256_index
  const int64_t v20 = 256;
  // pto: %c11776_index
  const int64_t v21 = 11776;
  // pto: %c1024_index
  const int64_t v22 = 1024;
  // pto: %ordered_target_hidden_inline34568__phi_v3_view
  const int64_t v23 = 1;
  // pto: %ordered_target_hidden_inline34568__phi_v3_view
  const int64_t v24 = 1;
  // pto: %ordered_target_hidden_inline34568__phi_v3_view
  const int64_t v25 = 1;
  // pto: %ordered_target_hidden_inline34568__phi_v3_view
  int64_t v26 = v13 * v14;
  // pto: %ordered_target_hidden_inline34568__phi_v3_view
  int64_t v27 = v25 * v26;
  // pto: %ordered_target_hidden_inline34568__phi_v3_view
  pto::Shape<1, 1, 1, -1, -1> v28 = pto::Shape<1, 1, 1, -1, -1>(v23, v24, v25, v13, v14);
  // pto: %ordered_target_hidden_inline34568__phi_v3_view
  pto::Stride<-1, -1, -1, -1, -1> v29 = pto::Stride<-1, -1, -1, -1, -1>(v24 * v27, v27, v26, v14, v15);
  // pto: %ordered_target_hidden_inline34568__phi_v3_view
  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v30 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v28, v29);
  // pto: %d_main_proj_weight__ssa_v0_view
  const int64_t v31 = 1;
  // pto: %d_main_proj_weight__ssa_v0_view
  const int64_t v32 = 1;
  // pto: %d_main_proj_weight__ssa_v0_view
  const int64_t v33 = 1;
  // pto: %d_main_proj_weight__ssa_v0_view
  int64_t v34 = v16 * v14;
  // pto: %d_main_proj_weight__ssa_v0_view
  int64_t v35 = v33 * v34;
  // pto: %d_main_proj_weight__ssa_v0_view
  pto::Shape<1, 1, 1, -1, -1> v36 = pto::Shape<1, 1, 1, -1, -1>(v31, v32, v33, v16, v14);
  // pto: %d_main_proj_weight__ssa_v0_view
  pto::Stride<-1, -1, -1, -1, -1> v37 = pto::Stride<-1, -1, -1, -1, -1>(v32 * v35, v35, v34, v14, v15);
  // pto: %d_main_proj_weight__ssa_v0_view
  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v38 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v36, v37);
  const int32_t v39 = 0;
  auto v40 = TPipe<0, Direction::DIR_C2V, 65536, 2, 2, true>(v4, v7, v39);

  // One C2V producer cursor per worker, matching the Vector stride loop.
  for (int32_t tile = v5; tile < v17; tile += v6) {
    // pto: %proj_idx_inline34571__ssa_v0
    int64_t v41 = (int64_t) tile;
  // pto: %27
  const int64_t v42 = 1;
  // pto: %27
  const int64_t v43 = 0;
  // pto: %27
  int64_t v44 = v41 / v17;
  // pto: %27
  bool v45 = v41 < v43;
  // pto: %27
  bool v46 = v17 < v43;
  // pto: %27
  bool v47 = v45 == v46;
  // pto: %27
  int64_t v48 = v41 % v17 != v43 && v45 != v46 ? v44 - v42 : v44;
  // pto: %28
  int64_t v49 = (int64_t) ((uint64_t) v48 * (uint64_t) v13);
  // pto: %29
  int64_t v50 = v41 % v17;
  // pto: %30, %31, %32
  int64_t v51 = v50 < v18 ? (int64_t) ((uint64_t) v50 + (uint64_t) v17) : v50;
  // pto: %33
  int64_t v52 = (int64_t) ((uint64_t) v51 * (uint64_t) v13);
  // pto: %34
  int64_t v53 = (int64_t) ((uint64_t) v13 - (uint64_t) v49);
  // pto: %hidden_k0_inline34575__tile
  Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v54 = Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v53, v19);
  // pto: %hidden_k0_inline34575__tile
  uint64_t v55 = (uint64_t) v8;
  TASSIGN(v54, v55);
  // pto: %35
  int64_t v56 = v49 < v18 ? v18 : v49;
  // pto: %ordered_target_hidden_inline34568__phi_v3_pview
  const int64_t v57 = 0;
  // pto: %ordered_target_hidden_inline34568__phi_v3_pview
  __gm__ bfloat16_t* v58 = PTOAS__GLOBAL_TENSOR_DATA(v30);
  // pto: %ordered_target_hidden_inline34568__phi_v3_pview
  const int64_t v59 = 1;
  // pto: %ordered_target_hidden_inline34568__phi_v3_pview
  const int64_t v60 = 1;
  // pto: %ordered_target_hidden_inline34568__phi_v3_pview
  const int64_t v61 = 1;
  // pto: %ordered_target_hidden_inline34568__phi_v3_pview
  int64_t v62 = v53 * v14;
  // pto: %ordered_target_hidden_inline34568__phi_v3_pview
  int64_t v63 = v61 * v62;
  // pto: %ordered_target_hidden_inline34568__phi_v3_pview
  pto::Shape<1, 1, 1, -1, 512> v64 = pto::Shape<1, 1, 1, -1, 512>(v59, v60, v61, v53, v19);
  // pto: %ordered_target_hidden_inline34568__phi_v3_pview
  pto::Stride<-1, -1, -1, -1, -1> v65 = pto::Stride<-1, -1, -1, -1, -1>(v60 * v63, v63, v62, v14, v15);
  // pto: %ordered_target_hidden_inline34568__phi_v3_pview
  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v66 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v58 + (v57 + v56 * v14 + v18 * v15), v64, v65);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
  TLOAD(v54, v66);
  // pto: %weight_k0_inline34576__tile
  Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v67 = Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v13, v19);
  // pto: %weight_k0_inline34576__tile
  uint64_t v68 = (uint64_t) v9;
  TASSIGN(v67, v68);
  // pto: %36
  int64_t v69 = v52 < v18 ? v18 : v52;
  // pto: %d_main_proj_weight__ssa_v0_pview
  __gm__ bfloat16_t* v70 = PTOAS__GLOBAL_TENSOR_DATA(v38);
  // pto: %d_main_proj_weight__ssa_v0_pview
  const int64_t v71 = 0;
  // pto: %d_main_proj_weight__ssa_v0_pview
  const int64_t v72 = 12288;
  // pto: %d_main_proj_weight__ssa_v0_pview
  pto::Shape<1, 1, 1, 128, 512> v73 = pto::Shape<1, 1, 1, 128, 512>();
  // pto: %d_main_proj_weight__ssa_v0_pview
  pto::Stride<1572864, 1572864, 1572864, 12288, 1> v74 = pto::Stride<1572864, 1572864, 1572864, 12288, 1>();
  // pto: %d_main_proj_weight__ssa_v0_pview
    GlobalTensor<bfloat16_t, pto::Shape<1, 32, 8, 16, 16>, pto::Stride<65536, 2048, 256, 16, 1>, pto::Layout::NZ> v75(v2 + v69 * 12288 + (0) * 128, pto::Shape<1, 32, 8, 16, 16>(), pto::Stride<65536, 2048, 256, 16, 1>());
  TLOAD(v67, v75);
  set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
  // pto: %weight_k0_inline34576__tile_t
  Tile<TileType::Mat, bfloat16_t, 512, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v76 = Tile<TileType::Mat, bfloat16_t, 512, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v19, v13);
  // pto: %weight_k0_inline34576__tile_t
  uint64_t v77 = (uint64_t) v9;
  TASSIGN(v76, v77);
  // pto: %projection_inline34577__tile_l0_init_storage
  Tile<TileType::Acc, float, 128, 128, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Normal> v78 = Tile<TileType::Acc, float, 128, 128, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Normal>(v13, v13);
  // pto: %projection_inline34577__tile_l0_init_storage
  uint64_t v79 = (uint64_t) v10;
  TASSIGN(v78, v79);
  v78.SetValidShape(v53, v13);
  wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  for (int64_t v80 = v18; v80 < v19; v80 += v20) {
    // pto: %projection_inline34577__tile_l0_a
    ;
    Tile<TileType::Left, bfloat16_t, 128, 128, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal> v81 = Tile<TileType::Left, bfloat16_t, 128, 128, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>(v53, v13);
    // pto: %projection_inline34577__tile_l0_a
    ;
    uint64_t v82 = (uint64_t) v10;
    TASSIGN(v81, v82);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    pipe_barrier(PIPE_MTE1);
    uint16_t v83 = static_cast<uint16_t>(v18);
    uint16_t v84 = static_cast<uint16_t>(v80);
    TEXTRACT(v81, v54, v83, v84);
    // pto: %projection_inline34577__tile_l0_b
    ;
    Tile<TileType::Right, bfloat16_t, 128, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v85 = Tile<TileType::Right, bfloat16_t, 128, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v13, v13);
    // pto: %projection_inline34577__tile_l0_b
    ;
    uint64_t v86 = (uint64_t) v11;
    TASSIGN(v85, v86);
    uint16_t v87 = static_cast<uint16_t>(v80);
    uint16_t v88 = static_cast<uint16_t>(v18);
    TEXTRACT(v85, v76, v87, v88);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    // pto: %0
    ;
    Tile<TileType::Left, bfloat16_t, 128, 128, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal> v89 = Tile<TileType::Left, bfloat16_t, 128, 128, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>(v53, v13);
    // pto: %0
    ;
    uint64_t v90 = (uint64_t) v11;
    TASSIGN(v89, v90);
    // pto: %37
    ;
    int64_t v91 = (int64_t) ((uint64_t) v80 + (uint64_t) v13);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    uint16_t v92 = static_cast<uint16_t>(v18);
    uint16_t v93 = static_cast<uint16_t>(v91);
    TEXTRACT(v89, v54, v92, v93);
    // pto: %1
    ;
    Tile<TileType::Right, bfloat16_t, 128, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v94 = Tile<TileType::Right, bfloat16_t, 128, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v13, v13);
    // pto: %1
    ;
    uint64_t v95 = (uint64_t) v10;
    TASSIGN(v94, v95);
    uint16_t v96 = static_cast<uint16_t>(v91);
    uint16_t v97 = static_cast<uint16_t>(v18);
    TEXTRACT(v94, v76, v96, v97);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    // pto: %39
    ;
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    if (v80 == v18) {
      pipe_barrier(PIPE_M);
      TMATMUL(v78, v81, v85);
    } else {
      pipe_barrier(PIPE_M);
      TMATMUL_ACC(v78, v78, v81, v85);
    };
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    pipe_barrier(PIPE_M);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    TMATMUL_ACC(v78, v78, v89, v94);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  }
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
  for (int64_t v98 = v19; v98 < v21; v98 += v22) {
    // pto: %hidden_k_inline34579__tile
    ;
    Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v99 = Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v53, v19);
    // pto: %hidden_k_inline34579__tile
    ;
    uint64_t v100 = (uint64_t) v8;
    TASSIGN(v99, v100);
    // pto: %41
    ;
    int64_t v101 = v98 < v18 ? v18 : v98;
    // pto: %42
    ;
    const int64_t v102 = 0;
    // pto: %42
    ;
    __gm__ bfloat16_t* v103 = PTOAS__GLOBAL_TENSOR_DATA(v30);
    // pto: %42
    ;
    const int64_t v104 = 1;
    // pto: %42
    ;
    const int64_t v105 = 1;
    // pto: %42
    ;
    const int64_t v106 = 1;
    // pto: %42
    ;
    int64_t v107 = v53 * v14;
    // pto: %42
    ;
    int64_t v108 = v106 * v107;
    // pto: %42
    ;
    pto::Shape<1, 1, 1, -1, 512> v109 = pto::Shape<1, 1, 1, -1, 512>(v104, v105, v106, v53, v19);
    // pto: %42
    ;
    pto::Stride<-1, -1, -1, -1, -1> v110 = pto::Stride<-1, -1, -1, -1, -1>(v105 * v108, v108, v107, v14, v15);
    // pto: %42
    ;
    GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v111 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v103 + (v102 + v56 * v14 + v101 * v15), v109, v110);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    TLOAD(v99, v111);
    // pto: %weight_k_inline34580__tile
    ;
    Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v112 = Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v13, v19);
    // pto: %weight_k_inline34580__tile
    ;
    uint64_t v113 = (uint64_t) v9;
    TASSIGN(v112, v113);
    // pto: %45
    ;
    __gm__ bfloat16_t* v114 = PTOAS__GLOBAL_TENSOR_DATA(v38);
    // pto: %45
    ;
    const int64_t v115 = 0;
    // pto: %45
    ;
    const int64_t v116 = 12288;
    // pto: %45
    ;
    pto::Shape<1, 1, 1, 128, 512> v117 = pto::Shape<1, 1, 1, 128, 512>();
    // pto: %45
    ;
    pto::Stride<1572864, 1572864, 1572864, 12288, 1> v118 = pto::Stride<1572864, 1572864, 1572864, 12288, 1>();
    // pto: %45
    ;
    GlobalTensor<bfloat16_t, pto::Shape<1, 32, 8, 16, 16>, pto::Stride<65536, 2048, 256, 16, 1>, pto::Layout::NZ> v119(v2 + v69 * 12288 + (v101) * 128, pto::Shape<1, 32, 8, 16, 16>(), pto::Stride<65536, 2048, 256, 16, 1>());
    TLOAD(v112, v119);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
    // pto: %3
    ;
    Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v120 = Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v53, v19);
    // pto: %3
    ;
    uint64_t v121 = (uint64_t) v10;
    TASSIGN(v120, v121);
    // pto: %47
    ;
    int64_t v122 = (int64_t) ((uint64_t) v98 + (uint64_t) v19);
    // pto: %48
    ;
    int64_t v123 = v122 < v18 ? v18 : v122;
    // pto: %49
    ;
    const int64_t v124 = 0;
    // pto: %49
    ;
    __gm__ bfloat16_t* v125 = PTOAS__GLOBAL_TENSOR_DATA(v30);
    // pto: %49
    ;
    const int64_t v126 = 1;
    // pto: %49
    ;
    const int64_t v127 = 1;
    // pto: %49
    ;
    const int64_t v128 = 1;
    // pto: %49
    ;
    int64_t v129 = v53 * v14;
    // pto: %49
    ;
    int64_t v130 = v128 * v129;
    // pto: %49
    ;
    pto::Shape<1, 1, 1, -1, 512> v131 = pto::Shape<1, 1, 1, -1, 512>(v126, v127, v128, v53, v19);
    // pto: %49
    ;
    pto::Stride<-1, -1, -1, -1, -1> v132 = pto::Stride<-1, -1, -1, -1, -1>(v127 * v130, v130, v129, v14, v15);
    // pto: %49
    ;
    GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v133 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v125 + (v124 + v56 * v14 + v123 * v15), v131, v132);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
    TLOAD(v120, v133);
    // pto: %4
    ;
    Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v134 = Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v13, v19);
    // pto: %4
    ;
    uint64_t v135 = (uint64_t) v12;
    TASSIGN(v134, v135);
    // pto: %53
    ;
    __gm__ bfloat16_t* v136 = PTOAS__GLOBAL_TENSOR_DATA(v38);
    // pto: %53
    ;
    const int64_t v137 = 0;
    // pto: %53
    ;
    const int64_t v138 = 12288;
    // pto: %53
    ;
    pto::Shape<1, 1, 1, 128, 512> v139 = pto::Shape<1, 1, 1, 128, 512>();
    // pto: %53
    ;
    pto::Stride<1572864, 1572864, 1572864, 12288, 1> v140 = pto::Stride<1572864, 1572864, 1572864, 12288, 1>();
    // pto: %53
    ;
    GlobalTensor<bfloat16_t, pto::Shape<1, 32, 8, 16, 16>, pto::Stride<65536, 2048, 256, 16, 1>, pto::Layout::NZ> v141(v2 + v69 * 12288 + (v123) * 128, pto::Shape<1, 32, 8, 16, 16>(), pto::Stride<65536, 2048, 256, 16, 1>());
    TLOAD(v134, v141);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    // pto: %weight_k_inline34580__tile_t
    ;
    Tile<TileType::Mat, bfloat16_t, 512, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v142 = Tile<TileType::Mat, bfloat16_t, 512, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v19, v13);
    // pto: %weight_k_inline34580__tile_t
    ;
    uint64_t v143 = (uint64_t) v9;
    TASSIGN(v142, v143);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
    for (int64_t v144 = v18; v144 < v19; v144 += v20) {
      // pto: %5
      ;
      Tile<TileType::Left, bfloat16_t, 128, 128, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal> v145 = Tile<TileType::Left, bfloat16_t, 128, 128, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>(v53, v13);
      // pto: %5
      ;
      uint64_t v146 = (uint64_t) v10;
      TASSIGN(v145, v146);
      wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
      uint16_t v147 = static_cast<uint16_t>(v18);
      uint16_t v148 = static_cast<uint16_t>(v144);
      TEXTRACT(v145, v99, v147, v148);
      // pto: %6
      ;
      Tile<TileType::Right, bfloat16_t, 128, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v149 = Tile<TileType::Right, bfloat16_t, 128, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v13, v13);
      // pto: %6
      ;
      uint64_t v150 = (uint64_t) v11;
      TASSIGN(v149, v150);
      uint16_t v151 = static_cast<uint16_t>(v144);
      uint16_t v152 = static_cast<uint16_t>(v18);
      TEXTRACT(v149, v142, v151, v152);
      set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
      // pto: %7
      ;
      Tile<TileType::Left, bfloat16_t, 128, 128, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal> v153 = Tile<TileType::Left, bfloat16_t, 128, 128, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>(v53, v13);
      // pto: %7
      ;
      uint64_t v154 = (uint64_t) v11;
      TASSIGN(v153, v154);
      // pto: %55
      ;
      int64_t v155 = (int64_t) ((uint64_t) v144 + (uint64_t) v13);
      wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
      uint16_t v156 = static_cast<uint16_t>(v18);
      uint16_t v157 = static_cast<uint16_t>(v155);
      TEXTRACT(v153, v99, v156, v157);
      // pto: %8
      ;
      Tile<TileType::Right, bfloat16_t, 128, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v158 = Tile<TileType::Right, bfloat16_t, 128, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v13, v13);
      // pto: %8
      ;
      uint64_t v159 = (uint64_t) v10;
      TASSIGN(v158, v159);
      uint16_t v160 = static_cast<uint16_t>(v155);
      uint16_t v161 = static_cast<uint16_t>(v18);
      TEXTRACT(v158, v142, v160, v161);
      set_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
      wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
      pipe_barrier(PIPE_M);
      TMATMUL_ACC(v78, v78, v145, v149);
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
      pipe_barrier(PIPE_M);
      wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
      TMATMUL_ACC(v78, v78, v153, v158);
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
    };
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
    // pto: %11
    ;
    Tile<TileType::Mat, bfloat16_t, 512, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v162 = Tile<TileType::Mat, bfloat16_t, 512, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v19, v13);
    // pto: %11
    ;
    uint64_t v163 = (uint64_t) v12;
    TASSIGN(v162, v163);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
    for (int64_t v164 = v18; v164 < v19; v164 += v20) {
      // pto: %12
      ;
      Tile<TileType::Left, bfloat16_t, 128, 128, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal> v165 = Tile<TileType::Left, bfloat16_t, 128, 128, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>(v53, v13);
      // pto: %12
      ;
      uint64_t v166 = (uint64_t) v10;
      TASSIGN(v165, v166);
      wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
      uint16_t v167 = static_cast<uint16_t>(v18);
      uint16_t v168 = static_cast<uint16_t>(v164);
      TEXTRACT(v165, v120, v167, v168);
      // pto: %13
      ;
      Tile<TileType::Right, bfloat16_t, 128, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v169 = Tile<TileType::Right, bfloat16_t, 128, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v13, v13);
      // pto: %13
      ;
      uint64_t v170 = (uint64_t) v11;
      TASSIGN(v169, v170);
      uint16_t v171 = static_cast<uint16_t>(v164);
      uint16_t v172 = static_cast<uint16_t>(v18);
      TEXTRACT(v169, v162, v171, v172);
      set_flag(PIPE_MTE1, PIPE_M, EVENT_ID4);
      // pto: %14
      ;
      Tile<TileType::Left, bfloat16_t, 128, 128, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal> v173 = Tile<TileType::Left, bfloat16_t, 128, 128, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>(v53, v13);
      // pto: %14
      ;
      uint64_t v174 = (uint64_t) v11;
      TASSIGN(v173, v174);
      // pto: %58
      ;
      int64_t v175 = (int64_t) ((uint64_t) v164 + (uint64_t) v13);
      wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
      uint16_t v176 = static_cast<uint16_t>(v18);
      uint16_t v177 = static_cast<uint16_t>(v175);
      TEXTRACT(v173, v120, v176, v177);
      // pto: %15
      ;
      Tile<TileType::Right, bfloat16_t, 128, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v178 = Tile<TileType::Right, bfloat16_t, 128, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v13, v13);
      // pto: %15
      ;
      uint64_t v179 = (uint64_t) v10;
      TASSIGN(v178, v179);
      uint16_t v180 = static_cast<uint16_t>(v175);
      uint16_t v181 = static_cast<uint16_t>(v18);
      TEXTRACT(v178, v162, v180, v181);
      set_flag(PIPE_MTE1, PIPE_M, EVENT_ID5);
      wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID4);
      pipe_barrier(PIPE_M);
      TMATMUL_ACC(v78, v78, v165, v169);
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
      pipe_barrier(PIPE_M);
      wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID5);
      TMATMUL_ACC(v78, v78, v173, v178);
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    };
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
  }
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
  // pto: %18
  Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v182 = Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v53, v19);
  // pto: %18
  uint64_t v183 = (uint64_t) v8;
  TASSIGN(v182, v183);
  // pto: %61
  const int64_t v184 = 0;
  // pto: %61
  __gm__ bfloat16_t* v185 = PTOAS__GLOBAL_TENSOR_DATA(v30);
  // pto: %61
  const int64_t v186 = 1;
  // pto: %61
  const int64_t v187 = 1;
  // pto: %61
  const int64_t v188 = 1;
  // pto: %61
  int64_t v189 = v53 * v14;
  // pto: %61
  int64_t v190 = v188 * v189;
  // pto: %61
  pto::Shape<1, 1, 1, -1, 512> v191 = pto::Shape<1, 1, 1, -1, 512>(v186, v187, v188, v53, v19);
  // pto: %61
  pto::Stride<-1, -1, -1, -1, -1> v192 = pto::Stride<-1, -1, -1, -1, -1>(v187 * v190, v190, v189, v14, v15);
  // pto: %61
  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v193 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v185 + (v184 + v56 * v14 + v21 * v15), v191, v192);
  wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
  TLOAD(v182, v193);
  // pto: %19
  Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v194 = Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v13, v19);
  // pto: %19
  uint64_t v195 = (uint64_t) v9;
  TASSIGN(v194, v195);
  // pto: %63
  __gm__ bfloat16_t* v196 = PTOAS__GLOBAL_TENSOR_DATA(v38);
  // pto: %63
  const int64_t v197 = 11776;
  // pto: %63
  const int64_t v198 = 12288;
  // pto: %63
  pto::Shape<1, 1, 1, 128, 512> v199 = pto::Shape<1, 1, 1, 128, 512>();
  // pto: %63
  pto::Stride<1572864, 1572864, 1572864, 12288, 1> v200 = pto::Stride<1572864, 1572864, 1572864, 12288, 1>();
  // pto: %63
    GlobalTensor<bfloat16_t, pto::Shape<1, 32, 8, 16, 16>, pto::Stride<65536, 2048, 256, 16, 1>, pto::Layout::NZ> v201(v2 + v69 * 12288 + (11776) * 128, pto::Shape<1, 32, 8, 16, 16>(), pto::Stride<65536, 2048, 256, 16, 1>());
  TLOAD(v194, v201);
  set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
  // pto: %20
  Tile<TileType::Mat, bfloat16_t, 512, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v202 = Tile<TileType::Mat, bfloat16_t, 512, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v19, v13);
  // pto: %20
  uint64_t v203 = (uint64_t) v9;
  TASSIGN(v202, v203);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  for (int64_t v204 = v18; v204 < v19; v204 += v20) {
    // pto: %21
    ;
    Tile<TileType::Left, bfloat16_t, 128, 128, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal> v205 = Tile<TileType::Left, bfloat16_t, 128, 128, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>(v53, v13);
    // pto: %21
    ;
    uint64_t v206 = (uint64_t) v10;
    TASSIGN(v205, v206);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    uint16_t v207 = static_cast<uint16_t>(v18);
    uint16_t v208 = static_cast<uint16_t>(v204);
    TEXTRACT(v205, v182, v207, v208);
    // pto: %22
    ;
    Tile<TileType::Right, bfloat16_t, 128, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v209 = Tile<TileType::Right, bfloat16_t, 128, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v13, v13);
    // pto: %22
    ;
    uint64_t v210 = (uint64_t) v11;
    TASSIGN(v209, v210);
    uint16_t v211 = static_cast<uint16_t>(v204);
    uint16_t v212 = static_cast<uint16_t>(v18);
    TEXTRACT(v209, v202, v211, v212);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID6);
    // pto: %23
    ;
    Tile<TileType::Left, bfloat16_t, 128, 128, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal> v213 = Tile<TileType::Left, bfloat16_t, 128, 128, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>(v53, v13);
    // pto: %23
    ;
    uint64_t v214 = (uint64_t) v11;
    TASSIGN(v213, v214);
    // pto: %65
    ;
    int64_t v215 = (int64_t) ((uint64_t) v204 + (uint64_t) v13);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    uint16_t v216 = static_cast<uint16_t>(v18);
    uint16_t v217 = static_cast<uint16_t>(v215);
    TEXTRACT(v213, v182, v216, v217);
    // pto: %24
    ;
    Tile<TileType::Right, bfloat16_t, 128, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v218 = Tile<TileType::Right, bfloat16_t, 128, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v13, v13);
    // pto: %24
    ;
    uint64_t v219 = (uint64_t) v10;
    TASSIGN(v218, v219);
    uint16_t v220 = static_cast<uint16_t>(v215);
    uint16_t v221 = static_cast<uint16_t>(v18);
    TEXTRACT(v218, v202, v220, v221);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID7);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID6);
    pipe_barrier(PIPE_M);
    TMATMUL_ACC(v78, v78, v205, v209);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    pipe_barrier(PIPE_M);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID7);
    TMATMUL_ACC(v78, v78, v213, v218);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  }
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
  // pto: %projection_inline34577__rv_v2
  Tile<TileType::Acc, float, 128, 128, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Normal> v222 = Tile<TileType::Acc, float, 128, 128, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Normal>(v53, v13);
  // pto: %projection_inline34577__rv_v2
  uint64_t v223 = (uint64_t) v10;
  TASSIGN(v222, v223);
  wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
  TPUSH<TPipe<0, Direction::DIR_C2V, 65536, 2, 2, true>, Tile<TileType::Acc, float, 128, 128, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Normal>, TileSplitAxis::TILE_NO_SPLIT>(v40, v222);
  wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
  wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  }
  #endif // __DAV_CUBE__
  return;
}

static __aicore__ void dspark_main_proj_aiv(__gm__ bfloat16_t* v1, __gm__ bfloat16_t* v2, __gm__ bfloat16_t* v3, __gm__ float* v4, int32_t v5, int32_t v6, int32_t v7) {
  using T = float;

  #if defined(__DAV_VEC__)
  set_mask_norm();
  set_vector_mask(-1, -1);
  const int32_t v8 = 0;
  // pto: %c131072_i64
  const int64_t v9 = 131072;
  // pto: %c128_index
  const int64_t v10 = 128;
  // pto: %c1_index
  const int64_t v11 = 1;
  // pto: %c4096_index
  const int64_t v12 = 4096;
  // pto: %c0_index
  const int64_t v13 = 0;
  // pto: %c32_index
  const int64_t v14 = 32;
  // pto: %projected_inline34566__ssa_v0_view
  const int64_t v15 = 1;
  // pto: %projected_inline34566__ssa_v0_view
  const int64_t v16 = 1;
  // pto: %projected_inline34566__ssa_v0_view
  const int64_t v17 = 1;
  // pto: %projected_inline34566__ssa_v0_view
  int64_t v18 = v10 * v12;
  // pto: %projected_inline34566__ssa_v0_view
  int64_t v19 = v17 * v18;
  // pto: %projected_inline34566__ssa_v0_view
  pto::Shape<1, 1, 1, -1, -1> v20 = pto::Shape<1, 1, 1, -1, -1>(v15, v16, v17, v10, v12);
  // pto: %projected_inline34566__ssa_v0_view
  pto::Stride<-1, -1, -1, -1, -1> v21 = pto::Stride<-1, -1, -1, -1, -1>(v16 * v19, v19, v18, v12, v11);
  // pto: %projected_inline34566__ssa_v0_view
  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v22 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v3, v20, v21);
  const int32_t v23 = 0;
  auto v24 = TPipe<0, Direction::DIR_C2V, 65536, 2, 2, true>(v4, v8, v23);
  // pto: %subblock_idx, %2
  if ((int64_t) v7 == v13) {
    // pto: %proj_idx_inline34571__ssa_v0
    ;
    int64_t v25 = (int64_t) v5;
    // pto: %3
    ;
    const int64_t v26 = 1;
    // pto: %3
    ;
    const int64_t v27 = 0;
    // pto: %3
    ;
    int64_t v28 = v25 / v14;
    // pto: %3
    ;
    bool v29 = v25 < v27;
    // pto: %3
    ;
    bool v30 = v14 < v27;
    // pto: %3
    ;
    bool v31 = v29 == v30;
    // pto: %3
    ;
    int64_t v32 = v25 % v14 != v27 && v29 != v30 ? v28 - v26 : v28;
    // pto: %4
    ;
    int64_t v33 = (int64_t) ((uint64_t) v32 * (uint64_t) v10);
    // pto: %5
    ;
    int64_t v34 = v25 % v14;
    // pto: %6, %7, %8
    ;
    int64_t v35 = v34 < v13 ? (int64_t) ((uint64_t) v34 + (uint64_t) v14) : v34;
    // pto: %9
    ;
    int64_t v36 = (int64_t) ((uint64_t) v35 * (uint64_t) v10);
    // pto: %10
    ;
    int64_t v37 = (int64_t) ((uint64_t) v10 - (uint64_t) v33);
    // pto: %projection_inline34577__rv_v2_Vec
    ;
    const int32_t v38 = 128;
    // pto: %projection_inline34577__rv_v2_Vec
    ;
    const int32_t v39 = 128;
    // pto: %projection_inline34577__rv_v2_Vec
    ;
    Tile<TileType::Vec, float, 128, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v40 = Tile<TileType::Vec, float, 128, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v38, v39);
    v40.SetValidShape(v37, v10);
    TPOP<TPipe<0, Direction::DIR_C2V, 65536, 2, 2, true>, Tile<TileType::Vec, float, 128, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, TileSplitAxis::TILE_NO_SPLIT>(v24, v40);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    // pto: %projection_bf16_inline34581__tile
    ;
    Tile<TileType::Vec, bfloat16_t, 128, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v41 = Tile<TileType::Vec, bfloat16_t, 128, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v37, v10);
    // pto: %projection_bf16_inline34581__tile
    ;
    uint64_t v42 = (uint64_t) v9;
    TASSIGN(v41, v42);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    RoundMode v43 = RoundMode::CAST_RINT;
    SaturationMode v44 = SaturationMode::OFF;
    TCVT(v41, v40, v43, v44);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    TFREE<TPipe<0, Direction::DIR_C2V, 65536, 2, 2, true>, TileSplitAxis::TILE_NO_SPLIT>(v24);
    v41.SetValidShape(v37, v10);
    // pto: %11
    ;
    int64_t v45 = v33 < v13 ? v13 : v33;
    // pto: %12
    ;
    int64_t v46 = v36 < v13 ? v13 : v36;
    // pto: %projected_inline34566__ssa_v0_pview
    ;
    const int64_t v47 = 0;
    // pto: %projected_inline34566__ssa_v0_pview
    ;
    __gm__ bfloat16_t* v48 = PTOAS__GLOBAL_TENSOR_DATA(v22);
    // pto: %projected_inline34566__ssa_v0_pview
    ;
    const int64_t v49 = 1;
    // pto: %projected_inline34566__ssa_v0_pview
    ;
    const int64_t v50 = 1;
    // pto: %projected_inline34566__ssa_v0_pview
    ;
    const int64_t v51 = 1;
    // pto: %projected_inline34566__ssa_v0_pview
    ;
    int64_t v52 = v37 * v12;
    // pto: %projected_inline34566__ssa_v0_pview
    ;
    int64_t v53 = v51 * v52;
    // pto: %projected_inline34566__ssa_v0_pview
    ;
    pto::Shape<1, 1, 1, -1, 128> v54 = pto::Shape<1, 1, 1, -1, 128>(v49, v50, v51, v37, v10);
    // pto: %projected_inline34566__ssa_v0_pview
    ;
    pto::Stride<-1, -1, -1, -1, -1> v55 = pto::Stride<-1, -1, -1, -1, -1>(v50 * v53, v53, v52, v12, v11);
    // pto: %projected_inline34566__ssa_v0_pview
    ;
    GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, 128>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v56 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, 128>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v48 + (v47 + v45 * v12 + v46 * v11), v54, v55);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    TSTORE(v56, v41);
  } else {
    // pto: %14
    ;
    const int32_t v57 = 128;
    // pto: %14
    ;
    const int32_t v58 = 128;
    // pto: %14
    ;
    Tile<TileType::Vec, float, 128, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v59 = Tile<TileType::Vec, float, 128, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v57, v58);
    v59.SetValidShape(v13, v13);
    TPOP<TPipe<0, Direction::DIR_C2V, 65536, 2, 2, true>, Tile<TileType::Vec, float, 128, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, TileSplitAxis::TILE_NO_SPLIT>(v24, v59);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    // pto: %0
    ;
    Tile<TileType::Vec, bfloat16_t, 128, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v60 = Tile<TileType::Vec, bfloat16_t, 128, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v13, v13);
    // pto: %0
    ;
    uint64_t v61 = (uint64_t) v9;
    TASSIGN(v60, v61);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    RoundMode v62 = RoundMode::CAST_RINT;
    SaturationMode v63 = SaturationMode::OFF;
    TCVT(v60, v59, v62, v63);
    TFREE<TPipe<0, Direction::DIR_C2V, 65536, 2, 2, true>, TileSplitAxis::TILE_NO_SPLIT>(v24);
    v60.SetValidShape(v13, v13);
  }
  #endif // __DAV_VEC__

  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}
// --- Kernel entry point ---
extern "C" __aicore__ __attribute__((always_inline)) void kernel_entry(__gm__ int64_t* args)
{
#if !defined(__CPU_SIM) && !defined(__COSTMODEL)
    // Reset AI Core atomic mode inherited from a prior kernel.
    set_atomic_none();
#endif

#if defined(__DAV_CUBE__) && !defined(__CPU_SIM) && !defined(__COSTMODEL)
    // Start cube tasks in FP32 mode, independent of a prior task's HF32 setting.
    set_ctrl(sbitset0(get_ctrl(), pto::MAD_MODE_BIT));
#endif

    // Read logical SPMD block identity from runtime dispatch payload
    int32_t __pypto_spmd_block_idx = get_block_idx(args);
    int32_t __pypto_spmd_block_num = get_block_num(args);

    // Unpack tensor: ordered_target_hidden_inline34568__phi_v3
    __gm__ Tensor* ordered_target_hidden_inline34568__phi_v3_tensor = reinterpret_cast<__gm__ Tensor*>(args[1]);
    __gm__ bfloat16_t* ordered_target_hidden_inline34568__phi_v3 = reinterpret_cast<__gm__ bfloat16_t*>(ordered_target_hidden_inline34568__phi_v3_tensor->buffer.addr) + ordered_target_hidden_inline34568__phi_v3_tensor->start_offset;

    // Unpack tensor: d_main_proj_weight__ssa_v0
    __gm__ Tensor* d_main_proj_weight__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[2]);
    __gm__ bfloat16_t* d_main_proj_weight__ssa_v0 = reinterpret_cast<__gm__ bfloat16_t*>(d_main_proj_weight__ssa_v0_tensor->buffer.addr) + d_main_proj_weight__ssa_v0_tensor->start_offset;

    // Unpack tensor: projected_inline34566__ssa_v0
    __gm__ Tensor* projected_inline34566__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[0]);
    __gm__ bfloat16_t* projected_inline34566__ssa_v0 = reinterpret_cast<__gm__ bfloat16_t*>(projected_inline34566__ssa_v0_tensor->buffer.addr) + projected_inline34566__ssa_v0_tensor->start_offset;

    // Unpack tensor: __gm_pipe_buffer
    __gm__ Tensor* __gm_pipe_buffer_tensor = reinterpret_cast<__gm__ Tensor*>(args[3]);
    // SPMD: shard GM pipe workspace by logical block_idx to avoid overlap.
    int64_t __pypto_gm_block_num = static_cast<int64_t>(__pypto_spmd_block_num);
    if (__pypto_gm_block_num <= 0) __pypto_gm_block_num = 1;
    int64_t __pypto_gm_total_elems = static_cast<int64_t>(__gm_pipe_buffer_tensor->shapes[0]);
    int64_t __pypto_gm_elems_per_block = __pypto_gm_total_elems / __pypto_gm_block_num;
    int64_t __pypto_gm_block_offset = static_cast<int64_t>(__pypto_spmd_block_idx) * __pypto_gm_elems_per_block;
    __gm__ float* __gm_pipe_buffer = reinterpret_cast<__gm__ float*>(__gm_pipe_buffer_tensor->buffer.addr) + __gm_pipe_buffer_tensor->start_offset + __pypto_gm_block_offset;

    // Forward to ptoas-generated function
    dspark_main_proj_aic(ordered_target_hidden_inline34568__phi_v3, d_main_proj_weight__ssa_v0,
                         projected_inline34566__ssa_v0, __gm_pipe_buffer,
                         __pypto_spmd_block_idx, __pypto_spmd_block_num);
}

#endif // LOWLAT_UNIT_main_projection_nz

#if defined(LOWLAT_UNIT_markov_aic)

//
#include <cstdint>

#ifndef __gm__
#define __gm__
#endif

#ifndef __aicore__
#if defined(__CPU_SIM)
#define __aicore__
#else
#define __aicore__ [aicore]
#endif
#endif

#include <pto/pto-inst.hpp>
#include "tensor.h"

#include "intrinsic.h"


using namespace pto;


// --- ptoas-generated code ---

template <typename Tensor>
static __aicore__ inline auto PTOAS__GLOBAL_TENSOR_DATA(Tensor &tensor)
    -> decltype(tensor.data()) {
  return tensor.data();
}


enum class PTOAutoSyncTailMode : int {
  kBarrierAll = 0,
  kSetWaitMte3ToSEvent0 = 1,
};

static __aicore__ inline void ptoas_auto_sync_tail(
    PTOAutoSyncTailMode mode = PTOAutoSyncTailMode::kBarrierAll) {
  switch (mode) {
  case PTOAutoSyncTailMode::kSetWaitMte3ToSEvent0:
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    break;
  case PTOAutoSyncTailMode::kBarrierAll:
  default:
    pipe_barrier(PIPE_ALL);
    break;
  }
}

template <typename Ptr>
static __aicore__ inline void PTOAS__DCCI_SINGLE_CACHE_LINE(Ptr ptr) {
  dcci((__gm__ void*)ptr, cache_line_t::SINGLE_CACHE_LINE);
}

template <bool full_grid>
static __aicore__ void markov_shard_bias_argmax_aic(__gm__ bfloat16_t* v1, __gm__ bfloat16_t* v2, __gm__ float* v3, __gm__ float* v4, __gm__ float* v5, int32_t v6, int64_t v7, int32_t v8, int64_t v9, int32_t v10, int32_t v11) {
  using T = float;

  #if defined(__DAV_CUBE__)
  const int32_t v12 = 0;
  // pto: %c0_i64
  const int64_t v13 = 0;
  // pto: %c8192_i64
  const int64_t v14 = 8192;
  // pto: %c2048_i64
  const int64_t v15 = 2048;
  // pto: %c32768_i64
  const int64_t v16 = 32768;
  // pto: %c1_index
  const int64_t v17 = 1;
  // pto: %c256_index
  const int64_t v18 = 256;
  // pto: %c16384_index
  const int64_t v19 = 16384;
  // pto: %c64_index
  const int64_t v20 = 64;
  // pto: %c16_index
  const int64_t v21 = 16;
  // pto: %c0_index
  const int64_t v22 = 0;
  // pto: %c128_index
  const int64_t v24 = 128;
  // pto: %embedding_inline36017__ssa_v0_view
  const int64_t v25 = 1;
  // pto: %embedding_inline36017__ssa_v0_view
  const int64_t v26 = 1;
  // pto: %embedding_inline36017__ssa_v0_view
  const int64_t v27 = 1;
  // pto: %embedding_inline36017__ssa_v0_view
  int64_t v28 = v17 * v18;
  // pto: %embedding_inline36017__ssa_v0_view
  int64_t v29 = v27 * v28;
  // pto: %embedding_inline36017__ssa_v0_view
  pto::Shape<1, 1, 1, -1, -1> v30 = pto::Shape<1, 1, 1, -1, -1>(v25, v26, v27, v17, v18);
  // pto: %embedding_inline36017__ssa_v0_view
  pto::Stride<-1, -1, -1, -1, -1> v31 = pto::Stride<-1, -1, -1, -1, -1>(v26 * v29, v29, v28, v18, v17);
  // pto: %embedding_inline36017__ssa_v0_view
  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v32 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v30, v31);
  // pto: %m_markov_w2__ssa_v0_view
  const int64_t v33 = 1;
  // pto: %m_markov_w2__ssa_v0_view
  const int64_t v34 = 1;
  // pto: %m_markov_w2__ssa_v0_view
  const int64_t v35 = 1;
  // pto: %m_markov_w2__ssa_v0_view
  int64_t v36 = v19 * v18;
  // pto: %m_markov_w2__ssa_v0_view
  int64_t v37 = v35 * v36;
  // pto: %m_markov_w2__ssa_v0_view
  pto::Shape<1, 1, 1, -1, -1> v38 = pto::Shape<1, 1, 1, -1, -1>(v33, v34, v35, v19, v18);
  // pto: %m_markov_w2__ssa_v0_view
  pto::Stride<-1, -1, -1, -1, -1> v39 = pto::Stride<-1, -1, -1, -1, -1>(v34 * v37, v37, v36, v18, v17);
  // pto: %m_markov_w2__ssa_v0_view
  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v40 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v38, v39);
  const int32_t v41 = 0;
  auto v42 = TPipe<0, Direction::DIR_C2V, 16384, 2, 2, false>(v5, v12, v41);
  // pto: %part_inline36021__ssa_v0
  // pto: %embed_inline36022__tile
  Tile<TileType::Mat, bfloat16_t, 16, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v43 = Tile<TileType::Mat, bfloat16_t, 16, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v17, v18);
  // pto: %embed_inline36022__tile
  uint64_t v44 = (uint64_t) v13;
  TASSIGN(v43, v44);
  // pto: %embedding_inline36017__ssa_v0_pview
  __gm__ bfloat16_t* v45 = PTOAS__GLOBAL_TENSOR_DATA(v32);
  // pto: %embedding_inline36017__ssa_v0_pview
  pto::Shape<1, 1, 1, 1, 256> v46 = pto::Shape<1, 1, 1, 1, 256>();
  // pto: %embedding_inline36017__ssa_v0_pview
  pto::Stride<256, 256, 256, 256, 1> v47 = pto::Stride<256, 256, 256, 256, 1>();
  // pto: %embedding_inline36017__ssa_v0_pview
  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 256>, pto::Stride<256, 256, 256, 256, 1>, pto::Layout::ND> v48 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 256>, pto::Stride<256, 256, 256, 256, 1>, pto::Layout::ND>(v45, v46, v47);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  TLOAD(v43, v48);
  set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
  // pto: %active_inline36011__phi_v2_idx
  wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
  // Three weight tiles fit in L1 alongside the embedding. If a reduced grid
  // assigns more chunks per block, reload one tile at a time on every step.
  const int64_t stride = full_grid ? 24 : v11;
  const bool retain_weights = full_grid || v6 <= 3 * v11;
  uint64_t weight_slot = 0;
  for (int64_t v49 = (int64_t) v10; v49 < ((int64_t) v6); v49 += stride, ++weight_slot) {
    // pto: %3
    ;
    int64_t v50 = (int64_t) ((uint64_t) v49 * (uint64_t) v18);
    // pto: %weight_inline36025__tile
    ;
    Tile<TileType::Mat, bfloat16_t, 256, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v51 = Tile<TileType::Mat, bfloat16_t, 256, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v18, v18);
    // pto: %weight_inline36025__tile
    ;
    uint64_t weight_offset = retain_weights ? weight_slot * 131072 : 0;
    if constexpr (full_grid) {
      weight_offset = static_cast<uint64_t>((v49 - v10) / 24) * 131072;
    }
    uint64_t v52 = v14 + weight_offset;
    TASSIGN(v51, v52);
    // pto: %4
    ;
    int64_t v53 = v50 < v22 ? v22 : v50;
    // pto: %m_markov_w2__ssa_v0_pview
    ;
    __gm__ bfloat16_t* v54 = PTOAS__GLOBAL_TENSOR_DATA(v40);
    // pto: %m_markov_w2__ssa_v0_pview
    ;
    const int64_t v55 = 0;
    // pto: %m_markov_w2__ssa_v0_pview
    ;
    const int64_t v56 = 256;
    // pto: %m_markov_w2__ssa_v0_pview
    ;
    pto::Shape<1, 1, 1, 256, 256> v57 = pto::Shape<1, 1, 1, 256, 256>();
    // pto: %m_markov_w2__ssa_v0_pview
    ;
    pto::Stride<65536, 65536, 65536, 256, 1> v58 = pto::Stride<65536, 65536, 65536, 256, 1>();
    // pto: %m_markov_w2__ssa_v0_pview
    ;
    GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 256, 256>, pto::Stride<65536, 65536, 65536, 256, 1>, pto::Layout::ND> v59 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 256, 256>, pto::Stride<65536, 65536, 65536, 256, 1>, pto::Layout::ND>(v54 + (v55 + v53 * v56), v57, v58);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    __gm__ bfloat16_t* v60 = PTOAS__GLOBAL_TENSOR_DATA(v59);
    __gm__ uint8_t* v61 = reinterpret_cast<__gm__ uint8_t*>(v60);
    __gm__ bfloat16_t* v62 = (__gm__ bfloat16_t*) (v61 + v9);
    GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 256, 256>, pto::Stride<65536, 65536, 65536, 256, 1>, pto::Layout::ND> v63(nullptr);
    v63 = v59;
    TASSIGN(v63, v62);
    if (v7 == 0 || !retain_weights) TLOAD(v51, v63);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
    // pto: %weight_inline36025__tile_t
    ;
    Tile<TileType::Mat, bfloat16_t, 256, 256, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v64 = Tile<TileType::Mat, bfloat16_t, 256, 256, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v18, v18);
    // pto: %weight_inline36025__tile_t
    ;
    uint64_t v65 = v52;
    TASSIGN(v64, v65);
    // pto: %bias_inline36026__tile_l0_init_storage
    ;
    Tile<TileType::Acc, float, 16, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Normal> v66 = Tile<TileType::Acc, float, 16, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Normal>(v21, v18);
    // pto: %bias_inline36026__tile_l0_init_storage
    ;
    uint64_t v67 = (uint64_t) v13;
    TASSIGN(v66, v67);
    v66.SetValidShape(v17, v18);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    for (int64_t v68 = v22; v68 < v18; v68 += v24) {
      // pto: %bias_inline36026__tile_l0_a
      ;
      Tile<TileType::Left, bfloat16_t, 16, 64, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal> v69 = Tile<TileType::Left, bfloat16_t, 16, 64, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>(v17, v20);
      // pto: %bias_inline36026__tile_l0_a
      ;
      uint64_t v70 = (uint64_t) v15;
      TASSIGN(v69, v70);
      wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
      pipe_barrier(PIPE_MTE1);
      uint16_t v71 = static_cast<uint16_t>(v22);
      uint16_t v72 = static_cast<uint16_t>(v68);
      TEXTRACT(v69, v43, v71, v72);
      // pto: %bias_inline36026__tile_l0_b
      ;
      Tile<TileType::Right, bfloat16_t, 64, 256, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v73 = Tile<TileType::Right, bfloat16_t, 64, 256, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v20, v18);
      // pto: %bias_inline36026__tile_l0_b
      ;
      uint64_t v74 = (uint64_t) v16;
      TASSIGN(v73, v74);
      uint16_t v75 = static_cast<uint16_t>(v68);
      uint16_t v76 = static_cast<uint16_t>(v22);
      TEXTRACT(v73, v64, v75, v76);
      set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
      // pto: %0
      ;
      Tile<TileType::Left, bfloat16_t, 16, 64, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal> v77 = Tile<TileType::Left, bfloat16_t, 16, 64, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>(v17, v20);
      // pto: %0
      ;
      uint64_t v78 = (uint64_t) v13;
      TASSIGN(v77, v78);
      // pto: %5
      ;
      int64_t v79 = (int64_t) ((uint64_t) v68 + (uint64_t) v20);
      wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
      uint16_t v80 = static_cast<uint16_t>(v22);
      uint16_t v81 = static_cast<uint16_t>(v79);
      TEXTRACT(v77, v43, v80, v81);
      // pto: %1
      ;
      Tile<TileType::Right, bfloat16_t, 64, 256, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v82 = Tile<TileType::Right, bfloat16_t, 64, 256, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v20, v18);
      // pto: %1
      ;
      uint64_t v83 = (uint64_t) v13;
      TASSIGN(v82, v83);
      uint16_t v84 = static_cast<uint16_t>(v79);
      uint16_t v85 = static_cast<uint16_t>(v22);
      TEXTRACT(v82, v64, v84, v85);
      set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
      // pto: %7
      ;
      wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
      if (v68 == v22) {
        pipe_barrier(PIPE_M);
        TMATMUL(v66, v69, v73);
      } else {
        pipe_barrier(PIPE_M);
        TMATMUL_ACC(v66, v66, v69, v73);
      };
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
      pipe_barrier(PIPE_M);
      wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
      TMATMUL_ACC(v66, v66, v77, v82);
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    };
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    TPUSH<TPipe<0, Direction::DIR_C2V, 16384, 2, 2, false>, Tile<TileType::Acc, float, 16, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Normal>, TileSplitAxis::TILE_UP_DOWN_ODD>(v42, v66);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
  }
  wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  #endif // __DAV_CUBE__

  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}

static __aicore__ void markov_shard_bias_argmax_aiv(__gm__ bfloat16_t* v1, __gm__ bfloat16_t* v2, __gm__ float* v3, __gm__ float* v4, __gm__ float* v5, int32_t v6, int64_t v7, int32_t v8, int32_t v9, int32_t v10, int32_t v11) {
  using T = float;

  #if defined(__DAV_VEC__)
  set_mask_norm();
  set_vector_mask(-1, -1);
  const int32_t v12 = 0;
  // pto: %c41984_i64
  const int64_t v13 = 41984;
  // pto: %c32768_i64
  const int64_t v14 = 32768;
  // pto: %c40960_i64
  const int64_t v15 = 40960;
  // pto: %c1_index
  const int64_t v16 = 1;
  // pto: %c256_index
  const int64_t v17 = 256;
  // pto: %c16384_index
  const int64_t v18 = 16384;
  // pto: %c5_index
  const int64_t v19 = 5;
  // pto: %c16_index
  const int64_t v20 = 16;
  // pto: %c8_index
  const int64_t v22 = 8;
  // pto: %c0_index
  const int64_t v23 = 0;
  // pto: %cst_13
  const float v24 = -3.40282306E+38f;
  // pto: %local_m8_logits_inline35999__rv_v2_view
  const int64_t v25 = 1;
  // pto: %local_m8_logits_inline35999__rv_v2_view
  const int64_t v26 = 1;
  // pto: %local_m8_logits_inline35999__rv_v2_view
  const int64_t v27 = 1;
  // pto: %local_m8_logits_inline35999__rv_v2_view
  int64_t v28 = v19 * v18;
  // pto: %local_m8_logits_inline35999__rv_v2_view
  int64_t v29 = v27 * v28;
  // pto: %local_m8_logits_inline35999__rv_v2_view
  pto::Shape<1, 1, 1, -1, -1> v30 = pto::Shape<1, 1, 1, -1, -1>(v25, v26, v27, v19, v18);
  // pto: %local_m8_logits_inline35999__rv_v2_view
  pto::Stride<-1, -1, -1, -1, -1> v31 = pto::Stride<-1, -1, -1, -1, -1>(v26 * v29, v29, v28, v18, v16);
  // pto: %local_m8_logits_inline35999__rv_v2_view
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v32 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v3, v30, v31);
  const int32_t v33 = 0;
  auto v34 = TPipe<0, Direction::DIR_C2V, 16384, 2, 2, false>(v5, v12, v33);
  // pto: %part_inline36021__ssa_v0
  // pto: %active_inline36011__phi_v2_idx
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  for (int64_t v35 = (int64_t) v9; v35 < ((int64_t) v6); v35 += v10) {
    // pto: %2
    ;
    int64_t v36 = (int64_t) ((uint64_t) v35 * (uint64_t) v17);
    // pto: %lane_inline36027__ssa_v0
    ;
    int64_t v37 = (int64_t) v11;
    // pto: %3
    ;
    int64_t v38 = (int64_t) ((uint64_t) v37 * (uint64_t) v22);
    // pto: %4
    ;
    int64_t v39 = (int64_t) ((uint64_t) v16 - (uint64_t) v38);
    // pto: %5
    ;
    int64_t v40 = v39 < v23 ? v23 : v39;
    // pto: %bias_tile_inline36028__tile
    ;
    const int32_t v41 = 8;
    // pto: %bias_tile_inline36028__tile
    ;
    const int32_t v42 = 256;
    // pto: %bias_tile_inline36028__tile
    ;
    Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v43 = Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v41, v42);
    v43.SetValidShape(v40, v17);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    pipe_barrier(PIPE_MTE2);
    TPOP<TPipe<0, Direction::DIR_C2V, 16384, 2, 2, false>, Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, TileSplitAxis::TILE_UP_DOWN_ODD>(v34, v43);
    // pto: %6
    ;
    if (v37 == v23) {
      // pto: %slice_view
      ;
      __ubuf__ float* v44 = v43.data();
      // pto: %slice_view
      ;
      int64_t v45 = reinterpret_cast<int64_t>(v44);
      // pto: %slice_view
      ;
      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, 1, 256, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v46;
      // pto: %slice_view
      ;
      uint64_t v47 = (uint64_t) v45;
      TASSIGN(v46, v47);
      // pto: %base_row_inline36030__tile
      ;
      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v48 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v16, v17);
      // pto: %base_row_inline36030__tile
      ;
      uint64_t v49 = (uint64_t) v13;
      TASSIGN(v48, v49);
      // pto: %9
      ;
      int64_t v50 = v7 < v23 ? v23 : v7;
      // pto: %10
      ;
      int64_t v51 = v36 < v23 ? v23 : v36;
      // pto: %local_m8_logits_inline35999__rv_v2_pview
      ;
      __gm__ float* v52 = PTOAS__GLOBAL_TENSOR_DATA(v32);
      // pto: %local_m8_logits_inline35999__rv_v2_pview
      ;
      const int64_t v53 = 0;
      // pto: %local_m8_logits_inline35999__rv_v2_pview
      ;
      const int64_t v54 = 16384;
      // pto: %local_m8_logits_inline35999__rv_v2_pview
      ;
      pto::Shape<1, 1, 1, 1, 256> v55 = pto::Shape<1, 1, 1, 1, 256>();
      // pto: %local_m8_logits_inline35999__rv_v2_pview
      ;
      pto::Stride<16384, 16384, 16384, 16384, 1> v56 = pto::Stride<16384, 16384, 16384, 16384, 1>();
      // pto: %local_m8_logits_inline35999__rv_v2_pview
      ;
      GlobalTensor<float, pto::Shape<1, 1, 1, 1, 256>, pto::Stride<16384, 16384, 16384, 16384, 1>, pto::Layout::ND> v57 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 256>, pto::Stride<16384, 16384, 16384, 16384, 1>, pto::Layout::ND>(v52 + (v53 + v50 * v54 + v51), v55, v56);
      TLOAD(v48, v57);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
      // pto: %values_inline36031__tile
      ;
      Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v58 = Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v22, v17);
      // pto: %values_inline36031__tile
      ;
      uint64_t v59 = (uint64_t) v14;
      TASSIGN(v58, v59);
      wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
      TEXPANDS(v58, v24);
      // pto: %t__tile
      ;
      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v60 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v16, v17);
      // pto: %t__tile
      ;
      uint64_t v61 = (uint64_t) v15;
      TASSIGN(v60, v61);
      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
      TADD(v60, v48, v46);
      pipe_barrier(PIPE_V);
      uint16_t v62 = static_cast<uint16_t>(v23);
      uint16_t v63 = static_cast<uint16_t>(v23);
      TINSERT(v58, v60, v62, v63);
      // pto: %tmp_tile
      ;
      Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v64 = Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v22, v17);
      // pto: %tmp_tile
      ;
      uint64_t v65 = (uint64_t) v13;
      TASSIGN(v64, v65);
      // pto: %1
      ;
      Tile<TileType::Vec, int32_t, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v66 = Tile<TileType::Vec, int32_t, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v22, v16);
      // pto: %1
      ;
      uint64_t v67 = (uint64_t) v15;
      TASSIGN(v66, v67);
      pipe_barrier(PIPE_V);
      TROWARGMAX(v66, v58, v64);
      set_flag(PIPE_V, PIPE_S, EVENT_ID0);
      wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
      // pto: %11
      ;
      int32_t v68 = v66.GetValue(v23);
      // pto: %12
      ;
      int64_t v69 = (int64_t) v68;
      // pto: %value_inline36033__tile
      ;
      float v70 = v58.GetValue(v69);
      set_flag(PIPE_S, PIPE_V, EVENT_ID0);
      // pto: %13
      ;
      int64_t v71 = (int64_t) ((uint64_t) v35 * (uint64_t) v20);
      (v4)[v71] = v70;
      // pto: %15
      ;
      int64_t v72 = (int64_t) ((uint64_t) v36 + (uint64_t) v69);
      // pto: %17, %16
      ;
      int32_t v73 = (int32_t) ((uint32_t) v8 + (uint32_t) ((int32_t) v72));
      // pto: %18
      ;
      float v74 = (float) v73;
      // pto: %20
      ;
      int64_t v75 = (int64_t) ((uint64_t) v71 + (uint64_t) v16);
      (v4)[v75] = v74;
    };
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    TFREE<TPipe<0, Direction::DIR_C2V, 16384, 2, 2, false>, TileSplitAxis::TILE_UP_DOWN_ODD>(v34);
  }
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
  dsb((mem_dsb_t)0);
  #endif // __DAV_VEC__

  pipe_barrier(PIPE_ALL);
  dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
  dsb((mem_dsb_t)0);
  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}
template<typename T>
static __aicore__ inline __gm__ T* mbuf(__gm__ int64_t* args, int i) {
    auto* t=reinterpret_cast<__gm__ Tensor*>(args[i]);
    return reinterpret_cast<__gm__ T*>(t->buffer.addr)+t->start_offset;
}

template <bool full_grid>
static __aicore__ inline void run_markov_cube(__gm__ int64_t* args, int block, int blocks) {
    const int active=static_cast<int32_t>(args[10]);
    const int shard=static_cast<int32_t>(args[11]);
    auto * embedding=mbuf<bfloat16_t>(args,0);
    auto * winners=mbuf<float>(args,3);
    auto * fifo=mbuf<float>(args,4)+block*8192;
    for (int step=0;step<5;++step) {
        markov_shard_bias_argmax_aic<full_grid>(embedding+256*step,mbuf<bfloat16_t>(args,1),
            mbuf<float>(args,2),winners,fifo,active, step, shard, get_l2_cache_offset(args), block, blocks);
        SYNCALL<SyncCoreType::Mix>();

        if (step<4) {
            SYNCALL<SyncCoreType::Mix>();
        }
    }
}

extern "C" __aicore__ __attribute__((always_inline)) void kernel_entry(__gm__ int64_t* args) {
    set_atomic_none();
#if defined(__DAV_CUBE__)
    set_ctrl(sbitset0(get_ctrl(), pto::MAD_MODE_BIT));
#endif
    const int block = get_block_idx(args);
    const int blocks = get_block_num(args);
    // Keep the full-grid stride and L1 weight reuse compile-time constant.
    if (blocks == 24) {
        run_markov_cube<true>(args, block, blocks);
    } else {
        run_markov_cube<false>(args, block, blocks);
    }
}

#endif // LOWLAT_UNIT_markov_aic

#if defined(LOWLAT_UNIT_markov_aiv)

//
#include <cstdint>

#ifndef __gm__
#define __gm__
#endif

#ifndef __aicore__
#if defined(__CPU_SIM)
#define __aicore__
#else
#define __aicore__ [aicore]
#endif
#endif

#include <pto/pto-inst.hpp>
#include "tensor.h"

#include "intrinsic.h"


using namespace pto;


#if defined(__CPU_SIM) || defined(__COSTMODEL)
#define PYPTO_SPLIT_RUNTIME_LANE_ARG(subblock_id)
#else
#define PYPTO_SPLIT_RUNTIME_LANE_ARG(subblock_id) , subblock_id
#endif

// --- ptoas-generated code ---

template <typename Tensor>
static __aicore__ inline auto PTOAS__GLOBAL_TENSOR_DATA(Tensor &tensor)
    -> decltype(tensor.data()) {
  return tensor.data();
}


enum class PTOAutoSyncTailMode : int {
  kBarrierAll = 0,
  kSetWaitMte3ToSEvent0 = 1,
};

static __aicore__ inline void ptoas_auto_sync_tail(
    PTOAutoSyncTailMode mode = PTOAutoSyncTailMode::kBarrierAll) {
  switch (mode) {
  case PTOAutoSyncTailMode::kSetWaitMte3ToSEvent0:
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    break;
  case PTOAutoSyncTailMode::kBarrierAll:
  default:
    pipe_barrier(PIPE_ALL);
    break;
  }
}

template <typename Ptr>
static __aicore__ inline void PTOAS__DCCI_SINGLE_CACHE_LINE(Ptr ptr) {
  dcci((__gm__ void*)ptr, cache_line_t::SINGLE_CACHE_LINE);
}

static __aicore__ void markov_shard_bias_argmax_aic(__gm__ bfloat16_t* v1, __gm__ bfloat16_t* v2, __gm__ float* v3, __gm__ float* v4, __gm__ float* v5, int32_t v6, int64_t v7, int32_t v8, int64_t v9, int32_t v10, int32_t v11) {
  using T = float;

  #if defined(__DAV_CUBE__)
  const int32_t v12 = 0;
  // pto: %c0_i64
  const int64_t v13 = 0;
  // pto: %c8192_i64
  const int64_t v14 = 8192;
  // pto: %c2048_i64
  const int64_t v15 = 2048;
  // pto: %c32768_i64
  const int64_t v16 = 32768;
  // pto: %c1_index
  const int64_t v17 = 1;
  // pto: %c256_index
  const int64_t v18 = 256;
  // pto: %c16384_index
  const int64_t v19 = 16384;
  // pto: %c64_index
  const int64_t v20 = 64;
  // pto: %c16_index
  const int64_t v21 = 16;
  // pto: %c0_index
  const int64_t v22 = 0;
  // pto: %c128_index
  const int64_t v24 = 128;
  // pto: %embedding_inline36017__ssa_v0_view
  const int64_t v25 = 1;
  // pto: %embedding_inline36017__ssa_v0_view
  const int64_t v26 = 1;
  // pto: %embedding_inline36017__ssa_v0_view
  const int64_t v27 = 1;
  // pto: %embedding_inline36017__ssa_v0_view
  int64_t v28 = v17 * v18;
  // pto: %embedding_inline36017__ssa_v0_view
  int64_t v29 = v27 * v28;
  // pto: %embedding_inline36017__ssa_v0_view
  pto::Shape<1, 1, 1, -1, -1> v30 = pto::Shape<1, 1, 1, -1, -1>(v25, v26, v27, v17, v18);
  // pto: %embedding_inline36017__ssa_v0_view
  pto::Stride<-1, -1, -1, -1, -1> v31 = pto::Stride<-1, -1, -1, -1, -1>(v26 * v29, v29, v28, v18, v17);
  // pto: %embedding_inline36017__ssa_v0_view
  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v32 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v30, v31);
  // pto: %m_markov_w2__ssa_v0_view
  const int64_t v33 = 1;
  // pto: %m_markov_w2__ssa_v0_view
  const int64_t v34 = 1;
  // pto: %m_markov_w2__ssa_v0_view
  const int64_t v35 = 1;
  // pto: %m_markov_w2__ssa_v0_view
  int64_t v36 = v19 * v18;
  // pto: %m_markov_w2__ssa_v0_view
  int64_t v37 = v35 * v36;
  // pto: %m_markov_w2__ssa_v0_view
  pto::Shape<1, 1, 1, -1, -1> v38 = pto::Shape<1, 1, 1, -1, -1>(v33, v34, v35, v19, v18);
  // pto: %m_markov_w2__ssa_v0_view
  pto::Stride<-1, -1, -1, -1, -1> v39 = pto::Stride<-1, -1, -1, -1, -1>(v34 * v37, v37, v36, v18, v17);
  // pto: %m_markov_w2__ssa_v0_view
  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v40 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v38, v39);
  const int32_t v41 = 0;
  auto v42 = TPipe<0, Direction::DIR_C2V, 16384, 2, 2, false>(v5, v12, v41);
  // pto: %part_inline36021__ssa_v0
  // pto: %embed_inline36022__tile
  Tile<TileType::Mat, bfloat16_t, 16, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v43 = Tile<TileType::Mat, bfloat16_t, 16, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v17, v18);
  // pto: %embed_inline36022__tile
  uint64_t v44 = (uint64_t) v13;
  TASSIGN(v43, v44);
  // pto: %embedding_inline36017__ssa_v0_pview
  __gm__ bfloat16_t* v45 = PTOAS__GLOBAL_TENSOR_DATA(v32);
  // pto: %embedding_inline36017__ssa_v0_pview
  pto::Shape<1, 1, 1, 1, 256> v46 = pto::Shape<1, 1, 1, 1, 256>();
  // pto: %embedding_inline36017__ssa_v0_pview
  pto::Stride<256, 256, 256, 256, 1> v47 = pto::Stride<256, 256, 256, 256, 1>();
  // pto: %embedding_inline36017__ssa_v0_pview
  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 256>, pto::Stride<256, 256, 256, 256, 1>, pto::Layout::ND> v48 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 256>, pto::Stride<256, 256, 256, 256, 1>, pto::Layout::ND>(v45, v46, v47);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  TLOAD(v43, v48);
  set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
  // pto: %active_inline36011__phi_v2_idx
  wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
  for (int64_t v49 = (int64_t) v10; v49 < ((int64_t) v6); v49 += v11) {
    // pto: %3
    ;
    int64_t v50 = (int64_t) ((uint64_t) v49 * (uint64_t) v18);
    // pto: %weight_inline36025__tile
    ;
    Tile<TileType::Mat, bfloat16_t, 256, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v51 = Tile<TileType::Mat, bfloat16_t, 256, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v18, v18);
    // pto: %weight_inline36025__tile
    ;
    uint64_t v52 = (uint64_t) v14;
    TASSIGN(v51, v52);
    // pto: %4
    ;
    int64_t v53 = v50 < v22 ? v22 : v50;
    // pto: %m_markov_w2__ssa_v0_pview
    ;
    __gm__ bfloat16_t* v54 = PTOAS__GLOBAL_TENSOR_DATA(v40);
    // pto: %m_markov_w2__ssa_v0_pview
    ;
    const int64_t v55 = 0;
    // pto: %m_markov_w2__ssa_v0_pview
    ;
    const int64_t v56 = 256;
    // pto: %m_markov_w2__ssa_v0_pview
    ;
    pto::Shape<1, 1, 1, 256, 256> v57 = pto::Shape<1, 1, 1, 256, 256>();
    // pto: %m_markov_w2__ssa_v0_pview
    ;
    pto::Stride<65536, 65536, 65536, 256, 1> v58 = pto::Stride<65536, 65536, 65536, 256, 1>();
    // pto: %m_markov_w2__ssa_v0_pview
    ;
    GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 256, 256>, pto::Stride<65536, 65536, 65536, 256, 1>, pto::Layout::ND> v59 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 256, 256>, pto::Stride<65536, 65536, 65536, 256, 1>, pto::Layout::ND>(v54 + (v55 + v53 * v56), v57, v58);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    __gm__ bfloat16_t* v60 = PTOAS__GLOBAL_TENSOR_DATA(v59);
    __gm__ uint8_t* v61 = reinterpret_cast<__gm__ uint8_t*>(v60);
    __gm__ bfloat16_t* v62 = (__gm__ bfloat16_t*) (v61 + v9);
    GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 256, 256>, pto::Stride<65536, 65536, 65536, 256, 1>, pto::Layout::ND> v63(nullptr);
    v63 = v59;
    TASSIGN(v63, v62);
    TLOAD(v51, v63);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
    // pto: %weight_inline36025__tile_t
    ;
    Tile<TileType::Mat, bfloat16_t, 256, 256, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v64 = Tile<TileType::Mat, bfloat16_t, 256, 256, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v18, v18);
    // pto: %weight_inline36025__tile_t
    ;
    uint64_t v65 = (uint64_t) v14;
    TASSIGN(v64, v65);
    // pto: %bias_inline36026__tile_l0_init_storage
    ;
    Tile<TileType::Acc, float, 16, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Normal> v66 = Tile<TileType::Acc, float, 16, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Normal>(v21, v18);
    // pto: %bias_inline36026__tile_l0_init_storage
    ;
    uint64_t v67 = (uint64_t) v13;
    TASSIGN(v66, v67);
    v66.SetValidShape(v17, v18);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    for (int64_t v68 = v22; v68 < v18; v68 += v24) {
      // pto: %bias_inline36026__tile_l0_a
      ;
      Tile<TileType::Left, bfloat16_t, 16, 64, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal> v69 = Tile<TileType::Left, bfloat16_t, 16, 64, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>(v17, v20);
      // pto: %bias_inline36026__tile_l0_a
      ;
      uint64_t v70 = (uint64_t) v15;
      TASSIGN(v69, v70);
      wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
      pipe_barrier(PIPE_MTE1);
      uint16_t v71 = static_cast<uint16_t>(v22);
      uint16_t v72 = static_cast<uint16_t>(v68);
      TEXTRACT(v69, v43, v71, v72);
      // pto: %bias_inline36026__tile_l0_b
      ;
      Tile<TileType::Right, bfloat16_t, 64, 256, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v73 = Tile<TileType::Right, bfloat16_t, 64, 256, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v20, v18);
      // pto: %bias_inline36026__tile_l0_b
      ;
      uint64_t v74 = (uint64_t) v16;
      TASSIGN(v73, v74);
      uint16_t v75 = static_cast<uint16_t>(v68);
      uint16_t v76 = static_cast<uint16_t>(v22);
      TEXTRACT(v73, v64, v75, v76);
      set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
      // pto: %0
      ;
      Tile<TileType::Left, bfloat16_t, 16, 64, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal> v77 = Tile<TileType::Left, bfloat16_t, 16, 64, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>(v17, v20);
      // pto: %0
      ;
      uint64_t v78 = (uint64_t) v13;
      TASSIGN(v77, v78);
      // pto: %5
      ;
      int64_t v79 = (int64_t) ((uint64_t) v68 + (uint64_t) v20);
      wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
      uint16_t v80 = static_cast<uint16_t>(v22);
      uint16_t v81 = static_cast<uint16_t>(v79);
      TEXTRACT(v77, v43, v80, v81);
      // pto: %1
      ;
      Tile<TileType::Right, bfloat16_t, 64, 256, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v82 = Tile<TileType::Right, bfloat16_t, 64, 256, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v20, v18);
      // pto: %1
      ;
      uint64_t v83 = (uint64_t) v13;
      TASSIGN(v82, v83);
      uint16_t v84 = static_cast<uint16_t>(v79);
      uint16_t v85 = static_cast<uint16_t>(v22);
      TEXTRACT(v82, v64, v84, v85);
      set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
      // pto: %7
      ;
      wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
      if (v68 == v22) {
        pipe_barrier(PIPE_M);
        TMATMUL(v66, v69, v73);
      } else {
        pipe_barrier(PIPE_M);
        TMATMUL_ACC(v66, v66, v69, v73);
      };
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
      pipe_barrier(PIPE_M);
      wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
      TMATMUL_ACC(v66, v66, v77, v82);
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    };
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    TPUSH<TPipe<0, Direction::DIR_C2V, 16384, 2, 2, false>, Tile<TileType::Acc, float, 16, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Normal>, TileSplitAxis::TILE_UP_DOWN_ODD>(v42, v66);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
  }
  wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  #endif // __DAV_CUBE__

  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}

template <bool full_grid>
static __aicore__ void markov_shard_bias_argmax_aiv(__gm__ bfloat16_t* v1, __gm__ bfloat16_t* v2, __gm__ float* v3, __gm__ float* v4, __gm__ float* v5, int32_t v6, int64_t v7, int32_t v8, int32_t v9, int32_t v10, int32_t v11) {
  using T = float;

  #if defined(__DAV_VEC__)
  set_mask_norm();
  set_vector_mask(-1, -1);
  const int32_t v12 = 0;
  // pto: %c41984_i64
  const int64_t v13 = 41984;
  // pto: %c32768_i64
  const int64_t v14 = 32768;
  // pto: %c40960_i64
  const int64_t v15 = 40960;
  // pto: %c1_index
  const int64_t v16 = 1;
  // pto: %c256_index
  const int64_t v17 = 256;
  // pto: %c16384_index
  const int64_t v18 = 16384;
  // pto: %c5_index
  const int64_t v19 = 5;
  // pto: %c16_index
  const int64_t v20 = 16;
  // pto: %c8_index
  const int64_t v22 = 8;
  // pto: %c0_index
  const int64_t v23 = 0;
  // pto: %cst_13
  const float v24 = -3.40282306E+38f;
  // pto: %local_m8_logits_inline35999__rv_v2_view
  const int64_t v25 = 1;
  // pto: %local_m8_logits_inline35999__rv_v2_view
  const int64_t v26 = 1;
  // pto: %local_m8_logits_inline35999__rv_v2_view
  const int64_t v27 = 1;
  // pto: %local_m8_logits_inline35999__rv_v2_view
  int64_t v28 = v19 * v18;
  // pto: %local_m8_logits_inline35999__rv_v2_view
  int64_t v29 = v27 * v28;
  // pto: %local_m8_logits_inline35999__rv_v2_view
  pto::Shape<1, 1, 1, -1, -1> v30 = pto::Shape<1, 1, 1, -1, -1>(v25, v26, v27, v19, v18);
  // pto: %local_m8_logits_inline35999__rv_v2_view
  pto::Stride<-1, -1, -1, -1, -1> v31 = pto::Stride<-1, -1, -1, -1, -1>(v26 * v29, v29, v28, v18, v16);
  // pto: %local_m8_logits_inline35999__rv_v2_view
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v32 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v3, v30, v31);
  const int32_t v33 = 0;
  auto v34 = TPipe<0, Direction::DIR_C2V, 16384, 2, 2, false>(v5, v12, v33);
  // pto: %part_inline36021__ssa_v0
  // pto: %active_inline36011__phi_v2_idx
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  const int64_t stride = full_grid ? 24 : v10;
  for (int64_t v35 = (int64_t) v9; v35 < ((int64_t) v6); v35 += stride) {
    // pto: %2
    ;
    int64_t v36 = (int64_t) ((uint64_t) v35 * (uint64_t) v17);
    // pto: %lane_inline36027__ssa_v0
    ;
    int64_t v37 = (int64_t) v11;
    // pto: %3
    ;
    int64_t v38 = (int64_t) ((uint64_t) v37 * (uint64_t) v22);
    // pto: %4
    ;
    int64_t v39 = (int64_t) ((uint64_t) v16 - (uint64_t) v38);
    // pto: %5
    ;
    int64_t v40 = v39 < v23 ? v23 : v39;
    // pto: %bias_tile_inline36028__tile
    ;
    const int32_t v41 = 8;
    // pto: %bias_tile_inline36028__tile
    ;
    const int32_t v42 = 256;
    // pto: %bias_tile_inline36028__tile
    ;
    Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v43 = Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v41, v42);
    v43.SetValidShape(v40, v17);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    pipe_barrier(PIPE_MTE2);
    TPOP<TPipe<0, Direction::DIR_C2V, 16384, 2, 2, false>, Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, TileSplitAxis::TILE_UP_DOWN_ODD>(v34, v43 PYPTO_SPLIT_RUNTIME_LANE_ARG(v11));
    // pto: %6
    ;
    if (v37 == v23) {
      // pto: %slice_view
      ;
      __ubuf__ float* v44 = v43.data();
      // pto: %slice_view
      ;
      int64_t v45 = reinterpret_cast<int64_t>(v44);
      // pto: %slice_view
      ;
      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, 1, 256, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v46;
      // pto: %slice_view
      ;
      uint64_t v47 = (uint64_t) v45;
      TASSIGN(v46, v47);
      // pto: %base_row_inline36030__tile
      ;
      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v48 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v16, v17);
      // pto: %base_row_inline36030__tile
      ;
      uint64_t v49 = (uint64_t) v13;
      TASSIGN(v48, v49);
      // pto: %9
      ;
      int64_t v50 = v7 < v23 ? v23 : v7;
      // pto: %10
      ;
      int64_t v51 = v36 < v23 ? v23 : v36;
      // pto: %local_m8_logits_inline35999__rv_v2_pview
      ;
      __gm__ float* v52 = PTOAS__GLOBAL_TENSOR_DATA(v32);
      // pto: %local_m8_logits_inline35999__rv_v2_pview
      ;
      const int64_t v53 = 0;
      // pto: %local_m8_logits_inline35999__rv_v2_pview
      ;
      const int64_t v54 = 16384;
      // pto: %local_m8_logits_inline35999__rv_v2_pview
      ;
      pto::Shape<1, 1, 1, 1, 256> v55 = pto::Shape<1, 1, 1, 1, 256>();
      // pto: %local_m8_logits_inline35999__rv_v2_pview
      ;
      pto::Stride<16384, 16384, 16384, 16384, 1> v56 = pto::Stride<16384, 16384, 16384, 16384, 1>();
      // pto: %local_m8_logits_inline35999__rv_v2_pview
      ;
      GlobalTensor<float, pto::Shape<1, 1, 1, 1, 256>, pto::Stride<16384, 16384, 16384, 16384, 1>, pto::Layout::ND> v57 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 256>, pto::Stride<16384, 16384, 16384, 16384, 1>, pto::Layout::ND>(v52 + (v53 + v50 * v54 + v51), v55, v56);
      TLOAD(v48, v57);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
      // pto: %values_inline36031__tile
      ;
      Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v58 = Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v22, v17);
      // pto: %values_inline36031__tile
      ;
      uint64_t v59 = (uint64_t) v14;
      TASSIGN(v58, v59);
      wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
      TEXPANDS(v58, v24);
      // pto: %t__tile
      ;
      Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v60 = Tile<TileType::Vec, float, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v16, v17);
      // pto: %t__tile
      ;
      uint64_t v61 = (uint64_t) v15;
      TASSIGN(v60, v61);
      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
      TADD(v60, v48, v46);
      pipe_barrier(PIPE_V);
      uint16_t v62 = static_cast<uint16_t>(v23);
      uint16_t v63 = static_cast<uint16_t>(v23);
      TINSERT(v58, v60, v62, v63);
      // pto: %tmp_tile
      ;
      Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v64 = Tile<TileType::Vec, float, 8, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v22, v17);
      // pto: %tmp_tile
      ;
      uint64_t v65 = (uint64_t) v13;
      TASSIGN(v64, v65);
      // pto: %1
      ;
      Tile<TileType::Vec, int32_t, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v66 = Tile<TileType::Vec, int32_t, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v22, v16);
      // pto: %1
      ;
      uint64_t v67 = (uint64_t) v15;
      TASSIGN(v66, v67);
      pipe_barrier(PIPE_V);
      TROWARGMAX(v66, v58, v64);
      set_flag(PIPE_V, PIPE_S, EVENT_ID0);
      wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
      // pto: %11
      ;
      int32_t v68 = v66.GetValue(v23);
      // pto: %12
      ;
      int64_t v69 = (int64_t) v68;
      // pto: %value_inline36033__tile
      ;
      float v70 = v58.GetValue(v69);
      set_flag(PIPE_S, PIPE_V, EVENT_ID0);
      // pto: %13
      ;
      int64_t v71 = (int64_t) ((uint64_t) v35 * (uint64_t) v20);
      (v4)[v71] = v70;
      // pto: %15
      ;
      int64_t v72 = (int64_t) ((uint64_t) v36 + (uint64_t) v69);
      // pto: %17, %16
      ;
      int32_t v73 = (int32_t) ((uint32_t) v8 + (uint32_t) ((int32_t) v72));
      // pto: %18
      ;
      float v74 = (float) v73;
      // pto: %20
      ;
      int64_t v75 = (int64_t) ((uint64_t) v71 + (uint64_t) v16);
      (v4)[v75] = v74;
    };
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    TFREE<TPipe<0, Direction::DIR_C2V, 16384, 2, 2, false>, TileSplitAxis::TILE_UP_DOWN_ODD>(v34);
  }
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
  dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
  dsb((mem_dsb_t)0);
  #endif // __DAV_VEC__

  pipe_barrier(PIPE_ALL);
  dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
  dsb((mem_dsb_t)0);
  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}
#undef PYPTO_SPLIT_RUNTIME_LANE_ARG

namespace wave_f_exchange {


template <typename Tensor>
static __aicore__ inline auto PTOAS__GLOBAL_TENSOR_DATA(Tensor &tensor)
    -> decltype(tensor.data()) {
  return tensor.data();
}


enum class PTOAutoSyncTailMode : int {
  kBarrierAll = 0,
  kSetWaitMte3ToSEvent0 = 1,
};

static __aicore__ inline void ptoas_auto_sync_tail(
    PTOAutoSyncTailMode mode = PTOAutoSyncTailMode::kBarrierAll) {
  switch (mode) {
  case PTOAutoSyncTailMode::kSetWaitMte3ToSEvent0:
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    break;
  case PTOAutoSyncTailMode::kBarrierAll:
  default:
    pipe_barrier(PIPE_ALL);
    break;
  }
}

template <typename Ptr>
static __aicore__ inline void PTOAS__DCCI_SINGLE_CACHE_LINE(Ptr ptr) {
  dcci((__gm__ void*)ptr, cache_line_t::SINGLE_CACHE_LINE);
}

static __aicore__ void markov_native_exchange_step(__gm__ float* v1, __gm__ int32_t* v2, __gm__ float* v3, __gm__ int32_t* v4, __gm__ int32_t* v5, __gm__ bfloat16_t* v6, __gm__ bfloat16_t* v7, int32_t v8, int64_t v9, int64_t v10, int64_t v11, __gm__ int64_t* v12, __gm__ int64_t* v13, int32_t v14, int32_t v15) {
  using T = float;

  #if defined(__DAV_VEC__)
  set_mask_norm();
  set_vector_mask(-1, -1);
  // pto: %c0_i64
  const int64_t v16 = 0;
  // pto: %c64_index
  const int64_t v17 = 64;
  // pto: %c16_index
  const int64_t v18 = 16;
  // pto: %c1_index
  const int64_t v19 = 1;
  // pto: %c80_index
  const int64_t v20 = 80;
  // pto: %c32_index
  const int64_t v21 = 32;
  // pto: %c5_index
  const int64_t v22 = 5;
  // pto: %c129280_index
  const int64_t v23 = 129280;
  // pto: %c256_index
  const int64_t v24 = 256;
  // pto: %c0_index
  const int64_t v25 = 0;
  // pto: %cst_10
  const float v26 = 0.0f;
  // pto: %c2_index
  const int64_t v27 = 2;
  // pto: %c4_i64
  const int64_t v28 = 4;
  // pto: %c8_index
  const int64_t v29 = 8;
  // pto: %c4_index
  const int64_t v30 = 4;
  // pto: %winners_inline36018__ssa_v0_view
  const int64_t v31 = 1;
  // pto: %winners_inline36018__ssa_v0_view
  const int64_t v32 = 1;
  // pto: %winners_inline36018__ssa_v0_view
  const int64_t v33 = 1;
  // pto: %winners_inline36018__ssa_v0_view
  int64_t v34 = v17 * v18;
  // pto: %winners_inline36018__ssa_v0_view
  int64_t v35 = v33 * v34;
  // pto: %winners_inline36018__ssa_v0_view
  pto::Shape<1, 1, 1, -1, -1> v36 = pto::Shape<1, 1, 1, -1, -1>(v31, v32, v33, v17, v18);
  // pto: %winners_inline36018__ssa_v0_view
  pto::Stride<-1, -1, -1, -1, -1> v37 = pto::Stride<-1, -1, -1, -1, -1>(v32 * v35, v35, v34, v18, v19);
  // pto: %winners_inline36018__ssa_v0_view
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v38 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v36, v37);
  // pto: %m8_pairs__ssa_v0_view
  const int64_t v39 = 1;
  // pto: %m8_pairs__ssa_v0_view
  const int64_t v40 = 1;
  // pto: %m8_pairs__ssa_v0_view
  const int64_t v41 = 1;
  // pto: %m8_pairs__ssa_v0_view
  int64_t v42 = v20 * v18;
  // pto: %m8_pairs__ssa_v0_view
  int64_t v43 = v41 * v42;
  // pto: %m8_pairs__ssa_v0_view
  pto::Shape<1, 1, 1, -1, -1> v44 = pto::Shape<1, 1, 1, -1, -1>(v39, v40, v41, v20, v18);
  // pto: %m8_pairs__ssa_v0_view
  pto::Stride<-1, -1, -1, -1, -1> v45 = pto::Stride<-1, -1, -1, -1, -1>(v40 * v43, v43, v42, v18, v19);
  // pto: %m8_pairs__ssa_v0_view
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v46 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v3, v44, v45);
  // pto: %m8_arrivals__ssa_v0_view
  const int64_t v47 = 1;
  // pto: %m8_arrivals__ssa_v0_view
  const int64_t v48 = 1;
  // pto: %m8_arrivals__ssa_v0_view
  const int64_t v49 = 1;
  // pto: %m8_arrivals__ssa_v0_view
  int64_t v50 = v20 * v21;
  // pto: %m8_arrivals__ssa_v0_view
  int64_t v51 = v49 * v50;
  // pto: %m8_arrivals__ssa_v0_view
  pto::Shape<1, 1, 1, -1, -1> v52 = pto::Shape<1, 1, 1, -1, -1>(v47, v48, v49, v20, v21);
  // pto: %m8_arrivals__ssa_v0_view
  pto::Stride<-1, -1, -1, -1, -1> v53 = pto::Stride<-1, -1, -1, -1, -1>(v48 * v51, v51, v50, v21, v19);
  // pto: %m8_arrivals__ssa_v0_view
  GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v54 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v4, v52, v53);
  // pto: %m_markov_w1__ssa_v0_view
  const int64_t v55 = 1;
  // pto: %m_markov_w1__ssa_v0_view
  const int64_t v56 = 1;
  // pto: %m_markov_w1__ssa_v0_view
  const int64_t v57 = 1;
  // pto: %m_markov_w1__ssa_v0_view
  int64_t v58 = v23 * v24;
  // pto: %m_markov_w1__ssa_v0_view
  int64_t v59 = v57 * v58;
  // pto: %m_markov_w1__ssa_v0_view
  pto::Shape<1, 1, 1, -1, -1> v60 = pto::Shape<1, 1, 1, -1, -1>(v55, v56, v57, v23, v24);
  // pto: %m_markov_w1__ssa_v0_view
  pto::Stride<-1, -1, -1, -1, -1> v61 = pto::Stride<-1, -1, -1, -1, -1>(v56 * v59, v59, v58, v24, v19);
  // pto: %m_markov_w1__ssa_v0_view
  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v62 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v6, v60, v61);
  // pto: %embedding_rows_inline36013__iter_v2_view
  const int64_t v63 = 1;
  // pto: %embedding_rows_inline36013__iter_v2_view
  const int64_t v64 = 1;
  // pto: %embedding_rows_inline36013__iter_v2_view
  const int64_t v65 = 1;
  // pto: %embedding_rows_inline36013__iter_v2_view
  int64_t v66 = v22 * v24;
  // pto: %embedding_rows_inline36013__iter_v2_view
  int64_t v67 = v65 * v66;
  // pto: %embedding_rows_inline36013__iter_v2_view
  pto::Shape<1, 1, 1, -1, -1> v68 = pto::Shape<1, 1, 1, -1, -1>(v63, v64, v65, v22, v24);
  // pto: %embedding_rows_inline36013__iter_v2_view
  pto::Stride<-1, -1, -1, -1, -1> v69 = pto::Stride<-1, -1, -1, -1, -1>(v64 * v67, v67, v66, v24, v19);
  // pto: %embedding_rows_inline36013__iter_v2_view
  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v70 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v7, v68, v69);
  // pto: %peer_inline36038__ssa_v0
  int64_t v71 = (int64_t) v14;
  // pto: %local_pairs_inline36039__ssa_v0
  Tile<TileType::Vec, float, 64, 16, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v72 = Tile<TileType::Vec, float, 64, 16, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v17, v18);
  // pto: %local_pairs_inline36039__ssa_v0
  uint64_t v73 = (uint64_t) v16;
  TASSIGN(v72, v73);
  // pto: %winners_inline36018__ssa_v0_pview
  __gm__ float* v74 = PTOAS__GLOBAL_TENSOR_DATA(v38);
  // pto: %winners_inline36018__ssa_v0_pview
  pto::Shape<1, 1, 1, 64, 16> v75 = pto::Shape<1, 1, 1, 64, 16>();
  // pto: %winners_inline36018__ssa_v0_pview
  pto::Stride<1024, 1024, 1024, 16, 1> v76 = pto::Stride<1024, 1024, 1024, 16, 1>();
  // pto: %winners_inline36018__ssa_v0_pview
  GlobalTensor<float, pto::Shape<1, 1, 1, 64, 16>, pto::Stride<1024, 1024, 1024, 16, 1>, pto::Layout::ND> v77 = GlobalTensor<float, pto::Shape<1, 1, 1, 64, 16>, pto::Stride<1024, 1024, 1024, 16, 1>, pto::Layout::ND>(v74, v75, v76);
  TLOAD(v72, v77);
  set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
  // pto: %best_score_inline36040__ssa_v0
  float v78 = v72.GetValue(v25);
  // pto: %best_id_inline36041__ssa_v0
  float v79 = v72.GetValue(v19);
  // pto: %active_inline36011__phi_v2_idx
  // pto: %best_id_inline36041__rv_v2
  float v80;
  // pto: %best_score_inline36040__rv_v2
  float v81;
  v80 = v79;
  v81 = v78;
  for (int64_t v82 = v19; v82 < ((int64_t) v8); v82 += v19) {
    // pto: %flat_offset_mul
    ;
    int64_t v83 = (int64_t) ((uint64_t) v82 * (uint64_t) v18);
    // pto: %score_inline36043__ssa_v0
    ;
    float v84 = v72.GetValue(v83);
    // pto: %0
    ;
    bool v85 = v84 > v81;
    // pto: %0
    ;
    bool v86 = v81 != v81;
    // pto: %0
    ;
    bool v87 = v84 != v84 || v86;
    // pto: %0
    ;
    bool v88 = v81 == v81;
    // pto: %0
    ;
    bool v89 = (v84 == v84 && v88) && v85;
    // pto: %best_id_inline36041__phi_v4
    ;
    float v90 = v89 ? v84 : v81;
    // pto: %best_score_inline36040__phi_v4
    ;
    float v91;
    if (v89) {
      // pto: %2, %best_id_inline36041__ssa_v3
      ;
      float v92 = v72.GetValue((int64_t) ((uint64_t) v83 + (uint64_t) v19));
      v91 = v92;
    } else {
      v91 = v80;
    };
    v80 = v91;
    v81 = v90;
  }
  set_flag(PIPE_S, PIPE_V, EVENT_ID0);
  // pto: %row_inline36044__ssa_v0
  Tile<TileType::Vec, float, 1, 16, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v93 = Tile<TileType::Vec, float, 1, 16, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v19, v18);
  // pto: %row_inline36044__ssa_v0
  uint64_t v94 = (uint64_t) v16;
  TASSIGN(v93, v94);
  wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
  TEXPANDS(v93, v26);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  v93.SetValue(v25, v81);
  v93.SetValue(v19, v80);
  set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
  // pto: %epoch_inline36045__tile
  int32_t v95 = (v2)[v25];
  // pto: %3
  int64_t v96 = (v12)[v25];
  // pto: %4, %5, %6, %7
  int64_t v97 = (v12)[(int64_t) ((uint64_t) ((int64_t) (int32_t) v96) + (uint64_t) v27)];
  // pto: %8
  int64_t v98 = (int64_t) ((uint64_t) v71 + (uint64_t) v27);
  // pto: %9
  int64_t v99 = (v12)[v98];
  // pto: %14
  const int64_t v100 = 1;
  // pto: %14
  const int64_t v101 = 1;
  // pto: %14
  const int64_t v102 = 1;
  // pto: %14
  int64_t v103 = v20 * v18;
  // pto: %14
  int64_t v104 = v102 * v103;
  // pto: %14
  pto::Shape<1, 1, 1, -1, -1> v105 = pto::Shape<1, 1, 1, -1, -1>(v100, v101, v102, v20, v18);
  // pto: %14
  pto::Stride<-1, -1, -1, -1, -1> v106 = pto::Stride<-1, -1, -1, -1, -1>(v101 * v104, v104, v103, v18, v19);
  // pto: %10, %11, %13, %14
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v107 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v3 + (int64_t) ((uint64_t) v99 - (uint64_t) v97) / v28, v105, v106);
  // pto: %15
  int64_t v108 = v9 < v25 ? v25 : v9;
  // pto: %m8_pairs__ssa_v0_peer_pview
  __gm__ float* v109 = PTOAS__GLOBAL_TENSOR_DATA(v107);
  // pto: %m8_pairs__ssa_v0_peer_pview
  const int64_t v110 = 0;
  // pto: %m8_pairs__ssa_v0_peer_pview
  const int64_t v111 = 16;
  // pto: %m8_pairs__ssa_v0_peer_pview
  pto::Shape<1, 1, 1, 1, 16> v112 = pto::Shape<1, 1, 1, 1, 16>();
  // pto: %m8_pairs__ssa_v0_peer_pview
  pto::Stride<16, 16, 16, 16, 1> v113 = pto::Stride<16, 16, 16, 16, 1>();
  // pto: %m8_pairs__ssa_v0_peer_pview
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 16>, pto::Stride<16, 16, 16, 16, 1>, pto::Layout::ND> v114 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 16>, pto::Stride<16, 16, 16, 16, 1>, pto::Layout::ND>(v109 + (v110 + v108 * v111), v112, v113);
  wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
  TSTORE(v114, v93);
  set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
  __gm__ float* v115 = PTOAS__GLOBAL_TENSOR_DATA(v114);
  pipe_barrier(PIPE_ALL);
  PTOAS__DCCI_SINGLE_CACHE_LINE(v115);
  dsb(DSB_DDR);
  // pto: %16
  int64_t v116 = (v13)[v25];
  // pto: %17, %18, %19, %20
  int64_t v117 = (v13)[(int64_t) ((uint64_t) ((int64_t) (int32_t) v116) + (uint64_t) v27)];
  // pto: %22
  int64_t v118 = (v13)[v98];
  // pto: %27
  const int64_t v119 = 1;
  // pto: %27
  const int64_t v120 = 1;
  // pto: %27
  const int64_t v121 = 1;
  // pto: %27
  int64_t v122 = v20 * v21;
  // pto: %27
  int64_t v123 = v121 * v122;
  // pto: %27
  pto::Shape<1, 1, 1, -1, -1> v124 = pto::Shape<1, 1, 1, -1, -1>(v119, v120, v121, v20, v21);
  // pto: %27
  pto::Stride<-1, -1, -1, -1, -1> v125 = pto::Stride<-1, -1, -1, -1, -1>(v120 * v123, v123, v122, v21, v19);
  // pto: %23, %24, %26, %27
  GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v126 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v4 + (int64_t) ((uint64_t) v118 - (uint64_t) v117) / v28, v124, v125);
  // pto: %m8_arrivals__ssa_v0_peer_pview
  __gm__ int32_t* v127 = PTOAS__GLOBAL_TENSOR_DATA(v126);
  // pto: %m8_arrivals__ssa_v0_peer_pview
  const int64_t v128 = 0;
  // pto: %m8_arrivals__ssa_v0_peer_pview
  const int64_t v129 = 32;
  // pto: %m8_arrivals__ssa_v0_peer_pview
  pto::Shape<1, 1, 1, 1, 1> v130 = pto::Shape<1, 1, 1, 1, 1>();
  // pto: %m8_arrivals__ssa_v0_peer_pview
  pto::Stride<32, 32, 32, 32, 1> v131 = pto::Stride<32, 32, 32, 32, 1>();
  // pto: %m8_arrivals__ssa_v0_peer_pview
  GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<32, 32, 32, 32, 1>, pto::Layout::ND> v132 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<32, 32, 32, 32, 1>, pto::Layout::ND>(v127 + (v128 + v108 * v129), v130, v131);
  pto::comm::NotifyOp v133 = pto::comm::NotifyOp::Set;
  pto::comm::TNOTIFY(v132, v95, v133);
  // pto: %29
  wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
  if (v71 == v25) {
    for (int64_t v134 = v25; v134 < v29; v134 += v19) {
      // pto: %30
      ;
      int64_t v135 = (int64_t) ((uint64_t) v10 + (uint64_t) v134);
      // pto: %31
      ;
      int64_t v136 = v135 < v25 ? v25 : v135;
      // pto: %m8_arrivals__ssa_v0_local_pview
      ;
      __gm__ int32_t* v137 = PTOAS__GLOBAL_TENSOR_DATA(v54);
      // pto: %m8_arrivals__ssa_v0_local_pview
      ;
      const int64_t v138 = 0;
      // pto: %m8_arrivals__ssa_v0_local_pview
      ;
      const int64_t v139 = 32;
      // pto: %m8_arrivals__ssa_v0_local_pview
      ;
      pto::Shape<1, 1, 1, 1, 1> v140 = pto::Shape<1, 1, 1, 1, 1>();
      // pto: %m8_arrivals__ssa_v0_local_pview
      ;
      pto::Stride<32, 32, 32, 32, 1> v141 = pto::Stride<32, 32, 32, 32, 1>();
      // pto: %m8_arrivals__ssa_v0_local_pview
      ;
      GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<32, 32, 32, 32, 1>, pto::Layout::ND> v142 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<32, 32, 32, 32, 1>, pto::Layout::ND>(v137 + (v138 + v136 * v139), v140, v141);
      pto::comm::WaitCmp v143 = pto::comm::WaitCmp::GE;
      pto::comm::TWAIT(v142, v95, v143);
    };
    dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
    // pto: %rank_pairs_inline36047__ssa_v0
    ;
    Tile<TileType::Vec, float, 8, 16, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v144 = Tile<TileType::Vec, float, 8, 16, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v29, v18);
    // pto: %rank_pairs_inline36047__ssa_v0
    ;
    uint64_t v145 = (uint64_t) v16;
    TASSIGN(v144, v145);
    // pto: %32
    ;
    int64_t v146 = v10 < v25 ? v25 : v10;
    // pto: %m8_pairs__ssa_v0_pview
    ;
    __gm__ float* v147 = PTOAS__GLOBAL_TENSOR_DATA(v46);
    // pto: %m8_pairs__ssa_v0_pview
    ;
    const int64_t v148 = 0;
    // pto: %m8_pairs__ssa_v0_pview
    ;
    const int64_t v149 = 16;
    // pto: %m8_pairs__ssa_v0_pview
    ;
    pto::Shape<1, 1, 1, 8, 16> v150 = pto::Shape<1, 1, 1, 8, 16>();
    // pto: %m8_pairs__ssa_v0_pview
    ;
    pto::Stride<128, 128, 128, 16, 1> v151 = pto::Stride<128, 128, 128, 16, 1>();
    // pto: %m8_pairs__ssa_v0_pview
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, 8, 16>, pto::Stride<128, 128, 128, 16, 1>, pto::Layout::ND> v152 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 16>, pto::Stride<128, 128, 128, 16, 1>, pto::Layout::ND>(v147 + (v148 + v146 * v149), v150, v151);
    TLOAD(v144, v152);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
    // pto: %best_score_inline36040__ssa_v5
    ;
    float v153 = v144.GetValue(v25);
    // pto: %best_id_inline36041__ssa_v5
    ;
    float v154 = v144.GetValue(v19);
    // pto: %best_id_inline36041__rv_v7
    ;
    float v155;
    // pto: %best_id_inline36041__rv_v7
    ;
    float v156;
    v155 = v154;
    v156 = v153;
    for (int64_t v157 = v19; v157 < v29; v157 += v19) {
      // pto: %33
      ;
      int64_t v158 = (int64_t) ((uint64_t) v157 * (uint64_t) v18);
      // pto: %score_inline36043__ssa_v1
      ;
      float v159 = v144.GetValue(v158);
      // pto: %35
      ;
      bool v160 = v159 > v156;
      // pto: %35
      ;
      bool v161 = v156 != v156;
      // pto: %35
      ;
      bool v162 = v159 != v159 || v161;
      // pto: %35
      ;
      bool v163 = v156 == v156;
      // pto: %35
      ;
      bool v164 = (v159 == v159 && v163) && v160;
      // pto: %best_id_inline36041__phi_v9
      ;
      float v165 = v164 ? v159 : v156;
      // pto: %best_score_inline36040__phi_v9
      ;
      float v166;
      if (v164) {
        // pto: %37, %best_id_inline36041__ssa_v8
        ;
        float v167 = v144.GetValue((int64_t) ((uint64_t) v158 + (uint64_t) v19));
        v166 = v167;
      } else {
        v166 = v155;
      };
      v155 = v166;
      v156 = v165;
    };
    set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    // pto: %38
    ;
    int32_t v168 = (int32_t) v155;
    (v5)[v11] = v168;
    // pto: %41
    ;
    wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    if (v11 < v30) {
      // pto: %38
      ;
      int32_t v169 = (int32_t) v155;
      // pto: %42
      ;
      int64_t v170 = (int64_t) v169;
      // pto: %t__tile
      ;
      Tile<TileType::Vec, bfloat16_t, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v171 = Tile<TileType::Vec, bfloat16_t, 1, 256, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v19, v24);
      // pto: %t__tile
      ;
      uint64_t v172 = (uint64_t) v16;
      TASSIGN(v171, v172);
      // pto: %43
      ;
      int64_t v173 = v170 < v25 ? v25 : v170;
      // pto: %m_markov_w1__ssa_v0_pview
      ;
      __gm__ bfloat16_t* v174 = PTOAS__GLOBAL_TENSOR_DATA(v62);
      // pto: %m_markov_w1__ssa_v0_pview
      ;
      const int64_t v175 = 0;
      // pto: %m_markov_w1__ssa_v0_pview
      ;
      const int64_t v176 = 256;
      // pto: %m_markov_w1__ssa_v0_pview
      ;
      pto::Shape<1, 1, 1, 1, 256> v177 = pto::Shape<1, 1, 1, 1, 256>();
      // pto: %m_markov_w1__ssa_v0_pview
      ;
      pto::Stride<256, 256, 256, 256, 1> v178 = pto::Stride<256, 256, 256, 256, 1>();
      // pto: %m_markov_w1__ssa_v0_pview
      ;
      GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 256>, pto::Stride<256, 256, 256, 256, 1>, pto::Layout::ND> v179 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 256>, pto::Stride<256, 256, 256, 256, 1>, pto::Layout::ND>(v174 + (v175 + v173 * v176), v177, v178);
      TLOAD(v171, v179);
      set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
      // pto: %44
      ;
      int64_t v180 = (int64_t) ((uint64_t) v11 + (uint64_t) v19);
      // pto: %45
      ;
      int64_t v181 = v180 < v25 ? v25 : v180;
      // pto: %embedding_rows_inline36013__iter_v2_pview
      ;
      __gm__ bfloat16_t* v182 = PTOAS__GLOBAL_TENSOR_DATA(v70);
      // pto: %embedding_rows_inline36013__iter_v2_pview
      ;
      const int64_t v183 = 0;
      // pto: %embedding_rows_inline36013__iter_v2_pview
      ;
      const int64_t v184 = 256;
      // pto: %embedding_rows_inline36013__iter_v2_pview
      ;
      pto::Shape<1, 1, 1, 1, 256> v185 = pto::Shape<1, 1, 1, 1, 256>();
      // pto: %embedding_rows_inline36013__iter_v2_pview
      ;
      pto::Stride<256, 256, 256, 256, 1> v186 = pto::Stride<256, 256, 256, 256, 1>();
      // pto: %embedding_rows_inline36013__iter_v2_pview
      ;
      GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 256>, pto::Stride<256, 256, 256, 256, 1>, pto::Layout::ND> v187 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 256>, pto::Stride<256, 256, 256, 256, 1>, pto::Layout::ND>(v182 + (v183 + v181 * v184), v185, v186);
      wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
      TSTORE(v187, v171);
    };
  }
  pipe_barrier(PIPE_ALL);
  dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
  dsb((mem_dsb_t)0);
  #endif // __DAV_VEC__

  pipe_barrier(PIPE_ALL);
  dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
  dsb((mem_dsb_t)0);
  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}

}
template<typename T>
static __aicore__ inline __gm__ T* mbuf(__gm__ int64_t* args, int i) {
    auto* t=reinterpret_cast<__gm__ Tensor*>(args[i]);
    return reinterpret_cast<__gm__ T*>(t->buffer.addr)+t->start_offset;
}

template <bool full_grid>
static __aicore__ inline void run_markov_vector(__gm__ int64_t* args, int block, int blocks) {
    const int lane=block*2+get_sub_block_id(args);
    const int active=static_cast<int32_t>(args[10]);
    const int shard=static_cast<int32_t>(args[11]);
    const int rank=static_cast<int32_t>(args[12]);
    const int64_t bank=static_cast<int64_t>(args[13]);
    auto * embedding=mbuf<bfloat16_t>(args,0);
    auto * winners=mbuf<float>(args,3);
    auto * fifo=mbuf<float>(args,4)+block*8192;
    for (int step=0;step<5;++step) {
        const int64_t base=(bank*5+step)*8;
        markov_shard_bias_argmax_aiv<full_grid>(embedding+256*step,mbuf<bfloat16_t>(args,1),
            mbuf<float>(args,2),winners,fifo,active, step, shard, block, blocks, get_sub_block_id(args));
        SYNCALL<SyncCoreType::Mix>();

        if (lane<8) {
            wave_f_exchange::markov_native_exchange_step(winners,mbuf<int32_t>(args,5),
                mbuf<float>(args,6), mbuf<int32_t>(args,7),mbuf<int32_t>(args,8),
                mbuf<bfloat16_t>(args,9),embedding,active,base+rank,base,step,
                reinterpret_cast<__gm__ int64_t*>(args[14]),reinterpret_cast<__gm__ int64_t*>(args[15]),lane,8);
        }

        if (step<4) {
            SYNCALL<SyncCoreType::Mix>();
        }
    }
}

extern "C" __aicore__ __attribute__((always_inline)) void kernel_entry(__gm__ int64_t* args) {
    set_atomic_none();
#if defined(__DAV_CUBE__)
    set_ctrl(sbitset0(get_ctrl(), pto::MAD_MODE_BIT));
#endif
    const int block = get_block_idx(args);
    const int blocks = get_block_num(args);
    if (blocks == 24) {
        run_markov_vector<true>(args, block, blocks);
    } else {
        run_markov_vector<false>(args, block, blocks);
    }
}

#endif // LOWLAT_UNIT_markov_aiv

#if defined(LOWLAT_UNIT_publish_eos_state)

//
#include <cstdint>

#ifndef __gm__
#define __gm__
#endif

#ifndef __aicore__
#if defined(__CPU_SIM)
#define __aicore__
#else
#define __aicore__ [aicore]
#endif
#endif

#include <pto/pto-inst.hpp>
#include "tensor.h"



using namespace pto;


// --- ptoas-generated code ---

template <typename Tensor>
static __aicore__ inline auto PTOAS__GLOBAL_TENSOR_DATA(Tensor &tensor)
    -> decltype(tensor.data()) {
  return tensor.data();
}


enum class PTOAutoSyncTailMode : int {
  kBarrierAll = 0,
  kSetWaitMte3ToSEvent0 = 1,
};

static __aicore__ inline void ptoas_auto_sync_tail(
    PTOAutoSyncTailMode mode = PTOAutoSyncTailMode::kBarrierAll) {
  switch (mode) {
  case PTOAutoSyncTailMode::kSetWaitMte3ToSEvent0:
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    break;
  case PTOAutoSyncTailMode::kBarrierAll:
  default:
    pipe_barrier(PIPE_ALL);
    break;
  }
}

template <typename Ptr>
static __aicore__ inline void PTOAS__DCCI_SINGLE_CACHE_LINE(Ptr ptr) {
  dcci((__gm__ void*)ptr, cache_line_t::SINGLE_CACHE_LINE);
}

static __aicore__ void s6_publish_next_state(__gm__ int32_t* v1, __gm__ int64_t* v2, __gm__ int64_t* v3, __gm__ int64_t* v4, __gm__ int32_t* v5, int32_t v6, __gm__ int64_t* v7, __gm__ int64_t* v8, __gm__ int64_t* emitted) {
  using T = float;

  #if defined(__DAV_VEC__)
  set_mask_norm();
  set_vector_mask(-1, -1);
  // pto: %c0_i64
  const int64_t v9 = 0;
  // pto: %c1_index
  const int64_t v10 = 1;
  // pto: %c4_index
  const int64_t v11 = 4;
  // pto: %c0_index
  const int64_t v12 = 0;
  // pto: %c1_i64
  const int64_t v13 = 1;
  // pto: %c6_index
  const int64_t v14 = 6;
  // pto: %c9_index
  const int64_t v15 = 9;
  // pto: %c2_index
  const int64_t v16 = 2;
  const int64_t v17 = 8;
  // pto: %c3_index
  const int64_t v18 = 3;
  // pto: %c8_i64
  const int64_t v19 = 8;
  // pto: %c4_i64
  const int64_t v20 = 4;
  // pto: %packed_inline46140__ssa_v0_view
  const int64_t v21 = 1;
  // pto: %packed_inline46140__ssa_v0_view
  const int64_t v22 = 1;
  // pto: %packed_inline46140__ssa_v0_view
  const int64_t v23 = 1;
  // pto: %packed_inline46140__ssa_v0_view
  const int64_t v24 = 1;
  // pto: %packed_inline46140__ssa_v0_view
  int64_t v25 = v11 * v10;
  // pto: %packed_inline46140__ssa_v0_view
  int64_t v26 = v24 * v25;
  // pto: %packed_inline46140__ssa_v0_view
  int64_t v27 = v23 * v26;
  // pto: %packed_inline46140__ssa_v0_view
  pto::Shape<1, 1, 1, 1, -1> v28 = pto::Shape<1, 1, 1, 1, -1>(v21, v22, v23, v24, v11);
  // pto: %packed_inline46140__ssa_v0_view
  pto::Stride<-1, -1, -1, -1, -1> v29 = pto::Stride<-1, -1, -1, -1, -1>(v22 * v27, v27, v26, v25, v10);
  // pto: %packed_inline46140__ssa_v0_view
  GlobalTensor<int64_t, pto::Shape<1, 1, 1, 1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v30 = GlobalTensor<int64_t, pto::Shape<1, 1, 1, 1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v3, v28, v29);
  // pto: %0, %1
  set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
  set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
  if ((int64_t) v6 == v12) {
    dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
    // pto: %epoch_inline46142__tile
    ;
    int32_t v31 = (v1)[v12];
    // pto: %t__tile
    ;
    int64_t v32 = (v2)[v12];
    // pto: %2
    ;
    int64_t v33 = (int64_t) ((uint64_t) v32 + (uint64_t) v13);
    (v3)[v12] = v33;
    // pto: %3
    ;
    int64_t v34 = (v2)[v14];
    (v3)[v10] = v34;
    // pto: %4
    ;
    int64_t v35 = (v2)[v15];
    (v3)[v16] = v35;
    // pto: %5
    ;
    int64_t v36 = (v2)[v17];
    bool stopped = false;
    const int64_t emitted_count = (v2)[5];
    for (int64_t i = 0; i < 6 && i < emitted_count; ++i) stopped |= emitted[i] == 1;
    (v3)[v18] = stopped ? -1 - v36 : v36;
    set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
    wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    for (int64_t v37 = v12; v37 < v17; v37 += v10) {
      // pto: %tput_stage
      ;
      Tile<TileType::Vec, int64_t, 1, 4, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v38 = Tile<TileType::Vec, int64_t, 1, 4, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v10, v11);
      // pto: %tput_stage
      ;
      uint64_t v39 = (uint64_t) v9;
      TASSIGN(v38, v39);
      // pto: %7
      ;
      int64_t v40 = (v7)[v12];
      // pto: %8, %9, %10, %11
      ;
      int64_t v41 = (v7)[(int64_t) ((uint64_t) ((int64_t) (int32_t) v40) + (uint64_t) v16)];
      // pto: %12
      ;
      int64_t v42 = (int64_t) ((uint64_t) v37 + (uint64_t) v16);
      // pto: %13
      ;
      int64_t v43 = (v7)[v42];
      // pto: %18
      ;
      const int64_t v44 = 1;
      // pto: %18
      ;
      const int64_t v45 = 1;
      // pto: %18
      ;
      const int64_t v46 = 1;
      // pto: %18
      ;
      const int64_t v47 = 1;
      // pto: %18
      ;
      int64_t v48 = v11 * v10;
      // pto: %18
      ;
      int64_t v49 = v47 * v48;
      // pto: %18
      ;
      int64_t v50 = v46 * v49;
      // pto: %18
      ;
      pto::Shape<1, 1, 1, 1, -1> v51 = pto::Shape<1, 1, 1, 1, -1>(v44, v45, v46, v47, v11);
      // pto: %18
      ;
      pto::Stride<-1, -1, -1, -1, -1> v52 = pto::Stride<-1, -1, -1, -1, -1>(v45 * v50, v50, v49, v48, v10);
      // pto: %14, %15, %17, %18
      ;
      GlobalTensor<int64_t, pto::Shape<1, 1, 1, 1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v53 = GlobalTensor<int64_t, pto::Shape<1, 1, 1, 1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v4 + (int64_t) ((uint64_t) v43 - (uint64_t) v41) / v19, v51, v52);
      // pto: %s_state_window__ssa_v0_peer_pview
      ;
      __gm__ int64_t* v54 = PTOAS__GLOBAL_TENSOR_DATA(v53);
      // pto: %s_state_window__ssa_v0_peer_pview
      ;
      pto::Shape<1, 1, 1, 1, 4> v55 = pto::Shape<1, 1, 1, 1, 4>();
      // pto: %s_state_window__ssa_v0_peer_pview
      ;
      pto::Stride<4, 4, 4, 4, 1> v56 = pto::Stride<4, 4, 4, 4, 1>();
      // pto: %s_state_window__ssa_v0_peer_pview
      ;
      GlobalTensor<int64_t, pto::Shape<1, 1, 1, 1, 4>, pto::Stride<4, 4, 4, 4, 1>, pto::Layout::ND> v57 = GlobalTensor<int64_t, pto::Shape<1, 1, 1, 1, 4>, pto::Stride<4, 4, 4, 4, 1>, pto::Layout::ND>(v54, v55, v56);
      // pto: %packed_inline46140__ssa_v0_local_pview
      ;
      __gm__ int64_t* v58 = PTOAS__GLOBAL_TENSOR_DATA(v30);
      // pto: %packed_inline46140__ssa_v0_local_pview
      ;
      pto::Shape<1, 1, 1, 1, 4> v59 = pto::Shape<1, 1, 1, 1, 4>();
      // pto: %packed_inline46140__ssa_v0_local_pview
      ;
      pto::Stride<4, 4, 4, 4, 1> v60 = pto::Stride<4, 4, 4, 4, 1>();
      // pto: %packed_inline46140__ssa_v0_local_pview
      ;
      GlobalTensor<int64_t, pto::Shape<1, 1, 1, 1, 4>, pto::Stride<4, 4, 4, 4, 1>, pto::Layout::ND> v61 = GlobalTensor<int64_t, pto::Shape<1, 1, 1, 1, 4>, pto::Stride<4, 4, 4, 4, 1>, pto::Layout::ND>(v58, v59, v60);
      pipe_barrier(PIPE_ALL);
      wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
      pipe_barrier(PIPE_MTE2);
      wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
      pto::comm::TPUT(v57, v61, v38);
      set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
      set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
      pipe_barrier(PIPE_ALL);
      __gm__ int64_t* v62 = PTOAS__GLOBAL_TENSOR_DATA(v57);
      PTOAS__DCCI_SINGLE_CACHE_LINE(v62);
      pipe_barrier(PIPE_ALL);
      dsb(DSB_DDR);
      // pto: %19
      ;
      int64_t v63 = (v8)[v12];
      // pto: %20, %21, %22, %23
      ;
      int64_t v64 = (v8)[(int64_t) ((uint64_t) ((int64_t) (int32_t) v63) + (uint64_t) v16)];
      // pto: %25
      ;
      int64_t v65 = (v8)[v42];
      // pto: %30
      ;
      const int64_t v66 = 1;
      // pto: %30
      ;
      const int64_t v67 = 1;
      // pto: %30
      ;
      const int64_t v68 = 1;
      // pto: %30
      ;
      const int64_t v69 = 1;
      // pto: %30
      ;
      int64_t v70 = v10 * v10;
      // pto: %30
      ;
      int64_t v71 = v69 * v70;
      // pto: %30
      ;
      int64_t v72 = v68 * v71;
      // pto: %30
      ;
      pto::Shape<1, 1, 1, 1, -1> v73 = pto::Shape<1, 1, 1, 1, -1>(v66, v67, v68, v69, v10);
      // pto: %30
      ;
      pto::Stride<-1, -1, -1, -1, -1> v74 = pto::Stride<-1, -1, -1, -1, -1>(v67 * v72, v72, v71, v70, v10);
      // pto: %26, %27, %29, %30
      ;
      GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v75 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v5 + (int64_t) ((uint64_t) v65 - (uint64_t) v64) / v20, v73, v74);
      // pto: %s_state_signal__ssa_v0_peer_pview
      ;
      __gm__ int32_t* v76 = PTOAS__GLOBAL_TENSOR_DATA(v75);
      // pto: %s_state_signal__ssa_v0_peer_pview
      ;
      pto::Shape<1, 1, 1, 1, 1> v77 = pto::Shape<1, 1, 1, 1, 1>();
      // pto: %s_state_signal__ssa_v0_peer_pview
      ;
      pto::Stride<1, 1, 1, 1, 1> v78 = pto::Stride<1, 1, 1, 1, 1>();
      // pto: %s_state_signal__ssa_v0_peer_pview
      ;
      GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::ND> v79 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 1>, pto::Layout::ND>(v76, v77, v78);
      pto::comm::NotifyOp v80 = pto::comm::NotifyOp::Set;
      pto::comm::TNOTIFY(v79, v31, v80);
    };
  }
  wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
  wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
  pipe_barrier(PIPE_ALL);
  dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
  dsb((mem_dsb_t)0);
  #endif // __DAV_VEC__

  pipe_barrier(PIPE_ALL);
  dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);
  dsb((mem_dsb_t)0);
  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}
// --- Kernel entry point ---
extern "C" __aicore__ __attribute__((always_inline)) void kernel_entry(__gm__ int64_t* args)
{
#if !defined(__CPU_SIM) && !defined(__COSTMODEL)
    // Reset AI Core atomic mode inherited from a prior kernel.
    set_atomic_none();
#endif

#if defined(__DAV_CUBE__) && !defined(__CPU_SIM) && !defined(__COSTMODEL)
    // Start cube tasks in FP32 mode, independent of a prior task's HF32 setting.
    set_ctrl(sbitset0(get_ctrl(), pto::MAD_MODE_BIT));
#endif

    // Unpack tensor: s_bridge_epoch__ssa_v0
    __gm__ Tensor* s_bridge_epoch__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[0]);
    __gm__ int32_t* s_bridge_epoch__ssa_v0 = reinterpret_cast<__gm__ int32_t*>(s_bridge_epoch__ssa_v0_tensor->buffer.addr) + s_bridge_epoch__ssa_v0_tensor->start_offset;

    // Unpack tensor: s_control_bank__ssa_v0
    __gm__ Tensor* s_control_bank__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[1]);
    __gm__ int64_t* s_control_bank__ssa_v0 = reinterpret_cast<__gm__ int64_t*>(s_control_bank__ssa_v0_tensor->buffer.addr) + s_control_bank__ssa_v0_tensor->start_offset;

    // Unpack tensor: packed_inline46140__ssa_v0
    __gm__ Tensor* packed_inline46140__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[2]);
    __gm__ int64_t* packed_inline46140__ssa_v0 = reinterpret_cast<__gm__ int64_t*>(packed_inline46140__ssa_v0_tensor->buffer.addr) + packed_inline46140__ssa_v0_tensor->start_offset;

    // Unpack tensor: s_state_window__ssa_v0
    __gm__ Tensor* s_state_window__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[3]);
    __gm__ int64_t* s_state_window__ssa_v0 = reinterpret_cast<__gm__ int64_t*>(s_state_window__ssa_v0_tensor->buffer.addr) + s_state_window__ssa_v0_tensor->start_offset;

    // Unpack tensor: s_state_signal__ssa_v0
    __gm__ Tensor* s_state_signal__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[4]);
    __gm__ int32_t* s_state_signal__ssa_v0 = reinterpret_cast<__gm__ int32_t*>(s_state_signal__ssa_v0_tensor->buffer.addr) + s_state_signal__ssa_v0_tensor->start_offset;

    // Unpack scalar: s_my_rank__ssa_v0
    union { uint64_t u64; int32_t val; } s_my_rank__ssa_v0_conv;
    s_my_rank__ssa_v0_conv.u64 = args[6];
    int32_t s_my_rank__ssa_v0 = s_my_rank__ssa_v0_conv.val;

    // Unpack CommContext: s_state_window_ctx
    __gm__ int64_t* s_state_window_ctx = reinterpret_cast<__gm__ int64_t*>(args[7]);

    // Unpack CommContext: s_state_signal_ctx
    __gm__ int64_t* s_state_signal_ctx = reinterpret_cast<__gm__ int64_t*>(args[8]);

    __gm__ Tensor* emitted_tensor = reinterpret_cast<__gm__ Tensor*>(args[5]);
    __gm__ int64_t* emitted = reinterpret_cast<__gm__ int64_t*>(emitted_tensor->buffer.addr) + emitted_tensor->start_offset;

    // Forward to ptoas-generated function
    s6_publish_next_state(s_bridge_epoch__ssa_v0, s_control_bank__ssa_v0, packed_inline46140__ssa_v0, s_state_window__ssa_v0, s_state_signal__ssa_v0, s_my_rank__ssa_v0, s_state_window_ctx, s_state_signal_ctx, emitted);
}

#endif // LOWLAT_UNIT_publish_eos_state

#if defined(LOWLAT_UNIT_gate_up)

//
#include <cstdint>

#ifndef __gm__
#define __gm__
#endif

#ifndef __aicore__
#if defined(__CPU_SIM)
#define __aicore__
#else
#define __aicore__ [aicore]
#endif
#endif

#include <pto/pto-inst.hpp>
#include "tensor.h"

#include "intrinsic.h"


using namespace pto;


// --- ptoas-generated code ---

template <typename Tensor>
static __aicore__ inline auto PTOAS__GLOBAL_TENSOR_DATA(Tensor &tensor)
    -> decltype(tensor.data()) {
  return tensor.data();
}


enum class PTOAutoSyncTailMode : int {
  kBarrierAll = 0,
  kSetWaitMte3ToSEvent0 = 1,
};

static __aicore__ inline void ptoas_auto_sync_tail(
    PTOAutoSyncTailMode mode = PTOAutoSyncTailMode::kBarrierAll) {
  switch (mode) {
  case PTOAutoSyncTailMode::kSetWaitMte3ToSEvent0:
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    break;
  case PTOAutoSyncTailMode::kBarrierAll:
  default:
    pipe_barrier(PIPE_ALL);
    break;
  }
}

template <typename Ptr>
static __aicore__ inline void PTOAS__DCCI_SINGLE_CACHE_LINE(Ptr ptr) {
  dcci((__gm__ void*)ptr, cache_line_t::SINGLE_CACHE_LINE);
}

static __aicore__ inline int64_t token_for_route(int64_t row) {
  return row >= 30 ? row - 30 : row / 6;
}

static __aicore__ inline int32_t expert_for_route(__gm__ const int32_t *indices, int64_t row) {
  const int64_t token = token_for_route(row);
  if (token >= 5) return -1;
  return row >= 30 ? 256 : indices[row];
}

static __aicore__ void draft_tp8_gate_up_channel_shards_aic(__gm__ int32_t* v1, __gm__ int32_t* v2, __gm__ int32_t* v3, __gm__ int8_t* v4, __gm__ int8_t* v5, __gm__ int8_t* v6, int64_t v7, int32_t v8, int32_t v9) {
  using T = float;

  #if defined(__DAV_CUBE__)
  // pto: %c0_i64
  const int64_t v10 = 0;
  // pto: %c16384_i64
  const int64_t v11 = 16384;
  // pto: %c204800_i64
  const int64_t v12 = 204800;
  // pto: %c212992_i64
  const int64_t v13 = 212992;
  // pto: %c65536_i64
  const int64_t v14 = 65536;
  // pto: %c73728_i64
  const int64_t v15 = 73728;
  // pto: %c139264_i64
  const int64_t v16 = 139264;
  // pto: %c4096_i64
  const int64_t v17 = 4096;
  // pto: %c32768_i64
  const int64_t v18 = 32768;
  // pto: %c8192_i64
  const int64_t v19 = 8192;
  // pto: %c12288_i64
  const int64_t v20 = 12288;
  // pto: %c40_index
  const int64_t v21 = 40;
  // pto: %c256_index
  const int64_t v22 = 256;
  // pto: %c1_index
  const int64_t v23 = 1;
  // pto: %c8_index
  const int64_t v24 = 8;
  // pto: %c4096_index
  const int64_t v25 = 4096;
  // pto: %c257_index
  const int64_t v26 = 257;
  // pto: %c128_index
  const int64_t v27 = 128;
  // pto: %c16_index
  const int64_t v28 = 16;
  // pto: %c32_index
  const int64_t v29 = 32;
  // pto: %c1048576_index
  const int64_t v30 = 1048576;
  // pto: %c8192_index
  const int64_t v31 = 8192;
  // pto: %c512_index
  const int64_t v32 = 512;
  // pto: %c80_index
  const int64_t v33 = 80;
  // pto: %c24_index
  const int64_t v34 = 24;
  // pto: %c2_index
  const int64_t v35 = 2;
  // pto: %c0_index
  const int64_t v36 = 0;
  // pto: %c1024_index
  const int64_t v37 = 1024;
  // pto: %dots_gate_inline35766__ssa_v0_view
  const int64_t v38 = 1;
  // pto: %dots_gate_inline35766__ssa_v0_view
  const int64_t v39 = 1;
  // pto: %dots_gate_inline35766__ssa_v0_view
  const int64_t v40 = 1;
  // pto: %dots_gate_inline35766__ssa_v0_view
  int64_t v41 = v21 * v22;
  // pto: %dots_gate_inline35766__ssa_v0_view
  int64_t v42 = v40 * v41;
  // pto: %dots_gate_inline35766__ssa_v0_view
  pto::Shape<1, 1, 1, -1, -1> v43 = pto::Shape<1, 1, 1, -1, -1>(v38, v39, v40, v21, v22);
  // pto: %dots_gate_inline35766__ssa_v0_view
  pto::Stride<-1, -1, -1, -1, -1> v44 = pto::Stride<-1, -1, -1, -1, -1>(v39 * v42, v42, v41, v22, v23);
  // pto: %dots_gate_inline35766__ssa_v0_view
  GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v45 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v43, v44);
  // pto: %dots_up_inline35767__ssa_v0_view
  const int64_t v46 = 1;
  // pto: %dots_up_inline35767__ssa_v0_view
  const int64_t v47 = 1;
  // pto: %dots_up_inline35767__ssa_v0_view
  const int64_t v48 = 1;
  // pto: %dots_up_inline35767__ssa_v0_view
  int64_t v49 = v21 * v22;
  // pto: %dots_up_inline35767__ssa_v0_view
  int64_t v50 = v48 * v49;
  // pto: %dots_up_inline35767__ssa_v0_view
  pto::Shape<1, 1, 1, -1, -1> v51 = pto::Shape<1, 1, 1, -1, -1>(v46, v47, v48, v21, v22);
  // pto: %dots_up_inline35767__ssa_v0_view
  pto::Stride<-1, -1, -1, -1, -1> v52 = pto::Stride<-1, -1, -1, -1, -1>(v47 * v50, v50, v49, v22, v23);
  // pto: %dots_up_inline35767__ssa_v0_view
  GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v53 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v51, v52);
  // pto: %packed_inline35760__ssa_v0_view
  const int64_t v54 = 1;
  // pto: %packed_inline35760__ssa_v0_view
  const int64_t v55 = 1;
  // pto: %packed_inline35760__ssa_v0_view
  const int64_t v56 = 1;
  // pto: %packed_inline35760__ssa_v0_view
  int64_t v57 = 32 * v25;
  // pto: %packed_inline35760__ssa_v0_view
  int64_t v58 = v56 * v57;
  // pto: %packed_inline35760__ssa_v0_view
  pto::Shape<1, 1, 1, -1, -1> v59 = pto::Shape<1, 1, 1, -1, -1>(v54, v55, v56, 32, v25);
  // pto: %packed_inline35760__ssa_v0_view
  pto::Stride<-1, -1, -1, -1, -1> v60 = pto::Stride<-1, -1, -1, -1, -1>(v55 * v58, v58, v57, v25, v23);
  // pto: %packed_inline35760__ssa_v0_view
  GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v61 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v4, v59, v60);
  // pto: %w1_inline34802__ssa_v0_view
  pto::Shape<-1, -1, -1, -1, -1> v62 = pto::Shape<-1, -1, -1, -1, -1>(v26, v27, v28, v28, v29);
  // pto: %w1_inline34802__ssa_v0_view
  pto::Stride<-1, -1, -1, -1, -1> v63 = pto::Stride<-1, -1, -1, -1, -1>(v30, v31, v32, v29, v23);
  // pto: %w1_inline34802__ssa_v0_view
  GlobalTensor<int8_t, pto::Shape<-1, -1, -1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::NZ> v64 = GlobalTensor<int8_t, pto::Shape<-1, -1, -1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::NZ>(v5, v62, v63);
  // pto: %w3_inline34804__ssa_v0_view
  pto::Shape<-1, -1, -1, -1, -1> v65 = pto::Shape<-1, -1, -1, -1, -1>(v26, v27, v28, v28, v29);
  // pto: %w3_inline34804__ssa_v0_view
  pto::Stride<-1, -1, -1, -1, -1> v66 = pto::Stride<-1, -1, -1, -1, -1>(v30, v31, v32, v29, v23);
  // pto: %w3_inline34804__ssa_v0_view
  GlobalTensor<int8_t, pto::Shape<-1, -1, -1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::NZ> v67 = GlobalTensor<int8_t, pto::Shape<-1, -1, -1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::NZ>(v6, v65, v66);
  // pto: %block_inline35795__ssa_v0
  set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  for (int64_t v68 = (int64_t) v8; v68 < v33; v68 += v34) {
    // pto: %26
    ;
    const int64_t v69 = 1;
    // pto: %26
    ;
    const int64_t v70 = 0;
    // pto: %26
    ;
    int64_t v71 = v68 / v35;
    // pto: %26
    ;
    bool v72 = v68 < v70;
    // pto: %26
    ;
    bool v73 = v35 < v70;
    // pto: %26
    ;
    bool v74 = v72 == v73;
    // pto: %26
    ;
    int64_t v75 = v68 % v35 != v70 && v72 != v73 ? v71 - v69 : v71;
    // pto: %27
    ;
    int64_t v76 = v68 % v35;
    // pto: %28, %29, %30
    ;
    int64_t v77 = v76 < v36 ? (int64_t) ((uint64_t) v76 + (uint64_t) v35) : v76;
    // pto: %31
    ;
    int64_t v78 = (int64_t) ((uint64_t) v77 * (uint64_t) v27);
    // pto: %flat_offset_mul, %expert_inline35799__tile
    ;
    int32_t v79 = expert_for_route(v3,v75);
    // pto: %32
    ;
    int64_t v80 = (int64_t) v79;
    // pto: %33
    ;
    if (v80 >= v36) {
      // pto: %gate_dot_inline35800__tile
      ;
      Tile<TileType::Acc, int32_t, 16, 128, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Null> v81 = Tile<TileType::Acc, int32_t, 16, 128, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Null>(v28, v27);
      // pto: %gate_dot_inline35800__tile
      ;
      uint64_t v82 = (uint64_t) v10;
      TASSIGN(v81, v82);
      // pto: %up_dot_inline35801__tile
      ;
      Tile<TileType::Acc, int32_t, 16, 128, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Null> v83 = Tile<TileType::Acc, int32_t, 16, 128, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Null>(v28, v27);
      // pto: %up_dot_inline35801__tile
      ;
      uint64_t v84 = (uint64_t) v11;
      TASSIGN(v83, v84);
      wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
      for (int64_t v85 = v36; v85 < v25; v85 += v37) {
        // pto: %x_inline35803__tile
        ;
        Tile<TileType::Mat, int8_t, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v86 = Tile<TileType::Mat, int8_t, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v23, v32);
        // pto: %x_inline35803__tile
        ;
        uint64_t v87 = (uint64_t) v12;
        TASSIGN(v86, v87);
        // pto: %34
        ;
        int64_t v88 = token_for_route(v75);
        // pto: %35
        ;
        int64_t v89 = v85 < v36 ? v36 : v85;
        // pto: %packed_inline35760__ssa_v0_pview
        ;
        __gm__ int8_t* v90 = PTOAS__GLOBAL_TENSOR_DATA(v61);
        // pto: %packed_inline35760__ssa_v0_pview
        ;
        const int64_t v91 = 0;
        // pto: %packed_inline35760__ssa_v0_pview
        ;
        const int64_t v92 = 4096;
        // pto: %packed_inline35760__ssa_v0_pview
        ;
        pto::Shape<1, 1, 1, 1, 512> v93 = pto::Shape<1, 1, 1, 1, 512>();
        // pto: %packed_inline35760__ssa_v0_pview
        ;
        pto::Stride<4096, 4096, 4096, 4096, 1> v94 = pto::Stride<4096, 4096, 4096, 4096, 1>();
        // pto: %packed_inline35760__ssa_v0_pview
        ;
        GlobalTensor<int8_t, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND> v95 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND>(v90 + (v91 + v88 * v92 + v89), v93, v94);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        TLOAD(v86, v95);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        // pto: %a_inline35804__tile_full_rank
        ;
        Tile<TileType::Mat, int8_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v96 = Tile<TileType::Mat, int8_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v27, v32);
        // pto: %a_inline35804__tile_full_rank
        ;
        uint64_t v97 = (uint64_t) v13;
        TASSIGN(v96, v97);
        // pto: %36
        ;
        int64_t v98 = v80 < v36 ? v36 : v80;
        // pto: %37
        ;
        int64_t v99 = v85 / v29;
        // pto: %38
        ;
        int64_t v100 = v99 < v36 ? v36 : v99;
        // pto: %39
        ;
        const int64_t v101 = 1;
        // pto: %39
        ;
        const int64_t v102 = 0;
        // pto: %39
        ;
        int64_t v103 = v78 / v28;
        // pto: %39
        ;
        bool v104 = v78 < v102;
        // pto: %39
        ;
        bool v105 = v28 < v102;
        // pto: %39
        ;
        bool v106 = v104 == v105;
        // pto: %39
        ;
        int64_t v107 = v78 % v28 != v102 && v104 != v105 ? v103 - v101 : v103;
        // pto: %40
        ;
        int64_t v108 = v107 < v36 ? v36 : v107;
        // pto: %w1_inline34802__ssa_v0_pview
        ;
        __gm__ int8_t* v109 = PTOAS__GLOBAL_TENSOR_DATA(v64);
        // pto: %w1_inline34802__ssa_v0_pview
        ;
        const int64_t v110 = 0;
        // pto: %w1_inline34802__ssa_v0_pview
        ;
        const int64_t v111 = 1048576;
        // pto: %w1_inline34802__ssa_v0_pview
        ;
        const int64_t v112 = 8192;
        // pto: %w1_inline34802__ssa_v0_pview
        ;
        const int64_t v113 = 512;
        // pto: %w1_inline34802__ssa_v0_pview
        ;
        pto::Shape<1, 16, 8, 16, 32> v114 = pto::Shape<1, 16, 8, 16, 32>();
        // pto: %w1_inline34802__ssa_v0_pview
        ;
        pto::Stride<1048576, 8192, 512, 32, 1> v115 = pto::Stride<1048576, 8192, 512, 32, 1>();
        // pto: %w1_inline34802__ssa_v0_pview
        ;
        GlobalTensor<int8_t, pto::Shape<1, 16, 8, 16, 32>, pto::Stride<1048576, 8192, 512, 32, 1>, pto::Layout::NZ> v116 = GlobalTensor<int8_t, pto::Shape<1, 16, 8, 16, 32>, pto::Stride<1048576, 8192, 512, 32, 1>, pto::Layout::NZ>(v109 + ((v110 + v98 * v111) + v100 * v112 + v108 * v113), v114, v115);
        __gm__ int8_t* v117 = PTOAS__GLOBAL_TENSOR_DATA(v116);
        __gm__ uint8_t* v118 = reinterpret_cast<__gm__ uint8_t*>(v117);
        __gm__ int8_t* v119 = (__gm__ int8_t*) (v118 + v7);
        GlobalTensor<int8_t, pto::Shape<1, 16, 8, 16, 32>, pto::Stride<1048576, 8192, 512, 32, 1>, pto::Layout::NZ> v120(nullptr);
        v120 = v116;
        TASSIGN(v120, v119);
        TLOAD(v96, v120);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
        // pto: %b_inline35805__tile_full_rank
        ;
        Tile<TileType::Mat, int8_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v121 = Tile<TileType::Mat, int8_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v27, v32);
        // pto: %b_inline35805__tile_full_rank
        ;
        uint64_t v122 = (uint64_t) v10;
        TASSIGN(v121, v122);
        // pto: %w3_inline34804__ssa_v0_pview
        ;
        __gm__ int8_t* v123 = PTOAS__GLOBAL_TENSOR_DATA(v67);
        // pto: %w3_inline34804__ssa_v0_pview
        ;
        const int64_t v124 = 0;
        // pto: %w3_inline34804__ssa_v0_pview
        ;
        const int64_t v125 = 1048576;
        // pto: %w3_inline34804__ssa_v0_pview
        ;
        const int64_t v126 = 8192;
        // pto: %w3_inline34804__ssa_v0_pview
        ;
        const int64_t v127 = 512;
        // pto: %w3_inline34804__ssa_v0_pview
        ;
        pto::Shape<1, 16, 8, 16, 32> v128 = pto::Shape<1, 16, 8, 16, 32>();
        // pto: %w3_inline34804__ssa_v0_pview
        ;
        pto::Stride<1048576, 8192, 512, 32, 1> v129 = pto::Stride<1048576, 8192, 512, 32, 1>();
        // pto: %w3_inline34804__ssa_v0_pview
        ;
        GlobalTensor<int8_t, pto::Shape<1, 16, 8, 16, 32>, pto::Stride<1048576, 8192, 512, 32, 1>, pto::Layout::NZ> v130 = GlobalTensor<int8_t, pto::Shape<1, 16, 8, 16, 32>, pto::Stride<1048576, 8192, 512, 32, 1>, pto::Layout::NZ>(v123 + ((v124 + v98 * v125) + v100 * v126 + v108 * v127), v128, v129);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
        __gm__ int8_t* v131 = PTOAS__GLOBAL_TENSOR_DATA(v130);
        __gm__ uint8_t* v132 = reinterpret_cast<__gm__ uint8_t*>(v131);
        __gm__ int8_t* v133 = (__gm__ int8_t*) (v132 + v7);
        GlobalTensor<int8_t, pto::Shape<1, 16, 8, 16, 32>, pto::Stride<1048576, 8192, 512, 32, 1>, pto::Layout::NZ> v134(nullptr);
        v134 = v130;
        TASSIGN(v134, v133);
        TLOAD(v121, v134);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        // pto: %0
        ;
        Tile<TileType::Mat, int8_t, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v135 = Tile<TileType::Mat, int8_t, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v23, v32);
        // pto: %0
        ;
        uint64_t v136 = (uint64_t) v14;
        TASSIGN(v135, v136);
        // pto: %48
        ;
        int64_t v137 = (int64_t) ((uint64_t) v85 + (uint64_t) v32);
        // pto: %49
        ;
        int64_t v138 = v137 < v36 ? v36 : v137;
        // pto: %50
        ;
        __gm__ int8_t* v139 = PTOAS__GLOBAL_TENSOR_DATA(v61);
        // pto: %50
        ;
        const int64_t v140 = 0;
        // pto: %50
        ;
        const int64_t v141 = 4096;
        // pto: %50
        ;
        pto::Shape<1, 1, 1, 1, 512> v142 = pto::Shape<1, 1, 1, 1, 512>();
        // pto: %50
        ;
        pto::Stride<4096, 4096, 4096, 4096, 1> v143 = pto::Stride<4096, 4096, 4096, 4096, 1>();
        // pto: %50
        ;
        GlobalTensor<int8_t, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND> v144 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND>(v139 + (v140 + v88 * v141 + v138), v142, v143);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
        TLOAD(v135, v144);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
        // pto: %1
        ;
        Tile<TileType::Mat, int8_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v145 = Tile<TileType::Mat, int8_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v27, v32);
        // pto: %1
        ;
        uint64_t v146 = (uint64_t) v15;
        TASSIGN(v145, v146);
        // pto: %54
        ;
        int64_t v147 = (int64_t) ((uint64_t) v99 + (uint64_t) v28);
        // pto: %55
        ;
        int64_t v148 = v147 < v36 ? v36 : v147;
        // pto: %58
        ;
        __gm__ int8_t* v149 = PTOAS__GLOBAL_TENSOR_DATA(v64);
        // pto: %58
        ;
        const int64_t v150 = 0;
        // pto: %58
        ;
        const int64_t v151 = 1048576;
        // pto: %58
        ;
        const int64_t v152 = 8192;
        // pto: %58
        ;
        const int64_t v153 = 512;
        // pto: %58
        ;
        pto::Shape<1, 16, 8, 16, 32> v154 = pto::Shape<1, 16, 8, 16, 32>();
        // pto: %58
        ;
        pto::Stride<1048576, 8192, 512, 32, 1> v155 = pto::Stride<1048576, 8192, 512, 32, 1>();
        // pto: %58
        ;
        GlobalTensor<int8_t, pto::Shape<1, 16, 8, 16, 32>, pto::Stride<1048576, 8192, 512, 32, 1>, pto::Layout::NZ> v156 = GlobalTensor<int8_t, pto::Shape<1, 16, 8, 16, 32>, pto::Stride<1048576, 8192, 512, 32, 1>, pto::Layout::NZ>(v149 + ((v150 + v98 * v151) + v148 * v152 + v108 * v153), v154, v155);
        __gm__ int8_t* v157 = PTOAS__GLOBAL_TENSOR_DATA(v156);
        __gm__ uint8_t* v158 = reinterpret_cast<__gm__ uint8_t*>(v157);
        __gm__ int8_t* v159 = (__gm__ int8_t*) (v158 + v7);
        GlobalTensor<int8_t, pto::Shape<1, 16, 8, 16, 32>, pto::Stride<1048576, 8192, 512, 32, 1>, pto::Layout::NZ> v160(nullptr);
        v160 = v156;
        TASSIGN(v160, v159);
        TLOAD(v145, v160);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        // pto: %2
        ;
        Tile<TileType::Mat, int8_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v161 = Tile<TileType::Mat, int8_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v27, v32);
        // pto: %2
        ;
        uint64_t v162 = (uint64_t) v16;
        TASSIGN(v161, v162);
        // pto: %66
        ;
        __gm__ int8_t* v163 = PTOAS__GLOBAL_TENSOR_DATA(v67);
        // pto: %66
        ;
        const int64_t v164 = 0;
        // pto: %66
        ;
        const int64_t v165 = 1048576;
        // pto: %66
        ;
        const int64_t v166 = 8192;
        // pto: %66
        ;
        const int64_t v167 = 512;
        // pto: %66
        ;
        pto::Shape<1, 16, 8, 16, 32> v168 = pto::Shape<1, 16, 8, 16, 32>();
        // pto: %66
        ;
        pto::Stride<1048576, 8192, 512, 32, 1> v169 = pto::Stride<1048576, 8192, 512, 32, 1>();
        // pto: %66
        ;
        GlobalTensor<int8_t, pto::Shape<1, 16, 8, 16, 32>, pto::Stride<1048576, 8192, 512, 32, 1>, pto::Layout::NZ> v170 = GlobalTensor<int8_t, pto::Shape<1, 16, 8, 16, 32>, pto::Stride<1048576, 8192, 512, 32, 1>, pto::Layout::NZ>(v163 + ((v164 + v98 * v165) + v148 * v166 + v108 * v167), v168, v169);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
        __gm__ int8_t* v171 = PTOAS__GLOBAL_TENSOR_DATA(v170);
        __gm__ uint8_t* v172 = reinterpret_cast<__gm__ uint8_t*>(v171);
        __gm__ int8_t* v173 = (__gm__ int8_t*) (v172 + v7);
        GlobalTensor<int8_t, pto::Shape<1, 16, 8, 16, 32>, pto::Stride<1048576, 8192, 512, 32, 1>, pto::Layout::NZ> v174(nullptr);
        v174 = v170;
        TASSIGN(v174, v173);
        TLOAD(v161, v174);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
        // pto: %a_inline35804__tile
        ;
        Tile<TileType::Mat, int8_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v175 = Tile<TileType::Mat, int8_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v27, v32);
        // pto: %a_inline35804__tile
        ;
        uint64_t v176 = (uint64_t) v13;
        TASSIGN(v175, v176);
        // pto: %b_inline35805__tile
        ;
        Tile<TileType::Mat, int8_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v177 = Tile<TileType::Mat, int8_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v27, v32);
        // pto: %b_inline35805__tile
        ;
        uint64_t v178 = (uint64_t) v10;
        TASSIGN(v177, v178);
        // pto: %a_inline35804__tile_t
        ;
        Tile<TileType::Mat, int8_t, 512, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v179 = Tile<TileType::Mat, int8_t, 512, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v32, v27);
        // pto: %a_inline35804__tile_t
        ;
        uint64_t v180 = (uint64_t) v13;
        TASSIGN(v179, v180);
        // pto: %gate_dot_inline35800__tile_l0_a
        ;
        Tile<TileType::Left, int8_t, 16, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal> v181 = Tile<TileType::Left, int8_t, 16, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>(v23, v22);
        // pto: %gate_dot_inline35800__tile_l0_a
        ;
        uint64_t v182 = (uint64_t) v10;
        TASSIGN(v181, v182);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        uint16_t v183 = static_cast<uint16_t>(v36);
        uint16_t v184 = static_cast<uint16_t>(v36);
        TEXTRACT(v181, v86, v183, v184);
        // pto: %gate_dot_inline35800__tile_l0_b
        ;
        Tile<TileType::Right, int8_t, 256, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v185 = Tile<TileType::Right, int8_t, 256, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v22, v27);
        // pto: %gate_dot_inline35800__tile_l0_b
        ;
        uint64_t v186 = (uint64_t) v10;
        TASSIGN(v185, v186);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        uint16_t v187 = static_cast<uint16_t>(v36);
        uint16_t v188 = static_cast<uint16_t>(v36);
        TEXTRACT(v185, v179, v187, v188);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
        // pto: %3
        ;
        Tile<TileType::Left, int8_t, 16, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal> v189 = Tile<TileType::Left, int8_t, 16, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>(v23, v22);
        // pto: %3
        ;
        uint64_t v190 = (uint64_t) v17;
        TASSIGN(v189, v190);
        uint16_t v191 = static_cast<uint16_t>(v36);
        uint16_t v192 = static_cast<uint16_t>(v22);
        TEXTRACT(v189, v86, v191, v192);
        // pto: %4
        ;
        Tile<TileType::Right, int8_t, 256, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v193 = Tile<TileType::Right, int8_t, 256, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v22, v27);
        // pto: %4
        ;
        uint64_t v194 = (uint64_t) v18;
        TASSIGN(v193, v194);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        uint16_t v195 = static_cast<uint16_t>(v22);
        uint16_t v196 = static_cast<uint16_t>(v36);
        TEXTRACT(v193, v179, v195, v196);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
        // pto: %67
        ;
        bool v197 = v85 == v36;
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
        if (v197) {
          TMATMUL(v81, v181, v185);
        } else {
          TMATMUL_ACC(v81, v81, v181, v185);
        };
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        pipe_barrier(PIPE_M);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
        TMATMUL_ACC(v81, v81, v189, v193);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        // pto: %b_inline35805__tile_t
        ;
        Tile<TileType::Mat, int8_t, 512, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v198 = Tile<TileType::Mat, int8_t, 512, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v32, v27);
        // pto: %b_inline35805__tile_t
        ;
        uint64_t v199 = (uint64_t) v10;
        TASSIGN(v198, v199);
        // pto: %up_dot_inline35801__tile_l0_a
        ;
        Tile<TileType::Left, int8_t, 16, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal> v200 = Tile<TileType::Left, int8_t, 16, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>(v23, v22);
        // pto: %up_dot_inline35801__tile_l0_a
        ;
        uint64_t v201 = (uint64_t) v10;
        TASSIGN(v200, v201);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        pipe_barrier(PIPE_MTE1);
        uint16_t v202 = static_cast<uint16_t>(v36);
        uint16_t v203 = static_cast<uint16_t>(v36);
        TEXTRACT(v200, v86, v202, v203);
        // pto: %up_dot_inline35801__tile_l0_b
        ;
        Tile<TileType::Right, int8_t, 256, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v204 = Tile<TileType::Right, int8_t, 256, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v22, v27);
        // pto: %up_dot_inline35801__tile_l0_b
        ;
        uint64_t v205 = (uint64_t) v10;
        TASSIGN(v204, v205);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        uint16_t v206 = static_cast<uint16_t>(v36);
        uint16_t v207 = static_cast<uint16_t>(v36);
        TEXTRACT(v204, v198, v206, v207);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
        // pto: %6
        ;
        Tile<TileType::Left, int8_t, 16, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal> v208 = Tile<TileType::Left, int8_t, 16, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>(v23, v22);
        // pto: %6
        ;
        uint64_t v209 = (uint64_t) v17;
        TASSIGN(v208, v209);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        uint16_t v210 = static_cast<uint16_t>(v36);
        uint16_t v211 = static_cast<uint16_t>(v22);
        TEXTRACT(v208, v86, v210, v211);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        // pto: %7
        ;
        Tile<TileType::Right, int8_t, 256, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v212 = Tile<TileType::Right, int8_t, 256, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v22, v27);
        // pto: %7
        ;
        uint64_t v213 = (uint64_t) v18;
        TASSIGN(v212, v213);
        uint16_t v214 = static_cast<uint16_t>(v22);
        uint16_t v215 = static_cast<uint16_t>(v36);
        TEXTRACT(v212, v198, v214, v215);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
        if (v197) {
          TMATMUL(v83, v200, v204);
        } else {
          TMATMUL_ACC(v83, v83, v200, v204);
        };
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
        pipe_barrier(PIPE_M);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
        TMATMUL_ACC(v83, v83, v208, v212);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
        // pto: %9
        ;
        Tile<TileType::Mat, int8_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v216 = Tile<TileType::Mat, int8_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v27, v32);
        // pto: %9
        ;
        uint64_t v217 = (uint64_t) v15;
        TASSIGN(v216, v217);
        // pto: %10
        ;
        Tile<TileType::Mat, int8_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v218 = Tile<TileType::Mat, int8_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v27, v32);
        // pto: %10
        ;
        uint64_t v219 = (uint64_t) v16;
        TASSIGN(v218, v219);
        // pto: %11
        ;
        Tile<TileType::Mat, int8_t, 512, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v220 = Tile<TileType::Mat, int8_t, 512, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v32, v27);
        // pto: %11
        ;
        uint64_t v221 = (uint64_t) v15;
        TASSIGN(v220, v221);
        // pto: %12
        ;
        Tile<TileType::Left, int8_t, 16, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal> v222 = Tile<TileType::Left, int8_t, 16, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>(v23, v22);
        // pto: %12
        ;
        uint64_t v223 = (uint64_t) v19;
        TASSIGN(v222, v223);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
        uint16_t v224 = static_cast<uint16_t>(v36);
        uint16_t v225 = static_cast<uint16_t>(v36);
        TEXTRACT(v222, v135, v224, v225);
        // pto: %13
        ;
        Tile<TileType::Right, int8_t, 256, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v226 = Tile<TileType::Right, int8_t, 256, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v22, v27);
        // pto: %13
        ;
        uint64_t v227 = (uint64_t) v10;
        TASSIGN(v226, v227);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
        pipe_barrier(PIPE_MTE1);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        uint16_t v228 = static_cast<uint16_t>(v36);
        uint16_t v229 = static_cast<uint16_t>(v36);
        TEXTRACT(v226, v220, v228, v229);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID4);
        // pto: %14
        ;
        Tile<TileType::Left, int8_t, 16, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal> v230 = Tile<TileType::Left, int8_t, 16, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>(v23, v22);
        // pto: %14
        ;
        uint64_t v231 = (uint64_t) v20;
        TASSIGN(v230, v231);
        uint16_t v232 = static_cast<uint16_t>(v36);
        uint16_t v233 = static_cast<uint16_t>(v22);
        TEXTRACT(v230, v135, v232, v233);
        // pto: %15
        ;
        Tile<TileType::Right, int8_t, 256, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v234 = Tile<TileType::Right, int8_t, 256, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v22, v27);
        // pto: %15
        ;
        uint64_t v235 = (uint64_t) v18;
        TASSIGN(v234, v235);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
        uint16_t v236 = static_cast<uint16_t>(v22);
        uint16_t v237 = static_cast<uint16_t>(v36);
        TEXTRACT(v234, v220, v236, v237);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID5);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID4);
        TMATMUL_ACC(v81, v81, v222, v226);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
        pipe_barrier(PIPE_M);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID5);
        TMATMUL_ACC(v81, v81, v230, v234);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
        // pto: %18
        ;
        Tile<TileType::Mat, int8_t, 512, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v238 = Tile<TileType::Mat, int8_t, 512, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v32, v27);
        // pto: %18
        ;
        uint64_t v239 = (uint64_t) v16;
        TASSIGN(v238, v239);
        // pto: %19
        ;
        Tile<TileType::Left, int8_t, 16, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal> v240 = Tile<TileType::Left, int8_t, 16, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>(v23, v22);
        // pto: %19
        ;
        uint64_t v241 = (uint64_t) v19;
        TASSIGN(v240, v241);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
        uint16_t v242 = static_cast<uint16_t>(v36);
        uint16_t v243 = static_cast<uint16_t>(v36);
        TEXTRACT(v240, v135, v242, v243);
        // pto: %20
        ;
        Tile<TileType::Right, int8_t, 256, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v244 = Tile<TileType::Right, int8_t, 256, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v22, v27);
        // pto: %20
        ;
        uint64_t v245 = (uint64_t) v10;
        TASSIGN(v244, v245);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
        uint16_t v246 = static_cast<uint16_t>(v36);
        uint16_t v247 = static_cast<uint16_t>(v36);
        TEXTRACT(v244, v238, v246, v247);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID6);
        // pto: %21
        ;
        Tile<TileType::Left, int8_t, 16, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal> v248 = Tile<TileType::Left, int8_t, 16, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>(v23, v22);
        // pto: %21
        ;
        uint64_t v249 = (uint64_t) v20;
        TASSIGN(v248, v249);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
        uint16_t v250 = static_cast<uint16_t>(v36);
        uint16_t v251 = static_cast<uint16_t>(v22);
        TEXTRACT(v248, v135, v250, v251);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
        // pto: %22
        ;
        Tile<TileType::Right, int8_t, 256, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v252 = Tile<TileType::Right, int8_t, 256, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v22, v27);
        // pto: %22
        ;
        uint64_t v253 = (uint64_t) v18;
        TASSIGN(v252, v253);
        uint16_t v254 = static_cast<uint16_t>(v22);
        uint16_t v255 = static_cast<uint16_t>(v36);
        TEXTRACT(v252, v238, v254, v255);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID7);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID6);
        TMATMUL_ACC(v83, v83, v240, v244);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        pipe_barrier(PIPE_M);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID7);
        TMATMUL_ACC(v83, v83, v248, v252);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
      };
      set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
      v81.SetValidShape(v23, v27);
      // pto: %69
      ;
      int64_t v256 = v75 < v36 ? v36 : v75;
      // pto: %70
      ;
      int64_t v257 = v78 < v36 ? v36 : v78;
      // pto: %dots_gate_inline35766__iter_v1_pview
      ;
      __gm__ int32_t* v258 = PTOAS__GLOBAL_TENSOR_DATA(v45);
      // pto: %dots_gate_inline35766__iter_v1_pview
      ;
      const int64_t v259 = 0;
      // pto: %dots_gate_inline35766__iter_v1_pview
      ;
      const int64_t v260 = 256;
      // pto: %dots_gate_inline35766__iter_v1_pview
      ;
      pto::Shape<1, 1, 1, 1, 128> v261 = pto::Shape<1, 1, 1, 1, 128>();
      // pto: %dots_gate_inline35766__iter_v1_pview
      ;
      pto::Stride<256, 256, 256, 256, 1> v262 = pto::Stride<256, 256, 256, 256, 1>();
      // pto: %dots_gate_inline35766__iter_v1_pview
      ;
      GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 128>, pto::Stride<256, 256, 256, 256, 1>, pto::Layout::ND> v263 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 128>, pto::Stride<256, 256, 256, 256, 1>, pto::Layout::ND>(v258 + (v259 + v256 * v260 + v257), v261, v262);
      wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
      pipe_barrier(PIPE_FIX);
      TSTORE(v263, v81);
      v83.SetValidShape(v23, v27);
      // pto: %dots_up_inline35767__iter_v1_pview
      ;
      __gm__ int32_t* v264 = PTOAS__GLOBAL_TENSOR_DATA(v53);
      // pto: %dots_up_inline35767__iter_v1_pview
      ;
      const int64_t v265 = 0;
      // pto: %dots_up_inline35767__iter_v1_pview
      ;
      const int64_t v266 = 256;
      // pto: %dots_up_inline35767__iter_v1_pview
      ;
      pto::Shape<1, 1, 1, 1, 128> v267 = pto::Shape<1, 1, 1, 1, 128>();
      // pto: %dots_up_inline35767__iter_v1_pview
      ;
      pto::Stride<256, 256, 256, 256, 1> v268 = pto::Stride<256, 256, 256, 256, 1>();
      // pto: %dots_up_inline35767__iter_v1_pview
      ;
      GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 128>, pto::Stride<256, 256, 256, 256, 1>, pto::Layout::ND> v269 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 128>, pto::Stride<256, 256, 256, 256, 1>, pto::Layout::ND>(v264 + (v265 + v256 * v266 + v257), v267, v268);
      TSTORE(v269, v83);
      set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    };
  }
  wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
  wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
  wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
  wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  #endif // __DAV_CUBE__

  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}

static __aicore__ void draft_tp8_gate_up_channel_shards_aiv(__gm__ int32_t* v1, __gm__ int32_t* v2, __gm__ int32_t* v3, __gm__ int8_t* v4, __gm__ int8_t* v5, __gm__ int8_t* v6, int32_t v7, int32_t v8, int32_t v9) {
  using T = float;

  #if defined(__DAV_VEC__)
  set_mask_norm();
  set_vector_mask(-1, -1);
  // pto: %c0_i64
  const int64_t v10 = 0;
  // pto: %c40_index
  const int64_t v11 = 40;
  // pto: %c256_index
  const int64_t v12 = 256;
  // pto: %c1_index
  const int64_t v13 = 1;
  // pto: %c8_index
  const int64_t v14 = 8;
  // pto: %c128_index
  const int64_t v15 = 128;
  // pto: %c0_index
  const int64_t v16 = 0;
  // pto: %c80_index
  const int64_t v17 = 80;
  // pto: %c24_index
  const int64_t v18 = 24;
  // pto: %c2_index
  const int64_t v19 = 2;
  // pto: %c0_i32
  const int32_t v20 = 0;
  // pto: %dots_gate_inline35766__ssa_v0_view
  const int64_t v21 = 1;
  // pto: %dots_gate_inline35766__ssa_v0_view
  const int64_t v22 = 1;
  // pto: %dots_gate_inline35766__ssa_v0_view
  const int64_t v23 = 1;
  // pto: %dots_gate_inline35766__ssa_v0_view
  int64_t v24 = v11 * v12;
  // pto: %dots_gate_inline35766__ssa_v0_view
  int64_t v25 = v23 * v24;
  // pto: %dots_gate_inline35766__ssa_v0_view
  pto::Shape<1, 1, 1, -1, -1> v26 = pto::Shape<1, 1, 1, -1, -1>(v21, v22, v23, v11, v12);
  // pto: %dots_gate_inline35766__ssa_v0_view
  pto::Stride<-1, -1, -1, -1, -1> v27 = pto::Stride<-1, -1, -1, -1, -1>(v22 * v25, v25, v24, v12, v13);
  // pto: %dots_gate_inline35766__ssa_v0_view
  GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v28 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v26, v27);
  // pto: %dots_up_inline35767__ssa_v0_view
  const int64_t v29 = 1;
  // pto: %dots_up_inline35767__ssa_v0_view
  const int64_t v30 = 1;
  // pto: %dots_up_inline35767__ssa_v0_view
  const int64_t v31 = 1;
  // pto: %dots_up_inline35767__ssa_v0_view
  int64_t v32 = v11 * v12;
  // pto: %dots_up_inline35767__ssa_v0_view
  int64_t v33 = v31 * v32;
  // pto: %dots_up_inline35767__ssa_v0_view
  pto::Shape<1, 1, 1, -1, -1> v34 = pto::Shape<1, 1, 1, -1, -1>(v29, v30, v31, v11, v12);
  // pto: %dots_up_inline35767__ssa_v0_view
  pto::Stride<-1, -1, -1, -1, -1> v35 = pto::Stride<-1, -1, -1, -1, -1>(v30 * v33, v33, v32, v12, v13);
  // pto: %dots_up_inline35767__ssa_v0_view
  GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v36 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v34, v35);
  // pto: %subblock_idx, %1
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  if ((int64_t) v9 == v16) {
    // pto: %block_inline35795__ssa_v0
    ;
    for (int64_t v37 = (int64_t) v7; v37 < v17; v37 += v18) {
      // pto: %2
      ;
      const int64_t v38 = 1;
      // pto: %2
      ;
      const int64_t v39 = 0;
      // pto: %2
      ;
      int64_t v40 = v37 / v19;
      // pto: %2
      ;
      bool v41 = v37 < v39;
      // pto: %2
      ;
      bool v42 = v19 < v39;
      // pto: %2
      ;
      bool v43 = v41 == v42;
      // pto: %2
      ;
      int64_t v44 = v37 % v19 != v39 && v41 != v42 ? v40 - v38 : v40;
      // pto: %3
      ;
      int64_t v45 = v37 % v19;
      // pto: %4, %5, %6
      ;
      int64_t v46 = v45 < v16 ? (int64_t) ((uint64_t) v45 + (uint64_t) v19) : v45;
      // pto: %7
      ;
      int64_t v47 = (int64_t) ((uint64_t) v46 * (uint64_t) v15);
      // pto: %flat_offset_mul, %expert_inline35799__tile
      ;
      int32_t v48 = expert_for_route(v3,v44);
      // pto: %8, %9
      ;
      if ((int64_t) v48 >= v16) {
      } else {
        // pto: %zeros_inline35806__tile
        ;
        Tile<TileType::Vec, int32_t, 1, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v49 = Tile<TileType::Vec, int32_t, 1, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v13, v15);
        // pto: %zeros_inline35806__tile
        ;
        uint64_t v50 = (uint64_t) v10;
        TASSIGN(v49, v50);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        TEXPANDS(v49, v20);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        // pto: %10
        ;
        int64_t v51 = v44 < v16 ? v16 : v44;
        // pto: %11
        ;
        int64_t v52 = v47 < v16 ? v16 : v47;
        // pto: %dots_gate_inline35766__iter_v1_pview
        ;
        __gm__ int32_t* v53 = PTOAS__GLOBAL_TENSOR_DATA(v28);
        // pto: %dots_gate_inline35766__iter_v1_pview
        ;
        const int64_t v54 = 0;
        // pto: %dots_gate_inline35766__iter_v1_pview
        ;
        const int64_t v55 = 256;
        // pto: %dots_gate_inline35766__iter_v1_pview
        ;
        pto::Shape<1, 1, 1, 1, 128> v56 = pto::Shape<1, 1, 1, 1, 128>();
        // pto: %dots_gate_inline35766__iter_v1_pview
        ;
        pto::Stride<256, 256, 256, 256, 1> v57 = pto::Stride<256, 256, 256, 256, 1>();
        // pto: %dots_gate_inline35766__iter_v1_pview
        ;
        GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 128>, pto::Stride<256, 256, 256, 256, 1>, pto::Layout::ND> v58 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 128>, pto::Stride<256, 256, 256, 256, 1>, pto::Layout::ND>(v53 + (v54 + v51 * v55 + v52), v56, v57);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        TSTORE(v58, v49);
        // pto: %dots_up_inline35767__iter_v1_pview
        ;
        __gm__ int32_t* v59 = PTOAS__GLOBAL_TENSOR_DATA(v36);
        // pto: %dots_up_inline35767__iter_v1_pview
        ;
        const int64_t v60 = 0;
        // pto: %dots_up_inline35767__iter_v1_pview
        ;
        const int64_t v61 = 256;
        // pto: %dots_up_inline35767__iter_v1_pview
        ;
        pto::Shape<1, 1, 1, 1, 128> v62 = pto::Shape<1, 1, 1, 1, 128>();
        // pto: %dots_up_inline35767__iter_v1_pview
        ;
        pto::Stride<256, 256, 256, 256, 1> v63 = pto::Stride<256, 256, 256, 256, 1>();
        // pto: %dots_up_inline35767__iter_v1_pview
        ;
        GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 128>, pto::Stride<256, 256, 256, 256, 1>, pto::Layout::ND> v64 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 1, 128>, pto::Stride<256, 256, 256, 256, 1>, pto::Layout::ND>(v59 + (v60 + v51 * v61 + v52), v62, v63);
        TSTORE(v64, v49);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
      };
    };
  } else {
    // pto: %14
    ;
    for (int64_t v65 = (int64_t) v7; v65 < v17; v65 += v18) {
      // pto: %16
      ;
      const int64_t v66 = 1;
      // pto: %16
      ;
      const int64_t v67 = 0;
      // pto: %16
      ;
      int64_t v68 = v65 / v19;
      // pto: %16
      ;
      bool v69 = v65 < v67;
      // pto: %16
      ;
      bool v70 = v19 < v67;
      // pto: %16
      ;
      bool v71 = v69 == v70;
      // pto: %16
      ;
      int64_t v72 = v65 % v19 != v67 && v69 != v70 ? v68 - v66 : v68;
      // pto: %18, %17
      ;
      int32_t v73 = expert_for_route(v3,v72);
      // pto: %20, %21
      ;
      if ((int64_t) v73 >= v16) {
      } else {
        // pto: %0
        ;
        Tile<TileType::Vec, int32_t, 1, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v74 = Tile<TileType::Vec, int32_t, 1, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v16, v16);
        // pto: %0
        ;
        uint64_t v75 = (uint64_t) v10;
        TASSIGN(v74, v75);
        pipe_barrier(PIPE_V);
        TEXPANDS(v74, v20);
      };
    };
  }
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  #endif // __DAV_VEC__

  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}
// --- Kernel entry point ---

#endif // LOWLAT_UNIT_gate_up
