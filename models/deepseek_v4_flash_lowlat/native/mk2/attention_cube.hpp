// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

// MK2 cube attention and output-projection phases.

#if defined(LOWLAT_UNIT_a_csa_cube)

// Output projection A, reading the resident contiguous NZ root.

namespace phase_a {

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

static __aicore__ void proj_a_mm(__gm__ bfloat16_t* v1, __gm__ bfloat16_t* v2, __gm__ float* v3, int64_t v4, int32_t v5, int32_t v6) {
  using T = float;

  #if defined(__DAV_CUBE__)

  const int64_t v7 = 0;

  const int64_t v8 = 32768;

  const int64_t v9 = 8192;

  const int64_t v10 = 48;

  const int64_t v11 = 4096;

  const int64_t v12 = 1;

  const int64_t v13 = 1024;

  const int64_t v14 = 16;

  const int64_t v15 = 64;

  const int64_t v16 = 0;

  const int64_t v17 = 2;

  const int64_t v18 = 256;

  const int64_t v19 = 6;

  const int64_t v20 = 1;

  const int64_t v21 = 1;

  const int64_t v22 = 1;

  int64_t v23 = v10 * v11;

  int64_t v24 = v22 * v23;

  pto::Shape<1, 1, 1, -1, -1> v25 = pto::Shape<1, 1, 1, -1, -1>(v20, v21, v22, v10, v11);

  pto::Stride<-1, -1, -1, -1, -1> v26 = pto::Stride<-1, -1, -1, -1, -1>(v21 * v24, v24, v23, v11, v12);

  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v27 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v25, v26);

  const int64_t v28 = 1;

  const int64_t v29 = 1;

  const int64_t v30 = 1;

  int64_t v31 = v14 * v13;

  int64_t v32 = v30 * v31;

  pto::Shape<1, 1, 1, -1, -1> v33 = pto::Shape<1, 1, 1, -1, -1>(v28, v29, v30, v14, v13);

  pto::Stride<-1, -1, -1, -1, -1> v34 = pto::Stride<-1, -1, -1, -1, -1>(v29 * v32, v32, v31, v13, v12);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v35 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v3, v33, v34);

  int64_t v36 = (int64_t) ((uint64_t) ((int64_t) v5) * (uint64_t) v15);

  Tile<TileType::Acc, float, 16, 64, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Null> v37 = Tile<TileType::Acc, float, 16, 64, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Null>(v14, v15);

  uint64_t v38 = (uint64_t) v7;
  TASSIGN(v37, v38);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  for (int64_t v39 = v16; v39 < v14; v39 += v17) {

    ;
    int64_t v40 = (int64_t) ((uint64_t) v39 * (uint64_t) v18);

    ;
    int64_t v41 = (int64_t) ((uint64_t) v40 + (uint64_t) v18);

    ;
    Tile<TileType::Mat, bfloat16_t, 16, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v42 = Tile<TileType::Mat, bfloat16_t, 16, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v19, v18);

    ;
    uint64_t v43 = (uint64_t) v7;
    TASSIGN(v42, v43);

    ;
    int64_t v44 = v4 < v16 ? v16 : v4;

    ;
    int64_t v45 = v40 < v16 ? v16 : v40;

    ;
    __gm__ bfloat16_t* v46 = PTOAS__GLOBAL_TENSOR_DATA(v27);

    ;
    const int64_t v47 = 0;

    ;
    const int64_t v48 = 4096;

    ;
    pto::Shape<1, 1, 1, 6, 256> v49 = pto::Shape<1, 1, 1, 6, 256>();

    ;
    pto::Stride<24576, 24576, 24576, 4096, 1> v50 = pto::Stride<24576, 24576, 24576, 4096, 1>();

    ;
    GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 6, 256>, pto::Stride<24576, 24576, 24576, 4096, 1>, pto::Layout::ND> v51 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 6, 256>, pto::Stride<24576, 24576, 24576, 4096, 1>, pto::Layout::ND>(v46 + (v47 + v44 * v48 + v45), v49, v50);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    TLOAD(v42, v51);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

    ;
    Tile<TileType::Left, bfloat16_t, 16, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal> v52 = Tile<TileType::Left, bfloat16_t, 16, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>(v19, v18);

    ;
    uint64_t v53 = (uint64_t) v7;
    TASSIGN(v52, v53);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    uint16_t v54 = static_cast<uint16_t>(v16);
    uint16_t v55 = static_cast<uint16_t>(v16);
    TEXTRACT(v52, v42, v54, v55);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);

    ;
    Tile<TileType::Mat, bfloat16_t, 16, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v56 = Tile<TileType::Mat, bfloat16_t, 16, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v19, v18);

    ;
    uint64_t v57 = (uint64_t) v8;
    TASSIGN(v56, v57);

    ;
    int64_t v58 = v41 < v16 ? v16 : v41;

    ;
    __gm__ bfloat16_t* v59 = PTOAS__GLOBAL_TENSOR_DATA(v27);

    ;
    const int64_t v60 = 0;

    ;
    const int64_t v61 = 4096;

    ;
    pto::Shape<1, 1, 1, 6, 256> v62 = pto::Shape<1, 1, 1, 6, 256>();

    ;
    pto::Stride<24576, 24576, 24576, 4096, 1> v63 = pto::Stride<24576, 24576, 24576, 4096, 1>();

    ;
    GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 6, 256>, pto::Stride<24576, 24576, 24576, 4096, 1>, pto::Layout::ND> v64 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 6, 256>, pto::Stride<24576, 24576, 24576, 4096, 1>, pto::Layout::ND>(v59 + (v60 + v44 * v61 + v58), v62, v63);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    TLOAD(v56, v64);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);

    ;
    Tile<TileType::Left, bfloat16_t, 16, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal> v65 = Tile<TileType::Left, bfloat16_t, 16, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>(v19, v18);

    ;
    uint64_t v66 = (uint64_t) v9;
    TASSIGN(v65, v66);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    uint16_t v67 = static_cast<uint16_t>(v16);
    uint16_t v68 = static_cast<uint16_t>(v16);
    TEXTRACT(v65, v56, v67, v68);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);

    ;
    const int64_t v69 = 1;

    ;
    const int64_t v70 = 1;

    ;
    const int64_t v71 = 1;

    ;
    int64_t v72 = v13 * v11;

    ;
    int64_t v73 = v71 * v72;

    ;
    pto::Shape<1, 1, 1, -1, -1> v74 = pto::Shape<1, 1, 1, -1, -1>(v69, v70, v71, v13, v11);

    ;
    pto::Stride<-1, -1, -1, -1, -1> v75 = pto::Stride<-1, -1, -1, -1, -1>(v70 * v73, v73, v72, v11, v12);

    ;
    GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v76 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v74, v75);

    ;
    Tile<TileType::Mat, bfloat16_t, 64, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v77 = Tile<TileType::Mat, bfloat16_t, 64, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v15, v18);

    ;
    uint64_t v78 = (uint64_t) v7;
    TASSIGN(v77, v78);

    ;
    int64_t v79 = v36 < v16 ? v16 : v36;

    ;
    __gm__ bfloat16_t* v80 = PTOAS__GLOBAL_TENSOR_DATA(v76);

    ;
    const int64_t v81 = 0;

    ;
    const int64_t v82 = 4096;

    ;
    pto::Shape<1, 1, 1, 64, 256> v83 = pto::Shape<1, 1, 1, 64, 256>();

    ;
    pto::Stride<262144, 262144, 262144, 4096, 1> v84 = pto::Stride<262144, 262144, 262144, 4096, 1>();

    ;
    GlobalTensor<bfloat16_t,Shape<1,16,4,16,16>,Stride<16384,1024,256,16,1>,Layout::NZ> v85(v80+v5*262144+(v45/256)*16384);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
    TLOAD(v77, v85);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);

    ;
    Tile<TileType::Mat, bfloat16_t, 64, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v86 = Tile<TileType::Mat, bfloat16_t, 64, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v15, v18);

    ;
    uint64_t v87 = (uint64_t) v8;
    TASSIGN(v86, v87);

    ;
    __gm__ bfloat16_t* v88 = PTOAS__GLOBAL_TENSOR_DATA(v76);

    ;
    const int64_t v89 = 0;

    ;
    const int64_t v90 = 4096;

    ;
    pto::Shape<1, 1, 1, 64, 256> v91 = pto::Shape<1, 1, 1, 64, 256>();

    ;
    pto::Stride<262144, 262144, 262144, 4096, 1> v92 = pto::Stride<262144, 262144, 262144, 4096, 1>();

    ;
    GlobalTensor<bfloat16_t,Shape<1,16,4,16,16>,Stride<16384,1024,256,16,1>,Layout::NZ> v93(v88+v5*262144+(v58/256)*16384);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
    TLOAD(v86, v93);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);

    ;
    Tile<TileType::Mat, bfloat16_t, 256, 64, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v94 = Tile<TileType::Mat, bfloat16_t, 256, 64, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v18, v15);

    ;
    uint64_t v95 = (uint64_t) v7;
    TASSIGN(v94, v95);

    ;
    Tile<TileType::Right, bfloat16_t, 256, 64, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v96 = Tile<TileType::Right, bfloat16_t, 256, 64, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v18, v15);

    ;
    uint64_t v97 = (uint64_t) v7;
    TASSIGN(v96, v97);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    uint16_t v98 = static_cast<uint16_t>(v16);
    uint16_t v99 = static_cast<uint16_t>(v16);
    TEXTRACT(v96, v94, v98, v99);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

    ;
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    if (v39 == v16) {
      TMATMUL(v37, v52, v96);
    } else {
      TMATMUL_ACC(v37, v37, v52, v96);
    };
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);

    ;
    Tile<TileType::Mat, bfloat16_t, 256, 64, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v100 = Tile<TileType::Mat, bfloat16_t, 256, 64, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v18, v15);

    ;
    uint64_t v101 = (uint64_t) v8;
    TASSIGN(v100, v101);

    ;
    Tile<TileType::Right, bfloat16_t, 256, 64, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v102 = Tile<TileType::Right, bfloat16_t, 256, 64, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v18, v15);

    ;
    uint64_t v103 = (uint64_t) v8;
    TASSIGN(v102, v103);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
    uint16_t v104 = static_cast<uint16_t>(v16);
    uint16_t v105 = static_cast<uint16_t>(v16);
    TEXTRACT(v102, v100, v104, v105);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    pipe_barrier(PIPE_M);
    TMATMUL_ACC(v37, v37, v65, v102);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  }
  set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);

  int64_t v106 = v36 < v16 ? v16 : v36;

  __gm__ float* v107 = PTOAS__GLOBAL_TENSOR_DATA(v35);

  const int64_t v108 = 0;

  pto::Shape<1, 1, 1, 16, 64> v109 = pto::Shape<1, 1, 1, 16, 64>();

  pto::Stride<16384, 16384, 16384, 1024, 1> v110 = pto::Stride<16384, 16384, 16384, 1024, 1>();

  GlobalTensor<float, pto::Shape<1, 1, 1, 16, 64>, pto::Stride<16384, 16384, 16384, 1024, 1>, pto::Layout::ND> v111 = GlobalTensor<float, pto::Shape<1, 1, 1, 16, 64>, pto::Stride<16384, 16384, 16384, 1024, 1>, pto::Layout::ND>(v107 + (v108 + v106), v109, v110);
  wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
  TSTORE(v111, v37);
  wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  #endif // __DAV_CUBE__

  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}

static __aicore__ inline void enter(__gm__ int64_t* args, int index, int width, int sub, int cohort)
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
    int32_t __pypto_spmd_block_idx = index;
    int32_t __pypto_spmd_block_num = width;

    // Unpack tensor: o_packed_inline36723__ssa_v0
    __gm__ Tensor* o_packed_inline36723__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[17]);
    __gm__ bfloat16_t* o_packed_inline36723__ssa_v0 = reinterpret_cast<__gm__ bfloat16_t*>(o_packed_inline36723__ssa_v0_tensor->buffer.addr) + o_packed_inline36723__ssa_v0_tensor->start_offset;

    // Unpack tensor: group_a_inline37327__ssa_v0
    __gm__ Tensor* group_a_inline37327__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[18]);
    __gm__ bfloat16_t* group_a_inline37327__ssa_v0 = reinterpret_cast<__gm__ bfloat16_t*>(group_a_inline37327__ssa_v0_tensor->buffer.addr) + group_a_inline37327__ssa_v0_tensor->start_offset;

    // Unpack tensor: o_r_pad_inline37330__ssa_v0
    __gm__ Tensor* o_r_pad_inline37330__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[19]);
    __gm__ float* o_r_pad_inline37330__ssa_v0 = reinterpret_cast<__gm__ float*>(o_r_pad_inline37330__ssa_v0_tensor->buffer.addr) + o_r_pad_inline37330__ssa_v0_tensor->start_offset;

    // Unpack scalar: row_base_o_inline37334__ssa_v0
    union { uint64_t u64; int64_t val; } row_base_o_inline37334__ssa_v0_conv;
#if LOWLAT_MK2_ECHO
    row_base_o_inline37334__ssa_v0_conv.u64 = args[34];
#else
    row_base_o_inline37334__ssa_v0_conv.u64 = args[33];
#endif
    int64_t row_base_o_inline37334__ssa_v0 = row_base_o_inline37334__ssa_v0_conv.val;

    // Forward to ptoas-generated function
    proj_a_mm(o_packed_inline36723__ssa_v0, group_a_inline37327__ssa_v0, o_r_pad_inline37330__ssa_v0, row_base_o_inline37334__ssa_v0, __pypto_spmd_block_idx, __pypto_spmd_block_num);
}

}

#endif // LOWLAT_UNIT_a_csa_cube

#if defined(LOWLAT_UNIT_a_csa_last_cube)

// Output projection A, reading the resident contiguous NZ root.

namespace phase_a {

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

static __aicore__ void proj_a_mm(__gm__ bfloat16_t* v1, __gm__ bfloat16_t* v2, __gm__ float* v3, int64_t v4, int32_t v5, int32_t v6) {
  using T = float;

  #if defined(__DAV_CUBE__)

  const int64_t v7 = 0;

  const int64_t v8 = 32768;

  const int64_t v9 = 8192;

  const int64_t v10 = 48;

  const int64_t v11 = 4096;

  const int64_t v12 = 1;

  const int64_t v13 = 1024;

  const int64_t v14 = 16;

  const int64_t v15 = 64;

  const int64_t v16 = 0;

  const int64_t v17 = 2;

  const int64_t v18 = 256;

  const int64_t v19 = 6;

  const int64_t v20 = 1;

  const int64_t v21 = 1;

  const int64_t v22 = 1;

  int64_t v23 = v10 * v11;

  int64_t v24 = v22 * v23;

  pto::Shape<1, 1, 1, -1, -1> v25 = pto::Shape<1, 1, 1, -1, -1>(v20, v21, v22, v10, v11);

  pto::Stride<-1, -1, -1, -1, -1> v26 = pto::Stride<-1, -1, -1, -1, -1>(v21 * v24, v24, v23, v11, v12);

  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v27 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v25, v26);

  const int64_t v28 = 1;

  const int64_t v29 = 1;

  const int64_t v30 = 1;

  int64_t v31 = v14 * v13;

  int64_t v32 = v30 * v31;

  pto::Shape<1, 1, 1, -1, -1> v33 = pto::Shape<1, 1, 1, -1, -1>(v28, v29, v30, v14, v13);

  pto::Stride<-1, -1, -1, -1, -1> v34 = pto::Stride<-1, -1, -1, -1, -1>(v29 * v32, v32, v31, v13, v12);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v35 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v3, v33, v34);

  int64_t v36 = (int64_t) ((uint64_t) ((int64_t) v5) * (uint64_t) v15);

  Tile<TileType::Acc, float, 16, 64, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Null> v37 = Tile<TileType::Acc, float, 16, 64, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Null>(v14, v15);

  uint64_t v38 = (uint64_t) v7;
  TASSIGN(v37, v38);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  for (int64_t v39 = v16; v39 < v14; v39 += v17) {

    ;
    int64_t v40 = (int64_t) ((uint64_t) v39 * (uint64_t) v18);

    ;
    int64_t v41 = (int64_t) ((uint64_t) v40 + (uint64_t) v18);

    ;
    Tile<TileType::Mat, bfloat16_t, 16, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v42 = Tile<TileType::Mat, bfloat16_t, 16, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v19, v18);

    ;
    uint64_t v43 = (uint64_t) v7;
    TASSIGN(v42, v43);

    ;
    int64_t v44 = v4 < v16 ? v16 : v4;

    ;
    int64_t v45 = v40 < v16 ? v16 : v40;

    ;
    __gm__ bfloat16_t* v46 = PTOAS__GLOBAL_TENSOR_DATA(v27);

    ;
    const int64_t v47 = 0;

    ;
    const int64_t v48 = 4096;

    ;
    pto::Shape<1, 1, 1, 6, 256> v49 = pto::Shape<1, 1, 1, 6, 256>();

    ;
    pto::Stride<24576, 24576, 24576, 4096, 1> v50 = pto::Stride<24576, 24576, 24576, 4096, 1>();

    ;
    GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 6, 256>, pto::Stride<24576, 24576, 24576, 4096, 1>, pto::Layout::ND> v51 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 6, 256>, pto::Stride<24576, 24576, 24576, 4096, 1>, pto::Layout::ND>(v46 + (v47 + v44 * v48 + v45), v49, v50);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    TLOAD(v42, v51);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

    ;
    Tile<TileType::Left, bfloat16_t, 16, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal> v52 = Tile<TileType::Left, bfloat16_t, 16, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>(v19, v18);

    ;
    uint64_t v53 = (uint64_t) v7;
    TASSIGN(v52, v53);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    uint16_t v54 = static_cast<uint16_t>(v16);
    uint16_t v55 = static_cast<uint16_t>(v16);
    TEXTRACT(v52, v42, v54, v55);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);

    ;
    Tile<TileType::Mat, bfloat16_t, 16, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v56 = Tile<TileType::Mat, bfloat16_t, 16, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v19, v18);

    ;
    uint64_t v57 = (uint64_t) v8;
    TASSIGN(v56, v57);

    ;
    int64_t v58 = v41 < v16 ? v16 : v41;

    ;
    __gm__ bfloat16_t* v59 = PTOAS__GLOBAL_TENSOR_DATA(v27);

    ;
    const int64_t v60 = 0;

    ;
    const int64_t v61 = 4096;

    ;
    pto::Shape<1, 1, 1, 6, 256> v62 = pto::Shape<1, 1, 1, 6, 256>();

    ;
    pto::Stride<24576, 24576, 24576, 4096, 1> v63 = pto::Stride<24576, 24576, 24576, 4096, 1>();

    ;
    GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 6, 256>, pto::Stride<24576, 24576, 24576, 4096, 1>, pto::Layout::ND> v64 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 6, 256>, pto::Stride<24576, 24576, 24576, 4096, 1>, pto::Layout::ND>(v59 + (v60 + v44 * v61 + v58), v62, v63);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    TLOAD(v56, v64);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);

    ;
    Tile<TileType::Left, bfloat16_t, 16, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal> v65 = Tile<TileType::Left, bfloat16_t, 16, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>(v19, v18);

    ;
    uint64_t v66 = (uint64_t) v9;
    TASSIGN(v65, v66);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    uint16_t v67 = static_cast<uint16_t>(v16);
    uint16_t v68 = static_cast<uint16_t>(v16);
    TEXTRACT(v65, v56, v67, v68);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);

    ;
    const int64_t v69 = 1;

    ;
    const int64_t v70 = 1;

    ;
    const int64_t v71 = 1;

    ;
    int64_t v72 = v13 * v11;

    ;
    int64_t v73 = v71 * v72;

    ;
    pto::Shape<1, 1, 1, -1, -1> v74 = pto::Shape<1, 1, 1, -1, -1>(v69, v70, v71, v13, v11);

    ;
    pto::Stride<-1, -1, -1, -1, -1> v75 = pto::Stride<-1, -1, -1, -1, -1>(v70 * v73, v73, v72, v11, v12);

    ;
    GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v76 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v74, v75);

    ;
    Tile<TileType::Mat, bfloat16_t, 64, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v77 = Tile<TileType::Mat, bfloat16_t, 64, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v15, v18);

    ;
    uint64_t v78 = (uint64_t) v7;
    TASSIGN(v77, v78);

    ;
    int64_t v79 = v36 < v16 ? v16 : v36;

    ;
    __gm__ bfloat16_t* v80 = PTOAS__GLOBAL_TENSOR_DATA(v76);

    ;
    const int64_t v81 = 0;

    ;
    const int64_t v82 = 4096;

    ;
    pto::Shape<1, 1, 1, 64, 256> v83 = pto::Shape<1, 1, 1, 64, 256>();

    ;
    pto::Stride<262144, 262144, 262144, 4096, 1> v84 = pto::Stride<262144, 262144, 262144, 4096, 1>();

    ;
    GlobalTensor<bfloat16_t,Shape<1,16,4,16,16>,Stride<16384,1024,256,16,1>,Layout::NZ> v85(v80+v5*262144+(v45/256)*16384);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
    TLOAD(v77, v85);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);

    ;
    Tile<TileType::Mat, bfloat16_t, 64, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v86 = Tile<TileType::Mat, bfloat16_t, 64, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v15, v18);

    ;
    uint64_t v87 = (uint64_t) v8;
    TASSIGN(v86, v87);

    ;
    __gm__ bfloat16_t* v88 = PTOAS__GLOBAL_TENSOR_DATA(v76);

    ;
    const int64_t v89 = 0;

    ;
    const int64_t v90 = 4096;

    ;
    pto::Shape<1, 1, 1, 64, 256> v91 = pto::Shape<1, 1, 1, 64, 256>();

    ;
    pto::Stride<262144, 262144, 262144, 4096, 1> v92 = pto::Stride<262144, 262144, 262144, 4096, 1>();

    ;
    GlobalTensor<bfloat16_t,Shape<1,16,4,16,16>,Stride<16384,1024,256,16,1>,Layout::NZ> v93(v88+v5*262144+(v58/256)*16384);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
    TLOAD(v86, v93);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);

    ;
    Tile<TileType::Mat, bfloat16_t, 256, 64, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v94 = Tile<TileType::Mat, bfloat16_t, 256, 64, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v18, v15);

    ;
    uint64_t v95 = (uint64_t) v7;
    TASSIGN(v94, v95);

    ;
    Tile<TileType::Right, bfloat16_t, 256, 64, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v96 = Tile<TileType::Right, bfloat16_t, 256, 64, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v18, v15);

    ;
    uint64_t v97 = (uint64_t) v7;
    TASSIGN(v96, v97);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    uint16_t v98 = static_cast<uint16_t>(v16);
    uint16_t v99 = static_cast<uint16_t>(v16);
    TEXTRACT(v96, v94, v98, v99);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

    ;
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    if (v39 == v16) {
      TMATMUL(v37, v52, v96);
    } else {
      TMATMUL_ACC(v37, v37, v52, v96);
    };
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);

    ;
    Tile<TileType::Mat, bfloat16_t, 256, 64, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v100 = Tile<TileType::Mat, bfloat16_t, 256, 64, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v18, v15);

    ;
    uint64_t v101 = (uint64_t) v8;
    TASSIGN(v100, v101);

    ;
    Tile<TileType::Right, bfloat16_t, 256, 64, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v102 = Tile<TileType::Right, bfloat16_t, 256, 64, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v18, v15);

    ;
    uint64_t v103 = (uint64_t) v8;
    TASSIGN(v102, v103);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
    uint16_t v104 = static_cast<uint16_t>(v16);
    uint16_t v105 = static_cast<uint16_t>(v16);
    TEXTRACT(v102, v100, v104, v105);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    pipe_barrier(PIPE_M);
    TMATMUL_ACC(v37, v37, v65, v102);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  }
  set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);

  int64_t v106 = v36 < v16 ? v16 : v36;

  __gm__ float* v107 = PTOAS__GLOBAL_TENSOR_DATA(v35);

  const int64_t v108 = 0;

  pto::Shape<1, 1, 1, 16, 64> v109 = pto::Shape<1, 1, 1, 16, 64>();

  pto::Stride<16384, 16384, 16384, 1024, 1> v110 = pto::Stride<16384, 16384, 16384, 1024, 1>();

  GlobalTensor<float, pto::Shape<1, 1, 1, 16, 64>, pto::Stride<16384, 16384, 16384, 1024, 1>, pto::Layout::ND> v111 = GlobalTensor<float, pto::Shape<1, 1, 1, 16, 64>, pto::Stride<16384, 16384, 16384, 1024, 1>, pto::Layout::ND>(v107 + (v108 + v106), v109, v110);
  wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
  TSTORE(v111, v37);
  wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  #endif // __DAV_CUBE__

  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}

static __aicore__ inline void enter(__gm__ int64_t* args, int index, int width, int sub, int cohort)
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
    int32_t __pypto_spmd_block_idx = index;
    int32_t __pypto_spmd_block_num = width;

    // Unpack tensor: o_packed_inline36723__ssa_v0
    __gm__ Tensor* o_packed_inline36723__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[17]);
    __gm__ bfloat16_t* o_packed_inline36723__ssa_v0 = reinterpret_cast<__gm__ bfloat16_t*>(o_packed_inline36723__ssa_v0_tensor->buffer.addr) + o_packed_inline36723__ssa_v0_tensor->start_offset;

    // Unpack tensor: group_a_inline37327__ssa_v0
    __gm__ Tensor* group_a_inline37327__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[18]);
    __gm__ bfloat16_t* group_a_inline37327__ssa_v0 = reinterpret_cast<__gm__ bfloat16_t*>(group_a_inline37327__ssa_v0_tensor->buffer.addr) + group_a_inline37327__ssa_v0_tensor->start_offset;

    // Unpack tensor: o_r_pad_inline37330__ssa_v0
    __gm__ Tensor* o_r_pad_inline37330__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[19]);
    __gm__ float* o_r_pad_inline37330__ssa_v0 = reinterpret_cast<__gm__ float*>(o_r_pad_inline37330__ssa_v0_tensor->buffer.addr) + o_r_pad_inline37330__ssa_v0_tensor->start_offset;

    // Unpack scalar: row_base_o_inline37334__ssa_v0
    union { uint64_t u64; int64_t val; } row_base_o_inline37334__ssa_v0_conv;
    row_base_o_inline37334__ssa_v0_conv.u64 = args[33];
    int64_t row_base_o_inline37334__ssa_v0 = row_base_o_inline37334__ssa_v0_conv.val;

    // Forward to ptoas-generated function
    proj_a_mm(o_packed_inline36723__ssa_v0, group_a_inline37327__ssa_v0, o_r_pad_inline37330__ssa_v0, row_base_o_inline37334__ssa_v0, __pypto_spmd_block_idx, __pypto_spmd_block_num);
}

}

#endif // LOWLAT_UNIT_a_csa_last_cube

#if defined(LOWLAT_UNIT_a_hca_cube)

// Output projection A, reading the resident contiguous NZ root.

namespace phase_a {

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

static __aicore__ void proj_a_mm(__gm__ bfloat16_t* v1, __gm__ bfloat16_t* v2, __gm__ float* v3, int64_t v4, int32_t v5, int32_t v6) {
  using T = float;

  #if defined(__DAV_CUBE__)

  const int64_t v7 = 0;

  const int64_t v8 = 32768;

  const int64_t v9 = 8192;

  const int64_t v10 = 48;

  const int64_t v11 = 4096;

  const int64_t v12 = 1;

  const int64_t v13 = 1024;

  const int64_t v14 = 16;

  const int64_t v15 = 64;

  const int64_t v16 = 0;

  const int64_t v17 = 2;

  const int64_t v18 = 256;

  const int64_t v19 = 6;

  const int64_t v20 = 1;

  const int64_t v21 = 1;

  const int64_t v22 = 1;

  int64_t v23 = v10 * v11;

  int64_t v24 = v22 * v23;

  pto::Shape<1, 1, 1, -1, -1> v25 = pto::Shape<1, 1, 1, -1, -1>(v20, v21, v22, v10, v11);

  pto::Stride<-1, -1, -1, -1, -1> v26 = pto::Stride<-1, -1, -1, -1, -1>(v21 * v24, v24, v23, v11, v12);

  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v27 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v25, v26);

  const int64_t v28 = 1;

  const int64_t v29 = 1;

  const int64_t v30 = 1;

  int64_t v31 = v14 * v13;

  int64_t v32 = v30 * v31;

  pto::Shape<1, 1, 1, -1, -1> v33 = pto::Shape<1, 1, 1, -1, -1>(v28, v29, v30, v14, v13);

  pto::Stride<-1, -1, -1, -1, -1> v34 = pto::Stride<-1, -1, -1, -1, -1>(v29 * v32, v32, v31, v13, v12);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v35 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v3, v33, v34);

  int64_t v36 = (int64_t) ((uint64_t) ((int64_t) v5) * (uint64_t) v15);

  Tile<TileType::Acc, float, 16, 64, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Null> v37 = Tile<TileType::Acc, float, 16, 64, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Null>(v14, v15);

  uint64_t v38 = (uint64_t) v7;
  TASSIGN(v37, v38);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  for (int64_t v39 = v16; v39 < v14; v39 += v17) {

    ;
    int64_t v40 = (int64_t) ((uint64_t) v39 * (uint64_t) v18);

    ;
    int64_t v41 = (int64_t) ((uint64_t) v40 + (uint64_t) v18);

    ;
    Tile<TileType::Mat, bfloat16_t, 16, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v42 = Tile<TileType::Mat, bfloat16_t, 16, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v19, v18);

    ;
    uint64_t v43 = (uint64_t) v7;
    TASSIGN(v42, v43);

    ;
    int64_t v44 = v4 < v16 ? v16 : v4;

    ;
    int64_t v45 = v40 < v16 ? v16 : v40;

    ;
    __gm__ bfloat16_t* v46 = PTOAS__GLOBAL_TENSOR_DATA(v27);

    ;
    const int64_t v47 = 0;

    ;
    const int64_t v48 = 4096;

    ;
    pto::Shape<1, 1, 1, 6, 256> v49 = pto::Shape<1, 1, 1, 6, 256>();

    ;
    pto::Stride<24576, 24576, 24576, 4096, 1> v50 = pto::Stride<24576, 24576, 24576, 4096, 1>();

    ;
    GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 6, 256>, pto::Stride<24576, 24576, 24576, 4096, 1>, pto::Layout::ND> v51 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 6, 256>, pto::Stride<24576, 24576, 24576, 4096, 1>, pto::Layout::ND>(v46 + (v47 + v44 * v48 + v45), v49, v50);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    TLOAD(v42, v51);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

    ;
    Tile<TileType::Left, bfloat16_t, 16, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal> v52 = Tile<TileType::Left, bfloat16_t, 16, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>(v19, v18);

    ;
    uint64_t v53 = (uint64_t) v7;
    TASSIGN(v52, v53);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    uint16_t v54 = static_cast<uint16_t>(v16);
    uint16_t v55 = static_cast<uint16_t>(v16);
    TEXTRACT(v52, v42, v54, v55);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);

    ;
    Tile<TileType::Mat, bfloat16_t, 16, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v56 = Tile<TileType::Mat, bfloat16_t, 16, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v19, v18);

    ;
    uint64_t v57 = (uint64_t) v8;
    TASSIGN(v56, v57);

    ;
    int64_t v58 = v41 < v16 ? v16 : v41;

    ;
    __gm__ bfloat16_t* v59 = PTOAS__GLOBAL_TENSOR_DATA(v27);

    ;
    const int64_t v60 = 0;

    ;
    const int64_t v61 = 4096;

    ;
    pto::Shape<1, 1, 1, 6, 256> v62 = pto::Shape<1, 1, 1, 6, 256>();

    ;
    pto::Stride<24576, 24576, 24576, 4096, 1> v63 = pto::Stride<24576, 24576, 24576, 4096, 1>();

    ;
    GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 6, 256>, pto::Stride<24576, 24576, 24576, 4096, 1>, pto::Layout::ND> v64 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 6, 256>, pto::Stride<24576, 24576, 24576, 4096, 1>, pto::Layout::ND>(v59 + (v60 + v44 * v61 + v58), v62, v63);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    TLOAD(v56, v64);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);

    ;
    Tile<TileType::Left, bfloat16_t, 16, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal> v65 = Tile<TileType::Left, bfloat16_t, 16, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>(v19, v18);

    ;
    uint64_t v66 = (uint64_t) v9;
    TASSIGN(v65, v66);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    uint16_t v67 = static_cast<uint16_t>(v16);
    uint16_t v68 = static_cast<uint16_t>(v16);
    TEXTRACT(v65, v56, v67, v68);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);

    ;
    const int64_t v69 = 1;

    ;
    const int64_t v70 = 1;

    ;
    const int64_t v71 = 1;

    ;
    int64_t v72 = v13 * v11;

    ;
    int64_t v73 = v71 * v72;

    ;
    pto::Shape<1, 1, 1, -1, -1> v74 = pto::Shape<1, 1, 1, -1, -1>(v69, v70, v71, v13, v11);

    ;
    pto::Stride<-1, -1, -1, -1, -1> v75 = pto::Stride<-1, -1, -1, -1, -1>(v70 * v73, v73, v72, v11, v12);

    ;
    GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v76 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v74, v75);

    ;
    Tile<TileType::Mat, bfloat16_t, 64, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v77 = Tile<TileType::Mat, bfloat16_t, 64, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v15, v18);

    ;
    uint64_t v78 = (uint64_t) v7;
    TASSIGN(v77, v78);

    ;
    int64_t v79 = v36 < v16 ? v16 : v36;

    ;
    __gm__ bfloat16_t* v80 = PTOAS__GLOBAL_TENSOR_DATA(v76);

    ;
    const int64_t v81 = 0;

    ;
    const int64_t v82 = 4096;

    ;
    pto::Shape<1, 1, 1, 64, 256> v83 = pto::Shape<1, 1, 1, 64, 256>();

    ;
    pto::Stride<262144, 262144, 262144, 4096, 1> v84 = pto::Stride<262144, 262144, 262144, 4096, 1>();

    ;
    GlobalTensor<bfloat16_t,Shape<1,16,4,16,16>,Stride<16384,1024,256,16,1>,Layout::NZ> v85(v80+v5*262144+(v45/256)*16384);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
    TLOAD(v77, v85);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);

    ;
    Tile<TileType::Mat, bfloat16_t, 64, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v86 = Tile<TileType::Mat, bfloat16_t, 64, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v15, v18);

    ;
    uint64_t v87 = (uint64_t) v8;
    TASSIGN(v86, v87);

    ;
    __gm__ bfloat16_t* v88 = PTOAS__GLOBAL_TENSOR_DATA(v76);

    ;
    const int64_t v89 = 0;

    ;
    const int64_t v90 = 4096;

    ;
    pto::Shape<1, 1, 1, 64, 256> v91 = pto::Shape<1, 1, 1, 64, 256>();

    ;
    pto::Stride<262144, 262144, 262144, 4096, 1> v92 = pto::Stride<262144, 262144, 262144, 4096, 1>();

    ;
    GlobalTensor<bfloat16_t,Shape<1,16,4,16,16>,Stride<16384,1024,256,16,1>,Layout::NZ> v93(v88+v5*262144+(v58/256)*16384);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
    TLOAD(v86, v93);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);

    ;
    Tile<TileType::Mat, bfloat16_t, 256, 64, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v94 = Tile<TileType::Mat, bfloat16_t, 256, 64, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v18, v15);

    ;
    uint64_t v95 = (uint64_t) v7;
    TASSIGN(v94, v95);

    ;
    Tile<TileType::Right, bfloat16_t, 256, 64, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v96 = Tile<TileType::Right, bfloat16_t, 256, 64, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v18, v15);

    ;
    uint64_t v97 = (uint64_t) v7;
    TASSIGN(v96, v97);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    uint16_t v98 = static_cast<uint16_t>(v16);
    uint16_t v99 = static_cast<uint16_t>(v16);
    TEXTRACT(v96, v94, v98, v99);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

    ;
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    if (v39 == v16) {
      TMATMUL(v37, v52, v96);
    } else {
      TMATMUL_ACC(v37, v37, v52, v96);
    };
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);

    ;
    Tile<TileType::Mat, bfloat16_t, 256, 64, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v100 = Tile<TileType::Mat, bfloat16_t, 256, 64, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v18, v15);

    ;
    uint64_t v101 = (uint64_t) v8;
    TASSIGN(v100, v101);

    ;
    Tile<TileType::Right, bfloat16_t, 256, 64, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v102 = Tile<TileType::Right, bfloat16_t, 256, 64, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v18, v15);

    ;
    uint64_t v103 = (uint64_t) v8;
    TASSIGN(v102, v103);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
    uint16_t v104 = static_cast<uint16_t>(v16);
    uint16_t v105 = static_cast<uint16_t>(v16);
    TEXTRACT(v102, v100, v104, v105);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    pipe_barrier(PIPE_M);
    TMATMUL_ACC(v37, v37, v65, v102);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  }
  set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);

  int64_t v106 = v36 < v16 ? v16 : v36;

  __gm__ float* v107 = PTOAS__GLOBAL_TENSOR_DATA(v35);

  const int64_t v108 = 0;

  pto::Shape<1, 1, 1, 16, 64> v109 = pto::Shape<1, 1, 1, 16, 64>();

  pto::Stride<16384, 16384, 16384, 1024, 1> v110 = pto::Stride<16384, 16384, 16384, 1024, 1>();

  GlobalTensor<float, pto::Shape<1, 1, 1, 16, 64>, pto::Stride<16384, 16384, 16384, 1024, 1>, pto::Layout::ND> v111 = GlobalTensor<float, pto::Shape<1, 1, 1, 16, 64>, pto::Stride<16384, 16384, 16384, 1024, 1>, pto::Layout::ND>(v107 + (v108 + v106), v109, v110);
  wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
  TSTORE(v111, v37);
  wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  #endif // __DAV_CUBE__

  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}

static __aicore__ inline void enter(__gm__ int64_t* args, int index, int width, int sub, int cohort)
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
    int32_t __pypto_spmd_block_idx = index;
    int32_t __pypto_spmd_block_num = width;

    // Unpack tensor: o_packed_inline36723__ssa_v0
    __gm__ Tensor* o_packed_inline36723__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[16]);
    __gm__ bfloat16_t* o_packed_inline36723__ssa_v0 = reinterpret_cast<__gm__ bfloat16_t*>(o_packed_inline36723__ssa_v0_tensor->buffer.addr) + o_packed_inline36723__ssa_v0_tensor->start_offset;

    // Unpack tensor: group_a_inline37327__ssa_v0
    __gm__ Tensor* group_a_inline37327__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[17]);
    __gm__ bfloat16_t* group_a_inline37327__ssa_v0 = reinterpret_cast<__gm__ bfloat16_t*>(group_a_inline37327__ssa_v0_tensor->buffer.addr) + group_a_inline37327__ssa_v0_tensor->start_offset;

    // Unpack tensor: o_r_pad_inline37330__ssa_v0
    __gm__ Tensor* o_r_pad_inline37330__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[18]);
    __gm__ float* o_r_pad_inline37330__ssa_v0 = reinterpret_cast<__gm__ float*>(o_r_pad_inline37330__ssa_v0_tensor->buffer.addr) + o_r_pad_inline37330__ssa_v0_tensor->start_offset;

    // Unpack scalar: row_base_o_inline37334__ssa_v0
    union { uint64_t u64; int64_t val; } row_base_o_inline37334__ssa_v0_conv;
#if LOWLAT_MK2_ECHO
    row_base_o_inline37334__ssa_v0_conv.u64 = args[34];
#else
    row_base_o_inline37334__ssa_v0_conv.u64 = args[33];
#endif
    int64_t row_base_o_inline37334__ssa_v0 = row_base_o_inline37334__ssa_v0_conv.val;

    // Forward to ptoas-generated function
    proj_a_mm(o_packed_inline36723__ssa_v0, group_a_inline37327__ssa_v0, o_r_pad_inline37330__ssa_v0, row_base_o_inline37334__ssa_v0, __pypto_spmd_block_idx, __pypto_spmd_block_num);
}

}

#endif // LOWLAT_UNIT_a_hca_cube

#if defined(LOWLAT_UNIT_a_swa_cube)

// Output projection A, reading the resident contiguous NZ root.

namespace phase_a {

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

static __aicore__ void proj_a_mm(__gm__ bfloat16_t* v1, __gm__ bfloat16_t* v2, __gm__ float* v3, int64_t v4, int32_t v5, int32_t v6) {
  using T = float;

  #if defined(__DAV_CUBE__)

  const int64_t v7 = 0;

  const int64_t v8 = 32768;

  const int64_t v9 = 8192;

  const int64_t v10 = 48;

  const int64_t v11 = 4096;

  const int64_t v12 = 1;

  const int64_t v13 = 1024;

  const int64_t v14 = 16;

  const int64_t v15 = 64;

  const int64_t v16 = 0;

  const int64_t v17 = 2;

  const int64_t v18 = 256;

  const int64_t v19 = 6;

  const int64_t v20 = 1;

  const int64_t v21 = 1;

  const int64_t v22 = 1;

  int64_t v23 = v10 * v11;

  int64_t v24 = v22 * v23;

  pto::Shape<1, 1, 1, -1, -1> v25 = pto::Shape<1, 1, 1, -1, -1>(v20, v21, v22, v10, v11);

  pto::Stride<-1, -1, -1, -1, -1> v26 = pto::Stride<-1, -1, -1, -1, -1>(v21 * v24, v24, v23, v11, v12);

  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v27 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v25, v26);

  const int64_t v28 = 1;

  const int64_t v29 = 1;

  const int64_t v30 = 1;

  int64_t v31 = v14 * v13;

  int64_t v32 = v30 * v31;

  pto::Shape<1, 1, 1, -1, -1> v33 = pto::Shape<1, 1, 1, -1, -1>(v28, v29, v30, v14, v13);

  pto::Stride<-1, -1, -1, -1, -1> v34 = pto::Stride<-1, -1, -1, -1, -1>(v29 * v32, v32, v31, v13, v12);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v35 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v3, v33, v34);

  int64_t v36 = (int64_t) ((uint64_t) ((int64_t) v5) * (uint64_t) v15);

  Tile<TileType::Acc, float, 16, 64, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Null> v37 = Tile<TileType::Acc, float, 16, 64, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Null>(v14, v15);

  uint64_t v38 = (uint64_t) v7;
  TASSIGN(v37, v38);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  for (int64_t v39 = v16; v39 < v14; v39 += v17) {

    ;
    int64_t v40 = (int64_t) ((uint64_t) v39 * (uint64_t) v18);

    ;
    int64_t v41 = (int64_t) ((uint64_t) v40 + (uint64_t) v18);

    ;
    Tile<TileType::Mat, bfloat16_t, 16, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v42 = Tile<TileType::Mat, bfloat16_t, 16, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v19, v18);

    ;
    uint64_t v43 = (uint64_t) v7;
    TASSIGN(v42, v43);

    ;
    int64_t v44 = v4 < v16 ? v16 : v4;

    ;
    int64_t v45 = v40 < v16 ? v16 : v40;

    ;
    __gm__ bfloat16_t* v46 = PTOAS__GLOBAL_TENSOR_DATA(v27);

    ;
    const int64_t v47 = 0;

    ;
    const int64_t v48 = 4096;

    ;
    pto::Shape<1, 1, 1, 6, 256> v49 = pto::Shape<1, 1, 1, 6, 256>();

    ;
    pto::Stride<24576, 24576, 24576, 4096, 1> v50 = pto::Stride<24576, 24576, 24576, 4096, 1>();

    ;
    GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 6, 256>, pto::Stride<24576, 24576, 24576, 4096, 1>, pto::Layout::ND> v51 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 6, 256>, pto::Stride<24576, 24576, 24576, 4096, 1>, pto::Layout::ND>(v46 + (v47 + v44 * v48 + v45), v49, v50);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    TLOAD(v42, v51);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

    ;
    Tile<TileType::Left, bfloat16_t, 16, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal> v52 = Tile<TileType::Left, bfloat16_t, 16, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>(v19, v18);

    ;
    uint64_t v53 = (uint64_t) v7;
    TASSIGN(v52, v53);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    uint16_t v54 = static_cast<uint16_t>(v16);
    uint16_t v55 = static_cast<uint16_t>(v16);
    TEXTRACT(v52, v42, v54, v55);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);

    ;
    Tile<TileType::Mat, bfloat16_t, 16, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v56 = Tile<TileType::Mat, bfloat16_t, 16, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v19, v18);

    ;
    uint64_t v57 = (uint64_t) v8;
    TASSIGN(v56, v57);

    ;
    int64_t v58 = v41 < v16 ? v16 : v41;

    ;
    __gm__ bfloat16_t* v59 = PTOAS__GLOBAL_TENSOR_DATA(v27);

    ;
    const int64_t v60 = 0;

    ;
    const int64_t v61 = 4096;

    ;
    pto::Shape<1, 1, 1, 6, 256> v62 = pto::Shape<1, 1, 1, 6, 256>();

    ;
    pto::Stride<24576, 24576, 24576, 4096, 1> v63 = pto::Stride<24576, 24576, 24576, 4096, 1>();

    ;
    GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 6, 256>, pto::Stride<24576, 24576, 24576, 4096, 1>, pto::Layout::ND> v64 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 6, 256>, pto::Stride<24576, 24576, 24576, 4096, 1>, pto::Layout::ND>(v59 + (v60 + v44 * v61 + v58), v62, v63);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    TLOAD(v56, v64);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);

    ;
    Tile<TileType::Left, bfloat16_t, 16, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal> v65 = Tile<TileType::Left, bfloat16_t, 16, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>(v19, v18);

    ;
    uint64_t v66 = (uint64_t) v9;
    TASSIGN(v65, v66);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    uint16_t v67 = static_cast<uint16_t>(v16);
    uint16_t v68 = static_cast<uint16_t>(v16);
    TEXTRACT(v65, v56, v67, v68);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);

    ;
    const int64_t v69 = 1;

    ;
    const int64_t v70 = 1;

    ;
    const int64_t v71 = 1;

    ;
    int64_t v72 = v13 * v11;

    ;
    int64_t v73 = v71 * v72;

    ;
    pto::Shape<1, 1, 1, -1, -1> v74 = pto::Shape<1, 1, 1, -1, -1>(v69, v70, v71, v13, v11);

    ;
    pto::Stride<-1, -1, -1, -1, -1> v75 = pto::Stride<-1, -1, -1, -1, -1>(v70 * v73, v73, v72, v11, v12);

    ;
    GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v76 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v74, v75);

    ;
    Tile<TileType::Mat, bfloat16_t, 64, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v77 = Tile<TileType::Mat, bfloat16_t, 64, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v15, v18);

    ;
    uint64_t v78 = (uint64_t) v7;
    TASSIGN(v77, v78);

    ;
    int64_t v79 = v36 < v16 ? v16 : v36;

    ;
    __gm__ bfloat16_t* v80 = PTOAS__GLOBAL_TENSOR_DATA(v76);

    ;
    const int64_t v81 = 0;

    ;
    const int64_t v82 = 4096;

    ;
    pto::Shape<1, 1, 1, 64, 256> v83 = pto::Shape<1, 1, 1, 64, 256>();

    ;
    pto::Stride<262144, 262144, 262144, 4096, 1> v84 = pto::Stride<262144, 262144, 262144, 4096, 1>();

    ;
    GlobalTensor<bfloat16_t,Shape<1,16,4,16,16>,Stride<16384,1024,256,16,1>,Layout::NZ> v85(v80+v5*262144+(v45/256)*16384);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
    TLOAD(v77, v85);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);

    ;
    Tile<TileType::Mat, bfloat16_t, 64, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v86 = Tile<TileType::Mat, bfloat16_t, 64, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v15, v18);

    ;
    uint64_t v87 = (uint64_t) v8;
    TASSIGN(v86, v87);

    ;
    __gm__ bfloat16_t* v88 = PTOAS__GLOBAL_TENSOR_DATA(v76);

    ;
    const int64_t v89 = 0;

    ;
    const int64_t v90 = 4096;

    ;
    pto::Shape<1, 1, 1, 64, 256> v91 = pto::Shape<1, 1, 1, 64, 256>();

    ;
    pto::Stride<262144, 262144, 262144, 4096, 1> v92 = pto::Stride<262144, 262144, 262144, 4096, 1>();

    ;
    GlobalTensor<bfloat16_t,Shape<1,16,4,16,16>,Stride<16384,1024,256,16,1>,Layout::NZ> v93(v88+v5*262144+(v58/256)*16384);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
    TLOAD(v86, v93);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);

    ;
    Tile<TileType::Mat, bfloat16_t, 256, 64, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v94 = Tile<TileType::Mat, bfloat16_t, 256, 64, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v18, v15);

    ;
    uint64_t v95 = (uint64_t) v7;
    TASSIGN(v94, v95);

    ;
    Tile<TileType::Right, bfloat16_t, 256, 64, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v96 = Tile<TileType::Right, bfloat16_t, 256, 64, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v18, v15);

    ;
    uint64_t v97 = (uint64_t) v7;
    TASSIGN(v96, v97);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    uint16_t v98 = static_cast<uint16_t>(v16);
    uint16_t v99 = static_cast<uint16_t>(v16);
    TEXTRACT(v96, v94, v98, v99);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

    ;
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    if (v39 == v16) {
      TMATMUL(v37, v52, v96);
    } else {
      TMATMUL_ACC(v37, v37, v52, v96);
    };
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);

    ;
    Tile<TileType::Mat, bfloat16_t, 256, 64, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v100 = Tile<TileType::Mat, bfloat16_t, 256, 64, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v18, v15);

    ;
    uint64_t v101 = (uint64_t) v8;
    TASSIGN(v100, v101);

    ;
    Tile<TileType::Right, bfloat16_t, 256, 64, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v102 = Tile<TileType::Right, bfloat16_t, 256, 64, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v18, v15);

    ;
    uint64_t v103 = (uint64_t) v8;
    TASSIGN(v102, v103);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
    uint16_t v104 = static_cast<uint16_t>(v16);
    uint16_t v105 = static_cast<uint16_t>(v16);
    TEXTRACT(v102, v100, v104, v105);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    pipe_barrier(PIPE_M);
    TMATMUL_ACC(v37, v37, v65, v102);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  }
  set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);

  int64_t v106 = v36 < v16 ? v16 : v36;

  __gm__ float* v107 = PTOAS__GLOBAL_TENSOR_DATA(v35);

  const int64_t v108 = 0;

  pto::Shape<1, 1, 1, 16, 64> v109 = pto::Shape<1, 1, 1, 16, 64>();

  pto::Stride<16384, 16384, 16384, 1024, 1> v110 = pto::Stride<16384, 16384, 16384, 1024, 1>();

  GlobalTensor<float, pto::Shape<1, 1, 1, 16, 64>, pto::Stride<16384, 16384, 16384, 1024, 1>, pto::Layout::ND> v111 = GlobalTensor<float, pto::Shape<1, 1, 1, 16, 64>, pto::Stride<16384, 16384, 16384, 1024, 1>, pto::Layout::ND>(v107 + (v108 + v106), v109, v110);
  wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
  TSTORE(v111, v37);
  wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  #endif // __DAV_CUBE__

  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}

static __aicore__ inline void enter(__gm__ int64_t* args, int index, int width, int sub, int cohort)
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
    int32_t __pypto_spmd_block_idx = index;
    int32_t __pypto_spmd_block_num = width;

    // Unpack tensor: o_packed_inline36723__ssa_v0
    __gm__ Tensor* o_packed_inline36723__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[13]);
    __gm__ bfloat16_t* o_packed_inline36723__ssa_v0 = reinterpret_cast<__gm__ bfloat16_t*>(o_packed_inline36723__ssa_v0_tensor->buffer.addr) + o_packed_inline36723__ssa_v0_tensor->start_offset;

    // Unpack tensor: group_a_inline37327__ssa_v0
    __gm__ Tensor* group_a_inline37327__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[14]);
    __gm__ bfloat16_t* group_a_inline37327__ssa_v0 = reinterpret_cast<__gm__ bfloat16_t*>(group_a_inline37327__ssa_v0_tensor->buffer.addr) + group_a_inline37327__ssa_v0_tensor->start_offset;

    // Unpack tensor: o_r_pad_inline37330__ssa_v0
    __gm__ Tensor* o_r_pad_inline37330__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[15]);
    __gm__ float* o_r_pad_inline37330__ssa_v0 = reinterpret_cast<__gm__ float*>(o_r_pad_inline37330__ssa_v0_tensor->buffer.addr) + o_r_pad_inline37330__ssa_v0_tensor->start_offset;

    // Unpack scalar: row_base_o_inline37334__ssa_v0
    union { uint64_t u64; int64_t val; } row_base_o_inline37334__ssa_v0_conv;
#if LOWLAT_MK2_ECHO
    row_base_o_inline37334__ssa_v0_conv.u64 = args[30];
#else
    row_base_o_inline37334__ssa_v0_conv.u64 = args[29];
#endif
    int64_t row_base_o_inline37334__ssa_v0 = row_base_o_inline37334__ssa_v0_conv.val;

    // Forward to ptoas-generated function
    proj_a_mm(o_packed_inline36723__ssa_v0, group_a_inline37327__ssa_v0, o_r_pad_inline37330__ssa_v0, row_base_o_inline37334__ssa_v0, __pypto_spmd_block_idx, __pypto_spmd_block_num);
}

}

#endif // LOWLAT_UNIT_a_swa_cube

#if defined(LOWLAT_UNIT_b_csa_cube)

// Output projection B, reading the resident contiguous NZ root.

namespace phase_b {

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

static __aicore__ void proj_b_mm(__gm__ int8_t* v1, __gm__ int8_t* v2, __gm__ int32_t* v3, int32_t v4, int32_t v5) {
  using T = float;

  #if defined(__DAV_CUBE__)

  const int64_t v6 = 16;

  const int64_t v7 = 1024;

  const int64_t v8 = 1;

  const int64_t v9 = 4096;

  const int64_t v10 = 0;

  const int64_t v11 = 4096;

  const int64_t v12 = 69632;

  const int64_t v13 = 73728;

  const int64_t v14 = 6144;

  const int64_t v15 = 32768;

  const int64_t v16 = 2048;

  const int64_t v17 = 256;

  const int64_t v18 = 0;

  const int64_t v19 = 4;

  const int64_t v20 = 2;

  const int64_t v21 = 128;

  const int64_t v22 = 1;

  const int64_t v23 = 1;

  const int64_t v24 = 1;

  int64_t v25 = v6 * v7;

  int64_t v26 = v24 * v25;

  pto::Shape<1, 1, 1, -1, -1> v27 = pto::Shape<1, 1, 1, -1, -1>(v22, v23, v24, v6, v7);

  pto::Stride<-1, -1, -1, -1, -1> v28 = pto::Stride<-1, -1, -1, -1, -1>(v23 * v26, v26, v25, v7, v8);

  GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v29 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v27, v28);

  const int64_t v30 = 1;

  const int64_t v31 = 1;

  const int64_t v32 = 1;

  int64_t v33 = v9 * v7;

  int64_t v34 = v32 * v33;

  pto::Shape<1, 1, 1, -1, -1> v35 = pto::Shape<1, 1, 1, -1, -1>(v30, v31, v32, v9, v7);

  pto::Stride<-1, -1, -1, -1, -1> v36 = pto::Stride<-1, -1, -1, -1, -1>(v31 * v34, v34, v33, v7, v8);

  GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v37 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v35, v36);

  const int64_t v38 = 1;

  const int64_t v39 = 1;

  const int64_t v40 = 1;

  int64_t v41 = v6 * v9;

  int64_t v42 = v40 * v41;

  pto::Shape<1, 1, 1, -1, -1> v43 = pto::Shape<1, 1, 1, -1, -1>(v38, v39, v40, v6, v9);

  pto::Stride<-1, -1, -1, -1, -1> v44 = pto::Stride<-1, -1, -1, -1, -1>(v39 * v42, v42, v41, v9, v8);

  GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v45 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v3, v43, v44);

  Tile<TileType::Acc, int32_t, 16, 256, BLayout::ColMajor, 16, 256, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Null> v46;

  uint64_t v47 = (uint64_t) v10;
  TASSIGN(v46, v47);

  Tile<TileType::Mat, int8_t, 16, 256, BLayout::ColMajor, 16, 256, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v48;

  uint64_t v49 = (uint64_t) v10;
  TASSIGN(v48, v49);

  Tile<TileType::Mat, int8_t, 256, 256, BLayout::ColMajor, 256, 256, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v50;

  uint64_t v51 = (uint64_t) v11;
  TASSIGN(v50, v51);

  Tile<TileType::Mat, int8_t, 256, 256, BLayout::RowMajor, 256, 256, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v52;

  uint64_t v53 = (uint64_t) v11;
  TASSIGN(v52, v53);

  Tile<TileType::Mat, int8_t, 16, 256, BLayout::ColMajor, 16, 256, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v54;

  uint64_t v55 = (uint64_t) v12;
  TASSIGN(v54, v55);

  Tile<TileType::Mat, int8_t, 256, 256, BLayout::ColMajor, 256, 256, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v56;

  uint64_t v57 = (uint64_t) v13;
  TASSIGN(v56, v57);

  Tile<TileType::Mat, int8_t, 256, 256, BLayout::RowMajor, 256, 256, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v58;

  uint64_t v59 = (uint64_t) v13;
  TASSIGN(v58, v59);

  Tile<TileType::Left, int8_t, 16, 128, BLayout::RowMajor, 16, 128, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v60;

  uint64_t v61 = (uint64_t) v14;
  TASSIGN(v60, v61);

  Tile<TileType::Right, int8_t, 128, 256, BLayout::RowMajor, 128, 256, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v62;

  uint64_t v63 = (uint64_t) v15;
  TASSIGN(v62, v63);

  Tile<TileType::Left, int8_t, 16, 128, BLayout::RowMajor, 16, 128, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v64;

  uint64_t v65 = (uint64_t) v10;
  TASSIGN(v64, v65);

  Tile<TileType::Right, int8_t, 128, 256, BLayout::RowMajor, 128, 256, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v66;

  uint64_t v67 = (uint64_t) v10;
  TASSIGN(v66, v67);

  Tile<TileType::Left, int8_t, 16, 128, BLayout::RowMajor, 16, 128, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v68;

  uint64_t v69 = (uint64_t) v16;
  TASSIGN(v68, v69);

  Tile<TileType::Left, int8_t, 16, 128, BLayout::RowMajor, 16, 128, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v70;

  uint64_t v71 = (uint64_t) v11;
  TASSIGN(v70, v71);

  int64_t v72 = (int64_t) ((uint64_t) ((int64_t) v4) * (uint64_t) v17);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  for (int64_t v73 = v18; v73 < v19; v73 += v20) {

    ;
    int64_t v74 = (int64_t) ((uint64_t) v73 * (uint64_t) v17);

    ;
    int64_t v75 = (int64_t) ((uint64_t) v74 + (uint64_t) v17);

    ;
    __gm__ int8_t* v76 = PTOAS__GLOBAL_TENSOR_DATA(v29);

    ;
    const int64_t v77 = 0;

    ;
    pto::Shape<1, 1, 1, 16, 256> v78 = pto::Shape<1, 1, 1, 16, 256>();

    ;
    pto::Stride<16384, 16384, 16384, 1024, 1> v79 = pto::Stride<16384, 16384, 16384, 1024, 1>();

    ;
    GlobalTensor<int8_t, pto::Shape<1, 1, 1, 16, 256>, pto::Stride<16384, 16384, 16384, 1024, 1>, pto::Layout::ND> v80 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, 16, 256>, pto::Stride<16384, 16384, 16384, 1024, 1>, pto::Layout::ND>(v76 + (v77 + v74), v78, v79);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    TLOAD(v48, v80);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

    ;
    __gm__ int8_t* v81 = PTOAS__GLOBAL_TENSOR_DATA(v37);

    ;
    const int64_t v82 = 0;

    ;
    const int64_t v83 = 1024;

    ;
    pto::Shape<1, 1, 1, 256, 256> v84 = pto::Shape<1, 1, 1, 256, 256>();

    ;
    pto::Stride<262144, 262144, 262144, 1024, 1> v85 = pto::Stride<262144, 262144, 262144, 1024, 1>();

    ;
    GlobalTensor<int8_t,Shape<1,8,16,16,32>,Stride<65536,8192,512,32,1>,Layout::NZ> v86(v81+v4*262144+(v74/256)*65536);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    TLOAD(v50, v86);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);

    ;
    __gm__ int8_t* v87 = PTOAS__GLOBAL_TENSOR_DATA(v29);

    ;
    const int64_t v88 = 0;

    ;
    pto::Shape<1, 1, 1, 16, 256> v89 = pto::Shape<1, 1, 1, 16, 256>();

    ;
    pto::Stride<16384, 16384, 16384, 1024, 1> v90 = pto::Stride<16384, 16384, 16384, 1024, 1>();

    ;
    GlobalTensor<int8_t, pto::Shape<1, 1, 1, 16, 256>, pto::Stride<16384, 16384, 16384, 1024, 1>, pto::Layout::ND> v91 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, 16, 256>, pto::Stride<16384, 16384, 16384, 1024, 1>, pto::Layout::ND>(v87 + (v88 + v75), v89, v90);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
    TLOAD(v54, v91);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);

    ;
    __gm__ int8_t* v92 = PTOAS__GLOBAL_TENSOR_DATA(v37);

    ;
    const int64_t v93 = 0;

    ;
    const int64_t v94 = 1024;

    ;
    pto::Shape<1, 1, 1, 256, 256> v95 = pto::Shape<1, 1, 1, 256, 256>();

    ;
    pto::Stride<262144, 262144, 262144, 1024, 1> v96 = pto::Stride<262144, 262144, 262144, 1024, 1>();

    ;
    GlobalTensor<int8_t,Shape<1,8,16,16,32>,Stride<65536,8192,512,32,1>,Layout::NZ> v97(v92+v4*262144+(v75/256)*65536);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
    TLOAD(v56, v97);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    uint16_t v98 = static_cast<uint16_t>(v18);
    uint16_t v99 = static_cast<uint16_t>(v18);
    TEXTRACT(v60, v48, v98, v99);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    uint16_t v100 = static_cast<uint16_t>(v18);
    uint16_t v101 = static_cast<uint16_t>(v18);
    TEXTRACT(v62, v52, v100, v101);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    uint16_t v102 = static_cast<uint16_t>(v18);
    uint16_t v103 = static_cast<uint16_t>(v21);
    TEXTRACT(v64, v48, v102, v103);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    uint16_t v104 = static_cast<uint16_t>(v21);
    uint16_t v105 = static_cast<uint16_t>(v18);
    TEXTRACT(v66, v52, v104, v105);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);

    ;
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    if (v73 == v18) {
      pipe_barrier(PIPE_M);
      TMATMUL(v46, v60, v62);
    } else {
      pipe_barrier(PIPE_M);
      TMATMUL_ACC(v46, v46, v60, v62);
    };
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    pipe_barrier(PIPE_M);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    TMATMUL_ACC(v46, v46, v64, v66);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    uint16_t v106 = static_cast<uint16_t>(v18);
    uint16_t v107 = static_cast<uint16_t>(v18);
    TEXTRACT(v68, v54, v106, v107);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    pipe_barrier(PIPE_MTE1);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
    uint16_t v108 = static_cast<uint16_t>(v18);
    uint16_t v109 = static_cast<uint16_t>(v18);
    TEXTRACT(v62, v58, v108, v109);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
    uint16_t v110 = static_cast<uint16_t>(v18);
    uint16_t v111 = static_cast<uint16_t>(v21);
    TEXTRACT(v70, v54, v110, v111);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    uint16_t v112 = static_cast<uint16_t>(v21);
    uint16_t v113 = static_cast<uint16_t>(v18);
    TEXTRACT(v66, v58, v112, v113);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
    pipe_barrier(PIPE_M);
    TMATMUL_ACC(v46, v46, v68, v62);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    pipe_barrier(PIPE_M);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
    TMATMUL_ACC(v46, v46, v70, v66);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  }
  set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);

  __gm__ int32_t* v114 = PTOAS__GLOBAL_TENSOR_DATA(v45);

  const int64_t v115 = 0;

  pto::Shape<1, 1, 1, 16, 256> v116 = pto::Shape<1, 1, 1, 16, 256>();

  pto::Stride<65536, 65536, 65536, 4096, 1> v117 = pto::Stride<65536, 65536, 65536, 4096, 1>();

  GlobalTensor<int32_t, pto::Shape<1, 1, 1, 16, 256>, pto::Stride<65536, 65536, 65536, 4096, 1>, pto::Layout::ND> v118 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 16, 256>, pto::Stride<65536, 65536, 65536, 4096, 1>, pto::Layout::ND>(v114 + (v115 + v72), v116, v117);
  wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
  TSTORE(v118, v46);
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

static __aicore__ inline void enter(__gm__ int64_t* args, int index, int width, int sub, int cohort)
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
    int32_t __pypto_spmd_block_idx = index;
    int32_t __pypto_spmd_block_num = width;

    // Unpack tensor: o_r_i8_pad_inline37331__ssa_v2
    __gm__ Tensor* o_r_i8_pad_inline37331__ssa_v2_tensor = reinterpret_cast<__gm__ Tensor*>(args[20]);
    __gm__ int8_t* o_r_i8_pad_inline37331__ssa_v2 = reinterpret_cast<__gm__ int8_t*>(o_r_i8_pad_inline37331__ssa_v2_tensor->buffer.addr) + o_r_i8_pad_inline37331__ssa_v2_tensor->start_offset;

    // Unpack tensor: group_b_inline37329__ssa_v0
    __gm__ Tensor* group_b_inline37329__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[22]);
    __gm__ int8_t* group_b_inline37329__ssa_v0 = reinterpret_cast<__gm__ int8_t*>(group_b_inline37329__ssa_v0_tensor->buffer.addr) + group_b_inline37329__ssa_v0_tensor->start_offset;

    // Unpack tensor: partial_inline37333__ssa_v0
    __gm__ Tensor* partial_inline37333__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[23]);
    __gm__ int32_t* partial_inline37333__ssa_v0 = reinterpret_cast<__gm__ int32_t*>(partial_inline37333__ssa_v0_tensor->buffer.addr) + partial_inline37333__ssa_v0_tensor->start_offset;

    // Forward to ptoas-generated function
    proj_b_mm(o_r_i8_pad_inline37331__ssa_v2, group_b_inline37329__ssa_v0, partial_inline37333__ssa_v0, __pypto_spmd_block_idx, __pypto_spmd_block_num);
}

}

#endif // LOWLAT_UNIT_b_csa_cube

#if defined(LOWLAT_UNIT_b_hca_cube)

// Output projection B, reading the resident contiguous NZ root.

namespace phase_b {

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

static __aicore__ void proj_b_mm(__gm__ int8_t* v1, __gm__ int8_t* v2, __gm__ int32_t* v3, int32_t v4, int32_t v5) {
  using T = float;

  #if defined(__DAV_CUBE__)

  const int64_t v6 = 16;

  const int64_t v7 = 1024;

  const int64_t v8 = 1;

  const int64_t v9 = 4096;

  const int64_t v10 = 0;

  const int64_t v11 = 4096;

  const int64_t v12 = 69632;

  const int64_t v13 = 73728;

  const int64_t v14 = 6144;

  const int64_t v15 = 32768;

  const int64_t v16 = 2048;

  const int64_t v17 = 256;

  const int64_t v18 = 0;

  const int64_t v19 = 4;

  const int64_t v20 = 2;

  const int64_t v21 = 128;

  const int64_t v22 = 1;

  const int64_t v23 = 1;

  const int64_t v24 = 1;

  int64_t v25 = v6 * v7;

  int64_t v26 = v24 * v25;

  pto::Shape<1, 1, 1, -1, -1> v27 = pto::Shape<1, 1, 1, -1, -1>(v22, v23, v24, v6, v7);

  pto::Stride<-1, -1, -1, -1, -1> v28 = pto::Stride<-1, -1, -1, -1, -1>(v23 * v26, v26, v25, v7, v8);

  GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v29 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v27, v28);

  const int64_t v30 = 1;

  const int64_t v31 = 1;

  const int64_t v32 = 1;

  int64_t v33 = v9 * v7;

  int64_t v34 = v32 * v33;

  pto::Shape<1, 1, 1, -1, -1> v35 = pto::Shape<1, 1, 1, -1, -1>(v30, v31, v32, v9, v7);

  pto::Stride<-1, -1, -1, -1, -1> v36 = pto::Stride<-1, -1, -1, -1, -1>(v31 * v34, v34, v33, v7, v8);

  GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v37 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v35, v36);

  const int64_t v38 = 1;

  const int64_t v39 = 1;

  const int64_t v40 = 1;

  int64_t v41 = v6 * v9;

  int64_t v42 = v40 * v41;

  pto::Shape<1, 1, 1, -1, -1> v43 = pto::Shape<1, 1, 1, -1, -1>(v38, v39, v40, v6, v9);

  pto::Stride<-1, -1, -1, -1, -1> v44 = pto::Stride<-1, -1, -1, -1, -1>(v39 * v42, v42, v41, v9, v8);

  GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v45 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v3, v43, v44);

  Tile<TileType::Acc, int32_t, 16, 256, BLayout::ColMajor, 16, 256, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Null> v46;

  uint64_t v47 = (uint64_t) v10;
  TASSIGN(v46, v47);

  Tile<TileType::Mat, int8_t, 16, 256, BLayout::ColMajor, 16, 256, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v48;

  uint64_t v49 = (uint64_t) v10;
  TASSIGN(v48, v49);

  Tile<TileType::Mat, int8_t, 256, 256, BLayout::ColMajor, 256, 256, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v50;

  uint64_t v51 = (uint64_t) v11;
  TASSIGN(v50, v51);

  Tile<TileType::Mat, int8_t, 256, 256, BLayout::RowMajor, 256, 256, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v52;

  uint64_t v53 = (uint64_t) v11;
  TASSIGN(v52, v53);

  Tile<TileType::Mat, int8_t, 16, 256, BLayout::ColMajor, 16, 256, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v54;

  uint64_t v55 = (uint64_t) v12;
  TASSIGN(v54, v55);

  Tile<TileType::Mat, int8_t, 256, 256, BLayout::ColMajor, 256, 256, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v56;

  uint64_t v57 = (uint64_t) v13;
  TASSIGN(v56, v57);

  Tile<TileType::Mat, int8_t, 256, 256, BLayout::RowMajor, 256, 256, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v58;

  uint64_t v59 = (uint64_t) v13;
  TASSIGN(v58, v59);

  Tile<TileType::Left, int8_t, 16, 128, BLayout::RowMajor, 16, 128, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v60;

  uint64_t v61 = (uint64_t) v14;
  TASSIGN(v60, v61);

  Tile<TileType::Right, int8_t, 128, 256, BLayout::RowMajor, 128, 256, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v62;

  uint64_t v63 = (uint64_t) v15;
  TASSIGN(v62, v63);

  Tile<TileType::Left, int8_t, 16, 128, BLayout::RowMajor, 16, 128, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v64;

  uint64_t v65 = (uint64_t) v10;
  TASSIGN(v64, v65);

  Tile<TileType::Right, int8_t, 128, 256, BLayout::RowMajor, 128, 256, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v66;

  uint64_t v67 = (uint64_t) v10;
  TASSIGN(v66, v67);

  Tile<TileType::Left, int8_t, 16, 128, BLayout::RowMajor, 16, 128, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v68;

  uint64_t v69 = (uint64_t) v16;
  TASSIGN(v68, v69);

  Tile<TileType::Left, int8_t, 16, 128, BLayout::RowMajor, 16, 128, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v70;

  uint64_t v71 = (uint64_t) v11;
  TASSIGN(v70, v71);

  int64_t v72 = (int64_t) ((uint64_t) ((int64_t) v4) * (uint64_t) v17);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  for (int64_t v73 = v18; v73 < v19; v73 += v20) {

    ;
    int64_t v74 = (int64_t) ((uint64_t) v73 * (uint64_t) v17);

    ;
    int64_t v75 = (int64_t) ((uint64_t) v74 + (uint64_t) v17);

    ;
    __gm__ int8_t* v76 = PTOAS__GLOBAL_TENSOR_DATA(v29);

    ;
    const int64_t v77 = 0;

    ;
    pto::Shape<1, 1, 1, 16, 256> v78 = pto::Shape<1, 1, 1, 16, 256>();

    ;
    pto::Stride<16384, 16384, 16384, 1024, 1> v79 = pto::Stride<16384, 16384, 16384, 1024, 1>();

    ;
    GlobalTensor<int8_t, pto::Shape<1, 1, 1, 16, 256>, pto::Stride<16384, 16384, 16384, 1024, 1>, pto::Layout::ND> v80 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, 16, 256>, pto::Stride<16384, 16384, 16384, 1024, 1>, pto::Layout::ND>(v76 + (v77 + v74), v78, v79);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    TLOAD(v48, v80);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

    ;
    __gm__ int8_t* v81 = PTOAS__GLOBAL_TENSOR_DATA(v37);

    ;
    const int64_t v82 = 0;

    ;
    const int64_t v83 = 1024;

    ;
    pto::Shape<1, 1, 1, 256, 256> v84 = pto::Shape<1, 1, 1, 256, 256>();

    ;
    pto::Stride<262144, 262144, 262144, 1024, 1> v85 = pto::Stride<262144, 262144, 262144, 1024, 1>();

    ;
    GlobalTensor<int8_t,Shape<1,8,16,16,32>,Stride<65536,8192,512,32,1>,Layout::NZ> v86(v81+v4*262144+(v74/256)*65536);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    TLOAD(v50, v86);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);

    ;
    __gm__ int8_t* v87 = PTOAS__GLOBAL_TENSOR_DATA(v29);

    ;
    const int64_t v88 = 0;

    ;
    pto::Shape<1, 1, 1, 16, 256> v89 = pto::Shape<1, 1, 1, 16, 256>();

    ;
    pto::Stride<16384, 16384, 16384, 1024, 1> v90 = pto::Stride<16384, 16384, 16384, 1024, 1>();

    ;
    GlobalTensor<int8_t, pto::Shape<1, 1, 1, 16, 256>, pto::Stride<16384, 16384, 16384, 1024, 1>, pto::Layout::ND> v91 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, 16, 256>, pto::Stride<16384, 16384, 16384, 1024, 1>, pto::Layout::ND>(v87 + (v88 + v75), v89, v90);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
    TLOAD(v54, v91);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);

    ;
    __gm__ int8_t* v92 = PTOAS__GLOBAL_TENSOR_DATA(v37);

    ;
    const int64_t v93 = 0;

    ;
    const int64_t v94 = 1024;

    ;
    pto::Shape<1, 1, 1, 256, 256> v95 = pto::Shape<1, 1, 1, 256, 256>();

    ;
    pto::Stride<262144, 262144, 262144, 1024, 1> v96 = pto::Stride<262144, 262144, 262144, 1024, 1>();

    ;
    GlobalTensor<int8_t,Shape<1,8,16,16,32>,Stride<65536,8192,512,32,1>,Layout::NZ> v97(v92+v4*262144+(v75/256)*65536);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
    TLOAD(v56, v97);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    uint16_t v98 = static_cast<uint16_t>(v18);
    uint16_t v99 = static_cast<uint16_t>(v18);
    TEXTRACT(v60, v48, v98, v99);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    uint16_t v100 = static_cast<uint16_t>(v18);
    uint16_t v101 = static_cast<uint16_t>(v18);
    TEXTRACT(v62, v52, v100, v101);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    uint16_t v102 = static_cast<uint16_t>(v18);
    uint16_t v103 = static_cast<uint16_t>(v21);
    TEXTRACT(v64, v48, v102, v103);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    uint16_t v104 = static_cast<uint16_t>(v21);
    uint16_t v105 = static_cast<uint16_t>(v18);
    TEXTRACT(v66, v52, v104, v105);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);

    ;
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    if (v73 == v18) {
      pipe_barrier(PIPE_M);
      TMATMUL(v46, v60, v62);
    } else {
      pipe_barrier(PIPE_M);
      TMATMUL_ACC(v46, v46, v60, v62);
    };
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    pipe_barrier(PIPE_M);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    TMATMUL_ACC(v46, v46, v64, v66);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    uint16_t v106 = static_cast<uint16_t>(v18);
    uint16_t v107 = static_cast<uint16_t>(v18);
    TEXTRACT(v68, v54, v106, v107);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    pipe_barrier(PIPE_MTE1);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
    uint16_t v108 = static_cast<uint16_t>(v18);
    uint16_t v109 = static_cast<uint16_t>(v18);
    TEXTRACT(v62, v58, v108, v109);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
    uint16_t v110 = static_cast<uint16_t>(v18);
    uint16_t v111 = static_cast<uint16_t>(v21);
    TEXTRACT(v70, v54, v110, v111);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    uint16_t v112 = static_cast<uint16_t>(v21);
    uint16_t v113 = static_cast<uint16_t>(v18);
    TEXTRACT(v66, v58, v112, v113);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
    pipe_barrier(PIPE_M);
    TMATMUL_ACC(v46, v46, v68, v62);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    pipe_barrier(PIPE_M);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
    TMATMUL_ACC(v46, v46, v70, v66);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  }
  set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);

  __gm__ int32_t* v114 = PTOAS__GLOBAL_TENSOR_DATA(v45);

  const int64_t v115 = 0;

  pto::Shape<1, 1, 1, 16, 256> v116 = pto::Shape<1, 1, 1, 16, 256>();

  pto::Stride<65536, 65536, 65536, 4096, 1> v117 = pto::Stride<65536, 65536, 65536, 4096, 1>();

  GlobalTensor<int32_t, pto::Shape<1, 1, 1, 16, 256>, pto::Stride<65536, 65536, 65536, 4096, 1>, pto::Layout::ND> v118 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 16, 256>, pto::Stride<65536, 65536, 65536, 4096, 1>, pto::Layout::ND>(v114 + (v115 + v72), v116, v117);
  wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
  TSTORE(v118, v46);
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

static __aicore__ inline void enter(__gm__ int64_t* args, int index, int width, int sub, int cohort)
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
    int32_t __pypto_spmd_block_idx = index;
    int32_t __pypto_spmd_block_num = width;

    // Unpack tensor: o_r_i8_pad_inline37331__ssa_v2
    __gm__ Tensor* o_r_i8_pad_inline37331__ssa_v2_tensor = reinterpret_cast<__gm__ Tensor*>(args[19]);
    __gm__ int8_t* o_r_i8_pad_inline37331__ssa_v2 = reinterpret_cast<__gm__ int8_t*>(o_r_i8_pad_inline37331__ssa_v2_tensor->buffer.addr) + o_r_i8_pad_inline37331__ssa_v2_tensor->start_offset;

    // Unpack tensor: group_b_inline37329__ssa_v0
    __gm__ Tensor* group_b_inline37329__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[21]);
    __gm__ int8_t* group_b_inline37329__ssa_v0 = reinterpret_cast<__gm__ int8_t*>(group_b_inline37329__ssa_v0_tensor->buffer.addr) + group_b_inline37329__ssa_v0_tensor->start_offset;

    // Unpack tensor: partial_inline37333__ssa_v0
    __gm__ Tensor* partial_inline37333__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[22]);
    __gm__ int32_t* partial_inline37333__ssa_v0 = reinterpret_cast<__gm__ int32_t*>(partial_inline37333__ssa_v0_tensor->buffer.addr) + partial_inline37333__ssa_v0_tensor->start_offset;

    // Forward to ptoas-generated function
    proj_b_mm(o_r_i8_pad_inline37331__ssa_v2, group_b_inline37329__ssa_v0, partial_inline37333__ssa_v0, __pypto_spmd_block_idx, __pypto_spmd_block_num);
}

}

#endif // LOWLAT_UNIT_b_hca_cube

#if defined(LOWLAT_UNIT_b_swa_cube)

// Output projection B, reading the resident contiguous NZ root.

namespace phase_b {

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

static __aicore__ void proj_b_mm(__gm__ int8_t* v1, __gm__ int8_t* v2, __gm__ int32_t* v3, int32_t v4, int32_t v5) {
  using T = float;

  #if defined(__DAV_CUBE__)

  const int64_t v6 = 16;

  const int64_t v7 = 1024;

  const int64_t v8 = 1;

  const int64_t v9 = 4096;

  const int64_t v10 = 0;

  const int64_t v11 = 4096;

  const int64_t v12 = 69632;

  const int64_t v13 = 73728;

  const int64_t v14 = 6144;

  const int64_t v15 = 32768;

  const int64_t v16 = 2048;

  const int64_t v17 = 256;

  const int64_t v18 = 0;

  const int64_t v19 = 4;

  const int64_t v20 = 2;

  const int64_t v21 = 128;

  const int64_t v22 = 1;

  const int64_t v23 = 1;

  const int64_t v24 = 1;

  int64_t v25 = v6 * v7;

  int64_t v26 = v24 * v25;

  pto::Shape<1, 1, 1, -1, -1> v27 = pto::Shape<1, 1, 1, -1, -1>(v22, v23, v24, v6, v7);

  pto::Stride<-1, -1, -1, -1, -1> v28 = pto::Stride<-1, -1, -1, -1, -1>(v23 * v26, v26, v25, v7, v8);

  GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v29 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v27, v28);

  const int64_t v30 = 1;

  const int64_t v31 = 1;

  const int64_t v32 = 1;

  int64_t v33 = v9 * v7;

  int64_t v34 = v32 * v33;

  pto::Shape<1, 1, 1, -1, -1> v35 = pto::Shape<1, 1, 1, -1, -1>(v30, v31, v32, v9, v7);

  pto::Stride<-1, -1, -1, -1, -1> v36 = pto::Stride<-1, -1, -1, -1, -1>(v31 * v34, v34, v33, v7, v8);

  GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v37 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v35, v36);

  const int64_t v38 = 1;

  const int64_t v39 = 1;

  const int64_t v40 = 1;

  int64_t v41 = v6 * v9;

  int64_t v42 = v40 * v41;

  pto::Shape<1, 1, 1, -1, -1> v43 = pto::Shape<1, 1, 1, -1, -1>(v38, v39, v40, v6, v9);

  pto::Stride<-1, -1, -1, -1, -1> v44 = pto::Stride<-1, -1, -1, -1, -1>(v39 * v42, v42, v41, v9, v8);

  GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v45 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v3, v43, v44);

  Tile<TileType::Acc, int32_t, 16, 256, BLayout::ColMajor, 16, 256, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Null> v46;

  uint64_t v47 = (uint64_t) v10;
  TASSIGN(v46, v47);

  Tile<TileType::Mat, int8_t, 16, 256, BLayout::ColMajor, 16, 256, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v48;

  uint64_t v49 = (uint64_t) v10;
  TASSIGN(v48, v49);

  Tile<TileType::Mat, int8_t, 256, 256, BLayout::ColMajor, 256, 256, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v50;

  uint64_t v51 = (uint64_t) v11;
  TASSIGN(v50, v51);

  Tile<TileType::Mat, int8_t, 256, 256, BLayout::RowMajor, 256, 256, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v52;

  uint64_t v53 = (uint64_t) v11;
  TASSIGN(v52, v53);

  Tile<TileType::Mat, int8_t, 16, 256, BLayout::ColMajor, 16, 256, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v54;

  uint64_t v55 = (uint64_t) v12;
  TASSIGN(v54, v55);

  Tile<TileType::Mat, int8_t, 256, 256, BLayout::ColMajor, 256, 256, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v56;

  uint64_t v57 = (uint64_t) v13;
  TASSIGN(v56, v57);

  Tile<TileType::Mat, int8_t, 256, 256, BLayout::RowMajor, 256, 256, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v58;

  uint64_t v59 = (uint64_t) v13;
  TASSIGN(v58, v59);

  Tile<TileType::Left, int8_t, 16, 128, BLayout::RowMajor, 16, 128, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v60;

  uint64_t v61 = (uint64_t) v14;
  TASSIGN(v60, v61);

  Tile<TileType::Right, int8_t, 128, 256, BLayout::RowMajor, 128, 256, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v62;

  uint64_t v63 = (uint64_t) v15;
  TASSIGN(v62, v63);

  Tile<TileType::Left, int8_t, 16, 128, BLayout::RowMajor, 16, 128, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v64;

  uint64_t v65 = (uint64_t) v10;
  TASSIGN(v64, v65);

  Tile<TileType::Right, int8_t, 128, 256, BLayout::RowMajor, 128, 256, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v66;

  uint64_t v67 = (uint64_t) v10;
  TASSIGN(v66, v67);

  Tile<TileType::Left, int8_t, 16, 128, BLayout::RowMajor, 16, 128, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v68;

  uint64_t v69 = (uint64_t) v16;
  TASSIGN(v68, v69);

  Tile<TileType::Left, int8_t, 16, 128, BLayout::RowMajor, 16, 128, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v70;

  uint64_t v71 = (uint64_t) v11;
  TASSIGN(v70, v71);

  int64_t v72 = (int64_t) ((uint64_t) ((int64_t) v4) * (uint64_t) v17);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  for (int64_t v73 = v18; v73 < v19; v73 += v20) {

    ;
    int64_t v74 = (int64_t) ((uint64_t) v73 * (uint64_t) v17);

    ;
    int64_t v75 = (int64_t) ((uint64_t) v74 + (uint64_t) v17);

    ;
    __gm__ int8_t* v76 = PTOAS__GLOBAL_TENSOR_DATA(v29);

    ;
    const int64_t v77 = 0;

    ;
    pto::Shape<1, 1, 1, 16, 256> v78 = pto::Shape<1, 1, 1, 16, 256>();

    ;
    pto::Stride<16384, 16384, 16384, 1024, 1> v79 = pto::Stride<16384, 16384, 16384, 1024, 1>();

    ;
    GlobalTensor<int8_t, pto::Shape<1, 1, 1, 16, 256>, pto::Stride<16384, 16384, 16384, 1024, 1>, pto::Layout::ND> v80 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, 16, 256>, pto::Stride<16384, 16384, 16384, 1024, 1>, pto::Layout::ND>(v76 + (v77 + v74), v78, v79);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    TLOAD(v48, v80);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

    ;
    __gm__ int8_t* v81 = PTOAS__GLOBAL_TENSOR_DATA(v37);

    ;
    const int64_t v82 = 0;

    ;
    const int64_t v83 = 1024;

    ;
    pto::Shape<1, 1, 1, 256, 256> v84 = pto::Shape<1, 1, 1, 256, 256>();

    ;
    pto::Stride<262144, 262144, 262144, 1024, 1> v85 = pto::Stride<262144, 262144, 262144, 1024, 1>();

    ;
    GlobalTensor<int8_t,Shape<1,8,16,16,32>,Stride<65536,8192,512,32,1>,Layout::NZ> v86(v81+v4*262144+(v74/256)*65536);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    TLOAD(v50, v86);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);

    ;
    __gm__ int8_t* v87 = PTOAS__GLOBAL_TENSOR_DATA(v29);

    ;
    const int64_t v88 = 0;

    ;
    pto::Shape<1, 1, 1, 16, 256> v89 = pto::Shape<1, 1, 1, 16, 256>();

    ;
    pto::Stride<16384, 16384, 16384, 1024, 1> v90 = pto::Stride<16384, 16384, 16384, 1024, 1>();

    ;
    GlobalTensor<int8_t, pto::Shape<1, 1, 1, 16, 256>, pto::Stride<16384, 16384, 16384, 1024, 1>, pto::Layout::ND> v91 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, 16, 256>, pto::Stride<16384, 16384, 16384, 1024, 1>, pto::Layout::ND>(v87 + (v88 + v75), v89, v90);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
    TLOAD(v54, v91);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);

    ;
    __gm__ int8_t* v92 = PTOAS__GLOBAL_TENSOR_DATA(v37);

    ;
    const int64_t v93 = 0;

    ;
    const int64_t v94 = 1024;

    ;
    pto::Shape<1, 1, 1, 256, 256> v95 = pto::Shape<1, 1, 1, 256, 256>();

    ;
    pto::Stride<262144, 262144, 262144, 1024, 1> v96 = pto::Stride<262144, 262144, 262144, 1024, 1>();

    ;
    GlobalTensor<int8_t,Shape<1,8,16,16,32>,Stride<65536,8192,512,32,1>,Layout::NZ> v97(v92+v4*262144+(v75/256)*65536);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
    TLOAD(v56, v97);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    uint16_t v98 = static_cast<uint16_t>(v18);
    uint16_t v99 = static_cast<uint16_t>(v18);
    TEXTRACT(v60, v48, v98, v99);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    uint16_t v100 = static_cast<uint16_t>(v18);
    uint16_t v101 = static_cast<uint16_t>(v18);
    TEXTRACT(v62, v52, v100, v101);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    uint16_t v102 = static_cast<uint16_t>(v18);
    uint16_t v103 = static_cast<uint16_t>(v21);
    TEXTRACT(v64, v48, v102, v103);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    uint16_t v104 = static_cast<uint16_t>(v21);
    uint16_t v105 = static_cast<uint16_t>(v18);
    TEXTRACT(v66, v52, v104, v105);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);

    ;
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    if (v73 == v18) {
      pipe_barrier(PIPE_M);
      TMATMUL(v46, v60, v62);
    } else {
      pipe_barrier(PIPE_M);
      TMATMUL_ACC(v46, v46, v60, v62);
    };
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    pipe_barrier(PIPE_M);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    TMATMUL_ACC(v46, v46, v64, v66);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    uint16_t v106 = static_cast<uint16_t>(v18);
    uint16_t v107 = static_cast<uint16_t>(v18);
    TEXTRACT(v68, v54, v106, v107);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    pipe_barrier(PIPE_MTE1);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
    uint16_t v108 = static_cast<uint16_t>(v18);
    uint16_t v109 = static_cast<uint16_t>(v18);
    TEXTRACT(v62, v58, v108, v109);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
    uint16_t v110 = static_cast<uint16_t>(v18);
    uint16_t v111 = static_cast<uint16_t>(v21);
    TEXTRACT(v70, v54, v110, v111);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    uint16_t v112 = static_cast<uint16_t>(v21);
    uint16_t v113 = static_cast<uint16_t>(v18);
    TEXTRACT(v66, v58, v112, v113);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
    pipe_barrier(PIPE_M);
    TMATMUL_ACC(v46, v46, v68, v62);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    pipe_barrier(PIPE_M);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
    TMATMUL_ACC(v46, v46, v70, v66);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  }
  set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);

  __gm__ int32_t* v114 = PTOAS__GLOBAL_TENSOR_DATA(v45);

  const int64_t v115 = 0;

  pto::Shape<1, 1, 1, 16, 256> v116 = pto::Shape<1, 1, 1, 16, 256>();

  pto::Stride<65536, 65536, 65536, 4096, 1> v117 = pto::Stride<65536, 65536, 65536, 4096, 1>();

  GlobalTensor<int32_t, pto::Shape<1, 1, 1, 16, 256>, pto::Stride<65536, 65536, 65536, 4096, 1>, pto::Layout::ND> v118 = GlobalTensor<int32_t, pto::Shape<1, 1, 1, 16, 256>, pto::Stride<65536, 65536, 65536, 4096, 1>, pto::Layout::ND>(v114 + (v115 + v72), v116, v117);
  wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
  TSTORE(v118, v46);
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

static __aicore__ inline void enter(__gm__ int64_t* args, int index, int width, int sub, int cohort)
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
    int32_t __pypto_spmd_block_idx = index;
    int32_t __pypto_spmd_block_num = width;

    // Unpack tensor: o_r_i8_pad_inline37331__ssa_v2
    __gm__ Tensor* o_r_i8_pad_inline37331__ssa_v2_tensor = reinterpret_cast<__gm__ Tensor*>(args[16]);
    __gm__ int8_t* o_r_i8_pad_inline37331__ssa_v2 = reinterpret_cast<__gm__ int8_t*>(o_r_i8_pad_inline37331__ssa_v2_tensor->buffer.addr) + o_r_i8_pad_inline37331__ssa_v2_tensor->start_offset;

    // Unpack tensor: group_b_inline37329__ssa_v0
    __gm__ Tensor* group_b_inline37329__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[18]);
    __gm__ int8_t* group_b_inline37329__ssa_v0 = reinterpret_cast<__gm__ int8_t*>(group_b_inline37329__ssa_v0_tensor->buffer.addr) + group_b_inline37329__ssa_v0_tensor->start_offset;

    // Unpack tensor: partial_inline37333__ssa_v0
    __gm__ Tensor* partial_inline37333__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[19]);
    __gm__ int32_t* partial_inline37333__ssa_v0 = reinterpret_cast<__gm__ int32_t*>(partial_inline37333__ssa_v0_tensor->buffer.addr) + partial_inline37333__ssa_v0_tensor->start_offset;

    // Forward to ptoas-generated function
    proj_b_mm(o_r_i8_pad_inline37331__ssa_v2, group_b_inline37329__ssa_v0, partial_inline37333__ssa_v0, __pypto_spmd_block_idx, __pypto_spmd_block_num);
}

}

#endif // LOWLAT_UNIT_b_swa_cube

#if defined(LOWLAT_UNIT_entry_csa_cube)

// Physical MIX phase schedule for one Cube and two Vector lanes per block.

extern "C" __aicore__ __attribute__((always_inline)) void kernel_entry(__gm__ int64_t* args) {
    const int block = get_block_idx(args);
    const int sub = get_sub_block_id(args);
    const int lane = block*2+sub;
    if (block < 24) phase_qk::enter(args, block % 12, 12, sub, block / 12);
    SYNCALL<SyncCoreType::Mix>();
    SYNCALL<SyncCoreType::Mix>();
    if (block < 16) phase_a::enter(args, block, 16, sub, 0);
    SYNCALL<SyncCoreType::Mix>();
    SYNCALL<SyncCoreType::Mix>();
    if (block < 16) phase_b::enter(args, block, 16, sub, 0);
    SYNCALL<SyncCoreType::Mix>();
}

#endif // LOWLAT_UNIT_entry_csa_cube

#if defined(LOWLAT_UNIT_entry_swa_cube)

// Physical MIX phase schedule for one Cube and two Vector lanes per block.

extern "C" __aicore__ __attribute__((always_inline)) void kernel_entry(__gm__ int64_t* args) {
    const int block = get_block_idx(args);
    const int sub = get_sub_block_id(args);
    const int lane = block*2+sub;
    if (block < 6) phase_qk::enter(args, block % 3, 3, sub, block / 3);
    SYNCALL<SyncCoreType::Mix>();
    SYNCALL<SyncCoreType::Mix>();
    if (block < 16) phase_a::enter(args, block, 16, sub, 0);
    SYNCALL<SyncCoreType::Mix>();
    SYNCALL<SyncCoreType::Mix>();
    if (block < 16) phase_b::enter(args, block, 16, sub, 0);
    SYNCALL<SyncCoreType::Mix>();
}

#endif // LOWLAT_UNIT_entry_swa_cube

#if defined(LOWLAT_UNIT_preamble_swa_cube)

// PTO kernel includes and runtime tensor argument access.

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
template<typename T>
static __aicore__ inline __gm__ T* buf(__gm__ int64_t* args, int slot) {
    auto *view=reinterpret_cast<__gm__ Tensor*>(args[slot]);
    return reinterpret_cast<__gm__ T*>(view->buffer.addr)+view->start_offset;
}

#endif // LOWLAT_UNIT_preamble_swa_cube

#if defined(LOWLAT_UNIT_qk_csa_cube)

// Preserved QK, softmax and PV phase. Family-specific cohort order is part of the contract.

namespace phase_qk {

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

// Select the stable valid-first subsequence for three owned tokens.
static __aicore__ inline int64_t cohort_csa_item(__gm__ const int32_t* descriptors,
                                                  int64_t token_lo, int64_t ordinal) {
    const int64_t base = token_lo * 32;
    const int64_t valid_counts[3] = {
        descriptors[base + 1], descriptors[base + 33], descriptors[base + 65],
    };
    const int64_t total_valid = valid_counts[0] + valid_counts[1] + valid_counts[2];
    if (total_valid == 60) {
        const int64_t cluster = ordinal % 12;
        return (token_lo + cluster / 4) * 20 + cluster % 4 + 4 * (ordinal / 12);
    }
    const bool want_valid = ordinal < total_valid;
    int64_t remaining = want_valid ? ordinal : ordinal - total_valid;
    for (int64_t token = 0; token < 3; ++token) {
        const int64_t matching = want_valid ? valid_counts[token] : 20 - valid_counts[token];
        if (remaining >= matching) {
            remaining -= matching;
            continue;
        }
        const uint32_t mask = static_cast<uint32_t>(descriptors[base + token * 32]);
        for (int64_t block = 0; block < 20; ++block) {
            const bool valid = ((mask >> block) & 1u) != 0;
            if (valid == want_valid && remaining-- == 0) return (token_lo + token) * 20 + block;
        }
        break;
    }
    return token_lo * 20 + ordinal;
}
static __aicore__ void qk_pv_1_aic(__gm__ float* v1, __gm__ float* v2, __gm__ float* v3, __gm__ int32_t* v4, __gm__ float* v5, __gm__ int32_t* v6, __gm__ int32_t* v7, __gm__ bfloat16_t* v8, __gm__ int32_t* v9, __gm__ int32_t* v10, __gm__ bfloat16_t* v11, __gm__ bfloat16_t* v12, __gm__ float* v13, int64_t v14, int64_t v15, int64_t v16, int32_t v17, int32_t v18, int64_t cohort_lo) {
  using T = float;

  #if defined(__DAV_CUBE__)
  const int64_t v19 = 32;
  const bool v20 = false;

  const int64_t v21 = 4096;

  const int64_t v22 = 36864;

  const int64_t v23 = 0;

  const int64_t v24 = 1920;

  const int64_t v25 = 1;

  const int64_t v26 = 512;

  const int64_t v27 = 6;

  const int64_t v28 = 32;

  const int64_t v29 = 128;

  const int64_t v30 = 8192;

  const int64_t v31 = 384;

  const int64_t v32 = 23;

  const int64_t v33 = 24;

  const int64_t v34 = 5;

  const int64_t v35 = 0;

  const int64_t v36 = 33;

  const int64_t v37 = 65;

  const int64_t v38 = 97;

  const int64_t v39 = 129;

  const int64_t v40 = 161;

  const int64_t v41 = 120;

  const int32_t v42 = 0;

  const int64_t v43 = 20;

  const int64_t v44 = -1;

  const int64_t v45 = 2;

  const int64_t v46 = 3;

  const int64_t v47 = 4;

  const int64_t v48 = 8;

  const int64_t v49 = 16;

  const int64_t v50 = 64;

  const int64_t v51 = 7;

  const int64_t v52 = 256;

  const int64_t v53 = 9;

  const int64_t v54 = 1024;

  const int64_t v55 = 10;

  const int64_t v56 = 2048;

  const int64_t v57 = 11;

  const int64_t v58 = 4096;

  const int64_t v59 = 12;

  const int64_t v60 = 13;

  const int64_t v61 = 16384;

  const int64_t v62 = 14;

  const int64_t v63 = 32768;

  const int64_t v64 = 15;

  const int64_t v65 = 65536;

  const int64_t v66 = 131072;

  const int64_t v67 = 17;

  const int64_t v68 = 262144;

  const int64_t v69 = 18;

  const int64_t v70 = 524288;

  const int64_t v71 = 19;

  const int64_t v72 = 320;

  const int64_t v73 = 1;

  const int64_t v74 = 1;

  const int64_t v75 = 1;

  int64_t v76 = v24 * v26;

  int64_t v77 = v75 * v76;

  pto::Shape<1, 1, 1, -1, -1> v78 = pto::Shape<1, 1, 1, -1, -1>(v73, v74, v75, v24, v26);

  pto::Stride<-1, -1, -1, -1, -1> v79 = pto::Stride<-1, -1, -1, -1, -1>(v74 * v77, v77, v76, v26, v25);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v80 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v3, v78, v79);

  int64_t v81 = (int64_t) ((uint64_t) v15 * (uint64_t) v29);

  const int64_t v82 = 1;

  const int64_t v83 = 1;

  const int64_t v84 = 1;

  int64_t v85 = v81 * v26;

  int64_t v86 = v84 * v85;

  pto::Shape<1, 1, 1, -1, -1> v87 = pto::Shape<1, 1, 1, -1, -1>(v82, v83, v84, v81, v26);

  pto::Stride<-1, -1, -1, -1, -1> v88 = pto::Stride<-1, -1, -1, -1, -1>(v83 * v86, v86, v85, v26, v25);

  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v89 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v8, v87, v88);

  int64_t v90 = (int64_t) ((uint64_t) v16 * (uint64_t) v28);

  const int64_t v91 = 1;

  const int64_t v92 = 1;

  const int64_t v93 = 1;

  int64_t v94 = v90 * v26;

  int64_t v95 = v93 * v94;

  pto::Shape<1, 1, 1, -1, -1> v96 = pto::Shape<1, 1, 1, -1, -1>(v91, v92, v93, v90, v26);

  pto::Stride<-1, -1, -1, -1, -1> v97 = pto::Stride<-1, -1, -1, -1, -1>(v92 * v95, v95, v94, v26, v25);

  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v98 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v11, v96, v97);

  const int64_t v99 = 1;

  const int64_t v100 = 1;

  const int64_t v101 = 1;

  int64_t v102 = v31 * v26;

  int64_t v103 = v101 * v102;

  pto::Shape<1, 1, 1, -1, -1> v104 = pto::Shape<1, 1, 1, -1, -1>(v99, v100, v101, v31, v26);

  pto::Stride<-1, -1, -1, -1, -1> v105 = pto::Stride<-1, -1, -1, -1, -1>(v100 * v103, v103, v102, v26, v25);

  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v106 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v12, v104, v105);

  Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v107 = Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v28, v26);

  uint64_t v108 = (uint64_t) v21;
  TASSIGN(v107, v108);

  Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v109 = Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v28, v26);

  uint64_t v110 = (uint64_t) v21;
  TASSIGN(v109, v110);

  Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v111 = Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v28, v26);

  uint64_t v112 = (uint64_t) v21;
  TASSIGN(v111, v112);

  Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v113 = Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v28, v26);

  uint64_t v114 = (uint64_t) v21;
  TASSIGN(v113, v114);

  Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v115 = Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v28, v26);

  uint64_t v116 = (uint64_t) v21;
  TASSIGN(v115, v116);

  Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v117 = Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v28, v26);

  uint64_t v118 = (uint64_t) v21;
  TASSIGN(v117, v118);
  auto v119 = TPipe<0, Direction::DIR_BOTH, 2048, 2, 2, true>(v13, v42, v42);

  int64_t v120 = (int64_t) v17;

  int64_t v121 = (int64_t) ((uint64_t) v32 - (uint64_t) v120);

  const int64_t v122 = 1;

  const int64_t v123 = 0;

  int64_t v124 = v121 / v33;

  bool v125 = v121 < v123;

  bool v126 = v33 < v123;

  bool v127 = v125 == v126;

  int64_t v128 = v121 % v33 != v123 && v125 != v126 ? v124 - v122 : v124;

  const int64_t desc = cohort_lo * 32;
  const bool dense_cohort = v4[desc+1] == 20 && v4[desc+33] == 20 && v4[desc+65] == 20;
  if (dense_cohort) {
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
    for (int64_t step=0; step<6; ++step) {
      if (step<5) {
        const int64_t v129=step;
        const int64_t kv_bank=65536*(step%2);
        if (step>=2) wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
    const int64_t v131 = v120 + v129 * 12;
    int64_t v143 = cohort_csa_item(v4, cohort_lo, v131);

    ;
    const int64_t v521 = 1;

    ;
    const int64_t v522 = 0;

    ;
    int64_t v523 = v143 / v43;

    ;
    int64_t v524 = v143 % v43;

    ;
    bool v525 = v143 < v522;

    ;
    bool v526 = v43 < v522;

    ;
    bool v527 = v525 == v526;

    ;
    int64_t v528 = v524 != v522 && v525 != v526 ? v523 - v521 : v523;

    ;
    int64_t v529 = (int64_t) ((uint64_t) v528 * (uint64_t) v43);

    ;
    uint64_t v530 = (uint64_t) v143;

    ;
    int64_t v531 = (int64_t) (v530 - (uint64_t) v529);

    ;
    const int64_t v532 = 1;

    ;
    const int64_t v533 = 0;

    ;
    int64_t v534 = v528 / v27;

    ;
    bool v535 = v528 < v533;

    ;
    bool v536 = v27 < v533;

    ;
    bool v537 = v535 == v536;

    ;
    int64_t v538 = v528 % v27 != v533 && v535 != v536 ? v534 - v532 : v534;

    ;
    int64_t v539 = (int64_t) ((uint64_t) v528 * (uint64_t) v72);

    ;
    int64_t v540 = (int64_t) ((uint64_t) v531 * (uint64_t) v28);

    ;
    int32_t v541 = (v4)[(int64_t) ((uint64_t) v528 * (uint64_t) v28)];

    ;

    ;
    int32_t v542;
    if (v531 == v35) {

      ;
      int64_t v543 = (int64_t) v541 % v45;

      ;
      int64_t v544 = v543 < v35 ? (int64_t) ((uint64_t) v543 + (uint64_t) v45) : v543;

      ;
      v542 = (int32_t) v544;
    } else {
      v542 = v42;
    };

    ;

    ;
    int32_t v545;
    if (v531 == v25) {

      ;
      int64_t v546 = (int64_t) v541;

      ;
      const int64_t v547 = 1;

      ;
      const int64_t v548 = 0;

      ;
      int64_t v549 = v546 / v45;

      ;
      bool v550 = v546 < v548;

      ;
      bool v551 = v45 < v548;

      ;
      bool v552 = v550 == v551;

      ;
      int64_t v553 = v546 % v45 != v548 && v550 != v551 ? v549 - v547 : v549;

      ;
      int64_t v554 = v553 % v45;

      ;
      int64_t v555 = v554 < v35 ? (int64_t) ((uint64_t) v554 + (uint64_t) v45) : v554;

      ;
      v545 = (int32_t) v555;
    } else {
      v545 = v542;
    };

    ;

    ;
    int32_t v556;
    if (v531 == v45) {

      ;
      int64_t v557 = (int64_t) v541;

      ;
      const int64_t v558 = 1;

      ;
      const int64_t v559 = 0;

      ;
      int64_t v560 = v557 / v47;

      ;
      bool v561 = v557 < v559;

      ;
      bool v562 = v47 < v559;

      ;
      bool v563 = v561 == v562;

      ;
      int64_t v564 = v557 % v47 != v559 && v561 != v562 ? v560 - v558 : v560;

      ;
      int64_t v565 = v564 % v45;

      ;
      int64_t v566 = v565 < v35 ? (int64_t) ((uint64_t) v565 + (uint64_t) v45) : v565;

      ;
      v556 = (int32_t) v566;
    } else {
      v556 = v545;
    };

    ;

    ;
    int32_t v567;
    if (v531 == v46) {

      ;
      int64_t v568 = (int64_t) v541;

      ;
      const int64_t v569 = 1;

      ;
      const int64_t v570 = 0;

      ;
      int64_t v571 = v568 / v48;

      ;
      bool v572 = v568 < v570;

      ;
      bool v573 = v48 < v570;

      ;
      bool v574 = v572 == v573;

      ;
      int64_t v575 = v568 % v48 != v570 && v572 != v573 ? v571 - v569 : v571;

      ;
      int64_t v576 = v575 % v45;

      ;
      int64_t v577 = v576 < v35 ? (int64_t) ((uint64_t) v576 + (uint64_t) v45) : v576;

      ;
      v567 = (int32_t) v577;
    } else {
      v567 = v556;
    };

    ;

    ;
    int32_t v578;
    if (v531 == v47) {

      ;
      int64_t v579 = (int64_t) v541;

      ;
      const int64_t v580 = 1;

      ;
      const int64_t v581 = 0;

      ;
      int64_t v582 = v579 / v49;

      ;
      bool v583 = v579 < v581;

      ;
      bool v584 = v49 < v581;

      ;
      bool v585 = v583 == v584;

      ;
      int64_t v586 = v579 % v49 != v581 && v583 != v584 ? v582 - v580 : v582;

      ;
      int64_t v587 = v586 % v45;

      ;
      int64_t v588 = v587 < v35 ? (int64_t) ((uint64_t) v587 + (uint64_t) v45) : v587;

      ;
      v578 = (int32_t) v588;
    } else {
      v578 = v567;
    };

    ;

    ;
    int32_t v589;
    if (v531 == v34) {

      ;
      int64_t v590 = (int64_t) v541;

      ;
      const int64_t v591 = 1;

      ;
      const int64_t v592 = 0;

      ;
      int64_t v593 = v590 / v28;

      ;
      bool v594 = v590 < v592;

      ;
      bool v595 = v28 < v592;

      ;
      bool v596 = v594 == v595;

      ;
      int64_t v597 = v590 % v28 != v592 && v594 != v595 ? v593 - v591 : v593;

      ;
      int64_t v598 = v597 % v45;

      ;
      int64_t v599 = v598 < v35 ? (int64_t) ((uint64_t) v598 + (uint64_t) v45) : v598;

      ;
      v589 = (int32_t) v599;
    } else {
      v589 = v578;
    };

    ;

    ;
    int32_t v600;
    if (v531 == v27) {

      ;
      int64_t v601 = (int64_t) v541;

      ;
      const int64_t v602 = 1;

      ;
      const int64_t v603 = 0;

      ;
      int64_t v604 = v601 / v50;

      ;
      bool v605 = v601 < v603;

      ;
      bool v606 = v50 < v603;

      ;
      bool v607 = v605 == v606;

      ;
      int64_t v608 = v601 % v50 != v603 && v605 != v606 ? v604 - v602 : v604;

      ;
      int64_t v609 = v608 % v45;

      ;
      int64_t v610 = v609 < v35 ? (int64_t) ((uint64_t) v609 + (uint64_t) v45) : v609;

      ;
      v600 = (int32_t) v610;
    } else {
      v600 = v589;
    };

    ;

    ;
    int32_t v611;
    if (v531 == v51) {

      ;
      int64_t v612 = (int64_t) v541;

      ;
      const int64_t v613 = 1;

      ;
      const int64_t v614 = 0;

      ;
      int64_t v615 = v612 / v29;

      ;
      bool v616 = v612 < v614;

      ;
      bool v617 = v29 < v614;

      ;
      bool v618 = v616 == v617;

      ;
      int64_t v619 = v612 % v29 != v614 && v616 != v617 ? v615 - v613 : v615;

      ;
      int64_t v620 = v619 % v45;

      ;
      int64_t v621 = v620 < v35 ? (int64_t) ((uint64_t) v620 + (uint64_t) v45) : v620;

      ;
      v611 = (int32_t) v621;
    } else {
      v611 = v600;
    };

    ;

    ;
    int32_t v622;
    if (v531 == v48) {

      ;
      int64_t v623 = (int64_t) v541;

      ;
      const int64_t v624 = 1;

      ;
      const int64_t v625 = 0;

      ;
      int64_t v626 = v623 / v52;

      ;
      bool v627 = v623 < v625;

      ;
      bool v628 = v52 < v625;

      ;
      bool v629 = v627 == v628;

      ;
      int64_t v630 = v623 % v52 != v625 && v627 != v628 ? v626 - v624 : v626;

      ;
      int64_t v631 = v630 % v45;

      ;
      int64_t v632 = v631 < v35 ? (int64_t) ((uint64_t) v631 + (uint64_t) v45) : v631;

      ;
      v622 = (int32_t) v632;
    } else {
      v622 = v611;
    };

    ;

    ;
    int32_t v633;
    if (v531 == v53) {

      ;
      int64_t v634 = (int64_t) v541;

      ;
      const int64_t v635 = 1;

      ;
      const int64_t v636 = 0;

      ;
      int64_t v637 = v634 / v26;

      ;
      bool v638 = v634 < v636;

      ;
      bool v639 = v26 < v636;

      ;
      bool v640 = v638 == v639;

      ;
      int64_t v641 = v634 % v26 != v636 && v638 != v639 ? v637 - v635 : v637;

      ;
      int64_t v642 = v641 % v45;

      ;
      int64_t v643 = v642 < v35 ? (int64_t) ((uint64_t) v642 + (uint64_t) v45) : v642;

      ;
      v633 = (int32_t) v643;
    } else {
      v633 = v622;
    };

    ;

    ;
    int32_t v644;
    if (v531 == v55) {

      ;
      int64_t v645 = (int64_t) v541;

      ;
      const int64_t v646 = 1;

      ;
      const int64_t v647 = 0;

      ;
      int64_t v648 = v645 / v54;

      ;
      bool v649 = v645 < v647;

      ;
      bool v650 = v54 < v647;

      ;
      bool v651 = v649 == v650;

      ;
      int64_t v652 = v645 % v54 != v647 && v649 != v650 ? v648 - v646 : v648;

      ;
      int64_t v653 = v652 % v45;

      ;
      int64_t v654 = v653 < v35 ? (int64_t) ((uint64_t) v653 + (uint64_t) v45) : v653;

      ;
      v644 = (int32_t) v654;
    } else {
      v644 = v633;
    };

    ;

    ;
    int32_t v655;
    if (v531 == v57) {

      ;
      int64_t v656 = (int64_t) v541;

      ;
      const int64_t v657 = 1;

      ;
      const int64_t v658 = 0;

      ;
      int64_t v659 = v656 / v56;

      ;
      bool v660 = v656 < v658;

      ;
      bool v661 = v56 < v658;

      ;
      bool v662 = v660 == v661;

      ;
      int64_t v663 = v656 % v56 != v658 && v660 != v661 ? v659 - v657 : v659;

      ;
      int64_t v664 = v663 % v45;

      ;
      int64_t v665 = v664 < v35 ? (int64_t) ((uint64_t) v664 + (uint64_t) v45) : v664;

      ;
      v655 = (int32_t) v665;
    } else {
      v655 = v644;
    };

    ;

    ;
    int32_t v666;
    if (v531 == v59) {

      ;
      int64_t v667 = (int64_t) v541;

      ;
      const int64_t v668 = 1;

      ;
      const int64_t v669 = 0;

      ;
      int64_t v670 = v667 / v58;

      ;
      bool v671 = v667 < v669;

      ;
      bool v672 = v58 < v669;

      ;
      bool v673 = v671 == v672;

      ;
      int64_t v674 = v667 % v58 != v669 && v671 != v672 ? v670 - v668 : v670;

      ;
      int64_t v675 = v674 % v45;

      ;
      int64_t v676 = v675 < v35 ? (int64_t) ((uint64_t) v675 + (uint64_t) v45) : v675;

      ;
      v666 = (int32_t) v676;
    } else {
      v666 = v655;
    };

    ;

    ;
    int32_t v677;
    if (v531 == v60) {

      ;
      int64_t v678 = (int64_t) v541;

      ;
      const int64_t v679 = 1;

      ;
      const int64_t v680 = 0;

      ;
      int64_t v681 = v678 / v30;

      ;
      bool v682 = v678 < v680;

      ;
      bool v683 = v30 < v680;

      ;
      bool v684 = v682 == v683;

      ;
      int64_t v685 = v678 % v30 != v680 && v682 != v683 ? v681 - v679 : v681;

      ;
      int64_t v686 = v685 % v45;

      ;
      int64_t v687 = v686 < v35 ? (int64_t) ((uint64_t) v686 + (uint64_t) v45) : v686;

      ;
      v677 = (int32_t) v687;
    } else {
      v677 = v666;
    };

    ;

    ;
    int32_t v688;
    if (v531 == v62) {

      ;
      int64_t v689 = (int64_t) v541;

      ;
      const int64_t v690 = 1;

      ;
      const int64_t v691 = 0;

      ;
      int64_t v692 = v689 / v61;

      ;
      bool v693 = v689 < v691;

      ;
      bool v694 = v61 < v691;

      ;
      bool v695 = v693 == v694;

      ;
      int64_t v696 = v689 % v61 != v691 && v693 != v694 ? v692 - v690 : v692;

      ;
      int64_t v697 = v696 % v45;

      ;
      int64_t v698 = v697 < v35 ? (int64_t) ((uint64_t) v697 + (uint64_t) v45) : v697;

      ;
      v688 = (int32_t) v698;
    } else {
      v688 = v677;
    };

    ;

    ;
    int32_t v699;
    if (v531 == v64) {

      ;
      int64_t v700 = (int64_t) v541;

      ;
      const int64_t v701 = 1;

      ;
      const int64_t v702 = 0;

      ;
      int64_t v703 = v700 / v63;

      ;
      bool v704 = v700 < v702;

      ;
      bool v705 = v63 < v702;

      ;
      bool v706 = v704 == v705;

      ;
      int64_t v707 = v700 % v63 != v702 && v704 != v705 ? v703 - v701 : v703;

      ;
      int64_t v708 = v707 % v45;

      ;
      int64_t v709 = v708 < v35 ? (int64_t) ((uint64_t) v708 + (uint64_t) v45) : v708;

      ;
      v699 = (int32_t) v709;
    } else {
      v699 = v688;
    };

    ;

    ;
    int32_t v710;
    if (v531 == v49) {

      ;
      int64_t v711 = (int64_t) v541;

      ;
      const int64_t v712 = 1;

      ;
      const int64_t v713 = 0;

      ;
      int64_t v714 = v711 / v65;

      ;
      bool v715 = v711 < v713;

      ;
      bool v716 = v65 < v713;

      ;
      bool v717 = v715 == v716;

      ;
      int64_t v718 = v711 % v65 != v713 && v715 != v716 ? v714 - v712 : v714;

      ;
      int64_t v719 = v718 % v45;

      ;
      int64_t v720 = v719 < v35 ? (int64_t) ((uint64_t) v719 + (uint64_t) v45) : v719;

      ;
      v710 = (int32_t) v720;
    } else {
      v710 = v699;
    };

    ;

    ;
    int32_t v721;
    if (v531 == v67) {

      ;
      int64_t v722 = (int64_t) v541;

      ;
      const int64_t v723 = 1;

      ;
      const int64_t v724 = 0;

      ;
      int64_t v725 = v722 / v66;

      ;
      bool v726 = v722 < v724;

      ;
      bool v727 = v66 < v724;

      ;
      bool v728 = v726 == v727;

      ;
      int64_t v729 = v722 % v66 != v724 && v726 != v727 ? v725 - v723 : v725;

      ;
      int64_t v730 = v729 % v45;

      ;
      int64_t v731 = v730 < v35 ? (int64_t) ((uint64_t) v730 + (uint64_t) v45) : v730;

      ;
      v721 = (int32_t) v731;
    } else {
      v721 = v710;
    };

    ;

    ;
    int32_t v732;
    if (v531 == v69) {

      ;
      int64_t v733 = (int64_t) v541;

      ;
      const int64_t v734 = 1;

      ;
      const int64_t v735 = 0;

      ;
      int64_t v736 = v733 / v68;

      ;
      bool v737 = v733 < v735;

      ;
      bool v738 = v68 < v735;

      ;
      bool v739 = v737 == v738;

      ;
      int64_t v740 = v733 % v68 != v735 && v737 != v738 ? v736 - v734 : v736;

      ;
      int64_t v741 = v740 % v45;

      ;
      int64_t v742 = v741 < v35 ? (int64_t) ((uint64_t) v741 + (uint64_t) v45) : v741;

      ;
      v732 = (int32_t) v742;
    } else {
      v732 = v721;
    };

    ;

    ;
    int32_t v743;
    if (v531 == v71) {

      ;
      int64_t v744 = (int64_t) v541;

      ;
      const int64_t v745 = 1;

      ;
      const int64_t v746 = 0;

      ;
      int64_t v747 = v744 / v70;

      ;
      bool v748 = v744 < v746;

      ;
      bool v749 = v70 < v746;

      ;
      bool v750 = v748 == v749;

      ;
      int64_t v751 = v744 % v70 != v746 && v748 != v749 ? v747 - v745 : v747;

      ;
      int64_t v752 = v751 % v45;

      ;
      int64_t v753 = v752 < v35 ? (int64_t) ((uint64_t) v752 + (uint64_t) v45) : v752;

      ;
      v743 = (int32_t) v753;
    } else {
      v743 = v732;
    };

    ;
    int64_t v754 = (int64_t) v743;

    ;

      ;
      Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v755 = Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v28, v26);

      ;
      uint64_t v756 = (uint64_t) v21;
      TASSIGN(v755, v756 + kv_bank);

      ;
      int64_t v757 = (int64_t) ((uint64_t) v29 - (uint64_t) v540);

      ;
      int64_t v758 = v757 < v35 ? v35 : v757;

      ;
      int64_t v759 = v758 < v28 ? v758 : v28;

      ;
      if (v759 > v35) {

        ;
        int32_t v760 = (v6)[v528];

        ;
        int64_t v761 = (int64_t) v760;

        ;
        int64_t v762 = (int64_t) ((uint64_t) v761 + (uint64_t) v25);

        ;
        int64_t v763 = v762 < v29 ? v762 : v29;

        ;
        int64_t v764 = (int64_t) ((uint64_t) v761 - (uint64_t) v763);

        ;
        int64_t v765 = (int64_t) ((uint64_t) v764 + (uint64_t) v25);

        ;
        int64_t v766 = (int64_t) ((uint64_t) v763 - (uint64_t) v540);

        ;
        int64_t v767 = v766 < v35 ? v35 : v766;

        ;
        int64_t v768 = v767 < v759 ? v767 : v759;

        ;
        int64_t v769 = (int64_t) ((uint64_t) v765 + (uint64_t) v540) % v29;

        ;
        int64_t v770 = v769 < v35 ? (int64_t) ((uint64_t) v769 + (uint64_t) v29) : v769;

        ;
        int64_t v771 = (int64_t) ((uint64_t) v29 - (uint64_t) v770);

        ;
        int64_t v772 = v771 < v768 ? v771 : v768;

        ;
        if (v772 > v35) {

          ;
          int64_t v773 = (int64_t) ((uint64_t) v528 * (uint64_t) v29);

          ;
          int32_t v774 = (v7)[(int64_t) ((uint64_t) v773 + (uint64_t) v540)];

          ;
          int64_t v775 = (int64_t) v774;

          ;
          int64_t v776 = v775 < v35 ? v35 : v775;

          ;
          Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v777 = Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v772);

          ;
          uint64_t v778 = (uint64_t) v21;
          TASSIGN(v777, v778 + kv_bank);

          ;
          int64_t v779 = v776 < v35 ? v35 : v776;

          ;
          const int64_t v780 = 0;

          ;
          __gm__ bfloat16_t* v781 = PTOAS__GLOBAL_TENSOR_DATA(v89);

          ;
          const int64_t v782 = 1;

          ;
          const int64_t v783 = 1;

          ;
          const int64_t v784 = 1;

          ;
          int64_t v785 = v772 * v26;

          ;
          int64_t v786 = v784 * v785;

          ;
          pto::Shape<1, 1, 1, -1, 512> v787 = pto::Shape<1, 1, 1, -1, 512>(v782, v783, v784, v772, v26);

          ;
          pto::Stride<-1, -1, -1, -1, -1> v788 = pto::Stride<-1, -1, -1, -1, -1>(v783 * v786, v786, v785, v26, v25);

          ;
          GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v789 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v781 + (v780 + v779 * v26 + v35 * v25), v787, v788);
          TLOAD(v777, v789);
        };

        ;
        if (v771 < v768) {

          ;
          int64_t v790 = (int64_t) ((uint64_t) v540 + (uint64_t) v771);

          ;
          int64_t v791 = (int64_t) ((uint64_t) v528 * (uint64_t) v29);

          ;
          int32_t v792 = (v7)[(int64_t) ((uint64_t) v791 + (uint64_t) v790)];

          ;
          int64_t v793 = (int64_t) v792;

          ;
          int64_t v794 = v793 < v35 ? v35 : v793;

          ;
          int64_t v795 = (int64_t) ((uint64_t) v768 - (uint64_t) v771);

          ;
          int64_t v796 = (int64_t) ((uint64_t) v771 * (uint64_t) v19);

          ;
          int64_t v797 = (int64_t) ((uint64_t) v796 + (uint64_t) v21);

          ;
          Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v798 = Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v795);

          ;
          uint64_t v799 = (uint64_t) v797;
          TASSIGN(v798, v799 + kv_bank);

          ;
          int64_t v800 = v794 < v35 ? v35 : v794;

          ;
          const int64_t v801 = 0;

          ;
          __gm__ bfloat16_t* v802 = PTOAS__GLOBAL_TENSOR_DATA(v89);

          ;
          const int64_t v803 = 1;

          ;
          const int64_t v804 = 1;

          ;
          const int64_t v805 = 1;

          ;
          int64_t v806 = v795 * v26;

          ;
          int64_t v807 = v805 * v806;

          ;
          pto::Shape<1, 1, 1, -1, 512> v808 = pto::Shape<1, 1, 1, -1, 512>(v803, v804, v805, v795, v26);

          ;
          pto::Stride<-1, -1, -1, -1, -1> v809 = pto::Stride<-1, -1, -1, -1, -1>(v804 * v807, v807, v806, v26, v25);

          ;
          GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v810 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v802 + (v801 + v800 * v26 + v35 * v25), v808, v809);
          TLOAD(v798, v810);
        };

        ;
        int64_t v811 = (int64_t) ((uint64_t) v759 - (uint64_t) v768);

        ;
        if (v811 > v35) {

          ;
          int64_t v812 = (int64_t) ((uint64_t) v768 * (uint64_t) v19);

          ;
          int64_t v813 = (int64_t) ((uint64_t) v812 + (uint64_t) v21);

          ;
          Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v814 = Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v811);

          ;
          uint64_t v815 = (uint64_t) v813;
          TASSIGN(v814, v815 + kv_bank);

          ;
          const int64_t v816 = 0;

          ;
          __gm__ bfloat16_t* v817 = PTOAS__GLOBAL_TENSOR_DATA(v89);

          ;
          const int64_t v818 = 1;

          ;
          const int64_t v819 = 1;

          ;
          const int64_t v820 = 1;

          ;
          int64_t v821 = v811 * v26;

          ;
          int64_t v822 = v820 * v821;

          ;
          pto::Shape<1, 1, 1, -1, 512> v823 = pto::Shape<1, 1, 1, -1, 512>(v818, v819, v820, v811, v26);

          ;
          pto::Stride<-1, -1, -1, -1, -1> v824 = pto::Stride<-1, -1, -1, -1, -1>(v819 * v822, v822, v821, v26, v25);

          ;
          GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v825 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v817 + (v816 + v35 * v26 + v35 * v25), v823, v824);
          TLOAD(v814, v825);
        };
      };
      for (int64_t v826 = v759; v826 < v28; v826 += v25) {

        ;
        int64_t v827 = (int64_t) ((uint64_t) v540 + (uint64_t) v826);

        ;
        int64_t v828 = (int64_t) ((uint64_t) v827 - (uint64_t) v29);

        ;
        if (v828 < v26) {

          ;
          int64_t v829 = (int64_t) ((uint64_t) v528 * (uint64_t) v26);

          ;
          int32_t v830 = (v9)[(int64_t) ((uint64_t) v829 + (uint64_t) v828)];

          ;
          int64_t v831 = (int64_t) v830;

          ;
          if (v831 >= v35) {

            ;
            const int64_t v832 = 1;

            ;
            const int64_t v833 = 0;

            ;
            int64_t v834 = v831 / v28;

            ;
            bool v835 = v831 < v833;

            ;
            bool v836 = v28 < v833;

            ;
            bool v837 = v835 == v836;

            ;
            int64_t v838 = v831 % v28 != v833 && v835 != v836 ? v834 - v832 : v834;

            ;
            int64_t v839 = (int64_t) ((uint64_t) v538 * (uint64_t) v30);

            ;
            int32_t v840 = (v10)[(int64_t) ((uint64_t) v839 + (uint64_t) v838)];

            ;
            int64_t v841 = (int64_t) ((uint64_t) ((int64_t) v840) * (uint64_t) v28);

            ;
            int64_t v842 = v831 % v28;

            ;
            int64_t v843 = v842 < v35 ? (int64_t) ((uint64_t) v842 + (uint64_t) v28) : v842;

            ;
            int64_t v844 = (int64_t) ((uint64_t) v841 + (uint64_t) v843);

            ;
            int64_t v845 = (int64_t) ((uint64_t) v826 * (uint64_t) v19);

            ;
            int64_t v846 = (int64_t) ((uint64_t) v845 + (uint64_t) v21);

            ;
            Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, 1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v847;

            ;
            uint64_t v848 = (uint64_t) v846;
            TASSIGN(v847, v848 + kv_bank);

            ;
            int64_t v849 = v844 < v35 ? v35 : v844;

            ;
            __gm__ bfloat16_t* v850 = PTOAS__GLOBAL_TENSOR_DATA(v98);

            ;
            const int64_t v851 = 0;

            ;
            const int64_t v852 = 512;

            ;
            pto::Shape<1, 1, 1, 1, 512> v853 = pto::Shape<1, 1, 1, 1, 512>();

            ;
            pto::Stride<512, 512, 512, 512, 1> v854 = pto::Stride<512, 512, 512, 512, 1>();

            ;
            GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<512, 512, 512, 512, 1>, pto::Layout::ND> v855 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<512, 512, 512, 512, 1>, pto::Layout::ND>(v850 + (v851 + v849 * v852), v853, v854);
            TLOAD(v847, v855);
          } else {

            ;
            int64_t v856 = (int64_t) ((uint64_t) v826 * (uint64_t) v19);

            ;
            int64_t v857 = (int64_t) ((uint64_t) v856 + (uint64_t) v21);

            ;
            Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, 1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v858;

            ;
            uint64_t v859 = (uint64_t) v857;
            TASSIGN(v858, v859 + kv_bank);

            ;
            __gm__ bfloat16_t* v860 = PTOAS__GLOBAL_TENSOR_DATA(v89);

            ;
            pto::Shape<1, 1, 1, 1, 512> v861 = pto::Shape<1, 1, 1, 1, 512>();

            ;
            pto::Stride<512, 512, 512, 512, 1> v862 = pto::Stride<512, 512, 512, 512, 1>();

            ;
            GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<512, 512, 512, 512, 1>, pto::Layout::ND> v863 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<512, 512, 512, 512, 1>, pto::Layout::ND>(v860, v861, v862);
            TLOAD(v858, v863);
          };
        } else {

          ;
          int64_t v864 = (int64_t) ((uint64_t) v826 * (uint64_t) v19);

          ;
          int64_t v865 = (int64_t) ((uint64_t) v864 + (uint64_t) v21);

          ;
          Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, 1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v866;

          ;
          uint64_t v867 = (uint64_t) v865;
          TASSIGN(v866, v867 + kv_bank);

          ;
          __gm__ bfloat16_t* v868 = PTOAS__GLOBAL_TENSOR_DATA(v89);

          ;
          pto::Shape<1, 1, 1, 1, 512> v869 = pto::Shape<1, 1, 1, 1, 512>();

          ;
          pto::Stride<512, 512, 512, 512, 1> v870 = pto::Stride<512, 512, 512, 512, 1>();

          ;
          GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<512, 512, 512, 512, 1>, pto::Layout::ND> v871 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<512, 512, 512, 512, 1>, pto::Layout::ND>(v868, v869, v870);
          TLOAD(v866, v871);
        };
      };

      ;
      int64_t v872 = (int64_t) ((uint64_t) v528 * (uint64_t) v50);

      ;
      int64_t v873 = (int64_t) ((uint64_t) v872 + (uint64_t) v14);

      ;
      Tile<TileType::Mat, bfloat16_t, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v874 = Tile<TileType::Mat, bfloat16_t, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v48, v26);

      ;
      uint64_t v875 = (uint64_t) v22;
      TASSIGN(v874, v875);

      ;
      int64_t v876 = v873 < v35 ? v35 : v873;

      ;
      __gm__ bfloat16_t* v877 = PTOAS__GLOBAL_TENSOR_DATA(v106);

      ;
      const int64_t v878 = 0;

      ;
      const int64_t v879 = 512;

      ;
      pto::Shape<1, 1, 1, 8, 512> v880 = pto::Shape<1, 1, 1, 8, 512>();

      ;
      pto::Stride<4096, 4096, 4096, 512, 1> v881 = pto::Stride<4096, 4096, 4096, 512, 1>();

      ;
      GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 8, 512>, pto::Stride<4096, 4096, 4096, 512, 1>, pto::Layout::ND> v882 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 8, 512>, pto::Stride<4096, 4096, 4096, 512, 1>, pto::Layout::ND>(v877 + (v878 + v876 * v879), v880, v881);
      if (step==0) TLOAD(v874, v882);
      set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

      ;
      Tile<TileType::Mat, bfloat16_t, 512, 32, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v883 = Tile<TileType::Mat, bfloat16_t, 512, 32, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v26, v28);

      ;
      uint64_t v884 = (uint64_t) v21;
      TASSIGN(v883, v884 + kv_bank);

      ;
      Tile<TileType::Left, bfloat16_t, 16, 512, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v885 = Tile<TileType::Left, bfloat16_t, 16, 512, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v48, v26);

      ;
      uint64_t v886 = 16384;
      TASSIGN(v885, v886);
      wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
      wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
      if (step==0) TMOV(v885, v874);

      ;
      Tile<TileType::Right, bfloat16_t, 512, 32, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v887 = Tile<TileType::Right, bfloat16_t, 512, 32, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v26, v28);

      ;
      uint64_t v888 = (uint64_t) v23;
      TASSIGN(v887, v888);
      TMOV(v887, v883);
      set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

      ;
      Tile<TileType::Acc, float, 16, 32, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Normal> v889 = Tile<TileType::Acc, float, 16, 32, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Normal>(v48, v28);

      ;
      uint64_t v890 = (uint64_t) v23;
      TASSIGN(v889, v890);
      wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
      wait_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
      TMATMUL(v889, v885, v887);
      set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
      wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
      TPUSH<TPipe<0, Direction::DIR_BOTH, 2048, 2, 2, true>, Tile<TileType::Acc, float, 16, 32, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Normal>, TileSplitAxis::TILE_NO_SPLIT>(v119, v889);
      set_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
      }
      if (step>0) {
        const int64_t pending=step-1;
        const int64_t item=cohort_csa_item(v4, cohort_lo, v120+pending*12);
        const int64_t v531=item%20;
        const int64_t v539=(item/20)*v72;
        TASSIGN(v107, static_cast<uint64_t>(v21+65536*(pending%2)));

      ;
      const int32_t v891 = 16;

      ;
      const int32_t v892 = 32;

      ;
      Tile<TileType::Mat, bfloat16_t, 16, 32, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v893 = Tile<TileType::Mat, bfloat16_t, 16, 32, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v891, v892);
      v893.SetValidShape(v48, v28);
      TPOP<TPipe<0, Direction::DIR_BOTH, 2048, 2, 2, true>, Tile<TileType::Mat, bfloat16_t, 16, 32, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>, TileSplitAxis::TILE_NO_SPLIT>(v119, v893);
      set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);

      ;
      Tile<TileType::Left, bfloat16_t, 16, 32, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v894 = Tile<TileType::Left, bfloat16_t, 16, 32, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v48, v28);

      ;
      uint64_t v895 = (uint64_t) v23;
      TASSIGN(v894, v895);
      wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
      wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
      TMOV(v894, v893);
      TFREE<TPipe<0, Direction::DIR_BOTH, 2048, 2, 2, true>, TileSplitAxis::TILE_NO_SPLIT>(v119);

      ;
      Tile<TileType::Right, bfloat16_t, 32, 512, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v896 = Tile<TileType::Right, bfloat16_t, 32, 512, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v28, v26);

      ;
      uint64_t v897 = (uint64_t) v23;
      TASSIGN(v896, v897);
      TMOV(v896, v107);
      set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
      if (pending<3) set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);

      ;
      Tile<TileType::Acc, float, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Normal> v898 = Tile<TileType::Acc, float, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Normal>(v48, v26);

      ;
      uint64_t v899 = (uint64_t) v23;
      TASSIGN(v898, v899);
      wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
      wait_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
      TMATMUL(v898, v894, v896);
      set_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);

      ;
      int64_t v900 = (int64_t) ((uint64_t) v531 * (uint64_t) v49);

      ;
      int64_t v901 = (int64_t) ((uint64_t) v539 + (uint64_t) v900);

      ;
      int64_t v902 = v901 < v35 ? v35 : v901;

      ;
      __gm__ float* v903 = PTOAS__GLOBAL_TENSOR_DATA(v80);

      ;
      const int64_t v904 = 0;

      ;
      const int64_t v905 = 512;

      ;
      pto::Shape<1, 1, 1, 8, 512> v906 = pto::Shape<1, 1, 1, 8, 512>();

      ;
      pto::Stride<4096, 4096, 4096, 512, 1> v907 = pto::Stride<4096, 4096, 4096, 512, 1>();

      ;
      GlobalTensor<float, pto::Shape<1, 1, 1, 8, 512>, pto::Stride<4096, 4096, 4096, 512, 1>, pto::Layout::ND> v908 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 512>, pto::Stride<4096, 4096, 4096, 512, 1>, pto::Layout::ND>(v903 + (v904 + v902 * v905), v906, v907);
      wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
      TSTORE(v908, v898);
      set_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
      }
    }
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
    pipe_barrier(PIPE_ALL);
    return;
  }
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
  for (int64_t v129 = v35; v129 < 5; v129 += v25) {
    const int64_t v131 = v120 + v129 * 12;
    int64_t v143 = cohort_csa_item(v4, cohort_lo, v131);

    ;
    const int64_t v521 = 1;

    ;
    const int64_t v522 = 0;

    ;
    int64_t v523 = v143 / v43;

    ;
    int64_t v524 = v143 % v43;

    ;
    bool v525 = v143 < v522;

    ;
    bool v526 = v43 < v522;

    ;
    bool v527 = v525 == v526;

    ;
    int64_t v528 = v524 != v522 && v525 != v526 ? v523 - v521 : v523;

    ;
    int64_t v529 = (int64_t) ((uint64_t) v528 * (uint64_t) v43);

    ;
    uint64_t v530 = (uint64_t) v143;

    ;
    int64_t v531 = (int64_t) (v530 - (uint64_t) v529);

    ;
    const int64_t v532 = 1;

    ;
    const int64_t v533 = 0;

    ;
    int64_t v534 = v528 / v27;

    ;
    bool v535 = v528 < v533;

    ;
    bool v536 = v27 < v533;

    ;
    bool v537 = v535 == v536;

    ;
    int64_t v538 = v528 % v27 != v533 && v535 != v536 ? v534 - v532 : v534;

    ;
    int64_t v539 = (int64_t) ((uint64_t) v528 * (uint64_t) v72);

    ;
    int64_t v540 = (int64_t) ((uint64_t) v531 * (uint64_t) v28);

    ;
    int32_t v541 = (v4)[(int64_t) ((uint64_t) v528 * (uint64_t) v28)];

    ;

    ;
    int32_t v542;
    if (v531 == v35) {

      ;
      int64_t v543 = (int64_t) v541 % v45;

      ;
      int64_t v544 = v543 < v35 ? (int64_t) ((uint64_t) v543 + (uint64_t) v45) : v543;

      ;
      v542 = (int32_t) v544;
    } else {
      v542 = v42;
    };

    ;

    ;
    int32_t v545;
    if (v531 == v25) {

      ;
      int64_t v546 = (int64_t) v541;

      ;
      const int64_t v547 = 1;

      ;
      const int64_t v548 = 0;

      ;
      int64_t v549 = v546 / v45;

      ;
      bool v550 = v546 < v548;

      ;
      bool v551 = v45 < v548;

      ;
      bool v552 = v550 == v551;

      ;
      int64_t v553 = v546 % v45 != v548 && v550 != v551 ? v549 - v547 : v549;

      ;
      int64_t v554 = v553 % v45;

      ;
      int64_t v555 = v554 < v35 ? (int64_t) ((uint64_t) v554 + (uint64_t) v45) : v554;

      ;
      v545 = (int32_t) v555;
    } else {
      v545 = v542;
    };

    ;

    ;
    int32_t v556;
    if (v531 == v45) {

      ;
      int64_t v557 = (int64_t) v541;

      ;
      const int64_t v558 = 1;

      ;
      const int64_t v559 = 0;

      ;
      int64_t v560 = v557 / v47;

      ;
      bool v561 = v557 < v559;

      ;
      bool v562 = v47 < v559;

      ;
      bool v563 = v561 == v562;

      ;
      int64_t v564 = v557 % v47 != v559 && v561 != v562 ? v560 - v558 : v560;

      ;
      int64_t v565 = v564 % v45;

      ;
      int64_t v566 = v565 < v35 ? (int64_t) ((uint64_t) v565 + (uint64_t) v45) : v565;

      ;
      v556 = (int32_t) v566;
    } else {
      v556 = v545;
    };

    ;

    ;
    int32_t v567;
    if (v531 == v46) {

      ;
      int64_t v568 = (int64_t) v541;

      ;
      const int64_t v569 = 1;

      ;
      const int64_t v570 = 0;

      ;
      int64_t v571 = v568 / v48;

      ;
      bool v572 = v568 < v570;

      ;
      bool v573 = v48 < v570;

      ;
      bool v574 = v572 == v573;

      ;
      int64_t v575 = v568 % v48 != v570 && v572 != v573 ? v571 - v569 : v571;

      ;
      int64_t v576 = v575 % v45;

      ;
      int64_t v577 = v576 < v35 ? (int64_t) ((uint64_t) v576 + (uint64_t) v45) : v576;

      ;
      v567 = (int32_t) v577;
    } else {
      v567 = v556;
    };

    ;

    ;
    int32_t v578;
    if (v531 == v47) {

      ;
      int64_t v579 = (int64_t) v541;

      ;
      const int64_t v580 = 1;

      ;
      const int64_t v581 = 0;

      ;
      int64_t v582 = v579 / v49;

      ;
      bool v583 = v579 < v581;

      ;
      bool v584 = v49 < v581;

      ;
      bool v585 = v583 == v584;

      ;
      int64_t v586 = v579 % v49 != v581 && v583 != v584 ? v582 - v580 : v582;

      ;
      int64_t v587 = v586 % v45;

      ;
      int64_t v588 = v587 < v35 ? (int64_t) ((uint64_t) v587 + (uint64_t) v45) : v587;

      ;
      v578 = (int32_t) v588;
    } else {
      v578 = v567;
    };

    ;

    ;
    int32_t v589;
    if (v531 == v34) {

      ;
      int64_t v590 = (int64_t) v541;

      ;
      const int64_t v591 = 1;

      ;
      const int64_t v592 = 0;

      ;
      int64_t v593 = v590 / v28;

      ;
      bool v594 = v590 < v592;

      ;
      bool v595 = v28 < v592;

      ;
      bool v596 = v594 == v595;

      ;
      int64_t v597 = v590 % v28 != v592 && v594 != v595 ? v593 - v591 : v593;

      ;
      int64_t v598 = v597 % v45;

      ;
      int64_t v599 = v598 < v35 ? (int64_t) ((uint64_t) v598 + (uint64_t) v45) : v598;

      ;
      v589 = (int32_t) v599;
    } else {
      v589 = v578;
    };

    ;

    ;
    int32_t v600;
    if (v531 == v27) {

      ;
      int64_t v601 = (int64_t) v541;

      ;
      const int64_t v602 = 1;

      ;
      const int64_t v603 = 0;

      ;
      int64_t v604 = v601 / v50;

      ;
      bool v605 = v601 < v603;

      ;
      bool v606 = v50 < v603;

      ;
      bool v607 = v605 == v606;

      ;
      int64_t v608 = v601 % v50 != v603 && v605 != v606 ? v604 - v602 : v604;

      ;
      int64_t v609 = v608 % v45;

      ;
      int64_t v610 = v609 < v35 ? (int64_t) ((uint64_t) v609 + (uint64_t) v45) : v609;

      ;
      v600 = (int32_t) v610;
    } else {
      v600 = v589;
    };

    ;

    ;
    int32_t v611;
    if (v531 == v51) {

      ;
      int64_t v612 = (int64_t) v541;

      ;
      const int64_t v613 = 1;

      ;
      const int64_t v614 = 0;

      ;
      int64_t v615 = v612 / v29;

      ;
      bool v616 = v612 < v614;

      ;
      bool v617 = v29 < v614;

      ;
      bool v618 = v616 == v617;

      ;
      int64_t v619 = v612 % v29 != v614 && v616 != v617 ? v615 - v613 : v615;

      ;
      int64_t v620 = v619 % v45;

      ;
      int64_t v621 = v620 < v35 ? (int64_t) ((uint64_t) v620 + (uint64_t) v45) : v620;

      ;
      v611 = (int32_t) v621;
    } else {
      v611 = v600;
    };

    ;

    ;
    int32_t v622;
    if (v531 == v48) {

      ;
      int64_t v623 = (int64_t) v541;

      ;
      const int64_t v624 = 1;

      ;
      const int64_t v625 = 0;

      ;
      int64_t v626 = v623 / v52;

      ;
      bool v627 = v623 < v625;

      ;
      bool v628 = v52 < v625;

      ;
      bool v629 = v627 == v628;

      ;
      int64_t v630 = v623 % v52 != v625 && v627 != v628 ? v626 - v624 : v626;

      ;
      int64_t v631 = v630 % v45;

      ;
      int64_t v632 = v631 < v35 ? (int64_t) ((uint64_t) v631 + (uint64_t) v45) : v631;

      ;
      v622 = (int32_t) v632;
    } else {
      v622 = v611;
    };

    ;

    ;
    int32_t v633;
    if (v531 == v53) {

      ;
      int64_t v634 = (int64_t) v541;

      ;
      const int64_t v635 = 1;

      ;
      const int64_t v636 = 0;

      ;
      int64_t v637 = v634 / v26;

      ;
      bool v638 = v634 < v636;

      ;
      bool v639 = v26 < v636;

      ;
      bool v640 = v638 == v639;

      ;
      int64_t v641 = v634 % v26 != v636 && v638 != v639 ? v637 - v635 : v637;

      ;
      int64_t v642 = v641 % v45;

      ;
      int64_t v643 = v642 < v35 ? (int64_t) ((uint64_t) v642 + (uint64_t) v45) : v642;

      ;
      v633 = (int32_t) v643;
    } else {
      v633 = v622;
    };

    ;

    ;
    int32_t v644;
    if (v531 == v55) {

      ;
      int64_t v645 = (int64_t) v541;

      ;
      const int64_t v646 = 1;

      ;
      const int64_t v647 = 0;

      ;
      int64_t v648 = v645 / v54;

      ;
      bool v649 = v645 < v647;

      ;
      bool v650 = v54 < v647;

      ;
      bool v651 = v649 == v650;

      ;
      int64_t v652 = v645 % v54 != v647 && v649 != v650 ? v648 - v646 : v648;

      ;
      int64_t v653 = v652 % v45;

      ;
      int64_t v654 = v653 < v35 ? (int64_t) ((uint64_t) v653 + (uint64_t) v45) : v653;

      ;
      v644 = (int32_t) v654;
    } else {
      v644 = v633;
    };

    ;

    ;
    int32_t v655;
    if (v531 == v57) {

      ;
      int64_t v656 = (int64_t) v541;

      ;
      const int64_t v657 = 1;

      ;
      const int64_t v658 = 0;

      ;
      int64_t v659 = v656 / v56;

      ;
      bool v660 = v656 < v658;

      ;
      bool v661 = v56 < v658;

      ;
      bool v662 = v660 == v661;

      ;
      int64_t v663 = v656 % v56 != v658 && v660 != v661 ? v659 - v657 : v659;

      ;
      int64_t v664 = v663 % v45;

      ;
      int64_t v665 = v664 < v35 ? (int64_t) ((uint64_t) v664 + (uint64_t) v45) : v664;

      ;
      v655 = (int32_t) v665;
    } else {
      v655 = v644;
    };

    ;

    ;
    int32_t v666;
    if (v531 == v59) {

      ;
      int64_t v667 = (int64_t) v541;

      ;
      const int64_t v668 = 1;

      ;
      const int64_t v669 = 0;

      ;
      int64_t v670 = v667 / v58;

      ;
      bool v671 = v667 < v669;

      ;
      bool v672 = v58 < v669;

      ;
      bool v673 = v671 == v672;

      ;
      int64_t v674 = v667 % v58 != v669 && v671 != v672 ? v670 - v668 : v670;

      ;
      int64_t v675 = v674 % v45;

      ;
      int64_t v676 = v675 < v35 ? (int64_t) ((uint64_t) v675 + (uint64_t) v45) : v675;

      ;
      v666 = (int32_t) v676;
    } else {
      v666 = v655;
    };

    ;

    ;
    int32_t v677;
    if (v531 == v60) {

      ;
      int64_t v678 = (int64_t) v541;

      ;
      const int64_t v679 = 1;

      ;
      const int64_t v680 = 0;

      ;
      int64_t v681 = v678 / v30;

      ;
      bool v682 = v678 < v680;

      ;
      bool v683 = v30 < v680;

      ;
      bool v684 = v682 == v683;

      ;
      int64_t v685 = v678 % v30 != v680 && v682 != v683 ? v681 - v679 : v681;

      ;
      int64_t v686 = v685 % v45;

      ;
      int64_t v687 = v686 < v35 ? (int64_t) ((uint64_t) v686 + (uint64_t) v45) : v686;

      ;
      v677 = (int32_t) v687;
    } else {
      v677 = v666;
    };

    ;

    ;
    int32_t v688;
    if (v531 == v62) {

      ;
      int64_t v689 = (int64_t) v541;

      ;
      const int64_t v690 = 1;

      ;
      const int64_t v691 = 0;

      ;
      int64_t v692 = v689 / v61;

      ;
      bool v693 = v689 < v691;

      ;
      bool v694 = v61 < v691;

      ;
      bool v695 = v693 == v694;

      ;
      int64_t v696 = v689 % v61 != v691 && v693 != v694 ? v692 - v690 : v692;

      ;
      int64_t v697 = v696 % v45;

      ;
      int64_t v698 = v697 < v35 ? (int64_t) ((uint64_t) v697 + (uint64_t) v45) : v697;

      ;
      v688 = (int32_t) v698;
    } else {
      v688 = v677;
    };

    ;

    ;
    int32_t v699;
    if (v531 == v64) {

      ;
      int64_t v700 = (int64_t) v541;

      ;
      const int64_t v701 = 1;

      ;
      const int64_t v702 = 0;

      ;
      int64_t v703 = v700 / v63;

      ;
      bool v704 = v700 < v702;

      ;
      bool v705 = v63 < v702;

      ;
      bool v706 = v704 == v705;

      ;
      int64_t v707 = v700 % v63 != v702 && v704 != v705 ? v703 - v701 : v703;

      ;
      int64_t v708 = v707 % v45;

      ;
      int64_t v709 = v708 < v35 ? (int64_t) ((uint64_t) v708 + (uint64_t) v45) : v708;

      ;
      v699 = (int32_t) v709;
    } else {
      v699 = v688;
    };

    ;

    ;
    int32_t v710;
    if (v531 == v49) {

      ;
      int64_t v711 = (int64_t) v541;

      ;
      const int64_t v712 = 1;

      ;
      const int64_t v713 = 0;

      ;
      int64_t v714 = v711 / v65;

      ;
      bool v715 = v711 < v713;

      ;
      bool v716 = v65 < v713;

      ;
      bool v717 = v715 == v716;

      ;
      int64_t v718 = v711 % v65 != v713 && v715 != v716 ? v714 - v712 : v714;

      ;
      int64_t v719 = v718 % v45;

      ;
      int64_t v720 = v719 < v35 ? (int64_t) ((uint64_t) v719 + (uint64_t) v45) : v719;

      ;
      v710 = (int32_t) v720;
    } else {
      v710 = v699;
    };

    ;

    ;
    int32_t v721;
    if (v531 == v67) {

      ;
      int64_t v722 = (int64_t) v541;

      ;
      const int64_t v723 = 1;

      ;
      const int64_t v724 = 0;

      ;
      int64_t v725 = v722 / v66;

      ;
      bool v726 = v722 < v724;

      ;
      bool v727 = v66 < v724;

      ;
      bool v728 = v726 == v727;

      ;
      int64_t v729 = v722 % v66 != v724 && v726 != v727 ? v725 - v723 : v725;

      ;
      int64_t v730 = v729 % v45;

      ;
      int64_t v731 = v730 < v35 ? (int64_t) ((uint64_t) v730 + (uint64_t) v45) : v730;

      ;
      v721 = (int32_t) v731;
    } else {
      v721 = v710;
    };

    ;

    ;
    int32_t v732;
    if (v531 == v69) {

      ;
      int64_t v733 = (int64_t) v541;

      ;
      const int64_t v734 = 1;

      ;
      const int64_t v735 = 0;

      ;
      int64_t v736 = v733 / v68;

      ;
      bool v737 = v733 < v735;

      ;
      bool v738 = v68 < v735;

      ;
      bool v739 = v737 == v738;

      ;
      int64_t v740 = v733 % v68 != v735 && v737 != v738 ? v736 - v734 : v736;

      ;
      int64_t v741 = v740 % v45;

      ;
      int64_t v742 = v741 < v35 ? (int64_t) ((uint64_t) v741 + (uint64_t) v45) : v741;

      ;
      v732 = (int32_t) v742;
    } else {
      v732 = v721;
    };

    ;

    ;
    int32_t v743;
    if (v531 == v71) {

      ;
      int64_t v744 = (int64_t) v541;

      ;
      const int64_t v745 = 1;

      ;
      const int64_t v746 = 0;

      ;
      int64_t v747 = v744 / v70;

      ;
      bool v748 = v744 < v746;

      ;
      bool v749 = v70 < v746;

      ;
      bool v750 = v748 == v749;

      ;
      int64_t v751 = v744 % v70 != v746 && v748 != v749 ? v747 - v745 : v747;

      ;
      int64_t v752 = v751 % v45;

      ;
      int64_t v753 = v752 < v35 ? (int64_t) ((uint64_t) v752 + (uint64_t) v45) : v752;

      ;
      v743 = (int32_t) v753;
    } else {
      v743 = v732;
    };

    ;
    int64_t v754 = (int64_t) v743;

    ;
    if (v754 > v35) {

      ;
      Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v755 = Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v28, v26);

      ;
      uint64_t v756 = (uint64_t) v21;
      TASSIGN(v755, v756);

      ;
      int64_t v757 = (int64_t) ((uint64_t) v29 - (uint64_t) v540);

      ;
      int64_t v758 = v757 < v35 ? v35 : v757;

      ;
      int64_t v759 = v758 < v28 ? v758 : v28;

      ;
      wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
      if (v759 > v35) {

        ;
        int32_t v760 = (v6)[v528];

        ;
        int64_t v761 = (int64_t) v760;

        ;
        int64_t v762 = (int64_t) ((uint64_t) v761 + (uint64_t) v25);

        ;
        int64_t v763 = v762 < v29 ? v762 : v29;

        ;
        int64_t v764 = (int64_t) ((uint64_t) v761 - (uint64_t) v763);

        ;
        int64_t v765 = (int64_t) ((uint64_t) v764 + (uint64_t) v25);

        ;
        int64_t v766 = (int64_t) ((uint64_t) v763 - (uint64_t) v540);

        ;
        int64_t v767 = v766 < v35 ? v35 : v766;

        ;
        int64_t v768 = v767 < v759 ? v767 : v759;

        ;
        int64_t v769 = (int64_t) ((uint64_t) v765 + (uint64_t) v540) % v29;

        ;
        int64_t v770 = v769 < v35 ? (int64_t) ((uint64_t) v769 + (uint64_t) v29) : v769;

        ;
        int64_t v771 = (int64_t) ((uint64_t) v29 - (uint64_t) v770);

        ;
        int64_t v772 = v771 < v768 ? v771 : v768;

        ;
        if (v772 > v35) {

          ;
          int64_t v773 = (int64_t) ((uint64_t) v528 * (uint64_t) v29);

          ;
          int32_t v774 = (v7)[(int64_t) ((uint64_t) v773 + (uint64_t) v540)];

          ;
          int64_t v775 = (int64_t) v774;

          ;
          int64_t v776 = v775 < v35 ? v35 : v775;

          ;
          Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v777 = Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v772);

          ;
          uint64_t v778 = (uint64_t) v21;
          TASSIGN(v777, v778);

          ;
          int64_t v779 = v776 < v35 ? v35 : v776;

          ;
          const int64_t v780 = 0;

          ;
          __gm__ bfloat16_t* v781 = PTOAS__GLOBAL_TENSOR_DATA(v89);

          ;
          const int64_t v782 = 1;

          ;
          const int64_t v783 = 1;

          ;
          const int64_t v784 = 1;

          ;
          int64_t v785 = v772 * v26;

          ;
          int64_t v786 = v784 * v785;

          ;
          pto::Shape<1, 1, 1, -1, 512> v787 = pto::Shape<1, 1, 1, -1, 512>(v782, v783, v784, v772, v26);

          ;
          pto::Stride<-1, -1, -1, -1, -1> v788 = pto::Stride<-1, -1, -1, -1, -1>(v783 * v786, v786, v785, v26, v25);

          ;
          GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v789 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v781 + (v780 + v779 * v26 + v35 * v25), v787, v788);
          TLOAD(v777, v789);
        };

        ;
        if (v771 < v768) {

          ;
          int64_t v790 = (int64_t) ((uint64_t) v540 + (uint64_t) v771);

          ;
          int64_t v791 = (int64_t) ((uint64_t) v528 * (uint64_t) v29);

          ;
          int32_t v792 = (v7)[(int64_t) ((uint64_t) v791 + (uint64_t) v790)];

          ;
          int64_t v793 = (int64_t) v792;

          ;
          int64_t v794 = v793 < v35 ? v35 : v793;

          ;
          int64_t v795 = (int64_t) ((uint64_t) v768 - (uint64_t) v771);

          ;
          int64_t v796 = (int64_t) ((uint64_t) v771 * (uint64_t) v19);

          ;
          int64_t v797 = (int64_t) ((uint64_t) v796 + (uint64_t) v21);

          ;
          Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v798 = Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v795);

          ;
          uint64_t v799 = (uint64_t) v797;
          TASSIGN(v798, v799);

          ;
          int64_t v800 = v794 < v35 ? v35 : v794;

          ;
          const int64_t v801 = 0;

          ;
          __gm__ bfloat16_t* v802 = PTOAS__GLOBAL_TENSOR_DATA(v89);

          ;
          const int64_t v803 = 1;

          ;
          const int64_t v804 = 1;

          ;
          const int64_t v805 = 1;

          ;
          int64_t v806 = v795 * v26;

          ;
          int64_t v807 = v805 * v806;

          ;
          pto::Shape<1, 1, 1, -1, 512> v808 = pto::Shape<1, 1, 1, -1, 512>(v803, v804, v805, v795, v26);

          ;
          pto::Stride<-1, -1, -1, -1, -1> v809 = pto::Stride<-1, -1, -1, -1, -1>(v804 * v807, v807, v806, v26, v25);

          ;
          GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v810 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v802 + (v801 + v800 * v26 + v35 * v25), v808, v809);
          TLOAD(v798, v810);
        };

        ;
        int64_t v811 = (int64_t) ((uint64_t) v759 - (uint64_t) v768);

        ;
        if (v811 > v35) {

          ;
          int64_t v812 = (int64_t) ((uint64_t) v768 * (uint64_t) v19);

          ;
          int64_t v813 = (int64_t) ((uint64_t) v812 + (uint64_t) v21);

          ;
          Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v814 = Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v811);

          ;
          uint64_t v815 = (uint64_t) v813;
          TASSIGN(v814, v815);

          ;
          const int64_t v816 = 0;

          ;
          __gm__ bfloat16_t* v817 = PTOAS__GLOBAL_TENSOR_DATA(v89);

          ;
          const int64_t v818 = 1;

          ;
          const int64_t v819 = 1;

          ;
          const int64_t v820 = 1;

          ;
          int64_t v821 = v811 * v26;

          ;
          int64_t v822 = v820 * v821;

          ;
          pto::Shape<1, 1, 1, -1, 512> v823 = pto::Shape<1, 1, 1, -1, 512>(v818, v819, v820, v811, v26);

          ;
          pto::Stride<-1, -1, -1, -1, -1> v824 = pto::Stride<-1, -1, -1, -1, -1>(v819 * v822, v822, v821, v26, v25);

          ;
          GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v825 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v817 + (v816 + v35 * v26 + v35 * v25), v823, v824);
          TLOAD(v814, v825);
        };
      };
      for (int64_t v826 = v759; v826 < v28; v826 += v25) {

        ;
        int64_t v827 = (int64_t) ((uint64_t) v540 + (uint64_t) v826);

        ;
        int64_t v828 = (int64_t) ((uint64_t) v827 - (uint64_t) v29);

        ;
        if (v828 < v26) {

          ;
          int64_t v829 = (int64_t) ((uint64_t) v528 * (uint64_t) v26);

          ;
          int32_t v830 = (v9)[(int64_t) ((uint64_t) v829 + (uint64_t) v828)];

          ;
          int64_t v831 = (int64_t) v830;

          ;
          if (v831 >= v35) {

            ;
            const int64_t v832 = 1;

            ;
            const int64_t v833 = 0;

            ;
            int64_t v834 = v831 / v28;

            ;
            bool v835 = v831 < v833;

            ;
            bool v836 = v28 < v833;

            ;
            bool v837 = v835 == v836;

            ;
            int64_t v838 = v831 % v28 != v833 && v835 != v836 ? v834 - v832 : v834;

            ;
            int64_t v839 = (int64_t) ((uint64_t) v538 * (uint64_t) v30);

            ;
            int32_t v840 = (v10)[(int64_t) ((uint64_t) v839 + (uint64_t) v838)];

            ;
            int64_t v841 = (int64_t) ((uint64_t) ((int64_t) v840) * (uint64_t) v28);

            ;
            int64_t v842 = v831 % v28;

            ;
            int64_t v843 = v842 < v35 ? (int64_t) ((uint64_t) v842 + (uint64_t) v28) : v842;

            ;
            int64_t v844 = (int64_t) ((uint64_t) v841 + (uint64_t) v843);

            ;
            int64_t v845 = (int64_t) ((uint64_t) v826 * (uint64_t) v19);

            ;
            int64_t v846 = (int64_t) ((uint64_t) v845 + (uint64_t) v21);

            ;
            Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, 1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v847;

            ;
            uint64_t v848 = (uint64_t) v846;
            TASSIGN(v847, v848);

            ;
            int64_t v849 = v844 < v35 ? v35 : v844;

            ;
            __gm__ bfloat16_t* v850 = PTOAS__GLOBAL_TENSOR_DATA(v98);

            ;
            const int64_t v851 = 0;

            ;
            const int64_t v852 = 512;

            ;
            pto::Shape<1, 1, 1, 1, 512> v853 = pto::Shape<1, 1, 1, 1, 512>();

            ;
            pto::Stride<512, 512, 512, 512, 1> v854 = pto::Stride<512, 512, 512, 512, 1>();

            ;
            GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<512, 512, 512, 512, 1>, pto::Layout::ND> v855 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<512, 512, 512, 512, 1>, pto::Layout::ND>(v850 + (v851 + v849 * v852), v853, v854);
            TLOAD(v847, v855);
          } else {

            ;
            int64_t v856 = (int64_t) ((uint64_t) v826 * (uint64_t) v19);

            ;
            int64_t v857 = (int64_t) ((uint64_t) v856 + (uint64_t) v21);

            ;
            Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, 1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v858;

            ;
            uint64_t v859 = (uint64_t) v857;
            TASSIGN(v858, v859);

            ;
            __gm__ bfloat16_t* v860 = PTOAS__GLOBAL_TENSOR_DATA(v89);

            ;
            pto::Shape<1, 1, 1, 1, 512> v861 = pto::Shape<1, 1, 1, 1, 512>();

            ;
            pto::Stride<512, 512, 512, 512, 1> v862 = pto::Stride<512, 512, 512, 512, 1>();

            ;
            GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<512, 512, 512, 512, 1>, pto::Layout::ND> v863 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<512, 512, 512, 512, 1>, pto::Layout::ND>(v860, v861, v862);
            TLOAD(v858, v863);
          };
        } else {

          ;
          int64_t v864 = (int64_t) ((uint64_t) v826 * (uint64_t) v19);

          ;
          int64_t v865 = (int64_t) ((uint64_t) v864 + (uint64_t) v21);

          ;
          Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, 1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v866;

          ;
          uint64_t v867 = (uint64_t) v865;
          TASSIGN(v866, v867);

          ;
          __gm__ bfloat16_t* v868 = PTOAS__GLOBAL_TENSOR_DATA(v89);

          ;
          pto::Shape<1, 1, 1, 1, 512> v869 = pto::Shape<1, 1, 1, 1, 512>();

          ;
          pto::Stride<512, 512, 512, 512, 1> v870 = pto::Stride<512, 512, 512, 512, 1>();

          ;
          GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<512, 512, 512, 512, 1>, pto::Layout::ND> v871 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<512, 512, 512, 512, 1>, pto::Layout::ND>(v868, v869, v870);
          TLOAD(v866, v871);
        };
      };

      ;
      int64_t v872 = (int64_t) ((uint64_t) v528 * (uint64_t) v50);

      ;
      int64_t v873 = (int64_t) ((uint64_t) v872 + (uint64_t) v14);

      ;
      Tile<TileType::Mat, bfloat16_t, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v874 = Tile<TileType::Mat, bfloat16_t, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v48, v26);

      ;
      uint64_t v875 = (uint64_t) v22;
      TASSIGN(v874, v875);

      ;
      int64_t v876 = v873 < v35 ? v35 : v873;

      ;
      __gm__ bfloat16_t* v877 = PTOAS__GLOBAL_TENSOR_DATA(v106);

      ;
      const int64_t v878 = 0;

      ;
      const int64_t v879 = 512;

      ;
      pto::Shape<1, 1, 1, 8, 512> v880 = pto::Shape<1, 1, 1, 8, 512>();

      ;
      pto::Stride<4096, 4096, 4096, 512, 1> v881 = pto::Stride<4096, 4096, 4096, 512, 1>();

      ;
      GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 8, 512>, pto::Stride<4096, 4096, 4096, 512, 1>, pto::Layout::ND> v882 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 8, 512>, pto::Stride<4096, 4096, 4096, 512, 1>, pto::Layout::ND>(v877 + (v878 + v876 * v879), v880, v881);
      TLOAD(v874, v882);
      set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

      ;
      Tile<TileType::Mat, bfloat16_t, 512, 32, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v883 = Tile<TileType::Mat, bfloat16_t, 512, 32, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v26, v28);

      ;
      uint64_t v884 = (uint64_t) v21;
      TASSIGN(v883, v884);

      ;
      Tile<TileType::Left, bfloat16_t, 16, 512, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v885 = Tile<TileType::Left, bfloat16_t, 16, 512, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v48, v26);

      ;
      uint64_t v886 = (uint64_t) v23;
      TASSIGN(v885, v886);
      wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
      wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
      TMOV(v885, v874);

      ;
      Tile<TileType::Right, bfloat16_t, 512, 32, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v887 = Tile<TileType::Right, bfloat16_t, 512, 32, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v26, v28);

      ;
      uint64_t v888 = (uint64_t) v23;
      TASSIGN(v887, v888);
      TMOV(v887, v883);
      set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

      ;
      Tile<TileType::Acc, float, 16, 32, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Normal> v889 = Tile<TileType::Acc, float, 16, 32, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Normal>(v48, v28);

      ;
      uint64_t v890 = (uint64_t) v23;
      TASSIGN(v889, v890);
      wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
      wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
      TMATMUL(v889, v885, v887);
      set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
      wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
      TPUSH<TPipe<0, Direction::DIR_BOTH, 2048, 2, 2, true>, Tile<TileType::Acc, float, 16, 32, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Normal>, TileSplitAxis::TILE_NO_SPLIT>(v119, v889);
      set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);

      ;
      const int32_t v891 = 16;

      ;
      const int32_t v892 = 32;

      ;
      Tile<TileType::Mat, bfloat16_t, 16, 32, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v893 = Tile<TileType::Mat, bfloat16_t, 16, 32, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v891, v892);
      v893.SetValidShape(v48, v28);
      TPOP<TPipe<0, Direction::DIR_BOTH, 2048, 2, 2, true>, Tile<TileType::Mat, bfloat16_t, 16, 32, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>, TileSplitAxis::TILE_NO_SPLIT>(v119, v893);
      set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);

      ;
      Tile<TileType::Left, bfloat16_t, 16, 32, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v894 = Tile<TileType::Left, bfloat16_t, 16, 32, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v48, v28);

      ;
      uint64_t v895 = (uint64_t) v23;
      TASSIGN(v894, v895);
      wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
      wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
      TMOV(v894, v893);
      TFREE<TPipe<0, Direction::DIR_BOTH, 2048, 2, 2, true>, TileSplitAxis::TILE_NO_SPLIT>(v119);

      ;
      Tile<TileType::Right, bfloat16_t, 32, 512, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v896 = Tile<TileType::Right, bfloat16_t, 32, 512, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v28, v26);

      ;
      uint64_t v897 = (uint64_t) v23;
      TASSIGN(v896, v897);
      TMOV(v896, v107);
      set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
      set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);

      ;
      Tile<TileType::Acc, float, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Normal> v898 = Tile<TileType::Acc, float, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Normal>(v48, v26);

      ;
      uint64_t v899 = (uint64_t) v23;
      TASSIGN(v898, v899);
      wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
      wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
      TMATMUL(v898, v894, v896);
      set_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);

      ;
      int64_t v900 = (int64_t) ((uint64_t) v531 * (uint64_t) v49);

      ;
      int64_t v901 = (int64_t) ((uint64_t) v539 + (uint64_t) v900);

      ;
      int64_t v902 = v901 < v35 ? v35 : v901;

      ;
      __gm__ float* v903 = PTOAS__GLOBAL_TENSOR_DATA(v80);

      ;
      const int64_t v904 = 0;

      ;
      const int64_t v905 = 512;

      ;
      pto::Shape<1, 1, 1, 8, 512> v906 = pto::Shape<1, 1, 1, 8, 512>();

      ;
      pto::Stride<4096, 4096, 4096, 512, 1> v907 = pto::Stride<4096, 4096, 4096, 512, 1>();

      ;
      GlobalTensor<float, pto::Shape<1, 1, 1, 8, 512>, pto::Stride<4096, 4096, 4096, 512, 1>, pto::Layout::ND> v908 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 512>, pto::Stride<4096, 4096, 4096, 512, 1>, pto::Layout::ND>(v903 + (v904 + v902 * v905), v906, v907);
      wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
      TSTORE(v908, v898);
      set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    };
  }
  wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
  #endif // __DAV_CUBE__

  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}

static __aicore__ void qk_pv_1_aiv(__gm__ float* v1, __gm__ float* v2, __gm__ float* v3, __gm__ int32_t* v4, __gm__ float* v5, __gm__ int32_t* v6, __gm__ int32_t* v7, __gm__ bfloat16_t* v8, __gm__ int32_t* v9, __gm__ int32_t* v10, __gm__ bfloat16_t* v11, __gm__ bfloat16_t* v12, __gm__ float* v13, int64_t v14, int64_t v15, int64_t v16, int32_t v17, int32_t v18, int32_t v19) {
  using T = float;

  #if defined(__DAV_VEC__)
  set_mask_norm();
  set_vector_mask(-1, -1);
  const bool v20 = false;

  const int64_t v21 = 4096;

  const int64_t v22 = 6400;

  const int64_t v23 = 4224;

  const int64_t v24 = 6272;

  const int64_t v25 = 6336;

  const int64_t v26 = 1920;

  const int64_t v27 = 1;

  const int64_t v28 = 512;

  const int64_t v29 = 6;

  const int64_t v30 = 32;

  const int64_t v31 = 640;

  const int64_t v32 = 128;

  const int64_t v33 = 8192;

  const int64_t v34 = 0;

  const int64_t v35 = 23;

  const int64_t v36 = 24;

  const int64_t v37 = 5;

  const int64_t v38 = 33;

  const int64_t v39 = 65;

  const int64_t v40 = 97;

  const int64_t v41 = 129;

  const int64_t v42 = 161;

  const int64_t v43 = 120;

  const int32_t v44 = 0;

  const int64_t v45 = 20;

  const int64_t v46 = -1;

  const int64_t v47 = 2;

  const int64_t v48 = 3;

  const int64_t v49 = 4;

  const int64_t v50 = 8;

  const int64_t v51 = 16;

  const int64_t v52 = 64;

  const int64_t v53 = 7;

  const int64_t v54 = 256;

  const int64_t v55 = 9;

  const int64_t v56 = 1024;

  const int64_t v57 = 10;

  const int64_t v58 = 2048;

  const int64_t v59 = 11;

  const int64_t v60 = 4096;

  const int64_t v61 = 12;

  const int64_t v62 = 13;

  const int64_t v63 = 16384;

  const int64_t v64 = 14;

  const int64_t v65 = 32768;

  const int64_t v66 = 15;

  const int64_t v67 = 65536;

  const int64_t v68 = 131072;

  const int64_t v69 = 17;

  const int64_t v70 = 262144;

  const int64_t v71 = 18;

  const int64_t v72 = 524288;

  const int64_t v73 = 19;

  const int64_t v74 = 320;

  const float v75 = 0.0441941731f;

  const float v76 = 0.0f;

  const float v77 = -3.00000001E+38f;

  const int64_t v78 = 1;

  const int64_t v79 = 1;

  const int64_t v80 = 1;

  int64_t v81 = v26 * v27;

  int64_t v82 = v80 * v81;

  pto::Shape<1, 1, 1, -1, -1> v83 = pto::Shape<1, 1, 1, -1, -1>(v78, v79, v80, v26, v27);

  pto::Stride<-1, -1, -1, -1, -1> v84 = pto::Stride<-1, -1, -1, -1, -1>(v79 * v82, v82, v81, v27, v26);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::DN> v85 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::DN>(v1, v83, v84);

  const int64_t v86 = 1;

  const int64_t v87 = 1;

  const int64_t v88 = 1;

  int64_t v89 = v26 * v27;

  int64_t v90 = v88 * v89;

  pto::Shape<1, 1, 1, -1, -1> v91 = pto::Shape<1, 1, 1, -1, -1>(v86, v87, v88, v26, v27);

  pto::Stride<-1, -1, -1, -1, -1> v92 = pto::Stride<-1, -1, -1, -1, -1>(v87 * v90, v90, v89, v27, v26);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::DN> v93 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::DN>(v2, v91, v92);

  const int64_t v94 = 1;

  const int64_t v95 = 1;

  const int64_t v96 = 1;

  int64_t v97 = v26 * v28;

  int64_t v98 = v96 * v97;

  pto::Shape<1, 1, 1, -1, -1> v99 = pto::Shape<1, 1, 1, -1, -1>(v94, v95, v96, v26, v28);

  pto::Stride<-1, -1, -1, -1, -1> v100 = pto::Stride<-1, -1, -1, -1, -1>(v95 * v98, v98, v97, v28, v27);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v101 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v3, v99, v100);

  const int64_t v102 = 1;

  const int64_t v103 = 1;

  const int64_t v104 = 1;

  int64_t v105 = v29 * v31;

  int64_t v106 = v104 * v105;

  pto::Shape<1, 1, 1, -1, -1> v107 = pto::Shape<1, 1, 1, -1, -1>(v102, v103, v104, v29, v31);

  pto::Stride<-1, -1, -1, -1, -1> v108 = pto::Stride<-1, -1, -1, -1, -1>(v103 * v106, v106, v105, v31, v27);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v109 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v5, v107, v108);
  auto v110 = TPipe<0, Direction::DIR_BOTH, 2048, 2, 2, true>(v13, v44, v44);

  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
  if ((int64_t) v19 == v34) {

    ;
    int64_t v111 = (int64_t) v17;

    ;
    int64_t v112 = (int64_t) ((uint64_t) v35 - (uint64_t) v111);

    ;
    const int64_t v113 = 1;

    ;
    const int64_t v114 = 0;

    ;
    int64_t v115 = v112 / v36;

    ;
    bool v116 = v112 < v114;

    ;
    bool v117 = v36 < v114;

    ;
    bool v118 = v116 == v117;

    ;
    int64_t v119 = v112 % v36 != v114 && v116 != v117 ? v115 - v113 : v115;

    ;
    for (int64_t v120 = v34; v120 < 5; v120 += v27) {
      const int64_t v122 = v111 + v120 * 12;
      int64_t v134 = cohort_csa_item(v4, cohort_lo, v122);

      ;
      const int64_t v512 = 1;

      ;
      const int64_t v513 = 0;

      ;
      int64_t v514 = v134 / v45;

      ;
      int64_t v515 = v134 % v45;

      ;
      bool v516 = v134 < v513;

      ;
      bool v517 = v45 < v513;

      ;
      bool v518 = v516 == v517;

      ;
      int64_t v519 = v515 != v513 && v516 != v517 ? v514 - v512 : v514;

      ;
      int64_t v520 = (int64_t) ((uint64_t) v519 * (uint64_t) v45);

      ;
      uint64_t v521 = (uint64_t) v134;

      ;
      int64_t v522 = (int64_t) (v521 - (uint64_t) v520);

      ;
      int64_t v523 = (int64_t) ((uint64_t) v519 * (uint64_t) v74);

      ;
      int64_t v524 = (int64_t) ((uint64_t) v522 * (uint64_t) v30);

      ;
      Tile<TileType::Vec, float, 1, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v525 = Tile<TileType::Vec, float, 1, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v30);

      ;
      uint64_t v526 = (uint64_t) v21;
      TASSIGN(v525, v526);

      ;
      int64_t v527 = v519 < v34 ? v34 : v519;

      ;
      int64_t v528 = v524 < v34 ? v34 : v524;

      ;
      __gm__ float* v529 = PTOAS__GLOBAL_TENSOR_DATA(v109);

      ;
      const int64_t v530 = 0;

      ;
      const int64_t v531 = 640;

      ;
      pto::Shape<1, 1, 1, 1, 32> v532 = pto::Shape<1, 1, 1, 1, 32>();

      ;
      pto::Stride<640, 640, 640, 640, 1> v533 = pto::Stride<640, 640, 640, 640, 1>();

      ;
      GlobalTensor<float, pto::Shape<1, 1, 1, 1, 32>, pto::Stride<640, 640, 640, 640, 1>, pto::Layout::ND> v534 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 32>, pto::Stride<640, 640, 640, 640, 1>, pto::Layout::ND>(v529 + (v530 + v527 * v531 + v528), v532, v533);
      wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
      TLOAD(v525, v534);

      ;
      int32_t v535 = (v4)[(int64_t) ((uint64_t) v519 * (uint64_t) v30)];

      ;

      ;
      int32_t v536;
      if (v522 == v34) {

        ;
        int64_t v537 = (int64_t) v535 % v47;

        ;
        int64_t v538 = v537 < v34 ? (int64_t) ((uint64_t) v537 + (uint64_t) v47) : v537;

        ;
        v536 = (int32_t) v538;
      } else {
        v536 = v44;
      };

      ;

      ;
      int32_t v539;
      if (v522 == v27) {

        ;
        int64_t v540 = (int64_t) v535;

        ;
        const int64_t v541 = 1;

        ;
        const int64_t v542 = 0;

        ;
        int64_t v543 = v540 / v47;

        ;
        bool v544 = v540 < v542;

        ;
        bool v545 = v47 < v542;

        ;
        bool v546 = v544 == v545;

        ;
        int64_t v547 = v540 % v47 != v542 && v544 != v545 ? v543 - v541 : v543;

        ;
        int64_t v548 = v547 % v47;

        ;
        int64_t v549 = v548 < v34 ? (int64_t) ((uint64_t) v548 + (uint64_t) v47) : v548;

        ;
        v539 = (int32_t) v549;
      } else {
        v539 = v536;
      };

      ;

      ;
      int32_t v550;
      if (v522 == v47) {

        ;
        int64_t v551 = (int64_t) v535;

        ;
        const int64_t v552 = 1;

        ;
        const int64_t v553 = 0;

        ;
        int64_t v554 = v551 / v49;

        ;
        bool v555 = v551 < v553;

        ;
        bool v556 = v49 < v553;

        ;
        bool v557 = v555 == v556;

        ;
        int64_t v558 = v551 % v49 != v553 && v555 != v556 ? v554 - v552 : v554;

        ;
        int64_t v559 = v558 % v47;

        ;
        int64_t v560 = v559 < v34 ? (int64_t) ((uint64_t) v559 + (uint64_t) v47) : v559;

        ;
        v550 = (int32_t) v560;
      } else {
        v550 = v539;
      };

      ;

      ;
      int32_t v561;
      if (v522 == v48) {

        ;
        int64_t v562 = (int64_t) v535;

        ;
        const int64_t v563 = 1;

        ;
        const int64_t v564 = 0;

        ;
        int64_t v565 = v562 / v50;

        ;
        bool v566 = v562 < v564;

        ;
        bool v567 = v50 < v564;

        ;
        bool v568 = v566 == v567;

        ;
        int64_t v569 = v562 % v50 != v564 && v566 != v567 ? v565 - v563 : v565;

        ;
        int64_t v570 = v569 % v47;

        ;
        int64_t v571 = v570 < v34 ? (int64_t) ((uint64_t) v570 + (uint64_t) v47) : v570;

        ;
        v561 = (int32_t) v571;
      } else {
        v561 = v550;
      };

      ;

      ;
      int32_t v572;
      if (v522 == v49) {

        ;
        int64_t v573 = (int64_t) v535;

        ;
        const int64_t v574 = 1;

        ;
        const int64_t v575 = 0;

        ;
        int64_t v576 = v573 / v51;

        ;
        bool v577 = v573 < v575;

        ;
        bool v578 = v51 < v575;

        ;
        bool v579 = v577 == v578;

        ;
        int64_t v580 = v573 % v51 != v575 && v577 != v578 ? v576 - v574 : v576;

        ;
        int64_t v581 = v580 % v47;

        ;
        int64_t v582 = v581 < v34 ? (int64_t) ((uint64_t) v581 + (uint64_t) v47) : v581;

        ;
        v572 = (int32_t) v582;
      } else {
        v572 = v561;
      };

      ;

      ;
      int32_t v583;
      if (v522 == v37) {

        ;
        int64_t v584 = (int64_t) v535;

        ;
        const int64_t v585 = 1;

        ;
        const int64_t v586 = 0;

        ;
        int64_t v587 = v584 / v30;

        ;
        bool v588 = v584 < v586;

        ;
        bool v589 = v30 < v586;

        ;
        bool v590 = v588 == v589;

        ;
        int64_t v591 = v584 % v30 != v586 && v588 != v589 ? v587 - v585 : v587;

        ;
        int64_t v592 = v591 % v47;

        ;
        int64_t v593 = v592 < v34 ? (int64_t) ((uint64_t) v592 + (uint64_t) v47) : v592;

        ;
        v583 = (int32_t) v593;
      } else {
        v583 = v572;
      };

      ;

      ;
      int32_t v594;
      if (v522 == v29) {

        ;
        int64_t v595 = (int64_t) v535;

        ;
        const int64_t v596 = 1;

        ;
        const int64_t v597 = 0;

        ;
        int64_t v598 = v595 / v52;

        ;
        bool v599 = v595 < v597;

        ;
        bool v600 = v52 < v597;

        ;
        bool v601 = v599 == v600;

        ;
        int64_t v602 = v595 % v52 != v597 && v599 != v600 ? v598 - v596 : v598;

        ;
        int64_t v603 = v602 % v47;

        ;
        int64_t v604 = v603 < v34 ? (int64_t) ((uint64_t) v603 + (uint64_t) v47) : v603;

        ;
        v594 = (int32_t) v604;
      } else {
        v594 = v583;
      };

      ;

      ;
      int32_t v605;
      if (v522 == v53) {

        ;
        int64_t v606 = (int64_t) v535;

        ;
        const int64_t v607 = 1;

        ;
        const int64_t v608 = 0;

        ;
        int64_t v609 = v606 / v32;

        ;
        bool v610 = v606 < v608;

        ;
        bool v611 = v32 < v608;

        ;
        bool v612 = v610 == v611;

        ;
        int64_t v613 = v606 % v32 != v608 && v610 != v611 ? v609 - v607 : v609;

        ;
        int64_t v614 = v613 % v47;

        ;
        int64_t v615 = v614 < v34 ? (int64_t) ((uint64_t) v614 + (uint64_t) v47) : v614;

        ;
        v605 = (int32_t) v615;
      } else {
        v605 = v594;
      };

      ;

      ;
      int32_t v616;
      if (v522 == v50) {

        ;
        int64_t v617 = (int64_t) v535;

        ;
        const int64_t v618 = 1;

        ;
        const int64_t v619 = 0;

        ;
        int64_t v620 = v617 / v54;

        ;
        bool v621 = v617 < v619;

        ;
        bool v622 = v54 < v619;

        ;
        bool v623 = v621 == v622;

        ;
        int64_t v624 = v617 % v54 != v619 && v621 != v622 ? v620 - v618 : v620;

        ;
        int64_t v625 = v624 % v47;

        ;
        int64_t v626 = v625 < v34 ? (int64_t) ((uint64_t) v625 + (uint64_t) v47) : v625;

        ;
        v616 = (int32_t) v626;
      } else {
        v616 = v605;
      };

      ;

      ;
      int32_t v627;
      if (v522 == v55) {

        ;
        int64_t v628 = (int64_t) v535;

        ;
        const int64_t v629 = 1;

        ;
        const int64_t v630 = 0;

        ;
        int64_t v631 = v628 / v28;

        ;
        bool v632 = v628 < v630;

        ;
        bool v633 = v28 < v630;

        ;
        bool v634 = v632 == v633;

        ;
        int64_t v635 = v628 % v28 != v630 && v632 != v633 ? v631 - v629 : v631;

        ;
        int64_t v636 = v635 % v47;

        ;
        int64_t v637 = v636 < v34 ? (int64_t) ((uint64_t) v636 + (uint64_t) v47) : v636;

        ;
        v627 = (int32_t) v637;
      } else {
        v627 = v616;
      };

      ;

      ;
      int32_t v638;
      if (v522 == v57) {

        ;
        int64_t v639 = (int64_t) v535;

        ;
        const int64_t v640 = 1;

        ;
        const int64_t v641 = 0;

        ;
        int64_t v642 = v639 / v56;

        ;
        bool v643 = v639 < v641;

        ;
        bool v644 = v56 < v641;

        ;
        bool v645 = v643 == v644;

        ;
        int64_t v646 = v639 % v56 != v641 && v643 != v644 ? v642 - v640 : v642;

        ;
        int64_t v647 = v646 % v47;

        ;
        int64_t v648 = v647 < v34 ? (int64_t) ((uint64_t) v647 + (uint64_t) v47) : v647;

        ;
        v638 = (int32_t) v648;
      } else {
        v638 = v627;
      };

      ;

      ;
      int32_t v649;
      if (v522 == v59) {

        ;
        int64_t v650 = (int64_t) v535;

        ;
        const int64_t v651 = 1;

        ;
        const int64_t v652 = 0;

        ;
        int64_t v653 = v650 / v58;

        ;
        bool v654 = v650 < v652;

        ;
        bool v655 = v58 < v652;

        ;
        bool v656 = v654 == v655;

        ;
        int64_t v657 = v650 % v58 != v652 && v654 != v655 ? v653 - v651 : v653;

        ;
        int64_t v658 = v657 % v47;

        ;
        int64_t v659 = v658 < v34 ? (int64_t) ((uint64_t) v658 + (uint64_t) v47) : v658;

        ;
        v649 = (int32_t) v659;
      } else {
        v649 = v638;
      };

      ;

      ;
      int32_t v660;
      if (v522 == v61) {

        ;
        int64_t v661 = (int64_t) v535;

        ;
        const int64_t v662 = 1;

        ;
        const int64_t v663 = 0;

        ;
        int64_t v664 = v661 / v60;

        ;
        bool v665 = v661 < v663;

        ;
        bool v666 = v60 < v663;

        ;
        bool v667 = v665 == v666;

        ;
        int64_t v668 = v661 % v60 != v663 && v665 != v666 ? v664 - v662 : v664;

        ;
        int64_t v669 = v668 % v47;

        ;
        int64_t v670 = v669 < v34 ? (int64_t) ((uint64_t) v669 + (uint64_t) v47) : v669;

        ;
        v660 = (int32_t) v670;
      } else {
        v660 = v649;
      };

      ;

      ;
      int32_t v671;
      if (v522 == v62) {

        ;
        int64_t v672 = (int64_t) v535;

        ;
        const int64_t v673 = 1;

        ;
        const int64_t v674 = 0;

        ;
        int64_t v675 = v672 / v33;

        ;
        bool v676 = v672 < v674;

        ;
        bool v677 = v33 < v674;

        ;
        bool v678 = v676 == v677;

        ;
        int64_t v679 = v672 % v33 != v674 && v676 != v677 ? v675 - v673 : v675;

        ;
        int64_t v680 = v679 % v47;

        ;
        int64_t v681 = v680 < v34 ? (int64_t) ((uint64_t) v680 + (uint64_t) v47) : v680;

        ;
        v671 = (int32_t) v681;
      } else {
        v671 = v660;
      };

      ;

      ;
      int32_t v682;
      if (v522 == v64) {

        ;
        int64_t v683 = (int64_t) v535;

        ;
        const int64_t v684 = 1;

        ;
        const int64_t v685 = 0;

        ;
        int64_t v686 = v683 / v63;

        ;
        bool v687 = v683 < v685;

        ;
        bool v688 = v63 < v685;

        ;
        bool v689 = v687 == v688;

        ;
        int64_t v690 = v683 % v63 != v685 && v687 != v688 ? v686 - v684 : v686;

        ;
        int64_t v691 = v690 % v47;

        ;
        int64_t v692 = v691 < v34 ? (int64_t) ((uint64_t) v691 + (uint64_t) v47) : v691;

        ;
        v682 = (int32_t) v692;
      } else {
        v682 = v671;
      };

      ;

      ;
      int32_t v693;
      if (v522 == v66) {

        ;
        int64_t v694 = (int64_t) v535;

        ;
        const int64_t v695 = 1;

        ;
        const int64_t v696 = 0;

        ;
        int64_t v697 = v694 / v65;

        ;
        bool v698 = v694 < v696;

        ;
        bool v699 = v65 < v696;

        ;
        bool v700 = v698 == v699;

        ;
        int64_t v701 = v694 % v65 != v696 && v698 != v699 ? v697 - v695 : v697;

        ;
        int64_t v702 = v701 % v47;

        ;
        int64_t v703 = v702 < v34 ? (int64_t) ((uint64_t) v702 + (uint64_t) v47) : v702;

        ;
        v693 = (int32_t) v703;
      } else {
        v693 = v682;
      };

      ;

      ;
      int32_t v704;
      if (v522 == v51) {

        ;
        int64_t v705 = (int64_t) v535;

        ;
        const int64_t v706 = 1;

        ;
        const int64_t v707 = 0;

        ;
        int64_t v708 = v705 / v67;

        ;
        bool v709 = v705 < v707;

        ;
        bool v710 = v67 < v707;

        ;
        bool v711 = v709 == v710;

        ;
        int64_t v712 = v705 % v67 != v707 && v709 != v710 ? v708 - v706 : v708;

        ;
        int64_t v713 = v712 % v47;

        ;
        int64_t v714 = v713 < v34 ? (int64_t) ((uint64_t) v713 + (uint64_t) v47) : v713;

        ;
        v704 = (int32_t) v714;
      } else {
        v704 = v693;
      };

      ;

      ;
      int32_t v715;
      if (v522 == v69) {

        ;
        int64_t v716 = (int64_t) v535;

        ;
        const int64_t v717 = 1;

        ;
        const int64_t v718 = 0;

        ;
        int64_t v719 = v716 / v68;

        ;
        bool v720 = v716 < v718;

        ;
        bool v721 = v68 < v718;

        ;
        bool v722 = v720 == v721;

        ;
        int64_t v723 = v716 % v68 != v718 && v720 != v721 ? v719 - v717 : v719;

        ;
        int64_t v724 = v723 % v47;

        ;
        int64_t v725 = v724 < v34 ? (int64_t) ((uint64_t) v724 + (uint64_t) v47) : v724;

        ;
        v715 = (int32_t) v725;
      } else {
        v715 = v704;
      };

      ;

      ;
      int32_t v726;
      if (v522 == v71) {

        ;
        int64_t v727 = (int64_t) v535;

        ;
        const int64_t v728 = 1;

        ;
        const int64_t v729 = 0;

        ;
        int64_t v730 = v727 / v70;

        ;
        bool v731 = v727 < v729;

        ;
        bool v732 = v70 < v729;

        ;
        bool v733 = v731 == v732;

        ;
        int64_t v734 = v727 % v70 != v729 && v731 != v732 ? v730 - v728 : v730;

        ;
        int64_t v735 = v734 % v47;

        ;
        int64_t v736 = v735 < v34 ? (int64_t) ((uint64_t) v735 + (uint64_t) v47) : v735;

        ;
        v726 = (int32_t) v736;
      } else {
        v726 = v715;
      };

      ;

      ;
      int32_t v737;
      if (v522 == v73) {

        ;
        int64_t v738 = (int64_t) v535;

        ;
        const int64_t v739 = 1;

        ;
        const int64_t v740 = 0;

        ;
        int64_t v741 = v738 / v72;

        ;
        bool v742 = v738 < v740;

        ;
        bool v743 = v72 < v740;

        ;
        bool v744 = v742 == v743;

        ;
        int64_t v745 = v738 % v72 != v740 && v742 != v743 ? v741 - v739 : v741;

        ;
        int64_t v746 = v745 % v47;

        ;
        int64_t v747 = v746 < v34 ? (int64_t) ((uint64_t) v746 + (uint64_t) v47) : v746;

        ;
        v737 = (int32_t) v747;
      } else {
        v737 = v726;
      };

      ;
      int64_t v748 = (int64_t) v737;

      ;
      wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
      if (v748 > v34) {

        ;
        const int32_t v749 = 16;

        ;
        const int32_t v750 = 32;

        ;
        Tile<TileType::Vec, float, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v751 = Tile<TileType::Vec, float, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v749, v750);
        v751.SetValidShape(v51, v30);
        TPOP<TPipe<0, Direction::DIR_BOTH, 2048, 2, 2, true>, Tile<TileType::Vec, float, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, TileSplitAxis::TILE_NO_SPLIT>(v110, v751);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        ;
        Tile<TileType::Vec, float, 16, 32, BLayout::RowMajor, 8, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v752;
        TRESHAPE(v752, v751);

        ;
        Tile<TileType::Vec, float, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v753 = Tile<TileType::Vec, float, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v50, v30);

        ;
        uint64_t v754 = (uint64_t) v22;
        TASSIGN(v753, v754);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        TMULS(v753, v752, v75);
        TFREE<TPipe<0, Direction::DIR_BOTH, 2048, 2, 2, true>, TileSplitAxis::TILE_NO_SPLIT>(v110);

        ;
        Tile<TileType::Vec, float, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v755 = Tile<TileType::Vec, float, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v50, v30);

        ;
        uint64_t v756 = (uint64_t) v23;
        TASSIGN(v755, v756);
        pipe_barrier(PIPE_V);
        TCOLEXPANDADD(v755, v753, v525);

        ;
        Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v757 = Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v51, v32);

        ;
        uint64_t v758 = (uint64_t) v22;
        TASSIGN(v757, v758);

        ;
        Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v759 = Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v50, v27);

        ;
        uint64_t v760 = (uint64_t) v24;
        TASSIGN(v759, v760);
        pipe_barrier(PIPE_V);
        TROWMAX(v759, v755, v757);

        ;
        Tile<TileType::Vec, float, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v761 = Tile<TileType::Vec, float, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v50, v30);

        ;
        uint64_t v762 = (uint64_t) v22;
        TASSIGN(v761, v762);
        pipe_barrier(PIPE_V);
        TROWEXPANDSUB(v761, v755, v759);

        ;
        Tile<TileType::Vec, float, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v763 = Tile<TileType::Vec, float, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v50, v30);

        ;
        uint64_t v764 = (uint64_t) v23;
        TASSIGN(v763, v764);
        pipe_barrier(PIPE_V);
        TEXP(v763, v761);

        ;
        Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v765 = Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v51, v32);

        ;
        uint64_t v766 = (uint64_t) v22;
        TASSIGN(v765, v766);

        ;
        Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v767 = Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v50, v27);

        ;
        uint64_t v768 = (uint64_t) v25;
        TASSIGN(v767, v768);
        pipe_barrier(PIPE_V);
        TROWSUM(v767, v763, v765);

        ;
        Tile<TileType::Vec, bfloat16_t, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v769 = Tile<TileType::Vec, bfloat16_t, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v50, v30);

        ;
        uint64_t v770 = (uint64_t) v22;
        TASSIGN(v769, v770);
        pipe_barrier(PIPE_V);
        RoundMode v771 = RoundMode::CAST_RINT;
        SaturationMode v772 = SaturationMode::OFF;
        TCVT(v769, v763, v771, v772);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        TPUSH<TPipe<0, Direction::DIR_BOTH, 2048, 2, 2, true>, Tile<TileType::Vec, bfloat16_t, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, TileSplitAxis::TILE_NO_SPLIT>(v110, v769);

        ;
        int64_t v773 = (int64_t) ((uint64_t) v522 * (uint64_t) v51);

        ;
        int64_t v774 = (int64_t) ((uint64_t) v523 + (uint64_t) v773);

        ;
        int64_t v775 = v774 < v34 ? v34 : v774;

        ;
        __gm__ float* v776 = PTOAS__GLOBAL_TENSOR_DATA(v93);

        ;
        const int64_t v777 = 0;

        ;
        pto::Shape<1, 1, 1, 8, 1> v778 = pto::Shape<1, 1, 1, 8, 1>();

        ;
        pto::Stride<8, 8, 8, 1, 1920> v779 = pto::Stride<8, 8, 8, 1, 1920>();

        ;
        GlobalTensor<float, pto::Shape<1, 1, 1, 8, 1>, pto::Stride<8, 8, 8, 1, 1920>, pto::Layout::DN> v780 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 1>, pto::Stride<8, 8, 8, 1, 1920>, pto::Layout::DN>(v776 + (v777 + v775), v778, v779);
        TSTORE(v780, v759);

        ;
        __gm__ float* v781 = PTOAS__GLOBAL_TENSOR_DATA(v85);

        ;
        const int64_t v782 = 0;

        ;
        pto::Shape<1, 1, 1, 8, 1> v783 = pto::Shape<1, 1, 1, 8, 1>();

        ;
        pto::Stride<8, 8, 8, 1, 1920> v784 = pto::Stride<8, 8, 8, 1, 1920>();

        ;
        GlobalTensor<float, pto::Shape<1, 1, 1, 8, 1>, pto::Stride<8, 8, 8, 1, 1920>, pto::Layout::DN> v785 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 1>, pto::Stride<8, 8, 8, 1, 1920>, pto::Layout::DN>(v781 + (v782 + v775), v783, v784);
        TSTORE(v785, v767);
      } else {

        ;
        Tile<TileType::Vec, float, 16, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v786 = Tile<TileType::Vec, float, 16, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v51, v28);

        ;
        uint64_t v787 = (uint64_t) v22;
        TASSIGN(v786, v787);
        TEXPANDS(v786, v76);

        ;
        int64_t v788 = (int64_t) ((uint64_t) v522 * (uint64_t) v51);

        ;
        int64_t v789 = (int64_t) ((uint64_t) v523 + (uint64_t) v788);

        ;
        Tile<TileType::Vec, float, 1, 16, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v790 = Tile<TileType::Vec, float, 1, 16, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v51);

        ;
        uint64_t v791 = (uint64_t) v23;
        TASSIGN(v790, v791);
        TEXPANDS(v790, v77);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);

        ;
        Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v792 = Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v51, v27);

        ;
        uint64_t v793 = (uint64_t) v23;
        TASSIGN(v792, v793);

        ;
        int64_t v794 = v789 < v34 ? v34 : v789;

        ;
        __gm__ float* v795 = PTOAS__GLOBAL_TENSOR_DATA(v93);

        ;
        const int64_t v796 = 0;

        ;
        pto::Shape<1, 1, 1, 16, 1> v797 = pto::Shape<1, 1, 1, 16, 1>();

        ;
        pto::Stride<16, 16, 16, 1, 1920> v798 = pto::Stride<16, 16, 16, 1, 1920>();

        ;
        GlobalTensor<float, pto::Shape<1, 1, 1, 16, 1>, pto::Stride<16, 16, 16, 1, 1920>, pto::Layout::DN> v799 = GlobalTensor<float, pto::Shape<1, 1, 1, 16, 1>, pto::Stride<16, 16, 16, 1, 1920>, pto::Layout::DN>(v795 + (v796 + v794), v797, v798);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        pipe_barrier(PIPE_MTE3);
        TSTORE(v799, v792);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);

        ;
        Tile<TileType::Vec, float, 1, 16, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v800 = Tile<TileType::Vec, float, 1, 16, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v51);

        ;
        uint64_t v801 = (uint64_t) v23;
        TASSIGN(v800, v801);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        TEXPANDS(v800, v76);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);

        ;
        Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v802 = Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v51, v27);

        ;
        uint64_t v803 = (uint64_t) v23;
        TASSIGN(v802, v803);

        ;
        __gm__ float* v804 = PTOAS__GLOBAL_TENSOR_DATA(v85);

        ;
        const int64_t v805 = 0;

        ;
        pto::Shape<1, 1, 1, 16, 1> v806 = pto::Shape<1, 1, 1, 16, 1>();

        ;
        pto::Stride<16, 16, 16, 1, 1920> v807 = pto::Stride<16, 16, 16, 1, 1920>();

        ;
        GlobalTensor<float, pto::Shape<1, 1, 1, 16, 1>, pto::Stride<16, 16, 16, 1, 1920>, pto::Layout::DN> v808 = GlobalTensor<float, pto::Shape<1, 1, 1, 16, 1>, pto::Stride<16, 16, 16, 1, 1920>, pto::Layout::DN>(v804 + (v805 + v794), v806, v807);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        TSTORE(v808, v802);

        ;
        __gm__ float* v809 = PTOAS__GLOBAL_TENSOR_DATA(v101);

        ;
        const int64_t v810 = 0;

        ;
        const int64_t v811 = 512;

        ;
        pto::Shape<1, 1, 1, 16, 512> v812 = pto::Shape<1, 1, 1, 16, 512>();

        ;
        pto::Stride<8192, 8192, 8192, 512, 1> v813 = pto::Stride<8192, 8192, 8192, 512, 1>();

        ;
        GlobalTensor<float, pto::Shape<1, 1, 1, 16, 512>, pto::Stride<8192, 8192, 8192, 512, 1>, pto::Layout::ND> v814 = GlobalTensor<float, pto::Shape<1, 1, 1, 16, 512>, pto::Stride<8192, 8192, 8192, 512, 1>, pto::Layout::ND>(v809 + (v810 + v794 * v811), v812, v813);
        TSTORE(v814, v786);
      };
      set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
      set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    };
  } else {

    ;
    int64_t v815 = (int64_t) v17;

    ;
    int64_t v816 = (int64_t) ((uint64_t) v35 - (uint64_t) v815);

    ;
    const int64_t v817 = 1;

    ;
    const int64_t v818 = 0;

    ;
    int64_t v819 = v816 / v36;

    ;
    bool v820 = v816 < v818;

    ;
    bool v821 = v36 < v818;

    ;
    bool v822 = v820 == v821;

    ;
    int64_t v823 = v816 % v36 != v818 && v820 != v821 ? v819 - v817 : v819;

    ;
    for (int64_t v824 = v34; v824 < 5; v824 += v27) {
      const int64_t v826 = v815 + v824 * 12;
      int64_t v838 = cohort_csa_item(v4, cohort_lo, v826);

      ;
      const int64_t v1216 = 1;

      ;
      const int64_t v1217 = 0;

      ;
      int64_t v1218 = v838 / v45;

      ;
      int64_t v1219 = v838 % v45;

      ;
      bool v1220 = v838 < v1217;

      ;
      bool v1221 = v45 < v1217;

      ;
      bool v1222 = v1220 == v1221;

      ;
      int64_t v1223 = v1219 != v1217 && v1220 != v1221 ? v1218 - v1216 : v1218;

      ;
      int64_t v1224 = (int64_t) ((uint64_t) v1223 * (uint64_t) v45);

      ;
      uint64_t v1225 = (uint64_t) v838;

      ;
      int64_t v1226 = (int64_t) (v1225 - (uint64_t) v1224);

      ;
      Tile<TileType::Vec, float, 1, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1227 = Tile<TileType::Vec, float, 1, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v34, v34);

      ;
      uint64_t v1228 = (uint64_t) v21;
      TASSIGN(v1227, v1228);

      ;
      int32_t v1229 = (v4)[(int64_t) ((uint64_t) v1223 * (uint64_t) v30)];

      ;

      ;
      int32_t v1230;
      if (v1226 == v34) {

        ;
        int64_t v1231 = (int64_t) v1229 % v47;

        ;
        int64_t v1232 = v1231 < v34 ? (int64_t) ((uint64_t) v1231 + (uint64_t) v47) : v1231;

        ;
        v1230 = (int32_t) v1232;
      } else {
        v1230 = v44;
      };

      ;

      ;
      int32_t v1233;
      if (v1226 == v27) {

        ;
        int64_t v1234 = (int64_t) v1229;

        ;
        const int64_t v1235 = 1;

        ;
        const int64_t v1236 = 0;

        ;
        int64_t v1237 = v1234 / v47;

        ;
        bool v1238 = v1234 < v1236;

        ;
        bool v1239 = v47 < v1236;

        ;
        bool v1240 = v1238 == v1239;

        ;
        int64_t v1241 = v1234 % v47 != v1236 && v1238 != v1239 ? v1237 - v1235 : v1237;

        ;
        int64_t v1242 = v1241 % v47;

        ;
        int64_t v1243 = v1242 < v34 ? (int64_t) ((uint64_t) v1242 + (uint64_t) v47) : v1242;

        ;
        v1233 = (int32_t) v1243;
      } else {
        v1233 = v1230;
      };

      ;

      ;
      int32_t v1244;
      if (v1226 == v47) {

        ;
        int64_t v1245 = (int64_t) v1229;

        ;
        const int64_t v1246 = 1;

        ;
        const int64_t v1247 = 0;

        ;
        int64_t v1248 = v1245 / v49;

        ;
        bool v1249 = v1245 < v1247;

        ;
        bool v1250 = v49 < v1247;

        ;
        bool v1251 = v1249 == v1250;

        ;
        int64_t v1252 = v1245 % v49 != v1247 && v1249 != v1250 ? v1248 - v1246 : v1248;

        ;
        int64_t v1253 = v1252 % v47;

        ;
        int64_t v1254 = v1253 < v34 ? (int64_t) ((uint64_t) v1253 + (uint64_t) v47) : v1253;

        ;
        v1244 = (int32_t) v1254;
      } else {
        v1244 = v1233;
      };

      ;

      ;
      int32_t v1255;
      if (v1226 == v48) {

        ;
        int64_t v1256 = (int64_t) v1229;

        ;
        const int64_t v1257 = 1;

        ;
        const int64_t v1258 = 0;

        ;
        int64_t v1259 = v1256 / v50;

        ;
        bool v1260 = v1256 < v1258;

        ;
        bool v1261 = v50 < v1258;

        ;
        bool v1262 = v1260 == v1261;

        ;
        int64_t v1263 = v1256 % v50 != v1258 && v1260 != v1261 ? v1259 - v1257 : v1259;

        ;
        int64_t v1264 = v1263 % v47;

        ;
        int64_t v1265 = v1264 < v34 ? (int64_t) ((uint64_t) v1264 + (uint64_t) v47) : v1264;

        ;
        v1255 = (int32_t) v1265;
      } else {
        v1255 = v1244;
      };

      ;

      ;
      int32_t v1266;
      if (v1226 == v49) {

        ;
        int64_t v1267 = (int64_t) v1229;

        ;
        const int64_t v1268 = 1;

        ;
        const int64_t v1269 = 0;

        ;
        int64_t v1270 = v1267 / v51;

        ;
        bool v1271 = v1267 < v1269;

        ;
        bool v1272 = v51 < v1269;

        ;
        bool v1273 = v1271 == v1272;

        ;
        int64_t v1274 = v1267 % v51 != v1269 && v1271 != v1272 ? v1270 - v1268 : v1270;

        ;
        int64_t v1275 = v1274 % v47;

        ;
        int64_t v1276 = v1275 < v34 ? (int64_t) ((uint64_t) v1275 + (uint64_t) v47) : v1275;

        ;
        v1266 = (int32_t) v1276;
      } else {
        v1266 = v1255;
      };

      ;

      ;
      int32_t v1277;
      if (v1226 == v37) {

        ;
        int64_t v1278 = (int64_t) v1229;

        ;
        const int64_t v1279 = 1;

        ;
        const int64_t v1280 = 0;

        ;
        int64_t v1281 = v1278 / v30;

        ;
        bool v1282 = v1278 < v1280;

        ;
        bool v1283 = v30 < v1280;

        ;
        bool v1284 = v1282 == v1283;

        ;
        int64_t v1285 = v1278 % v30 != v1280 && v1282 != v1283 ? v1281 - v1279 : v1281;

        ;
        int64_t v1286 = v1285 % v47;

        ;
        int64_t v1287 = v1286 < v34 ? (int64_t) ((uint64_t) v1286 + (uint64_t) v47) : v1286;

        ;
        v1277 = (int32_t) v1287;
      } else {
        v1277 = v1266;
      };

      ;

      ;
      int32_t v1288;
      if (v1226 == v29) {

        ;
        int64_t v1289 = (int64_t) v1229;

        ;
        const int64_t v1290 = 1;

        ;
        const int64_t v1291 = 0;

        ;
        int64_t v1292 = v1289 / v52;

        ;
        bool v1293 = v1289 < v1291;

        ;
        bool v1294 = v52 < v1291;

        ;
        bool v1295 = v1293 == v1294;

        ;
        int64_t v1296 = v1289 % v52 != v1291 && v1293 != v1294 ? v1292 - v1290 : v1292;

        ;
        int64_t v1297 = v1296 % v47;

        ;
        int64_t v1298 = v1297 < v34 ? (int64_t) ((uint64_t) v1297 + (uint64_t) v47) : v1297;

        ;
        v1288 = (int32_t) v1298;
      } else {
        v1288 = v1277;
      };

      ;

      ;
      int32_t v1299;
      if (v1226 == v53) {

        ;
        int64_t v1300 = (int64_t) v1229;

        ;
        const int64_t v1301 = 1;

        ;
        const int64_t v1302 = 0;

        ;
        int64_t v1303 = v1300 / v32;

        ;
        bool v1304 = v1300 < v1302;

        ;
        bool v1305 = v32 < v1302;

        ;
        bool v1306 = v1304 == v1305;

        ;
        int64_t v1307 = v1300 % v32 != v1302 && v1304 != v1305 ? v1303 - v1301 : v1303;

        ;
        int64_t v1308 = v1307 % v47;

        ;
        int64_t v1309 = v1308 < v34 ? (int64_t) ((uint64_t) v1308 + (uint64_t) v47) : v1308;

        ;
        v1299 = (int32_t) v1309;
      } else {
        v1299 = v1288;
      };

      ;

      ;
      int32_t v1310;
      if (v1226 == v50) {

        ;
        int64_t v1311 = (int64_t) v1229;

        ;
        const int64_t v1312 = 1;

        ;
        const int64_t v1313 = 0;

        ;
        int64_t v1314 = v1311 / v54;

        ;
        bool v1315 = v1311 < v1313;

        ;
        bool v1316 = v54 < v1313;

        ;
        bool v1317 = v1315 == v1316;

        ;
        int64_t v1318 = v1311 % v54 != v1313 && v1315 != v1316 ? v1314 - v1312 : v1314;

        ;
        int64_t v1319 = v1318 % v47;

        ;
        int64_t v1320 = v1319 < v34 ? (int64_t) ((uint64_t) v1319 + (uint64_t) v47) : v1319;

        ;
        v1310 = (int32_t) v1320;
      } else {
        v1310 = v1299;
      };

      ;

      ;
      int32_t v1321;
      if (v1226 == v55) {

        ;
        int64_t v1322 = (int64_t) v1229;

        ;
        const int64_t v1323 = 1;

        ;
        const int64_t v1324 = 0;

        ;
        int64_t v1325 = v1322 / v28;

        ;
        bool v1326 = v1322 < v1324;

        ;
        bool v1327 = v28 < v1324;

        ;
        bool v1328 = v1326 == v1327;

        ;
        int64_t v1329 = v1322 % v28 != v1324 && v1326 != v1327 ? v1325 - v1323 : v1325;

        ;
        int64_t v1330 = v1329 % v47;

        ;
        int64_t v1331 = v1330 < v34 ? (int64_t) ((uint64_t) v1330 + (uint64_t) v47) : v1330;

        ;
        v1321 = (int32_t) v1331;
      } else {
        v1321 = v1310;
      };

      ;

      ;
      int32_t v1332;
      if (v1226 == v57) {

        ;
        int64_t v1333 = (int64_t) v1229;

        ;
        const int64_t v1334 = 1;

        ;
        const int64_t v1335 = 0;

        ;
        int64_t v1336 = v1333 / v56;

        ;
        bool v1337 = v1333 < v1335;

        ;
        bool v1338 = v56 < v1335;

        ;
        bool v1339 = v1337 == v1338;

        ;
        int64_t v1340 = v1333 % v56 != v1335 && v1337 != v1338 ? v1336 - v1334 : v1336;

        ;
        int64_t v1341 = v1340 % v47;

        ;
        int64_t v1342 = v1341 < v34 ? (int64_t) ((uint64_t) v1341 + (uint64_t) v47) : v1341;

        ;
        v1332 = (int32_t) v1342;
      } else {
        v1332 = v1321;
      };

      ;

      ;
      int32_t v1343;
      if (v1226 == v59) {

        ;
        int64_t v1344 = (int64_t) v1229;

        ;
        const int64_t v1345 = 1;

        ;
        const int64_t v1346 = 0;

        ;
        int64_t v1347 = v1344 / v58;

        ;
        bool v1348 = v1344 < v1346;

        ;
        bool v1349 = v58 < v1346;

        ;
        bool v1350 = v1348 == v1349;

        ;
        int64_t v1351 = v1344 % v58 != v1346 && v1348 != v1349 ? v1347 - v1345 : v1347;

        ;
        int64_t v1352 = v1351 % v47;

        ;
        int64_t v1353 = v1352 < v34 ? (int64_t) ((uint64_t) v1352 + (uint64_t) v47) : v1352;

        ;
        v1343 = (int32_t) v1353;
      } else {
        v1343 = v1332;
      };

      ;

      ;
      int32_t v1354;
      if (v1226 == v61) {

        ;
        int64_t v1355 = (int64_t) v1229;

        ;
        const int64_t v1356 = 1;

        ;
        const int64_t v1357 = 0;

        ;
        int64_t v1358 = v1355 / v60;

        ;
        bool v1359 = v1355 < v1357;

        ;
        bool v1360 = v60 < v1357;

        ;
        bool v1361 = v1359 == v1360;

        ;
        int64_t v1362 = v1355 % v60 != v1357 && v1359 != v1360 ? v1358 - v1356 : v1358;

        ;
        int64_t v1363 = v1362 % v47;

        ;
        int64_t v1364 = v1363 < v34 ? (int64_t) ((uint64_t) v1363 + (uint64_t) v47) : v1363;

        ;
        v1354 = (int32_t) v1364;
      } else {
        v1354 = v1343;
      };

      ;

      ;
      int32_t v1365;
      if (v1226 == v62) {

        ;
        int64_t v1366 = (int64_t) v1229;

        ;
        const int64_t v1367 = 1;

        ;
        const int64_t v1368 = 0;

        ;
        int64_t v1369 = v1366 / v33;

        ;
        bool v1370 = v1366 < v1368;

        ;
        bool v1371 = v33 < v1368;

        ;
        bool v1372 = v1370 == v1371;

        ;
        int64_t v1373 = v1366 % v33 != v1368 && v1370 != v1371 ? v1369 - v1367 : v1369;

        ;
        int64_t v1374 = v1373 % v47;

        ;
        int64_t v1375 = v1374 < v34 ? (int64_t) ((uint64_t) v1374 + (uint64_t) v47) : v1374;

        ;
        v1365 = (int32_t) v1375;
      } else {
        v1365 = v1354;
      };

      ;

      ;
      int32_t v1376;
      if (v1226 == v64) {

        ;
        int64_t v1377 = (int64_t) v1229;

        ;
        const int64_t v1378 = 1;

        ;
        const int64_t v1379 = 0;

        ;
        int64_t v1380 = v1377 / v63;

        ;
        bool v1381 = v1377 < v1379;

        ;
        bool v1382 = v63 < v1379;

        ;
        bool v1383 = v1381 == v1382;

        ;
        int64_t v1384 = v1377 % v63 != v1379 && v1381 != v1382 ? v1380 - v1378 : v1380;

        ;
        int64_t v1385 = v1384 % v47;

        ;
        int64_t v1386 = v1385 < v34 ? (int64_t) ((uint64_t) v1385 + (uint64_t) v47) : v1385;

        ;
        v1376 = (int32_t) v1386;
      } else {
        v1376 = v1365;
      };

      ;

      ;
      int32_t v1387;
      if (v1226 == v66) {

        ;
        int64_t v1388 = (int64_t) v1229;

        ;
        const int64_t v1389 = 1;

        ;
        const int64_t v1390 = 0;

        ;
        int64_t v1391 = v1388 / v65;

        ;
        bool v1392 = v1388 < v1390;

        ;
        bool v1393 = v65 < v1390;

        ;
        bool v1394 = v1392 == v1393;

        ;
        int64_t v1395 = v1388 % v65 != v1390 && v1392 != v1393 ? v1391 - v1389 : v1391;

        ;
        int64_t v1396 = v1395 % v47;

        ;
        int64_t v1397 = v1396 < v34 ? (int64_t) ((uint64_t) v1396 + (uint64_t) v47) : v1396;

        ;
        v1387 = (int32_t) v1397;
      } else {
        v1387 = v1376;
      };

      ;

      ;
      int32_t v1398;
      if (v1226 == v51) {

        ;
        int64_t v1399 = (int64_t) v1229;

        ;
        const int64_t v1400 = 1;

        ;
        const int64_t v1401 = 0;

        ;
        int64_t v1402 = v1399 / v67;

        ;
        bool v1403 = v1399 < v1401;

        ;
        bool v1404 = v67 < v1401;

        ;
        bool v1405 = v1403 == v1404;

        ;
        int64_t v1406 = v1399 % v67 != v1401 && v1403 != v1404 ? v1402 - v1400 : v1402;

        ;
        int64_t v1407 = v1406 % v47;

        ;
        int64_t v1408 = v1407 < v34 ? (int64_t) ((uint64_t) v1407 + (uint64_t) v47) : v1407;

        ;
        v1398 = (int32_t) v1408;
      } else {
        v1398 = v1387;
      };

      ;

      ;
      int32_t v1409;
      if (v1226 == v69) {

        ;
        int64_t v1410 = (int64_t) v1229;

        ;
        const int64_t v1411 = 1;

        ;
        const int64_t v1412 = 0;

        ;
        int64_t v1413 = v1410 / v68;

        ;
        bool v1414 = v1410 < v1412;

        ;
        bool v1415 = v68 < v1412;

        ;
        bool v1416 = v1414 == v1415;

        ;
        int64_t v1417 = v1410 % v68 != v1412 && v1414 != v1415 ? v1413 - v1411 : v1413;

        ;
        int64_t v1418 = v1417 % v47;

        ;
        int64_t v1419 = v1418 < v34 ? (int64_t) ((uint64_t) v1418 + (uint64_t) v47) : v1418;

        ;
        v1409 = (int32_t) v1419;
      } else {
        v1409 = v1398;
      };

      ;

      ;
      int32_t v1420;
      if (v1226 == v71) {

        ;
        int64_t v1421 = (int64_t) v1229;

        ;
        const int64_t v1422 = 1;

        ;
        const int64_t v1423 = 0;

        ;
        int64_t v1424 = v1421 / v70;

        ;
        bool v1425 = v1421 < v1423;

        ;
        bool v1426 = v70 < v1423;

        ;
        bool v1427 = v1425 == v1426;

        ;
        int64_t v1428 = v1421 % v70 != v1423 && v1425 != v1426 ? v1424 - v1422 : v1424;

        ;
        int64_t v1429 = v1428 % v47;

        ;
        int64_t v1430 = v1429 < v34 ? (int64_t) ((uint64_t) v1429 + (uint64_t) v47) : v1429;

        ;
        v1420 = (int32_t) v1430;
      } else {
        v1420 = v1409;
      };

      ;

      ;
      int32_t v1431;
      if (v1226 == v73) {

        ;
        int64_t v1432 = (int64_t) v1229;

        ;
        const int64_t v1433 = 1;

        ;
        const int64_t v1434 = 0;

        ;
        int64_t v1435 = v1432 / v72;

        ;
        bool v1436 = v1432 < v1434;

        ;
        bool v1437 = v72 < v1434;

        ;
        bool v1438 = v1436 == v1437;

        ;
        int64_t v1439 = v1432 % v72 != v1434 && v1436 != v1437 ? v1435 - v1433 : v1435;

        ;
        int64_t v1440 = v1439 % v47;

        ;
        int64_t v1441 = v1440 < v34 ? (int64_t) ((uint64_t) v1440 + (uint64_t) v47) : v1440;

        ;
        v1431 = (int32_t) v1441;
      } else {
        v1431 = v1420;
      };

      ;
      int64_t v1442 = (int64_t) v1431;

      ;
      wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
      if (v1442 > v34) {

        ;
        const int32_t v1443 = 16;

        ;
        const int32_t v1444 = 32;

        ;
        Tile<TileType::Vec, float, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1445 = Tile<TileType::Vec, float, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v1443, v1444);
        v1445.SetValidShape(v34, v34);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        TPOP<TPipe<0, Direction::DIR_BOTH, 2048, 2, 2, true>, Tile<TileType::Vec, float, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, TileSplitAxis::TILE_NO_SPLIT>(v110, v1445);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

        ;
        Tile<TileType::Vec, float, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1446 = Tile<TileType::Vec, float, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v34, v34);

        ;
        uint64_t v1447 = (uint64_t) v22;
        TASSIGN(v1446, v1447);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        pipe_barrier(PIPE_V);
        TMULS(v1446, v1445, v75);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        TFREE<TPipe<0, Direction::DIR_BOTH, 2048, 2, 2, true>, TileSplitAxis::TILE_NO_SPLIT>(v110);

        ;
        Tile<TileType::Vec, float, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1448 = Tile<TileType::Vec, float, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v34, v34);

        ;
        uint64_t v1449 = (uint64_t) v23;
        TASSIGN(v1448, v1449);
        pipe_barrier(PIPE_V);
        TCOLEXPANDADD(v1448, v1446, v1227);

        ;
        Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1450 = Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v34, v34);

        ;
        uint64_t v1451 = (uint64_t) v22;
        TASSIGN(v1450, v1451);

        ;
        Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1452 = Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v34, v34);

        ;
        uint64_t v1453 = (uint64_t) v24;
        TASSIGN(v1452, v1453);

        ;
        Tile<TileType::Vec, float, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1454 = Tile<TileType::Vec, float, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v34, v34);

        ;
        uint64_t v1455 = (uint64_t) v22;
        TASSIGN(v1454, v1455);
        pipe_barrier(PIPE_V);
        TROWEXPANDSUB(v1454, v1448, v1452);

        ;
        Tile<TileType::Vec, float, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1456 = Tile<TileType::Vec, float, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v34, v34);

        ;
        uint64_t v1457 = (uint64_t) v23;
        TASSIGN(v1456, v1457);
        pipe_barrier(PIPE_V);
        TEXP(v1456, v1454);

        ;
        Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1458 = Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v34, v34);

        ;
        uint64_t v1459 = (uint64_t) v22;
        TASSIGN(v1458, v1459);

        ;
        Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1460 = Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v34, v34);

        ;
        uint64_t v1461 = (uint64_t) v22;
        TASSIGN(v1460, v1461);

        ;
        Tile<TileType::Vec, bfloat16_t, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1462 = Tile<TileType::Vec, bfloat16_t, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v34, v34);

        ;
        uint64_t v1463 = (uint64_t) v22;
        TASSIGN(v1462, v1463);
        pipe_barrier(PIPE_V);
        RoundMode v1464 = RoundMode::CAST_RINT;
        SaturationMode v1465 = SaturationMode::OFF;
        TCVT(v1462, v1456, v1464, v1465);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
        TPUSH<TPipe<0, Direction::DIR_BOTH, 2048, 2, 2, true>, Tile<TileType::Vec, bfloat16_t, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, TileSplitAxis::TILE_NO_SPLIT>(v110, v1462);
      } else {

        ;
        Tile<TileType::Vec, float, 16, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1466 = Tile<TileType::Vec, float, 16, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v34, v34);

        ;
        uint64_t v1467 = (uint64_t) v22;
        TASSIGN(v1466, v1467);
        pipe_barrier(PIPE_V);
        TEXPANDS(v1466, v76);

        ;
        Tile<TileType::Vec, float, 1, 16, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1468 = Tile<TileType::Vec, float, 1, 16, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v34, v34);

        ;
        uint64_t v1469 = (uint64_t) v22;
        TASSIGN(v1468, v1469);
        pipe_barrier(PIPE_V);
        TEXPANDS(v1468, v77);

        ;
        Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1470 = Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v34, v34);

        ;
        uint64_t v1471 = (uint64_t) v22;
        TASSIGN(v1470, v1471);

        ;
        Tile<TileType::Vec, float, 1, 16, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1472 = Tile<TileType::Vec, float, 1, 16, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v34, v34);

        ;
        uint64_t v1473 = (uint64_t) v22;
        TASSIGN(v1472, v1473);
        pipe_barrier(PIPE_V);
        TEXPANDS(v1472, v76);

        ;
        Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1474 = Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v34, v34);

        ;
        uint64_t v1475 = (uint64_t) v22;
        TASSIGN(v1474, v1475);
      };
      set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
    };
  }
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
  #endif // __DAV_VEC__

  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}

static __aicore__ inline void enter(__gm__ int64_t* args, int index, int width, int sub, int cohort)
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
    int32_t __pypto_spmd_block_idx = index;
    int32_t __pypto_spmd_block_num = width;

    // Unpack tensor: sparse_blk_li_inline40284__ssa_v0
    __gm__ Tensor* sparse_blk_li_inline40284__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[0]);
    __gm__ float* sparse_blk_li_inline40284__ssa_v0 = reinterpret_cast<__gm__ float*>(sparse_blk_li_inline40284__ssa_v0_tensor->buffer.addr) + sparse_blk_li_inline40284__ssa_v0_tensor->start_offset + (cohort * 960);

    // Unpack tensor: sparse_blk_mi_inline40283__ssa_v0
    __gm__ Tensor* sparse_blk_mi_inline40283__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[1]);
    __gm__ float* sparse_blk_mi_inline40283__ssa_v0 = reinterpret_cast<__gm__ float*>(sparse_blk_mi_inline40283__ssa_v0_tensor->buffer.addr) + sparse_blk_mi_inline40283__ssa_v0_tensor->start_offset + (cohort * 960);
    const int64_t cohort_lo = sparse_blk_mi_inline40283__ssa_v0_tensor->start_offset / 320 + cohort * 3;

    // Unpack tensor: sparse_blk_oi_inline40285__ssa_v0
    __gm__ Tensor* sparse_blk_oi_inline40285__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[2]);
    __gm__ float* sparse_blk_oi_inline40285__ssa_v0 = reinterpret_cast<__gm__ float*>(sparse_blk_oi_inline40285__ssa_v0_tensor->buffer.addr) + sparse_blk_oi_inline40285__ssa_v0_tensor->start_offset + (cohort * 491520);

    // Unpack tensor: per_query_inline39145__ssa_v0
    __gm__ Tensor* per_query_inline39145__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[3]);
    __gm__ int32_t* per_query_inline39145__ssa_v0 = reinterpret_cast<__gm__ int32_t*>(per_query_inline39145__ssa_v0_tensor->buffer.addr) + per_query_inline39145__ssa_v0_tensor->start_offset;

    // Unpack tensor: csa_bias_inline39144__phi_v5
    __gm__ Tensor* csa_bias_inline39144__phi_v5_tensor = reinterpret_cast<__gm__ Tensor*>(args[4]);
    __gm__ float* csa_bias_inline39144__phi_v5 = reinterpret_cast<__gm__ float*>(csa_bias_inline39144__phi_v5_tensor->buffer.addr) + csa_bias_inline39144__phi_v5_tensor->start_offset;

    // Unpack tensor: packed_positions_t1_inline39148__ssa_v0
    __gm__ Tensor* packed_positions_t1_inline39148__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[5]);
    __gm__ int32_t* packed_positions_t1_inline39148__ssa_v0 = reinterpret_cast<__gm__ int32_t*>(packed_positions_t1_inline39148__ssa_v0_tensor->buffer.addr) + packed_positions_t1_inline39148__ssa_v0_tensor->start_offset;

    // Unpack tensor: swa_indices_inline36075__ssa_v1
    __gm__ Tensor* swa_indices_inline36075__ssa_v1_tensor = reinterpret_cast<__gm__ Tensor*>(args[6]);
    __gm__ int32_t* swa_indices_inline36075__ssa_v1 = reinterpret_cast<__gm__ int32_t*>(swa_indices_inline36075__ssa_v1_tensor->buffer.addr) + swa_indices_inline36075__ssa_v1_tensor->start_offset;

    // Unpack tensor: ori_kv_flat_inline40278__ssa_v1
    __gm__ Tensor* ori_kv_flat_inline40278__ssa_v1_tensor = reinterpret_cast<__gm__ Tensor*>(args[7]);
    __gm__ bfloat16_t* ori_kv_flat_inline40278__ssa_v1 = reinterpret_cast<__gm__ bfloat16_t*>(ori_kv_flat_inline40278__ssa_v1_tensor->buffer.addr) + ori_kv_flat_inline40278__ssa_v1_tensor->start_offset;

    // Unpack tensor: cmp_sorted_inline39143__phi_v2
    __gm__ Tensor* cmp_sorted_inline39143__phi_v2_tensor = reinterpret_cast<__gm__ Tensor*>(args[8]);
    __gm__ int32_t* cmp_sorted_inline39143__phi_v2 = reinterpret_cast<__gm__ int32_t*>(cmp_sorted_inline39143__phi_v2_tensor->buffer.addr) + cmp_sorted_inline39143__phi_v2_tensor->start_offset;

    // Unpack tensor: s_csa_cmp_block_table__ssa_v0
    __gm__ Tensor* s_csa_cmp_block_table__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[9]);
    __gm__ int32_t* s_csa_cmp_block_table__ssa_v0 = reinterpret_cast<__gm__ int32_t*>(s_csa_cmp_block_table__ssa_v0_tensor->buffer.addr) + s_csa_cmp_block_table__ssa_v0_tensor->start_offset;

    // Unpack tensor: cmp_kv_flat_inline40280__ssa_v0
    __gm__ Tensor* cmp_kv_flat_inline40280__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[10]);
    __gm__ bfloat16_t* cmp_kv_flat_inline40280__ssa_v0 = reinterpret_cast<__gm__ bfloat16_t*>(cmp_kv_flat_inline40280__ssa_v0_tensor->buffer.addr) + cmp_kv_flat_inline40280__ssa_v0_tensor->start_offset;

    // Unpack tensor: q_flat_inline40281__ssa_v0
    __gm__ Tensor* q_flat_inline40281__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[11]);
    __gm__ bfloat16_t* q_flat_inline40281__ssa_v0 = reinterpret_cast<__gm__ bfloat16_t*>(q_flat_inline40281__ssa_v0_tensor->buffer.addr) + q_flat_inline40281__ssa_v0_tensor->start_offset;

    // Unpack tensor: __gm_pipe_buffer
    __gm__ Tensor* __gm_pipe_buffer_tensor = reinterpret_cast<__gm__ Tensor*>(args[12]);
    // SPMD: shard GM pipe workspace by logical block_idx to avoid overlap.
    int64_t __pypto_gm_block_num = static_cast<int64_t>(__pypto_spmd_block_num);
    if (__pypto_gm_block_num <= 0) __pypto_gm_block_num = 1;
    int64_t __pypto_gm_total_elems = (static_cast<int64_t>(__gm_pipe_buffer_tensor->shapes[0]) / 2);
    int64_t __pypto_gm_elems_per_block = __pypto_gm_total_elems / __pypto_gm_block_num;
    int64_t __pypto_gm_block_offset = static_cast<int64_t>(__pypto_spmd_block_idx) * __pypto_gm_elems_per_block;
    __gm__ float* __gm_pipe_buffer = reinterpret_cast<__gm__ float*>(__gm_pipe_buffer_tensor->buffer.addr) + __gm_pipe_buffer_tensor->start_offset + __pypto_gm_block_offset + cohort * __pypto_gm_total_elems;

    // Unpack scalar: head_base_inline40282__ssa_v0
    union { uint64_t u64; int64_t val; } head_base_inline40282__ssa_v0_conv;
#if LOWLAT_MK2_ECHO
    head_base_inline40282__ssa_v0_conv.u64 = args[32];
#else
    head_base_inline40282__ssa_v0_conv.u64 = args[31];
#endif
    int64_t head_base_inline40282__ssa_v0 = head_base_inline40282__ssa_v0_conv.val;

    // Extract dynamic dim: ori_block_num_inline40277__ssa_v0
    int64_t ori_block_num_inline40277__ssa_v0 = (static_cast<int64_t>(ori_kv_flat_inline40278__ssa_v1_tensor->shapes[0]) / 128);

    // Extract dynamic dim: cmp_block_num_inline40279__ssa_v0
    int64_t cmp_block_num_inline40279__ssa_v0 = (static_cast<int64_t>(cmp_kv_flat_inline40280__ssa_v0_tensor->shapes[0]) / 32);

    sparse_blk_mi_inline40283__ssa_v0 -= cohort_lo * 320;

    sparse_blk_li_inline40284__ssa_v0 -= cohort_lo * 320;

    sparse_blk_oi_inline40285__ssa_v0 -= cohort_lo * 163840;
    // Forward to ptoas-generated function
    qk_pv_1_aic(sparse_blk_li_inline40284__ssa_v0, sparse_blk_mi_inline40283__ssa_v0, sparse_blk_oi_inline40285__ssa_v0, per_query_inline39145__ssa_v0, csa_bias_inline39144__phi_v5, packed_positions_t1_inline39148__ssa_v0, swa_indices_inline36075__ssa_v1, ori_kv_flat_inline40278__ssa_v1, cmp_sorted_inline39143__phi_v2, s_csa_cmp_block_table__ssa_v0, cmp_kv_flat_inline40280__ssa_v0, q_flat_inline40281__ssa_v0, __gm_pipe_buffer, head_base_inline40282__ssa_v0, ori_block_num_inline40277__ssa_v0, cmp_block_num_inline40279__ssa_v0, __pypto_spmd_block_idx, __pypto_spmd_block_num, cohort_lo);
}

}

#endif // LOWLAT_UNIT_qk_csa_cube

#if defined(LOWLAT_UNIT_qk_csa_last_cube)

// Preserved QK, softmax and PV phase. Family-specific cohort order is part of the contract.

namespace phase_qk {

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

// Select the stable valid-first subsequence for three owned tokens.
static __aicore__ inline int64_t cohort_csa_item(__gm__ const int32_t* descriptors,
                                                  int64_t token_lo, int64_t ordinal) {
    const int64_t base = token_lo * 32;
    const int64_t valid_counts[3] = {
        descriptors[base + 1], descriptors[base + 33], descriptors[base + 65],
    };
    const int64_t total_valid = valid_counts[0] + valid_counts[1] + valid_counts[2];
    if (total_valid == 60) {
        const int64_t cluster = ordinal % 12;
        return (token_lo + cluster / 4) * 20 + cluster % 4 + 4 * (ordinal / 12);
    }
    const bool want_valid = ordinal < total_valid;
    int64_t remaining = want_valid ? ordinal : ordinal - total_valid;
    for (int64_t token = 0; token < 3; ++token) {
        const int64_t matching = want_valid ? valid_counts[token] : 20 - valid_counts[token];
        if (remaining >= matching) {
            remaining -= matching;
            continue;
        }
        const uint32_t mask = static_cast<uint32_t>(descriptors[base + token * 32]);
        for (int64_t block = 0; block < 20; ++block) {
            const bool valid = ((mask >> block) & 1u) != 0;
            if (valid == want_valid && remaining-- == 0) return (token_lo + token) * 20 + block;
        }
        break;
    }
    return token_lo * 20 + ordinal;
}
static __aicore__ void qk_pv_1_aic(__gm__ float* v1, __gm__ float* v2, __gm__ float* v3, __gm__ int32_t* v4, __gm__ float* v5, __gm__ int32_t* v6, __gm__ int32_t* v7, __gm__ bfloat16_t* v8, __gm__ int32_t* v9, __gm__ int32_t* v10, __gm__ bfloat16_t* v11, __gm__ bfloat16_t* v12, __gm__ float* v13, int64_t v14, int64_t v15, int64_t v16, int32_t v17, int32_t v18, int64_t cohort_lo) {
  using T = float;

  #if defined(__DAV_CUBE__)
  const int64_t v19 = 32;
  const bool v20 = false;

  const int64_t v21 = 4096;

  const int64_t v22 = 36864;

  const int64_t v23 = 0;

  const int64_t v24 = 1920;

  const int64_t v25 = 1;

  const int64_t v26 = 512;

  const int64_t v27 = 6;

  const int64_t v28 = 32;

  const int64_t v29 = 128;

  const int64_t v30 = 8192;

  const int64_t v31 = 384;

  const int64_t v32 = 23;

  const int64_t v33 = 24;

  const int64_t v34 = 5;

  const int64_t v35 = 0;

  const int64_t v36 = 33;

  const int64_t v37 = 65;

  const int64_t v38 = 97;

  const int64_t v39 = 129;

  const int64_t v40 = 161;

  const int64_t v41 = 120;

  const int32_t v42 = 0;

  const int64_t v43 = 20;

  const int64_t v44 = -1;

  const int64_t v45 = 2;

  const int64_t v46 = 3;

  const int64_t v47 = 4;

  const int64_t v48 = 8;

  const int64_t v49 = 16;

  const int64_t v50 = 64;

  const int64_t v51 = 7;

  const int64_t v52 = 256;

  const int64_t v53 = 9;

  const int64_t v54 = 1024;

  const int64_t v55 = 10;

  const int64_t v56 = 2048;

  const int64_t v57 = 11;

  const int64_t v58 = 4096;

  const int64_t v59 = 12;

  const int64_t v60 = 13;

  const int64_t v61 = 16384;

  const int64_t v62 = 14;

  const int64_t v63 = 32768;

  const int64_t v64 = 15;

  const int64_t v65 = 65536;

  const int64_t v66 = 131072;

  const int64_t v67 = 17;

  const int64_t v68 = 262144;

  const int64_t v69 = 18;

  const int64_t v70 = 524288;

  const int64_t v71 = 19;

  const int64_t v72 = 320;

  const int64_t v73 = 1;

  const int64_t v74 = 1;

  const int64_t v75 = 1;

  int64_t v76 = v24 * v26;

  int64_t v77 = v75 * v76;

  pto::Shape<1, 1, 1, -1, -1> v78 = pto::Shape<1, 1, 1, -1, -1>(v73, v74, v75, v24, v26);

  pto::Stride<-1, -1, -1, -1, -1> v79 = pto::Stride<-1, -1, -1, -1, -1>(v74 * v77, v77, v76, v26, v25);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v80 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v3, v78, v79);

  int64_t v81 = (int64_t) ((uint64_t) v15 * (uint64_t) v29);

  const int64_t v82 = 1;

  const int64_t v83 = 1;

  const int64_t v84 = 1;

  int64_t v85 = v81 * v26;

  int64_t v86 = v84 * v85;

  pto::Shape<1, 1, 1, -1, -1> v87 = pto::Shape<1, 1, 1, -1, -1>(v82, v83, v84, v81, v26);

  pto::Stride<-1, -1, -1, -1, -1> v88 = pto::Stride<-1, -1, -1, -1, -1>(v83 * v86, v86, v85, v26, v25);

  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v89 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v8, v87, v88);

  int64_t v90 = (int64_t) ((uint64_t) v16 * (uint64_t) v28);

  const int64_t v91 = 1;

  const int64_t v92 = 1;

  const int64_t v93 = 1;

  int64_t v94 = v90 * v26;

  int64_t v95 = v93 * v94;

  pto::Shape<1, 1, 1, -1, -1> v96 = pto::Shape<1, 1, 1, -1, -1>(v91, v92, v93, v90, v26);

  pto::Stride<-1, -1, -1, -1, -1> v97 = pto::Stride<-1, -1, -1, -1, -1>(v92 * v95, v95, v94, v26, v25);

  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v98 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v11, v96, v97);

  const int64_t v99 = 1;

  const int64_t v100 = 1;

  const int64_t v101 = 1;

  int64_t v102 = v31 * v26;

  int64_t v103 = v101 * v102;

  pto::Shape<1, 1, 1, -1, -1> v104 = pto::Shape<1, 1, 1, -1, -1>(v99, v100, v101, v31, v26);

  pto::Stride<-1, -1, -1, -1, -1> v105 = pto::Stride<-1, -1, -1, -1, -1>(v100 * v103, v103, v102, v26, v25);

  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v106 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v12, v104, v105);

  Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v107 = Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v28, v26);

  uint64_t v108 = (uint64_t) v21;
  TASSIGN(v107, v108);

  Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v109 = Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v28, v26);

  uint64_t v110 = (uint64_t) v21;
  TASSIGN(v109, v110);

  Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v111 = Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v28, v26);

  uint64_t v112 = (uint64_t) v21;
  TASSIGN(v111, v112);

  Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v113 = Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v28, v26);

  uint64_t v114 = (uint64_t) v21;
  TASSIGN(v113, v114);

  Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v115 = Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v28, v26);

  uint64_t v116 = (uint64_t) v21;
  TASSIGN(v115, v116);

  Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v117 = Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v28, v26);

  uint64_t v118 = (uint64_t) v21;
  TASSIGN(v117, v118);
  auto v119 = TPipe<0, Direction::DIR_BOTH, 2048, 2, 2, true>(v13, v42, v42);

  int64_t v120 = (int64_t) v17;

  int64_t v121 = (int64_t) ((uint64_t) v32 - (uint64_t) v120);

  const int64_t v122 = 1;

  const int64_t v123 = 0;

  int64_t v124 = v121 / v33;

  bool v125 = v121 < v123;

  bool v126 = v33 < v123;

  bool v127 = v125 == v126;

  int64_t v128 = v121 % v33 != v123 && v125 != v126 ? v124 - v122 : v124;

  const int64_t desc = cohort_lo * 32;
  const bool dense_cohort = v4[desc+1] == 20 && v4[desc+33] == 20 && v4[desc+65] == 20;
  if (dense_cohort) {
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
    for (int64_t step=0; step<6; ++step) {
      if (step<5) {
        const int64_t v129=step;
        const int64_t kv_bank=65536*(step%2);
        if (step>=2) wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
    const int64_t v131 = v120 + v129 * 12;
    int64_t v143 = cohort_csa_item(v4, cohort_lo, v131);

    ;
    const int64_t v521 = 1;

    ;
    const int64_t v522 = 0;

    ;
    int64_t v523 = v143 / v43;

    ;
    int64_t v524 = v143 % v43;

    ;
    bool v525 = v143 < v522;

    ;
    bool v526 = v43 < v522;

    ;
    bool v527 = v525 == v526;

    ;
    int64_t v528 = v524 != v522 && v525 != v526 ? v523 - v521 : v523;

    ;
    int64_t v529 = (int64_t) ((uint64_t) v528 * (uint64_t) v43);

    ;
    uint64_t v530 = (uint64_t) v143;

    ;
    int64_t v531 = (int64_t) (v530 - (uint64_t) v529);

    ;
    const int64_t v532 = 1;

    ;
    const int64_t v533 = 0;

    ;
    int64_t v534 = v528 / v27;

    ;
    bool v535 = v528 < v533;

    ;
    bool v536 = v27 < v533;

    ;
    bool v537 = v535 == v536;

    ;
    int64_t v538 = v528 % v27 != v533 && v535 != v536 ? v534 - v532 : v534;

    ;
    int64_t v539 = (int64_t) ((uint64_t) v528 * (uint64_t) v72);

    ;
    int64_t v540 = (int64_t) ((uint64_t) v531 * (uint64_t) v28);

    ;
    int32_t v541 = (v4)[(int64_t) ((uint64_t) v528 * (uint64_t) v28)];

    ;

    ;
    int32_t v542;
    if (v531 == v35) {

      ;
      int64_t v543 = (int64_t) v541 % v45;

      ;
      int64_t v544 = v543 < v35 ? (int64_t) ((uint64_t) v543 + (uint64_t) v45) : v543;

      ;
      v542 = (int32_t) v544;
    } else {
      v542 = v42;
    };

    ;

    ;
    int32_t v545;
    if (v531 == v25) {

      ;
      int64_t v546 = (int64_t) v541;

      ;
      const int64_t v547 = 1;

      ;
      const int64_t v548 = 0;

      ;
      int64_t v549 = v546 / v45;

      ;
      bool v550 = v546 < v548;

      ;
      bool v551 = v45 < v548;

      ;
      bool v552 = v550 == v551;

      ;
      int64_t v553 = v546 % v45 != v548 && v550 != v551 ? v549 - v547 : v549;

      ;
      int64_t v554 = v553 % v45;

      ;
      int64_t v555 = v554 < v35 ? (int64_t) ((uint64_t) v554 + (uint64_t) v45) : v554;

      ;
      v545 = (int32_t) v555;
    } else {
      v545 = v542;
    };

    ;

    ;
    int32_t v556;
    if (v531 == v45) {

      ;
      int64_t v557 = (int64_t) v541;

      ;
      const int64_t v558 = 1;

      ;
      const int64_t v559 = 0;

      ;
      int64_t v560 = v557 / v47;

      ;
      bool v561 = v557 < v559;

      ;
      bool v562 = v47 < v559;

      ;
      bool v563 = v561 == v562;

      ;
      int64_t v564 = v557 % v47 != v559 && v561 != v562 ? v560 - v558 : v560;

      ;
      int64_t v565 = v564 % v45;

      ;
      int64_t v566 = v565 < v35 ? (int64_t) ((uint64_t) v565 + (uint64_t) v45) : v565;

      ;
      v556 = (int32_t) v566;
    } else {
      v556 = v545;
    };

    ;

    ;
    int32_t v567;
    if (v531 == v46) {

      ;
      int64_t v568 = (int64_t) v541;

      ;
      const int64_t v569 = 1;

      ;
      const int64_t v570 = 0;

      ;
      int64_t v571 = v568 / v48;

      ;
      bool v572 = v568 < v570;

      ;
      bool v573 = v48 < v570;

      ;
      bool v574 = v572 == v573;

      ;
      int64_t v575 = v568 % v48 != v570 && v572 != v573 ? v571 - v569 : v571;

      ;
      int64_t v576 = v575 % v45;

      ;
      int64_t v577 = v576 < v35 ? (int64_t) ((uint64_t) v576 + (uint64_t) v45) : v576;

      ;
      v567 = (int32_t) v577;
    } else {
      v567 = v556;
    };

    ;

    ;
    int32_t v578;
    if (v531 == v47) {

      ;
      int64_t v579 = (int64_t) v541;

      ;
      const int64_t v580 = 1;

      ;
      const int64_t v581 = 0;

      ;
      int64_t v582 = v579 / v49;

      ;
      bool v583 = v579 < v581;

      ;
      bool v584 = v49 < v581;

      ;
      bool v585 = v583 == v584;

      ;
      int64_t v586 = v579 % v49 != v581 && v583 != v584 ? v582 - v580 : v582;

      ;
      int64_t v587 = v586 % v45;

      ;
      int64_t v588 = v587 < v35 ? (int64_t) ((uint64_t) v587 + (uint64_t) v45) : v587;

      ;
      v578 = (int32_t) v588;
    } else {
      v578 = v567;
    };

    ;

    ;
    int32_t v589;
    if (v531 == v34) {

      ;
      int64_t v590 = (int64_t) v541;

      ;
      const int64_t v591 = 1;

      ;
      const int64_t v592 = 0;

      ;
      int64_t v593 = v590 / v28;

      ;
      bool v594 = v590 < v592;

      ;
      bool v595 = v28 < v592;

      ;
      bool v596 = v594 == v595;

      ;
      int64_t v597 = v590 % v28 != v592 && v594 != v595 ? v593 - v591 : v593;

      ;
      int64_t v598 = v597 % v45;

      ;
      int64_t v599 = v598 < v35 ? (int64_t) ((uint64_t) v598 + (uint64_t) v45) : v598;

      ;
      v589 = (int32_t) v599;
    } else {
      v589 = v578;
    };

    ;

    ;
    int32_t v600;
    if (v531 == v27) {

      ;
      int64_t v601 = (int64_t) v541;

      ;
      const int64_t v602 = 1;

      ;
      const int64_t v603 = 0;

      ;
      int64_t v604 = v601 / v50;

      ;
      bool v605 = v601 < v603;

      ;
      bool v606 = v50 < v603;

      ;
      bool v607 = v605 == v606;

      ;
      int64_t v608 = v601 % v50 != v603 && v605 != v606 ? v604 - v602 : v604;

      ;
      int64_t v609 = v608 % v45;

      ;
      int64_t v610 = v609 < v35 ? (int64_t) ((uint64_t) v609 + (uint64_t) v45) : v609;

      ;
      v600 = (int32_t) v610;
    } else {
      v600 = v589;
    };

    ;

    ;
    int32_t v611;
    if (v531 == v51) {

      ;
      int64_t v612 = (int64_t) v541;

      ;
      const int64_t v613 = 1;

      ;
      const int64_t v614 = 0;

      ;
      int64_t v615 = v612 / v29;

      ;
      bool v616 = v612 < v614;

      ;
      bool v617 = v29 < v614;

      ;
      bool v618 = v616 == v617;

      ;
      int64_t v619 = v612 % v29 != v614 && v616 != v617 ? v615 - v613 : v615;

      ;
      int64_t v620 = v619 % v45;

      ;
      int64_t v621 = v620 < v35 ? (int64_t) ((uint64_t) v620 + (uint64_t) v45) : v620;

      ;
      v611 = (int32_t) v621;
    } else {
      v611 = v600;
    };

    ;

    ;
    int32_t v622;
    if (v531 == v48) {

      ;
      int64_t v623 = (int64_t) v541;

      ;
      const int64_t v624 = 1;

      ;
      const int64_t v625 = 0;

      ;
      int64_t v626 = v623 / v52;

      ;
      bool v627 = v623 < v625;

      ;
      bool v628 = v52 < v625;

      ;
      bool v629 = v627 == v628;

      ;
      int64_t v630 = v623 % v52 != v625 && v627 != v628 ? v626 - v624 : v626;

      ;
      int64_t v631 = v630 % v45;

      ;
      int64_t v632 = v631 < v35 ? (int64_t) ((uint64_t) v631 + (uint64_t) v45) : v631;

      ;
      v622 = (int32_t) v632;
    } else {
      v622 = v611;
    };

    ;

    ;
    int32_t v633;
    if (v531 == v53) {

      ;
      int64_t v634 = (int64_t) v541;

      ;
      const int64_t v635 = 1;

      ;
      const int64_t v636 = 0;

      ;
      int64_t v637 = v634 / v26;

      ;
      bool v638 = v634 < v636;

      ;
      bool v639 = v26 < v636;

      ;
      bool v640 = v638 == v639;

      ;
      int64_t v641 = v634 % v26 != v636 && v638 != v639 ? v637 - v635 : v637;

      ;
      int64_t v642 = v641 % v45;

      ;
      int64_t v643 = v642 < v35 ? (int64_t) ((uint64_t) v642 + (uint64_t) v45) : v642;

      ;
      v633 = (int32_t) v643;
    } else {
      v633 = v622;
    };

    ;

    ;
    int32_t v644;
    if (v531 == v55) {

      ;
      int64_t v645 = (int64_t) v541;

      ;
      const int64_t v646 = 1;

      ;
      const int64_t v647 = 0;

      ;
      int64_t v648 = v645 / v54;

      ;
      bool v649 = v645 < v647;

      ;
      bool v650 = v54 < v647;

      ;
      bool v651 = v649 == v650;

      ;
      int64_t v652 = v645 % v54 != v647 && v649 != v650 ? v648 - v646 : v648;

      ;
      int64_t v653 = v652 % v45;

      ;
      int64_t v654 = v653 < v35 ? (int64_t) ((uint64_t) v653 + (uint64_t) v45) : v653;

      ;
      v644 = (int32_t) v654;
    } else {
      v644 = v633;
    };

    ;

    ;
    int32_t v655;
    if (v531 == v57) {

      ;
      int64_t v656 = (int64_t) v541;

      ;
      const int64_t v657 = 1;

      ;
      const int64_t v658 = 0;

      ;
      int64_t v659 = v656 / v56;

      ;
      bool v660 = v656 < v658;

      ;
      bool v661 = v56 < v658;

      ;
      bool v662 = v660 == v661;

      ;
      int64_t v663 = v656 % v56 != v658 && v660 != v661 ? v659 - v657 : v659;

      ;
      int64_t v664 = v663 % v45;

      ;
      int64_t v665 = v664 < v35 ? (int64_t) ((uint64_t) v664 + (uint64_t) v45) : v664;

      ;
      v655 = (int32_t) v665;
    } else {
      v655 = v644;
    };

    ;

    ;
    int32_t v666;
    if (v531 == v59) {

      ;
      int64_t v667 = (int64_t) v541;

      ;
      const int64_t v668 = 1;

      ;
      const int64_t v669 = 0;

      ;
      int64_t v670 = v667 / v58;

      ;
      bool v671 = v667 < v669;

      ;
      bool v672 = v58 < v669;

      ;
      bool v673 = v671 == v672;

      ;
      int64_t v674 = v667 % v58 != v669 && v671 != v672 ? v670 - v668 : v670;

      ;
      int64_t v675 = v674 % v45;

      ;
      int64_t v676 = v675 < v35 ? (int64_t) ((uint64_t) v675 + (uint64_t) v45) : v675;

      ;
      v666 = (int32_t) v676;
    } else {
      v666 = v655;
    };

    ;

    ;
    int32_t v677;
    if (v531 == v60) {

      ;
      int64_t v678 = (int64_t) v541;

      ;
      const int64_t v679 = 1;

      ;
      const int64_t v680 = 0;

      ;
      int64_t v681 = v678 / v30;

      ;
      bool v682 = v678 < v680;

      ;
      bool v683 = v30 < v680;

      ;
      bool v684 = v682 == v683;

      ;
      int64_t v685 = v678 % v30 != v680 && v682 != v683 ? v681 - v679 : v681;

      ;
      int64_t v686 = v685 % v45;

      ;
      int64_t v687 = v686 < v35 ? (int64_t) ((uint64_t) v686 + (uint64_t) v45) : v686;

      ;
      v677 = (int32_t) v687;
    } else {
      v677 = v666;
    };

    ;

    ;
    int32_t v688;
    if (v531 == v62) {

      ;
      int64_t v689 = (int64_t) v541;

      ;
      const int64_t v690 = 1;

      ;
      const int64_t v691 = 0;

      ;
      int64_t v692 = v689 / v61;

      ;
      bool v693 = v689 < v691;

      ;
      bool v694 = v61 < v691;

      ;
      bool v695 = v693 == v694;

      ;
      int64_t v696 = v689 % v61 != v691 && v693 != v694 ? v692 - v690 : v692;

      ;
      int64_t v697 = v696 % v45;

      ;
      int64_t v698 = v697 < v35 ? (int64_t) ((uint64_t) v697 + (uint64_t) v45) : v697;

      ;
      v688 = (int32_t) v698;
    } else {
      v688 = v677;
    };

    ;

    ;
    int32_t v699;
    if (v531 == v64) {

      ;
      int64_t v700 = (int64_t) v541;

      ;
      const int64_t v701 = 1;

      ;
      const int64_t v702 = 0;

      ;
      int64_t v703 = v700 / v63;

      ;
      bool v704 = v700 < v702;

      ;
      bool v705 = v63 < v702;

      ;
      bool v706 = v704 == v705;

      ;
      int64_t v707 = v700 % v63 != v702 && v704 != v705 ? v703 - v701 : v703;

      ;
      int64_t v708 = v707 % v45;

      ;
      int64_t v709 = v708 < v35 ? (int64_t) ((uint64_t) v708 + (uint64_t) v45) : v708;

      ;
      v699 = (int32_t) v709;
    } else {
      v699 = v688;
    };

    ;

    ;
    int32_t v710;
    if (v531 == v49) {

      ;
      int64_t v711 = (int64_t) v541;

      ;
      const int64_t v712 = 1;

      ;
      const int64_t v713 = 0;

      ;
      int64_t v714 = v711 / v65;

      ;
      bool v715 = v711 < v713;

      ;
      bool v716 = v65 < v713;

      ;
      bool v717 = v715 == v716;

      ;
      int64_t v718 = v711 % v65 != v713 && v715 != v716 ? v714 - v712 : v714;

      ;
      int64_t v719 = v718 % v45;

      ;
      int64_t v720 = v719 < v35 ? (int64_t) ((uint64_t) v719 + (uint64_t) v45) : v719;

      ;
      v710 = (int32_t) v720;
    } else {
      v710 = v699;
    };

    ;

    ;
    int32_t v721;
    if (v531 == v67) {

      ;
      int64_t v722 = (int64_t) v541;

      ;
      const int64_t v723 = 1;

      ;
      const int64_t v724 = 0;

      ;
      int64_t v725 = v722 / v66;

      ;
      bool v726 = v722 < v724;

      ;
      bool v727 = v66 < v724;

      ;
      bool v728 = v726 == v727;

      ;
      int64_t v729 = v722 % v66 != v724 && v726 != v727 ? v725 - v723 : v725;

      ;
      int64_t v730 = v729 % v45;

      ;
      int64_t v731 = v730 < v35 ? (int64_t) ((uint64_t) v730 + (uint64_t) v45) : v730;

      ;
      v721 = (int32_t) v731;
    } else {
      v721 = v710;
    };

    ;

    ;
    int32_t v732;
    if (v531 == v69) {

      ;
      int64_t v733 = (int64_t) v541;

      ;
      const int64_t v734 = 1;

      ;
      const int64_t v735 = 0;

      ;
      int64_t v736 = v733 / v68;

      ;
      bool v737 = v733 < v735;

      ;
      bool v738 = v68 < v735;

      ;
      bool v739 = v737 == v738;

      ;
      int64_t v740 = v733 % v68 != v735 && v737 != v738 ? v736 - v734 : v736;

      ;
      int64_t v741 = v740 % v45;

      ;
      int64_t v742 = v741 < v35 ? (int64_t) ((uint64_t) v741 + (uint64_t) v45) : v741;

      ;
      v732 = (int32_t) v742;
    } else {
      v732 = v721;
    };

    ;

    ;
    int32_t v743;
    if (v531 == v71) {

      ;
      int64_t v744 = (int64_t) v541;

      ;
      const int64_t v745 = 1;

      ;
      const int64_t v746 = 0;

      ;
      int64_t v747 = v744 / v70;

      ;
      bool v748 = v744 < v746;

      ;
      bool v749 = v70 < v746;

      ;
      bool v750 = v748 == v749;

      ;
      int64_t v751 = v744 % v70 != v746 && v748 != v749 ? v747 - v745 : v747;

      ;
      int64_t v752 = v751 % v45;

      ;
      int64_t v753 = v752 < v35 ? (int64_t) ((uint64_t) v752 + (uint64_t) v45) : v752;

      ;
      v743 = (int32_t) v753;
    } else {
      v743 = v732;
    };

    ;
    int64_t v754 = (int64_t) v743;

    ;

      ;
      Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v755 = Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v28, v26);

      ;
      uint64_t v756 = (uint64_t) v21;
      TASSIGN(v755, v756 + kv_bank);

      ;
      int64_t v757 = (int64_t) ((uint64_t) v29 - (uint64_t) v540);

      ;
      int64_t v758 = v757 < v35 ? v35 : v757;

      ;
      int64_t v759 = v758 < v28 ? v758 : v28;

      ;
      if (v759 > v35) {

        ;
        int32_t v760 = (v6)[v528];

        ;
        int64_t v761 = (int64_t) v760;

        ;
        int64_t v762 = (int64_t) ((uint64_t) v761 + (uint64_t) v25);

        ;
        int64_t v763 = v762 < v29 ? v762 : v29;

        ;
        int64_t v764 = (int64_t) ((uint64_t) v761 - (uint64_t) v763);

        ;
        int64_t v765 = (int64_t) ((uint64_t) v764 + (uint64_t) v25);

        ;
        int64_t v766 = (int64_t) ((uint64_t) v763 - (uint64_t) v540);

        ;
        int64_t v767 = v766 < v35 ? v35 : v766;

        ;
        int64_t v768 = v767 < v759 ? v767 : v759;

        ;
        int64_t v769 = (int64_t) ((uint64_t) v765 + (uint64_t) v540) % v29;

        ;
        int64_t v770 = v769 < v35 ? (int64_t) ((uint64_t) v769 + (uint64_t) v29) : v769;

        ;
        int64_t v771 = (int64_t) ((uint64_t) v29 - (uint64_t) v770);

        ;
        int64_t v772 = v771 < v768 ? v771 : v768;

        ;
        if (v772 > v35) {

          ;
          int64_t v773 = (int64_t) ((uint64_t) v528 * (uint64_t) v29);

          ;
          int32_t v774 = (v7)[(int64_t) ((uint64_t) v773 + (uint64_t) v540)];

          ;
          int64_t v775 = (int64_t) v774;

          ;
          int64_t v776 = v775 < v35 ? v35 : v775;

          ;
          Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v777 = Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v772);

          ;
          uint64_t v778 = (uint64_t) v21;
          TASSIGN(v777, v778 + kv_bank);

          ;
          int64_t v779 = v776 < v35 ? v35 : v776;

          ;
          const int64_t v780 = 0;

          ;
          __gm__ bfloat16_t* v781 = PTOAS__GLOBAL_TENSOR_DATA(v89);

          ;
          const int64_t v782 = 1;

          ;
          const int64_t v783 = 1;

          ;
          const int64_t v784 = 1;

          ;
          int64_t v785 = v772 * v26;

          ;
          int64_t v786 = v784 * v785;

          ;
          pto::Shape<1, 1, 1, -1, 512> v787 = pto::Shape<1, 1, 1, -1, 512>(v782, v783, v784, v772, v26);

          ;
          pto::Stride<-1, -1, -1, -1, -1> v788 = pto::Stride<-1, -1, -1, -1, -1>(v783 * v786, v786, v785, v26, v25);

          ;
          GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v789 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v781 + (v780 + v779 * v26 + v35 * v25), v787, v788);
          TLOAD(v777, v789);
        };

        ;
        if (v771 < v768) {

          ;
          int64_t v790 = (int64_t) ((uint64_t) v540 + (uint64_t) v771);

          ;
          int64_t v791 = (int64_t) ((uint64_t) v528 * (uint64_t) v29);

          ;
          int32_t v792 = (v7)[(int64_t) ((uint64_t) v791 + (uint64_t) v790)];

          ;
          int64_t v793 = (int64_t) v792;

          ;
          int64_t v794 = v793 < v35 ? v35 : v793;

          ;
          int64_t v795 = (int64_t) ((uint64_t) v768 - (uint64_t) v771);

          ;
          int64_t v796 = (int64_t) ((uint64_t) v771 * (uint64_t) v19);

          ;
          int64_t v797 = (int64_t) ((uint64_t) v796 + (uint64_t) v21);

          ;
          Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v798 = Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v795);

          ;
          uint64_t v799 = (uint64_t) v797;
          TASSIGN(v798, v799 + kv_bank);

          ;
          int64_t v800 = v794 < v35 ? v35 : v794;

          ;
          const int64_t v801 = 0;

          ;
          __gm__ bfloat16_t* v802 = PTOAS__GLOBAL_TENSOR_DATA(v89);

          ;
          const int64_t v803 = 1;

          ;
          const int64_t v804 = 1;

          ;
          const int64_t v805 = 1;

          ;
          int64_t v806 = v795 * v26;

          ;
          int64_t v807 = v805 * v806;

          ;
          pto::Shape<1, 1, 1, -1, 512> v808 = pto::Shape<1, 1, 1, -1, 512>(v803, v804, v805, v795, v26);

          ;
          pto::Stride<-1, -1, -1, -1, -1> v809 = pto::Stride<-1, -1, -1, -1, -1>(v804 * v807, v807, v806, v26, v25);

          ;
          GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v810 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v802 + (v801 + v800 * v26 + v35 * v25), v808, v809);
          TLOAD(v798, v810);
        };

        ;
        int64_t v811 = (int64_t) ((uint64_t) v759 - (uint64_t) v768);

        ;
        if (v811 > v35) {

          ;
          int64_t v812 = (int64_t) ((uint64_t) v768 * (uint64_t) v19);

          ;
          int64_t v813 = (int64_t) ((uint64_t) v812 + (uint64_t) v21);

          ;
          Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v814 = Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v811);

          ;
          uint64_t v815 = (uint64_t) v813;
          TASSIGN(v814, v815 + kv_bank);

          ;
          const int64_t v816 = 0;

          ;
          __gm__ bfloat16_t* v817 = PTOAS__GLOBAL_TENSOR_DATA(v89);

          ;
          const int64_t v818 = 1;

          ;
          const int64_t v819 = 1;

          ;
          const int64_t v820 = 1;

          ;
          int64_t v821 = v811 * v26;

          ;
          int64_t v822 = v820 * v821;

          ;
          pto::Shape<1, 1, 1, -1, 512> v823 = pto::Shape<1, 1, 1, -1, 512>(v818, v819, v820, v811, v26);

          ;
          pto::Stride<-1, -1, -1, -1, -1> v824 = pto::Stride<-1, -1, -1, -1, -1>(v819 * v822, v822, v821, v26, v25);

          ;
          GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v825 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v817 + (v816 + v35 * v26 + v35 * v25), v823, v824);
          TLOAD(v814, v825);
        };
      };
      for (int64_t v826 = v759; v826 < v28; v826 += v25) {

        ;
        int64_t v827 = (int64_t) ((uint64_t) v540 + (uint64_t) v826);

        ;
        int64_t v828 = (int64_t) ((uint64_t) v827 - (uint64_t) v29);

        ;
        if (v828 < v26) {

          ;
          int64_t v829 = (int64_t) ((uint64_t) v528 * (uint64_t) v26);

          ;
          int32_t v830 = (v9)[(int64_t) ((uint64_t) v829 + (uint64_t) v828)];

          ;
          int64_t v831 = (int64_t) v830;

          ;
          if (v831 >= v35) {

            ;
            const int64_t v832 = 1;

            ;
            const int64_t v833 = 0;

            ;
            int64_t v834 = v831 / v28;

            ;
            bool v835 = v831 < v833;

            ;
            bool v836 = v28 < v833;

            ;
            bool v837 = v835 == v836;

            ;
            int64_t v838 = v831 % v28 != v833 && v835 != v836 ? v834 - v832 : v834;

            ;
            int64_t v839 = (int64_t) ((uint64_t) v538 * (uint64_t) v30);

            ;
            int32_t v840 = (v10)[(int64_t) ((uint64_t) v839 + (uint64_t) v838)];

            ;
            int64_t v841 = (int64_t) ((uint64_t) ((int64_t) v840) * (uint64_t) v28);

            ;
            int64_t v842 = v831 % v28;

            ;
            int64_t v843 = v842 < v35 ? (int64_t) ((uint64_t) v842 + (uint64_t) v28) : v842;

            ;
            int64_t v844 = (int64_t) ((uint64_t) v841 + (uint64_t) v843);

            ;
            int64_t v845 = (int64_t) ((uint64_t) v826 * (uint64_t) v19);

            ;
            int64_t v846 = (int64_t) ((uint64_t) v845 + (uint64_t) v21);

            ;
            Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, 1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v847;

            ;
            uint64_t v848 = (uint64_t) v846;
            TASSIGN(v847, v848 + kv_bank);

            ;
            int64_t v849 = v844 < v35 ? v35 : v844;

            ;
            __gm__ bfloat16_t* v850 = PTOAS__GLOBAL_TENSOR_DATA(v98);

            ;
            const int64_t v851 = 0;

            ;
            const int64_t v852 = 512;

            ;
            pto::Shape<1, 1, 1, 1, 512> v853 = pto::Shape<1, 1, 1, 1, 512>();

            ;
            pto::Stride<512, 512, 512, 512, 1> v854 = pto::Stride<512, 512, 512, 512, 1>();

            ;
            GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<512, 512, 512, 512, 1>, pto::Layout::ND> v855 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<512, 512, 512, 512, 1>, pto::Layout::ND>(v850 + (v851 + v849 * v852), v853, v854);
            TLOAD(v847, v855);
          } else {

            ;
            int64_t v856 = (int64_t) ((uint64_t) v826 * (uint64_t) v19);

            ;
            int64_t v857 = (int64_t) ((uint64_t) v856 + (uint64_t) v21);

            ;
            Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, 1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v858;

            ;
            uint64_t v859 = (uint64_t) v857;
            TASSIGN(v858, v859 + kv_bank);

            ;
            __gm__ bfloat16_t* v860 = PTOAS__GLOBAL_TENSOR_DATA(v89);

            ;
            pto::Shape<1, 1, 1, 1, 512> v861 = pto::Shape<1, 1, 1, 1, 512>();

            ;
            pto::Stride<512, 512, 512, 512, 1> v862 = pto::Stride<512, 512, 512, 512, 1>();

            ;
            GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<512, 512, 512, 512, 1>, pto::Layout::ND> v863 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<512, 512, 512, 512, 1>, pto::Layout::ND>(v860, v861, v862);
            TLOAD(v858, v863);
          };
        } else {

          ;
          int64_t v864 = (int64_t) ((uint64_t) v826 * (uint64_t) v19);

          ;
          int64_t v865 = (int64_t) ((uint64_t) v864 + (uint64_t) v21);

          ;
          Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, 1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v866;

          ;
          uint64_t v867 = (uint64_t) v865;
          TASSIGN(v866, v867 + kv_bank);

          ;
          __gm__ bfloat16_t* v868 = PTOAS__GLOBAL_TENSOR_DATA(v89);

          ;
          pto::Shape<1, 1, 1, 1, 512> v869 = pto::Shape<1, 1, 1, 1, 512>();

          ;
          pto::Stride<512, 512, 512, 512, 1> v870 = pto::Stride<512, 512, 512, 512, 1>();

          ;
          GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<512, 512, 512, 512, 1>, pto::Layout::ND> v871 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<512, 512, 512, 512, 1>, pto::Layout::ND>(v868, v869, v870);
          TLOAD(v866, v871);
        };
      };

      ;
      int64_t v872 = (int64_t) ((uint64_t) v528 * (uint64_t) v50);

      ;
      int64_t v873 = (int64_t) ((uint64_t) v872 + (uint64_t) v14);

      ;
      Tile<TileType::Mat, bfloat16_t, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v874 = Tile<TileType::Mat, bfloat16_t, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v48, v26);

      ;
      uint64_t v875 = (uint64_t) v22;
      TASSIGN(v874, v875);

      ;
      int64_t v876 = v873 < v35 ? v35 : v873;

      ;
      __gm__ bfloat16_t* v877 = PTOAS__GLOBAL_TENSOR_DATA(v106);

      ;
      const int64_t v878 = 0;

      ;
      const int64_t v879 = 512;

      ;
      pto::Shape<1, 1, 1, 8, 512> v880 = pto::Shape<1, 1, 1, 8, 512>();

      ;
      pto::Stride<4096, 4096, 4096, 512, 1> v881 = pto::Stride<4096, 4096, 4096, 512, 1>();

      ;
      GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 8, 512>, pto::Stride<4096, 4096, 4096, 512, 1>, pto::Layout::ND> v882 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 8, 512>, pto::Stride<4096, 4096, 4096, 512, 1>, pto::Layout::ND>(v877 + (v878 + v876 * v879), v880, v881);
      if (step==0) TLOAD(v874, v882);
      set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

      ;
      Tile<TileType::Mat, bfloat16_t, 512, 32, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v883 = Tile<TileType::Mat, bfloat16_t, 512, 32, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v26, v28);

      ;
      uint64_t v884 = (uint64_t) v21;
      TASSIGN(v883, v884 + kv_bank);

      ;
      Tile<TileType::Left, bfloat16_t, 16, 512, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v885 = Tile<TileType::Left, bfloat16_t, 16, 512, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v48, v26);

      ;
      uint64_t v886 = 16384;
      TASSIGN(v885, v886);
      wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
      wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
      if (step==0) TMOV(v885, v874);

      ;
      Tile<TileType::Right, bfloat16_t, 512, 32, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v887 = Tile<TileType::Right, bfloat16_t, 512, 32, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v26, v28);

      ;
      uint64_t v888 = (uint64_t) v23;
      TASSIGN(v887, v888);
      TMOV(v887, v883);
      set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

      ;
      Tile<TileType::Acc, float, 16, 32, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Normal> v889 = Tile<TileType::Acc, float, 16, 32, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Normal>(v48, v28);

      ;
      uint64_t v890 = (uint64_t) v23;
      TASSIGN(v889, v890);
      wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
      wait_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
      TMATMUL(v889, v885, v887);
      set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
      wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
      TPUSH<TPipe<0, Direction::DIR_BOTH, 2048, 2, 2, true>, Tile<TileType::Acc, float, 16, 32, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Normal>, TileSplitAxis::TILE_NO_SPLIT>(v119, v889);
      set_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
      }
      if (step>0) {
        const int64_t pending=step-1;
        const int64_t item=cohort_csa_item(v4, cohort_lo, v120+pending*12);
        const int64_t v531=item%20;
        const int64_t v539=(item/20)*v72;
        TASSIGN(v107, static_cast<uint64_t>(v21+65536*(pending%2)));

      ;
      const int32_t v891 = 16;

      ;
      const int32_t v892 = 32;

      ;
      Tile<TileType::Mat, bfloat16_t, 16, 32, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v893 = Tile<TileType::Mat, bfloat16_t, 16, 32, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v891, v892);
      v893.SetValidShape(v48, v28);
      TPOP<TPipe<0, Direction::DIR_BOTH, 2048, 2, 2, true>, Tile<TileType::Mat, bfloat16_t, 16, 32, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>, TileSplitAxis::TILE_NO_SPLIT>(v119, v893);
      set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);

      ;
      Tile<TileType::Left, bfloat16_t, 16, 32, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v894 = Tile<TileType::Left, bfloat16_t, 16, 32, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v48, v28);

      ;
      uint64_t v895 = (uint64_t) v23;
      TASSIGN(v894, v895);
      wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
      wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
      TMOV(v894, v893);
      TFREE<TPipe<0, Direction::DIR_BOTH, 2048, 2, 2, true>, TileSplitAxis::TILE_NO_SPLIT>(v119);

      ;
      Tile<TileType::Right, bfloat16_t, 32, 512, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v896 = Tile<TileType::Right, bfloat16_t, 32, 512, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v28, v26);

      ;
      uint64_t v897 = (uint64_t) v23;
      TASSIGN(v896, v897);
      TMOV(v896, v107);
      set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
      if (pending<3) set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);

      ;
      Tile<TileType::Acc, float, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Normal> v898 = Tile<TileType::Acc, float, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Normal>(v48, v26);

      ;
      uint64_t v899 = (uint64_t) v23;
      TASSIGN(v898, v899);
      wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
      wait_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
      TMATMUL(v898, v894, v896);
      set_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);

      ;
      int64_t v900 = (int64_t) ((uint64_t) v531 * (uint64_t) v49);

      ;
      int64_t v901 = (int64_t) ((uint64_t) v539 + (uint64_t) v900);

      ;
      int64_t v902 = v901 < v35 ? v35 : v901;

      ;
      __gm__ float* v903 = PTOAS__GLOBAL_TENSOR_DATA(v80);

      ;
      const int64_t v904 = 0;

      ;
      const int64_t v905 = 512;

      ;
      pto::Shape<1, 1, 1, 8, 512> v906 = pto::Shape<1, 1, 1, 8, 512>();

      ;
      pto::Stride<4096, 4096, 4096, 512, 1> v907 = pto::Stride<4096, 4096, 4096, 512, 1>();

      ;
      GlobalTensor<float, pto::Shape<1, 1, 1, 8, 512>, pto::Stride<4096, 4096, 4096, 512, 1>, pto::Layout::ND> v908 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 512>, pto::Stride<4096, 4096, 4096, 512, 1>, pto::Layout::ND>(v903 + (v904 + v902 * v905), v906, v907);
      wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
      TSTORE(v908, v898);
      set_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
      }
    }
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
    pipe_barrier(PIPE_ALL);
    return;
  }
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
  for (int64_t v129 = v35; v129 < 5; v129 += v25) {
    const int64_t v131 = v120 + v129 * 12;
    int64_t v143 = cohort_csa_item(v4, cohort_lo, v131);

    ;
    const int64_t v521 = 1;

    ;
    const int64_t v522 = 0;

    ;
    int64_t v523 = v143 / v43;

    ;
    int64_t v524 = v143 % v43;

    ;
    bool v525 = v143 < v522;

    ;
    bool v526 = v43 < v522;

    ;
    bool v527 = v525 == v526;

    ;
    int64_t v528 = v524 != v522 && v525 != v526 ? v523 - v521 : v523;

    ;
    int64_t v529 = (int64_t) ((uint64_t) v528 * (uint64_t) v43);

    ;
    uint64_t v530 = (uint64_t) v143;

    ;
    int64_t v531 = (int64_t) (v530 - (uint64_t) v529);

    ;
    const int64_t v532 = 1;

    ;
    const int64_t v533 = 0;

    ;
    int64_t v534 = v528 / v27;

    ;
    bool v535 = v528 < v533;

    ;
    bool v536 = v27 < v533;

    ;
    bool v537 = v535 == v536;

    ;
    int64_t v538 = v528 % v27 != v533 && v535 != v536 ? v534 - v532 : v534;

    ;
    int64_t v539 = (int64_t) ((uint64_t) v528 * (uint64_t) v72);

    ;
    int64_t v540 = (int64_t) ((uint64_t) v531 * (uint64_t) v28);

    ;
    int32_t v541 = (v4)[(int64_t) ((uint64_t) v528 * (uint64_t) v28)];

    ;

    ;
    int32_t v542;
    if (v531 == v35) {

      ;
      int64_t v543 = (int64_t) v541 % v45;

      ;
      int64_t v544 = v543 < v35 ? (int64_t) ((uint64_t) v543 + (uint64_t) v45) : v543;

      ;
      v542 = (int32_t) v544;
    } else {
      v542 = v42;
    };

    ;

    ;
    int32_t v545;
    if (v531 == v25) {

      ;
      int64_t v546 = (int64_t) v541;

      ;
      const int64_t v547 = 1;

      ;
      const int64_t v548 = 0;

      ;
      int64_t v549 = v546 / v45;

      ;
      bool v550 = v546 < v548;

      ;
      bool v551 = v45 < v548;

      ;
      bool v552 = v550 == v551;

      ;
      int64_t v553 = v546 % v45 != v548 && v550 != v551 ? v549 - v547 : v549;

      ;
      int64_t v554 = v553 % v45;

      ;
      int64_t v555 = v554 < v35 ? (int64_t) ((uint64_t) v554 + (uint64_t) v45) : v554;

      ;
      v545 = (int32_t) v555;
    } else {
      v545 = v542;
    };

    ;

    ;
    int32_t v556;
    if (v531 == v45) {

      ;
      int64_t v557 = (int64_t) v541;

      ;
      const int64_t v558 = 1;

      ;
      const int64_t v559 = 0;

      ;
      int64_t v560 = v557 / v47;

      ;
      bool v561 = v557 < v559;

      ;
      bool v562 = v47 < v559;

      ;
      bool v563 = v561 == v562;

      ;
      int64_t v564 = v557 % v47 != v559 && v561 != v562 ? v560 - v558 : v560;

      ;
      int64_t v565 = v564 % v45;

      ;
      int64_t v566 = v565 < v35 ? (int64_t) ((uint64_t) v565 + (uint64_t) v45) : v565;

      ;
      v556 = (int32_t) v566;
    } else {
      v556 = v545;
    };

    ;

    ;
    int32_t v567;
    if (v531 == v46) {

      ;
      int64_t v568 = (int64_t) v541;

      ;
      const int64_t v569 = 1;

      ;
      const int64_t v570 = 0;

      ;
      int64_t v571 = v568 / v48;

      ;
      bool v572 = v568 < v570;

      ;
      bool v573 = v48 < v570;

      ;
      bool v574 = v572 == v573;

      ;
      int64_t v575 = v568 % v48 != v570 && v572 != v573 ? v571 - v569 : v571;

      ;
      int64_t v576 = v575 % v45;

      ;
      int64_t v577 = v576 < v35 ? (int64_t) ((uint64_t) v576 + (uint64_t) v45) : v576;

      ;
      v567 = (int32_t) v577;
    } else {
      v567 = v556;
    };

    ;

    ;
    int32_t v578;
    if (v531 == v47) {

      ;
      int64_t v579 = (int64_t) v541;

      ;
      const int64_t v580 = 1;

      ;
      const int64_t v581 = 0;

      ;
      int64_t v582 = v579 / v49;

      ;
      bool v583 = v579 < v581;

      ;
      bool v584 = v49 < v581;

      ;
      bool v585 = v583 == v584;

      ;
      int64_t v586 = v579 % v49 != v581 && v583 != v584 ? v582 - v580 : v582;

      ;
      int64_t v587 = v586 % v45;

      ;
      int64_t v588 = v587 < v35 ? (int64_t) ((uint64_t) v587 + (uint64_t) v45) : v587;

      ;
      v578 = (int32_t) v588;
    } else {
      v578 = v567;
    };

    ;

    ;
    int32_t v589;
    if (v531 == v34) {

      ;
      int64_t v590 = (int64_t) v541;

      ;
      const int64_t v591 = 1;

      ;
      const int64_t v592 = 0;

      ;
      int64_t v593 = v590 / v28;

      ;
      bool v594 = v590 < v592;

      ;
      bool v595 = v28 < v592;

      ;
      bool v596 = v594 == v595;

      ;
      int64_t v597 = v590 % v28 != v592 && v594 != v595 ? v593 - v591 : v593;

      ;
      int64_t v598 = v597 % v45;

      ;
      int64_t v599 = v598 < v35 ? (int64_t) ((uint64_t) v598 + (uint64_t) v45) : v598;

      ;
      v589 = (int32_t) v599;
    } else {
      v589 = v578;
    };

    ;

    ;
    int32_t v600;
    if (v531 == v27) {

      ;
      int64_t v601 = (int64_t) v541;

      ;
      const int64_t v602 = 1;

      ;
      const int64_t v603 = 0;

      ;
      int64_t v604 = v601 / v50;

      ;
      bool v605 = v601 < v603;

      ;
      bool v606 = v50 < v603;

      ;
      bool v607 = v605 == v606;

      ;
      int64_t v608 = v601 % v50 != v603 && v605 != v606 ? v604 - v602 : v604;

      ;
      int64_t v609 = v608 % v45;

      ;
      int64_t v610 = v609 < v35 ? (int64_t) ((uint64_t) v609 + (uint64_t) v45) : v609;

      ;
      v600 = (int32_t) v610;
    } else {
      v600 = v589;
    };

    ;

    ;
    int32_t v611;
    if (v531 == v51) {

      ;
      int64_t v612 = (int64_t) v541;

      ;
      const int64_t v613 = 1;

      ;
      const int64_t v614 = 0;

      ;
      int64_t v615 = v612 / v29;

      ;
      bool v616 = v612 < v614;

      ;
      bool v617 = v29 < v614;

      ;
      bool v618 = v616 == v617;

      ;
      int64_t v619 = v612 % v29 != v614 && v616 != v617 ? v615 - v613 : v615;

      ;
      int64_t v620 = v619 % v45;

      ;
      int64_t v621 = v620 < v35 ? (int64_t) ((uint64_t) v620 + (uint64_t) v45) : v620;

      ;
      v611 = (int32_t) v621;
    } else {
      v611 = v600;
    };

    ;

    ;
    int32_t v622;
    if (v531 == v48) {

      ;
      int64_t v623 = (int64_t) v541;

      ;
      const int64_t v624 = 1;

      ;
      const int64_t v625 = 0;

      ;
      int64_t v626 = v623 / v52;

      ;
      bool v627 = v623 < v625;

      ;
      bool v628 = v52 < v625;

      ;
      bool v629 = v627 == v628;

      ;
      int64_t v630 = v623 % v52 != v625 && v627 != v628 ? v626 - v624 : v626;

      ;
      int64_t v631 = v630 % v45;

      ;
      int64_t v632 = v631 < v35 ? (int64_t) ((uint64_t) v631 + (uint64_t) v45) : v631;

      ;
      v622 = (int32_t) v632;
    } else {
      v622 = v611;
    };

    ;

    ;
    int32_t v633;
    if (v531 == v53) {

      ;
      int64_t v634 = (int64_t) v541;

      ;
      const int64_t v635 = 1;

      ;
      const int64_t v636 = 0;

      ;
      int64_t v637 = v634 / v26;

      ;
      bool v638 = v634 < v636;

      ;
      bool v639 = v26 < v636;

      ;
      bool v640 = v638 == v639;

      ;
      int64_t v641 = v634 % v26 != v636 && v638 != v639 ? v637 - v635 : v637;

      ;
      int64_t v642 = v641 % v45;

      ;
      int64_t v643 = v642 < v35 ? (int64_t) ((uint64_t) v642 + (uint64_t) v45) : v642;

      ;
      v633 = (int32_t) v643;
    } else {
      v633 = v622;
    };

    ;

    ;
    int32_t v644;
    if (v531 == v55) {

      ;
      int64_t v645 = (int64_t) v541;

      ;
      const int64_t v646 = 1;

      ;
      const int64_t v647 = 0;

      ;
      int64_t v648 = v645 / v54;

      ;
      bool v649 = v645 < v647;

      ;
      bool v650 = v54 < v647;

      ;
      bool v651 = v649 == v650;

      ;
      int64_t v652 = v645 % v54 != v647 && v649 != v650 ? v648 - v646 : v648;

      ;
      int64_t v653 = v652 % v45;

      ;
      int64_t v654 = v653 < v35 ? (int64_t) ((uint64_t) v653 + (uint64_t) v45) : v653;

      ;
      v644 = (int32_t) v654;
    } else {
      v644 = v633;
    };

    ;

    ;
    int32_t v655;
    if (v531 == v57) {

      ;
      int64_t v656 = (int64_t) v541;

      ;
      const int64_t v657 = 1;

      ;
      const int64_t v658 = 0;

      ;
      int64_t v659 = v656 / v56;

      ;
      bool v660 = v656 < v658;

      ;
      bool v661 = v56 < v658;

      ;
      bool v662 = v660 == v661;

      ;
      int64_t v663 = v656 % v56 != v658 && v660 != v661 ? v659 - v657 : v659;

      ;
      int64_t v664 = v663 % v45;

      ;
      int64_t v665 = v664 < v35 ? (int64_t) ((uint64_t) v664 + (uint64_t) v45) : v664;

      ;
      v655 = (int32_t) v665;
    } else {
      v655 = v644;
    };

    ;

    ;
    int32_t v666;
    if (v531 == v59) {

      ;
      int64_t v667 = (int64_t) v541;

      ;
      const int64_t v668 = 1;

      ;
      const int64_t v669 = 0;

      ;
      int64_t v670 = v667 / v58;

      ;
      bool v671 = v667 < v669;

      ;
      bool v672 = v58 < v669;

      ;
      bool v673 = v671 == v672;

      ;
      int64_t v674 = v667 % v58 != v669 && v671 != v672 ? v670 - v668 : v670;

      ;
      int64_t v675 = v674 % v45;

      ;
      int64_t v676 = v675 < v35 ? (int64_t) ((uint64_t) v675 + (uint64_t) v45) : v675;

      ;
      v666 = (int32_t) v676;
    } else {
      v666 = v655;
    };

    ;

    ;
    int32_t v677;
    if (v531 == v60) {

      ;
      int64_t v678 = (int64_t) v541;

      ;
      const int64_t v679 = 1;

      ;
      const int64_t v680 = 0;

      ;
      int64_t v681 = v678 / v30;

      ;
      bool v682 = v678 < v680;

      ;
      bool v683 = v30 < v680;

      ;
      bool v684 = v682 == v683;

      ;
      int64_t v685 = v678 % v30 != v680 && v682 != v683 ? v681 - v679 : v681;

      ;
      int64_t v686 = v685 % v45;

      ;
      int64_t v687 = v686 < v35 ? (int64_t) ((uint64_t) v686 + (uint64_t) v45) : v686;

      ;
      v677 = (int32_t) v687;
    } else {
      v677 = v666;
    };

    ;

    ;
    int32_t v688;
    if (v531 == v62) {

      ;
      int64_t v689 = (int64_t) v541;

      ;
      const int64_t v690 = 1;

      ;
      const int64_t v691 = 0;

      ;
      int64_t v692 = v689 / v61;

      ;
      bool v693 = v689 < v691;

      ;
      bool v694 = v61 < v691;

      ;
      bool v695 = v693 == v694;

      ;
      int64_t v696 = v689 % v61 != v691 && v693 != v694 ? v692 - v690 : v692;

      ;
      int64_t v697 = v696 % v45;

      ;
      int64_t v698 = v697 < v35 ? (int64_t) ((uint64_t) v697 + (uint64_t) v45) : v697;

      ;
      v688 = (int32_t) v698;
    } else {
      v688 = v677;
    };

    ;

    ;
    int32_t v699;
    if (v531 == v64) {

      ;
      int64_t v700 = (int64_t) v541;

      ;
      const int64_t v701 = 1;

      ;
      const int64_t v702 = 0;

      ;
      int64_t v703 = v700 / v63;

      ;
      bool v704 = v700 < v702;

      ;
      bool v705 = v63 < v702;

      ;
      bool v706 = v704 == v705;

      ;
      int64_t v707 = v700 % v63 != v702 && v704 != v705 ? v703 - v701 : v703;

      ;
      int64_t v708 = v707 % v45;

      ;
      int64_t v709 = v708 < v35 ? (int64_t) ((uint64_t) v708 + (uint64_t) v45) : v708;

      ;
      v699 = (int32_t) v709;
    } else {
      v699 = v688;
    };

    ;

    ;
    int32_t v710;
    if (v531 == v49) {

      ;
      int64_t v711 = (int64_t) v541;

      ;
      const int64_t v712 = 1;

      ;
      const int64_t v713 = 0;

      ;
      int64_t v714 = v711 / v65;

      ;
      bool v715 = v711 < v713;

      ;
      bool v716 = v65 < v713;

      ;
      bool v717 = v715 == v716;

      ;
      int64_t v718 = v711 % v65 != v713 && v715 != v716 ? v714 - v712 : v714;

      ;
      int64_t v719 = v718 % v45;

      ;
      int64_t v720 = v719 < v35 ? (int64_t) ((uint64_t) v719 + (uint64_t) v45) : v719;

      ;
      v710 = (int32_t) v720;
    } else {
      v710 = v699;
    };

    ;

    ;
    int32_t v721;
    if (v531 == v67) {

      ;
      int64_t v722 = (int64_t) v541;

      ;
      const int64_t v723 = 1;

      ;
      const int64_t v724 = 0;

      ;
      int64_t v725 = v722 / v66;

      ;
      bool v726 = v722 < v724;

      ;
      bool v727 = v66 < v724;

      ;
      bool v728 = v726 == v727;

      ;
      int64_t v729 = v722 % v66 != v724 && v726 != v727 ? v725 - v723 : v725;

      ;
      int64_t v730 = v729 % v45;

      ;
      int64_t v731 = v730 < v35 ? (int64_t) ((uint64_t) v730 + (uint64_t) v45) : v730;

      ;
      v721 = (int32_t) v731;
    } else {
      v721 = v710;
    };

    ;

    ;
    int32_t v732;
    if (v531 == v69) {

      ;
      int64_t v733 = (int64_t) v541;

      ;
      const int64_t v734 = 1;

      ;
      const int64_t v735 = 0;

      ;
      int64_t v736 = v733 / v68;

      ;
      bool v737 = v733 < v735;

      ;
      bool v738 = v68 < v735;

      ;
      bool v739 = v737 == v738;

      ;
      int64_t v740 = v733 % v68 != v735 && v737 != v738 ? v736 - v734 : v736;

      ;
      int64_t v741 = v740 % v45;

      ;
      int64_t v742 = v741 < v35 ? (int64_t) ((uint64_t) v741 + (uint64_t) v45) : v741;

      ;
      v732 = (int32_t) v742;
    } else {
      v732 = v721;
    };

    ;

    ;
    int32_t v743;
    if (v531 == v71) {

      ;
      int64_t v744 = (int64_t) v541;

      ;
      const int64_t v745 = 1;

      ;
      const int64_t v746 = 0;

      ;
      int64_t v747 = v744 / v70;

      ;
      bool v748 = v744 < v746;

      ;
      bool v749 = v70 < v746;

      ;
      bool v750 = v748 == v749;

      ;
      int64_t v751 = v744 % v70 != v746 && v748 != v749 ? v747 - v745 : v747;

      ;
      int64_t v752 = v751 % v45;

      ;
      int64_t v753 = v752 < v35 ? (int64_t) ((uint64_t) v752 + (uint64_t) v45) : v752;

      ;
      v743 = (int32_t) v753;
    } else {
      v743 = v732;
    };

    ;
    int64_t v754 = (int64_t) v743;

    ;
    if (v754 > v35) {

      ;
      Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v755 = Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v28, v26);

      ;
      uint64_t v756 = (uint64_t) v21;
      TASSIGN(v755, v756);

      ;
      int64_t v757 = (int64_t) ((uint64_t) v29 - (uint64_t) v540);

      ;
      int64_t v758 = v757 < v35 ? v35 : v757;

      ;
      int64_t v759 = v758 < v28 ? v758 : v28;

      ;
      wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
      if (v759 > v35) {

        ;
        int32_t v760 = (v6)[v528];

        ;
        int64_t v761 = (int64_t) v760;

        ;
        int64_t v762 = (int64_t) ((uint64_t) v761 + (uint64_t) v25);

        ;
        int64_t v763 = v762 < v29 ? v762 : v29;

        ;
        int64_t v764 = (int64_t) ((uint64_t) v761 - (uint64_t) v763);

        ;
        int64_t v765 = (int64_t) ((uint64_t) v764 + (uint64_t) v25);

        ;
        int64_t v766 = (int64_t) ((uint64_t) v763 - (uint64_t) v540);

        ;
        int64_t v767 = v766 < v35 ? v35 : v766;

        ;
        int64_t v768 = v767 < v759 ? v767 : v759;

        ;
        int64_t v769 = (int64_t) ((uint64_t) v765 + (uint64_t) v540) % v29;

        ;
        int64_t v770 = v769 < v35 ? (int64_t) ((uint64_t) v769 + (uint64_t) v29) : v769;

        ;
        int64_t v771 = (int64_t) ((uint64_t) v29 - (uint64_t) v770);

        ;
        int64_t v772 = v771 < v768 ? v771 : v768;

        ;
        if (v772 > v35) {

          ;
          int64_t v773 = (int64_t) ((uint64_t) v528 * (uint64_t) v29);

          ;
          int32_t v774 = (v7)[(int64_t) ((uint64_t) v773 + (uint64_t) v540)];

          ;
          int64_t v775 = (int64_t) v774;

          ;
          int64_t v776 = v775 < v35 ? v35 : v775;

          ;
          Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v777 = Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v772);

          ;
          uint64_t v778 = (uint64_t) v21;
          TASSIGN(v777, v778);

          ;
          int64_t v779 = v776 < v35 ? v35 : v776;

          ;
          const int64_t v780 = 0;

          ;
          __gm__ bfloat16_t* v781 = PTOAS__GLOBAL_TENSOR_DATA(v89);

          ;
          const int64_t v782 = 1;

          ;
          const int64_t v783 = 1;

          ;
          const int64_t v784 = 1;

          ;
          int64_t v785 = v772 * v26;

          ;
          int64_t v786 = v784 * v785;

          ;
          pto::Shape<1, 1, 1, -1, 512> v787 = pto::Shape<1, 1, 1, -1, 512>(v782, v783, v784, v772, v26);

          ;
          pto::Stride<-1, -1, -1, -1, -1> v788 = pto::Stride<-1, -1, -1, -1, -1>(v783 * v786, v786, v785, v26, v25);

          ;
          GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v789 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v781 + (v780 + v779 * v26 + v35 * v25), v787, v788);
          TLOAD(v777, v789);
        };

        ;
        if (v771 < v768) {

          ;
          int64_t v790 = (int64_t) ((uint64_t) v540 + (uint64_t) v771);

          ;
          int64_t v791 = (int64_t) ((uint64_t) v528 * (uint64_t) v29);

          ;
          int32_t v792 = (v7)[(int64_t) ((uint64_t) v791 + (uint64_t) v790)];

          ;
          int64_t v793 = (int64_t) v792;

          ;
          int64_t v794 = v793 < v35 ? v35 : v793;

          ;
          int64_t v795 = (int64_t) ((uint64_t) v768 - (uint64_t) v771);

          ;
          int64_t v796 = (int64_t) ((uint64_t) v771 * (uint64_t) v19);

          ;
          int64_t v797 = (int64_t) ((uint64_t) v796 + (uint64_t) v21);

          ;
          Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v798 = Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v795);

          ;
          uint64_t v799 = (uint64_t) v797;
          TASSIGN(v798, v799);

          ;
          int64_t v800 = v794 < v35 ? v35 : v794;

          ;
          const int64_t v801 = 0;

          ;
          __gm__ bfloat16_t* v802 = PTOAS__GLOBAL_TENSOR_DATA(v89);

          ;
          const int64_t v803 = 1;

          ;
          const int64_t v804 = 1;

          ;
          const int64_t v805 = 1;

          ;
          int64_t v806 = v795 * v26;

          ;
          int64_t v807 = v805 * v806;

          ;
          pto::Shape<1, 1, 1, -1, 512> v808 = pto::Shape<1, 1, 1, -1, 512>(v803, v804, v805, v795, v26);

          ;
          pto::Stride<-1, -1, -1, -1, -1> v809 = pto::Stride<-1, -1, -1, -1, -1>(v804 * v807, v807, v806, v26, v25);

          ;
          GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v810 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v802 + (v801 + v800 * v26 + v35 * v25), v808, v809);
          TLOAD(v798, v810);
        };

        ;
        int64_t v811 = (int64_t) ((uint64_t) v759 - (uint64_t) v768);

        ;
        if (v811 > v35) {

          ;
          int64_t v812 = (int64_t) ((uint64_t) v768 * (uint64_t) v19);

          ;
          int64_t v813 = (int64_t) ((uint64_t) v812 + (uint64_t) v21);

          ;
          Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v814 = Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, -1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v811);

          ;
          uint64_t v815 = (uint64_t) v813;
          TASSIGN(v814, v815);

          ;
          const int64_t v816 = 0;

          ;
          __gm__ bfloat16_t* v817 = PTOAS__GLOBAL_TENSOR_DATA(v89);

          ;
          const int64_t v818 = 1;

          ;
          const int64_t v819 = 1;

          ;
          const int64_t v820 = 1;

          ;
          int64_t v821 = v811 * v26;

          ;
          int64_t v822 = v820 * v821;

          ;
          pto::Shape<1, 1, 1, -1, 512> v823 = pto::Shape<1, 1, 1, -1, 512>(v818, v819, v820, v811, v26);

          ;
          pto::Stride<-1, -1, -1, -1, -1> v824 = pto::Stride<-1, -1, -1, -1, -1>(v819 * v822, v822, v821, v26, v25);

          ;
          GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v825 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v817 + (v816 + v35 * v26 + v35 * v25), v823, v824);
          TLOAD(v814, v825);
        };
      };
      for (int64_t v826 = v759; v826 < v28; v826 += v25) {

        ;
        int64_t v827 = (int64_t) ((uint64_t) v540 + (uint64_t) v826);

        ;
        int64_t v828 = (int64_t) ((uint64_t) v827 - (uint64_t) v29);

        ;
        if (v828 < v26) {

          ;
          int64_t v829 = (int64_t) ((uint64_t) v528 * (uint64_t) v26);

          ;
          int32_t v830 = (v9)[(int64_t) ((uint64_t) v829 + (uint64_t) v828)];

          ;
          int64_t v831 = (int64_t) v830;

          ;
          if (v831 >= v35) {

            ;
            const int64_t v832 = 1;

            ;
            const int64_t v833 = 0;

            ;
            int64_t v834 = v831 / v28;

            ;
            bool v835 = v831 < v833;

            ;
            bool v836 = v28 < v833;

            ;
            bool v837 = v835 == v836;

            ;
            int64_t v838 = v831 % v28 != v833 && v835 != v836 ? v834 - v832 : v834;

            ;
            int64_t v839 = (int64_t) ((uint64_t) v538 * (uint64_t) v30);

            ;
            int32_t v840 = (v10)[(int64_t) ((uint64_t) v839 + (uint64_t) v838)];

            ;
            int64_t v841 = (int64_t) ((uint64_t) ((int64_t) v840) * (uint64_t) v28);

            ;
            int64_t v842 = v831 % v28;

            ;
            int64_t v843 = v842 < v35 ? (int64_t) ((uint64_t) v842 + (uint64_t) v28) : v842;

            ;
            int64_t v844 = (int64_t) ((uint64_t) v841 + (uint64_t) v843);

            ;
            int64_t v845 = (int64_t) ((uint64_t) v826 * (uint64_t) v19);

            ;
            int64_t v846 = (int64_t) ((uint64_t) v845 + (uint64_t) v21);

            ;
            Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, 1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v847;

            ;
            uint64_t v848 = (uint64_t) v846;
            TASSIGN(v847, v848);

            ;
            int64_t v849 = v844 < v35 ? v35 : v844;

            ;
            __gm__ bfloat16_t* v850 = PTOAS__GLOBAL_TENSOR_DATA(v98);

            ;
            const int64_t v851 = 0;

            ;
            const int64_t v852 = 512;

            ;
            pto::Shape<1, 1, 1, 1, 512> v853 = pto::Shape<1, 1, 1, 1, 512>();

            ;
            pto::Stride<512, 512, 512, 512, 1> v854 = pto::Stride<512, 512, 512, 512, 1>();

            ;
            GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<512, 512, 512, 512, 1>, pto::Layout::ND> v855 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<512, 512, 512, 512, 1>, pto::Layout::ND>(v850 + (v851 + v849 * v852), v853, v854);
            TLOAD(v847, v855);
          } else {

            ;
            int64_t v856 = (int64_t) ((uint64_t) v826 * (uint64_t) v19);

            ;
            int64_t v857 = (int64_t) ((uint64_t) v856 + (uint64_t) v21);

            ;
            Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, 1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v858;

            ;
            uint64_t v859 = (uint64_t) v857;
            TASSIGN(v858, v859);

            ;
            __gm__ bfloat16_t* v860 = PTOAS__GLOBAL_TENSOR_DATA(v89);

            ;
            pto::Shape<1, 1, 1, 1, 512> v861 = pto::Shape<1, 1, 1, 1, 512>();

            ;
            pto::Stride<512, 512, 512, 512, 1> v862 = pto::Stride<512, 512, 512, 512, 1>();

            ;
            GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<512, 512, 512, 512, 1>, pto::Layout::ND> v863 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<512, 512, 512, 512, 1>, pto::Layout::ND>(v860, v861, v862);
            TLOAD(v858, v863);
          };
        } else {

          ;
          int64_t v864 = (int64_t) ((uint64_t) v826 * (uint64_t) v19);

          ;
          int64_t v865 = (int64_t) ((uint64_t) v864 + (uint64_t) v21);

          ;
          Tile<TileType::Mat, bfloat16_t, 32, 512, BLayout::ColMajor, 1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v866;

          ;
          uint64_t v867 = (uint64_t) v865;
          TASSIGN(v866, v867);

          ;
          __gm__ bfloat16_t* v868 = PTOAS__GLOBAL_TENSOR_DATA(v89);

          ;
          pto::Shape<1, 1, 1, 1, 512> v869 = pto::Shape<1, 1, 1, 1, 512>();

          ;
          pto::Stride<512, 512, 512, 512, 1> v870 = pto::Stride<512, 512, 512, 512, 1>();

          ;
          GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<512, 512, 512, 512, 1>, pto::Layout::ND> v871 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<512, 512, 512, 512, 1>, pto::Layout::ND>(v868, v869, v870);
          TLOAD(v866, v871);
        };
      };

      ;
      int64_t v872 = (int64_t) ((uint64_t) v528 * (uint64_t) v50);

      ;
      int64_t v873 = (int64_t) ((uint64_t) v872 + (uint64_t) v14);

      ;
      Tile<TileType::Mat, bfloat16_t, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v874 = Tile<TileType::Mat, bfloat16_t, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v48, v26);

      ;
      uint64_t v875 = (uint64_t) v22;
      TASSIGN(v874, v875);

      ;
      int64_t v876 = v873 < v35 ? v35 : v873;

      ;
      __gm__ bfloat16_t* v877 = PTOAS__GLOBAL_TENSOR_DATA(v106);

      ;
      const int64_t v878 = 0;

      ;
      const int64_t v879 = 512;

      ;
      pto::Shape<1, 1, 1, 8, 512> v880 = pto::Shape<1, 1, 1, 8, 512>();

      ;
      pto::Stride<4096, 4096, 4096, 512, 1> v881 = pto::Stride<4096, 4096, 4096, 512, 1>();

      ;
      GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 8, 512>, pto::Stride<4096, 4096, 4096, 512, 1>, pto::Layout::ND> v882 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 8, 512>, pto::Stride<4096, 4096, 4096, 512, 1>, pto::Layout::ND>(v877 + (v878 + v876 * v879), v880, v881);
      TLOAD(v874, v882);
      set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

      ;
      Tile<TileType::Mat, bfloat16_t, 512, 32, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v883 = Tile<TileType::Mat, bfloat16_t, 512, 32, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v26, v28);

      ;
      uint64_t v884 = (uint64_t) v21;
      TASSIGN(v883, v884);

      ;
      Tile<TileType::Left, bfloat16_t, 16, 512, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v885 = Tile<TileType::Left, bfloat16_t, 16, 512, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v48, v26);

      ;
      uint64_t v886 = (uint64_t) v23;
      TASSIGN(v885, v886);
      wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
      wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
      TMOV(v885, v874);

      ;
      Tile<TileType::Right, bfloat16_t, 512, 32, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v887 = Tile<TileType::Right, bfloat16_t, 512, 32, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v26, v28);

      ;
      uint64_t v888 = (uint64_t) v23;
      TASSIGN(v887, v888);
      TMOV(v887, v883);
      set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

      ;
      Tile<TileType::Acc, float, 16, 32, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Normal> v889 = Tile<TileType::Acc, float, 16, 32, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Normal>(v48, v28);

      ;
      uint64_t v890 = (uint64_t) v23;
      TASSIGN(v889, v890);
      wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
      wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
      TMATMUL(v889, v885, v887);
      set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
      wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
      TPUSH<TPipe<0, Direction::DIR_BOTH, 2048, 2, 2, true>, Tile<TileType::Acc, float, 16, 32, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Normal>, TileSplitAxis::TILE_NO_SPLIT>(v119, v889);
      set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);

      ;
      const int32_t v891 = 16;

      ;
      const int32_t v892 = 32;

      ;
      Tile<TileType::Mat, bfloat16_t, 16, 32, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v893 = Tile<TileType::Mat, bfloat16_t, 16, 32, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v891, v892);
      v893.SetValidShape(v48, v28);
      TPOP<TPipe<0, Direction::DIR_BOTH, 2048, 2, 2, true>, Tile<TileType::Mat, bfloat16_t, 16, 32, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>, TileSplitAxis::TILE_NO_SPLIT>(v119, v893);
      set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);

      ;
      Tile<TileType::Left, bfloat16_t, 16, 32, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v894 = Tile<TileType::Left, bfloat16_t, 16, 32, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v48, v28);

      ;
      uint64_t v895 = (uint64_t) v23;
      TASSIGN(v894, v895);
      wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
      wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
      TMOV(v894, v893);
      TFREE<TPipe<0, Direction::DIR_BOTH, 2048, 2, 2, true>, TileSplitAxis::TILE_NO_SPLIT>(v119);

      ;
      Tile<TileType::Right, bfloat16_t, 32, 512, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v896 = Tile<TileType::Right, bfloat16_t, 32, 512, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v28, v26);

      ;
      uint64_t v897 = (uint64_t) v23;
      TASSIGN(v896, v897);
      TMOV(v896, v107);
      set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
      set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);

      ;
      Tile<TileType::Acc, float, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Normal> v898 = Tile<TileType::Acc, float, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Normal>(v48, v26);

      ;
      uint64_t v899 = (uint64_t) v23;
      TASSIGN(v898, v899);
      wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
      wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
      TMATMUL(v898, v894, v896);
      set_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);

      ;
      int64_t v900 = (int64_t) ((uint64_t) v531 * (uint64_t) v49);

      ;
      int64_t v901 = (int64_t) ((uint64_t) v539 + (uint64_t) v900);

      ;
      int64_t v902 = v901 < v35 ? v35 : v901;

      ;
      __gm__ float* v903 = PTOAS__GLOBAL_TENSOR_DATA(v80);

      ;
      const int64_t v904 = 0;

      ;
      const int64_t v905 = 512;

      ;
      pto::Shape<1, 1, 1, 8, 512> v906 = pto::Shape<1, 1, 1, 8, 512>();

      ;
      pto::Stride<4096, 4096, 4096, 512, 1> v907 = pto::Stride<4096, 4096, 4096, 512, 1>();

      ;
      GlobalTensor<float, pto::Shape<1, 1, 1, 8, 512>, pto::Stride<4096, 4096, 4096, 512, 1>, pto::Layout::ND> v908 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 512>, pto::Stride<4096, 4096, 4096, 512, 1>, pto::Layout::ND>(v903 + (v904 + v902 * v905), v906, v907);
      wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
      TSTORE(v908, v898);
      set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    };
  }
  wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
  #endif // __DAV_CUBE__

  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}

static __aicore__ void qk_pv_1_aiv(__gm__ float* v1, __gm__ float* v2, __gm__ float* v3, __gm__ int32_t* v4, __gm__ float* v5, __gm__ int32_t* v6, __gm__ int32_t* v7, __gm__ bfloat16_t* v8, __gm__ int32_t* v9, __gm__ int32_t* v10, __gm__ bfloat16_t* v11, __gm__ bfloat16_t* v12, __gm__ float* v13, int64_t v14, int64_t v15, int64_t v16, int32_t v17, int32_t v18, int32_t v19) {
  using T = float;

  #if defined(__DAV_VEC__)
  set_mask_norm();
  set_vector_mask(-1, -1);
  const bool v20 = false;

  const int64_t v21 = 4096;

  const int64_t v22 = 6400;

  const int64_t v23 = 4224;

  const int64_t v24 = 6272;

  const int64_t v25 = 6336;

  const int64_t v26 = 1920;

  const int64_t v27 = 1;

  const int64_t v28 = 512;

  const int64_t v29 = 6;

  const int64_t v30 = 32;

  const int64_t v31 = 640;

  const int64_t v32 = 128;

  const int64_t v33 = 8192;

  const int64_t v34 = 0;

  const int64_t v35 = 23;

  const int64_t v36 = 24;

  const int64_t v37 = 5;

  const int64_t v38 = 33;

  const int64_t v39 = 65;

  const int64_t v40 = 97;

  const int64_t v41 = 129;

  const int64_t v42 = 161;

  const int64_t v43 = 120;

  const int32_t v44 = 0;

  const int64_t v45 = 20;

  const int64_t v46 = -1;

  const int64_t v47 = 2;

  const int64_t v48 = 3;

  const int64_t v49 = 4;

  const int64_t v50 = 8;

  const int64_t v51 = 16;

  const int64_t v52 = 64;

  const int64_t v53 = 7;

  const int64_t v54 = 256;

  const int64_t v55 = 9;

  const int64_t v56 = 1024;

  const int64_t v57 = 10;

  const int64_t v58 = 2048;

  const int64_t v59 = 11;

  const int64_t v60 = 4096;

  const int64_t v61 = 12;

  const int64_t v62 = 13;

  const int64_t v63 = 16384;

  const int64_t v64 = 14;

  const int64_t v65 = 32768;

  const int64_t v66 = 15;

  const int64_t v67 = 65536;

  const int64_t v68 = 131072;

  const int64_t v69 = 17;

  const int64_t v70 = 262144;

  const int64_t v71 = 18;

  const int64_t v72 = 524288;

  const int64_t v73 = 19;

  const int64_t v74 = 320;

  const float v75 = 0.0441941731f;

  const float v76 = 0.0f;

  const float v77 = -3.00000001E+38f;

  const int64_t v78 = 1;

  const int64_t v79 = 1;

  const int64_t v80 = 1;

  int64_t v81 = v26 * v27;

  int64_t v82 = v80 * v81;

  pto::Shape<1, 1, 1, -1, -1> v83 = pto::Shape<1, 1, 1, -1, -1>(v78, v79, v80, v26, v27);

  pto::Stride<-1, -1, -1, -1, -1> v84 = pto::Stride<-1, -1, -1, -1, -1>(v79 * v82, v82, v81, v27, v26);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::DN> v85 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::DN>(v1, v83, v84);

  const int64_t v86 = 1;

  const int64_t v87 = 1;

  const int64_t v88 = 1;

  int64_t v89 = v26 * v27;

  int64_t v90 = v88 * v89;

  pto::Shape<1, 1, 1, -1, -1> v91 = pto::Shape<1, 1, 1, -1, -1>(v86, v87, v88, v26, v27);

  pto::Stride<-1, -1, -1, -1, -1> v92 = pto::Stride<-1, -1, -1, -1, -1>(v87 * v90, v90, v89, v27, v26);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::DN> v93 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::DN>(v2, v91, v92);

  const int64_t v94 = 1;

  const int64_t v95 = 1;

  const int64_t v96 = 1;

  int64_t v97 = v26 * v28;

  int64_t v98 = v96 * v97;

  pto::Shape<1, 1, 1, -1, -1> v99 = pto::Shape<1, 1, 1, -1, -1>(v94, v95, v96, v26, v28);

  pto::Stride<-1, -1, -1, -1, -1> v100 = pto::Stride<-1, -1, -1, -1, -1>(v95 * v98, v98, v97, v28, v27);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v101 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v3, v99, v100);

  const int64_t v102 = 1;

  const int64_t v103 = 1;

  const int64_t v104 = 1;

  int64_t v105 = v29 * v31;

  int64_t v106 = v104 * v105;

  pto::Shape<1, 1, 1, -1, -1> v107 = pto::Shape<1, 1, 1, -1, -1>(v102, v103, v104, v29, v31);

  pto::Stride<-1, -1, -1, -1, -1> v108 = pto::Stride<-1, -1, -1, -1, -1>(v103 * v106, v106, v105, v31, v27);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v109 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v5, v107, v108);
  auto v110 = TPipe<0, Direction::DIR_BOTH, 2048, 2, 2, true>(v13, v44, v44);

  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
  if ((int64_t) v19 == v34) {

    ;
    int64_t v111 = (int64_t) v17;

    ;
    int64_t v112 = (int64_t) ((uint64_t) v35 - (uint64_t) v111);

    ;
    const int64_t v113 = 1;

    ;
    const int64_t v114 = 0;

    ;
    int64_t v115 = v112 / v36;

    ;
    bool v116 = v112 < v114;

    ;
    bool v117 = v36 < v114;

    ;
    bool v118 = v116 == v117;

    ;
    int64_t v119 = v112 % v36 != v114 && v116 != v117 ? v115 - v113 : v115;

    ;
    for (int64_t v120 = v34; v120 < 5; v120 += v27) {
      const int64_t v122 = v111 + v120 * 12;
      int64_t v134 = cohort_csa_item(v4, cohort_lo, v122);

      ;
      const int64_t v512 = 1;

      ;
      const int64_t v513 = 0;

      ;
      int64_t v514 = v134 / v45;

      ;
      int64_t v515 = v134 % v45;

      ;
      bool v516 = v134 < v513;

      ;
      bool v517 = v45 < v513;

      ;
      bool v518 = v516 == v517;

      ;
      int64_t v519 = v515 != v513 && v516 != v517 ? v514 - v512 : v514;

      ;
      int64_t v520 = (int64_t) ((uint64_t) v519 * (uint64_t) v45);

      ;
      uint64_t v521 = (uint64_t) v134;

      ;
      int64_t v522 = (int64_t) (v521 - (uint64_t) v520);

      ;
      int64_t v523 = (int64_t) ((uint64_t) v519 * (uint64_t) v74);

      ;
      int64_t v524 = (int64_t) ((uint64_t) v522 * (uint64_t) v30);

      ;
      Tile<TileType::Vec, float, 1, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v525 = Tile<TileType::Vec, float, 1, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v30);

      ;
      uint64_t v526 = (uint64_t) v21;
      TASSIGN(v525, v526);

      ;
      int64_t v527 = v519 < v34 ? v34 : v519;

      ;
      int64_t v528 = v524 < v34 ? v34 : v524;

      ;
      __gm__ float* v529 = PTOAS__GLOBAL_TENSOR_DATA(v109);

      ;
      const int64_t v530 = 0;

      ;
      const int64_t v531 = 640;

      ;
      pto::Shape<1, 1, 1, 1, 32> v532 = pto::Shape<1, 1, 1, 1, 32>();

      ;
      pto::Stride<640, 640, 640, 640, 1> v533 = pto::Stride<640, 640, 640, 640, 1>();

      ;
      GlobalTensor<float, pto::Shape<1, 1, 1, 1, 32>, pto::Stride<640, 640, 640, 640, 1>, pto::Layout::ND> v534 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 32>, pto::Stride<640, 640, 640, 640, 1>, pto::Layout::ND>(v529 + (v530 + v527 * v531 + v528), v532, v533);
      wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
      TLOAD(v525, v534);

      ;
      int32_t v535 = (v4)[(int64_t) ((uint64_t) v519 * (uint64_t) v30)];

      ;

      ;
      int32_t v536;
      if (v522 == v34) {

        ;
        int64_t v537 = (int64_t) v535 % v47;

        ;
        int64_t v538 = v537 < v34 ? (int64_t) ((uint64_t) v537 + (uint64_t) v47) : v537;

        ;
        v536 = (int32_t) v538;
      } else {
        v536 = v44;
      };

      ;

      ;
      int32_t v539;
      if (v522 == v27) {

        ;
        int64_t v540 = (int64_t) v535;

        ;
        const int64_t v541 = 1;

        ;
        const int64_t v542 = 0;

        ;
        int64_t v543 = v540 / v47;

        ;
        bool v544 = v540 < v542;

        ;
        bool v545 = v47 < v542;

        ;
        bool v546 = v544 == v545;

        ;
        int64_t v547 = v540 % v47 != v542 && v544 != v545 ? v543 - v541 : v543;

        ;
        int64_t v548 = v547 % v47;

        ;
        int64_t v549 = v548 < v34 ? (int64_t) ((uint64_t) v548 + (uint64_t) v47) : v548;

        ;
        v539 = (int32_t) v549;
      } else {
        v539 = v536;
      };

      ;

      ;
      int32_t v550;
      if (v522 == v47) {

        ;
        int64_t v551 = (int64_t) v535;

        ;
        const int64_t v552 = 1;

        ;
        const int64_t v553 = 0;

        ;
        int64_t v554 = v551 / v49;

        ;
        bool v555 = v551 < v553;

        ;
        bool v556 = v49 < v553;

        ;
        bool v557 = v555 == v556;

        ;
        int64_t v558 = v551 % v49 != v553 && v555 != v556 ? v554 - v552 : v554;

        ;
        int64_t v559 = v558 % v47;

        ;
        int64_t v560 = v559 < v34 ? (int64_t) ((uint64_t) v559 + (uint64_t) v47) : v559;

        ;
        v550 = (int32_t) v560;
      } else {
        v550 = v539;
      };

      ;

      ;
      int32_t v561;
      if (v522 == v48) {

        ;
        int64_t v562 = (int64_t) v535;

        ;
        const int64_t v563 = 1;

        ;
        const int64_t v564 = 0;

        ;
        int64_t v565 = v562 / v50;

        ;
        bool v566 = v562 < v564;

        ;
        bool v567 = v50 < v564;

        ;
        bool v568 = v566 == v567;

        ;
        int64_t v569 = v562 % v50 != v564 && v566 != v567 ? v565 - v563 : v565;

        ;
        int64_t v570 = v569 % v47;

        ;
        int64_t v571 = v570 < v34 ? (int64_t) ((uint64_t) v570 + (uint64_t) v47) : v570;

        ;
        v561 = (int32_t) v571;
      } else {
        v561 = v550;
      };

      ;

      ;
      int32_t v572;
      if (v522 == v49) {

        ;
        int64_t v573 = (int64_t) v535;

        ;
        const int64_t v574 = 1;

        ;
        const int64_t v575 = 0;

        ;
        int64_t v576 = v573 / v51;

        ;
        bool v577 = v573 < v575;

        ;
        bool v578 = v51 < v575;

        ;
        bool v579 = v577 == v578;

        ;
        int64_t v580 = v573 % v51 != v575 && v577 != v578 ? v576 - v574 : v576;

        ;
        int64_t v581 = v580 % v47;

        ;
        int64_t v582 = v581 < v34 ? (int64_t) ((uint64_t) v581 + (uint64_t) v47) : v581;

        ;
        v572 = (int32_t) v582;
      } else {
        v572 = v561;
      };

      ;

      ;
      int32_t v583;
      if (v522 == v37) {

        ;
        int64_t v584 = (int64_t) v535;

        ;
        const int64_t v585 = 1;

        ;
        const int64_t v586 = 0;

        ;
        int64_t v587 = v584 / v30;

        ;
        bool v588 = v584 < v586;

        ;
        bool v589 = v30 < v586;

        ;
        bool v590 = v588 == v589;

        ;
        int64_t v591 = v584 % v30 != v586 && v588 != v589 ? v587 - v585 : v587;

        ;
        int64_t v592 = v591 % v47;

        ;
        int64_t v593 = v592 < v34 ? (int64_t) ((uint64_t) v592 + (uint64_t) v47) : v592;

        ;
        v583 = (int32_t) v593;
      } else {
        v583 = v572;
      };

      ;

      ;
      int32_t v594;
      if (v522 == v29) {

        ;
        int64_t v595 = (int64_t) v535;

        ;
        const int64_t v596 = 1;

        ;
        const int64_t v597 = 0;

        ;
        int64_t v598 = v595 / v52;

        ;
        bool v599 = v595 < v597;

        ;
        bool v600 = v52 < v597;

        ;
        bool v601 = v599 == v600;

        ;
        int64_t v602 = v595 % v52 != v597 && v599 != v600 ? v598 - v596 : v598;

        ;
        int64_t v603 = v602 % v47;

        ;
        int64_t v604 = v603 < v34 ? (int64_t) ((uint64_t) v603 + (uint64_t) v47) : v603;

        ;
        v594 = (int32_t) v604;
      } else {
        v594 = v583;
      };

      ;

      ;
      int32_t v605;
      if (v522 == v53) {

        ;
        int64_t v606 = (int64_t) v535;

        ;
        const int64_t v607 = 1;

        ;
        const int64_t v608 = 0;

        ;
        int64_t v609 = v606 / v32;

        ;
        bool v610 = v606 < v608;

        ;
        bool v611 = v32 < v608;

        ;
        bool v612 = v610 == v611;

        ;
        int64_t v613 = v606 % v32 != v608 && v610 != v611 ? v609 - v607 : v609;

        ;
        int64_t v614 = v613 % v47;

        ;
        int64_t v615 = v614 < v34 ? (int64_t) ((uint64_t) v614 + (uint64_t) v47) : v614;

        ;
        v605 = (int32_t) v615;
      } else {
        v605 = v594;
      };

      ;

      ;
      int32_t v616;
      if (v522 == v50) {

        ;
        int64_t v617 = (int64_t) v535;

        ;
        const int64_t v618 = 1;

        ;
        const int64_t v619 = 0;

        ;
        int64_t v620 = v617 / v54;

        ;
        bool v621 = v617 < v619;

        ;
        bool v622 = v54 < v619;

        ;
        bool v623 = v621 == v622;

        ;
        int64_t v624 = v617 % v54 != v619 && v621 != v622 ? v620 - v618 : v620;

        ;
        int64_t v625 = v624 % v47;

        ;
        int64_t v626 = v625 < v34 ? (int64_t) ((uint64_t) v625 + (uint64_t) v47) : v625;

        ;
        v616 = (int32_t) v626;
      } else {
        v616 = v605;
      };

      ;

      ;
      int32_t v627;
      if (v522 == v55) {

        ;
        int64_t v628 = (int64_t) v535;

        ;
        const int64_t v629 = 1;

        ;
        const int64_t v630 = 0;

        ;
        int64_t v631 = v628 / v28;

        ;
        bool v632 = v628 < v630;

        ;
        bool v633 = v28 < v630;

        ;
        bool v634 = v632 == v633;

        ;
        int64_t v635 = v628 % v28 != v630 && v632 != v633 ? v631 - v629 : v631;

        ;
        int64_t v636 = v635 % v47;

        ;
        int64_t v637 = v636 < v34 ? (int64_t) ((uint64_t) v636 + (uint64_t) v47) : v636;

        ;
        v627 = (int32_t) v637;
      } else {
        v627 = v616;
      };

      ;

      ;
      int32_t v638;
      if (v522 == v57) {

        ;
        int64_t v639 = (int64_t) v535;

        ;
        const int64_t v640 = 1;

        ;
        const int64_t v641 = 0;

        ;
        int64_t v642 = v639 / v56;

        ;
        bool v643 = v639 < v641;

        ;
        bool v644 = v56 < v641;

        ;
        bool v645 = v643 == v644;

        ;
        int64_t v646 = v639 % v56 != v641 && v643 != v644 ? v642 - v640 : v642;

        ;
        int64_t v647 = v646 % v47;

        ;
        int64_t v648 = v647 < v34 ? (int64_t) ((uint64_t) v647 + (uint64_t) v47) : v647;

        ;
        v638 = (int32_t) v648;
      } else {
        v638 = v627;
      };

      ;

      ;
      int32_t v649;
      if (v522 == v59) {

        ;
        int64_t v650 = (int64_t) v535;

        ;
        const int64_t v651 = 1;

        ;
        const int64_t v652 = 0;

        ;
        int64_t v653 = v650 / v58;

        ;
        bool v654 = v650 < v652;

        ;
        bool v655 = v58 < v652;

        ;
        bool v656 = v654 == v655;

        ;
        int64_t v657 = v650 % v58 != v652 && v654 != v655 ? v653 - v651 : v653;

        ;
        int64_t v658 = v657 % v47;

        ;
        int64_t v659 = v658 < v34 ? (int64_t) ((uint64_t) v658 + (uint64_t) v47) : v658;

        ;
        v649 = (int32_t) v659;
      } else {
        v649 = v638;
      };

      ;

      ;
      int32_t v660;
      if (v522 == v61) {

        ;
        int64_t v661 = (int64_t) v535;

        ;
        const int64_t v662 = 1;

        ;
        const int64_t v663 = 0;

        ;
        int64_t v664 = v661 / v60;

        ;
        bool v665 = v661 < v663;

        ;
        bool v666 = v60 < v663;

        ;
        bool v667 = v665 == v666;

        ;
        int64_t v668 = v661 % v60 != v663 && v665 != v666 ? v664 - v662 : v664;

        ;
        int64_t v669 = v668 % v47;

        ;
        int64_t v670 = v669 < v34 ? (int64_t) ((uint64_t) v669 + (uint64_t) v47) : v669;

        ;
        v660 = (int32_t) v670;
      } else {
        v660 = v649;
      };

      ;

      ;
      int32_t v671;
      if (v522 == v62) {

        ;
        int64_t v672 = (int64_t) v535;

        ;
        const int64_t v673 = 1;

        ;
        const int64_t v674 = 0;

        ;
        int64_t v675 = v672 / v33;

        ;
        bool v676 = v672 < v674;

        ;
        bool v677 = v33 < v674;

        ;
        bool v678 = v676 == v677;

        ;
        int64_t v679 = v672 % v33 != v674 && v676 != v677 ? v675 - v673 : v675;

        ;
        int64_t v680 = v679 % v47;

        ;
        int64_t v681 = v680 < v34 ? (int64_t) ((uint64_t) v680 + (uint64_t) v47) : v680;

        ;
        v671 = (int32_t) v681;
      } else {
        v671 = v660;
      };

      ;

      ;
      int32_t v682;
      if (v522 == v64) {

        ;
        int64_t v683 = (int64_t) v535;

        ;
        const int64_t v684 = 1;

        ;
        const int64_t v685 = 0;

        ;
        int64_t v686 = v683 / v63;

        ;
        bool v687 = v683 < v685;

        ;
        bool v688 = v63 < v685;

        ;
        bool v689 = v687 == v688;

        ;
        int64_t v690 = v683 % v63 != v685 && v687 != v688 ? v686 - v684 : v686;

        ;
        int64_t v691 = v690 % v47;

        ;
        int64_t v692 = v691 < v34 ? (int64_t) ((uint64_t) v691 + (uint64_t) v47) : v691;

        ;
        v682 = (int32_t) v692;
      } else {
        v682 = v671;
      };

      ;

      ;
      int32_t v693;
      if (v522 == v66) {

        ;
        int64_t v694 = (int64_t) v535;

        ;
        const int64_t v695 = 1;

        ;
        const int64_t v696 = 0;

        ;
        int64_t v697 = v694 / v65;

        ;
        bool v698 = v694 < v696;

        ;
        bool v699 = v65 < v696;

        ;
        bool v700 = v698 == v699;

        ;
        int64_t v701 = v694 % v65 != v696 && v698 != v699 ? v697 - v695 : v697;

        ;
        int64_t v702 = v701 % v47;

        ;
        int64_t v703 = v702 < v34 ? (int64_t) ((uint64_t) v702 + (uint64_t) v47) : v702;

        ;
        v693 = (int32_t) v703;
      } else {
        v693 = v682;
      };

      ;

      ;
      int32_t v704;
      if (v522 == v51) {

        ;
        int64_t v705 = (int64_t) v535;

        ;
        const int64_t v706 = 1;

        ;
        const int64_t v707 = 0;

        ;
        int64_t v708 = v705 / v67;

        ;
        bool v709 = v705 < v707;

        ;
        bool v710 = v67 < v707;

        ;
        bool v711 = v709 == v710;

        ;
        int64_t v712 = v705 % v67 != v707 && v709 != v710 ? v708 - v706 : v708;

        ;
        int64_t v713 = v712 % v47;

        ;
        int64_t v714 = v713 < v34 ? (int64_t) ((uint64_t) v713 + (uint64_t) v47) : v713;

        ;
        v704 = (int32_t) v714;
      } else {
        v704 = v693;
      };

      ;

      ;
      int32_t v715;
      if (v522 == v69) {

        ;
        int64_t v716 = (int64_t) v535;

        ;
        const int64_t v717 = 1;

        ;
        const int64_t v718 = 0;

        ;
        int64_t v719 = v716 / v68;

        ;
        bool v720 = v716 < v718;

        ;
        bool v721 = v68 < v718;

        ;
        bool v722 = v720 == v721;

        ;
        int64_t v723 = v716 % v68 != v718 && v720 != v721 ? v719 - v717 : v719;

        ;
        int64_t v724 = v723 % v47;

        ;
        int64_t v725 = v724 < v34 ? (int64_t) ((uint64_t) v724 + (uint64_t) v47) : v724;

        ;
        v715 = (int32_t) v725;
      } else {
        v715 = v704;
      };

      ;

      ;
      int32_t v726;
      if (v522 == v71) {

        ;
        int64_t v727 = (int64_t) v535;

        ;
        const int64_t v728 = 1;

        ;
        const int64_t v729 = 0;

        ;
        int64_t v730 = v727 / v70;

        ;
        bool v731 = v727 < v729;

        ;
        bool v732 = v70 < v729;

        ;
        bool v733 = v731 == v732;

        ;
        int64_t v734 = v727 % v70 != v729 && v731 != v732 ? v730 - v728 : v730;

        ;
        int64_t v735 = v734 % v47;

        ;
        int64_t v736 = v735 < v34 ? (int64_t) ((uint64_t) v735 + (uint64_t) v47) : v735;

        ;
        v726 = (int32_t) v736;
      } else {
        v726 = v715;
      };

      ;

      ;
      int32_t v737;
      if (v522 == v73) {

        ;
        int64_t v738 = (int64_t) v535;

        ;
        const int64_t v739 = 1;

        ;
        const int64_t v740 = 0;

        ;
        int64_t v741 = v738 / v72;

        ;
        bool v742 = v738 < v740;

        ;
        bool v743 = v72 < v740;

        ;
        bool v744 = v742 == v743;

        ;
        int64_t v745 = v738 % v72 != v740 && v742 != v743 ? v741 - v739 : v741;

        ;
        int64_t v746 = v745 % v47;

        ;
        int64_t v747 = v746 < v34 ? (int64_t) ((uint64_t) v746 + (uint64_t) v47) : v746;

        ;
        v737 = (int32_t) v747;
      } else {
        v737 = v726;
      };

      ;
      int64_t v748 = (int64_t) v737;

      ;
      wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
      if (v748 > v34) {

        ;
        const int32_t v749 = 16;

        ;
        const int32_t v750 = 32;

        ;
        Tile<TileType::Vec, float, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v751 = Tile<TileType::Vec, float, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v749, v750);
        v751.SetValidShape(v51, v30);
        TPOP<TPipe<0, Direction::DIR_BOTH, 2048, 2, 2, true>, Tile<TileType::Vec, float, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, TileSplitAxis::TILE_NO_SPLIT>(v110, v751);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        ;
        Tile<TileType::Vec, float, 16, 32, BLayout::RowMajor, 8, 32, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v752;
        TRESHAPE(v752, v751);

        ;
        Tile<TileType::Vec, float, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v753 = Tile<TileType::Vec, float, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v50, v30);

        ;
        uint64_t v754 = (uint64_t) v22;
        TASSIGN(v753, v754);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        TMULS(v753, v752, v75);
        TFREE<TPipe<0, Direction::DIR_BOTH, 2048, 2, 2, true>, TileSplitAxis::TILE_NO_SPLIT>(v110);

        ;
        Tile<TileType::Vec, float, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v755 = Tile<TileType::Vec, float, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v50, v30);

        ;
        uint64_t v756 = (uint64_t) v23;
        TASSIGN(v755, v756);
        pipe_barrier(PIPE_V);
        TCOLEXPANDADD(v755, v753, v525);

        ;
        Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v757 = Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v51, v32);

        ;
        uint64_t v758 = (uint64_t) v22;
        TASSIGN(v757, v758);

        ;
        Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v759 = Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v50, v27);

        ;
        uint64_t v760 = (uint64_t) v24;
        TASSIGN(v759, v760);
        pipe_barrier(PIPE_V);
        TROWMAX(v759, v755, v757);

        ;
        Tile<TileType::Vec, float, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v761 = Tile<TileType::Vec, float, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v50, v30);

        ;
        uint64_t v762 = (uint64_t) v22;
        TASSIGN(v761, v762);
        pipe_barrier(PIPE_V);
        TROWEXPANDSUB(v761, v755, v759);

        ;
        Tile<TileType::Vec, float, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v763 = Tile<TileType::Vec, float, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v50, v30);

        ;
        uint64_t v764 = (uint64_t) v23;
        TASSIGN(v763, v764);
        pipe_barrier(PIPE_V);
        TEXP(v763, v761);

        ;
        Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v765 = Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v51, v32);

        ;
        uint64_t v766 = (uint64_t) v22;
        TASSIGN(v765, v766);

        ;
        Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v767 = Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v50, v27);

        ;
        uint64_t v768 = (uint64_t) v25;
        TASSIGN(v767, v768);
        pipe_barrier(PIPE_V);
        TROWSUM(v767, v763, v765);

        ;
        Tile<TileType::Vec, bfloat16_t, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v769 = Tile<TileType::Vec, bfloat16_t, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v50, v30);

        ;
        uint64_t v770 = (uint64_t) v22;
        TASSIGN(v769, v770);
        pipe_barrier(PIPE_V);
        RoundMode v771 = RoundMode::CAST_RINT;
        SaturationMode v772 = SaturationMode::OFF;
        TCVT(v769, v763, v771, v772);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        TPUSH<TPipe<0, Direction::DIR_BOTH, 2048, 2, 2, true>, Tile<TileType::Vec, bfloat16_t, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, TileSplitAxis::TILE_NO_SPLIT>(v110, v769);

        ;
        int64_t v773 = (int64_t) ((uint64_t) v522 * (uint64_t) v51);

        ;
        int64_t v774 = (int64_t) ((uint64_t) v523 + (uint64_t) v773);

        ;
        int64_t v775 = v774 < v34 ? v34 : v774;

        ;
        __gm__ float* v776 = PTOAS__GLOBAL_TENSOR_DATA(v93);

        ;
        const int64_t v777 = 0;

        ;
        pto::Shape<1, 1, 1, 8, 1> v778 = pto::Shape<1, 1, 1, 8, 1>();

        ;
        pto::Stride<8, 8, 8, 1, 1920> v779 = pto::Stride<8, 8, 8, 1, 1920>();

        ;
        GlobalTensor<float, pto::Shape<1, 1, 1, 8, 1>, pto::Stride<8, 8, 8, 1, 1920>, pto::Layout::DN> v780 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 1>, pto::Stride<8, 8, 8, 1, 1920>, pto::Layout::DN>(v776 + (v777 + v775), v778, v779);
        TSTORE(v780, v759);

        ;
        __gm__ float* v781 = PTOAS__GLOBAL_TENSOR_DATA(v85);

        ;
        const int64_t v782 = 0;

        ;
        pto::Shape<1, 1, 1, 8, 1> v783 = pto::Shape<1, 1, 1, 8, 1>();

        ;
        pto::Stride<8, 8, 8, 1, 1920> v784 = pto::Stride<8, 8, 8, 1, 1920>();

        ;
        GlobalTensor<float, pto::Shape<1, 1, 1, 8, 1>, pto::Stride<8, 8, 8, 1, 1920>, pto::Layout::DN> v785 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 1>, pto::Stride<8, 8, 8, 1, 1920>, pto::Layout::DN>(v781 + (v782 + v775), v783, v784);
        TSTORE(v785, v767);
      } else {

        ;
        Tile<TileType::Vec, float, 16, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v786 = Tile<TileType::Vec, float, 16, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v51, v28);

        ;
        uint64_t v787 = (uint64_t) v22;
        TASSIGN(v786, v787);
        TEXPANDS(v786, v76);

        ;
        int64_t v788 = (int64_t) ((uint64_t) v522 * (uint64_t) v51);

        ;
        int64_t v789 = (int64_t) ((uint64_t) v523 + (uint64_t) v788);

        ;
        Tile<TileType::Vec, float, 1, 16, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v790 = Tile<TileType::Vec, float, 1, 16, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v51);

        ;
        uint64_t v791 = (uint64_t) v23;
        TASSIGN(v790, v791);
        TEXPANDS(v790, v77);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);

        ;
        Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v792 = Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v51, v27);

        ;
        uint64_t v793 = (uint64_t) v23;
        TASSIGN(v792, v793);

        ;
        int64_t v794 = v789 < v34 ? v34 : v789;

        ;
        __gm__ float* v795 = PTOAS__GLOBAL_TENSOR_DATA(v93);

        ;
        const int64_t v796 = 0;

        ;
        pto::Shape<1, 1, 1, 16, 1> v797 = pto::Shape<1, 1, 1, 16, 1>();

        ;
        pto::Stride<16, 16, 16, 1, 1920> v798 = pto::Stride<16, 16, 16, 1, 1920>();

        ;
        GlobalTensor<float, pto::Shape<1, 1, 1, 16, 1>, pto::Stride<16, 16, 16, 1, 1920>, pto::Layout::DN> v799 = GlobalTensor<float, pto::Shape<1, 1, 1, 16, 1>, pto::Stride<16, 16, 16, 1, 1920>, pto::Layout::DN>(v795 + (v796 + v794), v797, v798);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        pipe_barrier(PIPE_MTE3);
        TSTORE(v799, v792);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);

        ;
        Tile<TileType::Vec, float, 1, 16, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v800 = Tile<TileType::Vec, float, 1, 16, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v51);

        ;
        uint64_t v801 = (uint64_t) v23;
        TASSIGN(v800, v801);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        TEXPANDS(v800, v76);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);

        ;
        Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v802 = Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v51, v27);

        ;
        uint64_t v803 = (uint64_t) v23;
        TASSIGN(v802, v803);

        ;
        __gm__ float* v804 = PTOAS__GLOBAL_TENSOR_DATA(v85);

        ;
        const int64_t v805 = 0;

        ;
        pto::Shape<1, 1, 1, 16, 1> v806 = pto::Shape<1, 1, 1, 16, 1>();

        ;
        pto::Stride<16, 16, 16, 1, 1920> v807 = pto::Stride<16, 16, 16, 1, 1920>();

        ;
        GlobalTensor<float, pto::Shape<1, 1, 1, 16, 1>, pto::Stride<16, 16, 16, 1, 1920>, pto::Layout::DN> v808 = GlobalTensor<float, pto::Shape<1, 1, 1, 16, 1>, pto::Stride<16, 16, 16, 1, 1920>, pto::Layout::DN>(v804 + (v805 + v794), v806, v807);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        TSTORE(v808, v802);

        ;
        __gm__ float* v809 = PTOAS__GLOBAL_TENSOR_DATA(v101);

        ;
        const int64_t v810 = 0;

        ;
        const int64_t v811 = 512;

        ;
        pto::Shape<1, 1, 1, 16, 512> v812 = pto::Shape<1, 1, 1, 16, 512>();

        ;
        pto::Stride<8192, 8192, 8192, 512, 1> v813 = pto::Stride<8192, 8192, 8192, 512, 1>();

        ;
        GlobalTensor<float, pto::Shape<1, 1, 1, 16, 512>, pto::Stride<8192, 8192, 8192, 512, 1>, pto::Layout::ND> v814 = GlobalTensor<float, pto::Shape<1, 1, 1, 16, 512>, pto::Stride<8192, 8192, 8192, 512, 1>, pto::Layout::ND>(v809 + (v810 + v794 * v811), v812, v813);
        TSTORE(v814, v786);
      };
      set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
      set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    };
  } else {

    ;
    int64_t v815 = (int64_t) v17;

    ;
    int64_t v816 = (int64_t) ((uint64_t) v35 - (uint64_t) v815);

    ;
    const int64_t v817 = 1;

    ;
    const int64_t v818 = 0;

    ;
    int64_t v819 = v816 / v36;

    ;
    bool v820 = v816 < v818;

    ;
    bool v821 = v36 < v818;

    ;
    bool v822 = v820 == v821;

    ;
    int64_t v823 = v816 % v36 != v818 && v820 != v821 ? v819 - v817 : v819;

    ;
    for (int64_t v824 = v34; v824 < 5; v824 += v27) {
      const int64_t v826 = v815 + v824 * 12;
      int64_t v838 = cohort_csa_item(v4, cohort_lo, v826);

      ;
      const int64_t v1216 = 1;

      ;
      const int64_t v1217 = 0;

      ;
      int64_t v1218 = v838 / v45;

      ;
      int64_t v1219 = v838 % v45;

      ;
      bool v1220 = v838 < v1217;

      ;
      bool v1221 = v45 < v1217;

      ;
      bool v1222 = v1220 == v1221;

      ;
      int64_t v1223 = v1219 != v1217 && v1220 != v1221 ? v1218 - v1216 : v1218;

      ;
      int64_t v1224 = (int64_t) ((uint64_t) v1223 * (uint64_t) v45);

      ;
      uint64_t v1225 = (uint64_t) v838;

      ;
      int64_t v1226 = (int64_t) (v1225 - (uint64_t) v1224);

      ;
      Tile<TileType::Vec, float, 1, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1227 = Tile<TileType::Vec, float, 1, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v34, v34);

      ;
      uint64_t v1228 = (uint64_t) v21;
      TASSIGN(v1227, v1228);

      ;
      int32_t v1229 = (v4)[(int64_t) ((uint64_t) v1223 * (uint64_t) v30)];

      ;

      ;
      int32_t v1230;
      if (v1226 == v34) {

        ;
        int64_t v1231 = (int64_t) v1229 % v47;

        ;
        int64_t v1232 = v1231 < v34 ? (int64_t) ((uint64_t) v1231 + (uint64_t) v47) : v1231;

        ;
        v1230 = (int32_t) v1232;
      } else {
        v1230 = v44;
      };

      ;

      ;
      int32_t v1233;
      if (v1226 == v27) {

        ;
        int64_t v1234 = (int64_t) v1229;

        ;
        const int64_t v1235 = 1;

        ;
        const int64_t v1236 = 0;

        ;
        int64_t v1237 = v1234 / v47;

        ;
        bool v1238 = v1234 < v1236;

        ;
        bool v1239 = v47 < v1236;

        ;
        bool v1240 = v1238 == v1239;

        ;
        int64_t v1241 = v1234 % v47 != v1236 && v1238 != v1239 ? v1237 - v1235 : v1237;

        ;
        int64_t v1242 = v1241 % v47;

        ;
        int64_t v1243 = v1242 < v34 ? (int64_t) ((uint64_t) v1242 + (uint64_t) v47) : v1242;

        ;
        v1233 = (int32_t) v1243;
      } else {
        v1233 = v1230;
      };

      ;

      ;
      int32_t v1244;
      if (v1226 == v47) {

        ;
        int64_t v1245 = (int64_t) v1229;

        ;
        const int64_t v1246 = 1;

        ;
        const int64_t v1247 = 0;

        ;
        int64_t v1248 = v1245 / v49;

        ;
        bool v1249 = v1245 < v1247;

        ;
        bool v1250 = v49 < v1247;

        ;
        bool v1251 = v1249 == v1250;

        ;
        int64_t v1252 = v1245 % v49 != v1247 && v1249 != v1250 ? v1248 - v1246 : v1248;

        ;
        int64_t v1253 = v1252 % v47;

        ;
        int64_t v1254 = v1253 < v34 ? (int64_t) ((uint64_t) v1253 + (uint64_t) v47) : v1253;

        ;
        v1244 = (int32_t) v1254;
      } else {
        v1244 = v1233;
      };

      ;

      ;
      int32_t v1255;
      if (v1226 == v48) {

        ;
        int64_t v1256 = (int64_t) v1229;

        ;
        const int64_t v1257 = 1;

        ;
        const int64_t v1258 = 0;

        ;
        int64_t v1259 = v1256 / v50;

        ;
        bool v1260 = v1256 < v1258;

        ;
        bool v1261 = v50 < v1258;

        ;
        bool v1262 = v1260 == v1261;

        ;
        int64_t v1263 = v1256 % v50 != v1258 && v1260 != v1261 ? v1259 - v1257 : v1259;

        ;
        int64_t v1264 = v1263 % v47;

        ;
        int64_t v1265 = v1264 < v34 ? (int64_t) ((uint64_t) v1264 + (uint64_t) v47) : v1264;

        ;
        v1255 = (int32_t) v1265;
      } else {
        v1255 = v1244;
      };

      ;

      ;
      int32_t v1266;
      if (v1226 == v49) {

        ;
        int64_t v1267 = (int64_t) v1229;

        ;
        const int64_t v1268 = 1;

        ;
        const int64_t v1269 = 0;

        ;
        int64_t v1270 = v1267 / v51;

        ;
        bool v1271 = v1267 < v1269;

        ;
        bool v1272 = v51 < v1269;

        ;
        bool v1273 = v1271 == v1272;

        ;
        int64_t v1274 = v1267 % v51 != v1269 && v1271 != v1272 ? v1270 - v1268 : v1270;

        ;
        int64_t v1275 = v1274 % v47;

        ;
        int64_t v1276 = v1275 < v34 ? (int64_t) ((uint64_t) v1275 + (uint64_t) v47) : v1275;

        ;
        v1266 = (int32_t) v1276;
      } else {
        v1266 = v1255;
      };

      ;

      ;
      int32_t v1277;
      if (v1226 == v37) {

        ;
        int64_t v1278 = (int64_t) v1229;

        ;
        const int64_t v1279 = 1;

        ;
        const int64_t v1280 = 0;

        ;
        int64_t v1281 = v1278 / v30;

        ;
        bool v1282 = v1278 < v1280;

        ;
        bool v1283 = v30 < v1280;

        ;
        bool v1284 = v1282 == v1283;

        ;
        int64_t v1285 = v1278 % v30 != v1280 && v1282 != v1283 ? v1281 - v1279 : v1281;

        ;
        int64_t v1286 = v1285 % v47;

        ;
        int64_t v1287 = v1286 < v34 ? (int64_t) ((uint64_t) v1286 + (uint64_t) v47) : v1286;

        ;
        v1277 = (int32_t) v1287;
      } else {
        v1277 = v1266;
      };

      ;

      ;
      int32_t v1288;
      if (v1226 == v29) {

        ;
        int64_t v1289 = (int64_t) v1229;

        ;
        const int64_t v1290 = 1;

        ;
        const int64_t v1291 = 0;

        ;
        int64_t v1292 = v1289 / v52;

        ;
        bool v1293 = v1289 < v1291;

        ;
        bool v1294 = v52 < v1291;

        ;
        bool v1295 = v1293 == v1294;

        ;
        int64_t v1296 = v1289 % v52 != v1291 && v1293 != v1294 ? v1292 - v1290 : v1292;

        ;
        int64_t v1297 = v1296 % v47;

        ;
        int64_t v1298 = v1297 < v34 ? (int64_t) ((uint64_t) v1297 + (uint64_t) v47) : v1297;

        ;
        v1288 = (int32_t) v1298;
      } else {
        v1288 = v1277;
      };

      ;

      ;
      int32_t v1299;
      if (v1226 == v53) {

        ;
        int64_t v1300 = (int64_t) v1229;

        ;
        const int64_t v1301 = 1;

        ;
        const int64_t v1302 = 0;

        ;
        int64_t v1303 = v1300 / v32;

        ;
        bool v1304 = v1300 < v1302;

        ;
        bool v1305 = v32 < v1302;

        ;
        bool v1306 = v1304 == v1305;

        ;
        int64_t v1307 = v1300 % v32 != v1302 && v1304 != v1305 ? v1303 - v1301 : v1303;

        ;
        int64_t v1308 = v1307 % v47;

        ;
        int64_t v1309 = v1308 < v34 ? (int64_t) ((uint64_t) v1308 + (uint64_t) v47) : v1308;

        ;
        v1299 = (int32_t) v1309;
      } else {
        v1299 = v1288;
      };

      ;

      ;
      int32_t v1310;
      if (v1226 == v50) {

        ;
        int64_t v1311 = (int64_t) v1229;

        ;
        const int64_t v1312 = 1;

        ;
        const int64_t v1313 = 0;

        ;
        int64_t v1314 = v1311 / v54;

        ;
        bool v1315 = v1311 < v1313;

        ;
        bool v1316 = v54 < v1313;

        ;
        bool v1317 = v1315 == v1316;

        ;
        int64_t v1318 = v1311 % v54 != v1313 && v1315 != v1316 ? v1314 - v1312 : v1314;

        ;
        int64_t v1319 = v1318 % v47;

        ;
        int64_t v1320 = v1319 < v34 ? (int64_t) ((uint64_t) v1319 + (uint64_t) v47) : v1319;

        ;
        v1310 = (int32_t) v1320;
      } else {
        v1310 = v1299;
      };

      ;

      ;
      int32_t v1321;
      if (v1226 == v55) {

        ;
        int64_t v1322 = (int64_t) v1229;

        ;
        const int64_t v1323 = 1;

        ;
        const int64_t v1324 = 0;

        ;
        int64_t v1325 = v1322 / v28;

        ;
        bool v1326 = v1322 < v1324;

        ;
        bool v1327 = v28 < v1324;

        ;
        bool v1328 = v1326 == v1327;

        ;
        int64_t v1329 = v1322 % v28 != v1324 && v1326 != v1327 ? v1325 - v1323 : v1325;

        ;
        int64_t v1330 = v1329 % v47;

        ;
        int64_t v1331 = v1330 < v34 ? (int64_t) ((uint64_t) v1330 + (uint64_t) v47) : v1330;

        ;
        v1321 = (int32_t) v1331;
      } else {
        v1321 = v1310;
      };

      ;

      ;
      int32_t v1332;
      if (v1226 == v57) {

        ;
        int64_t v1333 = (int64_t) v1229;

        ;
        const int64_t v1334 = 1;

        ;
        const int64_t v1335 = 0;

        ;
        int64_t v1336 = v1333 / v56;

        ;
        bool v1337 = v1333 < v1335;

        ;
        bool v1338 = v56 < v1335;

        ;
        bool v1339 = v1337 == v1338;

        ;
        int64_t v1340 = v1333 % v56 != v1335 && v1337 != v1338 ? v1336 - v1334 : v1336;

        ;
        int64_t v1341 = v1340 % v47;

        ;
        int64_t v1342 = v1341 < v34 ? (int64_t) ((uint64_t) v1341 + (uint64_t) v47) : v1341;

        ;
        v1332 = (int32_t) v1342;
      } else {
        v1332 = v1321;
      };

      ;

      ;
      int32_t v1343;
      if (v1226 == v59) {

        ;
        int64_t v1344 = (int64_t) v1229;

        ;
        const int64_t v1345 = 1;

        ;
        const int64_t v1346 = 0;

        ;
        int64_t v1347 = v1344 / v58;

        ;
        bool v1348 = v1344 < v1346;

        ;
        bool v1349 = v58 < v1346;

        ;
        bool v1350 = v1348 == v1349;

        ;
        int64_t v1351 = v1344 % v58 != v1346 && v1348 != v1349 ? v1347 - v1345 : v1347;

        ;
        int64_t v1352 = v1351 % v47;

        ;
        int64_t v1353 = v1352 < v34 ? (int64_t) ((uint64_t) v1352 + (uint64_t) v47) : v1352;

        ;
        v1343 = (int32_t) v1353;
      } else {
        v1343 = v1332;
      };

      ;

      ;
      int32_t v1354;
      if (v1226 == v61) {

        ;
        int64_t v1355 = (int64_t) v1229;

        ;
        const int64_t v1356 = 1;

        ;
        const int64_t v1357 = 0;

        ;
        int64_t v1358 = v1355 / v60;

        ;
        bool v1359 = v1355 < v1357;

        ;
        bool v1360 = v60 < v1357;

        ;
        bool v1361 = v1359 == v1360;

        ;
        int64_t v1362 = v1355 % v60 != v1357 && v1359 != v1360 ? v1358 - v1356 : v1358;

        ;
        int64_t v1363 = v1362 % v47;

        ;
        int64_t v1364 = v1363 < v34 ? (int64_t) ((uint64_t) v1363 + (uint64_t) v47) : v1363;

        ;
        v1354 = (int32_t) v1364;
      } else {
        v1354 = v1343;
      };

      ;

      ;
      int32_t v1365;
      if (v1226 == v62) {

        ;
        int64_t v1366 = (int64_t) v1229;

        ;
        const int64_t v1367 = 1;

        ;
        const int64_t v1368 = 0;

        ;
        int64_t v1369 = v1366 / v33;

        ;
        bool v1370 = v1366 < v1368;

        ;
        bool v1371 = v33 < v1368;

        ;
        bool v1372 = v1370 == v1371;

        ;
        int64_t v1373 = v1366 % v33 != v1368 && v1370 != v1371 ? v1369 - v1367 : v1369;

        ;
        int64_t v1374 = v1373 % v47;

        ;
        int64_t v1375 = v1374 < v34 ? (int64_t) ((uint64_t) v1374 + (uint64_t) v47) : v1374;

        ;
        v1365 = (int32_t) v1375;
      } else {
        v1365 = v1354;
      };

      ;

      ;
      int32_t v1376;
      if (v1226 == v64) {

        ;
        int64_t v1377 = (int64_t) v1229;

        ;
        const int64_t v1378 = 1;

        ;
        const int64_t v1379 = 0;

        ;
        int64_t v1380 = v1377 / v63;

        ;
        bool v1381 = v1377 < v1379;

        ;
        bool v1382 = v63 < v1379;

        ;
        bool v1383 = v1381 == v1382;

        ;
        int64_t v1384 = v1377 % v63 != v1379 && v1381 != v1382 ? v1380 - v1378 : v1380;

        ;
        int64_t v1385 = v1384 % v47;

        ;
        int64_t v1386 = v1385 < v34 ? (int64_t) ((uint64_t) v1385 + (uint64_t) v47) : v1385;

        ;
        v1376 = (int32_t) v1386;
      } else {
        v1376 = v1365;
      };

      ;

      ;
      int32_t v1387;
      if (v1226 == v66) {

        ;
        int64_t v1388 = (int64_t) v1229;

        ;
        const int64_t v1389 = 1;

        ;
        const int64_t v1390 = 0;

        ;
        int64_t v1391 = v1388 / v65;

        ;
        bool v1392 = v1388 < v1390;

        ;
        bool v1393 = v65 < v1390;

        ;
        bool v1394 = v1392 == v1393;

        ;
        int64_t v1395 = v1388 % v65 != v1390 && v1392 != v1393 ? v1391 - v1389 : v1391;

        ;
        int64_t v1396 = v1395 % v47;

        ;
        int64_t v1397 = v1396 < v34 ? (int64_t) ((uint64_t) v1396 + (uint64_t) v47) : v1396;

        ;
        v1387 = (int32_t) v1397;
      } else {
        v1387 = v1376;
      };

      ;

      ;
      int32_t v1398;
      if (v1226 == v51) {

        ;
        int64_t v1399 = (int64_t) v1229;

        ;
        const int64_t v1400 = 1;

        ;
        const int64_t v1401 = 0;

        ;
        int64_t v1402 = v1399 / v67;

        ;
        bool v1403 = v1399 < v1401;

        ;
        bool v1404 = v67 < v1401;

        ;
        bool v1405 = v1403 == v1404;

        ;
        int64_t v1406 = v1399 % v67 != v1401 && v1403 != v1404 ? v1402 - v1400 : v1402;

        ;
        int64_t v1407 = v1406 % v47;

        ;
        int64_t v1408 = v1407 < v34 ? (int64_t) ((uint64_t) v1407 + (uint64_t) v47) : v1407;

        ;
        v1398 = (int32_t) v1408;
      } else {
        v1398 = v1387;
      };

      ;

      ;
      int32_t v1409;
      if (v1226 == v69) {

        ;
        int64_t v1410 = (int64_t) v1229;

        ;
        const int64_t v1411 = 1;

        ;
        const int64_t v1412 = 0;

        ;
        int64_t v1413 = v1410 / v68;

        ;
        bool v1414 = v1410 < v1412;

        ;
        bool v1415 = v68 < v1412;

        ;
        bool v1416 = v1414 == v1415;

        ;
        int64_t v1417 = v1410 % v68 != v1412 && v1414 != v1415 ? v1413 - v1411 : v1413;

        ;
        int64_t v1418 = v1417 % v47;

        ;
        int64_t v1419 = v1418 < v34 ? (int64_t) ((uint64_t) v1418 + (uint64_t) v47) : v1418;

        ;
        v1409 = (int32_t) v1419;
      } else {
        v1409 = v1398;
      };

      ;

      ;
      int32_t v1420;
      if (v1226 == v71) {

        ;
        int64_t v1421 = (int64_t) v1229;

        ;
        const int64_t v1422 = 1;

        ;
        const int64_t v1423 = 0;

        ;
        int64_t v1424 = v1421 / v70;

        ;
        bool v1425 = v1421 < v1423;

        ;
        bool v1426 = v70 < v1423;

        ;
        bool v1427 = v1425 == v1426;

        ;
        int64_t v1428 = v1421 % v70 != v1423 && v1425 != v1426 ? v1424 - v1422 : v1424;

        ;
        int64_t v1429 = v1428 % v47;

        ;
        int64_t v1430 = v1429 < v34 ? (int64_t) ((uint64_t) v1429 + (uint64_t) v47) : v1429;

        ;
        v1420 = (int32_t) v1430;
      } else {
        v1420 = v1409;
      };

      ;

      ;
      int32_t v1431;
      if (v1226 == v73) {

        ;
        int64_t v1432 = (int64_t) v1229;

        ;
        const int64_t v1433 = 1;

        ;
        const int64_t v1434 = 0;

        ;
        int64_t v1435 = v1432 / v72;

        ;
        bool v1436 = v1432 < v1434;

        ;
        bool v1437 = v72 < v1434;

        ;
        bool v1438 = v1436 == v1437;

        ;
        int64_t v1439 = v1432 % v72 != v1434 && v1436 != v1437 ? v1435 - v1433 : v1435;

        ;
        int64_t v1440 = v1439 % v47;

        ;
        int64_t v1441 = v1440 < v34 ? (int64_t) ((uint64_t) v1440 + (uint64_t) v47) : v1440;

        ;
        v1431 = (int32_t) v1441;
      } else {
        v1431 = v1420;
      };

      ;
      int64_t v1442 = (int64_t) v1431;

      ;
      wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
      if (v1442 > v34) {

        ;
        const int32_t v1443 = 16;

        ;
        const int32_t v1444 = 32;

        ;
        Tile<TileType::Vec, float, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1445 = Tile<TileType::Vec, float, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v1443, v1444);
        v1445.SetValidShape(v34, v34);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        TPOP<TPipe<0, Direction::DIR_BOTH, 2048, 2, 2, true>, Tile<TileType::Vec, float, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, TileSplitAxis::TILE_NO_SPLIT>(v110, v1445);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

        ;
        Tile<TileType::Vec, float, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1446 = Tile<TileType::Vec, float, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v34, v34);

        ;
        uint64_t v1447 = (uint64_t) v22;
        TASSIGN(v1446, v1447);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        pipe_barrier(PIPE_V);
        TMULS(v1446, v1445, v75);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        TFREE<TPipe<0, Direction::DIR_BOTH, 2048, 2, 2, true>, TileSplitAxis::TILE_NO_SPLIT>(v110);

        ;
        Tile<TileType::Vec, float, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1448 = Tile<TileType::Vec, float, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v34, v34);

        ;
        uint64_t v1449 = (uint64_t) v23;
        TASSIGN(v1448, v1449);
        pipe_barrier(PIPE_V);
        TCOLEXPANDADD(v1448, v1446, v1227);

        ;
        Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1450 = Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v34, v34);

        ;
        uint64_t v1451 = (uint64_t) v22;
        TASSIGN(v1450, v1451);

        ;
        Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1452 = Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v34, v34);

        ;
        uint64_t v1453 = (uint64_t) v24;
        TASSIGN(v1452, v1453);

        ;
        Tile<TileType::Vec, float, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1454 = Tile<TileType::Vec, float, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v34, v34);

        ;
        uint64_t v1455 = (uint64_t) v22;
        TASSIGN(v1454, v1455);
        pipe_barrier(PIPE_V);
        TROWEXPANDSUB(v1454, v1448, v1452);

        ;
        Tile<TileType::Vec, float, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1456 = Tile<TileType::Vec, float, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v34, v34);

        ;
        uint64_t v1457 = (uint64_t) v23;
        TASSIGN(v1456, v1457);
        pipe_barrier(PIPE_V);
        TEXP(v1456, v1454);

        ;
        Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1458 = Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v34, v34);

        ;
        uint64_t v1459 = (uint64_t) v22;
        TASSIGN(v1458, v1459);

        ;
        Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1460 = Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v34, v34);

        ;
        uint64_t v1461 = (uint64_t) v22;
        TASSIGN(v1460, v1461);

        ;
        Tile<TileType::Vec, bfloat16_t, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1462 = Tile<TileType::Vec, bfloat16_t, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v34, v34);

        ;
        uint64_t v1463 = (uint64_t) v22;
        TASSIGN(v1462, v1463);
        pipe_barrier(PIPE_V);
        RoundMode v1464 = RoundMode::CAST_RINT;
        SaturationMode v1465 = SaturationMode::OFF;
        TCVT(v1462, v1456, v1464, v1465);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
        TPUSH<TPipe<0, Direction::DIR_BOTH, 2048, 2, 2, true>, Tile<TileType::Vec, bfloat16_t, 16, 32, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, TileSplitAxis::TILE_NO_SPLIT>(v110, v1462);
      } else {

        ;
        Tile<TileType::Vec, float, 16, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1466 = Tile<TileType::Vec, float, 16, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v34, v34);

        ;
        uint64_t v1467 = (uint64_t) v22;
        TASSIGN(v1466, v1467);
        pipe_barrier(PIPE_V);
        TEXPANDS(v1466, v76);

        ;
        Tile<TileType::Vec, float, 1, 16, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1468 = Tile<TileType::Vec, float, 1, 16, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v34, v34);

        ;
        uint64_t v1469 = (uint64_t) v22;
        TASSIGN(v1468, v1469);
        pipe_barrier(PIPE_V);
        TEXPANDS(v1468, v77);

        ;
        Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1470 = Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v34, v34);

        ;
        uint64_t v1471 = (uint64_t) v22;
        TASSIGN(v1470, v1471);

        ;
        Tile<TileType::Vec, float, 1, 16, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1472 = Tile<TileType::Vec, float, 1, 16, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v34, v34);

        ;
        uint64_t v1473 = (uint64_t) v22;
        TASSIGN(v1472, v1473);
        pipe_barrier(PIPE_V);
        TEXPANDS(v1472, v76);

        ;
        Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v1474 = Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v34, v34);

        ;
        uint64_t v1475 = (uint64_t) v22;
        TASSIGN(v1474, v1475);
      };
      set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
    };
  }
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
  #endif // __DAV_VEC__

  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}

static __aicore__ inline void enter(__gm__ int64_t* args, int index, int width, int sub, int cohort)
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
    int32_t __pypto_spmd_block_idx = index;
    int32_t __pypto_spmd_block_num = width;

    // Unpack tensor: sparse_blk_li_inline40284__ssa_v0
    __gm__ Tensor* sparse_blk_li_inline40284__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[0]);
    __gm__ float* sparse_blk_li_inline40284__ssa_v0 = reinterpret_cast<__gm__ float*>(sparse_blk_li_inline40284__ssa_v0_tensor->buffer.addr) + sparse_blk_li_inline40284__ssa_v0_tensor->start_offset + (cohort * 960);

    // Unpack tensor: sparse_blk_mi_inline40283__ssa_v0
    __gm__ Tensor* sparse_blk_mi_inline40283__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[1]);
    __gm__ float* sparse_blk_mi_inline40283__ssa_v0 = reinterpret_cast<__gm__ float*>(sparse_blk_mi_inline40283__ssa_v0_tensor->buffer.addr) + sparse_blk_mi_inline40283__ssa_v0_tensor->start_offset + (cohort * 960);
    const int64_t cohort_lo = sparse_blk_mi_inline40283__ssa_v0_tensor->start_offset / 320 + cohort * 3;

    // Unpack tensor: sparse_blk_oi_inline40285__ssa_v0
    __gm__ Tensor* sparse_blk_oi_inline40285__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[2]);
    __gm__ float* sparse_blk_oi_inline40285__ssa_v0 = reinterpret_cast<__gm__ float*>(sparse_blk_oi_inline40285__ssa_v0_tensor->buffer.addr) + sparse_blk_oi_inline40285__ssa_v0_tensor->start_offset + (cohort * 491520);

    // Unpack tensor: per_query_inline39145__ssa_v0
    __gm__ Tensor* per_query_inline39145__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[3]);
    __gm__ int32_t* per_query_inline39145__ssa_v0 = reinterpret_cast<__gm__ int32_t*>(per_query_inline39145__ssa_v0_tensor->buffer.addr) + per_query_inline39145__ssa_v0_tensor->start_offset;

    // Unpack tensor: csa_bias_inline39144__phi_v5
    __gm__ Tensor* csa_bias_inline39144__phi_v5_tensor = reinterpret_cast<__gm__ Tensor*>(args[4]);
    __gm__ float* csa_bias_inline39144__phi_v5 = reinterpret_cast<__gm__ float*>(csa_bias_inline39144__phi_v5_tensor->buffer.addr) + csa_bias_inline39144__phi_v5_tensor->start_offset;

    // Unpack tensor: packed_positions_t1_inline39148__ssa_v0
    __gm__ Tensor* packed_positions_t1_inline39148__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[5]);
    __gm__ int32_t* packed_positions_t1_inline39148__ssa_v0 = reinterpret_cast<__gm__ int32_t*>(packed_positions_t1_inline39148__ssa_v0_tensor->buffer.addr) + packed_positions_t1_inline39148__ssa_v0_tensor->start_offset;

    // Unpack tensor: swa_indices_inline36075__ssa_v1
    __gm__ Tensor* swa_indices_inline36075__ssa_v1_tensor = reinterpret_cast<__gm__ Tensor*>(args[6]);
    __gm__ int32_t* swa_indices_inline36075__ssa_v1 = reinterpret_cast<__gm__ int32_t*>(swa_indices_inline36075__ssa_v1_tensor->buffer.addr) + swa_indices_inline36075__ssa_v1_tensor->start_offset;

    // Unpack tensor: ori_kv_flat_inline40278__ssa_v1
    __gm__ Tensor* ori_kv_flat_inline40278__ssa_v1_tensor = reinterpret_cast<__gm__ Tensor*>(args[7]);
    __gm__ bfloat16_t* ori_kv_flat_inline40278__ssa_v1 = reinterpret_cast<__gm__ bfloat16_t*>(ori_kv_flat_inline40278__ssa_v1_tensor->buffer.addr) + ori_kv_flat_inline40278__ssa_v1_tensor->start_offset;

    // Unpack tensor: cmp_sorted_inline39143__phi_v2
    __gm__ Tensor* cmp_sorted_inline39143__phi_v2_tensor = reinterpret_cast<__gm__ Tensor*>(args[8]);
    __gm__ int32_t* cmp_sorted_inline39143__phi_v2 = reinterpret_cast<__gm__ int32_t*>(cmp_sorted_inline39143__phi_v2_tensor->buffer.addr) + cmp_sorted_inline39143__phi_v2_tensor->start_offset;

    // Unpack tensor: s_csa_cmp_block_table__ssa_v0
    __gm__ Tensor* s_csa_cmp_block_table__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[9]);
    __gm__ int32_t* s_csa_cmp_block_table__ssa_v0 = reinterpret_cast<__gm__ int32_t*>(s_csa_cmp_block_table__ssa_v0_tensor->buffer.addr) + s_csa_cmp_block_table__ssa_v0_tensor->start_offset;

    // Unpack tensor: cmp_kv_flat_inline40280__ssa_v0
    __gm__ Tensor* cmp_kv_flat_inline40280__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[10]);
    __gm__ bfloat16_t* cmp_kv_flat_inline40280__ssa_v0 = reinterpret_cast<__gm__ bfloat16_t*>(cmp_kv_flat_inline40280__ssa_v0_tensor->buffer.addr) + cmp_kv_flat_inline40280__ssa_v0_tensor->start_offset;

    // Unpack tensor: q_flat_inline40281__ssa_v0
    __gm__ Tensor* q_flat_inline40281__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[11]);
    __gm__ bfloat16_t* q_flat_inline40281__ssa_v0 = reinterpret_cast<__gm__ bfloat16_t*>(q_flat_inline40281__ssa_v0_tensor->buffer.addr) + q_flat_inline40281__ssa_v0_tensor->start_offset;

    // Unpack tensor: __gm_pipe_buffer
    __gm__ Tensor* __gm_pipe_buffer_tensor = reinterpret_cast<__gm__ Tensor*>(args[12]);
    // SPMD: shard GM pipe workspace by logical block_idx to avoid overlap.
    int64_t __pypto_gm_block_num = static_cast<int64_t>(__pypto_spmd_block_num);
    if (__pypto_gm_block_num <= 0) __pypto_gm_block_num = 1;
    int64_t __pypto_gm_total_elems = (static_cast<int64_t>(__gm_pipe_buffer_tensor->shapes[0]) / 2);
    int64_t __pypto_gm_elems_per_block = __pypto_gm_total_elems / __pypto_gm_block_num;
    int64_t __pypto_gm_block_offset = static_cast<int64_t>(__pypto_spmd_block_idx) * __pypto_gm_elems_per_block;
    __gm__ float* __gm_pipe_buffer = reinterpret_cast<__gm__ float*>(__gm_pipe_buffer_tensor->buffer.addr) + __gm_pipe_buffer_tensor->start_offset + __pypto_gm_block_offset + cohort * __pypto_gm_total_elems;

    // Unpack scalar: head_base_inline40282__ssa_v0
    union { uint64_t u64; int64_t val; } head_base_inline40282__ssa_v0_conv;
    head_base_inline40282__ssa_v0_conv.u64 = args[31];
    int64_t head_base_inline40282__ssa_v0 = head_base_inline40282__ssa_v0_conv.val;

    // Extract dynamic dim: ori_block_num_inline40277__ssa_v0
    int64_t ori_block_num_inline40277__ssa_v0 = (static_cast<int64_t>(ori_kv_flat_inline40278__ssa_v1_tensor->shapes[0]) / 128);

    // Extract dynamic dim: cmp_block_num_inline40279__ssa_v0
    int64_t cmp_block_num_inline40279__ssa_v0 = (static_cast<int64_t>(cmp_kv_flat_inline40280__ssa_v0_tensor->shapes[0]) / 32);

    sparse_blk_mi_inline40283__ssa_v0 -= cohort_lo * 320;

    sparse_blk_li_inline40284__ssa_v0 -= cohort_lo * 320;

    sparse_blk_oi_inline40285__ssa_v0 -= cohort_lo * 163840;
    // Forward to ptoas-generated function
    qk_pv_1_aic(sparse_blk_li_inline40284__ssa_v0, sparse_blk_mi_inline40283__ssa_v0, sparse_blk_oi_inline40285__ssa_v0, per_query_inline39145__ssa_v0, csa_bias_inline39144__phi_v5, packed_positions_t1_inline39148__ssa_v0, swa_indices_inline36075__ssa_v1, ori_kv_flat_inline40278__ssa_v1, cmp_sorted_inline39143__phi_v2, s_csa_cmp_block_table__ssa_v0, cmp_kv_flat_inline40280__ssa_v0, q_flat_inline40281__ssa_v0, __gm_pipe_buffer, head_base_inline40282__ssa_v0, ori_block_num_inline40277__ssa_v0, cmp_block_num_inline40279__ssa_v0, __pypto_spmd_block_idx, __pypto_spmd_block_num, cohort_lo);
}

}

#endif // LOWLAT_UNIT_qk_csa_last_cube

#if defined(LOWLAT_UNIT_qk_hca_cube)

// Preserved QK, softmax and PV phase. Family-specific cohort order is part of the contract.

namespace phase_qk {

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

static __aicore__ void qk_pv_3_aic(__gm__ int32_t* v1, __gm__ float* v2, __gm__ float* v3, __gm__ float* v4, __gm__ int32_t* v5, __gm__ int32_t* v6, __gm__ bfloat16_t* v7, __gm__ int32_t* v8, __gm__ bfloat16_t* v9, __gm__ int32_t* v10, __gm__ bfloat16_t* v11, __gm__ float* v12, int64_t v13, int64_t v14, int64_t v15, int32_t v16, int32_t v17) {
  using T = float;

  #if defined(__DAV_CUBE__)
  const int64_t v18 = 32;

  const int64_t v19 = 16384;

  const int64_t v20 = 147456;

  const int64_t v21 = 0;

  const int64_t v22 = 4096;

  const int64_t v23 = 32768;

  const int64_t v24 = 6;

  const int64_t v25 = 1;

  const int64_t v26 = 6240;

  const int64_t v27 = 512;

  const int64_t v28 = 128;

  const int64_t v29 = 64;

  const int64_t v30 = 3;

  const int64_t v31 = 384;

  const int64_t v32 = 5;

  const int64_t v33 = 127;

  const int64_t v34 = 23;

  const int64_t v35 = 24;

  const int64_t v36 = 0;

  const int64_t v37 = 1040;

  const int32_t v38 = 0;

  const int64_t v39 = 2;

  const int64_t v40 = 8;

  const int64_t v41 = 16;

  const int64_t v42 = 256;

  const int64_t v43 = 32;

  const int64_t v44 = 1;

  const int64_t v45 = 1;

  const int64_t v46 = 1;

  int64_t v47 = v26 * v27;

  int64_t v48 = v46 * v47;

  pto::Shape<1, 1, 1, -1, -1> v49 = pto::Shape<1, 1, 1, -1, -1>(v44, v45, v46, v26, v27);

  pto::Stride<-1, -1, -1, -1, -1> v50 = pto::Stride<-1, -1, -1, -1, -1>(v45 * v48, v48, v47, v27, v25);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v51 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v4, v49, v50);

  int64_t v52 = (int64_t) ((uint64_t) v15 * (uint64_t) v28);

  const int64_t v53 = 1;

  const int64_t v54 = 1;

  const int64_t v55 = 1;

  int64_t v56 = v52 * v27;

  int64_t v57 = v55 * v56;

  pto::Shape<1, 1, 1, -1, -1> v58 = pto::Shape<1, 1, 1, -1, -1>(v53, v54, v55, v52, v27);

  pto::Stride<-1, -1, -1, -1, -1> v59 = pto::Stride<-1, -1, -1, -1, -1>(v54 * v57, v57, v56, v27, v25);

  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v60 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v7, v58, v59);

  const int64_t v61 = 1;

  const int64_t v62 = 1;

  const int64_t v63 = 1;

  int64_t v64 = (int64_t) v13;

  int64_t v65 = v64 * v27;

  int64_t v66 = v63 * v65;

  pto::Shape<1, 1, 1, -1, -1> v67 = pto::Shape<1, 1, 1, -1, -1>(v61, v62, v63, v64, v27);

  pto::Stride<-1, -1, -1, -1, -1> v68 = pto::Stride<-1, -1, -1, -1, -1>(v62 * v66, v66, v65, v27, v25);

  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v69 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v9, v67, v68);

  const int64_t v70 = 1;

  const int64_t v71 = 1;

  const int64_t v72 = 1;

  int64_t v73 = v31 * v27;

  int64_t v74 = v72 * v73;

  pto::Shape<1, 1, 1, -1, -1> v75 = pto::Shape<1, 1, 1, -1, -1>(v70, v71, v72, v31, v27);

  pto::Stride<-1, -1, -1, -1, -1> v76 = pto::Stride<-1, -1, -1, -1, -1>(v71 * v74, v74, v73, v27, v25);

  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v77 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v11, v75, v76);

  Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v78 = Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v28, v27);

  uint64_t v79 = (uint64_t) v19;
  TASSIGN(v78, v79);

  Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v80 = Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v28, v27);

  uint64_t v81 = (uint64_t) v19;
  TASSIGN(v80, v81);

  Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v82 = Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v28, v27);

  uint64_t v83 = (uint64_t) v19;
  TASSIGN(v82, v83);

  Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v84 = Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v28, v27);

  uint64_t v85 = (uint64_t) v19;
  TASSIGN(v84, v85);

  Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v86 = Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v28, v27);

  uint64_t v87 = (uint64_t) v19;
  TASSIGN(v86, v87);

  Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v88 = Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v28, v27);

  uint64_t v89 = (uint64_t) v19;
  TASSIGN(v88, v89);

  Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v90 = Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v28, v27);

  uint64_t v91 = (uint64_t) v19;
  TASSIGN(v90, v91);

  Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v92 = Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v28, v27);

  uint64_t v93 = (uint64_t) v19;
  TASSIGN(v92, v93);
  auto v94 = TPipe<0, Direction::DIR_BOTH, 8192, 2, 2, true>(v12, v38, v38);

  int64_t v95 = (int64_t) v16;
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);

  int32_t v96 = (v1)[v32];

  int64_t v97 = (int64_t) ((uint64_t) ((int64_t) v96) + (uint64_t) v33);

  const int64_t v98 = 1;

  const int64_t v99 = 0;

  int64_t v100 = v97 / v28;

  bool v101 = v97 < v99;

  bool v102 = v28 < v99;

  bool v103 = v101 == v102;

  int64_t v104 = v97 % v28 != v99 && v101 != v102 ? v100 - v98 : v100;

  int64_t v105 = (int64_t) ((uint64_t) v104 + (uint64_t) v25);

  int64_t v106 = (int64_t) ((uint64_t) v105 * (uint64_t) v24);

  int64_t v107 = (int64_t) ((uint64_t) v106 - (uint64_t) v95);

  int64_t v108 = (int64_t) ((uint64_t) v107 + (uint64_t) v34);

  const int64_t v109 = 1;

  const int64_t v110 = 0;

  int64_t v111 = v108 / v35;

  bool v112 = v108 < v110;

  bool v113 = v35 < v110;

  bool v114 = v112 == v113;

  int64_t v115 = v108 % v35 != v110 && v112 != v113 ? v111 - v109 : v111;

  for (int64_t v116 = v36; v116 < (v115 < v36 ? v36 : v115); v116 += v25) {

    ;
    int64_t v117 = (int64_t) ((uint64_t) v116 * (uint64_t) v35);

    ;
    int64_t v118 = (int64_t) ((uint64_t) v95 + (uint64_t) v117);

    ;
    int64_t v119 = v118 % v24;

    ;
    int64_t v120 = v119 < v36 ? (int64_t) ((uint64_t) v119 + (uint64_t) v24) : v119;

    ;
    const int64_t v121 = 1;

    ;
    const int64_t v122 = 0;

    ;
    int64_t v123 = v118 / v24;

    ;
    bool v124 = v118 < v122;

    ;
    bool v125 = v24 < v122;

    ;
    bool v126 = v124 == v125;

    ;
    int64_t v127 = v118 % v24 != v122 && v124 != v125 ? v123 - v121 : v123;

    ;
    int32_t v128 = (v1)[v120];

    ;
    int64_t v129 = (int64_t) v128;

    ;
    int64_t v130 = (int64_t) ((uint64_t) v129 + (uint64_t) v33);

    ;
    const int64_t v131 = 1;

    ;
    const int64_t v132 = 0;

    ;
    int64_t v133 = v130 / v28;

    ;
    bool v134 = v130 < v132;

    ;
    bool v135 = v28 < v132;

    ;
    bool v136 = v134 == v135;

    ;
    int64_t v137 = v130 % v28 != v132 && v134 != v135 ? v133 - v131 : v133;

    ;
    int64_t v138 = v127 < v25 ? v127 : v25;

    ;
    int32_t v139 = (v5)[v120];

    ;
    int64_t v140 = (int64_t) v139;

    ;
    int64_t v141 = (int64_t) ((uint64_t) v127 - (uint64_t) v25);

    ;
    int64_t v142 = (int64_t) ((uint64_t) v141 * (uint64_t) v28);

    ;
    int64_t v143 = (int64_t) ((uint64_t) v129 - (uint64_t) v142);

    ;
    int64_t v144 = v143 < v36 ? v36 : v143;

    ;
    int64_t v145 = v144 < v28 ? v144 : v28;

    ;
    int64_t v146 = v140 < v36 ? v36 : v140;

    ;
    int64_t v147 = v146 < v28 ? v146 : v28;

    ;
    int64_t v148 = (int64_t) ((uint64_t) v25 - (uint64_t) v138);

    ;
    int64_t v149 = (int64_t) ((uint64_t) v147 * (uint64_t) v148);

    ;
    int64_t v150 = (int64_t) ((uint64_t) v145 * (uint64_t) v138);

    ;
    int64_t v151 = (int64_t) ((uint64_t) v149 + (uint64_t) v150);

    ;
    if (v127 < (int64_t) ((uint64_t) v137 + (uint64_t) v25)) {

      ;
      int64_t v152 = (int64_t) ((uint64_t) v120 * (uint64_t) v37);

      ;
      Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v153 = Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v28, v27);

      ;
      uint64_t v154 = (uint64_t) v19;
      TASSIGN(v153, v154);

      ;
      wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
      if (v127 == v36) {

        ;
        int64_t v155 = (int64_t) ((uint64_t) v120 * (uint64_t) v28);

        ;
        int32_t v156 = (v6)[v155];

        ;
        int64_t v157 = (int64_t) v156;

        ;
        int64_t v158 = v157 < v36 ? v36 : v157;

        ;
        int64_t v159 = v158 % v28;

        ;
        int64_t v160 = v159 < v36 ? (int64_t) ((uint64_t) v159 + (uint64_t) v28) : v159;

        ;
        int64_t v161 = (int64_t) ((uint64_t) v28 - (uint64_t) v160);

        ;
        int64_t v162 = v161 % v28;

        ;
        int64_t v163 = v162 < v36 ? (int64_t) ((uint64_t) v162 + (uint64_t) v28) : v162;

        ;
        int32_t v164 = (v6)[(int64_t) ((uint64_t) v155 + (uint64_t) v163)];

        ;
        int64_t v165 = (int64_t) v164;

        ;
        int64_t v166 = v165 < v36 ? v36 : v165;

        ;
        int32_t v167 = (v5)[v120];

        ;
        int64_t v168 = (int64_t) v167;

        ;
        int64_t v169 = v168 < v36 ? v36 : v168;

        ;
        int64_t v170 = v169 < v28 ? v169 : v28;

        ;
        Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v171 = Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v161);

        ;
        uint64_t v172 = (uint64_t) v19;
        TASSIGN(v171, v172);

        ;
        int64_t v173 = v158 < v36 ? v36 : v158;

        ;
        const int64_t v174 = 0;

        ;
        __gm__ bfloat16_t* v175 = PTOAS__GLOBAL_TENSOR_DATA(v60);

        ;
        const int64_t v176 = 1;

        ;
        const int64_t v177 = 1;

        ;
        const int64_t v178 = 1;

        ;
        int64_t v179 = v161 * v27;

        ;
        int64_t v180 = v178 * v179;

        ;
        pto::Shape<1, 1, 1, -1, 512> v181 = pto::Shape<1, 1, 1, -1, 512>(v176, v177, v178, v161, v27);

        ;
        pto::Stride<-1, -1, -1, -1, -1> v182 = pto::Stride<-1, -1, -1, -1, -1>(v177 * v180, v180, v179, v27, v25);

        ;
        GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v183 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v175 + (v174 + v173 * v27 + v36 * v25), v181, v182);
        TLOAD(v171, v183);

        ;
        if (v160 > v36) {

          ;
          int64_t v184 = (int64_t) ((uint64_t) v161 * (uint64_t) v18);

          ;
          int64_t v185 = (int64_t) ((uint64_t) v184 + (uint64_t) v19);

          ;
          Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v186 = Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v160);

          ;
          uint64_t v187 = (uint64_t) v185;
          TASSIGN(v186, v187);

          ;
          int64_t v188 = v166 < v36 ? v36 : v166;

          ;
          const int64_t v189 = 0;

          ;
          __gm__ bfloat16_t* v190 = PTOAS__GLOBAL_TENSOR_DATA(v60);

          ;
          const int64_t v191 = 1;

          ;
          const int64_t v192 = 1;

          ;
          const int64_t v193 = 1;

          ;
          int64_t v194 = v160 * v27;

          ;
          int64_t v195 = v193 * v194;

          ;
          pto::Shape<1, 1, 1, -1, 512> v196 = pto::Shape<1, 1, 1, -1, 512>(v191, v192, v193, v160, v27);

          ;
          pto::Stride<-1, -1, -1, -1, -1> v197 = pto::Stride<-1, -1, -1, -1, -1>(v192 * v195, v195, v194, v27, v25);

          ;
          GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v198 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v190 + (v189 + v188 * v27 + v36 * v25), v196, v197);
          TLOAD(v186, v198);
        };

        ;
        int64_t v199 = (int64_t) ((uint64_t) v28 - (uint64_t) v170);

        ;
        if (v199 > v36) {
          for (int64_t v200 = v36; v200 < v199; v200 += v25) {

            ;
            int64_t v201 = (int64_t) ((uint64_t) v170 + (uint64_t) v200);

            ;
            int64_t v202 = (int64_t) ((uint64_t) v201 * (uint64_t) v18);

            ;
            int64_t v203 = (int64_t) ((uint64_t) v202 + (uint64_t) v19);

            ;
            Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, 1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v204;

            ;
            uint64_t v205 = (uint64_t) v203;
            TASSIGN(v204, v205);

            ;
            __gm__ bfloat16_t* v206 = PTOAS__GLOBAL_TENSOR_DATA(v60);

            ;
            const int64_t v207 = 0;

            ;
            const int64_t v208 = 512;

            ;
            pto::Shape<1, 1, 1, 1, 512> v209 = pto::Shape<1, 1, 1, 1, 512>();

            ;
            pto::Stride<512, 512, 512, 512, 1> v210 = pto::Stride<512, 512, 512, 512, 1>();

            ;
            GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<512, 512, 512, 512, 1>, pto::Layout::ND> v211 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<512, 512, 512, 512, 1>, pto::Layout::ND>(v206 + (v207 + v173 * v208), v209, v210);
            TLOAD(v204, v211);
          };
        };
      } else {

        ;
        int64_t v212 = (int64_t) ((uint64_t) v141 * (uint64_t) v30);

        ;
        int32_t v213 = (v8)[v212];

        ;
        int64_t v214 = (int64_t) v213;

        ;
        if (v214 >= v36) {

          ;
          int32_t v215 = (v8)[(int64_t) ((uint64_t) v212 + (uint64_t) v39)];

          ;
          int64_t v216 = (int64_t) v215;

          ;
          int64_t v217 = v216 < v151 ? v216 : v151;

          ;
          Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v218 = Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v217);

          ;
          uint64_t v219 = (uint64_t) v19;
          TASSIGN(v218, v219);

          ;
          int64_t v220 = v214 < v36 ? v36 : v214;

          ;
          const int64_t v221 = 0;

          ;
          __gm__ bfloat16_t* v222 = PTOAS__GLOBAL_TENSOR_DATA(v69);

          ;
          const int64_t v223 = 1;

          ;
          const int64_t v224 = 1;

          ;
          const int64_t v225 = 1;

          ;
          int64_t v226 = v217 * v27;

          ;
          int64_t v227 = v225 * v226;

          ;
          pto::Shape<1, 1, 1, -1, 512> v228 = pto::Shape<1, 1, 1, -1, 512>(v223, v224, v225, v217, v27);

          ;
          pto::Stride<-1, -1, -1, -1, -1> v229 = pto::Stride<-1, -1, -1, -1, -1>(v224 * v227, v227, v226, v27, v25);

          ;
          GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v230 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v222 + (v221 + v220 * v27 + v36 * v25), v228, v229);
          TLOAD(v218, v230);

          ;
          if (v217 < v151) {

            ;
            int32_t v231 = (v8)[(int64_t) ((uint64_t) v212 + (uint64_t) v25)];

            ;
            int64_t v232 = (int64_t) v231;

            ;
            int64_t v233 = (int64_t) ((uint64_t) v151 - (uint64_t) v217);

            ;
            int64_t v234 = (int64_t) ((uint64_t) v217 * (uint64_t) v18);

            ;
            int64_t v235 = (int64_t) ((uint64_t) v234 + (uint64_t) v19);

            ;
            Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v236 = Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v233);

            ;
            uint64_t v237 = (uint64_t) v235;
            TASSIGN(v236, v237);

            ;
            int64_t v238 = v232 < v36 ? v36 : v232;

            ;
            const int64_t v239 = 0;

            ;
            __gm__ bfloat16_t* v240 = PTOAS__GLOBAL_TENSOR_DATA(v69);

            ;
            const int64_t v241 = 1;

            ;
            const int64_t v242 = 1;

            ;
            const int64_t v243 = 1;

            ;
            int64_t v244 = v233 * v27;

            ;
            int64_t v245 = v243 * v244;

            ;
            pto::Shape<1, 1, 1, -1, 512> v246 = pto::Shape<1, 1, 1, -1, 512>(v241, v242, v243, v233, v27);

            ;
            pto::Stride<-1, -1, -1, -1, -1> v247 = pto::Stride<-1, -1, -1, -1, -1>(v242 * v245, v245, v244, v27, v25);

            ;
            GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v248 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v240 + (v239 + v238 * v27 + v36 * v25), v246, v247);
            TLOAD(v236, v248);
          };

          ;
          int64_t v249 = (int64_t) ((uint64_t) v28 - (uint64_t) v151);

          ;
          if (v249 > v36) {

            ;
            int64_t v250 = (int64_t) ((uint64_t) v120 * (uint64_t) v28);

            ;
            int32_t v251 = (v6)[v250];

            ;
            int64_t v252 = (int64_t) v251;

            ;
            int64_t v253 = v252 % v28;

            ;
            int64_t v254 = v253 < v36 ? (int64_t) ((uint64_t) v253 + (uint64_t) v28) : v253;

            ;
            int64_t v255 = (int64_t) ((uint64_t) v28 - (uint64_t) v254);

            ;
            int64_t v256 = v249 < v255 ? v249 : v255;

            ;
            int64_t v257 = (int64_t) ((uint64_t) v151 * (uint64_t) v18);

            ;
            int64_t v258 = (int64_t) ((uint64_t) v257 + (uint64_t) v19);

            ;
            Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v259 = Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v256);

            ;
            uint64_t v260 = (uint64_t) v258;
            TASSIGN(v259, v260);

            ;
            int64_t v261 = v252 < v36 ? v36 : v252;

            ;
            const int64_t v262 = 0;

            ;
            __gm__ bfloat16_t* v263 = PTOAS__GLOBAL_TENSOR_DATA(v60);

            ;
            const int64_t v264 = 1;

            ;
            const int64_t v265 = 1;

            ;
            const int64_t v266 = 1;

            ;
            int64_t v267 = v256 * v27;

            ;
            int64_t v268 = v266 * v267;

            ;
            pto::Shape<1, 1, 1, -1, 512> v269 = pto::Shape<1, 1, 1, -1, 512>(v264, v265, v266, v256, v27);

            ;
            pto::Stride<-1, -1, -1, -1, -1> v270 = pto::Stride<-1, -1, -1, -1, -1>(v265 * v268, v268, v267, v27, v25);

            ;
            GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v271 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v263 + (v262 + v261 * v27 + v36 * v25), v269, v270);
            TLOAD(v259, v271);

            ;
            if (v256 < v249) {

              ;
              int32_t v272 = (v6)[(int64_t) ((uint64_t) v250 + (uint64_t) v256)];

              ;
              int64_t v273 = (int64_t) v272;

              ;
              int64_t v274 = (int64_t) ((uint64_t) v151 + (uint64_t) v256);

              ;
              int64_t v275 = (int64_t) ((uint64_t) v249 - (uint64_t) v256);

              ;
              int64_t v276 = (int64_t) ((uint64_t) v274 * (uint64_t) v18);

              ;
              int64_t v277 = (int64_t) ((uint64_t) v276 + (uint64_t) v19);

              ;
              Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v278 = Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v275);

              ;
              uint64_t v279 = (uint64_t) v277;
              TASSIGN(v278, v279);

              ;
              int64_t v280 = v273 < v36 ? v36 : v273;

              ;
              const int64_t v281 = 0;

              ;
              __gm__ bfloat16_t* v282 = PTOAS__GLOBAL_TENSOR_DATA(v60);

              ;
              const int64_t v283 = 1;

              ;
              const int64_t v284 = 1;

              ;
              const int64_t v285 = 1;

              ;
              int64_t v286 = v275 * v27;

              ;
              int64_t v287 = v285 * v286;

              ;
              pto::Shape<1, 1, 1, -1, 512> v288 = pto::Shape<1, 1, 1, -1, 512>(v283, v284, v285, v275, v27);

              ;
              pto::Stride<-1, -1, -1, -1, -1> v289 = pto::Stride<-1, -1, -1, -1, -1>(v284 * v287, v287, v286, v27, v25);

              ;
              GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v290 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v282 + (v281 + v280 * v27 + v36 * v25), v288, v289);
              TLOAD(v278, v290);
            };
          };
        } else {

          ;
          int32_t v291 = (v10)[v142];
          for (int64_t v292 = v36; v292 < v28; v292 += v25) {

            ;

            ;
            int32_t v293;
            if (v292 < v151) {

              ;
              int32_t v294 = (v10)[(int64_t) ((uint64_t) v142 + (uint64_t) v292)];
              v293 = v294;
            } else {
              v293 = v291;
            };

            ;
            int64_t v295 = (int64_t) v293;

            ;
            int64_t v296 = (int64_t) v293;

            ;
            if (v295 >= v36 & v296 < v13) {

              ;
              int64_t v297 = (int64_t) ((uint64_t) v292 * (uint64_t) v18);

              ;
              int64_t v298 = (int64_t) ((uint64_t) v297 + (uint64_t) v19);

              ;
              Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, 1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v299;

              ;
              uint64_t v300 = (uint64_t) v298;
              TASSIGN(v299, v300);

              ;
              int64_t v301 = (int64_t) v293;

              ;
              int64_t v302 = (int64_t) v293;

              ;
              int64_t v303 = v301 < v36 ? v36 : v302;

              ;
              __gm__ bfloat16_t* v304 = PTOAS__GLOBAL_TENSOR_DATA(v69);

              ;
              const int64_t v305 = 0;

              ;
              const int64_t v306 = 512;

              ;
              pto::Shape<1, 1, 1, 1, 512> v307 = pto::Shape<1, 1, 1, 1, 512>();

              ;
              pto::Stride<512, 512, 512, 512, 1> v308 = pto::Stride<512, 512, 512, 512, 1>();

              ;
              GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<512, 512, 512, 512, 1>, pto::Layout::ND> v309 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<512, 512, 512, 512, 1>, pto::Layout::ND>(v304 + (v305 + v303 * v306), v307, v308);
              TLOAD(v299, v309);
            } else {

              ;
              int64_t v310 = (int64_t) ((uint64_t) v120 * (uint64_t) v29);

              ;
              int64_t v311 = (int64_t) ((uint64_t) v310 + (uint64_t) v14);

              ;
              int64_t v312 = (int64_t) ((uint64_t) v292 * (uint64_t) v18);

              ;
              int64_t v313 = (int64_t) ((uint64_t) v312 + (uint64_t) v19);

              ;
              Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, 1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v314;

              ;
              uint64_t v315 = (uint64_t) v313;
              TASSIGN(v314, v315);

              ;
              int64_t v316 = v311 < v36 ? v36 : v311;

              ;
              __gm__ bfloat16_t* v317 = PTOAS__GLOBAL_TENSOR_DATA(v77);

              ;
              const int64_t v318 = 0;

              ;
              const int64_t v319 = 512;

              ;
              pto::Shape<1, 1, 1, 1, 512> v320 = pto::Shape<1, 1, 1, 1, 512>();

              ;
              pto::Stride<512, 512, 512, 512, 1> v321 = pto::Stride<512, 512, 512, 512, 1>();

              ;
              GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<512, 512, 512, 512, 1>, pto::Layout::ND> v322 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<512, 512, 512, 512, 1>, pto::Layout::ND>(v317 + (v318 + v316 * v319), v320, v321);
              TLOAD(v314, v322);
            };
          };
        };
      };

      ;
      int64_t v323 = (int64_t) ((uint64_t) v120 * (uint64_t) v29);

      ;
      int64_t v324 = (int64_t) ((uint64_t) v323 + (uint64_t) v14);

      ;
      Tile<TileType::Mat, bfloat16_t, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v325 = Tile<TileType::Mat, bfloat16_t, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v40, v27);

      ;
      uint64_t v326 = (uint64_t) v20;
      TASSIGN(v325, v326);

      ;
      int64_t v327 = v324 < v36 ? v36 : v324;

      ;
      __gm__ bfloat16_t* v328 = PTOAS__GLOBAL_TENSOR_DATA(v77);

      ;
      const int64_t v329 = 0;

      ;
      const int64_t v330 = 512;

      ;
      pto::Shape<1, 1, 1, 8, 512> v331 = pto::Shape<1, 1, 1, 8, 512>();

      ;
      pto::Stride<4096, 4096, 4096, 512, 1> v332 = pto::Stride<4096, 4096, 4096, 512, 1>();

      ;
      GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 8, 512>, pto::Stride<4096, 4096, 4096, 512, 1>, pto::Layout::ND> v333 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 8, 512>, pto::Stride<4096, 4096, 4096, 512, 1>, pto::Layout::ND>(v328 + (v329 + v327 * v330), v331, v332);
      TLOAD(v325, v333);
      set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

      ;
      Tile<TileType::Mat, bfloat16_t, 512, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v334 = Tile<TileType::Mat, bfloat16_t, 512, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v27, v28);

      ;
      uint64_t v335 = (uint64_t) v19;
      TASSIGN(v334, v335);

      ;
      Tile<TileType::Acc, float, 16, 128, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Normal> v336 = Tile<TileType::Acc, float, 16, 128, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Normal>(v41, v28);

      ;
      uint64_t v337 = (uint64_t) v21;
      TASSIGN(v336, v337);
      v336.SetValidShape(v40, v28);
      wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
      wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
      wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
      for (int64_t v338 = v36; v338 < v27; v338 += v42) {

        ;
        Tile<TileType::Left, bfloat16_t, 16, 128, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal> v339 = Tile<TileType::Left, bfloat16_t, 16, 128, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>(v40, v28);

        ;
        uint64_t v340 = (uint64_t) v21;
        TASSIGN(v339, v340);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        pipe_barrier(PIPE_MTE1);
        uint16_t v341 = static_cast<uint16_t>(v36);
        uint16_t v342 = static_cast<uint16_t>(v338);
        TEXTRACT(v339, v325, v341, v342);

        ;
        Tile<TileType::Right, bfloat16_t, 128, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v343 = Tile<TileType::Right, bfloat16_t, 128, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v28, v28);

        ;
        uint64_t v344 = (uint64_t) v21;
        TASSIGN(v343, v344);
        uint16_t v345 = static_cast<uint16_t>(v338);
        uint16_t v346 = static_cast<uint16_t>(v36);
        TEXTRACT(v343, v334, v345, v346);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

        ;
        Tile<TileType::Left, bfloat16_t, 16, 128, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal> v347 = Tile<TileType::Left, bfloat16_t, 16, 128, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>(v40, v28);

        ;
        uint64_t v348 = (uint64_t) v22;
        TASSIGN(v347, v348);

        ;
        int64_t v349 = (int64_t) ((uint64_t) v338 + (uint64_t) v28);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        uint16_t v350 = static_cast<uint16_t>(v36);
        uint16_t v351 = static_cast<uint16_t>(v349);
        TEXTRACT(v347, v325, v350, v351);

        ;
        Tile<TileType::Right, bfloat16_t, 128, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v352 = Tile<TileType::Right, bfloat16_t, 128, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v28, v28);

        ;
        uint64_t v353 = (uint64_t) v23;
        TASSIGN(v352, v353);
        uint16_t v354 = static_cast<uint16_t>(v349);
        uint16_t v355 = static_cast<uint16_t>(v36);
        TEXTRACT(v352, v334, v354, v355);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);

        ;
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
        if (v338 == v36) {
          pipe_barrier(PIPE_M);
          TMATMUL(v336, v339, v343);
        } else {
          pipe_barrier(PIPE_M);
          TMATMUL_ACC(v336, v336, v339, v343);
        };
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        pipe_barrier(PIPE_M);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
        TMATMUL_ACC(v336, v336, v347, v352);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
      };
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
      set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
      wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
      TPUSH<TPipe<0, Direction::DIR_BOTH, 8192, 2, 2, true>, Tile<TileType::Acc, float, 16, 128, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Normal>, TileSplitAxis::TILE_NO_SPLIT>(v94, v336);
      set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);

      ;
      int64_t v356 = (int64_t) ((uint64_t) v127 * (uint64_t) v41);

      ;
      int64_t v357 = (int64_t) ((uint64_t) v152 + (uint64_t) v356);
      wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
      wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);

      ;
      Tile<TileType::Acc, float, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Normal> v358 = Tile<TileType::Acc, float, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Normal>(v41, v27);

      ;
      uint64_t v359 = (uint64_t) v21;
      TASSIGN(v358, v359);
      v358.SetValidShape(v40, v27);

      ;
      const int32_t v360 = 16;

      ;
      const int32_t v361 = 128;

      ;
      Tile<TileType::Mat, bfloat16_t, 16, 128, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Min, CompactMode::Null> v362 = Tile<TileType::Mat, bfloat16_t, 16, 128, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Min, CompactMode::Null>(v360, v361);
      v362.SetValidShape(v40, v28);
      pipe_barrier(PIPE_MTE2);
      TPOP<TPipe<0, Direction::DIR_BOTH, 8192, 2, 2, true>, Tile<TileType::Mat, bfloat16_t, 16, 128, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Min, CompactMode::Null>, TileSplitAxis::TILE_NO_SPLIT>(v94, v362);
      set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
      wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
      for (int64_t v363 = v36; v363 < v28; v363 += v29) {

        ;
        Tile<TileType::Left, bfloat16_t, 16, 32, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal> v364 = Tile<TileType::Left, bfloat16_t, 16, 32, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>(v40, v43);

        ;
        uint64_t v365 = (uint64_t) v21;
        TASSIGN(v364, v365);
        pipe_barrier(PIPE_MTE1);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
        uint16_t v366 = static_cast<uint16_t>(v36);
        uint16_t v367 = static_cast<uint16_t>(v363);
        TEXTRACT(v364, v362, v366, v367);

        ;
        Tile<TileType::Right, bfloat16_t, 32, 512, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v368 = Tile<TileType::Right, bfloat16_t, 32, 512, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v43, v27);

        ;
        uint64_t v369 = (uint64_t) v21;
        TASSIGN(v368, v369);
        uint16_t v370 = static_cast<uint16_t>(v363);
        uint16_t v371 = static_cast<uint16_t>(v36);
        TEXTRACT(v368, v78, v370, v371);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID4);

        ;
        Tile<TileType::Left, bfloat16_t, 16, 32, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal> v372 = Tile<TileType::Left, bfloat16_t, 16, 32, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>(v40, v43);

        ;
        uint64_t v373 = (uint64_t) v22;
        TASSIGN(v372, v373);

        ;
        int64_t v374 = (int64_t) ((uint64_t) v363 + (uint64_t) v43);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
        uint16_t v375 = static_cast<uint16_t>(v36);
        uint16_t v376 = static_cast<uint16_t>(v374);
        TEXTRACT(v372, v362, v375, v376);

        ;
        Tile<TileType::Right, bfloat16_t, 32, 512, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v377 = Tile<TileType::Right, bfloat16_t, 32, 512, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v43, v27);

        ;
        uint64_t v378 = (uint64_t) v23;
        TASSIGN(v377, v378);
        uint16_t v379 = static_cast<uint16_t>(v374);
        uint16_t v380 = static_cast<uint16_t>(v36);
        TEXTRACT(v377, v78, v379, v380);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID5);

        ;
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID4);
        if (v363 == v36) {
          pipe_barrier(PIPE_M);
          TMATMUL(v358, v364, v368);
        } else {
          pipe_barrier(PIPE_M);
          TMATMUL_ACC(v358, v358, v364, v368);
        };
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
        pipe_barrier(PIPE_M);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID5);
        TMATMUL_ACC(v358, v358, v372, v377);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
      };
      set_flag(PIPE_M, PIPE_FIX, EVENT_ID2);
      TFREE<TPipe<0, Direction::DIR_BOTH, 8192, 2, 2, true>, TileSplitAxis::TILE_NO_SPLIT>(v94);

      ;
      int64_t v381 = v357 < v36 ? v36 : v357;

      ;
      __gm__ float* v382 = PTOAS__GLOBAL_TENSOR_DATA(v51);

      ;
      const int64_t v383 = 0;

      ;
      const int64_t v384 = 512;

      ;
      pto::Shape<1, 1, 1, 8, 512> v385 = pto::Shape<1, 1, 1, 8, 512>();

      ;
      pto::Stride<4096, 4096, 4096, 512, 1> v386 = pto::Stride<4096, 4096, 4096, 512, 1>();

      ;
      GlobalTensor<float, pto::Shape<1, 1, 1, 8, 512>, pto::Stride<4096, 4096, 4096, 512, 1>, pto::Layout::ND> v387 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 512>, pto::Stride<4096, 4096, 4096, 512, 1>, pto::Layout::ND>(v382 + (v383 + v381 * v384), v385, v386);
      wait_flag(PIPE_M, PIPE_FIX, EVENT_ID2);
      pipe_barrier(PIPE_FIX);
      TSTORE(v387, v358);
      set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
      set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    };
  }
  wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
  #endif // __DAV_CUBE__

  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}

static __aicore__ void qk_pv_3_aiv(__gm__ int32_t* v1, __gm__ float* v2, __gm__ float* v3, __gm__ float* v4, __gm__ int32_t* v5, __gm__ int32_t* v6, __gm__ bfloat16_t* v7, __gm__ int32_t* v8, __gm__ bfloat16_t* v9, __gm__ int32_t* v10, __gm__ bfloat16_t* v11, __gm__ float* v12, int64_t v13, int64_t v14, int64_t v15, int32_t v16, int32_t v17, int32_t v18) {
  using T = float;

  #if defined(__DAV_VEC__)
  set_mask_norm();
  set_vector_mask(-1, -1);

  const int64_t v19 = 16384;

  const int64_t v20 = 16896;

  const int64_t v21 = 25088;

  const int64_t v22 = 33280;

  const int64_t v23 = 41472;

  const int64_t v24 = 6;

  const int64_t v25 = 1;

  const int64_t v26 = 6240;

  const int64_t v27 = 128;

  const int64_t v28 = 3;

  const int64_t v29 = 0;

  const int64_t v30 = 5;

  const int64_t v31 = 127;

  const int64_t v32 = 23;

  const int64_t v33 = 24;

  const int64_t v34 = 1040;

  const int32_t v35 = 0;

  const float v36 = 1.0f;

  const float v37 = 0.0f;

  const int32_t v38 = 1;

  const int64_t v39 = 8;

  const int64_t v40 = 16;

  const float v41 = 0.0441941731f;

  const float v42 = 1.00000002E+20f;

  const int64_t v43 = 1;

  const int64_t v44 = 1;

  const int64_t v45 = 1;

  int64_t v46 = v26 * v25;

  int64_t v47 = v45 * v46;

  pto::Shape<1, 1, 1, -1, -1> v48 = pto::Shape<1, 1, 1, -1, -1>(v43, v44, v45, v26, v25);

  pto::Stride<-1, -1, -1, -1, -1> v49 = pto::Stride<-1, -1, -1, -1, -1>(v44 * v47, v47, v46, v25, v26);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::DN> v50 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::DN>(v2, v48, v49);

  const int64_t v51 = 1;

  const int64_t v52 = 1;

  const int64_t v53 = 1;

  int64_t v54 = v26 * v25;

  int64_t v55 = v53 * v54;

  pto::Shape<1, 1, 1, -1, -1> v56 = pto::Shape<1, 1, 1, -1, -1>(v51, v52, v53, v26, v25);

  pto::Stride<-1, -1, -1, -1, -1> v57 = pto::Stride<-1, -1, -1, -1, -1>(v52 * v55, v55, v54, v25, v26);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::DN> v58 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::DN>(v3, v56, v57);

  Tile<TileType::Vec, float, 1, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v59 = Tile<TileType::Vec, float, 1, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v25, v27);

  uint64_t v60 = (uint64_t) v19;
  TASSIGN(v59, v60);

  Tile<TileType::Vec, float, 1, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v61 = Tile<TileType::Vec, float, 1, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v25, v27);

  uint64_t v62 = (uint64_t) v19;
  TASSIGN(v61, v62);

  Tile<TileType::Vec, float, 1, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v63 = Tile<TileType::Vec, float, 1, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v29, v29);

  uint64_t v64 = (uint64_t) v19;
  TASSIGN(v63, v64);

  Tile<TileType::Vec, float, 1, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v65 = Tile<TileType::Vec, float, 1, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v29, v29);

  uint64_t v66 = (uint64_t) v19;
  TASSIGN(v65, v66);
  auto v67 = TPipe<0, Direction::DIR_BOTH, 8192, 2, 2, true>(v12, v35, v35);

  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
  if ((int64_t) v18 == v29) {

    ;
    int64_t v68 = (int64_t) v16;

    ;
    int32_t v69 = (v1)[v30];

    ;
    int64_t v70 = (int64_t) ((uint64_t) ((int64_t) v69) + (uint64_t) v31);

    ;
    const int64_t v71 = 1;

    ;
    const int64_t v72 = 0;

    ;
    int64_t v73 = v70 / v27;

    ;
    bool v74 = v70 < v72;

    ;
    bool v75 = v27 < v72;

    ;
    bool v76 = v74 == v75;

    ;
    int64_t v77 = v70 % v27 != v72 && v74 != v75 ? v73 - v71 : v73;

    ;
    int64_t v78 = (int64_t) ((uint64_t) v77 + (uint64_t) v25);

    ;
    int64_t v79 = (int64_t) ((uint64_t) v78 * (uint64_t) v24);

    ;
    int64_t v80 = (int64_t) ((uint64_t) v79 - (uint64_t) v68);

    ;
    int64_t v81 = (int64_t) ((uint64_t) v80 + (uint64_t) v32);

    ;
    const int64_t v82 = 1;

    ;
    const int64_t v83 = 0;

    ;
    int64_t v84 = v81 / v33;

    ;
    bool v85 = v81 < v83;

    ;
    bool v86 = v33 < v83;

    ;
    bool v87 = v85 == v86;

    ;
    int64_t v88 = v81 % v33 != v83 && v85 != v86 ? v84 - v82 : v84;

    ;
    for (int64_t v89 = v29; v89 < (v88 < v29 ? v29 : v88); v89 += v25) {

      ;
      int64_t v90 = (int64_t) ((uint64_t) v89 * (uint64_t) v33);

      ;
      int64_t v91 = (int64_t) ((uint64_t) v68 + (uint64_t) v90);

      ;
      int64_t v92 = v91 % v24;

      ;
      int64_t v93 = v92 < v29 ? (int64_t) ((uint64_t) v92 + (uint64_t) v24) : v92;

      ;
      const int64_t v94 = 1;

      ;
      const int64_t v95 = 0;

      ;
      int64_t v96 = v91 / v24;

      ;
      bool v97 = v91 < v95;

      ;
      bool v98 = v24 < v95;

      ;
      bool v99 = v97 == v98;

      ;
      int64_t v100 = v91 % v24 != v95 && v97 != v98 ? v96 - v94 : v96;

      ;
      int32_t v101 = (v1)[v93];

      ;
      int64_t v102 = (int64_t) v101;

      ;
      int64_t v103 = (int64_t) ((uint64_t) v102 + (uint64_t) v31);

      ;
      const int64_t v104 = 1;

      ;
      const int64_t v105 = 0;

      ;
      int64_t v106 = v103 / v27;

      ;
      bool v107 = v103 < v105;

      ;
      bool v108 = v27 < v105;

      ;
      bool v109 = v107 == v108;

      ;
      int64_t v110 = v103 % v27 != v105 && v107 != v108 ? v106 - v104 : v106;

      ;
      int64_t v111 = v100 < v25 ? v100 : v25;

      ;
      int32_t v112 = (v5)[v93];

      ;
      int64_t v113 = (int64_t) v112;

      ;
      int64_t v114 = (int64_t) ((uint64_t) v100 - (uint64_t) v25);

      ;
      int64_t v115 = (int64_t) ((uint64_t) v114 * (uint64_t) v27);

      ;
      int64_t v116 = (int64_t) ((uint64_t) v102 - (uint64_t) v115);

      ;
      int64_t v117 = v116 < v29 ? v29 : v116;

      ;
      int64_t v118 = v117 < v27 ? v117 : v27;

      ;
      int64_t v119 = v113 < v29 ? v29 : v113;

      ;
      int64_t v120 = v119 < v27 ? v119 : v27;

      ;
      int64_t v121 = (int64_t) ((uint64_t) v25 - (uint64_t) v111);

      ;
      int64_t v122 = (int64_t) ((uint64_t) v120 * (uint64_t) v121);

      ;
      int64_t v123 = (int64_t) ((uint64_t) v118 * (uint64_t) v111);

      ;
      int64_t v124 = (int64_t) ((uint64_t) v122 + (uint64_t) v123);

      ;
      if (v100 < (int64_t) ((uint64_t) v110 + (uint64_t) v25)) {

        ;
        int64_t v125 = (int64_t) ((uint64_t) v93 * (uint64_t) v34);

        ;
        Tile<TileType::Vec, float, 1, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v126 = Tile<TileType::Vec, float, 1, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v25, v27);

        ;
        uint64_t v127 = (uint64_t) v19;
        TASSIGN(v126, v127);

        ;
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);

        ;
        int32_t v128;
        if (v100 == v29) {
          v128 = v35;
        } else {

          ;
          int32_t v129 = (v8)[(int64_t) ((uint64_t) v114 * (uint64_t) v28)];

          ;

          ;
          int32_t v130;
          if ((int64_t) v129 >= v29) {
            v130 = v35;
          } else {

            ;
            Tile<TileType::Vec, float, 1, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v131 = Tile<TileType::Vec, float, 1, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v25, v27);

            ;
            uint64_t v132 = (uint64_t) v20;
            TASSIGN(v131, v132);
            pipe_barrier(PIPE_V);
            TEXPANDS(v131, v36);
            pipe_barrier(PIPE_V);
            uint16_t v133 = static_cast<uint16_t>(v29);
            uint16_t v134 = static_cast<uint16_t>(v29);
            TINSERT(v126, v131, v133, v134);
            set_flag(PIPE_V, PIPE_S, EVENT_ID0);

            ;
            int32_t v135 = (v10)[v115];
            wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

            ;
            int32_t v136;
            v136 = v35;
            for (int64_t v137 = v29; v137 < v27; v137 += v25) {

              ;
              bool v138 = v137 < v124;

              ;
              int32_t v139;
              if (v138) {

                ;
                int32_t v140 = (v10)[(int64_t) ((uint64_t) v115 + (uint64_t) v137)];
                v139 = v140;
              } else {
                v139 = v135;
              };

              ;
              int64_t v141 = (int64_t) v139;

              ;
              int64_t v142 = (int64_t) v139;

              ;

              ;
              int32_t v143;
              if (v141 >= v29 & v142 < v13) {
                v143 = v136;
              } else {

                ;
                int32_t v144 = v138 ? v38 : v136;
                if (v138) {
                  v126.SetValue(v137, v37);
                };
                v143 = v144;
              };
              v136 = v143;
            };
            v130 = v136;
          };
          v128 = v130;
        };
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);

        ;
        const int32_t v145 = 16;

        ;
        const int32_t v146 = 128;

        ;
        Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v147 = Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v145, v146);
        v147.SetValidShape(v40, v27);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        TPOP<TPipe<0, Direction::DIR_BOTH, 8192, 2, 2, true>, Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, TileSplitAxis::TILE_NO_SPLIT>(v67, v147);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        ;
        Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, 8, 128, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v148;
        TRESHAPE(v148, v147);

        ;
        Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v149 = Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v39, v27);

        ;
        uint64_t v150 = (uint64_t) v20;
        TASSIGN(v149, v150);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        pipe_barrier(PIPE_V);
        TMULS(v149, v148, v41);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        TFREE<TPipe<0, Direction::DIR_BOTH, 8192, 2, 2, true>, TileSplitAxis::TILE_NO_SPLIT>(v67);
        v149.SetValidShape(v39, v124);

        ;
        Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null> v151 = Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null>(v40, v27);

        ;
        uint64_t v152 = (uint64_t) v20;
        TASSIGN(v151, v152);
        pipe_barrier(PIPE_V);
        TFILLPAD<pto::TFillPadMode::InPlace>(v151, v149);
        v151.SetValidShape(v39, v27);

        ;
        int64_t v153 = (int64_t) ((uint64_t) v100 * (uint64_t) v40);

        ;
        int64_t v154 = (int64_t) ((uint64_t) v125 + (uint64_t) v153);

        ;
        int64_t v155 = (int64_t) v128;

        ;
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        if (v155 != v29) {

          ;
          Tile<TileType::Vec, float, 1, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v156 = Tile<TileType::Vec, float, 1, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v25, v27);

          ;
          uint64_t v157 = (uint64_t) v21;
          TASSIGN(v156, v157);
          TSUBS(v156, v59, v36);

          ;
          Tile<TileType::Vec, float, 1, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v158 = Tile<TileType::Vec, float, 1, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v25, v27);

          ;
          uint64_t v159 = (uint64_t) v22;
          TASSIGN(v158, v159);
          pipe_barrier(PIPE_V);
          TMULS(v158, v156, v42);

          ;
          Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null> v160 = Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null>(v39, v27);

          ;
          uint64_t v161 = (uint64_t) v21;
          TASSIGN(v160, v161);
          pipe_barrier(PIPE_V);
          TCOLEXPANDADD(v160, v151, v158);

          ;
          Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v162 = Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v40, v27);

          ;
          uint64_t v163 = (uint64_t) v22;
          TASSIGN(v162, v163);

          ;
          Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v164 = Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v39, v25);

          ;
          uint64_t v165 = (uint64_t) v23;
          TASSIGN(v164, v165);
          pipe_barrier(PIPE_V);
          TROWMAX(v164, v160, v162);

          ;
          Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null> v166 = Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null>(v39, v27);

          ;
          uint64_t v167 = (uint64_t) v21;
          TASSIGN(v166, v167);
          pipe_barrier(PIPE_V);
          TROWEXPANDSUB(v166, v160, v164);

          ;
          Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null> v168 = Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null>(v39, v27);

          ;
          uint64_t v169 = (uint64_t) v21;
          TASSIGN(v168, v169);
          pipe_barrier(PIPE_V);
          TEXP(v168, v166);

          ;
          Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null> v170 = Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null>(v39, v27);

          ;
          uint64_t v171 = (uint64_t) v21;
          TASSIGN(v170, v171);
          pipe_barrier(PIPE_V);
          TCOLEXPANDMUL(v170, v168, v59);

          ;
          Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v172 = Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v40, v27);

          ;
          uint64_t v173 = (uint64_t) v22;
          TASSIGN(v172, v173);

          ;
          Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v174 = Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v39, v25);

          ;
          uint64_t v175 = (uint64_t) v19;
          TASSIGN(v174, v175);
          pipe_barrier(PIPE_V);
          TROWSUM(v174, v170, v172);

          ;
          Tile<TileType::Vec, bfloat16_t, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null> v176 = Tile<TileType::Vec, bfloat16_t, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null>(v39, v27);

          ;
          uint64_t v177 = (uint64_t) v22;
          TASSIGN(v176, v177);
          pipe_barrier(PIPE_V);
          RoundMode v178 = RoundMode::CAST_RINT;
          SaturationMode v179 = SaturationMode::OFF;
          TCVT(v176, v170, v178, v179);
          set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
          wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
          TPUSH<TPipe<0, Direction::DIR_BOTH, 8192, 2, 2, true>, Tile<TileType::Vec, bfloat16_t, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null>, TileSplitAxis::TILE_NO_SPLIT>(v67, v176);

          ;
          int64_t v180 = v154 < v29 ? v29 : v154;

          ;
          __gm__ float* v181 = PTOAS__GLOBAL_TENSOR_DATA(v58);

          ;
          const int64_t v182 = 0;

          ;
          pto::Shape<1, 1, 1, 8, 1> v183 = pto::Shape<1, 1, 1, 8, 1>();

          ;
          pto::Stride<8, 8, 8, 1, 6240> v184 = pto::Stride<8, 8, 8, 1, 6240>();

          ;
          GlobalTensor<float, pto::Shape<1, 1, 1, 8, 1>, pto::Stride<8, 8, 8, 1, 6240>, pto::Layout::DN> v185 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 1>, pto::Stride<8, 8, 8, 1, 6240>, pto::Layout::DN>(v181 + (v182 + v180), v183, v184);
          TSTORE(v185, v164);

          ;
          __gm__ float* v186 = PTOAS__GLOBAL_TENSOR_DATA(v50);

          ;
          const int64_t v187 = 0;

          ;
          pto::Shape<1, 1, 1, 8, 1> v188 = pto::Shape<1, 1, 1, 8, 1>();

          ;
          pto::Stride<8, 8, 8, 1, 6240> v189 = pto::Stride<8, 8, 8, 1, 6240>();

          ;
          GlobalTensor<float, pto::Shape<1, 1, 1, 8, 1>, pto::Stride<8, 8, 8, 1, 6240>, pto::Layout::DN> v190 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 1>, pto::Stride<8, 8, 8, 1, 6240>, pto::Layout::DN>(v186 + (v187 + v180), v188, v189);
          TSTORE(v190, v174);
        } else {

          ;
          Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v191 = Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v40, v27);

          ;
          uint64_t v192 = (uint64_t) v21;
          TASSIGN(v191, v192);

          ;
          Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v193 = Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v39, v25);

          ;
          uint64_t v194 = (uint64_t) v22;
          TASSIGN(v193, v194);
          pipe_barrier(PIPE_V);
          TROWMAX(v193, v151, v191);

          ;
          Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null> v195 = Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null>(v39, v27);

          ;
          uint64_t v196 = (uint64_t) v20;
          TASSIGN(v195, v196);
          pipe_barrier(PIPE_V);
          TROWEXPANDSUB(v195, v151, v193);

          ;
          Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null> v197 = Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null>(v39, v27);

          ;
          uint64_t v198 = (uint64_t) v20;
          TASSIGN(v197, v198);
          pipe_barrier(PIPE_V);
          TEXP(v197, v195);

          ;
          Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v199 = Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v40, v27);

          ;
          uint64_t v200 = (uint64_t) v21;
          TASSIGN(v199, v200);

          ;
          Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v201 = Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v39, v25);

          ;
          uint64_t v202 = (uint64_t) v19;
          TASSIGN(v201, v202);
          pipe_barrier(PIPE_V);
          TROWSUM(v201, v197, v199);

          ;
          Tile<TileType::Vec, bfloat16_t, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null> v203 = Tile<TileType::Vec, bfloat16_t, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null>(v39, v27);

          ;
          uint64_t v204 = (uint64_t) v21;
          TASSIGN(v203, v204);
          pipe_barrier(PIPE_V);
          RoundMode v205 = RoundMode::CAST_RINT;
          SaturationMode v206 = SaturationMode::OFF;
          TCVT(v203, v197, v205, v206);
          set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
          wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
          TPUSH<TPipe<0, Direction::DIR_BOTH, 8192, 2, 2, true>, Tile<TileType::Vec, bfloat16_t, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null>, TileSplitAxis::TILE_NO_SPLIT>(v67, v203);

          ;
          int64_t v207 = v154 < v29 ? v29 : v154;

          ;
          __gm__ float* v208 = PTOAS__GLOBAL_TENSOR_DATA(v58);

          ;
          const int64_t v209 = 0;

          ;
          pto::Shape<1, 1, 1, 8, 1> v210 = pto::Shape<1, 1, 1, 8, 1>();

          ;
          pto::Stride<8, 8, 8, 1, 6240> v211 = pto::Stride<8, 8, 8, 1, 6240>();

          ;
          GlobalTensor<float, pto::Shape<1, 1, 1, 8, 1>, pto::Stride<8, 8, 8, 1, 6240>, pto::Layout::DN> v212 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 1>, pto::Stride<8, 8, 8, 1, 6240>, pto::Layout::DN>(v208 + (v209 + v207), v210, v211);
          TSTORE(v212, v193);

          ;
          __gm__ float* v213 = PTOAS__GLOBAL_TENSOR_DATA(v50);

          ;
          const int64_t v214 = 0;

          ;
          pto::Shape<1, 1, 1, 8, 1> v215 = pto::Shape<1, 1, 1, 8, 1>();

          ;
          pto::Stride<8, 8, 8, 1, 6240> v216 = pto::Stride<8, 8, 8, 1, 6240>();

          ;
          GlobalTensor<float, pto::Shape<1, 1, 1, 8, 1>, pto::Stride<8, 8, 8, 1, 6240>, pto::Layout::DN> v217 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 1>, pto::Stride<8, 8, 8, 1, 6240>, pto::Layout::DN>(v213 + (v214 + v207), v215, v216);
          TSTORE(v217, v201);
        };
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
      };
    };
  } else {

    ;
    int64_t v218 = (int64_t) v16;

    ;
    int32_t v219 = (v1)[v30];

    ;
    int64_t v220 = (int64_t) ((uint64_t) ((int64_t) v219) + (uint64_t) v31);

    ;
    const int64_t v221 = 1;

    ;
    const int64_t v222 = 0;

    ;
    int64_t v223 = v220 / v27;

    ;
    bool v224 = v220 < v222;

    ;
    bool v225 = v27 < v222;

    ;
    bool v226 = v224 == v225;

    ;
    int64_t v227 = v220 % v27 != v222 && v224 != v225 ? v223 - v221 : v223;

    ;
    int64_t v228 = (int64_t) ((uint64_t) v227 + (uint64_t) v25);

    ;
    int64_t v229 = (int64_t) ((uint64_t) v228 * (uint64_t) v24);

    ;
    int64_t v230 = (int64_t) ((uint64_t) v229 - (uint64_t) v218);

    ;
    int64_t v231 = (int64_t) ((uint64_t) v230 + (uint64_t) v32);

    ;
    const int64_t v232 = 1;

    ;
    const int64_t v233 = 0;

    ;
    int64_t v234 = v231 / v33;

    ;
    bool v235 = v231 < v233;

    ;
    bool v236 = v33 < v233;

    ;
    bool v237 = v235 == v236;

    ;
    int64_t v238 = v231 % v33 != v233 && v235 != v236 ? v234 - v232 : v234;

    ;
    for (int64_t v239 = v29; v239 < (v238 < v29 ? v29 : v238); v239 += v25) {

      ;
      int64_t v240 = (int64_t) ((uint64_t) v239 * (uint64_t) v33);

      ;
      int64_t v241 = (int64_t) ((uint64_t) v218 + (uint64_t) v240);

      ;
      int64_t v242 = v241 % v24;

      ;
      int64_t v243 = v242 < v29 ? (int64_t) ((uint64_t) v242 + (uint64_t) v24) : v242;

      ;
      const int64_t v244 = 1;

      ;
      const int64_t v245 = 0;

      ;
      int64_t v246 = v241 / v24;

      ;
      bool v247 = v241 < v245;

      ;
      bool v248 = v24 < v245;

      ;
      bool v249 = v247 == v248;

      ;
      int64_t v250 = v241 % v24 != v245 && v247 != v248 ? v246 - v244 : v246;

      ;
      int32_t v251 = (v1)[v243];

      ;
      int64_t v252 = (int64_t) v251;

      ;
      int64_t v253 = (int64_t) ((uint64_t) v252 + (uint64_t) v31);

      ;
      const int64_t v254 = 1;

      ;
      const int64_t v255 = 0;

      ;
      int64_t v256 = v253 / v27;

      ;
      bool v257 = v253 < v255;

      ;
      bool v258 = v27 < v255;

      ;
      bool v259 = v257 == v258;

      ;
      int64_t v260 = v253 % v27 != v255 && v257 != v258 ? v256 - v254 : v256;

      ;
      int64_t v261 = v250 < v25 ? v250 : v25;

      ;
      int32_t v262 = (v5)[v243];

      ;
      int64_t v263 = (int64_t) v262;

      ;
      int64_t v264 = (int64_t) ((uint64_t) v250 - (uint64_t) v25);

      ;
      int64_t v265 = (int64_t) ((uint64_t) v264 * (uint64_t) v27);

      ;
      int64_t v266 = (int64_t) ((uint64_t) v252 - (uint64_t) v265);

      ;
      int64_t v267 = v266 < v29 ? v29 : v266;

      ;
      int64_t v268 = v267 < v27 ? v267 : v27;

      ;
      int64_t v269 = v263 < v29 ? v29 : v263;

      ;
      int64_t v270 = v269 < v27 ? v269 : v27;

      ;
      int64_t v271 = (int64_t) ((uint64_t) v25 - (uint64_t) v261);

      ;
      int64_t v272 = (int64_t) ((uint64_t) v270 * (uint64_t) v271);

      ;
      int64_t v273 = (int64_t) ((uint64_t) v268 * (uint64_t) v261);

      ;
      if (v250 < (int64_t) ((uint64_t) v260 + (uint64_t) v25)) {

        ;
        Tile<TileType::Vec, float, 1, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v274 = Tile<TileType::Vec, float, 1, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v29, v29);

        ;
        uint64_t v275 = (uint64_t) v19;
        TASSIGN(v274, v275);

        ;

        ;
        int32_t v276;
        if (v250 == v29) {
          v276 = v35;
        } else {

          ;
          int32_t v277 = (v8)[(int64_t) ((uint64_t) v264 * (uint64_t) v28)];

          ;

          ;
          int32_t v278;
          if ((int64_t) v277 >= v29) {
            v278 = v35;
          } else {

            ;
            Tile<TileType::Vec, float, 1, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v279 = Tile<TileType::Vec, float, 1, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v29, v29);

            ;
            uint64_t v280 = (uint64_t) v20;
            TASSIGN(v279, v280);
            pipe_barrier(PIPE_V);
            TEXPANDS(v279, v36);
            pipe_barrier(PIPE_V);
            uint16_t v281 = static_cast<uint16_t>(v29);
            uint16_t v282 = static_cast<uint16_t>(v29);
            TINSERT(v274, v279, v281, v282);
            set_flag(PIPE_V, PIPE_S, EVENT_ID1);

            ;
            int32_t v283 = (v10)[v265];
            wait_flag(PIPE_V, PIPE_S, EVENT_ID1);

            ;
            int32_t v284;
            v284 = v35;
            for (int64_t v285 = v29; v285 < v27; v285 += v25) {

              ;
              bool v286 = v285 < (int64_t) ((uint64_t) v272 + (uint64_t) v273);

              ;
              int32_t v287;
              if (v286) {

                ;
                int32_t v288 = (v10)[(int64_t) ((uint64_t) v265 + (uint64_t) v285)];
                v287 = v288;
              } else {
                v287 = v283;
              };

              ;
              int64_t v289 = (int64_t) v287;

              ;
              int64_t v290 = (int64_t) v287;

              ;

              ;
              int32_t v291;
              if (v289 >= v29 & v290 < v13) {
                v291 = v284;
              } else {

                ;
                int32_t v292 = v286 ? v38 : v284;
                if (v286) {
                  v274.SetValue(v285, v37);
                };
                v291 = v292;
              };
              v284 = v291;
            };
            v278 = v284;
          };
          v276 = v278;
        };
        set_flag(PIPE_S, PIPE_V, EVENT_ID1);

        ;
        const int32_t v293 = 16;

        ;
        const int32_t v294 = 128;

        ;
        Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v295 = Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v293, v294);
        v295.SetValidShape(v29, v29);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        TPOP<TPipe<0, Direction::DIR_BOTH, 8192, 2, 2, true>, Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, TileSplitAxis::TILE_NO_SPLIT>(v67, v295);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

        ;
        Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v296 = Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v29, v29);

        ;
        uint64_t v297 = (uint64_t) v20;
        TASSIGN(v296, v297);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        pipe_barrier(PIPE_V);
        TMULS(v296, v295, v41);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
        TFREE<TPipe<0, Direction::DIR_BOTH, 8192, 2, 2, true>, TileSplitAxis::TILE_NO_SPLIT>(v67);
        v296.SetValidShape(v29, v29);

        ;
        Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null> v298 = Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null>(v29, v29);

        ;
        uint64_t v299 = (uint64_t) v20;
        TASSIGN(v298, v299);
        pipe_barrier(PIPE_V);
        TFILLPAD<pto::TFillPadMode::InPlace>(v298, v296);
        v298.SetValidShape(v29, v29);

        ;
        int64_t v300 = (int64_t) v276;

        ;
        wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        if (v300 != v29) {

          ;
          Tile<TileType::Vec, float, 1, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v301 = Tile<TileType::Vec, float, 1, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v29, v29);

          ;
          uint64_t v302 = (uint64_t) v21;
          TASSIGN(v301, v302);
          TSUBS(v301, v63, v36);

          ;
          Tile<TileType::Vec, float, 1, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v303 = Tile<TileType::Vec, float, 1, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v29, v29);

          ;
          uint64_t v304 = (uint64_t) v22;
          TASSIGN(v303, v304);
          pipe_barrier(PIPE_V);
          TMULS(v303, v301, v42);

          ;
          Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null> v305 = Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null>(v29, v29);

          ;
          uint64_t v306 = (uint64_t) v21;
          TASSIGN(v305, v306);
          pipe_barrier(PIPE_V);
          TCOLEXPANDADD(v305, v298, v303);

          ;
          Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v307 = Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v29, v29);

          ;
          uint64_t v308 = (uint64_t) v22;
          TASSIGN(v307, v308);

          ;
          Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v309 = Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v29, v29);

          ;
          uint64_t v310 = (uint64_t) v22;
          TASSIGN(v309, v310);

          ;
          Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null> v311 = Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null>(v29, v29);

          ;
          uint64_t v312 = (uint64_t) v21;
          TASSIGN(v311, v312);
          pipe_barrier(PIPE_V);
          TROWEXPANDSUB(v311, v305, v309);

          ;
          Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null> v313 = Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null>(v29, v29);

          ;
          uint64_t v314 = (uint64_t) v21;
          TASSIGN(v313, v314);
          pipe_barrier(PIPE_V);
          TEXP(v313, v311);

          ;
          Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null> v315 = Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null>(v29, v29);

          ;
          uint64_t v316 = (uint64_t) v21;
          TASSIGN(v315, v316);
          pipe_barrier(PIPE_V);
          TCOLEXPANDMUL(v315, v313, v63);

          ;
          Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v317 = Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v29, v29);

          ;
          uint64_t v318 = (uint64_t) v22;
          TASSIGN(v317, v318);

          ;
          Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v319 = Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v29, v29);

          ;
          uint64_t v320 = (uint64_t) v22;
          TASSIGN(v319, v320);

          ;
          Tile<TileType::Vec, bfloat16_t, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null> v321 = Tile<TileType::Vec, bfloat16_t, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null>(v29, v29);

          ;
          uint64_t v322 = (uint64_t) v22;
          TASSIGN(v321, v322);
          pipe_barrier(PIPE_V);
          RoundMode v323 = RoundMode::CAST_RINT;
          SaturationMode v324 = SaturationMode::OFF;
          TCVT(v321, v315, v323, v324);
          set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
          wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
          TPUSH<TPipe<0, Direction::DIR_BOTH, 8192, 2, 2, true>, Tile<TileType::Vec, bfloat16_t, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null>, TileSplitAxis::TILE_NO_SPLIT>(v67, v321);
        } else {

          ;
          Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v325 = Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v29, v29);

          ;
          uint64_t v326 = (uint64_t) v21;
          TASSIGN(v325, v326);

          ;
          Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v327 = Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v29, v29);

          ;
          uint64_t v328 = (uint64_t) v21;
          TASSIGN(v327, v328);

          ;
          Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null> v329 = Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null>(v29, v29);

          ;
          uint64_t v330 = (uint64_t) v20;
          TASSIGN(v329, v330);
          pipe_barrier(PIPE_V);
          TROWEXPANDSUB(v329, v298, v327);

          ;
          Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null> v331 = Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null>(v29, v29);

          ;
          uint64_t v332 = (uint64_t) v20;
          TASSIGN(v331, v332);
          pipe_barrier(PIPE_V);
          TEXP(v331, v329);

          ;
          Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v333 = Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v29, v29);

          ;
          uint64_t v334 = (uint64_t) v21;
          TASSIGN(v333, v334);

          ;
          Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v335 = Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v29, v29);

          ;
          uint64_t v336 = (uint64_t) v21;
          TASSIGN(v335, v336);

          ;
          Tile<TileType::Vec, bfloat16_t, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null> v337 = Tile<TileType::Vec, bfloat16_t, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null>(v29, v29);

          ;
          uint64_t v338 = (uint64_t) v21;
          TASSIGN(v337, v338);
          pipe_barrier(PIPE_V);
          RoundMode v339 = RoundMode::CAST_RINT;
          SaturationMode v340 = SaturationMode::OFF;
          TCVT(v337, v331, v339, v340);
          set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
          wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
          TPUSH<TPipe<0, Direction::DIR_BOTH, 8192, 2, 2, true>, Tile<TileType::Vec, bfloat16_t, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Min, CompactMode::Null>, TileSplitAxis::TILE_NO_SPLIT>(v67, v337);
        };
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
      };
    };
  }
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
  #endif // __DAV_VEC__

  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}

static __aicore__ inline void enter(__gm__ int64_t* args, int index, int width, int sub, int cohort)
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
    int32_t __pypto_spmd_block_idx = index;
    int32_t __pypto_spmd_block_num = width;

    // Unpack tensor: fwd_hca_cmp_seq_lens_inline36309__ssa_v0
    __gm__ Tensor* fwd_hca_cmp_seq_lens_inline36309__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[0]);
    __gm__ int32_t* fwd_hca_cmp_seq_lens_inline36309__ssa_v0 = reinterpret_cast<__gm__ int32_t*>(fwd_hca_cmp_seq_lens_inline36309__ssa_v0_tensor->buffer.addr) + fwd_hca_cmp_seq_lens_inline36309__ssa_v0_tensor->start_offset;

    // Unpack tensor: sparse_blk_li_inline42538__ssa_v0
    __gm__ Tensor* sparse_blk_li_inline42538__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[1]);
    __gm__ float* sparse_blk_li_inline42538__ssa_v0 = reinterpret_cast<__gm__ float*>(sparse_blk_li_inline42538__ssa_v0_tensor->buffer.addr) + sparse_blk_li_inline42538__ssa_v0_tensor->start_offset + (cohort * 3120);

    // Unpack tensor: sparse_blk_mi_inline42537__ssa_v0
    __gm__ Tensor* sparse_blk_mi_inline42537__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[2]);
    __gm__ float* sparse_blk_mi_inline42537__ssa_v0 = reinterpret_cast<__gm__ float*>(sparse_blk_mi_inline42537__ssa_v0_tensor->buffer.addr) + sparse_blk_mi_inline42537__ssa_v0_tensor->start_offset + (cohort * 3120);
    const int64_t cohort_lo = sparse_blk_mi_inline42537__ssa_v0_tensor->start_offset / 1040 + cohort * 3;

    // Unpack tensor: sparse_blk_oi_inline42539__ssa_v0
    __gm__ Tensor* sparse_blk_oi_inline42539__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[3]);
    __gm__ float* sparse_blk_oi_inline42539__ssa_v0 = reinterpret_cast<__gm__ float*>(sparse_blk_oi_inline42539__ssa_v0_tensor->buffer.addr) + sparse_blk_oi_inline42539__ssa_v0_tensor->start_offset + (cohort * 1597440);

    // Unpack tensor: swa_lens_inline36182__ssa_v0
    __gm__ Tensor* swa_lens_inline36182__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[4]);
    __gm__ int32_t* swa_lens_inline36182__ssa_v0 = reinterpret_cast<__gm__ int32_t*>(swa_lens_inline36182__ssa_v0_tensor->buffer.addr) + swa_lens_inline36182__ssa_v0_tensor->start_offset;

    // Unpack tensor: swa_indices_inline36181__ssa_v1
    __gm__ Tensor* swa_indices_inline36181__ssa_v1_tensor = reinterpret_cast<__gm__ Tensor*>(args[5]);
    __gm__ int32_t* swa_indices_inline36181__ssa_v1 = reinterpret_cast<__gm__ int32_t*>(swa_indices_inline36181__ssa_v1_tensor->buffer.addr) + swa_indices_inline36181__ssa_v1_tensor->start_offset;

    // Unpack tensor: ori_kv_flat_inline42495__ssa_v0
    __gm__ Tensor* ori_kv_flat_inline42495__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[6]);
    __gm__ bfloat16_t* ori_kv_flat_inline42495__ssa_v0 = reinterpret_cast<__gm__ bfloat16_t*>(ori_kv_flat_inline42495__ssa_v0_tensor->buffer.addr) + ori_kv_flat_inline42495__ssa_v0_tensor->start_offset;

    // Unpack tensor: cmp_run_bases_inline42497__ssa_v0
    __gm__ Tensor* cmp_run_bases_inline42497__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[7]);
    __gm__ int32_t* cmp_run_bases_inline42497__ssa_v0 = reinterpret_cast<__gm__ int32_t*>(cmp_run_bases_inline42497__ssa_v0_tensor->buffer.addr) + cmp_run_bases_inline42497__ssa_v0_tensor->start_offset;

    // Unpack tensor: cmp_kv_flat_inline42496__ssa_v0
    __gm__ Tensor* cmp_kv_flat_inline42496__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[8]);
    __gm__ bfloat16_t* cmp_kv_flat_inline42496__ssa_v0 = reinterpret_cast<__gm__ bfloat16_t*>(cmp_kv_flat_inline42496__ssa_v0_tensor->buffer.addr) + cmp_kv_flat_inline42496__ssa_v0_tensor->start_offset;

    // Unpack tensor: s_hca_cmp_block_table__ssa_v0
    __gm__ Tensor* s_hca_cmp_block_table__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[9]);
    __gm__ int32_t* s_hca_cmp_block_table__ssa_v0 = reinterpret_cast<__gm__ int32_t*>(s_hca_cmp_block_table__ssa_v0_tensor->buffer.addr) + s_hca_cmp_block_table__ssa_v0_tensor->start_offset;

    // Unpack tensor: q_flat_inline42535__ssa_v0
    __gm__ Tensor* q_flat_inline42535__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[10]);
    __gm__ bfloat16_t* q_flat_inline42535__ssa_v0 = reinterpret_cast<__gm__ bfloat16_t*>(q_flat_inline42535__ssa_v0_tensor->buffer.addr) + q_flat_inline42535__ssa_v0_tensor->start_offset;

    // Unpack tensor: __gm_pipe_buffer
    __gm__ Tensor* __gm_pipe_buffer_tensor = reinterpret_cast<__gm__ Tensor*>(args[11]);
    // SPMD: shard GM pipe workspace by logical block_idx to avoid overlap.
    int64_t __pypto_gm_block_num = static_cast<int64_t>(__pypto_spmd_block_num);
    if (__pypto_gm_block_num <= 0) __pypto_gm_block_num = 1;
    int64_t __pypto_gm_total_elems = (static_cast<int64_t>(__gm_pipe_buffer_tensor->shapes[0]) / 2);
    int64_t __pypto_gm_elems_per_block = __pypto_gm_total_elems / __pypto_gm_block_num;
    int64_t __pypto_gm_block_offset = static_cast<int64_t>(__pypto_spmd_block_idx) * __pypto_gm_elems_per_block;
    __gm__ float* __gm_pipe_buffer = reinterpret_cast<__gm__ float*>(__gm_pipe_buffer_tensor->buffer.addr) + __gm_pipe_buffer_tensor->start_offset + __pypto_gm_block_offset + cohort * __pypto_gm_total_elems;

    // Unpack scalar: cmp_block_num_inline42494__ssa_v0
    union { uint64_t u64; int64_t val; } cmp_block_num_inline42494__ssa_v0_conv;
#if LOWLAT_MK2_ECHO
    cmp_block_num_inline42494__ssa_v0_conv.u64 = args[31];
#else
    cmp_block_num_inline42494__ssa_v0_conv.u64 = args[30];
#endif
    int64_t cmp_block_num_inline42494__ssa_v0 = cmp_block_num_inline42494__ssa_v0_conv.val;

    // Unpack scalar: head_base_inline42536__ssa_v0
    union { uint64_t u64; int64_t val; } head_base_inline42536__ssa_v0_conv;
#if LOWLAT_MK2_ECHO
    head_base_inline42536__ssa_v0_conv.u64 = args[32];
#else
    head_base_inline42536__ssa_v0_conv.u64 = args[31];
#endif
    int64_t head_base_inline42536__ssa_v0 = head_base_inline42536__ssa_v0_conv.val;

    // Extract dynamic dim: ori_block_num_inline42493__ssa_v0
    int64_t ori_block_num_inline42493__ssa_v0 = (static_cast<int64_t>(ori_kv_flat_inline42495__ssa_v0_tensor->shapes[0]) / 128);

    sparse_blk_mi_inline42537__ssa_v0 -= cohort_lo * 1040;

    sparse_blk_li_inline42538__ssa_v0 -= cohort_lo * 1040;

    sparse_blk_oi_inline42539__ssa_v0 -= cohort_lo * 532480;
    // Forward to ptoas-generated function
    qk_pv_3_aic(fwd_hca_cmp_seq_lens_inline36309__ssa_v0, sparse_blk_li_inline42538__ssa_v0, sparse_blk_mi_inline42537__ssa_v0, sparse_blk_oi_inline42539__ssa_v0, swa_lens_inline36182__ssa_v0, swa_indices_inline36181__ssa_v1, ori_kv_flat_inline42495__ssa_v0, cmp_run_bases_inline42497__ssa_v0, cmp_kv_flat_inline42496__ssa_v0, s_hca_cmp_block_table__ssa_v0, q_flat_inline42535__ssa_v0, __gm_pipe_buffer, cmp_block_num_inline42494__ssa_v0, head_base_inline42536__ssa_v0, ori_block_num_inline42493__ssa_v0, (__pypto_spmd_block_idx / 3) * 6 + cohort_lo + __pypto_spmd_block_idx % 3, 24);
}

}

#endif // LOWLAT_UNIT_qk_hca_cube

#if defined(LOWLAT_UNIT_qk_swa_cube)

// Preserved QK, softmax and PV phase. Family-specific cohort order is part of the contract.

namespace phase_qk {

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

static __aicore__ void qk_pv_aic(__gm__ int32_t* v1, __gm__ int32_t* v2, __gm__ bfloat16_t* v3, __gm__ bfloat16_t* v4, __gm__ float* v5, __gm__ float* v6, __gm__ float* v7, __gm__ float* v8, __gm__ float* v9, int64_t v10, int64_t v11, int32_t v12, int32_t v13) {
  using T = float;

  #if defined(__DAV_CUBE__)
  const int64_t v14 = 32;

  const int64_t v15 = 32768;

  const int64_t v16 = 16384;

  const int64_t v17 = 0;

  const int64_t v18 = 4096;

  const int64_t v19 = 128;

  const int64_t v20 = 1;

  const int64_t v21 = 512;

  const int64_t v22 = 384;

  const int64_t v23 = 96;

  const int64_t v24 = 16;

  const int64_t v25 = 0;

  const int32_t v26 = 1;

  const int32_t v27 = 0;

  const int64_t v28 = 64;

  const int64_t v29 = 8;

  const int64_t v30 = 256;

  const int64_t v31 = 32;

  int64_t v32 = (int64_t) ((uint64_t) v11 * (uint64_t) v19);

  const int64_t v33 = 1;

  const int64_t v34 = 1;

  const int64_t v35 = 1;

  int64_t v36 = v32 * v21;

  int64_t v37 = v35 * v36;

  pto::Shape<1, 1, 1, -1, -1> v38 = pto::Shape<1, 1, 1, -1, -1>(v33, v34, v35, v32, v21);

  pto::Stride<-1, -1, -1, -1, -1> v39 = pto::Stride<-1, -1, -1, -1, -1>(v34 * v37, v37, v36, v21, v20);

  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v40 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v3, v38, v39);

  const int64_t v41 = 1;

  const int64_t v42 = 1;

  const int64_t v43 = 1;

  int64_t v44 = v22 * v21;

  int64_t v45 = v43 * v44;

  pto::Shape<1, 1, 1, -1, -1> v46 = pto::Shape<1, 1, 1, -1, -1>(v41, v42, v43, v22, v21);

  pto::Stride<-1, -1, -1, -1, -1> v47 = pto::Stride<-1, -1, -1, -1, -1>(v42 * v45, v45, v44, v21, v20);

  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v48 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v4, v46, v47);

  const int64_t v49 = 1;

  const int64_t v50 = 1;

  const int64_t v51 = 1;

  int64_t v52 = v23 * v21;

  int64_t v53 = v51 * v52;

  pto::Shape<1, 1, 1, -1, -1> v54 = pto::Shape<1, 1, 1, -1, -1>(v49, v50, v51, v23, v21);

  pto::Stride<-1, -1, -1, -1, -1> v55 = pto::Stride<-1, -1, -1, -1, -1>(v50 * v53, v53, v52, v21, v20);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v56 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v8, v54, v55);

  Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v57 = Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v19, v21);

  uint64_t v58 = (uint64_t) v15;
  TASSIGN(v57, v58);

  Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v59 = Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v19, v21);

  uint64_t v60 = (uint64_t) v15;
  TASSIGN(v59, v60);

  Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v61 = Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v19, v21);

  uint64_t v62 = (uint64_t) v15;
  TASSIGN(v61, v62);

  Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v63 = Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v19, v21);

  uint64_t v64 = (uint64_t) v15;
  TASSIGN(v63, v64);

  Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v65 = Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v19, v21);

  uint64_t v66 = (uint64_t) v15;
  TASSIGN(v65, v66);
  auto v67 = TPipe<0, Direction::DIR_BOTH, 8192, 2, 2, true>(v9, v27, v27);

  int64_t v68 = (int64_t) v12;

  int64_t v69 = (int64_t) ((uint64_t) v68 * (uint64_t) v24);

  int64_t v70 = (int64_t) ((uint64_t) v68 * (uint64_t) v19);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);

  int32_t v71 = (v1)[v70];

  int64_t v72 = (int64_t) v71;

  int64_t v73 = v72 < v25 ? v25 : v72;

  int64_t v74 = v73 % v19;

  int64_t v75 = v74 < v25 ? (int64_t) ((uint64_t) v74 + (uint64_t) v19) : v74;

  int64_t v76 = (int64_t) ((uint64_t) v19 - (uint64_t) v75);

  int64_t v77 = v76 % v19;

  int64_t v78 = v77 < v25 ? (int64_t) ((uint64_t) v77 + (uint64_t) v19) : v77;

  int32_t v79 = (v1)[(int64_t) ((uint64_t) v70 + (uint64_t) v78)];

  int64_t v80 = (int64_t) v79;

  int64_t v81 = v80 < v25 ? v25 : v80;

  int32_t v82 = (v2)[v68];

  int64_t v83 = (int64_t) v82;

  int64_t v84 = v83 < v25 ? v25 : v83;

  int64_t v85 = v84 < v19 ? v84 : v19;

  Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v86 = Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v19, v21);

  uint64_t v87 = (uint64_t) v15;
  TASSIGN(v86, v87);

  int32_t v88;
  if (v72 >= v25) {

    ;

    ;
    int32_t v89;
    if (v85 <= v76) {
      v89 = v26;
    } else {

      ;
      int32_t v90 = (int32_t) (v80 >= v25);
      v89 = v90;
    };
    v88 = v89;
  } else {
    v88 = v27;
  }

  int64_t v91 = (int64_t) v88;

  if (v91 == v20) {

    ;
    Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v92 = Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v76);

    ;
    uint64_t v93 = (uint64_t) v15;
    TASSIGN(v92, v93);

    ;
    int64_t v94 = v73 < v25 ? v25 : v73;

    ;
    const int64_t v95 = 0;

    ;
    __gm__ bfloat16_t* v96 = PTOAS__GLOBAL_TENSOR_DATA(v40);

    ;
    const int64_t v97 = 1;

    ;
    const int64_t v98 = 1;

    ;
    const int64_t v99 = 1;

    ;
    int64_t v100 = v76 * v21;

    ;
    int64_t v101 = v99 * v100;

    ;
    pto::Shape<1, 1, 1, -1, 512> v102 = pto::Shape<1, 1, 1, -1, 512>(v97, v98, v99, v76, v21);

    ;
    pto::Stride<-1, -1, -1, -1, -1> v103 = pto::Stride<-1, -1, -1, -1, -1>(v98 * v101, v101, v100, v21, v20);

    ;
    GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v104 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v96 + (v95 + v94 * v21 + v25 * v20), v102, v103);
    TLOAD(v92, v104);

    ;
    if (v75 > v25) {

      ;
      int64_t v105 = (int64_t) ((uint64_t) v76 * (uint64_t) v14);

      ;
      int64_t v106 = (int64_t) ((uint64_t) v105 + (uint64_t) v15);

      ;
      Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v107 = Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, -1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v75);

      ;
      uint64_t v108 = (uint64_t) v106;
      TASSIGN(v107, v108);

      ;
      int64_t v109 = v81 < v25 ? v25 : v81;

      ;
      const int64_t v110 = 0;

      ;
      __gm__ bfloat16_t* v111 = PTOAS__GLOBAL_TENSOR_DATA(v40);

      ;
      const int64_t v112 = 1;

      ;
      const int64_t v113 = 1;

      ;
      const int64_t v114 = 1;

      ;
      int64_t v115 = v75 * v21;

      ;
      int64_t v116 = v114 * v115;

      ;
      pto::Shape<1, 1, 1, -1, 512> v117 = pto::Shape<1, 1, 1, -1, 512>(v112, v113, v114, v75, v21);

      ;
      pto::Stride<-1, -1, -1, -1, -1> v118 = pto::Stride<-1, -1, -1, -1, -1>(v113 * v116, v116, v115, v21, v20);

      ;
      GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v119 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v111 + (v110 + v109 * v21 + v25 * v20), v117, v118);
      TLOAD(v107, v119);
    };

    ;
    int64_t v120 = (int64_t) ((uint64_t) v19 - (uint64_t) v85);

    ;
    if (v120 > v25) {
      for (int64_t v121 = v25; v121 < v120; v121 += v20) {

        ;
        int64_t v122 = (int64_t) ((uint64_t) v85 + (uint64_t) v121);

        ;
        int64_t v123 = (int64_t) ((uint64_t) v122 * (uint64_t) v14);

        ;
        int64_t v124 = (int64_t) ((uint64_t) v123 + (uint64_t) v15);

        ;
        Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, 1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v125;

        ;
        uint64_t v126 = (uint64_t) v124;
        TASSIGN(v125, v126);

        ;
        __gm__ bfloat16_t* v127 = PTOAS__GLOBAL_TENSOR_DATA(v40);

        ;
        const int64_t v128 = 0;

        ;
        const int64_t v129 = 512;

        ;
        pto::Shape<1, 1, 1, 1, 512> v130 = pto::Shape<1, 1, 1, 1, 512>();

        ;
        pto::Stride<512, 512, 512, 512, 1> v131 = pto::Stride<512, 512, 512, 512, 1>();

        ;
        GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<512, 512, 512, 512, 1>, pto::Layout::ND> v132 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<512, 512, 512, 512, 1>, pto::Layout::ND>(v127 + (v128 + v94 * v129), v130, v131);
        TLOAD(v125, v132);
      };
    };
  } else {

    ;
    int64_t v133 = (int64_t) ((uint64_t) v68 * (uint64_t) v28);

    ;
    int64_t v134 = (int64_t) ((uint64_t) v133 + (uint64_t) v10);
    for (int64_t v135 = v25; v135 < v19; v135 += v20) {

      ;
      int32_t v136 = (v1)[(int64_t) ((uint64_t) v70 + (uint64_t) v135)];

      ;
      if (v135 < v85) {

        ;
        int64_t v137 = (int64_t) v136;

        ;
        if (v137 >= v25) {

          ;
          int64_t v138 = (int64_t) ((uint64_t) v135 * (uint64_t) v14);

          ;
          int64_t v139 = (int64_t) ((uint64_t) v138 + (uint64_t) v15);

          ;
          Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, 1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v140;

          ;
          uint64_t v141 = (uint64_t) v139;
          TASSIGN(v140, v141);

          ;
          int64_t v142 = v137 < v25 ? v25 : v137;

          ;
          __gm__ bfloat16_t* v143 = PTOAS__GLOBAL_TENSOR_DATA(v40);

          ;
          const int64_t v144 = 0;

          ;
          const int64_t v145 = 512;

          ;
          pto::Shape<1, 1, 1, 1, 512> v146 = pto::Shape<1, 1, 1, 1, 512>();

          ;
          pto::Stride<512, 512, 512, 512, 1> v147 = pto::Stride<512, 512, 512, 512, 1>();

          ;
          GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<512, 512, 512, 512, 1>, pto::Layout::ND> v148 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<512, 512, 512, 512, 1>, pto::Layout::ND>(v143 + (v144 + v142 * v145), v146, v147);
          TLOAD(v140, v148);
        } else {

          ;
          int64_t v149 = (int64_t) ((uint64_t) v135 * (uint64_t) v14);

          ;
          int64_t v150 = (int64_t) ((uint64_t) v149 + (uint64_t) v15);

          ;
          Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, 1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v151;

          ;
          uint64_t v152 = (uint64_t) v150;
          TASSIGN(v151, v152);

          ;
          int64_t v153 = v134 < v25 ? v25 : v134;

          ;
          __gm__ bfloat16_t* v154 = PTOAS__GLOBAL_TENSOR_DATA(v48);

          ;
          const int64_t v155 = 0;

          ;
          const int64_t v156 = 512;

          ;
          pto::Shape<1, 1, 1, 1, 512> v157 = pto::Shape<1, 1, 1, 1, 512>();

          ;
          pto::Stride<512, 512, 512, 512, 1> v158 = pto::Stride<512, 512, 512, 512, 1>();

          ;
          GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<512, 512, 512, 512, 1>, pto::Layout::ND> v159 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<512, 512, 512, 512, 1>, pto::Layout::ND>(v154 + (v155 + v153 * v156), v157, v158);
          TLOAD(v151, v159);
        };
      } else {

        ;
        int64_t v160 = (int64_t) ((uint64_t) v135 * (uint64_t) v14);

        ;
        int64_t v161 = (int64_t) ((uint64_t) v160 + (uint64_t) v15);

        ;
        Tile<TileType::Mat, bfloat16_t, 128, 512, BLayout::ColMajor, 1, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v162;

        ;
        uint64_t v163 = (uint64_t) v161;
        TASSIGN(v162, v163);

        ;
        int64_t v164 = v134 < v25 ? v25 : v134;

        ;
        __gm__ bfloat16_t* v165 = PTOAS__GLOBAL_TENSOR_DATA(v48);

        ;
        const int64_t v166 = 0;

        ;
        const int64_t v167 = 512;

        ;
        pto::Shape<1, 1, 1, 1, 512> v168 = pto::Shape<1, 1, 1, 1, 512>();

        ;
        pto::Stride<512, 512, 512, 512, 1> v169 = pto::Stride<512, 512, 512, 512, 1>();

        ;
        GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<512, 512, 512, 512, 1>, pto::Layout::ND> v170 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 512>, pto::Stride<512, 512, 512, 512, 1>, pto::Layout::ND>(v165 + (v166 + v164 * v167), v168, v169);
        TLOAD(v162, v170);
      };
    };
  }

  int64_t v171 = (int64_t) ((uint64_t) v68 * (uint64_t) v28);

  int64_t v172 = (int64_t) ((uint64_t) v171 + (uint64_t) v10);

  Tile<TileType::Mat, bfloat16_t, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v173 = Tile<TileType::Mat, bfloat16_t, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v29, v21);

  uint64_t v174 = (uint64_t) v16;
  TASSIGN(v173, v174);

  int64_t v175 = v172 < v25 ? v25 : v172;

  __gm__ bfloat16_t* v176 = PTOAS__GLOBAL_TENSOR_DATA(v48);

  const int64_t v177 = 0;

  const int64_t v178 = 512;

  pto::Shape<1, 1, 1, 8, 512> v179 = pto::Shape<1, 1, 1, 8, 512>();

  pto::Stride<4096, 4096, 4096, 512, 1> v180 = pto::Stride<4096, 4096, 4096, 512, 1>();

  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 8, 512>, pto::Stride<4096, 4096, 4096, 512, 1>, pto::Layout::ND> v181 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 8, 512>, pto::Stride<4096, 4096, 4096, 512, 1>, pto::Layout::ND>(v176 + (v177 + v175 * v178), v179, v180);
  TLOAD(v173, v181);
  set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

  Tile<TileType::Mat, bfloat16_t, 512, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v182 = Tile<TileType::Mat, bfloat16_t, 512, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v21, v19);

  uint64_t v183 = (uint64_t) v15;
  TASSIGN(v182, v183);

  Tile<TileType::Acc, float, 16, 128, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Normal> v184 = Tile<TileType::Acc, float, 16, 128, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Normal>(v24, v19);

  uint64_t v185 = (uint64_t) v17;
  TASSIGN(v184, v185);
  v184.SetValidShape(v29, v19);
  wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
  for (int64_t v186 = v25; v186 < v21; v186 += v30) {

    ;
    Tile<TileType::Left, bfloat16_t, 16, 128, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal> v187 = Tile<TileType::Left, bfloat16_t, 16, 128, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>(v29, v19);

    ;
    uint64_t v188 = (uint64_t) v17;
    TASSIGN(v187, v188);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    pipe_barrier(PIPE_MTE1);
    uint16_t v189 = static_cast<uint16_t>(v25);
    uint16_t v190 = static_cast<uint16_t>(v186);
    TEXTRACT(v187, v173, v189, v190);

    ;
    Tile<TileType::Right, bfloat16_t, 128, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v191 = Tile<TileType::Right, bfloat16_t, 128, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v19, v19);

    ;
    uint64_t v192 = (uint64_t) v17;
    TASSIGN(v191, v192);
    uint16_t v193 = static_cast<uint16_t>(v186);
    uint16_t v194 = static_cast<uint16_t>(v25);
    TEXTRACT(v191, v182, v193, v194);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

    ;
    Tile<TileType::Left, bfloat16_t, 16, 128, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal> v195 = Tile<TileType::Left, bfloat16_t, 16, 128, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>(v29, v19);

    ;
    uint64_t v196 = (uint64_t) v18;
    TASSIGN(v195, v196);

    ;
    int64_t v197 = (int64_t) ((uint64_t) v186 + (uint64_t) v19);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    uint16_t v198 = static_cast<uint16_t>(v25);
    uint16_t v199 = static_cast<uint16_t>(v197);
    TEXTRACT(v195, v173, v198, v199);

    ;
    Tile<TileType::Right, bfloat16_t, 128, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v200 = Tile<TileType::Right, bfloat16_t, 128, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v19, v19);

    ;
    uint64_t v201 = (uint64_t) v15;
    TASSIGN(v200, v201);
    uint16_t v202 = static_cast<uint16_t>(v197);
    uint16_t v203 = static_cast<uint16_t>(v25);
    TEXTRACT(v200, v182, v202, v203);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);

    ;
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    if (v186 == v25) {
      pipe_barrier(PIPE_M);
      TMATMUL(v184, v187, v191);
    } else {
      pipe_barrier(PIPE_M);
      TMATMUL_ACC(v184, v184, v187, v191);
    };
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    pipe_barrier(PIPE_M);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    TMATMUL_ACC(v184, v184, v195, v200);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  }
  set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
  wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
  TPUSH<TPipe<0, Direction::DIR_BOTH, 8192, 2, 2, true>, Tile<TileType::Acc, float, 16, 128, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Normal>, TileSplitAxis::TILE_NO_SPLIT>(v67, v184);
  set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);

  Tile<TileType::Acc, float, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Normal> v204 = Tile<TileType::Acc, float, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Normal>(v24, v21);

  uint64_t v205 = (uint64_t) v17;
  TASSIGN(v204, v205);
  v204.SetValidShape(v29, v21);

  const int32_t v206 = 16;

  const int32_t v207 = 128;

  Tile<TileType::Mat, bfloat16_t, 16, 128, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v208 = Tile<TileType::Mat, bfloat16_t, 16, 128, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v206, v207);
  v208.SetValidShape(v29, v19);
  TPOP<TPipe<0, Direction::DIR_BOTH, 8192, 2, 2, true>, Tile<TileType::Mat, bfloat16_t, 16, 128, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>, TileSplitAxis::TILE_NO_SPLIT>(v67, v208);
  set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
  wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
  wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
  for (int64_t v209 = v25; v209 < v19; v209 += v28) {

    ;
    Tile<TileType::Left, bfloat16_t, 16, 32, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal> v210 = Tile<TileType::Left, bfloat16_t, 16, 32, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>(v29, v31);

    ;
    uint64_t v211 = (uint64_t) v17;
    TASSIGN(v210, v211);
    pipe_barrier(PIPE_MTE1);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    uint16_t v212 = static_cast<uint16_t>(v25);
    uint16_t v213 = static_cast<uint16_t>(v209);
    TEXTRACT(v210, v208, v212, v213);

    ;
    Tile<TileType::Right, bfloat16_t, 32, 512, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v214 = Tile<TileType::Right, bfloat16_t, 32, 512, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v31, v21);

    ;
    uint64_t v215 = (uint64_t) v17;
    TASSIGN(v214, v215);
    uint16_t v216 = static_cast<uint16_t>(v209);
    uint16_t v217 = static_cast<uint16_t>(v25);
    TEXTRACT(v214, v57, v216, v217);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);

    ;
    Tile<TileType::Left, bfloat16_t, 16, 32, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal> v218 = Tile<TileType::Left, bfloat16_t, 16, 32, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>(v29, v31);

    ;
    uint64_t v219 = (uint64_t) v18;
    TASSIGN(v218, v219);

    ;
    int64_t v220 = (int64_t) ((uint64_t) v209 + (uint64_t) v31);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
    uint16_t v221 = static_cast<uint16_t>(v25);
    uint16_t v222 = static_cast<uint16_t>(v220);
    TEXTRACT(v218, v208, v221, v222);

    ;
    Tile<TileType::Right, bfloat16_t, 32, 512, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v223 = Tile<TileType::Right, bfloat16_t, 32, 512, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v31, v21);

    ;
    uint64_t v224 = (uint64_t) v15;
    TASSIGN(v223, v224);
    uint16_t v225 = static_cast<uint16_t>(v220);
    uint16_t v226 = static_cast<uint16_t>(v25);
    TEXTRACT(v223, v57, v225, v226);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);

    ;
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
    if (v209 == v25) {
      pipe_barrier(PIPE_M);
      TMATMUL(v204, v210, v214);
    } else {
      pipe_barrier(PIPE_M);
      TMATMUL_ACC(v204, v204, v210, v214);
    };
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    pipe_barrier(PIPE_M);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
    TMATMUL_ACC(v204, v204, v218, v223);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
  }
  set_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
  TFREE<TPipe<0, Direction::DIR_BOTH, 8192, 2, 2, true>, TileSplitAxis::TILE_NO_SPLIT>(v67);

  int64_t v227 = v69 < v25 ? v25 : v69;

  __gm__ float* v228 = PTOAS__GLOBAL_TENSOR_DATA(v56);

  const int64_t v229 = 0;

  const int64_t v230 = 512;

  pto::Shape<1, 1, 1, 8, 512> v231 = pto::Shape<1, 1, 1, 8, 512>();

  pto::Stride<4096, 4096, 4096, 512, 1> v232 = pto::Stride<4096, 4096, 4096, 512, 1>();

  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 512>, pto::Stride<4096, 4096, 4096, 512, 1>, pto::Layout::ND> v233 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 512>, pto::Stride<4096, 4096, 4096, 512, 1>, pto::Layout::ND>(v228 + (v229 + v227 * v230), v231, v232);
  wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
  TSTORE(v233, v204);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
  #endif // __DAV_CUBE__

  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}

static __aicore__ void qk_pv_aiv(__gm__ int32_t* v1, __gm__ int32_t* v2, __gm__ bfloat16_t* v3, __gm__ bfloat16_t* v4, __gm__ float* v5, __gm__ float* v6, __gm__ float* v7, __gm__ float* v8, __gm__ float* v9, int64_t v10, int64_t v11, int32_t v12, int32_t v13, int32_t v14) {
  using T = float;

  #if defined(__DAV_VEC__)
  set_mask_norm();
  set_vector_mask(-1, -1);
  const int32_t v15 = 0;

  const int64_t v16 = 32896;

  const int64_t v17 = 16384;

  const int64_t v18 = 24576;

  const int64_t v19 = 32768;

  const int64_t v20 = 32832;

  const int64_t v21 = 6;

  const int64_t v22 = 128;

  const int64_t v23 = 1;

  const int64_t v24 = 96;

  const int64_t v25 = 0;

  const int64_t v26 = 16;

  const int64_t v27 = 8;

  const float v28 = 0.0441941731f;

  const int64_t v29 = 1;

  const int64_t v30 = 1;

  const int64_t v31 = 1;

  int64_t v32 = v21 * v22;

  int64_t v33 = v31 * v32;

  pto::Shape<1, 1, 1, -1, -1> v34 = pto::Shape<1, 1, 1, -1, -1>(v29, v30, v31, v21, v22);

  pto::Stride<-1, -1, -1, -1, -1> v35 = pto::Stride<-1, -1, -1, -1, -1>(v30 * v33, v33, v32, v22, v23);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v36 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v5, v34, v35);

  const int64_t v37 = 1;

  const int64_t v38 = 1;

  const int64_t v39 = 1;

  int64_t v40 = v24 * v23;

  int64_t v41 = v39 * v40;

  pto::Shape<1, 1, 1, -1, -1> v42 = pto::Shape<1, 1, 1, -1, -1>(v37, v38, v39, v24, v23);

  pto::Stride<-1, -1, -1, -1, -1> v43 = pto::Stride<-1, -1, -1, -1, -1>(v38 * v41, v41, v40, v23, v24);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::DN> v44 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::DN>(v6, v42, v43);

  const int64_t v45 = 1;

  const int64_t v46 = 1;

  const int64_t v47 = 1;

  int64_t v48 = v24 * v23;

  int64_t v49 = v47 * v48;

  pto::Shape<1, 1, 1, -1, -1> v50 = pto::Shape<1, 1, 1, -1, -1>(v45, v46, v47, v24, v23);

  pto::Stride<-1, -1, -1, -1, -1> v51 = pto::Stride<-1, -1, -1, -1, -1>(v46 * v49, v49, v48, v23, v24);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::DN> v52 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::DN>(v7, v50, v51);
  auto v53 = TPipe<0, Direction::DIR_BOTH, 8192, 2, 2, true>(v9, v15, v15);

  if ((int64_t) v14 == v25) {

    ;
    int64_t v54 = (int64_t) v12;

    ;
    int64_t v55 = (int64_t) ((uint64_t) v54 * (uint64_t) v26);

    ;
    Tile<TileType::Vec, float, 1, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v56 = Tile<TileType::Vec, float, 1, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v23, v22);

    ;
    uint64_t v57 = (uint64_t) v16;
    TASSIGN(v56, v57);

    ;
    int64_t v58 = v54 < v25 ? v25 : v54;

    ;
    __gm__ float* v59 = PTOAS__GLOBAL_TENSOR_DATA(v36);

    ;
    const int64_t v60 = 0;

    ;
    const int64_t v61 = 128;

    ;
    pto::Shape<1, 1, 1, 1, 128> v62 = pto::Shape<1, 1, 1, 1, 128>();

    ;
    pto::Stride<128, 128, 128, 128, 1> v63 = pto::Stride<128, 128, 128, 128, 1>();

    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, 1, 128>, pto::Stride<128, 128, 128, 128, 1>, pto::Layout::ND> v64 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 128>, pto::Stride<128, 128, 128, 128, 1>, pto::Layout::ND>(v59 + (v60 + v58 * v61), v62, v63);
    TLOAD(v56, v64);

    ;
    const int32_t v65 = 16;

    ;
    const int32_t v66 = 128;

    ;
    Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v67 = Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v65, v66);
    v67.SetValidShape(v26, v22);
    TPOP<TPipe<0, Direction::DIR_BOTH, 8192, 2, 2, true>, Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, TileSplitAxis::TILE_NO_SPLIT>(v53, v67);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    ;
    Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, 8, 128, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v68;
    TRESHAPE(v68, v67);

    ;
    Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v69 = Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v22);

    ;
    uint64_t v70 = (uint64_t) v17;
    TASSIGN(v69, v70);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    TMULS(v69, v68, v28);
    TFREE<TPipe<0, Direction::DIR_BOTH, 8192, 2, 2, true>, TileSplitAxis::TILE_NO_SPLIT>(v53);

    ;
    Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v71 = Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v22);

    ;
    uint64_t v72 = (uint64_t) v17;
    TASSIGN(v71, v72);
    pipe_barrier(PIPE_V);
    TCOLEXPANDADD(v71, v69, v56);

    ;
    Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v73 = Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v26, v22);

    ;
    uint64_t v74 = (uint64_t) v18;
    TASSIGN(v73, v74);

    ;
    Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v75 = Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v23);

    ;
    uint64_t v76 = (uint64_t) v19;
    TASSIGN(v75, v76);
    pipe_barrier(PIPE_V);
    TROWMAX(v75, v71, v73);

    ;
    Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v77 = Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v22);

    ;
    uint64_t v78 = (uint64_t) v17;
    TASSIGN(v77, v78);
    pipe_barrier(PIPE_V);
    TROWEXPANDSUB(v77, v71, v75);

    ;
    Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v79 = Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v22);

    ;
    uint64_t v80 = (uint64_t) v17;
    TASSIGN(v79, v80);
    pipe_barrier(PIPE_V);
    TEXP(v79, v77);

    ;
    Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v81 = Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v26, v22);

    ;
    uint64_t v82 = (uint64_t) v18;
    TASSIGN(v81, v82);

    ;
    Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v83 = Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v23);

    ;
    uint64_t v84 = (uint64_t) v20;
    TASSIGN(v83, v84);
    pipe_barrier(PIPE_V);
    TROWSUM(v83, v79, v81);

    ;
    Tile<TileType::Vec, bfloat16_t, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v85 = Tile<TileType::Vec, bfloat16_t, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v27, v22);

    ;
    uint64_t v86 = (uint64_t) v18;
    TASSIGN(v85, v86);
    pipe_barrier(PIPE_V);
    RoundMode v87 = RoundMode::CAST_RINT;
    SaturationMode v88 = SaturationMode::OFF;
    TCVT(v85, v79, v87, v88);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    TPUSH<TPipe<0, Direction::DIR_BOTH, 8192, 2, 2, true>, Tile<TileType::Vec, bfloat16_t, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, TileSplitAxis::TILE_NO_SPLIT>(v53, v85);

    ;
    int64_t v89 = v55 < v25 ? v25 : v55;

    ;
    __gm__ float* v90 = PTOAS__GLOBAL_TENSOR_DATA(v52);

    ;
    const int64_t v91 = 0;

    ;
    pto::Shape<1, 1, 1, 8, 1> v92 = pto::Shape<1, 1, 1, 8, 1>();

    ;
    pto::Stride<8, 8, 8, 1, 96> v93 = pto::Stride<8, 8, 8, 1, 96>();

    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, 8, 1>, pto::Stride<8, 8, 8, 1, 96>, pto::Layout::DN> v94 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 1>, pto::Stride<8, 8, 8, 1, 96>, pto::Layout::DN>(v90 + (v91 + v89), v92, v93);
    TSTORE(v94, v75);

    ;
    __gm__ float* v95 = PTOAS__GLOBAL_TENSOR_DATA(v44);

    ;
    const int64_t v96 = 0;

    ;
    pto::Shape<1, 1, 1, 8, 1> v97 = pto::Shape<1, 1, 1, 8, 1>();

    ;
    pto::Stride<8, 8, 8, 1, 96> v98 = pto::Stride<8, 8, 8, 1, 96>();

    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, 8, 1>, pto::Stride<8, 8, 8, 1, 96>, pto::Layout::DN> v99 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 1>, pto::Stride<8, 8, 8, 1, 96>, pto::Layout::DN>(v95 + (v96 + v89), v97, v98);
    TSTORE(v99, v83);
  } else {

    ;
    Tile<TileType::Vec, float, 1, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v100 = Tile<TileType::Vec, float, 1, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v25, v25);

    ;
    uint64_t v101 = (uint64_t) v16;
    TASSIGN(v100, v101);

    ;
    const int32_t v102 = 16;

    ;
    const int32_t v103 = 128;

    ;
    Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v104 = Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v102, v103);
    v104.SetValidShape(v25, v25);
    TPOP<TPipe<0, Direction::DIR_BOTH, 8192, 2, 2, true>, Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, TileSplitAxis::TILE_NO_SPLIT>(v53, v104);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

    ;
    Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v105 = Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v25, v25);

    ;
    uint64_t v106 = (uint64_t) v17;
    TASSIGN(v105, v106);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    TMULS(v105, v104, v28);
    TFREE<TPipe<0, Direction::DIR_BOTH, 8192, 2, 2, true>, TileSplitAxis::TILE_NO_SPLIT>(v53);

    ;
    Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v107 = Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v25, v25);

    ;
    uint64_t v108 = (uint64_t) v17;
    TASSIGN(v107, v108);
    pipe_barrier(PIPE_V);
    TCOLEXPANDADD(v107, v105, v100);

    ;
    Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v109 = Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v25, v25);

    ;
    uint64_t v110 = (uint64_t) v18;
    TASSIGN(v109, v110);

    ;
    Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v111 = Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v25, v25);

    ;
    uint64_t v112 = (uint64_t) v18;
    TASSIGN(v111, v112);

    ;
    Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v113 = Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v25, v25);

    ;
    uint64_t v114 = (uint64_t) v17;
    TASSIGN(v113, v114);
    pipe_barrier(PIPE_V);
    TROWEXPANDSUB(v113, v107, v111);

    ;
    Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v115 = Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v25, v25);

    ;
    uint64_t v116 = (uint64_t) v17;
    TASSIGN(v115, v116);
    pipe_barrier(PIPE_V);
    TEXP(v115, v113);

    ;
    Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v117 = Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v25, v25);

    ;
    uint64_t v118 = (uint64_t) v18;
    TASSIGN(v117, v118);

    ;
    Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v119 = Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v25, v25);

    ;
    uint64_t v120 = (uint64_t) v18;
    TASSIGN(v119, v120);

    ;
    Tile<TileType::Vec, bfloat16_t, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v121 = Tile<TileType::Vec, bfloat16_t, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v25, v25);

    ;
    uint64_t v122 = (uint64_t) v18;
    TASSIGN(v121, v122);
    pipe_barrier(PIPE_V);
    RoundMode v123 = RoundMode::CAST_RINT;
    SaturationMode v124 = SaturationMode::OFF;
    TCVT(v121, v115, v123, v124);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    TPUSH<TPipe<0, Direction::DIR_BOTH, 8192, 2, 2, true>, Tile<TileType::Vec, bfloat16_t, 16, 128, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>, TileSplitAxis::TILE_NO_SPLIT>(v53, v121);
  }
  #endif // __DAV_VEC__

  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}

static __aicore__ inline void enter(__gm__ int64_t* args, int index, int width, int sub, int cohort)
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
    int32_t __pypto_spmd_block_idx = index;
    int32_t __pypto_spmd_block_num = width;

    // Unpack tensor: swa_indices_inline36075__ssa_v1
    __gm__ Tensor* swa_indices_inline36075__ssa_v1_tensor = reinterpret_cast<__gm__ Tensor*>(args[0]);
    __gm__ int32_t* swa_indices_inline36075__ssa_v1 = reinterpret_cast<__gm__ int32_t*>(swa_indices_inline36075__ssa_v1_tensor->buffer.addr) + swa_indices_inline36075__ssa_v1_tensor->start_offset;

    // Unpack tensor: swa_lens_inline36076__ssa_v0
    __gm__ Tensor* swa_lens_inline36076__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[1]);
    __gm__ int32_t* swa_lens_inline36076__ssa_v0 = reinterpret_cast<__gm__ int32_t*>(swa_lens_inline36076__ssa_v0_tensor->buffer.addr) + swa_lens_inline36076__ssa_v0_tensor->start_offset;

    // Unpack tensor: ori_kv_flat_inline37239__ssa_v0
    __gm__ Tensor* ori_kv_flat_inline37239__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[2]);
    __gm__ bfloat16_t* ori_kv_flat_inline37239__ssa_v0 = reinterpret_cast<__gm__ bfloat16_t*>(ori_kv_flat_inline37239__ssa_v0_tensor->buffer.addr) + ori_kv_flat_inline37239__ssa_v0_tensor->start_offset;

    // Unpack tensor: q_flat_inline37240__ssa_v0
    __gm__ Tensor* q_flat_inline37240__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[3]);
    __gm__ bfloat16_t* q_flat_inline37240__ssa_v0 = reinterpret_cast<__gm__ bfloat16_t*>(q_flat_inline37240__ssa_v0_tensor->buffer.addr) + q_flat_inline37240__ssa_v0_tensor->start_offset;

    // Unpack tensor: sparse_bias_inline36703__rv_v2
    __gm__ Tensor* sparse_bias_inline36703__rv_v2_tensor = reinterpret_cast<__gm__ Tensor*>(args[4]);
    __gm__ float* sparse_bias_inline36703__rv_v2 = reinterpret_cast<__gm__ float*>(sparse_bias_inline36703__rv_v2_tensor->buffer.addr) + sparse_bias_inline36703__rv_v2_tensor->start_offset;

    // Unpack tensor: sparse_blk_li_inline37244__ssa_v0
    __gm__ Tensor* sparse_blk_li_inline37244__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[5]);
    __gm__ float* sparse_blk_li_inline37244__ssa_v0 = reinterpret_cast<__gm__ float*>(sparse_blk_li_inline37244__ssa_v0_tensor->buffer.addr) + sparse_blk_li_inline37244__ssa_v0_tensor->start_offset + (cohort * 48);

    // Unpack tensor: sparse_blk_mi_inline37243__ssa_v0
    __gm__ Tensor* sparse_blk_mi_inline37243__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[6]);
    __gm__ float* sparse_blk_mi_inline37243__ssa_v0 = reinterpret_cast<__gm__ float*>(sparse_blk_mi_inline37243__ssa_v0_tensor->buffer.addr) + sparse_blk_mi_inline37243__ssa_v0_tensor->start_offset + (cohort * 48);
    const int64_t cohort_lo = sparse_blk_mi_inline37243__ssa_v0_tensor->start_offset / 16 + cohort * 3;

    // Unpack tensor: sparse_blk_oi_inline37245__ssa_v0
    __gm__ Tensor* sparse_blk_oi_inline37245__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[7]);
    __gm__ float* sparse_blk_oi_inline37245__ssa_v0 = reinterpret_cast<__gm__ float*>(sparse_blk_oi_inline37245__ssa_v0_tensor->buffer.addr) + sparse_blk_oi_inline37245__ssa_v0_tensor->start_offset + (cohort * 24576);

    // Unpack tensor: __gm_pipe_buffer
    __gm__ Tensor* __gm_pipe_buffer_tensor = reinterpret_cast<__gm__ Tensor*>(args[8]);
    // SPMD: shard GM pipe workspace by logical block_idx to avoid overlap.
    int64_t __pypto_gm_block_num = static_cast<int64_t>(__pypto_spmd_block_num);
    if (__pypto_gm_block_num <= 0) __pypto_gm_block_num = 1;
    int64_t __pypto_gm_total_elems = (static_cast<int64_t>(__gm_pipe_buffer_tensor->shapes[0]) / 2);
    int64_t __pypto_gm_elems_per_block = __pypto_gm_total_elems / __pypto_gm_block_num;
    int64_t __pypto_gm_block_offset = static_cast<int64_t>(__pypto_spmd_block_idx) * __pypto_gm_elems_per_block;
    __gm__ float* __gm_pipe_buffer = reinterpret_cast<__gm__ float*>(__gm_pipe_buffer_tensor->buffer.addr) + __gm_pipe_buffer_tensor->start_offset + __pypto_gm_block_offset + cohort * __pypto_gm_total_elems;

    // Unpack scalar: head_base_inline37241__ssa_v0
    union { uint64_t u64; int64_t val; } head_base_inline37241__ssa_v0_conv;
#if LOWLAT_MK2_ECHO
    head_base_inline37241__ssa_v0_conv.u64 = args[28];
#else
    head_base_inline37241__ssa_v0_conv.u64 = args[27];
#endif
    int64_t head_base_inline37241__ssa_v0 = head_base_inline37241__ssa_v0_conv.val;

    // Extract dynamic dim: ori_block_num_inline37238__ssa_v0
    int64_t ori_block_num_inline37238__ssa_v0 = (static_cast<int64_t>(ori_kv_flat_inline37239__ssa_v0_tensor->shapes[0]) / 128);

    sparse_blk_mi_inline37243__ssa_v0 -= cohort_lo * 16;

    sparse_blk_li_inline37244__ssa_v0 -= cohort_lo * 16;

    sparse_blk_oi_inline37245__ssa_v0 -= cohort_lo * 8192;
    // Forward to ptoas-generated function
    qk_pv_aic(swa_indices_inline36075__ssa_v1, swa_lens_inline36076__ssa_v0, ori_kv_flat_inline37239__ssa_v0, q_flat_inline37240__ssa_v0, sparse_bias_inline36703__rv_v2, sparse_blk_li_inline37244__ssa_v0, sparse_blk_mi_inline37243__ssa_v0, sparse_blk_oi_inline37245__ssa_v0, __gm_pipe_buffer, head_base_inline37241__ssa_v0, ori_block_num_inline37238__ssa_v0, __pypto_spmd_block_idx + cohort_lo, 6);
}

}

#endif // LOWLAT_UNIT_qk_swa_cube
