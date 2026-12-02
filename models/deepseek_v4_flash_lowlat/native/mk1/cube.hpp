// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

// MK1 cube phases.

// HC pre PTO lowering for the AIC cores.

namespace pre {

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

static __aicore__ void hc_pre_linear_rms_aic(__gm__ float* v1, __gm__ float* v2, __gm__ float* v3, __gm__ float* v4, int64_t v5, int64_t v6, int32_t v7, int32_t v8) {
  using T = float;

  #if defined(__DAV_CUBE__)

  const int64_t v9 = 0;

  const int64_t v10 = 16384;

  const int64_t v11 = 49152;

  const int64_t v12 = 65536;

  const int64_t v13 = 32768;

  const int64_t v14 = 16384;

  const int64_t v15 = 1;

  const int64_t v16 = 24;

  const int64_t v17 = 32;

  const int64_t v18 = 8;

  const int64_t v19 = 16;

  const int64_t v20 = 0;

  const int64_t v21 = 2048;

  const int64_t v22 = 2;

  const int64_t v23 = 256;

  const int64_t v24 = 1;

  const int64_t v25 = 1;

  const int64_t v26 = 1;

  int64_t v27 = (int64_t) v5;

  int64_t v28 = v27 * v14;

  int64_t v29 = v26 * v28;

  pto::Shape<1, 1, 1, -1, -1> v30 = pto::Shape<1, 1, 1, -1, -1>(v24, v25, v26, v27, v14);

  pto::Stride<-1, -1, -1, -1, -1> v31 = pto::Stride<-1, -1, -1, -1, -1>(v25 * v29, v29, v28, v14, v15);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v32 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v30, v31);

  const int64_t v33 = 1;

  const int64_t v34 = 1;

  const int64_t v35 = 1;

  int64_t v36 = v16 * v14;

  int64_t v37 = v35 * v36;

  pto::Shape<1, 1, 1, -1, -1> v38 = pto::Shape<1, 1, 1, -1, -1>(v33, v34, v35, v16, v14);

  pto::Stride<-1, -1, -1, -1, -1> v39 = pto::Stride<-1, -1, -1, -1, -1>(v34 * v37, v37, v36, v14, v15);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v40 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v38, v39);

  int64_t v41 = (int64_t) ((uint64_t) v6 * (uint64_t) v18);

  const int64_t v42 = 1;

  const int64_t v43 = 1;

  const int64_t v44 = 1;

  int64_t v45 = v41 * v17;

  int64_t v46 = v44 * v45;

  pto::Shape<1, 1, 1, -1, -1> v47 = pto::Shape<1, 1, 1, -1, -1>(v42, v43, v44, v41, v17);

  pto::Stride<-1, -1, -1, -1, -1> v48 = pto::Stride<-1, -1, -1, -1, -1>(v43 * v46, v46, v45, v17, v15);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v49 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v3, v47, v48);

  int64_t v50 = (int64_t) v7;

  const int64_t v51 = 1;

  const int64_t v52 = 0;

  int64_t v53 = v50 / v18;

  bool v54 = v50 < v52;

  bool v55 = v18 < v52;

  bool v56 = v54 == v55;

  int64_t v57 = v50 % v18 != v52 && v54 != v55 ? v53 - v51 : v53;

  int64_t v58 = (int64_t) ((uint64_t) v57 * (uint64_t) v19);

  int64_t v59 = v50 % v18;

  int64_t v60 = v59 < v20 ? (int64_t) ((uint64_t) v59 + (uint64_t) v18) : v59;

  int64_t v61 = (int64_t) ((uint64_t) v60 * (uint64_t) v21);

  int64_t v62 = (int64_t) ((uint64_t) v5 - (uint64_t) v58);

  int64_t v63 = v62 < v19 ? v62 : v19;

  Tile<TileType::Acc, float, 16, 32, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Null> v64 = Tile<TileType::Acc, float, 16, 32, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Null>(v19, v17);

  uint64_t v65 = (uint64_t) v9;
  TASSIGN(v64, v65);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  for (int64_t v66 = v20; v66 < v18; v66 += v22) {

    int64_t v67 = (int64_t) ((uint64_t) v66 * (uint64_t) v23);

    int64_t v68 = (int64_t) ((uint64_t) v61 + (uint64_t) v67);

    int64_t v69 = (int64_t) ((uint64_t) v67 + (uint64_t) v23);

    int64_t v70 = (int64_t) ((uint64_t) v61 + (uint64_t) v69);

    Tile<TileType::Mat, float, 16, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v71 = Tile<TileType::Mat, float, 16, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v63, v23);

    uint64_t v72 = (uint64_t) v9;
    TASSIGN(v71, v72);

    int64_t v73 = v58 < v20 ? v20 : v58;

    int64_t v74 = v68 < v20 ? v20 : v68;

    const int64_t v75 = 0;

    __gm__ float* v76 = PTOAS__GLOBAL_TENSOR_DATA(v32);

    const int64_t v77 = 1;

    const int64_t v78 = 1;

    const int64_t v79 = 1;

    int64_t v80 = v63 * v14;

    int64_t v81 = v79 * v80;

    pto::Shape<1, 1, 1, -1, 256> v82 = pto::Shape<1, 1, 1, -1, 256>(v77, v78, v79, v63, v23);

    pto::Stride<-1, -1, -1, -1, -1> v83 = pto::Stride<-1, -1, -1, -1, -1>(v78 * v81, v81, v80, v14, v15);

    GlobalTensor<float, pto::Shape<1, 1, 1, -1, 256>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v84 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, 256>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v76 + (v75 + v73 * v14 + v74 * v15), v82, v83);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    TLOAD(v71, v84);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

    Tile<TileType::Mat, float, 32, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v85 = Tile<TileType::Mat, float, 32, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v16, v23);

    uint64_t v86 = (uint64_t) v10;
    TASSIGN(v85, v86);

    __gm__ float* v87 = PTOAS__GLOBAL_TENSOR_DATA(v40);

    const int64_t v88 = 0;

    pto::Shape<1, 1, 1, 24, 256> v89 = pto::Shape<1, 1, 1, 24, 256>();

    pto::Stride<393216, 393216, 393216, 16384, 1> v90 = pto::Stride<393216, 393216, 393216, 16384, 1>();

    GlobalTensor<float, pto::Shape<1, 1, 1, 24, 256>, pto::Stride<393216, 393216, 393216, 16384, 1>, pto::Layout::ND> v91 = GlobalTensor<float, pto::Shape<1, 1, 1, 24, 256>, pto::Stride<393216, 393216, 393216, 16384, 1>, pto::Layout::ND>(v87 + (v88 + v74), v89, v90);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    TLOAD(v85, v91);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);

    Tile<TileType::Mat, float, 16, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v92 = Tile<TileType::Mat, float, 16, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v63, v23);

    uint64_t v93 = (uint64_t) v11;
    TASSIGN(v92, v93);

    int64_t v94 = v70 < v20 ? v20 : v70;

    const int64_t v95 = 0;

    __gm__ float* v96 = PTOAS__GLOBAL_TENSOR_DATA(v32);

    const int64_t v97 = 1;

    const int64_t v98 = 1;

    const int64_t v99 = 1;

    int64_t v100 = v63 * v14;

    int64_t v101 = v99 * v100;

    pto::Shape<1, 1, 1, -1, 256> v102 = pto::Shape<1, 1, 1, -1, 256>(v97, v98, v99, v63, v23);

    pto::Stride<-1, -1, -1, -1, -1> v103 = pto::Stride<-1, -1, -1, -1, -1>(v98 * v101, v101, v100, v14, v15);

    GlobalTensor<float, pto::Shape<1, 1, 1, -1, 256>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v104 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, 256>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v96 + (v95 + v73 * v14 + v94 * v15), v102, v103);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
    TLOAD(v92, v104);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);

    Tile<TileType::Mat, float, 32, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v105 = Tile<TileType::Mat, float, 32, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v16, v23);

    uint64_t v106 = (uint64_t) v12;
    TASSIGN(v105, v106);

    __gm__ float* v107 = PTOAS__GLOBAL_TENSOR_DATA(v40);

    const int64_t v108 = 0;

    pto::Shape<1, 1, 1, 24, 256> v109 = pto::Shape<1, 1, 1, 24, 256>();

    pto::Stride<393216, 393216, 393216, 16384, 1> v110 = pto::Stride<393216, 393216, 393216, 16384, 1>();

    GlobalTensor<float, pto::Shape<1, 1, 1, 24, 256>, pto::Stride<393216, 393216, 393216, 16384, 1>, pto::Layout::ND> v111 = GlobalTensor<float, pto::Shape<1, 1, 1, 24, 256>, pto::Stride<393216, 393216, 393216, 16384, 1>, pto::Layout::ND>(v107 + (v108 + v94), v109, v110);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
    TLOAD(v105, v111);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);

    Tile<TileType::Mat, float, 256, 32, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v112 = Tile<TileType::Mat, float, 256, 32, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v23, v16);

    uint64_t v113 = (uint64_t) v10;
    TASSIGN(v112, v113);

    Tile<TileType::Left, float, 16, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v114 = Tile<TileType::Left, float, 16, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v63, v23);

    uint64_t v115 = (uint64_t) v10;
    TASSIGN(v114, v115);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    TMOV(v114, v71);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);

    Tile<TileType::Right, float, 256, 32, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v116 = Tile<TileType::Right, float, 256, 32, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v23, v16);

    uint64_t v117 = (uint64_t) v9;
    TASSIGN(v116, v117);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
    TMOV(v116, v112);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    if (v66 == v20) {
      pipe_barrier(PIPE_M);
      TMATMUL(v64, v114, v116);
    } else {
      pipe_barrier(PIPE_M);
      TMATMUL_ACC(v64, v64, v114, v116);
    };
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);

    Tile<TileType::Mat, float, 256, 32, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v118 = Tile<TileType::Mat, float, 256, 32, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v23, v16);

    uint64_t v119 = (uint64_t) v12;
    TASSIGN(v118, v119);

    Tile<TileType::Left, float, 16, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v120 = Tile<TileType::Left, float, 16, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v63, v23);

    uint64_t v121 = (uint64_t) v9;
    TASSIGN(v120, v121);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    TMOV(v120, v92);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);

    Tile<TileType::Right, float, 256, 32, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v122 = Tile<TileType::Right, float, 256, 32, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v23, v16);

    uint64_t v123 = (uint64_t) v13;
    TASSIGN(v122, v123);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
    TMOV(v122, v118);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    pipe_barrier(PIPE_M);
    TMATMUL_ACC(v64, v64, v120, v122);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  }
  set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);

  int64_t v124 = (int64_t) ((uint64_t) v60 * (uint64_t) v6);

  int64_t v125 = (int64_t) ((uint64_t) v124 + (uint64_t) v58);

  int64_t v126 = v125 < v20 ? v20 : v125;

  __gm__ float* v127 = PTOAS__GLOBAL_TENSOR_DATA(v49);

  const int64_t v128 = 0;

  const int64_t v129 = 32;

  pto::Shape<1, 1, 1, 16, 32> v130 = pto::Shape<1, 1, 1, 16, 32>();

  pto::Stride<512, 512, 512, 32, 1> v131 = pto::Stride<512, 512, 512, 32, 1>();

  GlobalTensor<float, pto::Shape<1, 1, 1, 16, 32>, pto::Stride<512, 512, 512, 32, 1>, pto::Layout::ND> v132 = GlobalTensor<float, pto::Shape<1, 1, 1, 16, 32>, pto::Stride<512, 512, 512, 32, 1>, pto::Layout::ND>(v127 + (v128 + v126 * v129), v130, v131);
  wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
  TSTORE(v132, v64);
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

}

// Gate PTO lowering. L1 weight loads remain after the norm credit.

namespace gate {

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

static __aicore__ void gate_mm(__gm__ float* v1, __gm__ float* v2, __gm__ float* v3, int32_t v4, int32_t v5) {
  using T = float;

  #if defined(__DAV_CUBE__)

  const int64_t v6 = 16;

  const int64_t v7 = 4096;

  const int64_t v8 = 1;

  const int64_t v9 = 256;

  const int64_t v10 = 0;

  const int64_t v11 = 131072;

  const int64_t v12 = 262144;

  const int64_t v13 = 393216;

  const int64_t v14 = 32768;

  const int64_t v15 = 0;

  const int64_t v16 = 2048;

  const int64_t v17 = 1024;

  const int64_t v18 = 512;

  const int64_t v19 = 1;

  const int64_t v20 = 1;

  const int64_t v21 = 1;

  int64_t v22 = v6 * v7;

  int64_t v23 = v21 * v22;

  pto::Shape<1, 1, 1, -1, -1> v24 = pto::Shape<1, 1, 1, -1, -1>(v19, v20, v21, v6, v7);

  pto::Stride<-1, -1, -1, -1, -1> v25 = pto::Stride<-1, -1, -1, -1, -1>(v20 * v23, v23, v22, v7, v8);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v26 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v24, v25);

  const int64_t v27 = 1;

  const int64_t v28 = 1;

  const int64_t v29 = 1;

  int64_t v30 = v9 * v7;

  int64_t v31 = v29 * v30;

  pto::Shape<1, 1, 1, -1, -1> v32 = pto::Shape<1, 1, 1, -1, -1>(v27, v28, v29, v9, v7);

  pto::Stride<-1, -1, -1, -1, -1> v33 = pto::Stride<-1, -1, -1, -1, -1>(v28 * v31, v31, v30, v7, v8);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v34 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v32, v33);

  const int64_t v35 = 1;

  const int64_t v36 = 1;

  const int64_t v37 = 1;

  int64_t v38 = v6 * v9;

  int64_t v39 = v37 * v38;

  pto::Shape<1, 1, 1, -1, -1> v40 = pto::Shape<1, 1, 1, -1, -1>(v35, v36, v37, v6, v9);

  pto::Stride<-1, -1, -1, -1, -1> v41 = pto::Stride<-1, -1, -1, -1, -1>(v36 * v39, v39, v38, v9, v8);

  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v42 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v3, v40, v41);

  Tile<TileType::Acc, float, 16, 16, BLayout::ColMajor, 16, 16, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Null> v43;

  uint64_t v44 = (uint64_t) v10;
  TASSIGN(v43, v44);

  Tile<TileType::Mat, float, 16, 2048, BLayout::ColMajor, 16, 2048, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v45;

  uint64_t v46 = (uint64_t) v10;
  TASSIGN(v45, v46);

  Tile<TileType::Mat, float, 16, 2048, BLayout::ColMajor, 16, 2048, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v47;

  uint64_t v48 = (uint64_t) v11;
  TASSIGN(v47, v48);

  Tile<TileType::Mat, float, 2048, 16, BLayout::RowMajor, 2048, 16, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v49;

  uint64_t v50 = (uint64_t) v11;
  TASSIGN(v49, v50);

  Tile<TileType::Mat, float, 16, 2048, BLayout::ColMajor, 16, 2048, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v51;

  uint64_t v52 = (uint64_t) v12;
  TASSIGN(v51, v52);

  Tile<TileType::Mat, float, 16, 2048, BLayout::ColMajor, 16, 2048, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v53;

  uint64_t v54 = (uint64_t) v13;
  TASSIGN(v53, v54);

  Tile<TileType::Mat, float, 2048, 16, BLayout::RowMajor, 2048, 16, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v55;

  uint64_t v56 = (uint64_t) v13;
  TASSIGN(v55, v56);

  Tile<TileType::Left, float, 16, 512, BLayout::RowMajor, 16, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v57;

  uint64_t v58 = (uint64_t) v14;
  TASSIGN(v57, v58);

  Tile<TileType::Right, float, 512, 16, BLayout::RowMajor, 512, 16, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v59;

  uint64_t v60 = (uint64_t) v14;
  TASSIGN(v59, v60);

  Tile<TileType::Left, float, 16, 512, BLayout::RowMajor, 16, 512, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v61;

  uint64_t v62 = (uint64_t) v10;
  TASSIGN(v61, v62);

  Tile<TileType::Right, float, 512, 16, BLayout::RowMajor, 512, 16, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v63;

  uint64_t v64 = (uint64_t) v10;
  TASSIGN(v63, v64);

  int64_t v65 = (int64_t) v4;

  const int64_t v66 = 1;

  const int64_t v67 = 0;

  int64_t v68 = v65 / v6;

  bool v69 = v65 < v67;

  bool v70 = v6 < v67;

  bool v71 = v69 == v70;

  int64_t v72 = v65 % v6 != v67 && v69 != v70 ? v68 - v66 : v68;

  int64_t v73 = v65 % v6;

  int64_t v74 = v73 < v15 ? (int64_t) ((uint64_t) v73 + (uint64_t) v6) : v73;

  int64_t v75 = (int64_t) ((uint64_t) v72 * (uint64_t) v6);

  int64_t v76 = (int64_t) ((uint64_t) v74 * (uint64_t) v6);

  __gm__ float* v77 = PTOAS__GLOBAL_TENSOR_DATA(v26);

  const int64_t v78 = 0;

  const int64_t v79 = 4096;

  pto::Shape<1, 1, 1, 16, 2048> v80 = pto::Shape<1, 1, 1, 16, 2048>();

  pto::Stride<65536, 65536, 65536, 4096, 1> v81 = pto::Stride<65536, 65536, 65536, 4096, 1>();

  GlobalTensor<float, pto::Shape<1, 1, 1, 16, 2048>, pto::Stride<65536, 65536, 65536, 4096, 1>, pto::Layout::ND> v82 = GlobalTensor<float, pto::Shape<1, 1, 1, 16, 2048>, pto::Stride<65536, 65536, 65536, 4096, 1>, pto::Layout::ND>(v77 + (v78 + v75 * v79), v80, v81);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
  TLOAD(v45, v82);

  __gm__ float* v83 = PTOAS__GLOBAL_TENSOR_DATA(v34);

  const int64_t v84 = 0;

  const int64_t v85 = 4096;

  pto::Shape<1, 1, 1, 16, 2048> v86 = pto::Shape<1, 1, 1, 16, 2048>();

  pto::Stride<65536, 65536, 65536, 4096, 1> v87 = pto::Stride<65536, 65536, 65536, 4096, 1>();

  GlobalTensor<float, pto::Shape<1, 1, 1, 16, 2048>, pto::Stride<65536, 65536, 65536, 4096, 1>, pto::Layout::ND> v88 = GlobalTensor<float, pto::Shape<1, 1, 1, 16, 2048>, pto::Stride<65536, 65536, 65536, 4096, 1>, pto::Layout::ND>(v83 + (v84 + v76 * v85), v86, v87);
  TLOAD(v47, v88);
  set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

  __gm__ float* v89 = PTOAS__GLOBAL_TENSOR_DATA(v26);

  const int64_t v90 = 2048;

  const int64_t v91 = 4096;

  pto::Shape<1, 1, 1, 16, 2048> v92 = pto::Shape<1, 1, 1, 16, 2048>();

  pto::Stride<65536, 65536, 65536, 4096, 1> v93 = pto::Stride<65536, 65536, 65536, 4096, 1>();

  GlobalTensor<float, pto::Shape<1, 1, 1, 16, 2048>, pto::Stride<65536, 65536, 65536, 4096, 1>, pto::Layout::ND> v94 = GlobalTensor<float, pto::Shape<1, 1, 1, 16, 2048>, pto::Stride<65536, 65536, 65536, 4096, 1>, pto::Layout::ND>(v89 + (v90 + v75 * v91), v92, v93);
  TLOAD(v51, v94);

  __gm__ float* v95 = PTOAS__GLOBAL_TENSOR_DATA(v34);

  const int64_t v96 = 2048;

  const int64_t v97 = 4096;

  pto::Shape<1, 1, 1, 16, 2048> v98 = pto::Shape<1, 1, 1, 16, 2048>();

  pto::Stride<65536, 65536, 65536, 4096, 1> v99 = pto::Stride<65536, 65536, 65536, 4096, 1>();

  GlobalTensor<float, pto::Shape<1, 1, 1, 16, 2048>, pto::Stride<65536, 65536, 65536, 4096, 1>, pto::Layout::ND> v100 = GlobalTensor<float, pto::Shape<1, 1, 1, 16, 2048>, pto::Stride<65536, 65536, 65536, 4096, 1>, pto::Layout::ND>(v95 + (v96 + v76 * v97), v98, v99);
  TLOAD(v53, v100);
  set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
  wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
  for (int64_t v101 = v15; v101 < v16; v101 += v17) {
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    pipe_barrier(PIPE_MTE1);
    uint16_t v102 = static_cast<uint16_t>(v15);
    uint16_t v103 = static_cast<uint16_t>(v101);
    TEXTRACT(v57, v45, v102, v103);
    uint16_t v104 = static_cast<uint16_t>(v101);
    uint16_t v105 = static_cast<uint16_t>(v15);
    TEXTRACT(v59, v49, v104, v105);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

    int64_t v106 = (int64_t) ((uint64_t) v101 + (uint64_t) v18);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    uint16_t v107 = static_cast<uint16_t>(v15);
    uint16_t v108 = static_cast<uint16_t>(v106);
    TEXTRACT(v61, v45, v107, v108);
    uint16_t v109 = static_cast<uint16_t>(v106);
    uint16_t v110 = static_cast<uint16_t>(v15);
    TEXTRACT(v63, v49, v109, v110);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);

    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    if (v101 == v15) {
      pipe_barrier(PIPE_M);
      TMATMUL(v43, v57, v59);
    } else {
      pipe_barrier(PIPE_M);
      TMATMUL_ACC(v43, v43, v57, v59);
    };
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    pipe_barrier(PIPE_M);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    TMATMUL_ACC(v43, v43, v61, v63);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  }
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
  wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
  for (int64_t v111 = v15; v111 < v16; v111 += v17) {
    pipe_barrier(PIPE_MTE1);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    uint16_t v112 = static_cast<uint16_t>(v15);
    uint16_t v113 = static_cast<uint16_t>(v111);
    TEXTRACT(v57, v51, v112, v113);
    uint16_t v114 = static_cast<uint16_t>(v111);
    uint16_t v115 = static_cast<uint16_t>(v15);
    TEXTRACT(v59, v55, v114, v115);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);

    int64_t v116 = (int64_t) ((uint64_t) v111 + (uint64_t) v18);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
    uint16_t v117 = static_cast<uint16_t>(v15);
    uint16_t v118 = static_cast<uint16_t>(v116);
    TEXTRACT(v61, v51, v117, v118);
    uint16_t v119 = static_cast<uint16_t>(v116);
    uint16_t v120 = static_cast<uint16_t>(v15);
    TEXTRACT(v63, v55, v119, v120);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
    pipe_barrier(PIPE_M);
    TMATMUL_ACC(v43, v43, v57, v59);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    pipe_barrier(PIPE_M);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
    TMATMUL_ACC(v43, v43, v61, v63);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
  }
  set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);

  __gm__ float* v121 = PTOAS__GLOBAL_TENSOR_DATA(v42);

  const int64_t v122 = 0;

  const int64_t v123 = 256;

  pto::Shape<1, 1, 1, 16, 16> v124 = pto::Shape<1, 1, 1, 16, 16>();

  pto::Stride<4096, 4096, 4096, 256, 1> v125 = pto::Stride<4096, 4096, 4096, 256, 1>();

  GlobalTensor<float, pto::Shape<1, 1, 1, 16, 16>, pto::Stride<4096, 4096, 4096, 256, 1>, pto::Layout::ND> v126 = GlobalTensor<float, pto::Shape<1, 1, 1, 16, 16>, pto::Stride<4096, 4096, 4096, 256, 1>, pto::Layout::ND>(v121 + (v122 + v75 * v123 + v76), v124, v125);
  wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
  TSTORE(v126, v43);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
  #endif // __DAV_CUBE__

  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}

}

// Expert Cube PTO lowering, including the wave-two tail partner.

static __aicore__ inline int64_t expert_spacing(
    __gm__ int8_t* first, __gm__ int8_t* up, __gm__ int8_t* down) {
    constexpr uint64_t m=1024*1024;
    const uint64_t base=reinterpret_cast<uint64_t>(first);
    return reinterpret_cast<uint64_t>(up)==base+m && reinterpret_cast<uint64_t>(down)==base+2*m ? 3 : 1;
}
static __aicore__ inline int64_t expert_w2_offset(int64_t rows,int64_t width,int64_t stride) {
    constexpr int64_t step=4096;
    return ((rows/step)*step*stride+rows%step)*width;
}

namespace expert {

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

static __aicore__ void exp_routed_balanced_aic(__gm__ bfloat16_t* v1, __gm__ mk1_route::Record* routes, __gm__ int8_t* v5, __gm__ int8_t* v6, __gm__ int8_t* v7, __gm__ float* v8, __gm__ float* v9, __gm__ int8_t* v12, __gm__ float* v13, __gm__ float* v14, int32_t v15, int32_t v16, bool run_partner_tail, int64_t expert_stride) {
  using T = float;

  #if defined(__DAV_CUBE__)
  const int32_t v17 = 0;

  const int64_t v18 = 0;

  const int64_t v19 = 65536;

  const int64_t v20 = 73728;

  const int64_t v21 = 204800;

  const int64_t v22 = 212992;

  const int64_t v23 = 2048;

  const int64_t v24 = 32768;

  const int64_t v25 = 4096;

  const int64_t v26 = 6144;

  const int64_t v27 = 592;

  const int64_t v28 = 4096;

  const int64_t v29 = 1;

  const int64_t v30 = 37;

  const int64_t v31 = 8;

  const int64_t v32 = 65792;

  const int64_t v33 = 256;

  const int64_t v34 = 16;

  const int64_t v35 = 1052672;

  const int64_t v36 = 24;

  const int64_t v37 = 0;

  const int64_t v38 = 15;

  const int64_t v39 = 2;

  const int64_t v40 = 512;

  const int64_t v41 = 128;

  const int64_t v42 = -128;

  const int64_t v43 = -1;

  const int64_t v44 = 64;

  const int64_t v45 = -64;

  const int64_t v46 = 1;

  const int64_t v47 = 1;

  const int64_t v48 = 1;

  int64_t v49 = v27 * v28;

  int64_t v50 = v48 * v49;

  pto::Shape<1, 1, 1, -1, -1> v51 = pto::Shape<1, 1, 1, -1, -1>(v46, v47, v48, v27, v28);

  pto::Stride<-1, -1, -1, -1, -1> v52 = pto::Stride<-1, -1, -1, -1, -1>(v47 * v50, v50, v49, v28, v29);

  GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v53 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v5, v51, v52);

  const int64_t v54 = 1;

  const int64_t v55 = 1;

  const int64_t v56 = 1;

  int64_t v57 = v32 * v28;

  int64_t v58 = v56 * v57;

  pto::Shape<1, 1, 1, -1, -1> v59 = pto::Shape<1, 1, 1, -1, -1>(v54, v55, v56, v32, v28);

  pto::Stride<-1, -1, -1, -1, -1> v60 = pto::Stride<-1, -1, -1, -1, -1>(v55 * v58, v58, v57, v28, v29);

  GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v61 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v6, v59, v60);

  const int64_t v62 = 1;

  const int64_t v63 = 1;

  const int64_t v64 = 1;

  int64_t v65 = v32 * v28;

  int64_t v66 = v64 * v65;

  pto::Shape<1, 1, 1, -1, -1> v67 = pto::Shape<1, 1, 1, -1, -1>(v62, v63, v64, v32, v28);

  pto::Stride<-1, -1, -1, -1, -1> v68 = pto::Stride<-1, -1, -1, -1, -1>(v63 * v66, v66, v65, v28, v29);

  GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v69 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v7, v67, v68);

  const int64_t v70 = 1;

  const int64_t v71 = 1;

  const int64_t v72 = 1;

  int64_t v73 = v35 * v33;

  int64_t v74 = v72 * v73;

  pto::Shape<1, 1, 1, -1, -1> v75 = pto::Shape<1, 1, 1, -1, -1>(v70, v71, v72, v35, v33);

  pto::Stride<-1, -1, -1, -1, -1> v76 = pto::Stride<-1, -1, -1, -1, -1>(v71 * v74, v74, v73, v33, v29);

  GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v77 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v12, v75, v76);
  auto v78 = TPipe<0, Direction::DIR_BOTH, 32768, 2, 2, false>(v14, v17, v17);

  set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
  set_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
  set_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
  for (int64_t v79 = (int64_t) v15; v79 < (run_partner_tail ? 24 : v30); v79 += v36) {

    const uint32_t route_header = mk1_route::header(routes + v79);
    int32_t v80 = mk1_route::slot(route_header);

    int64_t v81 = (int64_t) v80;

    int32_t v82 = mk1_route::expert(route_header);

    int64_t v83 = (int64_t) v82;

    int32_t v84 = mk1_route::rows(route_header);

    int64_t v85 = (int64_t) ((uint64_t) v83 * (uint64_t) v33);

    int64_t v86 = (int64_t) ((uint64_t) v83 * (uint64_t) v28);

    int64_t v87 = (int64_t) v84;

    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    for (int64_t v88 = v37; v88 < ((int64_t) ((uint64_t) v87 + (uint64_t) v38) / v34); v88 += v29) {

      int64_t v89 = (int64_t) ((uint64_t) v88 * (uint64_t) v34);

      int64_t v90 = (int64_t) ((uint64_t) ((int64_t) (uint64_t) v81 * (uint64_t) v34) + (uint64_t) v89);

      int64_t v91 = (int64_t) ((uint64_t) v87 - (uint64_t) v89);

      int64_t v92 = v91 < v34 ? v91 : v34;

      Tile<TileType::Acc, int32_t, 16, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Null> v93 = Tile<TileType::Acc, int32_t, 16, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Null>(v34, v33);

      uint64_t v94 = (uint64_t) v18;
      TASSIGN(v93, v94);
      wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
      wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
      wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
      set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
      set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
      for (int64_t v95 = v37; v95 < v31; v95 += v39) {

        int64_t v96 = (int64_t) ((uint64_t) v95 * (uint64_t) v40);

        int64_t v97 = (int64_t) ((uint64_t) v96 + (uint64_t) v40);

        Tile<TileType::Mat, int8_t, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v98 = Tile<TileType::Mat, int8_t, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v92, v40);

        uint64_t v99 = (uint64_t) v19;
        TASSIGN(v98, v99);

        int64_t v100 = v90 < v37 ? v37 : v90;

        int64_t v101 = v96 < v37 ? v37 : v96;

        const int64_t v102 = 0;

        __gm__ int8_t* v103 = PTOAS__GLOBAL_TENSOR_DATA(v53);

        const int64_t v104 = 1;

        const int64_t v105 = 1;

        const int64_t v106 = 1;

        int64_t v107 = v92 * v28;

        int64_t v108 = v106 * v107;

        pto::Shape<1, 1, 1, -1, 512> v109 = pto::Shape<1, 1, 1, -1, 512>(v104, v105, v106, v92, v40);

        pto::Stride<-1, -1, -1, -1, -1> v110 = pto::Stride<-1, -1, -1, -1, -1>(v105 * v108, v108, v107, v28, v29);

        GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v111 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v103 + (v102 + v100 * v28 + v101 * v29), v109, v110);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
        TLOAD(v98, v111);

        Tile<TileType::Mat, int8_t, 256, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v112 = Tile<TileType::Mat, int8_t, 256, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v33, v40);

        uint64_t v113 = (uint64_t) v20;
        TASSIGN(v112, v113);

        int64_t v114 = v85 < v37 ? v37 : v85;

        __gm__ int8_t* v115 = PTOAS__GLOBAL_TENSOR_DATA(v61);

        const int64_t v116 = 0;

        const int64_t v117 = 4096;

        pto::Shape<1, 1, 1, 256, 512> v118 = pto::Shape<1, 1, 1, 256, 512>();

        pto::Stride<1048576, 1048576, 1048576, 4096, 1> v119 = pto::Stride<1048576, 1048576, 1048576, 4096, 1>();

        GlobalTensor<int8_t, pto::Shape<1, 16, 16, 16, 32>, pto::Stride<131072, 8192, 512, 32, 1>, pto::Layout::NZ> v120(v115 + ((v114 / 256) * expert_stride * 1048576 + v101 * 256 + (v114 % 256) * 32), pto::Shape<1, 16, 16, 16, 32>(), pto::Stride<131072, 8192, 512, 32, 1>());
        TLOAD(v112, v120);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

        Tile<TileType::Mat, int8_t, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v121 = Tile<TileType::Mat, int8_t, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v92, v40);

        uint64_t v122 = (uint64_t) v21;
        TASSIGN(v121, v122);

        int64_t v123 = v97 < v37 ? v37 : v97;

        const int64_t v124 = 0;

        __gm__ int8_t* v125 = PTOAS__GLOBAL_TENSOR_DATA(v53);

        const int64_t v126 = 1;

        const int64_t v127 = 1;

        const int64_t v128 = 1;

        int64_t v129 = v92 * v28;

        int64_t v130 = v128 * v129;

        pto::Shape<1, 1, 1, -1, 512> v131 = pto::Shape<1, 1, 1, -1, 512>(v126, v127, v128, v92, v40);

        pto::Stride<-1, -1, -1, -1, -1> v132 = pto::Stride<-1, -1, -1, -1, -1>(v127 * v130, v130, v129, v28, v29);

        GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v133 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v125 + (v124 + v100 * v28 + v123 * v29), v131, v132);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
        TLOAD(v121, v133);

        Tile<TileType::Mat, int8_t, 256, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v134 = Tile<TileType::Mat, int8_t, 256, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v33, v40);

        uint64_t v135 = (uint64_t) v22;
        TASSIGN(v134, v135);

        __gm__ int8_t* v136 = PTOAS__GLOBAL_TENSOR_DATA(v61);

        const int64_t v137 = 0;

        const int64_t v138 = 4096;

        pto::Shape<1, 1, 1, 256, 512> v139 = pto::Shape<1, 1, 1, 256, 512>();

        pto::Stride<1048576, 1048576, 1048576, 4096, 1> v140 = pto::Stride<1048576, 1048576, 1048576, 4096, 1>();

        GlobalTensor<int8_t, pto::Shape<1, 16, 16, 16, 32>, pto::Stride<131072, 8192, 512, 32, 1>, pto::Layout::NZ> v141(v136 + ((v114 / 256) * expert_stride * 1048576 + v123 * 256 + (v114 % 256) * 32), pto::Shape<1, 16, 16, 16, 32>(), pto::Stride<131072, 8192, 512, 32, 1>());
        TLOAD(v134, v141);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);

        Tile<TileType::Mat, int8_t, 512, 256, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v142 = Tile<TileType::Mat, int8_t, 512, 256, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v40, v33);

        uint64_t v143 = (uint64_t) v20;
        TASSIGN(v142, v143);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        for (int64_t v144 = v37; v144 < v40; v144 += v33) {

          Tile<TileType::Left, int8_t, 16, 128, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal> v145 = Tile<TileType::Left, int8_t, 16, 128, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>(v92, v41);

          uint64_t v146 = (uint64_t) v18;
          TASSIGN(v145, v146);
          wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
          pipe_barrier(PIPE_MTE1);
          uint16_t v147 = static_cast<uint16_t>(v37);
          uint16_t v148 = static_cast<uint16_t>(v144);
          TEXTRACT(v145, v98, v147, v148);

          Tile<TileType::Right, int8_t, 128, 256, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v149 = Tile<TileType::Right, int8_t, 128, 256, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v41, v33);

          uint64_t v150 = (uint64_t) v18;
          TASSIGN(v149, v150);
          uint16_t v151 = static_cast<uint16_t>(v144);
          uint16_t v152 = static_cast<uint16_t>(v37);
          TEXTRACT(v149, v142, v151, v152);
          set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

          Tile<TileType::Left, int8_t, 16, 128, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal> v153 = Tile<TileType::Left, int8_t, 16, 128, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>(v92, v41);

          uint64_t v154 = (uint64_t) v23;
          TASSIGN(v153, v154);

          int64_t v155 = (int64_t) ((uint64_t) v144 + (uint64_t) v41);
          wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
          uint16_t v156 = static_cast<uint16_t>(v37);
          uint16_t v157 = static_cast<uint16_t>(v155);
          TEXTRACT(v153, v98, v156, v157);

          Tile<TileType::Right, int8_t, 128, 256, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v158 = Tile<TileType::Right, int8_t, 128, 256, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v41, v33);

          uint64_t v159 = (uint64_t) v24;
          TASSIGN(v158, v159);
          uint16_t v160 = static_cast<uint16_t>(v155);
          uint16_t v161 = static_cast<uint16_t>(v37);
          TEXTRACT(v158, v142, v160, v161);
          set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);

          bool v162 = v95 == v37;

          wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
          if (v162 & v144 == v37) {
            pipe_barrier(PIPE_M);
            TMATMUL(v93, v145, v149);
          } else {
            pipe_barrier(PIPE_M);
            TMATMUL_ACC(v93, v93, v145, v149);
          };
          set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);

          wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
          if (v162 & v144 == v42) {
            pipe_barrier(PIPE_M);
            TMATMUL(v93, v153, v158);
          } else {
            pipe_barrier(PIPE_M);
            TMATMUL_ACC(v93, v93, v153, v158);
          };
          set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        };
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);

        Tile<TileType::Mat, int8_t, 512, 256, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v163 = Tile<TileType::Mat, int8_t, 512, 256, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v40, v33);

        uint64_t v164 = (uint64_t) v22;
        TASSIGN(v163, v164);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
        for (int64_t v165 = v37; v165 < v40; v165 += v33) {

          Tile<TileType::Left, int8_t, 16, 128, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal> v166 = Tile<TileType::Left, int8_t, 16, 128, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>(v92, v41);

          uint64_t v167 = (uint64_t) v25;
          TASSIGN(v166, v167);
          wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
          uint16_t v168 = static_cast<uint16_t>(v37);
          uint16_t v169 = static_cast<uint16_t>(v165);
          TEXTRACT(v166, v121, v168, v169);

          Tile<TileType::Right, int8_t, 128, 256, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v170 = Tile<TileType::Right, int8_t, 128, 256, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v41, v33);

          uint64_t v171 = (uint64_t) v18;
          TASSIGN(v170, v171);
          pipe_barrier(PIPE_MTE1);
          uint16_t v172 = static_cast<uint16_t>(v165);
          uint16_t v173 = static_cast<uint16_t>(v37);
          TEXTRACT(v170, v163, v172, v173);
          set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);

          Tile<TileType::Left, int8_t, 16, 128, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal> v174 = Tile<TileType::Left, int8_t, 16, 128, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>(v92, v41);

          uint64_t v175 = (uint64_t) v26;
          TASSIGN(v174, v175);

          int64_t v176 = (int64_t) ((uint64_t) v165 + (uint64_t) v41);
          wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
          uint16_t v177 = static_cast<uint16_t>(v37);
          uint16_t v178 = static_cast<uint16_t>(v176);
          TEXTRACT(v174, v121, v177, v178);

          Tile<TileType::Right, int8_t, 128, 256, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v179 = Tile<TileType::Right, int8_t, 128, 256, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v41, v33);

          uint64_t v180 = (uint64_t) v24;
          TASSIGN(v179, v180);
          uint16_t v181 = static_cast<uint16_t>(v176);
          uint16_t v182 = static_cast<uint16_t>(v37);
          TEXTRACT(v179, v163, v181, v182);
          set_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);

          bool v183 = v95 == v43;

          wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
          if (v183 & v165 == v37) {
            pipe_barrier(PIPE_M);
            TMATMUL(v93, v166, v170);
          } else {
            pipe_barrier(PIPE_M);
            TMATMUL_ACC(v93, v93, v166, v170);
          };
          set_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);

          wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
          if (v183 & v165 == v42) {
            pipe_barrier(PIPE_M);
            TMATMUL(v93, v174, v179);
          } else {
            pipe_barrier(PIPE_M);
            TMATMUL_ACC(v93, v93, v174, v179);
          };
          set_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
        };
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
      };
      wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
      wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
      wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
      set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
      set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);

      Tile<TileType::Acc, int32_t, 16, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Null> v184 = Tile<TileType::Acc, int32_t, 16, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Null>(v34, v33);

      uint64_t v185 = (uint64_t) v19;
      TASSIGN(v184, v185);
      wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
      wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
      set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
      set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
      for (int64_t v186 = v37; v186 < v31; v186 += v39) {

        int64_t v187 = (int64_t) ((uint64_t) v186 * (uint64_t) v40);

        int64_t v188 = (int64_t) ((uint64_t) v187 + (uint64_t) v40);

        Tile<TileType::Mat, int8_t, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v189 = Tile<TileType::Mat, int8_t, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v92, v40);

        uint64_t v190 = (uint64_t) v19;
        TASSIGN(v189, v190);

        int64_t v191 = v90 < v37 ? v37 : v90;

        int64_t v192 = v187 < v37 ? v37 : v187;

        const int64_t v193 = 0;

        __gm__ int8_t* v194 = PTOAS__GLOBAL_TENSOR_DATA(v53);

        const int64_t v195 = 1;

        const int64_t v196 = 1;

        const int64_t v197 = 1;

        int64_t v198 = v92 * v28;

        int64_t v199 = v197 * v198;

        pto::Shape<1, 1, 1, -1, 512> v200 = pto::Shape<1, 1, 1, -1, 512>(v195, v196, v197, v92, v40);

        pto::Stride<-1, -1, -1, -1, -1> v201 = pto::Stride<-1, -1, -1, -1, -1>(v196 * v199, v199, v198, v28, v29);

        GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v202 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v194 + (v193 + v191 * v28 + v192 * v29), v200, v201);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
        TLOAD(v189, v202);

        Tile<TileType::Mat, int8_t, 256, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v203 = Tile<TileType::Mat, int8_t, 256, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v33, v40);

        uint64_t v204 = (uint64_t) v20;
        TASSIGN(v203, v204);

        int64_t v205 = v85 < v37 ? v37 : v85;

        __gm__ int8_t* v206 = PTOAS__GLOBAL_TENSOR_DATA(v69);

        const int64_t v207 = 0;

        const int64_t v208 = 4096;

        pto::Shape<1, 1, 1, 256, 512> v209 = pto::Shape<1, 1, 1, 256, 512>();

        pto::Stride<1048576, 1048576, 1048576, 4096, 1> v210 = pto::Stride<1048576, 1048576, 1048576, 4096, 1>();

        GlobalTensor<int8_t, pto::Shape<1, 16, 16, 16, 32>, pto::Stride<131072, 8192, 512, 32, 1>, pto::Layout::NZ> v211(v206 + ((v205 / 256) * expert_stride * 1048576 + v192 * 256 + (v205 % 256) * 32), pto::Shape<1, 16, 16, 16, 32>(), pto::Stride<131072, 8192, 512, 32, 1>());
        TLOAD(v203, v211);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);

        Tile<TileType::Mat, int8_t, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v212 = Tile<TileType::Mat, int8_t, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v92, v40);

        uint64_t v213 = (uint64_t) v21;
        TASSIGN(v212, v213);

        int64_t v214 = v188 < v37 ? v37 : v188;

        const int64_t v215 = 0;

        __gm__ int8_t* v216 = PTOAS__GLOBAL_TENSOR_DATA(v53);

        const int64_t v217 = 1;

        const int64_t v218 = 1;

        const int64_t v219 = 1;

        int64_t v220 = v92 * v28;

        int64_t v221 = v219 * v220;

        pto::Shape<1, 1, 1, -1, 512> v222 = pto::Shape<1, 1, 1, -1, 512>(v217, v218, v219, v92, v40);

        pto::Stride<-1, -1, -1, -1, -1> v223 = pto::Stride<-1, -1, -1, -1, -1>(v218 * v221, v221, v220, v28, v29);

        GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v224 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v216 + (v215 + v191 * v28 + v214 * v29), v222, v223);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
        TLOAD(v212, v224);

        Tile<TileType::Mat, int8_t, 256, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v225 = Tile<TileType::Mat, int8_t, 256, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v33, v40);

        uint64_t v226 = (uint64_t) v22;
        TASSIGN(v225, v226);

        __gm__ int8_t* v227 = PTOAS__GLOBAL_TENSOR_DATA(v69);

        const int64_t v228 = 0;

        const int64_t v229 = 4096;

        pto::Shape<1, 1, 1, 256, 512> v230 = pto::Shape<1, 1, 1, 256, 512>();

        pto::Stride<1048576, 1048576, 1048576, 4096, 1> v231 = pto::Stride<1048576, 1048576, 1048576, 4096, 1>();

        GlobalTensor<int8_t, pto::Shape<1, 16, 16, 16, 32>, pto::Stride<131072, 8192, 512, 32, 1>, pto::Layout::NZ> v232(v227 + ((v205 / 256) * expert_stride * 1048576 + v214 * 256 + (v205 % 256) * 32), pto::Shape<1, 16, 16, 16, 32>(), pto::Stride<131072, 8192, 512, 32, 1>());
        TLOAD(v225, v232);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);

        Tile<TileType::Mat, int8_t, 512, 256, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v233 = Tile<TileType::Mat, int8_t, 512, 256, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v40, v33);

        uint64_t v234 = (uint64_t) v20;
        TASSIGN(v233, v234);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        for (int64_t v235 = v37; v235 < v40; v235 += v33) {

          Tile<TileType::Left, int8_t, 16, 128, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal> v236 = Tile<TileType::Left, int8_t, 16, 128, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>(v92, v41);

          uint64_t v237 = (uint64_t) v18;
          TASSIGN(v236, v237);
          wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
          uint16_t v238 = static_cast<uint16_t>(v37);
          uint16_t v239 = static_cast<uint16_t>(v235);
          TEXTRACT(v236, v189, v238, v239);

          Tile<TileType::Right, int8_t, 128, 256, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v240 = Tile<TileType::Right, int8_t, 128, 256, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v41, v33);

          uint64_t v241 = (uint64_t) v18;
          TASSIGN(v240, v241);
          pipe_barrier(PIPE_MTE1);
          uint16_t v242 = static_cast<uint16_t>(v235);
          uint16_t v243 = static_cast<uint16_t>(v37);
          TEXTRACT(v240, v233, v242, v243);
          set_flag(PIPE_MTE1, PIPE_M, EVENT_ID4);

          Tile<TileType::Left, int8_t, 16, 128, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal> v244 = Tile<TileType::Left, int8_t, 16, 128, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>(v92, v41);

          uint64_t v245 = (uint64_t) v23;
          TASSIGN(v244, v245);

          int64_t v246 = (int64_t) ((uint64_t) v235 + (uint64_t) v41);
          wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
          uint16_t v247 = static_cast<uint16_t>(v37);
          uint16_t v248 = static_cast<uint16_t>(v246);
          TEXTRACT(v244, v189, v247, v248);

          Tile<TileType::Right, int8_t, 128, 256, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v249 = Tile<TileType::Right, int8_t, 128, 256, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v41, v33);

          uint64_t v250 = (uint64_t) v24;
          TASSIGN(v249, v250);
          uint16_t v251 = static_cast<uint16_t>(v246);
          uint16_t v252 = static_cast<uint16_t>(v37);
          TEXTRACT(v249, v233, v251, v252);
          set_flag(PIPE_MTE1, PIPE_M, EVENT_ID5);

          bool v253 = v186 == v37;

          wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID4);
          if (v253 & v235 == v37) {
            pipe_barrier(PIPE_M);
            TMATMUL(v184, v236, v240);
          } else {
            pipe_barrier(PIPE_M);
            TMATMUL_ACC(v184, v184, v236, v240);
          };
          set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);

          wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID5);
          if (v253 & v235 == v42) {
            pipe_barrier(PIPE_M);
            TMATMUL(v184, v244, v249);
          } else {
            pipe_barrier(PIPE_M);
            TMATMUL_ACC(v184, v184, v244, v249);
          };
          set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        };
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);

        Tile<TileType::Mat, int8_t, 512, 256, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v254 = Tile<TileType::Mat, int8_t, 512, 256, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v40, v33);

        uint64_t v255 = (uint64_t) v22;
        TASSIGN(v254, v255);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        for (int64_t v256 = v37; v256 < v40; v256 += v33) {

          Tile<TileType::Left, int8_t, 16, 128, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal> v257 = Tile<TileType::Left, int8_t, 16, 128, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>(v92, v41);

          uint64_t v258 = (uint64_t) v25;
          TASSIGN(v257, v258);
          wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
          uint16_t v259 = static_cast<uint16_t>(v37);
          uint16_t v260 = static_cast<uint16_t>(v256);
          TEXTRACT(v257, v212, v259, v260);

          Tile<TileType::Right, int8_t, 128, 256, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v261 = Tile<TileType::Right, int8_t, 128, 256, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v41, v33);

          uint64_t v262 = (uint64_t) v18;
          TASSIGN(v261, v262);
          pipe_barrier(PIPE_MTE1);
          uint16_t v263 = static_cast<uint16_t>(v256);
          uint16_t v264 = static_cast<uint16_t>(v37);
          TEXTRACT(v261, v254, v263, v264);
          set_flag(PIPE_MTE1, PIPE_M, EVENT_ID6);

          Tile<TileType::Left, int8_t, 16, 128, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal> v265 = Tile<TileType::Left, int8_t, 16, 128, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>(v92, v41);

          uint64_t v266 = (uint64_t) v26;
          TASSIGN(v265, v266);

          int64_t v267 = (int64_t) ((uint64_t) v256 + (uint64_t) v41);
          wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
          uint16_t v268 = static_cast<uint16_t>(v37);
          uint16_t v269 = static_cast<uint16_t>(v267);
          TEXTRACT(v265, v212, v268, v269);

          Tile<TileType::Right, int8_t, 128, 256, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v270 = Tile<TileType::Right, int8_t, 128, 256, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v41, v33);

          uint64_t v271 = (uint64_t) v24;
          TASSIGN(v270, v271);
          uint16_t v272 = static_cast<uint16_t>(v267);
          uint16_t v273 = static_cast<uint16_t>(v37);
          TEXTRACT(v270, v254, v272, v273);
          set_flag(PIPE_MTE1, PIPE_M, EVENT_ID7);

          bool v274 = v186 == v43;

          wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID6);
          if (v274 & v256 == v37) {
            pipe_barrier(PIPE_M);
            TMATMUL(v184, v257, v261);
          } else {
            pipe_barrier(PIPE_M);
            TMATMUL_ACC(v184, v184, v257, v261);
          };
          set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);

          wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID7);
          if (v274 & v256 == v42) {
            pipe_barrier(PIPE_M);
            TMATMUL(v184, v265, v270);
          } else {
            pipe_barrier(PIPE_M);
            TMATMUL_ACC(v184, v184, v265, v270);
          };
          set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        };
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
      };
      wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
      wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
      wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
      set_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
      set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID6);
      wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
      TPUSH<TPipe<0, Direction::DIR_BOTH, 32768, 2, 2, false>, Tile<TileType::Acc, int32_t, 16, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Null>, TileSplitAxis::TILE_UP_DOWN>(v78, v93);
      wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
      TPUSH<TPipe<0, Direction::DIR_BOTH, 32768, 2, 2, false>, Tile<TileType::Acc, int32_t, 16, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Null>, TileSplitAxis::TILE_UP_DOWN>(v78, v184);
      set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
      // WP_FIRST_BEGIN: original Up L1 users and final MMA have completed.
      using wp_tile_t = Tile<TileType::Mat, int8_t, 512, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>;
      wp_tile_t wp_first(512, 256);
      TASSIGN(wp_first, static_cast<uint64_t>(v20));
      int64_t wp_row = v86 < v37 ? v37 : v86;
      auto wp_addr = PTOAS__GLOBAL_TENSOR_DATA(v77) + expert_w2_offset(wp_row, 256, expert_stride);
      using wp_shape_t = pto::Shape<1, 8, 32, 16, 32>;
      using wp_stride_t = pto::Stride<131072, 16384, 512, 32, 1>;
      GlobalTensor<int8_t, wp_shape_t, wp_stride_t, pto::Layout::NZ> wp_global(wp_addr, wp_shape_t(), wp_stride_t());

      TLOAD(wp_first, wp_global);
      set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);

      // WP_FIRST_END

      const int32_t v275 = 16;

      const int32_t v276 = 256;

      Tile<TileType::Mat, int8_t, 16, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v277 = Tile<TileType::Mat, int8_t, 16, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v275, v276);
      pipe_barrier(PIPE_MTE2);
      TPOP<TPipe<0, Direction::DIR_BOTH, 32768, 2, 2, false>, Tile<TileType::Mat, int8_t, 16, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>, TileSplitAxis::TILE_UP_DOWN>(v78, v277);
      set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
      wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID6);
      wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
      wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
      wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
      set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
      set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
      for (int64_t v278 = v37; v278 < v31; v278 += v39) {

        int64_t v279 = (int64_t) ((uint64_t) v278 * (uint64_t) v40);

        Tile<TileType::Mat, int8_t, 512, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v280 = Tile<TileType::Mat, int8_t, 512, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v40, v33);

        uint64_t v281 = (uint64_t) v20;
        TASSIGN(v280, v281);

        int64_t v282 = (int64_t) ((uint64_t) v86 + (uint64_t) v279);

        int64_t v283 = v282 < v37 ? v37 : v282;

        __gm__ int8_t* v284 = PTOAS__GLOBAL_TENSOR_DATA(v77);

        const int64_t v285 = 0;

        const int64_t v286 = 256;

        pto::Shape<1, 1, 1, 512, 256> v287 = pto::Shape<1, 1, 1, 512, 256>();

        pto::Stride<131072, 131072, 131072, 256, 1> v288 = pto::Stride<131072, 131072, 131072, 256, 1>();

        GlobalTensor<int8_t, pto::Shape<1, 8, 32, 16, 32>, pto::Stride<131072, 16384, 512, 32, 1>, pto::Layout::NZ> v289(v284 + (v285 + expert_w2_offset(v283, v286, expert_stride)), pto::Shape<1, 8, 32, 16, 32>(), pto::Stride<131072, 16384, 512, 32, 1>());
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        // WP_SKIP_BEGIN: first panel already loaded, original ID7 credit still consumed above.
        if (v278 != v37) {
        TLOAD(v280, v289);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
        }
        // WP_SKIP_END

        Tile<TileType::Mat, int8_t, 512, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v290 = Tile<TileType::Mat, int8_t, 512, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v40, v33);

        uint64_t v291 = (uint64_t) v22;
        TASSIGN(v290, v291);

        int64_t v292 = (int64_t) ((uint64_t) v86 + (uint64_t) ((int64_t) (uint64_t) v279 + (uint64_t) v40));

        int64_t v293 = v292 < v37 ? v37 : v292;

        __gm__ int8_t* v294 = PTOAS__GLOBAL_TENSOR_DATA(v77);

        const int64_t v295 = 0;

        const int64_t v296 = 256;

        pto::Shape<1, 1, 1, 512, 256> v297 = pto::Shape<1, 1, 1, 512, 256>();

        pto::Stride<131072, 131072, 131072, 256, 1> v298 = pto::Stride<131072, 131072, 131072, 256, 1>();

        GlobalTensor<int8_t, pto::Shape<1, 8, 32, 16, 32>, pto::Stride<131072, 16384, 512, 32, 1>, pto::Layout::NZ> v299(v294 + (v295 + expert_w2_offset(v293, v296, expert_stride)), pto::Shape<1, 8, 32, 16, 32>(), pto::Stride<131072, 16384, 512, 32, 1>());
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
        TLOAD(v290, v299);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);

        Tile<TileType::Mat, int8_t, 256, 512, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v300 = Tile<TileType::Mat, int8_t, 256, 512, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v33, v40);

        uint64_t v301 = (uint64_t) v20;
        TASSIGN(v300, v301);

        Tile<TileType::Acc, int32_t, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Null> v302 = Tile<TileType::Acc, int32_t, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Null>(v34, v40);

        uint64_t v303 = (uint64_t) v18;
        TASSIGN(v302, v303);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        for (int64_t v304 = v37; v304 < v33; v304 += v41) {

          Tile<TileType::Left, int8_t, 16, 64, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v305 = Tile<TileType::Left, int8_t, 16, 64, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v34, v44);

          uint64_t v306 = (uint64_t) v18;
          TASSIGN(v305, v306);
          wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
          uint16_t v307 = static_cast<uint16_t>(v37);
          uint16_t v308 = static_cast<uint16_t>(v304);
          TEXTRACT(v305, v277, v307, v308);

          Tile<TileType::Right, int8_t, 64, 512, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v309 = Tile<TileType::Right, int8_t, 64, 512, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v44, v40);

          uint64_t v310 = (uint64_t) v18;
          TASSIGN(v309, v310);
          pipe_barrier(PIPE_MTE1);
          uint16_t v311 = static_cast<uint16_t>(v304);
          uint16_t v312 = static_cast<uint16_t>(v37);
          TEXTRACT(v309, v300, v311, v312);
          set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

          Tile<TileType::Left, int8_t, 16, 64, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v313 = Tile<TileType::Left, int8_t, 16, 64, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v34, v44);

          uint64_t v314 = (uint64_t) v23;
          TASSIGN(v313, v314);

          int64_t v315 = (int64_t) ((uint64_t) v304 + (uint64_t) v44);
          wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
          uint16_t v316 = static_cast<uint16_t>(v37);
          uint16_t v317 = static_cast<uint16_t>(v315);
          TEXTRACT(v313, v277, v316, v317);

          Tile<TileType::Right, int8_t, 64, 512, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v318 = Tile<TileType::Right, int8_t, 64, 512, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v44, v40);

          uint64_t v319 = (uint64_t) v24;
          TASSIGN(v318, v319);
          uint16_t v320 = static_cast<uint16_t>(v315);
          uint16_t v321 = static_cast<uint16_t>(v37);
          TEXTRACT(v318, v300, v320, v321);
          set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);

          wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
          if (v304 == v37) {
            pipe_barrier(PIPE_M);
            TMATMUL(v302, v305, v309);
          } else {
            pipe_barrier(PIPE_M);
            TMATMUL_ACC(v302, v302, v305, v309);
          };
          set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);

          wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
          if (v304 == v45) {
            pipe_barrier(PIPE_M);
            TMATMUL(v302, v313, v318);
          } else {
            pipe_barrier(PIPE_M);
            TMATMUL_ACC(v302, v302, v313, v318);
          };
          set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        };
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID2);
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID2);
        TPUSH<TPipe<0, Direction::DIR_BOTH, 32768, 2, 2, false>, Tile<TileType::Acc, int32_t, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Null>, TileSplitAxis::TILE_UP_DOWN>(v78, v302);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID2);

        Tile<TileType::Mat, int8_t, 256, 512, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v322 = Tile<TileType::Mat, int8_t, 256, 512, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v33, v40);

        uint64_t v323 = (uint64_t) v22;
        TASSIGN(v322, v323);

        Tile<TileType::Acc, int32_t, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Null> v324 = Tile<TileType::Acc, int32_t, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Null>(v34, v40);

        uint64_t v325 = (uint64_t) v19;
        TASSIGN(v324, v325);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        for (int64_t v326 = v37; v326 < v33; v326 += v41) {

          Tile<TileType::Left, int8_t, 16, 64, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v327 = Tile<TileType::Left, int8_t, 16, 64, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v34, v44);

          uint64_t v328 = (uint64_t) v25;
          TASSIGN(v327, v328);
          wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
          uint16_t v329 = static_cast<uint16_t>(v37);
          uint16_t v330 = static_cast<uint16_t>(v326);
          TEXTRACT(v327, v277, v329, v330);

          Tile<TileType::Right, int8_t, 64, 512, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v331 = Tile<TileType::Right, int8_t, 64, 512, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v44, v40);

          uint64_t v332 = (uint64_t) v18;
          TASSIGN(v331, v332);
          pipe_barrier(PIPE_MTE1);
          uint16_t v333 = static_cast<uint16_t>(v326);
          uint16_t v334 = static_cast<uint16_t>(v37);
          TEXTRACT(v331, v322, v333, v334);
          set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

          Tile<TileType::Left, int8_t, 16, 64, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v335 = Tile<TileType::Left, int8_t, 16, 64, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v34, v44);

          uint64_t v336 = (uint64_t) v26;
          TASSIGN(v335, v336);

          int64_t v337 = (int64_t) ((uint64_t) v326 + (uint64_t) v44);
          wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
          uint16_t v338 = static_cast<uint16_t>(v37);
          uint16_t v339 = static_cast<uint16_t>(v337);
          TEXTRACT(v335, v277, v338, v339);

          Tile<TileType::Right, int8_t, 64, 512, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v340 = Tile<TileType::Right, int8_t, 64, 512, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v44, v40);

          uint64_t v341 = (uint64_t) v24;
          TASSIGN(v340, v341);
          uint16_t v342 = static_cast<uint16_t>(v337);
          uint16_t v343 = static_cast<uint16_t>(v37);
          TEXTRACT(v340, v322, v342, v343);
          set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);

          wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
          if (v326 == v37) {
            pipe_barrier(PIPE_M);
            TMATMUL(v324, v327, v331);
          } else {
            pipe_barrier(PIPE_M);
            TMATMUL_ACC(v324, v324, v327, v331);
          };
          set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);

          wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
          if (v326 == v45) {
            pipe_barrier(PIPE_M);
            TMATMUL(v324, v335, v340);
          } else {
            pipe_barrier(PIPE_M);
            TMATMUL_ACC(v324, v324, v335, v340);
          };
          set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        };
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID3);
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID3);
        TPUSH<TPipe<0, Direction::DIR_BOTH, 32768, 2, 2, false>, Tile<TileType::Acc, int32_t, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Null>, TileSplitAxis::TILE_UP_DOWN>(v78, v324);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
      };
      wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
      wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
      wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
      set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
      set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
      TFREE<TPipe<0, Direction::DIR_BOTH, 32768, 2, 2, false>, TileSplitAxis::TILE_UP_DOWN>(v78);
    };
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  }
  wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
  wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
  wait_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
  #endif // __DAV_CUBE__

  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}

static __aicore__ void expert_tail_partner_hard_aic(__gm__ mk1_route::Record* routes, __gm__ int8_t* v4, __gm__ int8_t* v5, __gm__ int8_t* v6, __gm__ float* v7, __gm__ float* v8, __gm__ float* v10, __gm__ bfloat16_t* v12, __gm__ int8_t* v13, __gm__ float* v14, __gm__ float* v15, int32_t v16, int32_t v17, int64_t expert_stride) {
  using T = float;

  #if defined(__DAV_CUBE__)
  const int32_t v18 = 0;

  const int64_t v19 = 0;

  const int64_t v20 = 65536;

  const int64_t v21 = 81920;

  const int64_t v22 = 73728;

  const int64_t v23 = 212992;

  const int64_t v24 = 4096;

  const int64_t v25 = 32768;

  const int64_t v26 = 8192;

  const int64_t v27 = 12288;

  const int64_t v28 = 1;

  const int64_t v29 = 8;

  const int64_t v30 = 592;

  const int64_t v31 = 4096;

  const int64_t v32 = 65792;

  const int64_t v33 = 256;

  const int64_t v34 = 16;

  const int64_t v35 = 1052672;

  const int64_t v36 = 23;

  const int64_t v37 = 12;

  const int64_t v38 = 24;

  const int64_t v39 = 0;

  const int64_t v40 = 36;

  const int64_t v41 = 128;

  const int64_t v42 = 2;

  const int64_t v43 = 512;

  const int64_t v44 = 4;

  const int64_t v45 = 2048;

  const int64_t v46 = 64;

  const int64_t v47 = 1;

  const int64_t v48 = 1;

  const int64_t v49 = 1;

  int64_t v50 = v30 * v31;

  int64_t v51 = v49 * v50;

  pto::Shape<1, 1, 1, -1, -1> v52 = pto::Shape<1, 1, 1, -1, -1>(v47, v48, v49, v30, v31);

  pto::Stride<-1, -1, -1, -1, -1> v53 = pto::Stride<-1, -1, -1, -1, -1>(v48 * v51, v51, v50, v31, v28);

  GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v54 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v4, v52, v53);

  const int64_t v55 = 1;

  const int64_t v56 = 1;

  const int64_t v57 = 1;

  int64_t v58 = v32 * v31;

  int64_t v59 = v57 * v58;

  pto::Shape<1, 1, 1, -1, -1> v60 = pto::Shape<1, 1, 1, -1, -1>(v55, v56, v57, v32, v31);

  pto::Stride<-1, -1, -1, -1, -1> v61 = pto::Stride<-1, -1, -1, -1, -1>(v56 * v59, v59, v58, v31, v28);

  GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v62 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v5, v60, v61);

  const int64_t v63 = 1;

  const int64_t v64 = 1;

  const int64_t v65 = 1;

  int64_t v66 = v32 * v31;

  int64_t v67 = v65 * v66;

  pto::Shape<1, 1, 1, -1, -1> v68 = pto::Shape<1, 1, 1, -1, -1>(v63, v64, v65, v32, v31);

  pto::Stride<-1, -1, -1, -1, -1> v69 = pto::Stride<-1, -1, -1, -1, -1>(v64 * v67, v67, v66, v31, v28);

  GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v70 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v6, v68, v69);

  const int64_t v71 = 1;

  const int64_t v72 = 1;

  const int64_t v73 = 1;

  int64_t v74 = v35 * v33;

  int64_t v75 = v73 * v74;

  pto::Shape<1, 1, 1, -1, -1> v76 = pto::Shape<1, 1, 1, -1, -1>(v71, v72, v73, v35, v33);

  pto::Stride<-1, -1, -1, -1, -1> v77 = pto::Stride<-1, -1, -1, -1, -1>(v72 * v75, v75, v74, v33, v28);

  GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v78 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v13, v76, v77);
  auto v79 = TPipe<4, Direction::DIR_BOTH, 32768, 2, 2, false>(v15, v18, v18);

  int64_t v80 = (int64_t) v16;

  int64_t v81 = (int64_t) ((uint64_t) v36 - (uint64_t) v80);

  const int64_t v82 = 1;

  const int64_t v83 = 0;

  int64_t v84 = v80 / v37;

  bool v85 = v80 < v83;

  bool v86 = v37 < v83;

  bool v87 = v85 == v86;

  int64_t v88 = v80 % v37 != v83 && v85 != v86 ? v84 - v82 : v84;

  int64_t v89 = v80 < v81 ? v80 : v81;

  int64_t v90 = (int64_t) ((uint64_t) v89 + (uint64_t) v38);
  set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
  set_flag(PIPE_FIX, PIPE_M, EVENT_ID2);

  const uint32_t route_header = mk1_route::header(routes + v90);
    int32_t v91 = mk1_route::slot(route_header);

  int64_t v92 = (int64_t) v91;

  int32_t v93 = mk1_route::expert(route_header);

  int64_t v94 = (int64_t) v93;

  int32_t v95 = mk1_route::rows(route_header);

  int64_t v96 = (int64_t) v95;

  const int32_t v97 = 1;

  const int32_t v98 = 0;

  int64_t v99 = (int64_t) ((uint64_t) v88 * (uint64_t) v41);

  int64_t v100 = (int64_t) ((uint64_t) v92 * (uint64_t) v34);

  int64_t v101 = (int64_t) ((uint64_t) v94 * (uint64_t) v33);

  int64_t v102 = (int64_t) ((uint64_t) v101 + (uint64_t) v99);

  if ((int64_t) v97 > v39 & (int64_t) v98 == v39) {

    bool v103 = v96 > v39;
    if (v103) {

      Tile<TileType::Acc, int32_t, 16, 128, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Null> v104 = Tile<TileType::Acc, int32_t, 16, 128, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Null>(v34, v41);

      uint64_t v105 = (uint64_t) v19;
      TASSIGN(v104, v105);
      set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
      set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
      set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
      set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
      for (int64_t v106 = v39; v106 < v29; v106 += v42) {

        int64_t v107 = (int64_t) ((uint64_t) v106 * (uint64_t) v43);

        int64_t v108 = (int64_t) ((uint64_t) v107 + (uint64_t) v43);

        Tile<TileType::Mat, int8_t, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v109 = Tile<TileType::Mat, int8_t, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v96, v43);

        uint64_t v110 = (uint64_t) v20;
        TASSIGN(v109, v110);

        int64_t v111 = v100 < v39 ? v39 : v100;

        int64_t v112 = v107 < v39 ? v39 : v107;

        const int64_t v113 = 0;

        __gm__ int8_t* v114 = PTOAS__GLOBAL_TENSOR_DATA(v54);

        const int64_t v115 = 1;

        const int64_t v116 = 1;

        const int64_t v117 = 1;

        int64_t v118 = v96 * v31;

        int64_t v119 = v117 * v118;

        pto::Shape<1, 1, 1, -1, 512> v120 = pto::Shape<1, 1, 1, -1, 512>(v115, v116, v117, v96, v43);

        pto::Stride<-1, -1, -1, -1, -1> v121 = pto::Stride<-1, -1, -1, -1, -1>(v116 * v119, v119, v118, v31, v28);

        GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v122 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v114 + (v113 + v111 * v31 + v112 * v28), v120, v121);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        TLOAD(v109, v122);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

        Tile<TileType::Mat, int8_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v123 = Tile<TileType::Mat, int8_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v41, v43);

        uint64_t v124 = (uint64_t) v21;
        TASSIGN(v123, v124);

        int64_t v125 = v102 < v39 ? v39 : v102;

        __gm__ int8_t* v126 = PTOAS__GLOBAL_TENSOR_DATA(v62);

        const int64_t v127 = 0;

        const int64_t v128 = 4096;

        pto::Shape<1, 1, 1, 128, 512> v129 = pto::Shape<1, 1, 1, 128, 512>();

        pto::Stride<524288, 524288, 524288, 4096, 1> v130 = pto::Stride<524288, 524288, 524288, 4096, 1>();

        GlobalTensor<int8_t, pto::Shape<1, 16, 8, 16, 32>, pto::Stride<131072, 8192, 512, 32, 1>, pto::Layout::NZ> v131(v126 + ((v125 / 256) * expert_stride * 1048576 + v112 * 256 + (v125 % 256) * 32), pto::Shape<1, 16, 8, 16, 32>(), pto::Stride<131072, 8192, 512, 32, 1>());
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
        TLOAD(v123, v131);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);

        Tile<TileType::Mat, int8_t, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v132 = Tile<TileType::Mat, int8_t, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v96, v43);

        uint64_t v133 = (uint64_t) v22;
        TASSIGN(v132, v133);

        int64_t v134 = v108 < v39 ? v39 : v108;

        const int64_t v135 = 0;

        __gm__ int8_t* v136 = PTOAS__GLOBAL_TENSOR_DATA(v54);

        const int64_t v137 = 1;

        const int64_t v138 = 1;

        const int64_t v139 = 1;

        int64_t v140 = v96 * v31;

        int64_t v141 = v139 * v140;

        pto::Shape<1, 1, 1, -1, 512> v142 = pto::Shape<1, 1, 1, -1, 512>(v137, v138, v139, v96, v43);

        pto::Stride<-1, -1, -1, -1, -1> v143 = pto::Stride<-1, -1, -1, -1, -1>(v138 * v141, v141, v140, v31, v28);

        GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v144 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v136 + (v135 + v111 * v31 + v134 * v28), v142, v143);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
        TLOAD(v132, v144);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);

        Tile<TileType::Mat, int8_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v145 = Tile<TileType::Mat, int8_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v41, v43);

        uint64_t v146 = (uint64_t) v23;
        TASSIGN(v145, v146);

        __gm__ int8_t* v147 = PTOAS__GLOBAL_TENSOR_DATA(v62);

        const int64_t v148 = 0;

        const int64_t v149 = 4096;

        pto::Shape<1, 1, 1, 128, 512> v150 = pto::Shape<1, 1, 1, 128, 512>();

        pto::Stride<524288, 524288, 524288, 4096, 1> v151 = pto::Stride<524288, 524288, 524288, 4096, 1>();

        GlobalTensor<int8_t, pto::Shape<1, 16, 8, 16, 32>, pto::Stride<131072, 8192, 512, 32, 1>, pto::Layout::NZ> v152(v147 + ((v125 / 256) * expert_stride * 1048576 + v134 * 256 + (v125 % 256) * 32), pto::Shape<1, 16, 8, 16, 32>(), pto::Stride<131072, 8192, 512, 32, 1>());
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
        TLOAD(v145, v152);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);

        Tile<TileType::Mat, int8_t, 512, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v153 = Tile<TileType::Mat, int8_t, 512, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v43, v41);

        uint64_t v154 = (uint64_t) v21;
        TASSIGN(v153, v154);

        int64_t v155 = v96 < v34 ? v96 : v34;

        Tile<TileType::Left, int8_t, 16, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal> v156 = Tile<TileType::Left, int8_t, 16, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>(v155, v33);

        uint64_t v157 = (uint64_t) v19;
        TASSIGN(v156, v157);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        uint16_t v158 = static_cast<uint16_t>(v39);
        uint16_t v159 = static_cast<uint16_t>(v39);
        TEXTRACT(v156, v109, v158, v159);

        Tile<TileType::Right, int8_t, 256, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v160 = Tile<TileType::Right, int8_t, 256, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v33, v41);

        uint64_t v161 = (uint64_t) v19;
        TASSIGN(v160, v161);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        uint16_t v162 = static_cast<uint16_t>(v39);
        uint16_t v163 = static_cast<uint16_t>(v39);
        TEXTRACT(v160, v153, v162, v163);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

        Tile<TileType::Left, int8_t, 16, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal> v164 = Tile<TileType::Left, int8_t, 16, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>(v155, v33);

        uint64_t v165 = (uint64_t) v24;
        TASSIGN(v164, v165);
        uint16_t v166 = static_cast<uint16_t>(v39);
        uint16_t v167 = static_cast<uint16_t>(v33);
        TEXTRACT(v164, v109, v166, v167);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);

        Tile<TileType::Right, int8_t, 256, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v168 = Tile<TileType::Right, int8_t, 256, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v33, v41);

        uint64_t v169 = (uint64_t) v25;
        TASSIGN(v168, v169);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        uint16_t v170 = static_cast<uint16_t>(v33);
        uint16_t v171 = static_cast<uint16_t>(v39);
        TEXTRACT(v168, v153, v170, v171);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);

        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
        if (v106 == v39) {
          pipe_barrier(PIPE_M);
          TMATMUL(v104, v156, v160);
        } else {
          pipe_barrier(PIPE_M);
          TMATMUL_ACC(v104, v104, v156, v160);
        };
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        pipe_barrier(PIPE_M);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
        TMATMUL_ACC(v104, v104, v164, v168);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);

        Tile<TileType::Mat, int8_t, 512, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v172 = Tile<TileType::Mat, int8_t, 512, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v43, v41);

        uint64_t v173 = (uint64_t) v23;
        TASSIGN(v172, v173);

        Tile<TileType::Left, int8_t, 16, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal> v174 = Tile<TileType::Left, int8_t, 16, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>(v155, v33);

        uint64_t v175 = (uint64_t) v26;
        TASSIGN(v174, v175);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        uint16_t v176 = static_cast<uint16_t>(v39);
        uint16_t v177 = static_cast<uint16_t>(v39);
        TEXTRACT(v174, v132, v176, v177);

        Tile<TileType::Right, int8_t, 256, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v178 = Tile<TileType::Right, int8_t, 256, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v33, v41);

        uint64_t v179 = (uint64_t) v19;
        TASSIGN(v178, v179);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        pipe_barrier(PIPE_MTE1);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
        uint16_t v180 = static_cast<uint16_t>(v39);
        uint16_t v181 = static_cast<uint16_t>(v39);
        TEXTRACT(v178, v172, v180, v181);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);

        Tile<TileType::Left, int8_t, 16, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal> v182 = Tile<TileType::Left, int8_t, 16, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>(v155, v33);

        uint64_t v183 = (uint64_t) v27;
        TASSIGN(v182, v183);
        uint16_t v184 = static_cast<uint16_t>(v39);
        uint16_t v185 = static_cast<uint16_t>(v33);
        TEXTRACT(v182, v132, v184, v185);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);

        Tile<TileType::Right, int8_t, 256, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v186 = Tile<TileType::Right, int8_t, 256, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v33, v41);

        uint64_t v187 = (uint64_t) v25;
        TASSIGN(v186, v187);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        uint16_t v188 = static_cast<uint16_t>(v33);
        uint16_t v189 = static_cast<uint16_t>(v39);
        TEXTRACT(v186, v172, v188, v189);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
        pipe_barrier(PIPE_M);
        TMATMUL_ACC(v104, v104, v174, v178);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        pipe_barrier(PIPE_M);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
        TMATMUL_ACC(v104, v104, v182, v186);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
      };
      wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
      wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
      wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
      wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
      wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
      wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
      set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
      set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);

      Tile<TileType::Acc, int32_t, 16, 128, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Null> v190 = Tile<TileType::Acc, int32_t, 16, 128, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Null>(v34, v41);

      uint64_t v191 = (uint64_t) v20;
      TASSIGN(v190, v191);
      wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
      wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
      set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
      set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
      set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID6);
      set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
      for (int64_t v192 = v39; v192 < v29; v192 += v42) {

        int64_t v193 = (int64_t) ((uint64_t) v192 * (uint64_t) v43);

        int64_t v194 = (int64_t) ((uint64_t) v193 + (uint64_t) v43);

        Tile<TileType::Mat, int8_t, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v195 = Tile<TileType::Mat, int8_t, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v96, v43);

        uint64_t v196 = (uint64_t) v20;
        TASSIGN(v195, v196);

        int64_t v197 = v100 < v39 ? v39 : v100;

        int64_t v198 = v193 < v39 ? v39 : v193;

        const int64_t v199 = 0;

        __gm__ int8_t* v200 = PTOAS__GLOBAL_TENSOR_DATA(v54);

        const int64_t v201 = 1;

        const int64_t v202 = 1;

        const int64_t v203 = 1;

        int64_t v204 = v96 * v31;

        int64_t v205 = v203 * v204;

        pto::Shape<1, 1, 1, -1, 512> v206 = pto::Shape<1, 1, 1, -1, 512>(v201, v202, v203, v96, v43);

        pto::Stride<-1, -1, -1, -1, -1> v207 = pto::Stride<-1, -1, -1, -1, -1>(v202 * v205, v205, v204, v31, v28);

        GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v208 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v200 + (v199 + v197 * v31 + v198 * v28), v206, v207);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
        TLOAD(v195, v208);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);

        Tile<TileType::Mat, int8_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v209 = Tile<TileType::Mat, int8_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v41, v43);

        uint64_t v210 = (uint64_t) v21;
        TASSIGN(v209, v210);

        int64_t v211 = v102 < v39 ? v39 : v102;

        __gm__ int8_t* v212 = PTOAS__GLOBAL_TENSOR_DATA(v70);

        const int64_t v213 = 0;

        const int64_t v214 = 4096;

        pto::Shape<1, 1, 1, 128, 512> v215 = pto::Shape<1, 1, 1, 128, 512>();

        pto::Stride<524288, 524288, 524288, 4096, 1> v216 = pto::Stride<524288, 524288, 524288, 4096, 1>();

        GlobalTensor<int8_t, pto::Shape<1, 16, 8, 16, 32>, pto::Stride<131072, 8192, 512, 32, 1>, pto::Layout::NZ> v217(v212 + ((v211 / 256) * expert_stride * 1048576 + v198 * 256 + (v211 % 256) * 32), pto::Shape<1, 16, 8, 16, 32>(), pto::Stride<131072, 8192, 512, 32, 1>());
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID6);
        TLOAD(v209, v217);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);

        Tile<TileType::Mat, int8_t, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v218 = Tile<TileType::Mat, int8_t, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v96, v43);

        uint64_t v219 = (uint64_t) v22;
        TASSIGN(v218, v219);

        int64_t v220 = v194 < v39 ? v39 : v194;

        const int64_t v221 = 0;

        __gm__ int8_t* v222 = PTOAS__GLOBAL_TENSOR_DATA(v54);

        const int64_t v223 = 1;

        const int64_t v224 = 1;

        const int64_t v225 = 1;

        int64_t v226 = v96 * v31;

        int64_t v227 = v225 * v226;

        pto::Shape<1, 1, 1, -1, 512> v228 = pto::Shape<1, 1, 1, -1, 512>(v223, v224, v225, v96, v43);

        pto::Stride<-1, -1, -1, -1, -1> v229 = pto::Stride<-1, -1, -1, -1, -1>(v224 * v227, v227, v226, v31, v28);

        GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v230 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, 512>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v222 + (v221 + v197 * v31 + v220 * v28), v228, v229);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        TLOAD(v218, v230);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);

        Tile<TileType::Mat, int8_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v231 = Tile<TileType::Mat, int8_t, 128, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v41, v43);

        uint64_t v232 = (uint64_t) v23;
        TASSIGN(v231, v232);

        __gm__ int8_t* v233 = PTOAS__GLOBAL_TENSOR_DATA(v70);

        const int64_t v234 = 0;

        const int64_t v235 = 4096;

        pto::Shape<1, 1, 1, 128, 512> v236 = pto::Shape<1, 1, 1, 128, 512>();

        pto::Stride<524288, 524288, 524288, 4096, 1> v237 = pto::Stride<524288, 524288, 524288, 4096, 1>();

        GlobalTensor<int8_t, pto::Shape<1, 16, 8, 16, 32>, pto::Stride<131072, 8192, 512, 32, 1>, pto::Layout::NZ> v238(v233 + ((v211 / 256) * expert_stride * 1048576 + v220 * 256 + (v211 % 256) * 32), pto::Shape<1, 16, 8, 16, 32>(), pto::Stride<131072, 8192, 512, 32, 1>());
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        TLOAD(v231, v238);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);

        Tile<TileType::Mat, int8_t, 512, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v239 = Tile<TileType::Mat, int8_t, 512, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v43, v41);

        uint64_t v240 = (uint64_t) v21;
        TASSIGN(v239, v240);

        int64_t v241 = v96 < v34 ? v96 : v34;

        Tile<TileType::Left, int8_t, 16, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal> v242 = Tile<TileType::Left, int8_t, 16, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>(v241, v33);

        uint64_t v243 = (uint64_t) v19;
        TASSIGN(v242, v243);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        uint16_t v244 = static_cast<uint16_t>(v39);
        uint16_t v245 = static_cast<uint16_t>(v39);
        TEXTRACT(v242, v195, v244, v245);

        Tile<TileType::Right, int8_t, 256, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v246 = Tile<TileType::Right, int8_t, 256, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v33, v41);

        uint64_t v247 = (uint64_t) v19;
        TASSIGN(v246, v247);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
        uint16_t v248 = static_cast<uint16_t>(v39);
        uint16_t v249 = static_cast<uint16_t>(v39);
        TEXTRACT(v246, v239, v248, v249);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID4);

        Tile<TileType::Left, int8_t, 16, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal> v250 = Tile<TileType::Left, int8_t, 16, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>(v241, v33);

        uint64_t v251 = (uint64_t) v24;
        TASSIGN(v250, v251);
        uint16_t v252 = static_cast<uint16_t>(v39);
        uint16_t v253 = static_cast<uint16_t>(v33);
        TEXTRACT(v250, v195, v252, v253);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);

        Tile<TileType::Right, int8_t, 256, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v254 = Tile<TileType::Right, int8_t, 256, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v33, v41);

        uint64_t v255 = (uint64_t) v25;
        TASSIGN(v254, v255);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
        uint16_t v256 = static_cast<uint16_t>(v33);
        uint16_t v257 = static_cast<uint16_t>(v39);
        TEXTRACT(v254, v239, v256, v257);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID6);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID5);

        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID4);
        if (v192 == v39) {
          pipe_barrier(PIPE_M);
          TMATMUL(v190, v242, v246);
        } else {
          pipe_barrier(PIPE_M);
          TMATMUL_ACC(v190, v190, v242, v246);
        };
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
        pipe_barrier(PIPE_M);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID5);
        TMATMUL_ACC(v190, v190, v250, v254);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);

        Tile<TileType::Mat, int8_t, 512, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v258 = Tile<TileType::Mat, int8_t, 512, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v43, v41);

        uint64_t v259 = (uint64_t) v23;
        TASSIGN(v258, v259);

        Tile<TileType::Left, int8_t, 16, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal> v260 = Tile<TileType::Left, int8_t, 16, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>(v241, v33);

        uint64_t v261 = (uint64_t) v26;
        TASSIGN(v260, v261);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
        uint16_t v262 = static_cast<uint16_t>(v39);
        uint16_t v263 = static_cast<uint16_t>(v39);
        TEXTRACT(v260, v218, v262, v263);

        Tile<TileType::Right, int8_t, 256, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v264 = Tile<TileType::Right, int8_t, 256, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v33, v41);

        uint64_t v265 = (uint64_t) v19;
        TASSIGN(v264, v265);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
        pipe_barrier(PIPE_MTE1);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
        uint16_t v266 = static_cast<uint16_t>(v39);
        uint16_t v267 = static_cast<uint16_t>(v39);
        TEXTRACT(v264, v258, v266, v267);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID6);

        Tile<TileType::Left, int8_t, 16, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal> v268 = Tile<TileType::Left, int8_t, 16, 256, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Normal>(v241, v33);

        uint64_t v269 = (uint64_t) v27;
        TASSIGN(v268, v269);
        uint16_t v270 = static_cast<uint16_t>(v39);
        uint16_t v271 = static_cast<uint16_t>(v33);
        TEXTRACT(v268, v218, v270, v271);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);

        Tile<TileType::Right, int8_t, 256, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v272 = Tile<TileType::Right, int8_t, 256, 128, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v33, v41);

        uint64_t v273 = (uint64_t) v25;
        TASSIGN(v272, v273);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        uint16_t v274 = static_cast<uint16_t>(v33);
        uint16_t v275 = static_cast<uint16_t>(v39);
        TEXTRACT(v272, v258, v274, v275);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID7);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID6);
        pipe_barrier(PIPE_M);
        TMATMUL_ACC(v190, v190, v260, v264);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
        pipe_barrier(PIPE_M);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID7);
        TMATMUL_ACC(v190, v190, v268, v272);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
      };
      wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
      wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID6);
      wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
      wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
      wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
      wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
      set_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
      wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
      TPUSH<TPipe<4, Direction::DIR_BOTH, 32768, 2, 2, false>, Tile<TileType::Acc, int32_t, 16, 128, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Null>, TileSplitAxis::TILE_UP_DOWN>(v79, v104);
      wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
      TPUSH<TPipe<4, Direction::DIR_BOTH, 32768, 2, 2, false>, Tile<TileType::Acc, int32_t, 16, 128, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Null>, TileSplitAxis::TILE_UP_DOWN>(v79, v190);
      pipe_barrier(PIPE_MTE2);
      pipe_barrier(PIPE_MTE3);
      pipe_barrier(PIPE_FIX);
      dsb(DSB_DDR);
    };
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    SYNCALL<SyncCoreType::Mix>();
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    if (v103) {
      dcci((__gm__ void*)0, cache_line_t::ENTIRE_DATA_CACHE);

      const int32_t v276 = 16;

      const int32_t v277 = 256;

      Tile<TileType::Mat, int8_t, 16, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v278 = Tile<TileType::Mat, int8_t, 16, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v276, v277);
      { // Same-slot first W2 band, ahead of the activation pop.
        const int64_t v279 = v39;

        int64_t v280 = (int64_t) ((uint64_t) v88 * (uint64_t) v45);

        int64_t v281 = (int64_t) ((uint64_t) v279 * (uint64_t) v43);

        int64_t v282 = (int64_t) ((uint64_t) v280 + (uint64_t) v281);

        int64_t v283 = (int64_t) ((uint64_t) v281 + (uint64_t) v43);

        int64_t v284 = (int64_t) ((uint64_t) v280 + (uint64_t) v283);

        Tile<TileType::Mat, int8_t, 512, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v285 = Tile<TileType::Mat, int8_t, 512, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v43, v33);

        uint64_t v286 = (uint64_t) v21;
        TASSIGN(v285, v286);

        int64_t v287 = (int64_t) ((uint64_t) v94 * (uint64_t) v31);

        int64_t v288 = (int64_t) ((uint64_t) v287 + (uint64_t) v282);

        int64_t v289 = v288 < v39 ? v39 : v288;

        __gm__ int8_t* v290 = PTOAS__GLOBAL_TENSOR_DATA(v78);

        const int64_t v291 = 0;

        const int64_t v292 = 256;

        pto::Shape<1, 1, 1, 512, 256> v293 = pto::Shape<1, 1, 1, 512, 256>();

        pto::Stride<131072, 131072, 131072, 256, 1> v294 = pto::Stride<131072, 131072, 131072, 256, 1>();

        GlobalTensor<int8_t, pto::Shape<1, 8, 32, 16, 32>, pto::Stride<131072, 16384, 512, 32, 1>, pto::Layout::NZ> v295(v290 + (v291 + expert_w2_offset(v289, v292, expert_stride)), pto::Shape<1, 8, 32, 16, 32>(), pto::Stride<131072, 16384, 512, 32, 1>());
        TLOAD(v285, v295);
      }
      pipe_barrier(PIPE_MTE2);
      TPOP<TPipe<4, Direction::DIR_BOTH, 32768, 2, 2, false>, Tile<TileType::Mat, int8_t, 16, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>, TileSplitAxis::TILE_UP_DOWN>(v79, v278);
      set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
      wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
      set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
      set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
      set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
      for (int64_t v279 = v39; v279 < v44; v279 += v42) {

        int64_t v280 = (int64_t) ((uint64_t) v88 * (uint64_t) v45);

        int64_t v281 = (int64_t) ((uint64_t) v279 * (uint64_t) v43);

        int64_t v282 = (int64_t) ((uint64_t) v280 + (uint64_t) v281);

        int64_t v283 = (int64_t) ((uint64_t) v281 + (uint64_t) v43);

        int64_t v284 = (int64_t) ((uint64_t) v280 + (uint64_t) v283);

        Tile<TileType::Mat, int8_t, 512, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v285 = Tile<TileType::Mat, int8_t, 512, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v43, v33);

        uint64_t v286 = (uint64_t) v21;
        TASSIGN(v285, v286);

        int64_t v287 = (int64_t) ((uint64_t) v94 * (uint64_t) v31);

        int64_t v288 = (int64_t) ((uint64_t) v287 + (uint64_t) v282);

        int64_t v289 = v288 < v39 ? v39 : v288;

        __gm__ int8_t* v290 = PTOAS__GLOBAL_TENSOR_DATA(v78);

        const int64_t v291 = 0;

        const int64_t v292 = 256;

        pto::Shape<1, 1, 1, 512, 256> v293 = pto::Shape<1, 1, 1, 512, 256>();

        pto::Stride<131072, 131072, 131072, 256, 1> v294 = pto::Stride<131072, 131072, 131072, 256, 1>();

        GlobalTensor<int8_t, pto::Shape<1, 8, 32, 16, 32>, pto::Stride<131072, 16384, 512, 32, 1>, pto::Layout::NZ> v295(v290 + (v291 + expert_w2_offset(v289, v292, expert_stride)), pto::Shape<1, 8, 32, 16, 32>(), pto::Stride<131072, 16384, 512, 32, 1>());
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        if (v279 != v39) {
          TLOAD(v285, v295);
        }
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

        Tile<TileType::Mat, int8_t, 512, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v296 = Tile<TileType::Mat, int8_t, 512, 256, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v43, v33);

        uint64_t v297 = (uint64_t) v23;
        TASSIGN(v296, v297);

        int64_t v298 = (int64_t) ((uint64_t) v287 + (uint64_t) v284);

        int64_t v299 = v298 < v39 ? v39 : v298;

        __gm__ int8_t* v300 = PTOAS__GLOBAL_TENSOR_DATA(v78);

        const int64_t v301 = 0;

        const int64_t v302 = 256;

        pto::Shape<1, 1, 1, 512, 256> v303 = pto::Shape<1, 1, 1, 512, 256>();

        pto::Stride<131072, 131072, 131072, 256, 1> v304 = pto::Stride<131072, 131072, 131072, 256, 1>();

        GlobalTensor<int8_t, pto::Shape<1, 8, 32, 16, 32>, pto::Stride<131072, 16384, 512, 32, 1>, pto::Layout::NZ> v305(v300 + (v301 + expert_w2_offset(v299, v302, expert_stride)), pto::Shape<1, 8, 32, 16, 32>(), pto::Stride<131072, 16384, 512, 32, 1>());
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
        TLOAD(v296, v305);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);

        Tile<TileType::Mat, int8_t, 256, 512, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v306 = Tile<TileType::Mat, int8_t, 256, 512, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v33, v43);

        uint64_t v307 = (uint64_t) v21;
        TASSIGN(v306, v307);

        Tile<TileType::Acc, int32_t, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Null> v308 = Tile<TileType::Acc, int32_t, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Null>(v34, v43);

        uint64_t v309 = (uint64_t) v19;
        TASSIGN(v308, v309);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        for (int64_t v310 = v39; v310 < v33; v310 += v41) {

          Tile<TileType::Left, int8_t, 16, 64, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v311 = Tile<TileType::Left, int8_t, 16, 64, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v34, v46);

          uint64_t v312 = (uint64_t) v19;
          TASSIGN(v311, v312);
          wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
          pipe_barrier(PIPE_MTE1);
          uint16_t v313 = static_cast<uint16_t>(v39);
          uint16_t v314 = static_cast<uint16_t>(v310);
          TEXTRACT(v311, v278, v313, v314);

          Tile<TileType::Right, int8_t, 64, 512, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v315 = Tile<TileType::Right, int8_t, 64, 512, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v46, v43);

          uint64_t v316 = (uint64_t) v19;
          TASSIGN(v315, v316);
          uint16_t v317 = static_cast<uint16_t>(v310);
          uint16_t v318 = static_cast<uint16_t>(v39);
          TEXTRACT(v315, v306, v317, v318);
          set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

          Tile<TileType::Left, int8_t, 16, 64, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v319 = Tile<TileType::Left, int8_t, 16, 64, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v34, v46);

          uint64_t v320 = (uint64_t) v24;
          TASSIGN(v319, v320);

          int64_t v321 = (int64_t) ((uint64_t) v310 + (uint64_t) v46);
          wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
          uint16_t v322 = static_cast<uint16_t>(v39);
          uint16_t v323 = static_cast<uint16_t>(v321);
          TEXTRACT(v319, v278, v322, v323);

          Tile<TileType::Right, int8_t, 64, 512, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v324 = Tile<TileType::Right, int8_t, 64, 512, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v46, v43);

          uint64_t v325 = (uint64_t) v25;
          TASSIGN(v324, v325);
          uint16_t v326 = static_cast<uint16_t>(v321);
          uint16_t v327 = static_cast<uint16_t>(v39);
          TEXTRACT(v324, v306, v326, v327);
          set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);

          wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
          if (v310 == v39) {
            pipe_barrier(PIPE_M);
            TMATMUL(v308, v311, v315);
          } else {
            pipe_barrier(PIPE_M);
            TMATMUL_ACC(v308, v308, v311, v315);
          };
          set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
          pipe_barrier(PIPE_M);
          wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
          TMATMUL_ACC(v308, v308, v319, v324);
          set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        };
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID2);
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID2);
        TPUSH<TPipe<4, Direction::DIR_BOTH, 32768, 2, 2, false>, Tile<TileType::Acc, int32_t, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Null>, TileSplitAxis::TILE_UP_DOWN>(v79, v308);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);

        Tile<TileType::Mat, int8_t, 256, 512, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v328 = Tile<TileType::Mat, int8_t, 256, 512, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v33, v43);

        uint64_t v329 = (uint64_t) v23;
        TASSIGN(v328, v329);

        Tile<TileType::Acc, int32_t, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Null> v330 = Tile<TileType::Acc, int32_t, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Null>(v34, v43);

        uint64_t v331 = (uint64_t) v20;
        TASSIGN(v330, v331);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        for (int64_t v332 = v39; v332 < v33; v332 += v41) {

          Tile<TileType::Left, int8_t, 16, 64, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v333 = Tile<TileType::Left, int8_t, 16, 64, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v34, v46);

          uint64_t v334 = (uint64_t) v26;
          TASSIGN(v333, v334);
          wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
          uint16_t v335 = static_cast<uint16_t>(v39);
          uint16_t v336 = static_cast<uint16_t>(v332);
          TEXTRACT(v333, v278, v335, v336);

          Tile<TileType::Right, int8_t, 64, 512, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v337 = Tile<TileType::Right, int8_t, 64, 512, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v46, v43);

          uint64_t v338 = (uint64_t) v19;
          TASSIGN(v337, v338);
          pipe_barrier(PIPE_MTE1);
          uint16_t v339 = static_cast<uint16_t>(v332);
          uint16_t v340 = static_cast<uint16_t>(v39);
          TEXTRACT(v337, v328, v339, v340);
          set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

          Tile<TileType::Left, int8_t, 16, 64, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null> v341 = Tile<TileType::Left, int8_t, 16, 64, BLayout::RowMajor, -1, -1, SLayout::RowMajor, 512, PadValue::Null, CompactMode::Null>(v34, v46);

          uint64_t v342 = (uint64_t) v27;
          TASSIGN(v341, v342);

          int64_t v343 = (int64_t) ((uint64_t) v332 + (uint64_t) v46);
          wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
          uint16_t v344 = static_cast<uint16_t>(v39);
          uint16_t v345 = static_cast<uint16_t>(v343);
          TEXTRACT(v341, v278, v344, v345);

          Tile<TileType::Right, int8_t, 64, 512, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null> v346 = Tile<TileType::Right, int8_t, 64, 512, BLayout::RowMajor, -1, -1, SLayout::ColMajor, 512, PadValue::Null, CompactMode::Null>(v46, v43);

          uint64_t v347 = (uint64_t) v25;
          TASSIGN(v346, v347);
          uint16_t v348 = static_cast<uint16_t>(v343);
          uint16_t v349 = static_cast<uint16_t>(v39);
          TEXTRACT(v346, v328, v348, v349);
          set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);

          wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
          if (v332 == v39) {
            pipe_barrier(PIPE_M);
            TMATMUL(v330, v333, v337);
          } else {
            pipe_barrier(PIPE_M);
            TMATMUL_ACC(v330, v330, v333, v337);
          };
          set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
          pipe_barrier(PIPE_M);
          wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
          TMATMUL_ACC(v330, v330, v341, v346);
          set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        };
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID3);
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID3);
        TPUSH<TPipe<4, Direction::DIR_BOTH, 32768, 2, 2, false>, Tile<TileType::Acc, int32_t, 16, 512, BLayout::ColMajor, -1, -1, SLayout::RowMajor, 1024, PadValue::Null, CompactMode::Null>, TileSplitAxis::TILE_UP_DOWN>(v79, v330);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
      };
      wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
      wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
      wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
      TFREE<TPipe<4, Direction::DIR_BOTH, 32768, 2, 2, false>, TileSplitAxis::TILE_UP_DOWN>(v79);
    };
  }
  wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
  wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
  #endif // __DAV_CUBE__

  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}

}

// Tensor address decoding and signals between the mixed kernel stages.

template<class Type>
static __aicore__ inline __gm__ Type* data(__gm__ int64_t* args, int i) {
    auto* t = reinterpret_cast<__gm__ Tensor*>(args[i]);
    return reinterpret_cast<__gm__ Type*>(t->buffer.addr) + t->start_offset;
}
static __aicore__ inline void release_stage(__gm__ int32_t* flag) {
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
    *reinterpret_cast<volatile __gm__ int32_t*>(flag)=1;
    dcci((__gm__ void*)flag,cache_line_t::SINGLE_CACHE_LINE,CACHELINE_OUT);
    dsb(DSB_DDR);
}
static __aicore__ inline void await_stage(__gm__ int32_t* flag) {
    int value;
    do {
        dcci((__gm__ void*)flag,cache_line_t::SINGLE_CACHE_LINE);
        dsb(DSB_DDR);
        value=*reinterpret_cast<volatile __gm__ int32_t*>(flag);
    } while(value != 1);
}
static __aicore__ inline void clear_stage(__gm__ int32_t* flag) {
    *reinterpret_cast<volatile __gm__ int32_t*>(flag)=0;
    dcci((__gm__ void*)flag,cache_line_t::SINGLE_CACHE_LINE,CACHELINE_OUT);
    dsb(DSB_DDR);
}

// FID 230 mixed launch Cube schedule.

extern "C" __aicore__ __attribute__((always_inline)) void kernel_entry(__gm__ int64_t* args) {
    set_atomic_none();
    const int block=get_block_idx(args);
    set_ctrl(sbitset0(get_ctrl(),pto::MAD_MODE_BIT));
    auto* x=data<float>(args,0);
    auto* hc_fn=data<float>(args,1);
    auto* hc_scale=data<float>(args,2);
    auto* hc_base=data<float>(args,3);
    auto* gamma=data<bfloat16_t>(args,4);
    auto* gate_w=data<float>(args,5);
    auto* bias=data<float>(args,6);
    auto* ids=data<int64_t>(args,7);
    auto* hash_w=data<int32_t>(args,8);
    auto* w1=data<int8_t>(args,9);
    auto* w3=data<int8_t>(args,10);
    auto* w2=data<int8_t>(args,11);
    const int64_t expert_stride=expert_spacing(w1, w3, w2);
    auto* w1s=data<float>(args,12);
    auto* w3s=data<float>(args,13);
    auto* w2s=data<float>(args,14);
    auto* route_signal=data<int32_t>(args,15);
    auto* win=data<float>(args,16);
    auto* sig=data<int32_t>(args,17);
    auto* dst=data<float>(args,18);
    auto* arena=data<int8_t>(args,19);
    const int32_t axis=static_cast<int32_t>(args[20]);
    const int32_t active=static_cast<int32_t>(args[21]);
    const int32_t route_layer=static_cast<int32_t>(args[22]);
    const int32_t rank=static_cast<int32_t>(args[23]);
    const int32_t route_epoch=static_cast<int32_t>(args[24]);
    const int64_t my_row=static_cast<int64_t>(args[25]);
    auto* route_ctx=reinterpret_cast<__gm__ int64_t*>(args[26]);
    auto* win_ctx=reinterpret_cast<__gm__ int64_t*>(args[27]);
    auto* sig_ctx=reinterpret_cast<__gm__ int64_t*>(args[28]);
    const int64_t lane_exchange=static_cast<int64_t>(args[29]);
    const int32_t expected=static_cast<int32_t>(args[30]);
    const int64_t lane_base=static_cast<int64_t>(args[31]);
    auto* mix=reinterpret_cast<__gm__ float*>(arena+0);
    auto* rms=reinterpret_cast<__gm__ float*>(arena+16384);
    auto* post=reinterpret_cast<__gm__ float*>(arena+18432);
    auto* comb=reinterpret_cast<__gm__ float*>(arena+18944);
    auto* xg=reinterpret_cast<__gm__ float*>(arena+19456);
    auto* inv=reinterpret_cast<__gm__ float*>(arena+281600);
    auto* scale=reinterpret_cast<__gm__ float*>(arena+282112);
    auto* qx=reinterpret_cast<__gm__ int8_t*>(arena+282624);
    auto* logits=reinterpret_cast<__gm__ float*>(arena+307200);
    auto* indices=reinterpret_cast<__gm__ int32_t*>(arena+323584);
    auto* weights=reinterpret_cast<__gm__ float*>(arena+324096);
    auto* recv=reinterpret_cast<__gm__ int8_t*>(arena+324608);
    auto* routes=reinterpret_cast<__gm__ mk1_route::Record*>(arena+2750976);
    auto* order=reinterpret_cast<__gm__ int32_t*>(arena+2749440);
    auto* y=reinterpret_cast<__gm__ bfloat16_t*>(arena+2758656);
    auto* pipe=reinterpret_cast<__gm__ float*>(arena+7608320);
    auto* half_h=reinterpret_cast<__gm__ float*>(arena+10754048);
    auto* tail_pipe=reinterpret_cast<__gm__ float*>(arena+10950656);
    auto* partial=reinterpret_cast<__gm__ float*>(arena+14096384);
    auto* credit=reinterpret_cast<__gm__ int32_t*>(arena+14194688);
    if(block<8) pre::hc_pre_linear_rms_aic(x, hc_fn, mix, rms, 6, 16, block, 8);
    SYNCALL<SyncCoreType::Mix>();
    if (block==0) {
        if(active>0) {
            for (int i=0;i<6;++i) await_stage(credit+32*i);
        }
    }
    SYNCALL<SyncCoreType::AICOnly>();
    if(block<16 && active>0) gate::gate_mm(xg, gate_w, logits, block, 16);
    if (block==20 && active>0) {
        for (int i=0;i<6;++i) {
            auto* word=credit+32*i;
            *reinterpret_cast<volatile __gm__ int32_t*>(word)=0;
            dcci((__gm__ void*)word,cache_line_t::SINGLE_CACHE_LINE,CACHELINE_OUT);
        }
        dsb(DSB_DDR);
    }
    dsb(DSB_DDR);
    SYNCALL<SyncCoreType::AICOnly>();
    if (block==0) release_stage(credit+32*6);
    dsb(DSB_DDR);
    SYNCALL<SyncCoreType::Mix>();
    if (block==0) clear_stage(credit+32*6);
    const bool partner = mk1_route::rows(mk1_route::header(routes+24)) > 0 &&
                         mk1_route::rows(mk1_route::header(routes+36)) == 0;
    expert::exp_routed_balanced_aic(y, routes, recv, w1, w3, w1s, w3s,
          w2, w2s, pipe + block * 32768, block, 24, partner, expert_stride);
    if (partner)
        expert::expert_tail_partner_hard_aic(routes, recv, w1, w3, w1s, w3s,
            half_h, y, w2, w2s, tail_pipe + block * 32768, block, 24, expert_stride);
    dsb(DSB_DDR);
    SYNCALL<SyncCoreType::Mix>();

}
