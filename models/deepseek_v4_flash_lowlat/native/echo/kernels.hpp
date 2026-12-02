// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------

// ECHO roster compaction, score prediction, and attention hints.

#if defined(LOWLAT_UNIT_compact_roster)

#include <cstdint>
#include <pto/pto-inst.hpp>
#include "tensor.h"
#include "intrinsic.h"
using namespace pto;

template <typename T>
static __aicore__ inline __gm__ T* arg(__gm__ int64_t* args,int slot) {
    const auto* t=reinterpret_cast<__gm__ Tensor*>(args[slot]);
    return reinterpret_cast<__gm__ T*>(t->buffer.addr)+t->start_offset;
}

extern "C" __aicore__ __attribute__((always_inline)) void kernel_entry(__gm__ int64_t* args) {
    const auto* route=arg<int32_t>(args,0);
    const auto* tokens=arg<int64_t>(args,1);
    auto* compact=arg<int32_t>(args,2);
    const bool hash=args[3]!=0;
    const int cap=args[4];
    if (cap<1 || cap>10) return;
    if (hash) {
        dcci((__gm__ void*)tokens,cache_line_t::SINGLE_CACHE_LINE);
        dcci((__gm__ void*)(tokens+5),cache_line_t::SINGLE_CACHE_LINE);
    } else {
        for (int row=0;row<6;++row) dcci((__gm__ void*)(route+16*row),cache_line_t::SINGLE_CACHE_LINE);
    }
    dsb(DSB_DDR);
    uint8_t votes[256]={};
    uint8_t used[36];
    int n=0;
    for (int row=0;row<6;++row) {
        int64_t base=row*16;
        if (hash) {
            const int64_t token=tokens[row];
            if (token<0 || token>=129280) continue;
            base=token*6;
        }
        for (int i=0;i<6;++i) {
            const int id=route[base+i];
            if (id<0 || id>=256) continue;
            if (!votes[id]++) used[n++]=id;
        }
    }
    compact[0]=256;
    int completed=1;
    while (completed<cap) {
        int chosen=-1, best=0;
        for (int i=0;i<n;++i) {
            const int expert=used[i], value=votes[expert];
            if (value && (value>best || (value==best && expert<chosen))) {
                chosen=expert;
                best=value;
            }
        }
        if (chosen<0) break;
        compact[completed++]=chosen;
        votes[chosen]=0;
    }
    compact[14]=completed;
    compact[15]=0x4d4f4552;
    dcci((__gm__ void*)compact,cache_line_t::SINGLE_CACHE_LINE,CACHELINE_OUT);
    dsb(DSB_DDR);
}

#endif // LOWLAT_UNIT_compact_roster

#if defined(LOWLAT_UNIT_marked_prefetch_attn_w)

// Kernel Function: prefetch_attn_w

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

static __aicore__ void prefetch_attn_w(__gm__ float* v1, __gm__ bfloat16_t* v2, __gm__ bfloat16_t* v3, __gm__ bfloat16_t* v4, __gm__ int8_t* v5, __gm__ float* v6, __gm__ int8_t* v7) {
  using T = float;

  #if defined(__DAV_VEC__)
  set_mask_norm();
  set_vector_mask(-1, -1);
  const int64_t v8 = 1;
  const int64_t v9 = 4194304;
  const int64_t v10 = 2097152;
  const int64_t v11 = 1048576;
  const int64_t v12 = 1;
  const int64_t v13 = 1;
  const int64_t v14 = 1;
  const int64_t v15 = 1;
  int64_t v16 = v9 * v8;
  int64_t v17 = v15 * v16;
  int64_t v18 = v14 * v17;
  pto::Shape<1, 1, 1, 1, -1> v19 = pto::Shape<1, 1, 1, 1, -1>(v12, v13, v14, v15, v9);
  pto::Stride<-1, -1, -1, -1, -1> v20 = pto::Stride<-1, -1, -1, -1, -1>(v13 * v18, v18, v17, v16, v8);
  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v21 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v19, v20);
  const int64_t v22 = 1;
  const int64_t v23 = 1;
  const int64_t v24 = 1;
  const int64_t v25 = 1;
  int64_t v26 = v10 * v8;
  int64_t v27 = v25 * v26;
  int64_t v28 = v24 * v27;
  pto::Shape<1, 1, 1, 1, -1> v29 = pto::Shape<1, 1, 1, 1, -1>(v22, v23, v24, v25, v10);
  pto::Stride<-1, -1, -1, -1, -1> v30 = pto::Stride<-1, -1, -1, -1, -1>(v23 * v28, v28, v27, v26, v8);
  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v31 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v3, v29, v30);
  const int64_t v32 = 1;
  const int64_t v33 = 1;
  const int64_t v34 = 1;
  const int64_t v35 = 1;
  int64_t v36 = v9 * v8;
  int64_t v37 = v35 * v36;
  int64_t v38 = v34 * v37;
  pto::Shape<1, 1, 1, 1, -1> v39 = pto::Shape<1, 1, 1, 1, -1>(v32, v33, v34, v35, v9);
  pto::Stride<-1, -1, -1, -1, -1> v40 = pto::Stride<-1, -1, -1, -1, -1>(v33 * v38, v38, v37, v36, v8);
  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v41 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v4, v39, v40);
  const int64_t v42 = 1;
  const int64_t v43 = 1;
  const int64_t v44 = 1;
  const int64_t v45 = 1;
  int64_t v46 = v9 * v8;
  int64_t v47 = v45 * v46;
  int64_t v48 = v44 * v47;
  pto::Shape<1, 1, 1, 1, -1> v49 = pto::Shape<1, 1, 1, 1, -1>(v42, v43, v44, v45, v9);
  pto::Stride<-1, -1, -1, -1, -1> v50 = pto::Stride<-1, -1, -1, -1, -1>(v43 * v48, v48, v47, v46, v8);
  GlobalTensor<int8_t, pto::Shape<1, 1, 1, 1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v51 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, 1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v5, v49, v50);
  const int64_t v52 = 1;
  const int64_t v53 = 1;
  const int64_t v54 = 1;
  const int64_t v55 = 1;
  int64_t v56 = v11 * v8;
  int64_t v57 = v55 * v56;
  int64_t v58 = v54 * v57;
  pto::Shape<1, 1, 1, 1, -1> v59 = pto::Shape<1, 1, 1, 1, -1>(v52, v53, v54, v55, v11);
  pto::Stride<-1, -1, -1, -1, -1> v60 = pto::Stride<-1, -1, -1, -1, -1>(v53 * v58, v58, v57, v56, v8);
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v61 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v6, v59, v60);
  __gm__ uint8_t* v62 = reinterpret_cast<__gm__ uint8_t*>(v7);
  pto::PrefetchAsyncContext v63 = pto::PrefetchAsyncContext(v62);
  __gm__ bfloat16_t* v64 = PTOAS__GLOBAL_TENSOR_DATA(v21);
  pto::Shape<1, 1, 1, 1, 4194304> v65 = pto::Shape<1, 1, 1, 1, 4194304>();
  pto::Stride<4194304, 4194304, 4194304, 4194304, 1> v66 = pto::Stride<4194304, 4194304, 4194304, 4194304, 1>();
  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 4194304>, pto::Stride<4194304, 4194304, 4194304, 4194304, 1>, pto::Layout::ND> v67 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 4194304>, pto::Stride<4194304, 4194304, 4194304, 4194304, 1>, pto::Layout::ND>(v64, v65, v66);
  pto::comm::AsyncEvent v68 = TPREFETCH_ASYNC(v67, v63);
  __gm__ bfloat16_t* v69 = PTOAS__GLOBAL_TENSOR_DATA(v31);
  pto::Shape<1, 1, 1, 1, 2097152> v70 = pto::Shape<1, 1, 1, 1, 2097152>();
  pto::Stride<2097152, 2097152, 2097152, 2097152, 1> v71 = pto::Stride<2097152, 2097152, 2097152, 2097152, 1>();
  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 2097152>, pto::Stride<2097152, 2097152, 2097152, 2097152, 1>, pto::Layout::ND> v72 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 2097152>, pto::Stride<2097152, 2097152, 2097152, 2097152, 1>, pto::Layout::ND>(v69, v70, v71);
  pto::comm::AsyncEvent v73 = TPREFETCH_ASYNC(v72, v63);
  __gm__ bfloat16_t* v74 = PTOAS__GLOBAL_TENSOR_DATA(v41);
  pto::Shape<1, 1, 1, 1, 4194304> v75 = pto::Shape<1, 1, 1, 1, 4194304>();
  pto::Stride<4194304, 4194304, 4194304, 4194304, 1> v76 = pto::Stride<4194304, 4194304, 4194304, 4194304, 1>();
  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 4194304>, pto::Stride<4194304, 4194304, 4194304, 4194304, 1>, pto::Layout::ND> v77 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 4194304>, pto::Stride<4194304, 4194304, 4194304, 4194304, 1>, pto::Layout::ND>(v74, v75, v76);
  pto::comm::AsyncEvent v78 = TPREFETCH_ASYNC(v77, v63);
  __gm__ int8_t* v79 = PTOAS__GLOBAL_TENSOR_DATA(v51);
  pto::Shape<1, 1, 1, 1, 4194304> v80 = pto::Shape<1, 1, 1, 1, 4194304>();
  pto::Stride<4194304, 4194304, 4194304, 4194304, 1> v81 = pto::Stride<4194304, 4194304, 4194304, 4194304, 1>();
  GlobalTensor<int8_t, pto::Shape<1, 1, 1, 1, 4194304>, pto::Stride<4194304, 4194304, 4194304, 4194304, 1>, pto::Layout::ND> v82 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, 1, 4194304>, pto::Stride<4194304, 4194304, 4194304, 4194304, 1>, pto::Layout::ND>(v79, v80, v81);
  pto::comm::AsyncEvent v83 = TPREFETCH_ASYNC(v82, v63);
  __gm__ float* v84 = PTOAS__GLOBAL_TENSOR_DATA(v61);
  pto::Shape<1, 1, 1, 1, 1048576> v85 = pto::Shape<1, 1, 1, 1, 1048576>();
  pto::Stride<1048576, 1048576, 1048576, 1048576, 1> v86 = pto::Stride<1048576, 1048576, 1048576, 1048576, 1>();
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 1048576>, pto::Stride<1048576, 1048576, 1048576, 1048576, 1>, pto::Layout::ND> v87 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 1048576>, pto::Stride<1048576, 1048576, 1048576, 1048576, 1>, pto::Layout::ND>(v84, v85, v86);
  pto::comm::AsyncEvent v88 = TPREFETCH_ASYNC(v87, v63);
  #endif // __DAV_VEC__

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

    // Unpack tensor: x_hc_inline36083__ssa_v0
    __gm__ Tensor* x_hc_inline36083__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[0]);
    __gm__ float* x_hc_inline36083__ssa_v0 = reinterpret_cast<__gm__ float*>(x_hc_inline36083__ssa_v0_tensor->buffer.addr) + x_hc_inline36083__ssa_v0_tensor->start_offset;

    // Unpack tensor: wq_a_flat_inline36688__ssa_v0
    __gm__ Tensor* wq_a_flat_inline36688__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[1]);
    __gm__ bfloat16_t* wq_a_flat_inline36688__ssa_v0 = reinterpret_cast<__gm__ bfloat16_t*>(wq_a_flat_inline36688__ssa_v0_tensor->buffer.addr) + wq_a_flat_inline36688__ssa_v0_tensor->start_offset;

    // Unpack tensor: wkv_flat_inline36689__ssa_v0
    __gm__ Tensor* wkv_flat_inline36689__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[2]);
    __gm__ bfloat16_t* wkv_flat_inline36689__ssa_v0 = reinterpret_cast<__gm__ bfloat16_t*>(wkv_flat_inline36689__ssa_v0_tensor->buffer.addr) + wkv_flat_inline36689__ssa_v0_tensor->start_offset;

    // Unpack tensor: wo_a_flat_inline36690__ssa_v0
    __gm__ Tensor* wo_a_flat_inline36690__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[3]);
    __gm__ bfloat16_t* wo_a_flat_inline36690__ssa_v0 = reinterpret_cast<__gm__ bfloat16_t*>(wo_a_flat_inline36690__ssa_v0_tensor->buffer.addr) + wo_a_flat_inline36690__ssa_v0_tensor->start_offset;

    // Unpack tensor: wo_b_flat_inline36691__ssa_v0
    __gm__ Tensor* wo_b_flat_inline36691__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[4]);
    __gm__ int8_t* wo_b_flat_inline36691__ssa_v0 = reinterpret_cast<__gm__ int8_t*>(wo_b_flat_inline36691__ssa_v0_tensor->buffer.addr) + wo_b_flat_inline36691__ssa_v0_tensor->start_offset;

    // Unpack tensor: gate_w_flat_inline36692__ssa_v0
    __gm__ Tensor* gate_w_flat_inline36692__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[5]);
    __gm__ float* gate_w_flat_inline36692__ssa_v0 = reinterpret_cast<__gm__ float*>(gate_w_flat_inline36692__ssa_v0_tensor->buffer.addr) + gate_w_flat_inline36692__ssa_v0_tensor->start_offset;

    __gm__ int8_t* __pypto_sdma_workspace = reinterpret_cast<__gm__ int8_t*>(get_dma_workspace(args, DMA_WORKSPACE_SDMA));

    // Forward to ptoas-generated function
    prefetch_attn_w(x_hc_inline36083__ssa_v0, wq_a_flat_inline36688__ssa_v0, wkv_flat_inline36689__ssa_v0, wo_a_flat_inline36690__ssa_v0, wo_b_flat_inline36691__ssa_v0, gate_w_flat_inline36692__ssa_v0, __pypto_sdma_workspace);
    const auto* flag=reinterpret_cast<__gm__ Tensor*>(args[6]);
    auto* row=reinterpret_cast<__gm__ int32_t*>(flag->buffer.addr)+flag->start_offset;
    row[15]=0x4154544e;
    dcci((__gm__ void*)row,cache_line_t::SINGLE_CACHE_LINE,CACHELINE_OUT);
    dsb(DSB_DDR);
}

#endif // LOWLAT_UNIT_marked_prefetch_attn_w

#if defined(LOWLAT_UNIT_marked_prefetch_attn_w_1)

// Kernel Function: prefetch_attn_w_1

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

static __aicore__ void prefetch_attn_w_1(__gm__ float* v1, __gm__ bfloat16_t* v2, __gm__ bfloat16_t* v3, __gm__ bfloat16_t* v4, __gm__ bfloat16_t* v5, __gm__ int8_t* v6, __gm__ bfloat16_t* v7, __gm__ bfloat16_t* v8, __gm__ bfloat16_t* v9, __gm__ bfloat16_t* v10, __gm__ int8_t* v11, __gm__ float* v12, __gm__ int8_t* v13) {
  using T = float;

  #if defined(__DAV_VEC__)
  set_mask_norm();
  set_vector_mask(-1, -1);
  const int64_t v14 = 1;
  const int64_t v15 = 4194304;
  const int64_t v16 = 2097152;
  const int64_t v17 = 8388608;
  const int64_t v18 = 262144;
  const int64_t v19 = 1048576;
  const int64_t v20 = 1;
  const int64_t v21 = 1;
  const int64_t v22 = 1;
  const int64_t v23 = 1;
  int64_t v24 = v15 * v14;
  int64_t v25 = v23 * v24;
  int64_t v26 = v22 * v25;
  pto::Shape<1, 1, 1, 1, -1> v27 = pto::Shape<1, 1, 1, 1, -1>(v20, v21, v22, v23, v15);
  pto::Stride<-1, -1, -1, -1, -1> v28 = pto::Stride<-1, -1, -1, -1, -1>(v21 * v26, v26, v25, v24, v14);
  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v29 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v27, v28);
  const int64_t v30 = 1;
  const int64_t v31 = 1;
  const int64_t v32 = 1;
  const int64_t v33 = 1;
  int64_t v34 = v16 * v14;
  int64_t v35 = v33 * v34;
  int64_t v36 = v32 * v35;
  pto::Shape<1, 1, 1, 1, -1> v37 = pto::Shape<1, 1, 1, 1, -1>(v30, v31, v32, v33, v16);
  pto::Stride<-1, -1, -1, -1, -1> v38 = pto::Stride<-1, -1, -1, -1, -1>(v31 * v36, v36, v35, v34, v14);
  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v39 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v3, v37, v38);
  const int64_t v40 = 1;
  const int64_t v41 = 1;
  const int64_t v42 = 1;
  const int64_t v43 = 1;
  int64_t v44 = v15 * v14;
  int64_t v45 = v43 * v44;
  int64_t v46 = v42 * v45;
  pto::Shape<1, 1, 1, 1, -1> v47 = pto::Shape<1, 1, 1, 1, -1>(v40, v41, v42, v43, v15);
  pto::Stride<-1, -1, -1, -1, -1> v48 = pto::Stride<-1, -1, -1, -1, -1>(v41 * v46, v46, v45, v44, v14);
  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v49 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v4, v47, v48);
  const int64_t v50 = 1;
  const int64_t v51 = 1;
  const int64_t v52 = 1;
  const int64_t v53 = 1;
  int64_t v54 = v15 * v14;
  int64_t v55 = v53 * v54;
  int64_t v56 = v52 * v55;
  pto::Shape<1, 1, 1, 1, -1> v57 = pto::Shape<1, 1, 1, 1, -1>(v50, v51, v52, v53, v15);
  pto::Stride<-1, -1, -1, -1, -1> v58 = pto::Stride<-1, -1, -1, -1, -1>(v51 * v56, v56, v55, v54, v14);
  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v59 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v5, v57, v58);
  const int64_t v60 = 1;
  const int64_t v61 = 1;
  const int64_t v62 = 1;
  const int64_t v63 = 1;
  int64_t v64 = v17 * v14;
  int64_t v65 = v63 * v64;
  int64_t v66 = v62 * v65;
  pto::Shape<1, 1, 1, 1, -1> v67 = pto::Shape<1, 1, 1, 1, -1>(v60, v61, v62, v63, v17);
  pto::Stride<-1, -1, -1, -1, -1> v68 = pto::Stride<-1, -1, -1, -1, -1>(v61 * v66, v66, v65, v64, v14);
  GlobalTensor<int8_t, pto::Shape<1, 1, 1, 1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v69 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, 1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v6, v67, v68);
  const int64_t v70 = 1;
  const int64_t v71 = 1;
  const int64_t v72 = 1;
  const int64_t v73 = 1;
  int64_t v74 = v18 * v14;
  int64_t v75 = v73 * v74;
  int64_t v76 = v72 * v75;
  pto::Shape<1, 1, 1, 1, -1> v77 = pto::Shape<1, 1, 1, 1, -1>(v70, v71, v72, v73, v18);
  pto::Stride<-1, -1, -1, -1, -1> v78 = pto::Stride<-1, -1, -1, -1, -1>(v71 * v76, v76, v75, v74, v14);
  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v79 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v7, v77, v78);
  const int64_t v80 = 1;
  const int64_t v81 = 1;
  const int64_t v82 = 1;
  const int64_t v83 = 1;
  int64_t v84 = v19 * v14;
  int64_t v85 = v83 * v84;
  int64_t v86 = v82 * v85;
  pto::Shape<1, 1, 1, 1, -1> v87 = pto::Shape<1, 1, 1, 1, -1>(v80, v81, v82, v83, v19);
  pto::Stride<-1, -1, -1, -1, -1> v88 = pto::Stride<-1, -1, -1, -1, -1>(v81 * v86, v86, v85, v84, v14);
  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v89 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v8, v87, v88);
  const int64_t v90 = 1;
  const int64_t v91 = 1;
  const int64_t v92 = 1;
  const int64_t v93 = 1;
  int64_t v94 = v19 * v14;
  int64_t v95 = v93 * v94;
  int64_t v96 = v92 * v95;
  pto::Shape<1, 1, 1, 1, -1> v97 = pto::Shape<1, 1, 1, 1, -1>(v90, v91, v92, v93, v19);
  pto::Stride<-1, -1, -1, -1, -1> v98 = pto::Stride<-1, -1, -1, -1, -1>(v91 * v96, v96, v95, v94, v14);
  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v99 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v9, v97, v98);
  const int64_t v100 = 1;
  const int64_t v101 = 1;
  const int64_t v102 = 1;
  const int64_t v103 = 1;
  int64_t v104 = v15 * v14;
  int64_t v105 = v103 * v104;
  int64_t v106 = v102 * v105;
  pto::Shape<1, 1, 1, 1, -1> v107 = pto::Shape<1, 1, 1, 1, -1>(v100, v101, v102, v103, v15);
  pto::Stride<-1, -1, -1, -1, -1> v108 = pto::Stride<-1, -1, -1, -1, -1>(v101 * v106, v106, v105, v104, v14);
  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v109 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v10, v107, v108);
  const int64_t v110 = 1;
  const int64_t v111 = 1;
  const int64_t v112 = 1;
  const int64_t v113 = 1;
  int64_t v114 = v15 * v14;
  int64_t v115 = v113 * v114;
  int64_t v116 = v112 * v115;
  pto::Shape<1, 1, 1, 1, -1> v117 = pto::Shape<1, 1, 1, 1, -1>(v110, v111, v112, v113, v15);
  pto::Stride<-1, -1, -1, -1, -1> v118 = pto::Stride<-1, -1, -1, -1, -1>(v111 * v116, v116, v115, v114, v14);
  GlobalTensor<int8_t, pto::Shape<1, 1, 1, 1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v119 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, 1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v11, v117, v118);
  const int64_t v120 = 1;
  const int64_t v121 = 1;
  const int64_t v122 = 1;
  const int64_t v123 = 1;
  int64_t v124 = v19 * v14;
  int64_t v125 = v123 * v124;
  int64_t v126 = v122 * v125;
  pto::Shape<1, 1, 1, 1, -1> v127 = pto::Shape<1, 1, 1, 1, -1>(v120, v121, v122, v123, v19);
  pto::Stride<-1, -1, -1, -1, -1> v128 = pto::Stride<-1, -1, -1, -1, -1>(v121 * v126, v126, v125, v124, v14);
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v129 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v12, v127, v128);
  __gm__ uint8_t* v130 = reinterpret_cast<__gm__ uint8_t*>(v13);
  pto::PrefetchAsyncContext v131 = pto::PrefetchAsyncContext(v130);
  __gm__ bfloat16_t* v132 = PTOAS__GLOBAL_TENSOR_DATA(v29);
  pto::Shape<1, 1, 1, 1, 4194304> v133 = pto::Shape<1, 1, 1, 1, 4194304>();
  pto::Stride<4194304, 4194304, 4194304, 4194304, 1> v134 = pto::Stride<4194304, 4194304, 4194304, 4194304, 1>();
  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 4194304>, pto::Stride<4194304, 4194304, 4194304, 4194304, 1>, pto::Layout::ND> v135 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 4194304>, pto::Stride<4194304, 4194304, 4194304, 4194304, 1>, pto::Layout::ND>(v132, v133, v134);
  pto::comm::AsyncEvent v136 = TPREFETCH_ASYNC(v135, v131);
  __gm__ bfloat16_t* v137 = PTOAS__GLOBAL_TENSOR_DATA(v39);
  pto::Shape<1, 1, 1, 1, 2097152> v138 = pto::Shape<1, 1, 1, 1, 2097152>();
  pto::Stride<2097152, 2097152, 2097152, 2097152, 1> v139 = pto::Stride<2097152, 2097152, 2097152, 2097152, 1>();
  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 2097152>, pto::Stride<2097152, 2097152, 2097152, 2097152, 1>, pto::Layout::ND> v140 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 2097152>, pto::Stride<2097152, 2097152, 2097152, 2097152, 1>, pto::Layout::ND>(v137, v138, v139);
  pto::comm::AsyncEvent v141 = TPREFETCH_ASYNC(v140, v131);
  __gm__ bfloat16_t* v142 = PTOAS__GLOBAL_TENSOR_DATA(v49);
  pto::Shape<1, 1, 1, 1, 4194304> v143 = pto::Shape<1, 1, 1, 1, 4194304>();
  pto::Stride<4194304, 4194304, 4194304, 4194304, 1> v144 = pto::Stride<4194304, 4194304, 4194304, 4194304, 1>();
  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 4194304>, pto::Stride<4194304, 4194304, 4194304, 4194304, 1>, pto::Layout::ND> v145 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 4194304>, pto::Stride<4194304, 4194304, 4194304, 4194304, 1>, pto::Layout::ND>(v142, v143, v144);
  pto::comm::AsyncEvent v146 = TPREFETCH_ASYNC(v145, v131);
  __gm__ bfloat16_t* v147 = PTOAS__GLOBAL_TENSOR_DATA(v59);
  pto::Shape<1, 1, 1, 1, 4194304> v148 = pto::Shape<1, 1, 1, 1, 4194304>();
  pto::Stride<4194304, 4194304, 4194304, 4194304, 1> v149 = pto::Stride<4194304, 4194304, 4194304, 4194304, 1>();
  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 4194304>, pto::Stride<4194304, 4194304, 4194304, 4194304, 1>, pto::Layout::ND> v150 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 4194304>, pto::Stride<4194304, 4194304, 4194304, 4194304, 1>, pto::Layout::ND>(v147, v148, v149);
  pto::comm::AsyncEvent v151 = TPREFETCH_ASYNC(v150, v131);
  __gm__ int8_t* v152 = PTOAS__GLOBAL_TENSOR_DATA(v69);
  pto::Shape<1, 1, 1, 1, 8388608> v153 = pto::Shape<1, 1, 1, 1, 8388608>();
  pto::Stride<8388608, 8388608, 8388608, 8388608, 1> v154 = pto::Stride<8388608, 8388608, 8388608, 8388608, 1>();
  GlobalTensor<int8_t, pto::Shape<1, 1, 1, 1, 8388608>, pto::Stride<8388608, 8388608, 8388608, 8388608, 1>, pto::Layout::ND> v155 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, 1, 8388608>, pto::Stride<8388608, 8388608, 8388608, 8388608, 1>, pto::Layout::ND>(v152, v153, v154);
  pto::comm::AsyncEvent v156 = TPREFETCH_ASYNC(v155, v131);
  __gm__ bfloat16_t* v157 = PTOAS__GLOBAL_TENSOR_DATA(v79);
  pto::Shape<1, 1, 1, 1, 262144> v158 = pto::Shape<1, 1, 1, 1, 262144>();
  pto::Stride<262144, 262144, 262144, 262144, 1> v159 = pto::Stride<262144, 262144, 262144, 262144, 1>();
  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 262144>, pto::Stride<262144, 262144, 262144, 262144, 1>, pto::Layout::ND> v160 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 262144>, pto::Stride<262144, 262144, 262144, 262144, 1>, pto::Layout::ND>(v157, v158, v159);
  pto::comm::AsyncEvent v161 = TPREFETCH_ASYNC(v160, v131);
  __gm__ bfloat16_t* v162 = PTOAS__GLOBAL_TENSOR_DATA(v89);
  pto::Shape<1, 1, 1, 1, 1048576> v163 = pto::Shape<1, 1, 1, 1, 1048576>();
  pto::Stride<1048576, 1048576, 1048576, 1048576, 1> v164 = pto::Stride<1048576, 1048576, 1048576, 1048576, 1>();
  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 1048576>, pto::Stride<1048576, 1048576, 1048576, 1048576, 1>, pto::Layout::ND> v165 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 1048576>, pto::Stride<1048576, 1048576, 1048576, 1048576, 1>, pto::Layout::ND>(v162, v163, v164);
  pto::comm::AsyncEvent v166 = TPREFETCH_ASYNC(v165, v131);
  __gm__ bfloat16_t* v167 = PTOAS__GLOBAL_TENSOR_DATA(v99);
  pto::Shape<1, 1, 1, 1, 1048576> v168 = pto::Shape<1, 1, 1, 1, 1048576>();
  pto::Stride<1048576, 1048576, 1048576, 1048576, 1> v169 = pto::Stride<1048576, 1048576, 1048576, 1048576, 1>();
  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 1048576>, pto::Stride<1048576, 1048576, 1048576, 1048576, 1>, pto::Layout::ND> v170 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 1048576>, pto::Stride<1048576, 1048576, 1048576, 1048576, 1>, pto::Layout::ND>(v167, v168, v169);
  pto::comm::AsyncEvent v171 = TPREFETCH_ASYNC(v170, v131);
  __gm__ bfloat16_t* v172 = PTOAS__GLOBAL_TENSOR_DATA(v109);
  pto::Shape<1, 1, 1, 1, 4194304> v173 = pto::Shape<1, 1, 1, 1, 4194304>();
  pto::Stride<4194304, 4194304, 4194304, 4194304, 1> v174 = pto::Stride<4194304, 4194304, 4194304, 4194304, 1>();
  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 4194304>, pto::Stride<4194304, 4194304, 4194304, 4194304, 1>, pto::Layout::ND> v175 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 4194304>, pto::Stride<4194304, 4194304, 4194304, 4194304, 1>, pto::Layout::ND>(v172, v173, v174);
  pto::comm::AsyncEvent v176 = TPREFETCH_ASYNC(v175, v131);
  __gm__ int8_t* v177 = PTOAS__GLOBAL_TENSOR_DATA(v119);
  pto::Shape<1, 1, 1, 1, 4194304> v178 = pto::Shape<1, 1, 1, 1, 4194304>();
  pto::Stride<4194304, 4194304, 4194304, 4194304, 1> v179 = pto::Stride<4194304, 4194304, 4194304, 4194304, 1>();
  GlobalTensor<int8_t, pto::Shape<1, 1, 1, 1, 4194304>, pto::Stride<4194304, 4194304, 4194304, 4194304, 1>, pto::Layout::ND> v180 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, 1, 4194304>, pto::Stride<4194304, 4194304, 4194304, 4194304, 1>, pto::Layout::ND>(v177, v178, v179);
  pto::comm::AsyncEvent v181 = TPREFETCH_ASYNC(v180, v131);
  __gm__ float* v182 = PTOAS__GLOBAL_TENSOR_DATA(v129);
  pto::Shape<1, 1, 1, 1, 1048576> v183 = pto::Shape<1, 1, 1, 1, 1048576>();
  pto::Stride<1048576, 1048576, 1048576, 1048576, 1> v184 = pto::Stride<1048576, 1048576, 1048576, 1048576, 1>();
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 1048576>, pto::Stride<1048576, 1048576, 1048576, 1048576, 1>, pto::Layout::ND> v185 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 1048576>, pto::Stride<1048576, 1048576, 1048576, 1048576, 1>, pto::Layout::ND>(v182, v183, v184);
  pto::comm::AsyncEvent v186 = TPREFETCH_ASYNC(v185, v131);
  #endif // __DAV_VEC__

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

    // Unpack tensor: hidden_inline36279__ssa_v0
    __gm__ Tensor* hidden_inline36279__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[0]);
    __gm__ float* hidden_inline36279__ssa_v0 = reinterpret_cast<__gm__ float*>(hidden_inline36279__ssa_v0_tensor->buffer.addr) + hidden_inline36279__ssa_v0_tensor->start_offset;

    // Unpack tensor: wq_a_flat_inline39100__ssa_v0
    __gm__ Tensor* wq_a_flat_inline39100__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[1]);
    __gm__ bfloat16_t* wq_a_flat_inline39100__ssa_v0 = reinterpret_cast<__gm__ bfloat16_t*>(wq_a_flat_inline39100__ssa_v0_tensor->buffer.addr) + wq_a_flat_inline39100__ssa_v0_tensor->start_offset;

    // Unpack tensor: wkv_flat_inline39101__ssa_v0
    __gm__ Tensor* wkv_flat_inline39101__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[2]);
    __gm__ bfloat16_t* wkv_flat_inline39101__ssa_v0 = reinterpret_cast<__gm__ bfloat16_t*>(wkv_flat_inline39101__ssa_v0_tensor->buffer.addr) + wkv_flat_inline39101__ssa_v0_tensor->start_offset;

    // Unpack tensor: cmp_wkv_flat_inline39102__ssa_v0
    __gm__ Tensor* cmp_wkv_flat_inline39102__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[3]);
    __gm__ bfloat16_t* cmp_wkv_flat_inline39102__ssa_v0 = reinterpret_cast<__gm__ bfloat16_t*>(cmp_wkv_flat_inline39102__ssa_v0_tensor->buffer.addr) + cmp_wkv_flat_inline39102__ssa_v0_tensor->start_offset;

    // Unpack tensor: cmp_wgate_flat_inline39103__ssa_v0
    __gm__ Tensor* cmp_wgate_flat_inline39103__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[4]);
    __gm__ bfloat16_t* cmp_wgate_flat_inline39103__ssa_v0 = reinterpret_cast<__gm__ bfloat16_t*>(cmp_wgate_flat_inline39103__ssa_v0_tensor->buffer.addr) + cmp_wgate_flat_inline39103__ssa_v0_tensor->start_offset;

    // Unpack tensor: idx_wq_b_flat_inline39104__ssa_v0
    __gm__ Tensor* idx_wq_b_flat_inline39104__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[5]);
    __gm__ int8_t* idx_wq_b_flat_inline39104__ssa_v0 = reinterpret_cast<__gm__ int8_t*>(idx_wq_b_flat_inline39104__ssa_v0_tensor->buffer.addr) + idx_wq_b_flat_inline39104__ssa_v0_tensor->start_offset;

    // Unpack tensor: weights_proj_flat_inline39105__ssa_v0
    __gm__ Tensor* weights_proj_flat_inline39105__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[6]);
    __gm__ bfloat16_t* weights_proj_flat_inline39105__ssa_v0 = reinterpret_cast<__gm__ bfloat16_t*>(weights_proj_flat_inline39105__ssa_v0_tensor->buffer.addr) + weights_proj_flat_inline39105__ssa_v0_tensor->start_offset;

    // Unpack tensor: inner_wkv_flat_inline39106__ssa_v0
    __gm__ Tensor* inner_wkv_flat_inline39106__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[7]);
    __gm__ bfloat16_t* inner_wkv_flat_inline39106__ssa_v0 = reinterpret_cast<__gm__ bfloat16_t*>(inner_wkv_flat_inline39106__ssa_v0_tensor->buffer.addr) + inner_wkv_flat_inline39106__ssa_v0_tensor->start_offset;

    // Unpack tensor: inner_wgate_flat_inline39107__ssa_v0
    __gm__ Tensor* inner_wgate_flat_inline39107__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[8]);
    __gm__ bfloat16_t* inner_wgate_flat_inline39107__ssa_v0 = reinterpret_cast<__gm__ bfloat16_t*>(inner_wgate_flat_inline39107__ssa_v0_tensor->buffer.addr) + inner_wgate_flat_inline39107__ssa_v0_tensor->start_offset;

    // Unpack tensor: wo_a_flat_inline39108__ssa_v0
    __gm__ Tensor* wo_a_flat_inline39108__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[9]);
    __gm__ bfloat16_t* wo_a_flat_inline39108__ssa_v0 = reinterpret_cast<__gm__ bfloat16_t*>(wo_a_flat_inline39108__ssa_v0_tensor->buffer.addr) + wo_a_flat_inline39108__ssa_v0_tensor->start_offset;

    // Unpack tensor: wo_b_flat_inline39109__ssa_v0
    __gm__ Tensor* wo_b_flat_inline39109__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[10]);
    __gm__ int8_t* wo_b_flat_inline39109__ssa_v0 = reinterpret_cast<__gm__ int8_t*>(wo_b_flat_inline39109__ssa_v0_tensor->buffer.addr) + wo_b_flat_inline39109__ssa_v0_tensor->start_offset;

    // Unpack tensor: gate_w_flat_inline39110__ssa_v0
    __gm__ Tensor* gate_w_flat_inline39110__ssa_v0_tensor = reinterpret_cast<__gm__ Tensor*>(args[11]);
    __gm__ float* gate_w_flat_inline39110__ssa_v0 = reinterpret_cast<__gm__ float*>(gate_w_flat_inline39110__ssa_v0_tensor->buffer.addr) + gate_w_flat_inline39110__ssa_v0_tensor->start_offset;

    __gm__ int8_t* __pypto_sdma_workspace = reinterpret_cast<__gm__ int8_t*>(get_dma_workspace(args, DMA_WORKSPACE_SDMA));

    // Forward to ptoas-generated function
    prefetch_attn_w_1(hidden_inline36279__ssa_v0, wq_a_flat_inline39100__ssa_v0, wkv_flat_inline39101__ssa_v0, cmp_wkv_flat_inline39102__ssa_v0, cmp_wgate_flat_inline39103__ssa_v0, idx_wq_b_flat_inline39104__ssa_v0, weights_proj_flat_inline39105__ssa_v0, inner_wkv_flat_inline39106__ssa_v0, inner_wgate_flat_inline39107__ssa_v0, wo_a_flat_inline39108__ssa_v0, wo_b_flat_inline39109__ssa_v0, gate_w_flat_inline39110__ssa_v0, __pypto_sdma_workspace);
    const auto* flag=reinterpret_cast<__gm__ Tensor*>(args[12]);
    auto* row=reinterpret_cast<__gm__ int32_t*>(flag->buffer.addr)+flag->start_offset;
    row[15]=0x4154544e;
    dcci((__gm__ void*)row,cache_line_t::SINGLE_CACHE_LINE,CACHELINE_OUT);
    dsb(DSB_DDR);
}

#endif // LOWLAT_UNIT_marked_prefetch_attn_w_1

#if defined(LOWLAT_UNIT_packed_spec_norm)

// Kernel Function: moe_exchange_hc_fused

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
// Ordered reduce-scatter and 6 KB BF16 exact allgather + batched HC update over promoted peer windows.
namespace norm {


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

static __aicore__ void hc_mix_ffn_norm(__gm__ float* v1, __gm__ float* v2, __gm__ float* v3, __gm__ float* v4, __gm__ float* v5, __gm__ bfloat16_t* v6, __gm__ float* v7, __gm__ float* v8, __gm__ float* v9, __gm__ int8_t* v10, int64_t v11, int64_t v12, int32_t v13, int32_t v14) {
  using T = float;

  #if defined(__DAV_VEC__)
  set_mask_norm();
  set_vector_mask(-1, -1);
  const int64_t v15 = 16416;
  const int64_t v16 = 32;
  const int64_t v17 = 32800;
  const int64_t v18 = 0;
  const int64_t v19 = 49184;
  const int64_t v20 = 32;
  const int64_t v21 = 1;
  const int64_t v22 = 8;
  const int64_t v23 = 3;
  const int64_t v24 = 24;
  const int64_t v25 = 6;
  const int64_t v26 = 16384;
  const int64_t v27 = 4096;
  const int64_t v28 = 16;
  const int64_t v29 = 0;
  const float v30 = 0.0f;
  const float v31 = 6.10351563E-5f;
  const float v32 = 9.99999997E-7f;
  const float v33 = 1.0f;
  const int64_t v34 = 2;
  const int64_t v35 = 512;
  const float v36 = 2.44140625E-4f;
  const float v37 = 9.99999974E-5f;
  const float v38 = 127.0f;
  const float v39 = 0.00787401571f;
  int64_t v40 = (int64_t) ((uint64_t) v12 * (uint64_t) v22);
  const int64_t v41 = 1;
  const int64_t v42 = 1;
  const int64_t v43 = 1;
  int64_t v44 = v40 * v20;
  int64_t v45 = v43 * v44;
  pto::Shape<1, 1, 1, -1, -1> v46 = pto::Shape<1, 1, 1, -1, -1>(v41, v42, v43, v40, v20);
  pto::Stride<-1, -1, -1, -1, -1> v47 = pto::Stride<-1, -1, -1, -1, -1>(v42 * v45, v45, v44, v20, v21);
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v48 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v1, v46, v47);
  const int64_t v49 = 1;
  const int64_t v50 = 0;
  int64_t v51 = v12 / v22;
  bool v52 = v12 < v50;
  bool v53 = v22 < v50;
  bool v54 = v52 == v53;
  int64_t v55 = v12 % v22 != v50 && v52 != v53 ? v51 - v49 : v51;
  int64_t v56 = (int64_t) ((uint64_t) v55 * (uint64_t) v20);
  const int64_t v57 = 1;
  const int64_t v58 = 1;
  const int64_t v59 = 1;
  int64_t v60 = v56 * v22;
  int64_t v61 = v59 * v60;
  pto::Shape<1, 1, 1, -1, -1> v62 = pto::Shape<1, 1, 1, -1, -1>(v57, v58, v59, v56, v22);
  pto::Stride<-1, -1, -1, -1, -1> v63 = pto::Stride<-1, -1, -1, -1, -1>(v58 * v61, v61, v60, v22, v21);
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v64 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v2, v62, v63);
  const int64_t v65 = 1;
  const int64_t v66 = 1;
  const int64_t v67 = 1;
  const int64_t v68 = 1;
  int64_t v69 = v24 * v21;
  int64_t v70 = v68 * v69;
  int64_t v71 = v67 * v70;
  pto::Shape<1, 1, 1, 1, -1> v72 = pto::Shape<1, 1, 1, 1, -1>(v65, v66, v67, v68, v24);
  pto::Stride<-1, -1, -1, -1, -1> v73 = pto::Stride<-1, -1, -1, -1, -1>(v66 * v71, v71, v70, v69, v21);
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v74 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v4, v72, v73);
  const int64_t v75 = 1;
  const int64_t v76 = 1;
  const int64_t v77 = 1;
  int64_t v78 = v25 * v26;
  int64_t v79 = v77 * v78;
  pto::Shape<1, 1, 1, -1, -1> v80 = pto::Shape<1, 1, 1, -1, -1>(v75, v76, v77, v25, v26);
  pto::Stride<-1, -1, -1, -1, -1> v81 = pto::Stride<-1, -1, -1, -1, -1>(v76 * v79, v79, v78, v26, v21);
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v82 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v5, v80, v81);
  const int64_t v83 = 1;
  const int64_t v84 = 1;
  const int64_t v85 = 1;
  int64_t v86 = v21 * v27;
  int64_t v87 = v85 * v86;
  pto::Shape<1, 1, 1, -1, -1> v88 = pto::Shape<1, 1, 1, -1, -1>(v83, v84, v85, v21, v27);
  pto::Stride<-1, -1, -1, -1, -1> v89 = pto::Stride<-1, -1, -1, -1, -1>(v84 * v87, v87, v86, v27, v21);
  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v90 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v6, v88, v89);
  const int64_t v91 = 1;
  const int64_t v92 = 1;
  const int64_t v93 = 1;
  int64_t v94 = v28 * v27;
  int64_t v95 = v93 * v94;
  pto::Shape<1, 1, 1, -1, -1> v96 = pto::Shape<1, 1, 1, -1, -1>(v91, v92, v93, v28, v27);
  pto::Stride<-1, -1, -1, -1, -1> v97 = pto::Stride<-1, -1, -1, -1, -1>(v92 * v95, v95, v94, v27, v21);
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v98 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v7, v96, v97);
  const int64_t v99 = 1;
  const int64_t v100 = 1;
  const int64_t v101 = 1;
  int64_t v102 = v28 * v21;
  int64_t v103 = v101 * v102;
  pto::Shape<1, 1, 1, -1, -1> v104 = pto::Shape<1, 1, 1, -1, -1>(v99, v100, v101, v28, v21);
  pto::Stride<-1, -1, -1, -1, -1> v105 = pto::Stride<-1, -1, -1, -1, -1>(v100 * v103, v103, v102, v21, v28);
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::DN> v106 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::DN>(v8, v104, v105);
  const int64_t v107 = 1;
  const int64_t v108 = 1;
  const int64_t v109 = 1;
  int64_t v110 = v25 * v21;
  int64_t v111 = v109 * v110;
  pto::Shape<1, 1, 1, -1, -1> v112 = pto::Shape<1, 1, 1, -1, -1>(v107, v108, v109, v25, v21);
  pto::Stride<-1, -1, -1, -1, -1> v113 = pto::Stride<-1, -1, -1, -1, -1>(v108 * v111, v111, v110, v21, v25);
  GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::DN> v114 = GlobalTensor<float, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::DN>(v9, v112, v113);
  const int64_t v115 = 1;
  const int64_t v116 = 1;
  const int64_t v117 = 1;
  int64_t v118 = v25 * v27;
  int64_t v119 = v117 * v118;
  pto::Shape<1, 1, 1, -1, -1> v120 = pto::Shape<1, 1, 1, -1, -1>(v115, v116, v117, v25, v27);
  pto::Stride<-1, -1, -1, -1, -1> v121 = pto::Stride<-1, -1, -1, -1, -1>(v116 * v119, v119, v118, v27, v21);
  GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND> v122 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, -1, -1>, pto::Stride<-1, -1, -1, -1, -1>, pto::Layout::ND>(v10, v120, v121);
  int64_t v123 = (int64_t) v13;
  const int64_t v124 = 1;
  const int64_t v125 = 0;
  int64_t v126 = v123 / v22;
  bool v127 = v123 < v125;
  bool v128 = v22 < v125;
  bool v129 = v127 == v128;
  int64_t v130 = v123 % v22 != v125 && v127 != v128 ? v126 - v124 : v126;
  int64_t v131 = (int64_t) ((uint64_t) v130 * (uint64_t) v22);
  const int64_t v132 = 1;
  const int64_t v133 = 0;
  int64_t v134 = v131 / v22;
  bool v135 = v131 < v133;
  bool v136 = v22 < v133;
  bool v137 = v135 == v136;
  int64_t v138 = v131 % v22 != v133 && v135 != v136 ? v134 - v132 : v134;
  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v139 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v22, v22);
  uint64_t v140 = (uint64_t) v15;
  TASSIGN(v139, v140);
  int64_t v141 = v131 < v29 ? v29 : v131;
  __gm__ float* v142 = PTOAS__GLOBAL_TENSOR_DATA(v48);
  const int64_t v143 = 0;
  const int64_t v144 = 32;
  pto::Shape<1, 1, 1, 8, 8> v145 = pto::Shape<1, 1, 1, 8, 8>();
  pto::Stride<256, 256, 256, 32, 1> v146 = pto::Stride<256, 256, 256, 32, 1>();
  GlobalTensor<float, pto::Shape<1, 1, 1, 8, 8>, pto::Stride<256, 256, 256, 32, 1>, pto::Layout::ND> v147 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 8>, pto::Stride<256, 256, 256, 32, 1>, pto::Layout::ND>(v142 + (v143 + v141 * v144), v145, v146);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  TLOAD(v139, v147);
  for (int64_t v148 = v21; v148 < v22; v148 += v21) {
    ;
    int64_t v149 = (int64_t) ((uint64_t) v148 * (uint64_t) v11);
    ;
    int64_t v150 = (int64_t) ((uint64_t) v149 + (uint64_t) v131);
    ;
    Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v151 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v22, v22);
    ;
    uint64_t v152 = (uint64_t) v16;
    TASSIGN(v151, v152);
    ;
    int64_t v153 = v150 < v29 ? v29 : v150;
    ;
    __gm__ float* v154 = PTOAS__GLOBAL_TENSOR_DATA(v48);
    ;
    const int64_t v155 = 0;
    ;
    const int64_t v156 = 32;
    ;
    pto::Shape<1, 1, 1, 8, 8> v157 = pto::Shape<1, 1, 1, 8, 8>();
    ;
    pto::Stride<256, 256, 256, 32, 1> v158 = pto::Stride<256, 256, 256, 32, 1>();
    ;
    GlobalTensor<float, pto::Shape<1, 1, 1, 8, 8>, pto::Stride<256, 256, 256, 32, 1>, pto::Layout::ND> v159 = GlobalTensor<float, pto::Shape<1, 1, 1, 8, 8>, pto::Stride<256, 256, 256, 32, 1>, pto::Layout::ND>(v154 + (v155 + v153 * v156), v157, v158);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    TLOAD(v151, v159);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    ;
    Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v160 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v22, v22);
    ;
    uint64_t v161 = (uint64_t) v15;
    TASSIGN(v160, v161);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    TADD(v160, v139, v151);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  }
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
  Tile<TileType::Vec, float, 32, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v162 = Tile<TileType::Vec, float, 32, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v20, v22);
  uint64_t v163 = (uint64_t) v16;
  TASSIGN(v162, v163);
  int64_t v164 = (int64_t) ((uint64_t) v138 * (uint64_t) v20);
  int64_t v165 = v164 < v29 ? v29 : v164;
  __gm__ float* v166 = PTOAS__GLOBAL_TENSOR_DATA(v64);
  const int64_t v167 = 0;
  const int64_t v168 = 8;
  pto::Shape<1, 1, 1, 32, 8> v169 = pto::Shape<1, 1, 1, 32, 8>();
  pto::Stride<256, 256, 256, 8, 1> v170 = pto::Stride<256, 256, 256, 8, 1>();
  GlobalTensor<float, pto::Shape<1, 1, 1, 32, 8>, pto::Stride<256, 256, 256, 8, 1>, pto::Layout::ND> v171 = GlobalTensor<float, pto::Shape<1, 1, 1, 32, 8>, pto::Stride<256, 256, 256, 8, 1>, pto::Layout::ND>(v166 + (v167 + v165 * v168), v169, v170);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
  TLOAD(v162, v171);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v172 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v22);
  uint64_t v173 = (uint64_t) v17;
  TASSIGN(v172, v173);
  TEXPANDS(v172, v30);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
  for (int64_t v174 = v29; v174 < v20; v174 += v21) {
    int64_t v175 = (int64_t) ((uint64_t) v174 * (uint64_t) v20);
    ;
    int64_t v176 = (int64_t) ((uint64_t) v175 + (uint64_t) v20);
    ;
    Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v177 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v22);
    ;
    uint64_t v178 = (uint64_t) v176;
    TASSIGN(v177, v178);
    ;
    int64_t v179 = (int64_t) ((uint64_t) v174 * (uint64_t) v16);
    ;
    int64_t v180 = (int64_t) ((uint64_t) v179 + (uint64_t) v16);
    ;
    Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, 1, 8, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v181;
    ;
    uint64_t v182 = (uint64_t) v180;
    TASSIGN(v181, v182);
    ;
    Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v183 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v22);
    ;
    uint64_t v184 = (uint64_t) v17;
    TASSIGN(v183, v184);
    pipe_barrier(PIPE_V);
    TADD(v183, v172, v181);
  }
  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v185 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v22);
  uint64_t v186 = (uint64_t) v16;
  TASSIGN(v185, v186);
  pipe_barrier(PIPE_V);
  TMULS(v185, v172, v31);
  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v187 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v22);
  uint64_t v188 = (uint64_t) v16;
  TASSIGN(v187, v188);
  pipe_barrier(PIPE_V);
  TADDS(v187, v185, v32);
  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v189 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v22);
  uint64_t v190 = (uint64_t) v18;
  TASSIGN(v189, v190);
  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v191 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v22);
  uint64_t v192 = (uint64_t) v17;
  TASSIGN(v191, v192);
  pipe_barrier(PIPE_V);
  TRSQRT<pto::RsqrtAlgorithm::HIGH_PRECISION>(v191, v187, v189);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v193 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v22, v21);
  uint64_t v194 = (uint64_t) v17;
  TASSIGN(v193, v194);
  float v195 = (v3)[v29];
  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v196 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v22);
  uint64_t v197 = (uint64_t) v18;
  TASSIGN(v196, v197);
  __gm__ float* v198 = PTOAS__GLOBAL_TENSOR_DATA(v74);
  pto::Shape<1, 1, 1, 1, 8> v199 = pto::Shape<1, 1, 1, 1, 8>();
  pto::Stride<8, 8, 8, 8, 1> v200 = pto::Stride<8, 8, 8, 8, 1>();
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8>, pto::Stride<8, 8, 8, 8, 1>, pto::Layout::ND> v201 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 8>, pto::Stride<8, 8, 8, 8, 1>, pto::Layout::ND>(v198, v199, v200);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
  TLOAD(v196, v201);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v202 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v22);
  uint64_t v203 = (uint64_t) v18;
  TASSIGN(v202, v203);
  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v204 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v22, v22);
  uint64_t v205 = (uint64_t) v15;
  TASSIGN(v204, v205);
  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, 8, 8, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v206;
  uint64_t v207 = (uint64_t) v15;
  TASSIGN(v206, v207);
  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v208 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v22, v22);
  uint64_t v209 = (uint64_t) v16;
  TASSIGN(v208, v209);
  pipe_barrier(PIPE_V);
  TROWEXPANDMUL(v208, v206, v193);
  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v210 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v22, v22);
  uint64_t v211 = (uint64_t) v16;
  TASSIGN(v210, v211);
  pipe_barrier(PIPE_V);
  TMULS(v210, v208, v195);
  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v212 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v22, v22);
  uint64_t v213 = (uint64_t) v15;
  TASSIGN(v212, v213);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
  TCOLEXPAND(v212, v202);
  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v214 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v22, v22);
  uint64_t v215 = (uint64_t) v16;
  TASSIGN(v214, v215);
  pipe_barrier(PIPE_V);
  TADD(v214, v210, v212);
  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v216 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v22, v22);
  uint64_t v217 = (uint64_t) v16;
  TASSIGN(v216, v217);
  pipe_barrier(PIPE_V);
  TNEG(v216, v214);
  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v218 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v22, v22);
  uint64_t v219 = (uint64_t) v16;
  TASSIGN(v218, v219);
  pipe_barrier(PIPE_V);
  TEXP(v218, v216);
  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v220 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v22, v22);
  uint64_t v221 = (uint64_t) v16;
  TASSIGN(v220, v221);
  pipe_barrier(PIPE_V);
  TADDS(v220, v218, v33);
  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v222 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v22, v22);
  uint64_t v223 = (uint64_t) v15;
  TASSIGN(v222, v223);
  pipe_barrier(PIPE_V);
  TRECIP(v222, v220);
  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v224 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v22, v22);
  uint64_t v225 = (uint64_t) v16;
  TASSIGN(v224, v225);
  pipe_barrier(PIPE_V);
  TADDS(v224, v222, v32);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  int64_t v226 = (int64_t) ((uint64_t) v123 - (uint64_t) v131);
  int64_t v227 = (int64_t) ((uint64_t) v226 * (uint64_t) v22);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  float v228 = v224.GetValue(v227);
  float v229 = v224.GetValue((int64_t) ((uint64_t) v227 + (uint64_t) v21));
  float v230 = v224.GetValue((int64_t) ((uint64_t) v227 + (uint64_t) v34));
  float v231 = v224.GetValue((int64_t) ((uint64_t) v227 + (uint64_t) v23));
  set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
  Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v232 = Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v27);
  uint64_t v233 = (uint64_t) v16;
  TASSIGN(v232, v233);
  int64_t v234 = v123 < v29 ? v29 : v123;
  __gm__ float* v235 = PTOAS__GLOBAL_TENSOR_DATA(v82);
  const int64_t v236 = 0;
  const int64_t v237 = 16384;
  pto::Shape<1, 1, 1, 1, 4096> v238 = pto::Shape<1, 1, 1, 1, 4096>();
  pto::Stride<16384, 16384, 16384, 16384, 1> v239 = pto::Stride<16384, 16384, 16384, 16384, 1>();
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<16384, 16384, 16384, 16384, 1>, pto::Layout::ND> v240 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<16384, 16384, 16384, 16384, 1>, pto::Layout::ND>(v235 + (v236 + v234 * v237), v238, v239);
  wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
  TLOAD(v232, v240);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
  Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v241 = Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v27);
  uint64_t v242 = (uint64_t) v16;
  TASSIGN(v241, v242);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
  TMULS(v241, v232, v228);
  Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v243 = Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v27);
  uint64_t v244 = (uint64_t) v15;
  TASSIGN(v243, v244);
  __gm__ float* v245 = PTOAS__GLOBAL_TENSOR_DATA(v82);
  const int64_t v246 = 4096;
  const int64_t v247 = 16384;
  pto::Shape<1, 1, 1, 1, 4096> v248 = pto::Shape<1, 1, 1, 1, 4096>();
  pto::Stride<16384, 16384, 16384, 16384, 1> v249 = pto::Stride<16384, 16384, 16384, 16384, 1>();
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<16384, 16384, 16384, 16384, 1>, pto::Layout::ND> v250 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<16384, 16384, 16384, 16384, 1>, pto::Layout::ND>(v245 + (v246 + v234 * v247), v248, v249);
  TLOAD(v243, v250);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
  Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v251 = Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v27);
  uint64_t v252 = (uint64_t) v15;
  TASSIGN(v251, v252);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
  TMULS(v251, v243, v229);
  Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v253 = Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v27);
  uint64_t v254 = (uint64_t) v16;
  TASSIGN(v253, v254);
  pipe_barrier(PIPE_V);
  TADD(v253, v241, v251);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
  Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v255 = Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v27);
  uint64_t v256 = (uint64_t) v15;
  TASSIGN(v255, v256);
  __gm__ float* v257 = PTOAS__GLOBAL_TENSOR_DATA(v82);
  const int64_t v258 = 8192;
  const int64_t v259 = 16384;
  pto::Shape<1, 1, 1, 1, 4096> v260 = pto::Shape<1, 1, 1, 1, 4096>();
  pto::Stride<16384, 16384, 16384, 16384, 1> v261 = pto::Stride<16384, 16384, 16384, 16384, 1>();
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<16384, 16384, 16384, 16384, 1>, pto::Layout::ND> v262 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<16384, 16384, 16384, 16384, 1>, pto::Layout::ND>(v257 + (v258 + v234 * v259), v260, v261);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
  TLOAD(v255, v262);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
  Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v263 = Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v27);
  uint64_t v264 = (uint64_t) v15;
  TASSIGN(v263, v264);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
  TMULS(v263, v255, v230);
  Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v265 = Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v27);
  uint64_t v266 = (uint64_t) v17;
  TASSIGN(v265, v266);
  __gm__ float* v267 = PTOAS__GLOBAL_TENSOR_DATA(v82);
  const int64_t v268 = 12288;
  const int64_t v269 = 16384;
  pto::Shape<1, 1, 1, 1, 4096> v270 = pto::Shape<1, 1, 1, 1, 4096>();
  pto::Stride<16384, 16384, 16384, 16384, 1> v271 = pto::Stride<16384, 16384, 16384, 16384, 1>();
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<16384, 16384, 16384, 16384, 1>, pto::Layout::ND> v272 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<16384, 16384, 16384, 16384, 1>, pto::Layout::ND>(v267 + (v268 + v234 * v269), v270, v271);
  TLOAD(v265, v272);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
  Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v273 = Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v27);
  uint64_t v274 = (uint64_t) v17;
  TASSIGN(v273, v274);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
  TMULS(v273, v265, v231);
  Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v275 = Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v27);
  uint64_t v276 = (uint64_t) v15;
  TASSIGN(v275, v276);
  pipe_barrier(PIPE_V);
  TADD(v275, v263, v273);
  set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
  Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v277 = Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v27);
  uint64_t v278 = (uint64_t) v16;
  TASSIGN(v277, v278);
  pipe_barrier(PIPE_V);
  TADD(v277, v253, v275);
  Tile<TileType::Vec, bfloat16_t, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v279 = Tile<TileType::Vec, bfloat16_t, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v27);
  uint64_t v280 = (uint64_t) v15;
  TASSIGN(v279, v280);
  pipe_barrier(PIPE_V);
  RoundMode v281 = RoundMode::CAST_RINT;
  SaturationMode v282 = SaturationMode::OFF;
  TCVT(v279, v277, v281, v282);
  Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v283 = Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v27);
  uint64_t v284 = (uint64_t) v16;
  TASSIGN(v283, v284);
  pipe_barrier(PIPE_V);
  RoundMode v285 = RoundMode::CAST_ROUND;
  SaturationMode v286 = SaturationMode::OFF;
  TCVT(v283, v279, v285, v286);
  Tile<TileType::Vec, bfloat16_t, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v287 = Tile<TileType::Vec, bfloat16_t, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v27);
  uint64_t v288 = (uint64_t) v17;
  TASSIGN(v287, v288);
  __gm__ bfloat16_t* v289 = PTOAS__GLOBAL_TENSOR_DATA(v90);
  pto::Shape<1, 1, 1, 1, 4096> v290 = pto::Shape<1, 1, 1, 1, 4096>();
  pto::Stride<4096, 4096, 4096, 4096, 1> v291 = pto::Stride<4096, 4096, 4096, 4096, 1>();
  GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND> v292 = GlobalTensor<bfloat16_t, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND>(v289, v290, v291);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
  TLOAD(v287, v292);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
  Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v293 = Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v27);
  uint64_t v294 = (uint64_t) v15;
  TASSIGN(v293, v294);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
  pipe_barrier(PIPE_V);
  RoundMode v295 = RoundMode::CAST_ROUND;
  SaturationMode v296 = SaturationMode::OFF;
  TCVT(v293, v287, v295, v296);
  Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v297 = Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v27);
  uint64_t v298 = (uint64_t) v15;
  TASSIGN(v297, v298);
  pipe_barrier(PIPE_V);
  TMUL(v297, v283, v293);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  __gm__ float* v299 = PTOAS__GLOBAL_TENSOR_DATA(v98);
  const int64_t v300 = 0;
  const int64_t v301 = 4096;
  pto::Shape<1, 1, 1, 1, 4096> v302 = pto::Shape<1, 1, 1, 1, 4096>();
  pto::Stride<4096, 4096, 4096, 4096, 1> v303 = pto::Stride<4096, 4096, 4096, 4096, 1>();
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND> v304 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND>(v299 + (v300 + v234 * v301), v302, v303);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  TSTORE(v304, v297);
  Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v305 = Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v27);
  uint64_t v306 = (uint64_t) v16;
  TASSIGN(v305, v306);
  pipe_barrier(PIPE_V);
  TMUL(v305, v283, v283);
  Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v307 = Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v22, v35);
  uint64_t v308 = (uint64_t) v16;
  TASSIGN(v307, v308);
  Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v309 = Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v22, v35);
  uint64_t v310 = (uint64_t) v17;
  TASSIGN(v309, v310);
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v311 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v22, v21);
  uint64_t v312 = (uint64_t) v18;
  TASSIGN(v311, v312);
  pipe_barrier(PIPE_V);
  TROWSUM(v311, v307, v309);
  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v313 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v22, v22);
  uint64_t v314 = (uint64_t) v16;
  TASSIGN(v313, v314);
  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v315 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v22);
  uint64_t v316 = (uint64_t) v18;
  TASSIGN(v315, v316);
  pipe_barrier(PIPE_V);
  uint16_t v317 = static_cast<uint16_t>(v29);
  uint16_t v318 = static_cast<uint16_t>(v29);
  TINSERT(v313, v315, v317, v318);
  v313.SetValidShape(v21, v22);
  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v319 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v22, v22);
  uint64_t v320 = (uint64_t) v17;
  TASSIGN(v319, v320);
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v321 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v21);
  uint64_t v322 = (uint64_t) v18;
  TASSIGN(v321, v322);
  pipe_barrier(PIPE_V);
  TROWSUM(v321, v313, v319);
  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v323 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v21);
  uint64_t v324 = (uint64_t) v18;
  TASSIGN(v323, v324);
  v323.SetValidShape(v21, v21);
  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v325 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v21);
  uint64_t v326 = (uint64_t) v16;
  TASSIGN(v325, v326);
  pipe_barrier(PIPE_V);
  TMULS(v325, v323, v36);
  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v327 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v21);
  uint64_t v328 = (uint64_t) v16;
  TASSIGN(v327, v328);
  pipe_barrier(PIPE_V);
  TADDS(v327, v325, v32);
  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v329 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v21);
  uint64_t v330 = (uint64_t) v16;
  TASSIGN(v329, v330);
  pipe_barrier(PIPE_V);
  TSQRT(v329, v327);
  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v331 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v21);
  uint64_t v332 = (uint64_t) v18;
  TASSIGN(v331, v332);
  pipe_barrier(PIPE_V);
  TRECIP(v331, v329);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
  __gm__ float* v333 = PTOAS__GLOBAL_TENSOR_DATA(v106);
  const int64_t v334 = 0;
  pto::Shape<1, 1, 1, 1, 1> v335 = pto::Shape<1, 1, 1, 1, 1>();
  pto::Stride<1, 1, 1, 1, 16> v336 = pto::Stride<1, 1, 1, 1, 16>();
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 16>, pto::Layout::DN> v337 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 16>, pto::Layout::DN>(v333 + (v334 + v234), v335, v336);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
  TSTORE(v337, v331);
  Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v338 = Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v27);
  uint64_t v339 = (uint64_t) v16;
  TASSIGN(v338, v339);
  pipe_barrier(PIPE_V);
  TABS(v338, v297);
  Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v340 = Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v22, v35);
  uint64_t v341 = (uint64_t) v16;
  TASSIGN(v340, v341);
  Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v342 = Tile<TileType::Vec, float, 8, 512, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v22, v35);
  uint64_t v343 = (uint64_t) v17;
  TASSIGN(v342, v343);
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v344 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v22, v21);
  uint64_t v345 = (uint64_t) v19;
  TASSIGN(v344, v345);
  pipe_barrier(PIPE_V);
  TROWMAX(v344, v340, v342);
  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v346 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v22, v22);
  uint64_t v347 = (uint64_t) v16;
  TASSIGN(v346, v347);
  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v348 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v22);
  uint64_t v349 = (uint64_t) v19;
  TASSIGN(v348, v349);
  pipe_barrier(PIPE_V);
  uint16_t v350 = static_cast<uint16_t>(v29);
  uint16_t v351 = static_cast<uint16_t>(v29);
  TINSERT(v346, v348, v350, v351);
  v346.SetValidShape(v21, v22);
  Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v352 = Tile<TileType::Vec, float, 8, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v22, v22);
  uint64_t v353 = (uint64_t) v17;
  TASSIGN(v352, v353);
  Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v354 = Tile<TileType::Vec, float, 8, 1, BLayout::ColMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v21);
  uint64_t v355 = (uint64_t) v19;
  TASSIGN(v354, v355);
  pipe_barrier(PIPE_V);
  TROWMAX(v354, v346, v352);
  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v356 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v21);
  uint64_t v357 = (uint64_t) v19;
  TASSIGN(v356, v357);
  v356.SetValidShape(v21, v21);
  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v358 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v21);
  uint64_t v359 = (uint64_t) v16;
  TASSIGN(v358, v359);
  pipe_barrier(PIPE_V);
  TMAXS(v358, v356, v37);
  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v360 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v22);
  uint64_t v361 = (uint64_t) v17;
  TASSIGN(v360, v361);
  TEXPANDS(v360, v38);
  v360.SetValidShape(v21, v21);
  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v362 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v21);
  uint64_t v363 = (uint64_t) v17;
  TASSIGN(v362, v363);
  pipe_barrier(PIPE_V);
  TDIV(v362, v360, v358);
  set_flag(PIPE_V, PIPE_S, EVENT_ID1);
  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v364 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v21);
  uint64_t v365 = (uint64_t) v16;
  TASSIGN(v364, v365);
  pipe_barrier(PIPE_V);
  TMULS(v364, v358, v39);
  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v366 = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v21);
  uint64_t v367 = (uint64_t) v16;
  TASSIGN(v366, v367);
  pipe_barrier(PIPE_V);
  TMUL(v366, v364, v331);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
  __gm__ float* v368 = PTOAS__GLOBAL_TENSOR_DATA(v114);
  const int64_t v369 = 0;
  pto::Shape<1, 1, 1, 1, 1> v370 = pto::Shape<1, 1, 1, 1, 1>();
  pto::Stride<1, 1, 1, 1, 6> v371 = pto::Stride<1, 1, 1, 1, 6>();
  GlobalTensor<float, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 6>, pto::Layout::DN> v372 = GlobalTensor<float, pto::Shape<1, 1, 1, 1, 1>, pto::Stride<1, 1, 1, 1, 6>, pto::Layout::DN>(v368 + (v369 + v234), v370, v371);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
  TSTORE(v372, v366);
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
  float v373 = v362.GetValue(v29);
  Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v374 = Tile<TileType::Vec, float, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v27);
  uint64_t v375 = (uint64_t) v16;
  TASSIGN(v374, v375);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
  TMULS(v374, v297, v373);
  Tile<TileType::Vec, int32_t, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v376 = Tile<TileType::Vec, int32_t, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v27);
  uint64_t v377 = (uint64_t) v16;
  TASSIGN(v376, v377);
  pipe_barrier(PIPE_V);
  RoundMode v378 = RoundMode::CAST_RINT;
  SaturationMode v379 = SaturationMode::ON;
  TCVT(v376, v374, v378, v379);
  Tile<TileType::Vec, half, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v380 = Tile<TileType::Vec, half, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v27);
  uint64_t v381 = (uint64_t) v15;
  TASSIGN(v380, v381);
  pipe_barrier(PIPE_V);
  RoundMode v382 = RoundMode::CAST_ROUND;
  SaturationMode v383 = SaturationMode::OFF;
  TCVT(v380, v376, v382, v383);
  Tile<TileType::Vec, int8_t, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null> v384 = Tile<TileType::Vec, int8_t, 1, 4096, BLayout::RowMajor, -1, -1, SLayout::NoneBox, 512, PadValue::Null, CompactMode::Null>(v21, v27);
  uint64_t v385 = (uint64_t) v16;
  TASSIGN(v384, v385);
  pipe_barrier(PIPE_V);
  RoundMode v386 = RoundMode::CAST_TRUNC;
  SaturationMode v387 = SaturationMode::ON;
  TCVT(v384, v380, v386, v387);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
  __gm__ int8_t* v388 = PTOAS__GLOBAL_TENSOR_DATA(v122);
  const int64_t v389 = 0;
  const int64_t v390 = 4096;
  pto::Shape<1, 1, 1, 1, 4096> v391 = pto::Shape<1, 1, 1, 1, 4096>();
  pto::Stride<4096, 4096, 4096, 4096, 1> v392 = pto::Stride<4096, 4096, 4096, 4096, 1>();
  GlobalTensor<int8_t, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND> v393 = GlobalTensor<int8_t, pto::Shape<1, 1, 1, 1, 4096>, pto::Stride<4096, 4096, 4096, 4096, 1>, pto::Layout::ND>(v388 + (v389 + v234 * v390), v391, v392);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
  TSTORE(v393, v384);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  #endif // __DAV_VEC__

  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
  return;
}

}
template <class T> static __aicore__ __gm__ T* data(__gm__ int64_t* args,int n) {
    const auto* t=reinterpret_cast<__gm__ Tensor*>(args[n]);
    return reinterpret_cast<__gm__ T*>(t->buffer.addr)+t->start_offset;
}
extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    set_atomic_none();
    const int row=get_block_idx(args);
    norm::hc_mix_ffn_norm(data<float>(args,0),data<float>(args,1),data<float>(args,2),data<float>(args,3),
                          data<float>(args,4),data<bfloat16_t>(args,5),data<float>(args,6),data<float>(args,7),
                          data<float>(args,8),data<int8_t>(args,9),16,16,row,6);
}

#endif // LOWLAT_UNIT_packed_spec_norm

#if defined(LOWLAT_UNIT_packed_spec_top6)

#include <cstdint>
#include <pto/pto-inst.hpp>
#include "tensor.h"
#include "intrinsic.h"
using namespace pto;
template <class T> static __aicore__ __gm__ T* data(__gm__ int64_t* args,int n) {
    const auto* t=reinterpret_cast<__gm__ Tensor*>(args[n]);
    return reinterpret_cast<__gm__ T*>(t->buffer.addr)+t->start_offset;
}
extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    set_atomic_none();
    using Vec=Tile<TileType::Vec,float,1,256,BLayout::RowMajor>;
    using Shape=pto::Shape<1,1,1,1,256>;
    using Stride=pto::Stride<256,256,256,256,1>;
    using Input=GlobalTensor<float,Shape,Stride,pto::Layout::ND>;
    const int row=get_block_idx(args);
    Vec logit,bias,abs_exp,softplus,correction,tmp,result;
    TASSIGN(logit,0);
    TASSIGN(bias,1024);
    TASSIGN(abs_exp,2048);
    TASSIGN(softplus,3072);
    TASSIGN(correction,4096);
    TASSIGN(tmp,5120);
    TASSIGN(result,6144);
    Input glogit(data<float>(args,0)+row*256);
    Input gbias(data<float>(args,2));
    auto* inv=data<float>(args,1);
    dcci((__gm__ void*)inv,cache_line_t::SINGLE_CACHE_LINE);
    dsb(DSB_DDR);
    TLOAD(logit,glogit);
    TLOAD(bias,gbias);
    set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
    wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
    TMULS(logit,logit,inv[row]);
    pipe_barrier(PIPE_V);
    TABS(abs_exp,logit);
    TMAXS(softplus,logit,0.0f);
    TMULS(correction,logit,-1.0f);
    pipe_barrier(PIPE_V);
    TMULS(abs_exp,abs_exp,-1.0f);
    TADDS(correction,correction,-10.0f);
    pipe_barrier(PIPE_V);
    TEXP(abs_exp,abs_exp);
    TMAXS(correction,correction,0.0f);
    pipe_barrier(PIPE_V);
    TADDS(tmp,abs_exp,1.0f);
    TMINS(correction,correction,1.0f);
    pipe_barrier(PIPE_V);
    TLOG(tmp,tmp);
    TMUL(correction,correction,abs_exp);
    pipe_barrier(PIPE_V);
    TADD(softplus,softplus,tmp);
    pipe_barrier(PIPE_V);
    TMAX(result,softplus,correction);
    pipe_barrier(PIPE_V);
    TSQRT(result,result);
    pipe_barrier(PIPE_V);
    TADD(result,result,bias);
    set_flag(PIPE_V,PIPE_S,EVENT_ID0);
    wait_flag(PIPE_V,PIPE_S,EVENT_ID0);
    float best[6];
    int which[6];
    for(int j=0;j<6;++j){best[j]=-3.402823e38f;which[j]=-1;}
    for(int i=0;i<256;++i){
        const float value=result.GetValue(i);
        if(!(value>best[5])) continue;
        int cur=5;
        while(cur>0 && value>best[cur-1]){
            best[cur]=best[cur-1];
            which[cur]=which[cur-1];
            --cur;
        }
        best[cur]=value;
        which[cur]=i;
    }
    auto* out=data<int32_t>(args,3)+row*16;
    for(int j=0;j<6;++j) out[j]=which[j];
    out[15]=0x4d4f4552;
    dcci((__gm__ void*)out,cache_line_t::SINGLE_CACHE_LINE,CACHELINE_OUT);
    dsb(DSB_DDR);
}

#endif // LOWLAT_UNIT_packed_spec_top6
