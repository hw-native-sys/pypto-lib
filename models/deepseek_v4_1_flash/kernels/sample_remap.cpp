// Copyright (c) Tile-AI and PyPTO Contributors.
// SPDX-License-Identifier: MIT
/*
MIT License

    Copyright (c) Tile-AI.
    **During the period from December 1, 2024, to Mar 14, 2025, this project is
    subject to additional collaboration terms with Microsoft Corporation.**

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE
*/
// PTO-ISA C++ Remap with native predicate and scalar bypass operations.

#include "tensor.h"
#include "intrinsic.h"
#include <cstdint>
#include <c_api/asc_simd.h>

template <typename T>
__aicore__ inline __gm__ T* sampling_data(__gm__ int64_t* args, uint32_t index) {
    auto* tensor = reinterpret_cast<__gm__ Tensor*>(args[index]);
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

__aicore__ inline int32_t sampling_dim(__gm__ int64_t* args, uint32_t index, uint32_t axis) {
    auto* tensor = reinterpret_cast<__gm__ Tensor*>(args[index]);
    return static_cast<int32_t>(tensor->shapes[axis]);
}

__aicore__ inline void refresh_sampling_args(__gm__ int64_t* args, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i) {
        auto* desc = reinterpret_cast<__gm__ uint8_t*>(args[i]);
        dcci(desc, SINGLE_CACHE_LINE);
        dcci(desc + 64, SINGLE_CACHE_LINE);
    }
}

__aicore__ inline void remap_row_group(__gm__ float* aligned_logprobs, __gm__ int32_t* draft_local_ids, __gm__ int32_t* draft_token_ids_pool, __gm__ int32_t* draft_topk_index, __gm__ float* draft_topk_logprobs, __gm__ int32_t* identity_rows, __gm__ uint32_t* outside_mass, __gm__ int32_t* read_rows, __gm__ int32_t* target_topk_index, int32_t aligned_stride, int32_t pool_rows, int32_t target_stride, int32_t total_q, int32_t logical_block);
extern "C" __aicore__ __attribute__((section(".text"))) void kernel_entry(__gm__ int64_t* args) {
    refresh_sampling_args(args, 9);
    remap_row_group(
        sampling_data<float>(args, 5),
        sampling_data<int32_t>(args, 6),
        sampling_data<int32_t>(args, 2),
        sampling_data<int32_t>(args, 0),
        sampling_data<float>(args, 1),
        sampling_data<int32_t>(args, 7),
        sampling_data<uint32_t>(args, 8),
        sampling_data<int32_t>(args, 3),
        sampling_data<int32_t>(args, 4),
        1024, sampling_dim(args, 0, 0), 1024, sampling_dim(args, 4, 0), get_block_idx(args)
    );
    asc_sync_pipe(PIPE_ALL);
}

#pragma clang section text=".text.compact_helpers"
#include <c_api/cache_ctrl/cache_ctrl.h>
#include <pto/pto-inst.hpp>

// Scalar GM writes use the cache-bypass intrinsic.
template <typename T>
__aicore__ inline void write_gm_bypass(__gm__ T* addr, T value) {
    static_assert(sizeof(T) == 4);
    uint32_t bits = *reinterpret_cast<uint32_t*>(&value);
    asc_store_dev(reinterpret_cast<__gm__ uint32_t*>(addr), bits);
}
// PTO-ISA vector indexed memory operations retain the hardware predicate.
__simd_callee__ inline vector_f32 pto_reg_gather(__ubuf__ float* base, vector_u32 offset, vector_bool mask) {
  vector_f32 value;
  vgather2(value, base, offset, mask);
  return value;
}
__simd_callee__ inline void pto_reg_scatter(vector_f32 value, __ubuf__ float* base, vector_u32 offset, vector_bool mask) {
  vscatter(value, base, offset, mask);
}

// Explicit VPTO register instructions; each helper represents one instruction.
namespace pto_reg {
template <typename T> struct Vec;
template <> struct Vec<int32_t> { using type = vector_s32; };
template <> struct Vec<uint32_t> { using type = vector_u32; };
template <> struct Vec<float> { using type = vector_f32; };
template <typename T> using V = typename Vec<T>::type;
template <typename T> __simd_callee__ inline V<T> vlds_norm(__ubuf__ T* ptr, int off) { V<T> r; ::vlds(r,ptr,off,NORM); return r; }
template <typename T, typename R> __simd_callee__ inline void vsts_norm(R value,__ubuf__ T* ptr,int off,vector_bool mask) { ::vsts(value,ptr,off,NORM_B32,mask); }
template <typename T, typename R> __simd_callee__ inline void vsts_1st(R value,__ubuf__ T* ptr,int off,vector_bool mask) { ::vsts(value,ptr,off,ONEPT_B32,mask); }
template <typename T, typename M> __simd_callee__ inline V<T> vdup(T value,vector_bool mask,M mode) { V<T> r; ::vdup(r,value,mask,mode); return r; }
template <typename T,typename O> __simd_callee__ inline V<T> vci(T value,O order) { V<T> r; ::vci(r,value,order); return r; }
template<typename R, typename P,typename M> __simd_callee__ inline R vdupv(R value,vector_bool mask,P pos,M mode){ R r; ::vdup(r,value,mask,pos,mode);return r; }
template <typename R, typename M> __simd_callee__ inline R vexp(R value,vector_bool mask,M mode){ R r; ::vexp(r,value,mask,mode);return r; }
template <typename R, typename M> __simd_callee__ inline R vcmin(R value,vector_bool mask,M mode){ R r; ::vcmin(r,value,mask,mode);return r; }
template <typename R, typename M> __simd_callee__ inline R vcadd(R value,vector_bool mask,M mode){ R r; ::vcadd(r,value,mask,mode);return r; }
template <typename R, typename M> __simd_callee__ inline R vadd(R lhs,R rhs,vector_bool mask,M mode){ R r; ::vadd(r,lhs,rhs,mask,mode);return r; }
template <typename R, typename M> __simd_callee__ inline R vsub(R lhs,R rhs,vector_bool mask,M mode){ R r; ::vsub(r,lhs,rhs,mask,mode);return r; }
template <typename R, typename M> __simd_callee__ inline R vmin(R lhs,R rhs,vector_bool mask,M mode){ R r; ::vmin(r,lhs,rhs,mask,mode);return r; }
template <typename R, typename S, typename M> __simd_callee__ inline R vadds(R lhs,S rhs,vector_bool mask,M mode){ R r; ::vadds(r,lhs,rhs,mask,mode);return r; }
template <typename R, typename S, typename M> __simd_callee__ inline R vmuls(R lhs,S rhs,vector_bool mask,M mode){ R r; ::vmuls(r,lhs,rhs,mask,mode);return r; }
template <typename R> __simd_callee__ inline R vsel(R lhs,R rhs,vector_bool mask){ R r; ::vsel(r,lhs,rhs,mask);return r; }
template <typename R> __simd_callee__ inline vector_bool vcmp_eq(R lhs,R rhs,vector_bool mask){ vector_bool r; ::vcmp_eq(r,lhs,rhs,mask);return r; }
template <typename R,typename S> __simd_callee__ inline vector_bool vcmps_eq(R lhs,S rhs,vector_bool mask){ vector_bool r; ::vcmps_eq(r,lhs,rhs,mask);return r; }
template <typename R,typename S> __simd_callee__ inline vector_bool vcmps_lt(R lhs,S rhs,vector_bool mask){ vector_bool r; ::vcmps_lt(r,lhs,rhs,mask);return r; }
template <typename T,typename R,typename... Control> __simd_callee__ inline V<T> vcvt(R value,vector_bool mask,Control... controls){ V<T> r; ::vcvt(r,value,mask,controls...);return r; }
template <typename T> __simd_callee__ inline void mem_bar(T mask){ ::mem_bar(mask); }
}

__simd_vf__ inline void _remap_draft_topk_kernel_simd_vf_0(int32_t draft_token_id, __ubuf__ uint8_t* buf_dyn_shmem, int32_t query_ub_version_counter_1) {
  vector_s32 local_position_v;
  vector_bool mask = asc_create_mask_b32(PAT_ALL);
  vector_bool one = asc_create_mask_b32(PAT_VL1);
  auto query_token_v = pto_reg::vdup<int32_t>(draft_token_id, mask, MODE_ZEROING);
  auto missing_position_v = pto_reg::vdup<int32_t>(2147483647, mask, MODE_ZEROING);
  local_position_v = pto_reg::vdup<int32_t>(2147483647, mask, MODE_ZEROING);
  auto neg_inf_v = pto_reg::vdup<float>(-__builtin_inff(), mask, MODE_ZEROING);
  for (int32_t _tmp = 0; _tmp < 15; ++_tmp) {
    auto query_v = pto_reg::vlds_norm<int32_t>((__ubuf__ int32_t*)(&(((__ubuf__ int32_t*)buf_dyn_shmem)[((_tmp * 64) + 47232)])), 0);
    auto position_v = pto_reg::vci<int32_t>((_tmp * 64), INC_ORDER);
    auto query_match = pto_reg::vcmp_eq(query_v, query_token_v, mask);
    local_position_v = pto_reg::vmin(local_position_v, pto_reg::vsel(position_v, missing_position_v, query_match), mask, MODE_ZEROING);
    auto query_adj_v = pto_reg::vadds(query_v, 0, mask, MODE_ZEROING);
    auto pool_mask = pto_reg::vcmps_lt((*(vector_u32 *)(&(query_adj_v))), 43136, mask);
    pto_reg_scatter(neg_inf_v, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[0])), (*(vector_u32 *)(&(query_adj_v))), pool_mask);
  }
  auto query_tail_v = pto_reg::vlds_norm<int32_t>((__ubuf__ int32_t*)(&(((__ubuf__ int32_t*)buf_dyn_shmem)[48192])), 0);
  auto tail_position_v = pto_reg::vci<int32_t>(960, INC_ORDER);
  auto tail_query_match = pto_reg::vcmp_eq(query_tail_v, query_token_v, mask);
  local_position_v = pto_reg::vmin(local_position_v, pto_reg::vsel(tail_position_v, missing_position_v, tail_query_match), mask, MODE_ZEROING);
  auto query_tail_adj_v = pto_reg::vadds(query_tail_v, 0, mask, MODE_ZEROING);
  auto query_tail_mask = pto_reg::vcmps_lt((*(vector_u32 *)(&(query_tail_adj_v))), 43136, mask);
  pto_reg_scatter(neg_inf_v, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[0])), (*(vector_u32 *)(&(query_tail_adj_v))), query_tail_mask);
  pto_reg::mem_bar(VST_VST);
  for (int32_t _tmp_1 = 0; _tmp_1 < 15; ++_tmp_1) {
    auto index_v = pto_reg::vlds_norm<int32_t>((__ubuf__ int32_t*)(&(((__ubuf__ int32_t*)buf_dyn_shmem)[((_tmp_1 * 64) + 45184)])), 0);
    auto value_v = pto_reg::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((_tmp_1 * 64) + 46208)])), 0);
    auto index_adj_v = pto_reg::vadds(index_v, 0, mask, MODE_ZEROING);
    auto pool_mask_1 = pto_reg::vcmps_lt((*(vector_u32 *)(&(index_adj_v))), 43136, mask);
    pto_reg_scatter(value_v, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[0])), (*(vector_u32 *)(&(index_adj_v))), pool_mask_1);
  }
  auto index_tail_v = pto_reg::vlds_norm<int32_t>((__ubuf__ int32_t*)(&(((__ubuf__ int32_t*)buf_dyn_shmem)[46144])), 0);
  auto value_tail_v = pto_reg::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[47168])), 0);
  auto index_tail_adj_v = pto_reg::vadds(index_tail_v, 0, mask, MODE_ZEROING);
  auto index_tail_mask = pto_reg::vcmps_lt((*(vector_u32 *)(&(index_tail_adj_v))), 43136, mask);
  pto_reg_scatter(value_tail_v, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[0])), (*(vector_u32 *)(&(index_tail_adj_v))), index_tail_mask);
  pto_reg::mem_bar(VST_VLD);
  for (int32_t v = 0; v < 16; ++v) {
    auto query_v_1 = pto_reg::vlds_norm<int32_t>((__ubuf__ int32_t*)(&(((__ubuf__ int32_t*)buf_dyn_shmem)[((v * 64) + 47232)])), 0);
    auto query_adj_v_1 = pto_reg::vadds(query_v_1, 0, mask, MODE_ZEROING);
    auto pool_mask_2 = pto_reg::vcmps_lt((*(vector_u32 *)(&(query_adj_v_1))), 43136, mask);
    auto out_v = pto_reg_gather((&(((__ubuf__ float*)buf_dyn_shmem)[0])), (*(vector_u32 *)(&(query_adj_v_1))), pool_mask_2);
    pto_reg::vsts_norm(out_v, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((query_ub_version_counter_1 & 1) * 1024) + (v * 64)) + 43136)])), 0, pool_mask_2);
  }
  pto_reg::mem_bar(VLD_VST);
  for (int32_t _tmp_2 = 0; _tmp_2 < 15; ++_tmp_2) {
    auto query_v_2 = pto_reg::vlds_norm<int32_t>((__ubuf__ int32_t*)(&(((__ubuf__ int32_t*)buf_dyn_shmem)[((_tmp_2 * 64) + 47232)])), 0);
    auto query_adj_v_2 = pto_reg::vadds(query_v_2, -43136, mask, MODE_ZEROING);
    auto pool_mask_3 = pto_reg::vcmps_lt((*(vector_u32 *)(&(query_adj_v_2))), 43136, mask);
    pto_reg_scatter(neg_inf_v, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[0])), (*(vector_u32 *)(&(query_adj_v_2))), pool_mask_3);
  }
  auto query_tail_v_1 = pto_reg::vlds_norm<int32_t>((__ubuf__ int32_t*)(&(((__ubuf__ int32_t*)buf_dyn_shmem)[48192])), 0);
  auto query_tail_adj_v_1 = pto_reg::vadds(query_tail_v_1, -43136, mask, MODE_ZEROING);
  auto query_tail_mask_1 = pto_reg::vcmps_lt((*(vector_u32 *)(&(query_tail_adj_v_1))), 43136, mask);
  pto_reg_scatter(neg_inf_v, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[0])), (*(vector_u32 *)(&(query_tail_adj_v_1))), query_tail_mask_1);
  pto_reg::mem_bar(VST_VST);
  for (int32_t _tmp_3 = 0; _tmp_3 < 15; ++_tmp_3) {
    auto index_v_1 = pto_reg::vlds_norm<int32_t>((__ubuf__ int32_t*)(&(((__ubuf__ int32_t*)buf_dyn_shmem)[((_tmp_3 * 64) + 45184)])), 0);
    auto value_v_1 = pto_reg::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((_tmp_3 * 64) + 46208)])), 0);
    auto index_adj_v_1 = pto_reg::vadds(index_v_1, -43136, mask, MODE_ZEROING);
    auto pool_mask_4 = pto_reg::vcmps_lt((*(vector_u32 *)(&(index_adj_v_1))), 43136, mask);
    pto_reg_scatter(value_v_1, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[0])), (*(vector_u32 *)(&(index_adj_v_1))), pool_mask_4);
  }
  auto index_tail_v_1 = pto_reg::vlds_norm<int32_t>((__ubuf__ int32_t*)(&(((__ubuf__ int32_t*)buf_dyn_shmem)[46144])), 0);
  auto value_tail_v_1 = pto_reg::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[47168])), 0);
  auto index_tail_adj_v_1 = pto_reg::vadds(index_tail_v_1, -43136, mask, MODE_ZEROING);
  auto index_tail_mask_1 = pto_reg::vcmps_lt((*(vector_u32 *)(&(index_tail_adj_v_1))), 43136, mask);
  pto_reg_scatter(value_tail_v_1, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[0])), (*(vector_u32 *)(&(index_tail_adj_v_1))), index_tail_mask_1);
  pto_reg::mem_bar(VST_VLD);
  for (int32_t v_1 = 0; v_1 < 16; ++v_1) {
    auto query_v_3 = pto_reg::vlds_norm<int32_t>((__ubuf__ int32_t*)(&(((__ubuf__ int32_t*)buf_dyn_shmem)[((v_1 * 64) + 47232)])), 0);
    auto query_adj_v_3 = pto_reg::vadds(query_v_3, -43136, mask, MODE_ZEROING);
    auto pool_mask_5 = pto_reg::vcmps_lt((*(vector_u32 *)(&(query_adj_v_3))), 43136, mask);
    auto out_v_1 = pto_reg_gather((&(((__ubuf__ float*)buf_dyn_shmem)[0])), (*(vector_u32 *)(&(query_adj_v_3))), pool_mask_5);
    pto_reg::vsts_norm(out_v_1, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((query_ub_version_counter_1 & 1) * 1024) + (v_1 * 64)) + 43136)])), 0, pool_mask_5);
  }
  pto_reg::mem_bar(VLD_VST);
  for (int32_t _tmp_4 = 0; _tmp_4 < 15; ++_tmp_4) {
    auto query_v_4 = pto_reg::vlds_norm<int32_t>((__ubuf__ int32_t*)(&(((__ubuf__ int32_t*)buf_dyn_shmem)[((_tmp_4 * 64) + 47232)])), 0);
    auto query_adj_v_4 = pto_reg::vadds(query_v_4, -86272, mask, MODE_ZEROING);
    auto pool_mask_6 = pto_reg::vcmps_lt((*(vector_u32 *)(&(query_adj_v_4))), 43136, mask);
    pto_reg_scatter(neg_inf_v, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[0])), (*(vector_u32 *)(&(query_adj_v_4))), pool_mask_6);
  }
  auto query_tail_v_2 = pto_reg::vlds_norm<int32_t>((__ubuf__ int32_t*)(&(((__ubuf__ int32_t*)buf_dyn_shmem)[48192])), 0);
  auto query_tail_adj_v_2 = pto_reg::vadds(query_tail_v_2, -86272, mask, MODE_ZEROING);
  auto query_tail_mask_2 = pto_reg::vcmps_lt((*(vector_u32 *)(&(query_tail_adj_v_2))), 43136, mask);
  pto_reg_scatter(neg_inf_v, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[0])), (*(vector_u32 *)(&(query_tail_adj_v_2))), query_tail_mask_2);
  pto_reg::mem_bar(VST_VST);
  for (int32_t _tmp_5 = 0; _tmp_5 < 15; ++_tmp_5) {
    auto index_v_2 = pto_reg::vlds_norm<int32_t>((__ubuf__ int32_t*)(&(((__ubuf__ int32_t*)buf_dyn_shmem)[((_tmp_5 * 64) + 45184)])), 0);
    auto value_v_2 = pto_reg::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((_tmp_5 * 64) + 46208)])), 0);
    auto index_adj_v_2 = pto_reg::vadds(index_v_2, -86272, mask, MODE_ZEROING);
    auto pool_mask_7 = pto_reg::vcmps_lt((*(vector_u32 *)(&(index_adj_v_2))), 43136, mask);
    pto_reg_scatter(value_v_2, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[0])), (*(vector_u32 *)(&(index_adj_v_2))), pool_mask_7);
  }
  auto index_tail_v_2 = pto_reg::vlds_norm<int32_t>((__ubuf__ int32_t*)(&(((__ubuf__ int32_t*)buf_dyn_shmem)[46144])), 0);
  auto value_tail_v_2 = pto_reg::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[47168])), 0);
  auto index_tail_adj_v_2 = pto_reg::vadds(index_tail_v_2, -86272, mask, MODE_ZEROING);
  auto index_tail_mask_2 = pto_reg::vcmps_lt((*(vector_u32 *)(&(index_tail_adj_v_2))), 43136, mask);
  pto_reg_scatter(value_tail_v_2, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[0])), (*(vector_u32 *)(&(index_tail_adj_v_2))), index_tail_mask_2);
  pto_reg::mem_bar(VST_VLD);
  for (int32_t v_2 = 0; v_2 < 16; ++v_2) {
    auto query_v_5 = pto_reg::vlds_norm<int32_t>((__ubuf__ int32_t*)(&(((__ubuf__ int32_t*)buf_dyn_shmem)[((v_2 * 64) + 47232)])), 0);
    auto query_adj_v_5 = pto_reg::vadds(query_v_5, -86272, mask, MODE_ZEROING);
    auto pool_mask_8 = pto_reg::vcmps_lt((*(vector_u32 *)(&(query_adj_v_5))), 43136, mask);
    auto out_v_2 = pto_reg_gather((&(((__ubuf__ float*)buf_dyn_shmem)[0])), (*(vector_u32 *)(&(query_adj_v_5))), pool_mask_8);
    pto_reg::vsts_norm(out_v_2, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((query_ub_version_counter_1 & 1) * 1024) + (v_2 * 64)) + 43136)])), 0, pool_mask_8);
  }
  auto local_min_v = pto_reg::vdupv(pto_reg::vcmin(local_position_v, mask, MODE_ZEROING), mask, POS_LOWEST, MODE_ZEROING);
  auto missing = pto_reg::vcmps_eq(local_min_v, 2147483647, mask);
  auto local_result_v = pto_reg::vsel(pto_reg::vdup<int32_t>(-1, mask, MODE_ZEROING), local_min_v, missing);
  pto_reg::vsts_1st(local_result_v, (__ubuf__ int32_t*)(&(((__ubuf__ int32_t*)buf_dyn_shmem)[48256])), 0, one);
}

__simd_vf__ inline void _remap_draft_topk_kernel_simd_vf_1(__ubuf__ uint8_t* buf_dyn_shmem, int32_t query_ub_version_counter_1) {
  vector_u32 mass[1];
  vector_bool keep_mask = asc_create_mask_b32(PAT_ALL);
  vector_bool one = asc_create_mask_b32(PAT_VL1);
  mass[0] = pto_reg::vdup<uint32_t>((uint32_t)0, keep_mask, MODE_ZEROING);
  for (int32_t v = 0; v < 16; ++v) {
    auto prob_vec = pto_reg::vexp(pto_reg::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((v * 64) + 46208)])), 0), keep_mask, MODE_ZEROING);
    auto prob_vec_1 = pto_reg::vexp(pto_reg::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((query_ub_version_counter_1 & 1) * 1024) + (v * 64)) + 43136)])), 0), keep_mask, MODE_ZEROING);
    vector_bool full = asc_create_mask_b32(PAT_ALL);
    auto scaled = pto_reg::vmuls(prob_vec, float(0x1p+31f/*2.147484e+09*/), full, MODE_ZEROING);
      vector_s32 v_ = pto_reg::vcvt<int32_t>(scaled, keep_mask, ROUND_Z, RS_ENABLE, MODE_ZEROING);
    auto draft_fixed = (*(vector_u32 *)(&(v_)));
    vector_bool full_1 = asc_create_mask_b32(PAT_ALL);
    auto scaled_1 = pto_reg::vmuls(prob_vec_1, float(0x1p+31f/*2.147484e+09*/), full_1, MODE_ZEROING);
      vector_s32 v__1 = pto_reg::vcvt<int32_t>(scaled_1, keep_mask, ROUND_Z, RS_ENABLE, MODE_ZEROING);
    auto kept_fixed = (*(vector_u32 *)(&(v__1)));
    mass[0] = pto_reg::vadd(mass[0], pto_reg::vsub(draft_fixed, kept_fixed, keep_mask, MODE_ZEROING), keep_mask, MODE_ZEROING);
  }
  pto_reg::vsts_1st(pto_reg::vcadd(mass[0], keep_mask, MODE_ZEROING), (__ubuf__ uint32_t*)(&(((__ubuf__ uint32_t*)buf_dyn_shmem)[48264])), 0, one);
}

template <typename T>
__aicore__ inline void pto_load_row(__gm__ T* src, uint64_t ub_offset) {
  using Row = pto::Tile<pto::TileType::Vec, T, 1, 1024, pto::BLayout::RowMajor, 1, 1024>;
  using G = pto::GlobalTensor<T, pto::Shape<1,1,1,1,1024>, pto::Stride<1024,1024,1024,1024,1>, pto::Layout::ND>;
  Row tile;
  pto::TASSIGN(tile, ub_offset);
  G g(src);
  pto::TLOAD<pto::TLoadL2Hint::NormalFirstVictim>(tile, g);
}
__aicore__ inline void pto_store_row(__gm__ float* dst, uint64_t ub_offset) {
  using Row = pto::Tile<pto::TileType::Vec, float, 1, 1024, pto::BLayout::RowMajor, 1, 1024>;
  using G = pto::GlobalTensor<float, pto::Shape<1,1,1,1,1024>, pto::Stride<1024,1024,1024,1024,1>, pto::Layout::ND>;
  Row tile;
  pto::TASSIGN(tile, ub_offset);
  G g(dst);
  pto::TSTORE<pto::TStoreL2Hint::NotAllocClean>(g, tile);
}

__aicore__ inline void remap_row_group(__gm__ float* aligned_logprobs, __gm__ int32_t* draft_local_ids, __gm__ int32_t* draft_token_ids_pool, __gm__ int32_t* draft_topk_index, __gm__ float* draft_topk_logprobs, __gm__ int32_t* identity_rows, __gm__ uint32_t* outside_mass, __gm__ int32_t* read_rows, __gm__ int32_t* target_topk_index, int32_t aligned_stride, int32_t pool_rows, int32_t target_stride, int32_t total_q, int32_t logical_block) {
  asc_init();
  __ubuf__ uint8_t *buf_dyn_shmem = (__ubuf__ uint8_t *)0;
  int32_t source_row = 0;
  int32_t draft_token_id = 0;
  int32_t query_ub_version_counter_1 = 0;
  asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(0));
  asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(1));
  asc_sync_notify(PIPE_S, PIPE_V, static_cast<event_t>(0));
  asc_sync_notify(PIPE_S, PIPE_V, static_cast<event_t>(1));
  asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(0));
  asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(1));
  query_ub_version_counter_1 = 0;
  for (int32_t w = 0; w < ((total_q + 63) >> 6); ++w) {
    if (((w * 64) + ((int32_t)logical_block)) < total_q) {
      asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(1));
      pto_load_row(target_topk_index + (w * 64 + logical_block) * target_stride, 47232 * 4);
      source_row = static_cast<int32_t>(asc_load_dev(
          reinterpret_cast<__gm__ uint32_t*>(read_rows + w * 64 + logical_block)));
      if (0 < (pool_rows - source_row)) {
        pto_load_row(draft_topk_index + source_row * 1024, 45184 * 4);
      }
      asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(0));
      if (0 < (pool_rows - source_row)) {
        pto_load_row(draft_topk_logprobs + source_row * 1024, 46208 * 4);
      }
      asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
      int32_t condval;
      if (((0 <= source_row) && (source_row < pool_rows))) {
        condval = static_cast<int32_t>(asc_load_dev(
            reinterpret_cast<__gm__ uint32_t*>(draft_token_ids_pool + source_row)));
      } else {
        condval = 0;
      }
      draft_token_id = condval;
      asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>((query_ub_version_counter_1 & 1)));
      asc_sync_wait(PIPE_S, PIPE_V, static_cast<event_t>(1));
      asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(0));
      _remap_draft_topk_kernel_simd_vf_0(draft_token_id, buf_dyn_shmem, query_ub_version_counter_1);
      asc_sync_notify(PIPE_V, PIPE_S, static_cast<event_t>(1));
      asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>((query_ub_version_counter_1 & 1)));
      asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(1));
      asc_sync_wait(PIPE_S, PIPE_V, static_cast<event_t>(0));
      _remap_draft_topk_kernel_simd_vf_1(buf_dyn_shmem, query_ub_version_counter_1);
      asc_sync_notify(PIPE_V, PIPE_S, static_cast<event_t>(0));
      asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(0));
      asc_sync_wait(PIPE_V, PIPE_S, static_cast<event_t>(1));
      write_gm_bypass(((__gm__ int32_t*)draft_local_ids + ((((int64_t)w) * (int64_t)64) + ((int64_t)((int32_t)logical_block)))), ((__ubuf__ int32_t*)buf_dyn_shmem)[48256]);
      asc_sync_notify(PIPE_S, PIPE_V, static_cast<event_t>(1));
      write_gm_bypass(((__gm__ int32_t*)identity_rows + ((((int64_t)w) * (int64_t)64) + ((int64_t)((int32_t)logical_block)))), ((w * 64) + ((int32_t)logical_block)));
      asc_sync_wait(PIPE_V, PIPE_S, static_cast<event_t>(0));
      write_gm_bypass(((__gm__ uint32_t*)outside_mass + ((((int64_t)w) * (int64_t)64) + ((int64_t)((int32_t)logical_block)))), ((__ubuf__ uint32_t*)buf_dyn_shmem)[48264]);
      asc_sync_notify(PIPE_S, PIPE_V, static_cast<event_t>(0));
      asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>((query_ub_version_counter_1 & 1)));
      pto_store_row(aligned_logprobs + (w * 64 + logical_block) * aligned_stride, ((query_ub_version_counter_1 & 1) * 1024 + 43136) * 4);
      asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>((query_ub_version_counter_1 & 1)));
      query_ub_version_counter_1 = (query_ub_version_counter_1 + 1);
    }
  }
  asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(1));
  asc_sync_wait(PIPE_S, PIPE_V, static_cast<event_t>(0));
  asc_sync_wait(PIPE_S, PIPE_V, static_cast<event_t>(1));
  asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(0));
  asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(1));
}
