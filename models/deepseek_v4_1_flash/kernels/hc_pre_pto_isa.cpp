// Standalone HC performance reference; not used by the model's execution path.
// Adapted from DeepInfer 68f0edbe7f273b2465303b014a5b763b0d3643df.
// SPDX-License-Identifier: Apache-2.0
// DeepInfer license: https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/LICENSE
// Provide TileLang 0.1.15's src/tl_templates/ascend directory as an include path,
// together with the CANN SDK and PyPTO runtime headers.
//
// HC pre consists of six independently launched device kernels. Compile this
// file once for each entry, selecting HC_PRE_KERNEL via the definitions below.
// The projection entry is selected according to the token-row specialization.
// 32 selects the 32/64-row projection; 128 and 256 select their respective variants.
//
#define HC_PRE_APPLY 1
#define HC_PRE_PROJECT_32 2
#define HC_PRE_PROJECT_128 3
#define HC_PRE_PROJECT_256 4
#define HC_PRE_REDUCE 5
#define HC_PRE_SPLIT 6
#define HC_PRE_SINKHORN 7
#define HC_PRE_NORM 8

#ifndef HC_PRE_KERNEL
#error "Define HC_PRE_KERNEL to select the HC pre kernel entry"
#endif

#if HC_PRE_KERNEL == HC_PRE_APPLY

// Standalone extraction of the DeepInfer CANN device body.
// Retain vector functions, buffer versions, events, and logical block assignment.
#include "tensor.h"
#include "intrinsic.h"
#include "ascend_fp8.h"
#include "simd_inst.h"
#include <pto/pto-inst.hpp>

namespace hc_dma {
template <typename T, int Rows, int Cols>
using UbTile = pto::Tile<pto::TileType::Vec, T, Rows, Cols,
                         pto::BLayout::RowMajor, Rows, Cols>;

template <typename T, int Rows, int Cols, int Pitch>
using GmTile = pto::GlobalTensor<T, pto::Shape<1, 1, 1, Rows, Cols>,
                                pto::Stride<Rows * Pitch, Rows * Pitch, Rows * Pitch, Pitch, 1>,
                                pto::Layout::ND>;

template <int Rows, int Cols, int Pitch = Cols, typename T>
__aicore__ inline void load(__ubuf__ T* ub, __gm__ T* gm)
{
    UbTile<T, Rows, Cols> tile;
    pto::TASSIGN(tile, reinterpret_cast<uint64_t>(ub));
    GmTile<T, Rows, Cols, Pitch> view(gm);
    pto::TLOAD(tile, view);
}

template <int Rows, int Cols, int Pitch = Cols, typename T>
__aicore__ inline void store(__gm__ T* gm, __ubuf__ T* ub)
{
    // All outer dimensions are singleton and this schedule leaves the
    // UB-to-GM loop registers in normal mode. Emit only the PTO store burst.
    using Source = UbTile<T, Rows, Cols>;
    using Destination = GmTile<T, Rows, Cols, Pitch>;
    pto::TStoreInstr<Source, Destination, pto::TStoreL2Hint::NotAllocClean>(
        gm, ub, Rows, Cols * sizeof(T), Pitch * sizeof(T), Cols * sizeof(T));
}
}
__simd_vf__ inline void mhc_pre_apply_mix_fwd_asc_kernel_simd_vf_0(__ubuf__ uint8_t* buf_dyn_shmem, int32_t mix_ub_version_counter_1) {
  vector_f32 mix_reg[4];
  vector_f32 xs[4];
  vector_f32 acc;
  mix_reg[0] = simd_inst::vlds_brc_elem<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((3 & ((mix_ub_version_counter_1 % 3) >> 31)) * 8) + ((mix_ub_version_counter_1 % 3) * 8)) + 38400)])), 0);
  mix_reg[1] = simd_inst::vlds_brc_elem<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((3 & ((mix_ub_version_counter_1 % 3) >> 31)) * 8) + ((mix_ub_version_counter_1 % 3) * 8)) + 38401)])), 0);
  mix_reg[2] = simd_inst::vlds_brc_elem<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((3 & ((mix_ub_version_counter_1 % 3) >> 31)) * 8) + ((mix_ub_version_counter_1 % 3) * 8)) + 38402)])), 0);
  mix_reg[3] = simd_inst::vlds_brc_elem<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((3 & ((mix_ub_version_counter_1 % 3) >> 31)) * 8) + ((mix_ub_version_counter_1 % 3) * 8)) + 38403)])), 0);
  for (int32_t c = 0; c < 80; ++c) {
    vector_bool v = asc_create_mask_b16(PAT_ALL);
    xs[0] = simd_inst::vcvt<float>(simd_inst::vlds_unpack<bfloat16_t>((__ubuf__ bfloat16_t*)(&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[((((3 & ((mix_ub_version_counter_1 % 3) >> 31)) * 20480) + ((mix_ub_version_counter_1 % 3) * 20480)) + (c * 64))])), 0), v, PART_EVEN, MODE_ZEROING);
    vector_bool v_1 = asc_create_mask_b16(PAT_ALL);
    xs[1] = simd_inst::vcvt<float>(simd_inst::vlds_unpack<bfloat16_t>((__ubuf__ bfloat16_t*)(&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[(((((3 & ((mix_ub_version_counter_1 % 3) >> 31)) * 20480) + ((mix_ub_version_counter_1 % 3) * 20480)) + (c * 64)) + 5120)])), 0), v_1, PART_EVEN, MODE_ZEROING);
    vector_bool v_2 = asc_create_mask_b16(PAT_ALL);
    xs[2] = simd_inst::vcvt<float>(simd_inst::vlds_unpack<bfloat16_t>((__ubuf__ bfloat16_t*)(&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[(((((3 & ((mix_ub_version_counter_1 % 3) >> 31)) * 20480) + ((mix_ub_version_counter_1 % 3) * 20480)) + (c * 64)) + 10240)])), 0), v_2, PART_EVEN, MODE_ZEROING);
    vector_bool v_3 = asc_create_mask_b16(PAT_ALL);
    xs[3] = simd_inst::vcvt<float>(simd_inst::vlds_unpack<bfloat16_t>((__ubuf__ bfloat16_t*)(&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[(((((3 & ((mix_ub_version_counter_1 % 3) >> 31)) * 20480) + ((mix_ub_version_counter_1 % 3) * 20480)) + (c * 64)) + 15360)])), 0), v_3, PART_EVEN, MODE_ZEROING);
    vector_bool v_4 = asc_create_mask_b32(PAT_ALL);
    acc = simd_inst::vmul(xs[0], mix_reg[0], v_4, MODE_ZEROING);
    simd_inst::vmula((&(acc)), xs[1], mix_reg[1], v_4, MODE_ZEROING);
    simd_inst::vmula((&(acc)), xs[2], mix_reg[2], v_4, MODE_ZEROING);
    simd_inst::vmula((&(acc)), xs[3], mix_reg[3], v_4, MODE_ZEROING);
    auto val = acc;
    vector_bool v_5 = asc_create_mask_b16(PAT_ALL);
    simd_inst::vsts_pack_b32(simd_inst::vcvt<bfloat16_t>(val, v_5, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING), (__ubuf__ bfloat16_t*)(&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[(((((3 & ((mix_ub_version_counter_1 % 3) >> 31)) * 5120) + ((mix_ub_version_counter_1 % 3) * 5120)) + (c * 64)) + 61440)])), 0, v_5);
  }
}

static __aicore__ void mhc_pre_apply_mix_fwd_asc_kernel(__gm__ float* mix, __gm__ bfloat16_t* o, __gm__ bfloat16_t* x, int32_t num_tokens, int32_t block_idx) {
  __ubuf__ uint8_t *buf_dyn_shmem = (__ubuf__ uint8_t *)0;
  int32_t mix_ub_version_counter_1 = 0;
  asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(0));
  asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(1));
  asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(2));
  asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(0));
  asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(1));
  asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(2));
  mix_ub_version_counter_1 = 0;
  for (int32_t w = 0; w < ((num_tokens + 63) >> 6); ++w) {
    if ((((w * 64) + ((int32_t)block_idx)) / num_tokens) < 1) {
      asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(((3 & ((mix_ub_version_counter_1 % 3) >> 31)) + (mix_ub_version_counter_1 % 3))));
      asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[((((3 & ((mix_ub_version_counter_1 % 3) >> 31)) * 8) + ((mix_ub_version_counter_1 % 3) * 8)) + 38400)]))), (__gm__ uint8_t*)((&(mix[((((((int64_t)w) * (int64_t)64) + ((int64_t)((int32_t)block_idx))) % ((int64_t)num_tokens)) * (int64_t)4)]))), 1, 16, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 16, 16);
      hc_dma::load<1, 40960>((__ubuf__ uint8_t*)((&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[(((3 & ((mix_ub_version_counter_1 % 3) >> 31)) * 20480) + ((mix_ub_version_counter_1 % 3) * 20480))]))), (__gm__ uint8_t*)((&(x[(((((((int64_t)w) * (int64_t)64) + ((int64_t)((int32_t)block_idx))) % ((int64_t)num_tokens)) * (int64_t)20480) + ((((((int64_t)w) * (int64_t)64) + ((int64_t)((int32_t)block_idx))) / ((int64_t)num_tokens)) * (int64_t)5120))]))));
      asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(((3 & ((mix_ub_version_counter_1 % 3) >> 31)) + (mix_ub_version_counter_1 % 3))));
      asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(((3 & ((mix_ub_version_counter_1 % 3) >> 31)) + (mix_ub_version_counter_1 % 3))));
      asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(((3 & ((mix_ub_version_counter_1 % 3) >> 31)) + (mix_ub_version_counter_1 % 3))));
      mhc_pre_apply_mix_fwd_asc_kernel_simd_vf_0(buf_dyn_shmem, mix_ub_version_counter_1);
      asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(((3 & ((mix_ub_version_counter_1 % 3) >> 31)) + (mix_ub_version_counter_1 % 3))));
      asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(((3 & ((mix_ub_version_counter_1 % 3) >> 31)) + (mix_ub_version_counter_1 % 3))));
      asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(((3 & ((mix_ub_version_counter_1 % 3) >> 31)) + (mix_ub_version_counter_1 % 3))));
      hc_dma::store<1, 10240>((__gm__ uint8_t*)((&(o[(((((((int64_t)w) * (int64_t)64) + ((int64_t)((int32_t)block_idx))) % ((int64_t)num_tokens)) * (int64_t)5120) + ((((((int64_t)w) * (int64_t)64) + ((int64_t)((int32_t)block_idx))) / ((int64_t)num_tokens)) * (int64_t)5120))]))), (__ubuf__ uint8_t*)((&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[((((3 & ((mix_ub_version_counter_1 % 3) >> 31)) * 5120) + ((mix_ub_version_counter_1 % 3) * 5120)) + 61440)]))));
      asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(((3 & ((mix_ub_version_counter_1 % 3) >> 31)) + (mix_ub_version_counter_1 % 3))));
      mix_ub_version_counter_1 = (mix_ub_version_counter_1 + 1);
    }
  }
  asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(1));
  asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(2));
  asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(0));
  asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(1));
  asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(2));
}


template <typename T>
static __aicore__ __gm__ T* data(int64_t arg) {
  auto* tensor = reinterpret_cast<__gm__ Tensor*>(arg);
  return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
  mhc_pre_apply_mix_fwd_asc_kernel(data<float>(args[1]), data<bfloat16_t>(args[2]), data<bfloat16_t>(args[0]), args[3], get_block_idx(args));
  asc_sync_pipe(PIPE_ALL);
}

#elif HC_PRE_KERNEL == HC_PRE_PROJECT_32

// Standalone extraction of the DeepInfer CANN device body.
// Retain vector functions, buffer versions, events, and logical block assignment.
#include "tensor.h"
#include "intrinsic.h"
#include "ascend_fp8.h"
#include "nd2nz_copy.h"
#include "simd_inst.h"
#include <pto/pto-inst.hpp>
__simd_vf__ inline void tf32_hc_prenorm_gemm_kernel_kernel_simd_vf_0(__ubuf__ uint8_t* buf_dyn_shmem, int32_t x_ub_version_counter_2, int32_t local_hidden_block_1, int32_t token_stage_2) {
  vector_f32 current_row;
  vector_f32 sqr_sums;
  vector_f32 row_acc;
  __ubuf__ void* nz_ptr = nullptr;
  vector_f32 row_sum;
  vector_bool bf16_mask = asc_create_mask_b16(PAT_ALL);
  vector_bool f32_mask = asc_create_mask_b32(PAT_ALL);
  auto zero_bf16 = simd_inst::vdup<bfloat16_t>(bfloat16_t(0x0p+0f/*0.000000e+00*/), bf16_mask, MODE_ZEROING);
  auto row_indices = simd_inst::vci<float>(float(0x0p+0f/*0.000000e+00*/), INC_ORDER);
  current_row = simd_inst::vdup<float>(float(0x0p+0f/*0.000000e+00*/), f32_mask, MODE_ZEROING);
  auto one = simd_inst::vdup<float>(float(0x1p+0f/*1.000000e+00*/), f32_mask, MODE_ZEROING);
  sqr_sums = simd_inst::vdup<float>(float(0x0p+0f/*0.000000e+00*/), f32_mask, MODE_ZEROING);
  for (int32_t row = 0; row < 32; ++row) {
    row_acc = simd_inst::vdup<float>(float(0x0p+0f/*0.000000e+00*/), f32_mask, MODE_ZEROING);
    nz_ptr = (&(((__ubuf__ float*)buf_dyn_shmem)[(((x_ub_version_counter_2 & 1) * 8448) + (row * 8))]));
    for (int32_t pass_id = 0; pass_id < 2; ++pass_id) {
      auto packed = simd_inst::vlds_norm<bfloat16_t>((__ubuf__ bfloat16_t*)(&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[(((((x_ub_version_counter_2 & 3) * 8192) + (row * 256)) + (pass_id * 128)) + 33792)])), 0);
      auto v = simd_inst::vintlv(zero_bf16, packed);
        vector_bf16 v_ = v.v0;
        vector_bf16 v__1 = v.v0;
      row_acc = simd_inst::vadd(row_acc, simd_inst::vmul((*(vector_f32 *)(&(v_))), (*(vector_f32 *)(&(v__1))), f32_mask, MODE_ZEROING), f32_mask, MODE_ZEROING);
        vector_bf16 v__2 = v.v1;
        vector_bf16 v__3 = v.v1;
      row_acc = simd_inst::vadd(row_acc, simd_inst::vmul((*(vector_f32 *)(&(v__2))), (*(vector_f32 *)(&(v__3))), f32_mask, MODE_ZEROING), f32_mask, MODE_ZEROING);
        vector_bf16 v__4 = v.v0;
      nz_ptr = simd_inst::vsstb((*(vector_f32 *)(&(v__4))), (__ubuf__ float*)nz_ptr, 2162952, f32_mask, POST_UPDATE);
        vector_bf16 v__5 = v.v1;
      nz_ptr = simd_inst::vsstb((*(vector_f32 *)(&(v__5))), (__ubuf__ float*)nz_ptr, 2162952, f32_mask, POST_UPDATE);
    }
    row_sum = simd_inst::vcadd(row_acc, f32_mask, MODE_ZEROING);
    auto row_sum_broadcast = simd_inst::vdupv(row_sum, f32_mask, POS_LOWEST, MODE_ZEROING);
    auto row_mask = simd_inst::vcmp_eq(row_indices, current_row, f32_mask);
    sqr_sums = simd_inst::vsel(row_sum_broadcast, sqr_sums, row_mask);
    current_row = simd_inst::vadd(current_row, one, f32_mask, MODE_ZEROING);
  }
  if (0 < local_hidden_block_1) {
    auto previous = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((token_stage_2 * 64) + 33280)])), 0);
    sqr_sums = simd_inst::vadd(sqr_sums, previous, f32_mask, MODE_ZEROING);
  }
  simd_inst::vsts_norm(sqr_sums, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((token_stage_2 * 64) + 33280)])), 0, f32_mask);
}

static __aicore__ void tf32_hc_prenorm_gemm_kernel_kernel(__gm__ float* fn, __gm__ float* out_mul, __gm__ float* sqrsum, __gm__ bfloat16_t* x, int32_t num_tokens, int32_t block_idx, int32_t subblock) {
  asc_init();
  __cbuf__ uint8_t *buf_dyn_l1 = (__cbuf__ uint8_t *)0;
  __ubuf__ uint8_t *buf_dyn_shmem = (__ubuf__ uint8_t *)0;
  __ca__ float *x_l0 = (__ca__ float *)0;
  __cb__ float *fn_l0 = (__cb__ float *)0;
  __cc__ float *out_mul_l0 = (__cc__ float *)0;
  int32_t x_l0_version_counter_1 = 0;
  int32_t x_ub_version_counter_2 = 0;
  int32_t x_l1_version_counter_3 = 0;
  if ASC_IS_AIC {
    asc_sync_intra_arrive(PIPE_MTE1, 0);
    asc_sync_intra_arrive(PIPE_MTE1, 1);
    asc_sync_intra_arrive(PIPE_MTE1, 2);
    asc_sync_intra_arrive(PIPE_MTE1, 3);
    asc_sync_intra_arrive(PIPE_MTE1, 16);
    asc_sync_intra_arrive(PIPE_MTE1, 17);
    asc_sync_intra_arrive(PIPE_MTE1, 18);
    asc_sync_intra_arrive(PIPE_MTE1, 19);
    asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(0));
    asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(1));
    asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(2));
    asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(3));
    asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));
    asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(1));
    asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(2));
    asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(3));
    x_l0_version_counter_1 = 0;
    x_l1_version_counter_3 = 0;
    asc_enable_hf32();
    asc_set_hf32_round_mode(asc_hf32_round_mode::NEAREST_EVEN);
    for (int32_t chunk_idx = 0; chunk_idx < ((num_tokens + 2047) >> 11); ++chunk_idx) {
      for (int32_t local_hidden_block = 0; local_hidden_block < 5; ++local_hidden_block) {
        asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>((((chunk_idx * 5) + local_hidden_block) & 3)));
        asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(32), 0);
        pto::A5LoadOp<>::TLoadCubeInstr(((__cbuf__ float*)buf_dyn_l1 + (((((chunk_idx * 5) + local_hidden_block) & 3) * 8192) + 65536)), (&(fn[((((int32_t)block_idx) * 1280) + (local_hidden_block * 256))])), 81920, 24, 256, 0);
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>((((chunk_idx * 5) + local_hidden_block) & 3)));
        for (int32_t hidden_mad = 0; hidden_mad < 4; ++hidden_mad) {
          if (hidden_mad == 0) {
            asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(((((chunk_idx * 5) + local_hidden_block) & 1) + 2)));
            asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>((((chunk_idx * 5) + local_hidden_block) & 3)));
          }
          asc_copy_l12l0b(((__cb__ float*)fn_l0 + (((((chunk_idx * 5) + local_hidden_block) & 1) * 8192) + (hidden_mad * 2048))), ((__cbuf__ float*)buf_dyn_l1 + (((((chunk_idx * 5) + local_hidden_block) & 3) * 8192) + 65536)), 0, (hidden_mad * 8), 2, 8, 2, 2);
          if (hidden_mad == 3) {
            asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>((((chunk_idx * 5) + local_hidden_block) & 3)));
          }
        }
        for (int32_t token_stage = 0; token_stage < min(32, max((((num_tokens + 63) >> 6) - (chunk_idx * 32)), 0)); ++token_stage) {
          for (int32_t hidden_mad_1 = 0; hidden_mad_1 < 4; ++hidden_mad_1) {
            if (hidden_mad_1 == 0) {
              asc_sync_intra_wait(PIPE_MTE1, ((x_l1_version_counter_3 & 3) + 20));
              asc_sync_intra_wait(PIPE_MTE1, ((x_l1_version_counter_3 & 3) + 4));
            }
            asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>((x_l0_version_counter_1 & 1)));
            asc_copy_l12l0a(((__ca__ float*)x_l0 + ((x_l0_version_counter_1 & 1) * 4096)), ((__cbuf__ float*)buf_dyn_l1 + ((x_l1_version_counter_3 & 3) * 16384)), 0, (hidden_mad_1 * 8), (((min(((num_tokens - (token_stage * 64)) - (chunk_idx * 2048)), 64) - 1) >> 4) + 1), 8, 4, (((min(((num_tokens - (token_stage * 64)) - (chunk_idx * 2048)), 64) - 1) >> 4) + 1));
            asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>((x_l0_version_counter_1 & 1)));
            if (hidden_mad_1 == 3) {
              asc_sync_intra_arrive(PIPE_MTE1, (x_l1_version_counter_3 & 3));
              asc_sync_intra_arrive(PIPE_MTE1, ((x_l1_version_counter_3 & 3) + 16));
            }
            asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>((x_l0_version_counter_1 & 1)));
            asc_mmad(((__cc__ float*)out_mul_l0 + (token_stage * 2048)), ((__ca__ float*)x_l0 + ((x_l0_version_counter_1 & 1) * 4096)), ((__cb__ float*)fn_l0 + (((((chunk_idx * 5) + local_hidden_block) & 1) * 8192) + (hidden_mad_1 * 2048))), min(((num_tokens - (token_stage * 64)) - (chunk_idx * 2048)), 64), 64, 24, (((local_hidden_block == 4) && (hidden_mad_1 == 3)) ? 3 : 2), 1, 0, ((local_hidden_block == 0) && (hidden_mad_1 == 0)));
            asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>((x_l0_version_counter_1 & 1)));
            if (((token_stage == 31) || ((((num_tokens + 63) >> 6) - (chunk_idx * 32)) <= (token_stage + 1))) && (hidden_mad_1 == 3)) {
              asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(((((chunk_idx * 5) + local_hidden_block) & 1) + 2)));
            }
            x_l0_version_counter_1 = (x_l0_version_counter_1 + 1);
          }
          x_l1_version_counter_3 = (x_l1_version_counter_3 + 1);
        }
      }
      for (int32_t token_stage_1 = 0; token_stage_1 < min(32, max((((num_tokens + 63) >> 6) - (chunk_idx * 32)), 0)); ++token_stage_1) {
        asc_set_l0c_copy_nz_para(1, 0, 0);
        asc_copy_l0c2gm((&(out_mul[(((((int64_t)chunk_idx) * (int64_t)49152) + (((int64_t)token_stage_1) * (int64_t)1536)) + ((((int64_t)((int32_t)block_idx)) * ((int64_t)num_tokens)) * (int64_t)24))])), ((__cc__ float*)out_mul_l0 + (token_stage_1 * 2048)), 24, min(((num_tokens - (token_stage_1 * 64)) - (chunk_idx * 2048)), 64), 24, ((((min(((num_tokens - (token_stage_1 * 64)) - (chunk_idx * 2048)), 64) - 1) >> 4) * 16) + 16), static_cast<asc_store_l2_cache_mode>(0), static_cast<asc_unit_flag_mode>(3), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
      }
    }
    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(0));
    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(1));
    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(2));
    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(3));
    asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));
    asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(1));
    asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(2));
    asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(3));
  }
  if ASC_IS_AIV {
    int32_t sid = subblock;
    asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(0));
    asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(1));
    asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(2));
    asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(3));
    asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(0));
    asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(1));
    asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(2));
    x_ub_version_counter_2 = 0;
    x_l1_version_counter_3 = 0;
    for (int32_t chunk_idx_1 = 0; chunk_idx_1 < ((num_tokens + 2047) >> 11); ++chunk_idx_1) {
      for (int32_t local_hidden_block_1 = 0; local_hidden_block_1 < 5; ++local_hidden_block_1) {
        for (int32_t token_stage_2 = 0; token_stage_2 < min(32, max((((num_tokens + 63) >> 6) - (chunk_idx_1 * 32)), 0)); ++token_stage_2) {
          if ((((chunk_idx_1 * 2048) + (token_stage_2 * 64)) + (sid * 32)) < num_tokens) {
            bfloat16_t __asc_pad_val = bfloat16_t(0x0p+0f/*0.000000e+00*/);
            asc_set_copy_pad_val(*reinterpret_cast<uint16_t*>(&__asc_pad_val));
            asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>((x_ub_version_counter_2 & 3)));
            asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[(((x_ub_version_counter_2 & 3) * 8192) + 33792)]))), (__gm__ uint8_t*)((&(x[(((((((int64_t)chunk_idx_1) * (int64_t)41943040) + (((int64_t)token_stage_2) * (int64_t)1310720)) + (((int64_t)sid) * (int64_t)655360)) + (((int64_t)((int32_t)block_idx)) * (int64_t)1280)) + (((int64_t)local_hidden_block_1) * (int64_t)256))]))), min((((num_tokens - (sid * 32)) - (token_stage_2 * 64)) - (chunk_idx_1 * 2048)), 32), 512, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(4), 40960, 512);
            asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>((x_ub_version_counter_2 & 3)));
          }
          if ((local_hidden_block_1 == 0) && (token_stage_2 == 0)) {
            asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(2));
          }
          if ((((chunk_idx_1 * 2048) + (token_stage_2 * 64)) + (sid * 32)) < num_tokens) {
            asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>((x_ub_version_counter_2 & 1)));
            asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>((x_ub_version_counter_2 & 3)));
            tf32_hc_prenorm_gemm_kernel_kernel_simd_vf_0(buf_dyn_shmem, x_ub_version_counter_2, local_hidden_block_1, token_stage_2);
            asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>((x_ub_version_counter_2 & 1)));
            asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>((x_ub_version_counter_2 & 3)));
          }
          if ((local_hidden_block_1 == 4) && ((token_stage_2 == 31) || ((((num_tokens + 63) >> 6) - (chunk_idx_1 * 32)) <= (token_stage_2 + 1)))) {
            asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(2));
          }
          asc_sync_intra_wait(PIPE_MTE3, (x_l1_version_counter_3 & 3));
          if ((((chunk_idx_1 * 2048) + (token_stage_2 * 64)) + (sid * 32)) < num_tokens) {
            asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>((x_ub_version_counter_2 & 1)));
            asc_copy_ub2l1((__cbuf__ void*)(((__cbuf__ float*)buf_dyn_l1 + (((x_l1_version_counter_3 & 3) * 16384) + (sid * 256)))), (__ubuf__ void*)((&(((__ubuf__ float*)buf_dyn_shmem)[((x_ub_version_counter_2 & 1) * 8448)]))), 32, 32, 1, 32);
          }
          asc_sync_intra_arrive(PIPE_MTE3, (subblock << 4) + ((x_l1_version_counter_3 & 3) + 4));
          if ((((chunk_idx_1 * 2048) + (token_stage_2 * 64)) + (sid * 32)) < num_tokens) {
            asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>((x_ub_version_counter_2 & 1)));
            x_ub_version_counter_2 = (x_ub_version_counter_2 + 1);
          }
          x_l1_version_counter_3 = (x_l1_version_counter_3 + 1);
        }
      }
      for (int32_t token_stage_3 = 0; token_stage_3 < min(32, max((((num_tokens + 63) >> 6) - (chunk_idx_1 * 32)), 0)); ++token_stage_3) {
        if (token_stage_3 == 0) {
          asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(2));
        }
        if ((((chunk_idx_1 * 2048) + (token_stage_3 * 64)) + (sid * 32)) < num_tokens) {
          asc_copy_ub2gm_align((__gm__ uint8_t*)((&(sqrsum[((((((int64_t)chunk_idx_1) * (int64_t)2048) + (((int64_t)token_stage_3) * (int64_t)64)) + (((int64_t)sid) * (int64_t)32)) + (((int64_t)((int32_t)block_idx)) * ((int64_t)num_tokens)))]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[((token_stage_3 * 64) + 33280)]))), 1, (min((((num_tokens - (sid * 32)) - (token_stage_3 * 64)) - (chunk_idx_1 * 2048)), 32) * 4), static_cast<asc_store_l2_cache_mode>(0), (min((((num_tokens - (sid * 32)) - (token_stage_3 * 64)) - (chunk_idx_1 * 2048)), 32) * 4), (min((((num_tokens - (sid * 32)) - (token_stage_3 * 64)) - (chunk_idx_1 * 2048)), 32) * 4));
        }
        if ((token_stage_3 == 31) || ((((num_tokens + 63) >> 6) - (chunk_idx_1 * 32)) <= (token_stage_3 + 1))) {
          asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(2));
        }
      }
    }
    asc_sync_intra_wait(PIPE_MTE3, 0);
    asc_sync_intra_wait(PIPE_MTE3, 1);
    asc_sync_intra_wait(PIPE_MTE3, 2);
    asc_sync_intra_wait(PIPE_MTE3, 3);
    asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(0));
    asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(1));
    asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(2));
    asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(3));
    asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(0));
    asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(1));
    asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(2));
  }
}


template <typename T>
static __aicore__ __gm__ T* data(int64_t arg) {
  auto* tensor = reinterpret_cast<__gm__ Tensor*>(arg);
  return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
  const uint64_t saved_ctrl = get_ctrl();
  int32_t subblock = 0;
#if defined(__DAV_VEC__)
  subblock = get_sub_block_id(args);
#endif
  tf32_hc_prenorm_gemm_kernel_kernel(data<float>(args[1]), data<float>(args[2]), data<float>(args[3]), data<bfloat16_t>(args[0]), args[4], get_block_idx(args), subblock);
  asc_sync_pipe(PIPE_ALL);
  set_ctrl(saved_ctrl);
}

#elif HC_PRE_KERNEL == HC_PRE_PROJECT_128

// Standalone extraction of the DeepInfer CANN device body.
// Retain vector functions, buffer versions, events, and logical block assignment.
#include "tensor.h"
#include "intrinsic.h"
#include "ascend_fp8.h"
#include "nd2nz_copy.h"
#include "simd_inst.h"
#include <pto/pto-inst.hpp>
__simd_vf__ inline void tf32_hc_prenorm_gemm_kernel_kernel_simd_vf_0(__ubuf__ uint8_t* buf_dyn_shmem, int32_t x_ub_version_counter_2, int32_t local_hidden_block_1, int32_t token_stage_2) {
  vector_f32 current_row;
  vector_f32 sqr_sums;
  vector_f32 row_acc;
  __ubuf__ void* nz_ptr = nullptr;
  vector_f32 row_sum;
  vector_bool bf16_mask = asc_create_mask_b16(PAT_ALL);
  vector_bool f32_mask = asc_create_mask_b32(PAT_ALL);
  auto zero_bf16 = simd_inst::vdup<bfloat16_t>(bfloat16_t(0x0p+0f/*0.000000e+00*/), bf16_mask, MODE_ZEROING);
  auto row_indices = simd_inst::vci<float>(float(0x0p+0f/*0.000000e+00*/), INC_ORDER);
  current_row = simd_inst::vdup<float>(float(0x0p+0f/*0.000000e+00*/), f32_mask, MODE_ZEROING);
  auto one = simd_inst::vdup<float>(float(0x1p+0f/*1.000000e+00*/), f32_mask, MODE_ZEROING);
  sqr_sums = simd_inst::vdup<float>(float(0x0p+0f/*0.000000e+00*/), f32_mask, MODE_ZEROING);
  for (int32_t row = 0; row < 32; ++row) {
    row_acc = simd_inst::vdup<float>(float(0x0p+0f/*0.000000e+00*/), f32_mask, MODE_ZEROING);
    nz_ptr = (&(((__ubuf__ float*)buf_dyn_shmem)[(((x_ub_version_counter_2 & 1) * 8448) + (row * 8))]));
    for (int32_t pass_id = 0; pass_id < 2; ++pass_id) {
      auto packed = simd_inst::vlds_norm<bfloat16_t>((__ubuf__ bfloat16_t*)(&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[(((((x_ub_version_counter_2 & 3) * 8192) + (row * 256)) + (pass_id * 128)) + 33792)])), 0);
      auto v = simd_inst::vintlv(zero_bf16, packed);
        vector_bf16 v_ = v.v0;
        vector_bf16 v__1 = v.v0;
      row_acc = simd_inst::vadd(row_acc, simd_inst::vmul((*(vector_f32 *)(&(v_))), (*(vector_f32 *)(&(v__1))), f32_mask, MODE_ZEROING), f32_mask, MODE_ZEROING);
        vector_bf16 v__2 = v.v1;
        vector_bf16 v__3 = v.v1;
      row_acc = simd_inst::vadd(row_acc, simd_inst::vmul((*(vector_f32 *)(&(v__2))), (*(vector_f32 *)(&(v__3))), f32_mask, MODE_ZEROING), f32_mask, MODE_ZEROING);
        vector_bf16 v__4 = v.v0;
      nz_ptr = simd_inst::vsstb((*(vector_f32 *)(&(v__4))), (__ubuf__ float*)nz_ptr, 2162952, f32_mask, POST_UPDATE);
        vector_bf16 v__5 = v.v1;
      nz_ptr = simd_inst::vsstb((*(vector_f32 *)(&(v__5))), (__ubuf__ float*)nz_ptr, 2162952, f32_mask, POST_UPDATE);
    }
    row_sum = simd_inst::vcadd(row_acc, f32_mask, MODE_ZEROING);
    auto row_sum_broadcast = simd_inst::vdupv(row_sum, f32_mask, POS_LOWEST, MODE_ZEROING);
    auto row_mask = simd_inst::vcmp_eq(row_indices, current_row, f32_mask);
    sqr_sums = simd_inst::vsel(row_sum_broadcast, sqr_sums, row_mask);
    current_row = simd_inst::vadd(current_row, one, f32_mask, MODE_ZEROING);
  }
  if (0 < local_hidden_block_1) {
    auto previous = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((token_stage_2 * 64) + 33280)])), 0);
    sqr_sums = simd_inst::vadd(sqr_sums, previous, f32_mask, MODE_ZEROING);
  }
  simd_inst::vsts_norm(sqr_sums, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((token_stage_2 * 64) + 33280)])), 0, f32_mask);
}

static __aicore__ void tf32_hc_prenorm_gemm_kernel_kernel(__gm__ float* fn, __gm__ float* out_mul, __gm__ float* sqrsum, __gm__ bfloat16_t* x, int32_t num_tokens, int32_t block_idx, int32_t subblock) {
  asc_init();
  __cbuf__ uint8_t *buf_dyn_l1 = (__cbuf__ uint8_t *)0;
  __ubuf__ uint8_t *buf_dyn_shmem = (__ubuf__ uint8_t *)0;
  __ca__ float *x_l0 = (__ca__ float *)0;
  __cb__ float *fn_l0 = (__cb__ float *)0;
  __cc__ float *out_mul_l0 = (__cc__ float *)0;
  int32_t x_l0_version_counter_1 = 0;
  int32_t x_ub_version_counter_2 = 0;
  int32_t x_l1_version_counter_3 = 0;
  if ASC_IS_AIC {
    asc_sync_intra_arrive(PIPE_MTE1, 0);
    asc_sync_intra_arrive(PIPE_MTE1, 1);
    asc_sync_intra_arrive(PIPE_MTE1, 2);
    asc_sync_intra_arrive(PIPE_MTE1, 3);
    asc_sync_intra_arrive(PIPE_MTE1, 16);
    asc_sync_intra_arrive(PIPE_MTE1, 17);
    asc_sync_intra_arrive(PIPE_MTE1, 18);
    asc_sync_intra_arrive(PIPE_MTE1, 19);
    asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(0));
    asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(1));
    asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(2));
    asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(3));
    asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));
    asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(1));
    asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(2));
    asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(3));
    x_l0_version_counter_1 = 0;
    x_l1_version_counter_3 = 0;
    asc_enable_hf32();
    asc_set_hf32_round_mode(asc_hf32_round_mode::NEAREST_EVEN);
    for (int32_t chunk_idx = 0; chunk_idx < ((num_tokens + 4095) >> 12); ++chunk_idx) {
      for (int32_t local_hidden_block = 0; local_hidden_block < 5; ++local_hidden_block) {
        asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>((((chunk_idx * 5) + local_hidden_block) & 3)));
        asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(32), 0);
        pto::A5LoadOp<>::TLoadCubeInstr(((__cbuf__ float*)buf_dyn_l1 + (((((chunk_idx * 5) + local_hidden_block) & 3) * 8192) + 65536)), (&(fn[(((((int32_t)block_idx) >> 1) * 1280) + (local_hidden_block * 256))])), 81920, 24, 256, 0);
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>((((chunk_idx * 5) + local_hidden_block) & 3)));
        for (int32_t hidden_mad = 0; hidden_mad < 4; ++hidden_mad) {
          if (hidden_mad == 0) {
            asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(((((chunk_idx * 5) + local_hidden_block) & 1) + 2)));
            asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>((((chunk_idx * 5) + local_hidden_block) & 3)));
          }
          asc_copy_l12l0b(((__cb__ float*)fn_l0 + (((((chunk_idx * 5) + local_hidden_block) & 1) * 8192) + (hidden_mad * 2048))), ((__cbuf__ float*)buf_dyn_l1 + (((((chunk_idx * 5) + local_hidden_block) & 3) * 8192) + 65536)), 0, (hidden_mad * 8), 2, 8, 2, 2);
          if (hidden_mad == 3) {
            asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(((((chunk_idx * 5) + local_hidden_block) & 1) + 2)));
            asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>((((chunk_idx * 5) + local_hidden_block) & 3)));
          }
        }
        asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(((((chunk_idx * 5) + local_hidden_block) & 1) + 2)));
        for (int32_t token_stage = 0; token_stage < min(32, max(((((((num_tokens + 63) >> 6) + 1) - (((int32_t)block_idx) & 1)) >> 1) - (chunk_idx * 32)), 0)); ++token_stage) {
          for (int32_t hidden_mad_1 = 0; hidden_mad_1 < 4; ++hidden_mad_1) {
            if (hidden_mad_1 == 0) {
              asc_sync_intra_wait(PIPE_MTE1, ((x_l1_version_counter_3 & 3) + 20));
              asc_sync_intra_wait(PIPE_MTE1, ((x_l1_version_counter_3 & 3) + 4));
            }
            asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>((x_l0_version_counter_1 & 1)));
            asc_copy_l12l0a(((__ca__ float*)x_l0 + ((x_l0_version_counter_1 & 1) * 4096)), ((__cbuf__ float*)buf_dyn_l1 + ((x_l1_version_counter_3 & 3) * 16384)), 0, (hidden_mad_1 * 8), (((min((((num_tokens - ((((int32_t)block_idx) & 1) * 64)) - (token_stage * 128)) - (chunk_idx * 4096)), 64) - 1) >> 4) + 1), 8, 4, (((min((((num_tokens - ((((int32_t)block_idx) & 1) * 64)) - (token_stage * 128)) - (chunk_idx * 4096)), 64) - 1) >> 4) + 1));
            asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>((x_l0_version_counter_1 & 1)));
            if (hidden_mad_1 == 3) {
              asc_sync_intra_arrive(PIPE_MTE1, (x_l1_version_counter_3 & 3));
              asc_sync_intra_arrive(PIPE_MTE1, ((x_l1_version_counter_3 & 3) + 16));
            }
            asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>((x_l0_version_counter_1 & 1)));
            asc_mmad(((__cc__ float*)out_mul_l0 + (token_stage * 2048)), ((__ca__ float*)x_l0 + ((x_l0_version_counter_1 & 1) * 4096)), ((__cb__ float*)fn_l0 + (((((chunk_idx * 5) + local_hidden_block) & 1) * 8192) + (hidden_mad_1 * 2048))), min((((num_tokens - ((((int32_t)block_idx) & 1) * 64)) - (token_stage * 128)) - (chunk_idx * 4096)), 64), 64, 24, (((local_hidden_block == 4) && (hidden_mad_1 == 3)) ? 3 : 2), 1, 0, ((local_hidden_block == 0) && (hidden_mad_1 == 0)));
            asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>((x_l0_version_counter_1 & 1)));
            x_l0_version_counter_1 = (x_l0_version_counter_1 + 1);
          }
          x_l1_version_counter_3 = (x_l1_version_counter_3 + 1);
        }
        asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(((((chunk_idx * 5) + local_hidden_block) & 1) + 2)));
      }
      for (int32_t token_stage_1 = 0; token_stage_1 < min(32, max(((((((num_tokens + 63) >> 6) + 1) - (((int32_t)block_idx) & 1)) >> 1) - (chunk_idx * 32)), 0)); ++token_stage_1) {
        asc_set_l0c_copy_nz_para(1, 0, 0);
        asc_copy_l0c2gm((&(out_mul[((((((int64_t)chunk_idx) * (int64_t)98304) + (((int64_t)token_stage_1) * (int64_t)3072)) + ((((int64_t)((int32_t)block_idx)) & (int64_t)1) * (int64_t)1536)) + (((((int64_t)((int32_t)block_idx)) >> (int64_t)1) * ((int64_t)num_tokens)) * (int64_t)24))])), ((__cc__ float*)out_mul_l0 + (token_stage_1 * 2048)), 24, min((((num_tokens - ((((int32_t)block_idx) & 1) * 64)) - (token_stage_1 * 128)) - (chunk_idx * 4096)), 64), 24, ((((min((((num_tokens - ((((int32_t)block_idx) & 1) * 64)) - (token_stage_1 * 128)) - (chunk_idx * 4096)), 64) - 1) >> 4) * 16) + 16), static_cast<asc_store_l2_cache_mode>(0), static_cast<asc_unit_flag_mode>(3), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
      }
    }
    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(0));
    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(1));
    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(2));
    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(3));
    asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));
    asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(1));
    asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(2));
    asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(3));
  }
  if ASC_IS_AIV {
    int32_t sid = subblock;
    asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(0));
    asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(1));
    asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(2));
    asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(3));
    asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(0));
    asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(1));
    asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(2));
    x_ub_version_counter_2 = 0;
    x_l1_version_counter_3 = 0;
    for (int32_t chunk_idx_1 = 0; chunk_idx_1 < ((num_tokens + 4095) >> 12); ++chunk_idx_1) {
      for (int32_t local_hidden_block_1 = 0; local_hidden_block_1 < 5; ++local_hidden_block_1) {
        if (local_hidden_block_1 == 0) {
          asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(2));
        }
        for (int32_t token_stage_2 = 0; token_stage_2 < min(32, max(((((((num_tokens + 63) >> 6) + 1) - (((int32_t)block_idx) & 1)) >> 1) - (chunk_idx_1 * 32)), 0)); ++token_stage_2) {
          if (((((chunk_idx_1 * 4096) + (token_stage_2 * 128)) + ((((int32_t)block_idx) & 1) * 64)) + (sid * 32)) < num_tokens) {
            bfloat16_t __asc_pad_val = bfloat16_t(0x0p+0f/*0.000000e+00*/);
            asc_set_copy_pad_val(*reinterpret_cast<uint16_t*>(&__asc_pad_val));
            asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>((x_ub_version_counter_2 & 3)));
            asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[(((x_ub_version_counter_2 & 3) * 8192) + 33792)]))), (__gm__ uint8_t*)((&(x[((((((((int64_t)chunk_idx_1) * (int64_t)83886080) + (((int64_t)token_stage_2) * (int64_t)2621440)) + ((((int64_t)((int32_t)block_idx)) & (int64_t)1) * (int64_t)1310720)) + (((int64_t)sid) * (int64_t)655360)) + ((((int64_t)((int32_t)block_idx)) >> (int64_t)1) * (int64_t)1280)) + (((int64_t)local_hidden_block_1) * (int64_t)256))]))), min(((((num_tokens - (sid * 32)) - ((((int32_t)block_idx) & 1) * 64)) - (token_stage_2 * 128)) - (chunk_idx_1 * 4096)), 32), 512, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(4), 40960, 512);
            asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>((x_ub_version_counter_2 & 3)));
            asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>((x_ub_version_counter_2 & 1)));
            asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>((x_ub_version_counter_2 & 3)));
            tf32_hc_prenorm_gemm_kernel_kernel_simd_vf_0(buf_dyn_shmem, x_ub_version_counter_2, local_hidden_block_1, token_stage_2);
            asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>((x_ub_version_counter_2 & 1)));
            asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>((x_ub_version_counter_2 & 3)));
          }
          asc_sync_intra_wait(PIPE_MTE3, (x_l1_version_counter_3 & 3));
          if (((((chunk_idx_1 * 4096) + (token_stage_2 * 128)) + ((((int32_t)block_idx) & 1) * 64)) + (sid * 32)) < num_tokens) {
            asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>((x_ub_version_counter_2 & 1)));
            asc_copy_ub2l1((__cbuf__ void*)(((__cbuf__ float*)buf_dyn_l1 + (((x_l1_version_counter_3 & 3) * 16384) + (sid * 256)))), (__ubuf__ void*)((&(((__ubuf__ float*)buf_dyn_shmem)[((x_ub_version_counter_2 & 1) * 8448)]))), 32, 32, 1, 32);
          }
          asc_sync_intra_arrive(PIPE_MTE3, (subblock << 4) + ((x_l1_version_counter_3 & 3) + 4));
          if (((((chunk_idx_1 * 4096) + (token_stage_2 * 128)) + ((((int32_t)block_idx) & 1) * 64)) + (sid * 32)) < num_tokens) {
            asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>((x_ub_version_counter_2 & 1)));
            x_ub_version_counter_2 = (x_ub_version_counter_2 + 1);
          }
          x_l1_version_counter_3 = (x_l1_version_counter_3 + 1);
        }
        if (local_hidden_block_1 == 4) {
          asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(2));
        }
      }
      asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(2));
      for (int32_t token_stage_3 = 0; token_stage_3 < min(32, max(((((((num_tokens + 63) >> 6) + 1) - (((int32_t)block_idx) & 1)) >> 1) - (chunk_idx_1 * 32)), 0)); ++token_stage_3) {
        if (((((chunk_idx_1 * 4096) + (token_stage_3 * 128)) + ((((int32_t)block_idx) & 1) * 64)) + (sid * 32)) < num_tokens) {
          asc_copy_ub2gm_align((__gm__ uint8_t*)((&(sqrsum[(((((((int64_t)chunk_idx_1) * (int64_t)4096) + (((int64_t)token_stage_3) * (int64_t)128)) + ((((int64_t)((int32_t)block_idx)) & (int64_t)1) * (int64_t)64)) + (((int64_t)sid) * (int64_t)32)) + ((((int64_t)((int32_t)block_idx)) >> (int64_t)1) * ((int64_t)num_tokens)))]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[((token_stage_3 * 64) + 33280)]))), 1, (min(((((num_tokens - (sid * 32)) - ((((int32_t)block_idx) & 1) * 64)) - (token_stage_3 * 128)) - (chunk_idx_1 * 4096)), 32) * 4), static_cast<asc_store_l2_cache_mode>(0), (min(((((num_tokens - (sid * 32)) - ((((int32_t)block_idx) & 1) * 64)) - (token_stage_3 * 128)) - (chunk_idx_1 * 4096)), 32) * 4), (min(((((num_tokens - (sid * 32)) - ((((int32_t)block_idx) & 1) * 64)) - (token_stage_3 * 128)) - (chunk_idx_1 * 4096)), 32) * 4));
        }
      }
      asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(2));
    }
    asc_sync_intra_wait(PIPE_MTE3, 0);
    asc_sync_intra_wait(PIPE_MTE3, 1);
    asc_sync_intra_wait(PIPE_MTE3, 2);
    asc_sync_intra_wait(PIPE_MTE3, 3);
    asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(0));
    asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(1));
    asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(2));
    asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(3));
    asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(0));
    asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(1));
    asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(2));
  }
}


template <typename T>
static __aicore__ __gm__ T* data(int64_t arg) {
  auto* tensor = reinterpret_cast<__gm__ Tensor*>(arg);
  return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
  const uint64_t saved_ctrl = get_ctrl();
  int32_t subblock = 0;
#if defined(__DAV_VEC__)
  subblock = get_sub_block_id(args);
#endif
  tf32_hc_prenorm_gemm_kernel_kernel(data<float>(args[1]), data<float>(args[2]), data<float>(args[3]), data<bfloat16_t>(args[0]), args[4], get_block_idx(args), subblock);
  asc_sync_pipe(PIPE_ALL);
  set_ctrl(saved_ctrl);
}

#elif HC_PRE_KERNEL == HC_PRE_PROJECT_256

// Standalone extraction of the DeepInfer CANN device body.
// Retain vector functions, buffer versions, events, and logical block assignment.
#include "tensor.h"
#include "intrinsic.h"
#include "ascend_fp8.h"
#include "nd2nz_copy.h"
#include "simd_inst.h"
#include <pto/pto-inst.hpp>
__simd_vf__ inline void tf32_hc_prenorm_gemm_kernel_kernel_simd_vf_0(__ubuf__ uint8_t* buf_dyn_shmem, int32_t x_ub_version_counter_2, int32_t local_hidden_block_1, int32_t token_stage_2) {
  vector_f32 current_row;
  vector_f32 sqr_sums;
  vector_f32 row_acc;
  __ubuf__ void* nz_ptr = nullptr;
  vector_f32 row_sum;
  vector_bool bf16_mask = asc_create_mask_b16(PAT_ALL);
  vector_bool f32_mask = asc_create_mask_b32(PAT_ALL);
  auto zero_bf16 = simd_inst::vdup<bfloat16_t>(bfloat16_t(0x0p+0f/*0.000000e+00*/), bf16_mask, MODE_ZEROING);
  auto row_indices = simd_inst::vci<float>(float(0x0p+0f/*0.000000e+00*/), INC_ORDER);
  current_row = simd_inst::vdup<float>(float(0x0p+0f/*0.000000e+00*/), f32_mask, MODE_ZEROING);
  auto one = simd_inst::vdup<float>(float(0x1p+0f/*1.000000e+00*/), f32_mask, MODE_ZEROING);
  sqr_sums = simd_inst::vdup<float>(float(0x0p+0f/*0.000000e+00*/), f32_mask, MODE_ZEROING);
  for (int32_t row = 0; row < 64; ++row) {
    row_acc = simd_inst::vdup<float>(float(0x0p+0f/*0.000000e+00*/), f32_mask, MODE_ZEROING);
    nz_ptr = (&(((__ubuf__ float*)buf_dyn_shmem)[(((x_ub_version_counter_2 & 1) * 16640) + (row * 8))]));
    for (int32_t pass_id = 0; pass_id < 2; ++pass_id) {
      auto packed = simd_inst::vlds_norm<bfloat16_t>((__ubuf__ bfloat16_t*)(&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[((((((3 & ((x_ub_version_counter_2 % 3) >> 31)) * 16384) + ((x_ub_version_counter_2 % 3) * 16384)) + (row * 256)) + (pass_id * 128)) + 66560)])), 0);
      auto v = simd_inst::vintlv(zero_bf16, packed);
        vector_bf16 v_ = v.v0;
        vector_bf16 v__1 = v.v0;
      row_acc = simd_inst::vadd(row_acc, simd_inst::vmul((*(vector_f32 *)(&(v_))), (*(vector_f32 *)(&(v__1))), f32_mask, MODE_ZEROING), f32_mask, MODE_ZEROING);
        vector_bf16 v__2 = v.v1;
        vector_bf16 v__3 = v.v1;
      row_acc = simd_inst::vadd(row_acc, simd_inst::vmul((*(vector_f32 *)(&(v__2))), (*(vector_f32 *)(&(v__3))), f32_mask, MODE_ZEROING), f32_mask, MODE_ZEROING);
        vector_bf16 v__4 = v.v0;
      nz_ptr = simd_inst::vsstb((*(vector_f32 *)(&(v__4))), (__ubuf__ float*)nz_ptr, 4260360, f32_mask, POST_UPDATE);
        vector_bf16 v__5 = v.v1;
      nz_ptr = simd_inst::vsstb((*(vector_f32 *)(&(v__5))), (__ubuf__ float*)nz_ptr, 4260360, f32_mask, POST_UPDATE);
    }
    row_sum = simd_inst::vcadd(row_acc, f32_mask, MODE_ZEROING);
    auto row_sum_broadcast = simd_inst::vdupv(row_sum, f32_mask, POS_LOWEST, MODE_ZEROING);
    auto row_mask = simd_inst::vcmp_eq(row_indices, current_row, f32_mask);
    sqr_sums = simd_inst::vsel(row_sum_broadcast, sqr_sums, row_mask);
    current_row = simd_inst::vadd(current_row, one, f32_mask, MODE_ZEROING);
  }
  if (0 < local_hidden_block_1) {
    auto previous = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((token_stage_2 * 64) + 57856)])), 0);
    sqr_sums = simd_inst::vadd(sqr_sums, previous, f32_mask, MODE_ZEROING);
  }
  simd_inst::vsts_norm(sqr_sums, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((token_stage_2 * 64) + 57856)])), 0, f32_mask);
}

static __aicore__ void tf32_hc_prenorm_gemm_kernel_kernel(__gm__ float* fn, __gm__ float* out_mul, __gm__ float* sqrsum, __gm__ bfloat16_t* x, int32_t num_tokens, int32_t block_idx, int32_t subblock) {
  asc_init();
  __cbuf__ uint8_t *buf_dyn_l1 = (__cbuf__ uint8_t *)0;
  __ubuf__ uint8_t *buf_dyn_shmem = (__ubuf__ uint8_t *)0;
  __ca__ float *x_l0 = (__ca__ float *)0;
  __cb__ float *fn_l0 = (__cb__ float *)0;
  __cc__ float *out_mul_l0 = (__cc__ float *)0;
  int32_t x_l0_version_counter_1 = 0;
  int32_t x_ub_version_counter_2 = 0;
  int32_t x_l1_version_counter_3 = 0;
  if ASC_IS_AIC {
    asc_sync_intra_arrive(PIPE_MTE1, 0);
    asc_sync_intra_arrive(PIPE_MTE1, 1);
    asc_sync_intra_arrive(PIPE_MTE1, 2);
    asc_sync_intra_arrive(PIPE_MTE1, 16);
    asc_sync_intra_arrive(PIPE_MTE1, 17);
    asc_sync_intra_arrive(PIPE_MTE1, 18);
    asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));
    asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(1));
    asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(2));
    asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(3));
    asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(0));
    asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(1));
    x_l0_version_counter_1 = 0;
    x_l1_version_counter_3 = 0;
    asc_enable_hf32();
    asc_set_hf32_round_mode(asc_hf32_round_mode::NEAREST_EVEN);
    for (int32_t chunk_idx = 0; chunk_idx < ((num_tokens + 4095) >> 12); ++chunk_idx) {
      for (int32_t local_hidden_block = 0; local_hidden_block < 5; ++local_hidden_block) {
        asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>((((chunk_idx * 5) + local_hidden_block) & 1)));
        asc_set_gm2l1_nz_para(1, 1, static_cast<uint16_t>(32), 0);
        pto::A5LoadOp<>::TLoadCubeInstr(((__cbuf__ float*)buf_dyn_l1 + (((((chunk_idx * 5) + local_hidden_block) & 1) * 8192) + 98304)), (&(fn[(((((int32_t)block_idx) >> 1) * 1280) + (local_hidden_block * 256))])), 81920, 24, 256, 0);
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>((((chunk_idx * 5) + local_hidden_block) & 1)));
        for (int32_t hidden_mad = 0; hidden_mad < 4; ++hidden_mad) {
          if (hidden_mad == 0) {
            asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(((((chunk_idx * 5) + local_hidden_block) & 1) + 2)));
            asc_sync_wait(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>((((chunk_idx * 5) + local_hidden_block) & 1)));
          }
          asc_copy_l12l0b(((__cb__ float*)fn_l0 + (((((chunk_idx * 5) + local_hidden_block) & 1) * 8192) + (hidden_mad * 2048))), ((__cbuf__ float*)buf_dyn_l1 + (((((chunk_idx * 5) + local_hidden_block) & 1) * 8192) + 98304)), 0, (hidden_mad * 8), 2, 8, 2, 2);
          if (hidden_mad == 3) {
            asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>(((((chunk_idx * 5) + local_hidden_block) & 1) + 2)));
            asc_sync_notify(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>((((chunk_idx * 5) + local_hidden_block) & 1)));
          }
        }
        asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>(((((chunk_idx * 5) + local_hidden_block) & 1) + 2)));
        for (int32_t token_stage = 0; token_stage < min(16, max(((((((num_tokens + 127) >> 7) + 1) - (((int32_t)block_idx) & 1)) >> 1) - (chunk_idx * 16)), 0)); ++token_stage) {
          for (int32_t hidden_mad_1 = 0; hidden_mad_1 < 4; ++hidden_mad_1) {
            if (hidden_mad_1 == 0) {
              asc_sync_intra_wait(PIPE_MTE1, (((3 & ((x_l1_version_counter_3 % 3) >> 31)) + (x_l1_version_counter_3 % 3)) + 19));
              asc_sync_intra_wait(PIPE_MTE1, (((3 & ((x_l1_version_counter_3 % 3) >> 31)) + (x_l1_version_counter_3 % 3)) + 3));
            }
            asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>((x_l0_version_counter_1 & 1)));
            asc_copy_l12l0a(((__ca__ float*)x_l0 + ((x_l0_version_counter_1 & 1) * 8192)), ((__cbuf__ float*)buf_dyn_l1 + (((3 & ((x_l1_version_counter_3 % 3) >> 31)) * 32768) + ((x_l1_version_counter_3 % 3) * 32768))), 0, (hidden_mad_1 * 8), (((min((((num_tokens - ((((int32_t)block_idx) & 1) * 128)) - (token_stage * 256)) - (chunk_idx * 4096)), 128) - 1) >> 4) + 1), 8, 8, (((min((((num_tokens - ((((int32_t)block_idx) & 1) * 128)) - (token_stage * 256)) - (chunk_idx * 4096)), 128) - 1) >> 4) + 1));
            asc_sync_notify(PIPE_MTE1, PIPE_M, static_cast<event_t>((x_l0_version_counter_1 & 1)));
            if (hidden_mad_1 == 3) {
              asc_sync_intra_arrive(PIPE_MTE1, ((3 & ((x_l1_version_counter_3 % 3) >> 31)) + (x_l1_version_counter_3 % 3)));
              asc_sync_intra_arrive(PIPE_MTE1, (((3 & ((x_l1_version_counter_3 % 3) >> 31)) + (x_l1_version_counter_3 % 3)) + 16));
            }
            asc_sync_wait(PIPE_MTE1, PIPE_M, static_cast<event_t>((x_l0_version_counter_1 & 1)));
            asc_mmad(((__cc__ float*)out_mul_l0 + (token_stage * 4096)), ((__ca__ float*)x_l0 + ((x_l0_version_counter_1 & 1) * 8192)), ((__cb__ float*)fn_l0 + (((((chunk_idx * 5) + local_hidden_block) & 1) * 8192) + (hidden_mad_1 * 2048))), min((((num_tokens - ((((int32_t)block_idx) & 1) * 128)) - (token_stage * 256)) - (chunk_idx * 4096)), 128), 64, 24, (((local_hidden_block == 4) && (hidden_mad_1 == 3)) ? 3 : 2), 1, 0, ((local_hidden_block == 0) && (hidden_mad_1 == 0)));
            asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>((x_l0_version_counter_1 & 1)));
            x_l0_version_counter_1 = (x_l0_version_counter_1 + 1);
          }
          x_l1_version_counter_3 = (x_l1_version_counter_3 + 1);
        }
        asc_sync_notify(PIPE_M, PIPE_MTE1, static_cast<event_t>(((((chunk_idx * 5) + local_hidden_block) & 1) + 2)));
      }
      for (int32_t token_stage_1 = 0; token_stage_1 < min(16, max(((((((num_tokens + 127) >> 7) + 1) - (((int32_t)block_idx) & 1)) >> 1) - (chunk_idx * 16)), 0)); ++token_stage_1) {
        asc_set_l0c_copy_nz_para(1, 0, 0);
        asc_copy_l0c2gm((&(out_mul[((((((int64_t)chunk_idx) * (int64_t)98304) + (((int64_t)token_stage_1) * (int64_t)6144)) + ((((int64_t)((int32_t)block_idx)) & (int64_t)1) * (int64_t)3072)) + (((((int64_t)((int32_t)block_idx)) >> (int64_t)1) * ((int64_t)num_tokens)) * (int64_t)24))])), ((__cc__ float*)out_mul_l0 + (token_stage_1 * 4096)), 24, min((((num_tokens - ((((int32_t)block_idx) & 1) * 128)) - (token_stage_1 * 256)) - (chunk_idx * 4096)), 128), 24, ((((min((((num_tokens - ((((int32_t)block_idx) & 1) * 128)) - (token_stage_1 * 256)) - (chunk_idx * 4096)), 128) - 1) >> 4) * 16) + 16), static_cast<asc_store_l2_cache_mode>(0), static_cast<asc_unit_flag_mode>(3), static_cast<asc_quant_mode>(0), static_cast<asc_relu_pre_mode>(0), 0, 1, 0, 0);
      }
    }
    asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(0));
    asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(1));
    asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(2));
    asc_sync_wait(PIPE_M, PIPE_MTE1, static_cast<event_t>(3));
    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(0));
    asc_sync_wait(PIPE_MTE1, PIPE_MTE2, static_cast<event_t>(1));
  }
  if ASC_IS_AIV {
    int32_t sid = subblock;
    asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(0));
    asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(1));
    asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(2));
    asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(0));
    asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(1));
    asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(2));
    x_ub_version_counter_2 = 0;
    x_l1_version_counter_3 = 0;
    for (int32_t chunk_idx_1 = 0; chunk_idx_1 < ((num_tokens + 4095) >> 12); ++chunk_idx_1) {
      for (int32_t local_hidden_block_1 = 0; local_hidden_block_1 < 5; ++local_hidden_block_1) {
        if (local_hidden_block_1 == 0) {
          asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(2));
        }
        for (int32_t token_stage_2 = 0; token_stage_2 < min(16, max(((((((num_tokens + 127) >> 7) + 1) - (((int32_t)block_idx) & 1)) >> 1) - (chunk_idx_1 * 16)), 0)); ++token_stage_2) {
          if (((((chunk_idx_1 * 4096) + (token_stage_2 * 256)) + ((((int32_t)block_idx) & 1) * 128)) + (sid * 64)) < num_tokens) {
            bfloat16_t __asc_pad_val = bfloat16_t(0x0p+0f/*0.000000e+00*/);
            asc_set_copy_pad_val(*reinterpret_cast<uint16_t*>(&__asc_pad_val));
            asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(((3 & ((x_ub_version_counter_2 % 3) >> 31)) + (x_ub_version_counter_2 % 3))));
            asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[((((3 & ((x_ub_version_counter_2 % 3) >> 31)) * 16384) + ((x_ub_version_counter_2 % 3) * 16384)) + 66560)]))), (__gm__ uint8_t*)((&(x[((((((((int64_t)chunk_idx_1) * (int64_t)83886080) + (((int64_t)token_stage_2) * (int64_t)5242880)) + ((((int64_t)((int32_t)block_idx)) & (int64_t)1) * (int64_t)2621440)) + (((int64_t)sid) * (int64_t)1310720)) + ((((int64_t)((int32_t)block_idx)) >> (int64_t)1) * (int64_t)1280)) + (((int64_t)local_hidden_block_1) * (int64_t)256))]))), min(((((num_tokens - (sid * 64)) - ((((int32_t)block_idx) & 1) * 128)) - (token_stage_2 * 256)) - (chunk_idx_1 * 4096)), 64), 512, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(4), 40960, 512);
            asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(((3 & ((x_ub_version_counter_2 % 3) >> 31)) + (x_ub_version_counter_2 % 3))));
            asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>((x_ub_version_counter_2 & 1)));
            asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(((3 & ((x_ub_version_counter_2 % 3) >> 31)) + (x_ub_version_counter_2 % 3))));
            tf32_hc_prenorm_gemm_kernel_kernel_simd_vf_0(buf_dyn_shmem, x_ub_version_counter_2, local_hidden_block_1, token_stage_2);
            asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>((x_ub_version_counter_2 & 1)));
            asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(((3 & ((x_ub_version_counter_2 % 3) >> 31)) + (x_ub_version_counter_2 % 3))));
          }
          asc_sync_intra_wait(PIPE_MTE3, ((3 & ((x_l1_version_counter_3 % 3) >> 31)) + (x_l1_version_counter_3 % 3)));
          if (((((chunk_idx_1 * 4096) + (token_stage_2 * 256)) + ((((int32_t)block_idx) & 1) * 128)) + (sid * 64)) < num_tokens) {
            asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>((x_ub_version_counter_2 & 1)));
            asc_copy_ub2l1((__cbuf__ void*)(((__cbuf__ float*)buf_dyn_l1 + ((((3 & ((x_l1_version_counter_3 % 3) >> 31)) * 32768) + ((x_l1_version_counter_3 % 3) * 32768)) + (sid * 512)))), (__ubuf__ void*)((&(((__ubuf__ float*)buf_dyn_shmem)[((x_ub_version_counter_2 & 1) * 16640)]))), 32, 64, 1, 64);
          }
          asc_sync_intra_arrive(PIPE_MTE3, (subblock << 4) + (((3 & ((x_l1_version_counter_3 % 3) >> 31)) + (x_l1_version_counter_3 % 3)) + 3));
          if (((((chunk_idx_1 * 4096) + (token_stage_2 * 256)) + ((((int32_t)block_idx) & 1) * 128)) + (sid * 64)) < num_tokens) {
            asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>((x_ub_version_counter_2 & 1)));
            x_ub_version_counter_2 = (x_ub_version_counter_2 + 1);
          }
          x_l1_version_counter_3 = (x_l1_version_counter_3 + 1);
        }
        if (local_hidden_block_1 == 4) {
          asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(2));
        }
      }
      asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(2));
      for (int32_t token_stage_3 = 0; token_stage_3 < min(16, max(((((((num_tokens + 127) >> 7) + 1) - (((int32_t)block_idx) & 1)) >> 1) - (chunk_idx_1 * 16)), 0)); ++token_stage_3) {
        if (((((chunk_idx_1 * 4096) + (token_stage_3 * 256)) + ((((int32_t)block_idx) & 1) * 128)) + (sid * 64)) < num_tokens) {
          asc_copy_ub2gm_align((__gm__ uint8_t*)((&(sqrsum[(((((((int64_t)chunk_idx_1) * (int64_t)4096) + (((int64_t)token_stage_3) * (int64_t)256)) + ((((int64_t)((int32_t)block_idx)) & (int64_t)1) * (int64_t)128)) + (((int64_t)sid) * (int64_t)64)) + ((((int64_t)((int32_t)block_idx)) >> (int64_t)1) * ((int64_t)num_tokens)))]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[((token_stage_3 * 64) + 57856)]))), 1, (min(((((num_tokens - (sid * 64)) - ((((int32_t)block_idx) & 1) * 128)) - (token_stage_3 * 256)) - (chunk_idx_1 * 4096)), 64) * 4), static_cast<asc_store_l2_cache_mode>(0), (min(((((num_tokens - (sid * 64)) - ((((int32_t)block_idx) & 1) * 128)) - (token_stage_3 * 256)) - (chunk_idx_1 * 4096)), 64) * 4), (min(((((num_tokens - (sid * 64)) - ((((int32_t)block_idx) & 1) * 128)) - (token_stage_3 * 256)) - (chunk_idx_1 * 4096)), 64) * 4));
        }
      }
      asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(2));
    }
    asc_sync_intra_wait(PIPE_MTE3, 0);
    asc_sync_intra_wait(PIPE_MTE3, 1);
    asc_sync_intra_wait(PIPE_MTE3, 2);
    asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(0));
    asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(1));
    asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(2));
    asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(0));
    asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(1));
    asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(2));
  }
}


template <typename T>
static __aicore__ __gm__ T* data(int64_t arg) {
  auto* tensor = reinterpret_cast<__gm__ Tensor*>(arg);
  return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
  const uint64_t saved_ctrl = get_ctrl();
  int32_t subblock = 0;
#if defined(__DAV_VEC__)
  subblock = get_sub_block_id(args);
#endif
  tf32_hc_prenorm_gemm_kernel_kernel(data<float>(args[1]), data<float>(args[2]), data<float>(args[3]), data<bfloat16_t>(args[0]), args[4], get_block_idx(args), subblock);
  asc_sync_pipe(PIPE_ALL);
  set_ctrl(saved_ctrl);
}

#elif HC_PRE_KERNEL == HC_PRE_REDUCE

// Standalone extraction of the DeepInfer CANN device body.
// Retain vector functions, buffer versions, events, and logical block assignment.
#include "tensor.h"
#include "intrinsic.h"
#include "ascend_fp8.h"
#include "simd_inst.h"
__simd_vf__ inline void mhc_reduce_partials_and_rmsnorm_fwd_asc_kernel_simd_vf_0(__ubuf__ uint8_t* buf_dyn_shmem) {
  vector_bool mask_full = asc_create_mask_b32(PAT_ALL);
  auto zero = simd_inst::vdup<float>(float(0x0p+0f/*0.000000e+00*/), mask_full, MODE_ZEROING);
  simd_inst::vsts_norm(zero, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[21504])), 0, mask_full);
  simd_inst::vsts_norm(zero, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[21568])), 0, mask_full);
  simd_inst::vsts_norm(zero, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[21632])), 0, mask_full);
  simd_inst::vsts_norm(zero, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[21696])), 0, mask_full);
  simd_inst::vsts_norm(zero, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[21760])), 0, mask_full);
  simd_inst::vsts_norm(zero, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[21824])), 0, mask_full);
  simd_inst::vsts_norm(zero, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[22656])), 0, mask_full);
  simd_inst::mem_bar(VST_VLD);
}

__simd_vf__ inline void mhc_reduce_partials_and_rmsnorm_fwd_asc_kernel_simd_vf_1(__ubuf__ uint8_t* buf_dyn_shmem, int32_t mul_ub_version_counter_1) {
  vector_f32 acc[6];
  vector_f32 acc_sq;
  vector_bool mask_full = asc_create_mask_b32(PAT_ALL);
  vector_bool mask_token = asc_create_mask_b32(PAT_VL16);
  acc[0] = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[21504])), 0);
  acc[1] = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[21568])), 0);
  acc[2] = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[21632])), 0);
  acc[3] = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[21696])), 0);
  acc[4] = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[21760])), 0);
  acc[5] = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[21824])), 0);
  acc_sq = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[22656])), 0);
  for (int32_t local_split = 0; local_split < 16; ++local_split) {
    acc[0] = simd_inst::vadd(acc[0], simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((3 & ((mul_ub_version_counter_1 % 3) >> 31)) * 6144) + ((mul_ub_version_counter_1 % 3) * 6144)) + (local_split * 384))])), 0), mask_full, MODE_ZEROING);
    acc[1] = simd_inst::vadd(acc[1], simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(((((3 & ((mul_ub_version_counter_1 % 3) >> 31)) * 6144) + ((mul_ub_version_counter_1 % 3) * 6144)) + (local_split * 384)) + 64)])), 0), mask_full, MODE_ZEROING);
    acc[2] = simd_inst::vadd(acc[2], simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(((((3 & ((mul_ub_version_counter_1 % 3) >> 31)) * 6144) + ((mul_ub_version_counter_1 % 3) * 6144)) + (local_split * 384)) + 128)])), 0), mask_full, MODE_ZEROING);
    acc[3] = simd_inst::vadd(acc[3], simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(((((3 & ((mul_ub_version_counter_1 % 3) >> 31)) * 6144) + ((mul_ub_version_counter_1 % 3) * 6144)) + (local_split * 384)) + 192)])), 0), mask_full, MODE_ZEROING);
    acc[4] = simd_inst::vadd(acc[4], simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(((((3 & ((mul_ub_version_counter_1 % 3) >> 31)) * 6144) + ((mul_ub_version_counter_1 % 3) * 6144)) + (local_split * 384)) + 256)])), 0), mask_full, MODE_ZEROING);
    acc[5] = simd_inst::vadd(acc[5], simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(((((3 & ((mul_ub_version_counter_1 % 3) >> 31)) * 6144) + ((mul_ub_version_counter_1 % 3) * 6144)) + (local_split * 384)) + 320)])), 0), mask_full, MODE_ZEROING);
    acc_sq = simd_inst::vadd(acc_sq, simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(((((3 & ((mul_ub_version_counter_1 % 3) >> 31)) * 1024) + ((mul_ub_version_counter_1 % 3) * 1024)) + (local_split * 64)) + 18432)])), 0), mask_token, MODE_ZEROING);
  }
  simd_inst::vsts_norm(acc[0], (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[21504])), 0, mask_full);
  simd_inst::vsts_norm(acc[1], (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[21568])), 0, mask_full);
  simd_inst::vsts_norm(acc[2], (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[21632])), 0, mask_full);
  simd_inst::vsts_norm(acc[3], (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[21696])), 0, mask_full);
  simd_inst::vsts_norm(acc[4], (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[21760])), 0, mask_full);
  simd_inst::vsts_norm(acc[5], (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[21824])), 0, mask_full);
  simd_inst::vsts_norm(acc_sq, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[22656])), 0, mask_full);
  simd_inst::mem_bar(VST_VLD);
}

__simd_vf__ inline void mhc_reduce_partials_and_rmsnorm_fwd_asc_kernel_simd_vf_2(__ubuf__ uint8_t* buf_dyn_shmem) {
  vector_f32 final_sq_acc;
  vector_f32 rms_vec;
  vector_bool mask_full = asc_create_mask_b32(PAT_ALL);
  auto inv_rms_group_size = simd_inst::vdup<float>(float(0x1.999999999999ap-15f/*4.882813e-05*/), mask_full, MODE_ZEROING);
  auto one = simd_inst::vdup<float>(float(0x1p+0f/*1.000000e+00*/), mask_full, MODE_ZEROING);
  auto zero = simd_inst::vdup<float>(float(0x0p+0f/*0.000000e+00*/), mask_full, MODE_ZEROING);
  auto lane_idx = simd_inst::vci<int32_t>(0, INC_ORDER);
  final_sq_acc = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[22656])), 0);
  simd_inst::vsts_norm(final_sq_acc, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[22720])), 0, mask_full);
  simd_inst::mem_bar(VST_VLD);
  auto acc_vec = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[21504])), 0);
  rms_vec = zero;
  for (int32_t token_idx = 0; token_idx < 3; ++token_idx) {
    auto sq_val = simd_inst::vlds_brc_elem<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(token_idx + 22720)])), 0);
    auto rms_val = simd_inst::vdiv_0ulp_ftz_true(one, simd_inst::vsqrt(simd_inst::vadds(simd_inst::vmul(sq_val, inv_rms_group_size, mask_full, MODE_ZEROING), float(0x1.0c6f7a0b5ed8dp-20f/*1.000000e-06*/), mask_full, MODE_ZEROING), mask_full, MODE_ZEROING), mask_full, MODE_ZEROING);
    auto token_mask = simd_inst::pand(simd_inst::vcmps_ge(lane_idx, (token_idx * 24), mask_full), simd_inst::vcmps_lt(lane_idx, ((token_idx * 24) + 24), mask_full), mask_full);
    rms_vec = simd_inst::vsel(rms_val, rms_vec, token_mask);
  }
  simd_inst::vsts_norm(acc_vec, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[21888])), 0, mask_full);
  simd_inst::vsts_norm(simd_inst::vmul(acc_vec, rms_vec, mask_full, MODE_ZEROING), (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[22272])), 0, mask_full);
  auto acc_vec_1 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[21568])), 0);
  rms_vec = zero;
  for (int32_t token_idx_1 = 2; token_idx_1 < 6; ++token_idx_1) {
    auto sq_val_1 = simd_inst::vlds_brc_elem<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(token_idx_1 + 22720)])), 0);
    auto rms_val_1 = simd_inst::vdiv_0ulp_ftz_true(one, simd_inst::vsqrt(simd_inst::vadds(simd_inst::vmul(sq_val_1, inv_rms_group_size, mask_full, MODE_ZEROING), float(0x1.0c6f7a0b5ed8dp-20f/*1.000000e-06*/), mask_full, MODE_ZEROING), mask_full, MODE_ZEROING), mask_full, MODE_ZEROING);
    auto token_mask_1 = simd_inst::pand(simd_inst::vcmps_ge(lane_idx, ((token_idx_1 * 24) - 64), mask_full), simd_inst::vcmps_lt(lane_idx, ((token_idx_1 * 24) - 40), mask_full), mask_full);
    rms_vec = simd_inst::vsel(rms_val_1, rms_vec, token_mask_1);
  }
  simd_inst::vsts_norm(acc_vec_1, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[21952])), 0, mask_full);
  simd_inst::vsts_norm(simd_inst::vmul(acc_vec_1, rms_vec, mask_full, MODE_ZEROING), (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[22336])), 0, mask_full);
  auto acc_vec_2 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[21632])), 0);
  rms_vec = zero;
  for (int32_t token_idx_2 = 5; token_idx_2 < 8; ++token_idx_2) {
    auto sq_val_2 = simd_inst::vlds_brc_elem<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(token_idx_2 + 22720)])), 0);
    auto rms_val_2 = simd_inst::vdiv_0ulp_ftz_true(one, simd_inst::vsqrt(simd_inst::vadds(simd_inst::vmul(sq_val_2, inv_rms_group_size, mask_full, MODE_ZEROING), float(0x1.0c6f7a0b5ed8dp-20f/*1.000000e-06*/), mask_full, MODE_ZEROING), mask_full, MODE_ZEROING), mask_full, MODE_ZEROING);
    auto token_mask_2 = simd_inst::pand(simd_inst::vcmps_ge(lane_idx, ((token_idx_2 * 24) - 128), mask_full), simd_inst::vcmps_lt(lane_idx, ((token_idx_2 * 24) - 104), mask_full), mask_full);
    rms_vec = simd_inst::vsel(rms_val_2, rms_vec, token_mask_2);
  }
  simd_inst::vsts_norm(acc_vec_2, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[22016])), 0, mask_full);
  simd_inst::vsts_norm(simd_inst::vmul(acc_vec_2, rms_vec, mask_full, MODE_ZEROING), (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[22400])), 0, mask_full);
  auto acc_vec_3 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[21696])), 0);
  rms_vec = zero;
  for (int32_t token_idx_3 = 8; token_idx_3 < 11; ++token_idx_3) {
    auto sq_val_3 = simd_inst::vlds_brc_elem<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(token_idx_3 + 22720)])), 0);
    auto rms_val_3 = simd_inst::vdiv_0ulp_ftz_true(one, simd_inst::vsqrt(simd_inst::vadds(simd_inst::vmul(sq_val_3, inv_rms_group_size, mask_full, MODE_ZEROING), float(0x1.0c6f7a0b5ed8dp-20f/*1.000000e-06*/), mask_full, MODE_ZEROING), mask_full, MODE_ZEROING), mask_full, MODE_ZEROING);
    auto token_mask_3 = simd_inst::pand(simd_inst::vcmps_ge(lane_idx, ((token_idx_3 * 24) - 192), mask_full), simd_inst::vcmps_lt(lane_idx, ((token_idx_3 * 24) - 168), mask_full), mask_full);
    rms_vec = simd_inst::vsel(rms_val_3, rms_vec, token_mask_3);
  }
  simd_inst::vsts_norm(acc_vec_3, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[22080])), 0, mask_full);
  simd_inst::vsts_norm(simd_inst::vmul(acc_vec_3, rms_vec, mask_full, MODE_ZEROING), (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[22464])), 0, mask_full);
  auto acc_vec_4 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[21760])), 0);
  rms_vec = zero;
  for (int32_t token_idx_4 = 10; token_idx_4 < 14; ++token_idx_4) {
    auto sq_val_4 = simd_inst::vlds_brc_elem<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(token_idx_4 + 22720)])), 0);
    auto rms_val_4 = simd_inst::vdiv_0ulp_ftz_true(one, simd_inst::vsqrt(simd_inst::vadds(simd_inst::vmul(sq_val_4, inv_rms_group_size, mask_full, MODE_ZEROING), float(0x1.0c6f7a0b5ed8dp-20f/*1.000000e-06*/), mask_full, MODE_ZEROING), mask_full, MODE_ZEROING), mask_full, MODE_ZEROING);
    auto token_mask_4 = simd_inst::pand(simd_inst::vcmps_ge(lane_idx, ((token_idx_4 * 24) - 256), mask_full), simd_inst::vcmps_lt(lane_idx, ((token_idx_4 * 24) - 232), mask_full), mask_full);
    rms_vec = simd_inst::vsel(rms_val_4, rms_vec, token_mask_4);
  }
  simd_inst::vsts_norm(acc_vec_4, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[22144])), 0, mask_full);
  simd_inst::vsts_norm(simd_inst::vmul(acc_vec_4, rms_vec, mask_full, MODE_ZEROING), (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[22528])), 0, mask_full);
  auto acc_vec_5 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[21824])), 0);
  rms_vec = zero;
  for (int32_t token_idx_5 = 13; token_idx_5 < 16; ++token_idx_5) {
    auto sq_val_5 = simd_inst::vlds_brc_elem<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(token_idx_5 + 22720)])), 0);
    auto rms_val_5 = simd_inst::vdiv_0ulp_ftz_true(one, simd_inst::vsqrt(simd_inst::vadds(simd_inst::vmul(sq_val_5, inv_rms_group_size, mask_full, MODE_ZEROING), float(0x1.0c6f7a0b5ed8dp-20f/*1.000000e-06*/), mask_full, MODE_ZEROING), mask_full, MODE_ZEROING), mask_full, MODE_ZEROING);
    auto token_mask_5 = simd_inst::pand(simd_inst::vcmps_ge(lane_idx, ((token_idx_5 * 24) - 320), mask_full), simd_inst::vcmps_lt(lane_idx, ((token_idx_5 * 24) - 296), mask_full), mask_full);
    rms_vec = simd_inst::vsel(rms_val_5, rms_vec, token_mask_5);
  }
  simd_inst::vsts_norm(acc_vec_5, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[22208])), 0, mask_full);
  simd_inst::vsts_norm(simd_inst::vmul(acc_vec_5, rms_vec, mask_full, MODE_ZEROING), (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[22592])), 0, mask_full);
}

static __aicore__ void mhc_reduce_partials_and_rmsnorm_fwd_asc_kernel(__gm__ float* out, __gm__ float* out_mul, __gm__ float* out_mul_splitted, __gm__ float* sqrsum, __gm__ float* sqrsum_splitted, int32_t num_tokens, int32_t block_idx) {
  __ubuf__ uint8_t *buf_dyn_shmem = (__ubuf__ uint8_t *)0;
  int32_t mul_ub_version_counter_1 = 0;
  asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(0));
  asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(1));
  asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(2));
  asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(0));
  mul_ub_version_counter_1 = 0;
  for (int32_t w = 0; w < ((num_tokens + 1023) >> 10); ++w) {
    if (((w * 64) + ((int32_t)block_idx)) < ((num_tokens + 15) >> 4)) {
      mhc_reduce_partials_and_rmsnorm_fwd_asc_kernel_simd_vf_0(buf_dyn_shmem);
      asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(((3 & ((mul_ub_version_counter_1 % 3) >> 31)) + (mul_ub_version_counter_1 % 3))));
      asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[((((3 & ((mul_ub_version_counter_1 % 3) >> 31)) * 1024) + ((mul_ub_version_counter_1 % 3) * 1024)) + 18432)]))), (__gm__ uint8_t*)((&(sqrsum_splitted[((((int64_t)w) * (int64_t)1024) + (((int64_t)((int32_t)block_idx)) * (int64_t)16))]))), 16, (min(16, max(((num_tokens - (((int32_t)block_idx) * 16)) - (w * 1024)), 0)) * 4), 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), (num_tokens * 4), 256);
      asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(((3 & ((mul_ub_version_counter_1 % 3) >> 31)) * 6144) + ((mul_ub_version_counter_1 % 3) * 6144))]))), (__gm__ uint8_t*)((&(out_mul_splitted[((((int64_t)w) * (int64_t)24576) + (((int64_t)((int32_t)block_idx)) * (int64_t)384))]))), 16, (min(16, max(((num_tokens - (((int32_t)block_idx) * 16)) - (w * 1024)), 0)) * 96), 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), (num_tokens * 96), 1536);
      asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(((3 & ((mul_ub_version_counter_1 % 3) >> 31)) + (mul_ub_version_counter_1 % 3))));
      asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(((3 & ((mul_ub_version_counter_1 % 3) >> 31)) + (mul_ub_version_counter_1 % 3))));
      mhc_reduce_partials_and_rmsnorm_fwd_asc_kernel_simd_vf_1(buf_dyn_shmem, mul_ub_version_counter_1);
      asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(((3 & ((mul_ub_version_counter_1 % 3) >> 31)) + (mul_ub_version_counter_1 % 3))));
      mul_ub_version_counter_1 = (mul_ub_version_counter_1 + 1);
      asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(0));
      mhc_reduce_partials_and_rmsnorm_fwd_asc_kernel_simd_vf_2(buf_dyn_shmem);
      asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
      asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(0));
      asc_copy_ub2gm_align((__gm__ uint8_t*)((&(sqrsum[((((int64_t)w) * (int64_t)1024) + (((int64_t)((int32_t)block_idx)) * (int64_t)16))]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[22720]))), 1, (min(16, max(((num_tokens - (((int32_t)block_idx) * 16)) - (w * 1024)), 0)) * 4), static_cast<asc_store_l2_cache_mode>(4), (min(16, max(((num_tokens - (((int32_t)block_idx) * 16)) - (w * 1024)), 0)) * 4), (min(16, max(((num_tokens - (((int32_t)block_idx) * 16)) - (w * 1024)), 0)) * 4));
      asc_copy_ub2gm_align((__gm__ uint8_t*)((&(out_mul[((((int64_t)w) * (int64_t)24576) + (((int64_t)((int32_t)block_idx)) * (int64_t)384))]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[21888]))), 1, (min(16, max(((num_tokens - (((int32_t)block_idx) * 16)) - (w * 1024)), 0)) * 96), static_cast<asc_store_l2_cache_mode>(4), (min(16, max(((num_tokens - (((int32_t)block_idx) * 16)) - (w * 1024)), 0)) * 96), (min(16, max(((num_tokens - (((int32_t)block_idx) * 16)) - (w * 1024)), 0)) * 96));
      asc_copy_ub2gm_align((__gm__ uint8_t*)((&(out[((((int64_t)w) * (int64_t)24576) + (((int64_t)((int32_t)block_idx)) * (int64_t)384))]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[22272]))), 1, (min(16, max(((num_tokens - (((int32_t)block_idx) * 16)) - (w * 1024)), 0)) * 96), static_cast<asc_store_l2_cache_mode>(4), (min(16, max(((num_tokens - (((int32_t)block_idx) * 16)) - (w * 1024)), 0)) * 96), (min(16, max(((num_tokens - (((int32_t)block_idx) * 16)) - (w * 1024)), 0)) * 96));
      asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(0));
    }
  }
  asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(0));
  asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(1));
  asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(2));
  asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(0));
}


template <typename T>
static __aicore__ __gm__ T* data(int64_t arg) {
  auto* tensor = reinterpret_cast<__gm__ Tensor*>(arg);
  return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
  mhc_reduce_partials_and_rmsnorm_fwd_asc_kernel(data<float>(args[2]), data<float>(args[3]), data<float>(args[0]), data<float>(args[4]), data<float>(args[1]), args[5], get_block_idx(args));
  asc_sync_pipe(PIPE_ALL);
}

#elif HC_PRE_KERNEL == HC_PRE_SPLIT

// Standalone extraction of the DeepInfer CANN device body.
// Retain vector functions, buffer versions, events, and logical block assignment.
#include "tensor.h"
#include "intrinsic.h"
#include "ascend_fp8.h"
__simt_vf__ __aicore__ __launch_bounds__(32) inline void mhc_pre_split_mixes_fwd_simd_mhc4_asc_kernel_simt_vf_0(__ubuf__ uint8_t* buf_dyn_shmem, __gm__ float* mhc_scale, __gm__ float* mhc_base) {
  if (((int32_t)threadIdx.x) < 3) {
    ((__ubuf__ float*)0)[((((int32_t)threadIdx.x) * 8) + 192)] = mhc_scale[((int32_t)threadIdx.x)];
  }
  if (((int32_t)threadIdx.x) < 24) {
    ((__ubuf__ float*)0)[((((int32_t)threadIdx.x) * 8) + 0)] = mhc_base[((int32_t)threadIdx.x)];
  }
}

#include "simd_inst.h"
__simd_vf__ inline void mhc_pre_split_mixes_fwd_simd_mhc4_asc_kernel_simd_vf_0(__ubuf__ uint8_t* buf_dyn_shmem, int32_t input_mixes_ub_version_counter_1) {
  vector_f32 pre_base_vec;
  vector_f32 post_base_vec;
  vector_f32 comb_base_vec;
  vector_bool mask = asc_create_mask_b32(PAT_ALL);
  auto idx = simd_inst::vci<int32_t>(0, INC_ORDER);
  auto zeros = simd_inst::vdup<float>(float(0x0p+0f/*0.000000e+00*/), mask, MODE_ZEROING);
  auto ones = simd_inst::vdup<float>(float(0x1p+0f/*1.000000e+00*/), mask, MODE_ZEROING);
  auto col3 = simd_inst::vand(idx, simd_inst::vdup<int32_t>(3, mask, MODE_ZEROING), mask, MODE_ZEROING);
  auto col15 = simd_inst::vand(idx, simd_inst::vdup<int32_t>(15, mask, MODE_ZEROING), mask, MODE_ZEROING);
  auto scale0 = simd_inst::vlds_brc_elem<float>((__ubuf__ float*)(&(((__ubuf__ float*)0)[192])), 0);
  auto scale1 = simd_inst::vlds_brc_elem<float>((__ubuf__ float*)(&(((__ubuf__ float*)0)[200])), 0);
  auto scale2 = simd_inst::vlds_brc_elem<float>((__ubuf__ float*)(&(((__ubuf__ float*)0)[208])), 0);
  pre_base_vec = zeros;
  post_base_vec = zeros;
  comb_base_vec = zeros;
  for (int32_t base_id = 0; base_id < 4; ++base_id) {
    auto base_mask = simd_inst::vcmps_eq(col3, base_id, mask);
    pre_base_vec = simd_inst::vsel(simd_inst::vlds_brc_elem<float>((__ubuf__ float*)(&(((__ubuf__ float*)0)[((base_id * 8) + 0)])), 0), pre_base_vec, base_mask);
    post_base_vec = simd_inst::vsel(simd_inst::vlds_brc_elem<float>((__ubuf__ float*)(&(((__ubuf__ float*)0)[((base_id * 8) + 32)])), 0), post_base_vec, base_mask);
  }
  for (int32_t base_id_1 = 0; base_id_1 < 16; ++base_id_1) {
    auto base_mask_1 = simd_inst::vcmps_eq(col15, base_id_1, mask);
    comb_base_vec = simd_inst::vsel(simd_inst::vlds_brc_elem<float>((__ubuf__ float*)(&(((__ubuf__ float*)0)[((base_id_1 * 8) + 64)])), 0), comb_base_vec, base_mask_1);
  }
  for (int32_t vec_id = 0; vec_id < 4; ++vec_id) {
    auto token = simd_inst::vadd(simd_inst::vshrs(idx, 2, mask, MODE_ZEROING), simd_inst::vdup<int32_t>((vec_id * 16), mask, MODE_ZEROING), mask, MODE_ZEROING);
    auto token_offset = simd_inst::vadd(simd_inst::vshls(token, 4, mask, MODE_ZEROING), simd_inst::vshls(token, 3, mask, MODE_ZEROING), mask, MODE_ZEROING);
    auto pre_index = simd_inst::vadd(token_offset, col3, mask, MODE_ZEROING);
    auto post_index = simd_inst::vadds(pre_index, 4, mask, MODE_ZEROING);
    auto pre_val = simd_inst::vadd(simd_inst::vmul(simd_inst::vgather2((&(((__ubuf__ float*)buf_dyn_shmem)[((input_mixes_ub_version_counter_1 & 1) * 1536)])), (*(vector_u32 *)(&(pre_index))), mask), scale0, mask, MODE_ZEROING), pre_base_vec, mask, MODE_ZEROING);
    auto pre_sig = simd_inst::vdiv_0ulp_ftz_true(ones, simd_inst::vadds(simd_inst::vexpdif(zeros, pre_val, mask), float(0x1p+0f/*1.000000e+00*/), mask, MODE_ZEROING), mask, MODE_ZEROING);
    simd_inst::vsts_norm(simd_inst::vadds(pre_sig, float(0x1.0c6f7a0b5ed8dp-20f/*1.000000e-06*/), mask, MODE_ZEROING), (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((input_mixes_ub_version_counter_1 & 1) * 256) + (vec_id * 64)) + 5120)])), 0, mask);
    auto post_val = simd_inst::vadd(simd_inst::vmul(simd_inst::vgather2((&(((__ubuf__ float*)buf_dyn_shmem)[((input_mixes_ub_version_counter_1 & 1) * 1536)])), (*(vector_u32 *)(&(post_index))), mask), scale1, mask, MODE_ZEROING), post_base_vec, mask, MODE_ZEROING);
    auto post_sig = simd_inst::vdiv_0ulp_ftz_true(ones, simd_inst::vadds(simd_inst::vexpdif(zeros, post_val, mask), float(0x1p+0f/*1.000000e+00*/), mask, MODE_ZEROING), mask, MODE_ZEROING);
    simd_inst::vsts_norm(simd_inst::vmuls(post_sig, float(0x1p+1f/*2.000000e+00*/), mask, MODE_ZEROING), (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((input_mixes_ub_version_counter_1 & 1) * 256) + (vec_id * 64)) + 5632)])), 0, mask);
  }
  for (int32_t vec_id_1 = 0; vec_id_1 < 16; ++vec_id_1) {
    auto token_1 = simd_inst::vadd(simd_inst::vshrs(idx, 4, mask, MODE_ZEROING), simd_inst::vdup<int32_t>((vec_id_1 * 4), mask, MODE_ZEROING), mask, MODE_ZEROING);
    auto token_offset_1 = simd_inst::vadd(simd_inst::vshls(token_1, 4, mask, MODE_ZEROING), simd_inst::vshls(token_1, 3, mask, MODE_ZEROING), mask, MODE_ZEROING);
    auto comb_index = simd_inst::vadd(simd_inst::vadds(token_offset_1, 8, mask, MODE_ZEROING), col15, mask, MODE_ZEROING);
    auto comb_val = simd_inst::vadd(simd_inst::vmul(simd_inst::vgather2((&(((__ubuf__ float*)buf_dyn_shmem)[((input_mixes_ub_version_counter_1 & 1) * 1536)])), (*(vector_u32 *)(&(comb_index))), mask), scale2, mask, MODE_ZEROING), comb_base_vec, mask, MODE_ZEROING);
    simd_inst::vsts_norm(comb_val, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((((input_mixes_ub_version_counter_1 & 1) * 1024) + (vec_id_1 * 64)) + 3072)])), 0, mask);
  }
}

static __aicore__ void mhc_pre_split_mixes_fwd_simd_mhc4_asc_kernel(__gm__ float* comb_res_mix, __gm__ float* input_mixes, __gm__ float* mhc_base, __gm__ float* mhc_scale, __gm__ float* post_layer_mix, __gm__ float* pre_layer_mix, int32_t num_tokens, int32_t block_idx) {
  __ubuf__ uint8_t *buf_dyn_shmem = (__ubuf__ uint8_t *)1024;
  int32_t input_mixes_ub_version_counter_1 = 0;
  asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(0));
  asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(1));
  asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(0));
  asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(1));
  input_mixes_ub_version_counter_1 = 0;
  asc_vf_call<mhc_pre_split_mixes_fwd_simd_mhc4_asc_kernel_simt_vf_0>(cce::dim3(32), buf_dyn_shmem, mhc_scale, mhc_base);
  asc_sync_pipe(PIPE_ALL);
  for (int32_t w = 0; w < (((((((((num_tokens + 63) >> 6) - 1) / max(1, min(8, ((num_tokens + 63) >> 6)))) + (((((num_tokens + 63) >> 6) - 1) % max(1, min(8, ((num_tokens + 63) >> 6)))) >> 31)) + 1) * max(1, min(8, ((num_tokens + 63) >> 6)))) + 63) >> 6); ++w) {
    if ((((((w * 64) + ((int32_t)block_idx)) / max(1, min(8, ((num_tokens + 63) >> 6)))) * max(1, min(8, ((num_tokens + 63) >> 6)))) + (((w * 64) + ((int32_t)block_idx)) % max(1, min(8, ((num_tokens + 63) >> 6))))) < ((num_tokens + 63) >> 6)) {
      asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>((input_mixes_ub_version_counter_1 & 1)));
      asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[((input_mixes_ub_version_counter_1 & 1) * 1536)]))), (__gm__ uint8_t*)((&(input_mixes[((((((((int64_t)w) * (int64_t)64) + ((int64_t)((int32_t)block_idx))) / max((int64_t)1, min((int64_t)8, ((((int64_t)num_tokens) + (int64_t)63) >> (int64_t)6)))) * max((int64_t)1, min((int64_t)8, ((((int64_t)num_tokens) + (int64_t)63) >> (int64_t)6)))) * (int64_t)1536) + ((((((int64_t)w) * (int64_t)64) + ((int64_t)((int32_t)block_idx))) % max((int64_t)1, min((int64_t)8, ((((int64_t)num_tokens) + (int64_t)63) >> (int64_t)6)))) * (int64_t)1536))]))), 1, (min(64, max(((num_tokens - (((((w * 64) + ((int32_t)block_idx)) / max(1, min(8, ((num_tokens + 63) >> 6)))) * max(1, min(8, ((num_tokens + 63) >> 6)))) * 64)) - ((((w * 64) + ((int32_t)block_idx)) % max(1, min(8, ((num_tokens + 63) >> 6)))) * 64)), 0)) * 96), 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), (min(64, max(((num_tokens - (((((w * 64) + ((int32_t)block_idx)) / max(1, min(8, ((num_tokens + 63) >> 6)))) * max(1, min(8, ((num_tokens + 63) >> 6)))) * 64)) - ((((w * 64) + ((int32_t)block_idx)) % max(1, min(8, ((num_tokens + 63) >> 6)))) * 64)), 0)) * 96), (min(64, max(((num_tokens - (((((w * 64) + ((int32_t)block_idx)) / max(1, min(8, ((num_tokens + 63) >> 6)))) * max(1, min(8, ((num_tokens + 63) >> 6)))) * 64)) - ((((w * 64) + ((int32_t)block_idx)) % max(1, min(8, ((num_tokens + 63) >> 6)))) * 64)), 0)) * 96));
      asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>((input_mixes_ub_version_counter_1 & 1)));
      asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>((input_mixes_ub_version_counter_1 & 1)));
      asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>((input_mixes_ub_version_counter_1 & 1)));
      mhc_pre_split_mixes_fwd_simd_mhc4_asc_kernel_simd_vf_0(buf_dyn_shmem, input_mixes_ub_version_counter_1);
      asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>((input_mixes_ub_version_counter_1 & 1)));
      asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>((input_mixes_ub_version_counter_1 & 1)));
      asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>((input_mixes_ub_version_counter_1 & 1)));
      asc_copy_ub2gm_align((__gm__ uint8_t*)((&(post_layer_mix[((((((((int64_t)w) * (int64_t)64) + ((int64_t)((int32_t)block_idx))) / max((int64_t)1, min((int64_t)8, ((((int64_t)num_tokens) + (int64_t)63) >> (int64_t)6)))) * max((int64_t)1, min((int64_t)8, ((((int64_t)num_tokens) + (int64_t)63) >> (int64_t)6)))) * (int64_t)256) + ((((((int64_t)w) * (int64_t)64) + ((int64_t)((int32_t)block_idx))) % max((int64_t)1, min((int64_t)8, ((((int64_t)num_tokens) + (int64_t)63) >> (int64_t)6)))) * (int64_t)256))]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(((input_mixes_ub_version_counter_1 & 1) * 256) + 5632)]))), 1, (min(64, max(((num_tokens - (((((w * 64) + ((int32_t)block_idx)) / max(1, min(8, ((num_tokens + 63) >> 6)))) * max(1, min(8, ((num_tokens + 63) >> 6)))) * 64)) - ((((w * 64) + ((int32_t)block_idx)) % max(1, min(8, ((num_tokens + 63) >> 6)))) * 64)), 0)) * 16), static_cast<asc_store_l2_cache_mode>(4), (min(64, max(((num_tokens - (((((w * 64) + ((int32_t)block_idx)) / max(1, min(8, ((num_tokens + 63) >> 6)))) * max(1, min(8, ((num_tokens + 63) >> 6)))) * 64)) - ((((w * 64) + ((int32_t)block_idx)) % max(1, min(8, ((num_tokens + 63) >> 6)))) * 64)), 0)) * 16), (min(64, max(((num_tokens - (((((w * 64) + ((int32_t)block_idx)) / max(1, min(8, ((num_tokens + 63) >> 6)))) * max(1, min(8, ((num_tokens + 63) >> 6)))) * 64)) - ((((w * 64) + ((int32_t)block_idx)) % max(1, min(8, ((num_tokens + 63) >> 6)))) * 64)), 0)) * 16));
      asc_copy_ub2gm_align((__gm__ uint8_t*)((&(pre_layer_mix[((((((((int64_t)w) * (int64_t)64) + ((int64_t)((int32_t)block_idx))) / max((int64_t)1, min((int64_t)8, ((((int64_t)num_tokens) + (int64_t)63) >> (int64_t)6)))) * max((int64_t)1, min((int64_t)8, ((((int64_t)num_tokens) + (int64_t)63) >> (int64_t)6)))) * (int64_t)256) + ((((((int64_t)w) * (int64_t)64) + ((int64_t)((int32_t)block_idx))) % max((int64_t)1, min((int64_t)8, ((((int64_t)num_tokens) + (int64_t)63) >> (int64_t)6)))) * (int64_t)256))]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(((input_mixes_ub_version_counter_1 & 1) * 256) + 5120)]))), 1, (min(64, max(((num_tokens - (((((w * 64) + ((int32_t)block_idx)) / max(1, min(8, ((num_tokens + 63) >> 6)))) * max(1, min(8, ((num_tokens + 63) >> 6)))) * 64)) - ((((w * 64) + ((int32_t)block_idx)) % max(1, min(8, ((num_tokens + 63) >> 6)))) * 64)), 0)) * 16), static_cast<asc_store_l2_cache_mode>(4), (min(64, max(((num_tokens - (((((w * 64) + ((int32_t)block_idx)) / max(1, min(8, ((num_tokens + 63) >> 6)))) * max(1, min(8, ((num_tokens + 63) >> 6)))) * 64)) - ((((w * 64) + ((int32_t)block_idx)) % max(1, min(8, ((num_tokens + 63) >> 6)))) * 64)), 0)) * 16), (min(64, max(((num_tokens - (((((w * 64) + ((int32_t)block_idx)) / max(1, min(8, ((num_tokens + 63) >> 6)))) * max(1, min(8, ((num_tokens + 63) >> 6)))) * 64)) - ((((w * 64) + ((int32_t)block_idx)) % max(1, min(8, ((num_tokens + 63) >> 6)))) * 64)), 0)) * 16));
      asc_copy_ub2gm_align((__gm__ uint8_t*)((&(comb_res_mix[((((((((int64_t)w) * (int64_t)64) + ((int64_t)((int32_t)block_idx))) / max((int64_t)1, min((int64_t)8, ((((int64_t)num_tokens) + (int64_t)63) >> (int64_t)6)))) * max((int64_t)1, min((int64_t)8, ((((int64_t)num_tokens) + (int64_t)63) >> (int64_t)6)))) * (int64_t)1024) + ((((((int64_t)w) * (int64_t)64) + ((int64_t)((int32_t)block_idx))) % max((int64_t)1, min((int64_t)8, ((((int64_t)num_tokens) + (int64_t)63) >> (int64_t)6)))) * (int64_t)1024))]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(((input_mixes_ub_version_counter_1 & 1) * 1024) + 3072)]))), 1, (min(64, max(((num_tokens - (((((w * 64) + ((int32_t)block_idx)) / max(1, min(8, ((num_tokens + 63) >> 6)))) * max(1, min(8, ((num_tokens + 63) >> 6)))) * 64)) - ((((w * 64) + ((int32_t)block_idx)) % max(1, min(8, ((num_tokens + 63) >> 6)))) * 64)), 0)) * 64), static_cast<asc_store_l2_cache_mode>(4), (min(64, max(((num_tokens - (((((w * 64) + ((int32_t)block_idx)) / max(1, min(8, ((num_tokens + 63) >> 6)))) * max(1, min(8, ((num_tokens + 63) >> 6)))) * 64)) - ((((w * 64) + ((int32_t)block_idx)) % max(1, min(8, ((num_tokens + 63) >> 6)))) * 64)), 0)) * 64), (min(64, max(((num_tokens - (((((w * 64) + ((int32_t)block_idx)) / max(1, min(8, ((num_tokens + 63) >> 6)))) * max(1, min(8, ((num_tokens + 63) >> 6)))) * 64)) - ((((w * 64) + ((int32_t)block_idx)) % max(1, min(8, ((num_tokens + 63) >> 6)))) * 64)), 0)) * 64));
      asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>((input_mixes_ub_version_counter_1 & 1)));
      input_mixes_ub_version_counter_1 = (input_mixes_ub_version_counter_1 + 1);
    }
  }
  asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(1));
  asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(0));
  asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(1));
}


template <typename T>
static __aicore__ __gm__ T* data(int64_t arg) {
  auto* tensor = reinterpret_cast<__gm__ Tensor*>(arg);
  return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
  const uint64_t saved_ctrl = get_ctrl();
  asc_init();
  mhc_pre_split_mixes_fwd_simd_mhc4_asc_kernel(data<float>(args[5]), data<float>(args[0]), data<float>(args[2]), data<float>(args[1]), data<float>(args[4]), data<float>(args[3]), args[6], get_block_idx(args));
  asc_sync_pipe(PIPE_ALL);
  set_ctrl(saved_ctrl);
}

#elif HC_PRE_KERNEL == HC_PRE_SINKHORN

// Standalone extraction of the DeepInfer CANN device body.
// Retain vector functions, buffer versions, events, and logical block assignment.
#include "tensor.h"
#include "intrinsic.h"
#include "ascend_fp8.h"
#include "simd_inst.h"
__simd_vf__ inline void mhc_sinkhorn_fwd_asc_kernel_simd_vf_0(__ubuf__ uint8_t* buf_dyn_shmem, int32_t comb_in_ub_version_counter_1) {
  vector_f32 cur;
  vector_bool mask_full = asc_create_mask_b32(PAT_ALL);
  auto idx = simd_inst::vci<int32_t>(0, INC_ORDER);
  auto const_7 = simd_inst::vdup<int32_t>(7, mask_full, MODE_ZEROING);
  auto mod8 = simd_inst::vand(idx, const_7, mask_full, MODE_ZEROING);
  auto mask_lo = simd_inst::vcmps_lt(mod8, 4, mask_full);
  auto mask_hi = simd_inst::vcmps_ge(mod8, 4, mask_full);
  auto const_15 = simd_inst::vdup<int32_t>(15, mask_full, MODE_ZEROING);
  auto token2 = simd_inst::vshls(simd_inst::vshrs(idx, 4, mask_full, MODE_ZEROING), 1, mask_full, MODE_ZEROING);
  auto local = simd_inst::vand(idx, const_15, mask_full, MODE_ZEROING);
  auto local_div8 = simd_inst::vshrs(local, 3, mask_full, MODE_ZEROING);
  auto bcast_idx2 = simd_inst::vadd(token2, local_div8, mask_full, MODE_ZEROING);
  auto token_base_tidx = simd_inst::vshls(simd_inst::vshrs(idx, 4, mask_full, MODE_ZEROING), 4, mask_full, MODE_ZEROING);
  auto col = simd_inst::vand(idx, simd_inst::vdup<int32_t>(3, mask_full, MODE_ZEROING), mask_full, MODE_ZEROING);
  auto col4 = simd_inst::vshls(col, 2, mask_full, MODE_ZEROING);
  auto t_idx = simd_inst::vadd(simd_inst::vadd(token_base_tidx, col4, mask_full, MODE_ZEROING), simd_inst::vshrs(local, 2, mask_full, MODE_ZEROING), mask_full, MODE_ZEROING);
  auto mat_0 = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[((comb_in_ub_version_counter_1 & 3) * 64)])), 0);
      vector_f32 v_ = simd_inst::vcgmax(mat_0, mask_lo, MODE_ZEROING);
    vector_u32 v__1 = simd_inst::vselr((*(vector_u32 *)(&(v_))), (*(vector_u32 *)(&(bcast_idx2))));
      vector_f32 v__2 = simd_inst::vcgmax(mat_0, mask_hi, MODE_ZEROING);
    vector_u32 v__3 = simd_inst::vselr((*(vector_u32 *)(&(v__2))), (*(vector_u32 *)(&(bcast_idx2))));
  auto rmax_b_0 = simd_inst::vsel((*(vector_f32 *)(&(v__1))), (*(vector_f32 *)(&(v__3))), mask_lo);
  auto mat_1 = simd_inst::vexpdif(mat_0, rmax_b_0, mask_full);
      vector_f32 v__4 = simd_inst::vcgadd(mat_1, mask_lo, MODE_ZEROING);
    vector_u32 v__5 = simd_inst::vselr((*(vector_u32 *)(&(v__4))), (*(vector_u32 *)(&(bcast_idx2))));
      vector_f32 v__6 = simd_inst::vcgadd(mat_1, mask_hi, MODE_ZEROING);
    vector_u32 v__7 = simd_inst::vselr((*(vector_u32 *)(&(v__6))), (*(vector_u32 *)(&(bcast_idx2))));
  auto rsum_b_0 = simd_inst::vsel((*(vector_f32 *)(&(v__5))), (*(vector_f32 *)(&(v__7))), mask_lo);
  auto mat_2 = simd_inst::vdiv_0ulp_ftz_true(mat_1, rsum_b_0, mask_full, MODE_ZEROING);
  auto mat_3 = simd_inst::vadds(mat_2, float(0x1.0c6f7a0b5ed8dp-20f/*1.000000e-06*/), mask_full, MODE_ZEROING);
    vector_u32 v__8 = simd_inst::vselr((*(vector_u32 *)(&(mat_3))), (*(vector_u32 *)(&(t_idx))));
  auto tr_0 = (*(vector_f32 *)(&(v__8)));
      vector_f32 v__9 = simd_inst::vcgadd(tr_0, mask_lo, MODE_ZEROING);
    vector_u32 v__10 = simd_inst::vselr((*(vector_u32 *)(&(v__9))), (*(vector_u32 *)(&(bcast_idx2))));
      vector_f32 v__11 = simd_inst::vcgadd(tr_0, mask_hi, MODE_ZEROING);
    vector_u32 v__12 = simd_inst::vselr((*(vector_u32 *)(&(v__11))), (*(vector_u32 *)(&(bcast_idx2))));
  auto csum_b_0 = simd_inst::vsel((*(vector_f32 *)(&(v__10))), (*(vector_f32 *)(&(v__12))), mask_lo);
  auto tr_1 = simd_inst::vdiv_0ulp_ftz_true(tr_0, simd_inst::vadds(csum_b_0, float(0x1.0c6f7a0b5ed8dp-20f/*1.000000e-06*/), mask_full, MODE_ZEROING), mask_full, MODE_ZEROING);
    vector_u32 v__13 = simd_inst::vselr((*(vector_u32 *)(&(tr_1))), (*(vector_u32 *)(&(t_idx))));
  auto mat_4 = (*(vector_f32 *)(&(v__13)));
  cur = mat_4;
  for (int32_t _step = 0; _step < 19; ++_step) {
        vector_f32 v__14 = simd_inst::vcgadd(cur, mask_lo, MODE_ZEROING);
      vector_u32 v__15 = simd_inst::vselr((*(vector_u32 *)(&(v__14))), (*(vector_u32 *)(&(bcast_idx2))));
        vector_f32 v__16 = simd_inst::vcgadd(cur, mask_hi, MODE_ZEROING);
      vector_u32 v__17 = simd_inst::vselr((*(vector_u32 *)(&(v__16))), (*(vector_u32 *)(&(bcast_idx2))));
    auto rsum_b = simd_inst::vsel((*(vector_f32 *)(&(v__15))), (*(vector_f32 *)(&(v__17))), mask_lo);
    cur = simd_inst::vdiv_0ulp_ftz_true(cur, simd_inst::vadds(rsum_b, float(0x1.0c6f7a0b5ed8dp-20f/*1.000000e-06*/), mask_full, MODE_ZEROING), mask_full, MODE_ZEROING);
      vector_u32 v__18 = simd_inst::vselr((*(vector_u32 *)(&(cur))), (*(vector_u32 *)(&(t_idx))));
    auto tr = (*(vector_f32 *)(&(v__18)));
        vector_f32 v__19 = simd_inst::vcgadd(tr, mask_lo, MODE_ZEROING);
      vector_u32 v__20 = simd_inst::vselr((*(vector_u32 *)(&(v__19))), (*(vector_u32 *)(&(bcast_idx2))));
        vector_f32 v__21 = simd_inst::vcgadd(tr, mask_hi, MODE_ZEROING);
      vector_u32 v__22 = simd_inst::vselr((*(vector_u32 *)(&(v__21))), (*(vector_u32 *)(&(bcast_idx2))));
    auto csum_b = simd_inst::vsel((*(vector_f32 *)(&(v__20))), (*(vector_f32 *)(&(v__22))), mask_lo);
    auto tr_2 = simd_inst::vdiv_0ulp_ftz_true(tr, simd_inst::vadds(csum_b, float(0x1.0c6f7a0b5ed8dp-20f/*1.000000e-06*/), mask_full, MODE_ZEROING), mask_full, MODE_ZEROING);
      vector_u32 v__23 = simd_inst::vselr((*(vector_u32 *)(&(tr_2))), (*(vector_u32 *)(&(t_idx))));
    cur = (*(vector_f32 *)(&(v__23)));
  }
  simd_inst::vsts_norm(cur, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(((comb_in_ub_version_counter_1 & 3) * 64) + 256)])), 0, mask_full);
}

static __aicore__ void mhc_sinkhorn_fwd_asc_kernel(__gm__ float* comb_res_mix, __gm__ float* comb_res_mix_out, int32_t num_tokens, int32_t block_idx) {
  __ubuf__ uint8_t *buf_dyn_shmem = (__ubuf__ uint8_t *)0;
  int32_t comb_in_ub_version_counter_1 = 0;
  asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(0));
  asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(1));
  asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(2));
  asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(3));
  asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(0));
  asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(1));
  asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(2));
  asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(3));
  comb_in_ub_version_counter_1 = 0;
  for (int32_t w = 0; w < (((((((((num_tokens + 3) >> 2) - 1) / max(1, min(8, ((num_tokens + 3) >> 2)))) + (((((num_tokens + 3) >> 2) - 1) % max(1, min(8, ((num_tokens + 3) >> 2)))) >> 31)) + 1) * max(1, min(8, ((num_tokens + 3) >> 2)))) + 63) >> 6); ++w) {
    if ((((((w * 64) + ((int32_t)block_idx)) / max(1, min(8, ((num_tokens + 3) >> 2)))) * max(1, min(8, ((num_tokens + 3) >> 2)))) + (((w * 64) + ((int32_t)block_idx)) % max(1, min(8, ((num_tokens + 3) >> 2))))) < ((num_tokens + 3) >> 2)) {
      asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>((comb_in_ub_version_counter_1 & 3)));
      asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[((comb_in_ub_version_counter_1 & 3) * 64)]))), (__gm__ uint8_t*)((&(comb_res_mix[((((((((int64_t)w) * (int64_t)64) + ((int64_t)((int32_t)block_idx))) / max((int64_t)1, min((int64_t)8, ((((int64_t)num_tokens) + (int64_t)3) >> (int64_t)2)))) * max((int64_t)1, min((int64_t)8, ((((int64_t)num_tokens) + (int64_t)3) >> (int64_t)2)))) * (int64_t)64) + ((((((int64_t)w) * (int64_t)64) + ((int64_t)((int32_t)block_idx))) % max((int64_t)1, min((int64_t)8, ((((int64_t)num_tokens) + (int64_t)3) >> (int64_t)2)))) * (int64_t)64))]))), 1, (min(4, max(((num_tokens - (((((w * 64) + ((int32_t)block_idx)) / max(1, min(8, ((num_tokens + 3) >> 2)))) * max(1, min(8, ((num_tokens + 3) >> 2)))) * 4)) - ((((w * 64) + ((int32_t)block_idx)) % max(1, min(8, ((num_tokens + 3) >> 2)))) * 4)), 0)) * 64), 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), (min(4, max(((num_tokens - (((((w * 64) + ((int32_t)block_idx)) / max(1, min(8, ((num_tokens + 3) >> 2)))) * max(1, min(8, ((num_tokens + 3) >> 2)))) * 4)) - ((((w * 64) + ((int32_t)block_idx)) % max(1, min(8, ((num_tokens + 3) >> 2)))) * 4)), 0)) * 64), (min(4, max(((num_tokens - (((((w * 64) + ((int32_t)block_idx)) / max(1, min(8, ((num_tokens + 3) >> 2)))) * max(1, min(8, ((num_tokens + 3) >> 2)))) * 4)) - ((((w * 64) + ((int32_t)block_idx)) % max(1, min(8, ((num_tokens + 3) >> 2)))) * 4)), 0)) * 64));
      asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>((comb_in_ub_version_counter_1 & 3)));
      asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>((comb_in_ub_version_counter_1 & 3)));
      asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>((comb_in_ub_version_counter_1 & 3)));
      mhc_sinkhorn_fwd_asc_kernel_simd_vf_0(buf_dyn_shmem, comb_in_ub_version_counter_1);
      asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>((comb_in_ub_version_counter_1 & 3)));
      asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>((comb_in_ub_version_counter_1 & 3)));
      asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>((comb_in_ub_version_counter_1 & 3)));
      asc_copy_ub2gm_align((__gm__ uint8_t*)((&(comb_res_mix_out[((((((((int64_t)w) * (int64_t)64) + ((int64_t)((int32_t)block_idx))) / max((int64_t)1, min((int64_t)8, ((((int64_t)num_tokens) + (int64_t)3) >> (int64_t)2)))) * max((int64_t)1, min((int64_t)8, ((((int64_t)num_tokens) + (int64_t)3) >> (int64_t)2)))) * (int64_t)64) + ((((((int64_t)w) * (int64_t)64) + ((int64_t)((int32_t)block_idx))) % max((int64_t)1, min((int64_t)8, ((((int64_t)num_tokens) + (int64_t)3) >> (int64_t)2)))) * (int64_t)64))]))), (__ubuf__ uint8_t*)((&(((__ubuf__ float*)buf_dyn_shmem)[(((comb_in_ub_version_counter_1 & 3) * 64) + 256)]))), 1, (min(4, max(((num_tokens - (((((w * 64) + ((int32_t)block_idx)) / max(1, min(8, ((num_tokens + 3) >> 2)))) * max(1, min(8, ((num_tokens + 3) >> 2)))) * 4)) - ((((w * 64) + ((int32_t)block_idx)) % max(1, min(8, ((num_tokens + 3) >> 2)))) * 4)), 0)) * 64), static_cast<asc_store_l2_cache_mode>(4), (min(4, max(((num_tokens - (((((w * 64) + ((int32_t)block_idx)) / max(1, min(8, ((num_tokens + 3) >> 2)))) * max(1, min(8, ((num_tokens + 3) >> 2)))) * 4)) - ((((w * 64) + ((int32_t)block_idx)) % max(1, min(8, ((num_tokens + 3) >> 2)))) * 4)), 0)) * 64), (min(4, max(((num_tokens - (((((w * 64) + ((int32_t)block_idx)) / max(1, min(8, ((num_tokens + 3) >> 2)))) * max(1, min(8, ((num_tokens + 3) >> 2)))) * 4)) - ((((w * 64) + ((int32_t)block_idx)) % max(1, min(8, ((num_tokens + 3) >> 2)))) * 4)), 0)) * 64));
      asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>((comb_in_ub_version_counter_1 & 3)));
      comb_in_ub_version_counter_1 = (comb_in_ub_version_counter_1 + 1);
    }
  }
  asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(1));
  asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(2));
  asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(3));
  asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(0));
  asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(1));
  asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(2));
  asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(3));
}


template <typename T>
static __aicore__ __gm__ T* data(int64_t arg) {
  auto* tensor = reinterpret_cast<__gm__ Tensor*>(arg);
  return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
  mhc_sinkhorn_fwd_asc_kernel(data<float>(args[0]), data<float>(args[1]), args[2], get_block_idx(args));
  asc_sync_pipe(PIPE_ALL);
}

#elif HC_PRE_KERNEL == HC_PRE_NORM

// Standalone extraction of the DeepInfer CANN device body.
// Retain vector functions, buffer versions, events, and logical block assignment.
#include "tensor.h"
#include "intrinsic.h"
#include "ascend_fp8.h"
#include "simd_inst.h"
__simd_vf__ inline void norm_forward_kernel_kernel_simd_vf_0(__ubuf__ uint8_t* buf_dyn_shmem) {
    vector_s16 v_ = simd_inst::vci<int16_t>(0, INC_ORDER);
  auto lane = (*(vector_u16 *)(&(v_)));
  vector_bool v = asc_create_mask_b16(PAT_ALL);
  auto row = simd_inst::vand(lane, simd_inst::vdup<uint16_t>(15, v, MODE_ZEROING), v, MODE_ZEROING);
  auto pack = simd_inst::vshrs(lane, 4, v, MODE_ZEROING);
  simd_inst::vsts_norm(simd_inst::vadd(simd_inst::vmuls(row, 96, v, MODE_ZEROING), pack, v, MODE_ZEROING), (__ubuf__ uint16_t*)(&(((__ubuf__ uint16_t*)buf_dyn_shmem)[111488])), 0, v);
}

__simd_vf__ inline void norm_forward_kernel_kernel_simd_vf_1(__ubuf__ uint8_t* buf_dyn_shmem, int32_t x_ub_version_counter_1) {
  vector_f32 sums[4];
  vector_bf16 x;
  vector_f32 product_error[1];
  vector_f32 value_error[1];
  vector_f32 square_error[1];
  vector_f32 residual[1];
  vector_f32 refined[1];
  for (uint16_t row = (uint16_t)0; row < (uint16_t)2; ++row) {
    vector_bool v = asc_create_mask_b32(PAT_ALL);
    sums[0] = simd_inst::vdup<float>(float(0x0p+0f/*0.000000e+00*/), v, MODE_ZEROING);
    vector_bool v_1 = asc_create_mask_b32(PAT_ALL);
    sums[1] = simd_inst::vdup<float>(float(0x0p+0f/*0.000000e+00*/), v_1, MODE_ZEROING);
    vector_bool v_2 = asc_create_mask_b32(PAT_ALL);
    sums[2] = simd_inst::vdup<float>(float(0x0p+0f/*0.000000e+00*/), v_2, MODE_ZEROING);
    vector_bool v_3 = asc_create_mask_b32(PAT_ALL);
    sums[3] = simd_inst::vdup<float>(float(0x0p+0f/*0.000000e+00*/), v_3, MODE_ZEROING);
    for (uint16_t step = (uint16_t)0; step < (uint16_t)20; ++step) {
      x = simd_inst::vlds_norm<bfloat16_t>((__ubuf__ bfloat16_t*)(&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[((((x_ub_version_counter_1 & 3) * 10240) + (((int32_t)row) * 5120)) + (((int32_t)step) * 256))])), 0);
      vector_bool v_4 = asc_create_mask_b16(PAT_ALL);
      auto low = simd_inst::vcvt<float>(x, v_4, PART_EVEN, MODE_ZEROING);
      vector_bool v_5 = asc_create_mask_b32(PAT_ALL);
      simd_inst::vmula((&(sums[0])), low, low, v_5, MODE_ZEROING);
      auto high = simd_inst::vcvt<float>(x, v_4, PART_ODD, MODE_ZEROING);
      simd_inst::vmula((&(sums[1])), high, high, v_5, MODE_ZEROING);
      x = simd_inst::vlds_norm<bfloat16_t>((__ubuf__ bfloat16_t*)(&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[(((((x_ub_version_counter_1 & 3) * 10240) + (((int32_t)row) * 5120)) + (((int32_t)step) * 256)) + 128)])), 0);
      vector_bool v_6 = asc_create_mask_b16(PAT_ALL);
      auto low_1 = simd_inst::vcvt<float>(x, v_6, PART_EVEN, MODE_ZEROING);
      vector_bool v_7 = asc_create_mask_b32(PAT_ALL);
      simd_inst::vmula((&(sums[2])), low_1, low_1, v_7, MODE_ZEROING);
      auto high_1 = simd_inst::vcvt<float>(x, v_6, PART_ODD, MODE_ZEROING);
      simd_inst::vmula((&(sums[3])), high_1, high_1, v_7, MODE_ZEROING);
    }
    vector_bool v_8 = asc_create_mask_b32(PAT_ALL);
    sums[0] = simd_inst::vadd(sums[0], sums[1], v_8, MODE_ZEROING);
    vector_bool v_9 = asc_create_mask_b32(PAT_ALL);
    sums[0] = simd_inst::vadd(sums[0], sums[2], v_9, MODE_ZEROING);
    vector_bool v_10 = asc_create_mask_b32(PAT_ALL);
    sums[0] = simd_inst::vadd(sums[0], sums[3], v_10, MODE_ZEROING);
    vector_bool v_11 = asc_create_mask_b32(PAT_ALL);
    auto square_sum = simd_inst::vcadd(sums[0], v_11, MODE_ZEROING);
    simd_inst::vsts_1st(square_sum, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(((int32_t)row) + 55680)])), 0, v_11);
  }
  simd_inst::mem_bar(VST_VLD);
  auto a = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[55680])), 0);
  vector_bool v_12 = asc_create_mask_b32(PAT_ALL);
  auto reciprocal_c0_hi_vector = simd_inst::vdup<float>(float(0x1.99999ap-13f/*1.953125e-04*/), v_12, MODE_ZEROING);
  auto product = simd_inst::vmuls(a, float(0x1.99999ap-13f/*1.953125e-04*/), v_12, MODE_ZEROING);
  auto value = simd_inst::vadds(product, float(0x1.0c6f7ap-20f/*1.000000e-06*/), v_12, MODE_ZEROING);
  auto virtual_c1 = simd_inst::vsub(value, product, v_12, MODE_ZEROING);
  auto product_sum_error = simd_inst::vsub(product, simd_inst::vsub(value, virtual_c1, v_12, MODE_ZEROING), v_12, MODE_ZEROING);
  auto c1_sum_error = simd_inst::vadds(simd_inst::vneg(virtual_c1, v_12, MODE_ZEROING), float(0x1.0c6f7ap-20f/*1.000000e-06*/), v_12, MODE_ZEROING);
  auto sum_error = simd_inst::vadd(product_sum_error, c1_sum_error, v_12, MODE_ZEROING);
  product_error[0] = simd_inst::vneg(product, v_12, MODE_ZEROING);
  simd_inst::vmula((&(product_error[0])), a, reciprocal_c0_hi_vector, v_12, MODE_ZEROING);
  value_error[0] = simd_inst::vadd(product_error[0], sum_error, v_12, MODE_ZEROING);
  simd_inst::vmula((&(value_error[0])), a, simd_inst::vdup<float>(float(-0x1.99999ap-39f/*-2.910383e-12*/), v_12, MODE_ZEROING), v_12, MODE_ZEROING);
  value_error[0] = simd_inst::vadds(value_error[0], float(0x1.6bdb1ap-49f/*2.524757e-15*/), v_12, MODE_ZEROING);
  auto value_error_1 = value_error[0];
  auto estimate = simd_inst::vdiv_0ulp_ftz_true(simd_inst::vdup<float>(float(0x1p+0f/*1.000000e+00*/), v_12, MODE_ZEROING), simd_inst::vsqrt(value, v_12, MODE_ZEROING), v_12, MODE_ZEROING);
  auto estimate_squared = simd_inst::vmul(estimate, estimate, v_12, MODE_ZEROING);
  square_error[0] = simd_inst::vneg(estimate_squared, v_12, MODE_ZEROING);
  simd_inst::vmula((&(square_error[0])), estimate, estimate, v_12, MODE_ZEROING);
  residual[0] = simd_inst::vdup<float>(float(0x1p+0f/*1.000000e+00*/), v_12, MODE_ZEROING);
  auto negative_value = simd_inst::vneg(value, v_12, MODE_ZEROING);
  auto negative_value_error = simd_inst::vneg(value_error_1, v_12, MODE_ZEROING);
  simd_inst::vmula((&(residual[0])), negative_value, estimate_squared, v_12, MODE_ZEROING);
  simd_inst::vmula((&(residual[0])), negative_value, square_error[0], v_12, MODE_ZEROING);
  simd_inst::vmula((&(residual[0])), negative_value_error, estimate_squared, v_12, MODE_ZEROING);
  simd_inst::vmula((&(residual[0])), negative_value_error, square_error[0], v_12, MODE_ZEROING);
  refined[0] = estimate;
  simd_inst::vmula((&(refined[0])), simd_inst::vmuls(estimate, float(0x1p-1f/*5.000000e-01*/), v_12, MODE_ZEROING), residual[0], v_12, MODE_ZEROING);
  auto rstd_values = refined[0];
  simd_inst::vsts_norm(rstd_values, (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[55680])), 0, v_12);
  simd_inst::mem_bar(VST_VLD);
  for (uint16_t pair = (uint16_t)0; pair < (uint16_t)40; ++pair) {
    vector_bool v_13 = asc_create_mask_b16(PAT_ALL);
    auto w0 = simd_inst::vcvt<float>(simd_inst::vlds_unpack<bfloat16_t>((__ubuf__ bfloat16_t*)(&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[((((int32_t)pair) * 128) + 102400)])), 0), v_13, PART_EVEN, MODE_ZEROING);
    auto w1 = simd_inst::vcvt<float>(simd_inst::vlds_unpack<bfloat16_t>((__ubuf__ bfloat16_t*)(&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[((((int32_t)pair) * 128) + 102464)])), 0), v_13, PART_EVEN, MODE_ZEROING);
    for (uint16_t _ = (uint16_t)0; _ < (uint16_t)2; ++_) {
      auto inv_rms = simd_inst::vlds_brc_elem<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(((int32_t)_) + 55680)])), 0);
      auto x0 = simd_inst::vcvt<float>(simd_inst::vlds_unpack<bfloat16_t>((__ubuf__ bfloat16_t*)(&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[((((x_ub_version_counter_1 & 3) * 10240) + (((int32_t)_) * 5120)) + (((int32_t)pair) * 128))])), 0), v_13, PART_EVEN, MODE_ZEROING);
      auto x1 = simd_inst::vcvt<float>(simd_inst::vlds_unpack<bfloat16_t>((__ubuf__ bfloat16_t*)(&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[(((((x_ub_version_counter_1 & 3) * 10240) + (((int32_t)_) * 5120)) + (((int32_t)pair) * 128)) + 64)])), 0), v_13, PART_EVEN, MODE_ZEROING);
      vector_bool v_14 = asc_create_mask_b32(PAT_ALL);
      auto y0 = simd_inst::vmul(x0, inv_rms, v_14, MODE_ZEROING);
      auto y1 = simd_inst::vmul(x1, inv_rms, v_14, MODE_ZEROING);
      auto x0_1 = simd_inst::vmul(y0, w0, v_14, MODE_ZEROING);
      auto x1_1 = simd_inst::vmul(y1, w1, v_14, MODE_ZEROING);
      simd_inst::vsts_pack_b32(simd_inst::vcvt<bfloat16_t>(x0_1, v_13, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING), (__ubuf__ bfloat16_t*)(&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[(((((x_ub_version_counter_1 & 3) * 10240) + (((int32_t)_) * 5120)) + (((int32_t)pair) * 128)) + 40960)])), 0, v_13);
      simd_inst::vsts_pack_b32(simd_inst::vcvt<bfloat16_t>(x1_1, v_13, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING), (__ubuf__ bfloat16_t*)(&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[(((((x_ub_version_counter_1 & 3) * 10240) + (((int32_t)_) * 5120)) + (((int32_t)pair) * 128)) + 41024)])), 0, v_13);
    }
  }
}

__simd_vf__ inline void norm_forward_kernel_kernel_simd_vf_2(__ubuf__ uint8_t* buf_dyn_shmem, int32_t x_ub_version_counter_1, int32_t tile_index) {
  vector_f8e4m3 parts[4];
  vector_bool low_mask = asc_create_mask_b32(PAT_VL32);
  vector_bool store_mask = asc_create_mask_b32(PAT_VL8);
  for (uint16_t row = (uint16_t)0; row < (uint16_t)2; ++row) {
    for (uint16_t tile = (uint16_t)0; tile < (uint16_t)20; ++tile) {
      vector_bool v = asc_create_mask_b16(PAT_ALL);
      auto abs_mask = simd_inst::vdup<uint16_t>(32767, v, MODE_ZEROING);
      auto v_1 = simd_inst::vld_x2<bfloat16_t>((__ubuf__ bfloat16_t*)(&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[(((((x_ub_version_counter_1 & 3) * 10240) + (((int32_t)row) * 5120)) + (((int32_t)tile) * 256)) + 40960)])), DINTLV_B16);
        vector_bf16 v_ = v_1.v0;
        vector_bf16 v__1 = v_1.v1;
      auto pairs = simd_inst::vmax(simd_inst::vand((*(vector_u16 *)(&(v_))), abs_mask, v, MODE_ZEROING), simd_inst::vand((*(vector_u16 *)(&(v__1))), abs_mask, v, MODE_ZEROING), v, MODE_ZEROING);
      auto maxima = simd_inst::vcgmax(pairs, v, MODE_ZEROING);
      auto v_2 = simd_inst::vintlv(simd_inst::vdup<bfloat16_t>(float(0x0p+0f/*0.000000e+00*/), v, MODE_ZEROING), (*(vector_bf16 *)(&(maxima))));
        vector_bf16 v__2 = v_2.v0;
      simd_inst::vsts_norm((*(vector_f32 *)(&(v__2))), (__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(((((int32_t)row) * 192) + (((int32_t)tile) * 8)) + 55296)])), 0, store_mask);
    }
  }
  simd_inst::mem_bar(VST_VLD);
  for (uint16_t row_1 = (uint16_t)0; row_1 < (uint16_t)2; ++row_1) {
    for (uint16_t group_tile = (uint16_t)0; group_tile < (uint16_t)3; ++group_tile) {
      auto amax = simd_inst::vlds_norm<float>((__ubuf__ float*)(&(((__ubuf__ float*)buf_dyn_shmem)[(((((int32_t)row_1) * 192) + (((int32_t)group_tile) * 64)) + 55296)])), 0);
      vector_bool v_3 = asc_create_mask_b32(PAT_ALL);
      auto clamped = simd_inst::vmaxs(amax, float(0x1.a36e2eb1c432dp-14f/*1.000000e-04*/), v_3, MODE_ZEROING);
      auto scale_out = simd_inst::vand(simd_inst::vadds((*(vector_u32 *)(&(clamped))), (uint32_t)4229955583, v_3, MODE_ZEROING), simd_inst::vdup<uint32_t>(2139095040, v_3, MODE_ZEROING), v_3, MODE_ZEROING);
        vector_u32 v__3 = simd_inst::vsub(simd_inst::vdup<uint32_t>(2130706432, v_3, MODE_ZEROING), scale_out, v_3, MODE_ZEROING);
      auto inv = (*(vector_f32 *)(&(v__3)));
      auto sf = simd_inst::vshrs(scale_out, 23, v_3, MODE_ZEROING);
      vector_bool v_4 = asc_create_mask_b16(PAT_ALL);
      simd_inst::vsts_pack_b32(simd_inst::vcvt<bfloat16_t>(inv, v_4, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING), (__ubuf__ bfloat16_t*)(&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[(((((int32_t)row_1) * 192) + (((int32_t)group_tile) * 64)) + 110592)])), 0, v_4);
      vector_bool v_5 = asc_create_mask_b8(PAT_ALL);
      simd_inst::vsts_pack_quarter((*(vector_u8 *)(&(sf))), (__ubuf__ uint8_t*)(&(buf_dyn_shmem[((((((int64_t)tile_index) * (int64_t)384) + (((int64_t)row_1) * (int64_t)192)) + (((int64_t)group_tile) * (int64_t)64)) + (int64_t)215040)])), 0, v_5);
    }
  }
  simd_inst::mem_bar(VST_VLD);
  for (uint16_t row_2 = (uint16_t)0; row_2 < (uint16_t)2; ++row_2) {
    for (uint16_t tile_1 = (uint16_t)0; tile_1 < (uint16_t)20; ++tile_1) {
      auto v_6 = simd_inst::vld_x2<bfloat16_t>((__ubuf__ bfloat16_t*)(&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[(((((x_ub_version_counter_1 & 3) * 10240) + (((int32_t)row_2) * 5120)) + (((int32_t)tile_1) * 256)) + 40960)])), DINTLV_B16);
      auto inverse = simd_inst::vlds_brc_elem2datablock<bfloat16_t>((__ubuf__ bfloat16_t*)(&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[(((((int32_t)row_2) * 192) + (((int32_t)tile_1) * 8)) + 110592)])), 0);
      vector_bool v_7 = asc_create_mask_b16(PAT_ALL);
      auto even = simd_inst::vmul(v_6.v0, inverse, v_7, MODE_ZEROING);
      auto odd = simd_inst::vmul(v_6.v1, inverse, v_7, MODE_ZEROING);
      vector_bool v_8 = asc_create_mask_b8(PAT_ALL);
      parts[0] = simd_inst::vcvt<fp8_e4_t>(simd_inst::vcvt<float>(even, v_7, PART_EVEN, MODE_ZEROING), v_8, ROUND_R, RS_ENABLE, PART_P0, MODE_ZEROING);
      parts[2] = simd_inst::vcvt<fp8_e4_t>(simd_inst::vcvt<float>(even, v_7, PART_ODD, MODE_ZEROING), v_8, ROUND_R, RS_ENABLE, PART_P2, MODE_ZEROING);
      parts[1] = simd_inst::vcvt<fp8_e4_t>(simd_inst::vcvt<float>(odd, v_7, PART_EVEN, MODE_ZEROING), v_8, ROUND_R, RS_ENABLE, PART_P1, MODE_ZEROING);
      parts[3] = simd_inst::vcvt<fp8_e4_t>(simd_inst::vcvt<float>(odd, v_7, PART_ODD, MODE_ZEROING), v_8, ROUND_R, RS_ENABLE, PART_P3, MODE_ZEROING);
        vector_f8e4m3 v__4 = parts[0];
        vector_f8e4m3 v__5 = parts[2];
      auto even_bytes = simd_inst::vor((*(vector_u8 *)(&(v__4))), (*(vector_u8 *)(&(v__5))), v_8, MODE_ZEROING);
        vector_f8e4m3 v__6 = parts[1];
        vector_f8e4m3 v__7 = parts[3];
      auto odd_bytes = simd_inst::vor((*(vector_u8 *)(&(v__6))), (*(vector_u8 *)(&(v__7))), v_8, MODE_ZEROING);
        vector_u8 v__8 = simd_inst::vor(even_bytes, odd_bytes, v_8, MODE_ZEROING);
      simd_inst::vsts_norm((*(vector_f8e4m3 *)(&(v__8))), (__ubuf__ float8_e4m3_t*)(&(((__ubuf__ fp8_e4_t*)buf_dyn_shmem)[(((((x_ub_version_counter_1 & 3) * 10240) + (((int32_t)row_2) * 5120)) + (((int32_t)tile_1) * 256)) + 163840)])), 0, v_8);
    }
  }
}

__simd_vf__ inline void norm_forward_kernel_kernel_simd_vf_3(__ubuf__ uint8_t* buf_dyn_shmem) {
  auto indices = simd_inst::vlds_norm<uint16_t>((__ubuf__ uint16_t*)(&(((__ubuf__ uint16_t*)buf_dyn_shmem)[111488])), 0);
  vector_bool v = asc_create_mask_b16(PAT_ALL);
  auto values = simd_inst::vgather2((&(((__ubuf__ uint16_t*)buf_dyn_shmem)[107520])), indices, v);
  simd_inst::vsts_norm(values, (__ubuf__ uint16_t*)(&(((__ubuf__ uint16_t*)buf_dyn_shmem)[109056])), 0, v);
  vector_bool v_1 = asc_create_mask_b16(PAT_ALL);
  auto values_1 = simd_inst::vgather2((&(((__ubuf__ uint16_t*)buf_dyn_shmem)[107528])), indices, v_1);
  simd_inst::vsts_norm(values_1, (__ubuf__ uint16_t*)(&(((__ubuf__ uint16_t*)buf_dyn_shmem)[109184])), 0, v_1);
  vector_bool v_2 = asc_create_mask_b16(PAT_ALL);
  auto values_2 = simd_inst::vgather2((&(((__ubuf__ uint16_t*)buf_dyn_shmem)[107536])), indices, v_2);
  simd_inst::vsts_norm(values_2, (__ubuf__ uint16_t*)(&(((__ubuf__ uint16_t*)buf_dyn_shmem)[109312])), 0, v_2);
  vector_bool v_3 = asc_create_mask_b16(PAT_ALL);
  auto values_3 = simd_inst::vgather2((&(((__ubuf__ uint16_t*)buf_dyn_shmem)[107544])), indices, v_3);
  simd_inst::vsts_norm(values_3, (__ubuf__ uint16_t*)(&(((__ubuf__ uint16_t*)buf_dyn_shmem)[109440])), 0, v_3);
  vector_bool v_4 = asc_create_mask_b16(PAT_ALL);
  auto values_4 = simd_inst::vgather2((&(((__ubuf__ uint16_t*)buf_dyn_shmem)[107552])), indices, v_4);
  simd_inst::vsts_norm(values_4, (__ubuf__ uint16_t*)(&(((__ubuf__ uint16_t*)buf_dyn_shmem)[109568])), 0, v_4);
  vector_bool v_5 = asc_create_mask_b16(PAT_ALL);
  auto values_5 = simd_inst::vgather2((&(((__ubuf__ uint16_t*)buf_dyn_shmem)[107560])), indices, v_5);
  simd_inst::vsts_norm(values_5, (__ubuf__ uint16_t*)(&(((__ubuf__ uint16_t*)buf_dyn_shmem)[109696])), 0, v_5);
  vector_bool v_6 = asc_create_mask_b16(PAT_ALL);
  auto values_6 = simd_inst::vgather2((&(((__ubuf__ uint16_t*)buf_dyn_shmem)[107568])), indices, v_6);
  simd_inst::vsts_norm(values_6, (__ubuf__ uint16_t*)(&(((__ubuf__ uint16_t*)buf_dyn_shmem)[109824])), 0, v_6);
  vector_bool v_7 = asc_create_mask_b16(PAT_ALL);
  auto values_7 = simd_inst::vgather2((&(((__ubuf__ uint16_t*)buf_dyn_shmem)[107576])), indices, v_7);
  simd_inst::vsts_norm(values_7, (__ubuf__ uint16_t*)(&(((__ubuf__ uint16_t*)buf_dyn_shmem)[109952])), 0, v_7);
  vector_bool v_8 = asc_create_mask_b16(PAT_ALL);
  auto values_8 = simd_inst::vgather2((&(((__ubuf__ uint16_t*)buf_dyn_shmem)[107584])), indices, v_8);
  simd_inst::vsts_norm(values_8, (__ubuf__ uint16_t*)(&(((__ubuf__ uint16_t*)buf_dyn_shmem)[110080])), 0, v_8);
  vector_bool v_9 = asc_create_mask_b16(PAT_ALL);
  auto values_9 = simd_inst::vgather2((&(((__ubuf__ uint16_t*)buf_dyn_shmem)[107592])), indices, v_9);
  simd_inst::vsts_norm(values_9, (__ubuf__ uint16_t*)(&(((__ubuf__ uint16_t*)buf_dyn_shmem)[110208])), 0, v_9);
}

static __aicore__ void norm_forward_kernel_kernel(__gm__ fp8_e4_t* out, __gm__ bfloat16_t* out_bf16, __gm__ uint8_t* out_sf_words, __gm__ bfloat16_t* weight, __gm__ bfloat16_t* x, int32_t batch, int32_t num_tokens, int32_t out_batch_stride, int32_t out_bf16_batch_stride, int32_t out_bf16_stride, int32_t out_sf_batch_stride, int32_t out_sf_stride, int32_t out_stride, int32_t x_batch_stride, int32_t x_stride, int32_t block_idx) {
  __ubuf__ uint8_t *buf_dyn_shmem = (__ubuf__ uint8_t *)0;
  int32_t rows_per_block = 0;
  int32_t x_ub_version_counter_1 = 0;
  asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(0));
  asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(1));
  asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(2));
  asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(3));
  asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(0));
  asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(1));
  asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(2));
  asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(3));
  asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(4));
  x_ub_version_counter_1 = 0;
  norm_forward_kernel_kernel_simd_vf_0(buf_dyn_shmem);
  rows_per_block = (min(max(((num_tokens + 127) / 128), 4), 8) * 2);
  int32_t rmod = (((num_tokens + rows_per_block) - 1) % rows_per_block);
  int32_t rdiv = (((num_tokens + rows_per_block) - 1) / rows_per_block);
  int32_t num_token_blocks = ((((0 <= rows_per_block) && (0 <= rmod)) || ((rows_per_block < 0) && (rmod <= 0))) ? rdiv : (rdiv - 1));
  asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[102400]))), (__gm__ uint8_t*)((&(weight[0]))), 1, 10240, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), 10240, 10240);
  asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(4));
  asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(4));
  for (int32_t w = 0; w < (((num_token_blocks * batch) + 63) >> 6); ++w) {
    int32_t token_base = 0;
    if ((((w * 64) + ((int32_t)block_idx)) / batch) < num_token_blocks) {
      token_base = ((((w * 64) + ((int32_t)block_idx)) / batch) * rows_per_block);
    }
    int32_t __loop_bound_0 = 0;
    if ((((w * 64) + ((int32_t)block_idx)) / batch) < num_token_blocks) {
      __loop_bound_0 = (rows_per_block >> 1);
      for (int32_t tile_index = 0; tile_index < __loop_bound_0; ++tile_index) {
        bool __cond_0 = (((tile_index * 2) + token_base) < num_tokens);
        if (__cond_0) {
          asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>((x_ub_version_counter_1 & 3)));
          if ((0 < (batch - (((w * 64) + ((int32_t)block_idx)) % batch))) && (0 < ((num_tokens - token_base) - (tile_index * 2)))) {
            asc_copy_gm2ub_align((__ubuf__ uint8_t*)((&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[((x_ub_version_counter_1 & 3) * 10240)]))), (__gm__ uint8_t*)((&(x[(((((((int64_t)w) * (int64_t)64) + ((int64_t)((int32_t)block_idx))) % ((int64_t)batch)) * ((int64_t)x_batch_stride)) + (((((int64_t)tile_index) * (int64_t)2) + ((int64_t)token_base)) * ((int64_t)x_stride)))]))), min(2, max(((num_tokens - token_base) - (tile_index * 2)), 0)), 10240, 0, 0, 0, static_cast<asc_load_l2_cache_mode>(0), (x_stride * 2), 10240);
          }
          asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>((x_ub_version_counter_1 & 3)));
          asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>((x_ub_version_counter_1 & 3)));
          asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>((x_ub_version_counter_1 & 3)));
          norm_forward_kernel_kernel_simd_vf_1(buf_dyn_shmem, x_ub_version_counter_1);
          asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>((x_ub_version_counter_1 & 3)));
          norm_forward_kernel_kernel_simd_vf_2(buf_dyn_shmem, x_ub_version_counter_1, tile_index);
          asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>((x_ub_version_counter_1 & 3)));
          asc_sync_pipe(PIPE_MTE3);
          asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>((x_ub_version_counter_1 & 3)));
          if ((0 < ((num_tokens - token_base) - (tile_index * 2))) && (0 < (batch - (((w * 64) + ((int32_t)block_idx)) % batch)))) {
            asc_copy_ub2gm_align((__gm__ uint8_t*)((&(out[(((((((int64_t)w) * (int64_t)64) + ((int64_t)((int32_t)block_idx))) % ((int64_t)batch)) * ((int64_t)out_batch_stride)) + (((((int64_t)tile_index) * (int64_t)2) + ((int64_t)token_base)) * ((int64_t)out_stride)))]))), (__ubuf__ uint8_t*)((&(((__ubuf__ fp8_e4_t*)buf_dyn_shmem)[(((x_ub_version_counter_1 & 3) * 10240) + 163840)]))), min(2, max(((num_tokens - token_base) - (tile_index * 2)), 0)), 5120, static_cast<asc_store_l2_cache_mode>(4), out_stride, 5120);
          }
          asc_sync_pipe(PIPE_MTE3);
          if ((0 < ((num_tokens - token_base) - (tile_index * 2))) && (0 < (batch - (((w * 64) + ((int32_t)block_idx)) % batch)))) {
            asc_copy_ub2gm_align((__gm__ uint8_t*)((&(out_bf16[(((((((int64_t)w) * (int64_t)64) + ((int64_t)((int32_t)block_idx))) % ((int64_t)batch)) * ((int64_t)out_bf16_batch_stride)) + (((((int64_t)tile_index) * (int64_t)2) + ((int64_t)token_base)) * ((int64_t)out_bf16_stride)))]))), (__ubuf__ uint8_t*)((&(((__ubuf__ bfloat16_t*)buf_dyn_shmem)[(((x_ub_version_counter_1 & 3) * 10240) + 40960)]))), min(2, max(((num_tokens - token_base) - (tile_index * 2)), 0)), 10240, static_cast<asc_store_l2_cache_mode>(4), (out_bf16_stride * 2), 10240);
          }
          asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>((x_ub_version_counter_1 & 3)));
          x_ub_version_counter_1 = (x_ub_version_counter_1 + 1);
        }
      }
      asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(4));
      norm_forward_kernel_kernel_simd_vf_3(buf_dyn_shmem);
      asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(4));
      asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(4));
      if (((0 < (num_tokens - token_base)) && (0 < rows_per_block)) && (0 < (batch - (((w * 64) + ((int32_t)block_idx)) % batch)))) {
        asc_copy_ub2gm_align((__gm__ uint8_t*)((&(((__gm__ uint16_t*)out_sf_words)[(((((((int64_t)w) * (int64_t)64) + ((int64_t)((int32_t)block_idx))) % ((int64_t)batch)) * (((int64_t)out_sf_batch_stride) >> (int64_t)1)) + ((int64_t)token_base))]))), (__ubuf__ uint8_t*)((&(((__ubuf__ uint16_t*)buf_dyn_shmem)[109056]))), 80, (min(min(16, max((num_tokens - token_base), 0)), rows_per_block) * 2), static_cast<asc_store_l2_cache_mode>(4), ((out_sf_stride >> 1) * 2), 32);
      }
      asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(4));
    }
  }
  asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(1));
  asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(2));
  asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(3));
  asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(0));
  asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(1));
  asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(2));
  asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(3));
  asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(4));
}


template <typename T>
static __aicore__ __gm__ T* data(int64_t arg) {
  auto* tensor = reinterpret_cast<__gm__ Tensor*>(arg);
  return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
  norm_forward_kernel_kernel(data<fp8_e4_t>(args[3]), data<bfloat16_t>(args[2]), data<uint8_t>(args[4]), data<bfloat16_t>(args[1]), data<bfloat16_t>(args[0]), 1, args[5], args[5]*5120, args[5]*5120, 5120, args[6]*160, args[6]*2, 5120, args[5]*5120, 5120, get_block_idx(args));
  asc_sync_pipe(PIPE_ALL);
}

#else
#error "Unsupported HC_PRE_KERNEL"
#endif
