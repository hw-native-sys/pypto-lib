// Standalone extraction of the DeepInfer CANN device body.
// Retain vector functions, buffer versions, events, and logical block assignment.
#include "tensor.h"
#include "intrinsic.h"
#include "cann_vf/ascend_fp8.h"
#include "cann_vf/nd2nz_copy.h"
#include "cann_vf/simd_inst.h"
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
        asc_copy_gm2l1_nd2nz(((__cbuf__ float*)buf_dyn_l1 + (((((chunk_idx * 5) + local_hidden_block) & 1) * 8192) + 98304)), (&(fn[(((((int32_t)block_idx) >> 1) * 1280) + (local_hidden_block * 256))])), 81920, static_cast<asc_load_l2_cache_mode>(0), 24, 256, 0, 0);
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
