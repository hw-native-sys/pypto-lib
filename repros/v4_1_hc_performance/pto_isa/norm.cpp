// Standalone extraction of the DeepInfer CANN device body.
// Retain vector functions, buffer versions, events, and logical block assignment.
#include "tensor.h"
#include "intrinsic.h"
#include "cann_vf/ascend_fp8.h"
#include "cann_vf/simd_inst.h"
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
