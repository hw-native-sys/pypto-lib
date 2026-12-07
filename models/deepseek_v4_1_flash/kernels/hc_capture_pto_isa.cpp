// Standalone HC performance reference; not used by the model's execution path.
// Adapted from DeepInfer 68f0edbe7f273b2465303b014a5b763b0d3643df.
// SPDX-License-Identifier: Apache-2.0
// DeepInfer license: https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/LICENSE
// Provide TileLang 0.1.15's src/tl_templates/ascend directory as an include path,
// together with the CANN SDK and PyPTO runtime headers.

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
__simd_vf__ inline void _dflash_input_store_ascend_kernel_simd_vf_0(__ubuf__ bfloat16_t* x_ub, int32_t x_ub_version_counter_1) {
  vector_f32 acc[1];
  for (int32_t c = 0; c < 80; ++c) {
    vector_bool v = asc_create_mask_b16(PAT_ALL);
    acc[0] = simd_inst::vcvt<float>(simd_inst::vlds_unpack<bfloat16_t>((__ubuf__ bfloat16_t*)(&(x_ub[((((6 & ((x_ub_version_counter_1 % 6) >> 31)) * 20480) + ((x_ub_version_counter_1 % 6) * 20480)) + (c * 64))])), 0), v, PART_EVEN, MODE_ZEROING);
    for (int32_t j = 1; j < 4; ++j) {
      auto val = simd_inst::vcvt<float>(simd_inst::vlds_unpack<bfloat16_t>((__ubuf__ bfloat16_t*)(&(x_ub[(((((6 & ((x_ub_version_counter_1 % 6) >> 31)) * 20480) + ((x_ub_version_counter_1 % 6) * 20480)) + (j * 5120)) + (c * 64))])), 0), v, PART_EVEN, MODE_ZEROING);
      vector_bool v_1 = asc_create_mask_b32(PAT_ALL);
      acc[0] = simd_inst::vadd(acc[0], val, v_1, MODE_ZEROING);
    }
    vector_bool v_2 = asc_create_mask_b32(PAT_ALL);
    acc[0] = simd_inst::vmuls(acc[0], float(0x1p-2f/*2.500000e-01*/), v_2, MODE_ZEROING);
    simd_inst::vsts_pack_b32(simd_inst::vcvt<bfloat16_t>(acc[0], v, ROUND_R, RS_ENABLE, PART_EVEN, MODE_ZEROING), (__ubuf__ bfloat16_t*)(&(x_ub[((((6 & ((x_ub_version_counter_1 % 6) >> 31)) * 20480) + ((x_ub_version_counter_1 % 6) * 20480)) + (c * 64))])), 0, v);
  }
}

static __aicore__ void _dflash_input_store_ascend_kernel(__gm__ bfloat16_t* out, __gm__ bfloat16_t* x, int32_t n, int32_t out_stride, int32_t block_idx) {
  __ubuf__ bfloat16_t *x_ub = (__ubuf__ bfloat16_t *)0;
  int32_t x_ub_version_counter_1 = 0;
  asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(0));
  asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(1));
  asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(2));
  asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(3));
  asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(4));
  asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(5));
  x_ub_version_counter_1 = 0;
  for (int32_t w = 0; w < ((n + 63) >> 6); ++w) {
    if (((w * 64) + ((int32_t)block_idx)) < n) {
      asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(((6 & ((x_ub_version_counter_1 % 6) >> 31)) + (x_ub_version_counter_1 % 6))));
      hc_dma::load<1, 40960>((__ubuf__ uint8_t*)((&(x_ub[(((6 & ((x_ub_version_counter_1 % 6) >> 31)) * 20480) + ((x_ub_version_counter_1 % 6) * 20480))]))), (__gm__ uint8_t*)((&(x[((((int64_t)w) * (int64_t)1310720) + (((int64_t)((int32_t)block_idx)) * (int64_t)20480))]))));
      asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(((6 & ((x_ub_version_counter_1 % 6) >> 31)) + (x_ub_version_counter_1 % 6))));
      asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(((6 & ((x_ub_version_counter_1 % 6) >> 31)) + (x_ub_version_counter_1 % 6))));
      _dflash_input_store_ascend_kernel_simd_vf_0(x_ub, x_ub_version_counter_1);
      asc_sync_notify(PIPE_V, PIPE_MTE3, static_cast<event_t>(((6 & ((x_ub_version_counter_1 % 6) >> 31)) + (x_ub_version_counter_1 % 6))));
      asc_sync_wait(PIPE_V, PIPE_MTE3, static_cast<event_t>(((6 & ((x_ub_version_counter_1 % 6) >> 31)) + (x_ub_version_counter_1 % 6))));
      hc_dma::store<1, 10240>((__gm__ uint8_t*)((&(out[(((((int64_t)w) * (int64_t)64) + ((int64_t)((int32_t)block_idx))) * ((int64_t)out_stride))]))), (__ubuf__ uint8_t*)((&(x_ub[(((6 & ((x_ub_version_counter_1 % 6) >> 31)) * 20480) + ((x_ub_version_counter_1 % 6) * 20480))]))));
      asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(((6 & ((x_ub_version_counter_1 % 6) >> 31)) + (x_ub_version_counter_1 % 6))));
      x_ub_version_counter_1 = (x_ub_version_counter_1 + 1);
    }
  }
  asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(0));
  asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(1));
  asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(2));
  asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(3));
  asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(4));
  asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(5));
}


extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
  auto* residual = reinterpret_cast<__gm__ Tensor*>(args[0]);
  auto* output = reinterpret_cast<__gm__ Tensor*>(args[1]);
  auto* x = reinterpret_cast<__gm__ bfloat16_t*>(residual->buffer.addr) + residual->start_offset;
  auto* out = reinterpret_cast<__gm__ bfloat16_t*>(output->buffer.addr) + output->start_offset;
  int32_t active_rows = static_cast<int32_t>(args[2]);
  int32_t column = static_cast<int32_t>(args[3]);
  _dflash_input_store_ascend_kernel(out + column, x, active_rows, output->shapes[1], get_block_idx(args));
}
