// SPDX-License-Identifier: Apache-2.0
// FP32 Gram products, block triangular solve and state update products.
#include "intrinsic.h"
#include "tensor.h"
#include <pto/pto-inst.hpp>
using namespace pto;
template <class T>
__aicore__ inline __gm__ T *ptr(__gm__ int64_t *args, int i) {
  auto t = reinterpret_cast<__gm__ Tensor *>(args[i]);
  return reinterpret_cast<__gm__ T *>(t->buffer.addr) + t->start_offset;
}
template <class T, int R, int C>
using GM =
    GlobalTensor<T, Shape<1, 1, 1, R, C>, pto::Stride<1, 1, 1, DYNAMIC, 1>>;
template <int R, int C> using Mat = Tile<TileType::Vec, float, R, C>;

// Each head owns twelve 128 x 128 FP32 panels, followed by its state flag.
// Panels 0-1 interleave KK^T and QK^T, 2-3 hold the projections of the incoming
// state, and 4-7 hold the triangular system, attention, RHS and decayed keys.
// Panels 8-11 hold the solution, state increment, output increment and solve scratch.
constexpr int C = 128, D = 128, H = 48, Span = 12 * C * D + C;
__aicore__ inline void signal_cube(int flag) {
  ffts_cross_core_sync(PIPE_FIX, 1 | (2 << 4) | (flag << 8));
}

#ifdef __CCE_AICORE__
template <int R, int C>
using MegaFloat = Tile<TileType::Mat, float, R, C, BLayout::ColMajor, R, C,
                       SLayout::RowMajor, 512>;
#endif

// Join all independent diagonal block pairs at one level together. Products
// retain separate accumulators. Export/reload phases are synchronized once
// per level, with independent DMA and matrix operations queued together.
template <int B, int C, bool FirstOnly = false, typename Mat>
__aicore__ inline void mega_float_join_level(Mat &inverse,
                                             __gm__ float *scratch) {
#if defined(__DAV_CUBE__)
  constexpr int Groups = C / (2 * B), Rows = Groups * B;
  MegaFloat<Rows, B> temporary;
  TASSIGN(temporary, 128 * 1024);
  TileLeft<float, B, B> left;
  TileRight<float, B, B> right;
  TileAcc<float, B, B> acc;
  GlobalTensor<float, Shape<1, 1, 1, Rows, B>, pto::Stride<1, 1, 1, B, 1>> gm(
      scratch);
  for (int group = 0; group < Groups; ++group) {
    int offset = group * 2 * B;
    TASSIGN(left, group * B * B * sizeof(float));
    TASSIGN(right, group * B * B * sizeof(float));
    TASSIGN(acc, group * B * B * sizeof(float));
    TEXTRACT(left, inverse, offset + B, offset + B);
    TEXTRACT(right, inverse, offset + B, offset);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    TMATMUL(acc, left, right);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    GlobalTensor<float, Shape<1, 1, 1, B, B>, pto::Stride<1, 1, 1, B, 1>> out(
        scratch + group * B * B);
    TSTORE(out, acc);
  }
  set_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID0);
  if constexpr (!FirstOnly) {
    TLOAD(temporary, gm);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    for (int group = 0; group < Groups; ++group) {
      int offset = group * 2 * B;
      TASSIGN(left, group * B * B * sizeof(float));
      TASSIGN(right, group * B * B * sizeof(float));
      TASSIGN(acc, group * B * B * sizeof(float));
      TEXTRACT(left, temporary, group * B, 0);
      TEXTRACT(right, inverse, offset, offset);
      set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
      wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
      TMATMUL(acc, left, right);
      set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
      wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
      GlobalTensor<float, Shape<1, 1, 1, B, B>, pto::Stride<1, 1, 1, B, 1>> out(
          scratch + group * B * B);
      TSTORE(out, acc);
    }
    set_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID0);
  }
  for (int group = 0; group < Groups; ++group) {
    int offset = group * 2 * B;
    Tile<TileType::Mat, float, C, C, BLayout::ColMajor, B, B, SLayout::RowMajor,
         512>
        destination;
    TASSIGN(destination, (uint64_t)inverse.data() +
                             (offset * C + (offset + B) * 8) * sizeof(float));
    GlobalTensor<float, Shape<1, 1, 1, B, B>, pto::Stride<1, 1, 1, B, 1>> block(
        scratch + group * B * B);
    TLOAD(destination, block);
  }
  pipe_barrier(PIPE_ALL);
#endif
}

template <int C, typename Mat>
__aicore__ inline void mega_float_inverse(Mat &inverse, __gm__ float *scratch) {
#if defined(__DAV_CUBE__)
  mega_float_join_level<16, C>(inverse, scratch);
  mega_float_join_level<32, C>(inverse, scratch);
  mega_float_join_level<64, C, true>(inverse, scratch);
#endif
}

template <int C, int D, typename Mat, typename Rhs>
__aicore__ inline void mega_factored_solve(Mat &inverse, Rhs &rhs,
                                           __gm__ float *exchange) {
#if defined(__DAV_CUBE__)
  constexpr int B = C / 2;
  TileLeft<float, B, B> left0, left1;
  TileRight<float, B, D> right0, right1;
  TileAcc<float, B, D> acc0, acc1;
  TASSIGN(left0, 0);
  TASSIGN(left1, B * B * sizeof(float));
  TASSIGN(right0, 0);
  TASSIGN(right1, B * D * sizeof(float));
  TASSIGN(acc0, 0);
  TASSIGN(acc1, B * D * sizeof(float));
  TEXTRACT(left0, inverse, 0, 0);
  TEXTRACT(left1, inverse, B, B);
  TEXTRACT(right0, rhs, 0, 0);
  TEXTRACT(right1, rhs, B, 0);
  set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
  wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
  TMATMUL(acc0, left0, right0);
  set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
  wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
  GlobalTensor<float, Shape<1, 1, 1, B, D>, pto::Stride<1, 1, 1, D, 1>> top(
      exchange),
      bottom(exchange + B * D);
  TSTORE(top, acc0);
  TMATMUL(acc1, left1, right1);
  set_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID0);
  Tile<TileType::Mat, float, C, D, BLayout::ColMajor, B, D, SLayout::RowMajor,
       512>
      solved_top;
  TASSIGN(solved_top, (uint64_t)rhs.data());
  TLOAD(solved_top, top);
  set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
  TEXTRACT(left0, inverse, B, 0);
  TEXTRACT(right0, rhs, 0, 0);
  set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
  wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
  TMATMUL_ACC(acc1, acc1, left0, right0);
  pipe_barrier(PIPE_ALL);
  TSTORE(bottom, acc1);
  pipe_barrier(PIPE_ALL);
#endif
}

using M = Tile<TileType::Mat, float, C, D, BLayout::ColMajor, C, D,
               SLayout::RowMajor, 512>;
using MT = Tile<TileType::Mat, float, D, C, BLayout::RowMajor, D, C,
                SLayout::ColMajor, 512>;
template <class A, class B>
__aicore__ inline void gemm(A &a, B &b, __gm__ float *dest, int stride) {
  TileLeft<float, C, D> left;
  TileRight<float, D, D> right;
  TileAcc<float, C, D> acc;
  TASSIGN(left, 0);
  TASSIGN(right, 0);
  TASSIGN(acc, 0);
  TEXTRACT(left, a, 0, 0);
  TEXTRACT(right, b, 0, 0);
  pipe_barrier(PIPE_ALL);
  TMATMUL(acc, left, right);
  pipe_barrier(PIPE_ALL);
  GM<float, C, D> og(dest, {1, 1, 1, C, D}, {1, 1, 1, stride, 1});
  TSTORE(og, acc);
  pipe_barrier(PIPE_ALL);
}
__aicore__ inline void load(M &tile, __gm__ float *p) {
  GM<float, C, D> gm(p, {1, 1, 1, C, D}, {1, 1, 1, D, 1});
  TLOAD(tile, gm);
}
extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
  auto stacked = ptr<float>(args, 0), state = ptr<float>(args, 5),
       ws = ptr<float>(args, 6);
  M k, q, st;
  MT kt, qt;
  TASSIGN(k, 0);
  TASSIGN(q, 65536);
  TASSIGN(st, 131072);
  for (int lane = 0; lane < 2; ++lane) {
    int h = get_block_idx(args) * 2 + lane, group = h / 3;
    auto work = ws + h * Span;
    load(k, stacked + group * 2 * C * D);
    load(q, stacked + (group * 2 + 1) * C * D);
    pipe_barrier(PIPE_ALL);
    TRESHAPE(kt, k);
    TRESHAPE(qt, q);
    gemm(k, kt, work, 2 * C);
    gemm(q, kt, work + C, 2 * C);
    if (lane == 0)
      wait_flag_dev(3);
    dcci((__gm__ void *)(work + 12 * C * D), cache_line_t::SINGLE_CACHE_LINE);
    if (work[12 * C * D] != 0.f) {
      load(st, state + h * C * D);
      pipe_barrier(PIPE_ALL);
      gemm(k, st, work + 2 * C * D, D);
      gemm(q, st, work + 3 * C * D, D);
    }
  }
  signal_cube(0);
  wait_flag_dev(1);
  for (int lane = 0; lane < 2; ++lane) {
    int h = get_block_idx(args) * 2 + lane;
    auto work = ws + h * Span;
    M inverse, rhs;
    TASSIGN(inverse, 65536);
    TASSIGN(rhs, 192 * 1024);
    load(inverse, work + 4 * C * D);
    load(rhs, work + 6 * C * D);
    pipe_barrier(PIPE_ALL);
    mega_float_inverse<C>(inverse, work + 11 * C * D);
    mega_factored_solve<C, D>(inverse, rhs, work + 8 * C * D);
    load(k, work + 5 * C * D);
    load(q, work + 7 * C * D);
    load(st, work + 8 * C * D);
    pipe_barrier(PIPE_ALL);
    TRESHAPE(qt, q);
    gemm(k, st, work + 10 * C * D, D);
    gemm(qt, st, work + 9 * C * D, D);
  }
  signal_cube(2);
  pipe_barrier(PIPE_ALL);
}
