// SPDX-License-Identifier: Apache-2.0
#include "intrinsic.h"
#include "tensor.h"
#include <pto/pto-inst.hpp>
using namespace pto;

template <class T>
__aicore__ inline __gm__ T *ptr(__gm__ int64_t *args, int i) {
  auto t = reinterpret_cast<__gm__ Tensor *>(args[i]);
  return reinterpret_cast<__gm__ T *>(t->buffer.addr) + t->start_offset;
}

template <class T, int N>
using Row = GlobalTensor<T, Shape<1, 1, 1, 1, N>, pto::Stride<1, 1, 1, N, 1>>;

template <int W, int Panels = 1>
__aicore__ inline void quant(__gm__ int64_t *args) {
  auto x = ptr<bfloat16_t>(args, 0);
  auto q = ptr<int8_t>(args, 1);
  auto s = ptr<float>(args, 2);
  int width = args[3];
  int r = get_block_idx(args);
  Tile<TileType::Vec, bfloat16_t, 1, W> src;
  Tile<TileType::Vec, float, 1, W> vals, mag, tmp;
  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, 1, 1> peak;
  Tile<TileType::Vec, float, 1, 8> scale;
  Tile<TileType::Vec, int32_t, 1, W> ints;
  Tile<TileType::Vec, half, 1, W> halfs;
  Tile<TileType::Vec, int8_t, 1, W> dst;
  // Keep the complete MLP row in FP32 while finding the common scale.
  // Limit each reduction to one panel so all scratch still fits in UB.
  constexpr int work = 4 * W * Panels;
  static_assert(work + 10 * W + 64 <= 192 * 1024);
  TASSIGN(src, work);
  TASSIGN(mag, work + 2 * W);
  TASSIGN(tmp, work + 6 * W);
  TASSIGN(peak, work + 10 * W);
  TASSIGN(scale, work + 10 * W + 32);
  TASSIGN(ints, work + 2 * W);
  TASSIGN(halfs, work + 6 * W);
  TASSIGN(dst, work + 8 * W);
  float mx = 1e-4f;
  for (int c = 0; c < width; c += W) {
    TASSIGN(vals, Panels > 1 ? c * sizeof(float) : 0);
    Row<bfloat16_t, W> input(x + r * width + c);
    TLOAD(src, input);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    TCVT(vals, src, RoundMode::CAST_NONE);
    pipe_barrier(PIPE_V);
    TABS(mag, vals);
    pipe_barrier(PIPE_V);
    TROWMAX(peak, mag, tmp);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    mx = max(mx, peak.GetValue(0));
    pipe_barrier(PIPE_ALL);
  }
  TEXPANDS(scale, mx * (1.f / 127.f));
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  Row<float, 8> scales(s + r * 8);
  TSTORE(scales, scale);
  pipe_barrier(PIPE_ALL);
  for (int c = 0; c < width; c += W) {
    TASSIGN(vals, Panels > 1 ? c * sizeof(float) : 0);
    if (Panels == 1 && width != W) {
      Row<bfloat16_t, W> input(x + r * width + c);
      TLOAD(src, input);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
      wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
      TCVT(vals, src, RoundMode::CAST_NONE);
      pipe_barrier(PIPE_V);
    }
    TEXPANDS(mag, mx);
    TMULS(vals, vals, 127.f);
    pipe_barrier(PIPE_V);
    TDIV(vals, vals, mag);
    pipe_barrier(PIPE_V);
    TCVT(ints, vals, RoundMode::CAST_RINT);
    pipe_barrier(PIPE_V);
    TCVT(vals, ints, RoundMode::CAST_RINT);
    pipe_barrier(PIPE_V);
    TCVT(halfs, vals, RoundMode::CAST_RINT);
    pipe_barrier(PIPE_V);
    TCVT(dst, halfs, RoundMode::CAST_RINT);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    Row<int8_t, W> output(q + r * width + c);
    TSTORE(output, dst);
    pipe_barrier(PIPE_ALL);
  }
}

__aicore__ inline void normalize(__gm__ int64_t *args) {
  constexpr int W = 5120;
  int row = 0;
  auto x = ptr<bfloat16_t>(args, 0) + row * W,
       y = ptr<bfloat16_t>(args, 2) + row * W;
  auto w = ptr<float>(args, 1);
  Tile<TileType::Vec, bfloat16_t, 1, W> bf;
  Tile<TileType::Vec, float, 1, W> vals, square, weights;
  Tile<TileType::Vec, float, 1, 640> part, tmp;
  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, 1, 1> local;
  Tile<TileType::Vec, float, 1, 8> sum, term, work;
  TASSIGN(bf, 0);
  TASSIGN(vals, 2 * W);
  TASSIGN(square, 6 * W);
  TASSIGN(weights, 10 * W);
  TASSIGN(tmp, 14 * W);
  TASSIGN(sum, 16 * W);
  TASSIGN(local, 16 * W + 32);
  TASSIGN(term, 16 * W + 32);
  TASSIGN(work, 16 * W + 64);
  Row<bfloat16_t, W> xg(x), yg(y);
  Row<float, W> wg(w);
  TLOAD(bf, xg);
  TLOAD(weights, wg);
  pipe_barrier(PIPE_ALL);
  TCVT(vals, bf, RoundMode::CAST_NONE);
  pipe_barrier(PIPE_V);
  TMUL(square, vals, vals);
  TEXPANDS(sum, 0.f);
  pipe_barrier(PIPE_V);
  for (int col = 0; col < W; col += 640) {
    TASSIGN(part, 6 * W + col * 4);
    TROWSUM(local, part, tmp);
    pipe_barrier(PIPE_V);
    TADD(sum, sum, term);
    pipe_barrier(PIPE_V);
  }
  TMULS(sum, sum, 1.f / W);
  pipe_barrier(PIPE_V);
  TADDS(sum, sum, 1e-6f);
  pipe_barrier(PIPE_V);
  TRSQRT<pto::RsqrtAlgorithm::HIGH_PRECISION>(sum, sum, work);
  set_flag(PIPE_V, PIPE_S, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
  TMULS(vals, vals, sum.GetValue(0));
  pipe_barrier(PIPE_V);
  TMUL(vals, vals, weights);
  pipe_barrier(PIPE_V);
  TCVT(bf, vals, RoundMode::CAST_RINT);
  pipe_barrier(PIPE_ALL);
  TSTORE(yg, bf);
  pipe_barrier(PIPE_ALL);
}

extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
  if (!args[3])
    normalize(args);
  else if (args[3] == 17408)
    quant<8704, 2>(args);
  else if (args[3] == 6144)
    quant<6144>(args);
  else if (args[3] == 5120)
    quant<5120>(args);
  else
    quant<1024>(args);
}
