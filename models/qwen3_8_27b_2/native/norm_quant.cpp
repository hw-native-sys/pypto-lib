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

extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
  // Match the eight 640-column FP32 reductions used by the compiled RMSNorm.
  // The BF16 residual and normalization roundings precede signed quantization.
  constexpr int W = 5120;
  int row = get_block_idx(args);
  bool post = args[6] != 0;
  auto x = ptr<bfloat16_t>(args, 0) + row * W,
       y = ptr<bfloat16_t>(args, 3) + row * W;
  auto w = ptr<float>(args, 2);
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
  Tile<TileType::Vec, bfloat16_t, 1, W> dbf;
  Tile<TileType::Vec, float, 1, W> df;
  TASSIGN(dbf, 17 * W);
  TASSIGN(df, 19 * W);
  Row<bfloat16_t, W> dg(ptr<bfloat16_t>(args, 1) + row * W);
  Row<bfloat16_t, W> sg(ptr<bfloat16_t>(args, 3) + row * W);
  if (post) {
    TLOAD(dbf, dg);
  }
  TLOAD(bf, xg);
  TLOAD(weights, wg);
  pipe_barrier(PIPE_ALL);
  TCVT(vals, bf, RoundMode::CAST_NONE);
  pipe_barrier(PIPE_V);
  if (post) {
    TCVT(df, dbf, RoundMode::CAST_NONE);
    pipe_barrier(PIPE_V);
    TADD(vals, vals, df);
    pipe_barrier(PIPE_V);
    TCVT(bf, vals, RoundMode::CAST_RINT);
    pipe_barrier(PIPE_ALL);
    TSTORE(sg, bf);
    pipe_barrier(PIPE_ALL);
    TCVT(vals, bf, RoundMode::CAST_NONE);
    pipe_barrier(PIPE_V);
  }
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
  if (!post) {
    TSTORE(yg, bf);
    pipe_barrier(PIPE_ALL);
  }
  TCVT(vals, bf, RoundMode::CAST_NONE);
  pipe_barrier(PIPE_V);
  Tile<TileType::Vec, float, 1, W> absolute, working;
  TASSIGN(absolute, 6 * W);
  TASSIGN(working, 10 * W);
  TABS(absolute, vals);
  pipe_barrier(PIPE_V);
  TROWMAX(local, absolute, working);
  pipe_barrier(PIPE_ALL);
  float peak = max(1e-4f, local.GetValue(0));
  TEXPANDS(sum, peak * (1.f / 127.f));
  pipe_barrier(PIPE_ALL);
  Row<float, 8> scale_out(ptr<float>(args, 5) + row * 8);
  TSTORE(scale_out, sum);
  TEXPANDS(absolute, peak);
  TMULS(vals, vals, 127.f);
  pipe_barrier(PIPE_V);
  TDIV(vals, vals, absolute);
  pipe_barrier(PIPE_V);
  Tile<TileType::Vec, int32_t, 1, W> integer;
  Tile<TileType::Vec, half, 1, W> narrow;
  Tile<TileType::Vec, int8_t, 1, W> q;
  TASSIGN(integer, 6 * W);
  TASSIGN(narrow, 10 * W);
  TASSIGN(q, 12 * W);
  TCVT(integer, vals, RoundMode::CAST_RINT);
  pipe_barrier(PIPE_V);
  TCVT(vals, integer, RoundMode::CAST_RINT);
  pipe_barrier(PIPE_V);
  TCVT(narrow, vals, RoundMode::CAST_RINT);
  pipe_barrier(PIPE_V);
  TCVT(q, narrow, RoundMode::CAST_RINT);
  pipe_barrier(PIPE_ALL);
  Row<int8_t, W> qg(ptr<int8_t>(args, 4) + row * W);
  TSTORE(qg, q);
  pipe_barrier(PIPE_ALL);
}
