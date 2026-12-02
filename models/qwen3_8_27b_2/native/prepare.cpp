// SPDX-License-Identifier: Apache-2.0
#include "intrinsic.h"
#include "tensor.h"
#include <pto/pto-inst.hpp>
using namespace pto;
template <pipe_t S, pipe_t D> __aicore__ inline void SetWaitFlag(int i) {
  set_flag(S, D, (event_t)i);
  wait_flag(S, D, (event_t)i);
}
__aicore__ inline void PipeBarrierVec() { pipe_barrier(PIPE_V); }
template <class T>
__aicore__ inline __gm__ T *ptr(__gm__ int64_t *args, int i) {
  auto t = reinterpret_cast<__gm__ Tensor *>(args[i]);
  return reinterpret_cast<__gm__ T *>(t->buffer.addr) + t->start_offset;
}
constexpr int R = 16, D = 256, Heads = 6, Window = 2048;
template <typename T, int A, int B> using Vec = Tile<TileType::Vec, T, A, B>;
template <typename T, int C>
using GMRow = GlobalTensor<T, Shape<1, 1, 1, 1, C>, pto::Stride<1, 1, 1, C, 1>>;
__aicore__ inline void head(__gm__ bfloat16_t *input, __gm__ float *gamma,
                            __gm__ bfloat16_t *cos, __gm__ bfloat16_t *sin,
                            __gm__ bfloat16_t *out) {
  Vec<bfloat16_t, 1, D> bf;
  Vec<float, 1, D> x, square, ws, tmp;
  Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, 1, 1> one;
  Vec<float, 1, 8> rs, work;
  TASSIGN(bf, 0);
  TASSIGN(x, 512);
  TASSIGN(square, 1536);
  TASSIGN(ws, 2560);
  TASSIGN(tmp, 3584);
  TASSIGN(one, 4608);
  TASSIGN(rs, 4608);
  TASSIGN(work, 5120);
  GMRow<bfloat16_t, D> src(input), dst(out);
  GMRow<float, D> weight(gamma);
  TLOAD(bf, src);
  TLOAD(ws, weight);
  SetWaitFlag<PIPE_MTE2, PIPE_V>(0);
  TCVT(x, bf, RoundMode::CAST_NONE);
  PipeBarrierVec();
  TMUL(square, x, x);
  PipeBarrierVec();
  TROWSUM(one, square, tmp);
  PipeBarrierVec();
  TMULS(rs, rs, 1.f / D);
  PipeBarrierVec();
  TADDS(rs, rs, 1e-6f);
  PipeBarrierVec();
  TRSQRT<pto::RsqrtAlgorithm::HIGH_PRECISION>(rs, rs, work);
  SetWaitFlag<PIPE_V, PIPE_S>(0);
  TMULS(x, x, rs.GetValue(0));
  PipeBarrierVec();
  TMUL(x, x, ws);
  PipeBarrierVec();
  TCVT(bf, x, RoundMode::CAST_RINT);
  PipeBarrierVec();
  Vec<bfloat16_t, 1, 32> cb, sb, blo, bhi, bt0, bt1;
  Vec<float, 1, 32> c, f, lo, hi, a, b;
  TASSIGN(cb, 512);
  TASSIGN(sb, 576);
  TASSIGN(blo, 0);
  TASSIGN(bhi, 64);
  TASSIGN(bt0, 640);
  TASSIGN(bt1, 704);
  TASSIGN(c, 768);
  TASSIGN(f, 896);
  TASSIGN(lo, 1024);
  TASSIGN(hi, 1152);
  TASSIGN(a, 1280);
  TASSIGN(b, 1408);
  GMRow<bfloat16_t, 32> cg(cos), sg(sin);
  TLOAD(cb, cg);
  TLOAD(sb, sg);
  SetWaitFlag<PIPE_MTE2, PIPE_V>(0);
  TCVT(c, cb, RoundMode::CAST_NONE);
  TCVT(f, sb, RoundMode::CAST_NONE);
  TCVT(lo, blo, RoundMode::CAST_NONE);
  TCVT(hi, bhi, RoundMode::CAST_NONE);
  PipeBarrierVec();
  for (int part = 0; part < 2; ++part) {
    if (!part) {
      TMUL(a, lo, c);
      TMUL(b, hi, f);
    } else {
      TMUL(a, hi, c);
      TMUL(b, lo, f);
    }
    PipeBarrierVec();
    TCVT(bt0, a, RoundMode::CAST_RINT);
    TCVT(bt1, b, RoundMode::CAST_RINT);
    PipeBarrierVec();
    TCVT(a, bt0, RoundMode::CAST_NONE);
    TCVT(b, bt1, RoundMode::CAST_NONE);
    PipeBarrierVec();
    if (!part) {
      TSUB(a, a, b);
      PipeBarrierVec();
      TCVT(blo, a, RoundMode::CAST_RINT);
    } else {
      TADD(a, a, b);
      PipeBarrierVec();
      TCVT(bhi, a, RoundMode::CAST_RINT);
    }
    PipeBarrierVec();
  }
  SetWaitFlag<PIPE_V, PIPE_MTE3>(0);
  TSTORE(dst, bf);
  pipe_barrier(PIPE_ALL);
}

extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
  auto packed = ptr<bfloat16_t>(args, 0);
  auto qw = ptr<float>(args, 1), kw = ptr<float>(args, 2);
  auto cos = ptr<bfloat16_t>(args, 3), sin = ptr<bfloat16_t>(args, 4);
  auto pos = ptr<int32_t>(args, 5), owners = ptr<int32_t>(args, 6),
       table = ptr<int32_t>(args, 7);
  auto q = ptr<bfloat16_t>(args, 8), k = ptr<bfloat16_t>(args, 9),
       v = ptr<bfloat16_t>(args, 10);
  int page_size = args[11], cols = args[12], pool = args[13], rows = args[14];
  set_mask_norm();
  set_vector_mask(-1, -1);
  for (int task = get_block_idx(args); task < rows * 28;
       task += get_block_num(args)) {
    int row = task / 28, h = task % 28, position = pos[row];
    auto base = packed + row * 14336;
    if (h < 24)
      head(base + 2 * h * D, qw, cos + position * 32, sin + position * 32,
           q + (row * 24 + h) * D);
    else {
      int kv = h - 24, page = table[owners[row] * cols + position / page_size];
      int index = kv * pool + page * page_size + position % page_size;
      head(base + (48 + kv) * D, kw, cos + position * 32, sin + position * 32,
           k + index * D);
      Vec<bfloat16_t, 1, D> value;
      TASSIGN(value, 0);
      GMRow<bfloat16_t, D> src(base + (52 + kv) * D), dst(v + index * D);
      TLOAD(value, src);
      SetWaitFlag<PIPE_MTE2, PIPE_MTE3>(0);
      TSTORE(dst, value);
      pipe_barrier(PIPE_ALL);
    }
  }
}
