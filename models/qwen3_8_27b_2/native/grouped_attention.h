// SPDX-License-Identifier: Apache-2.0
#pragma once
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
using Wide =
    Tile<TileType::Vec, float, 1, Window, BLayout::RowMajor, 1, DYNAMIC>;
using Narrow =
    Tile<TileType::Vec, bfloat16_t, 1, Window, BLayout::RowMajor, 1, DYNAMIC>;
using Scalar = Tile<TileType::Vec, float, 1, 8, BLayout::RowMajor, 1, 1>;
// Fixed UB regions. Matrix operands are reused between QK and PV. Score rows
// survive the softmax so each cache panel is fetched once for six queries.
constexpr int BF = 0, KV = 2 * R * D, Product = 6 * R * D, Temp = 10 * R * D;
constexpr int Query = 14 * R * D, Sum = Query + Heads * 4 * D,
              Scores = Sum + Heads * 4 * D;
constexpr int SoftTmp = Scores + Heads * 4 * Window,
              Rounded = SoftTmp + 4 * Window;
constexpr int Mass = Rounded + 2 * Window,
              RowTmp = Mass + Heads * (Window / R) * 32 + 32;
constexpr int Totals = RowTmp + 4 * D;
static_assert(Totals + Heads * 32 <= 192 * 1024);

__aicore__ inline void load_panel(__gm__ bfloat16_t *cache, int valid,
                                  int stride) {
  // Clear missing V lanes to avoid a NaN from a stale row in zero-weight
  // products.
  Vec<int16_t, R, D> zero;
  TASSIGN(zero, BF);
  if (valid < R) {
    TEXPANDS(zero, int16_t(0));
    SetWaitFlag<PIPE_V, PIPE_MTE2>(0);
  }
  Tile<TileType::Vec, bfloat16_t, R, D, BLayout::RowMajor, DYNAMIC, D> src(
      valid);
  Vec<bfloat16_t, R, D> all;
  Vec<float, R, D> f;
  TASSIGN(src, BF);
  TASSIGN(all, BF);
  TASSIGN(f, KV);
  GlobalTensor<bfloat16_t, Shape<1, 1, 1, DYNAMIC, D>,
               pto::Stride<1, 1, 1, DYNAMIC, 1>>
      input(cache, {1, 1, 1, valid, D}, {1, 1, 1, stride, 1});
  TLOAD(src, input);
  SetWaitFlag<PIPE_MTE2, PIPE_V>(0);
  TCVT(f, all, RoundMode::CAST_NONE);
  // The next panel can replace BF once conversion finishes.
  SetWaitFlag<PIPE_V, PIPE_MTE2>(1);
  PipeBarrierVec();
}

__aicore__ inline void dot_products(uint32_t start) {
  // Pair adjacent query heads in contiguous scratch. Keep the 16 x 256
  // FP32 row sum tree: (lanes 0+64) + (128+192), then vcadd.
  Vec<float, R, D> keys, left, right;
  Vec<float, 2 * R, D> both;
  TASSIGN(keys, KV);
  TASSIGN(left, Product);
  TASSIGN(right, Temp);
  TASSIGN(both, Product);
  static_assert(Temp == Product + R * D * sizeof(float));
  for (int h = 0; h < Heads; h += 2) {
    Vec<float, 1, D> q0, q1;
    Vec<float, 1, R> a, b;
    TASSIGN(q0, Query + h * 4 * D);
    TASSIGN(q1, Query + (h + 1) * 4 * D);
    TASSIGN(a, Scores + (h * Window + start) * 4);
    TASSIGN(b, Scores + ((h + 1) * Window + start) * 4);
    TCOLEXPANDMUL(left, keys, q0);
    TCOLEXPANDMUL(right, keys, q1);
    PipeBarrierVec();
    auto x = both.data();
    vadd(x, x, x + 64, 4 * R, 1, 1, 1, 16, 16, 16);
    PipeBarrierVec();
    vadd(x, x, x + 128, 2 * R, 1, 1, 1, 32, 32, 32);
    PipeBarrierVec();
    vcadd(a.data(), left.data(), R, 1, 1, 32, false);
    vcadd(b.data(), right.data(), R, 1, 1, 32, false);
    PipeBarrierVec();
  }
}

__aicore__ inline float scale_and_peak(int h, uint32_t valid, bool need_peak) {
  Wide scores(valid), tmp(valid);
  Scalar maximum;
  TASSIGN(scores, Scores + h * Window * 4);
  TASSIGN(tmp, SoftTmp);
  TASSIGN(maximum, RowTmp);
  TMULS(scores, scores, 0.0625f);
  PipeBarrierVec();
  if (!need_peak)
    return 0.f;
  TROWMAX(maximum, scores, tmp);
  SetWaitFlag<PIPE_V, PIPE_S>(0);
  return maximum.GetValue(0);
}

__aicore__ inline void softmax(int h, uint32_t valid, float peak) {
  uint32_t padded = (valid + R - 1) / R * R, groups = padded / R;
  Wide scores(valid), out(padded);
  Narrow rounded(valid);
  Tile<TileType::Vec, int16_t, 1, Window, BLayout::RowMajor, 1, DYNAMIC> zero(
      padded);
  unsigned addr = Scores + h * Window * 4;
  TASSIGN(scores, addr);
  TASSIGN(out, addr);
  TASSIGN(rounded, Rounded);
  TASSIGN(zero, Rounded);
  TADDS(scores, scores, -peak);
  PipeBarrierVec();
  TEXP(scores, scores);
  PipeBarrierVec();
  // Preserve the established 16-key FP32 mass sum and PV reduction order.
  if (valid < padded) {
    Vec<float, 1, R> last;
    Tile<TileType::Vec, float, 1, R, BLayout::RowMajor, 1, DYNAMIC> src(valid %
                                                                        R),
        dst(valid % R);
    TASSIGN(last, SoftTmp);
    TASSIGN(dst, SoftTmp);
    TASSIGN(src, addr + (padded - R) * 4);
    TEXPANDS(last, 0.f);
    PipeBarrierVec();
    TADDS(dst, src, 0.f);
    PipeBarrierVec();
    Vec<float, 1, R> tail;
    TASSIGN(tail, addr + (padded - R) * 4);
    TMOV(tail, last);
    PipeBarrierVec();
  }
  Tile<TileType::Vec, float, Window / R, R, BLayout::RowMajor, DYNAMIC, R>
      blocks(groups), scratch(groups);
  Tile<TileType::Vec, float, Window / R, 8, BLayout::RowMajor, DYNAMIC, 1> sums(
      groups);
  TASSIGN(blocks, addr);
  TASSIGN(scratch, SoftTmp);
  TASSIGN(sums, Mass + h * (Window / R) * 32);
  TROWSUM(sums, blocks, scratch);
  TEXPANDS(zero, int16_t(0));
  PipeBarrierVec();
  TCVT(rounded, scores, RoundMode::CAST_RINT);
  PipeBarrierVec();
  Narrow all(padded);
  TASSIGN(all, Rounded);
  TCVT(out, all, RoundMode::CAST_NONE);
  PipeBarrierVec();
}

// A vector lane per head preserves the sequential order of the block sums
// without a scalar read and add for every head and every 16 keys.
__aicore__ inline void inverse_masses(uint32_t groups, bool last,
                                      float (&reciprocal)[Heads]) {
  constexpr int Blocks = Window / R;
  Vec<float, 1, Heads * 8> totals;
  Tile<TileType::Vec, float, Heads, Blocks * 8> mass_blocks;
  TASSIGN(totals, Totals);
  TASSIGN(mass_blocks, Mass);
  // Each vcadd result occupies lane zero of a 32-byte block. One vadd
  // accumulates the same block index across all six heads.
  set_vector_mask(0, 0x010101010101ULL);
  // Zero repeat stride on the second operand retains the running
  // total. The first operand advances by one block per 16 keys.
  vadd(totals.data(), mass_blocks.data(), totals.data(), groups, 1, Blocks, 1,
       0, 1, 0);
  PipeBarrierVec();
  set_vector_mask(-1, -1);
  if (!last)
    return;
  Vec<float, 1, Heads * 8> inverse;
  TASSIGN(inverse, SoftTmp);
  TRECIP(inverse, totals);
  SetWaitFlag<PIPE_V, PIPE_S>(0);
  for (int h = 0; h < Heads; ++h)
    reciprocal[h] = inverse.GetValue(h * 8);
}

__aicore__ inline void accumulate_values(uint32_t start) {
  // Reuse the QK scratch for a second head. Accumulate in the first
  // product row, preserving the original sequential 16-key sum.
  Vec<float, R, D> values, left, right;
  Vec<float, 1, D> first, second;
  TASSIGN(values, KV);
  TASSIGN(left, Product);
  TASSIGN(right, Temp);
  TASSIGN(first, Product);
  TASSIGN(second, Temp);
  for (int h = 0; h < Heads; h += 2) {
    Tile<TileType::Vec, float, R, 1, BLayout::ColMajor, R, 1> p, q;
    Vec<float, 1, D> a, b;
    TASSIGN(p, Scores + (h * Window + start) * 4);
    TASSIGN(q, Scores + ((h + 1) * Window + start) * 4);
    TASSIGN(a, Sum + h * 4 * D);
    TASSIGN(b, Sum + (h + 1) * 4 * D);
    TROWEXPANDMUL(left, values, p);
    TROWEXPANDMUL(right, values, q);
    PipeBarrierVec();
    for (int c = 0; c < D; c += 64) {
      vadd(first.data() + c, left.data() + D + c, first.data() + c, R - 1, 1, 1,
           1, 0, D / 8, 0);
      vadd(second.data() + c, right.data() + D + c, second.data() + c, R - 1, 1,
           1, 1, 0, D / 8, 0);
    }
    PipeBarrierVec();
    TADD(a, a, first);
    TADD(b, b, second);
    PipeBarrierVec();
  }
}

__aicore__ inline void finish(__gm__ bfloat16_t *gate, __gm__ bfloat16_t *out,
                              int h, float inv) {
  Vec<float, 1, D> sum, g, one;
  Vec<bfloat16_t, 1, D> bf, gbf;
  TASSIGN(sum, Sum + h * 4 * D);
  TASSIGN(g, KV);
  TASSIGN(one, Product);
  TASSIGN(bf, BF);
  TASSIGN(gbf, BF + 2 * D);
  GMRow<bfloat16_t, D> gin(gate), dst(out);
  TLOAD(gbf, gin);
  SetWaitFlag<PIPE_MTE2, PIPE_V>(0);
  TCVT(g, gbf, RoundMode::CAST_NONE);
  TMULS(sum, sum, inv);
  PipeBarrierVec();
  TMULS(g, g, -1.f);
  TCVT(bf, sum, RoundMode::CAST_RINT);
  PipeBarrierVec();
  TEXP(g, g);
  TCVT(sum, bf, RoundMode::CAST_NONE);
  PipeBarrierVec();
  TADDS(g, g, 1.f);
  TEXPANDS(one, 1.f);
  PipeBarrierVec();
  TRECIP(one, g);
  PipeBarrierVec();
  TCVT(gbf, one, RoundMode::CAST_RINT);
  PipeBarrierVec();
  TCVT(g, gbf, RoundMode::CAST_NONE);
  PipeBarrierVec();
  TMUL(sum, sum, g);
  PipeBarrierVec();
  TCVT(bf, sum, RoundMode::CAST_RINT);
  SetWaitFlag<PIPE_V, PIPE_MTE3>(0);
  TSTORE(dst, bf);
  pipe_barrier(PIPE_ALL);
}

template <int Scalar, bool Dual>
__aicore__ inline void grouped_attention(__gm__ int64_t *args) {
  auto q = ptr<bfloat16_t>(args, 0), k = ptr<bfloat16_t>(args, 1),
       v = ptr<bfloat16_t>(args, 2), gates = ptr<bfloat16_t>(args, 3);
  auto positions = ptr<int32_t>(args, 4), owners = ptr<int32_t>(args, 5),
       table = ptr<int32_t>(args, 6);
  auto out = ptr<bfloat16_t>(args, 7);
  int page_size = args[Scalar + 0], pages_per_request = args[Scalar + 1],
      pool = args[Scalar + 2], tokens = args[Scalar + 3];
  set_mask_norm();
  set_vector_mask(-1, -1);
  int first = get_block_idx(args), step = get_block_num(args);
  if constexpr (Dual) {
    first = 2 * first + get_sub_block_id(args);
    step *= 2;
  }
  for (int task = first; task < tokens * 4; task += step) {
    int kv = task % 4, t = task / 4, valid = positions[t] + 1;
    Vec<float, Heads, D> sums;
    TASSIGN(sums, Sum);
    TEXPANDS(sums, 0.f);
    Vec<float, 1, Heads * 8> totals;
    TASSIGN(totals, Totals);
    TEXPANDS(totals, 0.f);
    for (int h = 0; h < Heads; ++h) {
      Vec<bfloat16_t, 1, D> bf;
      Vec<float, 1, D> f;
      TASSIGN(bf, BF + h * 2 * D);
      TASSIGN(f, Query + h * 4 * D);
      GMRow<bfloat16_t, D> src(q + (t * 24 + kv * Heads + h) * D);
      TLOAD(bf, src);
      SetWaitFlag<PIPE_MTE2, PIPE_V>(0);
      TCVT(f, bf, RoundMode::CAST_NONE);
    }
    pipe_barrier(PIPE_ALL);
    float reciprocal[Heads], peaks[Heads];
    // Walk the windows backwards for the global maxima. The first window's
    // scores remain in UB and need no second dot product pass.
    const int last = (valid - 1) / Window;
    auto pages = table + owners[t] * pages_per_request;
    for (int window = -last; window <= last; ++window) {
      int start = (window < 0 ? -window : window) * Window;
      int count = min(Window, valid - start);
      for (int j = 0; j < count; j += R) {
        int position = start + j;
        int page = pages[position / page_size];
        uint64_t off =
            (uint64_t(kv) * pool + page * page_size + position % page_size) * D;
        load_panel(k + off, min(R, count - j), D);
        dot_products(j);
      }
      for (int h = 0; h < Heads; ++h) {
        float peak = scale_and_peak(h, count, window <= 0);
        if (window <= 0)
          peaks[h] = window == -last ? peak : max(peaks[h], peak);
      }
      if (window < 0)
        continue;
      for (int h = 0; h < Heads; ++h)
        softmax(h, count, peaks[h]);
      inverse_masses((count + R - 1) / R, window == last, reciprocal);
      for (int j = 0; j < count; j += R) {
        int position = start + j;
        int page = pages[position / page_size];
        uint64_t off =
            (uint64_t(kv) * pool + page * page_size + position % page_size) * D;
        load_panel(v + off, min(R, count - j), D);
        accumulate_values(j);
      }
    }
    uint64_t row = t;
    for (int h = 0; h < Heads; ++h)
      finish(gates + row * 14336 + (kv * Heads + h) * 2 * D + D,
             out + (row * 24 + kv * Heads + h) * D, h, reciprocal[h]);
  }
}
