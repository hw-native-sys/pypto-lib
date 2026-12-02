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
static_assert(RowTmp + 8 * D < 192 * 1024);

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
  PipeBarrierVec();
}

__aicore__ inline void dot_products(uint32_t start) {
  Vec<float, R, D> keys, product, tmp;
  TASSIGN(keys, KV);
  TASSIGN(product, Product);
  TASSIGN(tmp, Temp);
  for (int h = 0; h < Heads; ++h) {
    Vec<float, 1, D> q;
    Tile<TileType::Vec, float, R, 1, BLayout::ColMajor, R, 1> dots;
    TASSIGN(q, Query + h * 4 * D);
    TASSIGN(dots, Scores + (h * Window + start) * 4);
    TCOLEXPANDMUL(product, keys, q);
    PipeBarrierVec();
    TROWSUM(dots, product, tmp);
    PipeBarrierVec();
  }
}

__aicore__ inline void softmax(int h, uint32_t valid) {
  uint32_t padded = (valid + R - 1) / R * R, groups = padded / R;
  Wide scores(valid), tmp(valid), out(padded);
  Narrow rounded(valid);
  Tile<TileType::Vec, int16_t, 1, Window, BLayout::RowMajor, 1, DYNAMIC> zero(
      padded);
  Scalar maximum;
  unsigned addr = Scores + h * Window * 4;
  TASSIGN(scores, addr);
  TASSIGN(out, addr);
  TASSIGN(tmp, SoftTmp);
  TASSIGN(rounded, Rounded);
  TASSIGN(zero, Rounded);
  TASSIGN(maximum, RowTmp);
  TMULS(scores, scores, 0.0625f);
  PipeBarrierVec();
  TROWMAX(maximum, scores, tmp);
  SetWaitFlag<PIPE_V, PIPE_S>(0);
  TADDS(scores, scores, -maximum.GetValue(0));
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
__aicore__ inline void inverse_masses(uint32_t groups,
                                      float (&reciprocal)[Heads]) {
  constexpr int Blocks = Window / R;
  Vec<float, 1, Heads * 8> totals;
  Tile<TileType::Vec, float, Heads, Blocks * 8> mass_blocks;
  TASSIGN(totals, RowTmp);
  TASSIGN(mass_blocks, Mass);
  TEXPANDS(totals, 0.f);
  PipeBarrierVec();
  // Each vcadd result occupies lane zero of a 32-byte block. One vadd
  // accumulates the same block index across all six heads.
  set_vector_mask(0, 0x010101010101ULL);
  for (uint32_t i = 0; i < groups; ++i) {
    vadd(totals.data(), totals.data(), mass_blocks.data() + 8 * i, 1, 1, 1,
         Blocks, 0, 0, 0);
    PipeBarrierVec();
  }
  set_vector_mask(-1, -1);
  Vec<float, 1, Heads * 8> inverse;
  TASSIGN(inverse, SoftTmp);
  TRECIP(inverse, totals);
  SetWaitFlag<PIPE_V, PIPE_S>(0);
  for (int h = 0; h < Heads; ++h)
    reciprocal[h] = inverse.GetValue(h * 8);
}

__aicore__ inline void accumulate_values(uint32_t start) {
  Vec<float, R, D> values, product, tmp;
  Vec<float, 1, D> block;
  TASSIGN(values, KV);
  TASSIGN(product, Product);
  TASSIGN(tmp, Temp);
  TASSIGN(block, RowTmp);
  for (int h = 0; h < Heads; ++h) {
    Tile<TileType::Vec, float, R, 1, BLayout::ColMajor, R, 1> p;
    Vec<float, 1, D> sum;
    TASSIGN(p, Scores + (h * Window + start) * 4);
    TASSIGN(sum, Sum + h * 4 * D);
    TROWEXPANDMUL(product, values, p);
    PipeBarrierVec();
    pto_copy_ubuf_to_ubuf(block.data(), product.data(), 1, D / 8, 0, 0);
    PipeBarrierVec();
    for (int c = 0; c < D; c += 64)
      vadd(block.data() + c, product.data() + D + c, block.data() + c, R - 1, 1,
           1, 1, 0, D / 8, 0);
    PipeBarrierVec();
    TADD(sum, sum, block);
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
    float reciprocal[Heads];
    for (int pass = 0; pass < 2; ++pass) {
      for (uint32_t j = 0; j < valid; j += R) {
        int page = table[owners[t] * pages_per_request + j / page_size];
        uint64_t off =
            (uint64_t(kv) * pool + page * page_size + j % page_size) * D;
        int stride = D;
        int live = min(uint32_t(R), valid - j);
        load_panel((pass ? v : k) + off, live, stride);
        if (pass)
          accumulate_values(j);
        else
          dot_products(j);
        pipe_barrier(PIPE_ALL);
      }
      if (!pass) {
        for (int h = 0; h < Heads; ++h)
          softmax(h, valid);
        inverse_masses((valid + R - 1) / R, reciprocal);
      }
    }
    uint64_t row = t;
    for (int h = 0; h < Heads; ++h)
      finish(gates + row * 14336 + (kv * Heads + h) * 2 * D + D,
             out + (row * 24 + kv * Heads + h) * D, h, reciprocal[h]);
  }
}
