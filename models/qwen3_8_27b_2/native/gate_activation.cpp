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
template <class T, int R, int C>
using GM =
    GlobalTensor<T, Shape<1, 1, 1, R, C>, pto::Stride<1, 1, 1, DYNAMIC, 1>>;
template <int M, int N, int Active = M>
__aicore__ inline void scale(__gm__ int64_t *args) {
  constexpr int R = Active == 1 ? 1 : Active / 2;
  int rows = args[9], columns = args[8], block = get_block_idx(args),
      lane = get_sub_block_id(args);
  int blocks = get_block_num(args), tasks = rows / Active * (columns / N);
  auto ws = ptr<float>(args, 2);
  auto xs = ptr<float>(args, 3);
  auto sums = ptr<int32_t>(args, 4);
  auto output = ptr<bfloat16_t>(args, 5);
  Tile<TileType::Vec, int32_t, R, N> src;
  Tile<TileType::Vec, float, R, N> f;
  Tile<TileType::Vec, bfloat16_t, R, N> dst;
  Tile<TileType::Vec, float, R, 8> row_scale;
  Tile<TileType::Vec, float, 1, N> chan_scale;
  TASSIGN(src, 0);
  TASSIGN(f, 4 * R * N);
  TASSIGN(dst, 8 * R * N);
  TASSIGN(row_scale, 10 * R * N);
  TASSIGN(chan_scale, 10 * R * N + 32 * R);
  for (int t = block, wave = 0; t < tasks; t += blocks, ++wave) {
    if constexpr (Active == 1) {
      if (lane != 0) {
        wait_flag_dev(wave % 2);
        if (t + 2 * blocks < tasks)
          ffts_cross_core_sync(PIPE_MTE3, 1 | (2 << 4) | ((2 + wave % 2) << 8));
        continue;
      }
    }
    int row = t % (rows / Active) * Active + lane * R,
        col = t / (rows / Active) * N;
    GM<float, R, 8> xg(xs + row * 8, {1, 1, 1, R, 8}, {1, 1, 1, 8, 1});
    TLOAD(row_scale, xg);
    if (args[10] == 1) {
      GM<float, 1, N / 2> gs(ws + col / 2, {1, 1, 1, 1, N / 2},
                             {1, 1, 1, N / 2, 1});
      GM<float, 1, N / 2> us(ws + columns / 2 + col / 2, {1, 1, 1, 1, N / 2},
                             {1, 1, 1, N / 2, 1});
      Tile<TileType::Vec, float, 1, N / 2> gscale, uscale;
      TASSIGN(gscale, 10 * R * N + 32 * R);
      TASSIGN(uscale, 10 * R * N + 32 * R + 2 * N);
      TLOAD(gscale, gs);
      TLOAD(uscale, us);
    } else {
      GM<float, 1, N> chans(ws + col, {1, 1, 1, 1, N}, {1, 1, 1, N, 1});
      TLOAD(chan_scale, chans);
    }
    wait_flag_dev(wave % 2);
    GM<int32_t, R, N> ig(sums + ((block * 2 + wave % 2) * M + lane * R) * N,
                         {1, 1, 1, R, N}, {1, 1, 1, N, 1});
    TLOAD(src, ig);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    TCVT(f, src, RoundMode::CAST_RINT);
    pipe_barrier(PIPE_V);
    TCOLEXPANDMUL(f, f, chan_scale);
    pipe_barrier(PIPE_V);
    TROWEXPANDMUL(f, f, row_scale);
    pipe_barrier(PIPE_V);
    TCVT(dst, f, RoundMode::CAST_RINT);
    pipe_barrier(PIPE_V);
    if (args[10] == 1) {
      TCVT(f, dst, RoundMode::CAST_NONE);
      pipe_barrier(PIPE_V);
      using HalfF =
          Tile<TileType::Vec, float, R, N, BLayout::RowMajor, R, N / 2>;
      using HalfB =
          Tile<TileType::Vec, bfloat16_t, R, N, BLayout::RowMajor, R, N / 2>;
      HalfF gate, up, den;
      HalfB rounded;
      TASSIGN(gate, 4 * R * N);
      TASSIGN(up, 4 * R * N + N / 2 * 4);
      TASSIGN(den, 0);
      TASSIGN(rounded, 8 * R * N);
      TNEG(den, gate);
      pipe_barrier(PIPE_V);
      TEXP(den, den);
      pipe_barrier(PIPE_V);
      TADDS(den, den, 1.f);
      pipe_barrier(PIPE_V);
      TDIV(gate, gate, den);
      pipe_barrier(PIPE_V);
      TCVT(rounded, gate, RoundMode::CAST_RINT);
      pipe_barrier(PIPE_V);
      TCVT(gate, rounded, RoundMode::CAST_NONE);
      pipe_barrier(PIPE_V);
      TMUL(gate, gate, up);
      pipe_barrier(PIPE_V);
      TCVT(rounded, gate, RoundMode::CAST_RINT);
      set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
      wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
      GM<bfloat16_t, R, N / 2> og(
          output + int64_t(row) * (columns / 2) + col / 2, {1, 1, 1, R, N / 2},
          {1, 1, 1, columns / 2, 1});
      TSTORE(og, rounded);
    } else {
      if (args[10] == 2) {
        TCVT(f, dst, RoundMode::CAST_NONE);
        pipe_barrier(PIPE_ALL);
        auto skip = ptr<bfloat16_t>(args, 6);
        GM<bfloat16_t, R, N> res(skip + int64_t(row) * columns + col,
                                 {1, 1, 1, R, N}, {1, 1, 1, columns, 1});
        TLOAD(dst, res);
        pipe_barrier(PIPE_ALL);
        Tile<TileType::Vec, float, R, N> addend;
        TASSIGN(addend, 0);
        TCVT(addend, dst, RoundMode::CAST_NONE);
        pipe_barrier(PIPE_V);
        TADD(f, f, addend);
        pipe_barrier(PIPE_V);
        TCVT(dst, f, RoundMode::CAST_RINT);
      }
      pipe_barrier(PIPE_ALL);
      GM<bfloat16_t, R, N> og(output + int64_t(row) * columns + col,
                              {1, 1, 1, R, N}, {1, 1, 1, columns, 1});
      TSTORE(og, dst);
    }
    pipe_barrier(PIPE_ALL);
    if (t + 2 * blocks < tasks)
      ffts_cross_core_sync(PIPE_MTE3, 1 | (2 << 4) | ((2 + wave % 2) << 8));
  }
}
extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
  if (args[9] == 1)
    scale<16, 256, 1>(args);
  else if (args[9] == 8)
    scale<16, 256, 8>(args);
  else if (args[9] == 16)
    scale<16, 256>(args);
  else if (args[9] == 32)
    scale<32, 256>(args);
  else if (args[9] == 64)
    scale<64, 256>(args);
  else
    scale<128, 256>(args);
}
