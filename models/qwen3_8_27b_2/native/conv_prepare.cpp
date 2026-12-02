// SPDX-License-Identifier: Apache-2.0
// Stage overlapping four-tap windows, then publish normalized Q/K or BF16
// values.
#include "intrinsic.h"
#include "tensor.h"
#include <pto/pto-inst.hpp>
using namespace pto;

template <class T>
__aicore__ inline __gm__ T *ptr(__gm__ int64_t *args, int i) {
  auto t = reinterpret_cast<__gm__ Tensor *>(args[i]);
  return reinterpret_cast<__gm__ T *>(t->buffer.addr) + t->start_offset;
}
template <class T>
using RG =
    GlobalTensor<T, Shape<1, 1, 1, 1, 128>, pto::Stride<1, 1, 1, 128, 1>>;
template <class T, int C>
using Panel = GlobalTensor<T, Shape<1, 1, 1, DYNAMIC, C>,
                           pto::Stride<1, 1, 1, DYNAMIC, 1>>;
template <class T, int C>
using Local = Tile<TileType::Vec, T, 16, C, BLayout::RowMajor, DYNAMIC, C>;
__aicore__ inline void normalize_qk(Local<float, 128> &x, int n) {
  Local<float, 128> squares(n), temp(n);
  Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, DYNAMIC, 1> col(n);
  Tile<TileType::Vec, float, 1, 16> rs, work;
  TASSIGN(squares, 73728);
  TASSIGN(temp, 81920);
  TASSIGN(col, 90112);
  TASSIGN(rs, 90112);
  TASSIGN(work, 90368);
  TMUL(squares, x, x);
  pipe_barrier(PIPE_V);
  TROWSUM(col, squares, temp);
  pipe_barrier(PIPE_V);
  TADDS(rs, rs, 1e-6f);
  pipe_barrier(PIPE_V);
  TRSQRT<pto::RsqrtAlgorithm::HIGH_PRECISION>(rs, rs, work);
  pipe_barrier(PIPE_V);
  TROWEXPANDMUL(x, x, col);
  pipe_barrier(PIPE_V);
}
extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
  constexpr int D = 128;
  int head = get_block_idx(args), length = args[5];
  auto packed = ptr<bfloat16_t>(args, 0) + head * D,
       taps = ptr<bfloat16_t>(args, 1) + head * D,
       history = ptr<bfloat16_t>(args, 2) + head * D;
  auto stacked =
      ptr<float>(args, 3) + ((head % 16) * 256 + (head < 16 ? 128 : 0)) * D;
  auto values = ptr<bfloat16_t>(args, 4) + head * D;
  set_mask_norm();
  set_vector_mask(-1, -1);
  using BF =
      Tile<TileType::Vec, bfloat16_t, 19, D, BLayout::RowMajor, DYNAMIC, D>;
  using Weight = Tile<TileType::Vec, float, 1, D>;
  BF tap(4);
  TASSIGN(tap, 16384);
  Panel<bfloat16_t, D> wg(taps, {1, 1, 1, 4, D}, {1, 1, 1, 10240, 1});
  TLOAD(tap, wg);
  pipe_barrier(PIPE_ALL);
  Tile<TileType::Vec, float, 19, D, BLayout::RowMajor, DYNAMIC, D> floats(4);
  TASSIGN(floats, 18432);
  TCVT(floats, tap, RoundMode::CAST_NONE);
  pipe_barrier(PIPE_V);
  for (int r = 0; r < 128; r += 16) {
    int n = max(0, min(16, length - r));
    if (!n) {
      if (head < 32) {
        Local<float, D> zero(16);
        TASSIGN(zero, 0);
        TEXPANDS(zero, 0.f);
        pipe_barrier(PIPE_ALL);
        Panel<float, D> og(stacked + r * D, {1, 1, 1, 16, D}, {1, 1, 1, D, 1});
        TSTORE(og, zero);
        pipe_barrier(PIPE_ALL);
      }
      continue;
    }
    BF window(n + 3);
    TASSIGN(window, 0);
    if (!r) {
      BF before(3), current(n);
      TASSIGN(before, 0);
      TASSIGN(current, 3 * D * 2);
      Panel<bfloat16_t, D> hg(history + 10240, {1, 1, 1, 3, D},
                              {1, 1, 1, 10240, 1}),
          xg(packed, {1, 1, 1, n, D}, {1, 1, 1, 16384, 1});
      TLOAD(before, hg);
      TLOAD(current, xg);
    } else {
      Panel<bfloat16_t, D> xg(packed + (r - 3) * 16384, {1, 1, 1, n + 3, D},
                              {1, 1, 1, 16384, 1});
      TLOAD(window, xg);
    }
    pipe_barrier(PIPE_ALL);
    Tile<TileType::Vec, float, 19, D, BLayout::RowMajor, DYNAMIC, D> wf(n + 3);
    TASSIGN(wf, 24576);
    TCVT(wf, window, RoundMode::CAST_NONE);
    pipe_barrier(PIPE_V);
    Local<float, D> sum(n), piece(n), shift(n);
    TASSIGN(sum, 36864);
    TASSIGN(piece, 45056);
    for (int tap_i = 0; tap_i < 4; tap_i++) {
      Weight w;
      TASSIGN(w, 18432 + tap_i * D * 4);
      TASSIGN(shift, 24576 + tap_i * D * 4);
      if (!tap_i) {
        TCOLEXPANDMUL(sum, shift, w);
      } else {
        TCOLEXPANDMUL(piece, shift, w);
        pipe_barrier(PIPE_V);
        TADD(sum, sum, piece);
      }
      pipe_barrier(PIPE_V);
    }
    Local<bfloat16_t, D> bf(n);
    TASSIGN(bf, 57344);
    TCVT(bf, sum, RoundMode::CAST_RINT);
    pipe_barrier(PIPE_V);
    TCVT(sum, bf, RoundMode::CAST_NONE);
    pipe_barrier(PIPE_V);
    TNEG(piece, sum);
    pipe_barrier(PIPE_V);
    TEXP(piece, piece);
    pipe_barrier(PIPE_V);
    TADDS(piece, piece, 1.f);
    pipe_barrier(PIPE_V);
    TDIV(sum, sum, piece);
    pipe_barrier(PIPE_V);
    TCVT(bf, sum, RoundMode::CAST_RINT);
    pipe_barrier(PIPE_ALL);
    if (head >= 32) {
      Panel<bfloat16_t, D> og(values + r * 10240, {1, 1, 1, n, D},
                              {1, 1, 1, 10240, 1});
      TSTORE(og, bf);
    } else {
      TCVT(sum, bf, RoundMode::CAST_NONE);
      pipe_barrier(PIPE_V);
      normalize_qk(sum, n);
      if (head < 16) {
        TMULS(sum, sum, 0.08838834764831845f);
      }
      pipe_barrier(PIPE_ALL);
      Panel<float, D> og(stacked + r * D, {1, 1, 1, n, D}, {1, 1, 1, D, 1});
      TSTORE(og, sum);
      pipe_barrier(PIPE_ALL);
      if (n < 16) {
        Local<float, D> pad(16 - n);
        TASSIGN(pad, 36864);
        TEXPANDS(pad, 0.f);
        pipe_barrier(PIPE_ALL);
        Panel<float, D> pg(stacked + (r + n) * D, {1, 1, 1, 16 - n, D},
                           {1, 1, 1, D, 1});
        TSTORE(pg, pad);
      }
    }
    pipe_barrier(PIPE_ALL);
  }
  BF last(4);
  TASSIGN(last, 0);
  Panel<bfloat16_t, D> ig(packed + (length - 4) * 16384, {1, 1, 1, 4, D},
                          {1, 1, 1, 16384, 1}),
      hg(history, {1, 1, 1, 4, D}, {1, 1, 1, 10240, 1});
  TLOAD(last, ig);
  pipe_barrier(PIPE_ALL);
  TSTORE(hg, last);
  pipe_barrier(PIPE_ALL);
}
