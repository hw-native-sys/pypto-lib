// SPDX-License-Identifier: Apache-2.0
// Each vector core owns a complete head across the sequence. Keep two 64 KiB
// matrices in UB and reuse the product tile after each ordered reduction.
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
// Accumulate each 64-lane stripe in row order. The zero-stride accumulator
// is the second source operand, as required for repeated in-place A2 ADD.
template <class Row, class Mat>
__aicore__ inline void ordered_sum(Row &dst, Mat &values) {
  auto acc = dst.data();
  auto src = values.data();
  pto_copy_ubuf_to_ubuf(acc, src, 1, 16, 0, 0);
  pipe_barrier(PIPE_V);
  set_mask_norm();
  set_vector_mask(-1, -1);
  vadd(acc, src + 128, acc, 127, 1, 1, 1, 0, 16, 0);
  vadd(acc + 64, src + 192, acc + 64, 127, 1, 1, 1, 0, 16, 0);
  pipe_barrier(PIPE_V);
}

template <class T, int C>
using Panel = GlobalTensor<T, Shape<1, 1, 1, DYNAMIC, C>,
                           pto::Stride<1, 1, 1, DYNAMIC, 1>>;
template <class T, int C>
using Local = Tile<TileType::Vec, T, 16, C, BLayout::RowMajor, DYNAMIC, C>;
__aicore__ inline void update(__gm__ int64_t *args, int head, int start,
                              int end, int owner) {
  constexpr int D = 128, S = 16;
  using Matrix = Tile<TileType::Vec, float, D, D>;
  using Vector = Tile<TileType::Vec, float, 1, D>;
  using Broadcast = Tile<TileType::Vec, float, D, 8>;
  using State =
      GlobalTensor<float, Shape<1, 1, 1, D, D>, pto::Stride<1, 1, 1, D, 1>>;
  auto q = ptr<float>(args, 0), k = ptr<float>(args, 1),
       d = ptr<float>(args, 3), b = ptr<float>(args, 4);
  auto v = ptr<bfloat16_t>(args, 2);
  auto out = ptr<float>(args, 5), state = ptr<float>(args, 6);
  Matrix carry, prod;
  TASSIGN(carry, 0);
  TASSIGN(prod, 65536);
  Vector pred, delta;
  TASSIGN(pred, 168960);
  TASSIGN(delta, 169472);
  Broadcast bk, bq;
  TASSIGN(bk, 169984);
  TASSIGN(bq, 174080);
  State sg(state + (int64_t(owner) * 48 + head) * D * D);
  TLOAD(carry, sg);
  for (int base = start; base < end; base += S) {
    int n = min(S, end - base), qoff = (base * 16 + head / 3) * D,
        voff = (base * 48 + head) * D, doff = base * 48 + head / 8 * 8;
    Local<float, D> qt(n), kt(n), vt(n), result(n);
    Local<bfloat16_t, D> vb(n);
    Local<float, 8> dt(n), bt(n);
    TASSIGN(qt, 131072);
    TASSIGN(kt, 139264);
    TASSIGN(vt, 147456);
    TASSIGN(vb, 155648);
    TASSIGN(result, 159744);
    TASSIGN(dt, 167936);
    TASSIGN(bt, 168448);
    Panel<float, D> qg(q + qoff, {1, 1, 1, n, D}, {1, 1, 1, 16 * D, 1}),
        kg(k + qoff, {1, 1, 1, n, D}, {1, 1, 1, 16 * D, 1});
    Panel<bfloat16_t, D> vg(v + voff, {1, 1, 1, n, D}, {1, 1, 1, 48 * D, 1});
    Panel<float, 8> dg(d + doff, {1, 1, 1, n, 8}, {1, 1, 1, 48, 1}),
        bg(b + doff, {1, 1, 1, n, 8}, {1, 1, 1, 48, 1});
    TLOAD(qt, qg);
    TLOAD(kt, kg);
    TLOAD(vb, vg);
    TLOAD(dt, dg);
    TLOAD(bt, bg);
    pipe_barrier(PIPE_ALL);
    TMULS(qt, qt, 0.08838834764831845f);
    TCVT(vt, vb, RoundMode::CAST_NONE);
    pipe_barrier(PIPE_V);
    for (int t = 0; t < n; ++t) {
      Vector val, output;
      TASSIGN(val, 147456 + t * 512);
      TASSIGN(output, 159744 + t * 512);
      vbrcb((__ubuf__ uint32_t *)bk.data(),
            (__ubuf__ uint32_t *)(kt.data() + t * D), 1, 8, 16);
      vbrcb((__ubuf__ uint32_t *)bq.data(),
            (__ubuf__ uint32_t *)(qt.data() + t * D), 1, 8, 16);
      TMULS(carry, carry, dt.GetValue(t * 8 + head % 8));
      pipe_barrier(PIPE_V);
      for (int col = 0; col < D; col += 64)
        vmul(prod.data() + col, carry.data() + col, bk.data(), 128, 1, 1, 0, 16,
             16, 1);
      pipe_barrier(PIPE_V);
      ordered_sum(pred, prod);
      TSUB(delta, val, pred);
      pipe_barrier(PIPE_V);
      TMULS(delta, delta, bt.GetValue(t * 8 + head % 8));
      pipe_barrier(PIPE_V);
      for (int col = 0; col < D; col += 64)
        vmla(carry.data() + col, delta.data() + col, bk.data(), 128, 1, 1, 0,
             16, 0, 1);
      pipe_barrier(PIPE_V);
      for (int col = 0; col < D; col += 64)
        vmul(prod.data() + col, carry.data() + col, bq.data(), 128, 1, 1, 0, 16,
             16, 1);
      pipe_barrier(PIPE_V);
      ordered_sum(output, prod);
    }
    Panel<float, D> og(out + voff, {1, 1, 1, n, D}, {1, 1, 1, 48 * D, 1});
    pipe_barrier(PIPE_ALL);
    TSTORE(og, result);
    pipe_barrier(PIPE_ALL);
  }
  TSTORE(sg, carry);
  pipe_barrier(PIPE_ALL);
}

extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
  if (args[9] == 0) {
    update(args, get_block_idx(args), 0, args[8], 0);
    return;
  }
  auto owners = ptr<int32_t>(args, 7);
  for (int task = get_block_idx(args); task < args[8] * 48;
       task += get_block_num(args)) {
    const int row = task / 48;
    update(args, task % 48, row, row + 1, owners[row]);
  }
}
