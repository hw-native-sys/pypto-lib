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
// A head loads its Q/K/V rows and applies gated normalization in groups
// of 16. Independent decode rows must load and store their own FP32 state.
template <bool Independent>
__aicore__ inline void update(__gm__ int64_t *args, int head, int end) {
  constexpr int D = 128, S = 16;
  using Matrix = Tile<TileType::Vec, float, D, D>;
  using Vector = Tile<TileType::Vec, float, 1, D>;
  using Broadcast = Tile<TileType::Vec, float, D, 8>;
  using State =
      GlobalTensor<float, Shape<1, 1, 1, D, D>, pto::Stride<1, 1, 1, D, 1>>;
  auto d = ptr<float>(args, 1), b = ptr<float>(args, 2);
  auto out = ptr<bfloat16_t>(args, 3), packed = ptr<bfloat16_t>(args, 5),
       norm_weight = ptr<bfloat16_t>(args, 6);
  auto state = ptr<float>(args, 4);
  Matrix carry, prod;
  TASSIGN(carry, 0);
  TASSIGN(prod, 65536);
  Vector pred, delta;
  TASSIGN(pred, 168960);
  TASSIGN(delta, 169472);
  Broadcast bk, bq;
  TASSIGN(bk, 169984);
  TASSIGN(bq, 174080);
  State sg(state + head * D * D);
  if constexpr (!Independent)
    TLOAD(carry, sg);
  for (int base = 0; base < end; base += S) {
    int n = min(S, end - base), voff = (base * 48 + head) * D,
        doff = base * 48 + head / 8 * 8;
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
    auto mixed = ptr<bfloat16_t>(args, 0) + base * 10240;
    int key = head / 3;
    Local<bfloat16_t, D> qb(n), kb(n);
    TASSIGN(qb, 65536);
    TASSIGN(kb, 69632);
    Panel<bfloat16_t, D> qg(mixed + key * D, {1, 1, 1, n, D},
                            {1, 1, 1, 10240, 1}),
        kg(mixed + (16 + key) * D, {1, 1, 1, n, D}, {1, 1, 1, 10240, 1}),
        vg(mixed + (32 + head) * D, {1, 1, 1, n, D}, {1, 1, 1, 10240, 1});
    Panel<float, 8> dg(d + doff, {1, 1, 1, n, 8}, {1, 1, 1, 48, 1}),
        bg(b + doff, {1, 1, 1, n, 8}, {1, 1, 1, 48, 1});
    TLOAD(qb, qg);
    TLOAD(kb, kg);
    TLOAD(vb, vg);
    TLOAD(dt, dg);
    TLOAD(bt, bg);
    pipe_barrier(PIPE_ALL);
    TCVT(qt, qb, RoundMode::CAST_NONE);
    TCVT(kt, kb, RoundMode::CAST_NONE);
    pipe_barrier(PIPE_V);
    normalize_qk(qt, n);
    normalize_qk(kt, n);
    TMULS(qt, qt, 0.08838834764831845f);
    TCVT(vt, vb, RoundMode::CAST_NONE);
    pipe_barrier(PIPE_V);
    for (int t = 0; t < n; ++t) {
      int owner = 0;
      if constexpr (Independent) {
        owner = ptr<int32_t>(args, 7)[base + t];
        State current(state + (int64_t(owner) * 48 + head) * D * D);
        TLOAD(carry, current);
      }
      Vector val, output;
      TASSIGN(val, 147456 + t * 512);
      TASSIGN(output, 159744 + t * 512);
      vbrcb((__ubuf__ uint32_t *)bk.data(),
            (__ubuf__ uint32_t *)(kt.data() + t * D), 1, 8, 16);
      vbrcb((__ubuf__ uint32_t *)bq.data(),
            (__ubuf__ uint32_t *)(qt.data() + t * D), 1, 8, 16);
      if constexpr (Independent) {
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
      }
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
      if constexpr (Independent) {
        State current(state + (int64_t(owner) * 48 + head) * D * D);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        TSTORE(current, carry);
      }
      pipe_barrier(PIPE_V);
      for (int col = 0; col < D; col += 64)
        vmul(prod.data() + col, carry.data() + col, bq.data(), 128, 1, 1, 0, 16,
             16, 1);
      pipe_barrier(PIPE_V);
      ordered_sum(output, prod);
      if constexpr (Independent)
        pipe_barrier(PIPE_ALL);
    }
    // Finish the recurrent vector writes before reusing product storage for
    // gate DMA.
    pipe_barrier(PIPE_ALL);
    set_mask_norm();
    set_vector_mask(-1, -1);

    Local<float, D> square(n), scratch(n), gate(n), den(n);
    Local<bfloat16_t, D> gate_bf(n), bf(n);
    Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, DYNAMIC, 1> column(n);
    Tile<TileType::Vec, float, 1, 16> rs, work;
    Tile<TileType::Vec, float, 1, D> weights;
    Tile<TileType::Vec, bfloat16_t, 1, D> wb;
    TASSIGN(square, 65536);
    TASSIGN(scratch, 73728);
    TASSIGN(gate, 81920);
    TASSIGN(den, 90112);
    TASSIGN(gate_bf, 98304);
    TASSIGN(bf, 102400);
    TASSIGN(weights, 106496);
    TASSIGN(wb, 107008);
    TASSIGN(column, 107264);
    TASSIGN(rs, 107264);
    TASSIGN(work, 107520);
    Panel<bfloat16_t, D> zg(packed + base * 16384 + 10240 + head * D,
                            {1, 1, 1, n, D}, {1, 1, 1, 16384, 1});
    RG<bfloat16_t> wg(norm_weight);
    TLOAD(gate_bf, zg);
    TLOAD(wb, wg);
    pipe_barrier(PIPE_ALL);
    TCVT(bf, result, RoundMode::CAST_RINT);
    TCVT(weights, wb, RoundMode::CAST_NONE);
    TCVT(gate, gate_bf, RoundMode::CAST_NONE);
    pipe_barrier(PIPE_V);
    TCVT(result, bf, RoundMode::CAST_NONE);
    TNEG(den, gate);
    pipe_barrier(PIPE_V);
    TMUL(square, result, result);
    TEXP(den, den);
    pipe_barrier(PIPE_V);
    TROWSUM(column, square, scratch);
    TADDS(den, den, 1.f);
    pipe_barrier(PIPE_V);
    TMULS(rs, rs, 1.f / 128.f);
    TDIV(gate, gate, den);
    pipe_barrier(PIPE_V);
    TADDS(rs, rs, 1e-6f);
    pipe_barrier(PIPE_V);
    TRSQRT<pto::RsqrtAlgorithm::HIGH_PRECISION>(rs, rs, work);
    pipe_barrier(PIPE_V);
    TROWEXPANDMUL(result, result, column);
    pipe_barrier(PIPE_V);
    TCVT(bf, result, RoundMode::CAST_RINT);
    pipe_barrier(PIPE_V);
    TCVT(result, bf, RoundMode::CAST_NONE);
    pipe_barrier(PIPE_V);
    TCOLEXPANDMUL(result, result, weights);
    pipe_barrier(PIPE_V);
    TCVT(bf, result, RoundMode::CAST_RINT);
    pipe_barrier(PIPE_V);
    TCVT(result, bf, RoundMode::CAST_NONE);
    pipe_barrier(PIPE_V);
    TMUL(result, result, gate);
    pipe_barrier(PIPE_V);
    TCVT(bf, result, RoundMode::CAST_RINT);
    pipe_barrier(PIPE_ALL);
    Panel<bfloat16_t, D> og(out + voff, {1, 1, 1, n, D}, {1, 1, 1, 48 * D, 1});
    TSTORE(og, bf);
    pipe_barrier(PIPE_ALL);
  }
  if constexpr (!Independent)
    TSTORE(sg, carry);
  pipe_barrier(PIPE_ALL);
}

extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
  // The head update can be the first task on a core. Initialize the
  // vector mask before the first dynamic conversion.
  set_mask_norm();
  set_vector_mask(-1, -1);
  if (args[9] == 0) {
    update<false>(args, get_block_idx(args), args[8]);
    return;
  }
  update<true>(args, get_block_idx(args), args[8]);
}
