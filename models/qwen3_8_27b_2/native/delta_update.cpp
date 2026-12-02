// SPDX-License-Identifier: Apache-2.0
// Form the causal gated system, solve its diagonal blocks and publish the FP32
// state.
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
__aicore__ inline void signal_vec(int flag) {
  ffts_cross_core_sync(PIPE_MTE3, 1 | (2 << 4) | (flag << 8));
}

// Four independent 16x16 unit-triangular solves share one vector instruction
// stream. The gather repeats each block's elimination coefficient over that
// block's columns. This is forward substitution, never an inverse power series.
#if defined(__DAV_VEC__)
template <typename D, typename S>
__aicore__ inline void mega_copy_block16(D &dst, S &src) {
#if __CCE_AICORE__ == 220
  set_vector_mask(0, 65535);
  vadds(dst.data(), src.data(), 0.0f, 16, 1, 1, D::Cols / 8, S::Cols / 8);
  pipe_barrier(PIPE_V);
  set_vector_mask(-1, -1);
#else
  TADDS(dst, src, 0.0f);
#endif
}

template <typename Stripe, typename Identity>
__aicore__ inline void mega_diagonal_inverses(Stripe &a, Identity &identity,
                                              int stripe) {
  constexpr int B = 16, R = 64, Base = 128 * 1024,
                Bytes = B * R * sizeof(float);
  using Batch = Tile<TileType::Vec, float, B, R>;
  Batch inverse, coefficients;
  TASSIGN(inverse, Base);
  TASSIGN(coefficients, Base + 3 * Bytes);
  for (int b = 0; b < R / B; ++b) {
    using Source = Tile<TileType::Vec, float, B, 128, BLayout::RowMajor, B, B>;
    using Dest = Tile<TileType::Vec, float, B, R, BLayout::RowMajor, B, B>;
    Source unit;
    Dest idst;
    TASSIGN(unit, (uint64_t)identity.data() +
                      (b * B * 128 + stripe + b * B) * sizeof(float));

    TASSIGN(idst, Base + b * B * sizeof(float));
    mega_copy_block16(idst, unit);
    pipe_barrier(PIPE_V);
  }
  Tile<TileType::Vec, uint32_t, 1, B * R> indices;
  TASSIGN(indices, 176 * 1024);
  for (int i = 0; i + 1 < B; ++i) {
    Tile<TileType::Vec, float, 1, R> solved, source;
    TASSIGN(solved, Base + i * R * sizeof(float));
    TASSIGN(source, (uint64_t)a.data() + i * sizeof(float));
#if __CCE_AICORE__ == 220
    set_mask_count();
    set_vector_mask(0, B * R);
    vgather(reinterpret_cast<__ubuf__ uint32_t *>(coefficients.data()),
            indices.data(), reinterpret_cast<uintptr_t>(source.data()), 8, 1);
    pipe_barrier(PIPE_V);
    set_mask_norm();
    set_vector_mask(-1, -1);
    // The solved row is reused by every destination row directly by the
    // vector instruction. No materialized 16-row broadcast is necessary.
    vmla(inverse.data(), coefficients.data(), solved.data(), B, 1, 1, 1, R / 8,
         R / 8, 0);
#else
    // A5 uses element indices and register-based vector instructions.
    Tile<TileType::Vec, uint32_t, B, R> gather_indices;
    TASSIGN(gather_indices, 176 * 1024);
    Batch broadcast;
    TASSIGN(broadcast, Base + Bytes);
    TGATHER(coefficients, source, gather_indices, broadcast);
    TCOLEXPAND(broadcast, solved);
    TMULADDDST(inverse, coefficients, broadcast);
#endif
    pipe_barrier(PIPE_V);
  }
  for (int b = 0; b < R / B; ++b) {
    using Source = Tile<TileType::Vec, float, B, R, BLayout::RowMajor, B, B>;
    using Dest = Tile<TileType::Vec, float, B, 128, BLayout::RowMajor, B, B>;
    Source src;
    Dest dst;
    TASSIGN(src, Base + b * B * sizeof(float));
    TASSIGN(dst, (uint64_t)a.data() +
                     (b * B * 128 + stripe + b * B) * sizeof(float));
    mega_copy_block16(dst, src);
    pipe_barrier(PIPE_V);
  }
}
#endif

template <class T, int Cols>
using Local =
    Tile<TileType::Vec, T, 16, Cols, BLayout::RowMajor, DYNAMIC, Cols>;
template <class T, int Cols>
using Panel = GlobalTensor<T, Shape<1, 1, 1, DYNAMIC, Cols>,
                           pto::Stride<1, 1, 1, DYNAMIC, 1>>;
template <class T>
using RG =
    GlobalTensor<T, Shape<1, 1, 1, 1, 128>, pto::Stride<1, 1, 1, 128, 1>>;
template <int W> __aicore__ inline void fold_bits() {
  Tile<TileType::Vec, uint16_t, 1, W> lo, hi;
  TASSIGN(lo, 0);
  TASSIGN(hi, W * 2);
  TOR(lo, lo, hi);
  pipe_barrier(PIPE_V);
  if constexpr (W > 16)
    fold_bits<W / 2>();
}
__aicore__ inline bool nonzero(__gm__ float *state, __gm__ float *flag) {
  Tile<TileType::Vec, uint16_t, 1, 32768> bits;
  TASSIGN(bits, 0);
  GM<uint16_t, 1, 32768> input(reinterpret_cast<__gm__ uint16_t *>(state),
                               {1, 1, 1, 1, 32768}, {1, 1, 1, 32768, 1});
  TLOAD(bits, input);
  pipe_barrier(PIPE_ALL);
  fold_bits<16384>();
  pipe_barrier(PIPE_ALL);
  uint16_t x = 0;
  for (int i = 0; i < 16; ++i)
    x |= bits.GetValue(i);
  Tile<TileType::Vec, float, 1, 8> value;
  TASSIGN(value, 0);
  TEXPANDS(value, x ? 1.f : 0.f);
  pipe_barrier(PIPE_ALL);
  GM<float, 1, 8> dst(flag, {1, 1, 1, 1, 8}, {1, 1, 1, 8, 1});
  TSTORE(dst, value);
  pipe_barrier(PIPE_ALL);
  return x != 0;
}
extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
  int h = get_block_idx(args) * 2 + get_sub_block_id(args), base = args[9],
      valid = args[10];
  auto work = ptr<float>(args, 6) + h * Span;
  auto v = ptr<bfloat16_t>(args, 1);
  auto d = ptr<float>(args, 2), b = ptr<float>(args, 3),
       state = ptr<float>(args, 5), stacked = ptr<float>(args, 0);
  auto out = ptr<bfloat16_t>(args, 4), packed = ptr<bfloat16_t>(args, 7),
       norm_weight = ptr<bfloat16_t>(args, 8);
  // Initialize vector mask mode and enabled lanes before the first state scan.
  set_mask_norm();
  set_vector_mask(-1, -1);
  bool prior = nonzero(state + h * C * D, work + 12 * C * D);
  signal_vec(3);
  using Row = Mat<1, D>;
  using Stripe = Mat<64, C>;
  Stripe band, id;
  TASSIGN(band, 96 * 1024);
  TASSIGN(id, 0);
  Row gain;
  TASSIGN(gain, 181 * 1024);
  set_mask_norm();
  set_vector_mask(-1, -1);
  using Params =
      Tile<TileType::Vec, float, C, 8, BLayout::RowMajor, DYNAMIC, 8>;
  using ParamGM = GlobalTensor<float, Shape<1, 1, 1, DYNAMIC, 8>,
                               pto::Stride<1, 1, 1, DYNAMIC, 1>>;
  Params dr(valid), br(valid);
  TASSIGN(dr, 0);
  TASSIGN(br, C * 8 * 4);
  ParamGM dg(d + base * H + h / 8 * 8, {1, 1, 1, valid, 8}, {1, 1, 1, H, 1}),
      bg(b + base * H + h / 8 * 8, {1, 1, 1, valid, 8}, {1, 1, 1, H, 1});
  TLOAD(dr, dg);
  TLOAD(br, bg);
  pipe_barrier(PIPE_ALL);
  float decay[C], beta[C], prefix[C], suffix[C], cum = 1.f, suf = 1.f;
  for (int t = 0; t < C; ++t) {
    decay[t] = t < valid ? dr.GetValue(t * 8 + h % 8) : 1.f;
    beta[t] = t < valid ? br.GetValue(t * 8 + h % 8) : 0.f;
    cum *= decay[t];
    prefix[t] = cum;
  }
  for (int t = C - 1; t >= 0; --t) {
    suffix[t] = t < valid ? suf : 0.f;
    suf *= decay[t];
  }
  TEXPANDS(gain, 0.f);
  pipe_barrier(PIPE_ALL);
  wait_flag_dev(0);
  for (int stripe = 0; stripe < C; stripe += 64) {
    Stripe ratio, kk, qk;
    TASSIGN(ratio, 0);
    TASSIGN(kk, 32768);
    TASSIGN(qk, 65536);
    GM<float, 64, C> kg(work + stripe * 2 * C, {1, 1, 1, 64, C},
                        {1, 1, 1, 2 * C, 1}),
        qg(work + stripe * 2 * C + C, {1, 1, 1, 64, C}, {1, 1, 1, 2 * C, 1});
    TLOAD(kk, kg);
    TLOAD(qk, qg);
    for (int i = 0; i < 64; i++) {
      int t = stripe + i;
      Row dst, prev;
      TASSIGN(dst, i * C * 4);
      TASSIGN(prev, i ? (i - 1) * C * 4 : 181 * 1024);
      TMULS(dst, prev, decay[t]);
      pipe_barrier(PIPE_V);
      if (t < valid) {
        set_vector_mask(0, uint64_t(1) << (t % 64));
        vector_dup(dst.data() + t / 64 * 64, 1.f, 1, 1, 1, 8, 0);
        set_vector_mask(-1, -1);
        pipe_barrier(PIPE_V);
      }
    }
    Row lastrow;
    TASSIGN(lastrow, 63 * C * 4);
    TMOV(gain, lastrow);
    pipe_barrier(PIPE_ALL);
    TMUL(band, kk, ratio);
    pipe_barrier(PIPE_V);
    using Col = Tile<TileType::Vec, float, 64, 1, BLayout::ColMajor, 64, 1>;
    Col coeff;
    TASSIGN(coeff, 182 * 1024);
    for (int i = 0; i < 64; ++i) {
      coeff.SetValue(i, -beta[stripe + i]);
      band.SetValue(i * C + stripe + i, 0.f);
    }
    pipe_barrier(PIPE_ALL);
    TROWEXPANDMUL(band, band, coeff);
    TMUL(qk, qk, ratio);
    GM<float, 64, D> ag(work + 5 * C * D + stripe * D, {1, 1, 1, 64, D},
                        {1, 1, 1, D, 1});
    pipe_barrier(PIPE_ALL);
    TSTORE(ag, qk);
    pipe_barrier(PIPE_ALL);
    Stripe prev, values, key;
    TASSIGN(prev, 0);
    TASSIGN(values, 32768);
    TASSIGN(key, 65536);
    Tile<TileType::Vec, bfloat16_t, 64, D> vb;
    TASSIGN(vb, 128 * 1024);
    TEXPANDS(vb, (bfloat16_t)0);
    int n = max(0, min(64, valid - stripe));
    if (n) {
      using VB =
          Tile<TileType::Vec, bfloat16_t, 64, D, BLayout::RowMajor, DYNAMIC, D>;
      using VG = GlobalTensor<bfloat16_t, Shape<1, 1, 1, DYNAMIC, D>,
                              pto::Stride<1, 1, 1, DYNAMIC, 1>>;
      VB part(n);
      TASSIGN(part, 128 * 1024);
      VG vg(v + ((base + stripe) * 80 + 32 + h) * D, {1, 1, 1, n, D},
            {1, 1, 1, 80 * D, 1});
      pipe_barrier(PIPE_ALL);
      TLOAD(part, vg);
    }
    GM<float, 64, D> pg(work + 2 * C * D + stripe * D, {1, 1, 1, 64, D},
                        {1, 1, 1, D, 1}),
        sg(stacked + (h / 3 * 2 * C + stripe) * D, {1, 1, 1, 64, D},
           {1, 1, 1, D, 1});
    if (prior) {
      TLOAD(prev, pg);
    }
    TLOAD(key, sg);
    Col sufcol, precol;
    TASSIGN(sufcol, 183 * 1024);
    TASSIGN(precol, 184 * 1024);
    for (int i = 0; i < 64; i++) {
      sufcol.SetValue(i, suffix[stripe + i]);
      precol.SetValue(i, prefix[stripe + i]);
      coeff.SetValue(i, beta[stripe + i]);
    }
    pipe_barrier(PIPE_ALL);
    if (prior) {
      TROWEXPANDMUL(prev, prev, precol);
    }
    TROWEXPANDMUL(key, key, sufcol);
    TCVT(values, vb, RoundMode::CAST_NONE);
    pipe_barrier(PIPE_V);
    if (prior) {
      TSUB(values, values, prev);
    }
    pipe_barrier(PIPE_V);
    TROWEXPANDMUL(values, values, coeff);
    GM<float, 64, D> rg(work + 6 * C * D + stripe * D, {1, 1, 1, 64, D},
                        {1, 1, 1, D, 1}),
        gg(work + 7 * C * D + stripe * D, {1, 1, 1, 64, D}, {1, 1, 1, D, 1});
    pipe_barrier(PIPE_ALL);
    TSTORE(rg, values);
    TSTORE(gg, key);
    TEXPANDS(id, 0.f);
    pipe_barrier(PIPE_ALL);
    for (int i = 0; i < 64; i++)
      id.SetValue(i * C + stripe + i, 1.f);
    using IdGroup = Tile<TileType::Vec, int32_t, 1, 16>;
    using IdRow = Tile<TileType::Vec, int32_t, 1, 64>;
    for (int g = 0; g < 4; g++) {
      IdGroup part;
      TASSIGN(part, 176 * 1024 + g * 64);
      TEXPANDS(part, int32_t((g * 16 * C + stripe + g * 16) * 4));
    }
    pipe_barrier(PIPE_V);
    IdRow baseidx;
    TASSIGN(baseidx, 176 * 1024);
    for (int j = 1; j < 16; ++j) {
      IdRow row;
      TASSIGN(row, 176 * 1024 + j * 256);
      TADDS(row, baseidx, int32_t(j * C * 4));
    }
    pipe_barrier(PIPE_ALL);
    mega_diagonal_inverses(band, id, stripe);
    pipe_barrier(PIPE_ALL);
    GM<float, 64, C> ig(work + 4 * C * D + stripe * C, {1, 1, 1, 64, C},
                        {1, 1, 1, C, 1});
    TSTORE(ig, band);
    pipe_barrier(PIPE_ALL);
  }
  signal_vec(1);
  wait_flag_dev(2);
  for (int i = 0; i < D; i += 32) {
    Mat<32, D> carry, change;
    TASSIGN(carry, 0);
    TASSIGN(change, 32768);
    GM<float, 32, D> sg(state + (h * D + i) * D, {1, 1, 1, 32, D},
                        {1, 1, 1, D, 1}),
        ug(work + 9 * C * D + i * D, {1, 1, 1, 32, D}, {1, 1, 1, D, 1});
    if (prior) {
      TLOAD(carry, sg);
    }
    TLOAD(change, ug);
    pipe_barrier(PIPE_ALL);
    if (prior) {
      TMULS(carry, carry, cum);
      pipe_barrier(PIPE_V);
      TADD(carry, carry, change);
    } else {
      TMOV(carry, change);
    }
    pipe_barrier(PIPE_ALL);
    TSTORE(sg, carry);
    pipe_barrier(PIPE_ALL);
  }
  for (int i = 0; i < valid; i += 16) {
    int n = min(16, valid - i);
    using Block =
        Tile<TileType::Vec, float, 16, D, BLayout::RowMajor, DYNAMIC, D>;
    using Ext = GlobalTensor<float, Shape<1, 1, 1, DYNAMIC, D>,
                             pto::Stride<1, 1, 1, DYNAMIC, 1>>;
    Block first(n), change(n);
    TASSIGN(first, 0);
    TASSIGN(change, 8192);
    Ext fg(work + 3 * C * D + i * D, {1, 1, 1, n, D}, {1, 1, 1, D, 1}),
        cg(work + 10 * C * D + i * D, {1, 1, 1, n, D}, {1, 1, 1, D, 1});

    if (prior) {
      TLOAD(first, fg);
    }
    TLOAD(change, cg);
    pipe_barrier(PIPE_ALL);
    if (prior) {
      for (int j = 0; j < n; ++j) {
        Row unit;
        TASSIGN(unit, j * D * 4);
        TMULS(unit, unit, prefix[i + j]);
      }
      pipe_barrier(PIPE_V);
      TADD(first, first, change);
    } else {
      TMOV(first, change);
    }
    pipe_barrier(PIPE_ALL);
    Block result(n);
    TASSIGN(result, 0);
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
    Panel<bfloat16_t, D> zg(packed + (base + i) * 16384 + 10240 + h * D,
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
    Panel<bfloat16_t, D> og(out + ((base + i) * H + h) * D, {1, 1, 1, n, D},
                            {1, 1, 1, 48 * D, 1});
    TSTORE(og, bf);
    pipe_barrier(PIPE_ALL);
  }
}
