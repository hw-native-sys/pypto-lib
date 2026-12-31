// SPDX-License-Identifier: Apache-2.0
#include "grouped_attention.h"
__aicore__ inline bool eligible(__gm__ int64_t *args) {
  int n = args[12];
  auto pos = ptr<int32_t>(args, 4), owner = ptr<int32_t>(args, 5);
  if (n < 64 || n > 128 || pos[n - 1] >= 128)
    return false;
  int first = owner[0];
  for (int r = 1; r < n; r++)
    if (owner[r] != first)
      return false;
  return true;
}
template <class T, int C>
using Rows = Tile<TileType::Vec, T, 16, C, BLayout::RowMajor, DYNAMIC, C>;
template <class T, int C>
using Slab = GlobalTensor<T, Shape<1, 1, 1, DYNAMIC, C>,
                          pto::Stride<1, 1, 1, DYNAMIC, 1>>;
using Column = Tile<TileType::Vec, float, 16, 1, BLayout::ColMajor, DYNAMIC, 1>;
extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
  if (!eligible(args)) {
    grouped_attention<9, true>(args);
    return;
  }
  int h = get_block_idx(args), lane = get_sub_block_id(args), rows = args[12];
  auto work = ptr<float>(args, 8) + h * 65536;
  auto pos = ptr<int32_t>(args, 4);
  auto packed = ptr<bfloat16_t>(args, 3), out = ptr<bfloat16_t>(args, 7);
  set_mask_norm();
  set_vector_mask(-1, -1);
  wait_flag_dev(0);
  for (int t = lane * 64; t < min(rows, (lane + 1) * 64); t += 16) {
    int n = min(16, rows - t);
    Rows<float, 128> score(n), tmp(n);
    Rows<bfloat16_t, 128> prob(n);
    TASSIGN(score, 0);
    TASSIGN(tmp, 8192);
    TASSIGN(prob, 16384);
    Slab<float, 128> sg(work + t * 128, {1, 1, 1, n, 128}, {1, 1, 1, 128, 1});
    TLOAD(score, sg);
    pipe_barrier(PIPE_ALL);
    TMULS(score, score, 0.0625f);
    pipe_barrier(PIPE_V);
    for (int r = 0; r < n; r++) {
      int live = pos[t + r] + 1;
      for (int j = live / 64; j < 2; j++) {
        int keep = max(0, live - j * 64);
        set_vector_mask(0, (~uint64_t(0)) << keep);
        vector_dup(score.data() + r * 128 + j * 64, -1e30f, 1, 1, 1, 8, 0);
      }
    }
    set_vector_mask(-1, -1);
    pipe_barrier(PIPE_V);
    Column maximum(n), term(n), inverse_mass(n);
    TASSIGN(maximum, 20480);
    TASSIGN(inverse_mass, 20672);
    TASSIGN(term, 20608);
    TROWMAX(maximum, score, tmp);
    pipe_barrier(PIPE_V);
    TROWEXPANDSUB(score, score, maximum);
    pipe_barrier(PIPE_V);
    TEXP(score, score);
    pipe_barrier(PIPE_V);
    using Stripe =
        Tile<TileType::Vec, float, 16, 128, BLayout::RowMajor, DYNAMIC, 16>;
    Vec<float, 1, 16> x, y, inv;
    TASSIGN(x, 20544);
    TASSIGN(y, 20608);
    TASSIGN(inv, 20672);
    TEXPANDS(x, 0.f);
    pipe_barrier(PIPE_V);
    for (int j = 0; j < 128; j += 16) {
      Stripe values(n), reduce_tmp(n);
      TASSIGN(values, j * 4);
      TASSIGN(reduce_tmp, 8192);
      TROWSUM(term, values, reduce_tmp);
      pipe_barrier(PIPE_V);
      TADD(x, x, y);
      pipe_barrier(PIPE_V);
    }
    TRECIP(inv, x);
    pipe_barrier(PIPE_V);
    // Round the normalized softmax probability before the BF16 matrix product.
    TROWEXPANDMUL(score, score, inverse_mass);
    pipe_barrier(PIPE_V);
    TCVT(prob, score, RoundMode::CAST_RINT);
    pipe_barrier(PIPE_ALL);
    Slab<bfloat16_t, 128> pg(
        reinterpret_cast<__gm__ bfloat16_t *>(work + 16384) + t * 128,
        {1, 1, 1, n, 128}, {1, 1, 1, 128, 1});
    TSTORE(pg, prob);
    pipe_barrier(PIPE_ALL);
  }
  ffts_cross_core_sync(PIPE_MTE3, 1 | (2 << 4) | (1 << 8));
  wait_flag_dev(2);
  for (int t = lane * 64; t < min(rows, (lane + 1) * 64); t += 16) {
    int n = min(16, rows - t);
    Rows<float, 256> sum(n), gate(n), one(n);
    Rows<bfloat16_t, 256> bf(n), gb(n);
    TASSIGN(sum, 0);
    TASSIGN(gate, 16384);
    TASSIGN(one, 32768);
    TASSIGN(bf, 49152);
    TASSIGN(gb, 57344);
    Slab<float, 256> yg(work + 32768 + t * 256, {1, 1, 1, n, 256},
                        {1, 1, 1, 256, 1});
    Slab<bfloat16_t, 256> gg(packed + t * 14336 + h * 512 + 256,
                             {1, 1, 1, n, 256}, {1, 1, 1, 14336, 1}),
        og(out + t * 6144 + h * 256, {1, 1, 1, n, 256}, {1, 1, 1, 6144, 1});
    TLOAD(sum, yg);
    TLOAD(gb, gg);
    pipe_barrier(PIPE_ALL);
    TCVT(gate, gb, RoundMode::CAST_NONE);
    pipe_barrier(PIPE_V);
    TMULS(gate, gate, -1.f);
    TCVT(bf, sum, RoundMode::CAST_RINT);
    pipe_barrier(PIPE_V);
    TEXP(gate, gate);
    TCVT(sum, bf, RoundMode::CAST_NONE);
    pipe_barrier(PIPE_V);
    TADDS(gate, gate, 1.f);
    pipe_barrier(PIPE_V);
    TRECIP(one, gate);
    pipe_barrier(PIPE_V);
    TCVT(gb, one, RoundMode::CAST_RINT);
    pipe_barrier(PIPE_V);
    TCVT(gate, gb, RoundMode::CAST_NONE);
    pipe_barrier(PIPE_V);
    TMUL(sum, sum, gate);
    pipe_barrier(PIPE_V);
    TCVT(bf, sum, RoundMode::CAST_RINT);
    pipe_barrier(PIPE_ALL);
    TSTORE(og, bf);
    pipe_barrier(PIPE_ALL);
  }
}
