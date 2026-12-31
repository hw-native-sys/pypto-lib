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
// One cube core processes the QK and PV products for one query head.
using QMat = Tile<TileType::Mat, bfloat16_t, 128, 256, BLayout::ColMajor, 128,
                  256, SLayout::RowMajor, 512>;
using WT = Tile<TileType::Mat, bfloat16_t, 256, 128, BLayout::RowMajor, 256,
                128, SLayout::ColMajor, 512>;
using PM = Tile<TileType::Mat, bfloat16_t, 128, 128, BLayout::ColMajor, 128,
                128, SLayout::RowMajor, 512>;
template <class T, int R, int C>
using GM =
    GlobalTensor<T, Shape<1, 1, 1, R, C>, pto::Stride<1, 1, 1, DYNAMIC, 1>>;
__aicore__ inline void cache(QMat &dst, __gm__ bfloat16_t *data,
                             __gm__ int32_t *table, int owner, int cols,
                             int page, int valid) {
  for (int r = 0; r < 128;) {
    int pos = min(r, valid - 1),
        count = r < valid ? min(valid - r, page - pos % page) : 1;
    int idx = table[owner * cols + pos / page] * page + pos % page;
    pto_copy_gm_to_cbuf_multi_nd2nz(dst.data() + r * 16, data + idx * 256, 0, 1,
                                    count, 256, 0, 256, 128, 1, 0);
    r += count;
  }
}
extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
  if (!eligible(args))
    return;
  int h = get_block_idx(args), rows = args[12],
      valid = ptr<int32_t>(args, 4)[rows - 1] + 1,
      owner = ptr<int32_t>(args, 5)[0];
  auto work = ptr<float>(args, 8) + h * 65536;
  auto tab = ptr<int32_t>(args, 6);
  auto key = ptr<bfloat16_t>(args, 1) + (h / 6) * args[11] * 256,
       value = ptr<bfloat16_t>(args, 2) + (h / 6) * args[11] * 256;
  QMat q, k;
  WT kt;
  TASSIGN(q, 0);
  TASSIGN(k, 65536);
  pto_copy_gm_to_cbuf_multi_nd2nz(q.data(), ptr<bfloat16_t>(args, 0) + h * 256,
                                  0, 1, rows, 256, 0, 6144, 128, 1, 0);
  cache(k, key, tab, owner, args[10], args[9], valid);
  pipe_barrier(PIPE_ALL);
  TRESHAPE(kt, k);
  TileLeft<bfloat16_t, 128, 256> l;
  TileRight<bfloat16_t, 256, 128> r;
  TileAcc<float, 128, 128> ac;
  TASSIGN(l, 0);
  TASSIGN(r, 0);
  TASSIGN(ac, 0);
  TEXTRACT(l, q, 0, 0);
  TEXTRACT(r, kt, 0, 0);
  pipe_barrier(PIPE_ALL);
  TMATMUL(ac, l, r);
  pipe_barrier(PIPE_ALL);
  GM<float, 128, 128> scores(work, {1, 1, 1, 128, 128}, {1, 1, 1, 128, 1});
  TSTORE(scores, ac);
  pipe_barrier(PIPE_ALL);
  ffts_cross_core_sync(PIPE_FIX, 1 | (2 << 4));
  cache(k, value, tab, owner, args[10], args[9], valid);
  wait_flag_dev(1);
  PM p;
  TASSIGN(p, 0);
  GM<bfloat16_t, 128, 128> mg(
      reinterpret_cast<__gm__ bfloat16_t *>(work + 16384), {1, 1, 1, 128, 128},
      {1, 1, 1, 128, 1});
  TLOAD(p, mg);
  pipe_barrier(PIPE_ALL);
  TileLeft<bfloat16_t, 128, 128> lw;
  TileRight<bfloat16_t, 128, 256> rv;
  TileAcc<float, 128, 256> y;
  TASSIGN(lw, 0);
  TASSIGN(rv, 0);
  TASSIGN(y, 0);
  TEXTRACT(lw, p, 0, 0);
  TEXTRACT(rv, k, 0, 0);
  pipe_barrier(PIPE_ALL);
  TMATMUL(y, lw, rv);
  pipe_barrier(PIPE_ALL);
  GM<float, 128, 256> og(work + 32768, {1, 1, 1, 128, 256}, {1, 1, 1, 256, 1});
  TSTORE(og, y);
  pipe_barrier(PIPE_ALL);
  ffts_cross_core_sync(PIPE_FIX, 1 | (2 << 4) | (2 << 8));
}
