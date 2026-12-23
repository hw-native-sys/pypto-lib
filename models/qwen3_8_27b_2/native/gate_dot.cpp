// SPDX-License-Identifier: Apache-2.0
// Each weight panel stores 32-byte K fragments contiguously across its output
// channels.
#include "intrinsic.h"
#include "tensor.h"
#include <pto/pto-inst.hpp>

using namespace pto;

template <typename T>
__aicore__ inline __gm__ T *data(__gm__ int64_t *args, int i) {
  auto t = reinterpret_cast<__gm__ Tensor *>(args[i]);
  return reinterpret_cast<__gm__ T *>(t->buffer.addr) + t->start_offset;
}

template <typename T, typename Acc, typename Out, int M, int N, int K,
          int Active = M>
__aicore__ inline void project(__gm__ int64_t *args) {
  constexpr int Step = 32768 / ((M > N ? M : N) * sizeof(T)) > 256
                           ? 256
                           : 32768 / ((M > N ? M : N) * sizeof(T));
  constexpr int Bank = (M + N) * K * sizeof(T);
  int width = args[7], columns = args[8], rows = args[9];
  auto x = data<T>(args, 0);
  auto w = data<T>(args, 1);
  auto sums = data<Out>(args, 4);
  using X = Tile<TileType::Mat, T, M, K, BLayout::ColMajor, Active, K,
                 SLayout::RowMajor, 512>;
  using W = Tile<TileType::Mat, T, N, K, BLayout::ColMajor, N, K,
                 SLayout::RowMajor, 512>;
  using Shape2 = Shape<1, 1, 1, DYNAMIC, DYNAMIC>;
  using Pitch = pto::Stride<1, 1, 1, DYNAMIC, 1>;
  int blocks = get_block_num(args), tasks = rows / Active * (columns / N);
  const int first = get_block_idx(args), panels = width / K;
  const int row_tiles = rows / Active;
  const int waves = first >= tasks ? 0 : (tasks - 1 - first) / blocks + 1;
  X a;
  W b;
  for (int bank = 0; bank < 2; ++bank) {
    set_flag(PIPE_MTE1, PIPE_MTE2, (event_t)bank);
    set_flag(PIPE_M, PIPE_MTE1, (event_t)bank);
    set_flag(PIPE_FIX, PIPE_M, (event_t)bank);
  }
  // Carry the transfer pipeline across output columns. Alternate the
  // accumulator banks where two complete tiles fit in L0C.
  for (int iteration = 0; iteration <= waves * panels; ++iteration) {
    if (iteration < waves * panels) {
      int tile = first + iteration / panels * blocks;
      int row = tile % row_tiles * Active, col = tile / row_tiles * N;
      int start = iteration % panels * K;
      int bank = iteration & 1;
      wait_flag(PIPE_MTE1, PIPE_MTE2, (event_t)bank);
      TASSIGN(a, bank * Bank);
      TASSIGN(b, bank * Bank + M * K * sizeof(T));
      GlobalTensor<T, Shape2, Pitch> input(x + int64_t(row) * width + start,
                                           {1, 1, 1, Active, K},
                                           {1, 1, 1, width, 1});
      TLOAD(a, input);
      copy_gm_to_cbuf(b.data(), w + int64_t(col) * width + start * N, 0, 1,
                      K * N / 32, 0, 0, (pad_t)0);
      set_flag(PIPE_MTE2, PIPE_MTE1, (event_t)bank);
    }
    if (!iteration)
      continue;
    int wave = (iteration - 1) / panels;
    int panel = (iteration - 1) % panels;
    int acc_bank = M * N * sizeof(Acc) > 65536 ? 0 : (wave & 1);
    TileAcc<Acc, M, N, Active, N> acc;
    TASSIGN(acc, acc_bank * M * N * sizeof(Acc));
    if (!panel)
      wait_flag(PIPE_FIX, PIPE_M, (event_t)acc_bank);
    int bank = (iteration - 1) & 1;
    wait_flag(PIPE_MTE2, PIPE_MTE1, (event_t)bank);
    TASSIGN(a, bank * Bank);
    TASSIGN(b, bank * Bank + M * K * sizeof(T));
    for (int k = 0; k < K; k += Step) {
      int slot = (k / Step) & 1;
      TileLeft<T, M, Step> left;
      TileRight<T, Step, N> right;
      TASSIGN(left, slot * M * Step * sizeof(T));
      TASSIGN(right, slot * N * Step * sizeof(T));
      wait_flag(PIPE_M, PIPE_MTE1, (event_t)slot);
      TEXTRACT(left, a, 0, k);
      pto_load_cbuf_to_cb(right.data(), b.data() + k * N, 0,
                          Step * N * sizeof(T) / 512, 1, 0);
      set_flag(PIPE_MTE1, PIPE_M, (event_t)slot);
      wait_flag(PIPE_MTE1, PIPE_M, (event_t)slot);
      if (panel == 0 && k == 0)
        TMATMUL(acc, left, right);
      else
        TMATMUL_ACC(acc, acc, left, right);
      set_flag(PIPE_M, PIPE_MTE1, (event_t)slot);
    }
    set_flag(PIPE_MTE1, PIPE_MTE2, (event_t)bank);
    if (panel + 1 != panels)
      continue;
    if (wave >= 2)
      wait_flag_dev(2 + wave % 2);
    GlobalTensor<Out, Shape2, Pitch> out(
        sums + (get_block_idx(args) * 2 + wave % 2) * M * N,
        {1, 1, 1, Active, N}, {1, 1, 1, N, 1});
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    TSTORE(out, acc);
    set_flag(PIPE_FIX, PIPE_M, (event_t)acc_bank);
    ffts_cross_core_sync(PIPE_FIX, 1 | (2 << 4) | ((wave % 2) << 8));
  }
  for (int bank = 0; bank < 2; ++bank) {
    wait_flag(PIPE_MTE1, PIPE_MTE2, (event_t)bank);
    wait_flag(PIPE_M, PIPE_MTE1, (event_t)bank);
    wait_flag(PIPE_FIX, PIPE_M, (event_t)bank);
  }
  pipe_barrier(PIPE_ALL);
}

extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
  if (args[9] == 1)
    project<int8_t, int32_t, int32_t, 16, 256, 512, 1>(args);
  else if (args[9] == 8)
    project<int8_t, int32_t, int32_t, 16, 256, 512, 8>(args);
  else if (args[9] == 16)
    project<int8_t, int32_t, int32_t, 16, 256, 512>(args);
  else if (args[9] == 32)
    project<int8_t, int32_t, int32_t, 32, 256, 512>(args);
  else if (args[9] == 64)
    project<int8_t, int32_t, int32_t, 64, 256, 512>(args);
  else
    project<int8_t, int32_t, int32_t, 128, 256, 512>(args);
}
