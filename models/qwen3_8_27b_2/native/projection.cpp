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
  int width = args[3], columns = args[4];
  auto x = data<T>(args, 0);
  auto w = data<T>(args, 1);
  auto sums = data<Out>(args, 2);
  using X = Tile<TileType::Mat, T, M, K, BLayout::ColMajor, Active, K,
                 SLayout::RowMajor, 512>;
  using W = Tile<TileType::Mat, T, N, K, BLayout::ColMajor, N, K,
                 SLayout::RowMajor, 512>;
  using Shape2 = Shape<1, 1, 1, DYNAMIC, DYNAMIC>;
  using Pitch = pto::Stride<1, 1, 1, DYNAMIC, 1>;
  const int row_tiles = args[6] / Active;
  const int column_tiles = columns / N;
  const int tasks = row_tiles * column_tiles;
  const int first = get_block_idx(args), step = get_block_num(args);
  const int waves = first >= tasks ? 0 : (tasks - 1 - first) / step + 1;
  const int panels = width / K;
  X a;
  W b;
  for (int bank = 0; bank < 2; ++bank) {
    set_flag(PIPE_MTE1, PIPE_MTE2, (event_t)bank);
    set_flag(PIPE_M, PIPE_MTE1, (event_t)bank);
    set_flag(PIPE_FIX, PIPE_M, (event_t)bank);
  }
  for (int i = 0; i <= waves * panels; ++i) {
    if (i < waves * panels) {
      const int tile = first + i / panels * step;
      const int row = tile % row_tiles * Active, col = tile / row_tiles * N;
      const int k = i % panels * K, bank = i & 1;
      wait_flag(PIPE_MTE1, PIPE_MTE2, (event_t)bank);
      TASSIGN(a, bank * Bank);
      TASSIGN(b, bank * Bank + M * K * sizeof(T));
      GlobalTensor<T, Shape2, Pitch> input(x + int64_t(row) * width + k,
                                           {1, 1, 1, Active, K},
                                           {1, 1, 1, width, 1});
      TLOAD(a, input);
      copy_gm_to_cbuf(b.data(), w + int64_t(col) * width + k * N, 0, 1,
                      K * N * sizeof(T) / 32, 0, 0, (pad_t)0);
      set_flag(PIPE_MTE2, PIPE_MTE1, (event_t)bank);
    }
    if (!i)
      continue;
    const int panel = (i - 1) % panels, wave = (i - 1) / panels,
              bank = (i - 1) & 1,
              acc_bank = M * N * sizeof(Acc) > 65536 ? 0 : (wave & 1);
    TileAcc<Acc, M, N> acc;
    TASSIGN(acc, acc_bank * M * N * sizeof(Acc));
    wait_flag(PIPE_MTE2, PIPE_MTE1, (event_t)bank);
    TASSIGN(a, bank * Bank);
    TASSIGN(b, bank * Bank + M * K * sizeof(T));
    if (!panel)
      wait_flag(PIPE_FIX, PIPE_M, (event_t)acc_bank);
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
      if (!panel && !k)
        TMATMUL(acc, left, right);
      else
        TMATMUL_ACC(acc, acc, left, right);
      set_flag(PIPE_M, PIPE_MTE1, (event_t)slot);
    }
    set_flag(PIPE_MTE1, PIPE_MTE2, (event_t)bank);
    if (panel + 1 == panels) {
      int tile = first + wave * step, row = tile % row_tiles * Active,
          col = tile / row_tiles * N;
      GlobalTensor<Out, Shape2, Pitch> out(sums + int64_t(row) * columns + col,
                                           {1, 1, 1, Active, N},
                                           {1, 1, 1, columns, 1});
      TileAcc<Acc, M, N, Active, N> result;
      TASSIGN(result, acc_bank * M * N * sizeof(Acc));
      set_flag(PIPE_M, PIPE_FIX, (event_t)acc_bank);
      wait_flag(PIPE_M, PIPE_FIX, (event_t)acc_bank);
      TSTORE(out, result);
      set_flag(PIPE_FIX, PIPE_M, (event_t)acc_bank);
    }
  }
  for (int bank = 0; bank < 2; ++bank) {
    wait_flag(PIPE_MTE1, PIPE_MTE2, (event_t)bank);
    wait_flag(PIPE_M, PIPE_MTE1, (event_t)bank);
    wait_flag(PIPE_FIX, PIPE_M, (event_t)bank);
  }
  pipe_barrier(PIPE_ALL);
}

extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
  if (args[6] == 1) {
    if (!args[5] && args[4] % 256 == 0)
      project<int8_t, int32_t, int32_t, 16, 256, 512, 1>(args);
    else if (!args[5])
      project<int8_t, int32_t, int32_t, 16, 128, 1024, 1>(args);
    else if (args[4] % 128 == 0)
      project<bfloat16_t, float, bfloat16_t, 16, 128, 512, 1>(args);
    else
      project<bfloat16_t, float, bfloat16_t, 16, 32, 512, 1>(args);
  } else if (args[6] == 8) {
    if (!args[5] && args[4] % 256 == 0)
      project<int8_t, int32_t, int32_t, 16, 256, 512, 8>(args);
    else if (!args[5])
      project<int8_t, int32_t, int32_t, 16, 128, 1024, 8>(args);
    else if (args[4] % 128 == 0)
      project<bfloat16_t, float, bfloat16_t, 16, 128, 512, 8>(args);
    else
      project<bfloat16_t, float, bfloat16_t, 16, 32, 512, 8>(args);
  } else if (args[6] >= 128) {
    if (!args[5] && args[4] % 256 == 0)
      project<int8_t, int32_t, int32_t, 128, 256, 512>(args);
    else if (!args[5])
      project<int8_t, int32_t, int32_t, 128, 128, 1024>(args);
    else if (args[4] % 128 == 0)
      project<bfloat16_t, float, bfloat16_t, 128, 128, 512>(args);
    else
      project<bfloat16_t, float, bfloat16_t, 128, 32, 512>(args);
  } else if (args[6] == 64) {
    if (!args[5] && args[4] % 256 == 0)
      project<int8_t, int32_t, int32_t, 64, 256, 512>(args);
    else if (!args[5])
      project<int8_t, int32_t, int32_t, 64, 128, 1024>(args);
    else if (args[4] % 128 == 0)
      project<bfloat16_t, float, bfloat16_t, 64, 128, 512>(args);
    else
      project<bfloat16_t, float, bfloat16_t, 64, 32, 512>(args);
  } else {
    if (!args[5] && args[4] % 256 == 0)
      project<int8_t, int32_t, int32_t, 16, 256, 512>(args);
    else if (!args[5])
      project<int8_t, int32_t, int32_t, 16, 128, 1024>(args);
    else if (args[4] % 128 == 0)
      project<bfloat16_t, float, bfloat16_t, 16, 128, 512>(args);
    else
      project<bfloat16_t, float, bfloat16_t, 16, 32, 512>(args);
  }
}
