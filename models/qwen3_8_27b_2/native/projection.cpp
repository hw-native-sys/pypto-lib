// SPDX-License-Identifier: Apache-2.0
// Each weight panel stores 32-byte K fragments contiguously across its output channels.
#include <pto/pto-inst.hpp>
#include "intrinsic.h"
#include "tensor.h"

using namespace pto;

template<typename T>
__aicore__ inline __gm__ T* data(__gm__ int64_t* args, int i) {
    auto t = reinterpret_cast<__gm__ Tensor*>(args[i]);
    return reinterpret_cast<__gm__ T*>(t->buffer.addr) + t->start_offset;
}

template<typename T, typename Acc, typename Out, int M, int N, int K>
__aicore__ inline void project(__gm__ int64_t* args) {
    constexpr int Step = 32768 / (N * sizeof(T)) > 256 ? 256 : 32768 / (N * sizeof(T));
    constexpr int Bank = (M + N) * K * sizeof(T);
    int width = args[3], columns = args[4];
    auto x = data<T>(args, 0);
    auto w = data<T>(args, 1);
    auto sums = data<Out>(args, 2);
    using X = Tile<TileType::Mat, T, M, K, BLayout::ColMajor, M, K, SLayout::RowMajor, 512>;
    using W = Tile<TileType::Mat, T, N, K, BLayout::ColMajor, N, K, SLayout::RowMajor, 512>;
    using Shape2 = Shape<1, 1, 1, DYNAMIC, DYNAMIC>;
    using Pitch = pto::Stride<1, 1, 1, DYNAMIC, 1>;
    for (int tile = get_block_idx(args); tile < columns / N; tile += get_block_num(args)) {
        TileAcc<Acc, M, N> acc;
        TASSIGN(acc, 0);
        X a;
        W b;
        auto weight = w + int64_t(tile) * width * N;
        for (int bank = 0; bank < 2; ++bank) {
            set_flag(PIPE_MTE1, PIPE_MTE2, (event_t)bank);
            set_flag(PIPE_M, PIPE_MTE1, (event_t)bank);
        }
        for (int iteration = 0; iteration <= width / K; ++iteration) {
            if (iteration < width / K) {
                int start = iteration * K;
                int bank = iteration & 1;
                wait_flag(PIPE_MTE1, PIPE_MTE2, (event_t)bank);
                TASSIGN(a, bank * Bank);
                TASSIGN(b, bank * Bank + M * K * sizeof(T));
                GlobalTensor<T, Shape2, Pitch> input(x + start, {1,1,1,M,K}, {1,1,1,width,1});
                TLOAD(a, input);
                copy_gm_to_cbuf(b.data(), weight + start*N, 0, 1, K*N*sizeof(T)/32, 0, 0, (pad_t)0);
                set_flag(PIPE_MTE2, PIPE_MTE1, (event_t)bank);
            }
            if (!iteration) continue;
            int panel = iteration - 1;
            int bank = panel & 1;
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
                pto_load_cbuf_to_cb(right.data(), b.data() + k*N, 0, Step*N*sizeof(T)/512, 1, 0);
                set_flag(PIPE_MTE1, PIPE_M, (event_t)slot);
                wait_flag(PIPE_MTE1, PIPE_M, (event_t)slot);
                if (panel == 0 && k == 0) TMATMUL(acc, left, right);
                else TMATMUL_ACC(acc, acc, left, right);
                set_flag(PIPE_M, PIPE_MTE1, (event_t)slot);
            }
            set_flag(PIPE_MTE1, PIPE_MTE2, (event_t)bank);
        }
        for (int bank = 0; bank < 2; ++bank) {
            wait_flag(PIPE_MTE1, PIPE_MTE2, (event_t)bank);
            wait_flag(PIPE_M, PIPE_MTE1, (event_t)bank);
        }
        GlobalTensor<Out, Shape2, Pitch> out(sums + tile*N, {1,1,1,M,N}, {1,1,1,columns,1});
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        TSTORE(out, acc);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
        pipe_barrier(PIPE_ALL);
    }
}


extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    if (args[6] == 64) {
        if (!args[5]) project<int8_t, int32_t, int32_t, 64, 128, 1024>(args);
        else if (args[4] % 128 == 0) project<bfloat16_t, float, bfloat16_t, 64, 128, 512>(args);
        else project<bfloat16_t, float, bfloat16_t, 64, 32, 512>(args);
    } else {
        if (!args[5]) project<int8_t, int32_t, int32_t, 16, 128, 1024>(args);
        else if (args[4] % 128 == 0) project<bfloat16_t, float, bfloat16_t, 16, 128, 512>(args);
        else project<bfloat16_t, float, bfloat16_t, 16, 32, 512>(args);
    }
}
