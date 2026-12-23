// SPDX-License-Identifier: Apache-2.0
// Cube-only PyPTO task for the transposed-weight projections.
#include <pto/pto-inst.hpp>
#include "intrinsic.h"
#include "tensor.h"

using namespace pto;

namespace {
__aicore__ inline __gm__ bfloat16_t* tensor_data(__gm__ int64_t* args, int index) {
    auto descriptor = reinterpret_cast<__gm__ Tensor*>(args[index]);
    return reinterpret_cast<__gm__ bfloat16_t*>(descriptor->buffer.addr) + descriptor->start_offset;
}

template<int Columns, int Width, typename Tile>
__aicore__ inline void load_panel(Tile& tile, __gm__ bfloat16_t* weights, int index, int columns) {
    // The tied vocabulary matrix also supplies embedding rows.
    if (columns != 248320) {
        copy_gm_to_cbuf(tile.data(), weights + index * Columns * Width, 0, 1,
                        Columns * Width / 16, 0, 0, (pad_t)0);
        return;
    }
    using Matrix = GlobalTensor<bfloat16_t, Shape<1, 1, 1, Columns, Width>, pto::Stride<1, 1, 1, Width, 1>>;
    Matrix panel(weights + index * Columns * Width);
    TLOAD(tile, panel);
}

template<int Rows, int ColumnsPerTile, int Width>
__aicore__ inline void project(__gm__ int64_t* args, int columns) {
    constexpr int Step = 256;
    using Matrix = GlobalTensor<bfloat16_t, Shape<1, 1, 1, DYNAMIC, DYNAMIC>, pto::Stride<1, 1, 1, DYNAMIC, 1>>;
    using Weight = Tile<TileType::Mat, bfloat16_t, ColumnsPerTile, Width, BLayout::ColMajor,
                        ColumnsPerTile, Width, SLayout::RowMajor, 512>;
    using Transposed = Tile<TileType::Mat, bfloat16_t, Width, ColumnsPerTile, BLayout::RowMajor,
                            Width, ColumnsPerTile, SLayout::ColMajor, 512>;
    using Input = Tile<TileType::Mat, bfloat16_t, Rows, Width, BLayout::ColMajor,
                       Rows, Width, SLayout::RowMajor, 512>;
    auto input = tensor_data(args, 0);
    auto weights = tensor_data(args, 1);
    auto output = tensor_data(args, 2);
    Input activation;
    TASSIGN(activation, 0);
    Matrix source(input, {1, 1, 1, Rows, Width}, {1, 1, 1, Width, 1});
    TLOAD(activation, source);
    // Use the logical simpler task index. The physical core can change on replay.
    int first = get_block_idx(args), stride = get_block_num(args);
    int count = columns / ColumnsPerTile;
    if (first >= count) return;
    constexpr bool overlap = (Rows + 2 * ColumnsPerTile) * Width * sizeof(bfloat16_t) <= 512 * 1024;
    constexpr int weight_bytes = ColumnsPerTile * Width * sizeof(bfloat16_t);
    int stage_index = 0;
    Weight weight;
    TASSIGN(weight, Rows * Width * sizeof(bfloat16_t));
    load_panel<ColumnsPerTile, Width>(weight, weights, first, columns);
    for (int tile = first; tile < count; tile += stride) {
        int column = tile * ColumnsPerTile;
        TASSIGN(weight, Rows * Width * sizeof(bfloat16_t) + stage_index * weight_bytes);
        Transposed transposed;
        TRESHAPE(transposed, weight);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        if constexpr (overlap) {
            stage_index ^= 1;
            if (tile + stride < count) {
                Weight next;
                TASSIGN(next, Rows * Width * sizeof(bfloat16_t) + stage_index * weight_bytes);
                load_panel<ColumnsPerTile, Width>(next, weights, tile + stride, columns);
            }
        }
        TileAcc<float, Rows, ColumnsPerTile> accumulator;
        TASSIGN(accumulator, 0);
        for (int k = 0; k < Width; k += Step) {
            int stage = (k / Step) & 1;
            auto event = static_cast<event_t>(stage);
            TileLeft<bfloat16_t, Rows, Step> left;
            TileRight<bfloat16_t, Step, ColumnsPerTile> right;
            TASSIGN(left, stage * 32768);
            TASSIGN(right, stage * 32768);
            if (k >= 2 * Step) wait_flag(PIPE_M, PIPE_MTE1, event);
            TEXTRACT(left, activation, 0, k);
            TEXTRACT(right, transposed, k, 0);
            set_flag(PIPE_MTE1, PIPE_M, event);
            wait_flag(PIPE_MTE1, PIPE_M, event);
            if (k == 0) {
                TMATMUL(accumulator, left, right);
            } else {
                TMATMUL_ACC(accumulator, accumulator, left, right);
            }
            if (k + 2 * Step < Width) set_flag(PIPE_M, PIPE_MTE1, event);
        }
        // FIX converts FP32 to BF16 on its way to GM, freeing the vector cores.
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        Matrix destination(output + column, {1, 1, 1, Rows, ColumnsPerTile}, {1, 1, 1, columns, 1});
        TSTORE(destination, accumulator);
        pipe_barrier(PIPE_ALL);
        if constexpr (!overlap) {
            if (tile + stride < count) {
                load_panel<ColumnsPerTile, Width>(weight, weights, tile + stride, columns);
            }
        }
    }
}
}  // namespace

template<int Rows>
__aicore__ inline void project_rows(__gm__ int64_t* args) {
    int width = args[3], columns = args[4];
    if (width == 1024 && columns % 64 == 0) project<Rows, 64, 1024>(args, columns);
    else if (width == 1024) project<Rows, 32, 1024>(args, columns);
    else if (width == 2048) project<Rows, 32, 2048>(args, columns);
    else project<Rows, 32, 3584>(args, columns);
}

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    if (args[5] == 32) project_rows<32>(args);
    else project_rows<16>(args);
}
