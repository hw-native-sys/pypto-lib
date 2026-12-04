/*
Adapted from DeepGEMM-Ascend.

MIT License

Copyright (c) 2026 DeepSeek

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

#define ASCENDC_DUMP 0
#define ASCENDC_TILING_KEY_VAR_IMPL 0
#include "tensor.h"
#include "intrinsic.h"
#include <cstdint>
#include <type_traits>
#include <c_api/asc_simd.h>
#include <pto/pto-inst.hpp>

namespace qkv_device {

template <typename T1, typename T2>
__aicore__ constexpr auto ceil_div(T1 a, T2 b) -> decltype(a + b) { return (a + b - 1) / b; }

template <typename T1, typename T2>
__aicore__ constexpr auto aligned(T1 a, T2 b) -> decltype(a + b) { return (a + b - 1) / b * b; }

inline constexpr uint32_t kNumAICores = 32;
inline constexpr uint32_t L1SizeBytes = 512 * 1024;
inline constexpr uint32_t L0ASizeBytes = 64 * 1024;
inline constexpr uint32_t L0BSizeBytes = 64 * 1024;
inline constexpr uint32_t L0CSizeBytes = 256 * 1024;
inline constexpr uint32_t UBSizeBytes = 256 * 1024;
inline constexpr uint32_t kDataBlockBytes = 32;
inline constexpr uint32_t kNumPipeEvents = 8;
inline constexpr uint32_t FRAC_MN = 16;
inline constexpr uint32_t MX_ADDR_DIV = 16;
inline constexpr uint32_t MX_SF_DIVISOR = 64;

template <typename T>
__aicore__ constexpr uint32_t get_frac_k() {
    return kDataBlockBytes / sizeof(T);
}

enum class Major : uint8_t { K, MN };
template <typename T, Major kMajor = Major::K>
struct gm_ptr {
    uintptr_t addr;
    uint64_t stride_outer;

    using dtype_t = T;

    constexpr __aicore__ gm_ptr(uint64_t stride_outer, uintptr_t addr) : addr(addr), stride_outer(stride_outer) {}

    template <typename dst_dtype_t = dtype_t>
    __aicore__ __gm__ dst_dtype_t* ptr() const {
        return reinterpret_cast<__gm__ dst_dtype_t*>(addr);
    }

    constexpr __aicore__ gm_ptr index(uint64_t mn_idx, uint64_t k_idx) const {
        gm_ptr r = *this;
        if constexpr (kMajor == Major::K) {
            r.addr += sizeof(dtype_t) * (mn_idx * stride_outer + k_idx);
        } else {
            r.addr += sizeof(dtype_t) * (k_idx * stride_outer + mn_idx);
        }
        return r;
    }

};
template <typename T, typename dst_t> struct cvt_pointee { using type = dst_t*; };
template <typename T, typename dst_t> struct cvt_pointee<__cbuf__ T*, dst_t> { using type = __cbuf__ dst_t*; };
template <typename T, typename dst_t> struct cvt_pointee<__ca__ T*, dst_t> { using type = __ca__ dst_t*; };
template <typename T, typename dst_t> struct cvt_pointee<__cb__ T*, dst_t> { using type = __cb__ dst_t*; };
template <typename T, typename dst_t> struct cvt_pointee<__cc__ T*, dst_t> { using type = __cc__ dst_t*; };
template <typename T, typename dst_t> struct cvt_pointee<__ubuf__ T*, dst_t> { using type = __ubuf__ dst_t*; };
template <typename ptr_t, typename dst_t>
using cvt_pointee_t = typename cvt_pointee<ptr_t, dst_t>::type;

template <typename ptr_t, typename elem_t>
struct operand_ptr {
    uintptr_t addr;
    const uint64_t shape_mn, shape_k;  // GEMM operand dimensions (logical, layout-invariant)

    using dtype_t = elem_t;

    constexpr __aicore__ operand_ptr(uint64_t shape_mn, uint64_t shape_k, uintptr_t addr = 0) :
        addr(addr), shape_mn(shape_mn), shape_k(shape_k) {}

    template <typename dst_dtype_t = dtype_t>
    __aicore__ cvt_pointee_t<ptr_t, dst_dtype_t> ptr() const {
        return reinterpret_cast<cvt_pointee_t<ptr_t, dst_dtype_t>>(addr);
    }

    constexpr __aicore__ uint64_t size_per_stage() const { return shape_mn * shape_k * sizeof(dtype_t); }
    constexpr __aicore__ uintptr_t offset(uint32_t n) const { return addr + n * size_per_stage(); }
    constexpr __aicore__ operand_ptr<ptr_t, elem_t> operator[](uint32_t i) const {
        operand_ptr<ptr_t, elem_t> r = *this;
        r.addr = offset(i);
        return r;
    }

    // Byte-granular addressing for NZ fractal layouts (element/stage strides do not apply).
    constexpr __aicore__ operand_ptr<ptr_t, elem_t> offset_bytes(uint64_t bytes) const {
        operand_ptr<ptr_t, elem_t> r = *this;
        r.addr += bytes;
        return r;
    }

};

template <typename ptr_t, typename elem_t>
struct result_ptr {
    uintptr_t addr;
    const uint64_t shape_m, shape_n;  // GEMM output dimensions

    using dtype_t = elem_t;

    constexpr __aicore__ result_ptr(uint64_t shape_m, uint64_t shape_n, uintptr_t addr = 0) :
        addr(addr), shape_m(shape_m), shape_n(shape_n) {}

    template <typename dst_dtype_t = dtype_t>
    __aicore__ cvt_pointee_t<ptr_t, dst_dtype_t> ptr() const {
        return reinterpret_cast<cvt_pointee_t<ptr_t, dst_dtype_t>>(addr);
    }

    constexpr __aicore__ uint64_t size_per_stage() const { return shape_m * shape_n * sizeof(dtype_t); }
    constexpr __aicore__ uintptr_t offset(uint32_t n) const { return addr + n * size_per_stage(); }
    constexpr __aicore__ result_ptr<ptr_t, elem_t> operator[](uint32_t i) const {
        result_ptr<ptr_t, elem_t> r = *this;
        r.addr = offset(i);
        return r;
    }

};

template <typename T> using l1_ptr = operand_ptr<__cbuf__ T*, T>;
template <typename T> using l0a_ptr = operand_ptr<__ca__ T*, T>;
template <typename T> using l0b_ptr = operand_ptr<__cb__ T*, T>;
template <typename T> using l0c_ptr = result_ptr<__cc__ T*, T>;
template <typename T> using ub_ptr = result_ptr<__ubuf__ T*, T>;

#if defined(__DAV_VEC__)
template <uint32_t Rows, uint32_t Cols, asc_load_l2_cache_mode Cache = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
          typename T>
__aicore__ inline void load_ub_rows(uintptr_t dst, __gm__ T* src, uint32_t rows, uint64_t src_stride) {
    using Vec = pto::Tile<pto::TileType::Vec, T, Rows, Cols, pto::BLayout::RowMajor,
                          pto::DYNAMIC, Cols>;
    using Shape = pto::Shape<1, 1, 1, pto::DYNAMIC, Cols>;
    using Stride = pto::Stride<1, 1, 1, pto::DYNAMIC, 1>;
    constexpr auto hint = Cache == asc_load_l2_cache_mode::NOTALLOC_KEEP
                              ? pto::TLoadL2Hint::NotAllocKeep : pto::TLoadL2Hint::NormalFirstVictim;
    Vec tile(rows);
    pto::TASSIGN(tile, dst);
    pto::GlobalTensor<T, Shape, Stride> source(src, Shape(rows), Stride(src_stride));
    pto::TLOAD<hint>(tile, source);
}

template <uint32_t Capacity, typename T>
__aicore__ inline void load_ub_prefix(__ubuf__ T* dst, __gm__ T* src, uint32_t count) {
    using Vec = pto::Tile<pto::TileType::Vec, T, 1, Capacity, pto::BLayout::RowMajor, 1, pto::DYNAMIC>;
    using Shape = pto::Shape<1, 1, 1, 1, pto::DYNAMIC>;
    using Stride = pto::Stride<1, 1, 1, Capacity, 1>;
    Vec tile(count);
    pto::TASSIGN(tile, reinterpret_cast<uintptr_t>(dst));
    pto::GlobalTensor<T, Shape, Stride> source(src, Shape(count));
    pto::TLOAD(tile, source);
}

template <uint32_t Rows, int Cols, bool Partial = false, typename T>
__aicore__ inline void store_ub_rows(__gm__ T* dst, __ubuf__ T* src, uint32_t cols = Cols, uint64_t dst_stride = Cols) {
    using Vec = pto::Tile<pto::TileType::Vec, T, Rows, Cols, pto::BLayout::RowMajor,
                          Rows, Partial ? pto::DYNAMIC : Cols>;
    using Shape = pto::Shape<1, 1, 1, Rows, Partial ? pto::DYNAMIC : Cols>;
    using Stride = pto::Stride<1, 1, 1, pto::DYNAMIC, 1>;
    Vec tile;
    Shape shape;
    if constexpr (Partial) {
        tile.SetValidCol(cols);
        shape = Shape(cols);
    }
    pto::TASSIGN(tile, reinterpret_cast<uintptr_t>(src));
    pto::GlobalTensor<T, Shape, Stride> target(dst, shape, Stride(dst_stride));
    pto::TSTORE(target, tile);
}

template <uint32_t L1Rows, uint32_t HalfRows, uint32_t K>
__aicore__ inline void insert_weight_half(uintptr_t dst, uintptr_t src, uint32_t lane) {
    // The VF produces one padded UB row per K fractal. View each as a contiguous DMA burst.
    constexpr uint32_t Bursts = K / kDataBlockBytes;
    constexpr uint32_t HalfBytes = HalfRows * kDataBlockBytes;
    using Vec = pto::Tile<pto::TileType::Vec, int8_t, Bursts, HalfBytes + kDataBlockBytes,
                          pto::BLayout::RowMajor, Bursts, HalfBytes>;
    using Mat = pto::Tile<pto::TileType::Mat, int8_t, Bursts, L1Rows * kDataBlockBytes,
                          pto::BLayout::RowMajor>;
    Vec input;
    Mat output;
    pto::TASSIGN(input, src);
    pto::TASSIGN(output, dst);
    pto::TINSERT(output, input, 0, lane * HalfBytes);
}
#endif

#if defined(__DAV_CUBE__)
template <uint32_t Rows, uint32_t Cols, pto::Layout Layout>
__aicore__ inline void load_activation(uintptr_t dst, __gm__ float8_e4m3_t* src, uint32_t rows, uint64_t src_stride) {
    using Mat = pto::Tile<pto::TileType::Mat, float8_e4m3_t, Rows, Cols, pto::BLayout::ColMajor,
                          pto::DYNAMIC, Cols, pto::SLayout::RowMajor, 512>;
    Mat tile(rows);
    pto::TASSIGN(tile, dst);
    if constexpr (Layout == pto::Layout::ND) {
        using Shape = pto::Shape<1, 1, 1, pto::DYNAMIC, Cols>;
        using Stride = pto::Stride<1, 1, 1, pto::DYNAMIC, 1>;
        pto::GlobalTensor<float8_e4m3_t, Shape, Stride> source(src, Shape(rows), Stride(src_stride));
        pto::TLOAD(tile, source);
    } else {
        // QA stores each C0 panel at the stride of the full token batch.
        using Shape = pto::Shape<1, Cols / kDataBlockBytes, 1, FRAC_MN, kDataBlockBytes>;
        using Stride = pto::Stride<1, pto::DYNAMIC, 1, 1, 1>;
        pto::GlobalTensor<float8_e4m3_t, Shape, Stride, pto::Layout::NZ> source(src, Shape(), Stride(src_stride));
        pto::TLOAD(tile, source);
    }
}

template <uint32_t Columns, uint32_t Pairs, asc_load_l2_cache_mode Cache, Major M>
__aicore__ inline void load_mx_scales(uintptr_t dst, gm_ptr<int16_t, M> src, uint32_t columns, uint32_t pairs) {
    // Both operand scale buffers use the same [C0 rows, scale pair] fractal in L1.
    using Mat = pto::Tile<pto::TileType::Mat, float8_e8m0_t, 2 * Pairs, Columns, pto::BLayout::ColMajor,
                          pto::DYNAMIC, pto::DYNAMIC, pto::SLayout::ColMajor, 32>;
    constexpr auto layout = M == Major::K ? pto::Layout::MX_B_DN : pto::Layout::MX_B_ND;
    constexpr auto hint = Cache == asc_load_l2_cache_mode::NOTALLOC_KEEP
                              ? pto::TLoadL2Hint::NotAllocKeep : pto::TLoadL2Hint::NormalFirstVictim;
    using Shape = pto::TileShape2D<float8_e8m0_t, pto::DYNAMIC, pto::DYNAMIC, layout>;
    using Stride = pto::BaseShape2D<float8_e8m0_t, pto::DYNAMIC, pto::DYNAMIC, layout>;
    Mat tile(2 * pairs, columns);
    pto::TASSIGN(tile, dst);
    // BaseShape2D takes a byte-scale K extent for DN and a column pitch for ND.
    const uint64_t scale_extent = M == Major::K ? 2 * src.stride_outer : 2 * pairs;
    const uint64_t column_pitch = M == Major::K ? columns : src.stride_outer;
    pto::GlobalTensor<float8_e8m0_t, Shape, Stride, layout> source(
        src.template ptr<float8_e8m0_t>(), Shape(2 * pairs, columns), Stride(scale_extent, column_pitch));
    pto::TLOAD<hint>(tile, source);
}
#endif

#if defined(__DAV_CUBE__)
template <bool Left, uint32_t SrcRows, uint32_t SrcK, uint32_t DstRows, uint32_t DstK>
__aicore__ inline void extract_operand(uintptr_t dst, uintptr_t src, uint32_t rows, uint32_t row, uint32_t k) {
    constexpr auto order = Left ? pto::BLayout::ColMajor : pto::BLayout::RowMajor;
    constexpr auto fractal = Left ? pto::SLayout::RowMajor : pto::SLayout::ColMajor;
    using Mat = pto::Tile<pto::TileType::Mat, float8_e4m3_t, Left ? SrcRows : SrcK, Left ? SrcK : SrcRows,
                          order, Left ? SrcRows : SrcK, Left ? SrcK : SrcRows, fractal, 512>;
    using LeftTile = pto::TileLeftCompact<float8_e4m3_t, DstRows, DstK, pto::DYNAMIC, DstK>;
    using RightTile = pto::TileRightCompact<float8_e4m3_t, DstK, DstRows, DstK, pto::DYNAMIC>;
    using Operand = std::conditional_t<Left, LeftTile, RightTile>;
    Mat input;
    Operand output(rows);
    pto::TASSIGN(input, src);
    pto::TASSIGN(output, dst);
    pto::TEXTRACT(output, input, Left ? row : k, Left ? k : row);
}

template <bool Left, uint32_t SrcRows, uint32_t SrcPairs, uint32_t DstRows, uint32_t DstK>
__aicore__ inline void extract_scales(uintptr_t operand, uintptr_t src, uint32_t rows, uint32_t row, uint32_t pair) {
    constexpr uint32_t SrcScales = 2 * SrcPairs;
    constexpr uint32_t DstScales = DstK / 32;
    constexpr uint32_t MatRows = Left ? SrcRows : SrcScales;
    constexpr uint32_t MatCols = Left ? SrcScales : SrcRows;
    constexpr auto order = Left ? pto::BLayout::RowMajor : pto::BLayout::ColMajor;
    constexpr auto fractal = Left ? pto::SLayout::RowMajor : pto::SLayout::ColMajor;
    using Mat = pto::Tile<pto::TileType::Mat, float8_e8m0_t, MatRows, MatCols,
                          order, MatRows, MatCols, fractal, 32>;
    using LeftScale = pto::TileLeftScaleCompact<float8_e8m0_t, DstRows, DstScales, pto::DYNAMIC, DstScales>;
    using RightScale = pto::TileRightScaleCompact<float8_e8m0_t, DstScales, DstRows, DstScales, pto::DYNAMIC>;
    using Scale = std::conditional_t<Left, LeftScale, RightScale>;
    Mat input;
    Scale output(rows);
    pto::TASSIGN(input, src);
    pto::TASSIGN(output, operand / MX_ADDR_DIV);
    pto::TEXTRACT(output, input, Left ? row : 2 * pair, Left ? 2 * pair : row);
}

template <uint32_t Rows, uint32_t Cols, pto::TStoreL2Hint Hint>
__aicore__ inline void store_projection(
    __gm__ bfloat16_t* dst, uintptr_t src, uint32_t rows, uint32_t cols, uint64_t dst_stride
) {
    using Acc = pto::TileAccCompact<float, Rows, Cols, pto::DYNAMIC, pto::DYNAMIC>;
    using Shape = pto::Shape<1, 1, 1, pto::DYNAMIC, pto::DYNAMIC>;
    using Stride = pto::Stride<1, 1, 1, pto::DYNAMIC, 1>;
    Acc tile(rows, cols);
    pto::TASSIGN(tile, src);
    pto::GlobalTensor<bfloat16_t, Shape, Stride> output(dst, Shape(rows, cols), Stride(dst_stride));
    pto::TSTORE<Hint, pto::STPhase::Final>(output, tile);
}
#endif

template <pipe_t kSrc, pipe_t kDst>
struct PipeEvent {
    uint32_t base;
};

template <pipe_t kSrc, pipe_t kDst, uint32_t kNumStages = 1>
__aicore__ __forceinline__ void notify(PipeEvent<kSrc, kDst> event, uint32_t stage_idx = 0) {
    #pragma unroll
    for (uint32_t i = 0; i < kNumStages; ++i)
        asc_sync_notify(kSrc, kDst, static_cast<event_t>(event.base + stage_idx + i));
}

template <pipe_t kSrc, pipe_t kDst, uint32_t kNumStages = 1>
__aicore__ __forceinline__ void wait(PipeEvent<kSrc, kDst> event, uint32_t stage_idx = 0) {
    #pragma unroll
    for (uint32_t i = 0; i < kNumStages; ++i)
        asc_sync_wait(kSrc, kDst, static_cast<event_t>(event.base + stage_idx + i));
}

__aicore__ inline void set_intra_block(pipe_t pipe, uint8_t subblock_id, uint8_t flag_id) {
    asc_sync_intra_arrive(pipe, ((subblock_id & 1) << 4) | (flag_id & 0xf));
}

__aicore__ inline void wait_intra_block(pipe_t pipe, uint8_t subblock_id, uint8_t flag_id) {
    // AIV ignores subblock_id for intra-block waiting.
    if ASCEND_IS_AIV {
        asc_sync_intra_wait(pipe, flag_id & 0xf);
    } else {
        asc_sync_intra_wait(pipe, ((subblock_id & 1) << 4) | (flag_id & 0xf));
    }
}

template <pipe_t pipe, uint32_t size, uint32_t offset = 0>
__aicore__ inline void set_intra_blocks(uint8_t subblock_id) {
    for (uint32_t i = 0; i < size; i++)
        set_intra_block(pipe, subblock_id, offset + i);
}

template <pipe_t pipe, uint32_t size, uint32_t offset = 0>
__aicore__ inline void wait_intra_blocks(uint8_t subblock_id) {
    for (uint32_t i = 0; i < size; i++)
        wait_intra_block(pipe, subblock_id, offset + i);
}

__aicore__ inline void swizzled_block(uint32_t block_idx, uint32_t num_m_blocks, uint32_t num_n_blocks,
                                      uint32_t group_m, bool xor_n, bool snake,
                                      uint32_t& m_block_idx, uint32_t& n_block_idx) {
    // Small M needs no swizzle; the last <group_m rows run row-major so cores share A.
    if (num_m_blocks < group_m) {
        m_block_idx = block_idx / num_n_blocks;
        n_block_idx = block_idx % num_n_blocks;
        return;
    }
    const uint32_t tail_m_start = num_m_blocks - num_m_blocks % group_m;
    const uint32_t tail_start = tail_m_start * num_n_blocks;
    if (block_idx >= tail_start) {
        const uint32_t tail = block_idx - tail_start;
        m_block_idx = tail_m_start + tail / num_n_blocks;
        n_block_idx = tail % num_n_blocks;
        return;
    }

    const uint32_t group_n = 32 / group_m;
    const uint32_t n_groups = num_n_blocks / group_n;
    const uint32_t blocks_per_superrow = group_m * num_n_blocks;
    const uint32_t full_blocks = n_groups * 32;
    const uint32_t superrow = block_idx / blocks_per_superrow;
    const uint32_t within = block_idx - superrow * blocks_per_superrow;
    if (within < full_blocks) {
        const uint32_t group = within / 32;
        const uint32_t local = within - group * 32;
        const uint32_t m_local = local & (group_m - 1);
        uint32_t n_local = local / group_m;
        if (xor_n) n_local ^= m_local;
        const uint32_t n_group = snake && (superrow & 1) ? n_groups - 1 - group : group;
        m_block_idx = superrow * group_m + m_local;
        n_block_idx = n_group * group_n + n_local;
    } else {
        const uint32_t rem = within - full_blocks;
        m_block_idx = superrow * group_m + (rem & (group_m - 1));
        n_block_idx = n_groups * group_n + rem / group_m;
    }
}

template <uint32_t BlockM, uint32_t BlockN, uint32_t Cores>
struct Scheduler {
    uint32_t next;
    const uint32_t workers;
    uint32_t rows;
    uint32_t m_blocks;
    uint32_t n_blocks;
    uint32_t num_blocks;

    __aicore__ Scheduler(uint32_t core, uint32_t m, uint32_t n, uint32_t worker_count)
        : next(core), workers(Cores == 0 ? worker_count : Cores), rows(m), m_blocks(ceil_div(m, BlockM)), n_blocks(ceil_div(n, BlockN)),
          num_blocks(m_blocks * n_blocks) {}

    __aicore__ bool get_next_block(uint32_t& m, uint32_t& n) {
        const uint32_t current = next;
        next += workers;
        if (current >= num_blocks)
            return false;
        swizzled_block(current, m_blocks, n_blocks, 4, true, true, m, n);
        return true;
    }

    __aicore__ uint32_t get_global_m_idx(uint32_t m) const { return m * BlockM; }
    __aicore__ uint32_t get_global_n_idx(uint32_t n) const { return n * BlockN; }
    __aicore__ uint32_t get_actual_m(uint32_t m) const { return min(rows - m * BlockM, BlockM); }
};

}  // namespace qkv_device

namespace qkv_device::math {

constexpr uint32_t kMinFP8SFExponent = 105;

__simd_callee__ inline void get_ue8m0_sf_exp(vector_uint16_t& sf_exp) {
    constexpr uint16_t kMantissaBits = 7;
    constexpr uint16_t kMantissaMask = (1u << kMantissaBits) - 1;
    constexpr uint16_t kQuantMaxMantissa = 3u << (kMantissaBits - 2);
    constexpr uint16_t kQuantMaxExponent = 8;
    constexpr uint16_t kSFOffset = (kQuantMaxExponent << kMantissaBits) - (kMantissaMask - kQuantMaxMantissa);
    const auto full_mask = asc_create_mask_b16(PAT_ALL);
    asc_max_scalar(sf_exp, sf_exp, static_cast<uint16_t>((kMinFP8SFExponent << kMantissaBits) + kSFOffset), full_mask);
    asc_add_scalar(sf_exp, sf_exp, static_cast<uint16_t>(-kSFOffset), full_mask);
    asc_shiftright_scalar(sf_exp, sf_exp, kMantissaBits, full_mask);
}

__simd_callee__ inline void get_ue8m0_sf_inv(vector_bfloat16_t& sf_inv, vector_uint16_t sf_exp) {
    constexpr uint16_t kMantissaBits = 7;
    constexpr uint16_t kReciprocalExponentBias = 254;
    const auto mask = asc_create_mask_b16(PAT_ALL);
    vector_uint16_t inverse_bits;
    asc_duplicate_scalar(inverse_bits, kReciprocalExponentBias, mask);
    asc_sub(inverse_bits, inverse_bits, sf_exp, mask);
    asc_shiftleft_scalar(inverse_bits, inverse_bits, kMantissaBits, mask);
    sf_inv = reinterpret_cast<vector_bfloat16_t&>(inverse_bits);
}

} // namespace qkv_device::math

namespace qkv_device {

inline constexpr uint32_t kHidden = 5120, kQLoraDim = 1280, kKVLatentDim = 512, kRopeDim = 64, kQKVDim = kQLoraDim + kKVLatentDim;
inline constexpr uint32_t kKVCacheSlotBytes = kKVLatentDim + kKVLatentDim / MX_SF_DIVISOR * sizeof(uint16_t);

inline constexpr uint32_t kWeightFreeEventBase = 0, kWeightReadyEventBase = 4;
inline constexpr uint32_t kWeightDrainEvent = 8, kQFirstReadyEvent = 13, kQReadyEvent = 14, kQKVReadyEvent = 15;

inline constexpr PipeEvent<PIPE_MTE2, PIPE_V> kRawFull{0}, kTransformFull{6};
inline constexpr PipeEvent<PIPE_V, PIPE_MTE2> kRawEmpty{0};
inline constexpr PipeEvent<PIPE_V, PIPE_MTE3> kNZFull{0}, kTransformDone{7};
inline constexpr PipeEvent<PIPE_MTE3, PIPE_V> kNZEmpty{0};
inline constexpr PipeEvent<PIPE_MTE2, PIPE_S> kMetadataFull{0};
inline constexpr PipeEvent<PIPE_MTE3, PIPE_MTE2> kStoresDone{0};

// Pack per-core Q/KV normalization, RoPE and quantization buffers in UB
template <bool kIsQ>
struct TransformLayout {
    static constexpr uint32_t kNumRows = 16, kLatentDim = kIsQ ? kQLoraDim : kKVLatentDim;
    static constexpr uint32_t kVectorLenB32 = sizeof(vector_float) / sizeof(float);
    static constexpr uint32_t kOutputStride = kIsQ ? kQLoraDim : aligned(kKVCacheSlotBytes, kDataBlockBytes);
    static constexpr ub_ptr<bfloat16_t> kInput{kNumRows, kLatentDim};
    static constexpr ub_ptr<bfloat16_t> kNormWeight{1, kLatentDim, kInput.offset(1)};
    static constexpr ub_ptr<float> kRMSScale{kNumRows, kVectorLenB32, kNormWeight.offset(1)};
    static constexpr ub_ptr<float8_e4m3_t> kOutput{kIsQ ? kNumRows + 1 : kNumRows, kOutputStride, kRMSScale.offset(1)};
    static constexpr ub_ptr<uint16_t> kSF{kLatentDim / MX_SF_DIVISOR, kNumRows, kOutput.offset(1)};
    static constexpr ub_ptr<float> kCosSin{kNumRows, kRopeDim, kOutput.offset(1)};
    static constexpr ub_ptr<int32_t> kMetadata{2, kNumRows, kCosSin.offset(1)};
    static constexpr uint32_t kEnd = kIsQ ? kSF.offset(1) : kMetadata.offset(1);
};

// Apply RoPE to the last 64 KV channels [448..511] within the 128-element tail vector [384..511]
__simd_callee__ inline void rope(__ubuf__ bfloat16_t* input, __ubuf__ float* cos_sin) {
    constexpr uint32_t kVectorLenB16 = sizeof(vector_bfloat16_t) / sizeof(bfloat16_t);
    constexpr uint32_t kTailOffset = kKVLatentDim - kVectorLenB16, kNumRopePairs = kRopeDim / 2;
    const auto mask = asc_create_mask_b32(PAT_ALL);
    const auto mask_b16 = asc_create_mask_b16(PAT_ALL);

    // Unpack 64 pairs: even[i] = x_{2i}, odd[i] = x_{2i+1} for i in [0, 64)
    vector_bfloat16_t source;
    vector_uint16_t result_low, result_high;
    vector_float even, odd, angles, cosine, sine, negative_sine, rotated_even, rotated_odd;
    asc_loadalign(source, input + kTailOffset);
    asc_bfloat162float(even, source, mask_b16);
    asc_bfloat162float_v2(odd, source, mask_b16);

    // Rotate pair i (p = i % 32): (x_{2i} * cos_p - x_{2i+1} * sin_p, x_{2i+1} * cos_p + x_{2i} * sin_p)
    asc_loadalign(angles, cos_sin);
    vector_int32_t lane;
    vector_uint32_t index, index_mask;
    asc_arange(lane, int32_t(0));
    asc_duplicate_scalar(index_mask, uint32_t(kNumRopePairs - 1), mask);
    asc_and(index, reinterpret_cast<vector_uint32_t&>(lane), index_mask, mask);
    asc_gather(cosine, angles, index);
    asc_add_scalar(index, index, uint32_t(kNumRopePairs), mask);
    asc_gather(sine, angles, index);
    asc_mul_scalar(negative_sine, sine, -1.0f, mask);
    asc_mul(rotated_even, odd, negative_sine, mask);
    asc_mula(rotated_even, even, cosine, mask);
    asc_mul(rotated_odd, odd, cosine, mask);
    asc_mula(rotated_odd, even, sine, mask);

    // Keep unrotated prefix pairs i < 32 (channels [384..447]) and pack back to BF16
    const auto prefix_mask = asc_create_mask_b32(PAT_VL32);
    asc_select(rotated_even, even, rotated_even, prefix_mask);
    asc_select(rotated_odd, odd, rotated_odd, prefix_mask);
    asc_float2bfloat16_rn_sat(reinterpret_cast<vector_bfloat16_t&>(result_low), rotated_even, mask_b16);
    asc_float2bfloat16_rn_sat_v2(reinterpret_cast<vector_bfloat16_t&>(result_high), rotated_odd, mask_b16);
    asc_or(reinterpret_cast<vector_uint16_t&>(source), result_low, result_high, mask_b16);
    asc_storealign(input + kTailOffset, source, mask_b16);
}

// Normalize a BF16 row slice, apply KV RoPE and quantize to FP8
template <uint32_t BLOCK_H>
__simd_callee__ inline void norm_quant_row(
    __ubuf__ bfloat16_t* input, __ubuf__ float* rms_scale_ptr, __ubuf__ bfloat16_t* weight,
    __ubuf__ float8_e4m3_t* output, __ubuf__ uint16_t* output_sf, uint16_t sf_offset,
    __ubuf__ float* cos_sin, uint16_t pitch_rows = 1
) {
    constexpr uint32_t kVectorLenB16 = sizeof(vector_bfloat16_t) / sizeof(bfloat16_t);
    constexpr uint32_t kQuantBlockH = MX_SF_DIVISOR / 2;
    constexpr uint32_t kNumQuantBlocksPerPair = 2 * kVectorLenB16 / kQuantBlockH;

    const auto mask_b8 = asc_create_mask_b8(PAT_ALL);
    const auto mask_b16 = asc_create_mask_b16(PAT_ALL);
    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);

    vector_float rms_scale;
    asc_loadalign_brc(rms_scale, rms_scale_ptr);

    // Map lane g in [0, BLOCK_H / 32) to MX32 group g: h_pair_idx = g / 8, quant_block_idx_in_pair = g % 8
    vector_uint16_t lane_idx, quant_block_idx_in_pair, h_pair_idx, index_mask, abs_bits_mask, quant_abs_max;
    asc_arange(reinterpret_cast<vector_int16_t&>(lane_idx), int16_t(0));
    asc_duplicate_scalar(index_mask, uint16_t(kNumQuantBlocksPerPair - 1), mask_b16);
    asc_and(quant_block_idx_in_pair, lane_idx, index_mask, mask_b16);
    asc_shiftright_scalar(h_pair_idx, lane_idx, uint16_t(__builtin_ctz(kNumQuantBlocksPerPair)), mask_b16);
    asc_duplicate_scalar(abs_bits_mask, uint16_t(0x7fff), mask_b16);
    asc_duplicate_scalar(quant_abs_max, uint16_t(0), mask_b16);

    // Deinterleave [0] = x_{2k}, [1] = x_{2k+1} and compute normalized = bf16(fp32(x) * rms_scale * fp32(w))
    vector_bfloat16_t normalized_bf16[BLOCK_H / (2 * kVectorLenB16)][2];
    #pragma unroll
    for (uint32_t h_idx = 0; h_idx < BLOCK_H; h_idx += 2 * kVectorLenB16) {
        auto& normalized = normalized_bf16[h_idx / (2 * kVectorLenB16)];
        auto& normalized_u16 = reinterpret_cast<vector_uint16_t(&)[2]>(normalized);
        vector_bfloat16_t input_pair[2], weight_pair[2];
        asc_loadalign_deintlv(input_pair[0], input_pair[1], input + h_idx);
        asc_loadalign_deintlv(weight_pair[0], weight_pair[1], weight + h_idx);
        #pragma unroll
        for (uint32_t parity_idx = 0; parity_idx < 2; ++ parity_idx) {
            vector_float val_low, val_high, weight_low, weight_high;
            vector_uint16_t result_low, result_high;
            asc_bfloat162float(val_low, input_pair[parity_idx], mask_b16);
            asc_bfloat162float_v2(val_high, input_pair[parity_idx], mask_b16);
            asc_bfloat162float(weight_low, weight_pair[parity_idx], mask_b16);
            asc_bfloat162float_v2(weight_high, weight_pair[parity_idx], mask_b16);

            asc_mul(val_low, val_low, rms_scale, mask_b32);
            asc_mul(val_low, val_low, weight_low, mask_b32);
            asc_mul(val_high, val_high, rms_scale, mask_b32);
            asc_mul(val_high, val_high, weight_high, mask_b32);
            asc_float2bfloat16_rn_sat(reinterpret_cast<vector_bfloat16_t&>(result_low), val_low, mask_b16);
            asc_float2bfloat16_rn_sat_v2(reinterpret_cast<vector_bfloat16_t&>(result_high), val_high, mask_b16);
            asc_or(normalized_u16[parity_idx], result_low, result_high, mask_b16);
        }

        // Round to BF16 before RoPE, preserving the original tail layout and arithmetic
        if constexpr (BLOCK_H == kKVLatentDim) {
            if (h_idx == kKVLatentDim - 2 * kVectorLenB16) {
                asc_storealign_intlv(input + h_idx, normalized[0], normalized[1]);
                asc_mem_bar(VST_VLD);
                rope(input, cos_sin);
                asc_mem_bar(VST_VLD);
                asc_loadalign_deintlv(normalized[0], normalized[1], input + h_idx);
            }
        }

        // Reduce datablock b in [0, 8) to max_{j < 32} |normalized_{32g+j}| at lane g = h_idx / 32 + b
        vector_uint16_t abs_even, abs_odd, pair_abs_max, pair_abs_max_broadcast;
        asc_and(abs_even, normalized_u16[0], abs_bits_mask, mask_b16);
        asc_and(abs_odd, normalized_u16[1], abs_bits_mask, mask_b16);
        asc_max(pair_abs_max, abs_even, abs_odd, mask_b16);
        asc_reduce_max_datablock(pair_abs_max, pair_abs_max, mask_b16);
        asc_gather(pair_abs_max_broadcast, pair_abs_max, quant_block_idx_in_pair);
        vector_bool h_pair_mask_b16;
        asc_eq_scalar(h_pair_mask_b16, h_pair_idx, uint16_t(h_idx / (2 * kVectorLenB16)), mask_b16);
        asc_select(quant_abs_max, pair_abs_max_broadcast, quant_abs_max, h_pair_mask_b16);
    }

    // Derive UE8M0 exponent E_g = ceil(log2(max_g / 448)) + 127 and inverse scale 2^(127 - E_g)
    vector_uint16_t scale_exponent = quant_abs_max;
    vector_bfloat16_t inverse_scale_table;
    math::get_ue8m0_sf_exp(scale_exponent);
    math::get_ue8m0_sf_inv(inverse_scale_table, scale_exponent);

    // Pack adjacent group exponents into uint16: packed_sf[p] = E_{2p} | (E_{2p+1} << 8)
    vector_uint8_t packed_sf;
    asc_pack_to_low(packed_sf, scale_exponent);
    vector_int16_t sf_idx;
    asc_arange(sf_idx, int16_t(0));
    asc_add_scalar(sf_idx, sf_idx, int16_t(sf_offset), mask_b16);
    uint32_t num_sf_pairs = BLOCK_H / MX_SF_DIVISOR;
    const auto sf_pair_mask_b16 = asc_update_mask_b16(num_sf_pairs);
    asc_scatter(output_sf, reinterpret_cast<vector_uint16_t&>(packed_sf), reinterpret_cast<vector_uint16_t&>(sf_idx), sf_pair_mask_b16);

    // Map lane l to its MX32 group: g = h_idx / 32 + l / 16
    vector_uint16_t inverse_scale_base_idx;
    asc_shiftright_scalar(inverse_scale_base_idx, lane_idx, uint16_t(__builtin_ctz(kQuantBlockH / 2)), mask_b16);

    // Quantize out = fp8_e4m3(bf16(normalized * 2^(127 - E_g))) and pack 4-way (4m..4m+3) into uint32 bytes
    #pragma unroll
    for (uint32_t h_idx = 0; h_idx < BLOCK_H; h_idx += 2 * kVectorLenB16) {
        auto& normalized = normalized_bf16[h_idx / (2 * kVectorLenB16)];
        vector_bfloat16_t inverse_scale, scaled_even, scaled_odd;
        vector_uint16_t inverse_scale_idx;
        asc_add_scalar(inverse_scale_idx, inverse_scale_base_idx, uint16_t(h_idx / kQuantBlockH), mask_b16);
        asc_gather(inverse_scale, inverse_scale_table, inverse_scale_idx);
        vector_float y[4];
        asc_mul(scaled_even, normalized[0], inverse_scale, mask_b16);
        asc_mul(scaled_odd, normalized[1], inverse_scale, mask_b16);
        asc_bfloat162float(y[0], scaled_even, mask_b16);
        asc_bfloat162float(y[1], scaled_odd, mask_b16);
        asc_bfloat162float_v2(y[2], scaled_even, mask_b16);
        asc_bfloat162float_v2(y[3], scaled_odd, mask_b16);
        vector_fp8_e4m3fn_t fp8[4];
        auto& fp8_u8 = reinterpret_cast<vector_uint8_t(&)[4]>(fp8);
        vector_uint8_t packed;
        asc_float2e4m3_rn_sat(fp8[0], y[0], mask_b8);
        asc_float2e4m3_rn_sat_v2(fp8[1], y[1], mask_b8);
        asc_float2e4m3_rn_sat_v3(fp8[2], y[2], mask_b8);
        asc_float2e4m3_rn_sat_v4(fp8[3], y[3], mask_b8);
        asc_or(packed, fp8_u8[0], fp8_u8[1], mask_b8);
        asc_or(packed, packed, fp8_u8[2], mask_b8);
        asc_or(packed, packed, fp8_u8[3], mask_b8);
        if constexpr (BLOCK_H != kKVLatentDim)
            asc_storealign(reinterpret_cast<__ubuf__ uint8_t*>(output + h_idx * pitch_rows), packed, pitch_rows, 0, mask_b8);
        else
            asc_storealign(reinterpret_cast<__ubuf__ uint8_t*>(output + h_idx), packed, mask_b8);
    }
}

template <uint32_t kHidden>
inline constexpr float kReciprocalHi = float(1.0 / kHidden);
template <uint32_t kHidden>
inline constexpr float kReciprocalLo = float(1.0 / kHidden - double(kReciprocalHi<kHidden>));

// Reduce one BF16 row to its FP32 square sum
template <uint32_t kHidden>
__simd_callee__ inline vector_float square_sum(__ubuf__ bfloat16_t* input) {
    constexpr uint32_t kVectorLenB16 = sizeof(vector_bfloat16_t) / sizeof(bfloat16_t);
    const auto mask = asc_create_mask_b32(PAT_ALL);
    const auto mask_b16 = asc_create_mask_b16(PAT_ALL);

    // Accumulate four FP32 partial square sums across the row
    vector_float sum0, sum1, sum2, sum3;
    asc_duplicate_scalar(sum0, 0.0f, mask);
    asc_duplicate_scalar(sum1, 0.0f, mask);
    asc_duplicate_scalar(sum2, 0.0f, mask);
    asc_duplicate_scalar(sum3, 0.0f, mask);
    for (uint32_t col_idx = 0; col_idx < kHidden; col_idx += 2 * kVectorLenB16) {
        vector_bfloat16_t input0, input1;
        vector_float value0, value1, value2, value3;
        asc_loadalign(input0, input + col_idx);
        asc_loadalign(input1, input + col_idx + kVectorLenB16);
        asc_bfloat162float(value0, input0, mask_b16);
        asc_bfloat162float_v2(value1, input0, mask_b16);
        asc_bfloat162float(value2, input1, mask_b16);
        asc_bfloat162float_v2(value3, input1, mask_b16);
        asc_mula(sum0, value0, value0, mask);
        asc_mula(sum1, value1, value1, mask);
        asc_mula(sum2, value2, value2, mask);
        asc_mula(sum3, value3, value3, mask);
    }

    // Reduce the four accumulators to a single scalar sum
    asc_add(sum0, sum0, sum1, mask);
    asc_add(sum0, sum0, sum2, mask);
    asc_add(sum0, sum0, sum3, mask);
    vector_float sum;
    asc_reduce_sum(sum, sum0, mask);
    return sum;
}

// Compute rstd = 1 / sqrt(sum / kHidden + eps) in double-FP32 (value + error) precision
template <uint32_t kHidden>
__simd_callee__ inline vector_float rstd_from_sum(vector_float sum, float eps_hi, float eps_lo) {
    const auto mask = asc_create_mask_b32(PAT_ALL);

    // TwoSum on product = rn(sum * R_hi) and eps_hi: value + error = product + eps_hi
    vector_float product, value, virtual_eps, error, temporary, reciprocal;
    asc_mul_scalar(product, sum, kReciprocalHi<kHidden>, mask);
    asc_add_scalar(value, product, eps_hi, mask);
    asc_sub(virtual_eps, value, product, mask);
    asc_sub(temporary, value, virtual_eps, mask);
    asc_sub(error, product, temporary, mask);
    asc_mul_scalar(temporary, virtual_eps, -1.0f, mask);
    asc_add_scalar(temporary, temporary, eps_hi, mask);
    asc_add(error, error, temporary, mask);

    // Add low-order terms: error += fma(sum, R_hi, -product) + sum * R_lo + eps_lo
    asc_mul_scalar(temporary, product, -1.0f, mask);
    asc_duplicate_scalar(reciprocal, kReciprocalHi<kHidden>, mask);
    asc_mula(temporary, sum, reciprocal, mask);
    asc_add(error, temporary, error, mask);
    asc_duplicate_scalar(reciprocal, kReciprocalLo<kHidden>, mask);
    asc_mula(error, sum, reciprocal, mask);
    asc_add_scalar(error, error, eps_lo, mask);

    // Compensated Newton step from y0 = 1 / sqrt(value) with y0^2 = squared + square_error:
    //   rstd = y0 + 0.5 * y0 * (1 - (value + error) * (squared + square_error))
    vector_float estimate, one, squared, square_error, residual, negative_value, negative_error;
    asc_duplicate_scalar(one, 1.0f, mask);
    asc_sqrt(estimate, value, mask);
    asc_div(estimate, one, estimate, mask);
    asc_mul(squared, estimate, estimate, mask);
    asc_mul_scalar(square_error, squared, -1.0f, mask);
    asc_mula(square_error, estimate, estimate, mask);
    residual = one;
    asc_mul_scalar(negative_value, value, -1.0f, mask);
    asc_mul_scalar(negative_error, error, -1.0f, mask);
    asc_mula(residual, negative_value, squared, mask);
    asc_mula(residual, negative_value, square_error, mask);
    asc_mula(residual, negative_error, squared, mask);
    asc_mula(residual, negative_error, square_error, mask);
    asc_mul_scalar(temporary, estimate, 0.5f, mask);
    asc_mula(estimate, temporary, residual, mask);
    return estimate;
}

// Normalize and quantize Q/KV rows, supporting sliced Q K-block handoff
template <bool kIsQ, uint32_t H_BEGIN = 0, uint32_t BLOCK_H = TransformLayout<kIsQ>::kLatentDim - H_BEGIN>
__simd_vf__ inline void vf_transform(uint16_t num_rows, float eps_hi, float eps_lo) {
    using Layout = TransformLayout<kIsQ>;
    auto input = reinterpret_cast<__ubuf__ bfloat16_t*>(Layout::kInput.addr);
    auto weight = reinterpret_cast<__ubuf__ bfloat16_t*>(Layout::kNormWeight.addr);
    auto rms_scale = reinterpret_cast<__ubuf__ float*>(Layout::kRMSScale.addr);
    auto output = reinterpret_cast<__ubuf__ float8_e4m3_t*>(Layout::kOutput.addr);
    constexpr uint32_t kVectorLenB32 = sizeof(vector_float) / sizeof(float);

    // Batch square-sum reductions across rows on the initial pass
    if constexpr (H_BEGIN == 0) {
        const auto mask = asc_create_mask_b32(PAT_ALL);
        uint32_t num_lanes = 1;
        const auto one_lane = asc_update_mask_b32(num_lanes);
        for (uint16_t row_idx = 0; row_idx < num_rows; ++ row_idx) {
            const auto sum = square_sum<Layout::kLatentDim>(input + row_idx * Layout::kLatentDim);
            vector_uint32_t index;
            asc_duplicate_scalar(index, uint32_t(row_idx), mask);
            asc_scatter(rms_scale, sum, index, one_lane);
        }
        asc_mem_bar(VST_VLD);
        vector_float sums;
        asc_loadalign(sums, rms_scale);
        auto scales = rstd_from_sum<Layout::kLatentDim>(sums, eps_hi, eps_lo);
        if constexpr (kIsQ)
            asc_mul_scalar(scales, scales, 2.0f, mask);
        vector_int32_t lane;
        vector_uint32_t index;
        asc_arange(lane, int32_t(0));
        asc_mul_scalar(index, reinterpret_cast<vector_uint32_t&>(lane), uint32_t(kVectorLenB32), mask);
        num_lanes = num_rows;
        asc_scatter(rms_scale, scales, index, asc_update_mask_b32(num_lanes));
        asc_mem_bar(VST_VLD);
    }

    // Normalize and quantize each row; KV applies RoPE before quantization
    const uint16_t pitch_rows = num_rows | 1;
    for (uint16_t row_idx = 0; row_idx < num_rows; ++ row_idx) {
        auto row_input = input + row_idx * Layout::kLatentDim + H_BEGIN;
        auto row_scale = rms_scale + row_idx * kVectorLenB32;
        if constexpr (kIsQ) {
            auto sf = reinterpret_cast<__ubuf__ uint16_t*>(Layout::kSF.addr);
            constexpr uint32_t kSFBase = Layout::kNumRows * (H_BEGIN / MX_SF_DIVISOR);
            norm_quant_row<BLOCK_H>(
                row_input, row_scale, weight + H_BEGIN, output + H_BEGIN * pitch_rows + row_idx * kDataBlockBytes,
                sf, kSFBase + row_idx * (BLOCK_H / MX_SF_DIVISOR), nullptr, pitch_rows);
        } else {
            auto cos_sin = reinterpret_cast<__ubuf__ float*>(Layout::kCosSin.addr);
            auto row_output = output + row_idx * Layout::kOutputStride;
            auto row_sf = reinterpret_cast<__ubuf__ uint16_t*>(row_output + kKVLatentDim);
            norm_quant_row<kKVLatentDim>(row_input, row_scale, weight, row_output, row_sf, 0, cos_sin + row_idx * kRopeDim);
        }
    }
}

// Repack ND tiles into padded NZ columns without writing the padded row
template <uint32_t kNumRows, uint32_t kCols>
__simd_vf__ inline void vf_nd_to_nz(__ubuf__ uint8_t* src, __ubuf__ uint8_t* dst) {
    constexpr uint32_t kPitchRows = kNumRows + 1;
    const auto mask = asc_create_mask_b8(PAT_ALL);

    // Transpose 32-byte row segments into padded NZ columns
    for (uint32_t row_idx = 0; row_idx < kNumRows; ++ row_idx) {
        for (uint32_t col_idx = 0; col_idx < kCols; col_idx += asc_get_vf_len()) {
            vector_uint8_t values;
            asc_loadalign(values, src + row_idx * kCols + col_idx);
            asc_storealign(dst + col_idx * kPitchRows + row_idx * kDataBlockBytes, values, kPitchRows, 0, mask);
        }
    }
}

// Stage the first projection's weight tiles before Q/KV transformation
template <uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t kNumL1Stages, bool kOneTask, bool kFullWorkers, asc_load_l2_cache_mode kL2CtrlB>
__aicore__ inline void stage_qkv_weight(
    __gm__ float8_e4m3_t* weights, uint32_t shape_m, uint32_t core_idx, uint32_t workers, uint32_t subblock_idx
) {
    constexpr uint32_t SHAPE_N = kQKVDim, SHAPE_K = kHidden, BLOCK_K = 256;
    constexpr uint32_t FRAC_K = get_frac_k<uint8_t>();
    constexpr uint32_t kNumRawStages = 2, kHalfN = BLOCK_N / 2, kNumKBlocks = SHAPE_K / BLOCK_K;
    constexpr uint32_t kNumMaxNZStages = UBSizeBytes / ((2 * kHalfN + 1) * BLOCK_K);
    constexpr uint32_t kNumNZStages = kNumMaxNZStages < 8 ? kNumMaxNZStages : 8;
    constexpr ub_ptr<uint8_t> ub_raw(kHalfN, BLOCK_K);
    constexpr ub_ptr<uint8_t> ub_nz(BLOCK_K / FRAC_K, (kHalfN + 1) * FRAC_K, ub_raw.offset(kNumRawStages));
    constexpr l1_ptr<uint8_t> l1(BLOCK_N, BLOCK_K, BLOCK_M * BLOCK_K * kNumL1Stages);
    static_assert(ub_nz.offset(kNumNZStages) <= UBSizeBytes);

    // Split the weight tile into two equal row halves across the subblocks
    uint32_t m_block_idx = 0, n_block_idx = 0;
    Scheduler<BLOCK_M, BLOCK_N, kFullWorkers ? kNumAICores : 0> scheduler(core_idx, shape_m, SHAPE_N, workers);
    const uint32_t num_tasks = kOneTask ? uint32_t(scheduler.get_next_block(m_block_idx, n_block_idx)) :
                              ceil_div(scheduler.num_blocks > core_idx ? scheduler.num_blocks - core_idx : 0, scheduler.workers);
    const uint32_t num_blocks = num_tasks * kNumKBlocks;
    uint32_t n_idx = n_block_idx * BLOCK_N + subblock_idx * kHalfN;
    notify<PIPE_MTE3, PIPE_V, kNumNZStages>(kNZEmpty);
    const auto k_block_idx = [&](uint32_t step_idx) __aicore__ { return kOneTask ? step_idx : step_idx % kNumKBlocks; };
    const auto load = [&](uint32_t step_idx) __aicore__ {
        if constexpr (not kOneTask) {
            if (step_idx % kNumKBlocks == 0) {
                scheduler.get_next_block(m_block_idx, n_block_idx);
                n_idx = n_block_idx * BLOCK_N + subblock_idx * kHalfN;
            }
        }
#if defined(__DAV_VEC__)
        load_ub_rows<kHalfN, BLOCK_K, kL2CtrlB>(
            ub_raw[step_idx % kNumRawStages].addr, reinterpret_cast<__gm__ uint8_t*>(weights) + n_idx * SHAPE_K + k_block_idx(step_idx) * BLOCK_K, kHalfN, SHAPE_K);
#endif
        notify<PIPE_MTE2, PIPE_V>(kRawFull, step_idx % kNumRawStages);
    };

    // Issue initial weight loads
    for (uint32_t step_idx = 0; step_idx < min(num_blocks, kNumRawStages); ++ step_idx)
        load(step_idx);

    // Refill raw input independently of the returned L1 credit
    for (uint32_t step_idx = 0; step_idx < num_blocks; ++ step_idx) {
        const uint32_t raw_stage_idx = step_idx % kNumRawStages, nz_stage_idx = step_idx % kNumNZStages, l1_stage_idx = k_block_idx(step_idx) % kNumL1Stages;
        wait<PIPE_MTE2, PIPE_V>(kRawFull, raw_stage_idx);
        wait<PIPE_MTE3, PIPE_V>(kNZEmpty, nz_stage_idx);
        vf_nd_to_nz<kHalfN, BLOCK_K>(ub_raw[raw_stage_idx].ptr(), ub_nz[nz_stage_idx].ptr());
        notify<PIPE_V, PIPE_MTE2>(kRawEmpty, raw_stage_idx);
        notify<PIPE_V, PIPE_MTE3>(kNZFull, nz_stage_idx);
        if (step_idx + kNumRawStages < num_blocks) {
            wait<PIPE_V, PIPE_MTE2>(kRawEmpty, raw_stage_idx);
            load(step_idx + kNumRawStages);
        }
        wait<PIPE_V, PIPE_MTE3>(kNZFull, nz_stage_idx);
        wait_intra_block(PIPE_MTE3, subblock_idx, kWeightFreeEventBase + l1_stage_idx);
#if defined(__DAV_VEC__)
        insert_weight_half<BLOCK_N, kHalfN, BLOCK_K>(l1[l1_stage_idx].addr, ub_nz[nz_stage_idx].addr, subblock_idx);
#endif
        set_intra_block(PIPE_MTE3, subblock_idx, kWeightReadyEventBase + l1_stage_idx);
        notify<PIPE_MTE3, PIPE_V>(kNZEmpty, nz_stage_idx);
    }

    // Drain UB rings and returned L1 credits
    for (uint32_t step_idx = 0; step_idx < min(num_blocks, kNumRawStages); ++ step_idx)
        wait<PIPE_V, PIPE_MTE2>(kRawEmpty, step_idx);
    wait<PIPE_MTE3, PIPE_V, kNumNZStages>(kNZEmpty);
    wait_intra_blocks<PIPE_MTE3, kNumL1Stages, kWeightFreeEventBase>(subblock_idx);
    set_intra_block(PIPE_MTE3, subblock_idx, kWeightDrainEvent);
    notify<PIPE_MTE3, PIPE_MTE2>(kStoresDone);
    wait<PIPE_MTE3, PIPE_MTE2>(kStoresDone);
}

// Reserve weight rings with the prefetched raw slot right above the Q transform
template <uint32_t BLOCK_N>
struct QWeightLayout {
    static constexpr uint32_t BLOCK_K = 256, FRAC_K = get_frac_k<uint8_t>();
    static constexpr uint32_t kHalfN = BLOCK_N / 2, kNumRawStages = 2;
    static constexpr uint32_t kRawSizeBytes = kHalfN * BLOCK_K, kNZSizeBytes = (kHalfN + 1) * BLOCK_K;
    static constexpr uint32_t kTransformEnd = TransformLayout<true>::kEnd;
    static constexpr uint32_t kRawBase = aligned(kTransformEnd, 256u) - kRawSizeBytes;

    static constexpr ub_ptr<uint8_t> kRaw{kHalfN, BLOCK_K, kRawBase};
    static constexpr ub_ptr<uint8_t> kNZ{BLOCK_K / FRAC_K, (kHalfN + 1) * FRAC_K, kRaw.offset(kNumRawStages)};
    static constexpr uint32_t kNumNZStages = (UBSizeBytes - kRaw.offset(kNumRawStages)) / kNZSizeBytes;
    static constexpr uint32_t kEnd = kNZ.offset(kNumNZStages);
};

// Prestage the first Q weight block into L1 before QKV arrives
template <uint32_t BLOCK_M, uint32_t BLOCK_N, asc_load_l2_cache_mode kL2CtrlB>
__aicore__ inline void prestage_q_weight(__gm__ float8_e4m3_t* weights, uint32_t core_idx, uint32_t subblock_idx) {
    using Layout = QWeightLayout<BLOCK_N>;
    constexpr uint32_t BLOCK_K = Layout::BLOCK_K, kHalfN = Layout::kHalfN;
    static_assert(Layout::kRaw[1].addr >= Layout::kTransformEnd and Layout::kNumNZStages <= kTransformDone.base and Layout::kEnd <= UBSizeBytes);
    constexpr l1_ptr<uint8_t> l1(BLOCK_N, BLOCK_K, BLOCK_M * kQLoraDim);
    const uint32_t n_idx = core_idx * BLOCK_N + subblock_idx * kHalfN;
#if defined(__DAV_VEC__)
    load_ub_rows<kHalfN, BLOCK_K, kL2CtrlB>(
        Layout::kRaw[1].addr, reinterpret_cast<__gm__ uint8_t*>(weights) + n_idx * kQLoraDim, kHalfN, kQLoraDim);
#endif
    notify<PIPE_MTE2, PIPE_V>(kRawFull, 1);
    wait<PIPE_MTE2, PIPE_V>(kRawFull, 1);
    vf_nd_to_nz<kHalfN, BLOCK_K>(Layout::kRaw[1].ptr(), Layout::kNZ[0].ptr());
    notify<PIPE_V, PIPE_MTE2>(kRawEmpty, 1);
    notify<PIPE_V, PIPE_MTE3>(kNZFull, 0);
    wait<PIPE_V, PIPE_MTE3>(kNZFull, 0);
#if defined(__DAV_VEC__)
    insert_weight_half<BLOCK_N, kHalfN, BLOCK_K>(l1[0].addr, Layout::kNZ[0].addr, subblock_idx);
#endif
    set_intra_block(PIPE_MTE3, subblock_idx, kWeightReadyEventBase);
    notify<PIPE_MTE3, PIPE_V>(kNZEmpty, 0);
    wait<PIPE_MTE3, PIPE_V>(kNZEmpty, 0);
    wait<PIPE_V, PIPE_MTE2>(kRawEmpty, 1);
}

// Prefetch the second Q weight block without touching active transform buffers
template <uint32_t BLOCK_N, asc_load_l2_cache_mode kL2CtrlB>
__aicore__ inline void prefetch_q_weight(__gm__ float8_e4m3_t* weights, uint32_t core_idx, uint32_t subblock_idx) {
    using Layout = QWeightLayout<BLOCK_N>;
    constexpr uint32_t kHalfN = Layout::kHalfN;
    const uint32_t n_idx = core_idx * BLOCK_N + subblock_idx * Layout::kHalfN;
#if defined(__DAV_VEC__)
    load_ub_rows<kHalfN, Layout::BLOCK_K, kL2CtrlB>(
        Layout::kRaw[1].addr, reinterpret_cast<__gm__ uint8_t*>(weights) + n_idx * kQLoraDim + Layout::BLOCK_K, Layout::kHalfN, kQLoraDim);
#endif
    notify<PIPE_MTE2, PIPE_V>(kRawFull, 1);
}

// Stage ND Q weights through UB into both halves of each L1 tile
template <uint32_t SHAPE_N, uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t kNumL1Stages, bool kSingleMBlock, bool kFullWorkers, asc_load_l2_cache_mode kL2CtrlB>
__aicore__ inline void stage_q_weight(
    __gm__ float8_e4m3_t* weights, uint32_t shape_m, uint32_t core_idx, uint32_t workers, uint32_t subblock_idx
) {
    using Layout = QWeightLayout<BLOCK_N>;
    constexpr uint32_t BLOCK_K = Layout::BLOCK_K;
    constexpr uint32_t kHalfN = Layout::kHalfN, kNumKBlocks = kQLoraDim / BLOCK_K;
    constexpr uint32_t kNumRawStages = Layout::kNumRawStages, kNumNZStages = Layout::kNumNZStages;
    constexpr uint32_t kNumNWaves = ceil_div(SHAPE_N, kNumAICores * BLOCK_N);
    constexpr uint32_t kTailHalfN = kFullWorkers ? SHAPE_N % (kNumAICores * BLOCK_N) / (2 * kNumAICores) : 0;
    static_assert(kFullWorkers || SHAPE_N % BLOCK_N == 0);
    constexpr bool kHasTailWave = kTailHalfN != 0;
    static_assert(not kHasTailWave or kSingleMBlock);
    constexpr auto ub_raw = Layout::kRaw, ub_nz = Layout::kNZ;
    constexpr l1_ptr<uint8_t> l1(BLOCK_N, BLOCK_K, BLOCK_M * kQLoraDim);
    const uint32_t waves = kFullWorkers ? kNumNWaves : ceil_div(SHAPE_N / BLOCK_N - core_idx, workers);
    const uint32_t num_blocks = (kSingleMBlock ? 1 : ceil_div(shape_m, BLOCK_M)) * waves * kNumKBlocks;

    const auto get_half_n = [&](uint32_t step_idx) __aicore__ {
        return kHasTailWave and step_idx >= (waves - 1) * kNumKBlocks ? kTailHalfN : kHalfN;
    };
    const auto load = [&](uint32_t step_idx) __aicore__ {
        const uint32_t raw_stage_idx = step_idx % kNumRawStages, half_n = get_half_n(step_idx);
        const uint32_t wave_idx = kSingleMBlock ? step_idx / kNumKBlocks : step_idx / kNumKBlocks % waves;
        const uint32_t n_idx = wave_idx * workers * BLOCK_N + (2 * core_idx + subblock_idx) * half_n;
#if defined(__DAV_VEC__)
        load_ub_rows<kHalfN, BLOCK_K, kL2CtrlB>(
            ub_raw[raw_stage_idx].addr, reinterpret_cast<__gm__ uint8_t*>(weights) + n_idx * kQLoraDim + step_idx % kNumKBlocks * BLOCK_K, half_n, kQLoraDim);
#endif
        notify<PIPE_MTE2, PIPE_V>(kRawFull, raw_stage_idx);
    };

    // Fill the raw ring while retaining the prefetched second block
    notify<PIPE_MTE3, PIPE_V, kNumNZStages>(kNZEmpty);
    load(2);

    // Repack weights and refill raw slots independently of L1 credits
    for (uint32_t step_idx = 1; step_idx < num_blocks; ++ step_idx) {
        const uint32_t raw_stage_idx = step_idx % kNumRawStages, half_n = get_half_n(step_idx);
        const uint32_t nz_stage_idx = step_idx % kNumNZStages, l1_stage_idx = step_idx % kNumL1Stages;
        wait<PIPE_MTE2, PIPE_V>(kRawFull, raw_stage_idx);
        wait<PIPE_MTE3, PIPE_V>(kNZEmpty, nz_stage_idx);
        if (not kHasTailWave or half_n == kHalfN)
            vf_nd_to_nz<kHalfN, BLOCK_K>(ub_raw[raw_stage_idx].ptr(), ub_nz[nz_stage_idx].ptr());
        else
            vf_nd_to_nz<kTailHalfN, BLOCK_K>(ub_raw[raw_stage_idx].ptr(), ub_nz[nz_stage_idx].ptr());
        notify<PIPE_V, PIPE_MTE2>(kRawEmpty, raw_stage_idx);
        notify<PIPE_V, PIPE_MTE3>(kNZFull, nz_stage_idx);
        if (step_idx + kNumRawStages < num_blocks) {
            wait<PIPE_V, PIPE_MTE2>(kRawEmpty, raw_stage_idx);
            load(step_idx + kNumRawStages);
        }
        wait<PIPE_V, PIPE_MTE3>(kNZFull, nz_stage_idx);
        wait_intra_block(PIPE_MTE3, subblock_idx, kWeightFreeEventBase + l1_stage_idx);
#if defined(__DAV_VEC__)
        if (not kHasTailWave or half_n == kHalfN)
            insert_weight_half<BLOCK_N, kHalfN, BLOCK_K>(l1[l1_stage_idx].addr, ub_nz[nz_stage_idx].addr, subblock_idx);
        else if constexpr (kHasTailWave)
            insert_weight_half<BLOCK_N, kTailHalfN, BLOCK_K>(l1[l1_stage_idx].addr, ub_nz[nz_stage_idx].addr, subblock_idx);
#endif
        set_intra_block(PIPE_MTE3, subblock_idx, kWeightReadyEventBase + l1_stage_idx);
        notify<PIPE_MTE3, PIPE_V>(kNZEmpty, nz_stage_idx);
    }

    // Drain UB rings and returned L1 credits
    wait<PIPE_V, PIPE_MTE2, kNumRawStages>(kRawEmpty);
    wait<PIPE_MTE3, PIPE_V, kNumNZStages>(kNZEmpty);
    wait_intra_blocks<PIPE_MTE3, kNumL1Stages, kWeightFreeEventBase>(subblock_idx);
    set_intra_block(PIPE_MTE3, subblock_idx, kWeightDrainEvent);
}

#if defined(__DAV_CUBE__)
template<uint32_t TileM, uint32_t TileN, uint32_t TileK>
__aicore__ inline void pto_mad(
    uintptr_t out, uintptr_t left, uintptr_t right,
    uint32_t m, uint32_t n, bool final, bool initialize
) {
    constexpr uint32_t ScaleK = TileK / 32;
    pto::TileLeft<float8_e4m3_t, TileM, TileK, -1, TileK> a(m);
    pto::TileRight<float8_e4m3_t, TileK, TileN, TileK, -1> b(n);
    pto::TileLeftScale<float8_e8m0_t, TileM, ScaleK, -1, ScaleK> sa(m);
    pto::TileRightScale<float8_e8m0_t, ScaleK, TileN, ScaleK, -1> sb(n);
    pto::TileAcc<float, TileM, TileN, -1, -1> c(m, n);
    pto::TASSIGN(a, left);
    pto::TASSIGN(b, right);
    pto::TASSIGN(sa, pto::GetScaleAddr(a.data()));
    pto::TASSIGN(sb, pto::GetScaleAddr(b.data()));
    pto::TASSIGN(c, out);
    if (initialize) {
        pto::TMATMUL_MX<pto::AccPhase::Partial>(c, a, sa, b, sb);
    } else if (final) {
        pto::TMATMUL_MX<pto::AccPhase::Final>(c, c, a, sa, b, sb);
    } else {
        pto::TMATMUL_MX<pto::AccPhase::Partial>(c, c, a, sa, b, sb);
    }
}
#endif

// Project X into the Q and KV latent representations
template <uint32_t kTileM, bool kSingleMBlock, bool kFullWorkers>
__aicore__ __forceinline__ void qkv_projection(
    __gm__ float8_e4m3_t* x, __gm__ float8_e4m3_t* wa,
    __gm__ int16_t* x_sf, __gm__ int16_t* wa_sf,
    __gm__ bfloat16_t* qkv, uint32_t shape_m, uint32_t x_sf_stride, uint32_t core_idx, uint32_t workers, uint32_t subblock_idx
) {
    const gm_ptr<float8_e4m3_t, Major::K> gm_a(kHidden, reinterpret_cast<uintptr_t>(x));
    const gm_ptr<float8_e4m3_t, Major::K> gm_b(kHidden, reinterpret_cast<uintptr_t>(wa));
    const gm_ptr<bfloat16_t, Major::K> gm_d(kQKVDim, reinterpret_cast<uintptr_t>(qkv));
    constexpr uint32_t BLOCK_M = kTileM <= 128 ? kTileM : aligned(kTileM / 2, 16u);
    constexpr uint32_t BLOCK_N = kTileM <= 128 ? 64 : 112, BLOCK_K = 256;
    constexpr uint32_t SHAPE_N = kQKVDim, SHAPE_K = kHidden, kNumKBlocks = SHAPE_K / BLOCK_K;
    constexpr uint32_t kNumL0Stages = 2, kNumL1SFStages = 2;
    constexpr uint32_t kNumL1Stages = 4, kSFPairsPerKBlock = BLOCK_K / MX_SF_DIVISOR;
    constexpr uint32_t kChunkSFK = kNumL1Stages * kSFPairsPerKBlock;
    static_assert(kNumKBlocks % kNumL1Stages == 0);
    constexpr bool kOneTask = kSingleMBlock && kFullWorkers;
    constexpr auto kL2CtrlA = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    constexpr auto kL2CtrlB = kSingleMBlock ? asc_load_l2_cache_mode::NOTALLOC_KEEP : asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    constexpr auto kL2CtrlStoreCd = pto::TStoreL2Hint::NormalFirstVictim;
    const gm_ptr<int16_t, Major::MN> gm_sfa(x_sf_stride, reinterpret_cast<uintptr_t>(x_sf));
    const gm_ptr<int16_t, Major::MN> gm_sfb(SHAPE_N, reinterpret_cast<uintptr_t>(wa_sf));

    // Partition L1 and L0 buffers for data, scales and accumulators
    constexpr l1_ptr<float8_e4m3_t> l1a(BLOCK_M, BLOCK_K, 0);
    constexpr l1_ptr<float8_e4m3_t> l1b(BLOCK_N, BLOCK_K, l1a.offset(kNumL1Stages));
    constexpr l1_ptr<int16_t> l1_sfa(BLOCK_M, kChunkSFK, l1b.offset(kNumL1Stages));
    constexpr l1_ptr<int16_t> l1_sfb(BLOCK_N, kChunkSFK, l1_sfa.offset(kNumL1SFStages));
    constexpr l0a_ptr<float8_e4m3_t> l0a(BLOCK_M, BLOCK_K);
    constexpr l0b_ptr<float8_e4m3_t> l0b(BLOCK_N, BLOCK_K);
    constexpr l0c_ptr<float> l0c(BLOCK_M, BLOCK_N);
    static_assert(l1_sfb.offset(kNumL1SFStages) <= L1SizeBytes, "L1 overflow");
    static_assert(l0a.offset(kNumL0Stages) <= L0ASizeBytes and l0b.offset(kNumL0Stages) <= L0BSizeBytes and l0c.offset(1) <= L0CSizeBytes);


    if ASCEND_IS_AIC {
        asc_set_mmad_direction_n();

        static_assert(kNumL1Stages + kNumL1SFStages <= kNumPipeEvents);
        constexpr PipeEvent<PIPE_MTE2, PIPE_MTE1> kL1Full{0}, kSFFull{kNumL1Stages};
        constexpr PipeEvent<PIPE_MTE1, PIPE_MTE2> kL1Empty{0}, kSFEmpty{kNumL1Stages};
        constexpr PipeEvent<PIPE_MTE1, PIPE_M> kL0Full{0};
        constexpr PipeEvent<PIPE_M, PIPE_MTE1> kL0Empty{0};
        notify<PIPE_M, PIPE_MTE1, kNumL0Stages>(kL0Empty);
        notify<PIPE_MTE1, PIPE_MTE2, kNumL1Stages>(kL1Empty);
        notify<PIPE_MTE1, PIPE_MTE2, kNumL1SFStages>(kSFEmpty);

        set_intra_blocks<PIPE_MTE1, kNumL1Stages, kWeightFreeEventBase>(0);
        set_intra_blocks<PIPE_MTE1, kNumL1Stages, kWeightFreeEventBase>(1);

        Scheduler<BLOCK_M, BLOCK_N, kFullWorkers ? kNumAICores : 0> scheduler(core_idx, shape_m, SHAPE_N, workers);
        uint32_t m_block_idx, n_block_idx, sf_stage_idx = 0, l0_stage_idx = 0;

        for (bool has_task = scheduler.get_next_block(m_block_idx, n_block_idx); has_task;
             has_task = not kOneTask and scheduler.get_next_block(m_block_idx, n_block_idx)) {
            const uint32_t m_idx = scheduler.get_global_m_idx(m_block_idx);
            const uint32_t n_idx = scheduler.get_global_n_idx(n_block_idx);
            const auto a = gm_a.index(m_idx, 0);
            const auto sfa = gm_sfa.index(m_idx, 0);
            const auto sfb = gm_sfb.index(n_idx, 0);
            const uint32_t actual_m = scheduler.get_actual_m(m_block_idx);
            const auto l0c_tile = l0c[0].addr;
            for (uint32_t k_block_idx = 0; k_block_idx < kNumKBlocks; ++ k_block_idx, l0_stage_idx = (l0_stage_idx + 1) % kNumL0Stages) {
                const uint32_t k_idx = k_block_idx * BLOCK_K, l1_stage_idx = k_block_idx % kNumL1Stages;
                const auto sf_pair_idx = uint16_t(l1_stage_idx * kSFPairsPerKBlock);

                // Load data and 4-block scale chunks from GM to L1
                wait<PIPE_MTE1, PIPE_MTE2>(kL1Empty, l1_stage_idx);
#if defined(__DAV_CUBE__)
                load_activation<BLOCK_M, BLOCK_K, pto::Layout::ND>(
                    l1a[l1_stage_idx].addr, a.index(0, k_idx).ptr(), actual_m, a.stride_outer);
#endif
                notify<PIPE_MTE2, PIPE_MTE1>(kL1Full, l1_stage_idx);
                if (l1_stage_idx == 0) {
                    wait<PIPE_MTE1, PIPE_MTE2>(kSFEmpty, sf_stage_idx);
#if defined(__DAV_CUBE__)
                    load_mx_scales<BLOCK_M, kChunkSFK, kL2CtrlA>(
                        l1_sfa[sf_stage_idx].addr, sfa.index(0, k_block_idx * kSFPairsPerKBlock), actual_m, kChunkSFK);
#endif
#if defined(__DAV_CUBE__)
                    load_mx_scales<BLOCK_N, kChunkSFK, kL2CtrlB>(
                        l1_sfb[sf_stage_idx].addr, sfb.index(0, k_block_idx * kSFPairsPerKBlock), BLOCK_N, kChunkSFK);
#endif
                    notify<PIPE_MTE2, PIPE_MTE1>(kSFFull, sf_stage_idx);
                }

                wait_intra_block(PIPE_MTE1, 0, kWeightReadyEventBase + l1_stage_idx);
                wait_intra_block(PIPE_MTE1, 1, kWeightReadyEventBase + l1_stage_idx);
                wait<PIPE_MTE2, PIPE_MTE1>(kL1Full, l1_stage_idx);

                const auto l0a_tile = l0a[l0_stage_idx].addr;
                const auto l0b_tile = l0b[l0_stage_idx].addr;

                wait<PIPE_M, PIPE_MTE1>(kL0Empty, l0_stage_idx);
#if defined(__DAV_CUBE__)
                extract_operand<true, BLOCK_M, BLOCK_K, BLOCK_M, BLOCK_K>(
                    l0a_tile, l1a[l1_stage_idx].addr, actual_m, 0, 0);
                extract_operand<false, BLOCK_N, BLOCK_K, BLOCK_N, BLOCK_K>(
                    l0b_tile, l1b[l1_stage_idx].addr, BLOCK_N, 0, 0);
#endif
                if (l1_stage_idx == 0)
                    wait<PIPE_MTE2, PIPE_MTE1>(kSFFull, sf_stage_idx);
#if defined(__DAV_CUBE__)
                extract_scales<true, BLOCK_M, kChunkSFK, BLOCK_M, BLOCK_K>(
                    l0a_tile, l1_sfa[sf_stage_idx].addr, actual_m, 0, sf_pair_idx);
                extract_scales<false, BLOCK_N, kChunkSFK, BLOCK_N, BLOCK_K>(
                    l0b_tile, l1_sfb[sf_stage_idx].addr, BLOCK_N, 0, sf_pair_idx);
#endif
                notify<PIPE_MTE1, PIPE_M>(kL0Full, l0_stage_idx);

                wait<PIPE_MTE1, PIPE_M>(kL0Full, l0_stage_idx);
#if defined(__DAV_CUBE__)
                pto_mad<BLOCK_M, BLOCK_N, BLOCK_K>(
                    l0c_tile, l0a_tile, l0b_tile, actual_m, BLOCK_N,
                    k_block_idx == kNumKBlocks - 1, k_block_idx == 0);
#endif
                notify<PIPE_M, PIPE_MTE1>(kL0Empty, l0_stage_idx);

                // Store the final accumulated tile directly from L0C to GM
#if defined(__DAV_CUBE__)
                if (k_block_idx == kNumKBlocks - 1)
                    store_projection<BLOCK_M, BLOCK_N, kL2CtrlStoreCd>(
                        gm_d.index(m_idx, n_idx).ptr(), l0c_tile, actual_m, BLOCK_N, gm_d.stride_outer);
#endif

                // Release L1 data and completed scale chunks
                set_intra_block(PIPE_MTE1, 0, kWeightFreeEventBase + l1_stage_idx);
                set_intra_block(PIPE_MTE1, 1, kWeightFreeEventBase + l1_stage_idx);
                notify<PIPE_MTE1, PIPE_MTE2>(kL1Empty, l1_stage_idx);
                if (l1_stage_idx + 1 == kNumL1Stages) {
                    notify<PIPE_MTE1, PIPE_MTE2>(kSFEmpty, sf_stage_idx);
                    sf_stage_idx = (sf_stage_idx + 1) % kNumL1SFStages;
                }
            }
        }
        wait_intra_block(PIPE_MTE1, 0, kWeightDrainEvent);
        wait_intra_block(PIPE_MTE1, 1, kWeightDrainEvent);
        wait<PIPE_M, PIPE_MTE1, kNumL0Stages>(kL0Empty);
        wait<PIPE_MTE1, PIPE_MTE2, kNumL1Stages>(kL1Empty);
        wait<PIPE_MTE1, PIPE_MTE2, kNumL1SFStages>(kSFEmpty);

        // Publish QKV activations after every AIC finishes its stores
        asc_sync_inter_arrive(PIPE_FIX, 0);
        asc_sync_inter_wait(PIPE_FIX, 0);
        set_intra_block(PIPE_FIX, 0, kQKVReadyEvent);
        set_intra_block(PIPE_FIX, 1, kQKVReadyEvent);
    } else {
        stage_qkv_weight<BLOCK_M, BLOCK_N, kNumL1Stages, kOneTask, kFullWorkers, kL2CtrlB>(gm_b.ptr(), shape_m, core_idx, workers, subblock_idx);
    }
}

// Project the normalized and quantized Q latent representation
template <uint32_t SHAPE_N, uint32_t BLOCK_M, bool kSingleMBlock, bool kFullWorkers>
__aicore__ __forceinline__ void q_projection(
    __gm__ float8_e4m3_t* qa, __gm__ float8_e4m3_t* wb,
    __gm__ int16_t* qa_sf, __gm__ int16_t* wb_sf,
    __gm__ bfloat16_t* q, uint32_t shape_m,
    __gm__ bfloat16_t* qkv, __gm__ bfloat16_t* qw, __gm__ bfloat16_t* kw,
    __gm__ float* cos_sin, __gm__ int32_t* positions, __gm__ int32_t* slots, __gm__ uint8_t* cache,
    uint32_t num_slots, uint32_t cache_block_size, uint32_t cache_page_stride_bytes, float eps_hi, float eps_lo, uint32_t core_idx, uint32_t workers, uint32_t subblock_idx
) {
    static_assert(kSingleMBlock or BLOCK_M == 256);
    const gm_ptr<float8_e4m3_t, Major::K> gm_a(shape_m, reinterpret_cast<uintptr_t>(qa));
    const gm_ptr<float8_e4m3_t, Major::K> gm_b(kQLoraDim, reinterpret_cast<uintptr_t>(wb));
    const gm_ptr<bfloat16_t, Major::K> gm_d(SHAPE_N, reinterpret_cast<uintptr_t>(q));
    constexpr uint32_t BLOCK_N = BLOCK_M <= 128 ? 512 : (SHAPE_N == 32768 or kSingleMBlock ? 256 : 192);
    constexpr uint32_t kTailN = kFullWorkers ? SHAPE_N % (kNumAICores * BLOCK_N) / kNumAICores : 0;
    constexpr bool kHasTailWave = kTailN != 0;
    constexpr uint32_t BLOCK_K = 256, SHAPE_K = kQLoraDim, MAD_K = BLOCK_K / 2, kNumKBlocks = SHAPE_K / BLOCK_K;
    constexpr uint32_t MAD_M = BLOCK_N == 192 ? BLOCK_M / 2 : BLOCK_M;
    constexpr uint32_t MAD_N = BLOCK_N == 192 ? BLOCK_N : BLOCK_N / 2;
    constexpr uint32_t kNumL0Stages = 2, kNumL1SFStages = 2;
    constexpr uint32_t kNumSFAStages = kSingleMBlock ? 1 : kNumL1SFStages;
    constexpr uint32_t kShapeSFK = SHAPE_K / MX_SF_DIVISOR;

    // Fit resident A and B tiles in L1
    constexpr uint32_t kNumMaxL1Stages = (L1SizeBytes - BLOCK_M * SHAPE_K - (BLOCK_M * kNumSFAStages + BLOCK_N * kNumL1SFStages) * kShapeSFK * sizeof(int16_t)) / (BLOCK_N * BLOCK_K);
    constexpr uint32_t kNumL1Stages = kNumMaxL1Stages < 4 ? kNumMaxL1Stages : 4;
    constexpr auto kL2CtrlA = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    constexpr auto kL2CtrlB = kSingleMBlock ? asc_load_l2_cache_mode::NOTALLOC_KEEP : asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    constexpr auto kL2CtrlStoreCd = pto::TStoreL2Hint::NotAllocClean;

    constexpr uint32_t kBlockSFK = BLOCK_K / MX_SF_DIVISOR, kRemainingSFK = kShapeSFK - kBlockSFK;
    const gm_ptr<int16_t, Major::K> gm_sfa_first(kBlockSFK, reinterpret_cast<uintptr_t>(qa_sf));
    const gm_ptr<int16_t, Major::K> gm_sfa_remaining(kRemainingSFK, reinterpret_cast<uintptr_t>(qa_sf + uint64_t(shape_m) * kBlockSFK));
    const gm_ptr<int16_t, Major::MN> gm_sfb(SHAPE_N, reinterpret_cast<uintptr_t>(wb_sf));

    constexpr uint32_t kNumCDStages = ceil_div(BLOCK_M, MAD_M) * (BLOCK_N / MAD_N);

    // Partition L1 and L0 buffers for data, scales and accumulators
    constexpr l1_ptr<float8_e4m3_t> l1a(BLOCK_M, BLOCK_K, 0);
    constexpr l1_ptr<float8_e4m3_t> l1b(BLOCK_N, BLOCK_K, l1a.offset(kNumKBlocks));
    constexpr l1_ptr<int16_t> l1_sfa(BLOCK_M, kShapeSFK, l1b.offset(kNumL1Stages));
    constexpr l1_ptr<int16_t> l1_sfb(BLOCK_N, kShapeSFK, l1_sfa.offset(kNumSFAStages));
    constexpr l0a_ptr<float8_e4m3_t> l0a(MAD_M, MAD_K);
    constexpr l0b_ptr<float8_e4m3_t> l0b(MAD_N, MAD_K);
    constexpr l0c_ptr<float> l0c(MAD_M, MAD_N);
    static_assert(l1_sfb.offset(kNumL1SFStages) <= L1SizeBytes, "L1 overflow");
    static_assert(l0a.offset(kNumL0Stages) <= L0ASizeBytes and l0b.offset(kNumL0Stages) <= L0BSizeBytes and l0c.offset(kNumCDStages) <= L0CSizeBytes);


    if ASCEND_IS_AIC {
        asc_set_mmad_direction_n();

        static_assert(kNumL1Stages + kNumL1SFStages < kNumPipeEvents);
        constexpr PipeEvent<PIPE_MTE2, PIPE_MTE1> kL1Full{0}, kSFFull{kNumL1Stages}, kRemainingSFFull{kNumL1Stages + kNumL1SFStages};
        constexpr PipeEvent<PIPE_MTE1, PIPE_MTE2> kL1Empty{0}, kSFEmpty{kNumL1Stages};
        constexpr PipeEvent<PIPE_MTE1, PIPE_M> kL0Full{0};
        constexpr PipeEvent<PIPE_M, PIPE_MTE1> kL0Empty{0};
        notify<PIPE_M, PIPE_MTE1, kNumL0Stages>(kL0Empty);
        notify<PIPE_MTE1, PIPE_MTE2, kNumL1Stages>(kL1Empty);
        notify<PIPE_MTE1, PIPE_MTE2, kNumL1SFStages>(kSFEmpty);

        set_intra_blocks<PIPE_MTE1, kNumL1Stages - 1, kWeightFreeEventBase + 1>(0);
        set_intra_blocks<PIPE_MTE1, kNumL1Stages - 1, kWeightFreeEventBase + 1>(1);

        // Preload the first B scales while arriving on idle PIPE_FIX as each Q slice finishes
#if defined(__DAV_CUBE__)
        load_mx_scales<BLOCK_N, kShapeSFK, kL2CtrlB>(
            l1_sfb[0].addr, gm_sfb.index(core_idx * BLOCK_N, 0), BLOCK_N, kShapeSFK);
#endif
        wait_intra_block(PIPE_FIX, 0, kQFirstReadyEvent);
        asc_sync_inter_arrive(PIPE_FIX, 1);
        wait_intra_block(PIPE_FIX, 0, kQReadyEvent);
        asc_sync_inter_arrive(PIPE_FIX, 2);
        asc_sync_inter_wait(PIPE_MTE2, 1);

        uint32_t l1_stage_idx = 0, sf_stage_idx = 0;

        for (uint32_t m_idx = 0; m_idx < (kSingleMBlock ? BLOCK_M : shape_m); m_idx += BLOCK_M) {
            const uint32_t actual_m = kSingleMBlock ? shape_m : min(shape_m - m_idx, BLOCK_M), m_sf_stage_idx = m_idx / BLOCK_M % kNumSFAStages;
            const uint32_t n_limit = kFullWorkers ? SHAPE_N : SHAPE_N - core_idx * BLOCK_N;
            for (uint32_t n_base = 0; n_base < n_limit; n_base += workers * BLOCK_N, sf_stage_idx = (sf_stage_idx + 1) % kNumL1SFStages) {
                const uint32_t tile_n = kHasTailWave and n_base + workers * BLOCK_N > SHAPE_N ? kTailN : BLOCK_N;
                const uint32_t n_idx = n_base + core_idx * tile_n;
                const bool first_n = n_base == 0;

                for (uint32_t k_block_idx = 0; k_block_idx < kNumKBlocks; ++ k_block_idx) {
                    const uint32_t k_idx = k_block_idx * BLOCK_K;
                    if (m_idx == 0 and first_n and k_block_idx == 1)
                        asc_sync_inter_wait(PIPE_MTE2, 2);

                    // Load data from GM to L1
                    wait<PIPE_MTE1, PIPE_MTE2>(kL1Empty, l1_stage_idx);
                    if (first_n)
#if defined(__DAV_CUBE__)
                        load_activation<BLOCK_M, BLOCK_K, pto::Layout::NZ>(
                            l1a[k_block_idx].addr, gm_a.index(k_idx, uint64_t(m_idx) * kDataBlockBytes).ptr(),
                            actual_m, uint64_t(shape_m) * kDataBlockBytes);
#endif
                    notify<PIPE_MTE2, PIPE_MTE1>(kL1Full, l1_stage_idx);

                    // Load first-block and remaining Q scales separately on the initial N tile
                    if (k_block_idx == 0) {
                        wait<PIPE_MTE1, PIPE_MTE2>(kSFEmpty, sf_stage_idx);
                        if (first_n)
#if defined(__DAV_CUBE__)
                            load_mx_scales<BLOCK_M, kShapeSFK, kL2CtrlA>(
                                l1_sfa[m_sf_stage_idx].addr, gm_sfa_first.index(m_idx, 0), actual_m, kBlockSFK);
#endif
                        if (m_idx > 0 or not first_n)
#if defined(__DAV_CUBE__)
                            load_mx_scales<BLOCK_N, kShapeSFK, kL2CtrlB>(
                                l1_sfb[sf_stage_idx].addr, gm_sfb.index(n_idx, 0), tile_n, kShapeSFK);
#endif
                        notify<PIPE_MTE2, PIPE_MTE1>(kSFFull, sf_stage_idx);
                    }
                    if (first_n and k_block_idx == 1) {
#if defined(__DAV_CUBE__)
                        load_mx_scales<BLOCK_M, kShapeSFK, kL2CtrlA>(
                            l1_sfa[m_sf_stage_idx].offset_bytes(kBlockSFK * kDataBlockBytes).addr, gm_sfa_remaining.index(m_idx, 0), actual_m, kRemainingSFK);
#endif
                        notify<PIPE_MTE2, PIPE_MTE1>(kRemainingSFFull);
                    }

                    if (MAD_N == BLOCK_N or tile_n < BLOCK_N) {
                        wait_intra_block(PIPE_MTE1, 0, kWeightReadyEventBase + l1_stage_idx);
                        wait_intra_block(PIPE_MTE1, 1, kWeightReadyEventBase + l1_stage_idx);
                    }
                    wait<PIPE_MTE2, PIPE_MTE1>(kL1Full, l1_stage_idx);

                    for (uint32_t m_mad_idx = 0, cd_stage_idx = 0; m_mad_idx < actual_m; m_mad_idx += MAD_M) {
                        for (uint32_t n_mad_idx = 0; n_mad_idx < tile_n; n_mad_idx += MAD_N, ++ cd_stage_idx) {
                            // Wait for each subblock's weight half before its MAD
                            if (MAD_N < BLOCK_N and tile_n == BLOCK_N)
                                wait_intra_block(PIPE_MTE1, n_mad_idx / MAD_N, kWeightReadyEventBase + l1_stage_idx);
                            const auto mad_m = min(actual_m - m_mad_idx, MAD_M), mad_n = min(tile_n, MAD_N);
                            const auto l0c_tile = l0c[cd_stage_idx].addr;

                            for (uint32_t k_mad_idx = 0, l0_stage_idx = 0; k_mad_idx < BLOCK_K; k_mad_idx += MAD_K, ++ l0_stage_idx) {
                                const auto sf_pair_idx = uint16_t((k_idx + k_mad_idx) / MX_SF_DIVISOR);
                                const auto l0a_tile = l0a[l0_stage_idx].addr;
                                const auto l0b_tile = l0b[l0_stage_idx].addr;

                                wait<PIPE_M, PIPE_MTE1>(kL0Empty, l0_stage_idx);
#if defined(__DAV_CUBE__)
                                if (n_mad_idx == 0)
                                    extract_operand<true, BLOCK_M, BLOCK_K, MAD_M, MAD_K>(
                                        l0a_tile, l1a[k_block_idx].addr, mad_m, m_mad_idx, k_mad_idx);
                                if (m_mad_idx == 0)
                                    extract_operand<false, BLOCK_N, BLOCK_K, MAD_N, MAD_K>(
                                        l0b_tile, l1b[l1_stage_idx].addr, mad_n, n_mad_idx, k_mad_idx);
#endif

                                // Wait for scales only after issuing L0 data copies
                                if (k_block_idx == 0 and m_mad_idx == 0 and n_mad_idx == 0 and k_mad_idx == 0)
                                    wait<PIPE_MTE2, PIPE_MTE1>(kSFFull, sf_stage_idx);
                                if (first_n and k_block_idx == 1 and m_mad_idx == 0 and n_mad_idx == 0 and k_mad_idx == 0)
                                    wait<PIPE_MTE2, PIPE_MTE1>(kRemainingSFFull);
#if defined(__DAV_CUBE__)
                                if (n_mad_idx == 0)
                                    extract_scales<true, BLOCK_M, kShapeSFK, MAD_M, MAD_K>(
                                        l0a_tile, l1_sfa[m_sf_stage_idx].addr, mad_m, m_mad_idx, sf_pair_idx);
                                if (m_mad_idx == 0)
                                    extract_scales<false, BLOCK_N, kShapeSFK, MAD_N, MAD_K>(
                                        l0b_tile, l1_sfb[sf_stage_idx].addr, mad_n, n_mad_idx, sf_pair_idx);
#endif
                                notify<PIPE_MTE1, PIPE_M>(kL0Full, l0_stage_idx);

                                wait<PIPE_MTE1, PIPE_M>(kL0Full, l0_stage_idx);
#if defined(__DAV_CUBE__)
                                pto_mad<MAD_M, MAD_N, MAD_K>(
                                    l0c_tile, l0a_tile, l0b_tile, mad_m, mad_n,
                                    k_block_idx == kNumKBlocks - 1 && k_mad_idx + MAD_K >= BLOCK_K,
                                    k_block_idx == 0 && k_mad_idx == 0);
#endif
                                notify<PIPE_M, PIPE_MTE1>(kL0Empty, l0_stage_idx);
                            }

                            // Store the final accumulated tile directly from L0C to GM
#if defined(__DAV_CUBE__)
                            if (k_block_idx == kNumKBlocks - 1)
                                store_projection<MAD_M, MAD_N, kL2CtrlStoreCd>(
                                    gm_d.index(m_idx + m_mad_idx, n_idx + n_mad_idx).ptr(),
                                    l0c_tile, mad_m, mad_n, gm_d.stride_outer);
#endif
                        }
                    }

                    // Advance the L1 data ring cursor
                    set_intra_block(PIPE_MTE1, 0, kWeightFreeEventBase + l1_stage_idx);
                    set_intra_block(PIPE_MTE1, 1, kWeightFreeEventBase + l1_stage_idx);
                    notify<PIPE_MTE1, PIPE_MTE2>(kL1Empty, l1_stage_idx);
                    l1_stage_idx = (l1_stage_idx + 1) % kNumL1Stages;
                }
                notify<PIPE_MTE1, PIPE_MTE2>(kSFEmpty, sf_stage_idx);
            }
        }
        wait_intra_block(PIPE_MTE1, 0, kWeightDrainEvent);
        wait_intra_block(PIPE_MTE1, 1, kWeightDrainEvent);
        wait<PIPE_M, PIPE_MTE1, kNumL0Stages>(kL0Empty);
        wait<PIPE_MTE1, PIPE_MTE2, kNumL1Stages>(kL1Empty);
        wait<PIPE_MTE1, PIPE_MTE2, kNumL1SFStages>(kSFEmpty);
    } else {
        // Split Q and KV normalization across the two AIV subblocks
        const auto run_transform = [&]<bool kIsQ>() __aicore__ {
            using Layout = TransformLayout<kIsQ>;
            constexpr uint32_t kNumRows = Layout::kNumRows, kLatentDim = Layout::kLatentDim, kOutputStride = Layout::kOutputStride;
            static_assert(Layout::kEnd <= UBSizeBytes);

            const auto metadata = Layout::kMetadata.ptr();
            const auto load_rope = [&](uint32_t row_base, uint32_t num_rows) __aicore__ {
                if constexpr (not kIsQ) {
#if defined(__DAV_VEC__)
                    load_ub_prefix<kNumRows>(metadata, positions + row_base, num_rows);
                    load_ub_prefix<kNumRows>(metadata + kNumRows, slots + row_base, num_rows);
#endif
                    notify<PIPE_MTE2, PIPE_S>(kMetadataFull);
                    wait<PIPE_MTE2, PIPE_S>(kMetadataFull);
                    for (uint32_t row_idx = 0; row_idx < num_rows; ++ row_idx) {
                        const int32_t position = uint32_t(metadata[kNumRows + row_idx]) < num_slots ? metadata[row_idx] : 0;
#if defined(__DAV_VEC__)
                        load_ub_prefix<kRopeDim>(Layout::kCosSin.ptr() + row_idx * kRopeDim, cos_sin + uint64_t(position) * kRopeDim, kRopeDim);
#endif
                    }
                }
            };

            // Preload normalization weights, RoPE tables and first Q weight block before QKV arrives
            const uint32_t rows_per_worker = ceil_div(kSingleMBlock ? shape_m : BLOCK_M, workers);
            const uint32_t num_rows_per_core = kFullWorkers ? rows_per_worker : min(rows_per_worker, kNumRows);
            const uint32_t first_row = core_idx * num_rows_per_core;
            if (first_row < shape_m) {
#if defined(__DAV_VEC__)
                load_ub_prefix<kLatentDim>(Layout::kNormWeight.ptr(), kIsQ ? qw : kw, kLatentDim);
#endif
                load_rope(first_row, min(num_rows_per_core, shape_m - first_row));
            }
            prestage_q_weight<BLOCK_M, BLOCK_N, kL2CtrlB>(gm_b.ptr(), core_idx, subblock_idx);

            // Transform QKV activations once every AIC finishes its stores
            wait_intra_block(PIPE_MTE2, subblock_idx, kQKVReadyEvent);
            if (first_row >= shape_m) {
                if constexpr (kIsQ && kFullWorkers)
                    set_intra_block(PIPE_MTE3, subblock_idx, kQFirstReadyEvent);
                prefetch_q_weight<BLOCK_N, kL2CtrlB>(gm_b.ptr(), core_idx, subblock_idx);
            }

            for (uint32_t row_base = first_row; row_base < shape_m; row_base += workers * num_rows_per_core) {
                const uint32_t num_rows = min(num_rows_per_core, shape_m - row_base);
                if ((!kSingleMBlock || !kFullWorkers) && row_base > first_row)
                    load_rope(row_base, num_rows);

                // Load QKV activations and overlap second-block weight prefetch
#if defined(__DAV_VEC__)
                load_ub_rows<kNumRows, kLatentDim>(
                    Layout::kInput.addr, qkv + uint64_t(row_base) * kQKVDim + (kIsQ ? 0 : kQLoraDim), num_rows, kQKVDim);
#endif
                notify<PIPE_MTE2, PIPE_V>(kTransformFull);
                if (row_base == first_row)
                    prefetch_q_weight<BLOCK_N, kL2CtrlB>(gm_b.ptr(), core_idx, subblock_idx);
                wait<PIPE_MTE2, PIPE_V>(kTransformFull);

                // Publish the first Q K-block immediately so AIC overlaps L1A startup with remaining quantization
                if constexpr (kIsQ) {
                    const auto store_q_slice = [&](uint32_t h_begin, uint32_t block_h) __aicore__ {
                        const uint32_t slice_sf_k = block_h / MX_SF_DIVISOR, sf_begin = h_begin / MX_SF_DIVISOR;
                        notify<PIPE_V, PIPE_MTE3>(kTransformDone);
                        wait<PIPE_V, PIPE_MTE3>(kTransformDone);
                        asc_copy_ub2gm_align(qa + uint64_t(h_begin) * shape_m + uint64_t(row_base) * kDataBlockBytes,
                                             Layout::kOutput.ptr() + h_begin * (num_rows | 1),
                                             block_h / kDataBlockBytes, num_rows * kDataBlockBytes,
                                             asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                                             uint64_t(shape_m) * kDataBlockBytes, (num_rows | 1) * kDataBlockBytes);
#if defined(__DAV_VEC__)
                        store_ub_rows<1, kNumRows * (kQLoraDim - BLOCK_K) / MX_SF_DIVISOR, true>(
                            qa_sf + uint64_t(sf_begin) * shape_m + uint64_t(row_base) * slice_sf_k,
                            Layout::kSF.template ptr<int16_t>() + kNumRows * sf_begin, num_rows * slice_sf_k);
#endif
                    };
                    vf_transform<true, 0, BLOCK_K>(num_rows, eps_hi, eps_lo);
                    store_q_slice(0, BLOCK_K);
                    if constexpr (kFullWorkers) {
                        if (row_base == first_row)
                            set_intra_block(PIPE_MTE3, subblock_idx, kQFirstReadyEvent);
                    }
                    vf_transform<true, BLOCK_K>(num_rows, eps_hi, eps_lo);
                    store_q_slice(BLOCK_K, kQLoraDim - BLOCK_K);
                } else {
                    vf_transform<false>(num_rows, eps_hi, eps_lo);
                    notify<PIPE_V, PIPE_MTE3>(kTransformDone);
                    wait<PIPE_V, PIPE_MTE3>(kTransformDone);
                    for (uint32_t row_idx = 0; row_idx < num_rows; ++ row_idx) {
                        const uint32_t slot_idx = metadata[kNumRows + row_idx];
                        if (slot_idx < num_slots) {
                            const uint64_t offset_bytes = uint64_t(slot_idx / cache_block_size) * cache_page_stride_bytes +
                                                          uint64_t(slot_idx % cache_block_size) * kKVCacheSlotBytes;
                            auto* output = Layout::kOutput.template ptr<uint8_t>() + row_idx * kOutputStride;
#if defined(__DAV_VEC__)
                            store_ub_rows<1, Layout::kOutputStride, true>(cache + offset_bytes, output, kKVCacheSlotBytes);
#endif
                        }
                    }
                }
                notify<PIPE_MTE3, PIPE_MTE2>(kStoresDone);
                wait<PIPE_MTE3, PIPE_MTE2>(kStoresDone);
            }

            if constexpr (kIsQ) {
                if constexpr (!kFullWorkers) {
                    // Smaller allocations may visit multiple row bands before Q-B can read the first slice.
                    set_intra_block(PIPE_MTE3, subblock_idx, kQFirstReadyEvent);
                }
                set_intra_block(PIPE_MTE3, subblock_idx, kQReadyEvent);
            }
            stage_q_weight<SHAPE_N, BLOCK_M, BLOCK_N, kNumL1Stages, kSingleMBlock, kFullWorkers, kL2CtrlB>(
                gm_b.ptr(), shape_m, core_idx, workers, subblock_idx);
        };
        if (subblock_idx == 0)
            run_transform.template operator()<true>();
        else
            run_transform.template operator()<false>();
    }
}

} // namespace qkv_device

namespace {
using namespace qkv_device;

constexpr uint32_t kSmallTileRows = 80;
constexpr uint32_t kNarrowTileRows = 32;
constexpr uint32_t kCompactTileRows = 64;
constexpr uint32_t kMediumTileRows = 128;
constexpr uint32_t kMaxTileRows = 256;
constexpr uint32_t kScaleBandRows = 16;
constexpr uint32_t kHeads = 64;
constexpr uint32_t kQWidth = kHeads * kKVLatentDim;
constexpr uint32_t kIndexedQWidth = kQWidth + 32 * 128;
constexpr float kEps = 1.0e-6f;
constexpr uint32_t kDownScaleOffset = kQKVDim * kHidden;
constexpr uint32_t kUpOffset = kDownScaleOffset + kQKVDim * (kHidden / 32);


__aicore__ inline __gm__ Tensor* tensor(__gm__ int64_t* args, uint32_t index) {
    auto* desc = reinterpret_cast<__gm__ Tensor*>(args[index]);
    dcci(desc, SINGLE_CACHE_LINE);
    return desc;
}

template<class T>
__aicore__ inline __gm__ T* data(__gm__ Tensor* desc) {
    return reinterpret_cast<__gm__ T*>(desc->buffer.addr) + desc->start_offset;
}

template<class T>
__aicore__ inline __gm__ T* ptr(__gm__ int64_t* args, uint32_t index) {
    return data<T>(tensor(args, index));
}

template<uint32_t QueryWidth, uint32_t TileRows, bool SingleTile, bool FullWorkers>
__aicore__ inline void qkv(
    __gm__ int64_t* args, __gm__ Tensor* scale_desc, __gm__ Tensor* query_desc, uint32_t core, uint32_t workers, uint32_t lane
) {
    const uint32_t rows_count = scale_desc->shapes[1];
    constexpr uint32_t up_scale_offset = kUpOffset + QueryWidth * kQLoraDim;
    constexpr uint32_t gamma_offset = up_scale_offset + QueryWidth * (kQLoraDim / 32);
    __gm__ float8_e4m3_t* x = nullptr;
    __gm__ int16_t* x_sf = nullptr;
    __gm__ bfloat16_t* query = nullptr;
#if defined(__DAV_CUBE__)
    x = ptr<float8_e4m3_t>(args, 0);
    x_sf = data<int16_t>(scale_desc);
    query = data<bfloat16_t>(query_desc);
#endif
    auto* weights = ptr<uint8_t>(args, 2);
    auto* wa = reinterpret_cast<__gm__ float8_e4m3_t*>(weights);
    auto* wa_sf = reinterpret_cast<__gm__ int16_t*>(weights + kDownScaleOffset);
    auto* wb = reinterpret_cast<__gm__ float8_e4m3_t*>(weights + kUpOffset);
    auto* wb_sf = reinterpret_cast<__gm__ int16_t*>(weights + up_scale_offset);
    auto* qw = reinterpret_cast<__gm__ bfloat16_t*>(weights + gamma_offset);
    auto* qkv_scratch = ptr<bfloat16_t>(args, 8);
    __gm__ float8_e4m3_t* qa = nullptr;
    __gm__ int16_t* qa_sf = nullptr;
    if (lane == 0) {
        qa = ptr<float8_e4m3_t>(args, 9);
        qa_sf = ptr<int16_t>(args, 10);
    }
    __gm__ bfloat16_t* kw = nullptr;
    __gm__ float* rope_table = nullptr;
    __gm__ int32_t* rows = nullptr;
    __gm__ int32_t* slots = nullptr;
    __gm__ uint8_t* cache = nullptr;
    uint32_t slots_per_page = 0;
    uint32_t num_slots = 0;
    uint32_t page_stride = 0;
#if defined(__DAV_VEC__)
    if (lane == 1) {
        kw = ptr<bfloat16_t>(args, 3);
        rope_table = ptr<float>(args, 4);
        rows = ptr<int32_t>(args, 5);
        slots = ptr<int32_t>(args, 6);
        auto* cache_desc = tensor(args, 7);
        cache = data<uint8_t>(cache_desc);
        slots_per_page = cache_desc->shapes[1];
        num_slots = cache_desc->shapes[0] * slots_per_page;
        page_stride = cache_desc->strides[0];
    }
#endif
    qkv_projection<TileRows, SingleTile, FullWorkers>(x, wa, x_sf, wa_sf, qkv_scratch, rows_count, rows_count, core, workers, lane);
    q_projection<QueryWidth, TileRows, SingleTile, FullWorkers>(
        qa, wb, qa_sf, wb_sf, query, rows_count, qkv_scratch, qw, kw, rope_table, rows, slots, cache,
        num_slots, slots_per_page, page_stride, kEps, 0.0f, core, workers, lane);
}
template<uint32_t QueryWidth, bool FullWorkers>
__aicore__ inline void dispatch_qkv(
    __gm__ int64_t* args, __gm__ Tensor* scale_desc, __gm__ Tensor* query_desc, uint32_t core, uint32_t workers, uint32_t lane
) {
    const uint32_t rows = scale_desc->shapes[1];
    if (rows <= kNarrowTileRows) {
        qkv<QueryWidth, kNarrowTileRows, true, FullWorkers>(args, scale_desc, query_desc, core, workers, lane);
    } else if (rows <= kCompactTileRows) {
        qkv<QueryWidth, kCompactTileRows, true, FullWorkers>(args, scale_desc, query_desc, core, workers, lane);
    } else if (rows <= kSmallTileRows) {
        qkv<QueryWidth, kSmallTileRows, true, FullWorkers>(args, scale_desc, query_desc, core, workers, lane);
    } else if (rows <= kMediumTileRows) {
        qkv<QueryWidth, kMediumTileRows, true, FullWorkers>(args, scale_desc, query_desc, core, workers, lane);
    } else if (rows <= kMaxTileRows) {
        qkv<QueryWidth, kMaxTileRows, true, FullWorkers>(args, scale_desc, query_desc, core, workers, lane);
    } else {
        qkv<QueryWidth, kMaxTileRows, false, FullWorkers>(args, scale_desc, query_desc, core, workers, lane);
    }
}

template<bool FullWorkers>
__aicore__ inline void project(__gm__ int64_t* args, uint32_t core, uint32_t worker_count, uint32_t lane) {
    const uint32_t workers = FullWorkers ? kNumAICores : worker_count;
    auto* scale_desc = tensor(args, 1);
    auto* query_desc = tensor(args, 11);
    if (query_desc->shapes[1] == kIndexedQWidth)
        dispatch_qkv<kIndexedQWidth, FullWorkers>(args, scale_desc, query_desc, core, workers, lane);
    else
        dispatch_qkv<kQWidth, FullWorkers>(args, scale_desc, query_desc, core, workers, lane);
}

#if defined(__DAV_VEC__)
constexpr auto kStore = asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM;
constexpr uint32_t kSlotScanRows = 256;

__simd_vf__ inline void suppress_earlier_slots(
    __ubuf__ int64_t* targets, __ubuf__ int64_t* scan, __ubuf__ uint32_t* native_slots,
    uint32_t first, uint32_t target_count, uint32_t scan_first, uint32_t scan_count
) {
    constexpr uint32_t kRowsPerVector = sizeof(vector_uint32_t) / sizeof(uint32_t);
    const auto full = asc_create_mask_b32(PAT_ALL);
    uint32_t one_lane = 1;
    const auto single = asc_update_mask_b32(one_lane);
    vector_int32_t lane;
    asc_arange(lane, int32_t(0));
    const auto indices = reinterpret_cast<vector_uint32_t&>(lane);
    vector_uint32_t zero, one, no_slot;
    asc_duplicate_scalar(zero, uint32_t(0), full);
    asc_duplicate_scalar(one, uint32_t(1), full);
    asc_duplicate_scalar(no_slot, uint32_t(-1), full);

    auto* target_words = reinterpret_cast<__ubuf__ uint32_t*>(targets);
    auto* scan_words = reinterpret_cast<__ubuf__ uint32_t*>(scan);
    uint32_t remaining = scan_count;
    for (uint32_t offset = 0; offset < scan_count; offset += kRowsPerVector) {
        const auto active = asc_update_mask_b32(remaining);
        vector_uint32_t low, high, rows;
        asc_loadalign_deintlv(low, high, scan_words + 2 * offset);
        asc_add_scalar(rows, indices, scan_first + offset, full);
        for (uint32_t i = 0; i < target_count; ++i) {
            vector_uint32_t target_low, target_high, votes, index;
            asc_loadalign_brc(target_low, target_words + 2 * i);
            asc_loadalign_brc(target_high, target_words + 2 * i + 1);
            vector_bool later, low_equal, equal;
            asc_gt_scalar(later, rows, first + i, active);
            asc_eq(low_equal, low, target_low, later);
            asc_eq(equal, high, target_high, low_equal);
            asc_select(votes, one, zero, equal);
            asc_reduce_max(votes, votes, full);
            const auto shadowed = asc_eq_scalar(votes, uint32_t(1), single);
            asc_duplicate_scalar(index, i, single);
            asc_scatter(native_slots, no_slot, index, shadowed);
        }
    }
}

__aicore__ inline void prepare(__gm__ int64_t* args, uint32_t core, uint32_t workers) {
    constexpr uint32_t kPairGroups = kHidden / 64;
    constexpr uint32_t kBandBytes = kScaleBandRows * (kHidden / 32);
    constexpr uint32_t kPairBandBytes = kScaleBandRows * sizeof(int16_t);
    constexpr uint32_t kHalfRopeBytes = (kRopeDim / 2) * sizeof(float);
    const uint32_t padded = tensor(args, 1)->shapes[1];
    const uint32_t active = args[8];
    auto* src = ptr<uint8_t>(args, 0);
    auto* dst = ptr<uint8_t>(args, 1);
    auto* cos = ptr<float>(args, 2);
    auto* sin = ptr<float>(args, 3);
    auto* angles = ptr<float>(args, 4);
    auto* rows = ptr<int32_t>(args, 5);
    auto* slots = ptr<int64_t>(args, 6);
    auto* native_slots = ptr<int32_t>(args, 7);
    auto* ub_scales = reinterpret_cast<__ubuf__ uint8_t*>(0);
    auto* ub_angles = reinterpret_cast<__ubuf__ float*>(4096);
    auto* ub_rows = reinterpret_cast<__ubuf__ int32_t*>(8192);
    auto* ub_native_slots = ub_rows + kScaleBandRows;
    auto* ub_slots = reinterpret_cast<__ubuf__ int64_t*>(ub_native_slots + kScaleBandRows);
    auto* ub_scan = reinterpret_cast<__ubuf__ int64_t*>(9216);

    for (uint32_t band = core; band < padded / kScaleBandRows; band += workers) {
        asc_copy_gm2ub_align(ub_scales, src + band * kBandBytes, kBandBytes);
        const uint32_t first = band * kScaleBandRows;
        const uint32_t count = first < active ? min(active - first, kScaleBandRows) : 0;
        if (count > 0) {
            asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub_slots),
                reinterpret_cast<__gm__ uint8_t*>(slots + first), count * sizeof(int64_t));
            notify(PipeEvent<PIPE_MTE2, PIPE_S>{0});
            wait(PipeEvent<PIPE_MTE2, PIPE_S>{0});
        }
        for (uint32_t i = 0; i < kScaleBandRows; ++i) {
            const uint32_t row = first + i;
            auto* ub_row = ub_angles + i * kRopeDim;
            if (row < active) {
                const int64_t slot = ub_slots[i];
                ub_native_slots[i] = slot >= 0 && slot <= 0x7fffffff ? static_cast<int32_t>(slot) : -1;
                asc_copy_gm2ub_align(ub_row, cos + row * (kRopeDim / 2), kHalfRopeBytes);
                asc_copy_gm2ub_align(ub_row + kRopeDim / 2, sin + row * (kRopeDim / 2), kHalfRopeBytes);
            } else {
                ub_native_slots[i] = -1;
                for (uint32_t col = 0; col < kRopeDim; ++col)
                    ub_row[col] = 0.0f;
            }
            ub_rows[i] = row;
        }
        // Suppress earlier writers before projection assigns rows to different cores.
        if (count > 0 && first + 1 < active) {
            auto* writable_slots = reinterpret_cast<__ubuf__ uint32_t*>(ub_native_slots);
            notify(PipeEvent<PIPE_S, PIPE_V>{0});
            wait(PipeEvent<PIPE_S, PIPE_V>{0});
            suppress_earlier_slots(ub_slots, ub_slots, writable_slots, first, count, first, count);
            for (uint32_t start = first + count; start < active; start += kSlotScanRows) {
                const uint32_t rows_to_scan = min(active - start, kSlotScanRows);
                asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub_scan),
                    reinterpret_cast<__gm__ uint8_t*>(slots + start), rows_to_scan * sizeof(int64_t));
                notify(PipeEvent<PIPE_MTE2, PIPE_V>{0});
                wait(PipeEvent<PIPE_MTE2, PIPE_V>{0});
                suppress_earlier_slots(ub_slots, ub_scan, writable_slots, first, count, start, rows_to_scan);
                notify(PipeEvent<PIPE_V, PIPE_MTE2>{0});
                wait(PipeEvent<PIPE_V, PIPE_MTE2>{0});
            }
            notify(PipeEvent<PIPE_V, PIPE_MTE3>{0});
            wait(PipeEvent<PIPE_V, PIPE_MTE3>{0});
        }
        notify(PipeEvent<PIPE_MTE2, PIPE_MTE3>{0});
        wait(PipeEvent<PIPE_MTE2, PIPE_MTE3>{0});
        notify(PipeEvent<PIPE_S, PIPE_MTE3>{0});
        wait(PipeEvent<PIPE_S, PIPE_MTE3>{0});
        asc_copy_ub2gm_align(dst + band * kPairBandBytes, ub_scales, kPairGroups, kPairBandBytes,
                            kStore, padded * sizeof(int16_t), kPairBandBytes);
        asc_copy_ub2gm_align(angles + first * kRopeDim, ub_angles, kScaleBandRows * kRopeDim * sizeof(float));
        asc_copy_ub2gm_align(rows + first, ub_rows, kScaleBandRows * sizeof(int32_t));
        asc_copy_ub2gm_align(native_slots + first, ub_native_slots, kScaleBandRows * sizeof(int32_t));
        notify(PipeEvent<PIPE_MTE3, PIPE_MTE2>{0});
        wait(PipeEvent<PIPE_MTE3, PIPE_MTE2>{0});
        notify(PipeEvent<PIPE_MTE3, PIPE_S>{0});
        wait(PipeEvent<PIPE_MTE3, PIPE_S>{0});
    }
}
#endif
}  // namespace

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    const auto core = get_block_idx(args);
    const auto workers = get_block_num(args);
    const auto ctrl = get_ctrl();
    asc_init();
#if defined(__DAV_VEC__)
    // The first operand identifies the task layout and is always rank two.
    auto* first = reinterpret_cast<__gm__ Tensor*>(args[0]);
    dcci(first, SINGLE_CACHE_LINE);
    const bool is_prepare = first->shapes[0] == 1;
    const bool is_projection = !is_prepare && first->shapes[1] == kHidden;
    if (is_prepare) {
        prepare(args, core, workers);
    }
    const auto lane = get_sub_block_id(args);
    if (is_projection) {
#else
    constexpr uint32_t lane = 0;
    {
#endif
        if (workers == kNumAICores)
            project<true>(args, core, workers, lane);
        else
            project<false>(args, core, workers, lane);
    }
    asc_sync_pipe(PIPE_ALL);
#if defined(__DAV_VEC__)
    if (is_projection) {
        constexpr uint64_t unit_loop = (uint64_t{1} << 21) | 1;
        set_loop_size_ubtoout(unit_loop);
        set_loop_size_outtoub(unit_loop);
    }
#endif
    set_ctrl(ctrl);
}
