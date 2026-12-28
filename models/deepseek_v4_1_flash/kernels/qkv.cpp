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
#include <c_api/asc_simd.h>
#if defined(QKV_INDEXED) && defined(__DAV_VEC__)
#include "index_query.hpp"
#endif

namespace qkv_device {
#ifdef QKV_TRANSFORM_ONLY
constexpr bool kPrefillReuse = true;
#else
constexpr bool kPrefillReuse = false;
#endif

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

    constexpr __aicore__ operand_ptr<ptr_t, elem_t> as_mad_aligned(uint64_t shape_mn, uint64_t shape_k) const {
        constexpr auto FRAC_K = get_frac_k<dtype_t>();
        return operand_ptr<ptr_t, elem_t>(aligned(shape_mn, FRAC_MN), aligned(shape_k, FRAC_K), addr);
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

    constexpr __aicore__ result_ptr<ptr_t, elem_t> as_mad_aligned(uint64_t shape_m, uint64_t shape_n) const {
        return result_ptr<ptr_t, elem_t>(aligned(shape_m, FRAC_MN), aligned(shape_n, FRAC_MN), addr);
    }
};

template <typename T> using l1_ptr = operand_ptr<__cbuf__ T*, T>;
template <typename T> using l0a_ptr = operand_ptr<__ca__ T*, T>;
template <typename T> using l0b_ptr = operand_ptr<__cb__ T*, T>;
template <typename T> using l0c_ptr = result_ptr<__cc__ T*, T>;
template <typename T> using ub_ptr = result_ptr<__ubuf__ T*, T>;

template <typename T>
__aicore__ inline void copy_gm_to_ub(
    ub_ptr<T> dst, __gm__ T* src, uint32_t rows, uint32_t row_bytes,
    uint64_t src_stride_bytes, uint32_t dst_stride_bytes,
    asc_load_l2_cache_mode cache = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM
) {
    asc_copy_gm2ub_align(dst.ptr(), src, rows, row_bytes, 0, 0, false, cache, src_stride_bytes, dst_stride_bytes);
}

template <uint32_t Rows, uint32_t Cols>
__aicore__ inline void load_nd_panel(uintptr_t dst, __gm__ float8_e4m3_t* src, uint32_t rows, uint64_t stride) {
    asc_set_gm2l1_nz_para((uint64_t{Rows} << 32) | (uint64_t{1} << 16) | 1);
    asc_copy_gm2l1_nd2nz(reinterpret_cast<__cbuf__ float8_e4m3_t*>(dst), src, stride,
                        asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, rows, Cols, 0, false);
}

template <uint32_t Rows, uint32_t Cols>
__aicore__ inline void load_nz_activation(uintptr_t dst, __gm__ float8_e4m3_t* src, uint32_t rows, uint64_t stride) {
    // QA stores each C0 panel at the stride of the full token batch.
    asc_set_gm2l1_loop_size(1, 1);
    asc_set_gm2l1_loop1_stride(0, stride);
    asc_set_gm2l1_loop2_stride(0, 0);
    asc_copy_gm2l1_align(reinterpret_cast<__cbuf__ uint8_t*>(dst), reinterpret_cast<__gm__ uint8_t*>(src),
                        Cols / kDataBlockBytes, rows * kDataBlockBytes, 0, 0, false,
                        asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, stride, Rows * kDataBlockBytes);
}

template <uint32_t Pairs, asc_load_l2_cache_mode Cache, Major M>
__aicore__ inline void load_mx_scales(uintptr_t dst, gm_ptr<int16_t, M> src, uint32_t columns, uint32_t pairs) {
    asc_set_gm2l1_nz_para((uint64_t{Pairs} << 32) | (uint64_t{1} << 16) | 1);
    auto* local = reinterpret_cast<__cbuf__ int16_t*>(dst);
    const uint64_t stride = src.stride_outer * sizeof(int16_t);
    if constexpr (M == Major::K) {
        asc_copy_gm2l1_dn2nz(local, src.ptr(), stride, Cache, pairs, columns, 0, false);
    } else {
        asc_copy_gm2l1_nd2nz(local, src.ptr(), stride, Cache, pairs, columns, 0, false);
    }
}

template <typename T>
__aicore__ inline void copy_l1_to_l0a(l0a_ptr<T> dst, l1_ptr<T> src, uint64_t mn_idx, uint64_t k_idx) {
    constexpr uint32_t FRAC_K = get_frac_k<T>();
    asc_copy_l12l0a(dst.ptr(), src.ptr(), mn_idx / FRAC_MN, k_idx / FRAC_K, dst.shape_mn / FRAC_MN,
                    dst.shape_k / FRAC_K, src.shape_mn / FRAC_MN, dst.shape_mn / FRAC_MN);
}

template <typename T>
__aicore__ inline void copy_l1_to_l0b(l0b_ptr<T> dst, l1_ptr<T> src, uint64_t mn_idx, uint64_t k_idx) {
    constexpr uint32_t FRAC_K = get_frac_k<T>();
    asc_copy_l12l0b(dst.ptr(), src.ptr(), mn_idx / FRAC_MN, k_idx / FRAC_K, dst.shape_mn / FRAC_MN,
                    dst.shape_k / FRAC_K, src.shape_mn / FRAC_MN, dst.shape_mn / FRAC_MN);
}

template <typename T>
__aicore__ inline void copy_l1_to_l0a_mx(
    l0a_ptr<T> l0a, l1_ptr<int16_t> sf_l1,
    uint64_t m_idx, uint16_t k_idx,
    uint32_t eff_k = 0
) {
    uint16_t sf_pairs = (eff_k ? eff_k : l0a.shape_k) / MX_SF_DIVISOR;
    asc_copy_l12l0a_mx(l0a.addr / MX_ADDR_DIV, sf_l1.ptr<fp8_e8m0_t>(),
                       /* x_start */ m_idx / FRAC_MN,
                       /* y_start */ k_idx,
                       /* x_step */ l0a.shape_mn / FRAC_MN,
                       /* y_step */ sf_pairs,
                       /* src_stride */ sf_l1.shape_k,
                       /* dst_stride */ sf_pairs);
}

template <typename T>
__aicore__ inline void copy_l1_to_l0b_mx(
    l0b_ptr<T> l0b, l1_ptr<int16_t> sf_l1,
    uint64_t m_idx, uint16_t k_idx,
    uint32_t eff_k = 0
) {
    uint16_t sf_pairs = (eff_k ? eff_k : l0b.shape_k) / MX_SF_DIVISOR;
    asc_copy_l12l0b_mx(l0b.addr / MX_ADDR_DIV, sf_l1.ptr<fp8_e8m0_t>(),
                       /* x_start */ m_idx / FRAC_MN,
                       /* y_start */ k_idx,
                       /* x_step */ l0b.shape_mn / FRAC_MN,
                       /* y_step */ sf_pairs,
                       /* src_stride */ sf_l1.shape_k,
                       /* dst_stride */ sf_pairs);
}

__aicore__ inline void copy_l0c_to_gm(
    __gm__ bfloat16_t* dst, l0c_ptr<float> src, uint32_t rows, uint32_t cols,
    uint64_t dst_stride, asc_store_l2_cache_mode cache
) {
    asc_set_l0c2gm_nz2nd(1, 0, 0);
    asc_copy_l0c2gm(dst, src.ptr(), cols, rows, dst_stride, src.shape_m, cache,
                    asc_unit_flag_mode::ENABLE_UPDATE, asc_quant_mode::F322BF16,
                    asc_relu_pre_mode::NONE, false, true, false, false);
}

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

template <uint32_t BlockM, uint32_t BlockN, uint32_t Cores, bool KeepColumn = false>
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
        if constexpr (KeepColumn) {
            m = current / n_blocks;
            n = current % n_blocks;
        } else {
            swizzled_block(current, m_blocks, n_blocks, 4, true, true, m, n);
        }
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
inline constexpr uint32_t kDownL1Released = 10;
inline constexpr uint32_t kWeightDrainEvent = 8, kIndexReadyEvent = 9;
inline constexpr uint32_t kQFirstReadyEvent = 13, kQReadyEvent = 14, kQKVReadyEvent = 15;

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
            if (kPrefillReuse || h_idx == kKVLatentDim - 2 * kVectorLenB16)
                asc_storealign_intlv(input + h_idx, normalized[0], normalized[1]);
            if (h_idx == kKVLatentDim - 2 * kVectorLenB16) {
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
    // Prefill Q-B uses OCP floor(log2(amax))-8. Cache quantization uses the upward rule.
    if constexpr (kPrefillReuse && BLOCK_H == kQLoraDim) {
        asc_shiftright_scalar(scale_exponent, quant_abs_max, uint16_t(7), mask_b16);
        asc_max_scalar(scale_exponent, scale_exponent, uint16_t(8), mask_b16);
        asc_add_scalar(scale_exponent, scale_exponent, uint16_t(-8), mask_b16);
        math::get_ue8m0_sf_inv(inverse_scale_table, scale_exponent);
        vector_bool empty;
        vector_uint16_t zero;
        asc_duplicate_scalar(zero, uint16_t(0), mask_b16);
        asc_eq_scalar(empty, scale_exponent, uint16_t(0), mask_b16);
        auto& bits = reinterpret_cast<vector_uint16_t&>(inverse_scale_table);
        asc_select(bits, zero, bits, empty);
    } else {
        math::get_ue8m0_sf_exp(scale_exponent);
        math::get_ue8m0_sf_inv(inverse_scale_table, scale_exponent);
    }

    // Pack adjacent group exponents into uint16: packed_sf[p] = E_{2p} | (E_{2p+1} << 8)
    vector_uint8_t packed_sf;
    asc_pack_to_low(packed_sf, scale_exponent);
    vector_int16_t sf_idx;
    asc_arange(sf_idx, int16_t(0));
    if constexpr (kPrefillReuse && BLOCK_H == kQLoraDim)
        asc_shiftleft_scalar(sf_idx, sf_idx, uint16_t(4), mask_b16);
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
        if constexpr (kPrefillReuse && BLOCK_H == kQLoraDim) {
            // The OCP exponent allows normalized magnitudes up to 512.
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                asc_max_scalar(y[j], y[j], -448.0f, mask_b32);
                asc_min_scalar(y[j], y[j], 448.0f, mask_b32);
            }
        }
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
        if constexpr (kIsQ && !kPrefillReuse)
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
            if constexpr (kPrefillReuse) {
                norm_quant_row<BLOCK_H>(row_input, row_scale, weight, output + row_idx * kQLoraDim,
                                        sf, row_idx, nullptr, 1);
            } else {
                constexpr uint32_t kSFBase = Layout::kNumRows * (H_BEGIN / MX_SF_DIVISOR);
                norm_quant_row<BLOCK_H>(
                    row_input, row_scale, weight + H_BEGIN, output + H_BEGIN * pitch_rows + row_idx * kDataBlockBytes,
                    sf, kSFBase + row_idx * (BLOCK_H / MX_SF_DIVISOR), nullptr, pitch_rows);
            }
        } else {
            auto cos_sin = reinterpret_cast<__ubuf__ float*>(Layout::kCosSin.addr);
            auto row_output = output + row_idx * Layout::kOutputStride;
            auto row_sf = reinterpret_cast<__ubuf__ uint16_t*>(row_output + kKVLatentDim);
            norm_quant_row<kKVLatentDim>(row_input, row_scale, weight, row_output, row_sf, 0, cos_sin + row_idx * kRopeDim);
        }
    }
}

#ifdef QKV_TRANSFORM_ONLY
} // namespace qkv_device
#else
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
        copy_gm_to_ub(ub_raw[step_idx % kNumRawStages], reinterpret_cast<__gm__ uint8_t*>(weights) + n_idx * SHAPE_K + k_block_idx(step_idx) * BLOCK_K,
                      kHalfN, BLOCK_K, SHAPE_K, BLOCK_K, kL2CtrlB);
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
        asc_copy_ub2l1(l1[l1_stage_idx].ptr() + subblock_idx * kHalfN * FRAC_K, ub_nz[nz_stage_idx].ptr(), BLOCK_K / FRAC_K,
                       kHalfN, 1, kHalfN);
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
    constexpr uint32_t BLOCK_K = Layout::BLOCK_K, FRAC_K = Layout::FRAC_K, kHalfN = Layout::kHalfN;
    static_assert(Layout::kRaw[1].addr >= Layout::kTransformEnd and Layout::kNumNZStages <= kTransformDone.base and Layout::kEnd <= UBSizeBytes);
    constexpr l1_ptr<uint8_t> l1(BLOCK_N, BLOCK_K, BLOCK_M * kQLoraDim);
    const uint32_t n_idx = core_idx * BLOCK_N + subblock_idx * kHalfN;
    copy_gm_to_ub(Layout::kRaw[1], reinterpret_cast<__gm__ uint8_t*>(weights) + n_idx * kQLoraDim,
                  kHalfN, BLOCK_K, kQLoraDim, BLOCK_K, kL2CtrlB);
    notify<PIPE_MTE2, PIPE_V>(kRawFull, 1);
    wait<PIPE_MTE2, PIPE_V>(kRawFull, 1);
    vf_nd_to_nz<kHalfN, BLOCK_K>(Layout::kRaw[1].ptr(), Layout::kNZ[0].ptr());
    notify<PIPE_V, PIPE_MTE2>(kRawEmpty, 1);
    notify<PIPE_V, PIPE_MTE3>(kNZFull, 0);
    wait<PIPE_V, PIPE_MTE3>(kNZFull, 0);
    asc_copy_ub2l1(l1[0].ptr() + subblock_idx * kHalfN * FRAC_K, Layout::kNZ[0].ptr(), BLOCK_K / FRAC_K, kHalfN, 1, kHalfN);
    set_intra_block(PIPE_MTE3, subblock_idx, kWeightReadyEventBase);
    notify<PIPE_MTE3, PIPE_V>(kNZEmpty, 0);
    wait<PIPE_MTE3, PIPE_V>(kNZEmpty, 0);
    wait<PIPE_V, PIPE_MTE2>(kRawEmpty, 1);
}

// Prefetch the second Q weight block without touching active transform buffers
template <uint32_t BLOCK_N, asc_load_l2_cache_mode kL2CtrlB>
__aicore__ inline void prefetch_q_weight(__gm__ float8_e4m3_t* weights, uint32_t core_idx, uint32_t subblock_idx) {
    using Layout = QWeightLayout<BLOCK_N>;
    const uint32_t n_idx = core_idx * BLOCK_N + subblock_idx * Layout::kHalfN;
    copy_gm_to_ub(Layout::kRaw[1], reinterpret_cast<__gm__ uint8_t*>(weights) + n_idx * kQLoraDim + Layout::BLOCK_K,
                  Layout::kHalfN, Layout::BLOCK_K, kQLoraDim, Layout::BLOCK_K, kL2CtrlB);
    notify<PIPE_MTE2, PIPE_V>(kRawFull, 1);
}

// The last 4096 columns contain Index-Q. Rotate the last full wave to the front so all
// Index-Q rows are ready before the end of the main projection. Both weight producers
// and the Cube use the same physical column, leaving the BF16 output layout unchanged.
template <uint32_t N, uint32_t Tile, bool Full>
struct QuerySchedule {
#ifdef QKV_INDEXED
    static constexpr bool kOverlap = Full;
#else
    static constexpr bool kOverlap = false;
#endif
    static constexpr uint32_t kWidth = kNumAICores * Tile;
    static constexpr uint32_t kBegin = kOverlap ? N - kWidth : 0;
    // The Cube loads the suffix directly during the last M tile. Keep the first wave
    // pre-staged and let the AIVs publish Index-Q while the Cube finishes the main query.
    static constexpr uint32_t kDirectWaves = !kOverlap ? 0 : (Tile == 192 ? 5 : 512 / Tile);
    static_assert(!kOverlap || (kWidth >= 4096 && kDirectWaves * kWidth < N));

    __aicore__ static inline uint32_t column(uint32_t n) {
        if constexpr (kOverlap)
            return n < kWidth ? n + kBegin : n - kWidth;
        return n;
    }
};

__aicore__ inline void signal_index_ready() {
    // One AIV may read heads from several Cubes. Publish only after all FIX stores are visible.
    asc_sync_inter_arrive(PIPE_FIX, 3);
    asc_sync_inter_wait(PIPE_FIX, 3);
    set_intra_block(PIPE_FIX, 0, kIndexReadyEvent);
    set_intra_block(PIPE_FIX, 1, kIndexReadyEvent);
}

// Stage ND Q weights through UB into both halves of each L1 tile
template <uint32_t SHAPE_N, uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t kNumL1Stages, bool kSingleMBlock, bool kFullWorkers, asc_load_l2_cache_mode kL2CtrlB>
__aicore__ inline void stage_q_weight(
    __gm__ float8_e4m3_t* weights, uint32_t shape_m, uint32_t core_idx, uint32_t workers, uint32_t subblock_idx
) {
    using Layout = QWeightLayout<BLOCK_N>;
    constexpr uint32_t BLOCK_K = Layout::BLOCK_K, FRAC_K = Layout::FRAC_K;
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
    using Plan = QuerySchedule<SHAPE_N, BLOCK_N, kFullWorkers>;
    const uint32_t num_blocks = ((kSingleMBlock ? 1 : ceil_div(shape_m, BLOCK_M)) * waves
                                 - Plan::kDirectWaves) * kNumKBlocks;

    const auto get_half_n = [&](uint32_t step_idx) __aicore__ {
        return kHasTailWave and step_idx >= (waves - 1) * kNumKBlocks ? kTailHalfN : kHalfN;
    };
    const auto load = [&](uint32_t step_idx) __aicore__ {
        const uint32_t raw_stage_idx = step_idx % kNumRawStages, half_n = get_half_n(step_idx);
        const uint32_t wave_idx = kSingleMBlock ? step_idx / kNumKBlocks : step_idx / kNumKBlocks % waves;
        const uint32_t n = wave_idx * workers * BLOCK_N + (2 * core_idx + subblock_idx) * half_n;
        const uint32_t n_idx = Plan::column(n);
        copy_gm_to_ub(ub_raw[raw_stage_idx], reinterpret_cast<__gm__ uint8_t*>(weights) + n_idx * kQLoraDim + step_idx % kNumKBlocks * BLOCK_K,
                      half_n, BLOCK_K, kQLoraDim, BLOCK_K, kL2CtrlB);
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
        asc_copy_ub2l1(l1[l1_stage_idx].ptr() + subblock_idx * half_n * FRAC_K, ub_nz[nz_stage_idx].ptr(), BLOCK_K / FRAC_K,
                       half_n, 1, BLOCK_N - half_n);
        set_intra_block(PIPE_MTE3, subblock_idx, kWeightReadyEventBase + l1_stage_idx);
        notify<PIPE_MTE3, PIPE_V>(kNZEmpty, nz_stage_idx);
    }

    // Drain UB rings and returned L1 credits
    wait<PIPE_V, PIPE_MTE2, kNumRawStages>(kRawEmpty);
    wait<PIPE_MTE3, PIPE_V, kNumNZStages>(kNZEmpty);
    wait_intra_blocks<PIPE_MTE3, kNumL1Stages, kWeightFreeEventBase>(subblock_idx);
    set_intra_block(PIPE_MTE3, subblock_idx, kWeightDrainEvent);
}

template <uint32_t K>
__aicore__ inline void matmul_mx(
    l0c_ptr<float> out, l0a_ptr<float8_e4m3_t> left, l0b_ptr<float8_e4m3_t> right,
    uint32_t m, uint32_t n, bool final, bool initialize
) {
    const auto unit_flag = final ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP;
    asc_mmad_mx(out.ptr(), left.ptr(), right.ptr(), m, K, n, unit_flag, true, false, initialize);
}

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
    constexpr bool kOneTask = kSingleMBlock && kFullWorkers;
    // Double-buffer two 64 x 512 FP8 panels in L0B. One scale tile
    // covers all ten K blocks while the data rotates through five stages.
    constexpr bool kWideK = kOneTask && kTileM <= 32;
    constexpr uint32_t BLOCK_N = kTileM <= 128 ? 64 : 112;
    constexpr uint32_t BLOCK_K = kWideK ? 512 : 256;
    constexpr uint32_t SHAPE_N = kQKVDim, SHAPE_K = kHidden, kNumKBlocks = SHAPE_K / BLOCK_K;
    // Sixteen column panels divide the 32 clusters evenly. Each core
    // can keep nine K panels in L1 for use by later row tiles and
    // stream the remaining panels through four separate slots.
    constexpr bool kSameN = !kSingleMBlock && kFullWorkers;
    static_assert(!kSameN || (BLOCK_N == 112 && SHAPE_N == 16 * BLOCK_N &&
                  kNumAICores % (SHAPE_N / BLOCK_N) == 0));
#ifdef MHC_QKV
    // One down-projection tile per active cluster. N64 fits the full
    // K5120 weight panel and its scales alongside the activation ring.
    // For N112, stage the first 12 K256 panels and stream the rest.
    constexpr bool kKeepWeight = kOneTask && kTileM <= 128;
    constexpr uint32_t kEarlyBlocks = kKeepWeight ? kNumKBlocks :
        (kSameN ? 9u : (kOneTask && kTileM == 256 ? 12u : 0u));
#else
    constexpr bool kKeepWeight = false;
    constexpr uint32_t kEarlyBlocks = kSameN ? 9u : 0u;
#endif
    constexpr uint32_t kNumL0Stages = 2, kNumL1SFStages = kWideK || kKeepWeight ? 1 : 2;
    constexpr uint32_t kNumL1Stages = kWideK ? 5 : 4, kSFPairsPerKBlock = BLOCK_K / MX_SF_DIVISOR;
    constexpr uint32_t kScaleBlocks = kWideK || kKeepWeight ? kNumKBlocks : kNumL1Stages;
    constexpr uint32_t kWeightStages = kSameN ? kEarlyBlocks + kNumL1Stages :
        (kEarlyBlocks ? kEarlyBlocks : kNumL1Stages);
    // Each activation credit retires its paired weight read on MTE1.
    // A longer weight ring therefore cannot overwrite a live panel.
    static_assert(kWeightStages >= kNumL1Stages && kWeightStages <= kNumKBlocks);
    constexpr uint32_t kChunkSFK = kScaleBlocks * kSFPairsPerKBlock;
    static_assert(kNumKBlocks % kNumL1Stages == 0 && kNumKBlocks % kScaleBlocks == 0);
    constexpr bool kDirectWeight = kSameN || kKeepWeight || (kOneTask && (kTileM <= 32 || kTileM == 256));
    constexpr auto kL2CtrlA = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    constexpr auto kL2CtrlB = kSingleMBlock ? asc_load_l2_cache_mode::NOTALLOC_KEEP : asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    constexpr auto kL2CtrlStoreCd = asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM;
    const gm_ptr<int16_t, Major::MN> gm_sfa(x_sf_stride, reinterpret_cast<uintptr_t>(x_sf));
    const gm_ptr<int16_t, Major::MN> gm_sfb(SHAPE_N, reinterpret_cast<uintptr_t>(wa_sf));

    // Partition L1 and L0 buffers for data, scales and accumulators
    constexpr l1_ptr<float8_e4m3_t> l1a(BLOCK_M, BLOCK_K, 0);
    constexpr l1_ptr<float8_e4m3_t> l1b(BLOCK_N, BLOCK_K, l1a.offset(kNumL1Stages));
    constexpr l1_ptr<int16_t> l1_sfa(BLOCK_M, kChunkSFK, l1b.offset(kWeightStages));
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

        if constexpr (!kDirectWeight) {
            set_intra_blocks<PIPE_MTE1, kNumL1Stages, kWeightFreeEventBase>(0);
            set_intra_blocks<PIPE_MTE1, kNumL1Stages, kWeightFreeEventBase>(1);
        }

        Scheduler<BLOCK_M, BLOCK_N, kFullWorkers ? kNumAICores : 0, kSameN> scheduler(core_idx, shape_m, SHAPE_N, workers);
        uint32_t m_block_idx, n_block_idx, sf_stage_idx = 0, l0_stage_idx = 0;
        if constexpr (kEarlyBlocks > 0) {
            auto peek = scheduler;
            if (peek.get_next_block(m_block_idx, n_block_idx)) {
                const uint32_t first_column = peek.get_global_n_idx(n_block_idx);
                load_nd_panel<BLOCK_N, kEarlyBlocks * BLOCK_K>(
                    l1b.addr, gm_b.index(first_column, 0).ptr(), BLOCK_N, gm_b.stride_outer);
                if constexpr (kKeepWeight)
                    load_mx_scales<kChunkSFK, kL2CtrlB>(
                        l1_sfb.addr, gm_sfb.index(first_column, 0), BLOCK_N, kChunkSFK);
            }
        }
#ifdef MHC_QKV
        // Retire both credits even if this worker has no down projection.
        wait_intra_block(PIPE_MTE2, 0, kProjectionInputReady);
        wait_intra_block(PIPE_MTE2, 1, kProjectionInputReady);
#endif

        for (bool has_task = scheduler.get_next_block(m_block_idx, n_block_idx); has_task;
             has_task = not kOneTask and scheduler.get_next_block(m_block_idx, n_block_idx)) {
            const uint32_t m_idx = scheduler.get_global_m_idx(m_block_idx);
            const uint32_t n_idx = scheduler.get_global_n_idx(n_block_idx);
            const auto a = gm_a.index(m_idx, 0);
            const auto sfa = gm_sfa.index(m_idx, 0);
            const auto sfb = gm_sfb.index(n_idx, 0);
            const uint32_t actual_m = scheduler.get_actual_m(m_block_idx);
            auto l0c_tile = l0c[0].as_mad_aligned(actual_m, BLOCK_N);
            for (uint32_t k_block_idx = 0; k_block_idx < kNumKBlocks; ++ k_block_idx, l0_stage_idx = (l0_stage_idx + 1) % kNumL0Stages) {
                const uint32_t k_idx = k_block_idx * BLOCK_K, l1_stage_idx = k_block_idx % kNumL1Stages;
                const uint32_t scale_block = k_block_idx % kScaleBlocks;
                const auto sf_pair_idx = uint16_t(scale_block * kSFPairsPerKBlock);

                // Load a scale tile once at the start of its group.
                wait<PIPE_MTE1, PIPE_MTE2>(kL1Empty, l1_stage_idx);
                load_nd_panel<BLOCK_M, BLOCK_K>(
                    l1a[l1_stage_idx].addr, a.index(0, k_idx).ptr(), actual_m, a.stride_outer);
                const uint32_t weight_stage = kSameN ?
                    (k_block_idx < kEarlyBlocks ? k_block_idx : kEarlyBlocks + l1_stage_idx) :
                    k_block_idx % kWeightStages;
                if constexpr (kDirectWeight && !kKeepWeight) {
                    if (k_block_idx >= kEarlyBlocks)
                        load_nd_panel<BLOCK_N, BLOCK_K>(
                            l1b[weight_stage].addr, gm_b.index(n_idx, k_idx).ptr(), BLOCK_N, gm_b.stride_outer);
                }
                notify<PIPE_MTE2, PIPE_MTE1>(kL1Full, l1_stage_idx);
                if (scale_block == 0) {
                    wait<PIPE_MTE1, PIPE_MTE2>(kSFEmpty, sf_stage_idx);
                    load_mx_scales<kChunkSFK, kL2CtrlA>(
                        l1_sfa[sf_stage_idx].addr, sfa.index(0, k_block_idx * kSFPairsPerKBlock), actual_m, kChunkSFK);
                    if constexpr (!kKeepWeight)
                        load_mx_scales<kChunkSFK, kL2CtrlB>(
                            l1_sfb[sf_stage_idx].addr, sfb.index(0, k_block_idx * kSFPairsPerKBlock), BLOCK_N, kChunkSFK);
                    notify<PIPE_MTE2, PIPE_MTE1>(kSFFull, sf_stage_idx);
                }

                if constexpr (!kDirectWeight) {
                    wait_intra_block(PIPE_MTE1, 0, kWeightReadyEventBase + l1_stage_idx);
                    wait_intra_block(PIPE_MTE1, 1, kWeightReadyEventBase + l1_stage_idx);
                }
                wait<PIPE_MTE2, PIPE_MTE1>(kL1Full, l1_stage_idx);

                auto l0a_tile = l0a[l0_stage_idx].as_mad_aligned(actual_m, BLOCK_K);
                auto l0b_tile = l0b[l0_stage_idx].as_mad_aligned(BLOCK_N, BLOCK_K);

                wait<PIPE_M, PIPE_MTE1>(kL0Empty, l0_stage_idx);
                copy_l1_to_l0a(l0a_tile, l1a[l1_stage_idx], 0, 0);
                copy_l1_to_l0b(l0b_tile, l1b[weight_stage], 0, 0);
                if (scale_block == 0)
                    wait<PIPE_MTE2, PIPE_MTE1>(kSFFull, sf_stage_idx);
                copy_l1_to_l0a_mx(l0a_tile, l1_sfa[sf_stage_idx], 0, sf_pair_idx, BLOCK_K);
                copy_l1_to_l0b_mx(l0b_tile, l1_sfb[sf_stage_idx], 0, sf_pair_idx, BLOCK_K);
                notify<PIPE_MTE1, PIPE_M>(kL0Full, l0_stage_idx);

                wait<PIPE_MTE1, PIPE_M>(kL0Full, l0_stage_idx);
                matmul_mx<BLOCK_K>(
                    l0c_tile, l0a_tile, l0b_tile, actual_m, BLOCK_N,
                    k_block_idx == kNumKBlocks - 1, k_block_idx == 0);
                notify<PIPE_M, PIPE_MTE1>(kL0Empty, l0_stage_idx);

                // Store the final accumulated tile directly from L0C to GM
                if (k_block_idx == kNumKBlocks - 1)
                    copy_l0c_to_gm(gm_d.index(m_idx, n_idx).ptr(),
                                   l0c_tile, actual_m, BLOCK_N, gm_d.stride_outer, kL2CtrlStoreCd);

                // Release L1 data and completed scale chunks
                if constexpr (!kDirectWeight) {
                    set_intra_block(PIPE_MTE1, 0, kWeightFreeEventBase + l1_stage_idx);
                    set_intra_block(PIPE_MTE1, 1, kWeightFreeEventBase + l1_stage_idx);
                }
                notify<PIPE_MTE1, PIPE_MTE2>(kL1Empty, l1_stage_idx);
                if (scale_block + 1 == kScaleBlocks) {
                    notify<PIPE_MTE1, PIPE_MTE2>(kSFEmpty, sf_stage_idx);
                    sf_stage_idx = (sf_stage_idx + 1) % kNumL1SFStages;
                }
            }
        }
        if constexpr (!kDirectWeight) {
            wait_intra_block(PIPE_MTE1, 0, kWeightDrainEvent);
            wait_intra_block(PIPE_MTE1, 1, kWeightDrainEvent);
        }
        wait<PIPE_M, PIPE_MTE1, kNumL0Stages>(kL0Empty);
        wait<PIPE_MTE1, PIPE_MTE2, kNumL1Stages>(kL1Empty);
        wait<PIPE_MTE1, PIPE_MTE2, kNumL1SFStages>(kSFEmpty);

        if constexpr (kDirectWeight) {
            // Both AIVs may now prestage the up-projection into the same L1 region.
            set_intra_block(PIPE_MTE1, 0, kDownL1Released);
            set_intra_block(PIPE_MTE1, 1, kDownL1Released);
        }

        // Publish QKV activations after every AIC finishes its stores
        asc_sync_inter_arrive(PIPE_FIX, 0);
        asc_sync_inter_wait(PIPE_FIX, 0);
        set_intra_block(PIPE_FIX, 0, kQKVReadyEvent);
        set_intra_block(PIPE_FIX, 1, kQKVReadyEvent);
    } else if constexpr (kDirectWeight) {
        wait_intra_block(PIPE_MTE3, subblock_idx, kDownL1Released);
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
    using Plan = QuerySchedule<SHAPE_N, BLOCK_N, kFullWorkers>;
    constexpr uint32_t kTailN = kFullWorkers ? SHAPE_N % (kNumAICores * BLOCK_N) / kNumAICores : 0;
    constexpr bool kHasTailWave = kTailN != 0;
    constexpr uint32_t BLOCK_K = 256, SHAPE_K = kQLoraDim, MAD_K = BLOCK_K / 2, kNumKBlocks = SHAPE_K / BLOCK_K;
    constexpr uint32_t MAD_M = BLOCK_N == 192 ? BLOCK_M / 2 : BLOCK_M;
    constexpr uint32_t MAD_N = BLOCK_N == 192 ? BLOCK_N : BLOCK_N / 2;
    // Large Q tiles traverse all columns in multiple passes.
    constexpr bool kStreamQ = kFullWorkers && !kSingleMBlock && BLOCK_M == 256;
    constexpr uint32_t kNumL0Stages = 2, kNumL1SFStages = 2;
    constexpr uint32_t kNumSFAStages = kSingleMBlock ? 1 : kNumL1SFStages;
    constexpr uint32_t kShapeSFK = SHAPE_K / MX_SF_DIVISOR;

    // Fit resident A and B tiles in L1
    constexpr uint32_t kNumMaxL1Stages = (L1SizeBytes - BLOCK_M * SHAPE_K - (BLOCK_M * kNumSFAStages + BLOCK_N * kNumL1SFStages) * kShapeSFK * sizeof(int16_t)) / (BLOCK_N * BLOCK_K);
    constexpr uint32_t kNumL1Stages = kNumMaxL1Stages < 4 ? kNumMaxL1Stages : 4;
    constexpr auto kL2CtrlA = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    constexpr auto kL2CtrlB = (kSingleMBlock || kStreamQ) ?
        asc_load_l2_cache_mode::NOTALLOC_KEEP : asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    constexpr auto kL2CtrlStoreCd = asc_store_l2_cache_mode::NOTALLOC_CLEAN;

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
        load_mx_scales<kShapeSFK, kL2CtrlB>(
            l1_sfb[0].addr, gm_sfb.index(Plan::kBegin + core_idx * BLOCK_N, 0), BLOCK_N, kShapeSFK);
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
                const uint32_t n_idx = Plan::column(n_base + core_idx * tile_n);
                const bool last_m = m_idx + BLOCK_M >= shape_m;
                const bool direct = Plan::kOverlap && last_m && n_base >= SHAPE_N - Plan::kDirectWaves * Plan::kWidth;
                const bool first_n = n_base == 0;

                for (uint32_t k_block_idx = 0; k_block_idx < kNumKBlocks; ++ k_block_idx) {
                    const uint32_t k_idx = k_block_idx * BLOCK_K;
                    if (m_idx == 0 and first_n and k_block_idx == 1)
                        asc_sync_inter_wait(PIPE_MTE2, 2);

                    // Load data from GM to L1
                    wait<PIPE_MTE1, PIPE_MTE2>(kL1Empty, l1_stage_idx);
                    if (direct) {
                        asc_set_gm2l1_nz_para((uint64_t{BLOCK_N} << 32) | (uint64_t{1} << 16) | 1);
                        asc_copy_gm2l1_nd2nz(l1b[l1_stage_idx].ptr(), gm_b.index(n_idx, k_idx).ptr(),
                                            SHAPE_K, kL2CtrlB, tile_n, BLOCK_K, 0, false);
                    }
                    if (first_n)
                        load_nz_activation<BLOCK_M, BLOCK_K>(
                            l1a[k_block_idx].addr, gm_a.index(k_idx, uint64_t(m_idx) * kDataBlockBytes).ptr(),
                            actual_m, uint64_t(shape_m) * kDataBlockBytes);
                    notify<PIPE_MTE2, PIPE_MTE1>(kL1Full, l1_stage_idx);

                    // Load first-block and remaining Q scales separately on the initial N tile
                    if (k_block_idx == 0) {
                        wait<PIPE_MTE1, PIPE_MTE2>(kSFEmpty, sf_stage_idx);
                        if (first_n)
                            load_mx_scales<kShapeSFK, kL2CtrlA>(
                                l1_sfa[m_sf_stage_idx].addr, gm_sfa_first.index(m_idx, 0), actual_m, kBlockSFK);
                        if (m_idx > 0 or not first_n)
                            load_mx_scales<kShapeSFK, kL2CtrlB>(
                                l1_sfb[sf_stage_idx].addr, gm_sfb.index(n_idx, 0), tile_n, kShapeSFK);
                        notify<PIPE_MTE2, PIPE_MTE1>(kSFFull, sf_stage_idx);
                    }
                    if (first_n and k_block_idx == 1) {
                        load_mx_scales<kShapeSFK, kL2CtrlA>(
                            l1_sfa[m_sf_stage_idx].offset_bytes(kBlockSFK * kDataBlockBytes).addr, gm_sfa_remaining.index(m_idx, 0), actual_m, kRemainingSFK);
                        notify<PIPE_MTE2, PIPE_MTE1>(kRemainingSFFull);
                    }

                    if (!direct && (MAD_N == BLOCK_N or tile_n < BLOCK_N)) {
                        wait_intra_block(PIPE_MTE1, 0, kWeightReadyEventBase + l1_stage_idx);
                        wait_intra_block(PIPE_MTE1, 1, kWeightReadyEventBase + l1_stage_idx);
                    }
                    wait<PIPE_MTE2, PIPE_MTE1>(kL1Full, l1_stage_idx);

                    for (uint32_t m_mad_idx = 0, cd_stage_idx = 0; m_mad_idx < actual_m; m_mad_idx += MAD_M) {
                        for (uint32_t n_mad_idx = 0; n_mad_idx < tile_n; n_mad_idx += MAD_N, ++ cd_stage_idx) {
                            // Wait for each subblock's weight half before its MAD
                            if (!direct and MAD_N < BLOCK_N and tile_n == BLOCK_N)
                                wait_intra_block(PIPE_MTE1, n_mad_idx / MAD_N, kWeightReadyEventBase + l1_stage_idx);
                            const auto mad_m = min(actual_m - m_mad_idx, MAD_M), mad_n = min(tile_n, MAD_N);
                            auto l0c_tile = l0c[cd_stage_idx].as_mad_aligned(mad_m, mad_n);

                            for (uint32_t k_mad_idx = 0, l0_stage_idx = 0; k_mad_idx < BLOCK_K; k_mad_idx += MAD_K, ++ l0_stage_idx) {
                                const auto sf_pair_idx = uint16_t((k_idx + k_mad_idx) / MX_SF_DIVISOR);
                                auto l0a_tile = l0a[l0_stage_idx].as_mad_aligned(mad_m, MAD_K);
                                auto l0b_tile = l0b[l0_stage_idx].as_mad_aligned(mad_n, MAD_K);

                                wait<PIPE_M, PIPE_MTE1>(kL0Empty, l0_stage_idx);
                                if (n_mad_idx == 0)
                                    copy_l1_to_l0a(l0a_tile, l1a[k_block_idx], m_mad_idx, k_mad_idx);
                                if (m_mad_idx == 0)
                                    copy_l1_to_l0b(l0b_tile, l1b[l1_stage_idx], n_mad_idx, k_mad_idx);

                                // Wait for scales only after issuing L0 data copies
                                if (k_block_idx == 0 and m_mad_idx == 0 and n_mad_idx == 0 and k_mad_idx == 0)
                                    wait<PIPE_MTE2, PIPE_MTE1>(kSFFull, sf_stage_idx);
                                if (first_n and k_block_idx == 1 and m_mad_idx == 0 and n_mad_idx == 0 and k_mad_idx == 0)
                                    wait<PIPE_MTE2, PIPE_MTE1>(kRemainingSFFull);
                                if (n_mad_idx == 0)
                                    copy_l1_to_l0a_mx(l0a_tile, l1_sfa[m_sf_stage_idx], m_mad_idx, sf_pair_idx, MAD_K);
                                if (m_mad_idx == 0)
                                    copy_l1_to_l0b_mx(l0b_tile, l1_sfb[sf_stage_idx], n_mad_idx, sf_pair_idx, MAD_K);
                                notify<PIPE_MTE1, PIPE_M>(kL0Full, l0_stage_idx);

                                wait<PIPE_MTE1, PIPE_M>(kL0Full, l0_stage_idx);
                                matmul_mx<MAD_K>(
                                    l0c_tile, l0a_tile, l0b_tile, mad_m, mad_n,
                                    k_block_idx == kNumKBlocks - 1 && k_mad_idx + MAD_K >= BLOCK_K,
                                    k_block_idx == 0 && k_mad_idx == 0);
                                notify<PIPE_M, PIPE_MTE1>(kL0Empty, l0_stage_idx);
                            }

                            // Store the final accumulated tile directly from L0C to GM
                            if (k_block_idx == kNumKBlocks - 1)
                                copy_l0c_to_gm(gm_d.index(m_idx + m_mad_idx, n_idx + n_mad_idx).ptr(),
                                               l0c_tile, mad_m, mad_n, gm_d.stride_outer, kL2CtrlStoreCd);
                        }
                    }

                    // Only vector-staged weights return an L1 credit to the AIVs.
                    if (!direct) {
                        set_intra_block(PIPE_MTE1, 0, kWeightFreeEventBase + l1_stage_idx);
                        set_intra_block(PIPE_MTE1, 1, kWeightFreeEventBase + l1_stage_idx);
                    }
                    notify<PIPE_MTE1, PIPE_MTE2>(kL1Empty, l1_stage_idx);
                    l1_stage_idx = (l1_stage_idx + 1) % kNumL1Stages;
                }
                notify<PIPE_MTE1, PIPE_MTE2>(kSFEmpty, sf_stage_idx);
                if (Plan::kOverlap && last_m && first_n)
                    signal_index_ready();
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
                    asc_copy_gm2ub_align(metadata, positions + row_base, num_rows * sizeof(int32_t));
                    asc_copy_gm2ub_align(metadata + kNumRows, slots + row_base, num_rows * sizeof(int32_t));
                    notify<PIPE_MTE2, PIPE_S>(kMetadataFull);
                    wait<PIPE_MTE2, PIPE_S>(kMetadataFull);
                    for (uint32_t row_idx = 0; row_idx < num_rows; ++ row_idx) {
                        const int32_t position = uint32_t(metadata[kNumRows + row_idx]) < num_slots ? metadata[row_idx] : 0;
                        asc_copy_gm2ub_align(Layout::kCosSin.ptr() + row_idx * kRopeDim, cos_sin + uint64_t(position) * kRopeDim, kRopeDim * sizeof(float));
                    }
                }
            };

            // Preload normalization weights, RoPE tables and first Q weight block before QKV arrives
            const uint32_t rows_per_worker = ceil_div(kSingleMBlock ? shape_m : BLOCK_M, workers);
            const uint32_t num_rows_per_core = kFullWorkers ? rows_per_worker : min(rows_per_worker, kNumRows);
            const uint32_t first_row = core_idx * num_rows_per_core;
            if (first_row < shape_m) {
                asc_copy_gm2ub_align(Layout::kNormWeight.ptr(), kIsQ ? qw : kw, kLatentDim * sizeof(bfloat16_t));
                load_rope(first_row, min(num_rows_per_core, shape_m - first_row));
            }
            prestage_q_weight<BLOCK_M, BLOCK_N, kL2CtrlB>(gm_b.ptr() + Plan::kBegin * kQLoraDim, core_idx, subblock_idx);

            // Transform QKV activations once every AIC finishes its stores
            wait_intra_block(PIPE_MTE2, subblock_idx, kQKVReadyEvent);
            if (first_row >= shape_m) {
                if constexpr (kIsQ && kFullWorkers)
                    set_intra_block(PIPE_MTE3, subblock_idx, kQFirstReadyEvent);
                prefetch_q_weight<BLOCK_N, kL2CtrlB>(gm_b.ptr() + Plan::kBegin * kQLoraDim, core_idx, subblock_idx);
            }

            for (uint32_t row_base = first_row; row_base < shape_m; row_base += workers * num_rows_per_core) {
                const uint32_t num_rows = min(num_rows_per_core, shape_m - row_base);
                if ((!kSingleMBlock || !kFullWorkers) && row_base > first_row)
                    load_rope(row_base, num_rows);

                // Load QKV activations and overlap second-block weight prefetch
                copy_gm_to_ub(Layout::kInput, qkv + uint64_t(row_base) * kQKVDim + (kIsQ ? 0 : kQLoraDim), num_rows,
                              kLatentDim * sizeof(bfloat16_t), kQKVDim * sizeof(bfloat16_t), kLatentDim * sizeof(bfloat16_t));
                notify<PIPE_MTE2, PIPE_V>(kTransformFull);
                if (row_base == first_row)
                    prefetch_q_weight<BLOCK_N, kL2CtrlB>(gm_b.ptr() + Plan::kBegin * kQLoraDim, core_idx, subblock_idx);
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
                        asc_copy_ub2gm_align(qa_sf + uint64_t(sf_begin) * shape_m + uint64_t(row_base) * slice_sf_k,
                                             reinterpret_cast<__ubuf__ int16_t*>(Layout::kSF.ptr() + kNumRows * sf_begin), 1,
                                             num_rows * slice_sf_k * sizeof(int16_t), asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 0, 0);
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
                            asc_copy_ub2gm_align(cache + offset_bytes, output,
                                                 1, kKVCacheSlotBytes, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                                                 kKVCacheSlotBytes, kKVCacheSlotBytes);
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
constexpr uint32_t kHeads = 64;
constexpr uint32_t kQWidth = kHeads * kKVLatentDim;
constexpr uint32_t kIndexedQWidth = kQWidth + 32 * 128;
constexpr float kEps = 1.0e-6f;
constexpr uint32_t kDownScaleOffset = kQKVDim * kHidden;
constexpr uint32_t kUpOffset = kDownScaleOffset + kQKVDim * (kHidden / 32);


namespace qkv_args {
#ifdef MHC_QKV
// The down projection uses the dead BF16 activation buffer. Its
// all-core FIX barrier precedes the writes to the latent buffers,
// so those can reuse the FP8 payload and its scale storage.
constexpr int kWeights = 9, kNorm = 10, kRope = 11, kRows = 12, kSlots = 13, kWindow = 14;
constexpr int kInput = 19, kDown = 20, kInputScale = 22, kQuery = 23;
constexpr int kLatent = kInput, kLatentScale = kInputScale;
#else
constexpr int kInput = 0, kInputScale = 1, kWeights = 2, kNorm = 3, kRope = 4, kRows = 5, kSlots = 6;
constexpr int kWindow = 7, kDown = 8, kLatent = 9, kLatentScale = 10, kQuery = 11;
#ifdef QKV_INDEXED
constexpr int kIndexQuery = 12, kIndexScale = 13, kTokens = 14;
#endif
#endif
}  // namespace qkv_args

__aicore__ inline __gm__ Tensor* tensor(__gm__ int64_t* args, uint32_t index) {
    return reinterpret_cast<__gm__ Tensor*>(args[index]);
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
    const uint32_t shape_m = query_desc->shapes[0];
    // Scale storage is contiguous [hidden / 64, pitch]; pitch can exceed logical M.
    const uint32_t x_sf_stride = scale_desc->shapes[1];
    constexpr uint32_t up_scale_offset = kUpOffset + QueryWidth * kQLoraDim;
    constexpr uint32_t gamma_offset = up_scale_offset + QueryWidth * (kQLoraDim / 32);
    __gm__ float8_e4m3_t* x = nullptr;
    __gm__ int16_t* x_sf = nullptr;
    __gm__ bfloat16_t* query = nullptr;
#if defined(__DAV_CUBE__)
    x = ptr<float8_e4m3_t>(args, qkv_args::kInput);
    x_sf = data<int16_t>(scale_desc);
    query = data<bfloat16_t>(query_desc);
#endif
    auto* weights = ptr<uint8_t>(args, qkv_args::kWeights);
    auto* wa = reinterpret_cast<__gm__ float8_e4m3_t*>(weights);
    auto* wa_sf = reinterpret_cast<__gm__ int16_t*>(weights + kDownScaleOffset);
    auto* wb = reinterpret_cast<__gm__ float8_e4m3_t*>(weights + kUpOffset);
    auto* wb_sf = reinterpret_cast<__gm__ int16_t*>(weights + up_scale_offset);
    auto* qw = reinterpret_cast<__gm__ bfloat16_t*>(weights + gamma_offset);
    auto* qkv_scratch = ptr<bfloat16_t>(args, qkv_args::kDown);
    __gm__ float8_e4m3_t* qa = nullptr;
    __gm__ int16_t* qa_sf = nullptr;
    if (lane == 0) {
        qa = ptr<float8_e4m3_t>(args, qkv_args::kLatent);
        qa_sf = ptr<int16_t>(args, qkv_args::kLatentScale);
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
        kw = ptr<bfloat16_t>(args, qkv_args::kNorm);
        rope_table = ptr<float>(args, qkv_args::kRope);
        rows = ptr<int32_t>(args, qkv_args::kRows);
        slots = ptr<int32_t>(args, qkv_args::kSlots);
        auto* cache_desc = tensor(args, qkv_args::kWindow);
        cache = data<uint8_t>(cache_desc);
        slots_per_page = cache_desc->shapes[1];
        num_slots = cache_desc->shapes[0] * slots_per_page;
        page_stride = cache_desc->strides[0];
    }
#endif
    qkv_projection<TileRows, SingleTile, FullWorkers>(x, wa, x_sf, wa_sf, qkv_scratch, shape_m, x_sf_stride, core, workers, lane);
    q_projection<QueryWidth, TileRows, SingleTile, FullWorkers>(
        qa, wb, qa_sf, wb_sf, query, shape_m, qkv_scratch, qw, kw, rope_table, rows, slots, cache,
        num_slots, slots_per_page, page_stride, kEps, 0.0f, core, workers, lane);
}
template<uint32_t QueryWidth, bool FullWorkers>
__aicore__ inline void dispatch_qkv(
    __gm__ int64_t* args, __gm__ Tensor* scale_desc, __gm__ Tensor* query_desc, uint32_t core, uint32_t workers, uint32_t lane
) {
#ifdef MHC_FIXED_ROWS
    constexpr uint32_t rows = MHC_FIXED_ROWS;
    if (query_desc->shapes[0] != rows)
        trap();
#else
    const uint32_t rows = query_desc->shapes[0];
#endif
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
    auto* scale_desc = tensor(args, qkv_args::kInputScale);
    auto* query_desc = tensor(args, qkv_args::kQuery);
#if defined(QKV_INDEXED)
    dispatch_qkv<kIndexedQWidth, FullWorkers>(args, scale_desc, query_desc, core, workers, lane);
#else
#ifdef MHC_QKV
    if (query_desc->shapes[1] != kQWidth)
        trap();
#else
    if (query_desc->shapes[1] == kIndexedQWidth) {
        dispatch_qkv<kIndexedQWidth, FullWorkers>(args, scale_desc, query_desc, core, workers, lane);
        return;
    }
#endif
    dispatch_qkv<kQWidth, FullWorkers>(args, scale_desc, query_desc, core, workers, lane);
#endif
}

}  // namespace

#if defined(QKV_INDEXED) && defined(__DAV_VEC__)
__aicore__ inline void publish_index_query(__gm__ int64_t* args, int worker, int workers) {
    auto* query = ptr<bfloat16_t>(args, qkv_args::kQuery) + kQWidth;
    auto* positions = ptr<int32_t>(args, qkv_args::kRows);
    auto* rope = ptr<float>(args, qkv_args::kRope);
    auto* payload = ptr<uint8_t>(args, qkv_args::kIndexQuery);
    auto* sf = tensor(args, qkv_args::kIndexScale);
    auto* scale_base = data<uint8_t>(sf);
    const int64_t scale_stride = sf->strides[0];
    const bool dense = sf->shapes[1] == 2;
    const int tokens = args[qkv_args::kTokens];
    constexpr int input_bytes = index_query::kHeadsPerGroup * 128 * sizeof(bfloat16_t);
    constexpr int output_bytes = index_query::kHeadsPerGroup * 64;

    set_atomic_none();
    set_mask_norm();
    set_vector_mask(-1, -1);
    const auto load = [&](int token, int head, __ubuf__ bfloat16_t* src,
                          __ubuf__ float* cosine, __ubuf__ float* sine) __aicore__ {
        auto* pos = positions + token;
        dcci(pos, cache_line_t::SINGLE_CACHE_LINE);
        const int32_t position = *pos;
        auto* angles = rope + (position < 0 ? 0 : position) * 64;
        constexpr auto read_mode = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
        asc_copy_gm2ub_align(src, query + token * kIndexedQWidth + head * 128, 1, input_bytes,
                              0, 0, false, read_mode, 0, input_bytes);
        asc_copy_gm2ub_align(cosine, angles, 1, 128, 0, 0, false, read_mode, 0, 128);
        asc_copy_gm2ub_align(sine, angles + 32, 1, 128, 0, 0, false, read_mode, 0, 128);
    };
    const auto store = [&](int row, __ubuf__ uint8_t* packed, __ubuf__ uint8_t* codes) __aicore__ {
        constexpr auto store_mode = asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM;
        asc_copy_ub2gm_align(payload + row * 64, packed, 1, output_bytes, store_mode, 0, output_bytes);
        if (dense) {
            // Plane 1 follows the live rows, even for a partially filled Decode batch.
            asc_copy_ub2gm_align(scale_base + row * scale_stride, codes, 2, 32, store_mode,
                                  tokens * 32 * scale_stride, 32);
        } else {
            asc_copy_ub2gm_align(scale_base + row * scale_stride, codes, 1, 64, store_mode, 0, 64);
        }
    };
    index_query::publish(tokens, worker, workers, dense, load, store);
}
#endif

#ifdef MHC_QKV
__aicore__ inline void project_query(__gm__ int64_t* args) {
#else
extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
#endif
    const auto core = get_block_idx(args);
#ifdef MHC_FIXED_ROWS
    constexpr uint32_t workers = kNumAICores;
#else
    const auto workers = get_block_num(args);
#endif
    const auto ctrl = get_ctrl();
    asc_init();
#if defined(__DAV_VEC__)
    const auto lane = get_sub_block_id(args);
#else
    constexpr uint32_t lane = 0;
#endif
    if (workers == kNumAICores)
        project<true>(args, core, workers, lane);
    else
        project<false>(args, core, workers, lane);
#ifdef QKV_INDEXED
#if defined(__DAV_CUBE__)
    // Reduced-core launches keep the original N order. Publish after the final store.
    if (workers != kNumAICores)
        qkv_device::signal_index_ready();
#else
    qkv_device::wait_intra_block(PIPE_MTE2, lane, qkv_device::kIndexReadyEvent);
    // Reuse the staging UB only once its weight transfers have drained.
    asc_sync_pipe(PIPE_ALL);
    publish_index_query(args, 2 * core + lane, 2 * workers);
#endif
#endif
    asc_sync_pipe(PIPE_ALL);
#if defined(__DAV_VEC__)
    constexpr uint64_t unit_loop = (uint64_t{1} << 21) | 1;
    set_loop_size_ubtoout(unit_loop);
    set_loop_size_outtoub(unit_loop);
#endif
    set_ctrl(ctrl);
}
#endif
