/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// AICore's text-only loader rejects allocated .rodata sections; disable
// device-side assert strings from asc_assert.h when compiling for AICore.
#if defined(__CCE_AICORE__) && !defined(NDEBUG)
#define NDEBUG
#endif
#define ASCENDC_DUMP 0
#define ASCENDC_TILING_KEY_VAR_IMPL 0
#include <utils/debug/asc_assert.h>

/*
 * Operation-private DeepSeek V4.1 MoE pipeline port.
 *
 * The MIT notice below applies only to sections marked "DeepSeek MIT port"
 * in this file. Those sections are adapted from
 * https://github.com/deepseek-ai/DeepGEMM-Ascend at revision
 * fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7.
 * Sections marked "PyPTO adapter" retain the CANN Open Software License
 * Agreement Version 2.0 and are outside this MIT notice's scope.
 *
 * MIT License
 *
 * Copyright (c) 2026 DeepSeek
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

// BEGIN DeepSeek MIT port: include/deep_gemm/ascend.hpp

#include <c_api/asc_simd.h>
// BEGIN DeepSeek MIT port: include/deep_gemm/common.hpp

#ifdef __CLION_IDE__
#define __CCE_STUB_DISABLE_ADDRESS_SPACE_QUALIFIERS__
#define __CCE_STUB_USE_LOCAL_WRAPPER__
#define __CCE_AICORE_SUPPORT_SIMT__
#define __clang__
#include <cce_stubs/cce_stubs.h>
#endif

#include <cstdint>
#include <type_traits>
#include <utility>

#ifndef __CCE__
#define __aicore__
#define __gm__
#endif

#ifdef __CLION_IDE__
#define DG_IS_AIC constexpr (true)
#define DG_IS_AIV constexpr (true)
#else
#define DG_IS_AIC ASCEND_IS_AIC
#define DG_IS_AIV ASCEND_IS_AIV
#endif

namespace deep_gemm {

#ifdef __CCE__
template <typename T1, typename T2>
__aicore__ __attribute__((always_inline)) inline constexpr auto ceil_div(T1 a, T2 b) -> decltype(a + b) { return (a + b - 1) / b; }

template <typename T1, typename T2>
__aicore__ __attribute__((always_inline)) inline constexpr auto align(T1 a, T2 b) -> decltype(a + b) { return (a + b - 1) / b * b; }

namespace simt {

template <typename T1, typename T2>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline constexpr auto ceil_div(T1 a, T2 b) -> decltype(a + b) { return (a + b - 1) / b; }

template <typename T1, typename T2>
__simt_callee__ __aicore__ __attribute__((always_inline)) inline constexpr auto align(T1 a, T2 b) -> decltype(a + b) { return simt::ceil_div(a, b) * b; }

} // namespace simt
#endif

template <typename T1, typename T2>
__aicore__ __attribute__((always_inline)) inline constexpr auto aligned(T1 a, T2 b) -> decltype(a + b) { return (a + b - 1) / b * b; }

// Ascend 950DT core topology
inline constexpr uint32_t kNumAICores = 32;
inline constexpr uint32_t kNumAIVs = 2 * kNumAICores;
inline constexpr uint32_t kNumLocalityDomains = 2;
inline constexpr uint32_t kNumAICoresPerDomain = kNumAICores / kNumLocalityDomains;

template <bool kFullTopology>
struct CoreTopology {
    static constexpr uint32_t kMinCores = kFullTopology ? kNumAICores : 1;
    uint32_t active_cores;

    constexpr __aicore__ uint32_t cores() const {
        return kFullTopology ? kNumAICores : active_cores;
    }

    constexpr __aicore__ uint32_t vectors() const {
        return 2 * cores();
    }

    constexpr __aicore__ uint32_t domains() const {
        return kFullTopology ? kNumLocalityDomains : 1u;
    }

    constexpr __aicore__ uint32_t cores_per_domain() const {
        return kFullTopology ? kNumAICoresPerDomain : active_cores;
    }
};

inline constexpr uint32_t L1SizeBytes = 512 * 1024;
inline constexpr uint32_t L0ASizeBytes = 64 * 1024;
inline constexpr uint32_t L0BSizeBytes = 64 * 1024;
inline constexpr uint32_t L0CSizeBytes = 256 * 1024;
inline constexpr uint32_t UBSizeBytes = 256 * 1024;
inline constexpr uint32_t kDataBlockBytes = 32;
inline constexpr uint32_t kDCacheLineBytes = 64;
inline constexpr uint32_t kL2SectorBytes = 128;
inline constexpr uint32_t kNumPipeEvents = 8;

inline constexpr uint32_t FRAC_MN = 16;
inline constexpr uint32_t MX_ADDR_DIV = 16;
inline constexpr uint32_t MX_SF_DIVISOR = 64;

#ifdef __CCE__
template <typename T>
__aicore__ constexpr bool is_fp4() { return std::is_same_v<T, float4_e2m1x2_t>; }

template <typename T>
__aicore__ constexpr uint32_t get_frac_k() {
    if constexpr (is_fp4<T>()) {
        return 64;
    } else {
        return 32 / sizeof(T);
    }
}
#endif

enum class Major : uint8_t { K, MN };

__aicore__ constexpr bool is_k_major(Major m) { return m == Major::K; }
__aicore__ constexpr bool is_mn_major(Major m) { return m == Major::MN; }

#ifndef __CCE__
enum class asc_load_l2_cache_mode : uint8_t {
    NORMAL_FIRST_VICTIM = 0,
    NORMAL_LAST_VICTIM = 1,
    NORMAL_PERSISTENT = 2,
    NOTALLOC_KEEP = 4,
    NOTALLOC_CLEAN = 5,
    NOTALLOC_DROP = 6,
};

enum class asc_store_l2_cache_mode : uint8_t {
    NORMAL_FIRST_VICTIM = 0,
    NORMAL_LAST_VICTIM = 1,
    NORMAL_PERSISTENT = 2,
    NOTALLOC_CLEAN = 4,
};
#endif

template <typename T, Major kMajor = Major::K>
struct gm_ptr {
    uintptr_t addr;
    uint64_t stride_outer;

    constexpr __aicore__ gm_ptr(uint64_t stride_outer, uintptr_t addr) :
        addr(addr), stride_outer(stride_outer) {}

#ifdef __CCE__
    template <typename dst_dtype_t = T>
    __aicore__ __gm__ dst_dtype_t* ptr() const {
        return reinterpret_cast<__gm__ dst_dtype_t*>(addr);
    }
#endif
};

} // namespace deep_gemm
// END DeepSeek MIT port: include/deep_gemm/common.hpp

// BEGIN DeepSeek MIT port: include/deep_gemm/ascend/tile_ptr.hpp

namespace deep_gemm {

template <typename T, typename dst_t> struct cvt_pointee { using type = dst_t*; };
template <typename T, typename dst_t> struct cvt_pointee<__gm__ T*, dst_t> { using type = __gm__ dst_t*; };
template <typename T, typename dst_t> struct cvt_pointee<__cbuf__ T*, dst_t> { using type = __cbuf__ dst_t*; };
template <typename T, typename dst_t> struct cvt_pointee<__ca__ T*, dst_t> { using type = __ca__ dst_t*; };
template <typename T, typename dst_t> struct cvt_pointee<__cb__ T*, dst_t> { using type = __cb__ dst_t*; };
template <typename T, typename dst_t> struct cvt_pointee<__cc__ T*, dst_t> { using type = __cc__ dst_t*; };
template <typename T, typename dst_t> struct cvt_pointee<__ubuf__ T*, dst_t> { using type = __ubuf__ dst_t*; };
template <typename ptr_t, typename dst_t>
using cvt_pointee_t = typename cvt_pointee<ptr_t, dst_t>::type;

template <typename ptr_t, typename elem_t, Major MAJOR = Major::K>
struct operand_ptr {
    uintptr_t addr;
    const uint64_t shape_mn, shape_k;
    static constexpr Major major = MAJOR;

    using dtype_t = elem_t;
    static constexpr uint32_t k_per_slot = is_fp4<dtype_t>() ? 2u : 1u;

    constexpr __aicore__ operand_ptr(uint64_t shape_mn, uint64_t shape_k, uintptr_t addr = 0) :
        addr(addr), shape_mn(shape_mn), shape_k(shape_k) {}

    template <typename dst_dtype_t = dtype_t>
    __aicore__ cvt_pointee_t<ptr_t, dst_dtype_t> ptr() const {
        return reinterpret_cast<cvt_pointee_t<ptr_t, dst_dtype_t>>(addr);
    }

    constexpr __aicore__ uint64_t size_per_stage() const { return shape_mn * shape_k / k_per_slot * sizeof(dtype_t); }
    constexpr __aicore__ uintptr_t offset(uint32_t n) const { return addr + n * size_per_stage(); }
    constexpr __aicore__ operand_ptr<ptr_t, elem_t, MAJOR> operator[](uint32_t i) const {
        operand_ptr<ptr_t, elem_t, MAJOR> r = *this;
        r.addr = offset(i);
        return r;
    }

    constexpr __aicore__ operand_ptr<ptr_t, elem_t, MAJOR> offset_bytes(uint64_t bytes) const {
        operand_ptr<ptr_t, elem_t, MAJOR> r = *this;
        r.addr += bytes;
        return r;
    }

    constexpr __aicore__ operand_ptr<ptr_t, elem_t, MAJOR> as_mad_aligned(uint64_t shape_mn, uint64_t shape_k) const {
        constexpr auto FRAC_K = get_frac_k<dtype_t>();
        return operand_ptr<ptr_t, elem_t, MAJOR>(aligned(shape_mn, FRAC_MN), aligned(shape_k, FRAC_K), addr);
    }
};

template <typename ptr_t, typename elem_t>
struct result_ptr {
    uintptr_t addr;
    const uint64_t shape_m, shape_n;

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

    constexpr __aicore__ result_ptr<ptr_t, elem_t> offset_nz_m(uint32_t m) const {
        static_assert(std::is_same_v<ptr_t, __cc__ elem_t*>);
        result_ptr<ptr_t, elem_t> r = *this;
        r.addr += m * FRAC_MN * sizeof(dtype_t);
        return r;
    }

    constexpr __aicore__ result_ptr<ptr_t, elem_t> as_mad_aligned(uint64_t shape_m, uint64_t shape_n) const {
        return result_ptr<ptr_t, elem_t>(aligned(shape_m, FRAC_MN), aligned(shape_n, FRAC_MN), addr);
    }
};

template <typename T, Major M = Major::K> using l1_ptr = operand_ptr<__cbuf__ T*, T, M>;
template <typename T> using l0a_ptr = operand_ptr<__ca__ T*, T>;
template <typename T> using l0b_ptr = operand_ptr<__cb__ T*, T>;
template <typename T> using l0c_ptr = result_ptr<__cc__ T*, T>;
template <typename T> using ub_ptr = result_ptr<__ubuf__ T*, T>;

} // namespace deep_gemm
// END DeepSeek MIT port: include/deep_gemm/ascend/tile_ptr.hpp

// BEGIN DeepSeek MIT port: include/deep_gemm/ascend/copy.hpp

namespace deep_gemm {

__aicore__ inline void set_l0c_nz2dn(uint64_t src_matrix_elems, uint64_t dst_matrix_elems) {
    asc_set_l0c2gm_nz2nd(1, src_matrix_elems / FRAC_MN, dst_matrix_elems);
    asc_set_l0c2gm_channel_para(static_cast<uint64_t>(1) << 48);
}

__aicore__ inline void set_mte2_nz(
    uint16_t num_batch, uint16_t dst_nz_n_stride, uint16_t dst_nz_c0_stride,
    uint16_t dst_batch_stride_blocks = 0
) {
    asc_set_gm2l1_nz_para(static_cast<uint64_t>(num_batch) | (static_cast<uint64_t>(dst_nz_n_stride) << 16) |
                          (static_cast<uint64_t>(dst_nz_c0_stride) << 32) |
                          (static_cast<uint64_t>(dst_batch_stride_blocks) << 48));
}

template <typename dtype_t>
__aicore__ inline void copy_ub_to_gm(
    __gm__ dtype_t* dst_ptr, __ubuf__ dtype_t* src_ptr,
    uint64_t shape_m, uint64_t shape_n,
    uint64_t dst_stride_bytes,
    asc_store_l2_cache_mode l2_ctrl = asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM
) {
    asc_copy_ub2gm_align(dst_ptr, src_ptr,
                         shape_m,
                         shape_n * sizeof(dtype_t),
                         l2_ctrl,
                         dst_stride_bytes,
                         shape_n * sizeof(dtype_t));
}

template <typename T>
__aicore__ inline void copy_gm_to_ub(
    ub_ptr<T> dst, __gm__ T* src,
    uint32_t n_rows, uint32_t n_cols_bytes,
    uint64_t src_stride_bytes, uint32_t dst_stride_bytes,
    asc_load_l2_cache_mode l2_ctrl = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
    uint8_t right_padding = 0,
    bool enable_constant_pad = false
) {
    asc_copy_gm2ub_align(dst.ptr(), src, n_rows, n_cols_bytes, 0, right_padding, enable_constant_pad, l2_ctrl,
                         src_stride_bytes, dst_stride_bytes);
}

template <typename dtype_t>
__aicore__ inline void copy_gm_to_ub(
    __ubuf__ dtype_t* dst_ptr, __gm__ dtype_t* src_ptr,
    uint64_t shape_m, uint64_t shape_n,
    uint64_t src_stride_bytes,
    asc_load_l2_cache_mode l2_ctrl = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM
) {
    asc_copy_gm2ub_align(dst_ptr, src_ptr,
                         shape_m,
                         shape_n * sizeof(dtype_t),
                         0,
                         0,
                         false,
                         l2_ctrl,
                         src_stride_bytes,
                         shape_n * sizeof(dtype_t));
}

template <typename T>
__aicore__ inline void copy_gm_to_ub(
    ub_ptr<T> dst, __gm__ T* src,
    uint64_t src_stride_bytes,
    asc_load_l2_cache_mode l2_ctrl = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM
) {
    asc_copy_gm2ub_align(dst.ptr(), src,
                         dst.shape_m,
                         dst.shape_n * sizeof(T),
                         0,
                         0,
                         false,
                         l2_ctrl,
                         src_stride_bytes,
                         dst.shape_n * sizeof(T));
}

template <bool kSrcIsNZ = false, typename T, Major M>
__aicore__ inline void copy_gm_to_l1(
    l1_ptr<T, M> dst, gm_ptr<T, M> src,
    uint32_t actual_mn, uint32_t actual_k,
    asc_load_l2_cache_mode l2_ctrl = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
    uint16_t num_batch = 1, uint16_t dst_batch_stride_blocks = 0,
    uint64_t src_batch_stride_bytes = 0
) {
    constexpr uint32_t pack_factor = is_fp4<T>() ? 2 : 1;
    using copy_dtype_t = std::conditional_t<is_fp4<T>(), int8_t, T>;
    if constexpr (kSrcIsNZ) {
        static_assert(M == Major::K, "Direct NZ copy requires K-major GM storage");
        const uint32_t page_size = dst_batch_stride_blocks;
        const uint32_t num_fragments = actual_k / (32 * pack_factor);
        asc_set_gm2l1_loop_size(num_batch, 1);
        asc_set_gm2l1_loop1_stride(src_batch_stride_bytes, page_size * 32);
        asc_set_gm2l1_loop2_stride(0, 0);
        asc_copy_gm2l1_align(dst.template ptr<uint8_t>(), src.template ptr<uint8_t>(), num_fragments, actual_mn * 32, 0,
                             0, false, l2_ctrl, page_size * 32, dst.shape_mn * 32);
    } else if constexpr (M == Major::K) {
        set_mte2_nz(num_batch, 1, dst.shape_mn, dst_batch_stride_blocks);
        asc_copy_gm2l1_nd2nz(dst.template ptr<copy_dtype_t>(), src.template ptr<copy_dtype_t>(),
                             src.stride_outer * sizeof(T), l2_ctrl, actual_mn, actual_k / pack_factor,
                             src_batch_stride_bytes, false);
    } else {
        set_mte2_nz(num_batch, 1, dst.shape_k, dst_batch_stride_blocks);
        asc_copy_gm2l1_nd2nz(dst.template ptr<copy_dtype_t>(), src.template ptr<copy_dtype_t>(),
                             src.stride_outer * sizeof(T), l2_ctrl, actual_k, actual_mn / pack_factor,
                             src_batch_stride_bytes, false);
    }
}

template <typename T, Major M>
__aicore__ inline void copy_l1_to_l0a(l0a_ptr<T> dst, l1_ptr<T, M> src, uint64_t mn_idx, uint64_t k_idx) {
    constexpr uint32_t FRAC_K = get_frac_k<T>();
    if constexpr (M == Major::K) {
        asc_copy_l12l0a(dst.ptr(), src.ptr(), mn_idx / FRAC_MN, k_idx / FRAC_K, dst.shape_mn / FRAC_MN,
                        dst.shape_k / FRAC_K, src.shape_mn / FRAC_MN, dst.shape_mn / FRAC_MN);
    } else {
        uint32_t m_step = dst.shape_k / FRAC_MN;
        if constexpr (sizeof(T) == 1) m_step = (m_step + 1) / 2 * 2;
        asc_copy_l12l0a_transpose(dst.ptr(), src.ptr(), k_idx / FRAC_MN, mn_idx / FRAC_K, m_step,
                                  ceil_div(dst.shape_mn, FRAC_K), src.shape_k / FRAC_MN, dst.shape_mn / FRAC_MN);
    }
}

template <typename T, Major M>
__aicore__ inline void copy_l1_to_l0b(l0b_ptr<T> dst, l1_ptr<T, M> src, uint64_t mn_idx, uint64_t k_idx) {
    constexpr uint32_t FRAC_K = get_frac_k<T>();
    if constexpr (M == Major::K) {
        asc_copy_l12l0b(dst.ptr(), src.ptr(), mn_idx / FRAC_MN, k_idx / FRAC_K, dst.shape_mn / FRAC_MN,
                        dst.shape_k / FRAC_K, src.shape_mn / FRAC_MN, dst.shape_mn / FRAC_MN);
    } else {
        uint32_t m_step = dst.shape_k / FRAC_MN;
        if constexpr (sizeof(T) == 1) m_step = (m_step + 1) / 2 * 2;
        asc_copy_l12l0b_transpose(dst.ptr(), src.ptr(), k_idx / FRAC_MN, mn_idx / FRAC_K, m_step,
                                  ceil_div(dst.shape_mn, FRAC_K), src.shape_k / FRAC_MN, dst.shape_mn / FRAC_MN);
    }
}

template <bool kSrcIsNZ = false, Major M>
__aicore__ inline void copy_gm_to_l1_mx(
    l1_ptr<int16_t> dst, gm_ptr<int16_t, M> src,
    uint32_t mn_elems, uint32_t sf_pairs,
    asc_load_l2_cache_mode l2_ctrl = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
    uint16_t num_batch = 1, uint16_t dst_batch_stride_blocks = 0,
    uint64_t src_batch_stride_bytes = 0
) {
    if constexpr (kSrcIsNZ) {
        const uint32_t page_bytes = dst_batch_stride_blocks * 32;
        const uint32_t valid_bytes = ceil_div(mn_elems, FRAC_MN) * sf_pairs * 32;
        asc_set_gm2l1_loop_size(1, 1);
        asc_set_gm2l1_loop1_stride(0, 0);
        asc_set_gm2l1_loop2_stride(0, 0);
        asc_copy_gm2l1_align(dst.ptr(), src.ptr(), num_batch, valid_bytes, 0, 0, false, l2_ctrl, src_batch_stride_bytes,
                             page_bytes);
    } else {
        set_mte2_nz(num_batch, 1, dst.shape_k, dst_batch_stride_blocks);
        if constexpr (M == Major::K) {
            asc_copy_gm2l1_dn2nz(dst.ptr(), src.ptr(),
                                 src.stride_outer * sizeof(int16_t),
                                 l2_ctrl,
                                 sf_pairs,
                                 mn_elems,
                                 src_batch_stride_bytes,
                                 false);
        } else {
            asc_copy_gm2l1_nd2nz(dst.ptr(), src.ptr(),
                                 src.stride_outer * sizeof(int16_t),
                                 l2_ctrl,
                                 sf_pairs,
                                 mn_elems,
                                 src_batch_stride_bytes,
                                 false);
        }
    }
}

template <typename T>
__aicore__ inline void copy_l1_to_l0a_mx(
    l0a_ptr<T> l0a, l1_ptr<int16_t> sf_l1,
    uint64_t m_idx, uint16_t k_idx,
    uint32_t eff_k = 0
) {
    uint16_t sf_pairs = (eff_k ? eff_k : l0a.shape_k) / MX_SF_DIVISOR;
    asc_copy_l12l0a_mx(l0a.addr / MX_ADDR_DIV, sf_l1.ptr<fp8_e8m0_t>(),
                       m_idx / FRAC_MN,
                       k_idx,
                       l0a.shape_mn / FRAC_MN,
                       sf_pairs,
                       sf_l1.shape_k,
                       sf_pairs);
}

template <typename T>
__aicore__ inline void copy_l1_to_l0b_mx(
    l0b_ptr<T> l0b, l1_ptr<int16_t> sf_l1,
    uint64_t m_idx, uint16_t k_idx,
    uint32_t eff_k = 0
) {
    uint16_t sf_pairs = (eff_k ? eff_k : l0b.shape_k) / MX_SF_DIVISOR;
    asc_copy_l12l0b_mx(l0b.addr / MX_ADDR_DIV, sf_l1.ptr<fp8_e8m0_t>(),
                       m_idx / FRAC_MN,
                       k_idx,
                       l0b.shape_mn / FRAC_MN,
                       sf_pairs,
                       sf_l1.shape_k,
                       sf_pairs);
}

template <typename T, typename ST = float>
constexpr __aicore__ asc_quant_mode infer_quant_mode(bool scalar = false) {
    if constexpr (std::is_same_v<ST, float>) {
        if constexpr (std::is_same_v<T, float>) {
            return asc_quant_mode::NoQuant;
        } else if constexpr (std::is_same_v<T, bfloat16_t>) {
            return asc_quant_mode::F322BF16;
        } else if constexpr (std::is_same_v<T, half>) {
            return asc_quant_mode::F322F16;
        } else if constexpr (std::is_same_v<T, float8_e4m3_t>) {
            return scalar ? asc_quant_mode::QF322FP8_PRE : asc_quant_mode::VQF322FP8_PRE;
        } else {
            static_assert(!std::is_same_v<T, T>, "Unsupported quantization type");
        }
    } else {
        static_assert(!std::is_same_v<ST, ST>, "Unsupported source quantization type");
    }
}

template <typename T, typename ST>
__aicore__ inline void copy_l0c_to_ub(
    ub_ptr<T> dst, l0c_ptr<ST> src,
    uint32_t m_elems, uint32_t n_elems,
    asc_dual_dst_mode dual_dst_ctrl,
    uint32_t dst_subblock_id = 0,
    asc_quant_mode quant_mode = infer_quant_mode<T, ST>(),
    bool relu = false,
    bool transpose_out = false,
    asc_unit_flag_mode unit_flag = asc_unit_flag_mode::ENABLE_UPDATE
) {
    if (transpose_out) {
        set_l0c_nz2dn(src.shape_m * src.shape_n, static_cast<uint64_t>(n_elems) * dst.shape_n);
    } else {
        asc_set_l0c2gm_nz2nd(1, 0, 0);
    }
    asc_copy_l0c2ub(dst.ptr(), src.ptr(), n_elems, m_elems, dst.shape_n, src.shape_m, dst_subblock_id, dual_dst_ctrl,
                    unit_flag, quant_mode, relu ? asc_relu_pre_mode::NORMAL : asc_relu_pre_mode::NONE, false,
                    !transpose_out, transpose_out, false);
}

template <typename T, typename ST>
__aicore__ inline void copy_l0c_to_gm(
    __gm__ T* dst, l0c_ptr<ST> src,
    uint32_t m_elems, uint32_t n_elems,
    uint64_t dst_stride_elems,
    asc_store_l2_cache_mode l2_ctrl = asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
    asc_quant_mode quant_mode = infer_quant_mode<T, ST>(),
    bool relu = false,
    bool transpose_out = false,
    asc_unit_flag_mode unit_flag = asc_unit_flag_mode::ENABLE_UPDATE
) {
    if (transpose_out) {
        set_l0c_nz2dn(src.shape_m * src.shape_n, static_cast<uint64_t>(n_elems) * dst_stride_elems);
    } else {
        asc_set_l0c2gm_nz2nd(1, 0, 0);
    }
    asc_copy_l0c2gm(dst, src.ptr(), n_elems, m_elems, dst_stride_elems, src.shape_m, l2_ctrl, unit_flag, quant_mode,
                    relu ? asc_relu_pre_mode::NORMAL : asc_relu_pre_mode::NONE, false, !transpose_out, transpose_out,
                    false);
}

template <typename T>
__aicore__ inline void copy_ub_to_gm(
    __gm__ T* dst, ub_ptr<T> src,
    uint32_t n_rows, uint32_t n_cols,
    uint64_t dst_stride_bytes,
    asc_store_l2_cache_mode l2_ctrl = asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM
) {
    asc_copy_ub2gm_align(dst, src.ptr(), n_rows, n_cols * sizeof(T), l2_ctrl, dst_stride_bytes,
                         src.shape_n * sizeof(T));
}

template <typename TA, typename TB, typename TC>
__aicore__ inline void mad(l0c_ptr<TC> l0c, l0a_ptr<TA> l0a, l0b_ptr<TB> l0b,
                           uint32_t shape_m, uint32_t shape_n, uint32_t shape_k,
                           asc_unit_flag_mode unit_flag, bool clear_C = false) {
    if constexpr (sizeof(TA) == 1 || sizeof(TB) == 1) {
        asc_mmad_mx(l0c.ptr(), l0a.ptr(), l0b.ptr(), shape_m, shape_k, shape_n, static_cast<uint8_t>(unit_flag), true,
                    false, clear_C);
    } else {
        asc_mmad(l0c.ptr(), l0a.ptr(), l0b.ptr(), shape_m, shape_k, shape_n, static_cast<uint8_t>(unit_flag), true,
                 false, clear_C);
    }
}

} // namespace deep_gemm
// END DeepSeek MIT port: include/deep_gemm/ascend/copy.hpp

// BEGIN DeepSeek MIT port: include/deep_gemm/ascend/sync.hpp

namespace deep_gemm {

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
    if ASCEND_IS_AIV {
        asc_sync_intra_wait(pipe, flag_id & 0xf);
    } else {
        asc_sync_intra_wait(pipe, ((subblock_id & 1) << 4) | (flag_id & 0xf));
    }
}

template <uint32_t kSubblock>
struct IntraBlockEvent {
    uint32_t base;
};

template <pipe_t kPipe, uint32_t kSubblock, uint32_t kNumStages = 1>
__aicore__ __forceinline__ void notify_intra_block(IntraBlockEvent<kSubblock> event, uint32_t stage_idx = 0) {
    #pragma unroll
    for (uint32_t i = 0; i < kNumStages; ++i)
        set_intra_block(kPipe, kSubblock, event.base + stage_idx + i);
}

template <pipe_t kPipe, uint32_t kSubblock, uint32_t kNumStages = 1>
__aicore__ __forceinline__ void wait_intra_block(IntraBlockEvent<kSubblock> event, uint32_t stage_idx = 0) {
    #pragma unroll
    for (uint32_t i = 0; i < kNumStages; ++i)
        wait_intra_block(kPipe, kSubblock, event.base + stage_idx + i);
}

} // namespace deep_gemm
// END DeepSeek MIT port: include/deep_gemm/ascend/sync.hpp

// END DeepSeek MIT port: include/deep_gemm/ascend.hpp

// BEGIN DeepSeek MIT port: include/deep_gemm/layout/sym_buffer.hpp

namespace deep_gemm::layout {

constexpr uint32_t kNumMaxRanks = 1u << 8;

template <uint32_t kNumRanks = kNumMaxRanks>
struct SymBuffer {
    int64_t base;
    uint32_t rank_idx;
    int64_t offsets[kNumMaxRanks];

    static_assert(kNumRanks <= kNumMaxRanks);
    SymBuffer() = default;

#if defined(__CCE__) || defined(__CLION_IDE__)
    template <typename ptr_t = __gm__ void*>
    constexpr __aicore__ __attribute__((always_inline)) ptr_t get_base_ptr() const {
        return __builtin_bit_cast(ptr_t, static_cast<uint64_t>(base));
    }

    template <typename ptr_t, typename offset_ptr_t>
    static constexpr __aicore__ __attribute__((always_inline)) ptr_t map(ptr_t ptr, uint32_t dst_rank_idx, offset_ptr_t offsets) {
        if constexpr (kNumRanks == 1)
            return ptr;
        const uint64_t address = __builtin_bit_cast(uint64_t, ptr) + offsets[dst_rank_idx];
        return __builtin_bit_cast(ptr_t, address);
    }

    template <typename ptr_t>
    constexpr __aicore__ __attribute__((always_inline)) ptr_t map(ptr_t ptr, uint32_t dst_rank_idx) const {
        return map(ptr, dst_rank_idx, offsets);
    }
#endif
};

} // namespace deep_gemm::layout
// END DeepSeek MIT port: include/deep_gemm/layout/sym_buffer.hpp

// BEGIN DeepSeek MIT port: include/deep_gemm/layout/mega_moe.hpp

namespace deep_gemm::mega_moe::layout {

constexpr uint32_t BLOCK_M = 256, BLOCK_N = 256;
constexpr uint32_t kRingAlignment = 16;
#if defined(MOE_PREFILL_ROWS)
constexpr uint32_t kNumCompletionMBlocks = 1;
#else
constexpr uint32_t kNumCompletionMBlocks = kRingAlignment;
#endif
static_assert(kRingAlignment % kNumCompletionMBlocks == 0);
constexpr uint32_t kNumProgressShards = 4;
constexpr uint8_t kMetadataPrefixesReady = 1, kMetadataComplete = 2;
constexpr uint32_t kNumMaxExperts = 1024, kNumMaxLocalExperts = 512;
constexpr uint32_t kMaxNumRanks = 8;
// Retain the workspace ABI. Each writer and each reader must use
// the same subset of the four progress counters.
#if defined(MEGA_MHC_FFN)
// The complete shared input fits in a single half-height A slot.
constexpr bool kShortDecode = kFfnRows <= BLOCK_M / 2 && kFfnTopK == 6;
constexpr uint32_t kUpdateShards = kShortDecode && kFfnPeers >= 4 ? 2 : kNumProgressShards;
#else
constexpr bool kShortDecode = false;
constexpr uint32_t kUpdateShards = kNumProgressShards;
#endif
#if defined(MOE_PREFILL_ROWS)
constexpr uint32_t kMaxTokensPerRank = MOE_PREFILL_ROWS;
#else
constexpr uint32_t kMaxTokensPerRank = 8192;
#endif
// A full 256-request decode verifies four rows per request. Keep this
// bound common to Cube scheduling, vector dispatch and the combine mask.
constexpr uint32_t kLowLatencyTokenLimit = 1024;
static_assert(kMaxTokensPerRank > 0 && kMaxTokensPerRank % 16 == 0);
constexpr uint32_t kV41NumSharedExperts = 1;
constexpr uint32_t kV41Hidden = 5120;
constexpr uint32_t kV41IntermediateHidden = 2304;

using deep_gemm::layout::SymBuffer;

constexpr uint64_t kNumBufferAlignmentBytes = 512;
constexpr uint32_t kNumDispatchThreads = 512;

constexpr uint32_t kCountArrivalBit = 1u << 24;
constexpr uint32_t kCountValueMask = kCountArrivalBit - 1;
constexpr uint32_t kRecordArrivalBit = 1u << 31;

enum ProgressStage : uint32_t {
    kDispatched,
    kLinear1Ready,
    kLinear2Ready,
    kCombineSent,
    kNumProgressStages
};

template <typename lhs_t, typename rhs_t>
static constexpr __aicore__ auto ceil_div(lhs_t value, rhs_t divisor) -> decltype(value + divisor) {
    return (value + divisor - 1) / divisor;
}

template <uint32_t kNumTopk>
struct TopkField {
    static constexpr uint32_t num_topk = kNumTopk;
    constexpr __aicore__ __attribute__((always_inline)) TopkField(uint32_t = kNumTopk) {}
};

template <>
struct TopkField<0> {
    uint32_t num_topk;
    constexpr __aicore__ __attribute__((always_inline)) TopkField(uint32_t value) : num_topk(value) {}
};

template <uint32_t kNumTopk>
struct Config : TopkField<kNumTopk> {
    using TopkField<kNumTopk>::num_topk;
    uint32_t num_ranks;
    uint32_t num_experts;
    static constexpr uint32_t num_shared_experts = kV41NumSharedExperts;
    uint32_t num_max_tokens_per_rank;
    static constexpr uint32_t hidden = kV41Hidden;
    static constexpr uint32_t intermediate_hidden = kV41IntermediateHidden;

    static constexpr uint32_t shared_intermediate_hidden = num_shared_experts * intermediate_hidden;
    static constexpr uint32_t num_input_sf_pairs = hidden / MX_SF_DIVISOR;

    uint32_t local_experts;
    uint32_t local_experts_magic;
    uint32_t routed_m_tile_shift;

    uint32_t num_src_slots_per_expert;
    uint64_t num_src_indices;
    uint32_t num_padded_shared_rows;

    uint32_t num_max_shared_m_blocks;
    uint64_t num_max_m_blocks;
    uint32_t num_ring_blocks;
    uint64_t num_full_pool_rows;
    uint64_t num_ring_rows;

    static constexpr uint64_t src_m_end_ub_stride = aligned(kMaxNumRanks, 32 / sizeof(uint32_t));
    static constexpr uint64_t src_m_end_gm_stride = aligned(src_m_end_ub_stride, kL2SectorBytes / sizeof(uint32_t));
    uint64_t recv_count_rank_stride;

    static constexpr uint32_t kMaxRingBlocks = aligned(
        1 + ceil_div(kNumAICores, hidden / BLOCK_N) +
        ceil_div(3 * kNumAICores, intermediate_hidden / (BLOCK_N / 2)) +
        2 * kRingAlignment,
        kRingAlignment);

    constexpr __aicore__ __attribute__((always_inline)) Config(
        uint32_t num_ranks_, uint32_t num_experts_, uint32_t num_max_tokens_per_rank_, uint32_t num_topk_ = kNumTopk
    ) : TopkField<kNumTopk>(num_topk_),
        num_ranks(num_ranks_),
        num_experts(num_experts_),
        num_max_tokens_per_rank(num_max_tokens_per_rank_),
        local_experts(num_experts_ / num_ranks_),
        local_experts_magic(((1u << 21) + (num_experts_ / num_ranks_) - 1) / (num_experts_ / num_ranks_)),
        routed_m_tile_shift((num_ranks_ == 8 and 256 <= num_max_tokens_per_rank_ and num_max_tokens_per_rank_ <= 384 and
                             num_topk == 3 and (local_experts == 2 or local_experts == 4) and
                             num_max_tokens_per_rank_ * num_topk > local_experts * BLOCK_M) ? 7u : 8u),
        num_src_slots_per_expert(aligned(num_max_tokens_per_rank_ * num_topk, uint32_t{kL2SectorBytes / sizeof(uint64_t)})),
        num_src_indices(static_cast<uint64_t>(num_experts_) * num_src_slots_per_expert),
        num_padded_shared_rows(aligned(num_max_tokens_per_rank_, BLOCK_M)),
        num_max_shared_m_blocks(num_shared_experts > 0 ? ceil_div(num_max_tokens_per_rank_, BLOCK_M) : 0),
        num_max_m_blocks(((static_cast<uint64_t>(num_ranks_) * num_max_tokens_per_rank_ * num_topk +
                           ((uint64_t{1} << routed_m_tile_shift) - 1u)) >> routed_m_tile_shift) + local_experts),
        num_ring_blocks(num_max_m_blocks < kMaxRingBlocks ? static_cast<uint32_t>(num_max_m_blocks) : kMaxRingBlocks),
        num_full_pool_rows(num_max_m_blocks * BLOCK_M),
        num_ring_rows(static_cast<uint64_t>(num_ring_blocks) * BLOCK_M),
        recv_count_rank_stride(aligned(local_experts, kL2SectorBytes / sizeof(uint32_t))) {}

    static constexpr __aicore__ __attribute__((always_inline)) uint32_t get_num_linear1_n_blocks() { return intermediate_hidden / (BLOCK_N / 2); }
    static constexpr __aicore__ __attribute__((always_inline)) uint32_t get_num_linear2_n_blocks() { return hidden / BLOCK_N; }
    static constexpr __aicore__ __attribute__((always_inline)) uint32_t get_num_shared_linear1_n_blocks() { return shared_intermediate_hidden / (BLOCK_N / 2); }

    constexpr __aicore__ __attribute__((always_inline)) uint32_t div_local_experts(uint32_t expert_idx) const {
        return (expert_idx * local_experts_magic) >> 21;
    }

    constexpr __aicore__ __attribute__((always_inline)) uint32_t mod_local_experts(uint32_t expert_idx) const {
        return expert_idx - div_local_experts(expert_idx) * local_experts;
    }

    // Split B64 drafters into 128-row logical M-blocks when balanced per-expert rows exceed one 256-row pass.
    constexpr __aicore__ __attribute__((always_inline)) uint32_t routed_m_tile() const {
        return 1u << routed_m_tile_shift;
    }

    constexpr __aicore__ __attribute__((always_inline)) uint64_t get_num_max_m_blocks() const {
        return num_max_m_blocks;
    }

#if defined(MOE_PREFILL_ROWS)
    // When both halves of a two-block expert would exceed the 128-row
    // Cube tile, keep one at 128 and alternate its position across experts.
    // The dispatch map and each compute cursor must use the same split.
    static constexpr __aicore__ __attribute__((always_inline)) uint32_t split_two_blocks(
        uint32_t expert, uint32_t blocks, uint32_t fracs) {
        constexpr uint32_t half = BLOCK_M / 2 / FRAC_MN;
        if (blocks == 2 && fracs >= 2 * half + 2 && fracs <= 3 * half)
            return (expert & 1) ? fracs - half : half;
        return 0;
    }
#endif

    template <bool kLowLatency>
    constexpr __aicore__ __attribute__((always_inline)) uint32_t get_routed_m_blocks(uint32_t num_tokens) const {
        if constexpr (kNumTopk != 0 and kNumTopk != 3) {
            return ceil_div(num_tokens, BLOCK_M);
        } else {
            const uint32_t mask = (1u << routed_m_tile_shift) - 1u;
            return (num_tokens + mask) >> routed_m_tile_shift;
        }
    }

    constexpr __aicore__ __attribute__((always_inline)) uint32_t get_num_max_progress_blocks() const {
        return num_max_shared_m_blocks + static_cast<uint32_t>(num_max_m_blocks);
    }

    constexpr __aicore__ __attribute__((always_inline)) uint32_t get_num_ring_blocks() const {
        return num_ring_blocks;
    }

    constexpr __aicore__ __attribute__((always_inline)) uint32_t get_progress_idx(
        ProgressStage stage, uint32_t progress_slot_idx, uint32_t shard_idx, uint32_t num_max_progress_blocks) const {
        return (stage * num_max_progress_blocks + progress_slot_idx) * kNumProgressShards + shard_idx;
    }

    constexpr __aicore__ __attribute__((always_inline)) uint64_t get_src_metadata_idx(
        uint32_t local_expert_idx, uint32_t src_rank_idx, uint32_t src_slot_idx) const {
        const uint64_t src_idx = static_cast<uint64_t>(src_rank_idx) * num_src_slots_per_expert + src_slot_idx;
        return (src_idx / 8 * local_experts + local_expert_idx) * 8 + src_idx % 8;
    }

    constexpr __aicore__ __attribute__((always_inline)) uint64_t get_expert_recv_idx(uint32_t src_rank_idx, uint32_t local_expert_idx) const {
        return static_cast<uint64_t>(src_rank_idx) * recv_count_rank_stride + local_expert_idx;
    }

    constexpr __aicore__ __attribute__((always_inline)) uint64_t get_combine_m_idx(uint64_t slot_idx, uint64_t token_idx) const {
        return slot_idx * num_max_tokens_per_rank + token_idx;
    }

    constexpr __aicore__ __attribute__((always_inline)) uint32_t get_ring_block_idx(uint32_t pool_block_idx) const {
        return pool_block_idx < kMaxRingBlocks ? pool_block_idx : pool_block_idx % kMaxRingBlocks;
    }

    constexpr __aicore__ __attribute__((always_inline)) uint64_t get_ring_m_idx(uint32_t pool_block_idx, uint32_t m_idx_in_block = 0) const {
        return static_cast<uint64_t>(get_ring_block_idx(pool_block_idx)) * BLOCK_M + m_idx_in_block;
    }
};

template <typename dtype_t, uint64_t kStrideBytes = sizeof(dtype_t)>
struct Buffer {
    static_assert(kStrideBytes >= sizeof(dtype_t) and kStrideBytes % alignof(dtype_t) == 0);
    uint64_t offset;

    constexpr __aicore__ __attribute__((always_inline)) Buffer(uint64_t& next_offset, uint64_t num_elements, uint64_t alignment = kStrideBytes):
        offset(aligned(next_offset, alignment)) { next_offset = offset + num_elements * kStrideBytes; }

    template <typename view_t = dtype_t, typename base_t>
    constexpr __aicore__ __attribute__((always_inline)) __gm__ view_t* get_ptr(base_t base, uint64_t entry_idx = 0) const {
        static_assert(std::is_pointer_v<base_t> or std::is_same_v<base_t, uint64_t>,
                      "Buffer base must be a pointer or a uint64_t address");
        const auto address = __builtin_bit_cast(uintptr_t, base) + offset + entry_idx * kStrideBytes;
        return __builtin_bit_cast(__gm__ view_t*, address);
    }
};

struct LinearWeights {
    __gm__ const uint8_t* data;
    __gm__ const int16_t* sf;
};

struct Weights {
    LinearWeights l1;
    LinearWeights l2;
    LinearWeights shared_l1;
    LinearWeights shared_l2;
    LinearWeights l1_up;
    LinearWeights shared_l1_up;
};
static_assert(sizeof(Weights) == 12 * sizeof(uint64_t));

__aicore__ inline Weights make_original_weights(
    __gm__ const uint8_t* w1, __gm__ const uint8_t* s1,
    __gm__ const uint8_t* w3, __gm__ const uint8_t* s3,
    __gm__ const uint8_t* w2, __gm__ const uint8_t* s2,
    __gm__ const uint8_t* shared_w1, __gm__ const uint8_t* shared_s1,
    __gm__ const uint8_t* shared_w3, __gm__ const uint8_t* shared_s3,
    __gm__ const uint8_t* shared_w2, __gm__ const uint8_t* shared_s2) {
    return {{w1, reinterpret_cast<__gm__ const int16_t*>(s1)},
            {w2, reinterpret_cast<__gm__ const int16_t*>(s2)},
            {shared_w1, reinterpret_cast<__gm__ const int16_t*>(shared_s1)},
            {shared_w2, reinterpret_cast<__gm__ const int16_t*>(shared_s2)},
            {w3, reinterpret_cast<__gm__ const int16_t*>(s3)},
            {shared_w3, reinterpret_cast<__gm__ const int16_t*>(shared_s3)}};
}

struct RetiredState {
    uint64_t epoch, num_experts, metadata_end, reserved;
};

struct FP8Buffer {
#ifdef __CCE__
    using fp8_t = float8_e4m3_t;
#else
    using fp8_t = uint8_t;
#endif
    Buffer<fp8_t> data;
    Buffer<int16_t> sf;

    constexpr __aicore__ __attribute__((always_inline)) FP8Buffer(uint64_t& offset, uint64_t num_rows, uint32_t num_cols):
        data{offset, num_rows * num_cols, kNumBufferAlignmentBytes},
        sf{offset, num_rows * ceil_div(num_cols, MX_SF_DIVISOR), kNumBufferAlignmentBytes} {}
};

template <uint32_t kNumTopk>
struct Workspace {
private:
#ifdef __CCE__
    using fp8_t = float8_e4m3_t;
    using bf16_t = bfloat16_t;
#else
    using fp8_t = uint8_t;
    using bf16_t = uint16_t;
#endif

public:
    using FP8Buffer = layout::FP8Buffer;

    Config<kNumTopk> config;
    uint32_t num_max_progress_blocks;

    uint64_t next_offset = 0;
    Buffer<uint64_t, kL2SectorBytes> dispatch_epoch{next_offset, 1};
    Buffer<RetiredState, kL2SectorBytes> retired{next_offset, 1};
    Buffer<uint32_t, kL2SectorBytes> partial_barriers{next_offset, 4};
    Buffer<uint64_t, kL2SectorBytes> combine_ready_prefix{next_offset, config.num_ranks};
    Buffer<uint32_t> expert_recv_count{next_offset, config.num_ranks * config.recv_count_rank_stride, kL2SectorBytes};
    Buffer<uint32_t> routed_m_block_count{next_offset, 1, kL2SectorBytes};

    struct {
        Buffer<uint32_t, kL2SectorBytes> blocks;
        Buffer<uint32_t, kL2SectorBytes> num_issued_gemms;
        Buffer<uint8_t, kL2SectorBytes> metadata_ready;
    } progress{
        .blocks = {next_offset, static_cast<uint64_t>(kNumProgressStages) * num_max_progress_blocks * kNumProgressShards},
        .num_issued_gemms = {next_offset, kNumAICores},
        .metadata_ready = {next_offset, kNumAICores},
    };

    Buffer<uint32_t> expert_src_m_end{next_offset, config.local_experts * config.src_m_end_gm_stride, kNumBufferAlignmentBytes};
    Buffer<uint32_t, kL2SectorBytes> expert_src_m_stride{next_offset, config.local_experts};
    Buffer<uint64_t> src_token_metadata{next_offset, config.num_src_indices, kNumBufferAlignmentBytes};
    Buffer<uint32_t> expert_token_topk_idx{next_offset, config.num_src_indices, kNumBufferAlignmentBytes};

    struct {
        FP8Buffer acts;
    } input{
        .acts = {next_offset, config.num_max_tokens_per_rank, config.hidden},
    };

    struct {
        FP8Buffer l1_acts;
        Buffer<float> topk_weights;
        Buffer<uint32_t> src_metadata;
        FP8Buffer l2_acts;
        Buffer<bf16_t> output;
    } routed{
        .l1_acts = {next_offset, config.num_ring_rows, config.hidden},
        .topk_weights = {next_offset, config.num_full_pool_rows, kNumBufferAlignmentBytes},
        .src_metadata = {next_offset, config.num_full_pool_rows, kNumBufferAlignmentBytes},
        .l2_acts = {next_offset, config.num_ring_rows, config.intermediate_hidden},
        .output = {next_offset, config.num_ring_rows * config.hidden, kNumBufferAlignmentBytes},
    };

    Buffer<bf16_t> combine_input{
        next_offset, static_cast<uint64_t>(config.num_topk + (config.num_shared_experts > 0)) * config.num_max_tokens_per_rank * config.hidden,
        kNumBufferAlignmentBytes};

    FP8Buffer shared_l2_acts{next_offset, config.num_shared_experts > 0 ? config.num_padded_shared_rows : 0, config.shared_intermediate_hidden};

    Buffer<uint32_t> token_dst_metadata{
        next_offset, static_cast<uint64_t>(config.num_max_tokens_per_rank) * config.num_topk, kNumBufferAlignmentBytes};

    uint64_t num_aligned_bytes = aligned(next_offset, 2 * 1024 * 1024);

    constexpr __aicore__ __attribute__((always_inline)) Workspace(Config<kNumTopk> config_, uint32_t num_max_progress_blocks_ = 0):
        config(config_), num_max_progress_blocks(num_max_progress_blocks_ ? num_max_progress_blocks_ : config_.get_num_max_progress_blocks()) {}

    constexpr __aicore__ __attribute__((always_inline)) uint64_t get_num_bytes() const {
        return num_aligned_bytes;
    }
};

} // namespace deep_gemm::mega_moe::layout
// END DeepSeek MIT port: include/deep_gemm/layout/mega_moe.hpp

// BEGIN DeepSeek MIT port: include/deep_gemm/comm/mega_moe.hpp

#include <simt_api/device_functions.h>
#include <simt_api/common_functions.h>

namespace deep_gemm::mega_moe::comm {

constexpr uint32_t kNumThreadsPerWarp = 32;
using RouteId = uint32_t;

__simt_callee__ __aicore__ constexpr uint32_t get_src_m_stride(uint32_t num_tokens, uint32_t num_src_ranks) {
    if (num_src_ranks <= 1)
        return 1;
    // Only an odd stride can visit every row of an even-sized expert.
    const uint32_t first = num_src_ranks == 8 ? (num_tokens + 7) / 8 : simt::ceil_div(num_tokens, num_src_ranks);
    const uint32_t odd_only = 1u - (num_tokens & 1u);
    for (uint32_t stride = first | odd_only;; stride += 1u + odd_only) {
        // gcd(s, n) == gcd(s, s * ranks - n). The latter starts
        // with less than two rank groups of excess rows.
        uint32_t a = stride, b = stride * num_src_ranks - num_tokens;
        while (b > 1) {
            const uint32_t remainder = a % b;
            a = b;
            b = remainder;
        }
        if (b == 1 || a == 1)
            return stride;
    }
}

// Do not call device printf before trap(): persistent .text-only AICore images have
// no loaded .rodata/.bss, so format strings fail ELF extraction (see pypto-lib#2219).
template <typename pred_t>
__aicore__ __forceinline__ void wait_until(const pred_t& pred) {
    constexpr uint64_t kNumTimeoutCycles = 60ull * 1'000'000'000;
    const auto start_cycle = static_cast<uint64_t>(asc_get_system_cycle());
    while (not pred()) {
        if (static_cast<uint64_t>(asc_get_system_cycle()) - start_cycle >= kNumTimeoutCycles) {
            trap();
        }
    }
}

template <uint32_t kNumTopk>
__aicore__ __attribute__((always_inline)) inline bool is_block_ready(
    const layout::Workspace<kNumTopk>& kWorkspace, __gm__ uint8_t* buffer,
    layout::ProgressStage stage, uint32_t progress_slot_idx,
    uint32_t num_expected_completions) {
    const auto& kConfig = kWorkspace.config;
    uint32_t completed = 0;
    #pragma unroll
    for (uint32_t shard_idx = 0; shard_idx < layout::kUpdateShards; ++ shard_idx)
        completed += asc_load_dev(kWorkspace.progress.blocks.template get_ptr<uint8_t>(buffer,
            kConfig.get_progress_idx(stage, progress_slot_idx, shard_idx, kWorkspace.num_max_progress_blocks)));
    return completed >= num_expected_completions;
}

__aicore__ __forceinline__ void backoff(uint64_t cycles = 64u) {
    const auto until = static_cast<uint64_t>(asc_get_system_cycle()) + cycles;
    while (static_cast<uint64_t>(asc_get_system_cycle()) < until) {}
}

template <uint32_t kNumTopk>
__aicore__ __attribute__((always_inline)) inline void wait_for_block(
    const layout::Workspace<kNumTopk>& kWorkspace, __gm__ uint8_t* buffer,
    uint32_t /*rank_idx*/, layout::ProgressStage stage,
    uint32_t progress_slot_idx, uint32_t num_expected_completions) {
    wait_until([&]() __aicore__ {
        if (is_block_ready(kWorkspace, buffer, stage, progress_slot_idx, num_expected_completions))
            return true;
        backoff();
        return false;
    });
}

// Partial-cohort software barrier when fewer than 32 clusters are launched.
__aicore__ inline void partial_cohort_sync(__gm__ uint32_t* counter_ptr, uint32_t /*rank_idx*/,
                                           uint32_t worker_idx, uint32_t num_workers) {
    if (num_workers <= 1)
        return;
    constexpr uint32_t kFinishSumTag = 0x80000000u;
    asc_sync_data_barrier(DSB_DDR);
    const uint32_t old_value = asc_atomic_add(
        counter_ptr, worker_idx == 0 ? kFinishSumTag - (num_workers - 1) : 1u);
    const uint32_t expected_tag = (old_value ^ kFinishSumTag) & kFinishSumTag;
    wait_until([&]() __aicore__ {
        if ((asc_load_dev(counter_ptr) & kFinishSumTag) == expected_tag)
            return true;
        backoff();
        return false;
    });
    asc_sync_data_barrier(DSB_DDR);
}

#define DG_SIMT_WAIT_UNTIL(predicate) do { \
    const uint64_t wait_start_cycle = clock64(); \
    while (not (predicate)) { \
        if (static_cast<uint64_t>(clock64()) - wait_start_cycle >= 60ull * 1'650'000'000) { \
            __trap(); \
        } \
    } \
} while (false)

template <uint32_t kNumTopk, bool kLowLatency, bool kFullTopology>
__simt_vf__ __aicore__ __launch_bounds__(layout::kNumDispatchThreads)
void build_metadata(__gm__ uint8_t* buffer, __gm__ const RouteId* topk_idx, __gm__ const uint32_t* topk_weights,
                    uint32_t num_tokens, uint32_t rank_idx, uint32_t core_idx, uint32_t active_cores,
                    uint32_t num_ranks, uint32_t local_experts, uint32_t max_tokens,
                    __ubuf__ const int64_t* ub_offsets, __gm__ int32_t* cumulative_local_expert_recv_stats) {
#if defined(MEGA_MHC_FFN)
    // This SIMT function is compiled separately from the entry that
    // checks the physical layout. Retain its constant workspace offsets.
    const layout::Workspace<kNumTopk> kWorkspace(
        layout::Config<kNumTopk>(kFfnPeers, kFfnPeers * kFfnLocal, kFfnRows));
    const auto& kConfig = kWorkspace.config;
    constexpr uint32_t kNumExpertsPerRank = kFfnLocal;
#else
    const layout::Workspace<kNumTopk> kWorkspace(layout::Config<kNumTopk>(num_ranks, num_ranks * local_experts, max_tokens));
    const auto& kConfig = kWorkspace.config;
    const uint32_t kNumExpertsPerRank = local_experts;
#endif
    constexpr uint32_t kNumCountsPerSector = kL2SectorBytes / sizeof(uint32_t);
    const uint32_t cohort_cores = kFullTopology ? kNumAICores : active_cores;
    const uint32_t num_metadata_cores = min(max(kConfig.num_ranks, simt::ceil_div(kConfig.num_experts, kNumCountsPerSector)), cohort_cores);
    const uint32_t thread_idx = threadIdx.x;

    const uint32_t kSendCountOffset = simt::align(kConfig.num_ranks * static_cast<uint32_t>(sizeof(int64_t)), 32u);
    const uint32_t kSrcMEndOffset = simt::align(kSendCountOffset + kConfig.num_experts * static_cast<uint32_t>(sizeof(uint32_t)), 32u);
    static_assert(simt::align(layout::kMaxNumRanks * static_cast<uint32_t>(sizeof(int64_t)), 32u) +
                  simt::align(layout::kNumMaxExperts * static_cast<uint32_t>(sizeof(uint32_t)), 32u) +
                  layout::kNumMaxLocalExperts * layout::kMaxNumRanks * sizeof(uint32_t) <= UBSizeBytes,
                  "Metadata UB overflow");
    auto* ub_expert_send_count = reinterpret_cast<__ubuf__ uint32_t*>(kSendCountOffset);

    if (core_idx < num_metadata_cores) {
        uint64_t next_epoch = 0;
        const uint32_t expert_begin = core_idx * kConfig.num_experts / num_metadata_cores;
        const uint32_t expert_end = (core_idx + 1) * kConfig.num_experts / num_metadata_cores;
        const auto expert_token_topk_idx = kWorkspace.expert_token_topk_idx.get_ptr(buffer);

        for (uint32_t expert_idx = expert_begin + thread_idx; expert_idx < expert_end; expert_idx += layout::kNumDispatchThreads)
            ub_expert_send_count[expert_idx] = 0;
        asc_syncthreads();

        const uint32_t dst_rank_begin = kConfig.div_local_experts(expert_begin);
        const uint32_t dst_rank_end = expert_end == 0 ? 0 : kConfig.div_local_experts(expert_end + kNumExpertsPerRank - 1);
        if (thread_idx < kNumThreadsPerWarp) {
            const auto retired_ptr = kWorkspace.retired.get_ptr(buffer);
            const uint64_t prev_epoch = asc_ldcg(const_cast<__gm__ uint64_t*>(&retired_ptr->epoch));
            const uint64_t prev_experts = asc_ldcg(const_cast<__gm__ uint64_t*>(&retired_ptr->num_experts));
            const uint64_t prev_meta_end = asc_ldcg(const_cast<__gm__ uint64_t*>(&retired_ptr->metadata_end));
            next_epoch = prev_epoch + 1;
            const bool metadata_reusable = prev_epoch == 0 or (
#if defined(MOE_PREFILL_ROWS)
                // A short replay can follow a full Prefill layer. Preserve the large
                // workspace's retirement wait before publishing the next counts.
                kConfig.num_max_tokens_per_rank <= layout::kLowLatencyTokenLimit and
#endif
                kLowLatency and prev_experts == kConfig.num_experts and
                kWorkspace.src_token_metadata.offset + kConfig.num_src_indices * sizeof(uint64_t) <= prev_meta_end);
            for (uint32_t peer_idx = dst_rank_begin + thread_idx;
                 not metadata_reusable and peer_idx < dst_rank_end;
                 peer_idx += kNumThreadsPerWarp) {
                const auto peer_base = layout::SymBuffer<>::map(buffer, peer_idx, ub_offsets);
                const auto peer_epoch_ptr = reinterpret_cast<__gm__ volatile uint64_t*>(&kWorkspace.retired.get_ptr(peer_base)->epoch);
                DG_SIMT_WAIT_UNTIL(*peer_epoch_ptr >= prev_epoch);
            }
        } else {
            for (uint32_t token_topk_idx = thread_idx - kNumThreadsPerWarp;
                 token_topk_idx < num_tokens * kNumTopk;
                 token_topk_idx += layout::kNumDispatchThreads - kNumThreadsPerWarp) {
                const auto expert_idx = static_cast<uint32_t>(asc_ldcg(const_cast<__gm__ RouteId*>(topk_idx + token_topk_idx)));
                if constexpr (not kLowLatency) {
                    if (core_idx == 0)
                        asc_stcg(kWorkspace.token_dst_metadata.get_ptr(buffer, token_topk_idx),
                                 expert_idx >= kConfig.num_experts ? ~uint32_t{0} : (kConfig.div_local_experts(expert_idx) << 24) | 0x00ffffffu);
                }
                if (expert_idx < expert_begin or expert_idx >= expert_end)
                    continue;
                const uint32_t slot_idx = asc_atomic_add(ub_expert_send_count + expert_idx, 1u);
                asc_stcg(expert_token_topk_idx + static_cast<uint64_t>(expert_idx) * kConfig.num_src_slots_per_expert + slot_idx,
                         token_topk_idx);
            }
        }
        asc_threadfence();
        asc_syncthreads();
        if (core_idx == 0 and thread_idx == 0) {
            asc_stcg(kWorkspace.dispatch_epoch.get_ptr(buffer), next_epoch);
            asc_threadfence();
        }
        const auto send_counts = [&]() __aicore__ __simt_callee__ {
            for (uint32_t expert_idx = expert_begin + thread_idx; expert_idx < expert_end; expert_idx += layout::kNumDispatchThreads) {
                const auto remote_base = layout::SymBuffer<>::map(buffer, kConfig.div_local_experts(expert_idx), ub_offsets);
                asc_stcg(kWorkspace.expert_recv_count.get_ptr(remote_base, kConfig.get_expert_recv_idx(rank_idx, kConfig.mod_local_experts(expert_idx))),
                         layout::kCountArrivalBit | ub_expert_send_count[expert_idx]);
            }
        };
        if constexpr (kLowLatency)
            send_counts();

        constexpr uint32_t kNumWarps = layout::kNumDispatchThreads / kNumThreadsPerWarp;
        const uint32_t lane_idx = thread_idx % kNumThreadsPerWarp;
        for (uint32_t expert_idx = expert_begin + thread_idx / kNumThreadsPerWarp;
             expert_idx < expert_end; expert_idx += kNumWarps) {
            const uint32_t num_send_tokens = ub_expert_send_count[expert_idx];
            const uint32_t dst_rank_idx = kConfig.div_local_experts(expert_idx);
            const uint32_t local_expert_idx = expert_idx - dst_rank_idx * kNumExpertsPerRank;
            const auto remote_base = layout::SymBuffer<>::map(buffer, dst_rank_idx, ub_offsets);
            const auto token_topk_idx_ptr = expert_token_topk_idx + static_cast<uint64_t>(expert_idx) * kConfig.num_src_slots_per_expert;

            for (uint32_t slot_idx = lane_idx; slot_idx < num_send_tokens; slot_idx += kNumThreadsPerWarp) {
                const uint32_t token_topk_idx = asc_ldcg(const_cast<__gm__ uint32_t*>(token_topk_idx_ptr + slot_idx));
                const uint32_t weight_bits = asc_ldcg(const_cast<__gm__ uint32_t*>(topk_weights + token_topk_idx));
                asc_stcg(kWorkspace.src_token_metadata.get_ptr(
                    remote_base, kConfig.get_src_metadata_idx(local_expert_idx, rank_idx, slot_idx)),
                    (static_cast<uint64_t>(weight_bits) << 32) | (kLowLatency ? layout::kRecordArrivalBit : 0u) | token_topk_idx);
            }
        }
        if constexpr (kLowLatency)
            asc_threadfence();
        if constexpr (not kLowLatency) {
            if (core_idx != 0 and thread_idx == 0)
                DG_SIMT_WAIT_UNTIL(*reinterpret_cast<__gm__ volatile uint64_t*>(kWorkspace.dispatch_epoch.get_ptr(buffer)) >= next_epoch);
            asc_threadfence();
            asc_syncthreads();
            send_counts();
        }
    }

    uint32_t num_contributed_m_blocks = 0;
    for (uint32_t local_expert_idx = core_idx; thread_idx < kNumThreadsPerWarp and local_expert_idx < kNumExpertsPerRank; local_expert_idx += cohort_cores) {
        const auto src_m_end_ptr = kWorkspace.expert_src_m_end.get_ptr(buffer, local_expert_idx * kConfig.src_m_end_gm_stride);
        uint32_t carry = 0, num_src_ranks = 0;
        for (uint32_t src_rank_begin = 0; src_rank_begin < kConfig.num_ranks; src_rank_begin += kNumThreadsPerWarp) {
            const uint32_t src_rank_idx = src_rank_begin + thread_idx;
            uint32_t prefix = 0;
            if (src_rank_idx < kConfig.num_ranks) {
                const auto recv_count_ptr = reinterpret_cast<__gm__ volatile uint32_t*>(
                    kWorkspace.expert_recv_count.get_ptr(buffer, kConfig.get_expert_recv_idx(src_rank_idx, local_expert_idx)));
                DG_SIMT_WAIT_UNTIL((prefix = *recv_count_ptr) != 0);
                asc_stcg(const_cast<__gm__ uint32_t*>(recv_count_ptr), uint32_t{0});
                prefix &= layout::kCountValueMask;
            }
            num_src_ranks += asc_reduce_add(static_cast<uint32_t>(prefix != 0));
            #pragma unroll
            for (uint32_t lane_offset = 1; lane_offset < kNumThreadsPerWarp; lane_offset *= 2) {
                const uint32_t previous = asc_shfl_up(prefix, lane_offset);
                if (thread_idx >= lane_offset)
                    prefix += previous;
            }
            prefix += carry;
            carry = asc_shfl(prefix, kNumThreadsPerWarp - 1);
            if (src_rank_idx < kConfig.num_ranks)
                asc_stcg(src_m_end_ptr + src_rank_idx, prefix);
        }
        if (thread_idx == 0) {
            asc_stcg(kWorkspace.expert_src_m_stride.get_ptr(buffer, local_expert_idx), get_src_m_stride(carry, num_src_ranks));
            if (cumulative_local_expert_recv_stats != nullptr)
                asc_atomic_add(cumulative_local_expert_recv_stats + local_expert_idx, static_cast<int32_t>(carry));
            num_contributed_m_blocks += kConfig.template get_routed_m_blocks<kLowLatency>(carry);
        }
    }
    if (thread_idx < kNumThreadsPerWarp and core_idx < kNumExpertsPerRank) {
        asc_threadfence();
        if (thread_idx == 0) {
            asc_stcg(kWorkspace.progress.metadata_ready.get_ptr(buffer, core_idx), layout::kMetadataPrefixesReady);
            asc_atomic_add(kWorkspace.routed_m_block_count.get_ptr(buffer), layout::kCountArrivalBit + num_contributed_m_blocks);
        }
    }
    if (thread_idx == 0) {
        const auto routed_m_block_count_ptr = reinterpret_cast<__gm__ volatile uint32_t*>(kWorkspace.routed_m_block_count.get_ptr(buffer));
        uint32_t packed_count;
        DG_SIMT_WAIT_UNTIL(((packed_count = *routed_m_block_count_ptr) & ~layout::kCountValueMask) == min(kNumExpertsPerRank, cohort_cores) * layout::kCountArrivalBit);
    }

    if constexpr (not kLowLatency) {
        asc_syncthreads();
        auto* ub_expert_src_m_end = reinterpret_cast<__ubuf__ uint32_t*>(kSrcMEndOffset);
        for (uint32_t word_idx = threadIdx.x; word_idx < kNumExpertsPerRank * kConfig.src_m_end_ub_stride; word_idx += layout::kNumDispatchThreads)
            ub_expert_src_m_end[word_idx] = asc_ldcg(kWorkspace.expert_src_m_end.get_ptr(buffer,
                word_idx / kConfig.src_m_end_ub_stride * kConfig.src_m_end_gm_stride + word_idx % kConfig.src_m_end_ub_stride));
        asc_syncthreads();
        uint32_t pool_block_begin = 0;
        for (uint32_t local_expert_idx = 0; local_expert_idx < kNumExpertsPerRank; ++ local_expert_idx) {
            const auto ub_src_m_end = ub_expert_src_m_end + local_expert_idx * kConfig.src_m_end_ub_stride;
            const uint32_t num_expert_tokens = ub_src_m_end[kConfig.num_ranks - 1];
            if (num_expert_tokens == 0) continue;
            const uint32_t src_m_stride = asc_ldcg(kWorkspace.expert_src_m_stride.get_ptr(buffer, local_expert_idx));
            const uint32_t num_expert_m_blocks = kConfig.template get_routed_m_blocks<kLowLatency>(num_expert_tokens);
            const uint32_t num_m_fracs = simt::ceil_div(num_expert_tokens, FRAC_MN);
            const uint32_t num_m_fracs_per_block = num_m_fracs / num_expert_m_blocks;
            const uint32_t num_larger_m_blocks = num_m_fracs % num_expert_m_blocks;
#if defined(MOE_PREFILL_ROWS)
            const uint32_t first = kConfig.split_two_blocks(local_expert_idx, num_expert_m_blocks, num_m_fracs);
#endif
            for (uint32_t m_idx = threadIdx.x * cohort_cores + core_idx; m_idx < num_expert_tokens; m_idx += layout::kNumDispatchThreads * cohort_cores) {
                const uint32_t m_frac_idx = m_idx / FRAC_MN;
                const uint32_t expert_m_block_idx =
#if defined(MOE_PREFILL_ROWS)
                    first ? static_cast<uint32_t>(m_frac_idx >= first) :
#endif
                    m_frac_idx < num_larger_m_blocks * (num_m_fracs_per_block + 1) ?
                    m_frac_idx / (num_m_fracs_per_block + 1) : (m_frac_idx - num_larger_m_blocks) / num_m_fracs_per_block;
                const uint32_t src_m_idx = static_cast<uint64_t>(m_idx) * src_m_stride % num_expert_tokens;
                uint32_t src_rank_idx = 0;
                while (src_m_idx >= ub_src_m_end[src_rank_idx]) ++ src_rank_idx;
                const uint32_t src_slot_idx = src_m_idx - (src_rank_idx ? ub_src_m_end[src_rank_idx - 1] : 0);
                const uint64_t token_metadata = asc_ldcg(kWorkspace.src_token_metadata.get_ptr(buffer,
                    kConfig.get_src_metadata_idx(local_expert_idx, src_rank_idx, src_slot_idx)));
                const auto src_base = layout::SymBuffer<>::map(buffer, src_rank_idx, ub_offsets);
                asc_stcg(kWorkspace.token_dst_metadata.get_ptr(src_base, static_cast<uint32_t>(token_metadata)),
                         (rank_idx << 24) | (pool_block_begin + expert_m_block_idx));
            }
            pool_block_begin += num_expert_m_blocks;
        }
        asc_threadfence();
        asc_syncthreads();
    }
}

#undef DG_SIMT_WAIT_UNTIL

} // namespace deep_gemm::mega_moe::comm
// END DeepSeek MIT port: include/deep_gemm/comm/mega_moe.hpp

// BEGIN DeepSeek MIT port: include/deep_gemm/scheduler/mega_moe.hpp

namespace deep_gemm::mega_moe::sched {

enum class BlockPhase : uint32_t {kNone, kLinear1, kLinear2, kSharedLinear1, kSharedLinear2, kDone};

struct LinearTaskState {
    uint32_t task_base[static_cast<uint32_t>(BlockPhase::kDone) - 1]{};
};

template <uint32_t kNumTopk, bool kLowLatency>
struct ExpertCursor {
    uint32_t pool_block_end = 0;
    uint32_t local_expert_idx = ~uint32_t{0};
    uint32_t num_expert_tokens = 0;
    uint32_t num_expert_m_blocks = 0;

    template <bool kFullTopology>
    __aicore__ __attribute__((always_inline)) uint32_t advance_to(
        const layout::Workspace<kNumTopk>& kWorkspace, __gm__ uint8_t* buffer,
        uint32_t pool_block_idx, CoreTopology<kFullTopology> topology,
        uint32_t* expert_m_begin = nullptr, bool check_metadata = false) {
        const auto& kConfig = kWorkspace.config;
        const uint32_t kNumLocalExperts = kConfig.local_experts;
        while (pool_block_idx >= pool_block_end) {
            const uint32_t next_expert = local_expert_idx + 1u;
            if (check_metadata and (next_expert >= kNumLocalExperts or
                    asc_load_dev(kWorkspace.progress.metadata_ready.get_ptr(buffer, next_expert % topology.cores())) == 0))
                return 0;
            if (check_metadata)
                asc_sync_data_barrier(DSB_DDR);
            local_expert_idx = next_expert;
            const auto src_m_end_ptr = kWorkspace.expert_src_m_end.get_ptr(buffer, local_expert_idx * kConfig.src_m_end_gm_stride);
            num_expert_tokens = asc_load_dev(src_m_end_ptr + kConfig.num_ranks - 1) & layout::kCountValueMask;
            num_expert_m_blocks = kConfig.template get_routed_m_blocks<kLowLatency>(num_expert_tokens);
            pool_block_end += num_expert_m_blocks;
        }
        const uint32_t expert_m_block_idx = pool_block_idx + num_expert_m_blocks - pool_block_end;
        const uint32_t num_m_fracs = ceil_div(num_expert_tokens, FRAC_MN);
#if defined(MOE_PREFILL_ROWS)
        const uint32_t first = kConfig.split_two_blocks(local_expert_idx, num_expert_m_blocks, num_m_fracs);
        if (first) {
            const uint32_t boundary = first * FRAC_MN;
            if (expert_m_begin != nullptr)
                *expert_m_begin = expert_m_block_idx == 0 ? 0 : boundary;
            return expert_m_block_idx == 0 ? boundary : num_expert_tokens - boundary;
        }
#endif
        const uint32_t num_m_fracs_per_block = num_m_fracs / num_expert_m_blocks;
        const uint32_t num_larger_m_blocks = num_m_fracs % num_expert_m_blocks;

        const uint32_t m_begin = (expert_m_block_idx * num_m_fracs_per_block + min(expert_m_block_idx, num_larger_m_blocks)) * FRAC_MN;
        if (expert_m_begin != nullptr)
            *expert_m_begin = m_begin;
        const uint32_t aligned_valid_m = (num_m_fracs_per_block + (expert_m_block_idx < num_larger_m_blocks)) * FRAC_MN;
        return min(aligned_valid_m, num_expert_tokens - m_begin);
    }
};

template <uint32_t kNumTopk, bool kLowLatency, bool kFullTopology>
__aicore__ __attribute__((always_inline)) inline uint32_t take_linear_task(
    uint32_t num_shared_tokens, uint32_t num_routed_m_blocks,
                                            LinearTaskState& state, uint32_t core_idx,
                                            BlockPhase& block_phase, CoreTopology<kFullTopology> topology,
                                            bool metadata_ready = true, bool low_latency = kLowLatency, uint32_t topk = kNumTopk) {
    using ConfigT = layout::Config<kNumTopk>;
    const uint32_t domains = topology.domains();
    const uint32_t cores_per_domain = topology.cores_per_domain();
    const uint32_t num_local_n_blocks[]{
        ConfigT::get_num_linear1_n_blocks() / domains,
        ConfigT::get_num_linear2_n_blocks() / domains,
        ConfigT::get_num_shared_linear1_n_blocks() / domains,
        ConfigT::get_num_linear2_n_blocks() / domains};
    const uint32_t num_shared_m_blocks = ConfigT::num_shared_experts > 0 ? ceil_div(num_shared_tokens, layout::BLOCK_M) : 0;
    const uint32_t num_tasks[]{
        num_routed_m_blocks * num_local_n_blocks[0],
        num_routed_m_blocks * num_local_n_blocks[1],
        num_shared_m_blocks * num_local_n_blocks[2],
        num_shared_m_blocks * num_local_n_blocks[3]};
    const auto& [num_l1_tasks, num_l2_tasks, num_shared_l1_tasks, num_shared_l2_tasks] = num_tasks;
    auto& [l1_base, l2_base, shared_l1_base, shared_l2_base] = state.task_base;
    const uint32_t domain_idx = core_idx / cores_per_domain;
    const uint32_t local_core_idx = core_idx % cores_per_domain;
#if defined(MOE_PREFILL_ROWS)
    constexpr bool kSplitWaves = true;
    // A fragmented pool mixes full blocks and short blocks. Keep several
    // ready M blocks available to cover unequal times at a dependency wave.
    const bool fragmented = num_routed_m_blocks > ceil_div(num_shared_tokens * topk, layout::BLOCK_M);
    // The shared up projection uses 20 K panels vs 9 on the way down.
    // Give the first two down rounds to the workers that skipped the
    // partial up round. Always leave a full down round for the ordinary
    // per-worker completion signal.
    const uint32_t shared_tail = kFullTopology && !low_latency && num_shared_l2_tasks >= 3 * cores_per_domain
        ? num_shared_l1_tasks % cores_per_domain : 0;
    const uint32_t l1_lookahead = low_latency ? 2 * num_local_n_blocks[0] :
        (fragmented ? 4 * num_local_n_blocks[0] : cores_per_domain);
#else
    const uint32_t l1_lookahead = low_latency ? 2 * num_local_n_blocks[0] : cores_per_domain;
    constexpr bool kSplitWaves = layout::kShortDecode;
    constexpr uint32_t shared_tail = 0;
#endif

    while (true) {
        BlockPhase phase;
        if (shared_l1_base < num_shared_l1_tasks) {
            phase = BlockPhase::kSharedLinear1;
        } else if (metadata_ready and shared_l2_base < num_shared_l2_tasks + 2 * shared_tail and
                   (not low_latency or (l1_base >= num_l1_tasks and l2_base >= num_l2_tasks))) {
            phase = BlockPhase::kSharedLinear2;
        } else {
            block_phase = metadata_ready ? BlockPhase::kDone : BlockPhase::kNone;
            if (not metadata_ready or (l1_base >= num_l1_tasks and l2_base >= num_l2_tasks))
                return ~uint32_t{0};

            bool is_linear1 = l2_base >= num_l2_tasks;
            if (not is_linear1 and l1_base < num_l1_tasks) {
                const uint32_t required_linear1_task_end = ceil_div(min(l2_base + cores_per_domain, num_l2_tasks),
                    num_local_n_blocks[1]) * num_local_n_blocks[0];
                uint32_t release = required_linear1_task_end + l1_lookahead;
                // Without ring wrap, adjacent up-projection waves can run together.
                // AIC and both vector lanes make this decision from the same block count.
                if (kFullTopology && kSplitWaves && low_latency &&
                    num_routed_m_blocks <= ConfigT::kMaxRingBlocks &&
                    num_shared_tokens * topk <= 64 * num_routed_m_blocks) {
                    const uint32_t waves = 8u * cores_per_domain;
                    release = ceil_div(release, waves) * waves;
                }
                is_linear1 = l1_base < release;
            }
            phase = is_linear1 ? BlockPhase::kLinear1 : BlockPhase::kLinear2;
        }

        const uint32_t phase_offsets[]{num_shared_l1_tasks, num_shared_l1_tasks + num_l1_tasks, 0, num_shared_l1_tasks + num_l1_tasks + num_l2_tasks};
        const uint32_t phase_idx = static_cast<uint32_t>(phase) - 1;
        const uint32_t wave = state.task_base[phase_idx];
        uint32_t worker = local_core_idx;
#if defined(MOE_PREFILL_ROWS)
        if constexpr (kFullTopology) {
            if (!low_latency && fragmented && phase_idx < 2) {
                // Rotate workers within a single wave only. Each cursor
                // continues to visit its own M blocks monotonically.
                if (phase_idx == 1)
                    worker = 1u + num_l1_tasks + cores_per_domain - worker;
                worker += 2 * (wave / cores_per_domain);
            }
        }
#endif
        state.task_base[phase_idx] += cores_per_domain;
        uint32_t local_task_idx = wave +
            (worker + cores_per_domain - phase_offsets[phase_idx] % cores_per_domain) % cores_per_domain;
        if (phase == BlockPhase::kSharedLinear2 && shared_tail) {
            if (wave < 2 * cores_per_domain && local_core_idx < shared_tail)
                continue;
            local_task_idx = wave + local_core_idx - (wave == 0 ? shared_tail : 2 * shared_tail);
        }
        if (local_task_idx < num_tasks[phase_idx]) {
            block_phase = phase;
            const uint32_t local_n = num_local_n_blocks[phase_idx];
            const uint32_t pool_block_idx = local_task_idx / local_n;
            const uint32_t n_block_idx = domain_idx * local_n + local_task_idx % local_n;
            return pool_block_idx * (local_n * domains) + n_block_idx;
        }
    }
}

} // namespace deep_gemm::mega_moe::sched
// END DeepSeek MIT port: include/deep_gemm/scheduler/mega_moe.hpp

// BEGIN DeepSeek MIT port: include/deep_gemm/simd/mega_moe.hpp

namespace deep_gemm::mega_moe {

template <bool kApplyRouteWeight, uint32_t STORE_BLOCK_M>
__simd_vf__ inline void vf_swiglu_quant(__ubuf__ bfloat16_t* input, __ubuf__ float8_e4m3_t* output,
                                        __ubuf__ int16_t* output_sf, __ubuf__ float* route_weights,
                                        uint32_t valid_m, float activation_clamp) {
    constexpr uint32_t kNumRowsPerIteration = 2;
    constexpr uint32_t kNumPairsPerRow = (layout::BLOCK_N / 2) / MX_SF_DIVISOR;
    constexpr uint32_t kNumPairs = kNumRowsPerIteration * kNumPairsPerRow;
    static_assert(layout::BLOCK_N == 256);

    const vector_bool group_mask_b32 = asc_create_mask_b32(PAT_VL32);
    const vector_bool pair_mask_b32 = asc_create_mask_b32(PAT_VL64);
    vector_bfloat16_t zero_bf16;
    asc_duplicate_scalar(zero_bf16, 0);
    vector_int32_t arange_b32;
    vector_uint32_t high_group_idx;
    asc_arange(arange_b32, 0);
    asc_add_scalar(high_group_idx, reinterpret_cast<vector_uint32_t&>(arange_b32), MX_SF_DIVISOR / 2, group_mask_b32);
    vector_uint32_t exponent_mask, inv_scale_bias;
    asc_duplicate_scalar(exponent_mask, 0xff800000u);
    asc_duplicate_scalar(inv_scale_bias, 0x7f000000u);

    auto gate_ptr = input;
    auto up_ptr = input + layout::BLOCK_N / 2;
    auto output_ptr = reinterpret_cast<__ubuf__ uint8_t*>(output);

    for (uint32_t m_idx = 0; m_idx < valid_m; m_idx += kNumRowsPerIteration) {
        vector_float gate[kNumPairs], up[kNumPairs], value[kNumPairs];
        #pragma unroll
        for (uint32_t m_offset = 0; m_offset < kNumRowsPerIteration; ++ m_offset) {
            const uint32_t pair_idx = m_offset * kNumPairsPerRow;
            vector_bfloat16_t gate_bf16, up_bf16;
            if (m_idx + m_offset < valid_m) {
                asc_loadalign_postupdate(gate_bf16, gate_ptr, layout::BLOCK_N);
                asc_loadalign_postupdate(up_bf16, up_ptr, layout::BLOCK_N);
                asc_intlv(reinterpret_cast<vector_bfloat16_t&>(gate[pair_idx]),
                          reinterpret_cast<vector_bfloat16_t&>(gate[pair_idx + 1]), zero_bf16, gate_bf16);
                asc_intlv(reinterpret_cast<vector_bfloat16_t&>(up[pair_idx]),
                          reinterpret_cast<vector_bfloat16_t&>(up[pair_idx + 1]), zero_bf16, up_bf16);
            } else {
                asc_duplicate_scalar(gate[pair_idx], 0.0f);
                asc_duplicate_scalar(gate[pair_idx + 1], 0.0f);
                asc_duplicate_scalar(up[pair_idx], 0.0f);
                asc_duplicate_scalar(up[pair_idx + 1], 0.0f);
            }
        }

        vector_float route_weight[kNumRowsPerIteration];
        if constexpr (kApplyRouteWeight) {
            asc_loadalign_brc_postupdate(route_weight[0], route_weights, 1);
            if (m_idx + 1 < valid_m)
                asc_loadalign_brc_postupdate(route_weight[1], route_weights, 1);
            else
                asc_duplicate_scalar(route_weight[1], 0.0f);
        }

        #pragma unroll
        for (uint32_t pair_idx = 0; pair_idx < kNumPairs; ++ pair_idx) {
            asc_min_scalar(gate[pair_idx], gate[pair_idx], activation_clamp, pair_mask_b32);
            asc_min_scalar(up[pair_idx], up[pair_idx], activation_clamp, pair_mask_b32);
            asc_max_scalar(up[pair_idx], up[pair_idx], -activation_clamp, pair_mask_b32);
            asc_mul_scalar(value[pair_idx], gate[pair_idx], -1.0f, pair_mask_b32);
            asc_exp(value[pair_idx], value[pair_idx], pair_mask_b32);
        }

        #pragma unroll
        for (uint32_t pair_idx = 0; pair_idx < kNumPairs; ++ pair_idx) {
            asc_add_scalar(value[pair_idx], value[pair_idx], 1.0f, pair_mask_b32);
            asc_div(value[pair_idx], gate[pair_idx], value[pair_idx], pair_mask_b32);
            asc_mul(value[pair_idx], value[pair_idx], up[pair_idx], pair_mask_b32);
            if constexpr (kApplyRouteWeight)
                asc_mul(value[pair_idx], value[pair_idx], route_weight[pair_idx / kNumPairsPerRow], pair_mask_b32);
        }

        #pragma unroll
        for (uint32_t pair_idx = 0; pair_idx < kNumPairs; ++ pair_idx) {
            const uint32_t m_offset = pair_idx / kNumPairsPerRow;
            const uint32_t sf_pair_idx = pair_idx % kNumPairsPerRow;
            if (m_idx + m_offset >= valid_m) continue;
            vector_float maximum[2];
            vector_uint32_t bits[2];
            asc_abs(maximum[0], value[pair_idx], pair_mask_b32);
            asc_gather(reinterpret_cast<vector_uint32_t&>(maximum[1]),
                       reinterpret_cast<vector_uint32_t&>(maximum[0]), high_group_idx);
            #pragma unroll
            for (uint32_t group_idx = 0; group_idx < 2; ++ group_idx) {
                asc_reduce_max(maximum[group_idx], maximum[group_idx], group_mask_b32);
                asc_duplicate(maximum[group_idx], maximum[group_idx], pair_mask_b32);
            }

            asc_select(maximum[0], maximum[0], maximum[1], group_mask_b32);
            asc_max_scalar(maximum[0], maximum[0], 1e-4f, pair_mask_b32);
            asc_mul_scalar(maximum[0], maximum[0], 1.0f / 448.0f, pair_mask_b32);
            asc_add_scalar(bits[0], reinterpret_cast<vector_uint32_t&>(maximum[0]), 0x007fffffu, pair_mask_b32);
            asc_and(bits[0], bits[0], exponent_mask, pair_mask_b32);
            vector_uint32_t inv_scale_bits;
            asc_sub(inv_scale_bits, inv_scale_bias, bits[0], pair_mask_b32);
            asc_mul(value[pair_idx], value[pair_idx], reinterpret_cast<vector_float&>(inv_scale_bits), pair_mask_b32);
            if constexpr (not kApplyRouteWeight) {
                asc_max_scalar(value[pair_idx], value[pair_idx], -448.0f, pair_mask_b32);
                asc_min_scalar(value[pair_idx], value[pair_idx], 448.0f, pair_mask_b32);
            }

            vector_fp8_e4m3fn_t value_fp8;
            asc_float2e4m3_rn_sat(value_fp8, value[pair_idx], pair_mask_b32, ASC_DISPERSE_FIRST_QUARTER);
            asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(output_ptr),
                                        reinterpret_cast<vector_uint32_t&>(value_fp8), pair_mask_b32);
            output_ptr += MX_SF_DIVISOR;

            asc_shiftright_scalar(bits[0], bits[0], 23, pair_mask_b32);
            asc_gather(bits[1], bits[0], high_group_idx);
            vector_uint8_t packed_sf_half, unused_sf_half;
            asc_intlv(packed_sf_half, unused_sf_half, reinterpret_cast<vector_uint8_t&>(bits[0]),
                      reinterpret_cast<vector_uint8_t&>(bits[1]));
            asc_storealign_1st(output_sf + sf_pair_idx * STORE_BLOCK_M,
                               reinterpret_cast<vector_int16_t&>(packed_sf_half), m_idx + m_offset);
        }
    }
}

template <uint32_t kFullInputs = 0>
__simd_vf__ inline void vf_combine_reduce(__ubuf__ bfloat16_t* inputs, uint32_t num_inputs, uint32_t num_channels) {
    constexpr uint32_t kNumChannelsPerVector = sizeof(vector_bfloat16_t) / sizeof(bfloat16_t);
    const auto mask_b16 = asc_create_mask_b16(PAT_ALL);
    const auto mask_b32 = asc_create_mask_b32(PAT_ALL);
    vector_bfloat16_t zero_bf16;
    asc_duplicate_scalar(zero_bf16, 0);
    auto output_ptr = inputs;

    if constexpr (kFullInputs > 0)
        num_inputs = kFullInputs;
    for (uint32_t channel_idx = 0; channel_idx < num_channels; channel_idx += kNumChannelsPerVector) {
        vector_float sum0, sum1;
        asc_duplicate_scalar(sum0, 0.0f);
        asc_duplicate_scalar(sum1, 0.0f);
        auto input_ptr = inputs + channel_idx;
        if (num_inputs > 0) {
            vector_bfloat16_t first;
            asc_loadalign_postupdate(first, input_ptr, num_channels);
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(sum0),
                      reinterpret_cast<vector_bfloat16_t&>(sum1), zero_bf16, first);
        }
        for (uint32_t input_idx = 1; input_idx < num_inputs; ++ input_idx) {
            vector_bfloat16_t value;
            vector_float value0, value1;
            asc_loadalign_postupdate(value, input_ptr, num_channels);
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(value0), reinterpret_cast<vector_bfloat16_t&>(value1), zero_bf16, value);
            asc_add(sum0, sum0, value0, mask_b32);
            asc_add(sum1, sum1, value1, mask_b32);
        }

        vector_bfloat16_t output0, output1, output, unused;
        asc_float2bfloat16_rn(output0, sum0, mask_b32, ASC_POSITION_EVEN);
        asc_float2bfloat16_rn(output1, sum1, mask_b32, ASC_POSITION_EVEN);
        asc_deintlv(output, unused, output0, output1);
        asc_storealign_postupdate(output_ptr, output, kNumChannelsPerVector, mask_b16);
    }
}

template <uint32_t kWidth>
__simd_vf__ inline void vf_quantize_rows(
    __ubuf__ bfloat16_t* input, __ubuf__ float8_e4m3_t* output,
    __ubuf__ int16_t* output_sf, uint32_t valid_rows
) {
    static_assert(kWidth % 256 == 0);
    constexpr uint32_t kPairsPerStep = 4;
    const vector_bool group_mask_b32 = asc_create_mask_b32(PAT_VL32);
    const vector_bool pair_mask_b32 = asc_create_mask_b32(PAT_VL64);
    vector_bfloat16_t zero_bf16;
    asc_duplicate_scalar(zero_bf16, 0);
    vector_int32_t arange_b32;
    vector_uint32_t high_group_idx;
    asc_arange(arange_b32, 0);
    asc_add_scalar(high_group_idx, reinterpret_cast<vector_uint32_t&>(arange_b32), MX_SF_DIVISOR / 2, group_mask_b32);
    vector_uint32_t exponent_mask, inv_scale_bias;
    asc_duplicate_scalar(exponent_mask, 0xff800000u);
    asc_duplicate_scalar(inv_scale_bias, 0x7f000000u);

    auto in_ptr = input;
    auto out_ptr = reinterpret_cast<__ubuf__ uint8_t*>(output);
    auto sf_ptr = output_sf;

    for (uint32_t idx = 0; idx < valid_rows * (kWidth / 256); ++idx) {
        vector_float val[kPairsPerStep];
        #pragma unroll
        for (uint32_t half = 0; half < 2; ++half) {
            vector_bfloat16_t raw;
            asc_loadalign(raw, in_ptr + half * 128);
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(val[2 * half]),
                      reinterpret_cast<vector_bfloat16_t&>(val[2 * half + 1]),
                      zero_bf16, raw);
        }
        in_ptr += 256;

        #pragma unroll
        for (uint32_t p = 0; p < kPairsPerStep; ++p) {
            vector_float maximum[2];
            vector_uint32_t bits[2];
            asc_abs(maximum[0], val[p], pair_mask_b32);
            asc_gather(reinterpret_cast<vector_uint32_t&>(maximum[1]),
                       reinterpret_cast<vector_uint32_t&>(maximum[0]), high_group_idx);
            #pragma unroll
            for (uint32_t g = 0; g < 2; ++g) {
                asc_reduce_max(maximum[g], maximum[g], group_mask_b32);
                asc_duplicate(maximum[g], maximum[g], pair_mask_b32);
            }
            asc_select(maximum[0], maximum[0], maximum[1], group_mask_b32);
            asc_max_scalar(maximum[0], maximum[0], 1e-4f, pair_mask_b32);
            asc_mul_scalar(maximum[0], maximum[0], 1.0f / 448.0f, pair_mask_b32);
            asc_add_scalar(bits[0], reinterpret_cast<vector_uint32_t&>(maximum[0]), 0x007fffffu, pair_mask_b32);
            asc_and(bits[0], bits[0], exponent_mask, pair_mask_b32);
            vector_uint32_t inv_scale_bits;
            asc_sub(inv_scale_bits, inv_scale_bias, bits[0], pair_mask_b32);
            asc_mul(val[p], val[p], reinterpret_cast<vector_float&>(inv_scale_bits), pair_mask_b32);
            asc_max_scalar(val[p], val[p], -448.0f, pair_mask_b32);
            asc_min_scalar(val[p], val[p], 448.0f, pair_mask_b32);

            vector_fp8_e4m3fn_t val_fp8;
            asc_float2e4m3_rn_sat(val_fp8, val[p], pair_mask_b32, ASC_DISPERSE_FIRST_QUARTER);
            asc_storealign_pack_quarter(reinterpret_cast<__ubuf__ uint32_t*>(out_ptr),
                                        reinterpret_cast<vector_uint32_t&>(val_fp8), pair_mask_b32);
            out_ptr += MX_SF_DIVISOR;

            asc_shiftright_scalar(bits[0], bits[0], 23, pair_mask_b32);
            asc_gather(bits[1], bits[0], high_group_idx);
            vector_uint8_t packed_sf_half, unused_sf_half;
            asc_intlv(packed_sf_half, unused_sf_half, reinterpret_cast<vector_uint8_t&>(bits[0]),
                      reinterpret_cast<vector_uint8_t&>(bits[1]));
            asc_storealign_1st(sf_ptr + p, reinterpret_cast<vector_int16_t&>(packed_sf_half), 0);
        }
        sf_ptr += kPairsPerStep;
    }
}

} // namespace deep_gemm::mega_moe
// END DeepSeek MIT port: include/deep_gemm/simd/mega_moe.hpp

// BEGIN PyPTO adapter: CANN expert weight layouts and HC epilogue

/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <pto/pto-inst.hpp>

namespace deep_gemm::mega_moe::cann_weights {

template <uint32_t BlockK, uint32_t Columns>
AICORE inline void load_zn_tile(uint32_t destination, __gm__ const uint8_t* weights,
                                uint32_t expert, uint32_t input_k, uint32_t output_n,
                                uint32_t destination_column, uint32_t column, uint32_t k_begin,
                                asc_load_l2_cache_mode cache_hint) {
    static_assert(BlockK == 256 && (Columns == 128 || Columns == 256));
    constexpr uint32_t kSubPanelBytes = (BlockK / 32) * 128 * 16;
    const uint64_t tile_idx = (static_cast<uint64_t>(expert) * (output_n / Columns) + (column / Columns)) *
                              (input_k / BlockK) + (k_begin / BlockK);
    const uint64_t source_offset = tile_idx * (static_cast<uint64_t>(BlockK / 32) * Columns * 16);
    auto* source = const_cast<__gm__ uint8_t*>(weights) + source_offset;
    auto* target = reinterpret_cast<__ubuf__ uint8_t*>(destination + (destination_column / 128) * kSubPanelBytes);
    asc_copy_gm2ub_align(target, source, 1, (BlockK / 32) * Columns * 16, 0, 0, false,
                         cache_hint, 0, 0);
}

#if defined(__DAV_VEC__) || defined(__CPU_SIM)
__simd_vf__ inline void expand_zn_fp4(__ubuf__ int8_t* input, __ubuf__ int8_t* output) {
    const auto mask = asc_create_mask_b8(PAT_ALL);
    vector_int8_t left, right, keep;
    asc_duplicate_scalar(reinterpret_cast<vector_uint16_t&>(left), uint16_t{4});
    asc_duplicate_scalar(right, int8_t{2});
    asc_duplicate_scalar(keep, int8_t(0x9c));
    for (uint32_t i = 0; i < 32; ++i) {
        #pragma unroll
        for (uint32_t j = 0; j < 8; ++j) {
            vector_int8_t value;
            asc_loadalign_upsample_postupdate(value, input, 128);
            asc_shiftleft(value, value, left, mask);
            asc_shiftright(value, value, right, mask);
            asc_and(value, value, keep, mask);
            asc_storealign_postupdate(output, value, 256, mask);
        }
    }
}

template <uint32_t kCols>
__simd_vf__ inline void vf_zero_bf16_row(__ubuf__ bfloat16_t* dst) {
    constexpr uint32_t kElemsPerVec = sizeof(vector_bfloat16_t) / sizeof(bfloat16_t);
    static_assert(kCols % kElemsPerVec == 0);
    const auto mask = asc_create_mask_b16(PAT_ALL);
    vector_bfloat16_t zeros;
    asc_duplicate_scalar(zeros, 0);
    #pragma unroll
    for (uint32_t col = 0; col < kCols; col += kElemsPerVec) {
        asc_storealign(dst + col, zeros, mask);
    }
}

template <uint32_t BlockK>
AICORE inline void load_routed_panel(uint32_t raw_address, __gm__ const uint8_t* first,
                                     __gm__ const uint8_t* up, bool linear1, bool native_w13,
                                     uint32_t expert, uint32_t input_k, uint32_t output_n,
                                     uint32_t n_block, uint32_t k_begin,
                                     asc_load_l2_cache_mode cache_hint) {
    static_assert(BlockK == 256);
    if (!linear1) {
        load_zn_tile<BlockK, 256>(raw_address, first, expert, input_k, output_n,
                                  0, n_block * 256, k_begin, cache_hint);
        return;
    }
    const uint32_t column = n_block * 128;
    if (native_w13) {
        // Physical NZ [expert, K/32, gate+up, 16]. Each DMA fills one half of the existing UB panel.
        constexpr uint32_t pitch = 2 * layout::kV41IntermediateHidden * 16;
        constexpr uint32_t row = 128 * 16;
        constexpr uint32_t blocks = BlockK / 32;
        const uint64_t block = static_cast<uint64_t>(expert) * (layout::kV41Hidden / 32) + k_begin / 32;
        const uint64_t begin = block * pitch + static_cast<uint64_t>(column) * 16;
        auto* dst = reinterpret_cast<__ubuf__ uint8_t*>(raw_address);
        asc_copy_gm2ub_align(dst, const_cast<__gm__ uint8_t*>(first) + begin,
                            blocks, row, 0, 0, false, cache_hint, pitch, row);
        asc_copy_gm2ub_align(dst + blocks * row, const_cast<__gm__ uint8_t*>(up) + begin,
                            blocks, row, 0, 0, false, cache_hint, pitch, row);
        return;
    }
    load_zn_tile<BlockK, 128>(raw_address, first, expert, input_k, output_n,
                              0, column, k_begin, cache_hint);
    load_zn_tile<BlockK, 128>(raw_address, up, expert, input_k, output_n,
                              128, column, k_begin, cache_hint);
}

template <uint32_t BlockK>
AICORE inline void decode_routed_panel(uint32_t raw_address, uint32_t zn_base, uint32_t stage_idx) {
    static_assert(BlockK == 256);
    expand_zn_fp4(reinterpret_cast<__ubuf__ int8_t*>(raw_address),
                  reinterpret_cast<__ubuf__ int8_t*>(zn_base + stage_idx * BlockK * 256));
}

template <uint32_t BlockK>
AICORE inline void store_routed_panel(uint32_t destination, uint32_t zn_base, uint32_t stage_idx) {
    static_assert(BlockK == 256);
    asc_copy_ub2l1(reinterpret_cast<__cbuf__ uint8_t*>(destination),
                   reinterpret_cast<__ubuf__ uint8_t*>(zn_base + stage_idx * BlockK * 256),
                   1, BlockK * 256 / 32, 0, 0);
}
#endif

#if defined(__DAV_CUBE__) || defined(__CPU_SIM)
template <uint32_t BlockK, uint32_t MadK, uint32_t MadN>
AICORE inline void copy_zn_l1_to_l0b(uint32_t destination, uint32_t source, uint32_t k_begin, uint32_t n_begin) {
    static_assert(MadN == 128);
    using Mat = pto::Tile<pto::TileType::Mat, float8_e4m3_t, BlockK, 128, pto::BLayout::RowMajor,
                          BlockK, 128, pto::SLayout::ColMajor, 512>;
    Mat tile;
    pto::TileRight<float8_e4m3_t, MadK, 128> right;
    pto::TASSIGN(tile, source + (n_begin == 128 ? BlockK * 128 : 0));
    pto::TASSIGN(right, destination);
    pto::TEXTRACT(right, tile, k_begin, 0);
}

template <uint32_t Columns>
AICORE inline void load_scale_columns(uint32_t destination, __gm__ const uint8_t* scales,
                                      uint32_t input_k, uint32_t output_n,
                                      uint32_t expert, uint32_t column, uint32_t k_begin,
                                      uint32_t valid_pairs, asc_load_l2_cache_mode cache_hint, bool shared) {
    static_assert(Columns == 128 || Columns == 256);
    constexpr uint32_t kNumColFracs = Columns / 16;
    constexpr uint32_t kL1PairCap = 32;
    constexpr uint32_t kDstStrideBytes = kL1PairCap * 32;
    auto* dst = reinterpret_cast<__cbuf__ uint8_t*>(destination);
    asc_set_gm2l1_loop_size(1, 1);
    asc_set_gm2l1_loop1_stride(0, 0);
    asc_set_gm2l1_loop2_stride(0, 0);
    if (shared) {
        const uint64_t src_stride = static_cast<uint64_t>(input_k / 64) * 32;
        const uint64_t offset = static_cast<uint64_t>(column / 16) * src_stride +
                                static_cast<uint64_t>(k_begin / 64) * 32;
        asc_copy_gm2l1_align(dst, const_cast<__gm__ uint8_t*>(scales) + offset,
                             kNumColFracs, valid_pairs * 32, 0, 0, false, cache_hint,
                             src_stride, kDstStrideBytes);
    } else {
        const uint64_t offset = ((static_cast<uint64_t>(expert) * (output_n / Columns) + (column / Columns)) *
                                 (input_k / 32) + (k_begin / 32)) * Columns;
        if (valid_pairs == kL1PairCap) {
            constexpr uint32_t kFullBytes = kNumColFracs * kDstStrideBytes;
            asc_copy_gm2l1_align(dst, const_cast<__gm__ uint8_t*>(scales) + offset,
                                 1, kFullBytes, 0, 0, false, cache_hint,
                                 kFullBytes, kFullBytes);
        } else {
            asc_copy_gm2l1_align(dst, const_cast<__gm__ uint8_t*>(scales) + offset,
                                 kNumColFracs, valid_pairs * 32, 0, 0, false, cache_hint,
                                 valid_pairs * 32, kDstStrideBytes);
        }
    }
}

AICORE inline void load_weight_scales(uint32_t destination, __gm__ const uint8_t* first,
                                      __gm__ const uint8_t* up, bool linear1,
                                      uint32_t input_k, uint32_t output_n,
                                      uint32_t expert, uint32_t n_block, uint32_t k_begin,
                                      uint32_t valid_pairs, asc_load_l2_cache_mode cache_hint, bool shared) {
    if (linear1) {
        load_scale_columns<128>(destination, first, input_k, output_n,
                                expert, n_block * 128, k_begin, valid_pairs, cache_hint, shared);
        load_scale_columns<128>(destination + 64 * 128, up, input_k, output_n,
                                expert, n_block * 128, k_begin, valid_pairs, cache_hint, shared);
    } else {
        load_scale_columns<256>(destination, first, input_k, output_n,
                                expert, n_block * 256, k_begin, valid_pairs, cache_hint, shared);
    }
}

template <uint32_t BlockK, uint32_t Columns>
AICORE inline void load_shared_columns(uint32_t destination, __gm__ const uint8_t* weights,
                                       uint32_t input_k, uint32_t output_n, uint32_t column,
                                       uint32_t k_begin, uint32_t valid_k, bool reuse_weights) {
    static_assert(BlockK == 256 && (Columns == 128 || Columns == 256));
    (void)output_n;
    const uint64_t tile_idx = static_cast<uint64_t>(column / Columns) * (input_k / BlockK) + (k_begin / BlockK);
    const uint64_t tile_offset = tile_idx * (static_cast<uint64_t>(BlockK) * Columns);
    const auto cache_hint = reuse_weights
        ? asc_load_l2_cache_mode::NORMAL_LAST_VICTIM
        : asc_load_l2_cache_mode::NOTALLOC_KEEP;
    asc_set_gm2l1_loop_size(1, 1);
    asc_set_gm2l1_loop1_stride(0, 0);
    asc_set_gm2l1_loop2_stride(0, 0);
    asc_copy_gm2l1_align(reinterpret_cast<__cbuf__ uint8_t*>(destination),
                         const_cast<__gm__ uint8_t*>(weights) + tile_offset,
                         1, Columns * valid_k, 0, 0, false, cache_hint,
                         Columns * BlockK, Columns * BlockK);
}

template <uint32_t BlockK>
AICORE inline void load_shared_panel(uint32_t destination, __gm__ const uint8_t* first,
                                     __gm__ const uint8_t* up, bool linear1,
                                     uint32_t input_k, uint32_t output_n, uint32_t n_block,
                                     uint32_t k_begin, uint32_t valid_k, bool reuse_weights) {
    if (linear1) {
        load_shared_columns<BlockK, 128>(destination, first, input_k, output_n,
                                         n_block * 128, k_begin, valid_k, reuse_weights);
        load_shared_columns<BlockK, 128>(destination + BlockK * 128, up, input_k, output_n,
                                         n_block * 128, k_begin, valid_k, reuse_weights);
    } else {
        load_shared_columns<BlockK, 256>(destination, first, input_k, output_n,
                                         n_block * 256, k_begin, valid_k, reuse_weights);
    }
}
#endif

} // namespace deep_gemm::mega_moe::cann_weights

namespace deep_gemm::mega_moe::hc_epilogue {

struct HcPostArgs {
    __gm__ float* residual = nullptr;
    __gm__ float* post_mix = nullptr;
    __gm__ float* residual_mix = nullptr;
    __gm__ float* next_hidden = nullptr;
    uint32_t total_rows = 0;
};

#if defined(MOE_HC_POST) && defined(__DAV_VEC__)
constexpr uint32_t kHcStreams = 4;
constexpr uint32_t kHcWidth = layout::kV41Hidden;
constexpr uint32_t kHcChunkWidth = layout::kV41Hidden / 2;
static_assert(kHcWidth % (2 * (sizeof(vector_bfloat16_t) / sizeof(bfloat16_t))) == 0);

template <bool kZeroCombined, uint32_t kChunkCols>
__simd_vf__ inline void vf_mix_hc_chunk(
    __ubuf__ bfloat16_t* combined, __ubuf__ float* residual, __ubuf__ float* post, __ubuf__ float* mix
) {
    constexpr uint32_t kChannels = sizeof(vector_bfloat16_t) / sizeof(bfloat16_t);
    const auto mask = asc_create_mask_b32(PAT_ALL);
    vector_bfloat16_t zeros;
    asc_duplicate_scalar(zeros, 0);
    vector_float post_coeff[kHcStreams], mix_coeff[kHcStreams][kHcStreams];
    #pragma unroll
    for (uint32_t out = 0; out < kHcStreams; ++out) {
        if constexpr (!kZeroCombined)
            asc_loadalign_brc_elem(post_coeff[out], post + out);
        #pragma unroll
        for (uint32_t in = 0; in < kHcStreams; ++in)
            asc_loadalign_brc_elem(mix_coeff[in][out], mix + in * kHcStreams + out);
    }
    for (uint32_t column = 0; column < kChunkCols; column += kChannels) {
        vector_float input[2];
        if constexpr (!kZeroCombined) {
            vector_bfloat16_t packed;
            asc_loadalign(packed, combined + column);
            asc_intlv(reinterpret_cast<vector_bfloat16_t&>(input[0]),
                      reinterpret_cast<vector_bfloat16_t&>(input[1]), zeros, packed);
        }
        vector_float old[kHcStreams][2];
        #pragma unroll
        for (uint32_t stream = 0; stream < kHcStreams; ++stream) {
            asc_loadalign(old[stream][0], residual + stream * kChunkCols + column);
            asc_loadalign(old[stream][1], residual + stream * kChunkCols + column + kChannels / 2);
        }
        #pragma unroll
        for (uint32_t stream = 0; stream < kHcStreams; ++stream) {
            vector_float value[2];
            if constexpr (kZeroCombined) {
                asc_mul(value[0], old[0][0], mix_coeff[0][stream], mask);
                asc_mul(value[1], old[0][1], mix_coeff[0][stream], mask);
            } else {
                asc_mul(value[0], input[0], post_coeff[stream], mask);
                asc_mul(value[1], input[1], post_coeff[stream], mask);
                asc_mula(value[0], old[0][0], mix_coeff[0][stream], mask);
                asc_mula(value[1], old[0][1], mix_coeff[0][stream], mask);
            }
            #pragma unroll
            for (uint32_t in = 1; in < kHcStreams; ++in) {
                asc_mula(value[0], old[in][0], mix_coeff[in][stream], mask);
                asc_mula(value[1], old[in][1], mix_coeff[in][stream], mask);
            }
            asc_storealign(residual + stream * kChunkCols + column, value[0], mask);
            asc_storealign(residual + stream * kChunkCols + column + kChannels / 2, value[1], mask);
        }
    }
}
#endif

} // namespace deep_gemm::mega_moe::hc_epilogue
// END PyPTO adapter: CANN expert weight layouts and HC epilogue

// BEGIN DeepSeek MIT port: include/deep_gemm/mega_moe.hpp

// Adapted from https://github.com/deepseek-ai/DeepGEMM-Ascend
// Revision: fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7 (MIT; see the local notice above).

#include <c_api/cache_ctrl/cache_ctrl.h>

namespace deep_gemm::mega_moe {

using layout::BLOCK_M;
using layout::BLOCK_N;
using layout::kNumCompletionMBlocks;

constexpr uint32_t kNumL0Stages = 2;
constexpr uint32_t BLOCK_K = L0ASizeBytes / BLOCK_M;

template <uint32_t kMadM>
struct MMAConfig {
    static constexpr uint32_t MAD_M = kMadM;
    static constexpr uint32_t MAD_K = L0ASizeBytes / kNumL0Stages / MAD_M;
    static constexpr uint32_t MAD_N = (L0BSizeBytes / kNumL0Stages / MAD_K) < 128u ? (L0BSizeBytes / kNumL0Stages / MAD_K) : 128u;
    static_assert(MAD_M == 128 or MAD_M == BLOCK_M);
    static_assert(BLOCK_K % MAD_K == 0 and BLOCK_N % MAD_N == 0);
    static_assert(MAD_M * BLOCK_N * sizeof(float) <= L0CSizeBytes);
};

constexpr PipeEvent<PIPE_MTE1, PIPE_M> kL0Full{0};
constexpr PipeEvent<PIPE_M, PIPE_MTE1> kL0Empty{0};

// Use the same 384 KiB for A and B in both layouts. Matching stage
// indices let a shared weight wait on the corresponding A credit.
constexpr uint32_t kNumL1AStages = layout::kShortDecode ? 4 : 3;
constexpr uint32_t kNumL1BStages = kNumL1AStages, kNumSFStages = 4;
constexpr uint32_t kL1ARows = layout::kShortDecode ? BLOCK_M / 2 : BLOCK_M;
constexpr uint32_t kL1BOffset = kNumL1AStages * kL1ARows * BLOCK_K;
static_assert(kL1ARows % FRAC_MN == 0 && kL1BOffset >= BLOCK_M * BLOCK_K);
static_assert(kL1BOffset + kNumL1BStages * L0BSizeBytes == 6 * L0BSizeBytes);
constexpr PipeEvent<PIPE_MTE2, PIPE_MTE1> kL1AFull{0}, kSFFull{kNumL1AStages};
constexpr PipeEvent<PIPE_MTE1, PIPE_MTE2> kL1AEmpty{0}, kSFEmpty{kNumL1AStages};
static_assert(kNumL1AStages + kNumSFStages <= 8);
constexpr IntraBlockEvent<0> kL1BFull{0}, kL1BEmpty{0};

// Use private credits for panels assigned to the epilogue subblock.
#if defined(MOE_PREFILL_ROWS)
constexpr bool kSplitB = true;
#else
constexpr bool kSplitB = layout::kShortDecode;
#endif
// Below this tile height R1 spends more cycles fetching weights
// than issuing MX products. Give the epilogue lane a share of K.
constexpr uint32_t kAssistMaxRows = 96;
constexpr IntraBlockEvent<1> kAuxFull{6}, kAuxEmpty{6};
constexpr uint32_t kAssistFirst = layout::kShortDecode ? 6 : 9;
constexpr uint32_t kAssistEnd = 19, kAssistStep = 3;
constexpr uint32_t kDownFirst = layout::kV41IntermediateHidden / BLOCK_K - 2;
__aicore__ inline bool is_aux_panel(bool linear1, uint32_t k_idx) {
    const uint32_t i = k_idx / BLOCK_K;

    if (!linear1)
        return layout::kShortDecode && i >= kDownFirst && i < kDownFirst + 2;
    return i >= kAssistFirst && i < kAssistEnd && (i - kAssistFirst) % kAssistStep == 0;
}
constexpr PipeEvent<PIPE_MTE2, PIPE_V> kAuxRawFull{2};
constexpr PipeEvent<PIPE_V, PIPE_MTE2> kAuxRawEmpty{2};
constexpr PipeEvent<PIPE_V, PIPE_MTE3> kAuxNZFull{2};
constexpr PipeEvent<PIPE_MTE3, PIPE_V> kAuxNZEmpty{2};

constexpr PipeEvent<PIPE_MTE2, PIPE_V> kFP4Full{0};
constexpr PipeEvent<PIPE_V, PIPE_MTE2> kFP4Empty{0};
constexpr PipeEvent<PIPE_V, PIPE_MTE3> kNZFull{0};
constexpr PipeEvent<PIPE_MTE3, PIPE_V> kNZEmpty{0};

constexpr uint32_t kCombinePushRetiredID = 13, kPayloadRetiredID = 14;

constexpr PipeEvent<PIPE_V, PIPE_S> kMetadataDone{0};
constexpr PipeEvent<PIPE_S, PIPE_V> kOffsetsFull{0};
constexpr IntraBlockEvent<0> kMetadataFull{2};

constexpr uint32_t kNumEpilogueStages = 2;
constexpr uint32_t STORE_BLOCK_M = BLOCK_M / kNumEpilogueStages;
constexpr PipeEvent<PIPE_MTE2, PIPE_V> kTopkFull{1};
constexpr PipeEvent<PIPE_V, PIPE_MTE2> kTopkEmpty{0};
constexpr PipeEvent<PIPE_V, PIPE_MTE3> kQuantFull{0};
constexpr IntraBlockEvent<1> kLinear1Full{0}, kLinear1Empty{0};
constexpr IntraBlockEvent<1> kLinear2Full{kNumEpilogueStages}, kLinear2Empty{kNumEpilogueStages};

constexpr uint32_t kNumPullStages = 3;
constexpr uint32_t kNumCommRowsPerStep = 2;
constexpr uint32_t kNumPushStages = 32, kNumPushStagesWithEarlyReduce = 3;
constexpr PipeEvent<PIPE_MTE2, PIPE_MTE3> kPullFull{0};
constexpr PipeEvent<PIPE_MTE3, PIPE_MTE2> kPullEmpty{0};

constexpr uint32_t kNumReduceStages = 2, kMaxReduceStages = 3;
static_assert(kNumPullStages + kMaxReduceStages <= kNumPipeEvents);
constexpr PipeEvent<PIPE_MTE2, PIPE_V> kReduceFull{5};
constexpr PipeEvent<PIPE_V, PIPE_MTE3> kReduceOutputFull{5};
constexpr PipeEvent<PIPE_MTE3, PIPE_MTE2> kReduceEmpty{5};
constexpr PipeEvent<PIPE_MTE3, PIPE_S> kCommDone{3};

// Events 0..1 are free during final combine_reduce for double-buffered HC residual mixing.
constexpr PipeEvent<PIPE_MTE2, PIPE_V> kHcResFull{0};
constexpr PipeEvent<PIPE_V, PIPE_MTE3> kHcOutFull{0};
constexpr PipeEvent<PIPE_MTE3, PIPE_MTE2> kHcResEmpty{0};
constexpr PipeEvent<PIPE_V, PIPE_MTE2> kHcReduceInputEmpty{5};

constexpr uint32_t kCleanupReadyID = 4;
constexpr uint32_t kCombineDoneID = 5;

constexpr auto kWriteThroughShare = static_cast<asc_store_l2_cache_mode>(12);

template <bool kLowLatency, bool kFullTopology>
struct CombineReduceState {
    static constexpr uint32_t kNumBitsPerWord = sizeof(uint32_t) * 8;

    uint32_t token_idx, channel_idx = 0, stage_idx = 0;
    uint32_t num_remaining_tokens;
    __gm__ const uint32_t* local_route_ids = nullptr;

    bool shared_output_ready = false;
    uint32_t blocking_rank_idx = 0;
    uint64_t combine_ready_prefix[layout::kMaxNumRanks]{};

    uint32_t reduced_token_mask[ceil_div(kLowLatency ? layout::kLowLatencyTokenLimit : layout::kMaxTokensPerRank,
        2 * CoreTopology<kFullTopology>::kMinCores * kNumBitsPerWord)]{};
};

#if defined(MOE_HC_POST)
constexpr uint32_t kHcReservedUBBytes =
    2 * (4 * (layout::kV41Hidden / 2) * sizeof(float)) + 256;
#else
constexpr uint32_t kHcReservedUBBytes = 0;
#endif

template <uint32_t kNumTopk>
__aicore__ constexpr auto make_reduce_buffer(uint32_t addr = 0, uint32_t end_addr = UBSizeBytes) {
    using ConfigT = layout::Config<kNumTopk>;
    constexpr uint32_t kNumInputs = ConfigT::num_topk + (ConfigT::num_shared_experts > 0);
    constexpr uint32_t kNumChannelsPerVector = sizeof(vector_bfloat16_t) / sizeof(bfloat16_t);
    const uint32_t num_available_bytes = addr <= end_addr ? end_addr - addr : 0;
    const uint32_t num_channels = num_available_bytes / (kNumReduceStages * kNumInputs * sizeof(bfloat16_t)) /
        kNumChannelsPerVector * kNumChannelsPerVector;
    return ub_ptr<bfloat16_t>(kNumInputs, ConfigT::hidden < num_channels ? ConfigT::hidden : num_channels, addr);
}

template <uint32_t kNumTopk>
__aicore__ constexpr uint32_t final_reduce_stages() {
    constexpr uint32_t kEnd = UBSizeBytes - kDataBlockBytes - kHcReservedUBBytes;
    constexpr uint32_t kFit = kEnd / make_reduce_buffer<kNumTopk>(0, kEnd).size_per_stage();
    return kFit < kMaxReduceStages ? kFit : kMaxReduceStages;
}

template <uint32_t kNumTopk, bool kLowLatency, bool kFullTopology, uint32_t kPreloadStages = 0, typename slot_t = void>
__aicore__ __attribute__((always_inline)) inline bool advance_combine_reduce(
    const layout::Workspace<kNumTopk>& kWorkspace,
                                              __gm__ uint8_t* buffer, __gm__ bfloat16_t* output,
                                              uint32_t num_tokens, CombineReduceState<kLowLatency, kFullTopology>& state,
                                              const ub_ptr<bfloat16_t>& ub_reduce_inputs,
                                              CoreTopology<kFullTopology> topology,
                                              const hc_epilogue::HcPostArgs& hc_args,
                                              uint32_t& hc_parity,
                                              uint32_t num_steps = ~0u,
                                              slot_t* slots = nullptr,
                                              uint32_t* hc_prefetch_tok = nullptr) {
    using ConfigT = layout::Config<kNumTopk>;
    const auto& kConfig = kWorkspace.config;
    constexpr bool kHasSharedExperts = ConfigT::num_shared_experts > 0;
    constexpr uint32_t kNumInputs = ConfigT::num_topk + kHasSharedExperts;

    const uint32_t num_chunk_channels = ub_reduce_inputs.shape_n;
    const auto combine_input = kWorkspace.combine_input.get_ptr(buffer);
    auto& stage_idx = state.stage_idx;

    const auto emit_chunk = [&](uint32_t reduce_stage_idx, uint32_t token_idx, uint32_t channel_base,
                                uint32_t num_inputs, uint32_t num_channels) __aicore__ {
        notify<PIPE_MTE2, PIPE_V>(kReduceFull, reduce_stage_idx);
        const auto ub_inputs = ub_reduce_inputs[reduce_stage_idx].ptr();
#if defined(MOE_HC_POST) && defined(__DAV_VEC__)
        if constexpr (kPreloadStages > 0) {
            constexpr uint32_t kHalfCols = hc_epilogue::kHcChunkWidth;
            constexpr uint32_t kHalfBytes = hc_epilogue::kHcStreams * kHalfCols * sizeof(float);
            constexpr uint32_t kHcBase = UBSizeBytes - kDataBlockBytes - kHcReservedUBBytes;
            auto* res0 = reinterpret_cast<__ubuf__ float*>(kHcBase);
            auto* res1 = reinterpret_cast<__ubuf__ float*>(kHcBase + kHalfBytes);
            const uint32_t p = hc_parity & 1u;
            ++hc_parity;
            auto* post_ub = reinterpret_cast<__ubuf__ float*>(kHcBase + 2 * kHalfBytes + p * 128);
            auto* mix_ub = reinterpret_cast<__ubuf__ float*>(kHcBase + 2 * kHalfBytes + p * 128 + 32);
            const uint64_t res_row_offset = static_cast<uint64_t>(token_idx) * hc_epilogue::kHcStreams * kConfig.hidden;
            const bool prefetched = (hc_prefetch_tok != nullptr and *hc_prefetch_tok == token_idx);
            if (prefetched)
                *hc_prefetch_tok = ~0u;

            if (not prefetched) {
                // Overlap first half residual + coeff DMA with vf_combine_reduce on PIPE_V.
                wait<PIPE_MTE3, PIPE_MTE2>(kHcResEmpty, 0);
                copy_gm_to_ub(post_ub, hc_args.post_mix + token_idx * hc_epilogue::kHcStreams,
                              1, hc_epilogue::kHcStreams, hc_epilogue::kHcStreams * sizeof(float));
                copy_gm_to_ub(mix_ub, hc_args.residual_mix + token_idx * hc_epilogue::kHcStreams * hc_epilogue::kHcStreams,
                              1, hc_epilogue::kHcStreams * hc_epilogue::kHcStreams,
                              hc_epilogue::kHcStreams * hc_epilogue::kHcStreams * sizeof(float));
                asc_copy_gm2ub_align(res0, hc_args.residual + res_row_offset,
                                     hc_epilogue::kHcStreams, kHalfCols * sizeof(float), 0, 0, false,
                                     asc_load_l2_cache_mode::NOTALLOC_KEEP,
                                     kConfig.hidden * sizeof(float), kHalfCols * sizeof(float));
                notify<PIPE_MTE2, PIPE_V>(kHcResFull, 0);
            }

            wait<PIPE_MTE2, PIPE_V>(kReduceFull, reduce_stage_idx);
            vf_combine_reduce(ub_inputs, num_inputs, num_channels);

            if (not prefetched) {
                wait<PIPE_MTE3, PIPE_MTE2>(kHcResEmpty, 1);
                asc_copy_gm2ub_align(res1, hc_args.residual + res_row_offset + kHalfCols,
                                     hc_epilogue::kHcStreams, kHalfCols * sizeof(float), 0, 0, false,
                                     asc_load_l2_cache_mode::NOTALLOC_KEEP,
                                     kConfig.hidden * sizeof(float), kHalfCols * sizeof(float));
                notify<PIPE_MTE2, PIPE_V>(kHcResFull, 1);
            }

            wait<PIPE_MTE2, PIPE_V>(kHcResFull, 0);
            hc_epilogue::vf_mix_hc_chunk<false, kHalfCols>(ub_inputs, res0, post_ub, mix_ub);
            notify<PIPE_V, PIPE_MTE3>(kHcOutFull, 0);
            wait<PIPE_V, PIPE_MTE3>(kHcOutFull, 0);
            asc_copy_ub2gm_align(hc_args.next_hidden + res_row_offset, res0,
                                 hc_epilogue::kHcStreams, kHalfCols * sizeof(float),
                                 kWriteThroughShare,
                                 kConfig.hidden * sizeof(float), kHalfCols * sizeof(float));
            notify<PIPE_MTE3, PIPE_MTE2>(kHcResEmpty, 0);

            wait<PIPE_MTE2, PIPE_V>(kHcResFull, 1);
            hc_epilogue::vf_mix_hc_chunk<false, kHalfCols>(ub_inputs + kHalfCols, res1, post_ub, mix_ub);
            notify<PIPE_V, PIPE_MTE2>(kHcReduceInputEmpty, reduce_stage_idx);
            notify<PIPE_V, PIPE_MTE3>(kHcOutFull, 1);
            wait<PIPE_V, PIPE_MTE3>(kHcOutFull, 1);
            asc_copy_ub2gm_align(hc_args.next_hidden + res_row_offset + kHalfCols, res1,
                                 hc_epilogue::kHcStreams, kHalfCols * sizeof(float),
                                 kWriteThroughShare,
                                 kConfig.hidden * sizeof(float), kHalfCols * sizeof(float));
            notify<PIPE_MTE3, PIPE_MTE2>(kHcResEmpty, 1);
            return;
        }
#endif
        (void)hc_args;
        (void)hc_parity;
        (void)hc_prefetch_tok;
        wait<PIPE_MTE2, PIPE_V>(kReduceFull, reduce_stage_idx);
#if defined(MOE_PREFILL_ROWS)
        if (num_inputs == kNumInputs)
            vf_combine_reduce<kNumInputs>(ub_inputs, kNumInputs, num_channels);
        else
#endif
            vf_combine_reduce(ub_inputs, num_inputs, num_channels);
        notify<PIPE_V, PIPE_MTE3>(kReduceOutputFull, reduce_stage_idx);
        wait<PIPE_V, PIPE_MTE3>(kReduceOutputFull, reduce_stage_idx);
        copy_ub_to_gm(output + static_cast<uint64_t>(token_idx) * kConfig.hidden + channel_base,
                      ub_inputs, 1, num_channels,
                      num_channels * sizeof(bfloat16_t), kWriteThroughShare);
        notify<PIPE_MTE3, PIPE_MTE2>(kReduceEmpty, reduce_stage_idx);
    };

    const auto is_route_ready = [&](uint32_t dst_metadata) __aicore__ {
        const uint32_t dst_rank_idx = dst_metadata >> 24, dst_m_block_idx = dst_metadata & 0x00ffffffu;
        auto& ready_prefix = state.combine_ready_prefix[dst_rank_idx];
        if (dst_m_block_idx >= ready_prefix)
            ready_prefix = asc_load_dev(kWorkspace.combine_ready_prefix.get_ptr(buffer, dst_rank_idx));
        if (dst_m_block_idx < ready_prefix)
            return true;
        state.blocking_rank_idx = dst_rank_idx;
        return false;
    };

    if (kHasSharedExperts and state.num_remaining_tokens > 0 and not state.shared_output_ready)
        state.shared_output_ready = comm::is_block_ready(kWorkspace, buffer, layout::kLinear2Ready, 0,
            min(ceil_div(num_tokens, BLOCK_M) * ConfigT::get_num_linear2_n_blocks(), topology.cores()));

    const uint32_t vectors = topology.vectors();

    if constexpr (kPreloadStages > 0) {
        static_assert(kNumInputs < 32, "Preload bitmask requires fewer than 32 inputs");
        for (bool emitted = true; emitted and state.num_remaining_tokens > 0;) {
            emitted = false;
            #pragma unroll
            for (uint32_t s = 0; s < kPreloadStages; ++ s) {
                auto& slot = slots[s];
                if (slot.tok == ~0u and state.token_idx < num_tokens) {
#if defined(MOE_HC_POST) && defined(__DAV_VEC__)
                    wait<PIPE_V, PIPE_MTE2>(kHcReduceInputEmpty, s);
#else
                    wait<PIPE_MTE3, PIPE_MTE2>(kReduceEmpty, s);
#endif
                    // Bit 0 is shared expert; bits 1..num_topk are TopK 0..num_topk-1 in public FP32 order.
                    uint32_t valid = uint32_t{kHasSharedExperts};
                    const auto consume = [&](uint32_t i, uint32_t expert_idx) __aicore__ {
                        const uint32_t meta = expert_idx >= kConfig.num_experts ?
                            ~uint32_t{0} : (kConfig.div_local_experts(expert_idx) << 24) | 0x00ffffffu;
                        slot.meta[i] = meta;
                        if (meta != ~uint32_t{0})
                            valid |= 1u << (i + uint32_t{kHasSharedExperts});
                    };
                    auto* ids = const_cast<__gm__ uint32_t*>(state.local_route_ids + state.token_idx * ConfigT::num_topk);
                    // Six contiguous target indices fit three aligned reads. Retain
                    // the scalar path for other row widths and unaligned views.
#ifdef MEGA_MHC_FFN
                    constexpr bool compact = kCompactFfn;
#else
                    constexpr bool compact = false;
#endif
                    if (compact && ConfigT::num_topk == 6 && (reinterpret_cast<uintptr_t>(ids) & 7u) == 0) {
                        #pragma unroll
                        for (uint32_t i = 0; i < ConfigT::num_topk; i += 2) {
                            const uint64_t routes = asc_load_dev(reinterpret_cast<__gm__ uint64_t*>(ids + i));
                            consume(i, static_cast<uint32_t>(routes));
                            consume(i + 1, static_cast<uint32_t>(routes >> 32));
                        }
                    } else {
                        #pragma unroll
                        for (uint32_t i = 0; i < ConfigT::num_topk; ++i)
                            consume(i, asc_load_dev(ids + i));
                    }
                    slot.tok = state.token_idx;
                    slot.valid = valid;
                    slot.pending = valid;
                    state.token_idx += vectors;
                }
                for (uint32_t bit = 0; slot.pending and bit < kNumInputs; ++ bit) {
                    if (!(slot.pending & (1u << bit)))
                        continue;
                    const bool is_shared_bit = kHasSharedExperts and bit == 0;
                    const uint32_t topk_slot = is_shared_bit ? ConfigT::num_topk : (bit - uint32_t{kHasSharedExperts});
                    if (is_shared_bit ? state.shared_output_ready : is_route_ready(slot.meta[topk_slot])) {
                        const uint32_t dst_row = static_cast<uint32_t>(asc_popc(slot.valid & ((1u << bit) - 1u)));
                        copy_gm_to_ub(ub_reduce_inputs[s].ptr() + dst_row * ConfigT::hidden,
                                      combine_input + kConfig.get_combine_m_idx(topk_slot, slot.tok) * ConfigT::hidden,
                                      1, ConfigT::hidden, ConfigT::hidden * sizeof(bfloat16_t),
                                      asc_load_l2_cache_mode::NOTALLOC_DROP);
                        slot.pending &= ~(1u << bit);
                    }
                }
#if defined(MOE_HC_POST) && defined(__DAV_VEC__)
                if (s == 0 and slot.tok != ~0u and slot.pending != 0 and
                        hc_prefetch_tok != nullptr and *hc_prefetch_tok == ~0u) {
                    constexpr uint32_t kHalfCols = hc_epilogue::kHcChunkWidth;
                    constexpr uint32_t kHalfBytes = hc_epilogue::kHcStreams * kHalfCols * sizeof(float);
                    constexpr uint32_t kHcBase = UBSizeBytes - kDataBlockBytes - kHcReservedUBBytes;
                    auto* res0 = reinterpret_cast<__ubuf__ float*>(kHcBase);
                    auto* res1 = reinterpret_cast<__ubuf__ float*>(kHcBase + kHalfBytes);
                    const uint32_t p = hc_parity & 1u;
                    auto* post_ub = reinterpret_cast<__ubuf__ float*>(kHcBase + 2 * kHalfBytes + p * 128);
                    auto* mix_ub = reinterpret_cast<__ubuf__ float*>(kHcBase + 2 * kHalfBytes + p * 128 + 32);
                    const uint64_t res_row_offset = static_cast<uint64_t>(slot.tok) * hc_epilogue::kHcStreams * kConfig.hidden;

                    wait<PIPE_MTE3, PIPE_MTE2>(kHcResEmpty, 0);
                    copy_gm_to_ub(post_ub, hc_args.post_mix + slot.tok * hc_epilogue::kHcStreams,
                                  1, hc_epilogue::kHcStreams, hc_epilogue::kHcStreams * sizeof(float));
                    copy_gm_to_ub(mix_ub, hc_args.residual_mix + slot.tok * hc_epilogue::kHcStreams * hc_epilogue::kHcStreams,
                                  1, hc_epilogue::kHcStreams * hc_epilogue::kHcStreams,
                                  hc_epilogue::kHcStreams * hc_epilogue::kHcStreams * sizeof(float));
                    asc_copy_gm2ub_align(res0, hc_args.residual + res_row_offset,
                                         hc_epilogue::kHcStreams, kHalfCols * sizeof(float), 0, 0, false,
                                         asc_load_l2_cache_mode::NOTALLOC_KEEP,
                                         kConfig.hidden * sizeof(float), kHalfCols * sizeof(float));
                    notify<PIPE_MTE2, PIPE_V>(kHcResFull, 0);

                    wait<PIPE_MTE3, PIPE_MTE2>(kHcResEmpty, 1);
                    asc_copy_gm2ub_align(res1, hc_args.residual + res_row_offset + kHalfCols,
                                         hc_epilogue::kHcStreams, kHalfCols * sizeof(float), 0, 0, false,
                                         asc_load_l2_cache_mode::NOTALLOC_KEEP,
                                         kConfig.hidden * sizeof(float), kHalfCols * sizeof(float));
                    notify<PIPE_MTE2, PIPE_V>(kHcResFull, 1);
                    *hc_prefetch_tok = slot.tok;
                }
#endif
                if (slot.tok != ~0u and slot.pending == 0) {
#if defined(MOE_HC_POST) && defined(__DAV_VEC__)
                    if (hc_prefetch_tok != nullptr and *hc_prefetch_tok != ~0u and slot.tok != *hc_prefetch_tok)
                        continue;
#endif
                    emit_chunk(s, slot.tok, 0, static_cast<uint32_t>(asc_popc(slot.valid)), kConfig.hidden);
                    slot.tok = ~0u;
                    -- state.num_remaining_tokens;
                    emitted = true;
                }
            }
        }
        return state.num_remaining_tokens == 0;
    }

    if (kHasSharedExperts and state.num_remaining_tokens > 0 and not state.shared_output_ready)
        return false;

    while (state.num_remaining_tokens > 0) {
        const uint32_t cursor = state.token_idx;
        const uint32_t next_token_idx = cursor + vectors < num_tokens ? cursor + vectors : cursor % vectors;
        const uint32_t word_idx = cursor / (vectors * state.kNumBitsPerWord);
        const uint32_t token_bit = 1u << (cursor / vectors % state.kNumBitsPerWord);

        const uint32_t completed_mask = state.reduced_token_mask[word_idx];
        if (completed_mask & token_bit) {
            const uint32_t next_bit_idx = asc_ffz(static_cast<uint64_t>(completed_mask | (token_bit - 1u)));
            const uint32_t next_pending_token_idx = (word_idx * state.kNumBitsPerWord + next_bit_idx) * vectors + cursor % vectors;
            state.token_idx = next_pending_token_idx < num_tokens ? next_pending_token_idx : cursor % vectors;
            continue;
        }
        uint32_t token_idx = cursor;
#if defined(MOE_PREFILL_ROWS)
        // Vary each vector lane's row within a full stripe. This evens out the
        // work left after the last expert publishes a completion prefix.
        if constexpr (kFullTopology && !kLowLatency) {
            if (cursor < num_tokens / vectors * vectors)
                token_idx ^= (cursor / vectors * 11u) & (vectors - 1);
        }
#endif

        bool all_routes_valid = state.channel_idx == 0;
        if (state.channel_idx == 0) {
            for (uint32_t topk_slot_idx = 0; topk_slot_idx < ConfigT::num_topk; ++ topk_slot_idx) {
                const uint32_t token_topk_idx = token_idx * ConfigT::num_topk + topk_slot_idx;
                uint32_t dst_metadata;
                if constexpr (kLowLatency) {
                    const uint32_t expert_idx = asc_load_dev(
                        const_cast<__gm__ uint32_t*>(state.local_route_ids + token_topk_idx));
                    dst_metadata = expert_idx >= kConfig.num_experts ?
                        ~uint32_t{0} : (kConfig.div_local_experts(expert_idx) << 24) | 0x00ffffffu;
                } else {
                    dst_metadata = asc_load_dev(kWorkspace.token_dst_metadata.get_ptr(buffer, token_topk_idx));
                }
                if (dst_metadata == ~uint32_t{0}) {
                    all_routes_valid = false;
                } else if (not is_route_ready(dst_metadata)) {
                    state.token_idx = next_token_idx;
                    return false;
                }
            }
        }

        for (uint32_t channel_base = state.channel_idx; channel_base < kConfig.hidden; channel_base += num_chunk_channels) {
            const uint32_t num_channels = min(kConfig.hidden - channel_base, num_chunk_channels);
            wait<PIPE_MTE3, PIPE_MTE2>(kReduceEmpty, stage_idx);

            uint32_t num_inputs = 0;
            for (uint32_t input_order = 0; input_order < kNumInputs; ++ input_order) {
                const uint32_t topk_slot_idx = kHasSharedExperts ?
                    (input_order == 0 ? kConfig.num_topk : input_order - 1) : input_order;
                if (not all_routes_valid and topk_slot_idx < kConfig.num_topk) {
                    uint32_t dst_meta;
                    if constexpr (kLowLatency) {
                        const uint32_t expert_idx = asc_load_dev(
                            const_cast<__gm__ uint32_t*>(state.local_route_ids + token_idx * kConfig.num_topk + topk_slot_idx));
                        dst_meta = expert_idx >= kConfig.num_experts ? ~uint32_t{0} : 0u;
                    } else {
                        dst_meta = asc_load_dev(kWorkspace.token_dst_metadata.get_ptr(buffer, token_idx * kConfig.num_topk + topk_slot_idx));
                    }
                    if (dst_meta == ~uint32_t{0})
                        continue;
                }
                const auto src = combine_input + kConfig.get_combine_m_idx(topk_slot_idx, token_idx) * kConfig.hidden + channel_base;
                copy_gm_to_ub(ub_reduce_inputs[stage_idx].ptr() + num_inputs * num_channels,
                              src, 1, num_channels, num_channels * sizeof(bfloat16_t), asc_load_l2_cache_mode::NOTALLOC_KEEP);
                ++ num_inputs;
            }
            emit_chunk(stage_idx, token_idx, channel_base, num_inputs, num_channels);
            stage_idx = (stage_idx + 1) % kNumReduceStages;

            state.channel_idx = channel_base + num_channels;
            if (state.channel_idx == kConfig.hidden) {
                state.channel_idx = 0;
                state.token_idx = next_token_idx;
                state.reduced_token_mask[word_idx] |= token_bit;
                -- state.num_remaining_tokens;
            }

            if (-- num_steps == 0)
                return state.num_remaining_tokens == 0;
        }
    }
    return true;
}

#if defined(MOE_HC_POST) && defined(__DAV_VEC__)
__aicore__ inline void mix_hc_tail_row(uint32_t token_idx, const hc_epilogue::HcPostArgs& hc_args, uint32_t& hc_parity) {
    constexpr uint32_t kHalfCols = hc_epilogue::kHcChunkWidth;
    constexpr uint32_t kHalfBytes = hc_epilogue::kHcStreams * kHalfCols * sizeof(float);
    constexpr uint32_t kHcBase = UBSizeBytes - kDataBlockBytes - kHcReservedUBBytes;
    auto* res0 = reinterpret_cast<__ubuf__ float*>(kHcBase);
    auto* res1 = reinterpret_cast<__ubuf__ float*>(kHcBase + kHalfBytes);
    const uint32_t p = hc_parity & 1u;
    ++hc_parity;
    auto* mix_ub = reinterpret_cast<__ubuf__ float*>(kHcBase + 2 * kHalfBytes + p * 128 + 32);
    const uint64_t res_row_offset = static_cast<uint64_t>(token_idx) * hc_epilogue::kHcStreams * hc_epilogue::kHcWidth;

    wait<PIPE_MTE3, PIPE_MTE2>(kHcResEmpty, 0);
    copy_gm_to_ub(mix_ub, hc_args.residual_mix + token_idx * hc_epilogue::kHcStreams * hc_epilogue::kHcStreams,
                  1, hc_epilogue::kHcStreams * hc_epilogue::kHcStreams,
                  hc_epilogue::kHcStreams * hc_epilogue::kHcStreams * sizeof(float));
    asc_copy_gm2ub_align(res0, hc_args.residual + res_row_offset,
                         hc_epilogue::kHcStreams, kHalfCols * sizeof(float), 0, 0, false,
                         asc_load_l2_cache_mode::NOTALLOC_KEEP,
                         hc_epilogue::kHcWidth * sizeof(float), kHalfCols * sizeof(float));
    notify<PIPE_MTE2, PIPE_V>(kHcResFull, 0);

    wait<PIPE_MTE3, PIPE_MTE2>(kHcResEmpty, 1);
    asc_copy_gm2ub_align(res1, hc_args.residual + res_row_offset + kHalfCols,
                         hc_epilogue::kHcStreams, kHalfCols * sizeof(float), 0, 0, false,
                         asc_load_l2_cache_mode::NOTALLOC_KEEP,
                         hc_epilogue::kHcWidth * sizeof(float), kHalfCols * sizeof(float));
    notify<PIPE_MTE2, PIPE_V>(kHcResFull, 1);

    wait<PIPE_MTE2, PIPE_V>(kHcResFull, 0);
    hc_epilogue::vf_mix_hc_chunk<true, kHalfCols>(nullptr, res0, nullptr, mix_ub);
    notify<PIPE_V, PIPE_MTE3>(kHcOutFull, 0);
    wait<PIPE_V, PIPE_MTE3>(kHcOutFull, 0);
    asc_copy_ub2gm_align(hc_args.next_hidden + res_row_offset, res0,
                         hc_epilogue::kHcStreams, kHalfCols * sizeof(float),
                         kWriteThroughShare,
                         hc_epilogue::kHcWidth * sizeof(float), kHalfCols * sizeof(float));
    notify<PIPE_MTE3, PIPE_MTE2>(kHcResEmpty, 0);

    wait<PIPE_MTE2, PIPE_V>(kHcResFull, 1);
    hc_epilogue::vf_mix_hc_chunk<true, kHalfCols>(nullptr, res1, nullptr, mix_ub);
    notify<PIPE_V, PIPE_MTE3>(kHcOutFull, 1);
    wait<PIPE_V, PIPE_MTE3>(kHcOutFull, 1);
    asc_copy_ub2gm_align(hc_args.next_hidden + res_row_offset + kHalfCols, res1,
                         hc_epilogue::kHcStreams, kHalfCols * sizeof(float),
                         kWriteThroughShare,
                         hc_epilogue::kHcWidth * sizeof(float), kHalfCols * sizeof(float));
    notify<PIPE_MTE3, PIPE_MTE2>(kHcResEmpty, 1);
}
#endif

template <uint32_t kNumTopk, bool kLowLatency, bool kFullTopology, typename epilogue_fn_t>
__aicore__ __forceinline__ void combine_reduce(const layout::Workspace<kNumTopk>& kWorkspace,
                                               __gm__ uint8_t* buffer, __gm__ bfloat16_t* output,
                                               uint32_t num_tokens, uint32_t rank_idx, uint32_t aiv_idx,
                                               CombineReduceState<kLowLatency, kFullTopology>& reduce,
                                               CoreTopology<kFullTopology> topology,
                                               const hc_epilogue::HcPostArgs& hc_args,
                                               const epilogue_fn_t& poll_epilogue) {
    using ConfigT = layout::Config<kNumTopk>;
    const auto& kConfig = kWorkspace.config;
    notify<PIPE_MTE3, PIPE_S>(kCommDone);
    wait<PIPE_MTE3, PIPE_S>(kCommDone);
    if constexpr (not kLowLatency) {
        wait<PIPE_MTE3, PIPE_MTE2, kNumReduceStages>(kReduceEmpty);
        reduce.stage_idx = 0;
    }

    constexpr uint32_t kEnd = UBSizeBytes - kDataBlockBytes - kHcReservedUBBytes;
    constexpr auto ub_reduce_inputs = make_reduce_buffer<kNumTopk>(0, kEnd);
    static_assert(ub_reduce_inputs.shape_n > 0, "Combine UB overflow");
    constexpr uint32_t kPreloadStages = (not kLowLatency or
        ConfigT::num_topk + (ConfigT::num_shared_experts > 0) >= 32 or ub_reduce_inputs.shape_n < ConfigT::hidden) ?
        0 : final_reduce_stages<kNumTopk>();
#if defined(MOE_HC_POST)
    static_assert(kPreloadStages > 0, "Fused HC epilogue requires full-row preload combine stages");
#endif
    constexpr uint32_t kActiveStages = kPreloadStages > 0 ? kPreloadStages : kNumReduceStages;
#if defined(MOE_HC_POST) && defined(__DAV_VEC__)
    notify<PIPE_V, PIPE_MTE2, kActiveStages>(kHcReduceInputEmpty);
#else
    notify<PIPE_MTE3, PIPE_MTE2, kActiveStages>(kReduceEmpty);
#endif

    uint32_t hc_parity = 0;
#if defined(MOE_HC_POST) && defined(__DAV_VEC__)
    notify<PIPE_MTE3, PIPE_MTE2, 2>(kHcResEmpty);
    // Idle lanes can expand inactive tail rows immediately while active lanes wait on peers.
    const uint32_t vectors = topology.vectors();
    uint32_t next_tail_tok = num_tokens + (vectors - 1 - aiv_idx);
    uint32_t hc_prefetch_tok = ~0u;
#endif

    struct { uint32_t tok = ~0u, valid = 0, pending = 0, meta[ConfigT::num_topk]{}; } slots[kPreloadStages ? kPreloadStages : 1]{};
    comm::wait_until([&]() __aicore__ {
        const uint32_t prev_rem = reduce.num_remaining_tokens;
#if defined(MOE_HC_POST) && defined(__DAV_VEC__)
        uint32_t* prefetch_ptr = next_tail_tok >= hc_args.total_rows ? &hc_prefetch_tok : nullptr;
#else
        uint32_t* prefetch_ptr = nullptr;
#endif
        const bool reduce_done = advance_combine_reduce<kNumTopk, kLowLatency, kFullTopology, kPreloadStages>(
            kWorkspace, buffer, output, num_tokens, reduce, ub_reduce_inputs, topology, hc_args, hc_parity, ~0u, slots, prefetch_ptr);
#if defined(MOE_HC_POST) && defined(__DAV_VEC__)
        if (reduce.num_remaining_tokens == prev_rem and next_tail_tok < hc_args.total_rows) {
            mix_hc_tail_row(next_tail_tok, hc_args, hc_parity);
            next_tail_tok += vectors;
            return false;
        }
#endif
        if (poll_epilogue() and reduce_done)
            return true;
        if constexpr (kLowLatency) {
            if (reduce.num_remaining_tokens == prev_rem)
                comm::backoff();
        }
        return false;
    });

#if defined(MOE_HC_POST) && defined(__DAV_VEC__)
    wait<PIPE_V, PIPE_MTE2, kActiveStages>(kHcReduceInputEmpty);
#else
    wait<PIPE_MTE3, PIPE_MTE2, kActiveStages>(kReduceEmpty);
#endif

#if defined(MOE_HC_POST) && defined(__DAV_VEC__)
    for (; next_tail_tok < hc_args.total_rows; next_tail_tok += topology.vectors())
        mix_hc_tail_row(next_tail_tok, hc_args, hc_parity);
    wait<PIPE_MTE3, PIPE_MTE2, 2>(kHcResEmpty);
#endif

    for (uint32_t peer_idx = aiv_idx; peer_idx < kConfig.num_ranks; peer_idx += topology.vectors()) {
        const auto ready_prefix_ptr = kWorkspace.combine_ready_prefix.get_ptr(buffer, peer_idx);
        comm::wait_until([&]() __aicore__ {
            if (asc_load_dev(ready_prefix_ptr) == ~uint64_t{0})
                return true;
            comm::backoff();
            return false;
        });
    }
}

template <uint32_t kNumTopk, bool kLowLatency, bool kFullTopology>
__aicore__ __attribute__((always_inline)) inline void aiv0_weight_pipeline(
    const layout::Workspace<kNumTopk>& kWorkspace,
                                            __gm__ uint8_t* buffer, __gm__ bfloat16_t* output,
                                            uint32_t num_tokens, CombineReduceState<kLowLatency, kFullTopology>& reduce,
                                            uint32_t num_routed_m_blocks, const layout::Weights& weights,
                                            bool native_w13, uint32_t core_idx, CoreTopology<kFullTopology> topology,
                                            const hc_epilogue::HcPostArgs& hc_args) {
    using ConfigT = layout::Config<kNumTopk>;
    constexpr l1_ptr<float8_e4m3_t, Major::K> l1b(BLOCK_N, BLOCK_K, kL1BOffset);

    // Streaming Prefill overlaps FP4 expansion with the previous NZ tile's UB-to-L1 copy.
#if defined(MOE_PREFILL_ROWS)
    constexpr uint32_t kNumFP4Stages = kLowLatency ? 4 : 2;
    constexpr uint32_t kNumNZStages = 2;
#else
    constexpr uint32_t kNumFP4Stages = 4;
    constexpr uint32_t kNumNZStages = kLowLatency ? 2 : 1;
#endif
    constexpr ub_ptr<uint8_t> ub_fp4(1, L0BSizeBytes / 2);
    constexpr ub_ptr<uint8_t> ub_nz(1, L0BSizeBytes, ub_fp4.offset(kNumFP4Stages));
    constexpr auto ub_reduce_inputs = make_reduce_buffer<kNumTopk>(ub_nz.offset(kNumNZStages));
    static_assert(ub_nz.offset(kNumNZStages) <= UBSizeBytes && (kLowLatency || ub_reduce_inputs.shape_n > 0),
                  "AIV0 UB overflow");

    notify<PIPE_V, PIPE_MTE2, kNumFP4Stages>(kFP4Empty);
    notify<PIPE_MTE3, PIPE_V, kNumNZStages>(kNZEmpty);

    sched::LinearTaskState schedule{{0, 0, ~0u, ~0u}};
    sched::ExpertCursor<kNumTopk, kLowLatency> expert_cursors[2]{};
    uint32_t fp4_stage_idx = 0, nz_stage_idx = 0;
    uint32_t l1b_stage_idx = 0;
    uint32_t dummy_parity = 0;
    static_assert(kNumL1BStages <= kAssistFirst && kNumL1BStages <= kDownFirst);
    constexpr bool split_b = kSplitB && kFullTopology && kLowLatency && kNumTopk == 6;
    bool had_routed_task = false;

    while (true) {
        sched::BlockPhase block_phase;
        const auto task_idx = sched::take_linear_task<kNumTopk, kLowLatency>(
            num_tokens, num_routed_m_blocks, schedule, core_idx, block_phase, topology);
        if (block_phase == sched::BlockPhase::kDone)
            break;
        had_routed_task = true;

        const bool is_linear1 = block_phase == sched::BlockPhase::kLinear1;
        const uint32_t num_n_blocks = is_linear1 ? ConfigT::get_num_linear1_n_blocks() : ConfigT::get_num_linear2_n_blocks();
        const uint32_t num_k = is_linear1 ? ConfigT::hidden : ConfigT::intermediate_hidden;
        const uint32_t output_n = is_linear1 ? ConfigT::intermediate_hidden : ConfigT::hidden;
        const uint32_t pool_block_idx = task_idx / num_n_blocks;
        const uint32_t n_block_idx = task_idx % num_n_blocks;
        const uint32_t layer_idx = is_linear1 ? 0 : 1;
        const uint32_t valid_m = expert_cursors[layer_idx].advance_to(kWorkspace, buffer, pool_block_idx, topology);
        const auto weight_l2_hint = pool_block_idx + 1 < expert_cursors[layer_idx].pool_block_end ?
            asc_load_l2_cache_mode::NORMAL_LAST_VICTIM : (expert_cursors[layer_idx].num_expert_m_blocks > 1 ?
                asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM : asc_load_l2_cache_mode::NOTALLOC_KEEP);
        const uint32_t weight_expert = expert_cursors[layer_idx].local_expert_idx;
        const auto first_weight = is_linear1 ? weights.l1.data : weights.l2.data;
        const auto up_weight = weights.l1_up.data;

        for (uint32_t k_idx = 0; k_idx < num_k; k_idx += BLOCK_K) {
            if constexpr (split_b) {
                if (valid_m <= kAssistMaxRows && is_aux_panel(is_linear1, k_idx)) {
                    l1b_stage_idx = (l1b_stage_idx + 1) % kNumL1BStages;
                    continue;
                }
            }
            wait<PIPE_V, PIPE_MTE2>(kFP4Empty, fp4_stage_idx);
#ifdef __DAV_VEC__
            cann_weights::load_routed_panel<BLOCK_K>(
                ub_fp4[fp4_stage_idx].addr, first_weight, up_weight, is_linear1, native_w13,
                weight_expert, num_k, output_n, n_block_idx, k_idx, weight_l2_hint);
#else
            (void)weight_l2_hint;
            (void)weight_expert;
            (void)first_weight;
            (void)up_weight;
#endif
            notify<PIPE_MTE2, PIPE_V>(kFP4Full, fp4_stage_idx);

            wait<PIPE_MTE2, PIPE_V>(kFP4Full, fp4_stage_idx);
            wait<PIPE_MTE3, PIPE_V>(kNZEmpty, nz_stage_idx);
#ifdef __DAV_VEC__
            cann_weights::decode_routed_panel<BLOCK_K>(ub_fp4[fp4_stage_idx].addr, ub_nz.addr, nz_stage_idx);
#endif
            notify<PIPE_V, PIPE_MTE2>(kFP4Empty, fp4_stage_idx);
            notify<PIPE_V, PIPE_MTE3>(kNZFull, nz_stage_idx);

            wait<PIPE_V, PIPE_MTE3>(kNZFull, nz_stage_idx);
            wait_intra_block<PIPE_MTE3, 0>(kL1BEmpty, l1b_stage_idx);
#ifdef __DAV_VEC__
            cann_weights::store_routed_panel<BLOCK_K>(l1b[l1b_stage_idx].addr, ub_nz.addr, nz_stage_idx);
#endif
            notify_intra_block<PIPE_MTE3, 0>(kL1BFull, l1b_stage_idx);
            notify<PIPE_MTE3, PIPE_V>(kNZEmpty, nz_stage_idx);

            fp4_stage_idx = (fp4_stage_idx + 1) % kNumFP4Stages;
            nz_stage_idx = (nz_stage_idx + 1) % kNumNZStages;
            l1b_stage_idx = (l1b_stage_idx + 1) % kNumL1BStages;
            if constexpr (not kLowLatency) {
#if defined(MOE_PREFILL_ROWS)
                // Poll once per routed output tile to keep readiness reads off the K-panel stream.
                // The final combine_reduce drains any rows still waiting for a peer.
                if (k_idx + BLOCK_K < num_k)
                    continue;
#endif
                advance_combine_reduce<kNumTopk, kLowLatency, kFullTopology>(
                    kWorkspace, buffer, output, num_tokens, reduce, ub_reduce_inputs, topology, hc_args, dummy_parity, 1);
            }
        }
    }

    wait<PIPE_V, PIPE_MTE2, kNumFP4Stages>(kFP4Empty);
    wait<PIPE_MTE3, PIPE_V, kNumNZStages>(kNZEmpty);
    if (had_routed_task)
        wait_intra_block<PIPE_MTE3, 0, kNumL1BStages>(kL1BEmpty);
}

template <uint32_t kNumTopk, bool kLowLatency, bool kFullTopology>
__aicore__ __attribute__((always_inline)) inline void aic_gemm_pipeline(
    const layout::Workspace<kNumTopk>& kWorkspace,
                                         __gm__ uint8_t* buffer, uint32_t num_tokens, uint32_t rank_idx,
                                         const layout::Weights& weights, uint32_t core_idx,
                                         CoreTopology<kFullTopology> topology,
                                         const layout::FP8Buffer& input_acts,
                                         bool low_latency = kLowLatency) {
    using ConfigT = layout::Config<kNumTopk>;
    const auto& kConfig = kWorkspace.config;
    constexpr bool kHasSharedExperts = ConfigT::num_shared_experts > 0;
    constexpr l1_ptr<float8_e4m3_t, Major::K> l1a(kL1ARows, BLOCK_K, 0);
    constexpr l1_ptr<float8_e4m3_t, Major::K> l1b(BLOCK_N, BLOCK_K, kL1BOffset);
    constexpr l1_ptr<float8_e4m3_t, Major::MN> shared_l1b(BLOCK_N, BLOCK_K, l1b.addr);
    constexpr uint32_t kNumSFPairsPerChunk =
        (L1SizeBytes - l1b.offset(kNumL1BStages)) / (kNumSFStages * (BLOCK_M + BLOCK_N) * sizeof(int16_t));
    constexpr l1_ptr<int16_t> l1_sfa(BLOCK_M, kNumSFPairsPerChunk, l1b.offset(kNumL1BStages));
    constexpr l1_ptr<int16_t> l1_sfb(BLOCK_N, kNumSFPairsPerChunk, l1_sfa.offset(kNumSFStages));
    constexpr ub_ptr<bfloat16_t> ub_accum(STORE_BLOCK_M, BLOCK_N);
    static_assert(kNumSFPairsPerChunk == 32 and l1_sfb.offset(kNumSFStages) <= L1SizeBytes, "L1 overflow");

    const auto num_issued_gemms_ptr = kWorkspace.progress.num_issued_gemms.get_ptr(buffer, core_idx);
    const uint32_t num_shared_m_blocks = kHasSharedExperts ? ceil_div(num_tokens, BLOCK_M) : 0;
    const bool reuse_shared_weights = num_shared_m_blocks > 1;
    const auto routed_output = kWorkspace.routed.output.get_ptr(buffer);
    const auto combine_input = kWorkspace.combine_input.get_ptr(buffer);

    asc_set_mmad_direction_n();
    notify<PIPE_M, PIPE_MTE1, kNumL0Stages>(kL0Empty);
    notify<PIPE_MTE1, PIPE_MTE2, kNumL1AStages>(kL1AEmpty);
    notify<PIPE_MTE1, PIPE_MTE2, kNumSFStages>(kSFEmpty);

    sched::LinearTaskState schedule;
    sched::ExpertCursor<kNumTopk, kLowLatency> expert_cursors[2]{};
    uint32_t l1_stage_idx = 0;
    uint32_t sf_stage_idx = 0;
    uint32_t num_issued_gemms = 0;
    const bool split_b = kSplitB && kFullTopology && low_latency && kConfig.num_topk == 6;
    bool routed_l1b_initialized = false;
    uint32_t l0a_stage_idx = 0, l0b_stage_idx = 0;
    bool wait_before_l0a_load = true;
    uint32_t num_routed_m_blocks = 0;
    bool metadata_ready = false;
    const auto routed_m_block_count_ptr = kWorkspace.routed_m_block_count.get_ptr(buffer);

    while (true) {
        sched::BlockPhase block_phase;
        const auto task_idx = sched::take_linear_task<kNumTopk, kLowLatency>(
            num_tokens, num_routed_m_blocks, schedule, core_idx, block_phase, topology, metadata_ready, low_latency, kConfig.num_topk);
        if (block_phase == sched::BlockPhase::kDone)
            break;
        if (block_phase == sched::BlockPhase::kNone) {
            wait_intra_block<PIPE_S, 0>(kMetadataFull);
            num_routed_m_blocks = asc_load_dev(routed_m_block_count_ptr) & layout::kCountValueMask;
            metadata_ready = true;
            continue;
        }

        const bool is_shared = block_phase == sched::BlockPhase::kSharedLinear1 or block_phase == sched::BlockPhase::kSharedLinear2;
        const bool is_linear1 = block_phase == sched::BlockPhase::kLinear1 or block_phase == sched::BlockPhase::kSharedLinear1;

        const uint32_t intermediate_hidden = is_shared ? ConfigT::shared_intermediate_hidden : ConfigT::intermediate_hidden;
        const uint32_t num_linear1_n_blocks = intermediate_hidden / (BLOCK_N / 2);
        const uint32_t num_n_blocks = is_linear1 ? num_linear1_n_blocks : ConfigT::hidden / BLOCK_N;
        const uint32_t num_k = is_linear1 ? ConfigT::hidden : intermediate_hidden;
        const uint32_t output_n = is_linear1 ? intermediate_hidden : ConfigT::hidden;
        const uint32_t num_sf_pairs = num_k / MX_SF_DIVISOR;
        const uint32_t pool_block_idx = task_idx / num_n_blocks;
        const uint32_t n_block_idx = task_idx % num_n_blocks;
        const uint32_t layer_idx = is_linear1 ? 0 : 1;
        const uint32_t valid_m = is_shared ? min(num_tokens - pool_block_idx * BLOCK_M, BLOCK_M) :
            expert_cursors[layer_idx].advance_to(kWorkspace, buffer, pool_block_idx, topology);
        const auto weight_sf_l2_hint = (is_shared ? reuse_shared_weights : pool_block_idx + 1 < expert_cursors[layer_idx].pool_block_end) ?
            asc_load_l2_cache_mode::NORMAL_LAST_VICTIM : asc_load_l2_cache_mode::NOTALLOC_KEEP;
        const uint32_t aligned_valid_m = aligned(valid_m, FRAC_MN);
#if defined(MEGA_MHC_FFN)
        // The L0 matrix addresses need a fractal pitch. Only actual input rows
        // have been written to L1 after reusing the gate's on-chip storage.
        const uint32_t compute_m = valid_m;
#else
        const uint32_t compute_m = aligned_valid_m;
#endif
        const uint32_t weight_expert = is_shared ? 0 : expert_cursors[layer_idx].local_expert_idx;
        const auto task_weights = is_linear1 ? (is_shared ? weights.shared_l1 : weights.l1) : (is_shared ? weights.shared_l2 : weights.l2);
        const auto up_weights = is_shared ? weights.shared_l1_up : weights.l1_up;

        if (not is_shared and not routed_l1b_initialized) {
            l1_stage_idx = 0;
            notify_intra_block<PIPE_MTE1, 0, kNumL1BStages>(kL1BEmpty);
            routed_l1b_initialized = true;
        }

        const uint32_t input_block_idx = is_shared ? pool_block_idx : kConfig.get_ring_block_idx(pool_block_idx);
        const uint64_t input_m_idx = static_cast<uint64_t>(input_block_idx) * BLOCK_M;
        const uint64_t input_offset = input_m_idx * num_k;
        const uint64_t input_sf_offset = input_m_idx * num_sf_pairs;
        const auto input = is_linear1 ?
            (is_shared ? input_acts.data.get_ptr(buffer, input_offset) : kWorkspace.routed.l1_acts.data.get_ptr(buffer, input_offset)) :
            (is_shared ? kWorkspace.shared_l2_acts.data.get_ptr(buffer, input_offset) : kWorkspace.routed.l2_acts.data.get_ptr(buffer, input_offset));
        const auto input_sf = is_linear1 ?
            (is_shared ? input_acts.sf.get_ptr(buffer, input_sf_offset) : kWorkspace.routed.l1_acts.sf.get_ptr(buffer, input_sf_offset)) :
            (is_shared ? kWorkspace.shared_l2_acts.sf.get_ptr(buffer, input_sf_offset) : kWorkspace.routed.l2_acts.sf.get_ptr(buffer, input_sf_offset));

        const auto compute = [&]<uint32_t MAD_M>() __aicore__ {
            constexpr uint32_t MAD_N = MMAConfig<MAD_M>::MAD_N, MAD_K = MMAConfig<MAD_M>::MAD_K;
            constexpr l0a_ptr<float8_e4m3_t> l0a(MAD_M, MAD_K);
            constexpr l0c_ptr<float> l0c(MAD_M, MAD_N);
            for (uint32_t k_idx = 0; k_idx < num_k; k_idx += BLOCK_K) {
                const uint32_t valid_k = min(BLOCK_K, num_k - k_idx);
                const uint32_t sf_pair_idx = k_idx / MX_SF_DIVISOR;
                const uint32_t num_chunk_pairs = min(kNumSFPairsPerChunk, num_sf_pairs - sf_pair_idx);

                // Credits 0/2 share one full-height A tile, 1/3 the other.
                // A short tile uses its own half. A tall tile acquires both
                // halves, leaving the opposite pair free for the next K load.
                static_assert(!layout::kShortDecode || kNumL1AStages == 4);
                constexpr bool paired = layout::kShortDecode && MAD_M > kL1ARows;
                const uint32_t first_half = 2 * (l1_stage_idx & 1u);
                const uint32_t half = layout::kShortDecode ? first_half + (l1_stage_idx >> 1) : l1_stage_idx;
                const auto lhs_tile = paired ?
                    l1_ptr<float8_e4m3_t, Major::K>(BLOCK_M, BLOCK_K, l1a[first_half].addr) : l1a[half];
                if (is_shared) {
                    wait<PIPE_MTE1, PIPE_MTE2>(kL1AEmpty, l1_stage_idx);
                    if constexpr (paired)
                        wait<PIPE_MTE1, PIPE_MTE2>(kL1AEmpty, l1_stage_idx ^ 2u);
#ifdef __DAV_CUBE__
                    cann_weights::load_shared_panel<BLOCK_K>(shared_l1b[l1_stage_idx].addr,
                        task_weights.data, up_weights.data, is_linear1, num_k, output_n,
                        n_block_idx, k_idx, valid_k, reuse_shared_weights);
#endif
                }

                if (sf_pair_idx % kNumSFPairsPerChunk == 0) {
                    wait<PIPE_MTE1, PIPE_MTE2>(kSFEmpty, sf_stage_idx);
#ifdef __DAV_CUBE__
                    cann_weights::load_weight_scales(l1_sfb[sf_stage_idx].addr,
                        reinterpret_cast<__gm__ const uint8_t*>(task_weights.sf),
                        reinterpret_cast<__gm__ const uint8_t*>(up_weights.sf), is_linear1,
                        num_k, output_n, weight_expert, n_block_idx,
                        k_idx, num_chunk_pairs, weight_sf_l2_hint, is_shared);
#endif
                }

                if (k_idx == 0 and (not is_shared or not is_linear1))
                    comm::wait_for_block(kWorkspace, buffer, rank_idx,
                                         is_linear1 ? layout::kDispatched : layout::kLinear1Ready,
                                         (is_shared ? 0 : num_shared_m_blocks) + pool_block_idx,
                                         is_linear1 ? topology.cores() : num_linear1_n_blocks);

                if (not is_shared) {
                    wait<PIPE_MTE1, PIPE_MTE2>(kL1AEmpty, l1_stage_idx);
                    if constexpr (paired)
                        wait<PIPE_MTE1, PIPE_MTE2>(kL1AEmpty, l1_stage_idx ^ 2u);
                }
                copy_gm_to_l1(lhs_tile,
                              gm_ptr<float8_e4m3_t, Major::K>(num_k, reinterpret_cast<uintptr_t>(input + k_idx)),
                              valid_m, valid_k, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                notify<PIPE_MTE2, PIPE_MTE1>(kL1AFull, l1_stage_idx);

                if (sf_pair_idx % kNumSFPairsPerChunk == 0) {
                    if (is_linear1) {
                        copy_gm_to_l1_mx(l1_sfa[sf_stage_idx],
                                         gm_ptr<int16_t, Major::K>(num_sf_pairs, reinterpret_cast<uintptr_t>(input_sf + sf_pair_idx)),
                                         valid_m, num_chunk_pairs, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                    } else {
                        copy_gm_to_l1_mx(l1_sfa[sf_stage_idx],
                                         gm_ptr<int16_t, Major::MN>(BLOCK_M, reinterpret_cast<uintptr_t>(input_sf + sf_pair_idx * BLOCK_M)),
                                         valid_m, num_chunk_pairs, asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
                    }
                    notify<PIPE_MTE2, PIPE_MTE1>(kSFFull, sf_stage_idx);
                }

                wait<PIPE_MTE2, PIPE_MTE1>(kL1AFull, l1_stage_idx);
                if (not is_shared) {
                    if (split_b && valid_m <= kAssistMaxRows && is_aux_panel(is_linear1, k_idx))
                        wait_intra_block<PIPE_MTE1, 1>(kAuxFull, l1_stage_idx);
                    else
                        wait_intra_block<PIPE_MTE1, 0>(kL1BFull, l1_stage_idx);
                }

                for (uint32_t k_mad_idx = 0; k_mad_idx < valid_k; k_mad_idx += MAD_K) {
                    const uint32_t sf_pair_idx_in_chunk = (sf_pair_idx + k_mad_idx / MX_SF_DIVISOR) % kNumSFPairsPerChunk;
                    const auto l0a_mad = l0a[l0a_stage_idx].as_mad_aligned(aligned_valid_m, MAD_K);
                    if (wait_before_l0a_load)
                        wait<PIPE_M, PIPE_MTE1>(kL0Empty, l0b_stage_idx);
                    copy_l1_to_l0a(l0a_mad, lhs_tile, 0, k_mad_idx);
                    if (sf_pair_idx % kNumSFPairsPerChunk == 0 and k_mad_idx == 0)
                        wait<PIPE_MTE2, PIPE_MTE1>(kSFFull, sf_stage_idx);
                    copy_l1_to_l0a_mx(l0a_mad, l1_sfa[sf_stage_idx], 0, sf_pair_idx_in_chunk, MAD_K);
                    const bool is_last_k = k_idx + k_mad_idx + MAD_K == num_k;

                    for (uint32_t n_idx = 0; n_idx < BLOCK_N; n_idx += MAD_N) {
                        const auto l0c_mad = l0c[n_idx / MAD_N].as_mad_aligned(aligned_valid_m, MAD_N);
                        if (n_idx != 0 or not wait_before_l0a_load)
                            wait<PIPE_M, PIPE_MTE1>(kL0Empty, l0b_stage_idx);
                        const auto l0b_stage = l0b_ptr<float8_e4m3_t>(MAD_N, MAD_K, l0b_stage_idx * (L0BSizeBytes / kNumL0Stages));
                        if (is_shared) {
                            copy_l1_to_l0b(l0b_stage, shared_l1b[l1_stage_idx], n_idx, k_mad_idx);
                        } else {
#ifdef __DAV_CUBE__
                            cann_weights::copy_zn_l1_to_l0b<BLOCK_K, MAD_K, MAD_N>(
                                l0b_stage.addr, l1b[l1_stage_idx].addr, k_mad_idx, n_idx);
#endif
                        }
                        copy_l1_to_l0b_mx(l0b_stage, l1_sfb[sf_stage_idx], n_idx, sf_pair_idx_in_chunk, MAD_K);
                        notify<PIPE_MTE1, PIPE_M>(kL0Full, l0b_stage_idx);
                        wait<PIPE_MTE1, PIPE_M>(kL0Full, l0b_stage_idx);
                        mad(l0c_mad, l0a_mad, l0b_stage, compute_m, MAD_N, MAD_K,
                            is_last_k ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP,
                            k_idx + k_mad_idx == 0);
                        notify<PIPE_M, PIPE_MTE1>(kL0Empty, l0b_stage_idx);
                        l0b_stage_idx = (l0b_stage_idx + 1) % kNumL0Stages;
                        if (not is_last_k)
                            continue;

                        if (n_idx == 0 and block_phase == sched::BlockPhase::kLinear2 and pool_block_idx >= kConfig.get_num_ring_blocks()) {
                            const uint32_t block_end = ceil_div(pool_block_idx - kConfig.get_num_ring_blocks() + 1, kNumCompletionMBlocks) * kNumCompletionMBlocks;
                            comm::wait_for_block(kWorkspace, buffer, rank_idx, layout::kCombineSent,
                                                 num_shared_m_blocks + block_end - 1, topology.cores());
                        }
                        const uint32_t fix_step_m = is_linear1 ? STORE_BLOCK_M : valid_m;
                        for (uint32_t m_idx_in_block = 0; m_idx_in_block < valid_m; m_idx_in_block += fix_step_m) {
                            const uint32_t fix_stage_idx = is_linear1 ? m_idx_in_block / STORE_BLOCK_M : num_issued_gemms % kNumEpilogueStages;
                            if (n_idx == 0)
                                wait_intra_block<PIPE_FIX, 1>(is_linear1 ? kLinear1Empty : kLinear2Empty, fix_stage_idx);
                            if (is_linear1) {
                                copy_l0c_to_ub(ub_ptr<bfloat16_t>(STORE_BLOCK_M, BLOCK_N, ub_accum[fix_stage_idx].addr + n_idx * sizeof(bfloat16_t)),
                                               l0c_mad.offset_nz_m(m_idx_in_block),
                                               min(STORE_BLOCK_M, valid_m - m_idx_in_block), MAD_N, asc_dual_dst_mode::DUAL_DST_DISABLE, 1);
                            } else {
                                const auto output_base = is_shared ? combine_input : routed_output;
                                const uint64_t output_m_idx = is_shared ?
                                    kConfig.get_combine_m_idx(kConfig.num_topk, static_cast<uint64_t>(pool_block_idx) * BLOCK_M) :
                                    kConfig.get_ring_m_idx(pool_block_idx);
                                copy_l0c_to_gm(output_base + output_m_idx * kConfig.hidden + n_block_idx * BLOCK_N + n_idx,
                                               l0c_mad, valid_m, MAD_N, kConfig.hidden, kWriteThroughShare);
                            }
                            if (n_idx + MAD_N == BLOCK_N)
                                notify_intra_block<PIPE_FIX, 1>(is_linear1 ? kLinear1Full : kLinear2Full, fix_stage_idx);
                        }
                    }
                    wait_before_l0a_load = BLOCK_N == MAD_N;
                    l0a_stage_idx = (l0a_stage_idx + 1) % kNumL0Stages;
                }

                if (not is_shared) {
                    if (split_b && valid_m <= kAssistMaxRows && is_aux_panel(is_linear1, k_idx + kNumL1BStages * BLOCK_K))
                        notify_intra_block<PIPE_MTE1, 1>(kAuxEmpty, l1_stage_idx);
                    else
                        notify_intra_block<PIPE_MTE1, 0>(kL1BEmpty, l1_stage_idx);
                }
                notify<PIPE_MTE1, PIPE_MTE2>(kL1AEmpty, l1_stage_idx);
                if constexpr (paired)
                    notify<PIPE_MTE1, PIPE_MTE2>(kL1AEmpty, l1_stage_idx ^ 2u);
                l1_stage_idx = (l1_stage_idx + 1) % kNumL1AStages;
                if ((sf_pair_idx + BLOCK_K / MX_SF_DIVISOR) % kNumSFPairsPerChunk == 0 or k_idx + valid_k == num_k) {
                    notify<PIPE_MTE1, PIPE_MTE2>(kSFEmpty, sf_stage_idx);
                    sf_stage_idx = (sf_stage_idx + 1) % kNumSFStages;
                }
            }
        };
        if (valid_m <= 128)
            compute.template operator()<128>();
        else
            compute.template operator()<BLOCK_M>();

        asc_store_dev(num_issued_gemms_ptr, ++ num_issued_gemms);
    }

    // Consume initialized credits so the persistent worker returns with neutral events.
    wait<PIPE_M, PIPE_MTE1, kNumL0Stages>(kL0Empty);
    wait<PIPE_MTE1, PIPE_MTE2, kNumL1AStages>(kL1AEmpty);
    wait<PIPE_MTE1, PIPE_MTE2, kNumSFStages>(kSFEmpty);
    wait_intra_block<PIPE_FIX, 1, kNumEpilogueStages>(kLinear1Empty);
    wait_intra_block<PIPE_FIX, 1, kNumEpilogueStages>(kLinear2Empty);
    if constexpr (kHasSharedExperts)
        asc_sync_data_barrier(DSB_DDR);

    // Wait until both local AIVs have retired workspace reads, then reset controls
    // in parallel while AIVs drain their final output / HC residual stores.
    if constexpr (kFullTopology) {
        asc_sync_block_wait(PIPE_S, kCleanupReadyID);
        asc_sync_inter_arrive(PIPE_MTE2, kPayloadRetiredID);
        asc_sync_inter_wait(PIPE_S, kPayloadRetiredID);
        for (uint32_t stage_idx = 0; stage_idx < layout::kNumProgressStages; ++ stage_idx)
            for (uint32_t counter_idx = core_idx; counter_idx < (num_shared_m_blocks + num_routed_m_blocks) * layout::kNumProgressShards; counter_idx += topology.cores())
                asc_store_dev(kWorkspace.progress.blocks.get_ptr(buffer, stage_idx * kWorkspace.num_max_progress_blocks * layout::kNumProgressShards + counter_idx), uint32_t{0});
        asc_store_dev(kWorkspace.progress.num_issued_gemms.get_ptr(buffer, core_idx), uint32_t{0});
        asc_store_dev(kWorkspace.progress.metadata_ready.get_ptr(buffer, core_idx), uint8_t{0});
        for (uint32_t peer_idx = core_idx; peer_idx < kConfig.num_ranks; peer_idx += topology.cores())
            asc_store_dev(kWorkspace.combine_ready_prefix.get_ptr(buffer, peer_idx), uint64_t{0});
        if (core_idx == 0) {
            asc_store_dev(routed_m_block_count_ptr, uint32_t{0});
            const uint64_t epoch = asc_load_dev(kWorkspace.dispatch_epoch.get_ptr(buffer));
            const auto retired = kWorkspace.retired.get_ptr(buffer);
            asc_store_dev(&retired->num_experts, uint64_t{kConfig.num_experts});
            asc_store_dev(&retired->metadata_end, kWorkspace.src_token_metadata.offset + kConfig.num_src_indices * sizeof(uint64_t));
            asc_sync_data_barrier(DSB_DDR);
            asc_store_dev(&retired->epoch, epoch);
        }
        asc_sync_data_barrier(DSB_DDR);
    } else {
        (void)rank_idx;
        notify_intra_block<PIPE_MTE2, 0>(IntraBlockEvent<0>{14});
    }

    // Hold Cube completion until both AIVs finish their final output / HC stores.
    asc_sync_block_wait(PIPE_S, kCombineDoneID);
    asc_sync_pipe(PIPE_ALL);
}

template <uint32_t kNumTopk, bool kLowLatency, bool kFullTopology>
__aicore__ __attribute__((always_inline)) inline void aiv1_epilogue_comm(
    const layout::Workspace<kNumTopk>& kWorkspace,
                                          __gm__ uint8_t* buffer, __gm__ bfloat16_t* output,
                                          uint32_t num_tokens, uint32_t rank_idx,
                                          CombineReduceState<kLowLatency, kFullTopology>& reduce,
                                          float activation_clamp, uint32_t core_idx,
                                          const layout::SymBuffer<>& sym_buffer,
                                          CoreTopology<kFullTopology> topology,
                                          const hc_epilogue::HcPostArgs& hc_args,
                                          const layout::FP8Buffer& input_acts, const layout::Weights& weights,
                                          bool native_w13) {
    using ConfigT = layout::Config<kNumTopk>;
    const auto& kConfig = kWorkspace.config;
    constexpr bool kHasSharedExperts = ConfigT::num_shared_experts > 0;
    const uint32_t num_first_wave_blocks = ceil_div(topology.cores(), ConfigT::get_num_linear1_n_blocks());

    constexpr uint32_t kNumOutputSFPairs = 2;
    constexpr uint32_t kNumUBAlignmentBytes = 32;

    constexpr ub_ptr<bfloat16_t> ub_accum(STORE_BLOCK_M, BLOCK_N);
    constexpr ub_ptr<float> ub_route_weights(1, STORE_BLOCK_M, ub_accum.offset(kNumEpilogueStages));
    constexpr ub_ptr<int16_t> ub_output_sf(kNumOutputSFPairs, STORE_BLOCK_M, ub_route_weights.offset(1));

    constexpr ub_ptr<float8_e4m3_t> ub_pull_token(1, ConfigT::hidden, ub_output_sf.offset(kNumEpilogueStages));
    constexpr ub_ptr<int16_t> ub_pull_sf(1, aligned(ConfigT::num_input_sf_pairs * sizeof(int16_t), kNumUBAlignmentBytes) / sizeof(int16_t),
                                         ub_pull_token.offset(kNumPullStages));

    constexpr ub_ptr<uint32_t> ub_progress_delta(1, kNumUBAlignmentBytes / sizeof(uint32_t), aligned(ub_pull_sf.offset(kNumPullStages), kNumUBAlignmentBytes));
    constexpr ub_ptr<bfloat16_t> ub_push_token(1, ConfigT::hidden, ub_progress_delta.offset(1));
    static_assert(ub_push_token.offset(kNumPushStagesWithEarlyReduce) <= UBSizeBytes, "AIV1 push UB overflow");
    constexpr auto ub_reduce_inputs = make_reduce_buffer<kNumTopk>(ub_push_token.offset(kNumPushStagesWithEarlyReduce));
    constexpr uint32_t num_push_stages_in_ub = (UBSizeBytes - ub_push_token.addr) / ub_push_token.size_per_stage();
    constexpr bool split_b = kSplitB && kFullTopology && kLowLatency && kNumTopk == 6;
    constexpr uint32_t aux_raw = ub_push_token.offset(4);
    constexpr uint32_t aux_nz = ub_accum.addr;
    constexpr uint32_t aux_raw_stages = 2;
    static_assert(!split_b || aux_raw + aux_raw_stages * (L0BSizeBytes / 2) <= UBSizeBytes);
    static_assert(2 * L0BSizeBytes <= ub_accum.offset(kNumEpilogueStages));
    constexpr uint32_t num_push_stages = split_b ? 4 : kLowLatency ? (num_push_stages_in_ub < kNumPushStages ? num_push_stages_in_ub : kNumPushStages) : kNumPushStagesWithEarlyReduce;
    static_assert(kLowLatency or (ub_reduce_inputs.offset(kNumReduceStages) <= UBSizeBytes and ub_reduce_inputs.shape_n > 0), "AIV1 UB overflow");

    const uint32_t num_shared_m_blocks = kHasSharedExperts ? ceil_div(num_tokens, BLOCK_M) : 0;

    notify_intra_block<PIPE_MTE3, 1, kNumEpilogueStages>(kLinear1Empty);
    notify_intra_block<PIPE_S, 1, kNumEpilogueStages>(kLinear2Empty);
    notify<PIPE_V, PIPE_MTE2>(kTopkEmpty);
    notify<PIPE_MTE3, PIPE_MTE2, kNumPullStages>(kPullEmpty);

    const auto routed_output = kWorkspace.routed.output.get_ptr(buffer);

    uint32_t num_routed_m_blocks = 0;
    bool metadata_ready = false;
#if defined(MOE_PREFILL_ROWS) && defined(MOE_SKIP_OUTPUT_TAIL_ZERO)
    constexpr bool kAllowPullDuringSharedLinear1 = !kLowLatency;
#else
    constexpr bool kAllowPullDuringSharedLinear1 = false;
#endif
    bool dispatch_metadata_ready = false;
    uint32_t dispatch_routed_m_blocks = 0;
    const auto routed_m_block_count_ptr = kWorkspace.routed_m_block_count.get_ptr(buffer);

    for (uint32_t i = 0; i < ub_progress_delta.shape_n; ++ i)
        ub_progress_delta.ptr()[i] = i == 0;
    asc_sync_data_barrier(DSB_UB);

    const auto publish_block_progress = [&](layout::ProgressStage stage, uint32_t slot_idx) __aicore__ {
        const auto progress = kWorkspace.progress.blocks.get_ptr(
            buffer, kConfig.get_progress_idx(stage, slot_idx, core_idx % layout::kUpdateShards, kWorkspace.num_max_progress_blocks));
        if (stage == layout::kLinear2Ready) {
            asc_atomic_add(progress, uint32_t{1});
            return;
        }
        if (stage == layout::kCombineSent) {
            notify<PIPE_MTE3, PIPE_S>(kCommDone);
            wait<PIPE_MTE3, PIPE_S>(kCommDone);
            asc_sync_data_barrier(DSB_DDR);
            asc_atomic_add(progress, uint32_t{1});
            return;
        }
        asc_sync_data_barrier(DSB_DDR);
        asc_sync_pipe(PIPE_MTE3);
        asc_set_atomic_add_int32();
        copy_ub_to_gm(progress, ub_progress_delta.ptr(), 1, ub_progress_delta.shape_n, kNumUBAlignmentBytes, asc_store_l2_cache_mode::NORMAL_LAST_VICTIM);
        asc_set_atomic_none();
    };

    const auto num_issued_gemms_ptr = kWorkspace.progress.num_issued_gemms.get_ptr(buffer, core_idx);

    struct DispatchPullState {
        __gm__ uint32_t* src_m_end = nullptr;
        uint32_t pool_block_idx = 0;
        uint32_t stage_idx = 0;
        uint32_t m_idx_in_block;
        uint32_t valid_m;
        sched::ExpertCursor<kNumTopk, kLowLatency> expert;

        uint32_t src_m_stride = 1;
        uint32_t src_m_step = 0;
        uint32_t src_m_idx = 0;
        uint32_t src_rank_idx = 0;
    };
    // Short experts have many fewer rows than there are cores. Assign
    // their first row to different cores without changing any physical slot.
    const auto first_row = [&](uint32_t block) __aicore__ {
        if constexpr (layout::kShortDecode && split_b)
            return (core_idx + block * 7) % topology.cores();
        return core_idx;
    };
    DispatchPullState pull{.m_idx_in_block = core_idx};

    const auto advance_dispatch_pull = [&]() __aicore__ {
        if (pull.m_idx_in_block == first_row(pull.pool_block_idx)) {
            if (pull.pool_block_idx >= kConfig.get_num_ring_blocks() and
                    not comm::is_block_ready(kWorkspace, buffer, layout::kLinear1Ready,
                                             num_shared_m_blocks + pull.pool_block_idx - kConfig.get_num_ring_blocks(),
                                             ConfigT::get_num_linear1_n_blocks()))
                return;

            uint32_t expert_m_begin;
            pull.valid_m = pull.expert.advance_to(kWorkspace, buffer, pull.pool_block_idx, topology, &expert_m_begin, !(metadata_ready || dispatch_metadata_ready));
            if (pull.valid_m == 0)
                return;
            if (expert_m_begin == 0) {
                pull.src_m_end = kWorkspace.expert_src_m_end.get_ptr(buffer, pull.expert.local_expert_idx * kConfig.src_m_end_gm_stride);
                for (uint32_t src_rank_idx = 0; src_rank_idx < kConfig.num_ranks; src_rank_idx += kDCacheLineBytes / sizeof(uint32_t))
                    __asc_aicore::asc_dcci_single(pull.src_m_end + src_rank_idx);
                pull.src_m_stride = asc_load_dev(kWorkspace.expert_src_m_stride.get_ptr(buffer, pull.expert.local_expert_idx));
                pull.src_m_step = topology.cores() * pull.src_m_stride % pull.expert.num_expert_tokens;
                pull.src_rank_idx = 0;
            }
            pull.src_m_idx = static_cast<uint64_t>(expert_m_begin + pull.m_idx_in_block) * pull.src_m_stride % pull.expert.num_expert_tokens;
            if (pull.src_rank_idx != 0 and pull.src_m_idx < pull.src_m_end[pull.src_rank_idx - 1])
                pull.src_rank_idx = 0;
        }

        const uint32_t max_pull_steps = kLowLatency ? ceil_div(BLOCK_M, topology.cores()) : kNumCommRowsPerStep;
        for (uint32_t step_idx = 0; step_idx < max_pull_steps and pull.m_idx_in_block < pull.valid_m; ++ step_idx) {
            const uint32_t m_idx_in_block = pull.m_idx_in_block;
            pull.m_idx_in_block += topology.cores();
            const uint32_t stage_idx = pull.stage_idx;
            pull.stage_idx = (pull.stage_idx + 1) % kNumPullStages;
            const uint64_t pool_m_idx = static_cast<uint64_t>(pull.pool_block_idx) * BLOCK_M + m_idx_in_block;
            const uint64_t ring_m_idx = kConfig.get_ring_m_idx(pull.pool_block_idx, m_idx_in_block);
            while (pull.src_m_idx >= pull.src_m_end[pull.src_rank_idx])
                ++ pull.src_rank_idx;
            const uint32_t src_rank_idx = pull.src_rank_idx;
            const uint32_t src_slot_idx = pull.src_m_idx - (src_rank_idx == 0 ? 0 : pull.src_m_end[src_rank_idx - 1]);

            pull.src_m_idx += pull.src_m_step;
            if (pull.src_m_idx >= pull.expert.num_expert_tokens) {
                pull.src_m_idx -= pull.expert.num_expert_tokens;
                pull.src_rank_idx = 0;
            }
            const auto remote_base = sym_buffer.map(buffer, src_rank_idx);

            wait<PIPE_MTE3, PIPE_MTE2>(kPullEmpty, stage_idx);
            const auto metadata_ptr = kWorkspace.src_token_metadata.get_ptr(buffer,
                kConfig.get_src_metadata_idx(pull.expert.local_expert_idx, src_rank_idx, src_slot_idx));
            uint64_t token_metadata = 0;
            if constexpr (kLowLatency) {
                comm::wait_until([&]() __aicore__ {
                    if (((token_metadata = asc_load_dev(metadata_ptr)) & layout::kRecordArrivalBit) != 0)
                        return true;
                    comm::backoff();
                    return false;
                });
                asc_store_dev(metadata_ptr, uint64_t{0});
                token_metadata &= ~uint64_t{layout::kRecordArrivalBit};
            } else {
                token_metadata = asc_load_dev(metadata_ptr);
            }
            const uint32_t token_topk_idx = static_cast<uint32_t>(token_metadata);
            const uint32_t src_token_idx = token_topk_idx / kConfig.num_topk;

            copy_gm_to_ub(ub_pull_token[stage_idx],
                          input_acts.data.get_ptr(remote_base, static_cast<uint64_t>(src_token_idx) * kConfig.hidden),
                          kConfig.hidden,
                          kLowLatency ? asc_load_l2_cache_mode::NOTALLOC_KEEP : asc_load_l2_cache_mode::NORMAL_LAST_VICTIM);
            copy_gm_to_ub(ub_pull_sf[stage_idx].ptr(),
                          input_acts.sf.get_ptr(remote_base, static_cast<uint64_t>(src_token_idx) * kConfig.num_input_sf_pairs),
                          1, kConfig.num_input_sf_pairs, kConfig.num_input_sf_pairs * sizeof(int16_t),
                          kLowLatency ? asc_load_l2_cache_mode::NOTALLOC_KEEP : asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
            notify<PIPE_MTE2, PIPE_MTE3>(kPullFull, stage_idx);

            wait<PIPE_MTE2, PIPE_MTE3>(kPullFull, stage_idx);
            copy_ub_to_gm(kWorkspace.routed.l1_acts.data.get_ptr(buffer, ring_m_idx * kConfig.hidden),
                          ub_pull_token[stage_idx].ptr(), 1, kConfig.hidden,
                          kConfig.hidden, kWriteThroughShare);
            copy_ub_to_gm(kWorkspace.routed.l1_acts.sf.get_ptr(buffer, ring_m_idx * kConfig.num_input_sf_pairs),
                          ub_pull_sf[stage_idx].ptr(), 1, kConfig.num_input_sf_pairs,
                          kConfig.num_input_sf_pairs * sizeof(int16_t), kWriteThroughShare);
            notify<PIPE_MTE3, PIPE_MTE2>(kPullEmpty, stage_idx);

            const uint64_t combine_m_idx = kConfig.get_combine_m_idx(token_topk_idx % kConfig.num_topk, src_token_idx);
            asc_store_dev(kWorkspace.routed.topk_weights.template get_ptr<uint32_t>(buffer, pool_m_idx),
                          static_cast<uint32_t>(token_metadata >> 32));
            asc_store_dev(kWorkspace.routed.src_metadata.get_ptr(buffer, pool_m_idx),
                          static_cast<uint32_t>(combine_m_idx) | (src_rank_idx << 24));
        }

        if (pull.m_idx_in_block >= pull.valid_m) {
            publish_block_progress(layout::kDispatched, num_shared_m_blocks + pull.pool_block_idx);
            ++ pull.pool_block_idx;
            pull.m_idx_in_block = first_row(pull.pool_block_idx);
        }
    };

    struct EpilogueState {
        sched::LinearTaskState schedule;
        sched::ExpertCursor<kNumTopk, kLowLatency> expert;
        uint32_t task_idx;
        uint32_t valid_m;
        sched::BlockPhase phase = sched::BlockPhase::kNone;
        uint32_t m_idx_in_block = 0;
        uint32_t num_completed_gemms = 0;
    };
    EpilogueState epi{};
    sched::ExpertCursor<kNumTopk, kLowLatency> down_expert{};
    bool aux_sent = false;
    // The next task is picked once. Only its local, read-only FP4 panels
    // can be loaded early. L1B credits, activations and progress counters
    // still belong to the current task until the epilogue retires it.
    sched::BlockPhase next_phase = sched::BlockPhase::kNone;
    uint32_t next_idx = 0, next_rows = 0;
    uint32_t preloaded = 0;
    uint32_t aux_base = 0, buf = 0;
    if constexpr (split_b) {
        notify<PIPE_V, PIPE_MTE2, aux_raw_stages>(kAuxRawEmpty);
        notify<PIPE_MTE3, PIPE_V, 2>(kAuxNZEmpty);
    }

    const auto fetch_route_weights = [&](uint32_t block, uint32_t begin, uint32_t count) __aicore__ {
        const auto route_weights = kWorkspace.routed.topk_weights.get_ptr(
            buffer, static_cast<uint64_t>(block) * BLOCK_M + begin);
        wait<PIPE_V, PIPE_MTE2>(kTopkEmpty);
        copy_gm_to_ub(ub_route_weights.ptr(), route_weights, 1, count,
                      count * sizeof(float), asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
        notify<PIPE_MTE2, PIPE_V>(kTopkFull);
    };

    const auto read_aux = [&](bool up, uint32_t expert, uint32_t n_block, uint32_t block, uint32_t stage) __aicore__ {
        wait<PIPE_V, PIPE_MTE2>(kAuxRawEmpty, stage);
#ifdef __DAV_VEC__
        const uint32_t raw = aux_raw + stage * (L0BSizeBytes / 2);
        cann_weights::load_routed_panel<BLOCK_K>(
            raw, up ? weights.l1.data : weights.l2.data, weights.l1_up.data, up, native_w13, expert,
            up ? ConfigT::hidden : ConfigT::intermediate_hidden, up ? ConfigT::intermediate_hidden : ConfigT::hidden,
            n_block, block * BLOCK_K, asc_load_l2_cache_mode::NOTALLOC_KEEP);
#endif
        notify<PIPE_MTE2, PIPE_V>(kAuxRawFull, stage);
    };

    const auto advance_epilogue = [&](bool routed_push_submitted) __aicore__ -> void {
        if (epi.phase == sched::BlockPhase::kNone)
            epi.task_idx = sched::take_linear_task<kNumTopk, kLowLatency>(
                num_tokens, num_routed_m_blocks, epi.schedule, core_idx, epi.phase, topology, metadata_ready);

        const bool serve_other_routed = kLowLatency || epi.phase != sched::BlockPhase::kSharedLinear1;
        if constexpr (kAllowPullDuringSharedLinear1) {
            // Acquire the usual metadata fence early, but leave combine/compute scheduling gated as before.
            if (!dispatch_metadata_ready &&
                asc_load_dev(kWorkspace.progress.metadata_ready.get_ptr(buffer, core_idx)) == layout::kMetadataComplete) {
                asc_sync_data_barrier(DSB_DDR);
                dispatch_routed_m_blocks = asc_load_dev(routed_m_block_count_ptr) & layout::kCountValueMask;
                dispatch_metadata_ready = true;
            }
            if (!metadata_ready && serve_other_routed && dispatch_metadata_ready) {
                num_routed_m_blocks = dispatch_routed_m_blocks;
                metadata_ready = true;
            }
        } else {
            if (!metadata_ready && serve_other_routed &&
                asc_load_dev(kWorkspace.progress.metadata_ready.get_ptr(buffer, core_idx)) == layout::kMetadataComplete) {
                asc_sync_data_barrier(DSB_DDR);
                num_routed_m_blocks = asc_load_dev(routed_m_block_count_ptr) & layout::kCountValueMask;
                metadata_ready = true;
            }
        }
        if (epi.phase == sched::BlockPhase::kNone or epi.phase == sched::BlockPhase::kDone)
            return;
        if (kLowLatency and ((epi.phase == sched::BlockPhase::kSharedLinear1 and
                pull.pool_block_idx < (metadata_ready ? min(num_first_wave_blocks, num_routed_m_blocks) : num_first_wave_blocks)) or
                (epi.phase == sched::BlockPhase::kSharedLinear2 and not routed_push_submitted)))
            return;

        const bool is_shared = epi.phase == sched::BlockPhase::kSharedLinear1 or epi.phase == sched::BlockPhase::kSharedLinear2;
        const bool is_linear1 = epi.phase == sched::BlockPhase::kLinear1 or epi.phase == sched::BlockPhase::kSharedLinear1;
        const uint32_t num_n_blocks = is_linear1 ?
            (is_shared ? kConfig.get_num_shared_linear1_n_blocks() : kConfig.get_num_linear1_n_blocks()) :
            kConfig.get_num_linear2_n_blocks();
        const uint32_t pool_block_idx = epi.task_idx / num_n_blocks;

        if constexpr (split_b) {
            static_assert(ConfigT::intermediate_hidden % BLOCK_K == 0);
            constexpr bool lookahead = layout::kShortDecode;
            if (!is_shared && (is_linear1 || lookahead) && !aux_sent) {
                // Even a prefetched weight must wait for the inputs before
                // it can take an L1B slot on the communication pipe.
                if (!comm::is_block_ready(kWorkspace, buffer,
                        is_linear1 ? layout::kDispatched : layout::kLinear1Ready,
                        num_shared_m_blocks + pool_block_idx,
                        is_linear1 ? topology.cores() : ConfigT::get_num_linear1_n_blocks()))
                    return;
                // While a wrapped output is still in flight the epilogue
                // must keep serving pushes. Do not block on a weight credit.
                if (!is_linear1 && pool_block_idx >= kConfig.get_num_ring_blocks()) {
                    const uint32_t end = ceil_div(pool_block_idx - kConfig.get_num_ring_blocks() + 1,
                        kNumCompletionMBlocks) * kNumCompletionMBlocks;
                    if (!comm::is_block_ready(kWorkspace, buffer, layout::kCombineSent,
                            num_shared_m_blocks + end - 1, topology.cores()))
                        return;
                }
                auto& selected = is_linear1 ? epi.expert : down_expert;
                epi.valid_m = preloaded ? next_rows : selected.advance_to(kWorkspace, buffer, pool_block_idx, topology);
                const uint32_t k = is_linear1 ? ConfigT::hidden : ConfigT::intermediate_hidden;
                if (epi.valid_m <= kAssistMaxRows) {
                    // The previous SwiGLU has retired its UB reads before the first
                    // expansion. The last L1B handoff precedes this GEMM's FIX.
                    constexpr PipeEvent<PIPE_MTE3, PIPE_V> accum_idle{5};
                    notify<PIPE_MTE3, PIPE_V>(accum_idle);
                    wait<PIPE_MTE3, PIPE_V>(accum_idle);
                    const uint32_t end = is_linear1 ? kAssistEnd : k / BLOCK_K;
                    for (uint32_t block = is_linear1 ? kAssistFirst : kDownFirst;
                            block < end; block += is_linear1 ? kAssistStep : 1) {
                        const uint32_t phase = (aux_base + block) % kNumL1BStages;
                        const uint32_t slot = kL1BOffset + phase * L0BSizeBytes;
                        const uint32_t raw = aux_raw + buf * (L0BSizeBytes / 2);
                        if (preloaded)
                            --preloaded;
                        else
                            read_aux(is_linear1, selected.local_expert_idx, epi.task_idx % num_n_blocks, block, buf);
                        wait<PIPE_MTE2, PIPE_V>(kAuxRawFull, buf);
                        wait<PIPE_MTE3, PIPE_V>(kAuxNZEmpty, buf);
#ifdef __DAV_VEC__
                        cann_weights::decode_routed_panel<BLOCK_K>(raw, aux_nz, buf);
#endif
                        notify<PIPE_V, PIPE_MTE2>(kAuxRawEmpty, buf);
                        notify<PIPE_V, PIPE_MTE3>(kAuxNZFull);
                        wait<PIPE_V, PIPE_MTE3>(kAuxNZFull);
                        wait_intra_block<PIPE_MTE3, 1>(kAuxEmpty, phase);
#ifdef __DAV_VEC__
                        cann_weights::store_routed_panel<BLOCK_K>(slot, aux_nz, buf);
#endif
                        notify_intra_block<PIPE_MTE3, 1>(kAuxFull, phase);
                        notify<PIPE_MTE3, PIPE_V>(kAuxNZEmpty, buf);
                        buf ^= 1;
                    }
                }
                aux_base = (aux_base + k / BLOCK_K) % kNumL1BStages;
                if (is_linear1)
                    fetch_route_weights(pool_block_idx, 0, min(STORE_BLOCK_M, epi.valid_m));
                if (lookahead && epi.valid_m <= kAssistMaxRows) {
                    next_idx = sched::take_linear_task<kNumTopk, kLowLatency>(
                        num_tokens, num_routed_m_blocks, epi.schedule, core_idx, next_phase, topology, metadata_ready);
                    const bool up = next_phase == sched::BlockPhase::kLinear1;
                    if (up || next_phase == sched::BlockPhase::kLinear2) {
                        const uint32_t panels = up ? ConfigT::get_num_linear1_n_blocks() : ConfigT::get_num_linear2_n_blocks();
                        auto& next = up ? epi.expert : down_expert;
                        next_rows = next.advance_to(kWorkspace, buffer, next_idx / panels, topology);
                        if (next_rows <= kAssistMaxRows) {
                            // Raw FP4 has its own UB slots, independent of the current SwiGLU and push.
                            static_assert(kAssistFirst + kAssistStep < kAssistEnd);
                            static_assert(kDownFirst + aux_raw_stages == ConfigT::intermediate_hidden / BLOCK_K);
                            #pragma unroll
                            for (uint32_t i = 0; i < aux_raw_stages; ++i)
                                read_aux(up, next.local_expert_idx, next_idx % panels,
                                         up ? kAssistFirst + i * kAssistStep : kDownFirst + i, buf ^ i);
                            preloaded = aux_raw_stages;
                        }
                    }
                }
                aux_sent = true;
            }
        }
        // For a non-wrapping pool, there is no outstanding push dependency
        // once dispatch finishes. FIX still signals the actual result.
        const bool direct_wait = split_b && aux_sent && epi.valid_m <= kAssistMaxRows &&
            num_routed_m_blocks <= kConfig.get_num_ring_blocks() && pull.pool_block_idx == num_routed_m_blocks;
        if (epi.m_idx_in_block == 0 && !direct_wait && asc_load_dev(num_issued_gemms_ptr) == epi.num_completed_gemms)
            return;
        if (not is_linear1) {
            wait_intra_block<PIPE_S, 1>(kLinear2Full, epi.num_completed_gemms % kNumEpilogueStages);
            notify_intra_block<PIPE_S, 1>(kLinear2Empty, epi.num_completed_gemms % kNumEpilogueStages);
        } else {
            if (not is_shared and epi.m_idx_in_block == 0 and pool_block_idx >= kConfig.get_num_ring_blocks() and
                    not comm::is_block_ready(kWorkspace, buffer, layout::kLinear2Ready,
                                             num_shared_m_blocks + pool_block_idx - kConfig.get_num_ring_blocks(),
                                             ConfigT::get_num_linear2_n_blocks()))
                return;

            if (epi.m_idx_in_block == 0 && (!split_b || is_shared))
                epi.valid_m = is_shared ? min(num_tokens - pool_block_idx * BLOCK_M, BLOCK_M) :
                    epi.expert.advance_to(kWorkspace, buffer, pool_block_idx, topology);
            const uint32_t stage_idx = epi.m_idx_in_block / STORE_BLOCK_M;
            const uint32_t stage_m_begin = stage_idx * STORE_BLOCK_M;
            const uint32_t stage_valid_m = min(STORE_BLOCK_M, epi.valid_m - stage_m_begin);
            if (!is_shared && (!split_b || stage_idx != 0)) {
                fetch_route_weights(pool_block_idx, stage_m_begin, stage_valid_m);
            }
            wait_intra_block<PIPE_V, 1>(kLinear1Full, stage_idx);
            if (not is_shared)
                wait<PIPE_MTE2, PIPE_V>(kTopkFull);

            const auto ub_input = ub_accum[stage_idx].ptr();
            const auto ub_output = reinterpret_cast<__ubuf__ float8_e4m3_t*>(ub_input);
            const auto ub_output_sf_ptr = ub_output_sf[stage_idx].ptr();
            if (is_shared) {
                vf_swiglu_quant<false, STORE_BLOCK_M>(ub_input, ub_output, ub_output_sf_ptr, nullptr, stage_valid_m, activation_clamp);
            } else {
                vf_swiglu_quant<true, STORE_BLOCK_M>(ub_input, ub_output, ub_output_sf_ptr, ub_route_weights.ptr(), stage_valid_m, activation_clamp);
            }
            epi.m_idx_in_block += stage_valid_m;

            if (not is_shared)
                notify<PIPE_V, PIPE_MTE2>(kTopkEmpty);
            notify<PIPE_V, PIPE_MTE3>(kQuantFull);
            wait<PIPE_V, PIPE_MTE3>(kQuantFull);

            const uint32_t n_block_idx = epi.task_idx % num_n_blocks;
            const uint64_t output_m_idx = static_cast<uint64_t>(
                is_shared ? pool_block_idx : kConfig.get_ring_block_idx(pool_block_idx)) * BLOCK_M;
            const uint32_t num_cols = num_n_blocks * (BLOCK_N / 2);
            const uint32_t num_sf_pairs = num_cols / MX_SF_DIVISOR;
            const uint64_t dst_offset = (output_m_idx + stage_m_begin) * num_cols + n_block_idx * (BLOCK_N / 2);
            const uint64_t dst_sf_offset = output_m_idx * num_sf_pairs + n_block_idx * kNumOutputSFPairs * BLOCK_M + stage_m_begin;
            const auto dst = is_shared ?
                kWorkspace.shared_l2_acts.data.get_ptr(buffer, dst_offset) :
                kWorkspace.routed.l2_acts.data.get_ptr(buffer, dst_offset);
            const auto dst_sf = is_shared ?
                kWorkspace.shared_l2_acts.sf.get_ptr(buffer, dst_sf_offset) :
                kWorkspace.routed.l2_acts.sf.get_ptr(buffer, dst_sf_offset);

            copy_ub_to_gm(dst, ub_ptr<float8_e4m3_t>(STORE_BLOCK_M, BLOCK_N / 2, ub_accum[stage_idx].addr),
                          stage_valid_m, BLOCK_N / 2, num_cols, kWriteThroughShare);
            copy_ub_to_gm(dst_sf, ub_output_sf[stage_idx],
                          kNumOutputSFPairs, stage_valid_m, BLOCK_M * sizeof(int16_t), kWriteThroughShare);
            notify_intra_block<PIPE_MTE3, 1>(kLinear1Empty, stage_idx);

            if (epi.m_idx_in_block != epi.valid_m)
                return;
            epi.m_idx_in_block = 0;
        }

        ++ epi.num_completed_gemms;
        aux_sent = false;

        if (is_linear1) {
            publish_block_progress(layout::kLinear1Ready, (is_shared ? 0 : num_shared_m_blocks) + pool_block_idx);
        } else if (not is_shared) {
            publish_block_progress(layout::kLinear2Ready, num_shared_m_blocks + pool_block_idx);
        } else {
            const uint32_t local_n = num_n_blocks / topology.domains();
            const uint32_t local_task_idx = pool_block_idx * local_n + (epi.task_idx % num_n_blocks) % local_n;
            if (local_task_idx + topology.cores_per_domain() >= num_shared_m_blocks * local_n)
                publish_block_progress(layout::kLinear2Ready, 0);
        }
        epi.phase = next_phase;
        epi.task_idx = next_idx;
        next_phase = sched::BlockPhase::kNone;
    };

    struct CombinePushState {
        sched::ExpertCursor<kNumTopk, kLowLatency> expert;
        uint32_t stage_idx = 0;
        uint32_t pool_block_idx = 0;
        uint32_t m_idx_in_block;
        uint32_t valid_m;
    };
    CombinePushState push{.m_idx_in_block = core_idx};

    const auto advance_combine_push = [&]() __aicore__ {
        if (push.pool_block_idx == num_routed_m_blocks or (push.m_idx_in_block == first_row(push.pool_block_idx) and
                not comm::is_block_ready(kWorkspace, buffer, layout::kLinear2Ready,
                                         num_shared_m_blocks + push.pool_block_idx,
                                         ConfigT::get_num_linear2_n_blocks())))
            return;

        const uint32_t pool_block_idx = push.pool_block_idx;
        if (push.m_idx_in_block == first_row(push.pool_block_idx))
            push.valid_m = push.expert.advance_to(kWorkspace, buffer, pool_block_idx, topology);
        const auto src_metadata_base = kWorkspace.routed.src_metadata.get_ptr(buffer, static_cast<uint64_t>(pool_block_idx) * BLOCK_M);
        const auto src_block = routed_output + kConfig.get_ring_m_idx(pool_block_idx) * ConfigT::hidden;

        for (uint32_t step_idx = 0; step_idx < (kLowLatency ? 1u : kNumCommRowsPerStep) and push.m_idx_in_block < push.valid_m; ++ step_idx) {
            const uint32_t m_idx_in_block = push.m_idx_in_block;
            push.m_idx_in_block += topology.cores();
            const uint32_t stage_idx = push.stage_idx;
            if (++ push.stage_idx == num_push_stages)
                push.stage_idx = 0;
            const uint32_t combine_metadata = asc_load_dev(src_metadata_base + m_idx_in_block);
            const uint32_t combine_m_idx = combine_metadata & 0x00ffffffu;
            const auto src = src_block + m_idx_in_block * ConfigT::hidden;

            asc_lock(PIPE_MTE2, stage_idx);
            copy_gm_to_ub(ub_push_token[stage_idx], src,
                          ConfigT::hidden * sizeof(bfloat16_t), asc_load_l2_cache_mode::NOTALLOC_DROP);
            asc_unlock(PIPE_MTE2, stage_idx);

            const uint32_t dst_rank_idx = combine_metadata >> 24;
            const auto dst = sym_buffer.map(
                kWorkspace.combine_input.get_ptr(buffer, static_cast<uint64_t>(combine_m_idx) * ConfigT::hidden),
                dst_rank_idx);

            asc_lock(PIPE_MTE3, stage_idx);
            copy_ub_to_gm(dst, ub_push_token[stage_idx].ptr(), 1, ConfigT::hidden,
                          ConfigT::hidden * sizeof(bfloat16_t), asc_store_l2_cache_mode::NOTALLOC_CLEAN);
            asc_unlock(PIPE_MTE3, stage_idx);
        }

        if (push.m_idx_in_block >= push.valid_m) {
            ++ push.pool_block_idx;
            push.m_idx_in_block = first_row(push.pool_block_idx);

            if ((not kLowLatency or num_routed_m_blocks > kConfig.get_num_ring_blocks()) and
                (push.pool_block_idx % kNumCompletionMBlocks == 0 or (not kLowLatency and push.pool_block_idx == num_routed_m_blocks)))
                publish_block_progress(layout::kCombineSent, num_shared_m_blocks + push.pool_block_idx - 1);
        }
    };

    uint64_t published_prefix = core_idx >= kConfig.num_ranks ? ~uint64_t{0} : 0;
    const auto advance_combine_completion = [&]() __aicore__ {
        if (published_prefix == ~uint64_t{0})
            return;
        const uint32_t pool_block_end = min(static_cast<uint32_t>(published_prefix) + kNumCompletionMBlocks, num_routed_m_blocks);
        if (push.pool_block_idx < pool_block_end)
            return;
        if (pool_block_end != 0 and not comm::is_block_ready(
                kWorkspace, buffer, layout::kCombineSent, num_shared_m_blocks + pool_block_end - 1, topology.cores()))
            return;

        published_prefix = pool_block_end == num_routed_m_blocks ? ~uint64_t{0} : pool_block_end;
        asc_sync_data_barrier(DSB_DDR);
        for (uint32_t step_idx = core_idx; step_idx < kConfig.num_ranks; step_idx += topology.cores())
            asc_store_dev(sym_buffer.map(kWorkspace.combine_ready_prefix.get_ptr(buffer, rank_idx),
                                         (rank_idx + step_idx) % kConfig.num_ranks), published_prefix);
    };

    uint32_t dummy_parity = 0;
    comm::wait_until([&]() __aicore__ {
        const uint32_t prev_pull_blk = pull.pool_block_idx, prev_pull_m = pull.m_idx_in_block;
        const uint32_t prev_epi_done = epi.num_completed_gemms, prev_epi_m = epi.m_idx_in_block;
        const uint32_t prev_push_blk = push.pool_block_idx, prev_push_m = push.m_idx_in_block;
        if (not kLowLatency and metadata_ready)
            advance_combine_completion();

        advance_epilogue(not kLowLatency);

        const bool pull_finished = metadata_ready and pull.pool_block_idx == num_routed_m_blocks;
        if (pull_finished and (epi.phase == sched::BlockPhase::kDone or (kLowLatency and epi.phase == sched::BlockPhase::kSharedLinear2)) and
            (kLowLatency or published_prefix == ~uint64_t{0}) and push.pool_block_idx == num_routed_m_blocks)
            return true;

        if constexpr (kAllowPullDuringSharedLinear1) {
            if (dispatch_metadata_ready && pull.pool_block_idx < dispatch_routed_m_blocks)
                advance_dispatch_pull();
        } else {
            if (not pull_finished and (metadata_ready or (kLowLatency and pull.pool_block_idx < num_first_wave_blocks)))
                advance_dispatch_pull();
        }
        if (metadata_ready)
            advance_combine_push();
        if (not kLowLatency and pull_finished and epi.m_idx_in_block == 0)
            advance_combine_reduce<kNumTopk, kLowLatency, kFullTopology>(
                kWorkspace, buffer, output, num_tokens, reduce, ub_reduce_inputs, topology, hc_args, dummy_parity, 2);
        if constexpr (kLowLatency) {
            const bool progressed = (pull.pool_block_idx != prev_pull_blk) or (pull.m_idx_in_block != prev_pull_m) or
                (epi.num_completed_gemms != prev_epi_done) or (epi.m_idx_in_block != prev_epi_m) or
                (push.pool_block_idx != prev_push_blk) or (push.m_idx_in_block != prev_push_m);
            if (not progressed)
                comm::backoff();
        }
        return false;
    });

    if constexpr (split_b) {
        wait<PIPE_V, PIPE_MTE2, aux_raw_stages>(kAuxRawEmpty);
        wait<PIPE_MTE3, PIPE_V, 2>(kAuxNZEmpty);
    }
    wait<PIPE_MTE3, PIPE_MTE2, kNumPullStages>(kPullEmpty);
    wait<PIPE_V, PIPE_MTE2>(kTopkEmpty);

    if constexpr (kLowLatency) {
        // Drain each AIV1's remote combine_input stores and wait for cross-die DDR commit
        // before any core publishes combine_ready_prefix to peer ranks.
        notify<PIPE_MTE3, PIPE_S>(kCommDone);
        wait<PIPE_MTE3, PIPE_S>(kCommDone);
        asc_sync_data_barrier(DSB_DDR);
        if constexpr (kFullTopology) {
            asc_sync_inter_arrive(PIPE_MTE3, kCombinePushRetiredID);
            asc_sync_inter_wait(PIPE_S, kCombinePushRetiredID);
        } else {
            comm::partial_cohort_sync(kWorkspace.partial_barriers.get_ptr(buffer, 1), rank_idx, core_idx, topology.cores());
        }
        for (uint32_t step_idx = core_idx; step_idx < kConfig.num_ranks; step_idx += topology.cores())
            asc_store_dev(sym_buffer.map(kWorkspace.combine_ready_prefix.get_ptr(buffer, rank_idx),
                                         (rank_idx + step_idx) % kConfig.num_ranks), ~uint64_t{0});
        if (core_idx < kConfig.num_ranks)
            asc_sync_data_barrier(DSB_DDR);
    }

    combine_reduce<kNumTopk, kLowLatency, kFullTopology>(
        kWorkspace, buffer, output, num_tokens, rank_idx, 2 * core_idx + 1, reduce, topology, hc_args, [&]() __aicore__ {
            if (epi.phase != sched::BlockPhase::kDone)
                advance_epilogue(true);
            return epi.phase == sched::BlockPhase::kDone;
        });
}

template <uint32_t kNumTopk, bool kLowLatency, bool kFullTopology>
__aicore__ __attribute__((always_inline)) inline void mega_moe_device(
    const layout::Workspace<kNumTopk>& kWorkspace,
                                       __gm__ bfloat16_t* output,
                                       __gm__ int32_t* cumulative_local_expert_recv_stats,
                                       const layout::Weights& weights,
                                       uint32_t num_tokens, float activation_clamp,
                                       const layout::SymBuffer<>& sym_buffer,
                                       uint32_t core_idx, uint32_t subblock_idx,
                                       CoreTopology<kFullTopology> topology,
                                       __gm__ const uint32_t* local_route_ids,
                                       __gm__ const uint32_t* local_route_weights,
                                       const hc_epilogue::HcPostArgs& hc_args,
                                       const layout::FP8Buffer& input_acts,
                                       bool input_prepared, bool native_w13,
                                       bool low_latency = kLowLatency) {
    using ConfigT = layout::Config<kNumTopk>;
    const auto& kConfig = kWorkspace.config;

    static_assert(ConfigT::hidden / BLOCK_N <= UINT8_MAX and
                  ConfigT::intermediate_hidden / (BLOCK_N / 2) <= UINT8_MAX and
                  ConfigT::shared_intermediate_hidden / (BLOCK_N / 2) <= UINT8_MAX);
    static_assert((ConfigT::hidden / BLOCK_N) % kNumLocalityDomains == 0 and
                  (ConfigT::intermediate_hidden / (BLOCK_N / 2)) % kNumLocalityDomains == 0);

    const auto buffer = sym_buffer.get_base_ptr<__gm__ uint8_t*>();
    const uint32_t rank_idx = sym_buffer.rank_idx;
#ifdef __DAV_CUBE__
    (void)output;
    (void)cumulative_local_expert_recv_stats;
    (void)activation_clamp;
    (void)subblock_idx;
    (void)local_route_ids;
    (void)local_route_weights;
    (void)hc_args;
    (void)input_prepared;
    aic_gemm_pipeline<kNumTopk, kLowLatency>(
        kWorkspace, buffer, num_tokens, rank_idx, weights, core_idx, topology, input_acts, low_latency);
    return;
#else
    (void)low_latency;
    const auto routed_m_block_count_ptr = kWorkspace.routed_m_block_count.get_ptr(buffer);

    const uint32_t aiv_idx = 2 * core_idx + subblock_idx;

    if (subblock_idx == 0) {
        auto* ub_offsets = reinterpret_cast<__ubuf__ int64_t*>(0);
        for (uint32_t i = 0; i < kConfig.num_ranks; ++ i)
            ub_offsets[i] = sym_buffer.offsets[i];
        asc_sync_data_barrier(DSB_UB);
        notify<PIPE_S, PIPE_V>(kOffsetsFull);
        wait<PIPE_S, PIPE_V>(kOffsetsFull);
        asc_vf_call<comm::build_metadata<kNumTopk, kLowLatency, kFullTopology>>(
            dim3(layout::kNumDispatchThreads, 1, 1),
            buffer, local_route_ids, local_route_weights,
            num_tokens, rank_idx, core_idx, topology.cores(),
            kConfig.num_ranks, kConfig.local_experts, kConfig.num_max_tokens_per_rank,
            ub_offsets, cumulative_local_expert_recv_stats);
    }

    const uint32_t num_reduce_tokens = num_tokens > aiv_idx ? ceil_div(num_tokens - aiv_idx, topology.vectors()) : 0;
    CombineReduceState<kLowLatency, kFullTopology> reduce{
        .token_idx = aiv_idx,
        .num_remaining_tokens = num_reduce_tokens,
        .local_route_ids = local_route_ids,
    };
    if constexpr (not kLowLatency)
        notify<PIPE_MTE3, PIPE_MTE2, kNumReduceStages>(kReduceEmpty);

    if (subblock_idx == 0) {
        notify<PIPE_V, PIPE_S>(kMetadataDone);
        wait<PIPE_V, PIPE_S>(kMetadataDone);
        const uint32_t num_routed_m_blocks = asc_load_dev(routed_m_block_count_ptr) & layout::kCountValueMask;

        asc_store_dev(kWorkspace.progress.metadata_ready.get_ptr(buffer, core_idx), layout::kMetadataComplete);
        notify_intra_block<PIPE_S, 0>(kMetadataFull);

        aiv0_weight_pipeline<kNumTopk, kLowLatency>(
            kWorkspace, buffer, output, num_tokens, reduce, num_routed_m_blocks, weights,
            native_w13, core_idx, topology, hc_args);
        if constexpr (kLowLatency and kFullTopology)
            asc_sync_inter_arrive(PIPE_MTE3, kCombinePushRetiredID);

        combine_reduce<kNumTopk, kLowLatency, kFullTopology>(
            kWorkspace, buffer, output, num_tokens, rank_idx, aiv_idx, reduce, topology, hc_args,
            []() __aicore__ { return true; });
        if constexpr (kLowLatency and kFullTopology)
            asc_sync_inter_wait(PIPE_V, kCombinePushRetiredID);
    } else {
#ifdef __DAV_VEC__
#if !defined(MOE_SKIP_OUTPUT_TAIL_ZERO)
        if (input_prepared && num_tokens < kConfig.num_max_tokens_per_rank) {
            const uint32_t first_tail = num_tokens + core_idx;
            if (first_tail < kConfig.num_max_tokens_per_rank) {
                auto* ub_zero_row = reinterpret_cast<__ubuf__ bfloat16_t*>(0);
                cann_weights::vf_zero_bf16_row<ConfigT::hidden>(ub_zero_row);
                notify<PIPE_V, PIPE_MTE3>(kQuantFull);
                wait<PIPE_V, PIPE_MTE3>(kQuantFull);
                for (uint32_t tail_row = first_tail; tail_row < kConfig.num_max_tokens_per_rank;
                     tail_row += topology.cores()) {
                    copy_ub_to_gm(output + static_cast<uint64_t>(tail_row) * ConfigT::hidden,
                                  ub_zero_row, 1, ConfigT::hidden,
                                  ConfigT::hidden * sizeof(bfloat16_t), kWriteThroughShare);
                }
                asc_sync_pipe(PIPE_ALL);
            }
        }
#endif
#else
        (void)input_prepared;
#endif
        aiv1_epilogue_comm<kNumTopk, kLowLatency>(
            kWorkspace, buffer, output, num_tokens, rank_idx, reduce, activation_clamp, core_idx, sym_buffer, topology,
            hc_args, input_acts, weights, native_w13);
    }

    // Release AIC workspace cleanup once local workspace reads have retired.
    if constexpr (kFullTopology) {
        asc_sync_block_arrive(PIPE_MTE2, kCleanupReadyID);
    } else {
        if (subblock_idx == 0)
            wait_intra_block<PIPE_S, 0>(IntraBlockEvent<0>{14});
        asc_sync_pipe(PIPE_ALL);
        comm::partial_cohort_sync(kWorkspace.partial_barriers.get_ptr(buffer, 0), rank_idx, aiv_idx, topology.vectors());
        if (subblock_idx == 0) {
            const uint32_t num_shared_m_blocks = ConfigT::num_shared_experts > 0 ? ceil_div(num_tokens, BLOCK_M) : 0;
            const uint32_t num_routed_m_blocks = asc_load_dev(routed_m_block_count_ptr) & layout::kCountValueMask;
            for (uint32_t stage_idx = 0; stage_idx < layout::kNumProgressStages; ++ stage_idx)
                for (uint32_t counter_idx = core_idx; counter_idx < (num_shared_m_blocks + num_routed_m_blocks) * layout::kNumProgressShards; counter_idx += topology.cores())
                    asc_store_dev(kWorkspace.progress.blocks.get_ptr(buffer, stage_idx * kWorkspace.num_max_progress_blocks * layout::kNumProgressShards + counter_idx), uint32_t{0});
            asc_store_dev(kWorkspace.progress.num_issued_gemms.get_ptr(buffer, core_idx), uint32_t{0});
            asc_store_dev(kWorkspace.progress.metadata_ready.get_ptr(buffer, core_idx), uint8_t{0});
            for (uint32_t peer_idx = core_idx; peer_idx < kConfig.num_ranks; peer_idx += topology.cores())
                asc_store_dev(kWorkspace.combine_ready_prefix.get_ptr(buffer, peer_idx), uint64_t{0});
            comm::partial_cohort_sync(kWorkspace.partial_barriers.get_ptr(buffer, 3), rank_idx, core_idx, topology.cores());
            if (core_idx == 0) {
                asc_store_dev(routed_m_block_count_ptr, uint32_t{0});
                const uint64_t epoch = asc_load_dev(kWorkspace.dispatch_epoch.get_ptr(buffer));
                const auto retired = kWorkspace.retired.get_ptr(buffer);
                asc_store_dev(&retired->num_experts, uint64_t{kConfig.num_experts});
                asc_store_dev(&retired->metadata_end, kWorkspace.src_token_metadata.offset + kConfig.num_src_indices * sizeof(uint64_t));
                asc_sync_data_barrier(DSB_DDR);
                asc_store_dev(&retired->epoch, epoch);
            }
            asc_sync_data_barrier(DSB_DDR);
        }
    }

    // Drain final output / HC stores before signalling mixed-kernel completion to AIC.
    notify<PIPE_MTE3, PIPE_S>(kCommDone);
    wait<PIPE_MTE3, PIPE_S>(kCommDone);
    asc_sync_data_barrier(DSB_DDR);
    asc_sync_block_arrive(PIPE_MTE3, kCombineDoneID);
    asc_sync_pipe(PIPE_ALL);
#endif
}

} // namespace deep_gemm::mega_moe
// END DeepSeek MIT port: include/deep_gemm/mega_moe.hpp

// BEGIN PyPTO adapter: symmetric buffer binding

/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <tensor.h>
#include <intrinsic.h>
#include <platform_comm/comm_context.h>

__aicore__ __attribute__((always_inline)) inline uint32_t read_pypto_num_ranks(__gm__ int64_t* args, int context_index)
{
    auto* context = reinterpret_cast<__gm__ CommContext*>(args[context_index]);
    const uint32_t num_ranks = context->rankNum;
    if ((num_ranks != 2 && num_ranks != 4 && num_ranks != 8) || context->rankId >= num_ranks)
        trap();
    return num_ranks;
}

__aicore__ __attribute__((always_inline)) inline deep_gemm::layout::SymBuffer<> bind_pypto_sym_buffer(
    __gm__ int64_t* args, int tensor_index, int context_index, uint32_t num_ranks, uint64_t required_bytes)
{
    auto* tensor = reinterpret_cast<__gm__ Tensor*>(args[tensor_index]);
    auto* context = reinterpret_cast<__gm__ CommContext*>(args[context_index]);
    const uint32_t rank = context->rankId;
    const uint64_t local_window = context->windowsIn[rank];
    const uint64_t local_tensor = tensor->buffer.addr + tensor->start_offset;
    if (local_tensor < local_window || required_bytes > context->winSize ||
        local_tensor - local_window > context->winSize - required_bytes) trap();
    deep_gemm::layout::SymBuffer<> result{};
    result.base = static_cast<int64_t>(local_tensor);
    result.rank_idx = rank;
    for (uint32_t peer = 0; peer < num_ranks; ++peer) {
        result.offsets[peer] = static_cast<int64_t>(context->windowsIn[peer] - local_window);
    }
    return result;
}
// END PyPTO adapter: symmetric buffer binding

// BEGIN PyPTO adapter: BF16 input publication

/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <pto/pto-inst.hpp>
#include "mx_quant.hpp"

namespace v41_official_input {

using namespace pto;

template <typename T, int R, int C>
using Vec = Tile<TileType::Vec, T, R, C, BLayout::RowMajor, DYNAMIC, DYNAMIC>;
template <typename T>
using Global = GlobalTensor<T, Shape<1, 1, 1, DYNAMIC, DYNAMIC>,
                            pto::Stride<DYNAMIC, DYNAMIC, DYNAMIC, DYNAMIC, 1>>;

template <typename T>
__aicore__ __attribute__((always_inline)) inline Global<T> global(__gm__ T* pointer, uint32_t rows, uint32_t cols, uint32_t stride)
{
    return Global<T>(pointer, typename Global<T>::Shape(1, 1, 1, rows, cols),
                     typename Global<T>::Stride(1, 1, 1, stride, 1));
}

__aicore__ __attribute__((always_inline)) inline void zero_output_tail(
    uint32_t max_tokens, __gm__ bfloat16_t* output, uint32_t active, uint32_t aiv_idx, uint32_t workers)
{
#ifdef __DAV_VEC__
    constexpr uint32_t width = deep_gemm::mega_moe::layout::kV41Hidden;
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
    constexpr uint32_t tail_rows = 8;
    const uint32_t first_tail_panel = active / tail_rows;
    for (uint32_t first = (first_tail_panel + aiv_idx) * tail_rows; first < max_tokens;
         first += workers * tail_rows) {
        const uint32_t tail_begin = first > active ? first : active;
        if (tail_begin < first + tail_rows) {
            Vec<bfloat16_t, tail_rows, width> zeros(first + tail_rows - tail_begin, width);
            TASSIGN(zeros, 0);
            TEXPANDS(zeros, bfloat16_t{0});
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
            auto tail = global(output + tail_begin * width, first + tail_rows - tail_begin, width, width);
            TSTORE(tail, zeros);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
        }
    }
#else
    (void)max_tokens;
    (void)output;
    (void)active;
    (void)aiv_idx;
    (void)workers;
#endif
}

// Quantize only active row panels with contiguous 1D DMAs and double-buffered UB stages.
template <uint32_t rows, uint32_t kNumTopk>
__aicore__ __attribute__((always_inline)) inline void publish(
    const deep_gemm::mega_moe::layout::Workspace<kNumTopk>& workspace,
                               __gm__ uint8_t* buffer, __gm__ bfloat16_t* x,
                               __gm__ bfloat16_t* output,
                               uint32_t active, uint32_t aiv_idx, uint32_t workers)
{
#ifdef __DAV_VEC__
    constexpr uint32_t width = deep_gemm::mega_moe::layout::kV41Hidden;
    constexpr uint32_t pairs = width / 64;
    static_assert(width % 256 == 0);
    static_assert((pairs * sizeof(int16_t)) % 32 == 0);

    constexpr uint32_t stage_in_bytes = rows * width * sizeof(bfloat16_t);
    constexpr uint32_t stage_out_bytes = rows * width * sizeof(float8_e4m3_t);
    constexpr uint32_t stage_sf_bytes = deep_gemm::aligned(rows * pairs * sizeof(int16_t), 32u);
    constexpr uint32_t stage_stride = stage_in_bytes + stage_out_bytes + stage_sf_bytes;
    static_assert(2 * stage_stride <= PTO_UBUF_SIZE_BYTES);

    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);

    const uint32_t panels = deep_gemm::ceil_div(active, rows);
    uint32_t iter = 0;
    for (uint32_t task = aiv_idx; task < panels; task += workers, ++iter) {
        const uint32_t s = iter & 1u;
        const event_t ev = s ? EVENT_ID1 : EVENT_ID0;
        const uint32_t base = s * stage_stride;
        const uint32_t output_base = base + stage_in_bytes;
        const uint32_t scale_base = output_base + stage_out_bytes;
        const uint32_t first = task * rows;
        const uint32_t valid_rows = active - first < rows ? active - first : rows;

        auto* in_ub = reinterpret_cast<__ubuf__ bfloat16_t*>(base);
        auto* out_ub = reinterpret_cast<__ubuf__ float8_e4m3_t*>(output_base);
        auto* sf_ub = reinterpret_cast<__ubuf__ int16_t*>(scale_base);

        wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
        deep_gemm::copy_gm_to_ub(in_ub, x + static_cast<uint64_t>(first) * width,
                                 1, valid_rows * width,
                                 valid_rows * width * sizeof(bfloat16_t),
                                 asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM);
        set_flag(PIPE_MTE2, PIPE_V, ev);
        wait_flag(PIPE_MTE2, PIPE_V, ev);
        deep_gemm::mega_moe::vf_quantize_rows<width>(in_ub, out_ub, sf_ub, valid_rows);
        set_flag(PIPE_V, PIPE_MTE3, ev);
        wait_flag(PIPE_V, PIPE_MTE3, ev);
        deep_gemm::copy_ub_to_gm(workspace.input.acts.data.get_ptr(buffer, static_cast<uint64_t>(first) * width),
                                 out_ub, 1, valid_rows * width,
                                 valid_rows * width * sizeof(float8_e4m3_t),
                                 deep_gemm::mega_moe::kWriteThroughShare);
        deep_gemm::copy_ub_to_gm(workspace.input.acts.sf.get_ptr(buffer, static_cast<uint64_t>(first) * pairs),
                                 sf_ub, 1, valid_rows * pairs,
                                 valid_rows * pairs * sizeof(int16_t),
                                 deep_gemm::mega_moe::kWriteThroughShare);
        set_flag(PIPE_MTE3, PIPE_MTE2, ev);
    }

    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);

#if !defined(MOE_SKIP_OUTPUT_TAIL_ZERO)
    zero_output_tail(workspace.config.num_max_tokens_per_rank, output, active, aiv_idx, workers);
    pipe_barrier(PIPE_ALL);
    dsb(DSB_DDR);
#endif
#else
    (void)workspace;
    (void)buffer;
    (void)x;
    (void)output;
    (void)active;
    (void)aiv_idx;
    (void)workers;
#endif
}

template <uint32_t kNumTopk, bool kFullTopology>
__aicore__ __attribute__((always_inline)) inline void publication_fence(
    const deep_gemm::mega_moe::layout::Workspace<kNumTopk>& workspace,
                                         __gm__ uint8_t* buffer, uint32_t rank_idx,
                                         uint32_t core_idx, uint32_t subblock,
                                         deep_gemm::CoreTopology<kFullTopology> topology)
{
#ifdef __DAV_VEC__
    if constexpr (kFullTopology) {
        (void)workspace;
        (void)buffer;
        (void)rank_idx;
        (void)core_idx;
        (void)topology;
        asc_sync_inter_arrive(PIPE_MTE3, 15);
        asc_sync_inter_wait(PIPE_S, 15);
    } else {
        deep_gemm::mega_moe::comm::partial_cohort_sync(
            workspace.partial_barriers.get_ptr(buffer, 2), rank_idx, 2 * core_idx + subblock, topology.vectors());
    }
    if (subblock == 0)
        deep_gemm::notify_intra_block<PIPE_S, 0>(deep_gemm::IntraBlockEvent<0>{15});
#else
    (void)workspace;
    (void)buffer;
    (void)rank_idx;
    (void)core_idx;
    (void)subblock;
    (void)topology;
    deep_gemm::wait_intra_block<PIPE_S, 0>(deep_gemm::IntraBlockEvent<0>{15});
#endif
}

} // namespace v41_official_input
// END PyPTO adapter: BF16 input publication

namespace v41_official_entry {

#if defined(MEGA_MHC_FFN)
// The HC prefix supplies normalized rows in the output slab and
// writes the packed activations directly to the symmetric window.
constexpr uint32_t kFirstWeightArg = 13;
constexpr uint32_t kWorkspaceArg = kFirstWeightArg + 12;
constexpr uint32_t kOutputArg = kFfnOutput;
constexpr uint32_t kActiveTokensArg = kHcOffsets + 3;
// The fused entry checks the mHC window tag with is_moe_window before routing.
constexpr uint32_t kNativeLayerArg = kHcOffsets + 2;
constexpr uint32_t kPeerTableArg = kActiveTokensArg + 6;
static_assert(kWorkspaceArg == 25 && kOutputArg == 30 && kPeerTableArg == 41);
#elif defined(MOE_HC_POST)
// Decode HC-fused signature:
// 0: indices, 1: weights, 2..13: expert/shared weights (12), 14: residual,
// 15: post_mix, 16: residual_mix, 17: workspace, 18: next_hidden,
// 19: active_tokens, 20: prepared_rows, 21: source_row, 22: peer_table
constexpr uint32_t kRouteWeightsArg = 1;
constexpr uint32_t kFirstWeightArg = 2;
constexpr uint32_t kResidualArg = 14;
constexpr uint32_t kPostMixArg = 15;
constexpr uint32_t kResidualMixArg = 16;
constexpr uint32_t kWorkspaceArg = 17;
constexpr uint32_t kNextHiddenArg = 18;
constexpr uint32_t kActiveTokensArg = 19;
#else
// Prefill ends with source_row and peer_table. Decode inserts the W13 selector before peer_table.
// 0: indices, 1: x, 2: weights, 3..14: expert/shared weights (12), 15: workspace, 16: output,
// 17: active_tokens, 18: prepared_rows, 19: source_row, 20: native_w13_layer, 21: peer_table
constexpr uint32_t kRouteWeightsArg = 2;
constexpr uint32_t kFirstWeightArg = 3;
constexpr uint32_t kWorkspaceArg = 15;
constexpr uint32_t kOutputArg = 16;
constexpr uint32_t kActiveTokensArg = 17;
#endif
#if !defined(MEGA_MHC_FFN)
constexpr uint32_t kPreparedRowsArg = kActiveTokensArg + 1;
constexpr uint32_t kSourceRowArg = kPreparedRowsArg + 1;
#if defined(MOE_HC_POST) || defined(MOE_PREFILL_ROWS)
constexpr uint32_t kPeerTableArg = kSourceRowArg + 1;
#if defined(MOE_PREFILL_ROWS)
static_assert(kPeerTableArg == 20);
#endif
#else
constexpr uint32_t kNativeLayerArg = kSourceRowArg + 1;
constexpr uint32_t kPeerTableArg = kNativeLayerArg + 1;
#endif
#endif

template <typename T>
__aicore__ __attribute__((always_inline)) inline __gm__ T* data(__gm__ int64_t* args, uint32_t index)
{
    auto* tensor = reinterpret_cast<__gm__ Tensor*>(args[index]);
    return reinterpret_cast<__gm__ T*>(tensor->buffer.addr) + tensor->start_offset;
}

__aicore__ __attribute__((always_inline)) inline int64_t dimension(__gm__ int64_t* args, uint32_t index, uint32_t axis)
{
    auto* tensor = reinterpret_cast<__gm__ Tensor*>(args[index]);
    return tensor->shapes[axis];
}

__aicore__ __attribute__((always_inline)) inline void validate_shapes(__gm__ int64_t* args, uint32_t max_tokens, uint64_t workspace_bytes)
{
    using namespace deep_gemm::mega_moe::layout;
    if (dimension(args, kFirstWeightArg + 6, 0) != kV41Hidden ||
        dimension(args, kFirstWeightArg + 6, 1) != kV41IntermediateHidden ||
        dimension(args, kWorkspaceArg, 0) < static_cast<int64_t>(workspace_bytes)) trap();
#if defined(MOE_HC_POST)
    if (dimension(args, kResidualArg, 0) < 0 || dimension(args, kResidualArg, 2) != kV41Hidden ||
        dimension(args, kNextHiddenArg, 0) != dimension(args, kResidualArg, 0)) trap();
#elif defined(MEGA_MHC_FFN)
    if (dimension(args, kOutputArg, 0) != static_cast<int64_t>(max_tokens) ||
        dimension(args, kOutputArg, 1) != kV41Hidden) trap();
#else
    if (dimension(args, 1, 0) != static_cast<int64_t>(max_tokens) || dimension(args, 1, 1) != kV41Hidden ||
        dimension(args, kOutputArg, 0) != static_cast<int64_t>(max_tokens) ||
        dimension(args, kOutputArg, 1) != kV41Hidden) trap();
#endif
}

__aicore__ __attribute__((always_inline)) inline uint32_t clamp_active_tokens(int32_t requested, uint32_t max_tokens, uint32_t limit)
{
    const uint32_t cap = limit < max_tokens ? limit : max_tokens;
    return requested < 0 ? 0 : (static_cast<uint32_t>(requested) > cap ? cap : static_cast<uint32_t>(requested));
}

struct ChunkInputLayout {
    uint64_t end;
    deep_gemm::mega_moe::layout::FP8Buffer acts;

    constexpr __aicore__ __attribute__((always_inline)) ChunkInputLayout(uint64_t start, uint64_t rows, uint32_t hidden)
        : end(start), acts(end, rows, hidden) {}
};

namespace {

template <uint32_t kNumTopk, bool kLowLatency, bool kFullTopology>
__aicore__ __attribute__((always_inline)) inline void run_variant(
    __gm__ int64_t* args, uint32_t num_ranks, uint32_t local_experts,
    uint32_t max_tokens, uint32_t active_cores,
    uint32_t runtime_topk = kNumTopk, bool low_latency = kLowLatency)
{
    using namespace deep_gemm::mega_moe::layout;
    const deep_gemm::CoreTopology<kFullTopology> topology{active_cores};
    const Workspace<kNumTopk> workspace(Config<kNumTopk>(num_ranks, num_ranks * local_experts, max_tokens, runtime_topk));
    if (workspace.config.get_num_max_m_blocks() >= 0x00ffffffu)
        trap();

#if defined(MEGA_MHC_FFN)
    const int64_t prepared_rows_arg = max_tokens;
    constexpr int64_t source_row = 0;
    constexpr bool input_prepared = true;
#else
    const int64_t prepared_rows_arg = args[kPreparedRowsArg];
    const int64_t source_row = args[kSourceRowArg];
    if (prepared_rows_arg < 0)
        trap();
    const bool input_prepared = prepared_rows_arg > 0;
#endif
    uint64_t workspace_bytes = workspace.get_num_bytes();
    FP8Buffer input_acts = workspace.input.acts;
    if (input_prepared && static_cast<uint64_t>(prepared_rows_arg) > max_tokens) {
        // The full-chunk input follows the fixed-capacity expert scratch.
        const ChunkInputLayout chunk_input(workspace.next_offset, static_cast<uint64_t>(prepared_rows_arg), kV41Hidden);
        workspace_bytes = deep_gemm::aligned(chunk_input.end, uint64_t{2 * 1024 * 1024});
        input_acts = chunk_input.acts;
    }

    const auto sym = bind_pypto_sym_buffer(args, kWorkspaceArg, kPeerTableArg, num_ranks, workspace_bytes);
    validate_shapes(args, max_tokens, workspace_bytes);
    const uint32_t core = get_block_idx(args);
#ifdef __DAV_VEC__
    const uint32_t lane = get_sub_block_id(args);
#else
    const uint32_t lane = 0;
#endif
#if defined(MOE_HC_POST)
    const uint32_t hc_rows = clamp_active_tokens(static_cast<int32_t>(dimension(args, kResidualArg, 0)), max_tokens, max_tokens);
    const uint32_t active = clamp_active_tokens(static_cast<int32_t>(args[kActiveTokensArg]), max_tokens, hc_rows);
    __gm__ bfloat16_t* output = nullptr;
    deep_gemm::mega_moe::hc_epilogue::HcPostArgs hc_args{
#ifdef __DAV_VEC__
        .residual = data<float>(args, kResidualArg),
        .post_mix = data<float>(args, kPostMixArg),
        .residual_mix = data<float>(args, kResidualMixArg),
        .next_hidden = data<float>(args, kNextHiddenArg),
#else
        .residual = nullptr,
        .post_mix = nullptr,
        .residual_mix = nullptr,
        .next_hidden = nullptr,
#endif
        .total_rows = hc_rows,
    };
#else
    const uint32_t active = clamp_active_tokens(static_cast<int32_t>(args[kActiveTokensArg]), max_tokens, max_tokens);
#ifdef __DAV_VEC__
    auto* output = data<bfloat16_t>(args, kOutputArg);
#else
    __gm__ bfloat16_t* output = nullptr;
#endif
    deep_gemm::mega_moe::hc_epilogue::HcPostArgs hc_args{};
#endif

    if (input_prepared) {
        const uint64_t prepared_rows = static_cast<uint64_t>(prepared_rows_arg);
        if (source_row < 0 || static_cast<uint64_t>(source_row) > prepared_rows ||
            active > prepared_rows - static_cast<uint64_t>(source_row)) trap();
        // Routing metadata stays slab-local. Use the same starting row on every peer.
        input_acts.data.offset += static_cast<uint64_t>(source_row) * kV41Hidden;
        input_acts.sf.offset += static_cast<uint64_t>(source_row) * Config<kNumTopk>::num_input_sf_pairs * sizeof(int16_t);
    } else if (source_row != 0) {
        trap();
    }

    const uint64_t saved_ctrl = get_ctrl();
    asc_init();
    if (!input_prepared) {
        auto* buffer_ptr = sym.template get_base_ptr<__gm__ uint8_t*>();
#ifdef __DAV_VEC__
        if constexpr (kLowLatency) {
            if (max_tokens <= 80)
                v41_official_input::publish<2>(
                    workspace, buffer_ptr, data<bfloat16_t>(args, 1), output, active, 2 * core + lane, topology.vectors());
            else
                v41_official_input::publish<4>(
                    workspace, buffer_ptr, data<bfloat16_t>(args, 1), output, active, 2 * core + lane, topology.vectors());
        } else {
            v41_official_input::publish<4>(
                workspace, buffer_ptr, data<bfloat16_t>(args, 1), output, active, 2 * core + lane, topology.vectors());
        }
#endif
        v41_official_input::publication_fence(workspace, buffer_ptr, sym.rank_idx, core, lane, topology);
    }
    auto* gate = data<uint8_t>(args, kFirstWeightArg);
    auto* up = data<uint8_t>(args, kFirstWeightArg + 2);
    bool native_w13 = false;
#if defined(__DAV_VEC__) && !defined(MOE_HC_POST) && !defined(MOE_PREFILL_ROWS) && \
    (!defined(MEGA_MHC_FFN) || defined(FFN_NATIVE_W13))
    const uint64_t layer = args[kNativeLayerArg];
#ifdef FFN_NATIVE_W13
    // The native window tag is the one-based layer in the descriptor table.
    native_w13 = true;
#else
    // The standalone MegaMoE entry uses zero for ordinary weight banks.
    native_w13 = layer != 0;
#endif
    if (native_w13 != (dimension(args, kFirstWeightArg, 1) == 1) ||
        native_w13 != (dimension(args, kFirstWeightArg + 2, 1) == 1))
        trap();
    if (native_w13) {
        if (layer > 40 || kNumTopk != 6 || num_ranks != 8 || local_experts != 48 ||
            max_tokens < 32 || max_tokens > 128 || max_tokens % 16 != 0 ||
            dimension(args, kFirstWeightArg + 2, 0) != 48 ||
            dimension(args, kFirstWeightArg, 2) != 128 || dimension(args, kFirstWeightArg + 2, 2) != 128)
            trap();
        // Only the first row of each 48-row layer slice carries a descriptor.
        auto* g = reinterpret_cast<__gm__ uint64_t*>(gate);
        auto* u = reinterpret_cast<__gm__ uint64_t*>(up);
        const auto ptr = asc_load_dev(g);
        constexpr uint64_t up_offset = kV41IntermediateHidden * 16;
        constexpr uint64_t bytes = 48ULL * (kV41Hidden / 2) * (2 * kV41IntermediateHidden);
        if (ptr == 0 || (ptr & 31) != 0 || ptr + bytes < ptr || asc_load_dev(u) != ptr + up_offset ||
            asc_load_dev(g + 1) != 0x4453504b57313301ULL || asc_load_dev(u + 1) != 0x4453504b57313303ULL ||
            asc_load_dev(g + 2) != bytes || asc_load_dev(u + 2) != bytes ||
            asc_load_dev(g + 3) != layer - 1 || asc_load_dev(u + 3) != layer - 1)
            trap();
        gate = reinterpret_cast<__gm__ uint8_t*>(ptr);
        up = gate + up_offset;
    }
#endif
    const auto weights = deep_gemm::mega_moe::layout::make_original_weights(
        gate, data<uint8_t>(args, kFirstWeightArg + 1),
        up, data<uint8_t>(args, kFirstWeightArg + 3),
        data<uint8_t>(args, kFirstWeightArg + 4), data<uint8_t>(args, kFirstWeightArg + 5),
        data<uint8_t>(args, kFirstWeightArg + 6), data<uint8_t>(args, kFirstWeightArg + 7),
        data<uint8_t>(args, kFirstWeightArg + 8), data<uint8_t>(args, kFirstWeightArg + 9),
        data<uint8_t>(args, kFirstWeightArg + 10), data<uint8_t>(args, kFirstWeightArg + 11));
#ifdef __DAV_VEC__
#if defined(MEGA_MHC_FFN)
    const auto* route_ids = ffn_routes(args);
    const auto* route_weights = route_ids + max_tokens * kFfnTopK;
#else
    const auto* route_ids = data<uint32_t>(args, 0);
    const auto* route_weights = data<uint32_t>(args, kRouteWeightsArg);
#endif
#else
    __gm__ const uint32_t* route_ids = nullptr;
    __gm__ const uint32_t* route_weights = nullptr;
#endif
    deep_gemm::mega_moe::mega_moe_device<kNumTopk, kLowLatency>(
        workspace, output, nullptr, weights, active, 10.0f, sym, core, lane, topology,
        route_ids, route_weights, hc_args, input_acts, input_prepared, native_w13, low_latency);
#ifdef __DAV_VEC__
    constexpr uint64_t unit_loop = (uint64_t{1} << 21) | 1;
    set_loop_size_ubtoout(unit_loop);
    set_loop_size_outtoub(unit_loop);
#endif
    set_ctrl(saved_ctrl);
}

} // namespace

template <bool kFullTopology>
__aicore__ __attribute__((always_inline)) inline void run(__gm__ int64_t* args, uint32_t active_cores)
{
    using namespace deep_gemm::mega_moe::layout;
#if defined(MEGA_MHC_FFN)
    if (read_pypto_num_ranks(args, kPeerTableArg) != kFfnPeers || dimension(args, kFirstWeightArg, 0) != kFfnLocal)
        trap();
    constexpr uint32_t num_ranks = kFfnPeers;
    constexpr int64_t local_experts_raw = kFfnLocal;
    constexpr int64_t max_tokens_raw = kFfnRows;
    constexpr int64_t topk_raw = kFfnTopK;
#else
    const uint32_t num_ranks = read_pypto_num_ranks(args, kPeerTableArg);
    const int64_t max_tokens_raw = dimension(args, 0, 0);
    const int64_t topk_raw = dimension(args, 0, 1);
    const int64_t local_experts_raw = dimension(args, kFirstWeightArg, 0);
#endif
    if (max_tokens_raw <= 0 || max_tokens_raw > kMaxTokensPerRank || max_tokens_raw % 16 != 0 ||
        local_experts_raw <= 0 || local_experts_raw > kNumMaxLocalExperts)
        trap();
    const uint32_t max_tokens = static_cast<uint32_t>(max_tokens_raw);
    const uint32_t local_experts = static_cast<uint32_t>(local_experts_raw);
    const uint32_t total_experts = num_ranks * local_experts;
    if (topk_raw != 3 && topk_raw != 6)
        trap();
    const uint32_t topk = static_cast<uint32_t>(topk_raw);
#if defined(MOE_PREFILL_ROWS)
    // Prepared rows bound the live prefix across EP, including peers with no local queries.
    // Keep the physical capacity for workspace layout and use the bound for scheduling only.
    const int64_t prepared_rows = args[kPreparedRowsArg];
    const bool low_latency = max_tokens <= kLowLatencyTokenLimit ||
                             (prepared_rows > 0 && prepared_rows <= kLowLatencyTokenLimit);
#else
    const bool low_latency = max_tokens <= kLowLatencyTokenLimit;
#endif
    if (total_experts < topk || total_experts > kNumMaxExperts)
        trap();
#ifdef __DAV_CUBE__
    run_variant<0, true, kFullTopology>(args, num_ranks, local_experts, max_tokens, active_cores, topk, low_latency);
#else
    if (topk == 3) {
        if (low_latency)
            run_variant<3, true, kFullTopology>(args, num_ranks, local_experts, max_tokens, active_cores);
        else
            run_variant<3, false, kFullTopology>(args, num_ranks, local_experts, max_tokens, active_cores);
    } else {
        if (low_latency)
            run_variant<6, true, kFullTopology>(args, num_ranks, local_experts, max_tokens, active_cores);
        else
            run_variant<6, false, kFullTopology>(args, num_ranks, local_experts, max_tokens, active_cores);
    }
#endif
}

} // namespace v41_official_entry

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args)
{
    const uint32_t cores = get_block_num(args);
    if (cores == 0 || cores > deep_gemm::kNumAICores) trap();
#ifdef MEGA_MHC_FFN
    const auto capacity = gate_dim(args, kFfnOutput, 0);
    if (cores != deep_gemm::kNumAICores || capacity != kFfnRows || capacity <= 0 ||
        capacity > deep_gemm::mega_moe::layout::kLowLatencyTokenLimit ||
#ifdef MHC_FIXED_ROWS
        gate_dim(args, 0, 0) != MHC_FIXED_ROWS || MHC_FIXED_ROWS > capacity ||
#else
        gate_dim(args, 0, 0) <= 0 || gate_dim(args, 0, 0) > capacity ||
#endif
        !is_moe_window(args) || ffn_scratch_size(args) <= 0)
        trap();
    prepare_ffn_routes(args);
#if defined(__DAV_VEC__)
    // Every metadata reader can consume any producer's gate outputs.
    constexpr uint32_t kRoutesReady = 10;
    asc_sync_data_barrier(DSB_DDR);
    asc_sync_inter_arrive(PIPE_MTE3, kRoutesReady);
    asc_sync_inter_wait(PIPE_S, kRoutesReady);
    asc_sync_data_barrier(DSB_DDR);
#endif
    // The gate already consumed kProjectionInputReady for every Cube.
    // Shared W1 can use those inputs now. Its first FIX store waits for
    // kLinear1Empty from AIV1, and routed work still needs kMetadataFull.
    v41_official_entry::run<true>(args, cores);
#else
    if (cores == deep_gemm::kNumAICores)
        v41_official_entry::run<true>(args, cores);
    else
        v41_official_entry::run<false>(args, cores);
#endif
}
